from __future__ import annotations

import json
import os
import stat
import sys
import zipfile
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bbpack  # noqa: E402


def _make_qtts_bytes(fp: bytes = bytes.fromhex("0123456789abcdef0123456789abcdef"), body: bytes = b"payload") -> bytes:
    assert len(fp) == 16
    hdr = bytearray(128)
    hdr[0:8] = b"QTTS0001"
    hdr[8:12] = (1).to_bytes(4, "little")
    hdr[16:32] = fp
    return bytes(hdr) + body


def _make_accel_dir(tmp_path: Path) -> Path:
    d = tmp_path / "accel_src"
    d.mkdir()
    (d / "graph.bin").write_bytes(b"qnn-graph-bytes" * 32)
    manifest = {
        "schema_version": 1,
        "backend_id": "qnn",
        "files": {"graph.bin": bbpack._sha256_file(d / "graph.bin")},
    }
    (d / "accel_bundle_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return d


def test_keygen_and_signed_npu_pack_verify_inspect(tmp_path: Path, capsys: pytest.CaptureFixture[str]):
    priv = tmp_path / "signing.pem"
    pub_out = tmp_path / "signing.pub"
    rc = bbpack.main(["keygen", "--private-key", str(priv), "--public-key-out", str(pub_out)])
    assert rc == 0
    pub_hex = capsys.readouterr().out.strip()
    assert len(pub_hex) == 64
    assert pub_out.read_text(encoding="utf-8").strip() == pub_hex
    assert stat.S_IMODE(priv.stat().st_mode) == 0o600

    qtts = tmp_path / "model.qtts"
    qtts.write_bytes(_make_qtts_bytes())
    accel_dir = _make_accel_dir(tmp_path)
    voices_dir = tmp_path / "voices_src"
    voices_dir.mkdir()
    (voices_dir / "narrator.wav").write_bytes(b"RIFFtest")
    prosody_dir = tmp_path / "prosody_src"
    prosody_dir.mkdir()
    (prosody_dir / "prosody.bin").write_bytes(b"prosody")

    out = tmp_path / "voxcpm2-v4-v79.bbpack"
    rc = bbpack.main([
        "pack",
        "--output", str(out),
        "--pack-id", "voxcpm2-v4-v79",
        "--model-id", "voxcpm2",
        "--pack-version", "model-v4",
        "--target-arch", "v79",
        "--accel-backend", "qnn",
        "--qnn-sdk-version", "2.48.40",
        "--min-app-version-code", "400",
        "--model", str(qtts),
        "--accel-dir", str(accel_dir),
        "--voices-dir", str(voices_dir),
        "--prosody-dir", str(prosody_dir),
        "--signing-key", str(priv),
    ])
    assert rc == 0
    capsys.readouterr()

    # Check compression methods: model.qtts stored, others deflated.
    with zipfile.ZipFile(out, "r") as zf:
        infos = {i.filename: i for i in zf.infolist()}
        assert infos["model.qtts"].compress_type == zipfile.ZIP_STORED
        assert infos["pack_manifest.json"].compress_type == zipfile.ZIP_DEFLATED
        assert infos["pack_manifest.sig"].compress_type == zipfile.ZIP_DEFLATED
        assert infos["accel/qnn/graph.bin"].compress_type == zipfile.ZIP_DEFLATED
        assert infos["voices/narrator.wav"].compress_type == zipfile.ZIP_DEFLATED
        assert infos["prosody/prosody.bin"].compress_type == zipfile.ZIP_DEFLATED

    res = bbpack.verify_bbpack(out, public_key_hex=pub_hex, require_signature=True)
    assert res["ok"] is True
    assert res["signed"] is True
    assert res["signatureVerified"] is True
    assert res["packId"] == "voxcpm2-v4-v79"
    assert res["minAppVersionCode"] == 400
    assert res["modelFp"] == "0123456789abcdef0123456789abcdef"

    # Inspect command reports signatureValid=True.
    rc = bbpack.main(["inspect", str(out), "--public-key", pub_hex])
    assert rc == 0
    inspected = json.loads(capsys.readouterr().out)
    assert inspected["signatureValid"] is True
    assert inspected["manifest"]["accelBackend"] == "qnn"


def test_unsigned_cpu_pack_and_require_signature_rejection(tmp_path: Path):
    qtts = tmp_path / "cpu.qtts"
    qtts.write_bytes(_make_qtts_bytes())
    out = tmp_path / "cpu.bbpack"
    rc = bbpack.main([
        "pack",
        "--output", str(out),
        "--pack-id", "voxcpm2-cpu",
        "--model-id", "voxcpm2",
        "--pack-version", "model-v4",
        "--target-arch", "cpu",
        "--accel-backend", "none",
        "--model", str(qtts),
    ])
    assert rc == 0

    res = bbpack.verify_bbpack(out)
    assert res["ok"] is True
    assert res["signed"] is False
    assert res["signatureVerified"] is False

    with pytest.raises(bbpack.BbpackError, match="Missing required pack_manifest.sig"):
        bbpack.verify_bbpack(out, require_signature=True)


def test_tampered_payload_wrong_key_and_stray_zip_entry(tmp_path: Path, capsys: pytest.CaptureFixture[str]):
    priv1 = tmp_path / "k1.pem"
    priv2 = tmp_path / "k2.pem"
    bbpack.main(["keygen", "--private-key", str(priv1)])
    pub1 = capsys.readouterr().out.strip()
    bbpack.main(["keygen", "--private-key", str(priv2)])
    pub2 = capsys.readouterr().out.strip()

    qtts = tmp_path / "m.qtts"
    qtts.write_bytes(_make_qtts_bytes())
    good = tmp_path / "good.bbpack"
    bbpack.main([
        "pack",
        "--output", str(good),
        "--pack-id", "test-pack",
        "--model-id", "test",
        "--pack-version", "1",
        "--target-arch", "cpu",
        "--model", str(qtts),
        "--signing-key", str(priv1),
    ])

    # Wrong public key must fail.
    with pytest.raises(bbpack.BbpackError, match="signature verification failed"):
        bbpack.verify_bbpack(good, public_key_hex=pub2, require_signature=True)
    # Right key succeeds.
    assert bbpack.verify_bbpack(good, public_key_hex=pub1, require_signature=True)["signatureVerified"] is True

    # Tampered payload must fail SHA-256 check.
    tampered = tmp_path / "tampered.bbpack"
    with zipfile.ZipFile(good, "r") as zin, zipfile.ZipFile(tampered, "w") as zout:
        for info in zin.infolist():
            data = zin.read(info.filename)
            if info.filename == "m.qtts":
                data = data[:-1] + b"X"
            zout.writestr(info, data)
    with pytest.raises(bbpack.BbpackError, match="SHA-256 mismatch"):
        bbpack.verify_bbpack(tampered)

    # Extra undeclared ZIP entry must fail.
    stray = tmp_path / "stray.bbpack"
    with zipfile.ZipFile(good, "r") as zin, zipfile.ZipFile(stray, "w") as zout:
        for info in zin.infolist():
            zout.writestr(info, zin.read(info.filename))
        zout.writestr("voices/evil.wav", b"oops")
    with pytest.raises(bbpack.BbpackError, match="file list mismatch"):
        bbpack.verify_bbpack(stray)


def test_path_traversal_and_symlink_zip_rejection(tmp_path: Path):
    qtts = tmp_path / "m.qtts"
    qtts.write_bytes(_make_qtts_bytes())
    good = tmp_path / "good.bbpack"
    bbpack.main([
        "pack",
        "--output", str(good),
        "--pack-id", "test-pack",
        "--model-id", "test",
        "--pack-version", "1",
        "--target-arch", "cpu",
        "--model", str(qtts),
    ])

    traversal = tmp_path / "traversal.bbpack"
    with zipfile.ZipFile(good, "r") as zin, zipfile.ZipFile(traversal, "w") as zout:
        for info in zin.infolist():
            zout.writestr(info, zin.read(info.filename))
        zout.writestr("../escape.txt", b"boom")
    with pytest.raises(bbpack.BbpackError, match="Path traversal"):
        bbpack.verify_bbpack(traversal)

    symlink_zip = tmp_path / "symlink.bbpack"
    with zipfile.ZipFile(good, "r") as zin, zipfile.ZipFile(symlink_zip, "w") as zout:
        for info in zin.infolist():
            zout.writestr(info, zin.read(info.filename))
        sym = zipfile.ZipInfo("voices/link.wav")
        sym.external_attr = (stat.S_IFLNK | 0o777) << 16
        zout.writestr(sym, b"/etc/passwd")
    with pytest.raises(bbpack.BbpackError, match="Symlink ZIP entry"):
        bbpack.verify_bbpack(symlink_zip)


def test_rejects_bad_qtts_magic_and_missing_qnn_manifest(tmp_path: Path):
    bad_qtts = tmp_path / "bad.qtts"
    bad_qtts.write_bytes(b"NOTQTTS!" + b"\x00" * 128)
    with pytest.raises(bbpack.BbpackError, match="Invalid QTTS0001 magic"):
        bbpack.read_qtts_model_fp(bad_qtts)

    good_qtts = tmp_path / "good.qtts"
    good_qtts.write_bytes(_make_qtts_bytes())
    accel_dir = tmp_path / "accel_no_manifest"
    accel_dir.mkdir()
    (accel_dir / "graph.bin").write_bytes(b"abc")
    rc = bbpack.main([
        "pack",
        "--output", str(tmp_path / "bad_qnn.bbpack"),
        "--pack-id", "test-qnn",
        "--model-id", "test",
        "--pack-version", "1",
        "--target-arch", "v79",
        "--accel-backend", "qnn",
        "--model", str(good_qtts),
        "--accel-dir", str(accel_dir),
    ])
    assert rc == 1
    assert not (tmp_path / "bad_qnn.bbpack").exists()


def test_verify_detects_model_fp_mismatch(tmp_path: Path):
    fp_a = bytes.fromhex("aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa")
    fp_b = bytes.fromhex("bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb")
    qtts = tmp_path / "m.qtts"
    qtts.write_bytes(_make_qtts_bytes(fp=fp_a))
    good = tmp_path / "good.bbpack"
    bbpack.main([
        "pack",
        "--output", str(good),
        "--pack-id", "fp-test",
        "--model-id", "test",
        "--pack-version", "1",
        "--target-arch", "cpu",
        "--model", str(qtts),
    ])
    # Rewrite m.qtts with fp_b and update manifest hash to keep SHA-256 passing so modelFp check triggers.
    bad_fp = tmp_path / "bad_fp.bbpack"
    new_qtts = _make_qtts_bytes(fp=fp_b)
    with zipfile.ZipFile(good, "r") as zin, zipfile.ZipFile(bad_fp, "w") as zout:
        manifest = json.loads(zin.read("pack_manifest.json").decode("utf-8"))
        manifest["files"]["m.qtts"] = __import__("hashlib").sha256(new_qtts).hexdigest()
        zout.writestr("pack_manifest.json", bbpack._canonical_manifest_bytes(manifest))
        zout.writestr("m.qtts", new_qtts)
    with pytest.raises(bbpack.BbpackError, match="modelFp mismatch"):
        bbpack.verify_bbpack(bad_fp)


def test_pack_rejects_symlink_input_and_non_empty_env_key_missing(tmp_path: Path):
    real = tmp_path / "real.qtts"
    real.write_bytes(_make_qtts_bytes())
    link = tmp_path / "link.qtts"
    os.symlink(real, link)
    rc = bbpack.main([
        "pack",
        "--output", str(tmp_path / "out.bbpack"),
        "--pack-id", "sym-test",
        "--model-id", "test",
        "--pack-version", "1",
        "--target-arch", "cpu",
        "--model", str(link),
    ])
    assert rc == 1


def test_rejects_pack_id_dots_and_qtts_or_bbpack_suffix(tmp_path: Path):
    qtts = tmp_path / "m.qtts"
    qtts.write_bytes(_make_qtts_bytes())
    for bad_id in ["foo.qtts", "foo.bbpack", "foo.bar", "FOO"]:
        rc = bbpack.main([
            "pack",
            "--output", str(tmp_path / "bad.bbpack"),
            "--pack-id", bad_id,
            "--model-id", "test",
            "--pack-version", "1",
            "--target-arch", "cpu",
            "--model", str(qtts),
        ])
        assert rc == 1, bad_id


def test_verify_enforces_npu_signature_and_require_signature_pubkey(tmp_path: Path, capsys: pytest.CaptureFixture[str]):
    qtts = tmp_path / "m.qtts"
    qtts.write_bytes(_make_qtts_bytes())
    accel_dir = _make_accel_dir(tmp_path)

    # Default pack with accel_backend="qnn" and NO signing key MUST be refused.
    refused_qnn = tmp_path / "refused_qnn.bbpack"
    assert bbpack.main([
        "pack",
        "--output", str(refused_qnn),
        "--pack-id", "qnn-refused",
        "--model-id", "voxcpm2",
        "--pack-version", "v4",
        "--target-arch", "v79",
        "--accel-backend", "qnn",
        "--model", str(qtts),
        "--accel-dir", str(accel_dir),
    ]) == 1
    assert not refused_qnn.exists()

    # Unsigned QNN pack built with --allow-unsigned-accel MUST fail verify_bbpack.
    unsigned_qnn = tmp_path / "unsigned_qnn.bbpack"
    assert bbpack.main([
        "pack",
        "--output", str(unsigned_qnn),
        "--pack-id", "qnn-unsigned",
        "--model-id", "voxcpm2",
        "--pack-version", "v4",
        "--target-arch", "v79",
        "--accel-backend", "qnn",
        "--model", str(qtts),
        "--accel-dir", str(accel_dir),
        "--allow-unsigned-accel",
    ]) == 0
    with pytest.raises(bbpack.BbpackError, match="Missing required pack_manifest.sig"):
        bbpack.verify_bbpack(unsigned_qnn)

    # Signed QNN pack MUST fail verify_bbpack when --public-key is missing.
    capsys.readouterr()
    priv = tmp_path / "k.pem"
    bbpack.main(["keygen", "--private-key", str(priv)])
    pub = capsys.readouterr().out.strip()
    signed_qnn = tmp_path / "signed_qnn.bbpack"
    assert bbpack.main([
        "pack",
        "--output", str(signed_qnn),
        "--pack-id", "qnn-signed",
        "--model-id", "voxcpm2",
        "--pack-version", "v4",
        "--target-arch", "v79",
        "--accel-backend", "qnn",
        "--model", str(qtts),
        "--accel-dir", str(accel_dir),
        "--signing-key", str(priv),
    ]) == 0
    with pytest.raises(bbpack.BbpackError, match="Missing required --public-key"):
        bbpack.verify_bbpack(signed_qnn)
    with pytest.raises(bbpack.BbpackError, match="Missing required --public-key"):
        bbpack.verify_bbpack(signed_qnn, require_signature=True)
    assert bbpack.verify_bbpack(signed_qnn, public_key_hex=pub)["signatureVerified"] is True

    # Empty pack_manifest.sig MUST fail verify_bbpack.
    empty_sig = tmp_path / "empty_sig.bbpack"
    with zipfile.ZipFile(signed_qnn, "r") as zin, zipfile.ZipFile(empty_sig, "w") as zout:
        for info in zin.infolist():
            data = b"" if info.filename == "pack_manifest.sig" else zin.read(info.filename)
            zout.writestr(info, data)
    with pytest.raises(bbpack.BbpackError, match="Empty pack_manifest.sig"):
        bbpack.verify_bbpack(empty_sig, public_key_hex=pub, require_signature=True)


def test_rejects_qnn_accel_with_cpu_target_arch(tmp_path: Path):
    qtts = tmp_path / "m.qtts"
    qtts.write_bytes(_make_qtts_bytes())
    accel_dir = _make_accel_dir(tmp_path)
    rc = bbpack.main([
        "pack",
        "--output", str(tmp_path / "bad_arch.bbpack"),
        "--pack-id", "qnn-cpu",
        "--model-id", "voxcpm2",
        "--pack-version", "v4",
        "--target-arch", "cpu",
        "--accel-backend", "qnn",
        "--model", str(qtts),
        "--accel-dir", str(accel_dir),
    ])
    assert rc == 1


def test_verify_enforces_streamed_size_cap(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    qtts = tmp_path / "m.qtts"
    qtts.write_bytes(_make_qtts_bytes(body=b"A" * 512))
    out = tmp_path / "big.bbpack"
    assert bbpack.main([
        "pack",
        "--output", str(out),
        "--pack-id", "cap-test",
        "--model-id", "test",
        "--pack-version", "1",
        "--target-arch", "cpu",
        "--model", str(qtts),
    ]) == 0
    monkeypatch.setattr(bbpack, "MAX_ENTRY_BYTES", 256)
    with pytest.raises(bbpack.BbpackError, match="MAX_ENTRY_BYTES"):
        bbpack.verify_bbpack(out)


def test_pack_and_verify_enforce_max_zip_entries_parity(tmp_path: Path):
    qtts = tmp_path / "m.qtts"
    qtts.write_bytes(_make_qtts_bytes())
    voices_dir = tmp_path / "voices"
    voices_dir.mkdir()
    # 511 voice files + 1 model.qtts + 1 pack_manifest.json = 513 > MAX_ZIP_ENTRIES (512)
    for i in range(511):
        (voices_dir / f"v{i:03d}.wav").write_bytes(b"x")

    assert bbpack.main([
        "pack",
        "--output", str(tmp_path / "too_many.bbpack"),
        "--pack-id", "too-many",
        "--model-id", "test",
        "--pack-version", "1",
        "--target-arch", "cpu",
        "--model", str(qtts),
        "--voices-dir", str(voices_dir),
    ]) == 1

    # Raw 513-entry ZIP must also be rejected by verify_bbpack.
    raw_513 = tmp_path / "raw_513.bbpack"
    with zipfile.ZipFile(raw_513, "w") as zf:
        for i in range(513):
            zf.writestr(f"voices/v{i:03d}.wav", b"x")
    with pytest.raises(bbpack.BbpackError, match="exceeds limit"):
        bbpack.verify_bbpack(raw_513)


def test_symlink_ancestor_directory_rejected(tmp_path: Path):
    qtts = tmp_path / "m.qtts"
    qtts.write_bytes(_make_qtts_bytes())
    real_outside = tmp_path / "real_outside"
    real_outside.mkdir()
    (real_outside / "v.wav").write_bytes(b"x")
    sym_parent = tmp_path / "sym_parent"
    sym_parent.symlink_to(real_outside)

    rc = bbpack.main([
        "pack",
        "--output", str(tmp_path / "sym_anc.bbpack"),
        "--pack-id", "sym-anc",
        "--model-id", "test",
        "--pack-version", "1",
        "--target-arch", "cpu",
        "--model", str(qtts),
        "--voices-dir", str(sym_parent),
    ])
    assert rc == 1


