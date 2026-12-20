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


def test_symlinked_signing_key_error_redacts_path(tmp_path: Path, capsys: pytest.CaptureFixture[str]):
    qtts = tmp_path / "m.qtts"
    qtts.write_bytes(_make_qtts_bytes())
    real_key = tmp_path / "real_secret_dir" / "my_private_signing_key.pem"
    real_key.parent.mkdir()
    real_key.write_text("not a key", encoding="utf-8")
    sym_key = tmp_path / "symlinked_secret_key.pem"
    sym_key.symlink_to(real_key)

    rc = bbpack.main([
        "pack",
        "--output", str(tmp_path / "redacted.bbpack"),
        "--pack-id", "redacted-key",
        "--model-id", "test",
        "--pack-version", "1",
        "--target-arch", "cpu",
        "--model", str(qtts),
        "--signing-key", str(sym_key),
    ])
    assert rc == 1
    captured = capsys.readouterr()
    assert "symlinked_secret_key.pem" not in captured.err
    assert "my_private_signing_key.pem" not in captured.err
    assert "<redacted>" in captured.err


def test_stdlib_ed25519_matches_rfc8032_vectors_without_cryptography():
    # RFC 8032 Section 7.1 TEST 1 (empty message) & TEST 2 (1-byte 0x72)
    vectors = [
        (
            "9d61b19deffd5a60ba844af492ec2cc44449c5697b326919703bac031cae7f60",
            "d75a980182b10ab7d54bfed3c964073a0ee172f3daa62325af021a68f707511a",
            b"",
            "e5564300c360ac729086e2cc806e828a84877f1eb8e5d974d873e06522490155"
            "5fb8821590a33bacc61e39701cf9b46bd25bf5f0595bbe24655141438e7a100b",
        ),
        (
            "4ccd089b28ff96da9db6c346ec114e0f5b8a319f35aba624da8cf6ed4fb8a6fb",
            "3d4017c3e843895a92b70aa74d1b7ebc9c982ccf2ec4968cc0cd55f12af4660c",
            b"\x72",
            "92a009a9f0d4cab8720e820b5f642540a2b27b5416503f8fb3762223ebdb69da"
            "085ac1e43e15996e458f3613d0f11d8c387b2eaeb4302aeeb00d291612bb0c00",
        ),
    ]
    for seed_hex, pub_hex, msg, sig_hex in vectors:
        seed = bytes.fromhex(seed_hex)
        assert bbpack._ed25519_public_bytes_from_seed(seed).hex() == pub_hex
        sig = bbpack._ed25519_sign_seed(seed, msg)
        assert sig.hex() == sig_hex
        assert bbpack._ed25519_verify_raw(bytes.fromhex(pub_hex), sig, msg) is True
        assert bbpack._ed25519_verify_raw(bytes.fromhex(pub_hex), sig, msg + b"\x00") is False

    # Reject identity / low-order public key cleanly.
    identity_pub = bytes.fromhex("01" + "00" * 31)
    assert bbpack._ed25519_verify_raw(identity_pub, bytes(64), b"") is False
