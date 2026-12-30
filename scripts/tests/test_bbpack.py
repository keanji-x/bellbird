from __future__ import annotations

import json
import os
import stat
import struct
import sys
import zipfile
import zlib
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import bbpack  # noqa: E402


def _make_qtts_bytes(fp: bytes = bytes.fromhex("0123456789abcdef0123456789abcdef"), body: bytes = b"payload") -> bytes:
    assert len(fp) == 16
    meta = b"{}"
    hdr = bytearray(128)
    hdr[0:8] = b"QTTS0001"
    hdr[8:12] = (1).to_bytes(4, "little")
    hdr[16:32] = fp
    struct.pack_into("<QQ", hdr, 32, 128, len(meta))
    crc = zlib.crc32(hdr[:100]) & 0xFFFFFFFF
    struct.pack_into("<I", hdr, 100, crc)
    return bytes(hdr) + meta + body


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


def test_bbpack_total_bytes_cap_matches_android():
    assert bbpack.MAX_ENTRY_BYTES == 6 * 1024 * 1024 * 1024
    assert bbpack.MAX_TOTAL_BYTES == 12 * 1024 * 1024 * 1024


def test_ed25519_cryptography_and_stdlib_paths_match(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    pytest.importorskip("cryptography")
    import builtins
    from cryptography.exceptions import UnsupportedAlgorithm
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey, Ed25519PublicKey
    from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat

    seed = bytes.fromhex("9d61b19deffd5a60ba844af492ec2cc44449c5697b326919703bac031cae7f60")
    other_seed = bytes.fromhex("4ccd089b28ff96da9db6c346ec114e0f5b8a319f35aba624da8cf6ed4fb8a6fb")
    msg = b'{"packId":"parity-test","files":[]}'

    priv = tmp_path / "ed25519.pem"
    priv.write_bytes(bbpack._encode_ed25519_pkcs8_pem(seed))
    os.chmod(priv, 0o600)
    expected_pub_hex = (
        Ed25519PrivateKey.from_private_bytes(seed)
        .public_key()
        .public_bytes(Encoding.Raw, PublicFormat.Raw)
        .hex()
    )
    other_pub_hex = (
        Ed25519PrivateKey.from_private_bytes(other_seed)
        .public_key()
        .public_bytes(Encoding.Raw, PublicFormat.Raw)
        .hex()
    )

    # Path 1: prove `cryptography` actually executes for pubkey, sign, AND verify (never stdlib).
    def _forbid_stdlib(*_args, **_kwargs):
        raise AssertionError("pure-Python stdlib Ed25519 fallback must not run when cryptography is installed")

    with monkeypatch.context() as m:
        m.setattr(bbpack, "_ed25519_public_bytes_from_seed", _forbid_stdlib)
        m.setattr(bbpack, "_ed25519_sign_seed", _forbid_stdlib)
        m.setattr(bbpack, "_ed25519_verify_raw", _forbid_stdlib)
        pub_hex = bbpack.public_key_hex_from_private_key(priv)
        assert pub_hex == expected_pub_hex
        sig_crypto = bbpack._sign_manifest_bytes(msg, priv)
        bbpack._verify_ed25519_signature(msg, sig_crypto, pub_hex)

        # UnsupportedAlgorithm must raise sanitized BbpackError without falling back to stdlib.
        def _raise_unsupported(_bytes):
            raise UnsupportedAlgorithm("simulated unsupported Ed25519")

        m.setattr(Ed25519PrivateKey, "from_private_bytes", staticmethod(_raise_unsupported))
        m.setattr(Ed25519PublicKey, "from_public_bytes", staticmethod(_raise_unsupported))
        with pytest.raises(bbpack.BbpackError, match="public key derivation failed"):
            bbpack.public_key_hex_from_private_key(priv)
        with pytest.raises(bbpack.BbpackError, match="signing failed"):
            bbpack._sign_manifest_bytes(msg, priv)
        with pytest.raises(bbpack.BbpackError, match="backend error"):
            bbpack._verify_ed25519_signature(msg, sig_crypto, pub_hex)

    # Path 2: simulate missing `cryptography` -> pure-Python stdlib fallback
    real_import = builtins.__import__

    def _block_cryptography(name, *args, **kwargs):
        if name == "cryptography" or name.startswith("cryptography."):
            raise ImportError("simulated missing cryptography")
        return real_import(name, *args, **kwargs)

    with monkeypatch.context() as m:
        m.setattr(builtins, "__import__", _block_cryptography)
        pub_stdlib = bbpack.public_key_hex_from_private_key(priv)
        sig_stdlib = bbpack._sign_manifest_bytes(msg, priv)
        assert pub_stdlib == pub_hex
        assert sig_crypto == sig_stdlib
        bbpack._verify_ed25519_signature(msg, sig_crypto, pub_hex)

    # Cross-verify stdlib signature under cryptography + rejection cases.
    bbpack._verify_ed25519_signature(msg, sig_stdlib, pub_hex)

    tampered = bytearray(bytes.fromhex(sig_crypto.decode("ascii")))
    tampered[0] ^= 0x01
    with pytest.raises(bbpack.BbpackError, match="verification failed"):
        bbpack._verify_ed25519_signature(msg, tampered.hex().encode("ascii"), pub_hex)
    with pytest.raises(bbpack.BbpackError, match="verification failed"):
        bbpack._verify_ed25519_signature(msg, sig_crypto, other_pub_hex)
    with pytest.raises(bbpack.BbpackError, match="verification failed"):
        bbpack._verify_ed25519_signature(msg + b" ", sig_crypto, pub_hex)


def test_litert_bbpack_requires_bundle_manifest_and_accepts_litert_npu_arch(tmp_path: Path):
    import hashlib, json

    qtts = tmp_path / "m.qtts"
    qtts.write_bytes(_make_qtts_bytes())
    accel_dir = tmp_path / "litert_accel"
    accel_dir.mkdir()
    tflite = accel_dir / "voxcpm2.locdit.b1.tflite"
    tflite.write_bytes(b"TFL3_MOCK")

    # Generate ephemeral Ed25519 keypair to verify full signed LiteRT .bbpack flow.
    priv_key = tmp_path / "litert_priv.pem"
    pub_key = tmp_path / "litert_pub.hex"
    assert bbpack.main([
        "keygen",
        "--private-key", str(priv_key),
        "--public-key-out", str(pub_key),
    ]) == 0
    pub_hex = pub_key.read_text(encoding="utf-8").strip()

    # Without accel_bundle_manifest.json, packing/verifying litert MUST fail closed!
    no_manifest_out = tmp_path / "litert_no_manifest.bbpack"
    assert bbpack.main([
        "pack",
        "--output", str(no_manifest_out),
        "--pack-id", "litert-no-manifest",
        "--model-id", "voxcpm2",
        "--pack-version", "0.2.0",
        "--target-arch", "litert_npu",
        "--accel-backend", "litert",
        "--accel-dir", str(accel_dir),
        "--model", str(qtts),
        "--signing-key", str(priv_key),
    ]) == 1

    # With accel_bundle_manifest.json and targetArch=litert_npu, signed pack + verify succeed!
    manifest = {
        "schema_version": 1,
        "runtime_abi": 3,
        "backend_id": "litert",
        "target_tag": "litert:npu",
        "model_fp": "00" * 16,
        "subgraphs": {
            "voxcpm2.locdit.b1": {
                "files": {"voxcpm2.locdit.b1.tflite": hashlib.sha256(tflite.read_bytes()).hexdigest()}
            }
        },
    }
    (accel_dir / "accel_bundle_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    good_out = tmp_path / "litert_good.bbpack"
    assert bbpack.main([
        "pack",
        "--output", str(good_out),
        "--pack-id", "litert-good",
        "--model-id", "voxcpm2",
        "--pack-version", "0.2.0",
        "--target-arch", "litert_npu",
        "--accel-backend", "litert",
        "--accel-dir", str(accel_dir),
        "--model", str(qtts),
        "--signing-key", str(priv_key),
    ]) == 0
    info = bbpack.verify_bbpack(good_out, public_key_hex=pub_hex, require_signature=True)
    assert info["accelBackend"] == "litert"
    assert info["targetArch"] == "litert_npu"
    assert info["signed"] is True

    # Reject targetArch=cpu and Qualcomm Hexagon targetArch=v79 for litert (matches BbpackInstaller.kt)
    for bad_arch in ("cpu", "v79"):
        bad_out = tmp_path / f"litert_{bad_arch}.bbpack"
        assert bbpack.main([
            "pack",
            "--output", str(bad_out),
            "--pack-id", f"litert-{bad_arch}",
            "--model-id", "voxcpm2",
            "--pack-version", "0.2.0",
            "--target-arch", bad_arch,
            "--accel-backend", "litert",
            "--accel-dir", str(accel_dir),
            "--model", str(qtts),
            "--signing-key", str(priv_key),
        ]) == 1


def test_read_qtts_header_rejects_bad_crc_and_bad_version(tmp_path: Path):
    good = bytearray(_make_qtts_bytes())
    good_path = tmp_path / "good.qtts"
    good_path.write_bytes(good)
    assert len(bbpack.read_qtts_model_fp(good_path)) == 32

    bad_crc = bytearray(good)
    bad_crc[100] ^= 0xFF
    bad_crc_path = tmp_path / "bad_crc.qtts"
    bad_crc_path.write_bytes(bad_crc)
    with pytest.raises(bbpack.BbpackError, match="CRC32 mismatch"):
        bbpack.read_qtts_model_fp(bad_crc_path)

    bad_ver = bytearray(good)
    struct.pack_into("<I", bad_ver, 8, 99)
    struct.pack_into("<I", bad_ver, 100, zlib.crc32(bad_ver[:100]) & 0xFFFFFFFF)
    bad_ver_path = tmp_path / "bad_ver.qtts"
    bad_ver_path.write_bytes(bad_ver)
    with pytest.raises(bbpack.BbpackError, match="Unsupported QTTS version"):
        bbpack.read_qtts_model_fp(bad_ver_path)


def test_read_qtts_header_zero_copy_sparse_file(tmp_path: Path):
    tools_dir = str(Path(__file__).resolve().parents[2] / "tools")
    if tools_dir not in sys.path:
        sys.path.insert(0, tools_dir)
    from bellbird_tools.qtts_header import read_qtts_header

    meta = json.dumps({"model_arch": "voxcpm2", "model_id": "test/sparse"}).encode("utf-8")
    fp = bytes.fromhex("abcdef0123456789abcdef0123456789")
    hdr = bytearray(128)
    hdr[0:8] = b"QTTS0001"
    struct.pack_into("<II", hdr, 8, 1, 0)
    hdr[16:32] = fp
    struct.pack_into("<QQQQQQQQI", hdr, 32, 128, len(meta), 0, 0, 0, 0, 0, 0, 0)
    struct.pack_into("<I", hdr, 100, zlib.crc32(hdr[:100]) & 0xFFFFFFFF)

    p = tmp_path / "sparse.qtts"
    with p.open("wb") as f:
        f.write(hdr)
        f.write(meta)
        f.truncate(64 * 1024 * 1024)

    info = read_qtts_header(p)
    assert info["version"] == 1
    assert info["flags"] == 0
    assert info["model_fp_hex"] == fp.hex()
    assert info["metadata"] == {"model_arch": "voxcpm2", "model_id": "test/sparse"}
    assert info["meta_offset"] == 128
    assert info["meta_size"] == len(meta)
    assert info["index_offset"] == 0
    assert info["index_size"] == 0
    assert info["tensor_count"] == 0
    assert info["data_offset"] == 192
    assert info["file_size"] == 64 * 1024 * 1024


def test_fs_safe_rejects_symlink_dir_dotdot_escape(tmp_path: Path):
    tools_dir = str(Path(__file__).resolve().parents[2] / "tools")
    if tools_dir not in sys.path:
        sys.path.insert(0, tools_dir)
    from bellbird_tools.fs_safe import assert_no_symlink_ancestors

    real_dir = tmp_path / "real_dir"
    real_dir.mkdir()
    safe_file = tmp_path / "safe.txt"
    safe_file.write_text("ok", encoding="utf-8")
    sym_dir = tmp_path / "sym_dir"
    sym_dir.symlink_to(real_dir)

    traversal = sym_dir / ".." / "safe.txt"
    for allow_missing in (False, True):
        with pytest.raises(ValueError, match="Refusing symlink"):
            assert_no_symlink_ancestors(traversal, allow_missing=allow_missing)
        with pytest.raises(ValueError, match="Refusing symlink"):
            assert_no_symlink_ancestors(traversal, boundary=tmp_path, allow_missing=allow_missing)


def test_bellbird_tools_qtts_header_imports_without_numpy():
    import subprocess

    repo_root = Path(__file__).resolve().parents[2]
    tools_dir = str(repo_root / "tools")
    code = (
        "import sys; "
        f"sys.path[:] = [{tools_dir!r}] + [p for p in sys.path if 'qtts-packer' not in p]; "
        "sys.modules['numpy'] = None; "
        "from bellbird_tools.qtts_header import read_qtts_header, MAX_META_BYTES, MAX_TENSOR_INDEX_BYTES; "
        "assert MAX_META_BYTES == 1024 * 1024; "
        "assert MAX_TENSOR_INDEX_BYTES == 4 * 1024 * 1024"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr


def test_verify_bbpack_rejects_truncated_qtts_entry(tmp_path: Path):
    import hashlib

    fp = bytes.fromhex("0123456789abcdef0123456789abcdef")
    hdr = bytearray(128)
    hdr[0:8] = b"QTTS0001"
    struct.pack_into("<II", hdr, 8, 1, 0)
    hdr[16:32] = fp
    # Declare a 1024-byte metadata section inside a 130-byte truncated entry.
    struct.pack_into("<QQQQQQQQI", hdr, 32, 128, 1024, 0, 0, 0, 0, 0, 0, 0)
    struct.pack_into("<I", hdr, 100, zlib.crc32(hdr[:100]) & 0xFFFFFFFF)
    truncated_qtts = bytes(hdr) + b"{}"

    manifest = {
        "packSchemaVersion": 1,
        "packId": "trunc-test",
        "modelId": "voxcpm2",
        "packVersion": "1.0.0",
        "targetArch": "cpu",
        "accelBackend": "none",
        "qnnSdkVersion": "",
        "minAppVersionCode": 1,
        "modelFile": "model.qtts",
        "modelFp": fp.hex(),
        "files": {"model.qtts": hashlib.sha256(truncated_qtts).hexdigest()},
    }
    manifest_bytes = json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode("utf-8")

    archive = tmp_path / "trunc.bbpack"
    with zipfile.ZipFile(archive, "w") as zf:
        zf.writestr("pack_manifest.json", manifest_bytes)
        zf.writestr("model.qtts", truncated_qtts, compress_type=zipfile.ZIP_STORED)

    with pytest.raises(bbpack.BbpackError, match="exceeds file_size"):
        bbpack.verify_bbpack(archive)


def test_pack_rejects_undeclared_stray_htp_manifest_and_accepts_subgraphs(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    priv = tmp_path / "k.pem"
    bbpack.main(["keygen", "--private-key", str(priv)])
    pub = capsys.readouterr().out.strip()

    qtts = tmp_path / "ming.qtts"
    qtts.write_bytes(_make_qtts_bytes())

    accel = tmp_path / "accel_subgraphs"
    accel.mkdir()
    graph = accel / "ming.dit.ctx.onnx"
    graph.write_bytes(b"ctx-onnx-payload")
    bundle = {
        "schema_version": 1,
        "backend_id": "qnn",
        "subgraphs": {
            "ming.dit": {"files": {"ming.dit.ctx.onnx": bbpack._sha256_file(graph)}},
        },
    }
    (accel / "accel_bundle_manifest.json").write_text(json.dumps(bundle), encoding="utf-8")
    # Stray legacy htp_manifest.json not declared in accel_bundle_manifest.json MUST fail pack!
    stray_legacy = accel / "htp_manifest.json"
    stray_legacy.write_text('{"legacy": true}', encoding="utf-8")

    out = tmp_path / "ming-v79.bbpack"
    rc = bbpack.main([
        "pack",
        "--output", str(out),
        "--pack-id", "ming-npu-v79",
        "--model-id", "ming_dense",
        "--pack-version", "ming-v1",
        "--target-arch", "v79",
        "--accel-backend", "qnn",
        "--qnn-sdk-version", "2.48.40",
        "--min-app-version-code", "40001",
        "--model", str(qtts),
        "--accel-dir", str(accel),
        "--signing-key", str(priv),
    ])
    assert rc == 1
    assert "two-way file mismatch" in capsys.readouterr().err

    # Removing stray file makes pack & verify succeed with subgraphs format.
    stray_legacy.unlink()
    rc = bbpack.main([
        "pack",
        "--output", str(out),
        "--pack-id", "ming-npu-v79",
        "--model-id", "ming_dense",
        "--pack-version", "ming-v1",
        "--target-arch", "v79",
        "--accel-backend", "qnn",
        "--qnn-sdk-version", "2.48.40",
        "--min-app-version-code", "40001",
        "--model", str(qtts),
        "--accel-dir", str(accel),
        "--signing-key", str(priv),
    ])
    assert rc == 0
    capsys.readouterr()
    res = bbpack.verify_bbpack(out, public_key_hex=pub, require_signature=True)
    assert res["ok"] is True
    assert res["signatureVerified"] is True


def test_verify_rejects_signed_archive_with_undeclared_accel_file(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    import hashlib

    priv = tmp_path / "k.pem"
    bbpack.main(["keygen", "--private-key", str(priv)])
    pub = capsys.readouterr().out.strip()

    qtts_bytes = _make_qtts_bytes()
    graph_bytes = b"graph-bytes"
    stray_bytes = b'{"legacy": true}'

    graph_sha = hashlib.sha256(graph_bytes).hexdigest()
    bundle_bytes = json.dumps(
        {
            "schema_version": 1,
            "backend_id": "qnn",
            "files": {"graph.bin": graph_sha},
        }
    ).encode("utf-8")
    manifest = {
        "packSchemaVersion": 1,
        "packId": "broken-npu-v79",
        "modelId": "ming_dense",
        "packVersion": "ming-v1",
        "targetArch": "v79",
        "accelBackend": "qnn",
        "qnnSdkVersion": "2.48.40",
        "minAppVersionCode": 40001,
        "modelFile": "ming.qtts",
        "modelFp": "0123456789abcdef0123456789abcdef",
        "files": {
            "ming.qtts": hashlib.sha256(qtts_bytes).hexdigest(),
            "accel/qnn/accel_bundle_manifest.json": hashlib.sha256(bundle_bytes).hexdigest(),
            "accel/qnn/graph.bin": graph_sha,
            "accel/qnn/htp_manifest.json": hashlib.sha256(stray_bytes).hexdigest(),
        },
    }
    manifest_bytes = bbpack._canonical_manifest_bytes(manifest)
    sig_bytes = bbpack._sign_manifest_bytes(manifest_bytes, priv)
    broken = tmp_path / "broken.bbpack"
    with zipfile.ZipFile(broken, "w") as zf:
        zf.writestr("pack_manifest.json", manifest_bytes)
        zf.writestr("pack_manifest.sig", sig_bytes)
        zf.writestr("ming.qtts", qtts_bytes)
        zf.writestr("accel/qnn/accel_bundle_manifest.json", bundle_bytes)
        zf.writestr("accel/qnn/graph.bin", graph_bytes)
        zf.writestr("accel/qnn/htp_manifest.json", stray_bytes)

    with pytest.raises(bbpack.BbpackError, match="two-way file mismatch"):
        bbpack.verify_bbpack(broken, public_key_hex=pub, require_signature=True)


def _write_signed_archive(
    out_path: Path,
    priv_key: Path,
    qtts_bytes: bytes,
    accel_backend: str,
    target_arch: str,
    accel_entries: dict[str, bytes],
) -> None:
    import hashlib

    files_map = {"model.qtts": hashlib.sha256(qtts_bytes).hexdigest()}
    for name, payload in accel_entries.items():
        files_map[f"accel/{accel_backend}/{name}"] = hashlib.sha256(payload).hexdigest()
    manifest = {
        "packSchemaVersion": 1,
        "packId": f"{accel_backend}-parity-test",
        "modelId": "voxcpm2",
        "packVersion": "1.0.0",
        "targetArch": target_arch,
        "accelBackend": accel_backend,
        "qnnSdkVersion": "",
        "minAppVersionCode": 40001,
        "modelFile": "model.qtts",
        "modelFp": "0123456789abcdef0123456789abcdef",
        "files": files_map,
    }
    manifest_bytes = bbpack._canonical_manifest_bytes(manifest)
    sig_bytes = bbpack._sign_manifest_bytes(manifest_bytes, priv_key)
    with zipfile.ZipFile(out_path, "w") as zf:
        zf.writestr("pack_manifest.json", manifest_bytes)
        zf.writestr("pack_manifest.sig", sig_bytes)
        zf.writestr("model.qtts", qtts_bytes)
        for name, payload in accel_entries.items():
            zf.writestr(f"accel/{accel_backend}/{name}", payload)


def test_litert_tflite_two_way_bundle_manifest_parity(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    import hashlib

    priv = tmp_path / "k.pem"
    bbpack.main(["keygen", "--private-key", str(priv)])
    pub = capsys.readouterr().out.strip()

    qtts_bytes = _make_qtts_bytes()
    qtts = tmp_path / "model.qtts"
    qtts.write_bytes(qtts_bytes)

    tflite_bytes = b"TFL3_LOCDIT_PAYLOAD"
    tflite_sha = hashlib.sha256(tflite_bytes).hexdigest()
    extra_bytes = b"TFL3_EXTRA_UNDECLARED"
    wrong_sha = hashlib.sha256(b"OTHER_CONTENT").hexdigest()

    def _pack_litert(accel_dir: Path, out: Path) -> int:
        return bbpack.main([
            "pack",
            "--output", str(out),
            "--pack-id", "litert-parity",
            "--model-id", "voxcpm2",
            "--pack-version", "1.0.0",
            "--target-arch", "litert_npu",
            "--accel-backend", "litert",
            "--min-app-version-code", "40001",
            "--model", str(qtts),
            "--accel-dir", str(accel_dir),
            "--signing-key", str(priv),
        ])

    # 1. Valid LiteRT .tflite pack & verify (flat files map).
    valid_dir = tmp_path / "litert_valid"
    valid_dir.mkdir()
    (valid_dir / "locdit.tflite").write_bytes(tflite_bytes)
    valid_bundle = json.dumps(
        {
            "schema_version": 1,
            "backend_id": "litert",
            "files": {"locdit.tflite": tflite_sha},
        }
    ).encode("utf-8")
    (valid_dir / "accel_bundle_manifest.json").write_bytes(valid_bundle)
    valid_out = tmp_path / "litert_valid.bbpack"
    assert _pack_litert(valid_dir, valid_out) == 0
    capsys.readouterr()
    res = bbpack.verify_bbpack(valid_out, public_key_hex=pub, require_signature=True)
    assert res["ok"] is True
    assert res["accelBackend"] == "litert"
    assert res["signatureVerified"] is True

    # 2. Extra undeclared .tflite file rejected in both pack and verify.
    extra_dir = tmp_path / "litert_extra"
    extra_dir.mkdir()
    (extra_dir / "locdit.tflite").write_bytes(tflite_bytes)
    (extra_dir / "extra.tflite").write_bytes(extra_bytes)
    (extra_dir / "accel_bundle_manifest.json").write_bytes(valid_bundle)
    assert _pack_litert(extra_dir, tmp_path / "litert_extra_pack.bbpack") == 1
    assert "two-way file mismatch" in capsys.readouterr().err

    extra_arc = tmp_path / "litert_extra_verify.bbpack"
    _write_signed_archive(
        extra_arc,
        priv,
        qtts_bytes,
        "litert",
        "litert_npu",
        {
            "accel_bundle_manifest.json": valid_bundle,
            "locdit.tflite": tflite_bytes,
            "extra.tflite": extra_bytes,
        },
    )
    with pytest.raises(bbpack.BbpackError, match="two-way file mismatch"):
        bbpack.verify_bbpack(extra_arc, public_key_hex=pub, require_signature=True)

    # 3. Missing declared .tflite file rejected in both pack and verify.
    missing_bundle = json.dumps(
        {
            "schema_version": 1,
            "backend_id": "litert",
            "files": {
                "locdit.tflite": tflite_sha,
                "missing.tflite": wrong_sha,
            },
        }
    ).encode("utf-8")
    missing_dir = tmp_path / "litert_missing"
    missing_dir.mkdir()
    (missing_dir / "locdit.tflite").write_bytes(tflite_bytes)
    (missing_dir / "accel_bundle_manifest.json").write_bytes(missing_bundle)
    assert _pack_litert(missing_dir, tmp_path / "litert_missing_pack.bbpack") == 1
    assert "two-way file mismatch" in capsys.readouterr().err

    missing_arc = tmp_path / "litert_missing_verify.bbpack"
    _write_signed_archive(
        missing_arc,
        priv,
        qtts_bytes,
        "litert",
        "litert_npu",
        {
            "accel_bundle_manifest.json": missing_bundle,
            "locdit.tflite": tflite_bytes,
        },
    )
    with pytest.raises(bbpack.BbpackError, match="two-way file mismatch"):
        bbpack.verify_bbpack(missing_arc, public_key_hex=pub, require_signature=True)

    # 4. SHA-256 mismatch for .tflite file rejected in both pack and verify.
    bad_sha_bundle = json.dumps(
        {
            "schema_version": 1,
            "backend_id": "litert",
            "files": {"locdit.tflite": wrong_sha},
        }
    ).encode("utf-8")
    bad_sha_dir = tmp_path / "litert_bad_sha"
    bad_sha_dir.mkdir()
    (bad_sha_dir / "locdit.tflite").write_bytes(tflite_bytes)
    (bad_sha_dir / "accel_bundle_manifest.json").write_bytes(bad_sha_bundle)
    assert _pack_litert(bad_sha_dir, tmp_path / "litert_bad_sha_pack.bbpack") == 1
    assert "SHA-256 mismatch" in capsys.readouterr().err

    bad_sha_arc = tmp_path / "litert_bad_sha_verify.bbpack"
    _write_signed_archive(
        bad_sha_arc,
        priv,
        qtts_bytes,
        "litert",
        "litert_npu",
        {
            "accel_bundle_manifest.json": bad_sha_bundle,
            "locdit.tflite": tflite_bytes,
        },
    )
    with pytest.raises(bbpack.BbpackError, match="SHA-256 mismatch"):
        bbpack.verify_bbpack(bad_sha_arc, public_key_hex=pub, require_signature=True)

    # 5. Nested subdirectory and unsupported suffix rejected.
    nested_arc = tmp_path / "litert_nested.bbpack"
    _write_signed_archive(
        nested_arc,
        priv,
        qtts_bytes,
        "litert",
        "litert_npu",
        {
            "accel_bundle_manifest.json": valid_bundle,
            "locdit.tflite": tflite_bytes,
            "nested/sub.tflite": extra_bytes,
        },
    )
    with pytest.raises(bbpack.BbpackError, match="Unsupported accelerator entry path"):
        bbpack.verify_bbpack(nested_arc, public_key_hex=pub, require_signature=True)

    bad_ext_arc = tmp_path / "litert_bad_ext.bbpack"
    _write_signed_archive(
        bad_ext_arc,
        priv,
        qtts_bytes,
        "litert",
        "litert_npu",
        {
            "accel_bundle_manifest.json": valid_bundle,
            "locdit.tflite": tflite_bytes,
            "notes.txt": b"nope",
        },
    )
    with pytest.raises(bbpack.BbpackError, match="Unsupported accelerator entry path"):
        bbpack.verify_bbpack(bad_ext_arc, public_key_hex=pub, require_signature=True)

    # 6. Oversized accel_bundle_manifest.json (> 64 KiB) rejected during verify streaming.
    oversized_bundle = b" " * (bbpack.MAX_ACCEL_BUNDLE_MANIFEST_BYTES + 1)
    oversized_arc = tmp_path / "litert_oversized.bbpack"
    _write_signed_archive(
        oversized_arc,
        priv,
        qtts_bytes,
        "litert",
        "litert_npu",
        {
            "accel_bundle_manifest.json": oversized_bundle,
            "locdit.tflite": tflite_bytes,
        },
    )
    with pytest.raises(bbpack.BbpackError, match="exceeds 65536 bytes"):
        bbpack.verify_bbpack(oversized_arc, public_key_hex=pub, require_signature=True)


def _nested_extra_json(depth: int, leaf: str = "{}") -> str:
    return '{"x":' * depth + leaf + "}" * depth


@pytest.mark.parametrize(
    ("label", "extra_json", "expected_error"),
    [
        ("int64_overflow_pos", f',"n":{1 << 63}', "64-bit signed range"),
        ("int64_overflow_neg", f',"n":{-(1 << 63) - 1}', "64-bit signed range"),
        ("int_huge_digits", ',"n":' + "9" * 30, "64-bit signed range"),
        ("float_overflow_pos", ',"f":1e309', "Non-finite float"),
        ("float_overflow_neg", ',"f":-1e309', "Non-finite float"),
        ("depth_17_scalar_in_depth16_obj", ',"meta":' + _nested_extra_json(7, '{"a":1}'), "nesting too deep"),
        ("depth_17_empty_obj", ',"meta":' + _nested_extra_json(8, "{}"), "nesting too deep"),
        ("depth_17_array_elem", ',"meta":' + _nested_extra_json(7, "[1]"), "nesting too deep"),
        ("depth_extreme_recursion", ',"meta":' + _nested_extra_json(1200, "{}"), "nesting too deep"),
    ],
)
def test_bundle_manifest_numeric_range_and_depth_parity_rejections(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    label: str,
    extra_json: str,
    expected_error: str,
):
    import hashlib

    priv = tmp_path / "k.pem"
    bbpack.main(["keygen", "--private-key", str(priv)])
    pub = capsys.readouterr().out.strip()

    qtts_bytes = _make_qtts_bytes()
    qtts = tmp_path / "model.qtts"
    qtts.write_bytes(qtts_bytes)
    graph_bytes = b"TFL3_VALID"
    graph_sha = hashlib.sha256(graph_bytes).hexdigest()
    bundle_bytes = (
        '{"schema_version":1,"backend_id":"litert","files":{"locdit.tflite":"'
        + graph_sha
        + '"}'
        + extra_json
        + "}"
    ).encode("utf-8")

    accel_dir = tmp_path / f"accel_{label}"
    accel_dir.mkdir()
    (accel_dir / "locdit.tflite").write_bytes(graph_bytes)
    (accel_dir / "accel_bundle_manifest.json").write_bytes(bundle_bytes)
    rc = bbpack.main([
        "pack",
        "--output", str(tmp_path / f"{label}.bbpack"),
        "--pack-id", "parity-neg",
        "--model-id", "voxcpm2",
        "--pack-version", "1.0.0",
        "--target-arch", "litert_npu",
        "--accel-backend", "litert",
        "--model", str(qtts),
        "--accel-dir", str(accel_dir),
        "--signing-key", str(priv),
    ])
    assert rc == 1
    assert expected_error in capsys.readouterr().err

    arc = tmp_path / f"{label}_verify.bbpack"
    _write_signed_archive(
        arc,
        priv,
        qtts_bytes,
        "litert",
        "litert_npu",
        {
            "accel_bundle_manifest.json": bundle_bytes,
            "locdit.tflite": graph_bytes,
        },
    )
    with pytest.raises(bbpack.BbpackError, match=expected_error):
        bbpack.verify_bbpack(arc, public_key_hex=pub, require_signature=True)


@pytest.mark.parametrize(
    ("label", "extra_json"),
    [
        ("int64_max", f',"n":{(1 << 63) - 1}'),
        ("int64_min", f',"n":{-(1 << 63)}'),
        ("depth_16_empty_obj_boundary", ',"meta":' + _nested_extra_json(7, "{}")),
        ("depth_16_empty_arr_boundary", ',"meta":' + _nested_extra_json(7, "[]")),
    ],
)
def test_bundle_manifest_numeric_range_and_depth_exact_boundaries_accepted(
    label: str,
    extra_json: str,
):
    import hashlib

    graph_sha = hashlib.sha256(b"ok").hexdigest()
    bundle_bytes = (
        '{"schema_version":1,"backend_id":"litert","files":{"locdit.tflite":"'
        + graph_sha
        + '"}'
        + extra_json
        + "}"
    ).encode("utf-8")
    files_map = {
        "model.qtts": hashlib.sha256(b"qtts").hexdigest(),
        "accel/litert/accel_bundle_manifest.json": hashlib.sha256(bundle_bytes).hexdigest(),
        "accel/litert/locdit.tflite": graph_sha,
    }
    bbpack._validate_accel_bundle_manifest("litert", files_map, bundle_bytes)


@pytest.mark.parametrize(
    ("accel_backend", "target_arch", "asset_name"),
    [
        ("qnn", "v79", "graph.bin"),
        ("litert", "litert_npu", "locdit.tflite"),
    ],
)
def test_zero_byte_accel_asset_rejected_in_pack_and_verify(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    accel_backend: str,
    target_arch: str,
    asset_name: str,
):
    import hashlib

    priv = tmp_path / "k.pem"
    bbpack.main(["keygen", "--private-key", str(priv)])
    pub = capsys.readouterr().out.strip()

    qtts_bytes = _make_qtts_bytes()
    qtts = tmp_path / "model.qtts"
    qtts.write_bytes(qtts_bytes)

    empty_sha = hashlib.sha256(b"").hexdigest()
    bundle_bytes = json.dumps(
        {
            "schema_version": 1,
            "backend_id": accel_backend,
            "files": {asset_name: empty_sha},
        }
    ).encode("utf-8")

    accel_dir = tmp_path / f"empty_{accel_backend}"
    accel_dir.mkdir()
    (accel_dir / asset_name).write_bytes(b"")
    (accel_dir / "accel_bundle_manifest.json").write_bytes(bundle_bytes)

    rc = bbpack.main([
        "pack",
        "--output", str(tmp_path / f"empty_{accel_backend}.bbpack"),
        "--pack-id", f"empty-{accel_backend}",
        "--model-id", "voxcpm2",
        "--pack-version", "1.0.0",
        "--target-arch", target_arch,
        "--accel-backend", accel_backend,
        "--model", str(qtts),
        "--accel-dir", str(accel_dir),
        "--signing-key", str(priv),
    ])
    assert rc == 1
    assert "Empty accelerator entry rejected" in capsys.readouterr().err

    arc = tmp_path / f"empty_{accel_backend}_verify.bbpack"
    _write_signed_archive(
        arc,
        priv,
        qtts_bytes,
        accel_backend,
        target_arch,
        {
            "accel_bundle_manifest.json": bundle_bytes,
            asset_name: b"",
        },
    )
    with pytest.raises(bbpack.BbpackError, match="Empty accelerator entry rejected"):
        bbpack.verify_bbpack(arc, public_key_hex=pub, require_signature=True)


def test_verify_and_inspect_legacy_signed_pack_with_prosody_dir(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
):
    import hashlib

    priv = tmp_path / "signing.pem"
    rc = bbpack.main(["keygen", "--private-key", str(priv)])
    assert rc == 0
    pub_hex = capsys.readouterr().out.strip()

    qtts_bytes = _make_qtts_bytes()
    accel_dir = _make_accel_dir(tmp_path)
    graph_bytes = (accel_dir / "graph.bin").read_bytes()
    bundle_bytes = (accel_dir / "accel_bundle_manifest.json").read_bytes()
    prosody_bytes = b"inert-legacy-prosody-payload"

    files_map = {
        "accel/qnn/accel_bundle_manifest.json": hashlib.sha256(bundle_bytes).hexdigest(),
        "accel/qnn/graph.bin": hashlib.sha256(graph_bytes).hexdigest(),
        "model.qtts": hashlib.sha256(qtts_bytes).hexdigest(),
        "prosody/director.qtts.bin": hashlib.sha256(prosody_bytes).hexdigest(),
    }
    manifest = {
        "accelBackend": "qnn",
        "files": files_map,
        "minAppVersionCode": 400,
        "modelFile": "model.qtts",
        "modelFp": "0123456789abcdef0123456789abcdef",
        "modelId": "voxcpm2",
        "packId": "voxcpm2-legacy-v79",
        "packSchemaVersion": 1,
        "packVersion": "model-v3",
        "qnnSdkVersion": "2.48.40",
        "targetArch": "v79",
    }
    manifest_bytes = json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode("utf-8")
    sig_bytes = bbpack._sign_manifest_bytes(manifest_bytes, priv)

    arc = tmp_path / "legacy-prosody.bbpack"
    with zipfile.ZipFile(arc, "w") as zf:
        zf.writestr("pack_manifest.json", manifest_bytes, compress_type=zipfile.ZIP_DEFLATED)
        zf.writestr("pack_manifest.sig", sig_bytes, compress_type=zipfile.ZIP_DEFLATED)
        zf.writestr("model.qtts", qtts_bytes, compress_type=zipfile.ZIP_STORED)
        zf.writestr("accel/qnn/graph.bin", graph_bytes, compress_type=zipfile.ZIP_DEFLATED)
        zf.writestr("accel/qnn/accel_bundle_manifest.json", bundle_bytes, compress_type=zipfile.ZIP_DEFLATED)
        zf.writestr("prosody/director.qtts.bin", prosody_bytes, compress_type=zipfile.ZIP_DEFLATED)

    res = bbpack.verify_bbpack(arc, public_key_hex=pub_hex, require_signature=True)
    assert res["ok"] is True
    assert res["signed"] is True
    assert res["signatureVerified"] is True
    assert res["packId"] == "voxcpm2-legacy-v79"

    rc = bbpack.main(["inspect", str(arc), "--public-key", pub_hex])
    assert rc == 0
    inspected = json.loads(capsys.readouterr().out)
    assert inspected["signatureValid"] is True
    assert "prosody/director.qtts.bin" in inspected["manifest"]["files"]

    # Creating new packs with --prosody-dir remains removed.
    with pytest.raises(SystemExit):
        bbpack.main([
            "pack",
            "--output", str(tmp_path / "new.bbpack"),
            "--pack-id", "p",
            "--model-id", "m",
            "--pack-version", "v1",
            "--target-arch", "cpu",
            "--model", str(tmp_path / "missing.qtts"),
            "--prosody-dir", str(tmp_path),
        ])


def test_bundle_manifest_64kib_boundary_and_capability_contract(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    import hashlib

    assert bbpack.MAX_ACCEL_BUNDLE_MANIFEST_BYTES == 65536
    assert bbpack.MAX_MANIFEST_BYTES == 256 * 1024

    priv = tmp_path / "cap.pem"
    bbpack.main(["keygen", "--private-key", str(priv)])
    pub = capsys.readouterr().out.strip()
    qtts_bytes = _make_qtts_bytes()
    graph_bytes = b"graph-payload"
    graph_sha = hashlib.sha256(graph_bytes).hexdigest()

    def _check_bundle(backend: str, arch: str, fname: str, payload: bytes, extra: dict) -> None:
        base = {"schema_version": 1, "backend_id": backend, "files": {fname: hashlib.sha256(payload).hexdigest()}}
        base.update(extra)
        bundle = json.dumps(base).encode("utf-8")
        arc = tmp_path / f"{backend}_{abs(hash(bundle)) & 0xFFFF}.bbpack"
        _write_signed_archive(
            arc, priv, qtts_bytes, backend, arch,
            {"accel_bundle_manifest.json": bundle, fname: payload},
        )
        assert bbpack.verify_bbpack(arc, public_key_hex=pub, require_signature=True)["ok"] is True

    # 1. Exact 65536 accepted, 65537 rejected.
    base_bytes = json.dumps(
        {"schema_version": 1, "backend_id": "qnn", "files": {"graph.bin": graph_sha}}
    ).encode("utf-8")
    exact_64k = base_bytes + b" " * (65536 - len(base_bytes))
    assert len(exact_64k) == 65536
    arc_64k = tmp_path / "exact64k.bbpack"
    _write_signed_archive(
        arc_64k, priv, qtts_bytes, "qnn", "v73",
        {"accel_bundle_manifest.json": exact_64k, "graph.bin": graph_bytes},
    )
    assert bbpack.verify_bbpack(arc_64k, public_key_hex=pub, require_signature=True)["ok"] is True

    arc_over = tmp_path / "over64k.bbpack"
    _write_signed_archive(
        arc_over, priv, qtts_bytes, "qnn", "v73",
        {"accel_bundle_manifest.json": exact_64k + b" ", "graph.bin": graph_bytes},
    )
    with pytest.raises(bbpack.BbpackError, match="exceeds 65536 bytes"):
        bbpack.verify_bbpack(arc_over, public_key_hex=pub, require_signature=True)

    # 2. Legacy replay without requires/graph_variant + valid explicit capability contracts.
    _check_bundle("qnn", "v73", "graph.bin", graph_bytes, {"target_tag": "qnn:v73", "compile_options": {"htp_arch": "v73", "fp16_precision": True}})
    _check_bundle("litert", "litert_npu", "m.tflite", b"TFL3", {"target_tag": "litert:npu"})
    _check_bundle("qnn", "v73", "graph.bin", graph_bytes, {"graph_variant": "int_only", "requires": {"fp16": False, "min_vtcm_mb": 4}, "compile_options": {"htp_arch": "v73", "fp16_precision": False}})
    _check_bundle("qnn", "v85", "graph.bin", graph_bytes, {"graph_variant": "fp16_mixed", "requires": {"fp16": True, "min_vtcm_mb": 12}})

    # 3. Invalid types, unknown keys, bool-as-int, and contradictions rejected.
    files_qnn = {"accel/qnn/graph.bin": graph_sha, "accel/qnn/accel_bundle_manifest.json": "0" * 64}
    files_lt = {"accel/litert/m.tflite": graph_sha, "accel/litert/accel_bundle_manifest.json": "0" * 64}
    for backend, fmap, extra in [
        ("qnn", files_qnn, {"graph_variant": "bf16"}),
        ("qnn", files_qnn, {"graph_variant": None}),
        ("qnn", files_qnn, {"requires": None}),
        ("qnn", files_qnn, {"requires": ["fp16"]}),
        ("qnn", files_qnn, {"requires": {"extra": True}}),
        ("qnn", files_qnn, {"requires": {"fp16": 1}}),
        ("qnn", files_qnn, {"requires": {"min_vtcm_mb": True}}),
        ("qnn", files_qnn, {"requires": {"min_vtcm_mb": False}}),
        ("qnn", files_qnn, {"requires": {"min_vtcm_mb": -1}}),
        ("qnn", files_qnn, {"requires": {"min_vtcm_mb": 65}}),
        ("qnn", files_qnn, {"requires": {"min_vtcm_mb": 4.0}}),
        ("qnn", files_qnn, {"compile_options": "bad"}),
        ("qnn", files_qnn, {"compile_options": {"fp16_precision": "true"}}),
        ("qnn", files_qnn, {"graph_variant": "int_only", "requires": {"fp16": True}}),
        ("qnn", files_qnn, {"graph_variant": "fp16_mixed", "requires": {"fp16": False}}),
        ("qnn", files_qnn, {"compile_options": {"fp16_precision": False}, "requires": {"fp16": True}}),
        ("qnn", files_qnn, {"compile_options": {"fp16_precision": False}, "graph_variant": "fp16_mixed"}),
        ("qnn", files_qnn, {"compile_options": {"htp_arch": "v73", "fp16_precision": False}}),
        ("qnn", files_qnn, {"compile_options": {"fp16_precision": True}, "requires": {"fp16": False}}),
        ("qnn", files_qnn, {"compile_options": {"fp16_precision": True}, "graph_variant": "int_only"}),
        ("litert", files_lt, {"requires": {"min_vtcm_mb": 4}}),
        ("litert", files_lt, {"compile_options": {"htp_arch": "v73"}}),
        ("litert", files_lt, {"graph_variant": "int_only"}),
        ("litert", files_lt, {"target_tag": "qnn:v73"}),
        ("qnn", files_qnn, {"backend_id": None}),
    ]:
        fname = "graph.bin" if backend == "qnn" else "m.tflite"
        raw = json.dumps({"schema_version": 1, "backend_id": backend, "files": {fname: graph_sha}, **extra}).encode("utf-8")
        with pytest.raises(bbpack.BbpackError):
            bbpack._validate_accel_bundle_manifest(backend, fmap, raw)

    # P2-4: reject raw negative-zero literal in requires.min_vtcm_mb.
    neg_zero_raw = (
        f'{{"schema_version":1,"backend_id":"qnn","requires":{{"min_vtcm_mb":-0}},"files":{{"graph.bin":"{graph_sha}"}}}}'
    ).encode("utf-8")
    with pytest.raises(bbpack.BbpackError):
        bbpack._validate_accel_bundle_manifest("qnn", files_qnn, neg_zero_raw)
    # P1-1 valid explicit requires.fp16=false with compile_options.fp16_precision=false.
    _check_bundle("qnn", "v73", "graph.bin", graph_bytes, {"requires": {"fp16": False}, "compile_options": {"htp_arch": "v73", "fp16_precision": False}})


def _write_mlmodelc_dir(base: Path, name: str, *, extra_files: dict[str, bytes] | None = None) -> None:
    d = base / name
    (d / "weights").mkdir(parents=True, exist_ok=True)
    (d / "metadata.json").write_bytes(b'{"ok":true}')
    (d / "model.mil").write_bytes(b"program(1.0) {}")
    (d / "weights" / "weight.bin").write_bytes(b"WEIGHTDATA")
    if extra_files:
        for rel, payload in extra_files.items():
            target = d / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(payload)


def _make_coreml_accel_dir(
    root: Path,
    *,
    subgraphs_mode: str = "list",
    with_dspark: bool = True,
    with_split_dit2: bool = True,
    model_fp: str | None = "0123456789abcdef0123456789abcdef",
    vocoder: str = "vocoder_256",
    drop_subgraphs: tuple[str, ...] = (),
    drop_audits: tuple[str, ...] = (),
    extra_manifest: dict | None = None,
    extra_ace: dict | None = None,
) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    ids = list(sorted(bbpack._COREML_BASE_REQUIRED_SUBGRAPHS))
    if with_dspark:
        ids.extend(sorted(bbpack._COREML_DSPARK_EXTRA_SUBGRAPHS))
    ids = [sg for sg in ids if sg not in drop_subgraphs]
    for sg in ids:
        if sg not in drop_audits:
            (root / f"{sg}.audit.json").write_bytes(b'{"inputs":{},"outputs":{}}')
        if sg == "dit2" and with_split_dit2:
            _write_mlmodelc_dir(root, "dit2_a.mlmodelc")
            _write_mlmodelc_dir(root, "dit2_b.mlmodelc")
        else:
            _write_mlmodelc_dir(root, f"{sg}.mlmodelc")
    if with_dspark:
        _write_mlmodelc_dir(root, "dspark_append.mlmodelc")
        (root / "dspark_markov.bin").write_bytes(b"ACMK0001dummy")
    if vocoder:
        _write_mlmodelc_dir(root, f"{vocoder}.mlmodelc")

    ace_bundle: dict = {
        "varlen": True,
        "capacity": 1152,
        "frames": 256,
        "prompt_max": 256,
        "lyrics_max": 384,
        "text_budget": 510,
        "dit_seq": 768,
        "prefill": 16,
    }
    if with_dspark:
        ace_bundle["dspark"] = {
            "block_size": 8,
            "verify_n": 8,
            "append_seq": 1,
            "markov_asset": "dspark_markov.bin",
        }
    if extra_ace:
        ace_bundle.update(extra_ace)

    subgraphs_val: list | dict = ids if subgraphs_mode == "list" else {sg: {} for sg in ids}
    manifest: dict = {
        "schema_version": 1,
        "backend_id": "coreml",
        "target_tag": "coreml:ane",
        "ace_bundle": ace_bundle,
        "subgraphs": subgraphs_val,
    }
    if model_fp is not None:
        manifest["model_fp"] = model_fp
    if extra_manifest:
        manifest.update(extra_manifest)
    (root / "accel_bundle_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return root


def test_coreml_pack_sign_verify_list_dict_shards_and_over_512_entries(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    priv = tmp_path / "coreml.pem"
    bbpack.main(["keygen", "--private-key", str(priv)])
    pub = capsys.readouterr().out.strip()

    qtts = tmp_path / "ace.qtts"
    qtts.write_bytes(_make_qtts_bytes())

    # 1. List subgraphs + _a/_b split dit2 + dspark_append + dspark_markov + >512 entries.
    accel_list = _make_coreml_accel_dir(tmp_path / "coreml_list", subgraphs_mode="list")
    many_dir = accel_list / "prompt0.mlmodelc" / "shards"
    many_dir.mkdir(parents=True)
    for i in range(520):
        (many_dir / f"s{i:04d}.bin").write_bytes(b"ok")

    out_list = tmp_path / "coreml-list.bbpack"
    rc = bbpack.main([
        "pack",
        "--output", str(out_list),
        "--pack-id", "ace-coreml-ane",
        "--model-id", "ace_music",
        "--pack-version", "1.0.0",
        "--target-arch", "ane",
        "--accel-backend", "coreml",
        "--model", str(qtts),
        "--accel-dir", str(accel_list),
        "--signing-key", str(priv),
    ])
    assert rc == 0
    capsys.readouterr()

    with zipfile.ZipFile(out_list, "r") as zf:
        infos = zf.infolist()
        assert len(infos) > bbpack.MAX_ZIP_ENTRIES
        assert len(infos) <= bbpack.MAX_COREML_ZIP_ENTRIES
        for info in infos:
            if info.filename.startswith("accel/coreml/"):
                assert ((info.external_attr >> 16) & 0o777) == 0o644

    res = bbpack.verify_bbpack(out_list, public_key_hex=pub, require_signature=True)
    assert res["ok"] is True
    assert res["signatureVerified"] is True
    assert res["accelBackend"] == "coreml"
    assert res["targetArch"] == "ane"

    # 2. Dict subgraphs format + vocoder_128 + no dspark.
    accel_dict = _make_coreml_accel_dir(
        tmp_path / "coreml_dict",
        subgraphs_mode="dict",
        with_dspark=False,
        with_split_dit2=False,
        vocoder="vocoder_128",
    )
    out_dict = tmp_path / "coreml-dict.bbpack"
    rc = bbpack.main([
        "pack",
        "--output", str(out_dict),
        "--pack-id", "ace-coreml-dict",
        "--model-id", "ace_music",
        "--pack-version", "1.0.0",
        "--target-arch", "ane",
        "--accel-backend", "coreml",
        "--model", str(qtts),
        "--accel-dir", str(accel_dict),
        "--signing-key", str(priv),
    ])
    assert rc == 0
    assert bbpack.verify_bbpack(out_dict, public_key_hex=pub, require_signature=True)["ok"] is True

    # 3. Android (qnn) archive with >512 entries must still be rejected by verify_bbpack.
    import hashlib
    qtts_bytes = _make_qtts_bytes()
    qnn_files = {"accel_bundle_manifest.json": b"", "g0.bin": b"g"}
    fmap = {"g0.bin": hashlib.sha256(b"g").hexdigest()}
    for i in range(512):
        name = f"extra_{i:03d}.bin"
        qnn_files[name] = b"x"
        fmap[name] = hashlib.sha256(b"x").hexdigest()
    qnn_files["accel_bundle_manifest.json"] = json.dumps(
        {"schema_version": 1, "backend_id": "qnn", "files": fmap}
    ).encode("utf-8")
    qnn_over = tmp_path / "qnn_over_512.bbpack"
    _write_signed_archive(qnn_over, priv, qtts_bytes, "qnn", "v79", qnn_files)
    with pytest.raises(bbpack.BbpackError, match="exceeds limit"):
        bbpack.verify_bbpack(qnn_over, public_key_hex=pub, require_signature=True)


def test_coreml_negative_security_and_manifest_guards(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    priv = tmp_path / "sec.pem"
    bbpack.main(["keygen", "--private-key", str(priv)])
    pub = capsys.readouterr().out.strip()
    qtts = tmp_path / "ace.qtts"
    qtts_bytes = _make_qtts_bytes()
    qtts.write_bytes(qtts_bytes)

    def _try_pack(accel_dir: Path, *, target_arch: str = "ane", name: str = "bad.bbpack") -> int:
        return bbpack.main([
            "pack",
            "--output", str(tmp_path / name),
            "--pack-id", "coreml-neg",
            "--model-id", "ace_music",
            "--pack-version", "1.0.0",
            "--target-arch", target_arch,
            "--accel-backend", "coreml",
            "--model", str(qtts),
            "--accel-dir", str(accel_dir),
            "--signing-key", str(priv),
        ])

    # Wrong targetArch
    d_arch = _make_coreml_accel_dir(tmp_path / "d_arch")
    assert _try_pack(d_arch, target_arch="v79") == 1

    # .dylib file rejected
    d_dylib = _make_coreml_accel_dir(tmp_path / "d_dylib")
    (d_dylib / "prompt0.mlmodelc" / "evil.dylib").write_bytes(b"data")
    assert _try_pack(d_dylib) == 1

    # Mach-O magic inside .bin rejected
    d_macho = _make_coreml_accel_dir(tmp_path / "d_macho")
    (d_macho / "prompt0.mlmodelc" / "weights" / "weight.bin").write_bytes(b"\xcf\xfa\xed\xfe\x00\x00\x00\x00")
    assert _try_pack(d_macho) == 1

    # ELF magic inside .bin rejected
    d_elf = _make_coreml_accel_dir(tmp_path / "d_elf")
    (d_elf / "prompt0.mlmodelc" / "weights" / "weight.bin").write_bytes(b"\x7fELF\x02\x01\x01\x00")
    assert _try_pack(d_elf) == 1

    # Shebang script magic inside .bin rejected
    d_sh = _make_coreml_accel_dir(tmp_path / "d_sh")
    (d_sh / "prompt0.mlmodelc" / "weights" / "weight.bin").write_bytes(b"#!/bin/sh\necho hi")
    assert _try_pack(d_sh) == 1

    # Executable permission bit rejected on pack
    d_exec = _make_coreml_accel_dir(tmp_path / "d_exec")
    os.chmod(d_exec / "prompt0.mlmodelc" / "weights" / "weight.bin", 0o755)
    assert _try_pack(d_exec) == 1

    # Executable permission bit also rejected on verify_bbpack
    d_good = _make_coreml_accel_dir(tmp_path / "d_good")
    entries_exec: dict[str, bytes] = {}
    for p in sorted(d_good.rglob("*")):
        if p.is_file():
            entries_exec[p.relative_to(d_good).as_posix()] = p.read_bytes()
    exec_zip = tmp_path / "exec_attr.bbpack"
    _write_signed_archive(exec_zip, priv, qtts_bytes, "coreml", "ane", entries_exec)
    exec_zip_tampered = tmp_path / "exec_attr_bad.bbpack"
    with zipfile.ZipFile(exec_zip, "r") as zin, zipfile.ZipFile(exec_zip_tampered, "w") as zout:
        for info in zin.infolist():
            data = zin.read(info.filename)
            if info.filename.endswith("weight.bin"):
                info.external_attr = (stat.S_IFREG | 0o755) << 16
            zout.writestr(info, data)
    with pytest.raises(bbpack.BbpackError, match="Executable permission"):
        bbpack.verify_bbpack(exec_zip_tampered, public_key_hex=pub, require_signature=True)

    # Excess nesting depth (> MAX_MLMODELC_DEPTH) rejected
    d_depth = _make_coreml_accel_dir(tmp_path / "d_depth")
    deep = d_depth / "prompt0.mlmodelc"
    for i in range(bbpack.MAX_MLMODELC_DEPTH + 1):
        deep = deep / f"d{i}"
    deep.mkdir(parents=True)
    (deep / "leaf.bin").write_bytes(b"ok")
    assert _try_pack(d_depth) == 1

    # Zero-byte file rejected
    d_empty = _make_coreml_accel_dir(tmp_path / "d_empty")
    (d_empty / "prompt0.mlmodelc" / "empty.bin").write_bytes(b"")
    assert _try_pack(d_empty) == 1

    # model_fp mismatch rejected
    d_fp = _make_coreml_accel_dir(tmp_path / "d_fp", model_fp="f" * 32)
    assert _try_pack(d_fp) == 1

    # Stray undeclared .mlmodelc directory rejected
    d_stray = _make_coreml_accel_dir(tmp_path / "d_stray")
    _write_mlmodelc_dir(d_stray, "sneaky.mlmodelc")
    assert _try_pack(d_stray) == 1

    # Stray top-level file rejected
    d_misc = _make_coreml_accel_dir(tmp_path / "d_misc")
    (d_misc / "notes.txt").write_bytes(b"hi")
    assert _try_pack(d_misc) == 1

    # Missing vocoder rejected
    d_novoc = _make_coreml_accel_dir(tmp_path / "d_novoc", vocoder="")
    assert _try_pack(d_novoc) == 1

    # Mixing base dit2.mlmodelc with dit2_a/dit2_b rejected
    d_mix = _make_coreml_accel_dir(tmp_path / "d_mix")
    _write_mlmodelc_dir(d_mix, "dit2.mlmodelc")
    assert _try_pack(d_mix) == 1

    # Non-chainable subgraph split (music0_a / music0_b) rejected
    d_badsplit = _make_coreml_accel_dir(tmp_path / "d_badsplit")
    import shutil
    shutil.rmtree(d_badsplit / "music0.mlmodelc")
    _write_mlmodelc_dir(d_badsplit, "music0_a.mlmodelc")
    _write_mlmodelc_dir(d_badsplit, "music0_b.mlmodelc")
    assert _try_pack(d_badsplit) == 1

    # short_dit rejected (object, false, 0, {} on either root or ace_bundle)
    for label, root_extra, ace_extra in [
        ("short_dit_obj", {}, {"short_dit": {"frames": 128, "dit_seq": 640}}),
        ("short_dit_false", {}, {"short_dit": False}),
        ("short_dit_zero", {}, {"short_dit": 0}),
        ("short_dit_root_false", {"short_dit": False}, {}),
        ("short_dit_root_zero", {"short_dit": 0}, {}),
    ]:
        d_short = _make_coreml_accel_dir(
            tmp_path / f"d_{label}", extra_manifest=root_extra, extra_ace=ace_extra
        )
        assert _try_pack(d_short, name=f"{label}.bbpack") == 1, label

    # dspark non-Option usize fields reject null (matching Rust serde_json)
    for field in ("layers", "kv_heads", "head_dim", "width"):
        d_null_ds = _make_coreml_accel_dir(
            tmp_path / f"d_null_ds_{field}",
            extra_ace={
                "dspark": {
                    "block_size": 8,
                    "verify_n": 8,
                    "append_seq": 1,
                    "markov_asset": "dspark_markov.bin",
                    field: None,
                }
            },
        )
        assert _try_pack(d_null_ds, name=f"null_ds_{field}.bbpack") == 1, field

    # Non-standard JSON constants (NaN / Infinity / -Infinity) rejected in audit JSON
    for label, payload in [
        ("audit_nan", b'{"x": NaN}'),
        ("audit_inf", b'{"x": Infinity}'),
        ("audit_ninf", b'{"x": -Infinity}'),
    ]:
        d_bad_audit = _make_coreml_accel_dir(tmp_path / f"d_{label}")
        (d_bad_audit / "music0.audit.json").write_bytes(payload)
        assert _try_pack(d_bad_audit, name=f"{label}.bbpack") == 1, label

    # Orphaned .audit.json not declared in subgraphs rejected
    d_orphan_audit = _make_coreml_accel_dir(tmp_path / "d_orphan_audit")
    (d_orphan_audit / "orphan.audit.json").write_bytes(b'{"inputs":{}}')
    assert _try_pack(d_orphan_audit, name="orphan_audit.bbpack") == 1

    # Physical asset ids (dspark_append / vocoder_256* / vocoder_128) must not be declared in logical subgraphs
    for reserved_id in ("dspark_append", "vocoder_256", "vocoder_256_a", "vocoder_256_b", "vocoder_128"):
        d_reserved = _make_coreml_accel_dir(tmp_path / f"d_res_{reserved_id}")
        man_path = d_reserved / "accel_bundle_manifest.json"
        man_obj = json.loads(man_path.read_text(encoding="utf-8"))
        man_obj["subgraphs"].append(reserved_id)
        man_path.write_text(json.dumps(man_obj), encoding="utf-8")
        (d_reserved / f"{reserved_id}.audit.json").write_bytes(b'{"inputs":{}}')
        if reserved_id == "vocoder_128":
            _write_mlmodelc_dir(d_reserved, "vocoder_128.mlmodelc")
        assert _try_pack(d_reserved, name=f"res_{reserved_id}.bbpack") == 1, reserved_id

    # varlen=false rejected
    d_novar = _make_coreml_accel_dir(tmp_path / "d_novar", extra_ace={"varlen": False})
    assert _try_pack(d_novar) == 1

    # Missing model_fp rejected
    d_nofp = _make_coreml_accel_dir(tmp_path / "d_nofp", model_fp=None)
    assert _try_pack(d_nofp) == 1

    # Missing required base subgraph (`write`) rejected
    d_missing_base = _make_coreml_accel_dir(
        tmp_path / "d_missing_base", with_dspark=False, drop_subgraphs=("write",)
    )
    assert _try_pack(d_missing_base) == 1

    # Missing required DSpark subgraph (`dspark_draft`) rejected
    d_missing_ds = _make_coreml_accel_dir(
        tmp_path / "d_missing_ds", with_dspark=True, drop_subgraphs=("dspark_draft",)
    )
    assert _try_pack(d_missing_ds) == 1

    # Missing required `<id>.audit.json` rejected in pack & verify
    d_noaudit = _make_coreml_accel_dir(
        tmp_path / "d_noaudit", drop_audits=("music0",)
    )
    assert _try_pack(d_noaudit) == 1
    noaudit_entries = {
        p.relative_to(d_noaudit).as_posix(): p.read_bytes()
        for p in sorted(d_noaudit.rglob("*"))
        if p.is_file()
    }
    noaudit_zip = tmp_path / "noaudit_verify.bbpack"
    _write_signed_archive(noaudit_zip, priv, qtts_bytes, "coreml", "ane", noaudit_entries)
    with pytest.raises(bbpack.BbpackError, match="audit JSON"):
        bbpack.verify_bbpack(noaudit_zip, public_key_hex=pub, require_signature=True)

    # Invalid dit_seq / dimensions / runtime parameters rejected
    for label, ace_override in [
        ("bad_dit_seq", {"dit_seq": 999}),
        ("bad_capacity", {"capacity": 4}),
        ("cap_le_frames", {"capacity": 256, "frames": 256}),
        ("bad_prefill", {"prefill": 12}),
        ("bad_loop_depth", {"loop_depth": 3}),
        ("bad_dit_steps", {"dit_steps": 65}),
        ("bad_dit_cache", {"dit_cache": 1}),
        ("bad_tokens", {"tokens": 2000}),
        ("bad_dspark_block", {"dspark": {"block_size": 4, "verify_n": 8, "markov_asset": "dspark_markov.bin"}}),
    ]:
        d_bad_dim = _make_coreml_accel_dir(
            tmp_path / f"d_{label}", extra_ace=ace_override
        )
        assert _try_pack(d_bad_dim, name=f"{label}.bbpack") == 1, label

    # FAT64 Mach-O magic numbers (BE and LE) rejected
    for label, magic in [
        ("fat64_be", b"\xca\xfe\xba\xbf\x00\x00\x00\x01"),
        ("fat64_le", b"\xbf\xba\xfe\xca\x01\x00\x00\x00"),
    ]:
        d_fat64 = _make_coreml_accel_dir(tmp_path / f"d_{label}")
        (d_fat64 / "prompt0.mlmodelc" / "weights" / "weight.bin").write_bytes(magic)
        assert _try_pack(d_fat64, name=f"{label}.bbpack") == 1, label

    # voices/ and prosody/ entries rejected for CoreML in both pack and verify
    voices_dir = tmp_path / "voices_for_coreml"
    voices_dir.mkdir()
    (voices_dir / "voice.bin").write_bytes(b"voice-data")
    assert bbpack.main([
        "pack",
        "--output", str(tmp_path / "coreml_voices.bbpack"),
        "--pack-id", "coreml-voices-neg",
        "--model-id", "ace_music",
        "--pack-version", "1.0.0",
        "--target-arch", "ane",
        "--accel-backend", "coreml",
        "--model", str(qtts),
        "--accel-dir", str(d_good),
        "--voices-dir", str(voices_dir),
        "--signing-key", str(priv),
    ]) == 1

    import hashlib
    for forbidden_rel in ("voices/voice.bin", "prosody/director.bin"):
        fmap = {"model.qtts": hashlib.sha256(qtts_bytes).hexdigest()}
        payloads: dict[str, bytes] = {}
        for p in sorted(d_good.rglob("*")):
            if p.is_file():
                rel = f"accel/coreml/{p.relative_to(d_good).as_posix()}"
                data = p.read_bytes()
                fmap[rel] = hashlib.sha256(data).hexdigest()
                payloads[rel] = data
        payloads[forbidden_rel] = b"forbidden-payload"
        fmap[forbidden_rel] = hashlib.sha256(b"forbidden-payload").hexdigest()
        man = {
            "packSchemaVersion": 1,
            "packId": "coreml-forbid",
            "modelId": "ace_music",
            "packVersion": "1.0.0",
            "targetArch": "ane",
            "accelBackend": "coreml",
            "qnnSdkVersion": "",
            "minAppVersionCode": 40001,
            "modelFile": "model.qtts",
            "modelFp": "0123456789abcdef0123456789abcdef",
            "files": fmap,
        }
        man_bytes = bbpack._canonical_manifest_bytes(man)
        sig_bytes = bbpack._sign_manifest_bytes(man_bytes, priv)
        bad_zip = tmp_path / f"forbid_{forbidden_rel.replace('/', '_')}.bbpack"
        with zipfile.ZipFile(bad_zip, "w") as zf:
            zf.writestr("pack_manifest.json", man_bytes)
            zf.writestr("pack_manifest.sig", sig_bytes)
            zf.writestr("model.qtts", qtts_bytes)
            for rel, data in payloads.items():
                zf.writestr(rel, data)
        with pytest.raises(bbpack.BbpackError, match="not allowed"):
            bbpack.verify_bbpack(bad_zip, public_key_hex=pub, require_signature=True)

    # Audit JSON rejects float overflow (1e400), excessive nesting depth, and oversized integers
    for bad_audit_label, bad_audit_bytes in [
        ("overflow_float", b'{"score": 1e400}'),
        ("deep_nest", b'{"a":' * 20 + b'1' + b'}' * 20),
        ("huge_int", b'{"n": ' + b'9' * 5000 + b'}'),
    ]:
        with pytest.raises(bbpack.BbpackError):
            bbpack._validate_coreml_audit_json(bad_audit_bytes, f"{bad_audit_label}.audit.json")


def _make_16slot_coreml_accel_dir(
    root: Path,
    *,
    cpu_stages_bytes: bytes | None = None,
    with_dspark: bool = True,
    split_dits: tuple[str, ...] = ("dit0", "dit1", "dit2"),
    vocoders: tuple[str, ...] = ("vocoder_256",),
    drop_audits: tuple[str, ...] = (),
    extra_manifest: dict | None = None,
) -> Path:
    _make_coreml_accel_dir(
        root,
        with_dspark=with_dspark,
        with_split_dit2=False,
        vocoder="",
        drop_audits=drop_audits,
        extra_manifest=extra_manifest,
    )
    import shutil

    for sg in bbpack.CPU_HOSTED_SUBGRAPHS:
        p = root / f"{sg}.mlmodelc"
        if p.exists():
            shutil.rmtree(p)
    for dit in split_dits:
        shutil.rmtree(root / f"{dit}.mlmodelc")
        _write_mlmodelc_dir(root, f"{dit}_a.mlmodelc")
        _write_mlmodelc_dir(root, f"{dit}_b.mlmodelc")
    for voc in vocoders:
        _write_mlmodelc_dir(root, f"{voc}.mlmodelc")
    if cpu_stages_bytes is not None:
        (root / bbpack.COREML_CPU_STAGES_FILENAME).write_bytes(cpu_stages_bytes)
    return root


def test_coreml_16slot_cpu_stages_hybrid_roundtrip_and_guards(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    priv = tmp_path / "h16.pem"
    bbpack.main(["keygen", "--private-key", str(priv)])
    pub = capsys.readouterr().out.strip()
    fp_ok = bytes.fromhex("0123456789abcdef0123456789abcdef")
    qtts_bytes = _make_qtts_bytes(fp=fp_ok)
    qtts = tmp_path / "ace.qtts"
    qtts.write_bytes(qtts_bytes)

    def _pack(accel_dir: Path, name: str) -> tuple[int, Path]:
        out = tmp_path / name
        rc = bbpack.main([
            "pack", "--output", str(out), "--pack-id", "ace-16slot", "--model-id", "ace_music",
            "--pack-version", "1.0.0", "--target-arch", "ane", "--accel-backend", "coreml",
            "--model", str(qtts), "--accel-dir", str(accel_dir), "--signing-key", str(priv),
        ])
        return rc, out

    # Positive round-trip: 8 CPU-hosted .mlmodelc omitted (audits kept), dit0..2 _a/_b, vocoder_256 only.
    good_dir = _make_16slot_coreml_accel_dir(tmp_path / "s16_ok", cpu_stages_bytes=qtts_bytes)
    rc, good_arc = _pack(good_dir, "s16_ok.bbpack")
    assert rc == 0
    with zipfile.ZipFile(good_arc, "r") as zf:
        cs_info = zf.getinfo(f"accel/coreml/{bbpack.COREML_CPU_STAGES_FILENAME}")
        assert cs_info.compress_type == zipfile.ZIP_STORED
        assert ((cs_info.external_attr >> 16) & 0o777) == 0o644
    res = bbpack.verify_bbpack(good_arc, public_key_hex=pub, require_signature=True)
    assert res["ok"] is True and res["signatureVerified"] is True

    # Negative pack cases matching bundle.rs 16-slot invariants.
    neg_cases = [
        ("bad_fp", dict(cpu_stages_bytes=_make_qtts_bytes(fp=b"\x5a" * 16))),
        ("corrupt_hdr", dict(cpu_stages_bytes=b"not-a-qtts")),
        ("empty_cs", dict(cpu_stages_bytes=b"")),
        ("no_dspark", dict(cpu_stages_bytes=qtts_bytes, with_dspark=False)),
        ("single_dit0", dict(cpu_stages_bytes=qtts_bytes, split_dits=("dit1", "dit2"))),
        ("no_v256", dict(cpu_stages_bytes=qtts_bytes, vocoders=("vocoder_128",))),
        ("both_voc", dict(cpu_stages_bytes=qtts_bytes, vocoders=("vocoder_256", "vocoder_128"))),
        ("no_write_audit", dict(cpu_stages_bytes=qtts_bytes, drop_audits=("write",))),
        ("no_sidecar", dict(cpu_stages_bytes=None)),
    ]
    for label, kw in neg_cases:
        d = _make_16slot_coreml_accel_dir(tmp_path / f"s16_{label}", **kw)
        assert _pack(d, f"s16_{label}.bbpack")[0] == 1, label

    # Verify-side guards: forged signed archives with mismatched fp, bad header, or exec mode must fail.
    for label, payload, mode, match in [
        ("v_bad_fp", _make_qtts_bytes(fp=b"\x5a" * 16), 0o644, "modelFp mismatch"),
        ("v_corrupt", b"not-a-qtts", 0o644, "QTTS"),
    ]:
        entries = {
            p.relative_to(good_dir).as_posix(): p.read_bytes()
            for p in sorted(good_dir.rglob("*")) if p.is_file()
        }
        entries[bbpack.COREML_CPU_STAGES_FILENAME] = payload
        arc = tmp_path / f"{label}.bbpack"
        _write_signed_archive(arc, priv, qtts_bytes, "coreml", "ane", entries)
        with pytest.raises(bbpack.BbpackError, match=match):
            bbpack.verify_bbpack(arc, public_key_hex=pub, require_signature=True)

    # Exec permission bit on cpu_stages.qtts rejected in pack and verify; bad magic & extra .qtts rejected.
    d_exec = _make_16slot_coreml_accel_dir(tmp_path / "s16_exec", cpu_stages_bytes=qtts_bytes)
    os.chmod(d_exec / bbpack.COREML_CPU_STAGES_FILENAME, 0o755)
    assert _pack(d_exec, "s16_exec.bbpack")[0] == 1
    d_extra = _make_16slot_coreml_accel_dir(tmp_path / "s16_extra", cpu_stages_bytes=qtts_bytes)
    (d_extra / "other.qtts").write_bytes(qtts_bytes)
    assert _pack(d_extra, "s16_extra.bbpack")[0] == 1
    exec_arc = tmp_path / "s16_v_exec.bbpack"
    with zipfile.ZipFile(good_arc, "r") as zin, zipfile.ZipFile(exec_arc, "w") as zout:
        for info in zin.infolist():
            if info.filename.endswith(bbpack.COREML_CPU_STAGES_FILENAME):
                info.external_attr = (stat.S_IFREG | 0o755) << 16
            zout.writestr(info, zin.read(info.filename))
    with pytest.raises(bbpack.BbpackError, match="Executable permission"):
        bbpack.verify_bbpack(exec_arc, public_key_hex=pub, require_signature=True)


def test_coreml_r1_review_guards(tmp_path: Path, capsys: pytest.CaptureFixture[str]):
    priv = tmp_path / "r1.pem"
    bbpack.main(["keygen", "--private-key", str(priv)])
    pub = capsys.readouterr().out.strip()
    fp_bytes = bytes.fromhex("0123456789abcdef0123456789abcdef")
    qtts_bytes = _make_qtts_bytes(fp=fp_bytes)
    qtts = tmp_path / "ace.qtts"
    qtts.write_bytes(qtts_bytes)

    def _pack(accel_dir: Path, name: str, model_path: Path = qtts) -> tuple[int, Path]:
        out = tmp_path / name
        return bbpack.main(["pack", "--output", str(out), "--pack-id", "ace-r1", "--model-id", "ace_music", "--pack-version", "1.0.0", "--target-arch", "ane", "--accel-backend", "coreml", "--model", str(model_path), "--accel-dir", str(accel_dir), "--signing-key", str(priv)]), out

    # P1-1: 0755 rejected on ace.qtts (pack & verify) and pack_manifest.json / .sig (verify).
    base_dir = _make_16slot_coreml_accel_dir(tmp_path / "r1_base", cpu_stages_bytes=qtts_bytes)
    qtts_exec = tmp_path / "ace_exec.qtts"
    qtts_exec.write_bytes(qtts_bytes)
    os.chmod(qtts_exec, 0o755)
    assert _pack(base_dir, "r1_qexec.bbpack", model_path=qtts_exec)[0] == 1
    rc, good_arc = _pack(base_dir, "r1_ok.bbpack")
    assert rc == 0
    for target in ("ace.qtts", "pack_manifest.json", "pack_manifest.sig"):
        bad_arc = tmp_path / f"r1_exec_{target.replace('.', '_')}.bbpack"
        with zipfile.ZipFile(good_arc, "r") as zin, zipfile.ZipFile(bad_arc, "w") as zout:
            for info in zin.infolist():
                if info.filename == target:
                    info.external_attr = (stat.S_IFREG | 0o755) << 16
                zout.writestr(info, zin.read(info.filename))
        with pytest.raises(bbpack.BbpackError, match="Executable permission"):
            bbpack.verify_bbpack(bad_arc, public_key_hex=pub, require_signature=True)

    # P1-2: Duplicate key in audit JSON rejected.
    with pytest.raises(bbpack.BbpackError, match="[Dd]uplicate"):
        bbpack._validate_coreml_audit_json(b'{"a":{"b":1},"a":2}', "music0.audit.json")

    # P2-1: decoder_backend (matching AceConfig: coreml, coreml_*, vulkan) & render_profiles (f32 + defaults).
    valid_rp = {"fast": {"loop_depth": 1, "dit_steps": 4, "grid": {"type": "power", "gamma": 1.4}, "rk2": False, "cache": {"type": "taylor_seer_dit01", "min_steps": 3, "skip_steps": [2], "damp_d0": 0.75, "damp_d1": 0.65}}}
    for label, extra_ace, ok in [
        ("db_ok", {"decoder_backend": "coreml_ane", "render_profiles": valid_rp}, True),
        ("db_vk", {"decoder_backend": "vulkan", "render_profiles": {}}, True),
        ("db_qnn", {"decoder_backend": "qnn"}, False),
        ("db_bad_pfx", {"decoder_backend": "coreml_"}, False),
        ("rp_empty_tier", {"render_profiles": {"fast": {}}}, False),
        ("rp_bad_tier", {"render_profiles": {"ultra": valid_rp["fast"]}}, False),
        ("rp_unhash_skip", {"render_profiles": {"fast": {**valid_rp["fast"], "cache": {**valid_rp["fast"]["cache"], "skip_steps": [[2]]}}}}, False),
        ("rp_f32_grid", {"render_profiles": {"fast": {**valid_rp["fast"], "dit_steps": 2, "grid": {"type": "explicit", "timesteps": [1.0, 1.0 - 1e-10, 0.0]}, "cache": {"type": "none"}}}}, False),
    ]:
        assert (_pack(_make_coreml_accel_dir(tmp_path / f"r1_{label}", extra_ace=extra_ace), f"r1_{label}.bbpack")[0] == 0) is ok, label

    # P2-2: File/directory prefix conflict rejected.
    d_conf = _make_coreml_accel_dir(tmp_path / "r1_conf")
    entries = {p.relative_to(d_conf).as_posix(): p.read_bytes() for p in sorted(d_conf.rglob("*")) if p.is_file()}
    entries["prompt0.mlmodelc/model.mil/x.bin"] = b"clash"
    _write_signed_archive(tmp_path / "r1_conf.bbpack", priv, qtts_bytes, "coreml", "ane", entries)
    with pytest.raises(bbpack.BbpackError, match="prefix conflict"):
        bbpack.verify_bbpack(tmp_path / "r1_conf.bbpack", public_key_hex=pub, require_signature=True)

    # P2-3: cpu_stages.qtts metadata checks (uppercase hex ok; mismatch & dup keys rejected in pack & verify).
    def _cs_qtts(meta_bytes: bytes) -> bytes:
        hdr = bytearray(128)
        hdr[0:8], hdr[8:12], hdr[16:32] = b"QTTS0001", (1).to_bytes(4, "little"), fp_bytes
        struct.pack_into("<QQ", hdr, 32, 128, len(meta_bytes))
        struct.pack_into("<I", hdr, 100, zlib.crc32(hdr[:100]) & 0xFFFFFFFF)
        return bytes(hdr) + meta_bytes + b"body"

    d_up = _make_16slot_coreml_accel_dir(tmp_path / "r1_up", cpu_stages_bytes=_cs_qtts(json.dumps({"model_config": {"model_fp": fp_bytes.hex().upper()}}).encode()))
    assert _pack(d_up, "r1_up.bbpack")[0] == 0
    for lbl, mbytes, pat in [
        ("mfp", json.dumps({"model_config": {"model_fp": "5a" * 16}}).encode(), "metadata model_fp mismatch"),
        ("dup", b'{"model_config":{"model_fp":"' + b"5a" * 16 + b'","model_fp":"' + fp_bytes.hex().encode() + b'"}}', "[Dd]uplicate"),
    ]:
        d_m = _make_16slot_coreml_accel_dir(tmp_path / f"r1_{lbl}", cpu_stages_bytes=_cs_qtts(mbytes))
        assert _pack(d_m, f"r1_{lbl}.bbpack")[0] == 1
        _write_signed_archive(tmp_path / f"r1_{lbl}_v.bbpack", priv, qtts_bytes, "coreml", "ane", {p.relative_to(d_m).as_posix(): p.read_bytes() for p in sorted(d_m.rglob("*")) if p.is_file()})
        with pytest.raises(bbpack.BbpackError, match=pat):
            bbpack.verify_bbpack(tmp_path / f"r1_{lbl}_v.bbpack", public_key_hex=pub, require_signature=True)


def test_coreml_16slot_two_shard_vocoder_roundtrip_and_guards(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    priv = tmp_path / "v2s.pem"
    bbpack.main(["keygen", "--private-key", str(priv)])
    pub = capsys.readouterr().out.strip()
    fp_ok = bytes.fromhex("0123456789abcdef0123456789abcdef")
    qtts_bytes = _make_qtts_bytes(fp=fp_ok)
    qtts = tmp_path / "ace.qtts"
    qtts.write_bytes(qtts_bytes)

    def _pack(accel_dir: Path, name: str) -> tuple[int, Path, str]:
        capsys.readouterr()
        out = tmp_path / name
        rc = bbpack.main([
            "pack", "--output", str(out), "--pack-id", "ace-16slot-2s", "--model-id", "ace_music",
            "--pack-version", "1.0.0", "--target-arch", "ane", "--accel-backend", "coreml",
            "--model", str(qtts), "--accel-dir", str(accel_dir), "--signing-key", str(priv),
        ])
        return rc, out, capsys.readouterr().err

    two_shard_meta = {
        "coreml_vocoder_256": {
            "mode": "two_shard",
            "front": "vocoder_256_a.mlmodelc",
            "tail": "vocoder_256_b.mlmodelc",
            "strip_steps": 160,
            "strip_halo": 16,
        }
    }
    mono_meta = {
        "coreml_vocoder_256": {"mode": "monolithic", "model": "vocoder_256.mlmodelc"}
    }

    # Positive round-trips: two-shard without/with coreml_vocoder_256, and monolithic with matching metadata.
    for label, vocs, meta in [
        ("2s_nometa", ("vocoder_256_a", "vocoder_256_b"), None),
        ("2s_meta", ("vocoder_256_a", "vocoder_256_b"), two_shard_meta),
        ("mono_meta", ("vocoder_256",), mono_meta),
    ]:
        d = _make_16slot_coreml_accel_dir(
            tmp_path / f"ok_{label}",
            cpu_stages_bytes=qtts_bytes,
            vocoders=vocs,
            extra_manifest=meta,
        )
        rc, arc, err = _pack(d, f"ok_{label}.bbpack")
        assert rc == 0, f"{label}: {err}"
        res = bbpack.verify_bbpack(arc, public_key_hex=pub, require_signature=True)
        assert res["ok"] is True and res["signatureVerified"] is True

    # Negative pack cases: coexistence, incomplete pair, hybrid + v128, contradicting/invalid metadata.
    neg_cases = [
        ("mix_mono_a", ("vocoder_256", "vocoder_256_a"), None, "Ambiguous"),
        ("mix_mono_b", ("vocoder_256", "vocoder_256_b"), None, "Ambiguous"),
        ("mix_mono_ab", ("vocoder_256", "vocoder_256_a", "vocoder_256_b"), None, "Ambiguous"),
        ("lone_a", ("vocoder_256_a",), None, "Incomplete"),
        ("lone_b", ("vocoder_256_b",), None, "Incomplete"),
        ("2s_with_v128", ("vocoder_256_a", "vocoder_256_b", "vocoder_128"), None, "forbids vocoder_128"),
        ("meta_2s_on_mono", ("vocoder_256",), two_shard_meta, "missing"),
        ("meta_mono_on_2s", ("vocoder_256_a", "vocoder_256_b"), mono_meta, "missing"),
        ("meta_null", ("vocoder_256_a", "vocoder_256_b"), {"coreml_vocoder_256": None}, "coreml_vocoder_256"),
        ("meta_list", ("vocoder_256_a", "vocoder_256_b"), {"coreml_vocoder_256": []}, "coreml_vocoder_256"),
        ("meta_bad_mode", ("vocoder_256_a", "vocoder_256_b"), {"coreml_vocoder_256": {"mode": "split"}}, "coreml_vocoder_256"),
    ]
    for label, vocs, meta, expected in neg_cases:
        d = _make_16slot_coreml_accel_dir(
            tmp_path / f"neg_{label}",
            cpu_stages_bytes=qtts_bytes,
            vocoders=vocs,
            extra_manifest=meta,
        )
        rc, _, err = _pack(d, f"neg_{label}.bbpack")
        assert rc == 1 and expected in err, f"{label}: rc={rc} err={err!r}"

    # Reserved physical ids vocoder_256_a/b declared in logical subgraphs must fail closed.
    for reserved_id in ("vocoder_256_a", "vocoder_256_b"):
        d_res = _make_16slot_coreml_accel_dir(
            tmp_path / f"res_{reserved_id}",
            cpu_stages_bytes=qtts_bytes,
            vocoders=("vocoder_256_a", "vocoder_256_b"),
        )
        man_path = d_res / "accel_bundle_manifest.json"
        man_obj = json.loads(man_path.read_text(encoding="utf-8"))
        man_obj["subgraphs"].append(reserved_id)
        man_path.write_text(json.dumps(man_obj), encoding="utf-8")
        (d_res / f"{reserved_id}.audit.json").write_bytes(b'{"inputs":{}}')
        rc, _, err = _pack(d_res, f"res_{reserved_id}.bbpack")
        assert rc == 1 and "must not be declared in logical 'subgraphs'" in err, f"{reserved_id}: {err}"


def _raw_deflate_len(data: bytes, level: int) -> int:
    c = zlib.compressobj(level, zlib.DEFLATED, -zlib.MAX_WBITS)
    return len(c.compress(data) + c.flush())


def _make_slim_v2_coreml_dir(
    root: Path,
    *,
    qtts_bytes: bytes,
    sized_mlc_payloads: dict[str, int] | None = None,
) -> Path:
    import shutil

    d = _make_16slot_coreml_accel_dir(
        root,
        cpu_stages_bytes=qtts_bytes,
        vocoders=("vocoder_256_a", "vocoder_256_b"),
        extra_manifest={
            "coreml_vocoder_256": {
                "mode": "two_shard",
                "front": "vocoder_256_a.mlmodelc",
                "tail": "vocoder_256_b.mlmodelc",
                "strip_steps": 160,
                "strip_halo": 16,
            }
        },
    )
    shutil.rmtree(d / "head.mlmodelc")
    (d / "head.audit.json").unlink()
    (d / "dspark_markov.bin").unlink()
    man_path = d / "accel_bundle_manifest.json"
    man_obj = json.loads(man_path.read_text(encoding="utf-8"))
    man_obj["subgraphs"] = [s for s in man_obj["subgraphs"] if s != "head"]
    man_obj["ace_bundle"]["dspark"].pop("markov_asset", None)
    man_path.write_text(json.dumps(man_obj), encoding="utf-8")
    if sized_mlc_payloads:
        import random

        rng_w = random.Random(42)
        for mlc_dir, size in sorted(sized_mlc_payloads.items()):
            wpath = d / mlc_dir / "weights" / "weight.bin"
            wpath.write_bytes(rng_w.randbytes(size))
    return d


def test_coreml_16slot_slim_v2_and_compress_qtts(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    import shutil

    priv = tmp_path / "v2.pem"
    bbpack.main(["keygen", "--private-key", str(priv)])
    pub = capsys.readouterr().out.strip()
    fp_ok = bytes.fromhex("0123456789abcdef0123456789abcdef")
    # Semi-compressible payload where DEFLATE level 1 and level 6 produce distinct byte lengths.
    import random

    rng = random.Random(2026)
    semi_body = (
        bytes(rng.getrandbits(8) for _ in range(16384))
        + (b"ACE_QTTS_BLOCK_0123456789ABCDEF" * 512)
        + bytes(rng.getrandbits(8) % 64 for _ in range(32768))
    )
    qtts_bytes = _make_qtts_bytes(fp=fp_ok, body=semi_body)
    qtts = tmp_path / "ace.qtts"
    qtts.write_bytes(qtts_bytes)

    l1_len = _raw_deflate_len(qtts_bytes, 1)
    l6_len = _raw_deflate_len(qtts_bytes, 6)
    assert l1_len != l6_len

    def _make_slim_v2_dir(name: str) -> Path:
        return _make_slim_v2_coreml_dir(tmp_path / name, qtts_bytes=qtts_bytes)

    def _pack(accel_dir: Path, name: str, extra_args: list[str] | None = None) -> tuple[int, Path, str]:
        capsys.readouterr()
        out = tmp_path / name
        argv = [
            "pack", "--output", str(out), "--pack-id", "ace-coreml-v2", "--model-id", "ace_music",
            "--pack-version", "2.0.0", "--target-arch", "ane", "--accel-backend", "coreml",
            "--model", str(qtts), "--accel-dir", str(accel_dir), "--signing-key", str(priv),
        ]
        if extra_args:
            argv.extend(extra_args)
        rc = bbpack.main(argv)
        return rc, out, capsys.readouterr().err

    slim_dir = _make_slim_v2_dir("slim_v2_ok")

    # Default without --compress-qtts stays ZIP_STORED.
    rc_stored, arc_stored, err_stored = _pack(slim_dir, "slim_stored.bbpack")
    assert rc_stored == 0, err_stored
    with zipfile.ZipFile(arc_stored, "r") as zf:
        assert zf.getinfo("ace.qtts").compress_type == zipfile.ZIP_STORED
        assert zf.getinfo(f"accel/coreml/{bbpack.COREML_CPU_STAGES_FILENAME}").compress_type == zipfile.ZIP_STORED
    assert bbpack.verify_bbpack(arc_stored, public_key_hex=pub, require_signature=True)["ok"] is True

    # --compress-qtts compresses both .qtts payloads with true ZIP_DEFLATED(level=1) and passes verify.
    rc_comp, arc_comp, err_comp = _pack(slim_dir, "slim_comp.bbpack", ["--compress-qtts"])
    assert rc_comp == 0, err_comp
    with zipfile.ZipFile(arc_comp, "r") as zf:
        q_info = zf.getinfo("ace.qtts")
        cs_info = zf.getinfo(f"accel/coreml/{bbpack.COREML_CPU_STAGES_FILENAME}")
        assert q_info.compress_type == zipfile.ZIP_DEFLATED
        assert cs_info.compress_type == zipfile.ZIP_DEFLATED
        assert q_info.compress_size == l1_len and q_info.compress_size != l6_len
        assert cs_info.compress_size == l1_len and cs_info.compress_size != l6_len
        assert ((q_info.external_attr >> 16) & 0o777) == 0o644
        assert ((cs_info.external_attr >> 16) & 0o777) == 0o644
        assert stat.S_ISREG(q_info.external_attr >> 16)
        assert stat.S_ISREG(cs_info.external_attr >> 16)
        assert q_info.date_time == (1980, 1, 1, 0, 0, 0)
        assert cs_info.date_time == (1980, 1, 1, 0, 0, 0)
    assert arc_comp.stat().st_size < arc_stored.stat().st_size
    res = bbpack.verify_bbpack(arc_comp, public_key_hex=pub, require_signature=True)
    assert res["ok"] is True and res["signatureVerified"] is True

    # Stray head.mlmodelc or head.audit.json when `head` is omitted must fail closed.
    d_stray_mlc = _make_slim_v2_dir("slim_v2_stray_mlc")
    _write_mlmodelc_dir(d_stray_mlc, "head.mlmodelc")
    assert _pack(d_stray_mlc, "stray_mlc.bbpack")[0] == 1

    d_stray_audit = _make_slim_v2_dir("slim_v2_stray_audit")
    (d_stray_audit / "head.audit.json").write_bytes(b'{"inputs":{},"outputs":{}}')
    assert _pack(d_stray_audit, "stray_audit.bbpack")[0] == 1

    # Non-hybrid CoreML DSpark bundle omitting `head` must still fail closed.
    d_nonhybrid = _make_coreml_accel_dir(tmp_path / "nonhybrid_no_head", with_dspark=True)
    shutil.rmtree(d_nonhybrid / "head.mlmodelc")
    (d_nonhybrid / "head.audit.json").unlink()
    man_nh = d_nonhybrid / "accel_bundle_manifest.json"
    obj_nh = json.loads(man_nh.read_text(encoding="utf-8"))
    obj_nh["subgraphs"] = [s for s in obj_nh["subgraphs"] if s != "head"]
    man_nh.write_text(json.dumps(obj_nh), encoding="utf-8")
    assert _pack(d_nonhybrid, "nonhybrid_no_head.bbpack")[0] == 1

    # 129-char markov_asset rejected (128-char parity with Rust bundle.rs & compat_gate.py).
    d_long_mk = _make_slim_v2_dir("slim_v2_long_mk")
    long_mk = "a" * 125 + ".bin"
    (d_long_mk / long_mk).write_bytes(b"ACMK0001")
    man_lm = d_long_mk / "accel_bundle_manifest.json"
    obj_lm = json.loads(man_lm.read_text(encoding="utf-8"))
    obj_lm["ace_bundle"]["dspark"]["markov_asset"] = long_mk
    man_lm.write_text(json.dumps(obj_lm), encoding="utf-8")
    assert _pack(d_long_mk, "long_mk.bbpack")[0] == 1

    # Undeclared dspark_markov.bin when markov_asset is omitted must fail closed.
    d_stray_mk = _make_slim_v2_dir("slim_v2_stray_mk")
    (d_stray_mk / "dspark_markov.bin").write_bytes(b"ACMK0001")
    assert _pack(d_stray_mk, "stray_mk.bbpack")[0] == 1


def test_pack_shards_slim_v2_roundtrip_and_descending_peak(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    import random

    priv = tmp_path / "shards.pem"
    bbpack.main(["keygen", "--private-key", str(priv)])
    pub = capsys.readouterr().out.strip()
    fp_ok = bytes.fromhex("0123456789abcdef0123456789abcdef")

    rng = random.Random(2026)
    cpu_body = (
        bytes(rng.getrandbits(8) for _ in range(8192))
        + (b"ACE_SHARD_QTTS_0123456789ABCDEF!" * 256)
        + bytes(rng.getrandbits(8) % 64 for _ in range(16384))
    )
    ace_body = cpu_body + bytes(rng.getrandbits(8) for _ in range(4096))
    cpu_qtts_bytes = _make_qtts_bytes(fp=fp_ok, body=cpu_body)
    qtts_bytes = _make_qtts_bytes(fp=fp_ok, body=ace_body)
    qtts = tmp_path / "ace_flash.qtts"
    qtts.write_bytes(qtts_bytes)

    l1_len = _raw_deflate_len(qtts_bytes, 1)
    l6_len = _raw_deflate_len(qtts_bytes, 6)
    assert l1_len != l6_len
    cs_l1_len = _raw_deflate_len(cpu_qtts_bytes, 1)
    cs_l6_len = _raw_deflate_len(cpu_qtts_bytes, 6)
    assert cs_l1_len != cs_l6_len

    # Mimic proportional ace-coreml-v2 family weights at tiny scale (max_shard_bytes=12000, tail_max_bytes=4000).
    sized_mlc = {
        "dit0_a.mlmodelc": 3800,
        "dit0_b.mlmodelc": 3800,
        "dit1_a.mlmodelc": 3800,
        "dit1_b.mlmodelc": 3800,
        "dit2_a.mlmodelc": 3800,
        "dit2_b.mlmodelc": 3900,
        "music0.mlmodelc": 3700,
        "music1.mlmodelc": 3700,
        "music2.mlmodelc": 3700,
        "music3.mlmodelc": 3700,
        "music4.mlmodelc": 3700,
        "music5.mlmodelc": 3700,
        "vocoder_256_a.mlmodelc": 8200,
        "vocoder_256_b.mlmodelc": 700,
        "dspark_draft.mlmodelc": 6800,
        "dspark_append.mlmodelc": 900,
        "head_raw.mlmodelc": 1000,
    }
    accel_dir = _make_slim_v2_coreml_dir(
        tmp_path / "slim_v2_accel",
        qtts_bytes=cpu_qtts_bytes,
        sized_mlc_payloads=sized_mlc,
    )
    out_dir = tmp_path / "shards_out"
    capsys.readouterr()
    rc = bbpack.main([
        "pack-shards",
        "--output-dir", str(out_dir),
        "--manifest-name", "bellbird-ace-coreml-ane",
        "--pack-id", "ace_flash_16slot_ane",
        "--model-id", "music_gen",
        "--pack-version", "ace-coreml-v2",
        "--target-arch", "ane",
        "--accel-backend", "coreml",
        "--model", str(qtts),
        "--accel-dir", str(accel_dir),
        "--signing-key", str(priv),
        "--compress-qtts",
        "--max-shard-bytes", "12000",
        "--tail-max-bytes", "4000",
    ])
    captured = capsys.readouterr()
    assert rc == 0, captured.err
    pack_summary = json.loads(captured.out)
    assert pack_summary["ok"] is True
    assert pack_summary["signed"] is True
    assert pack_summary["shardCount"] == 9

    man_path = out_dir / "bellbird-ace-coreml-ane.shards.json"
    sig_path = out_dir / "bellbird-ace-coreml-ane.shards.sig"
    assert man_path.is_file() and sig_path.is_file()
    sig_text = sig_path.read_text(encoding="ascii")
    assert bbpack.ED25519_SIG_HEX_RE.match(sig_text)

    manifest = json.loads(man_path.read_text(encoding="utf-8"))
    shard_ids = [s["id"] for s in manifest["shards"]]
    assert shard_ids == [
        "01_ace_flash",
        "02_cpu_stages",
        "03_dit_a",
        "04_dit_b",
        "05_music_a",
        "06_music_b",
        "07_vocoder",
        "08_dspark_draft",
        "09_core_meta",
    ]
    assert manifest["formatVersion"] == 1
    assert manifest["modelFile"] == "ace_flash.qtts"
    assert manifest["warmupTransientBytes"] == bbpack.DEFAULT_WARMUP_TRANSIENT_BYTES
    assert manifest["totalDownloadBytes"] == sum(s["downloadBytes"] for s in manifest["shards"])
    assert manifest["totalUnpackedBytes"] == sum(s["unpackedBytes"] for s in manifest["shards"])
    dls = [s["downloadBytes"] for s in manifest["shards"]]
    assert dls == sorted(dls, reverse=True)
    assert manifest["installPeakBytes"] == bbpack.compute_install_peak_bytes(manifest["shards"])
    assert manifest["installPeakBytes"] < manifest["totalDownloadBytes"] + manifest["totalUnpackedBytes"]

    # Verify true ZIP_DEFLATED level 1 on .qtts shards AND unified 1980-01-01 + 0o644 across ALL shards.
    for s_meta in manifest["shards"]:
        with zipfile.ZipFile(out_dir / s_meta["fileName"], "r") as zf:
            for info in zf.infolist():
                assert info.date_time == (1980, 1, 1, 0, 0, 0), f"{s_meta['id']}:{info.filename}"
                assert ((info.external_attr >> 16) & 0o777) == 0o644
                assert stat.S_ISREG(info.external_attr >> 16)
    for shard_fname, inner_rel, exp_l1, exp_l6 in (
        ("01_ace_flash.bbshard.zip", "ace_flash.qtts", l1_len, l6_len),
        ("02_cpu_stages.bbshard.zip", f"accel/coreml/{bbpack.COREML_CPU_STAGES_FILENAME}", cs_l1_len, cs_l6_len),
    ):
        with zipfile.ZipFile(out_dir / shard_fname, "r") as zf:
            info = zf.getinfo(inner_rel)
            assert info.compress_type == zipfile.ZIP_DEFLATED
            assert info.compress_size == exp_l1 and info.compress_size != exp_l6

    # Verify final shard contains accel_bundle_manifest.json.
    with zipfile.ZipFile(out_dir / "09_core_meta.bbshard.zip", "r") as zf:
        assert "accel/coreml/accel_bundle_manifest.json" in zf.namelist()

    # CLI verify-shards + Python API verify (signature always unconditionally enforced).
    capsys.readouterr()
    rc_v = bbpack.main([
        "verify-shards",
        str(man_path),
        "--public-key", pub,
    ])
    out_v = capsys.readouterr()
    assert rc_v == 0, out_v.err
    res_v = json.loads(out_v.out)
    assert res_v["ok"] is True
    assert res_v["signatureVerified"] is True
    assert res_v["shardCount"] == 9
    assert res_v["fileCount"] == pack_summary["fileCount"]

    # Dead `--require-signature` flag is absent from `verify-shards` (signature is unconditional).
    with pytest.raises(SystemExit):
        bbpack.build_parser().parse_args(["verify-shards", str(man_path), "--public-key", pub, "--require-signature"])
    with pytest.raises(SystemExit):
        bbpack.build_parser().parse_args(["verify-shards", str(man_path)])

    # Signed CPU-only pack-shards round-trip (warmupTransientBytes=0 allowed when accelBackend == none).
    cpu_dir = tmp_path / "cpu_shards"
    rc_cpu = bbpack.main([
        "pack-shards",
        "--output-dir", str(cpu_dir),
        "--pack-id", "cpu_only_pack",
        "--model-id", "ming_tts",
        "--pack-version", "1.0.0",
        "--target-arch", "arm64",
        "--accel-backend", "none",
        "--warmup-transient-bytes", "0",
        "--model", str(qtts),
        "--signing-key", str(priv),
    ])
    assert rc_cpu == 0
    cpu_res = bbpack.verify_bbpack_shards(
        cpu_dir / "cpu_only_pack.shards.json", public_key_hex=pub
    )
    assert cpu_res["ok"] is True and cpu_res["signatureVerified"] is True and cpu_res["shardCount"] == 1

    # Optimal descending-peak ordering uses ACTUAL measured ZIP downloadBytes (not raw unpackedBytes):
    # ace_flash is larger uncompressed (120 KB zeros -> tiny zip) while cpu_stages is smaller
    # uncompressed (48 KB random -> much larger zip); cpu_stages MUST sort BEFORE ace_flash!
    big_comp_qtts = _make_qtts_bytes(fp=fp_ok, body=b"\x00" * 120_000)
    small_incomp_qtts = _make_qtts_bytes(
        fp=fp_ok, body=bytes(rng.getrandbits(8) for _ in range(48_000))
    )
    qtts_big = tmp_path / "ace_comp.qtts"
    qtts_big.write_bytes(big_comp_qtts)
    accel_opt = _make_slim_v2_coreml_dir(tmp_path / "accel_opt", qtts_bytes=small_incomp_qtts)
    opt_out = tmp_path / "opt_shards"
    assert bbpack.main([
        "pack-shards",
        "--output-dir", str(opt_out),
        "--pack-id", "ace_opt_order",
        "--model-id", "music_gen",
        "--pack-version", "2.0.0",
        "--target-arch", "ane",
        "--accel-backend", "coreml",
        "--model", str(qtts_big),
        "--accel-dir", str(accel_opt),
        "--signing-key", str(priv),
        "--compress-qtts",
    ]) == 0
    opt_man = json.loads((opt_out / "ace_opt_order.shards.json").read_text(encoding="utf-8"))
    opt_ids = [s["id"] for s in opt_man["shards"]]
    idx_cs = next(i for i, sid in enumerate(opt_ids) if sid.endswith("_cpu_stages"))
    idx_af = next(i for i, sid in enumerate(opt_ids) if sid.endswith("_ace_comp"))
    assert idx_cs < idx_af
    swapped = list(opt_man["shards"])
    swapped[idx_cs], swapped[idx_af] = swapped[idx_af], swapped[idx_cs]
    assert opt_man["installPeakBytes"] < bbpack.compute_install_peak_bytes(swapped)

    # Global descending optimality across ALL shards (no forced `core_meta` tail):
    # (unpacked~100KB, zip~1KB) ace_flash vs (unpacked~80KB, zip~70KB) core_meta ->
    # `core_meta` MUST precede `ace_flash` so peak is ~181 KB instead of ~250 KB!
    qtts_100k_zeros = tmp_path / "ace_zeros.qtts"
    qtts_100k_zeros.write_bytes(_make_qtts_bytes(fp=fp_ok, body=b"\x00" * 100_000))
    voices_70k = tmp_path / "voices_incomp"
    voices_70k.mkdir()
    (voices_70k / "v0.bin").write_bytes(rng.randbytes(75_000))
    glob_out = tmp_path / "global_opt_shards"
    assert bbpack.main([
        "pack-shards",
        "--output-dir", str(glob_out),
        "--pack-id", "global_opt",
        "--model-id", "ming_tts",
        "--pack-version", "1.0.0",
        "--target-arch", "arm64",
        "--accel-backend", "none",
        "--warmup-transient-bytes", "0",
        "--model", str(qtts_100k_zeros),
        "--voices-dir", str(voices_70k),
        "--signing-key", str(priv),
        "--compress-qtts",
    ]) == 0
    gman = json.loads((glob_out / "global_opt.shards.json").read_text(encoding="utf-8"))
    assert [s["id"] for s in gman["shards"]] == ["01_core_meta", "02_ace_zeros"]
    forced_tail = [gman["shards"][1], gman["shards"][0]]
    assert gman["installPeakBytes"] < bbpack.compute_install_peak_bytes(forced_tail)
    assert gman["installPeakBytes"] < 190_000
    assert bbpack.compute_install_peak_bytes(forced_tail) > 240_000

    # Metadata exceeding tail_max_bytes fails closed cleanly.
    capsys.readouterr()
    rc_meta_over = bbpack.main([
        "pack-shards",
        "--output-dir", str(tmp_path / "meta_over"),
        "--pack-id", "ace_meta_over",
        "--model-id", "music_gen",
        "--pack-version", "2.0.0",
        "--target-arch", "ane",
        "--accel-backend", "coreml",
        "--model", str(qtts),
        "--accel-dir", str(accel_dir),
        "--signing-key", str(priv),
        "--tail-max-bytes", "100",
    ])
    assert rc_meta_over == 1 and "exceed tail shard budget" in capsys.readouterr().err


def test_verify_shards_fail_closed_security_invariants(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
):
    import shutil

    priv = tmp_path / "sec.pem"
    bbpack.main(["keygen", "--private-key", str(priv)])
    pub = capsys.readouterr().out.strip()
    priv2 = tmp_path / "other.pem"
    bbpack.main(["keygen", "--private-key", str(priv2)])
    pub2 = capsys.readouterr().out.strip()

    fp_ok = bytes.fromhex("0123456789abcdef0123456789abcdef")
    qtts_bytes = _make_qtts_bytes(fp=fp_ok)
    qtts = tmp_path / "ace_flash.qtts"
    qtts.write_bytes(qtts_bytes)
    accel_dir = _make_slim_v2_coreml_dir(tmp_path / "accel_sec", qtts_bytes=qtts_bytes)

    # Accel pack-shards without --signing-key fails closed.
    capsys.readouterr()
    rc_unsigned = bbpack.main([
        "pack-shards",
        "--output-dir", str(tmp_path / "unsigned_out"),
        "--pack-id", "ace_unsigned",
        "--model-id", "music_gen",
        "--pack-version", "2.0.0",
        "--target-arch", "ane",
        "--accel-backend", "coreml",
        "--model", str(qtts),
        "--accel-dir", str(accel_dir),
    ])
    assert rc_unsigned == 1 and "--signing-key" in capsys.readouterr().err

    base_out = tmp_path / "base_shards"
    assert bbpack.main([
        "pack-shards",
        "--output-dir", str(base_out),
        "--pack-id", "ace_sec",
        "--model-id", "music_gen",
        "--pack-version", "2.0.0",
        "--target-arch", "ane",
        "--accel-backend", "coreml",
        "--model", str(qtts),
        "--accel-dir", str(accel_dir),
        "--signing-key", str(priv),
        "--compress-qtts",
    ]) == 0

    def _clone(name: str) -> tuple[Path, Path, Path]:
        dst = tmp_path / name
        shutil.copytree(base_out, dst)
        return dst, dst / "ace_sec.shards.json", dst / "ace_sec.shards.sig"

    def _resign(man_path: Path, sig_path: Path, obj: dict) -> None:
        raw = bbpack._canonical_manifest_bytes(obj)
        man_path.write_bytes(raw)
        sig_path.write_bytes(bbpack._sign_manifest_bytes(raw, priv))

    # 1. Signature MUST be verified BEFORE touching any shard file.
    d_sig_first, man_sf, sig_sf = _clone("sig_before_shards")
    for p in d_sig_first.glob("*.bbshard.zip"):
        p.unlink()
    with pytest.raises(bbpack.BbpackError, match="signature verification failed"):
        bbpack.verify_bbpack_shards(man_sf, public_key_hex=pub2)
    sig_sf.write_bytes(b"0" * 128)
    with pytest.raises(bbpack.BbpackError, match="signature verification failed"):
        bbpack.verify_bbpack_shards(man_sf, public_key_hex=pub)
    sig_sf.unlink()
    with pytest.raises(bbpack.BbpackError, match="Missing required shard signature"):
        bbpack.verify_bbpack_shards(man_sf, public_key_hex=pub)

    # 2. Tampered manifest bytes without re-signing fails signature.
    _, man_tm, _ = _clone("tamper_manifest")
    obj_tm = json.loads(man_tm.read_text(encoding="utf-8"))
    obj_tm["warmupTransientBytes"] += 1
    man_tm.write_bytes(bbpack._canonical_manifest_bytes(obj_tm))
    with pytest.raises(bbpack.BbpackError, match="signature verification failed"):
        bbpack.verify_bbpack_shards(man_tm, public_key_hex=pub)

    # 3. Wrong installPeakBytes / totalDownloadBytes / totalUnpackedBytes (even re-signed).
    for field, pattern in (
        ("installPeakBytes", "installPeakBytes mismatch"),
        ("totalDownloadBytes", "totalDownloadBytes mismatch"),
        ("totalUnpackedBytes", "totalUnpackedBytes mismatch"),
    ):
        _, m_p, s_p = _clone(f"bad_{field}")
        obj = json.loads(m_p.read_text(encoding="utf-8"))
        obj[field] += 1
        _resign(m_p, s_p, obj)
        with pytest.raises(bbpack.BbpackError, match=pattern):
            bbpack.verify_bbpack_shards(m_p, public_key_hex=pub)

    base_manifest = json.loads((base_out / "ace_sec.shards.json").read_text(encoding="utf-8"))
    first_fname = base_manifest["shards"][0]["fileName"]
    ace_idx = next(i for i, s in enumerate(base_manifest["shards"]) if s["id"].endswith("_ace_flash"))
    other_idx = 0 if ace_idx != 0 else 1

    # 4. Missing shard file fails closed.
    d_miss, m_miss, _ = _clone("missing_shard")
    (d_miss / first_fname).unlink()
    with pytest.raises(bbpack.BbpackError):
        bbpack.verify_bbpack_shards(m_miss, public_key_hex=pub)

    # 5. Tampered shard content (same byte length -> SHA-256 mismatch) and size mismatch.
    d_corrupt, m_corrupt, _ = _clone("corrupt_shard")
    s0 = d_corrupt / first_fname
    raw_s0 = bytearray(s0.read_bytes())
    raw_s0[-1] ^= 0xFF
    s0.write_bytes(bytes(raw_s0))
    with pytest.raises(bbpack.BbpackError, match="SHA-256 mismatch"):
        bbpack.verify_bbpack_shards(m_corrupt, public_key_hex=pub)
    s0.write_bytes(bytes(raw_s0) + b"\x00")
    with pytest.raises(bbpack.BbpackError, match="size mismatch"):
        bbpack.verify_bbpack_shards(m_corrupt, public_key_hex=pub)

    # Helper to rebuild one shard ZIP and re-sign consistent manifest metadata.
    def _rewrite_shard_and_resign(
        case_dir: Path,
        man_path: Path,
        sig_path: Path,
        shard_idx: int,
        extra_entries: list[tuple[str, bytes, int]],
        *,
        compression: int = zipfile.ZIP_DEFLATED,
    ) -> None:
        obj = json.loads(man_path.read_text(encoding="utf-8"))
        shard_meta = obj["shards"][shard_idx]
        sp = case_dir / shard_meta["fileName"]
        existing: list[tuple[zipfile.ZipInfo, bytes]] = []
        with zipfile.ZipFile(sp, "r") as zin:
            for info in zin.infolist():
                existing.append((info, zin.read(info)))
        with zipfile.ZipFile(sp, "w", compression=compression) as zout:
            for info, data in existing:
                zi = zipfile.ZipInfo(info.filename, date_time=bbpack.SHARD_FIXED_DATE_TIME)
                zi.compress_type = compression
                zi.external_attr = info.external_attr
                zout.writestr(zi, data)
            for rel, data, ext_attr in extra_entries:
                zi = zipfile.ZipInfo(rel, date_time=bbpack.SHARD_FIXED_DATE_TIME)
                zi.compress_type = compression
                zi.external_attr = ext_attr
                zout.writestr(zi, data)
        shard_meta["sha256"] = bbpack._sha256_file(sp)
        shard_meta["downloadBytes"] = sp.stat().st_size
        shard_meta["unpackedBytes"] += sum(len(d) for _, d, _ in extra_entries)
        shard_meta["entryCount"] += len(extra_entries)
        obj["totalDownloadBytes"] = sum(s["downloadBytes"] for s in obj["shards"])
        obj["totalUnpackedBytes"] = sum(s["unpackedBytes"] for s in obj["shards"])
        obj["installPeakBytes"] = bbpack.compute_install_peak_bytes(obj["shards"])
        _resign(man_path, sig_path, obj)

    reg_0644 = (stat.S_IFREG | 0o644) << 16

    # 6. Cross-shard duplicate entry path rejected even when re-signed.
    d_dup, m_dup, s_dup = _clone("cross_shard_dup")
    _rewrite_shard_and_resign(d_dup, m_dup, s_dup, other_idx, [("ace_flash.qtts", qtts_bytes, reg_0644)])
    with pytest.raises(bbpack.BbpackError, match="Duplicate entry path across shards"):
        bbpack.verify_bbpack_shards(m_dup, public_key_hex=pub)

    # 7. Path traversal entry inside shard rejected even when re-signed.
    d_trav, m_trav, s_trav = _clone("shard_traversal")
    _rewrite_shard_and_resign(d_trav, m_trav, s_trav, -1, [("../escape.bin", b"boom", reg_0644)])
    with pytest.raises(bbpack.BbpackError, match="Path traversal|Unsafe archive path"):
        bbpack.verify_bbpack_shards(m_trav, public_key_hex=pub)

    # 8. Undeclared extra .bin (dspark_markov.bin) inside shard rejected via slim-v2 union check.
    d_bin, m_bin, s_bin = _clone("shard_stray_bin")
    _rewrite_shard_and_resign(d_bin, m_bin, s_bin, -1, [("accel/coreml/dspark_markov.bin", b"ACMK0001", reg_0644)])
    with pytest.raises(bbpack.BbpackError, match="Undeclared stray top-level CoreML .bin"):
        bbpack.verify_bbpack_shards(m_bin, public_key_hex=pub)

    # 9. Executable permission bit or Mach-O binary inside CoreML shard rejected.
    d_exec, m_exec, s_exec = _clone("shard_exec_bit")
    _rewrite_shard_and_resign(
        d_exec, m_exec, s_exec, -1, [("accel/coreml/dspark_append.mlmodelc/extra.bin", b"data", (stat.S_IFREG | 0o755) << 16)]
    )
    with pytest.raises(bbpack.BbpackError, match="Executable permission bit rejected"):
        bbpack.verify_bbpack_shards(m_exec, public_key_hex=pub)

    d_macho, m_macho, s_macho = _clone("shard_macho")
    _rewrite_shard_and_resign(
        d_macho, m_macho, s_macho, -1, [("accel/coreml/dspark_append.mlmodelc/bad.bin", b"\xcf\xfa\xed\xfe\x00\x00", reg_0644)]
    )
    with pytest.raises(bbpack.BbpackError, match="Mach-O/ELF"):
        bbpack.verify_bbpack_shards(m_macho, public_key_hex=pub)

    # 10. Reserved pack_manifest.json inside shard rejected.
    d_resv, m_resv, s_resv = _clone("shard_reserved_manifest")
    _rewrite_shard_and_resign(d_resv, m_resv, s_resv, -1, [(bbpack.MANIFEST_NAME, b"{}", reg_0644)])
    with pytest.raises(bbpack.BbpackError, match="Reserved manifest/sig entry"):
        bbpack.verify_bbpack_shards(m_resv, public_key_hex=pub)

    # 11. Symlink shard rejected.
    d_sym, m_sym, _ = _clone("shard_symlink")
    target = tmp_path / "real_shard.zip"
    shutil.move(str(d_sym / first_fname), str(target))
    (d_sym / first_fname).symlink_to(target)
    with pytest.raises(bbpack.BbpackError, match="[Ss]ymlink"):
        bbpack.verify_bbpack_shards(m_sym, public_key_hex=pub)

    # 12. Unsafe fileName in shard manifest (traversal) rejected even when re-signed.
    _, m_badfn, s_badfn = _clone("shard_bad_filename")
    obj_bf = json.loads(m_badfn.read_text(encoding="utf-8"))
    obj_bf["shards"][0]["fileName"] = f"../{first_fname}"
    _resign(m_badfn, s_badfn, obj_bf)
    with pytest.raises(bbpack.BbpackError, match="Invalid shards\\[0\\]\\.fileName"):
        bbpack.verify_bbpack_shards(m_badfn, public_key_hex=pub)

    # 13. Shard entryCount / unpackedBytes mismatch rejected even when re-signed.
    _, m_ec, s_ec = _clone("shard_bad_entrycount")
    obj_ec = json.loads(m_ec.read_text(encoding="utf-8"))
    obj_ec["shards"][0]["entryCount"] += 1
    _resign(m_ec, s_ec, obj_ec)
    with pytest.raises(bbpack.BbpackError, match="entryCount mismatch"):
        bbpack.verify_bbpack_shards(m_ec, public_key_hex=pub)

    _, m_unp, s_unp = _clone("shard_bad_unpacked")
    obj_unp = json.loads(m_unp.read_text(encoding="utf-8"))
    obj_unp["shards"][0]["unpackedBytes"] += 10
    obj_unp["totalUnpackedBytes"] += 10
    obj_unp["installPeakBytes"] = bbpack.compute_install_peak_bytes(obj_unp["shards"])
    _resign(m_unp, s_unp, obj_unp)
    with pytest.raises(bbpack.BbpackError, match="unpackedBytes mismatch"):
        bbpack.verify_bbpack_shards(m_unp, public_key_hex=pub)

    # 14. Missing modelFile across shard union (ace_flash shard removed from manifest & re-signed).
    _, m_nomodel, s_nomodel = _clone("shard_missing_model")
    obj_nm = json.loads(m_nomodel.read_text(encoding="utf-8"))
    obj_nm["shards"] = [s for i, s in enumerate(obj_nm["shards"]) if i != ace_idx]
    obj_nm["totalDownloadBytes"] = sum(s["downloadBytes"] for s in obj_nm["shards"])
    obj_nm["totalUnpackedBytes"] = sum(s["unpackedBytes"] for s in obj_nm["shards"])
    obj_nm["installPeakBytes"] = bbpack.compute_install_peak_bytes(obj_nm["shards"])
    _resign(m_nomodel, s_nomodel, obj_nm)
    with pytest.raises(bbpack.BbpackError, match="Shards union missing modelFile"):
        bbpack.verify_bbpack_shards(m_nomodel, public_key_hex=pub)

    # 14b. Non-0/8 ZIP compression methods (BZIP2 / LZMA) rejected even when re-signed
    # (ZIP STORED/DEFLATED (0/8) contract).
    for cname, ctype in (("bzip2", zipfile.ZIP_BZIP2), ("lzma", zipfile.ZIP_LZMA)):
        d_cm, m_cm, s_cm = _clone(f"shard_bad_comp_{cname}")
        _rewrite_shard_and_resign(d_cm, m_cm, s_cm, ace_idx, [], compression=ctype)
        with pytest.raises(bbpack.BbpackError, match="Unsupported ZIP compression method"):
            bbpack.verify_bbpack_shards(m_cm, public_key_hex=pub)

    # 14c. Local File Header tampering (central dir=8, local header method=12 or encrypted flag=1)
    # with valid shard SHA-256 and re-signed manifest MUST be rejected.
    import struct as _struct

    for label, field_off, patch_u16, err_pat in (
        ("lfh_bad_method", 8, zipfile.ZIP_BZIP2, "local/central compression method mismatch"),
        ("lfh_encrypted_flag", 6, 0x0001, "Encrypted ZIP local file header"),
    ):
        d_lfh, m_lfh, s_lfh = _clone(f"shard_{label}")
        obj_lfh = json.loads(m_lfh.read_text(encoding="utf-8"))
        shard_p = d_lfh / obj_lfh["shards"][ace_idx]["fileName"]
        with zipfile.ZipFile(shard_p, "r") as zf_in:
            hdr_off = zf_in.infolist()[0].header_offset
        raw_zip = bytearray(shard_p.read_bytes())
        assert raw_zip[hdr_off : hdr_off + 4] == b"PK\x03\x04"
        if field_off == 6:
            orig_val = _struct.unpack_from("<H", raw_zip, hdr_off + 6)[0]
            _struct.pack_into("<H", raw_zip, hdr_off + 6, orig_val | patch_u16)
        else:
            _struct.pack_into("<H", raw_zip, hdr_off + 8, patch_u16)
        shard_p.write_bytes(bytes(raw_zip))
        obj_lfh["shards"][ace_idx]["sha256"] = bbpack._sha256_file(shard_p)
        _resign(m_lfh, s_lfh, obj_lfh)
        with pytest.raises(bbpack.BbpackError, match=err_pat):
            bbpack.verify_bbpack_shards(m_lfh, public_key_hex=pub)

    # 15. P0 regression: Downgrade attack (rewrite accelBackend="none", delete .sig)
    # MUST fail signature check BEFORE parsing untrusted JSON.
    d_down, m_down, s_down = _clone("downgrade_accel_none")
    obj_down = json.loads(m_down.read_text(encoding="utf-8"))
    obj_down["accelBackend"] = "none"
    obj_down["shards"] = [obj_down["shards"][ace_idx]]
    obj_down["totalDownloadBytes"] = obj_down["shards"][0]["downloadBytes"]
    obj_down["totalUnpackedBytes"] = obj_down["shards"][0]["unpackedBytes"]
    obj_down["installPeakBytes"] = bbpack.compute_install_peak_bytes(obj_down["shards"])
    m_down.write_bytes(bbpack._canonical_manifest_bytes(obj_down))
    s_down.unlink()
    with pytest.raises(bbpack.BbpackError, match="Missing required shard signature"):
        bbpack.verify_bbpack_shards(m_down, public_key_hex=pub)
    # Malformed JSON + invalid signature fails on signature BEFORE JSON parse.
    m_down.write_bytes(b"{not valid json")
    s_down.write_bytes(b"0" * 128)
    with pytest.raises(bbpack.BbpackError, match="signature verification failed"):
        bbpack.verify_bbpack_shards(m_down, public_key_hex=pub)

    # 16. P1 regression: Case-insensitive path collision across shards (APFS parity).
    d_ci, m_ci, s_ci = _clone("case_insensitive_dup")
    _rewrite_shard_and_resign(
        d_ci,
        m_ci,
        s_ci,
        other_idx,
        [("accel/coreml/dspark_append.mlmodelc/weights/WEIGHT.bin", b"collide", reg_0644)],
    )
    with pytest.raises(bbpack.BbpackError, match="[Cc]ase-insensitive"):
        bbpack.verify_bbpack_shards(m_ci, public_key_hex=pub)

    # 17. P1 regression: Unsafe packVersion / trailing newline in packId rejected.
    _, m_badver, s_badver = _clone("bad_pack_version")
    obj_bv = json.loads(m_badver.read_text(encoding="utf-8"))
    obj_bv["packVersion"] = "x/../../y"
    _resign(m_badver, s_badver, obj_bv)
    with pytest.raises(bbpack.BbpackError, match="Invalid packVersion"):
        bbpack.verify_bbpack_shards(m_badver, public_key_hex=pub)

    _, m_nl, s_nl = _clone("newline_pack_id")
    obj_nl = json.loads(m_nl.read_text(encoding="utf-8"))
    obj_nl["packId"] = "ace_sec\n"
    _resign(m_nl, s_nl, obj_nl)
    with pytest.raises(bbpack.BbpackError, match="Invalid packId"):
        bbpack.verify_bbpack_shards(m_nl, public_key_hex=pub)

    # 18. P1 regression: Refusing non-empty output dir protects existing published shard set.
    capsys.readouterr()
    rc_reuse = bbpack.main([
        "pack-shards",
        "--output-dir", str(base_out),
        "--pack-id", "ace_sec",
        "--model-id", "music_gen",
        "--pack-version", "2.0.0",
        "--target-arch", "ane",
        "--accel-backend", "coreml",
        "--model", str(qtts),
        "--accel-dir", str(accel_dir),
        "--signing-key", str(priv),
    ])
    assert rc_reuse == 1 and "non-empty output directory" in capsys.readouterr().err
    assert bbpack.verify_bbpack_shards(base_out / "ace_sec.shards.json", public_key_hex=pub)["ok"] is True

    # 19. P1 regression: Pack-time source digest change caught on-the-fly during ZIP stream.
    mut_src = tmp_path / "mut_file.bin"
    mut_src.write_bytes(b"AAAA")
    with pytest.raises(bbpack.BbpackError, match="digest changed while packing"):
        bbpack._write_zip_archive_atomic(
            tmp_path / "mut.zip",
            [("mut.bin", mut_src, zipfile.ZIP_DEFLATED, False)],
            compresslevel=1,
            expected_hashes={"mut.bin": "0" * 64},
            expected_sizes={"mut.bin": 4},
        )

    # 20. P2 regression: CoreML warmupTransientBytes < 400_000_000 rejected on both pack & verify.
    capsys.readouterr()
    rc_low_wu = bbpack.main([
        "pack-shards",
        "--output-dir", str(tmp_path / "low_wu"),
        "--pack-id", "ace_low_wu",
        "--model-id", "music_gen",
        "--pack-version", "2.0.0",
        "--target-arch", "ane",
        "--accel-backend", "coreml",
        "--warmup-transient-bytes", "0",
        "--model", str(qtts),
        "--accel-dir", str(accel_dir),
        "--signing-key", str(priv),
    ])
    assert rc_low_wu == 1 and "warmup-transient-bytes" in capsys.readouterr().err
    _, m_wu, s_wu = _clone("coreml_low_warmup")
    obj_wu = json.loads(m_wu.read_text(encoding="utf-8"))
    obj_wu["warmupTransientBytes"] = 0
    _resign(m_wu, s_wu, obj_wu)
    with pytest.raises(bbpack.BbpackError, match="warmupTransientBytes"):
        bbpack.verify_bbpack_shards(m_wu, public_key_hex=pub)

    # 21. R2 regressions: strict pubkey (no trailing newline), FIFO non-blocking reject,
    # KeyboardInterrupt staging cleanup, and post-ZIP concurrent inode mutation detection.
    with pytest.raises(bbpack.BbpackError, match="Invalid Ed25519 public key"):
        bbpack.verify_bbpack_shards(base_out / "ace_sec.shards.json", public_key_hex=pub + "\n")

    if hasattr(os, "mkfifo"):
        fifo_path = tmp_path / "hang.shards.json"
        os.mkfifo(fifo_path)
        with pytest.raises(bbpack.BbpackError, match="Expected regular file"):
            bbpack.verify_bbpack_shards(fifo_path, public_key_hex=pub)

    # Simulate KeyboardInterrupt during publish -> staging dir cleaned up & target not created.
    kb_parent = tmp_path / "kb_parent"
    kb_parent.mkdir()
    kb_out = kb_parent / "v_interrupt"
    with monkeypatch.context() as mp:
        mp.setattr(bbpack, "_sign_manifest_bytes", lambda *_a, **_kw: (_ for _ in ()).throw(KeyboardInterrupt()))
        with pytest.raises(KeyboardInterrupt):
            bbpack.main([
                "pack-shards",
                "--output-dir", str(kb_out),
                "--pack-id", "ace_kb",
                "--model-id", "music_gen",
                "--pack-version", "2.0.0",
                "--target-arch", "ane",
                "--accel-backend", "coreml",
                "--model", str(qtts),
                "--accel-dir", str(accel_dir),
                "--signing-key", str(priv),
            ])
    assert not kb_out.exists()
    assert list(kb_parent.iterdir()) == []

    # Simulate in-place shard mutation during ZIP verification -> post-parse FD check rejects.
    d_race, m_race, _ = _clone("inplace_race")
    race_shard = d_race / first_fname
    orig_verify_entry = bbpack._verify_zip_entry_payload
    mutated_once = False

    def _mutate_during_zip(*args, **kwargs):
        nonlocal mutated_once
        res = orig_verify_entry(*args, **kwargs)
        if not mutated_once:
            mutated_once = True
            raw_b = bytearray(race_shard.read_bytes())
            raw_b[-1] ^= 0xFF
            with race_shard.open("r+b") as wf:
                wf.write(raw_b)
                wf.flush()
        return res

    with monkeypatch.context() as mp:
        mp.setattr(bbpack, "_verify_zip_entry_payload", _mutate_during_zip)
        with pytest.raises(bbpack.BbpackError, match="modified concurrently"):
            bbpack.verify_bbpack_shards(m_race, public_key_hex=pub)
