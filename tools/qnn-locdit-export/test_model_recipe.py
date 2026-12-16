import json
import sys
import zipfile
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import model_recipe as recipe


def test_v3_reference_layout_and_candidate():
    spec, lock = recipe.load("voxcpm2-v3")
    assert len(lock["files"]) == 18 and len(lock["onnx"]) == 13
    commands = list(recipe.export_commands(spec, Path("hf"), Path("cache"), Path("out")))
    dit, enc, decode, prefill = commands
    assert "w8a16" in dit and "1,4" in dit
    assert "--no-retain-sensitive-int8" in enc and "4" in enc
    assert "2,27" in decode and "512" in decode and "16" in prefill
    trial, _ = recipe.candidate(recipe.RECIPES / "candidates/v3-locenc-mixed.toml")
    assert trial["locenc"]["retain_sensitive_int8"]
    assert not spec["locenc"]["retain_sensitive_int8"]
    assert trial["lm"] == spec["lm"]


def test_recipe_digest_and_options_are_strict(tmp_path):
    with pytest.raises(ValueError, match="Unsafe"):
        recipe.load("../model")
    for name in ("voxcpm2-v3.toml", "voxcpm2-v3.lock.json"):
        (tmp_path / name).write_bytes((recipe.RECIPES / name).read_bytes())
    with (tmp_path / "voxcpm2-v3.toml").open("a") as f:
        f.write("# drift")
    with pytest.raises(ValueError, match="digest"):
        recipe.load("voxcpm2-v3", tmp_path)
    p = tmp_path / "trial.toml"
    p.write_text('base="voxcpm2-v3"\n[lm]\nbitz=4\n')
    with pytest.raises(ValueError, match="Unknown"):
        recipe.candidate(p)
    for layers in ([2, 2], [-1], [28], [True]):
        with pytest.raises(ValueError):
            recipe.layers(layers, 28)


def test_extract_requires_exact_apk_and_never_overwrites(tmp_path):
    apk = tmp_path / "test.apk"
    with zipfile.ZipFile(apk, "w") as z:
        z.writestr("assets/voxcpm2.qtts", b"sample")
        z.writestr("assets/accel/qnn/test.onnx", b"sample")
        z.writestr("../stray", b"skip")
    asset = tmp_path / "sample"
    asset.write_bytes(b"sample")
    sha = recipe.digest(asset)
    lock = {"files": {"test.onnx": sha}, "slim_sha256": sha, "reference_apk_sha256": recipe.digest(apk)}
    out = tmp_path / "out"
    recipe.extract_reference(apk, lock, out)
    assert (out / "test.onnx").read_bytes() == b"sample"
    assert not (tmp_path / "stray").exists()
    with pytest.raises(FileExistsError):
        recipe.extract_reference(apk, lock, out)
    apk.write_bytes(b"changed")
    with pytest.raises(ValueError, match="APK"):
        recipe.extract_reference(apk, lock, tmp_path / "other")


def test_compilation_checks_every_input_against_export_receipt(tmp_path):
    import compile_htp_offline as compiler

    jobs = compiler.plan_full_npu_b4(tmp_path, tmp_path / "out")
    paths = [path for job in jobs for path in job.inputs]
    for path in paths:
        path.write_bytes(path.name.encode())
    spec, lock = recipe.resolve("v3-locenc-mixed")
    expected = {"model_fp": lock["model_fp"], "onnx": {p.name: recipe.digest(p) for p in paths},
                "recipe": spec, "candidate": True, "base_recipe_sha256": lock["recipe_sha256"],
                "inputs": lock["inputs"], "exporters": dict.fromkeys(recipe.EXPORTERS, "a" * 64)}
    with pytest.raises(FileNotFoundError):
        compiler.check_export_receipt(tmp_path, jobs, lock["model_fp"])
    (tmp_path / "export-receipt.json").write_text(json.dumps(expected))
    assert compiler.check_export_receipt(tmp_path, jobs, lock["model_fp"]) == expected
    with pytest.raises(ValueError, match="fingerprint"):
        compiler.check_export_receipt(tmp_path, jobs, "2" * 32)
    paths[-1].write_bytes(b"other experiment")
    with pytest.raises(ValueError, match="SHA-256"):
        compiler.check_export_receipt(tmp_path, jobs, lock["model_fp"])


@pytest.mark.parametrize(("module", "field"), [("locdit", "float_output"), ("locenc", "float_to_lm")])
def test_invalid_boolean_does_not_enable_floating_exception(module, field):
    spec, _ = recipe.load("voxcpm2-v3")
    spec[module][field] = "false"
    with pytest.raises(ValueError):
        recipe.validate(spec)


def test_candidate_requires_matching_compilation_and_export(tmp_path):
    import compile_htp_offline as compiler

    name = "v3-locenc-mixed"
    spec, lock = recipe.resolve(name)
    with pytest.raises(ValueError, match="htp_manifest"):
        recipe.pack_metadata(name, tmp_path)
    inputs = {p.name: "a" * 64 for j in compiler.plan_full_npu_b4(tmp_path, tmp_path) for p in j.inputs}
    export = {"recipe": spec, "candidate": True, "base_recipe_sha256": lock["recipe_sha256"],
              "model_fp": lock["model_fp"], "inputs": lock["inputs"], "onnx": inputs,
              "exporters": dict.fromkeys(recipe.EXPORTERS, "a" * 64)}
    compiled = {"target_arch": "v79", "compiler_sha256": "b" * 64, "export": export,
                "qnn_sdk_version": lock["qnn_sdk_version"],
                "artifacts": [{"name": n, "sha256": "c" * 64} for n in lock["files"]]}
    path = tmp_path / "htp_manifest.json"
    path.write_text(json.dumps(compiled))
    assert recipe.pack_metadata(name, tmp_path)["candidate"]
    for invalid in (False, 1, "true"):
        export["recipe"]["locenc"]["retain_sensitive_int8"] = invalid
        path.write_text(json.dumps(compiled))
        with pytest.raises(ValueError, match="selected recipe"):
            recipe.pack_metadata(name, tmp_path)
