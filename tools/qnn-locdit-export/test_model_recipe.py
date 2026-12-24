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


def prefill_report(inputs):
    from compile_htp_offline import DEFAULT_LM_SHARDS
    return {
        "residual_layout": "4d",
        "graphs": {n: h for n, h in inputs.items() if "_lm." in n},
        "errors": {sg: {"hidden": 0.05, "kv": 0.1} for sg in DEFAULT_LM_SHARDS},
    }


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
    with pytest.raises(ValueError, match="PF16"):
        compiler.check_export_receipt(tmp_path, jobs, lock["model_fp"])
    expected["prefill"] = prefill_report(expected["onnx"])
    (tmp_path / "export-receipt.json").write_text(json.dumps(expected))
    assert compiler.check_export_receipt(tmp_path, jobs, lock["model_fp"]) == expected
    missing_htp_ops = json.loads(json.dumps(expected))
    missing_htp_ops["exporters"].pop("htp_ops.py")
    (tmp_path / "export-receipt.json").write_text(json.dumps(missing_htp_ops))
    with pytest.raises(ValueError, match="Incomplete export provenance"):
        compiler.check_export_receipt(tmp_path, jobs, lock["model_fp"])
    (tmp_path / "export-receipt.json").write_text(json.dumps(expected))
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
    plan = recipe.build_plan(name, "voxcpm2-npu-v79", "v79")
    with pytest.raises(ValueError, match="htp_manifest"):
        recipe.pack_metadata(name, tmp_path, plan)
    inputs = {p.name: "a" * 64 for j in compiler.plan_full_npu_b4(tmp_path, tmp_path) for p in j.inputs}
    export = {"recipe": spec, "candidate": True, "base_recipe_sha256": lock["recipe_sha256"],
              "model_fp": lock["model_fp"], "inputs": lock["inputs"], "onnx": inputs,
              "exporters": dict.fromkeys(recipe.EXPORTERS, "a" * 64)}
    export["prefill"] = prefill_report(inputs)
    compiled = {"target_arch": "v79", "htp_arch": "79", "soc_model": "69", "compiler_sha256": "b" * 64, "export": export,
                "qnn_sdk_version": lock["qnn_sdk_version"],
                "artifacts": [{"name": n, "sha256": "c" * 64} for n in lock["files"]]}
    path = tmp_path / "htp_manifest.json"
    path.write_text(json.dumps(compiled))
    assert recipe.pack_metadata(name, tmp_path, plan)["candidate"]
    other = recipe.build_plan(name, "voxcpm2-npu-v81", "v81")
    with pytest.raises(ValueError, match="target"):
        recipe.pack_metadata(name, tmp_path, other)
    for invalid in (False, 1, "true"):
        export["recipe"]["locenc"]["retain_sensitive_int8"] = invalid
        path.write_text(json.dumps(compiled))
        with pytest.raises(ValueError, match="selected recipe"):
            recipe.pack_metadata(name, tmp_path, plan)


@pytest.mark.parametrize("value", ["4.0", "true"])
def test_invalid_integer_rejected_during_resolution(tmp_path, value):
    path = tmp_path / "trial.toml"
    path.write_text(f'base="voxcpm2-v3"\n[lm]\nv_bits={value}\n')
    with pytest.raises(ValueError, match="integer"):
        recipe.candidate(path)


def test_archive_does_not_transfer_to_another_architecture(tmp_path):
    plan = recipe.build_plan("voxcpm2-v3", "voxcpm2-npu-v81", "v81")
    assert not plan["archive"]
    with pytest.raises(ValueError, match="htp_manifest"):
        recipe.pack_metadata("voxcpm2-v3", tmp_path, plan)

def test_candidate_cannot_relabel_a_profile_or_reuse_stale_prefill_results():
    import compile_htp_offline as compiler
    with pytest.raises(ValueError, match="architecture disagree"):
        recipe.build_plan("v3-locenc-mixed", "voxcpm2-npu-v79", "v81")
    inputs = {p.name: "a" * 64 for job in compiler.plan_full_npu_b4(Path(), Path()) for p in job.inputs}
    report = prefill_report(inputs)
    report["graphs"]["voxcpm2.res_lm.pf16.onnx"] = "b" * 64
    with pytest.raises(ValueError, match="stale PF16"):
        recipe.verify_prefill_report(report, inputs)
    report = prefill_report(inputs)
    report.pop("residual_layout")
    with pytest.raises(ValueError, match="stale PF16"):
        recipe.verify_prefill_report(report, inputs)
    report = prefill_report(inputs)
    report["residual_layout"] = "2d"
    with pytest.raises(ValueError, match="stale PF16"):
        recipe.verify_prefill_report(report, inputs)
    report = prefill_report(inputs)
    report["errors"]["voxcpm2.res_lm"]["kv"] = float("nan")
    with pytest.raises(ValueError, match="Invalid PF16"):
        recipe.verify_prefill_report(report, inputs)


def test_policy_identity_is_content_based(tmp_path):
    from copy import deepcopy
    spec, _ = recipe.resolve("voxcpm2-v3")
    alias = dict(spec, id="alias", kv_length=256)
    assert recipe.policy_digest(alias) == recipe.policy_digest(spec)
    changed = deepcopy(alias)
    changed["lm"]["v_bits"] = 4
    assert recipe.policy_digest(changed) != recipe.policy_digest(spec)
    for policy in (spec, changed):
        decode = list(recipe.export_commands(policy, tmp_path, tmp_path / "old", tmp_path / "new"))[2]
        assert decode[decode.index("--cache-path") + 1] == str(tmp_path / "new/_lm_calib_cache.npz")
        assert "--calib-npz" in decode
    with pytest.raises(ValueError):
        recipe.validate(dict(spec, decode_batches=[True, 4]))


def test_layout_covers_locked_archive_and_compiler():
    import compile_htp_offline as compiler
    import voxcpm_layout as layout
    _, lock = recipe.load("voxcpm2-v3")
    jobs = compiler.plan_full_npu_b4(Path(), Path())
    assert layout.ARTIFACTS == set(lock["files"])
    assert layout.INPUTS == {p.name for job in jobs for p in job.inputs}
    assert layout.ARTIFACTS == {p.name for job in jobs for p in job.outputs} | set(layout.WEIGHTS.values())


def test_registered_soc_resolves_without_reusing_arch_default():
    from qnn_targets import resolve_target
    assert resolve_target("v69", "voxcpm2-npu-sm8450").soc_model == "36"
    assert resolve_target("v69").soc_model == "42"
    assert resolve_target("v85").soc_model == "113"
    assert resolve_target("v85", "voxcpm2-npu-sm8950").soc_model == "113"
    assert resolve_target("v85", "voxcpm2-npu-sm8975").soc_model == "103"
    with pytest.raises(ValueError):
        resolve_target("v81", "voxcpm2-npu-sm8750")


@pytest.mark.parametrize("length", [256, 512])
@pytest.mark.parametrize("kind", ["mixed", "standard"])
def test_xiaomi18_export_matrix(kind, length):
    name = f"xiaomi18-{kind}-{length}"
    spec, lock = recipe.resolve(name)
    plan = recipe.build_plan(name, "voxcpm2-npu-v85", "v85")
    assert not plan["archive"] and plan["kv_length"] == length
    assert plan["precision"]["locenc"]["o_down"] == 8
    assert spec["calibration_sha256"] == recipe.calibration_inputs(lock)["_calib_v2_cache.npz"]
    assert lock["model_fp"] == recipe.load("voxcpm2-v3")[1]["model_fp"]
    with pytest.raises(ValueError, match="target"):
        recipe.build_plan(name, "voxcpm2-npu-v79", "v79")
    _, _, decode, prefill = recipe.export_commands(spec, Path("hf"), Path("cache"), Path("out"))
    for cmd in (decode, prefill):
        assert cmd[cmd.index("--max-seq") + 1] == str(length)
        if length == 256:
            # Keep the original 256 recipe receipt and export CLI valid.
            assert "calibration_length" not in spec["lm"]
            assert "--calib-max-seq" not in cmd
        else:
            assert cmd[cmd.index("--calib-max-seq") + 1] == "256"
        assert cmd[cmd.index("--base-float-down") + 1] == "2,27"
        assert cmd[cmd.index("--v-bits") + 1] == "8"
        if kind == "mixed":
            assert cmd[cmd.index("--down-bits") + 1] == "4"
            assert cmd[cmd.index("--w8-base-down") + 1] == "1,26"
            assert plan["precision"]["lm"]["base_int8_down"] == [1, 26]
        else:
            assert cmd[cmd.index("--down-bits") + 1] == "8"
            assert "--w8-base-down" not in cmd
    assert "--prefill-report" in prefill


@pytest.mark.parametrize("indices", [[1, 1], [True], [-1], [28], [2], [27]])
def test_invalid_int8_exceptions(indices):
    spec, _ = recipe.resolve("xiaomi18-mixed-256")
    spec["lm"]["base_int8_down"] = indices
    with pytest.raises(ValueError):
        recipe.validate(spec)


@pytest.mark.parametrize("width", [True, 63, 257, 256.0, "256"])
def test_calibration_length_requires_bounded_integer(width):
    spec, _ = recipe.resolve("xiaomi18-mixed-256")
    spec["lm"]["calibration_length"] = width
    with pytest.raises(ValueError, match="calibration length"):
        recipe.validate(spec)


def test_paired_trials_share_corpus_but_use_private_caches(tmp_path):
    corpora = set()
    caches = set()
    for length in (256, 512):
        for kind in ("mixed", "standard"):
            name = f"xiaomi18-{kind}-{length}"
            spec, lock = recipe.resolve(name)
            _, _, decode, prefill = recipe.export_commands(spec, Path("hf"), Path("cache"), tmp_path / name)
            cache = decode[decode.index("--cache-path") + 1]
            assert cache == prefill[prefill.index("--cache-path") + 1]
            caches.add(cache)
            corpora.add((lock["inputs"]["_calib_v2_cache.npz"],
                         spec["lm"].get("calibration_length", spec["kv_length"])))
    assert len(caches) == 4
    assert len(corpora) == 1
    assert corpora.pop()[1] == 256
