"""VoxCPM2 recipe and artifact checks. Only the exporters need ONNX/PyTorch."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import subprocess
import sys
import tomllib
import zipfile
from pathlib import Path

import voxcpm_layout as layout
from qnn_targets import resolve_target

TOOLS = Path(__file__).resolve().parent
RECIPES = TOOLS.parents[1] / "build" / "recipes"
EXPORTERS = ("export_real_lm.py", "export_real_locenc.py", "export_real_locdit.py",
             "export_common.py", "htp_ops.py", "model_recipe.py")


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify_files(expected: dict, files: dict[str, Path]) -> None:
    if set(expected) != set(files):
        raise ValueError(f"Recipe file set mismatch: {sorted(set(expected) ^ set(files))}")
    for name, path in files.items():
        if not path.is_file() or path.is_symlink() or digest(path) != expected[name]:
            raise ValueError(f"Recipe SHA-256 mismatch or missing regular file: {name}")


def load(name: str, root: Path = RECIPES) -> tuple[dict, dict]:
    if not re.fullmatch(r"[a-z0-9][a-z0-9_-]*", name):
        raise ValueError("Unsafe recipe id")
    path = root / f"{name}.toml"
    recipe = tomllib.loads(path.read_text(encoding="utf-8"))
    lock = json.loads((root / f"{name}.lock.json").read_text(encoding="utf-8"))
    if digest(path) != lock["recipe_sha256"] or recipe["id"] != name:
        raise ValueError("Recipe ID or digest differs from the reviewed lock")
    # Schema 1 included the historical build profile in the signed-off TOML.
    # Keep the archive byte-identical without imposing that profile on new builds.
    lock["archive_profile"] = recipe.pop("profile", None)
    lock["base_id"] = name
    validate(recipe)
    return recipe, lock


def validate(recipe: dict) -> None:
    # Explicitly reject layouts which the current exporters cannot produce.
    for section, keys in ((recipe, ("schema", "kv_length", "prefill_tokens")),
                          (recipe["lm"], ("weight_bits", "v_bits", "down_bits")),
                          (recipe["locdit"], ("weight_bits",)), (recipe["locenc"], ("weight_bits",))):
        for key in keys:
            if type(section[key]) is not int:
                raise ValueError(f"{key} must be an integer")
    if not (recipe["schema"] == 1 and all(type(i) is int for i in recipe["decode_batches"]) and recipe["activation"] == "uint16"
            and recipe["embedding"] == "Q8_0_G32" and recipe["decode_batches"] == [1, 4]
            and recipe["prefill_tokens"] == 16 and recipe["lm"]["weight_bits"] == 4
            and recipe["locdit"]["float_output"] is True and recipe["locenc"]["float_to_lm"] is True):
        raise ValueError("Unsupported VoxCPM2 export layout")
    if any(recipe["lm"][field] not in (4, 8) for field in ("v_bits", "down_bits")):
        raise ValueError("Unsupported LM projection precision")
    if not 64 <= recipe["kv_length"] <= 4096:
        raise ValueError("Unsupported KV length")
    calib = recipe["lm"].get("calibration_length", recipe["kv_length"])
    if type(calib) is not int or not 64 <= calib <= recipe["kv_length"]:
        raise ValueError("Invalid LM calibration length")
    if recipe["locdit"]["weight_bits"] != 8 or recipe["locenc"]["weight_bits"] not in (4, 8):
        raise ValueError("Unsupported acoustic quantization")
    layers(recipe["lm"]["base_float_down"], 28)
    layers(recipe["lm"]["res_float_down"], 8)
    for part, count in (("base", 28), ("res", 8)):
        keep = recipe["lm"].get(f"{part}_int8_down", [])
        layers(keep, count)
        if set(keep).intersection(recipe["lm"][f"{part}_float_down"]):
            raise ValueError("Conflicting INT8 and floating down projections")
        if keep and recipe["lm"]["down_bits"] != 4:
            raise ValueError("INT8 exceptions require INT4 down projections")
    for module in ("locdit", "locenc"):
        layers(recipe[module]["float_down"], 12)
    if type(recipe["locenc"]["retain_sensitive_int8"]) is not bool:
        raise ValueError("Expected a boolean LocEnc policy")


def candidate(path: Path) -> tuple[dict, dict]:
    changes = tomllib.loads(path.read_text(encoding="utf-8"))
    recipe, lock = load(changes.pop("base"))
    # Candidates may pin a different acoustic calibration set without changing
    # the reference checkpoint, source model, tokenizer or archived graph lock.
    if "calibration_sha256" in changes:
        sha = changes.pop("calibration_sha256")
        if not isinstance(sha, str) or not re.fullmatch("[0-9a-f]{64}", sha):
            raise ValueError("Invalid calibration digest")
        lock["inputs"]["_calib_v2_cache.npz"] = sha
        recipe["calibration_sha256"] = sha
    if "kv_length" in changes:
        recipe["kv_length"] = changes.pop("kv_length")
    if "target_arch" in changes:
        recipe["target_arch"] = changes.pop("target_arch")
        if recipe["target_arch"] != "v85":
            raise ValueError("Unsupported candidate target")
    for module, options in changes.items():
        if module not in ("lm", "locenc", "locdit") or not isinstance(options, dict):
            raise ValueError(f"Unknown recipe module: {module}")
        extra = {"base_int8_down", "res_int8_down", "calibration_length"} if module == "lm" else set()
        if options.keys() - recipe[module].keys() - extra:
            raise ValueError(f"Unknown recipe options in {module}")
        recipe[module].update(options)
    validate(recipe)
    # Legacy receipts implicitly calibrated at graph width. Keep their exact
    # identity when an override simply makes that default explicit.
    if recipe["lm"].get("calibration_length") == recipe["kv_length"]:
        del recipe["lm"]["calibration_length"]
    if path.stem == recipe["id"]:
        raise ValueError("Candidate must have its own identity")
    recipe["id"] = path.stem
    return recipe, lock


def resolve(name: str) -> tuple[dict, dict]:
    """Only registered candidate overrides can be selected for packaging."""
    if not re.fullmatch(r"[a-z0-9][a-z0-9_-]*", name):
        raise ValueError("Unsafe recipe id")
    path = RECIPES / "candidates" / f"{name}.toml"
    if path.is_file():
        if (RECIPES / f"{name}.toml").exists():
            raise ValueError("Ambiguous recipe id")
        return candidate(path)
    return load(name)


# Empirical KV512 host limits. Require one hidden and per-head KV comparison per shard.
PREFILL_LIMITS = {"hidden": 0.10, "kv": 0.15}


def verify_prefill_report(report: dict, hashes: dict) -> None:
    expected = {name: hashes[name] for name in layout.LM_INPUTS}
    if (report.get("residual_layout") != layout.PF16_RESIDUAL_LAYOUT_VALUE
            or report.get("graphs") != expected
            or set(report.get("errors", {})) != set(layout.LM_SHARDS)):
        raise ValueError("Missing or stale PF16 verification")
    for metrics in report["errors"].values():
        for key, limit in PREFILL_LIMITS.items():
            value = metrics.get(key)
            if type(value) not in (int, float) or not 0 <= value <= limit:
                raise ValueError(f"Invalid PF16 {key} error")


def verify_export(receipt: dict, spec: dict, lock: dict) -> None:
    trial = spec["id"] != lock["base_id"]
    # Legacy receipts included the original profile inside the recipe.
    actual = dict(receipt["recipe"])
    if "profile" in actual and actual.pop("profile") != lock["archive_profile"]:
        raise ValueError("Unexpected legacy export profile")
    # Python dict equality considers True == 1 and False == 0. Compare typed JSON.
    same_recipe = json.dumps(actual, sort_keys=True) == json.dumps(spec, sort_keys=True)
    if (not same_recipe or receipt["candidate"] is not trial
            or receipt["base_recipe_sha256"] != lock["recipe_sha256"]
            or receipt["model_fp"] != lock["model_fp"]):
        raise ValueError("Export receipt does not match the selected recipe")
    inputs = receipt["inputs"]
    if (set(inputs) != set(lock["inputs"]) or set(receipt["exporters"]) != set(EXPORTERS)
            or set(receipt["onnx"]) != layout.INPUTS):
        raise ValueError("Incomplete export provenance")
    verify_prefill_report(receipt.get("prefill", {}), receipt["onnx"])
    for name, expected in calibration_inputs(lock).items():
        if inputs[name] != expected:
            raise ValueError(f"Source mismatch: {name}")
    for group in (inputs, receipt["exporters"], receipt["onnx"]):
        if not all(re.fullmatch("[0-9a-f]{64}", value) for value in group.values()):
            raise ValueError("Invalid provenance digest")


def effective_precision(spec: dict) -> dict:
    """Summarize backbone defaults and exceptions without implying NPU instruction types."""
    lm, enc, dit = spec["lm"], spec["locenc"], spec["locdit"]
    sensitive = 8 if enc["retain_sensitive_int8"] else enc["weight_bits"]
    return {
        "activation": spec["activation"], "embedding": spec["embedding"],
        "lm": {"q_k_o_gate_up": lm["weight_bits"], "v": lm["v_bits"], "down": lm["down_bits"],
               "base_float_down": lm["base_float_down"], "res_float_down": lm["res_float_down"],
               **{k: lm[k] for k in ("base_int8_down", "res_int8_down") if lm.get(k)}},
        "locdit": {"default": dit["weight_bits"], "float_down": dit["float_down"], "output": "float"},
        "locenc": {"default": enc["weight_bits"], "o_down": sensitive,
                   "expected_float_down": enc["float_down"], "input_and_lm_projection": "float"},
    }


def policy_digest(spec: dict) -> str:
    # Names and graph layout affect artifact identity, not the precision policy.
    return hashlib.sha256(json.dumps(effective_precision(spec), sort_keys=True).encode()).hexdigest()


def calibration_inputs(lock: dict) -> dict:
    # A rebuild generates current LM calibration data, even without a policy override.
    return {k: v for k, v in lock["inputs"].items() if k != "_lm_calib_cache.npz"}


def build_plan(name: str, profile: str, arch: str, *, rebuild: bool = False) -> dict:
    spec, lock = resolve(name)
    return _resolved_plan(spec, lock, profile, arch, rebuild)


def _resolved_plan(spec: dict, lock: dict, profile: str, arch: str, rebuild: bool) -> dict:
    name = spec["id"]
    if spec.get("target_arch", arch) != arch:
        raise ValueError("Candidate target does not match the selected architecture")
    target = resolve_target(arch, profile)
    if not target.native_w4a16:
        raise ValueError("Full-NPU B4 requires a registered native W4A16 target")
    archive = not rebuild and profile == lock["archive_profile"] and name == lock["base_id"]
    return {"id": name, "profile": profile, "policy_sha256": policy_digest(spec), "target_arch": arch,
            "soc_model": target.soc_model, "archive": archive,
            "kv_length": spec["kv_length"], "prefill_tokens": spec["prefill_tokens"],
            "decode_batches": spec["decode_batches"], "precision": effective_precision(spec)}


def pack_metadata(name: str, directory: Path, plan: dict) -> dict:
    spec, lock = resolve(name)
    if plan != _resolved_plan(spec, lock, plan["profile"], plan["target_arch"], not plan["archive"]):
        raise ValueError("Recipe changed since planning")
    if plan["archive"]:
        return {"recipe": spec, "lock": lock}
    path = directory / "htp_manifest.json"
    if path.is_symlink() or not path.is_file():
        raise ValueError("Candidate requires htp_manifest.json")
    compiled = json.loads(path.read_text(encoding="utf-8"))
    verify_export(compiled["export"], spec, lock)
    if (compiled["target_arch"] != plan["target_arch"]
            or compiled["soc_model"] != plan["soc_model"]
            or compiled["htp_arch"] != plan["target_arch"].removeprefix("v")
            or not re.fullmatch("[0-9a-f]{64}", compiled["compiler_sha256"])
            or not compiled["qnn_sdk_version"]):
        raise ValueError("Candidate compiler target or SDK mismatch")
    artifacts = {item["name"]: item["sha256"] for item in compiled["artifacts"]}
    if set(artifacts) != layout.ARTIFACTS or len(compiled["artifacts"]) != len(artifacts):
        raise ValueError("Candidate requires a complete shared graph set")
    candidate_lock = {key: lock[key] for key in ("source_qtts_sha256", "slim_sha256", "model_fp")}
    candidate_lock["qnn_sdk_version"] = compiled["qnn_sdk_version"]
    return {"recipe": spec, "lock": {**candidate_lock, "files": artifacts},
            "candidate": True, "compiler": compiled}


def layers(values: list[int], count: int) -> str:
    if (not isinstance(values, list) or any(type(i) is not int or not 0 <= i < count for i in values)
            or sorted(set(values)) != values):
        raise ValueError(f"Invalid layer selection: {values}")
    return ",".join(map(str, values))


def export_commands(recipe: dict, hf: Path, cache: Path, out: Path):
    common = ["--hf-dir", str(hf), "--out-dir", str(out)]
    acoustic = common + ["--calib-cache", str(cache / "_calib_v2_cache.npz")]
    dit, enc, lm = recipe["locdit"], recipe["locenc"], recipe["lm"]
    yield ["export_real_locdit.py", *acoustic, "--precision", f"w{dit['weight_bits']}a16",
           "--batch-sizes", ",".join(map(str, recipe["decode_batches"])),
           "--float-down", layers(dit["float_down"], 12)]
    yield ["export_real_locenc.py", *acoustic, "--weight-bits", str(enc["weight_bits"]),
           "--retain-sensitive-int8" if enc["retain_sensitive_int8"] else "--no-retain-sensitive-int8",
           "--expect-float-down", layers(enc["float_down"], 12)]
    for size in (1, recipe["prefill_tokens"]):
        command = ["export_real_lm.py", *common, "--cache-path", str(out / "_lm_calib_cache.npz"),
               "--calib-npz", str(cache / "_calib_v2_cache.npz"),
               "--seq-len", str(size), "--max-seq", str(recipe["kv_length"]),
               "--down-bits", str(lm["down_bits"]), "--v-bits", str(lm["v_bits"]),
               "--base-float-down", layers(lm["base_float_down"], 28),
               "--res-float-down", layers(lm["res_float_down"], 8)]
        if "calibration_length" in lm:
            command.extend(["--calib-max-seq", str(lm["calibration_length"])])
        for part, count in (("base", 28), ("res", 8)):
            if keep := lm.get(f"{part}_int8_down"):
                command.extend([f"--w8-{part}-down", layers(keep, count)])
        if size == 16:
            command.extend(["--prefill-report", str(out / "prefill.json")])
        yield command


def extract_reference(apk: Path, lock: dict, out: Path) -> None:
    """Restore only reviewed assets. Never extract arbitrary APK paths."""
    if digest(apk) != lock["reference_apk_sha256"]:
        raise ValueError("Reference APK SHA-256 mismatch")
    members = {"assets/voxcpm2.qtts": lock["slim_sha256"]}
    members.update({"assets/accel/qnn/" + name: sha for name, sha in lock["files"].items()})
    out.mkdir(parents=True, exist_ok=False)
    with zipfile.ZipFile(apk) as archive:
        for member, expected in members.items():
            dest = out / Path(member).name
            with archive.open(member) as src, dest.open("xb") as dst:
                shutil.copyfileobj(src, dst, 1024 * 1024)
            if digest(dest) != expected:
                raise ValueError(f"Reference artifact mismatch: {member}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--recipe", help="Registered policy ID. Export recalibrates; --extract-apk restores the archive")
    source.add_argument("--candidate", type=Path, help="Trial overrides, never update the reference")
    parser.add_argument("--extract-apk", type=Path, help="Restore immutable reference artifacts")
    parser.add_argument("--hf-dir", type=Path)
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    name = args.candidate.stem if args.candidate else args.recipe
    if args.candidate and args.candidate.resolve() != (RECIPES / "candidates" / f"{name}.toml").resolve():
        parser.error("Register the candidate under build/recipes/candidates before export")
    recipe, lock = resolve(name)
    if args.extract_apk:
        if name != lock["base_id"] or args.dry_run or args.hf_dir or args.cache_dir:
            parser.error("--extract-apk needs only --recipe and --out-dir")
        extract_reference(args.extract_apk, lock, args.out_dir)
        print(f"Restored {len(lock['files'])} graph artifacts and slim model")
        return
    if not args.hf_dir or not args.cache_dir:
        parser.error("Export requires --hf-dir and --cache-dir")
    if not __debug__:
        parser.error("Export verification requires Python assertions")
    commands = list(export_commands(recipe, args.hf_dir, args.cache_dir, args.out_dir))
    if args.dry_run:
        print(json.dumps(commands, indent=2))
        return
    expected = calibration_inputs(lock)
    verify_files(expected, {
        name: (args.cache_dir if name.endswith(".npz") else args.hf_dir) / name
        for name in expected
    })
    args.out_dir.mkdir(parents=True, exist_ok=False)
    for command in commands:
        subprocess.run([sys.executable, str(TOOLS / command[0]), *command[1:]], check=True)
    record_export(recipe, lock, args.out_dir)


def record_export(recipe: dict, lock: dict, out: Path) -> None:
    inputs = calibration_inputs(lock)
    inputs["_lm_calib_cache.npz"] = digest(out / "_lm_calib_cache.npz")
    for module in ("locdit", "locenc"):
        for width in recipe["decode_batches"]:
            src = out / f"{module}_v2_real_b{width}_w{recipe[module]['weight_bits']}a16.onnx"
            src.rename(out / f"voxcpm2.{module}.b{width}.onnx")
    names = layout.INPUTS
    if names != {p.name for p in out.glob("*.onnx")}:
        raise ValueError("Incomplete compiler input set")
    receipt = {"recipe": recipe, "candidate": recipe["id"] != lock["base_id"], "inputs": inputs,
               "exporters": {name: digest(TOOLS / name) for name in EXPORTERS},
               "model_fp": lock["model_fp"],
               "base_recipe_sha256": lock["recipe_sha256"],
               "onnx": {name: digest(out / name) for name in sorted(names)}}
    receipt["prefill"] = json.loads((out / "prefill.json").read_text(encoding="utf-8"))
    verify_prefill_report(receipt["prefill"], receipt["onnx"])
    (out / "export-receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")


if __name__ == "__main__":
    main()
