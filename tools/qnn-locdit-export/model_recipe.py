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

TOOLS = Path(__file__).resolve().parent
RECIPES = TOOLS.parents[1] / "build" / "recipes"
EXPORTERS = ("export_real_lm.py", "export_real_locenc.py", "export_real_locdit.py",
             "export_common.py", "model_recipe.py")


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
    if not (recipe["schema"] == 1 and recipe["activation"] == "uint16"
            and recipe["embedding"] == "Q8_0_G32" and recipe["decode_batches"] == [1, 4]
            and recipe["prefill_tokens"] == 16 and recipe["lm"]["weight_bits"] == 4
            and recipe["locdit"]["float_output"] is True and recipe["locenc"]["float_to_lm"] is True):
        raise ValueError("Unsupported VoxCPM2 export layout")
    if any(recipe["lm"][field] not in (4, 8) for field in ("v_bits", "down_bits")):
        raise ValueError("Unsupported LM projection precision")
    if not 64 <= recipe["kv_length"] <= 4096:
        raise ValueError("Unsupported KV length")
    if recipe["locdit"]["weight_bits"] != 8 or recipe["locenc"]["weight_bits"] not in (4, 8):
        raise ValueError("Unsupported acoustic quantization")
    layers(recipe["lm"]["base_float_down"], 28)
    layers(recipe["lm"]["res_float_down"], 8)
    for module in ("locdit", "locenc"):
        layers(recipe[module]["float_down"], 12)
    if type(recipe["locenc"]["retain_sensitive_int8"]) is not bool:
        raise ValueError("Expected a boolean LocEnc policy")


def candidate(path: Path) -> tuple[dict, dict]:
    changes = tomllib.loads(path.read_text(encoding="utf-8"))
    recipe, lock = load(changes.pop("base"))
    for module, options in changes.items():
        if module not in ("lm", "locenc", "locdit") or not isinstance(options, dict):
            raise ValueError(f"Unknown recipe module: {module}")
        if options.keys() - recipe[module].keys():
            raise ValueError(f"Unknown recipe options in {module}")
        recipe[module].update(options)
    validate(recipe)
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
    from compile_htp_offline import DEFAULT_LM_SHARDS
    expected = {sg + suffix: hashes[sg + suffix] for sg in DEFAULT_LM_SHARDS
                for suffix in (".onnx", ".pf16.onnx")}
    if report.get("graphs") != expected or set(report.get("errors", {})) != set(DEFAULT_LM_SHARDS):
        raise ValueError("Missing or stale PF16 verification")
    for metrics in report["errors"].values():
        for key, limit in PREFILL_LIMITS.items():
            value = metrics.get(key)
            if type(value) not in (int, float) or not 0 <= value <= limit:
                raise ValueError(f"Invalid PF16 {key} error")


def verify_export(receipt: dict, spec: dict, lock: dict) -> None:
    trial = (RECIPES / "candidates" / f"{spec['id']}.toml").is_file()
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
    from compile_htp_offline import plan_full_npu_b4
    required = {p.name for job in plan_full_npu_b4(Path(), Path()) for p in job.inputs}
    if (set(inputs) != set(lock["inputs"]) or set(receipt["exporters"]) != set(EXPORTERS)
            or set(receipt["onnx"]) != required):
        raise ValueError("Incomplete export provenance")
    verify_prefill_report(receipt.get("prefill", {}), receipt["onnx"])
    for name, expected in lock["inputs"].items():
        if name == "_lm_calib_cache.npz" and trial:
            continue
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
               "base_float_down": lm["base_float_down"], "res_float_down": lm["res_float_down"]},
        "locdit": {"default": dit["weight_bits"], "float_down": dit["float_down"], "output": "float"},
        "locenc": {"default": enc["weight_bits"], "o_down": sensitive,
                   "expected_float_down": enc["float_down"], "input_and_lm_projection": "float"},
    }


def policy_digest(spec: dict) -> str:
    return hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()


def build_plan(name: str, profile: str, arch: str) -> dict:
    from compile_htp_offline import HEXAGON_TARGETS
    spec, lock = resolve(name)
    target = HEXAGON_TARGETS.get(arch)
    if not target or not target.native_w4a16:
        raise ValueError("Full-NPU B4 requires a registered native W4A16 target")
    archive = profile == lock["archive_profile"] and (RECIPES / f"{name}.toml").is_file()
    if profile != f"voxcpm2-npu-{arch}":
        raise ValueError("ModelPack profile and architecture disagree")
    return {"id": name, "policy_sha256": policy_digest(spec), "target_arch": arch,
            "soc_model": target.soc_model, "archive": archive,
            "kv_length": spec["kv_length"], "prefill_tokens": spec["prefill_tokens"],
            "decode_batches": spec["decode_batches"], "precision": effective_precision(spec)}


def pack_metadata(name: str, directory: Path, plan: dict) -> dict:
    spec, lock = resolve(name)
    if plan["policy_sha256"] != policy_digest(spec):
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
    if set(artifacts) != set(lock["files"]) or len(compiled["artifacts"]) != len(artifacts):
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
        command = ["export_real_lm.py", *common, "--cache-path", str(cache / "_lm_calib_cache.npz"),
               "--seq-len", str(size), "--max-seq", str(recipe["kv_length"]),
               "--down-bits", str(lm["down_bits"]), "--v-bits", str(lm["v_bits"]),
               "--base-float-down", layers(lm["base_float_down"], 28),
               "--res-float-down", layers(lm["res_float_down"], 8)]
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
    source.add_argument("--recipe", help="Recheck a frozen reference with current quality gates")
    source.add_argument("--candidate", type=Path, help="Trial overrides, never update the reference")
    parser.add_argument("--extract-apk", type=Path, help="Restore immutable reference artifacts")
    parser.add_argument("--hf-dir", type=Path)
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    recipe, lock = candidate(args.candidate) if args.candidate else load(args.recipe)
    if args.extract_apk:
        if args.candidate or args.dry_run or args.hf_dir or args.cache_dir:
            parser.error("--extract-apk needs only --recipe and --out-dir")
        extract_reference(args.extract_apk, lock, args.out_dir)
        print(f"Restored {len(lock['files'])} graph artifacts and slim model")
        return
    if not args.hf_dir or not args.cache_dir:
        parser.error("Export requires --hf-dir and --cache-dir")
    if not __debug__:
        parser.error("Export verification requires Python assertions")
    commands = list(export_commands(recipe, args.hf_dir, args.cache_dir, args.out_dir))
    if args.candidate:
        # A private, initially absent cache is produced by decode and reused by PF16.
        for cmd in commands:
            if "--cache-path" in cmd:
                cmd[cmd.index("--cache-path") + 1] = str(args.out_dir / "_lm_calib_cache.npz")
                cmd.extend(["--calib-npz", str(args.cache_dir / "_calib_v2_cache.npz")])
    if args.dry_run:
        print(json.dumps(commands, indent=2))
        return
    expected = lock["inputs"].copy()
    if args.candidate:
        # Historic caches without KV metadata must never be relabelled as schema v2.
        expected.pop("_lm_calib_cache.npz")
    verify_files(expected, {
        name: (args.cache_dir if name.endswith(".npz") else args.hf_dir) / name
        for name in expected
    })
    args.out_dir.mkdir(parents=True, exist_ok=False)
    for command in commands:
        subprocess.run([sys.executable, str(TOOLS / command[0]), *command[1:]], check=True)
    record_export(recipe, lock, args.out_dir, bool(args.candidate))


def record_export(recipe: dict, lock: dict, out: Path, trial: bool) -> None:
    raw = {p.name: p for p in out.glob("*.onnx")}
    files = {k: v for k, v in lock["onnx"].items() if not k.endswith(".b4.onnx")}
    if not trial:
        verify_files(files, raw)
    inputs = lock["inputs"].copy()
    if trial:
        inputs["_lm_calib_cache.npz"] = digest(out / "_lm_calib_cache.npz")
    for module in ("locdit", "locenc"):
        for width in recipe["decode_batches"]:
            src = out / f"{module}_v2_real_b{width}_w{recipe[module]['weight_bits']}a16.onnx"
            src.rename(out / f"voxcpm2.{module}.b{width}.onnx")
    from compile_htp_offline import plan_full_npu_b4
    names = {p.name for job in plan_full_npu_b4(out, out) for p in job.inputs}
    if names != {p.name for p in out.glob("*.onnx")}:
        raise ValueError("Incomplete compiler input set")
    receipt = {"recipe": recipe, "candidate": trial, "inputs": inputs,
               "exporters": {name: digest(TOOLS / name) for name in EXPORTERS},
               "model_fp": lock["model_fp"],
               "base_recipe_sha256": lock["recipe_sha256"],
               "onnx": {name: digest(out / name) for name in sorted(names)}}
    receipt["prefill"] = json.loads((out / "prefill.json").read_text(encoding="utf-8"))
    verify_prefill_report(receipt["prefill"], receipt["onnx"])
    (out / "export-receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")


if __name__ == "__main__":
    main()
