#!/usr/bin/env python3
"""One-click CoreML ANE exporter for Ming 3.0 TTS 0.5B (`ming_dense`).

Produces either:
  - Default **MultiFunction 14-dir** layout (`ming.lm0..5.mlmodelc` with shared-weight
    `"decode"` + `"prefill"`, `ming.dit.mlmodelc`, `ming.feedback.mlmodelc`, `ming.wave0..5.mlmodelc`)
  - Optional `--standalone-lm` **20-dir** layout (`ming.dec0..5.mlmodelc` + `ming.prefill0..5.mlmodelc`)
Plus `accel_bundle_manifest.json` aligned 1:1 with `crates/voice-apple-coreml/src/ming/bundle.rs`.

Strictly lazy-imports `torch`, `coremltools`, and `ai_edge_litert` so pure-Linux CI hosts can
import and test directory safety, manifest generation, and static gating with zero ML wheels.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[2]
_PACKER_DIR = str(REPO_ROOT / "tools" / "qtts-packer")
if _PACKER_DIR not in sys.path:
    sys.path.insert(0, _PACKER_DIR)

if __package__ in (None, ""):
    import importlib.util

    _PKG_NAME = "bellbird_ming_coreml"
    if _PKG_NAME not in sys.modules:
        _spec = importlib.util.spec_from_file_location(
            _PKG_NAME,
            HERE / "__init__.py",
            submodule_search_locations=[str(HERE)],
        )
        assert _spec is not None and _spec.loader is not None
        _pkg = importlib.util.module_from_spec(_spec)
        sys.modules[_PKG_NAME] = _pkg
        _spec.loader.exec_module(_pkg)
    from bellbird_ming_coreml import ane_layers as al  # type: ignore[no-redef]
    from bellbird_ming_coreml.compat_gate import (  # type: ignore[no-redef]
        MANIFEST_FILENAME,
        read_qtts_model_fp,
        validate_ming_bundle_static,
        validate_model_fp_hex,
    )
    from bellbird_ming_coreml.extract_weights import (  # type: ignore[no-redef]
        extract_all_weights,
        verify_lm_shard_weight_parity,
    )
else:
    from . import ane_layers as al
    from .compat_gate import (
        MANIFEST_FILENAME,
        read_qtts_model_fp,
        validate_ming_bundle_static,
        validate_model_fp_hex,
    )
    from .extract_weights import extract_all_weights, verify_lm_shard_weight_parity

VALID_QUANTS = ("int8", "fp16")


def _paths_overlap(a: Path, b: Path) -> bool:
    ra = a.resolve()
    rb = b.resolve()
    return ra == rb or ra in rb.parents or rb in ra.parents


def _assert_disjoint_output(out_dir: Path, inputs: Sequence[tuple[str, Path | None]]) -> None:
    if out_dir.is_symlink():
        raise ValueError(f"out_dir must not be a symlink: {out_dir}")
    out_resolved = out_dir.resolve()
    for label, inp in inputs:
        if inp is None:
            continue
        if _paths_overlap(out_resolved, inp):
            raise ValueError(
                f"out_dir ({out_resolved}) overlaps input {label} ({inp.resolve()}); "
                "refusing to destroy source"
            )


def _assert_safe_output_dir(out_resolved: Path, *, overwrite_nonempty: bool) -> None:
    """Protect non-empty directories and foreign (`qnn:*`, `litert:npu`, etc.) bundles.

    - If `out_dir/accel_bundle_manifest.json` exists (or is a symlink), it MUST be a regular
      JSON object with `backend_id == "coreml"` and `target_tag == "coreml:ane"`. Even with
      `--overwrite-nonempty`, foreign or corrupt manifest directories are refused.
    - If `out_dir` is non-empty and `--overwrite-nonempty` was not passed, refuse.
    """
    if not out_resolved.exists():
        return
    if not out_resolved.is_dir():
        raise ValueError(f"out_dir exists and is not a directory: {out_resolved}")
    if not any(out_resolved.iterdir()):
        return

    manifest = out_resolved / MANIFEST_FILENAME
    if manifest.exists() or manifest.is_symlink():
        if manifest.is_symlink() or not manifest.is_file():
            raise ValueError(
                f"out_dir ({out_resolved}) contains symlinked or non-regular {MANIFEST_FILENAME}; "
                "refusing to overwrite"
            )
        try:
            doc = json.loads(manifest.read_text(encoding="utf-8"))
        except Exception as exc:  # noqa: BLE001
            raise ValueError(
                f"out_dir ({out_resolved}) contains malformed {MANIFEST_FILENAME}: {exc}; "
                "refusing to overwrite"
            ) from exc
        if (
            not isinstance(doc, dict)
            or doc.get("backend_id") != "coreml"
            or doc.get("target_tag") != "coreml:ane"
        ):
            raise ValueError(
                f"out_dir ({out_resolved}) is a non-coreml:ane bundle "
                f"(backend_id={doc.get('backend_id') if isinstance(doc, dict) else None!r}, "
                f"target_tag={doc.get('target_tag') if isinstance(doc, dict) else None!r}); "
                "refusing to overwrite even with --overwrite-nonempty"
            )

    if not overwrite_nonempty:
        raise ValueError(
            f"out_dir ({out_resolved}) is non-empty; pass --overwrite-nonempty to replace it"
        )


def _backup_replace_dir(staging: Path, target: Path) -> None:
    """Publish `staging` into `target` via two-step backup swap with automatic rollback."""
    backup: Path | None = None
    if target.exists():
        backup = Path(tempfile.mkdtemp(prefix=f".{target.name}.old-", dir=target.parent))
        backup.rmdir()
        os.replace(target, backup)
    try:
        os.replace(staging, target)
    except BaseException:
        if backup is not None and backup.exists():
            os.replace(backup, target)
        raise
    if backup is not None and backup.exists():
        shutil.rmtree(backup, ignore_errors=True)


def build_ming_manifest(
    model_fp: str,
    *,
    standalone_lm: bool = False,
    quant: str = "int8",
) -> dict[str, Any]:
    """Build `accel_bundle_manifest.json` aligned 1:1 with `crates/voice-apple-coreml/src/ming/bundle.rs`."""
    fp_hex = validate_model_fp_hex(model_fp)
    if quant not in VALID_QUANTS:
        raise ValueError(f"Unsupported quant recipe {quant!r}; expected one of {VALID_QUANTS}")

    subgraphs: dict[str, dict[str, Any]] = {
        "ming.dit": {"mlmodelc": "ming.dit.mlmodelc", "function": None},
        "ming.feedback": {"mlmodelc": "ming.feedback.mlmodelc", "function": None},
    }
    for i in range(al.MING_LM_SHARDS):
        if standalone_lm:
            subgraphs[f"ming.dec{i}"] = {"mlmodelc": f"ming.dec{i}.mlmodelc", "function": None}
            subgraphs[f"ming.prefill{i}"] = {
                "mlmodelc": f"ming.prefill{i}.mlmodelc",
                "function": None,
            }
        else:
            subgraphs[f"ming.dec{i}"] = {"mlmodelc": f"ming.lm{i}.mlmodelc", "function": "decode"}
            subgraphs[f"ming.prefill{i}"] = {
                "mlmodelc": f"ming.lm{i}.mlmodelc",
                "function": "prefill",
            }
    for i in range(al.MING_WAVE_SHARDS):
        subgraphs[f"ming.wave{i}"] = {"mlmodelc": f"ming.wave{i}.mlmodelc", "function": None}

    return {
        "schema_version": 1,
        "runtime_abi": 3,
        "backend_id": "coreml",
        "target_tag": "coreml:ane",
        "model_fp": fp_hex,
        "quant_recipe": "int8_per_channel" if quant == "int8" else "fp16",
        "layout": "standalone_20" if standalone_lm else "multifn_14",
        "requires": {
            "fp16": True,
            "min_vtcm_mb": 0,
        },
        "subgraphs": subgraphs,
    }


def _write_manifest(out_dir: Path, manifest: dict[str, Any]) -> Path:
    path = out_dir / MANIFEST_FILENAME
    path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return path


def _require_coreml_stack():
    import coremltools as ct
    import coremltools.optimize.coreml as cto
    import torch
    from coremltools.models.utils import MultiFunctionDescriptor, save_multifunction

    return torch, ct, cto, MultiFunctionDescriptor, save_multifunction


def _apply_quant(mlmodel: Any, quant: str, cto: Any) -> Any:
    if quant == "fp16":
        return mlmodel
    if quant == "int8":
        cfg = cto.OptimizationConfig(
            global_config=cto.OpLinearQuantizerConfig(
                mode="linear_symmetric",
                dtype="int8",
                granularity="per_channel",
            )
        )
        return cto.linear_quantize_weights(mlmodel, cfg)
    raise ValueError(f"Unsupported quant recipe: {quant!r}")


def _compile_mlpackage(pkg_path: Path, mlc_path: Path, *, compile_bin: Path | None = None) -> None:
    if mlc_path.exists():
        shutil.rmtree(mlc_path)
    mlc_path.parent.mkdir(parents=True, exist_ok=True)
    if compile_bin is not None:
        subprocess.run([str(compile_bin), str(pkg_path), str(mlc_path)], check=True)
        return
    subprocess.run(
        ["xcrun", "coremlcompiler", "compile", str(pkg_path), str(mlc_path.parent)],
        check=True,
    )
    produced = mlc_path.parent / f"{pkg_path.stem}.mlmodelc"
    if produced != mlc_path:
        if mlc_path.exists():
            shutil.rmtree(mlc_path)
        produced.rename(mlc_path)


def _load_npz_dict(path: Path) -> dict[str, np.ndarray]:
    if path.is_symlink() or not path.is_file():
        raise FileNotFoundError(f"Missing or symlinked weight archive: {path}")
    with np.load(path) as data:
        return {k: np.array(data[k], copy=True) for k in data.files}


def _convert_and_validate(
    name: str,
    mod: Any,
    ex_inputs: tuple[Any, ...],
    in_specs: list[Any],
    out_specs: list[Any],
    *,
    quant: str,
    torch: Any,
    ct: Any,
    cto: Any,
) -> Any:
    with torch.no_grad():
        traced = torch.jit.trace(mod.eval(), ex_inputs, check_trace=False)
    ml = ct.convert(
        traced,
        inputs=in_specs,
        outputs=out_specs,
        convert_to="mlprogram",
        compute_precision=ct.precision.FLOAT16,
        minimum_deployment_target=ct.target.iOS18,
    )
    ml = _apply_quant(ml, quant, cto)
    op_count, violations = al.validate_mil_program(ml, max_ops=al.MAX_MIL_OPS_PER_SHARD)
    if violations:
        raise ValueError(f"MIL gate failed for {name} (ops={op_count}): {violations}")
    return ml


def _export_coreml_models(
    *,
    weights_dir: Path,
    stage_dir: Path,
    work_dir: Path,
    standalone_lm: bool,
    quant: str,
    compile_bin: Path | None,
) -> None:
    torch, ct, cto, MultiFunctionDescriptor, save_multifunction = _require_coreml_stack()

    def _tensor_specs(spec_key: str) -> tuple[list[Any], list[Any]]:
        entry = al.MING_SUBGRAPH_IO_SPECS[spec_key]
        in_specs = [ct.TensorType(n, shape, np.float16) for n, shape in entry["inputs"]]
        out_specs = [ct.TensorType(n, dtype=np.float16) for n, _ in entry["outputs"]]
        return in_specs, out_specs

    def _save_single(name: str, mod: Any, ex: tuple[Any, ...], spec_key: str) -> None:
        in_specs, out_specs = _tensor_specs(spec_key)
        ml = _convert_and_validate(
            name, mod, ex, in_specs, out_specs, quant=quant, torch=torch, ct=ct, cto=cto
        )
        pkg = work_dir / f"{name}.mlpackage"
        mlc = stage_dir / f"{name}.mlmodelc"
        if pkg.exists():
            shutil.rmtree(pkg)
        ml.save(str(pkg))
        _compile_mlpackage(pkg, mlc, compile_bin=compile_bin)
        shutil.rmtree(pkg)

    # 1. LM shards (6x4L): MultiFunction weight-shared by default, or standalone dec/prefill.
    dec_ex = (
        torch.zeros(1, 896, 1, 1),
        torch.zeros(1, 16, al.MING_DEC_CAPACITY, 64),
        torch.ones(1, 1, 1, 64),
        torch.zeros(1, 1, 1, 64),
        torch.zeros(1, 1, 1, al.MING_DEC_CAPACITY + 1),
    )
    pf_ex = (
        torch.zeros(1, 896, 1, al.MING_PREFILL_WINDOW),
        torch.zeros(1, 16, al.MING_PREFILL_PREFIX, 64),
    )
    dec_in, dec_out = _tensor_specs("decode")
    pf_in, pf_out = _tensor_specs("prefill")

    for i in range(al.MING_LM_SHARDS):
        dec_w = _load_npz_dict(weights_dir / f"dec{i}.npz")
        pf_w = _load_npz_dict(weights_dir / f"prefill{i}.npz")
        verify_lm_shard_weight_parity(i, dec_w, pf_w)
        dec_mod = al.MingDecodeShard4D(dec_w, use_fast_sig=True)
        pf_mod = al.MingPrefillShard4D(pf_w, use_fast_sig=True)

        if standalone_lm:
            _save_single(f"ming.dec{i}", dec_mod, dec_ex, "decode")
            _save_single(f"ming.prefill{i}", pf_mod, pf_ex, "prefill")
        else:
            name = f"ming.lm{i}"
            sub_pkgs: list[tuple[str, Path]] = []
            for fn_name, mod, ex, ins, outs in (
                ("decode", dec_mod, dec_ex, dec_in, dec_out),
                ("prefill", pf_mod, pf_ex, pf_in, pf_out),
            ):
                ml = _convert_and_validate(
                    f"{name}.{fn_name}", mod, ex, ins, outs, quant=quant, torch=torch, ct=ct, cto=cto
                )
                sp = work_dir / f"{name}_{fn_name}.mlpackage"
                if sp.exists():
                    shutil.rmtree(sp)
                ml.save(str(sp))
                sub_pkgs.append((fn_name, sp))
            mf_pkg = work_dir / f"{name}.mlpackage"
            if mf_pkg.exists():
                shutil.rmtree(mf_pkg)
            desc = MultiFunctionDescriptor()
            for fn_name, sp in sub_pkgs:
                desc.add_function(str(sp), src_function_name="main", target_function_name=fn_name)
            desc.default_function_name = "decode"
            save_multifunction(desc, str(mf_pkg))
            _compile_mlpackage(mf_pkg, stage_dir / f"{name}.mlmodelc", compile_bin=compile_bin)
            shutil.rmtree(mf_pkg)
            for _, sp in sub_pkgs:
                shutil.rmtree(sp)

    # 2. Flow DiT (8L, CFG batch=2)
    dit_w = _load_npz_dict(weights_dir / "dit.npz")
    dit_ex = (
        torch.zeros(1, 64, 1, 1),
        torch.zeros(1, 1, 1, 1),
        torch.zeros(1, 896, 1, 1),
        torch.zeros(1, 64, 1, 1),
        torch.ones(1, 1, 1, 1),
    )
    _save_single("ming.dit", al.MingDit4D(dit_w, use_fast_sig=True), dit_ex, "dit")

    # 3. Feedback Transformer (8L, cls_first=True)
    fb_w = _load_npz_dict(weights_dir / "feedback.npz")
    fb_ex = (torch.zeros(1, 64, 1, 1),)
    _save_single("ming.feedback", al.MingFeedback4D(fb_w, cls_first=True), fb_ex, "feedback")

    # 4. AudioVAE Wave shards (6x4L; wave5 includes STFT head)
    wave_ex = (torch.zeros(1, 896, 1, al.MING_WAVE_HOPS),)
    for i in range(al.MING_WAVE_SHARDS):
        has_head = i == (al.MING_WAVE_SHARDS - 1)
        wave_w = _load_npz_dict(weights_dir / f"wave{i}.npz")
        _save_single(
            f"ming.wave{i}",
            al.MingWaveShard4D(wave_w, has_final_head=has_head, use_fast_sig=True),
            wave_ex,
            "wave_last" if has_head else "wave_mid",
        )


def export_ming_coreml_bundle(
    *,
    out_dir: Path,
    model_fp: str,
    weights_dir: Path | None = None,
    from_litert_dir: Path | None = None,
    qtts_path: Path | None = None,
    standalone_lm: bool = False,
    quant: str = "int8",
    overwrite_nonempty: bool = False,
    work_dir: Path | None = None,
    compile_bin: Path | None = None,
    _model_builder: Callable[[Path, Path, Path, bool, str, Path | None], None] | None = None,
) -> Path:
    """Export, statically validate, and atomically publish a Ming CoreML ANE bundle."""
    fp_hex = validate_model_fp_hex(model_fp)
    if (weights_dir is None) == (from_litert_dir is None):
        raise ValueError("Provide exactly one of weights_dir or from_litert_dir")
    if quant not in VALID_QUANTS:
        raise ValueError(f"Unsupported quant recipe {quant!r}; expected one of {VALID_QUANTS}")

    _assert_disjoint_output(
        out_dir,
        [
            ("weights_dir", weights_dir),
            ("from_litert_dir", from_litert_dir),
            ("qtts", qtts_path),
            ("compile_bin", compile_bin),
        ],
    )

    out_resolved = out_dir.resolve()
    _assert_safe_output_dir(out_resolved, overwrite_nonempty=overwrite_nonempty)
    out_resolved.parent.mkdir(parents=True, exist_ok=True)

    stage_dir = Path(
        tempfile.mkdtemp(prefix=f".{out_resolved.name}.staging-{os.getpid()}-", dir=out_resolved.parent)
    )
    owned_work_dir = Path(
        tempfile.mkdtemp(
            prefix=f".{out_resolved.name}.work-{os.getpid()}-",
            dir=(work_dir.resolve() if work_dir is not None else out_resolved.parent),
        )
    )
    try:
        effective_weights = weights_dir
        if from_litert_dir is not None:
            effective_weights = owned_work_dir / "extracted_weights"
            extract_all_weights(from_litert_dir, effective_weights)
        assert effective_weights is not None

        if _model_builder is not None:
            _model_builder(
                effective_weights,
                stage_dir,
                owned_work_dir,
                standalone_lm,
                quant,
                compile_bin,
            )
        else:
            _export_coreml_models(
                weights_dir=effective_weights,
                stage_dir=stage_dir,
                work_dir=owned_work_dir,
                standalone_lm=standalone_lm,
                quant=quant,
                compile_bin=compile_bin,
            )

        manifest = build_ming_manifest(fp_hex, standalone_lm=standalone_lm, quant=quant)
        _write_manifest(stage_dir, manifest)

        static_errs = validate_ming_bundle_static(stage_dir, expected_fp=fp_hex)
        if static_errs:
            raise ValueError(f"Staged Ming CoreML bundle failed static gate: {static_errs}")

        if out_dir.is_symlink():
            raise ValueError(f"out_dir must not be a symlink: {out_dir}")
        _assert_safe_output_dir(out_resolved, overwrite_nonempty=overwrite_nonempty)
        _backup_replace_dir(stage_dir, out_resolved)
        return out_resolved
    finally:
        if owned_work_dir.exists():
            shutil.rmtree(owned_work_dir, ignore_errors=True)
        if stage_dir.exists():
            shutil.rmtree(stage_dir, ignore_errors=True)


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--weights-dir", type=Path, help="Directory with extracted Ming .npz weights")
    src.add_argument("--from-litert-dir", type=Path, help="Official Ming LiteRT dir (20 .tflite files)")
    p.add_argument("--qtts", type=Path, default=None, help="Parent ming.qtts to read/verify model_fp")
    p.add_argument("--model-fp", default=None, help="32-char lowercase hex model_fp")
    p.add_argument("--out-dir", type=Path, required=True, help="Output CoreML bundle directory")
    p.add_argument(
        "--overwrite-nonempty",
        action="store_true",
        help="Allow replacing a non-empty out_dir (still refuses non-coreml:ane manifests)",
    )
    p.add_argument(
        "--standalone-lm",
        action="store_true",
        help="Emit standalone 20-dir layout (ming.dec0..5 + ming.prefill0..5) instead of MultiFn 14-dir",
    )
    p.add_argument(
        "--quant",
        choices=list(VALID_QUANTS),
        default="int8",
        help="Weight quantization recipe (default: int8 per-channel linear symmetric)",
    )
    p.add_argument("--work-dir", type=Path, default=None, help="Scratch directory parent for intermediates")
    p.add_argument("--compile-bin", type=Path, default=None, help="Optional custom coremlcompiler binary")
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if args.model_fp is None and args.qtts is None:
        parser.error("Provide --qtts <ming.qtts> and/or --model-fp <32-hex>")

    fp_hex: str | None = args.model_fp
    if fp_hex is not None:
        try:
            fp_hex = validate_model_fp_hex(fp_hex)
        except ValueError as exc:
            parser.error(str(exc))

    if args.qtts is not None:
        try:
            qtts_fp = read_qtts_model_fp(args.qtts)
        except ValueError as exc:
            parser.error(str(exc))
        if fp_hex is not None and fp_hex != qtts_fp:
            parser.error(f"--model-fp ({fp_hex}) disagrees with --qtts fingerprint ({qtts_fp})")
        fp_hex = qtts_fp

    assert fp_hex is not None
    out = export_ming_coreml_bundle(
        out_dir=args.out_dir,
        model_fp=fp_hex,
        weights_dir=args.weights_dir,
        from_litert_dir=args.from_litert_dir,
        qtts_path=args.qtts,
        standalone_lm=args.standalone_lm,
        quant=args.quant,
        overwrite_nonempty=args.overwrite_nonempty,
        work_dir=args.work_dir,
        compile_bin=args.compile_bin,
    )
    print(f"Exported Ming CoreML bundle at {out} (model_fp={fp_hex})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
