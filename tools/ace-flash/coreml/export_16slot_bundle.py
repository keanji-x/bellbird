#!/usr/bin/env python3
"""One-click exporter for the Apple Silicon 16-slot CoreML ANE + `cpu_stages.qtts` bundle.

Exports ONLY the 16 steady-state core ANE `.mlmodelc` artifacts:
  - `music0..5.mlmodelc` (`LUT6_g32`, multi-fn `decode_1`/`verify_8`/`prefill_16`)
  - `dspark_draft.mlmodelc` (`LUT6_g32`, 5L bidirectional block `n=8`)
  - `dspark_append.mlmodelc` (`FP16`, multi-fn `n1`/`n4`/`n16`)
  - `head_raw.mlmodelc` (`W8`, multi-fn `n1`/`n8`)
  - `dit0_a/b.mlmodelc`, `dit1_a/b.mlmodelc`, `dit2_a/b.mlmodelc` (`INT8_ch`, 6x4L)
  - `vocoder_256.mlmodelc` (`FP16`, ANE sequential)
Plus mandatory lazy fallback `head.mlmodelc` (`W8`), `dspark_markov.bin`, pure-Rust
`cpu_stages.qtts`, all 20 `<id>.audit.json` files, and `accel_bundle_manifest.json`.

Strictly NEVER emits `vocoder_128.mlmodelc` or any of the 8 CPU-hosted `.mlmodelc` models.

All assembly happens inside an exclusive empty staging directory under `out_dir.parent`,
validated by `compat_gate.validate_16slot_bundle_static` before backup-and-replace
publishing into `out_dir` (eliminating same-path self-deletion, symlinks, and stale
artifact residue).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[2]
for _p in (str(REPO_ROOT / "tools" / "ace-flash"), str(REPO_ROOT / "tools" / "ace-flash" / "npu")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from coreml.compat_gate import (  # noqa: E402
    CORE_NON_VOCODER_SUBGRAPHS,
    detect_vocoder_256_layout,
    parse_vocoder_tail_strip_steps_from_mil,
    validate_16slot_bundle_static,
    validate_mlmodelc_tree,
)
from coreml.manifest_gen import (  # noqa: E402
    DEFAULT_ALIGN_BLANK_PROB,
    DEFAULT_ALIGN_LOOKAHEAD_MS,
    DEFAULT_ALIGN_SHARD,
    DEFAULT_APPEND_SEQS,
    DEFAULT_CAPACITY,
    DEFAULT_FRAMES,
    DEFAULT_LYRICS_MAX,
    DEFAULT_MARKOV_ASSET,
    DEFAULT_PREFILL,
    DEFAULT_PROMPT_MAX,
    DEFAULT_TEXT_BUDGET,
    DEFAULT_VOCODER_STRIP_HALO,
    DEFAULT_VOCODER_STRIP_STEPS,
    VOCODER_256_FRONT_DIR,
    VOCODER_256_MONO_DIR,
    VOCODER_256_TAIL_DIR,
    validate_bundle_dims,
    write_coreml_manifest_and_audits,
)
from coreml.pack_cpu_stages import (  # noqa: E402
    CPU_STAGES_FILENAME,
    VALID_TEXT_QUANTS,
    open_dit_bf16_overlay,
    pack_cpu_stages_from_gguf,
    validate_model_fp_hex,
    validate_parent_qtts,
)
from coreml.quant_rules import (  # noqa: E402
    SLOT16_DIT_QUANT_CHOICES,
    SLOT16_FORBIDDEN_SUBGRAPHS,
    SLOT16_LAZY_FALLBACK_SUBGRAPHS,
    SLOT16_VOCODER_TWO_SHARD,
    quant_recipe_for,
)


def _paths_overlap(a: Path, b: Path) -> bool:
    ra = a.resolve()
    rb = b.resolve()
    return ra == rb or ra in rb.parents or rb in ra.parents


def _assert_disjoint_output(out_dir: Path, inputs: list[tuple[str, Path | None]]) -> None:
    if out_dir.is_symlink():
        raise ValueError(f"out_dir must not be a symlink: {out_dir}")
    out_resolved = out_dir.resolve()
    for label, inp in inputs:
        if inp is None:
            continue
        if _paths_overlap(out_resolved, inp):
            raise ValueError(
                f"out_dir ({out_resolved}) overlaps input {label} ({inp.resolve()}); refusing to destroy source"
            )


def _copy_mlc_dir_safe(src: Path, dst: Path) -> None:
    """Validate `src` has no symlinks/empty dirs/zero-byte files, then copy without following symlinks."""
    errs = validate_mlmodelc_tree(src)
    if errs:
        raise ValueError(f"Invalid source CoreML model {src}: {errs}")
    if dst.exists() or dst.is_symlink():
        if dst.is_symlink() or dst.is_file():
            dst.unlink()
        else:
            shutil.rmtree(dst)
    shutil.copytree(src, dst, symlinks=False)


def _validate_reuse_manifest(
    reuse_dir: Path,
    *,
    capacity: int,
    frames: int,
    prompt_max: int,
    lyrics_max: int,
    text_budget: int,
    dit_seq: int,
    prefill: int = DEFAULT_PREFILL,
) -> dict | None:
    """Verify source `reuse_dir/accel_bundle_manifest.json` core dims match and return optional `align_attn`.

    Note: `model_fp` is intentionally allowed to differ so slim `--omit-vk-blob` parent `.qtts`
    containers can re-bind unchanged `.mlmodelc` graphs to a new `cpu_stages.qtts` + manifest.
    """
    man_path = reuse_dir / "accel_bundle_manifest.json"
    if man_path.is_symlink() or not man_path.is_file():
        raise FileNotFoundError(
            f"--reuse-coreml-dir missing required regular accel_bundle_manifest.json: {man_path}"
        )
    try:
        doc = json.loads(man_path.read_text(encoding="utf-8"))
    except Exception as exc:  # noqa: BLE001
        raise ValueError(f"Malformed manifest in --reuse-coreml-dir: {exc}") from exc
    if not isinstance(doc, dict):
        raise ValueError("Manifest root in --reuse-coreml-dir must be a JSON object")
    ace = doc.get("ace_bundle")
    if not isinstance(ace, dict):
        raise ValueError("Manifest in --reuse-coreml-dir missing `ace_bundle` object")
    if ace.get("varlen") is not True:
        raise ValueError("Manifest in --reuse-coreml-dir must have ace_bundle.varlen=true")

    expected = {
        "capacity": capacity,
        "frames": frames,
        "prompt_max": prompt_max,
        "lyrics_max": lyrics_max,
        "text_budget": text_budget,
        "dit_seq": dit_seq,
        "prefill": prefill,
    }
    for key, want in expected.items():
        got = ace.get(key)
        if type(got) is not int or got != want:
            raise ValueError(
                f"--reuse-coreml-dir manifest ace_bundle[{key!r}]={got!r} disagrees with requested {key}={want!r}"
            )

    src_align = ace.get("align_attn")
    if src_align is not None and not isinstance(src_align, dict):
        raise ValueError(f"--reuse-coreml-dir manifest align_attn must be a JSON object, got {src_align!r}")
    return src_align


def _validate_vocoder_cli_paths(
    *,
    vocoder_256_path: Path | None,
    vocoder_256_a_path: Path | None,
    vocoder_256_b_path: Path | None,
) -> str | None:
    """Validate vocoder CLI arg combinations; return `'two_shard'`, `'monolithic'`, or `None`."""
    if (vocoder_256_a_path is None) != (vocoder_256_b_path is None):
        raise ValueError("Must pass BOTH --vocoder-256-a and --vocoder-256-b together")
    if vocoder_256_path is not None and vocoder_256_a_path is not None:
        raise ValueError("Cannot combine --vocoder-256 with --vocoder-256-a / --vocoder-256-b")
    if vocoder_256_a_path is not None:
        return "two_shard"
    if vocoder_256_path is not None:
        return "monolithic"
    return None


def _stage_reused_coreml_models(
    reuse_dir: Path,
    stage_dir: Path,
    *,
    vocoder_256_path: Path | None = None,
    vocoder_256_a_path: Path | None = None,
    vocoder_256_b_path: Path | None = None,
    include_head: bool = True,
    include_markov: bool = True,
    skip_dit: bool = False,
) -> str:
    """Copy core ANE `.mlmodelc` dirs + optional `head.mlmodelc` (+ optional `dspark_markov.bin`).

    Supports upgrading a monolithic `vocoder_256.mlmodelc` reuse bundle to two-shard
    `vocoder_256_a.mlmodelc` + `vocoder_256_b.mlmodelc` (and vice versa). Returns the staged
    vocoder layout (`'two_shard'` or `'monolithic'`).
    """
    if reuse_dir.is_symlink() or not reuse_dir.is_dir():
        raise FileNotFoundError(f"Invalid --reuse-coreml-dir: {reuse_dir}")

    override_mode = _validate_vocoder_cli_paths(
        vocoder_256_path=vocoder_256_path,
        vocoder_256_a_path=vocoder_256_a_path,
        vocoder_256_b_path=vocoder_256_b_path,
    )

    core_names = tuple(
        name
        for name in CORE_NON_VOCODER_SUBGRAPHS
        if not (skip_dit and name.startswith("dit"))
    )
    fallback_names = tuple(SLOT16_LAZY_FALLBACK_SUBGRAPHS) if include_head else ()
    for name in (*core_names, *fallback_names):
        src = reuse_dir / f"{name}.mlmodelc"
        if src.is_symlink() or not src.is_dir():
            raise FileNotFoundError(f"Reuse dir missing required CoreML model: {src}")
        _copy_mlc_dir_safe(src, stage_dir / f"{name}.mlmodelc")

    if override_mode == "two_shard":
        assert vocoder_256_a_path is not None and vocoder_256_b_path is not None
        _copy_mlc_dir_safe(vocoder_256_a_path, stage_dir / VOCODER_256_FRONT_DIR)
        _copy_mlc_dir_safe(vocoder_256_b_path, stage_dir / VOCODER_256_TAIL_DIR)
        vocoder_mode = "two_shard"
    elif override_mode == "monolithic":
        assert vocoder_256_path is not None
        _copy_mlc_dir_safe(vocoder_256_path, stage_dir / VOCODER_256_MONO_DIR)
        vocoder_mode = "monolithic"
    else:
        detected, det_errs = detect_vocoder_256_layout(reuse_dir)
        if detected is None:
            raise ValueError(f"Reuse dir has invalid vocoder_256 layout: {det_errs}")
        if detected == "two_shard":
            for name in SLOT16_VOCODER_TWO_SHARD:
                _copy_mlc_dir_safe(reuse_dir / f"{name}.mlmodelc", stage_dir / f"{name}.mlmodelc")
        else:
            _copy_mlc_dir_safe(reuse_dir / VOCODER_256_MONO_DIR, stage_dir / VOCODER_256_MONO_DIR)
        vocoder_mode = detected

    if include_markov:
        markov_src = reuse_dir / "dspark_markov.bin"
        if markov_src.is_symlink():
            raise ValueError(f"Symlink rejected for dspark_markov.bin: {markov_src}")
        if markov_src.is_file():
            shutil.copy2(markov_src, stage_dir / "dspark_markov.bin")

    # Guardrail: never allow forbidden artifacts into the staged output.
    for bad in SLOT16_FORBIDDEN_SUBGRAPHS:
        bad_path = stage_dir / f"{bad}.mlmodelc"
        if bad_path.exists() or bad_path.is_symlink():
            raise ValueError(f"Forbidden artifact found in 16-slot staging dir: {bad_path.name}")
    return vocoder_mode


def _export_dit_shards(
    dit_weights: dict | object,
    *,
    stage_dir: Path,
    work_dir: Path,
    frames: int,
    dit_seq: int,
    compile_bin: Path | None,
    dit_quant: str = "INT8_ch",
) -> None:
    """Export the 6x4L DiT shards (`dit0_a..dit2_b.mlmodelc`, `INT8_ch` or `LUT6_g32`) into `stage_dir`."""
    import coremltools as ct
    import numpy as np
    import torch

    from coreml import ane_layers as al

    for idx in range(3):
        for suf, start, end in (("a", idx * 8, idx * 8 + 4), ("b", idx * 8 + 4, idx * 8 + 8)):
            name = f"dit{idx}_{suf}"
            mod = al.build_dit_shard_module(dit_weights, start, end, dit_seq=dit_seq, frames=frames)
            ex = (torch.randn(1, 2048, 1, dit_seq), torch.ones(1, 1, 1, dit_seq))
            ins = [
                ct.TensorType("x", ex[0].shape, np.float16),
                ct.TensorType("valid_mask", ex[1].shape, np.float16),
            ]
            al.save_single_mlc(
                mod,
                ex,
                ins,
                [ct.TensorType("y", dtype=np.float16)],
                name=name,
                out_dir=stage_dir,
                work_dir=work_dir,
                recipe=quant_recipe_for(name, dit_quant=dit_quant),
                num_layers=4,
                has_cross_attn=(end > 18),
                compile_bin=compile_bin,
            )


def _export_dit_shards_only(
    *,
    gguf_path: Path,
    dit_bf16_path: Path | None,
    stage_dir: Path,
    work_dir: Path,
    frames: int,
    dit_seq: int,
    compile_bin: Path | None,
    dit_quant: str = "INT8_ch",
) -> None:
    """Export only the 6x4L DiT shards (`dit0_a..dit2_b.mlmodelc`) into `stage_dir`."""
    import contextlib

    from extract import WeightsOnly

    work_dir.mkdir(parents=True, exist_ok=True)
    reader = WeightsOnly(gguf_path)
    weights = dict(zip(reader.fields["audiocpp.tensor_names"].contents(), reader.tensors, strict=True))
    with contextlib.ExitStack() as stack:
        dit_weights = (
            stack.enter_context(open_dit_bf16_overlay(weights, dit_bf16_path))
            if dit_bf16_path is not None
            else weights
        )
        _export_dit_shards(
            dit_weights,
            stage_dir=stage_dir,
            work_dir=work_dir,
            frames=frames,
            dit_seq=dit_seq,
            compile_bin=compile_bin,
            dit_quant=dit_quant,
        )


def _export_fresh_coreml_models(
    *,
    gguf_path: Path,
    dit_bf16_path: Path | None = None,
    dit_quant: str = "INT8_ch",
    drafter_path: Path | None,
    markov_path: Path | None,
    vocoder_256_path: Path | None,
    vocoder_256_a_path: Path | None = None,
    vocoder_256_b_path: Path | None = None,
    stage_dir: Path,
    work_dir: Path,
    capacity: int,
    frames: int,
    dit_seq: int,
    compile_bin: Path | None,
    align_prefix_cap: int | None = None,
    include_head: bool = True,
    include_markov: bool = True,
) -> str:
    """Export all core ANE `.mlmodelc` models + optional `head.mlmodelc`. Returns vocoder mode."""
    import contextlib

    import coremltools as ct
    import numpy as np
    import torch
    from safetensors.torch import load_file as load_st_torch

    from coreml import ane_layers as al
    from extract import WeightsOnly

    voc_mode = _validate_vocoder_cli_paths(
        vocoder_256_path=vocoder_256_path,
        vocoder_256_a_path=vocoder_256_a_path,
        vocoder_256_b_path=vocoder_256_b_path,
    )
    if drafter_path is None or drafter_path.is_symlink() or not drafter_path.is_file():
        raise FileNotFoundError("Fresh export requires regular --drafter <drafter_model.safetensors>")
    if voc_mode == "two_shard":
        assert vocoder_256_a_path is not None and vocoder_256_b_path is not None
        if vocoder_256_a_path.is_symlink() or not vocoder_256_a_path.is_dir():
            raise FileNotFoundError(f"Invalid --vocoder-256-a: {vocoder_256_a_path}")
        if vocoder_256_b_path.is_symlink() or not vocoder_256_b_path.is_dir():
            raise FileNotFoundError(f"Invalid --vocoder-256-b: {vocoder_256_b_path}")
    elif voc_mode == "monolithic":
        assert vocoder_256_path is not None
        if vocoder_256_path.is_symlink() or not vocoder_256_path.is_dir():
            raise FileNotFoundError("Fresh export requires regular --vocoder-256 <vocoder_256.mlmodelc>")
    else:
        raise FileNotFoundError(
            "Fresh export requires either --vocoder-256-a + --vocoder-256-b or --vocoder-256"
        )
    if include_markov and (markov_path is None or markov_path.is_symlink() or not markov_path.is_file()):
        raise FileNotFoundError("Fresh export requires regular --dspark-markov <dspark_markov.bin>")

    work_dir.mkdir(parents=True, exist_ok=True)
    reader = WeightsOnly(gguf_path)
    weights = dict(zip(reader.fields["audiocpp.tensor_names"].contents(), reader.tensors, strict=True))

    # 1. DiT 6x4L (safe envelope <= 4L per shard)
    with contextlib.ExitStack() as stack:
        dit_weights = (
            stack.enter_context(open_dit_bf16_overlay(weights, dit_bf16_path))
            if dit_bf16_path is not None
            else weights
        )
        _export_dit_shards(
            dit_weights,
            stage_dir=stage_dir,
            work_dir=work_dir,
            frames=frames,
            dit_seq=dit_seq,
            compile_bin=compile_bin,
            dit_quant=dit_quant,
        )

    # 2. Music LM 6x4L multi-function (LUT6_g32)
    for s_idx in range(6):
        name = f"music{s_idx}"
        fns = []
        for fn_name, n, ev in (("decode_1", 1, False), ("verify_8", 8, True), ("prefill_16", 16, False)):
            emit_align = align_prefix_cap is not None and s_idx == al.DEFAULT_ALIGN_ATTN_SHARD
            mod = al.build_lm_shard_module(
                weights,
                s_idx,
                n,
                capacity=capacity,
                emit_verify=ev,
                emit_align_attn_head=(al.DEFAULT_ALIGN_ATTN_HEAD if emit_align else None),
                align_prefix_cap=(align_prefix_cap if emit_align else None),
            )
            ex = (
                torch.randn(1, 2048, 1, n),
                torch.ones(1, n, 32),
                torch.zeros(1, n, 32),
                torch.zeros(1, n, capacity + n),
                torch.zeros(1, 6144, 1, 3),
                torch.zeros(1, 6144, 1, 3),
                torch.zeros(1, 6144, 1, 3),
                torch.zeros(16, 128, 128),
                torch.zeros(16, 128, 128),
                torch.zeros(16, 128, 128),
                torch.zeros(2, capacity, 256),
                torch.zeros(2, capacity, 256),
            )
            ins = [
                ct.TensorType("hidden_in", ex[0].shape, np.float16),
                ct.TensorType("rope_cos", ex[1].shape, np.float16),
                ct.TensorType("rope_sin", ex[2].shape, np.float16),
                ct.TensorType("attn_mask", ex[3].shape, np.float16),
                ct.TensorType("c0", ex[4].shape, np.float16),
                ct.TensorType("c1", ex[5].shape, np.float16),
                ct.TensorType("c2", ex[6].shape, np.float16),
                ct.TensorType("g0", ex[7].shape, np.float16),
                ct.TensorType("g1", ex[8].shape, np.float16),
                ct.TensorType("g2", ex[9].shape, np.float16),
                ct.TensorType("k_in", ex[10].shape, np.float16),
                ct.TensorType("v_in", ex[11].shape, np.float16),
            ]
            outs = [
                ct.TensorType("hidden_out", dtype=np.float16),
                ct.TensorType("co0", dtype=np.float16),
                ct.TensorType("co1", dtype=np.float16),
                ct.TensorType("co2", dtype=np.float16),
                ct.TensorType("go0", dtype=np.float16),
                ct.TensorType("go1", dtype=np.float16),
                ct.TensorType("go2", dtype=np.float16),
                ct.TensorType("k_new", dtype=np.float16),
                ct.TensorType("v_new", dtype=np.float16),
            ]
            if ev:
                outs.append(ct.TensorType("gdn_trace", dtype=np.float16))
                if al.DSPARK_SHARD_TAP_LAYER[s_idx] is not None:
                    outs.append(ct.TensorType("tap_out", dtype=np.float16))
            if emit_align:
                outs.append(ct.TensorType("align_attn", dtype=np.float16))
            fns.append((fn_name, mod, ex, ins, outs))
        al.save_multifn_mlc(
            fns,
            name=name,
            out_dir=stage_dir,
            work_dir=work_dir,
            recipe=quant_recipe_for(name),
            num_layers=4,
            compile_bin=compile_bin,
        )

    # 3. head_raw (W8 multi-fn n1/n8) + mandatory lazy fallback head (W8)
    head_raw_mod = al.build_head_module(weights, with_norm=False)
    al.save_multifn_mlc(
        [
            (
                f"n{n}",
                head_raw_mod,
                (torch.randn(1, 2048, 1, n),),
                [ct.TensorType("x", (1, 2048, 1, n), np.float16)],
                [ct.TensorType("y", dtype=np.float16)],
            )
            for n in (1, 8)
        ],
        name="head_raw",
        out_dir=stage_dir,
        work_dir=work_dir,
        recipe=quant_recipe_for("head_raw"),
        num_layers=0,
        compile_bin=compile_bin,
    )
    if include_head:
        head_mod = al.build_head_module(weights, with_norm=True)
        al.save_single_mlc(
            head_mod,
            (torch.randn(1, 2048, 1, 1),),
            [ct.TensorType("x", (1, 2048, 1, 1), np.float16)],
            [ct.TensorType("y", dtype=np.float16)],
            name="head",
            out_dir=stage_dir,
            work_dir=work_dir,
            recipe=quant_recipe_for("head"),
            num_layers=0,
            compile_bin=compile_bin,
        )

    # 4. DSpark draft (LUT6_g32) + append (FP16 multi-fn n1/n4/n16) + markov
    st_t = load_st_torch(str(drafter_path))
    npz = {k: v.float().numpy() for k, v in st_t.items()}
    draft_mod = al.build_dspark_draft_module(npz)
    ex_d = (
        torch.randn(1, 2048, 1, 8),
        torch.ones(1, 8, 128),
        torch.zeros(1, 8, 128),
        torch.zeros(1, 8, capacity + 8),
        torch.zeros(5, 2, capacity, 256),
        torch.zeros(5, 2, capacity, 256),
    )
    ins_d = [
        ct.TensorType("hidden_in", ex_d[0].shape, np.float16),
        ct.TensorType("rope_cos", ex_d[1].shape, np.float16),
        ct.TensorType("rope_sin", ex_d[2].shape, np.float16),
        ct.TensorType("attn_mask", ex_d[3].shape, np.float16),
        ct.TensorType("k_in", ex_d[4].shape, np.float16),
        ct.TensorType("v_in", ex_d[5].shape, np.float16),
    ]
    al.save_single_mlc(
        draft_mod,
        ex_d,
        ins_d,
        [ct.TensorType("hidden_out", dtype=np.float16)],
        name="dspark_draft",
        out_dir=stage_dir,
        work_dir=work_dir,
        recipe=quant_recipe_for("dspark_draft"),
        num_layers=5,
        compile_bin=compile_bin,
    )
    al.save_multifn_mlc(
        [
            (
                f"n{n}",
                al.build_dspark_append_module(npz, n),
                (torch.randn(1, 10240, 1, n), torch.ones(1, n, 128), torch.zeros(1, n, 128)),
                [
                    ct.TensorType("taps_in", (1, 10240, 1, n), np.float16),
                    ct.TensorType("rope_cos", (1, n, 128), np.float16),
                    ct.TensorType("rope_sin", (1, n, 128), np.float16),
                ],
                [
                    ct.TensorType("k_new", dtype=np.float16),
                    ct.TensorType("v_new", dtype=np.float16),
                ],
            )
            for n in DEFAULT_APPEND_SEQS
        ],
        name="dspark_append",
        out_dir=stage_dir,
        work_dir=work_dir,
        recipe=quant_recipe_for("dspark_append"),
        num_layers=5,
        compile_bin=compile_bin,
    )
    if include_markov:
        assert markov_path is not None
        shutil.copy2(markov_path, stage_dir / "dspark_markov.bin")

    # 5. ANE sequential vocoder_256 (two-shard or legacy monolithic; never vocoder_128!)
    if voc_mode == "two_shard":
        assert vocoder_256_a_path is not None and vocoder_256_b_path is not None
        _copy_mlc_dir_safe(vocoder_256_a_path, stage_dir / VOCODER_256_FRONT_DIR)
        _copy_mlc_dir_safe(vocoder_256_b_path, stage_dir / VOCODER_256_TAIL_DIR)
    else:
        assert vocoder_256_path is not None
        _copy_mlc_dir_safe(vocoder_256_path, stage_dir / VOCODER_256_MONO_DIR)
    return voc_mode


def _is_managed_coreml_bundle_dir(out_resolved: Path) -> bool:
    manifest = out_resolved / "accel_bundle_manifest.json"
    if manifest.is_symlink() or not manifest.is_file():
        return False
    try:
        doc = json.loads(manifest.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return False
    return (
        isinstance(doc, dict)
        and doc.get("backend_id") == "coreml"
        and doc.get("target_tag") == "coreml:ane"
    )


def _assert_safe_output_dir(out_resolved: Path, *, overwrite_nonempty: bool) -> None:
    """Refuse overwriting a non-empty directory unless it is a managed CoreML bundle or opted in."""
    if not out_resolved.exists():
        return
    if not out_resolved.is_dir():
        raise ValueError(f"out_dir exists and is not a directory: {out_resolved}")
    if any(out_resolved.iterdir()):
        if not _is_managed_coreml_bundle_dir(out_resolved) and not overwrite_nonempty:
            raise ValueError(
                f"out_dir ({out_resolved}) is non-empty and is not a managed coreml:ane bundle "
                "(missing or non-coreml accel_bundle_manifest.json); pass --overwrite-nonempty to replace it"
            )


def _backup_replace_dir(staging: Path, target: Path) -> None:
    """Publish `staging` into `target` via backup-and-replace (two `os.replace` steps).

    Not a single-syscall atomic directory swap; restores the previous `target` backup if
    the second `os.replace` fails, and removes the backup only after replacement succeeds.
    """
    backup: Path | None = None
    if target.exists():
        backup = Path(tempfile.mkdtemp(prefix=f".{target.name}.old-", dir=target.parent))
        # Remove empty dir created by mkdtemp so os.replace can move `target` there.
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


def _read_reuse_vocoder_spec(reuse_dir: Path) -> dict | None:
    man_path = reuse_dir / "accel_bundle_manifest.json"
    try:
        doc = json.loads(man_path.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return None
    voc = doc.get("coreml_vocoder_256") if isinstance(doc, dict) else None
    return voc if isinstance(voc, dict) else None


_REUSE_QUANT_DIT_RE = re.compile(
    r"^(?:p3_16slot_lm_dspark_lut6_)?(?P<dit>dit_(?:bf16_)?(?:int8|lut6))"
    r"(?:_ane_(?:voc256ab|voc256)_cpu_stages_(?:bf16_)?(?:q4_0_g32|q8_0_g32|f16|q4))?$"
)


def _format_quant_label(*, dit_tag: str, voc_tag: str, cpu_tag: str) -> str:
    return f"p3_16slot_lm_dspark_lut6_{dit_tag}_ane_{voc_tag}_cpu_stages_{cpu_tag}"


def _read_reuse_dit_tag(reuse_dir: Path) -> str:
    """Fail-closed exact lookup of the source DiT quantization tag when reusing DiT shards."""
    man_path = reuse_dir / "accel_bundle_manifest.json"
    try:
        doc = json.loads(man_path.read_text(encoding="utf-8"))
    except Exception as exc:  # noqa: BLE001
        raise ValueError(
            f"Cannot verify reused DiT quantization from {man_path}: {exc} (pass --dit-quant to re-export)"
        ) from exc
    quant = doc.get("quant") if isinstance(doc, dict) else None
    if not isinstance(quant, str):
        raise ValueError(
            f"--reuse-coreml-dir manifest {man_path} missing string `quant` field; pass --dit-quant to re-export"
        )
    m = _REUSE_QUANT_DIT_RE.fullmatch(quant)
    if m is None:
        raise ValueError(
            f"--reuse-coreml-dir manifest `quant` ({quant!r}) has unrecognized DiT quantization tag; pass --dit-quant to re-export"
        )
    return m.group("dit")


def assemble_16slot_bundle(
    *,
    gguf_path: Path,
    out_dir: Path,
    model_fp: str,
    text_quant: str = "q4_0_g32",
    qtts_path: Path | None = None,
    dit_bf16_path: Path | None = None,
    dit_quant: str | None = None,
    reuse_coreml_dir: Path | None = None,
    drafter_path: Path | None = None,
    markov_path: Path | None = None,
    vocoder_256_path: Path | None = None,
    vocoder_256_a_path: Path | None = None,
    vocoder_256_b_path: Path | None = None,
    vocoder_strip_steps: int | None = None,
    vocoder_strip_halo: int | None = None,
    work_dir: Path | None = None,
    compile_bin: Path | None = None,
    overwrite_nonempty: bool = False,
    omit_head: bool = False,
    omit_markov_file: bool = False,
    capacity: int = DEFAULT_CAPACITY,
    frames: int = DEFAULT_FRAMES,
    prompt_max: int = DEFAULT_PROMPT_MAX,
    lyrics_max: int = DEFAULT_LYRICS_MAX,
    text_budget: int = DEFAULT_TEXT_BUDGET,
    prefill: int = DEFAULT_PREFILL,
    align_prefix_cap: int | None = None,
) -> Path:
    """Export or reuse core ANE models + optional `head`, pack `cpu_stages.qtts`, validate, and publish."""
    validate_model_fp_hex(model_fp)
    if dit_quant is not None and dit_quant not in SLOT16_DIT_QUANT_CHOICES:
        raise ValueError(
            f"Unsupported --dit-quant {dit_quant!r}; expected one of {SLOT16_DIT_QUANT_CHOICES}"
        )
    if omit_markov_file and markov_path is not None:
        raise ValueError("Cannot combine --omit-markov-file with --dspark-markov")
    _validate_vocoder_cli_paths(
        vocoder_256_path=vocoder_256_path,
        vocoder_256_a_path=vocoder_256_a_path,
        vocoder_256_b_path=vocoder_256_b_path,
    )
    dit_seq, _ = validate_bundle_dims(
        capacity=capacity,
        frames=frames,
        prefill=prefill,
        prompt_max=prompt_max,
        lyrics_max=lyrics_max,
        text_budget=text_budget,
    )
    if prefill != DEFAULT_PREFILL:
        raise ValueError(
            f"16-slot CoreML exporter requires fixed prefill={DEFAULT_PREFILL}, got prefill={prefill}"
        )
    if reuse_coreml_dir is not None and align_prefix_cap is not None:
        raise ValueError(
            "--align-prefix-cap cannot be combined with --reuse-coreml-dir "
            "(reused .mlmodelc models have fixed outputs; align_attn is inherited from source manifest)"
        )
    _assert_disjoint_output(
        out_dir,
        [
            ("qtts", qtts_path),
            ("dit_bf16", dit_bf16_path),
            ("reuse_coreml_dir", reuse_coreml_dir),
            ("vocoder_256", vocoder_256_path),
            ("vocoder_256_a", vocoder_256_a_path),
            ("vocoder_256_b", vocoder_256_b_path),
            ("gguf", gguf_path),
            ("drafter", drafter_path),
            ("dspark_markov", markov_path),
            ("compile_bin", compile_bin),
        ],
    )

    eff_align_cap = align_prefix_cap
    eff_align_shard = DEFAULT_ALIGN_SHARD
    eff_align_lookahead = DEFAULT_ALIGN_LOOKAHEAD_MS
    eff_align_blank = DEFAULT_ALIGN_BLANK_PROB
    if reuse_coreml_dir is not None:
        src_align = _validate_reuse_manifest(
            reuse_coreml_dir,
            capacity=capacity,
            frames=frames,
            prompt_max=prompt_max,
            lyrics_max=lyrics_max,
            text_budget=text_budget,
            dit_seq=dit_seq,
            prefill=prefill,
        )
        if src_align is not None:
            allowed_keys = {"shard", "prefix_cap", "lookahead_ms", "blank_prob"}
            extra = set(src_align) - allowed_keys
            if extra or "shard" not in src_align or "prefix_cap" not in src_align or src_align["prefix_cap"] is None:
                raise ValueError(f"--reuse-coreml-dir manifest align_attn has invalid keys/cap: {src_align!r}")
            eff_align_cap = src_align["prefix_cap"]
            eff_align_shard = src_align["shard"]
            eff_align_lookahead = (
                src_align["lookahead_ms"] if "lookahead_ms" in src_align else DEFAULT_ALIGN_LOOKAHEAD_MS
            )
            eff_align_blank = (
                src_align["blank_prob"] if "blank_prob" in src_align else DEFAULT_ALIGN_BLANK_PROB
            )

    out_resolved = out_dir.resolve()
    _assert_safe_output_dir(out_resolved, overwrite_nonempty=overwrite_nonempty)
    out_resolved.parent.mkdir(parents=True, exist_ok=True)
    stage_dir = Path(
        tempfile.mkdtemp(prefix=f".{out_resolved.name}.staging-{os.getpid()}-", dir=out_resolved.parent)
    )
    owned_work_dir: Path | None = None
    eff_dit_quant = dit_quant or "INT8_ch"
    include_head = not omit_head
    include_markov = not omit_markov_file
    reexport_dit = dit_bf16_path is not None or dit_quant is not None
    try:
        if reuse_coreml_dir is not None:
            vocoder_mode = _stage_reused_coreml_models(
                reuse_coreml_dir,
                stage_dir,
                vocoder_256_path=vocoder_256_path,
                vocoder_256_a_path=vocoder_256_a_path,
                vocoder_256_b_path=vocoder_256_b_path,
                include_head=include_head,
                include_markov=include_markov,
                skip_dit=reexport_dit,
            )
            if reexport_dit:
                owned_work_dir = Path(
                    tempfile.mkdtemp(
                        prefix=f".{out_resolved.name}.pkgs-{os.getpid()}-",
                        dir=(work_dir.resolve() if work_dir is not None else out_resolved.parent),
                    )
                )
                _export_dit_shards_only(
                    gguf_path=gguf_path,
                    dit_bf16_path=dit_bf16_path,
                    stage_dir=stage_dir,
                    work_dir=owned_work_dir,
                    frames=frames,
                    dit_seq=dit_seq,
                    compile_bin=compile_bin,
                    dit_quant=eff_dit_quant,
                )
            if include_markov and markov_path is not None and not (stage_dir / "dspark_markov.bin").exists():
                if markov_path.is_symlink() or not markov_path.is_file():
                    raise FileNotFoundError(f"Invalid --dspark-markov: {markov_path}")
                shutil.copy2(markov_path, stage_dir / "dspark_markov.bin")
        else:
            owned_work_dir = Path(
                tempfile.mkdtemp(
                    prefix=f".{out_resolved.name}.pkgs-{os.getpid()}-",
                    dir=(work_dir.resolve() if work_dir is not None else out_resolved.parent),
                )
            )
            vocoder_mode = _export_fresh_coreml_models(
                gguf_path=gguf_path,
                dit_bf16_path=dit_bf16_path,
                dit_quant=eff_dit_quant,
                drafter_path=drafter_path,
                markov_path=markov_path,
                vocoder_256_path=vocoder_256_path,
                vocoder_256_a_path=vocoder_256_a_path,
                vocoder_256_b_path=vocoder_256_b_path,
                stage_dir=stage_dir,
                work_dir=owned_work_dir,
                capacity=capacity,
                frames=frames,
                dit_seq=dit_seq,
                compile_bin=compile_bin,
                align_prefix_cap=align_prefix_cap,
                include_head=include_head,
                include_markov=include_markov,
            )

        if include_markov and (
            not (stage_dir / "dspark_markov.bin").is_file() or (stage_dir / "dspark_markov.bin").is_symlink()
        ):
            raise FileNotFoundError(
                "Missing dspark_markov.bin in staged bundle (pass --dspark-markov, include in --reuse-coreml-dir, or pass --omit-markov-file)"
            )

        pack_kwargs: dict = {"model_fp_hex": model_fp, "text_quant": text_quant}
        if dit_bf16_path is not None:
            pack_kwargs["dit_bf16_path"] = dit_bf16_path
        pack_cpu_stages_from_gguf(
            gguf_path,
            stage_dir / CPU_STAGES_FILENAME,
            **pack_kwargs,
        )
        if reuse_coreml_dir is not None and not reexport_dit:
            dit_tag = _read_reuse_dit_tag(reuse_coreml_dir)
        else:
            dit_q_tag = "lut6" if eff_dit_quant == "LUT6_g32" else "int8"
            dit_tag = f"dit_bf16_{dit_q_tag}" if dit_bf16_path is not None else f"dit_{dit_q_tag}"
        cpu_tag = f"bf16_{text_quant}" if dit_bf16_path is not None else text_quant
        voc_tag = "voc256ab" if vocoder_mode == "two_shard" else "voc256"
        eff_strip_steps = vocoder_strip_steps
        eff_strip_halo = vocoder_strip_halo
        if (
            reuse_coreml_dir is not None
            and vocoder_256_a_path is None
            and vocoder_256_b_path is None
            and vocoder_256_path is None
            and vocoder_mode == "two_shard"
        ):
            src_voc = _read_reuse_vocoder_spec(reuse_coreml_dir)
            if src_voc is not None and src_voc.get("mode") == "two_shard":
                if eff_strip_steps is None and type(src_voc.get("strip_steps")) is int:
                    eff_strip_steps = src_voc["strip_steps"]
                if eff_strip_halo is None and type(src_voc.get("strip_halo")) is int:
                    eff_strip_halo = src_voc["strip_halo"]
        if vocoder_mode == "two_shard" and eff_strip_steps is None:
            mil_steps = parse_vocoder_tail_strip_steps_from_mil(stage_dir / VOCODER_256_TAIL_DIR)
            if mil_steps is not None:
                eff_strip_steps = mil_steps
            else:
                raise ValueError(
                    "two-shard vocoder_256 requires --vocoder-strip-steps, source manifest coreml_vocoder_256.strip_steps, or vocoder_256_b.mlmodelc/model.mil"
                )
        if eff_strip_steps is None:
            eff_strip_steps = DEFAULT_VOCODER_STRIP_STEPS
        if eff_strip_halo is None:
            eff_strip_halo = DEFAULT_VOCODER_STRIP_HALO
        write_coreml_manifest_and_audits(
            stage_dir,
            model_fp=model_fp,
            capacity=capacity,
            frames=frames,
            prompt_max=prompt_max,
            lyrics_max=lyrics_max,
            text_budget=text_budget,
            dit_seq=dit_seq,
            prefill=prefill,
            markov_asset=(DEFAULT_MARKOV_ASSET if include_markov else None),
            include_head=include_head,
            quant_label=_format_quant_label(dit_tag=dit_tag, voc_tag=voc_tag, cpu_tag=cpu_tag),
            align_prefix_cap=eff_align_cap,
            align_shard=eff_align_shard,
            align_lookahead_ms=eff_align_lookahead,
            align_blank_prob=eff_align_blank,
            vocoder_mode=vocoder_mode,
            vocoder_strip_steps=eff_strip_steps,
            vocoder_strip_halo=eff_strip_halo,
        )

        # Gate staged output BEFORE touching `out_dir`.
        static_errs = validate_16slot_bundle_static(stage_dir)
        if static_errs:
            raise ValueError(f"Staged 16-slot bundle failed static gate: {static_errs}")

        _backup_replace_dir(stage_dir, out_resolved)
        return out_resolved
    finally:
        if owned_work_dir is not None and owned_work_dir.exists():
            shutil.rmtree(owned_work_dir, ignore_errors=True)
        if stage_dir.exists():
            shutil.rmtree(stage_dir, ignore_errors=True)


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("gguf", type=Path, help="Source ACE Flash GGUF model")
    p.add_argument("out_dir", type=Path, help="Destination 16-slot CoreML bundle directory")
    p.add_argument("--model-fp", default=None, help="32-char lowercase hex model_fp from parent ace_flash.qtts")
    p.add_argument("--qtts", type=Path, default=None, help="Parent ace_flash.qtts to verify dims, Markov blob & read model_fp")
    p.add_argument("--text-quant", choices=list(VALID_TEXT_QUANTS), default="q4_0_g32")
    p.add_argument(
        "--dit-bf16",
        type=Path,
        default=None,
        help="Optional official BF16 dit/weights.safetensors overlay for DiT shards & cpu_stages",
    )
    p.add_argument(
        "--dit-quant",
        choices=list(SLOT16_DIT_QUANT_CHOICES),
        default=None,
        help="DiT shard quantization recipe (INT8_ch or LUT6_g32; triggers DiT re-export under --reuse-coreml-dir)",
    )
    p.add_argument(
        "--omit-head",
        action="store_true",
        help="Omit redundant head.mlmodelc / head.audit.json in slim DSpark bundles (fallback uses head_raw + CPU RMSNorm)",
    )
    p.add_argument(
        "--omit-markov-file",
        action="store_true",
        help="Omit duplicate sidecar dspark_markov.bin when ace.dspark.markov_blob is embedded in parent ace_flash.qtts",
    )
    p.add_argument(
        "--reuse-coreml-dir",
        type=Path,
        default=None,
        help="Reuse already compiled 16 core ANE .mlmodelc models + head.mlmodelc from an existing clean bundle",
    )
    p.add_argument("--drafter", type=Path, default=None, help="DSpark drafter_model.safetensors (fresh export)")
    p.add_argument("--dspark-markov", type=Path, default=None, help="ACMK0001 dspark_markov.bin")
    p.add_argument("--vocoder-256", type=Path, default=None, help="Legacy monolithic vocoder_256.mlmodelc")
    p.add_argument("--vocoder-256-a", type=Path, default=None, help="Two-shard front vocoder_256_a.mlmodelc (8GB-safe)")
    p.add_argument("--vocoder-256-b", type=Path, default=None, help="Two-shard tail vocoder_256_b.mlmodelc (8GB-safe)")
    p.add_argument(
        "--vocoder-strip-steps",
        type=int,
        default=None,
        help="Override two-shard strip width (preserves source manifest on --reuse-coreml-dir, else 160)",
    )
    p.add_argument(
        "--vocoder-strip-halo",
        type=int,
        default=None,
        help="Override two-shard strip halo (preserves source manifest on --reuse-coreml-dir, else 16)",
    )
    p.add_argument("--work-dir", type=Path, default=None, help="Parent directory for exclusive intermediate .mlpackage scratch dir")
    p.add_argument("--compile-bin", type=Path, default=None, help="Optional custom MLModel.compileModel binary")
    p.add_argument(
        "--overwrite-nonempty",
        action="store_true",
        help="Allow replacing an existing non-empty out_dir that lacks accel_bundle_manifest.json",
    )
    p.add_argument("--capacity", type=int, default=DEFAULT_CAPACITY)
    p.add_argument("--frames", type=int, default=DEFAULT_FRAMES)
    p.add_argument("--prompt-max", type=int, default=DEFAULT_PROMPT_MAX)
    p.add_argument("--lyrics-max", type=int, default=DEFAULT_LYRICS_MAX)
    p.add_argument("--text-budget", type=int, default=DEFAULT_TEXT_BUDGET)
    p.add_argument("--prefill", type=int, default=DEFAULT_PREFILL)
    p.add_argument(
        "--align-prefix-cap",
        type=int,
        default=None,
        help="Optional prefix key cap (e.g. 512) to emit music4 align_attn output",
    )
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    if args.model_fp is None and args.qtts is None:
        parser.error("Provide --model-fp <32-hex> or --qtts <ace_flash.qtts>")
    fp_hex = args.model_fp
    if args.qtts is not None:
        qtts_fp = validate_parent_qtts(
            args.qtts,
            capacity=args.capacity,
            frames=args.frames,
            prompt_max=args.prompt_max,
            lyrics_max=args.lyrics_max,
            text_budget=args.text_budget,
            require_dspark_markov=True,
        )
        if fp_hex is not None and fp_hex != qtts_fp:
            parser.error(f"--model-fp ({fp_hex}) disagrees with --qtts fingerprint ({qtts_fp})")
        fp_hex = qtts_fp
    assert fp_hex is not None

    out = assemble_16slot_bundle(
        gguf_path=args.gguf,
        out_dir=args.out_dir,
        model_fp=fp_hex,
        text_quant=args.text_quant,
        qtts_path=args.qtts,
        dit_bf16_path=args.dit_bf16,
        dit_quant=args.dit_quant,
        reuse_coreml_dir=args.reuse_coreml_dir,
        drafter_path=args.drafter,
        markov_path=args.dspark_markov,
        vocoder_256_path=args.vocoder_256,
        vocoder_256_a_path=args.vocoder_256_a,
        vocoder_256_b_path=args.vocoder_256_b,
        vocoder_strip_steps=args.vocoder_strip_steps,
        vocoder_strip_halo=args.vocoder_strip_halo,
        work_dir=args.work_dir,
        compile_bin=args.compile_bin,
        overwrite_nonempty=args.overwrite_nonempty,
        omit_head=args.omit_head,
        omit_markov_file=args.omit_markov_file,
        capacity=args.capacity,
        frames=args.frames,
        prompt_max=args.prompt_max,
        lyrics_max=args.lyrics_max,
        text_budget=args.text_budget,
        prefill=args.prefill,
        align_prefix_cap=args.align_prefix_cap,
    )
    print(f"Assembled 16-slot CoreML bundle at {out} (model_fp={fp_hex})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
