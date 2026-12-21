"""Export and parallel-compile a parameterized ACE Music Flash Hexagon HTP bundle."""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import re
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

from cache_graph import DEFAULT_CAPACITY, DSPARK_SHARD_TAP_LAYER, TRACE_VERIFY_SIZES, export_shard_set, layout
from condition import (
    DEFAULT_LYRICS_MAX,
    DEFAULT_PROMPT_MAX,
    DEFAULT_TEXT_BUDGET,
    DEFAULT_VARLEN_CAPACITY,
    DEFAULT_VARLEN_FRAMES,
    MAX_MANIFEST_CAPACITY,
    MIN_MANIFEST_CAPACITY,
    TEXT_ROW_BYTES,
    export as export_cond,
    export_varlen_audio_front,
)
from lm_graphs import export as export_lm_aux
from tower import Graph, tensors

MODEL_FP_RE = re.compile(r"^[0-9a-f]{32}$")
MAX_BUNDLE_MANIFEST_BYTES = 64 * 1024
_STAGED_SUFFIXES = (".onnx", ".onnx.data", ".bin", ".json")

PY, HERE = sys.executable, Path(__file__).resolve().parent
_EXPORT_DIR = str(HERE.parents[1] / "qnn-locdit-export")
if _EXPORT_DIR not in sys.path:
    sys.path.insert(0, _EXPORT_DIR)
import compile_htp_offline as htp


@dataclass(frozen=True)
class BundleCompileJob:
    tag: str
    graph: Path
    pairs: tuple[tuple[str, Path], ...] = ()


def _infer_text_len(ref_dir: Path, name: str, explicit: int | None) -> int:
    path = ref_dir / f"{name}.f32"
    if not path.is_file():
        raise ValueError(f"Missing {path}; cannot validate {name}_len")
    size = path.stat().st_size
    if size <= 0 or size % TEXT_ROW_BYTES != 0:
        raise ValueError(f"{path.name} must be a non-empty multiple of {TEXT_ROW_BYTES} bytes, got {size}")
    actual = size // TEXT_ROW_BYTES
    if explicit is not None and (explicit <= 0 or explicit != actual):
        raise ValueError(f"{name}_len ({explicit}) does not match {path.name} ({actual} tokens)")
    return actual


def resolve_bundle_dims(
    ref_dir: Path, *, frames: int, capacity: int, prefill: int,
    prompt_len: int | None = None, lyrics_len: int | None = None, verify_n: int | None = None,
) -> tuple[int, int, int]:
    """Validate bundle dimensions and compute dynamic `(prompt_len, lyrics_len, dit_seq)`."""
    if frames <= 0:
        raise ValueError(f"frames must be > 0, got {frames}")
    layout(capacity)
    if not (1 <= prefill <= capacity):
        raise ValueError(f"prefill ({prefill}) must satisfy 1 <= prefill <= capacity ({capacity})")
    if verify_n is not None and (verify_n not in TRACE_VERIFY_SIZES or verify_n > capacity):
        raise ValueError(f"verify_n ({verify_n}) must be in {TRACE_VERIFY_SIZES} and <= capacity ({capacity})")
    p_len = _infer_text_len(ref_dir, "prompt", prompt_len)
    l_len = _infer_text_len(ref_dir, "lyrics", lyrics_len)
    return p_len, l_len, 2 + p_len + l_len + frames


def resolve_varlen_dims(
    *, frames: int, capacity: int, prefill: int,
    prompt_max: int, lyrics_max: int, text_budget: int, verify_n: int | None = None,
) -> tuple[int, int, int, int]:
    """Validate varlen bundle dimensions and return `(prompt_max, lyrics_max, text_budget, dit_seq)`."""
    if frames <= 0 or prompt_max <= 0 or lyrics_max <= 0 or text_budget <= 0:
        raise ValueError(
            f"All varlen sizes must be > 0 (frames={frames}, prompt_max={prompt_max}, "
            f"lyrics_max={lyrics_max}, text_budget={text_budget})"
        )
    layout(capacity)
    if not (MIN_MANIFEST_CAPACITY <= capacity <= MAX_MANIFEST_CAPACITY):
        raise ValueError(
            f"capacity ({capacity}) must satisfy {MIN_MANIFEST_CAPACITY} <= capacity <= {MAX_MANIFEST_CAPACITY}"
        )
    if capacity <= frames:
        raise ValueError(f"capacity ({capacity}) must be > frames ({frames})")
    if not (1 <= prefill <= capacity):
        raise ValueError(f"prefill ({prefill}) must satisfy 1 <= prefill <= capacity ({capacity})")
    if verify_n is not None and (verify_n not in TRACE_VERIFY_SIZES or verify_n > capacity):
        raise ValueError(f"verify_n ({verify_n}) must be in {TRACE_VERIFY_SIZES} and <= capacity ({capacity})")
    return prompt_max, lyrics_max, text_budget, text_budget + 2 + frames


def bind_qtts_metadata(
    qtts_path: Path, *, explicit_fp: str | None, capacity: int, frames: int,
    prompt_max: int | None = None, lyrics_max: int | None = None,
    text_budget: int | None = None, varlen: bool = False,
) -> str:
    """Inspect `.qtts`, verify `model_arch`, FP, and dimensions match bundle args; return `model_fp`."""
    if qtts_path.is_symlink() or not qtts_path.is_file():
        raise FileNotFoundError(f"Missing or symlinked .qtts container: {qtts_path}")
    packer_dir = str(HERE.parents[1] / "qtts-packer")
    if packer_dir not in sys.path:
        sys.path.insert(0, packer_dir)
    from qtts_packer.format import inspect_qtts_container

    rb = inspect_qtts_container(qtts_path)
    if rb.metadata.get("model_arch") != "ace_music":
        raise ValueError(f".qtts model_arch must be 'ace_music', got {rb.metadata.get('model_arch')!r}")
    actual_fp = rb.model_fingerprint.hex()
    if explicit_fp is not None and explicit_fp != actual_fp:
        raise ValueError(f"--model-fp ({explicit_fp}) disagrees with .qtts fingerprint ({actual_fp})")
    cfg = rb.metadata.get("model_config") or {}
    checks = {"capacity": capacity, "frames": frames}
    if varlen:
        checks.update(prompt_max=prompt_max, lyrics_max=lyrics_max, text_budget=text_budget)
    for k, expected in checks.items():
        if k not in cfg or type(cfg[k]) is not int or cfg[k] != expected:
            raise ValueError(f".qtts model_config[{k!r}]={cfg.get(k)!r} disagrees with bundle {k}={expected!r}")
    return actual_fp


def _is_safe_staged_asset_name(name: str) -> bool:
    if (
        not name or len(name) > 160 or name.startswith(".")
        or "/" in name or "\\" in name or ".." in name
        or any(ord(c) < 0x20 or ord(c) == 0x7F for c in name)
    ):
        return False
    return name.lower().endswith(_STAGED_SUFFIXES)


def _validate_target_and_opt(target: str, opt_mode: str) -> None:
    if target not in htp.HEXAGON_TARGETS:
        raise ValueError(f"Unknown Hexagon target {target!r}; expected one of {sorted(htp.HEXAGON_TARGETS)}")
    if str(opt_mode) not in ("1", "2", "3"):
        raise ValueError(f"Invalid opt_mode {opt_mode!r}; expected '1', '2', or '3'")


def plan_bundle_compile_jobs(
    onnx_dir: Path, *, prefill: int = 16, verify_n: int | None = None,
    include_decoder: bool = False, only: Sequence[str] | None = None, varlen: bool = False,
) -> list[BundleCompileJob]:
    """Plan standalone and weight-shared compile jobs with sibling-first ordering."""
    if prefill not in (8, 16):
        raise ValueError(f"prefill must be 8 or 16, got {prefill}")
    if verify_n is not None and verify_n not in TRACE_VERIFY_SIZES:
        raise ValueError(f"verify_n must be in {TRACE_VERIFY_SIZES}, got {verify_n}")

    def lm_pairs(stem: str) -> tuple[tuple[str, Path], ...]:
        pairs = [(f"pf{prefill}", onnx_dir / f"{stem}.pf{prefill}.onnx")]
        if verify_n is not None:
            pairs.append((f"v{verify_n}", onnx_dir / f"{stem}.v{verify_n}.onnx"))
        return tuple(pairs)

    jobs = [BundleCompileJob(t, onnx_dir / f"{t}.onnx") for t in ("lyrics0", "lyrics1", "prompt0", "prompt1")]
    jobs += [BundleCompileJob(f"music{i}", onnx_dir / f"music{i}.onnx", lm_pairs(f"music{i}")) for i in range(6)]
    jobs += [BundleCompileJob("write", onnx_dir / "write.onnx", lm_pairs("write")), BundleCompileJob("head", onnx_dir / "head.onnx")]
    if verify_n is not None:
        jobs.append(BundleCompileJob("head_raw", onnx_dir / "head_raw.onnx", ((f"v{verify_n}", onnx_dir / f"head_raw.v{verify_n}.onnx"),)))
    front_tags = ("front_cond", "front_step") if varlen else ("front",)
    jobs += [BundleCompileJob(t, onnx_dir / f"{t}.onnx") for t in (*front_tags, "dit0", "dit1", "dit2", "tail")]
    if include_decoder:
        jobs += [BundleCompileJob(t, onnx_dir / f"{t}.onnx") for t in ("dec_pre", "dec_side")]
    if only is not None:
        if not only:
            raise ValueError("--only must specify at least one graph tag")
        known = {j.tag for j in jobs}
        unknown = sorted(set(only) - known)
        if unknown:
            raise ValueError(f"Unknown --only graph tag(s): {unknown}; valid tags: {sorted(known)}")
        jobs = [j for j in jobs if j.tag in set(only)]
    return jobs


def build_compile_cmd(job: BundleCompileJob, out_dir: Path, target: str, opt_mode: str) -> list[str]:
    """Build the `compile_htp.py` invocation for a single bundle job."""
    _validate_target_and_opt(target, opt_mode)
    cmd = [PY, str(HERE / "compile_htp.py"), str(job.graph), str(out_dir / job.tag), "--target", target, "--opt-mode", str(opt_mode)]
    for sib_tag, sib_path in job.pairs:
        cmd += ["--pair", f"{sib_tag}={sib_path}"]
    return cmd


def build_bundle_manifest(
    *, target: str, capacity: int, frames: int, prefill: int, prompt_len: int, lyrics_len: int,
    dit_seq: int, lm_quant: str, dit_quant: str, opt_mode: str, verify_n: int | None,
    jobs: Sequence[BundleCompileJob], include_decoder: bool = False,
    varlen: bool = False, text_budget: int | None = None, flat: bool = False,
) -> dict:
    """Build the portable `bundle_manifest.json` payload consumed by `voice-ace`."""
    _validate_target_and_opt(target, opt_mode)
    if varlen:
        if text_budget is None or text_budget <= 0:
            raise ValueError(f"varlen manifest requires text_budget > 0, got {text_budget}")
        expected_seq = text_budget + 2 + frames
    else:
        expected_seq = 2 + prompt_len + lyrics_len + frames
    if dit_seq != expected_seq:
        raise ValueError(f"dit_seq ({dit_seq}) != expected ({expected_seq})")

    def _entry(j: BundleCompileJob) -> dict:
        if flat:
            return {
                "context": f"{j.tag}.ctx.onnx",
                "audit": f"{j.tag}.audit.json",
                "pairs": {t: f"{j.tag}.{t}.ctx.onnx" for t, _ in j.pairs},
            }
        return {
            "context": f"compiled/{j.tag}/{j.tag}.ctx.onnx",
            "audit": f"compiled/{j.tag}/audit.json",
            "pairs": {t: f"compiled/{j.tag}/{j.tag}.{t}.ctx.onnx" for t, _ in j.pairs},
        }

    manifest: dict = {
        "target": target, "capacity": capacity, "frames": frames, "prefill": prefill,
        "prompt_len": prompt_len, "lyrics_len": lyrics_len, "dit_seq": dit_seq,
        "lm_quant": lm_quant, "dit_quant": dit_quant, "opt_mode": str(opt_mode),
        "verify_n": verify_n,
        "gdn_trace": bool(verify_n in TRACE_VERIFY_SIZES) if verify_n is not None else False,
        "decoder_backend": "qnn" if include_decoder else "vulkan",
        "varlen": bool(varlen),
        "dit_masked": bool(varlen),
        "front_split": bool(varlen),
        "layout": "flat" if flat else "nested",
        "graphs": {j.tag: _entry(j) for j in jobs},
    }
    if varlen:
        manifest.update(prompt_max=prompt_len, lyrics_max=lyrics_len, text_budget=text_budget)
    return manifest


def build_ace_accel_bundle_manifest(
    flat_dir: Path, *, target: str, opt_mode: str, capacity: int, model_fp: str,
    jobs: Sequence[BundleCompileJob], ace_bundle: dict | None = None,
    max_ir_version: int = htp.ANDROID_COMPAT_IR_VERSION,
) -> dict:
    """Build runtime-verified `accel_bundle_manifest.json` from flat `.ctx.onnx` + `.audit.json` files."""
    _validate_target_and_opt(target, opt_mode)
    if not MODEL_FP_RE.match(model_fp):
        raise ValueError(f"model_fp must be 32 lowercase hex chars, got {model_fp!r}")
    if not (MIN_MANIFEST_CAPACITY <= capacity <= MAX_MANIFEST_CAPACITY):
        raise ValueError(f"capacity ({capacity}) out of manifest bounds [{MIN_MANIFEST_CAPACITY}, {MAX_MANIFEST_CAPACITY}]")
    if not jobs:
        raise ValueError("Cannot build accel_bundle_manifest.json for empty job set")

    ir_versions: set[int] = set()
    sdk_versions: set[str] = set()
    subgraphs: dict[str, dict] = {}
    for j in jobs:
        ctx_names = [f"{j.tag}.ctx.onnx", *(f"{j.tag}.{t}.ctx.onnx" for t, _ in j.pairs)]
        files: dict[str, str] = {}
        sg_irs: set[int] = set()
        sg_sdks: set[str] = set()
        for cname in ctx_names:
            if not _is_safe_staged_asset_name(cname):
                raise ValueError(f"Unsafe staged context filename: {cname!r}")
            cpath = flat_dir / cname
            if cpath.is_symlink() or not cpath.is_file():
                raise FileNotFoundError(f"Missing flat context file: {cpath}")
            meta = htp.inspect_onnx_ctx_file(cpath)
            if meta.ir_version > max_ir_version:
                raise ValueError(f"{cname} ir_version={meta.ir_version} > ceiling {max_ir_version}")
            if meta.ep_context_count <= 0:
                raise ValueError(f"{cname} has zero EPContext nodes")
            if len(meta.ep_sdk_versions) != 1:
                raise ValueError(f"{cname} mixes/misses EPContext SDK versions: {meta.ep_sdk_versions}")
            sg_irs.add(meta.ir_version)
            sg_sdks.add(meta.ep_sdk_versions[0])
            files[cname] = htp.sha256_file(cpath)
            for ext_name in meta.external_refs:
                if not _is_safe_staged_asset_name(ext_name):
                    raise ValueError(f"Unsafe external weight ref {ext_name!r} in {cname}")
                ext_path = flat_dir / ext_name
                if ext_path.is_symlink() or not ext_path.is_file():
                    raise FileNotFoundError(f"Missing external weight {ext_name!r} for {cname}")
                files[ext_name] = htp.sha256_file(ext_path)
        audit_name = f"{j.tag}.audit.json"
        audit_path = flat_dir / audit_name
        if not _is_safe_staged_asset_name(audit_name) or audit_path.is_symlink() or not audit_path.is_file():
            raise FileNotFoundError(f"Missing flat audit file: {audit_path}")
        files[audit_name] = htp.sha256_file(audit_path)
        if len(sg_irs) != 1 or len(sg_sdks) != 1:
            raise ValueError(f"Subgraph {j.tag} siblings disagree on ir_version/SDK version")
        sg_ir, sg_sdk = next(iter(sg_irs)), next(iter(sg_sdks))
        ir_versions.add(sg_ir)
        sdk_versions.add(sg_sdk)
        subgraphs[j.tag] = {
            "onnx_ir_version": int(sg_ir),
            "qnn_sdk_version": sg_sdk,
            "files": dict(sorted(files.items())),
        }

    bundle: dict = {
        "schema_version": 1,
        "runtime_abi": 3,
        "backend_id": "qnn",
        "target_tag": f"qnn:{target}",
        "model_fp": model_fp,
        "compile_options": {
            "htp_arch": target,
            "opt_mode": str(opt_mode),
            "fp16_precision": True,
            "onnx_ir_version": int(max(ir_versions)),
            "lm_max_seq": int(capacity),
        },
        "runtime_compat": {"qnn_sdk_version": sorted(sdk_versions)[-1]},
        "subgraphs": subgraphs,
    }
    if ace_bundle is not None:
        bundle["ace_bundle"] = ace_bundle
    encoded = (json.dumps(bundle, indent=2) + "\n").encode("utf-8")
    if len(encoded) > MAX_BUNDLE_MANIFEST_BYTES:
        raise ValueError(f"accel_bundle_manifest.json exceeds {MAX_BUNDLE_MANIFEST_BYTES} bytes ({len(encoded)})")
    return bundle


def stage_flat_bundle(
    compiled_dir: Path, flat_dir: Path, jobs: Sequence[BundleCompileJob], *,
    bundle_manifest: dict, target: str, opt_mode: str, capacity: int, model_fp: str,
) -> Path:
    """Copy compiled outputs into a flat `accel_qnn/` dir with exact manifest coverage + atomic swap."""
    staging = flat_dir.with_name(flat_dir.name + ".staging")
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True, exist_ok=True)
    seen: set[str] = set()
    try:
        for j in jobs:
            src_dir = compiled_dir / j.tag
            if not src_dir.is_dir():
                raise FileNotFoundError(f"Missing compiled directory for {j.tag}: {src_dir}")
            for p in sorted(src_dir.iterdir()):
                if p.is_symlink() or not p.is_file():
                    continue
                if p.name == "audit.json":
                    dst_name = f"{j.tag}.audit.json"
                elif p.name.endswith(".ctx.onnx") or p.name.endswith(".bin"):
                    dst_name = p.name
                else:
                    continue
                if not _is_safe_staged_asset_name(dst_name):
                    raise ValueError(f"Unsafe flat filename: {dst_name!r}")
                if dst_name in seen:
                    raise ValueError(f"Duplicate flat artifact filename: {dst_name!r}")
                seen.add(dst_name)
                shutil.copy2(p, staging / dst_name)
        ace_meta_keys = (
            "varlen", "capacity", "frames", "prompt_max", "lyrics_max",
            "text_budget", "dit_seq", "prefill", "dit_masked", "front_split", "decoder_backend",
        )
        ace_meta = {k: bundle_manifest[k] for k in ace_meta_keys if k in bundle_manifest}
        accel_manifest = build_ace_accel_bundle_manifest(
            staging, target=target, opt_mode=opt_mode, capacity=capacity,
            model_fp=model_fp, jobs=jobs, ace_bundle=ace_meta,
        )
        declared = {fn for sg in accel_manifest["subgraphs"].values() for fn in sg["files"]}
        if seen != declared:
            extra = sorted(seen - declared)
            missing = sorted(declared - seen)
            raise ValueError(f"Flat accel_qnn manifest coverage mismatch (extra={extra}, missing={missing})")
        (staging / "accel_bundle_manifest.json").write_text(json.dumps(accel_manifest, indent=2) + "\n")
        _atomic_replace_dir(staging, flat_dir)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    # Keep full bundle_manifest.json outside accel_qnn/ so no undeclared JSON sits in the flat dir.
    outer_manifest = flat_dir.parent / "bundle_manifest.json"
    tmp_outer = outer_manifest.with_name(outer_manifest.name + ".tmp")
    tmp_outer.write_text(json.dumps(bundle_manifest, indent=2) + "\n")
    os.replace(tmp_outer, outer_manifest)
    return flat_dir / "accel_bundle_manifest.json"


def _atomic_replace_dir(staging: Path, target: Path) -> None:
    backup = target.with_name(target.name + ".old")
    if backup.exists():
        shutil.rmtree(backup)
    if target.exists():
        target.rename(backup)
    try:
        staging.rename(target)
    except BaseException:
        if backup.exists() and not target.exists():
            backup.rename(target)
        raise
    if backup.exists():
        shutil.rmtree(backup)


def export_all_onnx(
    gguf_path: Path, ref_dir: Path | None, calib_path: Path, onnx_dir: Path, *,
    capacity: int, frames: int, prefill: int, prompt_len: int, lyrics_len: int, dit_seq: int,
    lm_quant: str, dit_quant: str, dec_quant: str, verify_n: int | None = None,
    decoder_npz: Path | None = None, out_ref: Path | None = None, varlen: bool = False,
) -> None:
    """Freshly export all ONNX graphs into a staging dir and atomically replace `onnx_dir`."""
    staging = onnx_dir.with_name(onnx_dir.name + ".staging")
    ref_out = out_ref or ref_dir
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True, exist_ok=True)
    if ref_out is not None:
        ref_out.mkdir(parents=True, exist_ok=True)
    try:
        calib, weights = json.loads(calib_path.read_text()), tensors(gguf_path)
        if ref_out is not None:
            Graph(weights, "lm", 1).get("loop/decay").astype("<f4").tofile(ref_out / "loop_decay")

        for tower, n in (("lyrics", lyrics_len), ("prompt", prompt_len)):
            for idx, (s, e) in enumerate(((0, 12), (12, 24))):
                g = Graph(weights, tower, n, quant=None)
                x = "x"
                for i in range(s, e):
                    x = g.layer(x, i)
                out_w = 1024
                if e == 24:
                    if varlen:
                        x = g.append_dit_text_proj(x)
                        out_w = 2048
                    else:
                        g.prefix = f"dit/{tower}_encoder."
                        x = g.norm(x, "norm", gain=1 / 32.0 if tower == "lyrics" else 1.0)
                g.save("x", x, [n, 1024], [n, out_w], staging / f"{tower}{idx}.onnx")

        emit_trace = verify_n in TRACE_VERIFY_SIZES if verify_n is not None else False
        for idx in range(6):
            export_shard_set(
                weights, f"music{idx}", staging, capacity=capacity, layers=4, prefill=prefill, quant=lm_quant,
                calib=calib, verify_n=verify_n,
                tap_layer=DSPARK_SHARD_TAP_LAYER[idx] if verify_n is not None else None,
                emit_gdn_trace=emit_trace,
            )

        write_variants = [(1, ""), (prefill, f".pf{prefill}")] + ([(verify_n, f".v{verify_n}")] if verify_n is not None else [])
        for n, suf in write_variants:
            export_lm_aux(weights, "write", staging / f"write{suf}.onnx", rows=n, quant=lm_quant, calib=calib)
        export_lm_aux(weights, "head", staging / "head.onnx", rows=1, quant="w8a16", calib=calib)
        if verify_n is not None:
            for n, suf in ((1, ""), (verify_n, f".v{verify_n}")):
                export_lm_aux(weights, "head_raw", staging / f"head_raw{suf}.onnx", rows=n, quant="w8a16", calib=calib)

        if varlen:
            export_varlen_audio_front(weights, staging, frames=frames, dit_seq=dit_seq)
        else:
            if ref_dir is None:
                raise ValueError("ref_dir is required when varlen=False")
            # Always re-run condition.export so changed inputs or invalid IDs fail fast.
            export_cond(gguf_path, ref_dir, staging, frames=frames, out_ref=ref_out)
        for idx, (s, e) in enumerate(((0, 8), (8, 16), (16, 24))):
            g = Graph(weights, "dit", dit_seq, frames=frames, quant=dit_quant, calib=calib, chunk_size=64, masked=varlen)
            x = "x"
            for i in range(s, e):
                x = g.layer(x, i)
            g.save("x", x, [dit_seq, 2048], [dit_seq, 2048], staging / f"dit{idx}.onnx")

        if decoder_npz is not None:
            if not decoder_npz.is_file():
                raise FileNotFoundError(f"Decoder weights not found: {decoder_npz}")
            try:
                from export_decoder import DecoderGraph
            except ImportError as exc:
                raise RuntimeError("export_decoder module is not available yet (PR 4). Omit --decoder-npz to use the default Vulkan decoder path.") from exc
            import numpy as np
            import onnx

            with np.load(decoder_npz, allow_pickle=False) as dw:
                for part, fname in (("pre", "dec_pre.onnx"), ("side", "dec_side.onnx")):
                    dg = DecoderGraph(dw, quant=dec_quant, calib=calib)
                    onnx.save(dg.build_pre(frames) if part == "pre" else dg.build_side(frames), staging / fname)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise

    _atomic_replace_dir(staging, onnx_dir)


def compile_one(job: BundleCompileJob, out_dir: Path, target: str, opt_mode: str, env: dict):
    dst = out_dir / job.tag
    if dst.exists():
        shutil.rmtree(dst)
    t0, log_path = time.time(), out_dir / f"{job.tag}.compile.log"
    with log_path.open("w") as lf:
        p = subprocess.run(build_compile_cmd(job, out_dir, target, opt_mode), env=env, stdout=lf, stderr=subprocess.STDOUT)
    if p.returncode != 0:
        raise RuntimeError(f"Compile failed for {job.tag} (rc={p.returncode}):\n{log_path.read_text(errors='ignore')[-1500:]}")
    return job.tag, time.time() - t0, f"{json.loads((dst / 'audit.json').read_text())['bytes']/1e6:.1f} MB"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("gguf", type=Path)
    p.add_argument("ref_dir", type=Path)
    p.add_argument("calib", type=Path)
    p.add_argument("out_root", type=Path)
    p.add_argument("--target", default="v79", choices=sorted(htp.HEXAGON_TARGETS))
    p.add_argument("--capacity", type=int, default=None, help=f"LM context capacity (default: {DEFAULT_VARLEN_CAPACITY} for --varlen, {DEFAULT_CAPACITY} otherwise)")
    p.add_argument("--frames", type=int, default=None, help=f"Audio frames (default: {DEFAULT_VARLEN_FRAMES} for --varlen, 128 otherwise)")
    p.add_argument("--prefill", type=int, default=16, choices=[8, 16])
    p.add_argument("--prompt-len", type=int, default=None)
    p.add_argument("--lyrics-len", type=int, default=None)
    p.add_argument("--varlen", action="store_true", help="Export masked varlen DiT + fused text projections + split front")
    p.add_argument("--prompt-max", type=int, default=DEFAULT_PROMPT_MAX)
    p.add_argument("--lyrics-max", type=int, default=DEFAULT_LYRICS_MAX)
    p.add_argument("--text-budget", type=int, default=DEFAULT_TEXT_BUDGET)
    p.add_argument("--flat", action="store_true", help="Stage outputs flat in out_root/accel_qnn/ with accel_bundle_manifest.json")
    p.add_argument("--qtts", type=Path, default=None, help="Bind model_fp and varlen dims directly to ACE .qtts container")
    p.add_argument("--model-fp", type=str, default=None, help="32-char lowercase hex .qtts fingerprint (or derive via --qtts)")
    p.add_argument("--verify-n", type=int, default=None)
    p.add_argument("--lm-quant", choices=["w4a16", "w8a16", "w8a8"], default="w4a16")
    p.add_argument("--dit-quant", choices=["w4a16", "w8a16", "w8a8"], default="w4a16")
    p.add_argument("--dec-quant", choices=["w8a8", "w8a16", "mixed_w8", "mixed_b7u16"], default="mixed_b7u16")
    p.add_argument("--decoder-npz", type=Path, default=None, help="Optional QNN decoder weights (default: Vulkan decoder)")
    p.add_argument("--opt-mode", default="3", choices=["1", "2", "3"])
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--only", nargs="+", default=None, help="Compile selected tags into out_root/partial without touching main bundle")
    a = p.parse_args()

    if a.flat and a.only is not None:
        raise ValueError("--flat cannot be combined with --only")
    if a.model_fp is not None and not MODEL_FP_RE.match(a.model_fp):
        raise ValueError(f"--model-fp must be 32 lowercase hex chars, got {a.model_fp!r}")
    if a.flat and a.qtts is None and not a.model_fp:
        raise ValueError("--flat requires --qtts <path> or --model-fp <32-hex>")

    capacity = a.capacity if a.capacity is not None else (DEFAULT_VARLEN_CAPACITY if a.varlen else DEFAULT_CAPACITY)
    frames = a.frames if a.frames is not None else (DEFAULT_VARLEN_FRAMES if a.varlen else 128)
    text_budget = None
    if a.varlen:
        prompt_len, lyrics_len, text_budget, dit_seq = resolve_varlen_dims(
            frames=frames, capacity=capacity, prefill=a.prefill,
            prompt_max=a.prompt_max, lyrics_max=a.lyrics_max,
            text_budget=a.text_budget, verify_n=a.verify_n,
        )
        ref_dir = None
    else:
        prompt_len, lyrics_len, dit_seq = resolve_bundle_dims(
            a.ref_dir, frames=frames, capacity=capacity, prefill=a.prefill,
            prompt_len=a.prompt_len, lyrics_len=a.lyrics_len, verify_n=a.verify_n,
        )
        ref_dir = a.ref_dir
    model_fp = a.model_fp
    if a.qtts is not None:
        model_fp = bind_qtts_metadata(
            a.qtts, explicit_fp=a.model_fp, capacity=capacity, frames=frames,
            prompt_max=prompt_len, lyrics_max=lyrics_len, text_budget=text_budget, varlen=a.varlen,
        )
    work_root = a.out_root / "partial" if a.only is not None else a.out_root
    out_ref = (work_root / "ref" if a.only is not None else None) if not a.varlen else None
    onnx_dir, compiled_dir = work_root / "onnx", work_root / "compiled"
    work_root.mkdir(parents=True, exist_ok=True)
    include_decoder = a.decoder_npz is not None
    jobs = plan_bundle_compile_jobs(
        onnx_dir, prefill=a.prefill, verify_n=a.verify_n,
        include_decoder=include_decoder, only=a.only, varlen=a.varlen,
    )
    export_all_onnx(
        a.gguf, ref_dir, a.calib, onnx_dir, capacity=capacity, frames=frames, prefill=a.prefill,
        prompt_len=prompt_len, lyrics_len=lyrics_len, dit_seq=dit_seq, lm_quant=a.lm_quant,
        dit_quant=a.dit_quant, dec_quant=a.dec_quant, verify_n=a.verify_n, decoder_npz=a.decoder_npz,
        out_ref=out_ref, varlen=a.varlen,
    )

    import onnxruntime_qnn as oq

    env = os.environ.copy()
    env.setdefault("OPENBLAS_NUM_THREADS", "2")
    env.setdefault("OMP_NUM_THREADS", "2")
    env["LD_LIBRARY_PATH"] = f"{Path(oq.__file__).resolve().parent}:{env.get('LD_LIBRARY_PATH', '')}"
    compiled_staging = compiled_dir.with_name(compiled_dir.name + ".staging")
    if compiled_staging.exists():
        shutil.rmtree(compiled_staging)
    compiled_staging.mkdir(parents=True, exist_ok=True)
    t_all = time.time()
    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=a.workers) as pool:
            for fut in concurrent.futures.as_completed([pool.submit(compile_one, j, compiled_staging, a.target, a.opt_mode, env) for j in jobs]):
                tag, dt, info = fut.result()
                print(f"[compile] {tag:10s} OK in {dt:5.1f}s ({info})", flush=True)
        _atomic_replace_dir(compiled_staging, compiled_dir)
    except BaseException:
        shutil.rmtree(compiled_staging, ignore_errors=True)
        raise
    if a.only is not None:
        print(f"[done] Partial --only build ({len(jobs)} graphs) in {time.time() - t_all:.1f}s -> {work_root}", flush=True)
        return
    manifest = build_bundle_manifest(
        target=a.target, capacity=capacity, frames=frames, prefill=a.prefill,
        prompt_len=prompt_len, lyrics_len=lyrics_len, dit_seq=dit_seq, lm_quant=a.lm_quant,
        dit_quant=a.dit_quant, opt_mode=a.opt_mode, verify_n=a.verify_n, jobs=jobs,
        include_decoder=include_decoder, varlen=a.varlen, text_budget=text_budget, flat=a.flat,
    )
    if a.flat:
        out_manifest = stage_flat_bundle(
            compiled_dir, a.out_root / "accel_qnn", jobs,
            bundle_manifest=manifest, target=a.target, opt_mode=a.opt_mode,
            capacity=capacity, model_fp=model_fp,
        )
    else:
        out_manifest = a.out_root / "bundle_manifest.json"
        tmp_manifest = out_manifest.with_name(out_manifest.name + ".tmp")
        tmp_manifest.write_text(json.dumps(manifest, indent=2) + "\n")
        os.replace(tmp_manifest, out_manifest)
    print(f"[done] All {len(jobs)} graphs compiled in {time.time() - t_all:.1f}s -> {out_manifest}", flush=True)


if __name__ == "__main__":
    main()
