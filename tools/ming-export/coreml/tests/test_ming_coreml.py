"""Pure-Linux unit tests for the Ming 3.0 TTS Apple Silicon CoreML ANE toolchain.

Runs with zero dependency on `torch`, `coremltools`, or `ai_edge_litert`.
"""

from __future__ import annotations

import importlib.util
import json
import os
import shutil
import subprocess
import sys
import types
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parents[1]
MING_EXPORT_DIR = HERE.parent
REPO_ROOT = MING_EXPORT_DIR.parents[1]
_PACKER_DIR = str(REPO_ROOT / "tools" / "qtts-packer")
if _PACKER_DIR not in sys.path:
    sys.path.insert(0, _PACKER_DIR)

# Load `tools/ming-export/coreml` under a unique package name so we neither add
# `tools/ming-export` to `sys.path` (which would shadow stdlib `wave` via `wave.py`)
# nor shadow `tools/ace-flash/coreml` (top-level package `coreml`) in the same pytest run.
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

from bellbird_ming_coreml import ane_layers  # noqa: E402
from bellbird_ming_coreml import compat_gate  # noqa: E402
from bellbird_ming_coreml import export_ming_coreml as exp_ming  # noqa: E402
from bellbird_ming_coreml import extract_weights  # noqa: E402
from qtts_packer.format import QuantDType, TensorBlob, TensorModule, write_qtts_container  # noqa: E402


def _write_fake_mlc(path: Path) -> None:
    (path / "weights").mkdir(parents=True, exist_ok=True)
    (path / "metadata.json").write_text('{"ok":true}\n', encoding="utf-8")
    (path / "weights" / "weight.bin").write_bytes(b"abcd")


def _write_synthetic_qtts(path: Path) -> str:
    payload = np.zeros((4,), dtype=np.float32).tobytes()
    blob = TensorBlob(
        name="ming.dummy",
        module=TensorModule.OTHER,
        dtype=QuantDType.F32,
        group_size=0,
        shape=(4,),
        payload=payload,
    )
    fp = write_qtts_container(
        path,
        metadata={"arch": "ming_dense"},
        tensors=[blob],
        vocab=None,
        prefix_kvs=[],
        flags=0,
    )
    return fp.hex()


def _populate_ming_bundle(
    bundle_dir: Path,
    fp_hex: str,
    *,
    standalone_lm: bool = False,
    quant: str = "int8",
) -> None:
    bundle_dir.mkdir(parents=True, exist_ok=True)
    _write_fake_mlc(bundle_dir / "ming.dit.mlmodelc")
    _write_fake_mlc(bundle_dir / "ming.feedback.mlmodelc")
    for i in range(ane_layers.MING_WAVE_SHARDS):
        _write_fake_mlc(bundle_dir / f"ming.wave{i}.mlmodelc")
    for i in range(ane_layers.MING_LM_SHARDS):
        if standalone_lm:
            _write_fake_mlc(bundle_dir / f"ming.dec{i}.mlmodelc")
            _write_fake_mlc(bundle_dir / f"ming.prefill{i}.mlmodelc")
        else:
            _write_fake_mlc(bundle_dir / f"ming.lm{i}.mlmodelc")
    manifest = exp_ming.build_ming_manifest(fp_hex, standalone_lm=standalone_lm, quant=quant)
    (bundle_dir / compat_gate.MANIFEST_FILENAME).write_text(
        json.dumps(manifest, indent=2) + "\n",
        encoding="utf-8",
    )


# ---------------------------------------------------------------------------
# 1. Lazy import & CLI --help smoke checks
# ---------------------------------------------------------------------------
def test_zero_heavy_ml_imports_and_cli_help() -> None:
    code = (
        "import sys; "
        f"sys.path.insert(0, {str(MING_EXPORT_DIR)!r}); "
        f"sys.path.insert(0, {str(REPO_ROOT / 'tools' / 'qtts-packer')!r}); "
        "import coreml.ane_layers, coreml.extract_weights, coreml.export_ming_coreml, coreml.compat_gate; "
        "bad = [m for m in ('torch', 'coremltools', 'ai_edge_litert') if m in sys.modules]; "
        "assert not bad, f'eager heavy imports: {bad}'"
    )
    subprocess.run([sys.executable, "-c", code], check=True)

    for script, expected_flag in (
        ("extract_weights.py", "--litert-dir"),
        ("export_ming_coreml.py", "--from-litert-dir"),
        ("compat_gate.py", "--audit-bin"),
    ):
        proc = subprocess.run(
            [sys.executable, str(HERE / script), "--help"],
            capture_output=True,
            text=True,
            check=True,
        )
        assert expected_flag in proc.stdout


# ---------------------------------------------------------------------------
# 2. Manifest generation & static compat_gate.py checks
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("standalone_lm", [False, True])
def test_manifest_and_compat_gate_valid_layouts(tmp_path: Path, standalone_lm: bool) -> None:
    qtts = tmp_path / "ming.qtts"
    fp_hex = _write_synthetic_qtts(qtts)
    bundle = tmp_path / ("standalone" if standalone_lm else "multifn")
    _populate_ming_bundle(bundle, fp_hex, standalone_lm=standalone_lm)

    manifest = json.loads((bundle / compat_gate.MANIFEST_FILENAME).read_text(encoding="utf-8"))
    assert manifest["schema_version"] == 1
    assert manifest["runtime_abi"] == 3
    assert manifest["backend_id"] == "coreml"
    assert manifest["target_tag"] == "coreml:ane"
    assert manifest["model_fp"] == fp_hex
    assert manifest["requires"] == {"fp16": True, "min_vtcm_mb": 0}
    assert set(manifest["subgraphs"].keys()) == set(ane_layers.MING_REQUIRED_SUBGRAPHS)
    if standalone_lm:
        assert manifest["subgraphs"]["ming.dec0"] == {
            "mlmodelc": "ming.dec0.mlmodelc",
            "function": None,
        }
    else:
        assert manifest["subgraphs"]["ming.dec0"] == {
            "mlmodelc": "ming.lm0.mlmodelc",
            "function": "decode",
        }
        assert manifest["subgraphs"]["ming.prefill0"] == {
            "mlmodelc": "ming.lm0.mlmodelc",
            "function": "prefill",
        }

    assert compat_gate.validate_ming_bundle_static(bundle, expected_fp=fp_hex) == []

    report_path = tmp_path / f"report_{standalone_lm}.json"
    rc = compat_gate.main([str(bundle), "--qtts", str(qtts), "--report", str(report_path)])
    assert rc == 0
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["ok"] is True
    assert report["static_ok"] is True
    assert report["steady_function_count"] == 20
    assert report["max_e5rt_bundles_steady"] == 40
    assert report["max_e5rt_bundles_ceiling"] == 44


def test_compat_gate_static_rejections(tmp_path: Path) -> None:
    qtts = tmp_path / "ming.qtts"
    fp_hex = _write_synthetic_qtts(qtts)

    # Missing subgraph in manifest
    b_missing_decl = tmp_path / "missing_decl"
    _populate_ming_bundle(b_missing_decl, fp_hex)
    man = json.loads((b_missing_decl / compat_gate.MANIFEST_FILENAME).read_text(encoding="utf-8"))
    del man["subgraphs"]["ming.wave5"]
    (b_missing_decl / compat_gate.MANIFEST_FILENAME).write_text(json.dumps(man), encoding="utf-8")
    assert any("ming.wave5" in e for e in compat_gate.validate_ming_bundle_static(b_missing_decl))

    # Missing physical directory
    b_missing_dir = tmp_path / "missing_dir"
    _populate_ming_bundle(b_missing_dir, fp_hex)
    shutil.rmtree(b_missing_dir / "ming.lm2.mlmodelc")
    assert compat_gate.validate_ming_bundle_static(b_missing_dir)

    # Wrong backend_id / target_tag
    for field, bad_val in (("backend_id", "litert"), ("target_tag", "litert:npu")):
        b_bad = tmp_path / f"bad_{field}"
        _populate_ming_bundle(b_bad, fp_hex)
        m = json.loads((b_bad / compat_gate.MANIFEST_FILENAME).read_text(encoding="utf-8"))
        m[field] = bad_val
        (b_bad / compat_gate.MANIFEST_FILENAME).write_text(json.dumps(m), encoding="utf-8")
        assert any(field in e for e in compat_gate.validate_ming_bundle_static(b_bad))

    # min_vtcm_mb > 0 rejected
    b_vtcm = tmp_path / "bad_vtcm"
    _populate_ming_bundle(b_vtcm, fp_hex)
    m = json.loads((b_vtcm / compat_gate.MANIFEST_FILENAME).read_text(encoding="utf-8"))
    m["requires"] = {"fp16": True, "min_vtcm_mb": 8}
    (b_vtcm / compat_gate.MANIFEST_FILENAME).write_text(json.dumps(m), encoding="utf-8")
    assert any("min_vtcm_mb" in e for e in compat_gate.validate_ming_bundle_static(b_vtcm))

    # model_fp mismatch against synthetic .qtts
    other_fp = "f" * 32 if fp_hex != "f" * 32 else "0" * 32
    b_fp = tmp_path / "bad_fp"
    _populate_ming_bundle(b_fp, other_fp)
    assert compat_gate.main([str(b_fp), "--qtts", str(qtts)]) == 1

    # Duplicate JSON key in manifest rejected
    b_dup = tmp_path / "dup_key"
    _populate_ming_bundle(b_dup, fp_hex)
    (b_dup / compat_gate.MANIFEST_FILENAME).write_text(
        '{"schema_version":1,"schema_version":1,"backend_id":"coreml","target_tag":"coreml:ane"}',
        encoding="utf-8",
    )
    assert any("duplicate" in e for e in compat_gate.validate_ming_bundle_static(b_dup))

    # Zero-byte file inside .mlmodelc rejected
    b_zero = tmp_path / "zero_file"
    _populate_ming_bundle(b_zero, fp_hex)
    (b_zero / "ming.dit.mlmodelc" / "empty.bin").write_bytes(b"")
    assert any("zero-byte" in e for e in compat_gate.validate_ming_bundle_static(b_zero))

    # Symlinked .mlmodelc, nested symlink, symlinked manifest, symlinked root rejected
    ext_target = tmp_path / "ext_target.bin"
    ext_target.write_bytes(b"xyz")

    b_sym_nested = tmp_path / "sym_nested"
    _populate_ming_bundle(b_sym_nested, fp_hex)
    (b_sym_nested / "ming.wave0.mlmodelc" / "sym.bin").symlink_to(ext_target)
    assert any("symlink" in e for e in compat_gate.validate_ming_bundle_static(b_sym_nested))

    b_sym_dir = tmp_path / "sym_dir"
    _populate_ming_bundle(b_sym_dir, fp_hex)
    real_lm = tmp_path / "real_lm"
    _write_fake_mlc(real_lm)
    shutil.rmtree(b_sym_dir / "ming.lm0.mlmodelc")
    (b_sym_dir / "ming.lm0.mlmodelc").symlink_to(real_lm)
    assert any("symlink" in e for e in compat_gate.validate_ming_bundle_static(b_sym_dir))

    b_sym_root = tmp_path / "sym_root"
    b_sym_root.symlink_to(b_missing_decl)
    assert any("symlink" in e for e in compat_gate.validate_ming_bundle_static(b_sym_root))

    # Manifest metadata mismatch against physical layout
    b_meta_mismatch = tmp_path / "meta_mismatch"
    _populate_ming_bundle(b_meta_mismatch, fp_hex, standalone_lm=False)
    m = json.loads((b_meta_mismatch / compat_gate.MANIFEST_FILENAME).read_text(encoding="utf-8"))
    m["subgraphs"]["ming.dec0"]["function"] = "wrong_fn"
    (b_meta_mismatch / compat_gate.MANIFEST_FILENAME).write_text(json.dumps(m), encoding="utf-8")
    assert any("wrong_fn" in e for e in compat_gate.validate_ming_bundle_static(b_meta_mismatch))

    # Strict regex & manifest type checks: trailing newline model_fp, schema_version=true,
    # missing runtime_abi, and requires.fp16=false must all fail closed.
    for case_name, mutate, needle in (
        ("trailing_nl_fp", lambda d: d.__setitem__("model_fp", fp_hex + "\n"), "model_fp"),
        ("bool_schema", lambda d: d.__setitem__("schema_version", True), "schema_version"),
        ("missing_abi", lambda d: d.pop("runtime_abi"), "runtime_abi"),
        ("bool_abi", lambda d: d.__setitem__("runtime_abi", True), "runtime_abi"),
        (
            "fp16_false",
            lambda d: d.__setitem__("requires", {"fp16": False, "min_vtcm_mb": 0}),
            "requires.fp16",
        ),
    ):
        b_case = tmp_path / f"strict_{case_name}"
        _populate_ming_bundle(b_case, fp_hex)
        m = json.loads((b_case / compat_gate.MANIFEST_FILENAME).read_text(encoding="utf-8"))
        mutate(m)
        (b_case / compat_gate.MANIFEST_FILENAME).write_text(json.dumps(m), encoding="utf-8")
        errs = compat_gate.validate_ming_bundle_static(b_case)
        assert any(needle in e for e in errs), f"{case_name}: {errs}"

    # --report must refuse overlapping bundle_dir, --qtts, symlinks, or hardlinks without
    # truncating existing input files.
    b_rep = tmp_path / "rep_guard"
    _populate_ming_bundle(b_rep, fp_hex)
    manifest_file = b_rep / compat_gate.MANIFEST_FILENAME
    manifest_before = manifest_file.read_bytes()
    qtts_before = qtts.read_bytes()
    hardlink_qtts = tmp_path / "hardlink_qtts.json"
    os.link(qtts, hardlink_qtts)
    hardlink_manifest = tmp_path / "hardlink_manifest.json"
    os.link(manifest_file, hardlink_manifest)
    symlink_qtts = tmp_path / "symlink_qtts.json"
    symlink_qtts.symlink_to(qtts)
    for bad_report in (
        manifest_file,
        b_rep / "sub" / "report.json",
        qtts,
        hardlink_qtts,
        hardlink_manifest,
        symlink_qtts,
    ):
        with pytest.raises(SystemExit) as exc_info:
            compat_gate.main([str(b_rep), "--qtts", str(qtts), "--report", str(bad_report)])
        assert exc_info.value.code == 2
    assert manifest_file.read_bytes() == manifest_before
    assert qtts.read_bytes() == qtts_before


# ---------------------------------------------------------------------------
# 3. Runtime audit threshold parsing tests (mocked coreml_audit)
# ---------------------------------------------------------------------------
def test_compat_gate_runtime_thresholds_and_cache(tmp_path: Path) -> None:
    fp_hex = "a" * 32
    bundle = tmp_path / "bundle_mf"
    _populate_ming_bundle(bundle, fp_hex, standalone_lm=False)
    cache_dir = tmp_path / "e5rt_cache"

    def _reset_cache() -> None:
        if cache_dir.exists():
            shutil.rmtree(cache_dir)
        cache_dir.mkdir()
        (cache_dir / "preexisting.bundle").mkdir()

    def _write_mock_audit(path: Path, mode: str) -> None:
        script = f"""#!/usr/bin/env python3
import sys
from pathlib import Path

args = sys.argv[1:]
subcmd = args[0]
mlc = Path(args[1])
model_name = mlc.name
cu = args[2]
assert cu == "cpu_and_ne", f"unexpected compute units: {{cu!r}}"

cache = Path({str(cache_dir)!r})
state = cache / ".bench_calls"
n = int(state.read_text()) if state.exists() else 0

if subcmd == "plan":
    assert len(args) in (3, 4), f"unexpected plan args: {{args!r}}"
    fn = args[3] if len(args) == 4 else "main"
    ane = 100.0
    gpu = 0.0
    if {mode!r} == "low_ane" and model_name == "ming.dit.mlmodelc":
        ane = 90.0
    elif {mode!r} == "gpu_used" and model_name == "ming.wave5.mlmodelc":
        gpu = 5.0
    elif {mode!r} == "wrong_fn" and fn == "prefill":
        fn = "decode"
    elif {mode!r} == "nan" and model_name == "ming.dit.mlmodelc":
        ane = float("nan")
    elif {mode!r} == "bad_plan" and model_name == "ming.dit.mlmodelc":
        print("GARBAGE PLAN OUTPUT")
        sys.exit(0)
    print(f"PLAN[{{model_name}} fn={{fn}}] ops=648 | ANE={{ane:.1f}}% (261) | GPU={{gpu:.1f}}% (0) | CPU=0.0% (0)")
elif subcmd == "bench":
    assert args[3] == "2", f"expected bench iters=2, got {{args!r}}"
    assert len(args) in (4, 5), f"unexpected bench args: {{args!r}}"
    fn = args[4] if len(args) == 5 else "main"
    state.write_text(str(n + 1))
    is_warm = n >= 20
    key = f"{{mlc.stem}}_{{fn}}"
    load_ms = 25.0 if is_warm else 672.3
    delta_mib = 17.0
    if {mode!r} == "ok":
        (cache / f"{{key}}_0.bundle").mkdir(exist_ok=True)
        (cache / f"{{key}}_1.bundle").mkdir(exist_ok=True)
    elif {mode!r} == "slow_warm" and is_warm and model_name == "ming.feedback.mlmodelc":
        load_ms = 500.0
    elif {mode!r} == "huge_mem" and is_warm and model_name == "ming.dit.mlmodelc":
        delta_mib = 150.0
    elif {mode!r} == "bad_bench" and is_warm and model_name == "ming.wave0.mlmodelc":
        print("GARBAGE BENCH OUTPUT")
        sys.exit(0)
    elif {mode!r} == "evict":
        if not is_warm:
            (cache / f"{{key}}.bundle").mkdir(exist_ok=True)
        elif model_name == "ming.dit.mlmodelc":
            old = cache / "ming.dit_main.bundle"
            if old.exists():
                old.rmdir()
            (cache / "ming.dit_new.bundle").mkdir(exist_ok=True)
    elif {mode!r} == "overflow":
        for k in range(3):
            (cache / f"{{key}}_{{k}}.bundle").mkdir(exist_ok=True)
    print(
        f"BENCH[{{model_name}} fn={{fn}} stateful=0] "
        f"load={{load_ms:.1f}}ms | med=1.46ms p95=1.46ms | "
        f"mem=2.0->18.0->19.0 MiB (delta={{delta_mib:+.1f}} MiB)"
    )
else:
    raise RuntimeError(f"unexpected subcommand: {{subcmd!r}}")
"""
        path.write_text(script, encoding="utf-8")
        path.chmod(0o755)

    # Orphan --cache-dir without --audit-bin fails
    with pytest.raises(SystemExit) as exc_info:
        compat_gate.main([str(bundle), "--cache-dir", str(cache_dir)])
    assert exc_info.value.code == 2

    # Passing run: cold round1 load=672.3ms (>500ms allowed), warm round2 load=25.0ms,
    # 20 functions * 2 bundles = 40 <= 40, ANE=100%, GPU=0%, delta=+17.0 MiB
    _reset_cache()
    mock_ok = tmp_path / "mock_ok.py"
    _write_mock_audit(mock_ok, "ok")
    res_ok = compat_gate.run_runtime_audit(bundle, mock_ok, e5rt_cache_dir=cache_dir)
    assert res_ok["failures"] == []
    assert res_ok["e5rt_bundle_delta"] == 40
    assert res_ok["e5rt_evicted"] == []
    assert res_ok["models"]["ming.dec0"]["plan"]["function"] == "decode"
    assert res_ok["models"]["ming.dec0"]["cold_bench"]["load_ms"] == pytest.approx(672.3)
    assert res_ok["models"]["ming.dec0"]["warm_bench"]["load_ms"] == pytest.approx(25.0)
    assert res_ok["models"]["ming.dit"]["plan"]["function"] == "main"

    for mode, needle in (
        ("low_ane", "ane_pct=90.0%"),
        ("gpu_used", "gpu_pct=5.0%"),
        ("slow_warm", "warm_load_ms=500.0"),
        ("huge_mem", "delta_mib=150.0"),
        ("wrong_fn", "function='decode'"),
        ("nan", "non-finite"),
        ("bad_plan", "expected exactly 1 PLAN"),
        ("bad_bench", "expected exactly 1 BENCH"),
        ("evict", "LRU eviction"),
        ("overflow", "new bundle count=60 > ceiling 40"),
    ):
        _reset_cache()
        mock = tmp_path / f"mock_{mode}.py"
        _write_mock_audit(mock, mode)
        res = compat_gate.run_runtime_audit(bundle, mock, e5rt_cache_dir=cache_dir)
        assert any(needle in f for f in res["failures"]), f"{mode}: {res['failures']}"


# ---------------------------------------------------------------------------
# 4. export_ming_coreml.py directory safety & rollback defenses
# ---------------------------------------------------------------------------
def test_export_directory_safety_and_rollback(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    weights_dir = tmp_path / "weights"
    weights_dir.mkdir()
    qtts = tmp_path / "ming.qtts"
    fp_hex = _write_synthetic_qtts(qtts)

    def _fake_builder(
        _wdir: Path,
        stage_dir: Path,
        _work: Path,
        standalone_lm: bool,
        _quant: str,
        _compile_bin: Path | None,
    ) -> None:
        _write_fake_mlc(stage_dir / "ming.dit.mlmodelc")
        _write_fake_mlc(stage_dir / "ming.feedback.mlmodelc")
        for i in range(ane_layers.MING_WAVE_SHARDS):
            _write_fake_mlc(stage_dir / f"ming.wave{i}.mlmodelc")
        for i in range(ane_layers.MING_LM_SHARDS):
            if standalone_lm:
                _write_fake_mlc(stage_dir / f"ming.dec{i}.mlmodelc")
                _write_fake_mlc(stage_dir / f"ming.prefill{i}.mlmodelc")
            else:
                _write_fake_mlc(stage_dir / f"ming.lm{i}.mlmodelc")

    # Reject invalid hex model_fp via CLI & API
    for bad_fp in ("UPPER" + "0" * 27, "abc", "g" * 32):
        with pytest.raises(ValueError, match="model_fp"):
            exp_ming.export_ming_coreml_bundle(
                out_dir=tmp_path / "bad_fp_out",
                model_fp=bad_fp,
                weights_dir=weights_dir,
                _model_builder=_fake_builder,
            )

    # Reject --model-fp mismatch with --qtts
    with pytest.raises(SystemExit):
        exp_ming.main(
            [
                "--weights-dir",
                str(weights_dir),
                "--qtts",
                str(qtts),
                "--model-fp",
                ("0" * 32 if fp_hex != "0" * 32 else "1" * 32),
                "--out-dir",
                str(tmp_path / "mismatch_out"),
            ]
        )

    # Reject overlapping source and output paths
    with pytest.raises(ValueError, match="overlaps"):
        exp_ming.export_ming_coreml_bundle(
            out_dir=weights_dir,
            model_fp=fp_hex,
            weights_dir=weights_dir,
            _model_builder=_fake_builder,
        )
    with pytest.raises(ValueError, match="overlaps"):
        exp_ming.export_ming_coreml_bundle(
            out_dir=weights_dir / "nested",
            model_fp=fp_hex,
            weights_dir=weights_dir,
            _model_builder=_fake_builder,
        )
    qtts_dir = tmp_path / "has_qtts"
    qtts_dir.mkdir()
    qtts_nested = qtts_dir / "ming.qtts"
    _write_synthetic_qtts(qtts_nested)
    with pytest.raises(ValueError, match="overlaps"):
        exp_ming.export_ming_coreml_bundle(
            out_dir=qtts_dir,
            model_fp=fp_hex,
            weights_dir=weights_dir,
            qtts_path=qtts_nested,
            _model_builder=_fake_builder,
        )
    assert qtts_nested.exists()

    # Reject symlinked out_dir
    real_out = tmp_path / "real_out"
    real_out.mkdir()
    sym_out = tmp_path / "sym_out"
    sym_out.symlink_to(real_out)
    with pytest.raises(ValueError, match="symlink"):
        exp_ming.export_ming_coreml_bundle(
            out_dir=sym_out,
            model_fp=fp_hex,
            weights_dir=weights_dir,
            _model_builder=_fake_builder,
        )

    # Refuse overwriting non-coreml:ane bundle (e.g. litert:npu, qnn:v79) even with --overwrite-nonempty
    for bid, tag in (("litert", "litert:npu"), ("qnn", "qnn:v79")):
        foreign = tmp_path / f"foreign_{bid}"
        foreign.mkdir()
        (foreign / compat_gate.MANIFEST_FILENAME).write_text(
            json.dumps({"backend_id": bid, "target_tag": tag}),
            encoding="utf-8",
        )
        (foreign / "precious.tflite").write_bytes(b"keep")
        with pytest.raises(ValueError, match="non-coreml:ane"):
            exp_ming.export_ming_coreml_bundle(
                out_dir=foreign,
                model_fp=fp_hex,
                weights_dir=weights_dir,
                overwrite_nonempty=True,
                _model_builder=_fake_builder,
            )
        assert (foreign / "precious.tflite").read_bytes() == b"keep"

    # Refuse non-empty out_dir without --overwrite-nonempty
    out = tmp_path / "coreml_out"
    out.mkdir()
    (out / "stale.txt").write_text("old", encoding="utf-8")
    with pytest.raises(ValueError, match="non-empty"):
        exp_ming.export_ming_coreml_bundle(
            out_dir=out,
            model_fp=fp_hex,
            weights_dir=weights_dir,
            _model_builder=_fake_builder,
        )
    assert (out / "stale.txt").read_text(encoding="utf-8") == "old"

    # Succeed with --overwrite-nonempty, clearing stale files and passing static gate
    exp_ming.export_ming_coreml_bundle(
        out_dir=out,
        model_fp=fp_hex,
        weights_dir=weights_dir,
        overwrite_nonempty=True,
        _model_builder=_fake_builder,
    )
    assert not (out / "stale.txt").exists()
    assert compat_gate.validate_ming_bundle_static(out, expected_fp=fp_hex) == []

    # Failure in builder preserves original out_dir untouched
    def _failing_builder(*_args) -> None:
        raise RuntimeError("simulated export crash")

    with pytest.raises(RuntimeError, match="simulated export crash"):
        exp_ming.export_ming_coreml_bundle(
            out_dir=out,
            model_fp="b" * 32,
            weights_dir=weights_dir,
            overwrite_nonempty=True,
            _model_builder=_failing_builder,
        )
    assert compat_gate.validate_ming_bundle_static(out, expected_fp=fp_hex) == []

    # Rollback test: if second os.replace fails during _backup_replace_dir, original target is restored
    orig_target = tmp_path / "orig_target"
    orig_target.mkdir()
    (orig_target / "sentinel.txt").write_text("intact", encoding="utf-8")
    staging = tmp_path / "new_stage"
    staging.mkdir()
    (staging / "new.txt").write_text("replacement", encoding="utf-8")

    real_replace = os.replace
    calls = {"n": 0}

    def _flaky_replace(src, dst) -> None:
        calls["n"] += 1
        if calls["n"] == 2:
            raise OSError("simulated swap failure")
        real_replace(src, dst)

    monkeypatch.setattr(os, "replace", _flaky_replace)
    with pytest.raises(OSError, match="simulated swap failure"):
        exp_ming._backup_replace_dir(staging, orig_target)
    assert (orig_target / "sentinel.txt").read_text(encoding="utf-8") == "intact"
    monkeypatch.setattr(os, "replace", real_replace)

    # Pre-publish target re-verification: if out_dir becomes non-empty or receives a foreign
    # manifest while export is running, publish must abort and keep target intact.
    race_nonempty = tmp_path / "race_nonempty"

    def _racy_nonempty_builder(
        wdir: Path,
        stage_dir: Path,
        work: Path,
        standalone_lm: bool,
        quant: str,
        compile_bin: Path | None,
    ) -> None:
        _fake_builder(wdir, stage_dir, work, standalone_lm, quant, compile_bin)
        race_nonempty.mkdir(parents=True, exist_ok=True)
        (race_nonempty / "external.txt").write_text("keep", encoding="utf-8")

    with pytest.raises(ValueError, match="non-empty"):
        exp_ming.export_ming_coreml_bundle(
            out_dir=race_nonempty,
            model_fp=fp_hex,
            weights_dir=weights_dir,
            overwrite_nonempty=False,
            _model_builder=_racy_nonempty_builder,
        )
    assert (race_nonempty / "external.txt").read_text(encoding="utf-8") == "keep"

    race_foreign = tmp_path / "race_foreign"

    def _racy_foreign_builder(
        wdir: Path,
        stage_dir: Path,
        work: Path,
        standalone_lm: bool,
        quant: str,
        compile_bin: Path | None,
    ) -> None:
        _fake_builder(wdir, stage_dir, work, standalone_lm, quant, compile_bin)
        race_foreign.mkdir(parents=True, exist_ok=True)
        (race_foreign / compat_gate.MANIFEST_FILENAME).write_text(
            json.dumps({"backend_id": "litert", "target_tag": "litert:npu"}),
            encoding="utf-8",
        )
        (race_foreign / "model.tflite").write_bytes(b"keep")

    with pytest.raises(ValueError, match="non-coreml:ane"):
        exp_ming.export_ming_coreml_bundle(
            out_dir=race_foreign,
            model_fp=fp_hex,
            weights_dir=weights_dir,
            overwrite_nonempty=True,
            _model_builder=_racy_foreign_builder,
        )
    assert (race_foreign / "model.tflite").read_bytes() == b"keep"


# ---------------------------------------------------------------------------
# 5. ane_layers.py dead-zero guard, MIL linter, and I/O contract tests
# ---------------------------------------------------------------------------
def test_ane_layers_dead_zero_and_mil_gate() -> None:
    w = np.array([[0.0, 0.0, 0.0], [1.0, -2.0, 3.0]], dtype=np.float32)
    fixed = ane_layers.fix_dead_zero_rows(w)
    assert fixed[0, 0] == pytest.approx(ane_layers.DEAD_ZERO_ROW_EPS)
    np.testing.assert_array_equal(fixed[1], w[1])
    assert w[0, 0] == 0.0  # non-mutating
    with pytest.raises(ValueError, match="eps"):
        ane_layers.fix_dead_zero_rows(w, eps=0.0)

    class _Op:
        def __init__(self, op_type: str, name: str = "op", rank: int = 4, inputs=None, blocks=()):
            self.op_type = op_type
            self.name = name
            self.inputs = inputs or {}
            self.outputs = [types.SimpleNamespace(shape=(1,) * rank)]
            self.blocks = blocks

    class _Fn:
        def __init__(self, ops):
            self.operations = ops

    class _Prog:
        def __init__(self, ops):
            self.functions = {"main": _Fn(ops)}

    # Nested blocks inside cond/while_loop are traversed for banned ops and total op_count.
    nested_banned = _Prog(
        [_Op("cond", name="c0", blocks=[_Fn([_Op("mul"), _Op("scatter")])])]
    )
    count, errs = ane_layers.validate_mil_program(nested_banned)
    assert count == 3 and any("scatter" in e for e in errs)

    nested_too_big = _Prog(
        [
            _Op(
                "cond",
                name="c1",
                blocks=[_Fn([_Op("add") for _ in range(ane_layers.MAX_MIL_OPS_PER_SHARD)])],
            )
        ]
    )
    count, errs = ane_layers.validate_mil_program(nested_too_big)
    assert count == ane_layers.MAX_MIL_OPS_PER_SHARD + 1 and any("op_count" in e for e in errs)

    # Good program passes (boundary 5500 ops passes)
    good_ops = [_Op("conv"), _Op("mul"), _Op("add")]
    count, errs = ane_layers.validate_mil_program(_Prog(good_ops))
    assert count == 3 and errs == []
    exact_cap = _Prog([_Op("add") for _ in range(ane_layers.MAX_MIL_OPS_PER_SHARD)])
    count, errs = ane_layers.validate_mil_program(exact_cap)
    assert count == 5500 and errs == []

    # Exceeding MAX_MIL_OPS_PER_SHARD intercepted
    too_big = _Prog([_Op("add") for _ in range(ane_layers.MAX_MIL_OPS_PER_SHARD + 1)])
    count, errs = ane_layers.validate_mil_program(
        types.SimpleNamespace(_mil_program=too_big)
    )
    assert count == 5501 and any("op_count" in e for e in errs)

    # Forbidden dynamic ops intercepted
    for banned in ("dynamic_slice", "scatter", "non_zero"):
        _, errs = ane_layers.validate_mil_program(_Prog([_Op("conv"), _Op(banned)]))
        assert any(banned in e for e in errs)

    # Iron Rule #3a, #3b, #3c, #7 intercepted
    _, errs = ane_layers.validate_mil_program(_Prog([_Op("reverse", rank=4)]))
    assert any("reverse" in e for e in errs)
    _, errs = ane_layers.validate_mil_program(_Prog([_Op("conv2d"), _Op("add"), _Op("abs")]))
    assert any("conv+add+abs" in e for e in errs)
    _, errs = ane_layers.validate_mil_program(
        _Prog([_Op("clip", inputs={"alpha": types.SimpleNamespace(val=-14.0), "beta": None})])
    )
    assert any("unbounded" in e for e in errs)
    _, errs = ane_layers.validate_mil_program(_Prog([_Op("sigmoid")]), strict_activation=True)
    assert any("sigmoid" in e for e in errs)
    _, errs = ane_layers.validate_mil_program(_Prog([_Op("sigmoid")]), strict_activation=False)
    assert errs == []

    # Fail closed on None / invalid mock
    with pytest.raises(ValueError):
        ane_layers.validate_mil_program(None)
    with pytest.raises(ValueError):
        ane_layers.validate_mil_program(types.SimpleNamespace())

    # Exact tensor contract parity with crates/voice-apple-coreml/src/ming/backend.rs
    specs = ane_layers.MING_SUBGRAPH_IO_SPECS
    assert specs["decode"]["inputs"] == (
        ("x", (1, 896, 1, 1)),
        ("past", (1, 16, 383, 64)),
        ("cos", (1, 1, 1, 64)),
        ("sin", (1, 1, 1, 64)),
        ("mask", (1, 1, 1, 384)),
    )
    assert specs["decode"]["outputs"] == (("hidden", (1, 896, 1, 1)), ("kv", (1, 16, 1, 64)))
    assert specs["prefill"]["inputs"] == (
        ("input", (1, 896, 1, 128)),
        ("past", (1, 16, 40, 64)),
    )
    assert specs["prefill"]["outputs"] == (
        ("hidden", (1, 896, 1, 128)),
        ("kv", (1, 16, 128, 64)),
    )
    assert specs["dit"]["inputs"] == (
        ("latent", (1, 64, 1, 1)),
        ("time", (1, 1, 1, 1)),
        ("condition", (1, 896, 1, 1)),
        ("previous", (1, 64, 1, 1)),
        ("guidance", (1, 1, 1, 1)),
    )
    assert specs["dit"]["outputs"] == (("velocity", (1, 64, 1, 1)),)
    assert specs["feedback"]["inputs"] == (("latent", (1, 64, 1, 1)),)
    assert specs["feedback"]["outputs"] == (("embedding", (1, 896, 1, 1)),)
    assert specs["wave_mid"]["inputs"] == (("input", (1, 896, 1, 160)),)
    assert specs["wave_mid"]["outputs"] == (("output", (1, 896, 1, 160)),)
    assert specs["wave_last"]["inputs"] == (("input", (1, 896, 1, 160)),)
    assert specs["wave_last"]["outputs"] == (("output", (1, 3530, 1, 160)),)


# ---------------------------------------------------------------------------
# 6. extract_weights.py parity check
# ---------------------------------------------------------------------------
def test_extract_weights_lm_shard_parity_check() -> None:
    arr = np.ones((4, 4), dtype=np.float32)
    dec = {"rot_mat": np.eye(64, dtype=np.float32), "l0.q.w": arr}
    pf = {
        "rot_mat": np.eye(64, dtype=np.float32),
        "l0.q.w": arr.copy(),
        "rope_cos": np.zeros((128, 64), dtype=np.float32),
        "rope_sin": np.zeros((128, 64), dtype=np.float32),
        "causal_mask": np.zeros((128, 168), dtype=np.float32),
    }
    extract_weights.verify_lm_shard_weight_parity(0, dec, pf)

    # Value mismatch fails
    pf_bad_val = {**pf, "l0.q.w": arr + 0.1}
    with pytest.raises(ValueError, match="value mismatch"):
        extract_weights.verify_lm_shard_weight_parity(0, dec, pf_bad_val)

    # Key mismatch fails
    pf_bad_key = {k: v for k, v in pf.items() if k != "l0.q.w"}
    with pytest.raises(ValueError, match="key mismatch"):
        extract_weights.verify_lm_shard_weight_parity(0, dec, pf_bad_key)

    # Shape mismatch fails
    pf_bad_shape = {**pf, "l0.q.w": np.ones((2, 8), dtype=np.float32)}
    with pytest.raises(ValueError, match="shape mismatch"):
        extract_weights.verify_lm_shard_weight_parity(0, dec, pf_bad_shape)
