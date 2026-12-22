"""Unit tests for Level 1 NPU verification gate (`scripts/verify_npu_summary.py`)."""

from __future__ import annotations

import math
import struct
import sys
import wave
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import verify_npu_summary as vns


def _write_sine_wav(path: Path, sr: int = 48000, nframes: int = 4800, amp: float = 0.5) -> None:
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        frames = bytearray()
        for i in range(nframes):
            val = int(max(-1.0, min(1.0, amp * math.sin(2.0 * math.pi * 440.0 * i / sr))) * 32767)
            frames.extend(struct.pack("<h", val))
        wf.writeframes(bytes(frames))


def _make_run_dir(tmp_path: Path, cpu_log: str, npu_log: str, npu_amp: float = 0.5) -> Path:
    (tmp_path / "cpu.log").write_text(cpu_log, encoding="utf-8")
    (tmp_path / "npu.log").write_text(npu_log, encoding="utf-8")
    _write_sine_wav(tmp_path / "cpu.wav", amp=0.5)
    _write_sine_wav(tmp_path / "npu.wav", amp=npu_amp)
    return tmp_path


GOOD_CPU = "execution_profile=CpuOnly loc_dit_backend=cpu-kleidiai ttfa_ms=120.0 rtf=0.90 peak_rss_mb=800.0"
GOOD_NPU = "execution_profile=FullHtpVox2(v79) loc_dit_backend=qnn-htp-v79 ttfa_ms=80.0 rtf=0.35 peak_rss_mb=720.0"


def test_valid_cpu_vs_npu_run_passes(tmp_path: Path) -> None:
    d = _make_run_dir(tmp_path, GOOD_CPU, GOOD_NPU)
    summary, md = vns.evaluate_run(d, "测试", skip_asr=True, eval_bench_dir=tmp_path)
    assert summary["status"] == "PASS"
    assert summary["snr_vs_cpu_db"] == 120.0
    assert "FullHtpVox2(v79)" in md


def test_valid_generalized_accel_profiles_pass(tmp_path: Path) -> None:
    for npu_log in (
        "execution_profile=HybridAccel(qnn:v79) loc_dit_backend=qnn-htp-v79 ttfa_ms=80.0 rtf=0.45 peak_rss_mb=720.0",
        "execution_profile=FullAccel(vulkan:adreno) loc_dit_backend=vulkan-adreno ttfa_ms=90.0 rtf=0.50 peak_rss_mb=750.0",
    ):
        d = _make_run_dir(tmp_path, GOOD_CPU, npu_log)
        summary, _ = vns.evaluate_run(d, "测试", skip_asr=True, eval_bench_dir=tmp_path)
        assert summary["status"] == "PASS"


@pytest.mark.parametrize(
    "cpu_log,npu_log,npu_amp",
    [
        # Missing CPU execution_profile
        ("loc_dit_backend=cpu ttfa_ms=100 rtf=0.9 peak_rss_mb=800", GOOD_NPU, 0.5),
        # profile= alias without execution_profile=
        ("profile=CpuOnly loc_dit_backend=cpu ttfa_ms=100 rtf=0.9 peak_rss_mb=800", GOOD_NPU, 0.5),
        (GOOD_CPU, "profile=FullHtpVox2(v79) loc_dit_backend=qnn-htp-v79 ttfa_ms=80 rtf=0.4 peak_rss_mb=700", 0.5),
        # Non-cpu* CPU backend (kleidiai without cpu prefix)
        ("execution_profile=CpuOnly loc_dit_backend=kleidiai ttfa_ms=100 rtf=0.9 peak_rss_mb=800", GOOD_NPU, 0.5),
        # Missing NPU loc_dit_backend
        (GOOD_CPU, "execution_profile=FullHtpVox2(v79) ttfa_ms=80 rtf=0.4 peak_rss_mb=700", 0.5),
        # Silent fallback to CpuOnly on NPU run
        (GOOD_CPU, GOOD_CPU, 0.5),
        # Conflicting execution_profile entries in NPU log
        (GOOD_CPU, GOOD_NPU + "\nexecution_profile=CpuOnly", 0.5),
        # Duplicate identical execution_profile record in NPU log
        (GOOD_CPU, GOOD_NPU + "\n" + GOOD_NPU, 0.5),
        # Profile target v79 vs backend qnn-htp-v69 mismatch
        (
            GOOD_CPU,
            "execution_profile=FullHtpVox2(v79) loc_dit_backend=qnn-htp-v69 ttfa_ms=80 rtf=0.4 peak_rss_mb=700",
            0.5,
        ),
        # Missing target suffix on backend (qnn-htp)
        (
            GOOD_CPU,
            "execution_profile=FullHtpVox2(v79) loc_dit_backend=qnn-htp ttfa_ms=80 rtf=0.4 peak_rss_mb=700",
            0.5,
        ),
        # Multi-target backend suffix (qnn-htp-v79-v69)
        (
            GOOD_CPU,
            "execution_profile=FullHtpVox2(v79) loc_dit_backend=qnn-htp-v79-v69 ttfa_ms=80 rtf=0.4 peak_rss_mb=700",
            0.5,
        ),
        # Extra trailing token on backend (qnn-htp-v79-extra)
        (
            GOOD_CPU,
            "execution_profile=FullHtpVox2(v79) loc_dit_backend=qnn-htp-v79-extra ttfa_ms=80 rtf=0.4 peak_rss_mb=700",
            0.5,
        ),
        # Unknown target in HTP profile
        (
            GOOD_CPU,
            "execution_profile=FullHtpVox2(unknown) loc_dit_backend=qnn-htp-v79 ttfa_ms=80 rtf=0.4 peak_rss_mb=700",
            0.5,
        ),
        # Illegal trailing characters on NPU backend or profile (must not be truncated by regex)
        (
            GOOD_CPU,
            "execution_profile=FullHtpVox2(v79) loc_dit_backend=qnn-htp-v79/cpu ttfa_ms=80 rtf=0.4 peak_rss_mb=700",
            0.5,
        ),
        (
            GOOD_CPU,
            "execution_profile=FullHtpVox2(v79) loc_dit_backend=qnn-htp-v79+fallback ttfa_ms=80 rtf=0.4 peak_rss_mb=700",
            0.5,
        ),
        (
            GOOD_CPU,
            "execution_profile=FullHtpVox2(v79)/CpuOnly loc_dit_backend=qnn-htp-v79 ttfa_ms=80 rtf=0.4 peak_rss_mb=700",
            0.5,
        ),
        (
            GOOD_CPU,
            "execution_profile=FullAccel(vulkan:adreno) loc_dit_backend=vulkan-adreno/extra ttfa_ms=80 rtf=0.4 peak_rss_mb=700",
            0.5,
        ),
        # Trailing empty loc_dit_backend= after valid entry
        (
            GOOD_CPU,
            GOOD_NPU + " loc_dit_backend=",
            0.5,
        ),
        # Duplicate loc_dit_backend= with single execution_profile=
        (
            GOOD_CPU,
            GOOD_NPU + " loc_dit_backend=qnn-htp-v79",
            0.5,
        ),
        # Illegal trailing characters on CPU backend
        (
            "execution_profile=CpuOnly loc_dit_backend=cpu/evil ttfa_ms=120.0 rtf=0.90 peak_rss_mb=800.0",
            GOOD_NPU,
            0.5,
        ),
        # Silent NPU waveform (0 dB must NOT pass)
        (GOOD_CPU, GOOD_NPU, 0.0),
    ],
)
def test_rejects_missing_conflicting_fallback_mismatch_and_silent_npu(
    tmp_path: Path, cpu_log: str, npu_log: str, npu_amp: float
) -> None:
    d = _make_run_dir(tmp_path, cpu_log, npu_log, npu_amp=npu_amp)
    with pytest.raises(ValueError):
        vns.evaluate_run(d, "测试", skip_asr=True, eval_bench_dir=tmp_path)
