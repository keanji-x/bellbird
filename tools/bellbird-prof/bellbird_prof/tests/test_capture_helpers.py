"""Unit tests for capture.py helpers (injection guard, Zero-PII filtering, non-destructive logcat, teardown)."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bellbird_prof.capture import (
    SAFE_GETPROPS,
    build_batched_sample_cmd,
    build_logcat_cmd,
    detect_gpu_type,
    resolve_default_out_dir,
    sanitize_sample_output,
    teardown_adb,
    validate_package_name,
)
from bellbird_prof.parser import sanitize_logcat_line


def test_safe_getprops_contain_no_pii() -> None:
    for prop in SAFE_GETPROPS:
        low = prop.lower()
        assert "serial" not in low
        assert "imei" not in low
        assert "android_id" not in low
        assert "mac" not in low


def test_validate_package_name_blocks_injection() -> None:
    assert validate_package_name("io.bellbird.tts.fm") == "io.bellbird.tts.fm"
    assert validate_package_name("com.example.app_1") == "com.example.app_1"
    for bad in (
        "",
        "single",
        "io.bellbird;id",
        "io.bellbird$(whoami)",
        "io.bellbird`id`",
        "io.bellbird && rm -rf /",
        "../io.bellbird",
        "123.invalid",
        "a." + ("b" * 130),
    ):
        with pytest.raises(ValueError):
            validate_package_name(bad)
        with pytest.raises(ValueError):
            build_batched_sample_cmd(bad)


def test_batched_sample_cmd_quotes_pkg_and_includes_probes() -> None:
    cmd = build_batched_sample_cmd("io.bellbird.tts.fm")
    assert "batteryproperties" in cmd
    assert "dumpsys battery" in cmd
    assert "dumpsys thermalservice" in cmd
    assert "cpufreq/policy*" in cmd
    assert "kgsl-3d0" in cmd
    assert "mali" in cmd
    assert "ps -T" in cmd
    assert "t_epoch_ms=" in cmd
    assert "pidof io.bellbird.tts.fm" in cmd


def test_build_logcat_cmd_uses_non_destructive_T() -> None:
    cmd = build_logcat_cmd("dev1", "12-24 02:30:00.000")
    assert "-c" not in cmd
    assert "-T" in cmd
    assert "12-24 02:30:00.000" in cmd
    # Invalid or missing timestamp falls back to `-T 1` (never unrestricted backlog replay).
    cmd_bad = build_logcat_cmd("dev1", "bad;id")
    assert cmd_bad[cmd_bad.index("-T") + 1] == "1"


def test_capture_serial_scrub_spaced_comm_and_logcat_rc_check(tmp_path: Path) -> None:
    from bellbird_prof.capture import _scrub_adb_stderr, run_capture

    # Spaced unbracketed COMM with home path must be scrubbed, and unknown free-text lines dropped.
    raw = (
        "=== SAMPLE t_up_ms=1000 ===\n"
        "  PID   TID PSR %CPU COMM\n"
        "22280 22470   5  0.4 worker /home/alice/secret.bin\n"
        "untrusted free text with /home/alice/leak\n"
    )
    out = sanitize_sample_output(raw)
    assert "/home/alice" not in out
    assert "untrusted free text" not in out

    # Device serial scrubbed from ADB stderr.
    scrubbed = _scrub_adb_stderr("adb: error: device 'ZX1G22ABC' not found", "ZX1G22ABC")
    assert "ZX1G22ABC" not in scrubbed

    # Mocked logcat exiting rc=1 immediately must raise RuntimeError (not silently succeed).
    fake_proc = MagicMock(spec=subprocess.Popen)
    fake_proc.poll.return_value = 1
    fake_proc.returncode = 1
    fake_proc.stderr = MagicMock()
    fake_proc.stderr.read.return_value = "logcat died"
    with patch("bellbird_prof.capture._run_adb") as mock_adb, patch(
        "bellbird_prof.capture.subprocess.Popen", return_value=fake_proc
    ), patch("bellbird_prof.capture.teardown_adb", return_value=True):
        mock_adb.side_effect = [
            ("package:io.bellbird.tts.fm\n", "", 0),  # detect pkg
            *([("val\n", "", 0)] * len(SAFE_GETPROPS)),
            ("policy0 max=2000000 cpus=0,1,2,3\n", "", 0),  # topo
            ("", "", 0),  # setprop DEBUG
            ("", "date failed", 1),  # date -> None -> -T 1
        ]
        with pytest.raises(RuntimeError, match="adb logcat exited immediately"):
            run_capture(serial="ZX1G22ABC", out_dir=str(tmp_path / "cap"), duration_s=1.0, baseline_s=0.0)


def test_sanitize_logcat_line_zero_pii() -> None:
    # Unrelated noisy/PII tag dropped completely.
    assert sanitize_logcat_line("1798041725.100 100 101 I MyApp: user=/home/alice/song.mp3 mac=aa:bb:cc:dd:ee:ff") is None
    # BellbirdPerf strips unknown keys and keeps allowlisted ones.
    perf = sanitize_logcat_line(
        "1798041725.200 100 101 I BellbirdPerf: ev=qnn_stat t_ms=1000 sg=dit0 role=pri calls=10 ovr=0 run_ms=50.0 bnd_ms=2.0 prompt=hello_secret"
    )
    assert perf is not None
    assert "ev=qnn_stat" in perf
    assert "sg=dit0" in perf
    assert "hello_secret" not in perf
    # BellbirdMusic npu_early_release converted to structured form.
    mus = sanitize_logcat_line("1798041761.711 22280 22442 I BellbirdMusic: npu_early_release role=fg elapsed_ms=36505 secret=abc")
    assert mus is not None and "npu_early_release role=fg elapsed_ms=36505" in mus and "secret" not in mus
    # AudioFlinger UNDERRUN drops free text.
    af = sanitize_logcat_line("1798041762.000 2119 2182 W AudioFlinger: UNDERRUN count=3 path=/data/user/0/secret")
    assert af is not None and "AUDIO_UNDERRUN count=3" in af and "secret" not in af
    # QNN 8003 mapping error reduced to structured marker without raw text.
    q8003 = sanitize_logcat_line(
        "1798041037.661 8375 12467 W BellbirdQnn: qnn_context_mem_handle_manager.cc:85 failed /home/bob/x: QNN error handle: 8003"
    )
    assert q8003 is not None and "code=QNN_8003" in q8003 and "/home/bob" not in q8003


def test_sanitize_sample_output_scrubs_ps_comm() -> None:
    raw = (
        "=== SAMPLE t_up_ms=1000 ===\n"
        "  PID   TID PSR %CPU COMM\n"
        "22280 22351   7 20.6 [/home/alice/bad_thread!@#]\n"
        "22280 22470   5  0.4 /data/local/tmp/exec\n"
    )
    out = sanitize_sample_output(raw)
    assert "/home/alice" not in out
    assert "/data/local/tmp" not in out
    assert "bad_thread" in out
    assert "exec" in out


def test_detect_gpu_type() -> None:
    assert detect_gpu_type("/sys/class/kgsl/kgsl-3d0/gpuclk") == "adreno"
    assert detect_gpu_type("/sys/class/devfreq/13000000.mali/cur_freq") == "mali"
    assert detect_gpu_type("") == "unknown"


def test_resolve_default_out_dir_never_uses_tmp(monkeypatch) -> None:
    monkeypatch.setenv("TMPDIR", "/tmp")
    out = resolve_default_out_dir("cap")
    assert not out.startswith("/tmp/")
    assert "mnt/data2" in out


def test_teardown_isolates_step_failures_and_respects_keep_adb() -> None:
    fake_proc = MagicMock(spec=subprocess.Popen)
    fake_proc.poll.return_value = None
    fake_proc.terminate.side_effect = OSError("boom")
    mock_res = MagicMock(returncode=1, stderr="device offline")
    with patch("bellbird_prof.capture.subprocess.run", return_value=mock_res) as mock_run:
        teardown_adb(serial="dev1", logcat_proc=fake_proc, keep_adb=False)
        calls = [c.args[0] for c in mock_run.call_args_list]
        assert ["adb", "-s", "dev1", "shell", "setprop", "log.tag.BellbirdPerf", "INFO"] in calls
        assert ["adb", "kill-server"] in calls

    with patch("bellbird_prof.capture.subprocess.run", return_value=MagicMock(returncode=0, stderr="")) as mock_run2:
        teardown_adb(serial="dev1", logcat_proc=None, keep_adb=True)
        calls2 = [c.args[0] for c in mock_run2.call_args_list]
        assert ["adb", "-s", "dev1", "shell", "setprop", "log.tag.BellbirdPerf", "INFO"] in calls2
        assert ["adb", "kill-server"] not in calls2
