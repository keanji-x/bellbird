"""CLI entry point. Android subprocesses require explicit device mode."""

import argparse
import json
import re
import shlex
import subprocess
from pathlib import Path

from . import MODELS, QWEN, REPORTS, ROOT, VOX, corpus, report, tokenizer_diff
from . import android_live_audit as live
from .asr import MODEL, BlindASR, digest
from .audit import audit, pair, score_wav, summary_line, table
from .metrics import summarize

RATES = (1.0, 1.25, 1.5, 2.0)
REMOTE = "/data/local/tmp/bellbird-eval"


def matrix(quick=False):
    for i, case in enumerate(corpus()):
        if quick and i % 4:
            continue
        # Quick smoke test: all categories, full rate/path controls on one short case.
        detailed = not quick or case["id"] == "short_first_sentence_1"
        for speed in RATES if detailed else (1.0,):
            yield case, "vox", "stream", speed
        if detailed:
            yield case, "vox", "whole", 1.0


def voice_args(case, model, mode, rate, root, out):
    if model != "vox":
        raise ValueError(f"unsupported retired eval model: {model}")
    command = "stream-sim" if mode == "stream" else "synth"
    args = [
        command,
        "--qtts",
        str(root / VOX),
        "--speaker",
        "voxcpm_default",
        "--rate",
        str(rate),
        "--text",
        case["text"],
        "--out",
        str(out),
    ]
    if mode != "stream":
        args += ["--seed", "42"]
    return args


def parse_sim(log):
    pattern = (
        r"RTF=([\d.]+)\s*\| TTFA=([\d.]+)ms\s*\| underruns=(\d+)\s*"
        r"\| total_stall=([\d.]+)ms\s*\| max_stall=([\d.]+)ms"
    )
    m = re.search(pattern, log)
    if not m:
        raise ValueError("incomplete stream-sim statistics")
    return {
        "rtf": float(m[1]),
        "ttfa_ms": float(m[2]),
        "underruns": int(m[3]),
        "total_stall_ms": float(m[4]),
        "max_stall_ms": float(m[5]),
    }


def synthesize(args, case, model, mode, rate):
    name = f"{case['id']}_{model}_{mode}_{round(100 * rate)}"
    dest = REPORTS / args.target
    dest.mkdir(parents=True, exist_ok=True)
    wav = dest / (name + ".wav")
    print(f"{args.target} {name}", flush=True)
    if args.target == "host":
        options = voice_args(case, model, mode, rate, MODELS, wav)
        command = [str(args.cli), *options, "--repack-dir", str(dest / "repack")]
    else:
        root = Path(args.remote_dir)
        remote = root / "output.wav"
        options = voice_args(case, model, mode, rate, root, remote)
        device = [
            str(root / "voice-cli"),
            *options,
            "--repack-dir",
            str(root / "repack"),
        ]
        command = [*args.adb_cmd, "shell", shlex.join(device)]
    p = subprocess.run(
        command, check=False, capture_output=True, text=True, timeout=args.timeout
    )
    log = p.stdout + "\n" + p.stderr
    wav.with_suffix(".log").write_text(log)
    if p.returncode:
        raise RuntimeError(
            f"{name} failed, see {wav.with_suffix('.log')}\n{log[-500:]}"
        )
    if args.target == "adb":
        subprocess.run(
            [*args.adb_cmd, "pull", str(remote), str(wav)], check=True, timeout=60
        )
    return wav, parse_sim(log) if mode == "stream" else {}


def read_log(path):
    mapping = path.with_suffix(".pids.json")
    owners = (
        {int(k): v for k, v in json.loads(mapping.read_text()).items()}
        if mapping.is_file()
        else {}
    )
    return live.parse(path.read_text(errors="replace").splitlines(), owners)


def ablation(args):
    if args.target == "host" and args.cli is None:
        # Avoid silently selecting a stale pre-stream-sim workspace binary.
        build = ROOT / "tools/eval-bench/.venv/host-check"
        subprocess.run(
            [
                "cargo",
                "build",
                "--locked",
                "--release",
                "-p",
                "voice-cli",
                "--target-dir",
                str(build),
            ],
            cwd=ROOT,
            check=True,
        )
        args.cli = build / "release/voice-cli"
    quick = args.quick
    asr = BlindASR()
    playback = None
    if args.logcat:
        playback = read_log(args.logcat)
    elif args.target == "adb" and args.live_seconds:
        playback = live.capture(args.adb_cmd, args.live_seconds)
    if playback is not None:
        live.save(playback)
    rows = []
    for case, model, mode, rate in matrix(quick):
        wav, stats = synthesize(args, case, model, mode, rate)
        row = score_wav(wav, asr, case["text"])
        row.update(
            id=case["id"],
            category=case["category"],
            wav_sha256=digest(wav),
            group=model + "_" + mode,
            rate=rate,
            **stats,
        )
        rows.append(row)
    pair(rows)
    groups = {}
    for row in rows:
        groups.setdefault(f"{row['group']}@{row['rate']:.2f}", []).append(row)
    summaries = {k: summarize(g) for k, g in groups.items()}
    sim = sum(r.get("underruns", 0) for r in rows)
    log_gate = playback["gate"] if playback else "UNKNOWN"
    coverage = {w["package"] for w in playback["windows"]} if playback else set()
    failed = (
        sim > 0
        or log_gate == "FAIL"
        or any(not s["audio_gate"] for s in summaries.values())
    )
    complete = (
        not quick
        and args.target == "adb"
        and log_gate == "PASS"
        and coverage == set(live.PACKAGES)
    )
    gate = "FAIL" if failed else "PASS" if complete else "INCOMPLETE"
    lines = [
        "# 五层消融",
        "",
        f"目标 {args.target} · {'quick' if quick else 'full'} · Release Gate **{gate}**",
        "",
        f"Layer 5 模拟欠载 {sim} 次 · App 日志 {log_gate} · 覆盖 {', '.join(sorted(coverage)) or '无'}",
        "",
        "## 逐配置统计",
        "",
    ]
    for key, s in summaries.items():
        lines.append(f"- {key} · {summary_line(s)}")
    lines += ["", "## 离线音频与 Pull 时序", "", *table(rows)]
    report(
        "ablation_report",
        {
            "asr": MODEL,
            "target": args.target,
            "quick": quick,
            "rows": rows,
            "summary": summaries,
            "sim_underruns": sim,
            "playback": playback,
            "gate": gate,
        },
        lines,
    )
    print(lines[2])
    return 1 if gate == "FAIL" else 0 if gate == "PASS" else 2


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="action", required=True)
    p = sub.add_parser("tokenizer-diff")
    p.add_argument("--hf-dir", type=Path, default=tokenizer_diff.HF)
    p.add_argument("--qtts", type=Path, default=MODELS / QWEN)
    p = sub.add_parser("audit-wavs")
    p.add_argument("paths", nargs="*", type=Path)
    p.add_argument("--manifest", type=Path)
    p.add_argument("--numbers", choices=["keep", "zh", "arabic"], default="zh")
    p = sub.add_parser("ablation")
    p.add_argument("--target", choices=["host", "adb"], default="host")
    p.add_argument(
        "--cli",
        type=Path,
        help="Prebuilt host voice-cli, defaults to a local release build",
    )
    p.add_argument("--remote-dir", default=REMOTE)
    p.add_argument("--timeout", type=int, default=1800)
    size = p.add_mutually_exclusive_group()
    size.add_argument("--full", action="store_true")
    size.add_argument("--quick", action="store_true")
    p.add_argument("--logcat", type=Path)
    p.add_argument("--live-seconds", type=int, default=75)
    p.add_argument("--adb-cmd", type=shlex.split, default="adb")
    p = sub.add_parser("audit-logcat")
    p.add_argument("--adb-cmd", type=shlex.split, default="adb")
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--file", type=Path)
    source.add_argument("--live-seconds", type=int)
    args = cli.parse_args(argv)
    if args.action == "tokenizer-diff":
        result = tokenizer_diff.run(args.hf_dir, args.qtts)
        return int(result["samples"] != result["lossless"])
    if args.action == "audit-wavs":
        return audit(args)
    if args.action == "ablation":
        return ablation(args)
    result = (
        read_log(args.file)
        if args.file
        else live.capture(args.adb_cmd, args.live_seconds)
    )
    live.save(result)
    return {"PASS": 0, "FAIL": 1, "UNKNOWN": 2}[result["gate"]]


if __name__ == "__main__":
    raise SystemExit(main())
