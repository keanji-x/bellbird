"""Generate download recommendations and release notes from the same catalog."""
import argparse
import json
import re
import subprocess
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "build/release-manifest.json"
REPO = "keanji-x/bellbird"
BASE = f"https://github.com/{REPO}/releases"
GUIDE = "https://keanji-x.github.io/bellbird/download.html"
START = "<!-- support:start -->"
END = "<!-- support:end -->"


def refresh(assets, preview, releases, frozen=()):
    """Read each selected public release once. Never infer pairings from Latest."""
    managed = {}
    for asset in assets.values():
        managed.setdefault(asset["tag"], set()).add(asset["file"])
    for asset in assets.values():
        tag = asset["tag"]
        if not re.fullmatch(r"[a-z0-9.-]+", tag):
            raise ValueError("Invalid release tag")
        if tag not in releases:
            releases[tag] = json.loads(subprocess.check_output(
                ["gh", "api", f"repos/{REPO}/releases/tags/{tag}"]
            ))
        release = releases[tag]
        if release["draft"] or release["prerelease"] is not preview or release["tag_name"] != tag:
            raise ValueError(f"Wrong release channel: {tag}")
        files = {a["name"]: a for a in release["assets"] if a["state"] == "uploaded"}
        if tag not in frozen and {f for f in files if f.endswith(".apk")} != managed[tag]:
            raise ValueError(f"Partial release: preserve the historical APK list for {tag}")
        apk = files[asset["file"]]
        if checksum(asset) not in files:
            raise ValueError(f"Missing checksum for {tag}")
        asset.update(bytes=apk["size"], sha256=apk["digest"].removeprefix("sha256:"))


def checksum(asset):
    return asset["file"] + ".sha256" if asset["tag"].startswith("detect-") else "SHA256SUMS.txt"


def package(key, asset, preview):
    tag, name = asset["tag"], asset["file"]
    kind = key.split("_")[0]
    tags = {"core": r"v\d+\.\d+\.\d+", "model": r"model-v\d+", "detect": r"detect-v\d+\.\d+\.\d+"}
    pattern = tags[kind] + (r"-rc\.\d+" if preview else "")
    if not re.fullmatch(pattern, tag) or not re.fullmatch(r"[\w.-]+\.apk", name):
        raise ValueError(f"Invalid release: {key}")
    size = asset["bytes"]
    if type(size) is not int or size <= 0 or not re.fullmatch("[a-f0-9]{64}", asset["sha256"]):
        raise ValueError(f"Invalid metadata: {key}")
    url = f"{BASE}/download/{tag}/"
    return dict(id=key, kind=kind, status="available", version=tag, fileName=name, bytes=size,
                size=f"{size / 2**30:.2f} GiB" if size >= 2**30 else f"{size / 2**20:.2f} MiB",
                sha256=asset["sha256"], downloadUrl=url + name, sha256Url=url + checksum(asset),
                releaseUrl=f"{BASE}/tag/{tag}")


def channel(assets, preview):
    if not assets and preview:
        return {}
    packages = {k: package(k, v, preview) for k, v in assets.items()}
    core = packages.get("core_qcom")
    if not core or core["fileName"] != f"bellbird-{core['version']}-qcom-arm64.apk":
        raise ValueError("Missing or mismatched Qualcomm Core")
    if not preview and packages.get("detect", {}).get("fileName") != "Bellbird-Detect.apk":
        raise ValueError("Missing detector")
    allowed = {"core_qcom"} if preview else {"core_qcom", "detect"}
    for key, item in packages.items():
        if key in allowed:
            continue
        arch = key.removeprefix("model_")
        prefix = re.escape(f"bellbird-{item['version']}-")
        if not re.fullmatch(r"model_v[0-9]+", key) or not re.fullmatch(
            prefix + r"[a-z0-9]+-" + arch + r"\.apk", item["fileName"]
        ):
            raise ValueError(f"Mismatched release for {key}")
    if not packages.keys() - allowed:
        raise ValueError("Missing model packs")
    return packages


def catalog(data):
    registry = tomllib.loads((ROOT / "crates/voice-hal/soc_registry.toml").read_text())
    socs = {s["id"]: s for s in registry["soc"]}
    stable = channel(data["stable"], False)
    preview = channel(data.get("preview"), True)
    chips = {}
    for row in data["devices"]:
        soc = socs[row["soc"]]
        group = [soc] + [socs[key] for key in row.get("also", [])]
        arch = soc["hexagon_arch"]
        if any(s["hexagon_arch"] != arch or not arch for s in group[1:]):
            raise ValueError("A download route cannot span different targets")
        key = f"v{arch}" if arch else soc["id"]
        if key in chips:
            raise ValueError(f"Duplicate download route: {key}")
        model = "model_" + key
        unsupported = row.get("unsupported", False)
        if type(unsupported) is not bool:
            raise ValueError(f"Invalid support flag: {key}")
        if (model in stable or model in preview) and (
            unsupported or any(s["status"] == "detect_only" or s["vendor"] != "qualcomm" for s in group)
        ):
            raise ValueError(f"Unsupported route: {key}")
        device = row.get("device", {})
        verified = device.get("verified", False)
        if type(verified) is not bool or (verified and soc["status"] != "verified"):
            raise ValueError(f"Invalid device verification: {key}")
        if device and (unsupported or not all(device.get(lang) for lang in ("zh", "en"))):
            raise ValueError(f"Invalid device record: {key}")
        chips[key] = dict(
            name=" / ".join(s["marketing_name"] for s in group),
            models=[token for s in group for token in s["model_tokens"]],
            core="core_qcom" if model in stable else None,
            model=model if model in stable else None,
            previewUrl=preview.get(model, {}).get("releaseUrl"),
            unsupported=unsupported,
            verifiedDevice=verified,
            record={lang: device.get(lang, "") for lang in ("zh", "en")},
            evidenceUrl=f"https://github.com/{REPO}/issues/{device['issue']}" if device.get("issue") else None,
        )
    known = {"detect", "core_qcom"} | {"model_" + k for k in chips}
    if (stable.keys() | preview.keys()) - known:
        raise ValueError("Unreferenced model pack")
    # Do not expose preview APKs as installable assets on the stable download page.
    return dict(assets=stable, chips=chips, scope=data["scope"]), preview


def history(chip, lang):
    record = chip["record"]
    if lang:
        note = record[lang] + (" ✓" if chip["verifiedDevice"] else "")
    elif chip["verifiedDevice"]:
        note = f"{record['zh']} · 历史实测 / {record['en']} · prior test"
    elif chip["evidenceUrl"]:
        note = f"{record['zh']} · 社区 / {record['en']} · community"
    else:
        note = " / ".join(filter(None, record.values()))
    if chip["evidenceUrl"]:
        return f"[{note}]({chip['evidenceUrl']})"
    return note


def label(chip):
    return chip["name"] + " (" + " / ".join(chip["models"]) + ")"


def download(asset):
    if not asset:
        return ""
    size = asset["bytes"]
    amount = f"{size / 1e9:.2f} GB" if size >= 1e9 else f"{size / 1e6:.2f} MB"
    version = asset["version"].removeprefix("model-")
    return f"[↓ {version} · {amount}]({asset['downloadUrl']})"


def table(public, lang, preview):
    zh = lang == "zh"
    stable = public["assets"]
    channels = [stable] + ([preview] if preview else [])
    guide = f"[{'安装指南' if zh else 'Install guide'}]({GUIDE}?lang={lang})"
    intro = ("先下载主程序，再从同一列选一个模型包。" if zh else
             "Download Core and one matching pack from the same column.")
    if preview:
        intro += "测试版可能无法直接降级。" if zh else " Preview upgrades may prevent downgrade."
    headings = ["下载", "实测机型"] if zh else ["Download", "Device history"]
    for channel, title in zip(channels, ["稳定版", "测试版"] if zh else ["Stable", "Preview"]):
        headings.append(f"[{title}]({channel['core_qcom']['releaseUrl']})")
    lines = [public["scope"][lang], "", f"{intro} {guide}", "",
             "| " + " | ".join(headings) + " |", "|" + "---|" * len(headings)]

    def add_row(title, key, record=""):
        cells = [download(channel.get(key)) for channel in channels]
        lines.append("| " + " | ".join([title, record, *cells]) + " |")

    add_row("高通主程序" if zh else "Qualcomm Core", "core_qcom")
    for key, chip in sorted(public["chips"].items()):
        if chip["model"] or chip["previewUrl"]:
            add_row(label(chip), "model_" + key, history(chip, lang))
    lines += ["", ("✓ 仅表示该机型有历史验证记录。"
                  if zh else "✓ marks a previously verified device.")]
    if preview:
        lines[-1] += "测试版均待真机验证。" if zh else " All preview builds await device testing."
    return "\n".join(lines)


def render_notes(data, public, preview):
    """Generate only the releases named in the current catalog. Never rewrite retired tags."""
    notes = {}
    frozen = set(data.get("frozen", []))
    models = {a["version"] for a in [*public["assets"].values(), *preview.values()] if a["kind"] == "model"}
    if not frozen <= models:
        raise ValueError("Only referenced historical model tags may be frozen")
    for packages, testing in ((public["assets"], False), (preview, True)):
        if not packages:
            continue
        core = packages["core_qcom"]
        for tag, asset in {a["version"]: a for a in packages.values()}.items():
            if tag in frozen:
                continue
            kind = asset["kind"]
            product = {"detect": "Detect", "core": "Core", "model": "ModelPack"}[kind]
            version = tag.removeprefix("model-").removeprefix("detect-")
            title = f"Bellbird {product} {version}"
            lines = []
            if kind == "detect":
                lines.append(f"[下载检测工具 / Download Detect · {asset['size']}]({asset['downloadUrl']})")
            else:
                if testing:
                    title += " · 待真机验证 / Unverified preview"
                    lines += [
                        "**测试版 · 待真机验证 / Preview · Not yet device-tested**",
                        "请勿与稳定版混装。覆盖安装后可能无法直接降级。"
                        " / Do not mix with stable builds. In-place downgrade may be unavailable.",
                        data["preview_warning"],
                    ]
                else:
                    lines.append(f"[安装指南 / Install guide]({GUIDE})")
                lines.append(f"**1. [下载主程序 / Download Core {core['version']} · "
                             f"{core['size']}]({core['downloadUrl']})**")
                rows = ["**2. 只选一份模型包 / Choose one matching model pack**", "",
                        "| 芯片 / Chipset | 真机记录 / Device history | ModelPack |", "|---|---|---|"]
                for key, chip in public["chips"].items():
                    model = packages.get("model_" + key)
                    if not model or (kind == "model" and model["version"] != tag):
                        continue
                    record = "待真机验证 / Untested" if testing else history(chip, None)
                    rows.append(f"| {label(chip)} | {record} | [↓ {model['version']} · "
                                f"{model['size']}]({model['downloadUrl']}) |")
                lines.append("\n".join(rows))
            lines += [data["notes"][tag], f"[SHA-256 · {product}]({asset['sha256Url']})"]
            notes[tag] = {"name": title, "body": "\n\n".join(lines)}
    if set(data["notes"]) != set(notes):
        raise ValueError("Release summaries must match managed tags")
    return notes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Fail on stale generated content")
    parser.add_argument("--refresh", action="store_true", help="Read public asset metadata via gh")
    parser.add_argument("--notes-dir", type=Path, help="Export reviewable Release titles and bodies")
    parser.add_argument("--check-live", action="store_true", help="Compare public assets, titles and bodies")
    args = parser.parse_args()
    if args.check_live:
        args.check = args.refresh = True
    data = json.loads(MANIFEST.read_text())
    releases = {}
    if args.refresh:
        refresh(data["stable"], False, releases, data.get("frozen", []))
        refresh(data.get("preview", {}), True, releases, data.get("frozen", []))
    public, preview = catalog(data)
    notes = render_notes(data, public, preview)
    outputs = {
        MANIFEST: json.dumps(data, ensure_ascii=False, indent=2) + "\n",
        ROOT / "site/releases.js": "// Generated by scripts/release_catalog.py\nconst RELEASES = "
        + json.dumps(public, ensure_ascii=False, indent=2) + ";\n",
    }
    for lang, name in [("zh", "README.zh-CN.md"), ("en", "README.md")]:
        path = ROOT / name
        before, after = path.read_text().split(START)
        _, after = after.split(END)
        outputs[path] = before + START + "\n" + table(public, lang, preview) + "\n" + END + after
    for path, content in outputs.items():
        if args.check:
            if not path.exists() or path.read_text() != content:
                raise SystemExit(f"Stale {path.name}. Run python3 scripts/release_catalog.py")
        else:
            path.write_text(content)

    if args.notes_dir:
        if args.notes_dir.exists() and {p.stem for p in args.notes_dir.glob("*.json")} - notes.keys():
            raise SystemExit("Use a clean output directory without retired notes")
        args.notes_dir.mkdir(parents=True, exist_ok=True)
        for tag, doc in notes.items():
            (args.notes_dir / f"{tag}.json").write_text(json.dumps(doc, ensure_ascii=False, indent=2) + "\n")
    if args.check_live:
        stale = [tag for tag, doc in notes.items() if any(
            releases[tag][k].strip() != v.strip() for k, v in doc.items()
        )]
        if stale:
            raise SystemExit("Release text drift: " + ", ".join(stale))


if __name__ == "__main__":
    main()
