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


def phone_choices(brands, routes, chips):
    """Resolve phone names through registered SoCs, never infer from model numbers."""
    result = {}
    for brand, group in brands.items():
        icon = group["icon"]
        if not re.fullmatch(r"[a-z0-9-]+\.(png|ico|svg)", icon) or not (ROOT / "site/icons" / icon).is_file():
            raise ValueError(f"Invalid icon for {brand}")
        devices = []
        seen = set()
        for row in group["devices"]:
            arch = routes.get(row["soc"])
            if not arch or chips[arch]["unsupported"]:
                raise ValueError(f"Invalid phone route for {brand} {row['model']}")
            if row["model"] in seen or not row["source"].startswith("https://"):
                raise ValueError(f"Duplicate phone or missing source for {brand}")
            seen.add(row["model"])
            if chips[arch]["model"]:
                device = {k: v for k, v in row.items() if k not in ("source", "soc")}
                devices.append(dict(device, arch=arch))
        if devices:
            result[brand] = dict(group, devices=devices)
    return result


def catalog(data):
    registry = tomllib.loads((ROOT / "crates/voice-hal/soc_registry.toml").read_text())
    socs = {s["id"]: s for s in registry["soc"]}
    base = "archive" if "archive" in data else "stable"
    if base == "archive" and ("stable" in data or data["downloads"] != "preview"):
        raise ValueError("Archived builds cannot be selected for downloads")
    stable = channel(data[base], False)
    preview = channel(data.get("preview"), True)
    channels = {base: stable, "preview": preview}
    selected = channels.get(data["downloads"])
    if not selected:
        raise ValueError("Missing download set")
    chips = {}
    routes = {}
    for row in data["devices"]:
        soc = socs[row["soc"]]
        group = [soc] + [socs[key] for key in row.get("also", [])]
        arch = soc["hexagon_arch"]
        if any(s["hexagon_arch"] != arch or not arch for s in group[1:]):
            raise ValueError("A download route cannot span different targets")
        key = f"v{arch}" if arch else soc["id"]
        if key in chips:
            raise ValueError(f"Duplicate download route: {key}")
        for member in group:
            routes[member["id"]] = key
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
            nameZh=" / ".join("骁龙 8 至尊版" if s["marketing_name"] == "Snapdragon 8 Elite"
                               else s["marketing_name"].replace("Snapdragon", "骁龙") for s in group),
            models=[token for s in group for token in s["model_tokens"]],
            core="core_qcom" if model in selected else None,
            model=model if model in selected else None,
            unsupported=unsupported,
            verifiedDevice=verified,
            record={lang: device.get(lang, "") for lang in ("zh", "en")},
            communityReport=bool(device.get("issue")),
        )
    known = {"detect", "core_qcom"} | {"model_" + k for k in chips}
    if (stable.keys() | preview.keys()) - known:
        raise ValueError("Unreferenced model pack")
    phones = phone_choices(json.loads((ROOT / "build/phones.json").read_text()), routes, chips)
    assets = dict(selected, detect=stable["detect"])
    for key, item in assets.items():
        size = item["bytes"]
        amount = f"{size / 1e9:.2f} GB" if size >= 1e9 else f"{size / 1e6:.1f} MB"
        assets[key] = dict(item, size=amount)
    public = dict(assets=assets, chips=chips, scope=data["scope"], phones=phones,
                  unverified=data["downloads"] == "preview")
    return public, channels


def history(chip, lang):
    record = chip["record"]
    if lang:
        mark = "🟢 " if chip["verifiedDevice"] else "🟡 " if chip["communityReport"] else ""
        note = mark + record[lang]
    elif chip["verifiedDevice"]:
        note = f"{record['zh']} · 历史实测 / {record['en']} · prior test"
    elif chip["communityReport"]:
        note = f"{record['zh']} · 社区 / {record['en']} · community"
    else:
        note = " / ".join(filter(None, record.values()))
    return note


def label(chip):
    return chip["name"] + " (" + " / ".join(chip["models"]) + ")"


def table(public, lang):
    zh = lang == "zh"
    core = public["assets"]["core_qcom"]
    guide = f"[{'安装指南' if zh else 'Installation guide'} ↗]({GUIDE}?lang={lang})"
    first = "安装 Android 主程序。" if zh else "Install the Android app."
    second = "按芯片安装一个模型包。" if zh else "Install one model pack for your chipset."
    lines = [
        public["scope"][lang] + " " + guide, "",
        f"1. **{first}** [{'下载' if zh else 'Download'} {core['size']} APK]({core['downloadUrl']})",
        f"2. **{second}**", "",
        "| 芯片 | 机型记录 | 模型包 |" if zh else "| Chipset | Device history | Model pack |",
        "|---|---|---|",
    ]
    for key, chip in sorted(public["chips"].items()):
        if chip["model"]:
            asset = public["assets"][chip["model"]]
            name = chip["nameZh" if zh else "name"]
            lines.append(f"| {name} | {history(chip, lang)} | [↓ {asset['size']}]({asset['downloadUrl']}) |")
    legend = "🟢 项目实测　🟡 社区反馈" if zh else "🟢 Project test · 🟡 Community report"
    if public["unverified"]:
        legend += "　·　当前版本待验证" if zh else " · Current build awaiting device tests"
    return "\n".join([*lines, "", legend])


def render_notes(data, public, channels):
    """Keep each release paired with its own assets even when the download set changes."""
    notes = {}
    frozen = set(data.get("frozen", []))
    models = {a["version"] for packages in channels.values() for a in packages.values() if a["kind"] == "model"}
    if not frozen <= models:
        raise ValueError("Only referenced historical model tags may be frozen")
    retired = {a["version"] for a in channels.get("archive", {}).values() if a["kind"] != "detect"}
    for name, packages in channels.items():
        testing = name == "preview"
        if not packages:
            continue
        core = packages["core_qcom"]
        for tag, asset in {a["version"]: a for a in packages.values()}.items():
            if tag in frozen or tag in retired:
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
                        "请使用下方配套的主程序和模型包。覆盖安装后可能无法直接降级。"
                        " / Use the matching Core and model pack below. In-place downgrade may be unavailable.",
                        data["preview_warning"],
                    ]
                elif name == data["downloads"]:
                    lines.append(f"[安装指南 / Install guide]({GUIDE})")
                else:
                    lines.append("请配套使用下方两个安装包。 / Install the two matching APKs below.")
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
    if set(data["notes"]) != set(notes) | retired:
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
        base = "archive" if "archive" in data else "stable"
        active = {"detect": data[base]["detect"]} if base == "archive" else data[base]
        refresh(active, base == "archive", releases, data.get("frozen", []))
        refresh(data.get("preview", {}), True, releases, data.get("frozen", []))
    public, channels = catalog(data)
    notes = render_notes(data, public, channels)
    outputs = {
        MANIFEST: json.dumps(data, ensure_ascii=False, indent=2) + "\n",
        ROOT / "site/releases.js": "// Generated by scripts/release_catalog.py\nconst RELEASES = "
        + json.dumps(public, ensure_ascii=False, indent=2) + ";\n",
    }
    for lang, name in [("zh", "README.zh-CN.md"), ("en", "README.md")]:
        path = ROOT / name
        before, after = path.read_text().split(START)
        _, after = after.split(END)
        outputs[path] = before + START + "\n" + table(public, lang) + "\n" + END + after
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
