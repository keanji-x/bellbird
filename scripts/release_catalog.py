"""Generate the public download catalog and both README tables (Python 3.11+)."""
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


def refresh(assets):
    """Only copy public metadata from explicitly selected stable releases."""
    releases = {}
    for asset in assets.values():
        tag = asset["tag"]
        if tag not in releases:
            release = json.loads(subprocess.check_output(
                ["gh", "api", f"repos/{REPO}/releases/tags/{tag}"]
            ))
            if release["draft"] or release["prerelease"] or release["tag_name"] != tag:
                raise ValueError(f"Not a public stable release: {tag}")
            releases[tag] = {a["name"]: a for a in release["assets"] if a["state"] == "uploaded"}
        files = releases[tag]
        apk = files[asset["file"]]
        if checksum(asset) not in files:
            raise ValueError(f"Missing checksum for {tag}")
        asset.update(bytes=apk["size"], sha256=apk["digest"].removeprefix("sha256:"))


def checksum(asset):
    return asset["file"] + ".sha256" if asset["tag"].startswith("detect-") else "SHA256SUMS.txt"


def package(key, asset):
    tag, name = asset["tag"], asset["file"]
    kind = key.split("_")[0]
    tags = {"core": r"v\d+\.\d+\.\d+", "model": r"model-v\d+", "detect": r"detect-v\d+\.\d+\.\d+"}
    if not re.fullmatch(tags[kind], tag) or not re.fullmatch(r"[\w.-]+\.apk", name):
        raise ValueError(f"Invalid release: {key}")
    size = asset["bytes"]
    if type(size) is not int or size <= 0 or not re.fullmatch("[a-f0-9]{64}", asset["sha256"]):
        raise ValueError(f"Invalid metadata: {key}")
    url = f"{BASE}/download/{tag}/"
    return dict(id=key, kind=kind, status="available", version=tag, fileName=name,
                size=f"{size / 2**30:.2f} GiB" if size >= 2**30 else f"{size / 2**20:.2f} MiB",
                sha256=asset["sha256"], downloadUrl=url + name, sha256Url=url + checksum(asset),
                releaseUrl=f"{BASE}/tag/{tag}", )


def catalog(data):
    registry = tomllib.loads((ROOT / "crates/voice-hal/soc_registry.toml").read_text())
    socs = {s["id"]: s for s in registry["soc"]}
    assets = {k: package(k, v) for k, v in data["assets"].items()}
    chips = {}
    used = {"detect"}
    for row in data["devices"]:
        soc = socs[row["soc"]]
        group = [soc] + [socs[key] for key in row.get("also", [])]
        arch = soc["hexagon_arch"]
        if any(s["hexagon_arch"] != arch or not arch for s in group[1:]):
            raise ValueError("A download route cannot span different targets")
        key = f"v{arch}" if arch else soc["id"]
        if key in chips:
            raise ValueError(f"Duplicate download route: {key}")
        core, model = row.get("core"), row.get("model")
        if core is not None or model is not None:
            if (any(s["status"] == "detect_only" or s["vendor"] != "qualcomm" for s in group)
                    or core != "core_qcom" or model != f"model_{key}"
                    or not assets[model]["fileName"].endswith(f"-{key}.apk")
                    or assets[core]["fileName"] != f"bellbird-{assets[core]['version']}-qcom-arm64.apk"
                    or not assets[model]["fileName"].startswith(f"bellbird-{assets[model]['version']}-")):
                raise ValueError(f"Mismatched release for {key}")
            used.update([core, model])
        chips[key] = dict(
            name=" / ".join(s["marketing_name"] for s in group),
            models=[token for s in group for token in s["model_tokens"]],
            core=core, model=model, record=row["record"],
        )
    if used != set(assets) or assets["detect"]["fileName"] != "Bellbird-Detect.apk":
        raise ValueError("Unreferenced or missing release")
    return dict(assets=assets, chips=chips)


def table(public, lang):
    zh = lang == "zh"
    core = public["assets"]["core_qcom"]
    guide = f"[{'安装指南' if zh else 'Install guide'}]({GUIDE}?lang={lang})"
    app = f"[{'下载高通主程序' if zh else 'Download Qualcomm Core'} · {core['size']}]({core['downloadUrl']})"
    intro = (f"首次安装先{app}，再下载对应的模型包。{guide}" if zh else
             f"{app} first, then get the matching model pack. {guide}")
    lines = [intro, "", "| 芯片 | 真机记录 | 模型包 |" if zh else
             "| Chipset | Device history | Model pack |", "|---|---|---|"]
    for chip in public["chips"].values():
        label = chip["name"] + " (" + " / ".join(chip["models"]) + ")"
        action = "未发布" if zh else "Not released"
        if chip["model"]:
            asset = public["assets"][chip["model"]]
            version = asset["version"].removeprefix("model-")
            action = f"[↓ {version} · {asset['size']}]({asset['downloadUrl']})"
        lines.append(f"| {label} | {chip['record'][lang]} | {action} |")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Fail on stale generated content")
    parser.add_argument("--refresh", action="store_true", help="Read public asset metadata via gh")
    args = parser.parse_args()
    data = json.loads(MANIFEST.read_text())
    if args.refresh:
        refresh(data["assets"])
    public = catalog(data)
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


if __name__ == "__main__":
    main()
