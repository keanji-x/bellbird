"""Verify that every relative Markdown file link in repo docs resolves on disk."""

from __future__ import annotations

import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
LINK_RE = re.compile(r"\[[^\]]*\]\(([^)]+)\)")


def _doc_files() -> list[Path]:
    return sorted((REPO_ROOT / "docs").glob("*.md")) + [
        REPO_ROOT / "README.md",
        REPO_ROOT / "README.zh-CN.md",
        REPO_ROOT / "AGENTS.md",
    ]


def _iter_relative_links(md_path: Path) -> list[tuple[int, str]]:
    links: list[tuple[int, str]] = []
    in_fence = False
    for lineno, line in enumerate(md_path.read_text(encoding="utf-8").splitlines(), 1):
        if line.lstrip().startswith("```"):
            in_fence = not in_fence
            continue
        if in_fence:
            continue
        for match in LINK_RE.finditer(line):
            raw = match.group(1).strip()
            if raw.startswith(("http://", "https://", "mailto:", "#")):
                continue
            target = raw.split("#", 1)[0].strip()
            if target:
                links.append((lineno, target))
    return links


def test_all_doc_relative_links_exist() -> None:
    broken: list[str] = []
    for md_path in _doc_files():
        assert md_path.is_file(), f"Expected doc file missing: {md_path}"
        rel_md = md_path.relative_to(REPO_ROOT)
        for lineno, target in _iter_relative_links(md_path):
            resolved = (md_path.parent / target).resolve()
            if not resolved.exists():
                broken.append(f"{rel_md}:{lineno} -> {target}")
    assert not broken, "Broken relative Markdown links:\n" + "\n".join(broken)
