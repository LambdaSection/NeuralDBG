"""Documentation consistency checks (Kuro Rule R131).

Verifies that public documentation is truthful and kept up to date:
- relative links and images in README.md and docs/README.md exist;
- public docs never link private/ignored files;
- pyproject version, package version and CHANGELOG entry agree;
- CHANGELOG has an [Unreleased] section for progressive updates.
"""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]

LINK_RE = re.compile(r"!?\[[^\]]*\]\(([^)\s]+)(?:\s+\"[^\"]*\")?\)")


def _relative_links(path: Path) -> list[str]:
    text = path.read_text(encoding="utf-8")
    links: list[str] = []
    for match in LINK_RE.finditer(text):
        target = match.group(1).strip()
        if target.startswith(("http://", "https://", "mailto:", "#")):
            continue
        target = target.split("#", 1)[0]
        if target:
            links.append(target)
    return links


def _tracked_files() -> set[str] | None:
    try:
        result = subprocess.run(
            ["git", "ls-files"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return {line.strip().replace("\\", "/") for line in result.stdout.splitlines()}


def _ignored_files() -> set[str]:
    try:
        result = subprocess.run(
            ["git", "ls-files", "--others", "--ignored", "--exclude-standard"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return set()
    return {line.strip().replace("\\", "/") for line in result.stdout.splitlines()}


DOCS = [
    "README.md",
    "docs/README.md",
    "docs/ONBOARDING.md",
    "docs/STRUCTURE.md",
    "docs/ecosystem.md",
    "benchmarks/README.md",
    "research/README.md",
]


@pytest.mark.parametrize("doc", DOCS)
def test_relative_links_exist(doc: str) -> None:
    path = REPO_ROOT / doc
    assert path.exists(), f"{doc} is missing"
    missing = []
    for link in _relative_links(path):
        resolved = (path.parent / link).resolve()
        if not resolved.exists():
            missing.append(link)
    assert not missing, f"Broken relative links in {doc}: {missing}"


@pytest.mark.parametrize("doc", DOCS)
def test_public_docs_point_to_tracked_files_only(doc: str) -> None:
    tracked = _tracked_files()
    if tracked is None:
        pytest.skip("git is not available")
        tracked = set()
    ignored = _ignored_files()
    path = REPO_ROOT / doc
    bad = []
    for link in _relative_links(path):
        resolved = (path.parent / link).resolve()
        try:
            rel = resolved.relative_to(REPO_ROOT).as_posix()
        except ValueError:
            continue
        if resolved.is_dir():
            is_tracked = any(t.startswith(rel.rstrip("/") + "/") for t in tracked)
        else:
            is_tracked = rel in tracked
        if rel in ignored or not is_tracked:
            bad.append(link)
    assert not bad, f"{doc} links files that are not tracked: {bad}"


def test_version_consistency() -> None:
    pyproject = (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    match = re.search(r'^version\s*=\s*"([^"]+)"', pyproject, flags=re.MULTILINE)
    assert match, "version not found in pyproject.toml"
    version = match.group(1)

    init = (REPO_ROOT / "neuraldbg" / "__init__.py").read_text(encoding="utf-8")
    init_match = re.search(r'^__version__\s*=\s*"([^"]+)"', init, flags=re.MULTILINE)
    assert init_match, "__version__ not found in neuraldbg/__init__.py"
    assert (
        init_match.group(1) == version
    ), f"Version mismatch: pyproject={version} vs __version__={init_match.group(1)}"

    changelog = (REPO_ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
    assert (
        f"## [{version}]" in changelog
    ), f"CHANGELOG.md has no '## [{version}]' section for the current version"


def test_changelog_has_unreleased_section() -> None:
    changelog = (REPO_ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
    assert (
        "## [Unreleased]" in changelog
    ), "CHANGELOG.md must keep an [Unreleased] section for progressive updates"


def test_readme_has_no_placeholders() -> None:
    readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    for placeholder in ("TODO", "TBD", "FIXME"):
        assert (
            placeholder not in readme
        ), f"README.md contains placeholder {placeholder}"
