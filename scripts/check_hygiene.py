#!/usr/bin/env python3
"""Repository documentation, release-version, and C++ size hygiene checker.

Hard `--strict` gates (default behavior):
  1. Relative Markdown links across `README.md`, `docs/*.md`, and
     `tests/system/README.md` resolve to existing files in the repository.
  2. Release version metadata stays synchronized across `CMakeLists.txt`
     (`project(prism VERSION X.Y.Z)`), `vcpkg.json` (`"version"`), and the
     `README.md` top heading.
  3. Temporary archive directory `docs/superpowers/` is absent.

Soft advisory metric (reported for visibility; NEVER causes `--strict` to fail):
  - Production C++ sources under `src/` exceeding `OVERSIZED_LOC_THRESHOLD`
    (`1200` LOC).
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
OVERSIZED_LOC_THRESHOLD = 1200
SOURCE_EXTENSIONS = frozenset({".hpp", ".cpp"})

_CMAKE_VERSION_RE = re.compile(
    r"project\s*\(\s*prism\b[^)]*\bVERSION\s+([0-9]+\.[0-9]+\.[0-9]+)"
)
_MD_LINK_RE = re.compile(r"!?\[[^\]]*\]\(([^)]+)\)")
_FENCE_RE = re.compile(r"^\s*(`{3,}|~{3,})")
_INLINE_CODE_RE = re.compile(r"`[^`]*`")
_SKIP_SCHEMES = ("http://", "https://", "mailto:", "file://", "vnc://")


@dataclass
class HygieneReport:
    """Aggregated hygiene scan results for the repository."""

    docs_scanned: int = 0
    links_checked: int = 0
    cpp_files_scanned: int = 0
    cmake_version: str = ""
    vcpkg_version: str = ""
    broken_links: list[str] = field(default_factory=list)
    version_errors: list[str] = field(default_factory=list)
    archive_errors: list[str] = field(default_factory=list)
    oversized_files: dict[str, int] = field(default_factory=dict)


def collect_doc_files(repo_root: Path) -> list[Path]:
    """Collect permanent Markdown documentation files under `repo_root`."""
    candidates: list[Path] = []
    for rel in ("README.md", "tests/system/README.md"):
        path = repo_root / rel
        if path.is_file():
            candidates.append(path)
    docs_dir = repo_root / "docs"
    if docs_dir.is_dir():
        candidates.extend(sorted(docs_dir.rglob("*.md")))
    return sorted(dict.fromkeys(candidates))


def extract_relative_md_links(markdown_text: str) -> list[tuple[int, str]]:
    """Return `(line_no, target)` for relative Markdown links outside code blocks."""
    links: list[tuple[int, str]] = []
    in_fence = False
    fence_char = ""
    fence_len = 0

    for line_no, raw_line in enumerate(markdown_text.splitlines(), 1):
        fence_match = _FENCE_RE.match(raw_line)
        if fence_match:
            marker = fence_match.group(1)
            if not in_fence:
                in_fence = True
                fence_char = marker[0]
                fence_len = len(marker)
            elif marker[0] == fence_char and len(marker) >= fence_len:
                in_fence = False
            continue
        if in_fence:
            continue

        scrubbed = _INLINE_CODE_RE.sub("", raw_line)
        for match in _MD_LINK_RE.finditer(scrubbed):
            raw_target = match.group(1).strip()
            if not raw_target or raw_target.startswith("#"):
                continue
            if raw_target.startswith("<") and raw_target.endswith(">"):
                raw_target = raw_target[1:-1].strip()
            # Drop optional Markdown link title (`path "title"`).
            target = raw_target.split()[0]
            if target.startswith(_SKIP_SCHEMES) or target.startswith("#"):
                continue
            links.append((line_no, target))

    return links


def check_version_consistency(repo_root: Path, report: HygieneReport) -> None:
    """Verify `CMakeLists.txt`, `vcpkg.json`, and `README.md` agree on release version."""
    cmake_path = repo_root / "CMakeLists.txt"
    vcpkg_path = repo_root / "vcpkg.json"
    readme_path = repo_root / "README.md"

    if not cmake_path.is_file():
        report.version_errors.append("CMakeLists.txt not found")
        return
    cmake_match = _CMAKE_VERSION_RE.search(cmake_path.read_text(encoding="utf-8"))
    if not cmake_match:
        report.version_errors.append(
            "CMakeLists.txt: could not parse project(prism VERSION X.Y.Z)"
        )
        return
    report.cmake_version = cmake_match.group(1)

    if vcpkg_path.is_file():
        try:
            vcpkg_data = json.loads(vcpkg_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            report.version_errors.append(f"vcpkg.json: invalid JSON ({exc})")
            return
        report.vcpkg_version = str(vcpkg_data.get("version", ""))
        if report.vcpkg_version != report.cmake_version:
            report.version_errors.append(
                f"vcpkg.json version ({report.vcpkg_version!r}) != "
                f"CMakeLists.txt version ({report.cmake_version!r})"
            )

    if readme_path.is_file():
        first_line = readme_path.read_text(encoding="utf-8").splitlines()[0:1]
        heading = first_line[0] if first_line else ""
        if report.cmake_version not in heading:
            report.version_errors.append(
                f"README.md heading ({heading!r}) does not contain "
                f"release version {report.cmake_version!r}"
            )


def scan_repo(repo_root: Path = REPO_ROOT) -> HygieneReport:
    """Run all repository hygiene checks against `repo_root`."""
    root = repo_root.resolve()
    report = HygieneReport()

    # 1. Version metadata consistency.
    check_version_consistency(root, report)

    # 2. Ensure deleted temporary archive directory has not reappeared.
    superpowers_dir = root / "docs" / "superpowers"
    if superpowers_dir.exists():
        report.archive_errors.append(
            "docs/superpowers/ exists; keep permanent documentation directly under docs/"
        )

    # 3. Relative Markdown links across permanent documentation.
    for doc_path in collect_doc_files(root):
        report.docs_scanned += 1
        rel_doc = doc_path.relative_to(root).as_posix()
        text = doc_path.read_text(encoding="utf-8")
        for line_no, target in extract_relative_md_links(text):
            report.links_checked += 1
            path_part = target.split("#", 1)[0].split("?", 1)[0]
            if not path_part:
                continue
            resolved = (doc_path.parent / path_part).resolve()
            if not resolved.exists():
                report.broken_links.append(
                    f"{rel_doc}:{line_no}: broken relative link '{target}'"
                )

    # 4. Soft advisory scan of production C++ file lengths under `src/`.
    src_dir = root / "src"
    if src_dir.is_dir():
        for cpp_file in sorted(src_dir.rglob("*")):
            if not cpp_file.is_file() or cpp_file.suffix not in SOURCE_EXTENSIONS:
                continue
            report.cpp_files_scanned += 1
            loc = len(cpp_file.read_text(encoding="utf-8").splitlines())
            if loc > OVERSIZED_LOC_THRESHOLD:
                report.oversized_files[cpp_file.relative_to(root).as_posix()] = loc

    return report


def evaluate_strict(report: HygieneReport) -> tuple[bool, list[str]]:
    """Return `(passed, failure_messages)` for hard hygiene gates."""
    failures: list[str] = []
    failures.extend(report.version_errors)
    failures.extend(report.archive_errors)
    failures.extend(report.broken_links)
    return len(failures) == 0, failures


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Enforce hard hygiene gates (default behavior).",
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=REPO_ROOT,
        help="Repository root directory (default: auto-detected).",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Print advisory list of oversized production C++ files.",
    )
    args = parser.parse_args(argv)

    report = scan_repo(args.repo_root)
    passed, failures = evaluate_strict(report)

    if not passed:
        print(
            f"[check-hygiene] FAIL: {len(failures)} hygiene violation(s):",
            file=sys.stderr,
        )
        for msg in failures:
            print(f"  - {msg}", file=sys.stderr)
        return 1

    print(
        f"[check-hygiene] PASS: version={report.cmake_version}, "
        f"docs={report.docs_scanned} ({report.links_checked} relative links OK), "
        f"oversized_cpp(>{OVERSIZED_LOC_THRESHOLD} LOC)={len(report.oversized_files)} "
        f"({report.cpp_files_scanned} src files scanned)."
    )
    if args.verbose and report.oversized_files:
        for rel, loc in report.oversized_files.items():
            print(f"  advisory: {rel} ({loc} LOC)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
