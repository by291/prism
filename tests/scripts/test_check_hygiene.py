"""Unit tests for `scripts/check_hygiene.py`."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import check_hygiene  # noqa: E402


class TestCheckHygiene(unittest.TestCase):
    """Verify link checks, version sync, archive rejection, and advisory LOC scans."""

    def test_live_repository_passes_strict_hygiene(self) -> None:
        report = check_hygiene.scan_repo(REPO_ROOT)
        passed, failures = check_hygiene.evaluate_strict(report)
        self.assertTrue(passed, f"Unexpected hygiene failures: {failures}")
        self.assertGreater(report.docs_scanned, 10)
        self.assertGreater(report.links_checked, 40)
        self.assertEqual(report.cmake_version, report.vcpkg_version)

    def test_extract_relative_md_links_ignores_code_and_external_urls(self) -> None:
        md = (
            "See [guide](docs/usage.md#section) and [web](https://example.com).\n"
            "Ignore `[fake](missing.md)` inline code.\n"
            "```markdown\n"
            "[fenced](also_missing.md)\n"
            "```\n"
            "Anchor only [here](#top) and image ![pic](assets/a.png).\n"
        )
        links = check_hygiene.extract_relative_md_links(md)
        self.assertEqual(
            links,
            [(1, "docs/usage.md#section"), (6, "assets/a.png")],
        )

    def test_detects_broken_link_version_mismatch_and_superpowers_archive(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "CMakeLists.txt").write_text(
                "project(prism VERSION 0.2.0 LANGUAGES CXX)\n", encoding="utf-8"
            )
            (root / "vcpkg.json").write_text(
                '{"name": "prism", "version": "0.1.0"}\n', encoding="utf-8"
            )
            (root / "README.md").write_text(
                "# `prism` (`0.1.0`)\n\nSee [broken](docs/missing.md).\n",
                encoding="utf-8",
            )
            (root / "docs" / "superpowers").mkdir(parents=True)
            (root / "src").mkdir()
            (root / "src" / "big.cpp").write_text(
                "// line\n" * (check_hygiene.OVERSIZED_LOC_THRESHOLD + 5),
                encoding="utf-8",
            )

            report = check_hygiene.scan_repo(root)
            passed, failures = check_hygiene.evaluate_strict(report)
            self.assertFalse(passed)
            joined = "\n".join(failures)
            self.assertIn("vcpkg.json version", joined)
            self.assertIn("README.md heading", joined)
            self.assertIn("docs/superpowers/", joined)
            self.assertIn("docs/missing.md", joined)
            self.assertIn("src/big.cpp", report.oversized_files)

    def test_oversized_cpp_file_is_advisory_only(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "CMakeLists.txt").write_text(
                "project(prism VERSION 0.2.0 LANGUAGES CXX)\n", encoding="utf-8"
            )
            (root / "vcpkg.json").write_text(
                '{"name": "prism", "version": "0.2.0"}\n', encoding="utf-8"
            )
            (root / "README.md").write_text("# `prism` (`0.2.0`)\n", encoding="utf-8")
            (root / "src").mkdir()
            (root / "src" / "huge.cpp").write_text(
                "// line\n" * (check_hygiene.OVERSIZED_LOC_THRESHOLD + 10),
                encoding="utf-8",
            )

            report = check_hygiene.scan_repo(root)
            passed, failures = check_hygiene.evaluate_strict(report)
            self.assertTrue(passed, f"Oversized C++ file must not fail strict: {failures}")
            self.assertEqual(
                report.oversized_files,
                {"src/huge.cpp": check_hygiene.OVERSIZED_LOC_THRESHOLD + 10},
            )


if __name__ == "__main__":
    unittest.main()
