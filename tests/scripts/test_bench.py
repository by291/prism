"""Unit tests for `scripts/bench.py` and `scripts/bench_tools/`."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import bench  # noqa: E402
import linux  # noqa: E402
from bench_tools import baremetal_bench, baseline, linux_bench  # noqa: E402
from linux_tools import env  # noqa: E402


class TestBenchBaseline(unittest.TestCase):
    """Verify schema-v1 JSON baseline persistence, validation, and comparison."""

    def test_save_load_and_compare_table(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            base_dir = Path(td)
            base_payload = baseline.build_payload(
                suite="linux",
                arch="aarch64",
                exec_mode="hvf",
                cases=[
                    {
                        "name": "boot1",
                        "label": "Linux cold boot (--smp 1)",
                        "unit": "s",
                        "higher_is_better": False,
                        "prism_sec": 1.000,
                    },
                    {
                        "name": "sha256",
                        "label": "sha256sum 64 MiB",
                        "unit": "s",
                        "higher_is_better": False,
                        "prism_sec": 2.000,
                    },
                ],
            )
            saved = baseline.save_baseline(base_payload, "v0.2.0", base_dir=base_dir)
            self.assertEqual(saved, base_dir / "v0.2.0.json")

            loaded = baseline.load_baseline(
                "v0.2.0",
                base_dir=base_dir,
                expect_suite="linux",
                expect_arch="aarch64",
            )
            self.assertEqual(loaded["schema_version"], 1)
            self.assertEqual(len(loaded["cases"]), 2)

            curr_payload = baseline.build_payload(
                suite="linux",
                arch="aarch64",
                exec_mode="hvf",
                cases=[
                    {
                        "name": "boot1",
                        "label": "Linux cold boot (--smp 1)",
                        "unit": "s",
                        "higher_is_better": False,
                        "prism_sec": 0.900,
                    },
                    {
                        "name": "sha256",
                        "label": "sha256sum 64 MiB",
                        "unit": "s",
                        "higher_is_better": False,
                        "prism_sec": 2.200,
                    },
                    {
                        "name": "forkexec",
                        "label": "200x /bin/true",
                        "unit": "s",
                        "higher_is_better": False,
                        "prism_sec": 0.500,
                    },
                ],
            )
            table = baseline.format_comparison_table(curr_payload, loaded)
            self.assertIn("-10.0% (faster)", table)
            self.assertIn("+10.0% (slower)", table)
            self.assertIn("(new)", table)

    def test_load_baseline_rejects_nan_and_suite_or_arch_mismatch(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            base_dir = Path(td)
            bad_nan = base_dir / "nan.json"
            bad_nan.write_text(
                '{"schema_version": 1, "suite": "linux", "arch": "x86_64", '
                '"exec_mode": "jit", "cases": [{"name": "boot1", "label": "b", '
                '"unit": "s", "higher_is_better": false, "prism_sec": NaN}]}',
                encoding="utf-8",
            )
            with self.assertRaises(baseline.BenchError):
                baseline.load_baseline(str(bad_nan))

            valid_path = base_dir / "ok.json"
            valid_path.write_text(
                json.dumps(
                    {
                        "schema_version": 1,
                        "suite": "compute",
                        "arch": "riscv64",
                        "exec_mode": "jit",
                        "cases": [
                            {
                                "name": "compute",
                                "label": "compute",
                                "unit": "s",
                                "higher_is_better": False,
                                "prism_sec": 1.23,
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )
            with self.assertRaises(baseline.BenchError):
                baseline.load_baseline(str(valid_path), expect_suite="linux")
            with self.assertRaises(baseline.BenchError):
                baseline.load_baseline(str(valid_path), expect_arch="x86_64")


class TestBenchCliAndBaremetal(unittest.TestCase):
    """Verify `scripts/bench.py` CLI parsing, xv6 MMIO flags, workloads, and stats."""

    def test_bench_workloads_migrated_under_scripts(self) -> None:
        for name in ("compute_bench.c", "start.S", "link.ld"):
            self.assertTrue((baremetal_bench.WORKLOADS_DIR / name).is_file())

    def test_build_prism_xv6_cmd_always_sets_mmio_and_arch(self) -> None:
        cmd = baremetal_bench.build_prism_xv6_cmd(
            Path("/bin/prism"),
            Path("/xv6/kernel/kernel"),
            Path("/tmp/fs.img"),
            smp=3,
            inline_stats=True,
        )
        self.assertEqual(cmd[cmd.index("--arch") + 1], "riscv64")
        self.assertEqual(cmd[cmd.index("--virtio-transport") + 1], "mmio")
        self.assertEqual(cmd[cmd.index("--smp") + 1], "3")
        self.assertIn("--stats", cmd)
        self.assertIn("--inline-stats", cmd)

    def test_bench_cli_subcommands_and_linux_compat_alias(self) -> None:
        parser = bench.build_parser()

        a_linux = parser.parse_args(
            [
                "linux",
                "--arch",
                "arm64",
                "--exec",
                "auto",
                "--runs",
                "2",
                "--only",
                "boot1,sha256",
                "--save",
                "base1",
                "--compare",
                "base0",
            ]
        )
        self.assertEqual(a_linux.suite, "linux")
        self.assertEqual(a_linux.arch, "aarch64")
        self.assertEqual(a_linux.exec_mode, "auto")
        self.assertEqual(a_linux.save, "base1")
        self.assertEqual(a_linux.compare, "base0")
        self.assertIs(a_linux.handler, linux_bench.cmd_bench)

        a_compute = parser.parse_args(["compute", "--runs", "3", "--prism-only"])
        self.assertEqual(a_compute.suite, "compute")
        self.assertEqual(a_compute.runs, 3)
        self.assertTrue(a_compute.prism_only)

        a_xv6 = parser.parse_args(["xv6", "--workload", "boot", "--smp", "3"])
        self.assertEqual(a_xv6.suite, "xv6")
        self.assertEqual(a_xv6.workload, "boot")
        self.assertEqual(a_xv6.smp, 3)

        a_elf = parser.parse_args(["elf", "foo.elf", "--arch", "amd64"])
        self.assertEqual(a_elf.suite, "elf")
        self.assertEqual(a_elf.arch, "x86_64")
        self.assertEqual(a_elf.elf, Path("foo.elf"))

        # `scripts/linux.py bench` remains a backwards-compatible forwarding alias.
        l_args = linux.build_parser().parse_args(
            ["bench", "--arch", "x86_64", "--save", "x86base", "--prism-only"]
        )
        self.assertEqual(l_args.arch, "x86_64")
        self.assertEqual(l_args.save, "x86base")
        self.assertIs(l_args.handler, linux_bench.cmd_bench)

    def test_parse_prism_stats_handles_jit_and_hypervisor_headers(self) -> None:
        jit_stderr = (
            "--- prism stats ---\n"
            "guest_insns=1500000000\n"
            "wall_sec=0.950\n"
            "mips=1578.95\n"
            "tbs_compiled=123\n"
            "tlb_hits=900\n"
            "tlb_misses=100\n"
            "direct_chains_installed=42\n"
        )
        parsed = env.parse_prism_stats(jit_stderr)
        self.assertEqual(parsed["guest_insns"], 1_500_000_000)
        self.assertEqual(parsed["direct_chains_installed"], 42)
        self.assertAlmostEqual(float(parsed["tlb_hit_rate"]), 0.9)

        kvm_stderr = "--- prism stats (kvm) ---\nwall_sec=0.412\nvm_exits=4200\n"
        parsed_kvm = env.parse_prism_stats(kvm_stderr)
        self.assertEqual(parsed_kvm["vm_exits"], 4200)
        self.assertAlmostEqual(float(parsed_kvm["wall_sec"]), 0.412)


if __name__ == "__main__":
    unittest.main()
