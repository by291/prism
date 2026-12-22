#!/usr/bin/env python3
"""Unified benchmark CLI for prism (`linux`, `compute`, `xv6`, `elf`).

Consolidates all performance suites (Linux 6.12 across all 3 architectures,
freestanding RV64 `compute_bench.c`, `xv6-riscv`, and standalone HTIF ELFs)
with shared JSON baseline saving (`--save`) and side-by-side comparison
(`--compare`).

Examples:
  ./scripts/bench.py linux --arch aarch64 --runs 3 --save v0.2.0-arm64
  ./scripts/bench.py linux --arch aarch64 --runs 3 --compare v0.2.0-arm64
  ./scripts/bench.py compute --runs 3
  ./scripts/bench.py xv6 --workload usertests-q --smp 3
  ./scripts/bench.py elf path/to/workload.elf
"""

from __future__ import annotations

import argparse

from bench_tools.baremetal_bench import (
    add_compute_parser,
    add_elf_parser,
    add_xv6_parser,
)
from bench_tools.linux_bench import add_bench_parser


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="bench.py",
        description="Run prism vs. QEMU benchmarks with JSON baseline save/compare.",
    )
    subparsers = parser.add_subparsers(dest="suite", required=True)
    add_bench_parser(subparsers, name="linux")
    add_compute_parser(subparsers)
    add_xv6_parser(subparsers)
    add_elf_parser(subparsers)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.handler(args)


if __name__ == "__main__":
    raise SystemExit(main())
