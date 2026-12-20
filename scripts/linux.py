#!/usr/bin/env python3
"""Unified Linux guest CLI for prism (`fetch`, `run`, `bench`).

Shares per-arch profiles, OpenSBI resolution, prism/QEMU command builders,
PTY automation, and guest config templates under `scripts/linux_assets/`.

Examples:
  ./scripts/linux.py fetch --rootfs
  ./scripts/linux.py fetch --arch x86_64 --rootfs --desktop
  ./scripts/linux.py run --smp 3 --stats
  ./scripts/linux.py run --arch x86_64 --smp 4
  ./scripts/linux.py run --share ./src:src
  ./scripts/linux.py bench --runs 5 --only sha256
"""

from __future__ import annotations

import argparse

from linux_tools.bench import add_bench_parser
from linux_tools.fetch import add_fetch_parser
from linux_tools.run import add_run_parser


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="linux.py",
        description=(
            "Download, run, and benchmark Alpine RISC-V, AArch64, and x86_64 "
            "Linux guests on prism."
        ),
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    add_fetch_parser(subparsers)
    add_run_parser(subparsers)
    add_bench_parser(subparsers)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.handler(args)


if __name__ == "__main__":
    raise SystemExit(main())
