"""Backwards-compatible re-export of `bench_tools.linux_bench` for `scripts/linux.py`."""

from __future__ import annotations

from bench_tools.linux_bench import (
    ALL_CASES,
    CASE_LABELS,
    _run_once,
    add_bench_parser,
    cmd_bench,
)

__all__ = (
    "ALL_CASES",
    "CASE_LABELS",
    "_run_once",
    "add_bench_parser",
    "cmd_bench",
)
