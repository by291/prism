"""Structured JSON benchmark baseline persistence and side-by-side comparison.

Modeled on `rix/scripts/run/bench.py`: saves schema-versioned benchmark results
into `build/bench-baselines/<name>.json` (or an explicit path), rejects
non-finite JSON constants (`NaN`/`Infinity`) on load, validates suite/arch
compatibility, and renders aligned `Baseline | Current | Delta` comparison tables.
"""

from __future__ import annotations

import json
import math
import platform
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from linux_tools.env import REPO_ROOT

__all__ = (
    "BenchError",
    "DEFAULT_BASELINES_DIR",
    "SCHEMA_VERSION",
    "build_payload",
    "format_comparison_table",
    "load_baseline",
    "resolve_baseline_path",
    "save_baseline",
    "validate_payload",
)

SCHEMA_VERSION = 1
DEFAULT_BASELINES_DIR = REPO_ROOT / "build" / "bench-baselines"


class BenchError(RuntimeError):
    """Raised when benchmark execution, JSON serialization, or baseline comparison fails."""


def _reject_non_finite(token: str) -> Any:
    raise BenchError(f"Invalid non-finite JSON numeric constant: {token!r}")


def _detect_git_rev() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=REPO_ROOT,
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return out or "unknown"
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def resolve_baseline_path(
    spec: str, *, base_dir: Path = DEFAULT_BASELINES_DIR
) -> Path:
    """Resolve bare baseline names to `build/bench-baselines/<name>.json` or keep paths."""
    raw = spec.strip()
    if not raw:
        raise BenchError("Baseline name/path cannot be empty")
    if "/" in raw or "\\" in raw or raw.endswith(".json"):
        return Path(raw).expanduser()
    return base_dir / f"{raw}.json"


def build_payload(
    *,
    suite: str,
    arch: str,
    exec_mode: str,
    cases: list[dict[str, Any]],
) -> dict[str, Any]:
    """Assemble a schema-v1 benchmark payload suitable for saving and comparison."""
    payload: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "suite": suite,
        "arch": arch,
        "exec_mode": exec_mode,
        "host": {
            "system": platform.system(),
            "machine": platform.machine(),
        },
        "git_rev": _detect_git_rev(),
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "cases": cases,
    }
    return validate_payload(payload, source="current run")


def validate_payload(data: Any, *, source: str) -> dict[str, Any]:
    """Validate schema v1 invariants and finite numeric metrics on `data`."""
    if not isinstance(data, dict):
        raise BenchError(f"{source}: JSON root must be an object")
    if data.get("schema_version") != SCHEMA_VERSION:
        raise BenchError(
            f"{source}: unsupported schema_version {data.get('schema_version')!r} "
            f"(expected {SCHEMA_VERSION})"
        )
    for req_str in ("suite", "arch", "exec_mode"):
        if not isinstance(data.get(req_str), str) or not data[req_str]:
            raise BenchError(f"{source}: missing required string field {req_str!r}")

    cases = data.get("cases")
    if not isinstance(cases, list) or not cases:
        raise BenchError(f"{source}: 'cases' must be a non-empty list")

    for entry in cases:
        if not isinstance(entry, dict):
            raise BenchError(f"{source}: each case entry must be an object")
        for key in ("name", "label", "unit", "higher_is_better", "prism_sec"):
            if key not in entry:
                raise BenchError(f"{source}: case entry missing required field {key!r}")
        val = entry["prism_sec"]
        if not isinstance(val, (int, float)) or isinstance(val, bool) or not math.isfinite(val):
            raise BenchError(
                f"{source}: case {entry['name']!r} has non-finite prism_sec={val!r}"
            )
    return data


def save_baseline(
    payload: dict[str, Any],
    spec: str,
    *,
    base_dir: Path = DEFAULT_BASELINES_DIR,
) -> Path:
    """Atomically write validated benchmark `payload` to JSON baseline path."""
    validated = validate_payload(payload, source="save_baseline")
    dest = resolve_baseline_path(spec, base_dir=base_dir)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(f"{dest.name}.tmp")
    tmp.write_text(
        json.dumps(validated, indent=2, sort_keys=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    tmp.replace(dest)
    return dest


def load_baseline(
    spec: str,
    *,
    base_dir: Path = DEFAULT_BASELINES_DIR,
    expect_suite: str | None = None,
    expect_arch: str | None = None,
) -> dict[str, Any]:
    """Load and validate a saved JSON baseline file."""
    path = resolve_baseline_path(spec, base_dir=base_dir)
    if not path.is_file():
        raise BenchError(f"Baseline file not found: {path}")
    try:
        raw = json.loads(
            path.read_text(encoding="utf-8"),
            parse_constant=_reject_non_finite,
        )
    except json.JSONDecodeError as exc:
        raise BenchError(f"Invalid JSON in baseline {path}: {exc}") from exc

    data = validate_payload(raw, source=str(path))
    if expect_suite is not None and data["suite"] != expect_suite:
        raise BenchError(
            f"Baseline {path} suite={data['suite']!r} does not match current suite={expect_suite!r}"
        )
    if expect_arch is not None and data["arch"] != expect_arch:
        raise BenchError(
            f"Baseline {path} arch={data['arch']!r} does not match current arch={expect_arch!r}"
        )
    return data


def format_comparison_table(
    current: dict[str, Any],
    baseline: dict[str, Any],
) -> str:
    """Render an aligned side-by-side baseline comparison table."""
    base_by_name = {c["name"]: c for c in baseline["cases"]}
    lines = [
        "",
        (
            f"Baseline comparison ({current['suite']}, {current['arch']}, "
            f"base={baseline.get('git_rev', '?')}/{baseline['exec_mode']} -> "
            f"curr={current.get('git_rev', '?')}/{current['exec_mode']}):"
        ),
        "-" * 86,
        f"{'Workload':<30} | {'Baseline':>14} | {'Current':>14} | {'Delta':>18}",
        "-" * 86,
    ]

    for case in current["cases"]:
        label = str(case["label"])
        curr_val = float(case["prism_sec"])
        unit = str(case.get("unit", "s"))
        higher_is_better = bool(case.get("higher_is_better", False))
        base_entry = base_by_name.get(case["name"])
        if base_entry is None:
            lines.append(
                f"{label:<30} | {'(new)':>14} | {curr_val:>13.3f}{unit} | {'-':>18}"
            )
            continue

        base_val = float(base_entry["prism_sec"])
        if base_val > 0:
            pct = ((curr_val - base_val) / base_val) * 100.0
            improved = (pct > 0) if higher_is_better else (pct < 0)
            tag = "faster" if improved else ("slower" if pct != 0 else "same")
            delta_str = f"{pct:+.1f}% ({tag})"
        else:
            delta_str = "n/a"

        lines.append(
            f"{label:<30} | {base_val:>13.3f}{unit} | {curr_val:>13.3f}{unit} | {delta_str:>18}"
        )

    lines.append("-" * 86)
    return "\n".join(lines)
