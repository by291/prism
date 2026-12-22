"""Head-to-head Linux 6.12 wall-clock benchmark suite: prism vs. QEMU."""

from __future__ import annotations

import argparse
import os
import shutil
import statistics
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

from linux_tools.env import (
    PtyRunner,
    SUPPORTED_ARCHES,
    SUPPORTED_EXEC_MODES,
    build_prism_cmd,
    build_qemu_cmd,
    default_host_arch,
    default_linux_dir,
    default_prism_bin,
    get_arch_profile,
    normalize_arch,
    resolve_bios,
    resolve_exec_mode,
)

from .baseline import (
    BenchError,
    build_payload,
    format_comparison_table,
    load_baseline,
    save_baseline,
)

__all__ = (
    "ALL_CASES",
    "CASE_LABELS",
    "add_bench_parser",
    "cmd_bench",
)

ALL_CASES = ("boot1", "boot3", "e2fsck", "sha256", "forkexec")

CASE_LABELS = {
    "boot1": "Linux cold boot (--smp 1)",
    "boot3": "Linux cold boot (--smp 3)",
    "e2fsck": "10x e2fsck + mount + umount",
    "sha256": "sha256sum 64 MiB",
    "forkexec": "200x /bin/true",
}


def _run_once(
    engine: str,
    case: str,
    *,
    prism_bin: Path,
    bios: Path | None,
    linux_dir: Path,
    arch: str = "riscv64",
    exec_mode: str = "jit",
    stats: bool = False,
) -> tuple[float, str]:
    """Run one benchmark case on a fresh ephemeral ext4 disk copy."""
    with tempfile.TemporaryDirectory(prefix="prism_bench_") as td:
        disk_copy = Path(td) / "disk.ext4"
        shutil.copyfile(linux_dir / "disk.ext4", disk_copy)
        smp = 3 if case == "boot3" else 1

        # Match hardware surface across both engines: UART console, no VirtIO-net.
        profile = get_arch_profile(arch)
        if engine == "prism":
            cmd = build_prism_cmd(
                prism_bin=prism_bin,
                bios=bios,
                kernel=linux_dir / "Image",
                initrd=linux_dir / "initramfs.cpio.gz",
                arch=arch,
                machine=profile.default_machine,
                disk=disk_copy,
                smp=smp,
                console="uart",
                exec_mode=exec_mode,
                net_mode="none",
                no_reboot=True,
                stats=stats,
            )
        else:
            cmd = build_qemu_cmd(
                bios=bios,
                kernel=linux_dir / "Image",
                initrd=linux_dir / "initramfs.cpio.gz",
                arch=arch,
                machine=profile.default_machine,
                disk=disk_copy,
                smp=smp,
                enable_net=False,
                accel=exec_mode if exec_mode in ("hvf", "kvm") else None,
            )

        t_boot0 = time.monotonic()
        with PtyRunner(cmd, capture_stderr=stats) as runner:
            pos = runner.wait_for(b"\n# ")
            t_boot1 = time.monotonic()

            if case in ("boot1", "boot3"):
                elapsed = t_boot1 - t_boot0
                runner.shutdown()
                return elapsed, runner.stderr_text

            if case == "e2fsck":
                t0 = time.monotonic()
                runner.send(
                    "i=0; while [ $i -lt 10 ]; do "
                    "e2fsck -fp /dev/vda >/dev/null && mount -t ext4 /dev/vda /mnt && umount /mnt; "
                    "i=$((i+1)); done; echo __BENCH''_DONE__"
                )
                runner.wait_for(b"\n__BENCH_DONE__\n", start_pos=pos)
            elif case == "sha256":
                runner.send(
                    "dd if=/dev/zero of=/tmp/bench64.bin bs=1048576 count=64 2>/dev/null "
                    "&& echo __PREP''_OK__"
                )
                pos = runner.wait_for(b"\n__PREP_OK__\n", start_pos=pos)
                pos = runner.wait_for(b"# ", start_pos=pos)
                t0 = time.monotonic()
                runner.send("sha256sum /tmp/bench64.bin && echo __BENCH''_DONE__")
                runner.wait_for(b"\n__BENCH_DONE__\n", start_pos=pos)
            elif case == "forkexec":
                t0 = time.monotonic()
                runner.send(
                    "i=0; while [ $i -lt 200 ]; do /bin/true; i=$((i+1)); done; "
                    "echo __BENCH''_DONE__"
                )
                runner.wait_for(b"\n__BENCH_DONE__\n", start_pos=pos)
            else:
                raise ValueError(f"unknown benchmark case: {case}")

            elapsed = time.monotonic() - t0
            runner.shutdown()
            return elapsed, runner.stderr_text


def add_bench_parser(
    subparsers: argparse._SubParsersAction, *, name: str = "bench"
) -> None:
    p = subparsers.add_parser(
        name,
        help="Run head-to-head Linux 6.12 benchmarks (prism vs. QEMU).",
    )
    p.add_argument(
        "--arch",
        type=normalize_arch,
        choices=SUPPORTED_ARCHES,
        default=None,
        help=(
            "Target guest architecture: riscv64, aarch64 (alias: arm64), or x86_64 "
            "(alias: amd64; default: host ISA)."
        ),
    )
    p.add_argument(
        "--exec",
        dest="exec_mode",
        choices=SUPPORTED_EXEC_MODES,
        default="auto",
        help=(
            "Execution backend: auto (default: host hvf/kvm when supported, else jit), "
            "jit, ir-interp, hvf, or kvm (compares vs. QEMU -accel hvf/kvm)."
        ),
    )
    p.add_argument(
        "--runs", type=int, default=3, help="Timed runs per case (default: 3)."
    )
    p.add_argument(
        "--only", default="", help=f"Comma-separated subset of: {','.join(ALL_CASES)}."
    )
    p.add_argument(
        "--prism-only", action="store_true", help="Skip QEMU baseline."
    )
    p.add_argument(
        "--stats",
        default="",
        metavar="CASE",
        help="Run one prism case with --stats and print JIT/hypervisor counters.",
    )
    p.add_argument(
        "--save",
        default="",
        metavar="NAME_OR_PATH",
        help="Save JSON benchmark baseline (bare name -> build/bench-baselines/<name>.json).",
    )
    p.add_argument(
        "--compare",
        default="",
        metavar="NAME_OR_PATH",
        help="Compare results against a saved JSON baseline.",
    )
    p.add_argument(
        "--prism-bin",
        type=Path,
        default=default_prism_bin(),
        help="Override prism binary path.",
    )
    p.add_argument(
        "--linux-dir",
        type=Path,
        default=None,
        help="Override Linux artifact directory (default: tmp/linux, tmp/linux-arm64, or tmp/linux-x86_64).",
    )
    p.add_argument(
        "--bios",
        type=Path,
        default=None,
        help="Override OpenSBI firmware binary (riscv64 only).",
    )
    p.set_defaults(handler=cmd_bench)


def cmd_bench(args: argparse.Namespace) -> int:
    arch = normalize_arch(args.arch) if args.arch is not None else default_host_arch()
    profile = get_arch_profile(arch)
    resolved_exec = resolve_exec_mode(arch, args.exec_mode)
    linux_dir = (
        args.linux_dir
        if args.linux_dir is not None
        else default_linux_dir(prefer_existing=True, arch=arch)
    )
    bios = resolve_bios(args.bios, linux_dir) if profile.needs_bios else None
    qemu_bin = profile.qemu_bin

    if args.runs < 1:
        print(f"error: --runs must be >= 1 (got {args.runs})", file=sys.stderr)
        return 2
    if not (args.prism_bin.is_file() and os.access(args.prism_bin, os.X_OK)):
        print(
            f"error: prism binary not found at '{args.prism_bin}'", file=sys.stderr
        )
        return 1
    if profile.needs_bios and (bios is None or not bios.is_file()):
        print("error: OpenSBI BIOS not found (pass --bios)", file=sys.stderr)
        return 1
    for name in ("Image", "initramfs.cpio.gz", "disk.ext4"):
        if not (linux_dir / name).is_file():
            fetch_hint = f"./scripts/linux.py fetch --arch {arch}"
            print(
                f"error: missing '{linux_dir / name}' (run {fetch_hint} first)",
                file=sys.stderr,
            )
            return 1
    if (
        not args.prism_only
        and not args.stats
        and not shutil.which(qemu_bin)
    ):
        print(
            f"error: {qemu_bin} not found in PATH (or pass --prism-only)",
            file=sys.stderr,
        )
        return 1

    baseline_data: dict[str, Any] | None = None
    if args.compare:
        try:
            baseline_data = load_baseline(
                args.compare, expect_suite="linux", expect_arch=arch
            )
        except BenchError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 1

    if args.stats:
        if args.stats not in ALL_CASES:
            print(
                f"error: unknown benchmark case '{args.stats}' (valid: {', '.join(ALL_CASES)})",
                file=sys.stderr,
            )
            return 2
        elapsed, stats_out = _run_once(
            "prism",
            args.stats,
            prism_bin=args.prism_bin,
            bios=bios,
            linux_dir=linux_dir,
            arch=arch,
            exec_mode=resolved_exec,
            stats=True,
        )
        print(
            f"=== prism --stats ({arch}, {resolved_exec}, {args.stats}): {elapsed:.3f} s ==="
        )
        print(stats_out.strip())
        return 0

    if args.only:
        cases = [c.strip() for c in args.only.split(",") if c.strip()]
        unknown = [c for c in cases if c not in ALL_CASES]
        if unknown:
            print(f"error: unknown benchmark case(s): {unknown}", file=sys.stderr)
            return 2
    else:
        cases = list(ALL_CASES)

    other = "(skipped)" if args.prism_only else (
        f"{qemu_bin} -accel {resolved_exec}"
        if resolved_exec in ("hvf", "kvm")
        else qemu_bin
    )
    print(
        f"Benchmarking ({arch}, {resolved_exec}, {args.runs}-run median): prism vs. {other}"
    )
    print("-" * 86)
    print(f"{'Workload':<30} | {'prism':>18} | {'QEMU':>18} | {'Ratio':>8}")
    print("-" * 86)

    recorded_cases: list[dict[str, Any]] = []
    for case in cases:
        p_times = [
            _run_once(
                "prism",
                case,
                prism_bin=args.prism_bin,
                bios=bios,
                linux_dir=linux_dir,
                arch=arch,
                exec_mode=resolved_exec,
            )[0]
            for _ in range(args.runs)
        ]
        p_med = statistics.median(p_times)
        p_str = f"{p_med:.3f}s ({min(p_times):.3f}-{max(p_times):.3f})"

        entry: dict[str, Any] = {
            "name": case,
            "label": CASE_LABELS[case],
            "unit": "s",
            "higher_is_better": False,
            "prism_sec": round(p_med, 6),
            "prism_min": round(min(p_times), 6),
            "prism_max": round(max(p_times), 6),
        }

        if args.prism_only:
            print(
                f"{CASE_LABELS[case]:<30} | {p_str:>18} | {'-':>18} | {'-':>8}",
                flush=True,
            )
            recorded_cases.append(entry)
            continue

        q_times = [
            _run_once(
                "qemu",
                case,
                prism_bin=args.prism_bin,
                bios=bios,
                linux_dir=linux_dir,
                arch=arch,
                exec_mode=resolved_exec,
            )[0]
            for _ in range(args.runs)
        ]
        q_med = statistics.median(q_times)
        q_str = f"{q_med:.3f}s ({min(q_times):.3f}-{max(q_times):.3f})"
        ratio = p_med / q_med if q_med > 0 else 0.0
        entry["qemu_sec"] = round(q_med, 6)
        entry["ratio"] = round(ratio, 4)
        recorded_cases.append(entry)
        print(
            f"{CASE_LABELS[case]:<30} | {p_str:>18} | {q_str:>18} | {ratio:>7.2f}x",
            flush=True,
        )

    print("-" * 86)

    if args.save or baseline_data is not None:
        payload = build_payload(
            suite="linux",
            arch=arch,
            exec_mode=resolved_exec,
            cases=recorded_cases,
        )
        if args.save:
            saved_path = save_baseline(payload, args.save)
            print(f"Saved benchmark baseline to {saved_path}")
        if baseline_data is not None:
            print(format_comparison_table(payload, baseline_data))

    return 0
