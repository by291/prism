"""Freestanding compute, xv6-riscv, and standalone HTIF ELF benchmarks."""

from __future__ import annotations

import argparse
import os
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from linux_tools.env import (
    PtyRunner,
    REPO_ROOT,
    SUPPORTED_ARCHES,
    default_prism_bin,
    normalize_arch,
    parse_prism_stats,
)

from .baseline import (
    BenchError,
    build_payload,
    format_comparison_table,
    load_baseline,
    save_baseline,
)

__all__ = (
    "WORKLOADS_DIR",
    "RunResult",
    "add_compute_parser",
    "add_elf_parser",
    "add_xv6_parser",
    "build_prism_xv6_cmd",
    "compile_compute_bench",
)

WORKLOADS_DIR = REPO_ROOT / "scripts" / "bench_workloads"
_CHECKSUM_RE = re.compile(r"CHECKSUM=(0x[0-9a-fA-F]+)")
_INSTRET_RE = re.compile(r"INSTRET=([0-9]+)")


@dataclass
class RunResult:
    emulator: str
    wall_sec: float
    boot_sec: float | None = None
    guest_insns: int | None = None
    mips: float | None = None
    tbs_compiled: int | None = None
    tlb_hit_rate: float | None = None
    direct_chains_installed: int | None = None
    indirect_cache_hits: int | None = None
    code_cache_flushes: int | None = None
    page_invalidations: int | None = None
    checksum: str | None = None
    inline_stats_enabled: bool = False


def resolve_xv6_dir(explicit: Path | None) -> Path | None:
    """Resolve `xv6-riscv` directory from `--xv6-dir` or `$XV6_DIR`."""
    if explicit is not None:
        return explicit.expanduser()
    raw = os.environ.get("XV6_DIR", "").strip()
    return Path(raw).expanduser() if raw else None


def compile_compute_bench(out_elf: Path) -> None:
    """Compile freestanding `compute_bench.c` into `out_elf` using `riscv64-elf-gcc`."""
    cc = (
        shutil.which("riscv64-elf-gcc")
        or shutil.which("riscv64-unknown-elf-gcc")
        or shutil.which("riscv64-linux-gnu-gcc")
        or "/opt/homebrew/bin/riscv64-elf-gcc"
    )
    if not (shutil.which(cc) or os.path.isfile(cc)):
        raise BenchError(
            "RISC-V GCC not found (install via: brew install riscv64-elf-gcc on macOS, "
            "or apt install gcc-riscv64-linux-gnu / gcc-riscv64-unknown-elf on Linux)"
        )

    cmd = [
        cc,
        "-O2",
        "-march=rv64imac_zicsr_zifencei",
        "-mabi=lp64",
        "-mcmodel=medany",
        "-nostdlib",
        "-nostartfiles",
        "-ffreestanding",
        "-fno-builtin",
        "-fno-stack-protector",
        "-fno-pie",
        "-no-pie",
        "-Wall",
        "-Wextra",
        "-T",
        str(WORKLOADS_DIR / "link.ld"),
        str(WORKLOADS_DIR / "start.S"),
        str(WORKLOADS_DIR / "compute_bench.c"),
        "-o",
        str(out_elf),
    ]
    proc = subprocess.run(
        cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=False
    )
    if proc.returncode != 0:
        raise BenchError(f"Failed to compile compute_bench.c:\n{proc.stderr}")


def _parse_compute_output(stdout_text: str, label: str) -> tuple[str, int | None]:
    cs_match = _CHECKSUM_RE.search(stdout_text)
    if not cs_match:
        raise BenchError(f"{label} did not print CHECKSUM=:\n{stdout_text}")
    ir_match = _INSTRET_RE.search(stdout_text)
    instret = int(ir_match.group(1)) if ir_match else None
    return cs_match.group(1).lower(), instret


def _result_from_stats(
    stats: dict[str, float | int],
    *,
    fallback_wall: float,
    inline_stats: bool,
    boot_sec: float | None = None,
    checksum: str | None = None,
) -> RunResult:
    return RunResult(
        emulator="prism (jit)",
        wall_sec=float(stats.get("wall_sec", fallback_wall)),
        boot_sec=boot_sec,
        guest_insns=int(stats["guest_insns"]),
        mips=float(stats["mips"]),
        tbs_compiled=int(stats["tbs_compiled"]),
        tlb_hit_rate=float(stats["tlb_hit_rate"]) if inline_stats else None,
        direct_chains_installed=int(stats["direct_chains_installed"]),
        indirect_cache_hits=(
            int(stats["indirect_cache_hits"]) if inline_stats else None
        ),
        code_cache_flushes=int(stats["code_cache_flushes"]),
        page_invalidations=int(stats.get("page_invalidations", 0)),
        checksum=checksum,
        inline_stats_enabled=inline_stats,
    )


def run_prism_compute(
    prism_bin: Path,
    elf_path: Path,
    inline_stats: bool,
    timeout: float,
) -> RunResult:
    cmd = [str(prism_bin), "--arch", "riscv64", "--kernel", str(elf_path), "--stats"]
    if inline_stats:
        cmd.append("--inline-stats")

    t_start = time.monotonic()
    proc = subprocess.run(
        cmd,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        timeout=timeout,
        check=False,
    )
    elapsed = time.monotonic() - t_start
    if proc.returncode != 0:
        raise BenchError(
            f"prism failed on compute_bench with code {proc.returncode}:\n{proc.stderr}"
        )

    checksum, _ = _parse_compute_output(proc.stdout, "prism")
    stats = parse_prism_stats(proc.stderr)
    return _result_from_stats(
        stats, fallback_wall=elapsed, inline_stats=inline_stats, checksum=checksum
    )


def run_qemu_compute(
    qemu_bin: str,
    elf_path: Path,
    ref_guest_insns: int | None,
    timeout: float,
) -> RunResult:
    cmd = [
        qemu_bin,
        "-machine",
        "virt",
        "-bios",
        "none",
        "-m",
        "128M",
        "-smp",
        "1",
        "-nographic",
        "-kernel",
        str(elf_path),
    ]
    t_start = time.monotonic()
    proc = subprocess.run(
        cmd,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        timeout=timeout,
        check=False,
    )
    elapsed = time.monotonic() - t_start
    if proc.returncode != 0:
        raise BenchError(
            f"qemu-system-riscv64 failed on compute_bench with code {proc.returncode}:\n{proc.stderr}"
        )

    checksum, _ = _parse_compute_output(proc.stdout, "qemu-system-riscv64")
    mips = (
        (ref_guest_insns / (elapsed * 1.0e6))
        if (ref_guest_insns and elapsed > 0)
        else None
    )
    return RunResult(
        emulator="qemu-system-riscv64",
        wall_sec=elapsed,
        guest_insns=ref_guest_insns,
        mips=mips,
        checksum=checksum,
    )


def build_prism_xv6_cmd(
    prism_bin: Path,
    kernel: Path,
    disk: Path,
    *,
    smp: int = 1,
    inline_stats: bool = False,
) -> list[str]:
    """Build canonical `prism` command for `xv6-riscv` (requires VirtIO-MMIO)."""
    cmd = [
        str(prism_bin),
        "--arch",
        "riscv64",
        "--kernel",
        str(kernel),
        "--drive",
        str(disk),
        "--virtio-transport",
        "mmio",
        "--smp",
        str(smp),
        "--stats",
    ]
    if inline_stats:
        cmd.append("--inline-stats")
    return cmd


def run_prism_xv6(
    prism_bin: Path,
    xv6_dir: Path,
    *,
    run_usertests: bool,
    quick_usertests: bool,
    inline_stats: bool,
    smp: int,
    timeout: float,
) -> RunResult:
    kernel = xv6_dir / "kernel" / "kernel"
    with tempfile.TemporaryDirectory(prefix="prism-bench-") as tmp_dir:
        disk_copy = Path(tmp_dir) / "fs.img"
        shutil.copyfile(xv6_dir / "fs.img", disk_copy)
        cmd = build_prism_xv6_cmd(
            prism_bin, kernel, disk_copy, smp=smp, inline_stats=inline_stats
        )

        t_start = time.monotonic()
        with PtyRunner(cmd, capture_stderr=True) as runner:
            pos = runner.wait_for(b"xv6 kernel is booting", timeout=30.0)
            pos = runner.wait_for(b"$ ", timeout=30.0, start_pos=pos)
            boot_sec = time.monotonic() - t_start

            if run_usertests:
                runner.send("usertests -q" if quick_usertests else "usertests")
                pos = runner.wait_for(
                    b"ALL TESTS PASSED", timeout=timeout, start_pos=pos
                )
                runner.wait_for(b"$ ", timeout=15.0, start_pos=pos)

            total_wall = time.monotonic() - t_start
            exit_code = runner.shutdown_ctrl_a_x(timeout=10.0)
            if exit_code != 0:
                raise BenchError(f"prism exited with {exit_code}:\n{runner.stderr_text}")
            stats = parse_prism_stats(runner.stderr_text)

    return _result_from_stats(
        stats, fallback_wall=total_wall, inline_stats=inline_stats, boot_sec=boot_sec
    )


def run_qemu_xv6(
    qemu_bin: str,
    xv6_dir: Path,
    *,
    run_usertests: bool,
    quick_usertests: bool,
    smp: int,
    timeout: float,
) -> RunResult:
    kernel = xv6_dir / "kernel" / "kernel"
    with tempfile.TemporaryDirectory(prefix="qemu-bench-") as tmp_dir:
        disk_copy = Path(tmp_dir) / "fs.img"
        shutil.copyfile(xv6_dir / "fs.img", disk_copy)

        cmd = [
            qemu_bin,
            "-machine",
            "virt",
            "-bios",
            "none",
            "-kernel",
            str(kernel),
            "-m",
            "128M",
            "-smp",
            str(smp),
            "-nographic",
            "-global",
            "virtio-mmio.force-legacy=false",
            "-drive",
            f"file={disk_copy},if=none,format=raw,id=x0",
            "-device",
            "virtio-blk-device,drive=x0,bus=virtio-mmio-bus.0",
        ]
        t_start = time.monotonic()
        with PtyRunner(cmd, capture_stderr=True) as runner:
            pos = runner.wait_for(b"xv6 kernel is booting", timeout=30.0)
            pos = runner.wait_for(b"$ ", timeout=30.0, start_pos=pos)
            boot_sec = time.monotonic() - t_start

            if run_usertests:
                runner.send("usertests -q" if quick_usertests else "usertests")
                pos = runner.wait_for(
                    b"ALL TESTS PASSED", timeout=timeout, start_pos=pos
                )
                runner.wait_for(b"$ ", timeout=15.0, start_pos=pos)

            total_wall = time.monotonic() - t_start
            exit_code = runner.shutdown_ctrl_a_x(timeout=10.0)
            if exit_code != 0:
                raise BenchError(
                    f"qemu-system-riscv64 exited with {exit_code}:\n{runner.stderr_text}"
                )

    return RunResult(
        emulator="qemu-system-riscv64", wall_sec=total_wall, boot_sec=boot_sec
    )


def run_prism_elf(
    prism_bin: Path,
    elf_path: Path,
    *,
    arch: str = "riscv64",
    inline_stats: bool = False,
    timeout: float = 300.0,
) -> RunResult:
    cmd = [
        str(prism_bin),
        "--arch",
        normalize_arch(arch),
        "--kernel",
        str(elf_path),
        "--stats",
    ]
    if normalize_arch(arch) == "riscv64":
        cmd.append("--htif")
    if inline_stats:
        cmd.append("--inline-stats")
    t_start = time.monotonic()
    proc = subprocess.run(
        cmd,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        timeout=timeout,
        check=False,
    )
    elapsed = time.monotonic() - t_start
    if proc.returncode != 0:
        raise BenchError(
            f"prism failed on {elf_path} with code {proc.returncode}:\n{proc.stderr}"
        )
    stats = parse_prism_stats(proc.stderr)
    return _result_from_stats(stats, fallback_wall=elapsed, inline_stats=inline_stats)


def print_report(
    workload_label: str, prism: RunResult, qemu: RunResult | None
) -> None:
    print(f"\n=== prism vs qemu-system-riscv64 Benchmark ({workload_label}) ===")
    print(f"{'Metric':<28} | {'prism (jit)':>18} | {'qemu-system-riscv64':>20}")
    print("-" * 72)
    qemu_wall = f"{qemu.wall_sec:.3f} s" if qemu else "N/A"
    print(f"{'Total wall time':<28} | {prism.wall_sec:>16.3f} s | {qemu_wall:>20}")
    if prism.boot_sec is not None:
        qemu_boot = (
            f"{qemu.boot_sec:.3f} s"
            if (qemu and qemu.boot_sec is not None)
            else "N/A"
        )
        print(f"{'Boot to $ prompt':<28} | {prism.boot_sec:>16.3f} s | {qemu_boot:>20}")
    if qemu and qemu.wall_sec > 0:
        ratio = prism.wall_sec / qemu.wall_sec
        throughput_pct = (
            (qemu.wall_sec / prism.wall_sec) * 100.0 if prism.wall_sec > 0 else 0.0
        )
        print(f"{'Wall-time ratio (prism/qemu)':<28} | {ratio:>17.2f}x | {'1.00x':>20}")
        print(
            f"{'Throughput vs QEMU TCG':<28} | {throughput_pct:>17.1f}% | {'100.0%':>20}"
        )
    if prism.checksum is not None:
        qemu_cs = qemu.checksum if (qemu and qemu.checksum is not None) else "-"
        print(f"{'Checksum':<28} | {prism.checksum:>18} | {qemu_cs:>20}")
    if prism.guest_insns is not None:
        qemu_insns = (
            f"{qemu.guest_insns:,}"
            if (qemu and qemu.guest_insns is not None)
            else "-"
        )
        print(f"{'Guest instructions':<28} | {prism.guest_insns:>18,} | {qemu_insns:>20}")
    if prism.mips is not None:
        qemu_mips = f"{qemu.mips:.2f}" if (qemu and qemu.mips is not None) else "-"
        print(
            f"{'Emulated throughput (MIPS)':<28} | {prism.mips:>18.2f} | {qemu_mips:>20}"
        )
    if prism.tbs_compiled is not None:
        print(f"{'TBs compiled':<28} | {prism.tbs_compiled:>18,} | {'-':>20}")
    if prism.tlb_hit_rate is not None:
        print(
            f"{'SoftTLB hit rate':<28} | {prism.tlb_hit_rate * 100:>17.2f}% | {'-':>20}"
        )
    if prism.direct_chains_installed is not None:
        print(
            f"{'Direct chains installed':<28} | {prism.direct_chains_installed:>18,} | {'-':>20}"
        )
    if prism.indirect_cache_hits is not None:
        print(
            f"{'Indirect cache hits':<28} | {prism.indirect_cache_hits:>18,} | {'-':>20}"
        )
    if prism.code_cache_flushes is not None:
        print(f"{'CodeCache flushes':<28} | {prism.code_cache_flushes:>18,} | {'-':>20}")
    if prism.page_invalidations is not None:
        print(
            f"{'Page invalidations':<28} | {prism.page_invalidations:>18,} | {'-':>20}"
        )


def _add_common_baremetal_args(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "--prism-bin",
        type=Path,
        default=default_prism_bin(),
        help="Override prism binary path.",
    )
    p.add_argument(
        "--qemu",
        type=str,
        default=shutil.which("qemu-system-riscv64")
        or "/opt/homebrew/bin/qemu-system-riscv64",
        help="Path to qemu-system-riscv64 binary.",
    )
    p.add_argument(
        "--prism-only", action="store_true", help="Skip QEMU baseline run."
    )
    p.add_argument(
        "--inline-stats",
        action="store_true",
        help="Pass --inline-stats to prism to record SoftTLB/JumpCache hit counters.",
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
        "--timeout", type=float, default=900.0, help="Per-run timeout in seconds."
    )


def add_compute_parser(subparsers: argparse._SubParsersAction) -> None:
    p = subparsers.add_parser(
        "compute",
        help="Run freestanding RV64 compute_bench.c benchmark (prism vs. QEMU).",
    )
    p.add_argument(
        "--runs", type=int, default=1, help="Timed runs to median (default: 1)."
    )
    _add_common_baremetal_args(p)
    p.set_defaults(handler=cmd_compute)


def add_xv6_parser(subparsers: argparse._SubParsersAction) -> None:
    p = subparsers.add_parser(
        "xv6",
        help="Run xv6-riscv benchmark (prism vs. QEMU, VirtIO-MMIO).",
    )
    p.add_argument(
        "--xv6-dir",
        type=Path,
        default=None,
        help="Path to built xv6-riscv directory (default: $XV6_DIR).",
    )
    p.add_argument(
        "--workload",
        choices=("boot", "usertests-q", "usertests"),
        default="usertests-q",
        help="xv6 workload to time (default: usertests-q).",
    )
    p.add_argument(
        "--smp", type=int, default=1, help="Number of RISC-V harts (1..8, default: 1)."
    )
    _add_common_baremetal_args(p)
    p.set_defaults(handler=cmd_xv6)


def add_elf_parser(subparsers: argparse._SubParsersAction) -> None:
    p = subparsers.add_parser(
        "elf",
        help="Benchmark a standalone ELF binary under prism --stats.",
    )
    p.add_argument("elf", type=Path, help="Path to standalone guest ELF binary.")
    p.add_argument(
        "--arch",
        type=normalize_arch,
        choices=SUPPORTED_ARCHES,
        default="riscv64",
        help="Guest architecture (default: riscv64).",
    )
    p.add_argument(
        "--prism-bin",
        type=Path,
        default=default_prism_bin(),
        help="Override prism binary path.",
    )
    p.add_argument(
        "--inline-stats",
        action="store_true",
        help="Pass --inline-stats to prism.",
    )
    p.add_argument(
        "--timeout", type=float, default=300.0, help="Run timeout in seconds."
    )
    p.set_defaults(handler=cmd_elf)


def _handle_save_and_compare(
    *,
    suite: str,
    arch: str,
    exec_mode: str,
    cases: list[dict[str, Any]],
    save_spec: str,
    baseline_data: dict[str, Any] | None,
) -> None:
    if not save_spec and baseline_data is None:
        return
    payload = build_payload(
        suite=suite, arch=arch, exec_mode=exec_mode, cases=cases
    )
    if save_spec:
        saved = save_baseline(payload, save_spec)
        print(f"\nSaved benchmark baseline to {saved}")
    if baseline_data is not None:
        print(format_comparison_table(payload, baseline_data))


def cmd_compute(args: argparse.Namespace) -> int:
    try:
        if args.runs < 1:
            raise BenchError(f"--runs must be >= 1 (got {args.runs})")
        if not args.prism_bin.is_file():
            raise BenchError(f"prism binary not found at {args.prism_bin}")
        baseline_data = (
            load_baseline(args.compare, expect_suite="compute", expect_arch="riscv64")
            if args.compare
            else None
        )

        with tempfile.TemporaryDirectory(prefix="prism-compute-") as tmp_dir:
            elf_path = Path(tmp_dir) / "compute_bench.elf"
            print("Compiling freestanding compute_bench.c...", flush=True)
            compile_compute_bench(elf_path)

            print(f"Running prism (compute, runs={args.runs})...", flush=True)
            p_runs = [
                run_prism_compute(args.prism_bin, elf_path, args.inline_stats, args.timeout)
                for _ in range(args.runs)
            ]
            p_med = statistics.median(r.wall_sec for r in p_runs)
            prism_res = min(p_runs, key=lambda r: abs(r.wall_sec - p_med))
            prism_res.wall_sec = p_med

            qemu_res: RunResult | None = None
            if not args.prism_only and (
                shutil.which(args.qemu) or os.path.isfile(args.qemu)
            ):
                print(f"Running qemu-system-riscv64 (compute, runs={args.runs})...", flush=True)
                q_runs = [
                    run_qemu_compute(
                        args.qemu, elf_path, prism_res.guest_insns, args.timeout
                    )
                    for _ in range(args.runs)
                ]
                q_med = statistics.median(r.wall_sec for r in q_runs)
                qemu_res = min(q_runs, key=lambda r: abs(r.wall_sec - q_med))
                qemu_res.wall_sec = q_med
                if prism_res.checksum != qemu_res.checksum:
                    raise BenchError(
                        f"CHECKSUM mismatch! prism={prism_res.checksum} vs "
                        f"qemu={qemu_res.checksum}"
                    )
            elif not args.prism_only:
                print(
                    f"Warning: qemu-system-riscv64 not found at {args.qemu}; skipping QEMU run.",
                    file=sys.stderr,
                )

        print_report("freestanding compute_bench", prism_res, qemu_res)
        case_entry: dict[str, Any] = {
            "name": "compute",
            "label": "Freestanding compute_bench",
            "unit": "s",
            "higher_is_better": False,
            "prism_sec": round(prism_res.wall_sec, 6),
            "mips": round(prism_res.mips, 2) if prism_res.mips is not None else None,
            "guest_insns": prism_res.guest_insns,
        }
        if qemu_res is not None and qemu_res.wall_sec > 0:
            case_entry["qemu_sec"] = round(qemu_res.wall_sec, 6)
            case_entry["ratio"] = round(prism_res.wall_sec / qemu_res.wall_sec, 4)

        _handle_save_and_compare(
            suite="compute",
            arch="riscv64",
            exec_mode="jit",
            cases=[case_entry],
            save_spec=args.save,
            baseline_data=baseline_data,
        )
        return 0
    except BenchError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


def cmd_xv6(args: argparse.Namespace) -> int:
    try:
        if not 1 <= args.smp <= 8:
            raise BenchError(f"--smp must be in range 1..8 (got {args.smp})")
        if not args.prism_bin.is_file():
            raise BenchError(f"prism binary not found at {args.prism_bin}")
        xv6_dir = resolve_xv6_dir(args.xv6_dir)
        if xv6_dir is None or not xv6_dir.is_dir():
            raise BenchError(
                "set XV6_DIR or pass --xv6-dir pointing to built xv6-riscv"
            )
        baseline_data = (
            load_baseline(args.compare, expect_suite="xv6", expect_arch="riscv64")
            if args.compare
            else None
        )

        run_usertests = args.workload in ("usertests", "usertests-q")
        quick_usertests = args.workload == "usertests-q"

        print(f"Running prism (xv6 {args.workload}, smp={args.smp})...", flush=True)
        prism_res = run_prism_xv6(
            args.prism_bin,
            xv6_dir,
            run_usertests=run_usertests,
            quick_usertests=quick_usertests,
            inline_stats=args.inline_stats,
            smp=args.smp,
            timeout=args.timeout,
        )

        qemu_res: RunResult | None = None
        if not args.prism_only and (
            shutil.which(args.qemu) or os.path.isfile(args.qemu)
        ):
            print(
                f"Running qemu-system-riscv64 (xv6 {args.workload}, smp={args.smp})...",
                flush=True,
            )
            qemu_res = run_qemu_xv6(
                args.qemu,
                xv6_dir,
                run_usertests=run_usertests,
                quick_usertests=quick_usertests,
                smp=args.smp,
                timeout=args.timeout,
            )
        elif not args.prism_only:
            print(
                f"Warning: qemu-system-riscv64 not found at {args.qemu}; skipping QEMU run.",
                file=sys.stderr,
            )

        print_report(f"xv6-riscv {args.workload}, smp={args.smp}", prism_res, qemu_res)
        case_entry: dict[str, Any] = {
            "name": f"xv6_{args.workload}_smp{args.smp}",
            "label": f"xv6 {args.workload} (--smp {args.smp})",
            "unit": "s",
            "higher_is_better": False,
            "prism_sec": round(prism_res.wall_sec, 6),
            "mips": round(prism_res.mips, 2) if prism_res.mips is not None else None,
        }
        if qemu_res is not None and qemu_res.wall_sec > 0:
            case_entry["qemu_sec"] = round(qemu_res.wall_sec, 6)
            case_entry["ratio"] = round(prism_res.wall_sec / qemu_res.wall_sec, 4)

        _handle_save_and_compare(
            suite="xv6",
            arch="riscv64",
            exec_mode="jit",
            cases=[case_entry],
            save_spec=args.save,
            baseline_data=baseline_data,
        )
        return 0
    except BenchError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


def cmd_elf(args: argparse.Namespace) -> int:
    try:
        if not args.prism_bin.is_file():
            raise BenchError(f"prism binary not found at {args.prism_bin}")
        if not args.elf.is_file():
            raise BenchError(f"ELF not found at {args.elf}")
        prism_res = run_prism_elf(
            args.prism_bin,
            args.elf,
            arch=args.arch,
            inline_stats=args.inline_stats,
            timeout=args.timeout,
        )
        print_report(args.elf.name, prism_res, None)
        return 0
    except BenchError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
