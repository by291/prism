#!/usr/bin/env python3
"""Single source of truth for prism multi-arch metadata, path resolution, and launch builders.

Shared across `Makefile`, `scripts/linux.py`, `scripts/linux_tools/*`, and
`tests/system/conftest.py` so architecture aliases, host-derived defaults,
hardware acceleration detection (`hvf`/`kvm`), OpenSBI discovery, e2fsprogs
lookup, and `prism`/QEMU command lines stay 100% consistent.
"""

from __future__ import annotations

import argparse
import os
import platform as _host_platform
import pty
import re
import select
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from typing import Self

__all__ = (
    "ARCH_ALIASES",
    "ARCH_PROFILES",
    "ASSETS_DIR",
    "ArchProfile",
    "DEFAULT_ARM64_CMDLINE",
    "DEFAULT_CMDLINE",
    "DEFAULT_SIFIVE_U_CMDLINE",
    "DEFAULT_X86_64_CMDLINE",
    "E2FS_FALLBACK_DIRS",
    "PtyRunner",
    "REPO_ROOT",
    "SUPPORTED_ARCHES",
    "SUPPORTED_EXEC_MODES",
    "SUPPORTED_MACHINES",
    "SUPPORTED_VIRTIO_BUSES",
    "build_prism_cmd",
    "build_qemu_cmd",
    "default_host_arch",
    "default_linux_dir",
    "default_prism_bin",
    "detect_host_accel",
    "find_e2fs_tool",
    "get_arch_profile",
    "host_arch_name",
    "host_supports_hvf",
    "host_supports_kvm",
    "normalize_arch",
    "parse_prism_stats",
    "resolve_bios",
    "resolve_exec_mode",
)

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
ASSETS_DIR = Path(__file__).resolve().parent.parent / "linux_assets"
DEFAULT_CMDLINE = "console=ttyS0 earlycon=sbi"
DEFAULT_SIFIVE_U_CMDLINE = "console=ttySIF0 earlycon=sbi"
DEFAULT_ARM64_CMDLINE = "console=ttyAMA0 earlycon=pl011,0x09000000"
DEFAULT_X86_64_CMDLINE = "console=ttyS0 earlycon=uart,io,0x3f8"

ARCH_ALIASES: dict[str, str] = {
    "arm64": "aarch64",
    "amd64": "x86_64",
}

SUPPORTED_EXEC_MODES: tuple[str, ...] = ("auto", "jit", "ir-interp", "hvf", "kvm")
SUPPORTED_VIRTIO_BUSES: tuple[str, ...] = ("pci", "mmio")

E2FS_FALLBACK_DIRS: tuple[str, ...] = (
    "/opt/homebrew/opt/e2fsprogs/sbin",
    "/usr/local/opt/e2fsprogs/sbin",
    "/usr/sbin",
    "/sbin",
)

_SYSTEM_BIOS_CANDIDATES: tuple[Path, ...] = (
    Path("/opt/homebrew/share/qemu/opensbi-riscv64-generic-fw_dynamic.bin"),
    Path("/usr/local/share/qemu/opensbi-riscv64-generic-fw_dynamic.bin"),
    Path("/usr/share/qemu/opensbi-riscv64-generic-fw_dynamic.bin"),
    Path("/usr/lib/riscv64-linux-gnu/opensbi/generic/fw_dynamic.bin"),
    Path("/usr/share/opensbi/lp64/generic/firmware/fw_dynamic.bin"),
)


@dataclass(frozen=True)
class ArchProfile:
    """Declarative per-architecture launch, ELF verification, and workload defaults."""

    name: str
    default_machine: str
    supported_machines: tuple[str, ...]
    default_cmdline: str
    env_dir_var: str
    default_dir_name: str
    qemu_bin: str
    gdb_bin: str
    elf_machine: int
    prism_hw_accels: tuple[str, ...]
    qemu_hw_accels: tuple[str, ...]
    needs_bios: bool


# Single registry for all supported guest ISAs so adding another architecture
# requires one entry here instead of branching across CLI/test modules.
ARCH_PROFILES: dict[str, ArchProfile] = {
    "riscv64": ArchProfile(
        name="riscv64",
        default_machine="virt",
        supported_machines=("virt", "sifive_u"),
        default_cmdline=DEFAULT_CMDLINE,
        env_dir_var="LINUX_WORKLOAD_DIR",
        default_dir_name="linux",
        qemu_bin="qemu-system-riscv64",
        gdb_bin="riscv64-elf-gdb",
        elf_machine=243,
        prism_hw_accels=(),
        qemu_hw_accels=("kvm",),
        needs_bios=True,
    ),
    "aarch64": ArchProfile(
        name="aarch64",
        default_machine="virt",
        supported_machines=("virt",),
        default_cmdline=DEFAULT_ARM64_CMDLINE,
        env_dir_var="LINUX_ARM64_WORKLOAD_DIR",
        default_dir_name="linux-arm64",
        qemu_bin="qemu-system-aarch64",
        gdb_bin="aarch64-elf-gdb",
        elf_machine=183,
        prism_hw_accels=("hvf", "kvm"),
        qemu_hw_accels=("hvf", "kvm"),
        needs_bios=False,
    ),
    "x86_64": ArchProfile(
        name="x86_64",
        default_machine="q35",
        supported_machines=("q35",),
        default_cmdline=DEFAULT_X86_64_CMDLINE,
        env_dir_var="LINUX_X86_64_WORKLOAD_DIR",
        default_dir_name="linux-x86_64",
        qemu_bin="qemu-system-x86_64",
        gdb_bin="x86_64-elf-gdb",
        elf_machine=62,
        prism_hw_accels=(),
        qemu_hw_accels=("hvf", "kvm"),
        needs_bios=False,
    ),
}

SUPPORTED_ARCHES: tuple[str, ...] = tuple(ARCH_PROFILES.keys())
SUPPORTED_MACHINES: tuple[str, ...] = tuple(
    dict.fromkeys(
        machine
        for profile in ARCH_PROFILES.values()
        for machine in profile.supported_machines
    )
)


# ---------------------------------------------------------------------------
# Architecture Normalization & Host Acceleration Probing
# ---------------------------------------------------------------------------


def normalize_arch(arch: str) -> str:
    """Normalize common ISA aliases (`arm64` -> `aarch64`, `amd64` -> `x86_64`)."""
    raw = str(arch).strip().lower()
    return ARCH_ALIASES.get(raw, raw)


def get_arch_profile(arch: str) -> ArchProfile:
    """Return the declarative profile for `arch` (accepting aliases), or raise `ValueError`."""
    canon = normalize_arch(arch)
    profile = ARCH_PROFILES.get(canon)
    if profile is None:
        supported = ", ".join(SUPPORTED_ARCHES)
        raise ValueError(f"unsupported arch '{arch}' (expected one of: {supported})")
    return profile


def host_arch_name() -> str | None:
    """Return canonical host ISA (`aarch64`, `x86_64`, or `riscv64`), or `None` if unknown."""
    machine = _host_platform.machine().strip().lower()
    canon = normalize_arch(machine)
    return canon if canon in ARCH_PROFILES else None


def default_host_arch() -> str:
    """Return the host-matched default guest ISA (falling back to `riscv64`)."""
    return host_arch_name() or "riscv64"


def host_supports_hvf() -> bool:
    """Return `True` iff running on macOS with `Hypervisor.framework` enabled."""
    if sys.platform != "darwin":
        return False
    try:
        proc = subprocess.run(
            ["sysctl", "-n", "kern.hv_support"],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            check=False,
        )
        return proc.returncode == 0 and proc.stdout.strip() == "1"
    except OSError:
        return False


def host_supports_kvm() -> bool:
    """Return `True` iff running on Linux with accessible `/dev/kvm`."""
    return sys.platform.startswith("linux") and os.access("/dev/kvm", os.R_OK | os.W_OK)


def detect_host_accel(
    arch: str,
    *,
    machine: str | None = None,
    for_qemu: bool = False,
) -> str | None:
    """Detect native hardware acceleration (`hvf` or `kvm`) when host and target match."""
    profile = get_arch_profile(arch)
    if host_arch_name() != profile.name:
        return None

    board = machine if machine is not None else profile.default_machine
    if not for_qemu and profile.name == "aarch64" and board != "virt":
        return None

    allowed = profile.qemu_hw_accels if for_qemu else profile.prism_hw_accels
    if "hvf" in allowed and host_supports_hvf():
        return "hvf"
    if "kvm" in allowed and host_supports_kvm():
        return "kvm"
    return None


def resolve_exec_mode(
    arch: str,
    exec_mode: str | None = "auto",
    *,
    machine: str | None = None,
    for_qemu: bool = False,
) -> str:
    """Resolve `None` / `'auto'` into a concrete execution mode (`hvf`, `kvm`, or `jit`)."""
    if exec_mode is None or exec_mode == "auto":
        return detect_host_accel(arch, machine=machine, for_qemu=for_qemu) or "jit"
    if exec_mode not in SUPPORTED_EXEC_MODES:
        supported = ", ".join(SUPPORTED_EXEC_MODES)
        raise ValueError(
            f"unsupported exec_mode '{exec_mode}' (expected one of: {supported})"
        )
    return exec_mode


# ---------------------------------------------------------------------------
# Path & Host Tool Discovery
# ---------------------------------------------------------------------------


def default_prism_bin() -> Path:
    """Resolve `prism` executable path (honoring `PRISM_BIN`)."""
    env_bin = os.environ.get("PRISM_BIN", "").strip()
    return Path(env_bin).expanduser() if env_bin else REPO_ROOT / "build" / "prism"


def default_linux_dir(
    prefer_existing: bool = True, *, arch: str | None = None
) -> Path:
    """Resolve Linux workload directory (`tmp/linux`, `tmp/linux-arm64`, `tmp/linux-x86_64`)."""
    profile = get_arch_profile(arch if arch is not None else default_host_arch())
    env_dir = os.environ.get(profile.env_dir_var, "").strip()
    if env_dir:
        return Path(env_dir).expanduser()

    primary = REPO_ROOT / "tmp" / profile.default_dir_name
    if profile.name == "riscv64" and prefer_existing and not (primary / "Image").is_file():
        legacy = Path("/tmp/prism-workloads/linux")
        if (legacy / "Image").is_file():
            return legacy
    return primary


def resolve_bios(
    explicit: Path | None = None, linux_dir: Path | None = None
) -> Path | None:
    """Find an OpenSBI firmware binary from explicit flag, env, workload dir, or system paths."""
    if explicit is not None:
        return explicit

    env_bios = os.environ.get("OPENSBI_BIOS", "").strip()
    if env_bios:
        return Path(env_bios).expanduser()

    candidates: list[Path] = []
    if linux_dir is not None:
        candidates.extend(
            (
                linux_dir / "opensbi-riscv64-generic-fw_dynamic.bin",
                linux_dir / "fw_dynamic.bin",
                linux_dir / "fw_jump.bin",
            )
        )
    candidates.extend(_SYSTEM_BIOS_CANDIDATES)

    for path in candidates:
        if path.is_file():
            return path
    return None


def find_e2fs_tool(name: str, override: str = "") -> str | None:
    """Locate an `e2fsprogs` binary (`mke2fs`, `e2fsck`, `debugfs`) in PATH or standard sbin dirs."""
    if override:
        resolved = shutil.which(override)
        return resolved if resolved else (override if os.path.isfile(override) else None)

    found = shutil.which(name)
    if found:
        return found

    for directory in E2FS_FALLBACK_DIRS:
        candidate = os.path.join(directory, name)
        if os.path.isfile(candidate) and os.access(candidate, os.X_OK):
            return candidate
    return None


# ---------------------------------------------------------------------------
# Emulator Command Builders (`prism` & QEMU)
# ---------------------------------------------------------------------------


def build_prism_cmd(
    *,
    prism_bin: Path,
    kernel: Path,
    initrd: Path,
    bios: Path | None = None,
    arch: str = "riscv64",
    machine: str | None = None,
    cmdline: str | None = None,
    ram_mb: int = 256,
    smp: int = 1,
    disk: Path | None = None,
    net_mode: str | None = "user",
    hostfwd: list[str] | None = None,
    shares: list[str] | None = None,
    console: str | None = None,
    virtio_transport: str | None = None,
    exec_mode: str | None = None,
    aia: str | None = None,
    vnc: str | None = None,
    display: str | None = None,
    audio: str | None = None,
    stats: bool = False,
    no_reboot: bool = False,
    gdb: str | None = None,
    extra_args: list[str] | None = None,
) -> list[str]:
    """Assemble a `prism` CLI invocation from structured launch options."""
    profile = get_arch_profile(arch)
    board = machine if machine is not None else profile.default_machine
    if board not in profile.supported_machines:
        allowed = ", ".join(profile.supported_machines)
        raise ValueError(
            f"machine '{board}' is not supported for arch '{profile.name}' "
            f"(supported: {allowed})"
        )

    effective_cmdline = cmdline if cmdline is not None else profile.default_cmdline
    cmd = [str(prism_bin), "--arch", profile.name]
    if board != profile.default_machine:
        cmd.extend(["--machine", board])
    if bios is not None and profile.needs_bios:
        cmd.extend(["--bios", str(bios)])
    cmd.extend(
        [
            "--kernel",
            str(kernel),
            "--initrd",
            str(initrd),
            "--cmdline",
            effective_cmdline,
            "--ram-mb",
            str(ram_mb),
            "--smp",
            str(smp),
        ]
    )

    if disk is not None:
        cmd.extend(["--drive", str(disk)])
    if net_mode is not None:
        cmd.extend(["--net", net_mode])
        if net_mode == "user" and hostfwd:
            for rule in hostfwd:
                cmd.extend(["--hostfwd", rule])
    if shares:
        for spec in shares:
            cmd.extend(["--share", spec])
    if stats:
        cmd.append("--stats")
    if exec_mode and exec_mode != "jit":
        cmd.extend(["--exec", exec_mode])
    if console:
        cmd.extend(["--console", console])
    if virtio_transport:
        cmd.extend(["--virtio-transport", virtio_transport])
    if aia:
        cmd.extend(["--aia", aia])
    if vnc:
        cmd.extend(["--vnc", vnc])
    if display:
        cmd.extend(["--display", display])
    if audio:
        cmd.extend(["--audio", audio])
    if no_reboot:
        cmd.append("--no-reboot")
    if gdb:
        cmd.extend(["--gdb", gdb])
    if extra_args:
        cmd.extend(extra_args)
    return cmd


def build_qemu_cmd(
    *,
    kernel: Path,
    initrd: Path,
    bios: Path | None = None,
    arch: str = "riscv64",
    machine: str | None = None,
    cmdline: str | None = None,
    ram_mb: int = 256,
    smp: int = 1,
    disk: Path | None = None,
    enable_net: bool = True,
    accel: str | None = None,
    virtio_bus: str | None = None,
    aia: str | None = None,
    hostfwd: list[str] | None = None,
    extra_args: list[str] | None = None,
) -> list[str]:
    """Assemble an equivalent QEMU system invocation for `arch`."""
    profile = get_arch_profile(arch)
    board = machine or profile.default_machine
    if board not in profile.supported_machines:
        allowed = ", ".join(profile.supported_machines)
        raise ValueError(
            f"machine '{board}' is not supported for arch '{profile.name}' "
            f"(supported: {allowed})"
        )

    effective_bus = virtio_bus if virtio_bus is not None else "pci"
    if effective_bus not in SUPPORTED_VIRTIO_BUSES:
        raise ValueError(f"unsupported virtio_bus '{effective_bus}' (expected pci or mmio)")
    if board == "q35" and effective_bus == "mmio":
        raise ValueError("virtio_bus='mmio' is not supported on q35 (use pci)")

    resolved_accel = (
        detect_host_accel(profile.name, machine=board, for_qemu=True)
        if accel == "auto"
        else accel
    )

    effective_cmdline = cmdline if cmdline is not None else profile.default_cmdline
    if profile.name == "aarch64":
        if resolved_accel == "hvf":
            cmd = [
                profile.qemu_bin,
                "-accel",
                "hvf",
                "-machine",
                f"{board},gic-version=3,its=off",
                "-cpu",
                "host",
            ]
        elif resolved_accel == "kvm":
            cmd = [
                profile.qemu_bin,
                "-accel",
                "kvm",
                "-machine",
                f"{board},gic-version=3",
                "-cpu",
                "host",
            ]
        else:
            cmd = [
                profile.qemu_bin,
                "-machine",
                f"{board},gic-version=3",
                "-cpu",
                "cortex-a57",
            ]
    elif profile.name == "x86_64":
        # Suppress QEMU's implicit VGA device on Q35 so headless runs match prism.
        base = [profile.qemu_bin, "-machine", board, "-vga", "none"]
        if resolved_accel in ("hvf", "kvm"):
            cmd = [*base, "-accel", resolved_accel, "-cpu", "max"]
        else:
            cmd = [*base, "-cpu", "qemu64"]
    else:
        qemu_machine = (
            f"{board},aia={aia}" if board == "virt" and aia and aia != "none" else board
        )
        cmd = [profile.qemu_bin, "-machine", qemu_machine]
        if board == "virt":
            cmd.extend(["-cpu", "rv64"])
        if resolved_accel == "kvm":
            cmd.extend(["-accel", "kvm"])

    cmd.extend(["-m", f"{ram_mb}M", "-smp", str(smp)])
    if bios is not None and profile.needs_bios:
        cmd.extend(["-bios", str(bios)])
    cmd.extend(
        [
            "-kernel",
            str(kernel),
            "-initrd",
            str(initrd),
            "-append",
            effective_cmdline,
            "-nographic",
            "-no-reboot",
        ]
    )

    blk_dev = "virtio-blk-pci" if effective_bus == "pci" else "virtio-blk-device"
    net_dev = "virtio-net-pci" if effective_bus == "pci" else "virtio-net-device"
    rng_dev = "virtio-rng-pci" if effective_bus == "pci" else "virtio-rng-device"

    if disk is not None:
        cmd.extend(
            [
                "-drive",
                f"file={disk},format=raw,id=hd0,if=none",
                "-device",
                f"{blk_dev},drive=hd0",
            ]
        )
    if enable_net:
        netdev = "user,id=net0"
        if hostfwd:
            netdev += "".join(f",hostfwd={rule}" for rule in hostfwd)
        cmd.extend(["-netdev", netdev, "-device", f"{net_dev},netdev=net0"])
    if profile.name == "x86_64":
        cmd.extend(["-device", rng_dev])
    if extra_args:
        cmd.extend(extra_args)
    return cmd


_STATS_INT_FIELDS = frozenset(
    {
        "guest_insns",
        "tbs_compiled",
        "tlb_hits",
        "tlb_misses",
        "direct_chains_installed",
        "indirect_cache_hits",
        "code_cache_flushes",
        "page_invalidations",
        "vm_exits",
    }
)
_STATS_FLOAT_FIELDS = frozenset({"wall_sec", "mips"})
_STATS_LINE_RE = re.compile(r"^([a-z_]+)=([0-9]+(?:\.[0-9]+)?)$")


def parse_prism_stats(stderr_text: str) -> dict[str, float | int]:
    """Parse `prism --stats` output from stderr into a typed dictionary."""
    stats: dict[str, float | int] = {}
    in_block = False
    for raw_line in stderr_text.splitlines():
        line = raw_line.strip()
        if line.startswith("--- prism stats") and line.endswith("---"):
            in_block = True
            stats.clear()
            continue
        if not in_block:
            continue
        match = _STATS_LINE_RE.match(line)
        if not match:
            continue
        key, val = match.group(1), match.group(2)
        if key in _STATS_INT_FIELDS:
            stats[key] = int(val)
        elif key in _STATS_FLOAT_FIELDS:
            stats[key] = float(val)

    tlb_hits = int(stats.get("tlb_hits", 0))
    tlb_misses = int(stats.get("tlb_misses", 0))
    total_tlb = tlb_hits + tlb_misses
    stats["tlb_hit_rate"] = (tlb_hits / total_tlb) if total_tlb > 0 else 0.0
    return stats


# ---------------------------------------------------------------------------
# Lightweight PTY Automation Runner
# ---------------------------------------------------------------------------


class PtyRunner:
    """Drive an interactive Linux guest over a pseudo-terminal.

    Normalizes `\\r\\n` -> `\\n` in the read buffer so shell prompt and sentinel
    markers match consistently across UART and VirtIO console drivers.
    """

    def __init__(self, cmd: list[str], *, capture_stderr: bool = False) -> None:
        self.cmd = cmd
        self.capture_stderr = capture_stderr
        self.buf = bytearray()
        self.stderr_text = ""
        self._mfd: int = -1
        self._proc: subprocess.Popen[bytes] | None = None

    def __enter__(self) -> Self:
        self._mfd, sfd = pty.openpty()
        stderr_target = subprocess.PIPE if self.capture_stderr else sfd
        self._proc = subprocess.Popen(
            self.cmd, stdin=sfd, stdout=sfd, stderr=stderr_target, close_fds=True
        )
        os.close(sfd)
        return self

    def _drain_nonblocking(self) -> None:
        try:
            while True:
                ready, _, _ = select.select([self._mfd], [], [], 0.0)
                if not ready:
                    break
                chunk = os.read(self._mfd, 65536)
                if not chunk:
                    break
                self.buf.extend(chunk.replace(b"\r", b""))
        except OSError:
            pass

    def wait_for(
        self, marker: bytes, *, timeout: float = 45.0, start_pos: int = 0
    ) -> int:
        """Block until `marker` appears at or after `start_pos`; return end offset."""
        assert self._proc is not None
        deadline = time.monotonic() + timeout

        while True:
            idx = self.buf.find(marker, start_pos)
            if idx != -1:
                return idx + len(marker)

            remaining = deadline - time.monotonic()
            if remaining <= 0:
                tail = self.buf[-1500:].decode("utf-8", "replace")
                raise TimeoutError(
                    f"Timed out waiting for {marker!r}\n--- tail ---\n{tail}"
                )

            ready, _, _ = select.select([self._mfd], [], [], min(0.02, remaining))
            if ready:
                try:
                    chunk = os.read(self._mfd, 65536)
                except OSError:
                    chunk = b""
                if chunk:
                    self.buf.extend(chunk.replace(b"\r", b""))
                    continue

            if self._proc.poll() is not None:
                self._drain_nonblocking()
                idx = self.buf.find(marker, start_pos)
                if idx != -1:
                    return idx + len(marker)
                tail = self.buf[-1500:].decode("utf-8", "replace")
                raise RuntimeError(
                    f"Process exited ({self._proc.returncode}) before {marker!r}\n{tail}"
                )

    def send(self, line: str) -> None:
        os.write(self._mfd, (line + "\n").encode("utf-8"))

    def send_raw(self, data: bytes) -> None:
        os.write(self._mfd, data)

    def _finish_after_trigger(self, *, timeout: float) -> int:
        assert self._proc is not None
        deadline = time.monotonic() + timeout
        while self._proc.poll() is None and time.monotonic() < deadline:
            ready, _, _ = select.select([self._mfd], [], [], 0.05)
            if ready:
                try:
                    chunk = os.read(self._mfd, 65536)
                    if not chunk:
                        break
                    self.buf.extend(chunk.replace(b"\r", b""))
                except OSError:
                    break

        if self._proc.poll() is None:
            self._proc.kill()
        if self.capture_stderr and self._proc.stderr is not None:
            self.stderr_text = self._proc.stderr.read().decode("utf-8", "replace")
        rc = self._proc.wait(timeout=5)
        self._close_mfd()
        return rc

    def shutdown(self, *, timeout: float = 10.0) -> int:
        """Issue `poweroff -f`, drain output until exit, and return exit code."""
        assert self._proc is not None
        try:
            self.send("poweroff -f")
        except OSError:
            pass
        return self._finish_after_trigger(timeout=timeout)

    def shutdown_ctrl_a_x(self, *, timeout: float = 10.0) -> int:
        """Send `Ctrl-A x` (interactive TTY escape exit) and return exit code."""
        assert self._proc is not None
        try:
            self.send_raw(b"\x01x")
        except OSError:
            pass
        return self._finish_after_trigger(timeout=timeout)

    def _close_mfd(self) -> None:
        if self._mfd >= 0:
            try:
                os.close(self._mfd)
            except OSError:
                pass
            self._mfd = -1

    def __exit__(self, exc_type, exc, tb) -> None:
        if self._proc is not None and self._proc.poll() is None:
            self._proc.kill()
            self._proc.wait(timeout=5)
        self._close_mfd()


# ---------------------------------------------------------------------------
# Lightweight CLI Helper for Makefile Integration
# ---------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    """Resolve host architecture, execution backend, or e2fsprogs paths for `Makefile`."""
    parser = argparse.ArgumentParser(
        description="Inspect prism platform metadata and host tools."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("host-arch", help="Print host-derived default guest architecture.")

    p_norm = sub.add_parser("normalize-arch", help="Normalize and validate an arch name.")
    p_norm.add_argument("arch")

    p_exec = sub.add_parser("resolve-exec", help="Resolve effective execution mode.")
    p_exec.add_argument("arch")
    p_exec.add_argument("mode", nargs="?", default="auto")

    p_e2fs = sub.add_parser("e2fs-tool", help="Locate an e2fsprogs binary.")
    p_e2fs.add_argument("name")

    args = parser.parse_args(argv)
    try:
        if args.command == "host-arch":
            print(default_host_arch())
            return 0
        if args.command == "normalize-arch":
            print(get_arch_profile(args.arch).name)
            return 0
        if args.command == "resolve-exec":
            print(resolve_exec_mode(args.arch, args.mode))
            return 0
        if args.command == "e2fs-tool":
            found = find_e2fs_tool(args.name)
            if not found:
                print(f"error: {args.name} not found", file=sys.stderr)
                return 1
            print(found)
            return 0
        return 1
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
