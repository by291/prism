"""Shared path resolution, emulator command builders, and PTY automation."""

from __future__ import annotations

import os
import pty
import select
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from typing import Self

__all__ = (
    "ARCH_PROFILES",
    "ASSETS_DIR",
    "ArchProfile",
    "DEFAULT_ARM64_CMDLINE",
    "DEFAULT_CMDLINE",
    "DEFAULT_SIFIVE_U_CMDLINE",
    "DEFAULT_X86_64_CMDLINE",
    "PtyRunner",
    "REPO_ROOT",
    "SUPPORTED_ARCHES",
    "SUPPORTED_MACHINES",
    "build_prism_cmd",
    "build_qemu_cmd",
    "default_linux_dir",
    "default_prism_bin",
    "get_arch_profile",
    "resolve_bios",
)

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
ASSETS_DIR = Path(__file__).resolve().parent.parent / "linux_assets"
DEFAULT_CMDLINE = "console=ttyS0 earlycon=sbi"
DEFAULT_SIFIVE_U_CMDLINE = "console=ttySIF0 earlycon=sbi"
DEFAULT_ARM64_CMDLINE = "console=ttyAMA0 earlycon=pl011,0x09000000"
DEFAULT_X86_64_CMDLINE = "console=ttyS0 earlycon=uart,io,0x3f8"


@dataclass(frozen=True)
class ArchProfile:
    """Declarative per-architecture launch and workload defaults."""

    default_machine: str
    supported_machines: tuple[str, ...]
    default_cmdline: str
    env_dir_var: str
    default_dir_name: str
    qemu_bin: str
    needs_bios: bool


# Single registry for all supported guest ISAs so adding another architecture
# requires one entry here instead of branching across CLI modules.
ARCH_PROFILES: dict[str, ArchProfile] = {
    "riscv64": ArchProfile(
        default_machine="virt",
        supported_machines=("virt", "sifive_u"),
        default_cmdline=DEFAULT_CMDLINE,
        env_dir_var="LINUX_WORKLOAD_DIR",
        default_dir_name="linux",
        qemu_bin="qemu-system-riscv64",
        needs_bios=True,
    ),
    "aarch64": ArchProfile(
        default_machine="virt",
        supported_machines=("virt",),
        default_cmdline=DEFAULT_ARM64_CMDLINE,
        env_dir_var="LINUX_ARM64_WORKLOAD_DIR",
        default_dir_name="linux-arm64",
        qemu_bin="qemu-system-aarch64",
        needs_bios=False,
    ),
    "x86_64": ArchProfile(
        default_machine="q35",
        supported_machines=("q35",),
        default_cmdline=DEFAULT_X86_64_CMDLINE,
        env_dir_var="LINUX_X86_64_WORKLOAD_DIR",
        default_dir_name="linux-x86_64",
        qemu_bin="qemu-system-x86_64",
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


def get_arch_profile(arch: str) -> ArchProfile:
    """Return the declarative profile for `arch`, raising `ValueError` if unknown."""
    profile = ARCH_PROFILES.get(arch)
    if profile is None:
        supported = ", ".join(SUPPORTED_ARCHES)
        raise ValueError(f"unsupported arch '{arch}' (expected one of: {supported})")
    return profile

_SYSTEM_BIOS_CANDIDATES = (
    Path("/opt/homebrew/share/qemu/opensbi-riscv64-generic-fw_dynamic.bin"),
    Path("/usr/local/share/qemu/opensbi-riscv64-generic-fw_dynamic.bin"),
    Path("/usr/share/qemu/opensbi-riscv64-generic-fw_dynamic.bin"),
)


def default_prism_bin() -> Path:
    """Resolve `prism` executable path (honoring `PRISM_BIN`)."""
    env_bin = os.environ.get("PRISM_BIN")
    return Path(env_bin) if env_bin else REPO_ROOT / "build" / "prism"


def default_linux_dir(prefer_existing: bool = True, *, arch: str = "riscv64") -> Path:
    """Resolve Linux workload directory (`tmp/linux`, `tmp/linux-arm64`, `tmp/linux-x86_64`)."""
    profile = get_arch_profile(arch)
    env_dir = os.environ.get(profile.env_dir_var)
    if env_dir:
        return Path(env_dir)

    primary = REPO_ROOT / "tmp" / profile.default_dir_name
    if arch == "riscv64" and prefer_existing and not (primary / "Image").is_file():
        legacy = Path("/tmp/prism-workloads/linux")
        if (legacy / "Image").is_file():
            return legacy
    return primary


def resolve_bios(explicit: Path | None, linux_dir: Path) -> Path | None:
    """Find an OpenSBI firmware binary from explicit flag, env, workload dir, or QEMU."""
    if explicit is not None:
        return explicit

    env_bios = os.environ.get("OPENSBI_BIOS")
    if env_bios:
        return Path(env_bios)

    candidates = (
        linux_dir / "opensbi-riscv64-generic-fw_dynamic.bin",
        linux_dir / "fw_dynamic.bin",
        linux_dir / "fw_jump.bin",
        *_SYSTEM_BIOS_CANDIDATES,
    )
    for path in candidates:
        if path.is_file():
            return path
    return None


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
    effective_cmdline = cmdline if cmdline is not None else profile.default_cmdline
    cmd = [str(prism_bin)]
    if arch != "riscv64":
        cmd.extend(["--arch", arch])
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
    aia: str | None = None,
    hostfwd: list[str] | None = None,
    extra_args: list[str] | None = None,
) -> list[str]:
    """Assemble an equivalent QEMU system invocation for `arch`."""
    profile = get_arch_profile(arch)
    board = machine or profile.default_machine
    effective_cmdline = cmdline if cmdline is not None else profile.default_cmdline
    if arch == "aarch64":
        if accel == "hvf":
            cmd = [
                profile.qemu_bin,
                "-accel",
                "hvf",
                "-machine",
                f"{board},gic-version=3,its=off",
                "-cpu",
                "host",
            ]
        elif accel == "kvm":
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
    elif arch == "x86_64":
        if accel in ("hvf", "kvm"):
            cmd = [
                profile.qemu_bin,
                "-accel",
                accel,
                "-machine",
                board,
                "-cpu",
                "max",
            ]
        else:
            cmd = [
                profile.qemu_bin,
                "-machine",
                board,
                "-cpu",
                "qemu64",
            ]
    else:
        qemu_machine = (
            f"{board},aia={aia}" if board == "virt" and aia and aia != "none" else board
        )
        cmd = [
            profile.qemu_bin,
            "-machine",
            qemu_machine,
        ]
        if board == "virt":
            cmd.extend(["-cpu", "rv64"])
    cmd.extend(
        [
            "-m",
            f"{ram_mb}M",
            "-smp",
            str(smp),
        ]
    )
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

    if disk is not None:
        cmd.extend(
            [
                "-drive",
                f"file={disk},format=raw,id=hd0,if=none",
                "-device",
                "virtio-blk-pci,drive=hd0",
            ]
        )
    if enable_net:
        netdev = "user,id=net0"
        if hostfwd:
            netdev += "".join(f",hostfwd={rule}" for rule in hostfwd)
        cmd.extend(["-netdev", netdev, "-device", "virtio-net-pci,netdev=net0"])
    if arch == "x86_64":
        cmd.extend(["-device", "virtio-rng-pci"])
    if extra_args:
        cmd.extend(extra_args)
    return cmd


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

    def shutdown(self, *, timeout: float = 10.0) -> int:
        """Issue `poweroff -f`, drain output until exit, and return exit code."""
        assert self._proc is not None
        try:
            self.send("poweroff -f")
        except OSError:
            pass

        deadline = time.monotonic() + timeout
        while self._proc.poll() is None and time.monotonic() < deadline:
            ready, _, _ = select.select([self._mfd], [], [], 0.05)
            if ready:
                try:
                    if not os.read(self._mfd, 65536):
                        break
                except OSError:
                    break

        if self._proc.poll() is None:
            self._proc.kill()
        if self.capture_stderr and self._proc.stderr is not None:
            self.stderr_text = self._proc.stderr.read().decode("utf-8", "replace")
        rc = self._proc.wait(timeout=5)
        self._close_mfd()
        return rc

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
