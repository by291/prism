# prism

A C++20 multi-architecture full-system emulator and hardware-accelerated VMM supporting **`riscv64`**, **`aarch64`**, and **`x86_64`** guests on macOS ARM64, Linux ARM64, and Linux `x86_64`.

## Overview

- **Execution Engines (`--exec`)**: Flat SSA IR → native **ARM64** / **SysV `x86_64`** JIT (`AsmJit`) with 4-bank inline SoftTLB and shared SMP code cache; native hardware virtualization via macOS Apple Silicon **HVF** and Linux ARM64 **KVM** (`aarch64 virt`); reference **IR interpreter** across all three ISAs.
- **Devices & I/O**: VirtIO 1.2 over PCIe MSI-X and MMIO (`blk`, `rng`, `console`, `net` via `libslirp` + `--hostfwd`, `fs` with PCI BAR4 DAX, `gpu` + `input` over RFB 3.8 VNC, `snd` via CoreAudio/WAV), plus `libuv` host event loop and interactive TTY console (`Ctrl-A x`).
- **Debugging**: All-stop multi-CPU GDB RSP stub (`riscv64`, `aarch64`, `x86_64`) with Target XML, breakpoints, pre/post-access watchpoints, and guest hardware debug exceptions.

## Supported Platforms

| `--arch` | `-M` / `--machine` | `--smp` | Execution Engines | Firmware / Boot & Interrupts | Verified Guests |
|---|---|---|---|---|---|
| `riscv64` | `virt` (default) | `1..8` | `jit`, `ir-interp` | OpenSBI + DTB; CLINT + PLIC or AIA (`APLIC`/`IMSIC`) | Alpine Linux 6.12 LTS, `xv6-riscv`, `riscv-tests` |
| `riscv64` | `sifive_u` | `2..5` | `jit`, `ir-interp` | OpenSBI + DTB; heterogeneous E51 + U54, PLIC, GEM, QSPI | Debian Linux 6.12 LTS |
| `aarch64` | `virt` (default) | `1..8` | `jit`, `ir-interp`, `hvf`, `kvm` | Direct `Image` + DTB + PSCI 1.1; GICv3 + ITS (or HVF/KVM vGIC) | Alpine Linux 6.12 LTS (CLI & X11/VNC desktop) |
| `x86_64` | `q35` (default) | `1..8` | `jit`, `ir-interp` | Direct 64-bit `bzImage` / ELF64 + ACPI; xAPIC + IOAPIC + MSI-X | Alpine Linux 6.12 LTS (CLI & X11/VNC desktop) |

## Quick Start

Requires a C++20 compiler, CMake >= 3.24, Ninja, Python 3, `pkg-config`, and `vcpkg` (`VCPKG_ROOT` set).

```bash
# Build, run unit/script tests, and verify static checks
make build
make test
make check

# Boot Alpine Linux 6.12 LTS (defaults to host ARCH and EXEC=auto HVF/KVM)
make run                              # host ISA (e.g. aarch64 + HVF on Apple Silicon)
make run ARCH=riscv64 SMP=3           # RISC-V 64 virt
make run ARCH=x86_64 SMP=4            # x86_64 Q35

# Graphical X11/JWM desktop over VNC, or GDB remote stub
make run ARCH=x86_64 DESKTOP=1 VNC=5900,password=prism
make gdb ARCH=x86_64 SMP=2 GDB=1234
```

Run `make help` for all targets and options, or see [docs/usage.md](docs/usage.md) for CMake presets, `scripts/linux.py`, benchmarks, and direct CLI usage (`--arch` is required on direct `prism` invocations; aliases `arm64` and `amd64` are accepted).

## Documentation

| Document | Topic |
|---|---|
| [docs/usage.md](docs/usage.md) | Building, `Makefile`, Linux 6.12 runs, QEMU benchmarks, and direct CLI / GDB usage |
| [docs/architecture.md](docs/architecture.md) | 6-library / 4-layer include DAG, core abstractions, `Machine` lifecycle, and host I/O |
| [docs/riscv.md](docs/riscv.md) | `riscv64` ISA, decoder codegen, CSRs, PMP, `Sdtrig`, and Sv39/48/57 MMU |
| [docs/aarch64.md](docs/aarch64.md) | `aarch64` ARMv8.0-A + LSE/PAN/CRC32/ASIMD, decoder codegen, sysregs, and VMSAv8-64 MMU |
| [docs/x86_64.md](docs/x86_64.md) | `x86_64` x86-64-v2, x87/MMX/SSE4.2, lazy flags, 4-level paging, and Q35 ACPI |
| [docs/jit.md](docs/jit.md) | Flat SSA IR, optimizer, linear-scan RegAlloc, ARM64 & `x86_64` backends, and W^X cache |
| [docs/softfp.md](docs/softfp.md) | Pure-C++20 IEEE 754-2008 SoftFP (`binary16`/`32`/`64` + 80-bit `Float80`) & HardFloat |
| [docs/virtualization.md](docs/virtualization.md) | Platform-neutral `HypervisorVm`, macOS Apple Silicon HVF, and Linux ARM64 KVM |
| [docs/smp.md](docs/smp.md) | Multi-CPU execution, shared `CodeCache`, SMC shootdown, IPIs, and lock ordering |
| [docs/interrupts.md](docs/interrupts.md) | CLINT, PLIC, RISC-V AIA, ARM GICv3 + ITS, x86 xAPIC/IOAPIC, and hypervisor vGIC |
| [docs/boards.md](docs/boards.md) | `PlatformBoard`, FDT/ACPI builders, memory maps, and SoC peripherals (`virt`, `sifive_u`, `q35`) |
| [docs/virtio.md](docs/virtio.md) | VirtIO 1.2 PCI/MMIO transport, async I/O pool, `blk`/`rng`/`console`/`net`/`gpu`/`input`/`snd` |
| [docs/virtio-fs.md](docs/virtio-fs.md) | VirtIO-fs multi-queue, PCI BAR4 DAX, sandboxed FUSE server, and persistent rootfs |
| [docs/debugging.md](docs/debugging.md) | Arch-neutral GDB RSP stub, Target XML, watchpoints, guest hardware debug, and Capstone |
| [tests/system/README.md](tests/system/README.md) | End-to-end `pytest` suites (`riscv-tests`, `xv6`, Linux 6.12, HVF/KVM, GDB) and benchmarks |
