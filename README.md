# `prism` (`0.2.0`)

`prism` is a C++20 full-system multi-architecture emulator and hardware-accelerated VMM supporting **`riscv64`** (`virt`, `sifive_u`), **`aarch64`** (`virt`), and **`x86_64`** (`q35`) on macOS ARM64, Linux ARM64, and Linux `x86_64`. Run `prism --version` (or `-V`) to print `prism 0.2.0`.

## Highlights

- **Guest Architectures (`--arch`, required on CLI; aliases `arm64`, `amd64`):**
  - **`riscv64`**: `RV64GC` + Bitmanip (`Zba/Zbb/Zbc/Zbs`) + `Zicond`/`Zicboz`/`Zicbom`/`Zicntr`/`Sstc` + `AIA` (`Smaia`/`Ssaia`) + `Sv39`/`Sv48`/`Sv57` (`Svnapot`, `Svpbmt`), 16-region `PMP`, and `Sdtrig`.
  - **`aarch64`**: ARMv8.0-A + `FEAT_LSE` + `FEAT_PAN` + `FEAT_CRC32` + 128-bit ASIMD/NEON + VMSAv8-64 4K/16K/64K MMU, `GICv3` + `ITS` LPIs, `PL011`/`PL031`, Generic Timer, and built-in `PSCI 1.1`.
  - **`x86_64`**: `x86-64-v2` (Long Mode + 16/32-bit AP trampoline bring-up) + 80-bit x87 (`softfp::Float80`) + MMX + SSE..SSE4.2 + `POPCNT`/`CMPXCHG16B`/`FSGSBASE`/`SMEP`/`SMAP`/`ERMS`/`RDTSCP`, 4-level paging (`4 KiB`/`2 MiB`/`1 GiB`, `NX`/`WP`/`SMEP`/`SMAP`), per-CPU xAPIC + 24-pin IOAPIC + PCIe MSI-X, and static ACPI v2/v6 tables (`RSDP`/`XSDT`/`FADT`/`MADT`/`MCFG`/`DSDT`).
- **Execution Engines (`--exec`):**
  - **`jit`** (CLI default) & **`auto`** (`Makefile` / `scripts/linux.py` default, selecting host `hvf`/`kvm` when available and falling back to `jit`): Flat SSA IR -> optimizer -> linear-scan RegAlloc -> native **ARM64** / **SysV `x86_64`** JIT (`AsmJit`) with 4-bank inline `SoftTLB` and shared SMP `CodeCache` (`0.58x–0.93x` vs. QEMU TCG across RV64/ARM64 Linux 6.12 workloads, with lazy-CC backward flag-liveness + bulk `REP MOVS`/`STOS` on `x86_64`).
  - **`hvf`** / **`kvm`** (`--arch aarch64 -M virt`): Native hardware virtualization via macOS Apple Silicon `Hypervisor.framework` (`hv_gic` + GICv2m, `0.51x–0.97x` vs. QEMU HVF) and Linux ARM64 `/dev/kvm` (`VGIC_V3 + ITS`, in-kernel PSCI, 2 MiB THP, `0.95x–0.99x` vs. QEMU KVM).
  - **`ir-interp`**: Reference flat-IR interpreter across all 3 architectures for differential verification and debugging.
- **Debugging & Runtime:** All-stop multi-CPU GDB RSP stub (`riscv64-elf-gdb`, `aarch64-elf-gdb`, and `i386:x86-64` `gdb`/`x86_64-elf-gdb` with full Target XML across JIT/IR/HVF/KVM), `libuv` host I/O loop, interactive TTY console (`Ctrl-A x`), and zero-dependency pure-C++20 IEEE-754 SoftFP (`binary16`/`32`/`64` + 80-bit `Float80`) + HardFloat fast paths.

## Supported Architectures & Boards

| `--arch` | `-M` / `--machine` | `--smp` | Execution Engines | Interrupts & Firmware / Boot | VirtIO 1.2 & Verified Guests |
|---|---|---|---|---|---|
| `riscv64` | `virt` (default) | `1..8` | `jit`, `ir-interp` | CLINT + PLIC or AIA (`APLIC`/`IMSIC` MSI-X); OpenSBI + DTB | PCIe MSI-X & MMIO (all 8 classes + BAR4 DAX); Linux 6.12 LTS, `xv6-riscv`, `riscv-tests` |
| `riscv64` | `sifive_u` | `2..5` (default `2`) | `jit`, `ir-interp` | Heterogeneous E51 + U54, CLINT + 53-source PLIC; OpenSBI + DTB | Cadence GEM Ethernet, QSPI SPI NOR & SD, PWM, GPIO reset; Debian 6.12 LTS |
| `aarch64` | `virt` (default) | `1..8` | `jit`, `ir-interp`, `hvf`, `kvm` | `GICv3` + `ITS` LPIs (or `hv_gic` + GICv2m); direct `Image` + built-in `PSCI 1.1` + DTB | PCIe MSI-X & MMIO (all 8 classes + BAR4 DAX on JIT/IR); Alpine Linux 6.12 LTS + X11/VNC desktop |
| `x86_64` | `q35` (default) | `1..8` | `jit`, `ir-interp` | Per-CPU xAPIC + 24-pin IOAPIC + MSI-X, `INIT-SIPI-SIPI`; direct 64-bit `bzImage` / ELF64 + ACPI v2/v6 | PCIe-only MSI-X (all 8 classes + BAR4 DAX), ACPI S5 poweroff, `0x0CF9` reboot; Alpine Linux 6.12 LTS + X11/VNC desktop |

## Quick Start

Requires a C++20 compiler, CMake >= 3.24, Ninja, Python 3, `pkg-config`, and `vcpkg` (`VCPKG_ROOT` set).

```bash
# Build, run all 642 CTest + 69 script tests, and verify static hygiene/DAG/format gates
make build
make test
make check

# Boot upstream Alpine Linux 6.12 LTS (auto-derives host ARCH and EXEC=auto HVF/KVM)
make run                              # host ISA (e.g. aarch64 + HVF on Apple Silicon)
make run ARCH=riscv64 SMP=3           # RISC-V 64 virt
make run ARCH=x86_64 SMP=4            # x86_64 Q35

# Optional: x86_64 graphical Alpine X11/JWM desktop over VNC + audio, or GDB attach
make run ARCH=x86_64 DESKTOP=1 VNC=5900,password=prism DISPLAY_RES=1024x768
make gdb ARCH=x86_64 SMP=2 GDB=1234
```

Run `make help` for all targets and knobs, or see [docs/usage.md](docs/usage.md) for CMake presets, static checks, `scripts/linux.py`, Q35/HVF/KVM/SiFive/AIA/VNC/desktop workflows, QEMU benchmarks, and direct CLI/GDB examples.

## Architecture

`src/` is structured into **6 static libraries across 4 strict layers** (`core` <- `jit`/`host`/`debug` <- `hw` <- `machine` <- `main.cpp`), enforced by `scripts/check_include_dag.py` with zero circular dependencies, a 100% arch-neutral `debug/` library (zero exemptions), and strict third-party header hygiene. See [docs/architecture.md](docs/architecture.md) for the full module diagram, ABI contracts, and lifecycle.

## Documentation

| Document | Scope |
|---|---|
| [docs/usage.md](docs/usage.md) | Build presets, static checks, Linux 6.12 (`virt`/`sifive_u`/`q35`/HVF/KVM/desktop) runs, QEMU benchmarks, and CLI/GDB examples |
| [docs/architecture.md](docs/architecture.md) | 6-module / 4-layer include DAG & header hygiene, shared `CpuState` / `SoftTlb` / `IoPortSpace` / 2 MiB THP `AddressSpace`, `AcpiBuilder` & Q35, `Machine` lifecycle, `libuv` & `HostConsole`, CMake build |
| [docs/softfp.md](docs/softfp.md) | Zero-dependency pure-C++20 IEEE 754-2008 `prism::softfp` core (plus 80-bit `Float80` x87), `Policy` & flag mapping, `AFTER_ROUNDING` vs. `BEFORE_ROUNDING` tininess, O(1) `FpDiv`/`FpSqrt`, and HardFloat fast paths |
| [docs/riscv.md](docs/riscv.md) | `riscv64` ISA matrix, `rv64_isa.def` (209) codegen & RVC, RV64FD FP, static 72-entry `CsrBank`, `PmpUnit`, `TriggerUnit` (`Sdtrig`), `Sv39`/`Sv48`/`Sv57` + `Svnapot` + `Svpbmt` + CMO MMU |
| [docs/aarch64.md](docs/aarch64.md) | `aarch64` ARMv8.0-A + `FEAT_LSE` + `FEAT_PAN` + `FEAT_CRC32` + SoftFP/HardFloat + 128-bit ASIMD/NEON, `a64_isa.def` (149) codegen, sysregs/traps, VMSAv8-64 Stage-1 MMU |
| [docs/x86_64.md](docs/x86_64.md) | `x86_64` `x86-64-v2` guest architecture, Real/Protected/Long Mode bring-up, 80-bit x87 / MMX / SSE4.2, lazy flags, 4-level paging, Q35 ACPI/xAPIC/IOAPIC, and guest `#DB` |
| [docs/jit.md](docs/jit.md) | 84-op `ir_ops.def` flat SSA IR, 4-pass optimizer & verifier, linear-scan `RegAlloc`, ARM64 & SysV `x86_64` backends, W^X `CodeCache`, RV64/AArch64/`x86_64` frontend optimizations |
| [docs/virtualization.md](docs/virtualization.md) | Platform-neutral `HypervisorVm` / `AccelExecutionEngine`, macOS Apple Silicon HVF (`hv_gic` + GICv2m), Linux ARM64 KVM (`VGIC_V3 + ITS`, in-kernel PSCI, 2 MiB THP) |
| [docs/smp.md](docs/smp.md) | Multi-arch `TbKey`, `PhysTbIndex`, `LocalVaddrCache` & sparse `JumpCache`, `SharedTbStore`, Dekker SMC shootdown, `SmpCoordinator`, RV64 HSM / AArch64 PSCI & `TLBI *IS` / `x86_64` `INIT-SIPI-SIPI` & LAPIC IPIs, WFI/`HLT` & lock hierarchy |
| [docs/interrupts.md](docs/interrupts.md) | `PlatformIrqController`, `Clint`, `Plic`, RISC-V AIA (`Aplic` & `Imsic`), ARM `Gicv3` (`GICD`/`GICR`/`ICC_*_EL1`), `Gicv3Its` (LPIs), `X86ApicController`, and `HypervisorIrqController` |
| [docs/boards.md](docs/boards.md) | `PlatformBoard`, `FdtBuilder` / `AcpiBuilder` & boot ABIs, physical memory/IRQ/FDT/ACPI maps, `PSCI 1.1`, and SoC peripherals for RV64 `virt`, ARM64 `virt`, `x86_64` `q35`, and SiFive `sifive_u` |
| [docs/virtio.md](docs/virtio.md) | Shared `VirtioBoardHost`, PCIe ECAM + MSI-X, unified `VirtioTransport` (PCI & MMIO), `AsyncIoPool`, `blk`/`rng`/`console`/`net` (`libslirp`), `gpu`/`input` (VNC), and `snd` |
| [docs/virtio-fs.md](docs/virtio-fs.md) | VirtIO-fs multi-queue, PCI BAR4 DAX shared memory window, embedded sandboxed FUSE v7.31 server, ABI translation, and persistent Alpine rootfs/desktop workflows |
| [docs/debugging.md](docs/debugging.md) | 100% arch-neutral `prism_debug` all-stop GDB RSP stub (`riscv64`, `aarch64`, `i386:x86-64`), Target XML & sysregs, breakpoints & pre/post-access watchpoints, guest hardware debug (`Sdtrig`, `#DB`, ARMv8 Debug Exceptions), HVF/KVM debug, and Capstone disassembly |
| [tests/system/README.md](tests/system/README.md) | Running `riscv-tests`, `xv6-riscv`, RISC-V, ARM64 & `x86_64` Linux 6.12 suites (JIT, HVF, KVM), multi-arch GDB system tests, and `benchmark_qemu.py` |
