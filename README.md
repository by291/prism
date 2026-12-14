# `prism`

`prism` is a C++20 full-system multi-architecture emulator and hardware-accelerated VMM supporting **`riscv64`** (`virt`, `sifive_u`) and **`aarch64`** (`virt`) on macOS ARM64, Linux ARM64, and Linux `x86_64`.

## Highlights

- **Guest Architectures (`--arch`):**
  - **`riscv64`** (default): `RV64GC` + Bitmanip (`Zba/Zbb/Zbc/Zbs`) + `Zicond`/`Zicboz`/`Zicbom`/`Zicntr`/`Sstc` + `AIA` (`Smaia`/`Ssaia`) + `Sv39`/`Sv48`/`Sv57` (`Svnapot`, `Svpbmt`), 16-region `PMP`, and `Sdtrig`.
  - **`aarch64`**: ARMv8.0-A + `FEAT_LSE` + `FEAT_PAN` + `FEAT_CRC32` + 128-bit ASIMD/NEON + VMSAv8-64 4K/16K/64K MMU, `GICv3` + `ITS` LPIs, `PL011`/`PL031`, Generic Timer, and built-in `PSCI 1.1`.
- **Execution Engines (`--exec`):**
  - **`jit`** (default): Flat SSA IR -> optimizer -> linear-scan RegAlloc -> native **ARM64** / **SysV `x86_64`** JIT (`AsmJit`) with 4-bank inline `SoftTLB` and shared SMP `CodeCache` (`0.58x–0.93x` vs. QEMU TCG across Linux 6.12 workloads).
  - **`hvf`** / **`kvm`** (`--arch aarch64`): Native hardware virtualization via macOS Apple Silicon `Hypervisor.framework` (`hv_gic` + GICv2m, `0.51x–0.97x` vs. QEMU HVF) and Linux ARM64 `/dev/kvm` (`VGIC_V3 + ITS`, in-kernel PSCI, 2 MiB THP, `0.95x–0.99x` vs. QEMU KVM).
  - **`ir-interp`**: Reference flat-IR interpreter for differential verification and debugging.
- **Boards & Peripherals (`-M` / `--machine`):**
  - **`virt`** (`riscv64` & `aarch64`, `--smp 1..8`): QEMU `virt`-compatible platform with unified PCIe MSI-X / MMIO VirtIO 1.2 (`blk`, `rng`, `console`, `net`/`libslirp`, `fs`/FUSE+DAX, `gpu`/VNC, `input`, `snd`), booting upstream Linux 6.12 LTS and MIT `xv6-riscv`.
  - **`sifive_u`** (`riscv64`, `--smp 2..5`): Heterogeneous FU540 SoC (E51 monitor + U54 `Sv39` cores, Cadence GEM Ethernet, QSPI SPI NOR & SD, PWM, GPIO reboot/poweroff).
- **Debugging & Runtime:** All-stop multi-CPU GDB RSP stub (`riscv64-elf-gdb` & `aarch64-elf-gdb` across JIT/IR/HVF/KVM), `libuv` host I/O loop, interactive TTY console (`Ctrl-A x`), and zero-dependency pure-C++20 IEEE-754 SoftFP + HardFloat fast paths.

## Quick Start

Requires a C++20 compiler, CMake >= 3.24, Ninja, Python 3, `pkg-config`, and `vcpkg` (`VCPKG_ROOT` set).

```bash
# Build and run all 478 unit & IR-vs-JIT differential tests
cmake --preset default
cmake --build --preset default --parallel
ctest --preset default --output-on-failure -j 8

# Boot upstream Alpine Linux 6.12 LTS (RISC-V or ARM64)
./scripts/linux.py fetch && ./scripts/linux.py run --smp 3
./scripts/linux.py fetch --arch aarch64 && ./scripts/linux.py run --arch aarch64 --smp 4
```

See [docs/usage.md](docs/usage.md) for all presets, static checks, HVF/KVM/SiFive/AIA/VNC/desktop workflows, QEMU benchmarks, and direct CLI/GDB examples.

## Architecture

`src/` is structured into **6 static libraries across 4 strict layers** (`core` <- `jit`/`host`/`debug` <- `hw` <- `machine` <- `main.cpp`), enforced by `scripts/check_include_dag.py` with zero circular dependencies and strict third-party header hygiene. See [docs/architecture.md](docs/architecture.md) for the full module diagram, ABI contracts, and lifecycle.

## Documentation

| Document | Scope |
|---|---|
| [docs/usage.md](docs/usage.md) | Build presets, static checks, Linux 6.12 (`virt`/`sifive_u`/HVF/KVM/desktop) runs, QEMU benchmarks, and CLI/GDB examples |
| [docs/architecture.md](docs/architecture.md) | 6-module / 4-layer include DAG & header hygiene, shared `CpuState` / `SoftTlb` / 2 MiB THP `AddressSpace`, `Machine` lifecycle, `libuv` & `HostConsole`, CMake build |
| [docs/softfp.md](docs/softfp.md) | Zero-dependency pure-C++20 IEEE 754-2008 `prism::softfp` core, `Policy` & flag mapping, `AFTER_ROUNDING` vs. `BEFORE_ROUNDING` tininess, O(1) `FpDiv`/`FpSqrt`, and HardFloat fast paths |
| [docs/riscv.md](docs/riscv.md) | `riscv64` ISA matrix, `rv64_isa.def` (209) codegen & RVC, RV64FD FP, static 72-entry `CsrBank`, `PmpUnit`, `TriggerUnit` (`Sdtrig`), `Sv39`/`Sv48`/`Sv57` + `Svnapot` + `Svpbmt` + CMO MMU |
| [docs/aarch64.md](docs/aarch64.md) | `aarch64` ARMv8.0-A + `FEAT_LSE` + `FEAT_PAN` + `FEAT_CRC32` + SoftFP/HardFloat + 128-bit ASIMD/NEON, `a64_isa.def` (149) codegen, sysregs/traps, VMSAv8-64 Stage-1 MMU |
| [docs/jit.md](docs/jit.md) | 86-op `ir_ops.def` flat SSA IR, 4-pass optimizer & verifier, linear-scan `RegAlloc`, ARM64 & SysV `x86_64` backends, W^X `CodeCache`, frontend & micro-arch optimizations |
| [docs/virtualization.md](docs/virtualization.md) | Platform-neutral `HypervisorVm` / `AccelExecutionEngine`, macOS Apple Silicon HVF (`hv_gic` + GICv2m), Linux ARM64 KVM (`VGIC_V3 + ITS`, in-kernel PSCI, 2 MiB THP) |
| [docs/smp.md](docs/smp.md) | Multi-arch `TbKey`, `PhysTbIndex`, `LocalVaddrCache` & sparse `JumpCache`, `SharedTbStore`, Dekker SMC shootdown, `SmpCoordinator`, `TLBI *IS` / `IC IALLUIS`, WFI & lock hierarchy |
| [docs/interrupts.md](docs/interrupts.md) | `PlatformIrqController`, `Clint`, `Plic`, RISC-V AIA (`Aplic` & `Imsic`), ARM `Gicv3` (`GICD`/`GICR`/`ICC_*_EL1`), `Gicv3Its` (LPIs), and `HypervisorIrqController` |
| [docs/boards.md](docs/boards.md) | `PlatformBoard`, `FdtBuilder` & boot ABIs, physical memory/IRQ/FDT maps, `PSCI 1.1`, and SoC peripherals for RV64 `virt`, ARM64 `virt`, and SiFive `sifive_u` |
| [docs/virtio.md](docs/virtio.md) | Shared `VirtioBoardHost`, PCIe ECAM + MSI-X, unified `VirtioTransport` (PCI & MMIO), `AsyncIoPool`, `blk`/`rng`/`console`/`net` (`libslirp`), `gpu`/`input` (VNC), and `snd` |
| [docs/virtio-fs.md](docs/virtio-fs.md) | VirtIO-fs multi-queue, PCI BAR4 DAX shared memory window, embedded sandboxed FUSE v7.31 server, ABI translation, and persistent Alpine rootfs/desktop workflows |
| [docs/debugging.md](docs/debugging.md) | Multi-arch all-stop GDB RSP stub, Target XML & AArch64 sysregs/SP banking, breakpoints & watchpoints (`Sdtrig`, MMU-OFF, HVF/KVM hardware debug), and Capstone disassembly |
| [tests/system/README.md](tests/system/README.md) | Running `riscv-tests`, `xv6-riscv`, RISC-V & ARM64 Linux 6.12 suites (JIT, HVF, KVM), RV64 & AArch64 GDB system tests, and `benchmark_qemu.py` |
