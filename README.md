# `prism`

`prism` is a C++20 full-system multi-architecture emulator and hardware-accelerated VMM supporting **`riscv64`** (`--machine virt`, `--machine sifive_u`) and **`aarch64`** (`--machine virt`) on macOS ARM64, Linux ARM64, and Linux `x86_64`. It runs native ARM64 / SysV `x86_64` JIT translation (`--exec jit`), a reference flat-IR interpreter (`--exec ir-interp`), Apple Silicon `Hypervisor.framework` (`--exec hvf`), and Linux ARM64 `/dev/kvm` (`--exec kvm`), booting upstream Linux 6.12 LTS (RISC-V & ARM64) and MIT `xv6-riscv` with SMP, PCIe MSI-X, interactive TTY console, rootless user-mode networking, sandboxed VirtIO-fs, VNC graphics, audio, and all-stop multi-CPU GDB debugging.

## Supported Architecture & Platform

- **Guest Architectures (`--arch`):**
  - `riscv64` (default): `RV64GC` (`I`, `M`, `A`, `F`, `D`, `C`), `Zicsr`, `Zifencei`, `Zicntr`, `Zba`, `Zbb`, `Zbc`, `Zbs`, `Zicond`, `Zicboz`, `Zicbom`, `Smaia`, `Ssaia`, `Sstc`, `Sv39`/`Sv48`/`Sv57`, `Svnapot`, `Svpbmt`, 16-region hardware `PMP`, and `Sdtrig` (`mcontrol6` triggers).
  - `aarch64`: ARMv8.0-A + `FEAT_LSE` + `FEAT_PAN` + `FEAT_CRC32` + 128-bit ASIMD/NEON + VMSAv8-64 Stage-1 4K/16K/64K MMU (`PAN`/`TBI`/`AT`/`TLBI`), `GICv3` + `ITS` LPIs, `PL011` UART, `PL031` RTC, 62.5 MHz Generic Timer, and built-in `PSCI 1.1` / `SMCCC 1.1`.
- **Execution Engines (`--exec`):**
  - `jit` (default): Flat SSA IR -> optimizer -> linear-scan register allocator -> native **ARM64** / **SysV `x86_64`** JIT (`AsmJit`) with 4-bank inline `SoftTLB`, direct/indirect block chaining, page-granular SMC invalidation, and shared SMP `CodeCache` (`--smp 1..8`). Outperforms QEMU TCG across all 5 Linux 6.12 workloads on both `aarch64` and `riscv64` (`0.58x–0.93x`).
  - `ir-interp`: Direct flat-IR interpreter used for differential verification (`prism_diff_tests`) and debugging.
  - `hvf` (macOS Apple Silicon, `--arch aarch64`): Native hardware virtualization via `Hypervisor.framework` with macOS 15+ in-kernel `hv_gic` (GICv3 + GICv2m MSI-X), hardware breakpoints/watchpoints/single-step, and automatic ad-hoc entitlement signing (`0.51x–0.97x` vs `qemu-system-aarch64 -accel hvf`).
  - `kvm` (Linux ARM64 `/dev/kvm`, `--arch aarch64`): Native hardware virtualization with in-kernel `VGIC_V3 + VGIC_ITS` (`KVM_SIGNAL_MSI`), in-kernel `PSCI 0.2/1.x`, `KVM_CAP_ARM_NISV_TO_USER`, 2 MiB transparent huge pages (`MADV_HUGEPAGE`), and `KVM_SET_GUEST_DEBUG` (`0.95x–0.99x` vs `qemu-system-aarch64 -accel kvm`).
- **Supported Boards (`-M` / `--machine`):**
  - **`virt` (`--arch riscv64` or `--arch aarch64`, `--smp 1..8`):** QEMU `virt` compatible platform sharing a unified `VirtioBoardHost` (PCIe ECAM + MSI-X and VirtIO-MMIO v2, all 8 VirtIO 1.2 Modern devices: `blk`, `rng`, `console`/`hvc0`, `net`/`libslirp`, `fs`/FUSE+DAX, `gpu`/VNC, `input`, `snd`/CoreAudio/null/WAV):
    - On `riscv64`: `CLINT` (10 MHz), `PLIC` or **RISC-V AIA** (`--aia none|aplic|aplic-imsic`), `NS16550A` UART, `Goldfish RTC`, and `SiFive Test` finisher.
    - On `aarch64`: `GICv3` + `ITS` (or in-kernel `hv_gic` GICv2m / KVM `VGIC_V3 + VGIC_ITS`), `PL011` UART (`ttyAMA0`), `PL031` RTC, 62.5 MHz Generic Timer, and built-in `PSCI 1.1` (boots Linux `Image` directly without external firmware).
  - **`sifive_u` (`--arch riscv64`, `--smp 2..5`, default `2`):** QEMU `sifive_u` (SiFive HiFive Unleashed / FU540-C000) heterogeneous SoC with Hart 0 = E51 M-only monitor (`rv64imac`, no MMU/F/D) + Harts `1..N-1` = U54 Sv39 application cores (`satp.MODE` capped at `Sv39`), 1 MHz `CLINT`, 53-source asymmetric `PLIC` (`HART0_M_ONLY`), `SifiveUart` (UART0 `/dev/ttySIF0` & UART1), `SifivePrci`, `SifiveGpio` (`gpio-restart` pin 10 warm reboot + `gpio-poweroff` pin 11 clean shutdown), `SifiveOtp`, `SifiveCCache` L2 controller + 1.875 MiB `SifiveLimSram`, `SifivePwm` (PWM0/PWM1), `SifivePdma` (4-channel DMA), `SifiveQspi` (QSPI0 + 32 MiB JEDEC/SFDP `SpiNorFlash` `/proc/mtd`, QSPI2 + `SdSpiCard` `/dev/mmcblk0` wired to `--drive`), and `CadenceGem` + Clause-22 Gigabit PHY + `SifiveGemGxl` (`eth0`, wired to `libslirp` `--net user` / `--hostfwd`).
- **Host I/O & Debugging:**
  - `libuv`-backed host `IoEventLoop`, 2 MiB-aligned THP guest DRAM (`AlignedDramBuffer`), and `libfdt`-generated per-board Devicetree (DTB).
  - All-stop multi-CPU GDB RSP stub (`--gdb <port>`, `--gdb-nowait`) supporting `riscv64-elf-gdb` and `aarch64-elf-gdb` across JIT, IR, HVF, and KVM (software/hardware breakpoints, watchpoints `Z2`/`Z3`/`Z4`, and single-step).

## Repository Architecture

Source code under `src/` is organized into **6 cohesive domain modules** (6 CMake static libraries across 4 library layers + thin CLI entrypoint), enforced by `scripts/check_include_dag.py`:

| Layer | Module / Library | Responsibility |
|---|---|---|
| **0** | `core` (`prism_core`) | Arch-neutral contracts (`GuestArch`, `Status`, `MmioDevice`, `kMaxCpus`), `cpu/` (`CpuState`, `TrapCause`, `Watchpoint`, `JitSlowPathHelpers`), `mmu/` (`AddressSpace` + 2 MiB THP DRAM, `SoftTlb`), and isolated `arch/riscv/` & `arch/aarch64/` CPU/MMU/FP/SIMD runtime cores |
| **1** | `jit` (`prism_jit`) | Full translation & execution compiler pipeline: `ir/` (arch-neutral flat SSA IR + optimizer/interpreter), isolated `frontend/riscv/` (`rv64_isa.def`) & `frontend/aarch64/` (`a64_isa.def`), and `backend/` (arch-neutral linear-scan RegAlloc, W^X `CodeCache`, `SharedTbStore`, ARM64/`x86_64` lowering) |
| **1** | `host` (`prism_host`) | Unified host I/O & platform backends: `io/` (`libuv` `IoEventLoop`), `fs/` (sandboxed FUSE v7.31 + DAX mmap), `net/` (`libslirp` `UserNetBackend`), `display/` (RFB 3.8 `VncServer`), `audio/` (CoreAudio/null/WAV), and `virt/` (platform-neutral `HypervisorVm`/`HypervisorVcpu` + macOS `hvf/` & Linux `kvm/` backends) |
| **1** | `debug` (`prism_debug`) | Capstone guest & host disassembler, arch-neutral GDB RSP stub (`GdbTarget` / `GdbStub`), and RV64/AArch64 Target XML builders |
| **2** | `hw` (`prism_hw`) | Emulated hardware peripherals & buses grouped by domain: `intc/` (CLINT, PLIC, APLIC, IMSIC, AIA, GICv3, GICv3 ITS), `pci/` (PCIe ECAM host bridge & MSI-X), `virtio/` (unified PCI/MMIO transport, async I/O pool, 8 VirtIO backends), `sifive/` (FU540 SoC peripherals, SPI NOR/SD, Cadence GEM), and `misc/` (`ConsoleDevice`, NS16550A, PL011, Goldfish RTC, PL031) |
| **3** | `machine` (`prism_machine`) | Arch-neutral `Machine`, `PlatformBoard`, `BoardFactory`, `ArchCpu`, `CpuContext`, `ExecutionEngine`, `SmpCoordinator`, `HostConsole`, `GdbSessionController`, `accel/` (`AccelExecutionEngine`, `HypervisorIrqController`), `boot/` (ELF64/OpenSBI/ARM64 `Image` loaders & `libfdt` builder), `arch/{riscv,aarch64}/`, and `boards/{virt,sifive_u,arm_virt}/` |
| **4** | `main.cpp` (`prism`) | Thin CLI11 entrypoint |

## Building & Testing

### Prerequisites
- C++20 compiler (Apple Clang, Clang, or GCC), CMake >= 3.24, Ninja, Python 3, `pkg-config`, and [vcpkg](https://github.com/microsoft/vcpkg) with `VCPKG_ROOT` set in your environment.
- Dependencies are pinned via `vcpkg.json` (`asmjit`, `capstone`, `cli11`, `dtc`/`libfdt`, `elfio`, `fmt`, `gtest`, `libslirp`, `libuv`, `spdlog`, `unordered-dense`).

### CMake Presets

```bash
# Configure & build (RelWithDebInfo)
cmake --preset default
cmake --build --preset default --parallel

# Run all 6 layered CTest binaries (478 unit & IR-vs-JIT differential tests)
ctest --preset default --output-on-failure -j 8
```

Available presets in `CMakePresets.json`:
- `default` (`build/`, `RelWithDebInfo`)
- `debug` (`build-debug/`, `Debug`)
- `asan-ubsan` (`build-asan/`, ASan + UBSan)
- `tsan` (`build-tsan/`, ThreadSanitizer)

Local static checks (run from repo root):

```bash
python3 scripts/check_include_dag.py --verbose
python3 scripts/gen_decoder.py --input src/jit/frontend/riscv/rv64_isa.def --validate-only
python3 scripts/gen_a64_decoder.py --input src/jit/frontend/aarch64/a64_isa.def --validate-only
python3 -m unittest discover -s tests/scripts -p 'test_*.py' -v
find src tests -type f \( -name '*.hpp' -o -name '*.cpp' \) -print0 | xargs -0 clang-format --dry-run --Werror
```

## Running Linux, `xv6-riscv`, and GDB

### Interactive Linux 6.12 LTS (`riscv64` & `aarch64`)

```bash
# RISC-V: fetch upstream Alpine Linux 6.12 LTS + BusyBox initramfs + ext4 disk into tmp/linux/
./scripts/linux.py fetch
./scripts/linux.py run --smp 3 --share ./src:src:ro --hostfwd tcp::8080-:80 --stats

# ARM64: fetch Alpine Linux 6.12 LTS aarch64 into tmp/linux-arm64/
./scripts/linux.py fetch --arch aarch64
./scripts/linux.py run --arch aarch64 --smp 4 --stats                 # JIT
./scripts/linux.py run --arch aarch64 --exec hvf --smp 4 --stats      # macOS Apple Silicon HVF
./scripts/linux.py run --arch aarch64 --exec kvm --smp 4 --stats      # Linux ARM64 /dev/kvm

# Head-to-head benchmarks against QEMU (JIT / HVF / KVM)
./scripts/linux.py bench --arch aarch64 --runs 3                      # JIT vs QEMU TCG
./scripts/linux.py bench --arch aarch64 --exec hvf --runs 3           # HVF vs QEMU -accel hvf
./scripts/linux.py bench --arch aarch64 --exec kvm --runs 3           # KVM vs QEMU -accel kvm
./scripts/linux.py bench --arch riscv64 --runs 3                      # RV64 JIT vs QEMU TCG

# Optional: fetch Debian 6.12 kernel for SiFive HiFive Unleashed and boot 3-hart heterogeneous Linux (/dev/ttySIF0, GEM eth0, SD /dev/mmcblk0, SPI NOR mtd0, PWM0/1)
./scripts/linux.py fetch --sifive
./scripts/linux.py run --machine sifive_u --smp 3 --hostfwd tcp::8080-:80

# Boot 2-hart SMP Linux with RISC-V AIA (APLIC + IMSIC) and per-queue VirtIO-PCI MSI-X
./scripts/linux.py run --smp 2 --aia aplic-imsic
# Inspect MSI-X & APLIC-MSI interrupts inside Linux: cat /proc/interrupts

# Optional: build and boot a persistent CLI Alpine ext4 rootfs
./scripts/linux.py fetch --rootfs
./scripts/linux.py run --rootfs --smp 3

# Optional: build and boot a standalone graphical Alpine X11/JWM desktop rootfs over VNC (enables --audio auto)
./scripts/linux.py fetch --desktop
./scripts/linux.py run --desktop --vnc 5900,password=prism --display 1024x768
# Connect on macOS Screen Sharing: open vnc://:prism@127.0.0.1:5900
# Test audio inside the desktop terminal: speaker-test -t sine -f 440 -l 1
```

Inside interactive TTY mode: `Ctrl-A x` exits immediately, `Ctrl-A a` sends literal `0x01`, `Ctrl-A h` prints help, and `poweroff -f` / `reboot -f` trigger clean shutdown / warm reboot via OpenSBI SRST.

### Direct CLI Examples

```bash
# Run a bare-metal / riscv-tests ELF with HTIF exit detection
./build/prism --kernel path/to/rv64ui-p-add --htif --stats

# Attach GDB on TCP port 1234 (pauses at entry; pass --gdb-nowait to run immediately)
./build/prism --bios fw_dynamic.bin --kernel Image --initrd initramfs.cpio.gz --smp 3 --gdb 1234
# In another terminal:
riscv64-elf-gdb -ex "target remote :1234"
```

Useful debugging flags: `--trace tb,trap,irq` (or `all`), `--dump-ir`, `--dump-asm`, `--stats`, `--inline-stats`, `--dtb-dump <path>`, `--exec ir-interp`.

## Documentation

Detailed architectural and subsystem design references live under `docs/`:

| Document | Scope |
|---|---|
| [docs/architecture.md](docs/architecture.md) | 6-module / 4-layer include DAG & header hygiene, shared `CpuState` / `SoftTlb` / 2 MiB THP `AddressSpace`, `Machine` lifecycle & warm reboot, `libuv` `IoEventLoop` & `HostConsole`, modular CMake & presets |
| [docs/softfp.md](docs/softfp.md) | Zero-dependency pure-C++20 IEEE 754-2008 `prism::softfp` core, `Policy` & flag mapping, `AFTER_ROUNDING` vs. `BEFORE_ROUNDING` tininess, O(1) `FpDiv`/`FpSqrt`, and RV64/ARMv8 HardFloat fast paths |
| [docs/riscv.md](docs/riscv.md) | `riscv64` ISA matrix, `rv64_isa.def` (209) codegen & RVC, RV64FD `SoftFp` + hardfloat fast path, static 72-entry `CsrBank`, `PmpUnit`, `TriggerUnit` (`Sdtrig`), `Sv39`/`Sv48`/`Sv57` + `Svnapot` + `Svpbmt` + CMO MMU |
| [docs/aarch64.md](docs/aarch64.md) | `aarch64` ARMv8.0-A + `FEAT_LSE` + `FEAT_PAN` + `FEAT_CRC32` + SoftFP/HardFloat + 128-bit ASIMD/NEON, `a64_isa.def` (149) codegen, `A64SysRegBank` / SP banking / traps, VMSAv8-64 Stage-1 4K/16K/64K MMU |
| [docs/jit.md](docs/jit.md) | 86-op `ir_ops.def` flat SSA IR, 4-pass optimizer (5 reg-cache banks) & verifier, folding / linear-scan `RegAlloc` / trampoline ABI, ARM64 & SysV `x86_64` lowering, W^X `CodeCache`, frontend & micro-arch optimizations |
| [docs/virtualization.md](docs/virtualization.md) | Platform-neutral `HypervisorVm` / `AccelExecutionEngine` / `AccelStartupBarrier`, macOS Apple Silicon HVF (`hv_gic` + GICv2m, `ISV=0`, `codesign`), Linux ARM64 KVM (`VGIC_V3 + ITS`, in-kernel PSCI, `FlushPendingMmio`, 2 MiB THP) |
| [docs/smp.md](docs/smp.md) | Multi-arch `TbKey`, `PhysTbIndex`, `LocalVaddrCache` & sparse `JumpCache`, `SharedTbStore`, Dekker SMC shootdown, `SmpCoordinator` safepoints, secondary CPU power-off, `TLBI *IS` / `IC IALLUIS`, unified WFI & global lock hierarchy |
| [docs/interrupts.md](docs/interrupts.md) | `PlatformIrqController`, `Clint`, `Plic` (`SYMMETRIC_MS` & `HART0_M_ONLY`), RISC-V AIA (`Aplic` Direct/MSI & `Imsic`), ARM `Gicv3` (`GICD`/`GICR`/`ICC_*_EL1`), `Gicv3Its` (12 commands & LPIs), and `HypervisorIrqController` |
| [docs/boards.md](docs/boards.md) | `PlatformBoard`, `FdtBuilder` & ELF64 / OpenSBI / ARM64 `Image` boot ABIs, physical memory/IRQ/FDT maps, `PSCI 1.1`, and SoC peripherals for RV64 `virt`, ARM64 `virt`, and SiFive `sifive_u` (FU540) |
| [docs/virtio.md](docs/virtio.md) | Shared `VirtioBoardHost`, PCIe ECAM + MSI-X, unified `VirtioTransport` (PCI & MMIO), `AsyncIoPool` & `VirtioAsyncDispatcher`, `blk`/`rng`/`console`/`net` (`libslirp`), `gpu`/`input` (`VncServer` RFB 3.8 + VncAuth + Hextile), and `snd` (`HostAudioBackend`) |
| [docs/virtio-fs.md](docs/virtio-fs.md) | VirtIO-fs multi-queue (`1..16`), PCI BAR4 DAX shared memory window (`DaxWindow`, `FUSE_SETUPMAPPING`), embedded sandboxed FUSE v7.31 server, ABI translation, and persistent Alpine rootfs/desktop workflows |
| [docs/debugging.md](docs/debugging.md) | Multi-arch (`riscv64` & `aarch64`) all-stop GDB RSP stub, Target XML & AArch64 sysregs/SP banking, breakpoints & pre-access watchpoints (incl. MMU-OFF & `Sdtrig`), HVF/KVM hardware debug, and Capstone disassembly |
| [tests/system/README.md](tests/system/README.md) | Running `riscv-tests`, `xv6-riscv`, RISC-V & ARM64 Linux 6.12 suites (JIT, HVF, KVM), RV64 & AArch64 GDB system tests, and `scripts/linux.py bench` |
