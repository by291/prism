# `prism`

`prism` is a C++20 full-system multi-architecture JIT emulator (currently implementing RV64 boards `--machine virt` and `--machine sifive_u`) on macOS ARM64, Linux ARM64, and Linux `x86_64`. It boots upstream OpenSBI + Linux 6.12 LTS (Alpine `linux-lts` + BusyBox / persistent Alpine ext4 rootfs & X11 desktop on `virt`, plus an on-demand Debian 6.12 kernel for `sifive_u`) and MIT `xv6-riscv` across homogeneous or heterogeneous SMP harts, with an interactive TTY console, rootless user-mode networking, sandboxed VirtIO-fs host directory sharing, and a multi-hart GDB remote stub.

## Supported Architecture & Platform

- **Guest Architectures (`--arch`):**
  - `riscv64` (default): `RV64GC` (`I`, `M`, `A`, `F`, `D`, `C`), `Zicsr`, `Zifencei`, `Zicntr`, `Zba`, `Zbb`, `Zbc`, `Zbs`, `Zicond`, `Zicboz`, `Zicbom`, `Smaia`, `Ssaia`, `Sstc`, `Sv39`/`Sv48`/`Sv57`, `Svnapot`, `Svpbmt`, 16-region hardware `PMP`, and `Sdtrig` (`mcontrol6` triggers).
  - `aarch64` (roadmap Projects 2–4; multi-arch runtime foundation complete).
- **Execution Engines (`--exec`):**
  - `jit` (default): Flat SSA IR -> optimizer -> linear-scan register allocator -> native **ARM64** / **SysV `x86_64`** JIT (`AsmJit`) with 4-bank inline `SoftTLB`, direct/indirect block chaining, page-granular SMC invalidation, and shared SMP `CodeCache` (`--smp 1..8`).
  - `ir-interp`: Direct flat-IR interpreter used for differential verification (`prism_diff_tests`) and debugging.
- **Supported Boards (`-M` / `--machine`):**
  - **`virt` (default, `--smp 1..8`):** QEMU `virt` compatible platform with `CLINT` (10 MHz), `PLIC` or **RISC-V AIA** (`--aia none|aplic|aplic-imsic`: dual-domain M/S `APLIC` Direct/MSI modes + per-hart M/S `IMSIC`), `NS16550A` UART, `Goldfish RTC`, `SiFive Test` finisher (poweroff & true warm reboot / `--no-reboot`), PCIe ECAM Host Bridge with **MSI-X** (`--virtio-transport pci|mmio`, default `pci`), and VirtIO 1.2 Modern devices: `VirtIO-blk` (async worker pool), `VirtIO-rng`, `VirtIO-console` (`hvc0` + `SIGWINCH` live resize), `VirtIO-net` (rootless `libslirp` NAT/DHCP/DNS + `--hostfwd`), `VirtIO-fs` (`--share`, embedded sandboxed FUSE v7.31 server, up to 16 PCI / 4 MMIO mounts), `VirtIO-GPU` 2D + `VirtIO-Input` (zero-dependency RFB 3.8 VNC server with `VncAuth` + Hextile, `--vnc`/`--display`), and `VirtIO-snd` (macOS CoreAudio `AudioQueue`, paced `null`, and `wav:<path>` capture, `--audio`).
  - **`sifive_u` (`--smp 2..5`, default `2`):** QEMU `sifive_u` (SiFive HiFive Unleashed / FU540-C000) heterogeneous SoC with Hart 0 = E51 M-only monitor (`rv64imac`, no MMU/F/D) + Harts `1..N-1` = U54 Sv39 application cores (`satp.MODE` capped at `Sv39`), 1 MHz `CLINT`, 53-source asymmetric `PLIC` (`HART0_M_ONLY`), `SifiveUart` (UART0 `/dev/ttySIF0` & UART1), `SifivePrci`, `SifiveGpio` (`gpio-restart` pin 10 warm reboot + `gpio-poweroff` pin 11 clean shutdown), `SifiveOtp`, `SifiveCCache` L2 controller + 1.875 MiB `SifiveLimSram`, `SifivePwm` (PWM0/PWM1), `SifivePdma` (4-channel DMA), `SifiveQspi` (QSPI0 + 32 MiB JEDEC/SFDP `SpiNorFlash` `/proc/mtd`, QSPI2 + `SdSpiCard` `/dev/mmcblk0` wired to `--drive`), and `CadenceGem` + Clause-22 Gigabit PHY + `SifiveGemGxl` (`eth0`, wired to `libslirp` `--net user` / `--hostfwd`).
- **Host I/O & Debugging:**
  - `libuv`-backed host `IoEventLoop` and `libfdt`-generated per-board Devicetree (DTB).
  - All-stop multi-hart GDB RSP stub (`--gdb <port>`, `--gdb-nowait`) with heterogeneous ISA support, software breakpoints, and hardware watchpoints (`Z2`/`Z3`/`Z4`).

## Repository Architecture

Source code under `src/` is organized into **6 cohesive domain modules** (6 CMake static libraries across 4 library layers + thin CLI entrypoint), enforced by `scripts/check_include_dag.py`:

| Layer | Module / Library | Responsibility |
|---|---|---|
| **0** | `core` (`prism_core`) | Arch-neutral contracts (`GuestArch`, `Status`, `MmioDevice`, `kMaxCpus`), `cpu/` (`CpuState`, `TrapCause`, `Watchpoint`, `JitSlowPathHelpers`), `mmu/` (`AddressSpace`, `SoftTlb`), and isolated `arch/riscv/` (`IsaConfig`, `CsrBank`, `PmpUnit`, `TriggerUnit`, `Mmu`, C-ABI & SoftFloat-3 helpers) |
| **1** | `jit` (`prism_jit`) | Full translation & execution compiler pipeline: `ir/` (arch-neutral flat SSA IR + optimizer/interpreter), `frontend/riscv/` (declarative RV64/RVC decoder from `rv64_isa.def` + extension translators), and `backend/` (arch-neutral linear-scan RegAlloc, W^X `CodeCache`, `SharedTbStore`, ARM64/`x86_64` lowering) |
| **1** | `host` (`prism_host`) | Unified host I/O & platform backends + abstract contracts: `io/` (`libuv` `IoEventLoop`), `fs/` (sandboxed FUSE v7.31 + DAX mmap), `net/` (`NetBackend` + `libslirp` `UserNetBackend`), `display/` (`DisplaySink` + `evdev` + RFB 3.8 `VncServer`), and `audio/` (`AudioSink` + CoreAudio/null/WAV `HostAudioBackend`) |
| **1** | `debug` (`prism_debug`) | Capstone guest & host disassembler, arch-neutral GDB RSP stub (`GdbTarget` / `GdbStub`), and Target XML helpers |
| **2** | `hw` (`prism_hw`) | Emulated hardware peripherals & buses grouped by domain: `intc/` (CLINT, PLIC, APLIC, IMSIC, AIA), `pci/` (PCIe ECAM host bridge & MSI-X), `virtio/` (unified PCI/MMIO transport, async I/O pool, 8 VirtIO backends), `sifive/` (FU540 SoC peripherals, SPI NOR/SD, Cadence GEM), and `misc/` (`ConsoleDevice`, NS16550A UART, Goldfish RTC) |
| **3** | `machine` (`prism_machine`) | Arch-neutral `Machine`, `PlatformBoard`, `BoardFactory`, `ArchCpu`, `CpuContext`, `ExecutionEngine`, `SmpCoordinator`, `HostConsole`, `GdbSessionController`, `boot/` (ELF64/OpenSBI loader & generic `libfdt` builder), `arch/riscv/` (`RiscvCpu`), and self-contained `boards/virt/` & `boards/sifive_u/` (`*_map`, `*_fdt`, `*_board`) |
| **4** | `main.cpp` (`prism`) | Thin CLI11 entrypoint |

## Building & Testing

### Prerequisites
- C++20 compiler (Apple Clang, Clang, or GCC), CMake >= 3.24, Ninja, Python 3, `pkg-config`, and [vcpkg](https://github.com/microsoft/vcpkg) with `VCPKG_ROOT` set in your environment.
- Dependencies are pinned via `vcpkg.json` (`asmjit`, `berkeley-softfloat-riscv`, `capstone`, `cli11`, `dtc`/`libfdt`, `elfio`, `fmt`, `gtest`, `libslirp`, `libuv`, `spdlog`, `unordered-dense`).

### CMake Presets

```bash
# Configure & build (RelWithDebInfo)
cmake --preset default
cmake --build --preset default --parallel

# Run all 6 layered CTest binaries (420 unit & IR-vs-JIT differential tests)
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
python3 -m unittest discover -s tests/scripts -p 'test_*.py' -v
find src tests -type f \( -name '*.hpp' -o -name '*.cpp' \) -print0 | xargs -0 clang-format --dry-run --Werror
```

## Running Linux, `xv6-riscv`, and GDB

### Interactive Linux 6.12 LTS

```bash
# Fetch upstream Alpine Linux 6.12 LTS + BusyBox initramfs + ext4 test disk into tmp/linux/
./scripts/linux.py fetch

# Boot 3-hart SMP Linux on QEMU virt with user-mode networking, host directory share, and exit stats
./scripts/linux.py run --smp 3 --share ./src:src:ro --hostfwd tcp::8080-:80 --stats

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
| [docs/architecture.md](docs/architecture.md) | 6-module / 4-layer include DAG & multi-arch hygiene, `Machine`/`PlatformBoard`/`ArchCpu`/`CpuContext` lifecycle, warm reboot & teardown order, `libuv` `IoEventLoop` & `HostConsole`, `libfdt` & OpenSBI boot ABI, modular CMake & presets |
| [docs/isa-and-mmu.md](docs/isa-and-mmu.md) | RV64 extension matrix, `rv64_isa.def` declarative decoder codegen, static `CsrBank`/`PmpUnit`/`TriggerUnit`, `Sv39`/`Sv48`/`Sv57` + `Svnapot` + `Svpbmt` + CMO, 4-bank `SoftTLB` & `AddressSpace` |
| [docs/jit-compiler.md](docs/jit-compiler.md) | `ir_ops.def` flat SSA IR, 4-pass optimizer & verifier, shared folding / linear-scan `RegAlloc` / trampoline ABI, native ARM64 & SysV `x86_64` lowering, W^X `CodeCache` |
| [docs/smp-and-concurrency.md](docs/smp-and-concurrency.md) | Unified `TbKey` & `JitExecutionEngine<StorePolicy>`, `SharedTbStore`, wait-free Dekker SMC shootdown, `SmpCoordinator` safepoint barrier, unified WFI scheduling, and global lock-ordering table |
| [docs/devices-and-networking.md](docs/devices-and-networking.md) | QEMU `virt` memory/IRQ map, platform MMIO peripherals, `VirtioMmioDevice` v2 & `VirtqChain`, `AsyncIoPool` & `VirtioAsyncDispatcher`, `VirtioBlk`/`Rng`/`Console`, and rootless `libslirp` networking |
| [docs/virtio-fs.md](docs/virtio-fs.md) | Embedded sandboxed FUSE v7.31 server (`FuseCodec`, O(1) `SandboxInodeTable`, lock-split `FuseHandleTable`), `dir_fd` + `O_NOFOLLOW` confinement, lock-free `OPENDIR`, ABI translation, and persistent Alpine rootfs |
| [docs/debugging.md](docs/debugging.md) | Multi-hart all-stop GDB RSP stub, static-CSR-driven Target XML, breakpoints, pre-access hardware watchpoints (`Z2`–`Z4`) & `lr`/`sc` preservation, `Sdtrig` priority, and Capstone disassembly |
| [docs/roadmap.md](docs/roadmap.md) | Completed engineering milestones & verification history |
| [tests/system/README.md](tests/system/README.md) | Running `riscv-tests`, `xv6-riscv` (1-hart / 3-hart SMP), Linux 6.12 boot/net/fs/rootfs suites, GDB system tests, and `scripts/linux.py bench` |
