# Platforms, Boards, Boot ABIs, Devicetree, ACPI & SoC Peripherals

This document specifies `prism` `0.2.0`'s polymorphic `PlatformBoard` contract and decentralized `BoardDescriptor` registry (`src/machine/platform_board.hpp`), shared `FdtBuilder` / `AcpiBuilder` and boot loaders (`src/machine/boot/`), shared `hw/misc/` primitives, and the complete physical memory maps, I/O port maps, IRQ/GSI tables, Devicetree/ACPI topologies, firmware/PSCI interfaces, and non-VirtIO SoC peripherals of all **4** supported boards:

1. **RISC-V QEMU `virt`** (`--arch riscv64 --machine virt`)
2. **ARM64 QEMU `virt`** (`--arch aarch64 --machine virt`)
3. **SiFive HiFive Unleashed `sifive_u`** (`--arch riscv64 --machine sifive_u`, FU540-C000 heterogeneous SoC)
4. **`x86_64` QEMU `q35`** (`--arch x86_64 --machine q35`, Intel Q35/ICH9 PCIe platform)

For interrupt controllers (`Clint`, `Plic`, RISC-V AIA, `Gicv3` & `ITS`, `X86ApicController`, `HypervisorIrqController`), see [docs/interrupts.md](interrupts.md). For PCIe ECAM + VirtIO 1.2 + host I/O backends, see [docs/virtio.md](virtio.md) and [docs/virtio-fs.md](virtio-fs.md).

---

## 1. `PlatformBoard`, Decentralized `BoardDescriptor`, Shared Helpers & Boot ABIs

### `PlatformBoard` & QEMU `MachineClass`-Style `BoardDescriptor` (`src/machine/platform_board.hpp`, `board_factory.{hpp,cpp}`)

`PlatformBoard` is strictly arch-neutral (zero `core/arch/*` or `hw/intc/*` includes):
- **Identity & heterogeneous SMP:** `Arch()`, `Kind()`, `Name()`, `CpuCount()`, `CpuIsaProfile(cpu_id)` (`uint8_t` packed into `TbKey::flags` so mixed-ISA boards share `SharedTbStore` safely), `PrimaryAppCpuId()` (`0` on `virt`/`arm_virt`/`q35`, `1` on `sifive_u` for GDB Target XML), `DefaultBootCmdline()`.
- **CPU, IRQ & timer hooks:** `CreateArchCpu(...)`, `SyncCpuIrqLines(...)`, `TimerNow()`, `TimerFreqHz()`, `TimerIsWallClock()`, `AdvanceTimerTicks()`, `AdvanceTimerTo()`, `CpuTimerCompare(cpu_id, cmp_out)` (`true` on RV64 CLINT; `false` on AArch64/`x86_64` where comparators live in `A64SysRegBank` / `X86ApicController`), lock-free `HasPendingWfiIrq(...)`.
- **Host-exit & lifecycle hooks:** `HasHostExitHook(enable_htif)` / `PollHostExit(enable_htif, exit_code_out)` (decoupling RV64 HTIF `tohost` from `Machine`), `PrimaryConsole()` (`ConsoleDevice*`), `AttachEventLoop()`/`DetachEventLoop()`, `BindHostBackends(NetBackend*, DisplaySink*)`, `ResetDevices()`, `HasInFlightAsyncIo()`, `DrainAsyncIo()`, `ShutdownAsyncIo()`, `ReloadBootImages()`, `BootInfo()` (`PlatformBootInfo{entry_pc, dtb_addr, fw_dynamic_info_addr, tohost_addr, secondary_start_off, arch_boot_args[4]}`), plus `PlatformBoardConfig::{external_irq_ctrl, in_kernel_gic}` for HVF/KVM.
- **Decentralized `BoardDescriptor`:** Each concrete board (`VirtBoard`, `SifiveUBoard`, `ArmVirtBoard`, `X86Q35Board`) defines its own static `Descriptor()` and `ValidateConfig()` inside its own translation unit. `BoardDescriptor` captures only universal axes:
  - `arch`, `kind`, `name`
  - `min_cpus`, `max_cpus`, `default_cpus`
  - `exec_modes` (`std::span<const MachineConfig::ExecMode>`) and `virtio_transports` (`std::span<const VirtioTransportMode>`, empty = no VirtIO)
  - `validate_fn` (delegating board-unique options like `--bios`, `--dtb-dump`, `--aia`, `--htif`, and `--isa`) and `create_fn`
- **`board_factory.cpp` Registry:** Contains only a 4-entry table of `&<Board>::Descriptor()`, dispatching `FindBoardDescriptor`, `DefaultCpuCountForBoard`, `ValidateBoardConfig`, and `CreateBoard` before any host sockets, VNC, audio, or hypervisor VMs are allocated.

| Board (`--arch` / `--machine`) | `--smp` (default) | `--exec` Modes | VirtIO Transports | Board-Owned Rejections |
|---|---|---|---|---|
| `riscv64` / `virt` | `1..8` (`1`) | `jit`, `ir-interp` | `pci`, `mmio` | Validates `--isa` via `ValidateRiscvIsaProfile` |
| `riscv64` / `sifive_u` | `2..5` (`2`) | `jit`, `ir-interp` | *(none)* | Rejects `--aia`, `--vnc`, `--share`, `--audio`, `--console virtio`, `--virtio-transport`; validates `--isa` |
| `aarch64` / `virt` | `1..8` (`1`) | `jit`, `ir-interp`, `hvf`, `kvm` | `pci`, `mmio` | Rejects `--htif`, `--bios`, `--aia` |
| `x86_64` / `q35` | `1..8` (`1`) | `jit`, `ir-interp` | `pci` | Rejects `--htif`, `--bios`, `--dtb-dump`, `--aia`, `--virtio-transport mmio` |

### Shared Platform & `hw/misc/` Primitives

- **`ComputeDramBytes` (`src/machine/platform_config.hpp`):** Shared MiB-to-bytes conversion checking zero size, `size_t` multiplication overflow, and board `max_dram_bytes`.
- **`SystemCounter` (`src/hw/misc/system_counter.{hpp,cpp}`):** Thread-safe 64-bit monotonic counter supporting deterministic tick mode (bare-metal tests) and host `steady_clock` wall-clock mode (portable 64-bit scaling without `__int128`, immutable `wall_clock_epoch_ns_` rebase on reset). Shared by `Clint` (`10 MHz` / `1 MHz`), `ArmVirtBoard` (`62.5 MHz`), and `X86Q35Board` (`1,000 MHz` invariant TSC).
- **`RtcAlarmTimer` (`src/hw/misc/rtc_alarm_timer.{hpp,cpp}`):** Generation-tagged, 24h-clamped, out-of-lock one-shot alarm timer coordinator with `pending_timer_ops_` + `timer_op_cv_` drain barrier, shared by `GoldfishRtc`, `Pl031`, and `X86CmosRtc`.
- **`SerialFifoCore` (`src/hw/misc/serial_fifo_core.hpp`):** Bounded RX FIFO + out-of-lock TX callback copy helper shared by `Uart16550`, `Pl011`, and `SifiveUart`.

### `FdtBuilder`, `AcpiBuilder` & Boot Loaders (`src/machine/boot/`)

- **`FdtBuilder` (`fdt_builder.{hpp,cpp}`):** Wraps `libfdt`'s O(N) Sequential Write API (`fdt_create` → `fdt_begin_node`/`fdt_property`/`fdt_end_node` → `fdt_finish` → `fdt_check_full`), growing dynamically from `4 KiB` to `16 MiB`, tracking node nesting depth and root uniqueness, using a non-null sentinel for 0-length properties (UBSan-clean), and finalizing idempotently on a copy in `Finish() const`.
- **`AcpiBuilder` (`acpi_builder.{hpp,cpp}`):** Zero-dependency, arch-neutral ACPI 6.4 SDT/RSDP v2/XSDT serializer and AML bytecode encoder (`AmlBuilder`, `AmlResourceBuilder`) consumed by `BuildX86Q35AcpiTables` (see §5).
- **Shared boot helpers (`boot_loader.{hpp,cpp}`):** `IsElfFile`, `GetFileSizeBytes`, and `LoadRawBinary` shared by OpenSBI, ARM64 `Image`, and `x86_64` `bzImage` loaders.
- **Boot ABIs:**
  1. **Bare-Metal ELF64 (`LoadElf64`, `elf_loader.{hpp,cpp}`):** Supports `EM_RISCV`, `EM_AARCH64`, and `EM_X86_64`, loading `PT_LOAD` segments + `.bss` zero-fill into DRAM and extracting `entry_pc` + optional `.symtab` `tohost`.
  2. **RISC-V OpenSBI `fw_dynamic` (`--bios`):** Auto-detects ELF64 vs flat binary for `--bios` (`0x8000'0000`, `<= 2 MiB`) and `--kernel` (`0x8020'0000`), places DTB v17 `2 MiB`-aligned near top of DRAM (`ram >= 4 MiB`), places `--initrd` `4 KiB`-aligned directly below DTB, writes the 48-byte OpenSBI v2 `FwDynamicInfo` (`"OSBI"`, `version = 2`, `next_mode = S`, `boot_hart = ~0ULL` on `virt` or `1` on `sifive_u`) immediately above DTB, enters M-mode with `a0 = cpu_id`, `a1 = dtb_addr`, `a2 = fw_dynamic_info_addr`, and enables wall-clock CLINT timing.
  3. **ARM64 Direct Linux `Image` (`LoadArm64BootImages`):** Validates the 64-byte header (`magic` at `+0x38 == 0x644D5241` `"ARM\x64"` LE), loads at `dram_base + text_offset` (`+0x08`, default `0x80000`), zero-fills `.bss` to `image_size` (`+0x10`), places DTB v17 `2 MiB`-aligned within the first 512 MiB of DRAM, places `--initrd` `4 KiB`-aligned directly below DTB, boots CPU 0 in EL1h with `X0 = dtb_addr, X1..X3 = 0`, starts secondary CPUs powered off (`secondary_start_off = true`), and enables `62.5 MHz` wall-clock `SystemCounter`.
  4. **`x86_64` Direct Linux `bzImage` (`LoadX86BootImages`):** See §5 for full `boot_params`, E820, GDT, 4-level identity page tables, ACPI, and `startup_64` handoff.

---

## 2. RISC-V QEMU `virt` (`src/machine/boards/virt/`)

Supports `1..8` CPUs (default `1`), `--virtio-transport pci|mmio` (default `pci`), `--aia none|aplic|aplic-imsic`, and all 8 VirtIO 1.2 device classes via `VirtioBoardHost`. Default cmdline: `"console=ttyS0 earlycon=sbi"`.

### Physical Memory & IRQ Map (`prism::virt_map`)

| Region | Base Address | Size | IRQ / Notes |
|---|---|---|---|
| `SifiveTest` | `0x0010'0000` | `4 KiB` | Poweroff (`0x5555`), warm reboot (`0x7777`), fail (`(code << 16) \| 0x3333`) |
| `GoldfishRtc` | `0x0010'1000` | `4 KiB` | IRQ `11` (`google,goldfish-rtc` UTC clock + `RtcAlarmTimer` / `IoEventLoop`) |
| `Clint` | `0x0200'0000` | `64 KiB` | Local `MSIP`/`MTIP`, `kTimebaseHz = 10 MHz` (`SystemCounter`) |
| `Plic` (`--aia none`) | `0x0C00'0000` | `6 MiB` | `95` sources, `SYMMETRIC_MS` (`2*h` / `2*h + 1`) |
| `M-APLIC` / `S-APLIC` (`--aia aplic*`) | `0x0C00'0000` / `0x0D00'0000` | `32 KiB` each | Dual-domain `96` sources (Direct or MSI mode) |
| `Uart16550` (`ttyS0`) | `0x1000'0000` | `256 B` | IRQ `10`, `kUartClockHz = 3,686,400 Hz` (`SerialFifoCore`) |
| VirtIO-MMIO Slots `0..7` | `0x1000'1000..0x1000'8FFF` | `4 KiB` stride | IRQs `1..8` (`0=blk, 1=rng, 2=con, 3=net, 4..7=fs`) |
| `M-IMSIC` / `S-IMSIC` (`aplic-imsic`) | `0x2400'0000` / `0x2800'0000` | `N * 4 KiB` | `255` EIIDs/CPU, PCIe MSI-X target |
| PCIe ECAM Config Space | `0x3000'0000` | `256 MiB` | Buses `0..255` (`00:00.0` `gpex-root`, `00:01.0..00:1F.0` endpoints) |
| PCIe 32-bit MMIO Window | `0x4000'0000` | `1 GiB` | Shared INTx IRQs `32..35` (`32 + ((slot + pin - 1) & 3)`) |
| Main DRAM | `0x8000'0000` | `ram_mb` MiB | 16 KiB / 2 MiB THP aligned |
| PCIe 64-bit MMIO Window | `0x4'0000'0000` (default) | `16 GiB` | Slides 1 GiB-aligned above DRAM (`ComputePcieMmio64Base`) when RAM > 14 GiB |

### Platform Peripherals & FDT (`virt_fdt.cpp`)

- **`Uart16550` (`src/hw/misc/uart16550.{hpp,cpp}`):** Full NS16550A (`RBR`/`THR`/`DLL`, `IER`/`DLM`, `IIR`/`FCR`, `LCR`, `MCR`, `LSR`, `MSR`, `SCR`) supporting Linux `serial8250` `MCR.LOOP` autoconfig and `xv6` `THRE` semantics (`Peek()` side-effect-free; `SerialFifoCore` `4096 B` RX FIFO; `tx_callback_` invoked outside `mu_`).
- **`GoldfishRtc` (`src/hw/misc/goldfish_rtc.{hpp,cpp}`):** 32-bit `TIME_LOW` (latches `TIME_HIGH` on `Read`, side-effect-free on `Peek()`), `ALARM_LOW`/`HIGH`, `IRQ_ENABLED`, `CLEAR_ALARM`, `ALARM_STATUS`, `CLEAR_INTERRUPT`. Delegates alarm scheduling, `24h` clamping, and out-of-lock drain barriers to `RtcAlarmTimer`.
- **`SifiveTest` (`src/hw/sifive/sifive_test.{hpp,cpp}`):** `0x5555` pass (`on_poweroff(0)`), `0x7777` reset (`on_reset()`), `(code << 16) | 0x3333` fail.
- **Generated DTB (`BuildVirtFdt`):** Emits `riscv-virtio,qemu`, `/poweroff`, `/reboot`, `/cpus` (`10 MHz`, `riscv,sv57`, canonical `riscv,isa`/`riscv,isa-extensions` + `smaia`/`ssaia`), `/chosen` (32 B `rng-seed`, `initrd`, `bootargs`), `/soc/pci@30000000` (`pci-host-ecam-generic`, `dma-coherent`, 2 `ranges`, 6-cell PLIC or 7-cell APLIC `interrupt-map`, optional `msi-parent = <s_imsic>`), and active `virtio_mmio` slots.

---

## 3. ARM64 QEMU `virt` (`src/machine/boards/arm_virt/`)

Supports `1..8` CPUs (default `1`), `--exec jit|ir-interp|hvf|kvm`, `--virtio-transport pci|mmio` (default `pci`), and all 8 VirtIO 1.2 device classes via `VirtioBoardHost`. Default cmdline: `"console=ttyAMA0 earlycon=pl011,0x09000000"`.

### Physical Memory & GICv3 INTID Map (`prism::arm_virt_map`, 40-bit PA safe)

| Region | Base Address | Size | GICv3 INTID / Notes |
|---|---|---|---|
| `GICD` | `0x0800'0000` | `64 KiB` | SPIs `32..255` (`LPIS = 1`, `IDbits = 15`) |
| `GICv2m` (HVF only) | `0x0802'0000` | `64 KiB` | SPIs `128..255` (macOS `hv_gic` MSI-X frame) |
| `GITS` (JIT / IR / KVM) | `0x0808'0000` | `128 KiB` | Control `+0x00000`, Translater `+0x10040`, LPIs `8192..65535` |
| `GICR` (JIT / IR / KVM) | `0x080A'0000` | `N * 128 KiB` | Per-CPU `RD_base` (`+0x00000`) + `SGI_base` (`+0x10000`) |
| `PL011` UART (`ttyAMA0`) | `0x0900'0000` | `4 KiB` | SPI `1` → INTID `33`, `kApbClockHz = 24 MHz` |
| `PL031` RTC (`rtc0`) | `0x0901'0000` | `4 KiB` | SPI `2` → INTID `34` |
| VirtIO-MMIO Slots `0..7` | `0x0A00'0000..0x0A00'7FFF` | `4 KiB` stride | SPIs `16..23` → INTIDs `48..55` |
| `HVF GICR` (HVF only) | `0x0C00'0000` | `32 MiB` | Apple Silicon `hv_gic` redistributor aperture |
| PCIe 32-bit MMIO Window | `0x1000'0000` | `~751 MiB` (`0x2EFF'0000`) | QEMU `VIRT_PCIE_MMIO` |
| PCIe ECAM Config Space | `0x3F00'0000` | `16 MiB` | Buses `0..15` (low-ECAM directly below DRAM) |
| Main DRAM | `0x4000'0000` | `ram_mb` MiB | 16 KiB / 2 MiB THP aligned |
| PCIe 64-bit MMIO Window | `0x4'0000'0000` (default) | `16 GiB` | Slides 1 GiB-aligned above DRAM (`ComputePcieMmio64Base`) |
| PCIe INTx | — | — | SPIs `3..6` → INTIDs `35..38` (`3 + ((slot + pin - 1) & 3)`) |

- **Generic Timer PPIs (`kTimerFreqHz = 62.5 MHz`):** SecPhys `PPI 13` (INTID `29`), NsPhys `PPI 14` (INTID `30`), Virt `PPI 11` (INTID `27`, primary Linux EL1 timer), Hyp `PPI 10` (INTID `26`).

### ARM64 Core Peripherals, `PSCI 1.1` & FDT (`arm_psci.{hpp,cpp}`, `arm_virt_fdt.cpp`)

- **`Pl011` (`src/hw/misc/pl011.{hpp,cpp}`):** Implements `Device + ConsoleDevice`, `SerialFifoCore` `256 B` bounded RX FIFO, full PrimeCell register set (`DR`, `RSR`/`ECR`, `FR`, `IBRD`/`FBRD`, `LCR_H`, `CR = 0x0300`, `IFLS = 0x12`, `IMSC`, `RIS`, `MIS`, `ICR` W1C, `DMACR`, PID `{0x11,0x10,0x14,0x00}`, CID `{0x0D,0xF0,0x05,0xB1}`). `tx_cb_` runs outside `mu_`; `Peek()` is side-effect-free.
- **`Pl031` (`src/hw/misc/pl031.{hpp,cpp}`):** `DR`, `MR`, `LR`, `CR` (reset `1`), `IMSC`, `RIS`, `MIS`, `ICR` W1C, PrimeCell PID `{0x31,0x10,0x04,0x00}`, CID `{0x0D,0xF0,0x05,0xB1}`. Delegates `24h`-clamped alarm timers and drain barriers to `RtcAlarmTimer`.
- **`SystemCounter` (`arm_virt_board.{hpp,cpp}`):** Composes the shared 64-bit `62.5 MHz` `SystemCounter` (`src/hw/misc/system_counter.{hpp,cpp}`) supporting wall-clock `steady_clock` mode (auto-enabled on Linux `Image` boot) and deterministic tick mode (bare-metal ELF64).
- **`ArmPsciController` (`arm_psci.{hpp,cpp}`):** Built-in `PSCI 1.1` / `SMCCC 1.1` over `HVC #0` (and `SMC #0`; rejects `imm16 != 0`) used by JIT, IR, and HVF (Linux KVM uses in-kernel `PSCI 0.2/1.x`):
  - `SMCCC_VERSION` (`0x8000'0000` → `0x0001'0001`), `SMCCC_ARCH_FEATURES` (`0x8000'0001`), `PSCI_VERSION` (`0x8400'0000` → `0x0001'0001`), `PSCI_FEATURES` (`0x8400'000A`), `CPU_SUSPEND` (`0x8400'0001`/`0xC400'0001` standby), `CPU_OFF` (`0x8400'0002`), `CPU_ON` (`0x8400'0003`/`0xC400'0003`: `OFF → PENDING_ON`, posts `{entry_pc, ctx_id}` to target `Aarch64Cpu` & wakes `SmpCoordinator`; `-2` invalid params, `-4` already on), `AFFINITY_INFO` (`0x8400'0004`/`0xC400'0004`), `MIGRATE_INFO_TYPE` (`0x8400'0006` → `2` no TOS), `SYSTEM_OFF` (`0x8400'0008` → `on_poweroff(0)`), `SYSTEM_RESET` (`0x8400'0009` → `on_reset()`), unknown → `-1`.
- **Generated DTB (`BuildArmVirtFdt`):** Emits `linux,dummy-virt`, `/chosen` (32 B `rng-seed`, `stdout-path = "/pl011@9000000"`), `/cpus` (`arm,cortex-a57` on JIT/IR or `arm,armv8` on HVF/KVM, `enable-method = "psci"`), `/psci` (`arm,psci-1.0`, `arm,psci-0.2`, `method = "hvc"`), `/apb-pclk` (`24 MHz`), `/timer` (`arm,armv8-timer`, `always-on`), `/intc@8000000` (`arm,gic-v3`, `#address-cells = <2>`, `#size-cells = <2>`, `#interrupt-cells = <3>`, child `its@8080000` or HVF `v2m@8020000`), and `/pcie@3f000000` (`pci-host-ecam-generic`, `bus-range = <0x00 0x0f>`, `msi-map` for ITS or `msi-parent` for GICv2m, and 10-cell `interrupt-map` rows).

---

## 4. SiFive HiFive Unleashed `sifive_u` (FU540-C000, `src/machine/boards/sifive_u/`)

Heterogeneous RISC-V SoC (`--arch riscv64 --machine sifive_u`, `2..5` CPUs, default `2`):
- **CPU 0 (E51 Monitor):** `rv64imac_zicsr_zifencei_zicntr`, M-only (`Supervisor = false`, `MaxSatpMode = 0`, `isa_profile = 0`).
- **CPUs `1..N-1` (U54 Application Cores):** `rv64gc*`, `Sv39` ceiling (`MaxSatpMode = 8`, `isa_profile = 1`).
- Pins OpenSBI `FwDynamicInfo::boot_hart = 1` and defaults cmdline to `"console=ttySIF0 earlycon=sbi"`. Wires `--drive` to QSPI2 SD card (`/dev/mmcblk0`) and `--net user` / `--hostfwd` to Cadence GEM (`eth0`).

### Physical Memory & PLIC IRQ Map (`prism::sifive_u_map`)

| Peripheral | Base Address | Size | PLIC IRQ | Implementation (`src/hw/sifive/`, `src/hw/intc/`) |
|---|---|---|---|---|
| `Clint` | `0x0200'0000` | `64 KiB` | Local `MSIP`/`MTIP` | `1 MHz` `rtcclk` timebase (`SystemCounter`) |
| `SifiveCCache` | `0x0201'0000` | `4 KiB` | `1..3` | `config = 0x060A'1004` (2 MiB L2: 4 banks, 16 ways, 1024 sets, 64 B), monotonic `wayenable`, `flush64`/`flush32` |
| `SifivePdma` | `0x0300'0000` | `1 MiB` | `23..30` | 4-channel synchronous memory-to-memory DMA (`ch * 0x1000`, `64 MiB` cap, SMP SMC broadcast, per-channel DONE/ERR IRQs) |
| `SifiveLimSram` | `0x0800'0000` | `1.875 MiB` | — | L2 Loosely Integrated Memory SRAM, lazy-allocated on first non-zero write |
| `Plic` | `0x0C00'0000` | `64 MiB` | `MEIP`/`SEIP` | `53` sources, `HART0_M_ONLY` (`2*N - 1` contexts) |
| `SifivePrci` | `0x1000'0000` | `4 KiB` | — | `hfxosccfg` (`RDY=1` when `EN=1`), `corepll`/`ddrpll`/`gemgxlpll` (`LOCK=1` sticky), `33.333 MHz` `hfclk`, clock mux/reset |
| `SifiveUart` 0 / 1 | `0x1001'0000` / `0x1001'1000` | `4 KiB` each | `4` / `5` | `ConsoleDevice`, `/dev/ttySIF0`, `SerialFifoCore` `4096 B` RX FIFO, `txwm`/`rxwm`, side-effect-free `Peek()` |
| `SifivePwm` 0 / 1 | `0x1002'0000` / `0x1002'1000` | `4 KiB` each | `42..45` / `46..49` | 4 comparators/instance, lazy `steady_clock` evaluation on MMIO access (zero `IoEventLoop` coupling), Linux `pwm-sifive` |
| `SifiveQspi` 0 + `SpiNorFlash` | `0x1004'0000` | `4 KiB` | `51` | 32 MiB IS25WP256 (`RDID 9D 70 19`), sparse 4 KiB pages (`0xFF` default), 3B/4B read/program/erase (`/proc/mtd` `mtd0`) |
| `SifiveQspi` 2 + `SdSpiCard` | `0x1005'0000` | `4 KiB` | `6` | SD v2.0 SDHC/SDSC SPI card (`CMD0..59`, `ACMD41/51`, real CRC-16-CCITT, `fsync` on reset/dtor, `/dev/mmcblk0`) |
| `SifiveGpio` | `0x1006'0000` | `4 KiB` | `7..22` | 16 pins; `reset_output_high_mask = (1<<10)\|(1<<11)` prevents OpenSBI `OUTEN`-before-`OUTVAL` misfires; active-low pin 10 `gpio-restart` & pin 11 `gpio-poweroff` fired outside `mu_` |
| `SifiveOtp` | `0x1007'0000` | `4 KiB` | — | 1024-word eFuse array (`0xFFFF'FFFF` default, board serial `0x1` at `0xFC`/`0xFD`) |
| `CadenceGem` + `SifiveGemGxl` | `0x1009'0000` / `0x100A'0000` | `8 KiB` / `4 KiB` | `53` | Cadence MACB/GEM 64-bit scatter-gather TX/RX DMA (`DAW64=1`), Clause-22 Gigabit PHY at addr `0`, optional CRC-32 FCS, SMC broadcast, reuses `NetBackend` / `UserNetBackend` (`eth0`) |
| Main DRAM | `0x8000'0000` | `ram_mb` MiB | — | — |

### `BuildSifiveUFdt` Notes

Emits `sifive,hifive-unleashed-a00`, `sifive,fu540-c000`, `/hfclk` (`33,333,333 Hz`), `/rtcclk` (`1,000,000 Hz`), `/gpio-restart` (`<gpio 10 1>`), `/gpio-poweroff` (`<gpio 11 1>`, intentionally omitting `input;` because OpenSBI v1.8.1 rejects it with `-1001`), asymmetric `interrupts-extended` (`<intc0 11, intc1 11, intc1 9, ...>`), `cpu@0` with no `mmu-type`, `cpu@1..N-1` with `mmu-type = "riscv,sv39"`, and all SoC peripheral/SPI/PHY nodes.

---

## 5. `x86_64` QEMU `q35` (`src/machine/boards/x86_q35/`)

PCIe-only Intel Q35/ICH9 platform (`--arch x86_64 --machine q35`, `1..8` CPUs, default `1`, `--exec jit|ir-interp`, `--virtio-transport pci`) mounting all 8 VirtIO 1.2 device classes via `VirtioBoardHost`. Default cmdline: `"console=ttyS0 earlycon=uart,io,0x3f8"`. Validated against a **40-bit guest physical address ceiling** (`X86SysRegBank::kPhysAddrBits = 40`).

### Physical Memory Map (`src/machine/boards/x86_q35/x86_q35_map.hpp`)

| Region | Base Address | Size / Cap | Notes |
|---|---|---|---|
| Low DRAM (segment 0) | `0x0000'0000` | `min(ram, 2 GiB)` | Split below PCIe ECAM/MMIO hole (`kLowDramMaxSize = 0x8000'0000`) |
| — Boot GDT | `0x0000'1000` | `32 B` | 4-entry 64-bit GDT (`0x10` `__BOOT_CS`, `0x18` `__BOOT_DS`) |
| — Boot Identity Page Tables | `0x0000'2000` | `24 KiB` (`0x2000..0x7FFF`) | `PML4` (`0x2000`), `PDPT` (`0x3000`), `PD0..PD3` (`0x4000..0x7FFF`) |
| — Boot Stack Top | `0x0000'FF00` | — | Initial `RSP` below `boot_params` |
| — `boot_params` Zero Page | `0x0001'0000` | `4 KiB` | Linux setup header, E820 table, `acpi_rsdp_addr`, cmdline/initrd ptrs |
| — Kernel Cmdline | `0x0002'0000` | `4 KiB` | NUL-terminated command line |
| — ACPI Table Window | `0x000E'0000` | `128 KiB` (`0xE0000..0xFFFFF`) | Static ACPI 2.0/6.4 tables (`RSDP` at `0x000E'0000`) |
| — Kernel Load Base | `0x0100'0000` | `16 MiB` base | Relocatable/preferred alignment, zero-fills up to `init_size` |
| PCIe ECAM Config Space | `0xB000'0000` | `256 MiB` | Buses `0..255` (`00:00.0` `gpex-root`, endpoints on Bus 0) |
| PCIe 32-bit MMIO Window | `0xC000'0000` | `0x2FF0'0000` (`0xC000'0000..0xEFEF'FFFF`) | PCIe INTx swizzled onto IOAPIC GSIs `16..19` (`16 + ((slot + pin) & 3)`) |
| `IOAPIC` | `0xFEC0'0000` | `4 KiB` | 24-pin Intel 82093AA (`X86ApicController`, GSIs `0..23`) |
| `LAPIC` (xAPIC) | `0xFEE0'0000` | `4 KiB` | Per-CPU banked via `X86Mmu` + `IA32_APIC_BASE`; MSI/MSI-X aperture `0xFEE0'0000..0xFEEF'FFFF` |
| High DRAM (segment 1, optional) | `0x1'0000'0000` (`4 GiB`) | `ram - 2 GiB` | Second `AddressSpace` segment when `--ram-mb > 2048` |
| PCIe 64-bit MMIO Window | `0x1'0000'0000` (default) | `16 GiB` | Slides 1 GiB-aligned above `max(4 GiB, high_ram_end)` (`ComputePcieMmio64Base`) |

All low-RAM and MMIO boundaries are verified disjoint at compile time via `static_assert`s in `x86_q35_map.hpp`.

### `IoPortSpace` Map (`src/hw/x86/`)

All six port windows are strictly pairwise disjoint and registered on `IoPortSpace`:

| Port Range | Size | GSI | Implementation | Behavior & Registers |
|---|---:|---:|---|---|
| `0x0040..0x0043` | `4 B` | — | `X86AcpiPm::PitDevice()` | Minimal 8254 PIT (`ch0..ch2` data + `0x43` latch/mode) driven monotonically from `SystemCounter` at `1,193,182 Hz` |
| `0x0061` | `1 B` | — | `X86AcpiPm::PortBDevice()` | `GATE2` (bit 0), `SPKR` (bit 1), `REFRESH` toggle (bit 4), `OUT2` (bit 5) for Linux PIT/TSC calibration |
| `0x0070..0x0071` | `2 B` | `8` | `X86CmosRtc` | MC146818 CMOS/RTC (`rtc-cmos.c`): UTC civil-date math (BCD/binary, 24h/12h, century `0x32`), alarm wildcards (`>= 0xC0`), `RegA` (`UIP=0`), `RegB`, read-to-clear `RegC` (side-effect-free `PeekPort`), `RegD = 0x80`, alarm scheduling via `RtcAlarmTimer` |
| `0x03F8..0x03FF` | `8 B` | `4` | `X86UartPort` | Thin `IoPortDevice` adapter forwarding 1/2/4-byte accesses byte-by-byte to shared `Uart16550` (`ConsoleDevice`, `ttyS0`) |
| `0x0600..0x060F` | `16 B` | `9` (SCI) | `X86AcpiPm::AcpiPmDevice()` | `+0x00` `PM1_STS` (W1C), `+0x02` `PM1_EN`, `+0x04` `PM1a_CNT` (`SLP_EN \| SLP_TYP=5` triggers S5 `on_poweroff(0)` outside `mu_`), `+0x08` `PM_TMR` (32-bit RO counter at `3,579,545 Hz`) |
| `0x0CF8..0x0CFF` | `8 B` | — | `X86PciIo` | `0x0CF8` PCI Type 1 `CONFIG_ADDRESS` (`0x80FF'FFFC`), `0x0CF9` ICH9 Reset Control (`RST_CPU` bit 2 fires `on_reset()` outside `mu_`), `0x0CFC..0x0CFF` Type-1-to-ECAM proxy forwarding to `PciHostBridge::EcamDevice()` (mutex released before forwarding) |

### `AcpiBuilder` & Static Q35 ACPI v2/v6 Tables (`src/machine/boot/acpi_builder.{hpp,cpp}`, `x86_acpi.{hpp,cpp}`)

`AcpiBuilder` provides zero-dependency, arch-neutral ACPI 6.4 serialization (`AcpiGas`, `ComputeAcpiChecksum`, `InitAcpiSdtHeader`, `FinalizeAcpiSdt`, `BuildAcpiRsdpV2`, `BuildAcpiXsdt`), AML encoding (`AmlBuilder`: 1/2/3/4-byte `PkgLength`, `NameString`, minimal integers, strings, EISA IDs, `Name`, `Package`, `Buffer`, `Scope`, `Device`, `Method`, `Return`, PCIe `Method(_OSC, 4)`), and `ResourceTemplate` construction (`AmlResourceBuilder` with automatic `{0x79, 0x00}` End Tag).

`BuildX86Q35AcpiTables` installs 16-byte-aligned tables in `[0x000E'0000, 0x0010'0000)`:
- **`RSDP` v2 (`0x000E'0000`, 36 B):** Both v1 and extended checksums, pointing to `XSDT`.
- **`XSDT`:** References `FADT`, `MADT`, and `MCFG`.
- **`FADT` v6 (276 B, minor 4):** `PM1a_EVT` (`0x0600`), `PM1a_CNT` (`0x0604`), `PM_TMR` (`0x0608`), `TMR_VAL_EXT` + `WBINVD` + `PROC_C1` + `SLP_BUTTON` + `RESET_REG_SUP` (`0x0000'0525`), `RESET_REG` (`0x0CF9` = `0x06`), `CENTURY = 0x32`, `IAPC_BOOT_ARCH = 0`.
- **`MADT` (`"APIC"`, rev 4):** `FLAGS = 0` (no legacy 8259 PIC), `num_cpus` Local APIC entries, IOAPIC (`0xFEC0'0000`, GSI 0), and SCI Interrupt Source Override (`IRQ 9 → GSI 9`, active-high level-triggered `0x000D`).
- **`MCFG` (60 B, rev 1):** PCIe ECAM Bus `0..255` at `pcie_ecam_base` (`0xB000'0000`).
- **`DSDT` (rev 2):** `\_S5 = {5, 5, 0, 0}`, `\_SB.PCI0` (`PNP0A08`/`PNP0A03` with `_CRS` for bus/IO/MMIO32/MMIO64, 128-entry `_PRT` matching `PciHostBridge` swizzle `16 + ((slot + pin) & 3)`, and `_OSC`), `\_SB.COM1` (`PNP0501`, `0x3F8`, IRQ 4), and `\_SB.RTC0` (`PNP0B00`, `0x70`, IRQ 8).

### Direct 64-Bit Boot ABI (`x86_boot_loader.{hpp,cpp}`, `x86_cpu.cpp`)

`LoadX86BootImages` auto-detects `EM_X86_64` ELF64 (`\x7fELF`) vs. 64-bit Linux `bzImage` (`boot_flag == 0xAA55`, `"HdrS"` magic, protocol `>= 2.08`, `LOADED_HIGH`, and `XLF_KERNEL_64` when protocol `>= 2.12`):
- **Bare-metal `EM_X86_64` ELF64:** Delegates to `LoadElf64`; rejects `--initrd`; leaves `arch_boot_args = {0, 0, 0, 0}` so CPU 0 enters flat Long Mode (`CR0.PG = 0`) without touching low RAM, and `SystemCounter` stays in deterministic tick mode.
- **64-bit Linux `bzImage`:**
  1. Loads protected-mode payload at `kernel_load_addr` (`>= 16 MiB`, aligned to `kernel_alignment` / `2 MiB`), reserving `max(payload_size, init_size)`.
  2. Places optional `--initrd` below `min(low_ram_size, initrd_addr_max + 1)` with overflow-safe non-overlap checks against the reserved kernel span.
  3. Writes the 4-entry 64-bit Boot GDT (`0x10` `__BOOT_CS`, `0x18` `__BOOT_DS`) at `0x0000'1000`, 4-level identity page tables at `0x0000'2000..0x0000'7FFF` (2 MiB `PS=1` leaves covering `[0, 4 GiB)` plus 1 GiB `PS=1` PDPT leaves covering every high DRAM segment up to `512 GiB`), static Q35 ACPI tables at `0x000E'0000`, NUL-terminated cmdline at `0x0002'0000`, and 4 KiB `boot_params` zero page at `0x0001'0000` (including exact sorted `e820_table`: RAM `[0, 0x9FC00)`, Reserved EBDA/hole `[0x9FC00, 0xE0000)`, ACPI `[0xE0000, 0x100000)`, Low RAM `[0x100000, low_ram_size)`, and High RAM segments).
  4. **CPU 0 `startup_64` handoff:** Enters `kernel_load_addr + 0x200` with `arch_boot_args = {boot_params_addr, boot_cr3, boot_gdt_base, 0}` → `RSI = 0x0001'0000`, `RSP = 0x0000'FF00`, `CR3 = 0x0000'2000`, `GDTR = {0x1000, 0x1F}`, `__BOOT_CS`/`__BOOT_DS` loaded, and enables the **`1,000 MHz` wall-clock `SystemCounter`** (invariant TSC, driving `TSC`, `PM_TMR`, PIT ch2, and LAPIC TSC-Deadline timers uniformly).
  5. **Secondary AP startup (`WAIT_FOR_SIPI`):** APs `1..N-1` start powered off (`secondary_start_off = true`) in 16-bit Real Mode `WAIT_FOR_SIPI`, waking via `X86ApicController` `INIT-SIPI-SIPI` out-of-lock callbacks (`RequestInit()` / `RequestSipi(vector)`).
