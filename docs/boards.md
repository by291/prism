# Platforms, Boards, Boot ABIs, Devicetree & SoC Peripherals

This document specifies `prism`'s polymorphic `PlatformBoard` contract (`src/machine/platform_board.hpp`), `FdtBuilder` and boot loaders (`src/machine/boot/`), and the complete physical memory maps, IRQ tables, Devicetree topologies, firmware/PSCI interfaces, and non-VirtIO SoC peripherals of all three supported boards:

1. **RISC-V QEMU `virt`** (`--arch riscv64 --machine virt`)
2. **ARM64 QEMU `virt`** (`--arch aarch64 --machine virt`)
3. **SiFive HiFive Unleashed `sifive_u`** (`--arch riscv64 --machine sifive_u`, FU540-C000 heterogeneous SoC)

For interrupt controllers (`CLINT`, `PLIC`, RISC-V AIA, `GICv3` & `ITS`), see [docs/interrupts.md](interrupts.md). For PCIe ECAM + VirtIO 1.2 + host I/O backends, see [docs/virtio.md](virtio.md) and [docs/virtio-fs.md](virtio-fs.md).

---

## 1. `PlatformBoard` Contract, `FdtBuilder` & Boot ABIs

### `PlatformBoard` (`src/machine/platform_board.hpp`, `board_factory.{hpp,cpp}`)

`PlatformBoard` is strictly arch-neutral (zero `core/arch/*` or `hw/intc/*` includes):
- **Identity & heterogeneous SMP:** `Arch()`, `Kind()`, `Name()`, `CpuCount()`, `CpuIsaProfile(cpu_id)` (`uint8_t` packed into `TbKey::flags` so mixed-ISA boards share `SharedTbStore` safely), `PrimaryAppCpuId()` (`0` on `virt`/`arm_virt`, `1` on `sifive_u` for GDB Target XML), `DefaultBootCmdline()`.
- **CPU, IRQ & timer hooks:** `CreateArchCpu(...)`, `SyncCpuIrqLines(...)`, `TimerNow()`, `TimerFreqHz()`, `TimerIsWallClock()`, `AdvanceTimerTicks()`, `AdvanceTimerTo()`, `CpuTimerCompare(cpu_id, cmp_out)` (`true` on RV64 CLINT; `false` on AArch64 where comparators live in `A64SysRegBank`), lock-free `HasPendingWfiIrq(...)`.
- **Lifecycle & hypervisor hooks:** `PrimaryConsole()` (`ConsoleDevice*`), `AttachEventLoop()`/`DetachEventLoop()`, `BindHostBackends(NetBackend*, DisplaySink*)`, `ResetDevices()`, `HasInFlightAsyncIo()`, `DrainAsyncIo()`, `ShutdownAsyncIo()`, `ReloadBootImages()`, `BootInfo()` (`PlatformBootInfo{entry_pc, dtb_addr, fw_dynamic_info_addr, tohost_addr, secondary_start_off}`), plus `PlatformBoardConfig::{external_irq_ctrl, in_kernel_gic}` for HVF/KVM.
- **Early CLI validation (`ValidateBoardConfig`):** Rejects unsupported flags per `(arch, board_kind)` before allocating host sockets, VNC, audio, or hypervisor VMs (`sifive_u` rejects `--aia`, `--vnc`, `--share`, `--audio`, `--console virtio`, `--virtio-transport`; `aarch64 virt` rejects `--bios`, `--aia`).

### `FdtBuilder` (`src/machine/boot/fdt_builder.{hpp,cpp}`) & Boot Loaders (`boot_loader.{hpp,cpp}`)

- **`FdtBuilder`:** Wraps `libfdt`'s O(N) Sequential Write API (`fdt_create` → `fdt_begin_node`/`fdt_property`/`fdt_end_node` → `fdt_finish` → `fdt_check_full`), growing dynamically from `4 KiB` to `16 MiB`, tracking node nesting depth and root uniqueness, using a non-null sentinel for 0-length properties (UBSan-clean), and finalizing idempotently on a copy in `Finish() const`.
- **Boot ABIs:**
  1. **Bare-Metal ELF64 (`LoadElf64`):** Supports both `EM_RISCV` and `EM_AARCH64`, loading `PT_LOAD` segments + `.bss` zero-fill into DRAM and extracting `entry_pc` + optional `.symtab` `tohost`.
  2. **RISC-V OpenSBI `fw_dynamic` (`--bios`):** Auto-detects ELF64 vs flat binary for `--bios` (`0x8000'0000`, `<= 2 MiB`) and `--kernel` (`0x8020'0000`), places DTB v17 `2 MiB`-aligned near top of DRAM (`ram >= 4 MiB`), places `--initrd` `4 KiB`-aligned directly below DTB, writes the 48-byte OpenSBI v2 `FwDynamicInfo` (`"OSBI"`, `version = 2`, `next_mode = S`, `boot_hart = ~0ULL` on `virt` or `1` on `sifive_u`) immediately above DTB, enters M-mode with `a0 = cpu_id`, `a1 = dtb_addr`, `a2 = fw_dynamic_info_addr`, and enables wall-clock CLINT timing.
  3. **ARM64 Direct Linux `Image` (`LoadArm64BootImages`):** Validates the 64-byte header (`magic` at `+0x38 == 0x644D5241` `"ARM\x64"` LE), loads at `dram_base + text_offset` (`+0x08`, default `0x80000`), zero-fills `.bss` to `image_size` (`+0x10`), places DTB v17 `2 MiB`-aligned within the first 512 MiB of DRAM, places `--initrd` `4 KiB`-aligned directly below DTB, boots CPU 0 in EL1h with `X0 = dtb_addr, X1..X3 = 0`, starts secondary CPUs powered off (`secondary_start_off = true`), and enables 62.5 MHz wall-clock `ArmSystemCounter`.

---

## 2. RISC-V QEMU `virt` (`src/machine/boards/virt/`)

Supports `1..8` CPUs (default `1`), `--virtio-transport pci|mmio` (default `pci`), `--aia none|aplic|aplic-imsic`, and all 8 VirtIO 1.2 device classes via `VirtioBoardHost`. Default cmdline: `"console=ttyS0 earlycon=sbi"`.

### Physical Memory & IRQ Map (`prism::virt_map`)

| Region | Base Address | Size | IRQ / Notes |
|---|---|---|---|
| `SifiveTest` | `0x0010'0000` | `4 KiB` | Poweroff (`0x5555`), warm reboot (`0x7777`), fail (`(code << 16) \| 0x3333`) |
| `GoldfishRtc` | `0x0010'1000` | `4 KiB` | IRQ `11` (`google,goldfish-rtc` UTC clock + `IoEventLoop` alarm) |
| `Clint` | `0x0200'0000` | `64 KiB` | Local `MSIP`/`MTIP`, `kTimebaseHz = 10 MHz` |
| `Plic` (`--aia none`) | `0x0C00'0000` | `6 MiB` | `95` sources, `SYMMETRIC_MS` (`2*h` / `2*h + 1`) |
| `M-APLIC` / `S-APLIC` (`--aia aplic*`) | `0x0C00'0000` / `0x0D00'0000` | `32 KiB` each | Dual-domain `96` sources (Direct or MSI mode) |
| `Uart16550` (`ttyS0`) | `0x1000'0000` | `256 B` | IRQ `10`, `kUartClockHz = 3,686,400 Hz` |
| VirtIO-MMIO Slots `0..7` | `0x1000'1000..0x1000'8FFF` | `4 KiB` stride | IRQs `1..8` (`0=blk, 1=rng, 2=con, 3=net, 4..7=fs`) |
| `M-IMSIC` / `S-IMSIC` (`aplic-imsic`) | `0x2400'0000` / `0x2800'0000` | `N * 4 KiB` | `255` EIIDs/CPU, PCIe MSI-X target |
| PCIe ECAM Config Space | `0x3000'0000` | `256 MiB` | Buses `0..255` (`00:00.0` `gpex-root`, `00:01.0..00:1F.0` endpoints) |
| PCIe 32-bit MMIO Window | `0x4000'0000` | `1 GiB` | Shared INTx IRQs `32..35` (`32 + ((slot + pin - 1) & 3)`) |
| Main DRAM | `0x8000'0000` | `ram_mb` MiB | 16 KiB / 2 MiB THP aligned |
| PCIe 64-bit MMIO Window | `0x4'0000'0000` (default) | `16 GiB` | Slides 1 GiB-aligned above DRAM (`ComputePcieMmio64Base`) when RAM > 14 GiB |

### Platform Peripherals & FDT (`virt_fdt.cpp`)

- **`Uart16550` (`src/hw/misc/uart16550.{hpp,cpp}`):** Full NS16550A (`RBR`/`THR`/`DLL`, `IER`/`DLM`, `IIR`/`FCR`, `LCR`, `MCR`, `LSR`, `MSR`, `SCR`) supporting Linux `serial8250` `MCR.LOOP` autoconfig and `xv6` `THRE` semantics (`Peek()` side-effect-free; `rx_fifo_` capped at `4096 B`; `tx_callback_` invoked outside `mu_`).
- **`GoldfishRtc` (`src/hw/misc/goldfish_rtc.{hpp,cpp}`):** 32-bit `TIME_LOW` (latches `TIME_HIGH` on `Read`, side-effect-free on `Peek()`), `ALARM_LOW`/`HIGH`, `IRQ_ENABLED`, `CLEAR_ALARM`, `ALARM_STATUS`, `CLEAR_INTERRUPT`. Clamps `IoEventLoop` delays to `24h` (auto-rearming without `UINT64_MAX` overflow) and drains pending timer ops outside `mu_` via `timer_op_cv_`.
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

- **`Pl011` (`src/hw/misc/pl011.{hpp,cpp}`):** Implements `Device + ConsoleDevice`, `256 B` bounded RX FIFO, full PrimeCell register set (`DR`, `RSR`/`ECR`, `FR`, `IBRD`/`FBRD`, `LCR_H`, `CR = 0x0300`, `IFLS = 0x12`, `IMSC`, `RIS`, `MIS`, `ICR` W1C, `DMACR`, PID `{0x11,0x10,0x14,0x00}`, CID `{0x0D,0xF0,0x05,0xB1}`). `tx_cb_` runs outside `mu_`; `Peek()` is side-effect-free.
- **`Pl031` (`src/hw/misc/pl031.{hpp,cpp}`):** `DR`, `MR`, `LR`, `CR` (reset `1`), `IMSC`, `RIS`, `MIS`, `ICR` W1C, PrimeCell PID `{0x31,0x10,0x04,0x00}`, CID `{0x0D,0xF0,0x05,0xB1}`. Uses `IoEventLoop` (`24h` delay cap) with out-of-lock `PendingTimerAction` + `timer_op_cv_` drain barrier.
- **`ArmSystemCounter` (`arm_virt_board.{hpp,cpp}`):** Thread-safe 64-bit `62.5 MHz` monotonic counter supporting wall-clock `steady_clock` mode (auto-enabled on Linux `Image` boot) and deterministic tick mode (bare-metal ELF64).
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
| `Clint` | `0x0200'0000` | `64 KiB` | Local `MSIP`/`MTIP` | `1 MHz` `rtcclk` timebase |
| `SifiveCCache` | `0x0201'0000` | `4 KiB` | `1..3` | `config = 0x060A'1004` (2 MiB L2: 4 banks, 16 ways, 1024 sets, 64 B), monotonic `wayenable`, `flush64`/`flush32` |
| `SifivePdma` | `0x0300'0000` | `1 MiB` | `23..30` | 4-channel synchronous memory-to-memory DMA (`ch * 0x1000`, `64 MiB` cap, SMP SMC broadcast, per-channel DONE/ERR IRQs) |
| `SifiveLimSram` | `0x0800'0000` | `1.875 MiB` | — | L2 Loosely Integrated Memory SRAM, lazy-allocated on first non-zero write |
| `Plic` | `0x0C00'0000` | `64 MiB` | `MEIP`/`SEIP` | `53` sources, `HART0_M_ONLY` (`2*N - 1` contexts) |
| `SifivePrci` | `0x1000'0000` | `4 KiB` | — | `hfxosccfg` (`RDY=1` when `EN=1`), `corepll`/`ddrpll`/`gemgxlpll` (`LOCK=1` sticky), `33.333 MHz` `hfclk`, clock mux/reset |
| `SifiveUart` 0 / 1 | `0x1001'0000` / `0x1001'1000` | `4 KiB` each | `4` / `5` | `ConsoleDevice`, `/dev/ttySIF0`, `4096 B` RX FIFO, `txwm`/`rxwm`, side-effect-free `Peek()` |
| `SifivePwm` 0 / 1 | `0x1002'0000` / `0x1002'1000` | `4 KiB` each | `42..45` / `46..49` | 4 comparators/instance, lazy `steady_clock` evaluation on MMIO access (zero `IoEventLoop` coupling), Linux `pwm-sifive` |
| `SifiveQspi` 0 + `SpiNorFlash` | `0x1004'0000` | `4 KiB` | `51` | 32 MiB IS25WP256 (`RDID 9D 70 19`), sparse 4 KiB pages (`0xFF` default), 3B/4B read/program/erase (`/proc/mtd` `mtd0`) |
| `SifiveQspi` 2 + `SdSpiCard` | `0x1005'0000` | `4 KiB` | `6` | SD v2.0 SDHC/SDSC SPI card (`CMD0..59`, `ACMD41/51`, real CRC-16-CCITT, `fsync` on reset/dtor, `/dev/mmcblk0`) |
| `SifiveGpio` | `0x1006'0000` | `4 KiB` | `7..22` | 16 pins; `reset_output_high_mask = (1<<10)\|(1<<11)` prevents OpenSBI `OUTEN`-before-`OUTVAL` misfires; active-low pin 10 `gpio-restart` & pin 11 `gpio-poweroff` fired outside `mu_` |
| `SifiveOtp` | `0x1007'0000` | `4 KiB` | — | 1024-word eFuse array (`0xFFFF'FFFF` default, board serial `0x1` at `0xFC`/`0xFD`) |
| `CadenceGem` + `SifiveGemGxl` | `0x1009'0000` / `0x100A'0000` | `8 KiB` / `4 KiB` | `53` | Cadence MACB/GEM 64-bit scatter-gather TX/RX DMA (`DAW64=1`), Clause-22 Gigabit PHY at addr `0`, optional CRC-32 FCS, SMC broadcast, reuses `NetBackend` / `UserNetBackend` (`eth0`) |
| Main DRAM | `0x8000'0000` | `ram_mb` MiB | — | — |

### `BuildSifiveUFdt` Notes

Emits `sifive,hifive-unleashed-a00`, `sifive,fu540-c000`, `/hfclk` (`33,333,333 Hz`), `/rtcclk` (`1,000,000 Hz`), `/gpio-restart` (`<gpio 10 1>`), `/gpio-poweroff` (`<gpio 11 1>`, intentionally omitting `input;` because OpenSBI v1.8.1 rejects it with `-1001`), asymmetric `interrupts-extended` (`<intc0 11, intc1 11, intc1 9, ...>`), `cpu@0` with no `mmu-type`, `cpu@1..N-1` with `mmu-type = "riscv,sv39"`, and all SoC peripheral/SPI/PHY nodes.
