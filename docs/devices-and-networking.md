# QEMU `virt` Platform Devices, PCIe ECAM, VirtIO 1.2 (PCI & MMIO), Async I/O & Networking

This document details the `prism-rv` virtual hardware memory map, platform MMIO peripherals, Layer 1 PCIe ECAM host bridge, unified `VirtioTransport` core with thin `VirtioPciDevice` / `VirtioMmioDevice` adapters, shared asynchronous I/O worker pool, per-device backends, and rootless user-mode networking.

---

## 1. QEMU `virt` Physical Memory Map & PLIC IRQ Table

All global board-agnostic platform limits/enums live in `src/machine/platform_config.hpp` (`kMaxHarts`, `BoardKind`, `VirtioTransportMode`, `AiaMode`), while per-board physical base addresses, aperture sizes, clock frequencies, and IRQ assignments are isolated in `src/machine/boards/virt/virt_map.hpp` (`namespace prism::virt_map`) and `src/machine/boards/sifive_u/sifive_u_map.hpp` (`namespace prism::sifive_u_map`). Generic Layer 2 `src/devices/` and Layer 1 `src/hw/pci/` headers never include board-specific maps.

### Platform Constants

| Constant | Value | Purpose |
|---|---|---|
| `kMaxHarts` | `8` | Maximum SMP harts (`<= AddressSpace::kMaxHartBits` = `31`) |
| `kDramBase` | `0x8000'0000` | Guest DRAM physical base (`ram_mb * 1 MiB`, default `128 MiB`, 4 KiB-aligned) |
| `kTimebaseHz` | `10,000,000` | 10 MHz CLINT `mtime` frequency (matches DTB `timebase-frequency`) |
| `kUartClockHz` | `3,686,400` | NS16550A clock advertised in DTB |
| `kPlicNumSources` | `95` | Implemented PLIC interrupt sources (`1..95`; IRQ `0` hardwired `0`) |

### Physical MMIO Map

| Peripheral | Base Address | Size | PLIC IRQ | Notes |
|---|---|---|---|---|
| `SifiveTest` | `0x0010_0000` | `4 KiB` | — | Poweroff / warm-reboot syscon |
| `GoldfishRtc` | `0x0010_1000` | `4 KiB` | `11` | `google,goldfish-rtc` UTC clock + alarm |
| `Clint` | `0x0200_0000` | `64 KiB` | Local `MSIP`/`MTIP` | Per-hart IPIs & 64-bit timer |
| `Plic` (`--aia none`) | `0x0C00_0000` | `6 MiB` | `MEIP`/`SEIP` | 95 sources, `2 * num_harts` contexts (default) |
| `Aplic` M / S (`--aia aplic*`) | `0x0C00_0000` / `0x0D00_0000` | `32 KiB` each | `MEIP`/`SEIP` or MSI | Dual-domain M/S APLIC (96 sources, Direct or MSI mode) |
| `Uart16550` | `0x1000_0000` | `256 B` | `10` | NS16550A serial console |
| VirtIO-MMIO Slots `0..7` | `0x1000_1000..0x1000_8FFF` | `4 KiB` stride | `1..8` (`1 + slot`) | Modern v2 split-virtqueue bus (`--virtio-transport mmio`) |
| `Imsic` M / S (`--aia aplic-imsic`) | `0x2400_0000` / `0x2800_0000` | `num_harts * 4 KiB` | `MEIP`/`SEIP` | Per-hart M/S interrupt files (255 EIIDs, MSI-X target) |
| PCIe ECAM Config Space | `0x3000_0000` | `256 MiB` | — | `pci-host-ecam-generic` buses `0..255` (`00:00.0` Root Bridge, `00:01.0..00:1F.0` endpoints) |
| PCIe 32-bit MMIO Window | `0x4000_0000` | `1 GiB` | Shared INTx `32..35` | Dynamic 32-bit BAR routing inside `PciHostBridge` |
| Main DRAM | `0x8000_0000` | Configurable | — | 4 KiB host-page-aligned buffer |
| PCIe 64-bit MMIO Window | `0x4_0000_0000` (default) | `16 GiB` | Shared INTx `32..35` | Dynamic 64-bit BAR routing (slides 1 GiB-aligned above DRAM when RAM > 14 GiB) |

### VirtIO Transport Mounting Policy (`VirtBoard`)

Matching upstream `qemu-system-riscv64 -M virt`, `--virtio-transport` defaults to **`pci`** (and accepts **`mmio`** for bare-metal `xv6` or minimal MMIO-only kernels). Regardless of transport, `VirtioBlkBackend` is mounted only when `--drive` is provided:

| Peripheral | DeviceID | PCI Identity (`0x1AF4`) | MMIO Slot / IRQ | Backend & Mounting Policy |
|---|---:|---|---|---|
| Block | `2` | `0x1042` (`0x010000`) | Slot `0` / IRQ `1` | `VirtioBlkBackend` (mounted only when `--drive` is specified) |
| RNG | `4` | `0x1044` (`0x00FF00`) | Slot `1` / IRQ `2` | `VirtioRngBackend` (enabled by default) |
| Console | `3` | `0x1043` (`0x078000`) | Slot `2` / IRQ `3` | `VirtioConsoleBackend` (`/dev/hvc0`; mounted unless `--console uart`) |
| Network | `1` | `0x1041` (`0x020000`) | Slot `3` / IRQ `4` | `VirtioNetBackend` (mounted when `--net user` or `--hostfwd`) |
| Filesystem | `26` | `0x105A` (`0x018000`) | Slots `4..7` / IRQs `5..8` | `VirtioFsBackend` (`--share <dir>[:<tag>][:ro\|:rw]`, up to **16** PCI / **4** MMIO) |
| GPU (2D) | `16` | `0x1050` (`0x038000`) | Next free slot | `VirtioGpuBackend` (mounted when `--vnc` is specified) |
| Input (Keyboard & Tablet) | `18` | `0x1052` (`0x098000`) | Next 2 free slots | 2× `VirtioInputBackend` (`KEYBOARD` + `TABLET`, mounted when `--vnc` is specified) |
| Sound (Audio Playback) | `25` | `0x1059` (`0x040100`) | Next free slot | `VirtioSndBackend` (mounted when `--audio != none`) |

`VirtBoard::ResetDevices()` resets `pci_host_` and any MMIO VirtIO slots first (`pci_host_` / `virtio_mmio_slots_` → `rtc_` → `uart_` → `sifive_test_`) so every peripheral deasserts its PLIC lines before `plic_.Reset()` and `clint_.Reset()`.

---

## 2. Platform MMIO Peripherals

### `Clint` (`src/hw/intc/clint.{hpp,cpp}`)

- **Registers:** `msip[h]` at `+0x0000 + 4*h` (bit 0 only), `mtimecmp[h]` at `+0x4000 + 8*h` (resets to `UINT64_MAX`), and `mtime` at `+0xBFF8`. Supports 1/2/4/8-byte aligned/unaligned little-endian register slicing.
- **Dual timing modes:**
  - *Instruction-driven* (bare-metal / `xv6`): `AdvanceTicks` / `AdvanceTo` advance `mtime_`.
  - *Wall-clock* (OpenSBI / Linux, `10 MHz`): `Mtime()` returns `mtime_.load(acquire) + WallClockTicks()` using overflow-safe 64-bit arithmetic without `__int128`.
- **Lock-free hot getters & atomic reset:** `Mtime`, `Mtimecmp`, `MtipPending`, and `MsipPending` are lock-free `acquire` loads. `wall_clock_epoch_ns_` is immutable once configured; `Clint::Reset()` and guest `mtime` writes rebase wall-clock time via a single atomic `mtime_.store(target - WallClockTicks(), release)` — eliminating two-field torn reads and TSan races. `on_ipi_wake_(h)` is invoked strictly outside `Clint::mu_`.

### `PlatformIrqController`, `Plic`, & RISC-V AIA (`Aplic`, `Imsic`, `AiaController`)

`VirtBoard` and all platform peripherals (`Uart16550`, `GoldfishRtc`, `VirtioMmioDevice`, `PciHostBridge`, `SmpCoordinator`) talk exclusively to the abstract Layer 2 `PlatformIrqController` contract (`src/hw/intc/irq_controller.hpp`), which is backed by either `Plic` (`--aia none`, default) or `AiaController` (`--aia aplic` / `--aia aplic-imsic`):

- **`Plic` (`src/hw/intc/plic.{hpp,cpp}`):**
  - **Registers (`32-bit` aligned):** Priority (`+0x000000`), pending bitmap (`+0x001000`), per-context enable (`+0x002000 + ctx*0x80`), priority threshold (`+0x200000 + ctx*0x1000`), and claim/complete (`+0x200004 + ctx*0x1000`). Context `2*h` drives `MEIP` and `2*h + 1` drives `SEIP`.
  - **Level-triggered gateway:** `SetIrq(irq, true)` sets `level_words_` and latches `pending_words_` iff unclaimed; `Claim` picks highest priority (`> threshold`, lowest ID tie-break), clears pending, and sets claimed; `Complete` (ignored if disabled for `ctx` per PLIC Spec §8) clears claimed and re-latches pending if `level_words_` remains asserted. `Peek()` returns the highest pending IRQ without mutating state.
  - **Asymmetric hart layouts (`PlicContextLayout`):** Supports both `SYMMETRIC_MS` (QEMU `virt`: Hart `h` -> `M = 2*h`, `S = 2*h + 1`) and `HART0_M_ONLY` (SiFive FU540: Hart 0 E51 -> `M = 0` only, Hart `h >= 1` U54 -> `M = 2*h - 1`, `S = 2*h`), with configurable MMIO base/size and source count (`95` on `virt`, `53` on `sifive_u`).
  - **Concurrency:** `Plic::mu_` is a leaf lock; `MeipPending`/`SeipPending` read lock-free atomic flags; `on_irq_wake_` fires strictly outside `Plic::mu_` on `false → true` transitions.
- **`Imsic` (`src/hw/intc/imsic.{hpp,cpp}`):**
  - Per-hart M-mode (`0x2400_0000`) and S-mode (`0x2800_0000`) 4 KiB interrupt files supporting 255 interrupt identities (`1..255`), `seteipnum_le` (`+0x00`) and `seteipnum_be` (`+0x04`) MMIO doorbells, and a dedicated aperture-checked `WriteMsi(addr, data)` sink that silently drops non-IMSIC addresses.
  - Exposes per-hart `ImsicCsrTarget` bridges for `miselect`/`mireg` and `siselect`/`sireg` (`eidelivery` `0x70`, `eithreshold` `0x72`, `eip0/2/4/6`, `eie0/2/4/6`, RO-0 even `eip8..62`/`eie8..62`) and atomic lowest-ID `ClaimTopei()`.
- **`Aplic` & `AiaController` (`src/hw/intc/aplic.{hpp,cpp}`, `src/hw/intc/aia_controller.{hpp,cpp}`):**
  - Dual-domain M-APLIC (`0x0C00_0000`, root) and S-APLIC (`0x0D00_0000`, child) with strict one-way delegation lock order (`M-Aplic::mu_ → S-Aplic::mu_`, never nested with `Imsic::mu_`).
  - Supports both **Direct Delivery mode** (`--aia aplic`: per-hart IDC `idelivery`/`iforce`/`ithreshold`/`topi`/`claimi` with side-effect-free `Peek()`) and **MSI Delivery mode** (`--aia aplic-imsic`: AIA §4.5.4/§4.9.1 `mmsiaddrcfg/h` & `smsiaddrcfg/h` with lock bit `L=1`, tear-free atomic S-mode config propagation, level-triggered EOI re-delivery via `setipnum_le`, and `genmsi`).

### `Uart16550` (`src/hw/misc/uart16550.{hpp,cpp}`)

- Full NS16550A register set (`RBR`/`THR`/`DLL`, `IER`/`DLM`, `IIR`/`FCR`, `LCR`, `MCR`, `LSR`, `MSR`, `SCR`) supporting Linux `serial8250` loopback autoconfig (`MCR.LOOP` → `MSR`) and `xv6` `THRE` semantics (`THR` write and `IER.TX_ENABLE` `0 → 1` latch `thre_ip_`; `IIR` read clears `thre_ip_` only when `THRE` is the reported cause; `Peek()` is side-effect-free).
- **Host OOM cap:** `rx_fifo_` is hard-capped at `kMaxRxFifoBytes = 4096` in both `PushRxByte()` and `MCR.LOOP` loopback paths. `tx_callback_` runs outside `Uart16550::mu_`; lock order is `Uart16550::mu_ → Plic::mu_`.

### `GoldfishRtc` (`src/hw/misc/goldfish_rtc.{hpp,cpp}`)

- 32-bit registers: `TIME_LOW` (`0x00`, latches upper 32 bits into `time_high_latch_` on `Read`, side-effect-free on `Peek()`), `TIME_HIGH` (`0x04`), `ALARM_LOW` (`0x08`, arms alarm), `ALARM_HIGH` (`0x0C`, sets high bits without arming), `IRQ_ENABLED` (`0x10`), `CLEAR_ALARM` (`0x14`), `ALARM_STATUS` (`0x18`), `CLEAR_INTERRUPT` (`0x1C`).
- **Overflow-safe & race-free alarms:** Clamps timer delays to `kMaxTimerDelayMs = 24h` (preventing `UINT64_MAX` `steady_clock` overflow and auto-rearming until target UTC time is reached). All `IoEventLoop` schedule/cancel callbacks run strictly outside `GoldfishRtc::mu_` (lock order `GoldfishRtc::mu_ → Plic::mu_`), guarded by `alarm_generation_` and a `pending_timer_ops_` / `timer_op_cv_` drain barrier waited on by `SetAlarmScheduler({}, {})` and `~GoldfishRtc()`.

### `SifiveTest` (`src/hw/sifive/sifive_test.{hpp,cpp}`)

- Reads return `0`. Offset `0` writes dispatch `0x5555` (`kFinisherPass` → `on_poweroff(0)`), `0x7777` (`kFinisherReset` → `on_reset()`), and `(code << 16) | 0x3333` (`kFinisherFail` → `on_poweroff(code ? code : 1)`).

### SiFive HiFive Unleashed (FU540-C000, `--machine sifive_u`) Peripherals (`src/machine/boards/sifive_u/sifive_u_map.hpp`)

| Peripheral | Base Address | Size | PLIC IRQ | Implementation |
|---|---|---|---|---|
| `Clint` | `0x0200_0000` | `64 KiB` | Local `MSIP`/`MTIP` | `1 MHz` `rtcclk` wall-clock timebase |
| `SifiveCCache` | `0x0201_0000` | `4 KiB` | `1..3` | `sifive_ccache.{hpp,cpp}` (`config = 0x060A1004`, monotonic `wayenable`, `flush64`/`flush32`) |
| `SifivePdma` | `0x0300_0000` | `1 MiB` | `23..30` | `sifive_pdma.{hpp,cpp}` (4-channel synchronous memory-to-memory DMA engine with per-channel DONE/ERR IRQs and SMP SMC code-page broadcast) |
| `SifiveLimSram` | `0x0800_0000` | `1.875 MiB` | — | `sifive_lim_sram.{hpp,cpp}` (L2 Loosely Integrated Memory SRAM, lazy-allocated on first non-zero write) |
| `Plic` | `0x0C00_0000` | `64 MiB` | `MEIP`/`SEIP` | 53 sources, `PlicContextLayout::HART0_M_ONLY` |
| `SifivePrci` | `0x1000_0000` | `4 KiB` | — | `sifive_prci.{hpp,cpp}` (`hfxosccfg` RDY=1, PLL `LOCK=1`, clock mux/reset regs) |
| `SifiveUart` (UART0 / UART1) | `0x1001_0000` / `0x1001_1000` | `4 KiB` each | `4` / `5` | `sifive_uart.{hpp,cpp}` (`ConsoleDevice`, `/dev/ttySIF0`, 4096 B RX FIFO, `txwm`/`rxwm`) |
| `SifivePwm` (PWM0 / PWM1) | `0x1002_0000` / `0x1002_1000` | `4 KiB` each | `42..45` / `46..49` | `sifive_pwm.{hpp,cpp}` (4 comparators per instance, lazy MMIO timebase evaluation, sticky/one-shot/zerocmp modes, Linux `pwm-sifive`) |
| `SifiveQspi` QSPI0 + `SpiNorFlash` | `0x1004_0000` | `4 KiB` | `51` | `sifive_qspi.{hpp,cpp}` + `spi_nor_flash.{hpp,cpp}` (32 MiB IS25WP256 JEDEC `9D 70 19` SPI NOR with JESD216 Rev 1.0 SFDP and sparse 4 KiB pages, Linux `/proc/mtd` `mtd0`) |
| `SifiveQspi` QSPI2 + `SdSpiCard` | `0x1005_0000` | `4 KiB` | `6` | `sifive_qspi.{hpp,cpp}` + `sd_spi_card.{hpp,cpp}` (SD v2.0 SDHC/SDSC SPI card behind `mmc-spi-slot`, wired to `--drive <disk.ext4>`, Linux `/dev/mmcblk0`) |
| `SifiveGpio` | `0x1006_0000` | `4 KiB` | `7..22` | `sifive_gpio.{hpp,cpp}` (16 pins, pull-up mask on pins 10/11, active-low `gpio-restart` pin 10 & `gpio-poweroff` pin 11 callbacks fired outside `mu_`) |
| `SifiveOtp` | `0x1007_0000` | `4 KiB` | — | `sifive_otp.{hpp,cpp}` (1024-word eFuse memory with deterministic board serial at `0xFC`/`0xFD`) |
| `CadenceGem` + `SifiveGemGxl` | `0x1009_0000` / `0x100A_0000` | `8 KiB` / `4 KiB` | `53` | `cadence_gem.{hpp,cpp}` (Cadence MACB/GEM 64-bit scatter-gather TX/RX DMA, Clause-22 Gigabit GMII PHY at addr `0`, GEMGXL TX clock selector, reusing Layer 2 `NetBackend` / Layer 3 `UserNetBackend` `--net user` & `--hostfwd`) |

---

## 3. PCIe ECAM Host Bridge (`src/hw/pci/`), Unified `VirtioTransport`, & Thin Transport Adapters

### Layer 1 PCIe ECAM Bus (`src/hw/pci/pci_device.{hpp,cpp}`, `src/hw/pci/pci_host.{hpp,cpp}`)

- **`PciDevice`:** Reusable Type 0 PCIe function base implementing standard 256-byte (4 KiB ECAM-padded) config space, 32-bit/64-bit MMIO BAR registration and sizing protocol, `Command` (`MSE`/`BME`/`INTX_DISABLE`), live `Status.INTX_STATUS` + `CAP_LIST`, a 4-byte-aligned Capability list builder starting at `0x40`, and generic **PCIe MSI-X (`cap_id = 0x11`)** support (12-byte capability, 4B/8B Table & PBA accessors, Function Mask & per-vector Mask PBA latching with out-of-lock unmask delivery, and PCIe §6.8.3.3 INTx suppression whenever MSI-X is enabled).
- **`PciHostBridge`:** Built-in QEMU `gpex-root` Host Bridge (`0x1B36:0x0008`, class `0x060000`) at `00:00.0` plus 31 Bus 0 endpoint slots (`00:01.0..00:1F.0`). Registers three static `Device` views (`EcamDevice`, `Mmio32Device`, `Mmio64Device`) into `AddressSpace` so `AddressSpace::mmio_regions_` stays static and lock-free while BAR remapping runs dynamically inside `PciHostBridge`, and binds a dedicated `MsiWriteSink` (`PlatformIrqController::WriteMsi`) into every attached `PciDevice`.
- **Shared INTx swizzle & lock hierarchy:** Swizzles `(slot, pin)` onto IRQs `32..35` (`32 + ((slot + pin - 1) & 3)`) using per-line 32-bit slot bitmasks (`irq_mu_ → PlatformIrqController`). `bar_mu_` is a pure leaf lock released *before* invoking `PciDevice::BarRead/Peek/Write`, and `msix_mu_` is released *before* invoking `MsiWriteSink` (`Imsic::WriteMsi`), keeping the global lock graph strictly acyclic.

### Unified `VirtioTransport` Core & Thin Adapters (`src/hw/virtio/virtio_{transport,pci,mmio}.{hpp,cpp}`)

- **`VirtioTransport` (`src/hw/virtio/virtio_transport.{hpp,cpp}`):** Single transport-independent VirtIO 1.2 modern core shared by both transports and all five backends:
  - **Features & split virtqueues:** Automatically advertises `VIRTIO_F_VERSION_1` (bit 32) and `VIRTIO_F_INDIRECT_DESC` (bit 28). Enforces VirtIO 1.2 §2.6 power-of-two `QueueNum` (`<= 32768` and `<= max_size`), loads `avail->idx` (`acquire`) / publishes `used->idx` (`release`) via `std::atomic_ref<uint16_t>` with unaligned fallback, guards all ring/descriptor additions with `CheckedAddU64`, and expands `VIRTQ_DESC_F_INDIRECT` tables (up to `1024` entries, cycle/nesting checked) into flat `VirtqChain`s.
  - **Bounded `VirtqChain` scatter/gather helpers:** `Partition`, `SumBytes`, `TotalWritableBytes`, `GatherReadable`, `StreamReadable` (4 KiB stack chunks), `ScatterWritable`, `ScatterWritableSpans`, and static `ScatterToDescs`.
  - **DMA SMC coherence:** `DmaWriteLocked`, `PushUsedLocked`, and `NotifyCodePages` notify `on_code_page_write_(page)` for every modified compiled code page.
  - **Two-phase `ResetAndDrain` gate:** Under `mu_`, waits on `reset_cv_`, sets `resetting_ = true`, runs `ResetLocked()` (clears registers/queues, invokes non-blocking `backend_->OnReset()`, lowers IRQ), releases `mu_` for `backend_->DrainAsync()`, then re-acquires `mu_` and clears `resetting_`. While `resetting_ == true`, guest status reads return `1` and non-reset writes are ignored while `WithLockedAccess()` stays open for exiting workers.
- **`VirtioPciDevice` (`src/hw/virtio/virtio_pci.{hpp,cpp}`):** Thin VirtIO 1.2 §4.1 Modern non-transitional `PciDevice` (`Vendor 0x1AF4`, `Device 0x1040 + dev_id`, `Revision 0x01`, `INTA`) exposing a 16 KiB 64-bit MMIO BAR0 (`COMMON_CFG` `0x0000`, `NOTIFY_CFG` `0x1000`, `ISR_CFG` `0x2000`, `DEVICE_CFG` `0x3000`, advertised via four Vendor-Specific PCI Capabilities `cap_id = 0x09`) plus an 8 KiB 64-bit MMIO BAR2 hosting the **PCIe MSI-X Table (`0x0000..0x0FFF`) and PBA (`0x1000..0x1FFF`)** with `1 + num_queues` vectors (`config_msix_vector` + per-queue `queue_msix_vector`). When MSI-X is enabled, `VirtioTransport` delivers per-queue and config-change vectors directly through `PciDevice::RaiseMsix()` without touching legacy `ISR_CFG` or INTx.
- **`VirtioMmioDevice` (`src/hw/virtio/virtio_mmio.{hpp,cpp}`):** Thin VirtIO 1.2 §4.2 MMIO v2 `Device` (`MagicValue = 0x74726976`, `Version = 2`, `VendorID = 0x554D4551`) wiring `VirtioTransport` directly to a dedicated PLIC IRQ line.

---

## 4. `AsyncIoPool` & Shared `VirtioAsyncDispatcher`

### `AsyncIoPool` (`src/hw/virtio/async_io_pool.{hpp,cpp}`)

Shared bounded worker pool (`clamp(hardware_concurrency, 2, 4)` workers, `kDefaultMaxQueueDepth = 2048`, strict FIFO `std::deque` order) backing `VirtioBlkBackend` and `VirtioFsBackend`:

- **Two-step reservation backpressure:** Callers invoke non-blocking `TryReserve()` *before* `PopAvail`. If full or stopping, `TryReserve()` sets `had_backpressure_ = true` and returns `false` without consuming guest descriptors. Otherwise `SubmitReserved(task)` cannot fail, and `CancelReservation()` releases unused reservations.
- **Cross-device capacity watchers:** `RegisterCapacityWatcher(cb)` / `UnregisterCapacityWatcher(id)` invoke registered backends strictly on worker threads (never inline on the caller) whenever capacity frees after backpressure, preventing starvation when a sibling device saturates the pool. `UnregisterCapacityWatcher` blocks until all active watcher invocations finish.
- **Deadlock-free `Shutdown()`:** Workers exit only when `stopping_ && queue_.empty() && !capacity_notify_pending_ && reserved_ == 0U`, preventing a concurrent pre-`Shutdown()` reservation from submitting into a dead pool.
- **WFI wake tracking:** `HasInFlight()` monitors `active_tasks_`; when `active_tasks_` drops `1 → 0`, `on_idle_wake_()` fires outside `mu_` so headless WFI harts re-evaluate idle conditions.

### `VirtioAsyncDispatcher` (`src/hw/virtio/virtio_async_dispatcher.{hpp,cpp}`)

Non-template asynchronous queue dispatcher (`kMaxQueues = 4`) shared by `VirtioBlkBackend` (1 queue) and `VirtioFsBackend` (2 queues):

- **Lock order:** Strict `VirtioMmioDevice::mu_ → VirtioAsyncDispatcher::mu_` (never nested with backend leaf locks such as `VirtioBlkBackend::flush_mu_`).
- **`DrainQueue` & `CompleteOnTransport`:** Loops `TryReserve` → `PopAvail` → `prepare_fn`, completing inline errors immediately or submitting async jobs wrapped in RAII `InFlightGuard` (moving `worker_task` into a local declared *after* `InFlightGuard` so task captures destroy strictly before `in_flight_` drops to zero). Pre-reset queued jobs abort early when `reset_gen_ != gen`; `CompleteOnTransport` re-checks `reset_gen_` under `VirtioMmioDevice::mu_` before writeback, raises IRQ only when `PushUsed` succeeds, and re-drains queues armed with `pending_redrain_`.
- **Destruction invariant:** Owning backends declare `VirtioAsyncDispatcher dispatcher_` as their **last** data member and explicitly call `dispatcher_.Detach(on_drained)` at the top of their destructor before closing backing fds or tearing down sub-objects.

---

## 5. VirtIO Block, RNG, Console, Networking, GPU, Input, Display & Audio Backends

### `VirtioBlkBackend` (`src/hw/virtio/virtio_blk.{hpp,cpp}`)

- Slot `0` (IRQ `1`, DeviceID `2`, `VIRTIO_BLK_F_FLUSH`, 1 queue `max_size = 128`). Uses stateless POSIX `pread`/`pwrite`/`fsync` on `O_RDWR | O_CLOEXEC` fds (or `std::shared_mutex`-guarded `mem_image_` for tests).
- Enforces `kMaxRequestBytes = 4 MiB` via `VirtqChain::SumBytes` on both sync (zero-copy `DramHostPtr` + `NotifyCodePages`) and async paths (`thread_local` read scratch capped at `4 MiB`, `WriteSlice` direct writes).
- **`VIRTIO_BLK_T_FLUSH` write-sequence barrier:** Under leaf lock `flush_mu_` (`VirtioMmioDevice::mu_ → flush_mu_`), each `kReqOut` allocates `write_seq = ++next_write_seq_` in `active_write_seqs_`, while `kReqFlush` captures `barrier_seq = next_write_seq_`. `kReqOut` removes its sequence via RAII `WriteSeqGuard` and notifies `flush_cv_` immediately after `WriteDisk()`. `kReqFlush` waits until `dispatcher_.ResetGen() != job.gen` or no `seq <= barrier_seq` remains (deadlock-free via FIFO `AsyncIoPool`), then executes `fsync`. `OnReset()` calls `dispatcher_.BeginReset()` then locks `flush_mu_` around `flush_cv_.notify_all()` so waiting flush workers never miss a reset wakeup.

### `VirtioRngBackend` (`src/hw/virtio/virtio_rng.{hpp,cpp}`)

- Slot `1` (IRQ `2`, DeviceID `4`, 1 queue `max_size = 64`). Synchronously fills writable descriptors via `DramHostPtr` + `FillHostEntropy` (`arc4random_buf` on macOS/BSD, `getrandom`/`/dev/urandom` on Linux) + `NotifyCodePages`.

### `VirtioConsoleBackend` (`src/hw/virtio/virtio_console.{hpp,cpp}`)

- Slot `2` (IRQ `3`, DeviceID `3`, `/dev/hvc0`, `VIRTIO_CONSOLE_F_SIZE`, RX queue `0` + TX queue `1`, `max_size = 64`, 4-byte `cols`/`rows` config defaulting to `80x24`).
- `ProcessTx` streams readable descriptors via `chain.StreamReadable` capped at `kMaxTxBytesPerChain = 64 KiB` (zero heap allocation).
- `DrainRx` bounds `rx_buffer_` at `kMaxRxBufferBytes = 4096`, stages bytes on the stack, scatters via `chain.ScatterWritable`, and pops strictly `written` bytes to preserve rollback on partial/failed DMA.
- `SetSize(cols, rows, &access)` updates config and calls `NotifyConfigChange()` on host `SIGWINCH`.

### `VirtioNetBackend` & Rootless `libslirp` `UserNetBackend` (`src/hw/virtio/virtio_net.{hpp,cpp}`, `src/host/net/`)

- **`VirtioNetBackend`:** Slot `3` (IRQ `4`, DeviceID `1`, `VIRTIO_NET_F_MAC | VIRTIO_NET_F_STATUS`, fixed 12-byte `virtio_net_hdr_v1`, RX queue `0` + TX queue `1`, `max_size = 256`, Ethernet frame bounds `14..1522` B). Uses `ScatterWritableSpans` on RX with bounded `rx_pending_` (`128` frames, tail-drop) and `GatherReadable` on TX. `OnReset()` clears only `rx_pending_` (never resets `UserNetBackend` while `IoEventLoop` is running).
- **`UserNetBackend` (`libslirp` + `IoEventLoop`):**
  - Confines `<libslirp.h>` / `<glib.h>` to `user_net_backend.cpp` behind pImpl; zero global state (multiple independent instances supported); ignores `SIGPIPE` once via `std::call_once`.
  - Virtual IPv4 NAT subnet `10.0.2.0/24`: Guest `10.0.2.15` (built-in DHCPv4), Gateway `10.0.2.2` (host loopback alias), DNS `10.0.2.3:53` (forwards to host resolver).
  - **100% event-driven on `IoEventLoop`:** All `libslirp` calls run strictly on the single I/O loop thread. `SyncSlirpPollState()` reconciles `slirp_pollfds_fill_socket()` onto `IoEventLoop` watches and arms a one-shot timer only when `timeout_ms != UINT32_MAX`. `OnUnregisterPollSocket` removes the `libuv` watch synchronously before `libslirp` closes the fd.
  - **Non-blocking TX & safe detach:** `SendFrame()` queues under `tx_mu_` (cap `256` frames) and posts a token-guarded drain task (`VirtioMmioDevice::mu_ → tx_mu_ → IoEventLoop::task_mu_`). `DetachFromEventLoop()` invalidates the token and runs a synchronous `RunOnLoopSync` barrier before `slirp_cleanup()`.
  - **`--hostfwd` & warm reboot:** Supports repeatable `--hostfwd tcp:[bind_addr]:<host_port>-[guest_ip]:<guest_port>` (including ephemeral `host_port = 0`, queried via `BoundHostFwdPorts()`). `UserNetBackend::Reset()` (called during warm reboot while `IoEventLoop` is stopped) recreates `Slirp*` and re-binds every rule on its exact pinned host port.

### `VirtioGpuBackend`, `VirtioInputBackend`, & Zero-Dependency `VncServer` (`src/hw/virtio/virtio_{gpu,input}.{hpp,cpp}`, `src/host/display/`)

- **`DisplaySink` contract (`src/host/display/display_backend.hpp`):** Decouples Layer 2 VirtIO GPU/Input devices from Layer 3 host display servers via a canonical 32-bpp little-endian `B8G8R8X8` framebuffer interface (`PresentFrame`, `BlankDisplay`, `SetKeyboardCallback`, `SetPointerCallback`, `Reset`).
- **`VirtioGpuBackend` (VirtIO 1.2 §5.7 2D, DeviceID `16`, PCI `0x1AF4:0x1050`):**
  - Implements `controlq` (queue `0`, `max_size = 64`) and `cursorq` (queue `1`, `max_size = 16`), advertising 1 scanout (`num_scanouts = 1`) seeded from `DisplaySink::PreferredWidth()/PreferredHeight()`.
  - Handles the full 2D command lifecycle (`GET_DISPLAY_INFO`, `RESOURCE_CREATE_2D`, `RESOURCE_UNREF`, `SET_SCANOUT`, `RESOURCE_FLUSH`, `TRANSFER_TO_HOST_2D`, `RESOURCE_ATTACH_BACKING`, `RESOURCE_DETACH_BACKING`, plus `UPDATE_CURSOR`/`MOVE_CURSOR` acknowledgements), echoing `VIRTIO_GPU_FLAG_FENCE` + `fence_id` on every response.
  - Supports all 8 VirtIO-GPU 32-bpp pixel formats with a zero-conversion fast path for `B8G8R8X8_UNORM` / `B8G8R8A8_UNORM`, scatter-gather guest backing DMA, and host OOM guards (`256` resources, `4096×4096` max surface, `128 MiB` total VRAM, `16,384` backing entries).
- **`VirtioInputBackend` (VirtIO 1.2 §5.8, DeviceID `18`, PCI `0x1AF4:0x1052`):**
  - Instantiated twice when `--vnc` is active: `VirtioInputKind::KEYBOARD` (`"prism-rv VirtIO Keyboard"`, `EV_KEY` keys `1..127`) and `VirtioInputKind::TABLET` (`"prism-rv VirtIO Tablet"`, `EV_ABS` `ABS_X`/`ABS_Y` in `0..32767`, `BTN_LEFT`/`MIDDLE`/`RIGHT`, `EV_REL` `REL_WHEEL`).
  - Serves the 136-byte `select`/`subsel` config space (`ID_NAME`, `ID_SERIAL`, `ID_DEVIDS`, `PROP_BITS`, `EV_BITS`, `ABS_INFO`) and delivers 8-byte `virtio_input_event` structs over `eventq` (bounded 512-event FIFO, plus `statusq` LED acks).
- **`VncServer` (`src/host/display/vnc_{auth,config,keymap,server}.{hpp,cpp}`):**
  - Pure C++20 RFC 6143 (RFB 3.3 / 3.7 / 3.8) server with **zero new external dependencies**, driven strictly by `IoEventLoop` non-blocking POSIX TCP watches (`--vnc <port|host:port>[,password=<pwd>]`, `--display <WxH>` default `1024x768`, even dimensions `320x200..3840x2160`).
  - Supports both `SecurityType::None (1)` (default) and standard RFC 6143 §7.2.2 `VncAuth (2)` DES challenge-response authentication (`password=<pwd>`, compatible with macOS built-in Screen Sharing.app), **RFC 6143 §7.7.4 Hextile (`encoding = 5`)** tile compression alongside `Raw (0)` native 32-bpp little-endian BGRX zero-conversion updates, generic `SetPixelFormat` translation (8/16/32-bpp LE/BE), `DesktopSize (-223)` dynamic resize, dirty-rectangle coalescing under `fb_mu_`, bounded 32 MiB TX queue, X11 keysym → Linux `KEY_*` translation, absolute tablet coordinate scaling + wheel events, and warm-reboot `Reset()` preserving the bound listening socket.
  - **Standalone Graphical Desktop RootFS (`scripts/linux.py fetch/run --desktop`):** Builds a dedicated `tmp/linux/desktop.ext4` (512 MiB Alpine `riscv64` Xorg DRM KMS `modesetting` + `xf86-input-evdev` + `jwm` + `xterm` + `pcmanfm` + `xclock`/`xeyes`/`xcalc` + `alsa-utils`, isolated from minimal CLI `rootfs.ext4`) provisioned natively via `apk` inside `prism-rv`.
  - **Lock ordering:** `VirtioTransport::mu_ → VncServer::fb_mu_ → IoEventLoop::task_mu_`; input callbacks copy under leaf lock `cb_mu_` and execute strictly on the `IoEventLoop` thread outside `fb_mu_`/`cb_mu_`, while a dedicated loop-thread `loop_on_thread_` pointer keeps `RemoveFd` / `::close` strictly race-free across `DetachFromEventLoop()`.

### `VirtioSndBackend` & Zero-Dependency `HostAudioBackend` (`src/hw/virtio/virtio_snd.{hpp,cpp}`, `src/host/audio/`)

- **`AudioSink` contract (`src/host/audio/audio_backend.hpp`):** Decouples Layer 2 `VirtioSndBackend` from Layer 3 host audio implementations with non-blocking async lifecycle (`Prepare`, `Start`, `Stop`, `Release`), PCM playback submission (`SubmitPcm`), completion callbacks on `IoEventLoop`, and synchronous warm-reboot/reset cleanup (`Reset`).
- **`VirtioSndBackend` (VirtIO 1.2 §5.14, DeviceID `25`, PCI `0x1AF4:0x1059`, class `0x040100`):**
  - Exposes 16-byte read-only config space (`jacks = 0`, `streams = 1`, `chmaps = 1`, `controls = 0`) and 4 virtqueues: `controlq` (`0`, `max_size = 64`), `eventq` (`1`, `max_size = 16`, leaves guest buffers parked), `txq` (`2`, `max_size = 128`), and `rxq` (`3`, `max_size = 16`, returns `VIRTIO_SND_S_NOT_SUPP` at the final 8 writable bytes).
  - Advertises 1 stereo playback stream (`stream_id = 0`, `OUTPUT`, `1..2` channels, `S16_LE` / `S32_LE` / `FLOAT_LE`, `8000..48000 Hz`, channel map `FL`/`FR`) with full ALSA `virtio_snd` control queries (`PCM_INFO`, `CHMAP_INFO`, `JACK_INFO`, `PCM_SET_PARAMS`) and async state machine (`IDLE → SET_PARAMS → PREPARED ↔ RUNNING → IDLE`).
  - Enforces strict host OOM guards (`4 MiB` max buffer, `1 MiB` max period, `128` max in-flight TX buffers, `16 MiB` max total in-flight PCM) and non-destructive `DrainAsync()` (only invoking `AudioSink::Reset()` when `OnReset()` armed `needs_sink_reset_`).
- **`HostAudioBackend` (`src/host/audio/audio_config.{hpp,cpp}`, `src/host/audio/host_audio_backend.{hpp,cpp}`):**
  - Zero new `vcpkg` dependencies: links macOS system `AudioToolbox.framework` (`AudioQueue`) behind a pImpl boundary on Apple hosts (`AudioToolbox/*` forbidden in `.hpp` files) and provides cross-platform `IoEventLoop`-paced `null` and `wav:<path>` capture sinks everywhere (`--audio none|auto|coreaudio|null|wav:<path>`).
  - **macOS `AudioQueue` (`auto` / `coreaudio`):** Uses 8 hardware buffers with automatic reallocation on larger periods, non-blocking `Post()` from CoreAudio's real-time callback onto `IoEventLoop`, and seamless fallback to paced `null` in `auto` mode if no audio output device exists on a headless host.
  - **Paced `null` & `wav:<path>`:** Accumulates monotonic nanosecond period deadlines on `IoEventLoop` without drift; `wav:<path>` writes standard 44-byte RIFF/WAVE headers (PCM for `S16_LE`/`S32_LE`, IEEE float for `FLOAT_LE`) and rewrites headers cleanly on format changes.
  - **Concurrency & WFI continuity:** All `AudioQueue` lifecycle calls, `IoEventLoop` timers, and WAV writes execute single-threaded on `IoEventLoop`; `Stop`/`Release` guarantee every uncompleted `txq` token drains before the control response completes (VirtIO 1.2 §5.14.6.6.5); `HasActiveStream()` keeps headless WFI harts awake while audio playback is active.
  - **Desktop integration:** `scripts/linux.py run --desktop` enables `--audio auto` by default and `desktop.ext4` bundles `alsa-utils` (`speaker-test`, `aplay`), while initramfs bundles `soundcore`, `snd`, `snd-timer`, `snd-pcm`, and `virtio_snd`.
