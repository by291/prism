# SiFive HiFive Unleashed (`sifive_u`) Complete Peripheral Alignment Design

**Date:** 2026-12-13  
**Status:** Draft (pending user approval)  
**Scope:** Align `prism-rv`'s `--machine sifive_u` board with QEMU `sifive_u` (`hw/riscv/sifive_u.c`, SiFive FU540-C000) across all SoC peripherals, DTB nodes, CLI/script integration, and end-to-end Linux 6.12 verification.

---

## 1. Intent & Why

Today, `SifiveUBoard` boots heterogeneous OpenSBI + Debian Linux 6.12 across Hart 0 (E51 M-only) and Harts `1..N-1` (U54 Sv39) with CLINT, L2 CCache, asymmetric 53-source PLIC, PRCI, UART0/1, GPIO (pin 10 warm reset + pin 11 clean poweroff), and OTP. However, it has no networking, no block storage, and lacks the remaining FU540 SoC peripherals that QEMU's `sifive_u` emulates.

This design completes QEMU `sifive_u` hardware parity so `--machine sifive_u` becomes a first-class networked, storage-backed RISC-V SoC board capable of running real Linux 6.12 workloads (`eth0` over `libslirp` NAT/`--hostfwd`, `/dev/mmcblk0` `ext4` over `--drive`, `/sys/class/pwm/pwmchip*`, SPI NOR Flash, 4-channel PDMA, and L2 LIM SRAM) without adding any external dependencies or violating the 6-layer Include DAG.

---

## 2. Goals, Non-Goals, and Anti-Goals

### Goals
1. **Cadence GEM Gigabit Ethernet (`0x1009_0000` + `GEMGXL 0x100A_0000`, PLIC IRQ `53`) + Generic GMII PHY:** Reuse the existing Layer 2 `NetBackend` / Layer 3 `UserNetBackend` (`libslirp`) stack so `--machine sifive_u --net user --hostfwd ...` brings up Linux `macb` (`eth0`), DHCP (`10.0.2.15`), outbound HTTP, and inbound TCP port forwarding.
2. **Unified SiFive QSPI Controller (`SifiveQspi`) + `SpiSlave` Interface:** One clean SPI master controller powering:
   - **`QSPI2` (`0x1005_0000`, PLIC IRQ `6`) + `SdSpiCard` (`mmc-spi-slot`):** Wires `--drive <disk.ext4>` to Linux `spi-sifive` + `mmc_spi` + `mmc_block` (`/dev/mmcblk0`) with persistent read/write `ext4` across warm reboot.
   - **`QSPI0` (`0x1004_0000`, PLIC IRQ `51`) + `SpiNorFlash` (`jedec,spi-nor`):** 32 MiB lazy-allocated IS25WP256 JEDEC SPI NOR Flash matching QEMU `sifive_u`.
3. **SiFive PWM0 / PWM1 (`0x1002_0000`, `0x1002_1000`, PLIC IRQs `42..45`, `46..49`):** Full 4-comparator FU540 PWM controllers compatible with Linux `pwm-sifive.ko` (`/sys/class/pwm/pwmchip0..1`).
4. **SiFive PDMA (`0x0300_0000`, 1 MiB, PLIC IRQs `23..30`):** 4-channel physical memory-to-memory DMA engine with completion/error PLIC IRQs and SMP SMC code-page broadcast.
5. **L2 LIM SRAM (`0x0800_0000`, 1.875 MiB):** Lazy-allocated FU540 Loosely Integrated Memory SRAM region (`SifiveLimSram`) for bare-metal/firmware/U-Boot compatibility.
6. **QEMU-Aligned FU540 DTB, CLI, Scripts, and Tests:** Emit all corresponding nodes in `BuildSifiveUFdt`, unlock `--drive`, `--net`, and `--hostfwd` on `sifive_u` in `ValidateBoardConfig` and `scripts/linux.py`, bundle required Debian 6.12 modules in `initramfs-sifive.cpio.gz` for automatic `modalias`/`modprobe` coldplug, and verify end-to-end in unit tests + Linux 6.12 system tests.

### Non-Goals
- **No VirtIO or PCIe on `sifive_u`:** Real FU540 silicon has no VirtIO/PCIe; `--aia`, `--vnc`, `--share`, `--audio`, `--console virtio`, and `--virtio-transport` remain explicitly rejected on `sifive_u`.
- **No BootROM / MSEL / U-Boot ZSBL-FSBL execution pipeline:** OpenSBI `fw_dynamic` direct firmware boot remains the primary boot path (MSEL/MaskROM at `0x0000_1000`/`0x0001_0000` are deferred unless U-Boot multi-stage boot is requested later).
- **No PTP hardware timestamping or multi-queue GEM TX/RX:** Single Queue 0 GEM (`macb` default on FU540) with software checksums keeps the DMA engine small, deterministic, and race-free.
- **No real-time sub-microsecond PWM pin toggling:** `SifivePwm` advances counters purely lazily on MMIO `Read`/`Write` against host monotonic time (`std::chrono::steady_clock`) with zero `IoEventLoop` timer coupling (Linux `pwm-sifive.ko` does not use PWM comparator IRQs).

### Anti-Goals
- **No duplicate host networking stack:** `CadenceGem` must reuse `NetBackend` / `UserNetBackend` verbatim rather than touching `libslirp` directly in Layer 2.
- **No duplicate QSPI controller code:** `QSPI0` and `QSPI2` must instantiate the same `SifiveQspi` class with pluggable `SpiSlave` devices.
- **No Alpine default regression:** Default `virt` remains 100% lightweight Alpine; Debian 6.12 stays strictly scoped to `--sifive` (`Image-sifive` + `initramfs-sifive.cpio.gz`).

---

## 3. Approaches Considered

| Approach | Summary | Trade-offs |
|---|---|---|
| **A (Selected)** | **Complete QEMU `sifive_u` SoC peripheral alignment in one design:** `CadenceGem` + `GemGxl` + MDIO PHY, unified `SifiveQspi` (`QSPI2`+`SdSpiCard` & `QSPI0`+`SpiNorFlash`), `SifivePwm` (PWM0/1), `SifivePdma` (4-ch DMA), and `SifiveLimSram` (L2 LIM), plus DTB, CLI, `initramfs-sifive`, unit tests, and full Linux 6.12 end-to-end tests. | Larger implementation footprint than I/O-only, but each device is an isolated Layer 2 module with clear boundaries and unit tests; achieves full MMIO/DTB parity with QEMU `sifive_u` in one cohesive pass. |
| **B** | **Core I/O only:** Implement only `CadenceGem` (`eth0`) and `SifiveQspi` + `SdSpiCard` (`/dev/mmcblk0`), omitting PWM, PDMA, QSPI0 NOR Flash, and L2 LIM. | ~35–40% smaller upfront, but leaves DTB and hardware inventory visibly incomplete compared to QEMU `sifive_u`. |
| **C** | **Two-phase split:** Phase 1 delivers GEM + QSPI2/SD; Phase 2 delivers PWM/PDMA/QSPI0/L2 LIM in a second design/review cycle. | Smaller per-phase review batches, but adds an extra design/doc cycle when the remaining peripherals are self-contained and straightforward. |

The user selected **Approach A**.

---

## 4. Architecture & Constraints

### Layering & Include DAG Compliance
All new peripheral implementations live in **Layer 2 (`prism_devices`)**, with constants in **Layer 0 (`prism_core`)**, DTB emission in **Layer 2 (`prism_loader`)**, and board wiring in **Layer 4 (`prism_machine`)**:

- **Layer 0 (`src/core/sifive_u_map.hpp`):** Single source of truth for all FU540 MMIO bases, sizes, PLIC IRQs, and PRCI clock indices:
  - `kL2LimBase = 0x0800'0000`, `kL2LimSize = 0x001E'0000` (1.875 MiB)
  - `kPdmaBase = 0x0300'0000`, `kPdmaSize = 0x0010'0000` (1 MiB), `kPdmaIrqBase = 23` (`23..30`: 4 channels × `{done, err}`)
  - `kPwm0Base = 0x1002'0000`, `kPwm0Size = 0x1000`, `kPwm0IrqBase = 42` (`42..45`)
  - `kPwm1Base = 0x1002'1000`, `kPwm1Size = 0x1000`, `kPwm1IrqBase = 46` (`46..49`)
  - `kQspi0Base = 0x1004'0000`, `kQspi0Size = 0x1000`, `kQspi0Irq = 51`
  - `kQspi2Base = 0x1005'0000`, `kQspi2Size = 0x1000`, `kQspi2Irq = 6`
  - `kGemBase = 0x1009'0000`, `kGemSize = 0x2000`, `kGemIrq = 53`
  - `kGemGxlBase = 0x100A'0000`, `kGemGxlSize = 0x1000`
  - PRCI clock indices: `kPrciClkCorePll = 0`, `kPrciClkDdrPll = 1`, `kPrciClkGemgxlPll = 2`, `kPrciClkTlclk = 3`
- **Layer 2 (`src/devices/`):**
  - `cadence_gem.{hpp,cpp}` (`CadenceGem` + `SifiveGemGxl`, depends only on `core/`, `mmu/address_space.hpp`, `devices/platform_irq_controller.hpp`, `devices/net_backend.hpp`)
  - `spi_slave.hpp` (abstract `SpiSlave` interface)
  - `sifive_qspi.{hpp,cpp}` (`SifiveQspi`)
  - `sd_spi_card.{hpp,cpp}` (`SdSpiCard` implementing `SpiSlave`, backed by POSIX raw file I/O)
  - `spi_nor_flash.{hpp,cpp}` (`SpiNorFlash` implementing `SpiSlave`, 32 MiB IS25WP256 lazy-allocated)
  - `sifive_pwm.{hpp,cpp}` (`SifivePwm`)
  - `sifive_pdma.{hpp,cpp}` (`SifivePdma`)
  - `sifive_lim_sram.{hpp,cpp}` (`SifiveLimSram`)
- **Layer 2 (`src/loader/sifive_u_fdt.{hpp,cpp}`):** Emits QEMU-compatible DTB nodes and `/aliases/ethernet0`.
- **Layer 4 (`src/machine/sifive_u_board.{hpp,cpp}`, `src/machine/board_factory.cpp`):** Instantiates and registers all FU540 peripherals, wires `BindHostBackends` for `UserNetBackend` -> `CadenceGem::ReceiveFrame`, wires `--drive` (`cfg.disk_path`) to `SdSpiCard`, and updates `ValidateBoardConfig`.

### Concurrency & Lock Ordering
Strict preservation of global lock order (zero deadlocks, TSan-clean):
1. `CadenceGem::mu_` → `UserNetBackend::tx_mu_` → `IoEventLoop::task_mu_` (guest TX path, identical to `VirtioNet`).
2. `CadenceGem::mu_` → `PlatformIrqController::mu_` (RX & TX IRQ updates; `UserNetBackend::EmitRxFrame` copies its `rx_cb_` under `rx_cb_mu_` and invokes `CadenceGem::ReceiveFrame` outside `rx_cb_mu_` on the `IoEventLoop` thread).
3. `CadenceGem::mu_` and `SifivePdma::mu_` MUST be released (or never held across callbacks if unnecessary; actually `on_dma_code_page_write` only calls lock-free atomic `AddressSpace` / `SmpCoordinator::BroadcastCodePageWrite`, still keeping DMA buffers copied cleanly). Specifically, `CadenceGem::ReceiveFrame` and `SifivePdma` invoke `on_dma_code_page_write_(page_addr)` for every 4 KiB DRAM page written by DMA so SMP JIT SMC coherency holds across all U54 harts.
4. During warm reboot (`SmpCoordinator` paused and `IoEventLoop` stopped): `Machine` calls `user_net_->Reset()` and `board_->ResetDevices()`, which resets `CadenceGem`, `SifiveGemGxl`, `SifiveQspi` (0 & 2), `SdSpiCard`, `SpiNorFlash`, `SifivePwm` (0 & 1), `SifivePdma`, `SifiveLimSram`, `Uart0/1`, `Gpio`, `Prci`, `Otp`, `CCache`, `Plic`, and `Clint` in clean peripheral-before-PLIC order.

---

## 5. Detailed Subsystem Designs

### 5.1 Cadence GEM Ethernet + MDIO PHY + GEMGXL (`cadence_gem.{hpp,cpp}`)

#### Register & Capabilities Surface (matching Linux `drivers/net/ethernet/cadence/macb_main.c` & QEMU `cadence_gem.c`)
- **Aperture 1 (`CadenceGem`, `0x1009_0000`, `0x2000` bytes, PLIC IRQ `53`):**
  - `0x000` `NWCTRL`: `RXEN` (bit 2), `TXEN` (bit 3), `MAN_PORT_EN` (bit 4), `CLR_STAT` (bit 5), `STARTTX` (bit 9), `HALTTX` (bit 10).
  - `0x004` `NWCFG`: `SPEED` (0), `FD` (1), `JUMBO` (3), `COPY_ALL` (4), `NO_BCAST` (5), `UNI_HASH` (6), `MULTI_HASH` (7), `BIG` (8), `GIGE` (10), `RXOFFS` (15:14, `0..3` byte RX buffer alignment offset), `FCS_REMOVE` (17), `DBW` (22:21).
  - `0x008` `NWSR` (RO): bit 2 `MDIO_IDLE = 1`.
  - `0x010` `DMACFG`: `RXBUFSZ` (23:16, in 64-byte units), `ADDR64` (30 — selects 16-byte extended descriptors `[addr_lo, ctrl, addr_hi, rsvd]` vs. 8-byte 32-bit descriptors `[addr_lo, ctrl]`).
  - `0x014` `TSR` (W1C status: `USED` bit 0, `TXGO` bit 3 RO, `TXCOMP` bit 5).
  - `0x018` `RBQP` / `0x4D4` `RBQPH`: RX descriptor ring base (64-bit). Writing `RBQP` resets the internal RX ring cursor to the new base.
  - `0x01C` `TBQP` / `0x4C8` `TBQPH`: TX descriptor ring base (64-bit). Writing `TBQP` resets the internal TX ring cursor to the new base.
  - `0x020` `RSR` (W1C status: `BNA` bit 0, `REC` bit 1).
  - `0x024` `ISR` (W1C because `DESIGNCFG1.IRQCOR == 0`), `0x028` `IER` (WO: clears mask bits in `IMR`), `0x02C` `IDR` (WO: sets mask bits in `IMR`), `0x030` `IMR` (RO: reset `0xFFFF'FFFF`, `1` = masked). Interrupt line asserts iff `(isr_ & ~imr_) != 0`.
  - `0x034` `PHY_MAINT` (Clause 22 MDIO): responds at PHY address `0` (`ethernet-phy@0`), returning `0xFFFF` for all other PHY addresses. Implements IEEE 802.3 Gigabit **Generic PHY** registers (`BMCR=0x1140` with self-clearing reset bit 15, `BMSR=0x796D` link up + AN complete + extended status, `PHYSID1=0x0141`, `PHYSID2=0x0CC2`, `ADVERTISE=0x01E1`, `LPA=0xCDE1`, `CTRL1000=0x0300`, `STAT1000=0x3800`, `ESTATUS=0x3000`, plus R/W scratch for remaining regs).
  - `0x080..0x084` `HASH_BOT`/`HASH_TOP`, `0x088..0x0A4` `SA1B/T..SA4B/T` (`SA1` initialized to MAC `52:54:00:12:34:56` matching DTB `local-mac-address`).
  - `0x0FC` `MID` (RO): `0x0002'0118` (GEM revision ID >= 2).
  - `0x100..0x1AC` Statistics counters (clear-on-read, plus `NWCTRL.CLR_STAT` clears all).
  - `0x280` `DESIGNCFG1`: `0x0004'0000` (`IRQCOR = 0` -> W1C `ISR`, 64-bit DMA bus).
  - `0x284` `DESIGNCFG2`: `0x0000'0111`.
  - `0x294` `DESIGNCFG6`: `0x0080'0000` (`DAW64 = 1` for 64-bit DMA descriptors; single Queue 0).
- **Aperture 2 (`SifiveGemGxl`, `0x100A_0000`, `0x1000` bytes):**
  - `0x00` `tx_clk_sel` (R/W 32-bit, reset `0`): `0` = 1000 Mbps GMII, `1` = 10/100 Mbps MII.

#### TX & RX DMA Frame Semantics
- **TX Path:** Triggered on `NWCTRL.STARTTX` while `NWCTRL.TXEN == 1`:
  - Walks TX descriptor ring up to a guard limit (`kMaxTxBurstDescs = 256` descriptors per kick, `kMaxFrameBytes = 2048`).
  - Accumulates scatter-gather fragments until `TX_LAST` (bit 15).
  - Marks `TX_USED` (bit 31) on the first descriptor of each completed frame; advances cursor (wrapping to base on `TX_WRAP` bit 30).
  - Forwards raw L2 Ethernet frame (`>= 14` bytes) to `net_backend_->SendFrame(frame)`.
  - Sets `TSR.TXCOMP`, `ISR.TXCOMP` (and `TSR.USED`/`ISR.TXUSED` when reaching a `TX_USED` descriptor), updating PLIC IRQ `53`.
- **RX Path (`ReceiveFrame(std::span<const uint8_t> frame)`):**
  - Drops if `!rx_enabled` or `rbqp == 0` or `frame.size() < 14` or `frame.size() > 2044`.
  - Applies L2 address filtering: accepts if `COPY_ALL` (promiscuous), broadcast (`ff:ff:ff:ff:ff:ff` when `!NO_BCAST`), multicast (when `MULTI_HASH` hash bit matches or `COPY_ALL`), or unicast matching any enabled `SA1..SA4` MAC filter.
  - Pads payload to minimum 60 bytes (IEEE 802.3), optionally appends 4-byte Ethernet CRC-32 FCS when `!(NWCFG & FCS_REMOVE)`, and prefixes `rx_offset = (NWCFG >> 14) & 3` zero bytes per `NET_IP_ALIGN`.
  - Verifies sufficient free (`RX_USED == 0`) RX descriptors before committing; on exhaustion sets `RSR.BNA` + `ISR.RXUSED` and raises IRQ.
  - Writes payload into guest DRAM with `on_dma_code_page_write_` notifications, sets `RX_USED` (addr bit 0) on every descriptor used, sets `RX_SOF` (ctrl bit 14) on first and `RX_EOF` (ctrl bit 15) + frame byte count (bits 12:0) + match flags on last, sets `RSR.REC` + `ISR.RXCOMP`, and raises PLIC IRQ `53`.
  - **Reset invariant:** `CadenceGem::Reset()` clears GEM registers and descriptors only; it NEVER calls `net_backend_->Reset()` (matching `VirtioNet` concurrency contract).

---

### 5.2 Unified SiFive QSPI Controller + `SdSpiCard` + `SpiNorFlash`

#### `SpiSlave` Interface (`src/devices/spi_slave.hpp`)
```cpp
class SpiSlave {
 public:
  virtual ~SpiSlave() = default;
  virtual void SetChipSelect(bool active) = 0;
  virtual uint8_t TransferByte(uint8_t tx_byte) = 0;
  virtual void Reset() = 0;
};
```

#### `SifiveQspi` Controller (`src/devices/sifive_qspi.{hpp,cpp}`)
- 4 KiB MMIO window (instantiated for both `QSPI0` at `0x1004_0000` / IRQ `51` and `QSPI2` at `0x1005_0000` / IRQ `6`).
- Registers per FU540 Manual §19 and Linux `drivers/spi/spi-sifive.c`:
  - `0x00` `sckdiv` (reset `0x03`), `0x04` `sckmode`, `0x10` `csid`, `0x14` `csdef` (reset `0x01`), `0x18` `csmode` (`0=AUTO`, `2=HOLD`, `3=OFF`), `0x28` `delay0`, `0x2C` `delay1`, `0x40` `fmt` (bit 3 `dir`: `0=RX`, `1=TX`), `0x48` `txdata`, `0x4C` `rxdata`, `0x50` `txmark`, `0x54` `rxmark`, `0x60` `fctrl`, `0x64` `ffmt`, `0x70` `ie`, `0x74` `ip`.
- 8-byte `rx_fifo_` (`kFifoDepth = 8`). On `txdata` write:
  - If `csmode == AUTO`, asserts CS (`true`), calls `slave_->TransferByte(byte)` (or `0xFF` if no slave / wrong `csid`), and deasserts CS (`false`).
  - If `csmode == HOLD`, assumes CS already asserted on transition to `HOLD` (and deasserts when leaving `HOLD` or switching `csid`), transfers byte directly.
  - If `csmode == OFF`, transfers with CS inactive (returns `0xFF`).
  - If `fmt.dir == 0` (RX enabled) and `rx_fifo_.size() < kFifoDepth`, pushes the returned RX byte.
- Interrupt update: `txwm = (0 < txmark)` (TX FIFO drains synchronously, so TX count is always 0 -> `txwm = (txmark > 0)`), `rxwm = (rx_fifo_.size() > rxmark)`; asserts PLIC IRQ iff `(ip & ie) != 0`.

#### `SdSpiCard` (`src/devices/sd_spi_card.{hpp,cpp}`)
- Attached to `QSPI2` CS0 (`mmc-spi-slot` in DTB). When `--drive` is omitted, no slave is attached (QSPI2 reads `0xFF` -> Linux `mmc_spi` probes cleanly as empty slot with no card).
- Backed by a raw host file (`::open` / `::pread` / `::pwrite` / `::fsync`, read-write) with capacity rounded down to 512-byte sectors.
- Supports SD v2.0 SPI protocol required by Linux `mmc_spi` + `of_mmc_spi` + `mmc_block`:
  - **Addressing & CSD:** Uses SDHC (`CCS=1`, block-addressed, CSD v2.0 `C_SIZE = (bytes / 512 KiB) - 1`) whenever `size >= 512 KiB && (size % 512 KiB == 0)` (covers 8 MiB `disk.ext4`, 256 MiB `rootfs.ext4`, etc.), and SDSC (`CCS=0`, byte-addressed, CSD v1.0) for non-aligned smaller test images.
  - **Command set:** `CMD0` (GO_IDLE_STATE), `CMD6` (SWITCH_FUNC 64-byte response), `CMD8` (SEND_IF_COND `0x000001AA`), `CMD9` (SEND_CSD 16B + CRC16), `CMD10` (SEND_CID 16B + CRC16), `CMD12` (STOP_TRANSMISSION), `CMD13` (SEND_STATUS R2), `CMD16` (SET_BLOCKLEN), `CMD17` (READ_SINGLE_BLOCK), `CMD18` (READ_MULTIPLE_BLOCK streaming until `CMD12`), `CMD24` (WRITE_BLOCK with `0xFE` token + `0x05` data-response), `CMD25` (WRITE_MULTIPLE_BLOCK with `0xFC` block tokens + `0xFD` stop token), `CMD55` (APP_CMD), `CMD58` (READ_OCR), `CMD59` (CRC_ON_OFF), `ACMD41` (SD_SEND_OP_COND), `ACMD51` (SEND_SCR 8B + CRC16).
  - Computes real **CRC-16-CCITT** on all data blocks sent to the host (`mmc_spi` verifies CRC16 by default!).
  - Flushes on `Reset()` and destructor (`::fsync`).

#### `SpiNorFlash` (`src/devices/spi_nor_flash.{hpp,cpp}`)
- Attached to `QSPI0` CS0 (`jedec,spi-nor` in DTB).
- Models **IS25WP256** (32 MiB, JEDEC ID `0x9D 0x70 0x19`, 256-byte page program, 4 KiB / 64 KiB sector erase, 3-byte & 4-byte addressing modes).
- **Sparse page storage:** `std::unordered_map<uint32_t, std::array<uint8_t, 4096>>` initialized implicitly to `0xFF` (erased NOR state), consuming **0 bytes** of host memory unless written!
- Supports `RDID (0x9F)`, `RDSR (0x05)`, `WRSR (0x01)`, `WREN (0x06)`, `WRDI (0x04)`, `READ (0x03)`, `FAST_READ (0x0B)`, `4READ (0x13)`, `4FAST_READ (0x0C)`, `PP (0x02)` (AND-masks bits per real NOR semantics), `4PP (0x12)`, `SE_4K (0x20)`, `4SE_4K (0x21)`, `SE_64K (0xD8)`, `4SE_64K (0xDC)`, `BE (0xC7 / 0x60)`, `EN4B (0xB7)`, `EX4B (0xE9)`, `RDCR (0x15)`, and returns `0xFF` for `RDSFDP (0x5A)` so Linux `spi-nor` falls back cleanly to its built-in `is25wp256` geometry table.

---

### 5.3 SiFive PWM0 & PWM1 (`src/devices/sifive_pwm.{hpp,cpp}`)

- Two 4 KiB instances: `PWM0` (`0x1002_0000`, PLIC IRQs `42..45`) and `PWM1` (`0x1002_1000`, PLIC IRQs `46..49`), matching FU540 Manual §18, QEMU `hw/timer/sifive_pwm.c`, and Linux `drivers/pwm/pwm-sifive.c`.
- Registers:
  - `0x00` `pwmcfg` (`pwmscale[3:0]`, `pwmsticky[8]`, `pwmzerocmp[9]`, `pwmdeglitch[10]`, `pwmenalways[12]`, `pwmenoneshot[13]`, `pwmcmp0..3center[19:16]`, `pwmcmp0..3gang[27:24]`, `pwmcmp0..3ip[31:28]`).
  - `0x08` `pwmcount` (31-bit counter), `0x10` `pwms` (16-bit scaled counter `(pwmcount >> pwmscale) & 0xFFFF`).
  - `0x20..0x2C` `pwmcmp0..pwmcmp3` (16-bit comparator thresholds).
- **Counter progression (builder call — purely lazy MMIO evaluation):** `SifivePwm` is a self-contained Layer 2 `Device` with zero `IoEventLoop` coupling. On MMIO `Read`/`Write` (not `Peek`), it advances `pwmcount` lazily from host `std::chrono::steady_clock` at nominal `tlclk` tick rate whenever `pwmenalways` or `pwmenoneshot` is set, wraps on `pwmzerocmp` (`pwms >= pwmcmp0`), and updates `pwmcmp0..3ip` + PLIC IRQ lines `irq_base + 0..3` (respecting `pwmsticky` clear semantics on `pwmcfg` writes). This completely satisfies Linux `pwm-sifive.ko` (`/sys/class/pwm/pwmchip0..1`) and register/IRQ unit tests with zero idle wakeups.

---

### 5.4 SiFive PDMA (`src/devices/sifive_pdma.{hpp,cpp}`)

- 1 MiB aperture (`0x0300_0000..0x0310_0000`, 4 channels at `ch * 0x1000`, PLIC IRQs `23..30`: channel `c` has `done_irq = 23 + 2*c`, `err_irq = 24 + 2*c`), matching FU540 Manual §12 & QEMU `hw/dma/sifive_pdma.c`.
- Per-channel registers (32-bit and 64-bit accesses supported):
  - `0x00` `CONTROL`: `CLAIM` (bit 0), `RUN` (bit 1), `DONE_IE` (bit 14), `ERR_IE` (bit 15), `DONE` (bit 30), `ERR` (bit 31).
  - `0x04` `NEXT_CONFIG`: `REPEAT` (bit 2), `ORDER` (bit 3), `WSIZE` (27:24), `RSIZE` (31:28).
  - `0x08` `NEXT_BYTES` (64-bit), `0x10` `NEXT_DEST` (64-bit), `0x18` `NEXT_SRC` (64-bit).
  - `0x104` `EXEC_CONFIG`, `0x108` `EXEC_BYTES`, `0x110` `EXEC_DEST`, `0x118` `EXEC_SRC` (RO snapshots).
- On writing `CONTROL` with `RUN=1` (when `CLAIM=1`):
  - Snapshots `NEXT_*` into `EXEC_*` (capped by a safety limit of `64 MiB` per transfer to prevent DoS), executes chunked memory-to-memory copy (`8`/`4`/`2`/`1` bytes via `bus_.ReadPhys`/`bus_.WritePhys`), notifies `on_dma_code_page_write_` for touched DRAM pages, clears `RUN`, sets `DONE=1` (or `ERR=1` on bus read/write fault), zeroes `EXEC_BYTES` on success (or reloads if `REPEAT` is not set), and updates PLIC `done_irq`/`err_irq` according to `DONE_IE`/`ERR_IE`.

---

### 5.5 L2 LIM SRAM (`src/devices/sifive_lim_sram.{hpp,cpp}`)

- Mapped at `0x0800_0000` (`kL2LimSize = 0x001E'0000`, 1.875 MiB, matching FU540 Manual §10 & QEMU `sifive_u`).
- Lazy-allocated `std::vector<uint8_t>` allocated on first non-zero write (reads before first write return `0` without allocating 1.875 MiB). Supports 1/2/4/8-byte little-endian accesses and releases/zeroes on `Reset()`.

---

### 5.6 DTB, Board, CLI, and Script Integration

1. **`BuildSifiveUFdt` (`src/loader/sifive_u_fdt.cpp`):**
   - Add `/aliases/ethernet0 = "/soc/ethernet@10090000"`.
   - Emit `ethernet@10090000` (`compatible = "sifive,fu540-c000-gem"`, `reg = <0x10090000 0x2000 0x100a0000 0x1000>`, `reg-names = "control"`, `phy-mode = "gmii"`, `phy-handle`, `interrupts = <53>`, `clocks = <&prci 2>, <&prci 2>`, `clock-names = "pclk", "hclk"`, `local-mac-address = [52 54 00 12 34 56]`, child `ethernet-phy@0`).
   - Emit `spi@10040000` (`compatible = "sifive,spi0"`, IRQ `51`, `clocks = <&prci 3>`) with child `flash@0` (`compatible = "jedec,spi-nor"`, `spi-max-frequency = <50000000>`, `m25p,fast-read`).
   - Emit `spi@10050000` (`compatible = "sifive,spi0"`, IRQ `6`, `clocks = <&prci 3>`) with child `mmc@0` (`compatible = "mmc-spi-slot"`, `spi-max-frequency = <20000000>`, `voltage-ranges = <3300 3300>`, `disable-wp`).
   - Emit `pwm@10020000` (IRQs `42..45`) and `pwm@10021000` (IRQs `46..49`) with `compatible = "sifive,pwm0"` and `#pwm-cells = <3>` (per upstream Linux `Documentation/devicetree/bindings/pwm/pwm-sifive.yaml`).
   - Emit `dma@3000000` (`compatible = "sifive,fu540-c000-pdma"`, `reg = <0x3000000 0x100000>`, `interrupts = <23 24 25 26 27 28 29 30>`, `#dma-cells = <1>`).
2. **`ValidateBoardConfig` (`src/machine/board_factory.cpp`):**
   - Allow `--drive` (`cfg.boot.disk_path`) and `--net user` / `--hostfwd` on `BoardKind::SIFIVE_U`.
   - Keep rejecting VirtIO-only flags (`--aia`, `--vnc`, `--share`, `--audio`, `--console virtio`, `--virtio-transport`).
3. **`SifiveUBoard` (`src/machine/sifive_u_board.{hpp,cpp}`):**
   - Owns `SifiveLimSram`, `SifivePdma`, `SifivePwm` (`pwm0_`, `pwm1_`), `SifiveQspi` (`qspi0_`, `qspi2_`), `SpiNorFlash`, optional `SdSpiCard` (created when `!cfg.disk_path.empty()`), `CadenceGem`, and `SifiveGemGxl`.
   - Overrides `BindHostBackends(UserNetBackend* user_net, VncServer*)` to bind `user_net->SetRxCallback([gem = &gem_](auto frame) { gem->ReceiveFrame(frame); })`.
   - Registers all MMIO apertures in `SifiveUBoard::Create()`.
4. **Scripts (`scripts/linux_tools/fetch.py` & `scripts/linux_tools/run.py`):**
   - `SIFIVE_KERNEL_MODULES = ("ext4", "crc32c", "af_packet", "sifive", "gpio_sifive", "macb", "spi_sifive", "spi_nor", "mmc_spi", "of_mmc_spi", "mmc_block", "pwm_sifive")` -> auto-loaded on `sifive_u` via `modalias`/`modprobe` (`spi_nor` pulls `mtd` transitively via `resolve_kernel_modules`).
   - Also bundle Alpine `e2fsprogs`/`musl` into `initramfs-sifive.cpio.gz` (already cached in `tmp/linux/apks/`, adds ~1.3 MiB) so `mke2fs`/`e2fsck` work on `/dev/mmcblk0` inside `sifive_u` just like on `virt`.
   - In `scripts/linux_tools/run.py`: unlock `--net` (enabled by default unless `--no-net`) and `--disk` (`disk.ext4` unless `--no-disk`) on `--machine sifive_u`!

---

## 6. Verification Plan

1. **C++ Unit Tests (`tests/devices/sifive_u_peripherals_test.cpp` + `tests/machine/` + `tests/loader/`):**
   - `CadenceGem` + `SifiveGemGxl`: MDIO PHY register reads/writes (PHY 0 vs missing PHY 1..31), 32-bit & 64-bit TX scatter-gather + `TX_USED`/`TX_WRAP`/`TXCOMP` IRQ, RX `RXOFFS`/`FCS_REMOVE`/CRC-32/MAC filtering/BNA exhaustion/IRQ, `Reset()` safety.
   - `SifiveQspi` + `SdSpiCard`: `CMD0`/`CMD8`/`ACMD41`/`CMD58`/`CMD9`/`CMD10`/`CMD17`/`CMD18`/`CMD12`/`CMD24`/`CMD25` with real CRC-16 validation and file-backed sector persistence across `Reset()`.
   - `SifiveQspi` + `SpiNorFlash`: JEDEC `RDID` (`9D 70 19`), `WREN`, `PP` (NOR AND-masking), `READ`/`FAST_READ`, 4-byte addressing, `SE_4K`/`SE_64K`/`BE` erase, sparse memory invariants.
   - `SifivePwm`: register read/write, `pwmscale`/`pwmzerocmp`/`pwmsticky`, comparator IRQ assertion/clearing.
   - `SifivePdma`: 4-channel copy (1/2/4/8-byte transfers), `DONE`/`ERR` IRQs, `on_dma_code_page_write` callback invocation, invalid-address fault handling.
   - `SifiveLimSram`: lazy allocation, 1/2/4/8-byte read/write, `Reset()`.
   - `BuildSifiveUFdt` & `ValidateBoardConfig`: DTB contains all new nodes/properties/IRQs; `--drive`/`--net`/`--hostfwd` accepted on `sifive_u` while VirtIO flags stay rejected.
2. **Sanitizers & Static Checks:**
   - Release CTest (100% pass), ASan/UBSan (`asan-ubsan`), TSan (`tsan`, 20× stress), `check_include_dag.py --verbose` (0 violations), `clang-format --dry-run --Werror`, script unit tests.
3. **End-to-End Linux 6.12 System Test (`tests/system/test_linux_boot.py`):**
   - Expand `sifive_u` system test (or add dedicated `test_linux_sifive_u_net_sd_pwm_and_warm_reboot`) booting `--machine sifive_u --smp 3 --net user --hostfwd ... --drive <disk_copy.ext4>`:
     - Verify `eth0` (`macb` / `10090000.ethernet`) DHCP lease (`10.0.2.15`), outbound HTTP `wget` to host server, and inbound `--hostfwd` TCP forwarding.
     - Verify `/dev/mmcblk0` (`spi-sifive` + `mmc_spi` + `mmc_block`), mount `ext4`, read `seed.txt`, write a persistent file, warm reboot (`reboot -f`), and verify file persists on `/dev/mmcblk0` + `eth0` re-acquires DHCP after reboot.
     - Verify `/sys/class/pwm/pwmchip0` and `/sys/class/pwm/pwmchip1` (`pwm-sifive`) probe cleanly and accept `export` / `period` / `duty_cycle` / `enable`.
     - Verify `/proc/mtd` (`spi-nor` over `QSPI0`) probes the 32 MiB `is25wp256` JEDEC SPI NOR Flash cleanly.
     - Verify clean `poweroff -f` (`exit 0`, zero kernel panics/oops).
