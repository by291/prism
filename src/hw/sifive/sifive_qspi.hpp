#pragma once

// =============================================================================
// hw/sifive/sifive_qspi.hpp — SiFive FU540-C000 QSPI Master Controller
// =============================================================================
//
// Models a SiFive Freedom U540 QSPI master controller (`QSPI0` at `0x1004_0000`,
// PLIC IRQ 51; `QSPI2` at `0x1005_0000`, PLIC IRQ 6), matching FU540-C000
// Manual §19, QEMU `hw/ssi/sifive_spi.c`, and upstream Linux
// `drivers/spi/spi-sifive.c`:
//   - `0x00` `sckdiv`  (serial clock divisor, reset `0x03`)
//   - `0x04` `sckmode` (CPOL / CPHA)
//   - `0x10` `csid`    (active chip select index)
//   - `0x14` `csdef`   (chip select inactive polarity, reset `0x01` active-low)
//   - `0x18` `csmode`  (`0` = AUTO, `2` = HOLD, `3` = OFF)
//   - `0x28` `delay0`  / `0x2C` `delay1`
//   - `0x40` `fmt`     (protocol, endianness, `dir` bit 3: 0=RX / 1=TX-only, len)
//   - `0x48` `txdata`  (TX FIFO push; bit 31 = FULL)
//   - `0x4C` `rxdata`  (RX FIFO pop;  bit 31 = EMPTY)
//   - `0x50` `txmark`  / `0x54` `rxmark` (FIFO watermark thresholds)
//   - `0x60` `fctrl`   / `0x64` `ffmt`   (flash XIP control/format)
//   - `0x70` `ie`      / `0x74` `ip`     (`TXWM` bit 0, `RXWM` bit 1)
//
// CHIP-SELECT & DIRECTION INVARIANTS:
//   - When `fmt.dir == 1` (TX-only), `txdata` writes shift MOSI bytes without
//     enqueuing MISO bytes into `rx_fifo_`, matching `spi-sifive.c`.
//   - An attached active-low `SpiSlave` on CS0 sees `SetChipSelect(true)` iff
//     `csid == 0`, `(csdef & 1) != 0`, and `csmode == HOLD` (or pulsed per byte
//     in `AUTO` mode). Setting `csdef[0] = 0` (`SPI_CS_HIGH`, used by `mmc_spi`
//     for 74+ power-up clocks) keeps CS inactive so the slave sees idle `0xFF`.
// =============================================================================

#include <cstddef>
#include <cstdint>
#include <deque>
#include <mutex>

#include "core/mmio_device.hpp"
#include "hw/intc/irq_controller.hpp"
#include "hw/sifive/spi_slave.hpp"

namespace prism {

// SiFive FU540 QSPI master controller (`0x1004_0000` / `0x1005_0000`, 4 KiB).
class SifiveQspi final : public Device {
 public:
  static constexpr uint64_t kSize = 0x1000ULL;
  static constexpr size_t kFifoDepth = 8U;

  // FU540 QSPI register offsets (FU540-C000 Manual §19.3).
  static constexpr uint64_t kRegSckDiv = 0x00ULL;
  static constexpr uint64_t kRegSckMode = 0x04ULL;
  static constexpr uint64_t kRegCsId = 0x10ULL;
  static constexpr uint64_t kRegCsDef = 0x14ULL;
  static constexpr uint64_t kRegCsMode = 0x18ULL;
  static constexpr uint64_t kRegDelay0 = 0x28ULL;
  static constexpr uint64_t kRegDelay1 = 0x2CULL;
  static constexpr uint64_t kRegFmt = 0x40ULL;
  static constexpr uint64_t kRegTxData = 0x48ULL;
  static constexpr uint64_t kRegRxData = 0x4CULL;
  static constexpr uint64_t kRegTxMark = 0x50ULL;
  static constexpr uint64_t kRegRxMark = 0x54ULL;
  static constexpr uint64_t kRegFCtrl = 0x60ULL;
  static constexpr uint64_t kRegFFmt = 0x64ULL;
  static constexpr uint64_t kRegIe = 0x70ULL;
  static constexpr uint64_t kRegIp = 0x74ULL;

  // Register bitmasks and mode constants.
  static constexpr uint32_t kCsModeAuto = 0U;
  static constexpr uint32_t kCsModeHold = 2U;
  static constexpr uint32_t kCsModeOff = 3U;

  static constexpr uint32_t kFmtDirTx = 1U << 3U;
  static constexpr uint32_t kTxDataFull = 1U << 31U;
  static constexpr uint32_t kRxDataEmpty = 1U << 31U;
  static constexpr uint32_t kIrqTxWm = 1U << 0U;
  static constexpr uint32_t kIrqRxWm = 1U << 1U;

  SifiveQspi(PlatformIrqController& irq_ctrl, uint32_t irq_id, SpiSlave* slave = nullptr);

  // Replaces the CS0 slave pointer (null detaches the slot, e.g. empty SD card).
  void SetSlave(SpiSlave* slave);

  uint64_t Read(uint64_t offset, uint8_t size) override;
  uint64_t Peek(uint64_t offset, uint8_t size) override;
  void Write(uint64_t offset, uint8_t size, uint64_t value) override;
  void Reset() override;

 private:
  uint32_t ComputeIpLocked() const noexcept;
  void UpdateIrqLocked();
  void SyncChipSelectLocked();

  PlatformIrqController& irq_ctrl_;
  uint32_t irq_id_ = 0U;

  mutable std::mutex mu_;
  SpiSlave* slave_ = nullptr;
  bool cs_asserted_ = false;
  bool irq_asserted_ = false;

  uint32_t sckdiv_ = 0x03U;
  uint32_t sckmode_ = 0U;
  uint32_t csid_ = 0U;
  uint32_t csdef_ = 0x01U;
  uint32_t csmode_ = kCsModeAuto;
  uint32_t delay0_ = 0x0001'0001U;
  uint32_t delay1_ = 0x0000'0001U;
  uint32_t fmt_ = 0x0008'0000U;  // 8-bit frame, single-wire, MSB-first, RX enabled.
  uint32_t txmark_ = 0U;
  uint32_t rxmark_ = 0U;
  uint32_t fctrl_ = 0U;
  uint32_t ffmt_ = 0U;
  uint32_t ie_ = 0U;
  std::deque<uint8_t> rx_fifo_;
};

}  // namespace prism
