#pragma once

// =============================================================================
// hw/sifive/sifive_uart.hpp — SiFive Freedom U540 UART (`sifive,uart0`)
// =============================================================================
//
// Models the SiFive FU540-C000 UART IP block (4 KiB MMIO aperture, 32-bit
// registers; compatible with OpenSBI `fdt_serial_sifive.c` and upstream Linux
// `drivers/tty/serial/sifive.c`, `/dev/ttySIF0`):
//   - `0x00` `txdata`: Read returns `0` (TX FIFO never full because transmitted
//     bytes deliver synchronously to `tx_callback_`); Write emits `val & 0xFF`.
//   - `0x04` `rxdata`: Read pops front of bounded `rx_fifo_` or returns bit 31
//     (`EMPTY = 0x8000_0000`) when empty; `Peek()` inspects without popping.
//   - `0x08` `txctrl`: `bit 0 = TXEN`, `bit 1 = NSTOP`, `bits [18:16] = TXCNT`.
//   - `0x0C` `rxctrl`: `bit 0 = RXEN`, `bits [18:16] = RXCNT`.
//   - `0x10` `ie`:     `bit 0 = TXWM`, `bit 1 = RXWM`.
//   - `0x14` `ip`:     Read-only live watermark status:
//                      `TXWM = (0 < txcnt)`, `RXWM = (rx_fifo_.size() > rxcnt)`.
//   - `0x18` `div`:    16-bit baud divisor (`bits [15:0]`).
//
// CONCURRENCY & LOCK HIERARCHY:
// 1. `SifiveUart::mu_` -> leaf `PlatformIrqController` lock (never reversed).
// 2. `tx_callback_` is always copied under `mu_` and invoked strictly OUTSIDE
//    `mu_` so host stdout/callback hooks never deadlock against `PushRxByte()`.
// =============================================================================

#include <cstddef>
#include <cstdint>
#include <deque>
#include <functional>
#include <mutex>

#include "core/mmio_device.hpp"
#include "hw/intc/irq_controller.hpp"
#include "hw/misc/console_device.hpp"

namespace prism {

// SiFive FU540 UART peripheral implementing `Device` and `ConsoleDevice`.
class SifiveUart final : public Device, public ConsoleDevice {
 public:
  static constexpr uint64_t kSize = 0x1000ULL;

  // Bounded RX FIFO capacity preventing host input from growing unboundedly.
  static constexpr size_t kMaxRxFifoBytes = 4096U;

  // SiFive UART 32-bit register offsets (FU540-C000 Manual §18).
  static constexpr uint64_t kRegTxData = 0x00ULL;
  static constexpr uint64_t kRegRxData = 0x04ULL;
  static constexpr uint64_t kRegTxCtrl = 0x08ULL;
  static constexpr uint64_t kRegRxCtrl = 0x0CULL;
  static constexpr uint64_t kRegIe = 0x10ULL;
  static constexpr uint64_t kRegIp = 0x14ULL;
  static constexpr uint64_t kRegDiv = 0x18ULL;

  // Register bitmasks.
  static constexpr uint32_t kRxDataEmpty = 1U << 31;
  static constexpr uint32_t kIrqTxWm = 1U << 0;
  static constexpr uint32_t kIrqRxWm = 1U << 1;

  SifiveUart(PlatformIrqController& irq_ctrl, uint32_t irq);

  void SetTxCallback(std::function<void(uint8_t)> cb) override;
  void PushRxByte(uint8_t byte) override;

  uint64_t Read(uint64_t offset, uint8_t size) override;
  uint64_t Peek(uint64_t offset, uint8_t size) override;
  void Write(uint64_t offset, uint8_t size, uint64_t value) override;
  void Reset() override;

 private:
  uint64_t ReadImpl(uint64_t offset, uint8_t size, bool side_effects);
  uint32_t ComputeIpLocked() const noexcept;
  void UpdateIrqLocked();

  PlatformIrqController& irq_ctrl_;
  uint32_t irq_ = 0U;

  mutable std::mutex mu_;
  std::function<void(uint8_t)> tx_callback_;
  std::deque<uint8_t> rx_fifo_;

  uint32_t txctrl_ = 0U;
  uint32_t rxctrl_ = 0U;
  uint32_t ie_ = 0U;
  uint32_t div_ = 0U;
};

}  // namespace prism
