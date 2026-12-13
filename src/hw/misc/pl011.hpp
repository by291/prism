#pragma once

// =============================================================================
// hw/misc/pl011.hpp — ARM PrimeCell PL011 UART (`arm,pl011`, `ttyAMA0`)
// =============================================================================
//
// Models the QEMU `virt` ARM64 PL011 UART mapped at `0x0900'0000` (4 KiB,
// GICv3 SPI 1 -> INTID 33), compatible with upstream Linux's `amba-pl011.c`
// and `earlycon=pl011,0x09000000`:
//   - Bounded 256-byte RX FIFO with `RXIM`/`RTIM` level interrupts and
//     side-effect-free `Peek()`.
//   - Immediate synchronous TX output invoked strictly OUTSIDE `mu_` with
//     `TXIM`/`TXIC` interrupt semantics matching Linux's `pl011_start_tx`.
//   - PrimeCell Peripheral (`PID0..3 = 0x11, 0x10, 0x14, 0x00`) and Cell
//     (`CID0..3 = 0x0D, 0xF0, 0x05, 0xB1`) identification registers.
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

class Pl011 final : public Device, public ConsoleDevice {
 public:
  static constexpr uint64_t kDefaultBase = 0x0900'0000ULL;
  static constexpr uint64_t kSize = 0x1000ULL;
  static constexpr uint32_t kDefaultIrq = 33U;  // SPI 1 -> GIC INTID 33
  static constexpr size_t kFifoCapacity = 256U;

  // PL011 register offsets.
  static constexpr uint64_t kRegDr = 0x000ULL;
  static constexpr uint64_t kRegRsrEcr = 0x004ULL;
  static constexpr uint64_t kRegFr = 0x018ULL;
  static constexpr uint64_t kRegIlpr = 0x020ULL;
  static constexpr uint64_t kRegIbrd = 0x024ULL;
  static constexpr uint64_t kRegFbrd = 0x028ULL;
  static constexpr uint64_t kRegLcrH = 0x02CULL;
  static constexpr uint64_t kRegCr = 0x030ULL;
  static constexpr uint64_t kRegIfls = 0x034ULL;
  static constexpr uint64_t kRegImsc = 0x038ULL;
  static constexpr uint64_t kRegRis = 0x03CULL;
  static constexpr uint64_t kRegMis = 0x040ULL;
  static constexpr uint64_t kRegIcr = 0x044ULL;
  static constexpr uint64_t kRegDmacr = 0x048ULL;

  // `UARTFR` flag bits.
  static constexpr uint32_t kFrRxfe = 1U << 4;
  static constexpr uint32_t kFrTxff = 1U << 5;
  static constexpr uint32_t kFrRxff = 1U << 6;
  static constexpr uint32_t kFrTxfe = 1U << 7;

  // Interrupt bits (`IMSC` / `RIS` / `MIS` / `ICR`).
  static constexpr uint32_t kIntRx = 1U << 4;
  static constexpr uint32_t kIntTx = 1U << 5;
  static constexpr uint32_t kIntRt = 1U << 6;

  Pl011(PlatformIrqController& irq_ctrl, uint32_t irq = kDefaultIrq,
        std::function<void(uint8_t)> tx_cb = {});
  ~Pl011() override = default;

  Pl011(const Pl011&) = delete;
  Pl011& operator=(const Pl011&) = delete;

  // `ConsoleDevice` overrides.
  void SetTxCallback(std::function<void(uint8_t)> cb) override;
  void PushRxByte(uint8_t byte) override;

  // `Device` overrides.
  uint64_t Read(uint64_t offset, uint8_t size) override;
  uint64_t Peek(uint64_t offset, uint8_t size) override;
  void Write(uint64_t offset, uint8_t size, uint64_t value) override;
  void Reset() override;

 private:
  uint32_t RawIrqStatusLocked() const noexcept;
  void UpdateIrqLocked();

  PlatformIrqController& irq_ctrl_;
  uint32_t irq_;

  mutable std::mutex mu_;
  std::function<void(uint8_t)> tx_cb_;
  std::deque<uint8_t> rx_fifo_;

  uint32_t ilpr_ = 0U;
  uint32_t ibrd_ = 0U;
  uint32_t fbrd_ = 0U;
  uint32_t lcr_h_ = 0U;
  uint32_t cr_ = 0x0300U;  // TXE | RXE enabled on reset
  uint32_t ifls_ = 0x12U;  // 1/2 FIFO trigger level
  uint32_t imsc_ = 0U;
  uint32_t dmacr_ = 0U;
  bool tx_ris_ = true;  // TX FIFO starts empty (TX ready)
};

}  // namespace prism
