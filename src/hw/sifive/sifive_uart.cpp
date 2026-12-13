// =============================================================================
// hw/sifive/sifive_uart.cpp — SiFive Freedom U540 UART Implementation
// =============================================================================

#include "hw/sifive/sifive_uart.hpp"

#include <cstdint>
#include <utility>

#include "core/types.hpp"

namespace prism {
namespace {

constexpr uint32_t kTxCtrlMask = 0x0007'0003U;  // TXCNT[18:16] | NSTOP[1] | TXEN[0]
constexpr uint32_t kRxCtrlMask = 0x0007'0001U;  // RXCNT[18:16] | RXEN[0]
constexpr uint32_t kIeMask = SifiveUart::kIrqTxWm | SifiveUart::kIrqRxWm;
constexpr uint32_t kDivMask = 0x0000'FFFFU;

}  // namespace

SifiveUart::SifiveUart(PlatformIrqController& irq_ctrl, uint32_t irq)
    : irq_ctrl_(irq_ctrl), irq_(irq) {}

void SifiveUart::SetTxCallback(std::function<void(uint8_t)> cb) {
  std::lock_guard<std::mutex> lock(mu_);
  tx_callback_ = std::move(cb);
}

void SifiveUart::PushRxByte(uint8_t byte) {
  std::lock_guard<std::mutex> lock(mu_);

  if (rx_fifo_.size() < kMaxRxFifoBytes) {
    rx_fifo_.push_back(byte);
  }
  UpdateIrqLocked();
}

uint32_t SifiveUart::ComputeIpLocked() const noexcept {
  uint32_t ip = 0U;

  // TX FIFO drains synchronously on every write, so `tx_fifo_len == 0` at all
  // times; therefore `tx_fifo_len < TXCNT` holds iff `TXCNT > 0`.
  const uint32_t txcnt = (txctrl_ >> 16U) & 0x7U;
  if (txcnt > 0U) {
    ip |= kIrqTxWm;
  }

  // `RXWM` asserts whenever buffered RX bytes strictly exceed `RXCNT`.
  const uint32_t rxcnt = (rxctrl_ >> 16U) & 0x7U;
  if (rx_fifo_.size() > rxcnt) {
    ip |= kIrqRxWm;
  }

  return ip;
}

void SifiveUart::UpdateIrqLocked() {
  // Strict lock hierarchy: `SifiveUart::mu_` -> IRQ controller lock.
  irq_ctrl_.SetIrq(irq_, (ie_ & ComputeIpLocked()) != 0U);
}

uint64_t SifiveUart::Read(uint64_t offset, uint8_t size) {
  return ReadImpl(offset, size, /*side_effects=*/true);
}

uint64_t SifiveUart::Peek(uint64_t offset, uint8_t size) {
  return ReadImpl(offset, size, /*side_effects=*/false);
}

uint64_t SifiveUart::ReadImpl(uint64_t offset, uint8_t size, bool side_effects) {
  if (!IsValidAccessSize(size) || offset >= kSize || (offset & 3ULL) != 0ULL) {
    return 0ULL;
  }

  std::lock_guard<std::mutex> lock(mu_);

  switch (offset) {
    case kRegTxData:
      // Bit 31 (`FULL`) is always 0 because TX bytes emit synchronously.
      return 0ULL;

    case kRegRxData: {
      if (rx_fifo_.empty()) {
        return static_cast<uint64_t>(kRxDataEmpty);
      }
      const uint8_t byte = rx_fifo_.front();
      if (side_effects) {
        rx_fifo_.pop_front();
        UpdateIrqLocked();
      }
      return static_cast<uint64_t>(byte);
    }

    case kRegTxCtrl:
      return static_cast<uint64_t>(txctrl_);

    case kRegRxCtrl:
      return static_cast<uint64_t>(rxctrl_);

    case kRegIe:
      return static_cast<uint64_t>(ie_);

    case kRegIp:
      return static_cast<uint64_t>(ComputeIpLocked());

    case kRegDiv:
      return static_cast<uint64_t>(div_);

    default:
      return 0ULL;
  }
}

void SifiveUart::Write(uint64_t offset, uint8_t size, uint64_t value) {
  if (!IsValidAccessSize(size) || offset >= kSize || (offset & 3ULL) != 0ULL) {
    return;
  }

  const uint32_t val32 = static_cast<uint32_t>(value);
  std::function<void(uint8_t)> tx_cb;
  uint8_t tx_byte = 0U;
  bool emit_tx = false;

  {
    std::lock_guard<std::mutex> lock(mu_);

    switch (offset) {
      case kRegTxData:
        // Matching QEMU `hw/char/sifive_uart.c`, always deliver the written
        // byte so OpenSBI early console prints work even before `txctrl` setup.
        tx_byte = static_cast<uint8_t>(val32 & 0xFFU);
        tx_cb = tx_callback_;
        emit_tx = static_cast<bool>(tx_cb);
        UpdateIrqLocked();
        break;

      case kRegTxCtrl:
        txctrl_ = val32 & kTxCtrlMask;
        UpdateIrqLocked();
        break;

      case kRegRxCtrl:
        rxctrl_ = val32 & kRxCtrlMask;
        UpdateIrqLocked();
        break;

      case kRegIe:
        ie_ = val32 & kIeMask;
        UpdateIrqLocked();
        break;

      case kRegDiv:
        div_ = val32 & kDivMask;
        break;

      default:
        break;
    }
  }

  // Invoke host TX sink strictly outside `mu_`.
  if (emit_tx) {
    tx_cb(tx_byte);
  }
}

void SifiveUart::Reset() {
  std::lock_guard<std::mutex> lock(mu_);
  rx_fifo_.clear();
  txctrl_ = 0U;
  rxctrl_ = 0U;
  ie_ = 0U;
  div_ = 0U;
  UpdateIrqLocked();
}

}  // namespace prism
