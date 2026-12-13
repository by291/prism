// =============================================================================
// hw/misc/pl011.cpp — ARM PrimeCell PL011 UART Implementation
// =============================================================================

#include "hw/misc/pl011.hpp"

#include <array>
#include <utility>

namespace prism {

namespace {

// PrimeCell Peripheral ID (`0xFE0..0xFEC`, r1p4) and Cell ID (`0xFF0..0xFFC`).
constexpr std::array<uint32_t, 8> kPl011Ids = {
    0x11U, 0x10U, 0x14U, 0x00U,  // PID0..PID3
    0x0DU, 0xF0U, 0x05U, 0xB1U,  // CID0..CID3
};

}  // namespace

Pl011::Pl011(PlatformIrqController& irq_ctrl, uint32_t irq, std::function<void(uint8_t)> tx_cb)
    : irq_ctrl_(irq_ctrl), irq_(irq), tx_cb_(std::move(tx_cb)) {}

void Pl011::SetTxCallback(std::function<void(uint8_t)> cb) {
  std::lock_guard<std::mutex> lock(mu_);
  tx_cb_ = std::move(cb);
}

void Pl011::PushRxByte(uint8_t byte) {
  std::lock_guard<std::mutex> lock(mu_);
  if (rx_fifo_.size() < kFifoCapacity) {
    rx_fifo_.push_back(byte);
  }
  UpdateIrqLocked();
}

uint32_t Pl011::RawIrqStatusLocked() const noexcept {
  uint32_t ris = 0U;
  if (!rx_fifo_.empty()) {
    ris |= kIntRx | kIntRt;
  }
  if (tx_ris_) {
    ris |= kIntTx;
  }
  return ris;
}

void Pl011::UpdateIrqLocked() {
  const bool asserted = (RawIrqStatusLocked() & imsc_) != 0U;
  irq_ctrl_.SetIrq(irq_, asserted);
}

uint64_t Pl011::Read(uint64_t offset, uint8_t /*size*/) {
  std::lock_guard<std::mutex> lock(mu_);

  if (offset >= 0xFE0ULL && offset <= 0xFFCULL && ((offset & 3ULL) == 0ULL)) {
    return kPl011Ids[(offset - 0xFE0ULL) >> 2];
  }

  switch (offset) {
    case kRegDr: {
      uint8_t ch = 0U;
      if (!rx_fifo_.empty()) {
        ch = rx_fifo_.front();
        rx_fifo_.pop_front();
        UpdateIrqLocked();
      }
      return ch;
    }
    case kRegRsrEcr:
      return 0ULL;
    case kRegFr: {
      uint32_t fr = kFrTxfe;
      if (rx_fifo_.empty()) {
        fr |= kFrRxfe;
      } else if (rx_fifo_.size() >= 16U) {
        fr |= kFrRxff;
      }
      return fr;
    }
    case kRegIlpr:
      return ilpr_;
    case kRegIbrd:
      return ibrd_;
    case kRegFbrd:
      return fbrd_;
    case kRegLcrH:
      return lcr_h_;
    case kRegCr:
      return cr_;
    case kRegIfls:
      return ifls_;
    case kRegImsc:
      return imsc_;
    case kRegRis:
      return RawIrqStatusLocked();
    case kRegMis:
      return RawIrqStatusLocked() & imsc_;
    case kRegDmacr:
      return dmacr_;
    default:
      return 0ULL;
  }
}

uint64_t Pl011::Peek(uint64_t offset, uint8_t size) {
  if (offset == kRegDr) {
    std::lock_guard<std::mutex> lock(mu_);
    return rx_fifo_.empty() ? 0ULL : static_cast<uint64_t>(rx_fifo_.front());
  }
  return Read(offset, size);
}

void Pl011::Write(uint64_t offset, uint8_t /*size*/, uint64_t value) {
  std::function<void(uint8_t)> tx_cb;
  uint8_t tx_byte = 0U;
  bool emit_tx = false;

  {
    std::lock_guard<std::mutex> lock(mu_);
    const uint32_t v = static_cast<uint32_t>(value);

    switch (offset) {
      case kRegDr:
        tx_byte = static_cast<uint8_t>(v & 0xFFU);
        tx_cb = tx_cb_;
        emit_tx = true;
        // Completing a TX byte leaves the FIFO empty, raising `TXRIS`.
        tx_ris_ = true;
        UpdateIrqLocked();
        break;
      case kRegRsrEcr:
        break;
      case kRegIlpr:
        ilpr_ = v & 0xFFU;
        break;
      case kRegIbrd:
        ibrd_ = v & 0xFFFFU;
        break;
      case kRegFbrd:
        fbrd_ = v & 0x3FU;
        break;
      case kRegLcrH:
        lcr_h_ = v & 0xFFU;
        break;
      case kRegCr:
        cr_ = v & 0xFFFFU;
        break;
      case kRegIfls:
        ifls_ = v & 0x3FU;
        break;
      case kRegImsc:
        // Unmasking `TXIM` while TX FIFO is empty immediately surfaces `TXRIS`
        // so Linux's `pl011_start_tx` receives its TX-empty kick cleanly.
        if ((v & kIntTx) != 0U && (imsc_ & kIntTx) == 0U) {
          tx_ris_ = true;
        }
        imsc_ = v & 0x7FFU;
        UpdateIrqLocked();
        break;
      case kRegIcr:
        if ((v & kIntTx) != 0U) {
          tx_ris_ = false;
        }
        UpdateIrqLocked();
        break;
      case kRegDmacr:
        dmacr_ = v & 0x7U;
        break;
      default:
        break;
    }
  }

  // Always invoke host TX callback strictly outside `mu_`.
  if (emit_tx && tx_cb) {
    tx_cb(tx_byte);
  }
}

void Pl011::Reset() {
  std::lock_guard<std::mutex> lock(mu_);
  rx_fifo_.clear();
  ilpr_ = 0U;
  ibrd_ = 0U;
  fbrd_ = 0U;
  lcr_h_ = 0U;
  cr_ = 0x0300U;
  ifls_ = 0x12U;
  imsc_ = 0U;
  dmacr_ = 0U;
  tx_ris_ = true;
  UpdateIrqLocked();
}

}  // namespace prism
