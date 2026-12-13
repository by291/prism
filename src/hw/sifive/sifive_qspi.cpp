// =============================================================================
// hw/sifive/sifive_qspi.cpp — SiFive FU540-C000 QSPI Master Implementation
// =============================================================================

#include "hw/sifive/sifive_qspi.hpp"

#include <cstdint>

namespace prism {

SifiveQspi::SifiveQspi(PlatformIrqController& irq_ctrl, uint32_t irq_id, SpiSlave* slave)
    : irq_ctrl_(irq_ctrl), irq_id_(irq_id), slave_(slave) {}

void SifiveQspi::SetSlave(SpiSlave* slave) {
  std::lock_guard<std::mutex> lock(mu_);
  if (slave_ != nullptr && cs_asserted_) {
    slave_->SetChipSelect(false);
  }
  cs_asserted_ = false;
  slave_ = slave;
}

uint32_t SifiveQspi::ComputeIpLocked() const noexcept {
  uint32_t ip = 0U;
  // TX bytes shift synchronously, so TX FIFO occupancy is always 0.
  if (txmark_ > 0U) {
    ip |= kIrqTxWm;
  }
  if (rx_fifo_.size() > rxmark_) {
    ip |= kIrqRxWm;
  }
  return ip;
}

void SifiveQspi::UpdateIrqLocked() {
  const bool pending = (ComputeIpLocked() & ie_) != 0U;
  if (pending != irq_asserted_) {
    irq_asserted_ = pending;
    irq_ctrl_.SetIrq(irq_id_, pending);
  }
}

void SifiveQspi::SyncChipSelectLocked() {
  // Active-low slave on CS0 is selected in HOLD mode iff `csdef[0] == 1`.
  const bool want_active =
      (slave_ != nullptr) && (csid_ == 0U) && (csmode_ == kCsModeHold) && ((csdef_ & 1U) != 0U);
  if (want_active != cs_asserted_) {
    cs_asserted_ = want_active;
    if (slave_ != nullptr) {
      slave_->SetChipSelect(want_active);
    }
  }
}

uint64_t SifiveQspi::Read(uint64_t offset, uint8_t size) {
  if (size != 4U || (offset & 3ULL) != 0ULL || offset >= kSize) {
    return 0ULL;
  }

  std::lock_guard<std::mutex> lock(mu_);

  switch (offset) {
    case kRegSckDiv:
      return static_cast<uint64_t>(sckdiv_);
    case kRegSckMode:
      return static_cast<uint64_t>(sckmode_);
    case kRegCsId:
      return static_cast<uint64_t>(csid_);
    case kRegCsDef:
      return static_cast<uint64_t>(csdef_);
    case kRegCsMode:
      return static_cast<uint64_t>(csmode_);
    case kRegDelay0:
      return static_cast<uint64_t>(delay0_);
    case kRegDelay1:
      return static_cast<uint64_t>(delay1_);
    case kRegFmt:
      return static_cast<uint64_t>(fmt_);
    case kRegTxData:
      return 0ULL;  // TX FIFO drains synchronously -> never full.
    case kRegRxData: {
      if (rx_fifo_.empty()) {
        return static_cast<uint64_t>(kRxDataEmpty);
      }
      const uint8_t byte = rx_fifo_.front();
      rx_fifo_.pop_front();
      UpdateIrqLocked();
      return static_cast<uint64_t>(byte);
    }
    case kRegTxMark:
      return static_cast<uint64_t>(txmark_);
    case kRegRxMark:
      return static_cast<uint64_t>(rxmark_);
    case kRegFCtrl:
      return static_cast<uint64_t>(fctrl_);
    case kRegFFmt:
      return static_cast<uint64_t>(ffmt_);
    case kRegIe:
      return static_cast<uint64_t>(ie_);
    case kRegIp:
      return static_cast<uint64_t>(ComputeIpLocked());
    default:
      return 0ULL;
  }
}

uint64_t SifiveQspi::Peek(uint64_t offset, uint8_t size) {
  if (size != 4U || (offset & 3ULL) != 0ULL || offset >= kSize) {
    return 0ULL;
  }

  std::lock_guard<std::mutex> lock(mu_);

  if (offset == kRegRxData) {
    return rx_fifo_.empty() ? static_cast<uint64_t>(kRxDataEmpty)
                            : static_cast<uint64_t>(rx_fifo_.front());
  }

  switch (offset) {
    case kRegSckDiv:
      return static_cast<uint64_t>(sckdiv_);
    case kRegSckMode:
      return static_cast<uint64_t>(sckmode_);
    case kRegCsId:
      return static_cast<uint64_t>(csid_);
    case kRegCsDef:
      return static_cast<uint64_t>(csdef_);
    case kRegCsMode:
      return static_cast<uint64_t>(csmode_);
    case kRegDelay0:
      return static_cast<uint64_t>(delay0_);
    case kRegDelay1:
      return static_cast<uint64_t>(delay1_);
    case kRegFmt:
      return static_cast<uint64_t>(fmt_);
    case kRegTxData:
      return 0ULL;
    case kRegTxMark:
      return static_cast<uint64_t>(txmark_);
    case kRegRxMark:
      return static_cast<uint64_t>(rxmark_);
    case kRegFCtrl:
      return static_cast<uint64_t>(fctrl_);
    case kRegFFmt:
      return static_cast<uint64_t>(ffmt_);
    case kRegIe:
      return static_cast<uint64_t>(ie_);
    case kRegIp:
      return static_cast<uint64_t>(ComputeIpLocked());
    default:
      return 0ULL;
  }
}

void SifiveQspi::Write(uint64_t offset, uint8_t size, uint64_t value) {
  if (size != 4U || (offset & 3ULL) != 0ULL || offset >= kSize) {
    return;
  }

  const uint32_t val32 = static_cast<uint32_t>(value);
  std::lock_guard<std::mutex> lock(mu_);

  switch (offset) {
    case kRegSckDiv:
      sckdiv_ = val32 & 0x0FFFU;
      break;
    case kRegSckMode:
      sckmode_ = val32 & 0x03U;
      break;
    case kRegCsId:
      csid_ = 0U;  // Single chip-select line (CS0) per FU540 QSPI0/QSPI2.
      SyncChipSelectLocked();
      break;
    case kRegCsDef:
      // Linux `spi-sifive.c` probes `num_cs` by writing `0xFFFF'FFFF` to
      // `csdef` and reading back the implemented chip-select bitmask.
      csdef_ = val32 & 0x01U;
      SyncChipSelectLocked();
      break;
    case kRegCsMode:
      csmode_ = val32 & 0x03U;
      SyncChipSelectLocked();
      break;
    case kRegDelay0:
      delay0_ = val32;
      break;
    case kRegDelay1:
      delay1_ = val32;
      break;
    case kRegFmt:
      fmt_ = val32;
      break;
    case kRegTxData: {
      const uint8_t tx_byte = static_cast<uint8_t>(val32 & 0xFFU);
      uint8_t rx_byte = 0xFFU;

      if (slave_ != nullptr && csid_ == 0U && ((csdef_ & 1U) != 0U)) {
        if (csmode_ == kCsModeHold) {
          rx_byte = slave_->TransferByte(tx_byte);
        } else if (csmode_ == kCsModeAuto) {
          slave_->SetChipSelect(true);
          rx_byte = slave_->TransferByte(tx_byte);
          slave_->SetChipSelect(false);
        }
      }

      if ((fmt_ & kFmtDirTx) == 0U && rx_fifo_.size() < kFifoDepth) {
        rx_fifo_.push_back(rx_byte);
      }
      UpdateIrqLocked();
      break;
    }
    case kRegTxMark:
      txmark_ = val32 & 0x07U;
      UpdateIrqLocked();
      break;
    case kRegRxMark:
      rxmark_ = val32 & 0x07U;
      UpdateIrqLocked();
      break;
    case kRegFCtrl:
      fctrl_ = val32 & 0x01U;
      break;
    case kRegFFmt:
      ffmt_ = val32;
      break;
    case kRegIe:
      ie_ = val32 & (kIrqTxWm | kIrqRxWm);
      UpdateIrqLocked();
      break;
    default:
      break;
  }
}

void SifiveQspi::Reset() {
  std::lock_guard<std::mutex> lock(mu_);
  if (slave_ != nullptr) {
    if (cs_asserted_) {
      slave_->SetChipSelect(false);
    }
    slave_->Reset();
  }
  cs_asserted_ = false;
  sckdiv_ = 0x03U;
  sckmode_ = 0U;
  csid_ = 0U;
  csdef_ = 0x01U;
  csmode_ = kCsModeAuto;
  delay0_ = 0x0001'0001U;
  delay1_ = 0x0000'0001U;
  fmt_ = 0x0008'0000U;
  txmark_ = 0U;
  rxmark_ = 0U;
  fctrl_ = 0U;
  ffmt_ = 0U;
  ie_ = 0U;
  rx_fifo_.clear();
  UpdateIrqLocked();
}

}  // namespace prism
