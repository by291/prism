// =============================================================================
// hw/sifive/sifive_pdma.cpp — SiFive FU540-C000 Platform DMA Implementation
// =============================================================================

#include "hw/sifive/sifive_pdma.hpp"

#include <cstdint>
#include <utility>

namespace prism {
namespace {

uint64_t MergeLow32(uint64_t cur, uint32_t low) noexcept {
  return (cur & 0xFFFF'FFFF'0000'0000ULL) | static_cast<uint64_t>(low);
}

uint64_t MergeHigh32(uint64_t cur, uint32_t high) noexcept {
  return (cur & 0x0000'0000'FFFF'FFFFULL) | (static_cast<uint64_t>(high) << 32U);
}

// Largest power-of-two access width (`1`, `2`, `4`, or `8`) aligned to `src`,
// `dst`, and not exceeding `remaining`.
uint8_t PickTransferStep(uint64_t src, uint64_t dst, uint64_t remaining) noexcept {
  for (uint8_t width : {uint8_t{8}, uint8_t{4}, uint8_t{2}, uint8_t{1}}) {
    if (remaining >= width && (src & (width - 1U)) == 0ULL && (dst & (width - 1U)) == 0ULL) {
      return width;
    }
  }
  return 1U;
}

}  // namespace

SifivePdma::SifivePdma(AddressSpace& bus, PlatformIrqController& irq_ctrl, uint32_t irq_base,
                       DmaCodePageWriteCallback on_dma_code_page_write)
    : bus_(bus),
      irq_ctrl_(irq_ctrl),
      irq_base_(irq_base),
      on_dma_code_page_write_(std::move(on_dma_code_page_write)) {}

void SifivePdma::SyncChannelIrqsLocked(uint32_t ch_idx) {
  Channel& ch = channels_[ch_idx];
  const bool done_line = ((ch.control & kCtrlDone) != 0U) && ((ch.control & kCtrlDoneIe) != 0U);
  const bool err_line = ((ch.control & kCtrlErr) != 0U) && ((ch.control & kCtrlErrIe) != 0U);

  if (done_line != ch.done_irq_asserted) {
    ch.done_irq_asserted = done_line;
    irq_ctrl_.SetIrq(irq_base_ + (ch_idx * 2U), done_line);
  }
  if (err_line != ch.err_irq_asserted) {
    ch.err_irq_asserted = err_line;
    irq_ctrl_.SetIrq(irq_base_ + (ch_idx * 2U) + 1U, err_line);
  }
}

void SifivePdma::ExecuteChannelLocked(uint32_t ch_idx) {
  Channel& ch = channels_[ch_idx];
  ch.exec_config = ch.next_config;
  ch.exec_bytes = ch.next_bytes;
  ch.exec_dest = ch.next_dest;
  ch.exec_src = ch.next_src;

  if (ch.exec_bytes > kMaxTransferBytes) {
    ch.control &= ~kCtrlRun;
    ch.control |= kCtrlErr;
    return;
  }

  uint64_t last_notified_page = UINT64_MAX;
  bool faulted = false;

  while (ch.exec_bytes > 0ULL) {
    const uint8_t step = PickTransferStep(ch.exec_src, ch.exec_dest, ch.exec_bytes);
    uint64_t val = 0ULL;
    if (!bus_.ReadPhys(ch.exec_src, step, val)) {
      faulted = true;
      break;
    }

    if (!bus_.WritePhys(ch.exec_dest, step, val)) {
      faulted = true;
      break;
    }

    if (on_dma_code_page_write_) {
      const uint64_t page = ch.exec_dest & ~kPageMask;
      if (page != last_notified_page) {
        on_dma_code_page_write_(page);
        last_notified_page = page;
      }
    }

    ch.exec_src += step;
    ch.exec_dest += step;
    ch.exec_bytes -= step;
  }

  ch.control &= ~kCtrlRun;
  if (faulted) {
    ch.control |= kCtrlErr;
  } else {
    ch.control |= kCtrlDone;
    if ((ch.next_config & kCfgRepeat) == 0U) {
      ch.next_bytes = 0ULL;
      ch.next_dest = ch.exec_dest;
      ch.next_src = ch.exec_src;
    }
  }
}

uint64_t SifivePdma::Read(uint64_t offset, uint8_t size) {
  if ((size != 4U && size != 8U) || (offset & (size - 1U)) != 0ULL || offset >= kSize) {
    return 0ULL;
  }

  const uint32_t ch_idx = static_cast<uint32_t>(offset / kChannelStride);
  if (ch_idx >= kNumChannels) {
    return 0ULL;
  }
  const uint64_t reg = offset % kChannelStride;

  std::lock_guard<std::mutex> lock(mu_);
  const Channel& ch = channels_[ch_idx];

  if (size == 8U) {
    switch (reg) {
      case kRegNextBytes:
        return ch.next_bytes;
      case kRegNextDest:
        return ch.next_dest;
      case kRegNextSrc:
        return ch.next_src;
      case kRegExecBytes:
        return ch.exec_bytes;
      case kRegExecDest:
        return ch.exec_dest;
      case kRegExecSrc:
        return ch.exec_src;
      default:
        return 0ULL;
    }
  }

  switch (reg) {
    case kRegControl:
      return static_cast<uint64_t>(ch.control);
    case kRegNextConfig:
      return static_cast<uint64_t>(ch.next_config);
    case kRegNextBytes:
      return ch.next_bytes & 0xFFFF'FFFFULL;
    case kRegNextBytesHi:
      return ch.next_bytes >> 32U;
    case kRegNextDest:
      return ch.next_dest & 0xFFFF'FFFFULL;
    case kRegNextDestHi:
      return ch.next_dest >> 32U;
    case kRegNextSrc:
      return ch.next_src & 0xFFFF'FFFFULL;
    case kRegNextSrcHi:
      return ch.next_src >> 32U;
    case kRegExecConfig:
      return static_cast<uint64_t>(ch.exec_config);
    case kRegExecBytes:
      return ch.exec_bytes & 0xFFFF'FFFFULL;
    case kRegExecBytesHi:
      return ch.exec_bytes >> 32U;
    case kRegExecDest:
      return ch.exec_dest & 0xFFFF'FFFFULL;
    case kRegExecDestHi:
      return ch.exec_dest >> 32U;
    case kRegExecSrc:
      return ch.exec_src & 0xFFFF'FFFFULL;
    case kRegExecSrcHi:
      return ch.exec_src >> 32U;
    default:
      return 0ULL;
  }
}

uint64_t SifivePdma::Peek(uint64_t offset, uint8_t size) {
  return Read(offset, size);
}

void SifivePdma::Write(uint64_t offset, uint8_t size, uint64_t value) {
  if ((size != 4U && size != 8U) || (offset & (size - 1U)) != 0ULL || offset >= kSize) {
    return;
  }

  const uint32_t ch_idx = static_cast<uint32_t>(offset / kChannelStride);
  if (ch_idx >= kNumChannels) {
    return;
  }
  const uint64_t reg = offset % kChannelStride;

  std::lock_guard<std::mutex> lock(mu_);
  Channel& ch = channels_[ch_idx];

  if (size == 8U) {
    switch (reg) {
      case kRegNextBytes:
        ch.next_bytes = value;
        break;
      case kRegNextDest:
        ch.next_dest = value;
        break;
      case kRegNextSrc:
        ch.next_src = value;
        break;
      default:
        break;
    }
    return;
  }

  const uint32_t val32 = static_cast<uint32_t>(value);
  switch (reg) {
    case kRegControl: {
      // `DONE` and `ERR` are cleared by writing 0 (matching QEMU `sifive_pdma.c`
      // and FU540 Manual §12.4.1).
      const uint32_t preserved_status = (ch.control & val32) & (kCtrlDone | kCtrlErr);
      const uint32_t ctrl_bits = val32 & (kCtrlClaim | kCtrlRun | kCtrlDoneIe | kCtrlErrIe);
      ch.control = ctrl_bits | preserved_status;

      // Releasing `CLAIM` resets the channel's `NEXT_*` state cleanly.
      if ((ch.control & kCtrlClaim) == 0U) {
        ch.control &= ~kCtrlRun;
      } else if ((ch.control & kCtrlRun) != 0U) {
        ExecuteChannelLocked(ch_idx);
      }

      SyncChannelIrqsLocked(ch_idx);
      break;
    }
    case kRegNextConfig:
      ch.next_config = val32;
      break;
    case kRegNextBytes:
      ch.next_bytes = MergeLow32(ch.next_bytes, val32);
      break;
    case kRegNextBytesHi:
      ch.next_bytes = MergeHigh32(ch.next_bytes, val32);
      break;
    case kRegNextDest:
      ch.next_dest = MergeLow32(ch.next_dest, val32);
      break;
    case kRegNextDestHi:
      ch.next_dest = MergeHigh32(ch.next_dest, val32);
      break;
    case kRegNextSrc:
      ch.next_src = MergeLow32(ch.next_src, val32);
      break;
    case kRegNextSrcHi:
      ch.next_src = MergeHigh32(ch.next_src, val32);
      break;
    default:
      break;
  }
}

void SifivePdma::Reset() {
  std::lock_guard<std::mutex> lock(mu_);
  for (uint32_t i = 0U; i < kNumChannels; ++i) {
    channels_[i].control = 0U;
    channels_[i].next_config = 0U;
    channels_[i].next_bytes = 0ULL;
    channels_[i].next_dest = 0ULL;
    channels_[i].next_src = 0ULL;
    channels_[i].exec_config = 0U;
    channels_[i].exec_bytes = 0ULL;
    channels_[i].exec_dest = 0ULL;
    channels_[i].exec_src = 0ULL;
    SyncChannelIrqsLocked(i);
  }
}

}  // namespace prism
