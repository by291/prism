// =============================================================================
// hw/sifive/cadence_gem.cpp — Cadence GEM Ethernet & SiFive GEMGXL Implementation
// =============================================================================

#include "hw/sifive/cadence_gem.hpp"

#include <algorithm>
#include <cstdint>
#include <utility>
#include <vector>

namespace prism {
namespace {

// Standard IEEE 802.3 Ethernet CRC-32 (reflected polynomial `0xEDB88320`).
uint32_t ComputeEthernetCrc32(std::span<const uint8_t> data) noexcept {
  uint32_t crc = 0xFFFF'FFFFU;
  for (uint8_t byte : data) {
    crc ^= static_cast<uint32_t>(byte);
    for (int bit = 0; bit < 8; ++bit) {
      if ((crc & 1U) != 0U) {
        crc = (crc >> 1U) ^ 0xEDB8'8320U;
      } else {
        crc >>= 1U;
      }
    }
  }
  return ~crc;
}

// Computes the 6-bit Cadence GEM MAC multicast/unicast hash index (6 groups of
// 8 bits XORed across the 48-bit MAC address per Cadence GEM TRM).
uint32_t ComputeGemHashIndex(std::span<const uint8_t> mac6) noexcept {
  uint64_t addr = 0ULL;
  for (size_t i = 0U; i < 6U; ++i) {
    addr |= static_cast<uint64_t>(mac6[i]) << (i * 8U);
  }
  uint32_t index = 0U;
  for (uint32_t bit = 0U; bit < 6U; ++bit) {
    uint32_t parity = 0U;
    for (uint32_t g = 0U; g < 8U; ++g) {
      parity ^= static_cast<uint32_t>((addr >> (bit + g * 6U)) & 1ULL);
    }
    index |= (parity << bit);
  }
  return index;
}

}  // namespace

// =============================================================================
// SifiveGemGxl (`0x100A_0000`, 4 KiB)
// =============================================================================

uint64_t SifiveGemGxl::Read(uint64_t offset, uint8_t size) {
  if (size != 4U || (offset & 3ULL) != 0ULL || offset >= kSize) {
    return 0ULL;
  }

  std::lock_guard<std::mutex> lock(mu_);
  return (offset == kRegTxClkSel) ? static_cast<uint64_t>(tx_clk_sel_) : 0ULL;
}

uint64_t SifiveGemGxl::Peek(uint64_t offset, uint8_t size) {
  return Read(offset, size);
}

void SifiveGemGxl::Write(uint64_t offset, uint8_t size, uint64_t value) {
  if (size != 4U || (offset & 3ULL) != 0ULL || offset >= kSize) {
    return;
  }

  std::lock_guard<std::mutex> lock(mu_);
  if (offset == kRegTxClkSel) {
    tx_clk_sel_ = static_cast<uint32_t>(value);
  }
}

void SifiveGemGxl::Reset() {
  std::lock_guard<std::mutex> lock(mu_);
  tx_clk_sel_ = 0U;
}

// =============================================================================
// CadenceGem (`0x1009_0000`, 8 KiB, PLIC IRQ 53)
// =============================================================================

CadenceGem::CadenceGem(AddressSpace& bus, PlatformIrqController& irq_ctrl, uint32_t irq_id,
                       NetBackend* net_backend, DmaCodePageWriteCallback on_dma_code_page_write,
                       std::array<uint8_t, 6> mac)
    : bus_(bus),
      irq_ctrl_(irq_ctrl),
      irq_id_(irq_id),
      net_backend_(net_backend),
      on_dma_code_page_write_(std::move(on_dma_code_page_write)),
      initial_mac_(mac) {
  std::lock_guard<std::mutex> lock(mu_);
  InitResetStateLocked();
}

void CadenceGem::InitPhyLocked() {
  phy_regs_.fill(0U);
  // Standard IEEE 802.3 Gigabit Generic PHY registers (`ethernet-phy@0`).
  phy_regs_[0] = 0x1140U;   // BMCR: 1000 Mbps, Full Duplex, Auto-Neg enabled.
  phy_regs_[1] = 0x796DU;   // BMSR: 10/100 FD/HD, AN complete, Link Up, Ext Status.
  phy_regs_[2] = 0x0141U;   // PHYSID1 (matches QEMU cadence_gem.c -> Linux genphy).
  phy_regs_[3] = 0x0CC2U;   // PHYSID2.
  phy_regs_[4] = 0x01E1U;   // ADVERTISE: 10/100 FD/HD + IEEE 802.3.
  phy_regs_[5] = 0xCDE1U;   // LPA: partner 10/100 FD/HD + AN Ack.
  phy_regs_[6] = 0x000DU;   // EXPANSION: partner AN capable.
  phy_regs_[9] = 0x0300U;   // CTRL1000: advertise 1000BASE-T FD/HD.
  phy_regs_[10] = 0x3800U;  // STAT1000: partner 1000BASE-T FD capable.
  phy_regs_[15] = 0x3000U;  // ESTATUS: 1000BASE-T FD/HD supported.
}

void CadenceGem::InitResetStateLocked() {
  nwctrl_ = 0U;
  nwcfg_ = 0x0008'0000U;
  dmacfg_ = 0x0002'0784U;
  tsr_ = 0U;
  rsr_ = 0U;
  rbqp_ = 0U;
  rbqph_ = 0U;
  tbqp_ = 0U;
  tbqph_ = 0U;
  rx_desc_addr_ = 0ULL;
  tx_desc_addr_ = 0ULL;
  isr_ = 0U;
  imr_ = 0xFFFF'FFFFU;
  phy_maint_ = 0U;
  hash_bot_ = 0U;
  hash_top_ = 0U;
  spec_addr_.fill(0U);
  spec_addr_valid_.fill(0U);

  // Seed Specific Address Register 1 (`SA1B` / `SA1T`) with configured MAC.
  spec_addr_[0] = static_cast<uint32_t>(initial_mac_[0]) |
                  (static_cast<uint32_t>(initial_mac_[1]) << 8U) |
                  (static_cast<uint32_t>(initial_mac_[2]) << 16U) |
                  (static_cast<uint32_t>(initial_mac_[3]) << 24U);
  spec_addr_[1] =
      static_cast<uint32_t>(initial_mac_[4]) | (static_cast<uint32_t>(initial_mac_[5]) << 8U);
  spec_addr_valid_[0] = 1U;

  InitPhyLocked();
}

void CadenceGem::UpdateIrqLocked() {
  const bool pending = (isr_ & ~imr_) != 0U;
  if (pending != irq_asserted_) {
    irq_asserted_ = pending;
    irq_ctrl_.SetIrq(irq_id_, pending);
  }
}

uint64_t CadenceGem::RxRingBaseLocked() const noexcept {
  const uint64_t lo = static_cast<uint64_t>(rbqp_ & ~0x3U);
  return IsAddr64Locked() ? ((static_cast<uint64_t>(rbqph_) << 32U) | lo) : lo;
}

uint64_t CadenceGem::TxRingBaseLocked() const noexcept {
  const uint64_t lo = static_cast<uint64_t>(tbqp_ & ~0x3U);
  return IsAddr64Locked() ? ((static_cast<uint64_t>(tbqph_) << 32U) | lo) : lo;
}

bool CadenceGem::ReadDmaBytesLocked(uint64_t paddr, uint8_t* dst, size_t len) {
  for (size_t i = 0U; i < len; ++i) {
    uint64_t byte = 0ULL;
    if (!bus_.ReadPhys(paddr + i, 1U, byte)) {
      return false;
    }
    dst[i] = static_cast<uint8_t>(byte & 0xFFU);
  }
  return true;
}

bool CadenceGem::WriteDmaBytesLocked(uint64_t paddr, const uint8_t* src, size_t len) {
  uint64_t last_notified_page = UINT64_MAX;
  for (size_t i = 0U; i < len; ++i) {
    const uint64_t cur = paddr + i;
    if (!bus_.WritePhys(cur, 1U, src[i])) {
      return false;
    }
    if (on_dma_code_page_write_) {
      const uint64_t page = cur & ~kPageMask;
      if (page != last_notified_page) {
        on_dma_code_page_write_(page);
        last_notified_page = page;
      }
    }
  }
  return true;
}

void CadenceGem::HandlePhyMaintLocked(uint32_t val) {
  phy_maint_ = val;
  const uint32_t op = (val >> 28U) & 0x3U;
  const uint32_t phy = (val >> 23U) & 0x1FU;
  const uint32_t reg = (val >> 18U) & 0x1FU;
  const uint16_t data = static_cast<uint16_t>(val & 0xFFFFU);

  if (op == 2U) {  // Clause-22 MDIO Read
    const uint16_t out = (phy == kPhyAddr) ? phy_regs_[reg] : 0xFFFFU;
    phy_maint_ = (val & 0xFFFF'0000U) | static_cast<uint32_t>(out);
  } else if (op == 1U && phy == kPhyAddr) {  // Clause-22 MDIO Write
    if (reg == 0U) {
      if ((data & 0x8000U) != 0U) {
        // BMCR soft reset self-clears and restores default Gigabit state.
        InitPhyLocked();
      } else {
        // Auto-negotiation restart bit 9 self-clears immediately.
        phy_regs_[0] = static_cast<uint16_t>(data & ~0x0200U);
      }
    } else if (reg != 1U && reg != 2U && reg != 3U && reg != 5U && reg != 10U && reg != 15U) {
      phy_regs_[reg] = data;
    }
  }

  if ((imr_ & kIrqMgmt) == 0U) {
    isr_ |= kIrqMgmt;
  }
  UpdateIrqLocked();
}

void CadenceGem::ProcessTxRingLocked() {
  if ((nwctrl_ & kNwCtrlTxEn) == 0U || tbqp_ == 0U) {
    return;
  }

  const bool addr64 = IsAddr64Locked();
  const uint64_t desc_size = addr64 ? 16ULL : 8ULL;
  const uint64_t ring_base = TxRingBaseLocked();
  if (tx_desc_addr_ == 0ULL) {
    tx_desc_addr_ = ring_base;
  }

  std::vector<uint8_t> frame;
  frame.reserve(1536U);
  uint64_t first_desc_addr = 0ULL;
  uint32_t first_desc_ctrl = 0U;
  bool in_frame = false;

  for (size_t step = 0U; step < kMaxTxBurstDescs; ++step) {
    uint64_t addr_lo = 0ULL;
    uint64_t ctrl64 = 0ULL;
    uint64_t addr_hi = 0ULL;
    if (!bus_.ReadPhys(tx_desc_addr_, 4U, addr_lo) ||
        !bus_.ReadPhys(tx_desc_addr_ + 4ULL, 4U, ctrl64)) {
      break;
    }
    if (addr64 && !bus_.ReadPhys(tx_desc_addr_ + 8ULL, 4U, addr_hi)) {
      break;
    }

    const uint32_t ctrl = static_cast<uint32_t>(ctrl64);
    if ((ctrl & kTxDescUsed) != 0U) {
      tsr_ |= kTsrUsed;
      isr_ |= kIrqTxUsed;
      break;
    }

    if (!in_frame) {
      first_desc_addr = tx_desc_addr_;
      first_desc_ctrl = ctrl;
      frame.clear();
      in_frame = true;
    }

    const uint64_t buf_addr = addr64 ? ((addr_hi << 32U) | addr_lo) : addr_lo;
    const size_t seg_len = static_cast<size_t>(ctrl & kTxDescLenMask);
    if (seg_len > 0U && frame.size() + seg_len <= kMaxEthFrameSize) {
      const size_t old_size = frame.size();
      frame.resize(old_size + seg_len);
      if (!ReadDmaBytesLocked(buf_addr, frame.data() + old_size, seg_len)) {
        frame.resize(old_size);
        break;
      }
    }

    const bool is_wrap = (ctrl & kTxDescWrap) != 0U;
    const bool is_last = (ctrl & kTxDescLast) != 0U;
    tx_desc_addr_ = is_wrap ? ring_base : (tx_desc_addr_ + desc_size);

    if (is_last) {
      // Mark `TX_USED` on the first descriptor of the completed frame per GEM spec.
      (void)bus_.WritePhys(first_desc_addr + 4ULL, 4U, first_desc_ctrl | kTxDescUsed);
      if (on_dma_code_page_write_) {
        on_dma_code_page_write_((first_desc_addr + 4ULL) & ~kPageMask);
      }

      if (net_backend_ != nullptr && frame.size() >= kMinEthFrameSize) {
        net_backend_->SendFrame(frame);
      }

      tsr_ |= kTsrTxComp;
      isr_ |= kIrqTxComp;
      in_frame = false;
    }
  }

  UpdateIrqLocked();
}

bool CadenceGem::AcceptRxAddressLocked(std::span<const uint8_t> frame, bool& is_bcast,
                                       bool& is_sar_match) const noexcept {
  is_bcast = false;
  is_sar_match = false;
  if (frame.size() < 6U) {
    return false;
  }

  const bool broadcast = (frame[0] == 0xFFU && frame[1] == 0xFFU && frame[2] == 0xFFU &&
                          frame[3] == 0xFFU && frame[4] == 0xFFU && frame[5] == 0xFFU);
  if (broadcast) {
    is_bcast = true;
    return ((nwcfg_ & kNwCfgNoBcast) == 0U) || ((nwcfg_ & kNwCfgCopyAll) != 0U);
  }

  // Check Specific Address Filters SA1..SA4.
  for (size_t idx = 0U; idx < 4U; ++idx) {
    if (spec_addr_valid_[idx] == 0U) {
      continue;
    }
    const uint32_t bot = spec_addr_[idx * 2U];
    const uint32_t top = spec_addr_[idx * 2U + 1U];
    if (frame[0] == (bot & 0xFFU) && frame[1] == ((bot >> 8U) & 0xFFU) &&
        frame[2] == ((bot >> 16U) & 0xFFU) && frame[3] == ((bot >> 24U) & 0xFFU) &&
        frame[4] == (top & 0xFFU) && frame[5] == ((top >> 8U) & 0xFFU)) {
      is_sar_match = true;
      return true;
    }
  }

  if ((nwcfg_ & kNwCfgCopyAll) != 0U) {
    return true;
  }

  // Optional 64-bit hash filter for multicast (`frame[0] & 1`) or unicast.
  const bool is_multicast = (frame[0] & 0x01U) != 0U;
  if ((is_multicast && (nwcfg_ & kNwCfgMultiHash) != 0U) ||
      (!is_multicast && (nwcfg_ & kNwCfgUniHash) != 0U)) {
    const uint32_t bit = ComputeGemHashIndex(frame.subspan(0U, 6U));
    const uint64_t hash = (static_cast<uint64_t>(hash_top_) << 32U) | hash_bot_;
    if (((hash >> bit) & 1ULL) != 0ULL) {
      return true;
    }
  }

  return false;
}

void CadenceGem::ReceiveFrame(std::span<const uint8_t> frame) {
  std::lock_guard<std::mutex> lock(mu_);

  if ((nwctrl_ & kNwCtrlRxEn) == 0U || rbqp_ == 0U) {
    return;
  }
  if (frame.size() < kMinEthFrameSize || frame.size() > (kMaxEthFrameSize - 4U)) {
    return;
  }

  bool is_bcast = false;
  bool is_sar_match = false;
  if (!AcceptRxAddressLocked(frame, is_bcast, is_sar_match)) {
    return;
  }

  // Pad short L2 frames to 60 bytes per IEEE 802.3, and append 4-byte Ethernet
  // CRC-32 FCS unless `NWCFG.FCS_REMOVE` is enabled.
  std::vector<uint8_t> wire_frame(frame.begin(), frame.end());
  if (wire_frame.size() < kMinPaddedFrameSize) {
    wire_frame.resize(kMinPaddedFrameSize, 0U);
  }
  if ((nwcfg_ & kNwCfgFcsRemove) == 0U) {
    const uint32_t crc = ComputeEthernetCrc32(wire_frame);
    wire_frame.push_back(static_cast<uint8_t>(crc & 0xFFU));
    wire_frame.push_back(static_cast<uint8_t>((crc >> 8U) & 0xFFU));
    wire_frame.push_back(static_cast<uint8_t>((crc >> 16U) & 0xFFU));
    wire_frame.push_back(static_cast<uint8_t>((crc >> 24U) & 0xFFU));
  }

  const size_t rx_offs = static_cast<size_t>((nwcfg_ & kNwCfgRxOffsMask) >> kNwCfgRxOffsShift);
  const size_t rx_buf_units = static_cast<size_t>((dmacfg_ >> kDmaCfgRxBufSzShift) & 0xFFU);
  const size_t rx_buf_size = (rx_buf_units != 0U) ? (rx_buf_units * 64U) : 1536U;
  const size_t total_dma_bytes = wire_frame.size() + rx_offs;
  const size_t descs_needed = (total_dma_bytes + rx_buf_size - 1U) / rx_buf_size;

  const bool addr64 = IsAddr64Locked();
  const uint64_t desc_size = addr64 ? 16ULL : 8ULL;
  const uint64_t ring_base = RxRingBaseLocked();
  if (rx_desc_addr_ == 0ULL) {
    rx_desc_addr_ = ring_base;
  }

  // Probe all required RX descriptors first so we never commit a partial frame
  // if the ring runs out of free buffers (`RSR.BNA`).
  struct RxDescSlot {
    uint64_t desc_addr = 0ULL;
    uint32_t addr_lo = 0U;
    uint64_t buf_addr = 0ULL;
    bool is_wrap = false;
  };
  std::vector<RxDescSlot> slots;
  slots.reserve(descs_needed);

  uint64_t probe_addr = rx_desc_addr_;
  for (size_t i = 0U; i < descs_needed; ++i) {
    uint64_t addr_lo64 = 0ULL;
    uint64_t addr_hi64 = 0ULL;
    if (!bus_.ReadPhys(probe_addr, 4U, addr_lo64)) {
      rsr_ |= kRsrBna;
      isr_ |= kIrqRxUsed;
      UpdateIrqLocked();
      return;
    }
    if (addr64 && !bus_.ReadPhys(probe_addr + 8ULL, 4U, addr_hi64)) {
      rsr_ |= kRsrBna;
      isr_ |= kIrqRxUsed;
      UpdateIrqLocked();
      return;
    }

    const uint32_t addr_lo = static_cast<uint32_t>(addr_lo64);
    if ((addr_lo & kRxDescUsed) != 0U) {
      rsr_ |= kRsrBna;
      isr_ |= kIrqRxUsed;
      UpdateIrqLocked();
      return;
    }

    const bool wrap = (addr_lo & kRxDescWrap) != 0U;
    const uint64_t buf_lo = static_cast<uint64_t>(addr_lo & ~0x3U);
    const uint64_t buf_addr = addr64 ? ((addr_hi64 << 32U) | buf_lo) : buf_lo;
    slots.push_back(RxDescSlot{probe_addr, addr_lo, buf_addr, wrap});
    probe_addr = wrap ? ring_base : (probe_addr + desc_size);
  }

  // Copy payload across the reserved RX buffers, honoring `NWCFG.RXOFFS` on the first buffer.
  size_t copied = 0U;
  for (size_t i = 0U; i < slots.size(); ++i) {
    const RxDescSlot& slot = slots[i];
    const size_t lead = (i == 0U) ? rx_offs : 0U;
    const size_t avail = (rx_buf_size > lead) ? (rx_buf_size - lead) : 0U;
    const size_t chunk = std::min(avail, wire_frame.size() - copied);

    if (lead > 0U) {
      const std::array<uint8_t, 4> zeros{};
      (void)WriteDmaBytesLocked(slot.buf_addr, zeros.data(), lead);
    }
    if (chunk > 0U) {
      if (!WriteDmaBytesLocked(slot.buf_addr + lead, wire_frame.data() + copied, chunk)) {
        return;
      }
      copied += chunk;
    }

    uint32_t status = 0U;
    if (i == 0U) {
      status |= kRxDescSof;
    }
    if (i + 1U == slots.size()) {
      status |= kRxDescEof | (static_cast<uint32_t>(wire_frame.size()) & kRxDescLenMask);
      if (is_bcast) {
        status |= kRxDescBcast;
      }
      if (is_sar_match) {
        status |= kRxDescSarMatch;
      }
    }

    // Write `ctrl` BEFORE setting `RX_USED` so guest harts observe a complete
    // descriptor status word as soon as ownership flips.
    (void)bus_.WritePhys(slot.desc_addr + 4ULL, 4U, status);
    (void)bus_.WritePhys(slot.desc_addr, 4U, slot.addr_lo | kRxDescUsed);
    if (on_dma_code_page_write_) {
      on_dma_code_page_write_(slot.desc_addr & ~kPageMask);
    }
  }

  rx_desc_addr_ = probe_addr;
  rsr_ |= kRsrRec;
  isr_ |= kIrqRxComp;
  UpdateIrqLocked();
}

uint64_t CadenceGem::Read(uint64_t offset, uint8_t size) {
  if (size != 4U || (offset & 3ULL) != 0ULL || offset >= kSize) {
    return 0ULL;
  }

  std::lock_guard<std::mutex> lock(mu_);

  if (offset >= kRegSa1B && offset <= kRegSa4T) {
    return static_cast<uint64_t>(spec_addr_[(offset - kRegSa1B) / 4ULL]);
  }
  if (offset >= kRegStatStart && offset < kRegStatEnd) {
    return 0ULL;
  }

  switch (offset) {
    case kRegNwCtrl:
      return static_cast<uint64_t>(nwctrl_);
    case kRegNwCfg:
      return static_cast<uint64_t>(nwcfg_);
    case kRegNwSr:
      return static_cast<uint64_t>(kNwSrMdioIdle);
    case kRegDmaCfg:
      return static_cast<uint64_t>(dmacfg_);
    case kRegTsr:
      return static_cast<uint64_t>(tsr_);
    case kRegRbqp:
      return static_cast<uint64_t>(rbqp_);
    case kRegTbqp:
      return static_cast<uint64_t>(tbqp_);
    case kRegRsr:
      return static_cast<uint64_t>(rsr_);
    case kRegIsr:
      // Per Cadence GEM spec, `ISR` exposes only unmasked pending interrupt bits
      // so drivers looping `while ((status = readl(ISR)) != 0)` never spin on
      // masked events (such as `MGMT` after MDIO polling).
      return static_cast<uint64_t>(isr_ & ~imr_);
    case kRegImr:
      return static_cast<uint64_t>(imr_);
    case kRegPhyMaint:
      return static_cast<uint64_t>(phy_maint_);
    case kRegHashBot:
      return static_cast<uint64_t>(hash_bot_);
    case kRegHashTop:
      return static_cast<uint64_t>(hash_top_);
    case kRegMid:
      return static_cast<uint64_t>(kModuleId);
    case kRegDesignCfg1:
      return static_cast<uint64_t>(kDesignCfg1);
    case kRegDesignCfg2:
      return static_cast<uint64_t>(kDesignCfg2);
    case kRegDesignCfg6:
      return static_cast<uint64_t>(kDesignCfg6);
    case kRegTbqph:
      return static_cast<uint64_t>(tbqph_);
    case kRegRbqph:
      return static_cast<uint64_t>(rbqph_);
    default:
      return 0ULL;
  }
}

uint64_t CadenceGem::Peek(uint64_t offset, uint8_t size) {
  return Read(offset, size);
}

void CadenceGem::Write(uint64_t offset, uint8_t size, uint64_t value) {
  if (size != 4U || (offset & 3ULL) != 0ULL || offset >= kSize) {
    return;
  }

  const uint32_t val32 = static_cast<uint32_t>(value);
  std::lock_guard<std::mutex> lock(mu_);

  if (offset >= kRegSa1B && offset <= kRegSa4T) {
    const size_t reg_idx = static_cast<size_t>((offset - kRegSa1B) / 4ULL);
    spec_addr_[reg_idx] = val32;
    // Writing `SAxB` disables filter `x`; writing `SAxT` re-enables it per GEM spec.
    spec_addr_valid_[reg_idx / 2U] = ((reg_idx & 1U) != 0U) ? 1U : 0U;
    return;
  }

  switch (offset) {
    case kRegNwCtrl: {
      const bool start_tx = (val32 & kNwCtrlStartTx) != 0U;
      nwctrl_ = val32 & ~(kNwCtrlClrStat | kNwCtrlStartTx | kNwCtrlHaltTx);
      if ((nwctrl_ & kNwCtrlTxEn) == 0U) {
        tx_desc_addr_ = TxRingBaseLocked();
      }
      if ((nwctrl_ & kNwCtrlRxEn) == 0U) {
        rx_desc_addr_ = RxRingBaseLocked();
      }
      if (start_tx) {
        ProcessTxRingLocked();
      }
      break;
    }
    case kRegNwCfg:
      nwcfg_ = val32;
      break;
    case kRegDmaCfg:
      dmacfg_ = val32;
      if ((nwctrl_ & kNwCtrlRxEn) == 0U) {
        rx_desc_addr_ = RxRingBaseLocked();
      }
      if ((nwctrl_ & kNwCtrlTxEn) == 0U) {
        tx_desc_addr_ = TxRingBaseLocked();
      }
      break;
    case kRegTsr:
      tsr_ &= ~val32;
      break;
    case kRegRbqp:
      rbqp_ = val32 & ~0x3U;
      rx_desc_addr_ = RxRingBaseLocked();
      break;
    case kRegTbqp:
      tbqp_ = val32 & ~0x3U;
      tx_desc_addr_ = TxRingBaseLocked();
      break;
    case kRegRsr:
      rsr_ &= ~val32;
      break;
    case kRegIsr:
      // `DESIGNCFG1.IRQCOR == 0` -> W1C interrupt status register.
      isr_ &= ~val32;
      UpdateIrqLocked();
      break;
    case kRegIer:
      imr_ &= ~val32;
      UpdateIrqLocked();
      break;
    case kRegIdr:
      imr_ |= val32;
      UpdateIrqLocked();
      break;
    case kRegPhyMaint:
      HandlePhyMaintLocked(val32);
      break;
    case kRegHashBot:
      hash_bot_ = val32;
      break;
    case kRegHashTop:
      hash_top_ = val32;
      break;
    case kRegTbqph:
      tbqph_ = val32;
      if ((nwctrl_ & kNwCtrlTxEn) == 0U) {
        tx_desc_addr_ = TxRingBaseLocked();
      }
      break;
    case kRegRbqph:
      rbqph_ = val32;
      if ((nwctrl_ & kNwCtrlRxEn) == 0U) {
        rx_desc_addr_ = RxRingBaseLocked();
      }
      break;
    default:
      break;
  }
}

void CadenceGem::Reset() {
  std::lock_guard<std::mutex> lock(mu_);
  InitResetStateLocked();
  UpdateIrqLocked();
}

}  // namespace prism
