// =============================================================================
// hw/pci/pci_device.cpp — Type 0 PCIe Function Base & Config Space Implementation
// =============================================================================

#include "hw/pci/pci_device.hpp"

#include <bit>
#include <cstring>
#include <utility>

namespace prism {
namespace {

void WriteLe16(std::array<uint8_t, PciDevice::kConfigSpaceBytes>& cfg, uint16_t off,
               uint16_t val) noexcept {
  cfg[off] = static_cast<uint8_t>(val & 0xFFU);
  cfg[off + 1U] = static_cast<uint8_t>((val >> 8) & 0xFFU);
}

void WriteLe32Buf(uint8_t* dst, uint32_t val) noexcept {
  dst[0] = static_cast<uint8_t>(val & 0xFFU);
  dst[1] = static_cast<uint8_t>((val >> 8) & 0xFFU);
  dst[2] = static_cast<uint8_t>((val >> 16) & 0xFFU);
  dst[3] = static_cast<uint8_t>((val >> 24) & 0xFFU);
}

uint32_t BarTypeBits(const PciBarInfo& bar) noexcept {
  uint32_t bits = 0U;
  if (bar.is_64bit) {
    bits |= PciDevice::kBarFlag64Bit;
  }
  if (bar.prefetchable) {
    bits |= PciDevice::kBarFlagPrefetchable;
  }
  return bits;
}

}  // namespace

PciDevice::PciDevice(const PciDeviceId& id) : id_(id) {
  WriteLe16(config_, kCfgVendorId, id_.vendor_id);
  WriteLe16(config_, kCfgDeviceId, id_.device_id);
  config_[kCfgRevisionId] = id_.revision_id;
  config_[kCfgProgIf] = static_cast<uint8_t>(id_.class_code & 0xFFU);
  config_[kCfgSubclass] = static_cast<uint8_t>((id_.class_code >> 8) & 0xFFU);
  config_[kCfgBaseClass] = static_cast<uint8_t>((id_.class_code >> 16) & 0xFFU);
  config_[kCfgHeaderType] = 0x00U;  // Type 0 single-function header.
  WriteLe16(config_, kCfgSubsysVendorId, id_.subsystem_vendor_id);
  WriteLe16(config_, kCfgSubsysId, id_.subsystem_id);
  config_[kCfgCapPtr] = 0x00U;
  config_[kCfgInterruptLine] = 0x00U;
  config_[kCfgInterruptPin] = id_.interrupt_pin;
}

void PciDevice::BindHostCallbacks(
    std::function<void()> on_bar_change,
    std::function<void(bool raw_asserted, bool intx_disabled)> on_intx_change,
    std::function<void(uint64_t addr, uint32_t data)> on_msi_write) {
  on_bar_change_ = std::move(on_bar_change);
  on_intx_change_ = std::move(on_intx_change);
  on_msi_write_ = std::move(on_msi_write);
}

bool PciDevice::RegisterBar(uint8_t bar_idx, uint64_t size, bool is_64bit, bool prefetchable) {
  if (bar_idx >= kMaxBars || size < kMinBarSize || !std::has_single_bit(size)) {
    return false;
  }
  if (is_64bit && bar_idx + 1U >= kMaxBars) {
    return false;
  }
  if (bars_[bar_idx].implemented || bars_[bar_idx].is_high_half) {
    return false;
  }
  if (is_64bit && (bars_[bar_idx + 1U].implemented || bars_[bar_idx + 1U].is_high_half)) {
    return false;
  }

  bars_[bar_idx] = PciBarInfo{
      .implemented = true,
      .is_64bit = is_64bit,
      .prefetchable = prefetchable,
      .is_high_half = false,
      .size = size,
      .base = 0ULL,
  };

  if (is_64bit) {
    bars_[bar_idx + 1U] = PciBarInfo{
        .implemented = false,
        .is_64bit = false,
        .prefetchable = false,
        .is_high_half = true,
        .size = 0ULL,
        .base = 0ULL,
    };
  }

  return true;
}

bool PciDevice::AddCapability(uint8_t cap_id, std::span<const uint8_t> body) {
  const size_t total_len = 2U + body.size();
  const size_t aligned_len = (total_len + 3U) & ~size_t{3U};

  if (next_cap_offset_ < kCfgCapStart ||
      static_cast<size_t>(next_cap_offset_) + aligned_len > kConfigSpaceBytes) {
    return false;
  }

  const uint16_t cap_off = next_cap_offset_;
  config_[cap_off] = cap_id;
  config_[cap_off + 1U] = 0x00U;  // End of list until another capability appends.
  if (!body.empty()) {
    std::memcpy(config_.data() + cap_off + 2U, body.data(), body.size());
  }

  if (!has_capabilities_) {
    config_[kCfgCapPtr] = static_cast<uint8_t>(cap_off);
    has_capabilities_ = true;
  } else {
    config_[last_cap_offset_ + 1U] = static_cast<uint8_t>(cap_off);
  }

  last_cap_offset_ = cap_off;
  next_cap_offset_ = static_cast<uint16_t>(cap_off + aligned_len);
  return true;
}

bool PciDevice::EnableMsix(uint16_t num_vectors, uint8_t table_bar, uint32_t table_offset,
                           uint8_t pba_bar, uint32_t pba_offset) {
  if (msix_num_vectors_ != 0U || num_vectors == 0U || num_vectors > kMaxMsixVectors ||
      table_bar >= kMaxBars || pba_bar >= kMaxBars || (table_offset & 7U) != 0U ||
      (pba_offset & 7U) != 0U) {
    return false;
  }

  const uint16_t cap_off = next_cap_offset_;
  const uint16_t init_ctrl = static_cast<uint16_t>(num_vectors - 1U);
  std::array<uint8_t, 10> body{};
  body[0] = static_cast<uint8_t>(init_ctrl & 0xFFU);
  body[1] = static_cast<uint8_t>((init_ctrl >> 8U) & 0xFFU);
  WriteLe32Buf(body.data() + 2U, (table_offset & ~7U) | (table_bar & 7U));
  WriteLe32Buf(body.data() + 6U, (pba_offset & ~7U) | (pba_bar & 7U));

  if (!AddCapability(kPciCapIdMsix, body)) {
    return false;
  }

  std::lock_guard<std::mutex> lock(msix_mu_);
  msix_cap_offset_ = cap_off;
  msix_num_vectors_ = num_vectors;
  msix_msg_ctrl_ = init_ctrl;
  msix_table_.assign(num_vectors, MsixEntry{});
  msix_pba_ = 0ULL;
  msix_enabled_.store(false, std::memory_order_release);
  return true;
}

void PciDevice::CollectUnmaskedPbaLocked(std::vector<PendingMsiWrite>& out) {
  if ((msix_msg_ctrl_ & kMsixCtrlEnable) == 0U || (msix_msg_ctrl_ & kMsixCtrlFunctionMask) != 0U ||
      msix_pba_ == 0ULL) {
    return;
  }

  for (uint16_t v = 0U; v < msix_num_vectors_; ++v) {
    const uint64_t bit = uint64_t{1} << v;
    if ((msix_pba_ & bit) == 0ULL || (msix_table_[v].ctrl & 1U) != 0U) {
      continue;
    }

    msix_pba_ &= ~bit;
    const uint64_t addr = (static_cast<uint64_t>(msix_table_[v].addr_hi) << 32U) |
                          static_cast<uint64_t>(msix_table_[v].addr_lo);
    out.push_back(PendingMsiWrite{.addr = addr, .data = msix_table_[v].data});
  }
}

void PciDevice::DispatchMsiWrites(const std::vector<PendingMsiWrite>& writes) const {
  if (!on_msi_write_) {
    return;
  }
  for (const PendingMsiWrite& w : writes) {
    on_msi_write_(w.addr, w.data);
  }
}

void PciDevice::TriggerMsix(uint16_t vector) {
  if (vector >= msix_num_vectors_) {
    return;
  }

  PendingMsiWrite write{};
  bool emit = false;
  {
    std::lock_guard<std::mutex> lock(msix_mu_);
    if ((msix_msg_ctrl_ & kMsixCtrlEnable) == 0U || vector >= msix_table_.size()) {
      return;
    }

    const MsixEntry& entry = msix_table_[vector];
    if ((msix_msg_ctrl_ & kMsixCtrlFunctionMask) != 0U || (entry.ctrl & 1U) != 0U) {
      msix_pba_ |= (uint64_t{1} << vector);
      return;
    }

    write.addr =
        (static_cast<uint64_t>(entry.addr_hi) << 32U) | static_cast<uint64_t>(entry.addr_lo);
    write.data = entry.data;
    emit = true;
  }

  if (emit && on_msi_write_) {
    on_msi_write_(write.addr, write.data);
  }
}

uint64_t PciDevice::ReadMsixTable(uint64_t offset, uint8_t size) const {
  if ((size != 4U && size != 8U) || (offset & (size - 1U)) != 0ULL) {
    return 0ULL;
  }

  const uint64_t table_bytes = static_cast<uint64_t>(msix_num_vectors_) * 16ULL;
  if (offset >= table_bytes || size > table_bytes - offset) {
    return 0ULL;
  }

  std::lock_guard<std::mutex> lock(msix_mu_);
  auto read_dword = [&](uint64_t off) -> uint32_t {
    const size_t idx = static_cast<size_t>(off / 16ULL);
    const uint64_t field = off % 16ULL;
    const MsixEntry& e = msix_table_[idx];
    switch (field) {
      case 0ULL:
        return e.addr_lo;
      case 4ULL:
        return e.addr_hi;
      case 8ULL:
        return e.data;
      case 12ULL:
        return e.ctrl;
      default:
        return 0U;
    }
  };

  if (size == 4U) {
    return read_dword(offset);
  }
  const uint64_t lo = read_dword(offset);
  const uint64_t hi = read_dword(offset + 4ULL);
  return lo | (hi << 32U);
}

void PciDevice::WriteMsixTable(uint64_t offset, uint8_t size, uint64_t value) {
  if ((size != 4U && size != 8U) || (offset & (size - 1U)) != 0ULL) {
    return;
  }

  const uint64_t table_bytes = static_cast<uint64_t>(msix_num_vectors_) * 16ULL;
  if (offset >= table_bytes || size > table_bytes - offset) {
    return;
  }

  std::vector<PendingMsiWrite> pending_writes;
  {
    std::lock_guard<std::mutex> lock(msix_mu_);
    auto write_dword = [&](uint64_t off, uint32_t v) {
      const size_t idx = static_cast<size_t>(off / 16ULL);
      const uint64_t field = off % 16ULL;
      MsixEntry& e = msix_table_[idx];
      switch (field) {
        case 0ULL:
          e.addr_lo = v & ~3U;  // MSI address is 4-byte aligned (PCIe §6.8.2.7).
          break;
        case 4ULL:
          e.addr_hi = v;
          break;
        case 8ULL:
          e.data = v;
          break;
        case 12ULL:
          e.ctrl = v & 1U;  // Only bit 0 (Vector Mask) is writable.
          break;
        default:
          break;
      }
    };

    if (size == 4U) {
      write_dword(offset, static_cast<uint32_t>(value & 0xFFFF'FFFFULL));
    } else {
      write_dword(offset, static_cast<uint32_t>(value & 0xFFFF'FFFFULL));
      write_dword(offset + 4ULL, static_cast<uint32_t>(value >> 32U));
    }

    CollectUnmaskedPbaLocked(pending_writes);
  }

  DispatchMsiWrites(pending_writes);
}

uint64_t PciDevice::ReadMsixPba(uint64_t offset, uint8_t size) const {
  if ((size != 4U && size != 8U) || (offset & (size - 1U)) != 0ULL || offset >= 8ULL) {
    return 0ULL;
  }

  std::lock_guard<std::mutex> lock(msix_mu_);
  if (size == 8U) {
    return (offset == 0ULL) ? msix_pba_ : 0ULL;
  }
  return (offset == 0ULL) ? (msix_pba_ & 0xFFFF'FFFFULL) : (msix_pba_ >> 32U);
}

void PciDevice::SetIntxLevel(bool asserted) {
  raw_intx_asserted_.store(asserted, std::memory_order_release);
  if (on_intx_change_) {
    // Per PCIe §6.8.3.3, enabling MSI-X suppresses INTx assertions.
    const bool suppressed = intx_disabled_.load(std::memory_order_acquire) ||
                            msix_enabled_.load(std::memory_order_acquire);
    on_intx_change_(asserted, suppressed);
  }
}

void PciDevice::ResetConfigState() {
  command_ = 0U;
  interrupt_line_ = 0U;
  config_[kCfgInterruptLine] = 0U;
  raw_intx_asserted_.store(false, std::memory_order_release);
  intx_disabled_.store(false, std::memory_order_release);
  msix_enabled_.store(false, std::memory_order_release);

  {
    std::lock_guard<std::mutex> lock(msix_mu_);
    msix_msg_ctrl_ = (msix_num_vectors_ > 0U) ? static_cast<uint16_t>(msix_num_vectors_ - 1U) : 0U;
    for (MsixEntry& entry : msix_table_) {
      entry = MsixEntry{};
    }
    msix_pba_ = 0ULL;
  }

  for (PciBarInfo& bar : bars_) {
    bar.base = 0ULL;
  }

  if (on_bar_change_) {
    on_bar_change_();
  }
  if (on_intx_change_) {
    on_intx_change_(false, false);
  }
}

void PciDevice::Reset() {
  // Drain/reset device backend BEFORE tearing down PCI config state.
  OnReset();
  ResetConfigState();
}

uint32_t PciDevice::ReadBarDword(uint8_t bar_idx) const noexcept {
  if (bar_idx >= kMaxBars) {
    return 0U;
  }

  const PciBarInfo& bar = bars_[bar_idx];
  if (bar.implemented) {
    const uint32_t lo = static_cast<uint32_t>(bar.base & 0xFFFF'FFF0ULL);
    return lo | BarTypeBits(bar);
  }

  if (bar.is_high_half && bar_idx > 0U && bars_[bar_idx - 1U].implemented &&
      bars_[bar_idx - 1U].is_64bit) {
    return static_cast<uint32_t>(bars_[bar_idx - 1U].base >> 32);
  }

  return 0U;
}

bool PciDevice::WriteBarDword(uint8_t bar_idx, uint32_t value) noexcept {
  if (bar_idx >= kMaxBars) {
    return false;
  }

  PciBarInfo& bar = bars_[bar_idx];
  if (bar.implemented) {
    const uint64_t mask = ~(bar.size - 1ULL) & ~uint64_t{0xFULL};
    const uint64_t new_lo = static_cast<uint64_t>(value) & (mask & 0xFFFF'FFFFULL);
    const uint64_t new_base =
        bar.is_64bit ? ((bar.base & 0xFFFF'FFFF'0000'0000ULL) | new_lo) : new_lo;
    if (new_base != bar.base) {
      bar.base = new_base;
      return true;
    }
    return false;
  }

  if (bar.is_high_half && bar_idx > 0U && bars_[bar_idx - 1U].implemented &&
      bars_[bar_idx - 1U].is_64bit) {
    PciBarInfo& lo_bar = bars_[bar_idx - 1U];
    const uint64_t mask = ~(lo_bar.size - 1ULL);
    const uint64_t new_hi =
        (static_cast<uint64_t>(value) << 32) & (mask & 0xFFFF'FFFF'0000'0000ULL);
    const uint64_t new_base = (lo_bar.base & 0x0000'0000'FFFF'FFFFULL) | new_hi;
    if (new_base != lo_bar.base) {
      lo_bar.base = new_base;
      return true;
    }
    return false;
  }

  return false;
}

uint8_t PciDevice::ReadConfigByte(uint16_t offset) const noexcept {
  if (offset >= kConfigSpaceBytes) {
    return 0U;
  }

  // Dynamic `Command` (`0x04..0x05`).
  if (offset == kCfgCommand) {
    return static_cast<uint8_t>(command_ & 0xFFU);
  }
  if (offset == kCfgCommand + 1U) {
    return static_cast<uint8_t>((command_ >> 8) & 0xFFU);
  }

  // Dynamic `Status` (`0x06..0x07`): live `INTX_STATUS` + `CAP_LIST`.
  if (offset == kCfgStatus || offset == kCfgStatus + 1U) {
    uint16_t status = has_capabilities_ ? kStatusCapList : 0U;
    if (raw_intx_asserted_.load(std::memory_order_acquire)) {
      status |= kStatusIntx;
    }
    return (offset == kCfgStatus) ? static_cast<uint8_t>(status & 0xFFU)
                                  : static_cast<uint8_t>((status >> 8) & 0xFFU);
  }

  // Dynamic BAR0..BAR5 (`0x10..0x27`).
  if (offset >= kCfgBar0 && offset < kCfgBar0 + kMaxBars * 4U) {
    const uint8_t bar_idx = static_cast<uint8_t>((offset - kCfgBar0) / 4U);
    const uint8_t byte_in_dword = static_cast<uint8_t>((offset - kCfgBar0) & 3U);
    const uint32_t bar_val = ReadBarDword(bar_idx);
    return static_cast<uint8_t>((bar_val >> (byte_in_dword * 8U)) & 0xFFU);
  }

  if (offset == kCfgInterruptLine) {
    return interrupt_line_;
  }

  // Dynamic MSI-X `Message Control` (`msix_cap_offset_ + 2..3`).
  if (msix_num_vectors_ > 0U &&
      (offset == msix_cap_offset_ + 2U || offset == msix_cap_offset_ + 3U)) {
    std::lock_guard<std::mutex> lock(msix_mu_);
    return (offset == msix_cap_offset_ + 2U) ? static_cast<uint8_t>(msix_msg_ctrl_ & 0xFFU)
                                             : static_cast<uint8_t>((msix_msg_ctrl_ >> 8U) & 0xFFU);
  }

  return config_[offset];
}

uint32_t PciDevice::ConfigRead(uint16_t offset, uint8_t size) const {
  if ((size != 1U && size != 2U && size != 4U) ||
      static_cast<size_t>(offset) + size > kEcamFunctionBytes) {
    return 0U;
  }

  uint32_t out = 0U;
  for (uint8_t i = 0U; i < size; ++i) {
    const uint32_t b = ReadConfigByte(static_cast<uint16_t>(offset + i));
    out |= (b << (i * 8U));
  }
  return out;
}

void PciDevice::ConfigWrite(uint16_t offset, uint8_t size, uint32_t value) {
  if ((size != 1U && size != 2U && size != 4U) ||
      static_cast<size_t>(offset) + size > kEcamFunctionBytes) {
    return;
  }

  bool bar_changed = false;
  bool intx_disable_changed = false;
  bool msix_ctrl_touched = false;
  const uint16_t prev_command = command_;
  uint16_t pending_msix_ctrl = 0U;
  if (msix_num_vectors_ > 0U) {
    std::lock_guard<std::mutex> lock(msix_mu_);
    pending_msix_ctrl = msix_msg_ctrl_;
  }

  // Apply byte-granular writes to the few mutable Type 0 fields (`Command`,
  // BAR0..BAR5, `Interrupt Line`, and MSI-X `Message Control`) while ignoring
  // writes to read-only fields.
  std::array<uint32_t, kMaxBars> pending_bars{};
  std::array<bool, kMaxBars> bar_touched{};

  for (uint8_t i = 0U; i < size; ++i) {
    const uint16_t reg = static_cast<uint16_t>(offset + i);
    const uint8_t byte_val = static_cast<uint8_t>((value >> (i * 8U)) & 0xFFU);

    if (reg == kCfgCommand) {
      command_ = static_cast<uint16_t>((command_ & 0xFF00U) | byte_val) & kCmdWritableMask;
    } else if (reg == kCfgCommand + 1U) {
      command_ =
          static_cast<uint16_t>((command_ & 0x00FFU) | (static_cast<uint16_t>(byte_val) << 8)) &
          kCmdWritableMask;
    } else if (reg >= kCfgBar0 && reg < kCfgBar0 + kMaxBars * 4U) {
      const uint8_t bar_idx = static_cast<uint8_t>((reg - kCfgBar0) / 4U);
      const uint8_t byte_in_dword = static_cast<uint8_t>((reg - kCfgBar0) & 3U);
      if (!bar_touched[bar_idx]) {
        pending_bars[bar_idx] = ReadBarDword(bar_idx);
        bar_touched[bar_idx] = true;
      }
      const uint32_t shift = static_cast<uint32_t>(byte_in_dword) * 8U;
      pending_bars[bar_idx] =
          (pending_bars[bar_idx] & ~(0xFFU << shift)) | (static_cast<uint32_t>(byte_val) << shift);
    } else if (reg == kCfgInterruptLine) {
      interrupt_line_ = byte_val;
      config_[kCfgInterruptLine] = byte_val;
    } else if (msix_num_vectors_ > 0U &&
               (reg == msix_cap_offset_ + 2U || reg == msix_cap_offset_ + 3U)) {
      const uint16_t ro_bits = static_cast<uint16_t>(msix_num_vectors_ - 1U);
      if (reg == msix_cap_offset_ + 3U) {
        const uint16_t new_hi = static_cast<uint16_t>(byte_val) << 8U;
        pending_msix_ctrl = static_cast<uint16_t>(ro_bits | (new_hi & kMsixCtrlWritableMask));
        msix_ctrl_touched = true;
      }
    }
  }

  for (uint8_t bar_idx = 0U; bar_idx < kMaxBars; ++bar_idx) {
    if (bar_touched[bar_idx] && WriteBarDword(bar_idx, pending_bars[bar_idx])) {
      bar_changed = true;
    }
  }

  if (((prev_command ^ command_) & kCmdMemorySpace) != 0U) {
    bar_changed = true;
  }

  if (((prev_command ^ command_) & kCmdIntxDisable) != 0U) {
    intx_disabled_.store((command_ & kCmdIntxDisable) != 0U, std::memory_order_release);
    intx_disable_changed = true;
  }

  std::vector<PendingMsiWrite> pending_msis;
  if (msix_ctrl_touched) {
    bool prev_enabled = false;
    bool next_enabled = false;
    {
      std::lock_guard<std::mutex> lock(msix_mu_);
      prev_enabled = (msix_msg_ctrl_ & kMsixCtrlEnable) != 0U;
      msix_msg_ctrl_ = pending_msix_ctrl;
      next_enabled = (msix_msg_ctrl_ & kMsixCtrlEnable) != 0U;
      msix_enabled_.store(next_enabled, std::memory_order_release);
      CollectUnmaskedPbaLocked(pending_msis);
    }
    if (prev_enabled != next_enabled) {
      intx_disable_changed = true;
    }
  }

  if (bar_changed && on_bar_change_) {
    on_bar_change_();
  }

  if (intx_disable_changed && on_intx_change_) {
    const bool suppressed = intx_disabled_.load(std::memory_order_acquire) ||
                            msix_enabled_.load(std::memory_order_acquire);
    on_intx_change_(raw_intx_asserted_.load(std::memory_order_acquire), suppressed);
  }

  DispatchMsiWrites(pending_msis);
}

}  // namespace prism
