// =============================================================================
// pci/pci_device.cpp — Type 0 PCIe Function Base & Config Space Implementation
// =============================================================================

#include "pci/pci_device.hpp"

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
    std::function<void(bool raw_asserted, bool intx_disabled)> on_intx_change) {
  on_bar_change_ = std::move(on_bar_change);
  on_intx_change_ = std::move(on_intx_change);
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

void PciDevice::SetIntxLevel(bool asserted) {
  raw_intx_asserted_.store(asserted, std::memory_order_release);
  if (on_intx_change_) {
    on_intx_change_(asserted, intx_disabled_.load(std::memory_order_acquire));
  }
}

void PciDevice::ResetConfigState() {
  command_ = 0U;
  interrupt_line_ = 0U;
  config_[kCfgInterruptLine] = 0U;
  raw_intx_asserted_.store(false, std::memory_order_release);
  intx_disabled_.store(false, std::memory_order_release);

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
  const uint16_t prev_command = command_;

  // Apply byte-granular writes to the few mutable Type 0 fields (`Command`,
  // BAR0..BAR5, `Interrupt Line`) while ignoring writes to read-only fields.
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

  if (bar_changed && on_bar_change_) {
    on_bar_change_();
  }

  if (intx_disable_changed && on_intx_change_) {
    on_intx_change_(raw_intx_asserted_.load(std::memory_order_acquire),
                    intx_disabled_.load(std::memory_order_acquire));
  }
}

}  // namespace prism
