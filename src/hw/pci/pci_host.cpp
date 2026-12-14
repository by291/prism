// =============================================================================
// hw/pci/pci_host.cpp — QEMU `virt`-Compatible PCIe ECAM Host Bridge Implementation
// =============================================================================

#include "hw/pci/pci_host.hpp"

#include <limits>
#include <utility>

#include "core/types.hpp"

namespace prism {
namespace {

// Minimal PCIe Host Bridge device placed at Bus 0 Slot 0 (`00:00.0`), matching
// QEMU `gpex-root`. Has no BARs and asserts no interrupts.
class RootBridgeDevice final : public PciDevice {
 public:
  RootBridgeDevice()
      : PciDevice(PciDeviceId{
            .vendor_id = PciHostBridge::kRootBridgeVendorId,
            .device_id = PciHostBridge::kRootBridgeDeviceId,
            .revision_id = 0U,
            .class_code = PciHostBridge::kRootBridgeClassCode,
            .subsystem_vendor_id = 0U,
            .subsystem_id = 0U,
            .interrupt_pin = 0U,
        }) {}

  uint64_t BarRead(uint8_t, uint64_t, uint8_t) override { return ~uint64_t{0}; }
  uint64_t BarPeek(uint8_t, uint64_t, uint8_t) override { return ~uint64_t{0}; }
  void BarWrite(uint8_t, uint64_t, uint8_t, uint64_t) override {}
};

bool RangeFitsInWindow(uint64_t base, uint64_t size, uint64_t win_base,
                       uint64_t win_size) noexcept {
  if (size == 0ULL || win_size == 0ULL || base < win_base) {
    return false;
  }
  const uint64_t off = base - win_base;
  return off < win_size && size <= win_size - off;
}

}  // namespace

// =============================================================================
// PciHostBridge MMIO Views
// =============================================================================

uint64_t PciHostBridge::EcamView::Read(uint64_t offset, uint8_t size) {
  return host_.ReadEcam(offset, size, /*peek=*/false);
}

uint64_t PciHostBridge::EcamView::Peek(uint64_t offset, uint8_t size) {
  return host_.ReadEcam(offset, size, /*peek=*/true);
}

void PciHostBridge::EcamView::Write(uint64_t offset, uint8_t size, uint64_t value) {
  host_.WriteEcam(offset, size, value);
}

uint64_t PciHostBridge::MmioWindowView::Read(uint64_t offset, uint8_t size) {
  if (!IsValidAccessSize(size) || offset >= window_size_ || size > window_size_ - offset) {
    return WidthMask(size);
  }
  return host_.ReadBarWindow(window_base_ + offset, size, /*peek=*/false);
}

uint64_t PciHostBridge::MmioWindowView::Peek(uint64_t offset, uint8_t size) {
  if (!IsValidAccessSize(size) || offset >= window_size_ || size > window_size_ - offset) {
    return WidthMask(size);
  }
  return host_.ReadBarWindow(window_base_ + offset, size, /*peek=*/true);
}

void PciHostBridge::MmioWindowView::Write(uint64_t offset, uint8_t size, uint64_t value) {
  if (!IsValidAccessSize(size) || offset >= window_size_ || size > window_size_ - offset) {
    return;
  }
  host_.WriteBarWindow(window_base_ + offset, size, value);
}

bool PciHostBridge::MmioWindowView::ZeroBlock(uint64_t offset, size_t len) {
  if (len == 0U || offset >= window_size_ || static_cast<uint64_t>(len) > window_size_ - offset) {
    return false;
  }
  return host_.ZeroBarWindow(window_base_ + offset, len);
}

// =============================================================================
// PciHostBridge
// =============================================================================

PciHostBridge::PciHostBridge(uint64_t mmio32_base, uint64_t mmio32_size, uint64_t mmio64_base,
                             uint64_t mmio64_size,
                             std::function<void(uint32_t irq, bool level)> irq_sink,
                             uint32_t irq_base,
                             std::function<void(uint64_t addr, uint32_t data)> msi_write_sink,
                             uint64_t ecam_size)
    : ecam_size_(ecam_size),
      mmio32_base_(mmio32_base),
      mmio32_size_(mmio32_size),
      mmio64_base_(mmio64_base),
      mmio64_size_(mmio64_size),
      irq_base_(irq_base),
      irq_sink_(std::move(irq_sink)),
      msi_write_sink_(std::move(msi_write_sink)),
      ecam_view_(*this),
      mmio32_view_(*this, mmio32_base, mmio32_size),
      mmio64_view_(*this, mmio64_base, mmio64_size) {
  slots_[0] = std::make_unique<RootBridgeDevice>();
}

PciHostBridge::~PciHostBridge() {
  // Explicitly destroy all attached PCI devices BEFORE mutexes and routing
  // tables tear down so any async VirtIO worker completing via `SetIntxLevel`
  // or `Reset()` sees live `irq_mu_` and `irq_sink_`.
  for (uint8_t slot = kFirstEndpointSlot; slot < kMaxSlots; ++slot) {
    slots_[slot].reset();
  }
  slots_[0].reset();
}

void PciHostBridge::SetMsiWriteWithIdSink(MsiWriteWithIdSink sink) {
  msi_write_with_id_sink_ = std::move(sink);
}

Result<uint8_t> PciHostBridge::AttachDevice(std::unique_ptr<PciDevice> dev) {
  if (dev == nullptr) {
    return Status::Error(ErrorCode::INVALID_ARGUMENT, "PciHostBridge: device must not be null");
  }

  for (uint8_t slot = kFirstEndpointSlot; slot < kMaxSlots; ++slot) {
    if (slots_[slot] != nullptr) {
      continue;
    }

    const uint8_t pin = dev->InterruptPin();
    const uint32_t requester_id = static_cast<uint32_t>(slot) << 3U;
    dev->BindHostCallbacks([this]() { RebuildActiveBarsLocked(); },
                           [this, slot, pin](bool raw_asserted, bool intx_disabled) {
                             UpdateSlotIntx(slot, pin, raw_asserted, intx_disabled);
                           },
                           [this, requester_id](uint64_t addr, uint32_t data) {
                             if (msi_write_with_id_sink_) {
                               msi_write_with_id_sink_(addr, data, requester_id);
                             } else if (msi_write_sink_) {
                               msi_write_sink_(addr, data);
                             }
                           });

    slots_[slot] = std::move(dev);
    return slot;
  }

  return Status::Error(ErrorCode::OUT_OF_RANGE,
                       "PciHostBridge: all 31 Bus 0 PCIe endpoint slots are occupied");
}

void PciHostBridge::Reset() {
  // Phase 1: Drain/reset device backends WITHOUT holding `config_mu_`,
  // `bar_mu_`, or `irq_mu_` so `VirtioPciDevice::OnReset()` can run two-phase
  // async worker drains cleanly.
  for (uint8_t slot = kFirstEndpointSlot; slot < kMaxSlots; ++slot) {
    if (slots_[slot] != nullptr) {
      slots_[slot]->ResetBackend();
    }
  }

  // Phase 2: Reset all PCI config headers under `config_mu_` and clear active
  // BAR routing under `bar_mu_` (`config_mu_` -> `bar_mu_`).
  {
    std::lock_guard<std::mutex> cfg_lock(config_mu_);
    for (uint8_t slot = kFirstEndpointSlot; slot < kMaxSlots; ++slot) {
      if (slots_[slot] != nullptr) {
        slots_[slot]->ResetConfigState();
      }
    }

    std::lock_guard<std::mutex> bar_lock(bar_mu_);
    active_bars_.clear();
  }

  // Phase 3: Guarantee every shared INTx line is deasserted.
  {
    std::lock_guard<std::mutex> lock(irq_mu_);
    for (uint32_t line = 0U; line < kNumIntxLines; ++line) {
      line_mask_[line] = 0U;
      if (irq_sink_) {
        irq_sink_(irq_base_ + line, false);
      }
    }
  }
}

bool PciHostBridge::IsInsideMmioWindows(uint64_t base, uint64_t size) const noexcept {
  return RangeFitsInWindow(base, size, mmio32_base_, mmio32_size_) ||
         RangeFitsInWindow(base, size, mmio64_base_, mmio64_size_);
}

void PciHostBridge::RebuildActiveBarsLocked() {
  // Build the refreshed table from current device config state, then swap into
  // `active_bars_` under the leaf `bar_mu_`. Called under `config_mu_` (on ECAM
  // writes) or during single-threaded `Reset()`.
  std::vector<ActiveBar> next_bars;
  next_bars.reserve(kMaxSlots);

  for (uint8_t slot = 0U; slot < kMaxSlots; ++slot) {
    PciDevice* const dev = slots_[slot].get();
    if (dev == nullptr || !dev->MemorySpaceEnabled()) {
      continue;
    }

    const auto& bars = dev->Bars();
    for (uint8_t idx = 0U; idx < PciDevice::kMaxBars; ++idx) {
      const PciBarInfo& bar = bars[idx];
      if (!bar.implemented || bar.base == 0ULL || bar.size == 0ULL) {
        continue;
      }

      // Reject out-of-window addresses (including BAR sizing probe writes such
      // as `0xFFFF_FFFF_FFFF_C000`) so only valid guest-assigned BARs route.
      if (!IsInsideMmioWindows(bar.base, bar.size)) {
        continue;
      }

      next_bars.push_back(ActiveBar{
          .base = bar.base,
          .size = bar.size,
          .dev = dev,
          .bar_idx = idx,
      });
    }
  }

  std::lock_guard<std::mutex> lock(bar_mu_);
  active_bars_ = std::move(next_bars);
}

void PciHostBridge::UpdateSlotIntx(uint8_t slot, uint8_t pin, bool raw_asserted,
                                   bool intx_disabled) {
  if (slot >= kMaxSlots || pin == 0U || pin > kNumIntxLines) {
    return;
  }

  const uint32_t line =
      (static_cast<uint32_t>(slot) + static_cast<uint32_t>(pin - 1U)) & (kNumIntxLines - 1U);
  const uint32_t slot_bit = uint32_t{1} << slot;
  const bool effective = raw_asserted && !intx_disabled;

  std::lock_guard<std::mutex> lock(irq_mu_);
  if (effective) {
    line_mask_[line] |= slot_bit;
  } else {
    line_mask_[line] &= ~slot_bit;
  }

  if (irq_sink_) {
    irq_sink_(irq_base_ + line, line_mask_[line] != 0U);
  }
}

uint64_t PciHostBridge::ReadEcam(uint64_t offset, uint8_t size, bool peek) {
  if (!IsValidAccessSize(size) || offset >= ecam_size_) {
    return WidthMask(size);
  }

  // Split 8-byte ECAM reads into two 4-byte little-endian accesses.
  if (size == 8U) {
    const uint64_t lo = ReadEcam(offset, 4U, peek);
    const uint64_t hi = ReadEcam(offset + 4ULL, 4U, peek);
    return lo | (hi << 32);
  }

  const uint8_t bus = static_cast<uint8_t>((offset >> 20) & 0xFFU);
  const uint8_t slot = static_cast<uint8_t>((offset >> 15) & 0x1FU);
  const uint8_t fn = static_cast<uint8_t>((offset >> 12) & 0x07U);
  const uint16_t reg = static_cast<uint16_t>(offset & 0xFFFU);

  // PCIe spec: reads to non-existent buses, slots, or functions MUST return
  // all-1s (`0xFF`/`0xFFFF`/`0xFFFF_FFFF`) so OS enumeration skips them cleanly.
  if (bus != 0U || fn != 0U || slot >= kMaxSlots || slots_[slot] == nullptr) {
    return WidthMask(size);
  }

  std::lock_guard<std::mutex> lock(config_mu_);
  return peek ? static_cast<uint64_t>(slots_[slot]->ConfigPeek(reg, size))
              : static_cast<uint64_t>(slots_[slot]->ConfigRead(reg, size));
}

void PciHostBridge::WriteEcam(uint64_t offset, uint8_t size, uint64_t value) {
  if (!IsValidAccessSize(size) || offset >= ecam_size_) {
    return;
  }

  // Split 8-byte ECAM writes into two 4-byte little-endian accesses.
  if (size == 8U) {
    WriteEcam(offset, 4U, value & 0xFFFF'FFFFULL);
    WriteEcam(offset + 4ULL, 4U, value >> 32);
    return;
  }

  const uint8_t bus = static_cast<uint8_t>((offset >> 20) & 0xFFU);
  const uint8_t slot = static_cast<uint8_t>((offset >> 15) & 0x1FU);
  const uint8_t fn = static_cast<uint8_t>((offset >> 12) & 0x07U);
  const uint16_t reg = static_cast<uint16_t>(offset & 0xFFFU);

  if (bus != 0U || fn != 0U || slot >= kMaxSlots || slots_[slot] == nullptr) {
    return;
  }

  std::lock_guard<std::mutex> lock(config_mu_);
  slots_[slot]->ConfigWrite(reg, size, static_cast<uint32_t>(value));
}

bool PciHostBridge::LookupActiveBar(uint64_t paddr, size_t len, PciDevice*& out_dev,
                                    uint8_t& out_bar_idx, uint64_t& out_offset) const {
  if (len == 0U) {
    return false;
  }

  std::lock_guard<std::mutex> lock(bar_mu_);
  for (const ActiveBar& bar : active_bars_) {
    if (paddr >= bar.base) {
      const uint64_t off = paddr - bar.base;
      if (off < bar.size && static_cast<uint64_t>(len) <= bar.size - off) {
        out_dev = bar.dev;
        out_bar_idx = bar.bar_idx;
        out_offset = off;
        return true;
      }
    }
  }
  return false;
}

uint64_t PciHostBridge::ReadBarWindow(uint64_t paddr, uint8_t size, bool peek) {
  PciDevice* dev = nullptr;
  uint8_t bar_idx = 0U;
  uint64_t bar_offset = 0ULL;

  // Release `bar_mu_` BEFORE dispatching into `dev` so `bar_mu_` stays a pure
  // leaf lock and never nests with `VirtioTransport::mu_` or `irq_mu_`.
  if (!LookupActiveBar(paddr, size, dev, bar_idx, bar_offset)) {
    return WidthMask(size);
  }

  return peek ? dev->BarPeek(bar_idx, bar_offset, size) : dev->BarRead(bar_idx, bar_offset, size);
}

void PciHostBridge::WriteBarWindow(uint64_t paddr, uint8_t size, uint64_t value) {
  PciDevice* dev = nullptr;
  uint8_t bar_idx = 0U;
  uint64_t bar_offset = 0ULL;

  if (!LookupActiveBar(paddr, size, dev, bar_idx, bar_offset)) {
    return;
  }

  dev->BarWrite(bar_idx, bar_offset, size, value);
}

bool PciHostBridge::ZeroBarWindow(uint64_t paddr, size_t len) {
  PciDevice* dev = nullptr;
  uint8_t bar_idx = 0U;
  uint64_t bar_offset = 0ULL;

  if (!LookupActiveBar(paddr, len, dev, bar_idx, bar_offset)) {
    return false;
  }

  return dev->BarZeroBlock(bar_idx, bar_offset, len);
}

}  // namespace prism
