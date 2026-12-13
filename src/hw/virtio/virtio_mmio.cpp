// =============================================================================
// hw/virtio/virtio_mmio.cpp — Thin VirtIO-MMIO v2 Transport Adapter (§4.2)
// =============================================================================

#include "hw/virtio/virtio_mmio.hpp"

#include <cstdint>
#include <utility>

#include "core/types.hpp"

namespace prism {

VirtioMmioDevice::VirtioMmioDevice(AddressSpace& bus, PlatformIrqController& irq_ctrl, uint32_t irq,
                                   std::unique_ptr<VirtioDeviceBackend> backend,
                                   std::function<void(uint64_t paddr)> on_code_page_write)
    : irq_(irq),
      transport_(
          bus, [&irq_ctrl, irq](bool level) { irq_ctrl.SetIrq(irq, level); }, std::move(backend),
          std::move(on_code_page_write), /*init_queue_size_to_max=*/false) {}

void VirtioMmioDevice::Reset() {
  transport_.Reset();
}

uint64_t VirtioMmioDevice::Read(uint64_t offset, uint8_t size) {
  if (!IsValidAccessSize(size) || offset >= kSize) {
    return 0ULL;
  }

  // Device-specific config space (`0x100..0xFFF`) supports 1/2/4/8-byte reads.
  if (offset >= kRegConfigBase) {
    return transport_.ReadDeviceConfig(offset - kRegConfigBase, size);
  }

  // Standard VirtIO-MMIO v2 control registers require aligned 32-bit accesses.
  if (size != 4U || (offset & 3ULL) != 0ULL) {
    return 0ULL;
  }

  switch (offset) {
    case kRegMagicValue:
      return static_cast<uint64_t>(kMagicValue);

    case kRegVersion:
      return static_cast<uint64_t>(kVersion);

    case kRegDeviceId:
      return static_cast<uint64_t>(transport_.DeviceId());

    case kRegVendorId:
      return static_cast<uint64_t>(kVendorIdQemu);

    case kRegDeviceFeatures:
      return static_cast<uint64_t>(transport_.ReadDeviceFeatures());

    case kRegQueueNumMax:
      return static_cast<uint64_t>(transport_.ReadQueueNumMax());

    case kRegQueueReady:
      return transport_.ReadQueueReady() ? 1ULL : 0ULL;

    case kRegInterruptStatus:
      return static_cast<uint64_t>(transport_.ReadInterruptStatus());

    case kRegStatus:
      return static_cast<uint64_t>(transport_.ReadStatus());

    case kRegConfigGeneration:
      return static_cast<uint64_t>(transport_.ReadConfigGeneration());

    default:
      return 0ULL;
  }
}

uint64_t VirtioMmioDevice::Peek(uint64_t offset, uint8_t size) {
  // All VirtIO-MMIO v2 reads are strictly side-effect-free.
  return Read(offset, size);
}

void VirtioMmioDevice::Write(uint64_t offset, uint8_t size, uint64_t value) {
  if (!IsValidAccessSize(size) || offset >= kSize) {
    return;
  }

  if (offset >= kRegConfigBase) {
    transport_.WriteDeviceConfig(offset - kRegConfigBase, size, value);
    return;
  }

  if (size != 4U || (offset & 3ULL) != 0ULL) {
    return;
  }

  const uint32_t val32 = static_cast<uint32_t>(value);

  switch (offset) {
    case kRegDeviceFeaturesSel:
      transport_.WriteDeviceFeaturesSel(val32);
      return;

    case kRegDriverFeatures:
      transport_.WriteDriverFeatures(val32);
      return;

    case kRegDriverFeaturesSel:
      transport_.WriteDriverFeaturesSel(val32);
      return;

    case kRegQueueSel:
      transport_.WriteQueueSel(val32);
      return;

    case kRegQueueNum:
      transport_.WriteQueueSize(val32);
      return;

    case kRegQueueReady:
      transport_.WriteQueueReady((val32 & 1U) != 0U);
      return;

    case kRegQueueNotify:
      transport_.NotifyQueue(val32);
      return;

    case kRegInterruptAck:
      transport_.AckInterruptStatus(val32);
      return;

    case kRegStatus:
      transport_.WriteStatus(static_cast<uint8_t>(val32 & 0xFFU));
      return;

    case kRegQueueDescLow:
      transport_.WriteQueueDescLow(val32);
      return;

    case kRegQueueDescHigh:
      transport_.WriteQueueDescHigh(val32);
      return;

    case kRegQueueDriverLow:
      transport_.WriteQueueDriverLow(val32);
      return;

    case kRegQueueDriverHigh:
      transport_.WriteQueueDriverHigh(val32);
      return;

    case kRegQueueDeviceLow:
      transport_.WriteQueueDeviceLow(val32);
      return;

    case kRegQueueDeviceHigh:
      transport_.WriteQueueDeviceHigh(val32);
      return;

    default:
      return;
  }
}

}  // namespace prism
