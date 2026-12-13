#pragma once

// =============================================================================
// devices/virtio_mmio.hpp — Thin VirtIO-MMIO v2 Transport Adapter (§4.2)
// =============================================================================
//
// Exposes a `VirtioTransport` instance over the VirtIO 1.2 §4.2 modern
// (version 2) MMIO register file (`0x000..0x0FC` aligned 32-bit control
// registers, `0x100..0xFFF` 1/2/4/8-byte device config space) wired directly
// to a dedicated PLIC IRQ line.
//
// All split-virtqueue state, indirect descriptor expansion, DMA/SMC helpers,
// async locking (`WithLockedAccess`), and two-phase reset draining live in
// `VirtioTransport` (`devices/virtio_transport.hpp`) and are shared verbatim
// with `VirtioPciDevice`.
// =============================================================================

#include <cstdint>
#include <functional>
#include <memory>

#include "core/mmio_device.hpp"
#include "core/virt_map.hpp"
#include "devices/irq_controller.hpp"
#include "devices/virtio_transport.hpp"
#include "mmu/address_space.hpp"

namespace prism {

// Thin VirtIO-MMIO v2 peripheral hosting one `VirtioDeviceBackend` via `VirtioTransport`.
class VirtioMmioDevice final : public Device {
 public:
  static constexpr uint64_t kSize = virt_map::kVirtioMmioStride;

  // VirtIO-MMIO v2 register offsets (VirtIO 1.2 §4.2.2).
  static constexpr uint64_t kRegMagicValue = 0x000ULL;
  static constexpr uint64_t kRegVersion = 0x004ULL;
  static constexpr uint64_t kRegDeviceId = 0x008ULL;
  static constexpr uint64_t kRegVendorId = 0x00CULL;
  static constexpr uint64_t kRegDeviceFeatures = 0x010ULL;
  static constexpr uint64_t kRegDeviceFeaturesSel = 0x014ULL;
  static constexpr uint64_t kRegDriverFeatures = 0x020ULL;
  static constexpr uint64_t kRegDriverFeaturesSel = 0x024ULL;
  static constexpr uint64_t kRegQueueSel = 0x030ULL;
  static constexpr uint64_t kRegQueueNumMax = 0x034ULL;
  static constexpr uint64_t kRegQueueNum = 0x038ULL;
  static constexpr uint64_t kRegQueueReady = 0x044ULL;
  static constexpr uint64_t kRegQueueNotify = 0x050ULL;
  static constexpr uint64_t kRegInterruptStatus = 0x060ULL;
  static constexpr uint64_t kRegInterruptAck = 0x064ULL;
  static constexpr uint64_t kRegStatus = 0x070ULL;
  static constexpr uint64_t kRegQueueDescLow = 0x080ULL;
  static constexpr uint64_t kRegQueueDescHigh = 0x084ULL;
  static constexpr uint64_t kRegQueueDriverLow = 0x090ULL;
  static constexpr uint64_t kRegQueueDriverHigh = 0x094ULL;
  static constexpr uint64_t kRegQueueDeviceLow = 0x0A0ULL;
  static constexpr uint64_t kRegQueueDeviceHigh = 0x0A4ULL;
  static constexpr uint64_t kRegConfigGeneration = 0x0FCULL;
  static constexpr uint64_t kRegConfigBase = 0x100ULL;

  // Standard VirtIO-MMIO identity constants.
  static constexpr uint32_t kMagicValue = 0x74726976U;    // Little-endian "virt".
  static constexpr uint32_t kVersion = 2U;
  static constexpr uint32_t kVendorIdQemu = 0x554D4551U;  // Little-endian "QEMU".

  // Re-exported shared VirtIO constants for caller & test convenience.
  static constexpr uint64_t kFeatureIndirectDesc = VirtioTransport::kFeatureIndirectDesc;
  static constexpr uint64_t kFeatureVersion1 = VirtioTransport::kFeatureVersion1;
  static constexpr uint16_t kDescFlagNext = VirtioTransport::kDescFlagNext;
  static constexpr uint16_t kDescFlagWrite = VirtioTransport::kDescFlagWrite;
  static constexpr uint16_t kDescFlagIndirect = VirtioTransport::kDescFlagIndirect;
  static constexpr uint32_t kMaxIndirectDescriptors = VirtioTransport::kMaxIndirectDescriptors;
  static constexpr uint32_t kIrqUsedRing = VirtioTransport::kIrqUsedRing;
  static constexpr uint32_t kIrqConfigChange = VirtioTransport::kIrqConfigChange;
  static constexpr uint32_t kStatusDriverOk = VirtioTransport::kStatusDriverOk;

  VirtioMmioDevice(AddressSpace& bus, PlatformIrqController& irq_ctrl, uint32_t irq,
                   std::unique_ptr<VirtioDeviceBackend> backend,
                   std::function<void(uint64_t paddr)> on_code_page_write = {});
  ~VirtioMmioDevice() override = default;

  VirtioTransport& Transport() noexcept { return transport_; }
  const VirtioTransport& Transport() const noexcept { return transport_; }

  uint32_t Irq() const noexcept { return irq_; }
  uint32_t DeviceId() const noexcept { return transport_.DeviceId(); }
  bool IsDriverOkAndQueueReady(uint32_t queue_idx) const noexcept {
    return transport_.IsDriverOkAndQueueReady(queue_idx);
  }

  VirtioDeviceBackend* Backend() noexcept { return transport_.Backend(); }
  const VirtioDeviceBackend* Backend() const noexcept { return transport_.Backend(); }

  template <typename Fn>
  void WithLockedAccess(Fn&& fn) {
    transport_.WithLockedAccess(std::forward<Fn>(fn));
  }

  uint64_t Read(uint64_t offset, uint8_t size) override;
  uint64_t Peek(uint64_t offset, uint8_t size) override;
  void Write(uint64_t offset, uint8_t size, uint64_t value) override;
  void Reset() override;

 private:
  uint32_t irq_ = virt_map::kVirtioIrqBase;
  VirtioTransport transport_;
};

}  // namespace prism
