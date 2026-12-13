#pragma once

// =============================================================================
// hw/virtio/virtio_pci.hpp — Thin VirtIO-PCI Modern 1.2 Transport Adapter (§4.1)
// =============================================================================
//
// Exposes a `VirtioTransport` instance as a VirtIO 1.2 §4.1 Modern
// non-transitional PCIe endpoint (`Vendor 0x1AF4`, `Device 0x1040 + dev_id`,
// `Revision 0x01`, `INTA`) plugged into `PciHostBridge`:
//   - Single 16 KiB 64-bit non-prefetchable MMIO BAR (`BAR0` + `BAR1`):
//       * `[0x0000..0x0FFF]`: `VIRTIO_PCI_CAP_COMMON_CFG` (§4.1.4.3, 56 B)
//       * `[0x1000..0x1FFF]`: `VIRTIO_PCI_CAP_NOTIFY_CFG` (§4.1.4.4, mult = 4)
//       * `[0x2000..0x2FFF]`: `VIRTIO_PCI_CAP_ISR_CFG`    (§4.1.4.5, read-to-clear)
//       * `[0x3000..0x3FFF]`: `VIRTIO_PCI_CAP_DEVICE_CFG` (§4.1.4.6, backend cfg)
//   - Advertises the four standard Vendor-Specific PCI Capabilities
//     (`cap_id = 0x09`) chained from PCI config offset `0x40`.
//   - Wires `VirtioTransport`'s IRQ callback directly into `PciDevice::SetIntxLevel`
//     for shared INTx swizzle and aggregation in `PciHostBridge`.
//   - Preserves side-effect-free `BarPeek()` on `ISR_CFG` so GDB inspection
//     never clears latched guest interrupts.
// =============================================================================

#include <atomic>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <utility>

#include "core/mmu/address_space.hpp"
#include "hw/pci/pci_device.hpp"
#include "hw/virtio/virtio_transport.hpp"

namespace prism {

// Thin VirtIO-PCI Modern 1.2 peripheral hosting one `VirtioDeviceBackend` via `VirtioTransport`.
class VirtioPciDevice final : public PciDevice {
 public:
  // VirtIO 1.2 §4.1.2.1 PCI identity constants.
  static constexpr uint16_t kVendorIdVirtio = 0x1AF4U;
  static constexpr uint16_t kModernDeviceIdBase = 0x1040U;
  static constexpr uint8_t kModernRevisionId = 0x01U;

  // PCI Vendor-Specific capability ID and VirtIO `cfg_type` discriminants (§4.1.4).
  static constexpr uint8_t kPciCapIdVendor = 0x09U;
  static constexpr uint8_t kCapTypeCommonCfg = 1U;
  static constexpr uint8_t kCapTypeNotifyCfg = 2U;
  static constexpr uint8_t kCapTypeIsrCfg = 3U;
  static constexpr uint8_t kCapTypeDeviceCfg = 4U;
  static constexpr uint8_t kCapTypeSharedMemoryCfg = 8U;

  // Single 16 KiB 64-bit MMIO BAR0 partitioned into four 4 KiB pages.
  static constexpr uint8_t kBarIndex = 0U;
  static constexpr uint64_t kBarSize = 0x4000ULL;
  static constexpr uint32_t kCommonCfgOffset = 0x0000U;
  static constexpr uint32_t kNotifyCfgOffset = 0x1000U;
  static constexpr uint32_t kIsrCfgOffset = 0x2000U;
  static constexpr uint32_t kDeviceCfgOffset = 0x3000U;
  static constexpr uint32_t kRegionLength = 0x1000U;
  static constexpr uint32_t kNotifyOffMultiplier = 4U;

  // Dedicated 8 KiB 64-bit MMIO BAR2 hosting PCIe MSI-X Table & PBA.
  static constexpr uint8_t kMsixBarIndex = 2U;
  static constexpr uint64_t kMsixBarSize = 0x2000ULL;
  static constexpr uint32_t kMsixTableOffset = 0x0000U;
  static constexpr uint32_t kMsixPbaOffset = 0x1000U;

  // Optional 64-bit prefetchable BAR4 (+ BAR5) hosting a backend SHM region
  // (e.g., VirtIO-fs DAX cache window via `VIRTIO_PCI_CAP_SHARED_MEMORY_CFG`).
  static constexpr uint8_t kShmBarIndex = 4U;

  // VirtIO-PCI `virtio_pci_common_cfg` field offsets (§4.1.4.3).
  static constexpr uint64_t kCommonDeviceFeatureSel = 0x00ULL;
  static constexpr uint64_t kCommonDeviceFeature = 0x04ULL;
  static constexpr uint64_t kCommonDriverFeatureSel = 0x08ULL;
  static constexpr uint64_t kCommonDriverFeature = 0x0CULL;
  static constexpr uint64_t kCommonConfigMsixVector = 0x10ULL;
  static constexpr uint64_t kCommonNumQueues = 0x12ULL;
  static constexpr uint64_t kCommonDeviceStatus = 0x14ULL;
  static constexpr uint64_t kCommonConfigGeneration = 0x15ULL;
  static constexpr uint64_t kCommonQueueSelect = 0x16ULL;
  static constexpr uint64_t kCommonQueueSize = 0x18ULL;
  static constexpr uint64_t kCommonQueueMsixVector = 0x1AULL;
  static constexpr uint64_t kCommonQueueEnable = 0x1CULL;
  static constexpr uint64_t kCommonQueueNotifyOff = 0x1EULL;
  static constexpr uint64_t kCommonQueueDescLow = 0x20ULL;
  static constexpr uint64_t kCommonQueueDescHigh = 0x24ULL;
  static constexpr uint64_t kCommonQueueDriverLow = 0x28ULL;
  static constexpr uint64_t kCommonQueueDriverHigh = 0x2CULL;
  static constexpr uint64_t kCommonQueueDeviceLow = 0x30ULL;
  static constexpr uint64_t kCommonQueueDeviceHigh = 0x34ULL;
  static constexpr uint64_t kCommonCfgSize = 0x38ULL;

  // MSI-X disabled sentinel returned by `config_msix_vector` & `queue_msix_vector`.
  static constexpr uint16_t kMsixNoVector = 0xFFFFU;

  VirtioPciDevice(AddressSpace& bus, std::unique_ptr<VirtioDeviceBackend> backend,
                  std::function<void(uint64_t paddr)> on_code_page_write = {});
  ~VirtioPciDevice() override = default;

  VirtioTransport& Transport() noexcept { return transport_; }
  const VirtioTransport& Transport() const noexcept { return transport_; }

  uint32_t DeviceId() const noexcept { return transport_.DeviceId(); }
  VirtioDeviceBackend* Backend() noexcept { return transport_.Backend(); }
  const VirtioDeviceBackend* Backend() const noexcept { return transport_.Backend(); }

  template <typename Fn>
  void WithLockedAccess(Fn&& fn) {
    transport_.WithLockedAccess(std::forward<Fn>(fn));
  }

  uint64_t BarRead(uint8_t bar_idx, uint64_t offset, uint8_t size) override;
  uint64_t BarPeek(uint8_t bar_idx, uint64_t offset, uint8_t size) override;
  void BarWrite(uint8_t bar_idx, uint64_t offset, uint8_t size, uint64_t value) override;
  bool BarZeroBlock(uint8_t bar_idx, uint64_t offset, size_t len) override;

 protected:
  void OnReset() override;

 private:
  static PciDeviceId BuildPciId(const VirtioDeviceBackend* backend) noexcept;

  void RegisterVirtioCapabilities();
  void ResetMsixVectors() noexcept;
  uint64_t ReadCommonCfg(uint64_t offset, uint8_t size) const;
  void WriteCommonCfg(uint64_t offset, uint8_t size, uint64_t value);

  // Declared BEFORE `transport_` so reverse destruction drains async VirtIO
  // workers before atomic MSI-X vector assignments tear down.
  uint16_t num_queues_ = 0U;
  std::optional<VirtioShmRegion> shm_region_;
  std::atomic<uint16_t> config_msix_vector_{kMsixNoVector};
  std::unique_ptr<std::atomic<uint16_t>[]> queue_msix_vectors_;

  VirtioTransport transport_;
};

}  // namespace prism
