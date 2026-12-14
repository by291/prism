#pragma once

// =============================================================================
// hw/pci/pci_host.hpp — QEMU `virt`-Compatible PCIe ECAM Host Bridge & BAR Router
// =============================================================================
//
// Models a single-domain PCIe Root Complex (`pci-host-ecam-generic`) matching
// QEMU `riscv64 -M virt`:
//   - Built-in Root Bridge function at `00:00.0` (Red Hat `0x1B36:0x0008`,
//     Class `0x060000`) and 31 endpoint slots (`00:01.0 .. 00:1F.0`).
//   - Three static `Device` MMIO views registered once into `AddressSpace`
//     (keeping `AddressSpace::mmio_regions_` 100% static and lock-free):
//       1. `EcamDevice()`:   `0x3000_0000` (256 MiB ECAM config window).
//       2. `Mmio32Device()`: `0x4000_0000` (1 GiB 32-bit BAR window).
//       3. `Mmio64Device()`: `0x4_0000_0000+` (16 GiB 64-bit BAR window).
//   - Dynamic BAR routing table rebuilt whenever guest writes modify a BAR or
//     `Command.MSE`, rejecting out-of-window probe values (`0xFFFF_FFFF`).
//   - Shared INTx swizzle (`(slot + pin - 1) & 3` -> PLIC IRQs `32..35`) with
//     per-line 32-bit slot bitmask aggregation so multiple PCI devices safely
//     share level-triggered PLIC lines without clobbering one another.
//
// CONCURRENCY & LOCK HIERARCHY (verified acyclic):
//   - `config_mu_` -> `bar_mu_` (leaf)
//   - `config_mu_` -> `irq_mu_` -> `irq_sink_` (`Plic::mu_`)
//   - `VirtioTransport::mu_` -> `irq_mu_` -> `irq_sink_` (`Plic::mu_`)
//   - `bar_mu_` is ALWAYS released before invoking `PciDevice::BarRead/Peek/Write`
//     (valid because attached devices are immutable for the bridge's lifetime),
//     so `bar_mu_` never nests with `VirtioTransport::mu_` or `irq_mu_`.
// =============================================================================

#include <array>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <vector>

#include "core/mmio_device.hpp"
#include "core/status.hpp"
#include "hw/pci/pci_device.hpp"

namespace prism {

// Single-domain PCIe ECAM host bridge managing Bus 0 slots, BAR routing, and INTx.
class PciHostBridge final {
 public:
  static constexpr uint8_t kMaxSlots = 32U;
  static constexpr uint8_t kFirstEndpointSlot = 1U;
  static constexpr uint32_t kNumIntxLines = 4U;
  static constexpr uint64_t kDefaultEcamSize = 0x1000'0000ULL;
  static constexpr uint32_t kDefaultIrqBase = 32U;

  // QEMU `gpex-root` PCIe Host Bridge identity at `00:00.0`.
  static constexpr uint16_t kRootBridgeVendorId = 0x1B36U;
  static constexpr uint16_t kRootBridgeDeviceId = 0x0008U;
  static constexpr uint32_t kRootBridgeClassCode = 0x060000U;  // Host Bridge.

  using MsiWriteWithIdSink =
      std::function<void(uint64_t addr, uint32_t data, uint32_t requester_id)>;

  PciHostBridge(uint64_t mmio32_base, uint64_t mmio32_size, uint64_t mmio64_base,
                uint64_t mmio64_size, std::function<void(uint32_t irq, bool level)> irq_sink,
                uint32_t irq_base = kDefaultIrqBase,
                std::function<void(uint64_t addr, uint32_t data)> msi_write_sink = {},
                uint64_t ecam_size = kDefaultEcamSize);
  ~PciHostBridge();

  // Installs a Requester-ID-aware MSI-X sink (passing 16-bit Bus 0 BDF
  // `slot << 3`, required by ARM GICv3 ITS `GITS_TRANSLATER`). Must be called
  // during board assembly before guest execution begins.
  void SetMsiWriteWithIdSink(MsiWriteWithIdSink sink);

  PciHostBridge(const PciHostBridge&) = delete;
  PciHostBridge& operator=(const PciHostBridge&) = delete;

  // Attaches `dev` to the next free Bus 0 endpoint slot (`1..31`) and returns
  // the assigned slot number. Must be called during board assembly before harts
  // begin executing.
  Result<uint8_t> AttachDevice(std::unique_ptr<PciDevice> dev);

  // Returns the device attached at Bus 0 `slot` (`0..31`), or `nullptr`.
  PciDevice* DeviceAt(uint8_t slot) noexcept {
    return (slot < kMaxSlots) ? slots_[slot].get() : nullptr;
  }
  const PciDevice* DeviceAt(uint8_t slot) const noexcept {
    return (slot < kMaxSlots) ? slots_[slot].get() : nullptr;
  }

  // Static `Device` views registered once into `AddressSpace::RegisterMmio`.
  Device* EcamDevice() noexcept { return &ecam_view_; }
  Device* Mmio32Device() noexcept { return &mmio32_view_; }
  Device* Mmio64Device() noexcept { return &mmio64_view_; }

  uint64_t EcamSize() const noexcept { return ecam_size_; }
  uint64_t Mmio32Base() const noexcept { return mmio32_base_; }
  uint64_t Mmio32Size() const noexcept { return mmio32_size_; }
  uint64_t Mmio64Base() const noexcept { return mmio64_base_; }
  uint64_t Mmio64Size() const noexcept { return mmio64_size_; }
  uint32_t IrqBase() const noexcept { return irq_base_; }

  // Resets all attached PCI devices (draining async backends first), clears the
  // active BAR routing table, and deasserts all 4 shared INTx lines.
  void Reset();

 private:
  struct ActiveBar {
    uint64_t base = 0ULL;
    uint64_t size = 0ULL;
    PciDevice* dev = nullptr;
    uint8_t bar_idx = 0U;
  };

  class EcamView final : public Device {
   public:
    explicit EcamView(PciHostBridge& host) noexcept : host_(host) {}
    uint64_t Read(uint64_t offset, uint8_t size) override;
    uint64_t Peek(uint64_t offset, uint8_t size) override;
    void Write(uint64_t offset, uint8_t size, uint64_t value) override;
    void Reset() override {}

   private:
    PciHostBridge& host_;
  };

  class MmioWindowView final : public Device {
   public:
    MmioWindowView(PciHostBridge& host, uint64_t window_base, uint64_t window_size) noexcept
        : host_(host), window_base_(window_base), window_size_(window_size) {}
    uint64_t Read(uint64_t offset, uint8_t size) override;
    uint64_t Peek(uint64_t offset, uint8_t size) override;
    void Write(uint64_t offset, uint8_t size, uint64_t value) override;
    bool ZeroBlock(uint64_t offset, size_t len) override;
    void Reset() override {}

   private:
    PciHostBridge& host_;
    uint64_t window_base_ = 0ULL;
    uint64_t window_size_ = 0ULL;
  };

  uint64_t ReadEcam(uint64_t offset, uint8_t size, bool peek);
  void WriteEcam(uint64_t offset, uint8_t size, uint64_t value);

  uint64_t ReadBarWindow(uint64_t paddr, uint8_t size, bool peek);
  void WriteBarWindow(uint64_t paddr, uint8_t size, uint64_t value);
  bool ZeroBarWindow(uint64_t paddr, size_t len);
  bool LookupActiveBar(uint64_t paddr, size_t len, PciDevice*& out_dev, uint8_t& out_bar_idx,
                       uint64_t& out_offset) const;

  void RebuildActiveBarsLocked();
  bool IsInsideMmioWindows(uint64_t base, uint64_t size) const noexcept;
  void UpdateSlotIntx(uint8_t slot, uint8_t pin, bool raw_asserted, bool intx_disabled);

  uint64_t ecam_size_ = kDefaultEcamSize;
  uint64_t mmio32_base_ = 0x4000'0000ULL;
  uint64_t mmio32_size_ = 0x4000'0000ULL;
  uint64_t mmio64_base_ = 0x4'0000'0000ULL;
  uint64_t mmio64_size_ = 0x4'0000'0000ULL;
  uint32_t irq_base_ = kDefaultIrqBase;
  std::function<void(uint32_t irq, bool level)> irq_sink_;
  std::function<void(uint64_t addr, uint32_t data)> msi_write_sink_;
  MsiWriteWithIdSink msi_write_with_id_sink_;

  EcamView ecam_view_;
  MmioWindowView mmio32_view_;
  MmioWindowView mmio64_view_;

  mutable std::mutex config_mu_;
  mutable std::mutex bar_mu_;
  std::vector<ActiveBar> active_bars_;

  mutable std::mutex irq_mu_;
  std::array<uint32_t, kNumIntxLines> line_mask_{};

  // Declared AFTER mutexes and routing tables so reverse destruction tears down
  // attached `PciDevice`s (draining async VirtIO workers) while `irq_mu_` and
  // `bar_mu_` remain valid.
  std::array<std::unique_ptr<PciDevice>, kMaxSlots> slots_{};
};

}  // namespace prism
