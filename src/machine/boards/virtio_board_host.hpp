#pragma once

// =============================================================================
// machine/boards/virtio_board_host.hpp — Arch-Neutral PCIe & VirtIO Board Host
// =============================================================================
//
// Shared PCIe ECAM + VirtIO 1.2 (PCI & MMIO) subsystem reused identically by
// both RISC-V `VirtBoard` and ARM64 `ArmVirtBoard`:
//   - Owns the shared `AsyncIoPool`, single-domain `PciHostBridge` (with both
//     shared INTx swizzle and Requester-ID-aware MSI-X routing), and up to 8
//     `VirtioMmioDevice` slots.
//   - Mounts all 8 VirtIO device classes (`blk`, `rng`, `console`, `net`,
//     `gpu`, `kbd`, `tablet`, `snd`, `fs` with optional PCI DAX cache windows)
//     according to `PlatformBoardConfig` and `VirtioBoardTopology`.
//   - Encapsulates host backend wiring (`BindHostBackends`), two-phase async
//     I/O drainage (`DrainAsyncIo` / `ShutdownAsyncIo`), and deterministic
//     warm-reboot reset (`Reset`).
//
// HEADER HYGIENE: strictly arch-neutral — never includes `core/arch/*` or any
// concrete interrupt controller (`plic.hpp`, `aia_controller.hpp`, `gicv3.hpp`).
// =============================================================================

#include <array>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <vector>

#include "core/status.hpp"
#include "machine/platform_config.hpp"

namespace prism {

class AddressSpace;
class AsyncIoPool;
class DisplaySink;
class NetBackend;
class PciHostBridge;
class PlatformIrqController;
struct PlatformBoardConfig;
class VirtioBlkBackend;
class VirtioConsoleBackend;
class VirtioDeviceBackend;
class VirtioGpuBackend;
class VirtioInputBackend;
class VirtioMmioDevice;
class VirtioNetBackend;
class VirtioSndBackend;
class VirtioTransport;

// Arch-neutral PCIe Root Complex geometry descriptor for FDT generation.
struct PcieHostDesc {
  uint64_t ecam_base = 0ULL;
  uint64_t ecam_size = 0ULL;
  uint64_t mmio32_base = 0ULL;
  uint64_t mmio32_size = 0ULL;
  uint64_t mmio64_base = 0ULL;
  uint64_t mmio64_size = 0ULL;
  uint32_t irq_base = 0U;
};

// Arch-neutral VirtIO-MMIO slot descriptor shared by board assembly and FDTs.
struct VirtioMmioSlotDesc {
  uint32_t slot = 0U;
  uint64_t base = 0ULL;
  uint64_t size = 0x1000ULL;
  uint32_t irq = 0U;
};

// Per-board physical address & IRQ topology passed to `VirtioBoardHost::Create`.
struct VirtioBoardTopology {
  uint64_t pcie_ecam_base = 0ULL;
  uint64_t pcie_ecam_size = 0ULL;
  uint64_t pcie_mmio32_base = 0ULL;
  uint64_t pcie_mmio32_size = 0ULL;
  uint64_t pcie_mmio64_base = 0ULL;
  uint64_t pcie_mmio64_size = 0ULL;
  uint32_t pcie_irq_base = 0U;

  uint64_t virtio_mmio_base = 0ULL;
  uint64_t virtio_mmio_stride = 0x1000ULL;
  uint32_t virtio_mmio_irq_base = 0U;
  uint32_t virtio_mmio_slot_count = 8U;

  VirtioTransportMode transport_mode = VirtioTransportMode::PCI;
};

// Reusable PCIe + VirtIO 1.2 board subsystem owned by `VirtBoard` & `ArmVirtBoard`.
class VirtioBoardHost final {
 public:
  static constexpr uint32_t kMaxVirtioMmioSlots = 8U;
  static constexpr uint32_t kSlotBlk = 0U;
  static constexpr uint32_t kSlotRng = 1U;
  static constexpr uint32_t kSlotConsole = 2U;
  static constexpr uint32_t kSlotNet = 3U;
  static constexpr uint32_t kSlotFsBase = 4U;

  // Builds the PCIe bridge + async pool, registers ECAM/MMIO32/MMIO64 windows
  // into `bus`, and mounts every VirtIO device requested by `cfg`.
  static Result<std::unique_ptr<VirtioBoardHost>> Create(AddressSpace& bus,
                                                         PlatformIrqController& irq_ctrl,
                                                         const VirtioBoardTopology& topo,
                                                         const PlatformBoardConfig& cfg,
                                                         std::function<void(uint8_t)> tx_sink);

  // Out-of-line destructor ensures all PCI & MMIO VirtIO backends drain before
  // `io_pool_` joins workers.
  ~VirtioBoardHost();

  VirtioBoardHost(const VirtioBoardHost&) = delete;
  VirtioBoardHost& operator=(const VirtioBoardHost&) = delete;

  VirtioTransportMode TransportMode() const noexcept { return topo_.transport_mode; }
  PcieHostDesc PcieDesc() const noexcept;
  PciHostBridge& PciHost() noexcept { return *pci_host_; }
  const PciHostBridge& PciHost() const noexcept { return *pci_host_; }

  // Unified VirtIO attachment (PCIe or VirtIO-MMIO slot).
  Result<VirtioTransport*> AttachVirtioBackend(std::unique_ptr<VirtioDeviceBackend> backend,
                                               std::optional<uint32_t> mmio_slot = std::nullopt);
  Result<VirtioTransport*> AttachVirtioMmioSlot(uint32_t slot,
                                                std::unique_ptr<VirtioDeviceBackend> backend);

  std::vector<VirtioMmioSlotDesc> ActiveVirtioSlots() const;

  void BindHostBackends(NetBackend* net_backend, DisplaySink* display_sink);
  void Reset();
  bool HasInFlightAsyncIo() const noexcept;
  void DrainAsyncIo();
  void ShutdownAsyncIo();

  VirtioMmioDevice* VirtioSlot(uint32_t slot) noexcept {
    return (slot < topo_.virtio_mmio_slot_count && slot < kMaxVirtioMmioSlots)
               ? virtio_mmio_slots_[slot].get()
               : nullptr;
  }
  const VirtioMmioDevice* VirtioSlot(uint32_t slot) const noexcept {
    return (slot < topo_.virtio_mmio_slot_count && slot < kMaxVirtioMmioSlots)
               ? virtio_mmio_slots_[slot].get()
               : nullptr;
  }

  VirtioTransport* VirtioBlkDev() noexcept { return virtio_blk_transport_; }
  const VirtioTransport* VirtioBlkDev() const noexcept { return virtio_blk_transport_; }
  VirtioBlkBackend* VirtioBlk() noexcept { return virtio_blk_backend_; }
  const VirtioBlkBackend* VirtioBlk() const noexcept { return virtio_blk_backend_; }

  VirtioTransport* VirtioConsoleDev() noexcept { return virtio_console_transport_; }
  const VirtioTransport* VirtioConsoleDev() const noexcept { return virtio_console_transport_; }
  VirtioConsoleBackend* VirtioConsole() noexcept { return virtio_console_backend_; }
  const VirtioConsoleBackend* VirtioConsole() const noexcept { return virtio_console_backend_; }

  VirtioTransport* VirtioNetDev() noexcept { return virtio_net_transport_; }
  const VirtioTransport* VirtioNetDev() const noexcept { return virtio_net_transport_; }
  VirtioNetBackend* VirtioNet() noexcept { return virtio_net_backend_; }
  const VirtioNetBackend* VirtioNet() const noexcept { return virtio_net_backend_; }

  VirtioTransport* VirtioGpuDev() noexcept { return virtio_gpu_transport_; }
  const VirtioTransport* VirtioGpuDev() const noexcept { return virtio_gpu_transport_; }
  VirtioGpuBackend* VirtioGpu() noexcept { return virtio_gpu_backend_; }
  const VirtioGpuBackend* VirtioGpu() const noexcept { return virtio_gpu_backend_; }

  VirtioTransport* VirtioKeyboardDev() noexcept { return virtio_kbd_transport_; }
  const VirtioTransport* VirtioKeyboardDev() const noexcept { return virtio_kbd_transport_; }
  VirtioInputBackend* VirtioKeyboard() noexcept { return virtio_kbd_backend_; }
  const VirtioInputBackend* VirtioKeyboard() const noexcept { return virtio_kbd_backend_; }

  VirtioTransport* VirtioTabletDev() noexcept { return virtio_tablet_transport_; }
  const VirtioTransport* VirtioTabletDev() const noexcept { return virtio_tablet_transport_; }
  VirtioInputBackend* VirtioTablet() noexcept { return virtio_tablet_backend_; }
  const VirtioInputBackend* VirtioTablet() const noexcept { return virtio_tablet_backend_; }

  VirtioTransport* VirtioSndDev() noexcept { return virtio_snd_transport_; }
  const VirtioTransport* VirtioSndDev() const noexcept { return virtio_snd_transport_; }
  VirtioSndBackend* VirtioSnd() noexcept { return virtio_snd_backend_; }
  const VirtioSndBackend* VirtioSnd() const noexcept { return virtio_snd_backend_; }

  const std::vector<VirtioTransport*>& VirtioTransports() const noexcept {
    return virtio_transports_;
  }

 private:
  VirtioBoardHost(AddressSpace& bus, PlatformIrqController& irq_ctrl,
                  const VirtioBoardTopology& topo,
                  std::function<void(uint64_t paddr)> on_dma_code_page_write);

  VirtioMmioSlotDesc MakeSlotDesc(uint32_t slot) const noexcept;

  AddressSpace& bus_;
  PlatformIrqController& irq_ctrl_;
  VirtioBoardTopology topo_;
  std::function<void(uint64_t paddr)> on_dma_code_page_write_;

  // Declared BEFORE `pci_host_` and `virtio_mmio_slots_` so reverse member
  // destruction drains every VirtIO backend before `io_pool_` joins workers.
  std::unique_ptr<AsyncIoPool> io_pool_;
  std::unique_ptr<PciHostBridge> pci_host_;
  std::array<std::unique_ptr<VirtioMmioDevice>, kMaxVirtioMmioSlots> virtio_mmio_slots_{};

  std::vector<VirtioTransport*> virtio_transports_;
  VirtioTransport* virtio_blk_transport_ = nullptr;
  VirtioBlkBackend* virtio_blk_backend_ = nullptr;
  VirtioTransport* virtio_console_transport_ = nullptr;
  VirtioConsoleBackend* virtio_console_backend_ = nullptr;
  VirtioTransport* virtio_net_transport_ = nullptr;
  VirtioNetBackend* virtio_net_backend_ = nullptr;
  VirtioTransport* virtio_gpu_transport_ = nullptr;
  VirtioGpuBackend* virtio_gpu_backend_ = nullptr;
  VirtioTransport* virtio_kbd_transport_ = nullptr;
  VirtioInputBackend* virtio_kbd_backend_ = nullptr;
  VirtioTransport* virtio_tablet_transport_ = nullptr;
  VirtioInputBackend* virtio_tablet_backend_ = nullptr;
  VirtioTransport* virtio_snd_transport_ = nullptr;
  VirtioSndBackend* virtio_snd_backend_ = nullptr;
};

}  // namespace prism
