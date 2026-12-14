// =============================================================================
// machine/boards/virtio_board_host.cpp — Arch-Neutral PCIe & VirtIO Board Host
// =============================================================================

#include "machine/boards/virtio_board_host.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <memory>
#include <span>
#include <utility>

#include "core/mmu/address_space.hpp"
#include "host/display/display_backend.hpp"
#include "host/fs/dax_window.hpp"
#include "host/fs/fuse_server.hpp"
#include "host/fs/share_config.hpp"
#include "host/net/net_backend.hpp"
#include "hw/intc/irq_controller.hpp"
#include "hw/pci/pci_host.hpp"
#include "hw/virtio/async_io_pool.hpp"
#include "hw/virtio/virtio_blk.hpp"
#include "hw/virtio/virtio_console.hpp"
#include "hw/virtio/virtio_fs.hpp"
#include "hw/virtio/virtio_gpu.hpp"
#include "hw/virtio/virtio_input.hpp"
#include "hw/virtio/virtio_mmio.hpp"
#include "hw/virtio/virtio_net.hpp"
#include "hw/virtio/virtio_pci.hpp"
#include "hw/virtio/virtio_rng.hpp"
#include "hw/virtio/virtio_snd.hpp"
#include "hw/virtio/virtio_transport.hpp"
#include "machine/platform_board.hpp"

namespace prism {

VirtioBoardHost::VirtioBoardHost(AddressSpace& bus, PlatformIrqController& irq_ctrl,
                                 const VirtioBoardTopology& topo,
                                 std::function<void(uint64_t paddr)> on_dma_code_page_write)
    : bus_(bus),
      irq_ctrl_(irq_ctrl),
      topo_(topo),
      on_dma_code_page_write_(std::move(on_dma_code_page_write)) {}

VirtioBoardHost::~VirtioBoardHost() = default;

VirtioMmioSlotDesc VirtioBoardHost::MakeSlotDesc(uint32_t slot) const noexcept {
  return VirtioMmioSlotDesc{
      .slot = slot,
      .base = topo_.virtio_mmio_base + static_cast<uint64_t>(slot) * topo_.virtio_mmio_stride,
      .size = topo_.virtio_mmio_stride,
      .irq = topo_.virtio_mmio_irq_base + slot,
  };
}

PcieHostDesc VirtioBoardHost::PcieDesc() const noexcept {
  return PcieHostDesc{
      .ecam_base = topo_.pcie_ecam_base,
      .ecam_size = pci_host_->EcamSize(),
      .mmio32_base = pci_host_->Mmio32Base(),
      .mmio32_size = pci_host_->Mmio32Size(),
      .mmio64_base = pci_host_->Mmio64Base(),
      .mmio64_size = pci_host_->Mmio64Size(),
      .irq_base = pci_host_->IrqBase(),
  };
}

Result<VirtioTransport*> VirtioBoardHost::AttachVirtioMmioSlot(
    uint32_t slot, std::unique_ptr<VirtioDeviceBackend> backend) {
  const uint32_t max_slots = std::min(topo_.virtio_mmio_slot_count, kMaxVirtioMmioSlots);
  if (slot >= max_slots) {
    return Status::Errorf(ErrorCode::INVALID_ARGUMENT,
                          "VirtioBoardHost: VirtIO slot {} out of range (0..{})", slot,
                          max_slots - 1U);
  }
  if (backend == nullptr) {
    return Status::Error(ErrorCode::INVALID_ARGUMENT,
                         "VirtioBoardHost: VirtIO backend must not be null");
  }
  if (virtio_mmio_slots_[slot] != nullptr) {
    return Status::Errorf(ErrorCode::INVALID_ARGUMENT,
                          "VirtioBoardHost: VirtIO slot {} already occupied", slot);
  }

  const VirtioMmioSlotDesc desc = MakeSlotDesc(slot);
  auto dev = std::make_unique<VirtioMmioDevice>(bus_, irq_ctrl_, desc.irq, std::move(backend),
                                                on_dma_code_page_write_);
  if (const Status st = bus_.RegisterMmio(desc.base, desc.size, dev.get()); !st.IsOk()) {
    return st;
  }

  VirtioTransport* const transport = &dev->Transport();
  virtio_mmio_slots_[slot] = std::move(dev);
  virtio_transports_.push_back(transport);
  return transport;
}

Result<VirtioTransport*> VirtioBoardHost::AttachVirtioBackend(
    std::unique_ptr<VirtioDeviceBackend> backend, std::optional<uint32_t> mmio_slot) {
  if (backend == nullptr) {
    return Status::Error(ErrorCode::INVALID_ARGUMENT,
                         "VirtioBoardHost: VirtIO backend must not be null");
  }

  if (topo_.transport_mode == VirtioTransportMode::PCI) {
    auto pci_dev =
        std::make_unique<VirtioPciDevice>(bus_, std::move(backend), on_dma_code_page_write_);
    VirtioTransport* const transport = &pci_dev->Transport();
    auto slot_res = pci_host_->AttachDevice(std::move(pci_dev));
    if (!slot_res.IsOk()) {
      return slot_res.GetStatus();
    }

    virtio_transports_.push_back(transport);
    return transport;
  }

  const uint32_t max_slots = std::min(topo_.virtio_mmio_slot_count, kMaxVirtioMmioSlots);
  uint32_t target_slot = max_slots;
  if (mmio_slot.has_value()) {
    target_slot = *mmio_slot;
  } else {
    for (uint32_t s = 0U; s < max_slots; ++s) {
      if (virtio_mmio_slots_[s] == nullptr) {
        target_slot = s;
        break;
      }
    }
  }

  return AttachVirtioMmioSlot(target_slot, std::move(backend));
}

std::vector<VirtioMmioSlotDesc> VirtioBoardHost::ActiveVirtioSlots() const {
  std::vector<VirtioMmioSlotDesc> active;
  const uint32_t max_slots = std::min(topo_.virtio_mmio_slot_count, kMaxVirtioMmioSlots);
  for (uint32_t slot = 0U; slot < max_slots; ++slot) {
    if (virtio_mmio_slots_[slot] != nullptr && virtio_mmio_slots_[slot]->DeviceId() != 0U) {
      active.push_back(MakeSlotDesc(slot));
    }
  }
  return active;
}

void VirtioBoardHost::BindHostBackends(NetBackend* net_backend, DisplaySink* display_sink) {
  if (net_backend != nullptr) {
    net_backend->SetRxCallback([this](std::span<const uint8_t> frame) {
      if (virtio_net_transport_ == nullptr || virtio_net_backend_ == nullptr) {
        return;
      }
      virtio_net_transport_->WithLockedAccess(
          [&](VirtioTransportAccess& access) { virtio_net_backend_->PushRxFrame(frame, access); });
    });
  }

  if (display_sink != nullptr) {
    display_sink->SetKeyboardCallback([this](std::span<const InputEvent> events) {
      if (virtio_kbd_transport_ == nullptr || virtio_kbd_backend_ == nullptr) {
        return;
      }
      virtio_kbd_transport_->WithLockedAccess(
          [&](VirtioTransportAccess& access) { virtio_kbd_backend_->PushEvents(events, access); });
    });

    display_sink->SetPointerCallback([this](std::span<const InputEvent> events) {
      if (virtio_tablet_transport_ == nullptr || virtio_tablet_backend_ == nullptr) {
        return;
      }
      virtio_tablet_transport_->WithLockedAccess([&](VirtioTransportAccess& access) {
        virtio_tablet_backend_->PushEvents(events, access);
      });
    });
  }
}

void VirtioBoardHost::Reset() {
  // Reset PCIe endpoints (clearing BARs, Command, INTx, MSI-X, and draining
  // async backends) and any MMIO VirtIO slots cleanly before the IRQ controller resets.
  if (pci_host_ != nullptr) {
    pci_host_->Reset();
  }

  for (auto& dev : virtio_mmio_slots_) {
    if (dev != nullptr) {
      dev->Reset();
    }
  }
}

bool VirtioBoardHost::HasInFlightAsyncIo() const noexcept {
  return io_pool_ != nullptr && io_pool_->HasInFlight();
}

void VirtioBoardHost::DrainAsyncIo() {
  for (VirtioTransport* transport : virtio_transports_) {
    if (transport != nullptr && transport->Backend() != nullptr) {
      transport->Backend()->DrainAsync();
    }
  }
}

void VirtioBoardHost::ShutdownAsyncIo() {
  Reset();
  if (io_pool_ != nullptr) {
    io_pool_->Shutdown();
  }
}

Result<std::unique_ptr<VirtioBoardHost>> VirtioBoardHost::Create(
    AddressSpace& bus, PlatformIrqController& irq_ctrl, const VirtioBoardTopology& topo,
    const PlatformBoardConfig& cfg, std::function<void(uint8_t)> tx_sink) {
  std::unique_ptr<VirtioBoardHost> host(
      new VirtioBoardHost(bus, irq_ctrl, topo, cfg.on_dma_code_page_write));

  // Shared bounded async I/O worker pool backing `VirtioBlkBackend` and
  // `VirtioFsBackend`. Passing `cfg.on_irq_wake` wakes WFI CPUs on completion.
  host->io_pool_ = std::make_unique<AsyncIoPool>(
      AsyncIoPool::DefaultWorkerCount(), AsyncIoPool::kDefaultMaxQueueDepth, cfg.on_irq_wake);

  // Single-domain PCIe ECAM host bridge with dynamic BAR routing across 32-bit
  // and 64-bit MMIO windows plus shared INTx and Requester-ID-aware MSI-X sinks.
  host->pci_host_ = std::make_unique<PciHostBridge>(
      topo.pcie_mmio32_base, topo.pcie_mmio32_size, topo.pcie_mmio64_base, topo.pcie_mmio64_size,
      [&irq_ctrl](uint32_t irq, bool level) { irq_ctrl.SetIrq(irq, level); }, topo.pcie_irq_base,
      std::function<void(uint64_t, uint32_t)>{}, topo.pcie_ecam_size);
  host->pci_host_->SetMsiWriteWithIdSink(
      [&irq_ctrl](uint64_t addr, uint32_t data, uint32_t requester_id) {
        irq_ctrl.WriteMsi(addr, data, requester_id);
      });

  // Register PCIe ECAM, MMIO32, and MMIO64 apertures into `bus`.
  const std::array<Status, 3> pci_statuses = {
      bus.RegisterMmio(topo.pcie_ecam_base, topo.pcie_ecam_size, host->pci_host_->EcamDevice()),
      bus.RegisterMmio(topo.pcie_mmio32_base, topo.pcie_mmio32_size,
                       host->pci_host_->Mmio32Device()),
      bus.RegisterMmio(topo.pcie_mmio64_base, topo.pcie_mmio64_size,
                       host->pci_host_->Mmio64Device()),
  };
  for (const Status& st : pci_statuses) {
    if (!st.IsOk()) {
      return st;
    }
  }

  // 1. Optional VirtIO-blk (`--drive`).
  if (!cfg.disk_path.empty()) {
    auto blk_backend = std::make_unique<VirtioBlkBackend>();
    if (!blk_backend->AttachImage(cfg.disk_path)) {
      return Status::Errorf(ErrorCode::IO_ERROR,
                            "VirtioBoardHost: failed to attach VirtIO disk image '{}'",
                            cfg.disk_path);
    }

    VirtioBlkBackend* const blk_raw = blk_backend.get();
    auto blk_res = host->AttachVirtioBackend(std::move(blk_backend), kSlotBlk);
    if (!blk_res.IsOk()) {
      return blk_res.GetStatus();
    }

    host->virtio_blk_backend_ = blk_raw;
    host->virtio_blk_transport_ = blk_res.Value();
    blk_raw->AttachAsyncIo(host->io_pool_.get(), blk_res.Value());
  }

  // 2. Optional VirtIO-RNG.
  if (cfg.enable_virtio_rng) {
    auto rng_res = host->AttachVirtioBackend(std::make_unique<VirtioRngBackend>(), kSlotRng);
    if (!rng_res.IsOk()) {
      return rng_res.GetStatus();
    }
  }

  // 3. Optional single-port VirtIO-console (`hvc0`).
  if (cfg.enable_virtio_console) {
    auto console_backend = std::make_unique<VirtioConsoleBackend>(std::move(tx_sink));
    VirtioConsoleBackend* const console_raw = console_backend.get();
    auto con_res = host->AttachVirtioBackend(std::move(console_backend), kSlotConsole);
    if (!con_res.IsOk()) {
      return con_res.GetStatus();
    }

    host->virtio_console_backend_ = console_raw;
    host->virtio_console_transport_ = con_res.Value();
  }

  // 4. Optional VirtIO-net (`--net`).
  if (cfg.net_backend != nullptr) {
    auto net_dev_backend = std::make_unique<VirtioNetBackend>(cfg.net_backend);
    VirtioNetBackend* const net_raw = net_dev_backend.get();
    auto net_res = host->AttachVirtioBackend(std::move(net_dev_backend), kSlotNet);
    if (!net_res.IsOk()) {
      return net_res.GetStatus();
    }

    host->virtio_net_backend_ = net_raw;
    host->virtio_net_transport_ = net_res.Value();
  }

  // 5. Optional VirtIO-GPU 2D + VirtIO-Input keyboard & absolute tablet (`--vnc`).
  if (cfg.display_sink != nullptr) {
    auto gpu_backend = std::make_unique<VirtioGpuBackend>(cfg.display_sink);
    VirtioGpuBackend* const gpu_raw = gpu_backend.get();
    auto gpu_res = host->AttachVirtioBackend(std::move(gpu_backend));
    if (!gpu_res.IsOk()) {
      return gpu_res.GetStatus();
    }
    host->virtio_gpu_backend_ = gpu_raw;
    host->virtio_gpu_transport_ = gpu_res.Value();

    auto kbd_backend = std::make_unique<VirtioInputBackend>(VirtioInputKind::KEYBOARD);
    VirtioInputBackend* const kbd_raw = kbd_backend.get();
    auto kbd_res = host->AttachVirtioBackend(std::move(kbd_backend));
    if (!kbd_res.IsOk()) {
      return kbd_res.GetStatus();
    }
    host->virtio_kbd_backend_ = kbd_raw;
    host->virtio_kbd_transport_ = kbd_res.Value();

    auto tablet_backend = std::make_unique<VirtioInputBackend>(VirtioInputKind::TABLET);
    VirtioInputBackend* const tablet_raw = tablet_backend.get();
    auto tablet_res = host->AttachVirtioBackend(std::move(tablet_backend));
    if (!tablet_res.IsOk()) {
      return tablet_res.GetStatus();
    }
    host->virtio_tablet_backend_ = tablet_raw;
    host->virtio_tablet_transport_ = tablet_res.Value();
  }

  // 6. Optional VirtIO-snd playback (`--audio`).
  if (cfg.audio_sink != nullptr) {
    auto snd_backend = std::make_unique<VirtioSndBackend>(cfg.audio_sink);
    VirtioSndBackend* const snd_raw = snd_backend.get();
    auto snd_res = host->AttachVirtioBackend(std::move(snd_backend));
    if (!snd_res.IsOk()) {
      return snd_res.GetStatus();
    }
    host->virtio_snd_backend_ = snd_raw;
    host->virtio_snd_transport_ = snd_res.Value();
    snd_raw->AttachTransport(snd_res.Value());
  }

  // 7. Validate & mount optional VirtIO-fs host shares (`--share`, optional PCI DAX).
  if (cfg.virtio_fs_queues > kVirtioFsMaxRequestQueues) {
    return Status::Errorf(
        ErrorCode::INVALID_ARGUMENT,
        "VirtioBoardHost: virtio_fs_queues must be 0 (auto) or in range 1..{} (got {})",
        kVirtioFsMaxRequestQueues, cfg.virtio_fs_queues);
  }
  if (cfg.virtio_fs_dax_mb != 0U &&
      (cfg.virtio_fs_dax_mb < kVirtioFsMinDaxMb || cfg.virtio_fs_dax_mb > kVirtioFsMaxDaxMb ||
       !std::has_single_bit(cfg.virtio_fs_dax_mb))) {
    return Status::Errorf(
        ErrorCode::INVALID_ARGUMENT,
        "VirtioBoardHost: virtio_fs_dax_mb must be 0 or a power of two in {}..{} MiB (got {})",
        kVirtioFsMinDaxMb, kVirtioFsMaxDaxMb, cfg.virtio_fs_dax_mb);
  }

  if (!cfg.shares.empty()) {
    const size_t max_shares = (topo.transport_mode == VirtioTransportMode::PCI)
                                  ? kMaxVirtioFsSharesPci
                                  : kMaxVirtioFsShares;
    if (const Status st = ValidateShareConfigs(cfg.shares, max_shares); !st.IsOk()) {
      return st;
    }

    const uint32_t num_request_queues = (cfg.virtio_fs_queues == 0U)
                                            ? std::clamp(cfg.num_cpus, 1U, kVirtioFsAutoMaxQueues)
                                            : cfg.virtio_fs_queues;
    const uint64_t dax_bytes =
        (topo.transport_mode == VirtioTransportMode::PCI && cfg.virtio_fs_dax_mb > 0U)
            ? (static_cast<uint64_t>(cfg.virtio_fs_dax_mb) << 20U)
            : 0ULL;
    if (dax_bytes > 0ULL &&
        static_cast<uint64_t>(cfg.shares.size()) * dax_bytes > topo.pcie_mmio64_size / 2ULL) {
      return Status::Errorf(
          ErrorCode::INVALID_ARGUMENT,
          "VirtioBoardHost: combined VirtIO-fs DAX BAR size ({} x {} MiB) exceeds PCIe MMIO64 "
          "budget",
          cfg.shares.size(), cfg.virtio_fs_dax_mb);
    }

    for (size_t i = 0U; i < cfg.shares.size(); ++i) {
      std::shared_ptr<DaxWindow> dax_window =
          (dax_bytes > 0ULL) ? std::make_shared<DaxWindow>(dax_bytes) : nullptr;
      auto srv_res = FuseServer::Create(cfg.shares[i], {}, std::move(dax_window));
      if (!srv_res.IsOk()) {
        return srv_res.GetStatus();
      }

      const uint32_t mmio_slot = kSlotFsBase + static_cast<uint32_t>(i);
      auto fs_backend =
          std::make_unique<VirtioFsBackend>(std::move(srv_res).Value(), num_request_queues);
      VirtioFsBackend* const fs_raw = fs_backend.get();
      auto fs_res = host->AttachVirtioBackend(std::move(fs_backend), mmio_slot);
      if (!fs_res.IsOk()) {
        return fs_res.GetStatus();
      }

      fs_raw->AttachAsyncIo(host->io_pool_.get(), fs_res.Value());
    }
  }

  return host;
}

}  // namespace prism
