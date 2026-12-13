// =============================================================================
// machine/boards/virt/virt_board.cpp — QEMU `virt` Board Assembly & Boot Image Loading
// =============================================================================

#include "machine/boards/virt/virt_board.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <span>
#include <utility>

#include "core/arch/riscv/csr.hpp"
#include "host/display/display_backend.hpp"
#include "host/fs/dax_window.hpp"
#include "host/io/io_event_loop.hpp"
#include "host/net/net_backend.hpp"
#include "hw/intc/aia_controller.hpp"
#include "hw/intc/plic.hpp"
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
#include "machine/arch/riscv/riscv_cpu.hpp"
#include "machine/boards/virt/virt_fdt.hpp"
#include "machine/boot/boot_loader.hpp"
#include "machine/boot/elf_loader.hpp"
#include "machine/host_console.hpp"

namespace prism {

static_assert(virt_map::kMaxHarts <= AddressSpace::kMaxHartBits,
              "virt_map::kMaxHarts exceeds AddressSpace per-hart code-page bit capacity");

namespace {

Result<size_t> ComputeDramBytes(size_t ram_mb) {
  if (ram_mb == 0U) {
    return Status::Error(ErrorCode::INVALID_ARGUMENT, "VirtBoard: ram_mb must be greater than 0");
  }

  constexpr size_t kBytesPerMb = 1024ULL * 1024ULL;
  if (ram_mb > std::numeric_limits<size_t>::max() / kBytesPerMb) {
    return Status::Error(ErrorCode::OVERFLOW_ERROR,
                         "VirtBoard: ram_mb overflows host address space");
  }

  return ram_mb * kBytesPerMb;
}

std::unique_ptr<PlatformIrqController> MakeIrqController(virt_map::AiaMode mode,
                                                         uint32_t num_harts) {
  if (mode == virt_map::AiaMode::NONE) {
    return std::make_unique<Plic>(num_harts, std::function<void()>{}, virt_map::kPlicNumSources);
  }
  return std::make_unique<AiaController>(mode, num_harts);
}

}  // namespace

VirtBoard::VirtBoard(AddressSpace bus, const PlatformBoardConfig& cfg, IsaConfig isa)
    : bus_(std::move(bus)),
      clint_(cfg.num_cpus),
      irq_ctrl_(MakeIrqController(cfg.aia_mode, cfg.num_cpus)),
      sifive_test_(cfg.on_poweroff, cfg.on_reset),
      rtc_(*irq_ctrl_, virt_map::kGoldfishRtcIrq),
      uart_(*irq_ctrl_, virt_map::kUartIrq),
      on_dma_code_page_write_(cfg.on_dma_code_page_write),
      virtio_transport_(cfg.virtio_transport),
      aia_mode_(cfg.aia_mode),
      num_harts_(cfg.num_cpus),
      isa_(std::move(isa)),
      bios_path_(cfg.bios_path),
      kernel_path_(cfg.kernel_path),
      initrd_path_(cfg.initrd_path),
      cmdline_(cfg.cmdline),
      dtb_dump_path_(cfg.dtb_dump_path) {}

// Defined out-of-line so `std::unique_ptr<AsyncIoPool>`,
// `std::unique_ptr<PciHostBridge>`, and `std::unique_ptr<VirtioMmioDevice>`
// destroy complete types in reverse member declaration order (all VirtIO
// transports drain before `io_pool_` joins workers).
VirtBoard::~VirtBoard() = default;

virt_map::PcieHostFdtDesc VirtBoard::PcieHostDesc() const noexcept {
  return virt_map::PcieHostFdtDesc{
      .ecam_base = virt_map::kPcieEcamBase,
      .ecam_size = virt_map::kPcieEcamSize,
      .mmio32_base = pci_host_->Mmio32Base(),
      .mmio32_size = pci_host_->Mmio32Size(),
      .mmio64_base = pci_host_->Mmio64Base(),
      .mmio64_size = pci_host_->Mmio64Size(),
      .irq_base = pci_host_->IrqBase(),
  };
}

Result<VirtioTransport*> VirtBoard::AttachVirtioMmioSlot(
    uint32_t slot, std::unique_ptr<VirtioDeviceBackend> backend) {
  if (slot >= virt_map::kVirtioSlotCount) {
    return Status::Errorf(ErrorCode::INVALID_ARGUMENT,
                          "VirtBoard: VirtIO slot {} out of range (0..{})", slot,
                          virt_map::kVirtioSlotCount - 1U);
  }
  if (backend == nullptr) {
    return Status::Error(ErrorCode::INVALID_ARGUMENT, "VirtBoard: VirtIO backend must not be null");
  }
  if (virtio_mmio_slots_[slot] != nullptr) {
    return Status::Errorf(ErrorCode::INVALID_ARGUMENT, "VirtBoard: VirtIO slot {} already occupied",
                          slot);
  }

  const virt_map::VirtioMmioSlotDesc desc = virt_map::MakeVirtioSlotDesc(slot);
  auto dev = std::make_unique<VirtioMmioDevice>(bus_, *irq_ctrl_, desc.irq, std::move(backend),
                                                on_dma_code_page_write_);
  const Status st = bus_.RegisterMmio(desc.base, desc.size, dev.get());
  if (!st.IsOk()) {
    return st;
  }

  VirtioTransport* const transport = &dev->Transport();
  virtio_mmio_slots_[slot] = std::move(dev);
  virtio_transports_.push_back(transport);
  return transport;
}

Status VirtBoard::AttachVirtioDevice(uint32_t slot, std::unique_ptr<VirtioDeviceBackend> backend) {
  auto res = AttachVirtioMmioSlot(slot, std::move(backend));
  return res.IsOk() ? Status::Ok() : res.GetStatus();
}

Result<VirtioTransport*> VirtBoard::AttachVirtioBackend(
    std::unique_ptr<VirtioDeviceBackend> backend, std::optional<uint32_t> mmio_slot) {
  if (backend == nullptr) {
    return Status::Error(ErrorCode::INVALID_ARGUMENT, "VirtBoard: VirtIO backend must not be null");
  }

  if (virtio_transport_ == virt_map::VirtioTransportMode::PCI) {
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

  uint32_t target_slot = virt_map::kVirtioSlotCount;
  if (mmio_slot.has_value()) {
    target_slot = *mmio_slot;
  } else {
    for (uint32_t s = 0U; s < virt_map::kVirtioSlotCount; ++s) {
      if (virtio_mmio_slots_[s] == nullptr) {
        target_slot = s;
        break;
      }
    }
  }

  return AttachVirtioMmioSlot(target_slot, std::move(backend));
}

std::vector<virt_map::VirtioMmioSlotDesc> VirtBoard::ActiveVirtioSlots() const {
  std::vector<virt_map::VirtioMmioSlotDesc> active;
  for (uint32_t slot = 0U; slot < virt_map::kVirtioSlotCount; ++slot) {
    if (virtio_mmio_slots_[slot] != nullptr && virtio_mmio_slots_[slot]->DeviceId() != 0U) {
      active.push_back(virt_map::MakeVirtioSlotDesc(slot));
    }
  }
  return active;
}

void VirtBoard::ResetDevices() {
  // Reset PCIe endpoints (clearing BARs, Command, INTx, and draining async
  // backends) and any MMIO VirtIO slots first so every device lowers its PLIC
  // lines cleanly before the PLIC and CLINT reset.
  if (pci_host_ != nullptr) {
    pci_host_->Reset();
  }

  for (auto& dev : virtio_mmio_slots_) {
    if (dev != nullptr) {
      dev->Reset();
    }
  }

  rtc_.Reset();
  uart_.Reset();
  sifive_test_.Reset();
  irq_ctrl_->Reset();
  clint_.Reset();
}

bool VirtBoard::HasInFlightAsyncIo() const noexcept {
  return io_pool_ != nullptr && io_pool_->HasInFlight();
}

void VirtBoard::DrainAsyncIo() {
  for (VirtioTransport* transport : virtio_transports_) {
    if (transport != nullptr && transport->Backend() != nullptr) {
      transport->Backend()->DrainAsync();
    }
  }
}

void VirtBoard::ShutdownAsyncIo() {
  ResetDevices();
  if (io_pool_ != nullptr) {
    io_pool_->Shutdown();
  }
}

Status VirtBoard::LoadConfiguredBootImages() {
  boot_info_ = VirtBootInfo{};

  // Load guest boot images when a kernel path is provided (standalone unit tests
  // may construct a blank board with `kernel_path_.empty()`).
  if (kernel_path_.empty()) {
    return Status::Ok();
  }

  if (bios_path_.empty()) {
    auto loaded_res = LoadElf64(kernel_path_, bus_);
    if (!loaded_res.IsOk()) {
      return loaded_res.GetStatus();
    }

    const LoadedElf& loaded = loaded_res.Value();
    boot_info_.entry_pc = loaded.entry_pc;
    boot_info_.tohost_addr = loaded.tohost_addr;
    return Status::Ok();
  }

  const std::string effective_cmdline = cmdline_.empty() ? "console=ttyS0 earlycon=sbi" : cmdline_;
  const std::vector<virt_map::VirtioMmioSlotDesc> active_slots = ActiveVirtioSlots();
  const virt_map::PcieHostFdtDesc pcie_host_desc = PcieHostDesc();

  BootLoadRequest boot_req{};
  boot_req.bios_path = bios_path_;
  boot_req.kernel_path = kernel_path_;
  boot_req.initrd_path = initrd_path_;
  boot_req.dtb_dump_path = dtb_dump_path_;
  boot_req.boot_hart = kFwDynamicBootHartAny;
  boot_req.build_fdt = [this, effective_cmdline, active_slots, pcie_host_desc](
                           uint64_t dram_base, uint64_t dram_size,
                           std::optional<std::pair<uint64_t, uint64_t>> initrd_range) {
    VirtFdtConfig fdt_cfg{};
    fdt_cfg.dram_base = dram_base;
    fdt_cfg.dram_size = dram_size;
    fdt_cfg.num_harts = num_harts_;
    fdt_cfg.isa = isa_;
    fdt_cfg.aia_mode = aia_mode_;
    fdt_cfg.bootargs = effective_cmdline;
    fdt_cfg.initrd_range = initrd_range;
    fdt_cfg.virtio_mmio_slots = active_slots;
    fdt_cfg.pcie_host = pcie_host_desc;
    return BuildVirtFdt(fdt_cfg);
  };

  auto boot_res = LoadFirmwareBootImages(boot_req, bus_);
  if (!boot_res.IsOk()) {
    return boot_res.GetStatus();
  }

  boot_info_.entry_pc = boot_res.Value().entry_pc;
  boot_info_.dtb_addr = boot_res.Value().dtb_addr;
  boot_info_.fw_dynamic_info_addr = boot_res.Value().fw_dynamic_info_addr;

  // Drive CLINT `mtime` from the real host monotonic clock at 10 MHz to match
  // DTB `timebase-frequency`, preventing timer-interrupt storms and spurious
  // RCU stalls in Linux under fast JIT execution.
  clint_.EnableWallClock(virt_map::kTimebaseHz);
  return Status::Ok();
}

Status VirtBoard::ReloadBootImages() {
  bus_.ClearDram();
  return LoadConfiguredBootImages();
}

Result<std::unique_ptr<VirtBoard>> VirtBoard::Create(const PlatformBoardConfig& cfg) {
  if (cfg.num_cpus == 0U || cfg.num_cpus > virt_map::kMaxHarts) {
    return Status::Errorf(ErrorCode::INVALID_ARGUMENT,
                          "VirtBoard: num_cpus must be in range 1..{} (got {})",
                          virt_map::kMaxHarts, cfg.num_cpus);
  }

  const std::string_view isa_text =
      cfg.isa_str.empty() ? kDefaultRiscv64Isa : std::string_view(cfg.isa_str);
  auto isa_res = IsaConfig::Parse(isa_text);
  if (!isa_res.IsOk()) {
    return isa_res.GetStatus();
  }
  if (isa_res.Value().UnimplementedMask() != 0ULL) {
    return Status::Errorf(ErrorCode::INVALID_ARGUMENT,
                          "VirtBoard: unimplemented RV64 ISA extension(s) requested: {}",
                          isa_res.Value().FormatUnimplemented());
  }
  IsaConfig isa = isa_res.Value();
  if (cfg.aia_mode == AiaMode::APLIC_IMSIC) {
    // Matching QEMU `-M virt,aia=aplic-imsic`, enabling IMSIC automatically
    // activates `Smaia` and `Ssaia` CPU CSR extensions in both CSRs and DTB.
    isa.Enable(IsaExt::SMAIA);
    isa.Enable(IsaExt::SSAIA);
  }

  auto dram_bytes_res = ComputeDramBytes(cfg.ram_mb);
  if (!dram_bytes_res.IsOk()) {
    return dram_bytes_res.GetStatus();
  }
  const size_t dram_bytes = dram_bytes_res.Value();

  auto bus_res = AddressSpace::Create(virt_map::kDramBase, dram_bytes);
  if (!bus_res.IsOk()) {
    return bus_res.GetStatus();
  }

  std::unique_ptr<VirtBoard> board(new VirtBoard(std::move(bus_res).Value(), cfg, std::move(isa)));

  // Wire multi-hart WFI wakeup callbacks on CLINT IPIs and external IRQs when requested.
  if (cfg.on_irq_wake) {
    board->clint_.SetIpiWakeCallback([cb = cfg.on_irq_wake](uint32_t /*target_hart*/) { cb(); });
    board->irq_ctrl_->SetIrqWakeCallback(cfg.on_irq_wake);
  }

  // Create the shared bounded async I/O worker pool backing `VirtioBlkBackend`
  // and `VirtioFsBackend`. Passing `cfg.on_irq_wake` ensures a headless hart
  // parked in `WFI` re-evaluates its halt state when the last task drains.
  board->io_pool_ = std::make_unique<AsyncIoPool>(
      AsyncIoPool::DefaultWorkerCount(), AsyncIoPool::kDefaultMaxQueueDepth, cfg.on_irq_wake);

  // Create the QEMU `virt`-compatible PCIe ECAM host bridge with dynamic BAR
  // routing across 32-bit (`0x4000_0000`) and 64-bit (`0x4_0000_0000+`) windows,
  // plus both legacy INTx and posted MSI-X sinks routed into `irq_ctrl_`.
  const uint64_t mmio64_base =
      virt_map::ComputePcieMmio64Base(virt_map::kDramBase, static_cast<uint64_t>(dram_bytes));
  board->pci_host_ = std::make_unique<PciHostBridge>(
      virt_map::kPcieMmio32Base, virt_map::kPcieMmio32Size, mmio64_base, virt_map::kPcieMmio64Size,
      [ctrl = board->irq_ctrl_.get()](uint32_t irq, bool level) { ctrl->SetIrq(irq, level); },
      virt_map::kPcieIrqBase,
      [ctrl = board->irq_ctrl_.get()](uint64_t addr, uint32_t data) {
        ctrl->WriteMsi(addr, data);
      });

  // Register every core QEMU `virt` MMIO peripheral, active IRQ controller
  // apertures (PLIC or M/S APLIC + optional M/S IMSIC), and PCIe windows.
  const std::array<Status, 8> mmio_statuses = {
      board->bus_.RegisterMmio(virt_map::kSifiveTestBase, virt_map::kSifiveTestSize,
                               &board->sifive_test_),
      board->bus_.RegisterMmio(virt_map::kGoldfishRtcBase, virt_map::kGoldfishRtcSize,
                               &board->rtc_),
      board->bus_.RegisterMmio(virt_map::kClintBase, virt_map::kClintSize, &board->clint_),
      board->irq_ctrl_->RegisterMmio(board->bus_),
      board->bus_.RegisterMmio(virt_map::kUartBase, virt_map::kUartSize, &board->uart_),
      board->bus_.RegisterMmio(virt_map::kPcieEcamBase, virt_map::kPcieEcamSize,
                               board->pci_host_->EcamDevice()),
      board->bus_.RegisterMmio(virt_map::kPcieMmio32Base, virt_map::kPcieMmio32Size,
                               board->pci_host_->Mmio32Device()),
      board->bus_.RegisterMmio(mmio64_base, virt_map::kPcieMmio64Size,
                               board->pci_host_->Mmio64Device()),
  };
  for (const Status& st : mmio_statuses) {
    if (!st.IsOk()) {
      return st;
    }
  }

  // Mount primary block device ONLY when a disk image is provided (matching
  // QEMU `virt` uniformly across both `PCI` and `MMIO` transports).
  if (!cfg.disk_path.empty()) {
    auto blk_backend = std::make_unique<VirtioBlkBackend>();
    if (!blk_backend->AttachImage(cfg.disk_path)) {
      return Status::Errorf(ErrorCode::IO_ERROR,
                            "VirtBoard: failed to attach VirtIO disk image '{}'", cfg.disk_path);
    }

    VirtioBlkBackend* const blk_raw = blk_backend.get();
    auto blk_res = board->AttachVirtioBackend(std::move(blk_backend), virt_map::kVirtioBlkSlot);
    if (!blk_res.IsOk()) {
      return blk_res.GetStatus();
    }

    board->virtio_blk_backend_ = blk_raw;
    board->virtio_blk_transport_ = blk_res.Value();
    blk_raw->AttachAsyncIo(board->io_pool_.get(), blk_res.Value());
  }

  // Optionally install VirtIO-RNG.
  if (cfg.enable_virtio_rng) {
    auto rng_res =
        board->AttachVirtioBackend(std::make_unique<VirtioRngBackend>(), virt_map::kVirtioRngSlot);
    if (!rng_res.IsOk()) {
      return rng_res.GetStatus();
    }
  }

  const std::function<void(uint8_t)> tx_sink =
      cfg.uart_tx_callback ? cfg.uart_tx_callback
                           : std::function<void(uint8_t)>(&HostConsole::WriteStdoutByte);
  board->uart_.SetTxCallback(tx_sink);

  // Optionally install single-port VirtIO-console.
  if (cfg.enable_virtio_console) {
    auto console_backend = std::make_unique<VirtioConsoleBackend>(tx_sink);
    VirtioConsoleBackend* const console_raw = console_backend.get();
    auto con_res =
        board->AttachVirtioBackend(std::move(console_backend), virt_map::kVirtioConsoleSlot);
    if (!con_res.IsOk()) {
      return con_res.GetStatus();
    }

    board->virtio_console_backend_ = console_raw;
    board->virtio_console_transport_ = con_res.Value();
  }

  // Optionally install VirtIO-net.
  if (cfg.net_backend != nullptr) {
    auto net_dev_backend = std::make_unique<VirtioNetBackend>(cfg.net_backend);
    VirtioNetBackend* const net_raw = net_dev_backend.get();
    auto net_res = board->AttachVirtioBackend(std::move(net_dev_backend), virt_map::kVirtioNetSlot);
    if (!net_res.IsOk()) {
      return net_res.GetStatus();
    }

    board->virtio_net_backend_ = net_raw;
    board->virtio_net_transport_ = net_res.Value();
  }

  // Optionally install VirtIO-GPU 2D + VirtIO-Input (keyboard & absolute tablet)
  // when a host `DisplaySink` (e.g. `VncServer`) is provided.
  if (cfg.display_sink != nullptr) {
    auto gpu_backend = std::make_unique<VirtioGpuBackend>(cfg.display_sink);
    VirtioGpuBackend* const gpu_raw = gpu_backend.get();
    auto gpu_res = board->AttachVirtioBackend(std::move(gpu_backend));
    if (!gpu_res.IsOk()) {
      return gpu_res.GetStatus();
    }
    board->virtio_gpu_backend_ = gpu_raw;
    board->virtio_gpu_transport_ = gpu_res.Value();

    auto kbd_backend = std::make_unique<VirtioInputBackend>(VirtioInputKind::KEYBOARD);
    VirtioInputBackend* const kbd_raw = kbd_backend.get();
    auto kbd_res = board->AttachVirtioBackend(std::move(kbd_backend));
    if (!kbd_res.IsOk()) {
      return kbd_res.GetStatus();
    }
    board->virtio_kbd_backend_ = kbd_raw;
    board->virtio_kbd_transport_ = kbd_res.Value();

    auto tablet_backend = std::make_unique<VirtioInputBackend>(VirtioInputKind::TABLET);
    VirtioInputBackend* const tablet_raw = tablet_backend.get();
    auto tablet_res = board->AttachVirtioBackend(std::move(tablet_backend));
    if (!tablet_res.IsOk()) {
      return tablet_res.GetStatus();
    }
    board->virtio_tablet_backend_ = tablet_raw;
    board->virtio_tablet_transport_ = tablet_res.Value();
  }

  // Optionally install VirtIO-snd playback device when a host `AudioSink`
  // (e.g. `HostAudioBackend`) is provided.
  if (cfg.audio_sink != nullptr) {
    auto snd_backend = std::make_unique<VirtioSndBackend>(cfg.audio_sink);
    VirtioSndBackend* const snd_raw = snd_backend.get();
    auto snd_res = board->AttachVirtioBackend(std::move(snd_backend));
    if (!snd_res.IsOk()) {
      return snd_res.GetStatus();
    }
    board->virtio_snd_backend_ = snd_raw;
    board->virtio_snd_transport_ = snd_res.Value();
    snd_raw->AttachTransport(snd_res.Value());
  }

  if (cfg.virtio_fs_queues > kVirtioFsMaxRequestQueues) {
    return Status::Errorf(ErrorCode::INVALID_ARGUMENT,
                          "VirtBoard: virtio_fs_queues must be 0 (auto) or in range 1..{} (got {})",
                          kVirtioFsMaxRequestQueues, cfg.virtio_fs_queues);
  }
  if (cfg.virtio_fs_dax_mb != 0U &&
      (cfg.virtio_fs_dax_mb < kVirtioFsMinDaxMb || cfg.virtio_fs_dax_mb > kVirtioFsMaxDaxMb ||
       !std::has_single_bit(cfg.virtio_fs_dax_mb))) {
    return Status::Errorf(
        ErrorCode::INVALID_ARGUMENT,
        "VirtBoard: virtio_fs_dax_mb must be 0 or a power of two in {}..{} MiB (got {})",
        kVirtioFsMinDaxMb, kVirtioFsMaxDaxMb, cfg.virtio_fs_dax_mb);
  }

  // Optionally install VirtIO-fs host shares (up to 16 over PCI, 4 over MMIO).
  if (!cfg.shares.empty()) {
    const size_t max_shares = (cfg.virtio_transport == virt_map::VirtioTransportMode::PCI)
                                  ? kMaxVirtioFsSharesPci
                                  : kMaxVirtioFsShares;
    if (const Status st = ValidateShareConfigs(cfg.shares, max_shares); !st.IsOk()) {
      return st;
    }

    const uint32_t num_request_queues = (cfg.virtio_fs_queues == 0U)
                                            ? std::clamp(cfg.num_cpus, 1U, kVirtioFsAutoMaxQueues)
                                            : cfg.virtio_fs_queues;
    const uint64_t dax_bytes =
        (cfg.virtio_transport == virt_map::VirtioTransportMode::PCI && cfg.virtio_fs_dax_mb > 0U)
            ? (static_cast<uint64_t>(cfg.virtio_fs_dax_mb) << 20U)
            : 0ULL;
    if (dax_bytes > 0ULL &&
        static_cast<uint64_t>(cfg.shares.size()) * dax_bytes > virt_map::kPcieMmio64Size / 2ULL) {
      return Status::Errorf(
          ErrorCode::INVALID_ARGUMENT,
          "VirtBoard: combined VirtIO-fs DAX BAR size ({} x {} MiB) exceeds PCIe MMIO64 budget",
          cfg.shares.size(), cfg.virtio_fs_dax_mb);
    }

    for (size_t i = 0U; i < cfg.shares.size(); ++i) {
      std::shared_ptr<DaxWindow> dax_window =
          (dax_bytes > 0ULL) ? std::make_shared<DaxWindow>(dax_bytes) : nullptr;
      auto srv_res = FuseServer::Create(cfg.shares[i], {}, std::move(dax_window));
      if (!srv_res.IsOk()) {
        return srv_res.GetStatus();
      }

      const uint32_t mmio_slot = virt_map::kVirtioFsSlotBase + static_cast<uint32_t>(i);
      auto fs_backend =
          std::make_unique<VirtioFsBackend>(std::move(srv_res).Value(), num_request_queues);
      VirtioFsBackend* const fs_raw = fs_backend.get();
      auto fs_res = board->AttachVirtioBackend(std::move(fs_backend), mmio_slot);
      if (!fs_res.IsOk()) {
        return fs_res.GetStatus();
      }

      fs_raw->AttachAsyncIo(board->io_pool_.get(), fs_res.Value());
    }
  }

  if (const Status load_st = board->LoadConfiguredBootImages(); !load_st.IsOk()) {
    return load_st;
  }

  return board;
}

void VirtBoard::AttachEventLoop(IoEventLoop& loop) {
  rtc_.SetAlarmScheduler(
      [&loop](uint64_t delay_ms, std::function<void()> on_fire) -> uint64_t {
        return static_cast<uint64_t>(loop.AddTimer(std::chrono::milliseconds(delay_ms),
                                                   /*repeating=*/false, std::move(on_fire)));
      },
      [&loop](uint64_t timer_id) { loop.RemoveTimer(static_cast<TimerId>(timer_id)); });
}

void VirtBoard::DetachEventLoop() {
  rtc_.SetAlarmScheduler({}, {});
}

void VirtBoard::BindHostBackends(NetBackend* net_backend, DisplaySink* display_sink) {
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

std::unique_ptr<ArchCpu> VirtBoard::CreateArchCpu(uint32_t cpu_id, SoftTlb& tlb,
                                                  std::function<void(uint64_t)> on_code_page_write,
                                                  bool smp_mode) {
  return std::make_unique<RiscvCpu>(
      isa_, bus_, tlb, std::move(on_code_page_write), smp_mode, [this]() { return clint_.Mtime(); },
      irq_ctrl_->HartImsicTarget(cpu_id));
}

void VirtBoard::SyncCpuIrqLines(uint32_t cpu_id, ArchCpu& arch_cpu) const noexcept {
  if (arch_cpu.Arch() != GuestArch::RISCV64) {
    return;
  }
  SyncHartIrqLines(cpu_id, static_cast<RiscvCpu&>(arch_cpu).Csrs());
}

bool VirtBoard::HasPendingWfiIrq(uint32_t cpu_id, uint64_t wake_mask,
                                 uint64_t cpu_timer_deadline) const noexcept {
  if ((wake_mask & kRiscvWfiWakeMsip) != 0ULL && clint_.MsipPending(cpu_id)) {
    return true;
  }
  if ((wake_mask & kRiscvWfiWakeMtip) != 0ULL && clint_.MtipPending(cpu_id)) {
    return true;
  }
  if ((wake_mask & kRiscvWfiWakeMeip) != 0ULL && irq_ctrl_->MeipPending(cpu_id)) {
    return true;
  }
  if ((wake_mask & kRiscvWfiWakeSeip) != 0ULL && irq_ctrl_->SeipPending(cpu_id)) {
    return true;
  }
  if (cpu_timer_deadline != std::numeric_limits<uint64_t>::max() &&
      clint_.Mtime() >= cpu_timer_deadline) {
    return true;
  }
  return false;
}

void VirtBoard::SyncHartIrqLines(uint32_t hart_id, CsrBank& csrs) const noexcept {
  csrs.SetIrqBits(csr::kIrqMtip, clint_.MtipPending(hart_id));
  csrs.SetIrqBits(csr::kIrqMsip, clint_.MsipPending(hart_id));
  csrs.SetIrqBits(csr::kIrqMeip, irq_ctrl_->MeipPending(hart_id));
  csrs.SetIrqBits(csr::kIrqSeip, irq_ctrl_->SeipPending(hart_id));
}

}  // namespace prism
