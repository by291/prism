// =============================================================================
// machine/boards/virt/virt_board.cpp — QEMU `virt` Board Assembly & Boot Image Loading
// =============================================================================

#include "machine/boards/virt/virt_board.hpp"

#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <utility>
#include <vector>

#include "core/arch/riscv/csr.hpp"
#include "host/io/io_event_loop.hpp"
#include "hw/intc/aia_controller.hpp"
#include "hw/intc/plic.hpp"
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

std::unique_ptr<RiscvIrqController> MakeIrqController(virt_map::AiaMode mode, uint32_t num_harts) {
  if (mode == virt_map::AiaMode::NONE) {
    return std::make_unique<Plic>(num_harts, std::function<void()>{}, virt_map::kPlicNumSources);
  }
  return std::make_unique<AiaController>(mode == virt_map::AiaMode::APLIC_IMSIC, num_harts);
}

}  // namespace

VirtBoard::VirtBoard(AddressSpace bus, const PlatformBoardConfig& cfg, IsaConfig isa)
    : bus_(std::move(bus)),
      clint_(cfg.num_cpus),
      irq_ctrl_(MakeIrqController(cfg.aia_mode, cfg.num_cpus)),
      sifive_test_(cfg.on_poweroff, cfg.on_reset),
      rtc_(*irq_ctrl_, virt_map::kGoldfishRtcIrq),
      uart_(*irq_ctrl_, virt_map::kUartIrq),
      aia_mode_(cfg.aia_mode),
      num_harts_(cfg.num_cpus),
      isa_(std::move(isa)),
      bios_path_(cfg.bios_path),
      kernel_path_(cfg.kernel_path),
      initrd_path_(cfg.initrd_path),
      cmdline_(cfg.cmdline),
      dtb_dump_path_(cfg.dtb_dump_path) {}

VirtBoard::~VirtBoard() = default;

const BoardDescriptor& VirtBoard::Descriptor() noexcept {
  static constexpr std::array<MachineConfig::ExecMode, 2> kExecModes{
      MachineConfig::ExecMode::JIT,
      MachineConfig::ExecMode::IR_INTERP,
  };
  static constexpr std::array<VirtioTransportMode, 2> kVirtioTransports{
      VirtioTransportMode::PCI,
      VirtioTransportMode::MMIO,
  };
  static const BoardDescriptor kDesc{
      .arch = GuestArch::RISCV64,
      .kind = BoardKind::VIRT,
      .name = "virt",
      .min_cpus = 1U,
      .max_cpus = kMaxCpus,
      .default_cpus = 1U,
      .exec_modes = kExecModes,
      .virtio_transports = kVirtioTransports,
      .validate_fn = &VirtBoard::ValidateConfig,
      .create_fn = [](const PlatformBoardConfig& cfg) -> Result<std::unique_ptr<PlatformBoard>> {
        auto res = VirtBoard::Create(cfg);
        if (!res.IsOk()) {
          return res.GetStatus();
        }
        return std::unique_ptr<PlatformBoard>(std::move(res).Value());
      },
  };
  return kDesc;
}

Status VirtBoard::ValidateConfig(const MachineConfig& cfg) {
  return ValidateRiscvIsaProfile(cfg.platform.isa_str);
}

virt_map::PcieHostFdtDesc VirtBoard::PcieHostDesc() const noexcept {
  const ::prism::PcieHostDesc desc = virtio_host_->PcieDesc();
  return virt_map::PcieHostFdtDesc{
      .ecam_base = desc.ecam_base,
      .ecam_size = desc.ecam_size,
      .mmio32_base = desc.mmio32_base,
      .mmio32_size = desc.mmio32_size,
      .mmio64_base = desc.mmio64_base,
      .mmio64_size = desc.mmio64_size,
      .irq_base = desc.irq_base,
  };
}

Status VirtBoard::AttachVirtioDevice(uint32_t slot, std::unique_ptr<VirtioDeviceBackend> backend) {
  auto res = virtio_host_->AttachVirtioMmioSlot(slot, std::move(backend));
  return res.IsOk() ? Status::Ok() : res.GetStatus();
}

Result<VirtioTransport*> VirtBoard::AttachVirtioBackend(
    std::unique_ptr<VirtioDeviceBackend> backend, std::optional<uint32_t> mmio_slot) {
  return virtio_host_->AttachVirtioBackend(std::move(backend), mmio_slot);
}

std::vector<virt_map::VirtioMmioSlotDesc> VirtBoard::ActiveVirtioSlots() const {
  std::vector<virt_map::VirtioMmioSlotDesc> active;
  for (const VirtioMmioSlotDesc& slot : virtio_host_->ActiveVirtioSlots()) {
    active.push_back(virt_map::VirtioMmioSlotDesc{
        .slot = slot.slot,
        .base = slot.base,
        .size = slot.size,
        .irq = slot.irq,
    });
  }
  return active;
}

void VirtBoard::ResetDevices() {
  // Reset PCIe endpoints and MMIO VirtIO slots first so every device lowers its
  // IRQ lines cleanly before the IRQ controller and CLINT reset.
  if (virtio_host_ != nullptr) {
    virtio_host_->Reset();
  }

  rtc_.Reset();
  uart_.Reset();
  sifive_test_.Reset();
  irq_ctrl_->Reset();
  clint_.Reset();
}

bool VirtBoard::HasInFlightAsyncIo() const noexcept {
  return virtio_host_ != nullptr && virtio_host_->HasInFlightAsyncIo();
}

void VirtBoard::DrainAsyncIo() {
  if (virtio_host_ != nullptr) {
    virtio_host_->DrainAsyncIo();
  }
}

void VirtBoard::ShutdownAsyncIo() {
  ResetDevices();
  if (virtio_host_ != nullptr) {
    virtio_host_->ShutdownAsyncIo();
  }
}

Status VirtBoard::LoadConfiguredBootImages() {
  boot_info_ = VirtBootInfo{};

  // Standalone unit tests may construct a blank board with `kernel_path_.empty()`.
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

bool VirtBoard::PollHostExit(bool enable_htif, int& exit_code_out) const noexcept {
  return enable_htif && PollRiscvHtifTohost(bus_, boot_info_.tohost_addr, exit_code_out);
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

  auto dram_bytes_res =
      ComputeDramBytes(cfg.ram_mb, std::numeric_limits<uint64_t>::max(), "VirtBoard");
  if (!dram_bytes_res.IsOk()) {
    return dram_bytes_res.GetStatus();
  }
  const size_t dram_bytes = dram_bytes_res.Value();

  auto bus_res = AddressSpace::Create(virt_map::kDramBase, dram_bytes);
  if (!bus_res.IsOk()) {
    return bus_res.GetStatus();
  }

  std::unique_ptr<VirtBoard> board(new VirtBoard(std::move(bus_res).Value(), cfg, std::move(isa)));

  // Wire multi-hart WFI wakeup callbacks on CLINT IPIs and external IRQs.
  if (cfg.on_irq_wake) {
    board->clint_.SetIpiWakeCallback([cb = cfg.on_irq_wake](uint32_t /*target_hart*/) { cb(); });
    board->irq_ctrl_->SetIrqWakeCallback(cfg.on_irq_wake);
  }

  // Register core RV64 QEMU `virt` MMIO peripherals and interrupt controller.
  const std::array<Status, 5> core_statuses = {
      board->bus_.RegisterMmio(virt_map::kSifiveTestBase, virt_map::kSifiveTestSize,
                               &board->sifive_test_),
      board->bus_.RegisterMmio(virt_map::kGoldfishRtcBase, virt_map::kGoldfishRtcSize,
                               &board->rtc_),
      board->bus_.RegisterMmio(virt_map::kClintBase, virt_map::kClintSize, &board->clint_),
      board->irq_ctrl_->RegisterMmio(board->bus_),
      board->bus_.RegisterMmio(virt_map::kUartBase, virt_map::kUartSize, &board->uart_),
  };
  for (const Status& st : core_statuses) {
    if (!st.IsOk()) {
      return st;
    }
  }

  const std::function<void(uint8_t)> tx_sink =
      cfg.uart_tx_callback ? cfg.uart_tx_callback
                           : std::function<void(uint8_t)>(&HostConsole::WriteStdoutByte);
  board->uart_.SetTxCallback(tx_sink);

  // Assemble the shared PCIe ECAM + VirtIO 1.2 subsystem for RV64 `virt`.
  const VirtioBoardTopology virtio_topo{
      .pcie_ecam_base = virt_map::kPcieEcamBase,
      .pcie_ecam_size = virt_map::kPcieEcamSize,
      .pcie_mmio32_base = virt_map::kPcieMmio32Base,
      .pcie_mmio32_size = virt_map::kPcieMmio32Size,
      .pcie_mmio64_base =
          virt_map::ComputePcieMmio64Base(virt_map::kDramBase, static_cast<uint64_t>(dram_bytes)),
      .pcie_mmio64_size = virt_map::kPcieMmio64Size,
      .pcie_irq_base = virt_map::kPcieIrqBase,
      .virtio_mmio_base = virt_map::kVirtioMmioBase,
      .virtio_mmio_stride = virt_map::kVirtioMmioStride,
      .virtio_mmio_irq_base = virt_map::kVirtioIrqBase,
      .virtio_mmio_slot_count = virt_map::kVirtioSlotCount,
      .transport_mode = cfg.virtio_transport,
  };
  auto virtio_res =
      VirtioBoardHost::Create(board->bus_, *board->irq_ctrl_, virtio_topo, cfg, tx_sink);
  if (!virtio_res.IsOk()) {
    return virtio_res.GetStatus();
  }
  board->virtio_host_ = std::move(virtio_res).Value();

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
  if (virtio_host_ != nullptr) {
    virtio_host_->BindHostBackends(net_backend, display_sink);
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
