// =============================================================================
// machine/boards/sifive_u/sifive_u_board.cpp — SiFive HiFive Unleashed (FU540-C000) Platform
// =============================================================================

#include "machine/boards/sifive_u/sifive_u_board.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <utility>

#include "core/arch/riscv/csr.hpp"
#include "host/net/net_backend.hpp"
#include "machine/arch/riscv/riscv_cpu.hpp"
#include "machine/boards/sifive_u/sifive_u_fdt.hpp"
#include "machine/boot/boot_loader.hpp"
#include "machine/boot/elf_loader.hpp"
#include "machine/host_console.hpp"

namespace prism {
namespace {

constexpr uint8_t kSv39SatpMode = 8U;

// External pull-up mask for HiFive Unleashed GPIO pin 10 (`gpio-restart`) and
// pin 11 (`gpio-poweroff`) so OpenSBI's `OUTEN`-before-`OUTVAL` sequence never
// transiently glitches LOW.
constexpr uint32_t kFu540GpioPullupMask =
    (1U << sifive_u_map::kGpioResetPin) | (1U << sifive_u_map::kGpioPoweroffPin);

IsaConfig BuildE51Isa() {
  // FU540 E51 monitor core: RV64IMAC + Zicsr/Zifencei/Zicntr, M+U only, no MMU.
  IsaConfig e51 = IsaConfig::Parse("rv64imac_zicsr_zifencei_zicntr").Value();
  e51.SetSupervisor(false);
  e51.SetUser(true);
  e51.SetMaxSatpMode(0U);
  return e51;
}

IsaConfig BuildU54Isa(const IsaConfig& base_isa) {
  // FU540 U54 application core: S+U mode capped strictly at Sv39 (`satp.MODE <= 8`)
  // matching both silicon and DTB `mmu-type = "riscv,sv39"`.
  IsaConfig u54 = base_isa;
  u54.SetSupervisor(true);
  u54.SetUser(true);
  u54.SetMaxSatpMode(kSv39SatpMode);
  return u54;
}

}  // namespace

const BoardDescriptor& SifiveUBoard::Descriptor() noexcept {
  static constexpr std::array<MachineConfig::ExecMode, 2> kExecModes{
      MachineConfig::ExecMode::JIT,
      MachineConfig::ExecMode::IR_INTERP,
  };
  static const BoardDescriptor kDesc{
      .arch = GuestArch::RISCV64,
      .kind = BoardKind::SIFIVE_U,
      .name = "sifive_u",
      .min_cpus = sifive_u_map::kMinHarts,
      .max_cpus = sifive_u_map::kMaxHarts,
      .default_cpus = sifive_u_map::kDefaultHarts,
      .exec_modes = kExecModes,
      .virtio_transports = {},
      .validate_fn = &SifiveUBoard::ValidateConfig,
      .create_fn = [](const PlatformBoardConfig& cfg) -> Result<std::unique_ptr<PlatformBoard>> {
        auto res = SifiveUBoard::Create(cfg);
        if (!res.IsOk()) {
          return res.GetStatus();
        }
        return std::unique_ptr<PlatformBoard>(std::move(res).Value());
      },
  };
  return kDesc;
}

Status SifiveUBoard::ValidateConfig(const MachineConfig& cfg) {
  if (cfg.platform.aia_mode != AiaMode::NONE) {
    return Status::Error(ErrorCode::INVALID_ARGUMENT,
                         "riscv64 sifive_u: --aia is not supported on this board");
  }
  return ValidateRiscvIsaProfile(cfg.platform.isa_str);
}

SifiveUBoard::SifiveUBoard(AddressSpace bus, const PlatformBoardConfig& cfg, IsaConfig e51_isa,
                           IsaConfig u54_isa, std::unique_ptr<SdSpiCard> sd_card)
    : bus_(std::move(bus)),
      clint_(cfg.num_cpus, {}, sifive_u_map::kClintSize),
      plic_(cfg.num_cpus, {}, sifive_u_map::kPlicNumSources, sifive_u_map::kPlicBase,
            sifive_u_map::kPlicSize, PlicContextLayout::HART0_M_ONLY),
      lim_sram_(sifive_u_map::kL2LimSize),
      pdma_(bus_, plic_, sifive_u_map::kPdmaIrqBase, cfg.on_dma_code_page_write),
      uart0_(plic_, sifive_u_map::kUart0Irq),
      uart1_(plic_, sifive_u_map::kUart1Irq),
      pwm0_(plic_, sifive_u_map::kPwm0IrqBase),
      pwm1_(plic_, sifive_u_map::kPwm1IrqBase),
      sd_card_(std::move(sd_card)),
      qspi0_(plic_, sifive_u_map::kQspi0Irq, &nor_flash_),
      qspi2_(plic_, sifive_u_map::kQspi2Irq, sd_card_.get()),
      gpio_(plic_, sifive_u_map::kGpioIrqBase, kFu540GpioPullupMask),
      otp_(SifiveOtp::kDefaultSerial),
      gem_(bus_, plic_, sifive_u_map::kGemIrq, cfg.net_backend, cfg.on_dma_code_page_write),
      num_harts_(cfg.num_cpus),
      e51_isa_(std::move(e51_isa)),
      u54_isa_(std::move(u54_isa)),
      bios_path_(cfg.bios_path),
      kernel_path_(cfg.kernel_path),
      initrd_path_(cfg.initrd_path),
      cmdline_(cfg.cmdline),
      dtb_dump_path_(cfg.dtb_dump_path) {}

std::unique_ptr<ArchCpu> SifiveUBoard::CreateArchCpu(
    uint32_t cpu_id, SoftTlb& tlb, std::function<void(uint64_t)> on_code_page_write,
    bool smp_mode) {
  return std::make_unique<RiscvCpu>(
      HartIsa(cpu_id), bus_, tlb, std::move(on_code_page_write), smp_mode,
      [this]() { return clint_.Mtime(); }, plic_.HartImsicTarget(cpu_id));
}

void SifiveUBoard::SyncCpuIrqLines(uint32_t cpu_id, ArchCpu& arch_cpu) const noexcept {
  if (arch_cpu.Arch() != GuestArch::RISCV64) {
    return;
  }
  SyncHartIrqLines(cpu_id, static_cast<RiscvCpu&>(arch_cpu).Csrs());
}

bool SifiveUBoard::HasPendingWfiIrq(uint32_t cpu_id, uint64_t wake_mask,
                                    uint64_t cpu_timer_deadline) const noexcept {
  if ((wake_mask & kRiscvWfiWakeMsip) != 0ULL && clint_.MsipPending(cpu_id)) {
    return true;
  }
  if ((wake_mask & kRiscvWfiWakeMtip) != 0ULL && clint_.MtipPending(cpu_id)) {
    return true;
  }
  if ((wake_mask & kRiscvWfiWakeMeip) != 0ULL && plic_.MeipPending(cpu_id)) {
    return true;
  }
  if ((wake_mask & kRiscvWfiWakeSeip) != 0ULL && plic_.SeipPending(cpu_id)) {
    return true;
  }
  if (cpu_timer_deadline != std::numeric_limits<uint64_t>::max() &&
      clint_.Mtime() >= cpu_timer_deadline) {
    return true;
  }
  return false;
}

void SifiveUBoard::SyncHartIrqLines(uint32_t hart_id, CsrBank& csrs) const noexcept {
  csrs.SetIrqBits(csr::kIrqMtip, clint_.MtipPending(hart_id));
  csrs.SetIrqBits(csr::kIrqMsip, clint_.MsipPending(hart_id));
  csrs.SetIrqBits(csr::kIrqMeip, plic_.MeipPending(hart_id));
  csrs.SetIrqBits(csr::kIrqSeip, plic_.SeipPending(hart_id));
}

void SifiveUBoard::BindHostBackends(NetBackend* net_backend, DisplaySink* /*display_sink*/) {
  if (net_backend != nullptr) {
    net_backend->SetRxCallback(
        [gem = &gem_](std::span<const uint8_t> frame) { gem->ReceiveFrame(frame); });
  }
}

void SifiveUBoard::ResetDevices() {
  // Lower peripheral IRQ lines cleanly before resetting the PLIC and CLINT.
  gem_gxl_.Reset();
  gem_.Reset();
  qspi2_.Reset();
  qspi0_.Reset();
  pwm1_.Reset();
  pwm0_.Reset();
  pdma_.Reset();
  lim_sram_.Reset();
  uart1_.Reset();
  uart0_.Reset();
  gpio_.Reset();
  prci_.Reset();
  otp_.Reset();
  ccache_.Reset();
  plic_.Reset();
  clint_.Reset();
}

Status SifiveUBoard::LoadConfiguredBootImages() {
  boot_info_ = PlatformBootInfo{};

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

  const std::string effective_cmdline =
      cmdline_.empty() ? std::string(DefaultBootCmdline()) : cmdline_;

  BootLoadRequest boot_req{};
  boot_req.bios_path = bios_path_;
  boot_req.kernel_path = kernel_path_;
  boot_req.initrd_path = initrd_path_;
  boot_req.dtb_dump_path = dtb_dump_path_;
  // Pin OpenSBI coldboot to Hart 1 (first U54 S-mode core) so Hart 0 (E51,
  // M-mode only) never wins the lottery and attempts an S-mode handoff.
  boot_req.boot_hart = sifive_u_map::kFirstAppHartId;
  boot_req.build_fdt = [this, effective_cmdline](
                           uint64_t dram_base, uint64_t dram_size,
                           std::optional<std::pair<uint64_t, uint64_t>> initrd_range) {
    SifiveUFdtConfig fdt_cfg{};
    fdt_cfg.dram_base = dram_base;
    fdt_cfg.dram_size = dram_size;
    fdt_cfg.num_harts = num_harts_;
    fdt_cfg.e51_isa = e51_isa_;
    fdt_cfg.u54_isa = u54_isa_;
    fdt_cfg.bootargs = effective_cmdline;
    fdt_cfg.initrd_range = initrd_range;
    fdt_cfg.eth_mac = gem_.Mac();
    return BuildSifiveUFdt(fdt_cfg);
  };

  auto boot_res = LoadFirmwareBootImages(boot_req, bus_);
  if (!boot_res.IsOk()) {
    return boot_res.GetStatus();
  }

  boot_info_.entry_pc = boot_res.Value().entry_pc;
  boot_info_.dtb_addr = boot_res.Value().dtb_addr;
  boot_info_.fw_dynamic_info_addr = boot_res.Value().fw_dynamic_info_addr;

  // Drive CLINT `mtime` from host monotonic wall clock at 1 MHz to match
  // FU540 `/cpus/timebase-frequency` (`rtcclk`).
  clint_.EnableWallClock(sifive_u_map::kTimebaseHz);
  return Status::Ok();
}

Status SifiveUBoard::ReloadBootImages() {
  bus_.ClearDram();
  return LoadConfiguredBootImages();
}

bool SifiveUBoard::PollHostExit(bool enable_htif, int& exit_code_out) const noexcept {
  return enable_htif && PollRiscvHtifTohost(bus_, boot_info_.tohost_addr, exit_code_out);
}

Result<std::unique_ptr<SifiveUBoard>> SifiveUBoard::Create(const PlatformBoardConfig& cfg) {
  namespace sm = sifive_u_map;

  if (cfg.num_cpus < sm::kMinHarts || cfg.num_cpus > sm::kMaxHarts) {
    return Status::Errorf(ErrorCode::INVALID_ARGUMENT,
                          "SifiveUBoard: num_cpus must be in range {}..{} (got {})", sm::kMinHarts,
                          sm::kMaxHarts, cfg.num_cpus);
  }

  const std::string_view isa_text =
      cfg.isa_str.empty() ? kDefaultRiscv64Isa : std::string_view(cfg.isa_str);
  auto base_isa_res = IsaConfig::Parse(isa_text);
  if (!base_isa_res.IsOk()) {
    return base_isa_res.GetStatus();
  }
  if (base_isa_res.Value().UnimplementedMask() != 0ULL) {
    return Status::Errorf(ErrorCode::INVALID_ARGUMENT,
                          "SifiveUBoard: unimplemented RV64 ISA extension(s) requested: {}",
                          base_isa_res.Value().FormatUnimplemented());
  }

  auto dram_bytes_res =
      ComputeDramBytes(cfg.ram_mb, std::numeric_limits<uint64_t>::max(), "SifiveUBoard");
  if (!dram_bytes_res.IsOk()) {
    return dram_bytes_res.GetStatus();
  }

  auto bus_res = AddressSpace::Create(sm::kDramBase, dram_bytes_res.Value());
  if (!bus_res.IsOk()) {
    return bus_res.GetStatus();
  }

  std::unique_ptr<SdSpiCard> sd_card;
  if (!cfg.disk_path.empty()) {
    auto sd_res = SdSpiCard::OpenFile(cfg.disk_path);
    if (!sd_res.IsOk()) {
      return sd_res.GetStatus();
    }
    sd_card = std::move(sd_res).Value();
  }

  IsaConfig e51_isa = BuildE51Isa();
  IsaConfig u54_isa = BuildU54Isa(base_isa_res.Value());

  std::unique_ptr<SifiveUBoard> board(new SifiveUBoard(
      std::move(bus_res).Value(), cfg, std::move(e51_isa), std::move(u54_isa), std::move(sd_card)));

  // Wire multi-hart WFI wakeup callbacks on CLINT IPIs and PLIC external IRQs.
  if (cfg.on_irq_wake) {
    board->clint_.SetIpiWakeCallback([cb = cfg.on_irq_wake](uint32_t /*target_hart*/) { cb(); });
    board->plic_.SetIrqWakeCallback(cfg.on_irq_wake);
  }

  // Wire UART0 console TX output (defaulting to host stdout).
  if (cfg.uart_tx_callback) {
    board->uart0_.SetTxCallback(cfg.uart_tx_callback);
  } else {
    board->uart0_.SetTxCallback(HostConsole::WriteStdoutByte);
  }

  // Wire GPIO active-low warm reboot (pin 10) and clean shutdown (pin 11).
  if (cfg.on_reset) {
    board->gpio_.SetActiveLowOutputCallback(sm::kGpioResetPin, cfg.on_reset);
  }
  if (cfg.on_poweroff) {
    board->gpio_.SetActiveLowOutputCallback(sm::kGpioPoweroffPin,
                                            [cb = cfg.on_poweroff]() { cb(0); });
  }

  // Register all FU540 fixed MMIO peripherals from `sifive_u_map`.
  auto reg = [&](Addr base, uint64_t size, Device* dev) -> Status {
    return board->bus_.RegisterMmio(base, size, dev);
  };
  if (const Status st = reg(sm::kClintBase, sm::kClintSize, &board->clint_); !st.IsOk()) {
    return st;
  }
  if (const Status st = reg(sm::kCCacheBase, sm::kCCacheSize, &board->ccache_); !st.IsOk()) {
    return st;
  }
  if (const Status st = reg(sm::kPdmaBase, sm::kPdmaSize, &board->pdma_); !st.IsOk()) {
    return st;
  }
  if (const Status st = reg(sm::kL2LimBase, sm::kL2LimSize, &board->lim_sram_); !st.IsOk()) {
    return st;
  }
  if (const Status st = board->plic_.RegisterMmio(board->bus_); !st.IsOk()) {
    return st;
  }
  if (const Status st = reg(sm::kPrciBase, sm::kPrciSize, &board->prci_); !st.IsOk()) {
    return st;
  }
  if (const Status st = reg(sm::kUart0Base, sm::kUart0Size, &board->uart0_); !st.IsOk()) {
    return st;
  }
  if (const Status st = reg(sm::kUart1Base, sm::kUart1Size, &board->uart1_); !st.IsOk()) {
    return st;
  }
  if (const Status st = reg(sm::kPwm0Base, sm::kPwm0Size, &board->pwm0_); !st.IsOk()) {
    return st;
  }
  if (const Status st = reg(sm::kPwm1Base, sm::kPwm1Size, &board->pwm1_); !st.IsOk()) {
    return st;
  }
  if (const Status st = reg(sm::kQspi0Base, sm::kQspi0Size, &board->qspi0_); !st.IsOk()) {
    return st;
  }
  if (const Status st = reg(sm::kQspi2Base, sm::kQspi2Size, &board->qspi2_); !st.IsOk()) {
    return st;
  }
  if (const Status st = reg(sm::kGpioBase, sm::kGpioSize, &board->gpio_); !st.IsOk()) {
    return st;
  }
  if (const Status st = reg(sm::kOtpBase, sm::kOtpSize, &board->otp_); !st.IsOk()) {
    return st;
  }
  if (const Status st = reg(sm::kGemBase, sm::kGemSize, &board->gem_); !st.IsOk()) {
    return st;
  }
  if (const Status st = reg(sm::kGemGxlBase, sm::kGemGxlSize, &board->gem_gxl_); !st.IsOk()) {
    return st;
  }

  if (const Status load_st = board->LoadConfiguredBootImages(); !load_st.IsOk()) {
    return load_st;
  }

  return board;
}

}  // namespace prism
