// =============================================================================
// machine/boards/arm_virt/arm_virt_board.cpp — QEMU `virt` ARM64 Platform Board
// =============================================================================

#include "machine/boards/arm_virt/arm_virt_board.hpp"

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <utility>

#include "core/arch/aarch64/a64_defs.hpp"
#include "host/io/io_event_loop.hpp"
#include "machine/arch/aarch64/aarch64_cpu.hpp"
#include "machine/boards/arm_virt/arm_virt_fdt.hpp"
#include "machine/boot/boot_loader.hpp"
#include "machine/host_console.hpp"

namespace prism {
namespace {

Result<size_t> ComputeDramBytes(size_t ram_mb) {
  if (ram_mb == 0U) {
    return Status::Error(ErrorCode::INVALID_ARGUMENT,
                         "ArmVirtBoard: ram_mb must be greater than 0");
  }

  constexpr size_t kBytesPerMb = 1024ULL * 1024ULL;
  if (ram_mb > std::numeric_limits<size_t>::max() / kBytesPerMb) {
    return Status::Error(ErrorCode::OVERFLOW_ERROR,
                         "ArmVirtBoard: ram_mb overflows host address space");
  }

  return ram_mb * kBytesPerMb;
}

}  // namespace

// -----------------------------------------------------------------------------
// ArmSystemCounter
// -----------------------------------------------------------------------------

ArmSystemCounter::ArmSystemCounter(uint64_t freq_hz) noexcept
    : freq_hz_((freq_hz > 0ULL) ? freq_hz : arm_virt_map::kTimerFreqHz) {}

void ArmSystemCounter::EnableWallClock(uint64_t freq_hz) noexcept {
  std::lock_guard<std::mutex> lock(mu_);

  const uint64_t hz = (freq_hz > 0ULL) ? freq_hz : arm_virt_map::kTimerFreqHz;
  const int64_t epoch_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                               std::chrono::steady_clock::now().time_since_epoch())
                               .count();

  freq_hz_.store(hz, std::memory_order_release);
  wall_clock_epoch_ns_.store(epoch_ns, std::memory_order_release);
  ticks_.store(0ULL, std::memory_order_release);
  // Publish `wall_clock_enabled_` last so acquire readers observing `true`
  // see initialized `freq_hz_`, `wall_clock_epoch_ns_`, and `ticks_`.
  wall_clock_enabled_.store(true, std::memory_order_release);
}

void ArmSystemCounter::Reset() noexcept {
  std::lock_guard<std::mutex> lock(mu_);

  wall_clock_enabled_.store(false, std::memory_order_release);
  ticks_.store(0ULL, std::memory_order_release);
  wall_clock_epoch_ns_.store(0, std::memory_order_release);
}

uint64_t ArmSystemCounter::WallClockTicks() const noexcept {
  constexpr uint64_t kNsPerSec = 1'000'000'000ULL;
  const int64_t now_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                             std::chrono::steady_clock::now().time_since_epoch())
                             .count();
  const int64_t epoch_ns = wall_clock_epoch_ns_.load(std::memory_order_acquire);
  const uint64_t ns = (now_ns > epoch_ns)
                          ? (static_cast<uint64_t>(now_ns) - static_cast<uint64_t>(epoch_ns))
                          : 0ULL;
  const uint64_t hz = freq_hz_.load(std::memory_order_acquire);

  // Portable standard C++20 64-bit `(ns * hz) / 1e9` without `__int128`:
  // both `rem_ns` and `hz_mod` are `< 1e9`, so `rem_ns * hz_mod < 1e18 < UINT64_MAX`.
  const uint64_t secs = ns / kNsPerSec;
  const uint64_t rem_ns = ns % kNsPerSec;
  const uint64_t hz_div = hz / kNsPerSec;
  const uint64_t hz_mod = hz % kNsPerSec;
  return secs * hz + rem_ns * hz_div + (rem_ns * hz_mod) / kNsPerSec;
}

uint64_t ArmSystemCounter::Now() const noexcept {
  if (!wall_clock_enabled_.load(std::memory_order_acquire)) {
    return ticks_.load(std::memory_order_acquire);
  }

  const uint64_t base = ticks_.load(std::memory_order_acquire);
  return base + WallClockTicks();
}

void ArmSystemCounter::AdvanceTicks(uint64_t ticks) noexcept {
  if (wall_clock_enabled_.load(std::memory_order_acquire) || ticks == 0ULL) {
    return;
  }
  ticks_.fetch_add(ticks, std::memory_order_acq_rel);
}

void ArmSystemCounter::AdvanceTo(uint64_t target) noexcept {
  if (wall_clock_enabled_.load(std::memory_order_acquire)) {
    return;
  }

  uint64_t cur = ticks_.load(std::memory_order_acquire);
  while (cur < target) {
    if (ticks_.compare_exchange_weak(cur, target, std::memory_order_acq_rel,
                                     std::memory_order_acquire)) {
      break;
    }
  }
}

// -----------------------------------------------------------------------------
// ArmVirtBoard
// -----------------------------------------------------------------------------

ArmVirtBoard::ArmVirtBoard(AddressSpace bus, const PlatformBoardConfig& cfg)
    : bus_(std::move(bus)),
      counter_(arm_virt_map::kTimerFreqHz),
      external_irq_ctrl_(cfg.external_irq_ctrl),
      in_kernel_gic_((cfg.external_irq_ctrl != nullptr) ? cfg.in_kernel_gic : std::nullopt),
      gic_(cfg.num_cpus, arm_virt_map::kGicdBase, arm_virt_map::kGicrBase, arm_virt_map::kGitsBase),
      rtc_((external_irq_ctrl_ != nullptr) ? *external_irq_ctrl_
                                           : static_cast<PlatformIrqController&>(gic_),
           arm_virt_map::kIntidRtc),
      uart_((external_irq_ctrl_ != nullptr) ? *external_irq_ctrl_
                                            : static_cast<PlatformIrqController&>(gic_),
            arm_virt_map::kIntidUart,
            cfg.uart_tx_callback ? cfg.uart_tx_callback
                                 : std::function<void(uint8_t)>(HostConsole::WriteStdoutByte)),
      psci_(cfg.num_cpus, cfg.on_poweroff, cfg.on_reset, cfg.on_irq_wake),
      num_cpus_(cfg.num_cpus),
      kernel_path_(cfg.kernel_path),
      initrd_path_(cfg.initrd_path),
      cmdline_(cfg.cmdline),
      dtb_dump_path_(cfg.dtb_dump_path) {}

ArmVirtBoard::~ArmVirtBoard() = default;

Result<std::unique_ptr<ArmVirtBoard>> ArmVirtBoard::Create(const PlatformBoardConfig& cfg) {
  if (cfg.num_cpus == 0U || cfg.num_cpus > kMaxCpus) {
    return Status::Errorf(ErrorCode::INVALID_ARGUMENT,
                          "ArmVirtBoard: num_cpus must be in range 1..{} (got {})", kMaxCpus,
                          cfg.num_cpus);
  }

  auto dram_bytes_res = ComputeDramBytes(cfg.ram_mb);
  if (!dram_bytes_res.IsOk()) {
    return dram_bytes_res.GetStatus();
  }
  const size_t dram_bytes = dram_bytes_res.Value();

  auto bus_res = AddressSpace::Create(arm_virt_map::kDramBase, dram_bytes);
  if (!bus_res.IsOk()) {
    return bus_res.GetStatus();
  }

  std::unique_ptr<ArmVirtBoard> board(new ArmVirtBoard(std::move(bus_res).Value(), cfg));

  PlatformIrqController& active_irq_ctrl = (board->external_irq_ctrl_ != nullptr)
                                               ? *board->external_irq_ctrl_
                                               : static_cast<PlatformIrqController&>(board->gic_);
  if (cfg.on_irq_wake && board->external_irq_ctrl_ == nullptr) {
    board->gic_.SetIrqWakeCallback(cfg.on_irq_wake);
  }

  // Register QEMU `virt` ARM64 core MMIO peripherals (`GICv3`+`ITS` when using
  // userspace GIC, plus `PL011` and `PL031`). When an in-kernel GIC is active,
  // `active_irq_ctrl.RegisterMmio()` is a no-op so GICD/GICR/GICv2m IPA ranges
  // remain owned exclusively by the hypervisor.
  if (const Status st = active_irq_ctrl.RegisterMmio(board->bus_); !st.IsOk()) {
    return st;
  }
  if (const Status st = board->bus_.RegisterMmio(arm_virt_map::kPl011Base, arm_virt_map::kPl011Size,
                                                 &board->uart_);
      !st.IsOk()) {
    return st;
  }
  if (const Status st = board->bus_.RegisterMmio(arm_virt_map::kPl031Base, arm_virt_map::kPl031Size,
                                                 &board->rtc_);
      !st.IsOk()) {
    return st;
  }

  // Assemble the shared PCIe ECAM + VirtIO 1.2 subsystem wired into `active_irq_ctrl`.
  const std::function<void(uint8_t)> tx_sink =
      cfg.uart_tx_callback ? cfg.uart_tx_callback
                           : std::function<void(uint8_t)>(&HostConsole::WriteStdoutByte);
  const VirtioBoardTopology virtio_topo{
      .pcie_ecam_base = arm_virt_map::kPcieEcamBase,
      .pcie_ecam_size = arm_virt_map::kPcieEcamSize,
      .pcie_mmio32_base = arm_virt_map::kPcieMmio32Base,
      .pcie_mmio32_size = arm_virt_map::kPcieMmio32Size,
      .pcie_mmio64_base = arm_virt_map::ComputePcieMmio64Base(arm_virt_map::kDramBase,
                                                              static_cast<uint64_t>(dram_bytes)),
      .pcie_mmio64_size = arm_virt_map::kPcieMmio64Size,
      .pcie_irq_base = arm_virt_map::kIntidPcieBase,
      .virtio_mmio_base = arm_virt_map::kVirtioMmioBase,
      .virtio_mmio_stride = arm_virt_map::kVirtioMmioStride,
      .virtio_mmio_irq_base = arm_virt_map::kIntidVirtioBase,
      .virtio_mmio_slot_count = arm_virt_map::kVirtioSlotCount,
      .transport_mode = cfg.virtio_transport,
  };
  auto virtio_res =
      VirtioBoardHost::Create(board->bus_, active_irq_ctrl, virtio_topo, cfg, tx_sink);
  if (!virtio_res.IsOk()) {
    return virtio_res.GetStatus();
  }
  board->virtio_host_ = std::move(virtio_res).Value();

  if (const Status load_st = board->LoadConfiguredBootImages(); !load_st.IsOk()) {
    return load_st;
  }

  return board;
}

Status ArmVirtBoard::LoadConfiguredBootImages() {
  boot_info_ = PlatformBootInfo{};
  boot_info_.secondary_start_off = true;

  // Standalone unit tests may construct a blank board without `--kernel`.
  if (kernel_path_.empty()) {
    return Status::Ok();
  }

  const std::string effective_cmdline =
      cmdline_.empty() ? std::string(DefaultBootCmdline()) : cmdline_;
  const std::vector<VirtioMmioSlotDesc> active_slots = (virtio_host_ != nullptr)
                                                           ? virtio_host_->ActiveVirtioSlots()
                                                           : std::vector<VirtioMmioSlotDesc>{};
  const std::optional<PcieHostDesc> pcie_desc =
      (virtio_host_ != nullptr) ? std::optional<PcieHostDesc>(virtio_host_->PcieDesc())
                                : std::nullopt;

  Arm64BootLoadRequest req{};
  req.kernel_path = kernel_path_;
  req.initrd_path = initrd_path_;
  req.dtb_dump_path = dtb_dump_path_;
  req.build_fdt = [this, effective_cmdline, active_slots, pcie_desc](
                      uint64_t dram_base, uint64_t dram_size,
                      std::optional<std::pair<uint64_t, uint64_t>> initrd_range) {
    ArmVirtFdtConfig fdt_cfg{};
    fdt_cfg.num_cpus = num_cpus_;
    fdt_cfg.dram_base = dram_base;
    fdt_cfg.dram_size = dram_size;
    fdt_cfg.bootargs = effective_cmdline;
    fdt_cfg.initrd_range = initrd_range;
    if (in_kernel_gic_.has_value()) {
      const auto& gic_layout = *in_kernel_gic_;
      if (gic_layout.uses_its) {
        // Linux ARM64 KVM in-kernel `VGIC_V3 + VGIC_ITS` uses the standard QEMU
        // `virt` GICv3 Distributor/ITS/Redistributor layout.
        fdt_cfg.enable_its = true;
        fdt_cfg.msi_mode = ArmMsiMode::ITS;
        fdt_cfg.gicr_base =
            (gic_layout.gicr_base != 0ULL) ? gic_layout.gicr_base : arm_virt_map::kGicrBase;
        fdt_cfg.gicr_size = gic_layout.gicr_size;
      } else {
        // Apple Silicon HVF `hv_gic` uses a 32 MiB GICR aperture and GICv2m MSI.
        fdt_cfg.enable_its = false;
        fdt_cfg.msi_mode = ArmMsiMode::GICV2M;
        fdt_cfg.gicr_base =
            (gic_layout.gicr_base != 0ULL) ? gic_layout.gicr_base : arm_virt_map::kHvfGicrBase;
        fdt_cfg.gicr_size =
            (gic_layout.gicr_size != 0ULL) ? gic_layout.gicr_size : arm_virt_map::kHvfGicrSize;
      }
      fdt_cfg.cpu_compatible = "arm,armv8";
    } else {
      fdt_cfg.enable_its = true;
      fdt_cfg.msi_mode = ArmMsiMode::ITS;
    }
    fdt_cfg.virtio_mmio_slots = active_slots;
    fdt_cfg.pcie_host = pcie_desc;
    return BuildArmVirtFdt(fdt_cfg);
  };

  auto load_res = LoadArm64BootImages(req, bus_);
  if (!load_res.IsOk()) {
    return load_res.GetStatus();
  }

  boot_info_.entry_pc = load_res.Value().entry_pc;
  boot_info_.dtb_addr = load_res.Value().dtb_addr;
  boot_info_.secondary_start_off = true;

  // Drive the `62.5 MHz` Generic Timer counter from host `steady_clock` when
  // booting a Linux `Image` so real kernel timers and RCU grace periods track
  // wall-clock time accurately under fast JIT execution.
  if (load_res.Value().is_linux_image) {
    counter_.EnableWallClock(arm_virt_map::kTimerFreqHz);
  }

  return Status::Ok();
}

std::unique_ptr<ArchCpu> ArmVirtBoard::CreateArchCpu(
    uint32_t cpu_id, SoftTlb& tlb, std::function<void(uint64_t)> on_code_page_write,
    bool smp_mode) {
  A64GicSysRegTarget* const gic_target =
      (external_irq_ctrl_ == nullptr) ? gic_.CpuGicTarget(cpu_id) : nullptr;
  auto cpu = std::make_unique<Aarch64Cpu>(
      bus_, tlb, cpu_id, std::move(on_code_page_write), smp_mode,
      [this]() { return counter_.Now(); }, gic_target, psci_.MakeHandler(cpu_id));

  Aarch64Cpu* const raw = cpu.get();
  psci_.RegisterCpu(cpu_id, raw);
  if (external_irq_ctrl_ == nullptr) {
    gic_.SetCpuTimerPoll(cpu_id, [raw](bool& vtimer_pending, bool& ptimer_pending) {
      vtimer_pending = raw->SysRegs().TimerPendingVirtual();
      ptimer_pending = raw->SysRegs().TimerPendingPhysical();
    });
  }

  return cpu;
}

void ArmVirtBoard::SyncCpuIrqLines(uint32_t cpu_id, ArchCpu& arch_cpu) const noexcept {
  if (external_irq_ctrl_ != nullptr || arch_cpu.Arch() != GuestArch::AARCH64) {
    return;
  }

  auto& a64_cpu = static_cast<Aarch64Cpu&>(arch_cpu);
  const A64SysRegBank& sysregs = a64_cpu.SysRegs();

  // Keep GICv3 PPI 27 (EL1 Virtual Timer) and PPI 30 (EL1 Non-Secure Physical
  // Timer) synchronized with live counter comparisons before reflecting the
  // GICv3 IRQ output line into `Aarch64Cpu`.
  gic_.SetPpi(cpu_id, arm_virt_map::kIntidVtimer, sysregs.TimerPendingVirtual());
  gic_.SetPpi(cpu_id, arm_virt_map::kIntidPtimerNs, sysregs.TimerPendingPhysical());

  a64_cpu.SetPendingIrq(gic_.IrqPending(cpu_id));
  a64_cpu.SetPendingFiq(gic_.FiqPending(cpu_id));
}

bool ArmVirtBoard::HasPendingWfiIrq(uint32_t cpu_id, uint64_t wake_mask,
                                    uint64_t cpu_timer_deadline) const noexcept {
  // Powered-off and non-sleeping CPUs publish `wake_mask == 0ULL` inside
  // `SmpCoordinator`; never report a stale GIC wake or expired timer deadline
  // for them, or all-sleeping sibling checks could spin indefinitely.
  if (wake_mask == 0ULL) {
    return false;
  }
  if ((wake_mask & kA64WfiWakeIrq) != 0ULL && gic_.HasPendingWake(cpu_id)) {
    return true;
  }
  if (cpu_timer_deadline != std::numeric_limits<uint64_t>::max() &&
      counter_.Now() >= cpu_timer_deadline) {
    return true;
  }
  return false;
}

void ArmVirtBoard::AttachEventLoop(IoEventLoop& loop) {
  rtc_.SetAlarmScheduler(
      [&loop](uint64_t delay_ms, std::function<void()> on_fire) -> uint64_t {
        return static_cast<uint64_t>(loop.AddTimer(std::chrono::milliseconds(delay_ms),
                                                   /*repeating=*/false, std::move(on_fire)));
      },
      [&loop](uint64_t timer_id) { loop.RemoveTimer(static_cast<TimerId>(timer_id)); });
}

void ArmVirtBoard::DetachEventLoop() {
  rtc_.SetAlarmScheduler({}, {});
}

void ArmVirtBoard::BindHostBackends(NetBackend* net_backend, DisplaySink* display_sink) {
  if (virtio_host_ != nullptr) {
    virtio_host_->BindHostBackends(net_backend, display_sink);
  }
}

void ArmVirtBoard::ResetDevices() {
  // Drain & reset PCIe / VirtIO endpoints strictly BEFORE `gic_.Reset()` so no
  // worker threads assert SPIs or post ITS MSIs during interrupt teardown.
  if (virtio_host_ != nullptr) {
    virtio_host_->Reset();
  }

  rtc_.Reset();
  uart_.Reset();
  if (external_irq_ctrl_ != nullptr) {
    external_irq_ctrl_->Reset();
  } else {
    gic_.Reset();
  }
  psci_.Reset(/*secondary_start_off=*/true);
  counter_.Reset();
}

bool ArmVirtBoard::HasInFlightAsyncIo() const noexcept {
  return virtio_host_ != nullptr && virtio_host_->HasInFlightAsyncIo();
}

void ArmVirtBoard::DrainAsyncIo() {
  if (virtio_host_ != nullptr) {
    virtio_host_->DrainAsyncIo();
  }
}

void ArmVirtBoard::ShutdownAsyncIo() {
  ResetDevices();
  if (virtio_host_ != nullptr) {
    virtio_host_->ShutdownAsyncIo();
  }
}

Status ArmVirtBoard::ReloadBootImages() {
  bus_.ClearDram();
  return LoadConfiguredBootImages();
}

}  // namespace prism
