// =============================================================================
// machine/boards/x86_q35/x86_q35_board.cpp — QEMU `q35` x86_64 Platform Board
// =============================================================================

#include "machine/boards/x86_q35/x86_q35_board.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <string>
#include <utility>

#include "core/arch/x86_64/x86_sysregs.hpp"
#include "host/io/io_event_loop.hpp"
#include "machine/arch/x86_64/x86_cpu.hpp"
#include "machine/boards/x86_q35/x86_boot_loader.hpp"
#include "machine/host_console.hpp"

namespace prism {
namespace {

Result<size_t> ComputeDramBytes(size_t ram_mb) {
  if (ram_mb == 0U) {
    return Status::Error(ErrorCode::INVALID_ARGUMENT, "X86Q35Board: ram_mb must be greater than 0");
  }

  constexpr size_t kBytesPerMb = 1024ULL * 1024ULL;
  if (ram_mb > std::numeric_limits<size_t>::max() / kBytesPerMb) {
    return Status::Error(ErrorCode::OVERFLOW_ERROR,
                         "X86Q35Board: ram_mb overflows host address space");
  }

  return ram_mb * kBytesPerMb;
}

}  // namespace

// -----------------------------------------------------------------------------
// X86SystemCounter
// -----------------------------------------------------------------------------

X86SystemCounter::X86SystemCounter(uint64_t freq_hz) noexcept
    : freq_hz_((freq_hz > 0ULL) ? freq_hz : x86_q35_map::kTscFreqHz) {}

void X86SystemCounter::EnableWallClock(uint64_t freq_hz) noexcept {
  std::lock_guard<std::mutex> lock(mu_);

  const uint64_t hz = (freq_hz > 0ULL) ? freq_hz : x86_q35_map::kTscFreqHz;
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

void X86SystemCounter::Reset() noexcept {
  std::lock_guard<std::mutex> lock(mu_);

  wall_clock_enabled_.store(false, std::memory_order_release);
  ticks_.store(0ULL, std::memory_order_release);
  wall_clock_epoch_ns_.store(0, std::memory_order_release);
}

uint64_t X86SystemCounter::WallClockTicks() const noexcept {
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

uint64_t X86SystemCounter::Now() const noexcept {
  if (!wall_clock_enabled_.load(std::memory_order_acquire)) {
    return ticks_.load(std::memory_order_acquire);
  }

  const uint64_t base = ticks_.load(std::memory_order_acquire);
  return base + WallClockTicks();
}

void X86SystemCounter::AdvanceTicks(uint64_t ticks) noexcept {
  if (wall_clock_enabled_.load(std::memory_order_acquire) || ticks == 0ULL) {
    return;
  }
  ticks_.fetch_add(ticks, std::memory_order_acq_rel);
}

void X86SystemCounter::AdvanceTo(uint64_t target) noexcept {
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
// X86Q35Board
// -----------------------------------------------------------------------------

X86Q35Board::X86Q35Board(AddressSpace bus, uint64_t pcie_mmio64_base,
                         const PlatformBoardConfig& cfg)
    : bus_(std::move(bus)),
      counter_(x86_q35_map::kTscFreqHz),
      apic_(
          cfg.num_cpus, [this]() { return counter_.Now(); }, x86_q35_map::kLapicBase,
          x86_q35_map::kIoapicBase),
      uart_(apic_, x86_q35_map::kGsiCom1),
      rtc_(apic_, x86_q35_map::kGsiRtc),
      acpi_pm_([this]() { return counter_.Now(); }, x86_q35_map::kTscFreqHz, cfg.on_poweroff),
      num_cpus_(cfg.num_cpus),
      pcie_mmio64_base_(pcie_mmio64_base),
      kernel_path_(cfg.kernel_path),
      initrd_path_(cfg.initrd_path),
      cmdline_(cfg.cmdline) {}

X86Q35Board::~X86Q35Board() {
  apic_.SetSipiCallback({});
  apic_.SetInitCallback({});
  apic_.SetIrqWakeCallback({});
  for (auto& cpu : cpus_) {
    cpu.store(nullptr, std::memory_order_release);
  }
}

Result<std::unique_ptr<X86Q35Board>> X86Q35Board::Create(const PlatformBoardConfig& cfg) {
  if (cfg.num_cpus == 0U || cfg.num_cpus > kMaxCpus) {
    return Status::Errorf(ErrorCode::INVALID_ARGUMENT,
                          "X86Q35Board: num_cpus must be in range 1..{} (got {})", kMaxCpus,
                          cfg.num_cpus);
  }
  if (cfg.virtio_transport == VirtioTransportMode::MMIO) {
    return Status::Error(ErrorCode::INVALID_ARGUMENT,
                         "X86Q35Board: VirtIO-MMIO transport is not supported on q35 (use pci)");
  }

  auto dram_bytes_res = ComputeDramBytes(cfg.ram_mb);
  if (!dram_bytes_res.IsOk()) {
    return dram_bytes_res.GetStatus();
  }
  const uint64_t total_ram_bytes = static_cast<uint64_t>(dram_bytes_res.Value());
  const uint64_t low_ram_bytes = std::min(total_ram_bytes, x86_q35_map::kLowDramMaxSize);
  const uint64_t high_ram_bytes = (total_ram_bytes > x86_q35_map::kLowDramMaxSize)
                                      ? (total_ram_bytes - x86_q35_map::kLowDramMaxSize)
                                      : 0ULL;

  // Validate overflow and guest physical address bounds (`kPhysAddrBits` = 40)
  // before allocating guest DRAM so oversized `--ram-mb` values fail fast.
  constexpr uint64_t kMaxPhysAddr = uint64_t{1} << X86SysRegBank::kPhysAddrBits;
  if (high_ram_bytes > std::numeric_limits<uint64_t>::max() - x86_q35_map::kHighDramBase) {
    return Status::Error(ErrorCode::OUT_OF_RANGE,
                         "X86Q35Board: high DRAM range overflows 64-bit physical space");
  }
  const uint64_t high_ram_end = (high_ram_bytes > 0ULL)
                                    ? (x86_q35_map::kHighDramBase + high_ram_bytes)
                                    : x86_q35_map::kHighDramBase;
  const uint64_t pcie_mmio64_base = x86_q35_map::ComputePcieMmio64Base(high_ram_end);
  if (pcie_mmio64_base < high_ram_end || pcie_mmio64_base > kMaxPhysAddr ||
      x86_q35_map::kPcieMmio64Size > kMaxPhysAddr - pcie_mmio64_base) {
    return Status::Errorf(ErrorCode::OUT_OF_RANGE,
                          "X86Q35Board: --ram-mb {} pushes PCIe MMIO64 past {}-bit guest PA limit",
                          cfg.ram_mb, X86SysRegBank::kPhysAddrBits);
  }

  // Map Low DRAM `[0, min(ram, 2 GiB))` and optional High DRAM `[4 GiB, ...)`
  // around the Q35 PCIe/APIC hole.
  auto bus_res =
      AddressSpace::Create(x86_q35_map::kLowDramBase, static_cast<size_t>(low_ram_bytes));
  if (!bus_res.IsOk()) {
    return bus_res.GetStatus();
  }
  AddressSpace bus = std::move(bus_res).Value();
  if (high_ram_bytes > 0ULL) {
    if (const Status st =
            bus.AddDramSegment(x86_q35_map::kHighDramBase, static_cast<size_t>(high_ram_bytes));
        !st.IsOk()) {
      return st;
    }
  }

  std::unique_ptr<X86Q35Board> board(new X86Q35Board(std::move(bus), pcie_mmio64_base, cfg));

  const std::function<void(uint8_t)> tx_sink =
      cfg.uart_tx_callback ? cfg.uart_tx_callback
                           : std::function<void(uint8_t)>(&HostConsole::WriteStdoutByte);
  board->uart_.Uart().SetTxCallback(tx_sink);

  if (cfg.on_irq_wake) {
    board->apic_.SetIrqWakeCallback(cfg.on_irq_wake);
  }
  X86Q35Board* const board_ptr = board.get();
  board->apic_.SetInitCallback([board_ptr](uint32_t target_cpu) {
    if (target_cpu >= kMaxCpus) {
      return;
    }
    if (X86Cpu* const cpu = board_ptr->cpus_[target_cpu].load(std::memory_order_acquire);
        cpu != nullptr) {
      cpu->RequestInit();
    }
  });
  board->apic_.SetSipiCallback([board_ptr](uint32_t target_cpu, uint8_t vector) {
    if (target_cpu >= kMaxCpus) {
      return;
    }
    if (X86Cpu* const cpu = board_ptr->cpus_[target_cpu].load(std::memory_order_acquire);
        cpu != nullptr) {
      (void)cpu->RequestSipi(vector);
    }
  });

  // Register IOAPIC (`0xFEC0'0000`) and fallback xAPIC (`0xFEE0'0000`) MMIO windows.
  if (const Status st = board->apic_.RegisterMmio(board->bus_); !st.IsOk()) {
    return st;
  }

  // Assemble the shared PCIe-only VirtIO 1.2 host bridge wired into `apic_`.
  const VirtioBoardTopology virtio_topo{
      .pcie_ecam_base = x86_q35_map::kPcieEcamBase,
      .pcie_ecam_size = x86_q35_map::kPcieEcamSize,
      .pcie_mmio32_base = x86_q35_map::kPcieMmio32Base,
      .pcie_mmio32_size = x86_q35_map::kPcieMmio32Size,
      .pcie_mmio64_base = board->pcie_mmio64_base_,
      .pcie_mmio64_size = x86_q35_map::kPcieMmio64Size,
      .pcie_irq_base = x86_q35_map::kGsiPcieBase,
      .virtio_mmio_base = 0ULL,
      .virtio_mmio_stride = 0x1000ULL,
      .virtio_mmio_irq_base = 0U,
      .virtio_mmio_slot_count = 0U,
      .transport_mode = VirtioTransportMode::PCI,
  };
  auto virtio_res = VirtioBoardHost::Create(board->bus_, board->apic_, virtio_topo, cfg, tx_sink);
  if (!virtio_res.IsOk()) {
    return virtio_res.GetStatus();
  }
  board->virtio_host_ = std::move(virtio_res).Value();
  board->pci_io_ = std::make_unique<X86PciIo>(board->virtio_host_->PciHost(), cfg.on_reset);

  // Register all strictly disjoint Q35 legacy & ACPI I/O port windows.
  const std::array<Status, 6> port_statuses = {
      board->io_ports_.RegisterPortRange(x86_q35_map::kPitBase, X86AcpiPm::kPitSize,
                                         board->acpi_pm_.PitDevice()),
      board->io_ports_.RegisterPortRange(x86_q35_map::kPortB, X86AcpiPm::kPortBSize,
                                         board->acpi_pm_.PortBDevice()),
      board->io_ports_.RegisterPortRange(x86_q35_map::kCmosBase, X86CmosRtc::kPortCount,
                                         &board->rtc_),
      board->io_ports_.RegisterPortRange(x86_q35_map::kCom1Base, X86UartPort::kCom1Size,
                                         &board->uart_),
      board->io_ports_.RegisterPortRange(x86_q35_map::kAcpiPmBase, X86AcpiPm::kAcpiPmSize,
                                         board->acpi_pm_.AcpiPmDevice()),
      board->io_ports_.RegisterPortRange(x86_q35_map::kPciIoBase, X86PciIo::kPortCount,
                                         board->pci_io_.get()),
  };
  for (const Status& st : port_statuses) {
    if (!st.IsOk()) {
      return st;
    }
  }

  if (const Status load_st = board->LoadConfiguredBootImages(); !load_st.IsOk()) {
    return load_st;
  }

  return board;
}

Status X86Q35Board::LoadConfiguredBootImages() {
  boot_info_ = PlatformBootInfo{};
  boot_info_.secondary_start_off = true;

  // Standalone unit tests may construct a blank board without `--kernel`.
  if (kernel_path_.empty()) {
    return Status::Ok();
  }

  const std::string effective_cmdline =
      cmdline_.empty() ? std::string(DefaultBootCmdline()) : cmdline_;
  const X86BootLoadRequest req{
      .kernel_path = kernel_path_,
      .initrd_path = initrd_path_,
      .cmdline = effective_cmdline,
      .num_cpus = num_cpus_,
      .pcie_ecam_base = x86_q35_map::kPcieEcamBase,
      .pcie_mmio32_base = x86_q35_map::kPcieMmio32Base,
      .pcie_mmio32_size = x86_q35_map::kPcieMmio32Size,
      .pcie_mmio64_base = pcie_mmio64_base_,
      .pcie_mmio64_size = x86_q35_map::kPcieMmio64Size,
  };

  auto load_res = LoadX86BootImages(req, bus_);
  if (!load_res.IsOk()) {
    return load_res.GetStatus();
  }

  const X86BootLoadResult& res = load_res.Value();
  boot_info_.entry_pc = res.entry_pc;
  boot_info_.dtb_addr = 0ULL;
  boot_info_.secondary_start_off = true;
  boot_info_.arch_boot_args = {res.boot_params_addr, res.boot_cr3, res.boot_gdt_base, 0ULL};

  // Drive the `1,000 MHz` invariant TSC from host `steady_clock` when booting
  // a Linux `bzImage` so TSC, `PM_TMR`, PIT ch2, and LAPIC TSC-Deadline timers
  // all track real monotonic time accurately under fast JIT execution.
  if (res.is_bzimage) {
    counter_.EnableWallClock(x86_q35_map::kTscFreqHz);
  }

  return Status::Ok();
}

std::unique_ptr<ArchCpu> X86Q35Board::CreateArchCpu(
    uint32_t cpu_id, SoftTlb& tlb, std::function<void(uint64_t)> on_code_page_write,
    bool smp_mode) {
  auto cpu = std::make_unique<X86Cpu>(
      bus_, tlb, cpu_id, &io_ports_, std::move(on_code_page_write), smp_mode,
      [this]() { return counter_.Now(); }, apic_.CpuApicTarget(cpu_id), num_cpus_);
  if (cpu_id < kMaxCpus) {
    cpus_[cpu_id].store(cpu.get(), std::memory_order_release);
  }
  return cpu;
}

void X86Q35Board::SyncCpuIrqLines(uint32_t cpu_id, ArchCpu& arch_cpu) const noexcept {
  if (arch_cpu.Arch() != GuestArch::X86_64) {
    return;
  }
  apic_.PollTimers(cpu_id, counter_.Now());
}

bool X86Q35Board::HasPendingWfiIrq(uint32_t cpu_id, uint64_t wake_mask,
                                   uint64_t cpu_timer_deadline) const noexcept {
  // NMIs wake `CLI; HLT` (`kX86WfiWakeNmi`) and `STI; HLT`, but NEVER a
  // triple-faulted vCPU (`wake_mask == 0`).
  if ((wake_mask & kX86WfiWakeNmi) != 0ULL && apic_.HasPendingNmiAtomic(cpu_id)) {
    return true;
  }
  // Gate maskable APIC wakeups on `kX86WfiWakeMaskable` so pending maskable
  // IRQs never busy-spin `CLI; HLT` or triple-fault shutdown.
  if ((wake_mask & kX86WfiWakeMaskable) != 0ULL && apic_.HasPendingWake(cpu_id)) {
    return true;
  }
  if (cpu_timer_deadline != std::numeric_limits<uint64_t>::max() &&
      counter_.Now() >= cpu_timer_deadline) {
    return true;
  }
  return false;
}

void X86Q35Board::AttachEventLoop(IoEventLoop& loop) {
  rtc_.SetAlarmScheduler(
      [&loop](uint64_t delay_ms, std::function<void()> on_fire) -> uint64_t {
        return static_cast<uint64_t>(loop.AddTimer(std::chrono::milliseconds(delay_ms),
                                                   /*repeating=*/false, std::move(on_fire)));
      },
      [&loop](uint64_t timer_id) { loop.RemoveTimer(static_cast<TimerId>(timer_id)); });
}

void X86Q35Board::DetachEventLoop() {
  rtc_.SetAlarmScheduler({}, {});
}

void X86Q35Board::BindHostBackends(NetBackend* net_backend, DisplaySink* display_sink) {
  if (virtio_host_ != nullptr) {
    virtio_host_->BindHostBackends(net_backend, display_sink);
  }
}

void X86Q35Board::ResetDevices() {
  // Drain & reset PCIe / VirtIO endpoints strictly BEFORE `apic_.Reset()` so
  // no worker threads assert GSIs or post MSIs during interrupt teardown.
  if (virtio_host_ != nullptr) {
    virtio_host_->Reset();
  }

  rtc_.Reset();
  uart_.Reset();
  if (pci_io_ != nullptr) {
    pci_io_->Reset();
  }
  acpi_pm_.Reset();
  apic_.Reset();
  counter_.Reset();
}

bool X86Q35Board::HasInFlightAsyncIo() const noexcept {
  return virtio_host_ != nullptr && virtio_host_->HasInFlightAsyncIo();
}

void X86Q35Board::DrainAsyncIo() {
  if (virtio_host_ != nullptr) {
    virtio_host_->DrainAsyncIo();
  }
}

void X86Q35Board::ShutdownAsyncIo() {
  ResetDevices();
  if (virtio_host_ != nullptr) {
    virtio_host_->ShutdownAsyncIo();
  }
}

Status X86Q35Board::ReloadBootImages() {
  bus_.ClearDram();
  return LoadConfiguredBootImages();
}

}  // namespace prism
