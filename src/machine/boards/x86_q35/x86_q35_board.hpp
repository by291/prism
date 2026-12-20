#pragma once

// =============================================================================
// machine/boards/x86_q35/x86_q35_board.hpp — QEMU `q35` x86_64 Platform Board
// =============================================================================
//
// Self-contained QEMU `q35`-compatible x86_64 hardware platform owning:
//   - Split physical `AddressSpace`: Low DRAM `[0, min(ram, 2 GiB))` below the
//     PCIe/MMIO hole plus optional High DRAM `[4 GiB, 4 GiB + (ram - 2 GiB))`.
//   - Disjoint 16-bit `IoPortSpace` (`0x0000..0xFFFF`) hosting:
//       * `0x0040..0x0043` & `0x0061`: `X86AcpiPm` minimal PIT ch2 stub.
//       * `0x0070..0x0071`: `X86CmosRtc` (MC146818 UTC + GSI 8 alarm).
//       * `0x03F8..0x03FF`: `X86UartPort` wrapping `Uart16550` (GSI 4, `ttyS0`).
//       * `0x0600..0x060F`: `X86AcpiPm` (`PM1a_EVT`/`CNT` S5/`PM_TMR`).
//       * `0x0CF8..0x0CFF`: `X86PciIo` (Type 1 config + ICH9 `0x0CF9` reset).
//   - Thread-safe `X86SystemCounter` (`1,000 MHz` invariant TSC; wall-clock mode
//     for Linux `bzImage` boot, deterministic tick mode for bare-metal ELF64).
//   - Single-lock `X86ApicController` (`IOAPIC` at `0xFEC0'0000`, per-CPU xAPIC
//     banks at `0xFEE0'0000` via `CpuApicTarget(cpu_id)`, MSI/MSI-X sink).
//   - Shared PCIe-only `VirtioBoardHost` (ECAM `0xB000'0000`, MMIO32
//     `0xC000'0000..0xEFEF'FFFF`, MMIO64 aligned above `max(4 GiB, high_end)`,
//     INTx GSIs `16..19`, MSI-X routed into `X86ApicController`).
//   - Direct 64-bit Linux `bzImage` & `EM_X86_64` ELF64 boot loader with Q35
//     static ACPI v2/v6 tables and warm-reboot DRAM reloading.
//
// LIFETIME & DESTRUCTION ORDER:
//   `pci_io_` -> `virtio_host_` (drains async VirtIO workers while `apic_`,
//   `bus_`, and `counter_` remain live) -> `acpi_pm_` -> `rtc_` -> `uart_` ->
//   `apic_` -> `counter_` -> `io_ports_` -> `bus_`.
// =============================================================================

#include <array>
#include <atomic>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>

#include "core/mmu/address_space.hpp"
#include "core/mmu/io_port_space.hpp"
#include "core/status.hpp"
#include "core/types.hpp"
#include "hw/intc/x86_apic.hpp"
#include "hw/x86/x86_acpi_pm.hpp"
#include "hw/x86/x86_cmos_rtc.hpp"
#include "hw/x86/x86_pci_io.hpp"
#include "hw/x86/x86_uart_port.hpp"
#include "machine/boards/virtio_board_host.hpp"
#include "machine/boards/x86_q35/x86_q35_map.hpp"
#include "machine/platform_board.hpp"

namespace prism {

class X86Cpu;

// Thread-safe 64-bit invariant TSC counter clocked at `x86_q35_map::kTscFreqHz`
// (`1,000 MHz`, 1 tick = 1 ns). Uses host monotonic `steady_clock` when booting
// a Linux `bzImage` and deterministic virtual ticks for bare-metal ELF64 tests.
class X86SystemCounter {
 public:
  explicit X86SystemCounter(uint64_t freq_hz = x86_q35_map::kTscFreqHz) noexcept;

  void EnableWallClock(uint64_t freq_hz = x86_q35_map::kTscFreqHz) noexcept;
  void Reset() noexcept;

  uint64_t Now() const noexcept;
  uint64_t FreqHz() const noexcept { return freq_hz_.load(std::memory_order_acquire); }
  bool WallClockEnabled() const noexcept {
    return wall_clock_enabled_.load(std::memory_order_acquire);
  }

  void AdvanceTicks(uint64_t ticks) noexcept;
  void AdvanceTo(uint64_t target) noexcept;

 private:
  uint64_t WallClockTicks() const noexcept;

  mutable std::mutex mu_;
  std::atomic<uint64_t> ticks_{0ULL};
  std::atomic<uint64_t> freq_hz_{x86_q35_map::kTscFreqHz};
  std::atomic<int64_t> wall_clock_epoch_ns_{0};
  std::atomic<bool> wall_clock_enabled_{false};
};

// QEMU `q35`-compatible x86_64 hardware platform board.
class X86Q35Board final : public PlatformBoard {
 public:
  static Result<std::unique_ptr<X86Q35Board>> Create(const PlatformBoardConfig& cfg);
  ~X86Q35Board() override;

  X86Q35Board(const X86Q35Board&) = delete;
  X86Q35Board& operator=(const X86Q35Board&) = delete;

  // Board identity, topology, and boot metadata.
  GuestArch Arch() const noexcept override { return GuestArch::X86_64; }
  BoardKind Kind() const noexcept override { return BoardKind::Q35; }
  std::string_view Name() const noexcept override { return "q35"; }
  uint32_t CpuCount() const noexcept override { return num_cpus_; }
  uint8_t CpuIsaProfile(uint32_t /*cpu_id*/) const noexcept override { return 0U; }
  uint32_t PrimaryAppCpuId() const noexcept override { return 0U; }
  std::string_view DefaultBootCmdline() const noexcept override {
    return "console=ttyS0 earlycon=uart,io,0x3f8";
  }

  // Physical bus, I/O port space, primary serial console, and peripheral accessors.
  AddressSpace& Bus() noexcept override { return bus_; }
  const AddressSpace& Bus() const noexcept override { return bus_; }

  ConsoleDevice* PrimaryConsole() noexcept override { return uart_.Console(); }
  const ConsoleDevice* PrimaryConsole() const noexcept override { return uart_.Console(); }

  IoPortSpace& IoPorts() noexcept { return io_ports_; }
  const IoPortSpace& IoPorts() const noexcept { return io_ports_; }
  X86SystemCounter& Counter() noexcept { return counter_; }
  const X86SystemCounter& Counter() const noexcept { return counter_; }
  X86ApicController& Apic() noexcept { return apic_; }
  const X86ApicController& Apic() const noexcept { return apic_; }
  X86UartPort& UartPort() noexcept { return uart_; }
  const X86UartPort& UartPort() const noexcept { return uart_; }
  X86CmosRtc& Rtc() noexcept { return rtc_; }
  const X86CmosRtc& Rtc() const noexcept { return rtc_; }
  X86AcpiPm& AcpiPm() noexcept { return acpi_pm_; }
  const X86AcpiPm& AcpiPm() const noexcept { return acpi_pm_; }
  X86PciIo& PciIo() noexcept { return *pci_io_; }
  const X86PciIo& PciIo() const noexcept { return *pci_io_; }
  VirtioBoardHost& VirtioHost() noexcept { return *virtio_host_; }
  const VirtioBoardHost& VirtioHost() const noexcept { return *virtio_host_; }
  uint64_t PcieMmio64Base() const noexcept { return pcie_mmio64_base_; }

  // Per-CPU plugin factory and hardware IRQ/timer synchronization.
  std::unique_ptr<ArchCpu> CreateArchCpu(uint32_t cpu_id, SoftTlb& tlb,
                                         std::function<void(uint64_t)> on_code_page_write,
                                         bool smp_mode) override;
  void SyncCpuIrqLines(uint32_t cpu_id, ArchCpu& arch_cpu) const noexcept override;

  // Platform timer & strictly lock-free WFI/`HLT` wake contract.
  uint64_t TimerNow() const noexcept override { return counter_.Now(); }
  uint64_t TimerFreqHz() const noexcept override { return counter_.FreqHz(); }
  bool TimerIsWallClock() const noexcept override { return counter_.WallClockEnabled(); }
  void AdvanceTimerTicks(uint64_t ticks) noexcept override { counter_.AdvanceTicks(ticks); }
  void AdvanceTimerTo(uint64_t target) noexcept override { counter_.AdvanceTo(target); }
  bool CpuTimerCompare(uint32_t /*cpu_id*/, uint64_t& /*cmp_out*/) const noexcept override {
    return false;  // LAPIC timer deadlines live inside `X86ApicController` per-CPU targets.
  }
  bool HasPendingWfiIrq(uint32_t cpu_id, uint64_t wake_mask,
                        uint64_t cpu_timer_deadline) const noexcept override;

  // Host `IoEventLoop` & VirtIO backend wiring.
  void AttachEventLoop(IoEventLoop& loop) override;
  void DetachEventLoop() override;
  void BindHostBackends(NetBackend* net_backend, DisplaySink* display_sink) override;

  VirtioTransport* VirtioConsoleDev() noexcept override {
    return (virtio_host_ != nullptr) ? virtio_host_->VirtioConsoleDev() : nullptr;
  }
  const VirtioTransport* VirtioConsoleDev() const noexcept override {
    return (virtio_host_ != nullptr) ? virtio_host_->VirtioConsoleDev() : nullptr;
  }
  VirtioConsoleBackend* VirtioConsole() noexcept override {
    return (virtio_host_ != nullptr) ? virtio_host_->VirtioConsole() : nullptr;
  }
  const VirtioConsoleBackend* VirtioConsole() const noexcept override {
    return (virtio_host_ != nullptr) ? virtio_host_->VirtioConsole() : nullptr;
  }

  // Device reset, async I/O drainage, and warm-reboot DRAM image reloading.
  void ResetDevices() override;
  bool HasInFlightAsyncIo() const noexcept override;
  void DrainAsyncIo() override;
  void ShutdownAsyncIo() override;
  Status ReloadBootImages() override;
  const PlatformBootInfo& BootInfo() const noexcept override { return boot_info_; }

 private:
  X86Q35Board(AddressSpace bus, uint64_t pcie_mmio64_base, const PlatformBoardConfig& cfg);
  Status LoadConfiguredBootImages();

  AddressSpace bus_;
  IoPortSpace io_ports_;
  X86SystemCounter counter_;

  // Declared BEFORE `uart_`, `rtc_`, `acpi_pm_`, `virtio_host_`, and `pci_io_`
  // so every peripheral holds valid references across construction and reverse
  // destruction drains async VirtIO workers before `apic_` / `bus_` drop.
  mutable X86ApicController apic_;
  X86UartPort uart_;
  X86CmosRtc rtc_;
  X86AcpiPm acpi_pm_;
  std::unique_ptr<VirtioBoardHost> virtio_host_;
  std::unique_ptr<X86PciIo> pci_io_;

  // Lock-free per-CPU registry populated in `CreateArchCpu()` for SMP
  // `INIT`/`SIPI` delivery from `apic_` callbacks. Preserved across warm
  // reboot (`ResetDevices()`) and cleared after detaching callbacks in
  // `~X86Q35Board()`.
  std::array<std::atomic<X86Cpu*>, kMaxCpus> cpus_{};

  // Immutable geometry & boot configuration retained for warm reboot (`0x0CF9`).
  uint32_t num_cpus_ = 1U;
  uint64_t pcie_mmio64_base_ = x86_q35_map::kPcieMmio64DefaultBase;
  std::string kernel_path_;
  std::string initrd_path_;
  std::string cmdline_;

  PlatformBootInfo boot_info_{};
};

}  // namespace prism
