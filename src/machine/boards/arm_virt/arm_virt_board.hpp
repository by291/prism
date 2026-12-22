#pragma once

// =============================================================================
// machine/boards/arm_virt/arm_virt_board.hpp — QEMU `virt` ARM64 Platform Board
// =============================================================================
//
// Self-contained QEMU `virt` ARM64 hardware platform owning:
//   - Physical `AddressSpace` (`DRAM` at `0x4000'0000` + MMIO apertures).
//   - Thread-safe `SystemCounter` (`62.5 MHz` wall-clock mode for Linux
//     `Image` boot, deterministic tick mode for bare-metal ELF64 tests).
//   - `Gicv3` (`GICD` at `0x0800'0000`, `GITS` at `0x0808'0000`, `GICR` at
//     `0x080A'0000`, per-CPU `ICC_*_EL1` sysreg targets & Physical LPIs).
//   - `Pl011` UART (`0x0900'0000`, SPI 1 -> INTID 33, `ttyAMA0`).
//   - `Pl031` RTC (`0x0901'0000`, SPI 2 -> INTID 34, UTC + `IoEventLoop` alarm).
//   - `ArmPsciController` (built-in SMCCC 1.1 / PSCI 1.1 over `hvc`).
//   - Shared `VirtioBoardHost` (PCIe ECAM + MSI-X via GICv3 ITS + shared INTx
//     SPI `3..6`, 8-slot VirtIO-MMIO at `0x0A00'0000`, and all 8 VirtIO 1.2
//     device backends: blk, rng, console, net, fs+DAX, gpu/VNC, input, snd).
//   - Direct ARM64 Linux `Image` (`ARM\x64`) & `EM_AARCH64` ELF64 boot loader
//     with `BuildArmVirtFdt` DTB v17 synthesis and warm-reboot DRAM reloading.
// =============================================================================

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <string_view>

#include "core/mmu/address_space.hpp"
#include "core/status.hpp"
#include "core/types.hpp"
#include "hw/intc/gicv3.hpp"
#include "hw/misc/pl011.hpp"
#include "hw/misc/pl031.hpp"
#include "hw/misc/system_counter.hpp"
#include "machine/boards/arm_virt/arm_psci.hpp"
#include "machine/boards/arm_virt/arm_virt_map.hpp"
#include "machine/boards/virtio_board_host.hpp"
#include "machine/platform_board.hpp"

namespace prism {

// QEMU `virt`-compatible ARM64 hardware platform board.
class ArmVirtBoard final : public PlatformBoard {
 public:
  // Declarative board metadata & board-owned option validator.
  static const BoardDescriptor& Descriptor() noexcept;
  static Status ValidateConfig(const MachineConfig& cfg);

  static Result<std::unique_ptr<ArmVirtBoard>> Create(const PlatformBoardConfig& cfg);
  ~ArmVirtBoard() override;

  ArmVirtBoard(const ArmVirtBoard&) = delete;
  ArmVirtBoard& operator=(const ArmVirtBoard&) = delete;

  // Board identity, topology, and boot metadata.
  GuestArch Arch() const noexcept override { return GuestArch::AARCH64; }
  BoardKind Kind() const noexcept override { return BoardKind::VIRT; }
  std::string_view Name() const noexcept override { return "virt"; }
  uint32_t CpuCount() const noexcept override { return num_cpus_; }
  uint8_t CpuIsaProfile(uint32_t /*cpu_id*/) const noexcept override { return 0U; }
  uint32_t PrimaryAppCpuId() const noexcept override { return 0U; }
  std::string_view DefaultBootCmdline() const noexcept override {
    return "console=ttyAMA0 earlycon=pl011,0x09000000";
  }

  // Physical bus, primary serial console, and concrete peripheral accessors.
  AddressSpace& Bus() noexcept override { return bus_; }
  const AddressSpace& Bus() const noexcept override { return bus_; }

  ConsoleDevice* PrimaryConsole() noexcept override { return &uart_; }
  const ConsoleDevice* PrimaryConsole() const noexcept override { return &uart_; }

  Gicv3& GicDev() noexcept { return gic_; }
  const Gicv3& GicDev() const noexcept { return gic_; }
  Pl011& Uart() noexcept { return uart_; }
  const Pl011& Uart() const noexcept { return uart_; }
  Pl031& Rtc() noexcept { return rtc_; }
  const Pl031& Rtc() const noexcept { return rtc_; }
  ArmPsciController& Psci() noexcept { return psci_; }
  const ArmPsciController& Psci() const noexcept { return psci_; }
  SystemCounter& Counter() noexcept { return counter_; }
  const SystemCounter& Counter() const noexcept { return counter_; }
  VirtioBoardHost& VirtioHost() noexcept { return *virtio_host_; }
  const VirtioBoardHost& VirtioHost() const noexcept { return *virtio_host_; }

  // Per-CPU plugin factory and hardware IRQ line synchronization.
  std::unique_ptr<ArchCpu> CreateArchCpu(uint32_t cpu_id, SoftTlb& tlb,
                                         std::function<void(uint64_t)> on_code_page_write,
                                         bool smp_mode) override;
  void SyncCpuIrqLines(uint32_t cpu_id, ArchCpu& arch_cpu) const noexcept override;

  // Platform timer & strictly lock-free WFI wake contract.
  uint64_t TimerNow() const noexcept override { return counter_.Now(); }
  uint64_t TimerFreqHz() const noexcept override { return counter_.FreqHz(); }
  bool TimerIsWallClock() const noexcept override { return counter_.WallClockEnabled(); }
  void AdvanceTimerTicks(uint64_t ticks) noexcept override { counter_.AdvanceTicks(ticks); }
  void AdvanceTimerTo(uint64_t target) noexcept override { counter_.AdvanceTo(target); }
  bool CpuTimerCompare(uint32_t /*cpu_id*/, uint64_t& /*cmp_out*/) const noexcept override {
    return false;  // Generic Timer comparators live inside each `A64SysRegBank`.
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
  ArmVirtBoard(AddressSpace bus, const PlatformBoardConfig& cfg);
  Status LoadConfiguredBootImages();

  AddressSpace bus_;
  SystemCounter counter_;

  // Declared BEFORE `rtc_`, `uart_`, and `virtio_host_` so every peripheral
  // holds a valid `PlatformIrqController&` reference across construction and
  // reverse destruction drains all VirtIO workers before `gic_` / `bus_` drop.
  PlatformIrqController* external_irq_ctrl_ = nullptr;
  std::optional<PlatformBoardConfig::InKernelGicLayout> in_kernel_gic_;
  mutable Gicv3 gic_;
  Pl031 rtc_;
  Pl011 uart_;
  ArmPsciController psci_;
  std::unique_ptr<VirtioBoardHost> virtio_host_;

  // Immutable boot-image configuration retained for warm reboot (`PSCI SYSTEM_RESET`).
  uint32_t num_cpus_ = 1U;
  std::string kernel_path_;
  std::string initrd_path_;
  std::string cmdline_;
  std::string dtb_dump_path_;

  PlatformBootInfo boot_info_{};
};

}  // namespace prism
