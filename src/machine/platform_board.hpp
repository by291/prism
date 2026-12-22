#pragma once

// =============================================================================
// machine/platform_board.hpp — Arch-Neutral Hardware Platform Board Contract
// =============================================================================
//
// Decouples `Machine`, `SmpCoordinator`, and `GdbSessionController` from both
// concrete board topologies (`VirtBoard`, `SifiveUBoard`, future `ArmVirtBoard`)
// and guest-ISA-specific interrupt/timer controllers (`Clint`, `Plic`,
// `AiaController`, future `Gicv3`). Each board owns:
//   - Physical `AddressSpace` (DRAM + board-specific MMIO layout).
//   - Per-CPU `ArchCpu` factory (`CreateArchCpu`) and `isa_profile` ID so
//     `SharedTbStore` isolates heterogeneous cores cleanly.
//   - Arch-neutral timer & lock-free WFI wake hooks (`TimerNow`, `TimerFreqHz`,
//     `TimerIsWallClock`, `AdvanceTimerTicks`, `AdvanceTimerTo`,
//     `CpuTimerCompare`, `HasPendingWfiIrq`).
//   - Primary serial console (`ConsoleDevice`), boot image loading / warm
//     reboot DRAM reloading (`ReloadBootImages`), and host I/O backend bindings.
//
// HEADER HYGIENE: strictly arch-neutral — never includes `core/arch/*` or
// `hw/intc/*`.
// =============================================================================

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "core/status.hpp"
#include "core/types.hpp"
#include "host/fs/share_config.hpp"
#include "machine/machine_config.hpp"
#include "machine/platform_config.hpp"

namespace prism {

class AddressSpace;
class ArchCpu;
class AudioSink;
class ConsoleDevice;
class DisplaySink;
class IoEventLoop;
class NetBackend;
class PlatformIrqController;
class SoftTlb;
class VirtioConsoleBackend;
class VirtioTransport;

// Resolved boot entry state produced by ELF64 or firmware+Linux image loading.
struct PlatformBootInfo {
  Addr entry_pc = 0;
  Addr dtb_addr = 0;
  Addr fw_dynamic_info_addr = 0;
  std::optional<Addr> tohost_addr;
  bool secondary_start_off = false;
  // Arch-neutral boot handoff words carried verbatim into `CpuBootParams` on
  // cold boot and warm reboot (e.g., x86_64 `boot_params_addr`, `boot_cr3`,
  // `boot_gdt_addr`, `boot_flags`).
  std::array<uint64_t, 4> arch_boot_args{};
};

// Board-neutral assembly parameters passed from `Machine` into `CreateBoard()`.
struct PlatformBoardConfig {
  GuestArch arch = GuestArch::RISCV64;
  BoardKind kind = BoardKind::VIRT;
  size_t ram_mb = 128;
  uint32_t num_cpus = 1U;
  // Optional guest ISA / CPU profile string (empty selects the board's default).
  std::string isa_str;
  VirtioTransportMode virtio_transport = VirtioTransportMode::PCI;
  AiaMode aia_mode = AiaMode::NONE;

  std::string bios_path;
  std::string kernel_path;
  std::string initrd_path;
  std::string cmdline;
  std::string dtb_dump_path;
  std::string disk_path;
  bool enable_virtio_rng = false;
  bool enable_virtio_console = false;
  NetBackend* net_backend = nullptr;
  DisplaySink* display_sink = nullptr;
  AudioSink* audio_sink = nullptr;
  std::vector<ShareConfig> shares;
  uint32_t virtio_fs_queues = 0U;  // 0 = auto (`clamp(num_cpus, 1, 4)`), else `1..16`.
  uint32_t virtio_fs_dax_mb = kVirtioFsDefaultDaxMb;  // 0 = disable, else power of 2 in `2..1024`.

  std::function<void(uint8_t)> uart_tx_callback;
  std::function<void(int)> on_poweroff;
  std::function<void()> on_reset;
  std::function<void(uint64_t paddr)> on_dma_code_page_write;
  std::function<void()> on_irq_wake;

  // Optional external interrupt controller and in-kernel GICv3 FDT geometry
  // supplied by a hardware virtualization backend (Apple Silicon `hv_gic`
  // GICv2m or Linux KVM `VGIC_V3 + VGIC_ITS` via `HypervisorIrqController`).
  // When both `external_irq_ctrl` and `in_kernel_gic` are set, `ArmVirtBoard`
  // routes peripherals and PCIe MSIs into `external_irq_ctrl` and emits the
  // matching in-kernel GICv3 FDT layout instead of registering userspace `Gicv3`.
  struct InKernelGicLayout {
    bool uses_its = false;
    uint64_t gicr_base = 0ULL;
    uint64_t gicr_size = 0ULL;
  };
  PlatformIrqController* external_irq_ctrl = nullptr;
  std::optional<InKernelGicLayout> in_kernel_gic;
};

// Abstract interface implemented by every supported hardware platform board.
class PlatformBoard {
 public:
  virtual ~PlatformBoard() = default;

  PlatformBoard(const PlatformBoard&) = delete;
  PlatformBoard& operator=(const PlatformBoard&) = delete;

  // Board identity, guest architecture, CPU topology, and ISA profile metadata.
  virtual GuestArch Arch() const noexcept = 0;
  virtual BoardKind Kind() const noexcept = 0;
  virtual std::string_view Name() const noexcept = 0;
  virtual uint32_t CpuCount() const noexcept = 0;

  // Returns a board-assigned ISA profile ID (`0..255`) packed into
  // `TbKey::flags` so heterogeneous CPUs isolate compiled TBs cleanly inside
  // the machine-wide `SharedTbStore`.
  virtual uint8_t CpuIsaProfile(uint32_t cpu_id) const noexcept = 0;

  // First supervisor/application CPU (used for GDB Target XML schema):
  // `0` on homogeneous `virt`, `1` (first U54) on heterogeneous `sifive_u`.
  virtual uint32_t PrimaryAppCpuId() const noexcept = 0;

  // Default Linux `/chosen/bootargs` when `--cmdline` is omitted.
  virtual std::string_view DefaultBootCmdline() const noexcept = 0;

  // Physical memory bus and primary serial console.
  virtual AddressSpace& Bus() noexcept = 0;
  virtual const AddressSpace& Bus() const noexcept = 0;

  virtual ConsoleDevice* PrimaryConsole() noexcept = 0;
  virtual const ConsoleDevice* PrimaryConsole() const noexcept = 0;

  // Instantiates the concrete per-CPU `ArchCpu` plugin for `cpu_id`, wired to
  // this board's physical bus, `tlb`, timer counter source, and interrupt target.
  virtual std::unique_ptr<ArchCpu> CreateArchCpu(uint32_t cpu_id, SoftTlb& tlb,
                                                 std::function<void(uint64_t)> on_code_page_write,
                                                 bool smp_mode) = 0;

  // Synchronizes board-owned hardware interrupt lines into `arch_cpu` for `cpu_id`.
  virtual void SyncCpuIrqLines(uint32_t cpu_id, ArchCpu& arch_cpu) const noexcept = 0;

  // Arch-neutral platform timer & lock-free WFI wake contracts consumed by
  // `Machine` and `SmpCoordinator`.
  virtual uint64_t TimerNow() const noexcept = 0;
  virtual uint64_t TimerFreqHz() const noexcept = 0;
  virtual bool TimerIsWallClock() const noexcept = 0;
  virtual void AdvanceTimerTicks(uint64_t ticks) noexcept = 0;
  // Monotonically advances the platform counter to at least `target`
  // (no-op in wall-clock mode).
  virtual void AdvanceTimerTo(uint64_t target) noexcept = 0;
  // Populates `cmp_out` with `cpu_id`'s board-owned timer comparator when the
  // architecture keeps timer compare registers on the board (e.g., RV64 CLINT
  // `mtimecmp`), or returns `false` when timers are CPU-local (e.g., AArch64).
  virtual bool CpuTimerCompare(uint32_t cpu_id, uint64_t& cmp_out) const noexcept = 0;
  // Strictly lock-free WFI wake check invoked inside `SmpCoordinator`'s
  // `IdleSafepointGuard` / `wake_cv_.wait_for()` predicate using the opaque
  // `wake_mask` and `cpu_timer_deadline` captured before entering the safepoint.
  virtual bool HasPendingWfiIrq(uint32_t cpu_id, uint64_t wake_mask,
                                uint64_t cpu_timer_deadline) const noexcept = 0;

  // Attaches/detaches board-owned timers or watchers on `IoEventLoop` (for
  // example, Goldfish RTC alarms on `virt`; no-op on boards without them).
  virtual void AttachEventLoop(IoEventLoop& /*loop*/) {}
  virtual void DetachEventLoop() {}

  // Wires host-side networking and display input callbacks onto board-owned
  // devices through abstract `NetBackend` / `DisplaySink` interfaces (no-op on
  // boards without matching peripherals).
  virtual void BindHostBackends(NetBackend* /*net_backend*/, DisplaySink* /*display_sink*/) {}

  // Optional VirtIO-console (`hvc0`) hooks for interactive stdin multiplexing.
  virtual VirtioTransport* VirtioConsoleDev() noexcept { return nullptr; }
  virtual const VirtioTransport* VirtioConsoleDev() const noexcept { return nullptr; }
  virtual VirtioConsoleBackend* VirtioConsole() noexcept { return nullptr; }
  virtual const VirtioConsoleBackend* VirtioConsole() const noexcept { return nullptr; }

  // Optional arch-neutral host-exit polling hooks (e.g., RV64 HTIF `tohost`
  // when `--htif` is enabled; no-op on boards without a host exit channel).
  virtual bool HasHostExitHook(bool /*enable_htif*/) const noexcept { return false; }
  virtual bool PollHostExit(bool /*enable_htif*/, int& /*exit_code_out*/) const noexcept {
    return false;
  }

  // Peripheral reset, async I/O drainage, warm-reboot reloading, and boot info.
  virtual void ResetDevices() = 0;
  virtual bool HasInFlightAsyncIo() const noexcept { return false; }
  virtual void DrainAsyncIo() {}
  virtual void ShutdownAsyncIo() { ResetDevices(); }
  virtual Status ReloadBootImages() = 0;
  virtual const PlatformBootInfo& BootInfo() const noexcept = 0;

 protected:
  PlatformBoard() = default;
};

// Board-specific configuration validator (owns board-unique boot/arch options
// such as `--bios`, `--dtb-dump`, `--aia`, `--htif`, and `--isa`).
using ValidateBoardFn = Status (*)(const MachineConfig&);

// Factory function constructing a concrete `PlatformBoard`.
using CreateBoardFn = Result<std::unique_ptr<PlatformBoard>> (*)(const PlatformBoardConfig&);

// Minimal, arch-neutral, device-agnostic board metadata & lifecycle descriptor
// (modeled after QEMU's `MachineClass`).
//
// Each concrete board (`VirtBoard`, `SifiveUBoard`, `ArmVirtBoard`,
// `X86Q35Board`) defines its own static `Descriptor()` inside its own board
// translation unit. Generic validation checks ONLY universal platform axes
// (CPU topology, supported execution engines, and VirtIO bus availability) and
// delegates all board- or arch-specific options to `validate_fn` — so adding
// new VirtIO peripherals, accelerators, or board-specific CLI flags never
// modifies `BoardDescriptor`.
struct BoardDescriptor {
  GuestArch arch = GuestArch::RISCV64;
  BoardKind kind = BoardKind::VIRT;
  std::string_view name;

  // CPU topology bounds (`--smp`).
  uint32_t min_cpus = 1U;
  uint32_t max_cpus = kMaxCpus;
  uint32_t default_cpus = 1U;

  // Supported execution modes (`--exec`) and VirtIO bus transports
  // (`--virtio-transport`). An empty `virtio_transports` span indicates that
  // the board does not host `VirtioBoardHost` (no VirtIO peripherals).
  std::span<const MachineConfig::ExecMode> exec_modes;
  std::span<const VirtioTransportMode> virtio_transports;

  // Board-owned validation hook and factory callback.
  ValidateBoardFn validate_fn = nullptr;
  CreateBoardFn create_fn = nullptr;

  constexpr bool SupportsExecMode(MachineConfig::ExecMode mode) const noexcept {
    for (MachineConfig::ExecMode m : exec_modes) {
      if (m == mode) {
        return true;
      }
    }
    return false;
  }

  constexpr bool SupportsVirtio() const noexcept { return !virtio_transports.empty(); }

  constexpr bool SupportsVirtioTransport(VirtioTransportMode mode) const noexcept {
    for (VirtioTransportMode vt : virtio_transports) {
      if (vt == mode) {
        return true;
      }
    }
    return false;
  }
};

}  // namespace prism
