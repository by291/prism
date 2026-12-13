#pragma once

// =============================================================================
// machine/platform_board.hpp — Abstract Hardware Platform Board Contract
// =============================================================================
//
// Decouples `Machine`, `SmpCoordinator`, and `GdbSessionController` from any
// concrete board topology (`VirtBoard`, `SifiveUBoard`, and future RISC-V
// platforms). Each board owns:
//   - Physical `AddressSpace` (DRAM + board-specific MMIO layout).
//   - Homogeneous or heterogeneous per-hart `IsaConfig` and `isa_profile` ID
//     (packed into `TbSpecFlags::isa_profile` so `SharedTbStore` stays active
//     across both homogeneous and heterogeneous SMP topologies).
//   - Core timer (`Clint`), interrupt controller (`PlatformIrqController`),
//     and primary serial console (`ConsoleDevice`).
//   - Boot image loading / warm-reboot DRAM reloading (`ReloadBootImages`).
//   - Board-specific host I/O backend bindings (`BindHostBackends`) and
//     `IoEventLoop` timers (`AttachEventLoop` / `DetachEventLoop`).
//
// LIFETIME INVARIANT:
//   `HartIsa(hart_id)` MUST return a reference to a persistent `IsaConfig`
//   member owned by the `PlatformBoard` for the full lifetime of the board,
//   because `JitExecutionEngine` binds `const IsaConfig&`.
// =============================================================================

#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "core/arch/riscv/isa_config.hpp"
#include "core/status.hpp"
#include "core/types.hpp"
#include "host/fs/share_config.hpp"
#include "machine/platform_config.hpp"

namespace prism {

class AddressSpace;
class AudioSink;
class Clint;
class ConsoleDevice;
class CsrBank;
class DisplaySink;
class IoEventLoop;
class NetBackend;
class PlatformIrqController;
class VirtioConsoleBackend;
class VirtioTransport;

// Resolved boot entry state produced by ELF64 or firmware+Linux image loading.
struct PlatformBootInfo {
  Addr entry_pc = 0;
  Addr dtb_addr = 0;
  Addr fw_dynamic_info_addr = 0;
  std::optional<Addr> tohost_addr;
};

// Board-neutral assembly parameters passed from `Machine` into `CreateBoard()`.
struct PlatformBoardConfig {
  BoardKind kind = BoardKind::VIRT;
  size_t ram_mb = 128;
  uint32_t num_harts = 1U;
  IsaConfig isa;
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
  uint32_t virtio_fs_queues = 0U;  // 0 = auto (`clamp(num_harts, 1, 4)`), else `1..16`.
  uint32_t virtio_fs_dax_mb = kVirtioFsDefaultDaxMb;  // 0 = disable, else power of 2 in `2..1024`.

  std::function<void(uint8_t)> uart_tx_callback;
  std::function<void(int)> on_poweroff;
  std::function<void()> on_reset;
  std::function<void(uint64_t paddr)> on_dma_code_page_write;
  std::function<void()> on_irq_wake;
};

// Abstract interface implemented by every supported RISC-V hardware platform.
class PlatformBoard {
 public:
  virtual ~PlatformBoard() = default;

  PlatformBoard(const PlatformBoard&) = delete;
  PlatformBoard& operator=(const PlatformBoard&) = delete;

  // Board identity, hart topology, and per-hart ISA profile metadata.
  virtual BoardKind Kind() const noexcept = 0;
  virtual std::string_view Name() const noexcept = 0;
  virtual uint32_t HartCount() const noexcept = 0;

  // Returns a stable reference to a persistent per-hart `IsaConfig` owned by
  // this board (safe to store by `const IsaConfig&` inside `ExecutionEngine`).
  virtual const IsaConfig& HartIsa(uint32_t hart_id) const noexcept = 0;

  // Returns a board-assigned ISA profile ID (`0..255`) packed into
  // `TbSpecFlags::isa_profile` so heterogeneous harts isolate compiled TBs
  // cleanly inside the machine-wide `SharedTbStore`.
  virtual uint8_t HartIsaProfile(uint32_t hart_id) const noexcept = 0;

  // First S-mode application hart (used for GDB Target XML and CSR list
  // enumeration): `0` on homogeneous `virt`, `1` (first U54) on `sifive_u`.
  virtual uint32_t PrimaryAppHartId() const noexcept = 0;

  // Default Linux `/chosen/bootargs` when `--cmdline` is omitted.
  virtual std::string_view DefaultBootCmdline() const noexcept = 0;

  // Physical memory bus, CLINT timer, IRQ controller, and primary serial port.
  virtual AddressSpace& Bus() noexcept = 0;
  virtual const AddressSpace& Bus() const noexcept = 0;

  virtual Clint& ClintDev() noexcept = 0;
  virtual const Clint& ClintDev() const noexcept = 0;

  virtual PlatformIrqController& IrqCtrl() noexcept = 0;
  virtual const PlatformIrqController& IrqCtrl() const noexcept = 0;

  virtual ConsoleDevice* PrimaryConsole() noexcept = 0;
  virtual const ConsoleDevice* PrimaryConsole() const noexcept = 0;

  // Synchronizes CLINT (`MTIP`/`MSIP`) and IRQ controller (`MEIP`/`SEIP`)
  // hardware lines into `csrs` for `hart_id`.
  virtual void SyncHartIrqLines(uint32_t hart_id, CsrBank& csrs) const noexcept = 0;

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

}  // namespace prism
