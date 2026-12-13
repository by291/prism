#pragma once

// =============================================================================
// machine/virt_board.hpp — QEMU `virt` Hardware Platform & Boot Image Assembly
// =============================================================================
//
// Owns the physical address space (`AddressSpace`), shared `AsyncIoPool`,
// PCIe ECAM host bridge (`PciHostBridge`), and QEMU `virt` MMIO peripherals,
// registering every aperture strictly from `prism::virt_map`:
//   - DRAM:           `virt_map::kDramBase` (`ram_mb` MiB)
//   - SiFive Test:    `virt_map::kSifiveTestBase` (`4 KiB`)
//   - Goldfish RTC:   `virt_map::kGoldfishRtcBase` (`4 KiB`, PLIC IRQ 11)
//   - CLINT:          `virt_map::kClintBase` (`64 KiB`, `num_harts` contexts)
//   - IRQ Controller: `Plic` (`--aia none`, `0x0C00_0000`) or `AiaController`
//                     (`--aia aplic` / `--aia aplic-imsic`: M/S APLIC at
//                     `0x0C00_0000`/`0x0D00_0000` + optional M/S IMSIC at
//                     `0x2400_0000`/`0x2800_0000`), behind `PlatformIrqController`.
//   - UART0:          `virt_map::kUartBase` (`256 B`, PLIC IRQ 10)
//   - PCIe Host:      ECAM `0x3000_0000` (256 MiB), MMIO32 `0x4000_0000` (1 GiB),
//                     MMIO64 `0x4_0000_0000+` (16 GiB), shared INTx PLIC `32..35`
//   - VirtIO Devices: Mounted uniformly via `AttachVirtioBackend()` onto either
//                     `PciHostBridge` (default `PCI`, matching QEMU `virt`) or
//                     VirtIO-MMIO Slots `0..7` (`MMIO`, `0x1000_1000..0x1000_8000`,
//                     PLIC IRQs `1..8`), all managed through `VirtioTransport*`.
//
// Also encapsulates bare-metal ELF64 vs. OpenSBI + Linux firmware/kernel/initrd
// loading (including CLINT wall-clock activation at `virt_map::kTimebaseHz`)
// and per-hart interrupt line routing (`SyncHartIrqLines`).
// =============================================================================

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "core/isa_config.hpp"
#include "core/status.hpp"
#include "core/types.hpp"
#include "core/virt_map.hpp"
#include "devices/clint.hpp"
#include "devices/goldfish_rtc.hpp"
#include "devices/irq_controller.hpp"
#include "devices/sifive_test.hpp"
#include "devices/uart16550.hpp"
#include "fs/share_config.hpp"
#include "machine/platform_board.hpp"
#include "mmu/address_space.hpp"

namespace prism {

// Forward-declared to keep heavy VirtIO/PCI headers and `AsyncIoPool` out of
// `virt_board.hpp`; only the 5 fixed QEMU `virt` peripherals + `AddressSpace`
// are stored inline by value, while PCI and VirtIO devices live behind pointers.
class AsyncIoPool;
class AudioSink;
class CsrBank;
class DisplaySink;
class NetBackend;
class PciHostBridge;
class Plic;
class VirtioBlkBackend;
class VirtioConsoleBackend;
class VirtioDeviceBackend;
class VirtioGpuBackend;
class VirtioInputBackend;
class VirtioMmioDevice;
class VirtioNetBackend;
class VirtioSndBackend;
class VirtioTransport;

// Configuration parameters consumed by `VirtBoard::Create`.
struct VirtBoardConfig {
  size_t ram_mb = 128;
  uint32_t num_harts = 1U;
  IsaConfig isa;
  virt_map::VirtioTransportMode virtio_transport = virt_map::VirtioTransportMode::PCI;
  virt_map::AiaMode aia_mode = virt_map::AiaMode::NONE;

  std::string bios_path;
  std::string kernel_path;
  std::string initrd_path;
  std::string cmdline;
  std::string dtb_dump_path;
  std::string disk_path;
  bool enable_virtio_rng = false;
  bool enable_virtio_console = false;
  NetBackend* net_backend = nullptr;    // Non-null mounts `VirtioNetBackend`.
  DisplaySink* display_sink = nullptr;  // Non-null mounts GPU + Keyboard + Tablet.
  AudioSink* audio_sink = nullptr;      // Non-null mounts `VirtioSndBackend`.
  std::vector<ShareConfig> shares;      // Up to 16 (PCI) or 4 (MMIO) VirtIO-fs shares.
  uint32_t virtio_fs_queues = 0U;       // 0 = auto (`clamp(num_harts, 1, 4)`), else `1..16`.
  uint32_t virtio_fs_dax_mb = virt_map::kVirtioFsDefaultDaxMb;  // PCI DAX window size in MiB.

  std::function<void(uint8_t)> uart_tx_callback;
  std::function<void(int)> on_poweroff;
  std::function<void()> on_reset;
  std::function<void(uint64_t paddr)> on_dma_code_page_write;
  std::function<void()> on_irq_wake;
};

// Resolved boot entry state alias retained for `VirtBoard` unit tests.
using VirtBootInfo = PlatformBootInfo;

// QEMU `virt`-compatible hardware platform owning physical memory, PCIe ECAM,
// and MMIO devices.
class VirtBoard final : public PlatformBoard {
 public:
  // Builds a complete QEMU `virt` board, attaches configured VirtIO devices,
  // and loads the configured ELF64 or OpenSBI + Linux boot images into DRAM.
  static Result<std::unique_ptr<VirtBoard>> Create(const VirtBoardConfig& cfg);
  static Result<std::unique_ptr<VirtBoard>> CreateFromPlatformConfig(
      const PlatformBoardConfig& cfg);

  // Out-of-line destructor required because `io_pool_`, `pci_host_`, and
  // `virtio_mmio_slots_` hold `std::unique_ptr` to forward-declared types.
  ~VirtBoard() override;

  VirtBoard(const VirtBoard&) = delete;
  VirtBoard& operator=(const VirtBoard&) = delete;

  BoardKind Kind() const noexcept override { return BoardKind::VIRT; }
  std::string_view Name() const noexcept override { return "virt"; }
  uint32_t HartCount() const noexcept override { return num_harts_; }
  const IsaConfig& HartIsa(uint32_t /*hart_id*/) const noexcept override { return isa_; }
  uint8_t HartIsaProfile(uint32_t /*hart_id*/) const noexcept override { return 0U; }
  uint32_t PrimaryAppHartId() const noexcept override { return 0U; }
  std::string_view DefaultBootCmdline() const noexcept override {
    return "console=ttyS0 earlycon=sbi";
  }

  // Synchronizes CLINT (`MTIP`/`MSIP`) and PLIC (`MEIP`/`SEIP`) hardware lines
  // into `csrs` for `hart_id`.
  void SyncHartIrqLines(uint32_t hart_id, CsrBank& csrs) const noexcept override;

  AddressSpace& Bus() noexcept override { return bus_; }
  const AddressSpace& Bus() const noexcept override { return bus_; }

  Clint& ClintDev() noexcept override { return clint_; }
  const Clint& ClintDev() const noexcept override { return clint_; }

  PlatformIrqController& IrqCtrl() noexcept override { return *irq_ctrl_; }
  const PlatformIrqController& IrqCtrl() const noexcept override { return *irq_ctrl_; }

  ConsoleDevice* PrimaryConsole() noexcept override { return &uart_; }
  const ConsoleDevice* PrimaryConsole() const noexcept override { return &uart_; }

  void AttachEventLoop(IoEventLoop& loop) override;
  void DetachEventLoop() override;
  void BindHostBackends(UserNetBackend* user_net, VncServer* vnc_server) override;

  // Returns the active `Plic*` when `aia_mode_ == AiaMode::NONE`, or `nullptr`
  // when AIA (`APLIC` / `APLIC_IMSIC`) is selected.
  Plic* PlicDev() noexcept { return irq_ctrl_->AsPlic(); }
  const Plic* PlicDev() const noexcept { return irq_ctrl_->AsPlic(); }

  virt_map::AiaMode AiaMode() const noexcept { return aia_mode_; }

  Uart16550& Uart() noexcept { return uart_; }
  const Uart16550& Uart() const noexcept { return uart_; }

  GoldfishRtc& Rtc() noexcept { return rtc_; }
  const GoldfishRtc& Rtc() const noexcept { return rtc_; }

  PciHostBridge& PciHost() noexcept { return *pci_host_; }
  const PciHostBridge& PciHost() const noexcept { return *pci_host_; }

  virt_map::VirtioTransportMode TransportMode() const noexcept { return virtio_transport_; }
  virt_map::PcieHostFdtDesc PcieHostDesc() const noexcept;

  // Unified VirtIO attachment entry point: mounts `backend` onto `PciHostBridge`
  // when `virtio_transport_ == PCI`, or onto VirtIO-MMIO slot `mmio_slot` (or
  // the next free MMIO slot if omitted) when `virtio_transport_ == MMIO`.
  Result<VirtioTransport*> AttachVirtioBackend(std::unique_ptr<VirtioDeviceBackend> backend,
                                               std::optional<uint32_t> mmio_slot = std::nullopt);

  // Explicit VirtIO-MMIO slot attachment (`0..7`), registering the MMIO window
  // on `bus_` regardless of `virtio_transport_` (used by MMIO tests & boards).
  Status AttachVirtioDevice(uint32_t slot, std::unique_ptr<VirtioDeviceBackend> backend);

  // Returns descriptors for every populated VirtIO-MMIO slot (`DeviceId() != 0`),
  // ordered by slot index, to feed directly into DTB generation.
  std::vector<virt_map::VirtioMmioSlotDesc> ActiveVirtioSlots() const;

  // Resets all board peripherals to power-on state in deterministic order
  // (PCIe host & VirtIO devices first -> RTC/UART/Test -> PLIC -> CLINT).
  void ResetDevices() override;

  // Returns `true` iff any async VirtIO disk or filesystem request is currently
  // reserved, queued, or executing on the board's shared `AsyncIoPool`.
  bool HasInFlightAsyncIo() const noexcept override;

  // Non-destructively waits until all in-flight async VirtIO requests have
  // completed without resetting device state or discarding pending writes.
  void DrainAsyncIo() override;

  // Cancels & drains all VirtIO devices and joins the shared `AsyncIoPool`
  // worker threads. Safe to call multiple times (called from `~Machine()`).
  void ShutdownAsyncIo() override;

  // Zeroes guest DRAM and reloads the configured ELF64 or OpenSBI + Linux +
  // initrd + freshly generated DTB boot images for a clean warm reboot.
  Status ReloadBootImages() override;

  VirtioMmioDevice* VirtioSlot(uint32_t slot) noexcept {
    return (slot < virt_map::kVirtioSlotCount) ? virtio_mmio_slots_[slot].get() : nullptr;
  }
  const VirtioMmioDevice* VirtioSlot(uint32_t slot) const noexcept {
    return (slot < virt_map::kVirtioSlotCount) ? virtio_mmio_slots_[slot].get() : nullptr;
  }

  VirtioTransport* VirtioBlkDev() noexcept { return virtio_blk_transport_; }
  const VirtioTransport* VirtioBlkDev() const noexcept { return virtio_blk_transport_; }
  VirtioBlkBackend* VirtioBlk() noexcept { return virtio_blk_backend_; }
  const VirtioBlkBackend* VirtioBlk() const noexcept { return virtio_blk_backend_; }

  VirtioTransport* VirtioConsoleDev() noexcept override { return virtio_console_transport_; }
  const VirtioTransport* VirtioConsoleDev() const noexcept override {
    return virtio_console_transport_;
  }
  VirtioConsoleBackend* VirtioConsole() noexcept override { return virtio_console_backend_; }
  const VirtioConsoleBackend* VirtioConsole() const noexcept override {
    return virtio_console_backend_;
  }

  VirtioTransport* VirtioNetDev() noexcept { return virtio_net_transport_; }
  const VirtioTransport* VirtioNetDev() const noexcept { return virtio_net_transport_; }
  VirtioNetBackend* VirtioNet() noexcept { return virtio_net_backend_; }
  const VirtioNetBackend* VirtioNet() const noexcept { return virtio_net_backend_; }

  VirtioTransport* VirtioGpuDev() noexcept { return virtio_gpu_transport_; }
  const VirtioTransport* VirtioGpuDev() const noexcept { return virtio_gpu_transport_; }
  VirtioGpuBackend* VirtioGpu() noexcept { return virtio_gpu_backend_; }
  const VirtioGpuBackend* VirtioGpu() const noexcept { return virtio_gpu_backend_; }

  VirtioTransport* VirtioKeyboardDev() noexcept { return virtio_kbd_transport_; }
  const VirtioTransport* VirtioKeyboardDev() const noexcept { return virtio_kbd_transport_; }
  VirtioInputBackend* VirtioKeyboard() noexcept { return virtio_kbd_backend_; }
  const VirtioInputBackend* VirtioKeyboard() const noexcept { return virtio_kbd_backend_; }

  VirtioTransport* VirtioTabletDev() noexcept { return virtio_tablet_transport_; }
  const VirtioTransport* VirtioTabletDev() const noexcept { return virtio_tablet_transport_; }
  VirtioInputBackend* VirtioTablet() noexcept { return virtio_tablet_backend_; }
  const VirtioInputBackend* VirtioTablet() const noexcept { return virtio_tablet_backend_; }

  VirtioTransport* VirtioSndDev() noexcept { return virtio_snd_transport_; }
  const VirtioTransport* VirtioSndDev() const noexcept { return virtio_snd_transport_; }
  VirtioSndBackend* VirtioSnd() noexcept { return virtio_snd_backend_; }
  const VirtioSndBackend* VirtioSnd() const noexcept { return virtio_snd_backend_; }

  const std::vector<VirtioTransport*>& VirtioTransports() const noexcept {
    return virtio_transports_;
  }

  const PlatformBootInfo& BootInfo() const noexcept override { return boot_info_; }

 private:
  VirtBoard(AddressSpace bus, const VirtBoardConfig& cfg);
  Result<VirtioTransport*> AttachVirtioMmioSlot(uint32_t slot,
                                                std::unique_ptr<VirtioDeviceBackend> backend);
  Status LoadConfiguredBootImages();

  AddressSpace bus_;
  Clint clint_;
  // Declared BEFORE `rtc_`, `uart_`, `io_pool_`, `pci_host_`, and
  // `virtio_mmio_slots_` so every peripheral holds a valid reference during
  // initialization and reverse member destruction tears down devices first.
  std::unique_ptr<PlatformIrqController> irq_ctrl_;
  SifiveTest sifive_test_;
  GoldfishRtc rtc_;
  Uart16550 uart_;
  std::function<void(uint64_t paddr)> on_dma_code_page_write_;
  virt_map::VirtioTransportMode virtio_transport_ = virt_map::VirtioTransportMode::PCI;
  virt_map::AiaMode aia_mode_ = virt_map::AiaMode::NONE;

  // Declared BEFORE `pci_host_` and `virtio_mmio_slots_` so reverse member
  // destruction drains every VirtIO backend (PCI and MMIO) before `io_pool_`
  // joins workers, and strictly before `plic_` / `bus_` are destroyed.
  std::unique_ptr<AsyncIoPool> io_pool_;
  std::unique_ptr<PciHostBridge> pci_host_;
  std::array<std::unique_ptr<VirtioMmioDevice>, virt_map::kVirtioSlotCount> virtio_mmio_slots_{};

  // Non-owning unified registry of every mounted VirtIO transport (PCI or MMIO)
  // for transport-agnostic `DrainAsyncIo()` and device accessors.
  std::vector<VirtioTransport*> virtio_transports_;
  VirtioTransport* virtio_blk_transport_ = nullptr;
  VirtioBlkBackend* virtio_blk_backend_ = nullptr;
  VirtioTransport* virtio_console_transport_ = nullptr;
  VirtioConsoleBackend* virtio_console_backend_ = nullptr;
  VirtioTransport* virtio_net_transport_ = nullptr;
  VirtioNetBackend* virtio_net_backend_ = nullptr;
  VirtioTransport* virtio_gpu_transport_ = nullptr;
  VirtioGpuBackend* virtio_gpu_backend_ = nullptr;
  VirtioTransport* virtio_kbd_transport_ = nullptr;
  VirtioInputBackend* virtio_kbd_backend_ = nullptr;
  VirtioTransport* virtio_tablet_transport_ = nullptr;
  VirtioInputBackend* virtio_tablet_backend_ = nullptr;
  VirtioTransport* virtio_snd_transport_ = nullptr;
  VirtioSndBackend* virtio_snd_backend_ = nullptr;

  // Immutable boot-image configuration retained so `ReloadBootImages()` can
  // reconstruct a clean DRAM image + fresh DTB on warm reboot (`0x7777`).
  uint32_t num_harts_ = 1U;
  IsaConfig isa_;
  std::string bios_path_;
  std::string kernel_path_;
  std::string initrd_path_;
  std::string cmdline_;
  std::string dtb_dump_path_;

  VirtBootInfo boot_info_{};
};

}  // namespace prism
