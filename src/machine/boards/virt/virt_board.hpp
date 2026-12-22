#pragma once

// =============================================================================
// machine/boards/virt/virt_board.hpp — QEMU `virt` Hardware Platform & Boot Image Assembly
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
//                     `0x2400_0000`/`0x2800_0000`), behind `RiscvIrqController`.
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

#include "core/arch/riscv/isa_config.hpp"
#include "core/mmu/address_space.hpp"
#include "core/status.hpp"
#include "core/types.hpp"
#include "host/fs/share_config.hpp"
#include "hw/intc/clint.hpp"
#include "hw/intc/riscv_irq_controller.hpp"
#include "hw/misc/goldfish_rtc.hpp"
#include "hw/misc/uart16550.hpp"
#include "hw/sifive/sifive_test.hpp"
#include "machine/boards/virt/virt_map.hpp"
#include "machine/boards/virtio_board_host.hpp"
#include "machine/platform_board.hpp"

namespace prism {

class CsrBank;
class Plic;

// Resolved boot entry state alias retained for `VirtBoard` unit tests.
using VirtBootInfo = PlatformBootInfo;

// QEMU `virt`-compatible hardware platform owning physical memory, PCIe ECAM,
// and MMIO devices.
class VirtBoard final : public PlatformBoard {
 public:
  // Declarative board metadata & board-owned option validator.
  static const BoardDescriptor& Descriptor() noexcept;
  static Status ValidateConfig(const MachineConfig& cfg);

  // Builds a complete QEMU `virt` board from `cfg`, attaches configured VirtIO
  // devices, and loads the configured ELF64 or OpenSBI + Linux boot images.
  static Result<std::unique_ptr<VirtBoard>> Create(const PlatformBoardConfig& cfg);

  // Out-of-line destructor required because `io_pool_`, `pci_host_`, and
  // `virtio_mmio_slots_` hold `std::unique_ptr` to forward-declared types.
  ~VirtBoard() override;

  VirtBoard(const VirtBoard&) = delete;
  VirtBoard& operator=(const VirtBoard&) = delete;

  GuestArch Arch() const noexcept override { return GuestArch::RISCV64; }
  BoardKind Kind() const noexcept override { return BoardKind::VIRT; }
  std::string_view Name() const noexcept override { return "virt"; }
  uint32_t CpuCount() const noexcept override { return num_harts_; }
  uint8_t CpuIsaProfile(uint32_t /*cpu_id*/) const noexcept override { return 0U; }
  uint32_t PrimaryAppCpuId() const noexcept override { return 0U; }
  std::string_view DefaultBootCmdline() const noexcept override {
    return "console=ttyS0 earlycon=sbi";
  }

  std::unique_ptr<ArchCpu> CreateArchCpu(uint32_t cpu_id, SoftTlb& tlb,
                                         std::function<void(uint64_t)> on_code_page_write,
                                         bool smp_mode) override;
  void SyncCpuIrqLines(uint32_t cpu_id, ArchCpu& arch_cpu) const noexcept override;

  uint64_t TimerNow() const noexcept override { return clint_.Mtime(); }
  uint64_t TimerFreqHz() const noexcept override { return clint_.WallClockHz(); }
  bool TimerIsWallClock() const noexcept override { return clint_.WallClockEnabled(); }
  void AdvanceTimerTicks(uint64_t ticks) noexcept override { clint_.AdvanceTicks(ticks); }
  void AdvanceTimerTo(uint64_t target) noexcept override { clint_.AdvanceTo(target); }
  bool CpuTimerCompare(uint32_t cpu_id, uint64_t& cmp_out) const noexcept override {
    cmp_out = clint_.Mtimecmp(cpu_id);
    return true;
  }
  bool HasPendingWfiIrq(uint32_t cpu_id, uint64_t wake_mask,
                        uint64_t cpu_timer_deadline) const noexcept override;

  // Concrete RISC-V accessors retained for board unit tests.
  const IsaConfig& HartIsa(uint32_t /*hart_id*/) const noexcept { return isa_; }
  void SyncHartIrqLines(uint32_t hart_id, CsrBank& csrs) const noexcept;

  AddressSpace& Bus() noexcept override { return bus_; }
  const AddressSpace& Bus() const noexcept override { return bus_; }

  Clint& ClintDev() noexcept { return clint_; }
  const Clint& ClintDev() const noexcept { return clint_; }

  RiscvIrqController& IrqCtrl() noexcept { return *irq_ctrl_; }
  const RiscvIrqController& IrqCtrl() const noexcept { return *irq_ctrl_; }

  ConsoleDevice* PrimaryConsole() noexcept override { return &uart_; }
  const ConsoleDevice* PrimaryConsole() const noexcept override { return &uart_; }

  void AttachEventLoop(IoEventLoop& loop) override;
  void DetachEventLoop() override;
  void BindHostBackends(NetBackend* net_backend, DisplaySink* display_sink) override;

  // Returns the active `Plic*` when `aia_mode_ == AiaMode::NONE`, or `nullptr`
  // when AIA (`APLIC` / `APLIC_IMSIC`) is selected.
  Plic* PlicDev() noexcept { return irq_ctrl_->AsPlic(); }
  const Plic* PlicDev() const noexcept { return irq_ctrl_->AsPlic(); }

  virt_map::AiaMode AiaMode() const noexcept { return aia_mode_; }

  Uart16550& Uart() noexcept { return uart_; }
  const Uart16550& Uart() const noexcept { return uart_; }

  GoldfishRtc& Rtc() noexcept { return rtc_; }
  const GoldfishRtc& Rtc() const noexcept { return rtc_; }

  PciHostBridge& PciHost() noexcept { return virtio_host_->PciHost(); }
  const PciHostBridge& PciHost() const noexcept { return virtio_host_->PciHost(); }

  virt_map::VirtioTransportMode TransportMode() const noexcept {
    return virtio_host_->TransportMode();
  }
  virt_map::PcieHostFdtDesc PcieHostDesc() const noexcept;

  // Unified VirtIO attachment entry point delegating to `VirtioBoardHost`.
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

  bool HasInFlightAsyncIo() const noexcept override;
  void DrainAsyncIo() override;
  void ShutdownAsyncIo() override;

  // Zeroes guest DRAM and reloads the configured ELF64 or OpenSBI + Linux +
  // initrd + freshly generated DTB boot images for a clean warm reboot.
  Status ReloadBootImages() override;
  bool HasHostExitHook(bool enable_htif) const noexcept override {
    return enable_htif && boot_info_.tohost_addr.has_value();
  }
  bool PollHostExit(bool enable_htif, int& exit_code_out) const noexcept override;

  VirtioMmioDevice* VirtioSlot(uint32_t slot) noexcept { return virtio_host_->VirtioSlot(slot); }
  const VirtioMmioDevice* VirtioSlot(uint32_t slot) const noexcept {
    return virtio_host_->VirtioSlot(slot);
  }

  VirtioTransport* VirtioBlkDev() noexcept { return virtio_host_->VirtioBlkDev(); }
  const VirtioTransport* VirtioBlkDev() const noexcept { return virtio_host_->VirtioBlkDev(); }
  VirtioBlkBackend* VirtioBlk() noexcept { return virtio_host_->VirtioBlk(); }
  const VirtioBlkBackend* VirtioBlk() const noexcept { return virtio_host_->VirtioBlk(); }

  VirtioTransport* VirtioConsoleDev() noexcept override { return virtio_host_->VirtioConsoleDev(); }
  const VirtioTransport* VirtioConsoleDev() const noexcept override {
    return virtio_host_->VirtioConsoleDev();
  }
  VirtioConsoleBackend* VirtioConsole() noexcept override { return virtio_host_->VirtioConsole(); }
  const VirtioConsoleBackend* VirtioConsole() const noexcept override {
    return virtio_host_->VirtioConsole();
  }

  VirtioTransport* VirtioNetDev() noexcept { return virtio_host_->VirtioNetDev(); }
  const VirtioTransport* VirtioNetDev() const noexcept { return virtio_host_->VirtioNetDev(); }
  VirtioNetBackend* VirtioNet() noexcept { return virtio_host_->VirtioNet(); }
  const VirtioNetBackend* VirtioNet() const noexcept { return virtio_host_->VirtioNet(); }

  VirtioTransport* VirtioGpuDev() noexcept { return virtio_host_->VirtioGpuDev(); }
  const VirtioTransport* VirtioGpuDev() const noexcept { return virtio_host_->VirtioGpuDev(); }
  VirtioGpuBackend* VirtioGpu() noexcept { return virtio_host_->VirtioGpu(); }
  const VirtioGpuBackend* VirtioGpu() const noexcept { return virtio_host_->VirtioGpu(); }

  VirtioTransport* VirtioKeyboardDev() noexcept { return virtio_host_->VirtioKeyboardDev(); }
  const VirtioTransport* VirtioKeyboardDev() const noexcept {
    return virtio_host_->VirtioKeyboardDev();
  }
  VirtioInputBackend* VirtioKeyboard() noexcept { return virtio_host_->VirtioKeyboard(); }
  const VirtioInputBackend* VirtioKeyboard() const noexcept {
    return virtio_host_->VirtioKeyboard();
  }

  VirtioTransport* VirtioTabletDev() noexcept { return virtio_host_->VirtioTabletDev(); }
  const VirtioTransport* VirtioTabletDev() const noexcept {
    return virtio_host_->VirtioTabletDev();
  }
  VirtioInputBackend* VirtioTablet() noexcept { return virtio_host_->VirtioTablet(); }
  const VirtioInputBackend* VirtioTablet() const noexcept { return virtio_host_->VirtioTablet(); }

  VirtioTransport* VirtioSndDev() noexcept { return virtio_host_->VirtioSndDev(); }
  const VirtioTransport* VirtioSndDev() const noexcept { return virtio_host_->VirtioSndDev(); }
  VirtioSndBackend* VirtioSnd() noexcept { return virtio_host_->VirtioSnd(); }
  const VirtioSndBackend* VirtioSnd() const noexcept { return virtio_host_->VirtioSnd(); }

  const std::vector<VirtioTransport*>& VirtioTransports() const noexcept {
    return virtio_host_->VirtioTransports();
  }

  const PlatformBootInfo& BootInfo() const noexcept override { return boot_info_; }

 private:
  VirtBoard(AddressSpace bus, const PlatformBoardConfig& cfg, IsaConfig isa);
  Status LoadConfiguredBootImages();

  AddressSpace bus_;
  Clint clint_;
  // Declared BEFORE `rtc_`, `uart_`, and `virtio_host_` so every peripheral
  // holds a valid reference during initialization and reverse member destruction
  // drains all VirtIO backends strictly before `irq_ctrl_` and `bus_` tear down.
  std::unique_ptr<RiscvIrqController> irq_ctrl_;
  SifiveTest sifive_test_;
  GoldfishRtc rtc_;
  Uart16550 uart_;
  virt_map::AiaMode aia_mode_ = virt_map::AiaMode::NONE;
  std::unique_ptr<VirtioBoardHost> virtio_host_;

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
