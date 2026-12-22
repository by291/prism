#pragma once

// =============================================================================
// machine/boards/sifive_u/sifive_u_board.hpp — SiFive HiFive Unleashed (FU540-C000) Platform
// =============================================================================
//
// Implements `PlatformBoard` for the SiFive HiFive Unleashed (`sifive_u`) SoC,
// matching QEMU `hw/riscv/sifive_u.c` and the SiFive FU540-C000 Manual:
//   - Heterogeneous `2..5` hart topology:
//       * Hart 0:      E51 M-only monitor (`rv64imac_zicsr_zifencei_zicntr`,
//                      `!HasSupervisor`, `MaxSatpMode = 0`, `isa_profile = 0`)
//       * Harts 1..N-1: U54 application cores (`rv64gc*`, `HasSupervisor`,
//                      `MaxSatpMode = 8` / Sv39 ceiling, `isa_profile = 1`)
//   - Physical memory map (`prism::sifive_u_map`):
//       * CLINT:   `0x0200_0000` (64 KiB, 1 MHz timebase)
//       * CCache:  `0x0201_0000` (4 KiB, L2 composable cache controller)
//       * PDMA:    `0x0300_0000` (1 MiB, 4-channel memcpy DMA, IRQs 23..30)
//       * L2 LIM:  `0x0800_0000` (1.875 MiB lazy-allocated SRAM)
//       * PLIC:    `0x0C00_0000` (64 MiB, 53 sources, `HART0_M_ONLY` layout)
//       * PRCI:    `0x1000_0000` (4 KiB, oscillator & PLL clocks)
//       * UART0/1: `0x1001_0000` / `0x1001_1000` (IRQs 4 & 5, `/dev/ttySIF0..1`)
//       * PWM0/1:  `0x1002_0000` / `0x1002_1000` (IRQs 42..49)
//       * QSPI0:   `0x1004_0000` (IRQ 51, 32 MiB IS25WP256 SPI NOR Flash)
//       * QSPI2:   `0x1005_0000` (IRQ 6, `mmc-spi-slot` SD card for `--drive`)
//       * GPIO:    `0x1006_0000` (4 KiB, PLIC IRQs 7..22; pin 10 reset, pin 11 poweroff)
//       * OTP:     `0x1007_0000` (4 KiB, board serial eFuse)
//       * GEM:     `0x1009_0000` (8 KiB, IRQ 53, Cadence GEM + MDIO PHY)
//       * GEMGXL:  `0x100A_0000` (4 KiB, TX clock selector)
//       * DRAM:    `0x8000_0000` (`ram_mb` MiB)
//   - Firmware boot pins OpenSBI `FwDynamicInfo::boot_hart = 1ULL` so Hart 0
//     (E51) never enters S-mode, and emits a FU540 DTB via `BuildSifiveUFdt`.
// =============================================================================

#include <cstdint>
#include <memory>
#include <string>
#include <string_view>

#include "core/arch/riscv/isa_config.hpp"
#include "core/mmu/address_space.hpp"
#include "core/status.hpp"
#include "hw/intc/clint.hpp"
#include "hw/intc/plic.hpp"
#include "hw/sifive/cadence_gem.hpp"
#include "hw/sifive/sd_spi_card.hpp"
#include "hw/sifive/sifive_ccache.hpp"
#include "hw/sifive/sifive_gpio.hpp"
#include "hw/sifive/sifive_lim_sram.hpp"
#include "hw/sifive/sifive_otp.hpp"
#include "hw/sifive/sifive_pdma.hpp"
#include "hw/sifive/sifive_prci.hpp"
#include "hw/sifive/sifive_pwm.hpp"
#include "hw/sifive/sifive_qspi.hpp"
#include "hw/sifive/sifive_uart.hpp"
#include "hw/sifive/spi_nor_flash.hpp"
#include "machine/boards/sifive_u/sifive_u_map.hpp"
#include "machine/platform_board.hpp"

namespace prism {

class CsrBank;

// SiFive HiFive Unleashed (`sifive_u` / FU540-C000) hardware platform board.
class SifiveUBoard final : public PlatformBoard {
 public:
  // Declarative board metadata & board-owned option validator.
  static const BoardDescriptor& Descriptor() noexcept;
  static Status ValidateConfig(const MachineConfig& cfg);

  // Creates a complete SiFive FU540 board from `cfg` and loads configured
  // ELF64 or OpenSBI + Linux + initrd boot images into DRAM.
  static Result<std::unique_ptr<SifiveUBoard>> Create(const PlatformBoardConfig& cfg);

  ~SifiveUBoard() override = default;

  SifiveUBoard(const SifiveUBoard&) = delete;
  SifiveUBoard& operator=(const SifiveUBoard&) = delete;

  GuestArch Arch() const noexcept override { return GuestArch::RISCV64; }
  BoardKind Kind() const noexcept override { return BoardKind::SIFIVE_U; }
  std::string_view Name() const noexcept override { return "sifive_u"; }
  uint32_t CpuCount() const noexcept override { return num_harts_; }
  uint8_t CpuIsaProfile(uint32_t cpu_id) const noexcept override {
    return (cpu_id == sifive_u_map::kMonitorHartId) ? 0U : 1U;
  }
  uint32_t PrimaryAppCpuId() const noexcept override { return sifive_u_map::kFirstAppHartId; }
  std::string_view DefaultBootCmdline() const noexcept override {
    return "console=ttySIF0 earlycon=sbi";
  }

  AddressSpace& Bus() noexcept override { return bus_; }
  const AddressSpace& Bus() const noexcept override { return bus_; }

  ConsoleDevice* PrimaryConsole() noexcept override { return &uart0_; }
  const ConsoleDevice* PrimaryConsole() const noexcept override { return &uart0_; }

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
  const IsaConfig& HartIsa(uint32_t hart_id) const noexcept {
    return (hart_id == sifive_u_map::kMonitorHartId) ? e51_isa_ : u54_isa_;
  }
  Clint& ClintDev() noexcept { return clint_; }
  const Clint& ClintDev() const noexcept { return clint_; }
  PlatformIrqController& IrqCtrl() noexcept { return plic_; }
  const PlatformIrqController& IrqCtrl() const noexcept { return plic_; }
  void SyncHartIrqLines(uint32_t hart_id, CsrBank& csrs) const noexcept;
  void BindHostBackends(NetBackend* net_backend, DisplaySink* display_sink) override;

  void ResetDevices() override;
  Status ReloadBootImages() override;
  bool HasHostExitHook(bool enable_htif) const noexcept override {
    return enable_htif && boot_info_.tohost_addr.has_value();
  }
  bool PollHostExit(bool enable_htif, int& exit_code_out) const noexcept override;
  const PlatformBootInfo& BootInfo() const noexcept override { return boot_info_; }

  // Direct device accessors for unit tests.
  SifiveUart& Uart0() noexcept { return uart0_; }
  SifiveUart& Uart1() noexcept { return uart1_; }
  SifiveGpio& Gpio() noexcept { return gpio_; }
  SifivePrci& Prci() noexcept { return prci_; }
  SifiveOtp& Otp() noexcept { return otp_; }
  SifiveCCache& CCache() noexcept { return ccache_; }
  SifiveLimSram& LimSram() noexcept { return lim_sram_; }
  SifivePdma& Pdma() noexcept { return pdma_; }
  SifivePwm& Pwm0() noexcept { return pwm0_; }
  SifivePwm& Pwm1() noexcept { return pwm1_; }
  SifiveQspi& Qspi0() noexcept { return qspi0_; }
  SifiveQspi& Qspi2() noexcept { return qspi2_; }
  CadenceGem& Gem() noexcept { return gem_; }
  SifiveGemGxl& GemGxl() noexcept { return gem_gxl_; }
  Plic& PlicDev() noexcept { return plic_; }

 private:
  SifiveUBoard(AddressSpace bus, const PlatformBoardConfig& cfg, IsaConfig e51_isa,
               IsaConfig u54_isa, std::unique_ptr<SdSpiCard> sd_card);
  Status LoadConfiguredBootImages();

  AddressSpace bus_;
  Clint clint_;
  // Declared BEFORE all IRQ-raising and SPI peripherals so every device holds
  // valid `AddressSpace&`, `PlatformIrqController&`, and `SpiSlave*` references
  // throughout its full lifetime.
  Plic plic_;
  SifiveCCache ccache_;
  SifiveLimSram lim_sram_;
  SifivePdma pdma_;
  SifivePrci prci_;
  SifiveUart uart0_;
  SifiveUart uart1_;
  SifivePwm pwm0_;
  SifivePwm pwm1_;
  SpiNorFlash nor_flash_;
  std::unique_ptr<SdSpiCard> sd_card_;
  SifiveQspi qspi0_;
  SifiveQspi qspi2_;
  SifiveGpio gpio_;
  SifiveOtp otp_;
  CadenceGem gem_;
  SifiveGemGxl gem_gxl_;

  uint32_t num_harts_ = sifive_u_map::kDefaultHarts;
  IsaConfig e51_isa_;
  IsaConfig u54_isa_;
  std::string bios_path_;
  std::string kernel_path_;
  std::string initrd_path_;
  std::string cmdline_;
  std::string dtb_dump_path_;

  PlatformBootInfo boot_info_{};
};

}  // namespace prism
