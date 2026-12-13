#pragma once

// =============================================================================
// machine/sifive_u_board.hpp — SiFive HiFive Unleashed (FU540-C000) Platform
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
//       * CLINT:  `0x0200_0000` (64 KiB, 1 MHz timebase)
//       * CCache: `0x0201_0000` (4 KiB, L2 composable cache controller)
//       * PLIC:   `0x0C00_0000` (64 MiB, 53 sources, `HART0_M_ONLY` layout)
//       * PRCI:   `0x1000_0000` (4 KiB, oscillator & PLL clocks)
//       * UART0:  `0x1001_0000` (4 KiB, PLIC IRQ 4, primary `/dev/ttySIF0`)
//       * UART1:  `0x1001_1000` (4 KiB, PLIC IRQ 5, secondary `/dev/ttySIF1`)
//       * GPIO:   `0x1006_0000` (4 KiB, PLIC IRQs 7..22; pin 10 active-low
//                 warm reset, pin 11 active-low poweroff with external pull-ups)
//       * OTP:    `0x1007_0000` (4 KiB, board serial eFuse)
//       * DRAM:   `0x8000_0000` (`ram_mb` MiB)
//   - Firmware boot pins OpenSBI `FwDynamicInfo::boot_hart = 1ULL` so Hart 0
//     (E51) never enters S-mode, and emits a FU540 DTB via `BuildSifiveUFdt`.
// =============================================================================

#include <cstdint>
#include <memory>
#include <string>
#include <string_view>

#include "core/isa_config.hpp"
#include "core/sifive_u_map.hpp"
#include "core/status.hpp"
#include "devices/clint.hpp"
#include "devices/plic.hpp"
#include "devices/sifive_ccache.hpp"
#include "devices/sifive_gpio.hpp"
#include "devices/sifive_otp.hpp"
#include "devices/sifive_prci.hpp"
#include "devices/sifive_uart.hpp"
#include "machine/platform_board.hpp"
#include "mmu/address_space.hpp"

namespace prism {

// SiFive HiFive Unleashed (`sifive_u` / FU540-C000) hardware platform board.
class SifiveUBoard final : public PlatformBoard {
 public:
  // Creates a complete SiFive FU540 board from `cfg` and loads configured
  // ELF64 or OpenSBI + Linux + initrd boot images into DRAM.
  static Result<std::unique_ptr<SifiveUBoard>> Create(const PlatformBoardConfig& cfg);

  ~SifiveUBoard() override = default;

  SifiveUBoard(const SifiveUBoard&) = delete;
  SifiveUBoard& operator=(const SifiveUBoard&) = delete;

  BoardKind Kind() const noexcept override { return BoardKind::SIFIVE_U; }
  std::string_view Name() const noexcept override { return "sifive_u"; }
  uint32_t HartCount() const noexcept override { return num_harts_; }

  // Persistent per-hart ISA profiles: Hart 0 = E51 M-only, Harts 1..N-1 = U54 Sv39.
  const IsaConfig& HartIsa(uint32_t hart_id) const noexcept override {
    return (hart_id == sifive_u_map::kMonitorHartId) ? e51_isa_ : u54_isa_;
  }
  uint8_t HartIsaProfile(uint32_t hart_id) const noexcept override {
    return (hart_id == sifive_u_map::kMonitorHartId) ? 0U : 1U;
  }
  uint32_t PrimaryAppHartId() const noexcept override { return sifive_u_map::kFirstAppHartId; }
  std::string_view DefaultBootCmdline() const noexcept override {
    return "console=ttySIF0 earlycon=sbi";
  }

  AddressSpace& Bus() noexcept override { return bus_; }
  const AddressSpace& Bus() const noexcept override { return bus_; }

  Clint& ClintDev() noexcept override { return clint_; }
  const Clint& ClintDev() const noexcept override { return clint_; }

  PlatformIrqController& IrqCtrl() noexcept override { return plic_; }
  const PlatformIrqController& IrqCtrl() const noexcept override { return plic_; }

  ConsoleDevice* PrimaryConsole() noexcept override { return &uart0_; }
  const ConsoleDevice* PrimaryConsole() const noexcept override { return &uart0_; }

  void SyncHartIrqLines(uint32_t hart_id, CsrBank& csrs) const noexcept override;

  void ResetDevices() override;
  Status ReloadBootImages() override;
  const PlatformBootInfo& BootInfo() const noexcept override { return boot_info_; }

  // Direct device accessors for unit tests.
  SifiveUart& Uart0() noexcept { return uart0_; }
  SifiveUart& Uart1() noexcept { return uart1_; }
  SifiveGpio& Gpio() noexcept { return gpio_; }
  SifivePrci& Prci() noexcept { return prci_; }
  SifiveOtp& Otp() noexcept { return otp_; }
  SifiveCCache& CCache() noexcept { return ccache_; }
  Plic& PlicDev() noexcept { return plic_; }

 private:
  SifiveUBoard(AddressSpace bus, const PlatformBoardConfig& cfg, IsaConfig e51_isa,
               IsaConfig u54_isa);
  Status LoadConfiguredBootImages();

  AddressSpace bus_;
  Clint clint_;
  // Declared BEFORE `uart0_`, `uart1_`, and `gpio_` so every peripheral holds
  // a valid `PlatformIrqController&` throughout its lifetime.
  Plic plic_;
  SifiveCCache ccache_;
  SifivePrci prci_;
  SifiveUart uart0_;
  SifiveUart uart1_;
  SifiveGpio gpio_;
  SifiveOtp otp_;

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
