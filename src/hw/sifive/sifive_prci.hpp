#pragma once

// =============================================================================
// hw/sifive/sifive_prci.hpp — SiFive FU540-C000 PRCI Clock & Reset Controller
// =============================================================================
//
// Models the SiFive FU540-C000 Power, Reset, Clock, Interrupt (PRCI) block
// mapped at `0x1000_0000` (4 KiB), compatible with QEMU `hw/misc/sifive_u_prci.c`,
// OpenSBI, and Linux `drivers/clk/sifive/fu540-prci.c`:
//   - `0x00` `hfxosccfg`     (reset `0xC000_0000`: `EN=1`, `RDY=1`)
//   - `0x04` `corepllcfg0`   (reset `0x8211_0EC0`: `LOCK=1`, 1 GHz FU540 PLL)
//   - `0x0C` `ddrpllcfg0`    (reset `0x8211_0EC0`: `LOCK=1`)
//   - `0x10` `ddrpllcfg1`    (reset `0x0000_0000`)
//   - `0x1C` `gemgxlpllcfg0` (reset `0x8211_0EC0`: `LOCK=1`)
//   - `0x20` `gemgxlpllcfg1` (reset `0x0000_0000`)
//   - `0x24` `coreclksel`    (reset `0x0000_0000`)
//   - `0x28` `devicesresetreg` (reset `0x0000_0000`)
//   - `0x2C` `clkmuxstatus`  (reset `0x0000_0000`)
//   - `0xF0` `procmondbg`    (reset `0x0000_0000`)
//
// Hardware oscillator ready (`HFXOSCRDY`, bit 31) and PLL lock bits (`PLLLOCK`,
// bit 31) remain asserted on read so firmware and Linux CCF drivers complete
// clock setup instantaneously without polling timeouts.
// =============================================================================

#include <cstdint>
#include <mutex>

#include "core/mmio_device.hpp"

namespace prism {

// SiFive FU540-C000 PRCI clock and reset controller (`0x1000_0000`, 4 KiB).
class SifivePrci final : public Device {
 public:
  static constexpr uint64_t kSize = 0x1000ULL;

  // FU540 PRCI 32-bit register offsets (FU540-C000 Manual §7).
  static constexpr uint64_t kRegHfxoscCfg = 0x00ULL;
  static constexpr uint64_t kRegCorePllCfg0 = 0x04ULL;
  static constexpr uint64_t kRegDdrPllCfg0 = 0x0CULL;
  static constexpr uint64_t kRegDdrPllCfg1 = 0x10ULL;
  static constexpr uint64_t kRegGemgxlPllCfg0 = 0x1CULL;
  static constexpr uint64_t kRegGemgxlPllCfg1 = 0x20ULL;
  static constexpr uint64_t kRegCoreClkSel = 0x24ULL;
  static constexpr uint64_t kRegDevicesReset = 0x28ULL;
  static constexpr uint64_t kRegClkMuxStatus = 0x2CULL;
  static constexpr uint64_t kRegProcMonCfg = 0xF0ULL;

  // Status / reset defaults matching QEMU `hw/misc/sifive_u_prci.c`.
  static constexpr uint32_t kHfxoscEn = 1U << 30;
  static constexpr uint32_t kHfxoscRdy = 1U << 31;
  static constexpr uint32_t kPllLock = 1U << 31;
  static constexpr uint32_t kResetHfxoscCfg = kHfxoscRdy | kHfxoscEn;
  static constexpr uint32_t kResetPllCfg0 = 0x8211'0EC0U;

  SifivePrci() = default;

  uint64_t Read(uint64_t offset, uint8_t size) override;
  uint64_t Peek(uint64_t offset, uint8_t size) override;
  void Write(uint64_t offset, uint8_t size, uint64_t value) override;
  void Reset() override;

 private:
  mutable std::mutex mu_;
  uint32_t hfxosccfg_ = kResetHfxoscCfg;
  uint32_t corepllcfg0_ = kResetPllCfg0;
  uint32_t ddrpllcfg0_ = kResetPllCfg0;
  uint32_t ddrpllcfg1_ = 0U;
  uint32_t gemgxlpllcfg0_ = kResetPllCfg0;
  uint32_t gemgxlpllcfg1_ = 0U;
  uint32_t coreclksel_ = 0U;
  uint32_t devicesreset_ = 0U;
  uint32_t clkmuxstatus_ = 0U;
  uint32_t procmondbg_ = 0U;
};

}  // namespace prism
