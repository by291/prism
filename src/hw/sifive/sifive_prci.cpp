// =============================================================================
// hw/sifive/sifive_prci.cpp — SiFive FU540-C000 PRCI Implementation
// =============================================================================

#include "hw/sifive/sifive_prci.hpp"

#include <cstdint>

namespace prism {

uint64_t SifivePrci::Read(uint64_t offset, uint8_t size) {
  if (size != 4U || (offset & 3ULL) != 0ULL || offset >= kSize) {
    return 0ULL;
  }

  std::lock_guard<std::mutex> lock(mu_);

  switch (offset) {
    case kRegHfxoscCfg:
      return static_cast<uint64_t>(hfxosccfg_);
    case kRegCorePllCfg0:
      return static_cast<uint64_t>(corepllcfg0_);
    case kRegDdrPllCfg0:
      return static_cast<uint64_t>(ddrpllcfg0_);
    case kRegDdrPllCfg1:
      return static_cast<uint64_t>(ddrpllcfg1_);
    case kRegGemgxlPllCfg0:
      return static_cast<uint64_t>(gemgxlpllcfg0_);
    case kRegGemgxlPllCfg1:
      return static_cast<uint64_t>(gemgxlpllcfg1_);
    case kRegCoreClkSel:
      return static_cast<uint64_t>(coreclksel_);
    case kRegDevicesReset:
      return static_cast<uint64_t>(devicesreset_);
    case kRegClkMuxStatus:
      return static_cast<uint64_t>(clkmuxstatus_);
    case kRegProcMonCfg:
      return static_cast<uint64_t>(procmondbg_);
    default:
      return 0ULL;
  }
}

uint64_t SifivePrci::Peek(uint64_t offset, uint8_t size) {
  // All PRCI register reads are strictly side-effect-free.
  return Read(offset, size);
}

void SifivePrci::Write(uint64_t offset, uint8_t size, uint64_t value) {
  if (size != 4U || (offset & 3ULL) != 0ULL || offset >= kSize) {
    return;
  }

  const uint32_t val32 = static_cast<uint32_t>(value);
  std::lock_guard<std::mutex> lock(mu_);

  switch (offset) {
    case kRegHfxoscCfg:
      hfxosccfg_ = (val32 & ~kHfxoscRdy) | ((val32 & kHfxoscEn) != 0U ? kHfxoscRdy : 0U);
      break;
    case kRegCorePllCfg0:
      corepllcfg0_ = val32 | kPllLock;
      break;
    case kRegDdrPllCfg0:
      ddrpllcfg0_ = val32 | kPllLock;
      break;
    case kRegDdrPllCfg1:
      ddrpllcfg1_ = val32;
      break;
    case kRegGemgxlPllCfg0:
      gemgxlpllcfg0_ = val32 | kPllLock;
      break;
    case kRegGemgxlPllCfg1:
      gemgxlpllcfg1_ = val32;
      break;
    case kRegCoreClkSel:
      coreclksel_ = val32;
      break;
    case kRegDevicesReset:
      devicesreset_ = val32;
      break;
    case kRegClkMuxStatus:
      clkmuxstatus_ = val32;
      break;
    case kRegProcMonCfg:
      procmondbg_ = val32;
      break;
    default:
      break;
  }
}

void SifivePrci::Reset() {
  std::lock_guard<std::mutex> lock(mu_);
  hfxosccfg_ = kResetHfxoscCfg;
  corepllcfg0_ = kResetPllCfg0;
  ddrpllcfg0_ = kResetPllCfg0;
  ddrpllcfg1_ = 0U;
  gemgxlpllcfg0_ = kResetPllCfg0;
  gemgxlpllcfg1_ = 0U;
  coreclksel_ = 0U;
  devicesreset_ = 0U;
  clkmuxstatus_ = 0U;
  procmondbg_ = 0U;
}

}  // namespace prism
