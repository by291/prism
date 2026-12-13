// =============================================================================
// hw/sifive/sifive_otp.cpp — SiFive FU540-C000 OTP Implementation
// =============================================================================

#include "hw/sifive/sifive_otp.hpp"

#include <cstdint>

namespace prism {

SifiveOtp::SifiveOtp(uint32_t serial) : serial_(serial) {
  Reset();
}

uint64_t SifiveOtp::Read(uint64_t offset, uint8_t size) {
  if (size != 4U || (offset & 3ULL) != 0ULL || offset >= kSize) {
    return 0ULL;
  }

  std::lock_guard<std::mutex> lock(mu_);

  switch (offset) {
    case kRegPa:
      return static_cast<uint64_t>(pa_);
    case kRegPaio:
      return static_cast<uint64_t>(paio_);
    case kRegPas:
      return static_cast<uint64_t>(pas_);
    case kRegPce:
      return static_cast<uint64_t>(pce_);
    case kRegPprog:
      return static_cast<uint64_t>(pprog_);
    case kRegPtrim:
      return static_cast<uint64_t>(ptrim_);
    case kRegPwe:
      return static_cast<uint64_t>(pwe_);
    case kRegPdin:
      return static_cast<uint64_t>(pdin_);
    case kRegPdout:
      if (pce_ != 0U && pwe_ == 0U && pa_ < kNumFuses) {
        return static_cast<uint64_t>(fuse_[pa_]);
      }
      return 0xFFULL;
    case kRegRsctrl:
      return static_cast<uint64_t>(rsctrl_);
    default:
      return 0ULL;
  }
}

uint64_t SifiveOtp::Peek(uint64_t offset, uint8_t size) {
  return Read(offset, size);
}

void SifiveOtp::Write(uint64_t offset, uint8_t size, uint64_t value) {
  if (size != 4U || (offset & 3ULL) != 0ULL || offset >= kSize) {
    return;
  }

  const uint32_t val32 = static_cast<uint32_t>(value);
  std::lock_guard<std::mutex> lock(mu_);

  switch (offset) {
    case kRegPa:
      pa_ = val32 & (kNumFuses - 1U);
      break;
    case kRegPaio:
      paio_ = val32 & 1U;
      break;
    case kRegPas:
      pas_ = val32 & 1U;
      break;
    case kRegPce:
      pce_ = val32 & 1U;
      break;
    case kRegPprog:
      pprog_ = val32 & 1U;
      break;
    case kRegPtrim:
      ptrim_ = val32 & 1U;
      break;
    case kRegPwe:
      pwe_ = val32 & 1U;
      break;
    case kRegPdin:
      pdin_ = val32;
      break;
    case kRegRsctrl:
      rsctrl_ = val32 & 0x7U;
      break;
    default:
      break;
  }
}

void SifiveOtp::Reset() {
  std::lock_guard<std::mutex> lock(mu_);

  pa_ = 0U;
  paio_ = 0U;
  pas_ = 0U;
  pce_ = 0U;
  pprog_ = 0U;
  ptrim_ = 0U;
  pwe_ = 0U;
  pdin_ = 0U;
  rsctrl_ = 0U;

  // Match QEMU `hw/misc/sifive_u_otp.c`: unprogrammed fuses read `0xFFFF_FFFF`
  // with board serial and bitwise-inverted serial programmed at `0xFC`/`0xFD`.
  fuse_.fill(0xFFFF'FFFFU);
  fuse_[kSerialWordIdx] = serial_;
  fuse_[kSerialInvWordIdx] = ~serial_;
}

}  // namespace prism
