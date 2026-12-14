// =============================================================================
// hw/sifive/sifive_pwm.cpp — SiFive FU540-C000 PWM Controller Implementation
// =============================================================================

#include "hw/sifive/sifive_pwm.hpp"

#include <chrono>
#include <cstdint>

namespace prism {

SifivePwm::SifivePwm(PlatformIrqController& irq_ctrl, uint32_t irq_base, uint64_t clock_hz)
    : irq_ctrl_(irq_ctrl),
      irq_base_(irq_base),
      clock_hz_(clock_hz != 0ULL ? clock_hz : kDefaultClockHz) {}

uint32_t SifivePwm::ScaledCountLocked() const noexcept {
  const uint32_t scale = cfg_ & kCfgScaleMask;
  return (count_ >> scale) & kScaledMask;
}

void SifivePwm::AdvanceLocked(Clock::time_point now) noexcept {
  const bool enabled = ((cfg_ & (kCfgEnAlways | kCfgEnOneshot)) != 0U);
  if (!enabled) {
    last_update_ = now;
    return;
  }

  if (now <= last_update_) {
    return;
  }

  const auto elapsed_ns =
      std::chrono::duration_cast<std::chrono::nanoseconds>(now - last_update_).count();
  last_update_ = now;
  if (elapsed_ns <= 0) {
    return;
  }

  // Convert host nanoseconds to nominal `tlclk` ticks using portable standard
  // C++20 64-bit arithmetic (no `__int128` extension): `rem_ns < 1e9` and
  // `hz_mod < 1e9`, so `rem_ns * hz_mod < 1e18 < UINT64_MAX`.
  constexpr uint64_t kNsPerSec = 1'000'000'000ULL;
  const uint64_t ns = static_cast<uint64_t>(elapsed_ns);
  const uint64_t secs = ns / kNsPerSec;
  const uint64_t rem_ns = ns % kNsPerSec;
  const uint64_t hz_div = clock_hz_ / kNsPerSec;
  const uint64_t hz_mod = clock_hz_ % kNsPerSec;
  const uint64_t raw_ticks = secs * clock_hz_ + rem_ns * hz_div + (rem_ns * hz_mod) / kNsPerSec;
  const uint32_t scale = cfg_ & kCfgScaleMask;
  const uint64_t period_ticks = ((cfg_ & kCfgZeroCmp) != 0U)
                                    ? (static_cast<uint64_t>(cmp_[0] + 1U) << scale)
                                    : (uint64_t{1} << 31U);

  const uint64_t next_total =
      static_cast<uint64_t>(count_) + static_cast<uint64_t>(raw_ticks % period_ticks);
  const bool wrapped = (raw_ticks >= period_ticks) || (next_total >= period_ticks);

  if (wrapped) {
    if ((cfg_ & kCfgEnOneshot) != 0U) {
      // One-shot mode stops cleanly at the wrap boundary and clears `enoneshot`.
      count_ = 0U;
      cfg_ &= ~kCfgEnOneshot;
    } else {
      count_ = static_cast<uint32_t>(next_total % period_ticks) & kCountMask;
    }

    // Any comparator with `cmp[i] <= max_period` was crossed during a full wrap.
    for (uint32_t i = 0U; i < kNumComparators; ++i) {
      cfg_ |= (1U << (kCfgCmpIpShift + i));
    }
  } else {
    count_ = static_cast<uint32_t>(next_total) & kCountMask;
  }
}

void SifivePwm::EvaluateComparatorsLocked() noexcept {
  const uint32_t pwms = ScaledCountLocked();
  const bool sticky = (cfg_ & kCfgSticky) != 0U;

  for (uint32_t i = 0U; i < kNumComparators; ++i) {
    const uint32_t ip_bit = 1U << (kCfgCmpIpShift + i);
    if (pwms >= static_cast<uint32_t>(cmp_[i])) {
      cfg_ |= ip_bit;
    } else if (!sticky) {
      cfg_ &= ~ip_bit;
    }
  }
}

void SifivePwm::SyncIrqsLocked() {
  for (uint32_t i = 0U; i < kNumComparators; ++i) {
    const bool pending = (cfg_ & (1U << (kCfgCmpIpShift + i))) != 0U;
    if (pending != irq_asserted_[i]) {
      irq_asserted_[i] = pending;
      irq_ctrl_.SetIrq(irq_base_ + i, pending);
    }
  }
}

uint64_t SifivePwm::Read(uint64_t offset, uint8_t size) {
  if (size != 4U || (offset & 3ULL) != 0ULL || offset >= kSize) {
    return 0ULL;
  }

  std::lock_guard<std::mutex> lock(mu_);
  AdvanceLocked(Clock::now());
  EvaluateComparatorsLocked();
  SyncIrqsLocked();

  switch (offset) {
    case kRegCfg:
      return static_cast<uint64_t>(cfg_);
    case kRegCount:
      return static_cast<uint64_t>(count_);
    case kRegScaled:
      return static_cast<uint64_t>(ScaledCountLocked());
    case kRegCmp0:
      return static_cast<uint64_t>(cmp_[0]);
    case kRegCmp1:
      return static_cast<uint64_t>(cmp_[1]);
    case kRegCmp2:
      return static_cast<uint64_t>(cmp_[2]);
    case kRegCmp3:
      return static_cast<uint64_t>(cmp_[3]);
    default:
      return 0ULL;
  }
}

uint64_t SifivePwm::Peek(uint64_t offset, uint8_t size) {
  if (size != 4U || (offset & 3ULL) != 0ULL || offset >= kSize) {
    return 0ULL;
  }

  // Strictly side-effect-free inspection for GDB / debuggers.
  std::lock_guard<std::mutex> lock(mu_);
  switch (offset) {
    case kRegCfg:
      return static_cast<uint64_t>(cfg_);
    case kRegCount:
      return static_cast<uint64_t>(count_);
    case kRegScaled:
      return static_cast<uint64_t>(ScaledCountLocked());
    case kRegCmp0:
      return static_cast<uint64_t>(cmp_[0]);
    case kRegCmp1:
      return static_cast<uint64_t>(cmp_[1]);
    case kRegCmp2:
      return static_cast<uint64_t>(cmp_[2]);
    case kRegCmp3:
      return static_cast<uint64_t>(cmp_[3]);
    default:
      return 0ULL;
  }
}

void SifivePwm::Write(uint64_t offset, uint8_t size, uint64_t value) {
  if (size != 4U || (offset & 3ULL) != 0ULL || offset >= kSize) {
    return;
  }

  const uint32_t val32 = static_cast<uint32_t>(value);
  std::lock_guard<std::mutex> lock(mu_);
  AdvanceLocked(Clock::now());

  switch (offset) {
    case kRegCfg: {
      // Preserve existing sticky IP bits only where written as 1 (per FU540
      // Manual §18.4: writing 0 to `pwmcmpXip` clears sticky pending bits).
      const uint32_t preserved_ip = (cfg_ & val32) & kCfgCmpIpMask;
      cfg_ = (val32 & kCfgWritableMask) | preserved_ip;
      last_update_ = Clock::now();
      break;
    }
    case kRegCount:
      count_ = val32 & kCountMask;
      last_update_ = Clock::now();
      break;
    case kRegCmp0:
      cmp_[0] = static_cast<uint16_t>(val32 & kScaledMask);
      break;
    case kRegCmp1:
      cmp_[1] = static_cast<uint16_t>(val32 & kScaledMask);
      break;
    case kRegCmp2:
      cmp_[2] = static_cast<uint16_t>(val32 & kScaledMask);
      break;
    case kRegCmp3:
      cmp_[3] = static_cast<uint16_t>(val32 & kScaledMask);
      break;
    default:
      break;
  }

  EvaluateComparatorsLocked();
  SyncIrqsLocked();
}

void SifivePwm::Reset() {
  std::lock_guard<std::mutex> lock(mu_);
  cfg_ = 0U;
  count_ = 0U;
  cmp_.fill(0U);
  last_update_ = Clock::now();
  SyncIrqsLocked();
}

}  // namespace prism
