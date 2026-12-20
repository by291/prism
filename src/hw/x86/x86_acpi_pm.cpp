// =============================================================================
// hw/x86/x86_acpi_pm.cpp — Q35 ACPI PM & 8254 PIT Ch2 Stub Implementation
// =============================================================================

#include "hw/x86/x86_acpi_pm.hpp"

#include <cstdint>
#include <utility>

namespace prism {
namespace {

constexpr bool IsValidPortSize(uint8_t size) noexcept {
  return size == 1U || size == 2U || size == 4U;
}

uint64_t ScaleTicks(uint64_t ticks, uint64_t target_hz, uint64_t freq_hz) noexcept {
  if (freq_hz == 0ULL) {
    return 0ULL;
  }
#if defined(__SIZEOF_INT128__)
  const __uint128_t num = static_cast<__uint128_t>(ticks) * static_cast<__uint128_t>(target_hz);
  return static_cast<uint64_t>(num / static_cast<__uint128_t>(freq_hz));
#else
  const uint64_t q = ticks / freq_hz;
  const uint64_t r = ticks % freq_hz;
  return q * target_hz + (r * target_hz) / freq_hz;
#endif
}

}  // namespace

X86AcpiPm::X86AcpiPm(CounterNowFn counter_now_fn, uint64_t counter_freq_hz, PoweroffFn on_poweroff)
    : counter_now_fn_(std::move(counter_now_fn)),
      counter_freq_hz_(counter_freq_hz == 0ULL ? 1ULL : counter_freq_hz),
      on_poweroff_(std::move(on_poweroff)),
      pm_view_(*this),
      pit_view_(*this),
      port_b_view_(*this) {}

uint64_t X86AcpiPm::SampleCounterUnlocked() const {
  return counter_now_fn_ ? counter_now_fn_() : 0ULL;
}

uint32_t X86AcpiPm::ReadPm(uint16_t offset, uint8_t size) {
  if (!IsValidPortSize(size)) {
    return 0U;
  }

  // Sample monotonic counter outside `mu_` so multi-byte `PM_TMR` reads never
  // tear and lock nesting with the counter source is avoided.
  const uint32_t pm_tmr =
      static_cast<uint32_t>(ScaleTicks(SampleCounterUnlocked(), kPmTimerFreqHz, counter_freq_hz_));

  std::lock_guard<std::mutex> lock(mu_);
  uint32_t result = 0U;
  for (uint8_t i = 0U; i < size; ++i) {
    const uint32_t lane = static_cast<uint32_t>(offset) + i;
    uint32_t byte = 0U;
    if (lane < 2U) {
      byte = (pm1_sts_ >> (lane * 8U)) & 0xFFU;
    } else if (lane < 4U) {
      byte = (pm1_en_ >> ((lane - 2U) * 8U)) & 0xFFU;
    } else if (lane >= kRegPm1Cnt && lane < kRegPm1Cnt + 2U) {
      byte = (pm1_cnt_ >> ((lane - kRegPm1Cnt) * 8U)) & 0xFFU;
    } else if (lane >= kRegPmTmr && lane < kRegPmTmr + 4U) {
      byte = (pm_tmr >> ((lane - kRegPmTmr) * 8U)) & 0xFFU;
    }
    result |= byte << (i * 8U);
  }
  return result;
}

void X86AcpiPm::WritePm(uint16_t offset, uint8_t size, uint32_t value) {
  if (!IsValidPortSize(size)) {
    return;
  }

  PoweroffFn poweroff_cb;
  {
    std::lock_guard<std::mutex> lock(mu_);
    bool cnt_written = false;
    for (uint8_t i = 0U; i < size; ++i) {
      const uint32_t lane = static_cast<uint32_t>(offset) + i;
      const auto byte = static_cast<uint16_t>((value >> (i * 8U)) & 0xFFU);
      if (lane < 2U) {
        // `PM1_STS` is write-1-to-clear.
        pm1_sts_ &= static_cast<uint16_t>(~(byte << (lane * 8U)));
      } else if (lane < 4U) {
        const auto shift = static_cast<uint8_t>((lane - 2U) * 8U);
        pm1_en_ = static_cast<uint16_t>((pm1_en_ & ~(0xFFU << shift)) | (byte << shift));
      } else if (lane >= kRegPm1Cnt && lane < kRegPm1Cnt + 2U) {
        const auto shift = static_cast<uint8_t>((lane - kRegPm1Cnt) * 8U);
        pm1_cnt_ = static_cast<uint16_t>((pm1_cnt_ & ~(0xFFU << shift)) | (byte << shift));
        cnt_written = true;
      }
    }

    if (cnt_written && (pm1_cnt_ & kPm1CntSlpEn) != 0U &&
        ((pm1_cnt_ >> kPm1CntSlpTypShift) & kPm1CntSlpTypMask) == kSlpTypS5) {
      pm1_cnt_ &= static_cast<uint16_t>(~kPm1CntSlpEn);
      poweroff_cb = on_poweroff_;
    }
  }

  // Always invoke host poweroff callback strictly outside `mu_` so it can
  // safely call `Reset()` or interact with the board.
  if (poweroff_cb) {
    poweroff_cb(0);
  }
}

uint16_t X86AcpiPm::ComputePitCountLocked(size_t ch_idx, uint64_t now_ticks) const noexcept {
  const PitChannel& ch = pit_[ch_idx];
  if (!ch.has_reload || !ch.running || (ch_idx == 2U && (port_b_ & kPortBGate2) == 0U)) {
    return ch.reload;
  }

  const uint64_t period = (ch.reload == 0U) ? 65536ULL : static_cast<uint64_t>(ch.reload);
  const uint64_t elapsed_ticks =
      (now_ticks >= ch.start_ticks) ? (now_ticks - ch.start_ticks) : 0ULL;
  const uint64_t pit_elapsed = ScaleTicks(elapsed_ticks, kPitFreqHz, counter_freq_hz_);

  if (ch.mode == 2U || ch.mode == 3U) {
    return static_cast<uint16_t>((period - (pit_elapsed % period)) & 0xFFFFULL);
  }
  return static_cast<uint16_t>((period - (pit_elapsed % 65536ULL)) & 0xFFFFULL);
}

bool X86AcpiPm::ComputeOut2Locked(uint64_t now_ticks) const noexcept {
  const PitChannel& ch2 = pit_[2];
  if ((port_b_ & kPortBGate2) == 0U || !ch2.has_reload || !ch2.running) {
    return false;
  }
  const uint64_t period = (ch2.reload == 0U) ? 65536ULL : static_cast<uint64_t>(ch2.reload);
  const uint64_t elapsed_ticks =
      (now_ticks >= ch2.start_ticks) ? (now_ticks - ch2.start_ticks) : 0ULL;
  const uint64_t pit_elapsed = ScaleTicks(elapsed_ticks, kPitFreqHz, counter_freq_hz_);
  return pit_elapsed >= period;
}

uint32_t X86AcpiPm::ReadPit(uint16_t offset, uint8_t size, bool peek) {
  if (!IsValidPortSize(size)) {
    return 0U;
  }

  const uint64_t now_ticks = SampleCounterUnlocked();
  std::lock_guard<std::mutex> lock(mu_);
  uint32_t result = 0U;
  for (uint8_t i = 0U; i < size; ++i) {
    const uint32_t lane = static_cast<uint32_t>(offset) + i;
    uint8_t byte = 0xFFU;
    if (lane < 3U) {
      PitChannel& ch = pit_[lane];
      const uint16_t count =
          ch.count_latched ? ch.latched_count : ComputePitCountLocked(lane, now_ticks);
      if (ch.access_mode == 1U) {
        byte = static_cast<uint8_t>(count & 0xFFU);
        if (!peek) {
          ch.count_latched = false;
        }
      } else if (ch.access_mode == 2U) {
        byte = static_cast<uint8_t>((count >> 8) & 0xFFU);
        if (!peek) {
          ch.count_latched = false;
        }
      } else {
        if (!ch.read_high) {
          byte = static_cast<uint8_t>(count & 0xFFU);
          if (!peek) {
            ch.read_high = true;
          }
        } else {
          byte = static_cast<uint8_t>((count >> 8) & 0xFFU);
          if (!peek) {
            ch.read_high = false;
            ch.count_latched = false;
          }
        }
      }
    }
    result |= static_cast<uint32_t>(byte) << (i * 8U);
  }
  return result;
}

void X86AcpiPm::WritePit(uint16_t offset, uint8_t size, uint32_t value) {
  if (!IsValidPortSize(size)) {
    return;
  }

  const uint64_t now_ticks = SampleCounterUnlocked();
  std::lock_guard<std::mutex> lock(mu_);
  for (uint8_t i = 0U; i < size; ++i) {
    const uint32_t lane = static_cast<uint32_t>(offset) + i;
    const auto byte = static_cast<uint8_t>((value >> (i * 8U)) & 0xFFU);
    if (lane == 3U) {
      const uint8_t ch_idx = static_cast<uint8_t>((byte >> 6) & 3U);
      if (ch_idx == 3U) {
        continue;  // Read-back command not needed for calibration stub.
      }
      const uint8_t access = static_cast<uint8_t>((byte >> 4) & 3U);
      PitChannel& ch = pit_[ch_idx];
      if (access == 0U) {
        if (!ch.count_latched) {
          ch.latched_count = ComputePitCountLocked(ch_idx, now_ticks);
          ch.count_latched = true;
          ch.read_high = false;
        }
      } else {
        uint8_t mode = static_cast<uint8_t>((byte >> 1) & 7U);
        if (mode > 5U) {
          mode &= 3U;
        }
        ch.access_mode = access;
        ch.mode = mode;
        ch.read_high = false;
        ch.write_high = false;
        ch.count_latched = false;
        ch.running = false;
      }
    } else if (lane < 3U) {
      PitChannel& ch = pit_[lane];
      bool reload_complete = false;
      if (ch.access_mode == 1U) {
        ch.reload = byte;
        reload_complete = true;
      } else if (ch.access_mode == 2U) {
        ch.reload = static_cast<uint16_t>(static_cast<uint16_t>(byte) << 8);
        reload_complete = true;
      } else if (!ch.write_high) {
        ch.reload = static_cast<uint16_t>((ch.reload & 0xFF00U) | byte);
        ch.write_high = true;
      } else {
        ch.reload =
            static_cast<uint16_t>((ch.reload & 0x00FFU) | (static_cast<uint16_t>(byte) << 8));
        ch.write_high = false;
        reload_complete = true;
      }
      if (reload_complete) {
        ch.has_reload = true;
        ch.start_ticks = now_ticks;
        ch.running = (lane != 2U) || ((port_b_ & kPortBGate2) != 0U);
      }
    }
  }
}

uint32_t X86AcpiPm::ReadPortB(uint16_t offset, uint8_t size, bool peek) {
  if (!IsValidPortSize(size)) {
    return 0U;
  }

  const uint64_t now_ticks = SampleCounterUnlocked();
  std::lock_guard<std::mutex> lock(mu_);
  uint32_t result = 0U;
  for (uint8_t i = 0U; i < size; ++i) {
    const uint32_t lane = static_cast<uint32_t>(offset) + i;
    uint8_t byte = 0xFFU;
    if (lane == 0U) {
      if (!peek) {
        port_b_refresh_ = !port_b_refresh_;
      }
      byte = static_cast<uint8_t>(port_b_ & (kPortBGate2 | kPortBSpkr));
      if (port_b_refresh_) {
        byte |= kPortBRefresh;
      }
      if (ComputeOut2Locked(now_ticks)) {
        byte |= kPortBOut2;
      }
    }
    result |= static_cast<uint32_t>(byte) << (i * 8U);
  }
  return result;
}

void X86AcpiPm::WritePortB(uint16_t offset, uint8_t size, uint32_t value) {
  if (!IsValidPortSize(size) || offset != 0U) {
    return;
  }

  const uint64_t now_ticks = SampleCounterUnlocked();
  std::lock_guard<std::mutex> lock(mu_);
  const bool old_gate2 = (port_b_ & kPortBGate2) != 0U;
  port_b_ = static_cast<uint8_t>(value & (kPortBGate2 | kPortBSpkr));
  const bool new_gate2 = (port_b_ & kPortBGate2) != 0U;

  if (!old_gate2 && new_gate2) {
    pit_[2].start_ticks = now_ticks;
    pit_[2].running = true;
  } else if (old_gate2 && !new_gate2) {
    pit_[2].running = false;
  }
}

void X86AcpiPm::ResetPm() {
  std::lock_guard<std::mutex> lock(mu_);
  pm1_sts_ = 0U;
  pm1_en_ = 0U;
  pm1_cnt_ = 0U;
}

void X86AcpiPm::ResetPit() {
  std::lock_guard<std::mutex> lock(mu_);
  pit_ = {};
}

void X86AcpiPm::ResetPortB() {
  std::lock_guard<std::mutex> lock(mu_);
  port_b_ = 0U;
  port_b_refresh_ = false;
  pit_[2].running = false;
}

void X86AcpiPm::Reset() {
  std::lock_guard<std::mutex> lock(mu_);
  pm1_sts_ = 0U;
  pm1_en_ = 0U;
  pm1_cnt_ = 0U;
  pit_ = {};
  port_b_ = 0U;
  port_b_refresh_ = false;
}

}  // namespace prism
