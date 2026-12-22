// =============================================================================
// hw/misc/system_counter.cpp — Shared Thread-Safe Monotonic System Counter
// =============================================================================

#include "hw/misc/system_counter.hpp"

#include <chrono>
#include <cstdint>

namespace prism {

SystemCounter::SystemCounter(uint64_t freq_hz) noexcept
    : freq_hz_((freq_hz > 0ULL) ? freq_hz : kDefaultFreqHz) {}

void SystemCounter::EnableWallClock(uint64_t freq_hz) noexcept {
  std::lock_guard<std::mutex> lock(mu_);

  const uint64_t hz = (freq_hz > 0ULL) ? freq_hz : freq_hz_.load(std::memory_order_relaxed);
  const int64_t epoch_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                               std::chrono::steady_clock::now().time_since_epoch())
                               .count();

  freq_hz_.store(hz, std::memory_order_release);
  wall_clock_epoch_ns_.store(epoch_ns, std::memory_order_release);
  ticks_.store(0ULL, std::memory_order_release);
  // Publish `wall_clock_enabled_` last so acquire readers observing `true`
  // see initialized `freq_hz_`, `wall_clock_epoch_ns_`, and `ticks_`.
  wall_clock_enabled_.store(true, std::memory_order_release);
}

void SystemCounter::Reset() noexcept {
  std::lock_guard<std::mutex> lock(mu_);

  if (wall_clock_enabled_.load(std::memory_order_acquire)) {
    // Rebase via a single atomic `ticks_` store without mutating
    // `wall_clock_epoch_ns_` so concurrent lock-free `Now()` readers stay
    // race-free and observe monotonic non-negative post-reset ticks.
    ticks_.store(0ULL - WallClockTicks(), std::memory_order_release);
  } else {
    ticks_.store(0ULL, std::memory_order_release);
  }
}

uint64_t SystemCounter::WallClockTicks() const noexcept {
  constexpr uint64_t kNsPerSec = 1'000'000'000ULL;
  const int64_t now_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                             std::chrono::steady_clock::now().time_since_epoch())
                             .count();
  const int64_t epoch_ns = wall_clock_epoch_ns_.load(std::memory_order_acquire);
  const uint64_t ns = (now_ns > epoch_ns)
                          ? (static_cast<uint64_t>(now_ns) - static_cast<uint64_t>(epoch_ns))
                          : 0ULL;
  const uint64_t hz = freq_hz_.load(std::memory_order_acquire);

  // Portable standard C++20 64-bit `(ns * hz) / 1e9` without `__int128`:
  // both `rem_ns` and `hz_mod` are `< 1e9`, so `rem_ns * hz_mod < 1e18 < UINT64_MAX`.
  const uint64_t secs = ns / kNsPerSec;
  const uint64_t rem_ns = ns % kNsPerSec;
  const uint64_t hz_div = hz / kNsPerSec;
  const uint64_t hz_mod = hz % kNsPerSec;
  return secs * hz + rem_ns * hz_div + (rem_ns * hz_mod) / kNsPerSec;
}

uint64_t SystemCounter::Now() const noexcept {
  if (!wall_clock_enabled_.load(std::memory_order_acquire)) {
    return ticks_.load(std::memory_order_acquire);
  }

  const uint64_t base = ticks_.load(std::memory_order_acquire);
  return base + WallClockTicks();
}

void SystemCounter::AdvanceTicks(uint64_t ticks) noexcept {
  if (wall_clock_enabled_.load(std::memory_order_acquire) || ticks == 0ULL) {
    return;
  }
  ticks_.fetch_add(ticks, std::memory_order_acq_rel);
}

void SystemCounter::AdvanceTo(uint64_t target) noexcept {
  if (wall_clock_enabled_.load(std::memory_order_acquire)) {
    return;
  }

  uint64_t cur = ticks_.load(std::memory_order_acquire);
  while (cur < target) {
    if (ticks_.compare_exchange_weak(cur, target, std::memory_order_acq_rel,
                                     std::memory_order_acquire)) {
      return;
    }
  }
}

void SystemCounter::SetTicks(uint64_t value) noexcept {
  std::lock_guard<std::mutex> lock(mu_);

  if (wall_clock_enabled_.load(std::memory_order_acquire)) {
    // Store the modular offset relative to current wall ticks so subsequent
    // `Now()` reads continue monotonically from `value`.
    ticks_.store(value - WallClockTicks(), std::memory_order_release);
  } else {
    ticks_.store(value, std::memory_order_release);
  }
}

}  // namespace prism
