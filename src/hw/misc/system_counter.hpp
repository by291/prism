#pragma once

// =============================================================================
// hw/misc/system_counter.hpp — Shared Thread-Safe Monotonic System Counter
// =============================================================================
//
// Shared 64-bit platform timebase composed by `Clint` (`mtime`), `ArmVirtBoard`
// (`CNTPCT_EL0` / `CNTVCT_EL0`), and `X86Q35Board` (invariant `TSC`):
//   - Deterministic mode: virtual ticks advance solely via `AdvanceTicks()`,
//     `AdvanceTo()`, and `SetTicks()` (used by bare-metal tests and single-step
//     debugging).
//   - Wall-clock mode: tracks host `std::chrono::steady_clock` scaled to
//     `freq_hz` using portable 64-bit arithmetic without `__int128`, ignoring
//     manual `AdvanceTicks()` / `AdvanceTo()` calls.
//
// CONCURRENCY & LOCK HIERARCHY:
// 1. Hot polling (`Now()`, `FreqHz()`, `WallClockEnabled()`, `AdvanceTicks()`,
//    `AdvanceTo()`) is strictly lock-free via atomic loads/RMWs.
// 2. Configuration transitions (`EnableWallClock()`, `Reset()`, `SetTicks()`)
//    serialize under `mu_` (a leaf lock; never calls external callbacks).
// 3. In wall-clock mode, `wall_clock_epoch_ns_` remains immutable once enabled
//    and `Reset()` rebases via a single atomic `ticks_` store
//    (`0ULL - WallClockTicks()`), keeping concurrent lock-free `Now()` readers
//    completely race-free and non-negative post-reset.
// =============================================================================

#include <atomic>
#include <cstdint>
#include <mutex>

namespace prism {

// Thread-safe 64-bit monotonic counter supporting deterministic and wall-clock modes.
class SystemCounter {
 public:
  static constexpr uint64_t kDefaultFreqHz = 10'000'000ULL;

  explicit SystemCounter(uint64_t freq_hz = kDefaultFreqHz) noexcept;

  // Switches the counter from deterministic ticks to host monotonic wall clock
  // running at `freq_hz`.
  void EnableWallClock(uint64_t freq_hz) noexcept;

  // Resets the counter to 0. In wall-clock mode, rebases `ticks_` without
  // tearing down `wall_clock_epoch_ns_` or disabling wall-clock mode.
  void Reset() noexcept;

  uint64_t Now() const noexcept;
  uint64_t FreqHz() const noexcept { return freq_hz_.load(std::memory_order_acquire); }
  bool WallClockEnabled() const noexcept {
    return wall_clock_enabled_.load(std::memory_order_acquire);
  }

  // Advances deterministic ticks (no-op in wall-clock mode).
  void AdvanceTicks(uint64_t ticks) noexcept;
  void AdvanceTo(uint64_t target) noexcept;

  // Sets the logical counter value directly (used by CLINT MMIO `mtime` writes).
  void SetTicks(uint64_t value) noexcept;

 private:
  uint64_t WallClockTicks() const noexcept;

  mutable std::mutex mu_;
  std::atomic<uint64_t> ticks_{0ULL};
  std::atomic<uint64_t> freq_hz_{kDefaultFreqHz};
  std::atomic<int64_t> wall_clock_epoch_ns_{0LL};
  std::atomic<bool> wall_clock_enabled_{false};
};

}  // namespace prism
