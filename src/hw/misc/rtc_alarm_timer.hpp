#pragma once

// =============================================================================
// hw/misc/rtc_alarm_timer.hpp — Shared Out-of-Lock RTC Alarm Timer Coordinator
// =============================================================================
//
// Encapsulates host one-shot alarm timer lifecycle management shared by
// `GoldfishRtc`, `Pl031`, and `X86CmosRtc`:
//   - Delay clamping to `[1, kMaxTimerDelayMs]` (24 hours) so far-future guest
//     alarms (e.g., `UINT64_MAX`) never overflow host `steady_clock`.
//   - Monotonic generation tagging so superseded or cancelled timer callbacks
//     are silently rejected when firing or returning from `schedule_cb`.
//   - Out-of-lock execution of `schedule_cb` / `cancel_cb` paired with a
//     `pending_timer_ops_` + `timer_op_cv_` drain barrier so
//     `SetScheduler({}, {})` and RTC destructors wait for in-flight schedules
//     and cancel any stale newly returned timer ID without leaking or
//     deadlocking against `IoEventLoop::RemoveTimer()`.
//
// CONCURRENCY & LOCK HIERARCHY:
// `RtcAlarmTimer` deliberately does NOT own a mutex; callers pass their own
// single `owner_mu` so every RTC preserves its exact lock order
// (`Rtc::mu_` -> leaf `PlatformIrqController`, timer callbacks always outside
// `Rtc::mu_`). All `*Locked` methods require `owner_mu` to be held.
// =============================================================================

#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <mutex>

namespace prism {

// Coordinates generation-guarded, out-of-lock host RTC alarm timer actions.
class RtcAlarmTimer {
 public:
  // Maximum single host timer delay (1 day) preventing `steady_clock` overflow.
  static constexpr uint64_t kMaxTimerDelayMs = 24ULL * 60ULL * 60ULL * 1000ULL;

  using ScheduleTimerFn = std::function<uint64_t(uint64_t delay_ms, std::function<void()> on_fire)>;
  using CancelTimerFn = std::function<void(uint64_t timer_id)>;
  using OnFireFn = std::function<void(uint64_t generation, bool clamped)>;

  // Deferred timer work produced while holding `owner_mu` and executed strictly
  // outside `owner_mu` via `ExecuteAction()`.
  struct PendingAction {
    CancelTimerFn cancel_cb;
    uint64_t cancel_id = 0ULL;
    CancelTimerFn cancel2_cb;
    uint64_t cancel2_id = 0ULL;
    ScheduleTimerFn schedule_cb;
    CancelTimerFn schedule_cancel_cb;
    uint64_t schedule_delay_ms = 0ULL;
    uint64_t schedule_generation = 0ULL;
    std::function<void()> on_fire_cb;
    bool should_schedule = false;
    bool tracked = false;

    bool HasWork() const noexcept {
      return (cancel_cb && cancel_id != 0ULL) || (cancel2_cb && cancel2_id != 0ULL) ||
             (should_schedule && schedule_cb);
    }

    // Records a pending cancellation (preserving up to two distinct handles).
    void AppendCancel(CancelTimerFn cb, uint64_t id);

    // Merges an untracked action generated within the same locked section.
    void Merge(PendingAction next);
  };

  // Replaces scheduler callbacks while preserving drain and stale-timer
  // cancellation guarantees. If `schedule_cb` is non-empty and
  // `rearm_action_fn` is provided, `rearm_action_fn()` runs under `owner_mu`
  // after draining prior ops (and must return an untracked `PendingAction`).
  void SetScheduler(std::mutex& owner_mu, ScheduleTimerFn schedule_cb, CancelTimerFn cancel_cb,
                    std::function<PendingAction()> rearm_action_fn = {});

  // Cancels any active timer, bumps `generation_`, and prepares a one-shot
  // schedule clamped to `[1, kMaxTimerDelayMs]` if a scheduler is attached.
  PendingAction ArmAfterMsLocked(uint64_t delay_ms, OnFireFn on_fire_cb, bool track_op = true);

  // Cancels any active timer and bumps `generation_`.
  PendingAction CancelLocked(bool track_op = true);

  // Alias of `CancelLocked()` for RTC `Reset()` readability.
  PendingAction ResetLocked() { return CancelLocked(); }

  // Checks if `generation` matches the live generation; if so, clears
  // `active_timer_id_`, advances `generation_` so the fired callback cannot
  // trigger twice (or commit a stale returned timer ID), and returns `true`.
  bool ConsumeFireLocked(uint64_t generation) noexcept;

  bool HasSchedulerLocked() const noexcept { return static_cast<bool>(schedule_cb_); }

  // Drain-barrier accounting helpers used when batching actions under `owner_mu`.
  void BeginActionLocked() noexcept;
  void FinishActionLocked() noexcept;

  // Executes deferred cancel/schedule work strictly outside `owner_mu`,
  // committing the returned timer ID only if `generation_` is still live and
  // cancelling orphaned timers via their paired `schedule_cancel_cb`.
  void ExecuteAction(std::mutex& owner_mu, PendingAction action);

 private:
  ScheduleTimerFn schedule_cb_;
  CancelTimerFn cancel_cb_;
  uint64_t active_timer_id_ = 0ULL;
  uint64_t generation_ = 0ULL;
  size_t pending_timer_ops_ = 0U;
  std::condition_variable timer_op_cv_;
};

}  // namespace prism
