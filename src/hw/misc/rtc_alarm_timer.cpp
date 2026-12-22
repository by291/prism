// =============================================================================
// hw/misc/rtc_alarm_timer.cpp — Shared Out-of-Lock RTC Alarm Timer Coordinator
// =============================================================================

#include "hw/misc/rtc_alarm_timer.hpp"

#include <algorithm>
#include <cassert>
#include <cstdint>
#include <utility>

namespace prism {

void RtcAlarmTimer::PendingAction::AppendCancel(CancelTimerFn cb, uint64_t id) {
  if (!cb || id == 0ULL) {
    return;
  }
  if (cancel_id == 0ULL || !cancel_cb) {
    cancel_cb = std::move(cb);
    cancel_id = id;
  } else {
    cancel2_cb = std::move(cb);
    cancel2_id = id;
  }
}

void RtcAlarmTimer::PendingAction::Merge(PendingAction next) {
  assert(!next.tracked);
  AppendCancel(std::move(next.cancel_cb), next.cancel_id);
  AppendCancel(std::move(next.cancel2_cb), next.cancel2_id);
  if (next.should_schedule) {
    schedule_cb = std::move(next.schedule_cb);
    schedule_cancel_cb = std::move(next.schedule_cancel_cb);
    schedule_delay_ms = next.schedule_delay_ms;
    schedule_generation = next.schedule_generation;
    on_fire_cb = std::move(next.on_fire_cb);
    should_schedule = true;
  }
}

void RtcAlarmTimer::BeginActionLocked() noexcept {
  ++pending_timer_ops_;
}

void RtcAlarmTimer::FinishActionLocked() noexcept {
  assert(pending_timer_ops_ > 0U);
  --pending_timer_ops_;
  if (pending_timer_ops_ == 0U) {
    timer_op_cv_.notify_all();
  }
}

RtcAlarmTimer::PendingAction RtcAlarmTimer::CancelLocked(bool track_op) {
  PendingAction action{};
  if (active_timer_id_ != 0ULL) {
    action.cancel_cb = cancel_cb_;
    action.cancel_id = active_timer_id_;
    active_timer_id_ = 0ULL;
  }
  ++generation_;
  if (track_op && action.HasWork()) {
    BeginActionLocked();
    action.tracked = true;
  }
  return action;
}

RtcAlarmTimer::PendingAction RtcAlarmTimer::ArmAfterMsLocked(uint64_t delay_ms, OnFireFn on_fire_cb,
                                                             bool track_op) {
  PendingAction action = CancelLocked(/*track_op=*/false);
  if (schedule_cb_) {
    const bool clamped = delay_ms > kMaxTimerDelayMs;
    const uint64_t effective_delay_ms =
        clamped ? kMaxTimerDelayMs : std::max<uint64_t>(1ULL, delay_ms);
    const uint64_t gen = generation_;

    action.schedule_cb = schedule_cb_;
    action.schedule_cancel_cb = cancel_cb_;
    action.schedule_delay_ms = effective_delay_ms;
    action.schedule_generation = gen;
    action.on_fire_cb = [cb = std::move(on_fire_cb), gen, clamped]() {
      if (cb) {
        cb(gen, clamped);
      }
    };
    action.should_schedule = true;
  }
  if (track_op && action.HasWork()) {
    BeginActionLocked();
    action.tracked = true;
  }
  return action;
}

bool RtcAlarmTimer::ConsumeFireLocked(uint64_t generation) noexcept {
  if (generation_ != generation) {
    return false;
  }
  active_timer_id_ = 0ULL;
  // Advance `generation_` immediately so a duplicate callback or a late
  // `schedule_cb` return after an early fire cannot re-trigger or overwrite.
  ++generation_;
  return true;
}

void RtcAlarmTimer::SetScheduler(std::mutex& owner_mu, ScheduleTimerFn schedule_cb,
                                 CancelTimerFn cancel_cb,
                                 std::function<PendingAction()> rearm_action_fn) {
  PendingAction action{};
  {
    std::unique_lock<std::mutex> lock(owner_mu);

    // Bump `generation_` and detach the retiring scheduler BEFORE waiting so
    // any concurrent `schedule_cb` sees a generation mismatch on return and
    // cancels its stale timer, and no new schedules start on the old loop.
    // Do not track this action until after the drain wait completes so we
    // never deadlock on our own pending count.
    action = CancelLocked(/*track_op=*/false);
    schedule_cb_ = {};
    cancel_cb_ = {};

    timer_op_cv_.wait(lock, [this]() { return pending_timer_ops_ == 0U; });

    // Defensively capture any timer committed by a concurrent `SetScheduler`
    // call while we waited before overwriting `cancel_cb_`, and advance
    // `generation_` so an already-dispatched callback for it cannot pass
    // `ConsumeFireLocked(gen)` after detach or replacement.
    if (active_timer_id_ != 0ULL) {
      action.AppendCancel(cancel_cb_, active_timer_id_);
      active_timer_id_ = 0ULL;
      ++generation_;
    }

    schedule_cb_ = std::move(schedule_cb);
    cancel_cb_ = std::move(cancel_cb);
    if (schedule_cb_ && rearm_action_fn) {
      action.Merge(rearm_action_fn());
    }
    if (action.HasWork()) {
      BeginActionLocked();
      action.tracked = true;
    }
  }

  ExecuteAction(owner_mu, std::move(action));
}

void RtcAlarmTimer::ExecuteAction(std::mutex& owner_mu, PendingAction action) {
  if (!action.HasWork() && !action.tracked) {
    return;
  }

  // Signal drain-barrier completion only after cancel, schedule, AND any
  // stale-timer cancellation have all finished running outside `owner_mu`.
  struct PendingOpGuard {
    RtcAlarmTimer& timer;
    std::mutex& owner_mu;
    bool tracked = false;
    ~PendingOpGuard() {
      if (!tracked) {
        return;
      }
      std::lock_guard<std::mutex> lock(owner_mu);
      timer.FinishActionLocked();
    }
  } guard{*this, owner_mu, action.tracked};

  if (action.cancel_cb && action.cancel_id != 0ULL) {
    action.cancel_cb(action.cancel_id);
  }
  if (action.cancel2_cb && action.cancel2_id != 0ULL) {
    action.cancel2_cb(action.cancel2_id);
  }
  if (!action.should_schedule || !action.schedule_cb) {
    return;
  }

  // Re-check liveness under `owner_mu` so a retiring scheduler is never called
  // after a concurrent `SetScheduler({}, {})` or `CancelLocked()`.
  const uint64_t gen = action.schedule_generation;
  {
    std::lock_guard<std::mutex> lock(owner_mu);
    if (generation_ != gen || active_timer_id_ != 0ULL || !schedule_cb_) {
      return;
    }
  }

  const uint64_t new_id =
      action.schedule_cb(action.schedule_delay_ms, std::move(action.on_fire_cb));
  if (new_id == 0ULL) {
    return;
  }

  // Commit the timer ID only if this generation is still live and a scheduler
  // remains attached; otherwise cancel via the paired `schedule_cancel_cb` so
  // concurrent `SetScheduler({}, {})` never leaks a newly created timer.
  bool committed = false;
  {
    std::lock_guard<std::mutex> lock(owner_mu);
    if (generation_ == gen && active_timer_id_ == 0ULL && schedule_cb_) {
      active_timer_id_ = new_id;
      committed = true;
    }
  }

  if (!committed && action.schedule_cancel_cb) {
    action.schedule_cancel_cb(new_id);
  }
}

}  // namespace prism
