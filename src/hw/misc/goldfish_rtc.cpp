// =============================================================================
// hw/misc/goldfish_rtc.cpp — QEMU `virt` Goldfish Real-Time Clock Implementation
// =============================================================================

#include "hw/misc/goldfish_rtc.hpp"

#include <chrono>
#include <cstdint>
#include <utility>

namespace prism {
namespace {

constexpr uint64_t kNsPerMs = 1'000'000ULL;

uint64_t DefaultHostUtcNowNs() noexcept {
  const auto now = std::chrono::system_clock::now().time_since_epoch();
  const auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(now).count();
  return (ns > 0) ? static_cast<uint64_t>(ns) : 0ULL;
}

}  // namespace

GoldfishRtc::GoldfishRtc(PlatformIrqController& irq_ctrl, uint32_t irq, NowNsFn now_ns_fn)
    : irq_ctrl_(irq_ctrl), irq_(irq), now_ns_fn_(std::move(now_ns_fn)) {}

GoldfishRtc::~GoldfishRtc() {
  SetAlarmScheduler({}, {});
}

void GoldfishRtc::SetAlarmScheduler(ScheduleTimerFn schedule_cb, CancelTimerFn cancel_cb) {
  alarm_timer_.SetScheduler(mu_, std::move(schedule_cb), std::move(cancel_cb));
}

uint64_t GoldfishRtc::HostNowNsLocked() const {
  return now_ns_fn_ ? now_ns_fn_() : DefaultHostUtcNowNs();
}

uint64_t GoldfishRtc::CurrentGuestTimeNsLocked() const {
  const uint64_t host_ns = HostNowNsLocked();
  if (time_offset_ns_ >= 0) {
    return host_ns + static_cast<uint64_t>(time_offset_ns_);
  }

  const uint64_t neg = static_cast<uint64_t>(-(time_offset_ns_ + 1LL)) + 1ULL;
  return (host_ns > neg) ? (host_ns - neg) : 0ULL;
}

uint64_t GoldfishRtc::CurrentTimeNs() const {
  std::lock_guard<std::mutex> lock(mu_);
  return CurrentGuestTimeNsLocked();
}

void GoldfishRtc::UpdateIrqLocked() {
  // Strict lock hierarchy: `GoldfishRtc::mu_` -> IRQ controller lock.
  irq_ctrl_.SetIrq(irq_, irq_pending_ && irq_enabled_);
}

void GoldfishRtc::PrepareAlarmRescheduleLocked(RtcAlarmTimer::PendingAction& action) {
  if (alarm_running_) {
    const uint64_t now_ns = CurrentGuestTimeNsLocked();
    if (alarm_next_ns_ <= now_ns) {
      // Alarm deadline already passed: cancel any old timer and fire synchronously.
      action = alarm_timer_.CancelLocked();
      alarm_running_ = false;
      irq_pending_ = true;
      UpdateIrqLocked();
      return;
    }
    if (alarm_timer_.HasSchedulerLocked()) {
      const uint64_t delta_ns = alarm_next_ns_ - now_ns;
      // Overflow-free ceiling division to milliseconds; `RtcAlarmTimer` clamps
      // to `kMaxTimerDelayMs` so `UINT64_MAX` alarms never overflow `steady_clock`.
      const uint64_t raw_delay_ms =
          (delta_ns / kNsPerMs) + ((delta_ns % kNsPerMs) != 0ULL ? 1ULL : 0ULL);
      action = alarm_timer_.ArmAfterMsLocked(
          raw_delay_ms, [this](uint64_t gen, bool clamped) { OnAlarmTimerFired(gen, clamped); });
      return;
    }
  }

  action = alarm_timer_.CancelLocked();
}

void GoldfishRtc::OnAlarmTimerFired(uint64_t generation, bool clamped) {
  RtcAlarmTimer::PendingAction reschedule_action{};
  {
    std::lock_guard<std::mutex> lock(mu_);
    if (!alarm_running_ || !alarm_timer_.ConsumeFireLocked(generation)) {
      return;
    }

    if (clamped && CurrentGuestTimeNsLocked() < alarm_next_ns_) {
      // Re-arm only when the timer was clamped at `kMaxTimerDelayMs` and guest
      // time has not yet reached `alarm_next_ns_`; non-clamped alarms complete
      // directly so unit tests firing callbacks without advancing `now` pass.
      PrepareAlarmRescheduleLocked(reschedule_action);
    } else {
      alarm_running_ = false;
      irq_pending_ = true;
      UpdateIrqLocked();
    }
  }

  alarm_timer_.ExecuteAction(mu_, std::move(reschedule_action));
}

uint64_t GoldfishRtc::Read(uint64_t offset, uint8_t size) {
  return ReadImpl(offset, size, /*side_effects=*/true);
}

uint64_t GoldfishRtc::Peek(uint64_t offset, uint8_t size) {
  return ReadImpl(offset, size, /*side_effects=*/false);
}

uint64_t GoldfishRtc::ReadImpl(uint64_t offset, uint8_t size, bool side_effects) {
  if (size != 4U || (offset & 3ULL) != 0ULL || offset >= kSize) {
    return 0ULL;
  }

  std::lock_guard<std::mutex> lock(mu_);

  switch (offset) {
    case kRegTimeLow: {
      const uint64_t now_ns = CurrentGuestTimeNsLocked();
      if (side_effects) {
        // Atomically latch the matching high 32 bits for the subsequent `TIME_HIGH` read.
        time_high_latch_ = static_cast<uint32_t>(now_ns >> 32);
      }
      return static_cast<uint64_t>(static_cast<uint32_t>(now_ns & 0xFFFF'FFFFULL));
    }

    case kRegTimeHigh:
      return static_cast<uint64_t>(time_high_latch_);

    case kRegAlarmLow:
      return static_cast<uint64_t>(static_cast<uint32_t>(alarm_next_ns_ & 0xFFFF'FFFFULL));

    case kRegAlarmHigh:
      return static_cast<uint64_t>(static_cast<uint32_t>(alarm_next_ns_ >> 32));

    case kRegIrqEnabled:
      return irq_enabled_ ? 1ULL : 0ULL;

    case kRegAlarmStatus:
      return alarm_running_ ? 1ULL : 0ULL;

    default:
      return 0ULL;
  }
}

void GoldfishRtc::Write(uint64_t offset, uint8_t size, uint64_t value) {
  if (size != 4U || (offset & 3ULL) != 0ULL || offset >= kSize) {
    return;
  }

  const uint32_t val32 = static_cast<uint32_t>(value);
  RtcAlarmTimer::PendingAction timer_action{};

  {
    std::lock_guard<std::mutex> lock(mu_);

    switch (offset) {
      case kRegTimeLow: {
        const uint64_t host_ns = HostNowNsLocked();
        const uint64_t cur_ns = CurrentGuestTimeNsLocked();
        const uint64_t next_ns = (cur_ns & 0xFFFF'FFFF'0000'0000ULL) | static_cast<uint64_t>(val32);
        time_offset_ns_ = static_cast<int64_t>(next_ns - host_ns);
        if (alarm_running_) {
          PrepareAlarmRescheduleLocked(timer_action);
        }
        break;
      }

      case kRegTimeHigh: {
        const uint64_t host_ns = HostNowNsLocked();
        const uint64_t cur_ns = CurrentGuestTimeNsLocked();
        const uint64_t next_ns =
            (cur_ns & 0x0000'0000'FFFF'FFFFULL) | (static_cast<uint64_t>(val32) << 32);
        time_offset_ns_ = static_cast<int64_t>(next_ns - host_ns);
        if (alarm_running_) {
          PrepareAlarmRescheduleLocked(timer_action);
        }
        break;
      }

      case kRegAlarmLow:
        alarm_next_ns_ = (alarm_next_ns_ & 0xFFFF'FFFF'0000'0000ULL) | static_cast<uint64_t>(val32);
        alarm_running_ = true;
        PrepareAlarmRescheduleLocked(timer_action);
        break;

      case kRegAlarmHigh:
        // Linux writes `ALARM_HIGH` before `ALARM_LOW`; arm only on `ALARM_LOW`.
        alarm_next_ns_ =
            (alarm_next_ns_ & 0x0000'0000'FFFF'FFFFULL) | (static_cast<uint64_t>(val32) << 32);
        break;

      case kRegIrqEnabled:
        irq_enabled_ = (val32 & 1U) != 0U;
        UpdateIrqLocked();
        break;

      case kRegClearAlarm:
        alarm_running_ = false;
        PrepareAlarmRescheduleLocked(timer_action);
        break;

      case kRegClearInterrupt:
        irq_pending_ = false;
        UpdateIrqLocked();
        break;

      default:
        break;
    }
  }

  alarm_timer_.ExecuteAction(mu_, std::move(timer_action));
}

void GoldfishRtc::Reset() {
  RtcAlarmTimer::PendingAction timer_action{};
  {
    std::lock_guard<std::mutex> lock(mu_);
    time_offset_ns_ = 0LL;
    time_high_latch_ = 0U;
    alarm_next_ns_ = 0ULL;
    alarm_running_ = false;
    irq_enabled_ = false;
    irq_pending_ = false;
    timer_action = alarm_timer_.ResetLocked();
    UpdateIrqLocked();
  }

  alarm_timer_.ExecuteAction(mu_, std::move(timer_action));
}

}  // namespace prism
