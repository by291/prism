// =============================================================================
// hw/misc/pl031.cpp — ARM PrimeCell PL031 Real-Time Clock Implementation
// =============================================================================

#include "hw/misc/pl031.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <utility>

namespace prism {

namespace {

constexpr std::array<uint32_t, 8> kPl031Ids = {
    0x31U, 0x10U, 0x04U, 0x00U,  // PID0..PID3
    0x0DU, 0xF0U, 0x05U, 0xB1U,  // CID0..CID3
};

uint64_t DefaultHostUtcSec() {
  const auto now = std::chrono::system_clock::now();
  const auto secs = std::chrono::duration_cast<std::chrono::seconds>(now.time_since_epoch());
  return (secs.count() > 0) ? static_cast<uint64_t>(secs.count()) : 0ULL;
}

}  // namespace

Pl031::Pl031(PlatformIrqController& irq_ctrl, uint32_t irq, NowSecFn now_sec_fn)
    : irq_ctrl_(irq_ctrl), irq_(irq), now_sec_fn_(std::move(now_sec_fn)) {}

Pl031::~Pl031() {
  SetAlarmScheduler({}, {});
}

uint64_t Pl031::HostNowSec() const {
  return now_sec_fn_ ? now_sec_fn_() : DefaultHostUtcSec();
}

uint32_t Pl031::GuestNowSecLocked() const {
  return static_cast<uint32_t>(static_cast<int64_t>(HostNowSec()) + offset_sec_);
}

uint32_t Pl031::CurrentTimeSec() const {
  std::lock_guard<std::mutex> lock(mu_);
  return GuestNowSecLocked();
}

void Pl031::UpdateIrqLocked() {
  irq_ctrl_.SetIrq(irq_, ris_ && imsc_);
}

Pl031::PendingTimerAction Pl031::BuildCancelActionLocked() {
  PendingTimerAction act{};
  if (active_timer_id_ != 0ULL) {
    act.cancel_id = active_timer_id_;
    act.cancel_cb = cancel_cb_;
    active_timer_id_ = 0ULL;
  }
  ++timer_generation_;
  return act;
}

Pl031::PendingTimerAction Pl031::BuildArmActionLocked() {
  PendingTimerAction act = BuildCancelActionLocked();
  if (!alarm_armed_ || (cr_ & 1U) == 0U) {
    return act;
  }

  const uint32_t now = GuestNowSecLocked();
  if (now >= match_reg_) {
    alarm_armed_ = false;
    ris_ = true;
    UpdateIrqLocked();
    return act;
  }

  if (schedule_cb_) {
    const uint64_t delta_sec = static_cast<uint64_t>(match_reg_ - now);
    const uint64_t delay_ms = std::min<uint64_t>(delta_sec * uint64_t{1000}, kMaxTimerDelayMs);
    act.schedule = true;
    act.delay_ms = std::max<uint64_t>(uint64_t{1}, delay_ms);
    act.generation = timer_generation_;
    act.schedule_cb = schedule_cb_;
    act.schedule_cancel_cb = cancel_cb_;
  }
  return act;
}

void Pl031::ExecuteTimerAction(PendingTimerAction act) {
  if (act.cancel_id != 0ULL && act.cancel_cb) {
    act.cancel_cb(act.cancel_id);
  }
  if (!act.schedule || !act.schedule_cb) {
    return;
  }

  {
    std::lock_guard<std::mutex> lock(mu_);
    ++pending_timer_ops_;
  }

  const uint64_t gen = act.generation;
  const uint64_t tid = act.schedule_cb(act.delay_ms, [this, gen]() { OnAlarmTimerFired(gen); });

  uint64_t orphan_tid = 0ULL;
  {
    std::lock_guard<std::mutex> lock(mu_);
    if (tid != 0ULL) {
      if (timer_generation_ == gen && alarm_armed_) {
        active_timer_id_ = tid;
      } else {
        orphan_tid = tid;
      }
    }
    --pending_timer_ops_;
    if (pending_timer_ops_ == 0U) {
      timer_op_cv_.notify_all();
    }
  }

  if (orphan_tid != 0ULL && act.schedule_cancel_cb) {
    act.schedule_cancel_cb(orphan_tid);
  }
}

void Pl031::OnAlarmTimerFired(uint64_t generation) {
  PendingTimerAction next{};
  {
    std::lock_guard<std::mutex> lock(mu_);
    if (timer_generation_ != generation || !alarm_armed_) {
      return;
    }
    active_timer_id_ = 0ULL;
    next = BuildArmActionLocked();
  }
  ExecuteTimerAction(std::move(next));
}

void Pl031::SetAlarmScheduler(ScheduleTimerFn schedule_cb, CancelTimerFn cancel_cb) {
  PendingTimerAction act{};
  {
    std::unique_lock<std::mutex> lock(mu_);
    act = BuildCancelActionLocked();
    schedule_cb_ = std::move(schedule_cb);
    cancel_cb_ = std::move(cancel_cb);
    timer_op_cv_.wait(lock, [this]() { return pending_timer_ops_ == 0U; });
    if (schedule_cb_ && alarm_armed_) {
      PendingTimerAction arm = BuildArmActionLocked();
      if (arm.schedule) {
        act.schedule = arm.schedule;
        act.delay_ms = arm.delay_ms;
        act.generation = arm.generation;
        act.schedule_cb = std::move(arm.schedule_cb);
        act.schedule_cancel_cb = std::move(arm.schedule_cancel_cb);
      }
    }
  }
  ExecuteTimerAction(std::move(act));
}

uint64_t Pl031::Read(uint64_t offset, uint8_t /*size*/) {
  std::lock_guard<std::mutex> lock(mu_);

  if (offset >= 0xFE0ULL && offset <= 0xFFCULL && ((offset & 3ULL) == 0ULL)) {
    return kPl031Ids[(offset - 0xFE0ULL) >> 2];
  }

  switch (offset) {
    case kRegDr:
      return GuestNowSecLocked();
    case kRegMr:
      return match_reg_;
    case kRegLr:
      return load_reg_;
    case kRegCr:
      return cr_;
    case kRegImsc:
      return imsc_ ? 1ULL : 0ULL;
    case kRegRis:
      return ris_ ? 1ULL : 0ULL;
    case kRegMis:
      return (ris_ && imsc_) ? 1ULL : 0ULL;
    default:
      return 0ULL;
  }
}

uint64_t Pl031::Peek(uint64_t offset, uint8_t size) {
  return Read(offset, size);
}

void Pl031::Write(uint64_t offset, uint8_t /*size*/, uint64_t value) {
  PendingTimerAction act{};
  {
    std::lock_guard<std::mutex> lock(mu_);
    const uint32_t v = static_cast<uint32_t>(value);

    switch (offset) {
      case kRegMr:
        match_reg_ = v;
        alarm_armed_ = true;
        act = BuildArmActionLocked();
        break;
      case kRegLr:
        load_reg_ = v;
        offset_sec_ = static_cast<int64_t>(v) - static_cast<int64_t>(HostNowSec());
        if (alarm_armed_) {
          act = BuildArmActionLocked();
        }
        break;
      case kRegCr:
        cr_ = v & 1U;
        if (alarm_armed_) {
          act = BuildArmActionLocked();
        }
        break;
      case kRegImsc:
        imsc_ = (v & 1U) != 0U;
        UpdateIrqLocked();
        break;
      case kRegIcr:
        if ((v & 1U) != 0U) {
          ris_ = false;
          UpdateIrqLocked();
        }
        break;
      default:
        break;
    }
  }
  ExecuteTimerAction(std::move(act));
}

void Pl031::Reset() {
  PendingTimerAction act{};
  {
    std::lock_guard<std::mutex> lock(mu_);
    act = BuildCancelActionLocked();
    offset_sec_ = 0;
    match_reg_ = 0U;
    load_reg_ = 0U;
    cr_ = 1U;
    imsc_ = false;
    ris_ = false;
    alarm_armed_ = false;
    UpdateIrqLocked();
  }
  ExecuteTimerAction(std::move(act));
}

}  // namespace prism
