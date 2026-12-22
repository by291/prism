// =============================================================================
// hw/misc/pl031.cpp — ARM PrimeCell PL031 Real-Time Clock Implementation
// =============================================================================

#include "hw/misc/pl031.hpp"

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

RtcAlarmTimer::PendingAction Pl031::BuildArmActionLocked(bool track_op) {
  if (!alarm_armed_ || (cr_ & 1U) == 0U) {
    return alarm_timer_.CancelLocked(track_op);
  }

  const uint32_t now = GuestNowSecLocked();
  if (now >= match_reg_) {
    alarm_armed_ = false;
    ris_ = true;
    UpdateIrqLocked();
    return alarm_timer_.CancelLocked(track_op);
  }

  if (alarm_timer_.HasSchedulerLocked()) {
    const uint64_t delta_sec = static_cast<uint64_t>(match_reg_ - now);
    return alarm_timer_.ArmAfterMsLocked(
        delta_sec * uint64_t{1000},
        [this](uint64_t gen, bool /*clamped*/) { OnAlarmTimerFired(gen); }, track_op);
  }
  return alarm_timer_.CancelLocked(track_op);
}

void Pl031::OnAlarmTimerFired(uint64_t generation) {
  RtcAlarmTimer::PendingAction next{};
  {
    std::lock_guard<std::mutex> lock(mu_);
    if (!alarm_armed_ || !alarm_timer_.ConsumeFireLocked(generation)) {
      return;
    }
    next = BuildArmActionLocked();
  }
  alarm_timer_.ExecuteAction(mu_, std::move(next));
}

void Pl031::SetAlarmScheduler(ScheduleTimerFn schedule_cb, CancelTimerFn cancel_cb) {
  alarm_timer_.SetScheduler(mu_, std::move(schedule_cb), std::move(cancel_cb), [this]() {
    return alarm_armed_ ? BuildArmActionLocked(/*track_op=*/false) : RtcAlarmTimer::PendingAction{};
  });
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
  RtcAlarmTimer::PendingAction act{};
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
  alarm_timer_.ExecuteAction(mu_, std::move(act));
}

void Pl031::Reset() {
  RtcAlarmTimer::PendingAction act{};
  {
    std::lock_guard<std::mutex> lock(mu_);
    act = alarm_timer_.ResetLocked();
    offset_sec_ = 0;
    match_reg_ = 0U;
    load_reg_ = 0U;
    cr_ = 1U;
    imsc_ = false;
    ris_ = false;
    alarm_armed_ = false;
    UpdateIrqLocked();
  }
  alarm_timer_.ExecuteAction(mu_, std::move(act));
}

}  // namespace prism
