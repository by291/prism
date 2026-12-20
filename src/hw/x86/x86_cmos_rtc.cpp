// =============================================================================
// hw/x86/x86_cmos_rtc.cpp — MC146818-Compatible CMOS / RTC Implementation
// =============================================================================

#include "hw/x86/x86_cmos_rtc.hpp"

#include <algorithm>
#include <cassert>
#include <chrono>
#include <cstdint>
#include <utility>

namespace prism {
namespace {

constexpr uint64_t kSecondsPerMinute = 60ULL;
constexpr uint64_t kSecondsPerHour = 3600ULL;
constexpr uint64_t kSecondsPerDay = 86400ULL;

constexpr bool IsValidPortSize(uint8_t size) noexcept {
  return size == 1U || size == 2U || size == 4U;
}

uint64_t DefaultHostUtcSec() {
  const auto now = std::chrono::system_clock::now();
  const auto secs = std::chrono::duration_cast<std::chrono::seconds>(now.time_since_epoch());
  return (secs.count() > 0) ? static_cast<uint64_t>(secs.count()) : 0ULL;
}

struct CivilDateTime {
  int64_t year = 1970;
  unsigned month = 1U;           // 1..12
  unsigned day = 1U;             // 1..31
  unsigned weekday_1based = 5U;  // 1=Sun..7=Sat (1970-01-01 was Thursday)
  unsigned hour = 0U;            // 0..23
  unsigned minute = 0U;          // 0..59
  unsigned second = 0U;          // 0..59
};

// Pure C++20 civil-date conversion (Howard Hinnant's algorithm): locale-free,
// thread-safe, and deterministic across all host platforms.
CivilDateTime UnixSecToUtc(uint64_t unix_sec) noexcept {
  const int64_t days = static_cast<int64_t>(unix_sec / kSecondsPerDay);
  const uint64_t sod = unix_sec % kSecondsPerDay;

  int64_t z = days + 719468;
  const int64_t era = ((z >= 0) ? z : (z - 146096)) / 146097;
  const uint64_t doe = static_cast<uint64_t>(z - era * 146097);
  const uint64_t yoe = (doe - doe / 1460ULL + doe / 36524ULL - doe / 146096ULL) / 365ULL;
  const int64_t y = static_cast<int64_t>(yoe) + era * 400;
  const uint64_t doy = doe - (365ULL * yoe + yoe / 4ULL - yoe / 100ULL);
  const uint64_t mp = (5ULL * doy + 2ULL) / 153ULL;
  const unsigned d = static_cast<unsigned>(doy - (153ULL * mp + 2ULL) / 5ULL + 1ULL);
  const unsigned m = static_cast<unsigned>((mp < 10ULL) ? (mp + 3ULL) : (mp - 9ULL));
  const int64_t year = y + ((m <= 2U) ? 1 : 0);

  CivilDateTime dt{};
  dt.year = year;
  dt.month = m;
  dt.day = d;
  dt.weekday_1based = static_cast<unsigned>(((days + 4) % 7) + 1);
  dt.hour = static_cast<unsigned>(sod / kSecondsPerHour);
  dt.minute = static_cast<unsigned>((sod % kSecondsPerHour) / kSecondsPerMinute);
  dt.second = static_cast<unsigned>(sod % kSecondsPerMinute);
  return dt;
}

uint64_t UtcToUnixSec(int64_t year, unsigned month, unsigned day, unsigned hour, unsigned minute,
                      unsigned second) noexcept {
  int64_t y = year - ((month <= 2U) ? 1 : 0);
  const int64_t era = ((y >= 0) ? y : (y - 399)) / 400;
  const uint64_t yoe = static_cast<uint64_t>(y - era * 400);
  const uint64_t m_adj =
      (month > 2U) ? static_cast<uint64_t>(month - 3U) : static_cast<uint64_t>(month + 9U);
  const uint64_t doy = (153ULL * m_adj + 2ULL) / 5ULL + static_cast<uint64_t>(day) - 1ULL;
  const uint64_t doe = yoe * 365ULL + yoe / 4ULL - yoe / 100ULL + doy;
  const int64_t days = era * 146097 + static_cast<int64_t>(doe) - 719468;
  if (days < 0) {
    return 0ULL;
  }
  return static_cast<uint64_t>(days) * kSecondsPerDay +
         static_cast<uint64_t>(hour) * kSecondsPerHour +
         static_cast<uint64_t>(minute) * kSecondsPerMinute + static_cast<uint64_t>(second);
}

uint8_t ToBcd(uint8_t v) noexcept {
  return static_cast<uint8_t>(((v / 10U) << 4) | (v % 10U));
}

bool FromBcd(uint8_t raw, uint8_t& out) noexcept {
  const uint8_t hi = static_cast<uint8_t>(raw >> 4);
  const uint8_t lo = static_cast<uint8_t>(raw & 0x0FU);
  if (hi > 9U || lo > 9U) {
    return false;
  }
  out = static_cast<uint8_t>(hi * 10U + lo);
  return true;
}

uint8_t EncodeRtcByte(unsigned v, bool binary_mode) noexcept {
  const auto byte = static_cast<uint8_t>(v);
  return binary_mode ? byte : ToBcd(byte);
}

bool DecodeRtcByte(uint8_t raw, bool binary_mode, uint8_t& out) noexcept {
  if (binary_mode) {
    out = raw;
    return true;
  }
  return FromBcd(raw, out);
}

uint8_t EncodeHour(unsigned hour_24, bool binary_mode, bool mode_24h) noexcept {
  if (mode_24h) {
    return EncodeRtcByte(hour_24, binary_mode);
  }
  const bool pm = hour_24 >= 12U;
  unsigned h12 = hour_24 % 12U;
  if (h12 == 0U) {
    h12 = 12U;
  }
  return static_cast<uint8_t>((pm ? 0x80U : 0x00U) | EncodeRtcByte(h12, binary_mode));
}

bool DecodeHour(uint8_t raw, bool binary_mode, bool mode_24h, uint8_t& out_hour_24) noexcept {
  if (mode_24h) {
    uint8_t h = 0U;
    if (!DecodeRtcByte(raw, binary_mode, h) || h > 23U) {
      return false;
    }
    out_hour_24 = h;
    return true;
  }

  const bool pm = (raw & 0x80U) != 0U;
  uint8_t h12 = 0U;
  if (!DecodeRtcByte(static_cast<uint8_t>(raw & 0x7FU), binary_mode, h12) || h12 < 1U ||
      h12 > 12U) {
    return false;
  }
  if (h12 == 12U) {
    out_hour_24 = pm ? 12U : 0U;
  } else {
    out_hour_24 = pm ? static_cast<uint8_t>(h12 + 12U) : h12;
  }
  return true;
}

}  // namespace

X86CmosRtc::X86CmosRtc(PlatformIrqController& irq_ctrl, uint32_t irq, NowSecFn now_sec_fn)
    : irq_ctrl_(irq_ctrl), irq_(irq), now_sec_fn_(std::move(now_sec_fn)) {}

X86CmosRtc::~X86CmosRtc() {
  SetAlarmScheduler({}, {});
}

uint64_t X86CmosRtc::HostNowSec() const {
  return now_sec_fn_ ? now_sec_fn_() : DefaultHostUtcSec();
}

uint64_t X86CmosRtc::GuestNowSecLocked() const {
  const int64_t host = static_cast<int64_t>(HostNowSec());
  const int64_t adjusted = host + offset_sec_;
  return (adjusted > 0) ? static_cast<uint64_t>(adjusted) : 0ULL;
}

bool X86CmosRtc::IrqAssertedLocked() const noexcept {
  return ((reg_c_ & kRegCPf) != 0U && (reg_b_ & kRegBPie) != 0U) ||
         ((reg_c_ & kRegCAf) != 0U && (reg_b_ & kRegBAie) != 0U) ||
         ((reg_c_ & kRegCUf) != 0U && (reg_b_ & kRegBUie) != 0U);
}

void X86CmosRtc::UpdateIrqLocked() {
  if (IrqAssertedLocked()) {
    reg_c_ |= kRegCIrqf;
    irq_ctrl_.SetIrq(irq_, true);
  } else {
    reg_c_ &= static_cast<uint8_t>(~kRegCIrqf);
    irq_ctrl_.SetIrq(irq_, false);
  }
}

std::optional<uint64_t> X86CmosRtc::ComputeNextAlarmSecLocked(uint64_t min_sec) const noexcept {
  const bool binary_mode = (reg_b_ & kRegBDm) != 0U;
  const bool mode_24h = (reg_b_ & kRegB24h) != 0U;

  const uint8_t s_raw = cmos_[kRegSecondsAlarm];
  const uint8_t m_raw = cmos_[kRegMinutesAlarm];
  const uint8_t h_raw = cmos_[kRegHoursAlarm];

  const bool s_wc = (s_raw & kAlarmWildcardMask) == kAlarmWildcardMask;
  const bool m_wc = (m_raw & kAlarmWildcardMask) == kAlarmWildcardMask;
  const bool h_wc = (h_raw & kAlarmWildcardMask) == kAlarmWildcardMask;

  uint8_t s_target = 0U;
  uint8_t m_target = 0U;
  uint8_t h_target = 0U;
  if (!s_wc && (!DecodeRtcByte(s_raw, binary_mode, s_target) || s_target > 59U)) {
    return std::nullopt;
  }
  if (!m_wc && (!DecodeRtcByte(m_raw, binary_mode, m_target) || m_target > 59U)) {
    return std::nullopt;
  }
  if (!h_wc && !DecodeHour(h_raw, binary_mode, mode_24h, h_target)) {
    return std::nullopt;
  }

  // O(1) carry propagation finding the earliest timestamp `>= min_sec` matching
  // every non-wildcard alarm field (with wildcard subfields reset to 0 on bump).
  const uint64_t day_base = min_sec - (min_sec % kSecondsPerDay);
  const uint64_t sod = min_sec % kSecondsPerDay;
  uint64_t day_carry = 0ULL;
  uint32_t h = static_cast<uint32_t>(sod / kSecondsPerHour);
  uint32_t m = static_cast<uint32_t>((sod % kSecondsPerHour) / kSecondsPerMinute);
  uint32_t s = static_cast<uint32_t>(sod % kSecondsPerMinute);

  auto bump_hour = [&]() {
    ++h;
    if (h >= 24U) {
      h = 0U;
      ++day_carry;
    }
  };
  auto bump_minute = [&]() {
    ++m;
    if (m >= 60U) {
      m = 0U;
      bump_hour();
    }
  };

  if (!s_wc && s != s_target) {
    if (s > s_target) {
      bump_minute();
    }
    s = s_target;
  }
  if (!m_wc && m != m_target) {
    if (m > m_target) {
      bump_hour();
    }
    m = m_target;
    s = s_wc ? 0U : s_target;
  }
  if (!h_wc && h != h_target) {
    if (h > h_target) {
      ++day_carry;
    }
    h = h_target;
    m = m_wc ? 0U : m_target;
    s = s_wc ? 0U : s_target;
  }

  return day_base + day_carry * kSecondsPerDay + static_cast<uint64_t>(h) * kSecondsPerHour +
         static_cast<uint64_t>(m) * kSecondsPerMinute + static_cast<uint64_t>(s);
}

X86CmosRtc::PendingTimerAction X86CmosRtc::BuildCancelActionLocked(bool track_op) {
  PendingTimerAction act{};
  if (active_timer_id_ != 0ULL) {
    act.cancel_id = active_timer_id_;
    act.cancel_cb = cancel_cb_;
    active_timer_id_ = 0ULL;
  }
  ++timer_generation_;
  if (track_op && act.HasWork()) {
    ++pending_timer_ops_;
  }
  return act;
}

X86CmosRtc::PendingTimerAction X86CmosRtc::BuildArmActionLocked(uint64_t min_sec, bool track_op) {
  PendingTimerAction act = BuildCancelActionLocked(/*track_op=*/false);
  if ((reg_b_ & kRegBAie) == 0U || (reg_b_ & kRegBSet) != 0U) {
    alarm_armed_ = false;
    if (track_op && act.HasWork()) {
      ++pending_timer_ops_;
    }
    return act;
  }

  const uint64_t now = GuestNowSecLocked();
  const std::optional<uint64_t> target = ComputeNextAlarmSecLocked(min_sec);
  if (!target.has_value()) {
    alarm_armed_ = false;
    if (track_op && act.HasWork()) {
      ++pending_timer_ops_;
    }
    return act;
  }

  armed_target_sec_ = *target;
  alarm_armed_ = true;

  if (now >= armed_target_sec_) {
    reg_c_ |= kRegCAf;
    UpdateIrqLocked();
    const std::optional<uint64_t> next = ComputeNextAlarmSecLocked(now + 1ULL);
    if (!next.has_value()) {
      alarm_armed_ = false;
      if (track_op && act.HasWork()) {
        ++pending_timer_ops_;
      }
      return act;
    }
    armed_target_sec_ = *next;
  }

  if (schedule_cb_) {
    // Clamp seconds before scaling by 1000 so large deltas can never overflow uint64_t.
    constexpr uint64_t kMaxDelaySec = kMaxTimerDelayMs / 1000ULL;
    const uint64_t delta_sec = std::min<uint64_t>(armed_target_sec_ - now, kMaxDelaySec);
    const uint64_t delay_ms = std::max<uint64_t>(1ULL, delta_sec * 1000ULL);
    act.schedule = true;
    act.delay_ms = delay_ms;
    act.generation = timer_generation_;
    act.schedule_cb = schedule_cb_;
    act.schedule_cancel_cb = cancel_cb_;
  }
  if (track_op && act.HasWork()) {
    ++pending_timer_ops_;
  }
  return act;
}

void X86CmosRtc::ExecuteTimerAction(PendingTimerAction act) {
  if (!act.HasWork()) {
    return;
  }

  // Match `GoldfishRtc`'s drain barrier: keep `pending_timer_ops_` elevated
  // until cancel, schedule, AND any orphan-timer cancellation have all finished.
  struct PendingOpGuard {
    X86CmosRtc& rtc;
    ~PendingOpGuard() {
      std::lock_guard<std::mutex> lock(rtc.mu_);
      assert(rtc.pending_timer_ops_ > 0U);
      --rtc.pending_timer_ops_;
      if (rtc.pending_timer_ops_ == 0U) {
        rtc.timer_op_cv_.notify_all();
      }
    }
  } guard{*this};

  if (act.cancel_id != 0ULL && act.cancel_cb) {
    act.cancel_cb(act.cancel_id);
  }
  if (act.cancel2_id != 0ULL && act.cancel2_cb) {
    act.cancel2_cb(act.cancel2_id);
  }
  if (!act.schedule || !act.schedule_cb) {
    return;
  }

  // Re-check liveness under `mu_` so a retiring scheduler is never invoked
  // after a concurrent `SetAlarmScheduler({}, {})` bumped `timer_generation_`.
  const uint64_t gen = act.generation;
  {
    std::lock_guard<std::mutex> lock(mu_);
    if (timer_generation_ != gen || !alarm_armed_ || active_timer_id_ != 0ULL || !schedule_cb_) {
      return;
    }
  }

  const uint64_t tid = act.schedule_cb(act.delay_ms, [this, gen]() { OnAlarmTimerFired(gen); });
  if (tid == 0ULL) {
    return;
  }

  bool committed = false;
  {
    std::lock_guard<std::mutex> lock(mu_);
    if (timer_generation_ == gen && alarm_armed_ && active_timer_id_ == 0ULL && schedule_cb_) {
      active_timer_id_ = tid;
      committed = true;
    }
  }

  if (!committed && act.schedule_cancel_cb) {
    act.schedule_cancel_cb(tid);
  }
}

void X86CmosRtc::OnAlarmTimerFired(uint64_t generation) {
  PendingTimerAction next{};
  {
    std::lock_guard<std::mutex> lock(mu_);
    if (timer_generation_ != generation || !alarm_armed_) {
      return;
    }
    active_timer_id_ = 0ULL;

    const uint64_t now = GuestNowSecLocked();
    if (now < armed_target_sec_) {
      next = BuildArmActionLocked(armed_target_sec_);
    } else {
      reg_c_ |= kRegCAf;
      UpdateIrqLocked();
      next = BuildArmActionLocked(now + 1ULL);
    }
  }
  ExecuteTimerAction(std::move(next));
}

void X86CmosRtc::SetAlarmScheduler(ScheduleTimerFn schedule_cb, CancelTimerFn cancel_cb) {
  PendingTimerAction act{};
  {
    std::unique_lock<std::mutex> lock(mu_);
    // Capture cancellation and detach existing callbacks BEFORE waiting so no
    // concurrent `WritePort` or `OnAlarmTimerFired` can arm a new timer across
    // the drain wait, and without incrementing `pending_timer_ops_` so we
    // never deadlock on our own pending action.
    act = BuildCancelActionLocked(/*track_op=*/false);
    schedule_cb_ = {};
    cancel_cb_ = {};

    // Drain any in-flight timer callback invocation before installing new
    // callbacks or returning (e.g., `DetachEventLoop` / `~X86CmosRtc`).
    timer_op_cv_.wait(lock, [this]() { return pending_timer_ops_ == 0U; });

    // Defensively capture any timer installed by a concurrent
    // `SetAlarmScheduler` call while we waited before overwriting `cancel_cb_`.
    if (active_timer_id_ != 0ULL) {
      if (act.cancel_id == 0ULL) {
        act.cancel_id = active_timer_id_;
        act.cancel_cb = cancel_cb_;
      } else {
        act.cancel2_id = active_timer_id_;
        act.cancel2_cb = cancel_cb_;
      }
      active_timer_id_ = 0ULL;
    }

    schedule_cb_ = std::move(schedule_cb);
    cancel_cb_ = std::move(cancel_cb);
    if (schedule_cb_ && (reg_b_ & kRegBAie) != 0U && (reg_b_ & kRegBSet) == 0U) {
      const uint64_t min_sec = alarm_armed_ ? armed_target_sec_ : (GuestNowSecLocked() + 1ULL);
      PendingTimerAction arm = BuildArmActionLocked(min_sec, /*track_op=*/false);
      if (arm.cancel_id != 0ULL) {
        if (act.cancel_id == 0ULL) {
          act.cancel_id = arm.cancel_id;
          act.cancel_cb = std::move(arm.cancel_cb);
        } else {
          act.cancel2_id = arm.cancel_id;
          act.cancel2_cb = std::move(arm.cancel_cb);
        }
      }
      if (arm.schedule) {
        act.schedule = arm.schedule;
        act.delay_ms = arm.delay_ms;
        act.generation = arm.generation;
        act.schedule_cb = std::move(arm.schedule_cb);
        act.schedule_cancel_cb = std::move(arm.schedule_cancel_cb);
      }
    }
    // Track this call's own out-of-lock action AFTER draining prior callers so
    // concurrent `SetAlarmScheduler` calls also serialize cleanly.
    if (act.HasWork()) {
      ++pending_timer_ops_;
    }
  }
  ExecuteTimerAction(std::move(act));
}

void X86CmosRtc::StageFromCurrentGuestTimeLocked() {
  const CivilDateTime dt = UnixSecToUtc(GuestNowSecLocked());
  staged_.year = dt.year;
  staged_.month = dt.month;
  staged_.day = dt.day;
  staged_.hour = dt.hour;
  staged_.minute = dt.minute;
  staged_.second = dt.second;
}

void X86CmosRtc::CommitStagedDateLocked() {
  const uint64_t target = UtcToUnixSec(staged_.year, staged_.month, staged_.day, staged_.hour,
                                       staged_.minute, staged_.second);
  offset_sec_ = static_cast<int64_t>(target) - static_cast<int64_t>(HostNowSec());
  century_overridden_ = false;
}

void X86CmosRtc::WriteTimeFieldLocked(uint8_t reg, uint8_t val) {
  const bool binary_mode = (reg_b_ & kRegBDm) != 0U;
  const bool mode_24h = (reg_b_ & kRegB24h) != 0U;
  const bool in_set = (reg_b_ & kRegBSet) != 0U;

  if (!in_set) {
    StageFromCurrentGuestTimeLocked();
  }

  uint8_t decoded = 0U;
  switch (reg) {
    case kRegSeconds:
      if (!DecodeRtcByte(val, binary_mode, decoded) || decoded > 59U) {
        return;
      }
      staged_.second = decoded;
      break;
    case kRegMinutes:
      if (!DecodeRtcByte(val, binary_mode, decoded) || decoded > 59U) {
        return;
      }
      staged_.minute = decoded;
      break;
    case kRegHours:
      if (!DecodeHour(val, binary_mode, mode_24h, decoded)) {
        return;
      }
      staged_.hour = decoded;
      break;
    case kRegDayOfMonth:
      if (!DecodeRtcByte(val, binary_mode, decoded) || decoded < 1U || decoded > 31U) {
        return;
      }
      staged_.day = decoded;
      break;
    case kRegMonth:
      if (!DecodeRtcByte(val, binary_mode, decoded) || decoded < 1U || decoded > 12U) {
        return;
      }
      staged_.month = decoded;
      break;
    case kRegYear: {
      if (!DecodeRtcByte(val, binary_mode, decoded) || decoded > 99U) {
        return;
      }
      const int64_t century = (staged_.year >= 0) ? (staged_.year / 100) : 20;
      staged_.year = century * 100 + static_cast<int64_t>(decoded);
      break;
    }
    case kRegCentury: {
      if (in_set) {
        if (!DecodeRtcByte(val, binary_mode, decoded) || decoded > 99U) {
          return;
        }
        const int64_t yod = (staged_.year >= 0) ? (staged_.year % 100) : 0;
        staged_.year = static_cast<int64_t>(decoded) * 100 + yod;
        return;
      }
      // Direct write outside `SET` updates backing CMOS RAM byte `0x32`.
      cmos_[kRegCentury] = val;
      century_overridden_ = true;
      return;
    }
    default:
      return;
  }

  if (!in_set) {
    CommitStagedDateLocked();
  }
}

uint8_t X86CmosRtc::ReadRegisterLocked(uint8_t reg, bool side_effects) {
  const bool binary_mode = (reg_b_ & kRegBDm) != 0U;
  const bool mode_24h = (reg_b_ & kRegB24h) != 0U;

  switch (reg) {
    case kRegSeconds:
      return EncodeRtcByte(UnixSecToUtc(GuestNowSecLocked()).second, binary_mode);
    case kRegMinutes:
      return EncodeRtcByte(UnixSecToUtc(GuestNowSecLocked()).minute, binary_mode);
    case kRegHours:
      return EncodeHour(UnixSecToUtc(GuestNowSecLocked()).hour, binary_mode, mode_24h);
    case kRegDayOfWeek:
      return EncodeRtcByte(UnixSecToUtc(GuestNowSecLocked()).weekday_1based, binary_mode);
    case kRegDayOfMonth:
      return EncodeRtcByte(UnixSecToUtc(GuestNowSecLocked()).day, binary_mode);
    case kRegMonth:
      return EncodeRtcByte(UnixSecToUtc(GuestNowSecLocked()).month, binary_mode);
    case kRegYear: {
      const int64_t year = UnixSecToUtc(GuestNowSecLocked()).year;
      return EncodeRtcByte(static_cast<unsigned>((year >= 0) ? (year % 100) : 0), binary_mode);
    }
    case kRegCentury: {
      if (century_overridden_) {
        return cmos_[kRegCentury];
      }
      const int64_t year = UnixSecToUtc(GuestNowSecLocked()).year;
      const unsigned century = static_cast<unsigned>((year >= 0) ? ((year / 100) % 100) : 0);
      return EncodeRtcByte(century, binary_mode);
    }
    case kRegA:
      // `UIP` (bit 7) always reads `0` so Linux never spins waiting for an update edge.
      return static_cast<uint8_t>(reg_a_ & ~kRegAUip);
    case kRegB:
      return reg_b_;
    case kRegC: {
      const uint8_t val =
          static_cast<uint8_t>((reg_c_ & ~kRegCIrqf) | (IrqAssertedLocked() ? kRegCIrqf : 0U));
      if (side_effects) {
        reg_c_ = 0U;
        UpdateIrqLocked();
      }
      return val;
    }
    case kRegD:
      return kRegDVrt;
    default:
      return cmos_[reg & 0x7FU];
  }
}

void X86CmosRtc::WriteRegisterLocked(uint8_t reg, uint8_t val, PendingTimerAction& act) {
  switch (reg) {
    case kRegSeconds:
    case kRegMinutes:
    case kRegHours:
    case kRegDayOfMonth:
    case kRegMonth:
    case kRegYear:
    case kRegCentury:
      WriteTimeFieldLocked(reg, val);
      if ((reg_b_ & kRegBSet) == 0U && reg != kRegCentury) {
        act = BuildArmActionLocked(GuestNowSecLocked() + 1ULL);
      }
      return;
    case kRegDayOfWeek:
      // Day-of-week is derived dynamically from the UTC civil date.
      return;
    case kRegSecondsAlarm:
    case kRegMinutesAlarm:
    case kRegHoursAlarm:
      cmos_[reg] = val;
      if ((reg_b_ & kRegBAie) != 0U && (reg_b_ & kRegBSet) == 0U) {
        act = BuildArmActionLocked(GuestNowSecLocked() + 1ULL);
      }
      return;
    case kRegA:
      reg_a_ = static_cast<uint8_t>(val & ~kRegAUip);
      return;
    case kRegB: {
      const uint8_t old_b = reg_b_;
      const bool was_set = (old_b & kRegBSet) != 0U;
      const bool now_set = (val & kRegBSet) != 0U;
      if (!was_set && now_set) {
        StageFromCurrentGuestTimeLocked();
      }
      reg_b_ = val;
      if (was_set && !now_set) {
        CommitStagedDateLocked();
      }
      UpdateIrqLocked();
      const bool arm_changed = ((old_b ^ val) & (kRegBAie | kRegBSet | kRegBDm | kRegB24h)) != 0U;
      if (arm_changed) {
        act = BuildArmActionLocked(GuestNowSecLocked() + 1ULL);
      }
      return;
    }
    case kRegC:
    case kRegD:
      // `RegC` (read-to-clear status) and `RegD` (`VRT`) are read-only.
      return;
    default:
      cmos_[reg & 0x7FU] = val;
      return;
  }
}

uint32_t X86CmosRtc::ReadImpl(uint16_t offset, uint8_t size, bool side_effects) {
  if (!IsValidPortSize(size)) {
    return 0U;
  }

  std::lock_guard<std::mutex> lock(mu_);
  uint32_t result = 0U;
  for (uint8_t i = 0U; i < size; ++i) {
    const uint32_t lane = static_cast<uint32_t>(offset) + i;
    uint8_t byte = 0xFFU;
    if (lane == 1U) {
      byte = ReadRegisterLocked(index_, side_effects);
    }
    // Port `+0` (`0x70`) is write-only on real hardware and returns `0xFF`.
    result |= static_cast<uint32_t>(byte) << (i * 8U);
  }
  return result;
}

uint32_t X86CmosRtc::ReadPort(uint16_t offset, uint8_t size) {
  return ReadImpl(offset, size, /*side_effects=*/true);
}

uint32_t X86CmosRtc::PeekPort(uint16_t offset, uint8_t size) {
  return ReadImpl(offset, size, /*side_effects=*/false);
}

void X86CmosRtc::WritePort(uint16_t offset, uint8_t size, uint32_t value) {
  if (!IsValidPortSize(size)) {
    return;
  }

  PendingTimerAction act{};
  {
    std::lock_guard<std::mutex> lock(mu_);
    for (uint8_t i = 0U; i < size; ++i) {
      const uint32_t lane = static_cast<uint32_t>(offset) + i;
      const auto byte = static_cast<uint8_t>((value >> (i * 8U)) & 0xFFU);
      if (lane == 0U) {
        index_ = static_cast<uint8_t>(byte & 0x7FU);
        nmi_disabled_ = (byte & 0x80U) != 0U;
      } else if (lane == 1U) {
        PendingTimerAction next{};
        WriteRegisterLocked(index_, byte, next);
        if (next.cancel_id != 0ULL || next.schedule) {
          if (act.cancel_id == 0ULL) {
            act.cancel_id = next.cancel_id;
            act.cancel_cb = std::move(next.cancel_cb);
          }
          act.schedule = next.schedule;
          act.delay_ms = next.delay_ms;
          act.generation = next.generation;
          act.schedule_cb = std::move(next.schedule_cb);
          act.schedule_cancel_cb = std::move(next.schedule_cancel_cb);
        }
      }
    }
  }
  ExecuteTimerAction(std::move(act));
}

void X86CmosRtc::Reset() {
  PendingTimerAction act{};
  {
    std::lock_guard<std::mutex> lock(mu_);
    act = BuildCancelActionLocked();
    offset_sec_ = 0;
    cmos_.fill(0U);
    index_ = 0U;
    nmi_disabled_ = false;
    reg_a_ = kRegADefault;
    reg_b_ = kRegBDefault;
    reg_c_ = 0U;
    century_overridden_ = false;
    staged_ = {};
    alarm_armed_ = false;
    armed_target_sec_ = 0ULL;
    UpdateIrqLocked();
  }
  ExecuteTimerAction(std::move(act));
}

}  // namespace prism
