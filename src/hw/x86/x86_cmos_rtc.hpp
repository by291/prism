#pragma once

// =============================================================================
// hw/x86/x86_cmos_rtc.hpp — MC146818-Compatible x86_64 CMOS / Real-Time Clock
// =============================================================================
//
// Models the PC/Q35 MC146818 CMOS/RTC mapped at I/O ports `0x0070..0x0071`
// (IOAPIC GSI 8) compatible with upstream Linux's `rtc-cmos.c`:
//   - Port `+0` (`0x70`, write-only): latches CMOS index (`bits 6:0`) and NMI
//     disable flag (`bit 7`); reads return `0xFF`.
//   - Port `+1` (`0x71`, R/W): accesses the selected CMOS register:
//       * `0x00`/`0x02`/`0x04`/`0x06..0x09`/`0x32`: UTC wall clock using pure
//         C++20 civil-date math (zero-locale, thread-safe, deterministic),
//         honoring `RegB.DM` (BCD default vs. binary) and `RegB.24/12` mode.
//       * `0x01`/`0x03`/`0x05`: alarm sec/min/hour (`>= 0xC0` wildcard).
//       * `0x0A` (`RegA`): `UIP` (bit 7) always reads `0`; reset `0x26`.
//       * `0x0B` (`RegB`): reset `0x02` (24-hour, BCD, IRQs disabled); supports
//         `SET`, `PIE`, `AIE`, `UIE`, `DM`, and `24/12`.
//       * `0x0C` (`RegC`): read-to-clear (`IRQF`, `PF`, `AF`, `UF`); `PeekPort`
//         leaves `RegC` and GSI 8 untouched.
//       * `0x0D` (`RegD`): read-only `0x80` (`VRT = 1`).
//       * `0x0E..0x7F`: general CMOS RAM (with `0x32` returning UTC century
//         matching FADT `CENTURY = 0x32` unless overwritten directly).
//
// CONCURRENCY & LOCK HIERARCHY:
// 1. Lock order: `X86CmosRtc::mu_` -> `PlatformIrqController::mu_` (leaf).
// 2. Host alarm timer scheduling/cancellation is delegated to `RtcAlarmTimer`
//    and ALWAYS executes strictly outside `mu_` so `SetAlarmScheduler({}, {})`
//    and destructor teardown never deadlock with `IoEventLoop::RemoveTimer()`.
// =============================================================================

#include <array>
#include <cstdint>
#include <functional>
#include <mutex>
#include <optional>

#include "core/io_port_device.hpp"
#include "hw/intc/irq_controller.hpp"
#include "hw/misc/rtc_alarm_timer.hpp"

namespace prism {

// MC146818 CMOS/RTC peripheral mapped at `0x0070..0x0071` wired to GSI 8.
class X86CmosRtc final : public IoPortDevice {
 public:
  static constexpr uint16_t kBasePort = 0x0070U;
  static constexpr uint32_t kPortCount = 2U;
  static constexpr uint32_t kDefaultIrq = 8U;
  static constexpr uint64_t kMaxTimerDelayMs = RtcAlarmTimer::kMaxTimerDelayMs;

  // MC146818 register indices.
  static constexpr uint8_t kRegSeconds = 0x00U;
  static constexpr uint8_t kRegSecondsAlarm = 0x01U;
  static constexpr uint8_t kRegMinutes = 0x02U;
  static constexpr uint8_t kRegMinutesAlarm = 0x03U;
  static constexpr uint8_t kRegHours = 0x04U;
  static constexpr uint8_t kRegHoursAlarm = 0x05U;
  static constexpr uint8_t kRegDayOfWeek = 0x06U;
  static constexpr uint8_t kRegDayOfMonth = 0x07U;
  static constexpr uint8_t kRegMonth = 0x08U;
  static constexpr uint8_t kRegYear = 0x09U;
  static constexpr uint8_t kRegA = 0x0AU;
  static constexpr uint8_t kRegB = 0x0BU;
  static constexpr uint8_t kRegC = 0x0CU;
  static constexpr uint8_t kRegD = 0x0DU;
  static constexpr uint8_t kRegCentury = 0x32U;

  // Register bit masks and reset defaults.
  static constexpr uint8_t kRegADefault = 0x26U;  // 32.768 kHz divider, 1024 Hz periodic rate
  static constexpr uint8_t kRegAUip = 1U << 7;
  static constexpr uint8_t kRegBDefault = 0x02U;  // 24-hour mode, BCD, interrupts disabled
  static constexpr uint8_t kRegB24h = 1U << 1;
  static constexpr uint8_t kRegBDm = 1U << 2;
  static constexpr uint8_t kRegBUie = 1U << 4;
  static constexpr uint8_t kRegBAie = 1U << 5;
  static constexpr uint8_t kRegBPie = 1U << 6;
  static constexpr uint8_t kRegBSet = 1U << 7;
  static constexpr uint8_t kRegCUf = 1U << 4;
  static constexpr uint8_t kRegCAf = 1U << 5;
  static constexpr uint8_t kRegCPf = 1U << 6;
  static constexpr uint8_t kRegCIrqf = 1U << 7;
  static constexpr uint8_t kRegDVrt = 1U << 7;
  static constexpr uint8_t kAlarmWildcardMask = 0xC0U;

  using NowSecFn = std::function<uint64_t()>;
  using ScheduleTimerFn = RtcAlarmTimer::ScheduleTimerFn;
  using CancelTimerFn = RtcAlarmTimer::CancelTimerFn;

  explicit X86CmosRtc(PlatformIrqController& irq_ctrl, uint32_t irq = kDefaultIrq,
                      NowSecFn now_sec_fn = {});
  ~X86CmosRtc() override;

  X86CmosRtc(const X86CmosRtc&) = delete;
  X86CmosRtc& operator=(const X86CmosRtc&) = delete;

  // Attaches or detaches host alarm timer callbacks (draining in-flight ops).
  void SetAlarmScheduler(ScheduleTimerFn schedule_cb, CancelTimerFn cancel_cb);

  uint32_t ReadPort(uint16_t offset, uint8_t size) override;
  uint32_t PeekPort(uint16_t offset, uint8_t size) override;
  void WritePort(uint16_t offset, uint8_t size, uint32_t value) override;
  void Reset() override;

 private:
  struct StagedDate {
    int64_t year = 1970;
    unsigned month = 1U;
    unsigned day = 1U;
    unsigned hour = 0U;
    unsigned minute = 0U;
    unsigned second = 0U;
  };

  uint32_t ReadImpl(uint16_t offset, uint8_t size, bool side_effects);
  uint8_t ReadRegisterLocked(uint8_t reg, bool side_effects);
  void WriteRegisterLocked(uint8_t reg, uint8_t val, RtcAlarmTimer::PendingAction& act);
  void WriteTimeFieldLocked(uint8_t reg, uint8_t val);
  void StageFromCurrentGuestTimeLocked();
  void CommitStagedDateLocked();

  uint64_t HostNowSec() const;
  uint64_t GuestNowSecLocked() const;
  std::optional<uint64_t> ComputeNextAlarmSecLocked(uint64_t min_sec) const noexcept;
  bool IrqAssertedLocked() const noexcept;
  void UpdateIrqLocked();

  RtcAlarmTimer::PendingAction BuildArmActionLocked(uint64_t min_sec, bool track_op = true);
  void OnAlarmTimerFired(uint64_t generation);

  PlatformIrqController& irq_ctrl_;
  uint32_t irq_ = kDefaultIrq;
  NowSecFn now_sec_fn_;

  mutable std::mutex mu_;
  RtcAlarmTimer alarm_timer_;

  int64_t offset_sec_ = 0;
  std::array<uint8_t, 128> cmos_{};
  uint8_t index_ = 0U;
  bool nmi_disabled_ = false;
  uint8_t reg_a_ = kRegADefault;
  uint8_t reg_b_ = kRegBDefault;
  uint8_t reg_c_ = 0U;
  bool century_overridden_ = false;
  StagedDate staged_{};

  bool alarm_armed_ = false;
  uint64_t armed_target_sec_ = 0ULL;
};

}  // namespace prism
