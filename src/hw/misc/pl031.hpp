#pragma once

// =============================================================================
// hw/misc/pl031.hpp — ARM PrimeCell PL031 Real-Time Clock (`arm,pl031`)
// =============================================================================
//
// Models the QEMU `virt` ARM64 PL031 RTC mapped at `0x0901'0000` (4 KiB,
// GICv3 SPI 2 -> INTID 34), compatible with upstream Linux's `rtc-pl031.c`:
//   - `0x000` `RTCDR`: current UTC Unix epoch seconds (`now_sec + offset`).
//   - `0x004` `RTCMR`: alarm match register (arms optional `IoEventLoop` timer).
//   - `0x008` `RTCLR`: load register (updates guest UTC offset).
//   - `0x00C` `RTCCR`: control register (bit 0 = RTC enabled).
//   - `0x010` `RTCIMSC`: interrupt mask set/clear (bit 0).
//   - `0x014` `RTCRIS`, `0x018` `RTCMIS`, `0x01C` `RTCICR` (W1C).
//   - `0xFE0..0xFFC`: PrimeCell PID `{0x31, 0x10, 0x04, 0x00}` and CID
//     `{0x0D, 0xF0, 0x05, 0xB1}`.
//
// CONCURRENCY: follows `GoldfishRtc`'s out-of-lock host timer scheduling and
// drain barrier so `SetAlarmScheduler({}, {})` and `~Pl031()` never deadlock
// with `IoEventLoop::RemoveTimer()`.
// =============================================================================

#include <condition_variable>
#include <cstdint>
#include <functional>
#include <mutex>

#include "core/mmio_device.hpp"
#include "hw/intc/irq_controller.hpp"

namespace prism {

class Pl031 final : public Device {
 public:
  static constexpr uint64_t kDefaultBase = 0x0901'0000ULL;
  static constexpr uint64_t kSize = 0x1000ULL;
  static constexpr uint32_t kDefaultIrq = 34U;  // SPI 2 -> GIC INTID 34
  static constexpr uint64_t kMaxTimerDelayMs = 24ULL * 60ULL * 60ULL * 1000ULL;

  // PL031 register offsets.
  static constexpr uint64_t kRegDr = 0x000ULL;
  static constexpr uint64_t kRegMr = 0x004ULL;
  static constexpr uint64_t kRegLr = 0x008ULL;
  static constexpr uint64_t kRegCr = 0x00CULL;
  static constexpr uint64_t kRegImsc = 0x010ULL;
  static constexpr uint64_t kRegRis = 0x014ULL;
  static constexpr uint64_t kRegMis = 0x018ULL;
  static constexpr uint64_t kRegIcr = 0x01CULL;

  using NowSecFn = std::function<uint64_t()>;
  using ScheduleTimerFn = std::function<uint64_t(uint64_t delay_ms, std::function<void()> on_fire)>;
  using CancelTimerFn = std::function<void(uint64_t timer_id)>;

  explicit Pl031(PlatformIrqController& irq_ctrl, uint32_t irq = kDefaultIrq,
                 NowSecFn now_sec_fn = {});
  ~Pl031() override;

  Pl031(const Pl031&) = delete;
  Pl031& operator=(const Pl031&) = delete;

  void SetAlarmScheduler(ScheduleTimerFn schedule_cb, CancelTimerFn cancel_cb);
  uint32_t CurrentTimeSec() const;

  uint64_t Read(uint64_t offset, uint8_t size) override;
  uint64_t Peek(uint64_t offset, uint8_t size) override;
  void Write(uint64_t offset, uint8_t size, uint64_t value) override;
  void Reset() override;

 private:
  struct PendingTimerAction {
    uint64_t cancel_id = 0ULL;
    CancelTimerFn cancel_cb;
    bool schedule = false;
    uint64_t delay_ms = 0ULL;
    uint64_t generation = 0ULL;
    ScheduleTimerFn schedule_cb;
    CancelTimerFn schedule_cancel_cb;
  };

  uint64_t HostNowSec() const;
  uint32_t GuestNowSecLocked() const;
  void UpdateIrqLocked();
  PendingTimerAction BuildArmActionLocked();
  PendingTimerAction BuildCancelActionLocked();
  void ExecuteTimerAction(PendingTimerAction action);
  void OnAlarmTimerFired(uint64_t generation);

  PlatformIrqController& irq_ctrl_;
  uint32_t irq_;
  NowSecFn now_sec_fn_;

  mutable std::mutex mu_;
  std::condition_variable timer_op_cv_;
  uint32_t pending_timer_ops_ = 0U;

  int64_t offset_sec_ = 0;
  uint32_t match_reg_ = 0U;
  uint32_t load_reg_ = 0U;
  uint32_t cr_ = 1U;  // RTC enabled on reset
  bool imsc_ = false;
  bool ris_ = false;
  bool alarm_armed_ = false;

  ScheduleTimerFn schedule_cb_;
  CancelTimerFn cancel_cb_;
  uint64_t active_timer_id_ = 0ULL;
  uint64_t timer_generation_ = 0ULL;
};

}  // namespace prism
