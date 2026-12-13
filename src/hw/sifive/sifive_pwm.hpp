#pragma once

// =============================================================================
// hw/sifive/sifive_pwm.hpp — SiFive FU540-C000 4-Comparator PWM Controller
// =============================================================================
//
// Models a SiFive FU540-C000 Pulse-Width Modulator (`PWM0` at `0x1002_0000`,
// PLIC IRQs `42..45`; `PWM1` at `0x1002_1000`, PLIC IRQs `46..49`), matching
// FU540-C000 Manual §18, QEMU `hw/timer/sifive_pwm.c`, and upstream Linux
// `drivers/pwm/pwm-sifive.c`:
//   - `0x00` `pwmcfg`   (scale, sticky, zerocmp, deglitch, enalways, enoneshot,
//                        cmp0..3center, cmp0..3gang, cmp0..3ip)
//   - `0x08` `pwmcount` (31-bit free-running counter)
//   - `0x10` `pwms`     (16-bit scaled counter `(pwmcount >> pwmscale) & 0xFFFF`)
//   - `0x20` `pwmcmp0`  .. `0x2C` `pwmcmp3` (16-bit comparator thresholds)
//
// LAZY EVALUATION DESIGN:
//   `SifivePwm` is a self-contained Layer 2 `Device` with zero `IoEventLoop`
//   coupling. Whenever `pwmenalways` or `pwmenoneshot` is asserted, `pwmcount`
//   advances lazily from host `std::chrono::steady_clock` on MMIO `Read`/`Write`
//   (not `Peek`), wrapping on `pwmzerocmp` (`pwms >= pwmcmp0`) and updating
//   `pwmcmp0..3ip` plus PLIC IRQ lines `irq_base + 0..3`.
// =============================================================================

#include <array>
#include <chrono>
#include <cstdint>
#include <mutex>

#include "core/mmio_device.hpp"
#include "hw/intc/irq_controller.hpp"

namespace prism {

// SiFive FU540 4-channel Pulse-Width Modulator (`0x1002_0000` / `0x1002_1000`).
class SifivePwm final : public Device {
 public:
  static constexpr uint64_t kSize = 0x1000ULL;
  static constexpr uint32_t kNumComparators = 4U;

  // Nominal FU540 `tlclk` input frequency (`500 MHz` when `corepll` = 1 GHz).
  static constexpr uint64_t kDefaultClockHz = 500'000'000ULL;

  // FU540 PWM register offsets (FU540-C000 Manual §18.2).
  static constexpr uint64_t kRegCfg = 0x00ULL;
  static constexpr uint64_t kRegCount = 0x08ULL;
  static constexpr uint64_t kRegScaled = 0x10ULL;
  static constexpr uint64_t kRegCmp0 = 0x20ULL;
  static constexpr uint64_t kRegCmp1 = 0x24ULL;
  static constexpr uint64_t kRegCmp2 = 0x28ULL;
  static constexpr uint64_t kRegCmp3 = 0x2CULL;

  // `pwmcfg` bit definitions.
  static constexpr uint32_t kCfgScaleMask = 0x0000'000FU;
  static constexpr uint32_t kCfgSticky = 1U << 8U;
  static constexpr uint32_t kCfgZeroCmp = 1U << 9U;
  static constexpr uint32_t kCfgDeglitch = 1U << 10U;
  static constexpr uint32_t kCfgEnAlways = 1U << 12U;
  static constexpr uint32_t kCfgEnOneshot = 1U << 13U;
  static constexpr uint32_t kCfgCmpCenterMask = 0x000F'0000U;
  static constexpr uint32_t kCfgCmpGangMask = 0x0F00'0000U;
  static constexpr uint32_t kCfgCmpIpShift = 28U;
  static constexpr uint32_t kCfgCmpIpMask = 0xF000'0000U;
  static constexpr uint32_t kCfgWritableMask = kCfgScaleMask | kCfgSticky | kCfgZeroCmp |
                                               kCfgDeglitch | kCfgEnAlways | kCfgEnOneshot |
                                               kCfgCmpCenterMask | kCfgCmpGangMask;

  static constexpr uint32_t kCountMask = 0x7FFF'FFFFU;
  static constexpr uint32_t kScaledMask = 0x0000'FFFFU;

  SifivePwm(PlatformIrqController& irq_ctrl, uint32_t irq_base,
            uint64_t clock_hz = kDefaultClockHz);

  uint64_t Read(uint64_t offset, uint8_t size) override;
  uint64_t Peek(uint64_t offset, uint8_t size) override;
  void Write(uint64_t offset, uint8_t size, uint64_t value) override;
  void Reset() override;

 private:
  using Clock = std::chrono::steady_clock;

  uint32_t ScaledCountLocked() const noexcept;
  void AdvanceLocked(Clock::time_point now) noexcept;
  void EvaluateComparatorsLocked() noexcept;
  void SyncIrqsLocked();

  PlatformIrqController& irq_ctrl_;
  uint32_t irq_base_ = 0U;
  uint64_t clock_hz_ = kDefaultClockHz;

  mutable std::mutex mu_;
  uint32_t cfg_ = 0U;
  uint32_t count_ = 0U;
  std::array<uint16_t, kNumComparators> cmp_{};
  std::array<bool, kNumComparators> irq_asserted_{};
  Clock::time_point last_update_ = Clock::now();
};

}  // namespace prism
