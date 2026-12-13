#pragma once

// =============================================================================
// hw/sifive/sifive_gpio.hpp — SiFive Freedom U540 16-Pin GPIO (`sifive,gpio0`)
// =============================================================================
//
// Models the SiFive FU540-C000 16-pin GPIO block (`0x1006_0000`, 4 KiB, PLIC
// IRQs `7..22`), compatible with QEMU `hw/gpio/sifive_gpio.c`, OpenSBI
// `fdt_gpio_sifive.c` + `fdt_reset_gpio.c`, and Linux `drivers/gpio/gpio-sifive.c`:
//   - `0x00` `input_val`  (RO effective pin levels)
//   - `0x04` `input_en`   (R/W)
//   - `0x08` `output_en`  (R/W)
//   - `0x0C` `output_val` (R/W)
//   - `0x10` `pue`        (R/W pull-up enable)
//   - `0x14` `ds`         (R/W drive strength)
//   - `0x18..0x34` `rise_ie/ip`, `fall_ie/ip`, `high_ie/ip`, `low_ie/ip` (W1C `*_ip`)
//   - `0x38` `iof_en`, `0x3C` `iof_sel`, `0x40` `out_xor`
//
// RESET PULL-UPS & ACTIVE-LOW CALLBACK INVARIANT:
// OpenSBI's `sifive_gpio_direction_output()` writes `output_en` BEFORE
// `output_val`. Passing `reset_output_high_mask` (e.g. bits 10 & 11 for
// HiFive Unleashed `gpio-restart` / `gpio-poweroff` external pull-ups) keeps
// `output_val` high at reset so configuring a pin as an inactive output never
// transiently glitches LOW, while explicitly driving the pin LOW invokes its
// registered active-low callback strictly OUTSIDE `mu_`.
// =============================================================================

#include <array>
#include <cstdint>
#include <functional>
#include <mutex>

#include "core/mmio_device.hpp"
#include "hw/intc/irq_controller.hpp"

namespace prism {

// SiFive FU540 16-pin GPIO controller with per-pin PLIC IRQs and active-low hooks.
class SifiveGpio final : public Device {
 public:
  static constexpr uint64_t kSize = 0x1000ULL;
  static constexpr uint32_t kNumPins = 16U;
  static constexpr uint32_t kPinMask = (1U << kNumPins) - 1U;

  // FU540 GPIO 32-bit register offsets (FU540-C000 Manual §17).
  static constexpr uint64_t kRegInputVal = 0x00ULL;
  static constexpr uint64_t kRegInputEn = 0x04ULL;
  static constexpr uint64_t kRegOutputEn = 0x08ULL;
  static constexpr uint64_t kRegOutputVal = 0x0CULL;
  static constexpr uint64_t kRegPue = 0x10ULL;
  static constexpr uint64_t kRegDs = 0x14ULL;
  static constexpr uint64_t kRegRiseIe = 0x18ULL;
  static constexpr uint64_t kRegRiseIp = 0x1CULL;
  static constexpr uint64_t kRegFallIe = 0x20ULL;
  static constexpr uint64_t kRegFallIp = 0x24ULL;
  static constexpr uint64_t kRegHighIe = 0x28ULL;
  static constexpr uint64_t kRegHighIp = 0x2CULL;
  static constexpr uint64_t kRegLowIe = 0x30ULL;
  static constexpr uint64_t kRegLowIp = 0x34ULL;
  static constexpr uint64_t kRegIofEn = 0x38ULL;
  static constexpr uint64_t kRegIofSel = 0x3CULL;
  static constexpr uint64_t kRegOutXor = 0x40ULL;

  SifiveGpio(PlatformIrqController& irq_ctrl, uint32_t irq_base,
             uint32_t reset_output_high_mask = 0U);

  // Registers a callback fired strictly outside `mu_` when `pin` transitions
  // from inactive into actively driven LOW (`output_en[pin] == 1 && level == 0`).
  void SetActiveLowOutputCallback(uint32_t pin, std::function<void()> cb);

  uint64_t Read(uint64_t offset, uint8_t size) override;
  uint64_t Peek(uint64_t offset, uint8_t size) override;
  void Write(uint64_t offset, uint8_t size, uint64_t value) override;
  void Reset() override;

 private:
  uint32_t EffectivePinLevelsLocked() const noexcept;
  uint32_t ActiveLowDrivenMaskLocked() const noexcept;
  void UpdateIrqsLocked();

  PlatformIrqController& irq_ctrl_;
  uint32_t irq_base_ = 7U;
  uint32_t reset_output_high_mask_ = 0U;

  mutable std::mutex mu_;
  uint32_t input_en_ = 0U;
  uint32_t output_en_ = 0U;
  uint32_t output_val_ = 0U;
  uint32_t pue_ = 0U;
  uint32_t ds_ = 0U;
  uint32_t rise_ie_ = 0U;
  uint32_t rise_ip_ = 0U;
  uint32_t fall_ie_ = 0U;
  uint32_t fall_ip_ = 0U;
  uint32_t high_ie_ = 0U;
  uint32_t high_ip_ = 0U;
  uint32_t low_ie_ = 0U;
  uint32_t low_ip_ = 0U;
  uint32_t iof_en_ = 0U;
  uint32_t iof_sel_ = 0U;
  uint32_t out_xor_ = 0U;
  uint32_t last_pin_levels_ = 0U;
  uint32_t last_active_low_driven_ = 0U;

  std::array<std::function<void()>, kNumPins> active_low_cbs_{};
};

}  // namespace prism
