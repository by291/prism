// =============================================================================
// hw/sifive/sifive_gpio.cpp — SiFive Freedom U540 16-Pin GPIO Implementation
// =============================================================================

#include "hw/sifive/sifive_gpio.hpp"

#include <cstdint>
#include <utility>
#include <vector>

namespace prism {

SifiveGpio::SifiveGpio(PlatformIrqController& irq_ctrl, uint32_t irq_base,
                       uint32_t reset_output_high_mask)
    : irq_ctrl_(irq_ctrl),
      irq_base_(irq_base),
      reset_output_high_mask_(reset_output_high_mask & kPinMask) {
  Reset();
}

void SifiveGpio::SetActiveLowOutputCallback(uint32_t pin, std::function<void()> cb) {
  if (pin >= kNumPins) {
    return;
  }

  std::lock_guard<std::mutex> lock(mu_);
  active_low_cbs_[pin] = std::move(cb);
}

uint32_t SifiveGpio::EffectivePinLevelsLocked() const noexcept {
  // Driven pins reflect `(output_val ^ out_xor)`; undriven pins float to
  // enabled internal pull-ups (`pue`) or external board pull-ups.
  const uint32_t driven = output_en_ & kPinMask;
  const uint32_t driven_levels = (output_val_ ^ out_xor_) & driven;
  const uint32_t undriven_levels = (pue_ | reset_output_high_mask_) & (~driven & kPinMask);
  return (driven_levels | undriven_levels) & kPinMask;
}

uint32_t SifiveGpio::ActiveLowDrivenMaskLocked() const noexcept {
  const uint32_t effective_out = (output_val_ ^ out_xor_) & kPinMask;
  return output_en_ & (~effective_out & kPinMask);
}

void SifiveGpio::UpdateIrqsLocked() {
  const uint32_t levels = EffectivePinLevelsLocked();
  const uint32_t rose = levels & (~last_pin_levels_ & kPinMask);
  const uint32_t fell = last_pin_levels_ & (~levels & kPinMask);
  last_pin_levels_ = levels;

  rise_ip_ |= rose;
  fall_ip_ |= fell;
  high_ip_ |= levels;
  low_ip_ |= (~levels & kPinMask);

  const uint32_t pending =
      (rise_ie_ & rise_ip_) | (fall_ie_ & fall_ip_) | (high_ie_ & high_ip_) | (low_ie_ & low_ip_);

  // Strict lock hierarchy: `SifiveGpio::mu_` -> leaf IRQ controller lock.
  for (uint32_t pin = 0U; pin < kNumPins; ++pin) {
    irq_ctrl_.SetIrq(irq_base_ + pin, ((pending >> pin) & 1U) != 0U);
  }
}

uint64_t SifiveGpio::Read(uint64_t offset, uint8_t size) {
  if (size != 4U || (offset & 3ULL) != 0ULL || offset >= kSize) {
    return 0ULL;
  }

  std::lock_guard<std::mutex> lock(mu_);

  switch (offset) {
    case kRegInputVal:
      return static_cast<uint64_t>(EffectivePinLevelsLocked() & (input_en_ | output_en_));
    case kRegInputEn:
      return static_cast<uint64_t>(input_en_);
    case kRegOutputEn:
      return static_cast<uint64_t>(output_en_);
    case kRegOutputVal:
      return static_cast<uint64_t>(output_val_);
    case kRegPue:
      return static_cast<uint64_t>(pue_);
    case kRegDs:
      return static_cast<uint64_t>(ds_);
    case kRegRiseIe:
      return static_cast<uint64_t>(rise_ie_);
    case kRegRiseIp:
      return static_cast<uint64_t>(rise_ip_);
    case kRegFallIe:
      return static_cast<uint64_t>(fall_ie_);
    case kRegFallIp:
      return static_cast<uint64_t>(fall_ip_);
    case kRegHighIe:
      return static_cast<uint64_t>(high_ie_);
    case kRegHighIp:
      return static_cast<uint64_t>(high_ip_);
    case kRegLowIe:
      return static_cast<uint64_t>(low_ie_);
    case kRegLowIp:
      return static_cast<uint64_t>(low_ip_);
    case kRegIofEn:
      return static_cast<uint64_t>(iof_en_);
    case kRegIofSel:
      return static_cast<uint64_t>(iof_sel_);
    case kRegOutXor:
      return static_cast<uint64_t>(out_xor_);
    default:
      return 0ULL;
  }
}

uint64_t SifiveGpio::Peek(uint64_t offset, uint8_t size) {
  // All GPIO register reads are strictly side-effect-free.
  return Read(offset, size);
}

void SifiveGpio::Write(uint64_t offset, uint8_t size, uint64_t value) {
  if (size != 4U || (offset & 3ULL) != 0ULL || offset >= kSize) {
    return;
  }

  const uint32_t val = static_cast<uint32_t>(value) & kPinMask;
  std::vector<std::function<void()>> triggered_cbs;

  {
    std::lock_guard<std::mutex> lock(mu_);

    switch (offset) {
      case kRegInputEn:
        input_en_ = val;
        break;
      case kRegOutputEn:
        output_en_ = val;
        break;
      case kRegOutputVal:
        output_val_ = val;
        break;
      case kRegPue:
        pue_ = val;
        break;
      case kRegDs:
        ds_ = val;
        break;
      case kRegRiseIe:
        rise_ie_ = val;
        break;
      case kRegRiseIp:
        rise_ip_ &= ~val;
        break;
      case kRegFallIe:
        fall_ie_ = val;
        break;
      case kRegFallIp:
        fall_ip_ &= ~val;
        break;
      case kRegHighIe:
        high_ie_ = val;
        break;
      case kRegHighIp:
        high_ip_ &= ~val;
        break;
      case kRegLowIe:
        low_ie_ = val;
        break;
      case kRegLowIp:
        low_ip_ &= ~val;
        break;
      case kRegIofEn:
        iof_en_ = val;
        break;
      case kRegIofSel:
        iof_sel_ = val;
        break;
      case kRegOutXor:
        out_xor_ = val;
        break;
      default:
        return;
    }

    UpdateIrqsLocked();

    // Detect edges entering actively-driven LOW state (`output_en == 1 && level == 0`).
    const uint32_t cur_active_low = ActiveLowDrivenMaskLocked();
    const uint32_t newly_asserted = cur_active_low & (~last_active_low_driven_ & kPinMask);
    last_active_low_driven_ = cur_active_low;

    for (uint32_t pin = 0U; pin < kNumPins; ++pin) {
      if (((newly_asserted >> pin) & 1U) != 0U && active_low_cbs_[pin]) {
        triggered_cbs.push_back(active_low_cbs_[pin]);
      }
    }
  }

  // Invoke board reset/poweroff hooks strictly outside `mu_`.
  for (auto& cb : triggered_cbs) {
    cb();
  }
}

void SifiveGpio::Reset() {
  std::lock_guard<std::mutex> lock(mu_);

  input_en_ = 0U;
  output_en_ = 0U;
  output_val_ = reset_output_high_mask_;
  pue_ = reset_output_high_mask_;
  ds_ = 0U;
  rise_ie_ = 0U;
  rise_ip_ = 0U;
  fall_ie_ = 0U;
  fall_ip_ = 0U;
  high_ie_ = 0U;
  high_ip_ = 0U;
  low_ie_ = 0U;
  low_ip_ = 0U;
  iof_en_ = 0U;
  iof_sel_ = 0U;
  out_xor_ = 0U;

  last_pin_levels_ = EffectivePinLevelsLocked();
  last_active_low_driven_ = 0U;

  for (uint32_t pin = 0U; pin < kNumPins; ++pin) {
    irq_ctrl_.SetIrq(irq_base_ + pin, false);
  }
}

}  // namespace prism
