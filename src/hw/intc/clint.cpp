// =============================================================================
// hw/intc/clint.cpp — Multi-Hart Core Local Interruptor (CLINT) Implementation
// =============================================================================

#include "hw/intc/clint.hpp"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <utility>

#include "core/types.hpp"

namespace prism {
namespace {

// Reads up to `size` little-endian bytes from an arbitrary-width backing register
// spanning `[0, reg_bytes)`.
uint64_t ReadRegSlice(uint64_t reg, uint64_t reg_offset, uint8_t size,
                      uint64_t reg_bytes) noexcept {
  if (reg_offset >= reg_bytes) {
    return 0ULL;
  }

  const uint8_t avail = static_cast<uint8_t>(std::min<uint64_t>(size, reg_bytes - reg_offset));
  const uint64_t shift = reg_offset * 8ULL;
  return (reg >> shift) & WidthMask(avail);
}

// Updates up to `size` little-endian bytes inside a backing register spanning
// `[0, reg_bytes)` without disturbing neighboring byte lanes.
void WriteRegSlice(uint64_t& reg, uint64_t reg_offset, uint8_t size, uint64_t value,
                   uint64_t reg_bytes) noexcept {
  if (reg_offset >= reg_bytes) {
    return;
  }

  const uint8_t avail = static_cast<uint8_t>(std::min<uint64_t>(size, reg_bytes - reg_offset));
  const uint64_t shift = reg_offset * 8ULL;
  const uint64_t mask = WidthMask(avail) << shift;
  reg = (reg & ~mask) | ((value << shift) & mask);
}

}  // namespace

Clint::Clint(uint32_t num_harts, std::function<void(uint32_t hart_id)> on_ipi_wake, uint64_t size)
    : num_harts_(std::clamp<uint32_t>(num_harts, 1U, kMaxHarts)),
      size_(size > 0ULL ? size : kSize),
      on_ipi_wake_(std::move(on_ipi_wake)) {
  for (uint32_t h = 0U; h < kMaxHarts; ++h) {
    msip_[h].store(0U, std::memory_order_relaxed);
    mtimecmp_[h].store(std::numeric_limits<uint64_t>::max(), std::memory_order_relaxed);
  }
}

void Clint::SetIpiWakeCallback(std::function<void(uint32_t hart_id)> cb) {
  std::lock_guard<std::mutex> lock(mu_);
  on_ipi_wake_ = std::move(cb);
}

void Clint::EnableWallClock(uint64_t freq_hz) noexcept {
  std::lock_guard<std::mutex> lock(mu_);
  counter_.EnableWallClock((freq_hz > 0ULL) ? freq_hz : kDefaultTimebaseHz);
}

uint64_t Clint::Mtime() const noexcept {
  return counter_.Now();
}

void Clint::AdvanceTicks(uint64_t ticks) noexcept {
  counter_.AdvanceTicks(ticks);
}

void Clint::AdvanceTo(uint64_t target_mtime) noexcept {
  counter_.AdvanceTo(target_mtime);
}

uint64_t Clint::Read(uint64_t offset, uint8_t size) {
  if (!IsValidAccessSize(size) || offset >= size_) {
    return 0ULL;
  }

  const uint64_t msip_end = kMsipOffset + static_cast<uint64_t>(num_harts_) * 4ULL;
  if (offset >= kMsipOffset && offset < msip_end) {
    const uint64_t rel = offset - kMsipOffset;
    const uint32_t hart = static_cast<uint32_t>(rel / 4ULL);
    const uint64_t val = static_cast<uint64_t>(msip_[hart].load(std::memory_order_acquire));
    return ReadRegSlice(val, rel % 4ULL, size, 4ULL);
  }

  const uint64_t mtimecmp_end = kMtimecmpOffset + static_cast<uint64_t>(num_harts_) * 8ULL;
  if (offset >= kMtimecmpOffset && offset < mtimecmp_end) {
    const uint64_t rel = offset - kMtimecmpOffset;
    const uint32_t hart = static_cast<uint32_t>(rel / 8ULL);
    const uint64_t val = mtimecmp_[hart].load(std::memory_order_acquire);
    return ReadRegSlice(val, rel % 8ULL, size, 8ULL);
  }

  if (offset >= kMtimeOffset && offset < kMtimeOffset + 8ULL) {
    const uint64_t val = Mtime();
    return ReadRegSlice(val, offset - kMtimeOffset, size, 8ULL);
  }

  return 0ULL;
}

void Clint::Write(uint64_t offset, uint8_t size, uint64_t value) {
  if (!IsValidAccessSize(size) || offset >= size_) {
    return;
  }

  std::function<void(uint32_t)> wake_cb;
  uint32_t wake_hart = 0U;
  bool should_wake = false;

  {
    std::lock_guard<std::mutex> lock(mu_);

    const uint64_t msip_end = kMsipOffset + static_cast<uint64_t>(num_harts_) * 4ULL;
    if (offset >= kMsipOffset && offset < msip_end) {
      const uint64_t rel = offset - kMsipOffset;
      const uint32_t hart = static_cast<uint32_t>(rel / 4ULL);
      uint64_t reg = static_cast<uint64_t>(msip_[hart].load(std::memory_order_relaxed));
      WriteRegSlice(reg, rel % 4ULL, size, value, 4ULL);

      // Only bit 0 of `msip[h]` is implemented; upper 31 bits are RAZ/WI.
      const uint32_t next_msip = static_cast<uint32_t>(reg & 1ULL);
      msip_[hart].store(next_msip, std::memory_order_release);
      if (next_msip != 0U && on_ipi_wake_) {
        wake_cb = on_ipi_wake_;
        wake_hart = hart;
        should_wake = true;
      }
    } else {
      const uint64_t mtimecmp_end = kMtimecmpOffset + static_cast<uint64_t>(num_harts_) * 8ULL;
      if (offset >= kMtimecmpOffset && offset < mtimecmp_end) {
        const uint64_t rel = offset - kMtimecmpOffset;
        const uint32_t hart = static_cast<uint32_t>(rel / 8ULL);
        uint64_t reg = mtimecmp_[hart].load(std::memory_order_relaxed);
        WriteRegSlice(reg, rel % 8ULL, size, value, 8ULL);
        mtimecmp_[hart].store(reg, std::memory_order_release);
      } else if (offset >= kMtimeOffset && offset < kMtimeOffset + 8ULL) {
        uint64_t reg = counter_.Now();
        WriteRegSlice(reg, offset - kMtimeOffset, size, value, 8ULL);
        counter_.SetTicks(reg);
      }
    }
  }

  // Invoke wake callback strictly outside `mu_` to avoid lock-order inversion.
  if (should_wake) {
    wake_cb(wake_hart);
  }
}

void Clint::Reset() {
  std::lock_guard<std::mutex> lock(mu_);

  for (uint32_t h = 0U; h < kMaxHarts; ++h) {
    msip_[h].store(0U, std::memory_order_release);
    mtimecmp_[h].store(std::numeric_limits<uint64_t>::max(), std::memory_order_release);
  }

  counter_.Reset();
}

}  // namespace prism
