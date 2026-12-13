// =============================================================================
// hw/sifive/sifive_lim_sram.cpp — SiFive FU540 L2 LIM SRAM Implementation
// =============================================================================

#include "hw/sifive/sifive_lim_sram.hpp"

#include <cstdint>

namespace prism {

uint64_t SifiveLimSram::Read(uint64_t offset, uint8_t size) {
  if (size == 0U || size > 8U || (size & (size - 1U)) != 0U) {
    return 0ULL;
  }
  if (offset > size_ || static_cast<uint64_t>(size) > size_ - offset) {
    return 0ULL;
  }

  std::lock_guard<std::mutex> lock(mu_);
  if (data_.empty()) {
    return 0ULL;
  }

  uint64_t value = 0ULL;
  for (uint8_t i = 0U; i < size; ++i) {
    value |= static_cast<uint64_t>(data_[static_cast<size_t>(offset) + i]) << (i * 8U);
  }
  return value;
}

uint64_t SifiveLimSram::Peek(uint64_t offset, uint8_t size) {
  return Read(offset, size);
}

void SifiveLimSram::Write(uint64_t offset, uint8_t size, uint64_t value) {
  if (size == 0U || size > 8U || (size & (size - 1U)) != 0U) {
    return;
  }
  if (offset > size_ || static_cast<uint64_t>(size) > size_ - offset) {
    return;
  }

  std::lock_guard<std::mutex> lock(mu_);
  if (data_.empty()) {
    if (value == 0ULL) {
      return;
    }
    data_.assign(static_cast<size_t>(size_), 0U);
  }

  for (uint8_t i = 0U; i < size; ++i) {
    data_[static_cast<size_t>(offset) + i] = static_cast<uint8_t>((value >> (i * 8U)) & 0xFFULL);
  }
}

void SifiveLimSram::Reset() {
  std::lock_guard<std::mutex> lock(mu_);
  data_.clear();
  data_.shrink_to_fit();
}

bool SifiveLimSram::IsAllocated() const {
  std::lock_guard<std::mutex> lock(mu_);
  return !data_.empty();
}

}  // namespace prism
