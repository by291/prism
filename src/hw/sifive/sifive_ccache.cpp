// =============================================================================
// hw/sifive/sifive_ccache.cpp — SiFive FU540-C000 L2 CCache Implementation
// =============================================================================

#include "hw/sifive/sifive_ccache.hpp"

#include <algorithm>
#include <cstdint>

#include "core/types.hpp"

namespace prism {

uint64_t SifiveCCache::Read(uint64_t offset, uint8_t size) {
  if (!IsValidAccessSize(size) || offset >= kSize || (offset & 3ULL) != 0ULL) {
    return 0ULL;
  }

  std::lock_guard<std::mutex> lock(mu_);

  if (offset == kRegConfig) {
    return static_cast<uint64_t>(kConfigValue);
  }
  if (offset == kRegWayEnable) {
    return static_cast<uint64_t>(way_enable_);
  }

  // ECC error addresses, counters, and unimplemented offsets read as 0.
  return 0ULL;
}

uint64_t SifiveCCache::Peek(uint64_t offset, uint8_t size) {
  return Read(offset, size);
}

void SifiveCCache::Write(uint64_t offset, uint8_t size, uint64_t value) {
  if (!IsValidAccessSize(size) || offset >= kSize || (offset & 3ULL) != 0ULL) {
    return;
  }

  std::lock_guard<std::mutex> lock(mu_);

  if (offset == kRegWayEnable) {
    // Hardware `WayEnable` is monotonically non-decreasing up to `ways - 1` (15)
    // and only resets on hardware reset (FU540-C000 Manual §10.4).
    const uint32_t requested =
        std::min<uint32_t>(static_cast<uint32_t>(value & 0xFFULL), kMaxWayEnable);
    if (requested > way_enable_) {
      way_enable_ = requested;
    }
    return;
  }

  // `flush64` (`0x200`) and `flush32` (`0x240`) are accepted as coherent no-ops.
  if (offset == kRegFlush64 || offset == kRegFlush32) {
    return;
  }
}

void SifiveCCache::Reset() {
  std::lock_guard<std::mutex> lock(mu_);
  way_enable_ = 0U;
}

}  // namespace prism
