#pragma once

// =============================================================================
// hw/sifive/sifive_lim_sram.hpp — SiFive FU540 L2 Loosely Integrated Memory SRAM
// =============================================================================
//
// Models the SiFive FU540-C000 L2 Loosely Integrated Memory (`L2 LIM`) scratch
// SRAM window mapped at `0x0800_0000` (`0x1E0000` bytes = 1.875 MiB, matching
// FU540 Manual §10 and QEMU `hw/riscv/sifive_u.c`).
//
// MEMORY FOOTPRINT:
//   Storage is allocated lazily on the first non-zero guest write so boards
//   booting Linux directly in DRAM (`0x8000_0000`) consume zero host RAM for
//   L2 LIM, while bare-metal/U-Boot/FSBL firmware accessing `0x0800_0000` sees
//   full 1/2/4/8-byte little-endian read/write SRAM semantics.
// =============================================================================

#include <cstddef>
#include <cstdint>
#include <mutex>
#include <vector>

#include "core/mmio_device.hpp"

namespace prism {

// Lazy-allocated SiFive FU540 L2 LIM SRAM (`0x0800_0000`, 1.875 MiB).
class SifiveLimSram final : public Device {
 public:
  static constexpr uint64_t kDefaultSize = 0x001E'0000ULL;

  explicit SifiveLimSram(uint64_t size = kDefaultSize) : size_(size) {}

  uint64_t Read(uint64_t offset, uint8_t size) override;
  uint64_t Peek(uint64_t offset, uint8_t size) override;
  void Write(uint64_t offset, uint8_t size, uint64_t value) override;
  void Reset() override;

  uint64_t Size() const noexcept { return size_; }

  // Returns true iff backing host storage has been materialized by a write.
  bool IsAllocated() const;

 private:
  uint64_t size_ = kDefaultSize;
  mutable std::mutex mu_;
  std::vector<uint8_t> data_;
};

}  // namespace prism
