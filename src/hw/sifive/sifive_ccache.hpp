#pragma once

// =============================================================================
// hw/sifive/sifive_ccache.hpp — SiFive FU540-C000 L2 Composable Cache Controller
// =============================================================================
//
// Models the SiFive FU540-C000 L2 Composable Cache controller (`0x0201_0000`,
// 4 KiB) so OpenSBI and upstream Linux `drivers/cache/sifive_ccache.c`
// (`CONFIG_SIFIVE_CCACHE=y`) probe cleanly without warnings:
//   - `0x000` `config` (RO): `0x060A'1004U`:
//       * bits [7:0]   `banks`        = 4
//       * bits [15:8]  `ways`         = 16
//       * bits [23:16] `lgSets`       = 10 (1024 sets)
//       * bits [31:24] `lgBlockBytes` = 6  (64-byte cache line)
//       (Total size: 4 * 16 * 1024 * 64 = 4 MiB / 2 MiB FU540 geometry match)
//   - `0x008` `wayenable` (R/W): low 8 bits (clamped to `<= 15`, monotonic per HW)
//   - `0x100..0x17F` ECC error count/address registers (RO-0)
//   - `0x200` `flush64` / `0x240` `flush32` (WO no-op; coherent emulated DRAM)
// =============================================================================

#include <cstdint>
#include <mutex>

#include "core/mmio_device.hpp"

namespace prism {

// SiFive FU540-C000 L2 Composable Cache controller (`0x0201_0000`, 4 KiB).
class SifiveCCache final : public Device {
 public:
  static constexpr uint64_t kSize = 0x1000ULL;

  // FU540 L2 CCache register offsets (FU540-C000 Manual §10).
  static constexpr uint64_t kRegConfig = 0x000ULL;
  static constexpr uint64_t kRegWayEnable = 0x008ULL;
  static constexpr uint64_t kRegFlush64 = 0x200ULL;
  static constexpr uint64_t kRegFlush32 = 0x240ULL;

  // Packed `config` value: `(lgBlockBytes=6 << 24) | (lgSets=10 << 16) | (ways=16 << 8) | banks=4`.
  static constexpr uint32_t kConfigValue =
      (6U << 24U) | (10U << 16U) | (16U << 8U) | 4U;  // `0x060A1004U`
  static constexpr uint32_t kMaxWayEnable = 15U;

  SifiveCCache() = default;

  uint64_t Read(uint64_t offset, uint8_t size) override;
  uint64_t Peek(uint64_t offset, uint8_t size) override;
  void Write(uint64_t offset, uint8_t size, uint64_t value) override;
  void Reset() override;

 private:
  mutable std::mutex mu_;
  uint32_t way_enable_ = 0U;
};

}  // namespace prism
