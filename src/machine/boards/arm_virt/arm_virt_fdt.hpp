#pragma once

// =============================================================================
// machine/boards/arm_virt/arm_virt_fdt.hpp — QEMU `virt` ARM64 Devicetree (DTB)
// =============================================================================
//
// Generates a `libfdt`-validated Flattened Device Tree (DTB v17) describing
// the QEMU `virt` ARM64 core hardware topology (`/cpus`, `/psci`, `/intc`,
// `/timer`, `/pl011`, `/pl031`, `/apb-pclk`, `/memory`, `/chosen`).
// =============================================================================

#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "core/status.hpp"

namespace prism {

struct ArmVirtFdtConfig {
  uint32_t num_cpus = 1U;
  uint64_t dram_base = 0x4000'0000ULL;
  uint64_t dram_size = 128ULL * 1024ULL * 1024ULL;
  std::string bootargs;
  std::optional<std::pair<uint64_t, uint64_t>> initrd_range;
};

// Synthesizes a valid FDT v17 binary image for `ArmVirtBoard`.
Result<std::vector<uint8_t>> BuildArmVirtFdt(const ArmVirtFdtConfig& cfg);

}  // namespace prism
