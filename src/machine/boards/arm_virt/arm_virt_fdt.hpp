#pragma once

// =============================================================================
// machine/boards/arm_virt/arm_virt_fdt.hpp — QEMU `virt` ARM64 Devicetree (DTB)
// =============================================================================
//
// Generates a `libfdt`-validated Flattened Device Tree (DTB v17) describing
// the QEMU `virt` ARM64 hardware topology (`/cpus`, `/psci`, `/intc` + child
// `its@8080000`, `/timer`, `/pl011`, `/pl031`, `/apb-pclk`, active
// `/virtio_mmio` slots, `/pcie` with `msi-map` + 10-cell `interrupt-map`,
// `/memory`, and `/chosen`).
// =============================================================================

#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "core/status.hpp"
#include "machine/boards/virtio_board_host.hpp"

namespace prism {

struct ArmVirtFdtConfig {
  uint32_t num_cpus = 1U;
  uint64_t dram_base = 0x4000'0000ULL;
  uint64_t dram_size = 128ULL * 1024ULL * 1024ULL;
  std::string bootargs;
  std::optional<std::pair<uint64_t, uint64_t>> initrd_range;
  bool enable_its = true;
  std::vector<VirtioMmioSlotDesc> virtio_mmio_slots;
  std::optional<PcieHostDesc> pcie_host;
};

// Synthesizes a valid FDT v17 binary image for `ArmVirtBoard`.
Result<std::vector<uint8_t>> BuildArmVirtFdt(const ArmVirtFdtConfig& cfg);

}  // namespace prism
