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

// PCIe MSI controller variant advertised under `/intc@8000000`.
enum class ArmMsiMode : uint8_t {
  NONE = 0,
  ITS = 1,     // Userspace GICv3 ITS (`arm,gic-v3-its` + PCIe `msi-map`)
  GICV2M = 2,  // In-kernel `hv_gic` MSI frame (`arm,gic-v2m-frame` + PCIe `msi-parent`)
};

struct ArmVirtFdtConfig {
  uint32_t num_cpus = 1U;
  uint64_t dram_base = 0x4000'0000ULL;
  uint64_t dram_size = 128ULL * 1024ULL * 1024ULL;
  std::string bootargs;
  std::optional<std::pair<uint64_t, uint64_t>> initrd_range;
  bool enable_its = true;
  ArmMsiMode msi_mode = ArmMsiMode::ITS;
  // Optional GICR base/size override (`0` uses default `kGicrBase` / `num_cpus * kGicrStride`).
  uint64_t gicr_base = 0ULL;
  uint64_t gicr_size = 0ULL;
  // CPU node `compatible` string (`"arm,cortex-a57"` for JIT/IR, `"arm,armv8"` for HVF).
  std::string cpu_compatible = "arm,cortex-a57";
  std::vector<VirtioMmioSlotDesc> virtio_mmio_slots;
  std::optional<PcieHostDesc> pcie_host;
};

// Synthesizes a valid FDT v17 binary image for `ArmVirtBoard`.
Result<std::vector<uint8_t>> BuildArmVirtFdt(const ArmVirtFdtConfig& cfg);

}  // namespace prism
