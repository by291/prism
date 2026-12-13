#pragma once

// =============================================================================
// machine/boards/virt/virt_fdt.hpp — QEMU `virt` RISC-V Flattened Device Tree Generator
// =============================================================================
//
// Synthesizes a complete QEMU `virt`-compatible DTB v17 binary image consumed
// by upstream OpenSBI (`fw_dynamic.bin` / `fw_jump.bin`) and Linux:
//   - `/` (`riscv-virtio,qemu`), `/poweroff`, `/reboot` (`syscon-*`)
//   - `/memory@<dram_base>`
//   - `/cpus` (`cpu@0..N-1` with `riscv,sv57`, canonical `riscv,isa` &
//     `riscv,isa-extensions`, 64B `cboz`/`cbom` block sizes, `riscv,cpu-intc`,
//     and `cpu-map`)
//   - `/aliases`, `/chosen` (`stdout-path`, `bootargs`, optional initrd, RNG seed)
//   - `/soc` (`clint`, PLIC or dual-domain M/S APLIC + optional M/S IMSIC,
//     NS16550A UART0, SiFive Test, Goldfish RTC, optional VirtIO-MMIO slots,
//     and optional PCIe ECAM Root Complex with optional `msi-parent`).
// =============================================================================

#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "core/arch/riscv/isa_config.hpp"
#include "core/status.hpp"
#include "machine/boards/virt/virt_map.hpp"
#include "machine/platform_config.hpp"

namespace prism {

// Platform topology parameters used to synthesize a QEMU `virt`-compatible DTB.
struct VirtFdtConfig {
  uint64_t dram_base = virt_map::kDramBase;
  uint64_t dram_size = 256ULL * 1024ULL * 1024ULL;
  uint32_t num_harts = 1U;
  IsaConfig isa;
  AiaMode aia_mode = AiaMode::NONE;
  std::string bootargs;
  std::optional<std::pair<uint64_t, uint64_t>> initrd_range;  // `[start, end)` physical range.
  std::vector<virt_map::VirtioMmioSlotDesc> virtio_mmio_slots;
  std::optional<virt_map::PcieHostFdtDesc> pcie_host;
};

// Generates a complete QEMU `virt`-compatible RISC-V DTB v17 binary image.
Result<std::vector<uint8_t>> BuildVirtFdt(const VirtFdtConfig& cfg);

}  // namespace prism
