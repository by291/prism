#pragma once

// =============================================================================
// machine/boards/sifive_u/sifive_u_fdt.hpp — SiFive HiFive Unleashed (FU540) DTB Generator
// =============================================================================
//
// Synthesizes a QEMU `sifive_u`-compatible Devicetree Blob (DTB v17) for the
// SiFive HiFive Unleashed (FU540-C000) heterogeneous SoC:
//   - `/` (`sifive,hifive-unleashed-a00`, `sifive,fu540-c000`)
//   - `/gpio-restart` (pin 10 active-low), `/gpio-poweroff` (pin 11 active-low)
//   - `/hfclk` (33.333 MHz), `/rtcclk` (1 MHz)
//   - `/memory@80000000`
//   - `/cpus` (`timebase-frequency = 1 MHz`):
//       * `cpu@0` (E51 M-only monitor, no `mmu-type`, `next-level-cache = <&ccache>`)
//       * `cpu@1..N-1` (U54 Sv39 application cores, `mmu-type = "riscv,sv39"`)
//   - `/soc`: `clint@2000000`, `cache-controller@2010000`, `dma@3000000` (PDMA),
//     `interrupt-controller@c000000` (53-source asymmetric PLIC),
//     `clock-controller@10000000` (PRCI), `serial@10010000` / `serial@10011000`
//     (SiFive UART0/1), `pwm@10020000` / `pwm@10021000`, `spi@10040000`
//     (QSPI0 + `jedec,spi-nor`), `spi@10050000` (QSPI2 + `mmc-spi-slot`),
//     `gpio@10060000`, `otp@10070000`, and `ethernet@10090000` (Cadence GEM +
//     GEMGXL + GMII PHY 0).
// =============================================================================

#include <array>
#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "core/arch/riscv/isa_config.hpp"
#include "core/status.hpp"
#include "machine/boards/sifive_u/sifive_u_map.hpp"

namespace prism {

// Topology parameters used to synthesize a SiFive FU540 (`sifive_u`) DTB.
struct SifiveUFdtConfig {
  uint64_t dram_base = sifive_u_map::kDramBase;
  uint64_t dram_size = 256ULL * 1024ULL * 1024ULL;
  uint32_t num_harts = sifive_u_map::kDefaultHarts;
  IsaConfig e51_isa;
  IsaConfig u54_isa;
  std::string bootargs;
  std::optional<std::pair<uint64_t, uint64_t>> initrd_range;  // `[start, end)` physical range.
  std::array<uint8_t, 6> eth_mac = {0x52U, 0x54U, 0x00U, 0x12U, 0x34U, 0x56U};
};

// Generates a SiFive HiFive Unleashed (`sifive_u`) DTB v17 binary image.
Result<std::vector<uint8_t>> BuildSifiveUFdt(const SifiveUFdtConfig& cfg);

}  // namespace prism
