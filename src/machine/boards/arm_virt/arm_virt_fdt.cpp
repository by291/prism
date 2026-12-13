// =============================================================================
// machine/boards/arm_virt/arm_virt_fdt.cpp — QEMU `virt` ARM64 FDT v17 Builder
// =============================================================================

#include "machine/boards/arm_virt/arm_virt_fdt.hpp"

#include <array>
#include <cstdint>
#include <string>
#include <string_view>

#include <fmt/format.h>

#include "core/host_entropy.hpp"
#include "machine/boards/arm_virt/arm_virt_map.hpp"
#include "machine/boot/fdt_builder.hpp"

namespace prism {

namespace {

constexpr uint32_t kPhandleGic = 0x8001U;
constexpr uint32_t kPhandleApbPclk = 0x8002U;

constexpr uint32_t kGicSpi = 0U;
constexpr uint32_t kGicPpi = 1U;
constexpr uint32_t kIrqTypeLevelHigh = 4U;

}  // namespace

Result<std::vector<uint8_t>> BuildArmVirtFdt(const ArmVirtFdtConfig& cfg) {
  namespace map = arm_virt_map;

  FdtBuilder fdt;
  fdt.BeginNode("");
  fdt.PropString("compatible", "linux,dummy-virt");
  fdt.PropU32("#address-cells", 2U);
  fdt.PropU32("#size-cells", 2U);
  fdt.PropU32("interrupt-parent", kPhandleGic);

  // `/chosen`: kernel command line, stdout serial path, CRNG seed, and initrd.
  fdt.BeginNode("chosen");
  fdt.PropString("bootargs", cfg.bootargs);
  fdt.PropString("stdout-path", fmt::format("/pl011@{:x}", map::kPl011Base));

  std::array<uint8_t, 32> seed{};
  FillHostEntropy(seed);
  fdt.PropBytes("rng-seed", seed);
  if (cfg.initrd_range.has_value()) {
    fdt.PropU64("linux,initrd-start", cfg.initrd_range->first);
    fdt.PropU64("linux,initrd-end", cfg.initrd_range->second);
  }
  fdt.EndNode();

  // `/memory@40000000`
  fdt.BeginNode(fmt::format("memory@{:x}", cfg.dram_base));
  fdt.PropString("device_type", "memory");
  const std::array<uint64_t, 2> mem_reg = {cfg.dram_base, cfg.dram_size};
  fdt.PropU64Array("reg", mem_reg);
  fdt.EndNode();

  // `/cpus`: ARM Cortex-A57 cores booted via PSCI 1.0/0.2 (`hvc`).
  fdt.BeginNode("cpus");
  fdt.PropU32("#address-cells", 1U);
  fdt.PropU32("#size-cells", 0U);
  for (uint32_t c = 0U; c < cfg.num_cpus; ++c) {
    fdt.BeginNode(fmt::format("cpu@{}", c));
    fdt.PropString("device_type", "cpu");
    fdt.PropString("compatible", "arm,cortex-a57");
    fdt.PropU32("reg", c);
    fdt.PropString("enable-method", "psci");
    fdt.EndNode();
  }
  fdt.EndNode();

  // `/psci`
  fdt.BeginNode("psci");
  const std::array<std::string_view, 2> psci_compat = {"arm,psci-1.0", "arm,psci-0.2"};
  fdt.PropStringList("compatible", psci_compat);
  fdt.PropString("method", "hvc");
  fdt.EndNode();

  // `/apb-pclk`: fixed 24 MHz clock feeding PL011 and PL031.
  fdt.BeginNode("apb-pclk");
  fdt.PropString("compatible", "fixed-clock");
  fdt.PropU32("#clock-cells", 0U);
  fdt.PropU32("clock-frequency", map::kApbClockHz);
  fdt.PropString("clock-output-names", "clk24mhz");
  fdt.PropU32("phandle", kPhandleApbPclk);
  fdt.EndNode();

  // `/intc@8000000`: GICv3 Distributor + Redistributor.
  fdt.BeginNode(fmt::format("intc@{:x}", map::kGicdBase));
  fdt.PropString("compatible", "arm,gic-v3");
  fdt.PropU32("#interrupt-cells", 3U);
  fdt.PropU32("#address-cells", 2U);
  fdt.PropU32("#size-cells", 2U);
  fdt.PropEmpty("interrupt-controller");
  fdt.PropEmpty("ranges");
  fdt.PropU32("phandle", kPhandleGic);
  const std::array<uint64_t, 4> gic_reg = {
      map::kGicdBase,
      map::kGicdSize,
      map::kGicrBase,
      static_cast<uint64_t>(cfg.num_cpus) * map::kGicrStride,
  };
  fdt.PropU64Array("reg", gic_reg);
  fdt.EndNode();

  // `/timer`: ARMv8 Generic Timer (Secure Phys 29, NS Phys 30, Virt 27, Hyp 26).
  fdt.BeginNode("timer");
  fdt.PropString("compatible", "arm,armv8-timer");
  fdt.PropEmpty("always-on");
  const std::array<uint32_t, 12> timer_irqs = {
      kGicPpi, map::kPpiSecPhys, kIrqTypeLevelHigh, kGicPpi, map::kPpiNsPhys, kIrqTypeLevelHigh,
      kGicPpi, map::kPpiVirt,    kIrqTypeLevelHigh, kGicPpi, map::kPpiHyp,    kIrqTypeLevelHigh,
  };
  fdt.PropU32Array("interrupts", timer_irqs);
  fdt.EndNode();

  // `/pl011@9000000`: PrimeCell PL011 UART0 (`ttyAMA0`).
  fdt.BeginNode(fmt::format("pl011@{:x}", map::kPl011Base));
  const std::array<std::string_view, 2> pl011_compat = {"arm,pl011", "arm,primecell"};
  fdt.PropStringList("compatible", pl011_compat);
  const std::array<uint64_t, 2> pl011_reg = {map::kPl011Base, map::kPl011Size};
  fdt.PropU64Array("reg", pl011_reg);
  const std::array<uint32_t, 3> pl011_irq = {kGicSpi, map::kSpiUart, kIrqTypeLevelHigh};
  fdt.PropU32Array("interrupts", pl011_irq);
  const std::array<uint32_t, 2> pl011_clks = {kPhandleApbPclk, kPhandleApbPclk};
  fdt.PropU32Array("clocks", pl011_clks);
  const std::array<std::string_view, 2> pl011_clk_names = {"uartclk", "apb_pclk"};
  fdt.PropStringList("clock-names", pl011_clk_names);
  fdt.EndNode();

  // `/pl031@9010000`: PrimeCell PL031 RTC.
  fdt.BeginNode(fmt::format("pl031@{:x}", map::kPl031Base));
  const std::array<std::string_view, 2> pl031_compat = {"arm,pl031", "arm,primecell"};
  fdt.PropStringList("compatible", pl031_compat);
  const std::array<uint64_t, 2> pl031_reg = {map::kPl031Base, map::kPl031Size};
  fdt.PropU64Array("reg", pl031_reg);
  const std::array<uint32_t, 3> pl031_irq = {kGicSpi, map::kSpiRtc, kIrqTypeLevelHigh};
  fdt.PropU32Array("interrupts", pl031_irq);
  fdt.PropU32("clocks", kPhandleApbPclk);
  fdt.PropString("clock-names", "apb_pclk");
  fdt.EndNode();

  fdt.EndNode();
  return fdt.Finish();
}

}  // namespace prism
