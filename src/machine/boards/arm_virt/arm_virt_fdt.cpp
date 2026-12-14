// =============================================================================
// machine/boards/arm_virt/arm_virt_fdt.cpp — QEMU `virt` ARM64 FDT v17 Builder
// =============================================================================

#include "machine/boards/arm_virt/arm_virt_fdt.hpp"

#include <array>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

#include <fmt/format.h>

#include "core/host_entropy.hpp"
#include "machine/boards/arm_virt/arm_virt_map.hpp"
#include "machine/boot/fdt_builder.hpp"

namespace prism {

namespace {

constexpr uint32_t kPhandleGic = 0x8001U;
constexpr uint32_t kPhandleApbPclk = 0x8002U;
constexpr uint32_t kPhandleIts = 0x8003U;

constexpr uint32_t kGicSpi = 0U;
constexpr uint32_t kGicPpi = 1U;
constexpr uint32_t kIrqTypeLevelHigh = 4U;

constexpr uint32_t Hi32(uint64_t v) noexcept {
  return static_cast<uint32_t>(v >> 32);
}

constexpr uint32_t Lo32(uint64_t v) noexcept {
  return static_cast<uint32_t>(v & 0xFFFF'FFFFULL);
}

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

  // `/cpus`: ARMv8 cores booted via PSCI 1.0/0.2 (`hvc`).
  const std::string_view cpu_compat = cfg.cpu_compatible.empty()
                                          ? std::string_view("arm,cortex-a57")
                                          : std::string_view(cfg.cpu_compatible);
  fdt.BeginNode("cpus");
  fdt.PropU32("#address-cells", 1U);
  fdt.PropU32("#size-cells", 0U);
  for (uint32_t c = 0U; c < cfg.num_cpus; ++c) {
    fdt.BeginNode(fmt::format("cpu@{}", c));
    fdt.PropString("device_type", "cpu");
    fdt.PropString("compatible", cpu_compat);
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

  // `/intc@8000000`: GICv3 Distributor + Redistributor + optional ITS or GICv2m.
  const uint64_t gicr_base = (cfg.gicr_base != 0ULL) ? cfg.gicr_base : map::kGicrBase;
  const uint64_t gicr_size = (cfg.gicr_size != 0ULL)
                                 ? cfg.gicr_size
                                 : static_cast<uint64_t>(cfg.num_cpus) * map::kGicrStride;
  const ArmMsiMode effective_msi =
      (cfg.msi_mode == ArmMsiMode::ITS && !cfg.enable_its) ? ArmMsiMode::NONE : cfg.msi_mode;

  fdt.BeginNode(fmt::format("intc@{:x}", map::kGicdBase));
  fdt.PropString("compatible", "arm,gic-v3");
  fdt.PropU32("#interrupt-cells", 3U);
  fdt.PropU32("#address-cells", 2U);
  fdt.PropU32("#size-cells", 2U);
  fdt.PropU32("#redistributor-regions", 1U);
  fdt.PropEmpty("interrupt-controller");
  fdt.PropEmpty("ranges");
  fdt.PropU32("phandle", kPhandleGic);
  const std::array<uint64_t, 4> gic_reg = {
      map::kGicdBase,
      map::kGicdSize,
      gicr_base,
      gicr_size,
  };
  fdt.PropU64Array("reg", gic_reg);

  if (effective_msi == ArmMsiMode::ITS) {
    fdt.BeginNode(fmt::format("its@{:x}", map::kGitsBase));
    fdt.PropString("compatible", "arm,gic-v3-its");
    fdt.PropEmpty("msi-controller");
    fdt.PropU32("#msi-cells", 1U);
    fdt.PropU32("phandle", kPhandleIts);
    const std::array<uint64_t, 2> its_reg = {map::kGitsBase, map::kGitsSize};
    fdt.PropU64Array("reg", its_reg);
    fdt.EndNode();
  } else if (effective_msi == ArmMsiMode::GICV2M) {
    fdt.BeginNode(fmt::format("v2m@{:x}", map::kGicv2mBase));
    fdt.PropString("compatible", "arm,gic-v2m-frame");
    fdt.PropEmpty("msi-controller");
    fdt.PropU32("phandle", kPhandleIts);
    const std::array<uint64_t, 2> v2m_reg = {map::kGicv2mBase, map::kGicv2mSize};
    fdt.PropU64Array("reg", v2m_reg);
    fdt.EndNode();
  }

  fdt.EndNode();  // `/intc@8000000`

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

  // Active VirtIO-MMIO v2 device slots (`--virtio-transport mmio`).
  for (const VirtioMmioSlotDesc& slot : cfg.virtio_mmio_slots) {
    if (slot.irq < 32U) {
      continue;
    }
    const uint32_t spi = slot.irq - 32U;
    fdt.BeginNode(fmt::format("virtio_mmio@{:x}", slot.base));
    fdt.PropString("compatible", "virtio,mmio");
    fdt.PropEmpty("dma-coherent");
    const std::array<uint64_t, 2> reg = {slot.base, slot.size};
    fdt.PropU64Array("reg", reg);
    const std::array<uint32_t, 3> irq = {kGicSpi, spi, kIrqTypeLevelHigh};
    fdt.PropU32Array("interrupts", irq);
    fdt.EndNode();
  }

  // PCIe ECAM Root Complex (`pci-host-ecam-generic`) with GICv3 ITS `msi-map`
  // and 10-cell shared INTx `interrupt-map` (SPIs `3..6`).
  if (cfg.pcie_host.has_value()) {
    const PcieHostDesc& pci = *cfg.pcie_host;
    const uint32_t max_bus =
        (pci.ecam_size >= 0x10'0000ULL)
            ? static_cast<uint32_t>(std::min<uint64_t>(255ULL, (pci.ecam_size >> 20) - 1ULL))
            : 0U;

    fdt.BeginNode(fmt::format("pcie@{:x}", pci.ecam_base));
    fdt.PropString("compatible", "pci-host-ecam-generic");
    fdt.PropString("device_type", "pci");
    fdt.PropU32("#address-cells", 3U);
    fdt.PropU32("#size-cells", 2U);
    fdt.PropU32("#interrupt-cells", 1U);
    fdt.PropU32("linux,pci-domain", 0U);
    const std::array<uint32_t, 2> bus_range = {0x00U, max_bus};
    fdt.PropU32Array("bus-range", bus_range);
    fdt.PropEmpty("dma-coherent");

    if (effective_msi == ArmMsiMode::ITS) {
      // 1:1 PCI Requester ID (`0x0000..0xFFFF`) -> GICv3 ITS DeviceID.
      const std::array<uint32_t, 4> msi_map = {0x00U, kPhandleIts, 0x00U, 0x10000U};
      fdt.PropU32Array("msi-map", msi_map);
    } else if (effective_msi == ArmMsiMode::GICV2M) {
      fdt.PropU32("msi-parent", kPhandleIts);
    }

    const std::array<uint64_t, 2> ecam_reg = {pci.ecam_base, pci.ecam_size};
    fdt.PropU64Array("reg", ecam_reg);

    const std::array<uint32_t, 14> ranges = {
        0x0200'0000U,          Hi32(pci.mmio32_base), Lo32(pci.mmio32_base), Hi32(pci.mmio32_base),
        Lo32(pci.mmio32_base), Hi32(pci.mmio32_size), Lo32(pci.mmio32_size), 0x0300'0000U,
        Hi32(pci.mmio64_base), Lo32(pci.mmio64_base), Hi32(pci.mmio64_base), Lo32(pci.mmio64_base),
        Hi32(pci.mmio64_size), Lo32(pci.mmio64_size),
    };
    fdt.PropU32Array("ranges", ranges);

    const std::array<uint32_t, 4> irq_mask = {0x1800U, 0U, 0U, 0x07U};
    fdt.PropU32Array("interrupt-map-mask", irq_mask);

    // Each row has 10 u32 cells: 4 child cells (`phys_hi 0 0 pin`), 1 parent
    // phandle (`kPhandleGic`), 2 parent unit-address cells (`0 0`, required
    // because `/intc@8000000` has `#address-cells = <2>`), and 3 GIC cells
    // (`0 spi 4`).
    const uint32_t spi_base = (pci.irq_base >= 32U) ? (pci.irq_base - 32U) : map::kSpiPcieBase;
    std::vector<uint32_t> irq_map;
    irq_map.reserve(16U * 10U);
    for (uint32_t slot_mod = 0U; slot_mod < map::kPcieIrqCount; ++slot_mod) {
      const uint32_t phys_hi = slot_mod << 11;
      for (uint32_t pin = 1U; pin <= map::kPcieIrqCount; ++pin) {
        const uint32_t mapped_spi = spi_base + ((slot_mod + (pin - 1U)) & 3U);
        irq_map.push_back(phys_hi);
        irq_map.push_back(0U);
        irq_map.push_back(0U);
        irq_map.push_back(pin);
        irq_map.push_back(kPhandleGic);
        irq_map.push_back(0U);
        irq_map.push_back(0U);
        irq_map.push_back(kGicSpi);
        irq_map.push_back(mapped_spi);
        irq_map.push_back(kIrqTypeLevelHigh);
      }
    }
    fdt.PropU32Array("interrupt-map", irq_map);

    fdt.EndNode();  // `/pcie@3f000000`
  }

  fdt.EndNode();  // `/`
  return fdt.Finish();
}

}  // namespace prism
