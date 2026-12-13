// =============================================================================
// machine/boards/virt/virt_fdt.cpp — QEMU `virt` RISC-V Flattened Device Tree Generator
// =============================================================================

#include "machine/boards/virt/virt_fdt.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

#include <fmt/format.h>

#include "core/host_entropy.hpp"
#include "machine/boards/virt/virt_map.hpp"
#include "machine/boot/fdt_builder.hpp"

namespace prism {
namespace {

// RISC-V local interrupt cause codes referenced by `interrupts-extended`.
constexpr uint32_t kIrqMSoft = 3U;
constexpr uint32_t kIrqMTimer = 7U;
constexpr uint32_t kIrqSExt = 9U;
constexpr uint32_t kIrqMExt = 11U;

// Standard Devicetree interrupt trigger type (`IRQ_TYPE_LEVEL_HIGH`, 2nd cell
// of APLIC `#interrupt-cells = <2>` specifiers).
constexpr uint32_t kIrqTypeLevelHigh = 4U;

// Deterministic phandle assignments across QEMU `virt` nodes.
constexpr uint32_t CpuPhandle(uint32_t hart_id) noexcept {
  return 1U + (hart_id * 2U);
}
constexpr uint32_t IntcPhandle(uint32_t hart_id) noexcept {
  return 2U + (hart_id * 2U);
}
constexpr uint32_t kPlicPhandle = 100U;
constexpr uint32_t kTestPhandle = 101U;
constexpr uint32_t kMAplicPhandle = 102U;
constexpr uint32_t kSAplicPhandle = 103U;
constexpr uint32_t kMImsicPhandle = 104U;
constexpr uint32_t kSImsicPhandle = 105U;

}  // namespace

Result<std::vector<uint8_t>> BuildVirtFdt(const VirtFdtConfig& cfg) {
  if (cfg.num_harts == 0U || cfg.num_harts > virt_map::kMaxHarts) {
    return Status::Errorf(ErrorCode::INVALID_ARGUMENT,
                          "BuildVirtFdt: num_harts must be in 1..{} (got {})", virt_map::kMaxHarts,
                          cfg.num_harts);
  }
  if (cfg.dram_size == 0ULL) {
    return Status::Error(ErrorCode::INVALID_ARGUMENT, "BuildVirtFdt: dram_size must be non-zero");
  }
  if (cfg.initrd_range.has_value() && cfg.initrd_range->first > cfg.initrd_range->second) {
    return Status::Error(ErrorCode::INVALID_ARGUMENT,
                         "BuildVirtFdt: initrd_range start exceeds end");
  }

  const bool use_aia = (cfg.aia_mode != AiaMode::NONE);
  const bool use_imsic = (cfg.aia_mode == AiaMode::APLIC_IMSIC);
  const uint32_t max_irq_source = use_aia ? virt_map::kAplicNumSources : virt_map::kPlicNumSources;

  if (cfg.pcie_host.has_value()) {
    const virt_map::PcieHostFdtDesc& pci = *cfg.pcie_host;
    if (pci.ecam_size == 0ULL || pci.mmio32_size == 0ULL || pci.mmio64_size == 0ULL ||
        pci.irq_base == 0U || pci.irq_base + virt_map::kPcieIrqCount - 1U > max_irq_source) {
      return Status::Errorf(ErrorCode::INVALID_ARGUMENT,
                            "BuildVirtFdt: invalid PCIe host descriptor (ecam=0x{:x}+0x{:x}, "
                            "irq_base={})",
                            pci.ecam_base, pci.ecam_size, pci.irq_base);
    }
  }

  // Validate active VirtIO-MMIO slot descriptors up front so malformed or
  // colliding apertures fail cleanly instead of emitting broken Devicetrees.
  for (size_t i = 0U; i < cfg.virtio_mmio_slots.size(); ++i) {
    const virt_map::VirtioMmioSlotDesc& slot = cfg.virtio_mmio_slots[i];
    if (slot.size == 0ULL || slot.irq == 0U || slot.irq > max_irq_source) {
      return Status::Errorf(ErrorCode::INVALID_ARGUMENT,
                            "BuildVirtFdt: invalid VirtIO-MMIO slot {} (base=0x{:x}, size=0x{:x}, "
                            "irq={})",
                            slot.slot, slot.base, slot.size, slot.irq);
    }

    for (size_t j = 0U; j < i; ++j) {
      const virt_map::VirtioMmioSlotDesc& prev = cfg.virtio_mmio_slots[j];
      if (prev.base == slot.base || prev.irq == slot.irq) {
        return Status::Errorf(ErrorCode::INVALID_ARGUMENT,
                              "BuildVirtFdt: duplicate VirtIO-MMIO base/IRQ across slots {} and {}",
                              prev.slot, slot.slot);
      }
    }
  }

  std::string isa_str;
  std::vector<std::string_view> isa_extensions;
  cfg.isa.FormatFdtIsa(isa_str, isa_extensions);

  const std::string uart_node = fmt::format("serial@{:x}", virt_map::kUartBase);
  const std::string uart_path = fmt::format("/soc/{}", uart_node);

  FdtBuilder fdt;
  fdt.BeginNode("");
  fdt.PropU32("#address-cells", 2U);
  fdt.PropU32("#size-cells", 2U);
  fdt.PropString("compatible", "riscv-virtio");
  fdt.PropString("model", "riscv-virtio,qemu");

  // `syscon-poweroff` and `syscon-reboot` wired to `/soc/test@<base>`.
  fdt.BeginNode("poweroff");
  fdt.PropString("compatible", "syscon-poweroff");
  fdt.PropU32("regmap", kTestPhandle);
  fdt.PropU32("offset", 0U);
  fdt.PropU32("value", virt_map::kSifiveFinisherPass);
  fdt.EndNode();

  fdt.BeginNode("reboot");
  fdt.PropString("compatible", "syscon-reboot");
  fdt.PropU32("regmap", kTestPhandle);
  fdt.PropU32("offset", 0U);
  fdt.PropU32("value", virt_map::kSifiveFinisherReset);
  fdt.EndNode();

  // Main DRAM region (`/memory@<dram_base>`).
  fdt.BeginNode(fmt::format("memory@{:x}", cfg.dram_base));
  fdt.PropString("device_type", "memory");
  const std::array<uint64_t, 2> mem_reg{cfg.dram_base, cfg.dram_size};
  fdt.PropU64Array("reg", mem_reg);
  fdt.EndNode();

  // CPU topology (`/cpus/cpu@0..N-1` + `cpu-map`).
  fdt.BeginNode("cpus");
  fdt.PropU32("#address-cells", 1U);
  fdt.PropU32("#size-cells", 0U);
  fdt.PropU32("timebase-frequency", virt_map::kTimebaseHz);

  for (uint32_t h = 0; h < cfg.num_harts; ++h) {
    fdt.BeginNode(fmt::format("cpu@{}", h));
    fdt.PropU32("phandle", CpuPhandle(h));
    fdt.PropString("device_type", "cpu");
    fdt.PropU32("reg", h);
    fdt.PropString("status", "okay");
    fdt.PropString("compatible", "riscv");
    fdt.PropString("mmu-type", "riscv,sv57");
    fdt.PropString("riscv,isa-base", "rv64i");
    fdt.PropString("riscv,isa", isa_str);
    if (!isa_extensions.empty()) {
      fdt.PropStringList("riscv,isa-extensions", isa_extensions);
    }
    if (cfg.isa.Has(IsaExt::ZICBOZ)) {
      fdt.PropU32("riscv,cboz-block-size", 64U);
    }
    if (cfg.isa.Has(IsaExt::ZICBOM)) {
      fdt.PropU32("riscv,cbom-block-size", 64U);
    }

    fdt.BeginNode("interrupt-controller");
    fdt.PropU32("#interrupt-cells", 1U);
    fdt.PropEmpty("interrupt-controller");
    fdt.PropString("compatible", "riscv,cpu-intc");
    fdt.PropU32("phandle", IntcPhandle(h));
    fdt.EndNode();

    fdt.EndNode();
  }

  fdt.BeginNode("cpu-map");
  fdt.BeginNode("cluster0");
  for (uint32_t h = 0; h < cfg.num_harts; ++h) {
    fdt.BeginNode(fmt::format("core{}", h));
    fdt.PropU32("cpu", CpuPhandle(h));
    fdt.EndNode();
  }
  fdt.EndNode();
  fdt.EndNode();

  fdt.EndNode();  // `/cpus`

  // Console alias and `/chosen` boot parameters.
  fdt.BeginNode("aliases");
  fdt.PropString("serial0", uart_path);
  fdt.EndNode();

  fdt.BeginNode("chosen");
  fdt.PropString("stdout-path", uart_path);
  if (!cfg.bootargs.empty()) {
    fdt.PropString("bootargs", cfg.bootargs);
  }
  if (cfg.initrd_range.has_value()) {
    fdt.PropU64("linux,initrd-start", cfg.initrd_range->first);
    fdt.PropU64("linux,initrd-end", cfg.initrd_range->second);
  }
  std::array<uint8_t, 32> rng_seed{};
  FillHostEntropy(rng_seed);
  fdt.PropBytes("rng-seed", rng_seed);
  fdt.EndNode();

  // `/soc` MMIO bus housing CLINT, PLIC/AIA, NS16550A UART, SiFive Test, RTC, and VirtIO/PCIe.
  fdt.BeginNode("soc");
  fdt.PropU32("#address-cells", 2U);
  fdt.PropU32("#size-cells", 2U);
  fdt.PropString("compatible", "simple-bus");
  fdt.PropEmpty("ranges");

  // CLINT: M-mode software (3) and timer (7) interrupts per hart.
  {
    fdt.BeginNode(fmt::format("clint@{:x}", virt_map::kClintBase));
    const std::array<std::string_view, 2> compat{"sifive,clint0", "riscv,clint0"};
    fdt.PropStringList("compatible", compat);
    const std::array<uint64_t, 2> reg{virt_map::kClintBase, virt_map::kClintSize};
    fdt.PropU64Array("reg", reg);

    std::vector<uint32_t> irqs;
    irqs.reserve(static_cast<size_t>(cfg.num_harts) * 4U);
    for (uint32_t h = 0; h < cfg.num_harts; ++h) {
      irqs.push_back(IntcPhandle(h));
      irqs.push_back(kIrqMSoft);
      irqs.push_back(IntcPhandle(h));
      irqs.push_back(kIrqMTimer);
    }
    fdt.PropU32Array("interrupts-extended", irqs);
    fdt.EndNode();
  }

  // External interrupt controller hierarchy:
  //   - `AiaMode::NONE`:        traditional SiFive PLIC (`#interrupt-cells = <1>`).
  //   - `AiaMode::APLIC`:       M-APLIC + S-APLIC in Direct Delivery mode (`#interrupt-cells =
  //   <2>`).
  //   - `AiaMode::APLIC_IMSIC`: M-IMSIC + S-IMSIC + M-APLIC + S-APLIC (MSI mode).
  const uint32_t ext_irq_parent = use_aia ? kSAplicPhandle : kPlicPhandle;
  auto emit_wired_irq = [&](uint32_t irq) {
    fdt.PropU32("interrupt-parent", ext_irq_parent);
    if (use_aia) {
      const std::array<uint32_t, 2> cells{irq, kIrqTypeLevelHigh};
      fdt.PropU32Array("interrupts", cells);
    } else {
      fdt.PropU32("interrupts", irq);
    }
  };

  if (!use_aia) {
    fdt.BeginNode(fmt::format("interrupt-controller@{:x}", virt_map::kPlicBase));
    fdt.PropU32("phandle", kPlicPhandle);
    fdt.PropU32("#address-cells", 0U);
    fdt.PropU32("#interrupt-cells", 1U);
    fdt.PropEmpty("interrupt-controller");
    const std::array<std::string_view, 2> compat{"sifive,plic-1.0.0", "riscv,plic0"};
    fdt.PropStringList("compatible", compat);
    fdt.PropU32("riscv,ndev", virt_map::kPlicNumSources);
    const std::array<uint64_t, 2> reg{virt_map::kPlicBase, virt_map::kPlicSize};
    fdt.PropU64Array("reg", reg);

    std::vector<uint32_t> irqs;
    irqs.reserve(static_cast<size_t>(cfg.num_harts) * 4U);
    for (uint32_t h = 0; h < cfg.num_harts; ++h) {
      irqs.push_back(IntcPhandle(h));
      irqs.push_back(kIrqMExt);
      irqs.push_back(IntcPhandle(h));
      irqs.push_back(kIrqSExt);
    }
    fdt.PropU32Array("interrupts-extended", irqs);
    fdt.EndNode();
  } else {
    auto build_mode_ext_irqs = [&](uint32_t irq_cause) {
      std::vector<uint32_t> irqs;
      irqs.reserve(static_cast<size_t>(cfg.num_harts) * 2U);
      for (uint32_t h = 0; h < cfg.num_harts; ++h) {
        irqs.push_back(IntcPhandle(h));
        irqs.push_back(irq_cause);
      }
      return irqs;
    };

    const uint64_t imsic_window_size =
        static_cast<uint64_t>(cfg.num_harts) * virt_map::kImsicHartStride;
    const std::array<std::string_view, 2> imsic_compat{"qemu,imsics", "riscv,imsics"};
    const std::array<std::string_view, 2> aplic_compat{"qemu,aplic", "riscv,aplic"};

    if (use_imsic) {
      fdt.BeginNode(fmt::format("interrupt-controller@{:x}", virt_map::kImsicMBase));
      fdt.PropU32("phandle", kMImsicPhandle);
      fdt.PropU32("#interrupt-cells", 0U);
      fdt.PropEmpty("interrupt-controller");
      fdt.PropEmpty("msi-controller");
      fdt.PropStringList("compatible", imsic_compat);
      const std::array<uint64_t, 2> m_imsic_reg{virt_map::kImsicMBase, imsic_window_size};
      fdt.PropU64Array("reg", m_imsic_reg);
      fdt.PropU32("riscv,num-ids", virt_map::kImsicNumIds);
      fdt.PropU32Array("interrupts-extended", build_mode_ext_irqs(kIrqMExt));
      fdt.EndNode();

      fdt.BeginNode(fmt::format("interrupt-controller@{:x}", virt_map::kImsicSBase));
      fdt.PropU32("phandle", kSImsicPhandle);
      fdt.PropU32("#interrupt-cells", 0U);
      fdt.PropEmpty("interrupt-controller");
      fdt.PropEmpty("msi-controller");
      fdt.PropStringList("compatible", imsic_compat);
      const std::array<uint64_t, 2> s_imsic_reg{virt_map::kImsicSBase, imsic_window_size};
      fdt.PropU64Array("reg", s_imsic_reg);
      fdt.PropU32("riscv,num-ids", virt_map::kImsicNumIds);
      fdt.PropU32Array("interrupts-extended", build_mode_ext_irqs(kIrqSExt));
      fdt.EndNode();
    }

    fdt.BeginNode(fmt::format("interrupt-controller@{:x}", virt_map::kAplicMBase));
    fdt.PropU32("phandle", kMAplicPhandle);
    fdt.PropU32("#address-cells", 0U);
    fdt.PropU32("#interrupt-cells", 2U);
    fdt.PropEmpty("interrupt-controller");
    fdt.PropStringList("compatible", aplic_compat);
    const std::array<uint64_t, 2> m_aplic_reg{virt_map::kAplicMBase, virt_map::kAplicSize};
    fdt.PropU64Array("reg", m_aplic_reg);
    fdt.PropU32("riscv,num-sources", virt_map::kAplicNumSources);
    fdt.PropU32("riscv,children", kSAplicPhandle);
    const std::array<uint32_t, 3> delegation{kSAplicPhandle, 1U, virt_map::kAplicNumSources};
    fdt.PropU32Array("riscv,delegation", delegation);
    if (use_imsic) {
      fdt.PropU32("msi-parent", kMImsicPhandle);
    } else {
      fdt.PropU32Array("interrupts-extended", build_mode_ext_irqs(kIrqMExt));
    }
    fdt.EndNode();

    fdt.BeginNode(fmt::format("interrupt-controller@{:x}", virt_map::kAplicSBase));
    fdt.PropU32("phandle", kSAplicPhandle);
    fdt.PropU32("#address-cells", 0U);
    fdt.PropU32("#interrupt-cells", 2U);
    fdt.PropEmpty("interrupt-controller");
    fdt.PropStringList("compatible", aplic_compat);
    const std::array<uint64_t, 2> s_aplic_reg{virt_map::kAplicSBase, virt_map::kAplicSize};
    fdt.PropU64Array("reg", s_aplic_reg);
    fdt.PropU32("riscv,num-sources", virt_map::kAplicNumSources);
    if (use_imsic) {
      fdt.PropU32("msi-parent", kSImsicPhandle);
    } else {
      fdt.PropU32Array("interrupts-extended", build_mode_ext_irqs(kIrqSExt));
    }
    fdt.EndNode();
  }

  // NS16550A UART0.
  {
    fdt.BeginNode(uart_node);
    fdt.PropString("compatible", "ns16550a");
    const std::array<uint64_t, 2> reg{virt_map::kUartBase, virt_map::kUartSize};
    fdt.PropU64Array("reg", reg);
    fdt.PropU32("clock-frequency", virt_map::kUartClockHz);
    emit_wired_irq(virt_map::kUartIrq);
    fdt.EndNode();
  }

  // SiFive Test Finisher / syscon for OpenSBI SRST & Linux poweroff.
  {
    fdt.BeginNode(fmt::format("test@{:x}", virt_map::kSifiveTestBase));
    fdt.PropU32("phandle", kTestPhandle);
    const std::array<std::string_view, 3> compat{"sifive,test1", "sifive,test0", "syscon"};
    fdt.PropStringList("compatible", compat);
    const std::array<uint64_t, 2> reg{virt_map::kSifiveTestBase, virt_map::kSifiveTestSize};
    fdt.PropU64Array("reg", reg);
    fdt.EndNode();
  }

  // Goldfish Real-Time Clock (`google,goldfish-rtc`, IRQ 11).
  {
    fdt.BeginNode(fmt::format("rtc@{:x}", virt_map::kGoldfishRtcBase));
    fdt.PropString("compatible", "google,goldfish-rtc");
    const std::array<uint64_t, 2> reg{virt_map::kGoldfishRtcBase, virt_map::kGoldfishRtcSize};
    fdt.PropU64Array("reg", reg);
    emit_wired_irq(virt_map::kGoldfishRtcIrq);
    fdt.EndNode();
  }

  // Active VirtIO-MMIO v2 device slots emitted from the board's single-source topology.
  for (const virt_map::VirtioMmioSlotDesc& slot : cfg.virtio_mmio_slots) {
    fdt.BeginNode(fmt::format("virtio_mmio@{:x}", slot.base));
    fdt.PropString("compatible", "virtio,mmio");
    const std::array<uint64_t, 2> reg{slot.base, slot.size};
    fdt.PropU64Array("reg", reg);
    emit_wired_irq(slot.irq);
    fdt.EndNode();
  }

  // QEMU `virt`-compatible PCIe ECAM Root Complex (`pci-host-ecam-generic`).
  if (cfg.pcie_host.has_value()) {
    const virt_map::PcieHostFdtDesc& pci = *cfg.pcie_host;
    auto hi32 = [](uint64_t v) noexcept { return static_cast<uint32_t>(v >> 32); };
    auto lo32 = [](uint64_t v) noexcept { return static_cast<uint32_t>(v & 0xFFFF'FFFFULL); };

    fdt.BeginNode(fmt::format("pci@{:x}", pci.ecam_base));
    fdt.PropU32("#address-cells", 3U);
    fdt.PropU32("#size-cells", 2U);
    fdt.PropU32("#interrupt-cells", 1U);
    fdt.PropString("compatible", "pci-host-ecam-generic");
    fdt.PropString("device_type", "pci");
    fdt.PropU32("linux,pci-domain", 0U);
    const std::array<uint32_t, 2> bus_range{0x00U, 0xFFU};
    fdt.PropU32Array("bus-range", bus_range);
    fdt.PropEmpty("dma-coherent");
    if (use_imsic) {
      fdt.PropU32("msi-parent", kSImsicPhandle);
    }

    const std::array<uint64_t, 2> ecam_reg{pci.ecam_base, pci.ecam_size};
    fdt.PropU64Array("reg", ecam_reg);

    const std::array<uint32_t, 14> ranges{
        0x0200'0000U,          hi32(pci.mmio32_base), lo32(pci.mmio32_base), hi32(pci.mmio32_base),
        lo32(pci.mmio32_base), hi32(pci.mmio32_size), lo32(pci.mmio32_size), 0x0300'0000U,
        hi32(pci.mmio64_base), lo32(pci.mmio64_base), hi32(pci.mmio64_base), lo32(pci.mmio64_base),
        hi32(pci.mmio64_size), lo32(pci.mmio64_size),
    };
    fdt.PropU32Array("ranges", ranges);

    const std::array<uint32_t, 4> irq_mask{0x1800U, 0U, 0U, 0x07U};
    fdt.PropU32Array("interrupt-map-mask", irq_mask);

    std::vector<uint32_t> irq_map;
    irq_map.reserve(16U * (use_aia ? 7U : 6U));
    for (uint32_t slot_mod = 0U; slot_mod < virt_map::kPcieIrqCount; ++slot_mod) {
      const uint32_t phys_hi = slot_mod << 11;
      for (uint32_t pin = 1U; pin <= virt_map::kPcieIrqCount; ++pin) {
        const uint32_t mapped_irq = pci.irq_base + ((slot_mod + (pin - 1U)) & 3U);
        irq_map.push_back(phys_hi);
        irq_map.push_back(0U);
        irq_map.push_back(0U);
        irq_map.push_back(pin);
        irq_map.push_back(ext_irq_parent);
        irq_map.push_back(mapped_irq);
        if (use_aia) {
          irq_map.push_back(kIrqTypeLevelHigh);
        }
      }
    }
    fdt.PropU32Array("interrupt-map", irq_map);

    fdt.EndNode();
  }

  fdt.EndNode();  // `/soc`
  fdt.EndNode();  // `/`
  return fdt.Finish();
}

}  // namespace prism
