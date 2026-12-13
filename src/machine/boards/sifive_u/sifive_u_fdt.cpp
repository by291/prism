// =============================================================================
// machine/boards/sifive_u/sifive_u_fdt.cpp — SiFive HiFive Unleashed (FU540) DTB Generator
// =============================================================================

#include "machine/boards/sifive_u/sifive_u_fdt.hpp"

#include <array>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

#include <fmt/format.h>

#include "core/host_entropy.hpp"
#include "machine/boards/sifive_u/sifive_u_map.hpp"
#include "machine/boot/fdt_builder.hpp"

namespace prism {
namespace {

// RISC-V local interrupt cause codes referenced by `interrupts-extended`.
constexpr uint32_t kIrqMSoft = 3U;
constexpr uint32_t kIrqMTimer = 7U;
constexpr uint32_t kIrqSExt = 9U;
constexpr uint32_t kIrqMExt = 11U;

// Standard Devicetree GPIO flag (`GPIO_ACTIVE_LOW = 1`).
constexpr uint32_t kGpioActiveLow = 1U;

// Deterministic phandle assignments across FU540 Devicetree nodes.
constexpr uint32_t CpuPhandle(uint32_t hart_id) noexcept {
  return 1U + (hart_id * 2U);
}
constexpr uint32_t IntcPhandle(uint32_t hart_id) noexcept {
  return 2U + (hart_id * 2U);
}
constexpr uint32_t kHfclkPhandle = 100U;
constexpr uint32_t kRtcclkPhandle = 101U;
constexpr uint32_t kPrciPhandle = 102U;
constexpr uint32_t kPlicPhandle = 103U;
constexpr uint32_t kGpioPhandle = 104U;
constexpr uint32_t kCCachePhandle = 105U;
constexpr uint32_t kEthPhyPhandle = 106U;

}  // namespace

Result<std::vector<uint8_t>> BuildSifiveUFdt(const SifiveUFdtConfig& cfg) {
  namespace sm = sifive_u_map;

  if (cfg.num_harts < sm::kMinHarts || cfg.num_harts > sm::kMaxHarts) {
    return Status::Errorf(ErrorCode::INVALID_ARGUMENT,
                          "BuildSifiveUFdt: num_harts must be in {}..{} (got {})", sm::kMinHarts,
                          sm::kMaxHarts, cfg.num_harts);
  }
  if (cfg.dram_size == 0ULL) {
    return Status::Error(ErrorCode::INVALID_ARGUMENT,
                         "BuildSifiveUFdt: dram_size must be non-zero");
  }
  if (cfg.initrd_range.has_value() && cfg.initrd_range->first > cfg.initrd_range->second) {
    return Status::Error(ErrorCode::INVALID_ARGUMENT,
                         "BuildSifiveUFdt: initrd_range start exceeds end");
  }

  std::string e51_isa_str;
  std::vector<std::string_view> e51_exts;
  cfg.e51_isa.FormatFdtIsa(e51_isa_str, e51_exts);

  std::string u54_isa_str;
  std::vector<std::string_view> u54_exts;
  cfg.u54_isa.FormatFdtIsa(u54_isa_str, u54_exts);

  const std::string uart0_node = fmt::format("serial@{:x}", sm::kUart0Base);
  const std::string uart1_node = fmt::format("serial@{:x}", sm::kUart1Base);
  const std::string gem_node = fmt::format("ethernet@{:x}", sm::kGemBase);
  const std::string uart0_path = fmt::format("/soc/{}", uart0_node);
  const std::string uart1_path = fmt::format("/soc/{}", uart1_node);
  const std::string gem_path = fmt::format("/soc/{}", gem_node);

  FdtBuilder fdt;
  fdt.BeginNode("");
  fdt.PropU32("#address-cells", 2U);
  fdt.PropU32("#size-cells", 2U);
  const std::array<std::string_view, 2> root_compat{"sifive,hifive-unleashed-a00",
                                                    "sifive,fu540-c000"};
  fdt.PropStringList("compatible", root_compat);
  fdt.PropString("model", "SiFive HiFive Unleashed A00");

  // `/chosen` & `/aliases`.
  fdt.BeginNode("chosen");
  fdt.PropString("stdout-path", uart0_path);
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

  fdt.BeginNode("aliases");
  fdt.PropString("serial0", uart0_path);
  fdt.PropString("serial1", uart1_path);
  fdt.PropString("ethernet0", gem_path);
  fdt.EndNode();

  // GPIO-driven warm reboot (pin 10 active-low, exact QEMU `sifive_u` wiring)
  // and clean shutdown (pin 11 active-low). `SifiveGpio`'s reset pull-up mask
  // keeps pins 10 and 11 physically HIGH until explicitly driven LOW, so both
  // OpenSBI `fdt_reset_gpio` (SBI SRST) and Linux `gpio-poweroff` probe cleanly
  // without spurious triggers.
  fdt.BeginNode("gpio-restart");
  fdt.PropString("compatible", "gpio-restart");
  const std::array<uint32_t, 3> restart_gpios{kGpioPhandle, sm::kGpioResetPin, kGpioActiveLow};
  fdt.PropU32Array("gpios", restart_gpios);
  fdt.EndNode();

  fdt.BeginNode("gpio-poweroff");
  fdt.PropString("compatible", "gpio-poweroff");
  const std::array<uint32_t, 3> poweroff_gpios{kGpioPhandle, sm::kGpioPoweroffPin, kGpioActiveLow};
  fdt.PropU32Array("gpios", poweroff_gpios);
  fdt.EndNode();

  // Fixed board crystal oscillators feeding PRCI (`hfclk` 33.333 MHz, `rtcclk` 1 MHz).
  fdt.BeginNode("hfclk");
  fdt.PropU32("phandle", kHfclkPhandle);
  fdt.PropU32("#clock-cells", 0U);
  fdt.PropString("compatible", "fixed-clock");
  fdt.PropU32("clock-frequency", sm::kHfclkHz);
  fdt.PropString("clock-output-names", "hfclk");
  fdt.EndNode();

  fdt.BeginNode("rtcclk");
  fdt.PropU32("phandle", kRtcclkPhandle);
  fdt.PropU32("#clock-cells", 0U);
  fdt.PropString("compatible", "fixed-clock");
  fdt.PropU32("clock-frequency", sm::kRtcclkHz);
  fdt.PropString("clock-output-names", "rtcclk");
  fdt.EndNode();

  // Main DRAM region (`/memory@80000000`).
  fdt.BeginNode(fmt::format("memory@{:x}", cfg.dram_base));
  fdt.PropString("device_type", "memory");
  const std::array<uint64_t, 2> mem_reg{cfg.dram_base, cfg.dram_size};
  fdt.PropU64Array("reg", mem_reg);
  fdt.EndNode();

  // Heterogeneous CPU topology: `cpu@0` = E51 monitor (no MMU), `cpu@1..N-1` = U54 Sv39.
  fdt.BeginNode("cpus");
  fdt.PropU32("#address-cells", 1U);
  fdt.PropU32("#size-cells", 0U);
  fdt.PropU32("timebase-frequency", sm::kTimebaseHz);

  for (uint32_t h = 0U; h < cfg.num_harts; ++h) {
    const bool is_e51 = (h == sm::kMonitorHartId);
    fdt.BeginNode(fmt::format("cpu@{}", h));
    fdt.PropU32("phandle", CpuPhandle(h));
    fdt.PropString("device_type", "cpu");
    fdt.PropU32("reg", h);
    fdt.PropString("status", "okay");
    fdt.PropString("compatible", "riscv");
    fdt.PropU32("next-level-cache", kCCachePhandle);
    fdt.PropString("riscv,isa-base", "rv64i");
    fdt.PropString("riscv,isa", is_e51 ? e51_isa_str : u54_isa_str);
    const auto& exts = is_e51 ? e51_exts : u54_exts;
    if (!exts.empty()) {
      fdt.PropStringList("riscv,isa-extensions", exts);
    }
    if (!is_e51) {
      fdt.PropString("mmu-type", "riscv,sv39");
      if (cfg.u54_isa.Has(IsaExt::ZICBOZ)) {
        fdt.PropU32("riscv,cboz-block-size", 64U);
      }
      if (cfg.u54_isa.Has(IsaExt::ZICBOM)) {
        fdt.PropU32("riscv,cbom-block-size", 64U);
      }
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
  for (uint32_t h = 0U; h < cfg.num_harts; ++h) {
    fdt.BeginNode(fmt::format("core{}", h));
    fdt.PropU32("cpu", CpuPhandle(h));
    fdt.EndNode();
  }
  fdt.EndNode();
  fdt.EndNode();

  fdt.EndNode();  // `/cpus`

  // `/soc` FU540 peripheral bus.
  fdt.BeginNode("soc");
  fdt.PropU32("#address-cells", 2U);
  fdt.PropU32("#size-cells", 2U);
  fdt.PropString("compatible", "simple-bus");
  fdt.PropEmpty("ranges");

  // CLINT (`0x0200_0000`, 1 MHz timebase).
  {
    fdt.BeginNode(fmt::format("clint@{:x}", sm::kClintBase));
    const std::array<std::string_view, 2> compat{"sifive,clint0", "riscv,clint0"};
    fdt.PropStringList("compatible", compat);
    const std::array<uint64_t, 2> reg{sm::kClintBase, sm::kClintSize};
    fdt.PropU64Array("reg", reg);

    std::vector<uint32_t> irqs;
    irqs.reserve(static_cast<size_t>(cfg.num_harts) * 4U);
    for (uint32_t h = 0U; h < cfg.num_harts; ++h) {
      irqs.push_back(IntcPhandle(h));
      irqs.push_back(kIrqMSoft);
      irqs.push_back(IntcPhandle(h));
      irqs.push_back(kIrqMTimer);
    }
    fdt.PropU32Array("interrupts-extended", irqs);
    fdt.EndNode();
  }

  // L2 Composable Cache controller (`0x0201_0000`, IRQs 1..3).
  {
    fdt.BeginNode(fmt::format("cache-controller@{:x}", sm::kCCacheBase));
    fdt.PropU32("phandle", kCCachePhandle);
    const std::array<std::string_view, 2> compat{"sifive,fu540-c000-ccache", "cache"};
    fdt.PropStringList("compatible", compat);
    fdt.PropU32("cache-block-size", 64U);
    fdt.PropU32("cache-level", 2U);
    fdt.PropU32("cache-sets", 1024U);
    fdt.PropU32("cache-size", 0x0020'0000U);
    fdt.PropEmpty("cache-unified");
    fdt.PropU32("interrupt-parent", kPlicPhandle);
    const std::array<uint32_t, 3> ccache_irqs{sm::kCCacheIrqDirError, sm::kCCacheIrqDataError,
                                              sm::kCCacheIrqDataFail};
    fdt.PropU32Array("interrupts", ccache_irqs);
    const std::array<uint64_t, 2> reg{sm::kCCacheBase, sm::kCCacheSize};
    fdt.PropU64Array("reg", reg);
    fdt.EndNode();
  }

  // SiFive FU540 Platform DMA engine (`0x0300_0000`, 1 MiB, IRQs 23..30).
  {
    fdt.BeginNode(fmt::format("dma@{:x}", sm::kPdmaBase));
    fdt.PropString("compatible", "sifive,fu540-c000-pdma");
    const std::array<uint64_t, 2> reg{sm::kPdmaBase, sm::kPdmaSize};
    fdt.PropU64Array("reg", reg);
    fdt.PropU32("interrupt-parent", kPlicPhandle);
    std::array<uint32_t, sm::kPdmaNumChannels * 2U> pdma_irqs{};
    for (uint32_t i = 0U; i < pdma_irqs.size(); ++i) {
      pdma_irqs[i] = sm::kPdmaIrqBase + i;
    }
    fdt.PropU32Array("interrupts", pdma_irqs);
    fdt.PropU32("#dma-cells", 1U);
    fdt.EndNode();
  }

  // Asymmetric 53-source PLIC (`0x0C00_0000`, 64 MiB):
  // Context 0 = Hart 0 (E51) M-mode only; Contexts `2*h-1` & `2*h` = Hart `h` (U54) M & S.
  {
    fdt.BeginNode(fmt::format("interrupt-controller@{:x}", sm::kPlicBase));
    fdt.PropU32("phandle", kPlicPhandle);
    fdt.PropU32("#address-cells", 0U);
    fdt.PropU32("#interrupt-cells", 1U);
    fdt.PropEmpty("interrupt-controller");
    const std::array<std::string_view, 2> compat{"sifive,plic-1.0.0", "riscv,plic0"};
    fdt.PropStringList("compatible", compat);
    fdt.PropU32("riscv,ndev", sm::kPlicNumSources);
    const std::array<uint64_t, 2> reg{sm::kPlicBase, sm::kPlicSize};
    fdt.PropU64Array("reg", reg);

    std::vector<uint32_t> irqs;
    irqs.reserve(static_cast<size_t>(cfg.num_harts) * 4U);
    // Hart 0 (E51): M-mode external interrupt only (context 0).
    irqs.push_back(IntcPhandle(0U));
    irqs.push_back(kIrqMExt);
    // Harts 1..N-1 (U54): M-mode and S-mode external interrupts.
    for (uint32_t h = 1U; h < cfg.num_harts; ++h) {
      irqs.push_back(IntcPhandle(h));
      irqs.push_back(kIrqMExt);
      irqs.push_back(IntcPhandle(h));
      irqs.push_back(kIrqSExt);
    }
    fdt.PropU32Array("interrupts-extended", irqs);
    fdt.EndNode();
  }

  // PRCI clock controller (`0x1000_0000`).
  {
    fdt.BeginNode(fmt::format("clock-controller@{:x}", sm::kPrciBase));
    fdt.PropU32("phandle", kPrciPhandle);
    fdt.PropString("compatible", "sifive,fu540-c000-prci");
    const std::array<uint64_t, 2> reg{sm::kPrciBase, sm::kPrciSize};
    fdt.PropU64Array("reg", reg);
    const std::array<uint32_t, 2> prci_clks{kHfclkPhandle, kRtcclkPhandle};
    fdt.PropU32Array("clocks", prci_clks);
    fdt.PropU32("#clock-cells", 1U);
    fdt.EndNode();
  }

  // SiFive UART0 (`0x1001_0000`, IRQ 4) and UART1 (`0x1001_1000`, IRQ 5).
  const std::array<uint32_t, 2> tlclk_spec{kPrciPhandle, sm::kPrciClkTlclk};
  const std::array<std::string_view, 2> uart_compat{"sifive,fu540-c000-uart", "sifive,uart0"};
  {
    fdt.BeginNode(uart0_node);
    fdt.PropStringList("compatible", uart_compat);
    const std::array<uint64_t, 2> reg{sm::kUart0Base, sm::kUart0Size};
    fdt.PropU64Array("reg", reg);
    fdt.PropU32Array("clocks", tlclk_spec);
    fdt.PropU32("interrupt-parent", kPlicPhandle);
    fdt.PropU32("interrupts", sm::kUart0Irq);
    fdt.EndNode();
  }
  {
    fdt.BeginNode(uart1_node);
    fdt.PropStringList("compatible", uart_compat);
    const std::array<uint64_t, 2> reg{sm::kUart1Base, sm::kUart1Size};
    fdt.PropU64Array("reg", reg);
    fdt.PropU32Array("clocks", tlclk_spec);
    fdt.PropU32("interrupt-parent", kPlicPhandle);
    fdt.PropU32("interrupts", sm::kUart1Irq);
    fdt.EndNode();
  }

  // SiFive PWM0 (`0x1002_0000`, IRQs 42..45) and PWM1 (`0x1002_1000`, IRQs 46..49).
  auto emit_pwm = [&](uint64_t base, uint64_t size, uint32_t irq_base) {
    fdt.BeginNode(fmt::format("pwm@{:x}", base));
    fdt.PropString("compatible", "sifive,pwm0");
    const std::array<uint64_t, 2> reg{base, size};
    fdt.PropU64Array("reg", reg);
    fdt.PropU32("interrupt-parent", kPlicPhandle);
    const std::array<uint32_t, 4> irqs{irq_base, irq_base + 1U, irq_base + 2U, irq_base + 3U};
    fdt.PropU32Array("interrupts", irqs);
    fdt.PropU32Array("clocks", tlclk_spec);
    fdt.PropU32("#pwm-cells", 3U);
    fdt.EndNode();
  };
  emit_pwm(sm::kPwm0Base, sm::kPwm0Size, sm::kPwm0IrqBase);
  emit_pwm(sm::kPwm1Base, sm::kPwm1Size, sm::kPwm1IrqBase);

  // SiFive QSPI0 (`0x1004_0000`, IRQ 51) + 32 MiB IS25WP256 JEDEC SPI NOR Flash.
  {
    fdt.BeginNode(fmt::format("spi@{:x}", sm::kQspi0Base));
    fdt.PropString("compatible", "sifive,spi0");
    const std::array<uint64_t, 2> reg{sm::kQspi0Base, sm::kQspi0Size};
    fdt.PropU64Array("reg", reg);
    fdt.PropU32("interrupt-parent", kPlicPhandle);
    fdt.PropU32("interrupts", sm::kQspi0Irq);
    fdt.PropU32Array("clocks", tlclk_spec);
    fdt.PropU32("#address-cells", 1U);
    fdt.PropU32("#size-cells", 0U);

    fdt.BeginNode("flash@0");
    fdt.PropString("compatible", "jedec,spi-nor");
    fdt.PropU32("reg", 0U);
    fdt.PropU32("spi-max-frequency", 50'000'000U);
    fdt.PropEmpty("m25p,fast-read");
    fdt.EndNode();

    fdt.EndNode();
  }

  // SiFive QSPI2 (`0x1005_0000`, IRQ 6) + SPI SD card slot (`mmc-spi-slot`).
  {
    fdt.BeginNode(fmt::format("spi@{:x}", sm::kQspi2Base));
    fdt.PropString("compatible", "sifive,spi0");
    const std::array<uint64_t, 2> reg{sm::kQspi2Base, sm::kQspi2Size};
    fdt.PropU64Array("reg", reg);
    fdt.PropU32("interrupt-parent", kPlicPhandle);
    fdt.PropU32("interrupts", sm::kQspi2Irq);
    fdt.PropU32Array("clocks", tlclk_spec);
    fdt.PropU32("#address-cells", 1U);
    fdt.PropU32("#size-cells", 0U);

    fdt.BeginNode("mmc@0");
    fdt.PropString("compatible", "mmc-spi-slot");
    fdt.PropU32("reg", 0U);
    fdt.PropU32("spi-max-frequency", 20'000'000U);
    const std::array<uint32_t, 2> voltages{3300U, 3300U};
    fdt.PropU32Array("voltage-ranges", voltages);
    fdt.PropEmpty("disable-wp");
    fdt.EndNode();

    fdt.EndNode();
  }

  // SiFive 16-pin GPIO (`0x1006_0000`, IRQs 7..22).
  {
    fdt.BeginNode(fmt::format("gpio@{:x}", sm::kGpioBase));
    fdt.PropU32("phandle", kGpioPhandle);
    const std::array<std::string_view, 2> gpio_compat{"sifive,fu540-c000-gpio", "sifive,gpio0"};
    fdt.PropStringList("compatible", gpio_compat);
    const std::array<uint64_t, 2> reg{sm::kGpioBase, sm::kGpioSize};
    fdt.PropU64Array("reg", reg);
    fdt.PropEmpty("gpio-controller");
    fdt.PropU32("#gpio-cells", 2U);
    fdt.PropU32("ngpios", sm::kGpioNumPins);
    fdt.PropEmpty("interrupt-controller");
    fdt.PropU32("#interrupt-cells", 2U);
    fdt.PropU32("interrupt-parent", kPlicPhandle);
    std::array<uint32_t, sm::kGpioNumPins> gpio_irqs{};
    for (uint32_t i = 0U; i < sm::kGpioNumPins; ++i) {
      gpio_irqs[i] = sm::kGpioIrqBase + i;
    }
    fdt.PropU32Array("interrupts", gpio_irqs);
    fdt.PropU32Array("clocks", tlclk_spec);
    fdt.EndNode();
  }

  // SiFive OTP (`0x1007_0000`, 4 KiB).
  {
    fdt.BeginNode(fmt::format("otp@{:x}", sm::kOtpBase));
    fdt.PropString("compatible", "sifive,fu540-c000-otp");
    const std::array<uint64_t, 2> reg{sm::kOtpBase, sm::kOtpSize};
    fdt.PropU64Array("reg", reg);
    fdt.PropU32("fuse-count", sm::kOtpNumFuses * 4U);
    fdt.EndNode();
  }

  // Cadence GEM Gigabit Ethernet (`0x1009_0000` + GEMGXL `0x100A_0000`, IRQ 53).
  {
    fdt.BeginNode(gem_node);
    fdt.PropString("compatible", "sifive,fu540-c000-gem");
    const std::array<uint64_t, 4> gem_reg{sm::kGemBase, sm::kGemSize, sm::kGemGxlBase,
                                          sm::kGemGxlSize};
    fdt.PropU64Array("reg", gem_reg);
    fdt.PropString("reg-names", "control");
    fdt.PropString("phy-mode", "gmii");
    fdt.PropU32("phy-handle", kEthPhyPhandle);
    fdt.PropU32("interrupt-parent", kPlicPhandle);
    fdt.PropU32("interrupts", sm::kGemIrq);
    const std::array<uint32_t, 4> gem_clks{kPrciPhandle, sm::kPrciClkGemgxlPll, kPrciPhandle,
                                           sm::kPrciClkGemgxlPll};
    fdt.PropU32Array("clocks", gem_clks);
    const std::array<std::string_view, 2> clk_names{"pclk", "hclk"};
    fdt.PropStringList("clock-names", clk_names);
    fdt.PropBytes("local-mac-address", cfg.eth_mac);
    fdt.PropU32("#address-cells", 1U);
    fdt.PropU32("#size-cells", 0U);

    fdt.BeginNode("ethernet-phy@0");
    fdt.PropU32("reg", 0U);
    fdt.PropU32("phandle", kEthPhyPhandle);
    fdt.EndNode();

    fdt.EndNode();
  }

  fdt.EndNode();  // `/soc`
  fdt.EndNode();  // `/`
  return fdt.Finish();
}

}  // namespace prism
