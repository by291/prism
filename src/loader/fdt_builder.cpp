// =============================================================================
// loader/fdt_builder.cpp — `libfdt`-Backed Flattened Device Tree (DTB v17)
// =============================================================================

#include "loader/fdt_builder.hpp"

#include <libfdt.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <string_view>
#include <vector>

#include <fmt/format.h>

#include "core/host_entropy.hpp"
#include "core/virt_map.hpp"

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

// Doubles a sequential-write `libfdt` buffer via `fdt_resize` up to `max_bytes`.
// `libfdt`'s sequential-write format packs structure tokens from the front and
// strings backwards from the tail, so `fdt_resize` must relocate the strings
// block into the new larger allocation before swapping buffers.
bool ResizeFdtBuffer(std::vector<uint8_t>& buf, size_t max_bytes) {
  if (buf.empty() || buf.size() >= max_bytes) {
    return false;
  }

  const size_t next_size = (buf.size() > (max_bytes / 2U)) ? max_bytes : (buf.size() * 2U);
  if (next_size > static_cast<size_t>(std::numeric_limits<int>::max())) {
    return false;
  }

  std::vector<uint8_t> resized(next_size, 0U);
  const int rc = fdt_resize(buf.data(), resized.data(), static_cast<int>(resized.size()));
  if (rc != 0) {
    return false;
  }

  buf.swap(resized);
  return true;
}

// Executes a `libfdt` sequential-write operation (`fn()`), growing `buf`
// exponentially on `-FDT_ERR_NOSPACE` until it succeeds or hits `max_bytes`.
// `fn` must dereference `buf.data()` freshly on each invocation because
// `ResizeFdtBuffer` replaces the underlying allocation.
template <typename Fn>
bool WithGrowth(std::vector<uint8_t>& buf, size_t max_bytes, Fn&& fn) {
  while (true) {
    const int rc = fn();
    if (rc == 0) {
      return true;
    }

    if (rc != -FDT_ERR_NOSPACE || !ResizeFdtBuffer(buf, max_bytes)) {
      return false;
    }
  }
}

}  // namespace

FdtBuilder::FdtBuilder() : buf_(kInitialBufferBytes, 0U) {
  // Initialize the sequential-write blob header and immediately finalize an
  // empty memory reservation map so callers start directly at `BeginNode("")`.
  const int create_rc = fdt_create(buf_.data(), static_cast<int>(buf_.size()));
  if (create_rc != 0) {
    invalid_ = true;
    return;
  }

  const int rsv_rc = fdt_finish_reservemap(buf_.data());
  if (rsv_rc != 0) {
    invalid_ = true;
  }
}

void FdtBuilder::AppendProperty(std::string_view name, const void* data, size_t len) {
  if (invalid_ || depth_ <= 0) {
    invalid_ = true;
    return;
  }

  if (name.empty() || name.find('\0') != std::string_view::npos ||
      len > static_cast<size_t>(std::numeric_limits<int>::max())) {
    invalid_ = true;
    return;
  }

  // Never pass `nullptr` as `val` to `fdt_property(..., 0)` because `libfdt`
  // forwards `val` directly to `memcpy(dst, val, 0)`, which triggers UBSan's
  // nonnull-attribute diagnostic even for zero-length copies.
  static constexpr uint8_t kEmptyPropSentinel = 0U;
  const void* safe_data = (len == 0U) ? static_cast<const void*>(&kEmptyPropSentinel) : data;
  if (safe_data == nullptr) {
    invalid_ = true;
    return;
  }

  const std::string name_z(name);
  const int int_len = static_cast<int>(len);
  if (!WithGrowth(buf_, kMaxBufferBytes, [&]() {
        return fdt_property(buf_.data(), name_z.c_str(), safe_data, int_len);
      })) {
    invalid_ = true;
  }
}

void FdtBuilder::BeginNode(std::string_view name) {
  if (invalid_) {
    return;
  }

  // Reject embedded NUL bytes before converting to a C string for `libfdt`.
  if (name.find('\0') != std::string_view::npos) {
    invalid_ = true;
    return;
  }

  // `libfdt`'s sequential-write API does not track nesting depth or reject a
  // second top-level node, so enforce single empty-named root invariants here.
  if (depth_ == 0) {
    if (saw_root_ || !name.empty()) {
      invalid_ = true;
      return;
    }
    saw_root_ = true;
  }

  const std::string name_z(name);
  if (!WithGrowth(buf_, kMaxBufferBytes,
                  [&]() { return fdt_begin_node(buf_.data(), name_z.c_str()); })) {
    invalid_ = true;
    return;
  }

  ++depth_;
}

void FdtBuilder::EndNode() {
  if (invalid_ || depth_ <= 0) {
    invalid_ = true;
    return;
  }

  if (!WithGrowth(buf_, kMaxBufferBytes, [&]() { return fdt_end_node(buf_.data()); })) {
    invalid_ = true;
    return;
  }

  --depth_;
}

void FdtBuilder::PropEmpty(std::string_view name) {
  AppendProperty(name, nullptr, 0U);
}

void FdtBuilder::PropU32(std::string_view name, uint32_t value) {
  const fdt32_t be = cpu_to_fdt32(value);
  AppendProperty(name, &be, sizeof(be));
}

void FdtBuilder::PropU64(std::string_view name, uint64_t value) {
  const fdt64_t be = cpu_to_fdt64(value);
  AppendProperty(name, &be, sizeof(be));
}

void FdtBuilder::PropU32Array(std::string_view name, std::span<const uint32_t> values) {
  std::vector<fdt32_t> cells;
  cells.reserve(values.size());
  for (uint32_t value : values) {
    cells.push_back(cpu_to_fdt32(value));
  }

  AppendProperty(name, cells.data(), cells.size() * sizeof(fdt32_t));
}

void FdtBuilder::PropU64Array(std::string_view name, std::span<const uint64_t> values) {
  std::vector<fdt64_t> cells;
  cells.reserve(values.size());
  for (uint64_t value : values) {
    cells.push_back(cpu_to_fdt64(value));
  }

  AppendProperty(name, cells.data(), cells.size() * sizeof(fdt64_t));
}

void FdtBuilder::PropString(std::string_view name, std::string_view value) {
  // Avoid `fdt_property_string` because `std::string_view` is not guaranteed
  // NUL-terminated and the macro passes `strlen(str) + 1` as `size_t` -> `int`.
  std::string encoded;
  encoded.reserve(value.size() + 1U);
  encoded.append(value.data(), value.size());
  encoded.push_back('\0');

  AppendProperty(name, encoded.data(), encoded.size());
}

void FdtBuilder::PropStringList(std::string_view name, std::span<const std::string_view> values) {
  size_t total_len = 0U;
  for (std::string_view item : values) {
    total_len += item.size() + 1U;
  }

  std::vector<char> encoded;
  encoded.reserve(total_len);
  for (std::string_view item : values) {
    encoded.insert(encoded.end(), item.begin(), item.end());
    encoded.push_back('\0');
  }

  AppendProperty(name, encoded.data(), encoded.size());
}

void FdtBuilder::PropBytes(std::string_view name, std::span<const uint8_t> bytes) {
  AppendProperty(name, bytes.data(), bytes.size());
}

Result<std::vector<uint8_t>> FdtBuilder::Finish() const {
  if (invalid_ || !saw_root_ || depth_ != 0) {
    return Status::Error(ErrorCode::INVALID_ARGUMENT,
                         "FdtBuilder: unbalanced or empty Devicetree structure");
  }

  // Finalize on a copy of the sequential-write staging buffer so `Finish() const`
  // remains strictly non-mutating and idempotent across repeated invocations.
  std::vector<uint8_t> out = buf_;

  if (!WithGrowth(out, kMaxBufferBytes, [&]() { return fdt_finish(out.data()); })) {
    return Status::Error(ErrorCode::INTERNAL_ERROR,
                         "FdtBuilder: libfdt failed to finalize Devicetree blob");
  }

  const size_t total_size = static_cast<size_t>(fdt_totalsize(out.data()));
  if (total_size > out.size()) {
    return Status::Error(ErrorCode::INTERNAL_ERROR,
                         "FdtBuilder: finalized DTB totalsize exceeds staging buffer");
  }
  out.resize(total_size);

  // Run full structural and bounds validation on the finalized DTB before
  // handing it off to firmware/kernel loaders.
  const int check_rc = fdt_check_full(out.data(), out.size());
  if (check_rc != 0) {
    return Status::Errorf(ErrorCode::INTERNAL_ERROR,
                          "FdtBuilder: libfdt validation failed (error {})", check_rc);
  }

  return out;
}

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

  const bool use_aia = (cfg.aia_mode != virt_map::AiaMode::NONE);
  const bool use_imsic = (cfg.aia_mode == virt_map::AiaMode::APLIC_IMSIC);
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

  // `/soc` MMIO bus housing CLINT, PLIC, NS16550A UART, SiFive Test, and VirtIO-blk.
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
    // PLIC: M-mode (11) and S-mode (9) external interrupts per hart.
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
      // M-mode IMSIC (`0x2400_0000`, one 4 KiB interrupt file per hart).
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

      // S-mode IMSIC (`0x2800_0000`, one 4 KiB interrupt file per hart).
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

    // M-mode root APLIC (`0x0C00_0000`) delegating sources `1..96` to S-APLIC.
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

    // S-mode child APLIC (`0x0D00_0000`) servicing all platform wired IRQs.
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
      // Enable Linux PCIe MSI-X directly against S-mode IMSIC interrupt files.
      fdt.PropU32("msi-parent", kSImsicPhandle);
    }

    const std::array<uint64_t, 2> ecam_reg{pci.ecam_base, pci.ecam_size};
    fdt.PropU64Array("reg", ecam_reg);

    // PCI `ranges` (each entry = 3-cell PCI addr + 2-cell CPU addr + 2-cell size):
    //   - `0x02000000`: 32-bit non-prefetchable MMIO (`mmio32_base`, 1:1 mapped)
    //   - `0x03000000`: 64-bit non-prefetchable MMIO (`mmio64_base`, 1:1 mapped)
    const std::array<uint32_t, 14> ranges{
        0x0200'0000U,          hi32(pci.mmio32_base), lo32(pci.mmio32_base), hi32(pci.mmio32_base),
        lo32(pci.mmio32_base), hi32(pci.mmio32_size), lo32(pci.mmio32_size), 0x0300'0000U,
        hi32(pci.mmio64_base), lo32(pci.mmio64_base), hi32(pci.mmio64_base), lo32(pci.mmio64_base),
        hi32(pci.mmio64_size), lo32(pci.mmio64_size),
    };
    fdt.PropU32Array("ranges", ranges);

    // Standard QEMU `virt` 4-slot x 4-pin INTx swizzle onto IRQs `irq_base..+3`.
    // Mask `0x1800` selects device bits `[12:11]` (`slot & 3`), and `0x07` selects `pin`.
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
