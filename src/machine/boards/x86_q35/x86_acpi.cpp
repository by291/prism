// =============================================================================
// machine/boards/x86_q35/x86_acpi.cpp — Q35 Static ACPI v2/v6 Table Generator
// =============================================================================

#include "machine/boards/x86_q35/x86_acpi.hpp"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <span>
#include <string_view>
#include <vector>

#include "machine/boot/acpi_builder.hpp"

namespace prism {
namespace {

constexpr std::string_view kOemId = "PRISM";
constexpr std::string_view kOemTableId = "Q35";

constexpr size_t kAcpiTableAlign = 16U;
constexpr size_t kFadtV6Size = 276U;
constexpr uint8_t kFadtRevision = 6U;
constexpr uint8_t kFadtMinorVersion = 4U;  // ACPI 6.4

// FADT Fixed Feature Flags (ACPI 6.4 Table 5.10):
// WBINVD (0) | PROC_C1 (2) | SLP_BUTTON (5) | TMR_VAL_EXT (8) | RESET_REG_SUP (10).
constexpr uint32_t kFadtFlags = 0x0000'0525U;
constexpr uint8_t kFadtResetValue = 0x06U;  // ICH9 `SYS_RST | RST_CPU` on port `0x0CF9`
constexpr uint8_t kCmosCenturyReg = 0x32U;

constexpr uint8_t kMadtRevision = 4U;
// MADT Interrupt Source Override flags for SCI (ACPI 6.4 Table 5.25):
// active-high (`01`) | level-triggered (`11 << 2`), matching QEMU `q35`.
constexpr uint16_t kMadtSciIsoFlags = 0x000DU;

constexpr uint8_t kMcfgRevision = 1U;
constexpr uint8_t kDsdtRevision = 2U;

void AppendVec(std::vector<uint8_t>& dst, const std::vector<uint8_t>& src) {
  dst.insert(dst.end(), src.begin(), src.end());
}

uint64_t AlignUp16(uint64_t value) noexcept {
  constexpr uint64_t kMask = kAcpiTableAlign - 1U;
  return (value + kMask) & ~kMask;
}

// Writes `data` at 16-byte-aligned `cursor` inside `[kAcpiBaseAddr, kAcpiBaseAddr + kAcpiSize)`.
Status PlaceTable(AddressSpace& bus, uint64_t& cursor, std::span<const uint8_t> data,
                  Addr& out_addr) {
  const uint64_t base = x86_q35_map::kAcpiBaseAddr;
  const uint64_t limit = base + x86_q35_map::kAcpiSize;
  const uint64_t aligned = AlignUp16(cursor);

  if (aligned < base || aligned >= limit || data.size() > static_cast<size_t>(limit - aligned)) {
    return Status::Error(ErrorCode::OUT_OF_RANGE,
                         "BuildX86Q35AcpiTables: ACPI tables exceed reserved 128 KiB window");
  }

  uint8_t* dst = bus.DramHostPtr(aligned, data.size());
  if (dst == nullptr) {
    return Status::Errorf(ErrorCode::INVALID_ARGUMENT,
                          "BuildX86Q35AcpiTables: ACPI address 0x{:x} ({} bytes) is not backed by "
                          "DRAM",
                          aligned, data.size());
  }

  std::memcpy(dst, data.data(), data.size());
  out_addr = aligned;
  cursor = aligned + data.size();
  return Status::Ok();
}

std::vector<uint8_t> BuildPci0Prt() {
  std::vector<std::vector<uint8_t>> entries;
  entries.reserve(32U * x86_q35_map::kPcieIrqCount);

  // Match `PciHostBridge::UpdateSlotIntx` Bus 0 swizzle:
  // `line = (slot + (1-based pin - 1)) & 3`, which in ACPI 0-based pin
  // numbering (`0..3` for `INTA..INTD`) is `kGsiPcieBase + ((slot + pin) & 3)`.
  for (uint32_t slot = 0U; slot < 32U; ++slot) {
    for (uint32_t pin = 0U; pin < x86_q35_map::kPcieIrqCount; ++pin) {
      const uint64_t addr = (static_cast<uint64_t>(slot) << 16U) | 0xFFFFULL;
      const uint32_t gsi = x86_q35_map::kGsiPcieBase + ((slot + pin) & 3U);
      const std::vector<uint8_t> pkg_elems[4] = {
          AmlBuilder::EncodeInteger(addr),
          AmlBuilder::EncodeInteger(pin),
          AmlBuilder::EncodeInteger(0ULL),  // Direct GSI routing (no LNKA..LNKD link device)
          AmlBuilder::EncodeInteger(gsi),
      };
      entries.push_back(AmlBuilder::EncodePackage(pkg_elems));
    }
  }

  return AmlBuilder::EncodeName("_PRT", AmlBuilder::EncodePackage(entries));
}

std::vector<uint8_t> BuildDsdt(const X86Q35AcpiConfig& cfg) {
  std::vector<uint8_t> dsdt;
  InitAcpiSdtHeader(dsdt, "DSDT", kDsdtRevision, kOemId, kOemTableId);

  // Root `\_S5` sleep state package `{5, 5, 0, 0}` enabling ACPI S5 poweroff.
  const std::vector<uint8_t> s5_elems[4] = {
      AmlBuilder::EncodeInteger(5ULL),
      AmlBuilder::EncodeInteger(5ULL),
      AmlBuilder::EncodeInteger(0ULL),
      AmlBuilder::EncodeInteger(0ULL),
  };
  AppendVec(dsdt, AmlBuilder::EncodeName("\\_S5", AmlBuilder::EncodePackage(s5_elems)));

  // Build `\_SB.PCI0` (`PNP0A08` PCIe root bridge with `PNP0A03` fallback ID).
  std::vector<uint8_t> pci0;
  AppendVec(pci0, AmlBuilder::EncodeName("_HID", AmlBuilder::EncodeEisaId("PNP0A08")));
  AppendVec(pci0, AmlBuilder::EncodeName("_CID", AmlBuilder::EncodeEisaId("PNP0A03")));
  AppendVec(pci0, AmlBuilder::EncodeName("_ADR", AmlBuilder::EncodeInteger(0ULL)));
  AppendVec(pci0, AmlBuilder::EncodeName("_UID", AmlBuilder::EncodeInteger(0ULL)));
  AppendVec(pci0, AmlBuilder::EncodeName("_BBN", AmlBuilder::EncodeInteger(0ULL)));
  AppendVec(pci0, AmlBuilder::EncodeName("_SEG", AmlBuilder::EncodeInteger(0ULL)));

  AmlResourceBuilder pci_crs;
  pci_crs.AddWordBusNumber(0U, 255U);
  // Split I/O window around PCI Type 1 config ports `0x0CF8..0x0CFF`.
  pci_crs.AddDWordIo(0x0000U, 0x0CF7U);
  pci_crs.AddDWordIo(0x0D00U, 0xFFFFU);
  pci_crs.AddDWordMemory(static_cast<uint32_t>(cfg.pcie_mmio32_base),
                         static_cast<uint32_t>(cfg.pcie_mmio32_base + cfg.pcie_mmio32_size - 1ULL),
                         /*cacheable=*/false, /*rw=*/true);
  pci_crs.AddQWordMemory(cfg.pcie_mmio64_base, cfg.pcie_mmio64_base + cfg.pcie_mmio64_size - 1ULL,
                         /*cacheable=*/false, /*rw=*/true);
  AppendVec(pci0, AmlBuilder::EncodeName("_CRS", pci_crs.Finish()));
  AppendVec(pci0, BuildPci0Prt());
  AppendVec(pci0, AmlBuilder::EncodePciOscMethod());

  // Build `\_SB.COM1` (`PNP0501` 16550A UART at `0x3F8`, IRQ 4).
  std::vector<uint8_t> com1;
  AppendVec(com1, AmlBuilder::EncodeName("_HID", AmlBuilder::EncodeEisaId("PNP0501")));
  AppendVec(com1, AmlBuilder::EncodeName("_UID", AmlBuilder::EncodeInteger(1ULL)));
  AppendVec(com1, AmlBuilder::EncodeName("_STA", AmlBuilder::EncodeInteger(0x0FULL)));
  AmlResourceBuilder com1_crs;
  com1_crs.AddIoPort(x86_q35_map::kCom1Base, x86_q35_map::kCom1Base, 1U, 8U);
  com1_crs.AddIrqNoFlags(static_cast<uint8_t>(x86_q35_map::kGsiCom1));
  AppendVec(com1, AmlBuilder::EncodeName("_CRS", com1_crs.Finish()));

  // Build `\_SB.RTC0` (`PNP0B00` MC146818 CMOS/RTC at `0x70`, IRQ 8).
  std::vector<uint8_t> rtc0;
  AppendVec(rtc0, AmlBuilder::EncodeName("_HID", AmlBuilder::EncodeEisaId("PNP0B00")));
  AppendVec(rtc0, AmlBuilder::EncodeName("_STA", AmlBuilder::EncodeInteger(0x0FULL)));
  AmlResourceBuilder rtc0_crs;
  rtc0_crs.AddIoPort(x86_q35_map::kCmosBase, x86_q35_map::kCmosBase, 1U, 2U);
  rtc0_crs.AddIrqNoFlags(static_cast<uint8_t>(x86_q35_map::kGsiRtc));
  AppendVec(rtc0, AmlBuilder::EncodeName("_CRS", rtc0_crs.Finish()));

  // Build `\_SB.MBRD` (`PNP0C02` Motherboard Resources) reserving the PCIe ECAM
  // aperture so Linux `pci_mmcfg_check_reserved()` enables MMCONFIG / 4 KiB
  // extended PCIe configuration space cleanly without firmware warnings.
  std::vector<uint8_t> mbrd;
  AppendVec(mbrd, AmlBuilder::EncodeName("_HID", AmlBuilder::EncodeEisaId("PNP0C02")));
  AppendVec(mbrd, AmlBuilder::EncodeName("_UID", AmlBuilder::EncodeInteger(0ULL)));
  AmlResourceBuilder mbrd_crs;
  const uint64_t ecam_end = cfg.pcie_ecam_base + x86_q35_map::kPcieEcamSize - 1ULL;
  if (ecam_end <= std::numeric_limits<uint32_t>::max()) {
    mbrd_crs.AddMemory32Fixed(static_cast<uint32_t>(cfg.pcie_ecam_base),
                              static_cast<uint32_t>(x86_q35_map::kPcieEcamSize), /*rw=*/true);
  } else {
    mbrd_crs.AddQWordMemory(cfg.pcie_ecam_base, ecam_end, /*cacheable=*/false, /*rw=*/true);
  }
  AppendVec(mbrd, AmlBuilder::EncodeName("_CRS", mbrd_crs.Finish()));

  // Wrap all platform devices inside `Scope(\_SB)`.
  std::vector<uint8_t> sb_body;
  AppendVec(sb_body, AmlBuilder::EncodeDevice("PCI0", pci0));
  AppendVec(sb_body, AmlBuilder::EncodeDevice("COM1", com1));
  AppendVec(sb_body, AmlBuilder::EncodeDevice("RTC0", rtc0));
  AppendVec(sb_body, AmlBuilder::EncodeDevice("MBRD", mbrd));
  AppendVec(dsdt, AmlBuilder::EncodeScope("\\_SB", sb_body));

  FinalizeAcpiSdt(dsdt);
  return dsdt;
}

std::vector<uint8_t> BuildFadt(Addr dsdt_addr) {
  std::vector<uint8_t> fadt;
  fadt.reserve(kFadtV6Size);
  InitAcpiSdtHeader(fadt, "FACP", kFadtRevision, kOemId, kOemTableId);

  AppendLe32(fadt, 0U);                                           // [36..39]  FIRMWARE_CTRL
  AppendLe32(fadt, static_cast<uint32_t>(dsdt_addr));             // [40..43]  DSDT
  fadt.push_back(0U);                                             // [44]      Reserved
  fadt.push_back(0U);                                             // [45]      Preferred_PM_Profile
  AppendLe16(fadt, static_cast<uint16_t>(x86_q35_map::kGsiSci));  // [46..47] SCI_INT
  AppendLe32(fadt, 0U);                                           // [48..51]  SMI_CMD
  fadt.push_back(0U);                                             // [52]      ACPI_ENABLE
  fadt.push_back(0U);                                             // [53]      ACPI_DISABLE
  fadt.push_back(0U);                                             // [54]      S4BIOS_REQ
  fadt.push_back(0U);                                             // [55]      PSTATE_CNT
  AppendLe32(fadt, x86_q35_map::kAcpiPm1aEvt);                    // [56..59]  PM1a_EVT_BLK
  AppendLe32(fadt, 0U);                                           // [60..63]  PM1b_EVT_BLK
  AppendLe32(fadt, x86_q35_map::kAcpiPm1aCnt);                    // [64..67]  PM1a_CNT_BLK
  AppendLe32(fadt, 0U);                                           // [68..71]  PM1b_CNT_BLK
  AppendLe32(fadt, 0U);                                           // [72..75]  PM2_CNT_BLK
  AppendLe32(fadt, x86_q35_map::kAcpiPmTmr);                      // [76..79]  PM_TMR_BLK
  AppendLe32(fadt, 0U);                                           // [80..83]  GPE0_BLK
  AppendLe32(fadt, 0U);                                           // [84..87]  GPE1_BLK
  fadt.push_back(4U);                                             // [88]      PM1_EVT_LEN
  fadt.push_back(2U);                                             // [89]      PM1_CNT_LEN
  fadt.push_back(0U);                                             // [90]      PM2_CNT_LEN
  fadt.push_back(4U);                                             // [91]      PM_TMR_LEN
  fadt.push_back(0U);                                             // [92]      GPE0_BLK_LEN
  fadt.push_back(0U);                                             // [93]      GPE1_BLK_LEN
  fadt.push_back(0U);                                             // [94]      GPE1_BASE
  fadt.push_back(0U);                                             // [95]      CST_CNT
  AppendLe16(fadt, 0U);                                           // [96..97]  P_LVL2_LAT
  AppendLe16(fadt, 0U);                                           // [98..99]  P_LVL3_LAT
  AppendLe16(fadt, 0U);                                           // [100..101] FLUSH_SIZE
  AppendLe16(fadt, 0U);                                           // [102..103] FLUSH_STRIDE
  fadt.push_back(0U);                                             // [104]     DUTY_OFFSET
  fadt.push_back(0U);                                             // [105]     DUTY_WIDTH
  fadt.push_back(0U);                                             // [106]     DAY_ALRM
  fadt.push_back(0U);                                             // [107]     MON_ALRM
  fadt.push_back(kCmosCenturyReg);                                // [108]     CENTURY
  AppendLe16(fadt, 0U);                                           // [109..110] IAPC_BOOT_ARCH
  fadt.push_back(0U);                                             // [111]     Reserved
  AppendLe32(fadt, kFadtFlags);                                   // [112..115] Flags
  AppendAcpiGas(fadt, AcpiGas{kAcpiGasSystemIo, 8U, 0U, kAcpiGasAccessByte,
                              x86_q35_map::kResetCtrlPort});      // [116..127] RESET_REG
  fadt.push_back(kFadtResetValue);                                // [128]     RESET_VALUE
  AppendLe16(fadt, 0U);                                           // [129..130] ARM_BOOT_ARCH
  fadt.push_back(kFadtMinorVersion);                              // [131]     FADT Minor Version
  AppendLe64(fadt, 0ULL);                                         // [132..139] X_FIRMWARE_CTRL
  AppendLe64(fadt, dsdt_addr);                                    // [140..147] X_DSDT
  AppendAcpiGas(fadt, AcpiGas{kAcpiGasSystemIo, 32U, 0U, kAcpiGasAccessWord,
                              x86_q35_map::kAcpiPm1aEvt});        // [148..159] X_PM1a_EVT_BLK
  AppendAcpiGas(fadt, AcpiGas{});                                 // [160..171] X_PM1b_EVT_BLK
  AppendAcpiGas(fadt, AcpiGas{kAcpiGasSystemIo, 16U, 0U, kAcpiGasAccessWord,
                              x86_q35_map::kAcpiPm1aCnt});        // [172..183] X_PM1a_CNT_BLK
  AppendAcpiGas(fadt, AcpiGas{});                                 // [184..195] X_PM1b_CNT_BLK
  AppendAcpiGas(fadt, AcpiGas{});                                 // [196..207] X_PM2_CNT_BLK
  AppendAcpiGas(fadt, AcpiGas{kAcpiGasSystemIo, 32U, 0U, kAcpiGasAccessDword,
                              x86_q35_map::kAcpiPmTmr});          // [208..219] X_PM_TMR_BLK
  AppendAcpiGas(fadt, AcpiGas{});                                 // [220..231] X_GPE0_BLK
  AppendAcpiGas(fadt, AcpiGas{});                                 // [232..243] X_GPE1_BLK
  AppendAcpiGas(fadt, AcpiGas{});                                 // [244..255] SLEEP_CONTROL_REG
  AppendAcpiGas(fadt, AcpiGas{});                                 // [256..267] SLEEP_STATUS_REG
  AppendLe64(fadt, 0ULL);                                         // [268..275] Hypervisor Vendor ID

  FinalizeAcpiSdt(fadt);
  return fadt;
}

std::vector<uint8_t> BuildMadt(uint32_t num_cpus) {
  std::vector<uint8_t> madt;
  InitAcpiSdtHeader(madt, "APIC", kMadtRevision, kOemId, kOemTableId);

  AppendLe32(madt, static_cast<uint32_t>(x86_q35_map::kLapicBase));  // [36..39] LAPIC addr
  AppendLe32(madt, 0U);  // [40..43] Flags: 0 (no legacy dual-8259 PIC)

  // Type 0: Processor Local APIC entries (`uid = i`, `apic_id = i`, Enabled).
  for (uint32_t i = 0U; i < num_cpus; ++i) {
    madt.push_back(0U);                       // Type 0: Local APIC
    madt.push_back(8U);                       // Length
    madt.push_back(static_cast<uint8_t>(i));  // ACPI Processor UID
    madt.push_back(static_cast<uint8_t>(i));  // APIC ID
    AppendLe32(madt, 1U);                     // Flags: Processor Enabled
  }

  // Type 1: I/O APIC entry (`id = 0`, `addr = 0xFEC0'0000`, `gsi_base = 0`).
  madt.push_back(1U);    // Type 1: I/O APIC
  madt.push_back(12U);   // Length
  madt.push_back(0U);    // I/O APIC ID
  madt.push_back(0U);    // Reserved
  AppendLe32(madt, static_cast<uint32_t>(x86_q35_map::kIoapicBase));
  AppendLe32(madt, 0U);  // Global System Interrupt Base

  // Type 2: Interrupt Source Override for ACPI SCI (ISA IRQ 9 -> GSI 9).
  madt.push_back(2U);                                          // Type 2: ISO
  madt.push_back(10U);                                         // Length
  madt.push_back(0U);                                          // Bus (ISA)
  madt.push_back(static_cast<uint8_t>(x86_q35_map::kGsiSci));  // Source IRQ
  AppendLe32(madt, x86_q35_map::kGsiSci);                      // GSI
  AppendLe16(madt, kMadtSciIsoFlags);                          // Flags

  FinalizeAcpiSdt(madt);
  return madt;
}

std::vector<uint8_t> BuildMcfg(uint64_t pcie_ecam_base) {
  std::vector<uint8_t> mcfg;
  mcfg.reserve(60U);
  InitAcpiSdtHeader(mcfg, "MCFG", kMcfgRevision, kOemId, kOemTableId);

  AppendLe64(mcfg, 0ULL);            // [36..43] Reserved
  AppendLe64(mcfg, pcie_ecam_base);  // [44..51] ECAM Base Address
  AppendLe16(mcfg, 0U);              // [52..53] PCI Segment Group Number
  mcfg.push_back(0U);                // [54]     Start PCI Bus Number
  mcfg.push_back(255U);              // [55]     End PCI Bus Number
  AppendLe32(mcfg, 0U);              // [56..59] Reserved

  FinalizeAcpiSdt(mcfg);
  return mcfg;
}

}  // namespace

Result<X86Q35AcpiResult> BuildX86Q35AcpiTables(const X86Q35AcpiConfig& cfg, AddressSpace& bus) {
  if (cfg.num_cpus == 0U || cfg.num_cpus > kMaxCpus) {
    return Status::Errorf(ErrorCode::INVALID_ARGUMENT,
                          "BuildX86Q35AcpiTables: num_cpus {} must be in [1, {}]", cfg.num_cpus,
                          kMaxCpus);
  }

  constexpr uint64_t kMaxU32 = static_cast<uint64_t>(std::numeric_limits<uint32_t>::max());
  constexpr uint64_t kMaxU64 = std::numeric_limits<uint64_t>::max();
  constexpr uint64_t kEcamAlign = 0x0010'0000ULL;  // 1 MiB minimum PCIe ECAM alignment

  if (cfg.pcie_ecam_base > (kMaxU64 - (x86_q35_map::kPcieEcamSize - 1ULL)) ||
      (cfg.pcie_ecam_base & (kEcamAlign - 1ULL)) != 0ULL) {
    return Status::Error(ErrorCode::INVALID_ARGUMENT,
                         "BuildX86Q35AcpiTables: invalid or misaligned PCIe ECAM window");
  }
  if (cfg.pcie_mmio32_size == 0ULL || cfg.pcie_mmio32_base > kMaxU32 ||
      (cfg.pcie_mmio32_size - 1ULL) > (kMaxU32 - cfg.pcie_mmio32_base)) {
    return Status::Error(ErrorCode::INVALID_ARGUMENT,
                         "BuildX86Q35AcpiTables: invalid PCIe MMIO32 window");
  }
  if (cfg.pcie_mmio64_size == 0ULL ||
      (cfg.pcie_mmio64_size - 1ULL) > (kMaxU64 - cfg.pcie_mmio64_base)) {
    return Status::Error(ErrorCode::INVALID_ARGUMENT,
                         "BuildX86Q35AcpiTables: invalid PCIe MMIO64 window");
  }

  // Ensure PCIe ECAM, MMIO32, MMIO64, IOAPIC, and LAPIC windows stay disjoint.
  struct PhysWindow {
    const char* name;
    uint64_t base;
    uint64_t size;
  };
  const PhysWindow windows[] = {
      {"PCIe ECAM", cfg.pcie_ecam_base, x86_q35_map::kPcieEcamSize},
      {"PCIe MMIO32", cfg.pcie_mmio32_base, cfg.pcie_mmio32_size},
      {"PCIe MMIO64", cfg.pcie_mmio64_base, cfg.pcie_mmio64_size},
      {"IOAPIC", x86_q35_map::kIoapicBase, x86_q35_map::kIoapicSize},
      {"LAPIC", x86_q35_map::kLapicBase, x86_q35_map::kLapicSize},
  };
  constexpr size_t kWindowCount = sizeof(windows) / sizeof(windows[0]);
  for (size_t i = 0U; i < kWindowCount; ++i) {
    for (size_t j = i + 1U; j < kWindowCount; ++j) {
      if (RangesOverlap(windows[i].base, windows[i].size, windows[j].base, windows[j].size)) {
        return Status::Errorf(ErrorCode::INVALID_ARGUMENT,
                              "BuildX86Q35AcpiTables: {} window overlaps {}", windows[i].name,
                              windows[j].name);
      }
    }
  }

  // Reserve the first slot at `kAcpiBaseAddr` for the 36-byte RSDP v2 so its
  // guest physical address stays fixed at `0x000E'0000` regardless of DSDT size.
  X86Q35AcpiResult res{};
  uint64_t cursor = x86_q35_map::kAcpiBaseAddr + kAcpiRsdpV2Size;

  const std::vector<uint8_t> dsdt = BuildDsdt(cfg);
  if (Status st = PlaceTable(bus, cursor, dsdt, res.dsdt_addr); !st.IsOk()) {
    return st;
  }

  if (res.dsdt_addr > kMaxU32) {
    return Status::Error(ErrorCode::OUT_OF_RANGE,
                         "BuildX86Q35AcpiTables: DSDT address exceeds 32-bit FADT pointer");
  }

  const std::vector<uint8_t> fadt = BuildFadt(res.dsdt_addr);
  if (Status st = PlaceTable(bus, cursor, fadt, res.fadt_addr); !st.IsOk()) {
    return st;
  }

  const std::vector<uint8_t> madt = BuildMadt(cfg.num_cpus);
  if (Status st = PlaceTable(bus, cursor, madt, res.madt_addr); !st.IsOk()) {
    return st;
  }

  const std::vector<uint8_t> mcfg = BuildMcfg(cfg.pcie_ecam_base);
  if (Status st = PlaceTable(bus, cursor, mcfg, res.mcfg_addr); !st.IsOk()) {
    return st;
  }

  const uint64_t xsdt_entries[3] = {res.fadt_addr, res.madt_addr, res.mcfg_addr};
  const std::vector<uint8_t> xsdt = BuildAcpiXsdt(kOemId, kOemTableId, xsdt_entries);
  if (Status st = PlaceTable(bus, cursor, xsdt, res.xsdt_addr); !st.IsOk()) {
    return st;
  }

  const std::vector<uint8_t> rsdp = BuildAcpiRsdpV2(kOemId, res.xsdt_addr);
  uint64_t rsdp_cursor = x86_q35_map::kAcpiBaseAddr;
  if (Status st = PlaceTable(bus, rsdp_cursor, rsdp, res.rsdp_addr); !st.IsOk()) {
    return st;
  }

  res.total_bytes = static_cast<size_t>(cursor - x86_q35_map::kAcpiBaseAddr);
  return res;
}

}  // namespace prism
