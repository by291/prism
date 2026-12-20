#pragma once

// =============================================================================
// machine/boards/x86_q35/x86_q35_map.hpp — x86_64 Q35 Physical Memory & I/O Map
// =============================================================================
//
// Single source of truth for Q35 physical RAM/MMIO windows, low-RAM boot layout,
// legacy I/O port addresses, IOAPIC GSIs, and invariant TSC frequency shared by
// `X86Q35Board`, `BuildX86Q35AcpiTables`, and `LoadX86BootImages`.
// =============================================================================

#include <cstdint>

namespace prism::x86_q35_map {

// Split physical DRAM geometry: low RAM capped at 2 GiB below PCIe ECAM/MMIO;
// any excess RAM is mapped above 4 GiB as a second `AddressSpace` segment.
inline constexpr uint64_t kLowDramBase = 0x0000'0000ULL;
inline constexpr uint64_t kLowDramMaxSize = 0x8000'0000ULL;  // 2 GiB
inline constexpr uint64_t kHighDramBase = 0x1'0000'0000ULL;  // 4 GiB

// Low RAM boot protocol layout (kept strictly below the 16 MiB kernel load base).
inline constexpr uint64_t kBootGdtAddr = 0x0000'1000ULL;
inline constexpr uint64_t kBootPtBase = 0x0000'2000ULL;  // PML4 0x2000, PDPT 0x3000, PD0..3
inline constexpr uint64_t kBootPtSize = 0x0000'6000ULL;  // 24 KiB (`0x2000..0x7FFF`)
inline constexpr uint64_t kBootStackTop = 0x0000'FF00ULL;
inline constexpr uint64_t kBootParamsAddr = 0x0001'0000ULL;
inline constexpr uint64_t kCmdlineAddr = 0x0002'0000ULL;
inline constexpr uint64_t kCmdlineMaxSize = 0x0000'1000ULL;  // 4 KiB
inline constexpr uint64_t kAcpiBaseAddr = 0x000E'0000ULL;
inline constexpr uint64_t kAcpiSize = 0x0002'0000ULL;        // 128 KiB (`0xE0000..0xFFFFF`)
inline constexpr uint64_t kKernelLoadBase = 0x0100'0000ULL;  // 16 MiB

// PCIe & APIC physical MMIO apertures.
inline constexpr uint64_t kPcieEcamBase = 0xB000'0000ULL;
inline constexpr uint64_t kPcieEcamSize = 0x1000'0000ULL;      // 256 MiB (Buses 0..255)
inline constexpr uint64_t kPcieMmio32Base = 0xC000'0000ULL;
inline constexpr uint64_t kPcieMmio32Size = 0x2FF0'0000ULL;    // `0xC000'0000..0xEFEF'FFFF`
inline constexpr uint64_t kIoapicBase = 0xFEC0'0000ULL;
inline constexpr uint64_t kIoapicSize = 0x0000'1000ULL;        // 4 KiB
inline constexpr uint64_t kLapicBase = 0xFEE0'0000ULL;
inline constexpr uint64_t kLapicSize = 0x0000'1000ULL;         // 4 KiB
inline constexpr uint64_t kPcieMmio64DefaultBase = 0x1'0000'0000ULL;
inline constexpr uint64_t kPcieMmio64Size = 0x4'0000'0000ULL;  // 16 GiB
inline constexpr uint64_t kPcieMmio64Align = 0x4000'0000ULL;   // 1 GiB alignment

// Legacy & Q35 I/O port bases (all strictly pairwise disjoint).
inline constexpr uint16_t kPitBase = 0x0040U;
inline constexpr uint16_t kPortB = 0x0061U;
inline constexpr uint16_t kCmosBase = 0x0070U;
inline constexpr uint16_t kCom1Base = 0x03F8U;
inline constexpr uint16_t kAcpiPmBase = 0x0600U;
inline constexpr uint16_t kAcpiPm1aEvt = 0x0600U;
inline constexpr uint16_t kAcpiPm1aCnt = 0x0604U;
inline constexpr uint16_t kAcpiPmTmr = 0x0608U;
inline constexpr uint16_t kPciIoBase = 0x0CF8U;
inline constexpr uint16_t kResetCtrlPort = 0x0CF9U;

// IOAPIC Global System Interrupt (`GSI`) assignments.
inline constexpr uint32_t kGsiCom1 = 4U;
inline constexpr uint32_t kGsiRtc = 8U;
inline constexpr uint32_t kGsiSci = 9U;
inline constexpr uint32_t kGsiPcieBase = 16U;  // GSIs `16..19` for `INTA..INTD`
inline constexpr uint32_t kPcieIrqCount = 4U;

// Invariant TSC nominal frequency (`1,000 MHz`).
inline constexpr uint64_t kTscFreqHz = 1'000'000'000ULL;

// Computes a non-overlapping 1 GiB-aligned 64-bit PCIe MMIO base at or above
// `max(4 GiB, high_ram_end)`.
constexpr uint64_t ComputePcieMmio64Base(uint64_t high_ram_end) noexcept {
  const uint64_t candidate =
      (high_ram_end > kPcieMmio64DefaultBase) ? high_ram_end : kPcieMmio64DefaultBase;

  constexpr uint64_t kAlignMask = kPcieMmio64Align - 1ULL;
  if (candidate > ~uint64_t{0} - kAlignMask) {
    return kPcieMmio64DefaultBase;
  }

  return (candidate + kAlignMask) & ~kAlignMask;
}

static_assert(kBootGdtAddr < kBootPtBase, "Boot GDT must precede page tables");
static_assert(kBootPtBase + kBootPtSize <= kBootStackTop, "Boot page tables must precede stack");
static_assert(kBootStackTop <= kBootParamsAddr, "Boot stack must not overlap boot_params");
static_assert(kBootParamsAddr + 0x1000ULL <= kCmdlineAddr,
              "boot_params must not overlap kernel cmdline");
static_assert(kCmdlineAddr + kCmdlineMaxSize <= kAcpiBaseAddr,
              "Kernel cmdline must not overlap ACPI table window");
static_assert(kAcpiBaseAddr + kAcpiSize <= kKernelLoadBase,
              "ACPI table window must not overlap kernel load base");
static_assert(kLowDramMaxSize <= kPcieEcamBase, "Low DRAM must not overlap PCIe ECAM");
static_assert(kPcieEcamBase + kPcieEcamSize <= kPcieMmio32Base,
              "PCIe ECAM must not overlap PCIe MMIO32");
static_assert(kPcieMmio32Base + kPcieMmio32Size <= kIoapicBase,
              "PCIe MMIO32 must not overlap IOAPIC");
static_assert(kIoapicBase + kIoapicSize <= kLapicBase, "IOAPIC must not overlap LAPIC");
static_assert(kLapicBase + kLapicSize <= kHighDramBase, "LAPIC must not overlap high DRAM");

}  // namespace prism::x86_q35_map
