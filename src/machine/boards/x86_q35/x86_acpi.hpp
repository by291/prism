#pragma once

// =============================================================================
// machine/boards/x86_q35/x86_acpi.hpp — Q35 Static ACPI v2/v6 Table Generator
// =============================================================================
//
// Synthesizes and installs 16-byte-aligned ACPI 2.0/6.4 static tables inside
// `[kAcpiBaseAddr, kAcpiBaseAddr + kAcpiSize)` (`0x000E'0000..0x000F'FFFF`):
//   - `RSDP` v2 (`0x000E'0000`, 36 B) pointing at `XSDT`.
//   - `XSDT` referencing `FADT`, `MADT`, and `MCFG`.
//   - `FADT` v6 (276 B): `PM1a_EVT`/`CNT`/`TMR`, `TMR_VAL_EXT`, `RESET_REG`
//     (`0x0CF9` = `0x06`), `CENTURY = 0x32`, `IAPC_BOOT_ARCH = 0`.
//   - `MADT` (`"APIC"`, rev 4): `FLAGS = 0` (no 8259 PIC), `num_cpus` Local APIC
//     entries, IOAPIC (`0xFEC0'0000`, GSI 0), and SCI ISO (`IRQ 9 -> GSI 9`).
//   - `MCFG` (60 B): PCIe ECAM Bus `0..255` at `pcie_ecam_base`.
//   - `DSDT` (rev 2): `\_S5 = {5, 5, 0, 0}`, `\_SB.PCI0` (`PNP0A08`/`PNP0A03`
//     with `_CRS`, `_PRT` matching `PciHostBridge` swizzle, and `_OSC`),
//     `\_SB.COM1` (`PNP0501`), and `\_SB.RTC0` (`PNP0B00`).
// =============================================================================

#include <cstddef>
#include <cstdint>

#include "core/mmu/address_space.hpp"
#include "core/status.hpp"
#include "core/types.hpp"
#include "machine/boards/x86_q35/x86_q35_map.hpp"

namespace prism {

// Board-level topology parameters consumed by `BuildX86Q35AcpiTables`.
struct X86Q35AcpiConfig {
  uint32_t num_cpus = 1U;
  uint64_t pcie_ecam_base = x86_q35_map::kPcieEcamBase;
  uint64_t pcie_mmio32_base = x86_q35_map::kPcieMmio32Base;
  uint64_t pcie_mmio32_size = x86_q35_map::kPcieMmio32Size;
  uint64_t pcie_mmio64_base = x86_q35_map::kPcieMmio64DefaultBase;
  uint64_t pcie_mmio64_size = x86_q35_map::kPcieMmio64Size;
};

// Guest physical addresses and total footprint of installed Q35 ACPI tables.
struct X86Q35AcpiResult {
  Addr rsdp_addr = 0ULL;
  Addr xsdt_addr = 0ULL;
  Addr fadt_addr = 0ULL;
  Addr madt_addr = 0ULL;
  Addr mcfg_addr = 0ULL;
  Addr dsdt_addr = 0ULL;
  size_t total_bytes = 0U;
};

// Builds, validates, and writes Q35 static ACPI tables into `bus` DRAM.
Result<X86Q35AcpiResult> BuildX86Q35AcpiTables(const X86Q35AcpiConfig& cfg, AddressSpace& bus);

}  // namespace prism
