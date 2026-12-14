#pragma once

// =============================================================================
// machine/boards/arm_virt/arm_virt_map.hpp — QEMU `virt` ARM64 Physical Map
// =============================================================================
//
// Single source of truth for QEMU `virt` ARM64 physical addresses, GICv3/ITS
// apertures, VirtIO-MMIO slots, PCIe ECAM/MMIO windows, and INTIDs shared by
// `ArmVirtBoard` and `BuildArmVirtFdt` (aligned with QEMU `hw/arm/virt.c` and
// sized cleanly inside our 40-bit `PARange` physical address space).
// =============================================================================

#include <cstdint>

#include "core/types.hpp"

namespace prism::arm_virt_map {

// Physical DRAM base (QEMU `VIRT_MEM`).
inline constexpr uint64_t kDramBase = 0x4000'0000ULL;

// GICv3 Distributor (`GICD`), GICv2m MSI frame (`hv_gic`), ITS (`GITS`), and
// Redistributor (`GICR`) apertures.
inline constexpr uint64_t kGicdBase = 0x0800'0000ULL;
inline constexpr uint64_t kGicdSize = 0x0001'0000ULL;    // 64 KiB
inline constexpr uint64_t kGicv2mBase = 0x0802'0000ULL;  // QEMU `VIRT_GIC_V2M`
inline constexpr uint64_t kGicv2mSize = 0x0001'0000ULL;  // 64 KiB
inline constexpr uint32_t kGicv2mSpiBase = 128U;         // Full GIC SPI INTIDs 128..255
inline constexpr uint32_t kGicv2mSpiCount = 128U;
inline constexpr uint64_t kGitsBase = 0x0808'0000ULL;
inline constexpr uint64_t kGitsSize = 0x0002'0000ULL;    // 128 KiB (control + translation)
inline constexpr uint64_t kGicrBase = 0x080A'0000ULL;
inline constexpr uint64_t kGicrStride = 0x0002'0000ULL;  // 128 KiB per CPU

// Non-overlapping 32 MiB GICR aperture used with Apple Silicon `hv_gic`
// (`hv_gic_get_redistributor_region_size() == 0x2000000`), positioned cleanly
// between VirtIO-MMIO (`0x0A00'0000`) and PCIe MMIO32 (`0x1000'0000`).
inline constexpr uint64_t kHvfGicrBase = 0x0C00'0000ULL;
inline constexpr uint64_t kHvfGicrSize = 0x0200'0000ULL;  // 32 MiB

// Core PrimeCell MMIO peripherals.
inline constexpr uint64_t kPl011Base = 0x0900'0000ULL;
inline constexpr uint64_t kPl011Size = 0x0000'1000ULL;
inline constexpr uint64_t kPl031Base = 0x0901'0000ULL;
inline constexpr uint64_t kPl031Size = 0x0000'1000ULL;

// 8-slot VirtIO-MMIO v2 bus (`--virtio-transport mmio`), SPIs `16..23` (INTID `48..55`).
inline constexpr uint32_t kVirtioSlotCount = 8U;
inline constexpr uint64_t kVirtioMmioBase = 0x0A00'0000ULL;
inline constexpr uint64_t kVirtioMmioStride = 0x0000'1000ULL;
inline constexpr uint32_t kSpiVirtioBase = 16U;
inline constexpr uint32_t kIntidVirtioBase = 32U + kSpiVirtioBase;  // INTID 48..55

// PCIe ECAM Root Complex (matching QEMU `VIRT_PCIE_MMIO` / `VIRT_PCIE_ECAM`
// low-ECAM map below DRAM + 16 GiB MMIO64 window above DRAM within 40-bit PA).
inline constexpr uint64_t kPcieMmio32Base = 0x1000'0000ULL;
inline constexpr uint64_t kPcieMmio32Size = 0x2EFF'0000ULL;     // ~751 MiB
inline constexpr uint64_t kPcieEcamBase = 0x3F00'0000ULL;
inline constexpr uint64_t kPcieEcamSize = 0x0100'0000ULL;       // 16 MiB (buses 0..15)
inline constexpr uint64_t kPcieMmio64DefaultBase = 0x4'0000'0000ULL;
inline constexpr uint64_t kPcieMmio64Size = 0x4'0000'0000ULL;   // 16 GiB
inline constexpr uint64_t kPcieMmio64Align = 0x4000'0000ULL;    // 1 GiB alignment
inline constexpr uint32_t kSpiPcieBase = 3U;                    // QEMU `VIRT_PCIE` SPI 3..6
inline constexpr uint32_t kIntidPcieBase = 32U + kSpiPcieBase;  // INTID 35..38
inline constexpr uint32_t kPcieIrqCount = 4U;

// Fixed APB peripheral clock advertised to PL011 and PL031 (`24 MHz`).
inline constexpr uint32_t kApbClockHz = 24'000'000U;

// ARM Generic Timer counter frequency (`62.5 MHz`, matching QEMU `virt`).
inline constexpr uint64_t kTimerFreqHz = 62'500'000ULL;

// GICv3 SPI indices (DTB 0-based SPI numbers; full GIC INTID = 32 + spi).
inline constexpr uint32_t kSpiUart = 1U;
inline constexpr uint32_t kSpiRtc = 2U;
inline constexpr uint32_t kIntidUart = 32U + kSpiUart;  // INTID 33
inline constexpr uint32_t kIntidRtc = 32U + kSpiRtc;    // INTID 34

// ARM Generic Timer PPI indices (DTB 0-based PPI numbers; full INTID = 16 + ppi).
inline constexpr uint32_t kPpiSecPhys = 13U;  // INTID 29
inline constexpr uint32_t kPpiNsPhys = 14U;   // INTID 30
inline constexpr uint32_t kPpiVirt = 11U;     // INTID 27
inline constexpr uint32_t kPpiHyp = 10U;      // INTID 26
inline constexpr uint32_t kIntidPtimerNs = 16U + kPpiNsPhys;
inline constexpr uint32_t kIntidVtimer = 16U + kPpiVirt;

// Computes a non-overlapping 1 GiB-aligned 64-bit PCIe MMIO base above DRAM.
constexpr uint64_t ComputePcieMmio64Base(uint64_t dram_base, uint64_t dram_size) noexcept {
  if (dram_size == 0ULL || dram_base > ~uint64_t{0} - dram_size) {
    return kPcieMmio64DefaultBase;
  }

  const uint64_t dram_end = dram_base + dram_size;
  if (dram_end <= kPcieMmio64DefaultBase) {
    return kPcieMmio64DefaultBase;
  }

  constexpr uint64_t kAlignMask = kPcieMmio64Align - 1ULL;
  if (dram_end > ~uint64_t{0} - kAlignMask) {
    return kPcieMmio64DefaultBase;
  }

  return (dram_end + kAlignMask) & ~kAlignMask;
}

static_assert(kGicdBase + kGicdSize <= kGicv2mBase, "GICD must not overlap GICv2m");
static_assert(kGicv2mBase + kGicv2mSize <= kGitsBase, "GICv2m must not overlap GITS");
static_assert(kGitsBase + kGitsSize <= kGicrBase, "GITS must not overlap GICR");
static_assert(kGicrBase + static_cast<uint64_t>(kMaxCpus) * kGicrStride <= kPl011Base,
              "GICR aperture for kMaxCpus must not overlap PL011 UART");
static_assert(kVirtioMmioBase + static_cast<uint64_t>(kVirtioSlotCount) * kVirtioMmioStride <=
                  kHvfGicrBase,
              "VirtIO-MMIO slots must not overlap HVF GICR");
static_assert(kHvfGicrBase + kHvfGicrSize <= kPcieMmio32Base,
              "HVF GICR must not overlap PCIe MMIO32");
static_assert(kPcieMmio32Base + kPcieMmio32Size <= kPcieEcamBase,
              "PCIe MMIO32 must not overlap PCIe ECAM");
static_assert(kPcieEcamBase + kPcieEcamSize <= kDramBase, "PCIe ECAM must not overlap DRAM");

}  // namespace prism::arm_virt_map
