#pragma once

// =============================================================================
// machine/boards/arm_virt/arm_virt_map.hpp — QEMU `virt` ARM64 Physical Map
// =============================================================================
//
// Single source of truth for QEMU `virt` ARM64 physical addresses, GICv3
// INTIDs, and Generic Timer constants shared by `ArmVirtBoard` and
// `BuildArmVirtFdt` (aligned 1:1 with QEMU `hw/arm/virt.c`).
// =============================================================================

#include <cstdint>

#include "core/types.hpp"

namespace prism::arm_virt_map {

// Physical DRAM base (QEMU `VIRT_MEM`).
inline constexpr uint64_t kDramBase = 0x4000'0000ULL;

// GICv3 Distributor (`GICD`) & Redistributor (`GICR`) apertures.
inline constexpr uint64_t kGicdBase = 0x0800'0000ULL;
inline constexpr uint64_t kGicdSize = 0x0001'0000ULL;    // 64 KiB
inline constexpr uint64_t kGicrBase = 0x080A'0000ULL;
inline constexpr uint64_t kGicrStride = 0x0002'0000ULL;  // 128 KiB per CPU

// Core PrimeCell MMIO peripherals.
inline constexpr uint64_t kPl011Base = 0x0900'0000ULL;
inline constexpr uint64_t kPl011Size = 0x0000'1000ULL;
inline constexpr uint64_t kPl031Base = 0x0901'0000ULL;
inline constexpr uint64_t kPl031Size = 0x0000'1000ULL;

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

static_assert(kGicrBase + static_cast<uint64_t>(kMaxCpus) * kGicrStride <= kPl011Base,
              "GICR aperture for kMaxCpus must not overlap PL011 UART");

}  // namespace prism::arm_virt_map
