#pragma once

// =============================================================================
// core/virt_map.hpp — Single Source of Truth for the QEMU `virt` Board Map
// =============================================================================
//
// Centralizes every QEMU `virt`-compatible physical address, MMIO window size,
// PLIC interrupt line, clock frequency, hart cap, and SiFive finisher magic
// value shared across:
//   - Peripheral device models (`Clint`, `GoldfishRtc`, `Plic`, `SifiveTest`,
//     `Uart16550`, `VirtioMmioDevice`, `VirtioPciDevice`, `PciHostBridge`).
//   - Board assembly (`VirtBoard` / `Machine` / `SmpCoordinator`).
//   - Flattened Device Tree generation (`FdtBuilder` / `BuildVirtFdt`).
//
// Lives in `src/core/` (Layer 0) as a pure `<cstdint>` contract so `src/loader/`
// and `src/devices/` share one authoritative physical address map without
// creating cross-layer dependencies.
// =============================================================================

#include <cstdint>

namespace prism::virt_map {

// Maximum supported SMP harts on the QEMU `virt` board.
inline constexpr uint32_t kMaxHarts = 8U;

// Main DRAM physical base address (`0x8000_0000`, matching OpenSBI & QEMU `virt`).
inline constexpr uint64_t kDramBase = 0x8000'0000ULL;

// Platform reference clocks advertised in the Devicetree and used by devices.
inline constexpr uint32_t kTimebaseHz = 10'000'000U;  // 10 MHz CLINT `mtime` timebase.
inline constexpr uint32_t kUartClockHz = 3'686'400U;  // Standard QEMU `virt` NS16550A clock.

// SiFive Test Finisher / syscon (`0x0010_0000`, 4 KiB) for OpenSBI SRST & poweroff.
inline constexpr uint64_t kSifiveTestBase = 0x0010'0000ULL;
inline constexpr uint64_t kSifiveTestSize = 0x1000ULL;
inline constexpr uint32_t kSifiveFinisherFail = 0x3333U;
inline constexpr uint32_t kSifiveFinisherPass = 0x5555U;
inline constexpr uint32_t kSifiveFinisherReset = 0x7777U;

// Goldfish Real-Time Clock (`0x0010_1000`, 4 KiB, PLIC IRQ 11, QEMU `virt`).
inline constexpr uint64_t kGoldfishRtcBase = 0x0010'1000ULL;
inline constexpr uint64_t kGoldfishRtcSize = 0x1000ULL;
inline constexpr uint32_t kGoldfishRtcIrq = 11U;

// Core Local Interruptor (`0x0200_0000`, 64 KiB) for `msip`, `mtimecmp`, and `mtime`.
inline constexpr uint64_t kClintBase = 0x0200'0000ULL;
inline constexpr uint64_t kClintSize = 0x10000ULL;

// Platform-Level Interrupt Controller (`0x0C00_0000`, 6 MiB covering priorities,
// pending/enable bitmaps, and all `2 * kMaxHarts` M/S target contexts).
inline constexpr uint64_t kPlicBase = 0x0C00'0000ULL;
inline constexpr uint64_t kPlicSize = 0x0060'0000ULL;
inline constexpr uint32_t kPlicNumSources = 95U;

// RISC-V AIA interrupt controller mode (`--aia none|aplic|aplic-imsic`),
// matching QEMU `-machine virt,aia=...`.
enum class AiaMode : uint8_t {
  NONE,         // Traditional PLIC (`0x0C00_0000`)
  APLIC,        // Dual-domain M/S APLIC in Direct Delivery mode (replaces PLIC)
  APLIC_IMSIC,  // Dual-domain M/S APLIC (MSI mode) + per-hart M/S IMSIC + MSI-X
};

// QEMU `virt`-compatible RISC-V AIA APLIC & IMSIC physical map (verified
// against upstream `qemu-system-riscv64 -M virt,aia=aplic` / `aplic-imsic`):
//   - M-APLIC (root domain):  `0x0C00_0000` (32 KiB, 96 sources `1..96`)
//   - S-APLIC (child domain): `0x0D00_0000` (32 KiB, delegated from M-APLIC)
//   - M-IMSIC (per-hart M):   `0x2400_0000` (`num_harts * 4 KiB`, 255 IDs)
//   - S-IMSIC (per-hart S):   `0x2800_0000` (`num_harts * 4 KiB`, 255 IDs)
inline constexpr uint64_t kAplicMBase = 0x0C00'0000ULL;
inline constexpr uint64_t kAplicSBase = 0x0D00'0000ULL;
inline constexpr uint64_t kAplicSize = 0x8000ULL;
inline constexpr uint32_t kAplicNumSources = 96U;

inline constexpr uint64_t kImsicMBase = 0x2400'0000ULL;
inline constexpr uint64_t kImsicSBase = 0x2800'0000ULL;
inline constexpr uint64_t kImsicHartStride = 0x1000ULL;
inline constexpr uint32_t kImsicNumIds = 255U;

// NS16550A UART0 (`0x1000_0000`, 256 B, PLIC IRQ 10).
inline constexpr uint64_t kUartBase = 0x1000'0000ULL;
inline constexpr uint64_t kUartSize = 0x100ULL;
inline constexpr uint32_t kUartIrq = 10U;

// Standard QEMU `virt` 8-slot VirtIO-MMIO bus (`0x1000_1000..0x1000_8000`,
// stride `4 KiB`, PLIC IRQs `1..8`). Slot 0 is permanently reserved for the
// primary block device (`VirtioBlkBackend`), matching QEMU `virt` and `xv6`.
inline constexpr uint32_t kVirtioSlotCount = 8U;
inline constexpr uint64_t kVirtioMmioBase = 0x1000'1000ULL;
inline constexpr uint64_t kVirtioMmioStride = 0x1000ULL;
inline constexpr uint32_t kVirtioIrqBase = 1U;
inline constexpr uint32_t kVirtioBlkSlot = 0U;
inline constexpr uint32_t kVirtioRngSlot = 1U;
inline constexpr uint32_t kVirtioConsoleSlot = 2U;
inline constexpr uint32_t kVirtioNetSlot = 3U;
inline constexpr uint32_t kVirtioFsSlotBase = 4U;  // Slots 4..7 reserved for VirtIO-fs shares.
inline constexpr uint32_t kVirtioFsMaxShares =
    4U;  // Matches `kVirtioSlotCount - kVirtioFsSlotBase`.
inline constexpr uint32_t kVirtioFsMaxSharesMmio = kVirtioFsMaxShares;
inline constexpr uint32_t kVirtioFsMaxSharesPci = 16U;

// VirtIO transport bus selection (`--virtio-transport pci|mmio`).
enum class VirtioTransportMode : uint8_t {
  PCI,
  MMIO,
};

// QEMU `virt`-compatible PCIe ECAM host bridge physical map:
//   - ECAM config space: `0x3000_0000` (256 MiB covering buses `0..255`).
//   - 32-bit PCI MMIO:   `0x4000_0000` (1 GiB directly below `kDramBase`).
//   - 64-bit PCI MMIO:   `0x4_0000_0000` default (16 GiB; slides up aligned to
//                        1 GiB above DRAM when `dram_base + dram_size` grows
//                        past `0x4_0000_0000`).
//   - Shared PCI INTx:   PLIC IRQs `32..35` (`(slot + pin - 1) & 3`).
inline constexpr uint64_t kPcieEcamBase = 0x3000'0000ULL;
inline constexpr uint64_t kPcieEcamSize = 0x1000'0000ULL;
inline constexpr uint64_t kPcieMmio32Base = 0x4000'0000ULL;
inline constexpr uint64_t kPcieMmio32Size = 0x4000'0000ULL;
inline constexpr uint64_t kPcieMmio64DefaultBase = 0x4'0000'0000ULL;
inline constexpr uint64_t kPcieMmio64Size = 0x4'0000'0000ULL;
inline constexpr uint64_t kPcieMmio64Align = 0x4000'0000ULL;  // 1 GiB alignment.
inline constexpr uint32_t kPcieIrqBase = 32U;
inline constexpr uint32_t kPcieIrqCount = 4U;

// Computes a non-overlapping 1 GiB-aligned base address for the 64-bit PCIe
// MMIO aperture above guest DRAM, preserving QEMU `virt`'s `0x4_0000_0000`
// default for all typical RAM sizes (`<= 14 GiB`).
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

// Maps PCI Bus 0 `(slot, pin)` (`pin` in `1..4` = INTA..INTD) onto PLIC IRQ
// `32..35` using the standard QEMU `virt` PCIe swizzle formula.
constexpr uint32_t PcieSwizzleIrq(uint8_t slot, uint8_t pin) noexcept {
  const uint32_t pin_zero_based = (pin > 0U) ? static_cast<uint32_t>(pin - 1U) : 0U;
  return kPcieIrqBase + ((static_cast<uint32_t>(slot) + pin_zero_based) & (kPcieIrqCount - 1U));
}

// Header-only PCIe ECAM host bridge descriptor shared by `VirtBoard` and
// `prism_loader` (`BootLoadRequest` / `BuildVirtFdt`) without coupling
// `prism_loader` to `prism_pci`.
struct PcieHostFdtDesc {
  uint64_t ecam_base = kPcieEcamBase;
  uint64_t ecam_size = kPcieEcamSize;
  uint64_t mmio32_base = kPcieMmio32Base;
  uint64_t mmio32_size = kPcieMmio32Size;
  uint64_t mmio64_base = kPcieMmio64DefaultBase;
  uint64_t mmio64_size = kPcieMmio64Size;
  uint32_t irq_base = kPcieIrqBase;
};

constexpr uint64_t VirtioSlotBase(uint32_t slot) noexcept {
  return kVirtioMmioBase + static_cast<uint64_t>(slot) * kVirtioMmioStride;
}

constexpr uint32_t VirtioSlotIrq(uint32_t slot) noexcept {
  return kVirtioIrqBase + slot;
}

// Slot 0 aliases preserved for convenience across tests and platform code.
inline constexpr uint64_t kVirtioBlkBase = VirtioSlotBase(kVirtioBlkSlot);
inline constexpr uint64_t kVirtioBlkSize = kVirtioMmioStride;
inline constexpr uint32_t kVirtioBlkIrq = VirtioSlotIrq(kVirtioBlkSlot);

// Header-only VirtIO-MMIO slot descriptor passed from `VirtBoard` to
// `prism_loader` (`BootLoadRequest` / `BuildVirtFdt`) so MMIO apertures and
// Devicetree nodes always share a single source of truth without linking
// `prism_loader` against `prism_devices`.
struct VirtioMmioSlotDesc {
  uint32_t slot = 0U;
  uint64_t base = 0ULL;
  uint64_t size = kVirtioMmioStride;
  uint32_t irq = 0U;
};

constexpr VirtioMmioSlotDesc MakeVirtioSlotDesc(uint32_t slot) noexcept {
  return VirtioMmioSlotDesc{
      .slot = slot,
      .base = VirtioSlotBase(slot),
      .size = kVirtioMmioStride,
      .irq = VirtioSlotIrq(slot),
  };
}

}  // namespace prism::virt_map
