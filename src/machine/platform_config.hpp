#pragma once

// =============================================================================
// machine/platform_config.hpp — Board-Agnostic Platform Limits & Mode Enumerations
// =============================================================================
//
// Centralizes emulator-wide architectural limits and CLI/machine configuration
// enums shared across all layers without pulling in any board-specific
// physical memory map (`virt_map.hpp` or `sifive_u_map.hpp`) or arch headers:
//   - `kDefaultRiscv64Isa`:      Canonical default RV64 ISA profile string.
//   - `BoardKind`:               Target hardware platform (`VIRT`, `SIFIVE_U`, `Q35`).
//   - `DefaultBoardKindForArch`: Per-arch default board when `-M` is omitted.
//   - `DefaultIsaForArch`:       Per-arch default `--isa` profile when omitted.
//   - `VirtioTransportMode`:     VirtIO bus transport (`PCI`, `MMIO`).
//   - `AiaMode`:                 Interrupt controller mode (`NONE`, `APLIC`, `APLIC_IMSIC`).
// =============================================================================

#include <cstdint>
#include <optional>
#include <string_view>

#include "core/types.hpp"

namespace prism {

// Canonical default RISC-V RV64 ISA profile string used when `--isa` is omitted.
inline constexpr std::string_view kDefaultRiscv64Isa =
    "rv64gc_zba_zbb_zbc_zbs_zicond_zicboz_zicbom_zicntr_sstc_svnapot_svpbmt";

// Target emulated hardware platform (`--machine` / `-M`).
enum class BoardKind : uint8_t {
  VIRT = 0,      // QEMU `virt` generic VirtIO/PCIe platform (RV64 / AArch64 default).
  SIFIVE_U = 1,  // SiFive HiFive Unleashed (FU540) heterogeneous SoC.
  Q35 = 2,       // Intel Q35/ICH9 PCIe platform (x86_64 default).
};

// VirtIO transport bus selection (`--virtio-transport pci|mmio`).
enum class VirtioTransportMode : uint8_t {
  PCI = 0,
  MMIO = 1,
};

// RISC-V Advanced Interrupt Architecture (AIA) platform interrupt controller
// mode (`--aia none|aplic|aplic-imsic`).
enum class AiaMode : uint8_t {
  NONE = 0,         // Traditional SiFive PLIC.
  APLIC = 1,        // Dual-domain M/S APLIC in Direct Delivery mode.
  APLIC_IMSIC = 2,  // Dual-domain M/S APLIC (MSI mode) + per-hart M/S IMSIC + MSI-X.
};

// Canonical CLI name for `kind`.
constexpr std::string_view BoardKindName(BoardKind kind) noexcept {
  switch (kind) {
    case BoardKind::VIRT:
      return "virt";
    case BoardKind::SIFIVE_U:
      return "sifive_u";
    case BoardKind::Q35:
      return "q35";
  }
  return "virt";
}

// Parses a canonical `--machine` argument (`"virt"`, `"sifive_u"`, or `"q35"`).
constexpr std::optional<BoardKind> ParseBoardKind(std::string_view name) noexcept {
  if (name == "virt") {
    return BoardKind::VIRT;
  }
  if (name == "sifive_u") {
    return BoardKind::SIFIVE_U;
  }
  if (name == "q35") {
    return BoardKind::Q35;
  }
  return std::nullopt;
}

// Returns the default board topology for `arch` when `-M,--machine` is omitted.
constexpr BoardKind DefaultBoardKindForArch(GuestArch arch) noexcept {
  return (arch == GuestArch::X86_64) ? BoardKind::Q35 : BoardKind::VIRT;
}

// Returns the default `--isa` profile string for `arch` when `--isa` is omitted.
constexpr std::string_view DefaultIsaForArch(GuestArch arch) noexcept {
  return (arch == GuestArch::RISCV64) ? kDefaultRiscv64Isa : std::string_view{};
}

}  // namespace prism
