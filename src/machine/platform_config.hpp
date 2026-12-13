#pragma once

// =============================================================================
// machine/platform_config.hpp — Board-Agnostic Platform Limits & Mode Enumerations
// =============================================================================
//
// Centralizes emulator-wide architectural limits and CLI/machine configuration
// enums shared across all layers without pulling in any board-specific
// physical memory map (`virt_map.hpp` or `sifive_u_map.hpp`) or arch headers:
//   - `kDefaultRiscv64Isa`:  Canonical default RV64 ISA profile string.
//   - `BoardKind`:           Target hardware platform (`VIRT`, `SIFIVE_U`).
//   - `VirtioTransportMode`: VirtIO bus transport (`PCI`, `MMIO`).
//   - `AiaMode`:             Interrupt controller mode (`NONE`, `APLIC`, `APLIC_IMSIC`).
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
  VIRT = 0,      // QEMU `virt` generic VirtIO/PCIe platform (default).
  SIFIVE_U = 1,  // SiFive HiFive Unleashed (FU540) heterogeneous SoC.
};

// VirtIO transport bus selection (`--virtio-transport pci|mmio`).
enum class VirtioTransportMode : uint8_t {
  PCI = 0,
  MMIO = 1,
};

// Canonical CLI name for `kind`.
constexpr std::string_view BoardKindName(BoardKind kind) noexcept {
  switch (kind) {
    case BoardKind::VIRT:
      return "virt";
    case BoardKind::SIFIVE_U:
      return "sifive_u";
  }
  return "virt";
}

// Parses a canonical `--machine` argument (`"virt"` or `"sifive_u"`).
constexpr std::optional<BoardKind> ParseBoardKind(std::string_view name) noexcept {
  if (name == "virt") {
    return BoardKind::VIRT;
  }
  if (name == "sifive_u") {
    return BoardKind::SIFIVE_U;
  }
  return std::nullopt;
}

}  // namespace prism
