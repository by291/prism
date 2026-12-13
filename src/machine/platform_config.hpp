#pragma once

// =============================================================================
// machine/platform_config.hpp — Board-Agnostic Platform Limits & Mode Enumerations
// =============================================================================
//
// Centralizes emulator-wide architectural limits and CLI/machine configuration
// enums shared across all layers (Layer 0..5) without pulling in any
// board-specific physical memory map (`virt_map.hpp` or `sifive_u_map.hpp`):
//   - `kMaxHarts`:           Hard upper bound on simultaneous SMP harts (`8`,
//                            bounded by `AddressSpace::kMaxHartBits = 31`).
//   - `BoardKind`:           Target hardware platform (`VIRT`, `SIFIVE_U`).
//   - `VirtioTransportMode`: VirtIO bus transport (`PCI`, `MMIO`).
//   - `AiaMode`:             Interrupt controller mode (`NONE`, `APLIC`, `APLIC_IMSIC`).
// =============================================================================

#include <cstdint>
#include <optional>
#include <string_view>

#include "core/arch/riscv/aia_interface.hpp"
#include "core/types.hpp"

namespace prism {

// Target emulated RISC-V hardware platform (`--machine` / `-M`).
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
