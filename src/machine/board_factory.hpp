#pragma once

// =============================================================================
// machine/board_factory.hpp — Multi-Arch Board Validation & Instantiation
// =============================================================================
//
// Centralizes `(GuestArch, BoardKind)` validation (`ValidateBoardConfig`) and
// polymorphic board construction (`CreateBoard`) so `Machine::Create()` stays
// strictly arch- and board-agnostic and rejects invalid combinations BEFORE
// allocating any host sockets, VNC servers, or audio streams.
// =============================================================================

#include <memory>

#include "core/status.hpp"
#include "core/types.hpp"
#include "machine/platform_board.hpp"

namespace prism {

struct MachineConfig;

// Returns the default SMP CPU count for `(arch, kind)` when `--smp` is omitted
// (`1` for `virt`, `2` for heterogeneous RISC-V `sifive_u`).
uint32_t DefaultCpuCountForBoard(GuestArch arch, BoardKind kind) noexcept;

// Validates architecture, board topology, ISA string, and feature compatibility
// on `cfg` before any host I/O backend is initialized.
Status ValidateBoardConfig(const MachineConfig& cfg);

// Instantiates the concrete `PlatformBoard` selected by `(cfg.arch, cfg.kind)`.
Result<std::unique_ptr<PlatformBoard>> CreateBoard(const PlatformBoardConfig& cfg);

}  // namespace prism
