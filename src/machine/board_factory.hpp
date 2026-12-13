#pragma once

// =============================================================================
// machine/board_factory.hpp — Board Validation & Polymorphic Instantiation
// =============================================================================
//
// Centralizes board-specific CLI/configuration validation (`ValidateBoardConfig`)
// and factory construction (`CreateBoard`) so `Machine::Create()` never branches
// on concrete board types and rejects invalid board/option combinations BEFORE
// allocating any host sockets, VNC servers, or audio streams.
// =============================================================================

#include <memory>

#include "core/status.hpp"
#include "machine/platform_board.hpp"

namespace prism {

struct MachineConfig;

// Returns the default SMP hart count for `kind` when `--smp` is omitted
// (`1` for `virt`, `2` for heterogeneous `sifive_u`).
uint32_t DefaultHartCountForBoard(BoardKind kind) noexcept;

// Validates board-specific constraints on `cfg` (hart count bounds, AIA support,
// and VirtIO-only flags such as `--disk`, `--net`, `--vnc`, `--share`, `--audio`,
// `--console virtio`, and explicit `--virtio-transport`) before any host backend
// is initialized.
Status ValidateBoardConfig(const MachineConfig& cfg);

// Instantiates the concrete `PlatformBoard` selected by `cfg.kind`.
Result<std::unique_ptr<PlatformBoard>> CreateBoard(const PlatformBoardConfig& cfg);

}  // namespace prism
