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

#include <cstdint>
#include <memory>

#include "core/status.hpp"
#include "core/types.hpp"
#include "host/virt/hypervisor.hpp"
#include "machine/platform_board.hpp"

namespace prism {

class PlatformIrqController;

// Returns the declarative descriptor for `(arch, kind)`, or `nullptr` if the
// pair is not a supported board topology.
const BoardDescriptor* FindBoardDescriptor(GuestArch arch, BoardKind kind) noexcept;

// Returns the default SMP CPU count for `(arch, kind)` when `--smp` is omitted
// (`1` for `virt`, `2` for heterogeneous RISC-V `sifive_u`).
uint32_t DefaultCpuCountForBoard(GuestArch arch, BoardKind kind) noexcept;

// Validates architecture, board topology, ISA string, and feature compatibility
// on `cfg` before any host I/O backend is initialized.
Status ValidateBoardConfig(const MachineConfig& cfg);

// Instantiates the concrete `PlatformBoard` selected by `(cfg.arch, cfg.kind)`.
Result<std::unique_ptr<PlatformBoard>> CreateBoard(const PlatformBoardConfig& cfg);

// Builds the board-specific in-kernel GIC layout (`GICD`, `GICR`, and either
// GICv2m on HVF or GICv3 ITS on Linux KVM) from `caps` and `num_cpus` without
// leaking concrete board address maps into arch-neutral `machine.cpp`.
Result<HypervisorIrqChipConfig> BuildHypervisorIrqChipConfig(GuestArch arch, BoardKind kind,
                                                             const HypervisorCapabilities& caps,
                                                             uint32_t num_cpus);

// Validates that the board's DRAM and high-memory PCIe MMIO64 apertures fit
// strictly within the host hypervisor's configured `ipa_bits` address space.
Status ValidateHypervisorIpaBounds(GuestArch arch, BoardKind kind, size_t ram_mb,
                                   uint32_t ipa_bits);

// Creates a `PlatformIrqController` forwarding peripheral SPIs and GICv2m MSIs
// into `vm`'s in-kernel GIC without exposing `hw/intc/*` to `machine.cpp`.
std::shared_ptr<PlatformIrqController> CreateHypervisorIrqController(
    HypervisorVm& vm, const HypervisorIrqChipConfig& cfg);

}  // namespace prism
