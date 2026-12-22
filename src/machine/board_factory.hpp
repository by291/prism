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

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string_view>

#include "core/status.hpp"
#include "core/types.hpp"
#include "host/virt/hypervisor.hpp"
#include "machine/platform_board.hpp"

namespace prism {

struct MachineConfig;
class PlatformIrqController;

// Factory function constructing a concrete `PlatformBoard`.
using CreateBoardFn = Result<std::unique_ptr<PlatformBoard>> (*)(const PlatformBoardConfig&);

// Declarative capability record describing a supported `(GuestArch, BoardKind)`
// target. Drives `DefaultCpuCountForBoard()`, `ValidateBoardConfig()`, and
// `CreateBoard()` from a single authoritative table.
struct BoardDescriptor {
  GuestArch arch = GuestArch::RISCV64;
  BoardKind kind = BoardKind::VIRT;
  std::string_view name;
  uint32_t min_cpus = 1U;
  uint32_t max_cpus = kMaxCpus;
  uint32_t default_cpus = 1U;
  bool supports_pci_virtio = false;
  bool supports_mmio_virtio = false;
  bool supports_virtio_console = false;
  bool supports_virtio_gpu = false;
  bool supports_virtio_fs = false;
  bool supports_virtio_snd = false;
  bool supports_aia = false;
  bool supports_bios = false;
  bool supports_dtb = false;
  bool supports_htif = false;
  bool supports_hvf = false;
  bool supports_kvm = false;
  CreateBoardFn create_fn = nullptr;
};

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
