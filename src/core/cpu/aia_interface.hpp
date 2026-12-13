#pragma once

// =============================================================================
// core/cpu/aia_interface.hpp — Layer 0 Abstract IMSIC CSR Target Contract
// =============================================================================
//
// Decouples Layer 0 `CsrBank` (`Smaia` / `Ssaia` indirect CSRs `miselect`/
// `mireg`/`mtopei` and `siselect`/`sireg`/`stopei`) from the concrete Layer 2
// `Imsic` MMIO interrupt-file implementation (`src/devices/imsic.{hpp,cpp}`).
//
// ARCHITECTURAL INVARIANTS (RISC-V AIA Spec v1.0 §3.7–§3.8):
//   - On RV64, legal IMSIC indirect selectors in `0x70..0xFF` are `0x70`
//     (`eidelivery`), `0x72` (`eithreshold`), and even `0x80..0xBE` (`eip*`) /
//     `0xC0..0xFE` (`eie*`). Odd `eip`/`eie` selectors and reserved `0x71`,
//     `0x73..0x7F` are rejected (`IsValidSelector() == false` ->
//     `IllegalInstruction`).
//   - Even `eip`/`eie` selectors beyond the implemented `num_ids` range are
//     valid and behave as read-only zero (ignoring writes), never trapping.
//   - `ClaimTopei()` atomically returns and clears the highest-priority
//     deliverable external interrupt identity `(eiid << 16) | eiid` under one
//     lock acquisition so concurrent SMP MSIs are never lost between read and
//     clear during `csrrw rd, stopei, x0`.
//   - `MeipPending()` and `SeipPending()` are lock-free `acquire` loads
//     queried live inside `CsrBank::EffectiveMip()` so `mip`/`sip`/`mtopi`/
//     `stopi` remain instantaneously coherent within a JIT slice.
// =============================================================================

#include <cstdint>

namespace prism {

// RISC-V Advanced Interrupt Architecture (AIA) platform interrupt controller
// mode (`--aia none|aplic|aplic-imsic`). Kept in `core` alongside
// `ImsicCsrTarget` because it is a pure RISC-V architectural mode shared across
// interrupt controllers, boards, FDT generation, and CLI configuration.
enum class AiaMode : uint8_t {
  NONE = 0,         // Traditional SiFive PLIC.
  APLIC = 1,        // Dual-domain M/S APLIC in Direct Delivery mode.
  APLIC_IMSIC = 2,  // Dual-domain M/S APLIC (MSI mode) + per-hart M/S IMSIC + MSI-X.
};

// Per-hart IMSIC CSR bridge consumed by `CsrBank` and implemented by `Imsic`.
class ImsicCsrTarget {
 public:
  virtual ~ImsicCsrTarget() = default;

  // Returns `true` iff `isel` (`0x70..0xFF`) is a legal RV64 IMSIC indirect selector.
  virtual bool IsValidSelector(uint32_t isel) const noexcept = 0;

  // Reads a validated IMSIC indirect register (`0x70..0xFF`) from this hart's
  // M-mode (`is_machine == true`) or S-mode (`is_machine == false`) file.
  virtual uint64_t ReadIndirect(bool is_machine, uint32_t isel) const = 0;

  // Writes a validated IMSIC indirect register (`0x70..0xFF`) on this hart's
  // M-mode or S-mode interrupt file.
  virtual void WriteIndirect(bool is_machine, uint32_t isel, uint64_t val) = 0;

  // Non-destructive peek of `mtopei` / `stopei`: `(eiid << 16) | eiid`, or `0`.
  virtual uint64_t ReadTopei(bool is_machine) const = 0;

  // Atomic read-and-clear of `mtopei` / `stopei`: returns `(eiid << 16) | eiid`
  // and clears `eip[eiid]` in one atomic step, or returns `0` if none pending.
  virtual uint64_t ClaimTopei(bool is_machine) = 0;

  // Lock-free external interrupt pending flags for this hart's M-file and S-file.
  virtual bool MeipPending() const noexcept = 0;
  virtual bool SeipPending() const noexcept = 0;
};

}  // namespace prism
