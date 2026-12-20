#pragma once

// =============================================================================
// core/arch/x86_64/x86_flags.hpp — x86_64 Lazy RFLAGS Evaluation Engine
// =============================================================================
//
// Evaluates deferred x86_64 arithmetic condition codes stored in the four
// `CpuState::arch_u64` hot slots (`kCcOp`, `kCcDst`, `kCcSrc`, `kCcSrc2`):
//   - `ComputeX86CcFlags`: computes the 6-bit mask `CF|PF|AF|ZF|SF|OF` for any
//     `X86CcOp` tag using a 256-entry even-parity lookup table.
//       * `ADD`/`SUB`: `dst` is result, `src` is original lhs (`a`), `src2` is rhs.
//       * `LOGIC`: `dst` is result; clears `CF`, `OF`, and `AF`.
//       * `INC`/`DEC`: `dst` is result, `src2 & kX86RflagsCf` preserves prior `CF`.
//       * `ADC`/`SBB`: `dst` is result, `src` is original lhs (`a`), `src2 & 1` is carry/borrow-in.
//       * `SHL`/`SHR`/`SAR`: `dst` is shifted result, `src` is pre-shift value,
//         `src2` is shift count (masked to 63 for 64-bit, 31 for 8/16/32-bit;
//         callers must not overwrite `kCcOp` when the masked shift count is 0).
//   - `ReadMaterializedRflags`: side-effect-free read for GDB/condition evaluation.
//   - `MaterializeRflags`: commits computed CC bits into `X86Rflags(cpu)`, forces
//     reserved bit 1 = 1, clears reserved bits, and resets `kCcOp = EFLAGS`.
//   - `EvaluateX86Cond`: evaluates Intel SDM condition codes `0..15` (`O`..`G`).
// =============================================================================

#include <cstdint>

#include "core/arch/x86_64/x86_defs.hpp"
#include "core/cpu/cpu_state.hpp"

namespace prism {

// Computes the 6-bit architectural arithmetic flag mask (`CF|PF|AF|ZF|SF|OF`)
// from a lazy condition-code operation tag and its saved operand triple.
uint64_t ComputeX86CcFlags(X86CcOp op, uint64_t dst, uint64_t src, uint64_t src2) noexcept;

// Returns the full materialized `RFLAGS` value without modifying `cpu`.
uint64_t ReadMaterializedRflags(const CpuState& cpu) noexcept;

// Commits lazy condition-code flags into `X86Rflags(cpu)`, enforces reserved
// bits (bit 1 = 1, undefined bits = 0), sets `X86CcOpSlot(cpu) = EFLAGS`, and
// returns the materialized value.
uint64_t MaterializeRflags(CpuState& cpu) noexcept;

// Evaluates x86 condition code `cc` (`0..15`: `O, NO, B, AE, E, NE, BE, A,
// S, NS, P, NP, L, GE, LE, G`) against `cpu`'s live (possibly lazy) flags.
bool EvaluateX86Cond(uint8_t cc, const CpuState& cpu) noexcept;

}  // namespace prism
