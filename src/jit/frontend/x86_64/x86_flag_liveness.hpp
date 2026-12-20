#pragma once

// =============================================================================
// jit/frontend/x86_64/x86_flag_liveness.hpp — Intra-TB x86_64 Flag Liveness
// =============================================================================
//
// Lightweight backward 6-bit liveness analysis over pre-decoded x86_64
// instructions within a single Translation Block (`CF`, `PF`, `AF`, `ZF`, `SF`,
// `OF`).
//
// Core trap-exactness invariant:
//   Any instruction that may fault (`#PF`, `#GP`, `#SS`, `#DE`, `#UD`, `#NM`,
//   `#MF`, `#AC`), exit the TB, invoke a state-observing helper, or perform an
//   implicit/explicit memory access sets `is_barrier = true`. A barrier forces
//   `live = X86FlagMask::kAllArith` (`0x3F`) immediately before it so every
//   trap handler frame and every TB exit observes bit-exact architectural
//   `RFLAGS`.
//
// Dataflow equation (single backward pass, initialized to `kAllArith` at block
// exit):
//   live_after[i] = live
//   live = eff.is_barrier ? kAllArith : ((live & ~eff.def_mask) | eff.use_mask)
// =============================================================================

#include <cstdint>
#include <span>
#include <vector>

#include "jit/frontend/x86_64/x86_decoder.hpp"

namespace prism {

// 6-bit mask of x86_64 arithmetic condition flags in `RFLAGS`.
namespace X86FlagMask {
inline constexpr uint8_t kCf = 1U << 0;
inline constexpr uint8_t kPf = 1U << 1;
inline constexpr uint8_t kAf = 1U << 2;
inline constexpr uint8_t kZf = 1U << 3;
inline constexpr uint8_t kSf = 1U << 4;
inline constexpr uint8_t kOf = 1U << 5;
inline constexpr uint8_t kAllArith = 0x3FU;
}  // namespace X86FlagMask

// Summarized arithmetic-flag dataflow effect of one decoded x86_64 instruction.
struct X86InsnFlagEffect {
  uint8_t use_mask = 0U;    // Arithmetic flags read by the instruction.
  uint8_t def_mask = 0U;    // Arithmetic flags unconditionally overwritten.
  bool is_barrier = false;  // True iff instruction may fault, exit TB, or read/sync full RFLAGS.
};

// Returns the exact subset of `X86FlagMask` bits read by x86 condition code
// `cc & 0x0F` (`O/NO`, `B/AE`, `E/NE`, `BE/A`, `S/NS`, `P/NP`, `L/GE`, `LE/G`).
uint8_t X86CondFlagMask(uint8_t cc) noexcept;

// Classifies the arithmetic-flag use/def/barrier effect of `insn` strictly in
// accordance with Prism's x86_64 translator semantics.
X86InsnFlagEffect ClassifyX86InsnFlags(const X86DecodedInsn& insn) noexcept;

// Computes `live_after_out[i]` = 6-bit `X86FlagMask` live immediately AFTER
// `insns[i]` executes, assuming all 6 arithmetic flags are live at TB exit.
void ComputeX86BlockFlagLiveness(std::span<const X86DecodedInsn> insns,
                                 std::vector<uint8_t>& live_after_out);

}  // namespace prism
