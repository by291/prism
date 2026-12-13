#pragma once

// =============================================================================
// jit/frontend/aarch64/a64_decoder.hpp — Declarative A64 Instruction Decoder
// =============================================================================
//
// Decodes 32-bit AArch64 (A64) instruction words using the build-time generated
// 16-bucket `op0 = insn[28:25]` dispatch table (`a64_decode_table_gen.hpp`) and
// provides ARMv8-A `DecodeBitMasks(N, imms, immr, is_64)` for logical immediate
// and bitfield (`SBFM`/`BFM`/`UBFM`) instructions.
// =============================================================================

#include <cstdint>
#include <optional>

#include "jit/frontend/aarch64/a64_decode_table_gen.hpp"
#include "jit/frontend/aarch64/a64_opcodes_gen.hpp"

namespace prism {

// Result of ARMv8-A `DecodeBitMasks(immN, imms, immr, immediate)`.
struct A64BitMaskResult {
  uint64_t wmask = 0ULL;  // Rotated bitmask (used directly by logical immediates)
  uint64_t tmask = 0ULL;  // Unrotated element mask (used by bitfield ops)
};

// Decoded 32-bit A64 instruction with common operand fields pre-extracted.
struct DecodedA64Insn {
  uint32_t raw = 0U;
  A64Opcode opcode = A64Opcode::ILLEGAL;
  A64Group group = A64Group::ILLEGAL;

  uint8_t rd = 0U;  // bits [4:0] (also Rt)
  uint8_t rn = 0U;  // bits [9:5]
  uint8_t rm = 0U;  // bits [20:16] (also Rs)
  uint8_t ra = 0U;  // bits [14:10] (also Rt2)
  bool sf = false;  // bit 31 (64-bit operation width on DP/branch insns)
};

// Decodes a 32-bit A64 instruction word via O(1) `op0` bucket lookup.
DecodedA64Insn DecodeA64(uint32_t insn) noexcept;

// Exact ARMv8-A `DecodeBitMasks(immN, imms, immr, immediate, is_64)`.
// Returns `std::nullopt` for reserved encodings (such as `is_64 == false && n`,
// `len < 1`, or `immediate && (imms & mask) == mask`).
std::optional<A64BitMaskResult> DecodeA64BitMasks(bool n, uint8_t imms, uint8_t immr,
                                                  bool immediate, bool is_64) noexcept;

}  // namespace prism
