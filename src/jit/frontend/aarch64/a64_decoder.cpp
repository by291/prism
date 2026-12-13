// =============================================================================
// jit/frontend/aarch64/a64_decoder.cpp — Declarative A64 Decoder & BitMasks
// =============================================================================

#include "jit/frontend/aarch64/a64_decoder.hpp"

#include <bit>
#include <cstdint>

namespace prism {

namespace {

// Replicates the low `esize` bits of `pattern` across all 64 bits.
constexpr uint64_t ReplicatePattern(uint64_t pattern, unsigned esize) noexcept {
  uint64_t out = pattern;
  for (unsigned shift = esize; shift < 64U; shift <<= 1U) {
    out |= (out << shift);
  }
  return out;
}

// Right-rotates an `esize`-bit value (`esize` in {2, 4, 8, 16, 32, 64}) by `r`.
constexpr uint64_t RorWidth(uint64_t val, unsigned r, unsigned esize) noexcept {
  const unsigned s = r & (esize - 1U);
  if (s == 0U) {
    return val;
  }
  const uint64_t mask = (esize == 64U) ? ~0ULL : ((uint64_t{1} << esize) - 1ULL);
  const uint64_t v = val & mask;
  return ((v >> s) | (v << (esize - s))) & mask;
}

}  // namespace

DecodedA64Insn DecodeA64(uint32_t insn) noexcept {
  DecodedA64Insn out{};
  out.raw = insn;
  out.rd = static_cast<uint8_t>(insn & 0x1FU);
  out.rn = static_cast<uint8_t>((insn >> 5) & 0x1FU);
  out.ra = static_cast<uint8_t>((insn >> 10) & 0x1FU);
  out.rm = static_cast<uint8_t>((insn >> 16) & 0x1FU);
  out.sf = ((insn >> 31) & 1U) != 0U;

  const unsigned op0 = (insn >> 25) & 0xFU;
  for (const A64DecodeEntry& entry : kA64DecodeBuckets[op0]) {
    if ((insn & entry.mask) != entry.value) {
      continue;
    }
    if (entry.excl_mask != 0U && (insn & entry.excl_mask) == entry.excl_val) {
      continue;
    }
    out.opcode = entry.opcode;
    out.group = entry.group;
    return out;
  }

  out.opcode = A64Opcode::ILLEGAL;
  out.group = A64Group::ILLEGAL;
  return out;
}

std::optional<A64BitMaskResult> DecodeA64BitMasks(bool n, uint8_t imms, uint8_t immr,
                                                  bool immediate, bool is_64) noexcept {
  if (!is_64 && n) {
    return std::nullopt;
  }

  // `len = HighestSetBit(immN : NOT(imms))` over the 7-bit concatenation.
  const uint32_t combined =
      (static_cast<uint32_t>(n ? 1U : 0U) << 6) | (static_cast<uint32_t>(~imms) & 0x3FU);
  if (combined == 0U) {
    return std::nullopt;
  }
  const unsigned len = 31U - static_cast<unsigned>(std::countl_zero(combined));
  if (len < 1U) {
    return std::nullopt;
  }

  const unsigned esize = 1U << len;
  const uint8_t levels = static_cast<uint8_t>(esize - 1U);

  // For logical immediates, an all-ones `imms & levels` pattern is reserved.
  if (immediate && (imms & levels) == levels) {
    return std::nullopt;
  }

  const unsigned s = imms & levels;
  const unsigned r = immr & levels;
  const unsigned diff = (s - r) & levels;

  const unsigned d = diff & levels;
  const uint64_t welem = (s + 1U == 64U) ? ~0ULL : ((uint64_t{1} << (s + 1U)) - 1ULL);
  const uint64_t telem = (d + 1U == 64U) ? ~0ULL : ((uint64_t{1} << (d + 1U)) - 1ULL);

  uint64_t wmask = ReplicatePattern(RorWidth(welem, r, esize), esize);
  uint64_t tmask = ReplicatePattern(telem, esize);
  if (!is_64) {
    wmask &= 0xFFFF'FFFFULL;
    tmask &= 0xFFFF'FFFFULL;
  }
  return A64BitMaskResult{wmask, tmask};
}

}  // namespace prism
