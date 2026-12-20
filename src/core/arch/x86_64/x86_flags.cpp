// =============================================================================
// core/arch/x86_64/x86_flags.cpp — x86_64 Lazy RFLAGS Evaluation Engine
// =============================================================================

#include "core/arch/x86_64/x86_flags.hpp"

#include <array>
#include <bit>
#include <cstdint>

namespace prism {
namespace {

// Architectural RFLAGS bits preserved by materialization (bit 1 is always forced
// to 1; reserved bits 3, 5, 15, and [63:22] are cleared).
constexpr uint64_t kX86RflagsValidMask =
    kX86RflagsArithMask | kX86RflagsReserved1 | kX86RflagsTf | kX86RflagsIf | kX86RflagsDf |
    kX86RflagsIoplMask | kX86RflagsNt | kX86RflagsRf | kX86RflagsVm | kX86RflagsAc | kX86RflagsId;

// 256-entry even-parity lookup table mapping low byte `dst & 0xFF` to
// `kX86RflagsPf` (bit 2) when the popcount is even, or `0` when odd.
consteval std::array<uint8_t, 256> BuildParityTable() noexcept {
  std::array<uint8_t, 256> table{};
  for (unsigned i = 0U; i < 256U; ++i) {
    table[i] = ((std::popcount(i) & 1) == 0) ? static_cast<uint8_t>(kX86RflagsPf) : uint8_t{0};
  }
  return table;
}

inline constexpr std::array<uint8_t, 256> kParityTable = BuildParityTable();

constexpr uint64_t WidthValueMask(unsigned bits) noexcept {
  return (bits >= 64U) ? ~uint64_t{0} : ((uint64_t{1} << bits) - 1ULL);
}

constexpr uint64_t WidthSignBit(unsigned bits) noexcept {
  return uint64_t{1} << (bits - 1U);
}

// Common `ZF`, `SF`, and `PF` derivation for a width-masked result `d`.
inline uint64_t BaseFlags(uint64_t d, uint64_t sign_bit) noexcept {
  const uint64_t zf = (d == 0ULL) ? kX86RflagsZf : 0ULL;
  const uint64_t sf = ((d & sign_bit) != 0ULL) ? kX86RflagsSf : 0ULL;
  const uint64_t pf = static_cast<uint64_t>(kParityTable[static_cast<uint8_t>(d)]);
  return zf | sf | pf;
}

// Evaluates `ADD` flags. Recovering `b = (d - a) & mask` matches `src2` when
// supplied and stays exact even if a caller omitted `src2`.
template <unsigned Bits>
uint64_t ComputeAddFlags(uint64_t dst, uint64_t src) noexcept {
  constexpr uint64_t kMask = WidthValueMask(Bits);
  constexpr uint64_t kSign = WidthSignBit(Bits);
  const uint64_t d = dst & kMask;
  const uint64_t a = src & kMask;
  const uint64_t b = (d - a) & kMask;
  const uint64_t cf = (d < a) ? kX86RflagsCf : 0ULL;
  const uint64_t af = (((a ^ b ^ d) & 0x10ULL) != 0ULL) ? kX86RflagsAf : 0ULL;
  const uint64_t of = (((~(a ^ b) & (a ^ d)) & kSign) != 0ULL) ? kX86RflagsOf : 0ULL;
  return cf | af | of | BaseFlags(d, kSign);
}

// Evaluates `SUB` / `CMP` flags with `a = src` (lhs) and `b = (a - d) & mask`.
template <unsigned Bits>
uint64_t ComputeSubFlags(uint64_t dst, uint64_t src) noexcept {
  constexpr uint64_t kMask = WidthValueMask(Bits);
  constexpr uint64_t kSign = WidthSignBit(Bits);
  const uint64_t d = dst & kMask;
  const uint64_t a = src & kMask;
  const uint64_t b = (a - d) & kMask;
  const uint64_t cf = (a < b) ? kX86RflagsCf : 0ULL;
  const uint64_t af = (((a ^ b ^ d) & 0x10ULL) != 0ULL) ? kX86RflagsAf : 0ULL;
  const uint64_t of = ((((a ^ b) & (a ^ d)) & kSign) != 0ULL) ? kX86RflagsOf : 0ULL;
  return cf | af | of | BaseFlags(d, kSign);
}

// Evaluates `AND` / `OR` / `XOR` / `TEST` flags (`CF = OF = AF = 0`).
template <unsigned Bits>
uint64_t ComputeLogicFlags(uint64_t dst) noexcept {
  constexpr uint64_t kMask = WidthValueMask(Bits);
  constexpr uint64_t kSign = WidthSignBit(Bits);
  return BaseFlags(dst & kMask, kSign);
}

// Evaluates `INC` flags while preserving the prior `CF` passed in `src2`.
template <unsigned Bits>
uint64_t ComputeIncFlags(uint64_t dst, uint64_t src2) noexcept {
  constexpr uint64_t kMask = WidthValueMask(Bits);
  constexpr uint64_t kSign = WidthSignBit(Bits);
  const uint64_t d = dst & kMask;
  const uint64_t cf = src2 & kX86RflagsCf;
  const uint64_t af = ((d & 0x0FULL) == 0ULL) ? kX86RflagsAf : 0ULL;
  const uint64_t of = (d == kSign) ? kX86RflagsOf : 0ULL;
  return cf | af | of | BaseFlags(d, kSign);
}

// Evaluates `DEC` flags while preserving the prior `CF` passed in `src2`.
template <unsigned Bits>
uint64_t ComputeDecFlags(uint64_t dst, uint64_t src2) noexcept {
  constexpr uint64_t kMask = WidthValueMask(Bits);
  constexpr uint64_t kSign = WidthSignBit(Bits);
  const uint64_t d = dst & kMask;
  const uint64_t cf = src2 & kX86RflagsCf;
  const uint64_t af = ((d & 0x0FULL) == 0x0FULL) ? kX86RflagsAf : 0ULL;
  const uint64_t of = (d == (kSign - 1ULL)) ? kX86RflagsOf : 0ULL;
  return cf | af | of | BaseFlags(d, kSign);
}

// Evaluates `ADC` flags (`d = a + b + cin`), avoiding wraparound when `a = MAX`
// and `cin = 1` by testing `(d < a) || (cin && d == a)`.
template <unsigned Bits>
uint64_t ComputeAdcFlags(uint64_t dst, uint64_t src, uint64_t src2) noexcept {
  constexpr uint64_t kMask = WidthValueMask(Bits);
  constexpr uint64_t kSign = WidthSignBit(Bits);
  const uint64_t d = dst & kMask;
  const uint64_t a = src & kMask;
  const uint64_t cin = src2 & 1ULL;
  const uint64_t b = (d - a - cin) & kMask;
  const bool carry = (d < a) || ((cin != 0ULL) && (d == a));
  const uint64_t cf = carry ? kX86RflagsCf : 0ULL;
  // Carry-out from bit 3 satisfies `c4 = a4 ^ b4 ^ d4` for both `cin = 0` and `cin = 1`.
  const uint64_t af = (((a ^ b ^ d) & 0x10ULL) != 0ULL) ? kX86RflagsAf : 0ULL;
  const uint64_t of = (((~(a ^ b) & (a ^ d)) & kSign) != 0ULL) ? kX86RflagsOf : 0ULL;
  return cf | af | of | BaseFlags(d, kSign);
}

// Evaluates `SBB` flags (`d = a - b - cin`), avoiding wraparound when `b = MAX`
// and `cin = 1` by testing `(a < b) || (cin && a == b)`.
template <unsigned Bits>
uint64_t ComputeSbbFlags(uint64_t dst, uint64_t src, uint64_t src2) noexcept {
  constexpr uint64_t kMask = WidthValueMask(Bits);
  constexpr uint64_t kSign = WidthSignBit(Bits);
  const uint64_t d = dst & kMask;
  const uint64_t a = src & kMask;
  const uint64_t cin = src2 & 1ULL;
  const uint64_t b = (a - d - cin) & kMask;
  const bool borrow = (a < b) || ((cin != 0ULL) && (a == b));
  const uint64_t cf = borrow ? kX86RflagsCf : 0ULL;
  const uint64_t af = (((a ^ b ^ d) & 0x10ULL) != 0ULL) ? kX86RflagsAf : 0ULL;
  const uint64_t of = ((((a ^ b) & (a ^ d)) & kSign) != 0ULL) ? kX86RflagsOf : 0ULL;
  return cf | af | of | BaseFlags(d, kSign);
}

// Evaluates `SHL` flags (`src` = pre-shift value, `src2` = shift count).
template <unsigned Bits>
uint64_t ComputeShlFlags(uint64_t dst, uint64_t src, uint64_t src2) noexcept {
  constexpr uint64_t kMask = WidthValueMask(Bits);
  constexpr uint64_t kSign = WidthSignBit(Bits);
  constexpr uint64_t kCountMask = (Bits == 64U) ? 63ULL : 31ULL;
  const uint64_t d = dst & kMask;
  const uint64_t a = src & kMask;
  const uint64_t count = src2 & kCountMask;
  uint64_t cf = 0ULL;
  uint64_t of = 0ULL;
  if (count > 0ULL && count <= Bits) {
    cf = ((a >> (Bits - count)) & 1ULL) != 0ULL ? kX86RflagsCf : 0ULL;
    if (count == 1ULL) {
      const bool msb = (d & kSign) != 0ULL;
      of = (msb != (cf != 0ULL)) ? kX86RflagsOf : 0ULL;
    }
  }
  return cf | of | BaseFlags(d, kSign);
}

// Evaluates `SHR` flags (`src` = pre-shift value, `src2` = shift count).
template <unsigned Bits>
uint64_t ComputeShrFlags(uint64_t dst, uint64_t src, uint64_t src2) noexcept {
  constexpr uint64_t kMask = WidthValueMask(Bits);
  constexpr uint64_t kSign = WidthSignBit(Bits);
  constexpr uint64_t kCountMask = (Bits == 64U) ? 63ULL : 31ULL;
  const uint64_t d = dst & kMask;
  const uint64_t a = src & kMask;
  const uint64_t count = src2 & kCountMask;
  uint64_t cf = 0ULL;
  uint64_t of = 0ULL;
  if (count > 0ULL && count <= Bits) {
    cf = ((a >> (count - 1ULL)) & 1ULL) != 0ULL ? kX86RflagsCf : 0ULL;
    if (count == 1ULL) {
      of = ((a & kSign) != 0ULL) ? kX86RflagsOf : 0ULL;
    }
  }
  return cf | of | BaseFlags(d, kSign);
}

// Evaluates `SAR` flags (`src` = pre-shift value, `src2` = shift count; `OF = 0`
// for `count == 1`, and `CF` saturates to the sign bit when `count > Bits`).
template <unsigned Bits>
uint64_t ComputeSarFlags(uint64_t dst, uint64_t src, uint64_t src2) noexcept {
  constexpr uint64_t kMask = WidthValueMask(Bits);
  constexpr uint64_t kSign = WidthSignBit(Bits);
  constexpr uint64_t kCountMask = (Bits == 64U) ? 63ULL : 31ULL;
  const uint64_t d = dst & kMask;
  const uint64_t a = src & kMask;
  const uint64_t count = src2 & kCountMask;
  uint64_t cf = 0ULL;
  if (count > 0ULL) {
    const bool carry =
        (count <= Bits) ? (((a >> (count - 1ULL)) & 1ULL) != 0ULL) : ((a & kSign) != 0ULL);
    cf = carry ? kX86RflagsCf : 0ULL;
  }
  return cf | BaseFlags(d, kSign);
}

}  // namespace

uint64_t ComputeX86CcFlags(X86CcOp op, uint64_t dst, uint64_t src, uint64_t src2) noexcept {
  switch (op) {
    case X86CcOp::EFLAGS:
      return dst & kX86RflagsArithMask;

    case X86CcOp::ADD8:
      return ComputeAddFlags<8U>(dst, src);
    case X86CcOp::ADD16:
      return ComputeAddFlags<16U>(dst, src);
    case X86CcOp::ADD32:
      return ComputeAddFlags<32U>(dst, src);
    case X86CcOp::ADD64:
      return ComputeAddFlags<64U>(dst, src);

    case X86CcOp::SUB8:
      return ComputeSubFlags<8U>(dst, src);
    case X86CcOp::SUB16:
      return ComputeSubFlags<16U>(dst, src);
    case X86CcOp::SUB32:
      return ComputeSubFlags<32U>(dst, src);
    case X86CcOp::SUB64:
      return ComputeSubFlags<64U>(dst, src);

    case X86CcOp::LOGIC8:
      return ComputeLogicFlags<8U>(dst);
    case X86CcOp::LOGIC16:
      return ComputeLogicFlags<16U>(dst);
    case X86CcOp::LOGIC32:
      return ComputeLogicFlags<32U>(dst);
    case X86CcOp::LOGIC64:
      return ComputeLogicFlags<64U>(dst);

    case X86CcOp::INC8:
      return ComputeIncFlags<8U>(dst, src2);
    case X86CcOp::INC16:
      return ComputeIncFlags<16U>(dst, src2);
    case X86CcOp::INC32:
      return ComputeIncFlags<32U>(dst, src2);
    case X86CcOp::INC64:
      return ComputeIncFlags<64U>(dst, src2);

    case X86CcOp::DEC8:
      return ComputeDecFlags<8U>(dst, src2);
    case X86CcOp::DEC16:
      return ComputeDecFlags<16U>(dst, src2);
    case X86CcOp::DEC32:
      return ComputeDecFlags<32U>(dst, src2);
    case X86CcOp::DEC64:
      return ComputeDecFlags<64U>(dst, src2);

    case X86CcOp::SHL8:
      return ComputeShlFlags<8U>(dst, src, src2);
    case X86CcOp::SHL16:
      return ComputeShlFlags<16U>(dst, src, src2);
    case X86CcOp::SHL32:
      return ComputeShlFlags<32U>(dst, src, src2);
    case X86CcOp::SHL64:
      return ComputeShlFlags<64U>(dst, src, src2);

    case X86CcOp::SHR8:
      return ComputeShrFlags<8U>(dst, src, src2);
    case X86CcOp::SHR16:
      return ComputeShrFlags<16U>(dst, src, src2);
    case X86CcOp::SHR32:
      return ComputeShrFlags<32U>(dst, src, src2);
    case X86CcOp::SHR64:
      return ComputeShrFlags<64U>(dst, src, src2);

    case X86CcOp::SAR8:
      return ComputeSarFlags<8U>(dst, src, src2);
    case X86CcOp::SAR16:
      return ComputeSarFlags<16U>(dst, src, src2);
    case X86CcOp::SAR32:
      return ComputeSarFlags<32U>(dst, src, src2);
    case X86CcOp::SAR64:
      return ComputeSarFlags<64U>(dst, src, src2);

    case X86CcOp::ADC32:
      return ComputeAdcFlags<32U>(dst, src, src2);
    case X86CcOp::ADC64:
      return ComputeAdcFlags<64U>(dst, src, src2);

    case X86CcOp::SBB32:
      return ComputeSbbFlags<32U>(dst, src, src2);
    case X86CcOp::SBB64:
      return ComputeSbbFlags<64U>(dst, src, src2);
  }

  return 0ULL;
}

uint64_t ReadMaterializedRflags(const CpuState& cpu) noexcept {
  const auto op = static_cast<X86CcOp>(X86CcOpSlot(cpu));
  uint64_t flags = X86Rflags(cpu);
  if (op != X86CcOp::EFLAGS) {
    const uint64_t cc = ComputeX86CcFlags(op, X86CcDst(cpu), X86CcSrc(cpu), X86CcSrc2(cpu));
    flags = (flags & ~kX86RflagsArithMask) | cc;
  }
  return (flags & kX86RflagsValidMask) | kX86RflagsReserved1;
}

uint64_t MaterializeRflags(CpuState& cpu) noexcept {
  const uint64_t flags = ReadMaterializedRflags(cpu);
  X86Rflags(cpu) = flags;
  X86CcOpSlot(cpu) = static_cast<uint64_t>(X86CcOp::EFLAGS);
  return flags;
}

bool EvaluateX86Cond(uint8_t cc, const CpuState& cpu) noexcept {
  const uint64_t flags = ReadMaterializedRflags(cpu);
  const bool cf = (flags & kX86RflagsCf) != 0ULL;
  const bool pf = (flags & kX86RflagsPf) != 0ULL;
  const bool zf = (flags & kX86RflagsZf) != 0ULL;
  const bool sf = (flags & kX86RflagsSf) != 0ULL;
  const bool of = (flags & kX86RflagsOf) != 0ULL;

  bool result = false;
  switch (cc & 0x0EU) {
    case 0x0U:  // O / NO
      result = of;
      break;
    case 0x2U:  // B / AE
      result = cf;
      break;
    case 0x4U:  // E / NE
      result = zf;
      break;
    case 0x6U:  // BE / A
      result = cf || zf;
      break;
    case 0x8U:  // S / NS
      result = sf;
      break;
    case 0xAU:  // P / NP
      result = pf;
      break;
    case 0xCU:  // L / GE
      result = (sf != of);
      break;
    case 0xEU:  // LE / G
      result = zf || (sf != of);
      break;
    default:
      break;
  }

  return ((cc & 1U) != 0U) ? !result : result;
}

}  // namespace prism
