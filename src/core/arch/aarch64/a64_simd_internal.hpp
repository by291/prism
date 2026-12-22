#pragma once

// =============================================================================
// core/arch/aarch64/a64_simd_internal.hpp — Shared AArch64 FP & ASIMD Internals
// =============================================================================
//
// Internal utilities shared by `a64_simd_fp.cpp` and `a64_simd_int.cpp`:
//   - `VReg` 128-bit little-endian vector view (`vreg_lo` / `vreg_hi`).
//   - Lane mask, saturating integer arithmetic, VFP/AdvSIMD immediate
//     expansion, scalar zero-extending writers, and undefined-encoding trap.
//   - Internal group dispatch (`ExecA64FpGroup`, `ExecA64SimdGroup`) and
//     vector FP sub-dispatch declarations implemented in `a64_simd_fp.cpp`.
// =============================================================================

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>

#include "core/arch/aarch64/a64_simd_helpers.hpp"
#include "core/arch/aarch64/a64_trap.hpp"

namespace prism::a64_simd_detail {

// -----------------------------------------------------------------------------
// 128-Bit Vector Register View & Shared Arithmetic/Immediate Helpers
// -----------------------------------------------------------------------------

// 128-bit little-endian vector register view (`lo` = `vreg_lo[r]`, `hi` = `vreg_hi[r]`).
struct VReg {
  std::array<uint8_t, 16> b{};

  static VReg Load(const CpuState* cpu, uint8_t reg) noexcept {
    VReg v{};
    std::memcpy(v.b.data(), &cpu->vreg_lo[reg], 8U);
    std::memcpy(v.b.data() + 8U, &cpu->vreg_hi[reg], 8U);
    return v;
  }

  void Store(CpuState* cpu, uint8_t reg) const noexcept {
    std::memcpy(&cpu->vreg_lo[reg], b.data(), 8U);
    std::memcpy(&cpu->vreg_hi[reg], b.data() + 8U, 8U);
  }

  void ClearHi64() noexcept { std::memset(b.data() + 8U, 0, 8U); }

  uint64_t GetU(unsigned esize, unsigned lane) const noexcept {
    const size_t off = static_cast<size_t>(lane) * esize;
    uint64_t val = 0ULL;
    std::memcpy(&val, b.data() + off, esize);
    return val;
  }

  int64_t GetS(unsigned esize, unsigned lane) const noexcept {
    const uint64_t u = GetU(esize, lane);
    switch (esize) {
      case 1U:
        return static_cast<int8_t>(u);
      case 2U:
        return static_cast<int16_t>(u);
      case 4U:
        return static_cast<int32_t>(u);
      default:
        return static_cast<int64_t>(u);
    }
  }

  void SetU(unsigned esize, unsigned lane, uint64_t val) noexcept {
    const size_t off = static_cast<size_t>(lane) * esize;
    std::memcpy(b.data() + off, &val, esize);
  }
};

constexpr uint64_t LaneMask(unsigned esize) noexcept {
  return (esize == 8U) ? ~uint64_t{0} : ((uint64_t{1} << (esize * 8U)) - 1ULL);
}

inline int64_t SatSigned(int64_t val, unsigned esize, bool& sat) noexcept {
  const int64_t max_v = (esize == 8U) ? INT64_MAX : ((int64_t{1} << (esize * 8U - 1U)) - 1);
  const int64_t min_v = (esize == 8U) ? INT64_MIN : -(int64_t{1} << (esize * 8U - 1U));
  if (val > max_v) {
    sat = true;
    return max_v;
  }
  if (val < min_v) {
    sat = true;
    return min_v;
  }
  return val;
}

inline uint64_t SatUnsigned(uint64_t val, unsigned esize, bool& sat) noexcept {
  const uint64_t max_v = LaneMask(esize);
  if (val > max_v) {
    sat = true;
    return max_v;
  }
  return val;
}

inline int64_t SatAddSigned(int64_t a, int64_t b, unsigned esize, bool& sat) noexcept {
  if (esize < 8U) {
    return SatSigned(a + b, esize, sat);
  }
  const uint64_t ua = static_cast<uint64_t>(a);
  const uint64_t ub = static_cast<uint64_t>(b);
  const uint64_t sum = ua + ub;
  if ((((~(ua ^ ub)) & (ua ^ sum)) >> 63) != 0ULL) {
    sat = true;
    return (a < 0) ? INT64_MIN : INT64_MAX;
  }
  return static_cast<int64_t>(sum);
}

inline int64_t SatSubSigned(int64_t a, int64_t b, unsigned esize, bool& sat) noexcept {
  if (esize < 8U) {
    return SatSigned(a - b, esize, sat);
  }
  const uint64_t ua = static_cast<uint64_t>(a);
  const uint64_t ub = static_cast<uint64_t>(b);
  const uint64_t diff = ua - ub;
  if ((((ua ^ ub) & (ua ^ diff)) >> 63) != 0ULL) {
    sat = true;
    return (a < 0) ? INT64_MIN : INT64_MAX;
  }
  return static_cast<int64_t>(diff);
}

inline uint64_t SatAddUnsigned(uint64_t a, uint64_t b, unsigned esize, bool& sat) noexcept {
  if (esize < 8U) {
    return SatUnsigned(a + b, esize, sat);
  }
  const uint64_t sum = a + b;
  if (sum < a) {
    sat = true;
    return UINT64_MAX;
  }
  return sum;
}

inline uint64_t SatSubUnsigned(uint64_t a, uint64_t b, unsigned /*esize*/, bool& sat) noexcept {
  if (a < b) {
    sat = true;
    return 0ULL;
  }
  return a - b;
}

// Expands ARMv8 8-bit `VFPExpandImm` encoding (`a:b:c:d:e:f:g:h`) into `f32`/`f64`.
inline uint32_t VfpExpandImm32(uint8_t imm8) noexcept {
  const uint32_t sign = static_cast<uint32_t>(imm8 >> 7) << 31;
  const uint32_t b = (imm8 >> 6) & 1U;
  const uint32_t exp = ((b ^ 1U) << 7) | (b ? 0x7CU : 0x00U) | ((imm8 >> 4) & 3U);
  const uint32_t frac = static_cast<uint32_t>(imm8 & 0xFU) << 19;
  return sign | (exp << 23) | frac;
}

inline uint64_t VfpExpandImm64(uint8_t imm8) noexcept {
  const uint64_t sign = static_cast<uint64_t>(imm8 >> 7) << 63;
  const uint64_t b = (imm8 >> 6) & 1U;
  const uint64_t exp = ((b ^ 1U) << 10) | (b ? 0x3FCULL : 0ULL) | ((imm8 >> 4) & 3U);
  const uint64_t frac = static_cast<uint64_t>(imm8 & 0xFU) << 48;
  return sign | (exp << 52) | frac;
}

// Decodes ARMv8 AdvSIMD modified immediate (`AdvSIMDExpandImm(op, cmode, abcdefgh)`).
inline uint64_t ExpandSimdModImm(uint8_t op, uint8_t cmode, uint8_t imm8) noexcept {
  const uint64_t i8 = imm8;
  switch (cmode >> 1) {
    case 0U:    // 32-bit `imm8`
      return (i8 << 32) | i8;
    case 1U:    // 32-bit `imm8 << 8`
      return ((i8 << 8) << 32) | (i8 << 8);
    case 2U:    // 32-bit `imm8 << 16`
      return ((i8 << 16) << 32) | (i8 << 16);
    case 3U:    // 32-bit `imm8 << 24`
      return ((i8 << 24) << 32) | (i8 << 24);
    case 4U:    // 16-bit `imm8`
      return (i8 << 48) | (i8 << 32) | (i8 << 16) | i8;
    case 5U:    // 16-bit `imm8 << 8`
      return ((i8 << 8) << 48) | ((i8 << 8) << 32) | ((i8 << 8) << 16) | (i8 << 8);
    case 6U: {  // 32-bit `MSL` (`(imm8 << 8) | 0xFF` or `(imm8 << 16) | 0xFFFF`)
      const uint64_t v = ((cmode & 1U) == 0U) ? ((i8 << 8) | 0xFFULL) : ((i8 << 16) | 0xFFFFULL);
      return (v << 32) | v;
    }
    case 7U: {
      if ((cmode & 1U) == 0U && op == 0U) {
        // 8-bit `MOVI`
        return i8 * 0x0101'0101'0101'0101ULL;
      }
      if ((cmode & 1U) == 0U && op == 1U) {
        // 64-bit byte-mask `MOVI`
        uint64_t out = 0ULL;
        for (unsigned bit = 0; bit < 8U; ++bit) {
          if (((imm8 >> bit) & 1U) != 0U) {
            out |= (0xFFULL << (bit * 8U));
          }
        }
        return out;
      }
      if ((cmode & 1U) == 1U && op == 0U) {
        // 32-bit `FMOV` imm
        const uint64_t f32 = VfpExpandImm32(imm8);
        return (f32 << 32) | f32;
      }
      // 64-bit `FMOV` imm (`cmode == 0xF && op == 1`).
      return VfpExpandImm64(imm8);
    }
    default:
      return 0ULL;
  }
}

inline void WriteScalarF32(CpuState* cpu, uint8_t rd, uint32_t val) noexcept {
  cpu->vreg_lo[rd] = static_cast<uint64_t>(val);
  cpu->vreg_hi[rd] = 0ULL;
}

inline void WriteScalarF64(CpuState* cpu, uint8_t rd, uint64_t val) noexcept {
  cpu->vreg_lo[rd] = val;
  cpu->vreg_hi[rd] = 0ULL;
}

inline void WriteScalarF16(CpuState* cpu, uint8_t rd, uint16_t val) noexcept {
  cpu->vreg_lo[rd] = static_cast<uint64_t>(val);
  cpu->vreg_hi[rd] = 0ULL;
}

inline void TrapUnknownFpSimd(CpuState* cpu, uint64_t pc, uint64_t insns) noexcept {
  cpu->trap_pending = true;
  cpu->pending_trap = MakeA64SyncTrap(A64Ec::UNKNOWN, 0U);
  cpu->pc = pc;
  cpu->instret += insns;
  cpu->exec_budget = 0;
}

// -----------------------------------------------------------------------------
// Internal Dispatch Declarations
// -----------------------------------------------------------------------------

// Implemented in `a64_simd_fp.cpp`.
void ExecA64FpGroup(CpuState* cpu, A64FpGroup group, uint32_t insn, uint64_t pc,
                    uint64_t insns) noexcept;
void ExecSimdThreeSameFp(CpuState* cpu, const VReg& vn, const VReg& vm, const VReg& vd, uint8_t rd,
                         bool is_scalar, bool q, bool u, unsigned size, uint8_t opcode) noexcept;
void ExecSimdTwoRegMiscFp(CpuState* cpu, const VReg& vn, uint8_t rd, bool is_scalar, bool q, bool u,
                          unsigned size, uint8_t opcode, uint64_t pc, uint64_t insns) noexcept;
void ExecSimdAcrossLanesFp(CpuState* cpu, const VReg& vn, uint8_t rd, uint8_t opcode) noexcept;
void ExecSimdShiftImmFp(CpuState* cpu, const VReg& vn, uint8_t rd, unsigned esize, unsigned lanes,
                        bool u, uint8_t opcode, uint8_t fbits) noexcept;
void ExecSimdIndexedElemFp(CpuState* cpu, const VReg& vn, const VReg& vm, const VReg& vd,
                           uint8_t rd, bool is_scalar, bool q, bool u, unsigned esize, unsigned idx,
                           uint8_t opcode) noexcept;

// Implemented in `a64_simd_int.cpp`.
void ExecA64SimdGroup(CpuState* cpu, A64SimdGroup group, uint32_t insn, uint64_t pc,
                      uint64_t insns) noexcept;

}  // namespace prism::a64_simd_detail
