#pragma once

// =============================================================================
// core/arch/x86_64/x86_simd_internal.hpp — Shared x86_64 SIMD/x87 Internals
// =============================================================================
//
// Internal utilities shared by `x86_simd_fp.cpp`, `x86_simd_int.cpp`, and
// `x86_simd_sse4.cpp`:
//   - Environment lookup, trap/watchpoint exit helpers, canonical/16B-aligned
//     checked memory transfers, and arithmetic `RFLAGS` commit.
//   - `Vec128` lane container, XMM accessors, byte loader, and saturating
//     integer helpers.
//   - `EvalPcmpStr(...)` declaration (implemented in `x86_simd_sse4.cpp`).
// =============================================================================

#include <cstddef>
#include <cstdint>
#include <cstring>

#include "core/arch/x86_64/x86_defs.hpp"
#include "core/arch/x86_64/x86_flags.hpp"
#include "core/arch/x86_64/x86_runtime_helpers.hpp"
#include "core/arch/x86_64/x86_sysregs.hpp"
#include "core/endian.hpp"

namespace prism::x86_simd_detail {

// -----------------------------------------------------------------------------
// Shared Environment, Fault & Little-Endian Byte Utilities
// -----------------------------------------------------------------------------

inline X86RuntimeEnv* EnvOf(CpuState* cpu) noexcept {
  return (cpu != nullptr) ? static_cast<X86RuntimeEnv*>(cpu->machine_ptr) : nullptr;
}

inline void RecordTrapOrWatchExit(CpuState* cpu, uint64_t pc, uint64_t insns) noexcept {
  cpu->pc = pc;
  cpu->instret += insns;
  cpu->exec_budget = 0;
}

inline void RaiseAndExit(CpuState* cpu, const TrapCause& trap, uint64_t pc,
                         uint64_t insns) noexcept {
  cpu->trap_pending = true;
  cpu->pending_trap = trap;
  RecordTrapOrWatchExit(cpu, pc, insns);
}

inline bool CheckCanonicalAndAlign(CpuState* cpu, uint64_t vaddr, bool align16, bool is_ss_seg,
                                   uint64_t pc, uint64_t insns) noexcept {
  if (!IsCanonicalX86Addr(vaddr)) {
    const X86Exception vec = is_ss_seg ? X86Exception::SS : X86Exception::GP;
    RaiseAndExit(cpu, MakeX86Exception(vec, true, 0U), pc, insns);
    return false;
  }
  if (align16 && (vaddr & 0xFULL) != 0ULL) {
    RaiseAndExit(cpu, MakeX86Exception(X86Exception::GP, true, 0U), pc, insns);
    return false;
  }
  return true;
}

inline bool LoadMemChecked(CpuState* cpu, X86RuntimeEnv* env, uint64_t vaddr, uint8_t* dst,
                           size_t len, bool align16, bool is_ss_seg, uint64_t pc,
                           uint64_t insns) noexcept {
  if (!CheckCanonicalAndAlign(cpu, vaddr, align16, is_ss_seg, pc, insns)) {
    return false;
  }
  if (!env->mmu->LoadBytes(*cpu, *env->sysregs, vaddr, dst, len, is_ss_seg, &env->gdb_watch_info)) {
    RecordTrapOrWatchExit(cpu, pc, insns);
    return false;
  }
  return true;
}

inline bool StoreMemChecked(CpuState* cpu, X86RuntimeEnv* env, uint64_t vaddr, const uint8_t* src,
                            size_t len, bool align16, bool is_ss_seg, uint64_t pc,
                            uint64_t insns) noexcept {
  if (!CheckCanonicalAndAlign(cpu, vaddr, align16, is_ss_seg, pc, insns)) {
    return false;
  }
  if (!env->mmu->StoreBytes(*cpu, *env->sysregs, vaddr, src, len, is_ss_seg,
                            &env->gdb_watch_info)) {
    RecordTrapOrWatchExit(cpu, pc, insns);
    return false;
  }
  return true;
}

inline void SetArithRflags(CpuState& cpu, uint64_t arith_bits) noexcept {
  const uint64_t cur = ReadMaterializedRflags(cpu) & ~kX86RflagsArithMask;
  X86Rflags(cpu) = (cur | (arith_bits & kX86RflagsArithMask)) | kX86RflagsReserved1;
  X86CcOpSlot(cpu) = static_cast<uint64_t>(X86CcOp::EFLAGS);
}

// -----------------------------------------------------------------------------
// 128-Bit Lane Container (`Vec128`) & Saturation Helpers
// -----------------------------------------------------------------------------

struct Vec128 {
  uint64_t lo = 0ULL;
  uint64_t hi = 0ULL;

  uint8_t GetU8(size_t i) const noexcept {
    const uint64_t word = (i < 8U) ? lo : hi;
    return static_cast<uint8_t>((word >> ((i & 7U) * 8U)) & 0xFFULL);
  }
  void SetU8(size_t i, uint8_t v) noexcept {
    uint64_t& word = (i < 8U) ? lo : hi;
    const unsigned shift = static_cast<unsigned>((i & 7U) * 8U);
    word = (word & ~(0xFFULL << shift)) | (static_cast<uint64_t>(v) << shift);
  }
  int8_t GetS8(size_t i) const noexcept { return static_cast<int8_t>(GetU8(i)); }
  void SetS8(size_t i, int8_t v) noexcept { SetU8(i, static_cast<uint8_t>(v)); }

  uint16_t GetU16(size_t i) const noexcept {
    const uint64_t word = (i < 4U) ? lo : hi;
    return static_cast<uint16_t>((word >> ((i & 3U) * 16U)) & 0xFFFFULL);
  }
  void SetU16(size_t i, uint16_t v) noexcept {
    uint64_t& word = (i < 4U) ? lo : hi;
    const unsigned shift = static_cast<unsigned>((i & 3U) * 16U);
    word = (word & ~(0xFFFFULL << shift)) | (static_cast<uint64_t>(v) << shift);
  }
  int16_t GetS16(size_t i) const noexcept { return static_cast<int16_t>(GetU16(i)); }
  void SetS16(size_t i, int16_t v) noexcept { SetU16(i, static_cast<uint16_t>(v)); }

  uint32_t GetU32(size_t i) const noexcept {
    const uint64_t word = (i < 2U) ? lo : hi;
    return static_cast<uint32_t>((word >> ((i & 1U) * 32U)) & 0xFFFF'FFFFULL);
  }
  void SetU32(size_t i, uint32_t v) noexcept {
    uint64_t& word = (i < 2U) ? lo : hi;
    const unsigned shift = static_cast<unsigned>((i & 1U) * 32U);
    word = (word & ~(0xFFFF'FFFFULL << shift)) | (static_cast<uint64_t>(v) << shift);
  }
  int32_t GetS32(size_t i) const noexcept { return static_cast<int32_t>(GetU32(i)); }
  void SetS32(size_t i, int32_t v) noexcept { SetU32(i, static_cast<uint32_t>(v)); }

  uint64_t GetU64(size_t i) const noexcept { return (i == 0U) ? lo : hi; }
  void SetU64(size_t i, uint64_t v) noexcept {
    if (i == 0U) {
      lo = v;
    } else {
      hi = v;
    }
  }
  int64_t GetS64(size_t i) const noexcept { return static_cast<int64_t>(GetU64(i)); }
  void SetS64(size_t i, int64_t v) noexcept { SetU64(i, static_cast<uint64_t>(v)); }
};

inline Vec128 ReadXmm(const CpuState& cpu, uint8_t reg) noexcept {
  return Vec128{cpu.vreg_lo[reg & 15U], cpu.vreg_hi[reg & 15U]};
}

inline void WriteXmm(CpuState& cpu, uint8_t reg, Vec128 v) noexcept {
  cpu.vreg_lo[reg & 15U] = v.lo;
  cpu.vreg_hi[reg & 15U] = v.hi;
}

inline Vec128 VecFromBytes(const uint8_t* p, size_t len) noexcept {
  Vec128 v{};
  if (len >= 8U) {
    v.lo = LoadLe64(p);
    if (len >= 16U) {
      v.hi = LoadLe64(p + 8);
    }
  } else {
    uint64_t tmp = 0ULL;
    std::memcpy(&tmp, p, len);
    v.lo = tmp;
  }
  return v;
}

constexpr int8_t SatS8(int32_t v) noexcept {
  if (v > 127) {
    return 127;
  }
  if (v < -128) {
    return -128;
  }
  return static_cast<int8_t>(v);
}

constexpr uint8_t SatU8(int32_t v) noexcept {
  if (v > 255) {
    return 255U;
  }
  if (v < 0) {
    return 0U;
  }
  return static_cast<uint8_t>(v);
}

constexpr int16_t SatS16(int32_t v) noexcept {
  if (v > 32767) {
    return 32767;
  }
  if (v < -32768) {
    return -32768;
  }
  return static_cast<int16_t>(v);
}

constexpr uint16_t SatU16(int32_t v) noexcept {
  if (v > 65535) {
    return 65535U;
  }
  if (v < 0) {
    return 0U;
  }
  return static_cast<uint16_t>(v);
}

constexpr uint32_t AbsDiffU8(uint8_t a, uint8_t b) noexcept {
  return (a >= b) ? static_cast<uint32_t>(a - b) : static_cast<uint32_t>(b - a);
}

// SSE4.2 `PCMPESTRM` / `PCMPESTRI` / `PCMPISTRM` / `PCMPISTRI` evaluator
// (defined in `x86_simd_sse4.cpp`, called by `x86_simd_int.cpp`).
void EvalPcmpStr(CpuState& cpu, const Vec128& a, const Vec128& b, uint8_t imm8, bool is_explicit,
                 bool is_mask_out, bool is_64_gpr) noexcept;

}  // namespace prism::x86_simd_detail
