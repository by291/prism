// =============================================================================
// core/arch/x86_64/x86_simd_helpers.cpp — x86_64 MMX, SSE-SSE4.2 & x87 Helpers
// =============================================================================
//
// Implements the C-ABI runtime helpers declared in `x86_simd_helpers.hpp`:
//   - `HelperX86LoadXmm` / `HelperX86StoreXmm`: precise canonical/16B-aligned
//     XMM and MMX memory transfers.
//   - `HelperX86SseFpExec`: scalar/packed SSE..SSE4.1 floating-point execution,
//     dot products, rounding, compares, conversions (incl. MMX), and `#XM`/`#UD`.
//   - `HelperX86SimdIntExec`: shared 64-bit MMX / 128-bit SSE2..SSE4.2 integer
//     ALU, saturating ops, multiplies, shifts, shuffles, blends, extensions,
//     insert/extract, `PTEST`, `MASKMOV*`, and SSE4.2 `PCMP{E,I}STR{I,M}`.
//   - `HelperX86X87Exec`: `FWAIT`, `EMMS`, and all `D8..DF` x87 operations with
//     deferred `#MF` checking and pre-mutation fault safety.
//   - `HelperX86FxsaveFxrstor`: exact 512-byte 32/64-bit `FXSAVE`/`FXRSTOR` and
//     `LDMXCSR`/`STMXCSR`.
//   - `HelperX86Crc32` / `HelperX86Clts`.
// =============================================================================

#include "core/arch/x86_64/x86_simd_helpers.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <cstring>
#include <limits>

#include "core/arch/x86_64/x86_defs.hpp"
#include "core/arch/x86_64/x86_flags.hpp"
#include "core/arch/x86_64/x86_fp_helpers.hpp"
#include "core/arch/x86_64/x86_runtime_helpers.hpp"
#include "core/arch/x86_64/x86_sysregs.hpp"
#include "core/cpu/softfp.hpp"
#include "core/cpu/softfp_f80.hpp"

namespace prism {
namespace {

constexpr size_t kRax = static_cast<size_t>(X86Gpr::RAX);
constexpr size_t kRcx = static_cast<size_t>(X86Gpr::RCX);
constexpr size_t kRdx = static_cast<size_t>(X86Gpr::RDX);

// -----------------------------------------------------------------------------
// Shared Environment, Fault & Little-Endian Byte Utilities
// -----------------------------------------------------------------------------

X86RuntimeEnv* EnvOf(CpuState* cpu) noexcept {
  return (cpu != nullptr) ? static_cast<X86RuntimeEnv*>(cpu->machine_ptr) : nullptr;
}

void RecordTrapOrWatchExit(CpuState* cpu, uint64_t pc, uint64_t insns) noexcept {
  cpu->pc = pc;
  cpu->instret += insns;
  cpu->exec_budget = 0;
}

void RaiseAndExit(CpuState* cpu, const TrapCause& trap, uint64_t pc, uint64_t insns) noexcept {
  cpu->trap_pending = true;
  cpu->pending_trap = trap;
  RecordTrapOrWatchExit(cpu, pc, insns);
}

bool CheckCanonicalAndAlign(CpuState* cpu, uint64_t vaddr, bool align16, bool is_ss_seg,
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

bool LoadMemChecked(CpuState* cpu, X86RuntimeEnv* env, uint64_t vaddr, uint8_t* dst, size_t len,
                    bool align16, bool is_ss_seg, uint64_t pc, uint64_t insns) noexcept {
  if (!CheckCanonicalAndAlign(cpu, vaddr, align16, is_ss_seg, pc, insns)) {
    return false;
  }
  if (!env->mmu->LoadBytes(*cpu, *env->sysregs, vaddr, dst, len, is_ss_seg, &env->gdb_watch_info)) {
    RecordTrapOrWatchExit(cpu, pc, insns);
    return false;
  }
  return true;
}

bool StoreMemChecked(CpuState* cpu, X86RuntimeEnv* env, uint64_t vaddr, const uint8_t* src,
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

uint16_t ReadLe16(const uint8_t* p) noexcept {
  uint16_t v = 0U;
  std::memcpy(&v, p, sizeof(v));
  return v;
}

uint32_t ReadLe32(const uint8_t* p) noexcept {
  uint32_t v = 0U;
  std::memcpy(&v, p, sizeof(v));
  return v;
}

uint64_t ReadLe64(const uint8_t* p) noexcept {
  uint64_t v = 0ULL;
  std::memcpy(&v, p, sizeof(v));
  return v;
}

void WriteLe16(uint8_t* p, uint16_t v) noexcept {
  std::memcpy(p, &v, sizeof(v));
}

void WriteLe32(uint8_t* p, uint32_t v) noexcept {
  std::memcpy(p, &v, sizeof(v));
}

void WriteLe64(uint8_t* p, uint64_t v) noexcept {
  std::memcpy(p, &v, sizeof(v));
}

void SetArithRflags(CpuState& cpu, uint64_t arith_bits) noexcept {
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

Vec128 ReadXmm(const CpuState& cpu, uint8_t reg) noexcept {
  return Vec128{cpu.fpr[reg & 15U], cpu.vreg_hi[reg & 15U]};
}

void WriteXmm(CpuState& cpu, uint8_t reg, Vec128 v) noexcept {
  cpu.fpr[reg & 15U] = v.lo;
  cpu.vreg_hi[reg & 15U] = v.hi;
}

Vec128 VecFromBytes(const uint8_t* p, size_t len) noexcept {
  Vec128 v{};
  if (len >= 8U) {
    v.lo = ReadLe64(p);
    if (len >= 16U) {
      v.hi = ReadLe64(p + 8);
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

// -----------------------------------------------------------------------------
// SSE / SSE2 / SSE3 / SSE4.1 Floating-Point Execution Helpers
// -----------------------------------------------------------------------------

// Returns the memory operand size and whether 16-byte alignment is required for
// `HelperX86SseFpExec`.
void SseFpMemInfo(X86SseFpOp op, bool is_64_gpr, size_t& len_out, bool& align16_out) noexcept {
  switch (op) {
    case X86SseFpOp::ADD_SS:
    case X86SseFpOp::SUB_SS:
    case X86SseFpOp::MUL_SS:
    case X86SseFpOp::DIV_SS:
    case X86SseFpOp::MIN_SS:
    case X86SseFpOp::MAX_SS:
    case X86SseFpOp::SQRT_SS:
    case X86SseFpOp::RCP_SS:
    case X86SseFpOp::RSQRT_SS:
    case X86SseFpOp::ROUND_SS:
    case X86SseFpOp::CMP_SS:
    case X86SseFpOp::COMISS:
    case X86SseFpOp::UCOMISS:
    case X86SseFpOp::CVTSS2SD:
    case X86SseFpOp::CVTSS2SI:
    case X86SseFpOp::CVTTSS2SI:
      len_out = 4U;
      align16_out = false;
      return;

    case X86SseFpOp::ADD_SD:
    case X86SseFpOp::SUB_SD:
    case X86SseFpOp::MUL_SD:
    case X86SseFpOp::DIV_SD:
    case X86SseFpOp::MIN_SD:
    case X86SseFpOp::MAX_SD:
    case X86SseFpOp::SQRT_SD:
    case X86SseFpOp::ROUND_SD:
    case X86SseFpOp::CMP_SD:
    case X86SseFpOp::COMISD:
    case X86SseFpOp::UCOMISD:
    case X86SseFpOp::CVTSD2SS:
    case X86SseFpOp::CVTSD2SI:
    case X86SseFpOp::CVTTSD2SI:
    case X86SseFpOp::CVTPS2PD:
    case X86SseFpOp::CVTDQ2PD:
    case X86SseFpOp::CVTPI2PS:
    case X86SseFpOp::CVTPI2PD:
    case X86SseFpOp::CVTPS2PI:
    case X86SseFpOp::CVTTPS2PI:
    case X86SseFpOp::MOVDDUP:
      len_out = 8U;
      align16_out = false;
      return;

    case X86SseFpOp::CVTSI2SS:
    case X86SseFpOp::CVTSI2SD:
      len_out = is_64_gpr ? 8U : 4U;
      align16_out = false;
      return;

    default:
      len_out = 16U;
      align16_out = true;
      return;
  }
}

void RaiseXmOrUd(CpuState* cpu, X86RuntimeEnv* env, uint64_t pc, uint64_t insns) noexcept {
  const X86Exception vec =
      ((env->sysregs->Cr4() & kX86Cr4Osxmmexcpt) != 0ULL) ? X86Exception::XM : X86Exception::UD;
  RaiseAndExit(cpu, MakeX86Exception(vec), pc, insns);
}

// -----------------------------------------------------------------------------
// SIMD Integer Memory Operand Sizing (`HelperX86SimdIntExec`)
// -----------------------------------------------------------------------------

void SimdIntMemInfo(X86SimdIntOp op, bool is_mmx, size_t& len_out, bool& align16_out) noexcept {
  switch (op) {
    case X86SimdIntOp::PMOVSXBW:
    case X86SimdIntOp::PMOVZXBW:
    case X86SimdIntOp::PMOVSXWD:
    case X86SimdIntOp::PMOVZXWD:
    case X86SimdIntOp::PMOVSXDQ:
    case X86SimdIntOp::PMOVZXDQ:
    case X86SimdIntOp::PINSRQ:
    case X86SimdIntOp::PEXTRQ:
      len_out = 8U;
      align16_out = false;
      return;

    case X86SimdIntOp::PMOVSXBD:
    case X86SimdIntOp::PMOVZXBD:
    case X86SimdIntOp::PMOVSXWQ:
    case X86SimdIntOp::PMOVZXWQ:
    case X86SimdIntOp::PINSRD:
    case X86SimdIntOp::PEXTRD:
    case X86SimdIntOp::INSERTPS:
    case X86SimdIntOp::EXTRACTPS:
      len_out = 4U;
      align16_out = false;
      return;

    case X86SimdIntOp::PMOVSXBQ:
    case X86SimdIntOp::PMOVZXBQ:
    case X86SimdIntOp::PINSRW:
    case X86SimdIntOp::PEXTRW:
      len_out = 2U;
      align16_out = false;
      return;

    case X86SimdIntOp::PINSRB:
    case X86SimdIntOp::PEXTRB:
      len_out = 1U;
      align16_out = false;
      return;

    // Intel SDM Vol. 2B: SSE4.2 packed string comparisons explicitly allow
    // unaligned 128-bit memory operands without raising `#GP(0)` (e.g., GCC
    // `libcpp` `search_line_sse42` executes `pcmpestri $0, (%rdi), %xmm0` on
    // unaligned source buffers prior to 16-byte loop alignment).
    case X86SimdIntOp::PCMPESTRM:
    case X86SimdIntOp::PCMPESTRI:
    case X86SimdIntOp::PCMPISTRM:
    case X86SimdIntOp::PCMPISTRI:
      len_out = 16U;
      align16_out = false;
      return;

    default:
      len_out = is_mmx ? 8U : 16U;
      align16_out = !is_mmx;
      return;
  }
}

// -----------------------------------------------------------------------------
// SSE4.2 `PCMPESTRM` / `PCMPESTRI` / `PCMPISTRM` / `PCMPISTRI` Engine
// -----------------------------------------------------------------------------

int32_t ExtractStrElem(const Vec128& v, size_t idx, bool word_elem, bool signed_elem) noexcept {
  if (word_elem) {
    return signed_elem ? static_cast<int32_t>(v.GetS16(idx)) : static_cast<int32_t>(v.GetU16(idx));
  }
  return signed_elem ? static_cast<int32_t>(v.GetS8(idx)) : static_cast<int32_t>(v.GetU8(idx));
}

void ExecPcmpStr(CpuState& cpu, const Vec128& a, const Vec128& b, uint8_t imm8, bool is_explicit,
                 bool is_mask_out, bool is_64_gpr) noexcept {
  const uint8_t size_sel = static_cast<uint8_t>(imm8 & 3U);
  const bool word_elem = (size_sel == 1U) || (size_sel == 3U);
  const bool signed_elem = (size_sel == 2U) || (size_sel == 3U);
  const size_t num_elems = word_elem ? 8U : 16U;
  const uint32_t full_mask = (uint32_t{1} << num_elems) - 1U;

  std::array<int32_t, 16> a_elems{};
  std::array<int32_t, 16> b_elems{};
  std::array<bool, 16> a_valid{};
  std::array<bool, 16> b_valid{};
  for (size_t i = 0U; i < num_elems; ++i) {
    a_elems[i] = ExtractStrElem(a, i, word_elem, signed_elem);
    b_elems[i] = ExtractStrElem(b, i, word_elem, signed_elem);
  }

  bool a_has_null = false;
  bool b_has_null = false;
  if (is_explicit) {
    auto clamp_explicit_len = [num_elems](uint64_t raw, bool is64, bool& has_null) -> size_t {
      uint64_t mag = 0ULL;
      if (is64) {
        const int64_t s = static_cast<int64_t>(raw);
        mag = (s < 0) ? (uint64_t{0} - raw) : raw;
      } else {
        const uint32_t u = static_cast<uint32_t>(raw);
        const int32_t s = static_cast<int32_t>(u);
        mag = (s < 0) ? static_cast<uint64_t>(uint32_t{0} - u) : static_cast<uint64_t>(u);
      }
      has_null = (mag < num_elems);
      return static_cast<size_t>(std::min<uint64_t>(mag, num_elems));
    };
    const size_t n_a = clamp_explicit_len(cpu.gpr[kRax], is_64_gpr, a_has_null);
    const size_t n_b = clamp_explicit_len(cpu.gpr[kRdx], is_64_gpr, b_has_null);
    for (size_t i = 0U; i < num_elems; ++i) {
      a_valid[i] = (i < n_a);
      b_valid[i] = (i < n_b);
    }
  } else {
    bool a_live = true;
    bool b_live = true;
    for (size_t i = 0U; i < num_elems; ++i) {
      if (a_live && a_elems[i] == 0) {
        a_live = false;
        a_has_null = true;
      }
      if (b_live && b_elems[i] == 0) {
        b_live = false;
        b_has_null = true;
      }
      a_valid[i] = a_live;
      b_valid[i] = b_live;
    }
  }

  // Intel SDM Vol. 2B §4.1: Aggregation operation (`imm8[3:2]`).
  const uint8_t agg_mode = static_cast<uint8_t>((imm8 >> 2) & 3U);
  uint32_t int_res1 = 0U;
  uint32_t b_valid_mask = 0U;
  for (size_t i = 0U; i < num_elems; ++i) {
    if (b_valid[i]) {
      b_valid_mask |= (uint32_t{1} << i);
    }
    bool bit = false;
    switch (agg_mode) {
      case 0U: {  // Equal any.
        if (b_valid[i]) {
          for (size_t j = 0U; j < num_elems; ++j) {
            if (a_valid[j] && b_elems[i] == a_elems[j]) {
              bit = true;
              break;
            }
          }
        }
        break;
      }
      case 1U: {  // Ranges (pairs `(a[j], a[j+1])` with even `j`).
        if (b_valid[i]) {
          for (size_t j = 0U; j + 1U < num_elems; j += 2U) {
            if (a_valid[j] && a_valid[j + 1U] && b_elems[i] >= a_elems[j] &&
                b_elems[i] <= a_elems[j + 1U]) {
              bit = true;
              break;
            }
          }
        }
        break;
      }
      case 2U: {  // Equal each.
        if (!a_valid[i] && !b_valid[i]) {
          bit = true;
        } else if (a_valid[i] && b_valid[i] && a_elems[i] == b_elems[i]) {
          bit = true;
        }
        break;
      }
      case 3U: {  // Equal ordered (substring search over `k = i .. num_elems - 1`).
        bit = true;
        for (size_t j = 0U; i + j < num_elems; ++j) {
          if (!a_valid[j]) {
            continue;
          }
          if (!b_valid[i + j] || a_elems[j] != b_elems[i + j]) {
            bit = false;
            break;
          }
        }
        break;
      }
      default:
        break;
    }
    if (bit) {
      int_res1 |= (uint32_t{1} << i);
    }
  }

  // Intel SDM Vol. 2B Table 4-10: Polarity (`imm8[5:4]`).
  const uint8_t pol = static_cast<uint8_t>((imm8 >> 4) & 3U);
  uint32_t int_res2 = int_res1;
  if (pol == 1U) {
    int_res2 = (~int_res1) & full_mask;
  } else if (pol == 3U) {
    int_res2 = (int_res1 ^ b_valid_mask) & full_mask;
  }

  if (is_mask_out) {
    Vec128 out{};
    if ((imm8 & 0x40U) == 0U) {
      out.lo = static_cast<uint64_t>(int_res2);
    } else {
      for (size_t i = 0U; i < num_elems; ++i) {
        if ((int_res2 & (uint32_t{1} << i)) != 0U) {
          if (word_elem) {
            out.SetU16(i, 0xFFFFU);
          } else {
            out.SetU8(i, 0xFFU);
          }
        }
      }
    }
    WriteXmm(cpu, 0U, out);
  } else {
    uint64_t idx = num_elems;
    if (int_res2 != 0U) {
      idx = ((imm8 & 0x40U) == 0U) ? static_cast<uint64_t>(std::countr_zero(int_res2))
                                   : static_cast<uint64_t>(31 - std::countl_zero(int_res2));
    }
    cpu.gpr[kRcx] = idx;
  }

  uint64_t flags = 0ULL;
  if (int_res2 != 0U) {
    flags |= kX86RflagsCf;
  }
  if (b_has_null) {
    flags |= kX86RflagsZf;
  }
  if (a_has_null) {
    flags |= kX86RflagsSf;
  }
  if ((int_res2 & 1U) != 0U) {
    flags |= kX86RflagsOf;
  }
  SetArithRflags(cpu, flags);
}

// -----------------------------------------------------------------------------
// `x87` Helper Subroutines (Deferred `#MF`, Flag Commit & Pre-Mutation Safety)
// -----------------------------------------------------------------------------

uint16_t SoftFpFlagsToX87Fsw(uint32_t sf_flags) noexcept {
  uint16_t exc = 0U;
  if ((sf_flags & softfp::flag::kInvalid) != 0U) {
    exc |= kX86FswIe;
  }
  if ((sf_flags & softfp::flag::kInputDenormal) != 0U) {
    exc |= kX86FswDe;
  }
  if ((sf_flags & softfp::flag::kDivideByZero) != 0U) {
    exc |= kX86FswZe;
  }
  if ((sf_flags & softfp::flag::kOverflow) != 0U) {
    exc |= kX86FswOe;
  }
  if ((sf_flags & softfp::flag::kUnderflow) != 0U) {
    exc |= kX86FswUe;
  }
  if ((sf_flags & softfp::flag::kInexact) != 0U) {
    exc |= kX86FswPe;
  }
  return exc;
}

softfp::RoundMode FcwRoundMode(uint16_t fcw) noexcept {
  switch ((fcw & kX86FcwRcMask) >> kX86FcwRcShift) {
    case 0U:
      return softfp::RoundMode::TIE_EVEN;
    case 1U:
      return softfp::RoundMode::NEG_INF;
    case 2U:
      return softfp::RoundMode::POS_INF;
    case 3U:
      return softfp::RoundMode::ZERO;
    default:
      return softfp::RoundMode::TIE_EVEN;
  }
}

void CommitX87ExcFlags(X86FpuState& fpu, uint32_t sf_flags) noexcept {
  if (sf_flags != 0U) {
    fpu.fsw = static_cast<uint16_t>(fpu.fsw | SoftFpFlagsToX87Fsw(sf_flags));
    fpu.SyncEsAndBusy();
  }
}

bool HasUnmaskedX87Exc(const X86FpuState& fpu, uint32_t sf_flags) noexcept {
  const uint16_t raised = SoftFpFlagsToX87Fsw(sf_flags);
  return (raised & static_cast<uint16_t>(~fpu.fcw) & kX86FswExcMask) != 0U;
}

// Intel SDM Vol. 1 §8.7.2: unmasked precision (`PE`) still stores the rounded
// result and pops the stack (deferring `#MF` to the next waiting op); only
// unmasked `IE|DE|ZE|OE|UE` suppress the store and pop.
bool HasUnmaskedX87StoreSuppressExc(const X86FpuState& fpu, uint32_t sf_flags) noexcept {
  constexpr uint16_t kSuppressMask = kX86FswIe | kX86FswDe | kX86FswZe | kX86FswOe | kX86FswUe;
  const uint16_t raised = SoftFpFlagsToX87Fsw(sf_flags);
  return (raised & static_cast<uint16_t>(~fpu.fcw) & kSuppressMask) != 0U;
}

void RaiseX87Underflow(X86FpuState& fpu) noexcept {
  fpu.fsw = static_cast<uint16_t>((fpu.fsw & ~kX86FswC1) | kX86FswIe | kX86FswSf);
  fpu.SyncEsAndBusy();
}

bool LoadF80FromMem(const uint8_t* buf, uint8_t mem_size, softfp::Float80& out,
                    uint32_t& flags_out) noexcept {
  flags_out = 0U;
  switch (mem_size) {
    case 4U:
      out = softfp::F32ToF80(ReadLe32(buf), flags_out);
      return true;
    case 8U:
      out = softfp::F64ToF80(ReadLe64(buf), flags_out);
      return true;
    case 10U:
      out = softfp::LoadFloat80(buf);
      return true;
    default:
      return false;
  }
}

int64_t ReadSignedIntFromMem(const uint8_t* buf, uint8_t mem_size) noexcept {
  switch (mem_size) {
    case 2U:
      return static_cast<int16_t>(ReadLe16(buf));
    case 4U:
      return static_cast<int32_t>(ReadLe32(buf));
    case 8U:
      return static_cast<int64_t>(ReadLe64(buf));
    default:
      return 0;
  }
}

bool EvalX87CmovCond(uint8_t cond, uint64_t rflags) noexcept {
  const bool cf = (rflags & kX86RflagsCf) != 0ULL;
  const bool zf = (rflags & kX86RflagsZf) != 0ULL;
  const bool pf = (rflags & kX86RflagsPf) != 0ULL;
  switch (cond & 7U) {
    case 0U:  // B
      return cf;
    case 1U:  // E
      return zf;
    case 2U:  // BE
      return cf || zf;
    case 3U:  // U
      return pf;
    case 4U:  // NB
      return !cf;
    case 5U:  // NE
      return !zf;
    case 6U:  // NBE
      return !cf && !zf;
    case 7U:  // NU
      return !pf;
    default:
      return false;
  }
}

bool IsX87ControlOp(X86X87Op op) noexcept {
  switch (op) {
    case X86X87Op::FWAIT:
    case X86X87Op::EMMS:
    case X86X87Op::FNINIT:
    case X86X87Op::FLDCW:
    case X86X87Op::FNSTCW:
    case X86X87Op::FNSTSW_MEM:
    case X86X87Op::FNSTSW_AX:
    case X86X87Op::FNCLEX:
    case X86X87Op::FNSAVE:
    case X86X87Op::FRSTOR:
    case X86X87Op::FNSTENV:
    case X86X87Op::FLDENV:
      return true;
    default:
      return false;
  }
}

}  // namespace

// -----------------------------------------------------------------------------
// `HelperX86LoadXmm` / `HelperX86StoreXmm`
// -----------------------------------------------------------------------------

uint64_t HelperX86LoadXmm(CpuState* cpu, uint64_t vaddr, uint64_t packed, uint64_t pc,
                          uint64_t /*unused*/) noexcept {
  X86RuntimeEnv* env = EnvOf(cpu);
  if (env == nullptr || env->mmu == nullptr || env->sysregs == nullptr) {
    return 0ULL;
  }

  const auto op = static_cast<X86XmmMemOp>(packed & 0xFULL);
  const uint8_t reg = static_cast<uint8_t>((packed >> 4) & 0xFULL);
  const bool align16 = ((packed >> 8) & 1ULL) != 0ULL;
  const bool is_ss_seg = ((packed >> 9) & 1ULL) != 0ULL;
  const uint16_t insns = static_cast<uint16_t>((packed >> 16) & 0xFFFFULL);

  size_t len = 16U;
  switch (op) {
    case X86XmmMemOp::FULL128:
      len = 16U;
      break;
    case X86XmmMemOp::LO64_ZERO_HI:
    case X86XmmMemOp::LO64_PRESERVE_HI:
    case X86XmmMemOp::HI64_PRESERVE_LO:
    case X86XmmMemOp::MM64:
    case X86XmmMemOp::MOVDDUP_64:
      len = 8U;
      break;
    case X86XmmMemOp::LO32_ZERO_HI:
    case X86XmmMemOp::MM32:
      len = 4U;
      break;
  }

  uint8_t buf[16]{};
  if (!LoadMemChecked(cpu, env, vaddr, buf, len, align16, is_ss_seg, pc, insns)) {
    return 0ULL;
  }

  switch (op) {
    case X86XmmMemOp::FULL128:
      cpu->fpr[reg] = ReadLe64(buf);
      cpu->vreg_hi[reg] = ReadLe64(buf + 8);
      break;
    case X86XmmMemOp::LO64_ZERO_HI:
      cpu->fpr[reg] = ReadLe64(buf);
      cpu->vreg_hi[reg] = 0ULL;
      break;
    case X86XmmMemOp::LO64_PRESERVE_HI:
      cpu->fpr[reg] = ReadLe64(buf);
      break;
    case X86XmmMemOp::HI64_PRESERVE_LO:
      cpu->vreg_hi[reg] = ReadLe64(buf);
      break;
    case X86XmmMemOp::LO32_ZERO_HI:
      cpu->fpr[reg] = static_cast<uint64_t>(ReadLe32(buf));
      cpu->vreg_hi[reg] = 0ULL;
      break;
    case X86XmmMemOp::MM64:
      env->sysregs->Fpu().WriteMmx(reg, ReadLe64(buf));
      break;
    case X86XmmMemOp::MM32:
      env->sysregs->Fpu().WriteMmx(reg, static_cast<uint64_t>(ReadLe32(buf)));
      break;
    case X86XmmMemOp::MOVDDUP_64: {
      const uint64_t q = ReadLe64(buf);
      cpu->fpr[reg] = q;
      cpu->vreg_hi[reg] = q;
      break;
    }
  }
  return 0ULL;
}

uint64_t HelperX86StoreXmm(CpuState* cpu, uint64_t vaddr, uint64_t packed, uint64_t pc,
                           uint64_t /*unused*/) noexcept {
  X86RuntimeEnv* env = EnvOf(cpu);
  if (env == nullptr || env->mmu == nullptr || env->sysregs == nullptr) {
    return 0ULL;
  }

  const auto op = static_cast<X86XmmMemOp>(packed & 0xFULL);
  const uint8_t reg = static_cast<uint8_t>((packed >> 4) & 0xFULL);
  const bool align16 = ((packed >> 8) & 1ULL) != 0ULL;
  const bool is_ss_seg = ((packed >> 9) & 1ULL) != 0ULL;
  const uint16_t insns = static_cast<uint16_t>((packed >> 16) & 0xFFFFULL);

  uint8_t buf[16]{};
  size_t len = 16U;
  bool enter_mmx = false;
  switch (op) {
    case X86XmmMemOp::FULL128:
      WriteLe64(buf, cpu->fpr[reg]);
      WriteLe64(buf + 8, cpu->vreg_hi[reg]);
      len = 16U;
      break;
    case X86XmmMemOp::LO64_ZERO_HI:
    case X86XmmMemOp::LO64_PRESERVE_HI:
    case X86XmmMemOp::MOVDDUP_64:
      WriteLe64(buf, cpu->fpr[reg]);
      len = 8U;
      break;
    case X86XmmMemOp::HI64_PRESERVE_LO:
      WriteLe64(buf, cpu->vreg_hi[reg]);
      len = 8U;
      break;
    case X86XmmMemOp::LO32_ZERO_HI:
      WriteLe32(buf, static_cast<uint32_t>(cpu->fpr[reg]));
      len = 4U;
      break;
    case X86XmmMemOp::MM64:
      WriteLe64(buf, env->sysregs->Fpu().ReadMmx(reg));
      len = 8U;
      enter_mmx = true;
      break;
    case X86XmmMemOp::MM32:
      WriteLe32(buf, static_cast<uint32_t>(env->sysregs->Fpu().ReadMmx(reg)));
      len = 4U;
      enter_mmx = true;
      break;
  }

  if (!StoreMemChecked(cpu, env, vaddr, buf, len, align16, is_ss_seg, pc, insns)) {
    return 0ULL;
  }
  if (enter_mmx) {
    env->sysregs->Fpu().EnterMmx();
  }
  return 0ULL;
}

// -----------------------------------------------------------------------------
// `HelperX86SseFpExec`
// -----------------------------------------------------------------------------

uint64_t HelperX86SseFpExec(CpuState* cpu, uint64_t packed, uint64_t ea, uint64_t pc,
                            uint64_t insns) noexcept {
  X86RuntimeEnv* env = EnvOf(cpu);
  if (env == nullptr || env->mmu == nullptr || env->sysregs == nullptr) {
    return 0ULL;
  }

  const auto op = static_cast<X86SseFpOp>(packed & 0xFFULL);
  const uint8_t dst = static_cast<uint8_t>((packed >> 8) & 0xFULL);
  const uint8_t src = static_cast<uint8_t>((packed >> 12) & 0xFULL);
  const uint8_t imm8 = static_cast<uint8_t>((packed >> 16) & 0xFFULL);
  const bool is_mem = ((packed >> 24) & 1ULL) != 0ULL;
  const bool is_ss_seg = ((packed >> 25) & 1ULL) != 0ULL;
  const bool is_64_gpr = ((packed >> 26) & 1ULL) != 0ULL;

  Vec128 src_v{};
  uint64_t int_src = 0ULL;
  if (is_mem) {
    size_t len = 16U;
    bool align16 = true;
    SseFpMemInfo(op, is_64_gpr, len, align16);
    uint8_t buf[16]{};
    if (!LoadMemChecked(cpu, env, ea, buf, len, align16, is_ss_seg, pc, insns)) {
      return 0ULL;
    }
    src_v = VecFromBytes(buf, len);
    int_src = src_v.lo;
  } else {
    if (op == X86SseFpOp::CVTSI2SS || op == X86SseFpOp::CVTSI2SD) {
      int_src = cpu->gpr[src];
    } else if (op == X86SseFpOp::CVTPI2PS || op == X86SseFpOp::CVTPI2PD) {
      src_v.lo = env->sysregs->Fpu().ReadMmx(src);
    } else {
      src_v = ReadXmm(*cpu, src);
    }
  }

  const Vec128 dst_v = ReadXmm(*cpu, dst);
  Vec128 res_v = dst_v;
  uint64_t gpr_res = 0ULL;
  uint64_t rflags_res = 0ULL;
  bool write_xmm = false;
  bool write_gpr = false;
  bool write_rflags = false;
  bool write_mmx = false;
  bool enter_mmx = false;

  X86SseFpState st{};
  st.mxcsr = static_cast<uint32_t>(X86Mxcsr(*cpu));

  switch (op) {
    case X86SseFpOp::ADD_SS:
      res_v.SetU32(0U, X86F32Add(dst_v.GetU32(0U), src_v.GetU32(0U), st));
      write_xmm = true;
      break;
    case X86SseFpOp::ADD_SD:
      res_v.lo = X86F64Add(dst_v.lo, src_v.lo, st);
      write_xmm = true;
      break;
    case X86SseFpOp::ADD_PS:
      for (size_t i = 0U; i < 4U; ++i) {
        res_v.SetU32(i, X86F32Add(dst_v.GetU32(i), src_v.GetU32(i), st));
      }
      write_xmm = true;
      break;
    case X86SseFpOp::ADD_PD:
      for (size_t i = 0U; i < 2U; ++i) {
        res_v.SetU64(i, X86F64Add(dst_v.GetU64(i), src_v.GetU64(i), st));
      }
      write_xmm = true;
      break;

    case X86SseFpOp::SUB_SS:
      res_v.SetU32(0U, X86F32Sub(dst_v.GetU32(0U), src_v.GetU32(0U), st));
      write_xmm = true;
      break;
    case X86SseFpOp::SUB_SD:
      res_v.lo = X86F64Sub(dst_v.lo, src_v.lo, st);
      write_xmm = true;
      break;
    case X86SseFpOp::SUB_PS:
      for (size_t i = 0U; i < 4U; ++i) {
        res_v.SetU32(i, X86F32Sub(dst_v.GetU32(i), src_v.GetU32(i), st));
      }
      write_xmm = true;
      break;
    case X86SseFpOp::SUB_PD:
      for (size_t i = 0U; i < 2U; ++i) {
        res_v.SetU64(i, X86F64Sub(dst_v.GetU64(i), src_v.GetU64(i), st));
      }
      write_xmm = true;
      break;

    case X86SseFpOp::MUL_SS:
      res_v.SetU32(0U, X86F32Mul(dst_v.GetU32(0U), src_v.GetU32(0U), st));
      write_xmm = true;
      break;
    case X86SseFpOp::MUL_SD:
      res_v.lo = X86F64Mul(dst_v.lo, src_v.lo, st);
      write_xmm = true;
      break;
    case X86SseFpOp::MUL_PS:
      for (size_t i = 0U; i < 4U; ++i) {
        res_v.SetU32(i, X86F32Mul(dst_v.GetU32(i), src_v.GetU32(i), st));
      }
      write_xmm = true;
      break;
    case X86SseFpOp::MUL_PD:
      for (size_t i = 0U; i < 2U; ++i) {
        res_v.SetU64(i, X86F64Mul(dst_v.GetU64(i), src_v.GetU64(i), st));
      }
      write_xmm = true;
      break;

    case X86SseFpOp::DIV_SS:
      res_v.SetU32(0U, X86F32Div(dst_v.GetU32(0U), src_v.GetU32(0U), st));
      write_xmm = true;
      break;
    case X86SseFpOp::DIV_SD:
      res_v.lo = X86F64Div(dst_v.lo, src_v.lo, st);
      write_xmm = true;
      break;
    case X86SseFpOp::DIV_PS:
      for (size_t i = 0U; i < 4U; ++i) {
        res_v.SetU32(i, X86F32Div(dst_v.GetU32(i), src_v.GetU32(i), st));
      }
      write_xmm = true;
      break;
    case X86SseFpOp::DIV_PD:
      for (size_t i = 0U; i < 2U; ++i) {
        res_v.SetU64(i, X86F64Div(dst_v.GetU64(i), src_v.GetU64(i), st));
      }
      write_xmm = true;
      break;

    case X86SseFpOp::MIN_SS:
      res_v.SetU32(0U, X86F32Min(dst_v.GetU32(0U), src_v.GetU32(0U), st));
      write_xmm = true;
      break;
    case X86SseFpOp::MIN_SD:
      res_v.lo = X86F64Min(dst_v.lo, src_v.lo, st);
      write_xmm = true;
      break;
    case X86SseFpOp::MIN_PS:
      for (size_t i = 0U; i < 4U; ++i) {
        res_v.SetU32(i, X86F32Min(dst_v.GetU32(i), src_v.GetU32(i), st));
      }
      write_xmm = true;
      break;
    case X86SseFpOp::MIN_PD:
      for (size_t i = 0U; i < 2U; ++i) {
        res_v.SetU64(i, X86F64Min(dst_v.GetU64(i), src_v.GetU64(i), st));
      }
      write_xmm = true;
      break;

    case X86SseFpOp::MAX_SS:
      res_v.SetU32(0U, X86F32Max(dst_v.GetU32(0U), src_v.GetU32(0U), st));
      write_xmm = true;
      break;
    case X86SseFpOp::MAX_SD:
      res_v.lo = X86F64Max(dst_v.lo, src_v.lo, st);
      write_xmm = true;
      break;
    case X86SseFpOp::MAX_PS:
      for (size_t i = 0U; i < 4U; ++i) {
        res_v.SetU32(i, X86F32Max(dst_v.GetU32(i), src_v.GetU32(i), st));
      }
      write_xmm = true;
      break;
    case X86SseFpOp::MAX_PD:
      for (size_t i = 0U; i < 2U; ++i) {
        res_v.SetU64(i, X86F64Max(dst_v.GetU64(i), src_v.GetU64(i), st));
      }
      write_xmm = true;
      break;

    case X86SseFpOp::SQRT_SS:
      res_v.SetU32(0U, X86F32Sqrt(src_v.GetU32(0U), st));
      write_xmm = true;
      break;
    case X86SseFpOp::SQRT_SD:
      res_v.lo = X86F64Sqrt(src_v.lo, st);
      write_xmm = true;
      break;
    case X86SseFpOp::SQRT_PS:
      for (size_t i = 0U; i < 4U; ++i) {
        res_v.SetU32(i, X86F32Sqrt(src_v.GetU32(i), st));
      }
      write_xmm = true;
      break;
    case X86SseFpOp::SQRT_PD:
      for (size_t i = 0U; i < 2U; ++i) {
        res_v.SetU64(i, X86F64Sqrt(src_v.GetU64(i), st));
      }
      write_xmm = true;
      break;

    case X86SseFpOp::RCP_SS:
      res_v.SetU32(0U, X86F32Rcp(src_v.GetU32(0U), st));
      write_xmm = true;
      break;
    case X86SseFpOp::RCP_PS:
      for (size_t i = 0U; i < 4U; ++i) {
        res_v.SetU32(i, X86F32Rcp(src_v.GetU32(i), st));
      }
      write_xmm = true;
      break;
    case X86SseFpOp::RSQRT_SS:
      res_v.SetU32(0U, X86F32Rsqrt(src_v.GetU32(0U), st));
      write_xmm = true;
      break;
    case X86SseFpOp::RSQRT_PS:
      for (size_t i = 0U; i < 4U; ++i) {
        res_v.SetU32(i, X86F32Rsqrt(src_v.GetU32(i), st));
      }
      write_xmm = true;
      break;

    case X86SseFpOp::ADDSUB_PS:
      res_v.SetU32(0U, X86F32Sub(dst_v.GetU32(0U), src_v.GetU32(0U), st));
      res_v.SetU32(1U, X86F32Add(dst_v.GetU32(1U), src_v.GetU32(1U), st));
      res_v.SetU32(2U, X86F32Sub(dst_v.GetU32(2U), src_v.GetU32(2U), st));
      res_v.SetU32(3U, X86F32Add(dst_v.GetU32(3U), src_v.GetU32(3U), st));
      write_xmm = true;
      break;
    case X86SseFpOp::ADDSUB_PD:
      res_v.SetU64(0U, X86F64Sub(dst_v.GetU64(0U), src_v.GetU64(0U), st));
      res_v.SetU64(1U, X86F64Add(dst_v.GetU64(1U), src_v.GetU64(1U), st));
      write_xmm = true;
      break;
    case X86SseFpOp::HADD_PS:
      res_v.SetU32(0U, X86F32Add(dst_v.GetU32(0U), dst_v.GetU32(1U), st));
      res_v.SetU32(1U, X86F32Add(dst_v.GetU32(2U), dst_v.GetU32(3U), st));
      res_v.SetU32(2U, X86F32Add(src_v.GetU32(0U), src_v.GetU32(1U), st));
      res_v.SetU32(3U, X86F32Add(src_v.GetU32(2U), src_v.GetU32(3U), st));
      write_xmm = true;
      break;
    case X86SseFpOp::HADD_PD:
      res_v.SetU64(0U, X86F64Add(dst_v.GetU64(0U), dst_v.GetU64(1U), st));
      res_v.SetU64(1U, X86F64Add(src_v.GetU64(0U), src_v.GetU64(1U), st));
      write_xmm = true;
      break;
    case X86SseFpOp::HSUB_PS:
      res_v.SetU32(0U, X86F32Sub(dst_v.GetU32(0U), dst_v.GetU32(1U), st));
      res_v.SetU32(1U, X86F32Sub(dst_v.GetU32(2U), dst_v.GetU32(3U), st));
      res_v.SetU32(2U, X86F32Sub(src_v.GetU32(0U), src_v.GetU32(1U), st));
      res_v.SetU32(3U, X86F32Sub(src_v.GetU32(2U), src_v.GetU32(3U), st));
      write_xmm = true;
      break;
    case X86SseFpOp::HSUB_PD:
      res_v.SetU64(0U, X86F64Sub(dst_v.GetU64(0U), dst_v.GetU64(1U), st));
      res_v.SetU64(1U, X86F64Sub(src_v.GetU64(0U), src_v.GetU64(1U), st));
      write_xmm = true;
      break;

    case X86SseFpOp::ROUND_SS:
      res_v.SetU32(0U, X86F32Round(src_v.GetU32(0U), imm8, st));
      write_xmm = true;
      break;
    case X86SseFpOp::ROUND_SD:
      res_v.lo = X86F64Round(src_v.lo, imm8, st);
      write_xmm = true;
      break;
    case X86SseFpOp::ROUND_PS:
      for (size_t i = 0U; i < 4U; ++i) {
        res_v.SetU32(i, X86F32Round(src_v.GetU32(i), imm8, st));
      }
      write_xmm = true;
      break;
    case X86SseFpOp::ROUND_PD:
      for (size_t i = 0U; i < 2U; ++i) {
        res_v.SetU64(i, X86F64Round(src_v.GetU64(i), imm8, st));
      }
      write_xmm = true;
      break;

    case X86SseFpOp::DP_PS: {
      uint32_t prod[4]{};
      for (size_t i = 0U; i < 4U; ++i) {
        prod[i] = ((imm8 & (1U << (4U + i))) != 0U)
                      ? X86F32Mul(dst_v.GetU32(i), src_v.GetU32(i), st)
                      : 0U;
      }
      const uint32_t s01 = X86F32Add(prod[0], prod[1], st);
      const uint32_t s23 = X86F32Add(prod[2], prod[3], st);
      const uint32_t sum = X86F32Add(s01, s23, st);
      for (size_t i = 0U; i < 4U; ++i) {
        res_v.SetU32(i, ((imm8 & (1U << i)) != 0U) ? sum : 0U);
      }
      write_xmm = true;
      break;
    }
    case X86SseFpOp::DP_PD: {
      const uint64_t p0 = ((imm8 & 0x10U) != 0U) ? X86F64Mul(dst_v.lo, src_v.lo, st) : 0ULL;
      const uint64_t p1 = ((imm8 & 0x20U) != 0U) ? X86F64Mul(dst_v.hi, src_v.hi, st) : 0ULL;
      const uint64_t sum = X86F64Add(p0, p1, st);
      res_v.lo = ((imm8 & 0x01U) != 0U) ? sum : 0ULL;
      res_v.hi = ((imm8 & 0x02U) != 0U) ? sum : 0ULL;
      write_xmm = true;
      break;
    }

    case X86SseFpOp::CMP_SS:
      res_v.SetU32(0U, X86F32CmpMask(dst_v.GetU32(0U), src_v.GetU32(0U), imm8 & 7U, st));
      write_xmm = true;
      break;
    case X86SseFpOp::CMP_SD:
      res_v.lo = X86F64CmpMask(dst_v.lo, src_v.lo, imm8 & 7U, st);
      write_xmm = true;
      break;
    case X86SseFpOp::CMP_PS:
      for (size_t i = 0U; i < 4U; ++i) {
        res_v.SetU32(i, X86F32CmpMask(dst_v.GetU32(i), src_v.GetU32(i), imm8 & 7U, st));
      }
      write_xmm = true;
      break;
    case X86SseFpOp::CMP_PD:
      for (size_t i = 0U; i < 2U; ++i) {
        res_v.SetU64(i, X86F64CmpMask(dst_v.GetU64(i), src_v.GetU64(i), imm8 & 7U, st));
      }
      write_xmm = true;
      break;

    case X86SseFpOp::COMISS:
      rflags_res = X86F32ComiRflags(dst_v.GetU32(0U), src_v.GetU32(0U), /*signaling=*/true, st);
      write_rflags = true;
      break;
    case X86SseFpOp::UCOMISS:
      rflags_res = X86F32ComiRflags(dst_v.GetU32(0U), src_v.GetU32(0U), /*signaling=*/false, st);
      write_rflags = true;
      break;
    case X86SseFpOp::COMISD:
      rflags_res = X86F64ComiRflags(dst_v.lo, src_v.lo, /*signaling=*/true, st);
      write_rflags = true;
      break;
    case X86SseFpOp::UCOMISD:
      rflags_res = X86F64ComiRflags(dst_v.lo, src_v.lo, /*signaling=*/false, st);
      write_rflags = true;
      break;

    case X86SseFpOp::CVTSS2SD:
      res_v.lo = X86F32ToF64(src_v.GetU32(0U), st);
      write_xmm = true;
      break;
    case X86SseFpOp::CVTSD2SS:
      res_v.SetU32(0U, X86F64ToF32(src_v.lo, st));
      write_xmm = true;
      break;
    case X86SseFpOp::CVTPS2PD:
      res_v.lo = X86F32ToF64(src_v.GetU32(0U), st);
      res_v.hi = X86F32ToF64(src_v.GetU32(1U), st);
      write_xmm = true;
      break;
    case X86SseFpOp::CVTPD2PS:
      res_v = Vec128{};
      res_v.SetU32(0U, X86F64ToF32(src_v.lo, st));
      res_v.SetU32(1U, X86F64ToF32(src_v.hi, st));
      write_xmm = true;
      break;
    case X86SseFpOp::CVTSI2SS:
      res_v.SetU32(0U, X86IntToF32(int_src, is_64_gpr, st));
      write_xmm = true;
      break;
    case X86SseFpOp::CVTSI2SD:
      res_v.lo = X86IntToF64(int_src, is_64_gpr, st);
      write_xmm = true;
      break;
    case X86SseFpOp::CVTSS2SI:
      gpr_res = X86F32ToInt(src_v.GetU32(0U), is_64_gpr, /*truncate=*/false, st);
      write_gpr = true;
      break;
    case X86SseFpOp::CVTSD2SI:
      gpr_res = X86F64ToInt(src_v.lo, is_64_gpr, /*truncate=*/false, st);
      write_gpr = true;
      break;
    case X86SseFpOp::CVTTSS2SI:
      gpr_res = X86F32ToInt(src_v.GetU32(0U), is_64_gpr, /*truncate=*/true, st);
      write_gpr = true;
      break;
    case X86SseFpOp::CVTTSD2SI:
      gpr_res = X86F64ToInt(src_v.lo, is_64_gpr, /*truncate=*/true, st);
      write_gpr = true;
      break;
    case X86SseFpOp::CVTDQ2PS:
      for (size_t i = 0U; i < 4U; ++i) {
        res_v.SetU32(i, X86IntToF32(static_cast<uint64_t>(src_v.GetU32(i)), false, st));
      }
      write_xmm = true;
      break;
    case X86SseFpOp::CVTPS2DQ:
      for (size_t i = 0U; i < 4U; ++i) {
        res_v.SetU32(i, static_cast<uint32_t>(X86F32ToInt(src_v.GetU32(i), false, false, st)));
      }
      write_xmm = true;
      break;
    case X86SseFpOp::CVTTPS2DQ:
      for (size_t i = 0U; i < 4U; ++i) {
        res_v.SetU32(i, static_cast<uint32_t>(X86F32ToInt(src_v.GetU32(i), false, true, st)));
      }
      write_xmm = true;
      break;
    case X86SseFpOp::CVTDQ2PD:
      res_v.lo = X86IntToF64(static_cast<uint64_t>(src_v.GetU32(0U)), false, st);
      res_v.hi = X86IntToF64(static_cast<uint64_t>(src_v.GetU32(1U)), false, st);
      write_xmm = true;
      break;
    case X86SseFpOp::CVTPD2DQ:
      res_v = Vec128{};
      res_v.SetU32(0U, static_cast<uint32_t>(X86F64ToInt(src_v.lo, false, false, st)));
      res_v.SetU32(1U, static_cast<uint32_t>(X86F64ToInt(src_v.hi, false, false, st)));
      write_xmm = true;
      break;
    case X86SseFpOp::CVTTPD2DQ:
      res_v = Vec128{};
      res_v.SetU32(0U, static_cast<uint32_t>(X86F64ToInt(src_v.lo, false, true, st)));
      res_v.SetU32(1U, static_cast<uint32_t>(X86F64ToInt(src_v.hi, false, true, st)));
      write_xmm = true;
      break;
    case X86SseFpOp::CVTPI2PS:
      res_v.SetU32(0U, X86IntToF32(static_cast<uint64_t>(src_v.GetU32(0U)), false, st));
      res_v.SetU32(1U, X86IntToF32(static_cast<uint64_t>(src_v.GetU32(1U)), false, st));
      write_xmm = true;
      enter_mmx = !is_mem;
      break;
    case X86SseFpOp::CVTPS2PI:
      res_v = Vec128{};
      res_v.SetU32(0U, static_cast<uint32_t>(X86F32ToInt(src_v.GetU32(0U), false, false, st)));
      res_v.SetU32(1U, static_cast<uint32_t>(X86F32ToInt(src_v.GetU32(1U), false, false, st)));
      write_mmx = true;
      break;
    case X86SseFpOp::CVTTPS2PI:
      res_v = Vec128{};
      res_v.SetU32(0U, static_cast<uint32_t>(X86F32ToInt(src_v.GetU32(0U), false, true, st)));
      res_v.SetU32(1U, static_cast<uint32_t>(X86F32ToInt(src_v.GetU32(1U), false, true, st)));
      write_mmx = true;
      break;
    case X86SseFpOp::CVTPI2PD:
      res_v.lo = X86IntToF64(static_cast<uint64_t>(src_v.GetU32(0U)), false, st);
      res_v.hi = X86IntToF64(static_cast<uint64_t>(src_v.GetU32(1U)), false, st);
      write_xmm = true;
      enter_mmx = !is_mem;
      break;
    case X86SseFpOp::CVTPD2PI:
      res_v = Vec128{};
      res_v.SetU32(0U, static_cast<uint32_t>(X86F64ToInt(src_v.lo, false, false, st)));
      res_v.SetU32(1U, static_cast<uint32_t>(X86F64ToInt(src_v.hi, false, false, st)));
      write_mmx = true;
      break;
    case X86SseFpOp::CVTTPD2PI:
      res_v = Vec128{};
      res_v.SetU32(0U, static_cast<uint32_t>(X86F64ToInt(src_v.lo, false, true, st)));
      res_v.SetU32(1U, static_cast<uint32_t>(X86F64ToInt(src_v.hi, false, true, st)));
      write_mmx = true;
      break;

    case X86SseFpOp::MOVSLDUP:
      res_v.SetU32(0U, src_v.GetU32(0U));
      res_v.SetU32(1U, src_v.GetU32(0U));
      res_v.SetU32(2U, src_v.GetU32(2U));
      res_v.SetU32(3U, src_v.GetU32(2U));
      write_xmm = true;
      break;
    case X86SseFpOp::MOVSHDUP:
      res_v.SetU32(0U, src_v.GetU32(1U));
      res_v.SetU32(1U, src_v.GetU32(1U));
      res_v.SetU32(2U, src_v.GetU32(3U));
      res_v.SetU32(3U, src_v.GetU32(3U));
      write_xmm = true;
      break;
    case X86SseFpOp::MOVDDUP:
      res_v.lo = src_v.lo;
      res_v.hi = src_v.lo;
      write_xmm = true;
      break;
  }

  // Commit sticky `MXCSR` flags before raising `#XM`/`#UD`; suppress destination
  // write when any newly raised exception is unmasked.
  st.CommitFlagsToMxcsr();
  X86Mxcsr(*cpu) = st.mxcsr;
  if (st.HasUnmaskedException()) {
    RaiseXmOrUd(cpu, env, pc, insns);
    return 0ULL;
  }

  if (enter_mmx) {
    env->sysregs->Fpu().EnterMmx();
  }
  if (write_xmm) {
    WriteXmm(*cpu, dst, res_v);
  }
  if (write_mmx) {
    env->sysregs->Fpu().WriteMmx(dst, res_v.lo);
  }
  if (write_gpr) {
    cpu->gpr[dst] = is_64_gpr ? gpr_res : (gpr_res & 0xFFFF'FFFFULL);
  }
  if (write_rflags) {
    SetArithRflags(*cpu, rflags_res);
  }
  return 0ULL;
}

// -----------------------------------------------------------------------------
// `HelperX86SimdIntExec`
// -----------------------------------------------------------------------------

uint64_t HelperX86SimdIntExec(CpuState* cpu, uint64_t packed, uint64_t ea, uint64_t pc,
                              uint64_t insns) noexcept {
  X86RuntimeEnv* env = EnvOf(cpu);
  if (env == nullptr || env->mmu == nullptr || env->sysregs == nullptr) {
    return 0ULL;
  }

  const auto op = static_cast<X86SimdIntOp>(packed & 0xFFULL);
  const uint8_t dst = static_cast<uint8_t>((packed >> 8) & 0xFULL);
  const uint8_t src = static_cast<uint8_t>((packed >> 12) & 0xFULL);
  const uint8_t imm8 = static_cast<uint8_t>((packed >> 16) & 0xFFULL);
  const bool is_mmx = ((packed >> 24) & 1ULL) != 0ULL;
  const bool is_mem = ((packed >> 25) & 1ULL) != 0ULL;
  const bool is_ss_seg = ((packed >> 26) & 1ULL) != 0ULL;
  const bool is_64_gpr = ((packed >> 27) & 1ULL) != 0ULL;

  X86FpuState& fpu = env->sysregs->Fpu();

  // Handle `MASKMOVQ` / `MASKMOVDQU` directly: pre-validate canonicality,
  // wraparound, and write permissions for every masked-on byte via read-only
  // `ValidateWriteByte` (so faults raise a true write `#PF` with zero mutation
  // and zero guest reads), then store only masked-on bytes.
  if (op == X86SimdIntOp::MASKMOVQ || op == X86SimdIntOp::MASKMOVDQU) {
    const bool mmx_mask = (op == X86SimdIntOp::MASKMOVQ);
    const size_t nbytes = mmx_mask ? 8U : 16U;
    const Vec128 data_v = mmx_mask ? Vec128{fpu.ReadMmx(dst), 0ULL} : ReadXmm(*cpu, dst);
    const Vec128 mask_v = mmx_mask ? Vec128{fpu.ReadMmx(src), 0ULL} : ReadXmm(*cpu, src);

    // Pass 1: check wraparound and canonicality across all masked-on bytes so
    // non-canonical/wrapping targets raise `#GP(0)`/`#SS(0)` before page-0 `#PF`.
    for (size_t i = 0U; i < nbytes; ++i) {
      if ((mask_v.GetU8(i) & 0x80U) == 0U) {
        continue;
      }
      const uint64_t addr = ea + i;
      if (addr < ea || !IsCanonicalX86Addr(addr)) {
        const X86Exception vec = is_ss_seg ? X86Exception::SS : X86Exception::GP;
        RaiseAndExit(cpu, MakeX86Exception(vec, true, 0U), pc, insns);
        return 0ULL;
      }
    }
    // Pass 2: pre-validate write permissions (`update_ad = false`) for every
    // masked-on byte so faults raise a true write `#PF` with zero mutation.
    for (size_t i = 0U; i < nbytes; ++i) {
      if ((mask_v.GetU8(i) & 0x80U) == 0U) {
        continue;
      }
      TrapCause fault{};
      if (!env->mmu->ValidateWriteByte(*cpu, *env->sysregs, ea + i, is_ss_seg, fault)) {
        RaiseAndExit(cpu, fault, pc, insns);
        return 0ULL;
      }
    }
    for (size_t i = 0U; i < nbytes; ++i) {
      if ((mask_v.GetU8(i) & 0x80U) != 0U) {
        const uint8_t byte_val = data_v.GetU8(i);
        if (!env->mmu->StoreBytes(*cpu, *env->sysregs, ea + i, &byte_val, 1U, is_ss_seg,
                                  &env->gdb_watch_info)) {
          RecordTrapOrWatchExit(cpu, pc, insns);
          return 0ULL;
        }
      }
    }
    if (mmx_mask) {
      fpu.EnterMmx();
    }
    return 0ULL;
  }

  // Handle element extracts (`PEXTR*` / `EXTRACTPS`) with optional memory store.
  if (op == X86SimdIntOp::PEXTRB || op == X86SimdIntOp::PEXTRW || op == X86SimdIntOp::PEXTRD ||
      op == X86SimdIntOp::PEXTRQ || op == X86SimdIntOp::EXTRACTPS) {
    const Vec128 s = is_mmx ? Vec128{fpu.ReadMmx(src), 0ULL} : ReadXmm(*cpu, src);
    uint64_t val = 0ULL;
    size_t len = 1U;
    switch (op) {
      case X86SimdIntOp::PEXTRB:
        val = s.GetU8(imm8 & 15U);
        len = 1U;
        break;
      case X86SimdIntOp::PEXTRW:
        val = s.GetU16(imm8 & (is_mmx ? 3U : 7U));
        len = 2U;
        break;
      case X86SimdIntOp::PEXTRD:
      case X86SimdIntOp::EXTRACTPS:
        val = s.GetU32(imm8 & 3U);
        len = 4U;
        break;
      case X86SimdIntOp::PEXTRQ:
        val = s.GetU64(imm8 & 1U);
        len = 8U;
        break;
      default:
        break;
    }
    if (is_mem) {
      uint8_t buf[8]{};
      WriteLe64(buf, val);
      if (!StoreMemChecked(cpu, env, ea, buf, len, /*align16=*/false, is_ss_seg, pc, insns)) {
        return 0ULL;
      }
    } else {
      cpu->gpr[dst] = val;
    }
    if (is_mmx) {
      fpu.EnterMmx();
    }
    return 0ULL;
  }

  // Handle `MOVQ2DQ` / `MOVDQ2Q` register-only transfers.
  if (op == X86SimdIntOp::MOVQ2DQ) {
    WriteXmm(*cpu, dst, Vec128{fpu.ReadMmx(src), 0ULL});
    fpu.EnterMmx();
    return 0ULL;
  }
  if (op == X86SimdIntOp::MOVDQ2Q) {
    fpu.WriteMmx(dst, ReadXmm(*cpu, src).lo);
    return 0ULL;
  }

  // Load source operand (memory or register).
  const bool is_pinsr = (op == X86SimdIntOp::PINSRB || op == X86SimdIntOp::PINSRW ||
                         op == X86SimdIntOp::PINSRD || op == X86SimdIntOp::PINSRQ);
  Vec128 src_v{};
  if (is_mem) {
    size_t len = 16U;
    bool align16 = true;
    SimdIntMemInfo(op, is_mmx, len, align16);
    uint8_t buf[16]{};
    if (!LoadMemChecked(cpu, env, ea, buf, len, align16, is_ss_seg, pc, insns)) {
      return 0ULL;
    }
    src_v = VecFromBytes(buf, len);
  } else if (is_pinsr) {
    src_v.lo = cpu->gpr[src];
  } else {
    src_v = is_mmx ? Vec128{fpu.ReadMmx(src), 0ULL} : ReadXmm(*cpu, src);
  }

  // SSE4.2 string comparisons write `XMM0`/`RCX` and `RFLAGS` directly.
  if (op == X86SimdIntOp::PCMPESTRM || op == X86SimdIntOp::PCMPESTRI ||
      op == X86SimdIntOp::PCMPISTRM || op == X86SimdIntOp::PCMPISTRI) {
    const Vec128 a = ReadXmm(*cpu, dst);
    const bool is_explicit = (op == X86SimdIntOp::PCMPESTRM || op == X86SimdIntOp::PCMPESTRI);
    const bool is_mask_out = (op == X86SimdIntOp::PCMPESTRM || op == X86SimdIntOp::PCMPISTRM);
    ExecPcmpStr(*cpu, a, src_v, imm8, is_explicit, is_mask_out, is_64_gpr);
    return 0ULL;
  }

  const Vec128 dst_v = is_mmx ? Vec128{fpu.ReadMmx(dst), 0ULL} : ReadXmm(*cpu, dst);
  const size_t nbytes = is_mmx ? 8U : 16U;
  const size_t nwords = is_mmx ? 4U : 8U;
  const size_t ndwords = is_mmx ? 2U : 4U;
  const size_t nqwords = is_mmx ? 1U : 2U;

  Vec128 out{};
  auto commit_vec = [&](Vec128 v) noexcept {
    if (is_mmx) {
      fpu.WriteMmx(dst, v.lo);
    } else {
      WriteXmm(*cpu, dst, v);
    }
  };

  switch (op) {
    // --- Packed add / subtract ---
    case X86SimdIntOp::PADDB:
      for (size_t i = 0U; i < nbytes; ++i) {
        out.SetU8(i, static_cast<uint8_t>(dst_v.GetU8(i) + src_v.GetU8(i)));
      }
      break;
    case X86SimdIntOp::PADDW:
      for (size_t i = 0U; i < nwords; ++i) {
        out.SetU16(i, static_cast<uint16_t>(dst_v.GetU16(i) + src_v.GetU16(i)));
      }
      break;
    case X86SimdIntOp::PADDD:
      for (size_t i = 0U; i < ndwords; ++i) {
        out.SetU32(i, dst_v.GetU32(i) + src_v.GetU32(i));
      }
      break;
    case X86SimdIntOp::PADDQ:
      for (size_t i = 0U; i < nqwords; ++i) {
        out.SetU64(i, dst_v.GetU64(i) + src_v.GetU64(i));
      }
      break;
    case X86SimdIntOp::PADDSB:
      for (size_t i = 0U; i < nbytes; ++i) {
        out.SetS8(i, SatS8(static_cast<int32_t>(dst_v.GetS8(i)) + src_v.GetS8(i)));
      }
      break;
    case X86SimdIntOp::PADDSW:
      for (size_t i = 0U; i < nwords; ++i) {
        out.SetS16(i, SatS16(static_cast<int32_t>(dst_v.GetS16(i)) + src_v.GetS16(i)));
      }
      break;
    case X86SimdIntOp::PADDUSB:
      for (size_t i = 0U; i < nbytes; ++i) {
        out.SetU8(i, SatU8(static_cast<int32_t>(dst_v.GetU8(i)) + src_v.GetU8(i)));
      }
      break;
    case X86SimdIntOp::PADDUSW:
      for (size_t i = 0U; i < nwords; ++i) {
        out.SetU16(i, SatU16(static_cast<int32_t>(dst_v.GetU16(i)) + src_v.GetU16(i)));
      }
      break;
    case X86SimdIntOp::PSUBB:
      for (size_t i = 0U; i < nbytes; ++i) {
        out.SetU8(i, static_cast<uint8_t>(dst_v.GetU8(i) - src_v.GetU8(i)));
      }
      break;
    case X86SimdIntOp::PSUBW:
      for (size_t i = 0U; i < nwords; ++i) {
        out.SetU16(i, static_cast<uint16_t>(dst_v.GetU16(i) - src_v.GetU16(i)));
      }
      break;
    case X86SimdIntOp::PSUBD:
      for (size_t i = 0U; i < ndwords; ++i) {
        out.SetU32(i, dst_v.GetU32(i) - src_v.GetU32(i));
      }
      break;
    case X86SimdIntOp::PSUBQ:
      for (size_t i = 0U; i < nqwords; ++i) {
        out.SetU64(i, dst_v.GetU64(i) - src_v.GetU64(i));
      }
      break;
    case X86SimdIntOp::PSUBSB:
      for (size_t i = 0U; i < nbytes; ++i) {
        out.SetS8(i, SatS8(static_cast<int32_t>(dst_v.GetS8(i)) - src_v.GetS8(i)));
      }
      break;
    case X86SimdIntOp::PSUBSW:
      for (size_t i = 0U; i < nwords; ++i) {
        out.SetS16(i, SatS16(static_cast<int32_t>(dst_v.GetS16(i)) - src_v.GetS16(i)));
      }
      break;
    case X86SimdIntOp::PSUBUSB:
      for (size_t i = 0U; i < nbytes; ++i) {
        out.SetU8(i, SatU8(static_cast<int32_t>(dst_v.GetU8(i)) - src_v.GetU8(i)));
      }
      break;
    case X86SimdIntOp::PSUBUSW:
      for (size_t i = 0U; i < nwords; ++i) {
        out.SetU16(i, SatU16(static_cast<int32_t>(dst_v.GetU16(i)) - src_v.GetU16(i)));
      }
      break;

    // --- Multiplies, averages, SAD, horizontal min ---
    case X86SimdIntOp::PMULLW:
      for (size_t i = 0U; i < nwords; ++i) {
        out.SetU16(i, static_cast<uint16_t>(dst_v.GetS16(i) * src_v.GetS16(i)));
      }
      break;
    case X86SimdIntOp::PMULHW:
      for (size_t i = 0U; i < nwords; ++i) {
        const int32_t prod = static_cast<int32_t>(dst_v.GetS16(i)) * src_v.GetS16(i);
        out.SetU16(i, static_cast<uint16_t>(static_cast<uint32_t>(prod) >> 16));
      }
      break;
    case X86SimdIntOp::PMULHUW:
      for (size_t i = 0U; i < nwords; ++i) {
        const uint32_t prod = static_cast<uint32_t>(dst_v.GetU16(i)) * src_v.GetU16(i);
        out.SetU16(i, static_cast<uint16_t>(prod >> 16));
      }
      break;
    case X86SimdIntOp::PMULUDQ:
      for (size_t i = 0U; i < nqwords; ++i) {
        const uint64_t a = dst_v.GetU32(i * 2U);
        const uint64_t b = src_v.GetU32(i * 2U);
        out.SetU64(i, a * b);
      }
      break;
    case X86SimdIntOp::PMULDQ:
      for (size_t i = 0U; i < nqwords; ++i) {
        const int64_t a = dst_v.GetS32(i * 2U);
        const int64_t b = src_v.GetS32(i * 2U);
        out.SetU64(i, static_cast<uint64_t>(a * b));
      }
      break;
    case X86SimdIntOp::PMULLD:
      for (size_t i = 0U; i < ndwords; ++i) {
        out.SetU32(i, dst_v.GetU32(i) * src_v.GetU32(i));
      }
      break;
    case X86SimdIntOp::PMADDWD:
      for (size_t i = 0U; i < ndwords; ++i) {
        const uint32_t p0 = static_cast<uint32_t>(static_cast<int32_t>(dst_v.GetS16(i * 2U)) *
                                                  src_v.GetS16(i * 2U));
        const uint32_t p1 = static_cast<uint32_t>(static_cast<int32_t>(dst_v.GetS16(i * 2U + 1U)) *
                                                  src_v.GetS16(i * 2U + 1U));
        out.SetU32(i, p0 + p1);
      }
      break;
    case X86SimdIntOp::PMADDUBSW:
      for (size_t i = 0U; i < nwords; ++i) {
        const int32_t p0 = static_cast<int32_t>(dst_v.GetU8(i * 2U)) * src_v.GetS8(i * 2U);
        const int32_t p1 =
            static_cast<int32_t>(dst_v.GetU8(i * 2U + 1U)) * src_v.GetS8(i * 2U + 1U);
        out.SetS16(i, SatS16(p0 + p1));
      }
      break;
    case X86SimdIntOp::PMULHRSW:
      for (size_t i = 0U; i < nwords; ++i) {
        const int32_t prod = static_cast<int32_t>(dst_v.GetS16(i)) * src_v.GetS16(i);
        out.SetS16(i, static_cast<int16_t>(((prod >> 14) + 1) >> 1));
      }
      break;
    case X86SimdIntOp::PAVGB:
      for (size_t i = 0U; i < nbytes; ++i) {
        out.SetU8(i, static_cast<uint8_t>((static_cast<uint32_t>(dst_v.GetU8(i)) +
                                           static_cast<uint32_t>(src_v.GetU8(i)) + 1U) >>
                                          1));
      }
      break;
    case X86SimdIntOp::PAVGW:
      for (size_t i = 0U; i < nwords; ++i) {
        out.SetU16(i, static_cast<uint16_t>((static_cast<uint32_t>(dst_v.GetU16(i)) +
                                             static_cast<uint32_t>(src_v.GetU16(i)) + 1U) >>
                                            1));
      }
      break;
    case X86SimdIntOp::PSADBW:
      for (size_t q = 0U; q < nqwords; ++q) {
        uint32_t sum = 0U;
        for (size_t k = 0U; k < 8U; ++k) {
          sum += AbsDiffU8(dst_v.GetU8(q * 8U + k), src_v.GetU8(q * 8U + k));
        }
        out.SetU64(q, static_cast<uint64_t>(sum));
      }
      break;
    case X86SimdIntOp::MPSADBW: {
      const size_t src_off = static_cast<size_t>(imm8 & 3U) * 4U;
      const size_t dst_off = static_cast<size_t>((imm8 >> 2) & 1U) * 4U;
      for (size_t i = 0U; i < 8U; ++i) {
        uint32_t sum = 0U;
        for (size_t j = 0U; j < 4U; ++j) {
          sum += AbsDiffU8(dst_v.GetU8(dst_off + i + j), src_v.GetU8(src_off + j));
        }
        out.SetU16(i, static_cast<uint16_t>(sum));
      }
      break;
    }
    case X86SimdIntOp::PHMINPOSUW: {
      uint16_t min_val = src_v.GetU16(0U);
      uint16_t min_idx = 0U;
      for (uint16_t i = 1U; i < 8U; ++i) {
        const uint16_t cur = src_v.GetU16(i);
        if (cur < min_val) {
          min_val = cur;
          min_idx = i;
        }
      }
      out.SetU16(0U, min_val);
      out.SetU16(1U, min_idx);
      break;
    }

    // --- Packed min / max ---
    case X86SimdIntOp::PMINUB:
      for (size_t i = 0U; i < nbytes; ++i) {
        out.SetU8(i, std::min(dst_v.GetU8(i), src_v.GetU8(i)));
      }
      break;
    case X86SimdIntOp::PMINSW:
      for (size_t i = 0U; i < nwords; ++i) {
        out.SetS16(i, std::min(dst_v.GetS16(i), src_v.GetS16(i)));
      }
      break;
    case X86SimdIntOp::PMINSB:
      for (size_t i = 0U; i < nbytes; ++i) {
        out.SetS8(i, std::min(dst_v.GetS8(i), src_v.GetS8(i)));
      }
      break;
    case X86SimdIntOp::PMINSD:
      for (size_t i = 0U; i < ndwords; ++i) {
        out.SetS32(i, std::min(dst_v.GetS32(i), src_v.GetS32(i)));
      }
      break;
    case X86SimdIntOp::PMINUW:
      for (size_t i = 0U; i < nwords; ++i) {
        out.SetU16(i, std::min(dst_v.GetU16(i), src_v.GetU16(i)));
      }
      break;
    case X86SimdIntOp::PMINUD:
      for (size_t i = 0U; i < ndwords; ++i) {
        out.SetU32(i, std::min(dst_v.GetU32(i), src_v.GetU32(i)));
      }
      break;
    case X86SimdIntOp::PMAXUB:
      for (size_t i = 0U; i < nbytes; ++i) {
        out.SetU8(i, std::max(dst_v.GetU8(i), src_v.GetU8(i)));
      }
      break;
    case X86SimdIntOp::PMAXSW:
      for (size_t i = 0U; i < nwords; ++i) {
        out.SetS16(i, std::max(dst_v.GetS16(i), src_v.GetS16(i)));
      }
      break;
    case X86SimdIntOp::PMAXSB:
      for (size_t i = 0U; i < nbytes; ++i) {
        out.SetS8(i, std::max(dst_v.GetS8(i), src_v.GetS8(i)));
      }
      break;
    case X86SimdIntOp::PMAXSD:
      for (size_t i = 0U; i < ndwords; ++i) {
        out.SetS32(i, std::max(dst_v.GetS32(i), src_v.GetS32(i)));
      }
      break;
    case X86SimdIntOp::PMAXUW:
      for (size_t i = 0U; i < nwords; ++i) {
        out.SetU16(i, std::max(dst_v.GetU16(i), src_v.GetU16(i)));
      }
      break;
    case X86SimdIntOp::PMAXUD:
      for (size_t i = 0U; i < ndwords; ++i) {
        out.SetU32(i, std::max(dst_v.GetU32(i), src_v.GetU32(i)));
      }
      break;

    // --- SSSE3 horizontal ALU, sign, and absolute value ---
    case X86SimdIntOp::PHADDW: {
      const size_t half = nwords / 2U;
      for (size_t i = 0U; i < half; ++i) {
        out.SetU16(i, static_cast<uint16_t>(dst_v.GetU16(i * 2U) + dst_v.GetU16(i * 2U + 1U)));
        out.SetU16(half + i,
                   static_cast<uint16_t>(src_v.GetU16(i * 2U) + src_v.GetU16(i * 2U + 1U)));
      }
      break;
    }
    case X86SimdIntOp::PHADDD: {
      const size_t half = ndwords / 2U;
      for (size_t i = 0U; i < half; ++i) {
        out.SetU32(i, dst_v.GetU32(i * 2U) + dst_v.GetU32(i * 2U + 1U));
        out.SetU32(half + i, src_v.GetU32(i * 2U) + src_v.GetU32(i * 2U + 1U));
      }
      break;
    }
    case X86SimdIntOp::PHADDSW: {
      const size_t half = nwords / 2U;
      for (size_t i = 0U; i < half; ++i) {
        out.SetS16(i,
                   SatS16(static_cast<int32_t>(dst_v.GetS16(i * 2U)) + dst_v.GetS16(i * 2U + 1U)));
        out.SetS16(half + i,
                   SatS16(static_cast<int32_t>(src_v.GetS16(i * 2U)) + src_v.GetS16(i * 2U + 1U)));
      }
      break;
    }
    case X86SimdIntOp::PHSUBW: {
      const size_t half = nwords / 2U;
      for (size_t i = 0U; i < half; ++i) {
        out.SetU16(i, static_cast<uint16_t>(dst_v.GetU16(i * 2U) - dst_v.GetU16(i * 2U + 1U)));
        out.SetU16(half + i,
                   static_cast<uint16_t>(src_v.GetU16(i * 2U) - src_v.GetU16(i * 2U + 1U)));
      }
      break;
    }
    case X86SimdIntOp::PHSUBD: {
      const size_t half = ndwords / 2U;
      for (size_t i = 0U; i < half; ++i) {
        out.SetU32(i, dst_v.GetU32(i * 2U) - dst_v.GetU32(i * 2U + 1U));
        out.SetU32(half + i, src_v.GetU32(i * 2U) - src_v.GetU32(i * 2U + 1U));
      }
      break;
    }
    case X86SimdIntOp::PHSUBSW: {
      const size_t half = nwords / 2U;
      for (size_t i = 0U; i < half; ++i) {
        out.SetS16(i,
                   SatS16(static_cast<int32_t>(dst_v.GetS16(i * 2U)) - dst_v.GetS16(i * 2U + 1U)));
        out.SetS16(half + i,
                   SatS16(static_cast<int32_t>(src_v.GetS16(i * 2U)) - src_v.GetS16(i * 2U + 1U)));
      }
      break;
    }
    case X86SimdIntOp::PSIGNB:
      for (size_t i = 0U; i < nbytes; ++i) {
        const int8_t s = src_v.GetS8(i);
        const uint8_t d = dst_v.GetU8(i);
        out.SetU8(i, (s < 0) ? static_cast<uint8_t>(0U - d) : (s == 0 ? 0U : d));
      }
      break;
    case X86SimdIntOp::PSIGNW:
      for (size_t i = 0U; i < nwords; ++i) {
        const int16_t s = src_v.GetS16(i);
        const uint16_t d = dst_v.GetU16(i);
        out.SetU16(i, (s < 0) ? static_cast<uint16_t>(0U - d) : (s == 0 ? 0U : d));
      }
      break;
    case X86SimdIntOp::PSIGND:
      for (size_t i = 0U; i < ndwords; ++i) {
        const int32_t s = src_v.GetS32(i);
        const uint32_t d = dst_v.GetU32(i);
        out.SetU32(i, (s < 0) ? (0U - d) : (s == 0 ? 0U : d));
      }
      break;
    case X86SimdIntOp::PABSB:
      for (size_t i = 0U; i < nbytes; ++i) {
        const uint8_t v = src_v.GetU8(i);
        out.SetU8(i, (src_v.GetS8(i) < 0) ? static_cast<uint8_t>(0U - v) : v);
      }
      break;
    case X86SimdIntOp::PABSW:
      for (size_t i = 0U; i < nwords; ++i) {
        const uint16_t v = src_v.GetU16(i);
        out.SetU16(i, (src_v.GetS16(i) < 0) ? static_cast<uint16_t>(0U - v) : v);
      }
      break;
    case X86SimdIntOp::PABSD:
      for (size_t i = 0U; i < ndwords; ++i) {
        const uint32_t v = src_v.GetU32(i);
        out.SetU32(i, (src_v.GetS32(i) < 0) ? (0U - v) : v);
      }
      break;

    // --- Bitwise ops ---
    case X86SimdIntOp::PAND:
      out.lo = dst_v.lo & src_v.lo;
      out.hi = is_mmx ? 0ULL : (dst_v.hi & src_v.hi);
      break;
    case X86SimdIntOp::PANDN:
      out.lo = (~dst_v.lo) & src_v.lo;
      out.hi = is_mmx ? 0ULL : ((~dst_v.hi) & src_v.hi);
      break;
    case X86SimdIntOp::POR:
      out.lo = dst_v.lo | src_v.lo;
      out.hi = is_mmx ? 0ULL : (dst_v.hi | src_v.hi);
      break;
    case X86SimdIntOp::PXOR:
      out.lo = dst_v.lo ^ src_v.lo;
      out.hi = is_mmx ? 0ULL : (dst_v.hi ^ src_v.hi);
      break;

    // --- Shifts (unsigned 64-bit count saturates to zero or sign fill) ---
    case X86SimdIntOp::PSLLW:
    case X86SimdIntOp::PSLLW_IMM: {
      const uint64_t cnt = (op == X86SimdIntOp::PSLLW_IMM) ? imm8 : src_v.lo;
      if (cnt < 16ULL) {
        for (size_t i = 0U; i < nwords; ++i) {
          out.SetU16(i, static_cast<uint16_t>(dst_v.GetU16(i) << cnt));
        }
      }
      break;
    }
    case X86SimdIntOp::PSLLD:
    case X86SimdIntOp::PSLLD_IMM: {
      const uint64_t cnt = (op == X86SimdIntOp::PSLLD_IMM) ? imm8 : src_v.lo;
      if (cnt < 32ULL) {
        for (size_t i = 0U; i < ndwords; ++i) {
          out.SetU32(i, dst_v.GetU32(i) << cnt);
        }
      }
      break;
    }
    case X86SimdIntOp::PSLLQ:
    case X86SimdIntOp::PSLLQ_IMM: {
      const uint64_t cnt = (op == X86SimdIntOp::PSLLQ_IMM) ? imm8 : src_v.lo;
      if (cnt < 64ULL) {
        for (size_t i = 0U; i < nqwords; ++i) {
          out.SetU64(i, dst_v.GetU64(i) << cnt);
        }
      }
      break;
    }
    case X86SimdIntOp::PSRLW:
    case X86SimdIntOp::PSRLW_IMM: {
      const uint64_t cnt = (op == X86SimdIntOp::PSRLW_IMM) ? imm8 : src_v.lo;
      if (cnt < 16ULL) {
        for (size_t i = 0U; i < nwords; ++i) {
          out.SetU16(i, static_cast<uint16_t>(dst_v.GetU16(i) >> cnt));
        }
      }
      break;
    }
    case X86SimdIntOp::PSRLD:
    case X86SimdIntOp::PSRLD_IMM: {
      const uint64_t cnt = (op == X86SimdIntOp::PSRLD_IMM) ? imm8 : src_v.lo;
      if (cnt < 32ULL) {
        for (size_t i = 0U; i < ndwords; ++i) {
          out.SetU32(i, dst_v.GetU32(i) >> cnt);
        }
      }
      break;
    }
    case X86SimdIntOp::PSRLQ:
    case X86SimdIntOp::PSRLQ_IMM: {
      const uint64_t cnt = (op == X86SimdIntOp::PSRLQ_IMM) ? imm8 : src_v.lo;
      if (cnt < 64ULL) {
        for (size_t i = 0U; i < nqwords; ++i) {
          out.SetU64(i, dst_v.GetU64(i) >> cnt);
        }
      }
      break;
    }
    case X86SimdIntOp::PSRAW:
    case X86SimdIntOp::PSRAW_IMM: {
      const uint64_t cnt =
          std::min<uint64_t>((op == X86SimdIntOp::PSRAW_IMM) ? imm8 : src_v.lo, 15);
      for (size_t i = 0U; i < nwords; ++i) {
        out.SetS16(i, static_cast<int16_t>(dst_v.GetS16(i) >> cnt));
      }
      break;
    }
    case X86SimdIntOp::PSRAD:
    case X86SimdIntOp::PSRAD_IMM: {
      const uint64_t cnt =
          std::min<uint64_t>((op == X86SimdIntOp::PSRAD_IMM) ? imm8 : src_v.lo, 31);
      for (size_t i = 0U; i < ndwords; ++i) {
        out.SetS32(i, dst_v.GetS32(i) >> cnt);
      }
      break;
    }
    case X86SimdIntOp::PSLLDQ: {
      for (size_t i = imm8; i < 16U; ++i) {
        out.SetU8(i, dst_v.GetU8(i - imm8));
      }
      break;
    }
    case X86SimdIntOp::PSRLDQ: {
      for (size_t i = 0U; i + imm8 < 16U; ++i) {
        out.SetU8(i, dst_v.GetU8(i + imm8));
      }
      break;
    }

    // --- Compares, masks & PTEST ---
    case X86SimdIntOp::PCMPEQB:
      for (size_t i = 0U; i < nbytes; ++i) {
        out.SetU8(i, (dst_v.GetU8(i) == src_v.GetU8(i)) ? 0xFFU : 0U);
      }
      break;
    case X86SimdIntOp::PCMPEQW:
      for (size_t i = 0U; i < nwords; ++i) {
        out.SetU16(i, (dst_v.GetU16(i) == src_v.GetU16(i)) ? 0xFFFFU : 0U);
      }
      break;
    case X86SimdIntOp::PCMPEQD:
      for (size_t i = 0U; i < ndwords; ++i) {
        out.SetU32(i, (dst_v.GetU32(i) == src_v.GetU32(i)) ? 0xFFFF'FFFFU : 0U);
      }
      break;
    case X86SimdIntOp::PCMPEQQ:
      for (size_t i = 0U; i < nqwords; ++i) {
        out.SetU64(i, (dst_v.GetU64(i) == src_v.GetU64(i)) ? ~uint64_t{0} : 0ULL);
      }
      break;
    case X86SimdIntOp::PCMPGTB:
      for (size_t i = 0U; i < nbytes; ++i) {
        out.SetU8(i, (dst_v.GetS8(i) > src_v.GetS8(i)) ? 0xFFU : 0U);
      }
      break;
    case X86SimdIntOp::PCMPGTW:
      for (size_t i = 0U; i < nwords; ++i) {
        out.SetU16(i, (dst_v.GetS16(i) > src_v.GetS16(i)) ? 0xFFFFU : 0U);
      }
      break;
    case X86SimdIntOp::PCMPGTD:
      for (size_t i = 0U; i < ndwords; ++i) {
        out.SetU32(i, (dst_v.GetS32(i) > src_v.GetS32(i)) ? 0xFFFF'FFFFU : 0U);
      }
      break;
    case X86SimdIntOp::PCMPGTQ:
      for (size_t i = 0U; i < nqwords; ++i) {
        out.SetU64(i, (dst_v.GetS64(i) > src_v.GetS64(i)) ? ~uint64_t{0} : 0ULL);
      }
      break;
    case X86SimdIntOp::PMOVMSKB: {
      uint64_t mask = 0ULL;
      for (size_t i = 0U; i < nbytes; ++i) {
        if ((src_v.GetU8(i) & 0x80U) != 0U) {
          mask |= (uint64_t{1} << i);
        }
      }
      cpu->gpr[dst] = mask;
      if (is_mmx) {
        fpu.EnterMmx();
      }
      return 0ULL;
    }
    case X86SimdIntOp::MOVMSKPS: {
      uint64_t mask = 0ULL;
      for (size_t i = 0U; i < 4U; ++i) {
        if ((src_v.GetU32(i) & 0x8000'0000U) != 0U) {
          mask |= (uint64_t{1} << i);
        }
      }
      cpu->gpr[dst] = mask;
      return 0ULL;
    }
    case X86SimdIntOp::MOVMSKPD: {
      uint64_t mask = 0ULL;
      for (size_t i = 0U; i < 2U; ++i) {
        if ((src_v.GetU64(i) & (uint64_t{1} << 63)) != 0ULL) {
          mask |= (uint64_t{1} << i);
        }
      }
      cpu->gpr[dst] = mask;
      return 0ULL;
    }
    case X86SimdIntOp::PTEST: {
      const bool zf = ((src_v.lo & dst_v.lo) | (src_v.hi & dst_v.hi)) == 0ULL;
      const bool cf = ((src_v.lo & ~dst_v.lo) | (src_v.hi & ~dst_v.hi)) == 0ULL;
      uint64_t flags = 0ULL;
      if (zf) {
        flags |= kX86RflagsZf;
      }
      if (cf) {
        flags |= kX86RflagsCf;
      }
      SetArithRflags(*cpu, flags);
      return 0ULL;
    }

    // --- FP lane shuffles, unpacks, half moves ---
    case X86SimdIntOp::UNPCKLPS:
      out.SetU32(0U, dst_v.GetU32(0U));
      out.SetU32(1U, src_v.GetU32(0U));
      out.SetU32(2U, dst_v.GetU32(1U));
      out.SetU32(3U, src_v.GetU32(1U));
      break;
    case X86SimdIntOp::UNPCKHPS:
      out.SetU32(0U, dst_v.GetU32(2U));
      out.SetU32(1U, src_v.GetU32(2U));
      out.SetU32(2U, dst_v.GetU32(3U));
      out.SetU32(3U, src_v.GetU32(3U));
      break;
    case X86SimdIntOp::UNPCKLPD:
      out.lo = dst_v.lo;
      out.hi = src_v.lo;
      break;
    case X86SimdIntOp::UNPCKHPD:
      out.lo = dst_v.hi;
      out.hi = src_v.hi;
      break;
    case X86SimdIntOp::SHUFPS:
      out.SetU32(0U, dst_v.GetU32(imm8 & 3U));
      out.SetU32(1U, dst_v.GetU32((imm8 >> 2) & 3U));
      out.SetU32(2U, src_v.GetU32((imm8 >> 4) & 3U));
      out.SetU32(3U, src_v.GetU32((imm8 >> 6) & 3U));
      break;
    case X86SimdIntOp::SHUFPD:
      out.lo = dst_v.GetU64(imm8 & 1U);
      out.hi = src_v.GetU64((imm8 >> 1) & 1U);
      break;
    case X86SimdIntOp::MOVHLPS:
      out.lo = src_v.hi;
      out.hi = dst_v.hi;
      break;
    case X86SimdIntOp::MOVLHPS:
      out.lo = dst_v.lo;
      out.hi = src_v.lo;
      break;

    // --- Integer unpacks, packs, shuffles, align ---
    case X86SimdIntOp::PUNPCKLBW:
      for (size_t i = 0U; i < nbytes / 2U; ++i) {
        out.SetU8(i * 2U, dst_v.GetU8(i));
        out.SetU8(i * 2U + 1U, src_v.GetU8(i));
      }
      break;
    case X86SimdIntOp::PUNPCKLWD:
      for (size_t i = 0U; i < nwords / 2U; ++i) {
        out.SetU16(i * 2U, dst_v.GetU16(i));
        out.SetU16(i * 2U + 1U, src_v.GetU16(i));
      }
      break;
    case X86SimdIntOp::PUNPCKLDQ:
      for (size_t i = 0U; i < ndwords / 2U; ++i) {
        out.SetU32(i * 2U, dst_v.GetU32(i));
        out.SetU32(i * 2U + 1U, src_v.GetU32(i));
      }
      break;
    case X86SimdIntOp::PUNPCKLQDQ:
      out.lo = dst_v.lo;
      out.hi = src_v.lo;
      break;
    case X86SimdIntOp::PUNPCKHBW: {
      const size_t half = nbytes / 2U;
      for (size_t i = 0U; i < half; ++i) {
        out.SetU8(i * 2U, dst_v.GetU8(half + i));
        out.SetU8(i * 2U + 1U, src_v.GetU8(half + i));
      }
      break;
    }
    case X86SimdIntOp::PUNPCKHWD: {
      const size_t half = nwords / 2U;
      for (size_t i = 0U; i < half; ++i) {
        out.SetU16(i * 2U, dst_v.GetU16(half + i));
        out.SetU16(i * 2U + 1U, src_v.GetU16(half + i));
      }
      break;
    }
    case X86SimdIntOp::PUNPCKHDQ: {
      const size_t half = ndwords / 2U;
      for (size_t i = 0U; i < half; ++i) {
        out.SetU32(i * 2U, dst_v.GetU32(half + i));
        out.SetU32(i * 2U + 1U, src_v.GetU32(half + i));
      }
      break;
    }
    case X86SimdIntOp::PUNPCKHQDQ:
      out.lo = dst_v.hi;
      out.hi = src_v.hi;
      break;
    case X86SimdIntOp::PACKSSWB:
      for (size_t i = 0U; i < nwords; ++i) {
        out.SetS8(i, SatS8(dst_v.GetS16(i)));
        out.SetS8(nwords + i, SatS8(src_v.GetS16(i)));
      }
      break;
    case X86SimdIntOp::PACKSSDW:
      for (size_t i = 0U; i < ndwords; ++i) {
        out.SetS16(i, SatS16(dst_v.GetS32(i)));
        out.SetS16(ndwords + i, SatS16(src_v.GetS32(i)));
      }
      break;
    case X86SimdIntOp::PACKUSWB:
      for (size_t i = 0U; i < nwords; ++i) {
        out.SetU8(i, SatU8(dst_v.GetS16(i)));
        out.SetU8(nwords + i, SatU8(src_v.GetS16(i)));
      }
      break;
    case X86SimdIntOp::PACKUSDW:
      for (size_t i = 0U; i < ndwords; ++i) {
        out.SetU16(i, SatU16(dst_v.GetS32(i)));
        out.SetU16(ndwords + i, SatU16(src_v.GetS32(i)));
      }
      break;
    case X86SimdIntOp::PSHUFD:
      for (size_t i = 0U; i < 4U; ++i) {
        out.SetU32(i, src_v.GetU32((imm8 >> (i * 2U)) & 3U));
      }
      break;
    case X86SimdIntOp::PSHUFHW:
      out.lo = src_v.lo;
      for (size_t i = 0U; i < 4U; ++i) {
        out.SetU16(4U + i, src_v.GetU16(4U + ((imm8 >> (i * 2U)) & 3U)));
      }
      break;
    case X86SimdIntOp::PSHUFLW:
      out.hi = src_v.hi;
      for (size_t i = 0U; i < 4U; ++i) {
        out.SetU16(i, src_v.GetU16((imm8 >> (i * 2U)) & 3U));
      }
      break;
    case X86SimdIntOp::PSHUFW:
      for (size_t i = 0U; i < 4U; ++i) {
        out.SetU16(i, src_v.GetU16((imm8 >> (i * 2U)) & 3U));
      }
      break;
    case X86SimdIntOp::PSHUFB: {
      const uint8_t idx_mask = is_mmx ? 0x07U : 0x0FU;
      for (size_t i = 0U; i < nbytes; ++i) {
        const uint8_t ctrl = src_v.GetU8(i);
        out.SetU8(i, ((ctrl & 0x80U) != 0U) ? 0U : dst_v.GetU8(ctrl & idx_mask));
      }
      break;
    }
    case X86SimdIntOp::PALIGNR: {
      uint8_t combined[32]{};
      for (size_t i = 0U; i < nbytes; ++i) {
        combined[i] = src_v.GetU8(i);
        combined[nbytes + i] = dst_v.GetU8(i);
      }
      for (size_t i = 0U; i < nbytes; ++i) {
        const size_t pos = static_cast<size_t>(imm8) + i;
        out.SetU8(i, (pos < nbytes * 2U) ? combined[pos] : 0U);
      }
      break;
    }

    // --- Blends ---
    case X86SimdIntOp::BLENDPS:
      for (size_t i = 0U; i < 4U; ++i) {
        out.SetU32(i, ((imm8 & (1U << i)) != 0U) ? src_v.GetU32(i) : dst_v.GetU32(i));
      }
      break;
    case X86SimdIntOp::BLENDPD:
      out.lo = ((imm8 & 1U) != 0U) ? src_v.lo : dst_v.lo;
      out.hi = ((imm8 & 2U) != 0U) ? src_v.hi : dst_v.hi;
      break;
    case X86SimdIntOp::BLENDVPS: {
      const Vec128 mask_v = ReadXmm(*cpu, 0U);
      for (size_t i = 0U; i < 4U; ++i) {
        out.SetU32(i,
                   ((mask_v.GetU32(i) & 0x8000'0000U) != 0U) ? src_v.GetU32(i) : dst_v.GetU32(i));
      }
      break;
    }
    case X86SimdIntOp::BLENDVPD: {
      const Vec128 mask_v = ReadXmm(*cpu, 0U);
      out.lo = ((mask_v.lo & (uint64_t{1} << 63)) != 0ULL) ? src_v.lo : dst_v.lo;
      out.hi = ((mask_v.hi & (uint64_t{1} << 63)) != 0ULL) ? src_v.hi : dst_v.hi;
      break;
    }
    case X86SimdIntOp::PBLENDVB: {
      const Vec128 mask_v = ReadXmm(*cpu, 0U);
      for (size_t i = 0U; i < 16U; ++i) {
        out.SetU8(i, ((mask_v.GetU8(i) & 0x80U) != 0U) ? src_v.GetU8(i) : dst_v.GetU8(i));
      }
      break;
    }
    case X86SimdIntOp::PBLENDW:
      for (size_t i = 0U; i < 8U; ++i) {
        out.SetU16(i, ((imm8 & (1U << i)) != 0U) ? src_v.GetU16(i) : dst_v.GetU16(i));
      }
      break;

    // --- Sign / zero extensions ---
    case X86SimdIntOp::PMOVSXBW:
      for (size_t i = 0U; i < 8U; ++i) {
        out.SetS16(i, static_cast<int16_t>(src_v.GetS8(i)));
      }
      break;
    case X86SimdIntOp::PMOVSXBD:
      for (size_t i = 0U; i < 4U; ++i) {
        out.SetS32(i, static_cast<int32_t>(src_v.GetS8(i)));
      }
      break;
    case X86SimdIntOp::PMOVSXBQ:
      for (size_t i = 0U; i < 2U; ++i) {
        out.SetS64(i, static_cast<int64_t>(src_v.GetS8(i)));
      }
      break;
    case X86SimdIntOp::PMOVSXWD:
      for (size_t i = 0U; i < 4U; ++i) {
        out.SetS32(i, static_cast<int32_t>(src_v.GetS16(i)));
      }
      break;
    case X86SimdIntOp::PMOVSXWQ:
      for (size_t i = 0U; i < 2U; ++i) {
        out.SetS64(i, static_cast<int64_t>(src_v.GetS16(i)));
      }
      break;
    case X86SimdIntOp::PMOVSXDQ:
      for (size_t i = 0U; i < 2U; ++i) {
        out.SetS64(i, static_cast<int64_t>(src_v.GetS32(i)));
      }
      break;
    case X86SimdIntOp::PMOVZXBW:
      for (size_t i = 0U; i < 8U; ++i) {
        out.SetU16(i, static_cast<uint16_t>(src_v.GetU8(i)));
      }
      break;
    case X86SimdIntOp::PMOVZXBD:
      for (size_t i = 0U; i < 4U; ++i) {
        out.SetU32(i, static_cast<uint32_t>(src_v.GetU8(i)));
      }
      break;
    case X86SimdIntOp::PMOVZXBQ:
      for (size_t i = 0U; i < 2U; ++i) {
        out.SetU64(i, static_cast<uint64_t>(src_v.GetU8(i)));
      }
      break;
    case X86SimdIntOp::PMOVZXWD:
      for (size_t i = 0U; i < 4U; ++i) {
        out.SetU32(i, static_cast<uint32_t>(src_v.GetU16(i)));
      }
      break;
    case X86SimdIntOp::PMOVZXWQ:
      for (size_t i = 0U; i < 2U; ++i) {
        out.SetU64(i, static_cast<uint64_t>(src_v.GetU16(i)));
      }
      break;
    case X86SimdIntOp::PMOVZXDQ:
      for (size_t i = 0U; i < 2U; ++i) {
        out.SetU64(i, static_cast<uint64_t>(src_v.GetU32(i)));
      }
      break;

    // --- Element inserts ---
    case X86SimdIntOp::PINSRB:
      out = dst_v;
      out.SetU8(imm8 & 15U, static_cast<uint8_t>(src_v.lo));
      break;
    case X86SimdIntOp::PINSRW:
      out = dst_v;
      out.SetU16(imm8 & (is_mmx ? 3U : 7U), static_cast<uint16_t>(src_v.lo));
      break;
    case X86SimdIntOp::PINSRD:
      out = dst_v;
      out.SetU32(imm8 & 3U, static_cast<uint32_t>(src_v.lo));
      break;
    case X86SimdIntOp::PINSRQ:
      out = dst_v;
      out.SetU64(imm8 & 1U, src_v.lo);
      break;
    case X86SimdIntOp::INSERTPS: {
      const uint32_t elem = is_mem ? src_v.GetU32(0U) : src_v.GetU32((imm8 >> 6) & 3U);
      out = dst_v;
      out.SetU32((imm8 >> 4) & 3U, elem);
      for (size_t i = 0U; i < 4U; ++i) {
        if ((imm8 & (1U << i)) != 0U) {
          out.SetU32(i, 0U);
        }
      }
      break;
    }

    default:
      break;
  }

  commit_vec(out);
  return 0ULL;
}

// -----------------------------------------------------------------------------
// `HelperX86X87Exec`
// -----------------------------------------------------------------------------

uint64_t HelperX86X87Exec(CpuState* cpu, uint64_t packed, uint64_t ea, uint64_t pc,
                          uint64_t insns) noexcept {
  X86RuntimeEnv* env = EnvOf(cpu);
  if (env == nullptr || env->mmu == nullptr || env->sysregs == nullptr) {
    return 0ULL;
  }

  const auto op = static_cast<X86X87Op>(packed & 0xFFULL);
  const uint8_t sub = static_cast<uint8_t>((packed >> 8) & 0xFULL);
  const uint8_t mem_size = static_cast<uint8_t>((packed >> 12) & 0xFFULL);
  const bool is_ss_seg = ((packed >> 20) & 1ULL) != 0ULL;
  const bool check_pending_mf = ((packed >> 21) & 1ULL) != 0ULL;
  const uint16_t fop = static_cast<uint16_t>((packed >> 22) & 0x07FFULL);

  X86FpuState& fpu = env->sysregs->Fpu();
  if ((check_pending_mf || op == X86X87Op::FWAIT) && fpu.HasPendingUnmaskedException() &&
      (env->sysregs->Cr0() & kX86Cr0Ne) != 0ULL) {
    RaiseAndExit(cpu, MakeX86Exception(X86Exception::MF), pc, insns);
    return 0ULL;
  }

  bool succeeded = true;
  bool track_fdp = false;

  switch (op) {
    case X86X87Op::FWAIT:
      break;

    case X86X87Op::EMMS:
      fpu.Emms();
      break;

    case X86X87Op::FLD_MEM: {
      if (mem_size != 4U && mem_size != 8U && mem_size != 10U) {
        return 0ULL;
      }
      uint8_t buf[10]{};
      if (!LoadMemChecked(cpu, env, ea, buf, mem_size, /*align16=*/false, is_ss_seg, pc, insns)) {
        return 0ULL;
      }
      softfp::Float80 val{};
      uint32_t flags = 0U;
      if (!LoadF80FromMem(buf, mem_size, val, flags)) {
        return 0ULL;
      }
      if (!HasUnmaskedX87Exc(fpu, flags)) {
        X87Push(fpu, val);
      }
      CommitX87ExcFlags(fpu, flags);
      track_fdp = true;
      break;
    }

    case X86X87Op::FLD_REG: {
      const uint8_t src_phys = fpu.PhysIndex(sub & 7U);
      if (fpu.IsEmpty(src_phys)) {
        RaiseX87Underflow(fpu);
        if ((fpu.fcw & kX86FcwIm) != 0U) {
          X87Push(fpu, softfp::kF80Indefinite);
        }
      } else {
        X87Push(fpu, fpu.st_phys[src_phys]);
      }
      break;
    }

    case X86X87Op::FILD_MEM: {
      if (mem_size != 2U && mem_size != 4U && mem_size != 8U) {
        return 0ULL;
      }
      uint8_t buf[8]{};
      if (!LoadMemChecked(cpu, env, ea, buf, mem_size, /*align16=*/false, is_ss_seg, pc, insns)) {
        return 0ULL;
      }
      X87Push(fpu, softfp::Int64ToF80(ReadSignedIntFromMem(buf, mem_size)));
      track_fdp = true;
      break;
    }

    case X86X87Op::FBLD_MEM: {
      uint8_t buf[10]{};
      if (!LoadMemChecked(cpu, env, ea, buf, 10U, /*align16=*/false, is_ss_seg, pc, insns)) {
        return 0ULL;
      }
      X87Push(fpu, softfp::BcdToF80(buf));
      track_fdp = true;
      break;
    }

    case X86X87Op::FLD_CONST:
      X87LoadConst(fpu, static_cast<X87Const>(sub));
      break;

    case X86X87Op::FST_MEM:
    case X86X87Op::FSTP_MEM: {
      if (mem_size != 4U && mem_size != 8U && mem_size != 10U) {
        return 0ULL;
      }
      const bool pop = (op == X86X87Op::FSTP_MEM);
      if (!CheckCanonicalAndAlign(cpu, ea, /*align16=*/false, is_ss_seg, pc, insns)) {
        return 0ULL;
      }
      const uint8_t top = fpu.Top();
      if (fpu.IsEmpty(top)) {
        uint8_t buf[10]{};
        if ((fpu.fcw & kX86FcwIm) != 0U) {
          if (mem_size == 4U) {
            WriteLe32(buf, 0xFFC0'0000U);
          } else if (mem_size == 8U) {
            WriteLe64(buf, 0xFFF8'0000'0000'0000ULL);
          } else {
            softfp::StoreFloat80(softfp::kF80Indefinite, buf);
          }
          if (!env->mmu->StoreBytes(*cpu, *env->sysregs, ea, buf, mem_size, is_ss_seg,
                                    &env->gdb_watch_info)) {
            RecordTrapOrWatchExit(cpu, pc, insns);
            return 0ULL;
          }
          RaiseX87Underflow(fpu);
          if (pop) {
            fpu.Pop();
          }
        } else {
          RaiseX87Underflow(fpu);
        }
        track_fdp = true;
        break;
      }

      uint8_t buf[10]{};
      uint32_t flags = 0U;
      const softfp::RoundMode rm = FcwRoundMode(fpu.fcw);
      if (mem_size == 4U) {
        WriteLe32(buf, softfp::F80ToF32(fpu.st_phys[top], rm, flags));
      } else if (mem_size == 8U) {
        WriteLe64(buf, softfp::F80ToF64(fpu.st_phys[top], rm, flags));
      } else {
        softfp::StoreFloat80(fpu.st_phys[top], buf);
      }

      if (HasUnmaskedX87StoreSuppressExc(fpu, flags)) {
        CommitX87ExcFlags(fpu, flags);
        track_fdp = true;
        break;
      }
      if (!env->mmu->StoreBytes(*cpu, *env->sysregs, ea, buf, mem_size, is_ss_seg,
                                &env->gdb_watch_info)) {
        RecordTrapOrWatchExit(cpu, pc, insns);
        return 0ULL;
      }
      CommitX87ExcFlags(fpu, flags);
      if (pop) {
        fpu.Pop();
      }
      track_fdp = true;
      break;
    }

    case X86X87Op::FST_REG:
    case X86X87Op::FSTP_REG: {
      const uint8_t top = fpu.Top();
      const uint8_t dst_phys = fpu.PhysIndex(sub & 7U);
      if (fpu.IsEmpty(top)) {
        RaiseX87Underflow(fpu);
        if ((fpu.fcw & kX86FcwIm) != 0U) {
          fpu.st_phys[dst_phys] = softfp::kF80Indefinite;
          fpu.SetNonEmpty(dst_phys);
          if (op == X86X87Op::FSTP_REG) {
            fpu.Pop();
          }
        }
      } else {
        fpu.st_phys[dst_phys] = fpu.st_phys[top];
        fpu.SetNonEmpty(dst_phys);
        if (op == X86X87Op::FSTP_REG) {
          fpu.Pop();
        }
      }
      break;
    }

    case X86X87Op::FIST_MEM:
    case X86X87Op::FISTP_MEM:
    case X86X87Op::FISTTP_MEM: {
      if (mem_size != 2U && mem_size != 4U && mem_size != 8U) {
        return 0ULL;
      }
      const bool pop = (op == X86X87Op::FISTP_MEM || op == X86X87Op::FISTTP_MEM);
      const softfp::RoundMode rm =
          (op == X86X87Op::FISTTP_MEM) ? softfp::RoundMode::ZERO : FcwRoundMode(fpu.fcw);
      if (!CheckCanonicalAndAlign(cpu, ea, /*align16=*/false, is_ss_seg, pc, insns)) {
        return 0ULL;
      }
      const uint8_t top = fpu.Top();
      uint8_t buf[8]{};
      uint32_t flags = 0U;
      if (fpu.IsEmpty(top)) {
        if ((fpu.fcw & kX86FcwIm) != 0U) {
          if (mem_size == 2U) {
            WriteLe16(buf, 0x8000U);
          } else if (mem_size == 4U) {
            WriteLe32(buf, 0x8000'0000U);
          } else {
            WriteLe64(buf, 0x8000'0000'0000'0000ULL);
          }
          if (!env->mmu->StoreBytes(*cpu, *env->sysregs, ea, buf, mem_size, is_ss_seg,
                                    &env->gdb_watch_info)) {
            RecordTrapOrWatchExit(cpu, pc, insns);
            return 0ULL;
          }
          RaiseX87Underflow(fpu);
          if (pop) {
            fpu.Pop();
          }
        } else {
          RaiseX87Underflow(fpu);
        }
        track_fdp = true;
        break;
      }

      if (mem_size == 2U) {
        WriteLe16(buf, static_cast<uint16_t>(softfp::F80ToInt16(fpu.st_phys[top], rm, flags)));
      } else if (mem_size == 4U) {
        WriteLe32(buf, static_cast<uint32_t>(softfp::F80ToInt32(fpu.st_phys[top], rm, flags)));
      } else {
        WriteLe64(buf, static_cast<uint64_t>(softfp::F80ToInt64(fpu.st_phys[top], rm, flags)));
      }
      if (HasUnmaskedX87StoreSuppressExc(fpu, flags)) {
        CommitX87ExcFlags(fpu, flags);
        track_fdp = true;
        break;
      }
      if (!env->mmu->StoreBytes(*cpu, *env->sysregs, ea, buf, mem_size, is_ss_seg,
                                &env->gdb_watch_info)) {
        RecordTrapOrWatchExit(cpu, pc, insns);
        return 0ULL;
      }
      CommitX87ExcFlags(fpu, flags);
      if (pop) {
        fpu.Pop();
      }
      track_fdp = true;
      break;
    }

    case X86X87Op::FBSTP_MEM: {
      if (!CheckCanonicalAndAlign(cpu, ea, /*align16=*/false, is_ss_seg, pc, insns)) {
        return 0ULL;
      }
      const uint8_t top = fpu.Top();
      uint8_t buf[10]{};
      uint32_t flags = 0U;
      if (fpu.IsEmpty(top)) {
        if ((fpu.fcw & kX86FcwIm) != 0U) {
          // Intel SDM packed BCD indefinite: `0xFF_FF_C0_00_00_00_00_00_00_00`.
          buf[7] = 0xC0U;
          buf[8] = 0xFFU;
          buf[9] = 0xFFU;
          if (!env->mmu->StoreBytes(*cpu, *env->sysregs, ea, buf, 10U, is_ss_seg,
                                    &env->gdb_watch_info)) {
            RecordTrapOrWatchExit(cpu, pc, insns);
            return 0ULL;
          }
          RaiseX87Underflow(fpu);
          fpu.Pop();
        } else {
          RaiseX87Underflow(fpu);
        }
        track_fdp = true;
        break;
      }

      softfp::F80ToBcd(fpu.st_phys[top], FcwRoundMode(fpu.fcw), buf, flags);
      if (HasUnmaskedX87StoreSuppressExc(fpu, flags)) {
        CommitX87ExcFlags(fpu, flags);
        track_fdp = true;
        break;
      }
      if (!env->mmu->StoreBytes(*cpu, *env->sysregs, ea, buf, 10U, is_ss_seg,
                                &env->gdb_watch_info)) {
        RecordTrapOrWatchExit(cpu, pc, insns);
        return 0ULL;
      }
      CommitX87ExcFlags(fpu, flags);
      fpu.Pop();
      track_fdp = true;
      break;
    }

    case X86X87Op::FXCH:
      X87Fxch(fpu, sub & 7U);
      break;

    case X86X87Op::ARITH_MEM: {
      if (mem_size != 4U && mem_size != 8U) {
        return 0ULL;
      }
      uint8_t buf[8]{};
      if (!LoadMemChecked(cpu, env, ea, buf, mem_size, /*align16=*/false, is_ss_seg, pc, insns)) {
        return 0ULL;
      }
      softfp::Float80 val{};
      uint32_t cvt_flags = 0U;
      if (!LoadF80FromMem(buf, mem_size, val, cvt_flags)) {
        return 0ULL;
      }
      CommitX87ExcFlags(fpu, cvt_flags);
      if (!HasUnmaskedX87Exc(fpu, cvt_flags)) {
        X87ArithMem(fpu, static_cast<X87ArithOp>(sub), val);
      }
      track_fdp = true;
      break;
    }

    case X86X87Op::ARITH_INT: {
      if (mem_size != 2U && mem_size != 4U) {
        return 0ULL;
      }
      uint8_t buf[4]{};
      if (!LoadMemChecked(cpu, env, ea, buf, mem_size, /*align16=*/false, is_ss_seg, pc, insns)) {
        return 0ULL;
      }
      X87ArithMem(fpu, static_cast<X87ArithOp>(sub),
                  softfp::Int64ToF80(ReadSignedIntFromMem(buf, mem_size)));
      track_fdp = true;
      break;
    }

    case X86X87Op::ARITH_REG: {
      const uint8_t dst_st = static_cast<uint8_t>(mem_size & 7U);
      const uint8_t src_st = static_cast<uint8_t>((mem_size >> 3) & 7U);
      const bool pop = (mem_size & 0x40U) != 0U;
      X87ArithReg(fpu, static_cast<X87ArithOp>(sub), dst_st, src_st, pop);
      break;
    }

    case X86X87Op::FSQRT:
      X87Sqrt(fpu);
      break;
    case X86X87Op::FCHS:
      X87Chs(fpu);
      break;
    case X86X87Op::FABS:
      X87Abs(fpu);
      break;
    case X86X87Op::FRNDINT:
      X87RndInt(fpu);
      break;
    case X86X87Op::FPREM:
      X87Prem(fpu, /*ieee_nearest=*/false);
      break;
    case X86X87Op::FPREM1:
      X87Prem(fpu, /*ieee_nearest=*/true);
      break;
    case X86X87Op::FSCALE:
      X87Scale(fpu);
      break;
    case X86X87Op::FXTRACT:
      X87Extract(fpu);
      break;

    case X86X87Op::FCOM_MEM: {
      if (mem_size != 4U && mem_size != 8U) {
        return 0ULL;
      }
      uint8_t buf[8]{};
      if (!LoadMemChecked(cpu, env, ea, buf, mem_size, /*align16=*/false, is_ss_seg, pc, insns)) {
        return 0ULL;
      }
      softfp::Float80 val{};
      uint32_t cvt_flags = 0U;
      if (!LoadF80FromMem(buf, mem_size, val, cvt_flags)) {
        return 0ULL;
      }
      CommitX87ExcFlags(fpu, cvt_flags);
      if (!HasUnmaskedX87Exc(fpu, cvt_flags)) {
        X87Compare(fpu, val, /*unordered=*/false, sub);
      }
      track_fdp = true;
      break;
    }

    case X86X87Op::FICOM_MEM: {
      if (mem_size != 2U && mem_size != 4U) {
        return 0ULL;
      }
      uint8_t buf[4]{};
      if (!LoadMemChecked(cpu, env, ea, buf, mem_size, /*align16=*/false, is_ss_seg, pc, insns)) {
        return 0ULL;
      }
      X87Compare(fpu, softfp::Int64ToF80(ReadSignedIntFromMem(buf, mem_size)), /*unordered=*/false,
                 sub);
      track_fdp = true;
      break;
    }

    case X86X87Op::FCOM_REG:
      X87CompareReg(fpu, sub & 7U, /*unordered=*/false, mem_size);
      break;
    case X86X87Op::FUCOM_REG:
      X87CompareReg(fpu, sub & 7U, /*unordered=*/true, mem_size);
      break;

    case X86X87Op::FCOMI_REG:
    case X86X87Op::FUCOMI_REG: {
      X87ExecResult res = X87ExecResult::OK;
      const uint64_t rflags_bits =
          X87CompareRflags(fpu, sub & 7U, op == X86X87Op::FUCOMI_REG, mem_size != 0U, &res);
      if (res == X87ExecResult::OK) {
        SetArithRflags(*cpu, rflags_bits);
      }
      break;
    }

    case X86X87Op::FTST:
      X87Compare(fpu, softfp::kF80PosZero, /*unordered=*/false, 0U);
      break;
    case X86X87Op::FXAM:
      X87Fxam(fpu);
      break;
    case X86X87Op::FCMOV:
      X87Cmov(fpu, sub & 7U, EvalX87CmovCond(mem_size, ReadMaterializedRflags(*cpu)));
      break;

    case X86X87Op::FSIN:
      X87Sin(fpu);
      break;
    case X86X87Op::FCOS:
      X87Cos(fpu);
      break;
    case X86X87Op::FSINCOS:
      X87SinCos(fpu);
      break;
    case X86X87Op::FPTAN:
      X87Ptan(fpu);
      break;
    case X86X87Op::FPATAN:
      X87Patan(fpu);
      break;
    case X86X87Op::FYL2X:
      X87Yl2x(fpu);
      break;
    case X86X87Op::FYL2XP1:
      X87Yl2xp1(fpu);
      break;
    case X86X87Op::F2XM1:
      X87F2xm1(fpu);
      break;

    case X86X87Op::FNINIT:
      X87Fninit(fpu);
      break;

    case X86X87Op::FLDCW: {
      uint8_t buf[2]{};
      if (!LoadMemChecked(cpu, env, ea, buf, 2U, /*align16=*/false, is_ss_seg, pc, insns)) {
        return 0ULL;
      }
      X87Fldcw(fpu, ReadLe16(buf));
      break;
    }

    case X86X87Op::FNSTCW: {
      uint8_t buf[2]{};
      WriteLe16(buf, fpu.fcw);
      succeeded = StoreMemChecked(cpu, env, ea, buf, 2U, /*align16=*/false, is_ss_seg, pc, insns);
      break;
    }

    case X86X87Op::FNSTSW_MEM: {
      uint8_t buf[2]{};
      WriteLe16(buf, fpu.fsw);
      succeeded = StoreMemChecked(cpu, env, ea, buf, 2U, /*align16=*/false, is_ss_seg, pc, insns);
      break;
    }

    case X86X87Op::FNSTSW_AX:
      cpu->gpr[kRax] = (cpu->gpr[kRax] & ~0xFFFFULL) | static_cast<uint64_t>(fpu.fsw);
      break;

    case X86X87Op::FNCLEX:
      X87Fnclex(fpu);
      break;

    case X86X87Op::FFREE:
      X87Ffree(fpu, sub & 7U, mem_size != 0U);
      break;
    case X86X87Op::FDECSTP:
      X87Fdecstp(fpu);
      break;
    case X86X87Op::FINCSTP:
      X87Fincstp(fpu);
      break;

    case X86X87Op::FNSAVE: {
      // Save on a copy first so `#PF`/`#GP`/`#SS` does not re-initialize `fpu`.
      X86FpuState copy = fpu;
      uint8_t buf[108]{};
      X87Save108(copy, buf);
      if (!StoreMemChecked(cpu, env, ea, buf, 108U, /*align16=*/false, is_ss_seg, pc, insns)) {
        return 0ULL;
      }
      fpu = copy;
      break;
    }

    case X86X87Op::FRSTOR: {
      uint8_t buf[108]{};
      if (!LoadMemChecked(cpu, env, ea, buf, 108U, /*align16=*/false, is_ss_seg, pc, insns)) {
        return 0ULL;
      }
      X87Load108(fpu, buf);
      break;
    }

    case X86X87Op::FNSTENV: {
      // Save on a copy first so `#PF`/`#GP`/`#SS` leaves `FCW` unmasked.
      X86FpuState copy = fpu;
      uint8_t buf[28]{};
      X87SaveEnv28(copy, buf);
      if (!StoreMemChecked(cpu, env, ea, buf, 28U, /*align16=*/false, is_ss_seg, pc, insns)) {
        return 0ULL;
      }
      fpu = copy;
      break;
    }

    case X86X87Op::FLDENV: {
      uint8_t buf[28]{};
      if (!LoadMemChecked(cpu, env, ea, buf, 28U, /*align16=*/false, is_ss_seg, pc, insns)) {
        return 0ULL;
      }
      X87LoadEnv28(fpu, buf);
      break;
    }
  }

  if (succeeded && !IsX87ControlOp(op)) {
    fpu.fip = pc;
    fpu.fop = fop;
    if (track_fdp) {
      fpu.fdp = ea;
    }
  }
  return 0ULL;
}

// -----------------------------------------------------------------------------
// `HelperX86FxsaveFxrstor`
// -----------------------------------------------------------------------------

uint64_t HelperX86FxsaveFxrstor(CpuState* cpu, uint64_t packed, uint64_t vaddr, uint64_t pc,
                                uint64_t insns) noexcept {
  X86RuntimeEnv* env = EnvOf(cpu);
  if (env == nullptr || env->mmu == nullptr || env->sysregs == nullptr) {
    return 0ULL;
  }

  const auto op = static_cast<X86FxStateOp>(packed & 0xFULL);
  const bool is_64 = ((packed >> 4) & 1ULL) != 0ULL;
  const bool is_ss_seg = ((packed >> 5) & 1ULL) != 0ULL;
  X86FpuState& fpu = env->sysregs->Fpu();

  switch (op) {
    case X86FxStateOp::FXSAVE: {
      uint8_t buf[512]{};
      WriteLe16(buf + 0, fpu.fcw);
      WriteLe16(buf + 2, fpu.fsw);
      buf[4] = fpu.ftw_abridged;
      buf[5] = 0U;
      WriteLe16(buf + 6, static_cast<uint16_t>(fpu.fop & 0x07FFU));
      if (is_64) {
        WriteLe64(buf + 8, fpu.fip);
        WriteLe64(buf + 16, fpu.fdp);
      } else {
        WriteLe32(buf + 8, static_cast<uint32_t>(fpu.fip));
        WriteLe16(buf + 12, fpu.fcs);
        WriteLe32(buf + 16, static_cast<uint32_t>(fpu.fdp));
        WriteLe16(buf + 20, fpu.fds);
      }
      WriteLe32(buf + 24, static_cast<uint32_t>(X86Mxcsr(*cpu)));
      WriteLe32(buf + 28, kX86MxcsrValidMask);
      for (uint8_t i = 0U; i < 8U; ++i) {
        softfp::StoreFloat80(fpu.ConstSt(i), buf + 32 + (static_cast<size_t>(i) * 16U));
      }
      for (uint8_t i = 0U; i < 16U; ++i) {
        WriteLe64(buf + 160 + (static_cast<size_t>(i) * 16U), cpu->fpr[i]);
        WriteLe64(buf + 168 + (static_cast<size_t>(i) * 16U), cpu->vreg_hi[i]);
      }
      StoreMemChecked(cpu, env, vaddr, buf, sizeof(buf), /*align16=*/true, is_ss_seg, pc, insns);
      break;
    }

    case X86FxStateOp::FXRSTOR: {
      uint8_t buf[512]{};
      if (!LoadMemChecked(cpu, env, vaddr, buf, sizeof(buf), /*align16=*/true, is_ss_seg, pc,
                          insns)) {
        return 0ULL;
      }
      const uint32_t new_mxcsr = ReadLe32(buf + 24);
      if ((new_mxcsr & ~kX86MxcsrValidMask) != 0U) {
        RaiseAndExit(cpu, MakeX86Exception(X86Exception::GP, true, 0U), pc, insns);
        return 0ULL;
      }

      fpu.fcw = ReadLe16(buf + 0);
      fpu.fsw = ReadLe16(buf + 2);
      fpu.ftw_abridged = buf[4];
      fpu.fop = static_cast<uint16_t>(ReadLe16(buf + 6) & 0x07FFU);
      if (is_64) {
        fpu.fip = ReadLe64(buf + 8);
        fpu.fdp = ReadLe64(buf + 16);
      } else {
        fpu.fip = static_cast<uint64_t>(ReadLe32(buf + 8));
        fpu.fcs = ReadLe16(buf + 12);
        fpu.fdp = static_cast<uint64_t>(ReadLe32(buf + 16));
        fpu.fds = ReadLe16(buf + 20);
      }
      fpu.SyncEsAndBusy();
      X86Mxcsr(*cpu) = static_cast<uint64_t>(new_mxcsr);
      for (uint8_t i = 0U; i < 8U; ++i) {
        fpu.St(i) = softfp::LoadFloat80(buf + 32 + (static_cast<size_t>(i) * 16U));
      }
      for (uint8_t i = 0U; i < 16U; ++i) {
        cpu->fpr[i] = ReadLe64(buf + 160 + (static_cast<size_t>(i) * 16U));
        cpu->vreg_hi[i] = ReadLe64(buf + 168 + (static_cast<size_t>(i) * 16U));
      }
      break;
    }

    case X86FxStateOp::LDMXCSR: {
      uint8_t buf[4]{};
      if (!LoadMemChecked(cpu, env, vaddr, buf, 4U, /*align16=*/false, is_ss_seg, pc, insns)) {
        return 0ULL;
      }
      const uint32_t new_mxcsr = ReadLe32(buf);
      if ((new_mxcsr & ~kX86MxcsrValidMask) != 0U) {
        RaiseAndExit(cpu, MakeX86Exception(X86Exception::GP, true, 0U), pc, insns);
        return 0ULL;
      }
      X86Mxcsr(*cpu) = static_cast<uint64_t>(new_mxcsr);
      break;
    }

    case X86FxStateOp::STMXCSR: {
      uint8_t buf[4]{};
      WriteLe32(buf, static_cast<uint32_t>(X86Mxcsr(*cpu)));
      StoreMemChecked(cpu, env, vaddr, buf, 4U, /*align16=*/false, is_ss_seg, pc, insns);
      break;
    }
  }
  return 0ULL;
}

// -----------------------------------------------------------------------------
// `HelperX86Crc32` & `HelperX86Clts`
// -----------------------------------------------------------------------------

uint64_t HelperX86Crc32(CpuState* /*cpu*/, uint64_t acc, uint64_t data, uint64_t bytes,
                        uint64_t /*unused*/) noexcept {
  return static_cast<uint64_t>(
      X86Crc32(static_cast<uint32_t>(acc), data, static_cast<uint8_t>(bytes)));
}

uint64_t HelperX86Clts(CpuState* cpu, uint64_t pc, uint64_t insns, uint64_t /*unused1*/,
                       uint64_t /*unused2*/) noexcept {
  X86RuntimeEnv* env = EnvOf(cpu);
  if (env == nullptr || env->sysregs == nullptr) {
    return 0ULL;
  }
  if (env->sysregs->Cpl() != 0U) {
    RaiseAndExit(cpu, MakeX86Exception(X86Exception::GP, true, 0U), pc, insns);
    return 0ULL;
  }
  const uint32_t chg = env->sysregs->ClearCr0Ts();
  if (chg != x86_sysreg_change::kNone) {
    if (env->on_flush_spec_vaddr) {
      env->on_flush_spec_vaddr(/*user_only=*/false, /*fp_only=*/true);
    } else if (env->on_flush_vaddr_cache) {
      env->on_flush_vaddr_cache();
    }
    cpu->exec_budget = 0;
  }
  return 0ULL;
}

}  // namespace prism
