// =============================================================================
// core/arch/x86_64/x86_simd_sse4.cpp — x86_64 SSE4.2, x87, FXSAVE & Misc Helpers
// =============================================================================
//
// Implements the SSE4.2 string comparison engine (`x86_simd_detail::EvalPcmpStr`)
// and the remaining C-ABI helpers declared in `x86_simd_helpers.hpp`:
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
#include <cstddef>
#include <cstdint>

#include "core/arch/x86_64/x86_defs.hpp"
#include "core/arch/x86_64/x86_flags.hpp"
#include "core/arch/x86_64/x86_fp_helpers.hpp"
#include "core/arch/x86_64/x86_runtime_helpers.hpp"
#include "core/arch/x86_64/x86_simd_internal.hpp"
#include "core/arch/x86_64/x86_sysregs.hpp"
#include "core/cpu/softfp.hpp"
#include "core/cpu/softfp_f80.hpp"
#include "core/endian.hpp"

namespace prism {
namespace {

using x86_simd_detail::CheckCanonicalAndAlign;
using x86_simd_detail::EnvOf;
using x86_simd_detail::LoadMemChecked;
using x86_simd_detail::RaiseAndExit;
using x86_simd_detail::RecordTrapOrWatchExit;
using x86_simd_detail::SetArithRflags;
using x86_simd_detail::StoreMemChecked;
using x86_simd_detail::Vec128;
using x86_simd_detail::WriteXmm;

constexpr size_t kRax = static_cast<size_t>(X86Gpr::RAX);
constexpr size_t kRcx = static_cast<size_t>(X86Gpr::RCX);
constexpr size_t kRdx = static_cast<size_t>(X86Gpr::RDX);

// -----------------------------------------------------------------------------
// SSE4.2 `PCMPESTRM` / `PCMPESTRI` / `PCMPISTRM` / `PCMPISTRI` Helpers
// -----------------------------------------------------------------------------

int32_t ExtractStrElem(const Vec128& v, size_t idx, bool word_elem, bool signed_elem) noexcept {
  if (word_elem) {
    return signed_elem ? static_cast<int32_t>(v.GetS16(idx)) : static_cast<int32_t>(v.GetU16(idx));
  }
  return signed_elem ? static_cast<int32_t>(v.GetS8(idx)) : static_cast<int32_t>(v.GetU8(idx));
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
      out = softfp::F32ToF80(LoadLe32(buf), flags_out);
      return true;
    case 8U:
      out = softfp::F64ToF80(LoadLe64(buf), flags_out);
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
      return static_cast<int16_t>(LoadLe16(buf));
    case 4U:
      return static_cast<int32_t>(LoadLe32(buf));
    case 8U:
      return static_cast<int64_t>(LoadLe64(buf));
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
// SSE4.2 `PCMPESTRM` / `PCMPESTRI` / `PCMPISTRM` / `PCMPISTRI` Engine
// -----------------------------------------------------------------------------

namespace x86_simd_detail {

void EvalPcmpStr(CpuState& cpu, const Vec128& a, const Vec128& b, uint8_t imm8, bool is_explicit,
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

}  // namespace x86_simd_detail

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
            StoreLe32(buf, 0xFFC0'0000U);
          } else if (mem_size == 8U) {
            StoreLe64(buf, 0xFFF8'0000'0000'0000ULL);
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
        StoreLe32(buf, softfp::F80ToF32(fpu.st_phys[top], rm, flags));
      } else if (mem_size == 8U) {
        StoreLe64(buf, softfp::F80ToF64(fpu.st_phys[top], rm, flags));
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
            StoreLe16(buf, 0x8000U);
          } else if (mem_size == 4U) {
            StoreLe32(buf, 0x8000'0000U);
          } else {
            StoreLe64(buf, 0x8000'0000'0000'0000ULL);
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
        StoreLe16(buf, static_cast<uint16_t>(softfp::F80ToInt16(fpu.st_phys[top], rm, flags)));
      } else if (mem_size == 4U) {
        StoreLe32(buf, static_cast<uint32_t>(softfp::F80ToInt32(fpu.st_phys[top], rm, flags)));
      } else {
        StoreLe64(buf, static_cast<uint64_t>(softfp::F80ToInt64(fpu.st_phys[top], rm, flags)));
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
      X87Fldcw(fpu, LoadLe16(buf));
      break;
    }

    case X86X87Op::FNSTCW: {
      uint8_t buf[2]{};
      StoreLe16(buf, fpu.fcw);
      succeeded = StoreMemChecked(cpu, env, ea, buf, 2U, /*align16=*/false, is_ss_seg, pc, insns);
      break;
    }

    case X86X87Op::FNSTSW_MEM: {
      uint8_t buf[2]{};
      StoreLe16(buf, fpu.fsw);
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
      StoreLe16(buf + 0, fpu.fcw);
      StoreLe16(buf + 2, fpu.fsw);
      buf[4] = fpu.ftw_abridged;
      buf[5] = 0U;
      StoreLe16(buf + 6, static_cast<uint16_t>(fpu.fop & 0x07FFU));
      if (is_64) {
        StoreLe64(buf + 8, fpu.fip);
        StoreLe64(buf + 16, fpu.fdp);
      } else {
        StoreLe32(buf + 8, static_cast<uint32_t>(fpu.fip));
        StoreLe16(buf + 12, fpu.fcs);
        StoreLe32(buf + 16, static_cast<uint32_t>(fpu.fdp));
        StoreLe16(buf + 20, fpu.fds);
      }
      StoreLe32(buf + 24, static_cast<uint32_t>(X86Mxcsr(*cpu)));
      StoreLe32(buf + 28, kX86MxcsrValidMask);
      for (uint8_t i = 0U; i < 8U; ++i) {
        softfp::StoreFloat80(fpu.ConstSt(i), buf + 32 + (static_cast<size_t>(i) * 16U));
      }
      for (uint8_t i = 0U; i < 16U; ++i) {
        StoreLe64(buf + 160 + (static_cast<size_t>(i) * 16U), cpu->vreg_lo[i]);
        StoreLe64(buf + 168 + (static_cast<size_t>(i) * 16U), cpu->vreg_hi[i]);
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
      const uint32_t new_mxcsr = LoadLe32(buf + 24);
      if ((new_mxcsr & ~kX86MxcsrValidMask) != 0U) {
        RaiseAndExit(cpu, MakeX86Exception(X86Exception::GP, true, 0U), pc, insns);
        return 0ULL;
      }

      fpu.fcw = LoadLe16(buf + 0);
      fpu.fsw = LoadLe16(buf + 2);
      fpu.ftw_abridged = buf[4];
      fpu.fop = static_cast<uint16_t>(LoadLe16(buf + 6) & 0x07FFU);
      if (is_64) {
        fpu.fip = LoadLe64(buf + 8);
        fpu.fdp = LoadLe64(buf + 16);
      } else {
        fpu.fip = static_cast<uint64_t>(LoadLe32(buf + 8));
        fpu.fcs = LoadLe16(buf + 12);
        fpu.fdp = static_cast<uint64_t>(LoadLe32(buf + 16));
        fpu.fds = LoadLe16(buf + 20);
      }
      fpu.SyncEsAndBusy();
      X86Mxcsr(*cpu) = static_cast<uint64_t>(new_mxcsr);
      for (uint8_t i = 0U; i < 8U; ++i) {
        fpu.St(i) = softfp::LoadFloat80(buf + 32 + (static_cast<size_t>(i) * 16U));
      }
      for (uint8_t i = 0U; i < 16U; ++i) {
        cpu->vreg_lo[i] = LoadLe64(buf + 160 + (static_cast<size_t>(i) * 16U));
        cpu->vreg_hi[i] = LoadLe64(buf + 168 + (static_cast<size_t>(i) * 16U));
      }
      break;
    }

    case X86FxStateOp::LDMXCSR: {
      uint8_t buf[4]{};
      if (!LoadMemChecked(cpu, env, vaddr, buf, 4U, /*align16=*/false, is_ss_seg, pc, insns)) {
        return 0ULL;
      }
      const uint32_t new_mxcsr = LoadLe32(buf);
      if ((new_mxcsr & ~kX86MxcsrValidMask) != 0U) {
        RaiseAndExit(cpu, MakeX86Exception(X86Exception::GP, true, 0U), pc, insns);
        return 0ULL;
      }
      X86Mxcsr(*cpu) = static_cast<uint64_t>(new_mxcsr);
      break;
    }

    case X86FxStateOp::STMXCSR: {
      uint8_t buf[4]{};
      StoreLe32(buf, static_cast<uint32_t>(X86Mxcsr(*cpu)));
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
