// =============================================================================
// core/arch/x86_64/x86_runtime_helpers.cpp — x86_64 Helper Table & Core ALU
// =============================================================================
//
// Builds the default `X86HelperTable` and implements the condition-code and
// integer division C-ABI helpers (`HelperX86ComputeRflags`, `HelperX86EvalCond`,
// `HelperX86DivU64`, `HelperX86DivS64`). Memory/atomic/string helpers live in
// `x86_mem_helpers.cpp`; system/I/O/trap helpers live in `x86_sys_helpers.cpp`.
// =============================================================================

#include "core/arch/x86_64/x86_runtime_helpers.hpp"

#include <cstdint>
#include <limits>

#include "core/arch/x86_64/x86_defs.hpp"
#include "core/arch/x86_64/x86_flags.hpp"
#include "core/arch/x86_64/x86_runtime_internal.hpp"
#include "core/arch/x86_64/x86_simd_helpers.hpp"

namespace prism {
namespace {

using x86_rt_detail::DivModU128By64;
using x86_rt_detail::kRax;
using x86_rt_detail::kRdx;
using x86_rt_detail::RaiseAndExit;
using x86_rt_detail::WriteSizedGpr;

}  // namespace

X86HelperTable MakeDefaultX86Helpers() noexcept {
  X86HelperTable t{};
  t.load_slow = &HelperX86LoadSlow;
  t.store_slow = &HelperX86StoreSlow;
  t.compute_rflags = &HelperX86ComputeRflags;
  t.eval_cond = &HelperX86EvalCond;
  t.div_u64 = &HelperX86DivU64;
  t.div_s64 = &HelperX86DivS64;
  t.atomic_rmw = &HelperX86AtomicRmw;
  t.cmpxchg = &HelperX86Cmpxchg;
  t.cmpxchg16b = &HelperX86Cmpxchg16b;
  t.rep_string = &HelperX86RepString;
  t.io_in = &HelperX86IoIn;
  t.io_out = &HelperX86IoOut;
  t.cpuid = &HelperX86Cpuid;
  t.rdmsr = &HelperX86Rdmsr;
  t.wrmsr = &HelperX86Wrmsr;
  t.read_cr = &HelperX86ReadCr;
  t.write_cr = &HelperX86WriteCr;
  t.rdtsc = &HelperX86Rdtsc;
  t.invlpg = &HelperX86Invlpg;
  t.syscall = &HelperX86Syscall;
  t.sysret = &HelperX86Sysret;
  t.iretq = &HelperX86Iretq;
  t.retf = &HelperX86Retf;
  t.hlt = &HelperX86Hlt;
  t.lgdt_lidt = &HelperX86LgdtLidt;
  t.sgdt_sidt = &HelperX86SgdtSidt;
  t.ltr_lldt = &HelperX86LtrLldt;
  t.str_sldt = &HelperX86StrSldt;
  t.load_seg = &HelperX86LoadSeg;
  t.read_seg = &HelperX86ReadSeg;
  t.seg_query = &HelperX86SegQuery;
  t.read_dr = &HelperX86ReadDr;
  t.write_dr = &HelperX86WriteDr;
  t.cli_sti = &HelperX86CliSti;
  t.stac_clac = &HelperX86StacClac;
  t.popf = &HelperX86Popf;
  t.swapgs = &HelperX86Swapgs;
  t.trap = &HelperX86Trap;
  t.load_xmm = &HelperX86LoadXmm;
  t.store_xmm = &HelperX86StoreXmm;
  t.sse_fp_exec = &HelperX86SseFpExec;
  t.simd_int_exec = &HelperX86SimdIntExec;
  t.x87_exec = &HelperX86X87Exec;
  t.fxsave_fxrstor = &HelperX86FxsaveFxrstor;
  t.crc32 = &HelperX86Crc32;
  t.clts = &HelperX86Clts;
  t.read_seg_base = &HelperX86ReadSegBase;
  t.far_jmp_call = &HelperX86FarJumpCall;
  t.lmsw = &HelperX86Lmsw;
  t.smsw = &HelperX86Smsw;
  return t;
}

uint64_t HelperX86ComputeRflags(CpuState* /*cpu*/, uint64_t cc_op, uint64_t dst, uint64_t src,
                                uint64_t src2) noexcept {
  return ComputeX86CcFlags(static_cast<X86CcOp>(cc_op), dst, src, src2);
}

uint64_t HelperX86EvalCond(CpuState* cpu, uint64_t cc, uint64_t /*unused1*/, uint64_t /*unused2*/,
                           uint64_t /*unused3*/) noexcept {
  if (cpu == nullptr) {
    return 0ULL;
  }
  return EvaluateX86Cond(static_cast<uint8_t>(cc & 0x0FU), *cpu) ? 1ULL : 0ULL;
}

uint64_t HelperX86DivU64(CpuState* cpu, uint64_t divisor, uint64_t width, uint64_t pc,
                         uint64_t insns) noexcept {
  if (cpu == nullptr) {
    return 0ULL;
  }

  switch (static_cast<uint8_t>(width)) {
    case 1U: {
      const uint16_t num = static_cast<uint16_t>(cpu->gpr[kRax] & 0xFFFFULL);
      const uint8_t den = static_cast<uint8_t>(divisor & 0xFFULL);
      if (den == 0U || (num / den) > 0xFFU) {
        RaiseAndExit(cpu, MakeX86Exception(X86Exception::DE), pc, insns);
        return 0ULL;
      }
      const uint64_t q = static_cast<uint64_t>(num / den);
      const uint64_t r = static_cast<uint64_t>(num % den);
      cpu->gpr[kRax] = (cpu->gpr[kRax] & ~0xFFFFULL) | q | (r << 8);
      return 0ULL;
    }
    case 2U: {
      const uint32_t num = static_cast<uint32_t>(((cpu->gpr[kRdx] & 0xFFFFULL) << 16) |
                                                 (cpu->gpr[kRax] & 0xFFFFULL));
      const uint16_t den = static_cast<uint16_t>(divisor & 0xFFFFULL);
      if (den == 0U || (num / den) > 0xFFFFU) {
        RaiseAndExit(cpu, MakeX86Exception(X86Exception::DE), pc, insns);
        return 0ULL;
      }
      WriteSizedGpr(cpu->gpr[kRax], 2U, num / den);
      WriteSizedGpr(cpu->gpr[kRdx], 2U, num % den);
      return 0ULL;
    }
    case 4U: {
      const uint64_t num =
          ((cpu->gpr[kRdx] & 0xFFFF'FFFFULL) << 32) | (cpu->gpr[kRax] & 0xFFFF'FFFFULL);
      const uint64_t den = divisor & 0xFFFF'FFFFULL;
      if (den == 0ULL || (num / den) > 0xFFFF'FFFFULL) {
        RaiseAndExit(cpu, MakeX86Exception(X86Exception::DE), pc, insns);
        return 0ULL;
      }
      WriteSizedGpr(cpu->gpr[kRax], 4U, num / den);
      WriteSizedGpr(cpu->gpr[kRdx], 4U, num % den);
      return 0ULL;
    }
    case 8U: {
      const uint64_t hi = cpu->gpr[kRdx];
      const uint64_t lo = cpu->gpr[kRax];
      if (divisor == 0ULL || hi >= divisor) {
        RaiseAndExit(cpu, MakeX86Exception(X86Exception::DE), pc, insns);
        return 0ULL;
      }
      uint64_t q = 0ULL;
      uint64_t r = 0ULL;
      DivModU128By64(hi, lo, divisor, q, r);
      cpu->gpr[kRax] = q;
      cpu->gpr[kRdx] = r;
      return 0ULL;
    }
    default:
      RaiseAndExit(cpu, MakeX86Exception(X86Exception::DE), pc, insns);
      return 0ULL;
  }
}

uint64_t HelperX86DivS64(CpuState* cpu, uint64_t divisor, uint64_t width, uint64_t pc,
                         uint64_t insns) noexcept {
  if (cpu == nullptr) {
    return 0ULL;
  }

  switch (static_cast<uint8_t>(width)) {
    case 1U: {
      const int16_t num = static_cast<int16_t>(cpu->gpr[kRax] & 0xFFFFULL);
      const int8_t den = static_cast<int8_t>(divisor & 0xFFULL);
      if (den == 0 || (num == std::numeric_limits<int16_t>::min() && den == -1)) {
        RaiseAndExit(cpu, MakeX86Exception(X86Exception::DE), pc, insns);
        return 0ULL;
      }
      const int32_t q = static_cast<int32_t>(num) / den;
      const int32_t r = static_cast<int32_t>(num) % den;
      if (q < std::numeric_limits<int8_t>::min() || q > std::numeric_limits<int8_t>::max()) {
        RaiseAndExit(cpu, MakeX86Exception(X86Exception::DE), pc, insns);
        return 0ULL;
      }
      const uint16_t packed = static_cast<uint16_t>(
          static_cast<uint8_t>(q) | (static_cast<uint16_t>(static_cast<uint8_t>(r)) << 8));
      cpu->gpr[kRax] = (cpu->gpr[kRax] & ~0xFFFFULL) | packed;
      return 0ULL;
    }
    case 2U: {
      const int32_t num =
          static_cast<int32_t>(((cpu->gpr[kRdx] & 0xFFFFULL) << 16) | (cpu->gpr[kRax] & 0xFFFFULL));
      const int16_t den = static_cast<int16_t>(divisor & 0xFFFFULL);
      if (den == 0 || (num == std::numeric_limits<int32_t>::min() && den == -1)) {
        RaiseAndExit(cpu, MakeX86Exception(X86Exception::DE), pc, insns);
        return 0ULL;
      }
      const int32_t q = num / den;
      const int32_t r = num % den;
      if (q < std::numeric_limits<int16_t>::min() || q > std::numeric_limits<int16_t>::max()) {
        RaiseAndExit(cpu, MakeX86Exception(X86Exception::DE), pc, insns);
        return 0ULL;
      }
      WriteSizedGpr(cpu->gpr[kRax], 2U, static_cast<uint16_t>(q));
      WriteSizedGpr(cpu->gpr[kRdx], 2U, static_cast<uint16_t>(r));
      return 0ULL;
    }
    case 4U: {
      const int64_t num = static_cast<int64_t>(((cpu->gpr[kRdx] & 0xFFFF'FFFFULL) << 32) |
                                               (cpu->gpr[kRax] & 0xFFFF'FFFFULL));
      const int32_t den = static_cast<int32_t>(divisor & 0xFFFF'FFFFULL);
      if (den == 0 || (num == std::numeric_limits<int64_t>::min() && den == -1)) {
        RaiseAndExit(cpu, MakeX86Exception(X86Exception::DE), pc, insns);
        return 0ULL;
      }
      const int64_t q = num / den;
      const int64_t r = num % den;
      if (q < std::numeric_limits<int32_t>::min() || q > std::numeric_limits<int32_t>::max()) {
        RaiseAndExit(cpu, MakeX86Exception(X86Exception::DE), pc, insns);
        return 0ULL;
      }
      WriteSizedGpr(cpu->gpr[kRax], 4U, static_cast<uint32_t>(q));
      WriteSizedGpr(cpu->gpr[kRdx], 4U, static_cast<uint32_t>(r));
      return 0ULL;
    }
    case 8U: {
      const int64_t hi = static_cast<int64_t>(cpu->gpr[kRdx]);
      const uint64_t lo = cpu->gpr[kRax];
      const int64_t den = static_cast<int64_t>(divisor);
      if (den == 0) {
        RaiseAndExit(cpu, MakeX86Exception(X86Exception::DE), pc, insns);
        return 0ULL;
      }

      // Compute unsigned magnitudes to handle `-2^127 / -1` and `INT64_MIN`
      // without signed overflow UB.
      const bool num_neg = (hi < 0);
      const bool den_neg = (den < 0);
      uint64_t abs_hi = static_cast<uint64_t>(hi);
      uint64_t abs_lo = lo;
      if (num_neg) {
        abs_lo = uint64_t{0} - abs_lo;
        abs_hi = ~abs_hi + ((abs_lo == 0ULL) ? 1ULL : 0ULL);
      }
      const uint64_t abs_den =
          den_neg ? (uint64_t{0} - static_cast<uint64_t>(den)) : static_cast<uint64_t>(den);

      if (abs_hi >= abs_den) {
        RaiseAndExit(cpu, MakeX86Exception(X86Exception::DE), pc, insns);
        return 0ULL;
      }

      uint64_t uq = 0ULL;
      uint64_t ur = 0ULL;
      DivModU128By64(abs_hi, abs_lo, abs_den, uq, ur);

      const bool q_neg = (num_neg != den_neg);
      if ((!q_neg && uq > 0x7FFF'FFFF'FFFF'FFFFULL) || (q_neg && uq > 0x8000'0000'0000'0000ULL)) {
        RaiseAndExit(cpu, MakeX86Exception(X86Exception::DE), pc, insns);
        return 0ULL;
      }

      cpu->gpr[kRax] = q_neg ? (uint64_t{0} - uq) : uq;
      cpu->gpr[kRdx] = num_neg ? (uint64_t{0} - ur) : ur;
      return 0ULL;
    }
    default:
      RaiseAndExit(cpu, MakeX86Exception(X86Exception::DE), pc, insns);
      return 0ULL;
  }
}

}  // namespace prism
