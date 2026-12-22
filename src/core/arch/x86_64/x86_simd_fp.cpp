// =============================================================================
// core/arch/x86_64/x86_simd_fp.cpp — x86_64 XMM Memory & SSE..SSE4.1 FP Helpers
// =============================================================================
//
// Implements the C-ABI floating-point and vector memory helpers declared in
// `x86_simd_helpers.hpp`:
//   - `HelperX86LoadXmm` / `HelperX86StoreXmm`: precise canonical/16B-aligned
//     XMM and MMX memory transfers.
//   - `HelperX86SseFpExec`: scalar/packed SSE..SSE4.1 floating-point execution,
//     dot products, rounding, compares, conversions (incl. MMX), and `#XM`/`#UD`.
// =============================================================================

#include "core/arch/x86_64/x86_simd_helpers.hpp"

#include <cstddef>
#include <cstdint>

#include "core/arch/x86_64/x86_defs.hpp"
#include "core/arch/x86_64/x86_fp_helpers.hpp"
#include "core/arch/x86_64/x86_runtime_helpers.hpp"
#include "core/arch/x86_64/x86_simd_internal.hpp"
#include "core/arch/x86_64/x86_sysregs.hpp"
#include "core/endian.hpp"

namespace prism {
namespace {

using x86_simd_detail::EnvOf;
using x86_simd_detail::LoadMemChecked;
using x86_simd_detail::RaiseAndExit;
using x86_simd_detail::ReadXmm;
using x86_simd_detail::SetArithRflags;
using x86_simd_detail::StoreMemChecked;
using x86_simd_detail::Vec128;
using x86_simd_detail::VecFromBytes;
using x86_simd_detail::WriteXmm;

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
      cpu->vreg_lo[reg] = LoadLe64(buf);
      cpu->vreg_hi[reg] = LoadLe64(buf + 8);
      break;
    case X86XmmMemOp::LO64_ZERO_HI:
      cpu->vreg_lo[reg] = LoadLe64(buf);
      cpu->vreg_hi[reg] = 0ULL;
      break;
    case X86XmmMemOp::LO64_PRESERVE_HI:
      cpu->vreg_lo[reg] = LoadLe64(buf);
      break;
    case X86XmmMemOp::HI64_PRESERVE_LO:
      cpu->vreg_hi[reg] = LoadLe64(buf);
      break;
    case X86XmmMemOp::LO32_ZERO_HI:
      cpu->vreg_lo[reg] = static_cast<uint64_t>(LoadLe32(buf));
      cpu->vreg_hi[reg] = 0ULL;
      break;
    case X86XmmMemOp::MM64:
      env->sysregs->Fpu().WriteMmx(reg, LoadLe64(buf));
      break;
    case X86XmmMemOp::MM32:
      env->sysregs->Fpu().WriteMmx(reg, static_cast<uint64_t>(LoadLe32(buf)));
      break;
    case X86XmmMemOp::MOVDDUP_64: {
      const uint64_t q = LoadLe64(buf);
      cpu->vreg_lo[reg] = q;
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
      StoreLe64(buf, cpu->vreg_lo[reg]);
      StoreLe64(buf + 8, cpu->vreg_hi[reg]);
      len = 16U;
      break;
    case X86XmmMemOp::LO64_ZERO_HI:
    case X86XmmMemOp::LO64_PRESERVE_HI:
    case X86XmmMemOp::MOVDDUP_64:
      StoreLe64(buf, cpu->vreg_lo[reg]);
      len = 8U;
      break;
    case X86XmmMemOp::HI64_PRESERVE_LO:
      StoreLe64(buf, cpu->vreg_hi[reg]);
      len = 8U;
      break;
    case X86XmmMemOp::LO32_ZERO_HI:
      StoreLe32(buf, static_cast<uint32_t>(cpu->vreg_lo[reg]));
      len = 4U;
      break;
    case X86XmmMemOp::MM64:
      StoreLe64(buf, env->sysregs->Fpu().ReadMmx(reg));
      len = 8U;
      enter_mmx = true;
      break;
    case X86XmmMemOp::MM32:
      StoreLe32(buf, static_cast<uint32_t>(env->sysregs->Fpu().ReadMmx(reg)));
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

}  // namespace prism
