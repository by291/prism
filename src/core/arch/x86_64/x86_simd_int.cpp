// =============================================================================
// core/arch/x86_64/x86_simd_int.cpp — x86_64 MMX & SSE2..SSE4.2 Integer Helpers
// =============================================================================
//
// Implements `HelperX86SimdIntExec` declared in `x86_simd_helpers.hpp`: shared
// 64-bit MMX / 128-bit SSE2..SSE4.2 integer ALU, saturating ops, multiplies,
// shifts, shuffles, blends, extensions, insert/extract, `PTEST`, `MASKMOV*`,
// and dispatch to `x86_simd_detail::EvalPcmpStr` for SSE4.2 string compares.
// =============================================================================

#include "core/arch/x86_64/x86_simd_helpers.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>

#include "core/arch/x86_64/x86_defs.hpp"
#include "core/arch/x86_64/x86_flags.hpp"
#include "core/arch/x86_64/x86_runtime_helpers.hpp"
#include "core/arch/x86_64/x86_simd_internal.hpp"
#include "core/arch/x86_64/x86_sysregs.hpp"
#include "core/endian.hpp"

namespace prism {
namespace {

using x86_simd_detail::AbsDiffU8;
using x86_simd_detail::EnvOf;
using x86_simd_detail::EvalPcmpStr;
using x86_simd_detail::LoadMemChecked;
using x86_simd_detail::RaiseAndExit;
using x86_simd_detail::ReadXmm;
using x86_simd_detail::RecordTrapOrWatchExit;
using x86_simd_detail::SatS16;
using x86_simd_detail::SatS8;
using x86_simd_detail::SatU16;
using x86_simd_detail::SatU8;
using x86_simd_detail::SetArithRflags;
using x86_simd_detail::StoreMemChecked;
using x86_simd_detail::Vec128;
using x86_simd_detail::VecFromBytes;
using x86_simd_detail::WriteXmm;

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

}  // namespace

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
      StoreLe64(buf, val);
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
    EvalPcmpStr(*cpu, a, src_v, imm8, is_explicit, is_mask_out, is_64_gpr);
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

}  // namespace prism
