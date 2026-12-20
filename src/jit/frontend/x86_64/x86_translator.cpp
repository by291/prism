// =============================================================================
// jit/frontend/x86_64/x86_translator.cpp — x86_64 Translation Block Driver
// =============================================================================

#include "jit/frontend/x86_64/x86_translator.hpp"

#include <cassert>
#include <span>

#include "jit/frontend/x86_64/x86_decoder.hpp"
#include "jit/frontend/x86_64/x86_flag_liveness.hpp"
#include "jit/frontend/x86_64/x86_translator_internal.hpp"
#include "jit/ir/ir_verifier.hpp"

namespace prism {

namespace {

// Soft and hard IR virtual-temporary thresholds for early TB termination.
// We only break immediately at `kSoftTempLimit` when the preceding instruction
// has `live_flags_after == kAllArith` (guaranteeing exact architectural RFLAGS
// on TB exit). If a very long barrier-free ALU block reaches `kHardTempLimit`
// without hitting a `0x3F` barrier, we truncate the pre-decoded slice and
// recompute backward liveness so the truncated exit is also exact.
constexpr uint32_t kSoftTempLimit = kInvalidTemp - 4096U;
constexpr uint32_t kHardTempLimit = kInvalidTemp - 2048U;

// Returns `true` iff `insn` unconditionally ends the Translation Block across
// all execution modes and privilege levels (used to stop pre-decode early
// without speculatively decoding past control-flow or serializing terminators).
bool IsStaticTbTerminator(const X86DecodedInsn& insn) noexcept {
  if (insn.status != X86DecodeStatus::OK) {
    return true;
  }
  switch (insn.op) {
    case X86OpKind::UD2:
    case X86OpKind::JMP:
    case X86OpKind::JMP_FAR:
    case X86OpKind::CALL_FAR:
    case X86OpKind::JCC:
    case X86OpKind::JRCXZ:
    case X86OpKind::LOOP:
    case X86OpKind::LOOPE:
    case X86OpKind::LOOPNE:
    case X86OpKind::CALL:
    case X86OpKind::RET:
    case X86OpKind::RETF:
    case X86OpKind::POPF:
    case X86OpKind::SYSCALL:
    case X86OpKind::SYSRET:
    case X86OpKind::INT3:
    case X86OpKind::INT:
    case X86OpKind::IRET:
    case X86OpKind::CLTS:
    case X86OpKind::HLT:
    case X86OpKind::MOV_TO_CR:
    case X86OpKind::MOV_TO_DR:
    case X86OpKind::WRMSR:
    case X86OpKind::INVLPG:
    case X86OpKind::CLAC:
    case X86OpKind::STAC:
    case X86OpKind::LMSW:
      return true;
    case X86OpKind::MOV_TO_SREG:
    case X86OpKind::POP_SEG:
      return static_cast<X86Seg>(insn.seg_reg) == X86Seg::SS;
    case X86OpKind::MOVS:
    case X86OpKind::STOS:
    case X86OpKind::LODS:
    case X86OpKind::INS:
    case X86OpKind::OUTS:
      return insn.prefixes.rep;
    case X86OpKind::CMPS:
    case X86OpKind::SCAS:
      return insn.prefixes.rep || insn.prefixes.repne;
    default:
      return false;
  }
}

// Emits a single-instruction trap block for a fetch-time or page-1 straddle
// fetch fault on instruction #0 (`insns_so_far == 0`).
IrBlock BuildFetchFaultBlock(const X86HelperTable& helpers, Addr start_pc, const TrapCause& trap,
                             IrOptScratch& scratch) {
  IrBuilder builder(start_pc);
  builder.SetGpr0IsZero(false);
  builder.SetPcRel(false);
  builder.SetCurrentGuestPc(start_pc, 0U);
  builder.SetGuestInsnCount(1U);

  const IrTemp args[4] = {
      builder.EmitConst(trap.code),
      builder.EmitConst(trap.tval),
      builder.EmitConst(0ULL),
      builder.EmitConst(start_pc),
  };
  builder.EmitCallHelper(reinterpret_cast<void*>(helpers.trap), args, 4U, /*has_ret=*/false,
                         CallHelperEffect::CLOBBER_ALL);
  builder.EmitExitTrap(0U);

  IrBlock block = builder.TakeBlock();
  OptimizeIr(block, scratch);
#ifndef NDEBUG
  const bool vr = VerifyIr(block);
  assert(vr);
  (void)vr;
#endif
  return block;
}

}  // namespace

X86Translator::X86Translator(const X86HelperTable& helpers, uint32_t max_tb_insns)
    : helpers_(helpers), max_tb_insns_(max_tb_insns == 0U ? 64U : max_tb_insns) {
  pre_decoded_insns_.reserve(static_cast<size_t>(max_tb_insns_) + 1U);
  pre_decoded_pcs_.reserve(static_cast<size_t>(max_tb_insns_) + 1U);
  live_flags_after_.reserve(static_cast<size_t>(max_tb_insns_) + 1U);
}

IrBlock X86Translator::TranslateBlock(const CpuState& cpu, const X86SysRegBank& sysregs,
                                      X86Mmu& mmu, Addr start_pc,
                                      const std::unordered_set<Addr>* breakpoints,
                                      uint32_t max_insns_override, bool allow_pcrel) {
  const X86TbSpecFlags spec =
      sysregs.CaptureSpecFlags(cpu, /*is_straddle=*/false, allow_pcrel, /*isa_profile=*/0U);
  return TranslateBlock(cpu, sysregs, mmu, start_pc, breakpoints, max_insns_override, spec);
}

IrBlock X86Translator::TranslateBlock(const CpuState& cpu, const X86SysRegBank& sysregs,
                                      X86Mmu& mmu, Addr start_pc,
                                      const std::unordered_set<Addr>* breakpoints,
                                      uint32_t max_insns_override, X86TbSpecFlags spec) {
  const uint32_t base_limit = (max_insns_override > 0U && max_insns_override < max_tb_insns_)
                                  ? max_insns_override
                                  : max_tb_insns_;
  const uint32_t limit = spec.straddle ? 1U : base_limit;
  const Addr start_page = start_pc & ~kPageMask;
  const bool allow_sti_shadow_ext = !spec.straddle && (max_insns_override != 1U);

  // ---------------------------------------------------------------------------
  // Phase 1: Pre-decode the TB mirroring exact fetch, breakpoint, page-straddle,
  // `STI` interrupt-shadow, and static-terminator stop rules.
  // ---------------------------------------------------------------------------
  pre_decoded_insns_.clear();
  pre_decoded_pcs_.clear();

  Addr decode_pc = start_pc;
  bool sti_shadow_pending = false;
  while (pre_decoded_insns_.size() < limit || (sti_shadow_pending && allow_sti_shadow_ext)) {
    const size_t idx = pre_decoded_insns_.size();

    // Stop before a debugger breakpoint on any instruction after index 0.
    if (idx > 0U && breakpoints != nullptr && breakpoints->contains(decode_pc)) {
      break;
    }

    // Never advance onto a second 4 KiB page inside a single Translation Block.
    if (idx > 0U && ((decode_pc & ~kPageMask) != start_page)) {
      break;
    }

    uint8_t fetch_buf[kX86MaxInsnLen]{};
    size_t fetched = 0U;
    TrapCause fetch_fault{};
    if (!mmu.FetchBytes(cpu, sysregs, decode_pc, fetch_buf, kX86MaxInsnLen, fetched, fetch_fault)) {
      if (idx == 0U) {
        return BuildFetchFaultBlock(helpers_, start_pc, fetch_fault, opt_scratch_);
      }
      // Speculative fetch fault past instruction #0: terminate cleanly at `decode_pc`.
      break;
    }

    const X86DecodedInsn decoded = DecodeX86Insn(fetch_buf, fetched, spec.mode);
    if (decoded.status == X86DecodeStatus::NEED_MORE_BYTES) {
      if (idx > 0U) {
        // Instruction crossed onto a faulting subsequent page: stop before it.
        break;
      }
      const Addr next_page = (decode_pc & ~kPageMask) + kPageSize;
      const X86FetchTranslation page1 = mmu.TranslateFetch(cpu, sysregs, next_page);
      const TrapCause fault =
          page1.ok ? MakeX86Exception(X86Exception::GP, true, 0U, 0ULL) : page1.trap;
      return BuildFetchFaultBlock(helpers_, start_pc, fault, opt_scratch_);
    }

    const bool stop_after_this_insn = sti_shadow_pending;
    sti_shadow_pending = false;

    if (decoded.status != X86DecodeStatus::OK) {
      pre_decoded_insns_.push_back(decoded);
      pre_decoded_pcs_.push_back(decode_pc);
      break;
    }

    const bool crosses_page = ((decode_pc & kPageMask) + decoded.length) > kPageSize;
    if (crosses_page && idx > 0U) {
      // Stop before any instruction that would cross a 4 KiB page boundary so
      // the straddling instruction executes alone in a `straddle = true` TB.
      break;
    }

    pre_decoded_insns_.push_back(decoded);
    pre_decoded_pcs_.push_back(decode_pc);
    decode_pc += decoded.length;

    if (decoded.op == X86OpKind::STI && !decoded.prefixes.lock) {
      sti_shadow_pending = true;
    }

    if (IsStaticTbTerminator(decoded) || stop_after_this_insn || crosses_page) {
      break;
    }
  }

  // ---------------------------------------------------------------------------
  // Phase 2 & 3: Backward 6-bit flag-liveness analysis + IR emission.
  // ---------------------------------------------------------------------------
  size_t emit_count = pre_decoded_insns_.size();
  for (;;) {
    ComputeX86BlockFlagLiveness(
        std::span<const X86DecodedInsn>(pre_decoded_insns_.data(), emit_count), live_flags_after_);

    IrBuilder builder(start_pc);
    builder.SetGpr0IsZero(false);
    builder.SetPcRel(spec.pcrel);

    Addr pc = start_pc;
    uint16_t insns = 0U;
    bool terminated = false;
    bool retry_truncated = false;
    X86TransCtx ctx{builder, helpers_, spec, start_pc, start_pc, 0U};

    for (size_t i = 0U; i < emit_count; ++i) {
      // Guard against virtual temporary exhaustion while preserving exact
      // architectural `RFLAGS` at the TB exit boundary.
      if (i > 0U && builder.TempCount() >= kSoftTempLimit) {
        if (live_flags_after_[i - 1U] == X86FlagMask::kAllArith) {
          break;
        }
        if (builder.TempCount() >= kHardTempLimit) {
          emit_count = i;
          retry_truncated = true;
          break;
        }
      }

      const X86DecodedInsn& decoded = pre_decoded_insns_[i];
      pc = pre_decoded_pcs_[i];

      builder.SetCurrentGuestPc(pc, insns);
      ctx.pc = pc;
      ctx.insns_so_far = insns;
      ctx.block_ended = false;
      ctx.live_flags_after = live_flags_after_[i];
      const bool stop_after_this_insn = ctx.sti_shadow_pending;
      ctx.sti_shadow_pending = false;

      if (decoded.status == X86DecodeStatus::TOO_LONG_GP) {
        ctx.EmitTrap(PackX86TrapCode(static_cast<uint8_t>(X86Exception::GP), true, 0U), 0ULL);
        ++insns;
        terminated = true;
        break;
      }

      if (decoded.status != X86DecodeStatus::OK) {
        ctx.EmitUd();
        ++insns;
        terminated = true;
        break;
      }

      ctx.next_rip = pc + decoded.length;

      if (decoded.op == X86OpKind::NOP || decoded.op == X86OpKind::PAUSE) {
        if (decoded.prefixes.lock) {
          ctx.EmitUd();
        }
      } else if (decoded.op == X86OpKind::UD2) {
        ctx.EmitUd();
      } else if (!TranslateX86Alu(ctx, decoded) && !TranslateX86Ctrl(ctx, decoded) &&
                 !TranslateX86Sys(ctx, decoded) && !TranslateX86FpSimd(ctx, decoded)) {
        ctx.EmitUd();
      }

      ++insns;
      pc += decoded.length;

      if (ctx.block_ended) {
        terminated = true;
        break;
      }

      // End the TB immediately after the 1-instruction `STI` interrupt shadow so
      // any pending maskable IRQ is checked right after the shadowed instruction.
      if (stop_after_this_insn) {
        break;
      }
    }

    if (retry_truncated) {
      continue;
    }

    if (!terminated) {
      builder.SetCurrentGuestPc(pc, insns);
      ctx.FlushLazyCc();
      builder.EmitExitDirect(/*exit_slot=*/0U, pc, insns);
    }
    builder.SetGuestInsnCount(insns);

    IrBlock block = builder.TakeBlock();
    OptimizeIr(block, opt_scratch_);
#ifndef NDEBUG
    const bool vr = VerifyIr(block);
    assert(vr);
    (void)vr;
#endif
    return block;
  }
}

}  // namespace prism
