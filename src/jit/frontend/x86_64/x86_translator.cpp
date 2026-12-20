// =============================================================================
// jit/frontend/x86_64/x86_translator.cpp — x86_64 Translation Block Driver
// =============================================================================

#include "jit/frontend/x86_64/x86_translator.hpp"

#include <cassert>

#include "jit/frontend/x86_64/x86_decoder.hpp"
#include "jit/frontend/x86_64/x86_translator_internal.hpp"
#include "jit/ir/ir_verifier.hpp"

namespace prism {

namespace {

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
    : helpers_(helpers), max_tb_insns_(max_tb_insns == 0U ? 64U : max_tb_insns) {}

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

  IrBuilder builder(start_pc);
  builder.SetGpr0IsZero(false);
  builder.SetPcRel(spec.pcrel);

  Addr pc = start_pc;
  uint16_t insns = 0U;
  bool terminated = false;
  X86TransCtx ctx{builder, helpers_, spec, start_pc, start_pc, 0U};

  const bool allow_sti_shadow_ext = !spec.straddle && (max_insns_override != 1U);
  while (insns < limit || (ctx.sti_shadow_pending && allow_sti_shadow_ext)) {
    // Stop before a debugger breakpoint on any instruction after index 0.
    if (insns > 0U && breakpoints != nullptr && breakpoints->contains(pc)) {
      break;
    }

    // Never advance onto a second 4 KiB page inside a single Translation Block.
    if (insns > 0U && ((pc & ~kPageMask) != start_page)) {
      break;
    }

    // Guard against virtual temporary exhaustion on long blocks.
    if (insns > 0U && builder.TempCount() >= (kInvalidTemp - 512U)) {
      break;
    }

    uint8_t fetch_buf[kX86MaxInsnLen]{};
    size_t fetched = 0U;
    TrapCause fetch_fault{};
    if (!mmu.FetchBytes(cpu, sysregs, pc, fetch_buf, kX86MaxInsnLen, fetched, fetch_fault)) {
      if (insns == 0U) {
        return BuildFetchFaultBlock(helpers_, start_pc, fetch_fault, opt_scratch_);
      }
      // Speculative fetch fault past instruction #0: terminate cleanly at `pc`.
      break;
    }

    const X86DecodedInsn decoded = DecodeX86Insn(fetch_buf, fetched, spec.mode);
    if (decoded.status == X86DecodeStatus::NEED_MORE_BYTES) {
      if (insns > 0U) {
        // Instruction crossed onto a faulting subsequent page: stop before it.
        break;
      }
      const Addr next_page = (pc & ~kPageMask) + kPageSize;
      const X86FetchTranslation page1 = mmu.TranslateFetch(cpu, sysregs, next_page);
      const TrapCause fault =
          page1.ok ? MakeX86Exception(X86Exception::GP, true, 0U, 0ULL) : page1.trap;
      return BuildFetchFaultBlock(helpers_, start_pc, fault, opt_scratch_);
    }

    builder.SetCurrentGuestPc(pc, insns);
    ctx.pc = pc;
    ctx.insns_so_far = insns;
    ctx.block_ended = false;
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

    const bool crosses_page = ((pc & kPageMask) + decoded.length) > kPageSize;
    if (crosses_page && insns > 0U) {
      // Stop before any instruction that would cross a 4 KiB page boundary so
      // the straddling instruction executes alone in a `straddle = true` TB.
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

    // Even if the caller did not pre-set `spec.straddle`, cap a page-crossing
    // instruction at index 0 to a single-instruction block.
    if (crosses_page) {
      break;
    }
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

}  // namespace prism
