// =============================================================================
// jit/frontend/aarch64/a64_translator.cpp — AArch64 Translation Block Driver
// =============================================================================

#include "jit/frontend/aarch64/a64_translator.hpp"

#include <cassert>

#include "core/arch/aarch64/a64_trap.hpp"
#include "jit/frontend/aarch64/a64_decoder.hpp"
#include "jit/frontend/aarch64/a64_translator_internal.hpp"
#include "jit/ir/ir_verifier.hpp"

namespace prism {

namespace {

// Emits a synchronous trap block for a fetch-time or PC-alignment fault on
// instruction #0 (`insns_so_far == 0`).
IrBlock BuildFetchFaultBlock(const A64HelperTable& helpers, Addr start_pc, bool pcrel,
                             const TrapCause& trap, IrOptScratch& scratch) {
  IrBuilder builder(start_pc);
  builder.SetGpr0IsZero(false);
  builder.SetPcRel(pcrel);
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
  const auto vr = VerifyIr(block);
  assert(vr.ok);
  (void)vr;
  return block;
}

}  // namespace

// Step 6 placeholder until Step 7 lands full `trans_a64_fp_simd.cpp`:
// enforces the architectural `CPACR_EL1.FPEN` trap gate (`EC = FP_ASIMD_ACCESS`).
A64TransStatus TranslateA64FpSimd(A64TransCtx& ctx, const DecodedA64Insn& /*insn*/) {
  if (!ctx.spec.fp_en) {
    return ctx.EmitTrap(PackA64Esr(A64Ec::FP_ASIMD_ACCESS, 0x01E0'0000U), 0ULL);
  }
  return ctx.EmitIllegal();
}

A64Translator::A64Translator(const A64HelperTable& helpers, uint32_t max_tb_insns)
    : helpers_(helpers), max_tb_insns_(max_tb_insns == 0U ? 64U : max_tb_insns) {}

IrBlock A64Translator::TranslateBlock(const CpuState& cpu, const A64SysRegBank& sysregs,
                                      A64Mmu& mmu, Addr start_pc,
                                      const std::unordered_set<Addr>* breakpoints,
                                      uint32_t max_insns_override, bool pcrel) {
  const A64TbSpecFlags spec = sysregs.CaptureTbSpecFlags(cpu, pcrel);
  return TranslateBlock(cpu, sysregs, mmu, start_pc, breakpoints, max_insns_override, spec);
}

IrBlock A64Translator::TranslateBlock(const CpuState& cpu, const A64SysRegBank& sysregs,
                                      A64Mmu& mmu, Addr start_pc,
                                      const std::unordered_set<Addr>* breakpoints,
                                      uint32_t max_insns_override, A64TbSpecFlags spec) {
  // Enforce A64 4-byte PC alignment directly inside `TranslateBlock` so both
  // `IrInterpExecutionEngine` and `JitExecutionEngine` report `PC_ALIGN` cleanly.
  if ((start_pc & 3ULL) != 0ULL) {
    const TrapCause fault = MakeA64SyncTrap(A64Ec::PC_ALIGN, 0U, start_pc);
    return BuildFetchFaultBlock(helpers_, start_pc, spec.pcrel, fault, opt_scratch_);
  }

  const uint32_t limit = (max_insns_override > 0U && max_insns_override < max_tb_insns_)
                             ? max_insns_override
                             : max_tb_insns_;
  const Addr start_page = start_pc & ~kPageMask;

  IrBuilder builder(start_pc);
  builder.SetGpr0IsZero(false);
  builder.SetPcRel(spec.pcrel);

  Addr pc = start_pc;
  uint16_t insns = 0U;
  bool terminated = false;

  while (insns < limit) {
    // Stop before a debugger breakpoint on any instruction after index 0.
    if (insns > 0U && breakpoints != nullptr && breakpoints->contains(pc)) {
      break;
    }

    // Never cross a 4 KiB page boundary inside a single Translation Block.
    if (insns > 0U && ((pc & ~kPageMask) != start_page)) {
      break;
    }

    // Guard against virtual temporary exhaustion on long blocks.
    if (insns > 0U && builder.TempCount() >= (kInvalidTemp - 512U)) {
      break;
    }

    uint32_t raw_insn = 0U;
    TrapCause fetch_fault{};
    if (!mmu.FetchInsn(cpu, sysregs, pc, raw_insn, fetch_fault)) {
      if (insns == 0U) {
        return BuildFetchFaultBlock(helpers_, start_pc, spec.pcrel, fetch_fault, opt_scratch_);
      }
      // Speculative fetch fault past instruction #0: terminate TB cleanly at `pc`.
      break;
    }

    builder.SetCurrentGuestPc(pc, insns);
    const DecodedA64Insn decoded = DecodeA64(raw_insn);
    A64TransCtx ctx{builder, helpers_, spec, pc, insns};

    A64TransStatus status = A64TransStatus::CONTINUE;
    switch (decoded.group) {
      case A64Group::DP_IMM:
        status = TranslateA64DpImm(ctx, decoded);
        break;
      case A64Group::DP_REG:
      case A64Group::CRC32:
        status = TranslateA64DpReg(ctx, decoded);
        break;
      case A64Group::BRANCH:
        status = TranslateA64Branch(ctx, decoded);
        break;
      case A64Group::LDST:
      case A64Group::LSE:
        status = TranslateA64LdSt(ctx, decoded);
        break;
      case A64Group::SYS:
        status = TranslateA64Sys(ctx, decoded);
        break;
      case A64Group::FP:
      case A64Group::SIMD:
        status = TranslateA64FpSimd(ctx, decoded);
        break;
      case A64Group::ILLEGAL:
      default:
        status = ctx.EmitIllegal();
        break;
    }

    ++insns;
    pc += 4ULL;

    if (status == A64TransStatus::END_BLOCK) {
      terminated = true;
      break;
    }
  }

  if (!terminated) {
    builder.SetCurrentGuestPc(pc, insns);
    builder.EmitExitDirect(/*exit_slot=*/0U, pc, insns);
  }
  builder.SetGuestInsnCount(insns);

  IrBlock block = builder.TakeBlock();
  OptimizeIr(block, opt_scratch_);
  const auto vr = VerifyIr(block);
  assert(vr.ok);
  (void)vr;
  return block;
}

}  // namespace prism
