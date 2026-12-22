// =============================================================================
// jit/backend/arm64/arm64_lower.cpp — ARM64 Per-Instruction IR Lowering
// =============================================================================
//
// Lowers state/move, memory, branch, exit, helper, and fence IR instructions
// into Apple Silicon AArch64 machine code inside `EmitCtx`, delegating ALU,
// shift, divide, width-extension, and bitmanip lowering to
// `arm64_lower_alu.cpp`:
//   - Condition-code mapping (`ToArmCc`, `SwapArmCc`, `InvertArmCc`).
//   - Fail-safe `LiveNzcv` tracking across `SET_COND` -> flag-preserving ops.
//   - Main `EmitInst` dispatcher across GPR/FPR, integer ALU, branches,
//     SoftTLB loads/stores, direct/indirect/trap exits, C-ABI helpers, and fences.
// =============================================================================

#include "jit/backend/arm64/arm64_emitter.hpp"

#include <cstddef>
#include <cstdint>

namespace prism::arm64_detail {
namespace {

asmjit::arm::CondCode ToArmCc(EmitCtx& ctx, CondCode cc) {
  switch (cc) {
    case CondCode::EQ:
      return asmjit::arm::CondCode::kEQ;
    case CondCode::NE:
      return asmjit::arm::CondCode::kNE;
    case CondCode::LT:
      return asmjit::arm::CondCode::kLT;
    case CondCode::LT_U:
      return asmjit::arm::CondCode::kLO;
    case CondCode::GE:
      return asmjit::arm::CondCode::kGE;
    case CondCode::GE_U:
      return asmjit::arm::CondCode::kHS;
  }
  if (ctx.error.IsOk()) {
    ctx.error = Status::Error(ErrorCode::INVALID_ARGUMENT, "Arm64Backend: invalid IR CondCode");
  }
  return asmjit::arm::CondCode::kEQ;
}

// Returns the ARM64 condition for `(src2 <op> src1)` when the constant operand
// was in `src1` and we emit `cmp/cmn src2, #imm` (`c < a` becomes `a > c`, etc.).
asmjit::arm::CondCode SwapArmCc(EmitCtx& ctx, CondCode cc) {
  switch (cc) {
    case CondCode::EQ:
      return asmjit::arm::CondCode::kEQ;
    case CondCode::NE:
      return asmjit::arm::CondCode::kNE;
    case CondCode::LT:
      return asmjit::arm::CondCode::kGT;
    case CondCode::LT_U:
      return asmjit::arm::CondCode::kHI;
    case CondCode::GE:
      return asmjit::arm::CondCode::kLE;
    case CondCode::GE_U:
      return asmjit::arm::CondCode::kLS;
  }
  if (ctx.error.IsOk()) {
    ctx.error = Status::Error(ErrorCode::INVALID_ARGUMENT, "Arm64Backend: invalid IR CondCode");
  }
  return asmjit::arm::CondCode::kEQ;
}

// Returns the logical inverse of an ARM64 condition code (used when `BRANCH_COND`
// tests `EQ 0` against a live NZCV result from a preceding `SET_COND`).
asmjit::arm::CondCode InvertArmCc(asmjit::arm::CondCode cc) noexcept {
  switch (cc) {
    case asmjit::arm::CondCode::kEQ:
      return asmjit::arm::CondCode::kNE;
    case asmjit::arm::CondCode::kNE:
      return asmjit::arm::CondCode::kEQ;
    case asmjit::arm::CondCode::kLT:
      return asmjit::arm::CondCode::kGE;
    case asmjit::arm::CondCode::kGE:
      return asmjit::arm::CondCode::kLT;
    case asmjit::arm::CondCode::kGT:
      return asmjit::arm::CondCode::kLE;
    case asmjit::arm::CondCode::kLE:
      return asmjit::arm::CondCode::kGT;
    case asmjit::arm::CondCode::kLO:
      return asmjit::arm::CondCode::kHS;
    case asmjit::arm::CondCode::kHS:
      return asmjit::arm::CondCode::kLO;
    case asmjit::arm::CondCode::kHI:
      return asmjit::arm::CondCode::kLS;
    case asmjit::arm::CondCode::kLS:
      return asmjit::arm::CondCode::kHI;
    default:
      return asmjit::arm::negateCond(cc);
  }
}

// Explicit opt-in whitelist of IR opcodes whose ARM64 lowering is guaranteed
// NEVER to clobber host NZCV flags. Every other opcode (including any future
// `IrOp` added later) defaults to clearing `ctx.live_nzcv` automatically.
constexpr bool IrOpPreservesArm64Nzcv(IrOp op) noexcept {
  switch (op) {
    case IrOp::CONST_I64:
    case IrOp::MOV:
    case IrOp::READ_GPR:
    case IrOp::WRITE_GPR:
    case IrOp::READ_VREG_LO:
    case IrOp::WRITE_VREG_LO:
    case IrOp::READ_VREG_HI:
    case IrOp::WRITE_VREG_HI:
    case IrOp::READ_CPU_U64:
    case IrOp::WRITE_CPU_U64:
    case IrOp::READ_PC_PAGE_BASE:
    case IrOp::ADD:
    case IrOp::SUB:
    case IrOp::MUL:
    case IrOp::MUL_H:
    case IrOp::MUL_HU:
    case IrOp::MUL_HSU:
    case IrOp::AND:
    case IrOp::OR:
    case IrOp::XOR:
    case IrOp::SHL:
    case IrOp::SHR_U:
    case IrOp::SHR_S:
    case IrOp::ADD_W:
    case IrOp::SUB_W:
    case IrOp::MUL_W:
    case IrOp::SHL_W:
    case IrOp::SHR_UW:
    case IrOp::SHR_SW:
    case IrOp::SEXT8:
    case IrOp::SEXT16:
    case IrOp::ZEXT16:
    case IrOp::SEXT32:
    case IrOp::ZEXT32:
    case IrOp::ANDN:
    case IrOp::ORN:
    case IrOp::XNOR:
    case IrOp::ROL:
    case IrOp::ROR:
    case IrOp::ROL_W:
    case IrOp::ROR_W:
    case IrOp::CLZ:
    case IrOp::CLZ_W:
    case IrOp::CTZ:
    case IrOp::CTZ_W:
    case IrOp::CPOP:
    case IrOp::CPOP_W:
    case IrOp::REV8:
    case IrOp::REV16:
    case IrOp::REV32:
    case IrOp::RBIT:
    case IrOp::RBIT_W:
    case IrOp::ORC_B:
    case IrOp::FENCE:
      return true;
    default:
      return false;
  }
}

// Lowers constants, temp moves, and architectural `CpuState` register/page-base
// transfers (`CONST_I64`, `MOV`, `READ_GPR`, `WRITE_GPR`, `READ_VREG_LO`,
// `WRITE_VREG_LO`, `READ_PC_PAGE_BASE`). All emitted instructions preserve NZCV.
void EmitStateAndMoveInst(EmitCtx& ctx, const IrInst& inst) {
  asmjit::a64::Assembler& a = ctx.a;

  switch (inst.op) {
    case IrOp::CONST_I64: {
      // Constants whose uses are all folded into immediate operands are
      // skipped completely (zero machine instructions, zero registers).
      if (ctx.folding.elided_temps[inst.dst] != 0U) {
        return;
      }
      const asmjit::a64::GpX d = ctx.DstReg(inst.dst, asmjit::a64::x16);
      EmitMovU64(ctx, d, inst.imm);
      ctx.CommitDst(inst.dst, d);
      return;
    }

    case IrOp::MOV: {
      const TempLocation& dst_loc = ctx.regalloc.locations[inst.dst];
      const TempLocation& src_loc = ctx.regalloc.locations[inst.src1];
      if (!dst_loc.is_spilled && !src_loc.is_spilled) {
        if (dst_loc.reg != src_loc.reg) {
          ctx.Check(a.mov(asmjit::a64::x(dst_loc.reg), asmjit::a64::x(src_loc.reg)), "mov");
        }
      } else if (!dst_loc.is_spilled && src_loc.is_spilled) {
        ctx.LoadSpill(asmjit::a64::x(dst_loc.reg), src_loc.spill_offset);
      } else if (dst_loc.is_spilled && !src_loc.is_spilled) {
        ctx.StoreSpill(asmjit::a64::x(src_loc.reg), dst_loc.spill_offset);
      } else {
        ctx.LoadSpill(asmjit::a64::x16, src_loc.spill_offset);
        ctx.StoreSpill(asmjit::a64::x16, dst_loc.spill_offset);
      }
      return;
    }

    case IrOp::READ_GPR: {
      const asmjit::a64::GpX d = ctx.DstReg(inst.dst, asmjit::a64::x16);
      if (ctx.block.gpr0_is_zero && inst.subop == 0U) {
        ctx.Check(a.movz(d, 0), "movz read_x0");
      } else {
        ctx.Check(
            a.ldr(d, asmjit::a64::ptr(asmjit::a64::x19, static_cast<int32_t>(inst.subop) * 8)),
            "ldr gpr");
      }
      ctx.CommitDst(inst.dst, d);
      return;
    }

    case IrOp::WRITE_GPR: {
      if (ctx.block.gpr0_is_zero && inst.subop == 0U) {
        return;
      }
      const asmjit::a64::GpX s = ctx.ReadTemp(inst.src1, asmjit::a64::x16);
      ctx.Check(a.str(s, asmjit::a64::ptr(asmjit::a64::x19, static_cast<int32_t>(inst.subop) * 8)),
                "str gpr");
      return;
    }

    case IrOp::READ_VREG_LO: {
      const asmjit::a64::GpX d = ctx.DstReg(inst.dst, asmjit::a64::x16);
      ctx.Check(a.ldr(d, asmjit::a64::ptr(asmjit::a64::x19,
                                          kVregLoOffset + static_cast<int32_t>(inst.subop) * 8)),
                "ldr vreg_lo");
      ctx.CommitDst(inst.dst, d);
      return;
    }

    case IrOp::WRITE_VREG_LO: {
      // Unlike RV64 `WRITE_GPR`, `v0`/`f0` is a normal read-write register;
      // `str` also preserves live ARM64 NZCV flags just like `WRITE_GPR`.
      const asmjit::a64::GpX s = ctx.ReadTemp(inst.src1, asmjit::a64::x16);
      ctx.Check(a.str(s, asmjit::a64::ptr(asmjit::a64::x19,
                                          kVregLoOffset + static_cast<int32_t>(inst.subop) * 8)),
                "str vreg_lo");
      return;
    }

    case IrOp::READ_VREG_HI: {
      const asmjit::a64::GpX d = ctx.DstReg(inst.dst, asmjit::a64::x16);
      ctx.Check(a.ldr(d, asmjit::a64::ptr(asmjit::a64::x19,
                                          kVregHiOffset + static_cast<int32_t>(inst.subop) * 8)),
                "ldr vreg_hi");
      ctx.CommitDst(inst.dst, d);
      return;
    }

    case IrOp::WRITE_VREG_HI: {
      const asmjit::a64::GpX s = ctx.ReadTemp(inst.src1, asmjit::a64::x16);
      ctx.Check(a.str(s, asmjit::a64::ptr(asmjit::a64::x19,
                                          kVregHiOffset + static_cast<int32_t>(inst.subop) * 8)),
                "str vreg_hi");
      return;
    }

    case IrOp::READ_CPU_U64: {
      const int32_t off = CpuArchU64Offset(inst.subop);
      const asmjit::a64::GpX d = ctx.DstReg(inst.dst, asmjit::a64::x16);
      ctx.Check(a.ldr(d, asmjit::a64::ptr(asmjit::a64::x19, off)), "ldr cpu_u64");
      ctx.CommitDst(inst.dst, d);
      return;
    }

    case IrOp::WRITE_CPU_U64: {
      const int32_t off = CpuArchU64Offset(inst.subop);
      const asmjit::a64::GpX s = ctx.ReadTemp(inst.src1, asmjit::a64::x16);
      ctx.Check(a.str(s, asmjit::a64::ptr(asmjit::a64::x19, off)), "str cpu_u64");
      return;
    }

    case IrOp::READ_PC_PAGE_BASE: {
      const asmjit::a64::GpX d = ctx.DstReg(inst.dst, asmjit::a64::x16);
      ctx.Check(a.ldr(d, asmjit::a64::ptr(asmjit::a64::x19, kPcPageBaseOffset)),
                "ldr pc_page_base");
      ctx.CommitDst(inst.dst, d);
      return;
    }

    default:
      return;
  }
}

// Lowers inline SoftTLB guest memory operations (`GUEST_LOAD`, `GUEST_STORE`,
// `CACHE_ZERO_64`) and records their out-of-line slow-path stubs for emission at the
// tail of the Translation Block.
void EmitMemoryInst(EmitCtx& ctx, size_t idx, const IrInst& inst) {
  asmjit::a64::Assembler& a = ctx.a;

  switch (inst.op) {
    case IrOp::GUEST_LOAD: {
      const asmjit::Label slow_label = a.newLabel();
      const asmjit::Label resume_label = a.newLabel();
      const SoftTlbFastRegs fast = EmitSoftTlbFastPath(ctx, inst, /*is_store=*/false, slow_label);

      const asmjit::a64::GpX d = ctx.DstReg(inst.dst, asmjit::a64::x16);
      const asmjit::a64::Mem mem = asmjit::a64::ptr(fast.vaddr, fast.host_addend);
      switch (static_cast<MemWidth>(inst.subop)) {
        case MemWidth::I8:
          ctx.Check(a.ldrsb(d, mem), "ldrsb");
          break;
        case MemWidth::U8:
          ctx.Check(a.ldrb(d.w(), mem), "ldrb");
          break;
        case MemWidth::I16:
          ctx.Check(a.ldrsh(d, mem), "ldrsh");
          break;
        case MemWidth::U16:
          ctx.Check(a.ldrh(d.w(), mem), "ldrh");
          break;
        case MemWidth::I32:
          ctx.Check(a.ldrsw(d, mem), "ldrsw");
          break;
        case MemWidth::U32:
          ctx.Check(a.ldr(d.w(), mem), "ldr w");
          break;
        case MemWidth::U64:
          ctx.Check(a.ldr(d, mem), "ldr x");
          break;
      }
      ctx.CommitDst(inst.dst, d);
      ctx.Check(a.bind(resume_label), "bind load_resume");
      ctx.mem_slow_stubs.push_back(MemSlowStub{idx, inst, slow_label, resume_label});
      return;
    }

    case IrOp::GUEST_STORE: {
      const asmjit::Label slow_label = a.newLabel();
      const asmjit::Label resume_label = a.newLabel();
      const SoftTlbFastRegs fast = EmitSoftTlbFastPath(ctx, inst, /*is_store=*/true, slow_label);

      const asmjit::a64::GpX val_reg = ctx.ReadTemp(inst.src2, asmjit::a64::x16);
      const asmjit::a64::Mem mem = asmjit::a64::ptr(fast.vaddr, fast.host_addend);
      switch (static_cast<MemWidth>(inst.subop)) {
        case MemWidth::I8:
        case MemWidth::U8:
          ctx.Check(a.strb(val_reg.w(), mem), "strb");
          break;
        case MemWidth::I16:
        case MemWidth::U16:
          ctx.Check(a.strh(val_reg.w(), mem), "strh");
          break;
        case MemWidth::I32:
        case MemWidth::U32:
          ctx.Check(a.str(val_reg.w(), mem), "str w");
          break;
        case MemWidth::U64:
          ctx.Check(a.str(val_reg, mem), "str x");
          break;
      }
      ctx.Check(a.bind(resume_label), "bind store_resume");
      ctx.mem_slow_stubs.push_back(MemSlowStub{idx, inst, slow_label, resume_label});
      return;
    }

    case IrOp::CACHE_ZERO_64: {
      const asmjit::Label slow_label = a.newLabel();
      const asmjit::Label resume_label = a.newLabel();
      const SoftTlbFastRegs fast = EmitSoftTlbFastPath(ctx, inst, /*is_store=*/true, slow_label);

      // Compute 64-byte-aligned host pointer `host_addend + (vaddr & ~63)` and
      // clear the entire cache block with 4 paired zero-register stores.
      ctx.Check(a.and_(asmjit::a64::x16, fast.vaddr, ~uint64_t{63}), "and cache_zero_64 align");
      ctx.Check(a.add(asmjit::a64::x16, fast.host_addend, asmjit::a64::x16),
                "add cache_zero_64 ptr");
      ctx.Check(a.stp(asmjit::a64::xzr, asmjit::a64::xzr, asmjit::a64::ptr(asmjit::a64::x16, 0)),
                "stp cache_zero_64 0");
      ctx.Check(a.stp(asmjit::a64::xzr, asmjit::a64::xzr, asmjit::a64::ptr(asmjit::a64::x16, 16)),
                "stp cache_zero_64 16");
      ctx.Check(a.stp(asmjit::a64::xzr, asmjit::a64::xzr, asmjit::a64::ptr(asmjit::a64::x16, 32)),
                "stp cache_zero_64 32");
      ctx.Check(a.stp(asmjit::a64::xzr, asmjit::a64::xzr, asmjit::a64::ptr(asmjit::a64::x16, 48)),
                "stp cache_zero_64 48");

      ctx.Check(a.bind(resume_label), "bind cache_zero_64_resume");
      ctx.mem_slow_stubs.push_back(MemSlowStub{idx, inst, slow_label, resume_label});
      return;
    }

    default:
      return;
  }
}

// Lowers comparisons (`SET_COND`), intra-TB branches (`BRANCH_COND`), direct /
// indirect / trap TB exits, C-ABI helper calls (`CALL_HELPER`), and `FENCE`.
void EmitControlAndExitInst(EmitCtx& ctx, const IrInst& inst, FoldSlot fold) {
  asmjit::a64::Assembler& a = ctx.a;

  switch (inst.op) {
    case IrOp::SET_COND: {
      const CondCode cc = static_cast<CondCode>(inst.subop);
      const asmjit::a64::GpX d = ctx.DstReg(inst.dst, asmjit::a64::x28);
      asmjit::arm::CondCode arm_cc = ToArmCc(ctx, cc);

      if (fold == FoldSlot::SRC2) {
        const asmjit::a64::GpX a1 = ctx.ReadTemp(inst.src1, asmjit::a64::x16);
        EmitCmpImm64(ctx, a1, ctx.folding.const_val[inst.src2]);
      } else if (fold == FoldSlot::SRC1) {
        const asmjit::a64::GpX a2 = ctx.ReadTemp(inst.src2, asmjit::a64::x16);
        EmitCmpImm64(ctx, a2, ctx.folding.const_val[inst.src1]);
        arm_cc = SwapArmCc(ctx, cc);
      } else {
        const asmjit::a64::GpX a1 = ctx.ReadTemp(inst.src1, asmjit::a64::x16);
        const asmjit::a64::GpX a2 = ctx.ReadTemp(inst.src2, asmjit::a64::x17);
        ctx.Check(a.cmp(a1, a2), "cmp set_cond");
      }

      ctx.Check(a.cset(d, arm_cc), "cset");
      ctx.CommitDst(inst.dst, d);
      // Record the live NZCV flags so a following `BRANCH_COND(EQ/NE, dst, 0)`
      // across flag-preserving `WRITE_GPR` can branch directly on `arm_cc`.
      ctx.live_nzcv = LiveNzcv{inst.dst, arm_cc};
      return;
    }

    case IrOp::BRANCH_COND: {
      const CondCode cc = static_cast<CondCode>(inst.subop);
      const asmjit::Label target_label = ctx.inst_labels[static_cast<size_t>(inst.imm)];

      if (fold != FoldSlot::NONE) {
        const IrTemp var_temp = (fold == FoldSlot::SRC2) ? inst.src1 : inst.src2;
        const IrTemp imm_temp = (fold == FoldSlot::SRC2) ? inst.src2 : inst.src1;
        const uint64_t imm_val = ctx.folding.const_val[imm_temp];

        // Fast path 1: `EQ`/`NE` against `0` can directly reuse live NZCV
        // flags from an earlier `SET_COND` (zero `cmp`, zero `cbz`/`cbnz`),
        // or otherwise emit a single-instruction `cbz`/`cbnz`.
        if (imm_val == 0ULL && (cc == CondCode::EQ || cc == CondCode::NE)) {
          if (ctx.live_nzcv.temp != kInvalidTemp && ctx.live_nzcv.temp == var_temp) {
            const asmjit::arm::CondCode br_cc =
                (cc == CondCode::NE) ? ctx.live_nzcv.arm_cc : InvertArmCc(ctx.live_nzcv.arm_cc);
            ctx.Check(a.b(br_cc, target_label), "b.cc live_nzcv");
            return;
          }

          const asmjit::a64::GpX reg = ctx.ReadTemp(var_temp, asmjit::a64::x16);
          if (cc == CondCode::EQ) {
            ctx.Check(a.cbz(reg, target_label), "cbz br_cond");
          } else {
            ctx.Check(a.cbnz(reg, target_label), "cbnz br_cond");
          }
          return;
        }

        // Fast path 2: immediate `cmp`/`cmn` + `b.<cc>`.
        const asmjit::a64::GpX reg = ctx.ReadTemp(var_temp, asmjit::a64::x16);
        EmitCmpImm64(ctx, reg, imm_val);
        const asmjit::arm::CondCode arm_cc =
            (fold == FoldSlot::SRC2) ? ToArmCc(ctx, cc) : SwapArmCc(ctx, cc);
        ctx.Check(a.b(arm_cc, target_label), "b.cc imm");
        return;
      }

      const asmjit::a64::GpX a1 = ctx.ReadTemp(inst.src1, asmjit::a64::x16);
      const asmjit::a64::GpX a2 = ctx.ReadTemp(inst.src2, asmjit::a64::x17);
      ctx.Check(a.cmp(a1, a2), "cmp br_cond");
      ctx.Check(a.b(ToArmCc(ctx, cc), target_label), "b.cc");
      return;
    }

    case IrOp::EXIT_DIRECT: {
      const uint8_t slot = inst.subop;
      const uint64_t start_page = ctx.block.start_pc & ~kPageMask;

      if (ctx.block.pcrel) {
        // In PC-relative blocks, `inst.imm` is the signed byte delta relative
        // to `pc_page_base`; same-page targets satisfy `(inst.imm & ~0xFFF) == 0`.
        const bool same_page = (inst.imm & ~kPageMask) == 0ULL;
        if (!same_page) {
          // Cross-page direct exits from a PC-relative TB cannot share a fixed
          // host `B` patch slot across distinct ASLR mappings. Compute target VA
          // `pc_page_base + inst.imm` and probe `JumpCache`.
          EmitLoadPcRelAddr(ctx, asmjit::a64::x0, asmjit::a64::x16, inst.imm);
          EmitIndirectJumpCacheProbe(ctx, inst.insns_so_far);
          return;
        }
      }

      EmitConsumeBudget(ctx, inst.insns_so_far);
      // Restore the trampoline's default 512-byte stack frame before the
      // patchable `B` so chained targets always enter with `sp == x29 - 512`.
      if (ctx.UsesDynamicFrame()) {
        EmitRestoreDefaultSp(ctx);
      }
      ctx.direct_slot_used[slot] = true;
      ctx.direct_exit_targets[slot] = ctx.block.pcrel ? (start_page + inst.imm) : inst.imm;
      // Single patchable 32-bit `B` instruction overwritten in place by
      // `PatchDirectJump` during direct block chaining.
      ctx.Check(a.bind(ctx.direct_patch_labels[slot]), "bind direct_patch");
      ctx.Check(a.b(ctx.direct_stub_labels[slot]), "b direct_stub");
      return;
    }

    case IrOp::EXIT_INDIRECT: {
      const asmjit::a64::GpX target = ctx.ReadTemp(inst.src1, asmjit::a64::x0);
      if (target.id() != asmjit::a64::x0.id()) {
        ctx.Check(a.mov(asmjit::a64::x0, target), "mov indirect target");
      }
      EmitIndirectJumpCacheProbe(ctx, inst.insns_so_far);
      return;
    }

    case IrOp::EXIT_TRAP:
      // Unchainable trap terminator: retire any `insns_so_far` (matching
      // `RunIrBlock` for synthetic non-trapping stubs) and branch straight to
      // the shared trap exit stub without allocating a direct-chaining slot.
      EmitConsumeBudget(ctx, inst.insns_so_far);
      ctx.needs_trap_exit = true;
      ctx.Check(a.b(ctx.exit_trap_label), "b exit_trap");
      return;

    case IrOp::CALL_HELPER: {
      EmitMoveArgsToCAbi(ctx, inst.helper_args, inst.helper_argc);
      EmitHelperBlrAndTrapCheck(ctx, inst.imm);
      if (inst.dst != kInvalidTemp) {
        ctx.CommitDst(inst.dst, asmjit::a64::x0);
      }
      return;
    }

    case IrOp::FENCE:
      // Lower RISC-V `FENCE` directly to ARM64 full inner-shareable memory barrier.
      ctx.Check(a.dmb(asmjit::a64::Predicate::DB::kISH), "dmb ish");
      return;

    default:
      return;
  }
}

// Top-level exhaustive domain router (no `default:` so `-Wswitch -Werror`
// enforces coverage of every `IrOp` enumerator at compile time).
void EmitInstBody(EmitCtx& ctx, size_t idx) {
  const IrInst& inst = ctx.block.insts[idx];
  const FoldSlot fold = ctx.folding.fold_slot[idx];

  // Pure instructions whose destination temp is never read (`IsUnused()`) emit
  // zero machine instructions. Side-effecting ops (`GUEST_LOAD`, `CALL_HELPER`)
  // still execute and discard their result via `CommitDst` no-op.
  if (inst.dst != kInvalidTemp && !IrOpHasSideEffects(inst.op) &&
      ctx.regalloc.locations[inst.dst].IsUnused()) {
    return;
  }

  // Elided `SHL(x, 1..3)` folded directly into the immediately following `ADD`.
  if (ctx.folding.elided_shl[idx] != 0U) {
    return;
  }

  switch (inst.op) {
    case IrOp::CONST_I64:
    case IrOp::MOV:
    case IrOp::READ_GPR:
    case IrOp::WRITE_GPR:
    case IrOp::READ_VREG_LO:
    case IrOp::WRITE_VREG_LO:
    case IrOp::READ_VREG_HI:
    case IrOp::WRITE_VREG_HI:
    case IrOp::READ_CPU_U64:
    case IrOp::WRITE_CPU_U64:
    case IrOp::READ_PC_PAGE_BASE:
      EmitStateAndMoveInst(ctx, inst);
      return;

    case IrOp::ADD:
    case IrOp::SUB:
    case IrOp::MUL:
    case IrOp::MUL_H:
    case IrOp::MUL_HU:
    case IrOp::MUL_HSU:
    case IrOp::DIV:
    case IrOp::DIV_U:
    case IrOp::REM:
    case IrOp::REM_U:
    case IrOp::AND:
    case IrOp::OR:
    case IrOp::XOR:
    case IrOp::SHL:
    case IrOp::SHR_U:
    case IrOp::SHR_S:
    case IrOp::ROL:
    case IrOp::ROR:
    case IrOp::ADD_W:
    case IrOp::SUB_W:
    case IrOp::MUL_W:
    case IrOp::DIV_W:
    case IrOp::DIV_UW:
    case IrOp::REM_W:
    case IrOp::REM_UW:
    case IrOp::SHL_W:
    case IrOp::SHR_UW:
    case IrOp::SHR_SW:
    case IrOp::ROL_W:
    case IrOp::ROR_W:
      EmitAluAndShiftInst(ctx, idx, inst, fold);
      return;

    case IrOp::SEXT8:
    case IrOp::SEXT16:
    case IrOp::ZEXT16:
    case IrOp::SEXT32:
    case IrOp::ZEXT32:
    case IrOp::ANDN:
    case IrOp::ORN:
    case IrOp::XNOR:
    case IrOp::MIN:
    case IrOp::MIN_U:
    case IrOp::MAX:
    case IrOp::MAX_U:
    case IrOp::CLZ:
    case IrOp::CLZ_W:
    case IrOp::CTZ:
    case IrOp::CTZ_W:
    case IrOp::CPOP:
    case IrOp::CPOP_W:
    case IrOp::REV8:
    case IrOp::REV16:
    case IrOp::REV32:
    case IrOp::RBIT:
    case IrOp::RBIT_W:
    case IrOp::ORC_B:
    case IrOp::CLMUL:
    case IrOp::CLMUL_H:
    case IrOp::CLMUL_R:
    case IrOp::NZCV_ADD:
    case IrOp::NZCV_SUB:
    case IrOp::NZCV_ADD_W:
    case IrOp::NZCV_SUB_W:
    case IrOp::CZERO_EQZ:
    case IrOp::CZERO_NEZ:
      EmitBitmanipAndExtInst(ctx, idx, inst, fold);
      return;

    case IrOp::GUEST_LOAD:
    case IrOp::GUEST_STORE:
    case IrOp::CACHE_ZERO_64:
      EmitMemoryInst(ctx, idx, inst);
      return;

    case IrOp::SET_COND:
    case IrOp::BRANCH_COND:
    case IrOp::EXIT_DIRECT:
    case IrOp::EXIT_INDIRECT:
    case IrOp::EXIT_TRAP:
    case IrOp::CALL_HELPER:
    case IrOp::FENCE:
      EmitControlAndExitInst(ctx, inst, fold);
      return;

    case IrOp::COUNT:
      return;
  }
}

}  // namespace

void EmitInst(EmitCtx& ctx, size_t idx) {
  const IrInst& inst = ctx.block.insts[idx];

  // Any incoming branch target merges control flow from another path whose
  // NZCV flags may differ, so bind its label and invalidate `live_nzcv`.
  if (ctx.folding.is_branch_target[idx] != 0U) {
    ctx.Check(ctx.a.bind(ctx.inst_labels[idx]), "bind inst_label");
    ctx.live_nzcv.Clear();
  }

  EmitInstBody(ctx, idx);

  // Fail-safe NZCV tracking: `SET_COND` establishes fresh flags; every other
  // instruction clears `live_nzcv` automatically unless it is on the explicit
  // flag-preserving whitelist and does not redefine `live_nzcv.temp`.
  if (inst.op != IrOp::SET_COND) {
    if (!IrOpPreservesArm64Nzcv(inst.op) ||
        (inst.dst != kInvalidTemp && inst.dst == ctx.live_nzcv.temp)) {
      ctx.live_nzcv.Clear();
    }
  }
}

}  // namespace prism::arm64_detail
