// =============================================================================
// jit/backend/x86_64/x86_64_lower.cpp — SysV x86_64 Per-Instruction IR Lowering
// =============================================================================
//
// Lowers state/move, memory, branch, exit, helper, and fence IR instructions
// into SysV AMD64 machine code inside `EmitCtx`, delegating ALU, shift,
// divide, width-extension, and bitmanip lowering to `x86_64_lower_alu.cpp`:
//   - Condition-code mapping (`ToX86Cc`, `SwapX86Cc`, `InvertX86Cc`).
//   - Fail-safe `LiveFlags` (`EFLAGS`) reuse across `SET_COND` -> flag-preserving
//     moves/stores -> `BRANCH_COND(EQ/NE, dst, 0)`.
//   - Inline SoftTLB loads/stores, forced 5-byte `0xE9 rel32` direct exits,
//     2048-entry `JumpCache` indirect exits, trap exits, C-ABI helpers, and `mfence`.
// =============================================================================

#include "jit/backend/x86_64/x86_64_emitter.hpp"

#include <cstddef>
#include <cstdint>

namespace prism::x86_64_detail {
namespace {

using namespace asmjit;

x86::CondCode ToX86Cc(EmitCtx& ctx, CondCode cc) {
  switch (cc) {
    case CondCode::EQ:
      return x86::CondCode::kE;
    case CondCode::NE:
      return x86::CondCode::kNE;
    case CondCode::LT:
      return x86::CondCode::kL;
    case CondCode::LT_U:
      return x86::CondCode::kB;
    case CondCode::GE:
      return x86::CondCode::kGE;
    case CondCode::GE_U:
      return x86::CondCode::kAE;
  }

  if (ctx.error.IsOk()) {
    ctx.error = Status::Error(ErrorCode::INVALID_ARGUMENT, "X86_64Backend: invalid IR CondCode");
  }
  return x86::CondCode::kE;
}

// Returns the x86_64 condition for `(src2 <op> src1)` when the constant operand
// was in `src1` and we emit `cmp src2, imm32` (`c < a` becomes `a > c`, etc.).
x86::CondCode SwapX86Cc(EmitCtx& ctx, CondCode cc) {
  switch (cc) {
    case CondCode::EQ:
      return x86::CondCode::kE;
    case CondCode::NE:
      return x86::CondCode::kNE;
    case CondCode::LT:
      return x86::CondCode::kG;
    case CondCode::LT_U:
      return x86::CondCode::kA;
    case CondCode::GE:
      return x86::CondCode::kLE;
    case CondCode::GE_U:
      return x86::CondCode::kBE;
  }

  if (ctx.error.IsOk()) {
    ctx.error = Status::Error(ErrorCode::INVALID_ARGUMENT, "X86_64Backend: invalid IR CondCode");
  }
  return x86::CondCode::kE;
}

// Returns the logical inverse of an x86_64 condition code (used when
// `BRANCH_COND` tests `EQ 0` against live EFLAGS from a preceding `SET_COND`).
x86::CondCode InvertX86Cc(x86::CondCode cc) noexcept {
  return x86::negateCond(cc);
}

// Explicit opt-in whitelist of IR opcodes whose x86_64 lowering is guaranteed
// NEVER to modify EFLAGS. Every other opcode (including any future `IrOp`)
// clears `ctx.live_flags` automatically. Note that `CONST_I64` is deliberately
// omitted so non-elided `CONST_I64(0)` can emit 2-byte `xor r32, r32`; elided
// constants emit zero instructions and are bypassed before invalidation.
constexpr bool IrOpPreservesX86_64Flags(IrOp op) noexcept {
  switch (op) {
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
    case IrOp::SEXT8:
    case IrOp::SEXT16:
    case IrOp::ZEXT16:
    case IrOp::SEXT32:
    case IrOp::ZEXT32:
    case IrOp::REV8:
    case IrOp::FENCE:
      return true;
    default:
      return false;
  }
}

// Lowers constants, temp moves, and architectural `CpuState` register/page-base
// transfers (`CONST_I64`, `MOV`, `READ_GPR`, `WRITE_GPR`, `READ_VREG_LO`,
// `WRITE_VREG_LO`, `READ_PC_PAGE_BASE`). Every op here except `CONST_I64` preserves
// live x86_64 EFLAGS (`READ_GPR x0` uses `mov r32, 0`, never `xor`).
void EmitStateAndMoveInst(EmitCtx& ctx, const IrInst& inst) {
  x86::Assembler& a = ctx.a;

  switch (inst.op) {
    case IrOp::CONST_I64: {
      const x86::Gpq d = ctx.DstReg(inst.dst, x86::r10);
      EmitMovU64(ctx, d, inst.imm);
      ctx.CommitDst(inst.dst, d);
      return;
    }

    case IrOp::MOV: {
      const TempLocation& dst_loc = ctx.regalloc.locations[inst.dst];
      const TempLocation& src_loc = ctx.regalloc.locations[inst.src1];
      if (!dst_loc.is_spilled && !src_loc.is_spilled) {
        if (dst_loc.reg != src_loc.reg) {
          ctx.Check(a.mov(x86::gpq(dst_loc.reg), x86::gpq(src_loc.reg)), "mov");
        }
      } else if (!dst_loc.is_spilled && src_loc.is_spilled) {
        ctx.LoadSpill(x86::gpq(dst_loc.reg), src_loc.spill_offset);
      } else if (dst_loc.is_spilled && !src_loc.is_spilled) {
        ctx.StoreSpill(x86::gpq(src_loc.reg), dst_loc.spill_offset);
      } else {
        ctx.LoadSpill(x86::r10, src_loc.spill_offset);
        ctx.StoreSpill(x86::r10, dst_loc.spill_offset);
      }
      return;
    }

    case IrOp::READ_GPR: {
      const x86::Gpq d = ctx.DstReg(inst.dst, x86::r10);
      if (ctx.block.gpr0_is_zero && inst.subop == 0U) {
        // Use `mov r32, 0` instead of `xor` so `READ_GPR` remains 100% EFLAGS-preserving.
        ctx.Check(a.mov(d.r32(), 0), "mov read_x0");
      } else {
        ctx.Check(a.mov(d, x86::qword_ptr(x86::r12, static_cast<int32_t>(inst.subop) * 8)),
                  "mov read_gpr");
      }
      ctx.CommitDst(inst.dst, d);
      return;
    }

    case IrOp::WRITE_GPR: {
      if (ctx.block.gpr0_is_zero && inst.subop == 0U) {
        return;
      }
      const x86::Gpq s = ctx.ReadTemp(inst.src1, x86::r10);
      ctx.Check(a.mov(x86::qword_ptr(x86::r12, static_cast<int32_t>(inst.subop) * 8), s),
                "mov write_gpr");
      return;
    }

    case IrOp::READ_VREG_LO: {
      const x86::Gpq d = ctx.DstReg(inst.dst, x86::r10);
      ctx.Check(
          a.mov(d, x86::qword_ptr(x86::r12, kVregLoOffset + static_cast<int32_t>(inst.subop) * 8)),
          "mov read_vreg_lo");
      ctx.CommitDst(inst.dst, d);
      return;
    }

    case IrOp::WRITE_VREG_LO: {
      // Unlike RV64 `WRITE_GPR`, `v0`/`f0` is a normal read-write register;
      // `mov` preserves live x86_64 EFLAGS just like `WRITE_GPR`.
      const x86::Gpq s = ctx.ReadTemp(inst.src1, x86::r10);
      ctx.Check(
          a.mov(x86::qword_ptr(x86::r12, kVregLoOffset + static_cast<int32_t>(inst.subop) * 8), s),
          "mov write_vreg_lo");
      return;
    }

    case IrOp::READ_VREG_HI: {
      const x86::Gpq d = ctx.DstReg(inst.dst, x86::r10);
      ctx.Check(
          a.mov(d, x86::qword_ptr(x86::r12, kVregHiOffset + static_cast<int32_t>(inst.subop) * 8)),
          "mov read_vreg_hi");
      ctx.CommitDst(inst.dst, d);
      return;
    }

    case IrOp::WRITE_VREG_HI: {
      const x86::Gpq s = ctx.ReadTemp(inst.src1, x86::r10);
      ctx.Check(
          a.mov(x86::qword_ptr(x86::r12, kVregHiOffset + static_cast<int32_t>(inst.subop) * 8), s),
          "mov write_vreg_hi");
      return;
    }

    case IrOp::READ_CPU_U64: {
      const int32_t off = CpuArchU64Offset(inst.subop);
      const x86::Gpq d = ctx.DstReg(inst.dst, x86::r10);
      ctx.Check(a.mov(d, x86::qword_ptr(x86::r12, off)), "mov read_cpu_u64");
      ctx.CommitDst(inst.dst, d);
      return;
    }

    case IrOp::WRITE_CPU_U64: {
      const int32_t off = CpuArchU64Offset(inst.subop);
      const x86::Gpq s = ctx.ReadTemp(inst.src1, x86::r10);
      ctx.Check(a.mov(x86::qword_ptr(x86::r12, off), s), "mov write_cpu_u64");
      return;
    }

    case IrOp::READ_PC_PAGE_BASE: {
      const x86::Gpq d = ctx.DstReg(inst.dst, x86::r10);
      ctx.Check(a.mov(d, x86::qword_ptr(x86::r12, kPcPageBaseOffset)), "mov pc_page_base");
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
  x86::Assembler& a = ctx.a;

  switch (inst.op) {
    case IrOp::GUEST_LOAD: {
      const Label slow_label = a.newLabel();
      const Label resume_label = a.newLabel();
      const x86::Gpq host_ptr = EmitSoftTlbFastPath(ctx, inst, /*is_store=*/false, slow_label);

      const x86::Gpq d = ctx.DstReg(inst.dst, x86::r10);
      switch (static_cast<MemWidth>(inst.subop)) {
        case MemWidth::I8:
          ctx.Check(a.movsx(d, x86::byte_ptr(host_ptr)), "movsx load i8");
          break;
        case MemWidth::U8:
          ctx.Check(a.movzx(d.r32(), x86::byte_ptr(host_ptr)), "movzx load u8");
          break;
        case MemWidth::I16:
          ctx.Check(a.movsx(d, x86::word_ptr(host_ptr)), "movsx load i16");
          break;
        case MemWidth::U16:
          ctx.Check(a.movzx(d.r32(), x86::word_ptr(host_ptr)), "movzx load u16");
          break;
        case MemWidth::I32:
          ctx.Check(a.movsxd(d, x86::dword_ptr(host_ptr)), "movsxd load i32");
          break;
        case MemWidth::U32:
          ctx.Check(a.mov(d.r32(), x86::dword_ptr(host_ptr)), "mov load u32");
          break;
        case MemWidth::U64:
          ctx.Check(a.mov(d, x86::qword_ptr(host_ptr)), "mov load u64");
          break;
      }

      ctx.CommitDst(inst.dst, d);
      ctx.Check(a.bind(resume_label), "bind load_resume");
      ctx.mem_slow_stubs.push_back(MemSlowStub{idx, inst, slow_label, resume_label});
      return;
    }

    case IrOp::GUEST_STORE: {
      const Label slow_label = a.newLabel();
      const Label resume_label = a.newLabel();
      const x86::Gpq host_ptr = EmitSoftTlbFastPath(ctx, inst, /*is_store=*/true, slow_label);

      // `host_ptr` is `r11`, leaving `r10` free to reload a spilled store value.
      const x86::Gpq val_reg = ctx.ReadTemp(inst.src2, x86::r10);
      switch (static_cast<MemWidth>(inst.subop)) {
        case MemWidth::I8:
        case MemWidth::U8:
          ctx.Check(a.mov(x86::byte_ptr(host_ptr), val_reg.r8()), "mov store u8");
          break;
        case MemWidth::I16:
        case MemWidth::U16:
          ctx.Check(a.mov(x86::word_ptr(host_ptr), val_reg.r16()), "mov store u16");
          break;
        case MemWidth::I32:
        case MemWidth::U32:
          ctx.Check(a.mov(x86::dword_ptr(host_ptr), val_reg.r32()), "mov store u32");
          break;
        case MemWidth::U64:
          ctx.Check(a.mov(x86::qword_ptr(host_ptr), val_reg), "mov store u64");
          break;
      }

      ctx.Check(a.bind(resume_label), "bind store_resume");
      ctx.mem_slow_stubs.push_back(MemSlowStub{idx, inst, slow_label, resume_label});
      return;
    }

    case IrOp::CACHE_ZERO_64: {
      const Label slow_label = a.newLabel();
      const Label resume_label = a.newLabel();
      const x86::Gpq host_ptr = EmitSoftTlbFastPath(ctx, inst, /*is_store=*/true, slow_label);

      // `EmitSoftTlbFastPath` returns `r11 = host_addend + (vaddr & ~63)`; clear
      // the 64-byte cache block with 4 baseline-SSE2 unaligned 16-byte stores.
      ctx.Check(a.pxor(x86::xmm0, x86::xmm0), "pxor cache_zero_64");
      ctx.Check(a.movups(x86::xmmword_ptr(host_ptr, 0), x86::xmm0), "movups cache_zero_64 0");
      ctx.Check(a.movups(x86::xmmword_ptr(host_ptr, 16), x86::xmm0), "movups cache_zero_64 16");
      ctx.Check(a.movups(x86::xmmword_ptr(host_ptr, 32), x86::xmm0), "movups cache_zero_64 32");
      ctx.Check(a.movups(x86::xmmword_ptr(host_ptr, 48), x86::xmm0), "movups cache_zero_64 48");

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
  x86::Assembler& a = ctx.a;

  switch (inst.op) {
    case IrOp::SET_COND: {
      const CondCode cc = static_cast<CondCode>(inst.subop);
      const x86::Gpq d = ctx.DstReg(inst.dst, x86::r10);
      x86::CondCode x86_cc = ToX86Cc(ctx, cc);

      if (fold == FoldSlot::SRC2) {
        const x86::Gpq a1 = ctx.ReadTemp(inst.src1, x86::r10);
        EmitCmpImm64(ctx, a1, ctx.folding.const_val[inst.src2]);
      } else if (fold == FoldSlot::SRC1) {
        const x86::Gpq a2 = ctx.ReadTemp(inst.src2, x86::r10);
        EmitCmpImm64(ctx, a2, ctx.folding.const_val[inst.src1]);
        x86_cc = SwapX86Cc(ctx, cc);
      } else {
        const x86::Gpq a1 = ctx.ReadTemp(inst.src1, x86::r10);
        const x86::Gpq a2 = ctx.ReadTemp(inst.src2, x86::r11);
        ctx.Check(a.cmp(a1, a2), "cmp set_cond");
      }

      // Neither `set<cc>`, `movzx`, nor `CommitDst` (`mov`) modifies EFLAGS,
      // so the comparison result stays live for a following `BRANCH_COND`.
      ctx.Check(a.set(x86_cc, d.r8()), "setcc");
      ctx.Check(a.movzx(d.r32(), d.r8()), "movzx setcc");
      ctx.CommitDst(inst.dst, d);
      ctx.live_flags = LiveFlags{inst.dst, x86_cc};
      return;
    }

    case IrOp::BRANCH_COND: {
      const CondCode cc = static_cast<CondCode>(inst.subop);
      const Label target_label = ctx.inst_labels[static_cast<size_t>(inst.imm)];

      if (fold != FoldSlot::NONE) {
        const IrTemp var_temp = (fold == FoldSlot::SRC2) ? inst.src1 : inst.src2;
        const IrTemp imm_temp = (fold == FoldSlot::SRC2) ? inst.src2 : inst.src1;
        const uint64_t imm_val = ctx.folding.const_val[imm_temp];

        // Fast path 1: `EQ`/`NE` against `0` reuses live EFLAGS from an earlier
        // `SET_COND` directly (zero `test`/`cmp`), or emits `test reg, reg`.
        if (imm_val == 0ULL && (cc == CondCode::EQ || cc == CondCode::NE)) {
          if (ctx.live_flags.temp != kInvalidTemp && ctx.live_flags.temp == var_temp) {
            const x86::CondCode br_cc =
                (cc == CondCode::NE) ? ctx.live_flags.cc : InvertX86Cc(ctx.live_flags.cc);
            ctx.Check(a.j(br_cc, target_label), "jcc live_flags");
            return;
          }

          const x86::Gpq reg = ctx.ReadTemp(var_temp, x86::r10);
          ctx.Check(a.test(reg, reg), "test br_cond");
          ctx.Check(a.j(cc == CondCode::EQ ? x86::CondCode::kE : x86::CondCode::kNE, target_label),
                    "jcc test_zero");
          return;
        }

        // Fast path 2: immediate `cmp reg, imm32` (or `test reg, reg`) + `j<cc>`.
        const x86::Gpq reg = ctx.ReadTemp(var_temp, x86::r10);
        EmitCmpImm64(ctx, reg, imm_val);
        const x86::CondCode x86_cc =
            (fold == FoldSlot::SRC2) ? ToX86Cc(ctx, cc) : SwapX86Cc(ctx, cc);
        ctx.Check(a.j(x86_cc, target_label), "jcc imm");
        return;
      }

      const x86::Gpq a1 = ctx.ReadTemp(inst.src1, x86::r10);
      const x86::Gpq a2 = ctx.ReadTemp(inst.src2, x86::r11);
      ctx.Check(a.cmp(a1, a2), "cmp br_cond");
      ctx.Check(a.j(ToX86Cc(ctx, cc), target_label), "jcc");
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
          // host `jmp rel32` patch slot across distinct ASLR mappings. Compute
          // target VA `pc_page_base + inst.imm` into `RAX` and probe `JumpCache`.
          EmitLoadPcRelAddr(ctx, x86::rax, inst.imm);
          EmitIndirectJumpCacheProbe(ctx, inst.insns_so_far);
          return;
        }
      }

      EmitConsumeBudget(ctx, inst.insns_so_far);

      // Restore the trampoline's default 512-byte stack frame before the
      // patchable `jmp rel32` so chained targets always enter with `rsp == rbp - 560`.
      if (ctx.UsesDynamicFrame()) {
        EmitRestoreDefaultSp(ctx);
      }

      ctx.direct_slot_used[slot] = true;
      ctx.direct_exit_targets[slot] = ctx.block.pcrel ? (start_page + inst.imm) : inst.imm;

      // Align `patch_addr + 1` (the 4-byte `disp32` operand of `0xE9 rel32`) to
      // a 4-byte boundary (TB entry is 16-byte aligned in `CodeCache::Emit`) so
      // `PatchDirectJump` / `UnpatchDirectJump` can update `disp32` atomically
      // across concurrent x86_64 cores via `CodeCache::PatchU32Atomic`.
      const size_t pad = (3U - (static_cast<size_t>(a.offset()) % 4U)) % 4U;
      for (size_t p = 0U; p < pad; ++p) {
        ctx.Check(a.nop(), "align jmp rel32 disp32");
      }

      // Force a strict 5-byte `0xE9 rel32` jump (`long_()`) so `PatchDirectJump`
      // can safely overwrite it in place without colliding with neighboring bytes.
      ctx.Check(a.bind(ctx.direct_patch_labels[slot]), "bind direct_patch");
      ctx.Check(a.long_().jmp(ctx.direct_stub_labels[slot]), "jmp rel32 direct_stub");
      return;
    }

    case IrOp::EXIT_INDIRECT: {
      const x86::Gpq target = ctx.ReadTemp(inst.src1, x86::rax);
      if (target.id() != kRaxId) {
        ctx.Check(a.mov(x86::rax, target), "mov indirect target");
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
      ctx.Check(a.jmp(ctx.exit_trap_label), "jmp exit_trap");
      return;

    case IrOp::CALL_HELPER: {
      EmitMoveArgsToCAbi(ctx, inst.helper_args, inst.helper_argc);
      EmitHelperCallAndTrapCheck(ctx, inst.imm);
      if (inst.dst != kInvalidTemp) {
        ctx.CommitDst(inst.dst, x86::rax);
      }
      return;
    }

    case IrOp::FENCE:
      // Lower RISC-V `FENCE` to x86_64 full serializing load/store barrier (`mfence`).
      ctx.Check(a.mfence(), "mfence");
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
      EmitBitmanipAndExtInst(ctx, inst);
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
  // EFLAGS may differ, so bind its label and invalidate `live_flags`.
  if (ctx.folding.is_branch_target[idx] != 0U) {
    ctx.Check(ctx.a.bind(ctx.inst_labels[idx]), "bind inst_label");
    ctx.live_flags.Clear();
  }

  // Elided `CONST_I64` definitions, fused `SHL(x, 1..3)`, and pure dead
  // instructions emit zero machine instructions, leaving live EFLAGS untouched.
  if (inst.op == IrOp::CONST_I64 && inst.dst < ctx.folding.elided_temps.size() &&
      ctx.folding.elided_temps[inst.dst] != 0U) {
    return;
  }
  if (ctx.folding.elided_shl[idx] != 0U) {
    return;
  }
  if (inst.dst != kInvalidTemp && !IrOpHasSideEffects(inst.op) &&
      ctx.regalloc.locations[inst.dst].IsUnused()) {
    return;
  }

  EmitInstBody(ctx, idx);

  // Fail-safe EFLAGS tracking: `SET_COND` establishes fresh flags; every other
  // instruction clears `live_flags` automatically unless it is on the explicit
  // flag-preserving whitelist and does not redefine `live_flags.temp`.
  if (inst.op != IrOp::SET_COND) {
    if (!IrOpPreservesX86_64Flags(inst.op) ||
        (inst.dst != kInvalidTemp && inst.dst == ctx.live_flags.temp)) {
      ctx.live_flags.Clear();
    }
  }
}

}  // namespace prism::x86_64_detail
