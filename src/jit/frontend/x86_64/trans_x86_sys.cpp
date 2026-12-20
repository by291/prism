// =============================================================================
// jit/frontend/x86_64/trans_x86_sys.cpp — x86_64 System, I/O & Fence Translator
// =============================================================================
//
// Lowers Long Mode privileged/system, I/O port, descriptor-table, segment,
// `FS`/`GS` base, and memory-ordering instructions onto Prism's flat SSA IR.
//
// Key invariants:
//   - Every `CALL_HELPER` that may read or mutate `CpuState::arch_u64` slots
//     calls `ctx.FlushLazyCc()` beforehand, passes
//     `CallHelperEffect::CLOBBER_ALL`, and calls `ctx.InvalidateLazyCc()` when
//     the helper can modify flags.
//   - Instructions that change control flow, privilege, paging, or halt
//     (`SYSCALL`, `SYSRET`, `INT`, `INT3`, `IRETQ`, `HLT`, `WRMSR`, `MOV CR*`,
//     `MOV DR*`, `INVLPG`, `STI`) terminate the TB cleanly.
//   - `RDFSBASE`/`RDGSBASE`/`WRFSBASE`/`WRGSBASE` lower purely inline via
//     `READ_CPU_U64`/`WRITE_CPU_U64` (gated on `spec.fsgsbase_en` -> `#UD`),
//     with inline 48-bit canonical checks (`#GP(0)`) on 64-bit writes.
//   - `MOV CR*` validates `CR` indices in `{0, 2, 3, 4, 8}` (`#UD` otherwise)
//     and `MOV DR*` validates `DR` indices in `{0..7}` (`#UD` otherwise), both
//     enforcing `CPL == 0` (`#GP(0)`).
// =============================================================================

#include "jit/frontend/x86_64/x86_translator_internal.hpp"

#include <cstdint>

#include "core/arch/x86_64/x86_trap.hpp"

namespace prism {
namespace {

constexpr uint8_t kRax = static_cast<uint8_t>(X86Gpr::RAX);
constexpr uint8_t kRcx = static_cast<uint8_t>(X86Gpr::RCX);
constexpr uint8_t kRdx = static_cast<uint8_t>(X86Gpr::RDX);
constexpr uint8_t kRsp = static_cast<uint8_t>(X86Gpr::RSP);
constexpr uint8_t kRsi = static_cast<uint8_t>(X86Gpr::RSI);
constexpr uint8_t kRdi = static_cast<uint8_t>(X86Gpr::RDI);

constexpr bool IsValidCrIndex(uint8_t cr_idx) noexcept {
  return cr_idx == 0U || cr_idx == 2U || cr_idx == 3U || cr_idx == 4U || cr_idx == 8U;
}

IrTemp ReadRm(X86TransCtx& ctx, const X86DecodedInsn& insn, uint8_t size, IrTemp& ea_out,
              bool& is_ss_out) {
  if (insn.is_mem) {
    ea_out = ctx.ComputeEa(insn, ctx.next_rip, is_ss_out);
    return ctx.EmitLoadMem(ea_out, size, /*sign_extend=*/false, is_ss_out);
  }
  ea_out = kInvalidTemp;
  is_ss_out = false;
  return ctx.ReadGpr(insn.rm, size, insn.prefixes.has_rex);
}

void WriteRm(X86TransCtx& ctx, const X86DecodedInsn& insn, uint8_t size, IrTemp val, IrTemp ea,
             bool is_ss) {
  if (insn.is_mem) {
    ctx.EmitStoreMem(ea, val, size, is_ss);
  } else {
    ctx.WriteGpr(insn.rm, val, size, insn.prefixes.has_rex);
  }
}

void EmitSoftIntTrap(X86TransCtx& ctx, uint8_t vec) {
  IrBuilder& b = ctx.builder;
  const uint16_t next_insns = static_cast<uint16_t>(ctx.insns_so_far + 1U);
  ctx.FlushLazyCc();
  const uint64_t code = PackX86TrapCode(vec, /*has_error_code=*/false, 0U) | kX86TrapSoftIntBit;
  const IrTemp args[4] = {
      b.EmitConst(code),
      b.EmitConst(0ULL),
      b.EmitConst(next_insns),
      ctx.EmitPcAddr(static_cast<int64_t>(ctx.next_rip - ctx.pc)),
  };
  b.EmitCallHelper(reinterpret_cast<void*>(ctx.helpers.trap), args, 4U, /*has_ret=*/false,
                   CallHelperEffect::CLOBBER_ALL);
  b.EmitExitTrap(next_insns);
  ctx.block_ended = true;
}

void TranslateInsOuts(X86TransCtx& ctx, const X86DecodedInsn& insn) {
  IrBuilder& b = ctx.builder;
  const bool is_ins = (insn.op == X86OpKind::INS);
  const uint8_t sz = insn.op_size;
  const uint8_t addr_sz = insn.addr_size;
  const uint8_t ptr_reg = is_ins ? kRdi : kRsi;
  const uint16_t next_insns = static_cast<uint16_t>(ctx.insns_so_far + 1U);

  auto emit_one = [&]() {
    if (ctx.spec.cpl != 0U) {
      // Enforce `CPL <= IOPL` strictly before any memory access so `OUTS`/`INS`
      // with an unmapped pointer raises `#GP(0)` rather than `#PF`.
      const IrTemp iopl = b.EmitAlu(IrOp::AND,
                                    b.EmitAlu(IrOp::SHR_U, b.EmitReadCpuU64(x86_slot::kRflags),
                                              b.EmitConst(kX86RflagsIoplShift)),
                                    b.EmitConst(3ULL));
      const size_t ok_br = b.EmitBranchCond(CondCode::EQ, iopl, b.EmitConst(3ULL), 0ULL);
      ctx.EmitTrap(PackX86TrapCode(static_cast<uint8_t>(X86Exception::GP), true, 0U), 0ULL);
      b.PatchBranchTarget(ok_br, b.NextInstIndex());
      ctx.block_ended = false;
    }

    const IrTemp port = ctx.ReadGpr(kRdx, 2U);
    const IrTemp ptr = ctx.ReadGpr(ptr_reg, addr_sz, /*has_rex=*/true);
    IrTemp ea = ptr;
    bool is_ss = false;
    if (ctx.spec.mode != X86ExecMode::LONG_64) {
      if (is_ins) {
        ea = b.EmitAlu(IrOp::ADD, ptr, ctx.EmitReadSegBase(X86Seg::ES));
      } else {
        const uint8_t seg_ov = insn.prefixes.seg_override;
        if (seg_ov == static_cast<uint8_t>(X86Seg::FS)) {
          ea = b.EmitAlu(IrOp::ADD, ptr, b.EmitReadCpuU64(x86_slot::kFsBase));
        } else if (seg_ov == static_cast<uint8_t>(X86Seg::GS)) {
          ea = b.EmitAlu(IrOp::ADD, ptr, b.EmitReadCpuU64(x86_slot::kGsBase));
        } else {
          const X86Seg src_seg =
              (seg_ov != kX86NoSegOverride) ? static_cast<X86Seg>(seg_ov) : X86Seg::DS;
          is_ss = (src_seg == X86Seg::SS);
          ea = b.EmitAlu(IrOp::ADD, ptr, ctx.EmitReadSegBase(src_seg));
        }
      }
    }
    if (is_ins) {
      const IrTemp in_args[4] = {
          port,
          b.EmitConst(sz),
          ctx.EmitPcAddr(0),
          b.EmitConst(ctx.insns_so_far),
      };
      const IrTemp val = b.EmitCallHelper(reinterpret_cast<void*>(ctx.helpers.io_in), in_args, 4U,
                                          /*has_ret=*/true, CallHelperEffect::CLOBBER_ALL);
      ctx.InvalidateLazyCc();
      ctx.EmitStoreMem(ea, val, sz, /*is_ss_seg=*/false);
    } else {
      const IrTemp val = ctx.EmitLoadMem(ea, sz, /*sign_extend=*/false, is_ss);
      const IrTemp out_args[4] = {
          port,
          val,
          b.EmitConst(PackX86IoOutArg(sz, ctx.insns_so_far)),
          ctx.EmitPcAddr(0),
      };
      b.EmitCallHelper(reinterpret_cast<void*>(ctx.helpers.io_out), out_args, 4U,
                       /*has_ret=*/false, CallHelperEffect::CLOBBER_ALL);
      ctx.InvalidateLazyCc();
    }

    // `DF` (bit 10) is disjoint from `kX86RflagsArithMask`.
    const IrTemp df =
        b.EmitAlu(IrOp::AND, b.EmitReadCpuU64(x86_slot::kRflags), b.EmitConst(kX86RflagsDf));
    const IrTemp step = ctx.SelectNonZero(
        df, b.EmitConst(static_cast<uint64_t>(-static_cast<int64_t>(sz))), b.EmitConst(sz));
    ctx.WriteGpr(ptr_reg, b.EmitAlu(IrOp::ADD, ptr, step), addr_sz, /*has_rex=*/true);
  };

  ctx.FlushLazyCc();
  if (!insn.prefixes.rep) {
    emit_one();
    return;
  }

  // `REP INS` / `REP OUTS` executes one preemptible iteration per TB slice.
  const IrTemp count = ctx.ReadGpr(kRcx, addr_sz, /*has_rex=*/true);
  const size_t br_zero = b.EmitBranchCond(CondCode::EQ, count, b.EmitConst(0ULL), 0ULL);
  emit_one();
  const IrTemp new_count = ctx.MaskToWidth(b.EmitAlu(IrOp::SUB, count, b.EmitConst(1ULL)), addr_sz);
  ctx.WriteGpr(kRcx, new_count, addr_sz, /*has_rex=*/true);
  const size_t br_done = b.EmitBranchCond(CondCode::EQ, new_count, b.EmitConst(0ULL), 0ULL);
  b.EmitExitDirect(/*exit_slot=*/1U, ctx.pc, ctx.insns_so_far);
  b.PatchBranchTarget(br_zero, b.NextInstIndex());
  b.PatchBranchTarget(br_done, b.NextInstIndex());
  b.EmitExitDirect(/*exit_slot=*/0U, ctx.next_rip, next_insns);
  ctx.block_ended = true;
}

void TranslateFsGsBase(X86TransCtx& ctx, const X86DecodedInsn& insn) {
  if (!ctx.spec.fsgsbase_en) {
    ctx.EmitUd();
    return;
  }
  IrBuilder& b = ctx.builder;
  const bool is_fs = (insn.op == X86OpKind::RDFSBASE || insn.op == X86OpKind::WRFSBASE);
  const bool is_read = (insn.op == X86OpKind::RDFSBASE || insn.op == X86OpKind::RDGSBASE);
  const uint8_t slot = is_fs ? x86_slot::kFsBase : x86_slot::kGsBase;

  if (is_read) {
    // 32-bit (`!rex_w`) `RDFSBASE`/`RDGSBASE` zero-extends via `WriteGpr`.
    ctx.WriteGpr(insn.rm, b.EmitReadCpuU64(slot), insn.op_size, /*has_rex=*/true);
    return;
  }

  const IrTemp val = ctx.ReadGpr(insn.rm, insn.op_size, /*has_rex=*/true);
  if (insn.op_size == 8U) {
    ctx.EmitCanonicalCheck(val, X86Exception::GP);
  }
  b.EmitWriteCpuU64(slot, val);
}

}  // namespace

bool TranslateX86Sys(X86TransCtx& ctx, const X86DecodedInsn& insn) {
  IrBuilder& b = ctx.builder;
  const uint16_t next_insns = static_cast<uint16_t>(ctx.insns_so_far + 1U);

  auto reject_lock = [&]() -> bool {
    if (insn.prefixes.lock) {
      ctx.EmitUd();
      return true;
    }
    return false;
  };

  switch (insn.op) {
    case X86OpKind::SYSCALL:
      if (!reject_lock()) {
        ctx.FlushLazyCc();
        const IrTemp args[3] = {
            ctx.EmitPcAddr(static_cast<int64_t>(ctx.next_rip - ctx.pc)),
            ctx.EmitPcAddr(0),
            b.EmitConst(ctx.insns_so_far),
        };
        const IrTemp target =
            b.EmitCallHelper(reinterpret_cast<void*>(ctx.helpers.syscall), args, 3U,
                             /*has_ret=*/true, CallHelperEffect::CLOBBER_ALL);
        ctx.InvalidateLazyCc();
        b.EmitExitIndirect(target, next_insns);
        ctx.block_ended = true;
      }
      return true;

    case X86OpKind::SYSRET:
      if (!reject_lock()) {
        ctx.FlushLazyCc();
        const IrTemp args[3] = {
            b.EmitConst(insn.prefixes.rex_w ? 1ULL : 0ULL),
            ctx.EmitPcAddr(0),
            b.EmitConst(ctx.insns_so_far),
        };
        const IrTemp target =
            b.EmitCallHelper(reinterpret_cast<void*>(ctx.helpers.sysret), args, 3U,
                             /*has_ret=*/true, CallHelperEffect::CLOBBER_ALL);
        ctx.InvalidateLazyCc();
        b.EmitExitIndirect(target, next_insns);
        ctx.block_ended = true;
      }
      return true;

    case X86OpKind::INT3:
      if (!reject_lock()) {
        EmitSoftIntTrap(ctx, static_cast<uint8_t>(X86Exception::BP));
      }
      return true;

    case X86OpKind::INT:
      if (!reject_lock()) {
        EmitSoftIntTrap(ctx, static_cast<uint8_t>(insn.imm & 0xFFU));
      }
      return true;

    case X86OpKind::IRET:
      if (!reject_lock()) {
        if (insn.op_size != 8U) {
          ctx.EmitUd();
          return true;
        }
        ctx.FlushLazyCc();
        const IrTemp args[2] = {ctx.EmitPcAddr(0), b.EmitConst(ctx.insns_so_far)};
        const IrTemp target = b.EmitCallHelper(reinterpret_cast<void*>(ctx.helpers.iretq), args, 2U,
                                               /*has_ret=*/true, CallHelperEffect::CLOBBER_ALL);
        ctx.InvalidateLazyCc();
        b.EmitExitIndirect(target, next_insns);
        ctx.block_ended = true;
      }
      return true;

    case X86OpKind::RETF:
      if (!reject_lock()) {
        ctx.FlushLazyCc();
        const uint64_t imm16 = (insn.operand_form == X86OperandForm::IMM_ONLY)
                                   ? (static_cast<uint64_t>(insn.imm) & 0xFFFFULL)
                                   : 0ULL;
        const uint64_t packed = static_cast<uint64_t>(insn.op_size) | (imm16 << 16);
        const IrTemp args[3] = {
            b.EmitConst(packed),
            ctx.EmitPcAddr(0),
            b.EmitConst(ctx.insns_so_far),
        };
        const IrTemp target = b.EmitCallHelper(reinterpret_cast<void*>(ctx.helpers.retf), args, 3U,
                                               /*has_ret=*/true, CallHelperEffect::CLOBBER_ALL);
        ctx.InvalidateLazyCc();
        b.EmitExitIndirect(target, next_insns);
        ctx.block_ended = true;
      }
      return true;

    case X86OpKind::CLTS:
      if (!reject_lock()) {
        if (ctx.spec.cpl != 0U) {
          ctx.EmitTrap(PackX86TrapCode(static_cast<uint8_t>(X86Exception::GP), true, 0U), 0ULL);
          return true;
        }
        ctx.FlushLazyCc();
        const IrTemp args[2] = {ctx.EmitPcAddr(0), b.EmitConst(ctx.insns_so_far)};
        b.EmitCallHelper(reinterpret_cast<void*>(ctx.helpers.clts), args, 2U, /*has_ret=*/false,
                         CallHelperEffect::CLOBBER_ALL);
        b.EmitExitDirect(/*exit_slot=*/0U, ctx.next_rip, next_insns);
        ctx.block_ended = true;
      }
      return true;

    case X86OpKind::CLI:
    case X86OpKind::STI:
      if (!reject_lock()) {
        const bool is_sti = (insn.op == X86OpKind::STI);
        if (!is_sti && ctx.spec.cpl == 0U) {
          const IrTemp rflags = b.EmitReadCpuU64(x86_slot::kRflags);
          b.EmitWriteCpuU64(x86_slot::kRflags,
                            b.EmitAlu(IrOp::AND, rflags, b.EmitConst(~kX86RflagsIf)));
          return true;
        }
        ctx.FlushLazyCc();
        const IrTemp args[4] = {
            b.EmitConst(is_sti ? 1ULL : 0ULL),
            ctx.EmitPcAddr(0),
            b.EmitConst(ctx.insns_so_far),
            ctx.EmitPcAddr(static_cast<int64_t>(ctx.next_rip - ctx.pc)),
        };
        b.EmitCallHelper(reinterpret_cast<void*>(ctx.helpers.cli_sti), args, 4U, /*has_ret=*/false,
                         CallHelperEffect::CLOBBER_ALL);
        if (is_sti) {
          // Enforce Intel's 1-instruction `STI` interrupt shadow by keeping the
          // immediately following instruction (e.g., `HLT` in `sti; hlt`) inside
          // this TB and terminating the TB immediately after it (`exec_budget`
          // is zeroed inside `HelperX86CliSti` so IRQs are checked promptly).
          ctx.sti_shadow_pending = true;
        }
      }
      return true;

    case X86OpKind::HLT:
      if (!reject_lock()) {
        ctx.FlushLazyCc();
        const IrTemp args[3] = {
            ctx.EmitPcAddr(static_cast<int64_t>(ctx.next_rip - ctx.pc)),
            ctx.EmitPcAddr(0),
            b.EmitConst(ctx.insns_so_far),
        };
        b.EmitCallHelper(reinterpret_cast<void*>(ctx.helpers.hlt), args, 3U, /*has_ret=*/false,
                         CallHelperEffect::CLOBBER_ALL);
        b.EmitExitDirect(/*exit_slot=*/0U, ctx.next_rip, next_insns);
        ctx.block_ended = true;
      }
      return true;

    case X86OpKind::MOV_FROM_CR:
    case X86OpKind::MOV_TO_CR:
      if (!reject_lock()) {
        if (!IsValidCrIndex(insn.reg)) {
          ctx.EmitUd();
          return true;
        }
        if (ctx.spec.cpl != 0U) {
          ctx.EmitTrap(PackX86TrapCode(static_cast<uint8_t>(X86Exception::GP), true, 0U), 0ULL);
          return true;
        }
        ctx.FlushLazyCc();
        if (insn.op == X86OpKind::MOV_FROM_CR) {
          const IrTemp args[3] = {
              b.EmitConst(insn.reg),
              ctx.EmitPcAddr(0),
              b.EmitConst(ctx.insns_so_far),
          };
          const IrTemp val =
              b.EmitCallHelper(reinterpret_cast<void*>(ctx.helpers.read_cr), args, 3U,
                               /*has_ret=*/true, CallHelperEffect::CLOBBER_ALL);
          ctx.WriteGpr(insn.rm, val, insn.op_size, /*has_rex=*/true);
        } else {
          const IrTemp val = ctx.ReadGpr(insn.rm, insn.op_size, /*has_rex=*/true);
          const IrTemp args[4] = {
              b.EmitConst(insn.reg),
              val,
              ctx.EmitPcAddr(0),
              b.EmitConst(ctx.insns_so_far),
          };
          b.EmitCallHelper(reinterpret_cast<void*>(ctx.helpers.write_cr), args, 4U,
                           /*has_ret=*/false, CallHelperEffect::CLOBBER_ALL);
          b.EmitExitDirect(/*exit_slot=*/0U, ctx.next_rip, next_insns);
          ctx.block_ended = true;
        }
      }
      return true;

    case X86OpKind::MOV_FROM_DR:
    case X86OpKind::MOV_TO_DR:
      if (!reject_lock()) {
        if (insn.reg >= 8U) {
          ctx.EmitUd();
          return true;
        }
        if (ctx.spec.cpl != 0U) {
          ctx.EmitTrap(PackX86TrapCode(static_cast<uint8_t>(X86Exception::GP), true, 0U), 0ULL);
          return true;
        }
        ctx.FlushLazyCc();
        if (insn.op == X86OpKind::MOV_FROM_DR) {
          const IrTemp args[3] = {
              b.EmitConst(insn.reg),
              ctx.EmitPcAddr(0),
              b.EmitConst(ctx.insns_so_far),
          };
          const IrTemp val =
              b.EmitCallHelper(reinterpret_cast<void*>(ctx.helpers.read_dr), args, 3U,
                               /*has_ret=*/true, CallHelperEffect::CLOBBER_ALL);
          ctx.WriteGpr(insn.rm, val, insn.op_size, /*has_rex=*/true);
        } else {
          const IrTemp val = ctx.ReadGpr(insn.rm, insn.op_size, /*has_rex=*/true);
          const IrTemp args[4] = {
              b.EmitConst(insn.reg),
              val,
              ctx.EmitPcAddr(0),
              b.EmitConst(ctx.insns_so_far),
          };
          b.EmitCallHelper(reinterpret_cast<void*>(ctx.helpers.write_dr), args, 4U,
                           /*has_ret=*/false, CallHelperEffect::CLOBBER_ALL);
          b.EmitExitDirect(/*exit_slot=*/0U, ctx.next_rip, next_insns);
          ctx.block_ended = true;
        }
      }
      return true;

    case X86OpKind::RDMSR:
      if (!reject_lock()) {
        ctx.FlushLazyCc();
        const IrTemp args[3] = {
            ctx.ReadGpr(kRcx, 4U),
            ctx.EmitPcAddr(0),
            b.EmitConst(ctx.insns_so_far),
        };
        b.EmitCallHelper(reinterpret_cast<void*>(ctx.helpers.rdmsr), args, 3U, /*has_ret=*/false,
                         CallHelperEffect::CLOBBER_ALL);
      }
      return true;

    case X86OpKind::WRMSR:
      if (!reject_lock()) {
        ctx.FlushLazyCc();
        const IrTemp lo = ctx.ReadGpr(kRax, 4U);
        const IrTemp hi = ctx.ReadGpr(kRdx, 4U);
        const IrTemp val = b.EmitAlu(IrOp::OR, b.EmitAlu(IrOp::SHL, hi, b.EmitConst(32ULL)), lo);
        const IrTemp args[4] = {
            ctx.ReadGpr(kRcx, 4U),
            val,
            ctx.EmitPcAddr(0),
            b.EmitConst(ctx.insns_so_far),
        };
        b.EmitCallHelper(reinterpret_cast<void*>(ctx.helpers.wrmsr), args, 4U, /*has_ret=*/false,
                         CallHelperEffect::CLOBBER_ALL);
        b.EmitExitDirect(/*exit_slot=*/0U, ctx.next_rip, next_insns);
        ctx.block_ended = true;
      }
      return true;

    case X86OpKind::CPUID:
      if (!reject_lock()) {
        ctx.FlushLazyCc();
        b.EmitCallHelper(reinterpret_cast<void*>(ctx.helpers.cpuid), nullptr, 0U, /*has_ret=*/false,
                         CallHelperEffect::CLOBBER_ALL);
      }
      return true;

    case X86OpKind::RDTSC:
    case X86OpKind::RDTSCP:
      if (!reject_lock()) {
        ctx.FlushLazyCc();
        const IrTemp is_rdtscp = b.EmitConst((insn.op == X86OpKind::RDTSCP) ? 1ULL : 0ULL);
        b.EmitCallHelper(reinterpret_cast<void*>(ctx.helpers.rdtsc), &is_rdtscp, 1U,
                         /*has_ret=*/false, CallHelperEffect::CLOBBER_ALL);
      }
      return true;

    case X86OpKind::IN:
      if (!reject_lock()) {
        ctx.FlushLazyCc();
        const IrTemp port = (insn.operand_form == X86OperandForm::ACC_IMM_IO)
                                ? b.EmitConst(insn.imm & 0xFFULL)
                                : ctx.ReadGpr(kRdx, 2U);
        const IrTemp args[4] = {
            port,
            b.EmitConst(insn.op_size),
            ctx.EmitPcAddr(0),
            b.EmitConst(ctx.insns_so_far),
        };
        const IrTemp val = b.EmitCallHelper(reinterpret_cast<void*>(ctx.helpers.io_in), args, 4U,
                                            /*has_ret=*/true, CallHelperEffect::CLOBBER_ALL);
        ctx.WriteGpr(kRax, val, insn.op_size, /*has_rex=*/false);
      }
      return true;

    case X86OpKind::OUT:
      if (!reject_lock()) {
        ctx.FlushLazyCc();
        const IrTemp port = (insn.operand_form == X86OperandForm::ACC_IMM_IO)
                                ? b.EmitConst(insn.imm & 0xFFULL)
                                : ctx.ReadGpr(kRdx, 2U);
        const IrTemp args[4] = {
            port,
            ctx.ReadGpr(kRax, insn.op_size, /*has_rex=*/false),
            b.EmitConst(PackX86IoOutArg(insn.op_size, ctx.insns_so_far)),
            ctx.EmitPcAddr(0),
        };
        b.EmitCallHelper(reinterpret_cast<void*>(ctx.helpers.io_out), args, 4U, /*has_ret=*/false,
                         CallHelperEffect::CLOBBER_ALL);
      }
      return true;

    case X86OpKind::INS:
    case X86OpKind::OUTS:
      if (!reject_lock()) {
        TranslateInsOuts(ctx, insn);
      }
      return true;

    case X86OpKind::INVLPG:
      if (!reject_lock()) {
        bool is_ss = false;
        const IrTemp ea = ctx.ComputeEa(insn, ctx.next_rip, is_ss);
        ctx.FlushLazyCc();
        const IrTemp args[3] = {ea, ctx.EmitPcAddr(0), b.EmitConst(ctx.insns_so_far)};
        b.EmitCallHelper(reinterpret_cast<void*>(ctx.helpers.invlpg), args, 3U, /*has_ret=*/false,
                         CallHelperEffect::CLOBBER_ALL);
        b.EmitExitDirect(/*exit_slot=*/0U, ctx.next_rip, next_insns);
        ctx.block_ended = true;
      }
      return true;

    case X86OpKind::SWAPGS:
      if (!reject_lock()) {
        ctx.FlushLazyCc();
        const IrTemp args[2] = {ctx.EmitPcAddr(0), b.EmitConst(ctx.insns_so_far)};
        b.EmitCallHelper(reinterpret_cast<void*>(ctx.helpers.swapgs), args, 2U, /*has_ret=*/false,
                         CallHelperEffect::CLOBBER_ALL);
      }
      return true;

    case X86OpKind::CLAC:
    case X86OpKind::STAC:
      if (!reject_lock()) {
        ctx.FlushLazyCc();
        const IrTemp args[3] = {
            b.EmitConst((insn.op == X86OpKind::STAC) ? 1ULL : 0ULL),
            ctx.EmitPcAddr(0),
            b.EmitConst(ctx.insns_so_far),
        };
        b.EmitCallHelper(reinterpret_cast<void*>(ctx.helpers.stac_clac), args, 3U,
                         /*has_ret=*/false, CallHelperEffect::CLOBBER_ALL);
        // Terminate the TB so JIT backends reload pinned `tlb_ptr` after bank switch.
        b.EmitExitDirect(/*exit_slot=*/0U, ctx.next_rip, next_insns);
        ctx.block_ended = true;
      }
      return true;

    case X86OpKind::INVD:
    case X86OpKind::WBINVD:
      if (!reject_lock()) {
        if (ctx.spec.cpl != 0U) {
          ctx.EmitTrap(PackX86TrapCode(static_cast<uint8_t>(X86Exception::GP), true, 0U), 0ULL);
        }
        // Emulated DRAM is coherent; no cache writeback/invalidation required.
      }
      return true;

    case X86OpKind::LMSW:
      if (!reject_lock()) {
        if (ctx.spec.cpl != 0U) {
          ctx.EmitTrap(PackX86TrapCode(static_cast<uint8_t>(X86Exception::GP), true, 0U), 0ULL);
          return true;
        }
        IrTemp ea = kInvalidTemp;
        bool is_ss = false;
        const IrTemp val = ReadRm(ctx, insn, 2U, ea, is_ss);
        ctx.FlushLazyCc();
        const IrTemp args[3] = {
            val,
            ctx.EmitPcAddr(0),
            b.EmitConst(ctx.insns_so_far),
        };
        b.EmitCallHelper(reinterpret_cast<void*>(ctx.helpers.lmsw), args, 3U, /*has_ret=*/false,
                         CallHelperEffect::CLOBBER_ALL);
        b.EmitExitDirect(/*exit_slot=*/0U, ctx.next_rip, next_insns);
        ctx.block_ended = true;
      }
      return true;

    case X86OpKind::SMSW:
      if (!reject_lock()) {
        IrTemp ea = kInvalidTemp;
        bool is_ss = false;
        if (insn.is_mem) {
          ea = ctx.ComputeEa(insn, ctx.next_rip, is_ss);
        }
        ctx.FlushLazyCc();
        const IrTemp val = b.EmitCallHelper(reinterpret_cast<void*>(ctx.helpers.smsw), nullptr, 0U,
                                            /*has_ret=*/true, CallHelperEffect::CLOBBER_ALL);
        WriteRm(ctx, insn, insn.is_mem ? 2U : insn.op_size, val, ea, is_ss);
      }
      return true;

    case X86OpKind::LGDT:
    case X86OpKind::LIDT:
      if (!reject_lock()) {
        bool is_ss = false;
        const IrTemp ea = ctx.ComputeEa(insn, ctx.next_rip, is_ss);
        ctx.FlushLazyCc();
        const bool is_lidt = (insn.op == X86OpKind::LIDT);
        const IrTemp args[3] = {
            ea,
            b.EmitConst(
                PackX86DescTableArg(is_lidt, insn.op_size == 8U, ctx.insns_so_far, insn.op_size)),
            ctx.EmitPcAddr(0),
        };
        b.EmitCallHelper(reinterpret_cast<void*>(ctx.helpers.lgdt_lidt), args, 3U,
                         /*has_ret=*/false, CallHelperEffect::CLOBBER_ALL);
      }
      return true;

    case X86OpKind::SGDT:
    case X86OpKind::SIDT:
      if (!reject_lock()) {
        bool is_ss = false;
        const IrTemp ea = ctx.ComputeEa(insn, ctx.next_rip, is_ss);
        ctx.FlushLazyCc();
        const bool is_sidt = (insn.op == X86OpKind::SIDT);
        const IrTemp args[3] = {
            ea,
            b.EmitConst(
                PackX86DescTableArg(is_sidt, insn.op_size == 8U, ctx.insns_so_far, insn.op_size)),
            ctx.EmitPcAddr(0),
        };
        b.EmitCallHelper(reinterpret_cast<void*>(ctx.helpers.sgdt_sidt), args, 3U,
                         /*has_ret=*/false, CallHelperEffect::CLOBBER_ALL);
      }
      return true;

    case X86OpKind::LLDT:
    case X86OpKind::LTR:
      if (!reject_lock()) {
        IrTemp ea = kInvalidTemp;
        bool is_ss = false;
        const IrTemp sel = ReadRm(ctx, insn, 2U, ea, is_ss);
        ctx.FlushLazyCc();
        const IrTemp args[3] = {
            sel,
            b.EmitConst(PackX86SysSelArg(insn.op == X86OpKind::LTR, ctx.insns_so_far)),
            ctx.EmitPcAddr(0),
        };
        b.EmitCallHelper(reinterpret_cast<void*>(ctx.helpers.ltr_lldt), args, 3U,
                         /*has_ret=*/false, CallHelperEffect::CLOBBER_ALL);
      }
      return true;

    case X86OpKind::SLDT:
    case X86OpKind::STR:
      if (!reject_lock()) {
        IrTemp ea = kInvalidTemp;
        bool is_ss = false;
        if (insn.is_mem) {
          ea = ctx.ComputeEa(insn, ctx.next_rip, is_ss);
        }
        ctx.FlushLazyCc();
        const IrTemp is_str = b.EmitConst((insn.op == X86OpKind::STR) ? 1ULL : 0ULL);
        const IrTemp sel =
            b.EmitCallHelper(reinterpret_cast<void*>(ctx.helpers.str_sldt), &is_str, 1U,
                             /*has_ret=*/true, CallHelperEffect::CLOBBER_ALL);
        WriteRm(ctx, insn, insn.op_size, sel, ea, is_ss);
      }
      return true;

    case X86OpKind::LAR:
    case X86OpKind::LSL:
    case X86OpKind::VERR:
    case X86OpKind::VERW:
      if (!reject_lock()) {
        X86SegQueryKind kind = X86SegQueryKind::LAR;
        if (insn.op == X86OpKind::LSL) {
          kind = X86SegQueryKind::LSL;
        } else if (insn.op == X86OpKind::VERR) {
          kind = X86SegQueryKind::VERR;
        } else if (insn.op == X86OpKind::VERW) {
          kind = X86SegQueryKind::VERW;
        }
        IrTemp ea = kInvalidTemp;
        bool is_ss = false;
        const IrTemp sel = ReadRm(ctx, insn, 2U, ea, is_ss);
        ctx.FlushLazyCc();
        const IrTemp args[3] = {
            sel,
            b.EmitConst(PackX86SegQueryArg(kind, insn.reg, insn.op_size, ctx.insns_so_far)),
            ctx.EmitPcAddr(0),
        };
        b.EmitCallHelper(reinterpret_cast<void*>(ctx.helpers.seg_query), args, 3U,
                         /*has_ret=*/false, CallHelperEffect::CLOBBER_ALL);
        ctx.InvalidateLazyCc();
      }
      return true;

    case X86OpKind::MOV_FROM_SREG:
      if (!reject_lock()) {
        IrTemp ea = kInvalidTemp;
        bool is_ss = false;
        if (insn.is_mem) {
          ea = ctx.ComputeEa(insn, ctx.next_rip, is_ss);
        }
        ctx.FlushLazyCc();
        const IrTemp seg_arg = b.EmitConst(insn.seg_reg);
        const IrTemp sel =
            b.EmitCallHelper(reinterpret_cast<void*>(ctx.helpers.read_seg), &seg_arg, 1U,
                             /*has_ret=*/true, CallHelperEffect::CLOBBER_ALL);
        WriteRm(ctx, insn, insn.op_size, sel, ea, is_ss);
      }
      return true;

    case X86OpKind::MOV_TO_SREG:
      if (!reject_lock()) {
        IrTemp ea = kInvalidTemp;
        bool is_ss = false;
        const IrTemp sel = ReadRm(ctx, insn, 2U, ea, is_ss);
        ctx.FlushLazyCc();
        const IrTemp args[3] = {
            sel,
            b.EmitConst(PackX86LoadSegArg(static_cast<X86Seg>(insn.seg_reg), ctx.insns_so_far)),
            ctx.EmitPcAddr(0),
        };
        b.EmitCallHelper(reinterpret_cast<void*>(ctx.helpers.load_seg), args, 3U,
                         /*has_ret=*/false, CallHelperEffect::CLOBBER_ALL);
        if (static_cast<X86Seg>(insn.seg_reg) == X86Seg::SS) {
          b.EmitExitDirect(/*exit_slot=*/0U, ctx.next_rip, next_insns);
          ctx.block_ended = true;
        }
      }
      return true;

    case X86OpKind::PUSH_SEG:
      if (!reject_lock()) {
        ctx.FlushLazyCc();
        const IrTemp seg_arg = b.EmitConst(insn.seg_reg);
        const IrTemp sel =
            b.EmitCallHelper(reinterpret_cast<void*>(ctx.helpers.read_seg), &seg_arg, 1U,
                             /*has_ret=*/true, CallHelperEffect::CLOBBER_ALL);
        const uint8_t stack_sz = ctx.StackWidth();
        const IrTemp old_sp = ctx.ReadGpr(kRsp, stack_sz);
        const IrTemp new_sp =
            ctx.MaskToWidth(b.EmitAlu(IrOp::SUB, old_sp, b.EmitConst(insn.op_size)), stack_sz);
        ctx.EmitStoreMem(ctx.EmitStackLinear(new_sp), sel, insn.op_size, /*is_ss_seg=*/true);
        ctx.WriteGpr(kRsp, new_sp, stack_sz);
      }
      return true;

    case X86OpKind::POP_SEG:
      if (!reject_lock()) {
        const uint8_t stack_sz = ctx.StackWidth();
        const IrTemp old_sp = ctx.ReadGpr(kRsp, stack_sz);
        const IrTemp sel = ctx.EmitLoadMem(ctx.EmitStackLinear(old_sp), insn.op_size,
                                           /*sign_extend=*/false, /*is_ss_seg=*/true);
        ctx.FlushLazyCc();
        const IrTemp args[3] = {
            sel,
            b.EmitConst(PackX86LoadSegArg(static_cast<X86Seg>(insn.seg_reg), ctx.insns_so_far)),
            ctx.EmitPcAddr(0),
        };
        b.EmitCallHelper(reinterpret_cast<void*>(ctx.helpers.load_seg), args, 3U,
                         /*has_ret=*/false, CallHelperEffect::CLOBBER_ALL);
        // Commit `SP/ESP/RSP` only after descriptor validation succeeds.
        const IrTemp new_sp =
            ctx.MaskToWidth(b.EmitAlu(IrOp::ADD, old_sp, b.EmitConst(insn.op_size)), stack_sz);
        ctx.WriteGpr(kRsp, new_sp, stack_sz);
        if (static_cast<X86Seg>(insn.seg_reg) == X86Seg::SS) {
          b.EmitExitDirect(/*exit_slot=*/0U, ctx.next_rip, next_insns);
          ctx.block_ended = true;
        }
      }
      return true;

    case X86OpKind::RDFSBASE:
    case X86OpKind::RDGSBASE:
    case X86OpKind::WRFSBASE:
    case X86OpKind::WRGSBASE:
      if (!reject_lock()) {
        TranslateFsGsBase(ctx, insn);
      }
      return true;

    case X86OpKind::LFENCE:
    case X86OpKind::MFENCE:
    case X86OpKind::SFENCE:
      if (!reject_lock()) {
        b.EmitFence();
      }
      return true;

    case X86OpKind::CLFLUSH:
    case X86OpKind::CLFLUSHOPT:
      if (!reject_lock()) {
        bool is_ss = false;
        const IrTemp ea = ctx.ComputeEa(insn, ctx.next_rip, is_ss);
        ctx.EmitCanonicalCheck(ea, is_ss ? X86Exception::SS : X86Exception::GP);
        b.EmitFence();
      }
      return true;

    default:
      return false;
  }
}

}  // namespace prism
