// =============================================================================
// jit/frontend/aarch64/trans_a64_sys.cpp — System, Barrier & Exception Translator
// =============================================================================
//
// Lowers AArch64 system, barrier, hint, and exception-generating instructions:
//   - `MRS`, `MSR` (register & PSTATE immediate `SPSel`/`PAN`/`DAIFSet`/`DAIFClr`)
//   - `SYS` (`DC ZVA` inline via `CACHE_ZERO_64` + `TLBI`/`AT`/`IC`/`DC` via helper)
//   - `SVC`, `HVC`, `SMC`, `ERET`, `BRK`, `HLT`
//   - `NOP`, `YIELD`, `WFE`, `SEV`, `SEVL` (no-ops), `WFI` (sleep exit)
//   - `DMB`, `DSB`, `ISB`, `CLREX`
// =============================================================================

#include <cstdint>

#include "core/arch/aarch64/a64_defs.hpp"
#include "jit/frontend/aarch64/a64_translator_internal.hpp"

namespace prism {

namespace {

// Returns `true` when writing `sysreg_key` can change translation/MMU/IRQ/TB
// specialization state and therefore must end the Translation Block cleanly.
constexpr bool MsrMustEndBlock(uint16_t key) noexcept {
  namespace sys = a64_sysreg;
  switch (key) {
    case sys::kSctlrEl1:
    case sys::kTcrEl1:
    case sys::kTtbr0El1:
    case sys::kTtbr1El1:
    case sys::kMairEl1:
    case sys::kCpacrEl1:
    case sys::kDaif:
    case sys::kSpSel:
    case sys::kPan:
    case sys::kCntvCtlEl0:
    case sys::kCntpCtlEl0:
    case sys::kMdscrEl1:
    case sys::kOslarEl1:
    case sys::kOsdlrEl1:
      return true;
    default: {
      if (sys::IsDebugBpWpSysReg(key)) {
        return true;
      }
      // GICv3 `ICC_*` registers (`op0=3, CRn=12`) may unmask/acknowledge IRQs.
      const uint8_t op0 = static_cast<uint8_t>((key >> 14) & 3U);
      const uint8_t crn = static_cast<uint8_t>((key >> 7) & 0xFU);
      return (op0 == 3U && (crn == 12U || crn == 4U));
    }
  }
}

}  // namespace

A64TransStatus TranslateA64Sys(A64TransCtx& ctx, const DecodedA64Insn& insn) {
  IrBuilder& b = ctx.builder;
  const uint32_t raw = insn.raw;

  switch (insn.opcode) {
    case A64Opcode::HINT: {
      const uint8_t crm = static_cast<uint8_t>((raw >> 8) & 0xFU);
      const uint8_t op2 = static_cast<uint8_t>((raw >> 5) & 7U);
      // `WFI` (`CRm=0, op2=3`): yield CPU via `HelperA64Wfi` and serialize exit.
      if (crm == 0U && op2 == 3U) {
        const IrTemp args[4] = {
            ctx.EmitPcAddr(4),
            b.EmitConst(ctx.insns_so_far),
            b.EmitConst(0ULL),
            b.EmitConst(0ULL),
        };
        b.EmitCallHelper(reinterpret_cast<void*>(ctx.helpers.wfi), args, 4U, /*has_ret=*/false,
                         CallHelperEffect::CLOBBER_ALL);
        return ctx.EmitSerializedExit();
      }
      // `NOP` (`0,0`), `YIELD` (`0,1`), `WFE` (`0,2`), `SEV` (`0,4`), `SEVL` (`0,5`),
      // and all unallocated ARMv8 HINT encodings architecturally execute as NOP!
      return A64TransStatus::CONTINUE;
    }

    case A64Opcode::DMB:
    case A64Opcode::DSB:
      b.EmitFence();
      return A64TransStatus::CONTINUE;

    case A64Opcode::ISB:
      b.EmitFence();
      return ctx.EmitSerializedExit();

    case A64Opcode::CLREX: {
      // Clear exclusive monitor by invoking `HelperA64Sys` with synthetic `CLREX` key
      // or let `HelperA64Sys` handle `CLREX`? Wait: `CLREX` only clears
      // `cpu.reservation_valid` — let's check if we need a helper call or if
      // `HelperA64Sys` handles `op0=0, op1=3, CRn=3, CRm=*, op2=2`!
      // Using `HelperA64Sys` with `(raw >> 5) & 0xFFFF` keeps `reservation_valid`
      // cleared cleanly in both JIT and `IrInterp`!
      const uint16_t key = static_cast<uint16_t>((raw >> 5) & 0xFFFFU);
      const IrTemp args[4] = {b.EmitConst(key), b.EmitConst(0ULL), b.EmitConst(ctx.insns_so_far),
                              ctx.EmitPcAddr(0)};
      b.EmitCallHelper(reinterpret_cast<void*>(ctx.helpers.sys_op), args, 4U, /*has_ret=*/false,
                       CallHelperEffect::PRESERVES_GPR);
      return A64TransStatus::CONTINUE;
    }

    case A64Opcode::SVC:
    case A64Opcode::HVC:
    case A64Opcode::SMC: {
      const uint32_t kind =
          (insn.opcode == A64Opcode::SVC) ? 0U : ((insn.opcode == A64Opcode::HVC) ? 1U : 2U);
      const uint32_t imm16 = (raw >> 5) & 0xFFFFU;
      const uint64_t packed = (static_cast<uint64_t>(kind) << 16) | imm16;

      const IrTemp args[4] = {
          b.EmitConst(packed),
          b.EmitConst(ctx.insns_so_far),
          ctx.EmitPcAddr(0),
          b.EmitConst(0ULL),
      };
      b.EmitCallHelper(reinterpret_cast<void*>(ctx.helpers.svc_hvc_smc), args, 4U,
                       /*has_ret=*/false, CallHelperEffect::CLOBBER_ALL);
      // If `SVC`/`HVC`/`SMC` raised a trap, `CALL_HELPER` exits immediately via
      // the trap check; if `HVC`/`SMC` was handled by PSCI, continue at `pc + 4`.
      return ctx.EmitSerializedExit();
    }

    case A64Opcode::BRK: {
      const uint32_t imm16 = (raw >> 5) & 0xFFFFU;
      return ctx.EmitTrap(PackA64Esr(A64Ec::BRK_A64, imm16), 0ULL);
    }

    case A64Opcode::HLT:
      return ctx.EmitIllegal();

    case A64Opcode::ERET: {
      const IrTemp args[4] = {
          b.EmitConst(ctx.insns_so_far),
          ctx.EmitPcAddr(0),
          b.EmitConst(0ULL),
          b.EmitConst(0ULL),
      };
      const IrTemp next_pc = b.EmitCallHelper(reinterpret_cast<void*>(ctx.helpers.eret), args, 4U,
                                              /*has_ret=*/true, CallHelperEffect::CLOBBER_ALL);
      b.EmitExitIndirect(next_pc, static_cast<uint16_t>(ctx.insns_so_far + 1U));
      return A64TransStatus::END_BLOCK;
    }

    case A64Opcode::MRS: {
      namespace sys = a64_sysreg;
      const uint16_t key = static_cast<uint16_t>((raw >> 5) & 0xFFFFU);

      // Fast-path inline IR for high-frequency AArch64 system registers that
      // live directly inside `CpuState` (eliminating C-ABI helper calls,
      // `CLOBBER_ALL` register flushes, and `A64SysRegBank::Read` dispatch).
      switch (key) {
        case sys::kTpidrEl0:
          ctx.WriteRegOrZero(insn.rd, b.EmitReadCpuU64(a64_slot::kTpidrEl0), /*is_64=*/true);
          return A64TransStatus::CONTINUE;
        case sys::kTpidrroEl0:
          ctx.WriteRegOrZero(insn.rd, b.EmitReadCpuU64(a64_slot::kTpidrroEl0), /*is_64=*/true);
          return A64TransStatus::CONTINUE;
        case sys::kNzcv:
          ctx.WriteRegOrZero(insn.rd, b.EmitReadCpuU64(a64_slot::kNzcv), /*is_64=*/true);
          return A64TransStatus::CONTINUE;
        case sys::kTpidrEl1:
          if (ctx.spec.el >= 1U) {
            ctx.WriteRegOrZero(insn.rd, b.EmitReadCpuU64(a64_slot::kTpidrEl1), /*is_64=*/true);
            return A64TransStatus::CONTINUE;
          }
          break;
        case sys::kSpEl0:
          if (ctx.spec.el >= 1U) {
            // ARM64 Linux `get_current()` executes `MRS Xn, SP_EL0` in almost
            // every kernel function. Branchlessly select shadow `A64SpEl0(cpu)`
            // when `PSTATE.SP == 1` (EL1h) or live `gpr[31]` when `SP == 0`
            // (EL1t) so `SPSel` does not need to enter `A64TbSpecFlags`.
            const IrTemp spsel = b.EmitAlu(IrOp::AND, b.EmitReadCpuU64(a64_slot::kPstate),
                                           b.EmitConst(a64::kPstateSpSel));
            const IrTemp from_shadow =
                b.EmitAlu(IrOp::CZERO_EQZ, b.EmitReadCpuU64(a64_slot::kSpEl0), spsel);
            const IrTemp from_gpr = b.EmitAlu(IrOp::CZERO_NEZ, b.EmitReadGpr(31U), spsel);
            ctx.WriteRegOrZero(insn.rd, b.EmitAlu(IrOp::OR, from_shadow, from_gpr), /*is_64=*/true);
            return A64TransStatus::CONTINUE;
          }
          break;
        case sys::kCurrentEl:
          if (ctx.spec.el >= 1U) {
            ctx.WriteRegOrZero(insn.rd, b.EmitConst(static_cast<uint64_t>(ctx.spec.el) << 2),
                               /*is_64=*/true);
            return A64TransStatus::CONTINUE;
          }
          break;
        case sys::kDaif:
          if (ctx.spec.el >= 1U) {
            const IrTemp daif = b.EmitAlu(IrOp::AND, b.EmitReadCpuU64(a64_slot::kPstate),
                                          b.EmitConst(a64::kPstateDaifMask));
            ctx.WriteRegOrZero(insn.rd, daif, /*is_64=*/true);
            return A64TransStatus::CONTINUE;
          }
          break;
        case sys::kPan:
          if (ctx.spec.el >= 1U) {
            const IrTemp pan = b.EmitAlu(IrOp::AND, b.EmitReadCpuU64(a64_slot::kPstate),
                                         b.EmitConst(a64::kPstatePan));
            ctx.WriteRegOrZero(insn.rd, pan, /*is_64=*/true);
            return A64TransStatus::CONTINUE;
          }
          break;
        case sys::kSpSel:
          if (ctx.spec.el >= 1U) {
            const IrTemp spsel = b.EmitAlu(IrOp::AND, b.EmitReadCpuU64(a64_slot::kPstate),
                                           b.EmitConst(a64::kPstateSpSel));
            ctx.WriteRegOrZero(insn.rd, spsel, /*is_64=*/true);
            return A64TransStatus::CONTINUE;
          }
          break;
        default:
          break;
      }

      const uint64_t rd_and_insns =
          static_cast<uint64_t>(insn.rd) | (static_cast<uint64_t>(ctx.insns_so_far) << 16);
      const IrTemp args[4] = {
          b.EmitConst(key),
          b.EmitConst(rd_and_insns),
          ctx.EmitPcAddr(0),
          b.EmitConst(0ULL),
      };
      b.EmitCallHelper(reinterpret_cast<void*>(ctx.helpers.mrs), args, 4U, /*has_ret=*/false,
                       CallHelperEffect::CLOBBER_ALL);
      return A64TransStatus::CONTINUE;
    }

    case A64Opcode::MSR_REG: {
      namespace sys = a64_sysreg;
      const uint16_t key = static_cast<uint16_t>((raw >> 5) & 0xFFFFU);
      const IrTemp val = ctx.ReadRegOrZero(insn.rd, /*is_64=*/true);

      // Fast-path inline IR writes for side-effect-free `CpuState` sysregs
      // (preserving `sp_known_aligned` and continuing the active TB).
      switch (key) {
        case sys::kTpidrEl0:
          b.EmitWriteCpuU64(a64_slot::kTpidrEl0, val);
          return A64TransStatus::CONTINUE;
        case sys::kNzcv:
          b.EmitWriteCpuU64(a64_slot::kNzcv,
                            b.EmitAlu(IrOp::AND, val, b.EmitConst(a64::kPstateNzcvMask)));
          return A64TransStatus::CONTINUE;
        case sys::kTpidrEl1:
          if (ctx.spec.el >= 1U) {
            b.EmitWriteCpuU64(a64_slot::kTpidrEl1, val);
            return A64TransStatus::CONTINUE;
          }
          break;
        case sys::kTpidrroEl0:
          if (ctx.spec.el >= 1U) {
            b.EmitWriteCpuU64(a64_slot::kTpidrroEl0, val);
            return A64TransStatus::CONTINUE;
          }
          break;
        default:
          break;
      }

      const IrTemp args[4] = {
          b.EmitConst(key),
          val,
          b.EmitConst(ctx.insns_so_far),
          ctx.EmitPcAddr(0),
      };
      b.EmitCallHelper(reinterpret_cast<void*>(ctx.helpers.msr), args, 4U, /*has_ret=*/false,
                       CallHelperEffect::CLOBBER_ALL);
      ctx.sp_known_aligned = false;
      return MsrMustEndBlock(key) ? ctx.EmitSerializedExit() : A64TransStatus::CONTINUE;
    }

    case A64Opcode::MSR_IMM: {
      const uint64_t op1 = (raw >> 16) & 7ULL;
      const uint64_t crm = (raw >> 8) & 15ULL;
      const uint64_t op2 = (raw >> 5) & 7ULL;

      // `MSR DAIFSet, #imm` (`op1=3, op2=6`) at EL1 only masks interrupt bits
      // (`PSTATE[9:6] |= imm`), never unmasks pending IRQs, and never needs to
      // exit the Translation Block.
      if (ctx.spec.el >= 1U && op1 == 3U && op2 == 6U) {
        const IrTemp updated = b.EmitAlu(IrOp::OR, b.EmitReadCpuU64(a64_slot::kPstate),
                                         b.EmitConst((crm & 0xFULL) << 6));
        b.EmitWriteCpuU64(a64_slot::kPstate, updated);
        return A64TransStatus::CONTINUE;
      }

      const uint64_t packed = (op1 << 8) | (crm << 4) | op2;
      const IrTemp args[4] = {
          b.EmitConst(packed),
          b.EmitConst(ctx.insns_so_far),
          ctx.EmitPcAddr(0),
          b.EmitConst(0ULL),
      };
      b.EmitCallHelper(reinterpret_cast<void*>(ctx.helpers.msr_pstate_imm), args, 4U,
                       /*has_ret=*/false, CallHelperEffect::CLOBBER_ALL);
      return ctx.EmitSerializedExit();
    }

    case A64Opcode::SYS: {
      const uint16_t key = static_cast<uint16_t>((raw >> 5) & 0xFFFFU);
      const uint8_t op1 = static_cast<uint8_t>((raw >> 16) & 7U);
      const uint8_t crn = static_cast<uint8_t>((raw >> 12) & 15U);
      const uint8_t crm = static_cast<uint8_t>((raw >> 8) & 15U);
      const uint8_t op2 = static_cast<uint8_t>((raw >> 5) & 7U);

      // `DC ZVA` (`op1=3, CRn=7, CRm=4, op2=1`): lower via `CACHE_ZERO_64` fast path!
      if (op1 == 3U && crn == 7U && crm == 4U && op2 == 1U) {
        if (ctx.spec.el == 0U && !ctx.spec.dze) {
          return ctx.EmitIllegal();
        }
        const IrTemp vaddr = ctx.ReadRegOrZero(insn.rd, /*is_64=*/true);
        b.EmitCacheZero64(vaddr);
        return A64TransStatus::CONTINUE;
      }

      const IrTemp val = ctx.ReadRegOrZero(insn.rd, /*is_64=*/true);
      const IrTemp args[4] = {
          b.EmitConst(key),
          val,
          b.EmitConst(ctx.insns_so_far),
          ctx.EmitPcAddr(0),
      };
      b.EmitCallHelper(reinterpret_cast<void*>(ctx.helpers.sys_op), args, 4U, /*has_ret=*/false,
                       CallHelperEffect::CLOBBER_ALL);
      // `TLBI` (`CRn=8`) and `IC` (`CRn=7, CRm=1/5`) synchronize execution.
      if (crn == 8U || (crn == 7U && (crm == 1U || crm == 5U))) {
        return ctx.EmitSerializedExit();
      }
      return A64TransStatus::CONTINUE;
    }

    case A64Opcode::SYSL:
      return ctx.EmitIllegal();

    default:
      return ctx.EmitIllegal();
  }
}

}  // namespace prism
