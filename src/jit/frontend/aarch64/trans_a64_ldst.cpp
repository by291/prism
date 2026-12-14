// =============================================================================
// jit/frontend/aarch64/trans_a64_ldst.cpp — Integer Load/Store, Excl & LSE
// =============================================================================
//
// Lowers AArch64 integer loads/stores, pair ops, ordered acquire/release,
// exclusives (`LDXR`/`STXR`/`LDXP`/`STXP`), and `FEAT_LSE` atomics (`CAS`/
// `CASP`/`LDADD*`/`SWP`):
//   - Enforces `SCTLR_EL1.SA`/`SA0` 16-byte SP alignment (`EC = SP_ALIGN`) when
//     `rn == 31`.
//   - Preserves raw (unstripped) VAs for `FAR_EL1` accuracy under TBI.
//   - Routes strict-alignment (`SCTLR_EL1.A == 1`, `size > 1`), ARMv8.0-A
//     `LDAR`/`STLR` (`size > 1`), and unprivileged `LDTR`/`STTR` through
//     `HelperA64LoadSpecial`/`HelperA64StoreSpecial` so JIT and `IrInterp`
//     match bit-for-bit on intra-page alignment & EL0-permission faults.
//   - Preserves precise pre-mutation abort semantics on pre/post-indexed
//     writeback and `LDP`/`LDPSW` pairs.
// =============================================================================

#include <cstdint>

#include "jit/frontend/aarch64/a64_translator_internal.hpp"

namespace prism {

namespace {

constexpr int64_t SignExtend(uint64_t val, unsigned bits) noexcept {
  const unsigned shift = 64U - bits;
  return static_cast<int64_t>(val << shift) >> shift;
}

struct IntLdStKind {
  bool valid = false;
  bool is_prefetch = false;
  bool is_load = false;
  bool dst_is_64 = true;  // `false` for `LDRB`/`LDRH`/`LDR W`/`LDRSB W`/`LDRSH W`
  MemWidth width = MemWidth::U64;
  uint8_t bytes = 8U;
};

constexpr IntLdStKind DecodeIntLdStKind(uint8_t size, uint8_t opc) noexcept {
  switch (size) {
    case 0U:
      if (opc == 0U)
        return {true, false, false, false, MemWidth::U8, 1U};  // STRB
      if (opc == 1U)
        return {true, false, true, false, MemWidth::U8, 1U};   // LDRB
      if (opc == 2U)
        return {true, false, true, true, MemWidth::I8, 1U};    // LDRSB X
      return {true, false, true, false, MemWidth::I8, 1U};     // LDRSB W
    case 1U:
      if (opc == 0U)
        return {true, false, false, false, MemWidth::U16, 2U};  // STRH
      if (opc == 1U)
        return {true, false, true, false, MemWidth::U16, 2U};   // LDRH
      if (opc == 2U)
        return {true, false, true, true, MemWidth::I16, 2U};    // LDRSH X
      return {true, false, true, false, MemWidth::I16, 2U};     // LDRSH W
    case 2U:
      if (opc == 0U)
        return {true, false, false, false, MemWidth::U32, 4U};  // STR W
      if (opc == 1U)
        return {true, false, true, false, MemWidth::U32, 4U};   // LDR W
      if (opc == 2U)
        return {true, false, true, true, MemWidth::I32, 4U};    // LDRSW X
      return {};
    case 3U:
      if (opc == 0U)
        return {true, false, false, true, MemWidth::U64, 8U};  // STR X
      if (opc == 1U)
        return {true, false, true, true, MemWidth::U64, 8U};   // LDR X
      if (opc == 2U)
        return {true, true, false, false, MemWidth::U8, 1U};   // PRFM (no-op)
      return {};
    default:
      return {};
  }
}

// Emits a single scalar integer load using either fast inline `GUEST_LOAD` or
// `HelperA64LoadSpecial` when unprivileged (`LDTR`) or strict alignment applies.
IrTemp EmitIntLoad(A64TransCtx& ctx, IrTemp addr, MemWidth width, uint8_t bytes, bool unpriv,
                   bool require_aligned) {
  IrBuilder& b = ctx.builder;
  const bool need_special = unpriv || (bytes > 1U && (require_aligned || ctx.spec.align_check));
  if (!need_special) {
    return b.EmitGuestLoad(width, addr);
  }
  const uint64_t flags =
      (unpriv ? 1ULL : 0ULL) | ((require_aligned || ctx.spec.align_check) ? 2ULL : 0ULL);
  const IrTemp args[4] = {
      addr,
      b.EmitConst(PackMemArg(width, ctx.insns_so_far)),
      b.EmitConst(flags),
      b.EmitConst(ctx.pc),
  };
  return b.EmitCallHelper(reinterpret_cast<void*>(ctx.helpers.load_special), args, 4U,
                          /*has_ret=*/true, CallHelperEffect::PRESERVES_GPR);
}

// Emits a single scalar integer store using either fast inline `GUEST_STORE` or
// `HelperA64StoreSpecial` when unprivileged (`STTR`) or strict alignment applies.
void EmitIntStore(A64TransCtx& ctx, IrTemp addr, IrTemp val, MemWidth width, uint8_t bytes,
                  bool unpriv, bool require_aligned) {
  IrBuilder& b = ctx.builder;
  const bool need_special = unpriv || (bytes > 1U && (require_aligned || ctx.spec.align_check));
  if (!need_special) {
    b.EmitGuestStore(width, addr, val);
    return;
  }
  const uint64_t flags =
      (unpriv ? 1ULL : 0ULL) | ((require_aligned || ctx.spec.align_check) ? 2ULL : 0ULL);
  const uint64_t mem_arg_flags = PackMemArg(width, ctx.insns_so_far) | (flags << 32);
  const IrTemp args[4] = {
      addr,
      val,
      b.EmitConst(mem_arg_flags),
      b.EmitConst(ctx.pc),
  };
  b.EmitCallHelper(reinterpret_cast<void*>(ctx.helpers.store_special), args, 4U, /*has_ret=*/false,
                   CallHelperEffect::PRESERVES_GPR);
}

}  // namespace

A64TransStatus TranslateA64LdSt(A64TransCtx& ctx, const DecodedA64Insn& insn) {
  IrBuilder& b = ctx.builder;
  const uint32_t raw = insn.raw;

  switch (insn.opcode) {
    // -------------------------------------------------------------------------
    // Literal integer `LDR` & `PRFM`
    // -------------------------------------------------------------------------
    case A64Opcode::PRFM_LIT:
      return A64TransStatus::CONTINUE;

    case A64Opcode::LDR_LIT_INT: {
      const uint8_t opc = static_cast<uint8_t>((raw >> 30) & 3U);
      const int64_t off = SignExtend((raw >> 5) & 0x7'FFFFULL, 19U) << 2;
      const IrTemp addr = b.EmitConst(ctx.pc + static_cast<uint64_t>(off));

      MemWidth w = MemWidth::U32;
      uint8_t bytes = 4U;
      bool dst64 = false;
      if (opc == 0U) {
        w = MemWidth::U32;
        bytes = 4U;
        dst64 = false;
      } else if (opc == 1U) {
        w = MemWidth::U64;
        bytes = 8U;
        dst64 = true;
      } else if (opc == 2U) {
        w = MemWidth::I32;
        bytes = 4U;
        dst64 = true;
      } else {
        return ctx.EmitIllegal();
      }

      const IrTemp val =
          EmitIntLoad(ctx, addr, w, bytes, /*unpriv=*/false, /*require_aligned=*/false);
      ctx.WriteRegOrZero(insn.rd, val, dst64);
      return A64TransStatus::CONTINUE;
    }

    // -------------------------------------------------------------------------
    // Register load/store — unsigned immediate offset
    // -------------------------------------------------------------------------
    case A64Opcode::LDST_UIMM_INT: {
      const uint8_t size = static_cast<uint8_t>((raw >> 30) & 3U);
      const uint8_t opc = static_cast<uint8_t>((raw >> 22) & 3U);
      const IntLdStKind k = DecodeIntLdStKind(size, opc);
      if (!k.valid) {
        return ctx.EmitIllegal();
      }
      if (k.is_prefetch) {
        return A64TransStatus::CONTINUE;
      }

      const IrTemp base = ctx.ReadRegOrSp(insn.rn, /*is_64=*/true);
      ctx.EmitSpAlignCheckIfNeeded(insn.rn, base);

      const uint64_t imm = static_cast<uint64_t>((raw >> 10) & 0xFFFU) << size;
      const IrTemp addr = (imm == 0ULL) ? base : b.EmitAlu(IrOp::ADD, base, b.EmitConst(imm));

      if (k.is_load) {
        const IrTemp val = EmitIntLoad(ctx, addr, k.width, k.bytes, false, false);
        ctx.WriteRegOrZero(insn.rd, val, k.dst_is_64);
      } else {
        const IrTemp val = ctx.ReadRegRawOrZero(insn.rd);
        EmitIntStore(ctx, addr, val, k.width, k.bytes, false, false);
      }
      return A64TransStatus::CONTINUE;
    }

    // -------------------------------------------------------------------------
    // Register load/store — unscaled / post-idx / unprivileged (`LDTR`/`STTR`) / pre-idx
    // -------------------------------------------------------------------------
    case A64Opcode::LDST_IMM9_INT: {
      const uint8_t size = static_cast<uint8_t>((raw >> 30) & 3U);
      const uint8_t opc = static_cast<uint8_t>((raw >> 22) & 3U);
      const uint8_t mode = static_cast<uint8_t>((raw >> 10) & 3U);
      const IntLdStKind k = DecodeIntLdStKind(size, opc);
      if (!k.valid) {
        return ctx.EmitIllegal();
      }
      if (k.is_prefetch) {
        return A64TransStatus::CONTINUE;
      }

      const int64_t simm9 = SignExtend((raw >> 12) & 0x1FFULL, 9U);
      const bool unpriv = (mode == 2U);
      const bool post_idx = (mode == 1U);
      const bool pre_idx = (mode == 3U);
      const bool writeback = post_idx || pre_idx;

      const IrTemp base = ctx.ReadRegOrSp(insn.rn, /*is_64=*/true);
      ctx.EmitSpAlignCheckIfNeeded(insn.rn, base);

      const IrTemp updated =
          (simm9 == 0) ? base
                       : b.EmitAlu(IrOp::ADD, base, b.EmitConst(static_cast<uint64_t>(simm9)));
      const IrTemp addr = post_idx ? base : updated;

      const bool preserves_sp = (insn.rn == 31U) && ((simm9 & 0xF) == 0);
      if (k.is_load) {
        const IrTemp val = EmitIntLoad(ctx, addr, k.width, k.bytes, unpriv, false);
        if (writeback) {
          ctx.WriteRegOrSp(insn.rn, updated, /*is_64=*/true, preserves_sp);
        }
        ctx.WriteRegOrZero(insn.rd, val, k.dst_is_64);
      } else {
        const IrTemp val = ctx.ReadRegRawOrZero(insn.rd);
        EmitIntStore(ctx, addr, val, k.width, k.bytes, unpriv, false);
        if (writeback) {
          ctx.WriteRegOrSp(insn.rn, updated, /*is_64=*/true, preserves_sp);
        }
      }
      return A64TransStatus::CONTINUE;
    }

    // -------------------------------------------------------------------------
    // Register load/store — register offset
    // -------------------------------------------------------------------------
    case A64Opcode::LDST_ROFF_INT: {
      const uint8_t size = static_cast<uint8_t>((raw >> 30) & 3U);
      const uint8_t opc = static_cast<uint8_t>((raw >> 22) & 3U);
      const uint8_t option = static_cast<uint8_t>((raw >> 13) & 7U);
      const bool s_bit = ((raw >> 12) & 1U) != 0U;
      const IntLdStKind k = DecodeIntLdStKind(size, opc);
      if (!k.valid || (option != 2U && option != 3U && option != 6U && option != 7U)) {
        return ctx.EmitIllegal();
      }
      if (k.is_prefetch) {
        return A64TransStatus::CONTINUE;
      }

      const IrTemp base = ctx.ReadRegOrSp(insn.rn, /*is_64=*/true);
      ctx.EmitSpAlignCheckIfNeeded(insn.rn, base);

      IrTemp idx = ctx.ReadRegOrZero(insn.rm, /*is_64=*/true);
      if (option == 2U) {
        idx = b.EmitAlu(IrOp::ZEXT32, idx);
      } else if (option == 6U) {
        idx = b.EmitAlu(IrOp::SEXT32, idx);
      }
      if (s_bit && size > 0U) {
        idx = b.EmitAlu(IrOp::SHL, idx, b.EmitConst(size));
      }
      const IrTemp addr = b.EmitAlu(IrOp::ADD, base, idx);

      if (k.is_load) {
        const IrTemp val = EmitIntLoad(ctx, addr, k.width, k.bytes, false, false);
        ctx.WriteRegOrZero(insn.rd, val, k.dst_is_64);
      } else {
        const IrTemp val = ctx.ReadRegRawOrZero(insn.rd);
        EmitIntStore(ctx, addr, val, k.width, k.bytes, false, false);
      }
      return A64TransStatus::CONTINUE;
    }

    // -------------------------------------------------------------------------
    // Load/Store Pair (`LDP`/`STP`/`LDNP`/`STNP`/`LDPSW`)
    // -------------------------------------------------------------------------
    case A64Opcode::LDST_PAIR_INT: {
      const uint8_t opc = static_cast<uint8_t>((raw >> 30) & 3U);
      const uint8_t mode = static_cast<uint8_t>((raw >> 23) & 3U);
      const bool is_load = ((raw >> 22) & 1U) != 0U;
      if (opc == 3U || (opc == 1U && !is_load)) {
        return ctx.EmitIllegal();
      }

      const bool is_64_elem = (opc == 2U);
      const bool is_ldpsw = (opc == 1U);
      const uint8_t scale = is_64_elem ? 3U : 2U;
      const uint8_t bytes = is_64_elem ? 8U : 4U;
      const MemWidth width =
          is_64_elem ? MemWidth::U64 : (is_ldpsw ? MemWidth::I32 : MemWidth::U32);
      const bool dst_is_64 = is_64_elem || is_ldpsw;

      const int64_t off = SignExtend((raw >> 15) & 0x7FULL, 7U) << scale;
      const bool post_idx = (mode == 1U);
      const bool pre_idx = (mode == 3U);
      const bool writeback = post_idx || pre_idx;

      const IrTemp base = ctx.ReadRegOrSp(insn.rn, /*is_64=*/true);
      ctx.EmitSpAlignCheckIfNeeded(insn.rn, base);

      const IrTemp updated =
          (off == 0) ? base : b.EmitAlu(IrOp::ADD, base, b.EmitConst(static_cast<uint64_t>(off)));
      const IrTemp addr1 = post_idx ? base : updated;
      const IrTemp addr2 = b.EmitAlu(IrOp::ADD, addr1, b.EmitConst(bytes));

      const bool preserves_sp = (insn.rn == 31U) && ((off & 0xF) == 0);
      if (is_load) {
        // Perform both loads BEFORE mutating `Rt`, `Rt2`, or `Rn` so a fault on
        // the second element leaves all guest registers untouched!
        const IrTemp v1 = EmitIntLoad(ctx, addr1, width, bytes, false, false);
        const IrTemp v2 = EmitIntLoad(ctx, addr2, width, bytes, false, false);
        if (writeback) {
          ctx.WriteRegOrSp(insn.rn, updated, /*is_64=*/true, preserves_sp);
        }
        ctx.WriteRegOrZero(insn.rd, v1, dst_is_64);
        ctx.WriteRegOrZero(insn.ra, v2, dst_is_64);
      } else {
        const IrTemp v1 = ctx.ReadRegRawOrZero(insn.rd);
        const IrTemp v2 = ctx.ReadRegRawOrZero(insn.ra);
        EmitIntStore(ctx, addr1, v1, width, bytes, false, false);
        EmitIntStore(ctx, addr2, v2, width, bytes, false, false);
        if (writeback) {
          ctx.WriteRegOrSp(insn.rn, updated, /*is_64=*/true, preserves_sp);
        }
      }
      return A64TransStatus::CONTINUE;
    }

    // -------------------------------------------------------------------------
    // Ordered Load-Acquire / Store-Release (`LDAR`/`STLR`, mandatory alignment!)
    // -------------------------------------------------------------------------
    case A64Opcode::LDAR:
    case A64Opcode::STLR: {
      const uint8_t size = static_cast<uint8_t>((raw >> 30) & 3U);
      const uint8_t bytes = static_cast<uint8_t>(1U << size);
      static constexpr MemWidth kWidths[4] = {MemWidth::U8, MemWidth::U16, MemWidth::U32,
                                              MemWidth::U64};
      const MemWidth width = kWidths[size];
      const bool is_64 = (size == 3U);

      const IrTemp addr = ctx.ReadRegOrSp(insn.rn, /*is_64=*/true);
      ctx.EmitSpAlignCheckIfNeeded(insn.rn, addr);

      if (insn.opcode == A64Opcode::LDAR) {
        const IrTemp val = EmitIntLoad(ctx, addr, width, bytes, /*unpriv=*/false,
                                       /*require_aligned=*/true);
        b.EmitFence();
        ctx.WriteRegOrZero(insn.rd, val, is_64);
      } else {
        const IrTemp val = ctx.ReadRegOrZero(insn.rd, is_64);
        b.EmitFence();
        EmitIntStore(ctx, addr, val, width, bytes, /*unpriv=*/false, /*require_aligned=*/true);
      }
      return A64TransStatus::CONTINUE;
    }

    // -------------------------------------------------------------------------
    // Exclusive Loads / Stores (`LDXR`/`LDAXR`/`STXR`/`STLXR`/`LDXP`/`STXP`)
    // -------------------------------------------------------------------------
    case A64Opcode::LDXR:
    case A64Opcode::LDXP: {
      const bool is_pair = (insn.opcode == A64Opcode::LDXP);
      const uint8_t sz_field = static_cast<uint8_t>((raw >> 30) & 3U);
      const uint8_t bytes =
          is_pair ? ((sz_field == 3U) ? 16U : 8U) : static_cast<uint8_t>(1U << sz_field);

      const IrTemp addr = ctx.ReadRegOrSp(insn.rn, /*is_64=*/true);
      ctx.EmitSpAlignCheckIfNeeded(insn.rn, addr);

      const uint64_t packed =
          static_cast<uint64_t>(insn.rd) | (static_cast<uint64_t>(insn.ra) << 5) |
          (static_cast<uint64_t>(bytes) << 10) | (is_pair ? (1ULL << 15) : 0ULL) |
          (static_cast<uint64_t>(ctx.insns_so_far) << 16);
      const IrTemp args[4] = {addr, b.EmitConst(packed), b.EmitConst(ctx.pc), b.EmitConst(0ULL)};
      b.EmitCallHelper(reinterpret_cast<void*>(ctx.helpers.load_excl), args, 4U, /*has_ret=*/false,
                       CallHelperEffect::CLOBBER_ALL);
      return A64TransStatus::CONTINUE;
    }

    case A64Opcode::STXR:
    case A64Opcode::STXP: {
      const bool is_pair = (insn.opcode == A64Opcode::STXP);
      const uint8_t sz_field = static_cast<uint8_t>((raw >> 30) & 3U);
      const uint8_t bytes =
          is_pair ? ((sz_field == 3U) ? 16U : 8U) : static_cast<uint8_t>(1U << sz_field);

      const IrTemp addr = ctx.ReadRegOrSp(insn.rn, /*is_64=*/true);
      ctx.EmitSpAlignCheckIfNeeded(insn.rn, addr);

      const uint64_t packed =
          static_cast<uint64_t>(insn.rd) | (static_cast<uint64_t>(insn.ra) << 5) |
          (static_cast<uint64_t>(insn.rm) << 10) | (static_cast<uint64_t>(bytes) << 15) |
          (is_pair ? (1ULL << 20) : 0ULL) | (static_cast<uint64_t>(ctx.insns_so_far) << 21);
      const IrTemp args[4] = {addr, b.EmitConst(packed), b.EmitConst(ctx.pc), b.EmitConst(0ULL)};
      b.EmitCallHelper(reinterpret_cast<void*>(ctx.helpers.store_excl), args, 4U, /*has_ret=*/false,
                       CallHelperEffect::CLOBBER_ALL);
      return A64TransStatus::CONTINUE;
    }

    // -------------------------------------------------------------------------
    // `FEAT_LSE` Atomics (`CAS`, `CASP`, `SWP`, `LDADD`..`LDUMIN`)
    // -------------------------------------------------------------------------
    case A64Opcode::CAS:
    case A64Opcode::CASP:
    case A64Opcode::LSE_LDOP: {
      if (insn.opcode == A64Opcode::CASP && ((insn.rm & 1U) != 0U || (insn.rd & 1U) != 0U)) {
        return ctx.EmitIllegal();
      }
      if (insn.opcode == A64Opcode::LSE_LDOP && ((raw >> 15) & 1U) != 0U &&
          ((raw >> 12) & 7U) != 0U) {
        // Only `opc == 0b000` is valid when `bit 15 == 1` (`SWP`); others are reserved.
        return ctx.EmitIllegal();
      }

      const IrTemp addr = ctx.ReadRegOrSp(insn.rn, /*is_64=*/true);
      ctx.EmitSpAlignCheckIfNeeded(insn.rn, addr);

      const IrTemp args[4] = {addr, b.EmitConst(raw), b.EmitConst(ctx.pc),
                              b.EmitConst(ctx.insns_so_far)};
      b.EmitCallHelper(reinterpret_cast<void*>(ctx.helpers.lse_atomic), args, 4U, /*has_ret=*/false,
                       CallHelperEffect::CLOBBER_ALL);
      return A64TransStatus::CONTINUE;
    }

    default:
      return ctx.EmitIllegal();
  }
}

}  // namespace prism
