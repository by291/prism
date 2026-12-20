#pragma once

// =============================================================================
// jit/frontend/x86_64/x86_translator_internal.hpp — Shared x86_64 Context
// =============================================================================
//
// Shared per-TB lowering context and architectural helper primitives consumed
// across the modular x86_64 translation units (`x86_translator.cpp`,
// `trans_x86_alu.cpp`, and subsequent control/string/system translators).
//
// Key invariants:
//   - All `CALL_HELPER` sites that mutate `CpuState` use
//     `CallHelperEffect::CLOBBER_ALL` so `IrOptimizer` never forwards stale
//     slot values across the helper call. Pure read-only flag helpers
//     (`compute_rflags`, `eval_cond`) use `CallHelperEffect::PRESERVES_GPR`
//     (they flush dirty state before the call and never modify `CpuState`).
//   - Live lazy-CC SSA temps stay in `X86TransCtx` until `FlushLazyCc()` is
//     called before any potentially faulting memory op, forward branch,
//     flag-reading/mutating helper call, or TB exit. `FlushLazyCc()` emits
//     only the exact `kCc*` operand slots read by `ComputeX86CcFlags`.
//   - `SS`-default (`RSP`/`RBP` base without non-`SS` override, or `PUSH`/`POP`)
//     accesses pass `kX86MemFlagSsSeg` via `IrBuilder::EmitGuestLoad`/`Store`
//     `mem_flags`. Because `SoftTlb` only ever caches canonical 4 KiB pages
//     and cross-page accesses take the slow path before probing `SoftTlb`,
//     every non-canonical or hole-crossing `SS` access deterministically traps
//     `#SS(0)` in `HelperX86LoadSlow`/`HelperX86StoreSlow` with zero inline
//     canonical-check overhead on canonical stack traffic.
// =============================================================================

#include <cstdint>

#include "core/arch/x86_64/x86_defs.hpp"
#include "core/arch/x86_64/x86_runtime_helpers.hpp"
#include "core/types.hpp"
#include "jit/frontend/x86_64/x86_decoder.hpp"
#include "jit/frontend/x86_64/x86_flag_liveness.hpp"
#include "jit/ir/ir_builder.hpp"

namespace prism {

// Architectural RFLAGS bits preserved during materialization (matches `x86_flags.cpp`).
inline constexpr uint64_t kX86RflagsValidMask =
    kX86RflagsArithMask | kX86RflagsReserved1 | kX86RflagsTf | kX86RflagsIf | kX86RflagsDf |
    kX86RflagsIoplMask | kX86RflagsNt | kX86RflagsRf | kX86RflagsVm | kX86RflagsAc | kX86RflagsId;

// Maps a byte width (`1`, `2`, `4`, or `8`) onto the corresponding `X86CcOp`
// starting from the 8-bit base enumerator (`ADD8`, `SUB8`, `LOGIC8`, `INC8`,
// `DEC8`, `SHL8`, `SHR8`, `SAR8`).
constexpr X86CcOp SelectX86CcOp(X86CcOp base8, uint8_t size) noexcept {
  const uint8_t offset = (size == 1U) ? 0U : (size == 2U) ? 1U : (size == 4U) ? 2U : 3U;
  return static_cast<X86CcOp>(static_cast<uint8_t>(base8) + offset);
}

// Result of attempting to fuse an x86 condition code (`0..15`) directly onto
// live lazy-CC SSA operands without emitting `HelperX86EvalCond`.
struct X86FusedCond {
  bool fused = false;
  CondCode cond = CondCode::EQ;
  IrTemp lhs = kInvalidTemp;
  IrTemp rhs = kInvalidTemp;
};

// Mutable per-TB lowering context passed to each `TranslateX86*` module.
struct X86TransCtx {
  IrBuilder& builder;
  const X86HelperTable& helpers;
  X86TbSpecFlags spec{};
  Addr pc = 0ULL;
  Addr next_rip = 0ULL;
  uint16_t insns_so_far = 0U;
  bool block_ended = false;
  // Set by `STI` to inhibit maskable IRQ delivery until after the immediately
  // following instruction completes (Intel SDM Vol. 2B `STI` interrupt shadow,
  // relied upon by Linux `native_safe_halt()`'s `sti; hlt` sequence).
  bool sti_shadow_pending = false;

  // Live lazy condition-code state kept strictly in translation-time SSA temps
  // so overwritten intermediate ALU flags never emit `WRITE_CPU_U64`.
  bool cc_dirty = false;
  X86CcOp live_cc_op = X86CcOp::EFLAGS;
  IrTemp live_cc_dst = kInvalidTemp;
  IrTemp live_cc_src = kInvalidTemp;
  IrTemp live_cc_src2 = kInvalidTemp;
  // 6-bit mask (`X86FlagMask`) of arithmetic flags live immediately after the
  // current instruction. Defaults to `kAllArith` (`0x3F`) for standalone callers.
  uint8_t live_flags_after = X86FlagMask::kAllArith;

  // ---------------------------------------------------------------------------
  // Width masking & sign/zero extension helpers
  // ---------------------------------------------------------------------------

  IrTemp MaskToWidth(IrTemp val, uint8_t size) const {
    switch (size) {
      case 1U:
        return builder.EmitAlu(IrOp::AND, val, builder.EmitConst(0xFFULL));
      case 2U:
        return builder.EmitAlu(IrOp::ZEXT16, val);
      case 4U:
        return builder.EmitAlu(IrOp::ZEXT32, val);
      default:
        return val;
    }
  }

  IrTemp SextFromWidth(IrTemp val, uint8_t size) const {
    switch (size) {
      case 1U:
        return builder.EmitAlu(IrOp::SEXT8, val);
      case 2U:
        return builder.EmitAlu(IrOp::SEXT16, val);
      case 4U:
        return builder.EmitAlu(IrOp::SEXT32, val);
      default:
        return val;
    }
  }

  // Branchless select returning `when_nz` if `cond != 0`, else `when_z`.
  IrTemp SelectNonZero(IrTemp cond, IrTemp when_nz, IrTemp when_z) const {
    const IrTemp nz_part = builder.EmitAlu(IrOp::CZERO_EQZ, when_nz, cond);
    const IrTemp z_part = builder.EmitAlu(IrOp::CZERO_NEZ, when_z, cond);
    return builder.EmitAlu(IrOp::OR, nz_part, z_part);
  }

  // ---------------------------------------------------------------------------
  // Partial-register & REX 8-bit GPR helpers
  // ---------------------------------------------------------------------------

  // True iff `(reg, size, has_rex)` denotes legacy high-byte `AH/CH/DH/BH`.
  static constexpr bool IsHighByteReg(uint8_t reg, uint8_t size, bool has_rex) noexcept {
    return !has_rex && size == 1U && reg >= 4U && reg <= 7U;
  }

  // Reads a GPR of width `size` (`1/2/4/8`), zero-extended into 64 bits.
  // Extracts bits `[15:8]` of `RAX..RBX` for `AH/CH/DH/BH` when `!has_rex`.
  IrTemp ReadGpr(uint8_t reg, uint8_t size, bool has_rex = true) const {
    if (IsHighByteReg(reg, size, has_rex)) {
      const IrTemp raw = builder.EmitReadGpr(static_cast<uint8_t>(reg - 4U));
      const IrTemp shifted = builder.EmitAlu(IrOp::SHR_U, raw, builder.EmitConst(8ULL));
      return builder.EmitAlu(IrOp::AND, shifted, builder.EmitConst(0xFFULL));
    }
    const IrTemp raw = builder.EmitReadGpr(reg);
    return MaskToWidth(raw, size);
  }

  // Writes `val` into a GPR of width `size` (`1/2/4/8`):
  //   - `size == 1/2`: preserves upper bits (inserting `[15:8]` for `AH..BH`).
  //   - `size == 4`:   zero-extends bits `[63:32]` to 0.
  //   - `size == 8`:   replaces the full 64-bit register.
  void WriteGpr(uint8_t reg, IrTemp val, uint8_t size, bool has_rex = true) const {
    if (IsHighByteReg(reg, size, has_rex)) {
      const uint8_t base_reg = static_cast<uint8_t>(reg - 4U);
      const IrTemp old = builder.EmitReadGpr(base_reg);
      const IrTemp cleared = builder.EmitAlu(IrOp::AND, old, builder.EmitConst(~0xFF00ULL));
      const IrTemp byte_val = builder.EmitAlu(IrOp::AND, val, builder.EmitConst(0xFFULL));
      const IrTemp inserted = builder.EmitAlu(IrOp::SHL, byte_val, builder.EmitConst(8ULL));
      builder.EmitWriteGpr(base_reg, builder.EmitAlu(IrOp::OR, cleared, inserted));
      return;
    }

    switch (size) {
      case 1U: {
        const IrTemp old = builder.EmitReadGpr(reg);
        const IrTemp cleared = builder.EmitAlu(IrOp::AND, old, builder.EmitConst(~0xFFULL));
        const IrTemp byte_val = builder.EmitAlu(IrOp::AND, val, builder.EmitConst(0xFFULL));
        builder.EmitWriteGpr(reg, builder.EmitAlu(IrOp::OR, cleared, byte_val));
        break;
      }
      case 2U: {
        const IrTemp old = builder.EmitReadGpr(reg);
        const IrTemp cleared = builder.EmitAlu(IrOp::AND, old, builder.EmitConst(~0xFFFFULL));
        const IrTemp word_val = builder.EmitAlu(IrOp::ZEXT16, val);
        builder.EmitWriteGpr(reg, builder.EmitAlu(IrOp::OR, cleared, word_val));
        break;
      }
      case 4U:
        builder.EmitWriteGpr(reg, builder.EmitAlu(IrOp::ZEXT32, val));
        break;
      default:
        builder.EmitWriteGpr(reg, val);
        break;
    }
  }

  // ---------------------------------------------------------------------------
  // PC / trap / exit helpers
  // ---------------------------------------------------------------------------

  // Returns `pc + offset`, anchored on `READ_PC_PAGE_BASE` when `spec.pcrel`.
  IrTemp EmitPcAddr(int64_t offset = 0) const {
    if (!spec.pcrel) {
      return builder.EmitConst(pc + static_cast<uint64_t>(offset));
    }
    const IrTemp base = builder.EmitReadPcPageBase();
    const int64_t delta = static_cast<int64_t>(pc & kPageMask) + offset;
    if (delta == 0) {
      return base;
    }
    return builder.EmitAlu(IrOp::ADD, base, builder.EmitConst(static_cast<uint64_t>(delta)));
  }

  // Flushes live lazy CC, invokes `HelperX86Trap`, emits `EXIT_TRAP`, and marks
  // `block_ended = true`.
  void EmitTrap(uint64_t trap_code, uint64_t tval = 0ULL) {
    FlushLazyCc();
    const IrTemp args[4] = {
        builder.EmitConst(trap_code),
        builder.EmitConst(tval),
        builder.EmitConst(insns_so_far),
        EmitPcAddr(0),
    };
    builder.EmitCallHelper(reinterpret_cast<void*>(helpers.trap), args, 4U, /*has_ret=*/false,
                           CallHelperEffect::CLOBBER_ALL);
    builder.EmitExitTrap(insns_so_far);
    block_ended = true;
  }

  void EmitUd() { EmitTrap(PackX86TrapCode(static_cast<uint8_t>(X86Exception::UD), false, 0U)); }

  // ---------------------------------------------------------------------------
  // XMM Register Helpers (`fpr[0..15]` = low 64b, `vreg_hi[0..15]` = high 64b)
  // ---------------------------------------------------------------------------

  IrTemp ReadXmmLo(uint8_t xmm) const {
    return builder.EmitReadFpr(static_cast<RegIdx>(xmm & 15U));
  }

  IrTemp ReadXmmHi(uint8_t xmm) const {
    return builder.EmitReadVregHi(static_cast<RegIdx>(xmm & 15U));
  }

  void WriteXmmLo(uint8_t xmm, IrTemp val) const {
    builder.EmitWriteFpr(static_cast<RegIdx>(xmm & 15U), val);
  }

  void WriteXmmHi(uint8_t xmm, IrTemp val) const {
    builder.EmitWriteVregHi(static_cast<RegIdx>(xmm & 15U), val);
  }

  // ---------------------------------------------------------------------------
  // Lazy Condition-Code Tracking, Materialization & Fusion
  // ---------------------------------------------------------------------------

  void ResetLazyCc() noexcept { InvalidateLazyCc(); }

  void SetLazyCc(X86CcOp op, IrTemp dst, IrTemp src, IrTemp src2) noexcept {
    live_cc_op = op;
    live_cc_dst = dst;
    live_cc_src = src;
    live_cc_src2 = src2;
    cc_dirty = true;
  }

  // Commits dirty translate-time lazy-CC temps to `CpuState::arch_u64[kCc*]`,
  // writing only the exact operand slots read by `ComputeX86CcFlags`:
  //   - `LOGIC8..64`:             `kCcOp`, `kCcDst` (2 stores)
  //   - `ADD8..64`, `SUB8..64`:   `kCcOp`, `kCcDst`, `kCcSrc` (3 stores)
  //   - `INC8..64`, `DEC8..64`:   `kCcOp`, `kCcDst`, `kCcSrc2` (3 stores)
  //   - `SHL`/`SHR`/`SAR`/`ADC`/`SBB` (and others): all 4 slots (`kCcOp..kCcSrc2`)
  // Does not clear `live_cc_*` so subsequent straight-line ops (e.g., `Jcc`
  // after a non-flag-clobbering load) can still fuse against the SSA temps.
  void FlushLazyCc() {
    if (!cc_dirty) {
      return;
    }
    builder.EmitWriteCpuU64(x86_slot::kCcOp, builder.EmitConst(static_cast<uint64_t>(live_cc_op)));
    builder.EmitWriteCpuU64(x86_slot::kCcDst, live_cc_dst);
    if (live_cc_op >= X86CcOp::LOGIC8 && live_cc_op <= X86CcOp::LOGIC64) {
      // `ComputeLogicFlags` inspects only `dst`.
    } else if ((live_cc_op >= X86CcOp::ADD8 && live_cc_op <= X86CcOp::ADD64) ||
               (live_cc_op >= X86CcOp::SUB8 && live_cc_op <= X86CcOp::SUB64)) {
      builder.EmitWriteCpuU64(x86_slot::kCcSrc, live_cc_src);
    } else if (live_cc_op >= X86CcOp::INC8 && live_cc_op <= X86CcOp::DEC64) {
      builder.EmitWriteCpuU64(x86_slot::kCcSrc2, live_cc_src2);
    } else {
      builder.EmitWriteCpuU64(x86_slot::kCcSrc, live_cc_src);
      builder.EmitWriteCpuU64(x86_slot::kCcSrc2, live_cc_src2);
    }
    cc_dirty = false;
  }

  // Clears both dirty state and live SSA fusion knowledge after any operation
  // that mutates `kCc*` or `kRflags` outside `SetLazyCc`, or across a merge.
  void InvalidateLazyCc() noexcept {
    cc_dirty = false;
    live_cc_op = X86CcOp::EFLAGS;
    live_cc_dst = kInvalidTemp;
    live_cc_src = kInvalidTemp;
    live_cc_src2 = kInvalidTemp;
  }

  // Materializes all live/pending lazy arithmetic flags into `x86_slot::kRflags`,
  // resets `x86_slot::kCcOp = EFLAGS`, invalidates `live_cc_*`, and returns the
  // materialized `RFLAGS` temp. Fully branchless for strict SSA dominance.
  IrTemp EmitMaterializeRflags() {
    FlushLazyCc();
    const IrTemp cur_rflags = builder.EmitReadCpuU64(x86_slot::kRflags);
    IrTemp rflags = kInvalidTemp;

    if (live_cc_op != X86CcOp::EFLAGS) {
      const IrTemp args[4] = {
          builder.EmitConst(static_cast<uint64_t>(live_cc_op)),
          live_cc_dst,
          live_cc_src,
          live_cc_src2,
      };
      const IrTemp cc_bits =
          builder.EmitCallHelper(reinterpret_cast<void*>(helpers.compute_rflags), args, 4U,
                                 /*has_ret=*/true, CallHelperEffect::PRESERVES_GPR);
      const IrTemp sys_bits =
          builder.EmitAlu(IrOp::AND, cur_rflags, builder.EmitConst(~kX86RflagsArithMask));
      rflags = builder.EmitAlu(IrOp::OR, sys_bits, cc_bits);
    } else {
      // Unknown runtime lazy-CC state (e.g., entry from prior TB or atomic helper).
      const IrTemp cur_op = builder.EmitReadCpuU64(x86_slot::kCcOp);
      const IrTemp cur_dst = builder.EmitReadCpuU64(x86_slot::kCcDst);
      const IrTemp cur_src = builder.EmitReadCpuU64(x86_slot::kCcSrc);
      const IrTemp cur_src2 = builder.EmitReadCpuU64(x86_slot::kCcSrc2);
      const IrTemp args[4] = {cur_op, cur_dst, cur_src, cur_src2};
      const IrTemp cc_bits =
          builder.EmitCallHelper(reinterpret_cast<void*>(helpers.compute_rflags), args, 4U,
                                 /*has_ret=*/true, CallHelperEffect::PRESERVES_GPR);
      const IrTemp sys_bits =
          builder.EmitAlu(IrOp::AND, cur_rflags, builder.EmitConst(~kX86RflagsArithMask));
      const IrTemp merged = builder.EmitAlu(IrOp::OR, sys_bits, cc_bits);
      rflags = SelectNonZero(cur_op, merged, cur_rflags);
    }

    rflags = builder.EmitAlu(IrOp::AND, rflags, builder.EmitConst(kX86RflagsValidMask));
    rflags = builder.EmitAlu(IrOp::OR, rflags, builder.EmitConst(kX86RflagsReserved1));
    builder.EmitWriteCpuU64(x86_slot::kRflags, rflags);
    builder.EmitWriteCpuU64(x86_slot::kCcOp, builder.EmitConst(0ULL));
    InvalidateLazyCc();
    return rflags;
  }

  // Returns an SSA temp strictly in `{0, 1}` holding the current `CF` flag.
  // Fuses inline for `ADD`/`SUB`/`LOGIC`/`INC`/`DEC`; falls back to
  // `HelperX86EvalCond(cc = 2)` with `PRESERVES_GPR` for other lazy ops.
  IrTemp EmitReadCf() {
    auto op_width = [](X86CcOp op, X86CcOp base8) -> uint8_t {
      const uint8_t diff = static_cast<uint8_t>(op) - static_cast<uint8_t>(base8);
      return static_cast<uint8_t>(1U << diff);
    };

    if (live_cc_op >= X86CcOp::LOGIC8 && live_cc_op <= X86CcOp::LOGIC64) {
      return builder.EmitConst(0ULL);
    }
    if (live_cc_op >= X86CcOp::INC8 && live_cc_op <= X86CcOp::DEC64) {
      return builder.EmitAlu(IrOp::AND, live_cc_src2, builder.EmitConst(kX86RflagsCf));
    }
    if (live_cc_op >= X86CcOp::ADD8 && live_cc_op <= X86CcOp::ADD64) {
      const uint8_t sz = op_width(live_cc_op, X86CcOp::ADD8);
      return builder.EmitSetCond(CondCode::LT_U, MaskToWidth(live_cc_dst, sz),
                                 MaskToWidth(live_cc_src, sz));
    }
    if (live_cc_op >= X86CcOp::SUB8 && live_cc_op <= X86CcOp::SUB64) {
      const uint8_t sz = op_width(live_cc_op, X86CcOp::SUB8);
      return builder.EmitSetCond(CondCode::LT_U, MaskToWidth(live_cc_src, sz),
                                 MaskToWidth(live_cc_src2, sz));
    }

    FlushLazyCc();
    const IrTemp cc_arg = builder.EmitConst(2ULL);  // `B` / `C` (`CF == 1`).
    return builder.EmitCallHelper(reinterpret_cast<void*>(helpers.eval_cond), &cc_arg, 1U,
                                  /*has_ret=*/true, CallHelperEffect::PRESERVES_GPR);
  }

  // Attempts to fuse x86 condition code `cc` (`0..15`) onto live lazy-CC SSA
  // temps (`SUB`/`CMP`, `LOGIC`/`TEST`, `ADD`, `INC`/`DEC`, `SHL`/`SHR`/`SAR`)
  // without emitting any helper call. Leaves `builder` untouched when returning
  // `false`.
  bool TryFuseCond(uint8_t cc_raw, X86FusedCond& out) const {
    const uint8_t cc = static_cast<uint8_t>(cc_raw & 0x0FU);
    if (live_cc_op >= X86CcOp::SUB8 && live_cc_op <= X86CcOp::SUB64) {
      const uint8_t sz = static_cast<uint8_t>(
          1U << (static_cast<uint8_t>(live_cc_op) - static_cast<uint8_t>(X86CcOp::SUB8)));
      switch (cc) {
        case 0x0U:  // O: sign_bit((a ^ b) & (a ^ dst)) == 1
        case 0x1U:  // NO: sign_bit((a ^ b) & (a ^ dst)) == 0
        {
          const IrTemp ovf_raw =
              builder.EmitAlu(IrOp::AND, builder.EmitAlu(IrOp::XOR, live_cc_src, live_cc_src2),
                              builder.EmitAlu(IrOp::XOR, live_cc_src, live_cc_dst));
          out = {true, (cc == 0x0U) ? CondCode::LT : CondCode::GE, SextFromWidth(ovf_raw, sz),
                 builder.EmitConst(0ULL)};
          return true;
        }
        case 0x2U:  // B: a <_u b
          out = {true, CondCode::LT_U, MaskToWidth(live_cc_src, sz), MaskToWidth(live_cc_src2, sz)};
          return true;
        case 0x3U:  // AE: a >=_u b
          out = {true, CondCode::GE_U, MaskToWidth(live_cc_src, sz), MaskToWidth(live_cc_src2, sz)};
          return true;
        case 0x4U:  // E: a == b
          out = {true, CondCode::EQ, MaskToWidth(live_cc_src, sz), MaskToWidth(live_cc_src2, sz)};
          return true;
        case 0x5U:  // NE: a != b
          out = {true, CondCode::NE, MaskToWidth(live_cc_src, sz), MaskToWidth(live_cc_src2, sz)};
          return true;
        case 0x6U:  // BE: a <=_u b  <=>  b >=_u a
          out = {true, CondCode::GE_U, MaskToWidth(live_cc_src2, sz), MaskToWidth(live_cc_src, sz)};
          return true;
        case 0x7U:  // A: a >_u b  <=>  b <_u a
          out = {true, CondCode::LT_U, MaskToWidth(live_cc_src2, sz), MaskToWidth(live_cc_src, sz)};
          return true;
        case 0x8U:  // S: sext(dst) < 0
          out = {true, CondCode::LT, SextFromWidth(live_cc_dst, sz), builder.EmitConst(0ULL)};
          return true;
        case 0x9U:  // NS: sext(dst) >= 0
          out = {true, CondCode::GE, SextFromWidth(live_cc_dst, sz), builder.EmitConst(0ULL)};
          return true;
        case 0xCU:  // L: sext(a) <_s sext(b)
          out = {true, CondCode::LT, SextFromWidth(live_cc_src, sz),
                 SextFromWidth(live_cc_src2, sz)};
          return true;
        case 0xDU:  // GE: sext(a) >=_s sext(b)
          out = {true, CondCode::GE, SextFromWidth(live_cc_src, sz),
                 SextFromWidth(live_cc_src2, sz)};
          return true;
        case 0xEU:  // LE: sext(a) <=_s sext(b)  <=>  sext(b) >=_s sext(a)
          out = {true, CondCode::GE, SextFromWidth(live_cc_src2, sz),
                 SextFromWidth(live_cc_src, sz)};
          return true;
        case 0xFU:  // G: sext(a) >_s sext(b)  <=>  sext(b) <_s sext(a)
          out = {true, CondCode::LT, SextFromWidth(live_cc_src2, sz),
                 SextFromWidth(live_cc_src, sz)};
          return true;
        default:
          return false;
      }
    }

    if (live_cc_op >= X86CcOp::LOGIC8 && live_cc_op <= X86CcOp::LOGIC64) {
      const uint8_t sz = static_cast<uint8_t>(
          1U << (static_cast<uint8_t>(live_cc_op) - static_cast<uint8_t>(X86CcOp::LOGIC8)));
      switch (cc) {
        case 0x0U:  // O: always false (OF == 0)
        case 0x2U:  // B: always false (CF == 0)
          out = {true, CondCode::EQ, builder.EmitConst(0ULL), builder.EmitConst(1ULL)};
          return true;
        case 0x1U:  // NO: always true (OF == 0)
        case 0x3U:  // AE: always true (CF == 0)
          out = {true, CondCode::EQ, builder.EmitConst(0ULL), builder.EmitConst(0ULL)};
          return true;
        case 0x4U:  // E: dst == 0
        case 0x6U:  // BE: CF(0) || ZF  <=>  dst == 0
          out = {true, CondCode::EQ, MaskToWidth(live_cc_dst, sz), builder.EmitConst(0ULL)};
          return true;
        case 0x5U:  // NE: dst != 0
        case 0x7U:  // A: !CF(1) && !ZF  <=>  dst != 0
          out = {true, CondCode::NE, MaskToWidth(live_cc_dst, sz), builder.EmitConst(0ULL)};
          return true;
        case 0x8U:  // S: sext(dst) < 0
        case 0xCU:  // L: SF != OF(0)  <=>  sext(dst) < 0
          out = {true, CondCode::LT, SextFromWidth(live_cc_dst, sz), builder.EmitConst(0ULL)};
          return true;
        case 0x9U:  // NS: sext(dst) >= 0
        case 0xDU:  // GE: SF == OF(0)  <=>  sext(dst) >= 0
          out = {true, CondCode::GE, SextFromWidth(live_cc_dst, sz), builder.EmitConst(0ULL)};
          return true;
        case 0xEU:  // LE: ZF || SF  <=>  sext(dst) <= 0  <=>  0 >=_s sext(dst)
          out = {true, CondCode::GE, builder.EmitConst(0ULL), SextFromWidth(live_cc_dst, sz)};
          return true;
        case 0xFU:  // G: !ZF && !SF  <=>  sext(dst) > 0  <=>  0 <_s sext(dst)
          out = {true, CondCode::LT, builder.EmitConst(0ULL), SextFromWidth(live_cc_dst, sz)};
          return true;
        default:
          return false;
      }
    }

    if (live_cc_op >= X86CcOp::ADD8 && live_cc_op <= X86CcOp::ADD64) {
      const uint8_t sz = static_cast<uint8_t>(
          1U << (static_cast<uint8_t>(live_cc_op) - static_cast<uint8_t>(X86CcOp::ADD8)));
      switch (cc) {
        case 0x0U:  // O: sign_bit((dst ^ a) & (dst ^ b)) == 1
        case 0x1U:  // NO: sign_bit((dst ^ a) & (dst ^ b)) == 0
        {
          const IrTemp ovf_raw =
              builder.EmitAlu(IrOp::AND, builder.EmitAlu(IrOp::XOR, live_cc_dst, live_cc_src),
                              builder.EmitAlu(IrOp::XOR, live_cc_dst, live_cc_src2));
          out = {true, (cc == 0x0U) ? CondCode::LT : CondCode::GE, SextFromWidth(ovf_raw, sz),
                 builder.EmitConst(0ULL)};
          return true;
        }
        case 0x2U:  // B: dst <_u a
          out = {true, CondCode::LT_U, MaskToWidth(live_cc_dst, sz), MaskToWidth(live_cc_src, sz)};
          return true;
        case 0x3U:  // AE: dst >=_u a
          out = {true, CondCode::GE_U, MaskToWidth(live_cc_dst, sz), MaskToWidth(live_cc_src, sz)};
          return true;
        case 0x4U:  // E: dst == 0
          out = {true, CondCode::EQ, MaskToWidth(live_cc_dst, sz), builder.EmitConst(0ULL)};
          return true;
        case 0x5U:  // NE: dst != 0
          out = {true, CondCode::NE, MaskToWidth(live_cc_dst, sz), builder.EmitConst(0ULL)};
          return true;
        case 0x6U:  // BE: (dst <_u a) || (dst == 0)
        case 0x7U:  // A: !(dst <_u a) && (dst != 0)
        {
          const IrTemp d = MaskToWidth(live_cc_dst, sz);
          const IrTemp a = MaskToWidth(live_cc_src, sz);
          const IrTemp zero = builder.EmitConst(0ULL);
          const IrTemp cf = builder.EmitSetCond(CondCode::LT_U, d, a);
          const IrTemp zf = builder.EmitSetCond(CondCode::EQ, d, zero);
          out = {true, (cc == 0x6U) ? CondCode::NE : CondCode::EQ,
                 builder.EmitAlu(IrOp::OR, cf, zf), zero};
          return true;
        }
        case 0x8U:  // S: sext(dst) < 0
          out = {true, CondCode::LT, SextFromWidth(live_cc_dst, sz), builder.EmitConst(0ULL)};
          return true;
        case 0x9U:  // NS: sext(dst) >= 0
          out = {true, CondCode::GE, SextFromWidth(live_cc_dst, sz), builder.EmitConst(0ULL)};
          return true;
        case 0xCU:  // L: SF ^ OF = sign_bit(dst ^ ((dst ^ a) & (dst ^ b)))
        case 0xDU:  // GE: !(SF ^ OF)
        {
          const IrTemp ovf_raw =
              builder.EmitAlu(IrOp::AND, builder.EmitAlu(IrOp::XOR, live_cc_dst, live_cc_src),
                              builder.EmitAlu(IrOp::XOR, live_cc_dst, live_cc_src2));
          const IrTemp sf_xor_of =
              SextFromWidth(builder.EmitAlu(IrOp::XOR, live_cc_dst, ovf_raw), sz);
          out = {true, (cc == 0xCU) ? CondCode::LT : CondCode::GE, sf_xor_of,
                 builder.EmitConst(0ULL)};
          return true;
        }
        case 0xEU:  // LE: ZF || (SF ^ OF)
        case 0xFU:  // G: !ZF && !(SF ^ OF)
        {
          const IrTemp zero = builder.EmitConst(0ULL);
          const IrTemp ovf_raw =
              builder.EmitAlu(IrOp::AND, builder.EmitAlu(IrOp::XOR, live_cc_dst, live_cc_src),
                              builder.EmitAlu(IrOp::XOR, live_cc_dst, live_cc_src2));
          const IrTemp sf_xor_of =
              SextFromWidth(builder.EmitAlu(IrOp::XOR, live_cc_dst, ovf_raw), sz);
          const IrTemp lt = builder.EmitSetCond(CondCode::LT, sf_xor_of, zero);
          const IrTemp zf = builder.EmitSetCond(CondCode::EQ, MaskToWidth(live_cc_dst, sz), zero);
          out = {true, (cc == 0xEU) ? CondCode::NE : CondCode::EQ,
                 builder.EmitAlu(IrOp::OR, lt, zf), zero};
          return true;
        }
        default:
          return false;
      }
    }

    if (live_cc_op >= X86CcOp::INC8 && live_cc_op <= X86CcOp::DEC64) {
      const bool is_dec = (live_cc_op >= X86CcOp::DEC8);
      const X86CcOp base8 = is_dec ? X86CcOp::DEC8 : X86CcOp::INC8;
      const uint8_t sz = static_cast<uint8_t>(
          1U << (static_cast<uint8_t>(live_cc_op) - static_cast<uint8_t>(base8)));
      const uint64_t sign_bit = uint64_t{1} << (static_cast<unsigned>(sz) * 8U - 1U);
      switch (cc) {
        case 0x0U:  // O: INC -> dst == sign_bit; DEC -> dst == sign_bit - 1
        case 0x1U:  // NO
          out = {true, (cc == 0x0U) ? CondCode::EQ : CondCode::NE, MaskToWidth(live_cc_dst, sz),
                 builder.EmitConst(is_dec ? (sign_bit - 1ULL) : sign_bit)};
          return true;
        case 0x2U:  // B: preserved CF == 1
        case 0x3U:  // AE: preserved CF == 0
          out = {true, (cc == 0x2U) ? CondCode::NE : CondCode::EQ,
                 builder.EmitAlu(IrOp::AND, live_cc_src2, builder.EmitConst(kX86RflagsCf)),
                 builder.EmitConst(0ULL)};
          return true;
        case 0x4U:  // E: dst == 0
          out = {true, CondCode::EQ, MaskToWidth(live_cc_dst, sz), builder.EmitConst(0ULL)};
          return true;
        case 0x5U:  // NE: dst != 0
          out = {true, CondCode::NE, MaskToWidth(live_cc_dst, sz), builder.EmitConst(0ULL)};
          return true;
        case 0x6U:  // BE: CF || (dst == 0)
        case 0x7U:  // A: !CF && (dst != 0)
        {
          const IrTemp zero = builder.EmitConst(0ULL);
          const IrTemp cf =
              builder.EmitAlu(IrOp::AND, live_cc_src2, builder.EmitConst(kX86RflagsCf));
          const IrTemp zf = builder.EmitSetCond(CondCode::EQ, MaskToWidth(live_cc_dst, sz), zero);
          out = {true, (cc == 0x6U) ? CondCode::NE : CondCode::EQ,
                 builder.EmitAlu(IrOp::OR, cf, zf), zero};
          return true;
        }
        case 0x8U:  // S: sext(dst) < 0
          out = {true, CondCode::LT, SextFromWidth(live_cc_dst, sz), builder.EmitConst(0ULL)};
          return true;
        case 0x9U:  // NS: sext(dst) >= 0
          out = {true, CondCode::GE, SextFromWidth(live_cc_dst, sz), builder.EmitConst(0ULL)};
          return true;
        case 0xCU:  // L: INC -> sext(lhs) <_s -1; DEC -> sext(lhs) <_s 1
        case 0xDU:  // GE: INC -> sext(lhs) >=_s -1; DEC -> sext(lhs) >=_s 1
          out = {true, (cc == 0xCU) ? CondCode::LT : CondCode::GE, SextFromWidth(live_cc_src, sz),
                 builder.EmitConst(is_dec ? 1ULL : ~uint64_t{0})};
          return true;
        case 0xEU:  // LE: INC -> sext(lhs) <_s 0; DEC -> sext(lhs) <_s 2
        case 0xFU:  // G: INC -> sext(lhs) >=_s 0; DEC -> sext(lhs) >=_s 2
          out = {true, (cc == 0xEU) ? CondCode::LT : CondCode::GE, SextFromWidth(live_cc_src, sz),
                 builder.EmitConst(is_dec ? 2ULL : 0ULL)};
          return true;
        default:
          return false;
      }
    }

    // Immediate non-zero shifts (`SHL`/`SHR`/`SAR`): `trans_x86_alu.cpp` sets
    // these lazy tags strictly for `imm_cnt != 0`, so `ZF` and `SF` always
    // reflect `live_cc_dst`.
    if (live_cc_op >= X86CcOp::SHL8 && live_cc_op <= X86CcOp::SAR64) {
      const uint8_t sz = static_cast<uint8_t>(
          1U << ((static_cast<uint8_t>(live_cc_op) - static_cast<uint8_t>(X86CcOp::SHL8)) & 3U));
      switch (cc) {
        case 0x4U:  // E: dst == 0
          out = {true, CondCode::EQ, MaskToWidth(live_cc_dst, sz), builder.EmitConst(0ULL)};
          return true;
        case 0x5U:  // NE: dst != 0
          out = {true, CondCode::NE, MaskToWidth(live_cc_dst, sz), builder.EmitConst(0ULL)};
          return true;
        case 0x8U:  // S: sext(dst) < 0
          out = {true, CondCode::LT, SextFromWidth(live_cc_dst, sz), builder.EmitConst(0ULL)};
          return true;
        case 0x9U:  // NS: sext(dst) >= 0
          out = {true, CondCode::GE, SextFromWidth(live_cc_dst, sz), builder.EmitConst(0ULL)};
          return true;
        default:
          return false;
      }
    }

    return false;
  }

  // Evaluates x86 condition code `cc` (`0..15`) into a `{0, 1}` SSA temp,
  // fusing live lazy-CC operands when supported and otherwise flushing and
  // calling `HelperX86EvalCond` with `PRESERVES_GPR`.
  IrTemp EmitEvalCond(uint8_t cc_raw) {
    X86FusedCond fused{};
    if (TryFuseCond(cc_raw, fused)) {
      return builder.EmitSetCond(fused.cond, fused.lhs, fused.rhs);
    }
    FlushLazyCc();
    const IrTemp cc_arg = builder.EmitConst(static_cast<uint64_t>(cc_raw & 0x0FU));
    return builder.EmitCallHelper(reinterpret_cast<void*>(helpers.eval_cond), &cc_arg, 1U,
                                  /*has_ret=*/true, CallHelperEffect::PRESERVES_GPR);
  }

  // ---------------------------------------------------------------------------
  // Non-64 Mode Stack Width & Segment Base Helpers (zero cost in `LONG_64`)
  // ---------------------------------------------------------------------------

  // INVARIANT: Relies on `CS.D == SS.B` for translated stack-address width
  // (since `X86TbSpecFlags` carries `mode` without a separate `SS.B` bit).
  // `ExecuteX86FarJumpCall`/`ExecuteX86Retf` inspect `SS.flags & kDb` directly,
  // matching Linux `trampoline_64.S` reloading `%ss` before any stack access.
  uint8_t StackWidth() const noexcept {
    if (spec.mode == X86ExecMode::LONG_64) {
      return 8U;
    }
    return (spec.mode == X86ExecMode::PROT_32) ? 4U : 2U;
  }

  IrTemp EmitReadSegBase(X86Seg seg) const {
    const IrTemp seg_arg = builder.EmitConst(static_cast<uint64_t>(seg));
    return builder.EmitCallHelper(reinterpret_cast<void*>(helpers.read_seg_base), &seg_arg, 1U,
                                  /*has_ret=*/true, CallHelperEffect::CLOBBER_ALL);
  }

  IrTemp EmitStackLinear(IrTemp sp_offset) const {
    if (spec.mode == X86ExecMode::LONG_64) {
      return sp_offset;
    }
    return builder.EmitAlu(IrOp::ADD, sp_offset, EmitReadSegBase(X86Seg::SS));
  }

  // ---------------------------------------------------------------------------
  // Effective Address Calculation & Memory Access Helpers
  // ---------------------------------------------------------------------------

  // Computes the linear effective address for a ModR/M memory operand (or
  // `RIP`-relative displacement), adding `FS:`/`GS:` bases after any `0x67`
  // 32-bit address truncation when `apply_seg_base` is `true` (false for `LEA`).
  // Optional `rsp_override` supplies a pre-adjusted `RSP` (for `POP [RSP+disp]`).
  IrTemp ComputeEa(const X86DecodedInsn& insn, Addr next_rip_addr, bool& is_ss_seg_out,
                   bool apply_seg_base = true, IrTemp rsp_override = kInvalidTemp) const {
    const uint8_t seg = insn.prefixes.seg_override;
    if (seg == static_cast<uint8_t>(X86Seg::SS)) {
      is_ss_seg_out = true;
    } else if (seg == kX86NoSegOverride && insn.has_base &&
               (insn.mem_base == static_cast<uint8_t>(X86Gpr::RSP) ||
                insn.mem_base == static_cast<uint8_t>(X86Gpr::RBP))) {
      is_ss_seg_out = true;
    } else {
      is_ss_seg_out = false;
    }

    IrTemp ea = kInvalidTemp;
    if (insn.is_rip_rel) {
      const int64_t delta = static_cast<int64_t>(next_rip_addr - pc) + insn.disp;
      ea = EmitPcAddr(delta);
    } else {
      bool has_term = false;
      if (insn.has_base) {
        if (insn.mem_base == static_cast<uint8_t>(X86Gpr::RSP) && rsp_override != kInvalidTemp) {
          ea = rsp_override;
        } else {
          ea = builder.EmitReadGpr(insn.mem_base);
        }
        has_term = true;
      }

      if (insn.has_index) {
        IrTemp idx = builder.EmitReadGpr(insn.mem_index);
        if (insn.mem_scale > 1U) {
          const uint64_t shift = (insn.mem_scale == 2U)   ? 1ULL
                                 : (insn.mem_scale == 4U) ? 2ULL
                                                          : 3ULL;
          idx = builder.EmitAlu(IrOp::SHL, idx, builder.EmitConst(shift));
        }
        ea = has_term ? builder.EmitAlu(IrOp::ADD, ea, idx) : idx;
        has_term = true;
      }

      if (insn.disp != 0 || !has_term) {
        const IrTemp d = builder.EmitConst(static_cast<uint64_t>(insn.disp));
        ea = has_term ? builder.EmitAlu(IrOp::ADD, ea, d) : d;
      }
    }

    // Apply `0x67` 32-bit (or 16-bit) address truncation BEFORE adding FS/GS base.
    if (insn.addr_size == 4U) {
      ea = builder.EmitAlu(IrOp::ZEXT32, ea);
    } else if (insn.addr_size == 2U) {
      ea = builder.EmitAlu(IrOp::ZEXT16, ea);
    }

    if (apply_seg_base) {
      if (seg == static_cast<uint8_t>(X86Seg::FS)) {
        ea = builder.EmitAlu(IrOp::ADD, ea, builder.EmitReadCpuU64(x86_slot::kFsBase));
      } else if (seg == static_cast<uint8_t>(X86Seg::GS)) {
        ea = builder.EmitAlu(IrOp::ADD, ea, builder.EmitReadCpuU64(x86_slot::kGsBase));
      } else if (spec.mode != X86ExecMode::LONG_64) {
        const X86Seg eff_seg = (seg != kX86NoSegOverride)
                                   ? static_cast<X86Seg>(seg)
                                   : (is_ss_seg_out ? X86Seg::SS : X86Seg::DS);
        ea = builder.EmitAlu(IrOp::ADD, ea, EmitReadSegBase(eff_seg));
      }
    }
    return ea;
  }

  // Computes the linear address for `MOFFS_TO_ACC` / `ACC_TO_MOFFS` (`A0..A3`).
  IrTemp ComputeMoffsEa(const X86DecodedInsn& insn, bool& is_ss_seg_out) const {
    const uint8_t seg = insn.prefixes.seg_override;
    is_ss_seg_out = (seg == static_cast<uint8_t>(X86Seg::SS));
    uint64_t offset = insn.imm;
    if (insn.addr_size == 2U) {
      offset &= 0xFFFFULL;
    } else if (insn.addr_size == 4U) {
      offset &= 0xFFFF'FFFFULL;
    }
    IrTemp ea = builder.EmitConst(offset);
    if (seg == static_cast<uint8_t>(X86Seg::FS)) {
      ea = builder.EmitAlu(IrOp::ADD, ea, builder.EmitReadCpuU64(x86_slot::kFsBase));
    } else if (seg == static_cast<uint8_t>(X86Seg::GS)) {
      ea = builder.EmitAlu(IrOp::ADD, ea, builder.EmitReadCpuU64(x86_slot::kGsBase));
    } else if (spec.mode != X86ExecMode::LONG_64) {
      const X86Seg eff_seg = (seg != kX86NoSegOverride) ? static_cast<X86Seg>(seg) : X86Seg::DS;
      ea = builder.EmitAlu(IrOp::ADD, ea, EmitReadSegBase(eff_seg));
    }
    return ea;
  }

  static constexpr MemWidth ToMemWidth(uint8_t size, bool sign_extend) noexcept {
    switch (size) {
      case 1U:
        return sign_extend ? MemWidth::I8 : MemWidth::U8;
      case 2U:
        return sign_extend ? MemWidth::I16 : MemWidth::U16;
      case 4U:
        return sign_extend ? MemWidth::I32 : MemWidth::U32;
      default:
        return MemWidth::U64;
    }
  }

  // Guards a linear address with an inline 48-bit canonical check in `LONG_64`,
  // raising `#GP(0)` (or `#SS(0)`) on non-canonical values.
  void EmitCanonicalCheck(IrTemp vaddr, X86Exception fault_vec = X86Exception::GP) {
    if (spec.mode != X86ExecMode::LONG_64) {
      return;
    }
    FlushLazyCc();
    const IrTemp sh16 = builder.EmitConst(16ULL);
    const IrTemp sext = builder.EmitAlu(IrOp::SHR_S, builder.EmitAlu(IrOp::SHL, vaddr, sh16), sh16);
    const size_t ok_br = builder.EmitBranchCond(CondCode::EQ, sext, vaddr, 0ULL);
    EmitTrap(PackX86TrapCode(static_cast<uint8_t>(fault_vec), true, 0U), 0ULL);
    builder.PatchBranchTarget(ok_br, builder.NextInstIndex());
    // Trap path terminates (`EXIT_TRAP`); restore straight-line state for fallthrough.
    block_ended = false;
  }

  // Issues a SoftTLB-backed guest memory load/store, forwarding `kX86MemFlagSsSeg`
  // via `IrInst::imm` so non-canonical or hole-crossing `SS` accesses trap `#SS(0)`
  // in the slow path with zero inline canonical-check cost on fast-path hits.
  IrTemp EmitLoadMem(IrTemp vaddr, uint8_t size, bool sign_extend, bool is_ss_seg) {
    FlushLazyCc();
    const uint8_t mem_flags = is_ss_seg ? kX86MemFlagSsSeg : 0U;
    return builder.EmitGuestLoad(ToMemWidth(size, sign_extend), vaddr, mem_flags);
  }

  void EmitStoreMem(IrTemp vaddr, IrTemp val, uint8_t size, bool is_ss_seg) {
    FlushLazyCc();
    const uint8_t mem_flags = is_ss_seg ? kX86MemFlagSsSeg : 0U;
    builder.EmitGuestStore(ToMemWidth(size, /*sign_extend=*/false), vaddr, val, mem_flags);
  }
};

// Modular per-group x86_64 translation entry points.
// Returns `true` if `insn` was handled (setting `ctx.block_ended` when it
// terminated the TB), or `false` if it belongs to another translator group.
bool TranslateX86Alu(X86TransCtx& ctx, const X86DecodedInsn& insn);
bool TranslateX86Ctrl(X86TransCtx& ctx, const X86DecodedInsn& insn);
bool TranslateX86Sys(X86TransCtx& ctx, const X86DecodedInsn& insn);
bool TranslateX86FpSimd(X86TransCtx& ctx, const X86DecodedInsn& insn);

}  // namespace prism
