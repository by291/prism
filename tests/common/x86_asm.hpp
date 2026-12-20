#pragma once

// =============================================================================
// tests/common/x86_asm.hpp — Fluent x86_64 Test Assembler
// =============================================================================
//
// Compact, zero-dependency byte-vector emitter for readable Phase 1-5 unit,
// differential, and bare-metal x86_64 tests. Mirrors `tests/common/rv64_asm.hpp`
// conventions inside `namespace prism::test_asm`.
// =============================================================================

#include <cassert>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "core/arch/x86_64/x86_defs.hpp"

namespace prism::test_asm {

// Fluent byte emitter producing Long Mode (64-bit) x86_64 machine code.
class X86Asm {
 public:
  const std::vector<uint8_t>& Bytes() const noexcept { return buf_; }
  size_t Size() const noexcept { return buf_.size(); }
  void Clear() noexcept { buf_.clear(); }

  // ---------------------------------------------------------------------------
  // Raw byte / integer emission & branch patching
  // ---------------------------------------------------------------------------

  X86Asm& EmitByte(uint8_t b) {
    buf_.push_back(b);
    return *this;
  }

  X86Asm& EmitI8(int8_t v) { return EmitByte(static_cast<uint8_t>(v)); }

  X86Asm& EmitU16(uint16_t v) {
    buf_.push_back(static_cast<uint8_t>(v & 0xFFU));
    buf_.push_back(static_cast<uint8_t>((v >> 8) & 0xFFU));
    return *this;
  }

  X86Asm& EmitU32(uint32_t v) {
    for (unsigned i = 0; i < 4U; ++i) {
      buf_.push_back(static_cast<uint8_t>((v >> (i * 8U)) & 0xFFU));
    }
    return *this;
  }

  X86Asm& EmitI32(int32_t v) { return EmitU32(static_cast<uint32_t>(v)); }

  X86Asm& EmitU64(uint64_t v) {
    for (unsigned i = 0; i < 8U; ++i) {
      buf_.push_back(static_cast<uint8_t>((v >> (i * 8U)) & 0xFFU));
    }
    return *this;
  }

  void PatchI32(size_t offset, int32_t v) {
    assert(offset + 4U <= buf_.size());
    const uint32_t u = static_cast<uint32_t>(v);
    for (unsigned i = 0; i < 4U; ++i) {
      buf_[offset + i] = static_cast<uint8_t>((u >> (i * 8U)) & 0xFFU);
    }
  }

  // ---------------------------------------------------------------------------
  // Prefixes
  // ---------------------------------------------------------------------------

  X86Asm& Lock() { return EmitByte(0xF0U); }
  X86Asm& Rep() { return EmitByte(0xF3U); }
  X86Asm& Repne() { return EmitByte(0xF2U); }
  X86Asm& P66() { return EmitByte(0x66U); }
  X86Asm& P67() { return EmitByte(0x67U); }

  X86Asm& Rex(bool w, bool r, bool x, bool b) {
    const uint8_t rex =
        static_cast<uint8_t>(0x40U | (w ? 8U : 0U) | (r ? 4U : 0U) | (x ? 2U : 0U) | (b ? 1U : 0U));
    return EmitByte(rex);
  }

  // ---------------------------------------------------------------------------
  // Data movement & LEA
  // ---------------------------------------------------------------------------

  X86Asm& MovRegReg(uint8_t size, X86Gpr dst, X86Gpr src) {
    EmitOpPrefix(size, RegIdx(src), 0U, RegIdx(dst),
                 size == 1U && (RegIdx(dst) >= 4U || RegIdx(src) >= 4U));
    EmitByte((size == 1U) ? 0x88U : 0x89U);
    return EmitModRm(3U, RegIdx(src), RegIdx(dst));
  }

  X86Asm& MovRegImm32(X86Gpr dst, uint32_t imm) {
    const uint8_t d = RegIdx(dst);
    if (d >= 8U) {
      Rex(false, false, false, true);
    }
    EmitByte(static_cast<uint8_t>(0xB8U + (d & 7U)));
    return EmitU32(imm);
  }

  X86Asm& MovRegImm64(X86Gpr dst, uint64_t imm) {
    const uint8_t d = RegIdx(dst);
    Rex(true, false, false, d >= 8U);
    EmitByte(static_cast<uint8_t>(0xB8U + (d & 7U)));
    return EmitU64(imm);
  }

  X86Asm& MovZx(uint8_t dst_size, uint8_t src_size, X86Gpr dst, X86Gpr src) {
    EmitOpPrefix(dst_size, RegIdx(dst), 0U, RegIdx(src), src_size == 1U && RegIdx(src) >= 4U);
    EmitByte(0x0FU).EmitByte((src_size == 1U) ? 0xB6U : 0xB7U);
    return EmitModRm(3U, RegIdx(dst), RegIdx(src));
  }

  X86Asm& MovSx(uint8_t dst_size, uint8_t src_size, X86Gpr dst, X86Gpr src) {
    EmitOpPrefix(dst_size, RegIdx(dst), 0U, RegIdx(src), src_size == 1U && RegIdx(src) >= 4U);
    EmitByte(0x0FU).EmitByte((src_size == 1U) ? 0xBEU : 0xBFU);
    return EmitModRm(3U, RegIdx(dst), RegIdx(src));
  }

  X86Asm& MovSxd(X86Gpr dst, X86Gpr src) {
    EmitOpPrefix(8U, RegIdx(dst), 0U, RegIdx(src), false);
    return EmitByte(0x63U).EmitModRm(3U, RegIdx(dst), RegIdx(src));
  }

  X86Asm& LoadMem(uint8_t size, X86Gpr dst, X86Gpr base, int32_t disp = 0) {
    EmitOpPrefix(size, RegIdx(dst), 0U, RegIdx(base), size == 1U && RegIdx(dst) >= 4U);
    EmitByte((size == 1U) ? 0x8AU : 0x8BU);
    return EmitMemBaseDisp(RegIdx(dst), RegIdx(base), disp);
  }

  X86Asm& StoreMem(uint8_t size, X86Gpr base, int32_t disp, X86Gpr src) {
    EmitOpPrefix(size, RegIdx(src), 0U, RegIdx(base), size == 1U && RegIdx(src) >= 4U);
    EmitByte((size == 1U) ? 0x88U : 0x89U);
    return EmitMemBaseDisp(RegIdx(src), RegIdx(base), disp);
  }

  X86Asm& LoadMemSib(uint8_t size, X86Gpr dst, X86Gpr base, X86Gpr index, uint8_t scale,
                     int32_t disp = 0) {
    assert(index != X86Gpr::RSP && "RSP cannot be used as SIB index register");
    EmitOpPrefix(size, RegIdx(dst), RegIdx(index), RegIdx(base), size == 1U && RegIdx(dst) >= 4U);
    EmitByte((size == 1U) ? 0x8AU : 0x8BU);
    return EmitMemSibDisp(RegIdx(dst), RegIdx(base), RegIdx(index), scale, disp);
  }

  X86Asm& StoreMemSib(uint8_t size, X86Gpr base, X86Gpr index, uint8_t scale, int32_t disp,
                      X86Gpr src) {
    assert(index != X86Gpr::RSP && "RSP cannot be used as SIB index register");
    EmitOpPrefix(size, RegIdx(src), RegIdx(index), RegIdx(base), size == 1U && RegIdx(src) >= 4U);
    EmitByte((size == 1U) ? 0x88U : 0x89U);
    return EmitMemSibDisp(RegIdx(src), RegIdx(base), RegIdx(index), scale, disp);
  }

  X86Asm& LoadRipRel(uint8_t size, X86Gpr dst, int32_t disp32) {
    EmitOpPrefix(size, RegIdx(dst), 0U, 0U, size == 1U && RegIdx(dst) >= 4U);
    EmitByte((size == 1U) ? 0x8AU : 0x8BU);
    return EmitModRm(0U, RegIdx(dst), 5U).EmitI32(disp32);
  }

  X86Asm& StoreRipRel(uint8_t size, int32_t disp32, X86Gpr src) {
    EmitOpPrefix(size, RegIdx(src), 0U, 0U, size == 1U && RegIdx(src) >= 4U);
    EmitByte((size == 1U) ? 0x88U : 0x89U);
    return EmitModRm(0U, RegIdx(src), 5U).EmitI32(disp32);
  }

  X86Asm& LeaMem(X86Gpr dst, X86Gpr base, int32_t disp = 0) {
    EmitOpPrefix(8U, RegIdx(dst), 0U, RegIdx(base), false);
    return EmitByte(0x8DU).EmitMemBaseDisp(RegIdx(dst), RegIdx(base), disp);
  }

  X86Asm& LeaRipRel(X86Gpr dst, int32_t disp32) {
    EmitOpPrefix(8U, RegIdx(dst), 0U, 0U, false);
    return EmitByte(0x8DU).EmitModRm(0U, RegIdx(dst), 5U).EmitI32(disp32);
  }

  // ---------------------------------------------------------------------------
  // ALU & shifts
  // ---------------------------------------------------------------------------

  X86Asm& Add(uint8_t size, X86Gpr dst, X86Gpr src) { return AluRegReg(0x00U, size, dst, src); }
  X86Asm& Or(uint8_t size, X86Gpr dst, X86Gpr src) { return AluRegReg(0x08U, size, dst, src); }
  X86Asm& Adc(uint8_t size, X86Gpr dst, X86Gpr src) { return AluRegReg(0x10U, size, dst, src); }
  X86Asm& Sbb(uint8_t size, X86Gpr dst, X86Gpr src) { return AluRegReg(0x18U, size, dst, src); }
  X86Asm& And(uint8_t size, X86Gpr dst, X86Gpr src) { return AluRegReg(0x20U, size, dst, src); }
  X86Asm& Sub(uint8_t size, X86Gpr dst, X86Gpr src) { return AluRegReg(0x28U, size, dst, src); }
  X86Asm& Xor(uint8_t size, X86Gpr dst, X86Gpr src) { return AluRegReg(0x30U, size, dst, src); }
  X86Asm& Cmp(uint8_t size, X86Gpr dst, X86Gpr src) { return AluRegReg(0x38U, size, dst, src); }

  X86Asm& AddImm(uint8_t size, X86Gpr dst, int32_t imm) { return AluRegImm(0U, size, dst, imm); }
  X86Asm& OrImm(uint8_t size, X86Gpr dst, int32_t imm) { return AluRegImm(1U, size, dst, imm); }
  X86Asm& AndImm(uint8_t size, X86Gpr dst, int32_t imm) { return AluRegImm(4U, size, dst, imm); }
  X86Asm& SubImm(uint8_t size, X86Gpr dst, int32_t imm) { return AluRegImm(5U, size, dst, imm); }
  X86Asm& XorImm(uint8_t size, X86Gpr dst, int32_t imm) { return AluRegImm(6U, size, dst, imm); }
  X86Asm& CmpImm(uint8_t size, X86Gpr dst, int32_t imm) { return AluRegImm(7U, size, dst, imm); }

  X86Asm& Test(uint8_t size, X86Gpr a, X86Gpr b) {
    EmitOpPrefix(size, RegIdx(b), 0U, RegIdx(a),
                 size == 1U && (RegIdx(a) >= 4U || RegIdx(b) >= 4U));
    return EmitByte((size == 1U) ? 0x84U : 0x85U).EmitModRm(3U, RegIdx(b), RegIdx(a));
  }

  X86Asm& ImulRegReg(uint8_t size, X86Gpr dst, X86Gpr src) {
    EmitOpPrefix(size, RegIdx(dst), 0U, RegIdx(src), false);
    return EmitByte(0x0FU).EmitByte(0xAFU).EmitModRm(3U, RegIdx(dst), RegIdx(src));
  }

  X86Asm& Inc(uint8_t size, X86Gpr dst) { return GrpUnary(size, 0U, dst); }
  X86Asm& Dec(uint8_t size, X86Gpr dst) { return GrpUnary(size, 1U, dst); }
  X86Asm& Not(uint8_t size, X86Gpr dst) { return Grp3Unary(size, 2U, dst); }
  X86Asm& Neg(uint8_t size, X86Gpr dst) { return Grp3Unary(size, 3U, dst); }
  X86Asm& Mul(uint8_t size, X86Gpr src) { return Grp3Unary(size, 4U, src); }
  X86Asm& Imul(uint8_t size, X86Gpr src) { return Grp3Unary(size, 5U, src); }
  X86Asm& Div(uint8_t size, X86Gpr src) { return Grp3Unary(size, 6U, src); }
  X86Asm& Idiv(uint8_t size, X86Gpr src) { return Grp3Unary(size, 7U, src); }

  X86Asm& ShlImm(uint8_t size, X86Gpr dst, uint8_t count) { return ShiftImm(size, 4U, dst, count); }
  X86Asm& ShrImm(uint8_t size, X86Gpr dst, uint8_t count) { return ShiftImm(size, 5U, dst, count); }
  X86Asm& SarImm(uint8_t size, X86Gpr dst, uint8_t count) { return ShiftImm(size, 7U, dst, count); }
  X86Asm& ShlCl(uint8_t size, X86Gpr dst) { return ShiftCl(size, 4U, dst); }
  X86Asm& ShrCl(uint8_t size, X86Gpr dst) { return ShiftCl(size, 5U, dst); }
  X86Asm& SarCl(uint8_t size, X86Gpr dst) { return ShiftCl(size, 7U, dst); }

  // ---------------------------------------------------------------------------
  // Atomics & conditional operations
  // ---------------------------------------------------------------------------

  X86Asm& Cmovcc(uint8_t size, uint8_t cc, X86Gpr dst, X86Gpr src) {
    EmitOpPrefix(size, RegIdx(dst), 0U, RegIdx(src), false);
    EmitByte(0x0FU).EmitByte(static_cast<uint8_t>(0x40U | (cc & 0x0FU)));
    return EmitModRm(3U, RegIdx(dst), RegIdx(src));
  }

  X86Asm& Setcc(uint8_t cc, X86Gpr dst) {
    if (RegIdx(dst) >= 4U) {
      Rex(false, false, false, RegIdx(dst) >= 8U);
    }
    EmitByte(0x0FU).EmitByte(static_cast<uint8_t>(0x90U | (cc & 0x0FU)));
    return EmitModRm(3U, 0U, RegIdx(dst));
  }

  X86Asm& Cmpxchg(uint8_t size, X86Gpr base, int32_t disp, X86Gpr src) {
    EmitOpPrefix(size, RegIdx(src), 0U, RegIdx(base), size == 1U && RegIdx(src) >= 4U);
    EmitByte(0x0FU).EmitByte((size == 1U) ? 0xB0U : 0xB1U);
    return EmitMemBaseDisp(RegIdx(src), RegIdx(base), disp);
  }

  X86Asm& Xadd(uint8_t size, X86Gpr base, int32_t disp, X86Gpr src) {
    EmitOpPrefix(size, RegIdx(src), 0U, RegIdx(base), size == 1U && RegIdx(src) >= 4U);
    EmitByte(0x0FU).EmitByte((size == 1U) ? 0xC0U : 0xC1U);
    return EmitMemBaseDisp(RegIdx(src), RegIdx(base), disp);
  }

  // ---------------------------------------------------------------------------
  // Stack & control flow
  // ---------------------------------------------------------------------------

  X86Asm& Push(X86Gpr reg) {
    const uint8_t r = RegIdx(reg);
    if (r >= 8U) {
      Rex(false, false, false, true);
    }
    return EmitByte(static_cast<uint8_t>(0x50U + (r & 7U)));
  }

  X86Asm& PushImm(int32_t imm) {
    if (imm >= -128 && imm <= 127) {
      return EmitByte(0x6AU).EmitI8(static_cast<int8_t>(imm));
    }
    return EmitByte(0x68U).EmitI32(imm);
  }

  X86Asm& Pop(X86Gpr reg) {
    const uint8_t r = RegIdx(reg);
    if (r >= 8U) {
      Rex(false, false, false, true);
    }
    return EmitByte(static_cast<uint8_t>(0x58U + (r & 7U)));
  }

  X86Asm& JccRel8(uint8_t cc, int8_t rel8) {
    return EmitByte(static_cast<uint8_t>(0x70U | (cc & 0x0FU))).EmitI8(rel8);
  }

  X86Asm& JccRel32(uint8_t cc, int32_t rel32) {
    return EmitByte(0x0FU).EmitByte(static_cast<uint8_t>(0x80U | (cc & 0x0FU))).EmitI32(rel32);
  }

  X86Asm& JmpRel8(int8_t rel8) { return EmitByte(0xEBU).EmitI8(rel8); }
  X86Asm& JmpRel32(int32_t rel32) { return EmitByte(0xE9U).EmitI32(rel32); }

  X86Asm& JmpReg(X86Gpr reg) {
    if (RegIdx(reg) >= 8U) {
      Rex(false, false, false, true);
    }
    return EmitByte(0xFFU).EmitModRm(3U, 4U, RegIdx(reg));
  }

  X86Asm& CallRel32(int32_t rel32) { return EmitByte(0xE8U).EmitI32(rel32); }

  X86Asm& CallReg(X86Gpr reg) {
    if (RegIdx(reg) >= 8U) {
      Rex(false, false, false, true);
    }
    return EmitByte(0xFFU).EmitModRm(3U, 2U, RegIdx(reg));
  }

  X86Asm& Ret() { return EmitByte(0xC3U); }
  X86Asm& RetImm16(uint16_t imm16) { return EmitByte(0xC2U).EmitU16(imm16); }
  X86Asm& Leave() { return EmitByte(0xC9U); }

  // ---------------------------------------------------------------------------
  // Flags, string ops, I/O, fences, and system instructions
  // ---------------------------------------------------------------------------

  X86Asm& Nop() { return EmitByte(0x90U); }
  X86Asm& Pause() { return EmitByte(0xF3U).EmitByte(0x90U); }
  X86Asm& Ud2() { return EmitByte(0x0FU).EmitByte(0x0BU); }
  X86Asm& Syscall() { return EmitByte(0x0FU).EmitByte(0x05U); }
  X86Asm& Sysret() { return EmitByte(0x0FU).EmitByte(0x07U); }
  X86Asm& Int3() { return EmitByte(0xCCU); }
  X86Asm& Int(uint8_t vec) { return EmitByte(0xCDU).EmitByte(vec); }
  X86Asm& Iretq() { return Rex(true, false, false, false).EmitByte(0xCFU); }
  X86Asm& Hlt() { return EmitByte(0xF4U); }
  X86Asm& Cli() { return EmitByte(0xFAU); }
  X86Asm& Sti() { return EmitByte(0xFBU); }
  X86Asm& Cld() { return EmitByte(0xFCU); }
  X86Asm& Std() { return EmitByte(0xFDU); }
  X86Asm& Clc() { return EmitByte(0xF8U); }
  X86Asm& Stc() { return EmitByte(0xF9U); }
  X86Asm& Cmc() { return EmitByte(0xF5U); }
  X86Asm& Cpuid() { return EmitByte(0x0FU).EmitByte(0xA2U); }
  X86Asm& Wrmsr() { return EmitByte(0x0FU).EmitByte(0x30U); }
  X86Asm& Rdmsr() { return EmitByte(0x0FU).EmitByte(0x32U); }
  X86Asm& Rdtsc() { return EmitByte(0x0FU).EmitByte(0x31U); }
  X86Asm& Rdtscp() { return EmitByte(0x0FU).EmitByte(0x01U).EmitByte(0xF9U); }
  X86Asm& Swapgs() { return EmitByte(0x0FU).EmitByte(0x01U).EmitByte(0xF8U); }
  X86Asm& Clac() { return EmitByte(0x0FU).EmitByte(0x01U).EmitByte(0xCAU); }
  X86Asm& Stac() { return EmitByte(0x0FU).EmitByte(0x01U).EmitByte(0xCBU); }
  X86Asm& Lfence() { return EmitByte(0x0FU).EmitByte(0xAEU).EmitByte(0xE8U); }
  X86Asm& Mfence() { return EmitByte(0x0FU).EmitByte(0xAEU).EmitByte(0xF0U); }
  X86Asm& Sfence() { return EmitByte(0x0FU).EmitByte(0xAEU).EmitByte(0xF8U); }

  X86Asm& MovFromCr(X86Gpr gpr, uint8_t cr) {
    if (cr >= 8U || RegIdx(gpr) >= 8U) {
      Rex(false, cr >= 8U, false, RegIdx(gpr) >= 8U);
    }
    return EmitByte(0x0FU).EmitByte(0x20U).EmitModRm(3U, cr, RegIdx(gpr));
  }

  X86Asm& MovToCr(uint8_t cr, X86Gpr gpr) {
    if (cr >= 8U || RegIdx(gpr) >= 8U) {
      Rex(false, cr >= 8U, false, RegIdx(gpr) >= 8U);
    }
    return EmitByte(0x0FU).EmitByte(0x22U).EmitModRm(3U, cr, RegIdx(gpr));
  }

  X86Asm& Movs(uint8_t size) { return StringOp(0xA4U, size); }
  X86Asm& Cmps(uint8_t size) { return StringOp(0xA6U, size); }
  X86Asm& Stos(uint8_t size) { return StringOp(0xAAU, size); }
  X86Asm& Lods(uint8_t size) { return StringOp(0xACU, size); }
  X86Asm& Scas(uint8_t size) { return StringOp(0xAEU, size); }

  X86Asm& InImm(uint8_t size, uint8_t port) { return IoOp(0xE4U, size).EmitByte(port); }
  X86Asm& OutImm(uint8_t size, uint8_t port) { return IoOp(0xE6U, size).EmitByte(port); }
  X86Asm& InDx(uint8_t size) { return IoOp(0xECU, size); }
  X86Asm& OutDx(uint8_t size) { return IoOp(0xEEU, size); }

 private:
  static constexpr uint8_t RegIdx(X86Gpr r) noexcept { return static_cast<uint8_t>(r); }

  X86Asm& EmitModRm(uint8_t mod, uint8_t reg, uint8_t rm) {
    return EmitByte(static_cast<uint8_t>(((mod & 3U) << 6) | ((reg & 7U) << 3) | (rm & 7U)));
  }

  X86Asm& EmitSib(uint8_t scale, uint8_t index, uint8_t base) {
    uint8_t s = 0U;
    if (scale == 2U) {
      s = 1U;
    } else if (scale == 4U) {
      s = 2U;
    } else if (scale == 8U) {
      s = 3U;
    }
    return EmitByte(static_cast<uint8_t>((s << 6) | ((index & 7U) << 3) | (base & 7U)));
  }

  void EmitOpPrefix(uint8_t size, uint8_t reg, uint8_t index, uint8_t base, bool force_rex) {
    if (size == 2U) {
      P66();
    }
    const bool w = (size == 8U);
    const bool r = reg >= 8U;
    const bool x = index >= 8U;
    const bool b = base >= 8U;
    if (w || r || x || b || force_rex) {
      Rex(w, r, x, b);
    }
  }

  X86Asm& EmitMemBaseDisp(uint8_t reg, uint8_t base, int32_t disp) {
    const uint8_t low_base = static_cast<uint8_t>(base & 7U);
    const bool needs_disp = (disp != 0) || (low_base == 5U);
    const bool disp8 = needs_disp && (disp >= -128 && disp <= 127);
    const uint8_t mod = needs_disp ? (disp8 ? 1U : 2U) : 0U;

    EmitModRm(mod, reg, low_base);
    if (low_base == 4U) {
      EmitSib(1U, 4U, low_base);
    }
    if (disp8) {
      EmitI8(static_cast<int8_t>(disp));
    } else if (needs_disp) {
      EmitI32(disp);
    }
    return *this;
  }

  X86Asm& EmitMemSibDisp(uint8_t reg, uint8_t base, uint8_t index, uint8_t scale, int32_t disp) {
    const uint8_t low_base = static_cast<uint8_t>(base & 7U);
    const bool needs_disp = (disp != 0) || (low_base == 5U);
    const bool disp8 = needs_disp && (disp >= -128 && disp <= 127);
    const uint8_t mod = needs_disp ? (disp8 ? 1U : 2U) : 0U;

    EmitModRm(mod, reg, 4U);
    EmitSib(scale, index, base);
    if (disp8) {
      EmitI8(static_cast<int8_t>(disp));
    } else if (needs_disp) {
      EmitI32(disp);
    }
    return *this;
  }

  X86Asm& AluRegReg(uint8_t base_op, uint8_t size, X86Gpr dst, X86Gpr src) {
    EmitOpPrefix(size, RegIdx(src), 0U, RegIdx(dst),
                 size == 1U && (RegIdx(dst) >= 4U || RegIdx(src) >= 4U));
    EmitByte(static_cast<uint8_t>(base_op + ((size == 1U) ? 0U : 1U)));
    return EmitModRm(3U, RegIdx(src), RegIdx(dst));
  }

  X86Asm& AluRegImm(uint8_t ext, uint8_t size, X86Gpr dst, int32_t imm) {
    EmitOpPrefix(size, 0U, 0U, RegIdx(dst), size == 1U && RegIdx(dst) >= 4U);
    if (size == 1U) {
      return EmitByte(0x80U).EmitModRm(3U, ext, RegIdx(dst)).EmitI8(static_cast<int8_t>(imm));
    }
    if (imm >= -128 && imm <= 127) {
      return EmitByte(0x83U).EmitModRm(3U, ext, RegIdx(dst)).EmitI8(static_cast<int8_t>(imm));
    }
    EmitByte(0x81U).EmitModRm(3U, ext, RegIdx(dst));
    return (size == 2U) ? EmitU16(static_cast<uint16_t>(imm)) : EmitI32(imm);
  }

  X86Asm& GrpUnary(uint8_t size, uint8_t ext, X86Gpr dst) {
    EmitOpPrefix(size, 0U, 0U, RegIdx(dst), size == 1U && RegIdx(dst) >= 4U);
    return EmitByte((size == 1U) ? 0xFEU : 0xFFU).EmitModRm(3U, ext, RegIdx(dst));
  }

  X86Asm& Grp3Unary(uint8_t size, uint8_t ext, X86Gpr dst) {
    EmitOpPrefix(size, 0U, 0U, RegIdx(dst), size == 1U && RegIdx(dst) >= 4U);
    return EmitByte((size == 1U) ? 0xF6U : 0xF7U).EmitModRm(3U, ext, RegIdx(dst));
  }

  X86Asm& ShiftImm(uint8_t size, uint8_t ext, X86Gpr dst, uint8_t count) {
    EmitOpPrefix(size, 0U, 0U, RegIdx(dst), size == 1U && RegIdx(dst) >= 4U);
    return EmitByte((size == 1U) ? 0xC0U : 0xC1U).EmitModRm(3U, ext, RegIdx(dst)).EmitByte(count);
  }

  X86Asm& ShiftCl(uint8_t size, uint8_t ext, X86Gpr dst) {
    EmitOpPrefix(size, 0U, 0U, RegIdx(dst), size == 1U && RegIdx(dst) >= 4U);
    return EmitByte((size == 1U) ? 0xD2U : 0xD3U).EmitModRm(3U, ext, RegIdx(dst));
  }

  X86Asm& StringOp(uint8_t base_op, uint8_t size) {
    if (size == 2U) {
      P66();
    } else if (size == 8U) {
      Rex(true, false, false, false);
    }
    return EmitByte(static_cast<uint8_t>(base_op + ((size == 1U) ? 0U : 1U)));
  }

  X86Asm& IoOp(uint8_t base_op, uint8_t size) {
    if (size == 2U) {
      P66();
    }
    return EmitByte(static_cast<uint8_t>(base_op + ((size == 1U) ? 0U : 1U)));
  }

  std::vector<uint8_t> buf_;
};

}  // namespace prism::test_asm
