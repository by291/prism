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
  X86Asm& Sysretq() { return Rex(true, false, false, false).EmitByte(0x0FU).EmitByte(0x07U); }
  X86Asm& Pushf() { return EmitByte(0x9CU); }
  X86Asm& Popf() { return EmitByte(0x9DU); }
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

  X86Asm& MovFromDr(X86Gpr gpr, uint8_t dr) {
    if (dr >= 8U || RegIdx(gpr) >= 8U) {
      Rex(false, dr >= 8U, false, RegIdx(gpr) >= 8U);
    }
    return EmitByte(0x0FU).EmitByte(0x21U).EmitModRm(3U, dr, RegIdx(gpr));
  }

  X86Asm& MovToDr(uint8_t dr, X86Gpr gpr) {
    if (dr >= 8U || RegIdx(gpr) >= 8U) {
      Rex(false, dr >= 8U, false, RegIdx(gpr) >= 8U);
    }
    return EmitByte(0x0FU).EmitByte(0x23U).EmitModRm(3U, dr, RegIdx(gpr));
  }

  X86Asm& MovToSreg(X86Seg seg, X86Gpr gpr) {
    if (RegIdx(gpr) >= 8U) {
      Rex(false, false, false, true);
    }
    return EmitByte(0x8EU).EmitModRm(3U, static_cast<uint8_t>(seg), RegIdx(gpr));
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

  // ---------------------------------------------------------------------------
  // System FP/state, MOVBE, CRC32, and cache hints
  // ---------------------------------------------------------------------------

  X86Asm& Clts() { return EmitByte(0x0FU).EmitByte(0x06U); }
  X86Asm& Emms() { return EmitByte(0x0FU).EmitByte(0x77U); }
  X86Asm& Fwait() { return EmitByte(0x9BU); }

  X86Asm& Fxsave(X86Gpr base, int32_t disp = 0, bool is_64 = false) {
    if (is_64 || RegIdx(base) >= 8U) {
      Rex(is_64, false, false, RegIdx(base) >= 8U);
    }
    return EmitByte(0x0FU).EmitByte(0xAEU).EmitMemBaseDisp(0U, RegIdx(base), disp);
  }

  X86Asm& Fxrstor(X86Gpr base, int32_t disp = 0, bool is_64 = false) {
    if (is_64 || RegIdx(base) >= 8U) {
      Rex(is_64, false, false, RegIdx(base) >= 8U);
    }
    return EmitByte(0x0FU).EmitByte(0xAEU).EmitMemBaseDisp(1U, RegIdx(base), disp);
  }

  X86Asm& Ldmxcsr(X86Gpr base, int32_t disp = 0) {
    if (RegIdx(base) >= 8U) {
      Rex(false, false, false, true);
    }
    return EmitByte(0x0FU).EmitByte(0xAEU).EmitMemBaseDisp(2U, RegIdx(base), disp);
  }

  X86Asm& Stmxcsr(X86Gpr base, int32_t disp = 0) {
    if (RegIdx(base) >= 8U) {
      Rex(false, false, false, true);
    }
    return EmitByte(0x0FU).EmitByte(0xAEU).EmitMemBaseDisp(3U, RegIdx(base), disp);
  }

  X86Asm& Prefetch(uint8_t hint, X86Gpr base, int32_t disp = 0) {
    if (RegIdx(base) >= 8U) {
      Rex(false, false, false, true);
    }
    return EmitByte(0x0FU).EmitByte(0x18U).EmitMemBaseDisp(hint & 7U, RegIdx(base), disp);
  }

  X86Asm& Movnti(uint8_t size, X86Gpr base, int32_t disp, X86Gpr src) {
    EmitOpPrefix(size == 8U ? 8U : 4U, RegIdx(src), 0U, RegIdx(base), false);
    return EmitByte(0x0FU).EmitByte(0xC3U).EmitMemBaseDisp(RegIdx(src), RegIdx(base), disp);
  }

  X86Asm& MovbeLoad(uint8_t size, X86Gpr dst, X86Gpr base, int32_t disp = 0) {
    EmitOpPrefix(size, RegIdx(dst), 0U, RegIdx(base), false);
    return EmitByte(0x0FU).EmitByte(0x38U).EmitByte(0xF0U).EmitMemBaseDisp(RegIdx(dst),
                                                                           RegIdx(base), disp);
  }

  X86Asm& MovbeStore(uint8_t size, X86Gpr base, int32_t disp, X86Gpr src) {
    EmitOpPrefix(size, RegIdx(src), 0U, RegIdx(base), false);
    return EmitByte(0x0FU).EmitByte(0x38U).EmitByte(0xF1U).EmitMemBaseDisp(RegIdx(src),
                                                                           RegIdx(base), disp);
  }

  X86Asm& Crc32Reg(uint8_t dst_size, uint8_t src_size, X86Gpr dst, X86Gpr src) {
    Repne();
    if (src_size == 2U && dst_size != 8U) {
      P66();
    }
    const bool w = (dst_size == 8U);
    const bool force = (src_size == 1U && RegIdx(src) >= 4U);
    if (w || RegIdx(dst) >= 8U || RegIdx(src) >= 8U || force) {
      Rex(w, RegIdx(dst) >= 8U, false, RegIdx(src) >= 8U);
    }
    EmitByte(0x0FU).EmitByte(0x38U).EmitByte(src_size == 1U ? 0xF0U : 0xF1U);
    return EmitModRm(3U, RegIdx(dst), RegIdx(src));
  }

  X86Asm& Crc32Mem(uint8_t dst_size, uint8_t src_size, X86Gpr dst, X86Gpr base, int32_t disp = 0) {
    Repne();
    if (src_size == 2U && dst_size != 8U) {
      P66();
    }
    const bool w = (dst_size == 8U);
    if (w || RegIdx(dst) >= 8U || RegIdx(base) >= 8U) {
      Rex(w, RegIdx(dst) >= 8U, false, RegIdx(base) >= 8U);
    }
    EmitByte(0x0FU).EmitByte(0x38U).EmitByte(src_size == 1U ? 0xF0U : 0xF1U);
    return EmitMemBaseDisp(RegIdx(dst), RegIdx(base), disp);
  }

  // ---------------------------------------------------------------------------
  // SSE / SSE2 / SSE3 / SSSE3 / SSE4.1 / SSE4.2 & MMX helpers
  // ---------------------------------------------------------------------------

  // Generic 2-byte `0F op` SIMD emitter (reg-reg).
  X86Asm& Simd0F(uint8_t pref, uint8_t op, uint8_t dst, uint8_t src, bool rex_w = false) {
    EmitSimdPrefix(pref, rex_w, dst, src);
    return EmitByte(0x0FU).EmitByte(op).EmitModRm(3U, dst, src);
  }

  // Generic 2-byte `0F op` SIMD emitter (reg-mem / mem-reg).
  X86Asm& Simd0FMem(uint8_t pref, uint8_t op, uint8_t reg, X86Gpr base, int32_t disp = 0,
                    bool rex_w = false) {
    EmitSimdPrefix(pref, rex_w, reg, RegIdx(base));
    return EmitByte(0x0FU).EmitByte(op).EmitMemBaseDisp(reg, RegIdx(base), disp);
  }

  // Generic 3-byte `0F 38 op` SIMD emitter (reg-reg and mem).
  X86Asm& Simd0F38(uint8_t pref, uint8_t op, uint8_t dst, uint8_t src, bool rex_w = false) {
    EmitSimdPrefix(pref, rex_w, dst, src);
    return EmitByte(0x0FU).EmitByte(0x38U).EmitByte(op).EmitModRm(3U, dst, src);
  }

  X86Asm& Simd0F38Mem(uint8_t pref, uint8_t op, uint8_t reg, X86Gpr base, int32_t disp = 0,
                      bool rex_w = false) {
    EmitSimdPrefix(pref, rex_w, reg, RegIdx(base));
    return EmitByte(0x0FU).EmitByte(0x38U).EmitByte(op).EmitMemBaseDisp(reg, RegIdx(base), disp);
  }

  // Generic 3-byte `0F 3A op` SIMD emitter with `imm8`.
  X86Asm& Simd0F3A(uint8_t pref, uint8_t op, uint8_t reg, uint8_t rm, uint8_t imm8,
                   bool rex_w = false) {
    EmitSimdPrefix(pref, rex_w, reg, rm);
    return EmitByte(0x0FU).EmitByte(0x3AU).EmitByte(op).EmitModRm(3U, reg, rm).EmitByte(imm8);
  }

  X86Asm& Simd0F3AMem(uint8_t pref, uint8_t op, uint8_t reg, X86Gpr base, int32_t disp,
                      uint8_t imm8, bool rex_w = false) {
    EmitSimdPrefix(pref, rex_w, reg, RegIdx(base));
    return EmitByte(0x0FU)
        .EmitByte(0x3AU)
        .EmitByte(op)
        .EmitMemBaseDisp(reg, RegIdx(base), disp)
        .EmitByte(imm8);
  }

  // Common named SSE/SSE2/SSE3/SSSE3/SSE4.1/SSE4.2 & MMX conveniences.
  X86Asm& Movaps(uint8_t dst, uint8_t src) { return Simd0F(0U, 0x28U, dst, src); }
  X86Asm& MovapsLoad(uint8_t dst, X86Gpr base, int32_t disp = 0) {
    return Simd0FMem(0U, 0x28U, dst, base, disp);
  }
  X86Asm& MovapsStore(X86Gpr base, int32_t disp, uint8_t src) {
    return Simd0FMem(0U, 0x29U, src, base, disp);
  }
  X86Asm& Movapd(uint8_t dst, uint8_t src) { return Simd0F(0x66U, 0x28U, dst, src); }
  X86Asm& MovupsLoad(uint8_t dst, X86Gpr base, int32_t disp = 0) {
    return Simd0FMem(0U, 0x10U, dst, base, disp);
  }
  X86Asm& MovupsStore(X86Gpr base, int32_t disp, uint8_t src) {
    return Simd0FMem(0U, 0x11U, src, base, disp);
  }
  X86Asm& Movdqa(uint8_t dst, uint8_t src) { return Simd0F(0x66U, 0x6FU, dst, src); }
  X86Asm& MovdqaLoad(uint8_t dst, X86Gpr base, int32_t disp = 0) {
    return Simd0FMem(0x66U, 0x6FU, dst, base, disp);
  }
  X86Asm& MovdqaStore(X86Gpr base, int32_t disp, uint8_t src) {
    return Simd0FMem(0x66U, 0x7FU, src, base, disp);
  }
  X86Asm& MovdquLoad(uint8_t dst, X86Gpr base, int32_t disp = 0) {
    return Simd0FMem(0xF3U, 0x6FU, dst, base, disp);
  }
  X86Asm& MovdquStore(X86Gpr base, int32_t disp, uint8_t src) {
    return Simd0FMem(0xF3U, 0x7FU, src, base, disp);
  }
  X86Asm& Movss(uint8_t dst, uint8_t src) { return Simd0F(0xF3U, 0x10U, dst, src); }
  X86Asm& Movsd(uint8_t dst, uint8_t src) { return Simd0F(0xF2U, 0x10U, dst, src); }
  X86Asm& MovdXmmFromGpr(uint8_t xmm, X86Gpr gpr, bool is_64 = false) {
    return Simd0F(0x66U, 0x6EU, xmm, RegIdx(gpr), is_64);
  }
  X86Asm& MovdGprFromXmm(X86Gpr gpr, uint8_t xmm, bool is_64 = false) {
    return Simd0F(0x66U, 0x7EU, xmm, RegIdx(gpr), is_64);
  }
  X86Asm& MovqXmmLoad(uint8_t dst, uint8_t src) { return Simd0F(0xF3U, 0x7EU, dst, src); }
  X86Asm& MovqMmFromGpr(uint8_t mm, X86Gpr gpr) { return Simd0F(0U, 0x6EU, mm, RegIdx(gpr), true); }
  X86Asm& MovqMmLoad(uint8_t dst, X86Gpr base, int32_t disp = 0) {
    return Simd0FMem(0U, 0x6FU, dst, base, disp);
  }
  X86Asm& MovqMmStore(X86Gpr base, int32_t disp, uint8_t src) {
    return Simd0FMem(0U, 0x7FU, src, base, disp);
  }

  X86Asm& Addps(uint8_t dst, uint8_t src) { return Simd0F(0U, 0x58U, dst, src); }
  X86Asm& Addpd(uint8_t dst, uint8_t src) { return Simd0F(0x66U, 0x58U, dst, src); }
  X86Asm& Addss(uint8_t dst, uint8_t src) { return Simd0F(0xF3U, 0x58U, dst, src); }
  X86Asm& Addsd(uint8_t dst, uint8_t src) { return Simd0F(0xF2U, 0x58U, dst, src); }
  X86Asm& Subss(uint8_t dst, uint8_t src) { return Simd0F(0xF3U, 0x5CU, dst, src); }
  X86Asm& Subsd(uint8_t dst, uint8_t src) { return Simd0F(0xF2U, 0x5CU, dst, src); }
  X86Asm& Mulss(uint8_t dst, uint8_t src) { return Simd0F(0xF3U, 0x59U, dst, src); }
  X86Asm& Mulsd(uint8_t dst, uint8_t src) { return Simd0F(0xF2U, 0x59U, dst, src); }
  X86Asm& Divss(uint8_t dst, uint8_t src) { return Simd0F(0xF3U, 0x5EU, dst, src); }
  X86Asm& Divsd(uint8_t dst, uint8_t src) { return Simd0F(0xF2U, 0x5EU, dst, src); }
  X86Asm& Sqrtss(uint8_t dst, uint8_t src) { return Simd0F(0xF3U, 0x51U, dst, src); }
  X86Asm& Sqrtsd(uint8_t dst, uint8_t src) { return Simd0F(0xF2U, 0x51U, dst, src); }
  X86Asm& Comiss(uint8_t dst, uint8_t src) { return Simd0F(0U, 0x2FU, dst, src); }
  X86Asm& Comisd(uint8_t dst, uint8_t src) { return Simd0F(0x66U, 0x2FU, dst, src); }
  X86Asm& Ucomiss(uint8_t dst, uint8_t src) { return Simd0F(0U, 0x2EU, dst, src); }
  X86Asm& Ucomisd(uint8_t dst, uint8_t src) { return Simd0F(0x66U, 0x2EU, dst, src); }
  X86Asm& Xorps(uint8_t dst, uint8_t src) { return Simd0F(0U, 0x57U, dst, src); }
  X86Asm& Pxor(uint8_t dst, uint8_t src) { return Simd0F(0x66U, 0xEFU, dst, src); }
  X86Asm& Por(uint8_t dst, uint8_t src) { return Simd0F(0x66U, 0xEBU, dst, src); }
  X86Asm& Pand(uint8_t dst, uint8_t src) { return Simd0F(0x66U, 0xDBU, dst, src); }
  X86Asm& Pandn(uint8_t dst, uint8_t src) { return Simd0F(0x66U, 0xDFU, dst, src); }
  X86Asm& Paddd(uint8_t dst, uint8_t src) { return Simd0F(0x66U, 0xFEU, dst, src); }
  X86Asm& PadddMm(uint8_t dst, uint8_t src) { return Simd0F(0U, 0xFEU, dst, src); }
  X86Asm& Paddq(uint8_t dst, uint8_t src) { return Simd0F(0x66U, 0xD4U, dst, src); }
  X86Asm& Psubd(uint8_t dst, uint8_t src) { return Simd0F(0x66U, 0xFAU, dst, src); }
  X86Asm& Pshufd(uint8_t dst, uint8_t src, uint8_t imm8) {
    return Simd0F(0x66U, 0x70U, dst, src).EmitByte(imm8);
  }
  X86Asm& Psrldq(uint8_t dst, uint8_t imm8) { return Simd0F(0x66U, 0x73U, 3U, dst).EmitByte(imm8); }
  X86Asm& Pslldq(uint8_t dst, uint8_t imm8) { return Simd0F(0x66U, 0x73U, 7U, dst).EmitByte(imm8); }
  X86Asm& Pshufb(uint8_t dst, uint8_t src) { return Simd0F38(0x66U, 0x00U, dst, src); }
  X86Asm& Ptest(uint8_t dst, uint8_t src) { return Simd0F38(0x66U, 0x17U, dst, src); }
  X86Asm& Pmulld(uint8_t dst, uint8_t src) { return Simd0F38(0x66U, 0x40U, dst, src); }
  X86Asm& Pcmpgtq(uint8_t dst, uint8_t src) { return Simd0F38(0x66U, 0x37U, dst, src); }
  X86Asm& Palignr(uint8_t dst, uint8_t src, uint8_t imm8) {
    return Simd0F3A(0x66U, 0x0FU, dst, src, imm8);
  }
  X86Asm& Roundss(uint8_t dst, uint8_t src, uint8_t imm8) {
    return Simd0F3A(0x66U, 0x0AU, dst, src, imm8);
  }
  X86Asm& Pinsrq(uint8_t dst, X86Gpr src, uint8_t imm8) {
    return Simd0F3A(0x66U, 0x22U, dst, RegIdx(src), imm8, true);
  }
  X86Asm& Pextrq(X86Gpr dst, uint8_t src, uint8_t imm8) {
    return Simd0F3A(0x66U, 0x16U, src, RegIdx(dst), imm8, true);
  }
  X86Asm& Pcmpistri(uint8_t dst, uint8_t src, uint8_t imm8) {
    return Simd0F3A(0x66U, 0x63U, dst, src, imm8);
  }
  X86Asm& Pcmpestri(uint8_t dst, uint8_t src, uint8_t imm8) {
    return Simd0F3A(0x66U, 0x61U, dst, src, imm8);
  }
  X86Asm& Cvtsi2sd(uint8_t dst, X86Gpr src, bool is_64 = true) {
    return Simd0F(0xF2U, 0x2AU, dst, RegIdx(src), is_64);
  }
  X86Asm& Cvttsd2si(X86Gpr dst, uint8_t src, bool is_64 = true) {
    return Simd0F(0xF2U, 0x2CU, RegIdx(dst), src, is_64);
  }

  // ---------------------------------------------------------------------------
  // x87 FPU (`D8..DF`) helpers
  // ---------------------------------------------------------------------------

  X86Asm& X87Mem(uint8_t esc, uint8_t reg_ext, X86Gpr base, int32_t disp = 0) {
    if (RegIdx(base) >= 8U) {
      Rex(false, false, false, true);
    }
    return EmitByte(esc).EmitMemBaseDisp(reg_ext, RegIdx(base), disp);
  }

  X86Asm& X87Reg(uint8_t esc, uint8_t modrm) { return EmitByte(esc).EmitByte(modrm); }

  X86Asm& FldMem32(X86Gpr base, int32_t disp = 0) { return X87Mem(0xD9U, 0U, base, disp); }
  X86Asm& FldMem64(X86Gpr base, int32_t disp = 0) { return X87Mem(0xDDU, 0U, base, disp); }
  X86Asm& FldMem80(X86Gpr base, int32_t disp = 0) { return X87Mem(0xDBU, 5U, base, disp); }
  X86Asm& FldSt(uint8_t st) { return X87Reg(0xD9U, static_cast<uint8_t>(0xC0U + (st & 7U))); }
  X86Asm& FstMem32(X86Gpr base, int32_t disp = 0) { return X87Mem(0xD9U, 2U, base, disp); }
  X86Asm& FstMem64(X86Gpr base, int32_t disp = 0) { return X87Mem(0xDDU, 2U, base, disp); }
  X86Asm& FstpMem32(X86Gpr base, int32_t disp = 0) { return X87Mem(0xD9U, 3U, base, disp); }
  X86Asm& FstpMem64(X86Gpr base, int32_t disp = 0) { return X87Mem(0xDDU, 3U, base, disp); }
  X86Asm& FstpMem80(X86Gpr base, int32_t disp = 0) { return X87Mem(0xDBU, 7U, base, disp); }
  X86Asm& FstpSt(uint8_t st) { return X87Reg(0xDDU, static_cast<uint8_t>(0xD8U + (st & 7U))); }
  X86Asm& FildMem16(X86Gpr base, int32_t disp = 0) { return X87Mem(0xDFU, 0U, base, disp); }
  X86Asm& FildMem32(X86Gpr base, int32_t disp = 0) { return X87Mem(0xDBU, 0U, base, disp); }
  X86Asm& FildMem64(X86Gpr base, int32_t disp = 0) { return X87Mem(0xDFU, 5U, base, disp); }
  X86Asm& FistpMem16(X86Gpr base, int32_t disp = 0) { return X87Mem(0xDFU, 3U, base, disp); }
  X86Asm& FistpMem32(X86Gpr base, int32_t disp = 0) { return X87Mem(0xDBU, 3U, base, disp); }
  X86Asm& FistpMem64(X86Gpr base, int32_t disp = 0) { return X87Mem(0xDFU, 7U, base, disp); }
  X86Asm& FisttpMem16(X86Gpr base, int32_t disp = 0) { return X87Mem(0xDFU, 1U, base, disp); }
  X86Asm& FisttpMem32(X86Gpr base, int32_t disp = 0) { return X87Mem(0xDBU, 1U, base, disp); }
  X86Asm& FisttpMem64(X86Gpr base, int32_t disp = 0) { return X87Mem(0xDDU, 1U, base, disp); }
  X86Asm& FaddMem64(X86Gpr base, int32_t disp = 0) { return X87Mem(0xDCU, 0U, base, disp); }
  X86Asm& FaddSt0(uint8_t st) { return X87Reg(0xD8U, static_cast<uint8_t>(0xC0U + (st & 7U))); }
  X86Asm& Faddp(uint8_t st = 1U) { return X87Reg(0xDEU, static_cast<uint8_t>(0xC0U + (st & 7U))); }
  X86Asm& FmulMem64(X86Gpr base, int32_t disp = 0) { return X87Mem(0xDCU, 1U, base, disp); }
  X86Asm& FmulSt0(uint8_t st) { return X87Reg(0xD8U, static_cast<uint8_t>(0xC8U + (st & 7U))); }
  X86Asm& Fmulp(uint8_t st = 1U) { return X87Reg(0xDEU, static_cast<uint8_t>(0xC8U + (st & 7U))); }
  X86Asm& Fxch(uint8_t st = 1U) { return X87Reg(0xD9U, static_cast<uint8_t>(0xC8U + (st & 7U))); }
  X86Asm& Fcomi(uint8_t st) { return X87Reg(0xDBU, static_cast<uint8_t>(0xF0U + (st & 7U))); }
  X86Asm& Fcomip(uint8_t st) { return X87Reg(0xDFU, static_cast<uint8_t>(0xF0U + (st & 7U))); }
  X86Asm& Fucomi(uint8_t st) { return X87Reg(0xDBU, static_cast<uint8_t>(0xE8U + (st & 7U))); }
  X86Asm& Fucomip(uint8_t st) { return X87Reg(0xDFU, static_cast<uint8_t>(0xE8U + (st & 7U))); }
  X86Asm& Fcmov(uint8_t cc, uint8_t st) {
    const uint8_t esc = (cc < 4U) ? 0xDAU : 0xDBU;
    return X87Reg(esc, static_cast<uint8_t>(0xC0U | ((cc & 3U) << 3) | (st & 7U)));
  }
  X86Asm& Fsqrt() { return X87Reg(0xD9U, 0xFAU); }
  X86Asm& Fchs() { return X87Reg(0xD9U, 0xE0U); }
  X86Asm& Fabs() { return X87Reg(0xD9U, 0xE1U); }
  X86Asm& Frndint() { return X87Reg(0xD9U, 0xFCU); }
  X86Asm& Fprem() { return X87Reg(0xD9U, 0xF8U); }
  X86Asm& Fprem1() { return X87Reg(0xD9U, 0xF5U); }
  X86Asm& Fsin() { return X87Reg(0xD9U, 0xFEU); }
  X86Asm& Fcos() { return X87Reg(0xD9U, 0xFFU); }
  X86Asm& Fsincos() { return X87Reg(0xD9U, 0xFBU); }
  X86Asm& Fyl2x() { return X87Reg(0xD9U, 0xF1U); }
  X86Asm& Fld1() { return X87Reg(0xD9U, 0xE8U); }
  X86Asm& Fldpi() { return X87Reg(0xD9U, 0xEBU); }
  X86Asm& Fldz() { return X87Reg(0xD9U, 0xEEU); }
  X86Asm& Fninit() { return X87Reg(0xDBU, 0xE3U); }
  X86Asm& Fnclex() { return X87Reg(0xDBU, 0xE2U); }
  X86Asm& Fnop() { return X87Reg(0xD9U, 0xD0U); }
  X86Asm& Fldcw(X86Gpr base, int32_t disp = 0) { return X87Mem(0xD9U, 5U, base, disp); }
  X86Asm& Fnstcw(X86Gpr base, int32_t disp = 0) { return X87Mem(0xD9U, 7U, base, disp); }
  X86Asm& FnstswMem(X86Gpr base, int32_t disp = 0) { return X87Mem(0xDDU, 7U, base, disp); }
  X86Asm& FnstswAx() { return X87Reg(0xDFU, 0xE0U); }
  X86Asm& Fnsave(X86Gpr base, int32_t disp = 0) { return X87Mem(0xDDU, 6U, base, disp); }
  X86Asm& Frstor(X86Gpr base, int32_t disp = 0) { return X87Mem(0xDDU, 4U, base, disp); }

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

  void EmitSimdPrefix(uint8_t pref, bool rex_w, uint8_t reg, uint8_t rm) {
    if (pref != 0U) {
      EmitByte(pref);
    }
    const bool r = reg >= 8U;
    const bool b = rm >= 8U;
    if (rex_w || r || b) {
      Rex(rex_w, r, false, b);
    }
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
