// =============================================================================
// tests/unit/test_x86_frontend.cpp — Unit Tests for x86_64 Decoder & Assembler
// =============================================================================

#include <gtest/gtest.h>

#include <array>
#include <atomic>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <vector>

#include "common/x86_asm.hpp"
#include "core/arch/x86_64/x86_defs.hpp"
#include "core/arch/x86_64/x86_flags.hpp"
#include "core/arch/x86_64/x86_fp_helpers.hpp"
#include "core/arch/x86_64/x86_mmu.hpp"
#include "core/arch/x86_64/x86_runtime_helpers.hpp"
#include "core/arch/x86_64/x86_sysregs.hpp"
#include "core/arch/x86_64/x86_trap.hpp"
#include "core/cpu/cpu_state.hpp"
#include "core/io_port_device.hpp"
#include "core/mmu/address_space.hpp"
#include "core/mmu/io_port_space.hpp"
#include "core/mmu/soft_tlb.hpp"
#include "jit/backend/code_cache.hpp"
#include "jit/backend/jit_backend.hpp"
#include "jit/backend/jit_target.hpp"
#include "jit/backend/jit_trampoline.hpp"
#include "jit/frontend/x86_64/x86_decoder.hpp"
#include "jit/frontend/x86_64/x86_flag_liveness.hpp"
#include "jit/frontend/x86_64/x86_translator.hpp"
#include "jit/frontend/x86_64/x86_translator_internal.hpp"
#include "jit/ir/ir_builder.hpp"
#include "jit/ir/ir_interpreter.hpp"
#include "jit/ir/ir_optimizer.hpp"
#include "jit/ir/ir_verifier.hpp"

namespace {

using prism::DecodeX86Insn;
using prism::X86DecodedInsn;
using prism::X86DecodeStatus;
using prism::X86ExecMode;
using prism::X86Gpr;
using prism::X86OpcodeMap;
using prism::X86OperandForm;
using prism::X86OpKind;
using prism::X86Seg;
using prism::test_asm::X86Asm;

X86DecodedInsn Decode(std::initializer_list<uint8_t> bytes,
                      X86ExecMode mode = X86ExecMode::LONG_64) {
  std::vector<uint8_t> buf(bytes);
  return DecodeX86Insn(buf.data(), buf.size(), mode);
}

X86DecodedInsn DecodeVec(const std::vector<uint8_t>& bytes,
                         X86ExecMode mode = X86ExecMode::LONG_64) {
  return DecodeX86Insn(bytes.data(), bytes.size(), mode);
}

TEST(X86DecoderTest, PrefixesRexModRmSibRipRelLimitsAndOpcodeMaps) {
  // --- 1-byte opcodes: NOP / PAUSE / XCHG / RET / PUSH / POP / MOV imm64 ---
  {
    const auto d = Decode({0x90});
    EXPECT_EQ(d.status, X86DecodeStatus::OK);
    EXPECT_EQ(d.op, X86OpKind::NOP);
    EXPECT_EQ(d.map, X86OpcodeMap::ONE_BYTE);
    EXPECT_EQ(d.length, 1U);
    EXPECT_FALSE(d.prefixes.has_rex);
  }
  {
    // REX.W + 0x90 (without REX.B) is still NOP in 64-bit mode.
    const auto d = Decode({0x48, 0x90});
    EXPECT_EQ(d.status, X86DecodeStatus::OK);
    EXPECT_EQ(d.op, X86OpKind::NOP);
    EXPECT_EQ(d.length, 2U);
    EXPECT_TRUE(d.prefixes.has_rex);
    EXPECT_TRUE(d.prefixes.rex_w);
  }
  {
    // REX.B + 0x90 is XCHG R8D, EAX (not NOP).
    const auto d = Decode({0x41, 0x90});
    EXPECT_EQ(d.status, X86DecodeStatus::OK);
    EXPECT_EQ(d.op, X86OpKind::XCHG);
    EXPECT_EQ(d.operand_form, X86OperandForm::TWO_REGS);
    EXPECT_EQ(d.reg, 8U);
    EXPECT_EQ(d.rm, 0U);
    EXPECT_EQ(d.op_size, 4U);
    EXPECT_EQ(d.length, 2U);
  }
  {
    const auto d = Decode({0xF3, 0x90});
    EXPECT_EQ(d.status, X86DecodeStatus::OK);
    EXPECT_EQ(d.op, X86OpKind::PAUSE);
    EXPECT_EQ(d.length, 2U);
    EXPECT_TRUE(d.prefixes.rep);
  }
  {
    const auto d = Decode({0xC3});
    EXPECT_EQ(d.status, X86DecodeStatus::OK);
    EXPECT_EQ(d.op, X86OpKind::RET);
    EXPECT_EQ(d.op_size, 8U);
    EXPECT_EQ(d.length, 1U);
  }
  {
    const auto d = Decode({0xC2, 0x10, 0x00});
    EXPECT_EQ(d.status, X86DecodeStatus::OK);
    EXPECT_EQ(d.op, X86OpKind::RET);
    EXPECT_TRUE(d.has_imm);
    EXPECT_EQ(d.imm_size, 2U);
    EXPECT_EQ(d.imm, 0x10ULL);
    EXPECT_EQ(d.length, 3U);
  }
  {
    const auto d = Decode({0x41, 0x54});  // PUSH R12
    EXPECT_EQ(d.status, X86DecodeStatus::OK);
    EXPECT_EQ(d.op, X86OpKind::PUSH);
    EXPECT_EQ(d.reg, 12U);
    EXPECT_EQ(d.op_size, 8U);
    EXPECT_EQ(d.length, 2U);
  }
  {
    const auto d = Decode({0x66, 0x58});  // POP AX
    EXPECT_EQ(d.status, X86DecodeStatus::OK);
    EXPECT_EQ(d.op, X86OpKind::POP);
    EXPECT_EQ(d.reg, 0U);
    EXPECT_EQ(d.op_size, 2U);
    EXPECT_EQ(d.length, 2U);
  }
  {
    // MOV R11, 0x0123456789ABCDEF
    const auto d = Decode({0x49, 0xBB, 0xEF, 0xCD, 0xAB, 0x89, 0x67, 0x45, 0x23, 0x01});
    EXPECT_EQ(d.status, X86DecodeStatus::OK);
    EXPECT_EQ(d.op, X86OpKind::MOV);
    EXPECT_EQ(d.operand_form, X86OperandForm::REG_IMM);
    EXPECT_EQ(d.reg, 11U);
    EXPECT_EQ(d.op_size, 8U);
    EXPECT_TRUE(d.has_imm);
    EXPECT_EQ(d.imm_size, 8U);
    EXPECT_EQ(d.imm, 0x0123'4567'89AB'CDEFULL);
    EXPECT_EQ(d.length, 10U);
  }
  {
    // MOV AL, moffs64 (A0) and 0x67 32-bit moffs32 variant.
    const auto d64 = Decode({0xA0, 0x88, 0x77, 0x66, 0x55, 0x44, 0x33, 0x22, 0x11});
    EXPECT_EQ(d64.status, X86DecodeStatus::OK);
    EXPECT_EQ(d64.op, X86OpKind::MOV);
    EXPECT_EQ(d64.operand_form, X86OperandForm::MOFFS_TO_ACC);
    EXPECT_FALSE(d64.has_modrm);
    EXPECT_FALSE(d64.dst_is_mem);
    EXPECT_EQ(d64.op_size, 1U);
    EXPECT_EQ(d64.addr_size, 8U);
    EXPECT_EQ(d64.imm_size, 8U);
    EXPECT_EQ(d64.imm, 0x1122'3344'5566'7788ULL);
    EXPECT_EQ(d64.length, 9U);

    const auto d32 = Decode({0x67, 0xA0, 0x44, 0x33, 0x22, 0x11});
    EXPECT_EQ(d32.status, X86DecodeStatus::OK);
    EXPECT_EQ(d32.op, X86OpKind::MOV);
    EXPECT_EQ(d32.operand_form, X86OperandForm::MOFFS_TO_ACC);
    EXPECT_FALSE(d32.dst_is_mem);
    EXPECT_TRUE(d32.prefixes.p67);
    EXPECT_EQ(d32.op_size, 1U);
    EXPECT_EQ(d32.addr_size, 4U);
    EXPECT_EQ(d32.imm_size, 4U);
    EXPECT_EQ(d32.imm, 0x1122'3344ULL);
    EXPECT_EQ(d32.length, 6U);
  }
  {
    // MOV RAX, moffs64 (A1) and 0x67 32-bit moffs32 variant.
    const auto d = Decode({0x48, 0xA1, 0x88, 0x77, 0x66, 0x55, 0x44, 0x33, 0x22, 0x11});
    EXPECT_EQ(d.status, X86DecodeStatus::OK);
    EXPECT_EQ(d.op, X86OpKind::MOV);
    EXPECT_EQ(d.operand_form, X86OperandForm::MOFFS_TO_ACC);
    EXPECT_FALSE(d.dst_is_mem);
    EXPECT_EQ(d.op_size, 8U);
    EXPECT_EQ(d.addr_size, 8U);
    EXPECT_EQ(d.imm_size, 8U);
    EXPECT_EQ(d.imm, 0x1122'3344'5566'7788ULL);
    EXPECT_EQ(d.length, 10U);

    const auto d32 = Decode({0x67, 0xA1, 0x78, 0x56, 0x34, 0x12});
    EXPECT_EQ(d32.status, X86DecodeStatus::OK);
    EXPECT_EQ(d32.op, X86OpKind::MOV);
    EXPECT_EQ(d32.operand_form, X86OperandForm::MOFFS_TO_ACC);
    EXPECT_FALSE(d32.dst_is_mem);
    EXPECT_TRUE(d32.prefixes.p67);
    EXPECT_EQ(d32.op_size, 4U);
    EXPECT_EQ(d32.addr_size, 4U);
    EXPECT_EQ(d32.imm_size, 4U);
    EXPECT_EQ(d32.imm, 0x1234'5678ULL);
    EXPECT_EQ(d32.length, 6U);
  }
  {
    // MOV moffs64, AL (A2) and 0x67 moffs32, AL: non-ModRM store must preserve `dst_is_mem`.
    const auto d64 = Decode({0xA2, 0xEF, 0xCD, 0xAB, 0x89, 0x67, 0x45, 0x23, 0x01});
    EXPECT_EQ(d64.status, X86DecodeStatus::OK);
    EXPECT_EQ(d64.op, X86OpKind::MOV);
    EXPECT_EQ(d64.operand_form, X86OperandForm::ACC_TO_MOFFS);
    EXPECT_FALSE(d64.has_modrm);
    EXPECT_TRUE(d64.dst_is_mem);
    EXPECT_EQ(d64.op_size, 1U);
    EXPECT_EQ(d64.addr_size, 8U);
    EXPECT_EQ(d64.imm_size, 8U);
    EXPECT_EQ(d64.imm, 0x0123'4567'89AB'CDEFULL);
    EXPECT_EQ(d64.length, 9U);

    const auto d32 = Decode({0x67, 0xA2, 0xDD, 0xCC, 0xBB, 0xAA});
    EXPECT_EQ(d32.status, X86DecodeStatus::OK);
    EXPECT_EQ(d32.op, X86OpKind::MOV);
    EXPECT_EQ(d32.operand_form, X86OperandForm::ACC_TO_MOFFS);
    EXPECT_TRUE(d32.dst_is_mem);
    EXPECT_TRUE(d32.prefixes.p67);
    EXPECT_EQ(d32.op_size, 1U);
    EXPECT_EQ(d32.addr_size, 4U);
    EXPECT_EQ(d32.imm_size, 4U);
    EXPECT_EQ(d32.imm, 0xAABB'CCDDULL);
    EXPECT_EQ(d32.length, 6U);
  }
  {
    // MOV moffs64, RAX (A3) and 0x67 moffs32, RAX: non-ModRM store must preserve `dst_is_mem`.
    const auto d64 = Decode({0x48, 0xA3, 0x88, 0x77, 0x66, 0x55, 0x44, 0x33, 0x22, 0x11});
    EXPECT_EQ(d64.status, X86DecodeStatus::OK);
    EXPECT_EQ(d64.op, X86OpKind::MOV);
    EXPECT_EQ(d64.operand_form, X86OperandForm::ACC_TO_MOFFS);
    EXPECT_FALSE(d64.has_modrm);
    EXPECT_TRUE(d64.dst_is_mem);
    EXPECT_EQ(d64.op_size, 8U);
    EXPECT_EQ(d64.addr_size, 8U);
    EXPECT_EQ(d64.imm_size, 8U);
    EXPECT_EQ(d64.imm, 0x1122'3344'5566'7788ULL);
    EXPECT_EQ(d64.length, 10U);

    const auto d32 = Decode({0x67, 0x48, 0xA3, 0x04, 0x03, 0x02, 0x01});
    EXPECT_EQ(d32.status, X86DecodeStatus::OK);
    EXPECT_EQ(d32.op, X86OpKind::MOV);
    EXPECT_EQ(d32.operand_form, X86OperandForm::ACC_TO_MOFFS);
    EXPECT_TRUE(d32.dst_is_mem);
    EXPECT_TRUE(d32.prefixes.p67);
    EXPECT_EQ(d32.op_size, 8U);
    EXPECT_EQ(d32.addr_size, 4U);
    EXPECT_EQ(d32.imm_size, 4U);
    EXPECT_EQ(d32.imm, 0x0102'0304ULL);
    EXPECT_EQ(d32.length, 7U);
  }

  // --- 2-byte 0F opcode map ---
  {
    // JZ rel32 (-16)
    const auto d = Decode({0x0F, 0x84, 0xF0, 0xFF, 0xFF, 0xFF});
    EXPECT_EQ(d.status, X86DecodeStatus::OK);
    EXPECT_EQ(d.op, X86OpKind::JCC);
    EXPECT_EQ(d.map, X86OpcodeMap::TWO_BYTE_0F);
    EXPECT_EQ(d.cc, 4U);
    EXPECT_EQ(d.disp, -16);
    EXPECT_EQ(d.disp_size, 4U);
    EXPECT_EQ(d.length, 6U);
  }
  {
    // IMUL R9, R10
    const auto d = Decode({0x4D, 0x0F, 0xAF, 0xCA});
    EXPECT_EQ(d.status, X86DecodeStatus::OK);
    EXPECT_EQ(d.op, X86OpKind::IMUL);
    EXPECT_EQ(d.operand_form, X86OperandForm::REG_RM);
    EXPECT_EQ(d.reg, 9U);
    EXPECT_EQ(d.rm, 10U);
    EXPECT_EQ(d.op_size, 8U);
    EXPECT_EQ(d.length, 4U);
  }
  {
    // MOVZX RAX, byte ptr [RBX]
    const auto d = Decode({0x48, 0x0F, 0xB6, 0x03});
    EXPECT_EQ(d.status, X86DecodeStatus::OK);
    EXPECT_EQ(d.op, X86OpKind::MOVZX);
    EXPECT_EQ(d.op_size, 8U);
    EXPECT_EQ(d.src_size, 1U);
    EXPECT_TRUE(d.is_mem);
    EXPECT_FALSE(d.dst_is_mem);
    EXPECT_EQ(d.mem_base, 3U);
    EXPECT_EQ(d.length, 4U);
  }
  {
    // MOVSX EAX, word ptr [RCX]
    const auto d = Decode({0x0F, 0xBF, 0x01});
    EXPECT_EQ(d.status, X86DecodeStatus::OK);
    EXPECT_EQ(d.op, X86OpKind::MOVSX);
    EXPECT_EQ(d.op_size, 4U);
    EXPECT_EQ(d.src_size, 2U);
    EXPECT_EQ(d.length, 3U);
  }
  {
    // MOVSXD R14, R15D
    const auto d = Decode({0x4D, 0x63, 0xF7});
    EXPECT_EQ(d.status, X86DecodeStatus::OK);
    EXPECT_EQ(d.op, X86OpKind::MOVSXD);
    EXPECT_EQ(d.op_size, 8U);
    EXPECT_EQ(d.src_size, 4U);
    EXPECT_EQ(d.reg, 14U);
    EXPECT_EQ(d.rm, 15U);
    EXPECT_EQ(d.length, 3U);
  }
  {
    // CMOVNE RAX, RCX
    const auto d = Decode({0x48, 0x0F, 0x45, 0xC1});
    EXPECT_EQ(d.status, X86DecodeStatus::OK);
    EXPECT_EQ(d.op, X86OpKind::CMOVCC);
    EXPECT_EQ(d.cc, 5U);
    EXPECT_EQ(d.op_size, 8U);
    EXPECT_EQ(d.length, 4U);
  }
  {
    // SETL [RDI]
    const auto d = Decode({0x0F, 0x9C, 0x07});
    EXPECT_EQ(d.status, X86DecodeStatus::OK);
    EXPECT_EQ(d.op, X86OpKind::SETCC);
    EXPECT_EQ(d.cc, 12U);
    EXPECT_EQ(d.op_size, 1U);
    EXPECT_TRUE(d.dst_is_mem);
    EXPECT_EQ(d.length, 3U);
  }
  {
    // LOCK CMPXCHG [RDI], RSI
    const auto d = Decode({0xF0, 0x48, 0x0F, 0xB1, 0x37});
    EXPECT_EQ(d.status, X86DecodeStatus::OK);
    EXPECT_EQ(d.op, X86OpKind::CMPXCHG);
    EXPECT_TRUE(d.prefixes.lock);
    EXPECT_TRUE(d.dst_is_mem);
    EXPECT_EQ(d.reg, 6U);
    EXPECT_EQ(d.mem_base, 7U);
    EXPECT_EQ(d.op_size, 8U);
    EXPECT_EQ(d.length, 5U);
  }
  {
    // XADD [RDI], EAX
    const auto d = Decode({0x0F, 0xC1, 0x07});
    EXPECT_EQ(d.status, X86DecodeStatus::OK);
    EXPECT_EQ(d.op, X86OpKind::XADD);
    EXPECT_TRUE(d.dst_is_mem);
    EXPECT_EQ(d.op_size, 4U);
    EXPECT_EQ(d.length, 3U);
  }
  {
    // System 2-byte opcodes: SYSCALL, SYSRET, CPUID, WRMSR, RDMSR, RDTSC.
    EXPECT_EQ(Decode({0x0F, 0x05}).op, X86OpKind::SYSCALL);
    EXPECT_EQ(Decode({0x0F, 0x07}).op, X86OpKind::SYSRET);
    EXPECT_EQ(Decode({0x0F, 0xA2}).op, X86OpKind::CPUID);
    EXPECT_EQ(Decode({0x0F, 0x30}).op, X86OpKind::WRMSR);
    EXPECT_EQ(Decode({0x0F, 0x32}).op, X86OpKind::RDMSR);
    EXPECT_EQ(Decode({0x0F, 0x31}).op, X86OpKind::RDTSC);
  }
  {
    // MOV RAX, CR3 and MOV CR8, RBX
    const auto d1 = Decode({0x0F, 0x20, 0xD8});
    EXPECT_EQ(d1.status, X86DecodeStatus::OK);
    EXPECT_EQ(d1.op, X86OpKind::MOV_FROM_CR);
    EXPECT_EQ(d1.operand_form, X86OperandForm::REG_CR);
    EXPECT_EQ(d1.reg, 3U);
    EXPECT_EQ(d1.rm, 0U);
    EXPECT_EQ(d1.op_size, 8U);
    EXPECT_EQ(d1.length, 3U);

    const auto d2 = Decode({0x44, 0x0F, 0x22, 0xC3});
    EXPECT_EQ(d2.status, X86DecodeStatus::OK);
    EXPECT_EQ(d2.op, X86OpKind::MOV_TO_CR);
    EXPECT_EQ(d2.operand_form, X86OperandForm::CR_REG);
    EXPECT_EQ(d2.reg, 8U);
    EXPECT_EQ(d2.rm, 3U);
    EXPECT_EQ(d2.length, 4U);
  }
  {
    // 0F 01: LGDT, LIDT, SGDT, SIDT, INVLPG, SWAPGS, STAC, CLAC, RDTSCP.
    EXPECT_EQ(Decode({0x0F, 0x01, 0x00}).op, X86OpKind::SGDT);
    EXPECT_EQ(Decode({0x0F, 0x01, 0x08}).op, X86OpKind::SIDT);
    EXPECT_EQ(Decode({0x0F, 0x01, 0x10}).op, X86OpKind::LGDT);
    EXPECT_EQ(Decode({0x0F, 0x01, 0x18}).op, X86OpKind::LIDT);
    EXPECT_EQ(Decode({0x0F, 0x01, 0x38}).op, X86OpKind::INVLPG);
    EXPECT_EQ(Decode({0x0F, 0x01, 0xF8}).op, X86OpKind::SWAPGS);
    EXPECT_EQ(Decode({0x0F, 0x01, 0xF9}).op, X86OpKind::RDTSCP);
    EXPECT_EQ(Decode({0x0F, 0x01, 0xCA}).op, X86OpKind::CLAC);
    EXPECT_EQ(Decode({0x0F, 0x01, 0xCB}).op, X86OpKind::STAC);
  }
  {
    // Multi-byte NOP (0F 1F /0) and CET ENDBR64 (F3 0F 1E FA).
    const auto d_nop = Decode({0x66, 0x0F, 0x1F, 0x84, 0x00, 0x00, 0x00, 0x00, 0x00});
    EXPECT_EQ(d_nop.status, X86DecodeStatus::OK);
    EXPECT_EQ(d_nop.op, X86OpKind::NOP);
    EXPECT_EQ(d_nop.length, 9U);

    const auto d_endbr = Decode({0xF3, 0x0F, 0x1E, 0xFA});
    EXPECT_EQ(d_endbr.status, X86DecodeStatus::OK);
    EXPECT_EQ(d_endbr.op, X86OpKind::NOP);
    EXPECT_EQ(d_endbr.length, 4U);
  }

  // --- 3-byte opcode maps (0F 38 / 0F 3A) & mandatory F3 0F ops ---
  {
    // MOVBE R8, qword ptr [R9 + 0x10] (0F 38 F0)
    const auto d = Decode({0x4D, 0x0F, 0x38, 0xF0, 0x41, 0x10});
    EXPECT_EQ(d.status, X86DecodeStatus::OK);
    EXPECT_EQ(d.op, X86OpKind::MOVBE);
    EXPECT_EQ(d.map, X86OpcodeMap::THREE_BYTE_0F38);
    EXPECT_EQ(d.operand_form, X86OperandForm::REG_RM);
    EXPECT_FALSE(d.dst_is_mem);
    EXPECT_EQ(d.reg, 8U);
    EXPECT_EQ(d.mem_base, 9U);
    EXPECT_EQ(d.disp, 0x10);
    EXPECT_EQ(d.op_size, 8U);
    EXPECT_EQ(d.length, 6U);
  }
  {
    // MOVBE word ptr [RAX], CX (66 0F 38 F1)
    const auto d = Decode({0x66, 0x0F, 0x38, 0xF1, 0x08});
    EXPECT_EQ(d.status, X86DecodeStatus::OK);
    EXPECT_EQ(d.op, X86OpKind::MOVBE);
    EXPECT_EQ(d.map, X86OpcodeMap::THREE_BYTE_0F38);
    EXPECT_EQ(d.operand_form, X86OperandForm::RM_REG);
    EXPECT_TRUE(d.dst_is_mem);
    EXPECT_EQ(d.op_size, 2U);
    EXPECT_EQ(d.length, 5U);
    // Register form of MOVBE is #UD, and F2 0F 38 F0 decodes as CRC32 (not MOVBE); F3 is #UD.
    EXPECT_EQ(Decode({0x0F, 0x38, 0xF0, 0xC0}).status, X86DecodeStatus::INVALID_UD);
    const auto d_crc = Decode({0xF2, 0x0F, 0x38, 0xF0, 0x00});
    EXPECT_EQ(d_crc.status, X86DecodeStatus::OK);
    EXPECT_EQ(d_crc.op, X86OpKind::CRC32);
    EXPECT_EQ(Decode({0xF3, 0x0F, 0x38, 0xF0, 0x00}).status, X86DecodeStatus::INVALID_UD);
  }
  {
    // 0F 3A map is wired cleanly and reports THREE_BYTE_0F3A.
    const auto d = Decode({0x0F, 0x3A, 0x00, 0xC0, 0x00});
    EXPECT_EQ(d.status, X86DecodeStatus::INVALID_UD);
    EXPECT_EQ(d.map, X86OpcodeMap::THREE_BYTE_0F3A);
  }
  {
    // POPCNT, TZCNT, LZCNT (F3 mandatory prefix).
    const auto d_popcnt = Decode({0xF3, 0x48, 0x0F, 0xB8, 0xC3});
    EXPECT_EQ(d_popcnt.status, X86DecodeStatus::OK);
    EXPECT_EQ(d_popcnt.op, X86OpKind::POPCNT);
    EXPECT_EQ(d_popcnt.op_size, 8U);
    EXPECT_EQ(d_popcnt.reg, 0U);
    EXPECT_EQ(d_popcnt.rm, 3U);
    EXPECT_EQ(d_popcnt.length, 5U);

    EXPECT_EQ(Decode({0x0F, 0xB8, 0xC3}).status, X86DecodeStatus::INVALID_UD);
    EXPECT_EQ(Decode({0xF3, 0x0F, 0xBC, 0xC3}).op, X86OpKind::TZCNT);
    EXPECT_EQ(Decode({0x0F, 0xBC, 0xC3}).op, X86OpKind::BSF);
    EXPECT_EQ(Decode({0xF3, 0x0F, 0xBD, 0xC3}).op, X86OpKind::LZCNT);
    EXPECT_EQ(Decode({0x0F, 0xBD, 0xC3}).op, X86OpKind::BSR);
  }

  // --- ModR/M + SIB + RIP-relative + R8..R15 ---
  {
    // MOV R14, [R12 + R13*8 + 0x12345678]
    // REX = 0x4F (W=1, R=1, X=1, B=1), ModRM = 0xB4 (mod=2, reg=6->14, rm=4->SIB),
    // SIB = 0xEC (scale=3->8, index=5->13, base=4->12).
    const auto d = Decode({0x4F, 0x8B, 0xB4, 0xEC, 0x78, 0x56, 0x34, 0x12});
    EXPECT_EQ(d.status, X86DecodeStatus::OK);
    EXPECT_EQ(d.op, X86OpKind::MOV);
    EXPECT_EQ(d.reg, 14U);
    EXPECT_TRUE(d.is_mem);
    EXPECT_FALSE(d.is_rip_rel);
    EXPECT_TRUE(d.has_base);
    EXPECT_TRUE(d.has_index);
    EXPECT_EQ(d.mem_base, 12U);
    EXPECT_EQ(d.mem_index, 13U);
    EXPECT_EQ(d.mem_scale, 8U);
    EXPECT_EQ(d.disp, 0x1234'5678);
    EXPECT_EQ(d.disp_size, 4U);
    EXPECT_EQ(d.length, 8U);
  }
  {
    // MOV RAX, [R12] — raw_rm=4 triggers SIB even with REX.B=1; raw_index=4 & !REX.X => no index.
    const auto d = Decode({0x49, 0x8B, 0x04, 0x24});
    EXPECT_EQ(d.status, X86DecodeStatus::OK);
    EXPECT_TRUE(d.is_mem);
    EXPECT_TRUE(d.has_base);
    EXPECT_FALSE(d.has_index);
    EXPECT_EQ(d.mem_base, 12U);
    EXPECT_EQ(d.disp, 0);
    EXPECT_EQ(d.length, 4U);
  }
  {
    // MOV RAX, [R12*2 + disp32] — raw_index=4 WITH REX.X=1 selects R12; raw_base=5, mod=0 =>
    // disp32.
    const auto d = Decode({0x4A, 0x8B, 0x04, 0x65, 0xFC, 0xFF, 0xFF, 0xFF});
    EXPECT_EQ(d.status, X86DecodeStatus::OK);
    EXPECT_TRUE(d.is_mem);
    EXPECT_FALSE(d.has_base);
    EXPECT_TRUE(d.has_index);
    EXPECT_EQ(d.mem_index, 12U);
    EXPECT_EQ(d.mem_scale, 2U);
    EXPECT_EQ(d.disp, -4);
    EXPECT_EQ(d.disp_size, 4U);
    EXPECT_EQ(d.length, 8U);
  }
  {
    // MOV RAX, [RIP - 8] (mod=0, raw_rm=5)
    const auto d = Decode({0x48, 0x8B, 0x05, 0xF8, 0xFF, 0xFF, 0xFF});
    EXPECT_EQ(d.status, X86DecodeStatus::OK);
    EXPECT_TRUE(d.is_mem);
    EXPECT_TRUE(d.is_rip_rel);
    EXPECT_FALSE(d.has_base);
    EXPECT_FALSE(d.has_index);
    EXPECT_EQ(d.disp, -8);
    EXPECT_EQ(d.disp_size, 4U);
    EXPECT_EQ(d.length, 7U);
  }
  {
    // MOV EAX, [disp32] via SIB base=5, index=4, mod=0 (0x04 0x25 disp32).
    const auto d = Decode({0x8B, 0x04, 0x25, 0x00, 0x20, 0x00, 0x00});
    EXPECT_EQ(d.status, X86DecodeStatus::OK);
    EXPECT_TRUE(d.is_mem);
    EXPECT_FALSE(d.is_rip_rel);
    EXPECT_FALSE(d.has_base);
    EXPECT_FALSE(d.has_index);
    EXPECT_EQ(d.disp, 0x2000);
    EXPECT_EQ(d.disp_size, 4U);
    EXPECT_EQ(d.length, 7U);
  }

  // --- Review Focus #3: REX = 0x40 vs absent REX, and REX overridden by later legacy prefix ---
  {
    // With REX=0x40: `has_rex = true` (reg/rm 4..7 denote SPL/BPL/SIL/DIL).
    const auto with_rex = Decode({0x40, 0x88, 0xE7});  // MOV DIL, SPL
    EXPECT_EQ(with_rex.status, X86DecodeStatus::OK);
    EXPECT_EQ(with_rex.op, X86OpKind::MOV);
    EXPECT_EQ(with_rex.op_size, 1U);
    EXPECT_TRUE(with_rex.prefixes.has_rex);
    EXPECT_EQ(with_rex.prefixes.rex, 0x40U);
    EXPECT_FALSE(with_rex.prefixes.rex_w);
    EXPECT_FALSE(with_rex.prefixes.rex_r);
    EXPECT_FALSE(with_rex.prefixes.rex_x);
    EXPECT_FALSE(with_rex.prefixes.rex_b);
    EXPECT_EQ(with_rex.reg, 4U);
    EXPECT_EQ(with_rex.rm, 7U);
    EXPECT_EQ(with_rex.length, 3U);

    // Without REX: `has_rex = false` (reg/rm 4..7 denote AH/CH/DH/BH).
    const auto no_rex = Decode({0x88, 0xE7});  // MOV BH, AH
    EXPECT_EQ(no_rex.status, X86DecodeStatus::OK);
    EXPECT_FALSE(no_rex.prefixes.has_rex);
    EXPECT_EQ(no_rex.prefixes.rex, 0U);
    EXPECT_EQ(no_rex.reg, 4U);
    EXPECT_EQ(no_rex.rm, 7U);
    EXPECT_EQ(no_rex.length, 2U);

    // Legacy prefix following REX clears the earlier REX (only immediately-preceding REX applies).
    const auto cleared_rex = Decode({0x48, 0x66, 0x89, 0xC3});
    EXPECT_EQ(cleared_rex.status, X86DecodeStatus::OK);
    EXPECT_FALSE(cleared_rex.prefixes.has_rex);
    EXPECT_FALSE(cleared_rex.prefixes.rex_w);
    EXPECT_TRUE(cleared_rex.prefixes.p66);
    EXPECT_EQ(cleared_rex.op_size, 2U);
    EXPECT_EQ(cleared_rex.length, 4U);

    // Consecutive REX bytes: last REX wins.
    const auto last_rex = Decode({0x41, 0x48, 0x89, 0xC3});
    EXPECT_EQ(last_rex.status, X86DecodeStatus::OK);
    EXPECT_TRUE(last_rex.prefixes.has_rex);
    EXPECT_TRUE(last_rex.prefixes.rex_w);
    EXPECT_FALSE(last_rex.prefixes.rex_b);
    EXPECT_EQ(last_rex.op_size, 8U);
    EXPECT_EQ(last_rex.rm, 3U);
  }

  // --- Segment and address-size overrides ---
  {
    // MOV RAX, FS:[0x28] -> 64 48 8B 04 25 28 00 00 00
    const auto d = Decode({0x64, 0x48, 0x8B, 0x04, 0x25, 0x28, 0x00, 0x00, 0x00});
    EXPECT_EQ(d.status, X86DecodeStatus::OK);
    EXPECT_EQ(d.prefixes.seg_override, static_cast<uint8_t>(X86Seg::FS));
    EXPECT_EQ(d.disp, 0x28);
    EXPECT_EQ(d.addr_size, 8U);
    EXPECT_EQ(d.op_size, 8U);
    EXPECT_EQ(d.length, 9U);

    // 67 prefix switches addr_size to 4 in LONG_64.
    const auto d67 = Decode({0x67, 0x8B, 0x00});
    EXPECT_EQ(d67.status, X86DecodeStatus::OK);
    EXPECT_TRUE(d67.prefixes.p67);
    EXPECT_EQ(d67.addr_size, 4U);
    EXPECT_EQ(d67.length, 3U);
  }

  // --- Review Focus #2: truncation, 15-byte limit, TOO_LONG_GP, INVALID_UD vs UD2 ---
  {
    EXPECT_EQ(DecodeX86Insn(nullptr, 0).status, X86DecodeStatus::NEED_MORE_BYTES);
    EXPECT_EQ(Decode({0x48}).status, X86DecodeStatus::NEED_MORE_BYTES);
    EXPECT_EQ(Decode({0x0F}).status, X86DecodeStatus::NEED_MORE_BYTES);
    EXPECT_EQ(Decode({0x0F, 0x38}).status, X86DecodeStatus::NEED_MORE_BYTES);
    EXPECT_EQ(Decode({0x8B}).status, X86DecodeStatus::NEED_MORE_BYTES);
    EXPECT_EQ(Decode({0x8B, 0x04}).status, X86DecodeStatus::NEED_MORE_BYTES);
    EXPECT_EQ(Decode({0x8B, 0x05, 0x01, 0x02, 0x03}).status, X86DecodeStatus::NEED_MORE_BYTES);
    EXPECT_EQ(Decode({0x48, 0xB8, 0x01, 0x02, 0x03, 0x04}).status,
              X86DecodeStatus::NEED_MORE_BYTES);

    // Exactly 15 bytes (14 x 0x66 + 0x90) is valid.
    std::array<uint8_t, 15> exact_15{};
    exact_15.fill(0x66);
    exact_15[14] = 0x90;
    const auto d15 = DecodeX86Insn(exact_15.data(), exact_15.size());
    EXPECT_EQ(d15.status, X86DecodeStatus::OK);
    EXPECT_EQ(d15.op, X86OpKind::NOP);
    EXPECT_EQ(d15.length, 15U);

    // 14 x 0x66 with max_len=14 can still fit in 15 bytes -> NEED_MORE_BYTES.
    EXPECT_EQ(DecodeX86Insn(exact_15.data(), 14).status, X86DecodeStatus::NEED_MORE_BYTES);

    // 15 x 0x66 (max_len=15) or 15 x 0x66 + 0x90 (max_len=16) -> TOO_LONG_GP.
    std::array<uint8_t, 16> too_long{};
    too_long.fill(0x66);
    too_long[15] = 0x90;
    EXPECT_EQ(DecodeX86Insn(too_long.data(), 15).status, X86DecodeStatus::TOO_LONG_GP);
    EXPECT_EQ(DecodeX86Insn(too_long.data(), 16).status, X86DecodeStatus::TOO_LONG_GP);

    // Immediate straddling byte 15 -> TOO_LONG_GP (11 x 0x66 + 0x48 + 0xB8 + 8-byte imm).
    std::array<uint8_t, 16> imm_over{};
    imm_over.fill(0x66);
    imm_over[11] = 0x48;
    imm_over[12] = 0xB8;
    EXPECT_EQ(DecodeX86Insn(imm_over.data(), 16).status, X86DecodeStatus::TOO_LONG_GP);

    // 9 x 0x66 + 0x48 + 0x81 0xC0 + imm32 = 16 bytes (1-byte overflow on imm32).
    std::array<uint8_t, 16> imm32_over{};
    imm32_over.fill(0x66);
    imm32_over[9] = 0x48;
    imm32_over[10] = 0x81;
    imm32_over[11] = 0xC0;
    EXPECT_EQ(DecodeX86Insn(imm32_over.data(), 16).status, X86DecodeStatus::TOO_LONG_GP);

    // 0x06 is invalid in LONG_64; 0x0F 0x0B decodes explicitly as UD2.
    const auto d_inv = Decode({0x06});
    EXPECT_EQ(d_inv.status, X86DecodeStatus::INVALID_UD);
    EXPECT_EQ(d_inv.op, X86OpKind::INVALID);

    const auto d_ud2 = Decode({0x0F, 0x0B});
    EXPECT_EQ(d_ud2.status, X86DecodeStatus::OK);
    EXPECT_EQ(d_ud2.op, X86OpKind::UD2);
    EXPECT_EQ(d_ud2.length, 2U);
  }
}

TEST(X86DecoderTest, AllGroupEncodingsAndAliases) {
  // Grp1: 80..83 (82 invalid in LONG_64; 83 sign-extends imm8).
  EXPECT_EQ(Decode({0x80, 0xC0, 0x7F}).op, X86OpKind::ADD);
  EXPECT_EQ(Decode({0x82, 0xC0, 0x01}).status, X86DecodeStatus::INVALID_UD);
  {
    const auto d = Decode({0x48, 0x83, 0xE8, 0xFF});  // SUB RAX, -1
    EXPECT_EQ(d.status, X86DecodeStatus::OK);
    EXPECT_EQ(d.op, X86OpKind::SUB);
    EXPECT_EQ(d.op_size, 8U);
    EXPECT_EQ(d.imm_size, 1U);
    EXPECT_EQ(d.imm, 0xFFFF'FFFF'FFFF'FFFFULL);
  }

  // Grp1A: 8F /0 = POP, /1 = INVALID_UD.
  EXPECT_EQ(Decode({0x8F, 0x00}).op, X86OpKind::POP);
  EXPECT_EQ(Decode({0x8F, 0x08}).status, X86DecodeStatus::INVALID_UD);

  // Grp2: C0/C1/D0..D3 (note /6 alias decodes as SHL; D0/D1 set imm=1 with imm_size=0).
  EXPECT_EQ(Decode({0xC1, 0xE0, 0x04}).op, X86OpKind::SHL);
  EXPECT_EQ(Decode({0xC1, 0xF0, 0x04}).op, X86OpKind::SHL);
  EXPECT_EQ(Decode({0xD3, 0xF8}).op, X86OpKind::SAR);
  EXPECT_EQ(Decode({0xD3, 0xF8}).operand_form, X86OperandForm::RM_CL);
  {
    const auto d = Decode({0xD1, 0xC8});  // ROR EAX, 1
    EXPECT_EQ(d.op, X86OpKind::ROR);
    EXPECT_TRUE(d.has_imm);
    EXPECT_EQ(d.imm_size, 0U);
    EXPECT_EQ(d.imm, 1ULL);
  }

  // Grp3: F6/F7 /0,/1 = TEST, /2=NOT, /3=NEG, /4=MUL, /5=IMUL, /6=DIV, /7=IDIV.
  EXPECT_EQ(Decode({0xF6, 0xC0, 0xAA}).op, X86OpKind::TEST);
  EXPECT_EQ(Decode({0xF7, 0xC8, 0x01, 0x00, 0x00, 0x00}).op, X86OpKind::TEST);
  EXPECT_EQ(Decode({0xF7, 0xD0}).op, X86OpKind::NOT);
  EXPECT_EQ(Decode({0xF7, 0xD8}).op, X86OpKind::NEG);
  EXPECT_EQ(Decode({0xF7, 0xE0}).op, X86OpKind::MUL);
  EXPECT_EQ(Decode({0xF7, 0xE8}).op, X86OpKind::IMUL);
  EXPECT_EQ(Decode({0xF7, 0xF0}).op, X86OpKind::DIV);
  EXPECT_EQ(Decode({0xF7, 0xF8}).op, X86OpKind::IDIV);

  // Grp4 (FE) and Grp5 (FF).
  EXPECT_EQ(Decode({0xFE, 0xC0}).op, X86OpKind::INC);
  EXPECT_EQ(Decode({0xFE, 0xC8}).op, X86OpKind::DEC);
  EXPECT_EQ(Decode({0xFE, 0xD0}).status, X86DecodeStatus::INVALID_UD);
  EXPECT_EQ(Decode({0xFF, 0x00}).op, X86OpKind::INC);
  EXPECT_EQ(Decode({0xFF, 0x08}).op, X86OpKind::DEC);
  EXPECT_EQ(Decode({0xFF, 0xD0}).op, X86OpKind::CALL);
  EXPECT_EQ(Decode({0xFF, 0xE0}).op, X86OpKind::JMP);
  EXPECT_EQ(Decode({0xFF, 0x30}).op, X86OpKind::PUSH);
  EXPECT_EQ(Decode({0xFF, 0x18}).op, X86OpKind::CALL_FAR);
  EXPECT_EQ(Decode({0xFF, 0x28}).op, X86OpKind::JMP_FAR);
  EXPECT_EQ(Decode({0xFF, 0xD8}).status, X86DecodeStatus::INVALID_UD);
  EXPECT_EQ(Decode({0xFF, 0xE8}).status, X86DecodeStatus::INVALID_UD);
  EXPECT_EQ(Decode({0xFF, 0x38}).status, X86DecodeStatus::INVALID_UD);

  // Grp6: 0F 00 /0..5.
  EXPECT_EQ(Decode({0x0F, 0x00, 0xC0}).op, X86OpKind::SLDT);
  EXPECT_EQ(Decode({0x0F, 0x00, 0xC8}).op, X86OpKind::STR);
  EXPECT_EQ(Decode({0x0F, 0x00, 0xD0}).op, X86OpKind::LLDT);
  EXPECT_EQ(Decode({0x0F, 0x00, 0xD8}).op, X86OpKind::LTR);
  EXPECT_EQ(Decode({0x0F, 0x00, 0xE0}).op, X86OpKind::VERR);
  EXPECT_EQ(Decode({0x0F, 0x00, 0xE8}).op, X86OpKind::VERW);
  EXPECT_EQ(Decode({0x0F, 0x00, 0xF0}).status, X86DecodeStatus::INVALID_UD);

  // Grp8: 0F BA /4..7.
  EXPECT_EQ(Decode({0x0F, 0xBA, 0xE0, 0x03}).op, X86OpKind::BT);
  EXPECT_EQ(Decode({0x0F, 0xBA, 0xE8, 0x03}).op, X86OpKind::BTS);
  EXPECT_EQ(Decode({0x0F, 0xBA, 0xF0, 0x03}).op, X86OpKind::BTR);
  EXPECT_EQ(Decode({0x0F, 0xBA, 0xF8, 0x03}).op, X86OpKind::BTC);
  EXPECT_EQ(Decode({0x0F, 0xBA, 0xC0, 0x03}).status, X86DecodeStatus::INVALID_UD);

  // Grp9: 0F C7 /1 mem only (CMPXCHG8B vs REX.W CMPXCHG16B).
  EXPECT_EQ(Decode({0x0F, 0xC7, 0x08}).op, X86OpKind::CMPXCHG8B);
  EXPECT_EQ(Decode({0x48, 0x0F, 0xC7, 0x08}).op, X86OpKind::CMPXCHG16B);
  EXPECT_EQ(Decode({0x0F, 0xC7, 0xC8}).status, X86DecodeStatus::INVALID_UD);

  // Grp11: C6/C7 /0 = MOV.
  EXPECT_EQ(Decode({0xC6, 0x00, 0x55}).op, X86OpKind::MOV);
  EXPECT_EQ(Decode({0xC7, 0x00, 0x11, 0x22, 0x33, 0x44}).op, X86OpKind::MOV);
  EXPECT_EQ(Decode({0xC6, 0x08, 0x55}).status, X86DecodeStatus::INVALID_UD);

  // Grp15: 0F AE fences, CLFLUSH/CLFLUSHOPT, and F3 FS/GS base ops.
  EXPECT_EQ(Decode({0x0F, 0xAE, 0xE8}).op, X86OpKind::LFENCE);
  EXPECT_EQ(Decode({0x0F, 0xAE, 0xF0}).op, X86OpKind::MFENCE);
  EXPECT_EQ(Decode({0x0F, 0xAE, 0xF8}).op, X86OpKind::SFENCE);
  EXPECT_EQ(Decode({0x0F, 0xAE, 0x38}).op, X86OpKind::CLFLUSH);
  EXPECT_EQ(Decode({0x66, 0x0F, 0xAE, 0x38}).op, X86OpKind::CLFLUSHOPT);
  EXPECT_EQ(Decode({0xF3, 0x48, 0x0F, 0xAE, 0xC0}).op, X86OpKind::RDFSBASE);
  EXPECT_EQ(Decode({0xF3, 0x48, 0x0F, 0xAE, 0xC8}).op, X86OpKind::RDGSBASE);
  EXPECT_EQ(Decode({0xF3, 0x48, 0x0F, 0xAE, 0xD0}).op, X86OpKind::WRFSBASE);
  EXPECT_EQ(Decode({0xF3, 0x48, 0x0F, 0xAE, 0xD8}).op, X86OpKind::WRGSBASE);
  EXPECT_EQ(Decode({0x66, 0xF3, 0x0F, 0xAE, 0xC0}).status, X86DecodeStatus::INVALID_UD);
  EXPECT_EQ(Decode({0xF3, 0x0F, 0xAE, 0xE8}).status, X86DecodeStatus::INVALID_UD);
}

TEST(X86DecoderTest, ExecModes32And16BitAndMiscInstructions) {
  // In PROT_32 / REAL_16, 0x40..0x47 are INC and 0x48..0x4F are DEC (not REX).
  const auto inc32 = Decode({0x40}, X86ExecMode::PROT_32);
  EXPECT_EQ(inc32.status, X86DecodeStatus::OK);
  EXPECT_EQ(inc32.op, X86OpKind::INC);
  EXPECT_EQ(inc32.op_size, 4U);
  EXPECT_EQ(inc32.reg, 0U);
  EXPECT_FALSE(inc32.prefixes.has_rex);

  const auto dec16 = Decode({0x4F}, X86ExecMode::REAL_16);
  EXPECT_EQ(dec16.status, X86DecodeStatus::OK);
  EXPECT_EQ(dec16.op, X86OpKind::DEC);
  EXPECT_EQ(dec16.op_size, 2U);
  EXPECT_EQ(dec16.reg, 7U);

  // 16-bit addressing: MOV AX, [BX+SI+0x12] (8B 40 12).
  const auto mem16 = Decode({0x8B, 0x40, 0x12}, X86ExecMode::REAL_16);
  EXPECT_EQ(mem16.status, X86DecodeStatus::OK);
  EXPECT_EQ(mem16.addr_size, 2U);
  EXPECT_TRUE(mem16.is_mem);
  EXPECT_TRUE(mem16.has_base);
  EXPECT_TRUE(mem16.has_index);
  EXPECT_EQ(mem16.mem_base, static_cast<uint8_t>(X86Gpr::RBX));
  EXPECT_EQ(mem16.mem_index, static_cast<uint8_t>(X86Gpr::RSI));
  EXPECT_EQ(mem16.disp, 0x12);
  EXPECT_EQ(mem16.length, 3U);

  // 0x06 is PUSH ES in PROT_32, INVALID_UD in LONG_64.
  EXPECT_EQ(Decode({0x06}, X86ExecMode::PROT_32).op, X86OpKind::PUSH_SEG);
  EXPECT_EQ(Decode({0x06}, X86ExecMode::LONG_64).status, X86DecodeStatus::INVALID_UD);

  // SHLD/SHRD, BT/BTS/BTR/BTC, BSWAP, string ops, I/O, flags, loops, segments.
  EXPECT_EQ(Decode({0x0F, 0xA4, 0xC3, 0x05}).op, X86OpKind::SHLD);
  EXPECT_EQ(Decode({0x0F, 0xA5, 0xC3}).op, X86OpKind::SHLD);
  EXPECT_EQ(Decode({0x0F, 0xAC, 0xC3, 0x05}).op, X86OpKind::SHRD);
  EXPECT_EQ(Decode({0x0F, 0xAD, 0xC3}).op, X86OpKind::SHRD);
  EXPECT_EQ(Decode({0x0F, 0xA3, 0xC3}).op, X86OpKind::BT);
  EXPECT_EQ(Decode({0x0F, 0xAB, 0xC3}).op, X86OpKind::BTS);
  EXPECT_EQ(Decode({0x0F, 0xB3, 0xC3}).op, X86OpKind::BTR);
  EXPECT_EQ(Decode({0x0F, 0xBB, 0xC3}).op, X86OpKind::BTC);
  EXPECT_EQ(Decode({0x49, 0x0F, 0xC8}).op, X86OpKind::BSWAP);
  EXPECT_EQ(Decode({0x49, 0x0F, 0xC8}).reg, 8U);
  EXPECT_EQ(Decode({0xF3, 0x48, 0xA5}).op, X86OpKind::MOVS);
  EXPECT_EQ(Decode({0xF3, 0xAA}).op, X86OpKind::STOS);
  EXPECT_EQ(Decode({0xAC}).op, X86OpKind::LODS);
  EXPECT_EQ(Decode({0xF3, 0xA7}).op, X86OpKind::CMPS);
  EXPECT_EQ(Decode({0xF2, 0xAE}).op, X86OpKind::SCAS);
  EXPECT_EQ(Decode({0xE4, 0x80}).op, X86OpKind::IN);
  EXPECT_EQ(Decode({0xE7, 0x80}).op, X86OpKind::OUT);
  EXPECT_EQ(Decode({0xEC}).op, X86OpKind::IN);
  EXPECT_EQ(Decode({0xEF}).op, X86OpKind::OUT);
  EXPECT_EQ(Decode({0x6C}).op, X86OpKind::INS);
  EXPECT_EQ(Decode({0x6F}).op, X86OpKind::OUTS);
  EXPECT_EQ(Decode({0xE3, 0x04}).op, X86OpKind::JRCXZ);
  EXPECT_EQ(Decode({0xE2, 0xFE}).op, X86OpKind::LOOP);
  EXPECT_EQ(Decode({0xE1, 0xFE}).op, X86OpKind::LOOPE);
  EXPECT_EQ(Decode({0xE0, 0xFE}).op, X86OpKind::LOOPNE);
  EXPECT_EQ(Decode({0x48, 0x98}).op, X86OpKind::CBW_CWDE_CDQE);
  EXPECT_EQ(Decode({0x48, 0x98}).op_size, 8U);
  EXPECT_EQ(Decode({0x48, 0x99}).op, X86OpKind::CWD_CDQ_CQO);
  EXPECT_EQ(Decode({0x48, 0x99}).op_size, 8U);
  EXPECT_EQ(Decode({0x48, 0xCF}).op, X86OpKind::IRET);
  EXPECT_EQ(Decode({0x48, 0xCF}).op_size, 8U);
  EXPECT_EQ(Decode({0x0F, 0xA0}).op, X86OpKind::PUSH_SEG);
  EXPECT_EQ(Decode({0x0F, 0xA1}).op, X86OpKind::POP_SEG);
  EXPECT_EQ(Decode({0x0F, 0xA8}).op, X86OpKind::PUSH_SEG);
  EXPECT_EQ(Decode({0x0F, 0xA9}).op, X86OpKind::POP_SEG);
  EXPECT_EQ(Decode({0x0F, 0x02, 0xC3}).op, X86OpKind::LAR);
  EXPECT_EQ(Decode({0x0F, 0x03, 0xC3}).op, X86OpKind::LSL);
  EXPECT_EQ(Decode({0x0F, 0x21, 0xC0}).op, X86OpKind::MOV_FROM_DR);
  EXPECT_EQ(Decode({0x0F, 0x23, 0xC0}).op, X86OpKind::MOV_TO_DR);
  EXPECT_EQ(Decode({0x8C, 0xC8}).op, X86OpKind::MOV_FROM_SREG);
  EXPECT_EQ(Decode({0x8E, 0xD8}).op, X86OpKind::MOV_TO_SREG);
  EXPECT_EQ(Decode({0x8E, 0xC8}).status, X86DecodeStatus::INVALID_UD);  // MOV CS, r/m invalid
}

TEST(X86DecoderTest, X86AsmRoundTripsCommonSequences) {
  X86Asm a;
  a.MovRegImm64(X86Gpr::R10, 0x1122'3344'5566'7788ULL);
  auto d = DecodeVec(a.Bytes());
  EXPECT_EQ(d.status, X86DecodeStatus::OK);
  EXPECT_EQ(d.op, X86OpKind::MOV);
  EXPECT_EQ(d.reg, 10U);
  EXPECT_EQ(d.op_size, 8U);
  EXPECT_EQ(d.imm, 0x1122'3344'5566'7788ULL);

  a.Clear();
  a.LoadMemSib(8, X86Gpr::R14, X86Gpr::R12, X86Gpr::R13, 8, -32);
  d = DecodeVec(a.Bytes());
  EXPECT_EQ(d.status, X86DecodeStatus::OK);
  EXPECT_EQ(d.op, X86OpKind::MOV);
  EXPECT_EQ(d.reg, 14U);
  EXPECT_TRUE(d.has_base);
  EXPECT_TRUE(d.has_index);
  EXPECT_EQ(d.mem_base, 12U);
  EXPECT_EQ(d.mem_index, 13U);
  EXPECT_EQ(d.mem_scale, 8U);
  EXPECT_EQ(d.disp, -32);

  a.Clear();
  a.JccRel32(4, 0x1234);
  d = DecodeVec(a.Bytes());
  EXPECT_EQ(d.status, X86DecodeStatus::OK);
  EXPECT_EQ(d.op, X86OpKind::JCC);
  EXPECT_EQ(d.cc, 4U);
  EXPECT_EQ(d.disp, 0x1234);

  a.Clear();
  a.Syscall();
  EXPECT_EQ(DecodeVec(a.Bytes()).op, X86OpKind::SYSCALL);

  a.Clear();
  a.Iretq();
  d = DecodeVec(a.Bytes());
  EXPECT_EQ(d.op, X86OpKind::IRET);
  EXPECT_EQ(d.op_size, 8U);
}

TEST(X86DecoderTest, X87EscapesFwaitAndInvalidEncodings) {
  // Standalone FWAIT (0x9B).
  {
    const auto d = Decode({0x9B});
    EXPECT_EQ(d.status, X86DecodeStatus::OK);
    EXPECT_EQ(d.op, X86OpKind::FWAIT);
    EXPECT_EQ(d.length, 1U);
    EXPECT_EQ(Decode({0xF0, 0x9B}).status, X86DecodeStatus::INVALID_UD);
  }

  // Memory forms across D8..DF including SSE3 FISTTP, env/save sizes, and 11-bit x87_fop.
  struct X87MemCase {
    std::vector<uint8_t> bytes;
    X86OpKind op;
    uint8_t size;
    bool dst_is_mem;
    uint16_t fop;
  };
  const std::vector<X87MemCase> kMemCases = {
      {{0xD8, 0x00}, X86OpKind::X87_FADD, 4U, false, 0x0000U},
      {{0xD8, 0x38}, X86OpKind::X87_FDIVR, 4U, false, 0x0038U},
      {{0xD9, 0x00}, X86OpKind::X87_FLD, 4U, false, 0x0100U},
      {{0xD9, 0x10}, X86OpKind::X87_FST, 4U, true, 0x0110U},
      {{0xD9, 0x18}, X86OpKind::X87_FSTP, 4U, true, 0x0118U},
      {{0xD9, 0x20}, X86OpKind::X87_FLDENV, 28U, false, 0x0120U},
      {{0xD9, 0x28}, X86OpKind::X87_FLDCW, 2U, false, 0x0128U},
      {{0xD9, 0x30}, X86OpKind::X87_FNSTENV, 28U, true, 0x0130U},
      {{0xD9, 0x38}, X86OpKind::X87_FNSTCW, 2U, true, 0x0138U},
      {{0xDA, 0x08}, X86OpKind::X87_FIMUL, 4U, false, 0x0208U},
      {{0xDA, 0x18}, X86OpKind::X87_FICOMP, 4U, false, 0x0218U},
      {{0xDB, 0x00}, X86OpKind::X87_FILD, 4U, false, 0x0300U},
      {{0xDB, 0x08}, X86OpKind::X87_FISTTP, 4U, true, 0x0308U},
      {{0xDB, 0x10}, X86OpKind::X87_FIST, 4U, true, 0x0310U},
      {{0xDB, 0x18}, X86OpKind::X87_FISTP, 4U, true, 0x0318U},
      {{0xDB, 0x28}, X86OpKind::X87_FLD, 10U, false, 0x0328U},
      {{0xDB, 0x38}, X86OpKind::X87_FSTP, 10U, true, 0x0338U},
      {{0xDC, 0x20}, X86OpKind::X87_FSUB, 8U, false, 0x0420U},
      {{0xDC, 0x30}, X86OpKind::X87_FDIV, 8U, false, 0x0430U},
      {{0xDD, 0x00}, X86OpKind::X87_FLD, 8U, false, 0x0500U},
      {{0xDD, 0x08}, X86OpKind::X87_FISTTP, 8U, true, 0x0508U},
      {{0xDD, 0x10}, X86OpKind::X87_FST, 8U, true, 0x0510U},
      {{0xDD, 0x18}, X86OpKind::X87_FSTP, 8U, true, 0x0518U},
      {{0xDD, 0x20}, X86OpKind::X87_FRSTOR, 108U, false, 0x0520U},
      {{0xDD, 0x30}, X86OpKind::X87_FNSAVE, 108U, true, 0x0530U},
      {{0xDD, 0x38}, X86OpKind::X87_FNSTSW, 2U, true, 0x0538U},
      {{0xDE, 0x00}, X86OpKind::X87_FIADD, 2U, false, 0x0600U},
      {{0xDE, 0x28}, X86OpKind::X87_FISUBR, 2U, false, 0x0628U},
      {{0xDF, 0x00}, X86OpKind::X87_FILD, 2U, false, 0x0700U},
      {{0xDF, 0x08}, X86OpKind::X87_FISTTP, 2U, true, 0x0708U},
      {{0xDF, 0x10}, X86OpKind::X87_FIST, 2U, true, 0x0710U},
      {{0xDF, 0x18}, X86OpKind::X87_FISTP, 2U, true, 0x0718U},
      {{0xDF, 0x20}, X86OpKind::X87_FBLD, 10U, false, 0x0720U},
      {{0xDF, 0x28}, X86OpKind::X87_FILD, 8U, false, 0x0728U},
      {{0xDF, 0x30}, X86OpKind::X87_FBSTP, 10U, true, 0x0730U},
      {{0xDF, 0x38}, X86OpKind::X87_FISTP, 8U, true, 0x0738U},
  };
  for (const auto& c : kMemCases) {
    const auto d = DecodeVec(c.bytes);
    EXPECT_EQ(d.status, X86DecodeStatus::OK);
    EXPECT_EQ(d.op, c.op);
    EXPECT_TRUE(d.is_mem);
    EXPECT_EQ(d.dst_is_mem, c.dst_is_mem);
    EXPECT_EQ(d.op_size, c.size);
    EXPECT_EQ(d.x87_fop, c.fop);
  }

  // Register forms: swapped DC/DE SUB/SUBR/DIV/DIVR, FCMOV, FCOMI/FUCOMI, transcendentals, AX.
  EXPECT_EQ(Decode({0xD8, 0xE1}).op, X86OpKind::X87_FSUB);
  EXPECT_EQ(Decode({0xD8, 0xE1}).operand_form, X86OperandForm::REG_RM);
  EXPECT_EQ(Decode({0xDC, 0xE1}).op, X86OpKind::X87_FSUBR);
  EXPECT_EQ(Decode({0xDC, 0xE1}).operand_form, X86OperandForm::RM_REG);
  EXPECT_EQ(Decode({0xDC, 0xE9}).op, X86OpKind::X87_FSUB);
  EXPECT_EQ(Decode({0xDC, 0xF1}).op, X86OpKind::X87_FDIVR);
  EXPECT_EQ(Decode({0xDC, 0xF9}).op, X86OpKind::X87_FDIV);
  EXPECT_EQ(Decode({0xDE, 0xC1}).op, X86OpKind::X87_FADDP);
  EXPECT_EQ(Decode({0xDE, 0xE1}).op, X86OpKind::X87_FSUBRP);
  EXPECT_EQ(Decode({0xDE, 0xE9}).op, X86OpKind::X87_FSUBP);
  EXPECT_EQ(Decode({0xDE, 0xF1}).op, X86OpKind::X87_FDIVRP);
  EXPECT_EQ(Decode({0xDE, 0xF9}).op, X86OpKind::X87_FDIVP);
  EXPECT_EQ(Decode({0xDE, 0xD9}).op, X86OpKind::X87_FCOMPP);
  EXPECT_EQ(Decode({0xDA, 0xE9}).op, X86OpKind::X87_FUCOMPP);

  EXPECT_EQ(Decode({0xD9, 0xC2}).op, X86OpKind::X87_FLD);
  EXPECT_EQ(Decode({0xD9, 0xC9}).op, X86OpKind::X87_FXCH);
  EXPECT_EQ(Decode({0xD9, 0xD0}).op, X86OpKind::X87_FNOP);
  EXPECT_EQ(Decode({0xD9, 0xE0}).op, X86OpKind::X87_FCHS);
  EXPECT_EQ(Decode({0xD9, 0xE1}).op, X86OpKind::X87_FABS);
  EXPECT_EQ(Decode({0xD9, 0xE4}).op, X86OpKind::X87_FTST);
  EXPECT_EQ(Decode({0xD9, 0xE5}).op, X86OpKind::X87_FXAM);
  EXPECT_EQ(Decode({0xD9, 0xE8}).op, X86OpKind::X87_FLD1);
  EXPECT_EQ(Decode({0xD9, 0xE9}).op, X86OpKind::X87_FLDL2T);
  EXPECT_EQ(Decode({0xD9, 0xEA}).op, X86OpKind::X87_FLDL2E);
  EXPECT_EQ(Decode({0xD9, 0xEB}).op, X86OpKind::X87_FLDPI);
  EXPECT_EQ(Decode({0xD9, 0xEC}).op, X86OpKind::X87_FLDLG2);
  EXPECT_EQ(Decode({0xD9, 0xED}).op, X86OpKind::X87_FLDLN2);
  EXPECT_EQ(Decode({0xD9, 0xEE}).op, X86OpKind::X87_FLDZ);
  EXPECT_EQ(Decode({0xD9, 0xF0}).op, X86OpKind::X87_F2XM1);
  EXPECT_EQ(Decode({0xD9, 0xF1}).op, X86OpKind::X87_FYL2X);
  EXPECT_EQ(Decode({0xD9, 0xF2}).op, X86OpKind::X87_FPTAN);
  EXPECT_EQ(Decode({0xD9, 0xF3}).op, X86OpKind::X87_FPATAN);
  EXPECT_EQ(Decode({0xD9, 0xF4}).op, X86OpKind::X87_FXTRACT);
  EXPECT_EQ(Decode({0xD9, 0xF5}).op, X86OpKind::X87_FPREM1);
  EXPECT_EQ(Decode({0xD9, 0xF6}).op, X86OpKind::X87_FDECSTP);
  EXPECT_EQ(Decode({0xD9, 0xF7}).op, X86OpKind::X87_FINCSTP);
  EXPECT_EQ(Decode({0xD9, 0xF8}).op, X86OpKind::X87_FPREM);
  EXPECT_EQ(Decode({0xD9, 0xF9}).op, X86OpKind::X87_FYL2XP1);
  EXPECT_EQ(Decode({0xD9, 0xFA}).op, X86OpKind::X87_FSQRT);
  EXPECT_EQ(Decode({0xD9, 0xFB}).op, X86OpKind::X87_FSINCOS);
  EXPECT_EQ(Decode({0xD9, 0xFC}).op, X86OpKind::X87_FRNDINT);
  EXPECT_EQ(Decode({0xD9, 0xFD}).op, X86OpKind::X87_FSCALE);
  EXPECT_EQ(Decode({0xD9, 0xFE}).op, X86OpKind::X87_FSIN);
  EXPECT_EQ(Decode({0xD9, 0xFF}).op, X86OpKind::X87_FCOS);

  EXPECT_EQ(Decode({0xDB, 0xE2}).op, X86OpKind::X87_FNCLEX);
  EXPECT_EQ(Decode({0xDB, 0xE3}).op, X86OpKind::X87_FNINIT);
  EXPECT_EQ(Decode({0xDB, 0xEA}).op, X86OpKind::X87_FUCOMI);
  EXPECT_EQ(Decode({0xDB, 0xF3}).op, X86OpKind::X87_FCOMI);
  EXPECT_EQ(Decode({0xDF, 0xEC}).op, X86OpKind::X87_FUCOMIP);
  EXPECT_EQ(Decode({0xDF, 0xF5}).op, X86OpKind::X87_FCOMIP);
  EXPECT_EQ(Decode({0xDD, 0xC1}).op, X86OpKind::X87_FFREE);
  EXPECT_EQ(Decode({0xDF, 0xC2}).op, X86OpKind::X87_FFREEP);

  for (uint8_t cc = 0U; cc < 8U; ++cc) {
    const uint8_t esc = (cc < 4U) ? 0xDAU : 0xDBU;
    const uint8_t modrm = static_cast<uint8_t>(0xC0U | ((cc & 3U) << 3) | 3U);
    const auto d = Decode({esc, modrm});
    EXPECT_EQ(d.status, X86DecodeStatus::OK);
    EXPECT_EQ(d.op, X86OpKind::X87_FCMOV);
    EXPECT_EQ(d.cc, cc);
    EXPECT_EQ(d.rm, 3U);
  }

  {
    const auto d_sw = Decode({0xDF, 0xE0});
    EXPECT_EQ(d_sw.status, X86DecodeStatus::OK);
    EXPECT_EQ(d_sw.op, X86OpKind::X87_FNSTSW);
    EXPECT_FALSE(d_sw.is_mem);
    EXPECT_EQ(d_sw.op_size, 2U);
    EXPECT_EQ(d_sw.x87_fop, 0x07E0U);
  }
  {
    // REX.B must not extend ST(i) register index beyond 0..7.
    const auto d = Decode({0x41, 0xD9, 0xC3});
    EXPECT_EQ(d.status, X86DecodeStatus::OK);
    EXPECT_EQ(d.op, X86OpKind::X87_FLD);
    EXPECT_EQ(d.rm, 3U);
  }

  // Invalid D8..DF encodings and LOCK prefix.
  const std::vector<std::vector<uint8_t>> kInvalidX87 = {
      {0xD9, 0x08},       {0xDB, 0x20},       {0xDB, 0x30}, {0xDD, 0x28}, {0xD9, 0xD1},
      {0xD9, 0xE2},       {0xD9, 0xE6},       {0xD9, 0xEF}, {0xDA, 0xE0}, {0xDA, 0xE8},
      {0xDB, 0xE0},       {0xDB, 0xF8},       {0xDC, 0xD0}, {0xDD, 0xC8}, {0xDD, 0xF0},
      {0xDE, 0xD0},       {0xDE, 0xD8},       {0xDF, 0xC8}, {0xDF, 0xE1}, {0xDF, 0xF8},
      {0xF0, 0xD8, 0xC0}, {0xF0, 0xDD, 0x00},
  };
  for (const auto& bytes : kInvalidX87) {
    EXPECT_EQ(DecodeVec(bytes).status, X86DecodeStatus::INVALID_UD);
  }
}

TEST(X86DecoderTest, Map0FSseSse2Sse3MmxAndGrp12To15) {
  // CLTS and PREFETCH hints.
  EXPECT_EQ(Decode({0x0F, 0x06}).op, X86OpKind::CLTS);
  EXPECT_EQ(Decode({0x0F, 0x18, 0x00}).op, X86OpKind::PREFETCH);
  EXPECT_EQ(Decode({0x0F, 0x18, 0x38}).op, X86OpKind::PREFETCH);

  // 0F 10..17: SSE moves and unpacks.
  EXPECT_EQ(Decode({0x0F, 0x10, 0xC1}).op, X86OpKind::MOVUPS);
  EXPECT_EQ(Decode({0xF3, 0x0F, 0x10, 0xC1}).op, X86OpKind::MOVSS);
  EXPECT_EQ(Decode({0x66, 0x0F, 0x10, 0xC1}).op, X86OpKind::MOVUPD);
  EXPECT_EQ(Decode({0xF2, 0x0F, 0x10, 0xC1}).op, X86OpKind::MOVSD);
  EXPECT_TRUE(Decode({0x0F, 0x11, 0x00}).dst_is_mem);
  EXPECT_EQ(Decode({0x0F, 0x12, 0x00}).op, X86OpKind::MOVLPS);
  EXPECT_EQ(Decode({0x0F, 0x12, 0xC1}).op, X86OpKind::MOVHLPS);
  EXPECT_EQ(Decode({0x66, 0x0F, 0x12, 0x00}).op, X86OpKind::MOVLPD);
  EXPECT_EQ(Decode({0xF3, 0x0F, 0x12, 0xC1}).op, X86OpKind::MOVSLDUP);
  EXPECT_EQ(Decode({0xF2, 0x0F, 0x12, 0x00}).op, X86OpKind::MOVDDUP);
  EXPECT_EQ(Decode({0x0F, 0x13, 0x00}).op, X86OpKind::MOVLPS);
  EXPECT_EQ(Decode({0x66, 0x0F, 0x13, 0x00}).op, X86OpKind::MOVLPD);
  EXPECT_EQ(Decode({0x0F, 0x14, 0xC1}).op, X86OpKind::UNPCKLPS);
  EXPECT_EQ(Decode({0x66, 0x0F, 0x15, 0xC1}).op, X86OpKind::UNPCKHPD);
  EXPECT_EQ(Decode({0x0F, 0x16, 0x00}).op, X86OpKind::MOVHPS);
  EXPECT_EQ(Decode({0x0F, 0x16, 0xC1}).op, X86OpKind::MOVLHPS);
  EXPECT_EQ(Decode({0x66, 0x0F, 0x16, 0x00}).op, X86OpKind::MOVHPD);
  EXPECT_EQ(Decode({0xF3, 0x0F, 0x16, 0xC1}).op, X86OpKind::MOVSHDUP);
  EXPECT_EQ(Decode({0x0F, 0x17, 0x00}).op, X86OpKind::MOVHPS);
  EXPECT_EQ(Decode({0x66, 0x0F, 0x17, 0x00}).op, X86OpKind::MOVHPD);

  // 0F 28..2F: aligned/NT moves, conversions, compares.
  EXPECT_EQ(Decode({0x0F, 0x28, 0xC1}).op, X86OpKind::MOVAPS);
  EXPECT_EQ(Decode({0x66, 0x0F, 0x29, 0x00}).op, X86OpKind::MOVAPD);
  EXPECT_EQ(Decode({0x0F, 0x2A, 0xC1}).op, X86OpKind::CVTPI2PS);
  EXPECT_EQ(Decode({0x66, 0x0F, 0x2A, 0xC1}).op, X86OpKind::CVTPI2PD);
  EXPECT_EQ(Decode({0xF3, 0x48, 0x0F, 0x2A, 0xC1}).op, X86OpKind::CVTSI2SS);
  EXPECT_EQ(Decode({0xF3, 0x48, 0x0F, 0x2A, 0xC1}).src_size, 8U);
  EXPECT_EQ(Decode({0xF2, 0x48, 0x0F, 0x2A, 0xC1}).op, X86OpKind::CVTSI2SD);
  EXPECT_EQ(Decode({0x0F, 0x2B, 0x00}).op, X86OpKind::MOVNTPS);
  EXPECT_EQ(Decode({0x66, 0x0F, 0x2B, 0x00}).op, X86OpKind::MOVNTPD);
  EXPECT_EQ(Decode({0xF2, 0x48, 0x0F, 0x2C, 0xC1}).op, X86OpKind::CVTTSD2SI);
  EXPECT_EQ(Decode({0xF2, 0x48, 0x0F, 0x2C, 0xC1}).op_size, 8U);
  EXPECT_EQ(Decode({0xF3, 0x0F, 0x2D, 0xC1}).op, X86OpKind::CVTSS2SI);
  EXPECT_EQ(Decode({0x0F, 0x2E, 0xC1}).op, X86OpKind::UCOMISS);
  EXPECT_EQ(Decode({0x66, 0x0F, 0x2F, 0xC1}).op, X86OpKind::COMISD);

  // 0F 50..5F: masks, sqrt/rcp/rsqrt, bitwise, arithmetic, CVTs.
  EXPECT_EQ(Decode({0x0F, 0x50, 0xC1}).op, X86OpKind::MOVMSKPS);
  EXPECT_EQ(Decode({0x66, 0x0F, 0x50, 0xC1}).op, X86OpKind::MOVMSKPD);
  EXPECT_EQ(Decode({0xF2, 0x0F, 0x51, 0xC1}).op, X86OpKind::SQRTSD);
  EXPECT_EQ(Decode({0x0F, 0x52, 0xC1}).op, X86OpKind::RSQRTPS);
  EXPECT_EQ(Decode({0xF3, 0x0F, 0x53, 0xC1}).op, X86OpKind::RCPSS);
  EXPECT_EQ(Decode({0x0F, 0x54, 0xC1}).op, X86OpKind::ANDPS);
  EXPECT_EQ(Decode({0x66, 0x0F, 0x55, 0xC1}).op, X86OpKind::ANDNPD);
  EXPECT_EQ(Decode({0x0F, 0x56, 0xC1}).op, X86OpKind::ORPS);
  EXPECT_EQ(Decode({0x66, 0x0F, 0x57, 0xC1}).op, X86OpKind::XORPD);
  EXPECT_EQ(Decode({0x0F, 0x58, 0xC1}).op, X86OpKind::ADDPS);
  EXPECT_EQ(Decode({0xF3, 0x0F, 0x59, 0xC1}).op, X86OpKind::MULSS);
  EXPECT_EQ(Decode({0x0F, 0x5A, 0xC1}).op, X86OpKind::CVTPS2PD);
  EXPECT_EQ(Decode({0x66, 0x0F, 0x5A, 0xC1}).op, X86OpKind::CVTPD2PS);
  EXPECT_EQ(Decode({0xF3, 0x0F, 0x5A, 0xC1}).op, X86OpKind::CVTSS2SD);
  EXPECT_EQ(Decode({0xF2, 0x0F, 0x5A, 0xC1}).op, X86OpKind::CVTSD2SS);
  EXPECT_EQ(Decode({0x0F, 0x5B, 0xC1}).op, X86OpKind::CVTDQ2PS);
  EXPECT_EQ(Decode({0x66, 0x0F, 0x5B, 0xC1}).op, X86OpKind::CVTPS2DQ);
  EXPECT_EQ(Decode({0xF3, 0x0F, 0x5B, 0xC1}).op, X86OpKind::CVTTPS2DQ);
  EXPECT_EQ(Decode({0x66, 0x0F, 0x5C, 0xC1}).op, X86OpKind::SUBPD);
  EXPECT_EQ(Decode({0xF2, 0x0F, 0x5D, 0xC1}).op, X86OpKind::MINSD);
  EXPECT_EQ(Decode({0xF3, 0x0F, 0x5E, 0xC1}).op, X86OpKind::DIVSS);
  EXPECT_EQ(Decode({0x0F, 0x5F, 0xC1}).op, X86OpKind::MAXPS);

  // 0F 60..7F: MMX/SSE2 packed int, MOVD/MOVQ, PSHUF*, Grp12..14, EMMS, HADD/HSUB.
  EXPECT_EQ(Decode({0x0F, 0x60, 0x00}).src_size, 4U);
  EXPECT_EQ(Decode({0x66, 0x0F, 0x6C, 0xC1}).op, X86OpKind::PUNPCKLQDQ);
  EXPECT_EQ(Decode({0x66, 0x0F, 0x6E, 0xC1}).op, X86OpKind::MOVD);
  EXPECT_EQ(Decode({0x66, 0x48, 0x0F, 0x6E, 0xC1}).op, X86OpKind::MOVQ);
  EXPECT_EQ(Decode({0xF3, 0x0F, 0x7E, 0xC1}).op, X86OpKind::MOVQ);
  EXPECT_EQ(Decode({0x0F, 0x6F, 0xC1}).op, X86OpKind::MOVQ);
  EXPECT_EQ(Decode({0x66, 0x0F, 0x6F, 0xC1}).op, X86OpKind::MOVDQA);
  EXPECT_EQ(Decode({0xF3, 0x0F, 0x7F, 0x00}).op, X86OpKind::MOVDQU);
  EXPECT_EQ(Decode({0x0F, 0x70, 0xC1, 0x1B}).op, X86OpKind::PSHUFW);
  EXPECT_EQ(Decode({0x66, 0x0F, 0x70, 0xC1, 0x1B}).op, X86OpKind::PSHUFD);
  EXPECT_EQ(Decode({0xF3, 0x0F, 0x70, 0xC1, 0x1B}).op, X86OpKind::PSHUFHW);
  EXPECT_EQ(Decode({0xF2, 0x0F, 0x70, 0xC1, 0x1B}).op, X86OpKind::PSHUFLW);
  EXPECT_EQ(Decode({0x66, 0x0F, 0x71, 0xD0, 0x04}).op, X86OpKind::PSRLW);
  EXPECT_EQ(Decode({0x66, 0x0F, 0x72, 0xE0, 0x04}).op, X86OpKind::PSRAD);
  EXPECT_EQ(Decode({0x66, 0x0F, 0x73, 0xD8, 0x02}).op, X86OpKind::PSRLDQ);
  EXPECT_EQ(Decode({0x66, 0x0F, 0x73, 0xF8, 0x02}).op, X86OpKind::PSLLDQ);
  EXPECT_EQ(Decode({0x0F, 0x77}).op, X86OpKind::EMMS);
  EXPECT_EQ(Decode({0x66, 0x0F, 0x7C, 0xC1}).op, X86OpKind::HADDPD);
  EXPECT_EQ(Decode({0xF2, 0x0F, 0x7D, 0xC1}).op, X86OpKind::HSUBPS);

  // Grp15 extended: FXSAVE/FXRSTOR/LDMXCSR/STMXCSR coexisting with FS/GSBASE and fences.
  EXPECT_EQ(Decode({0x0F, 0xAE, 0x00}).op, X86OpKind::FXSAVE);
  EXPECT_EQ(Decode({0x48, 0x0F, 0xAE, 0x00}).op_size, 8U);
  EXPECT_EQ(Decode({0x0F, 0xAE, 0x08}).op, X86OpKind::FXRSTOR);
  EXPECT_EQ(Decode({0x0F, 0xAE, 0x10}).op, X86OpKind::LDMXCSR);
  EXPECT_EQ(Decode({0x0F, 0xAE, 0x18}).op, X86OpKind::STMXCSR);
  EXPECT_TRUE(Decode({0x0F, 0xAE, 0x18}).dst_is_mem);
  EXPECT_EQ(Decode({0xF3, 0x48, 0x0F, 0xAE, 0xC0}).op, X86OpKind::RDFSBASE);

  // 0F C2..C6 & 0F D0..FE.
  EXPECT_EQ(Decode({0xF2, 0x0F, 0xC2, 0xC1, 0x01}).op, X86OpKind::CMPSD);
  EXPECT_EQ(Decode({0x48, 0x0F, 0xC3, 0x00}).op, X86OpKind::MOVNTI);
  EXPECT_EQ(Decode({0x66, 0x0F, 0xC4, 0xC0, 0x03}).op, X86OpKind::PINSRW);
  EXPECT_EQ(Decode({0x66, 0x0F, 0xC5, 0xC1, 0x03}).op, X86OpKind::PEXTRW);
  EXPECT_EQ(Decode({0x0F, 0xC6, 0xC1, 0x4E}).op, X86OpKind::SHUFPS);
  EXPECT_EQ(Decode({0xF2, 0x0F, 0xD0, 0xC1}).op, X86OpKind::ADDSUBPS);
  EXPECT_EQ(Decode({0x66, 0x0F, 0xD6, 0x00}).op, X86OpKind::MOVQ);
  EXPECT_EQ(Decode({0xF3, 0x0F, 0xD6, 0xC1}).op, X86OpKind::MOVQ2DQ);
  EXPECT_EQ(Decode({0xF2, 0x0F, 0xD6, 0xC1}).op, X86OpKind::MOVDQ2Q);
  EXPECT_EQ(Decode({0x66, 0x0F, 0xD7, 0xC1}).op, X86OpKind::PMOVMSKB);
  EXPECT_EQ(Decode({0xF2, 0x0F, 0xE6, 0xC1}).op, X86OpKind::CVTPD2DQ);
  EXPECT_EQ(Decode({0x66, 0x0F, 0xE6, 0xC1}).op, X86OpKind::CVTTPD2DQ);
  EXPECT_EQ(Decode({0xF3, 0x0F, 0xE6, 0xC1}).op, X86OpKind::CVTDQ2PD);
  EXPECT_EQ(Decode({0x0F, 0xE7, 0x00}).op, X86OpKind::MOVNTQ);
  EXPECT_EQ(Decode({0x66, 0x0F, 0xE7, 0x00}).op, X86OpKind::MOVNTDQ);
  EXPECT_EQ(Decode({0xF2, 0x0F, 0xF0, 0x00}).op, X86OpKind::LDDQU);
  EXPECT_EQ(Decode({0x0F, 0xF7, 0xC1}).op, X86OpKind::MASKMOVQ);
  EXPECT_EQ(Decode({0x66, 0x0F, 0xF7, 0xC1}).op, X86OpKind::MASKMOVDQU);
  EXPECT_EQ(Decode({0x66, 0x0F, 0xEF, 0xC1}).op, X86OpKind::PXOR);
  EXPECT_EQ(Decode({0x0F, 0xFC, 0xC1}).op, X86OpKind::PADDB);
  EXPECT_EQ(Decode({0x0F, 0xFC, 0xC1}).op_size, 8U);
  EXPECT_EQ(Decode({0x66, 0x0F, 0xFE, 0xC1}).op, X86OpKind::PADDD);
  EXPECT_EQ(Decode({0x66, 0x0F, 0xFE, 0xC1}).op_size, 16U);
}

TEST(X86DecoderTest, Maps0F38And0F3ASsse3Sse41Sse42AndCrc32VsMovbe) {
  // SSSE3: both MMX (no prefix) and XMM (0x66).
  EXPECT_EQ(Decode({0x0F, 0x38, 0x00, 0xC1}).op, X86OpKind::PSHUFB);
  EXPECT_EQ(Decode({0x0F, 0x38, 0x00, 0xC1}).op_size, 8U);
  EXPECT_EQ(Decode({0x66, 0x0F, 0x38, 0x00, 0xC1}).op, X86OpKind::PSHUFB);
  EXPECT_EQ(Decode({0x66, 0x0F, 0x38, 0x00, 0xC1}).op_size, 16U);
  EXPECT_EQ(Decode({0x66, 0x0F, 0x38, 0x01, 0xC1}).op, X86OpKind::PHADDW);
  EXPECT_EQ(Decode({0x66, 0x0F, 0x38, 0x04, 0xC1}).op, X86OpKind::PMADDUBSW);
  EXPECT_EQ(Decode({0x66, 0x0F, 0x38, 0x07, 0xC1}).op, X86OpKind::PHSUBSW);
  EXPECT_EQ(Decode({0x66, 0x0F, 0x38, 0x0A, 0xC1}).op, X86OpKind::PSIGND);
  EXPECT_EQ(Decode({0x66, 0x0F, 0x38, 0x0B, 0xC1}).op, X86OpKind::PMULHRSW);
  EXPECT_EQ(Decode({0x0F, 0x38, 0x1E, 0xC1}).op, X86OpKind::PABSD);
  EXPECT_EQ(Decode({0x0F, 0x3A, 0x0F, 0xC1, 0x04}).op, X86OpKind::PALIGNR);
  EXPECT_EQ(Decode({0x66, 0x0F, 0x3A, 0x0F, 0xC1, 0x04}).op_size, 16U);

  // SSE4.1 (0F 38 & 0F 3A).
  EXPECT_EQ(Decode({0x66, 0x0F, 0x38, 0x10, 0xC1}).op, X86OpKind::PBLENDVB);
  EXPECT_EQ(Decode({0x66, 0x0F, 0x38, 0x14, 0xC1}).op, X86OpKind::BLENDVPS);
  EXPECT_EQ(Decode({0x66, 0x0F, 0x38, 0x15, 0xC1}).op, X86OpKind::BLENDVPD);
  EXPECT_EQ(Decode({0x66, 0x0F, 0x38, 0x17, 0xC1}).op, X86OpKind::PTEST);
  EXPECT_EQ(Decode({0x66, 0x0F, 0x38, 0x20, 0x00}).op, X86OpKind::PMOVSXBW);
  EXPECT_EQ(Decode({0x66, 0x0F, 0x38, 0x22, 0x00}).src_size, 2U);
  EXPECT_EQ(Decode({0x66, 0x0F, 0x38, 0x28, 0xC1}).op, X86OpKind::PMULDQ);
  EXPECT_EQ(Decode({0x66, 0x0F, 0x38, 0x29, 0xC1}).op, X86OpKind::PCMPEQQ);
  EXPECT_EQ(Decode({0x66, 0x0F, 0x38, 0x2A, 0x00}).op, X86OpKind::MOVNTDQA);
  EXPECT_EQ(Decode({0x66, 0x0F, 0x38, 0x2B, 0xC1}).op, X86OpKind::PACKUSDW);
  EXPECT_EQ(Decode({0x66, 0x0F, 0x38, 0x31, 0x00}).op, X86OpKind::PMOVZXBD);
  EXPECT_EQ(Decode({0x66, 0x0F, 0x38, 0x38, 0xC1}).op, X86OpKind::PMINSB);
  EXPECT_EQ(Decode({0x66, 0x0F, 0x38, 0x3B, 0xC1}).op, X86OpKind::PMINUD);
  EXPECT_EQ(Decode({0x66, 0x0F, 0x38, 0x3C, 0xC1}).op, X86OpKind::PMAXSB);
  EXPECT_EQ(Decode({0x66, 0x0F, 0x38, 0x3F, 0xC1}).op, X86OpKind::PMAXUD);
  EXPECT_EQ(Decode({0x66, 0x0F, 0x38, 0x40, 0xC1}).op, X86OpKind::PMULLD);
  EXPECT_EQ(Decode({0x66, 0x0F, 0x38, 0x41, 0xC1}).op, X86OpKind::PHMINPOSUW);

  EXPECT_EQ(Decode({0x66, 0x0F, 0x3A, 0x08, 0xC1, 0x01}).op, X86OpKind::ROUNDPS);
  EXPECT_EQ(Decode({0x66, 0x0F, 0x3A, 0x0B, 0xC1, 0x01}).op, X86OpKind::ROUNDSD);
  EXPECT_EQ(Decode({0x66, 0x0F, 0x3A, 0x0C, 0xC1, 0x05}).op, X86OpKind::BLENDPS);
  EXPECT_EQ(Decode({0x66, 0x0F, 0x3A, 0x0E, 0xC1, 0xAA}).op, X86OpKind::PBLENDW);
  EXPECT_EQ(Decode({0x66, 0x0F, 0x3A, 0x14, 0xC1, 0x02}).op, X86OpKind::PEXTRB);
  EXPECT_EQ(Decode({0x66, 0x0F, 0x3A, 0x15, 0xC1, 0x02}).op, X86OpKind::PEXTRW);
  EXPECT_EQ(Decode({0x66, 0x0F, 0x3A, 0x16, 0xC1, 0x02}).op, X86OpKind::PEXTRD);
  EXPECT_EQ(Decode({0x66, 0x48, 0x0F, 0x3A, 0x16, 0xC1, 0x01}).op, X86OpKind::PEXTRQ);
  EXPECT_EQ(Decode({0x66, 0x0F, 0x3A, 0x17, 0xC1, 0x02}).op, X86OpKind::EXTRACTPS);
  EXPECT_EQ(Decode({0x66, 0x0F, 0x3A, 0x20, 0xC1, 0x02}).op, X86OpKind::PINSRB);
  EXPECT_EQ(Decode({0x66, 0x0F, 0x3A, 0x21, 0xC1, 0x10}).op, X86OpKind::INSERTPS);
  EXPECT_EQ(Decode({0x66, 0x0F, 0x3A, 0x22, 0xC1, 0x02}).op, X86OpKind::PINSRD);
  EXPECT_EQ(Decode({0x66, 0x48, 0x0F, 0x3A, 0x22, 0xC1, 0x01}).op, X86OpKind::PINSRQ);
  EXPECT_EQ(Decode({0x66, 0x0F, 0x3A, 0x40, 0xC1, 0xF1}).op, X86OpKind::DPPS);
  EXPECT_EQ(Decode({0x66, 0x0F, 0x3A, 0x41, 0xC1, 0x31}).op, X86OpKind::DPPD);
  EXPECT_EQ(Decode({0x66, 0x0F, 0x3A, 0x42, 0xC1, 0x00}).op, X86OpKind::MPSADBW);

  // SSE4.2: PCMPGTQ, PCMP*STR*, and CRC32 vs MOVBE coexistence.
  EXPECT_EQ(Decode({0x66, 0x0F, 0x38, 0x37, 0xC1}).op, X86OpKind::PCMPGTQ);
  EXPECT_EQ(Decode({0x66, 0x0F, 0x3A, 0x60, 0xC1, 0x08}).op, X86OpKind::PCMPESTRM);
  EXPECT_EQ(Decode({0x66, 0x0F, 0x3A, 0x61, 0xC1, 0x08}).op, X86OpKind::PCMPESTRI);
  EXPECT_EQ(Decode({0x66, 0x0F, 0x3A, 0x62, 0xC1, 0x08}).op, X86OpKind::PCMPISTRM);
  EXPECT_EQ(Decode({0x66, 0x0F, 0x3A, 0x63, 0xC1, 0x08}).op, X86OpKind::PCMPISTRI);

  {
    const auto crc16 = Decode({0xF2, 0x66, 0x0F, 0x38, 0xF1, 0xC1});
    EXPECT_EQ(crc16.status, X86DecodeStatus::OK);
    EXPECT_EQ(crc16.op, X86OpKind::CRC32);
    EXPECT_EQ(crc16.op_size, 4U);
    EXPECT_EQ(crc16.src_size, 2U);

    const auto crc64 = Decode({0xF2, 0x48, 0x0F, 0x38, 0xF1, 0x00});
    EXPECT_EQ(crc64.status, X86DecodeStatus::OK);
    EXPECT_EQ(crc64.op, X86OpKind::CRC32);
    EXPECT_EQ(crc64.op_size, 8U);
    EXPECT_EQ(crc64.src_size, 8U);

    const auto movbe16 = Decode({0x66, 0x0F, 0x38, 0xF1, 0x00});
    EXPECT_EQ(movbe16.status, X86DecodeStatus::OK);
    EXPECT_EQ(movbe16.op, X86OpKind::MOVBE);
    EXPECT_EQ(movbe16.op_size, 2U);
    EXPECT_TRUE(movbe16.dst_is_mem);
  }
}

TEST(X86DecoderTest, PrefixPrecedenceRexXmm8To15UdRejectionsAndAsmRoundTrip) {
  // Mandatory prefix precedence: F2/F3 override 66, and last F2/F3 wins.
  {
    const auto d1 = Decode({0x66, 0xF3, 0x0F, 0x10, 0xC1});
    EXPECT_EQ(d1.op, X86OpKind::MOVSS);
    EXPECT_EQ(d1.prefixes.last_rep_prefix, 0xF3U);
    EXPECT_EQ(d1.mandatory_prefix, 0xF3U);

    const auto d2 = Decode({0xF3, 0x66, 0x0F, 0x10, 0xC1});
    EXPECT_EQ(d2.op, X86OpKind::MOVSS);
    EXPECT_EQ(d2.mandatory_prefix, 0xF3U);

    const auto d3 = Decode({0xF2, 0xF3, 0x0F, 0x10, 0xC1});
    EXPECT_EQ(d3.op, X86OpKind::MOVSS);
    EXPECT_EQ(d3.prefixes.last_rep_prefix, 0xF3U);

    const auto d4 = Decode({0xF3, 0xF2, 0x0F, 0x10, 0xC1});
    EXPECT_EQ(d4.op, X86OpKind::MOVSD);
    EXPECT_EQ(d4.prefixes.last_rep_prefix, 0xF2U);
    EXPECT_EQ(d4.mandatory_prefix, 0xF2U);
  }

  // REX.R / REX.B / REX.W with XMM8..15 and X86Asm round trips.
  {
    X86Asm a;
    a.Addps(14U, 15U);
    const auto d = DecodeVec(a.Bytes());
    EXPECT_EQ(d.status, X86DecodeStatus::OK);
    EXPECT_EQ(d.op, X86OpKind::ADDPS);
    EXPECT_EQ(d.reg, 14U);
    EXPECT_EQ(d.rm, 15U);

    a.Clear();
    a.Pinsrq(11U, X86Gpr::R15, 1U);
    const auto dp = DecodeVec(a.Bytes());
    EXPECT_EQ(dp.status, X86DecodeStatus::OK);
    EXPECT_EQ(dp.op, X86OpKind::PINSRQ);
    EXPECT_EQ(dp.reg, 11U);
    EXPECT_EQ(dp.rm, 15U);
    EXPECT_EQ(dp.imm, 1ULL);

    a.Clear();
    a.Pextrq(X86Gpr::R12, 13U, 1U);
    const auto de = DecodeVec(a.Bytes());
    EXPECT_EQ(de.status, X86DecodeStatus::OK);
    EXPECT_EQ(de.op, X86OpKind::PEXTRQ);
    EXPECT_EQ(de.reg, 13U);
    EXPECT_EQ(de.rm, 12U);

    a.Clear();
    a.Fxsave(X86Gpr::R12, 0, true);
    const auto df = DecodeVec(a.Bytes());
    EXPECT_EQ(df.status, X86DecodeStatus::OK);
    EXPECT_EQ(df.op, X86OpKind::FXSAVE);
    EXPECT_EQ(df.op_size, 8U);
    EXPECT_EQ(df.mem_base, 12U);

    a.Clear();
    a.FisttpMem64(X86Gpr::R13, 16);
    const auto dx = DecodeVec(a.Bytes());
    EXPECT_EQ(dx.status, X86DecodeStatus::OK);
    EXPECT_EQ(dx.op, X86OpKind::X87_FISTTP);
    EXPECT_EQ(dx.op_size, 8U);
    EXPECT_EQ(dx.mem_base, 13U);
    EXPECT_EQ(dx.disp, 16);
  }

  // Strict #UD rejections: VEX, LOCK, reg/mem violations, and invalid mandatory prefixes.
  const std::vector<std::vector<uint8_t>> kInvalidEncodings = {
      {0xC4, 0xE2, 0x7D, 0x18, 0xC0},        // VEX 3-byte
      {0xC5, 0xFC, 0x28, 0xC0},              // VEX 2-byte
      {0xF0, 0x0F, 0x28, 0xC1},              // LOCK MOVAPS
      {0xF0, 0x0F, 0x06},                    // LOCK CLTS
      {0xF0, 0x0F, 0xAE, 0x00},              // LOCK FXSAVE
      {0xF0, 0x0F, 0xAE, 0x10},              // LOCK LDMXCSR
      {0xF0, 0x0F, 0xC3, 0x00},              // LOCK MOVNTI
      {0xF0, 0x0F, 0x18, 0x00},              // LOCK PREFETCH
      {0xF0, 0xF2, 0x0F, 0x38, 0xF0, 0x00},  // LOCK CRC32
      {0xF0, 0x0F, 0x77},                    // LOCK EMMS
      {0x0F, 0x13, 0xC1},                    // MOVLPS store reg
      {0x66, 0x0F, 0x12, 0xC1},              // MOVLPD load reg
      {0x66, 0x0F, 0x16, 0xC1},              // MOVHPD load reg
      {0x0F, 0x17, 0xC1},                    // MOVHPS store reg
      {0x0F, 0x2B, 0xC1},                    // MOVNTPS reg
      {0x66, 0x0F, 0xE7, 0xC1},              // MOVNTDQ reg
      {0x66, 0x0F, 0x38, 0x2A, 0xC1},        // MOVNTDQA reg
      {0x0F, 0xC3, 0xC1},                    // MOVNTI reg
      {0xF2, 0x0F, 0xF0, 0xC1},              // LDDQU reg
      {0x0F, 0xAE, 0xC0},                    // FXSAVE reg (no F3)
      {0x0F, 0xAE, 0xD0},                    // LDMXCSR reg (no F3)
      {0x0F, 0x50, 0x00},                    // MOVMSKPS mem
      {0x66, 0x0F, 0xD7, 0x00},              // PMOVMSKB mem
      {0x66, 0x0F, 0xC5, 0x00, 0x00},        // PEXTRW 0F C5 mem
      {0xF3, 0x0F, 0xD6, 0x00},              // MOVQ2DQ mem
      {0xF2, 0x0F, 0xD6, 0x00},              // MOVDQ2Q mem
      {0x66, 0x0F, 0xF7, 0x00},              // MASKMOVDQU mem
      {0x66, 0x0F, 0x73, 0x18, 0x04},        // PSRLDQ mem
      {0x0F, 0x73, 0xD8, 0x04},              // PSRLDQ without 66
      {0x66, 0x0F, 0x77},                    // 66 EMMS
      {0xF2, 0x0F, 0x38, 0x00, 0xC1},        // F2 PSHUFB
      {0x0F, 0x38, 0x17, 0xC1},              // PTEST without 66
      {0xF3, 0x0F, 0x38, 0x17, 0xC1},        // F3 PTEST
      {0x66, 0x0F, 0xAE, 0x00},              // 66 FXSAVE
      {0xF2, 0x0F, 0xAE, 0x10},              // F2 LDMXCSR
      {0xF2, 0xF3, 0x0F, 0x38, 0xF0, 0x00},  // F2+F3 -> F3 wins -> #UD
      {0x0F, 0x3A, 0x08, 0xC1, 0x00},        // ROUNDPS without 66
      {0x0F, 0x3A, 0x63, 0xC1, 0x00},        // PCMPISTRI without 66
  };
  for (const auto& bytes : kInvalidEncodings) {
    EXPECT_EQ(DecodeVec(bytes).status, X86DecodeStatus::INVALID_UD);
  }
}

// -----------------------------------------------------------------------------
// X86Translator ALU, Lazy-CC, Partial-Reg, Shift, Mul/Div, Bit-Op & Atomic Tests
// -----------------------------------------------------------------------------

namespace {

constexpr prism::Addr kX86DramBase = 0x0ULL;
constexpr size_t kX86DramSize = 0x20'0000U;  // 2 MiB
constexpr prism::Addr kX86CodeBase = 0x1000ULL;
constexpr prism::Addr kX86DataBase = 0x10000ULL;
constexpr prism::Addr kX86StackTop = 0x20000ULL;

struct X86FrontendHarness {
  prism::AddressSpace bus{kX86DramBase, kX86DramSize};
  prism::SoftTlb tlb{};
  prism::X86SysRegBank sysregs{0U};
  prism::X86Mmu mmu{bus, tlb};
  prism::X86HelperTable helpers = prism::MakeDefaultX86Helpers();
  prism::X86RuntimeEnv env{};
  prism::X86Translator translator{helpers};
  prism::CpuState cpu{};

  X86FrontendHarness() {
    env.sysregs = &sysregs;
    env.mmu = &mmu;
    env.tlb = &tlb;
    env.bus = &bus;

    // Identity-map `[0, 2 MiB)` with a single 2 MiB leaf page for IA-32e tests.
    constexpr prism::Addr kPml4 = 0x30000ULL;
    constexpr prism::Addr kPdpt = 0x31000ULL;
    constexpr prism::Addr kPd = 0x32000ULL;
    constexpr uint64_t kPteP = 1ULL << 0;
    constexpr uint64_t kPteW = 1ULL << 1;
    constexpr uint64_t kPteA = 1ULL << 5;
    constexpr uint64_t kPteD = 1ULL << 6;
    constexpr uint64_t kPtePs = 1ULL << 7;
    EXPECT_TRUE(bus.WritePhys(kPml4, 8U, kPdpt | kPteP | kPteW | kPteA));
    EXPECT_TRUE(bus.WritePhys(kPdpt, 8U, kPd | kPteP | kPteW | kPteA));
    EXPECT_TRUE(bus.WritePhys(kPd, 8U, kPteP | kPteW | kPteA | kPteD | kPtePs));

    sysregs.ResetToLongMode(cpu, kX86CodeBase, /*cr3=*/kPml4, /*gdt_base=*/0ULL);
    cpu.machine_ptr = &env;
    cpu.tlb_ptr = tlb.Data();
    cpu.gpr[static_cast<size_t>(X86Gpr::RSP)] = kX86StackTop;
    mmu.SyncActiveTlb(cpu, sysregs);
  }

  void WriteBytes(prism::Addr addr, const std::vector<uint8_t>& bytes) {
    uint8_t* ptr = bus.DramHostPtr(addr, bytes.size());
    ASSERT_NE(ptr, nullptr);
    std::memcpy(ptr, bytes.data(), bytes.size());
  }

  void WriteU64(prism::Addr addr, uint64_t val) { ASSERT_TRUE(bus.WritePhys(addr, 8U, val)); }

  uint64_t ReadU64(prism::Addr addr) {
    uint64_t val = 0ULL;
    EXPECT_TRUE(bus.PeekPhys(addr, 8U, val));
    return val;
  }

  uint32_t ReadU32(prism::Addr addr) {
    uint64_t val = 0ULL;
    EXPECT_TRUE(bus.PeekPhys(addr, 4U, val));
    return static_cast<uint32_t>(val);
  }

  prism::IrRuntimeHooks Hooks() const {
    prism::IrRuntimeHooks h{};
    h.guest_load = [fn = helpers.load_slow](prism::CpuState& c, prism::Addr vaddr,
                                            prism::MemWidth w, prism::Addr pc, uint16_t insns,
                                            uint64_t& val_out) {
      val_out = fn(&c, vaddr, prism::PackMemArg(w, insns), pc, 0ULL);
      return !c.trap_pending && !c.debug_exit_pending;
    };
    h.guest_store = [fn = helpers.store_slow](prism::CpuState& c, prism::Addr vaddr, uint64_t val,
                                              prism::MemWidth w, prism::Addr pc, uint16_t insns) {
      fn(&c, vaddr, val, prism::PackMemArg(w, insns), pc);
      return !c.trap_pending && !c.debug_exit_pending;
    };
    h.guest_load_flags = [fn = helpers.load_slow](
                             prism::CpuState& c, prism::Addr vaddr, prism::MemWidth w,
                             uint8_t mem_flags, prism::Addr pc, uint16_t insns, uint64_t& val_out) {
      val_out = fn(&c, vaddr, prism::PackMemArg(w, insns, mem_flags), pc, 0ULL);
      return !c.trap_pending && !c.debug_exit_pending;
    };
    h.guest_store_flags = [fn = helpers.store_slow](prism::CpuState& c, prism::Addr vaddr,
                                                    uint64_t val, prism::MemWidth w,
                                                    uint8_t mem_flags, prism::Addr pc,
                                                    uint16_t insns) {
      fn(&c, vaddr, val, prism::PackMemArg(w, insns, mem_flags), pc);
      return !c.trap_pending && !c.debug_exit_pending;
    };
    return h;
  }

  prism::IrBlock RunAt(prism::Addr pc, uint32_t max_insns = 0U,
                       const prism::X86TbSpecFlags* spec_override = nullptr) {
    cpu.pc = pc;
    cpu.trap_pending = false;
    cpu.debug_exit_pending = false;
    cpu.pending_trap = {};
    prism::IrBlock blk =
        (spec_override != nullptr)
            ? translator.TranslateBlock(cpu, sysregs, mmu, pc, nullptr, max_insns, *spec_override)
            : translator.TranslateBlock(cpu, sysregs, mmu, pc, nullptr, max_insns, false);
    EXPECT_FALSE(blk.gpr0_is_zero);
    std::string err;
    EXPECT_TRUE(prism::VerifyIr(blk, &err)) << err;
    const uint64_t compute_rflags_addr = reinterpret_cast<uint64_t>(helpers.compute_rflags);
    const uint64_t eval_cond_addr = reinterpret_cast<uint64_t>(helpers.eval_cond);
    for (const auto& inst : blk.insts) {
      if (inst.op == prism::IrOp::CALL_HELPER) {
        const auto expected_effect = (inst.imm == compute_rflags_addr || inst.imm == eval_cond_addr)
                                         ? prism::CallHelperEffect::PRESERVES_GPR
                                         : prism::CallHelperEffect::CLOBBER_ALL;
        EXPECT_EQ(inst.subop, static_cast<uint8_t>(expected_effect));
      }
    }
    prism::RunIrBlock(blk, cpu, Hooks());
    return blk;
  }

  uint64_t Gpr(X86Gpr r) const { return cpu.gpr[static_cast<size_t>(r)]; }
  void SetGpr(X86Gpr r, uint64_t v) { cpu.gpr[static_cast<size_t>(r)] = v; }
  uint64_t Rflags() const { return prism::ReadMaterializedRflags(cpu); }
  void SetRflags(uint64_t f) {
    prism::X86Rflags(cpu) = f | prism::kX86RflagsReserved1;
    prism::X86CcOpSlot(cpu) = static_cast<uint64_t>(prism::X86CcOp::EFLAGS);
  }
};

}  // namespace

TEST(X86TranslatorAluTest, PartialRegsLazyCcDceShiftsMulDivBitOpsAndLockAtomics) {
  // 1. Partial-register rules & REX 8-bit SPL/BPL/SIL/DIL vs legacy AH/CH/DH/BH.
  {
    X86FrontendHarness h;
    h.SetGpr(X86Gpr::RAX, 0xFFFF'FFFF'FFFF'FFFFULL);
    h.SetGpr(X86Gpr::RBX, 0x1122'3344'5566'7788ULL);
    h.SetGpr(X86Gpr::RSI, 0xAAAA'BBBB'CCCC'DD00ULL);
    h.WriteBytes(kX86CodeBase, {
                                   0xB8, 0x78, 0x56, 0x34, 0x12,  // MOV EAX, 0x12345678
                                   0x66, 0xB8, 0xEF, 0xBE,        // MOV AX, 0xBEEF
                                   0xB0, 0x42,                    // MOV AL, 0x42
                                   0xB4, 0xAB,                    // MOV AH, 0xAB
                                   0x88, 0xE7,                    // MOV BH, AH (no REX)
                                   0x40, 0xB6, 0x99,              // REX MOV SIL, 0x99
                                   0x48, 0x0F, 0xB6, 0xCE,        // MOVZX RCX, SIL
                                   0x0F, 0xBE, 0xD7,              // MOVSX EDX, BH (0xAB -> -85)
                                   0x4D, 0x63, 0xC2,              // MOVSXD R8, R10D
                                   0x49, 0x0F, 0xC8,              // BSWAP R8
                               });
    h.SetGpr(X86Gpr::R10, 0x0000'0000'8000'0001ULL);
    h.RunAt(kX86CodeBase, 10U);
    EXPECT_EQ(h.Gpr(X86Gpr::RAX), 0x0000'0000'1234'AB42ULL);
    EXPECT_EQ(h.Gpr(X86Gpr::RBX), 0x1122'3344'5566'AB88ULL);
    EXPECT_EQ(h.Gpr(X86Gpr::RSI), 0xAAAA'BBBB'CCCC'DD99ULL);
    EXPECT_EQ(h.Gpr(X86Gpr::RCX), 0x0000'0000'0000'0099ULL);
    EXPECT_EQ(h.Gpr(X86Gpr::RDX), 0x0000'0000'FFFF'FFABULL);
    EXPECT_EQ(h.Gpr(X86Gpr::R8), 0x0100'0080'FFFF'FFFFULL);
  }

  // 2. Back-to-back ALU ops (`ADD -> SUB -> XOR`): dead intermediate lazy-CC writes eliminated.
  {
    X86FrontendHarness h;
    X86Asm a;
    a.Add(8, X86Gpr::RAX, X86Gpr::RBX);
    a.Sub(8, X86Gpr::RAX, X86Gpr::RCX);
    a.Xor(8, X86Gpr::RAX, X86Gpr::RDX);
    h.WriteBytes(kX86CodeBase, a.Bytes());
    h.SetGpr(X86Gpr::RAX, 10ULL);
    h.SetGpr(X86Gpr::RBX, 20ULL);
    h.SetGpr(X86Gpr::RCX, 5ULL);
    h.SetGpr(X86Gpr::RDX, 25ULL);
    const prism::IrBlock blk = h.RunAt(kX86CodeBase, 3U);
    EXPECT_EQ(h.Gpr(X86Gpr::RAX), 0ULL);
    EXPECT_NE(h.Rflags() & prism::kX86RflagsZf, 0ULL);
    EXPECT_EQ(h.Rflags() & prism::kX86RflagsCf, 0ULL);

    uint32_t cc_op_writes = 0U;
    uint32_t cc_dst_writes = 0U;
    for (const auto& inst : blk.insts) {
      if (inst.op == prism::IrOp::WRITE_CPU_U64) {
        if (inst.subop == prism::x86_slot::kCcOp) {
          ++cc_op_writes;
        } else if (inst.subop == prism::x86_slot::kCcDst) {
          ++cc_dst_writes;
        }
      }
    }
    EXPECT_EQ(cc_op_writes, 1U);
    EXPECT_EQ(cc_dst_writes, 1U);
  }

  // 3. `INC`/`DEC` preserve prior `CF`; zero-count `SHL RAX, CL` (`CL = 0` & `CL = 64`).
  {
    X86FrontendHarness h;
    X86Asm a;
    a.Inc(8, X86Gpr::RAX);
    a.Dec(8, X86Gpr::RBX);
    h.WriteBytes(kX86CodeBase, a.Bytes());
    h.SetRflags(prism::kX86RflagsCf);
    h.SetGpr(X86Gpr::RAX, 0xFFFF'FFFF'FFFF'FFFFULL);
    h.SetGpr(X86Gpr::RBX, 0x8000'0000'0000'0000ULL);
    h.RunAt(kX86CodeBase, 2U);
    EXPECT_EQ(h.Gpr(X86Gpr::RAX), 0ULL);
    EXPECT_EQ(h.Gpr(X86Gpr::RBX), 0x7FFF'FFFF'FFFF'FFFFULL);
    EXPECT_NE(h.Rflags() & prism::kX86RflagsCf, 0ULL);
    EXPECT_NE(h.Rflags() & prism::kX86RflagsOf, 0ULL);
    EXPECT_NE(h.Rflags() & prism::kX86RflagsAf, 0ULL);

    // CL = 0 and CL = 64 must leave RFLAGS completely untouched.
    for (uint64_t cl : {0ULL, 64ULL}) {
      X86FrontendHarness hs;
      X86Asm sa;
      sa.ShlCl(8, X86Gpr::RAX);
      hs.WriteBytes(kX86CodeBase, sa.Bytes());
      const uint64_t sentinel_flags =
          prism::kX86RflagsCf | prism::kX86RflagsPf | prism::kX86RflagsAf | prism::kX86RflagsZf |
          prism::kX86RflagsSf | prism::kX86RflagsOf | prism::kX86RflagsReserved1;
      hs.SetRflags(sentinel_flags);
      hs.SetGpr(X86Gpr::RAX, 0x1234'5678'9ABC'DEF0ULL);
      hs.SetGpr(X86Gpr::RCX, cl);
      hs.RunAt(kX86CodeBase, 1U);
      EXPECT_EQ(hs.Gpr(X86Gpr::RAX), 0x1234'5678'9ABC'DEF0ULL);
      EXPECT_EQ(hs.Rflags(), sentinel_flags);
    }

    // 32-bit `SHL EAX, CL` with CL = 32 zeroes upper 32 bits but preserves RFLAGS.
    {
      X86FrontendHarness hs;
      X86Asm sa;
      sa.ShlCl(4, X86Gpr::RAX);
      hs.WriteBytes(kX86CodeBase, sa.Bytes());
      const uint64_t flags = prism::kX86RflagsCf | prism::kX86RflagsSf | prism::kX86RflagsReserved1;
      hs.SetRflags(flags);
      hs.SetGpr(X86Gpr::RAX, 0xDEAD'BEEF'1234'5678ULL);
      hs.SetGpr(X86Gpr::RCX, 32ULL);
      hs.RunAt(kX86CodeBase, 1U);
      EXPECT_EQ(hs.Gpr(X86Gpr::RAX), 0x0000'0000'1234'5678ULL);
      EXPECT_EQ(hs.Rflags(), flags);
    }

    // `RCL`/`RCR` 64-bit (`cnt = 1`, `cnt = 2`, `cnt = 63`) and `SHLD`/`SHRD`.
    {
      X86FrontendHarness hs;
      hs.WriteBytes(kX86CodeBase, {
                                      0x48,
                                      0xD1,
                                      0xD0,  // RCL RAX, 1
                                      0x48,
                                      0xD1,
                                      0xDB,  // RCR RBX, 1
                                      0x48,
                                      0x0F,
                                      0xA4,
                                      0xCE,
                                      0x04,  // SHLD RSI, RCX, 4
                                      0x48,
                                      0x0F,
                                      0xAC,
                                      0xD7,
                                      0x04,  // SHRD RDI, RDX, 4
                                  });
      hs.SetRflags(prism::kX86RflagsCf);
      hs.SetGpr(X86Gpr::RAX, 0x8000'0000'0000'0001ULL);
      hs.SetGpr(X86Gpr::RBX, 0x0000'0000'0000'0002ULL);
      hs.SetGpr(X86Gpr::RSI, 0x1234'5678'9ABC'DEF0ULL);
      hs.SetGpr(X86Gpr::RCX, 0xA000'0000'0000'0000ULL);
      hs.SetGpr(X86Gpr::RDI, 0x1234'5678'9ABC'DEF5ULL);
      hs.SetGpr(X86Gpr::RDX, 0x0000'0000'0000'000BULL);
      hs.RunAt(kX86CodeBase, 4U);
      EXPECT_EQ(hs.Gpr(X86Gpr::RAX), 0x0000'0000'0000'0003ULL);
      EXPECT_EQ(hs.Gpr(X86Gpr::RBX), 0x8000'0000'0000'0001ULL);
      EXPECT_EQ(hs.Gpr(X86Gpr::RSI), 0x2345'6789'ABCD'EF0AULL);
      EXPECT_EQ(hs.Gpr(X86Gpr::RDI), 0xB123'4567'89AB'CDEFULL);
      EXPECT_EQ(hs.Rflags() & prism::kX86RflagsCf, 0ULL);

      // `RCL RAX, 2` (sets CF=0 from bit 62) then `RCR RBX, 63` (= 65-bit RCL 2 with CF=0).
      hs.WriteBytes(kX86CodeBase, {
                                      0x48,
                                      0xC1,
                                      0xD0,
                                      0x02,  // RCL RAX, 2
                                      0x48,
                                      0xC1,
                                      0xDB,
                                      0x3F,  // RCR RBX, 63
                                  });
      hs.SetRflags(prism::kX86RflagsCf);
      hs.SetGpr(X86Gpr::RAX, 0x8000'0000'0000'0001ULL);
      hs.SetGpr(X86Gpr::RBX, 0x4000'0000'0000'0001ULL);
      hs.RunAt(kX86CodeBase, 2U);
      EXPECT_EQ(hs.Gpr(X86Gpr::RAX), 0x0000'0000'0000'0007ULL);
      EXPECT_EQ(hs.Gpr(X86Gpr::RBX), 0x0000'0000'0000'0004ULL);
      EXPECT_NE(hs.Rflags() & prism::kX86RflagsCf, 0ULL);

      // `RCR RBX, 63` standalone with `CF = 1` rotates old `CF` into bit 1.
      hs.WriteBytes(kX86CodeBase, {0x48, 0xC1, 0xDB, 0x3F});  // RCR RBX, 63
      hs.SetRflags(prism::kX86RflagsCf);
      hs.SetGpr(X86Gpr::RBX, 0xC000'0000'0000'0001ULL);
      hs.RunAt(kX86CodeBase, 1U);
      EXPECT_EQ(hs.Gpr(X86Gpr::RBX), 0x0000'0000'0000'0007ULL);
      EXPECT_NE(hs.Rflags() & prism::kX86RflagsCf, 0ULL);

      // `SHLD` with `CL = 0` preserves destination and all flags.
      hs.WriteBytes(kX86CodeBase, {0x48, 0x0F, 0xA5, 0xCE});  // SHLD RSI, RCX, CL
      const uint64_t keep_flags = prism::kX86RflagsCf | prism::kX86RflagsOf | prism::kX86RflagsZf |
                                  prism::kX86RflagsReserved1;
      hs.SetRflags(keep_flags);
      hs.SetGpr(X86Gpr::RSI, 0x5555'6666'7777'8888ULL);
      hs.SetGpr(X86Gpr::RCX, 0ULL);
      hs.RunAt(kX86CodeBase, 1U);
      EXPECT_EQ(hs.Gpr(X86Gpr::RSI), 0x5555'6666'7777'8888ULL);
      EXPECT_EQ(hs.Rflags(), keep_flags);
    }

    // 8-bit `ADC` and `SBB` carry/borrow propagation.
    {
      X86FrontendHarness hs;
      X86Asm sa;
      sa.Adc(1, X86Gpr::RAX, X86Gpr::RBX);
      sa.Sbb(1, X86Gpr::RCX, X86Gpr::RDX);
      hs.WriteBytes(kX86CodeBase, sa.Bytes());
      hs.SetRflags(prism::kX86RflagsCf);
      hs.SetGpr(X86Gpr::RAX, 0x1100ULL | 0xFFULL);
      hs.SetGpr(X86Gpr::RBX, 0x0000ULL);
      hs.SetGpr(X86Gpr::RCX, 0x2200ULL | 0x00ULL);
      hs.SetGpr(X86Gpr::RDX, 0x0000ULL);
      hs.RunAt(kX86CodeBase, 2U);
      EXPECT_EQ(hs.Gpr(X86Gpr::RAX), 0x1100ULL);
      EXPECT_EQ(hs.Gpr(X86Gpr::RCX), 0x22FFULL);
      EXPECT_NE(hs.Rflags() & prism::kX86RflagsCf, 0ULL);
    }
  }

  // 4. `MUL`/`IMUL` (64x64->128) and `DIV`/`IDIV` + divide-by-zero `#DE`.
  {
    X86FrontendHarness h;
    X86Asm a;
    a.Mul(8, X86Gpr::RBX);
    h.WriteBytes(kX86CodeBase, a.Bytes());
    h.SetGpr(X86Gpr::RAX, 0x1'0000'0000ULL);
    h.SetGpr(X86Gpr::RBX, 0x1'0000'0000ULL);
    h.RunAt(kX86CodeBase, 1U);
    EXPECT_EQ(h.Gpr(X86Gpr::RAX), 0ULL);
    EXPECT_EQ(h.Gpr(X86Gpr::RDX), 1ULL);
    EXPECT_NE(h.Rflags() & prism::kX86RflagsCf, 0ULL);
    EXPECT_NE(h.Rflags() & prism::kX86RflagsOf, 0ULL);

    // Signed IMUL 64x64->128: (-2) * (-3) = 6 (hi = 0, no overflow).
    X86Asm b;
    b.Imul(8, X86Gpr::RBX);
    h.WriteBytes(kX86CodeBase, b.Bytes());
    h.SetGpr(X86Gpr::RAX, static_cast<uint64_t>(-2LL));
    h.SetGpr(X86Gpr::RBX, static_cast<uint64_t>(-3LL));
    h.RunAt(kX86CodeBase, 1U);
    EXPECT_EQ(h.Gpr(X86Gpr::RAX), 6ULL);
    EXPECT_EQ(h.Gpr(X86Gpr::RDX), 0ULL);
    EXPECT_EQ(h.Rflags() & (prism::kX86RflagsCf | prism::kX86RflagsOf), 0ULL);

    // Signed IDIV with `CQO` and divide-by-zero `#DE`.
    X86Asm c;
    c.EmitByte(0x48).EmitByte(0x99);  // CQO
    c.Idiv(8, X86Gpr::RBX);
    h.WriteBytes(kX86CodeBase, c.Bytes());
    h.SetGpr(X86Gpr::RAX, static_cast<uint64_t>(-17LL));
    h.SetGpr(X86Gpr::RBX, 5ULL);
    h.RunAt(kX86CodeBase, 2U);
    EXPECT_EQ(static_cast<int64_t>(h.Gpr(X86Gpr::RAX)), -3);
    EXPECT_EQ(static_cast<int64_t>(h.Gpr(X86Gpr::RDX)), -2);

    h.SetGpr(X86Gpr::RBX, 0ULL);
    h.cpu.instret = 0ULL;
    h.RunAt(kX86CodeBase, 2U);
    EXPECT_TRUE(h.cpu.trap_pending);
    EXPECT_EQ(prism::UnpackX86TrapVector(h.cpu.pending_trap.code),
              static_cast<uint8_t>(prism::X86Exception::DE));
    EXPECT_EQ(h.cpu.pc, kX86CodeBase + 2ULL);
    EXPECT_EQ(h.cpu.instret, 1ULL);
  }

  // 5. Bit ops: `BSF`, `BSR`, `BT`, `BTS`, `BTR`, `BTC`, `POPCNT`, `TZCNT`, `LZCNT`.
  {
    X86FrontendHarness h;
    h.WriteBytes(kX86CodeBase, {
                                   0x48, 0x0F, 0xBC, 0xC3,        // BSF RAX, RBX
                                   0x48, 0x0F, 0xBD, 0xCB,        // BSR RCX, RBX
                                   0xF3, 0x48, 0x0F, 0xB8, 0xD3,  // POPCNT RDX, RBX
                                   0xF3, 0x48, 0x0F, 0xBC, 0xF3,  // TZCNT RSI, RBX
                                   0xF3, 0x48, 0x0F, 0xBD, 0xFB,  // LZCNT RDI, RBX
                                   0x48, 0x0F, 0xBA, 0xEB, 0x04,  // BTS RBX, 4
                                   0x48, 0x0F, 0xBA, 0xF3, 0x08,  // BTR RBX, 8
                                   0x48, 0x0F, 0xBA, 0xFB, 0x0C,  // BTC RBX, 12
                                   0x48, 0x0F, 0xBA, 0xE3, 0x04,  // BT  RBX, 4 (now 1 -> CF=1)
                               });
    h.SetGpr(X86Gpr::RBX, 0x0108ULL);                             // bits 3 and 8 set
    h.RunAt(kX86CodeBase, 9U);
    EXPECT_EQ(h.Gpr(X86Gpr::RAX), 3ULL);
    EXPECT_EQ(h.Gpr(X86Gpr::RCX), 8ULL);
    EXPECT_EQ(h.Gpr(X86Gpr::RDX), 2ULL);
    EXPECT_EQ(h.Gpr(X86Gpr::RSI), 3ULL);
    EXPECT_EQ(h.Gpr(X86Gpr::RDI), 55ULL);
    EXPECT_EQ(h.Gpr(X86Gpr::RBX), 0x1018ULL);  // bit 3 kept, 4 set, 8 cleared, 12 toggled
    EXPECT_NE(h.Rflags() & prism::kX86RflagsCf, 0ULL);

    // BSF with zero input preserves destination and sets ZF = 1.
    h.WriteBytes(kX86CodeBase, {0x48, 0x0F, 0xBC, 0xC3});  // BSF RAX, RBX
    h.SetGpr(X86Gpr::RAX, 0xDEAD'BEEFULL);
    h.SetGpr(X86Gpr::RBX, 0ULL);
    h.RunAt(kX86CodeBase, 1U);
    EXPECT_EQ(h.Gpr(X86Gpr::RAX), 0xDEAD'BEEFULL);
    EXPECT_NE(h.Rflags() & prism::kX86RflagsZf, 0ULL);
  }

  // 6. `PUSH` / `POP` (including `PUSH RSP` and `POP RSP`).
  {
    X86FrontendHarness h;
    X86Asm a;
    a.Push(X86Gpr::RAX);
    a.Push(X86Gpr::RSP);
    a.Pop(X86Gpr::RBX);
    a.Pop(X86Gpr::RSP);
    h.WriteBytes(kX86CodeBase, a.Bytes());
    h.SetGpr(X86Gpr::RAX, kX86StackTop - 0x40ULL);
    h.RunAt(kX86CodeBase, 4U);
    EXPECT_EQ(h.Gpr(X86Gpr::RBX), kX86StackTop - 8ULL);
    EXPECT_EQ(h.Gpr(X86Gpr::RSP), kX86StackTop - 0x40ULL);
    EXPECT_EQ(h.ReadU64(kX86StackTop - 8ULL), kX86StackTop - 0x40ULL);
  }

  // 7. `LOCK XADD`, `LOCK CMPXCHG`, `LOCK CMPXCHG16B`, `LOCK ADD`, and invalid `LOCK`.
  {
    X86FrontendHarness h;
    h.WriteU64(kX86DataBase, 100ULL);
    X86Asm a;
    a.Lock().Xadd(8, X86Gpr::RDI, 0, X86Gpr::RSI);
    h.WriteBytes(kX86CodeBase, a.Bytes());
    h.SetGpr(X86Gpr::RDI, kX86DataBase);
    h.SetGpr(X86Gpr::RSI, 23ULL);
    h.RunAt(kX86CodeBase, 1U);
    EXPECT_EQ(h.Gpr(X86Gpr::RSI), 100ULL);
    EXPECT_EQ(h.ReadU64(kX86DataBase), 123ULL);

    // LOCK CMPXCHG match then mismatch.
    a.Clear();
    a.Lock().Cmpxchg(8, X86Gpr::RDI, 0, X86Gpr::RSI);
    h.WriteBytes(kX86CodeBase, a.Bytes());
    h.SetGpr(X86Gpr::RAX, 123ULL);
    h.SetGpr(X86Gpr::RSI, 456ULL);
    h.RunAt(kX86CodeBase, 1U);
    EXPECT_EQ(h.ReadU64(kX86DataBase), 456ULL);
    EXPECT_NE(h.Rflags() & prism::kX86RflagsZf, 0ULL);

    h.SetGpr(X86Gpr::RAX, 999ULL);
    h.SetGpr(X86Gpr::RSI, 789ULL);
    h.RunAt(kX86CodeBase, 1U);
    EXPECT_EQ(h.ReadU64(kX86DataBase), 456ULL);
    EXPECT_EQ(h.Gpr(X86Gpr::RAX), 456ULL);
    EXPECT_EQ(h.Rflags() & prism::kX86RflagsZf, 0ULL);

    // LOCK CMPXCHG16B [RDI] (16-byte aligned) match and unaligned #GP(0).
    h.WriteU64(kX86DataBase, 0x1111ULL);
    h.WriteU64(kX86DataBase + 8ULL, 0x2222ULL);
    h.WriteBytes(kX86CodeBase, {0xF0, 0x48, 0x0F, 0xC7, 0x0F});  // LOCK CMPXCHG16B [RDI]
    h.SetGpr(X86Gpr::RAX, 0x1111ULL);
    h.SetGpr(X86Gpr::RDX, 0x2222ULL);
    h.SetGpr(X86Gpr::RBX, 0x3333ULL);
    h.SetGpr(X86Gpr::RCX, 0x4444ULL);
    h.RunAt(kX86CodeBase, 1U);
    EXPECT_EQ(h.ReadU64(kX86DataBase), 0x3333ULL);
    EXPECT_EQ(h.ReadU64(kX86DataBase + 8ULL), 0x4444ULL);
    EXPECT_NE(h.Rflags() & prism::kX86RflagsZf, 0ULL);

    h.SetGpr(X86Gpr::RDI, kX86DataBase + 8ULL);  // Unaligned 16B -> #GP(0)
    h.RunAt(kX86CodeBase, 1U);
    EXPECT_TRUE(h.cpu.trap_pending);
    EXPECT_EQ(prism::UnpackX86TrapVector(h.cpu.pending_trap.code),
              static_cast<uint8_t>(prism::X86Exception::GP));

    // LOCK CMPXCHG8B [RDI] match and mismatch.
    h.SetGpr(X86Gpr::RDI, kX86DataBase);
    h.WriteU64(kX86DataBase, 0x2222'2222'1111'1111ULL);
    h.WriteBytes(kX86CodeBase, {0xF0, 0x0F, 0xC7, 0x0F});  // LOCK CMPXCHG8B [RDI]
    h.SetRflags(prism::kX86RflagsCf | prism::kX86RflagsSf);
    h.SetGpr(X86Gpr::RAX, 0xFFFF'0000'1111'1111ULL);
    h.SetGpr(X86Gpr::RDX, 0xFFFF'0000'2222'2222ULL);
    h.SetGpr(X86Gpr::RBX, 0x3333'3333ULL);
    h.SetGpr(X86Gpr::RCX, 0x4444'4444ULL);
    h.RunAt(kX86CodeBase, 1U);
    EXPECT_EQ(h.ReadU64(kX86DataBase), 0x4444'4444'3333'3333ULL);
    EXPECT_EQ(h.Gpr(X86Gpr::RAX), 0xFFFF'0000'1111'1111ULL);
    EXPECT_EQ(h.Gpr(X86Gpr::RDX), 0xFFFF'0000'2222'2222ULL);
    EXPECT_NE(h.Rflags() & prism::kX86RflagsZf, 0ULL);
    EXPECT_NE(h.Rflags() & prism::kX86RflagsCf, 0ULL);
    EXPECT_NE(h.Rflags() & prism::kX86RflagsSf, 0ULL);

    h.SetGpr(X86Gpr::RAX, 0x0ULL);
    h.RunAt(kX86CodeBase, 1U);
    EXPECT_EQ(h.ReadU64(kX86DataBase), 0x4444'4444'3333'3333ULL);
    EXPECT_EQ(h.Gpr(X86Gpr::RAX), 0x0000'0000'3333'3333ULL);
    EXPECT_EQ(h.Gpr(X86Gpr::RDX), 0x0000'0000'4444'4444ULL);
    EXPECT_EQ(h.Rflags() & prism::kX86RflagsZf, 0ULL);

    // LOCK CMPXCHG8B on a present read-only page must raise #PF(P|W) with RAX/RDX/RFLAGS intact.
    ASSERT_TRUE(h.bus.WritePhys(0x32000ULL + 8ULL, 8U, (1ULL << 0) | (1ULL << 5) | (1ULL << 7)));
    h.mmu.FlushPagedTlb();
    const uint64_t ro_va = 0x20'0000ULL + kX86DataBase;
    const uint64_t pre_flags =
        prism::kX86RflagsCf | prism::kX86RflagsSf | prism::kX86RflagsReserved1;
    h.SetRflags(pre_flags);
    h.SetGpr(X86Gpr::RDI, ro_va);
    h.SetGpr(X86Gpr::RAX, 0xFFFF'0000'1111'1111ULL);
    h.SetGpr(X86Gpr::RDX, 0xFFFF'0000'2222'2222ULL);
    h.RunAt(kX86CodeBase, 1U);
    EXPECT_TRUE(h.cpu.trap_pending);
    EXPECT_EQ(prism::UnpackX86TrapVector(h.cpu.pending_trap.code),
              static_cast<uint8_t>(prism::X86Exception::PF));
    EXPECT_TRUE(prism::UnpackX86TrapHasErrorCode(h.cpu.pending_trap.code));
    EXPECT_EQ(prism::UnpackX86TrapErrorCode(h.cpu.pending_trap.code), 0x3U);
    EXPECT_EQ(h.Gpr(X86Gpr::RAX), 0xFFFF'0000'1111'1111ULL);
    EXPECT_EQ(h.Gpr(X86Gpr::RDX), 0xFFFF'0000'2222'2222ULL);
    EXPECT_EQ(h.Rflags(), pre_flags);

    // 8/16-bit ADC/SBB targeting a present read-only page must leave RFLAGS untouched on #PF(P|W).
    h.WriteU64(kX86DataBase, 0x00FFULL);
    h.SetGpr(X86Gpr::RDI, ro_va);
    h.SetGpr(X86Gpr::RAX, 0x0001ULL);
    const uint64_t adc_pre_flags = prism::kX86RflagsCf | prism::kX86RflagsOf | prism::kX86RflagsSf |
                                   prism::kX86RflagsReserved1;
    h.SetRflags(adc_pre_flags);
    h.WriteBytes(kX86CodeBase, {0x10, 0x07});  // ADC byte ptr [RDI], AL (0xFF + 1 + CF -> CF/ZF)
    h.RunAt(kX86CodeBase, 1U);
    EXPECT_TRUE(h.cpu.trap_pending);
    EXPECT_EQ(prism::UnpackX86TrapVector(h.cpu.pending_trap.code),
              static_cast<uint8_t>(prism::X86Exception::PF));
    EXPECT_EQ(prism::UnpackX86TrapErrorCode(h.cpu.pending_trap.code), 0x3U);
    EXPECT_EQ(h.Rflags(), adc_pre_flags);

    h.WriteBytes(kX86CodeBase, {0x66, 0x19, 0x07});  // SBB word ptr [RDI], AX
    h.SetRflags(adc_pre_flags);
    h.RunAt(kX86CodeBase, 1U);
    EXPECT_TRUE(h.cpu.trap_pending);
    EXPECT_EQ(prism::UnpackX86TrapVector(h.cpu.pending_trap.code),
              static_cast<uint8_t>(prism::X86Exception::PF));
    EXPECT_EQ(prism::UnpackX86TrapErrorCode(h.cpu.pending_trap.code), 0x3U);
    EXPECT_EQ(h.Rflags(), adc_pre_flags);

    h.SetGpr(X86Gpr::RDI, kX86DataBase);

    // LOCK ADD, LOCK INC (preserves CF), and LOCK BTS on memory.
    h.WriteU64(kX86DataBase, 10ULL);
    h.WriteBytes(kX86CodeBase, {0xF0, 0x48, 0x01, 0x37,                // LOCK ADD [RDI], RSI
                                0xF0, 0x48, 0xFF, 0x07,                // LOCK INC [RDI]
                                0xF0, 0x48, 0x0F, 0xBA, 0x2F, 0x05});  // LOCK BTS [RDI], 5
    h.SetGpr(X86Gpr::RSI, 5ULL);
    h.SetRflags(prism::kX86RflagsCf);
    h.RunAt(kX86CodeBase, 3U);
    EXPECT_EQ(h.ReadU64(kX86DataBase), 48ULL);          // 10 + 5 + 1 = 16, | (1 << 5) = 48
    EXPECT_EQ(h.Rflags() & prism::kX86RflagsCf, 0ULL);  // bit 5 was previously 0

    // LOCK on register-only ADD must raise #UD.
    a.Clear();
    a.Lock().Add(8, X86Gpr::RAX, X86Gpr::RBX);
    h.WriteBytes(kX86CodeBase, a.Bytes());
    h.RunAt(kX86CodeBase, 1U);
    EXPECT_TRUE(h.cpu.trap_pending);
    EXPECT_EQ(prism::UnpackX86TrapVector(h.cpu.pending_trap.code),
              static_cast<uint8_t>(prism::X86Exception::UD));
  }
}

TEST(X86TranslatorAluTest, LazyCcFusionMatchesArchitecturalEvalCond) {
  auto check_op = [](prism::X86CcOp cc_op, uint64_t a, uint64_t b, uint64_t res,
                     std::initializer_list<uint8_t> ccs) {
    prism::X86HelperTable helpers = prism::MakeDefaultX86Helpers();
    for (uint8_t cc : ccs) {
      prism::IrBuilder builder(kX86CodeBase);
      builder.SetGpr0IsZero(false);
      prism::X86TransCtx ctx{builder,      helpers,           prism::X86TbSpecFlags{},
                             kX86CodeBase, kX86CodeBase + 1U, 0U};
      const prism::IrTemp ta = builder.EmitConst(a);
      const prism::IrTemp tb = builder.EmitConst(b);
      const prism::IrTemp td = builder.EmitConst(res);
      ctx.SetLazyCc(cc_op, td, ta, tb);

      prism::X86FusedCond fused{};
      ASSERT_TRUE(ctx.TryFuseCond(cc, fused))
          << "cc_op=" << static_cast<int>(cc_op) << " cc=" << static_cast<int>(cc);
      const prism::IrTemp bit = builder.EmitSetCond(fused.cond, fused.lhs, fused.rhs);
      builder.EmitWriteGpr(0U, bit);
      builder.EmitExitDirect(0U, kX86CodeBase + 1U, 1U);

      prism::IrBlock blk = builder.TakeBlock();
      EXPECT_TRUE(prism::VerifyIr(blk));

      prism::CpuState cpu{};
      prism::RunIrBlock(blk, cpu, {});

      prism::CpuState oracle{};
      prism::X86CcOpSlot(oracle) = static_cast<uint64_t>(cc_op);
      prism::X86CcDst(oracle) = res;
      prism::X86CcSrc(oracle) = a;
      prism::X86CcSrc2(oracle) = b;
      prism::X86Rflags(oracle) = prism::kX86DefaultRflags;
      EXPECT_EQ(cpu.gpr[0], prism::EvaluateX86Cond(cc, oracle) ? 1ULL : 0ULL)
          << "cc_op=" << static_cast<int>(cc_op) << " cc=" << static_cast<int>(cc) << " a=" << a
          << " b=" << b;
    }
  };

  const std::array<uint64_t, 4> vals = {0ULL, 1ULL, 0x7FFF'FFFF'FFFF'FFFFULL,
                                        0xFFFF'FFFF'FFFF'FFFFULL};
  for (uint64_t a : vals) {
    for (uint64_t b : vals) {
      check_op(prism::X86CcOp::SUB64, a, b, a - b, {2, 3, 4, 5, 6, 7, 8, 9, 12, 13, 14, 15});
      check_op(prism::X86CcOp::LOGIC64, a, b, a & b, {0, 1, 2, 3, 4, 5, 8, 9});
      check_op(prism::X86CcOp::ADD64, a, b, a + b, {4, 5, 8, 9});
    }
  }
}

TEST(X86TranslatorAluTest, PageBoundaryStraddleAndSsStackCanonicalFault) {
  // 1. Stop before a page-crossing instruction unless `spec.straddle == true`.
  {
    X86FrontendHarness h;
    // Place `NOP` at 0x1FFD, then `MOV EAX, 0x12345678` (5 bytes: 0x1FFE..0x2002), then `NOP`.
    h.WriteBytes(0x1FFDULL, {0x90, 0xB8, 0x78, 0x56, 0x34, 0x12, 0x90});
    const prism::IrBlock blk = h.RunAt(0x1FFDULL);
    EXPECT_EQ(blk.guest_insn_count, 1U);
    EXPECT_EQ(h.cpu.pc, 0x1FFEULL);

    prism::X86TbSpecFlags straddle =
        h.sysregs.CaptureSpecFlags(h.cpu, /*is_straddle=*/true, /*allow_pcrel=*/false, 0U);
    const prism::IrBlock sblk = h.RunAt(0x1FFEULL, 0U, &straddle);
    EXPECT_EQ(sblk.guest_insn_count, 1U);
    EXPECT_EQ(h.cpu.pc, 0x2003ULL);
    EXPECT_EQ(h.Gpr(X86Gpr::RAX), 0x1234'5678ULL);
  }

  // 2. Non-canonical `RSP` on `PUSH` and `[RBP - 4]` raises `#SS(0)` (vector 12, err = 0),
  //    while non-canonical `[RAX]` raises `#GP(0)` (vector 13, err = 0).
  {
    X86FrontendHarness h;
    X86Asm a;
    a.Push(X86Gpr::RBX);
    h.WriteBytes(kX86CodeBase, a.Bytes());
    // `RSP - 8` lands on `0x0000'8000'0000'0000` (non-canonical).
    h.SetGpr(X86Gpr::RSP, 0x0000'8000'0000'0008ULL);
    h.RunAt(kX86CodeBase, 1U);
    EXPECT_TRUE(h.cpu.trap_pending);
    EXPECT_EQ(prism::UnpackX86TrapVector(h.cpu.pending_trap.code),
              static_cast<uint8_t>(prism::X86Exception::SS));
    EXPECT_TRUE(prism::UnpackX86TrapHasErrorCode(h.cpu.pending_trap.code));
    EXPECT_EQ(prism::UnpackX86TrapErrorCode(h.cpu.pending_trap.code), 0U);
    EXPECT_EQ(h.Gpr(X86Gpr::RSP), 0x0000'8000'0000'0008ULL);

    // Canonical hole crossing on `PUSH` (`RSP - 8 = 0x0000'7FFF'FFFF'FFFC`).
    h.SetGpr(X86Gpr::RSP, 0x0000'8000'0000'0004ULL);
    h.RunAt(kX86CodeBase, 1U);
    EXPECT_TRUE(h.cpu.trap_pending);
    EXPECT_EQ(prism::UnpackX86TrapVector(h.cpu.pending_trap.code),
              static_cast<uint8_t>(prism::X86Exception::SS));

    // Canonical hole crossing on `[RBP - 4]` (starts at 0x0000'7FFF'FFFF'FFFC, 8-byte load).
    a.Clear();
    a.LoadMem(8, X86Gpr::RAX, X86Gpr::RBP, -4);
    h.WriteBytes(kX86CodeBase, a.Bytes());
    h.SetGpr(X86Gpr::RBP, 0x0000'8000'0000'0000ULL);
    h.RunAt(kX86CodeBase, 1U);
    EXPECT_TRUE(h.cpu.trap_pending);
    EXPECT_EQ(prism::UnpackX86TrapVector(h.cpu.pending_trap.code),
              static_cast<uint8_t>(prism::X86Exception::SS));

    // Non-SS `[RAX]` raises `#GP(0)`.
    a.Clear();
    a.LoadMem(8, X86Gpr::RCX, X86Gpr::RAX, 0);
    h.WriteBytes(kX86CodeBase, a.Bytes());
    h.SetGpr(X86Gpr::RAX, 0x0000'8000'0000'0000ULL);
    h.RunAt(kX86CodeBase, 1U);
    EXPECT_TRUE(h.cpu.trap_pending);
    EXPECT_EQ(prism::UnpackX86TrapVector(h.cpu.pending_trap.code),
              static_cast<uint8_t>(prism::X86Exception::GP));
  }

  // 3. `FS:` / `GS:` segment bases + `0x67` 32-bit address-size truncation + `LEA` ignores seg.
  {
    X86FrontendHarness h;
    h.WriteU64(kX86DataBase + 0x20ULL, 0xCAFE'BABE'DEAD'BEEFULL);
    prism::X86FsBase(h.cpu) = kX86DataBase;
    // 64 67 48 8B 00  -> MOV RAX, FS:[EAX] (EAX wraps upper 32 bits before adding FS_BASE)
    h.WriteBytes(kX86CodeBase, {0x64, 0x67, 0x48, 0x8B, 0x00});
    h.SetGpr(X86Gpr::RAX, 0xFFFF'0000'0000'0020ULL);
    h.RunAt(kX86CodeBase, 1U);
    EXPECT_EQ(h.Gpr(X86Gpr::RAX), 0xCAFE'BABE'DEAD'BEEFULL);

    // `LEA RBX, FS:[RCX + 0x10]` must ignore `FS_BASE`.
    h.WriteBytes(kX86CodeBase, {0x64, 0x48, 0x8D, 0x59, 0x10});
    h.SetGpr(X86Gpr::RCX, 0x200ULL);
    h.RunAt(kX86CodeBase, 1U);
    EXPECT_EQ(h.Gpr(X86Gpr::RBX), 0x210ULL);
  }

  // 4. `POP [RSP + 8]` evaluates destination using post-increment `RSP`.
  {
    X86FrontendHarness h;
    h.WriteU64(kX86StackTop, 0xABCD'1234'5678'9EF0ULL);
    h.WriteBytes(kX86CodeBase, {0x8F, 0x44, 0x24, 0x08});  // POP qword ptr [RSP + 8]
    h.SetGpr(X86Gpr::RSP, kX86StackTop);
    h.RunAt(kX86CodeBase, 1U);
    EXPECT_EQ(h.Gpr(X86Gpr::RSP), kX86StackTop + 8ULL);
    EXPECT_EQ(h.ReadU64(kX86StackTop + 16ULL), 0xABCD'1234'5678'9EF0ULL);
  }
}

namespace {

class TestIoPortDev final : public prism::IoPortDevice {
 public:
  uint32_t ReadPort(uint16_t offset, uint8_t size) override {
    if (offset >= regs.size()) {
      return 0U;
    }
    uint32_t val = 0U;
    for (uint8_t i = 0U; i < size && (offset + i) < regs.size(); ++i) {
      val |= static_cast<uint32_t>(regs[offset + i]) << (i * 8U);
    }
    return val;
  }

  void WritePort(uint16_t offset, uint8_t size, uint32_t value) override {
    last_write_offset = offset;
    last_write_size = size;
    last_write_val = value;
    for (uint8_t i = 0U; i < size && (offset + i) < regs.size(); ++i) {
      regs[offset + i] = static_cast<uint8_t>((value >> (i * 8U)) & 0xFFU);
    }
  }

  void Reset() override { regs.fill(0U); }

  std::array<uint8_t, 8> regs{};
  uint16_t last_write_offset = 0U;
  uint8_t last_write_size = 0U;
  uint32_t last_write_val = 0U;
};

}  // namespace

TEST(X86TranslatorCtrlSysTest, FusedJccCmovSetccCallRetRepStringsAndSysOps) {
  auto set_user_page = [](X86FrontendHarness& h, bool user) {
    constexpr prism::Addr kPml4 = 0x30000ULL;
    constexpr prism::Addr kPdpt = 0x31000ULL;
    constexpr prism::Addr kPd = 0x32000ULL;
    constexpr uint64_t kU = 1ULL << 2;
    const uint64_t u_bit = user ? kU : 0ULL;
    ASSERT_TRUE(
        h.bus.WritePhys(kPml4, 8U, (kPdpt | (1ULL << 0) | (1ULL << 1) | (1ULL << 5)) | u_bit));
    ASSERT_TRUE(
        h.bus.WritePhys(kPdpt, 8U, (kPd | (1ULL << 0) | (1ULL << 1) | (1ULL << 5)) | u_bit));
    constexpr uint64_t kPdFlags =
        (1ULL << 0) | (1ULL << 1) | (1ULL << 5) | (1ULL << 6) | (1ULL << 7);
    ASSERT_TRUE(h.bus.WritePhys(kPd, 8U, kPdFlags | u_bit));
    h.mmu.FlushPagedTlb();
    h.mmu.SyncActiveTlb(h.cpu, h.sysregs);
  };

  // 1. `CMP RAX, RBX; JGE target` fuses into inline `BRANCH_COND` with ZERO `CALL_HELPER`.
  {
    X86FrontendHarness h;
    X86Asm a;
    a.Cmp(8, X86Gpr::RAX, X86Gpr::RBX);
    a.JccRel32(0xDU, 0x20);  // JGE +0x20
    const std::vector<uint8_t> code = a.Bytes();
    const prism::Addr fallthrough = kX86CodeBase + code.size();
    const prism::Addr target = fallthrough + 0x20ULL;
    h.WriteBytes(kX86CodeBase, code);

    // Signed taken: -1 >= -5.
    h.SetGpr(X86Gpr::RAX, static_cast<uint64_t>(-1LL));
    h.SetGpr(X86Gpr::RBX, static_cast<uint64_t>(-5LL));
    const prism::IrBlock blk = h.RunAt(kX86CodeBase);
    EXPECT_EQ(h.cpu.pc, target);
    EXPECT_EQ(blk.guest_insn_count, 2U);

    uint32_t call_helpers = 0U;
    uint32_t branch_conds = 0U;
    for (const auto& inst : blk.insts) {
      if (inst.op == prism::IrOp::CALL_HELPER) {
        ++call_helpers;
      } else if (inst.op == prism::IrOp::BRANCH_COND) {
        ++branch_conds;
      }
    }
    EXPECT_EQ(call_helpers, 0U);
    EXPECT_EQ(branch_conds, 1U);

    // Signed not-taken: -5 >= 1 is false.
    h.SetGpr(X86Gpr::RAX, static_cast<uint64_t>(-5LL));
    h.SetGpr(X86Gpr::RBX, 1ULL);
    h.RunAt(kX86CodeBase);
    EXPECT_EQ(h.cpu.pc, fallthrough);
  }

  // 2. `JMP`, `JRCXZ`, `LOOP`/`LOOPE`/`LOOPNE`, `CALL`/`RET`/`RET imm16`/`LEAVE`.
  {
    X86FrontendHarness h;
    X86Asm a;
    a.JmpRel8(0x10);
    h.WriteBytes(kX86CodeBase, a.Bytes());
    h.RunAt(kX86CodeBase);
    EXPECT_EQ(h.cpu.pc, kX86CodeBase + 2ULL + 0x10ULL);

    a.Clear();
    a.JmpReg(X86Gpr::R9);
    h.WriteBytes(kX86CodeBase, a.Bytes());
    h.SetGpr(X86Gpr::R9, kX86CodeBase + 0x80ULL);
    h.RunAt(kX86CodeBase);
    EXPECT_EQ(h.cpu.pc, kX86CodeBase + 0x80ULL);

    // JRCXZ taken (RCX == 0) and not-taken (RCX == 1).
    h.WriteBytes(kX86CodeBase, {0xE3, 0x0C});  // JRCXZ +12
    h.SetGpr(X86Gpr::RCX, 0ULL);
    h.RunAt(kX86CodeBase);
    EXPECT_EQ(h.cpu.pc, kX86CodeBase + 14ULL);
    h.SetGpr(X86Gpr::RCX, 1ULL);
    h.RunAt(kX86CodeBase);
    EXPECT_EQ(h.cpu.pc, kX86CodeBase + 2ULL);

    // LOOP / LOOPE / LOOPNE.
    h.WriteBytes(kX86CodeBase, {0xE2, 0x08});  // LOOP +8
    h.SetGpr(X86Gpr::RCX, 2ULL);
    h.RunAt(kX86CodeBase);
    EXPECT_EQ(h.Gpr(X86Gpr::RCX), 1ULL);
    EXPECT_EQ(h.cpu.pc, kX86CodeBase + 10ULL);
    h.RunAt(kX86CodeBase);
    EXPECT_EQ(h.Gpr(X86Gpr::RCX), 0ULL);
    EXPECT_EQ(h.cpu.pc, kX86CodeBase + 2ULL);

    h.WriteBytes(kX86CodeBase, {0xE1, 0x08});  // LOOPE +8
    h.SetGpr(X86Gpr::RCX, 2ULL);
    h.SetRflags(prism::kX86RflagsZf);
    h.RunAt(kX86CodeBase);
    EXPECT_EQ(h.Gpr(X86Gpr::RCX), 1ULL);
    EXPECT_EQ(h.cpu.pc, kX86CodeBase + 10ULL);
    h.SetRflags(0ULL);
    h.RunAt(kX86CodeBase);
    EXPECT_EQ(h.Gpr(X86Gpr::RCX), 0ULL);
    EXPECT_EQ(h.cpu.pc, kX86CodeBase + 2ULL);

    h.WriteBytes(kX86CodeBase, {0xE0, 0x08});  // LOOPNE +8
    h.SetGpr(X86Gpr::RCX, 2ULL);
    h.SetRflags(0ULL);
    h.RunAt(kX86CodeBase);
    EXPECT_EQ(h.Gpr(X86Gpr::RCX), 1ULL);
    EXPECT_EQ(h.cpu.pc, kX86CodeBase + 10ULL);
    h.SetRflags(prism::kX86RflagsZf);
    h.RunAt(kX86CodeBase);
    EXPECT_EQ(h.Gpr(X86Gpr::RCX), 0ULL);
    EXPECT_EQ(h.cpu.pc, kX86CodeBase + 2ULL);

    // CALL rel32, CALL r64, LEAVE, RET, RET imm16.
    a.Clear();
    a.CallRel32(0x40);
    h.WriteBytes(kX86CodeBase, a.Bytes());
    h.SetGpr(X86Gpr::RSP, kX86StackTop);
    h.RunAt(kX86CodeBase);
    EXPECT_EQ(h.cpu.pc, kX86CodeBase + 5ULL + 0x40ULL);
    EXPECT_EQ(h.Gpr(X86Gpr::RSP), kX86StackTop - 8ULL);
    EXPECT_EQ(h.ReadU64(kX86StackTop - 8ULL), kX86CodeBase + 5ULL);

    a.Clear();
    a.Leave();
    a.RetImm16(0x10);
    h.WriteBytes(kX86CodeBase + 0x45ULL, a.Bytes());
    h.WriteU64(kX86StackTop - 0x20ULL, 0xCAFE'BABEULL);           // saved RBP
    h.WriteU64(kX86StackTop - 0x18ULL, kX86CodeBase + 0x100ULL);  // return RIP
    h.SetGpr(X86Gpr::RBP, kX86StackTop - 0x20ULL);
    h.SetGpr(X86Gpr::RSP, kX86StackTop - 0x40ULL);
    h.RunAt(kX86CodeBase + 0x45ULL);
    EXPECT_EQ(h.Gpr(X86Gpr::RBP), 0xCAFE'BABEULL);
    EXPECT_EQ(h.Gpr(X86Gpr::RSP), kX86StackTop - 0x18ULL + 8ULL + 0x10ULL);
    EXPECT_EQ(h.cpu.pc, kX86CodeBase + 0x100ULL);

    // Non-canonical `RET` target must raise `#GP(0)` leaving `RSP` untouched.
    a.Clear();
    a.Ret();
    h.WriteBytes(kX86CodeBase, a.Bytes());
    h.WriteU64(kX86StackTop - 8ULL, 0x0000'8000'0000'0000ULL);
    h.SetGpr(X86Gpr::RSP, kX86StackTop - 8ULL);
    h.RunAt(kX86CodeBase);
    EXPECT_TRUE(h.cpu.trap_pending);
    EXPECT_EQ(prism::UnpackX86TrapVector(h.cpu.pending_trap.code),
              static_cast<uint8_t>(prism::X86Exception::GP));
    EXPECT_EQ(h.Gpr(X86Gpr::RSP), kX86StackTop - 8ULL);
  }

  // 3. `CMOVcc` (including 32-bit zero-extension when FALSE) and `SETcc` (reg + mem).
  {
    X86FrontendHarness h;
    X86Asm a;
    a.Cmp(8, X86Gpr::RAX, X86Gpr::RBX);
    a.Cmovcc(4, 0x4U, X86Gpr::RCX, X86Gpr::RDX);        // CMOVE ECX, EDX (false -> still zero-ext!)
    a.Cmovcc(8, 0x5U, X86Gpr::R8, X86Gpr::RDX);         // CMOVNE R8, RDX (true)
    a.Setcc(0x5U, X86Gpr::RSI);                         // SETNE SIL
    a.EmitByte(0x0FU).EmitByte(0x95U).EmitByte(0x07U);  // SETNE byte ptr [RDI]
    h.WriteBytes(kX86CodeBase, a.Bytes());
    h.WriteU64(kX86DataBase, 0ULL);
    h.SetGpr(X86Gpr::RAX, 10ULL);
    h.SetGpr(X86Gpr::RBX, 20ULL);
    h.SetGpr(X86Gpr::RCX, 0xDEAD'BEEF'1234'5678ULL);
    h.SetGpr(X86Gpr::RDX, 0xAAAA'BBBB'CCCC'DDDDULL);
    h.SetGpr(X86Gpr::R8, 0ULL);
    h.SetGpr(X86Gpr::RSI, 0xFFFF'FFFF'FFFF'FF00ULL);
    h.SetGpr(X86Gpr::RDI, kX86DataBase);
    const prism::IrBlock blk = h.RunAt(kX86CodeBase, 5U);
    EXPECT_EQ(h.Gpr(X86Gpr::RCX), 0x0000'0000'1234'5678ULL);
    EXPECT_EQ(h.Gpr(X86Gpr::R8), 0xAAAA'BBBB'CCCC'DDDDULL);
    EXPECT_EQ(h.Gpr(X86Gpr::RSI), 0xFFFF'FFFF'FFFF'FF01ULL);
    EXPECT_EQ(h.ReadU32(kX86DataBase), 1U);
    for (const auto& inst : blk.insts) {
      EXPECT_NE(inst.op, prism::IrOp::CALL_HELPER);
    }
  }

  // 4. Flag ops: `CLC`/`STC`/`CMC`/`CLD`/`STD`/`LAHF`/`SAHF`/`PUSHF`/`POPF`.
  {
    X86FrontendHarness h;
    X86Asm a;
    a.Stc().Cmc().Stc().Std();
    a.EmitByte(0x9FU);  // LAHF
    a.EmitByte(0x9CU);  // PUSHFQ
    a.Cld().Clc();
    a.EmitByte(0x9DU);  // POPFQ
    h.WriteBytes(kX86CodeBase, a.Bytes());
    h.SetRflags(0ULL);
    h.SetGpr(X86Gpr::RAX, 0ULL);
    h.RunAt(kX86CodeBase, 9U);
    EXPECT_NE(h.Rflags() & prism::kX86RflagsCf, 0ULL);
    EXPECT_NE(h.Rflags() & prism::kX86RflagsDf, 0ULL);
    EXPECT_NE((h.Gpr(X86Gpr::RAX) >> 8) & prism::kX86RflagsCf, 0ULL);

    // SAHF restores SF/ZF/AF/PF/CF from AH without clobbering OF.
    h.WriteBytes(kX86CodeBase, {0x9EU});  // SAHF
    h.SetRflags(prism::kX86RflagsOf);
    h.SetGpr(X86Gpr::RAX, (prism::kX86RflagsZf | prism::kX86RflagsCf) << 8);
    h.RunAt(kX86CodeBase, 1U);
    EXPECT_NE(h.Rflags() & prism::kX86RflagsOf, 0ULL);
    EXPECT_NE(h.Rflags() & prism::kX86RflagsZf, 0ULL);
    EXPECT_NE(h.Rflags() & prism::kX86RflagsCf, 0ULL);

    // Ring 3 `POPFQ` cannot elevate `IOPL` or change `IF` when `CPL > IOPL`.
    set_user_page(h, true);
    h.sysregs.SetCpl(3U);
    h.mmu.SyncActiveTlb(h.cpu, h.sysregs);
    h.SetRflags(prism::kX86RflagsReserved1);
    h.WriteU64(kX86StackTop - 8ULL,
               prism::kX86RflagsIoplMask | prism::kX86RflagsIf | prism::kX86RflagsCf);
    h.SetGpr(X86Gpr::RSP, kX86StackTop - 8ULL);
    h.WriteBytes(kX86CodeBase, {0x9DU});  // POPFQ
    h.RunAt(kX86CodeBase, 1U);
    EXPECT_EQ(h.Rflags() & prism::kX86RflagsIoplMask, 0ULL);
    EXPECT_EQ(h.Rflags() & prism::kX86RflagsIf, 0ULL);
    EXPECT_NE(h.Rflags() & prism::kX86RflagsCf, 0ULL);
  }

  // 5. String ops: `REP MOVSB`, `REP STOSQ`, `REPE CMPSB`, `REPNE SCASB` (DF=0 & DF=1), `LODSB`,
  //    plus mid-loop `stop_requested` yield without double-counting `instret`.
  {
    X86FrontendHarness h;
    const prism::Addr src_buf = kX86DataBase;
    const prism::Addr dst_buf = kX86DataBase + 0x100ULL;
    h.WriteBytes(src_buf, {'P', 'R', 'I', 'S', 'M', '!'});

    // REP MOVSB forward (DF=0).
    X86Asm a;
    a.Cld().Rep().Movs(1);
    h.WriteBytes(kX86CodeBase, a.Bytes());
    h.SetGpr(X86Gpr::RSI, src_buf);
    h.SetGpr(X86Gpr::RDI, dst_buf);
    h.SetGpr(X86Gpr::RCX, 6ULL);
    h.RunAt(kX86CodeBase, 2U);
    EXPECT_EQ(h.Gpr(X86Gpr::RCX), 0ULL);
    EXPECT_EQ(h.Gpr(X86Gpr::RSI), src_buf + 6ULL);
    EXPECT_EQ(h.Gpr(X86Gpr::RDI), dst_buf + 6ULL);
    EXPECT_EQ(std::memcmp(h.bus.DramHostPtr(dst_buf, 6U), "PRISM!", 6U), 0);

    // REP MOVSB backward (DF=1).
    const prism::Addr dst_rev = kX86DataBase + 0x200ULL;
    a.Clear();
    a.Std().Rep().Movs(1);
    h.WriteBytes(kX86CodeBase, a.Bytes());
    h.SetGpr(X86Gpr::RSI, src_buf + 5ULL);
    h.SetGpr(X86Gpr::RDI, dst_rev + 5ULL);
    h.SetGpr(X86Gpr::RCX, 6ULL);
    h.RunAt(kX86CodeBase, 2U);
    EXPECT_EQ(h.Gpr(X86Gpr::RCX), 0ULL);
    EXPECT_EQ(std::memcmp(h.bus.DramHostPtr(dst_rev, 6U), "PRISM!", 6U), 0);

    // REP STOSQ forward (DF=0) and backward (DF=1).
    const prism::Addr stos_buf = kX86DataBase + 0x300ULL;
    a.Clear();
    a.Cld().Rep().Stos(8);
    h.WriteBytes(kX86CodeBase, a.Bytes());
    h.SetGpr(X86Gpr::RAX, 0x1122'3344'5566'7788ULL);
    h.SetGpr(X86Gpr::RDI, stos_buf);
    h.SetGpr(X86Gpr::RCX, 3ULL);
    h.RunAt(kX86CodeBase, 2U);
    EXPECT_EQ(h.ReadU64(stos_buf), 0x1122'3344'5566'7788ULL);
    EXPECT_EQ(h.ReadU64(stos_buf + 8ULL), 0x1122'3344'5566'7788ULL);
    EXPECT_EQ(h.ReadU64(stos_buf + 16ULL), 0x1122'3344'5566'7788ULL);

    a.Clear();
    a.Std().Rep().Stos(8);
    h.WriteBytes(kX86CodeBase, a.Bytes());
    h.SetGpr(X86Gpr::RAX, 0xDEAD'BEEF'CAFE'BABEULL);
    h.SetGpr(X86Gpr::RDI, stos_buf + 16ULL);
    h.SetGpr(X86Gpr::RCX, 2ULL);
    h.RunAt(kX86CodeBase, 2U);
    EXPECT_EQ(h.ReadU64(stos_buf + 16ULL), 0xDEAD'BEEF'CAFE'BABEULL);
    EXPECT_EQ(h.ReadU64(stos_buf + 8ULL), 0xDEAD'BEEF'CAFE'BABEULL);
    EXPECT_EQ(h.Gpr(X86Gpr::RDI), stos_buf);

    // REPE CMPSB stops on mismatch (index 3: 'S' vs 'X').
    h.WriteBytes(dst_buf, {'P', 'R', 'I', 'X', 'M', '!'});
    a.Clear();
    a.Cld().Rep().Cmps(1);
    h.WriteBytes(kX86CodeBase, a.Bytes());
    h.SetGpr(X86Gpr::RSI, src_buf);
    h.SetGpr(X86Gpr::RDI, dst_buf);
    h.SetGpr(X86Gpr::RCX, 6ULL);
    h.RunAt(kX86CodeBase, 2U);
    EXPECT_EQ(h.Gpr(X86Gpr::RCX), 2ULL);
    EXPECT_EQ(h.Gpr(X86Gpr::RSI), src_buf + 4ULL);
    EXPECT_EQ(h.Rflags() & prism::kX86RflagsZf, 0ULL);

    // REPNE SCASB forward & backward finds 'M' at offset 4.
    a.Clear();
    a.Cld().Repne().Scas(1);
    h.WriteBytes(kX86CodeBase, a.Bytes());
    h.SetGpr(X86Gpr::RAX, 'M');
    h.SetGpr(X86Gpr::RDI, src_buf);
    h.SetGpr(X86Gpr::RCX, 6ULL);
    h.RunAt(kX86CodeBase, 2U);
    EXPECT_EQ(h.Gpr(X86Gpr::RCX), 1ULL);
    EXPECT_NE(h.Rflags() & prism::kX86RflagsZf, 0ULL);

    a.Clear();
    a.Std().Repne().Scas(1);
    h.WriteBytes(kX86CodeBase, a.Bytes());
    h.SetGpr(X86Gpr::RAX, 'R');
    h.SetGpr(X86Gpr::RDI, src_buf + 5ULL);
    h.SetGpr(X86Gpr::RCX, 6ULL);
    h.RunAt(kX86CodeBase, 2U);
    EXPECT_EQ(h.Gpr(X86Gpr::RCX), 1ULL);
    EXPECT_NE(h.Rflags() & prism::kX86RflagsZf, 0ULL);

    // Mid-loop `stop_requested` yield on `REP MOVSB`: rewinds `pc` with no double `instret`.
    std::atomic<bool> stop{true};
    h.env.stop_requested = &stop;
    a.Clear();
    a.Nop().Rep().Movs(1);
    h.WriteBytes(kX86CodeBase, a.Bytes());
    h.SetGpr(X86Gpr::RSI, src_buf);
    h.SetGpr(X86Gpr::RDI, dst_buf);
    h.SetGpr(X86Gpr::RCX, 4ULL);
    h.cpu.instret = 0ULL;
    h.RunAt(kX86CodeBase, 2U);
    h.env.stop_requested = nullptr;
    EXPECT_EQ(h.cpu.pc, kX86CodeBase + 1ULL);
    EXPECT_EQ(h.Gpr(X86Gpr::RCX), 3ULL);
    EXPECT_EQ(h.cpu.instret, 1ULL);
    EXPECT_EQ(h.cpu.exec_budget, 0);
  }

  // 6. `RDFSBASE`/`RDGSBASE`/`WRFSBASE`/`WRGSBASE` (inline when enabled; `#UD` when disabled).
  {
    X86FrontendHarness h;
    h.WriteBytes(kX86CodeBase, {
                                   0xF3, 0x48, 0x0F, 0xAE, 0xD0,  // WRFSBASE RAX
                                   0xF3, 0x48, 0x0F, 0xAE, 0xDB,  // WRGSBASE RBX
                                   0xF3, 0x48, 0x0F, 0xAE, 0xC1,  // RDFSBASE RCX
                                   0xF3, 0x0F, 0xAE, 0xCA,        // RDGSBASE EDX (32-bit zext)
                               });
    ASSERT_TRUE(h.sysregs.WriteCr4(h.sysregs.Cr4() | prism::kX86Cr4Fsgsbase).ok);
    h.SetGpr(X86Gpr::RAX, 0x0000'1234'5678'9ABCULL);
    h.SetGpr(X86Gpr::RBX, 0x0000'0001'AABB'CCDDULL);
    h.SetGpr(X86Gpr::RDX, 0xFFFF'FFFF'FFFF'FFFFULL);
    const prism::IrBlock blk = h.RunAt(kX86CodeBase, 4U);
    EXPECT_EQ(prism::X86FsBase(h.cpu), 0x0000'1234'5678'9ABCULL);
    EXPECT_EQ(prism::X86GsBase(h.cpu), 0x0000'0001'AABB'CCDDULL);
    EXPECT_EQ(h.Gpr(X86Gpr::RCX), 0x0000'1234'5678'9ABCULL);
    EXPECT_EQ(h.Gpr(X86Gpr::RDX), 0x0000'0000'AABB'CCDDULL);
    // On the 64-bit write path, the only `CALL_HELPER` instructions are the cold
    // non-canonical `#GP(0)` trap exits; `RDFSBASE`/`RDGSBASE` emit zero calls.
    for (const auto& inst : blk.insts) {
      if (inst.op == prism::IrOp::CALL_HELPER) {
        EXPECT_EQ(inst.imm, reinterpret_cast<uint64_t>(h.helpers.trap));
      }
    }
    const prism::IrBlock rd_blk = h.RunAt(kX86CodeBase + 10ULL, 2U);
    for (const auto& inst : rd_blk.insts) {
      EXPECT_NE(inst.op, prism::IrOp::CALL_HELPER);
    }

    // Non-canonical `WRFSBASE` raises `#GP(0)` without mutating `FS_BASE`.
    h.SetGpr(X86Gpr::RAX, 0x0000'8000'0000'0000ULL);
    h.RunAt(kX86CodeBase, 1U);
    EXPECT_TRUE(h.cpu.trap_pending);
    EXPECT_EQ(prism::UnpackX86TrapVector(h.cpu.pending_trap.code),
              static_cast<uint8_t>(prism::X86Exception::GP));
    EXPECT_EQ(prism::X86FsBase(h.cpu), 0x0000'1234'5678'9ABCULL);

    // Disabled `CR4.FSGSBASE` raises `#UD`.
    ASSERT_TRUE(h.sysregs.WriteCr4(h.sysregs.Cr4() & ~prism::kX86Cr4Fsgsbase).ok);
    h.RunAt(kX86CodeBase, 1U);
    EXPECT_TRUE(h.cpu.trap_pending);
    EXPECT_EQ(prism::UnpackX86TrapVector(h.cpu.pending_trap.code),
              static_cast<uint8_t>(prism::X86Exception::UD));
  }

  // 7. `SWAPGS`, `STAC`/`CLAC` (O(1) SoftTLB bank toggle), `IN`/`OUT`/`INS`/`OUTS`.
  {
    X86FrontendHarness h;
    TestIoPortDev io_dev;
    prism::IoPortSpace io_space;
    ASSERT_TRUE(io_space.RegisterPortRange(0x80U, 8U, &io_dev).IsOk());
    h.env.io_ports = &io_space;

    // SWAPGS.
    uint32_t msr_chg = 0U;
    ASSERT_TRUE(
        h.sysregs.WriteMsr(prism::kX86MsrKernelGsBase, 0xFFFF'8000'0000'1000ULL, h.cpu, msr_chg));
    prism::X86GsBase(h.cpu) = 0x0000'0000'0000'2000ULL;
    X86Asm a;
    a.Swapgs();
    h.WriteBytes(kX86CodeBase, a.Bytes());
    h.RunAt(kX86CodeBase, 1U);
    EXPECT_EQ(prism::X86GsBase(h.cpu), 0xFFFF'8000'0000'1000ULL);
    EXPECT_EQ(h.sysregs.KernelGsBase(), 0x0000'0000'0000'2000ULL);

    // STAC / CLAC toggle `RFLAGS.AC` and `SoftTlb` bank in O(1) without flushing entries.
    ASSERT_TRUE(h.sysregs.WriteCr4(h.sysregs.Cr4() | prism::kX86Cr4Smap).ok);
    h.SetRflags(prism::kX86RflagsReserved1);
    h.mmu.SyncActiveTlb(h.cpu, h.sysregs);
    EXPECT_EQ(h.tlb.ActiveBank(), prism::TlbBank::KERNEL);
    // Warm one slot in `SUPERVISOR` so we can verify STAC/CLAC doesn't flush it.
    uint64_t dummy = 0ULL;
    ASSERT_TRUE(h.mmu.Load(h.cpu, h.sysregs, kX86DataBase, prism::MemWidth::U64, dummy));
    const prism::SoftTlbEntry* sup_entries = h.tlb.Data(prism::TlbBank::KERNEL);
    const size_t tlb_idx = (kX86DataBase >> prism::kPageShift) & prism::SoftTlb::kIndexMask;
    EXPECT_EQ(sup_entries[tlb_idx].read_tag, kX86DataBase & ~prism::kPageMask);

    // Multi-instruction sequence `STAC; MOV RAX, [RDI]; CLAC`: `STAC` terminates its
    // TB with `exec_budget == 0` so the subsequent TB reloads the switched `tlb_ptr`.
    h.WriteU64(kX86DataBase + 0x40ULL, 0x0123'4567'89AB'CDEFULL);
    a.Clear();
    a.Stac();
    a.LoadMem(8, X86Gpr::RAX, X86Gpr::RDI, 0);
    a.Clac();
    h.WriteBytes(kX86CodeBase, a.Bytes());
    h.SetGpr(X86Gpr::RDI, kX86DataBase + 0x40ULL);
    h.SetGpr(X86Gpr::RAX, 0ULL);
    h.cpu.exec_budget = 100;
    const prism::IrBlock stac_blk = h.RunAt(kX86CodeBase);
    EXPECT_EQ(stac_blk.guest_insn_count, 1U);
    EXPECT_EQ(h.cpu.pc, kX86CodeBase + 3ULL);
    EXPECT_EQ(h.cpu.exec_budget, 0);
    EXPECT_NE(h.Rflags() & prism::kX86RflagsAc, 0ULL);
    EXPECT_EQ(h.tlb.ActiveBank(), prism::TlbBank::KERNEL_USER_ACCESS);
    EXPECT_EQ(h.cpu.tlb_ptr, h.tlb.Data(prism::TlbBank::KERNEL_USER_ACCESS));
    EXPECT_EQ(sup_entries[tlb_idx].read_tag, kX86DataBase & ~prism::kPageMask);

    h.cpu.exec_budget = 100;
    const prism::IrBlock load_clac_blk = h.RunAt(kX86CodeBase + 3ULL);
    EXPECT_EQ(load_clac_blk.guest_insn_count, 2U);
    EXPECT_EQ(h.Gpr(X86Gpr::RAX), 0x0123'4567'89AB'CDEFULL);
    EXPECT_EQ(h.Rflags() & prism::kX86RflagsAc, 0ULL);
    EXPECT_EQ(h.tlb.ActiveBank(), prism::TlbBank::KERNEL);
    EXPECT_EQ(h.cpu.exec_budget, 0);

    // `POPFQ` at CPL 0 flipping `AC` under `CR4.SMAP` syncs `SoftTlb` bank, zeroes
    // `exec_budget`, and terminates the TB; flipping `IF` 0 -> 1 also yields budget.
    a.Clear();
    a.EmitByte(0x9DU).Nop();  // POPFQ; NOP
    h.WriteBytes(kX86CodeBase, a.Bytes());
    h.SetRflags(prism::kX86RflagsReserved1);
    h.WriteU64(kX86StackTop - 8ULL, prism::kX86RflagsReserved1 | prism::kX86RflagsAc);
    h.SetGpr(X86Gpr::RSP, kX86StackTop - 8ULL);
    h.cpu.exec_budget = 100;
    const prism::IrBlock popf_ac_on = h.RunAt(kX86CodeBase);
    EXPECT_EQ(popf_ac_on.guest_insn_count, 1U);
    EXPECT_NE(h.Rflags() & prism::kX86RflagsAc, 0ULL);
    EXPECT_EQ(h.tlb.ActiveBank(), prism::TlbBank::KERNEL_USER_ACCESS);
    EXPECT_EQ(h.cpu.tlb_ptr, h.tlb.Data(prism::TlbBank::KERNEL_USER_ACCESS));
    EXPECT_EQ(h.cpu.exec_budget, 0);

    h.WriteU64(kX86StackTop - 8ULL, prism::kX86RflagsReserved1 | prism::kX86RflagsIf);
    h.SetGpr(X86Gpr::RSP, kX86StackTop - 8ULL);
    h.cpu.exec_budget = 100;
    const prism::IrBlock popf_ac_off_if_on = h.RunAt(kX86CodeBase);
    EXPECT_EQ(popf_ac_off_if_on.guest_insn_count, 1U);
    EXPECT_EQ(h.Rflags() & prism::kX86RflagsAc, 0ULL);
    EXPECT_NE(h.Rflags() & prism::kX86RflagsIf, 0ULL);
    EXPECT_EQ(h.tlb.ActiveBank(), prism::TlbBank::KERNEL);
    EXPECT_EQ(h.cpu.tlb_ptr, h.tlb.Data(prism::TlbBank::KERNEL));
    EXPECT_EQ(h.cpu.exec_budget, 0);

    // STAC at CPL 3 raises `#UD`.
    set_user_page(h, true);
    h.sysregs.SetCpl(3U);
    h.mmu.SyncActiveTlb(h.cpu, h.sysregs);
    a.Clear();
    a.Stac();
    h.WriteBytes(kX86CodeBase, a.Bytes());
    h.RunAt(kX86CodeBase, 1U);
    EXPECT_TRUE(h.cpu.trap_pending);
    EXPECT_EQ(prism::UnpackX86TrapVector(h.cpu.pending_trap.code),
              static_cast<uint8_t>(prism::X86Exception::UD));

    // STAC at CPL 0 with `CR4.SMAP == 0` raises `#UD`.
    h.sysregs.SetCpl(0U);
    set_user_page(h, false);
    ASSERT_TRUE(h.sysregs.WriteCr4(h.sysregs.Cr4() & ~prism::kX86Cr4Smap).ok);
    h.RunAt(kX86CodeBase, 1U);
    EXPECT_TRUE(h.cpu.trap_pending);
    EXPECT_EQ(prism::UnpackX86TrapVector(h.cpu.pending_trap.code),
              static_cast<uint8_t>(prism::X86Exception::UD));

    // IN / OUT through `IoPortSpace`.
    a.Clear();
    a.OutImm(1, 0x80U).InImm(1, 0x80U).OutDx(4).InDx(4);
    h.WriteBytes(kX86CodeBase, a.Bytes());
    h.SetGpr(X86Gpr::RAX, 0x5AU);
    h.SetGpr(X86Gpr::RDX, 0x84U);
    h.RunAt(kX86CodeBase, 2U);
    EXPECT_EQ(io_dev.regs[0], 0x5AU);
    EXPECT_EQ(h.Gpr(X86Gpr::RAX), 0x5AU);
    h.SetGpr(X86Gpr::RAX, 0x1234'5678ULL);
    h.RunAt(kX86CodeBase + 4ULL, 2U);
    EXPECT_EQ(io_dev.last_write_offset, 4U);
    EXPECT_EQ(io_dev.last_write_size, 4U);
    EXPECT_EQ(h.Gpr(X86Gpr::RAX), 0x1234'5678ULL);

    // INS/OUTS byte transfer.
    h.WriteBytes(kX86DataBase, {0xA5U});
    h.WriteBytes(kX86CodeBase, {0xFC, 0x6E, 0x6C});  // CLD; OUTSB; INSB
    h.SetGpr(X86Gpr::RDX, 0x82U);
    h.SetGpr(X86Gpr::RSI, kX86DataBase);
    h.SetGpr(X86Gpr::RDI, kX86DataBase + 16ULL);
    h.RunAt(kX86CodeBase, 3U);
    EXPECT_EQ(io_dev.regs[2], 0xA5U);
    EXPECT_EQ(*h.bus.DramHostPtr(kX86DataBase + 16ULL, 1U), 0xA5U);

    // `OUTSB` at CPL 3 with `IOPL == 0` and unmapped `[RSI]` must raise `#GP(0)`, not `#PF`.
    set_user_page(h, true);
    h.sysregs.SetCpl(3U);
    h.mmu.SyncActiveTlb(h.cpu, h.sysregs);
    h.SetRflags(prism::kX86RflagsReserved1);
    h.SetGpr(X86Gpr::RDX, 0x82U);
    h.SetGpr(X86Gpr::RSI, 0x0000'0000'DEAD'0000ULL);
    h.WriteBytes(kX86CodeBase, {0x6E});  // OUTSB
    h.RunAt(kX86CodeBase, 1U);
    EXPECT_TRUE(h.cpu.trap_pending);
    EXPECT_EQ(prism::UnpackX86TrapVector(h.cpu.pending_trap.code),
              static_cast<uint8_t>(prism::X86Exception::GP));
    EXPECT_TRUE(prism::UnpackX86TrapHasErrorCode(h.cpu.pending_trap.code));
    EXPECT_EQ(prism::UnpackX86TrapErrorCode(h.cpu.pending_trap.code), 0U);
  }

  // 8. `CPUID`, `RDTSC`/`RDTSCP`, `RDMSR`/`WRMSR`, `MOV CR*`/`DR*`, `SYSCALL`/`SYSRET`,
  //    `CLI`/`STI`, `HLT` CPL 3 `#GP(0)`, descriptor ops, and fences.
  {
    X86FrontendHarness h;
    X86Asm a;
    a.Cpuid();
    h.WriteBytes(kX86CodeBase, a.Bytes());
    h.SetGpr(X86Gpr::RAX, 0ULL);
    h.RunAt(kX86CodeBase, 1U);
    EXPECT_EQ(h.Gpr(X86Gpr::RBX), 0x756E'6547ULL);  // "Genu"

    // WRMSR -> RDMSR on `IA32_TSC_AUX`.
    a.Clear();
    a.Wrmsr().Rdmsr();
    h.WriteBytes(kX86CodeBase, a.Bytes());
    h.SetGpr(X86Gpr::RCX, prism::kX86MsrTscAux);
    h.SetGpr(X86Gpr::RAX, 0x42U);
    h.SetGpr(X86Gpr::RDX, 0U);
    const prism::IrBlock wrmsr_blk = h.RunAt(kX86CodeBase);
    EXPECT_EQ(wrmsr_blk.guest_insn_count, 1U);  // WRMSR terminates TB.
    h.SetGpr(X86Gpr::RAX, 0U);
    h.RunAt(kX86CodeBase + 2ULL, 1U);
    EXPECT_EQ(h.Gpr(X86Gpr::RAX), 0x42U);

    // RDTSCP reads deterministic `tsc_source` and `IA32_TSC_AUX`.
    h.env.tsc_source = []() { return 0x0000'0002'0000'0003ULL; };
    a.Clear();
    a.Rdtscp();
    h.WriteBytes(kX86CodeBase, a.Bytes());
    h.RunAt(kX86CodeBase, 1U);
    EXPECT_EQ(h.Gpr(X86Gpr::RAX), 3ULL);
    EXPECT_EQ(h.Gpr(X86Gpr::RDX), 2ULL);
    EXPECT_EQ(h.Gpr(X86Gpr::RCX), 0x42U);

    // MOV CR* valid + invalid CR5 (`#UD`).
    a.Clear();
    a.MovFromCr(X86Gpr::RAX, 3U);
    h.WriteBytes(kX86CodeBase, a.Bytes());
    h.RunAt(kX86CodeBase, 1U);
    EXPECT_EQ(h.Gpr(X86Gpr::RAX), h.sysregs.Cr3());

    a.Clear();
    a.MovFromCr(X86Gpr::RAX, 5U);
    h.WriteBytes(kX86CodeBase, a.Bytes());
    h.RunAt(kX86CodeBase, 1U);
    EXPECT_TRUE(h.cpu.trap_pending);
    EXPECT_EQ(prism::UnpackX86TrapVector(h.cpu.pending_trap.code),
              static_cast<uint8_t>(prism::X86Exception::UD));

    // SYSCALL -> REX.W SYSRETQ round-trip.
    uint32_t chg = 0U;
    ASSERT_TRUE(
        h.sysregs.WriteMsr(prism::kX86MsrEfer, h.sysregs.Efer() | prism::kX86EferSce, h.cpu, chg));
    ASSERT_TRUE(h.sysregs.WriteMsr(
        prism::kX86MsrStar, (uint64_t{0x0010U} << 48) | (uint64_t{0x0008U} << 32), h.cpu, chg));
    ASSERT_TRUE(h.sysregs.WriteMsr(prism::kX86MsrLstar, kX86CodeBase + 0x200ULL, h.cpu, chg));
    set_user_page(h, true);
    h.sysregs.SetCpl(3U);
    h.mmu.SyncActiveTlb(h.cpu, h.sysregs);
    a.Clear();
    a.Syscall();
    h.WriteBytes(kX86CodeBase, a.Bytes());
    h.RunAt(kX86CodeBase);
    EXPECT_EQ(h.sysregs.Cpl(), 0U);
    EXPECT_EQ(h.cpu.pc, kX86CodeBase + 0x200ULL);
    EXPECT_EQ(h.Gpr(X86Gpr::RCX), kX86CodeBase + 2ULL);

    a.Clear();
    a.Rex(true, false, false, false).Sysret();
    h.WriteBytes(kX86CodeBase + 0x200ULL, a.Bytes());
    h.SetGpr(X86Gpr::R11, prism::kX86RflagsReserved1);
    h.RunAt(kX86CodeBase + 0x200ULL);
    EXPECT_EQ(h.sysregs.Cpl(), 3U);
    EXPECT_EQ(h.cpu.pc, kX86CodeBase + 2ULL);

    // Non-canonical `RCX` on `SYSRETQ` stays at CPL 0 with `#GP(0)`.
    h.sysregs.SetCpl(0U);
    h.mmu.SyncActiveTlb(h.cpu, h.sysregs);
    h.SetGpr(X86Gpr::RCX, 0x0000'8000'0000'0000ULL);
    h.RunAt(kX86CodeBase + 0x200ULL);
    EXPECT_TRUE(h.cpu.trap_pending);
    EXPECT_EQ(prism::UnpackX86TrapVector(h.cpu.pending_trap.code),
              static_cast<uint8_t>(prism::X86Exception::GP));
    EXPECT_EQ(h.sysregs.Cpl(), 0U);

    // `STI` sets `IF`, yields `exec_budget = 0`, and enforces Intel's
    // 1-instruction interrupt shadow by keeping exactly 1 following instruction
    // inside the TB before terminating.
    h.cpu.exec_budget = 100;
    h.SetRflags(prism::kX86RflagsReserved1);
    a.Clear();
    a.Sti().Nop().Nop();
    h.WriteBytes(kX86CodeBase, a.Bytes());
    const prism::IrBlock sti_blk = h.RunAt(kX86CodeBase);
    EXPECT_EQ(sti_blk.guest_insn_count, 2U);
    EXPECT_NE(h.Rflags() & prism::kX86RflagsIf, 0ULL);
    EXPECT_EQ(h.cpu.exec_budget, 0);

    // `STI; HLT` (`native_safe_halt`) stays in a single TB with `hlt_if_enabled = true`.
    h.env.hlt_requested = false;
    h.env.hlt_if_enabled = false;
    h.SetRflags(prism::kX86RflagsReserved1);
    a.Clear();
    a.Sti().Hlt();
    h.WriteBytes(kX86CodeBase, a.Bytes());
    const prism::IrBlock sti_hlt_blk = h.RunAt(kX86CodeBase);
    EXPECT_EQ(sti_hlt_blk.guest_insn_count, 2U);
    EXPECT_TRUE(h.env.hlt_requested);
    EXPECT_TRUE(h.env.hlt_if_enabled);

    // `HLT` at CPL 0 sets `hlt_requested`; at CPL 3 raises `#GP(0)`.
    h.env.hlt_requested = false;
    a.Clear();
    a.Hlt();
    h.WriteBytes(kX86CodeBase, a.Bytes());
    h.RunAt(kX86CodeBase);
    EXPECT_TRUE(h.env.hlt_requested);

    h.env.hlt_requested = false;
    h.sysregs.SetCpl(3U);
    h.mmu.SyncActiveTlb(h.cpu, h.sysregs);
    h.RunAt(kX86CodeBase);
    EXPECT_FALSE(h.env.hlt_requested);
    EXPECT_TRUE(h.cpu.trap_pending);
    EXPECT_EQ(prism::UnpackX86TrapVector(h.cpu.pending_trap.code),
              static_cast<uint8_t>(prism::X86Exception::GP));

    // `CLI` at CPL 3 with `IOPL == 0` raises `#GP(0)`.
    h.SetRflags(prism::kX86RflagsReserved1);
    a.Clear();
    a.Cli();
    h.WriteBytes(kX86CodeBase, a.Bytes());
    h.RunAt(kX86CodeBase);
    EXPECT_TRUE(h.cpu.trap_pending);
    EXPECT_EQ(prism::UnpackX86TrapVector(h.cpu.pending_trap.code),
              static_cast<uint8_t>(prism::X86Exception::GP));

    // `MOV DR0` round-trip and invalid `DR8` (`#UD`).
    h.sysregs.SetCpl(0U);
    set_user_page(h, false);
    h.SetGpr(X86Gpr::RAX, 0x1234'5678ULL);
    h.WriteBytes(kX86CodeBase, {0x0F, 0x23, 0xC0});  // MOV DR0, RAX
    h.RunAt(kX86CodeBase);
    h.SetGpr(X86Gpr::RBX, 0ULL);
    h.WriteBytes(kX86CodeBase, {0x0F, 0x21, 0xC3});  // MOV RBX, DR0
    h.RunAt(kX86CodeBase, 1U);
    EXPECT_EQ(h.Gpr(X86Gpr::RBX), 0x1234'5678ULL);
    h.WriteBytes(kX86CodeBase, {0x44, 0x0F, 0x21, 0xC0});  // MOV RAX, DR8 -> #UD
    h.RunAt(kX86CodeBase, 1U);
    EXPECT_TRUE(h.cpu.trap_pending);
    EXPECT_EQ(prism::UnpackX86TrapVector(h.cpu.pending_trap.code),
              static_cast<uint8_t>(prism::X86Exception::UD));

    // `INT 0x80` sets software-interrupt trap targeting `next_rip`.
    a.Clear();
    a.Int(0x80U);
    h.WriteBytes(kX86CodeBase, a.Bytes());
    h.cpu.instret = 0ULL;
    h.RunAt(kX86CodeBase);
    EXPECT_TRUE(h.cpu.trap_pending);
    EXPECT_EQ(prism::UnpackX86TrapVector(h.cpu.pending_trap.code), 0x80U);
    EXPECT_TRUE(prism::UnpackX86TrapIsSoftInt(h.cpu.pending_trap.code));
    EXPECT_EQ(h.cpu.pc, kX86CodeBase + 2ULL);
    EXPECT_EQ(h.cpu.instret, 1ULL);

    // `LFENCE`/`SFENCE`/`MFENCE` emit `IrOp::FENCE`; `CLFLUSH` canonical check.
    a.Clear();
    a.Lfence().Sfence().Mfence();
    h.WriteBytes(kX86CodeBase, a.Bytes());
    const prism::IrBlock fence_blk = h.RunAt(kX86CodeBase, 3U);
    uint32_t fences = 0U;
    for (const auto& inst : fence_blk.insts) {
      if (inst.op == prism::IrOp::FENCE) {
        ++fences;
      }
    }
    EXPECT_EQ(fences, 3U);

    // `SGDT`/`SIDT` round-trip via `LGDT`/`LIDT`, plus `MOV_FROM_SREG`/`LAR`/`LSL`/`VERR`/`VERW`.
    h.WriteBytes(kX86CodeBase, {0x0F, 0x01, 0x07,    // SGDT [RDI]
                                0x0F, 0x01, 0x17});  // LGDT [RDI]
    h.SetGpr(X86Gpr::RDI, kX86DataBase);
    h.sysregs.SetGdtr({0x0000'0000'0004'0000ULL, 0x7FU});
    h.RunAt(kX86CodeBase, 1U);
    h.sysregs.SetGdtr({0ULL, 0U});
    h.RunAt(kX86CodeBase + 3ULL, 1U);
    EXPECT_EQ(h.sysregs.Gdtr().base, 0x0000'0000'0004'0000ULL);
    EXPECT_EQ(h.sysregs.Gdtr().limit, 0x7FU);

    // `MOV EAX, CS` / `LAR` / `LSL` / `VERR` / `VERW`.
    constexpr uint64_t kCodeDesc = 0x00AF'9B00'0000'FFFFULL;  // DPL=0, S=1, RX, G=1, L=1, P=1
    constexpr uint64_t kDataDesc = 0x00CF'9300'0000'FFFFULL;  // DPL=0, S=1, RW, G=1, DB=1, P=1
    h.WriteU64(kX86DataBase + 0x08ULL, kCodeDesc);
    h.WriteU64(kX86DataBase + 0x10ULL, kDataDesc);
    h.sysregs.SetGdtr({kX86DataBase, 0x1FU});
    prism::X86SegDesc cs0 = h.sysregs.Seg(X86Seg::CS);
    cs0.selector = 0x08U;
    h.sysregs.SetSeg(X86Seg::CS, cs0);
    h.WriteBytes(kX86CodeBase, {0x8C, 0xC8,          // MOV EAX, CS
                                0x0F, 0x02, 0xD8,    // LAR EBX, EAX
                                0x0F, 0x03, 0xC8,    // LSL ECX, EAX
                                0x0F, 0x00, 0xE0});  // VERR AX
    h.RunAt(kX86CodeBase, 4U);
    EXPECT_EQ(h.Gpr(X86Gpr::RAX), 0x08ULL);
    EXPECT_EQ(h.Gpr(X86Gpr::RBX), 0x00A0'9B00ULL);
    EXPECT_EQ(h.Gpr(X86Gpr::RCX), 0xFFFF'FFFFULL);
    EXPECT_NE(h.Rflags() & prism::kX86RflagsZf, 0ULL);

    h.SetGpr(X86Gpr::RAX, 0x10ULL);
    h.WriteBytes(kX86CodeBase, {0x0F, 0x00, 0xE8});  // VERW AX (data writable -> ZF=1)
    h.RunAt(kX86CodeBase, 1U);
    EXPECT_NE(h.Rflags() & prism::kX86RflagsZf, 0ULL);

    h.SetGpr(X86Gpr::RAX, 0x08ULL);
    h.WriteBytes(kX86CodeBase, {0x0F, 0x00, 0xE8});  // VERW AX (code -> ZF=0)
    h.RunAt(kX86CodeBase, 1U);
    EXPECT_EQ(h.Rflags() & prism::kX86RflagsZf, 0ULL);
  }
}

namespace {

uint32_t CountCallHelpers(const prism::IrBlock& blk) {
  uint32_t count = 0U;
  for (const auto& inst : blk.insts) {
    if (inst.op == prism::IrOp::CALL_HELPER) {
      ++count;
    }
  }
  return count;
}

double BitsToF64(uint64_t bits) {
  double d = 0.0;
  std::memcpy(&d, &bits, sizeof(d));
  return d;
}

uint64_t F64ToBits(double d) {
  uint64_t bits = 0ULL;
  std::memcpy(&bits, &d, sizeof(bits));
  return bits;
}

float BitsToF32(uint32_t bits) {
  float f = 0.0f;
  std::memcpy(&f, &bits, sizeof(f));
  return f;
}

uint32_t F32ToBits(float f) {
  uint32_t bits = 0U;
  std::memcpy(&bits, &f, sizeof(bits));
  return bits;
}

void EnableSseAndX87(X86FrontendHarness& h) {
  ASSERT_TRUE(h.sysregs
                  .WriteCr0((h.sysregs.Cr0() | prism::kX86Cr0Ne | prism::kX86Cr0Mp) &
                            ~(prism::kX86Cr0Em | prism::kX86Cr0Ts))
                  .ok);
  ASSERT_TRUE(
      h.sysregs.WriteCr4(h.sysregs.Cr4() | prism::kX86Cr4Osfxsr | prism::kX86Cr4Osxmmexcpt).ok);
}

}  // namespace

TEST(X86TranslatorFpSimdTest, InlineXmmFastPathsBitwiseMovntiAndPrefetch) {
  // 1. Zero-helper reg-reg 128-bit moves, bitwise ops (incl. PANDN order), and MOVDDUP.
  {
    X86FrontendHarness h;
    EnableSseAndX87(h);
    h.cpu.vreg_lo[1] = 0x1122'3344'5566'7788ULL;
    h.cpu.vreg_hi[1] = 0x99AA'BBCC'DDEE'FF00ULL;
    h.cpu.vreg_lo[2] = 0x0F0F'0F0F'0F0F'0F0FULL;
    h.cpu.vreg_hi[2] = 0xF0F0'F0F0'F0F0'F0F0ULL;
    h.cpu.vreg_lo[3] = 0x00FF'00FF'00FF'00FFULL;
    h.cpu.vreg_hi[3] = 0x00FF'00FF'00FF'00FFULL;

    X86Asm a;
    a.Movaps(4U, 1U)
        .Movdqa(5U, 4U)
        .Simd0F(0x66U, 0x28U, 6U, 5U)  // MOVAPD xmm6, xmm5
        .Simd0F(0U, 0x10U, 7U, 6U)     // MOVUPS xmm7, xmm6
        .Simd0F(0x66U, 0x10U, 8U, 7U)  // MOVUPD xmm8, xmm7
        .Simd0F(0xF3U, 0x6FU, 9U, 8U)  // MOVDQU xmm9, xmm8
        .Movdqa(10U, 2U)
        .Pandn(10U, 3U)                // (~xmm2) & xmm3 = 0x00F0.. / 0x000F..
        .Pxor(9U, 9U)
        .Por(9U, 2U)
        .Pand(9U, 3U)
        .Simd0F(0xF2U, 0x12U, 11U, 1U);  // MOVDDUP xmm11, xmm1
    h.WriteBytes(kX86CodeBase, a.Bytes());
    const prism::IrBlock blk = h.RunAt(kX86CodeBase, 12U);
    EXPECT_TRUE(blk.uses_fp);
    EXPECT_EQ(CountCallHelpers(blk), 0U);
    EXPECT_EQ(h.cpu.vreg_lo[4], 0x1122'3344'5566'7788ULL);
    EXPECT_EQ(h.cpu.vreg_hi[4], 0x99AA'BBCC'DDEE'FF00ULL);
    EXPECT_EQ(h.cpu.vreg_lo[8], 0x1122'3344'5566'7788ULL);
    EXPECT_EQ(h.cpu.vreg_hi[8], 0x99AA'BBCC'DDEE'FF00ULL);
    EXPECT_EQ(h.cpu.vreg_lo[10], 0x00F0'00F0'00F0'00F0ULL);
    EXPECT_EQ(h.cpu.vreg_hi[10], 0x000F'000F'000F'000FULL);
    EXPECT_EQ(h.cpu.vreg_lo[9], 0x000F'000F'000F'000FULL);
    EXPECT_EQ(h.cpu.vreg_hi[9], 0x00F0'00F0'00F0'00F0ULL);
    EXPECT_EQ(h.cpu.vreg_lo[11], 0x1122'3344'5566'7788ULL);
    EXPECT_EQ(h.cpu.vreg_hi[11], 0x1122'3344'5566'7788ULL);
  }

  // 2. Inline MOVSS/MOVSD reg-reg (preserve upper lanes) vs mem loads (zero upper lanes),
  //    plus MOVD/MOVQ GPR <-> XMM and XMM <-> XMM (`F3 0F 7E` and `66 0F D6`).
  {
    X86FrontendHarness h;
    EnableSseAndX87(h);
    h.WriteU64(kX86DataBase, 0xAAAA'BBBB'1234'5678ULL);
    h.WriteU64(kX86DataBase + 8ULL, 0x0102'0304'0506'0708ULL);
    h.cpu.vreg_lo[0] = 0xDEAD'BEEF'0000'0000ULL;
    h.cpu.vreg_hi[0] = 0xCAFE'BABE'1111'2222ULL;
    h.cpu.vreg_lo[1] = 0x1111'2222'3333'4444ULL;
    h.cpu.vreg_hi[1] = 0x5555'6666'7777'8888ULL;
    h.cpu.vreg_lo[2] = 0xFFFF'FFFF'FFFF'FFFFULL;
    h.cpu.vreg_hi[2] = 0xFFFF'FFFF'FFFF'FFFFULL;
    h.cpu.vreg_lo[3] = 0xFFFF'FFFF'FFFF'FFFFULL;
    h.cpu.vreg_hi[3] = 0xFFFF'FFFF'FFFF'FFFFULL;
    h.SetGpr(X86Gpr::RSI, kX86DataBase);
    h.SetGpr(X86Gpr::RAX, 0xAABB'CCDD'1122'3344ULL);

    X86Asm a;
    a.Movss(0U, 1U)                                    // xmm0[31:0] = 0x33334444, upper preserved.
        .Movsd(1U, 0U)                                 // xmm1[63:0] = xmm0[63:0], hi preserved.
        .Simd0FMem(0xF3U, 0x10U, 2U, X86Gpr::RSI, 0)   // MOVSS xmm2, [rsi] -> zeroes [127:32].
        .Simd0FMem(0xF2U, 0x10U, 3U, X86Gpr::RSI, 8)   // MOVSD xmm3, [rsi+8] -> zeroes [127:64].
        .Simd0FMem(0xF3U, 0x11U, 2U, X86Gpr::RSI, 16)  // MOVSS [rsi+16], xmm2.
        .Simd0FMem(0xF2U, 0x11U, 3U, X86Gpr::RSI, 24)  // MOVSD [rsi+24], xmm3.
        .MovdXmmFromGpr(4U, X86Gpr::RAX, false)
        .MovdXmmFromGpr(5U, X86Gpr::RAX, true)
        .MovqXmmLoad(6U, 5U)
        .Simd0F(0x66U, 0xD6U, 7U, 5U)  // MOVQ xmm5, xmm7 (66 0F D6 RM_REG -> dst=rm=5, src=reg=7).
        .MovdGprFromXmm(X86Gpr::RBX, 4U, false)
        .MovdGprFromXmm(X86Gpr::RCX, 6U, true);
    h.WriteBytes(kX86CodeBase, a.Bytes());
    h.cpu.vreg_lo[7] = 0x0F1E'2D3C'4B5A'6978ULL;
    h.cpu.vreg_hi[7] = 0xAAAA'AAAA'AAAA'AAAAULL;
    h.SetGpr(X86Gpr::RBX, 0xFFFF'FFFF'FFFF'FFFFULL);

    const prism::IrBlock blk = h.RunAt(kX86CodeBase, 12U);
    EXPECT_EQ(CountCallHelpers(blk), 0U);
    EXPECT_EQ(h.cpu.vreg_lo[0], 0xDEAD'BEEF'3333'4444ULL);
    EXPECT_EQ(h.cpu.vreg_hi[0], 0xCAFE'BABE'1111'2222ULL);
    EXPECT_EQ(h.cpu.vreg_lo[1], 0xDEAD'BEEF'3333'4444ULL);
    EXPECT_EQ(h.cpu.vreg_hi[1], 0x5555'6666'7777'8888ULL);
    EXPECT_EQ(h.cpu.vreg_lo[2], 0x0000'0000'1234'5678ULL);
    EXPECT_EQ(h.cpu.vreg_hi[2], 0ULL);
    EXPECT_EQ(h.cpu.vreg_lo[3], 0x0102'0304'0506'0708ULL);
    EXPECT_EQ(h.cpu.vreg_hi[3], 0ULL);
    EXPECT_EQ(h.ReadU32(kX86DataBase + 16ULL), 0x1234'5678U);
    EXPECT_EQ(h.ReadU64(kX86DataBase + 24ULL), 0x0102'0304'0506'0708ULL);
    EXPECT_EQ(h.cpu.vreg_lo[4], 0x0000'0000'1122'3344ULL);
    EXPECT_EQ(h.cpu.vreg_hi[4], 0ULL);
    EXPECT_EQ(h.cpu.vreg_lo[5], 0x0F1E'2D3C'4B5A'6978ULL);
    EXPECT_EQ(h.cpu.vreg_hi[5], 0ULL);
    EXPECT_EQ(h.cpu.vreg_lo[6], 0xAABB'CCDD'1122'3344ULL);
    EXPECT_EQ(h.cpu.vreg_hi[6], 0ULL);
    EXPECT_EQ(h.Gpr(X86Gpr::RBX), 0x0000'0000'1122'3344ULL);
    EXPECT_EQ(h.Gpr(X86Gpr::RCX), 0xAABB'CCDD'1122'3344ULL);
  }

  // 3. MOVNTI (32/64-bit) and PREFETCH on an unmapped address (architectural NOP).
  {
    X86FrontendHarness h;
    h.SetGpr(X86Gpr::RDI, kX86DataBase);
    h.SetGpr(X86Gpr::RSI, 0x0000'0000'DEAD'0000ULL);  // Unmapped.
    h.SetGpr(X86Gpr::RAX, 0x1122'3344'5566'7788ULL);
    X86Asm a;
    a.Prefetch(0U, X86Gpr::RSI, 0)
        .Movnti(4U, X86Gpr::RDI, 0, X86Gpr::RAX)
        .Movnti(8U, X86Gpr::RDI, 8, X86Gpr::RAX);
    h.WriteBytes(kX86CodeBase, a.Bytes());
    h.RunAt(kX86CodeBase, 3U);
    EXPECT_FALSE(h.cpu.trap_pending);
    EXPECT_EQ(h.ReadU32(kX86DataBase), 0x5566'7788U);
    EXPECT_EQ(h.ReadU64(kX86DataBase + 8ULL), 0x1122'3344'5566'7788ULL);
  }
}

TEST(X86TranslatorFpSimdTest, Cr0Cr4TrapGatingAndClts) {
  auto expect_vec = [](X86FrontendHarness& h, const std::vector<uint8_t>& code,
                       prism::X86Exception expected) {
    h.WriteBytes(kX86CodeBase, code);
    h.RunAt(kX86CodeBase, 1U);
    EXPECT_TRUE(h.cpu.trap_pending);
    EXPECT_EQ(prism::UnpackX86TrapVector(h.cpu.pending_trap.code), static_cast<uint8_t>(expected));
  };

  // 1. CR0.TS = 1: SSE, MMX, x87, FXSAVE, and FWAIT (with MP=1) all raise #NM.
  {
    X86FrontendHarness h;
    EnableSseAndX87(h);
    ASSERT_TRUE(h.sysregs.WriteCr0(h.sysregs.Cr0() | prism::kX86Cr0Ts).ok);
    h.SetGpr(X86Gpr::RDI, kX86DataBase);

    expect_vec(h, X86Asm().Addps(0U, 1U).Bytes(), prism::X86Exception::NM);
    expect_vec(h, X86Asm().PadddMm(0U, 1U).Bytes(), prism::X86Exception::NM);
    expect_vec(h, X86Asm().Fld1().Bytes(), prism::X86Exception::NM);
    expect_vec(h, X86Asm().Fxsave(X86Gpr::RDI, 0, true).Bytes(), prism::X86Exception::NM);
    expect_vec(h, X86Asm().Fwait().Bytes(), prism::X86Exception::NM);

    // Clearing CR0.MP lets FWAIT succeed even when CR0.TS = 1.
    ASSERT_TRUE(h.sysregs.WriteCr0(h.sysregs.Cr0() & ~prism::kX86Cr0Mp).ok);
    h.WriteBytes(kX86CodeBase, X86Asm().Fwait().Bytes());
    h.RunAt(kX86CodeBase, 1U);
    EXPECT_FALSE(h.cpu.trap_pending);

    // Integer CRC32, MOVNTI, and PREFETCH ignore CR0.TS / CR0.EM / CR4.OSFXSR.
    ASSERT_TRUE(h.sysregs.WriteCr0(h.sysregs.Cr0() | prism::kX86Cr0Em | prism::kX86Cr0Ts).ok);
    ASSERT_TRUE(h.sysregs.WriteCr4(h.sysregs.Cr4() & ~prism::kX86Cr4Osfxsr).ok);
    h.WriteBytes(kX86CodeBase, X86Asm()
                                   .Crc32Reg(4U, 4U, X86Gpr::RAX, X86Gpr::RBX)
                                   .Movnti(4U, X86Gpr::RDI, 0, X86Gpr::RBX)
                                   .Prefetch(1U, X86Gpr::RDI, 0)
                                   .Bytes());
    h.SetGpr(X86Gpr::RAX, 0ULL);
    h.SetGpr(X86Gpr::RBX, 0x1234'5678ULL);
    h.RunAt(kX86CodeBase, 3U);
    EXPECT_FALSE(h.cpu.trap_pending);
    EXPECT_EQ(h.ReadU32(kX86DataBase), 0x1234'5678U);
  }

  // 2. CR0.EM = 1 && CR4.OSFXSR = 1: SSE/MMX/LDMXCSR -> #UD, x87 -> #NM, FXSAVE succeeds!
  {
    X86FrontendHarness h;
    EnableSseAndX87(h);
    ASSERT_TRUE(h.sysregs.WriteCr0(h.sysregs.Cr0() | prism::kX86Cr0Em).ok);
    h.SetGpr(X86Gpr::RDI, kX86DataBase);

    expect_vec(h, X86Asm().Addps(0U, 1U).Bytes(), prism::X86Exception::UD);
    expect_vec(h, X86Asm().PadddMm(0U, 1U).Bytes(), prism::X86Exception::UD);
    expect_vec(h, X86Asm().Ldmxcsr(X86Gpr::RDI, 0).Bytes(), prism::X86Exception::UD);
    expect_vec(h, X86Asm().Fld1().Bytes(), prism::X86Exception::NM);

    h.WriteBytes(kX86CodeBase, X86Asm().Fxsave(X86Gpr::RDI, 0, true).Bytes());
    h.RunAt(kX86CodeBase, 1U);
    EXPECT_FALSE(h.cpu.trap_pending);

    // CR0.EM = 1 && CR4.OSFXSR = 0 must raise #UD on FXSAVE/FXRSTOR.
    ASSERT_TRUE(h.sysregs.WriteCr4(h.sysregs.Cr4() & ~prism::kX86Cr4Osfxsr).ok);
    expect_vec(h, X86Asm().Fxsave(X86Gpr::RDI, 0, true).Bytes(), prism::X86Exception::UD);
    expect_vec(h, X86Asm().Fxrstor(X86Gpr::RDI, 0, true).Bytes(), prism::X86Exception::UD);
  }

  // 3. CR0.EM = 0 && CR4.OSFXSR = 0: SSE/FXSAVE/LDMXCSR -> #UD, MMX succeeds!
  {
    X86FrontendHarness h;
    EnableSseAndX87(h);
    ASSERT_TRUE(h.sysregs.WriteCr4(h.sysregs.Cr4() & ~prism::kX86Cr4Osfxsr).ok);
    h.SetGpr(X86Gpr::RDI, kX86DataBase);

    expect_vec(h, X86Asm().Addps(0U, 1U).Bytes(), prism::X86Exception::UD);
    expect_vec(h, X86Asm().Fxsave(X86Gpr::RDI, 0, true).Bytes(), prism::X86Exception::UD);
    expect_vec(h, X86Asm().Ldmxcsr(X86Gpr::RDI, 0).Bytes(), prism::X86Exception::UD);

    h.sysregs.Fpu().WriteMmx(0U, 1ULL);
    h.sysregs.Fpu().WriteMmx(1U, 2ULL);
    h.WriteBytes(kX86CodeBase, X86Asm().PadddMm(0U, 1U).Bytes());
    h.RunAt(kX86CodeBase, 1U);
    EXPECT_FALSE(h.cpu.trap_pending);
    EXPECT_EQ(h.sysregs.Fpu().ReadMmx(0U), 3ULL);
  }

  // 4. CLTS clears CR0.TS at CPL 0 and exits TB; raises #GP(0) at CPL 3.
  {
    X86FrontendHarness h;
    EnableSseAndX87(h);
    ASSERT_TRUE(h.sysregs.WriteCr0(h.sysregs.Cr0() | prism::kX86Cr0Ts).ok);
    h.cpu.exec_budget = 100;
    h.WriteBytes(kX86CodeBase, X86Asm().Clts().Nop().Bytes());
    const prism::IrBlock blk = h.RunAt(kX86CodeBase);
    EXPECT_EQ(blk.guest_insn_count, 1U);
    EXPECT_EQ(h.sysregs.Cr0() & prism::kX86Cr0Ts, 0ULL);
    EXPECT_EQ(h.cpu.exec_budget, 0);

    // Set U/S bit on all page-table levels so instruction fetch at CPL 3 succeeds.
    constexpr prism::Addr kPml4 = 0x30000ULL;
    constexpr prism::Addr kPdpt = 0x31000ULL;
    constexpr prism::Addr kPd = 0x32000ULL;
    constexpr uint64_t kPteU = 1ULL << 2;
    h.WriteU64(kPml4, h.ReadU64(kPml4) | kPteU);
    h.WriteU64(kPdpt, h.ReadU64(kPdpt) | kPteU);
    h.WriteU64(kPd, h.ReadU64(kPd) | kPteU);
    h.mmu.FlushPagedTlb();
    h.sysregs.SetCpl(3U);
    h.mmu.SyncActiveTlb(h.cpu, h.sysregs);
    expect_vec(h, X86Asm().Clts().Bytes(), prism::X86Exception::GP);
  }
}

TEST(X86TranslatorFpSimdTest, LazyCcResetPtestPcmpistriAlignmentAndFaults) {
  // 1. COMISD + Jcc must reset stale lazy CC from a preceding integer CMP.
  {
    X86FrontendHarness h;
    EnableSseAndX87(h);
    h.SetGpr(X86Gpr::RAX, 100ULL);
    h.SetGpr(X86Gpr::RBX, 1ULL);        // Integer CMP sets CF=0, ZF=0.
    h.cpu.vreg_lo[0] = F64ToBits(1.5);
    h.cpu.vreg_lo[1] = F64ToBits(3.5);  // COMISD sets CF=1 (below).
    h.SetGpr(X86Gpr::RCX, 0ULL);

    X86Asm a;
    a.Cmp(8U, X86Gpr::RAX, X86Gpr::RBX).Comisd(0U, 1U);
    const size_t jcc_pos = a.Bytes().size();
    a.JccRel8(2U, 0);
    const size_t after_jcc = a.Bytes().size();
    a.MovRegImm32(X86Gpr::RCX, 99U);
    const size_t jmp_pos = a.Bytes().size();
    a.JmpRel8(0);
    const size_t target_taken = a.Bytes().size();
    a.MovRegImm32(X86Gpr::RCX, 42U);
    const size_t end_pos = a.Bytes().size();
    std::vector<uint8_t> code = a.Bytes();
    code[jcc_pos + 1U] = static_cast<uint8_t>(target_taken - after_jcc);
    code[jmp_pos + 1U] = static_cast<uint8_t>(end_pos - (jmp_pos + 2U));

    h.WriteBytes(kX86CodeBase, code);
    h.RunAt(kX86CodeBase);
    EXPECT_EQ(h.cpu.pc, kX86CodeBase + target_taken);
    h.RunAt(h.cpu.pc, 1U);
    EXPECT_EQ(h.Gpr(X86Gpr::RCX), 42ULL);
  }

  // 2. PTEST + JZ / JC after integer CMP (verifies ResetLazyCc on PTEST).
  {
    X86FrontendHarness h;
    EnableSseAndX87(h);
    h.SetGpr(X86Gpr::RAX, 1ULL);
    h.SetGpr(X86Gpr::RBX, 1ULL);  // CMP sets ZF=1, CF=0.
    h.cpu.vreg_lo[0] = 0x0FULL;
    h.cpu.vreg_hi[0] = 0ULL;
    h.cpu.vreg_lo[1] = 0x03ULL;  // (src & dst) != 0 -> ZF=0; (src & ~dst) == 0 -> CF=1.
    h.cpu.vreg_hi[1] = 0ULL;
    X86Asm a;
    a.Cmp(8U, X86Gpr::RAX, X86Gpr::RBX).Ptest(0U, 1U);
    h.WriteBytes(kX86CodeBase, a.Bytes());
    h.RunAt(kX86CodeBase, 2U);
    EXPECT_EQ(h.Rflags() & prism::kX86RflagsZf, 0ULL);
    EXPECT_NE(h.Rflags() & prism::kX86RflagsCf, 0ULL);
  }

  // 3. PCMPISTRI (equal-each / null-terminated strlen) + Jcc after integer CMP.
  {
    X86FrontendHarness h;
    EnableSseAndX87(h);
    const char s1[16] = "hello";
    const char s2[16] = "hello!";
    std::memcpy(&h.cpu.vreg_lo[0], s1, 8U);
    std::memcpy(&h.cpu.vreg_hi[0], s1 + 8, 8U);
    std::memcpy(&h.cpu.vreg_lo[1], s2, 8U);
    std::memcpy(&h.cpu.vreg_hi[1], s2 + 8, 8U);
    h.SetGpr(X86Gpr::RAX, 5ULL);
    h.SetGpr(X86Gpr::RBX, 5ULL);
    X86Asm a;
    a.Cmp(8U, X86Gpr::RAX, X86Gpr::RBX)
        .Pcmpistri(0U, 1U, 0x18U);  // Equal-each + negative polarity -> first diff at index 5.
    h.WriteBytes(kX86CodeBase, a.Bytes());
    h.RunAt(kX86CodeBase, 2U);
    EXPECT_EQ(h.Gpr(X86Gpr::RCX), 5ULL);
    EXPECT_NE(h.Rflags() & prism::kX86RflagsCf, 0ULL);
  }

  // 4. 16-byte alignment #GP(0) on MOVAPS m128, ADDPS m128, and FXSAVE64.
  {
    X86FrontendHarness h;
    EnableSseAndX87(h);
    h.SetGpr(X86Gpr::RDI, kX86DataBase + 8ULL);  // Misaligned.

    const std::vector<std::vector<uint8_t>> kAlignCases = {
        X86Asm().MovapsLoad(0U, X86Gpr::RDI, 0).Bytes(),
        X86Asm().Simd0FMem(0U, 0x58U, 0U, X86Gpr::RDI, 0).Bytes(),
        X86Asm().Fxsave(X86Gpr::RDI, 0, true).Bytes(),
    };
    for (const auto& code : kAlignCases) {
      h.WriteBytes(kX86CodeBase, code);
      h.RunAt(kX86CodeBase, 1U);
      EXPECT_TRUE(h.cpu.trap_pending);
      EXPECT_EQ(prism::UnpackX86TrapVector(h.cpu.pending_trap.code),
                static_cast<uint8_t>(prism::X86Exception::GP));
      EXPECT_TRUE(prism::UnpackX86TrapHasErrorCode(h.cpu.pending_trap.code));
      EXPECT_EQ(prism::UnpackX86TrapErrorCode(h.cpu.pending_trap.code), 0U);
    }
  }

  // 5. Unmasked #XM (CR4.OSXMMEXCPT=1) vs #UD (CR4.OSXMMEXCPT=0) on DIVSS by zero.
  {
    X86FrontendHarness h;
    EnableSseAndX87(h);
    prism::X86Mxcsr(h.cpu) = prism::kX86DefaultMxcsr & ~prism::kX86MxcsrZm;
    h.cpu.vreg_lo[0] = F32ToBits(1.0f);
    h.cpu.vreg_lo[1] = F32ToBits(0.0f);
    h.WriteBytes(kX86CodeBase, X86Asm().Divss(0U, 1U).Bytes());
    h.RunAt(kX86CodeBase, 1U);
    EXPECT_TRUE(h.cpu.trap_pending);
    EXPECT_EQ(prism::UnpackX86TrapVector(h.cpu.pending_trap.code),
              static_cast<uint8_t>(prism::X86Exception::XM));
    EXPECT_EQ(BitsToF32(static_cast<uint32_t>(h.cpu.vreg_lo[0])), 1.0f);

    ASSERT_TRUE(h.sysregs.WriteCr4(h.sysregs.Cr4() & ~prism::kX86Cr4Osxmmexcpt).ok);
    prism::X86Mxcsr(h.cpu) = prism::kX86DefaultMxcsr & ~prism::kX86MxcsrZm;
    h.RunAt(kX86CodeBase, 1U);
    EXPECT_TRUE(h.cpu.trap_pending);
    EXPECT_EQ(prism::UnpackX86TrapVector(h.cpu.pending_trap.code),
              static_cast<uint8_t>(prism::X86Exception::UD));
  }

  // 6. Deferred #MF: unmasked x87 1.0 / 0.0 sets ES; FNSTSW AX succeeds; FWAIT raises #MF.
  {
    X86FrontendHarness h;
    EnableSseAndX87(h);
    h.sysregs.Fpu().fcw = static_cast<uint16_t>(prism::kX86DefaultFcw & ~(1U << 2));  // Unmask ZM.
    X86Asm a;
    a.Fldz()
        .Fld1()
        .X87Reg(0xD8U, 0xF1U)  // FDIV ST(0), ST(1) -> 1.0/0.0 sets ZE+ES (no fault yet).
        .FnstswAx();
    h.WriteBytes(kX86CodeBase, a.Bytes());
    h.RunAt(kX86CodeBase, 4U);
    EXPECT_FALSE(h.cpu.trap_pending);
    EXPECT_NE(h.Gpr(X86Gpr::RAX) & prism::kX86FswZe, 0ULL);
    EXPECT_NE(h.Gpr(X86Gpr::RAX) & prism::kX86FswEs, 0ULL);

    h.WriteBytes(kX86CodeBase, X86Asm().Fwait().Bytes());
    h.RunAt(kX86CodeBase, 1U);
    EXPECT_TRUE(h.cpu.trap_pending);
    EXPECT_EQ(prism::UnpackX86TrapVector(h.cpu.pending_trap.code),
              static_cast<uint8_t>(prism::X86Exception::MF));
  }
}

TEST(X86TranslatorFpSimdTest, MovbeCrc32MmxEmmsAndX87Sequences) {
  // 1. MOVBE load & store (16-bit preserves upper 48b, 32-bit zero-extends, 64-bit full).
  {
    X86FrontendHarness h;
    h.SetGpr(X86Gpr::RDI, kX86DataBase);
    h.WriteU64(kX86DataBase, 0x1122'3344'5566'7788ULL);
    h.SetGpr(X86Gpr::RAX, 0xAAAA'BBBB'CCCC'0000ULL);
    h.SetGpr(X86Gpr::RBX, 0xDEAD'BEEF'0000'0000ULL);
    h.SetGpr(X86Gpr::RCX, 0ULL);
    X86Asm a;
    a.MovbeLoad(2U, X86Gpr::RAX, X86Gpr::RDI, 0)
        .MovbeLoad(4U, X86Gpr::RBX, X86Gpr::RDI, 0)
        .MovbeLoad(8U, X86Gpr::RCX, X86Gpr::RDI, 0)
        .MovbeStore(2U, X86Gpr::RDI, 16, X86Gpr::RAX)
        .MovbeStore(4U, X86Gpr::RDI, 24, X86Gpr::RBX)
        .MovbeStore(8U, X86Gpr::RDI, 32, X86Gpr::RCX);
    h.WriteBytes(kX86CodeBase, a.Bytes());
    h.RunAt(kX86CodeBase, 6U);
    EXPECT_EQ(h.Gpr(X86Gpr::RAX), 0xAAAA'BBBB'CCCC'8877ULL);
    EXPECT_EQ(h.Gpr(X86Gpr::RBX), 0x0000'0000'8877'6655ULL);
    EXPECT_EQ(h.Gpr(X86Gpr::RCX), 0x8877'6655'4433'2211ULL);
    EXPECT_EQ(h.ReadU64(kX86DataBase + 16ULL) & 0xFFFFULL, 0x7788ULL);
    EXPECT_EQ(h.ReadU32(kX86DataBase + 24ULL), 0x5566'7788U);
    EXPECT_EQ(h.ReadU64(kX86DataBase + 32ULL), 0x1122'3344'5566'7788ULL);
  }

  // 2. CRC32 (8/16/32/64-bit reg & mem) with 32-bit zero-extension even on REX.W.
  {
    X86FrontendHarness h;
    h.SetGpr(X86Gpr::RDI, kX86DataBase);
    h.WriteU64(kX86DataBase, 0x0102'0304'0506'0708ULL);
    h.SetGpr(X86Gpr::RAX, 0xFFFF'FFFF'FFFF'FFFFULL);
    h.SetGpr(X86Gpr::RBX, 0x0102'0304'0506'0708ULL);
    X86Asm a;
    a.Crc32Reg(4U, 1U, X86Gpr::RAX, X86Gpr::RBX)
        .Crc32Reg(4U, 2U, X86Gpr::RAX, X86Gpr::RBX)
        .Crc32Reg(4U, 4U, X86Gpr::RAX, X86Gpr::RBX)
        .Crc32Reg(8U, 8U, X86Gpr::RAX, X86Gpr::RBX);
    h.WriteBytes(kX86CodeBase, a.Bytes());
    h.RunAt(kX86CodeBase, 4U);

    uint32_t expected = 0xFFFF'FFFFU;
    expected = prism::X86Crc32(expected, 0x08ULL, 1U);
    expected = prism::X86Crc32(expected, 0x0708ULL, 2U);
    expected = prism::X86Crc32(expected, 0x0506'0708ULL, 4U);
    expected = prism::X86Crc32(expected, 0x0102'0304'0506'0708ULL, 8U);
    EXPECT_EQ(h.Gpr(X86Gpr::RAX), static_cast<uint64_t>(expected));

    h.SetGpr(X86Gpr::RCX, 0xDEAD'BEEF'FFFF'FFFFULL);
    h.WriteBytes(kX86CodeBase, X86Asm().Crc32Mem(8U, 8U, X86Gpr::RCX, X86Gpr::RDI, 0).Bytes());
    h.RunAt(kX86CodeBase, 1U);
    EXPECT_EQ(h.Gpr(X86Gpr::RCX),
              static_cast<uint64_t>(prism::X86Crc32(0xFFFF'FFFFU, 0x0102'0304'0506'0708ULL, 8U)));
  }

  // 3. MMX (`MOVD`/`MOVQ` reg-reg, `PADDD`, `PSHUFW`, `PEXTRW` both forms, `MASKMOVQ`, `EMMS`).
  {
    X86FrontendHarness h;
    EnableSseAndX87(h);
    h.SetGpr(X86Gpr::RAX, 0xDEAD'BEEF'0001'0002ULL);
    h.SetGpr(X86Gpr::RBX, 0x0000'0004'0000'0003ULL);
    h.SetGpr(X86Gpr::RDI, kX86DataBase);
    h.WriteU64(kX86DataBase, 0xAAAA'BBBB'CCCC'DDDDULL);

    X86Asm a;
    a.Simd0F(0U, 0x6EU, 0U, static_cast<uint8_t>(X86Gpr::RAX), false)    // MOVD mm0, eax
        .MovqMmFromGpr(1U, X86Gpr::RBX)                                  // MOVQ mm1, rbx
        .PadddMm(0U, 1U)                                                 // mm0 = 0x0000000400010005
        .Simd0F(0U, 0x7EU, 0U, static_cast<uint8_t>(X86Gpr::RCX), true)  // MOVQ rcx, mm0
        .Simd0F(0U, 0xC5U, static_cast<uint8_t>(X86Gpr::RDX), 0U, false)  // PEXTRW edx, mm0, imm8
        .EmitByte(0x01U)
        .Simd0F(0U, 0x6EU, 2U, static_cast<uint8_t>(X86Gpr::R8), true)    // MOVQ mm2, r8 (mask)
        .Simd0F(0U, 0xF7U, 0U, 2U, false)                                 // MASKMOVQ mm0, mm2
        .Emms();
    h.SetGpr(X86Gpr::R8, 0x8000'0000'0000'8080ULL);
    h.WriteBytes(kX86CodeBase, a.Bytes());
    h.RunAt(kX86CodeBase, 8U);
    EXPECT_EQ(h.Gpr(X86Gpr::RCX), 0x0000'0004'0001'0005ULL);
    EXPECT_EQ(h.Gpr(X86Gpr::RDX), 0x0001ULL);
    EXPECT_EQ(h.ReadU64(kX86DataBase), 0x00AA'BBBB'CCCC'0005ULL);
    EXPECT_EQ(h.sysregs.Fpu().ftw_abridged, 0x00U);

    // SSE4.1 `66 0F 3A 15` PEXTRW (RM_REG: mem16 destination).
    h.cpu.vreg_lo[0] = 0x1122'3344'5566'7788ULL;
    h.WriteBytes(kX86CodeBase, X86Asm().Simd0F3AMem(0x66U, 0x15U, 0U, X86Gpr::RDI, 16, 2U).Bytes());
    h.RunAt(kX86CodeBase, 1U);
    EXPECT_EQ(h.ReadU64(kX86DataBase + 16ULL) & 0xFFFFULL, 0x3344ULL);

    // Pure MMX reg-reg `MOVQ mm3, mm1`, `MOVD r9d, mm3`, `PSHUFW mm4, mm3, 0x1B`, and
    // XMM byte shifts `PSLLDQ` / `PSRLDQ`.
    h.sysregs.Fpu().WriteMmx(1U, 0x1122'3344'5566'7788ULL);
    h.SetGpr(X86Gpr::R9, 0xFFFF'FFFF'FFFF'FFFFULL);
    h.cpu.vreg_lo[2] = 0x0807'0605'0403'0201ULL;
    h.cpu.vreg_hi[2] = 0x100F'0E0D'0C0B'0A09ULL;
    a.Clear();
    a.Simd0F(0U, 0x6FU, 3U, 1U, false)                                   // MOVQ mm3, mm1
        .Simd0F(0U, 0x7EU, 3U, static_cast<uint8_t>(X86Gpr::R9), false)  // MOVD r9d, mm3
        .Simd0F(0U, 0x70U, 4U, 3U, false)                                // PSHUFW mm4, mm3, 0x1B
        .EmitByte(0x1BU)
        .Pslldq(2U, 2U)
        .Psrldq(2U, 1U);
    h.WriteBytes(kX86CodeBase, a.Bytes());
    h.RunAt(kX86CodeBase, 5U);
    EXPECT_EQ(h.sysregs.Fpu().ReadMmx(3U), 0x1122'3344'5566'7788ULL);
    EXPECT_EQ(h.Gpr(X86Gpr::R9), 0x0000'0000'5566'7788ULL);
    EXPECT_EQ(h.sysregs.Fpu().ReadMmx(4U), 0x7788'5566'3344'1122ULL);
    EXPECT_EQ(h.cpu.vreg_lo[2], 0x0706'0504'0302'0100ULL);
    EXPECT_EQ(h.cpu.vreg_hi[2], 0x000E'0D0C'0B0A'0908ULL);
  }

  // 4. x87 sequences (`FLD`/`FMUL`/`FCOMI`+`FCMOV`/`FNSTSW AX`/`FPREM1`/`FSIN`).
  {
    X86FrontendHarness h;
    EnableSseAndX87(h);
    h.SetGpr(X86Gpr::RDI, kX86DataBase);
    h.WriteU64(kX86DataBase + 0ULL, F64ToBits(2.5));
    h.WriteU64(kX86DataBase + 8ULL, F64ToBits(4.0));
    h.WriteU64(kX86DataBase + 16ULL, F64ToBits(7.0));
    h.WriteU64(kX86DataBase + 24ULL, F64ToBits(3.0));

    // 2.5 * 4.0 = 10.0; CMP sets CF=1, then FCOMI ST(1) sets CF=0, so FCMOVNB picks ST(1) = 7.0.
    h.SetGpr(X86Gpr::RAX, 1ULL);
    h.SetGpr(X86Gpr::RBX, 2ULL);
    X86Asm a;
    a.FldMem64(X86Gpr::RDI, 16)     // ST(0) = 7.0
        .FldMem64(X86Gpr::RDI, 0)   // ST(0) = 2.5, ST(1) = 7.0
        .FmulMem64(X86Gpr::RDI, 8)  // ST(0) = 10.0, ST(1) = 7.0
        .Cmp(8U, X86Gpr::RAX, X86Gpr::RBX)
        .Fcomi(1U)                  // 10.0 > 7.0 -> CF=0, ZF=0, PF=0
        .Fcmov(4U, 1U)              // FCMOVNB ST(0), ST(1) -> ST(0) = 7.0
        .FstpMem64(X86Gpr::RDI, 32)
        .FnstswAx();
    h.WriteBytes(kX86CodeBase, a.Bytes());
    h.RunAt(kX86CodeBase, 8U);
    EXPECT_EQ(BitsToF64(h.ReadU64(kX86DataBase + 32ULL)), 7.0);
    EXPECT_EQ(h.Gpr(X86Gpr::RAX) & 0xFFFFULL, h.sysregs.Fpu().fsw);

    // FPREM1: 7.0 rem 3.0 = 1.0 (nearest even quotient = 2); FSIN(0.0) = 0.0.
    a.Clear();
    a.FldMem64(X86Gpr::RDI, 24)
        .FldMem64(X86Gpr::RDI, 16)
        .Fprem1()
        .FstpMem64(X86Gpr::RDI, 40)
        .Fldz()
        .Fsin()
        .FstpMem64(X86Gpr::RDI, 48);
    h.WriteBytes(kX86CodeBase, a.Bytes());
    h.RunAt(kX86CodeBase, 7U);
    EXPECT_EQ(BitsToF64(h.ReadU64(kX86DataBase + 40ULL)), 1.0);
    EXPECT_EQ(BitsToF64(h.ReadU64(kX86DataBase + 48ULL)), 0.0);
  }
}

TEST(X86DecoderTest, Phase4FarBranchesLmswSmswCacheAndGrp7Sizes) {
  // Direct far jump (`0xEA`) and direct far call (`0x9A`): non-64 only.
  {
    const auto d16 = Decode({0xEA, 0x34, 0x12, 0x00, 0x08}, X86ExecMode::REAL_16);
    EXPECT_EQ(d16.status, X86DecodeStatus::OK);
    EXPECT_EQ(d16.op, X86OpKind::JMP_FAR);
    EXPECT_EQ(d16.operand_form, X86OperandForm::FAR_PTR);
    EXPECT_EQ(d16.op_size, 2U);
    EXPECT_TRUE(d16.has_imm);
    EXPECT_EQ(d16.imm, 0x1234ULL);
    EXPECT_TRUE(d16.has_imm2);
    EXPECT_EQ(d16.imm2, 0x0800ULL);
    EXPECT_EQ(d16.length, 5U);

    const auto d32 = Decode({0x66, 0xEA, 0x78, 0x56, 0x34, 0x12, 0x08, 0x00}, X86ExecMode::REAL_16);
    EXPECT_EQ(d32.status, X86DecodeStatus::OK);
    EXPECT_EQ(d32.op, X86OpKind::JMP_FAR);
    EXPECT_EQ(d32.op_size, 4U);
    EXPECT_EQ(d32.imm, 0x1234'5678ULL);
    EXPECT_EQ(d32.imm2, 0x0008ULL);
    EXPECT_EQ(d32.length, 8U);

    const auto c16 = Decode({0x9A, 0x20, 0x00, 0x00, 0x09}, X86ExecMode::REAL_16);
    EXPECT_EQ(c16.status, X86DecodeStatus::OK);
    EXPECT_EQ(c16.op, X86OpKind::CALL_FAR);
    EXPECT_EQ(c16.operand_form, X86OperandForm::FAR_PTR);
    EXPECT_EQ(c16.op_size, 2U);
    EXPECT_EQ(c16.imm, 0x0020ULL);
    EXPECT_EQ(c16.imm2, 0x0900ULL);
    EXPECT_EQ(c16.length, 5U);

    EXPECT_EQ(Decode({0xEA, 0x00, 0x00, 0x00, 0x00, 0x08, 0x00}, X86ExecMode::LONG_64).status,
              X86DecodeStatus::INVALID_UD);
    EXPECT_EQ(Decode({0x9A, 0x00, 0x00, 0x00, 0x00, 0x08, 0x00}, X86ExecMode::LONG_64).status,
              X86DecodeStatus::INVALID_UD);
  }

  // Indirect far call (`0xFF /3`) and far jump (`0xFF /5`): memory only.
  {
    const auto j_pm32 = Decode({0xFF, 0x2D, 0x00, 0x80, 0x00, 0x00}, X86ExecMode::PROT_32);
    EXPECT_EQ(j_pm32.status, X86DecodeStatus::OK);
    EXPECT_EQ(j_pm32.op, X86OpKind::JMP_FAR);
    EXPECT_EQ(j_pm32.operand_form, X86OperandForm::RM_ONLY);
    EXPECT_TRUE(j_pm32.is_mem);
    EXPECT_EQ(j_pm32.op_size, 4U);

    const auto c_rm16 = Decode({0xFF, 0x1F}, X86ExecMode::REAL_16);
    EXPECT_EQ(c_rm16.status, X86DecodeStatus::OK);
    EXPECT_EQ(c_rm16.op, X86OpKind::CALL_FAR);
    EXPECT_TRUE(c_rm16.is_mem);
    EXPECT_EQ(c_rm16.op_size, 2U);

    const auto j_lm64 = Decode({0x48, 0xFF, 0x28}, X86ExecMode::LONG_64);
    EXPECT_EQ(j_lm64.status, X86DecodeStatus::OK);
    EXPECT_EQ(j_lm64.op, X86OpKind::JMP_FAR);
    EXPECT_EQ(j_lm64.op_size, 8U);

    EXPECT_EQ(Decode({0xFF, 0xD8}, X86ExecMode::PROT_32).status, X86DecodeStatus::INVALID_UD);
    EXPECT_EQ(Decode({0xFF, 0xE8}, X86ExecMode::PROT_32).status, X86DecodeStatus::INVALID_UD);
  }

  // `INVD` (`0F 08`) and `WBINVD` (`0F 09`); reject `LOCK`.
  {
    const auto invd = Decode({0x0F, 0x08}, X86ExecMode::REAL_16);
    EXPECT_EQ(invd.status, X86DecodeStatus::OK);
    EXPECT_EQ(invd.op, X86OpKind::INVD);
    const auto wbinvd = Decode({0x0F, 0x09}, X86ExecMode::REAL_16);
    EXPECT_EQ(wbinvd.status, X86DecodeStatus::OK);
    EXPECT_EQ(wbinvd.op, X86OpKind::WBINVD);
    EXPECT_EQ(Decode({0xF0, 0x0F, 0x08}, X86ExecMode::REAL_16).status, X86DecodeStatus::INVALID_UD);
    EXPECT_EQ(Decode({0xF0, 0x0F, 0x09}, X86ExecMode::REAL_16).status, X86DecodeStatus::INVALID_UD);
  }

  // `SMSW` (`0F 01 /4`) and `LMSW` (`0F 01 /6`): BOTH register and memory forms.
  {
    const auto lmsw_reg = Decode({0x0F, 0x01, 0xF0}, X86ExecMode::REAL_16);
    EXPECT_EQ(lmsw_reg.status, X86DecodeStatus::OK);
    EXPECT_EQ(lmsw_reg.op, X86OpKind::LMSW);
    EXPECT_FALSE(lmsw_reg.is_mem);
    EXPECT_EQ(lmsw_reg.rm, 0U);
    EXPECT_EQ(lmsw_reg.op_size, 2U);

    const auto lmsw_mem = Decode({0x0F, 0x01, 0x37}, X86ExecMode::REAL_16);
    EXPECT_EQ(lmsw_mem.status, X86DecodeStatus::OK);
    EXPECT_EQ(lmsw_mem.op, X86OpKind::LMSW);
    EXPECT_TRUE(lmsw_mem.is_mem);
    EXPECT_EQ(lmsw_mem.op_size, 2U);

    const auto smsw_reg16 = Decode({0x0F, 0x01, 0xE0}, X86ExecMode::REAL_16);
    EXPECT_EQ(smsw_reg16.status, X86DecodeStatus::OK);
    EXPECT_EQ(smsw_reg16.op, X86OpKind::SMSW);
    EXPECT_FALSE(smsw_reg16.is_mem);
    EXPECT_EQ(smsw_reg16.op_size, 2U);

    const auto smsw_reg32 = Decode({0x0F, 0x01, 0xE0}, X86ExecMode::LONG_64);
    EXPECT_EQ(smsw_reg32.status, X86DecodeStatus::OK);
    EXPECT_EQ(smsw_reg32.op, X86OpKind::SMSW);
    EXPECT_EQ(smsw_reg32.op_size, 4U);

    const auto smsw_reg64 = Decode({0x48, 0x0F, 0x01, 0xE0}, X86ExecMode::LONG_64);
    EXPECT_EQ(smsw_reg64.status, X86DecodeStatus::OK);
    EXPECT_EQ(smsw_reg64.op, X86OpKind::SMSW);
    EXPECT_EQ(smsw_reg64.op_size, 8U);

    const auto smsw_mem = Decode({0x0F, 0x01, 0x20}, X86ExecMode::LONG_64);
    EXPECT_EQ(smsw_mem.status, X86DecodeStatus::OK);
    EXPECT_EQ(smsw_mem.op, X86OpKind::SMSW);
    EXPECT_TRUE(smsw_mem.is_mem);
    EXPECT_TRUE(smsw_mem.dst_is_mem);
    EXPECT_EQ(smsw_mem.op_size, 2U);
  }

  // `GRP7` `LGDT`/`LIDT`/`SGDT`/`SIDT`: `FORCE_64_LONG` in `LONG_64`, `FULL` in non-64.
  {
    const auto lgdtw_rm16 = Decode({0x0F, 0x01, 0x17}, X86ExecMode::REAL_16);
    EXPECT_EQ(lgdtw_rm16.op, X86OpKind::LGDT);
    EXPECT_EQ(lgdtw_rm16.op_size, 2U);

    const auto lgdtl_rm16 = Decode({0x66, 0x0F, 0x01, 0x17}, X86ExecMode::REAL_16);
    EXPECT_EQ(lgdtl_rm16.op, X86OpKind::LGDT);
    EXPECT_EQ(lgdtl_rm16.op_size, 4U);

    const auto lgdtl_pm32 = Decode({0x0F, 0x01, 0x13}, X86ExecMode::PROT_32);
    EXPECT_EQ(lgdtl_pm32.op, X86OpKind::LGDT);
    EXPECT_EQ(lgdtl_pm32.op_size, 4U);

    const auto sgdtw_pm32 = Decode({0x66, 0x0F, 0x01, 0x03}, X86ExecMode::PROT_32);
    EXPECT_EQ(sgdtw_pm32.op, X86OpKind::SGDT);
    EXPECT_EQ(sgdtw_pm32.op_size, 2U);

    // Crucial: `lgdt (%rax)` in `LONG_64` has no REX.W yet MUST keep `op_size == 8`.
    const auto lgdt_lm64 = Decode({0x0F, 0x01, 0x10}, X86ExecMode::LONG_64);
    EXPECT_EQ(lgdt_lm64.op, X86OpKind::LGDT);
    EXPECT_EQ(lgdt_lm64.op_size, 8U);

    const auto lgdt_lm64_66 = Decode({0x66, 0x0F, 0x01, 0x10}, X86ExecMode::LONG_64);
    EXPECT_EQ(lgdt_lm64_66.op, X86OpKind::LGDT);
    EXPECT_EQ(lgdt_lm64_66.op_size, 8U);
  }
}

TEST(X86TranslatorTest, Non64SegBasesDescTableWidthsRep16AndLong64ZeroOverhead) {
  // 1. Verify `LONG_64` IR emits ZERO `HelperX86ReadSegBase` calls across all
  //    translated stack, memory, control, flag, and string I/O categories.
  {
    X86FrontendHarness h;
    auto assert_no_seg_base_helper = [&](const std::vector<uint8_t>& code, uint32_t max_insns) {
      h.WriteBytes(kX86CodeBase, code);
      const prism::IrBlock blk = h.translator.TranslateBlock(h.cpu, h.sysregs, h.mmu, kX86CodeBase,
                                                             nullptr, max_insns, false);
      for (const auto& inst : blk.insts) {
        if (inst.op == prism::IrOp::CALL_HELPER) {
          EXPECT_NE(inst.imm, reinterpret_cast<uint64_t>(h.helpers.read_seg_base));
        }
      }
    };

    // Straight-line + terminating `CALL` (PUSH, POP, MOV, LEAVE, PUSHF, INS, OUTS, CALL).
    assert_no_seg_base_helper(
        {0x50, 0x5B, 0x48, 0x8B, 0x07, 0xC9, 0x9C, 0x6C, 0x6E, 0xE8, 0x01, 0x00, 0x00, 0x00}, 8U);
    // `RET`, `JMP rel32`, `JMP [RDI]`, `Jcc rel8`, and `POPF` (each terminates a TB).
    assert_no_seg_base_helper({0xC3}, 1U);
    assert_no_seg_base_helper({0xE9, 0x04, 0x00, 0x00, 0x00}, 1U);
    assert_no_seg_base_helper({0xFF, 0x27}, 1U);
    assert_no_seg_base_helper({0x74, 0x04}, 1U);
    assert_no_seg_base_helper({0x9D}, 1U);
  }

  // 2. Verify `LGDT`/`LIDT`/`SGDT`/`SIDT` 24-bit (`op_size=2`), 32-bit (`4`), and 64-bit (`8`).
  {
    X86FrontendHarness h;
    constexpr prism::Addr kDescPtr = kX86DataBase;

    // 64-bit `lgdt (%rdi)` and `lidt (%rdi)` without REX.W read full 10-byte descriptors.
    const uint64_t base64 = 0xFFFF'8000'1234'5678ULL;
    const uint64_t idt_base64 = 0xFFFF'8000'8765'4321ULL;
    h.WriteBytes(kDescPtr, {0x3F, 0x00});
    h.WriteU64(kDescPtr + 2ULL, base64);
    h.WriteBytes(kDescPtr + 0x10ULL, {0xFF, 0x0F});
    h.WriteU64(kDescPtr + 0x12ULL, idt_base64);
    h.SetGpr(X86Gpr::RDI, kDescPtr);
    h.WriteBytes(kX86CodeBase, {0x0F, 0x01, 0x17});  // LGDT [RDI]
    h.RunAt(kX86CodeBase, 1U);
    EXPECT_EQ(h.sysregs.Gdtr().limit, 0x003FU);
    EXPECT_EQ(h.sysregs.Gdtr().base, base64);

    h.SetGpr(X86Gpr::RDI, kDescPtr + 0x10ULL);
    h.WriteBytes(kX86CodeBase, {0x0F, 0x01, 0x1F});  // LIDT [RDI]
    h.RunAt(kX86CodeBase, 1U);
    EXPECT_EQ(h.sysregs.Idtr().limit, 0x0FFFU);
    EXPECT_EQ(h.sysregs.Idtr().base, idt_base64);

    h.SetGpr(X86Gpr::RDI, kDescPtr + 0x20ULL);
    h.WriteBytes(kX86CodeBase, {0x0F, 0x01, 0x0F});  // SIDT [RDI]
    h.RunAt(kX86CodeBase, 1U);
    EXPECT_EQ(h.ReadU64(kDescPtr + 0x22ULL), idt_base64);

    // Switch to `REAL_16` with `DS.base = 0x8000`, `SS.base = 0x9000`, `ES.base = 0xA000`.
    h.sysregs.ResetToRealMode(h.cpu, 0x0800U);
    h.sysregs.SetSeg(X86Seg::DS, {0x0800U, 0x8000ULL, 0xFFFFU,
                                  prism::x86_seg_flag::kP | prism::x86_seg_flag::kS});
    h.sysregs.SetSeg(X86Seg::SS, {0x0900U, 0x9000ULL, 0xFFFFU,
                                  prism::x86_seg_flag::kP | prism::x86_seg_flag::kS});
    h.sysregs.SetSeg(X86Seg::ES, {0x0A00U, 0xA000ULL, 0xFFFFU,
                                  prism::x86_seg_flag::kP | prism::x86_seg_flag::kS});
    h.mmu.SyncActiveTlb(h.cpu, h.sysregs);

    // Write pseudo-descriptor at `DS:0x0100` (`0x8100`): limit=0x001F, base=0x1234'5678.
    h.WriteBytes(0x8100ULL, {0x1F, 0x00, 0x78, 0x56, 0x34, 0x12});
    h.SetGpr(X86Gpr::RBX, 0xDEAD'0000'0000'0100ULL);
    // `lgdtw [bx]` / `lidtw [bx]` mask base to 24 bits (`0x0034'5678`).
    h.WriteBytes(0x8000ULL, {0x0F, 0x01, 0x17});
    h.RunAt(0x8000ULL, 1U);
    EXPECT_EQ(h.sysregs.Gdtr().limit, 0x001FU);
    EXPECT_EQ(h.sysregs.Gdtr().base, 0x0034'5678ULL);

    h.WriteBytes(0x8000ULL, {0x0F, 0x01, 0x1F});  // lidtw [bx]
    h.RunAt(0x8000ULL, 1U);
    EXPECT_EQ(h.sysregs.Idtr().limit, 0x001FU);
    EXPECT_EQ(h.sysregs.Idtr().base, 0x0034'5678ULL);

    // `0x66 lgdtl [bx]` / `0x66 lidtl [bx]` preserve full 32-bit base (`0x1234'5678`).
    h.WriteBytes(0x8000ULL, {0x66, 0x0F, 0x01, 0x17});
    h.RunAt(0x8000ULL, 1U);
    EXPECT_EQ(h.sysregs.Gdtr().base, 0x1234'5678ULL);

    h.WriteBytes(0x8000ULL, {0x66, 0x0F, 0x01, 0x1F});  // 66 lidtl [bx]
    h.RunAt(0x8000ULL, 1U);
    EXPECT_EQ(h.sysregs.Idtr().base, 0x1234'5678ULL);

    // `sgdtw [bx]` / `sidtw [bx]` write 24-bit masked base (`0x0034'5678`).
    h.SetGpr(X86Gpr::RBX, 0x0200ULL);
    h.WriteBytes(0x8000ULL, {0x0F, 0x01, 0x07});
    h.RunAt(0x8000ULL, 1U);
    EXPECT_EQ(h.ReadU32(0x8202ULL), 0x0034'5678U);

    h.WriteBytes(0x8000ULL, {0x0F, 0x01, 0x0F});  // sidtw [bx]
    h.RunAt(0x8000ULL, 1U);
    EXPECT_EQ(h.ReadU32(0x8202ULL), 0x0034'5678U);

    // `0x66 sgdtl [bx]` / `0x66 sidtl [bx]` write full 32-bit base (`0x1234'5678`).
    h.WriteBytes(0x8000ULL, {0x66, 0x0F, 0x01, 0x07});
    h.RunAt(0x8000ULL, 1U);
    EXPECT_EQ(h.ReadU32(0x8202ULL), 0x1234'5678U);

    h.WriteBytes(0x8000ULL, {0x66, 0x0F, 0x01, 0x0F});  // 66 sidtl [bx]
    h.RunAt(0x8000ULL, 1U);
    EXPECT_EQ(h.ReadU32(0x8202ULL), 0x1234'5678U);

    // 16-bit ModR/M with segment bases: `[bx+si+4]` (DS), `[bp+2]` (SS), `es:[di]` (ES).
    h.WriteU64(0x8304ULL, 0x0000'0000'0000'1122ULL);
    h.WriteU64(0x9402ULL, 0x0000'0000'0000'3344ULL);
    h.WriteU64(0xA500ULL, 0x0000'0000'0000'5566ULL);
    h.SetGpr(X86Gpr::RBX, 0xBEEF'0000'0000'0200ULL);
    h.SetGpr(X86Gpr::RSI, 0xCAFE'0000'0000'0100ULL);
    h.SetGpr(X86Gpr::RBP, 0x0400ULL);
    h.SetGpr(X86Gpr::RDI, 0x0500ULL);
    h.WriteBytes(0x8000ULL, {
                                0x8B,
                                0x40,
                                0x04,  // mov ax, [bx+si+4]
                                0x8B,
                                0x4E,
                                0x02,  // mov cx, [bp+2]
                                0x26,
                                0x8B,
                                0x15,  // mov dx, es:[di]
                            });
    h.RunAt(0x8000ULL, 3U);
    EXPECT_EQ(h.Gpr(X86Gpr::RAX) & 0xFFFFULL, 0x1122ULL);
    EXPECT_EQ(h.Gpr(X86Gpr::RCX) & 0xFFFFULL, 0x3344ULL);
    EXPECT_EQ(h.Gpr(X86Gpr::RDX) & 0xFFFFULL, 0x5566ULL);

    // 16-bit `REP MOVSB` with `CS:` override preserves upper `RCX`/`RSI`/`RDI` bits.
    h.WriteBytes(0x8600ULL, {0xDE, 0xAD, 0xBE, 0xEF});
    h.SetGpr(X86Gpr::RCX, 0xAAAA'BBBB'CCCC'0004ULL);
    h.SetGpr(X86Gpr::RSI, 0x1111'2222'3333'0600ULL);
    h.SetGpr(X86Gpr::RDI, 0x4444'5555'6666'0700ULL);
    prism::X86Rflags(h.cpu) &= ~prism::kX86RflagsDf;
    h.WriteBytes(0x8000ULL, {0x2E, 0xF3, 0xA4});  // cs rep movsb
    h.RunAt(0x8000ULL, 1U);
    EXPECT_EQ(h.ReadU32(0xA700ULL), 0xEFBE'ADDEU);
    EXPECT_EQ(h.Gpr(X86Gpr::RCX), 0xAAAA'BBBB'CCCC'0000ULL);
    EXPECT_EQ(h.Gpr(X86Gpr::RSI), 0x1111'2222'3333'0604ULL);
    EXPECT_EQ(h.Gpr(X86Gpr::RDI), 0x4444'5555'6666'0704ULL);

    // `LMSW` sets `CR0.PE` and cannot clear it; `SMSW` works even at CPL 3.
    h.SetGpr(X86Gpr::RAX, 0x0003ULL);             // PE=1, MP=1
    h.WriteBytes(0x8000ULL, {0x0F, 0x01, 0xF0});  // lmsw %ax
    h.RunAt(0x8000ULL, 1U);
    EXPECT_NE(h.sysregs.Cr0() & prism::kX86Cr0Pe, 0ULL);
    EXPECT_NE(h.sysregs.Cr0() & prism::kX86Cr0Mp, 0ULL);

    h.SetGpr(X86Gpr::RAX, 0x0000ULL);  // attempt to clear PE -> must stay 1
    h.RunAt(0x8000ULL, 1U);
    EXPECT_NE(h.sysregs.Cr0() & prism::kX86Cr0Pe, 0ULL);
    EXPECT_EQ(h.sysregs.Cr0() & prism::kX86Cr0Mp, 0ULL);

    h.sysregs.SetCpl(3U);
    h.WriteBytes(0x8000ULL, {0x0F, 0x01, 0xE3});  // smsw %bx (unprivileged)
    h.RunAt(0x8000ULL, 1U);
    EXPECT_FALSE(h.cpu.trap_pending);
    EXPECT_EQ(h.Gpr(X86Gpr::RBX) & 0xFFFFULL, h.sysregs.Cr0() & 0xFFFFULL);

    // Memory-form `SMSW [bx]` (unprivileged at CPL 3) and `LMSW [bx]` (CPL 0).
    h.SetGpr(X86Gpr::RBX, 0x0280ULL);
    h.WriteU64(0x8280ULL, 0xFFFF'FFFF'FFFF'FFFFULL);
    h.WriteBytes(0x8000ULL, {0x0F, 0x01, 0x27});  // smsw [bx]
    h.RunAt(0x8000ULL, 1U);
    EXPECT_FALSE(h.cpu.trap_pending);
    EXPECT_EQ(h.ReadU32(0x8280ULL),
              0xFFFF'0000U | static_cast<uint32_t>(h.sysregs.Cr0() & 0xFFFFULL));

    h.sysregs.SetCpl(0U);
    h.WriteBytes(0x8282ULL, {0x09, 0x00});        // PE=1, TS=1
    h.SetGpr(X86Gpr::RBX, 0x0282ULL);
    h.WriteBytes(0x8000ULL, {0x0F, 0x01, 0x37});  // lmsw [bx]
    h.RunAt(0x8000ULL, 1U);
    EXPECT_FALSE(h.cpu.trap_pending);
    EXPECT_NE(h.sysregs.Cr0() & prism::kX86Cr0Pe, 0ULL);
    EXPECT_NE(h.sysregs.Cr0() & prism::kX86Cr0Ts, 0ULL);

    // Non-64 16-bit IP wraparound relative to `CS.base = 0x8000`:
    //   `CS:0xFFFD`: `E9 05 00` (`jmp +5` -> `(0x10000 + 5) & 0xFFFF = 0x0005` -> linear `0x8005`).
    h.WriteBytes(0x17FFDULL, {0xE9, 0x05, 0x00});
    h.RunAt(0x17FFDULL, 1U);
    EXPECT_EQ(h.cpu.pc, 0x8005ULL);

    //   `CS:0xFFFD`: `E8 09 00` (`call +9` -> pushes `IP=0x0000`, jumps to `0x8009`).
    h.SetGpr(X86Gpr::RSP, 0x0400ULL);
    h.WriteBytes(0x17FFDULL, {0xE8, 0x09, 0x00});
    h.RunAt(0x17FFDULL, 1U);
    EXPECT_EQ(h.cpu.pc, 0x8009ULL);
    EXPECT_EQ(h.Gpr(X86Gpr::RSP), 0x03FEULL);
    EXPECT_EQ(h.ReadU32(0x93FEULL) & 0xFFFFU, 0x0000U);

    //   `CS:0x8009`: `C3` (`ret` -> pops `IP=0x0000` -> linear `0x8000`).
    h.WriteBytes(0x8009ULL, {0xC3});
    h.RunAt(0x8009ULL, 1U);
    EXPECT_EQ(h.cpu.pc, 0x8000ULL);
    EXPECT_EQ(h.Gpr(X86Gpr::RSP), 0x0400ULL);

    // `WBINVD` and `INVD` trap `#GP(0)` at CPL 3 and succeed as no-ops at CPL 0.
    h.sysregs.SetCpl(3U);
    h.WriteBytes(0x8000ULL, {0x0F, 0x09});  // wbinvd
    h.RunAt(0x8000ULL, 1U);
    EXPECT_TRUE(h.cpu.trap_pending);
    EXPECT_EQ(prism::UnpackX86TrapVector(h.cpu.pending_trap.code),
              static_cast<uint8_t>(prism::X86Exception::GP));

    h.sysregs.SetCpl(0U);
    h.WriteBytes(0x8000ULL, {0x0F, 0x09, 0x0F, 0x08});  // wbinvd; invd
    h.RunAt(0x8000ULL, 2U);
    EXPECT_FALSE(h.cpu.trap_pending);
  }
}

TEST(X86TranslatorAluTest, SsSlowPathMemFlagsMinimalLazyCcFlushAndPureFlagHelpers) {
  auto run_jit_block = [](X86FrontendHarness& h, const prism::IrBlock& raw_blk) {
    prism::IrBlock opt = raw_blk;
    prism::OptimizeIr(opt);
    std::string err;
    ASSERT_TRUE(prism::VerifyIr(opt, &err)) << err;

    auto tramp_res = prism::GetSharedHostTrampoline();
    ASSERT_TRUE(tramp_res.IsOk()) << tramp_res.GetStatus().Message();
    const prism::JitTrampoline& tramp = *tramp_res.Value();

    auto cache_res = prism::CodeCache::Create(64U * 1024U);
    ASSERT_TRUE(cache_res.IsOk()) << cache_res.GetStatus().Message();
    prism::CodeCache cache = std::move(cache_res).Value();

    auto backend_res = prism::CreateHostJitBackend(tramp, h.helpers.SlowPathHelpers());
    ASSERT_TRUE(backend_res.IsOk()) << backend_res.GetStatus().Message();
    auto tb_res = backend_res.Value()->Compile(opt, cache);
    ASSERT_TRUE(tb_res.IsOk()) << tb_res.GetStatus().Message();

    h.cpu.exec_budget = 64;
    h.cpu.slice_start_budget = 64;
    h.cpu.trap_pending = false;
    h.cpu.debug_exit_pending = false;
    h.cpu.pending_trap = {};
    h.mmu.SyncActiveTlb(h.cpu, h.sysregs);
    ASSERT_TRUE(tramp.Enter(h.cpu, tb_res.Value().entry).IsOk());
  };

  // 1. Stack loads/stores emit zero inline canonical-check branches/traps and tag
  //    `IrInst::imm` with `kX86MemFlagSsSeg` (while non-SS accesses tag `0`).
  {
    X86FrontendHarness h;
    X86Asm a;
    a.Push(X86Gpr::RAX);
    a.Pop(X86Gpr::RBX);
    a.LoadMem(8U, X86Gpr::RCX, X86Gpr::RSP, 8);
    a.StoreMem(8U, X86Gpr::RBP, -8, X86Gpr::RBX);
    a.LoadMem(8U, X86Gpr::R8, X86Gpr::RDX, 0);
    h.WriteBytes(kX86CodeBase, a.Bytes());
    h.SetGpr(X86Gpr::RBP, kX86StackTop);
    h.SetGpr(X86Gpr::RDX, 0x18000ULL);
    const prism::IrBlock blk = h.RunAt(kX86CodeBase, 5U);

    uint32_t ss_mem_ops = 0U;
    uint32_t ds_mem_ops = 0U;
    for (const auto& inst : blk.insts) {
      EXPECT_NE(inst.op, prism::IrOp::BRANCH_COND);
      EXPECT_NE(inst.op, prism::IrOp::EXIT_TRAP);
      if (inst.op == prism::IrOp::GUEST_LOAD || inst.op == prism::IrOp::GUEST_STORE) {
        if (inst.imm == prism::kX86MemFlagSsSeg) {
          ++ss_mem_ops;
        } else {
          EXPECT_EQ(inst.imm, 0ULL);
          ++ds_mem_ops;
        }
      }
    }
    EXPECT_EQ(ss_mem_ops, 4U);
    EXPECT_EQ(ds_mem_ops, 1U);
  }

  // 2. `#SS(0)` on non-canonical and canonical-hole-straddling stack loads/stores
  //    in BOTH `ir-interp` and native host `jit`, while non-SS raises `#GP(0)`.
  struct FaultCase {
    std::vector<uint8_t> code;
    uint64_t rsp;
    uint64_t rdx;
    prism::X86Exception expected_vec;
  };
  auto make_mov_load_rsp = []() {
    X86Asm a;
    a.LoadMem(8U, X86Gpr::RAX, X86Gpr::RSP, 0);
    return a.Bytes();
  };
  auto make_mov_store_rsp = []() {
    X86Asm a;
    a.StoreMem(8U, X86Gpr::RSP, 0, X86Gpr::RAX);
    return a.Bytes();
  };
  auto make_push_rax = []() {
    X86Asm a;
    a.Push(X86Gpr::RAX);
    return a.Bytes();
  };
  auto make_mov_load_rdx = []() {
    X86Asm a;
    a.LoadMem(8U, X86Gpr::RAX, X86Gpr::RDX, 0);
    return a.Bytes();
  };

  const std::vector<FaultCase> cases = {
      {make_mov_load_rsp(), 0x0000'8000'0000'0000ULL, 0ULL, prism::X86Exception::SS},
      {make_mov_store_rsp(), 0x0000'8000'0000'0000ULL, 0ULL, prism::X86Exception::SS},
      {make_push_rax(), 0x0000'8000'0000'0008ULL, 0ULL, prism::X86Exception::SS},
      {make_mov_load_rsp(), 0x0000'7FFF'FFFF'FFFCULL, 0ULL, prism::X86Exception::SS},
      {make_mov_store_rsp(), 0x0000'7FFF'FFFF'FFFCULL, 0ULL, prism::X86Exception::SS},
      {make_mov_load_rdx(), kX86StackTop, 0x0000'8000'0000'0000ULL, prism::X86Exception::GP},
  };
  for (size_t idx = 0U; idx < cases.size(); ++idx) {
    const FaultCase& fc = cases[idx];
    // `ir-interp`:
    {
      X86FrontendHarness h;
      h.WriteBytes(kX86CodeBase, fc.code);
      h.SetGpr(X86Gpr::RSP, fc.rsp);
      h.SetGpr(X86Gpr::RDX, fc.rdx);
      h.RunAt(kX86CodeBase, 1U);
      ASSERT_TRUE(h.cpu.trap_pending) << "ir-interp case " << idx;
      EXPECT_EQ(prism::UnpackX86TrapVector(h.cpu.pending_trap.code),
                static_cast<uint8_t>(fc.expected_vec))
          << "ir-interp case " << idx;
      EXPECT_EQ(prism::UnpackX86TrapErrorCode(h.cpu.pending_trap.code), 0U);
    }
    // Native host `jit`:
    {
      X86FrontendHarness h;
      h.WriteBytes(kX86CodeBase, fc.code);
      h.SetGpr(X86Gpr::RSP, fc.rsp);
      h.SetGpr(X86Gpr::RDX, fc.rdx);
      const prism::IrBlock blk =
          h.translator.TranslateBlock(h.cpu, h.sysregs, h.mmu, kX86CodeBase, nullptr, 1U, false);
      run_jit_block(h, blk);
      ASSERT_TRUE(h.cpu.trap_pending) << "jit case " << idx;
      EXPECT_EQ(prism::UnpackX86TrapVector(h.cpu.pending_trap.code),
                static_cast<uint8_t>(fc.expected_vec))
          << "jit case " << idx;
      EXPECT_EQ(prism::UnpackX86TrapErrorCode(h.cpu.pending_trap.code), 0U);
    }
  }

  // 3. `FlushLazyCc` minimal slot emission:
  //    LOGIC -> 2 (`kCcOp`, `kCcDst`), ADD/SUB -> 3 (`kCcOp`, `kCcDst`, `kCcSrc`),
  //    INC/DEC -> 3 (`kCcOp`, `kCcDst`, `kCcSrc2`), SHL/SHR/SAR -> all 4 slots.
  auto collect_cc_slots = [](const prism::IrBlock& blk) {
    std::array<uint32_t, 4> counts{};
    for (const auto& inst : blk.insts) {
      if (inst.op == prism::IrOp::WRITE_CPU_U64 && inst.subop < 4U) {
        ++counts[inst.subop];
      }
    }
    return counts;
  };

  // LOGIC (`XOR`): 2 stores (`kCcOp`, `kCcDst`).
  {
    X86FrontendHarness h;
    X86Asm a;
    a.Xor(8U, X86Gpr::RAX, X86Gpr::RBX);
    a.LoadMem(8U, X86Gpr::RCX, X86Gpr::RDI, 0);
    h.WriteBytes(kX86CodeBase, a.Bytes());
    h.SetGpr(X86Gpr::RDI, 0x18000ULL);
    const prism::IrBlock blk = h.RunAt(kX86CodeBase, 2U);
    EXPECT_EQ(collect_cc_slots(blk), (std::array<uint32_t, 4>{1U, 1U, 0U, 0U}));
  }

  // ADD & SUB: 3 stores (`kCcOp`, `kCcDst`, `kCcSrc`).
  for (bool is_sub : {false, true}) {
    X86FrontendHarness h;
    X86Asm a;
    if (is_sub) {
      a.Sub(8U, X86Gpr::RAX, X86Gpr::RBX);
    } else {
      a.Add(8U, X86Gpr::RAX, X86Gpr::RBX);
    }
    a.LoadMem(8U, X86Gpr::RCX, X86Gpr::RDI, 0);
    h.WriteBytes(kX86CodeBase, a.Bytes());
    h.SetGpr(X86Gpr::RDI, 0x18000ULL);
    const prism::IrBlock blk = h.RunAt(kX86CodeBase, 2U);
    EXPECT_EQ(collect_cc_slots(blk), (std::array<uint32_t, 4>{1U, 1U, 1U, 0U}));
  }

  // INC & DEC: 3 stores (`kCcOp`, `kCcDst`, `kCcSrc2`; `kCcSrc` skipped).
  for (bool is_dec : {false, true}) {
    X86FrontendHarness h;
    X86Asm a;
    if (is_dec) {
      a.Dec(8U, X86Gpr::RAX);
    } else {
      a.Inc(8U, X86Gpr::RAX);
    }
    a.LoadMem(8U, X86Gpr::RCX, X86Gpr::RDI, 0);
    h.WriteBytes(kX86CodeBase, a.Bytes());
    h.SetGpr(X86Gpr::RDI, 0x18000ULL);
    const prism::IrBlock blk = h.RunAt(kX86CodeBase, 2U);
    EXPECT_EQ(collect_cc_slots(blk), (std::array<uint32_t, 4>{1U, 1U, 0U, 1U}));
  }

  // SHL / SHR / SAR: all 4 stores (`kCcOp`, `kCcDst`, `kCcSrc`, `kCcSrc2`) + exact flags
  // across memory barrier and `PRESERVES_GPR` flag helper calls (`SETcc` + `PUSHFQ`).
  {
    struct ShiftCase {
      std::vector<uint8_t> op_bytes;
      uint64_t init_rax;
      uint64_t expected_rax;
      bool expect_cf;
      bool expect_of;
    };
    const std::vector<ShiftCase> shifts = {
        // SHL RAX, 1 (`0x8000...0001 -> 0x0000...0002`, CF=1, OF=1 because MSB changed 1->0)
        {{0x48, 0xD1, 0xE0}, 0x8000'0000'0000'0001ULL, 0x0000'0000'0000'0002ULL, true, true},
        // SHR RAX, 1 (`0x8000...0001 -> 0x4000...0000`, CF=1, OF=1 because original MSB=1)
        {{0x48, 0xD1, 0xE8}, 0x8000'0000'0000'0001ULL, 0x4000'0000'0000'0000ULL, true, true},
        // SAR RAX, 4 (`0x8000...0008 -> 0xF800...0000`, bit 3 = 1 -> CF=1, OF=0)
        {{0x48, 0xC1, 0xF8, 0x04}, 0x8000'0000'0000'0008ULL, 0xF800'0000'0000'0000ULL, true, false},
    };
    for (const ShiftCase& sc : shifts) {
      X86FrontendHarness h;
      X86Asm a;
      for (uint8_t b : sc.op_bytes) {
        a.EmitByte(b);
      }
      a.LoadMem(8U, X86Gpr::RCX, X86Gpr::RDI, 0);  // Memory barrier flushes lazy CC!
      a.Setcc(0x2U, X86Gpr::RBX);                  // SETB BL (calls `eval_cond` PRESERVES_GPR)
      a.EmitByte(0x9CU);                           // PUSHFQ (calls `compute_rflags` PRESERVES_GPR)
      a.Pop(X86Gpr::RDX);
      h.WriteBytes(kX86CodeBase, a.Bytes());
      h.WriteU64(0x18000ULL, 0x1122'3344'5566'7788ULL);
      h.SetGpr(X86Gpr::RAX, sc.init_rax);
      h.SetGpr(X86Gpr::RBX, 0ULL);
      h.SetGpr(X86Gpr::RDI, 0x18000ULL);

      // Poison `kCcSrc` and `kCcSrc2` beforehand to prove all 4 slots are written.
      prism::X86CcSrc(h.cpu) = 0xDEAD'BEEFULL;
      prism::X86CcSrc2(h.cpu) = 0xDEAD'BEEFULL;

      const prism::IrBlock blk = h.RunAt(kX86CodeBase, 5U);
      // 4 stores from shift flush (`kCcOp` also gets a 0-store from `PUSHFQ` materialization).
      const auto counts = collect_cc_slots(blk);
      EXPECT_GE(counts[prism::x86_slot::kCcOp], 1U);
      EXPECT_EQ(counts[prism::x86_slot::kCcDst], 1U);
      EXPECT_EQ(counts[prism::x86_slot::kCcSrc], 1U);
      EXPECT_EQ(counts[prism::x86_slot::kCcSrc2], 1U);
      EXPECT_EQ(h.Gpr(X86Gpr::RAX), sc.expected_rax);
      EXPECT_EQ(h.Gpr(X86Gpr::RCX), 0x1122'3344'5566'7788ULL);
      EXPECT_EQ(h.Gpr(X86Gpr::RBX), sc.expect_cf ? 1ULL : 0ULL);
      EXPECT_EQ((h.Gpr(X86Gpr::RDX) & prism::kX86RflagsCf) != 0ULL, sc.expect_cf);
      EXPECT_EQ((h.Gpr(X86Gpr::RDX) & prism::kX86RflagsOf) != 0ULL, sc.expect_of);

      // Also execute the same block on host JIT after `OptimizeIr` to verify `PRESERVES_GPR`.
      X86FrontendHarness hj;
      hj.WriteBytes(kX86CodeBase, a.Bytes());
      hj.WriteU64(0x18000ULL, 0x1122'3344'5566'7788ULL);
      hj.SetGpr(X86Gpr::RAX, sc.init_rax);
      hj.SetGpr(X86Gpr::RBX, 0ULL);
      hj.SetGpr(X86Gpr::RDI, 0x18000ULL);
      prism::X86CcSrc(hj.cpu) = 0xDEAD'BEEFULL;
      prism::X86CcSrc2(hj.cpu) = 0xDEAD'BEEFULL;
      const prism::IrBlock jit_blk = hj.translator.TranslateBlock(hj.cpu, hj.sysregs, hj.mmu,
                                                                  kX86CodeBase, nullptr, 5U, false);
      run_jit_block(hj, jit_blk);
      EXPECT_FALSE(hj.cpu.trap_pending);
      EXPECT_EQ(hj.Gpr(X86Gpr::RAX), h.Gpr(X86Gpr::RAX));
      EXPECT_EQ(hj.Gpr(X86Gpr::RBX), h.Gpr(X86Gpr::RBX));
      EXPECT_EQ(hj.Gpr(X86Gpr::RCX), h.Gpr(X86Gpr::RCX));
      EXPECT_EQ(hj.Gpr(X86Gpr::RDX), h.Gpr(X86Gpr::RDX));
    }
  }
}

TEST(X86FlagLivenessTest, ClassifyAndBackwardDataflowInvariants) {
  using namespace prism::X86FlagMask;

  // 1. Condition-code flag masks for all 16 x86 condition codes.
  EXPECT_EQ(prism::X86CondFlagMask(0U), kOf);
  EXPECT_EQ(prism::X86CondFlagMask(1U), kOf);
  EXPECT_EQ(prism::X86CondFlagMask(2U), kCf);
  EXPECT_EQ(prism::X86CondFlagMask(3U), kCf);
  EXPECT_EQ(prism::X86CondFlagMask(4U), kZf);
  EXPECT_EQ(prism::X86CondFlagMask(5U), kZf);
  EXPECT_EQ(prism::X86CondFlagMask(6U), static_cast<uint8_t>(kCf | kZf));
  EXPECT_EQ(prism::X86CondFlagMask(7U), static_cast<uint8_t>(kCf | kZf));
  EXPECT_EQ(prism::X86CondFlagMask(8U), kSf);
  EXPECT_EQ(prism::X86CondFlagMask(9U), kSf);
  EXPECT_EQ(prism::X86CondFlagMask(10U), kPf);
  EXPECT_EQ(prism::X86CondFlagMask(11U), kPf);
  EXPECT_EQ(prism::X86CondFlagMask(12U), static_cast<uint8_t>(kSf | kOf));
  EXPECT_EQ(prism::X86CondFlagMask(13U), static_cast<uint8_t>(kSf | kOf));
  EXPECT_EQ(prism::X86CondFlagMask(14U), static_cast<uint8_t>(kZf | kSf | kOf));
  EXPECT_EQ(prism::X86CondFlagMask(15U), static_cast<uint8_t>(kZf | kSf | kOf));

  // 2. Non-barrier reg-reg / non-faulting classifications.
  {
    const auto lea = Decode({0x48, 0x8D, 0x40, 0x10});  // lea rax, [rax+0x10]
    ASSERT_TRUE(lea.is_mem);
    const auto eff = prism::ClassifyX86InsnFlags(lea);
    EXPECT_FALSE(eff.is_barrier);
    EXPECT_EQ(eff.use_mask, 0U);
    EXPECT_EQ(eff.def_mask, 0U);
  }
  {
    const auto mb_nop = Decode({0x0F, 0x1F, 0x00});  // nop dword ptr [rax]
    const auto eff = prism::ClassifyX86InsnFlags(mb_nop);
    EXPECT_FALSE(eff.is_barrier);
    EXPECT_EQ(eff.use_mask, 0U);
    EXPECT_EQ(eff.def_mask, 0U);
  }
  {
    X86Asm a;
    a.Add(8U, X86Gpr::RAX, X86Gpr::RBX);
    const auto eff = prism::ClassifyX86InsnFlags(DecodeVec(a.Bytes()));
    EXPECT_FALSE(eff.is_barrier);
    EXPECT_EQ(eff.use_mask, 0U);
    EXPECT_EQ(eff.def_mask, kAllArith);
  }
  {
    X86Asm a;
    a.Adc(8U, X86Gpr::RAX, X86Gpr::RBX);
    const auto eff = prism::ClassifyX86InsnFlags(DecodeVec(a.Bytes()));
    EXPECT_FALSE(eff.is_barrier);
    EXPECT_EQ(eff.use_mask, kCf);
    EXPECT_EQ(eff.def_mask, kAllArith);
  }
  {
    X86Asm a;
    a.Inc(8U, X86Gpr::RAX);
    const auto eff = prism::ClassifyX86InsnFlags(DecodeVec(a.Bytes()));
    EXPECT_FALSE(eff.is_barrier);
    EXPECT_EQ(eff.use_mask, 0U);
    EXPECT_EQ(eff.def_mask, static_cast<uint8_t>(kAllArith & ~kCf));
  }
  {
    X86Asm a;
    a.ImulRegReg(8U, X86Gpr::RAX, X86Gpr::RBX);
    const auto eff = prism::ClassifyX86InsnFlags(DecodeVec(a.Bytes()));
    EXPECT_FALSE(eff.is_barrier);
    EXPECT_EQ(eff.use_mask, 0U);
    EXPECT_EQ(eff.def_mask, static_cast<uint8_t>(kCf | kOf));
  }
  {
    const auto bsf = Decode({0x48, 0x0F, 0xBC, 0xC3});  // bsf rax, rbx
    const auto eff = prism::ClassifyX86InsnFlags(bsf);
    EXPECT_FALSE(eff.is_barrier);
    EXPECT_EQ(eff.use_mask, 0U);
    EXPECT_EQ(eff.def_mask, kZf);
  }
  {
    const auto bt = Decode({0x48, 0x0F, 0xA3, 0xD8});  // bt rax, rbx
    const auto eff = prism::ClassifyX86InsnFlags(bt);
    EXPECT_FALSE(eff.is_barrier);
    EXPECT_EQ(eff.use_mask, 0U);
    EXPECT_EQ(eff.def_mask, kCf);
  }
  {
    X86Asm a;
    a.ShlImm(8U, X86Gpr::RAX, 1U);
    EXPECT_EQ(prism::ClassifyX86InsnFlags(DecodeVec(a.Bytes())).def_mask, kAllArith);
    a.Clear();
    a.ShlImm(8U, X86Gpr::RAX, 0U);
    EXPECT_EQ(prism::ClassifyX86InsnFlags(DecodeVec(a.Bytes())).def_mask, 0U);
    a.Clear();
    a.ShlCl(8U, X86Gpr::RAX);
    const auto cl_eff = prism::ClassifyX86InsnFlags(DecodeVec(a.Bytes()));
    EXPECT_FALSE(cl_eff.is_barrier);
    EXPECT_EQ(cl_eff.def_mask, 0U);
  }
  {
    const auto rol1 = Decode({0x48, 0xD1, 0xC0});        // rol rax, 1
    const auto rol3 = Decode({0x48, 0xC1, 0xC0, 0x03});  // rol rax, 3
    const auto rol0 = Decode({0x48, 0xC1, 0xC0, 0x00});  // rol rax, 0
    const auto rol_cl = Decode({0x48, 0xD3, 0xC0});      // rol rax, cl
    EXPECT_EQ(prism::ClassifyX86InsnFlags(rol1).def_mask, static_cast<uint8_t>(kCf | kOf));
    EXPECT_EQ(prism::ClassifyX86InsnFlags(rol3).def_mask, kCf);
    EXPECT_EQ(prism::ClassifyX86InsnFlags(rol0).def_mask, 0U);
    EXPECT_EQ(prism::ClassifyX86InsnFlags(rol_cl).def_mask, 0U);
  }

  // 3. Strict trap-exact barrier classification for memory, stack, moffs, LOCK,
  //    DIV, control flow, system, and FP/SIMD instructions.
  const std::vector<std::vector<uint8_t>> barrier_insns = {
      {0x48, 0x01, 0x18},                                            // add [rax], rbx
      {0x48, 0x8B, 0x03},                                            // mov rax, [rbx]
      {0x48, 0xA1, 0x00, 0x10, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00},  // mov rax, moffs64
      {0x48, 0xA3, 0x00, 0x10, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00},  // mov moffs64, rax
      {0xF0, 0x48, 0x01, 0x18},                                      // lock add [rax], rbx
      {0x50},                                                        // push rax
      {0x58},                                                        // pop rax
      {0xC9},                                                        // leave
      {0x9C},                                                        // pushfq
      {0x9D},                                                        // popfq
      {0x48, 0xF7, 0xF3},                                            // div rbx
      {0x48, 0xF7, 0xFB},                                            // idiv rbx
      {0x74, 0x05},                                                  // je +5
      {0xEB, 0x05},                                                  // jmp +5
      {0xC3},                                                        // ret
      {0xA4},                                                        // movsb
      {0xAA},                                                        // stosb
      {0x0F, 0x05},                                                  // syscall
      {0x0F, 0x0B},                                                  // ud2
      {0x0F, 0x94, 0x00},                                            // sete byte ptr [rax]
      {0x48, 0x0F, 0x44, 0x03},                                      // cmove rax, [rbx]
      {0x0F, 0xAE, 0x00},                                            // fxsave [rax]
      {0x66, 0x0F, 0xEF, 0xC0},  // pxor xmm0, xmm0 (can #NM/#UD)
  };
  for (size_t i = 0U; i < barrier_insns.size(); ++i) {
    const auto d = DecodeVec(barrier_insns[i]);
    EXPECT_TRUE(prism::ClassifyX86InsnFlags(d).is_barrier) << "barrier case " << i;
  }

  // 4. Multi-instruction backward liveness sweep.
  {
    std::vector<X86DecodedInsn> block;
    // I0: add rax, rbx    (def = 0x3F) -> live_after = kCf (only CF needed by I2 via I1)
    // I1: inc rcx         (def = 0x3E) -> live_after = kCf | kZf (CF for I2, ZF for I3? No, I2
    // kills) Let's trace: I0: add rax, rbx    -> live_after = 0x00 (I1 kills 0x3E, I2 uses kZf
    // only, I3 kills 0x3F) I1: inc rcx         -> live_after = kZf I2: sete dl         ->
    // live_after = 0x00 I3: add r8, r9      -> live_after = kAllArith (barrier I4) I4: mov r10,
    // [rsi]  -> live_after = kAllArith (block end)
    X86Asm a;
    a.Add(8U, X86Gpr::RAX, X86Gpr::RBX);
    block.push_back(DecodeVec(a.Bytes()));
    a.Clear();
    a.Inc(8U, X86Gpr::RCX);
    block.push_back(DecodeVec(a.Bytes()));
    a.Clear();
    a.Setcc(4U, X86Gpr::RDX);
    block.push_back(DecodeVec(a.Bytes()));
    a.Clear();
    a.Add(8U, X86Gpr::R8, X86Gpr::R9);
    block.push_back(DecodeVec(a.Bytes()));
    a.Clear();
    a.LoadMem(8U, X86Gpr::R10, X86Gpr::RSI, 0);
    block.push_back(DecodeVec(a.Bytes()));

    std::vector<uint8_t> live_after;
    prism::ComputeX86BlockFlagLiveness(block, live_after);
    ASSERT_EQ(live_after.size(), 5U);
    EXPECT_EQ(live_after[0], 0U);
    EXPECT_EQ(live_after[1], kZf);
    EXPECT_EQ(live_after[2], 0U);
    EXPECT_EQ(live_after[3], kAllArith);
    EXPECT_EQ(live_after[4], kAllArith);
  }
}

TEST(X86FlagLivenessTest, DeadFlagIrElisionFastIncDecClShiftAndPrecisePageFaultRflags) {
  auto run_jit_block = [](X86FrontendHarness& h, const prism::IrBlock& raw_blk) {
    prism::IrBlock opt = raw_blk;
    prism::OptimizeIr(opt);
    std::string err;
    ASSERT_TRUE(prism::VerifyIr(opt, &err)) << err;

    auto tramp_res = prism::GetSharedHostTrampoline();
    ASSERT_TRUE(tramp_res.IsOk()) << tramp_res.GetStatus().Message();
    const prism::JitTrampoline& tramp = *tramp_res.Value();

    auto cache_res = prism::CodeCache::Create(64U * 1024U);
    ASSERT_TRUE(cache_res.IsOk()) << cache_res.GetStatus().Message();
    prism::CodeCache cache = std::move(cache_res).Value();

    auto backend_res = prism::CreateHostJitBackend(tramp, h.helpers.SlowPathHelpers());
    ASSERT_TRUE(backend_res.IsOk()) << backend_res.GetStatus().Message();
    auto tb_res = backend_res.Value()->Compile(opt, cache);
    ASSERT_TRUE(tb_res.IsOk()) << tb_res.GetStatus().Message();

    h.cpu.exec_budget = 64;
    h.cpu.slice_start_budget = 64;
    h.cpu.trap_pending = false;
    h.cpu.debug_exit_pending = false;
    h.cpu.pending_trap = {};
    h.mmu.SyncActiveTlb(h.cpu, h.sysregs);
    ASSERT_TRUE(tramp.Enter(h.cpu, tb_res.Value().entry).IsOk());
  };

  // 1. Dead-flag IR elision: `add + imul + popcnt + bsf + ror + inc + xor` emits
  //    ZERO `CALL_HELPER` (`compute_rflags`/`eval_cond`) and ONLY the final
  //    `xor`'s 2 `WRITE_CPU_U64(kCcOp/kCcDst)` stores at TB exit.
  {
    X86Asm a;
    a.Add(8U, X86Gpr::RAX, X86Gpr::RBX);
    a.ImulRegReg(8U, X86Gpr::RCX, X86Gpr::RDX);
    // popcnt r8, r9 (`F3 4D 0F B8 C1`)
    a.EmitByte(0xF3U).EmitByte(0x4DU).EmitByte(0x0FU).EmitByte(0xB8U).EmitByte(0xC1U);
    // bsf r10, r11 (`4D 0F BC D3`)
    a.EmitByte(0x4DU).EmitByte(0x0FU).EmitByte(0xBCU).EmitByte(0xD3U);
    // ror r12, 3 (`49 C1 CC 03`)
    a.EmitByte(0x49U).EmitByte(0xC1U).EmitByte(0xCCU).EmitByte(0x03U);
    a.Inc(8U, X86Gpr::R13);
    a.Xor(8U, X86Gpr::R14, X86Gpr::R14);

    auto init_state = [&](X86FrontendHarness& h) {
      h.WriteBytes(kX86CodeBase, a.Bytes());
      h.SetGpr(X86Gpr::RAX, 10ULL);
      h.SetGpr(X86Gpr::RBX, 25ULL);
      h.SetGpr(X86Gpr::RCX, 7ULL);
      h.SetGpr(X86Gpr::RDX, 6ULL);
      h.SetGpr(X86Gpr::R9, 0x0F0F'0000'0000'0003ULL);   // popcnt = 10
      h.SetGpr(X86Gpr::R11, 0x0000'0000'0000'0040ULL);  // bsf = 6
      h.SetGpr(X86Gpr::R12, 0x0000'0000'0000'0028ULL);  // ror 3 = 5
      h.SetGpr(X86Gpr::R13, 99ULL);
      h.SetGpr(X86Gpr::R14, 0xDEAD'BEEFULL);
    };

    X86FrontendHarness hi;
    init_state(hi);
    const prism::IrBlock blk = hi.RunAt(kX86CodeBase, 7U);

    uint32_t helper_calls = 0U;
    uint32_t cc_writes = 0U;
    uint32_t rflags_writes = 0U;
    for (const auto& inst : blk.insts) {
      if (inst.op == prism::IrOp::CALL_HELPER) {
        ++helper_calls;
      } else if (inst.op == prism::IrOp::WRITE_CPU_U64) {
        if (inst.subop < 4U) {
          ++cc_writes;
        } else if (inst.subop == prism::x86_slot::kRflags) {
          ++rflags_writes;
        }
      }
    }
    EXPECT_EQ(helper_calls, 0U);
    EXPECT_EQ(rflags_writes, 0U);
    EXPECT_EQ(cc_writes, 2U);  // Final `xor r14, r14` (`kCcOp`, `kCcDst`) only.

    EXPECT_EQ(hi.Gpr(X86Gpr::RAX), 35ULL);
    EXPECT_EQ(hi.Gpr(X86Gpr::RCX), 42ULL);
    EXPECT_EQ(hi.Gpr(X86Gpr::R8), 10ULL);
    EXPECT_EQ(hi.Gpr(X86Gpr::R10), 6ULL);
    EXPECT_EQ(hi.Gpr(X86Gpr::R12), 5ULL);
    EXPECT_EQ(hi.Gpr(X86Gpr::R13), 100ULL);
    EXPECT_EQ(hi.Gpr(X86Gpr::R14), 0ULL);
    EXPECT_NE(prism::MaterializeRflags(hi.cpu) & prism::kX86RflagsZf, 0ULL);

    X86FrontendHarness hj;
    init_state(hj);
    const prism::IrBlock jblk =
        hj.translator.TranslateBlock(hj.cpu, hj.sysregs, hj.mmu, kX86CodeBase, nullptr, 7U, false);
    run_jit_block(hj, jblk);
    EXPECT_EQ(hj.Gpr(X86Gpr::RAX), hi.Gpr(X86Gpr::RAX));
    EXPECT_EQ(hj.Gpr(X86Gpr::RCX), hi.Gpr(X86Gpr::RCX));
    EXPECT_EQ(hj.Gpr(X86Gpr::R8), hi.Gpr(X86Gpr::R8));
    EXPECT_EQ(hj.Gpr(X86Gpr::R10), hi.Gpr(X86Gpr::R10));
    EXPECT_EQ(hj.Gpr(X86Gpr::R12), hi.Gpr(X86Gpr::R12));
    EXPECT_EQ(hj.Gpr(X86Gpr::R13), hi.Gpr(X86Gpr::R13));
    EXPECT_EQ(hj.Gpr(X86Gpr::R14), hi.Gpr(X86Gpr::R14));
    EXPECT_EQ(prism::MaterializeRflags(hj.cpu), prism::MaterializeRflags(hi.cpu));
  }

  // 2. Fast `INC` without `EmitReadCf()` when `CF` is dead, and preserved `CF`
  //    through `INC` when `ADC` consumes `CF` afterwards.
  {
    X86Asm a;
    a.Inc(8U, X86Gpr::RAX);
    a.Setcc(4U, X86Gpr::RBX);  // SETZ BL (uses ZF only, CF is dead!)
    a.Xor(8U, X86Gpr::RCX, X86Gpr::RCX);

    for (uint64_t init_rax : {~uint64_t{0}, 0ULL}) {
      X86FrontendHarness h;
      h.WriteBytes(kX86CodeBase, a.Bytes());
      h.SetGpr(X86Gpr::RAX, init_rax);
      h.SetGpr(X86Gpr::RBX, 0ULL);
      const prism::IrBlock blk = h.RunAt(kX86CodeBase, 3U);
      for (const auto& inst : blk.insts) {
        EXPECT_NE(inst.op, prism::IrOp::CALL_HELPER);
      }
      EXPECT_EQ(h.Gpr(X86Gpr::RBX), (init_rax == ~uint64_t{0}) ? 1ULL : 0ULL);
    }

    // `CF` live across `INC`: `add rax, rbx; inc rcx; adc rdx, r8`
    a.Clear();
    a.Add(8U, X86Gpr::RAX, X86Gpr::RBX);  // wraps -> CF = 1
    a.Inc(8U, X86Gpr::RCX);               // must preserve CF = 1!
    a.Adc(8U, X86Gpr::RDX, X86Gpr::R8);   // rdx = 10 + 20 + 1 = 31
    X86FrontendHarness h;
    h.WriteBytes(kX86CodeBase, a.Bytes());
    h.SetGpr(X86Gpr::RAX, ~uint64_t{0});
    h.SetGpr(X86Gpr::RBX, 1ULL);
    h.SetGpr(X86Gpr::RCX, 41ULL);
    h.SetGpr(X86Gpr::RDX, 10ULL);
    h.SetGpr(X86Gpr::R8, 20ULL);
    h.RunAt(kX86CodeBase, 3U);
    EXPECT_EQ(h.Gpr(X86Gpr::RCX), 42ULL);
    EXPECT_EQ(h.Gpr(X86Gpr::RDX), 31ULL);
  }

  // 3. Variable `CL` shift with `count == 0` must NOT kill prior live flags.
  {
    X86Asm a;
    a.Stc();                   // CF = 1
    a.ShlCl(8U, X86Gpr::RAX);  // if CL == 0, CF must stay 1!
    a.Setcc(2U, X86Gpr::RBX);  // SETC BL
    a.Xor(8U, X86Gpr::RDX, X86Gpr::RDX);

    for (uint8_t cl : {uint8_t{0}, uint8_t{1}}) {
      X86FrontendHarness hi;
      hi.WriteBytes(kX86CodeBase, a.Bytes());
      hi.SetGpr(X86Gpr::RAX, 0ULL);
      hi.SetGpr(X86Gpr::RCX, cl);
      hi.SetGpr(X86Gpr::RBX, 0ULL);
      hi.RunAt(kX86CodeBase, 4U);
      EXPECT_EQ(hi.Gpr(X86Gpr::RBX), (cl == 0U) ? 1ULL : 0ULL);

      X86FrontendHarness hj;
      hj.WriteBytes(kX86CodeBase, a.Bytes());
      hj.SetGpr(X86Gpr::RAX, 0ULL);
      hj.SetGpr(X86Gpr::RCX, cl);
      hj.SetGpr(X86Gpr::RBX, 0ULL);
      const prism::IrBlock jblk = hj.translator.TranslateBlock(hj.cpu, hj.sysregs, hj.mmu,
                                                               kX86CodeBase, nullptr, 4U, false);
      run_jit_block(hj, jblk);
      EXPECT_EQ(hj.Gpr(X86Gpr::RBX), hi.Gpr(X86Gpr::RBX));
    }
  }

  // 4. Precise `#PF` RFLAGS preservation: an ALU op before a faulting memory
  //    load MUST commit exact `RFLAGS` even when another ALU op follows the load
  //    in the same TB.
  {
    auto setup_paged_harness = [](X86FrontendHarness& h) {
      constexpr prism::Addr kPml4 = 0x20000ULL;
      constexpr prism::Addr kPdpt = 0x21000ULL;
      constexpr prism::Addr kPd = 0x22000ULL;
      constexpr prism::Addr kPt = 0x23000ULL;
      constexpr uint64_t kPteFlags =
          (uint64_t{1} << 0) | (uint64_t{1} << 1) | (uint64_t{1} << 5) | (uint64_t{1} << 6);
      h.WriteU64(kPml4, kPdpt | kPteFlags);
      h.WriteU64(kPdpt, kPd | kPteFlags);
      h.WriteU64(kPd, kPt | kPteFlags);
      // Identity-map only pages `0x1000` (code) and `0x7000` (stack); leave `0x200000` unmapped.
      h.WriteU64(kPt + (kX86CodeBase >> 12) * 8ULL, kX86CodeBase | kPteFlags);
      h.WriteU64(kPt + ((kX86StackTop & ~prism::kPageMask) >> 12) * 8ULL,
                 (kX86StackTop & ~prism::kPageMask) | kPteFlags);
      ASSERT_TRUE(h.sysregs.WriteCr3(kPml4).ok);
      ASSERT_TRUE(h.sysregs.WriteCr4(h.sysregs.Cr4() | prism::kX86Cr4Pae).ok);
      ASSERT_TRUE(h.sysregs.WriteCr0(h.sysregs.Cr0() | prism::kX86Cr0Pe | prism::kX86Cr0Pg).ok);
      h.mmu.FlushAllTlb();
      h.mmu.SyncActiveTlb(h.cpu, h.sysregs);

      X86Asm a;
      a.Add(8U, X86Gpr::RAX, X86Gpr::RBX);  // 0x7FFF... + 1 -> SF=1, OF=1, AF=1, PF=1, CF=0, ZF=0
      a.LoadMem(8U, X86Gpr::RCX, X86Gpr::RSI, 0);  // #PF at 0x200000!
      a.Xor(8U, X86Gpr::RDX, X86Gpr::RDX);         // Dead-flag overwrite AFTER the faulting load
      h.WriteBytes(kX86CodeBase, a.Bytes());

      h.SetGpr(X86Gpr::RAX, 0x7FFF'FFFF'FFFF'FFFFULL);
      h.SetGpr(X86Gpr::RBX, 1ULL);
      h.SetGpr(X86Gpr::RSI, 0x0020'0000ULL);
      prism::X86Rflags(h.cpu) =
          prism::kX86DefaultRflags | prism::kX86RflagsCf | prism::kX86RflagsZf;
      prism::X86CcOpSlot(h.cpu) = static_cast<uint64_t>(prism::X86CcOp::EFLAGS);
    };

    const uint64_t expected_arith =
        prism::kX86RflagsSf | prism::kX86RflagsOf | prism::kX86RflagsAf | prism::kX86RflagsPf;

    // `ir-interp`:
    {
      X86FrontendHarness hi;
      setup_paged_harness(hi);
      hi.RunAt(kX86CodeBase, 3U);
      ASSERT_TRUE(hi.cpu.trap_pending);
      EXPECT_EQ(prism::UnpackX86TrapVector(hi.cpu.pending_trap.code),
                static_cast<uint8_t>(prism::X86Exception::PF));
      EXPECT_EQ(hi.cpu.pending_trap.tval, 0x0020'0000ULL);
      const uint64_t rflags = prism::MaterializeRflags(hi.cpu);
      EXPECT_EQ(rflags & prism::kX86RflagsArithMask, expected_arith);
    }
    // Native host `jit`:
    {
      X86FrontendHarness hj;
      setup_paged_harness(hj);
      const prism::IrBlock jblk = hj.translator.TranslateBlock(hj.cpu, hj.sysregs, hj.mmu,
                                                               kX86CodeBase, nullptr, 3U, false);
      run_jit_block(hj, jblk);
      ASSERT_TRUE(hj.cpu.trap_pending);
      EXPECT_EQ(prism::UnpackX86TrapVector(hj.cpu.pending_trap.code),
                static_cast<uint8_t>(prism::X86Exception::PF));
      EXPECT_EQ(hj.cpu.pending_trap.tval, 0x0020'0000ULL);
      const uint64_t rflags = prism::MaterializeRflags(hj.cpu);
      EXPECT_EQ(rflags & prism::kX86RflagsArithMask, expected_arith);
    }
  }
}

TEST(X86TranslatorAluTest, ExtendedTryFuseCondExhaustiveAcrossAllWidthsIrAndJit) {
  auto width_mask = [](uint8_t sz) -> uint64_t {
    return (sz == 8U) ? ~uint64_t{0} : ((uint64_t{1} << (static_cast<unsigned>(sz) * 8U)) - 1ULL);
  };
  auto corner_vals = [](uint8_t sz) -> std::vector<uint64_t> {
    const unsigned bits = static_cast<unsigned>(sz) * 8U;
    const uint64_t mask = (sz == 8U) ? ~uint64_t{0} : ((uint64_t{1} << bits) - 1ULL);
    const uint64_t sign = uint64_t{1} << (bits - 1U);
    return {
        0ULL,
        1ULL,
        2ULL,
        static_cast<uint64_t>(-1LL) & mask,
        static_cast<uint64_t>(-2LL) & mask,
        sign,                  // INT_MIN
        (sign + 1ULL) & mask,  // INT_MIN + 1
        (sign - 1ULL) & mask,  // INT_MAX
        (sign - 2ULL) & mask,  // INT_MAX - 1
    };
  };

  auto verify_fused = [](prism::X86CcOp cc_op, uint64_t dst, uint64_t src, uint64_t src2,
                         std::initializer_list<uint8_t> ccs) {
    prism::X86HelperTable helpers = prism::MakeDefaultX86Helpers();
    prism::CpuState oracle{};
    prism::X86CcOpSlot(oracle) = static_cast<uint64_t>(cc_op);
    prism::X86CcDst(oracle) = dst;
    prism::X86CcSrc(oracle) = src;
    prism::X86CcSrc2(oracle) = src2;
    prism::X86Rflags(oracle) = prism::kX86DefaultRflags;

    for (uint8_t cc : ccs) {
      prism::IrBuilder builder(kX86CodeBase);
      builder.SetGpr0IsZero(false);
      prism::X86TransCtx ctx{builder,      helpers,           prism::X86TbSpecFlags{},
                             kX86CodeBase, kX86CodeBase + 1U, 0U};
      ctx.SetLazyCc(cc_op, builder.EmitConst(dst), builder.EmitConst(src), builder.EmitConst(src2));

      prism::X86FusedCond fused{};
      ASSERT_TRUE(ctx.TryFuseCond(cc, fused))
          << "cc_op=" << static_cast<int>(cc_op) << " cc=" << static_cast<int>(cc);
      const prism::IrTemp bit = builder.EmitSetCond(fused.cond, fused.lhs, fused.rhs);
      builder.EmitWriteGpr(0U, bit);
      builder.EmitExitDirect(0U, kX86CodeBase + 1U, 1U);

      prism::IrBlock blk = builder.TakeBlock();
      ASSERT_TRUE(prism::VerifyIr(blk));
      for (const auto& inst : blk.insts) {
        EXPECT_NE(inst.op, prism::IrOp::CALL_HELPER);
      }

      prism::CpuState cpu{};
      prism::RunIrBlock(blk, cpu, {});
      EXPECT_EQ(cpu.gpr[0], prism::EvaluateX86Cond(cc, oracle) ? 1ULL : 0ULL)
          << "cc_op=" << static_cast<int>(cc_op) << " cc=" << static_cast<int>(cc) << " dst=" << dst
          << " src=" << src << " src2=" << src2;
    }
  };

  const std::initializer_list<uint8_t> kAllNonParity = {0, 1, 2, 3,  4,  5,  6,
                                                        7, 8, 9, 12, 13, 14, 15};
  const std::initializer_list<uint8_t> kShiftCcs = {4, 5, 8, 9};

  for (uint8_t sz : {uint8_t{1}, uint8_t{2}, uint8_t{4}, uint8_t{8}}) {
    const uint64_t mask = width_mask(sz);
    const std::vector<uint64_t> vals = corner_vals(sz);

    // INC & DEC across all 4 widths, all corner values, both CF=0 and CF=1, all 14 CCs.
    for (uint64_t a : vals) {
      for (uint64_t cf : {0ULL, 1ULL}) {
        verify_fused(prism::SelectX86CcOp(prism::X86CcOp::INC8, sz), (a + 1ULL) & mask, a, cf,
                     kAllNonParity);
        verify_fused(prism::SelectX86CcOp(prism::X86CcOp::DEC8, sz), (a - 1ULL) & mask, a, cf,
                     kAllNonParity);
      }
    }

    // ADD, SUB, LOGIC across all 4 widths and all corner-value pairs, all 14 CCs.
    for (uint64_t a : vals) {
      for (uint64_t b : vals) {
        verify_fused(prism::SelectX86CcOp(prism::X86CcOp::ADD8, sz), (a + b) & mask, a, b,
                     kAllNonParity);
        verify_fused(prism::SelectX86CcOp(prism::X86CcOp::SUB8, sz), (a - b) & mask, a, b,
                     kAllNonParity);
        verify_fused(prism::SelectX86CcOp(prism::X86CcOp::LOGIC8, sz), (a & b) & mask, a, b,
                     kAllNonParity);
      }
    }

    // SHL, SHR, SAR (immediate non-zero counts) across all 4 widths, E/NE/S/NS.
    const unsigned bits = static_cast<unsigned>(sz) * 8U;
    for (uint64_t a : vals) {
      for (uint64_t cnt : {1ULL, 3ULL, static_cast<uint64_t>(bits - 1U)}) {
        const uint64_t shl_res = (a << cnt) & mask;
        const uint64_t shr_res = (a >> cnt) & mask;
        const int64_t sa = static_cast<int64_t>(a << (64U - bits)) >> (64U - bits);
        const uint64_t sar_res = static_cast<uint64_t>(sa >> cnt) & mask;
        verify_fused(prism::SelectX86CcOp(prism::X86CcOp::SHL8, sz), shl_res, a, cnt, kShiftCcs);
        verify_fused(prism::SelectX86CcOp(prism::X86CcOp::SHR8, sz), shr_res, a, cnt, kShiftCcs);
        verify_fused(prism::SelectX86CcOp(prism::X86CcOp::SAR8, sz), sar_res, a, cnt, kShiftCcs);
      }
    }
  }

  // End-to-end `ir-interp` vs native host `jit` verification of fused `INC`/`DEC`/`ADD`/`SUB`/`SHL`
  // + `Jcc` with ZERO `CALL_HELPER` in the emitted TB.
  auto run_jit = [](X86FrontendHarness& h, const prism::IrBlock& raw_blk) {
    prism::IrBlock opt = raw_blk;
    prism::OptimizeIr(opt);
    ASSERT_TRUE(prism::VerifyIr(opt));
    auto tramp_res = prism::GetSharedHostTrampoline();
    ASSERT_TRUE(tramp_res.IsOk());
    auto cache_res = prism::CodeCache::Create(64U * 1024U);
    ASSERT_TRUE(cache_res.IsOk());
    prism::CodeCache cache = std::move(cache_res).Value();
    auto backend_res = prism::CreateHostJitBackend(*tramp_res.Value(), h.helpers.SlowPathHelpers());
    ASSERT_TRUE(backend_res.IsOk());
    auto tb_res = backend_res.Value()->Compile(opt, cache);
    ASSERT_TRUE(tb_res.IsOk());
    h.cpu.exec_budget = 64;
    h.cpu.slice_start_budget = 64;
    h.mmu.SyncActiveTlb(h.cpu, h.sysregs);
    ASSERT_TRUE(tramp_res.Value()->Enter(h.cpu, tb_res.Value().entry).IsOk());
  };

  struct FusedBranchCase {
    std::vector<uint8_t> code;
    uint64_t rax;
    uint64_t rbx;
    bool expect_taken;
  };
  auto make_inc_jcc = [](uint8_t cc) {
    X86Asm a;
    a.Xor(8U, X86Gpr::RDX, X86Gpr::RDX);  // Establishes known CF=0 so INC's EmitReadCf fuses.
    a.Inc(8U, X86Gpr::RAX);
    a.JccRel8(cc, 16);
    return a.Bytes();
  };
  auto make_dec_jcc = [](uint8_t cc) {
    X86Asm a;
    a.Xor(8U, X86Gpr::RDX, X86Gpr::RDX);  // Establishes known CF=0 so DEC's EmitReadCf fuses.
    a.Dec(8U, X86Gpr::RAX);
    a.JccRel8(cc, 16);
    return a.Bytes();
  };
  auto make_add_jcc = [](uint8_t cc) {
    X86Asm a;
    a.Add(8U, X86Gpr::RAX, X86Gpr::RBX);
    a.JccRel8(cc, 16);
    return a.Bytes();
  };
  auto make_sub_jcc = [](uint8_t cc) {
    X86Asm a;
    a.Sub(8U, X86Gpr::RAX, X86Gpr::RBX);
    a.JccRel8(cc, 16);
    return a.Bytes();
  };
  auto make_shl_jcc = [](uint8_t cc) {
    X86Asm a;
    a.ShlImm(8U, X86Gpr::RAX, 1U);
    a.JccRel8(cc, 16);
    return a.Bytes();
  };

  const std::vector<FusedBranchCase> branch_cases = {
      {make_inc_jcc(0U), 0x7FFF'FFFF'FFFF'FFFFULL, 0ULL, true},  // INC INT64_MAX -> JO taken
      {make_inc_jcc(12U), 0x7FFF'FFFF'FFFF'FFFFULL, 0ULL,
       false},                                        // INC INT64_MAX -> JL not taken (SF=1,OF=1)
      {make_inc_jcc(14U), ~uint64_t{0}, 0ULL, true},  // INC -1 -> 0 -> JLE taken (ZF=1)
      {make_dec_jcc(0U), 0x8000'0000'0000'0000ULL, 0ULL, true},  // DEC INT64_MIN -> JO taken
      {make_dec_jcc(12U), 0x8000'0000'0000'0000ULL, 0ULL,
       true},                                  // DEC INT64_MIN -> JL taken (SF=0,OF=1)
      {make_dec_jcc(15U), 1ULL, 0ULL, false},  // DEC 1 -> 0 -> JG not taken
      {make_dec_jcc(15U), 2ULL, 0ULL, true},   // DEC 2 -> 1 -> JG taken
      {make_add_jcc(0U), 0x7FFF'FFFF'FFFF'FFFFULL, 1ULL, true},  // ADD overflow -> JO taken
      {make_add_jcc(2U), 0xFFFF'FFFF'FFFF'FFFFULL, 1ULL, true},  // ADD wrap -> JB taken
      {make_add_jcc(12U), 0x7FFF'FFFF'FFFF'FFFFULL, 1ULL,
       false},                                                   // ADD INT64_MAX+1 -> JL not taken
      {make_add_jcc(14U), 0x8000'0000'0000'0000ULL, 0x8000'0000'0000'0000ULL, true},  // JLE taken
      {make_sub_jcc(0U), 0x8000'0000'0000'0000ULL, 1ULL, true},  // SUB INT64_MIN-1 -> JO taken
      {make_shl_jcc(4U), 0x8000'0000'0000'0000ULL, 0ULL, true},  // SHL 1 -> 0 -> JE taken
      {make_shl_jcc(8U), 0x4000'0000'0000'0000ULL, 0ULL, true},  // SHL 1 -> sign bit -> JS taken
  };

  for (size_t idx = 0U; idx < branch_cases.size(); ++idx) {
    const FusedBranchCase& bc = branch_cases[idx];
    const prism::Addr expected_pc =
        kX86CodeBase + bc.code.size() + (bc.expect_taken ? 16ULL : 0ULL);

    X86FrontendHarness hi;
    hi.WriteBytes(kX86CodeBase, bc.code);
    hi.SetGpr(X86Gpr::RAX, bc.rax);
    hi.SetGpr(X86Gpr::RBX, bc.rbx);
    const prism::IrBlock blk = hi.RunAt(kX86CodeBase, 3U);
    for (const auto& inst : blk.insts) {
      EXPECT_NE(inst.op, prism::IrOp::CALL_HELPER) << "branch case " << idx;
    }
    EXPECT_EQ(hi.cpu.pc, expected_pc) << "ir-interp branch case " << idx;

    X86FrontendHarness hj;
    hj.WriteBytes(kX86CodeBase, bc.code);
    hj.SetGpr(X86Gpr::RAX, bc.rax);
    hj.SetGpr(X86Gpr::RBX, bc.rbx);
    const prism::IrBlock jblk =
        hj.translator.TranslateBlock(hj.cpu, hj.sysregs, hj.mmu, kX86CodeBase, nullptr, 3U, false);
    run_jit(hj, jblk);
    EXPECT_EQ(hj.cpu.pc, expected_pc) << "jit branch case " << idx;
    EXPECT_EQ(prism::MaterializeRflags(hj.cpu), prism::MaterializeRflags(hi.cpu))
        << "flags mismatch on branch case " << idx;
  }

  // Standalone TB-entry `inc rax; jle +16` preserves incoming `CF = 1` across
  // TB exit while still fusing `jle` inline (exactly 1 helper call for `EmitReadCf`).
  {
    X86Asm a;
    a.Inc(8U, X86Gpr::RAX);
    a.JccRel8(14U, 16);
    X86FrontendHarness h;
    h.WriteBytes(kX86CodeBase, a.Bytes());
    h.SetGpr(X86Gpr::RAX, ~uint64_t{0});
    prism::X86Rflags(h.cpu) = prism::kX86DefaultRflags | prism::kX86RflagsCf;
    prism::X86CcOpSlot(h.cpu) = static_cast<uint64_t>(prism::X86CcOp::EFLAGS);
    const prism::IrBlock blk = h.RunAt(kX86CodeBase, 2U);
    uint32_t helper_calls = 0U;
    for (const auto& inst : blk.insts) {
      if (inst.op == prism::IrOp::CALL_HELPER) {
        ++helper_calls;
      }
    }
    EXPECT_EQ(helper_calls, 1U);
    EXPECT_EQ(h.cpu.pc, kX86CodeBase + a.Size() + 16ULL);
    EXPECT_NE(prism::MaterializeRflags(h.cpu) & prism::kX86RflagsCf, 0ULL);
    EXPECT_NE(prism::MaterializeRflags(h.cpu) & prism::kX86RflagsZf, 0ULL);
  }
}

}  // namespace
