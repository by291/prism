// =============================================================================
// tests/unit/test_x86_decoder.cpp — Unit Tests for x86_64 Decoder & Assembler
// =============================================================================

#include <gtest/gtest.h>

#include <array>
#include <cstdint>
#include <vector>

#include "x86_frontend_test_helpers.hpp"

namespace {

using namespace prism::test;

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

}  // namespace
