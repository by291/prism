// =============================================================================
// tests/unit/test_a64_frontend.cpp — Unit Tests for A64 Decoder & Translators
// =============================================================================

#include <gtest/gtest.h>

#include <cstdint>
#include <cstring>
#include <vector>

#include "core/arch/aarch64/a64_defs.hpp"
#include "core/arch/aarch64/a64_fp_helpers.hpp"
#include "core/arch/aarch64/a64_mmu.hpp"
#include "core/arch/aarch64/a64_runtime_helpers.hpp"
#include "core/arch/aarch64/a64_sysregs.hpp"
#include "core/arch/aarch64/a64_trap.hpp"
#include "core/cpu/cpu_state.hpp"
#include "core/mmu/address_space.hpp"
#include "core/mmu/soft_tlb.hpp"
#include "jit/frontend/aarch64/a64_decoder.hpp"
#include "jit/frontend/aarch64/a64_translator.hpp"
#include "jit/ir/ir_interpreter.hpp"
#include "tests/a64_asm_gen.hpp"

namespace {

using prism::A64Cond;
using prism::A64Ec;
using prism::A64Fsc;
using prism::A64Group;
using prism::A64HelperTable;
using prism::A64Mmu;
using prism::A64Opcode;
using prism::A64RuntimeEnv;
using prism::A64SysRegBank;
using prism::A64Translator;
using prism::Addr;
using prism::AddressSpace;
using prism::CpuState;
using prism::IrBlock;
using prism::IrRuntimeHooks;
using prism::SoftTlb;

namespace a64 = prism::a64;
namespace asm64 = prism::a64_asm;
namespace sys = prism::a64_sysreg;

constexpr Addr kDramBase = 0x4000'0000ULL;
constexpr size_t kDramSize = 0x10'0000U;  // 1 MiB

struct A64FrontendHarness {
  AddressSpace bus{kDramBase, kDramSize};
  SoftTlb tlb{};
  A64SysRegBank sysregs{0U};
  A64Mmu mmu{bus, tlb};
  A64HelperTable helpers = prism::MakeDefaultA64Helpers();
  A64RuntimeEnv env{};
  A64Translator translator{helpers};
  CpuState cpu{};

  A64FrontendHarness() {
    env.sysregs = &sysregs;
    env.mmu = &mmu;
    env.tlb = &tlb;
    env.bus = &bus;

    prism::A64Pstate(cpu) = a64::kPstateEl1 | a64::kPstateSpSel;
    cpu.machine_ptr = &env;
    cpu.tlb_ptr = tlb.Data();
    mmu.SyncActiveTlb(cpu, sysregs);
  }

  void WriteProgram(Addr base, const std::vector<uint32_t>& insns) {
    uint8_t* ptr = bus.DramHostPtr(base, insns.size() * 4U);
    ASSERT_NE(ptr, nullptr);
    std::memcpy(ptr, insns.data(), insns.size() * 4U);
  }

  IrRuntimeHooks Hooks() const {
    IrRuntimeHooks h{};
    h.guest_load = [fn = helpers.load_slow](CpuState& c, Addr vaddr, prism::MemWidth w,
                                            uint8_t mem_flags, Addr pc, uint16_t insns,
                                            uint64_t& val_out) {
      val_out = fn(&c, vaddr, prism::PackMemArg(w, insns, mem_flags), pc, 0ULL);
      return !c.trap_pending && !c.debug_exit_pending;
    };
    h.guest_store = [fn = helpers.store_slow](CpuState& c, Addr vaddr, uint64_t val,
                                              prism::MemWidth w, uint8_t mem_flags, Addr pc,
                                              uint16_t insns) {
      fn(&c, vaddr, val, prism::PackMemArg(w, insns, mem_flags), pc);
      return !c.trap_pending && !c.debug_exit_pending;
    };
    h.cache_zero_64 = [fn = helpers.dc_zva](CpuState& c, Addr vaddr, uint16_t insns, Addr pc) {
      fn(&c, vaddr, insns, pc, 0ULL);
      return !c.trap_pending && !c.debug_exit_pending;
    };
    return h;
  }

  void RunBlockAt(Addr pc) {
    cpu.pc = pc;
    cpu.trap_pending = false;
    IrBlock blk = translator.TranslateBlock(cpu, sysregs, mmu, pc);
    ASSERT_FALSE(blk.gpr0_is_zero);
    prism::RunIrBlock(blk, cpu, Hooks());
  }
};

TEST(A64FrontendTest, DecoderAndDecodeBitMasksCoverAllCoreGroupsAndReservedCases) {
  EXPECT_EQ(prism::DecodeA64(asm64::AddImm(true, 0, 1, 42)).opcode, A64Opcode::ADD_IMM);
  EXPECT_EQ(prism::DecodeA64(asm64::Adrp(2, 1)).opcode, A64Opcode::ADRP);
  EXPECT_EQ(prism::DecodeA64(asm64::Movz(true, 3, 0x1234, 1)).opcode, A64Opcode::MOVZ);
  EXPECT_EQ(prism::DecodeA64(asm64::AddSubShifted(true, true, true, 31, 4, 5)).opcode,
            A64Opcode::SUBS_SR);
  EXPECT_EQ(prism::DecodeA64(asm64::CondSel(true, false, true, 6, 7, 8, 0)).opcode,
            A64Opcode::CSINC);
  EXPECT_EQ(prism::DecodeA64(asm64::BCond(0, 16)).opcode, A64Opcode::B_COND);
  EXPECT_EQ(prism::DecodeA64(asm64::Ret()).opcode, A64Opcode::RET);
  EXPECT_EQ(prism::DecodeA64(asm64::Eret()).opcode, A64Opcode::ERET);
  EXPECT_EQ(prism::DecodeA64(asm64::LdrStrUimm(3, 1, 0, 31, 2)).opcode, A64Opcode::LDST_UIMM_INT);
  EXPECT_EQ(prism::DecodeA64(asm64::Cas(3, true, true, 1, 2, 3)).opcode, A64Opcode::CAS);
  EXPECT_EQ(prism::DecodeA64(asm64::Casp(true, true, true, 0, 2, 4)).opcode, A64Opcode::CASP);
  EXPECT_EQ(prism::DecodeA64(asm64::LseLdop(3, 0, false, 1, 2, 3)).opcode, A64Opcode::LSE_LDOP);
  EXPECT_EQ(prism::DecodeA64(asm64::Mrs(0, sys::kVbarEl1)).opcode, A64Opcode::MRS);
  EXPECT_EQ(prism::DecodeA64(asm64::Msr(sys::kVbarEl1, 0)).opcode, A64Opcode::MSR_REG);
  EXPECT_EQ(prism::DecodeA64(asm64::Svc(0x42)).opcode, A64Opcode::SVC);
  EXPECT_EQ(prism::DecodeA64(asm64::Nop()).opcode, A64Opcode::HINT);
  EXPECT_EQ(prism::DecodeA64(0x0000'0000U).opcode, A64Opcode::ILLEGAL);

  // `DecodeA64BitMasks`: 0x00FF'00FF'00FF'00FF (`esize=16`, `s=7`, `r=0`, `N=0`, `imms=0b100111`).
  const auto m1 =
      prism::DecodeA64BitMasks(/*n=*/false, /*imms=*/0b100111U, /*immr=*/0U, true, true);
  ASSERT_TRUE(m1.has_value());
  EXPECT_EQ(m1->wmask, 0x00FF'00FF'00FF'00FFULL);

  // Reserved cases: `N=1` with 32-bit, or all-ones `imms=63` for logical immediate.
  EXPECT_FALSE(prism::DecodeA64BitMasks(true, 0U, 0U, true, false).has_value());
  EXPECT_FALSE(prism::DecodeA64BitMasks(true, 63U, 0U, true, true).has_value());
}

TEST(A64FrontendTest, DpImmDpRegNzcvBitfieldsDivBitopsAndCrc32) {
  A64FrontendHarness h;
  const Addr kCode = kDramBase + 0x1000ULL;

  // Test `gpr[0]` is writable (`gpr0_is_zero == false`), 32-bit zero-extension,
  // `ADRP`/`ADR`, `MOVZ`/`MOVK`, `SBFM`/`BFM`/`UBFM`, `EXTR`, `ADDS`/`ADCS`/`SBCS`,
  // `CCMP`, `CSEL`/`CSNEG`, `SDIV` by zero -> 0, `RBIT`/`REV`/`CLZ`/`CLS`, `MADD`/`UMULH`,
  // `CRC32B`.
  const std::vector<uint32_t> prog = {
      asm64::Movz(true, 0, 0x1234U, 0U),               // X0 = 0x1234 (writable X0!)
      asm64::Movk(true, 0, 0x5678U, 1U),               // X0 = 0x56781234
      asm64::Adr(1, 0x20),                             // X1 = (kCode + 8) + 0x20
      asm64::Adrp(2, 2),                               // X2 = (kCode & ~0xFFF) + 0x2000
      asm64::AddImm(false, 3, 0, 1U),                  // W3 = 0x56781235 (zero-ext to X3)
      asm64::Bitfield(true, 0U, 4, 0, 0U, 7U),         // SBFM X4, X0, #0, #7 (SXTB 0x34 = 0x34)
      asm64::Bitfield(true, 2U, 5, 0, 16U, 31U),       // UBFM X5, X0, #16, #31 (0x5678)
      asm64::Bitfield(true, 1U, 5, 0, 60U, 3U),        // BFI X5, X0, #4, #4 -> low byte 0x48
      asm64::Extr(true, 6, 0, 5, 4U),                  // EXTR X6, X0, X5, #4
      asm64::Movn(true, 7, 0U, 0U),                    // X7 = -1
      asm64::AddsImm(true, 8, 7, 1U),                  // X8 = 0, Z=1, C=1, N=0, V=0
      asm64::AdcSbc(true, false, true, 9, 7, 31U),     // ADCS X9, X7, XZR -> -1 + 0 + C(1) = 0, C=1
      asm64::CondSel(true, true, true, 10, 0, 5, 0U),  // CSNEG X10, X0, X5, EQ (Z=1 -> X0)
      asm64::CondSel(true, true, true, 11, 0, 5, 1U),  // CSNEG X11, X0, X5, NE (Z=0 false -> -X5)
      asm64::DataProc2(true, 3U, 12, 0, 8),            // SDIV X12, X0, X8(0) -> 0 (not -1!)
      asm64::DataProc1(true, 0U, 13, 0),               // RBIT X13, X0
      asm64::DataProc1(true, 4U, 14, 0),               // CLZ X14, X0 (0x56781234 -> 33)
      asm64::DataProc1(true, 5U, 15, 7),               // CLS X15, X7(-1) -> 63
      asm64::Madd(true, false, 16, 5, 3, 0),           // X16 = X0 + X5 * X3
      asm64::DataProc2(false, 0x10U, 17, 7, 0),        // CRC32B W17, W7(0xFFFFFFFF), W0(0x34)
      asm64::B(0),                                     // End TB cleanly
  };
  h.WriteProgram(kCode, prog);
  h.RunBlockAt(kCode);

  EXPECT_FALSE(h.cpu.trap_pending);
  EXPECT_EQ(h.cpu.gpr[0], 0x5678'1234ULL);
  EXPECT_EQ(h.cpu.gpr[1], kCode + 8ULL + 0x20ULL);
  EXPECT_EQ(h.cpu.gpr[2], kCode + 0x2000ULL);
  EXPECT_EQ(h.cpu.gpr[3], 0x5678'1235ULL);
  EXPECT_EQ(h.cpu.gpr[4], 0x34ULL);
  EXPECT_EQ(h.cpu.gpr[5], 0x5648ULL);
  EXPECT_EQ(h.cpu.gpr[6], (0x5648ULL >> 4) | (0x5678'1234ULL << 60));
  EXPECT_EQ(h.cpu.gpr[8], 0ULL);
  EXPECT_EQ(h.cpu.gpr[9], 0ULL);
  EXPECT_EQ(prism::A64Nzcv(h.cpu), a64::kPstateZ | a64::kPstateC);
  EXPECT_EQ(h.cpu.gpr[10], 0x5678'1234ULL);
  EXPECT_EQ(h.cpu.gpr[11], uint64_t{0} - 0x5648ULL);
  EXPECT_EQ(h.cpu.gpr[12], 0ULL);
  EXPECT_EQ(h.cpu.gpr[14], 33ULL);
  EXPECT_EQ(h.cpu.gpr[15], 63ULL);
  EXPECT_EQ(h.cpu.gpr[16], 0x5678'1234ULL + 0x5648ULL * 0x5678'1235ULL);
  EXPECT_EQ(h.cpu.gpr[17], prism::A64Crc32(0xFFFF'FFFFU, 0x34U, 1U, false));
}

TEST(A64FrontendTest, LoadStorePairExclLseBranchesAndSystemTraps) {
  A64FrontendHarness h;
  const Addr kCode = kDramBase + 0x2000ULL;
  const Addr kData = kDramBase + 0x8000ULL;

  // 1. Pre-index `STP`, `LDP`, `LDXR`/`STXR`, `CAS`, `CASP`, `LDADD`, `DC ZVA`, `BLR X30` with
  // TBI0.
  ASSERT_TRUE(h.sysregs.Write(sys::kTcrEl1, h.cpu, a64::kTcrTbi0).ok);
  h.cpu.gpr[1] = kData;
  h.cpu.gpr[2] = 0x1111'2222'3333'4444ULL;
  h.cpu.gpr[3] = 0x5555'6666'7777'8888ULL;
  h.cpu.gpr[30] = 0xAB00'0000'0000'0000ULL | (kCode + 0x100ULL);  // Tagged target PC!

  const std::vector<uint32_t> prog = {
      asm64::LdrStrPair(2, false, 3, 2, 3, 1, 2),  // STP X2, X3, [X1, #16]!
      asm64::LdrStrPair(2, true, 2, 4, 5, 1, 0),   // LDP X4, X5, [X1]
      asm64::Ldxr(3, true, 6, 1),                  // LDAXR X6, [X1]
      asm64::Stxr(3, true, 7, 3, 1),               // STLXR W7, X3, [X1] (succeeds: W7=0)
      asm64::Cas(3, true, true, 3, 2, 1),          // CASAL X3, X2, [X1] (swaps back X2)
      asm64::Casp(true, true, true, 2, 4, 1),      // CASPAL X2, X3, X4, X5, [X1]
      asm64::LseLdop(3, 0, false, 8, 9, 1),        // LDADD X8(0), X9, [X1]
      asm64::Blr(30),                              // BLR X30 (read old X30, strip TBI0 tag!)
  };
  h.WriteProgram(kCode, prog);
  h.RunBlockAt(kCode);

  EXPECT_FALSE(h.cpu.trap_pending);
  EXPECT_EQ(h.cpu.gpr[1], kData + 16ULL);
  EXPECT_EQ(h.cpu.gpr[4], 0x1111'2222'3333'4444ULL);
  EXPECT_EQ(h.cpu.gpr[5], 0x5555'6666'7777'8888ULL);
  EXPECT_EQ(h.cpu.gpr[6], 0x1111'2222'3333'4444ULL);
  EXPECT_EQ(h.cpu.gpr[7], 0ULL);
  EXPECT_EQ(h.cpu.gpr[9], 0x1111'2222'3333'4444ULL);
  EXPECT_EQ(h.cpu.gpr[30], kCode + prog.size() * 4ULL);
  EXPECT_EQ(h.cpu.next_pc, kCode + 0x100ULL);  // TBI0 tag stripped!

  // 2. `LDAR` on unaligned address MUST trap Alignment Fault even with `SCTLR_EL1.A == 0`!
  h.cpu.gpr[1] = kData + 3ULL;
  h.WriteProgram(kCode + 0x200ULL, {asm64::Ldar(3, 0, 1)});
  h.RunBlockAt(kCode + 0x200ULL);
  EXPECT_TRUE(h.cpu.trap_pending);
  EXPECT_EQ(h.cpu.pending_trap.code >> 26, static_cast<uint64_t>(A64Ec::DATA_ABORT_SAME));
  EXPECT_EQ(h.cpu.pending_trap.code & 0x3FULL, static_cast<uint64_t>(A64Fsc::ALIGNMENT));

  // 3. `SP_ALIGN` trap when `SCTLR_EL1.SA == 1` and `SP & 0xF != 0`.
  ASSERT_TRUE(h.sysregs.Write(sys::kSctlrEl1, h.cpu, a64::kSctlrSa).ok);
  h.cpu.gpr[31] = kData + 8ULL;  // 8-byte aligned, NOT 16-byte aligned!
  h.WriteProgram(kCode + 0x300ULL, {asm64::LdrStrUimm(3, 1, 0, 31, 0)});
  h.RunBlockAt(kCode + 0x300ULL);
  EXPECT_TRUE(h.cpu.trap_pending);
  EXPECT_EQ(h.cpu.pending_trap.code >> 26, static_cast<uint64_t>(A64Ec::SP_ALIGN));

  // 4. `PC_ALIGN` trap when `start_pc & 3 != 0`.
  h.RunBlockAt(kCode + 2ULL);
  EXPECT_TRUE(h.cpu.trap_pending);
  EXPECT_EQ(h.cpu.pending_trap.code >> 26, static_cast<uint64_t>(A64Ec::PC_ALIGN));
  EXPECT_EQ(h.cpu.pending_trap.tval, kCode + 2ULL);

  // 5. `CPACR_EL1.FPEN == 0` traps FP/ASIMD instruction with `EC = FP_ASIMD_ACCESS`.
  ASSERT_TRUE(h.sysregs.Write(sys::kCpacrEl1, h.cpu, 0ULL).ok);
  h.WriteProgram(kCode + 0x400ULL, {0x4EA1'8402U});  // `ADD V2.4S, V0.4S, V1.4S`
  h.RunBlockAt(kCode + 0x400ULL);
  EXPECT_TRUE(h.cpu.trap_pending);
  EXPECT_EQ(h.cpu.pending_trap.code >> 26, static_cast<uint64_t>(A64Ec::FP_ASIMD_ACCESS));
}

TEST(A64FrontendTest, Crc32IeeeAndCastagnoliAllWidths) {
  A64FrontendHarness h;
  const Addr kCode = kDramBase + 0x4000ULL;

  // Verify every `FEAT_CRC32` width (`B/H/W/X`) for both IEEE 802.3 (`CRC32*`)
  // and Castagnoli (`CRC32C*`), catching any polynomial-select flag mismatch.
  h.cpu.gpr[0] = 0xFFFF'FFFFULL;
  h.cpu.gpr[1] = 0x1122'3344'5566'7788ULL;

  const std::vector<uint32_t> prog = {
      0x1AC1'4002U,  // CRC32B  W2, W0, W1
      0x1AC1'4403U,  // CRC32H  W3, W0, W1
      0x1AC1'4804U,  // CRC32W  W4, W0, W1
      0x9AC1'4C05U,  // CRC32X  W5, W0, X1
      0x1AC1'5006U,  // CRC32CB W6, W0, W1
      0x1AC1'5407U,  // CRC32CH W7, W0, W1
      0x1AC1'5808U,  // CRC32CW W8, W0, W1
      0x9AC1'5C09U,  // CRC32CX W9, W0, X1
      asm64::B(0),   // End TB cleanly
  };
  h.WriteProgram(kCode, prog);
  h.RunBlockAt(kCode);

  EXPECT_FALSE(h.cpu.trap_pending);
  EXPECT_EQ(h.cpu.gpr[2], prism::A64Crc32(0xFFFF'FFFFU, 0x1122'3344'5566'7788ULL, 1U, false));
  EXPECT_EQ(h.cpu.gpr[3], prism::A64Crc32(0xFFFF'FFFFU, 0x1122'3344'5566'7788ULL, 2U, false));
  EXPECT_EQ(h.cpu.gpr[4], prism::A64Crc32(0xFFFF'FFFFU, 0x1122'3344'5566'7788ULL, 4U, false));
  EXPECT_EQ(h.cpu.gpr[5], prism::A64Crc32(0xFFFF'FFFFU, 0x1122'3344'5566'7788ULL, 8U, false));
  EXPECT_EQ(h.cpu.gpr[6], prism::A64Crc32(0xFFFF'FFFFU, 0x1122'3344'5566'7788ULL, 1U, true));
  EXPECT_EQ(h.cpu.gpr[7], prism::A64Crc32(0xFFFF'FFFFU, 0x1122'3344'5566'7788ULL, 2U, true));
  EXPECT_EQ(h.cpu.gpr[8], prism::A64Crc32(0xFFFF'FFFFU, 0x1122'3344'5566'7788ULL, 4U, true));
  EXPECT_EQ(h.cpu.gpr[9], prism::A64Crc32(0xFFFF'FFFFU, 0x1122'3344'5566'7788ULL, 8U, true));
  EXPECT_NE(h.cpu.gpr[5], h.cpu.gpr[9]);
}

TEST(A64FrontendTest, PcRelAdrAdrpBlAndSpAlignmentTracking) {
  A64FrontendHarness h;
  const Addr kCode = kDramBase + 0x5000ULL;
  const Addr kData = kDramBase + 0x9000ULL;

  // 1. Verify `pcrel = true` anchors `ADR`, `ADRP`, and `BL` on `cpu.pc_page_base`
  //    so relocating `pc_page_base` shifts computed addresses accurately without
  //    recompiling the block.
  const std::vector<uint32_t> pcrel_prog = {
      asm64::Adr(1, 0x20),  // X1 = pc + 0x20
      asm64::Adrp(2, 3),    // X2 = (pc & ~0xFFF) + 0x3000
      asm64::Bl(16),        // X30 = pc + 4; exit to pc + 16
  };
  h.WriteProgram(kCode, pcrel_prog);
  const IrBlock block =
      h.translator.TranslateBlock(h.cpu, h.sysregs, h.mmu, kCode, nullptr, 0U, /*pcrel=*/true);
  ASSERT_TRUE(block.pcrel);

  const Addr kRelocPage = 0x0000'FFFF'AA00'0000ULL;
  h.cpu.pc = kRelocPage;
  h.cpu.pc_page_base = kRelocPage;
  h.cpu.trap_pending = false;
  (void)prism::RunIrBlock(block, h.cpu, h.Hooks());

  EXPECT_FALSE(h.cpu.trap_pending);
  EXPECT_EQ(h.cpu.gpr[1], kRelocPage + 0x20ULL);
  EXPECT_EQ(h.cpu.gpr[2], kRelocPage + 0x3000ULL);
  EXPECT_EQ(h.cpu.gpr[30], kRelocPage + 12ULL);
  EXPECT_EQ(h.cpu.next_pc, kRelocPage + 24ULL);

  // 2. Verify `sp_known_aligned` tracking allows back-to-back 16-byte-aligned
  //    `SP` updates/loads without spurious faults, yet STILL traps `SP_ALIGN`
  //    immediately after a non-16-byte-aligned `SUB SP, SP, #8`.
  ASSERT_TRUE(h.sysregs.Write(sys::kSctlrEl1, h.cpu, a64::kSctlrSa).ok);
  h.cpu.gpr[31] = kData + 0x100ULL;  // 16-byte aligned.
  h.cpu.trap_pending = false;
  const std::vector<uint32_t> sp_prog = {
      asm64::LdrStrUimm(3, 1, 0, 31, 0),  // LDR X0, [SP]      (checks SP, marks aligned)
      asm64::SubImm(true, 31, 31, 16U),   // SUB SP, SP, #16   (preserves 16B alignment)
      asm64::LdrStrUimm(3, 1, 0, 31, 0),  // LDR X1, [SP]      (fast path: known aligned)
      asm64::SubImm(true, 31, 31, 8U),    // SUB SP, SP, #8    (breaks 16B alignment!)
      asm64::LdrStrUimm(3, 1, 0, 31, 0),  // LDR X2, [SP]      (MUST trap SP_ALIGN!)
      asm64::B(0),
  };
  h.WriteProgram(kCode + 0x100ULL, sp_prog);
  h.RunBlockAt(kCode + 0x100ULL);

  EXPECT_TRUE(h.cpu.trap_pending);
  EXPECT_EQ(h.cpu.pending_trap.code >> 26, static_cast<uint64_t>(A64Ec::SP_ALIGN));
  EXPECT_EQ(h.cpu.gpr[31], kData + 0x100ULL - 24ULL);
}

TEST(A64FrontendTest, InlineHotMrsMsrAndDaifSetEmitZeroHelpersAndRespectEl0Traps) {
  A64FrontendHarness h;
  const Addr kCode = kDramBase + 0x6000ULL;

  // 1. At EL1h (`SPSel = 1`), inline `MSR`/`MRS` on `TPIDR_EL0`, `TPIDR_EL1`,
  //    `TPIDRRO_EL0`, `SP_EL0`, `NZCV`, `CurrentEL`, `DAIF`, and `MSR DAIFSet`
  //    must execute without emitting ANY `CALL_HELPER` instruction.
  prism::A64Pstate(h.cpu) = a64::kPstateEl1 | a64::kPstateSpSel;
  h.cpu.gpr[0] = 0x1111'2222'3333'4444ULL;
  h.cpu.gpr[1] = 0x5555'6666'7777'8888ULL;
  h.cpu.gpr[2] = 0x9999'AAAA'BBBB'CCCCULL;
  h.cpu.gpr[3] = a64::kPstateN | a64::kPstateC | 0xFFULL;  // low bits masked off by NZCV
  h.cpu.gpr[31] = 0xFFFF'0000'1111'0000ULL;                // active SP_EL1
  prism::A64SpEl0(h.cpu) = 0x0000'7FFF'DEAD'BEEFULL;       // shadow SP_EL0

  // `MSR DAIFSet, #0b0010` (`op1=3, CRm=2, op2=6`) = `0xD50342DF`.
  constexpr uint32_t kMsrDaifSet2 = 0xD503'42DFU;
  const std::vector<uint32_t> el1_prog = {
      asm64::Msr(sys::kTpidrEl0, 0),
      asm64::Msr(sys::kTpidrEl1, 1),
      asm64::Msr(sys::kTpidrroEl0, 2),
      asm64::Msr(sys::kNzcv, 3),
      kMsrDaifSet2,
      asm64::Mrs(10, sys::kTpidrEl0),
      asm64::Mrs(11, sys::kTpidrEl1),
      asm64::Mrs(12, sys::kTpidrroEl0),
      asm64::Mrs(13, sys::kSpEl0),
      asm64::Mrs(14, sys::kNzcv),
      asm64::Mrs(15, sys::kCurrentEl),
      asm64::Mrs(16, sys::kDaif),
      asm64::B(0),
  };
  h.WriteProgram(kCode, el1_prog);
  const IrBlock block = h.translator.TranslateBlock(h.cpu, h.sysregs, h.mmu, kCode);
  for (const prism::IrInst& inst : block.insts) {
    EXPECT_NE(inst.op, prism::IrOp::CALL_HELPER);
  }
  (void)prism::RunIrBlock(block, h.cpu, h.Hooks());

  EXPECT_FALSE(h.cpu.trap_pending);
  EXPECT_EQ(h.cpu.gpr[10], 0x1111'2222'3333'4444ULL);
  EXPECT_EQ(h.cpu.gpr[11], 0x5555'6666'7777'8888ULL);
  EXPECT_EQ(h.cpu.gpr[12], 0x9999'AAAA'BBBB'CCCCULL);
  EXPECT_EQ(h.cpu.gpr[13], 0x0000'7FFF'DEAD'BEEFULL);
  EXPECT_EQ(h.cpu.gpr[14], a64::kPstateN | a64::kPstateC);
  EXPECT_EQ(h.cpu.gpr[15], 1ULL << 2);
  EXPECT_EQ(h.cpu.gpr[16], 2ULL << 6);

  // 2. At EL1t (`SPSel = 0`), `MRS X13, SP_EL0` must read live `gpr[31]`.
  prism::A64Pstate(h.cpu) = a64::kPstateEl1;  // `SPSel = 0`.
  h.cpu.gpr[31] = 0x0000'1234'5678'9AB0ULL;
  prism::A64SpEl0(h.cpu) = 0xDEAD'BEEF'0000'0000ULL;
  h.WriteProgram(kCode + 0x100ULL, {asm64::Mrs(13, sys::kSpEl0), asm64::B(0)});
  h.RunBlockAt(kCode + 0x100ULL);
  EXPECT_FALSE(h.cpu.trap_pending);
  EXPECT_EQ(h.cpu.gpr[13], 0x0000'1234'5678'9AB0ULL);

  // 3. At EL0, `MRS X11, TPIDR_EL1` must still fall back and trap `UNKNOWN`.
  prism::A64Pstate(h.cpu) = a64::kPstateEl0;
  h.WriteProgram(kCode + 0x200ULL, {asm64::Mrs(11, sys::kTpidrEl1), asm64::B(0)});
  h.RunBlockAt(kCode + 0x200ULL);
  EXPECT_TRUE(h.cpu.trap_pending);
  EXPECT_EQ(h.cpu.pending_trap.code >> 26, static_cast<uint64_t>(A64Ec::UNKNOWN));
}

}  // namespace
