// =============================================================================
// tests/diff/test_a64_ir_vs_jit.cpp — AArch64 IR Interpreter vs Native JIT Diff
// =============================================================================
//
// Translates identical AArch64 (A64) instruction sequences through
// `A64Translator` and executes them under BOTH the reference `IrInterpreter`
// (`RunIrBlock`) and the native host JIT backend (`Arm64Backend` or
// `X86_64Backend`), asserting bit-identical:
//   - `gpr[0..31]` (incl. writable `X0` and `SP`)
//   - `fpr[0..31]` & `vreg_hi[0..31]` (full 128-bit `V0..V31`)
//   - `pstate`, `nzcv`, `fpcr`, `fpsr`, `pc`, `next_pc`, `instret`
//   - `trap_pending`, `pending_trap.{code, tval}`, `reservation_valid`
//   - Entire guest DRAM buffer
// =============================================================================

#include <gtest/gtest.h>

#include <bit>
#include <cstdint>
#include <cstring>
#include <functional>
#include <memory>
#include <vector>

#include "core/arch/aarch64/a64_debug_unit.hpp"
#include "core/arch/aarch64/a64_defs.hpp"
#include "core/arch/aarch64/a64_mmu.hpp"
#include "core/arch/aarch64/a64_runtime_helpers.hpp"
#include "core/arch/aarch64/a64_sysregs.hpp"
#include "core/arch/aarch64/a64_trap.hpp"
#include "core/cpu/cpu_state.hpp"
#include "core/mmu/address_space.hpp"
#include "core/mmu/soft_tlb.hpp"
#include "jit/backend/code_cache.hpp"
#include "jit/backend/jit_backend.hpp"
#include "jit/backend/jit_target.hpp"
#include "jit/backend/jit_trampoline.hpp"
#include "jit/frontend/aarch64/a64_translator.hpp"
#include "jit/ir/ir_block.hpp"
#include "jit/ir/ir_interpreter.hpp"
#include "machine/arch/aarch64/aarch64_cpu.hpp"
#include "machine/cpu_context.hpp"
#include "machine/execution_engine.hpp"
#include "tests/a64_asm_gen.hpp"

namespace {

using prism::A64Ec;
using prism::A64Fsc;
using prism::A64HelperTable;
using prism::A64Mmu;
using prism::A64RuntimeEnv;
using prism::A64SysRegBank;
using prism::A64Translator;
using prism::Addr;
using prism::AddressSpace;
using prism::CodeCache;
using prism::CpuState;
using prism::IrBlock;
using prism::IrRuntimeHooks;
using prism::SoftTlb;

namespace a64 = prism::a64;
namespace asm64 = prism::a64_asm;
namespace sys = prism::a64_sysreg;

constexpr Addr kDramBase = 0x4000'0000ULL;
constexpr size_t kDramSize = 0x4'0000U;  // 256 KiB

struct A64DiffEnv {
  AddressSpace bus{kDramBase, kDramSize};
  SoftTlb tlb{};
  A64SysRegBank sysregs{0U};
  A64Mmu mmu{bus, tlb};
  A64HelperTable helpers = prism::MakeDefaultA64Helpers();
  A64RuntimeEnv env{};
  A64Translator translator{helpers};
  CpuState cpu{};

  A64DiffEnv() {
    env.sysregs = &sysregs;
    env.mmu = &mmu;
    env.tlb = &tlb;
    env.bus = &bus;

    prism::A64Pstate(cpu) = a64::kPstateEl1 | a64::kPstateSpSel;
    cpu.machine_ptr = &env;
    cpu.tlb_ptr = tlb.Data();
    mmu.SyncActiveTlb(cpu, sysregs);
  }

  void LoadCode(Addr base, const std::vector<uint32_t>& code) {
    uint8_t* ptr = bus.DramHostPtr(base, code.size() * 4U);
    ASSERT_NE(ptr, nullptr);
    std::memcpy(ptr, code.data(), code.size() * 4U);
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
};

// Runs identical setup + sequence of blocks on IR interpreter vs native host JIT
// and checks full architectural + DRAM bit-exact parity!
void RunAndCompareA64(const std::function<void(A64DiffEnv&)>& setup, Addr start_pc,
                      uint32_t max_blocks = 1U,
                      const std::function<void(const A64DiffEnv&)>& post_check = {}) {
  A64DiffEnv ir_env;
  A64DiffEnv jit_env;
  setup(ir_env);
  setup(jit_env);

  auto tramp_res = prism::GetSharedHostTrampoline();
  ASSERT_TRUE(tramp_res.IsOk()) << tramp_res.GetStatus().Message();
  auto cache_res = CodeCache::Create(2ULL * 1024ULL * 1024ULL);
  ASSERT_TRUE(cache_res.IsOk()) << cache_res.GetStatus().Message();
  auto backend_res =
      prism::CreateHostJitBackend(*tramp_res.Value(), jit_env.helpers.SlowPathHelpers());
  ASSERT_TRUE(backend_res.IsOk()) << backend_res.GetStatus().Message();
  auto& backend = *backend_res.Value();

  Addr ir_pc = start_pc;
  Addr jit_pc = start_pc;

  for (uint32_t step = 0; step < max_blocks; ++step) {
    // 1. Reference IR Interpreter execution.
    ir_env.cpu.pc = ir_pc;
    ir_env.cpu.next_pc = ir_pc;
    ir_env.cpu.trap_pending = false;
    ir_env.cpu.exec_budget = 64;
    IrBlock ir_blk =
        ir_env.translator.TranslateBlock(ir_env.cpu, ir_env.sysregs, ir_env.mmu, ir_pc);
    prism::RunIrBlock(ir_blk, ir_env.cpu, ir_env.Hooks());
    ir_pc = ir_env.cpu.next_pc;

    // 2. Native Host JIT execution.
    jit_env.cpu.pc = jit_pc;
    jit_env.cpu.next_pc = jit_pc;
    jit_env.cpu.trap_pending = false;
    jit_env.cpu.exec_budget = 64;
    IrBlock jit_blk =
        jit_env.translator.TranslateBlock(jit_env.cpu, jit_env.sysregs, jit_env.mmu, jit_pc);
    auto tb_res = backend.Compile(jit_blk, cache_res.Value());
    ASSERT_TRUE(tb_res.IsOk()) << tb_res.GetStatus().Message();
    ASSERT_TRUE(tramp_res.Value()->Enter(jit_env.cpu, tb_res.Value().entry).IsOk());
    jit_pc = jit_env.cpu.next_pc;

    // Assert exact architectural equality after every single block!
    for (size_t r = 0; r < 32U; ++r) {
      EXPECT_EQ(jit_env.cpu.gpr[r], ir_env.cpu.gpr[r])
          << "GPR mismatch at X" << r << " step " << step;
      EXPECT_EQ(jit_env.cpu.vreg_lo[r], ir_env.cpu.vreg_lo[r])
          << "V.lo mismatch at V" << r << " step " << step;
      EXPECT_EQ(jit_env.cpu.vreg_hi[r], ir_env.cpu.vreg_hi[r])
          << "V.hi mismatch at V" << r << " step " << step;
    }
    EXPECT_EQ(prism::A64Pstate(jit_env.cpu), prism::A64Pstate(ir_env.cpu)) << "step " << step;
    EXPECT_EQ(prism::A64Nzcv(jit_env.cpu), prism::A64Nzcv(ir_env.cpu)) << "step " << step;
    EXPECT_EQ(prism::A64Fpcr(jit_env.cpu), prism::A64Fpcr(ir_env.cpu)) << "step " << step;
    EXPECT_EQ(prism::A64Fpsr(jit_env.cpu), prism::A64Fpsr(ir_env.cpu)) << "step " << step;
    EXPECT_EQ(jit_env.cpu.instret, ir_env.cpu.instret) << "step " << step;
    EXPECT_EQ(jit_env.cpu.trap_pending, ir_env.cpu.trap_pending) << "step " << step;
    EXPECT_EQ(jit_env.cpu.reservation_valid, ir_env.cpu.reservation_valid) << "step " << step;
    if (ir_env.cpu.trap_pending) {
      EXPECT_EQ(jit_env.cpu.pending_trap.code, ir_env.cpu.pending_trap.code) << "step " << step;
      EXPECT_EQ(jit_env.cpu.pending_trap.tval, ir_env.cpu.pending_trap.tval) << "step " << step;
      EXPECT_EQ(jit_env.cpu.pc, ir_env.cpu.pc) << "step " << step;
      break;
    }
    EXPECT_EQ(jit_pc, ir_pc) << "step " << step;
  }

  // Verify full DRAM byte-for-byte parity.
  const uint8_t* ir_ram = ir_env.bus.DramHostPtr(kDramBase, kDramSize);
  const uint8_t* jit_ram = jit_env.bus.DramHostPtr(kDramBase, kDramSize);
  ASSERT_NE(ir_ram, nullptr);
  ASSERT_NE(jit_ram, nullptr);
  EXPECT_EQ(std::memcmp(ir_ram, jit_ram, kDramSize), 0);

  if (post_check) {
    post_check(jit_env);
  }
}

TEST(A64IrVsJitDiffTest, IntegerAluBitfieldsNzcvBranchesAndCrc32Parity) {
  constexpr Addr kCode = kDramBase + 0x1000ULL;
  const std::vector<uint32_t> code = {
      asm64::Movz(true, 0, 0xCAFEU, 0U),                       // X0 = 0xCAFE (writable X0!)
      asm64::Movk(true, 0, 0xBABEU, 1U),                       // X0 = 0xBABECAFE
      asm64::Movk(true, 0, 0x1234U, 2U),                       // X0 = 0x1234BABECAFE
      asm64::Movn(true, 1, 0x00FFU, 0U),                       // X1 = ~0xFF
      asm64::AddSubShifted(true, false, true, 2, 0, 1, 0, 0),  // ADDS X2, X0, X1
      asm64::AdcSbc(true, false, true, 3, 2, 0),               // ADCS X3, X2, X0
      asm64::AdcSbc(true, true, true, 4, 3, 1),                // SBCS X4, X3, X1
      asm64::CcmpImm(true, true, 4, 7U, 0b0101U, 0U),          // CCMP X4, #7, #5, EQ
      asm64::CondSel(true, false, true, 5, 0, 1, 1U),          // CSINC X5, X0, X1, NE
      asm64::Bitfield(true, 0U, 6, 0, 8U, 15U),                // SBFX X6, X0, #8, #8
      asm64::Bitfield(true, 1U, 6, 1, 56U, 7U),                // BFI X6, X1, #8, #8
      asm64::Bitfield(true, 2U, 7, 0, 4U, 19U),                // UBFX X7, X0, #4, #16
      asm64::Extr(true, 8, 0, 1, 12U),                         // EXTR X8, X0, X1, #12
      asm64::DataProc2(true, 3U, 9, 0, 7),                     // SDIV X9, X0, X7
      asm64::DataProc2(true, 2U, 10, 0, 31U),                  // UDIV X10, X0, XZR -> 0
      asm64::DataProc1(true, 0U, 11, 0),                       // RBIT X11, X0
      asm64::DataProc1(true, 1U, 12, 0),                       // REV16 X12, X0
      asm64::DataProc1(true, 2U, 13, 0),                       // REV32 X13, X0
      asm64::DataProc1(true, 3U, 14, 0),                       // REV X14, X0
      asm64::DataProc1(true, 4U, 15, 0),                       // CLZ X15, X0
      asm64::DataProc1(true, 5U, 16, 1),                       // CLS X16, X1
      asm64::Madd(true, true, 17, 7, 9, 0),                    // MSUB X17, X7, X9, X0
      asm64::MulHigh(false, 18, 0, 1),                         // SMULH X18, X0, X1
      asm64::MulHigh(true, 19, 0, 1),                          // UMULH X19, X0, X1
      asm64::DataProc2(true, 0x17U, 20, 0, 1),                 // CRC32CX W20, W0, X1
      asm64::BCond(1U, 0x40),                                  // B.NE +0x40
  };

  RunAndCompareA64([&](A64DiffEnv& e) { e.LoadCode(kCode, code); }, kCode, 1U,
                   [&](const A64DiffEnv& e) {
                     EXPECT_EQ(e.cpu.gpr[0], 0x0000'1234'BABE'CAFEULL);
                     EXPECT_EQ(e.cpu.gpr[10], 0ULL);
                     EXPECT_EQ(e.cpu.gpr[15], 19ULL);  // 0x0000'1234... has 19 leading zero bits
                   });
}

TEST(A64IrVsJitDiffTest, LoadStorePairsExclusivesLseAtomicsAndStrictAlignTrapParity) {
  constexpr Addr kCode = kDramBase + 0x2000ULL;
  constexpr Addr kData = kDramBase + 0x8000ULL;

  // 1. Mixed `STP`/`LDP`, `LDRSB W`, `LDXR`/`STXR`, `CAS`, `CASP`, `LDADD`, `SWP`, `DC ZVA`.
  const std::vector<uint32_t> code = {
      asm64::LdrStrPair(2, false, 3, 2, 3, 1, 2),  // STP X2, X3, [X1, #16]!
      asm64::LdrStrPair(2, true, 2, 4, 5, 1, 0),   // LDP X4, X5, [X1]
      asm64::LdrStrUimm(0, 3, 6, 1, 0),            // LDRSB W6, [X1] (zero-ext 32-bit sign!)
      asm64::Ldxr(3, true, 7, 1),                  // LDAXR X7, [X1]
      asm64::Stxr(3, true, 8, 3, 1),               // STLXR W8, X3, [X1]
      asm64::Cas(3, true, true, 3, 2, 1),          // CASAL X3, X2, [X1]
      asm64::Casp(true, true, true, 2, 4, 1),      // CASPAL X2, X3, X4, X5, [X1]
      asm64::LseLdop(3, 0, false, 9, 10, 1),       // LDADD X9, X10, [X1]
      asm64::LseLdop(3, 0, true, 11, 12, 1),       // SWP X11, X12, [X1]
      asm64::Sys(3, 7, 4, 1, 13),                  // DC ZVA, X13
      asm64::B(0),
  };

  RunAndCompareA64(
      [&](A64DiffEnv& e) {
        e.LoadCode(kCode, code);
        e.cpu.gpr[1] = kData;
        e.cpu.gpr[2] = 0x1122'3344'5566'7780ULL;  // Low byte 0x80 -> negative for LDRSB!
        e.cpu.gpr[3] = 0xAABB'CCDD'EEFF'0011ULL;
        e.cpu.gpr[9] = 0x10ULL;
        e.cpu.gpr[11] = 0xDEAD'BEEF'CAFE'BABEULL;
        e.cpu.gpr[13] = kData + 0x100ULL;
        std::memset(e.bus.DramHostPtr(kData + 0x100ULL, 64U), 0x77, 64U);
      },
      kCode, 1U,
      [&](const A64DiffEnv& e) {
        EXPECT_FALSE(e.cpu.trap_pending);
        EXPECT_EQ(e.cpu.gpr[6], 0xFFFF'FF80ULL);  // 32-bit sign-extended, upper 32 bits ZERO!
        EXPECT_EQ(e.cpu.gpr[8], 0ULL);            // STLXR succeeded
        EXPECT_EQ(e.cpu.gpr[12], 0x1122'3344'5566'7790ULL);
        EXPECT_EQ(*e.bus.DramHostPtr(kData + 0x100ULL, 1U), 0U);
      });

  // 2. Intra-page alignment fault parity when `SCTLR_EL1.A == 1`!
  const std::vector<uint32_t> align_code = {
      asm64::Movz(true, 0, 0x1111U),
      asm64::LdrStrUimm(3, 1, 2, 1, 0),  // LDR X2, [X1] on unaligned `kData + 2`!
      asm64::Movz(true, 0, 0x2222U),     // Must NOT execute!
  };
  RunAndCompareA64(
      [&](A64DiffEnv& e) {
        e.LoadCode(kCode + 0x400ULL, align_code);
        ASSERT_TRUE(e.sysregs.Write(sys::kSctlrEl1, e.cpu, a64::kSctlrA).ok);
        e.cpu.gpr[1] = kData + 2ULL;
      },
      kCode + 0x400ULL, 1U,
      [&](const A64DiffEnv& e) {
        EXPECT_TRUE(e.cpu.trap_pending);
        EXPECT_EQ(e.cpu.gpr[0], 0x1111ULL);
        EXPECT_EQ(e.cpu.pending_trap.code >> 26, static_cast<uint64_t>(A64Ec::DATA_ABORT_SAME));
        EXPECT_EQ(e.cpu.pending_trap.code & 0x3FULL, static_cast<uint64_t>(A64Fsc::ALIGNMENT));
      });
}

TEST(A64IrVsJitDiffTest, ScalarFp128BitAsimdNeonAndFpenTrapParity) {
  constexpr Addr kCode = kDramBase + 0x3000ULL;
  constexpr Addr kData = kDramBase + 0x9000ULL;

  // 1. Enabled `CPACR_EL1.FPEN = 0b11`: scalar FP + 128-bit ASIMD/NEON + Q-reg load/store.
  const std::vector<uint32_t> fp_simd_code = {
      0x1E62'0000U,  // SCVTF D0, W0 (`0 0 0 11110 01 1 00 010 000000 00000 00000`)
      0x1E62'0021U,  // SCVTF D1, W1
      0x1E61'2802U,  // FADD D2, D0, D1 (`000 11110 01 1 00001 0010 10 00000 00010`)
      0x1F41'0803U,  // FMADD D3, D0, D1, D2 (`000 11111 01 0 00001 0 00010 00000 00011`)
      0x1E61'2000U,  // FCMP D0, D1 (`000 11110 01 1 00001 00 1000 00000 00000`)
      0x1E61'BC04U,  // FCSEL D4, D0, D1, LT (`cond=1011`, `bits[11:10]=11`)
      0x1E78'0062U,  // FCVTZS W2, D3 (`0 0 0 11110 01 1 11 000 000000 00011 00010`)
      0x4E04'0C05U,  // DUP V5.4S, W0
      0x4E04'0C26U,  // DUP V6.4S, W1
      0x4EA6'84A7U,  // ADD V7.4S, V5.4S, V6.4S
      0x4EB1'B8E8U,  // ADDV S8, V7.4S
      asm64::LdrStrUimm(0, 2, 7, 10, 0, /*is_fp=*/true),  // STR Q7, [X10]
      asm64::LdrStrUimm(0, 3, 9, 10, 0, /*is_fp=*/true),  // LDR Q9, [X10]
      asm64::B(0),
  };

  RunAndCompareA64(
      [&](A64DiffEnv& e) {
        e.LoadCode(kCode, fp_simd_code);
        ASSERT_TRUE(e.sysregs.Write(sys::kCpacrEl1, e.cpu, a64::kCpacrFpenMask).ok);
        e.cpu.gpr[0] = 3ULL;
        e.cpu.gpr[1] = 5ULL;
        e.cpu.gpr[10] = kData;
      },
      kCode, 1U,
      [&](const A64DiffEnv& e) {
        EXPECT_FALSE(e.cpu.trap_pending);
        EXPECT_EQ(e.cpu.vreg_lo[2], std::bit_cast<uint64_t>(8.0));
        EXPECT_EQ(e.cpu.vreg_lo[3], std::bit_cast<uint64_t>(23.0));  // 3 * 5 + 8 = 23.0
        EXPECT_EQ(e.cpu.vreg_lo[4], std::bit_cast<uint64_t>(3.0));   // D0 < D1 -> selected D0
        EXPECT_EQ(e.cpu.gpr[2], 23ULL);
        EXPECT_EQ(e.cpu.vreg_lo[8], 32ULL);                          // 4 * (3 + 5) = 32
        EXPECT_EQ(e.cpu.vreg_lo[9], 0x0000'0008'0000'0008ULL);
        EXPECT_EQ(e.cpu.vreg_hi[9], 0x0000'0008'0000'0008ULL);
      });

  // 2. Disabled `CPACR_EL1.FPEN = 0`: trap parity (`EC = FP_ASIMD_ACCESS`).
  RunAndCompareA64(
      [&](A64DiffEnv& e) {
        e.LoadCode(kCode + 0x400ULL, fp_simd_code);
        ASSERT_TRUE(e.sysregs.Write(sys::kCpacrEl1, e.cpu, 0ULL).ok);
      },
      kCode + 0x400ULL, 1U,
      [&](const A64DiffEnv& e) {
        EXPECT_TRUE(e.cpu.trap_pending);
        EXPECT_EQ(e.cpu.pending_trap.code >> 26, static_cast<uint64_t>(A64Ec::FP_ASIMD_ACCESS));
      });
}

TEST(A64IrVsJitDiffTest, MultiBlockLoopWithBranchesAndStackCallsParity) {
  constexpr Addr kCode = kDramBase + 0x4000ULL;
  constexpr Addr kStack = kDramBase + 0x2'0000ULL;

  // Small AArch64 Fibonacci loop (`fib(10) = 55`) with a `BL`/`RET` helper frame:
  //   0x00: MOVZ X0, #0        (a = 0)
  //   0x04: MOVZ X1, #1        (b = 1)
  //   0x08: MOVZ X2, #10       (n = 10)
  //   0x0C: CBZ  X2, +0x18     (if n == 0 -> done at 0x24)
  //   0x10: BL   +0x18         (call step at 0x28)
  //   0x14: SUBS X2, X2, #1
  //   0x18: B.NE -0x0C         (loop to 0x0C)
  //   0x1C: B    +0x08         (done at 0x24)
  //   0x20: NOP
  //   0x24: B    +0x00         (halt self-loop)
  //   0x28: STP  X29, X30, [SP, #-16]!
  //   0x2C: ADD  X3, X0, X1
  //   0x30: ADD  X0, X1, #0
  //   0x34: ADD  X1, X3, #0
  //   0x38: LDP  X29, X30, [SP], #16
  //   0x3C: RET
  const std::vector<uint32_t> code = {
      asm64::Movz(true, 0, 0U),
      asm64::Movz(true, 1, 1U),
      asm64::Movz(true, 2, 10U),
      asm64::Cbz(true, false, 2, 0x18),
      asm64::Bl(0x18),
      asm64::SubsImm(true, 2, 2, 1U),
      asm64::BCond(1U, -0x0C),
      asm64::B(0x08),
      asm64::Nop(),
      asm64::B(0),
      asm64::LdrStrPair(2, false, 3, 29, 30, 31, -2),
      asm64::AddSubShifted(true, false, false, 3, 0, 1),
      asm64::AddImm(true, 0, 1, 0U),
      asm64::AddImm(true, 1, 3, 0U),
      asm64::LdrStrPair(2, true, 1, 29, 30, 31, 2),
      asm64::Ret(),
  };

  RunAndCompareA64(
      [&](A64DiffEnv& e) {
        e.LoadCode(kCode, code);
        e.cpu.gpr[31] = kStack;
      },
      kCode, /*max_blocks=*/45U,
      [&](const A64DiffEnv& e) {
        EXPECT_FALSE(e.cpu.trap_pending);
        EXPECT_EQ(e.cpu.gpr[0], 55ULL);
        EXPECT_EQ(e.cpu.gpr[1], 89ULL);
        EXPECT_EQ(e.cpu.gpr[31], kStack);
      });
}

TEST(A64IrVsJitDiffTest, GuestDebugSoftStepExecBpAndWatchpointParity) {
  constexpr Addr kEntry = kDramBase + 0x1000ULL;
  constexpr Addr kVectors = kDramBase + 0x2000ULL;
  constexpr Addr kEl0 = kDramBase + 0x3000ULL;
  constexpr Addr kWatch = kDramBase + 0x1'0000ULL;
  constexpr Addr kLog = kDramBase + 0x1'4000ULL;

  auto emit_imm64 = [](std::vector<uint32_t>& out, uint8_t rd, uint64_t val) {
    out.push_back(asm64::Movz(true, rd, static_cast<uint16_t>(val & 0xFFFFU), 0U));
    for (uint8_t hw = 1U; hw < 4U; ++hw) {
      const uint16_t chunk = static_cast<uint16_t>((val >> (hw * 16U)) & 0xFFFFU);
      if (chunk != 0U) {
        out.push_back(asm64::Movk(true, rd, chunk, hw));
      }
    }
  };

  // EL1 boot: enable `SCTLR_EL1.DZE`, arm `DBGBVR0 = kEl0 + 8` (EL0 exec BP),
  // `DBGWVR0 = kWatch` (`LSC = 10` store-only, `PAC = EL0`, `BAS = 0xFF`),
  // `MDSCR_EL1 = MDE | SS`, and `ERET` to `kEl0` with `SPSR = EL0t | SS`.
  std::vector<uint32_t> el1_boot;
  emit_imm64(el1_boot, 1, kVectors);
  el1_boot.push_back(asm64::Msr(sys::kVbarEl1, 1));
  emit_imm64(el1_boot, 1, a64::kSctlrDze | a64::kSctlrSpan);
  el1_boot.push_back(asm64::Msr(sys::kSctlrEl1, 1));
  emit_imm64(el1_boot, 1, kEl0 + 8ULL);
  el1_boot.push_back(asm64::Msr(sys::DbgBvrEl1(0U), 1));
  emit_imm64(el1_boot, 1, 1ULL | (2ULL << 1) | (0xFULL << 5));
  el1_boot.push_back(asm64::Msr(sys::DbgBcrEl1(0U), 1));
  emit_imm64(el1_boot, 1, kWatch);
  el1_boot.push_back(asm64::Msr(sys::DbgWvrEl1(0U), 1));
  emit_imm64(el1_boot, 1, 1ULL | (2ULL << 1) | (2ULL << 3) | (0xFFULL << 5));
  el1_boot.push_back(asm64::Msr(sys::DbgWcrEl1(0U), 1));
  emit_imm64(el1_boot, 1, prism::kA64MdscrMde | prism::kA64MdscrSs);
  el1_boot.push_back(asm64::Msr(sys::kMdscrEl1, 1));
  emit_imm64(el1_boot, 20, kWatch);
  emit_imm64(el1_boot, 21, 0xCAFE'BABE'1122'3344ULL);
  emit_imm64(el1_boot, 1, kEl0);
  el1_boot.push_back(asm64::Msr(sys::kElrEl1, 1));
  emit_imm64(el1_boot, 1, a64::kPstateEl0 | a64::kPstateSs);
  el1_boot.push_back(asm64::Msr(sys::kSpsrEl1, 1));
  el1_boot.push_back(asm64::Eret());

  // EL0 workload exercising SoftStep -> SVC (clearing SPSR.SS) -> Exec BP ->
  // Data Watchpoint (`STR`, `LDADD`, `DC ZVA`) -> clean PSCI halt via `SVC #0xAA`.
  const std::vector<uint32_t> el0_code = {
      asm64::AddImm(true, 10, 10, 7U),     // +0x00: retires -> SOFT_STEP_LOWER at +0x04
      asm64::Svc(0x11U),                   // +0x04: SVC clears SPSR.SS -> immediate SS at +0x08
      asm64::AddImm(true, 10, 10, 13U),    // +0x08: DBGBVR0 exec BP target
      asm64::LdrStrUimm(3, 0, 21, 20, 0),  // +0x0C: DBGWVR0 store WP
      asm64::LseLdop(3, 0, false, 21, 22, 20),  // +0x10: LSE LDADD store WP
      asm64::Sys(3, 7, 4, 1, 20),               // +0x14: DC ZVA store WP (`WnR=1, CM=0`)
      asm64::Svc(0xAAU),                        // +0x18: done
  };

  // EL1 sync handler (`kVectors + 0x400`): logs `{ESR, ELR, FAR, SPSR}` to `kLog`
  // and steps through every trap deterministically until `SVC #0xAA` halts.
  std::vector<uint32_t> el1_sync;
  emit_imm64(el1_sync, 14, kLog);
  el1_sync.push_back(asm64::LdrStrUimm(3, 1, 15, 14, 0));  // count
  el1_sync.push_back(asm64::AddImm(true, 16, 15, 1U));
  el1_sync.push_back(asm64::LdrStrUimm(3, 0, 16, 14, 0));
  el1_sync.push_back(asm64::AddSubShifted(true, false, false, 14, 14, 15, 0, 5));  // +count*32
  el1_sync.push_back(asm64::Mrs(17, sys::kEsrEl1));
  el1_sync.push_back(asm64::LdrStrUimm(3, 0, 17, 14, 1));
  el1_sync.push_back(asm64::Mrs(18, sys::kElrEl1));
  el1_sync.push_back(asm64::LdrStrUimm(3, 0, 18, 14, 2));
  el1_sync.push_back(asm64::Mrs(19, sys::kFarEl1));
  el1_sync.push_back(asm64::LdrStrUimm(3, 0, 19, 14, 3));
  el1_sync.push_back(asm64::Mrs(23, sys::kSpsrEl1));
  el1_sync.push_back(asm64::LdrStrUimm(3, 0, 23, 14, 4));

  // Switch on `count` (1..7):
  //   1 (SS at +4): re-arm `SPSR.SS = 1`, ERET
  //   2 (SVC #0x11 at +8): ERET with cleared `SPSR.SS = 0` -> immediate SS at +8 (beats BP0!)
  //   3 (SS at +8): disable `MDSCR.SS` (keep `MDE`), ERET -> BP0 fires at +8!
  //   4 (BP0 at +8): disarm `DBGBCR0`, ERET -> +8 retires, +0x0C hits WP0!
  //   5 (WP0 on STR at +0x0C): skip `ELR += 4`, ERET -> +0x10 LSE hits WP0!
  //   6 (WP0 on LDADD at +0x10): skip `ELR += 4`, ERET -> +0x14 DC ZVA hits WP0!
  //   7 (WP0 on DC ZVA at +0x14): skip `ELR += 4`, ERET -> +0x18 SVC #0xAA halts!
  auto emit_step = [&](uint16_t step_num, const std::function<void()>& body) {
    el1_sync.push_back(asm64::SubsImm(true, 31, 16, step_num));
    const size_t br = el1_sync.size();
    el1_sync.push_back(asm64::Nop());
    body();
    el1_sync.push_back(asm64::Eret());
    const size_t next = el1_sync.size();
    el1_sync[br] = asm64::BCond(1U, static_cast<int32_t>((next - br) * 4U));
  };

  emit_step(1U, [&]() {
    emit_imm64(el1_sync, 1, a64::kPstateEl0 | a64::kPstateSs);
    el1_sync.push_back(asm64::Msr(sys::kSpsrEl1, 1));
  });
  emit_step(2U, [&]() {});  // Preserve cleared `SPSR.SS = 0` from SVC!
  emit_step(3U, [&]() {
    emit_imm64(el1_sync, 1, prism::kA64MdscrMde);
    el1_sync.push_back(asm64::Msr(sys::kMdscrEl1, 1));
  });
  emit_step(4U, [&]() { el1_sync.push_back(asm64::Msr(sys::DbgBcrEl1(0U), 31)); });
  for (uint16_t s : {uint16_t{5U}, uint16_t{6U}, uint16_t{7U}}) {
    emit_step(s, [&]() {
      el1_sync.push_back(asm64::AddImm(true, 18, 18, 4U));
      el1_sync.push_back(asm64::Msr(sys::kElrEl1, 18));
    });
  }
  emit_imm64(el1_sync, 0, 0x8400'0008ULL);
  el1_sync.push_back(asm64::Hvc(0U));
  el1_sync.push_back(asm64::B(0));

  struct EngineState {
    AddressSpace bus{kDramBase, kDramSize};
    prism::CpuContext ctx{0U};
    prism::Aarch64Cpu* raw = nullptr;
    bool halted = false;
  };

  auto run_engine = [&](bool use_jit, EngineState& st) {
    auto copy_code = [&](Addr addr, const std::vector<uint32_t>& words) {
      uint8_t* ptr = st.bus.DramHostPtr(addr, words.size() * 4U);
      ASSERT_NE(ptr, nullptr);
      std::memcpy(ptr, words.data(), words.size() * 4U);
    };
    copy_code(kEntry, el1_boot);
    copy_code(kVectors + 0x400ULL, el1_sync);
    copy_code(kEl0, el0_code);
    ASSERT_TRUE(st.bus.WritePhys(kWatch, 8U, 0x9999'8888'7777'6666ULL));

    std::atomic<bool> stop{false};
    auto cpu = std::make_unique<prism::Aarch64Cpu>(
        st.bus, st.ctx.tlb, 0U, nullptr, false, nullptr, nullptr,
        [&](CpuState& c, uint32_t imm16, bool is_smc) -> bool {
          if (!is_smc && imm16 == 0U && c.gpr[0] == 0x8400'0008ULL) {
            st.halted = true;
            stop.store(true, std::memory_order_release);
            return true;
          }
          return false;
        });
    st.raw = cpu.get();
    st.ctx.arch = std::move(cpu);

    prism::ExecutionOptions opts{};
    if (use_jit) {
      prism::ExecutionCallbacks cbs{};
      cbs.should_stop = [&]() { return stop.load(std::memory_order_acquire); };
      cbs.safepoint_requested = []() { return false; };
      cbs.drain_pending_smc = [](prism::CpuContext&) {};
      cbs.mark_code_page = [&](prism::CpuContext&, Addr pa) { st.bus.MarkCodePage(pa, 0U); };
      cbs.clear_all_code_pages = [&](prism::CpuContext&) { st.bus.ClearAllCodePages(0U); };
      cbs.request_shared_flush = [](prism::CpuContext&) {};
      auto eng = prism::CreateJitExecutionEngine(st.ctx, st.bus, opts, std::move(cbs));
      ASSERT_TRUE(eng.IsOk()) << eng.GetStatus().Message();
      st.ctx.engine = std::move(eng.Value());
    } else {
      st.ctx.engine = prism::CreateIrInterpExecutionEngine(opts);
    }

    prism::CpuRuntimeHooks hooks{};
    hooks.bus = &st.bus;
    hooks.stop_requested = &stop;
    hooks.on_flush_vaddr_cache = [&]() { st.ctx.engine->FlushVaddr(st.ctx); };
    hooks.on_flush_non_global_vaddr = [&]() { st.ctx.engine->FlushNonGlobalVaddr(st.ctx); };
    hooks.on_flush_low_half_vaddr = [&]() { st.ctx.engine->FlushLowHalfNonGlobalVaddr(st.ctx); };
    hooks.on_flush_spec_vaddr = [&](bool u, bool f) {
      st.ctx.engine->FlushSpecVaddr(st.ctx, u, f);
    };
    hooks.on_flush_vaddr_page = [&](uint64_t va, uint8_t inv_page_shift, bool a) {
      st.ctx.engine->FlushVaddrPage(st.ctx, va, inv_page_shift, a);
    };
    hooks.on_priv_change = [&](uint8_t bank) { st.ctx.engine->SyncPriv(st.ctx, bank); };
    st.ctx.arch->BindRuntimeHooks(st.ctx, hooks);

    prism::CpuBootParams boot{};
    boot.entry_pc = kEntry;
    st.ctx.arch->ResetToBoot(st.ctx, boot, false);

    for (int s = 0; s < 256 && !stop.load(std::memory_order_acquire); ++s) {
      auto res = st.ctx.engine->RunSlice(st.ctx, 1000U, nullptr);
      ASSERT_TRUE(res.IsOk()) << res.GetStatus().Message();
    }
  };

  EngineState ir_st;
  EngineState jit_st;
  run_engine(/*use_jit=*/false, ir_st);
  run_engine(/*use_jit=*/true, jit_st);

  ASSERT_TRUE(ir_st.halted);
  ASSERT_TRUE(jit_st.halted);

  // Assert bit-for-bit parity of CPU registers, sysregs, and entire DRAM!
  for (size_t r = 0U; r < 32U; ++r) {
    EXPECT_EQ(jit_st.ctx.cpu.gpr[r], ir_st.ctx.cpu.gpr[r]) << "GPR X" << r;
  }
  EXPECT_EQ(prism::A64Pstate(jit_st.ctx.cpu), prism::A64Pstate(ir_st.ctx.cpu));
  EXPECT_EQ(prism::A64Nzcv(jit_st.ctx.cpu), prism::A64Nzcv(ir_st.ctx.cpu));
  EXPECT_EQ(jit_st.ctx.cpu.instret, ir_st.ctx.cpu.instret);
  EXPECT_EQ(jit_st.raw->SysRegs().EsrEl1(), ir_st.raw->SysRegs().EsrEl1());
  EXPECT_EQ(jit_st.raw->SysRegs().FarEl1(), ir_st.raw->SysRegs().FarEl1());
  EXPECT_EQ(jit_st.raw->SysRegs().ElrEl1(), ir_st.raw->SysRegs().ElrEl1());
  EXPECT_EQ(jit_st.raw->SysRegs().SpsrEl1(), ir_st.raw->SysRegs().SpsrEl1());

  const uint8_t* ir_ram = ir_st.bus.DramHostPtr(kDramBase, kDramSize);
  const uint8_t* jit_ram = jit_st.bus.DramHostPtr(kDramBase, kDramSize);
  ASSERT_NE(ir_ram, nullptr);
  ASSERT_NE(jit_ram, nullptr);
  EXPECT_EQ(std::memcmp(ir_ram, jit_ram, kDramSize), 0);

  // Spot-check expected architectural outcomes (8 logged traps + unmutated watched memory).
  uint64_t trap_count = 0ULL;
  ASSERT_TRUE(jit_st.bus.ReadPhys(kLog, 8U, trap_count));
  EXPECT_EQ(trap_count, 8ULL);
  EXPECT_EQ(jit_st.ctx.cpu.gpr[10], 20ULL);  // `7 + 13` from the two EL0 `ADD`s.
  uint64_t watch_val = 0ULL;
  ASSERT_TRUE(jit_st.bus.ReadPhys(kWatch, 8U, watch_val));
  EXPECT_EQ(watch_val, 0x9999'8888'7777'6666ULL);
}

}  // namespace
