#pragma once

// =============================================================================
// tests/unit/x86_frontend_test_helpers.hpp — Shared x86_64 Frontend Test Harness
// =============================================================================

#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <string>
#include <vector>

#include "common/x86_asm.hpp"
#include "core/arch/x86_64/x86_defs.hpp"
#include "core/arch/x86_64/x86_flags.hpp"
#include "core/arch/x86_64/x86_mmu.hpp"
#include "core/arch/x86_64/x86_runtime_helpers.hpp"
#include "core/arch/x86_64/x86_sysregs.hpp"
#include "core/cpu/cpu_state.hpp"
#include "core/mmu/address_space.hpp"
#include "core/mmu/soft_tlb.hpp"
#include "jit/frontend/x86_64/x86_decoder.hpp"
#include "jit/frontend/x86_64/x86_translator.hpp"
#include "jit/ir/ir_interpreter.hpp"
#include "jit/ir/ir_verifier.hpp"

namespace prism::test {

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

inline X86DecodedInsn Decode(std::initializer_list<uint8_t> bytes,
                             X86ExecMode mode = X86ExecMode::LONG_64) {
  std::vector<uint8_t> buf(bytes);
  return DecodeX86Insn(buf.data(), buf.size(), mode);
}

inline X86DecodedInsn DecodeVec(const std::vector<uint8_t>& bytes,
                                X86ExecMode mode = X86ExecMode::LONG_64) {
  return DecodeX86Insn(bytes.data(), bytes.size(), mode);
}

inline constexpr prism::Addr kX86DramBase = 0x0ULL;
inline constexpr size_t kX86DramSize = 0x20'0000U;  // 2 MiB
inline constexpr prism::Addr kX86CodeBase = 0x1000ULL;
inline constexpr prism::Addr kX86DataBase = 0x10000ULL;
inline constexpr prism::Addr kX86StackTop = 0x20000ULL;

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
                                            prism::MemWidth w, uint8_t mem_flags, prism::Addr pc,
                                            uint16_t insns, uint64_t& val_out) {
      val_out = fn(&c, vaddr, prism::PackMemArg(w, insns, mem_flags), pc, 0ULL);
      return !c.trap_pending && !c.debug_exit_pending;
    };
    h.guest_store = [fn = helpers.store_slow](prism::CpuState& c, prism::Addr vaddr, uint64_t val,
                                              prism::MemWidth w, uint8_t mem_flags, prism::Addr pc,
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

}  // namespace prism::test
