// =============================================================================
// tests/diff/test_x86_ir_vs_jit.cpp — x86_64 IR Interpreter vs Native JIT Diff
// =============================================================================
//
// Drives identical initial guest state and Long Mode x86_64 instruction sequences
// end-to-end through `X86Cpu`, `CreateIrInterpExecutionEngine`, and
// `CreateJitExecutionEngine`, asserting bit-exact parity across:
//   - All 16 GPRs (`RAX..R15`) and `RIP` (`cpu.pc`)
//   - Materialized `RFLAGS` (`prism::MaterializeRflags(cpu)`)
//   - `FS_BASE`, `GS_BASE`, `IA32_KERNEL_GS_BASE`, `CR2`, and `CPL`
//   - `instret`, `trap_pending`, `pending_trap.{is_interrupt, code, tval}`
//   - Halt / triple-fault flags
//   - Entire guest DRAM byte buffer
//   - Deterministic Port I/O access log (`IN` / `OUT`)
//
// Coverage groups:
//   1. `IntegerAluPartialRegsAndHighByteRexParity`
//   2. `ShiftsRotatesIncDecAdcSbbMulDivParity`
//   3. `BitmanipAndLockAtomicsParity`
//   4. `ControlFlowAll16CondsLoopsAndRepStringsParity`
//   5. `SystemTrapsSmapFsGsAndPortIoParity`
//
// Each test also runs explicit architectural post-checks so a matching bug in
// both engines cannot pass silently.
// =============================================================================

#include <gtest/gtest.h>

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <memory>
#include <vector>

#include "common/x86_asm.hpp"
#include "core/arch/x86_64/x86_defs.hpp"
#include "core/arch/x86_64/x86_flags.hpp"
#include "core/io_port_device.hpp"
#include "core/mmu/address_space.hpp"
#include "core/mmu/io_port_space.hpp"
#include "core/types.hpp"
#include "machine/arch/x86_64/x86_cpu.hpp"
#include "machine/cpu_context.hpp"
#include "machine/execution_engine.hpp"

namespace {

using prism::Addr;
using prism::AddressSpace;
using prism::CpuBootParams;
using prism::CpuContext;
using prism::CpuRuntimeHooks;
using prism::ExecutionCallbacks;
using prism::ExecutionOptions;
using prism::IoPortDevice;
using prism::IoPortSpace;
using prism::X86Cpu;
using prism::X86Gpr;
using prism::test_asm::X86Asm;

constexpr Addr kDramBase = 0x0ULL;
constexpr size_t kDramSize = 4ULL * 1024ULL * 1024ULL;  // 4 MiB
constexpr Addr kCodeBase = 0x1000ULL;
constexpr Addr kDataBase = 0x8000ULL;
constexpr Addr kStackTop = 0x7F00ULL;
constexpr uint64_t kSentinel = 0xDEAD'BEEF'CAFE'BABEULL;

// Condition-code numbers matching Intel SDM Vol. 2 Appendix B (`tttn`).
enum X86Cc : uint8_t {
  CC_O = 0,
  CC_NO = 1,
  CC_B = 2,
  CC_AE = 3,
  CC_E = 4,
  CC_NE = 5,
  CC_BE = 6,
  CC_A = 7,
  CC_S = 8,
  CC_NS = 9,
  CC_P = 10,
  CC_NP = 11,
  CC_L = 12,
  CC_GE = 13,
  CC_LE = 14,
  CC_G = 15,
};

// -----------------------------------------------------------------------------
// Deterministic Port I/O recorder
// -----------------------------------------------------------------------------

struct IoLogEntry {
  bool is_write = false;
  uint16_t port = 0U;
  uint8_t size = 0U;
  uint32_t value = 0U;

  bool operator==(const IoLogEntry&) const noexcept = default;
};

class RecordingIoPortDevice final : public IoPortDevice {
 public:
  explicit RecordingIoPortDevice(uint16_t base_port) : base_port_(base_port) {}

  uint32_t ReadPort(uint16_t offset, uint8_t size) override {
    const uint16_t port = static_cast<uint16_t>(base_port_ + offset);
    const uint32_t mask = (size >= 4U) ? 0xFFFF'FFFFU : ((uint32_t{1} << (size * 8U)) - 1U);
    const uint32_t raw = 0xA55A'3C96U ^ (static_cast<uint32_t>(port) << 4) ^
                         (static_cast<uint32_t>(size) << 1) ^ static_cast<uint32_t>(read_seq_++);
    const uint32_t val = raw & mask;
    log_.push_back(IoLogEntry{false, port, size, val});
    return val;
  }

  void WritePort(uint16_t offset, uint8_t size, uint32_t value) override {
    const uint16_t port = static_cast<uint16_t>(base_port_ + offset);
    const uint32_t mask = (size >= 4U) ? 0xFFFF'FFFFU : ((uint32_t{1} << (size * 8U)) - 1U);
    log_.push_back(IoLogEntry{true, port, size, value & mask});
  }

  void Reset() override {
    read_seq_ = 0U;
    log_.clear();
  }

  const std::vector<IoLogEntry>& Log() const noexcept { return log_; }

 private:
  uint16_t base_port_ = 0U;
  size_t read_seq_ = 0U;
  std::vector<IoLogEntry> log_;
};

// -----------------------------------------------------------------------------
// End-to-end `X86Cpu` differential harness (`ir-interp` vs native JIT)
// -----------------------------------------------------------------------------

struct X86DiffEnv {
  AddressSpace bus{kDramBase, kDramSize};
  IoPortSpace io_ports;
  RecordingIoPortDevice io_80{0x80U};
  RecordingIoPortDevice io_com1{0x3F8U};
  CpuContext ctx{0U};
  X86Cpu* x86 = nullptr;
  std::atomic<bool> stop{false};

  explicit X86DiffEnv(bool use_jit) {
    EXPECT_TRUE(io_ports.RegisterPortRange(0x80U, 8U, &io_80).IsOk());
    EXPECT_TRUE(io_ports.RegisterPortRange(0x3F8U, 8U, &io_com1).IsOk());

    auto smc_cb = [this](uint64_t paddr) {
      if (ctx.engine != nullptr) {
        ctx.engine->InvalidatePhysPage(ctx, paddr & ~prism::kPageMask);
      }
    };

    auto cpu = std::make_unique<X86Cpu>(bus, ctx.tlb, /*cpu_id=*/0U, &io_ports, smc_cb);
    x86 = cpu.get();
    ctx.arch = std::move(cpu);

    ExecutionOptions opts{};
    if (use_jit) {
      ExecutionCallbacks cbs{};
      cbs.should_stop = [this]() { return stop.load(std::memory_order_acquire); };
      cbs.safepoint_requested = []() { return false; };
      cbs.drain_pending_smc = [](CpuContext&) {};
      cbs.mark_code_page = [this](CpuContext& c, Addr paddr) {
        const uint32_t self_bit = uint32_t{1} << c.cpu_id;
        if ((bus.CodePageHartMask(paddr) & self_bit) != 0U) {
          return;
        }
        (void)bus.MarkCodePage(paddr, c.cpu_id);
        c.tlb.InvalidateAllWriteTags();
      };
      cbs.clear_all_code_pages = [this](CpuContext& c) { bus.ClearAllCodePages(c.cpu_id); };
      cbs.request_shared_flush = [](CpuContext&) {};
      auto eng_res = prism::CreateJitExecutionEngine(ctx, bus, opts, std::move(cbs));
      EXPECT_TRUE(eng_res.IsOk()) << eng_res.GetStatus().Message();
      ctx.engine = std::move(eng_res.Value());
    } else {
      ctx.engine = prism::CreateIrInterpExecutionEngine(opts);
    }

    CpuRuntimeHooks hooks{};
    hooks.bus = &bus;
    hooks.stop_requested = &stop;
    hooks.on_flush_vaddr_cache = [this]() { ctx.engine->FlushVaddr(ctx); };
    hooks.on_flush_non_global_vaddr = [this]() { ctx.engine->FlushNonGlobalVaddr(ctx); };
    hooks.on_flush_spec_vaddr = [this](bool user_only, bool fp_only) {
      ctx.engine->FlushSpecVaddr(ctx, user_only, fp_only);
    };
    hooks.on_flush_vaddr_page = [this](uint64_t va, bool wide, bool asid) {
      ctx.engine->FlushVaddrPage(ctx, va, wide, asid);
    };
    hooks.on_priv_change = [this](uint8_t bank) { ctx.engine->SyncPriv(ctx, bank); };
    hooks.on_code_page_write = smc_cb;
    ctx.arch->BindRuntimeHooks(ctx, hooks);
  }

  void Boot(Addr entry_pc, Addr cr3 = 0ULL, Addr gdt_base = 0ULL) {
    CpuBootParams boot{};
    boot.entry_pc = entry_pc;
    boot.arch_boot_args[1] = cr3;
    boot.arch_boot_args[2] = gdt_base;
    ctx.ResetToBoot(boot, /*is_warm_reboot=*/false);
    ctx.cpu.gpr[static_cast<size_t>(X86Gpr::RSP)] = kStackTop;
  }

  void SetGpr(X86Gpr reg, uint64_t val) { ctx.cpu.gpr[static_cast<size_t>(reg)] = val; }
  uint64_t Gpr(X86Gpr reg) const { return ctx.cpu.gpr[static_cast<size_t>(reg)]; }

  void WriteBytes(Addr paddr, const std::vector<uint8_t>& bytes) {
    uint8_t* dst = bus.DramHostPtr(paddr, bytes.size());
    ASSERT_NE(dst, nullptr);
    std::memcpy(dst, bytes.data(), bytes.size());
  }

  void WriteU64(Addr paddr, uint64_t val) { ASSERT_TRUE(bus.WritePhys(paddr, 8U, val)); }

  uint64_t ReadU64(Addr paddr) const {
    uint64_t val = 0ULL;
    const uint8_t* src = bus.DramHostPtr(paddr, 8U);
    if (src != nullptr) {
      std::memcpy(&val, src, 8U);
    }
    return val;
  }

  uint8_t ReadU8(Addr paddr) const {
    const uint8_t* src = bus.DramHostPtr(paddr, 1U);
    return (src != nullptr) ? *src : 0U;
  }

  void RunUntilHlt(int max_slices = 2048, uint64_t slice_budget = 4096U) {
    for (int slice = 0; slice < max_slices && !x86->IsWfiRequested(); ++slice) {
      auto res = ctx.engine->RunSlice(ctx, slice_budget, /*breakpoints=*/nullptr);
      ASSERT_TRUE(res.IsOk()) << res.GetStatus().Message();
    }
  }
};

// Runs identical guest setup on both `ir-interp` and native JIT, then asserts
// bit-exact equality on full architectural state, DRAM bytes, and Port I/O logs.
// Note: `IrInterpExecutionEngine::RunSlice` executes one TB per call, whereas
// `JitExecutionEngine::RunSlice` executes up to `slice_budget` instructions, so
// `max_slices` must exceed the number of TBs in multi-branch tests.
void CompareX86(const std::function<void(X86DiffEnv&)>& setup,
                const std::function<void(const X86DiffEnv&)>& post_check = {},
                int max_slices = 2048, uint64_t slice_budget = 4096U) {
  X86DiffEnv ir(/*use_jit=*/false);
  X86DiffEnv jit(/*use_jit=*/true);
  setup(ir);
  setup(jit);

  ir.RunUntilHlt(max_slices, slice_budget);
  jit.RunUntilHlt(max_slices, slice_budget);

  EXPECT_EQ(jit.x86->IsWfiRequested(), ir.x86->IsWfiRequested());
  EXPECT_EQ(jit.x86->IsTripleFaulted(), ir.x86->IsTripleFaulted());
  EXPECT_FALSE(ir.x86->IsTripleFaulted()) << "ir-interp triple-faulted";
  EXPECT_FALSE(jit.x86->IsTripleFaulted()) << "JIT triple-faulted";
  ASSERT_TRUE(ir.x86->IsWfiRequested()) << "ir-interp did not reach HLT";
  ASSERT_TRUE(jit.x86->IsWfiRequested()) << "JIT did not reach HLT";

  for (size_t r = 0U; r < 16U; ++r) {
    EXPECT_EQ(jit.ctx.cpu.gpr[r], ir.ctx.cpu.gpr[r]) << "GPR mismatch at reg " << r;
  }
  EXPECT_EQ(jit.ctx.cpu.pc, ir.ctx.cpu.pc) << "RIP mismatch";

  const uint64_t ir_flags = prism::MaterializeRflags(ir.ctx.cpu);
  const uint64_t jit_flags = prism::MaterializeRflags(jit.ctx.cpu);
  EXPECT_EQ(jit_flags, ir_flags) << "RFLAGS mismatch";

  EXPECT_EQ(prism::X86FsBase(jit.ctx.cpu), prism::X86FsBase(ir.ctx.cpu)) << "FS_BASE mismatch";
  EXPECT_EQ(prism::X86GsBase(jit.ctx.cpu), prism::X86GsBase(ir.ctx.cpu)) << "GS_BASE mismatch";
  EXPECT_EQ(jit.x86->SysRegs().KernelGsBase(), ir.x86->SysRegs().KernelGsBase())
      << "KERNEL_GS_BASE mismatch";
  EXPECT_EQ(jit.x86->SysRegs().Cr2(), ir.x86->SysRegs().Cr2()) << "CR2 mismatch";
  EXPECT_EQ(jit.x86->SysRegs().Cpl(), ir.x86->SysRegs().Cpl()) << "CPL mismatch";
  EXPECT_EQ(jit.ctx.cpu.instret, ir.ctx.cpu.instret) << "instret mismatch";
  EXPECT_EQ(jit.ctx.cpu.trap_pending, ir.ctx.cpu.trap_pending) << "trap_pending mismatch";
  EXPECT_EQ(jit.ctx.cpu.pending_trap.is_interrupt, ir.ctx.cpu.pending_trap.is_interrupt);
  EXPECT_EQ(jit.ctx.cpu.pending_trap.code, ir.ctx.cpu.pending_trap.code);
  EXPECT_EQ(jit.ctx.cpu.pending_trap.tval, ir.ctx.cpu.pending_trap.tval);

  const uint8_t* ir_ram = ir.bus.DramHostPtr(kDramBase, kDramSize);
  const uint8_t* jit_ram = jit.bus.DramHostPtr(kDramBase, kDramSize);
  ASSERT_NE(ir_ram, nullptr);
  ASSERT_NE(jit_ram, nullptr);
  if (std::memcmp(ir_ram, jit_ram, kDramSize) != 0) {
    for (size_t i = 0U; i < kDramSize; ++i) {
      if (ir_ram[i] != jit_ram[i]) {
        ADD_FAILURE() << "DRAM mismatch at offset 0x" << std::hex << i << ": jit=0x"
                      << static_cast<unsigned>(jit_ram[i]) << " ir=0x"
                      << static_cast<unsigned>(ir_ram[i]);
        break;
      }
    }
  }

  EXPECT_EQ(jit.io_80.Log(), ir.io_80.Log()) << "Port 0x80 I/O log mismatch";
  EXPECT_EQ(jit.io_com1.Log(), ir.io_com1.Log()) << "Port 0x3F8 I/O log mismatch";

  if (post_check) {
    post_check(jit);
  }
}

// -----------------------------------------------------------------------------
// Compact local encoding helpers for instructions outside `X86Asm`
// -----------------------------------------------------------------------------

uint8_t RegIdx(X86Gpr r) noexcept {
  return static_cast<uint8_t>(r);
}

void EmitModRm(X86Asm& a, uint8_t mod, uint8_t reg, uint8_t rm) {
  a.EmitByte(static_cast<uint8_t>(((mod & 3U) << 6) | ((reg & 7U) << 3) | (rm & 7U)));
}

void EmitMemBase(X86Asm& a, uint8_t reg, X86Gpr base, int32_t disp = 0) {
  const uint8_t b = RegIdx(base);
  const uint8_t low_b = static_cast<uint8_t>(b & 7U);
  const bool need_disp = (disp != 0) || (low_b == 5U);
  const bool disp8 = need_disp && disp >= -128 && disp <= 127;
  EmitModRm(a, need_disp ? (disp8 ? 1U : 2U) : 0U, reg, low_b);
  if (low_b == 4U) {
    a.EmitByte(0x24U);
  }
  if (disp8) {
    a.EmitI8(static_cast<int8_t>(disp));
  } else if (need_disp) {
    a.EmitI32(disp);
  }
}

void EmitPrefix(X86Asm& a, uint8_t size, uint8_t reg, uint8_t base, bool force_rex = false) {
  if (size == 2U) {
    a.P66();
  }
  const bool w = (size == 8U);
  const bool r = (reg >= 8U);
  const bool b = (base >= 8U);
  if (w || r || b || force_rex) {
    a.Rex(w, r, false, b);
  }
}

void EmitPushfq(X86Asm& a) {
  a.EmitByte(0x9CU);
}

void EmitPopfq(X86Asm& a) {
  a.EmitByte(0x9DU);
}

// Saves current `RFLAGS` into `[R15 + slot*8]` without clobbering any GPR or flag.
void EmitSnapshotFlags(X86Asm& a, int32_t slot) {
  a.Push(X86Gpr::R14);
  EmitPushfq(a);
  a.Pop(X86Gpr::R14);
  a.StoreMem(8U, X86Gpr::R15, slot * 8, X86Gpr::R14);
  a.Pop(X86Gpr::R14);
}

void EmitMovR8Imm(X86Asm& a, X86Gpr dst, uint8_t imm, bool force_rex) {
  const uint8_t d = RegIdx(dst);
  if (d >= 8U || force_rex) {
    a.Rex(false, false, false, d >= 8U);
  }
  a.EmitByte(static_cast<uint8_t>(0xB0U + (d & 7U))).EmitByte(imm);
}

void EmitXchgRegReg(X86Asm& a, uint8_t size, X86Gpr a_reg, X86Gpr b_reg) {
  EmitPrefix(a, size, RegIdx(a_reg), RegIdx(b_reg),
             size == 1U && (RegIdx(a_reg) >= 4U || RegIdx(b_reg) >= 4U));
  a.EmitByte((size == 1U) ? 0x86U : 0x87U);
  EmitModRm(a, 3U, RegIdx(a_reg), RegIdx(b_reg));
}

void EmitXchgAcc(X86Asm& a, uint8_t size, X86Gpr reg) {
  EmitPrefix(a, size, 0U, RegIdx(reg), false);
  a.EmitByte(static_cast<uint8_t>(0x90U + (RegIdx(reg) & 7U)));
}

void EmitXchgMemReg(X86Asm& a, uint8_t size, X86Gpr base, int32_t disp, X86Gpr src) {
  EmitPrefix(a, size, RegIdx(src), RegIdx(base), size == 1U && RegIdx(src) >= 4U);
  a.EmitByte((size == 1U) ? 0x86U : 0x87U);
  EmitMemBase(a, RegIdx(src), base, disp);
}

void EmitCbwFamily(X86Asm& a, uint8_t size) {
  if (size == 2U) {
    a.P66();
  } else if (size == 8U) {
    a.Rex(true, false, false, false);
  }
  a.EmitByte(0x98U);
}

void EmitCwdFamily(X86Asm& a, uint8_t size) {
  if (size == 2U) {
    a.P66();
  } else if (size == 8U) {
    a.Rex(true, false, false, false);
  }
  a.EmitByte(0x99U);
}

void EmitRotateOrShiftImm(X86Asm& a, uint8_t size, uint8_t ext, X86Gpr dst, uint8_t count) {
  EmitPrefix(a, size, 0U, RegIdx(dst), size == 1U && RegIdx(dst) >= 4U);
  if (count == 1U) {
    a.EmitByte((size == 1U) ? 0xD0U : 0xD1U);
    EmitModRm(a, 3U, ext, RegIdx(dst));
    return;
  }
  a.EmitByte((size == 1U) ? 0xC0U : 0xC1U);
  EmitModRm(a, 3U, ext, RegIdx(dst));
  a.EmitByte(count);
}

void EmitRotateOrShiftCl(X86Asm& a, uint8_t size, uint8_t ext, X86Gpr dst) {
  EmitPrefix(a, size, 0U, RegIdx(dst), size == 1U && RegIdx(dst) >= 4U);
  a.EmitByte((size == 1U) ? 0xD2U : 0xD3U);
  EmitModRm(a, 3U, ext, RegIdx(dst));
}

void EmitShldShrdImm(X86Asm& a, bool is_right, uint8_t size, X86Gpr dst, X86Gpr src, uint8_t cnt) {
  EmitPrefix(a, size, RegIdx(src), RegIdx(dst), false);
  a.EmitByte(0x0FU).EmitByte(is_right ? 0xACU : 0xA4U);
  EmitModRm(a, 3U, RegIdx(src), RegIdx(dst));
  a.EmitByte(cnt);
}

void EmitShldShrdCl(X86Asm& a, bool is_right, uint8_t size, X86Gpr dst, X86Gpr src) {
  EmitPrefix(a, size, RegIdx(src), RegIdx(dst), false);
  a.EmitByte(0x0FU).EmitByte(is_right ? 0xADU : 0xA5U);
  EmitModRm(a, 3U, RegIdx(src), RegIdx(dst));
}

void EmitAluMemReg(X86Asm& a, uint8_t base_op, uint8_t size, X86Gpr base, int32_t disp,
                   X86Gpr src) {
  EmitPrefix(a, size, RegIdx(src), RegIdx(base), size == 1U && RegIdx(src) >= 4U);
  a.EmitByte(static_cast<uint8_t>(base_op + ((size == 1U) ? 0U : 1U)));
  EmitMemBase(a, RegIdx(src), base, disp);
}

void EmitImulRegRegImm8(X86Asm& a, uint8_t size, X86Gpr dst, X86Gpr src, int8_t imm) {
  EmitPrefix(a, size, RegIdx(dst), RegIdx(src), false);
  a.EmitByte(0x6BU);
  EmitModRm(a, 3U, RegIdx(dst), RegIdx(src));
  a.EmitI8(imm);
}

void EmitBitOpReg(X86Asm& a, uint8_t op2, uint8_t size, X86Gpr dst, X86Gpr bit_reg) {
  EmitPrefix(a, size, RegIdx(bit_reg), RegIdx(dst), false);
  a.EmitByte(0x0FU).EmitByte(op2);
  EmitModRm(a, 3U, RegIdx(bit_reg), RegIdx(dst));
}

void EmitBitOpMem(X86Asm& a, uint8_t op2, uint8_t size, X86Gpr base, int32_t disp, X86Gpr bit_reg) {
  EmitPrefix(a, size, RegIdx(bit_reg), RegIdx(base), false);
  a.EmitByte(0x0FU).EmitByte(op2);
  EmitMemBase(a, RegIdx(bit_reg), base, disp);
}

void EmitBsfBsr(X86Asm& a, bool is_bsr, uint8_t size, X86Gpr dst, X86Gpr src) {
  EmitPrefix(a, size, RegIdx(dst), RegIdx(src), false);
  a.EmitByte(0x0FU).EmitByte(is_bsr ? 0xBDU : 0xBCU);
  EmitModRm(a, 3U, RegIdx(dst), RegIdx(src));
}

void EmitF3BitCount(X86Asm& a, uint8_t op2, uint8_t size, X86Gpr dst, X86Gpr src) {
  a.Rep();
  EmitPrefix(a, size, RegIdx(dst), RegIdx(src), false);
  a.EmitByte(0x0FU).EmitByte(op2);
  EmitModRm(a, 3U, RegIdx(dst), RegIdx(src));
}

void EmitBswap(X86Asm& a, uint8_t size, X86Gpr reg) {
  EmitPrefix(a, size, 0U, RegIdx(reg), false);
  a.EmitByte(0x0FU).EmitByte(static_cast<uint8_t>(0xC8U + (RegIdx(reg) & 7U)));
}

void EmitCmpxchg8b16b(X86Asm& a, bool is_16b, X86Gpr base, int32_t disp = 0) {
  a.Lock();
  if (is_16b || RegIdx(base) >= 8U) {
    a.Rex(is_16b, false, false, RegIdx(base) >= 8U);
  }
  a.EmitByte(0x0FU).EmitByte(0xC7U);
  EmitMemBase(a, 1U, base, disp);
}

void EmitLidtRax(X86Asm& a) {
  a.EmitByte(0x0FU).EmitByte(0x01U).EmitByte(0x18U);
}

void EmitLtrAx(X86Asm& a) {
  a.EmitByte(0x0FU).EmitByte(0x00U).EmitByte(0xD8U);
}

void EmitSysretq(X86Asm& a) {
  a.Rex(true, false, false, false).Sysret();
}

void EmitRdFsBase(X86Asm& a, bool is_64, X86Gpr dst) {
  a.Rep();
  if (is_64 || RegIdx(dst) >= 8U) {
    a.Rex(is_64, false, false, RegIdx(dst) >= 8U);
  }
  a.EmitByte(0x0FU).EmitByte(0xAEU);
  EmitModRm(a, 3U, 0U, RegIdx(dst));
}

void EmitWrGsBase(X86Asm& a, bool is_64, X86Gpr src) {
  a.Rep();
  if (is_64 || RegIdx(src) >= 8U) {
    a.Rex(is_64, false, false, RegIdx(src) >= 8U);
  }
  a.EmitByte(0x0FU).EmitByte(0xAEU);
  EmitModRm(a, 3U, 3U, RegIdx(src));
}

constexpr uint64_t MakeSegDesc64(uint8_t access, uint8_t gran_flags) noexcept {
  return 0x0000'0000'0000'FFFFULL | (static_cast<uint64_t>(access) << 40) |
         (static_cast<uint64_t>(0x0FU | gran_flags) << 48);
}

void WriteIdtGate64(AddressSpace& bus, Addr idt_base, uint8_t vector, uint64_t handler_rip,
                    uint16_t selector, uint8_t type_attr) {
  std::array<uint8_t, 16> gate{};
  const uint16_t off_lo = static_cast<uint16_t>(handler_rip & 0xFFFFULL);
  const uint16_t off_mid = static_cast<uint16_t>((handler_rip >> 16) & 0xFFFFULL);
  const uint32_t off_hi = static_cast<uint32_t>((handler_rip >> 32) & 0xFFFF'FFFFULL);
  std::memcpy(gate.data() + 0, &off_lo, 2U);
  std::memcpy(gate.data() + 2, &selector, 2U);
  gate[4] = 0U;
  gate[5] = type_attr;
  std::memcpy(gate.data() + 6, &off_mid, 2U);
  std::memcpy(gate.data() + 8, &off_hi, 4U);

  uint8_t* dst = bus.DramHostPtr(idt_base + static_cast<Addr>(vector) * 16U, gate.size());
  ASSERT_NE(dst, nullptr);
  std::memcpy(dst, gate.data(), gate.size());
}

void WriteRel32(std::vector<uint8_t>& code, size_t disp_off, size_t target_off) {
  const int32_t rel =
      static_cast<int32_t>(static_cast<int64_t>(target_off) - static_cast<int64_t>(disp_off + 4U));
  std::memcpy(code.data() + disp_off, &rel, 4U);
}

// =============================================================================
// Group 1: Full 8/16/32/64-bit Integer ALU, Partial Regs, REX Byte Regs
// =============================================================================

TEST(X86IrVsJitDiffTest, IntegerAluPartialRegsAndHighByteRexParity) {
  // 1a. Full 8/16/32/64-bit ALU, sign/zero extensions, LEA, and XCHG.
  {
    X86Asm a;
    int32_t fslot = 0;
    a.MovRegImm64(X86Gpr::R15, kDataBase);

    for (uint8_t sz : {uint8_t{1}, uint8_t{2}, uint8_t{4}, uint8_t{8}}) {
      a.Add(sz, X86Gpr::RAX, X86Gpr::RBX);
      EmitSnapshotFlags(a, fslot++);
      a.Sub(sz, X86Gpr::RCX, X86Gpr::RDX);
      EmitSnapshotFlags(a, fslot++);
      a.And(sz, X86Gpr::RSI, X86Gpr::RDI);
      EmitSnapshotFlags(a, fslot++);
      a.Or(sz, X86Gpr::R8, X86Gpr::R9);
      EmitSnapshotFlags(a, fslot++);
      a.Xor(sz, X86Gpr::R10, X86Gpr::R11);
      EmitSnapshotFlags(a, fslot++);
      a.Cmp(sz, X86Gpr::RAX, X86Gpr::RCX);
      EmitSnapshotFlags(a, fslot++);
      a.Test(sz, X86Gpr::R8, X86Gpr::R10);
      EmitSnapshotFlags(a, fslot++);
      a.Neg(sz, X86Gpr::R12);
      EmitSnapshotFlags(a, fslot++);
      a.Not(sz, X86Gpr::R13);
    }

    // Sign/zero extension family + CBW/CWDE/CDQE/CWD/CDQ/CQO.
    a.MovSx(2U, 1U, X86Gpr::RAX, X86Gpr::RBX);
    a.MovSx(4U, 1U, X86Gpr::RCX, X86Gpr::RBX);
    a.MovSx(8U, 1U, X86Gpr::RDX, X86Gpr::RBX);
    a.MovSx(4U, 2U, X86Gpr::RSI, X86Gpr::R8);
    a.MovSx(8U, 2U, X86Gpr::RDI, X86Gpr::R8);
    a.MovZx(2U, 1U, X86Gpr::R9, X86Gpr::RBX);
    a.MovZx(4U, 1U, X86Gpr::R10, X86Gpr::RBX);
    a.MovZx(8U, 1U, X86Gpr::R11, X86Gpr::RBX);
    a.MovZx(4U, 2U, X86Gpr::R12, X86Gpr::R8);
    a.MovZx(8U, 2U, X86Gpr::R13, X86Gpr::R8);
    a.MovSxd(X86Gpr::R8, X86Gpr::RCX);

    a.MovRegImm64(X86Gpr::RAX, 0x1122'3344'5566'7788ULL);
    EmitCbwFamily(a, 2U);
    a.StoreMem(8U, X86Gpr::R15, 0x200, X86Gpr::RAX);
    EmitCbwFamily(a, 4U);
    a.StoreMem(8U, X86Gpr::R15, 0x208, X86Gpr::RAX);
    EmitCbwFamily(a, 8U);
    a.StoreMem(8U, X86Gpr::R15, 0x210, X86Gpr::RAX);

    a.MovRegImm64(X86Gpr::RAX, 0x1122'3344'8001'8002ULL);
    a.MovRegImm64(X86Gpr::RDX, kSentinel);
    EmitCwdFamily(a, 2U);
    a.StoreMem(8U, X86Gpr::R15, 0x218, X86Gpr::RDX);
    EmitCwdFamily(a, 4U);
    a.StoreMem(8U, X86Gpr::R15, 0x220, X86Gpr::RDX);
    a.MovRegImm64(X86Gpr::RAX, 0xFFFF'FFFF'8000'0000ULL);
    EmitCwdFamily(a, 8U);
    a.StoreMem(8U, X86Gpr::R15, 0x228, X86Gpr::RDX);

    // LEA (base+disp, SIB, RIP-relative) and XCHG (reg-reg, acc, mem).
    a.LeaMem(X86Gpr::R9, X86Gpr::R15, 0x123);
    a.LeaRipRel(X86Gpr::R10, 0x40);
    EmitXchgRegReg(a, 1U, X86Gpr::RAX, X86Gpr::RBX);
    EmitXchgRegReg(a, 2U, X86Gpr::RCX, X86Gpr::RDX);
    EmitXchgAcc(a, 4U, X86Gpr::R8);
    EmitXchgAcc(a, 8U, X86Gpr::R9);
    a.StoreMem(8U, X86Gpr::R15, 0x240, X86Gpr::R11);
    EmitXchgMemReg(a, 8U, X86Gpr::R15, 0x240, X86Gpr::R12);
    a.Hlt();

    CompareX86(
        [&](X86DiffEnv& e) {
          e.WriteBytes(kCodeBase, a.Bytes());
          e.Boot(kCodeBase);
          e.SetGpr(X86Gpr::RAX, 0x0123'4567'89AB'CD80ULL);
          e.SetGpr(X86Gpr::RBX, 0xFFFF'FFFF'0000'0081ULL);
          e.SetGpr(X86Gpr::RCX, 0x5555'6666'7777'0010ULL);
          e.SetGpr(X86Gpr::RDX, 0x0000'0000'0000'0025ULL);
          e.SetGpr(X86Gpr::RSI, 0xAAAA'BBBB'CCCC'D555ULL);
          e.SetGpr(X86Gpr::RDI, 0x0F0F'0F0F'F0F0'F0FFULL);
          e.SetGpr(X86Gpr::R8, 0x1234'5678'9ABC'80FEULL);
          e.SetGpr(X86Gpr::R9, 0x0000'0000'FFFF'0001ULL);
          e.SetGpr(X86Gpr::R10, 0x1111'2222'3333'4444ULL);
          e.SetGpr(X86Gpr::R11, 0x8888'7777'6666'5555ULL);
          e.SetGpr(X86Gpr::R12, 0x0000'0000'8000'8080ULL);
          e.SetGpr(X86Gpr::R13, kSentinel);
        },
        [](const X86DiffEnv& e) {
          EXPECT_EQ(e.ReadU64(kDataBase + 0x200), 0x1122'3344'5566'FF88ULL);  // CBW preserves hi 48
          EXPECT_EQ(e.ReadU64(kDataBase + 0x208), 0x0000'0000'FFFF'FF88ULL);  // CWDE zeroes hi 32
          EXPECT_EQ(e.ReadU64(kDataBase + 0x210), 0xFFFF'FFFF'FFFF'FF88ULL);  // CDQE sign-extends
          EXPECT_EQ(e.ReadU64(kDataBase + 0x218), 0xDEAD'BEEF'CAFE'FFFFULL);  // CWD preserves hi 48
          EXPECT_EQ(e.ReadU64(kDataBase + 0x220), 0x0000'0000'FFFF'FFFFULL);  // CDQ zeroes hi 32
          EXPECT_EQ(e.ReadU64(kDataBase + 0x228), 0xFFFF'FFFF'FFFF'FFFFULL);  // CQO all 1s
        });
  }

  // 1b. Partial-register preservation vs 32-bit zero-extension &
  //     REX `SIL/DIL/BPL/SPL` vs non-REX `AH/CH/DH/BH`.
  {
    X86Asm a;
    a.MovRegImm64(X86Gpr::R15, kDataBase);

    // Non-REX high-byte accesses (`AH/CH/DH/BH` — NO REX byte!).
    a.EmitByte(0xB4U).EmitByte(0x33U);  // MOV AH, 0x33
    a.EmitByte(0xB5U).EmitByte(0x44U);  // MOV CH, 0x44
    a.EmitByte(0xB6U).EmitByte(0x55U);  // MOV DH, 0x55
    a.EmitByte(0xB7U).EmitByte(0x66U);  // MOV BH, 0x66
    a.EmitByte(0x00U).EmitByte(0xE5U);  // ADD CH, AH (0x44 + 0x33 = 0x77)
    a.EmitByte(0x28U).EmitByte(0xF7U);  // SUB BH, DH (0x66 - 0x55 = 0x11)
    a.EmitByte(0x30U).EmitByte(0xC6U);  // XOR DH, AL (0x55 ^ 0xBE = 0xEB)
    // MOVZX ESI, AH (0F B6 F4, NO REX) -> zero-extends into RSI (hi 32 = 0).
    a.EmitByte(0x0FU).EmitByte(0xB6U).EmitByte(0xF4U);
    // Save R8 = ESI before touching SIL below.
    a.MovRegReg(8U, X86Gpr::R8, X86Gpr::RSI);

    // REX-prefixed low-byte accesses (`SIL/DIL/BPL/SPL`, NOT `DH/BH/CH/AH`).
    EmitMovR8Imm(a, X86Gpr::RSI, 0x5AU, /*force_rex=*/true);  // MOV SIL, 0x5A
    EmitMovR8Imm(a, X86Gpr::RDI, 0xA5U, /*force_rex=*/true);  // MOV DIL, 0xA5
    EmitMovR8Imm(a, X86Gpr::RBP, 0x12U, /*force_rex=*/true);  // MOV BPL, 0x12
    a.Add(1U, X86Gpr::RBP, X86Gpr::RSI);                      // ADD BPL, SIL (0x6C)
    // Store SPL via REX.B only (`41 88 27`: `has_rex = true`, `reg = 4` -> SPL).
    a.Rex(false, false, false, true).EmitByte(0x88U).EmitByte(0x27U);  // MOV [R15], SPL
    // MOVZX R12, DIL (4C 0F B6 E7).
    a.MovZx(8U, 1U, X86Gpr::R12, X86Gpr::RDI);

    // 8/16-bit preserve upper bits; 32-bit zeroes upper 32 bits.
    a.AddImm(1U, X86Gpr::R10, 0x10);   // 8-bit add keeps [63:8]
    a.AddImm(2U, X86Gpr::R11, 0x200);  // 16-bit add keeps [63:16]
    a.AddImm(4U, X86Gpr::R13, 0x1);    // 32-bit add zeroes [63:32]
    a.Hlt();

    CompareX86(
        [&](X86DiffEnv& e) {
          e.WriteBytes(kCodeBase, a.Bytes());
          e.Boot(kCodeBase);
          e.SetGpr(X86Gpr::RAX, kSentinel);
          e.SetGpr(X86Gpr::RBX, kSentinel);
          e.SetGpr(X86Gpr::RCX, kSentinel);
          e.SetGpr(X86Gpr::RDX, kSentinel);
          e.SetGpr(X86Gpr::RSI, 0x1111'2222'3333'4400ULL);
          e.SetGpr(X86Gpr::RDI, 0x5555'6666'7777'8800ULL);
          e.SetGpr(X86Gpr::RBP, 0x9999'AAAA'BBBB'CC00ULL);
          e.SetGpr(X86Gpr::RSP, kStackTop | 0x5CU);  // SPL = 0x5C
          e.SetGpr(X86Gpr::R10, kSentinel);
          e.SetGpr(X86Gpr::R11, kSentinel);
          e.SetGpr(X86Gpr::R13, kSentinel);
        },
        [](const X86DiffEnv& e) {
          EXPECT_EQ(e.Gpr(X86Gpr::RAX), 0xDEAD'BEEF'CAFE'33BEULL);
          EXPECT_EQ(e.Gpr(X86Gpr::RCX), 0xDEAD'BEEF'CAFE'77BEULL);
          EXPECT_EQ(e.Gpr(X86Gpr::RDX), 0xDEAD'BEEF'CAFE'EBBEULL);
          EXPECT_EQ(e.Gpr(X86Gpr::RBX), 0xDEAD'BEEF'CAFE'11BEULL);
          EXPECT_EQ(e.Gpr(X86Gpr::R8), 0x0000'0000'0000'0033ULL);
          EXPECT_EQ(e.Gpr(X86Gpr::RSI), 0x0000'0000'0000'005AULL);
          EXPECT_EQ(e.Gpr(X86Gpr::RDI), 0x5555'6666'7777'88A5ULL);
          EXPECT_EQ(e.Gpr(X86Gpr::RBP), 0x9999'AAAA'BBBB'CC6CULL);
          EXPECT_EQ(e.ReadU8(kDataBase), 0x5CU);
          EXPECT_EQ(e.Gpr(X86Gpr::R12), 0xA5ULL);
          EXPECT_EQ(e.Gpr(X86Gpr::R10), 0xDEAD'BEEF'CAFE'BACEULL);
          EXPECT_EQ(e.Gpr(X86Gpr::R11), 0xDEAD'BEEF'CAFE'BCBEULL);
          EXPECT_EQ(e.Gpr(X86Gpr::R13), 0x0000'0000'CAFE'BABFULL);
        });
  }
}

// =============================================================================
// Group 2: Shifts/Rotates, INC/DEC CF, ADC/SBB (reg/mem), MUL/IMUL/DIV/IDIV
// =============================================================================

TEST(X86IrVsJitDiffTest, ShiftsRotatesIncDecAdcSbbMulDivParity) {
  // 2a. Shifts & rotates (count 0/masked-0, count 1, multi-bit) + SHLD/SHRD.
  {
    X86Asm a;
    int32_t fslot = 0;
    a.MovRegImm64(X86Gpr::R15, kDataBase);

    // Masked count 0 (CL=64 for 64-bit, CL=32 for 32-bit) must preserve dst & ALL flags.
    a.Stc();
    a.MovRegImm32(X86Gpr::RCX, 64U);
    for (uint8_t ext :
         {uint8_t{0}, uint8_t{1}, uint8_t{2}, uint8_t{3}, uint8_t{4}, uint8_t{5}, uint8_t{7}}) {
      EmitRotateOrShiftCl(a, 8U, ext, X86Gpr::RAX);
      EmitSnapshotFlags(a, fslot++);
    }
    EmitShldShrdCl(a, false, 8U, X86Gpr::RAX, X86Gpr::RBX);
    EmitSnapshotFlags(a, fslot++);
    EmitShldShrdCl(a, true, 8U, X86Gpr::RAX, X86Gpr::RBX);
    EmitSnapshotFlags(a, fslot++);

    // 32-bit masked count 0 (CL=32).
    a.Clc();
    a.MovRegImm32(X86Gpr::RCX, 32U);
    a.ShlCl(4U, X86Gpr::R8);
    EmitSnapshotFlags(a, fslot++);
    a.ShrCl(4U, X86Gpr::R8);
    EmitSnapshotFlags(a, fslot++);
    a.SarCl(4U, X86Gpr::R8);
    EmitSnapshotFlags(a, fslot++);

    // Count 1 and multi-bit counts across ROL/ROR/RCL/RCR/SHL/SHR/SAR/SHLD/SHRD.
    for (uint8_t sz : {uint8_t{1}, uint8_t{2}, uint8_t{4}, uint8_t{8}}) {
      a.Stc();
      EmitRotateOrShiftImm(a, sz, 0U /*ROL*/, X86Gpr::R9, 1U);
      EmitSnapshotFlags(a, fslot++);
      EmitRotateOrShiftImm(a, sz, 1U /*ROR*/, X86Gpr::R9, 1U);
      EmitSnapshotFlags(a, fslot++);
      EmitRotateOrShiftImm(a, sz, 2U /*RCL*/, X86Gpr::R10, 1U);
      EmitSnapshotFlags(a, fslot++);
      EmitRotateOrShiftImm(a, sz, 3U /*RCR*/, X86Gpr::R10, 3U);
      EmitSnapshotFlags(a, fslot++);
      EmitRotateOrShiftImm(a, sz, 4U /*SHL*/, X86Gpr::R11, 5U);
      EmitSnapshotFlags(a, fslot++);
      EmitRotateOrShiftImm(a, sz, 5U /*SHR*/, X86Gpr::R12, 3U);
      EmitSnapshotFlags(a, fslot++);
      EmitRotateOrShiftImm(a, sz, 7U /*SAR*/, X86Gpr::R13, 3U);
      EmitSnapshotFlags(a, fslot++);
    }
    a.Clc();
    EmitRotateOrShiftImm(a, 8U, 2U /*RCL*/, X86Gpr::RSI, 13U);
    EmitSnapshotFlags(a, fslot++);
    a.Stc();
    EmitRotateOrShiftImm(a, 8U, 3U /*RCR*/, X86Gpr::RDI, 63U);
    EmitSnapshotFlags(a, fslot++);
    EmitShldShrdImm(a, false, 2U, X86Gpr::RSI, X86Gpr::RDX, 5U);
    EmitSnapshotFlags(a, fslot++);
    EmitShldShrdImm(a, false, 4U, X86Gpr::RSI, X86Gpr::RDX, 13U);
    EmitSnapshotFlags(a, fslot++);
    EmitShldShrdImm(a, false, 8U, X86Gpr::RSI, X86Gpr::RDX, 31U);
    EmitSnapshotFlags(a, fslot++);
    EmitShldShrdImm(a, true, 8U, X86Gpr::RDI, X86Gpr::RDX, 17U);
    EmitSnapshotFlags(a, fslot++);
    a.Hlt();

    CompareX86(
        [&](X86DiffEnv& e) {
          e.WriteBytes(kCodeBase, a.Bytes());
          e.Boot(kCodeBase);
          e.SetGpr(X86Gpr::RAX, 0x8001'0203'0405'0607ULL);
          e.SetGpr(X86Gpr::RBX, 0xFEDC'BA98'7654'3210ULL);
          e.SetGpr(X86Gpr::RDX, 0x1357'9BDF'2468'ACE0ULL);
          e.SetGpr(X86Gpr::RSI, 0x8123'4567'89AB'CDEFULL);
          e.SetGpr(X86Gpr::RDI, 0x0F0E'0D0C'0B0A'0908ULL);
          e.SetGpr(X86Gpr::R8, 0xDEAD'BEEF'8000'0001ULL);
          e.SetGpr(X86Gpr::R9, 0xA55A'C33C'8081'4021ULL);
          e.SetGpr(X86Gpr::R10, 0x8000'0000'0000'0001ULL);
          e.SetGpr(X86Gpr::R11, 0x0123'4567'89AB'CDEFULL);
          e.SetGpr(X86Gpr::R12, 0xF0F0'F0F0'F0F0'F0F5ULL);
          e.SetGpr(X86Gpr::R13, 0x8080'8080'8080'8080ULL);
        },
        [](const X86DiffEnv& e) {
          // Masked count-0 64-bit ops left RAX and CF=1 untouched.
          EXPECT_EQ(e.Gpr(X86Gpr::RAX), 0x8001'0203'0405'0607ULL);
          EXPECT_NE(e.ReadU64(kDataBase + 0) & prism::kX86RflagsCf, 0ULL);
          EXPECT_NE(e.ReadU64(kDataBase + 8 * 8) & prism::kX86RflagsCf, 0ULL);
          // 32-bit shift with masked count 0 preserves flags and low 32 bits,
          // and zero-extends bits [63:32] per Intel SDM Vol. 1 §3.4.1.1.
          EXPECT_EQ(e.Gpr(X86Gpr::R8), 0x0000'0000'8000'0001ULL);
        });
  }

  // 2b. `INC`/`DEC` preserving `CF` (both 0 and 1), `ADC`/`SBB` (8/16/32/64 reg & mem).
  {
    X86Asm a;
    int32_t fslot = 0;
    a.MovRegImm64(X86Gpr::R15, kDataBase);

    for (uint8_t sz : {uint8_t{1}, uint8_t{2}, uint8_t{4}, uint8_t{8}}) {
      a.Clc();
      a.Inc(sz, X86Gpr::RAX);
      EmitSnapshotFlags(a, fslot++);
      a.Dec(sz, X86Gpr::RAX);
      EmitSnapshotFlags(a, fslot++);

      a.Stc();
      a.Inc(sz, X86Gpr::RBX);
      EmitSnapshotFlags(a, fslot++);
      a.Dec(sz, X86Gpr::RBX);
      EmitSnapshotFlags(a, fslot++);
    }

    for (uint8_t sz : {uint8_t{1}, uint8_t{2}, uint8_t{4}, uint8_t{8}}) {
      a.Clc();
      a.Adc(sz, X86Gpr::RCX, X86Gpr::RDX);
      EmitSnapshotFlags(a, fslot++);
      a.Stc();
      a.Adc(sz, X86Gpr::RCX, X86Gpr::RDX);
      EmitSnapshotFlags(a, fslot++);
      a.Clc();
      a.Sbb(sz, X86Gpr::RSI, X86Gpr::RDI);
      EmitSnapshotFlags(a, fslot++);
      a.Stc();
      a.Sbb(sz, X86Gpr::RSI, X86Gpr::RDI);
      EmitSnapshotFlags(a, fslot++);

      // Memory destination ADC/SBB.
      a.Stc();
      EmitAluMemReg(a, 0x10U /*ADC*/, sz, X86Gpr::R15, 0x200, X86Gpr::RDX);
      EmitSnapshotFlags(a, fslot++);
      a.Stc();
      EmitAluMemReg(a, 0x18U /*SBB*/, sz, X86Gpr::R15, 0x208, X86Gpr::RDI);
      EmitSnapshotFlags(a, fslot++);
    }
    a.Hlt();

    CompareX86(
        [&](X86DiffEnv& e) {
          e.WriteBytes(kCodeBase, a.Bytes());
          e.Boot(kCodeBase);
          e.SetGpr(X86Gpr::RAX, 0xFFFF'FFFF'FFFF'FFFFULL);
          e.SetGpr(X86Gpr::RBX, 0x0000'0000'0000'0000ULL);
          e.SetGpr(X86Gpr::RCX, 0xFFFF'FFFF'FFFF'FFFFULL);
          e.SetGpr(X86Gpr::RDX, 0x0000'0000'0000'0001ULL);
          e.SetGpr(X86Gpr::RSI, 0x0000'0000'0000'0000ULL);
          e.SetGpr(X86Gpr::RDI, 0x0000'0000'0000'0001ULL);
          e.WriteU64(kDataBase + 0x200, 0x0102'0304'0506'07FFULL);
          e.WriteU64(kDataBase + 0x208, 0x0000'0000'0000'0000ULL);
        },
        [](const X86DiffEnv& e) {
          // Slot 0/1 had CF=0; slot 2/3 had CF=1 — verify INC/DEC preserved CF.
          EXPECT_EQ(e.ReadU64(kDataBase + 0 * 8) & prism::kX86RflagsCf, 0ULL);
          EXPECT_EQ(e.ReadU64(kDataBase + 1 * 8) & prism::kX86RflagsCf, 0ULL);
          EXPECT_NE(e.ReadU64(kDataBase + 2 * 8) & prism::kX86RflagsCf, 0ULL);
          EXPECT_NE(e.ReadU64(kDataBase + 3 * 8) & prism::kX86RflagsCf, 0ULL);
        });
  }

  // 2c. `MUL`/`IMUL`/`DIV`/`IDIV` across 8/16/32/64-bit.
  {
    X86Asm a;
    int32_t out_slot = 0;
    a.MovRegImm64(X86Gpr::R15, kDataBase);

    auto record_ax_dx = [&]() {
      a.StoreMem(8U, X86Gpr::R15, out_slot++ * 8, X86Gpr::RAX);
      a.StoreMem(8U, X86Gpr::R15, out_slot++ * 8, X86Gpr::RDX);
      EmitSnapshotFlags(a, out_slot++);
    };

    for (uint8_t sz : {uint8_t{1}, uint8_t{2}, uint8_t{4}, uint8_t{8}}) {
      a.MovRegImm64(X86Gpr::RAX, 0x1122'3344'0000'00F5ULL);
      a.MovRegImm64(X86Gpr::RDX, 0xAAAA'BBBB'CCCC'DDDDULL);
      a.MovRegImm64(X86Gpr::RBX, 0x0000'0000'0000'000BULL);
      a.Mul(sz, X86Gpr::RBX);
      record_ax_dx();

      a.MovRegImm64(X86Gpr::RAX, 0xFFFF'FFFF'FFFF'FFF5ULL);  // -11
      a.MovRegImm64(X86Gpr::RDX, 0x1234'5678'9ABC'DEF0ULL);
      a.MovRegImm64(X86Gpr::RBX, 0x0000'0000'0000'0007ULL);
      a.Imul(sz, X86Gpr::RBX);
      record_ax_dx();
    }

    // 2-op and 3-op IMUL.
    a.ImulRegReg(4U, X86Gpr::R8, X86Gpr::R9);
    a.ImulRegReg(8U, X86Gpr::R10, X86Gpr::R11);
    EmitImulRegRegImm8(a, 2U, X86Gpr::R12, X86Gpr::R9, -7);
    EmitImulRegRegImm8(a, 8U, X86Gpr::R13, X86Gpr::R11, 13);

    // Unsigned DIV (8/16/32/64-bit).
    a.MovRegImm64(X86Gpr::RAX, 0x1122'3344'5566'0064ULL);  // AX=100
    a.MovRegImm32(X86Gpr::RBX, 9U);
    a.Div(1U, X86Gpr::RBX);                                // AL=11, AH=1
    record_ax_dx();

    a.MovRegImm64(X86Gpr::RAX, 10000ULL);
    a.MovRegImm32(X86Gpr::RDX, 0U);
    a.MovRegImm32(X86Gpr::RBX, 300U);
    a.Div(2U, X86Gpr::RBX);  // AX=33, DX=100
    record_ax_dx();

    a.MovRegImm64(X86Gpr::RAX, 0xFFFF'FFFF'0000'03E8ULL);
    a.MovRegImm64(X86Gpr::RDX, 1ULL);
    a.MovRegImm32(X86Gpr::RBX, 0x0001'0000U);
    a.Div(4U, X86Gpr::RBX);
    record_ax_dx();

    a.MovRegImm64(X86Gpr::RAX, 0x1234'5678'9ABC'DEF0ULL);
    a.MovRegImm64(X86Gpr::RDX, 2ULL);
    a.MovRegImm64(X86Gpr::RBX, 0x0000'0001'0000'0003ULL);
    a.Div(8U, X86Gpr::RBX);
    record_ax_dx();

    // Signed IDIV (8/16/32/64-bit) with negative dividends.
    a.MovRegImm64(X86Gpr::RAX, static_cast<uint64_t>(-100));
    a.MovRegImm32(X86Gpr::RBX, 9U);
    a.Idiv(1U, X86Gpr::RBX);  // AL=-11 (0xF5), AH=-1 (0xFF)
    record_ax_dx();

    a.MovRegImm64(X86Gpr::RAX, static_cast<uint64_t>(-10000));
    EmitCwdFamily(a, 2U);
    a.MovRegImm32(X86Gpr::RBX, 300U);
    a.Idiv(2U, X86Gpr::RBX);  // AX=-33, DX=-100
    record_ax_dx();

    a.MovRegImm64(X86Gpr::RAX, static_cast<uint64_t>(-100000));
    EmitCwdFamily(a, 4U);
    a.MovRegImm32(X86Gpr::RBX, 7U);
    a.Idiv(4U, X86Gpr::RBX);
    record_ax_dx();

    a.MovRegImm64(X86Gpr::RAX, static_cast<uint64_t>(-1000000000003LL));
    EmitCwdFamily(a, 8U);
    a.MovRegImm64(X86Gpr::RBX, 17ULL);
    a.Idiv(8U, X86Gpr::RBX);
    record_ax_dx();

    a.Hlt();

    CompareX86(
        [&](X86DiffEnv& e) {
          e.WriteBytes(kCodeBase, a.Bytes());
          e.Boot(kCodeBase);
          e.SetGpr(X86Gpr::R8, 0xFFFF'FFFF'FFFF'FFFBULL);
          e.SetGpr(X86Gpr::R9, 0x0000'0000'0000'0009ULL);
          e.SetGpr(X86Gpr::R10, 0x1234'5678'9ABC'DEF0ULL);
          e.SetGpr(X86Gpr::R11, 0x0000'0000'0000'0003ULL);
          e.SetGpr(X86Gpr::R12, kSentinel);
        },
        [](const X86DiffEnv& e) {
          // 4x MUL + 4x IMUL precede DIV (index 8*3) and IDIV (index 12*3).
          // 8-bit DIV 100 / 9 -> AL=11 (0x0B), AH=1 (0x01)
          const uint64_t div8_ax = e.ReadU64(kDataBase + (8 * 3) * 8);
          EXPECT_EQ(div8_ax & 0xFFFFULL, 0x010BULL);
          // 8-bit IDIV -100 / 9 -> AL=-11 (0xF5), AH=-1 (0xFF)
          const uint64_t idiv8_ax = e.ReadU64(kDataBase + (12 * 3) * 8);
          EXPECT_EQ(idiv8_ax & 0xFFFFULL, 0xFFF5ULL);
          // 2-op 32-bit IMUL zero-extended upper 32 bits.
          EXPECT_EQ(e.Gpr(X86Gpr::R8), static_cast<uint32_t>(-45));
        });
  }
}

// =============================================================================
// Group 3: Bitmanip & LOCK Atomics
// =============================================================================

TEST(X86IrVsJitDiffTest, BitmanipAndLockAtomicsParity) {
  // 3a. BT/BTS/BTR/BTC (reg & mem with positive + negative bit offsets),
  //     BSF/BSR, POPCNT, TZCNT, LZCNT, and BSWAP.
  {
    X86Asm a;
    int32_t fslot = 0;
    // Keep flag snapshots (`[R15..]` at `0x8300..0x8367`) strictly disjoint from
    // the memory `BT*` region (`[RBP-12..RBP+15]` = `0x80F4..0x810F`).
    a.MovRegImm64(X86Gpr::R15, kDataBase + 0x300);
    a.MovRegImm64(X86Gpr::RBP, kDataBase + 0x100);

    // Register form BT/BTS/BTR/BTC.
    a.MovRegImm32(X86Gpr::RCX, 5U);
    EmitBitOpReg(a, 0xA3U /*BT*/, 8U, X86Gpr::RAX, X86Gpr::RCX);
    EmitSnapshotFlags(a, fslot++);
    EmitBitOpReg(a, 0xABU /*BTS*/, 8U, X86Gpr::RAX, X86Gpr::RCX);
    EmitSnapshotFlags(a, fslot++);
    EmitBitOpReg(a, 0xB3U /*BTR*/, 8U, X86Gpr::RAX, X86Gpr::RCX);
    EmitSnapshotFlags(a, fslot++);
    EmitBitOpReg(a, 0xBBU /*BTC*/, 8U, X86Gpr::RAX, X86Gpr::RCX);
    EmitSnapshotFlags(a, fslot++);

    // Memory form BT/BTS/BTR/BTC with positive (+73) and negative (-1, -67) offsets.
    a.MovRegImm64(X86Gpr::RCX, 73ULL);
    EmitBitOpMem(a, 0xABU /*BTS*/, 8U, X86Gpr::RBP, 0, X86Gpr::RCX);
    EmitSnapshotFlags(a, fslot++);
    EmitBitOpMem(a, 0xA3U /*BT*/, 8U, X86Gpr::RBP, 0, X86Gpr::RCX);
    EmitSnapshotFlags(a, fslot++);
    a.MovRegImm64(X86Gpr::RCX, static_cast<uint64_t>(-1));
    EmitBitOpMem(a, 0xABU /*BTS*/, 8U, X86Gpr::RBP, 0, X86Gpr::RCX);
    EmitSnapshotFlags(a, fslot++);
    a.MovRegImm64(X86Gpr::RCX, static_cast<uint64_t>(-67));
    EmitBitOpMem(a, 0xBBU /*BTC*/, 4U, X86Gpr::RBP, 0, X86Gpr::RCX);
    EmitSnapshotFlags(a, fslot++);
    EmitBitOpMem(a, 0xB3U /*BTR*/, 4U, X86Gpr::RBP, 0, X86Gpr::RCX);
    EmitSnapshotFlags(a, fslot++);

    // BSF / BSR (nonzero & zero).
    EmitBsfBsr(a, false, 8U, X86Gpr::R8, X86Gpr::RBX);
    EmitSnapshotFlags(a, fslot++);
    EmitBsfBsr(a, true, 8U, X86Gpr::R9, X86Gpr::RBX);
    EmitSnapshotFlags(a, fslot++);
    a.MovRegImm64(X86Gpr::R10, 0x5555ULL);
    a.Xor(8U, X86Gpr::RDX, X86Gpr::RDX);
    EmitBsfBsr(a, false, 8U, X86Gpr::R10, X86Gpr::RDX);  // ZF=1, R10 preserved
    EmitSnapshotFlags(a, fslot++);

    // POPCNT, TZCNT, LZCNT (16/32/64-bit, nonzero and zero).
    EmitF3BitCount(a, 0xB8U /*POPCNT*/, 8U, X86Gpr::R11, X86Gpr::RBX);
    EmitF3BitCount(a, 0xBCU /*TZCNT*/, 4U, X86Gpr::R12, X86Gpr::RBX);
    EmitF3BitCount(a, 0xBDU /*LZCNT*/, 8U, X86Gpr::R13, X86Gpr::RBX);
    EmitF3BitCount(a, 0xBCU /*TZCNT*/, 8U, X86Gpr::RSI, X86Gpr::RDX);  // 64
    EmitF3BitCount(a, 0xBDU /*LZCNT*/, 2U, X86Gpr::RDI, X86Gpr::RDX);  // 16 (keeps hi 48)
    EmitSnapshotFlags(a, fslot++);

    // BSWAP 32-bit (zero-ext) and 64-bit.
    EmitBswap(a, 4U, X86Gpr::R14);
    a.StoreMem(8U, X86Gpr::RBP, 0x100, X86Gpr::R14);  // kDataBase + 0x200
    EmitBswap(a, 8U, X86Gpr::RBX);
    a.Hlt();

    CompareX86(
        [&](X86DiffEnv& e) {
          e.WriteBytes(kCodeBase, a.Bytes());
          e.Boot(kCodeBase);
          e.SetGpr(X86Gpr::RAX, 0x0000'0000'0000'0001ULL);
          e.SetGpr(X86Gpr::RBX, 0x0010'2030'4050'0080ULL);
          e.SetGpr(X86Gpr::RDI, kSentinel);
          e.SetGpr(X86Gpr::R14, 0xDEAD'BEEF'1234'5678ULL);
        },
        [](const X86DiffEnv& e) {
          EXPECT_EQ(e.Gpr(X86Gpr::RAX), 0x21ULL);  // bit 5 toggled on by BTC
          // Negative offset -1 set bit 7 of byte [kDataBase + 0xFF].
          EXPECT_EQ(e.ReadU8(kDataBase + 0xFF), 0x80U);
          // Positive offset +73 set byte +9 bit 1 (`0x02`).
          EXPECT_EQ(e.ReadU8(kDataBase + 0x109), 0x02U);
          // Verify CF transitions on the clean zero-initialized BT* buffer.
          EXPECT_EQ(e.ReadU64(kDataBase + 0x300 + 4 * 8) & prism::kX86RflagsCf, 0ULL);  // BTS +73
          EXPECT_NE(e.ReadU64(kDataBase + 0x300 + 5 * 8) & prism::kX86RflagsCf, 0ULL);  // BT +73
          EXPECT_EQ(e.ReadU64(kDataBase + 0x300 + 6 * 8) & prism::kX86RflagsCf, 0ULL);  // BTS -1
          EXPECT_EQ(e.ReadU64(kDataBase + 0x300 + 7 * 8) & prism::kX86RflagsCf, 0ULL);  // BTC -67
          EXPECT_NE(e.ReadU64(kDataBase + 0x300 + 8 * 8) & prism::kX86RflagsCf, 0ULL);  // BTR -67
          EXPECT_EQ(e.Gpr(X86Gpr::R8), 7ULL);                                           // BSF
          EXPECT_EQ(e.Gpr(X86Gpr::R9), 52ULL);                                          // BSR
          EXPECT_EQ(e.Gpr(X86Gpr::R10), 0x5555ULL);
          EXPECT_EQ(e.Gpr(X86Gpr::R12), 7ULL);                                          // TZCNT32
          EXPECT_EQ(e.Gpr(X86Gpr::R13), 11ULL);                                         // LZCNT64
          EXPECT_EQ(e.Gpr(X86Gpr::RSI), 64ULL);  // TZCNT64(0)
          EXPECT_EQ(e.Gpr(X86Gpr::RDI), 0xDEAD'BEEF'CAFE'0010ULL);
          EXPECT_EQ(e.ReadU64(kDataBase + 0x200), 0x0000'0000'7856'3412ULL);
          EXPECT_EQ(e.Gpr(X86Gpr::RBX), 0x8000'5040'3020'1000ULL);
        });
  }

  // 3b. `LOCK XADD`, `LOCK ADD/AND/OR/XOR`, `LOCK CMPXCHG` (hit/miss),
  //     `LOCK CMPXCHG8B` (hit/miss), `LOCK CMPXCHG16B` (hit/miss, 16B aligned).
  {
    X86Asm a;
    int32_t fslot = 0;
    a.MovRegImm64(X86Gpr::R15, kDataBase);  // flag log at kDataBase + 0x000
    a.MovRegImm64(X86Gpr::R14, kDataBase + 0x200);

    // LOCK XADD / ADD / AND / OR / XOR.
    a.MovRegImm64(X86Gpr::R8, 0x10ULL);
    a.Lock().Xadd(8U, X86Gpr::R14, 0x00, X86Gpr::R8);  // mem: 100 -> 110, R8 = 100
    EmitSnapshotFlags(a, fslot++);
    a.MovRegImm64(X86Gpr::R9, 0x25ULL);
    a.Lock();
    EmitAluMemReg(a, 0x00U /*ADD*/, 8U, X86Gpr::R14, 0x08, X86Gpr::R9);
    a.MovRegImm64(X86Gpr::R9, 0x0FFFULL);
    a.Lock();
    EmitAluMemReg(a, 0x20U /*AND*/, 4U, X86Gpr::R14, 0x10, X86Gpr::R9);
    a.MovRegImm64(X86Gpr::R9, 0x00F0ULL);
    a.Lock();
    EmitAluMemReg(a, 0x08U /*OR*/, 2U, X86Gpr::R14, 0x18, X86Gpr::R9);
    a.MovRegImm64(X86Gpr::R9, 0x55ULL);
    a.Lock();
    EmitAluMemReg(a, 0x30U /*XOR*/, 1U, X86Gpr::R14, 0x20, X86Gpr::R9);

    // LOCK CMPXCHG hit & miss (8-byte).
    a.MovRegImm64(X86Gpr::RAX, 0x1122'3344ULL);
    a.MovRegImm64(X86Gpr::RBX, 0xAAAA'BBBBULL);
    a.Lock().Cmpxchg(8U, X86Gpr::R14, 0x30, X86Gpr::RBX);  // HIT
    EmitSnapshotFlags(a, fslot++);
    a.MovRegImm64(X86Gpr::RAX, 0x9999ULL);
    a.MovRegImm64(X86Gpr::RBX, 0xCCCC'DDDDULL);
    a.Lock().Cmpxchg(8U, X86Gpr::R14, 0x30, X86Gpr::RBX);  // MISS -> RAX = 0xAAAA'BBBB
    EmitSnapshotFlags(a, fslot++);
    a.StoreMem(8U, X86Gpr::R14, 0x38, X86Gpr::RAX);

    // LOCK CMPXCHG8B hit & miss (at kDataBase + 0x240).
    a.MovRegImm64(X86Gpr::RAX, 0xDEAD'BEEF'2222'1111ULL);
    a.MovRegImm64(X86Gpr::RDX, 0xDEAD'BEEF'4444'3333ULL);
    a.MovRegImm32(X86Gpr::RBX, 0x6666'5555U);
    a.MovRegImm32(X86Gpr::RCX, 0x8888'7777U);
    EmitCmpxchg8b16b(a, /*is_16b=*/false, X86Gpr::R14, 0x40);  // HIT
    EmitSnapshotFlags(a, fslot++);
    a.MovRegImm32(X86Gpr::RAX, 0x1U);
    a.MovRegImm32(X86Gpr::RDX, 0x2U);
    EmitCmpxchg8b16b(a, /*is_16b=*/false, X86Gpr::R14, 0x40);  // MISS
    EmitSnapshotFlags(a, fslot++);
    a.StoreMem(8U, X86Gpr::R14, 0x48, X86Gpr::RAX);
    a.StoreMem(8U, X86Gpr::R14, 0x50, X86Gpr::RDX);

    // LOCK CMPXCHG16B hit & miss (16-byte aligned at kDataBase + 0x280).
    a.MovRegImm64(X86Gpr::RAX, 0x0102'0304'0506'0708ULL);
    a.MovRegImm64(X86Gpr::RDX, 0x1112'1314'1516'1718ULL);
    a.MovRegImm64(X86Gpr::RBX, 0xA1A2'A3A4'A5A6'A7A8ULL);
    a.MovRegImm64(X86Gpr::RCX, 0xB1B2'B3B4'B5B6'B7B8ULL);
    EmitCmpxchg8b16b(a, /*is_16b=*/true, X86Gpr::R14, 0x80);  // HIT
    EmitSnapshotFlags(a, fslot++);
    a.MovRegImm64(X86Gpr::RAX, 0x1ULL);
    a.MovRegImm64(X86Gpr::RDX, 0x2ULL);
    EmitCmpxchg8b16b(a, /*is_16b=*/true, X86Gpr::R14, 0x80);  // MISS
    EmitSnapshotFlags(a, fslot++);
    a.Hlt();

    CompareX86(
        [&](X86DiffEnv& e) {
          e.WriteBytes(kCodeBase, a.Bytes());
          e.Boot(kCodeBase);
          e.WriteU64(kDataBase + 0x200, 0x100ULL);
          e.WriteU64(kDataBase + 0x208, 0x100ULL);
          e.WriteU64(kDataBase + 0x210, 0xFFFF'1234ULL);
          e.WriteU64(kDataBase + 0x218, 0x0003ULL);
          e.WriteU64(kDataBase + 0x220, 0xAAULL);
          e.WriteU64(kDataBase + 0x230, 0x1122'3344ULL);
          e.WriteU64(kDataBase + 0x240, 0x4444'3333'2222'1111ULL);
          e.WriteU64(kDataBase + 0x280, 0x0102'0304'0506'0708ULL);
          e.WriteU64(kDataBase + 0x288, 0x1112'1314'1516'1718ULL);
        },
        [](const X86DiffEnv& e) {
          EXPECT_EQ(e.Gpr(X86Gpr::R8), 0x100ULL);
          EXPECT_EQ(e.ReadU64(kDataBase + 0x200), 0x110ULL);
          EXPECT_EQ(e.ReadU64(kDataBase + 0x208), 0x125ULL);
          EXPECT_EQ(e.ReadU64(kDataBase + 0x210), 0x0234ULL);
          EXPECT_EQ(e.ReadU64(kDataBase + 0x218), 0x00F3ULL);
          EXPECT_EQ(e.ReadU64(kDataBase + 0x220), 0xFFULL);
          EXPECT_EQ(e.ReadU64(kDataBase + 0x230), 0xAAAA'BBBBULL);
          EXPECT_EQ(e.ReadU64(kDataBase + 0x238), 0xAAAA'BBBBULL);
          EXPECT_EQ(e.ReadU64(kDataBase + 0x240), 0x8888'7777'6666'5555ULL);
          EXPECT_EQ(e.ReadU64(kDataBase + 0x248), 0x0000'0000'6666'5555ULL);
          EXPECT_EQ(e.ReadU64(kDataBase + 0x250), 0x0000'0000'8888'7777ULL);
          EXPECT_EQ(e.ReadU64(kDataBase + 0x280), 0xA1A2'A3A4'A5A6'A7A8ULL);
          EXPECT_EQ(e.ReadU64(kDataBase + 0x288), 0xB1B2'B3B4'B5B6'B7B8ULL);
          EXPECT_EQ(e.Gpr(X86Gpr::RAX), 0xA1A2'A3A4'A5A6'A7A8ULL);
          EXPECT_EQ(e.Gpr(X86Gpr::RDX), 0xB1B2'B3B4'B5B6'B7B8ULL);
          EXPECT_NE(e.ReadU64(kDataBase + 5 * 8) & prism::kX86RflagsZf, 0ULL);  // 16B hit
          EXPECT_EQ(e.ReadU64(kDataBase + 6 * 8) & prism::kX86RflagsZf, 0ULL);  // 16B miss
        });
  }
}

// =============================================================================
// Group 4: Fused/Unfused Jcc/CMOVcc/SETcc (all 16 CCs), CALL/RET/LEAVE,
//          LOOP/LOOPE/LOOPNE/JRCXZ, REP String Ops (DF=0/1 & RCX=0)
// =============================================================================

TEST(X86IrVsJitDiffTest, ControlFlowAll16CondsLoopsAndRepStringsParity) {
  // 4a. All 16 condition codes across fused Jcc, unfused Jcc, CMOVcc, and SETcc
  //     over multiple diverse RFLAGS vectors covering O/C/Z/S/P/L/G combinations.
  {
    const std::array<uint64_t, 5> flag_vecs = {
        prism::kX86RflagsReserved1,
        prism::kX86RflagsReserved1 | prism::kX86RflagsCf | prism::kX86RflagsZf,
        prism::kX86RflagsReserved1 | prism::kX86RflagsSf | prism::kX86RflagsPf,
        prism::kX86RflagsReserved1 | prism::kX86RflagsOf | prism::kX86RflagsSf,
        prism::kX86RflagsReserved1 | prism::kX86RflagsOf | prism::kX86RflagsCf |
            prism::kX86RflagsPf,
    };

    X86Asm a;
    a.MovRegImm64(X86Gpr::R15, kDataBase);
    a.MovRegImm32(X86Gpr::R11, 1U);  // CMOV true sentinel

    std::vector<std::pair<size_t, uint8_t>> rel8_patches;

    // Part I: unfused Jcc + CMOVcc + SETcc for every flag vector and all 16 CCs.
    for (size_t vi = 0U; vi < flag_vecs.size(); ++vi) {
      a.PushImm(static_cast<int32_t>(flag_vecs[vi]));
      EmitPopfq(a);
      a.Xor(8U, X86Gpr::R8, X86Gpr::R8);  // Jcc taken bitmask
      for (uint8_t cc = 0U; cc < 16U; ++cc) {
        a.PushImm(static_cast<int32_t>(flag_vecs[vi]));
        EmitPopfq(a);
        a.Nop();  // Break fusion between flag producer and Jcc.
        a.JccRel8(cc, 2);
        const size_t jmp_off = a.Size();
        a.JmpRel8(0);
        const size_t set_bit_start = a.Size();
        a.OrImm(8U, X86Gpr::R8, int32_t{1} << cc);
        const int8_t skip_len = static_cast<int8_t>(a.Size() - set_bit_start);
        a.EmitByte(0x90U);  // harmless landing pad avoided by patching below
        // Defer patching JmpRel8 displacement to skip exact length of `OR` + `NOP`.
        rel8_patches.emplace_back(jmp_off + 1U, static_cast<uint8_t>(skip_len + 1));

        // Re-materialize exact flags right before CMOVcc and SETcc (neither modifies flags).
        a.PushImm(static_cast<int32_t>(flag_vecs[vi]));
        EmitPopfq(a);
        a.Xor(8U, X86Gpr::R10, X86Gpr::R10);
        a.PushImm(static_cast<int32_t>(flag_vecs[vi]));
        EmitPopfq(a);
        a.Cmovcc(8U, cc, X86Gpr::R10, X86Gpr::R11);
        a.Setcc(cc, X86Gpr::RBX);
        a.StoreMem(1U, X86Gpr::R15, static_cast<int32_t>(vi * 32U + cc), X86Gpr::RBX);
        a.StoreMem(1U, X86Gpr::R15, static_cast<int32_t>(0x100 + vi * 32U + cc), X86Gpr::R10);
      }
      a.StoreMem(8U, X86Gpr::R15, static_cast<int32_t>(0x200 + vi * 8U), X86Gpr::R8);
    }

    // Part II: fused `CMP reg, reg; Jcc` across ALL 16 CCs with several signed/unsigned pairs.
    const std::array<std::pair<int32_t, int32_t>, 4> pairs = {{
        {5, 5},
        {-3, 7},
        {7, -3},
        {0x7FFF'FFFF, -1},
    }};
    for (size_t pi = 0U; pi < pairs.size(); ++pi) {
      a.MovRegImm32(X86Gpr::RAX, static_cast<uint32_t>(pairs[pi].first));
      a.MovRegImm32(X86Gpr::RDX, static_cast<uint32_t>(pairs[pi].second));
      a.Xor(8U, X86Gpr::R13, X86Gpr::R13);
      for (uint8_t cc = 0U; cc < 16U; ++cc) {
        a.Cmp(4U, X86Gpr::RAX, X86Gpr::RDX);
        a.JccRel8(cc, 2);
        const size_t jmp_off = a.Size();
        a.JmpRel8(0);
        const size_t set_bit_start = a.Size();
        a.OrImm(4U, X86Gpr::R13, int32_t{1} << cc);
        const int8_t skip_len = static_cast<int8_t>(a.Size() - set_bit_start);
        rel8_patches.emplace_back(jmp_off + 1U, static_cast<uint8_t>(skip_len));
      }
      a.StoreMem(8U, X86Gpr::R15, static_cast<int32_t>(0x300 + pi * 8U), X86Gpr::R13);
    }
    a.Hlt();

    std::vector<uint8_t> code = a.Bytes();
    for (const auto& [off, disp] : rel8_patches) {
      code[off] = disp;
    }

    CompareX86(
        [&](X86DiffEnv& e) {
          e.WriteBytes(kCodeBase, code);
          e.Boot(kCodeBase);
        },
        [&](const X86DiffEnv& e) {
          // Verify unfused Jcc, SETcc, and CMOVcc agree on all 5 flag vectors x 16 CCs.
          for (size_t vi = 0U; vi < flag_vecs.size(); ++vi) {
            const uint64_t jcc_mask = e.ReadU64(kDataBase + 0x200 + vi * 8U);
            for (uint8_t cc = 0U; cc < 16U; ++cc) {
              const uint8_t set_val = e.ReadU8(kDataBase + vi * 32U + cc);
              const uint8_t cmov_val = e.ReadU8(kDataBase + 0x100 + vi * 32U + cc);
              const uint8_t jcc_val = ((jcc_mask >> cc) & 1ULL) != 0ULL ? 1U : 0U;
              EXPECT_EQ(set_val, jcc_val) << "vi=" << vi << " cc=" << int{cc};
              EXPECT_EQ(cmov_val, jcc_val) << "vi=" << vi << " cc=" << int{cc};
            }
          }
          // Pair (5, 5) has ZF=1, CF=0, SF=0, OF=0, PF=1 (0^0 -> 0 has even parity).
          const uint64_t eq_mask = e.ReadU64(kDataBase + 0x300);
          EXPECT_NE(eq_mask & (1ULL << CC_E), 0ULL);
          EXPECT_EQ(eq_mask & (1ULL << CC_NE), 0ULL);
          EXPECT_NE(eq_mask & (1ULL << CC_BE), 0ULL);
          EXPECT_NE(eq_mask & (1ULL << CC_AE), 0ULL);
          EXPECT_NE(eq_mask & (1ULL << CC_GE), 0ULL);
          EXPECT_NE(eq_mask & (1ULL << CC_LE), 0ULL);
          // Signed overflow pair (INT_MAX, -1): diff wraps negative -> OF=1, SF=1, L=0 (G=1)!
          const uint64_t ovf_mask = e.ReadU64(kDataBase + 0x318);
          EXPECT_NE(ovf_mask & (1ULL << CC_O), 0ULL);
          EXPECT_NE(ovf_mask & (1ULL << CC_S), 0ULL);
          EXPECT_NE(ovf_mask & (1ULL << CC_G), 0ULL);
          EXPECT_EQ(ovf_mask & (1ULL << CC_L), 0ULL);
        });
  }

  // 4b. `CALL rel32`, `CALL reg`, `RET`, `RET imm16`, `LEAVE`, `LOOP`/`LOOPE`/`LOOPNE`/`JRCXZ`.
  {
    X86Asm a;
    // Main: call helper1 (rel32), then push 2 stack args and call helper2 (reg) using RET 16.
    const size_t call1_disp = a.Size() + 1U;
    a.CallRel32(0);
    a.PushImm(0x11);
    a.PushImm(0x22);
    const size_t lea_h2 = a.Size();
    a.MovRegImm64(X86Gpr::RBX, 0ULL);  // patched to kCodeBase + helper2
    a.CallReg(X86Gpr::RBX);

    // JRCXZ taken (RCX=0) and not-taken (RCX=2).
    a.Xor(8U, X86Gpr::R8, X86Gpr::R8);
    a.Xor(8U, X86Gpr::RCX, X86Gpr::RCX);
    a.EmitByte(0xE3U).EmitI8(4);  // JRCXZ +4
    a.AddImm(8U, X86Gpr::R8, 1);
    a.AddImm(8U, X86Gpr::R8, 10);

    a.MovRegImm32(X86Gpr::RCX, 2U);
    a.EmitByte(0xE3U).EmitI8(4);  // JRCXZ +4 (not taken)
    a.AddImm(8U, X86Gpr::R8, 100);

    // LOOP sum 1..5 -> R9 = 15.
    a.Xor(8U, X86Gpr::R9, X86Gpr::R9);
    a.MovRegImm32(X86Gpr::RCX, 5U);
    const size_t loop_top = a.Size();
    a.Add(8U, X86Gpr::R9, X86Gpr::RCX);
    const int8_t loop_rel =
        static_cast<int8_t>(static_cast<int64_t>(loop_top) - static_cast<int64_t>(a.Size() + 2U));
    a.EmitByte(0xE2U).EmitI8(loop_rel);

    // LOOPE exits early when ZF=0.
    a.MovRegImm32(X86Gpr::RCX, 5U);
    const size_t loope_top = a.Size();
    a.CmpImm(8U, X86Gpr::RCX, 3);  // ZF=1 when RCX==3, else ZF=0 -> exits after first iter!
    const int8_t loope_rel =
        static_cast<int8_t>(static_cast<int64_t>(loope_top) - static_cast<int64_t>(a.Size() + 2U));
    a.EmitByte(0xE1U).EmitI8(loope_rel);
    a.MovRegReg(8U, X86Gpr::R10, X86Gpr::RCX);  // RCX=4

    // LOOPNE exits when ZF=1 at RCX==3.
    a.MovRegImm32(X86Gpr::RCX, 5U);
    const size_t loopne_top = a.Size();
    a.CmpImm(8U, X86Gpr::RCX, 3);
    const int8_t loopne_rel =
        static_cast<int8_t>(static_cast<int64_t>(loopne_top) - static_cast<int64_t>(a.Size() + 2U));
    a.EmitByte(0xE0U).EmitI8(loopne_rel);
    a.MovRegReg(8U, X86Gpr::R11, X86Gpr::RCX);  // RCX=2
    a.Hlt();

    // helper1: standard frame + LEAVE + RET.
    const size_t helper1 = a.Size();
    a.Push(X86Gpr::RBP);
    a.MovRegReg(8U, X86Gpr::RBP, X86Gpr::RSP);
    a.SubImm(8U, X86Gpr::RSP, 0x20);
    a.MovRegImm32(X86Gpr::RAX, 0x42U);
    a.StoreMem(8U, X86Gpr::RBP, -8, X86Gpr::RAX);
    a.LoadMem(8U, X86Gpr::R12, X86Gpr::RBP, -8);
    a.Leave();
    a.Ret();

    // helper2: pops 16 bytes of caller args via `RET 16`.
    const size_t helper2 = a.Size();
    a.LoadMem(8U, X86Gpr::R13, X86Gpr::RSP, 8);
    a.LoadMem(8U, X86Gpr::R14, X86Gpr::RSP, 16);
    a.RetImm16(16U);

    std::vector<uint8_t> code = a.Bytes();
    WriteRel32(code, call1_disp, helper1);
    const uint64_t helper2_va = kCodeBase + helper2;
    std::memcpy(code.data() + lea_h2 + 2U, &helper2_va, 8U);

    CompareX86(
        [&](X86DiffEnv& e) {
          e.WriteBytes(kCodeBase, code);
          e.Boot(kCodeBase);
        },
        [](const X86DiffEnv& e) {
          EXPECT_EQ(e.Gpr(X86Gpr::RSP), kStackTop);
          EXPECT_EQ(e.Gpr(X86Gpr::R8), 110ULL);
          EXPECT_EQ(e.Gpr(X86Gpr::R9), 15ULL);
          EXPECT_EQ(e.Gpr(X86Gpr::R10), 4ULL);
          EXPECT_EQ(e.Gpr(X86Gpr::R11), 2ULL);
          EXPECT_EQ(e.Gpr(X86Gpr::R12), 0x42ULL);
          EXPECT_EQ(e.Gpr(X86Gpr::R13), 0x22ULL);
          EXPECT_EQ(e.Gpr(X86Gpr::R14), 0x11ULL);
        });
  }

  // 4c. `REP MOVSB`/`MOVSQ`/`STOSQ`, `REPE CMPSB`, `REPNE SCASB` with DF=0, DF=1, RCX=0.
  {
    X86Asm a;
    a.MovRegImm64(X86Gpr::R15, kDataBase + 0x500);

    // DF = 0 forward: MOVSB, MOVSQ, STOSQ.
    a.Cld();
    a.MovRegImm64(X86Gpr::RSI, kDataBase + 0x100);
    a.MovRegImm64(X86Gpr::RDI, kDataBase + 0x200);
    a.MovRegImm32(X86Gpr::RCX, 11U);
    a.Rep().Movs(1U);

    a.MovRegImm64(X86Gpr::RSI, kDataBase + 0x100);
    a.MovRegImm64(X86Gpr::RDI, kDataBase + 0x240);
    a.MovRegImm32(X86Gpr::RCX, 2U);
    a.Rep().Movs(8U);

    a.MovRegImm64(X86Gpr::RDI, kDataBase + 0x280);
    a.MovRegImm64(X86Gpr::RAX, 0xCAFE'BABE'1234'5678ULL);
    a.MovRegImm32(X86Gpr::RCX, 3U);
    a.Rep().Stos(8U);

    // DF = 1 backward: MOVSB, MOVSQ, STOSQ.
    a.Std();
    a.MovRegImm64(X86Gpr::RSI, kDataBase + 0x10A);
    a.MovRegImm64(X86Gpr::RDI, kDataBase + 0x30A);
    a.MovRegImm32(X86Gpr::RCX, 11U);
    a.Rep().Movs(1U);

    a.MovRegImm64(X86Gpr::RSI, kDataBase + 0x108);
    a.MovRegImm64(X86Gpr::RDI, kDataBase + 0x348);
    a.MovRegImm32(X86Gpr::RCX, 2U);
    a.Rep().Movs(8U);

    a.MovRegImm64(X86Gpr::RDI, kDataBase + 0x390);
    a.MovRegImm64(X86Gpr::RAX, 0x0123'4567'89AB'CDEFULL);
    a.MovRegImm32(X86Gpr::RCX, 3U);
    a.Rep().Stos(8U);

    // REPE CMPSB (DF=0 differing at offset 4) and REPNE SCASB (DF=1 finding 0x33).
    a.Cld();
    a.MovRegImm64(X86Gpr::RSI, kDataBase + 0x100);
    a.MovRegImm64(X86Gpr::RDI, kDataBase + 0x180);
    a.MovRegImm32(X86Gpr::RCX, 11U);
    a.Rep().Cmps(1U);
    a.StoreMem(8U, X86Gpr::R15, 0x00, X86Gpr::RCX);
    EmitPushfq(a);
    a.Pop(X86Gpr::R8);

    a.Std();
    a.MovRegImm64(X86Gpr::RDI, kDataBase + 0x10A);
    a.MovRegImm32(X86Gpr::RAX, 0x33U);
    a.MovRegImm32(X86Gpr::RCX, 11U);
    a.Repne().Scas(1U);
    a.StoreMem(8U, X86Gpr::R15, 0x08, X86Gpr::RCX);
    EmitPushfq(a);
    a.Pop(X86Gpr::R9);

    // RCX = 0 no-op must leave RSI, RDI, memory, and flags untouched.
    a.Cld();
    a.Stc();
    a.MovRegImm64(X86Gpr::RSI, kDataBase + 0x400);
    a.MovRegImm64(X86Gpr::RDI, kDataBase + 0x410);
    a.Xor(8U, X86Gpr::RCX, X86Gpr::RCX);
    a.Rep().Stos(8U);
    a.Rep().Cmps(1U);
    a.Hlt();

    CompareX86(
        [&](X86DiffEnv& e) {
          e.WriteBytes(kCodeBase, a.Bytes());
          e.Boot(kCodeBase);
          const std::vector<uint8_t> src = {0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88,
                                            0x99, 0xAA, 0xBB, 0xCC, 0xDD, 0xEE, 0xF0, 0x0F};
          std::vector<uint8_t> alt = src;
          alt[4] = 0xEE;
          e.WriteBytes(kDataBase + 0x100, src);
          e.WriteBytes(kDataBase + 0x180, alt);
          e.WriteU64(kDataBase + 0x410, 0x1234'5678'9ABC'DEF0ULL);
        },
        [](const X86DiffEnv& e) {
          // REPE CMPSB stopped after byte index 4 -> RCX = 11 - 5 = 6.
          EXPECT_EQ(e.ReadU64(kDataBase + 0x500), 6ULL);
          EXPECT_EQ(e.Gpr(X86Gpr::R8) & prism::kX86RflagsZf, 0ULL);
          // REPNE SCASB backward from index 10 found 0x33 at index 2 -> 9 bytes scanned, RCX = 2.
          EXPECT_EQ(e.ReadU64(kDataBase + 0x508), 2ULL);
          EXPECT_NE(e.Gpr(X86Gpr::R9) & prism::kX86RflagsZf, 0ULL);
          // RCX = 0 STOSQ did not overwrite [0x8410].
          EXPECT_EQ(e.ReadU64(kDataBase + 0x410), 0x1234'5678'9ABC'DEF0ULL);
        });
  }
}

// =============================================================================
// Group 5: SYSCALL/SYSRET, INT n/IRETQ, #DE/#PF/#GP, STAC/CLAC (SMAP),
//          SWAPGS, RDFSBASE/WRGSBASE, and IN/OUT Port I/O
// =============================================================================

struct PagingLayout {
  static constexpr uint64_t kPteP = uint64_t{1} << 0;
  static constexpr uint64_t kPteRw = uint64_t{1} << 1;
  static constexpr uint64_t kPteU = uint64_t{1} << 2;

  static constexpr Addr kKernelEntry = 0x1000ULL;
  static constexpr Addr kPfHandler = 0x2000ULL;
  static constexpr Addr kGpHandler = 0x2400ULL;
  static constexpr Addr kDeHandler = 0x2800ULL;
  static constexpr Addr kInt42Handler = 0x2C00ULL;
  static constexpr Addr kSyscallHandler = 0x3000ULL;
  static constexpr Addr kUserEntry = 0x4000ULL;
  static constexpr Addr kKernelStackTop = 0x5FF0ULL;
  static constexpr Addr kTablesPage = 0x6000ULL;
  static constexpr Addr kGdtBase = kTablesPage + 0x000ULL;
  static constexpr Addr kIdtBase = kTablesPage + 0x100ULL;
  static constexpr Addr kIdtrDesc = kTablesPage + 0x600ULL;
  static constexpr Addr kTssBase = kTablesPage + 0x700ULL;
  static constexpr Addr kUserStackTop = 0x7F00ULL;

  static constexpr Addr kPml4 = 0x8000ULL;
  static constexpr Addr kPdpt = 0x9000ULL;
  static constexpr Addr kPd = 0xA000ULL;
  static constexpr Addr kPt = 0xB000ULL;

  static constexpr Addr kUserDataVa = 0x0002'0000ULL;
  static constexpr Addr kUserDataPa = 0x0003'0000ULL;
  static constexpr Addr kUnmappedVa = 0x0004'0000ULL;
};

void SetupPagingAndDescriptors(X86DiffEnv& e, bool map_user_data) {
  using P = PagingLayout;
  e.WriteU64(P::kPml4, P::kPdpt | P::kPteP | P::kPteRw | P::kPteU);
  e.WriteU64(P::kPdpt, P::kPd | P::kPteP | P::kPteRw | P::kPteU);
  e.WriteU64(P::kPd, P::kPt | P::kPteP | P::kPteRw | P::kPteU);

  for (Addr p = 0x1ULL; p <= 0xBULL; ++p) {
    uint64_t flags = P::kPteP | P::kPteRw;
    if (p == 0x4ULL || p == 0x7ULL) {
      flags |= P::kPteU;
    }
    e.WriteU64(P::kPt + p * 8U, (p << 12) | flags);
  }
  if (map_user_data) {
    e.WriteU64(P::kPt + (P::kUserDataVa >> 12) * 8U,
               P::kUserDataPa | P::kPteP | P::kPteRw | P::kPteU);
  }

  e.WriteU64(P::kGdtBase + 0x08ULL, MakeSegDesc64(0x9BU, 0xA0U));  // Ring 0 code64
  e.WriteU64(P::kGdtBase + 0x10ULL, MakeSegDesc64(0x93U, 0xC0U));  // Ring 0 data
  e.WriteU64(P::kGdtBase + 0x18ULL, MakeSegDesc64(0xF3U, 0xC0U));  // Ring 3 data -> SS=0x1B
  e.WriteU64(P::kGdtBase + 0x20ULL, MakeSegDesc64(0xFBU, 0xA0U));  // Ring 3 code64 -> CS=0x23

  const uint64_t tss_lo = 0x67ULL | ((P::kTssBase & 0xFFFFULL) << 16) |
                          (((P::kTssBase >> 16) & 0xFFULL) << 32) | (uint64_t{0x89} << 40) |
                          (((P::kTssBase >> 24) & 0xFFULL) << 56);
  const uint64_t tss_hi = (P::kTssBase >> 32) & 0xFFFF'FFFFULL;
  e.WriteU64(P::kGdtBase + 0x28ULL, tss_lo);
  e.WriteU64(P::kGdtBase + 0x30ULL, tss_hi);
  uint8_t* rsp0 = e.bus.DramHostPtr(P::kTssBase + 4U, 8U);
  ASSERT_NE(rsp0, nullptr);
  const uint64_t kstack = P::kKernelStackTop;
  std::memcpy(rsp0, &kstack, 8U);

  WriteIdtGate64(e.bus, P::kIdtBase, 0U, P::kDeHandler, 0x08U, 0x8EU);
  WriteIdtGate64(e.bus, P::kIdtBase, 13U, P::kGpHandler, 0x08U, 0x8EU);
  WriteIdtGate64(e.bus, P::kIdtBase, 14U, P::kPfHandler, 0x08U, 0x8EU);
  WriteIdtGate64(e.bus, P::kIdtBase, 0x42U, P::kInt42Handler, 0x08U, 0xEEU);  // DPL=3

  const uint16_t idtr_limit = 0x04FFU;
  uint8_t* idtr_ptr = e.bus.DramHostPtr(P::kIdtrDesc, 10U);
  ASSERT_NE(idtr_ptr, nullptr);
  std::memcpy(idtr_ptr, &idtr_limit, 2U);
  const uint64_t idt_base = P::kIdtBase;
  std::memcpy(idtr_ptr + 2U, &idt_base, 8U);
}

void EmitWrmsrConst(X86Asm& a, uint32_t msr, uint64_t val) {
  a.MovRegImm32(X86Gpr::RCX, msr);
  a.MovRegImm32(X86Gpr::RAX, static_cast<uint32_t>(val & 0xFFFF'FFFFULL));
  a.MovRegImm32(X86Gpr::RDX, static_cast<uint32_t>(val >> 32));
  a.Wrmsr();
}

void EmitEnterRing3(X86Asm& a, Addr user_rip) {
  a.PushImm(0x1B);
  a.MovRegImm64(X86Gpr::RAX, PagingLayout::kUserStackTop);
  a.Push(X86Gpr::RAX);
  a.PushImm(0x202);
  a.PushImm(0x23);
  a.MovRegImm64(X86Gpr::RAX, user_rip);
  a.Push(X86Gpr::RAX);
  a.Iretq();
}

TEST(X86IrVsJitDiffTest, SystemTrapsSmapFsGsAndPortIoParity) {
  using P = PagingLayout;

  // 5a. SYSCALL/SYSRETQ, INT 0x42/IRETQ, SWAPGS, RDFSBASE/WRGSBASE, and STAC/CLAC under SMAP.
  {
    constexpr uint64_t kUserFs = 0x0000'7F00'0000'3333ULL;
    constexpr uint64_t kUserGs = 0x0000'0000'0000'1111ULL;
    constexpr uint64_t kKernGs = 0xFFFF'8800'0000'2222ULL;
    constexpr uint64_t kNewGs = 0xFFFF'8800'0000'4444ULL;
    constexpr uint64_t kUserSecret = 0x0123'4567'89AB'CDEFULL;

    CompareX86(
        [&](X86DiffEnv& e) {
          SetupPagingAndDescriptors(e, /*map_user_data=*/true);

          // Kernel entry: load IDT/TSS, enable CR4.FSGSBASE|SMAP, set MSRs, test
          // SWAPGS + RDFSBASE/WRGSBASE, then enter Ring 3.
          {
            X86Asm a;
            a.MovRegImm64(X86Gpr::RSP, P::kKernelStackTop);
            a.MovRegImm64(X86Gpr::RAX, P::kIdtrDesc);
            EmitLidtRax(a);
            a.MovRegImm32(X86Gpr::RAX, 0x28U);
            EmitLtrAx(a);

            a.MovFromCr(X86Gpr::RAX, 4U);
            a.OrImm(8U, X86Gpr::RAX,
                    static_cast<int32_t>(prism::kX86Cr4Fsgsbase | prism::kX86Cr4Smap));
            a.MovToCr(4U, X86Gpr::RAX);

            EmitWrmsrConst(a, prism::kX86MsrEfer,
                           prism::kX86EferLme | prism::kX86EferLma | prism::kX86EferSce);
            EmitWrmsrConst(a, prism::kX86MsrStar, (0x0010ULL << 48) | (0x0008ULL << 32));
            EmitWrmsrConst(a, prism::kX86MsrLstar, P::kSyscallHandler);
            EmitWrmsrConst(a, prism::kX86MsrSfmask, prism::kX86RflagsIf);
            EmitWrmsrConst(a, prism::kX86MsrFsBase, kUserFs);
            EmitWrmsrConst(a, prism::kX86MsrGsBase, kUserGs);
            EmitWrmsrConst(a, prism::kX86MsrKernelGsBase, kKernGs);

            a.Swapgs();
            EmitRdFsBase(a, /*is_64=*/true, X86Gpr::R12);
            a.MovRegImm64(X86Gpr::R13, kSentinel);
            EmitRdFsBase(a, /*is_64=*/false, X86Gpr::R13);  // 32-bit zero-ext
            a.MovRegImm64(X86Gpr::R14, kNewGs);
            EmitWrGsBase(a, /*is_64=*/true, X86Gpr::R14);
            a.Swapgs();  // GS_BASE = kUserGs, KERNEL_GS_BASE = kNewGs

            EmitEnterRing3(a, P::kUserEntry);
            e.WriteBytes(P::kKernelEntry, a.Bytes());
          }

          // INT 0x42 handler: STAC -> read user page -> CLAC -> IRETQ.
          {
            X86Asm a;
            a.Swapgs();
            a.MovRegImm32(X86Gpr::R8, 0x4242U);
            a.Stac();
            a.MovRegImm64(X86Gpr::RBX, P::kUserDataVa);
            a.LoadMem(8U, X86Gpr::R9, X86Gpr::RBX, 0);
            a.Clac();
            a.Swapgs();
            a.Iretq();
            e.WriteBytes(P::kInt42Handler, a.Bytes());
          }

          // SYSCALL handler: first call adds RDI to R9 and SYSRETQs; second call
          // triggers SMAP #PF (AC=0 reading user page).
          {
            X86Asm a;
            a.Swapgs();
            a.CmpImm(8U, X86Gpr::RSI, 0x99);
            const size_t je_disp = a.Size() + 2U;
            a.JccRel32(CC_E, 0);
            a.Add(8U, X86Gpr::R9, X86Gpr::RDI);
            a.MovRegReg(8U, X86Gpr::R10, X86Gpr::RCX);
            a.Swapgs();
            EmitSysretq(a);

            const size_t smap_fault = a.Size();
            // Switch off the Ring 3 stack before raising a CPL 0 `#PF` under SMAP,
            // otherwise hardware exception pushing would fault recursively on the U=1 stack.
            a.MovRegImm64(X86Gpr::RSP, P::kKernelStackTop);
            a.MovRegImm64(X86Gpr::RBX, P::kUserDataVa);
            a.LoadMem(8U, X86Gpr::RAX, X86Gpr::RBX, 0);  // must #PF under SMAP with AC=0
            a.Hlt();

            std::vector<uint8_t> code = a.Bytes();
            WriteRel32(code, je_disp, smap_fault);
            e.WriteBytes(P::kSyscallHandler, code);
          }

          // #PF handler: capture CR2 in R11 and error code in R15, then HLT.
          {
            X86Asm a;
            a.MovFromCr(X86Gpr::R11, 2U);
            a.Pop(X86Gpr::R15);
            a.Hlt();
            e.WriteBytes(P::kPfHandler, a.Bytes());
          }

          // Ring 3 user entry: write secret, INT 0x42, SYSCALL (+0x55), store R9, SYSCALL (0x99).
          {
            X86Asm a;
            a.MovRegImm64(X86Gpr::RBX, P::kUserDataVa);
            a.MovRegImm64(X86Gpr::RAX, kUserSecret);
            a.StoreMem(8U, X86Gpr::RBX, 0, X86Gpr::RAX);
            a.Int(0x42U);
            a.MovRegImm32(X86Gpr::RDI, 0x55U);
            a.MovRegImm32(X86Gpr::RSI, 0U);
            a.Syscall();
            a.StoreMem(8U, X86Gpr::RBX, 8, X86Gpr::R9);
            a.MovRegImm32(X86Gpr::RSI, 0x99U);
            a.Syscall();
            e.WriteBytes(P::kUserEntry, a.Bytes());
          }

          e.Boot(P::kKernelEntry, P::kPml4, P::kGdtBase);
        },
        [&](const X86DiffEnv& e) {
          EXPECT_EQ(e.x86->SysRegs().Cpl(), 0U);
          EXPECT_EQ(e.Gpr(X86Gpr::R8), 0x4242ULL);
          EXPECT_EQ(e.Gpr(X86Gpr::R9), kUserSecret + 0x55ULL);
          EXPECT_EQ(e.ReadU64(P::kUserDataPa + 8), kUserSecret + 0x55ULL);
          EXPECT_EQ(e.Gpr(X86Gpr::R12), kUserFs);
          EXPECT_EQ(e.Gpr(X86Gpr::R13), static_cast<uint32_t>(kUserFs));
          EXPECT_EQ(prism::X86FsBase(e.ctx.cpu), kUserFs);
          EXPECT_EQ(prism::X86GsBase(e.ctx.cpu), kNewGs);
          EXPECT_EQ(e.x86->SysRegs().KernelGsBase(), kUserGs);
          // SMAP fault after CLAC: P=1, W=0, U=0 -> error code 0x1, CR2 = kUserDataVa.
          EXPECT_EQ(e.Gpr(X86Gpr::R11), P::kUserDataVa);
          EXPECT_EQ(e.x86->SysRegs().Cr2(), P::kUserDataVa);
          EXPECT_EQ(e.Gpr(X86Gpr::R15), 0x1ULL);
        });
  }

  // 5b. `#DE` (divide by zero), `#PF` (unmapped page), `#GP` (CPL 3 CLI & non-canonical access).
  {
    // #DE
    CompareX86(
        [](X86DiffEnv& e) {
          SetupPagingAndDescriptors(e, /*map_user_data=*/false);
          X86Asm k;
          k.MovRegImm64(X86Gpr::RSP, P::kKernelStackTop);
          k.MovRegImm64(X86Gpr::RAX, P::kIdtrDesc);
          EmitLidtRax(k);
          k.MovRegImm32(X86Gpr::RAX, 100U);
          k.Xor(8U, X86Gpr::RDX, X86Gpr::RDX);
          k.Xor(8U, X86Gpr::RBX, X86Gpr::RBX);
          k.Div(8U, X86Gpr::RBX);  // #DE
          k.Hlt();
          e.WriteBytes(P::kKernelEntry, k.Bytes());

          X86Asm h;
          h.Pop(X86Gpr::R10);  // saved RIP
          h.MovRegImm32(X86Gpr::R12, 0xDE00U);
          h.Hlt();
          e.WriteBytes(P::kDeHandler, h.Bytes());
          e.Boot(P::kKernelEntry, P::kPml4, P::kGdtBase);
        },
        [](const X86DiffEnv& e) { EXPECT_EQ(e.Gpr(X86Gpr::R12), 0xDE00ULL); });

    // #PF unmapped read
    CompareX86(
        [](X86DiffEnv& e) {
          SetupPagingAndDescriptors(e, /*map_user_data=*/false);
          X86Asm k;
          k.MovRegImm64(X86Gpr::RSP, P::kKernelStackTop);
          k.MovRegImm64(X86Gpr::RAX, P::kIdtrDesc);
          EmitLidtRax(k);
          k.MovRegImm64(X86Gpr::RBX, P::kUnmappedVa);
          k.LoadMem(8U, X86Gpr::RAX, X86Gpr::RBX, 0);  // #PF (P=0, W=0, U=0)
          k.Hlt();
          e.WriteBytes(P::kKernelEntry, k.Bytes());

          X86Asm h;
          h.Pop(X86Gpr::R9);             // error code = 0
          h.MovFromCr(X86Gpr::R10, 2U);  // CR2
          h.Pop(X86Gpr::R11);            // saved RIP
          h.Hlt();
          e.WriteBytes(P::kPfHandler, h.Bytes());
          e.Boot(P::kKernelEntry, P::kPml4, P::kGdtBase);
        },
        [](const X86DiffEnv& e) {
          EXPECT_EQ(e.Gpr(X86Gpr::R9), 0ULL);
          EXPECT_EQ(e.Gpr(X86Gpr::R10), P::kUnmappedVa);
          EXPECT_EQ(e.x86->SysRegs().Cr2(), P::kUnmappedVa);
        });

    // #GP from CPL 3 privileged instruction (`CLI`).
    CompareX86(
        [](X86DiffEnv& e) {
          SetupPagingAndDescriptors(e, /*map_user_data=*/false);
          X86Asm k;
          k.MovRegImm64(X86Gpr::RSP, P::kKernelStackTop);
          k.MovRegImm64(X86Gpr::RAX, P::kIdtrDesc);
          EmitLidtRax(k);
          k.MovRegImm32(X86Gpr::RAX, 0x28U);
          EmitLtrAx(k);
          EmitEnterRing3(k, P::kUserEntry);
          e.WriteBytes(P::kKernelEntry, k.Bytes());

          X86Asm u;
          u.Cli();  // #GP(0) at CPL 3
          e.WriteBytes(P::kUserEntry, u.Bytes());

          X86Asm h;
          h.Pop(X86Gpr::R9);   // error code = 0
          h.Pop(X86Gpr::R10);  // saved RIP
          h.Pop(X86Gpr::R11);  // saved CS = 0x23
          h.Hlt();
          e.WriteBytes(P::kGpHandler, h.Bytes());
          e.Boot(P::kKernelEntry, P::kPml4, P::kGdtBase);
        },
        [](const X86DiffEnv& e) {
          EXPECT_EQ(e.Gpr(X86Gpr::R9), 0ULL);
          EXPECT_EQ(e.Gpr(X86Gpr::R10), P::kUserEntry);
          EXPECT_EQ(e.Gpr(X86Gpr::R11), 0x23ULL);
        });

    // #GP from non-canonical memory access.
    CompareX86(
        [](X86DiffEnv& e) {
          SetupPagingAndDescriptors(e, /*map_user_data=*/false);
          X86Asm k;
          k.MovRegImm64(X86Gpr::RSP, P::kKernelStackTop);
          k.MovRegImm64(X86Gpr::RAX, P::kIdtrDesc);
          EmitLidtRax(k);
          k.MovRegImm64(X86Gpr::RBX, 0x0000'8000'0000'0000ULL);
          k.LoadMem(8U, X86Gpr::RAX, X86Gpr::RBX, 0);  // #GP(0)
          k.Hlt();
          e.WriteBytes(P::kKernelEntry, k.Bytes());

          X86Asm h;
          h.Pop(X86Gpr::R9);   // error code = 0
          h.Pop(X86Gpr::R10);  // saved RIP
          h.MovRegImm32(X86Gpr::R12, 0x1313U);
          h.Hlt();
          e.WriteBytes(P::kGpHandler, h.Bytes());
          e.Boot(P::kKernelEntry, P::kPml4, P::kGdtBase);
        },
        [](const X86DiffEnv& e) {
          EXPECT_EQ(e.Gpr(X86Gpr::R9), 0ULL);
          EXPECT_EQ(e.Gpr(X86Gpr::R12), 0x1313ULL);
        });
  }

  // 5c. `IN`/`OUT` (`imm8` and `DX`, 8/16/32-bit) with deterministic I/O log parity.
  {
    X86Asm a;
    a.MovRegImm64(X86Gpr::RAX, 0xDEAD'BEEF'1234'5678ULL);
    a.OutImm(1U, 0x80U);
    a.OutImm(2U, 0x82U);
    a.OutImm(4U, 0x84U);

    a.MovRegImm64(X86Gpr::RAX, kSentinel);
    a.InImm(1U, 0x80U);
    a.MovRegReg(8U, X86Gpr::R8, X86Gpr::RAX);
    a.MovRegImm64(X86Gpr::RAX, kSentinel);
    a.InImm(2U, 0x82U);
    a.MovRegReg(8U, X86Gpr::R9, X86Gpr::RAX);
    a.MovRegImm64(X86Gpr::RAX, kSentinel);
    a.InImm(4U, 0x84U);
    a.MovRegReg(8U, X86Gpr::R10, X86Gpr::RAX);

    a.MovRegImm32(X86Gpr::RDX, 0x3F8U);
    a.MovRegImm64(X86Gpr::RAX, 0x0102'0304'0506'0708ULL);
    a.OutDx(1U);
    a.MovRegImm32(X86Gpr::RDX, 0x3FAU);
    a.OutDx(2U);
    a.MovRegImm32(X86Gpr::RDX, 0x3FCU);
    a.OutDx(4U);

    a.MovRegImm64(X86Gpr::RAX, kSentinel);
    a.MovRegImm32(X86Gpr::RDX, 0x3F8U);
    a.InDx(1U);
    a.MovRegReg(8U, X86Gpr::R11, X86Gpr::RAX);
    a.MovRegImm64(X86Gpr::RAX, kSentinel);
    a.MovRegImm32(X86Gpr::RDX, 0x3FAU);
    a.InDx(2U);
    a.MovRegReg(8U, X86Gpr::R12, X86Gpr::RAX);
    a.MovRegImm64(X86Gpr::RAX, kSentinel);
    a.MovRegImm32(X86Gpr::RDX, 0x3FCU);
    a.InDx(4U);
    a.MovRegReg(8U, X86Gpr::R13, X86Gpr::RAX);
    a.Hlt();

    CompareX86(
        [&](X86DiffEnv& e) {
          e.WriteBytes(kCodeBase, a.Bytes());
          e.Boot(kCodeBase);
        },
        [](const X86DiffEnv& e) {
          EXPECT_EQ(e.io_80.Log().size(), 6U);
          EXPECT_EQ(e.io_com1.Log().size(), 6U);
          // 8-bit / 16-bit IN preserve upper bytes of RAX; 32-bit IN zeroes upper 32 bits.
          EXPECT_EQ(e.Gpr(X86Gpr::R8) >> 8, kSentinel >> 8);
          EXPECT_EQ(e.Gpr(X86Gpr::R9) >> 16, kSentinel >> 16);
          EXPECT_EQ(e.Gpr(X86Gpr::R10) >> 32, 0ULL);
          EXPECT_EQ(e.Gpr(X86Gpr::R11) >> 8, kSentinel >> 8);
          EXPECT_EQ(e.Gpr(X86Gpr::R12) >> 16, kSentinel >> 16);
          EXPECT_EQ(e.Gpr(X86Gpr::R13) >> 32, 0ULL);
        });
  }
}

}  // namespace
