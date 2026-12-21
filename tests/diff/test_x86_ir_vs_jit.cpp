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
//   - All 16 128-bit `XMM0..15` (`cpu.vreg_lo[0..15]`, `cpu.vreg_hi[0..15]`)
//   - `MXCSR` (`prism::X86Mxcsr(cpu)`)
//   - Complete `X86FpuState` (`st_phys[0..7]` `{mant, sign_exp}`, `fcw`, `fsw`,
//     `ftw_abridged`, `fop`, `fip`, `fdp`, `fcs`, `fds`)
//   - Entire guest DRAM byte buffer
//   - Deterministic Port I/O access log (`IN` / `OUT`)
//
// Coverage groups:
//   1. `IntegerAluPartialRegsAndHighByteRexParity`
//   2. `ShiftsRotatesIncDecAdcSbbMulDivParity`
//   3. `BitmanipAndLockAtomicsParity`
//   4. `ControlFlowAll16CondsLoopsAndRepStringsParity`
//   5. `SystemTrapsSmapFsGsAndPortIoParity`
//   6. `SseScalarAndPackedFpParity`
//   7. `SimdPackedIntSsse3Sse4AndCrc32Parity`
//   8. `X87Extended80BitAndTranscendentalsParity`
//   9. `MmxAliasingEmmsAndFxsaveFxrstorParity`
//  10. `FpSimdExceptionsAndGatingParity`
//
// Each test also runs explicit architectural post-checks so a matching bug in
// both engines cannot pass silently.
// =============================================================================

#include <gtest/gtest.h>

#include <array>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <limits>
#include <memory>
#include <vector>

#include "common/x86_asm.hpp"
#include "core/arch/x86_64/x86_defs.hpp"
#include "core/arch/x86_64/x86_flags.hpp"
#include "core/cpu/softfp_f80.hpp"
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
    hooks.on_flush_vaddr_page = [this](uint64_t va, uint8_t inv_page_shift, bool asid) {
      ctx.engine->FlushVaddrPage(ctx, va, inv_page_shift, asid);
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

  void SetXmm(uint8_t idx, uint64_t lo, uint64_t hi) {
    ctx.cpu.vreg_lo[idx & 15U] = lo;
    ctx.cpu.vreg_hi[idx & 15U] = hi;
  }
  uint64_t XmmLo(uint8_t idx) const { return ctx.cpu.vreg_lo[idx & 15U]; }
  uint64_t XmmHi(uint8_t idx) const { return ctx.cpu.vreg_hi[idx & 15U]; }

  void WriteBytes(Addr paddr, const std::vector<uint8_t>& bytes) {
    uint8_t* dst = bus.DramHostPtr(paddr, bytes.size());
    ASSERT_NE(dst, nullptr);
    std::memcpy(dst, bytes.data(), bytes.size());
  }

  void WriteBytes(Addr paddr, const void* data, size_t len) {
    uint8_t* dst = bus.DramHostPtr(paddr, len);
    ASSERT_NE(dst, nullptr);
    std::memcpy(dst, data, len);
  }

  void WriteU16(Addr paddr, uint16_t val) { ASSERT_TRUE(bus.WritePhys(paddr, 2U, val)); }
  void WriteU32(Addr paddr, uint32_t val) { ASSERT_TRUE(bus.WritePhys(paddr, 4U, val)); }
  void WriteU64(Addr paddr, uint64_t val) { ASSERT_TRUE(bus.WritePhys(paddr, 8U, val)); }

  void WriteU128(Addr paddr, uint64_t lo, uint64_t hi) {
    WriteU64(paddr, lo);
    WriteU64(paddr + 8U, hi);
  }

  void WriteF32x4(Addr paddr, uint32_t v0, uint32_t v1, uint32_t v2, uint32_t v3) {
    WriteU32(paddr + 0U, v0);
    WriteU32(paddr + 4U, v1);
    WriteU32(paddr + 8U, v2);
    WriteU32(paddr + 12U, v3);
  }

  void WriteF64x2(Addr paddr, uint64_t v0, uint64_t v1) { WriteU128(paddr, v0, v1); }

  void WriteF80(Addr paddr, prism::softfp::Float80 val) {
    std::array<uint8_t, 10> bytes{};
    prism::softfp::StoreFloat80(val, bytes.data());
    WriteBytes(paddr, bytes.data(), bytes.size());
  }

  uint16_t ReadU16(Addr paddr) const {
    uint16_t val = 0U;
    const uint8_t* src = bus.DramHostPtr(paddr, 2U);
    if (src != nullptr) {
      std::memcpy(&val, src, 2U);
    }
    return val;
  }

  uint32_t ReadU32(Addr paddr) const {
    uint32_t val = 0U;
    const uint8_t* src = bus.DramHostPtr(paddr, 4U);
    if (src != nullptr) {
      std::memcpy(&val, src, 4U);
    }
    return val;
  }

  uint64_t ReadU64(Addr paddr) const {
    uint64_t val = 0ULL;
    const uint8_t* src = bus.DramHostPtr(paddr, 8U);
    if (src != nullptr) {
      std::memcpy(&val, src, 8U);
    }
    return val;
  }

  prism::softfp::Float80 ReadF80(Addr paddr) const {
    std::array<uint8_t, 10> bytes{};
    const uint8_t* src = bus.DramHostPtr(paddr, bytes.size());
    if (src != nullptr) {
      std::memcpy(bytes.data(), src, bytes.size());
    }
    return prism::softfp::LoadFloat80(bytes.data());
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

  // Bit-exact verification of all 16 128-bit XMM registers, MXCSR, and full x87/MMX state.
  for (size_t i = 0U; i < 16U; ++i) {
    EXPECT_EQ(jit.ctx.cpu.vreg_lo[i], ir.ctx.cpu.vreg_lo[i]) << "XMM" << i << " lo mismatch";
    EXPECT_EQ(jit.ctx.cpu.vreg_hi[i], ir.ctx.cpu.vreg_hi[i]) << "XMM" << i << " hi mismatch";
  }
  EXPECT_EQ(prism::X86Mxcsr(jit.ctx.cpu), prism::X86Mxcsr(ir.ctx.cpu)) << "MXCSR mismatch";

  const prism::X86FpuState& ir_fpu = ir.x86->SysRegs().Fpu();
  const prism::X86FpuState& jit_fpu = jit.x86->SysRegs().Fpu();
  for (size_t i = 0U; i < 8U; ++i) {
    EXPECT_EQ(jit_fpu.st_phys[i].mant, ir_fpu.st_phys[i].mant)
        << "x87 st_phys[" << i << "].mant mismatch";
    EXPECT_EQ(jit_fpu.st_phys[i].sign_exp, ir_fpu.st_phys[i].sign_exp)
        << "x87 st_phys[" << i << "].sign_exp mismatch";
  }
  EXPECT_EQ(jit_fpu.fcw, ir_fpu.fcw) << "x87 FCW mismatch";
  EXPECT_EQ(jit_fpu.fsw, ir_fpu.fsw) << "x87 FSW mismatch";
  EXPECT_EQ(jit_fpu.ftw_abridged, ir_fpu.ftw_abridged) << "x87 FTW abridged mismatch";
  EXPECT_EQ(jit_fpu.fop, ir_fpu.fop) << "x87 FOP mismatch";
  EXPECT_EQ(jit_fpu.fip, ir_fpu.fip) << "x87 FIP mismatch";
  EXPECT_EQ(jit_fpu.fdp, ir_fpu.fdp) << "x87 FDP mismatch";
  EXPECT_EQ(jit_fpu.fcs, ir_fpu.fcs) << "x87 FCS mismatch";
  EXPECT_EQ(jit_fpu.fds, ir_fpu.fds) << "x87 FDS mismatch";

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

// =============================================================================
// Phase 2 Helpers: Bit Conversion & Exception IDT64 Setup
// =============================================================================

uint32_t F32Bits(float v) noexcept {
  return std::bit_cast<uint32_t>(v);
}

uint64_t F64Bits(double v) noexcept {
  return std::bit_cast<uint64_t>(v);
}

float BitsF32(uint32_t bits) noexcept {
  return std::bit_cast<float>(bits);
}

double BitsF64(uint64_t bits) noexcept {
  return std::bit_cast<double>(bits);
}

uint32_t XmmF32Lane(const X86DiffEnv& e, uint8_t xmm, size_t lane) noexcept {
  const uint64_t word = (lane < 2U) ? e.XmmLo(xmm) : e.XmmHi(xmm);
  return static_cast<uint32_t>((word >> ((lane & 1U) * 32U)) & 0xFFFF'FFFFULL);
}

// Distinct handler addresses inside the supervisor-only page `0x2000..0x2FFF`
// used by `FpSimdExceptionsAndGatingParity` alongside `PagingLayout`.
struct FpExcHandlers {
  static constexpr Addr kUdHandler = 0x2100ULL;
  static constexpr Addr kNmHandler = 0x2200ULL;
  static constexpr Addr kGpHandler = 0x2400ULL;
  static constexpr Addr kMfHandler = 0x2600ULL;
  static constexpr Addr kXmHandler = 0x2700ULL;
  static constexpr Addr kFpDataPa = 0x0003'0000ULL;
};

void SetupFpPagingAndIdt(X86DiffEnv& e) {
  SetupPagingAndDescriptors(e, /*map_user_data=*/true);
  WriteIdtGate64(e.bus, PagingLayout::kIdtBase, 6U, FpExcHandlers::kUdHandler, 0x08U, 0x8EU);
  WriteIdtGate64(e.bus, PagingLayout::kIdtBase, 7U, FpExcHandlers::kNmHandler, 0x08U, 0x8EU);
  WriteIdtGate64(e.bus, PagingLayout::kIdtBase, 13U, FpExcHandlers::kGpHandler, 0x08U, 0x8EU);
  WriteIdtGate64(e.bus, PagingLayout::kIdtBase, 16U, FpExcHandlers::kMfHandler, 0x08U, 0x8EU);
  WriteIdtGate64(e.bus, PagingLayout::kIdtBase, 19U, FpExcHandlers::kXmHandler, 0x08U, 0x8EU);
}

// Emits a `MOV [R15 + disp], XMM` helper via `MOVDQU` so unaligned snapshots never fault.
void EmitStoreXmmSnapshot(X86Asm& a, int32_t disp, uint8_t xmm) {
  a.MovdquStore(X86Gpr::R15, disp, xmm);
}

// Emits `LDMXCSR [R15 + disp]`.
void EmitLoadMxcsr(X86Asm& a, int32_t disp) {
  a.Ldmxcsr(X86Gpr::R15, disp);
}

// =============================================================================
// Group 6: SSE / SSE2 / SSE3 / SSE4.1 Scalar & Packed FP Parity
// =============================================================================

TEST(X86IrVsJitDiffTest, SseScalarAndPackedFpParity) {
  constexpr uint32_t kF32QnanA = 0x7FC0'1234U;
  constexpr uint32_t kF32QnanB = 0x7FC0'5678U;
  constexpr uint32_t kF32Snan = 0x7F80'0042U;
  constexpr uint32_t kF32Indef = 0xFFC0'0000U;
  constexpr uint32_t kF32PosInf = 0x7F80'0000U;
  constexpr uint32_t kF32NegInf = 0xFF80'0000U;
  constexpr uint32_t kF32NegZero = 0x8000'0000U;
  constexpr uint32_t kF32Subnorm = 0x0000'0001U;
  constexpr uint32_t kF32MinNorm = 0x0080'0000U;

  constexpr uint64_t kF64QnanA = 0x7FF8'0000'0000'1234ULL;
  constexpr uint64_t kF64QnanB = 0x7FF8'0000'0000'5678ULL;
  constexpr uint64_t kF64Indef = 0xFFF8'0000'0000'0000ULL;
  constexpr uint64_t kF64PosInf = 0x7FF0'0000'0000'0000ULL;

  // 6a. Arithmetic, SQRT, MIN/MAX, RCP/RSQRT, ADDSUB/HADD/HSUB, ROUND, DP,
  //     and SSE3 duplicating moves across normal, subnormal, ±0, ±Inf, qNaN/sNaN.
  {
    // Non-overlapping 16B-aligned DRAM layout under kDataBase (0x8000).
    //   0x000..0x0FF: input f32/f64 vectors
    //   0x100..0x2FF: result snapshots (16B each)
    //   0x300..0x33F: MXCSR constants & STMXCSR snapshots
    X86Asm a;
    a.MovRegImm64(X86Gpr::R15, kDataBase);

    // Packed f32 ADD/SUB/MUL/DIV/SQRT on mixed lanes [normal, -0, +Inf, qNaN].
    a.MovapsLoad(0U, X86Gpr::R15, 0x000);
    a.MovapsLoad(1U, X86Gpr::R15, 0x010);
    a.Movaps(2U, 0U);
    a.Addps(2U, 1U);
    EmitStoreXmmSnapshot(a, 0x100, 2U);

    a.Movaps(2U, 0U);
    a.Simd0F(0U, 0x5CU, 2U, 1U);  // SUBPS
    EmitStoreXmmSnapshot(a, 0x110, 2U);

    a.Movaps(2U, 0U);
    a.Simd0F(0U, 0x59U, 2U, 1U);  // MULPS
    EmitStoreXmmSnapshot(a, 0x120, 2U);

    a.Movaps(2U, 0U);
    a.Simd0F(0U, 0x5EU, 2U, 1U);  // DIVPS (incl. 0/0 -> neg QNaN Indef)
    EmitStoreXmmSnapshot(a, 0x130, 2U);

    // Memory operand form of ADDPS + SQRTPS on [4.0, -1.0, +0.0, +Inf].
    a.MovapsLoad(2U, X86Gpr::R15, 0x020);
    a.Simd0FMem(0U, 0x58U, 2U, X86Gpr::R15, 0x030);  // ADDPS m128 (dst qNaN vs src qNaN)
    EmitStoreXmmSnapshot(a, 0x140, 2U);

    a.Simd0FMem(0U, 0x51U, 3U, X86Gpr::R15, 0x040);  // SQRTPS m128
    EmitStoreXmmSnapshot(a, 0x150, 3U);

    // Scalar SS preserving upper 96 bits of dst (snapshot every intermediate).
    a.MovapsLoad(4U, X86Gpr::R15, 0x000);
    a.Addss(4U, 1U);
    EmitStoreXmmSnapshot(a, 0x320, 4U);
    a.Subss(4U, 1U);
    EmitStoreXmmSnapshot(a, 0x330, 4U);
    a.Mulss(4U, 1U);
    EmitStoreXmmSnapshot(a, 0x340, 4U);
    a.Divss(4U, 1U);
    EmitStoreXmmSnapshot(a, 0x350, 4U);
    a.Sqrtss(4U, 3U);
    EmitStoreXmmSnapshot(a, 0x160, 4U);

    // MINPS / MAXPS: signed-zero tie, qNaN, sNaN -> operand 2 verbatim.
    a.MovapsLoad(5U, X86Gpr::R15, 0x050);
    a.MovapsLoad(6U, X86Gpr::R15, 0x060);
    a.Movaps(7U, 5U);
    a.Simd0F(0U, 0x5DU, 7U, 6U);  // MINPS
    EmitStoreXmmSnapshot(a, 0x170, 7U);
    a.Movaps(7U, 5U);
    a.Simd0F(0U, 0x5FU, 7U, 6U);  // MAXPS
    EmitStoreXmmSnapshot(a, 0x180, 7U);

    // MINSS / MAXSS scalar forms (separate snapshots so MAXSS does not mask MINSS).
    a.Movaps(7U, 5U);
    a.Simd0F(0xF3U, 0x5DU, 7U, 6U);  // MINSS
    EmitStoreXmmSnapshot(a, 0x360, 7U);
    a.Movaps(7U, 5U);
    a.Simd0F(0xF3U, 0x5FU, 7U, 6U);  // MAXSS
    EmitStoreXmmSnapshot(a, 0x190, 7U);

    // RCPSS / RCPPS / RSQRTSS / RSQRTPS.
    a.MovapsLoad(8U, X86Gpr::R15, 0x070);
    a.Simd0F(0U, 0x53U, 9U, 8U);      // RCPPS XMM9, XMM8
    a.Simd0F(0xF3U, 0x53U, 9U, 8U);   // RCPSS XMM9, XMM8
    EmitStoreXmmSnapshot(a, 0x1A0, 9U);
    a.Simd0F(0U, 0x52U, 10U, 8U);     // RSQRTPS XMM10, XMM8
    a.Simd0F(0xF3U, 0x52U, 10U, 8U);  // RSQRTSS XMM10, XMM8
    EmitStoreXmmSnapshot(a, 0x1B0, 10U);

    // Packed f64 ADD/SUB/MUL/DIV/SQRT/MIN/MAX + scalar SD (snapshot every op).
    a.MovapsLoad(11U, X86Gpr::R15, 0x080);
    a.MovapsLoad(12U, X86Gpr::R15, 0x090);
    a.Movapd(13U, 11U);
    a.Addpd(13U, 12U);
    EmitStoreXmmSnapshot(a, 0x1C0, 13U);
    a.Movapd(13U, 11U);
    a.Simd0F(0x66U, 0x5CU, 13U, 12U);  // SUBPD (Inf - Inf -> neg QNaN Indef)
    EmitStoreXmmSnapshot(a, 0x1D0, 13U);
    a.Movapd(13U, 11U);
    a.Simd0F(0x66U, 0x59U, 13U, 12U);  // MULPD
    EmitStoreXmmSnapshot(a, 0x370, 13U);
    a.Movapd(13U, 11U);
    a.Simd0F(0x66U, 0x5EU, 13U, 12U);  // DIVPD (Inf / Inf -> neg QNaN Indef)
    EmitStoreXmmSnapshot(a, 0x380, 13U);
    a.Simd0F(0x66U, 0x51U, 13U, 11U);  // SQRTPD
    EmitStoreXmmSnapshot(a, 0x1E0, 13U);
    a.Movapd(13U, 11U);
    a.Simd0F(0x66U, 0x5DU, 13U, 12U);  // MINPD
    EmitStoreXmmSnapshot(a, 0x390, 13U);
    a.Movapd(13U, 11U);
    a.Simd0F(0x66U, 0x5FU, 13U, 12U);  // MAXPD
    EmitStoreXmmSnapshot(a, 0x3A0, 13U);
    a.Movapd(13U, 11U);
    a.Addsd(13U, 12U);
    EmitStoreXmmSnapshot(a, 0x3B0, 13U);
    a.Movapd(13U, 11U);
    a.Subsd(13U, 12U);
    EmitStoreXmmSnapshot(a, 0x3C0, 13U);
    a.Movapd(13U, 11U);
    a.Mulsd(13U, 12U);
    EmitStoreXmmSnapshot(a, 0x3D0, 13U);
    a.Movapd(13U, 11U);
    a.Divsd(13U, 12U);
    EmitStoreXmmSnapshot(a, 0x3E0, 13U);
    a.Sqrtsd(13U, 11U);
    EmitStoreXmmSnapshot(a, 0x3F0, 13U);
    a.Movapd(13U, 11U);
    a.Simd0F(0xF2U, 0x5DU, 13U, 12U);  // MINSD
    EmitStoreXmmSnapshot(a, 0x400, 13U);
    a.Movapd(13U, 11U);
    a.Simd0F(0xF2U, 0x5FU, 13U, 12U);  // MAXSD
    EmitStoreXmmSnapshot(a, 0x1F0, 13U);

    // SSE3 ADDSUB / HADD / HSUB (PS & PD) + MOVSLDUP / MOVSHDUP / MOVDDUP.
    a.MovapsLoad(0U, X86Gpr::R15, 0x0A0);
    a.MovapsLoad(1U, X86Gpr::R15, 0x0B0);
    a.Movaps(2U, 0U);
    a.Simd0F(0xF2U, 0xD0U, 2U, 1U);  // ADDSUBPS
    EmitStoreXmmSnapshot(a, 0x200, 2U);
    a.Movaps(2U, 0U);
    a.Simd0F(0x66U, 0xD0U, 2U, 1U);  // ADDSUBPD
    EmitStoreXmmSnapshot(a, 0x210, 2U);
    a.Movaps(2U, 0U);
    a.Simd0F(0xF2U, 0x7CU, 2U, 1U);  // HADDPS
    EmitStoreXmmSnapshot(a, 0x220, 2U);
    a.Movaps(2U, 0U);
    a.Simd0F(0x66U, 0x7CU, 2U, 1U);  // HADDPD
    EmitStoreXmmSnapshot(a, 0x230, 2U);
    a.Movaps(2U, 0U);
    a.Simd0F(0xF2U, 0x7DU, 2U, 1U);  // HSUBPS
    EmitStoreXmmSnapshot(a, 0x240, 2U);
    a.Movaps(2U, 0U);
    a.Simd0F(0x66U, 0x7DU, 2U, 1U);                     // HSUBPD
    EmitStoreXmmSnapshot(a, 0x250, 2U);
    a.Simd0F(0xF3U, 0x12U, 3U, 0U);                     // MOVSLDUP
    a.Simd0F(0xF3U, 0x16U, 4U, 0U);                     // MOVSHDUP
    a.Simd0FMem(0xF2U, 0x12U, 5U, X86Gpr::R15, 0x0B0);  // MOVDDUP m64
    EmitStoreXmmSnapshot(a, 0x260, 3U);
    EmitStoreXmmSnapshot(a, 0x270, 4U);
    EmitStoreXmmSnapshot(a, 0x280, 5U);

    // SSE4.1 ROUND{SS,SD,PS,PD} including PE-suppress bit (imm8[3] = 1).
    EmitLoadMxcsr(a, 0x300);   // Clean MXCSR = 0x1F80
    a.MovapsLoad(6U, X86Gpr::R15, 0x0C0);
    a.Roundss(6U, 6U, 0x09U);  // floor(1.5f) = 1.0f + suppress PE
    a.Stmxcsr(X86Gpr::R15, 0x310);
    a.MovapsLoad(7U, X86Gpr::R15, 0x0C0);
    a.Roundss(7U, 7U, 0x02U);  // ceil(1.5f) = 2.0f (with PE allowed)
    EmitStoreXmmSnapshot(a, 0x410, 7U);
    a.MovapsLoad(7U, X86Gpr::R15, 0x0C0);
    a.Simd0F3A(0x66U, 0x08U, 8U, 7U, 0x01U);  // ROUNDPS floor
    a.Stmxcsr(X86Gpr::R15, 0x314);
    a.Simd0F3A(0x66U, 0x08U, 9U, 7U, 0x03U);  // ROUNDPS trunc
    a.MovapsLoad(10U, X86Gpr::R15, 0x0D0);
    a.MovapsLoad(11U, X86Gpr::R15, 0x0D0);
    a.Simd0F3A(0x66U, 0x0BU, 11U, 10U, 0x02U);                    // ROUNDSD ceil(-2.5) = -2.0
    EmitStoreXmmSnapshot(a, 0x420, 11U);
    a.Simd0F3AMem(0x66U, 0x09U, 12U, X86Gpr::R15, 0x0D0, 0x00U);  // ROUNDPD RN (mem)
    EmitStoreXmmSnapshot(a, 0x290, 6U);
    EmitStoreXmmSnapshot(a, 0x2A0, 8U);
    EmitStoreXmmSnapshot(a, 0x2B0, 9U);
    EmitStoreXmmSnapshot(a, 0x2C0, 12U);

    // SSE4.1 DPPS & DPPD.
    a.MovapsLoad(13U, X86Gpr::R15, 0x0A0);      // [1.0, 2.0, 3.0, 4.0]
    a.MovapsLoad(14U, X86Gpr::R15, 0x0B0);      // [5.0, 6.0, 7.0, 8.0]
    a.Simd0F3A(0x66U, 0x40U, 13U, 14U, 0xF5U);  // DPPS all 4 products -> lanes 0 & 2
    EmitStoreXmmSnapshot(a, 0x2D0, 13U);
    a.MovapsLoad(14U, X86Gpr::R15, 0x0D0);      // [-2.5, 3.25]
    a.Movapd(15U, 14U);
    a.Simd0F3A(0x66U, 0x41U, 15U, 14U, 0x33U);  // DPPD both products -> both lanes
    EmitStoreXmmSnapshot(a, 0x2E0, 15U);

    // Final clean MXCSR check + preserve distinct upper lanes in XMM11.
    a.MovapsLoad(11U, X86Gpr::R15, 0x0D0);
    a.Simd0F3A(0x66U, 0x0BU, 11U, 10U, 0x09U);  // ROUNDSD floor + suppress PE
    EmitStoreXmmSnapshot(a, 0x2F0, 11U);
    a.Hlt();

    CompareX86(
        [&](X86DiffEnv& e) {
          e.WriteBytes(kCodeBase, a.Bytes());
          e.Boot(kCodeBase);
          e.WriteF32x4(kDataBase + 0x000, F32Bits(3.5f), kF32NegZero, kF32PosInf, kF32QnanA);
          e.WriteF32x4(kDataBase + 0x010, F32Bits(1.25f), F32Bits(0.0f), kF32NegInf, kF32Subnorm);
          e.WriteF32x4(kDataBase + 0x020, kF32QnanA, F32Bits(1.0f), F32Bits(2.0f), F32Bits(3.0f));
          e.WriteF32x4(kDataBase + 0x030, kF32QnanB, F32Bits(4.0f), F32Bits(5.0f), F32Bits(6.0f));
          e.WriteF32x4(kDataBase + 0x040, F32Bits(4.0f), F32Bits(-1.0f), F32Bits(0.0f), kF32PosInf);
          e.WriteF32x4(kDataBase + 0x050, F32Bits(0.0f), kF32NegZero, kF32QnanA, kF32Snan);
          e.WriteF32x4(kDataBase + 0x060, kF32NegZero, F32Bits(0.0f), F32Bits(1.5f), F32Bits(2.5f));
          e.WriteF32x4(kDataBase + 0x070, F32Bits(4.0f), F32Bits(0.25f), F32Bits(0.0f),
                       F32Bits(-1.0f));
          e.WriteF64x2(kDataBase + 0x080, kF64PosInf, kF64QnanA);
          e.WriteF64x2(kDataBase + 0x090, kF64PosInf, kF64QnanB);
          e.WriteF32x4(kDataBase + 0x0A0, F32Bits(1.0f), F32Bits(2.0f), F32Bits(3.0f),
                       F32Bits(4.0f));
          e.WriteF32x4(kDataBase + 0x0B0, F32Bits(5.0f), F32Bits(6.0f), F32Bits(7.0f),
                       F32Bits(8.0f));
          e.WriteF32x4(kDataBase + 0x0C0, F32Bits(1.5f), F32Bits(-1.5f), F32Bits(2.75f),
                       F32Bits(-2.75f));
          e.WriteF64x2(kDataBase + 0x0D0, F64Bits(-2.5), F64Bits(3.25));
          e.WriteU32(kDataBase + 0x300, static_cast<uint32_t>(prism::kX86DefaultMxcsr));
        },
        [&](const X86DiffEnv& e) {
          // 0/0 -> negative QNaN Indefinite; sqrt(-1) -> negative QNaN Indefinite.
          EXPECT_EQ(e.ReadU32(kDataBase + 0x130 + 4), kF32Indef);
          EXPECT_EQ(e.ReadU32(kDataBase + 0x150 + 4), kF32Indef);
          // Scalar SS intermediates + upper lane preservation.
          EXPECT_EQ(e.ReadU32(kDataBase + 0x320 + 0), F32Bits(4.75f));
          EXPECT_EQ(e.ReadU32(kDataBase + 0x330 + 0), F32Bits(3.5f));
          EXPECT_EQ(e.ReadU32(kDataBase + 0x340 + 0), F32Bits(4.375f));
          EXPECT_EQ(e.ReadU32(kDataBase + 0x350 + 0), F32Bits(3.5f));
          EXPECT_EQ(e.ReadU32(kDataBase + 0x160 + 0), F32Bits(std::sqrt(2.0f)));
          EXPECT_EQ(e.ReadU32(kDataBase + 0x160 + 4), kF32NegZero);
          EXPECT_EQ(e.ReadU32(kDataBase + 0x160 + 8), kF32PosInf);
          EXPECT_EQ(e.ReadU32(kDataBase + 0x160 + 12), kF32QnanA);
          // Dst-first qNaN precedence (ADDPS qNaN_A + qNaN_B == qNaN_A).
          EXPECT_EQ(e.ReadU32(kDataBase + 0x140 + 0), kF32QnanA);
          EXPECT_EQ(e.ReadU64(kDataBase + 0x1C0 + 8), kF64QnanA);
          // Inf - Inf / Inf / Inf (f64) -> negative QNaN Indefinite; MULPD(+Inf,+Inf)=+Inf.
          EXPECT_EQ(e.ReadU64(kDataBase + 0x1D0 + 0), kF64Indef);
          EXPECT_EQ(e.ReadU64(kDataBase + 0x370 + 0), kF64PosInf);
          EXPECT_EQ(e.ReadU64(kDataBase + 0x380 + 0), kF64Indef);
          EXPECT_EQ(e.ReadU64(kDataBase + 0x390 + 8), kF64QnanB);
          EXPECT_EQ(e.ReadU64(kDataBase + 0x3C0 + 0), kF64Indef);
          // MINPS/MINSS tie (+0, -0) returns operand 2 (-0); (qNaN, 1.5) -> 1.5; (sNaN, 2.5)
          // -> 2.5.
          EXPECT_EQ(e.ReadU32(kDataBase + 0x170 + 0), kF32NegZero);
          EXPECT_EQ(e.ReadU32(kDataBase + 0x170 + 4), 0U);
          EXPECT_EQ(e.ReadU32(kDataBase + 0x170 + 8), F32Bits(1.5f));
          EXPECT_EQ(e.ReadU32(kDataBase + 0x170 + 12), F32Bits(2.5f));
          EXPECT_EQ(e.ReadU32(kDataBase + 0x360 + 0), kF32NegZero);
          EXPECT_EQ(e.ReadU32(kDataBase + 0x360 + 4), kF32NegZero);
          // RCP(4.0) ≈ 0.25, RSQRT(4.0) ≈ 0.5 within 12-bit tolerance.
          EXPECT_NEAR(BitsF32(e.ReadU32(kDataBase + 0x1A0 + 0)), 0.25f, 1e-3f);
          EXPECT_NEAR(BitsF32(e.ReadU32(kDataBase + 0x1B0 + 0)), 0.5f, 1e-3f);
          // ADDSUBPS: [1-5, 2+6, 3-7, 4+8] = [-4, 8, -4, 12].
          EXPECT_EQ(e.ReadU32(kDataBase + 0x200 + 0), F32Bits(-4.0f));
          EXPECT_EQ(e.ReadU32(kDataBase + 0x200 + 4), F32Bits(8.0f));
          EXPECT_EQ(e.ReadU32(kDataBase + 0x200 + 8), F32Bits(-4.0f));
          EXPECT_EQ(e.ReadU32(kDataBase + 0x200 + 12), F32Bits(12.0f));
          // HADDPS: [3, 7, 11, 15]. HSUBPS: [-1, -1, -1, -1].
          EXPECT_EQ(e.ReadU32(kDataBase + 0x220 + 0), F32Bits(3.0f));
          EXPECT_EQ(e.ReadU32(kDataBase + 0x220 + 12), F32Bits(15.0f));
          EXPECT_EQ(e.ReadU32(kDataBase + 0x240 + 0), F32Bits(-1.0f));
          // ROUNDSS with suppress-PE bit keeps MXCSR.PE == 0; ROUNDPS without it sets PE == 1.
          EXPECT_EQ(e.ReadU32(kDataBase + 0x310) & prism::kX86MxcsrPe, 0U);
          EXPECT_NE(e.ReadU32(kDataBase + 0x314) & prism::kX86MxcsrPe, 0U);
          EXPECT_EQ(e.ReadU32(kDataBase + 0x290 + 0), F32Bits(1.0f));
          EXPECT_EQ(e.ReadU32(kDataBase + 0x410 + 0), F32Bits(2.0f));
          EXPECT_EQ(e.ReadU32(kDataBase + 0x2A0 + 4), F32Bits(-2.0f));
          EXPECT_EQ(e.ReadU32(kDataBase + 0x2B0 + 12), F32Bits(-2.0f));
          EXPECT_EQ(e.ReadU64(kDataBase + 0x420 + 0), F64Bits(-2.0));
          EXPECT_EQ(e.ReadU64(kDataBase + 0x420 + 8), F64Bits(3.25));
          // DPPS: 1*5 + 2*6 + 3*7 + 4*8 = 70 in lanes 0 and 2, 0 in lanes 1 and 3.
          EXPECT_EQ(e.ReadU32(kDataBase + 0x2D0 + 0), F32Bits(70.0f));
          EXPECT_EQ(e.ReadU32(kDataBase + 0x2D0 + 4), 0U);
          EXPECT_EQ(e.ReadU32(kDataBase + 0x2D0 + 8), F32Bits(70.0f));
          EXPECT_EQ(e.ReadU32(kDataBase + 0x2D0 + 12), 0U);
          // DPPD: (-2.5)^2 + (3.25)^2 = 6.25 + 10.5625 = 16.8125.
          EXPECT_EQ(e.ReadU64(kDataBase + 0x2E0 + 0), F64Bits(16.8125));
          EXPECT_EQ(e.ReadU64(kDataBase + 0x2E0 + 8), F64Bits(16.8125));
          // ROUNDSD(-2.5, floor) = -3.0 preserving upper lane 3.25.
          EXPECT_EQ(e.ReadU64(kDataBase + 0x2F0 + 0), F64Bits(-3.0));
          EXPECT_EQ(e.ReadU64(kDataBase + 0x2F0 + 8), F64Bits(3.25));
        });
  }

  // 6b. All 4 MXCSR.RC modes, DAZ/FTZ, and HardFloat (PE=1) vs SoftFP (PE=0) parity.
  {
    X86Asm a;
    a.MovRegImm64(X86Gpr::R15, kDataBase);

    // Run identical normal f32/f64 ops under SoftFP (0x1F80) and HardFloat (0x1FA0).
    a.MovapsLoad(0U, X86Gpr::R15, 0x000);
    a.MovapsLoad(1U, X86Gpr::R15, 0x010);
    a.MovapsLoad(2U, X86Gpr::R15, 0x020);
    a.MovapsLoad(3U, X86Gpr::R15, 0x030);

    EmitLoadMxcsr(a, 0x100);  // 0x1F80 (SoftFP)
    a.Movaps(4U, 0U);
    a.Addps(4U, 1U);
    a.Simd0F(0U, 0x5EU, 4U, 1U);  // DIVPS
    a.Simd0F(0U, 0x51U, 4U, 4U);  // SQRTPS
    EmitStoreXmmSnapshot(a, 0x200, 4U);
    a.Movapd(5U, 2U);
    a.Addpd(5U, 3U);
    a.Simd0F(0x66U, 0x59U, 5U, 3U);  // MULPD
    a.Simd0F(0x66U, 0x5EU, 5U, 3U);  // DIVPD
    a.Simd0F(0x66U, 0x51U, 5U, 5U);  // SQRTPD
    EmitStoreXmmSnapshot(a, 0x210, 5U);

    EmitLoadMxcsr(a, 0x104);  // 0x1FA0 (HardFloat fast path: PE=1)
    a.Movaps(6U, 0U);
    a.Addps(6U, 1U);
    a.Simd0F(0U, 0x5EU, 6U, 1U);
    a.Simd0F(0U, 0x51U, 6U, 6U);
    EmitStoreXmmSnapshot(a, 0x220, 6U);
    a.Movapd(7U, 2U);
    a.Addpd(7U, 3U);
    a.Simd0F(0x66U, 0x59U, 7U, 3U);
    a.Simd0F(0x66U, 0x5EU, 7U, 3U);
    a.Simd0F(0x66U, 0x51U, 7U, 7U);
    EmitStoreXmmSnapshot(a, 0x230, 7U);

    // All 4 MXCSR.RC modes on 1.0 / 3.0 and -1.0 / 3.0.
    a.MovapsLoad(8U, X86Gpr::R15, 0x040);  // [1.0, -1.0, 1.0, -1.0]
    a.MovapsLoad(9U, X86Gpr::R15, 0x050);  // [3.0, 3.0, 3.0, 3.0]
    for (int i = 0; i < 4; ++i) {
      EmitLoadMxcsr(a, 0x110 + i * 4);
      a.Movaps(10U, 8U);
      a.Simd0F(0U, 0x5EU, 10U, 9U);  // DIVPS
      EmitStoreXmmSnapshot(a, 0x240 + i * 16, 10U);
    }

    // Subnormal without DAZ (DE=1, keeps subnormal) vs with DAZ (DE=0, flushes to 0).
    a.MovapsLoad(11U, X86Gpr::R15, 0x060);  // [subnorm, FLT_MIN, 0, 0]
    a.MovapsLoad(12U, X86Gpr::R15, 0x070);  // [0.0, 0.5, 0, 0]
    EmitLoadMxcsr(a, 0x100);                // 0x1F80 (no DAZ, no FTZ)
    a.Movaps(13U, 11U);
    a.Addss(13U, 12U);
    a.Stmxcsr(X86Gpr::R15, 0x130);
    EmitStoreXmmSnapshot(a, 0x280, 13U);  // snapshot subnormal before MULPS
    a.Simd0F(0U, 0x59U, 13U, 12U);        // MULPS: FLT_MIN * 0.5 -> subnormal 0x00400000
    EmitStoreXmmSnapshot(a, 0x2B0, 13U);

    EmitLoadMxcsr(a, 0x120);  // 0x1FC0 (DAZ=1)
    a.Movaps(14U, 11U);
    a.Addss(14U, 12U);
    a.Stmxcsr(X86Gpr::R15, 0x134);
    EmitStoreXmmSnapshot(a, 0x290, 14U);

    EmitLoadMxcsr(a, 0x124);        // 0x9F80 (FTZ=1)
    a.Movaps(15U, 11U);
    a.Simd0F(0U, 0x59U, 15U, 12U);  // MULPS: FLT_MIN * 0.5 -> flushed to +0.0
    a.Stmxcsr(X86Gpr::R15, 0x138);
    EmitStoreXmmSnapshot(a, 0x2A0, 15U);
    a.Hlt();

    CompareX86(
        [&](X86DiffEnv& e) {
          e.WriteBytes(kCodeBase, a.Bytes());
          e.Boot(kCodeBase);
          e.WriteF32x4(kDataBase + 0x000, F32Bits(10.5f), F32Bits(2.25f), F32Bits(7.125f),
                       F32Bits(100.0f));
          e.WriteF32x4(kDataBase + 0x010, F32Bits(3.0f), F32Bits(1.5f), F32Bits(2.5f),
                       F32Bits(7.0f));
          e.WriteF64x2(kDataBase + 0x020, F64Bits(123.456), F64Bits(9.87654321));
          e.WriteF64x2(kDataBase + 0x030, F64Bits(3.5), F64Bits(1.25));
          e.WriteF32x4(kDataBase + 0x040, F32Bits(1.0f), F32Bits(-1.0f), F32Bits(1.0f),
                       F32Bits(-1.0f));
          e.WriteF32x4(kDataBase + 0x050, F32Bits(3.0f), F32Bits(3.0f), F32Bits(3.0f),
                       F32Bits(3.0f));
          e.WriteF32x4(kDataBase + 0x060, kF32Subnorm, kF32MinNorm, 0U, 0U);
          e.WriteF32x4(kDataBase + 0x070, 0U, F32Bits(0.5f), 0U, 0U);
          e.WriteU32(kDataBase + 0x100, 0x1F80U);  // SoftFP RN
          e.WriteU32(kDataBase + 0x104, 0x1FA0U);  // HardFloat RN (PE=1)
          e.WriteU32(kDataBase + 0x110, 0x1F80U);  // RN
          e.WriteU32(kDataBase + 0x114, 0x3F80U);  // RDN
          e.WriteU32(kDataBase + 0x118, 0x5F80U);  // RUP
          e.WriteU32(kDataBase + 0x11C, 0x7F80U);  // RZ
          e.WriteU32(kDataBase + 0x120, 0x1FC0U);  // DAZ
          e.WriteU32(kDataBase + 0x124, 0x9F80U);  // FTZ
        },
        [&](const X86DiffEnv& e) {
          // SoftFP and HardFloat fast path must produce bit-identical results.
          EXPECT_EQ(e.ReadU64(kDataBase + 0x200), e.ReadU64(kDataBase + 0x220));
          EXPECT_EQ(e.ReadU64(kDataBase + 0x208), e.ReadU64(kDataBase + 0x228));
          EXPECT_EQ(e.ReadU64(kDataBase + 0x210), e.ReadU64(kDataBase + 0x230));
          EXPECT_EQ(e.ReadU64(kDataBase + 0x218), e.ReadU64(kDataBase + 0x238));
          // Rounding modes differ by 1 ULP on +1/3 and -1/3.
          const uint32_t pos_rdn = e.ReadU32(kDataBase + 0x250 + 0);
          const uint32_t pos_rup = e.ReadU32(kDataBase + 0x260 + 0);
          const uint32_t neg_rdn = e.ReadU32(kDataBase + 0x250 + 4);
          const uint32_t neg_rup = e.ReadU32(kDataBase + 0x260 + 4);
          const uint32_t pos_rz = e.ReadU32(kDataBase + 0x270 + 0);
          EXPECT_EQ(pos_rup, pos_rdn + 1U);
          EXPECT_EQ(pos_rz, pos_rdn);
          EXPECT_EQ(neg_rdn, neg_rup + 1U);  // negative magnitude increases toward -Inf
          // Non-DAZ keeps subnormal and sets DE; DAZ flushes to 0 with DE=0.
          EXPECT_EQ(e.ReadU32(kDataBase + 0x280 + 0), kF32Subnorm);
          EXPECT_NE(e.ReadU32(kDataBase + 0x130) & prism::kX86MxcsrDe, 0U);
          EXPECT_EQ(e.ReadU32(kDataBase + 0x2B0 + 4), 0x0040'0000U);
          EXPECT_EQ(e.ReadU32(kDataBase + 0x290 + 0), 0U);
          EXPECT_EQ(e.ReadU32(kDataBase + 0x134) & prism::kX86MxcsrDe, 0U);
          // FTZ flushes underflowing product to +0.0 and raises UE|PE.
          EXPECT_EQ(e.ReadU32(kDataBase + 0x2A0 + 4), 0U);
          EXPECT_NE(e.ReadU32(kDataBase + 0x138) & prism::kX86MxcsrUe, 0U);
          EXPECT_NE(e.ReadU32(kDataBase + 0x138) & prism::kX86MxcsrPe, 0U);
        });
  }

  // 6c. CMP* (predicates 0..7), COMI*/UCOMI* + Jcc/SETcc (ResetLazyCc), and CVT*.
  {
    X86Asm a;
    int32_t fslot = 0x50;  // kDataBase + 0x280..0x29F (disjoint from inputs/snapshots)
    a.MovRegImm64(X86Gpr::R15, kDataBase);

    // CMPPS / CMPPD across all 8 predicates 0..7 on (<, ==, >, unord).
    a.MovapsLoad(0U, X86Gpr::R15, 0x000);
    a.MovapsLoad(1U, X86Gpr::R15, 0x010);
    for (uint8_t pred = 0U; pred < 8U; ++pred) {
      a.Movaps(2U, 0U);
      a.Simd0F(0U, 0xC2U, 2U, 1U).EmitByte(pred);  // CMPPS
      EmitStoreXmmSnapshot(a, 0x100 + pred * 16, 2U);
    }
    a.Movaps(2U, 0U);
    a.Simd0F(0xF3U, 0xC2U, 2U, 1U).EmitByte(1U);  // CMPSS LT
    a.MovapsLoad(3U, X86Gpr::R15, 0x020);
    a.MovapsLoad(4U, X86Gpr::R15, 0x030);
    a.Simd0F(0x66U, 0xC2U, 3U, 4U).EmitByte(2U);  // CMPPD LE
    a.Simd0F(0xF2U, 0xC2U, 4U, 3U).EmitByte(3U);  // CMPSD UNORD
    EmitStoreXmmSnapshot(a, 0x180, 2U);
    EmitStoreXmmSnapshot(a, 0x190, 3U);
    EmitStoreXmmSnapshot(a, 0x1A0, 4U);

    // COMISS/UCOMISS/COMISD/UCOMISD preceded by dirty lazy CC and followed by SETcc + Jcc.
    EmitLoadMxcsr(a, 0x080);               // clean 0x1F80
    a.MovapsLoad(5U, X86Gpr::R15, 0x040);  // qNaN f32
    a.MovapsLoad(6U, X86Gpr::R15, 0x000);  // 1.0f
    a.AddImm(8U, X86Gpr::RAX, 1);          // dirty lazy CC
    a.Ucomiss(5U, 6U);                     // unordered, qNaN -> IE stays 0!
    a.Stmxcsr(X86Gpr::R15, 0x090);
    EmitSnapshotFlags(a, fslot++);
    a.Setcc(CC_P, X86Gpr::RBX);

    a.AddImm(8U, X86Gpr::RAX, 1);  // dirty lazy CC
    a.Comiss(5U, 6U);              // unordered, qNaN -> IE becomes 1!
    a.Stmxcsr(X86Gpr::R15, 0x094);
    EmitSnapshotFlags(a, fslot++);

    // Ordered SD compare: 1.0 < 2.0 -> CF=1, ZF=0, PF=0, Jcc CC_B must be taken.
    a.MovapsLoad(7U, X86Gpr::R15, 0x020);  // [1.0, 2.0]
    a.MovapsLoad(8U, X86Gpr::R15, 0x030);  // [2.0, qNaN]
    a.Xor(8U, X86Gpr::RCX, X86Gpr::RCX);   // dirty lazy CC (ZF=1, CF=0)
    a.Comisd(7U, 8U);                      // 1.0 < 2.0 -> CF=1, ZF=0
    const size_t jb_disp = a.Size() + 2U;
    a.JccRel32(CC_B, 0);
    a.MovRegImm32(X86Gpr::RCX, 0xBADU);
    const size_t jb_target = a.Size();
    EmitSnapshotFlags(a, fslot++);
    a.Ucomisd(7U, 7U);  // 1.0 == 1.0 -> ZF=1, CF=0, PF=0
    EmitSnapshotFlags(a, fslot++);

    // Full CVT* family including NaN / ±Inf / overflow signed integer indefinite.
    a.MovapsLoad(9U, X86Gpr::R15, 0x050);   // f32 [1.75, -2.5, 1e20, qNaN]
    a.MovapsLoad(10U, X86Gpr::R15, 0x060);  // f64 [2.75, -1e30]
    a.MovapsLoad(11U, X86Gpr::R15, 0x070);  // i32 [7, -9, 1000, -2000]

    a.Simd0F(0xF3U, 0x5AU, 12U, 9U);        // CVTSS2SD
    a.Simd0F(0xF2U, 0x5AU, 13U, 10U);       // CVTSD2SS
    a.Simd0F(0U, 0x5AU, 14U, 9U);           // CVTPS2PD
    a.Simd0F(0x66U, 0x5AU, 15U, 10U);       // CVTPD2PS
    EmitStoreXmmSnapshot(a, 0x1B0, 12U);
    EmitStoreXmmSnapshot(a, 0x1C0, 13U);
    EmitStoreXmmSnapshot(a, 0x1D0, 14U);
    EmitStoreXmmSnapshot(a, 0x1E0, 15U);

    a.Simd0F(0U, 0x5BU, 12U, 11U);     // CVTDQ2PS
    a.Simd0F(0x66U, 0x5BU, 13U, 9U);   // CVTPS2DQ (incl. overflow & qNaN -> INT32_MIN)
    a.Simd0F(0xF3U, 0x5BU, 14U, 9U);   // CVTTPS2DQ
    a.Simd0F(0xF3U, 0xE6U, 15U, 11U);  // CVTDQ2PD
    EmitStoreXmmSnapshot(a, 0x1F0, 12U);
    EmitStoreXmmSnapshot(a, 0x200, 13U);
    EmitStoreXmmSnapshot(a, 0x210, 14U);
    EmitStoreXmmSnapshot(a, 0x220, 15U);

    a.Simd0F(0xF2U, 0xE6U, 12U, 10U);  // CVTPD2DQ
    a.Simd0F(0x66U, 0xE6U, 13U, 10U);  // CVTTPD2DQ
    EmitStoreXmmSnapshot(a, 0x230, 12U);
    EmitStoreXmmSnapshot(a, 0x240, 13U);

    // Scalar GPR <-> XMM conversions (32-bit & 64-bit).
    a.MovRegImm64(X86Gpr::R8, 0xFFFF'FFFF'FFFF'FFBDU);       // -67
    a.Simd0F(0xF3U, 0x2AU, 14U, RegIdx(X86Gpr::R8), false);  // CVTSI2SS r32
    a.Cvtsi2sd(15U, X86Gpr::R8, true);                       // CVTSI2SD r64
    EmitStoreXmmSnapshot(a, 0x250, 14U);
    EmitStoreXmmSnapshot(a, 0x260, 15U);

    a.Simd0F(0xF3U, 0x2DU, RegIdx(X86Gpr::R9), 9U, false);   // CVTSS2SI r32 (1.75 -> 2)
    a.Simd0F(0xF3U, 0x2CU, RegIdx(X86Gpr::R10), 9U, false);  // CVTTSS2SI r32 (1.75 -> 1)
    a.Simd0F(0xF2U, 0x2DU, RegIdx(X86Gpr::R11), 10U, true);  // CVTSD2SI r64 (2.75 -> 3)
    a.Cvttsd2si(X86Gpr::R12, 10U, true);                     // CVTTSD2SI r64 (2.75 -> 2)
    // Convert qNaN f32 and -1e30 f64 (via shifted lane) -> INT32_MIN / INT64_MIN.
    a.Simd0F(0xF3U, 0x2CU, RegIdx(X86Gpr::R13), 5U, false);  // CVTTSS2SI qNaN -> 0x80000000
    a.Pshufd(10U, 10U, 0xEEU);                               // lane 0 = -1e30
    a.Cvttsd2si(X86Gpr::R14, 10U, true);                     // CVTTSD2SI -1e30 -> INT64_MIN
    a.Hlt();

    std::vector<uint8_t> code_6c = a.Bytes();
    WriteRel32(code_6c, jb_disp, jb_target);

    CompareX86(
        [&](X86DiffEnv& e) {
          e.WriteBytes(kCodeBase, code_6c);
          e.Boot(kCodeBase);
          e.WriteF32x4(kDataBase + 0x000, F32Bits(1.0f), F32Bits(2.0f), F32Bits(3.0f), kF32QnanA);
          e.WriteF32x4(kDataBase + 0x010, F32Bits(2.0f), F32Bits(2.0f), F32Bits(1.0f),
                       F32Bits(1.0f));
          e.WriteF64x2(kDataBase + 0x020, F64Bits(1.0), F64Bits(2.0));
          e.WriteF64x2(kDataBase + 0x030, F64Bits(2.0), kF64QnanA);
          e.WriteF32x4(kDataBase + 0x040, kF32QnanA, 0U, 0U, 0U);
          e.WriteF32x4(kDataBase + 0x050, F32Bits(1.75f), F32Bits(-2.5f), F32Bits(1e20f),
                       kF32QnanA);
          e.WriteF64x2(kDataBase + 0x060, F64Bits(2.75), F64Bits(-1e30));
          e.WriteF32x4(kDataBase + 0x070, 7U, static_cast<uint32_t>(-9), 1000U,
                       static_cast<uint32_t>(-2000));
          e.WriteU32(kDataBase + 0x080, 0x1F80U);
        },
        [&](const X86DiffEnv& e) {
          // CMPPS EQ (pred 0): [0, -1, 0, 0]. CMPPS UNORD (pred 3): [0, 0, 0, -1].
          EXPECT_EQ(e.ReadU32(kDataBase + 0x100 + 4), 0xFFFF'FFFFU);
          EXPECT_EQ(e.ReadU32(kDataBase + 0x100 + 0), 0U);
          EXPECT_EQ(e.ReadU32(kDataBase + 0x130 + 12), 0xFFFF'FFFFU);
          // UCOMISS with qNaN keeps IE == 0; COMISS with qNaN sets IE == 1.
          EXPECT_EQ(e.ReadU32(kDataBase + 0x090) & prism::kX86MxcsrIe, 0U);
          EXPECT_NE(e.ReadU32(kDataBase + 0x094) & prism::kX86MxcsrIe, 0U);
          EXPECT_EQ(e.Gpr(X86Gpr::RBX) & 0xFFULL, 1ULL);
          EXPECT_EQ(e.Gpr(X86Gpr::RCX), 0ULL);  // Jcc CC_B was taken after COMISD
          // CVTPS2DQ: [2, -2, INT32_MIN, INT32_MIN]. CVTTPS2DQ: [1, -2, INT32_MIN, INT32_MIN].
          EXPECT_EQ(e.ReadU32(kDataBase + 0x200 + 0), 2U);
          EXPECT_EQ(e.ReadU32(kDataBase + 0x200 + 4), static_cast<uint32_t>(-2));
          EXPECT_EQ(e.ReadU32(kDataBase + 0x200 + 8), 0x8000'0000U);
          EXPECT_EQ(e.ReadU32(kDataBase + 0x200 + 12), 0x8000'0000U);
          EXPECT_EQ(e.ReadU32(kDataBase + 0x210 + 0), 1U);
          // Scalar CVT*2SI results + signed integer indefinite values.
          EXPECT_EQ(e.Gpr(X86Gpr::R9), 2ULL);
          EXPECT_EQ(e.Gpr(X86Gpr::R10), 1ULL);
          EXPECT_EQ(e.Gpr(X86Gpr::R11), 3ULL);
          EXPECT_EQ(e.Gpr(X86Gpr::R12), 2ULL);
          EXPECT_EQ(e.Gpr(X86Gpr::R13), 0x8000'0000ULL);
          EXPECT_EQ(e.Gpr(X86Gpr::R14), 0x8000'0000'0000'0000ULL);
        });
  }
}

// =============================================================================
// Group 7: SIMD Packed Int, SSSE3, SSE4.1, SSE4.2 (`PCMP*STR*`), MOVBE & CRC32
// =============================================================================

TEST(X86IrVsJitDiffTest, SimdPackedIntSsse3Sse4AndCrc32Parity) {
  // 7a. Inline fast paths, memory moves (incl. unaligned LDDQU/MOVUPS),
  //     MOVLPS/MOVHPS, MOVNTI, PREFETCH, MOVBE, and CRC32 (8/16/32/64-bit).
  {
    X86Asm a;
    a.MovRegImm64(X86Gpr::R15, kDataBase);

    // Inline reg-reg moves & bitwise ops across XMM0..15.
    a.Movaps(8U, 0U);
    a.Movapd(9U, 1U);
    a.Simd0F(0U, 0x10U, 10U, 0U);     // MOVUPS reg
    EmitStoreXmmSnapshot(a, 0x190, 10U);
    a.Simd0F(0x66U, 0x10U, 11U, 1U);  // MOVUPD reg
    a.Movdqa(12U, 0U);
    a.Simd0F(0xF3U, 0x6FU, 13U, 1U);  // MOVDQU reg
    a.Movss(8U, 1U);                  // preserves [127:32]
    a.Movsd(9U, 0U);                  // preserves [127:64]
    a.MovdXmmFromGpr(14U, X86Gpr::RAX, false);
    a.MovdXmmFromGpr(15U, X86Gpr::RBX, true);
    a.MovqXmmLoad(10U, 15U);  // zeroes [127:64]

    a.Pxor(12U, 13U);
    a.Por(12U, 8U);
    a.Pand(12U, 9U);
    a.Pandn(12U, 10U);
    a.Xorps(11U, 12U);
    a.Simd0F(0U, 0x55U, 11U, 8U);     // ANDNPS
    a.Simd0F(0U, 0x56U, 11U, 9U);     // ORPS
    a.Simd0F(0x66U, 0x54U, 11U, 0U);  // ANDPD
    a.Simd0F(0x66U, 0x55U, 11U, 1U);  // ANDNPD
    a.Simd0F(0x66U, 0x56U, 11U, 8U);  // ORPD
    a.Simd0F(0x66U, 0x57U, 11U, 9U);  // XORPD

    // Memory loads/stores including unaligned MOVUPS/LDDQU, MOVLPS/HPS, MOVNT*.
    a.MovupsLoad(2U, X86Gpr::R15, 0x003);               // unaligned +3
    a.Simd0FMem(0xF2U, 0xF0U, 3U, X86Gpr::R15, 0x005);  // LDDQU unaligned +5
    a.MovupsStore(X86Gpr::R15, 0x103, 2U);
    a.MovdquStore(X86Gpr::R15, 0x125, 3U);
    a.Simd0FMem(0U, 0x12U, 4U, X86Gpr::R15, 0x020);       // MOVLPS load (preserves hi 64)
    a.Simd0FMem(0U, 0x16U, 4U, X86Gpr::R15, 0x028);       // MOVHPS load (preserves lo 64)
    a.Simd0FMem(0U, 0x13U, 4U, X86Gpr::R15, 0x140);       // MOVLPS store
    a.Simd0FMem(0U, 0x17U, 4U, X86Gpr::R15, 0x148);       // MOVHPS store
    a.Simd0FMem(0xF3U, 0x10U, 5U, X86Gpr::R15, 0x020);    // MOVSS mem load zeroes [127:32]
    a.Simd0FMem(0xF2U, 0x10U, 6U, X86Gpr::R15, 0x028);    // MOVSD mem load zeroes [127:64]
    a.Simd0FMem(0U, 0x2BU, 0U, X86Gpr::R15, 0x150);       // MOVNTPS
    a.Simd0FMem(0x66U, 0xE7U, 1U, X86Gpr::R15, 0x160);    // MOVNTDQ
    a.Simd0F38Mem(0x66U, 0x2AU, 7U, X86Gpr::R15, 0x160);  // MOVNTDQA
    a.Movnti(4U, X86Gpr::R15, 0x170, X86Gpr::RAX);
    a.Movnti(8U, X86Gpr::R15, 0x178, X86Gpr::RBX);
    a.Prefetch(0U, X86Gpr::R15, 0x000);
    a.Prefetch(1U, X86Gpr::R15, 0x040);

    // MOVBE 16/32/64-bit load & store.
    a.MovRegImm64(X86Gpr::R8, kSentinel);
    a.MovRegImm64(X86Gpr::R9, kSentinel);
    a.MovbeLoad(2U, X86Gpr::R8, X86Gpr::R15, 0x030);
    a.MovbeLoad(4U, X86Gpr::R9, X86Gpr::R15, 0x030);
    a.MovbeLoad(8U, X86Gpr::R10, X86Gpr::R15, 0x030);
    a.MovbeStore(2U, X86Gpr::R15, 0x180, X86Gpr::R8);
    a.MovbeStore(4U, X86Gpr::R15, 0x184, X86Gpr::R9);
    a.MovbeStore(8U, X86Gpr::R15, 0x188, X86Gpr::R10);

    // CRC32C 8/16/32/64-bit reg & mem forms.
    a.MovRegImm64(X86Gpr::R11, 0xFFFF'FFFF'FFFF'FFFFULL);
    a.Crc32Reg(4U, 1U, X86Gpr::R11, X86Gpr::RAX);
    a.Crc32Reg(4U, 2U, X86Gpr::R11, X86Gpr::RAX);
    a.Crc32Reg(4U, 4U, X86Gpr::R11, X86Gpr::RAX);
    a.Crc32Reg(8U, 8U, X86Gpr::R11, X86Gpr::RBX);
    a.Crc32Mem(4U, 1U, X86Gpr::R12, X86Gpr::R15, 0x030);
    a.Crc32Mem(4U, 2U, X86Gpr::R12, X86Gpr::R15, 0x032);
    a.Crc32Mem(4U, 4U, X86Gpr::R12, X86Gpr::R15, 0x034);
    a.Crc32Mem(8U, 8U, X86Gpr::R12, X86Gpr::R15, 0x030);
    a.Hlt();

    CompareX86(
        [&](X86DiffEnv& e) {
          e.WriteBytes(kCodeBase, a.Bytes());
          e.Boot(kCodeBase);
          e.SetGpr(X86Gpr::RAX, 0x1122'3344'5566'7788ULL);
          e.SetGpr(X86Gpr::RBX, 0xFEDC'BA98'7654'3210ULL);
          e.SetXmm(0U, 0x0102'0304'0506'0708ULL, 0x1112'1314'1516'1718ULL);
          e.SetXmm(1U, 0xA1A2'A3A4'A5A6'A7A8ULL, 0xB1B2'B3B4'B5B6'B7B8ULL);
          e.SetXmm(5U, kSentinel, kSentinel);
          e.SetXmm(6U, kSentinel, kSentinel);
          for (uint32_t i = 0U; i < 32U; ++i) {
            e.WriteBytes(kDataBase + i, std::vector<uint8_t>{static_cast<uint8_t>(0x10U + i)});
          }
          e.WriteU128(kDataBase + 0x020, 0x8877'6655'4433'2211ULL, 0xFFEF'DFCF'BFAF'9F8FULL);
          e.WriteU64(kDataBase + 0x030, 0x0123'4567'89AB'CDEFULL);
        },
        [&](const X86DiffEnv& e) {
          // MOVUPS reg-reg copied full 128-bit XMM0 before XMM10 reuse.
          EXPECT_EQ(e.ReadU64(kDataBase + 0x190), 0x0102'0304'0506'0708ULL);
          EXPECT_EQ(e.ReadU64(kDataBase + 0x198), 0x1112'1314'1516'1718ULL);
          // MOVSS mem load zeroes [127:32]; MOVSD mem load zeroes [127:64].
          EXPECT_EQ(e.XmmLo(5U), 0x4433'2211ULL);
          EXPECT_EQ(e.XmmHi(5U), 0ULL);
          EXPECT_EQ(e.XmmLo(6U), 0xFFEF'DFCF'BFAF'9F8FULL);
          EXPECT_EQ(e.XmmHi(6U), 0ULL);
          // MOVQ XMM10, XMM15 zeroes [127:64].
          EXPECT_EQ(e.XmmLo(10U), 0xFEDC'BA98'7654'3210ULL);
          EXPECT_EQ(e.XmmHi(10U), 0ULL);
          // MOVBE 16-bit preserves upper 48b; 32-bit zeroes upper 32b; 64-bit byte-swaps all 8B.
          EXPECT_EQ(e.Gpr(X86Gpr::R8), 0xDEAD'BEEF'CAFE'EFCDULL);
          EXPECT_EQ(e.Gpr(X86Gpr::R9), 0x0000'0000'EFCD'AB89ULL);
          EXPECT_EQ(e.Gpr(X86Gpr::R10), 0xEFCD'AB89'6745'2301ULL);
          EXPECT_EQ(e.ReadU64(kDataBase + 0x188), 0x0123'4567'89AB'CDEFULL);
          // Exact golden Castagnoli CRC32C values (zero-extended to 64 bits).
          EXPECT_EQ(e.Gpr(X86Gpr::R11), 0x168F'D0C4ULL);
          EXPECT_EQ(e.Gpr(X86Gpr::R12), 0x9E9A'52E9ULL);
        });
  }

  // 7b. Packed integer ALU, saturating ops, multiplies, avg/SAD/minpos,
  //     min/max, SSSE3 horizontal/sign/abs, compares, and shifts (incl. count >= width).
  {
    X86Asm a;
    a.MovRegImm64(X86Gpr::R15, kDataBase);

    auto bin_op = [&](uint8_t pref, uint8_t op, int32_t snap) {
      a.Movdqa(2U, 0U);
      a.Simd0F(pref, op, 2U, 1U);
      EmitStoreXmmSnapshot(a, snap, 2U);
    };
    auto bin_38 = [&](uint8_t op, int32_t snap) {
      a.Movdqa(2U, 0U);
      a.Simd0F38(0x66U, op, 2U, 1U);
      EmitStoreXmmSnapshot(a, snap, 2U);
    };

    a.MovdqaLoad(0U, X86Gpr::R15, 0x000);
    a.MovdqaLoad(1U, X86Gpr::R15, 0x010);

    // Wrapping & saturating adds/subs.
    bin_op(0x66U, 0xFCU, 0x100);  // PADDB
    bin_op(0x66U, 0xFDU, 0x110);  // PADDW
    bin_op(0x66U, 0xFEU, 0x120);  // PADDD
    bin_op(0x66U, 0xD4U, 0x130);  // PADDQ
    bin_op(0x66U, 0xECU, 0x140);  // PADDSB
    bin_op(0x66U, 0xEDU, 0x150);  // PADDSW
    bin_op(0x66U, 0xDCU, 0x160);  // PADDUSB
    bin_op(0x66U, 0xDDU, 0x170);  // PADDUSW
    bin_op(0x66U, 0xF8U, 0x180);  // PSUBB
    bin_op(0x66U, 0xF9U, 0x190);  // PSUBW
    bin_op(0x66U, 0xFAU, 0x1A0);  // PSUBD
    bin_op(0x66U, 0xFBU, 0x1B0);  // PSUBQ
    bin_op(0x66U, 0xE8U, 0x1C0);  // PSUBSB
    bin_op(0x66U, 0xE9U, 0x1D0);  // PSUBSW
    bin_op(0x66U, 0xD8U, 0x1E0);  // PSUBUSB
    bin_op(0x66U, 0xD9U, 0x1F0);  // PSUBUSW

    // Multiplies, avg, SAD, MPSADBW, PHMINPOSUW.
    bin_op(0x66U, 0xD5U, 0x200);              // PMULLW
    bin_op(0x66U, 0xE5U, 0x210);              // PMULHW
    bin_op(0x66U, 0xE4U, 0x220);              // PMULHUW
    bin_op(0x66U, 0xF4U, 0x230);              // PMULUDQ
    bin_38(0x28U, 0x240);                     // PMULDQ
    bin_38(0x40U, 0x250);                     // PMULLD
    bin_op(0x66U, 0xF5U, 0x260);              // PMADDWD
    bin_38(0x04U, 0x270);                     // PMADDUBSW
    bin_38(0x0BU, 0x280);                     // PMULHRSW
    bin_op(0x66U, 0xE0U, 0x290);              // PAVGB
    bin_op(0x66U, 0xE3U, 0x2A0);              // PAVGW
    bin_op(0x66U, 0xF6U, 0x2B0);              // PSADBW
    a.Movdqa(2U, 0U);
    a.Simd0F3A(0x66U, 0x42U, 2U, 1U, 0x05U);  // MPSADBW
    EmitStoreXmmSnapshot(a, 0x2C0, 2U);
    a.Simd0F38(0x66U, 0x41U, 3U, 0U);         // PHMINPOSUW
    EmitStoreXmmSnapshot(a, 0x2D0, 3U);

    // Min/Max (signed/unsigned byte/word/dword).
    bin_op(0x66U, 0xDAU, 0x2E0);  // PMINUB
    bin_op(0x66U, 0xEAU, 0x2F0);  // PMINSW
    bin_38(0x38U, 0x300);         // PMINSB
    bin_38(0x39U, 0x310);         // PMINSD
    bin_38(0x3AU, 0x320);         // PMINUW
    bin_38(0x3BU, 0x330);         // PMINUD
    bin_op(0x66U, 0xDEU, 0x340);  // PMAXUB
    bin_op(0x66U, 0xEEU, 0x350);  // PMAXSW
    bin_38(0x3CU, 0x360);         // PMAXSB
    bin_38(0x3DU, 0x370);         // PMAXSD
    bin_38(0x3EU, 0x380);         // PMAXUW
    bin_38(0x3FU, 0x390);         // PMAXUD

    // SSSE3 horizontal ALU, sign, abs.
    bin_38(0x01U, 0x3A0);              // PHADDW
    bin_38(0x02U, 0x3B0);              // PHADDD
    bin_38(0x03U, 0x3C0);              // PHADDSW
    bin_38(0x05U, 0x3D0);              // PHSUBW
    bin_38(0x06U, 0x3E0);              // PHSUBD
    bin_38(0x07U, 0x3F0);              // PHSUBSW
    bin_38(0x08U, 0x400);              // PSIGNB
    bin_38(0x09U, 0x410);              // PSIGNW
    bin_38(0x0AU, 0x420);              // PSIGND
    a.Simd0F38(0x66U, 0x1CU, 4U, 0U);  // PABSB
    a.Simd0F38(0x66U, 0x1DU, 5U, 0U);  // PABSW
    a.Simd0F38(0x66U, 0x1EU, 6U, 0U);  // PABSD
    EmitStoreXmmSnapshot(a, 0x430, 4U);
    EmitStoreXmmSnapshot(a, 0x440, 5U);
    EmitStoreXmmSnapshot(a, 0x450, 6U);

    // Compares (EQ/GT byte/word/dword/qword).
    bin_op(0x66U, 0x74U, 0x460);  // PCMPEQB
    bin_op(0x66U, 0x75U, 0x470);  // PCMPEQW
    bin_op(0x66U, 0x76U, 0x480);  // PCMPEQD
    bin_38(0x29U, 0x490);         // PCMPEQQ
    bin_op(0x66U, 0x64U, 0x4A0);  // PCMPGTB
    bin_op(0x66U, 0x65U, 0x4B0);  // PCMPGTW
    bin_op(0x66U, 0x66U, 0x4C0);  // PCMPGTD
    bin_38(0x37U, 0x4D0);         // PCMPGTQ

    // Shifts (reg & imm, incl. count >= lane width & byte shifts >= 16).
    a.MovdqaLoad(7U, X86Gpr::R15, 0x020);  // shift count = 5
    a.MovdqaLoad(8U, X86Gpr::R15, 0x030);  // shift count = 64 (>= width)
    a.Movdqa(9U, 0U);
    a.Simd0F(0x66U, 0xF1U, 9U, 7U);        // PSLLW reg
    a.Simd0F(0x66U, 0xD1U, 9U, 7U);        // PSRLW reg
    a.Simd0F(0x66U, 0xE1U, 9U, 7U);        // PSRAW reg
    EmitStoreXmmSnapshot(a, 0x4E0, 9U);
    a.Movdqa(10U, 0U);
    a.Simd0F(0x66U, 0xF2U, 10U, 7U);  // PSLLD reg
    a.Simd0F(0x66U, 0xD2U, 10U, 7U);  // PSRLD reg
    a.Simd0F(0x66U, 0xE2U, 10U, 7U);  // PSRAD reg
    EmitStoreXmmSnapshot(a, 0x4F0, 10U);
    a.Movdqa(11U, 0U);
    a.Simd0F(0x66U, 0xF3U, 11U, 7U);  // PSLLQ reg
    a.Simd0F(0x66U, 0xD3U, 11U, 7U);  // PSRLQ reg
    EmitStoreXmmSnapshot(a, 0x500, 11U);
    a.Movdqa(12U, 0U);
    a.Simd0F(0x66U, 0x72U, 2U, 12U).EmitByte(32U);  // PSRLD imm=32 -> 0
    EmitStoreXmmSnapshot(a, 0x510, 12U);
    a.Movdqa(13U, 0U);
    a.Simd0F(0x66U, 0x72U, 4U, 13U).EmitByte(35U);  // PSRAD imm=35 -> sign-filled
    EmitStoreXmmSnapshot(a, 0x520, 13U);
    a.Movdqa(14U, 0U);
    a.Simd0F(0x66U, 0x73U, 6U, 14U).EmitByte(64U);  // PSLLQ imm=64 -> 0
    EmitStoreXmmSnapshot(a, 0x530, 14U);
    a.Movdqa(15U, 0U);
    a.Pslldq(15U, 5U);
    a.Psrldq(15U, 3U);
    EmitStoreXmmSnapshot(a, 0x540, 15U);
    a.Movdqa(15U, 0U);
    a.Simd0F(0x66U, 0xE2U, 15U, 8U);  // PSRAD count=64 -> sign bits
    a.Hlt();

    CompareX86(
        [&](X86DiffEnv& e) {
          e.WriteBytes(kCodeBase, a.Bytes());
          e.Boot(kCodeBase);
          e.WriteU128(kDataBase + 0x000, 0x8000'7FFF'FF80'007FULL, 0x0003'0001'8000'0000ULL);
          e.WriteU128(kDataBase + 0x010, 0x8000'7FFF'0005'007FULL, 0xFFFF'FFFE'0000'0002ULL);
          e.WriteU128(kDataBase + 0x020, 5ULL, 0ULL);
          e.WriteU128(kDataBase + 0x030, 64ULL, 0ULL);
        },
        [&](const X86DiffEnv& e) {
          // PADDSB: byte 0 is 0x7F + 0x7F = 254 -> saturates to 0x7F (127).
          EXPECT_EQ(e.ReadU8(kDataBase + 0x140 + 0), 0x7FU);
          // PABSB of 0x80 (-128) at byte 2 and byte 7 wraps to 0x80; byte 5 (0x7F) stays 0x7F.
          EXPECT_EQ(e.ReadU8(kDataBase + 0x430 + 2), 0x80U);
          EXPECT_EQ(e.ReadU8(kDataBase + 0x430 + 5), 0x7FU);
          EXPECT_EQ(e.ReadU8(kDataBase + 0x430 + 7), 0x80U);
          // PSRLD count=32 -> 0; PSLLQ count=64 -> 0.
          EXPECT_EQ(e.ReadU64(kDataBase + 0x510), 0ULL);
          EXPECT_EQ(e.ReadU64(kDataBase + 0x518), 0ULL);
          EXPECT_EQ(e.ReadU64(kDataBase + 0x530), 0ULL);
          EXPECT_EQ(e.ReadU64(kDataBase + 0x538), 0ULL);
          // PSRAD count=35 on [0xFF80007F, 0x80007FFF, 0x80000000, 0x00030001].
          EXPECT_EQ(e.ReadU32(kDataBase + 0x520 + 0), 0xFFFF'FFFFU);
          EXPECT_EQ(e.ReadU32(kDataBase + 0x520 + 4), 0xFFFF'FFFFU);
          EXPECT_EQ(e.ReadU32(kDataBase + 0x520 + 8), 0xFFFF'FFFFU);
          EXPECT_EQ(e.ReadU32(kDataBase + 0x520 + 12), 0U);
          // PHMINPOSUW: min unsigned word in XMM0 is 0x0000 at index 4 -> low32 = 0x00040000.
          EXPECT_EQ(e.ReadU32(kDataBase + 0x2D0), 0x0004'0000U);
        });
  }

  // 7c. Shuffles, unpacks, packs, blends, PMOVSX/PMOVZX, PINSR/PEXTR/INSERTPS/EXTRACTPS,
  //     PMOVMSKB/MOVMSK*, PTEST (+Jcc), MASKMOVDQU, and PCMP{E,I}STR{M,I}.
  {
    X86Asm a;
    int32_t fslot = 0x48;  // kDataBase + 0x240..0x287 (disjoint from inputs/snapshots)
    a.MovRegImm64(X86Gpr::R15, kDataBase);

    a.MovdqaLoad(1U, X86Gpr::R15, 0x000);
    a.MovdqaLoad(2U, X86Gpr::R15, 0x010);
    a.MovdqaLoad(0U, X86Gpr::R15, 0x020);  // Blend mask in XMM0

    // Shuffles, unpacks, packs, PSHUFB, PALIGNR, blends.
    a.Movdqa(3U, 1U);
    a.Simd0F(0U, 0xC6U, 3U, 2U).EmitByte(0xB1U);     // SHUFPS
    a.Simd0F(0x66U, 0xC6U, 3U, 2U).EmitByte(0x02U);  // SHUFPD
    a.Simd0F(0U, 0x14U, 4U, 2U);                     // UNPCKLPS
    a.Simd0F(0U, 0x15U, 4U, 2U);                     // UNPCKHPS
    a.Simd0F(0x66U, 0x14U, 4U, 2U);                  // UNPCKLPD
    a.Simd0F(0x66U, 0x15U, 4U, 2U);                  // UNPCKHPD
    a.Simd0F(0x66U, 0x60U, 5U, 2U);                  // PUNPCKLBW
    a.Simd0F(0x66U, 0x61U, 5U, 2U);                  // PUNPCKLWD
    a.Simd0F(0x66U, 0x62U, 5U, 2U);                  // PUNPCKLDQ
    a.Simd0F(0x66U, 0x6CU, 5U, 2U);                  // PUNPCKLQDQ
    a.Simd0F(0x66U, 0x68U, 5U, 2U);                  // PUNPCKHBW
    a.Simd0F(0x66U, 0x69U, 5U, 2U);                  // PUNPCKHWD
    a.Simd0F(0x66U, 0x6AU, 5U, 2U);                  // PUNPCKHDQ
    a.Simd0F(0x66U, 0x6DU, 5U, 2U);                  // PUNPCKHQDQ
    a.Simd0F(0x66U, 0x63U, 6U, 2U);                  // PACKSSWB
    a.Simd0F(0x66U, 0x6BU, 6U, 2U);                  // PACKSSDW
    a.Simd0F(0x66U, 0x67U, 6U, 2U);                  // PACKUSWB
    a.Simd0F38(0x66U, 0x2BU, 6U, 2U);                // PACKUSDW
    a.Pshufd(7U, 1U, 0x1BU);
    a.Simd0F(0xF3U, 0x70U, 7U, 2U).EmitByte(0x4EU);  // PSHUFHW
    a.Simd0F(0xF2U, 0x70U, 7U, 1U).EmitByte(0xB4U);  // PSHUFLW
    a.Pshufb(7U, 2U);
    a.Palignr(7U, 1U, 5U);
    a.Movdqa(8U, 1U);
    a.Simd0F3A(0x66U, 0x0CU, 8U, 2U, 0x05U);  // BLENDPS
    a.Simd0F3A(0x66U, 0x0DU, 8U, 2U, 0x02U);  // BLENDPD
    a.Simd0F3A(0x66U, 0x0EU, 8U, 2U, 0x5AU);  // PBLENDW
    a.Simd0F38(0x66U, 0x14U, 8U, 2U);         // BLENDVPS (uses XMM0)
    a.Simd0F38(0x66U, 0x15U, 8U, 2U);         // BLENDVPD (uses XMM0)
    a.Simd0F38(0x66U, 0x10U, 8U, 2U);         // PBLENDVB (uses XMM0)
    EmitStoreXmmSnapshot(a, 0x100, 3U);
    EmitStoreXmmSnapshot(a, 0x110, 4U);
    EmitStoreXmmSnapshot(a, 0x120, 5U);
    EmitStoreXmmSnapshot(a, 0x130, 6U);
    EmitStoreXmmSnapshot(a, 0x140, 7U);
    EmitStoreXmmSnapshot(a, 0x150, 8U);

    // PMOVSX* / PMOVZX* (both reg & unaligned narrow memory forms, all snapshotted).
    a.Simd0F38(0x66U, 0x20U, 9U, 1U);                      // PMOVSXBW
    a.Simd0F38Mem(0x66U, 0x21U, 10U, X86Gpr::R15, 0x001);  // PMOVSXBD m32 unaligned
    a.Simd0F38Mem(0x66U, 0x22U, 11U, X86Gpr::R15, 0x002);  // PMOVSXBQ m16 unaligned
    a.Simd0F38(0x66U, 0x23U, 12U, 1U);                     // PMOVSXWD
    a.Simd0F38(0x66U, 0x24U, 13U, 1U);                     // PMOVSXWQ
    a.Simd0F38(0x66U, 0x25U, 14U, 1U);                     // PMOVSXDQ
    EmitStoreXmmSnapshot(a, 0x160, 9U);
    EmitStoreXmmSnapshot(a, 0x170, 10U);
    EmitStoreXmmSnapshot(a, 0x2A0, 11U);
    EmitStoreXmmSnapshot(a, 0x2B0, 12U);
    EmitStoreXmmSnapshot(a, 0x2C0, 13U);
    EmitStoreXmmSnapshot(a, 0x180, 14U);

    a.Simd0F38(0x66U, 0x30U, 9U, 1U);                      // PMOVZXBW
    a.Simd0F38(0x66U, 0x31U, 10U, 1U);                     // PMOVZXBD
    a.Simd0F38(0x66U, 0x32U, 11U, 1U);                     // PMOVZXBQ
    a.Simd0F38(0x66U, 0x33U, 12U, 1U);                     // PMOVZXWD
    a.Simd0F38(0x66U, 0x34U, 13U, 1U);                     // PMOVZXWQ
    a.Simd0F38Mem(0x66U, 0x35U, 15U, X86Gpr::R15, 0x003);  // PMOVZXDQ m64 unaligned
    EmitStoreXmmSnapshot(a, 0x190, 9U);
    EmitStoreXmmSnapshot(a, 0x2D0, 10U);
    EmitStoreXmmSnapshot(a, 0x2E0, 11U);
    EmitStoreXmmSnapshot(a, 0x2F0, 12U);
    EmitStoreXmmSnapshot(a, 0x300, 13U);
    EmitStoreXmmSnapshot(a, 0x1A0, 15U);

    // PINSR* / PEXTR* / EXTRACTPS / PMOVMSKB / MOVMSK*, then INSERTPS with zero-mask.
    a.MovRegImm64(X86Gpr::RAX, 0xCAFE'BABE'1234'5678ULL);
    a.Simd0F3A(0x66U, 0x20U, 9U, RegIdx(X86Gpr::RAX), 3U);         // PINSRB
    a.Simd0F(0x66U, 0xC4U, 9U, RegIdx(X86Gpr::RAX)).EmitByte(5U);  // PINSRW
    a.Simd0F3A(0x66U, 0x22U, 9U, RegIdx(X86Gpr::RAX), 2U, false);  // PINSRD
    a.Pinsrq(9U, X86Gpr::RAX, 1U);                                 // PINSRQ
    a.Simd0F3A(0x66U, 0x14U, 9U, RegIdx(X86Gpr::RBX), 3U);         // PEXTRB
    a.Simd0F(0x66U, 0xC5U, RegIdx(X86Gpr::RCX), 9U).EmitByte(5U);  // PEXTRW legacy
    a.StoreMem(8U, X86Gpr::R15, 0x310, X86Gpr::RCX);               // save before PCMPISTRI
    a.Simd0F3A(0x66U, 0x16U, 9U, RegIdx(X86Gpr::RDX), 2U, false);  // PEXTRD
    a.StoreMem(8U, X86Gpr::R15, 0x318, X86Gpr::RDX);               // save before PCMPESTRI/M
    a.Pextrq(X86Gpr::RSI, 9U, 1U);                                 // PEXTRQ
    a.Simd0F3AMem(0x66U, 0x17U, 9U, X86Gpr::R15, 0x1B0, 1U);       // EXTRACTPS m32
    a.Simd0F(0x66U, 0xD7U, RegIdx(X86Gpr::R8), 9U);                // PMOVMSKB
    a.Simd0F(0U, 0x50U, RegIdx(X86Gpr::R9), 9U);                   // MOVMSKPS
    a.Simd0F(0x66U, 0x50U, RegIdx(X86Gpr::R10), 9U);               // MOVMSKPD
    a.Simd0F3A(0x66U, 0x21U, 9U, 1U, 0x55U);                       // INSERTPS (zeroes lanes 0 & 2)
    EmitStoreXmmSnapshot(a, 0x320, 9U);

    // PTEST covering all 4 (ZF, CF) outcomes + Jcc verifying ResetLazyCc.
    a.Pxor(10U, 10U);
    a.MovdqaLoad(11U, X86Gpr::R15, 0x030);  // 0x0F0F...
    a.MovdqaLoad(12U, X86Gpr::R15, 0x040);  // 0xF0F0...
    a.AddImm(8U, X86Gpr::R11, 1);           // dirty lazy CC
    a.Ptest(11U, 10U);                      // ZF=1, CF=1
    EmitSnapshotFlags(a, fslot++);
    a.Ptest(11U, 12U);                      // ZF=1, CF=0 (disjoint, non-zero src)
    EmitSnapshotFlags(a, fslot++);
    a.Ptest(11U, 11U);                      // ZF=0, CF=1 (subset)
    EmitSnapshotFlags(a, fslot++);
    a.MovdqaLoad(13U, X86Gpr::R15, 0x050);  // 0xFFFF... -> (11 & 13) != 0 and (~11 & 13) != 0
    a.MovRegImm32(X86Gpr::R11, 0U);
    a.Ptest(11U, 13U);                      // ZF=0, CF=0
    const size_t ja_disp = a.Size() + 2U;
    a.JccRel32(CC_A, 0);                    // Above = (!CF && !ZF) -> taken
    a.MovRegImm32(X86Gpr::R11, 0xBADU);
    const size_t ja_target = a.Size();
    EmitSnapshotFlags(a, fslot++);

    // MASKMOVDQU writing selectively to pre-filled 0xAA buffer at [R15 + 0x1C0].
    a.LeaMem(X86Gpr::RDI, X86Gpr::R15, 0x1C0);
    a.Simd0F(0x66U, 0xF7U, 1U, 0U);  // MASKMOVDQU XMM1, mask XMM0

    // SSE4.2 PCMP{E,I}STR{M,I} across equal-any, ranges, equal-each, equal-ordered.
    a.MovdqaLoad(14U, X86Gpr::R15, 0x060);  // "abcd\0..."
    a.MovdqaLoad(15U, X86Gpr::R15, 0x070);  // "zzcdefgh\0..."
    a.Pcmpistri(14U, 15U, 0x00U);           // equal-any, byte, unsigned, LSB index
    a.StoreMem(8U, X86Gpr::R15, 0x200, X86Gpr::RCX);
    EmitSnapshotFlags(a, fslot++);

    a.Pcmpistri(14U, 15U, 0x0CU);  // equal-ordered ("abcd" absent in "zzcdefgh" -> 16)
    a.StoreMem(8U, X86Gpr::R15, 0x208, X86Gpr::RCX);
    EmitSnapshotFlags(a, fslot++);

    a.Simd0F3A(0x66U, 0x62U, 14U, 15U, 0x40U);  // PCMPISTRM unit-mask (writes XMM0)
    EmitStoreXmmSnapshot(a, 0x1D0, 0U);
    EmitSnapshotFlags(a, fslot++);

    a.MovRegImm32(X86Gpr::RAX, 4U);  // explicit len1 = 4
    a.MovRegImm32(X86Gpr::RDX, 8U);  // explicit len2 = 8
    a.Pcmpestri(14U, 15U, 0x08U);    // equal-each
    a.StoreMem(8U, X86Gpr::R15, 0x210, X86Gpr::RCX);
    EmitSnapshotFlags(a, fslot++);

    a.MovRegImm32(X86Gpr::RAX, static_cast<uint32_t>(-2));  // negative len -> clamped to 16
    a.MovRegImm32(X86Gpr::RDX, 6U);
    a.Simd0F3A(0x66U, 0x60U, 14U, 15U, 0x14U);  // PCMPESTRM ranges + neg polarity (writes XMM0)
    EmitStoreXmmSnapshot(a, 0x1E0, 0U);
    EmitSnapshotFlags(a, fslot++);
    a.Hlt();

    std::vector<uint8_t> code_7c = a.Bytes();
    WriteRel32(code_7c, ja_disp, ja_target);

    CompareX86(
        [&](X86DiffEnv& e) {
          e.WriteBytes(kCodeBase, code_7c);
          e.Boot(kCodeBase);
          e.WriteU128(kDataBase + 0x000, 0x8172'6354'4536'2718ULL, 0xFF00'807F'1234'5678ULL);
          e.WriteU128(kDataBase + 0x010, 0x8003'0281'0504'0706ULL, 0x0F0E'8D0C'0B0A'0908ULL);
          e.WriteU128(kDataBase + 0x020, 0x8000'8000'0000'8000ULL, 0x0080'0000'8080'0000ULL);
          e.WriteU128(kDataBase + 0x030, 0x0F0F'0F0F'0F0F'0F0FULL, 0x0F0F'0F0F'0F0F'0F0FULL);
          e.WriteU128(kDataBase + 0x040, 0xF0F0'F0F0'F0F0'F0F0ULL, 0xF0F0'F0F0'F0F0'F0F0ULL);
          e.WriteU128(kDataBase + 0x050, 0xFFFF'FFFF'FFFF'FFFFULL, 0xFFFF'FFFF'FFFF'FFFFULL);
          e.WriteBytes(kDataBase + 0x060, std::vector<uint8_t>{'a', 'b', 'c', 'd', 0, 0, 0, 0, 0, 0,
                                                               0, 0, 0, 0, 0, 0});
          e.WriteBytes(kDataBase + 0x070, std::vector<uint8_t>{'z', 'z', 'c', 'd', 'e', 'f', 'g',
                                                               'h', 0, 0, 0, 0, 0, 0, 0, 0});
          e.WriteBytes(kDataBase + 0x1C0, std::vector<uint8_t>(16U, 0xAAU));
        },
        [&](const X86DiffEnv& e) {
          // PTEST Jcc CC_A taken -> R11 == 0.
          EXPECT_EQ(e.Gpr(X86Gpr::R11), 0ULL);
          // MASKMOVDQU only overwrote bytes where mask bit 7 == 1 (indices 1, 5, 7, 10, 11, 14).
          EXPECT_EQ(e.ReadU8(kDataBase + 0x1C0 + 0), 0xAAU);
          EXPECT_EQ(e.ReadU8(kDataBase + 0x1C0 + 1), 0x27U);
          EXPECT_EQ(e.ReadU8(kDataBase + 0x1C0 + 2), 0xAAU);
          EXPECT_EQ(e.ReadU8(kDataBase + 0x1C0 + 7), 0x81U);
          // PCMPISTRI equal-any finds 'c' at index 2.
          EXPECT_EQ(e.ReadU64(kDataBase + 0x200), 2ULL);
          // PCMPISTRI equal-ordered ("abcd" not in "zzcdefgh") returns 16.
          EXPECT_EQ(e.ReadU64(kDataBase + 0x208), 16ULL);
          // PINSR*/PEXTR*/EXTRACTPS verified prior to INSERTPS zero-masking.
          EXPECT_EQ(e.Gpr(X86Gpr::RBX), 0x78ULL);
          EXPECT_EQ(e.ReadU64(kDataBase + 0x310), 0x1234ULL);
          EXPECT_EQ(e.ReadU64(kDataBase + 0x318), 0x1234'5678ULL);
          EXPECT_EQ(e.Gpr(X86Gpr::RSI), 0xCAFE'BABE'1234'5678ULL);
          EXPECT_EQ(e.ReadU32(kDataBase + 0x1B0), 0x0045'0036U);
          // INSERTPS imm=0x55 copies dword 1 of XMM1 into dword 1, zeroes dwords 0 & 2, keeps 3.
          EXPECT_EQ(e.ReadU32(kDataBase + 0x320 + 0), 0U);
          EXPECT_EQ(e.ReadU32(kDataBase + 0x320 + 4), 0x8172'6354U);
          EXPECT_EQ(e.ReadU32(kDataBase + 0x320 + 8), 0U);
          EXPECT_EQ(e.ReadU32(kDataBase + 0x320 + 12), 0xCAFE'BABEU);
        });
  }
}

// =============================================================================
// Group 8: 80-Bit `x87`, `FCW.PC`, `FPREM`/`FPREM1`, `FCMOVcc`, Transcendentals
// =============================================================================

TEST(X86IrVsJitDiffTest, X87Extended80BitAndTranscendentalsParity) {
  using prism::softfp::Float80;
  // Exact 80-bit constant: 1.0 + 2^-60 (unrepresentable in IEEE f64!).
  constexpr Float80 kOnePlus2m60{0x8000'0000'0000'0008ULL, 0x3FFFU};
  constexpr Float80 kTwoPow64{0x8000'0000'0000'0000ULL, 0x403FU};
  constexpr Float80 kTwoPow100{0x8000'0000'0000'0000ULL, 0x4063U};

  // 8a. 64-bit significand precision beyond f64, FCW.PC 24/53/64, arithmetic,
  //     FPREM/FPREM1, FSCALE/FXTRACT, FILD/FIST/FISTP/FISTTP/FBLD/FBSTP, constants.
  {
    X86Asm a;
    a.MovRegImm64(X86Gpr::R15, kDataBase);
    a.Fninit();

    // PC=64 (default 0x037F): 1.0 + 2^-60 preserves full 64-bit significand!
    a.Fld1();
    a.FldMem80(X86Gpr::R15, 0x000);  // 2^-60
    a.Faddp(1U);
    a.FstpMem80(X86Gpr::R15, 0x100);

    // PC=53 (0x027F): 1.0 + 2^-60 rounds to 1.0.
    a.Fldcw(X86Gpr::R15, 0x020);
    a.Fld1();
    a.FldMem80(X86Gpr::R15, 0x000);
    a.Faddp(1U);
    a.FstpMem80(X86Gpr::R15, 0x110);

    // PC=24 (0x007F): 1.0 + 2^-25 rounds to 1.0.
    a.Fldcw(X86Gpr::R15, 0x022);
    a.Fld1();
    a.FldMem80(X86Gpr::R15, 0x010);  // 2^-25
    a.Faddp(1U);
    a.FstpMem80(X86Gpr::R15, 0x120);

    // Restore PC=64 for remaining ops.
    a.Fldcw(X86Gpr::R15, 0x024);

    // FSUB/FSUBR/FMUL/FDIV/FDIVR/FSQRT/FCHS/FABS/FRNDINT.
    a.FldMem64(X86Gpr::R15, 0x030);  // 7.0
    a.FldMem64(X86Gpr::R15, 0x038);  // 2.0
    a.X87Reg(0xD8U, 0xE1U);          // FSUB ST(0), ST(1) -> -5.0
    a.X87Reg(0xD8U, 0xE9U);          // FSUBR ST(0), ST(1) -> 7 - (-5) = 12.0
    a.FmulSt0(1U);                   // 84.0
    a.X87Reg(0xD8U, 0xF1U);          // FDIV ST(0), ST(1) -> 12.0
    a.X87Reg(0xD8U, 0xF9U);          // FDIVR ST(0), ST(1) -> 7/12
    a.Fchs();
    a.Fabs();
    a.Fsqrt();
    a.Frndint();
    a.FstpMem64(X86Gpr::R15, 0x130);
    a.FstpSt(0U);

    // FPREM (13.0 mod 3.0 -> rem=1.0, q=4 -> Q2=1, Q1=0, Q0=0 -> C0=1,C3=0,C1=0)
    // and FPREM1 (13.0 mod 3.0 -> rem=1.0, q=4) + incomplete FPREM (2^100 mod 3.0 -> C2=1).
    a.FldMem64(X86Gpr::R15, 0x040);  // 3.0
    a.FldMem64(X86Gpr::R15, 0x048);  // 13.0
    a.Fprem();
    a.FnstswAx();
    a.StoreMem(2U, X86Gpr::R15, 0x140, X86Gpr::RAX);
    a.FstpMem64(X86Gpr::R15, 0x148);
    a.FldMem64(X86Gpr::R15, 0x048);  // 13.0
    a.Fprem1();
    a.FnstswAx();
    a.StoreMem(2U, X86Gpr::R15, 0x150, X86Gpr::RAX);
    a.FstpMem64(X86Gpr::R15, 0x158);
    a.FldMem80(X86Gpr::R15, 0x050);  // 2^100
    a.Fprem();
    a.FnstswAx();
    a.StoreMem(2U, X86Gpr::R15, 0x160, X86Gpr::RAX);
    a.FstpSt(0U);
    a.FstpSt(0U);

    // FSCALE (1.5 * 2^3 = 12.0) and FXTRACT (12.0 -> exp=3.0, sig=1.5).
    a.FldMem64(X86Gpr::R15, 0x040);  // 3.0
    a.FldMem64(X86Gpr::R15, 0x0A0);  // 1.5 (disjoint from 10-byte kTwoPow100 at 0x050..0x059)
    a.X87Reg(0xD9U, 0xFDU);          // FSCALE
    a.X87Reg(0xD9U, 0xF4U);          // FXTRACT -> ST(0)=1.5, ST(1)=3.0
    a.FstpMem64(X86Gpr::R15, 0x170);
    a.FstpMem64(X86Gpr::R15, 0x178);
    a.FstpSt(0U);

    // FILD / FIST / FISTP / FISTTP (truncating -2.9 -> -2!) / FBLD / FBSTP.
    a.FildMem16(X86Gpr::R15, 0x060);
    a.FistpMem32(X86Gpr::R15, 0x180);
    a.FildMem32(X86Gpr::R15, 0x064);
    a.FistpMem64(X86Gpr::R15, 0x188);
    a.FildMem64(X86Gpr::R15, 0x068);
    a.X87Mem(0xDFU, 2U, X86Gpr::R15, 0x190);  // FIST m16
    a.FistpMem64(X86Gpr::R15, 0x198);
    a.FldMem64(X86Gpr::R15, 0x070);           // -2.9
    a.FisttpMem64(X86Gpr::R15, 0x1A0);
    a.X87Mem(0xDFU, 4U, X86Gpr::R15, 0x080);  // FBLD tbyte (-123456789)
    a.X87Mem(0xDFU, 6U, X86Gpr::R15, 0x1B0);  // FBSTP tbyte

    // All 7 constants: FLD1, FLDL2T, FLDL2E, FLDPI, FLDLG2, FLDLN2, FLDZ.
    a.Fld1();
    a.X87Reg(0xD9U, 0xE9U);  // FLDL2T
    a.X87Reg(0xD9U, 0xEAU);  // FLDL2E
    a.Fldpi();
    a.X87Reg(0xD9U, 0xECU);  // FLDLG2
    a.X87Reg(0xD9U, 0xEDU);  // FLDLN2
    a.Fldz();
    a.Hlt();

    CompareX86(
        [&](X86DiffEnv& e) {
          e.WriteBytes(kCodeBase, a.Bytes());
          e.Boot(kCodeBase);
          e.WriteF80(kDataBase + 0x000, Float80{0x8000'0000'0000'0000ULL, 0x3FC3U});  // 2^-60
          e.WriteF80(kDataBase + 0x010, Float80{0x8000'0000'0000'0000ULL, 0x3FE6U});  // 2^-25
          e.WriteU16(kDataBase + 0x020, 0x027FU);                                     // PC=53
          e.WriteU16(kDataBase + 0x022, 0x007FU);                                     // PC=24
          e.WriteU16(kDataBase + 0x024, 0x037FU);                                     // PC=64
          e.WriteU64(kDataBase + 0x030, F64Bits(7.0));
          e.WriteU64(kDataBase + 0x038, F64Bits(2.0));
          e.WriteU64(kDataBase + 0x040, F64Bits(3.0));
          e.WriteU64(kDataBase + 0x048, F64Bits(13.0));
          e.WriteF80(kDataBase + 0x050, kTwoPow100);
          e.WriteU64(kDataBase + 0x0A0, F64Bits(1.5));
          e.WriteU16(kDataBase + 0x060, static_cast<uint16_t>(-1234));
          e.WriteU32(kDataBase + 0x064, static_cast<uint32_t>(-567890));
          e.WriteU64(kDataBase + 0x068, 42ULL);
          e.WriteU64(kDataBase + 0x070, F64Bits(-2.9));
          // Packed BCD for -123456789 (little-endian nibbles, sign byte 0x80).
          e.WriteBytes(kDataBase + 0x080, std::vector<uint8_t>{0x89, 0x67, 0x45, 0x23, 0x01, 0x00,
                                                               0x00, 0x00, 0x00, 0x80});
        },
        [&](const X86DiffEnv& e) {
          // 64-bit significand preserved under PC=64, rounded to 1.0 under PC=53 and PC=24.
          const Float80 p64 = e.ReadF80(kDataBase + 0x100);
          const Float80 p53 = e.ReadF80(kDataBase + 0x110);
          const Float80 p24 = e.ReadF80(kDataBase + 0x120);
          EXPECT_EQ(p64.mant, kOnePlus2m60.mant);
          EXPECT_EQ(p64.sign_exp, kOnePlus2m60.sign_exp);
          EXPECT_EQ(p53.mant, 0x8000'0000'0000'0000ULL);
          EXPECT_EQ(p24.mant, 0x8000'0000'0000'0000ULL);
          // FPREM(13, 3): rem=1.0, C2=0, Q2=1 (C0=1).
          const uint16_t prem_sw = e.ReadU16(kDataBase + 0x140);
          EXPECT_EQ(prem_sw & prism::kX86FswC2, 0U);
          EXPECT_NE(prem_sw & prism::kX86FswC0, 0U);
          EXPECT_EQ(e.ReadU64(kDataBase + 0x148), F64Bits(1.0));
          // Incomplete FPREM(2^100, 3): C2=1.
          EXPECT_NE(e.ReadU16(kDataBase + 0x160) & prism::kX86FswC2, 0U);
          // FXTRACT(12.0) -> sig=1.5, exp=3.0.
          EXPECT_EQ(e.ReadU64(kDataBase + 0x170), F64Bits(1.5));
          EXPECT_EQ(e.ReadU64(kDataBase + 0x178), F64Bits(3.0));
          // FISTTP(-2.9) truncates to -2 even under RN.
          EXPECT_EQ(e.ReadU64(kDataBase + 0x1A0), static_cast<uint64_t>(int64_t{-2}));
          // FBSTP round-trip matches -123456789 BCD encoding.
          EXPECT_EQ(e.ReadU8(kDataBase + 0x1B0 + 0), 0x89U);
          EXPECT_EQ(e.ReadU8(kDataBase + 0x1B0 + 4), 0x01U);
          EXPECT_EQ(e.ReadU8(kDataBase + 0x1B0 + 9), 0x80U);
        });
  }

  // 8b. FCOM/FUCOM/FTST/FXAM/FCOMI/FUCOMI + FCMOVcc (FlushLazyCc & ResetLazyCc).
  {
    X86Asm a;
    int32_t fslot = 0x30;  // kDataBase + 0x180..0x18F (disjoint from inputs/outputs)
    a.MovRegImm64(X86Gpr::R15, kDataBase);
    a.Fninit();

    // FXAM on empty, +0, -0, +normal, +Inf.
    a.X87Reg(0xD9U, 0xE5U);  // FXAM (empty -> C3=1, C2=0, C0=1)
    a.FnstswMem(X86Gpr::R15, 0x100);
    a.Fldz();
    a.Fchs();                // -0.0
    a.X87Reg(0xD9U, 0xE5U);  // FXAM (-0 -> C3=1, C2=0, C1=1, C0=0)
    a.FnstswMem(X86Gpr::R15, 0x102);
    a.X87Reg(0xD9U, 0xE4U);  // FTST (-0 == 0 -> C3=1, C2=0, C0=0)
    a.FnstswMem(X86Gpr::R15, 0x104);
    a.Fld1();
    a.X87Reg(0xD9U, 0xE5U);  // FXAM (+normal -> C3=0, C2=1, C1=0, C0=0)
    a.FnstswMem(X86Gpr::R15, 0x106);

    // FCOM / FUCOM / FUCOMPP.
    a.X87Reg(0xD8U, 0xD1U);  // FCOM ST(1) (1.0 > -0.0)
    a.FnstswMem(X86Gpr::R15, 0x108);
    a.X87Reg(0xDDU, 0xE1U);  // FUCOM ST(1)
    a.FnstswMem(X86Gpr::R15, 0x10A);
    a.X87Reg(0xDAU, 0xE9U);  // FUCOMPP

    // FCOMI / FUCOMI with dirty lazy CC -> verifies ResetLazyCc before SETcc/Jcc.
    a.FldMem64(X86Gpr::R15, 0x000);  // ST(1) = 5.0
    a.FldMem64(X86Gpr::R15, 0x008);  // ST(0) = 2.0
    a.AddImm(8U, X86Gpr::RBX, 1);    // dirty lazy CC
    a.Fcomi(1U);                     // 2.0 < 5.0 -> CF=1, ZF=0, PF=0
    EmitSnapshotFlags(a, fslot++);
    a.Setcc(CC_B, X86Gpr::RCX);

    // FCMOVB directly after integer CMP (live lazy CC -> verifies FlushLazyCc before FCMOVcc!).
    a.MovRegImm32(X86Gpr::RAX, 1U);
    a.CmpImm(8U, X86Gpr::RAX, 10);  // lazy CC: CF=1 (1 < 10)
    a.Fcmov(0U /*B*/, 1U);          // copies ST(1)=5.0 into ST(0)
    a.FstMem64(X86Gpr::R15, 0x110);

    a.Fucomip(1U);  // 5.0 == 5.0 -> ZF=1, CF=0, PF=0
    EmitSnapshotFlags(a, fslot++);
    a.Fcmov(1U /*E*/, 0U);
    a.FstpMem64(X86Gpr::R15, 0x118);
    a.Hlt();

    CompareX86(
        [&](X86DiffEnv& e) {
          e.WriteBytes(kCodeBase, a.Bytes());
          e.Boot(kCodeBase);
          e.WriteU64(kDataBase + 0x000, F64Bits(5.0));
          e.WriteU64(kDataBase + 0x008, F64Bits(2.0));
        },
        [&](const X86DiffEnv& e) {
          // FXAM empty: C3=1, C2=0, C0=1.
          const uint16_t fxam_empty = e.ReadU16(kDataBase + 0x100);
          EXPECT_NE(fxam_empty & prism::kX86FswC3, 0U);
          EXPECT_EQ(fxam_empty & prism::kX86FswC2, 0U);
          EXPECT_NE(fxam_empty & prism::kX86FswC0, 0U);
          // FCOMI set CF=1 -> SETB stored 1; FCMOVB after CMP(1, 10) copied 5.0.
          EXPECT_EQ(e.Gpr(X86Gpr::RCX) & 0xFFULL, 1ULL);
          EXPECT_EQ(e.ReadU64(kDataBase + 0x110), F64Bits(5.0));
          EXPECT_EQ(e.ReadU64(kDataBase + 0x118), F64Bits(5.0));
        });
  }

  // 8c. Transcendentals (incl. |x| >= 2^63 -> C2=1) and FNSAVE/FRSTOR/FNSTENV/FLDENV.
  {
    X86Asm a;
    a.MovRegImm64(X86Gpr::R15, kDataBase);
    a.Fninit();

    // sin(pi/6) = 0.5
    a.Fldpi();
    a.FildMem32(X86Gpr::R15, 0x000);  // 6
    a.X87Reg(0xDEU, 0xF9U);           // FDIVP -> pi/6
    a.Fsin();
    a.FstpMem64(X86Gpr::R15, 0x100);

    // cos(pi/3) = 0.5
    a.Fldpi();
    a.FildMem32(X86Gpr::R15, 0x004);  // 3
    a.X87Reg(0xDEU, 0xF9U);           // FDIVP -> pi/3
    a.Fcos();
    a.FstpMem64(X86Gpr::R15, 0x108);

    // fsincos(pi/4): ST(0)=cos, ST(1)=sin
    a.Fldpi();
    a.FildMem32(X86Gpr::R15, 0x008);  // 4
    a.X87Reg(0xDEU, 0xF9U);
    a.Fsincos();
    a.FstpMem64(X86Gpr::R15, 0x110);  // cos(pi/4)
    a.FstpMem64(X86Gpr::R15, 0x118);  // sin(pi/4)

    // fptan(pi/4): ST(0)=1.0, ST(1)=tan(pi/4)=1.0
    a.Fldpi();
    a.FildMem32(X86Gpr::R15, 0x008);
    a.X87Reg(0xDEU, 0xF9U);
    a.X87Reg(0xD9U, 0xF2U);  // FPTAN
    a.FstpMem64(X86Gpr::R15, 0x120);
    a.FstpMem64(X86Gpr::R15, 0x128);

    // fpatan(1.0, 1.0) = pi/4
    a.Fld1();
    a.Fld1();
    a.X87Reg(0xD9U, 0xF3U);  // FPATAN
    a.FstpMem64(X86Gpr::R15, 0x130);

    // fyl2x(1.0, 8.0) = 3.0; fyl2xp1(1.0, 0.5) = log2(1.5); f2xm1(0.5) = sqrt(2)-1.
    a.Fld1();
    a.FldMem64(X86Gpr::R15, 0x010);  // 8.0
    a.Fyl2x();
    a.FstpMem64(X86Gpr::R15, 0x138);

    a.Fld1();
    a.FldMem64(X86Gpr::R15, 0x018);  // 0.5
    a.X87Reg(0xD9U, 0xF9U);          // FYL2XP1
    a.FstpMem64(X86Gpr::R15, 0x140);

    a.FldMem64(X86Gpr::R15, 0x018);  // 0.5
    a.X87Reg(0xD9U, 0xF0U);          // F2XM1
    a.FstpMem64(X86Gpr::R15, 0x148);

    // Out-of-range |x| >= 2^63 sets C2=1 and leaves operand untouched.
    a.FldMem80(X86Gpr::R15, 0x020);  // 2^64
    a.Fsin();
    a.FnstswMem(X86Gpr::R15, 0x150);
    a.Fcos();
    a.FnstswMem(X86Gpr::R15, 0x152);
    a.Fsincos();
    a.FnstswMem(X86Gpr::R15, 0x154);
    a.X87Reg(0xD9U, 0xF2U);  // FPTAN
    a.FnstswMem(X86Gpr::R15, 0x156);

    // FNSTENV (28B) / FLDENV (28B) & FNSAVE (108B) / FRSTOR (108B).
    a.FldMem80(X86Gpr::R15, 0x030);           // push custom 80-bit value (ST(0))
    a.Fldcw(X86Gpr::R15, 0x040);              // custom FCW = 0x027F
    a.X87Mem(0xD9U, 6U, X86Gpr::R15, 0x200);  // FNSTENV (28B; masks exceptions in live FCW)
    a.X87Mem(0xD9U, 4U, X86Gpr::R15, 0x200);  // FLDENV (restores FCW=0x027F)
    a.Fnsave(X86Gpr::R15, 0x240);             // FNSAVE (108B; resets live FPU!)
    a.Fldz();
    a.Fld1();
    a.Frstor(X86Gpr::R15, 0x240);  // FRSTOR restores stack & FCW=0x027F
    a.Hlt();

    CompareX86(
        [&](X86DiffEnv& e) {
          e.WriteBytes(kCodeBase, a.Bytes());
          e.Boot(kCodeBase);
          e.WriteU32(kDataBase + 0x000, 6U);
          e.WriteU32(kDataBase + 0x004, 3U);
          e.WriteU32(kDataBase + 0x008, 4U);
          e.WriteU64(kDataBase + 0x010, F64Bits(8.0));
          e.WriteU64(kDataBase + 0x018, F64Bits(0.5));
          e.WriteF80(kDataBase + 0x020, kTwoPow64);
          e.WriteF80(kDataBase + 0x030, kOnePlus2m60);
          e.WriteU16(kDataBase + 0x040, 0x027FU);
        },
        [&](const X86DiffEnv& e) {
          EXPECT_NEAR(BitsF64(e.ReadU64(kDataBase + 0x100)), 0.5, 1e-12);
          EXPECT_NEAR(BitsF64(e.ReadU64(kDataBase + 0x108)), 0.5, 1e-12);
          EXPECT_NEAR(BitsF64(e.ReadU64(kDataBase + 0x110)), std::sqrt(0.5), 1e-12);
          EXPECT_NEAR(BitsF64(e.ReadU64(kDataBase + 0x118)), std::sqrt(0.5), 1e-12);
          EXPECT_EQ(e.ReadU64(kDataBase + 0x120), F64Bits(1.0));
          EXPECT_NEAR(BitsF64(e.ReadU64(kDataBase + 0x128)), 1.0, 1e-12);
          EXPECT_NEAR(BitsF64(e.ReadU64(kDataBase + 0x130)), std::atan(1.0), 1e-12);
          EXPECT_NEAR(BitsF64(e.ReadU64(kDataBase + 0x138)), 3.0, 1e-12);
          EXPECT_NEAR(BitsF64(e.ReadU64(kDataBase + 0x140)), std::log2(1.5), 1e-12);
          EXPECT_NEAR(BitsF64(e.ReadU64(kDataBase + 0x148)), std::sqrt(2.0) - 1.0, 1e-12);
          // Out-of-range |x| = 2^64 sets C2=1 on FSIN/FCOS/FSINCOS/FPTAN.
          EXPECT_NE(e.ReadU16(kDataBase + 0x150) & prism::kX86FswC2, 0U);
          EXPECT_NE(e.ReadU16(kDataBase + 0x152) & prism::kX86FswC2, 0U);
          EXPECT_NE(e.ReadU16(kDataBase + 0x154) & prism::kX86FswC2, 0U);
          EXPECT_NE(e.ReadU16(kDataBase + 0x156) & prism::kX86FswC2, 0U);
          // FRSTOR restored custom FCW and exact 80-bit value at ST(0).
          const prism::X86FpuState& fpu = e.x86->SysRegs().Fpu();
          EXPECT_EQ(fpu.fcw, 0x027FU);
          EXPECT_EQ(fpu.ConstSt(0U).mant, kOnePlus2m60.mant);
          EXPECT_EQ(fpu.ConstSt(0U).sign_exp, kOnePlus2m60.sign_exp);
          EXPECT_EQ(fpu.ConstSt(1U).mant, kTwoPow64.mant);
          EXPECT_EQ(fpu.ConstSt(1U).sign_exp, kTwoPow64.sign_exp);
        });
  }
}

// =============================================================================
// Group 9: MMX Aliasing, `EMMS`, Hybrid Conversions & 512B `FXSAVE64`/`FXRSTOR64`
// =============================================================================

TEST(X86IrVsJitDiffTest, MmxAliasingEmmsAndFxsaveFxrstorParity) {
  // 9a. MM0..7 <-> ST(0..7) physical aliasing, MMX ops, EMMS, MOVQ2DQ/MOVDQ2Q,
  //     CVTPI2P*/CVTP*2PI, and LDMXCSR/STMXCSR.
  {
    X86Asm a;
    a.MovRegImm64(X86Gpr::R15, kDataBase);
    a.Fninit();

    // Push x87 value so TOP != 0 (TOP=7), then enter MMX via MOVQ MM0, RAX.
    a.Fld1();
    a.MovRegImm64(X86Gpr::RAX, 0x0807'0605'0403'0201ULL);
    a.MovRegImm64(X86Gpr::RBX, 0x0005'0006'0007'0008ULL);
    a.MovqMmFromGpr(0U, X86Gpr::RAX);  // forces TOP=0, ftw_abridged=0xFF, sign_exp=0xFFFF
    a.MovqMmFromGpr(1U, X86Gpr::RBX);
    a.MovqMmLoad(2U, X86Gpr::R15, 0x000);
    a.PadddMm(0U, 2U);
    a.Simd0F(0U, 0xD5U, 1U, 2U);                  // PMULLW mm1, mm2
    a.Simd0F(0U, 0x70U, 3U, 0U).EmitByte(0x1BU);  // PSHUFW mm3, mm0, 0x1B
    a.Simd0F(0U, 0x6FU, 4U, 0U);                  // MOVQ mm4, mm0 (non-zero src for PSHUFB)
    a.Simd0F38(0U, 0x00U, 4U, 1U);                // PSHUFB mm4, mm1
    a.Simd0F(0U, 0x6FU, 5U, 1U);                  // MOVQ mm5, mm1 (non-zero dst for PALIGNR)
    a.Simd0F3A(0U, 0x0FU, 5U, 0U, 3U);            // PALIGNR mm5, mm0, 3
    a.MovqMmStore(X86Gpr::R15, 0x100, 0U);
    a.MovqMmStore(X86Gpr::R15, 0x130, 1U);
    a.MovqMmStore(X86Gpr::R15, 0x138, 3U);
    a.MovqMmStore(X86Gpr::R15, 0x140, 4U);
    a.MovqMmStore(X86Gpr::R15, 0x148, 5U);

    // MASKMOVQ writing masked-on bytes to pre-filled 0xCC buffer at [R15 + 0x110].
    a.MovqMmLoad(6U, X86Gpr::R15, 0x008);  // mask: bytes 0, 3, 7 have sign bit set
    a.LeaMem(X86Gpr::RDI, X86Gpr::R15, 0x110);
    a.Simd0F(0U, 0xF7U, 0U, 6U);           // MASKMOVQ mm0, mm6

    // MOVQ2DQ / MOVDQ2Q and hybrid MMX <-> XMM FP conversions (snapshot before EMMS).
    a.Simd0F(0xF3U, 0xD6U, 0U, 0U);  // MOVQ2DQ XMM0, MM0
    a.Simd0F(0xF2U, 0xD6U, 7U, 0U);  // MOVDQ2Q MM7, XMM0
    a.Simd0F(0U, 0x2AU, 1U, 7U);     // CVTPI2PS XMM1, MM7
    a.Simd0F(0x66U, 0x2AU, 2U, 7U);  // CVTPI2PD XMM2, MM7
    a.Simd0F(0U, 0x2DU, 3U, 1U);     // CVTPS2PI MM3, XMM1
    a.Simd0F(0x66U, 0x2DU, 4U, 2U);  // CVTPD2PI MM4, XMM2
    a.MovqMmStore(X86Gpr::R15, 0x150, 3U);
    a.MovqMmStore(X86Gpr::R15, 0x158, 4U);

    // Capture ST(0) metadata right before EMMS, then run EMMS and fill 8 x87 slots.
    a.FnstswMem(X86Gpr::R15, 0x120);
    a.Emms();
    for (int i = 0; i < 8; ++i) {
      a.Fld1();
    }
    a.FnstswMem(X86Gpr::R15, 0x122);  // must have SF=0 (no stack overflow after EMMS!)

    // LDMXCSR / STMXCSR round-trip.
    EmitLoadMxcsr(a, 0x010);
    a.Stmxcsr(X86Gpr::R15, 0x124);
    a.Hlt();

    CompareX86(
        [&](X86DiffEnv& e) {
          e.WriteBytes(kCodeBase, a.Bytes());
          e.Boot(kCodeBase);
          e.WriteU64(kDataBase + 0x000, 0x0101'0101'0101'0101ULL);
          e.WriteU64(kDataBase + 0x008, 0x8000'0000'8000'0080ULL);
          e.WriteU32(kDataBase + 0x010, 0x5F81U);
          e.WriteU64(kDataBase + 0x110, 0xCCCC'CCCC'CCCC'CCCCULL);
        },
        [&](const X86DiffEnv& e) {
          // TOP was reset to 0 on MMX entry.
          EXPECT_EQ((e.ReadU16(kDataBase + 0x120) >> prism::kX86FswTopShift) & 7U, 0U);
          // PADDD / PMULLW / PSHUFW / PSHUFB / PALIGNR results stored before EMMS.
          EXPECT_EQ(e.ReadU64(kDataBase + 0x100), 0x0908'0706'0504'0302ULL);
          EXPECT_EQ(e.ReadU64(kDataBase + 0x130), 0x0505'0606'0707'0808ULL);
          EXPECT_EQ(e.ReadU64(kDataBase + 0x138), 0x0302'0504'0706'0908ULL);
          EXPECT_EQ(e.ReadU64(kDataBase + 0x140), 0x0707'0808'0909'0202ULL);
          EXPECT_EQ(e.ReadU64(kDataBase + 0x148), 0x0708'0809'0807'0605ULL);
          // Hybrid MMX <-> XMM FP conversions (CVTPI2PS/PD and CVTPS/PD2PI).
          const int32_t i0 = static_cast<int32_t>(0x0504'0302U);
          const int32_t i1 = static_cast<int32_t>(0x0908'0706U);
          EXPECT_EQ(XmmF32Lane(e, 1U, 0U), F32Bits(static_cast<float>(i0)));
          EXPECT_EQ(XmmF32Lane(e, 1U, 1U), F32Bits(static_cast<float>(i1)));
          EXPECT_EQ(e.XmmLo(2U), F64Bits(static_cast<double>(i0)));
          EXPECT_EQ(e.XmmHi(2U), F64Bits(static_cast<double>(i1)));
          EXPECT_EQ(e.ReadU32(kDataBase + 0x150),
                    static_cast<uint32_t>(static_cast<int32_t>(static_cast<float>(i0))));
          EXPECT_EQ(e.ReadU32(kDataBase + 0x154),
                    static_cast<uint32_t>(static_cast<int32_t>(static_cast<float>(i1))));
          EXPECT_EQ(e.ReadU32(kDataBase + 0x158), static_cast<uint32_t>(i0));
          EXPECT_EQ(e.ReadU32(kDataBase + 0x15C), static_cast<uint32_t>(i1));
          // MASKMOVQ updated only bytes 0, 3, and 7.
          EXPECT_EQ(e.ReadU8(kDataBase + 0x110 + 0), 0x02U);
          EXPECT_EQ(e.ReadU8(kDataBase + 0x110 + 1), 0xCCU);
          EXPECT_EQ(e.ReadU8(kDataBase + 0x110 + 3), 0x05U);
          EXPECT_EQ(e.ReadU8(kDataBase + 0x110 + 7), 0x09U);
          // MOVQ2DQ zeroed upper 64 bits of XMM0.
          EXPECT_EQ(e.XmmLo(0U), 0x0908'0706'0504'0302ULL);
          EXPECT_EQ(e.XmmHi(0U), 0ULL);
          // After EMMS, pushing 8 FLD1s succeeds with SF == 0 and ftw_abridged == 0xFF.
          EXPECT_EQ(e.ReadU16(kDataBase + 0x122) & prism::kX86FswSf, 0U);
          EXPECT_EQ(e.x86->SysRegs().Fpu().ftw_abridged, 0xFFU);
          EXPECT_EQ(e.ReadU32(kDataBase + 0x124), 0x5F81U);
        });
  }

  // 9b. 512-byte FXSAVE64 / FXRSTOR64 round-trip explicitly clobbering R7/R6 via FLDZ
  //     after FNINIT before FXRSTOR64.
  {
    using prism::softfp::Float80;
    constexpr Float80 kValR7{0xC000'0000'0000'0001ULL, 0x4002U};
    constexpr Float80 kValR6{0x9876'5432'10FE'DCBAULL, 0x3FFEU};
    constexpr Float80 kValR5{0xF0E1'D2C3'B4A5'9687ULL, 0xC010U};

    X86Asm a;
    a.MovRegImm64(X86Gpr::R15, kDataBase);
    a.Fninit();

    // Load all 16 distinct XMM0..15 registers from [R15 + 0x000..0x0FF].
    for (uint8_t i = 0U; i < 16U; ++i) {
      a.MovapsLoad(i, X86Gpr::R15, static_cast<int32_t>(i * 16));
    }
    // Load distinct MXCSR (0x3F83: RDN + IE|DE) and FCW (0x027F).
    EmitLoadMxcsr(a, 0x100);
    a.Fldcw(X86Gpr::R15, 0x104);

    // Push 3 distinct 80-bit values -> TOP = 5 (R7=kValR7, R6=kValR6, R5=kValR5).
    a.FldMem80(X86Gpr::R15, 0x110);  // R7
    a.FldMem80(X86Gpr::R15, 0x120);  // R6
    a.FldMem80(X86Gpr::R15, 0x130);  // R5 (also sets non-zero fop/fip/fdp!)

    // FXSAVE64 into 16B-aligned buffer at [R15 + 0x200..0x3FF].
    a.Fxsave(X86Gpr::R15, 0x200, /*is_64=*/true);

    // Clobber all XMM0..15, MXCSR, and x87 state — explicitly clobber R7 and R6 via FLDZ
    // after FNINIT before FXRSTOR64!
    for (uint8_t i = 0U; i < 16U; ++i) {
      a.Pxor(i, i);
    }
    EmitLoadMxcsr(a, 0x108);  // 0x1F80
    a.Fninit();
    a.Fldz();                 // clobbers physical R7
    a.Fldz();                 // clobbers physical R6

    // Restore full state with FXRSTOR64.
    a.Fxrstor(X86Gpr::R15, 0x200, /*is_64=*/true);
    a.Hlt();

    CompareX86(
        [&](X86DiffEnv& e) {
          e.WriteBytes(kCodeBase, a.Bytes());
          e.Boot(kCodeBase);
          for (uint8_t i = 0U; i < 16U; ++i) {
            const uint64_t lo = 0x1000'0000'0000'0000ULL | (uint64_t{i} * 0x0101'0101ULL);
            const uint64_t hi = 0xA000'0000'0000'0000ULL | (uint64_t{i} * 0x1111'0001ULL);
            e.WriteU128(kDataBase + i * 16U, lo, hi);
          }
          e.WriteU32(kDataBase + 0x100, 0x3F83U);
          e.WriteU16(kDataBase + 0x104, 0x027FU);
          e.WriteU32(kDataBase + 0x108, 0x1F80U);
          e.WriteF80(kDataBase + 0x110, kValR7);
          e.WriteF80(kDataBase + 0x120, kValR6);
          e.WriteF80(kDataBase + 0x130, kValR5);
        },
        [&](const X86DiffEnv& e) {
          for (uint8_t i = 0U; i < 16U; ++i) {
            const uint64_t lo = 0x1000'0000'0000'0000ULL | (uint64_t{i} * 0x0101'0101ULL);
            const uint64_t hi = 0xA000'0000'0000'0000ULL | (uint64_t{i} * 0x1111'0001ULL);
            EXPECT_EQ(e.XmmLo(i), lo) << "XMM" << static_cast<int>(i) << " lo";
            EXPECT_EQ(e.XmmHi(i), hi) << "XMM" << static_cast<int>(i) << " hi";
          }
          EXPECT_EQ(prism::X86Mxcsr(e.ctx.cpu), 0x3F83ULL);
          const prism::X86FpuState& fpu = e.x86->SysRegs().Fpu();
          EXPECT_EQ(fpu.fcw, 0x027FU);
          EXPECT_EQ(fpu.Top(), 5U);
          EXPECT_EQ(fpu.ftw_abridged, 0xE0U);  // R7, R6, R5 occupied
          EXPECT_EQ(fpu.st_phys[7].mant, kValR7.mant);
          EXPECT_EQ(fpu.st_phys[7].sign_exp, kValR7.sign_exp);
          EXPECT_EQ(fpu.st_phys[6].mant, kValR6.mant);
          EXPECT_EQ(fpu.st_phys[6].sign_exp, kValR6.sign_exp);
          EXPECT_EQ(fpu.st_phys[5].mant, kValR5.mant);
          EXPECT_EQ(fpu.st_phys[5].sign_exp, kValR5.sign_exp);
          EXPECT_NE(fpu.fip, 0ULL);
          EXPECT_EQ(fpu.fdp, kDataBase + 0x130ULL);
        });
  }
}

// =============================================================================
// Group 10: FP/SIMD Gating & Exception Parity (#NM, #UD, #GP(0), #XM, #MF)
// =============================================================================

TEST(X86IrVsJitDiffTest, FpSimdExceptionsAndGatingParity) {
  using P = PagingLayout;
  using H = FpExcHandlers;

  // 10a. #NM on CR0.TS=1 (SSE & x87) + CLTS recovery (verifying JIT TB invalidation!).
  {
    Addr sse_fault_rip = 0ULL;
    Addr x87_fault_rip = 0ULL;
    CompareX86(
        [&](X86DiffEnv& e) {
          SetupFpPagingAndIdt(e);
          e.WriteF32x4(H::kFpDataPa, F32Bits(1.0f), F32Bits(2.0f), F32Bits(3.0f), F32Bits(4.0f));

          X86Asm k;
          k.MovRegImm64(X86Gpr::RSP, P::kKernelStackTop);
          k.MovRegImm64(X86Gpr::RAX, P::kIdtrDesc);
          EmitLidtRax(k);
          k.MovRegImm64(X86Gpr::R15, P::kUserDataVa);
          k.MovapsLoad(0U, X86Gpr::R15, 0);
          k.MovapsLoad(1U, X86Gpr::R15, 0);
          k.Xor(8U, X86Gpr::R12, X86Gpr::R12);  // #NM count

          // Set CR0.TS = 1 -> ADDPS must #NM, handler runs CLTS + IRETQ, ADDPS retries cleanly.
          k.MovFromCr(X86Gpr::RAX, 0U);
          k.OrImm(8U, X86Gpr::RAX, static_cast<int32_t>(prism::kX86Cr0Ts));
          k.MovToCr(0U, X86Gpr::RAX);
          sse_fault_rip = P::kKernelEntry + k.Size();
          k.Addps(0U, 1U);
          k.MovapsStore(X86Gpr::R15, 0x10, 0U);

          // Set CR0.TS = 1 again -> FLD1 must #NM, handler runs CLTS + IRETQ, FLD1 succeeds.
          k.MovFromCr(X86Gpr::RAX, 0U);
          k.OrImm(8U, X86Gpr::RAX, static_cast<int32_t>(prism::kX86Cr0Ts));
          k.MovToCr(0U, X86Gpr::RAX);
          x87_fault_rip = P::kKernelEntry + k.Size();
          k.Fld1();
          k.FstpMem64(X86Gpr::R15, 0x20);
          k.Hlt();
          e.WriteBytes(P::kKernelEntry, k.Bytes());

          X86Asm nm;
          nm.Inc(8U, X86Gpr::R12);
          nm.CmpImm(8U, X86Gpr::R12, 1);
          const size_t jne_disp = nm.Size() + 2U;
          nm.JccRel32(CC_NE, 0);
          nm.LoadMem(8U, X86Gpr::R13, X86Gpr::RSP, 0);  // first #NM RIP
          const size_t skip_disp = nm.Size() + 1U;
          nm.JmpRel32(0);
          const size_t second_off = nm.Size();
          nm.LoadMem(8U, X86Gpr::R14, X86Gpr::RSP, 0);  // second #NM RIP
          const size_t done_off = nm.Size();
          nm.Clts();
          nm.Iretq();
          std::vector<uint8_t> nm_code = nm.Bytes();
          WriteRel32(nm_code, jne_disp, second_off);
          WriteRel32(nm_code, skip_disp, done_off);
          e.WriteBytes(H::kNmHandler, nm_code);

          e.Boot(P::kKernelEntry, P::kPml4, P::kGdtBase);
        },
        [&](const X86DiffEnv& e) {
          EXPECT_EQ(e.Gpr(X86Gpr::R12), 2ULL);
          EXPECT_EQ(e.Gpr(X86Gpr::R13), sse_fault_rip);
          EXPECT_EQ(e.Gpr(X86Gpr::R14), x87_fault_rip);
          EXPECT_EQ(e.x86->SysRegs().Cr0() & prism::kX86Cr0Ts, 0ULL);
          EXPECT_EQ(e.ReadU32(H::kFpDataPa + 0x10), F32Bits(2.0f));
          EXPECT_EQ(e.ReadU32(H::kFpDataPa + 0x1C), F32Bits(8.0f));
          EXPECT_EQ(e.ReadU64(H::kFpDataPa + 0x20), F64Bits(1.0));
        });
  }

  // 10b. #UD gating: CR4.OSFXSR=0 (ADDPS & FXSAVE), CR0.EM=1 (ADDPS & MMX PADDD),
  //      and FXSAVE64 succeeding under CR0.EM=1 && CR4.OSFXSR=1.
  {
    auto run_ud_case = [&](uint64_t cr0_set, uint64_t cr4_clr,
                           const std::function<void(X86Asm&)>& emit, bool expect_ud) {
      CompareX86(
          [&](X86DiffEnv& e) {
            SetupFpPagingAndIdt(e);
            X86Asm k;
            k.MovRegImm64(X86Gpr::RSP, P::kKernelStackTop);
            k.MovRegImm64(X86Gpr::RAX, P::kIdtrDesc);
            EmitLidtRax(k);
            k.MovRegImm64(X86Gpr::R15, P::kUserDataVa);
            k.MovRegImm32(X86Gpr::R12, 0U);
            if (cr4_clr != 0ULL) {
              k.MovFromCr(X86Gpr::RAX, 4U);
              k.MovRegImm64(X86Gpr::RBX, ~cr4_clr);
              k.And(8U, X86Gpr::RAX, X86Gpr::RBX);
              k.MovToCr(4U, X86Gpr::RAX);
            }
            if (cr0_set != 0ULL) {
              k.MovFromCr(X86Gpr::RAX, 0U);
              k.OrImm(8U, X86Gpr::RAX, static_cast<int32_t>(cr0_set));
              k.MovToCr(0U, X86Gpr::RAX);
            }
            emit(k);
            k.Hlt();
            e.WriteBytes(P::kKernelEntry, k.Bytes());

            X86Asm ud;
            ud.Pop(X86Gpr::R13);  // faulting RIP
            ud.MovRegImm32(X86Gpr::R12, 6U);
            ud.Hlt();
            e.WriteBytes(H::kUdHandler, ud.Bytes());

            e.WriteU32(H::kFpDataPa + 24, 0xCAFE'BABEU);  // sentinel overwritten if FXSAVE runs
            e.Boot(P::kKernelEntry, P::kPml4, P::kGdtBase);
          },
          [&](const X86DiffEnv& e) {
            if (expect_ud) {
              EXPECT_EQ(e.Gpr(X86Gpr::R12), 6ULL);
              EXPECT_EQ(e.ReadU32(H::kFpDataPa + 24), 0xCAFE'BABEU);
            } else {
              EXPECT_EQ(e.Gpr(X86Gpr::R12), 0ULL);
              EXPECT_EQ(e.ReadU32(H::kFpDataPa + 24),
                        static_cast<uint32_t>(prism::kX86DefaultMxcsr));
            }
          });
    };

    run_ud_case(0ULL, prism::kX86Cr4Osfxsr, [](X86Asm& k) { k.Addps(0U, 1U); }, true);
    run_ud_case(
        prism::kX86Cr0Em, prism::kX86Cr4Osfxsr, [](X86Asm& k) { k.Fxsave(X86Gpr::R15, 0, true); },
        true);
    run_ud_case(prism::kX86Cr0Em, 0ULL, [](X86Asm& k) { k.Addps(0U, 1U); }, true);
    run_ud_case(prism::kX86Cr0Em, 0ULL, [](X86Asm& k) { k.PadddMm(0U, 1U); }, true);
    run_ud_case(prism::kX86Cr0Em, 0ULL, [](X86Asm& k) { k.Fxsave(X86Gpr::R15, 0, true); }, false);
  }

  // 10c. #GP(0) on unaligned 16B MOVAPS, MOVDQA, ADDPS m128, FXSAVE64,
  //      and reserved MXCSR[31:16] in LDMXCSR (zero mutation!).
  {
    auto run_gp_case = [&](const std::function<void(X86Asm&)>& emit, uint32_t expected_mxcsr,
                           uint64_t expected_xmm0_lo) {
      CompareX86(
          [&](X86DiffEnv& e) {
            SetupFpPagingAndIdt(e);
            e.WriteU32(H::kFpDataPa + 0x40, 0x0001'1F80U);  // reserved bit 16 set
            // Sentinels at the unaligned FXSAVE64 target (`+8` FCW, `+8+24` MXCSR).
            e.WriteU64(H::kFpDataPa + 0x08, 0xDEAD'BEEF'1234'5678ULL);
            e.WriteU32(H::kFpDataPa + 0x20, 0x8765'4321U);

            X86Asm k;
            k.MovRegImm64(X86Gpr::RSP, P::kKernelStackTop);
            k.MovRegImm64(X86Gpr::RAX, P::kIdtrDesc);
            EmitLidtRax(k);
            k.MovRegImm64(X86Gpr::R15, P::kUserDataVa);
            k.MovRegImm32(X86Gpr::R12, 0U);
            emit(k);
            k.Hlt();
            e.WriteBytes(P::kKernelEntry, k.Bytes());

            X86Asm gp;
            gp.Pop(X86Gpr::R14);  // error code (must be 0)
            gp.Pop(X86Gpr::R13);  // faulting RIP
            gp.MovRegImm32(X86Gpr::R12, 13U);
            gp.Hlt();
            e.WriteBytes(H::kGpHandler, gp.Bytes());

            e.Boot(P::kKernelEntry, P::kPml4, P::kGdtBase);
            e.SetXmm(0U, expected_xmm0_lo, 0xAAAA'BBBB'CCCC'DDDDULL);
          },
          [&](const X86DiffEnv& e) {
            EXPECT_EQ(e.Gpr(X86Gpr::R12), 13ULL);
            EXPECT_EQ(e.Gpr(X86Gpr::R14), 0ULL);
            EXPECT_EQ(e.XmmLo(0U), expected_xmm0_lo);
            EXPECT_EQ(prism::X86Mxcsr(e.ctx.cpu), expected_mxcsr);
            EXPECT_EQ(e.ReadU64(H::kFpDataPa + 0x08), 0xDEAD'BEEF'1234'5678ULL);
            EXPECT_EQ(e.ReadU32(H::kFpDataPa + 0x20), 0x8765'4321U);
          });
    };

    const uint32_t def_mxcsr = static_cast<uint32_t>(prism::kX86DefaultMxcsr);
    run_gp_case([](X86Asm& k) { k.MovapsLoad(0U, X86Gpr::R15, 8); }, def_mxcsr, kSentinel);
    run_gp_case([](X86Asm& k) { k.MovdqaLoad(0U, X86Gpr::R15, 4); }, def_mxcsr, kSentinel);
    run_gp_case([](X86Asm& k) { k.Simd0FMem(0U, 0x58U, 0U, X86Gpr::R15, 8); }, def_mxcsr,
                kSentinel);
    run_gp_case([](X86Asm& k) { k.Fxsave(X86Gpr::R15, 8, true); }, def_mxcsr, kSentinel);
    run_gp_case([](X86Asm& k) { k.Ldmxcsr(X86Gpr::R15, 0x40); }, def_mxcsr, kSentinel);
  }

  // 10d. #XM unmasked SSE divide-by-zero (CR4.OSXMMEXCPT=1, MXCSR.ZM=0):
  //      verifies XMM0 untouched and MXCSR.ZE=1 latched.
  {
    CompareX86(
        [&](X86DiffEnv& e) {
          SetupFpPagingAndIdt(e);
          e.WriteU32(H::kFpDataPa, 0x1D80U);  // ZM=0 (bit 9 cleared)
          e.WriteF32x4(H::kFpDataPa + 0x10, F32Bits(1.0f), F32Bits(2.0f), F32Bits(3.0f),
                       F32Bits(4.0f));
          e.WriteF32x4(H::kFpDataPa + 0x20, F32Bits(0.0f), F32Bits(1.0f), F32Bits(1.0f),
                       F32Bits(1.0f));

          X86Asm k;
          k.MovRegImm64(X86Gpr::RSP, P::kKernelStackTop);
          k.MovRegImm64(X86Gpr::RAX, P::kIdtrDesc);
          EmitLidtRax(k);
          k.MovRegImm64(X86Gpr::R15, P::kUserDataVa);
          k.Ldmxcsr(X86Gpr::R15, 0);
          k.MovapsLoad(0U, X86Gpr::R15, 0x10);
          k.MovapsLoad(1U, X86Gpr::R15, 0x20);
          k.Divss(0U, 1U);  // must raise #XM (vector 19)
          k.Hlt();
          e.WriteBytes(P::kKernelEntry, k.Bytes());

          X86Asm xm;
          xm.Pop(X86Gpr::R13);  // faulting RIP (no error code)
          xm.MovRegImm32(X86Gpr::R12, 19U);
          xm.Hlt();
          e.WriteBytes(H::kXmHandler, xm.Bytes());

          e.Boot(P::kKernelEntry, P::kPml4, P::kGdtBase);
        },
        [&](const X86DiffEnv& e) {
          EXPECT_EQ(e.Gpr(X86Gpr::R12), 19ULL);
          EXPECT_NE(prism::X86Mxcsr(e.ctx.cpu) & prism::kX86MxcsrZe, 0ULL);
          EXPECT_EQ(XmmF32Lane(e, 0U, 0U), F32Bits(1.0f));
          EXPECT_EQ(XmmF32Lane(e, 0U, 1U), F32Bits(2.0f));
          EXPECT_EQ(XmmF32Lane(e, 0U, 2U), F32Bits(3.0f));
          EXPECT_EQ(XmmF32Lane(e, 0U, 3U), F32Bits(4.0f));
        });
  }

  // 10e. #MF unmasked x87 divide-by-zero triggered cleanly by subsequent FWAIT
  //      (CR0.NE=1, FCW.ZM=0) and cleared by FNCLEX.
  {
    Addr fwait_rip = 0ULL;
    CompareX86(
        [&](X86DiffEnv& e) {
          SetupFpPagingAndIdt(e);
          e.WriteU16(H::kFpDataPa, 0x037BU);  // ZM=0 (bit 2 cleared), all other masks set

          X86Asm k;
          k.MovRegImm64(X86Gpr::RSP, P::kKernelStackTop);
          k.MovRegImm64(X86Gpr::RAX, P::kIdtrDesc);
          EmitLidtRax(k);
          k.MovRegImm64(X86Gpr::R15, P::kUserDataVa);
          k.Fninit();
          k.Fldcw(X86Gpr::R15, 0);
          k.Fld1();
          k.Fldz();
          k.X87Reg(0xDEU, 0xF9U);  // FDIVP (1.0 / 0.0 -> deferred #MF)
          // Integer instruction must execute before FWAIT traps.
          k.MovRegImm32(X86Gpr::R8, 0x1234U);
          fwait_rip = P::kKernelEntry + k.Size();
          k.Fwait();  // triggers #MF (vector 16)
          k.MovRegImm32(X86Gpr::R10, 0x5678U);
          k.Hlt();
          e.WriteBytes(P::kKernelEntry, k.Bytes());

          X86Asm mf;
          mf.LoadMem(8U, X86Gpr::R13, X86Gpr::RSP, 0);  // faulting RIP (FWAIT)
          mf.FnstswAx();
          mf.MovRegReg(8U, X86Gpr::R9, X86Gpr::RAX);
          mf.MovRegImm32(X86Gpr::R12, 16U);
          mf.Fnclex();  // clear pending unmasked ZE so FWAIT retries cleanly
          mf.Iretq();
          e.WriteBytes(H::kMfHandler, mf.Bytes());

          e.Boot(P::kKernelEntry, P::kPml4, P::kGdtBase);
        },
        [&](const X86DiffEnv& e) {
          EXPECT_EQ(e.Gpr(X86Gpr::R8), 0x1234ULL);
          EXPECT_EQ(e.Gpr(X86Gpr::R10), 0x5678ULL);
          EXPECT_EQ(e.Gpr(X86Gpr::R12), 16ULL);
          EXPECT_EQ(e.Gpr(X86Gpr::R13), fwait_rip);
          EXPECT_NE(e.Gpr(X86Gpr::R9) & prism::kX86FswZe, 0ULL);
          EXPECT_NE(e.Gpr(X86Gpr::R9) & prism::kX86FswEs, 0ULL);
          EXPECT_EQ(e.x86->SysRegs().Fpu().fsw & prism::kX86FswExcMask, 0U);
        });
  }
}

TEST(X86IrVsJitDiffTest, GuestDebugSingleStepExecAndDataWatchpointsParity) {
  constexpr Addr kGdtBase = 0x0000'2000ULL;
  constexpr Addr kIdtBase = 0x0000'3000ULL;
  constexpr Addr kDbHandler = 0x0000'4000ULL;
  constexpr Addr kDataWatchAddr = 0x0000'8100ULL;
  constexpr Addr kStosBuf = 0x0000'8200ULL;
  constexpr Addr kLogCountAddr = 0x0000'8400ULL;
  constexpr Addr kLogEntriesAddr = 0x0000'8420ULL;  // 24B/entry: rip, rflags, dr6

  auto write_idt_gate = [](X86DiffEnv& e, uint8_t vec, Addr target) {
    const uint64_t lo = (target & 0xFFFFULL) | (uint64_t{0x0008U} << 16U) |
                        (uint64_t{0x8EU} << 40U) | (((target >> 16U) & 0xFFFFULL) << 48U);
    const uint64_t hi = (target >> 32U) & 0xFFFF'FFFFULL;
    e.WriteU64(kIdtBase + static_cast<Addr>(vec) * 16U, lo);
    e.WriteU64(kIdtBase + static_cast<Addr>(vec) * 16U + 8U, hi);
  };

  Addr exec_bp_pc = 0ULL;
  Addr after_data_write = 0ULL;
  Addr after_mov_ss_shadow = 0ULL;
  Addr gd_fault_pc = 0ULL;

  CompareX86(
      [&](X86DiffEnv& e) {
        e.WriteU64(kGdtBase + 0x00ULL, 0ULL);
        e.WriteU64(kGdtBase + 0x08ULL, 0x00AF'9A00'0000'FFFFULL);
        e.WriteU64(kGdtBase + 0x10ULL, 0x00CF'9200'0000'FFFFULL);
        write_idt_gate(e, 1U, kDbHandler);

        // `#DB` handler: log `(saved_rip, saved_rflags, dr6)` into `kLogEntriesAddr`,
        // clear `DR6`, and return via `IRETQ`.
        X86Asm isr;
        isr.Push(X86Gpr::RAX).Push(X86Gpr::RBX).Push(X86Gpr::RDX);
        isr.MovRegImm64(X86Gpr::RBX, kLogCountAddr);
        isr.LoadMem(8U, X86Gpr::RDX, X86Gpr::RBX, 0);
        isr.AddImm(8U, X86Gpr::RDX, 1);
        isr.StoreMem(8U, X86Gpr::RBX, 0, X86Gpr::RDX);
        isr.SubImm(8U, X86Gpr::RDX, 1);
        // idx * 24 = (idx << 4) + (idx << 3)
        isr.MovRegReg(8U, X86Gpr::RAX, X86Gpr::RDX);
        isr.ShlImm(8U, X86Gpr::RDX, 4U);
        isr.ShlImm(8U, X86Gpr::RAX, 3U);
        isr.Add(8U, X86Gpr::RDX, X86Gpr::RAX);
        isr.MovRegImm64(X86Gpr::RBX, kLogEntriesAddr);
        isr.Add(8U, X86Gpr::RBX, X86Gpr::RDX);
        isr.LoadMem(8U, X86Gpr::RAX, X86Gpr::RSP, 24);
        isr.StoreMem(8U, X86Gpr::RBX, 0, X86Gpr::RAX);
        isr.LoadMem(8U, X86Gpr::RAX, X86Gpr::RSP, 40);
        isr.StoreMem(8U, X86Gpr::RBX, 8, X86Gpr::RAX);
        isr.MovFromDr(X86Gpr::RAX, 6U);
        isr.StoreMem(8U, X86Gpr::RBX, 16, X86Gpr::RAX);
        isr.Xor(8U, X86Gpr::RAX, X86Gpr::RAX);
        isr.MovToDr(6U, X86Gpr::RAX);
        isr.Pop(X86Gpr::RDX).Pop(X86Gpr::RBX).Pop(X86Gpr::RAX).Iretq();
        e.WriteBytes(kDbHandler, isr.Bytes());

        // Main guest sequence exercising:
        //   1. DR0 exec BP (RF=1 pushed -> IRETQ resumes -> RF cleared).
        //   2. DR1 4B write-only data watchpoint in multi-insn TB (post-access replay).
        //   3. MOV SS shadow with TF=1 + REP STOSB per-iteration TF=1.
        //   4. DR7.GD fault `#DB` (`DR6.BD`) on `MOV RAX, DR0` (GD auto-cleared -> retry succeeds).
        //   5. CR4.DE=1 I/O port watchpoint (`OUT 0x80, AL`, zero double I/O).
        X86Asm a;
        a.MovRegImm64(X86Gpr::RSP, kStackTop);
        const size_t patch_exec_bp = a.Size() + 2U;
        a.MovRegImm64(X86Gpr::RAX, 0ULL);
        a.MovToDr(0U, X86Gpr::RAX);
        a.MovRegImm64(X86Gpr::RAX, kDataWatchAddr);
        a.MovToDr(1U, X86Gpr::RAX);
        // L0=1 (exec), L1=1 (4B write-only: R/W=01, LEN=11 -> 0xD).
        a.MovRegImm64(X86Gpr::RAX,
                      (uint64_t{1} << 0) | (uint64_t{1} << 2) | (uint64_t{0xDULL} << 20));
        a.MovToDr(7U, X86Gpr::RAX);

        exec_bp_pc = kCodeBase + a.Size();
        a.MovRegImm32(X86Gpr::R8, 0x1111U);  // #DB[0]: DR0 exec BP (fault, RF=1)
        a.MovRegImm64(X86Gpr::RBX, kDataWatchAddr);
        a.MovRegImm32(X86Gpr::RAX, 0xDEAD'BEEFU);
        a.StoreMem(4U, X86Gpr::RBX, 0, X86Gpr::RAX);  // #DB[1]: DR1 write WP (post-access)
        after_data_write = kCodeBase + a.Size();

        // Disable DR0/DR1, enable TF=1 across MOV SS + 1 insn + 2-iter REP STOSB.
        a.Xor(8U, X86Gpr::RAX, X86Gpr::RAX);
        a.MovToDr(7U, X86Gpr::RAX);
        a.MovRegImm64(X86Gpr::RDI, kStosBuf);
        a.MovRegImm32(X86Gpr::RCX, 2U);
        a.MovRegImm32(X86Gpr::RAX, 0x10U);
        a.Cld();
        a.PushImm(static_cast<int32_t>(prism::kX86DefaultRflags | prism::kX86RflagsTf));
        a.Popf();
        a.MovToSreg(prism::X86Seg::SS, X86Gpr::RAX);  // Suppresses `#DB` on this boundary.
        a.MovRegImm32(X86Gpr::RAX, 0x5AU);            // #DB[2]: BS after shadowed insn.
        after_mov_ss_shadow = kCodeBase + a.Size();
        a.Rep().Stos(1U);                             // #DB[3] (RCX=1) + #DB[4] (RCX=0).
        a.PushImm(static_cast<int32_t>(prism::kX86DefaultRflags));  // #DB[5]
        a.Popf();                                                   // #DB[6] (TF=1->0)

        // Arm DR7.GD -> `MOV R10, DR0` faults `#DB` (#DB[7], DR6.BD=1), clears GD, retries cleanly.
        a.MovRegImm64(X86Gpr::RAX, prism::kX86Dr7Gd);
        a.MovToDr(7U, X86Gpr::RAX);
        gd_fault_pc = kCodeBase + a.Size();
        a.MovFromDr(X86Gpr::R10, 0U);

        // CR4.DE=1 I/O port watchpoint on port 0x80 (logged by `RecordingIoPortDevice`).
        a.MovFromCr(X86Gpr::RAX, 4U);
        a.OrImm(8U, X86Gpr::RAX, static_cast<int32_t>(prism::kX86Cr4De));
        a.MovToCr(4U, X86Gpr::RAX);
        a.MovRegImm64(X86Gpr::RAX, 0x80ULL);
        a.MovToDr(0U, X86Gpr::RAX);
        a.MovRegImm64(X86Gpr::RAX, (uint64_t{1} << 0) | (uint64_t{2} << 16));  // L0=1, I/O 1B
        a.MovToDr(7U, X86Gpr::RAX);
        a.MovRegImm32(X86Gpr::RAX, 0x42U);
        a.OutImm(1U, 0x80U);  // #DB[8]: post-access I/O WP, written ONCE!
        a.Hlt();

        auto code = a.Bytes();
        std::memcpy(code.data() + patch_exec_bp, &exec_bp_pc, 8U);
        e.WriteBytes(kCodeBase, code);
        e.Boot(kCodeBase, /*cr3=*/0ULL, kGdtBase);
        e.x86->SysRegs().SetIdtr(prism::X86DescTable{kIdtBase, 0x0FFFU});
      },
      [&](const X86DiffEnv& e) {
        EXPECT_EQ(e.ReadU64(kLogCountAddr), 9ULL);
        auto entry_rip = [&](size_t i) { return e.ReadU64(kLogEntriesAddr + i * 24U + 0U); };
        auto entry_rflags = [&](size_t i) { return e.ReadU64(kLogEntriesAddr + i * 24U + 8U); };
        auto entry_dr6 = [&](size_t i) { return e.ReadU64(kLogEntriesAddr + i * 24U + 16U); };

        EXPECT_EQ(entry_rip(0U), exec_bp_pc);
        EXPECT_NE(entry_rflags(0U) & prism::kX86RflagsRf, 0ULL);
        EXPECT_EQ(entry_dr6(0U) & 0xE00FULL, prism::kX86Dr6B0);

        EXPECT_EQ(entry_rip(1U), after_data_write);
        EXPECT_EQ(entry_rflags(1U) & prism::kX86RflagsRf, 0ULL);
        EXPECT_EQ(entry_dr6(1U) & 0xE00FULL, prism::kX86Dr6B1);
        EXPECT_EQ(e.ReadU32(kDataWatchAddr), 0xDEAD'BEEFU);

        EXPECT_EQ(entry_rip(2U), after_mov_ss_shadow);
        EXPECT_EQ(entry_dr6(2U) & 0xE00FULL, prism::kX86Dr6Bs);

        EXPECT_EQ(entry_rip(7U), gd_fault_pc);
        EXPECT_NE(entry_rflags(7U) & prism::kX86RflagsRf, 0ULL);
        EXPECT_EQ(entry_dr6(7U) & 0xE00FULL, prism::kX86Dr6Bd);
        EXPECT_EQ(e.Gpr(X86Gpr::R10), exec_bp_pc);

        EXPECT_EQ(entry_dr6(8U) & 0xE00FULL, prism::kX86Dr6B0);
        EXPECT_EQ(e.io_80.Log().size(), 1U);  // Zero double I/O!
        EXPECT_EQ(e.ReadU8(kStosBuf + 0U), 0x5AU);
        EXPECT_EQ(e.ReadU8(kStosBuf + 1U), 0x5AU);
      });
}

}  // namespace
