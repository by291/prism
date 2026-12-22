#pragma once

// =============================================================================
// tests/diff/x86_diff_test_helpers.hpp — Shared x86_64 IR-vs-JIT Diff Harness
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
#include "core/cpu/softfp_f80.hpp"
#include "core/io_port_device.hpp"
#include "core/mmu/address_space.hpp"
#include "core/mmu/io_port_space.hpp"
#include "core/types.hpp"
#include "machine/arch/x86_64/x86_cpu.hpp"
#include "machine/cpu_context.hpp"
#include "machine/execution_engine.hpp"

namespace prism::test_x86_diff {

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

inline constexpr Addr kDramBase = 0x0ULL;
inline constexpr size_t kDramSize = 4ULL * 1024ULL * 1024ULL;  // 4 MiB
inline constexpr Addr kCodeBase = 0x1000ULL;
inline constexpr Addr kDataBase = 0x8000ULL;
inline constexpr Addr kStackTop = 0x7F00ULL;
inline constexpr uint64_t kSentinel = 0xDEAD'BEEF'CAFE'BABEULL;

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
inline void CompareX86(const std::function<void(X86DiffEnv&)>& setup,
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

inline uint8_t RegIdx(X86Gpr r) noexcept {
  return static_cast<uint8_t>(r);
}

inline void EmitModRm(X86Asm& a, uint8_t mod, uint8_t reg, uint8_t rm) {
  a.EmitByte(static_cast<uint8_t>(((mod & 3U) << 6) | ((reg & 7U) << 3) | (rm & 7U)));
}

inline void EmitMemBase(X86Asm& a, uint8_t reg, X86Gpr base, int32_t disp = 0) {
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

inline void EmitPrefix(X86Asm& a, uint8_t size, uint8_t reg, uint8_t base, bool force_rex = false) {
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

inline void EmitPushfq(X86Asm& a) {
  a.EmitByte(0x9CU);
}

inline void EmitPopfq(X86Asm& a) {
  a.EmitByte(0x9DU);
}

// Saves current `RFLAGS` into `[R15 + slot*8]` without clobbering any GPR or flag.
inline void EmitSnapshotFlags(X86Asm& a, int32_t slot) {
  a.Push(X86Gpr::R14);
  EmitPushfq(a);
  a.Pop(X86Gpr::R14);
  a.StoreMem(8U, X86Gpr::R15, slot * 8, X86Gpr::R14);
  a.Pop(X86Gpr::R14);
}

inline void EmitMovR8Imm(X86Asm& a, X86Gpr dst, uint8_t imm, bool force_rex) {
  const uint8_t d = RegIdx(dst);
  if (d >= 8U || force_rex) {
    a.Rex(false, false, false, d >= 8U);
  }
  a.EmitByte(static_cast<uint8_t>(0xB0U + (d & 7U))).EmitByte(imm);
}

inline void EmitXchgRegReg(X86Asm& a, uint8_t size, X86Gpr a_reg, X86Gpr b_reg) {
  EmitPrefix(a, size, RegIdx(a_reg), RegIdx(b_reg),
             size == 1U && (RegIdx(a_reg) >= 4U || RegIdx(b_reg) >= 4U));
  a.EmitByte((size == 1U) ? 0x86U : 0x87U);
  EmitModRm(a, 3U, RegIdx(a_reg), RegIdx(b_reg));
}

inline void EmitXchgAcc(X86Asm& a, uint8_t size, X86Gpr reg) {
  EmitPrefix(a, size, 0U, RegIdx(reg), false);
  a.EmitByte(static_cast<uint8_t>(0x90U + (RegIdx(reg) & 7U)));
}

inline void EmitXchgMemReg(X86Asm& a, uint8_t size, X86Gpr base, int32_t disp, X86Gpr src) {
  EmitPrefix(a, size, RegIdx(src), RegIdx(base), size == 1U && RegIdx(src) >= 4U);
  a.EmitByte((size == 1U) ? 0x86U : 0x87U);
  EmitMemBase(a, RegIdx(src), base, disp);
}

inline void EmitCbwFamily(X86Asm& a, uint8_t size) {
  if (size == 2U) {
    a.P66();
  } else if (size == 8U) {
    a.Rex(true, false, false, false);
  }
  a.EmitByte(0x98U);
}

inline void EmitCwdFamily(X86Asm& a, uint8_t size) {
  if (size == 2U) {
    a.P66();
  } else if (size == 8U) {
    a.Rex(true, false, false, false);
  }
  a.EmitByte(0x99U);
}

inline void EmitRotateOrShiftImm(X86Asm& a, uint8_t size, uint8_t ext, X86Gpr dst, uint8_t count) {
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

inline void EmitRotateOrShiftCl(X86Asm& a, uint8_t size, uint8_t ext, X86Gpr dst) {
  EmitPrefix(a, size, 0U, RegIdx(dst), size == 1U && RegIdx(dst) >= 4U);
  a.EmitByte((size == 1U) ? 0xD2U : 0xD3U);
  EmitModRm(a, 3U, ext, RegIdx(dst));
}

inline void EmitShldShrdImm(X86Asm& a, bool is_right, uint8_t size, X86Gpr dst, X86Gpr src,
                            uint8_t cnt) {
  EmitPrefix(a, size, RegIdx(src), RegIdx(dst), false);
  a.EmitByte(0x0FU).EmitByte(is_right ? 0xACU : 0xA4U);
  EmitModRm(a, 3U, RegIdx(src), RegIdx(dst));
  a.EmitByte(cnt);
}

inline void EmitShldShrdCl(X86Asm& a, bool is_right, uint8_t size, X86Gpr dst, X86Gpr src) {
  EmitPrefix(a, size, RegIdx(src), RegIdx(dst), false);
  a.EmitByte(0x0FU).EmitByte(is_right ? 0xADU : 0xA5U);
  EmitModRm(a, 3U, RegIdx(src), RegIdx(dst));
}

inline void EmitAluMemReg(X86Asm& a, uint8_t base_op, uint8_t size, X86Gpr base, int32_t disp,
                          X86Gpr src) {
  EmitPrefix(a, size, RegIdx(src), RegIdx(base), size == 1U && RegIdx(src) >= 4U);
  a.EmitByte(static_cast<uint8_t>(base_op + ((size == 1U) ? 0U : 1U)));
  EmitMemBase(a, RegIdx(src), base, disp);
}

inline void EmitImulRegRegImm8(X86Asm& a, uint8_t size, X86Gpr dst, X86Gpr src, int8_t imm) {
  EmitPrefix(a, size, RegIdx(dst), RegIdx(src), false);
  a.EmitByte(0x6BU);
  EmitModRm(a, 3U, RegIdx(dst), RegIdx(src));
  a.EmitI8(imm);
}

inline void EmitBitOpReg(X86Asm& a, uint8_t op2, uint8_t size, X86Gpr dst, X86Gpr bit_reg) {
  EmitPrefix(a, size, RegIdx(bit_reg), RegIdx(dst), false);
  a.EmitByte(0x0FU).EmitByte(op2);
  EmitModRm(a, 3U, RegIdx(bit_reg), RegIdx(dst));
}

inline void EmitBitOpMem(X86Asm& a, uint8_t op2, uint8_t size, X86Gpr base, int32_t disp,
                         X86Gpr bit_reg) {
  EmitPrefix(a, size, RegIdx(bit_reg), RegIdx(base), false);
  a.EmitByte(0x0FU).EmitByte(op2);
  EmitMemBase(a, RegIdx(bit_reg), base, disp);
}

inline void EmitBsfBsr(X86Asm& a, bool is_bsr, uint8_t size, X86Gpr dst, X86Gpr src) {
  EmitPrefix(a, size, RegIdx(dst), RegIdx(src), false);
  a.EmitByte(0x0FU).EmitByte(is_bsr ? 0xBDU : 0xBCU);
  EmitModRm(a, 3U, RegIdx(dst), RegIdx(src));
}

inline void EmitF3BitCount(X86Asm& a, uint8_t op2, uint8_t size, X86Gpr dst, X86Gpr src) {
  a.Rep();
  EmitPrefix(a, size, RegIdx(dst), RegIdx(src), false);
  a.EmitByte(0x0FU).EmitByte(op2);
  EmitModRm(a, 3U, RegIdx(dst), RegIdx(src));
}

inline void EmitBswap(X86Asm& a, uint8_t size, X86Gpr reg) {
  EmitPrefix(a, size, 0U, RegIdx(reg), false);
  a.EmitByte(0x0FU).EmitByte(static_cast<uint8_t>(0xC8U + (RegIdx(reg) & 7U)));
}

inline void EmitCmpxchg8b16b(X86Asm& a, bool is_16b, X86Gpr base, int32_t disp = 0) {
  a.Lock();
  if (is_16b || RegIdx(base) >= 8U) {
    a.Rex(is_16b, false, false, RegIdx(base) >= 8U);
  }
  a.EmitByte(0x0FU).EmitByte(0xC7U);
  EmitMemBase(a, 1U, base, disp);
}

inline void EmitLidtRax(X86Asm& a) {
  a.EmitByte(0x0FU).EmitByte(0x01U).EmitByte(0x18U);
}

inline void EmitLtrAx(X86Asm& a) {
  a.EmitByte(0x0FU).EmitByte(0x00U).EmitByte(0xD8U);
}

inline void EmitSysretq(X86Asm& a) {
  a.Rex(true, false, false, false).Sysret();
}

inline void EmitRdFsBase(X86Asm& a, bool is_64, X86Gpr dst) {
  a.Rep();
  if (is_64 || RegIdx(dst) >= 8U) {
    a.Rex(is_64, false, false, RegIdx(dst) >= 8U);
  }
  a.EmitByte(0x0FU).EmitByte(0xAEU);
  EmitModRm(a, 3U, 0U, RegIdx(dst));
}

inline void EmitWrGsBase(X86Asm& a, bool is_64, X86Gpr src) {
  a.Rep();
  if (is_64 || RegIdx(src) >= 8U) {
    a.Rex(is_64, false, false, RegIdx(src) >= 8U);
  }
  a.EmitByte(0x0FU).EmitByte(0xAEU);
  EmitModRm(a, 3U, 3U, RegIdx(src));
}

inline constexpr uint64_t MakeSegDesc64(uint8_t access, uint8_t gran_flags) noexcept {
  return 0x0000'0000'0000'FFFFULL | (static_cast<uint64_t>(access) << 40) |
         (static_cast<uint64_t>(0x0FU | gran_flags) << 48);
}

inline void WriteIdtGate64(AddressSpace& bus, Addr idt_base, uint8_t vector, uint64_t handler_rip,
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

inline void WriteRel32(std::vector<uint8_t>& code, size_t disp_off, size_t target_off) {
  const int32_t rel =
      static_cast<int32_t>(static_cast<int64_t>(target_off) - static_cast<int64_t>(disp_off + 4U));
  std::memcpy(code.data() + disp_off, &rel, 4U);
}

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

inline void SetupPagingAndDescriptors(X86DiffEnv& e, bool map_user_data) {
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

inline void EmitWrmsrConst(X86Asm& a, uint32_t msr, uint64_t val) {
  a.MovRegImm32(X86Gpr::RCX, msr);
  a.MovRegImm32(X86Gpr::RAX, static_cast<uint32_t>(val & 0xFFFF'FFFFULL));
  a.MovRegImm32(X86Gpr::RDX, static_cast<uint32_t>(val >> 32));
  a.Wrmsr();
}

inline void EmitEnterRing3(X86Asm& a, Addr user_rip) {
  a.PushImm(0x1B);
  a.MovRegImm64(X86Gpr::RAX, PagingLayout::kUserStackTop);
  a.Push(X86Gpr::RAX);
  a.PushImm(0x202);
  a.PushImm(0x23);
  a.MovRegImm64(X86Gpr::RAX, user_rip);
  a.Push(X86Gpr::RAX);
  a.Iretq();
}

}  // namespace prism::test_x86_diff
