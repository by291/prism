#pragma once

// =============================================================================
// tests/unit/x86_baremetal_test_helpers.hpp — Shared x86_64 Bare-Metal Harness
// =============================================================================

#include <gtest/gtest.h>

#include <array>
#include <atomic>
#include <cstdint>
#include <cstring>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "common/x86_asm.hpp"
#include "core/arch/x86_64/x86_apic_interface.hpp"
#include "core/arch/x86_64/x86_defs.hpp"
#include "core/cpu/softfp_f80.hpp"
#include "core/io_port_device.hpp"
#include "core/mmu/address_space.hpp"
#include "core/mmu/io_port_space.hpp"
#include "core/types.hpp"
#include "machine/arch/x86_64/x86_cpu.hpp"
#include "machine/cpu_context.hpp"
#include "machine/execution_engine.hpp"

namespace prism::test_x86_baremetal {

using prism::Addr;
using prism::AddressSpace;
using prism::CpuBootParams;
using prism::CpuContext;
using prism::CpuRuntimeHooks;
using prism::ExecutionCallbacks;
using prism::ExecutionOptions;
using prism::GuestArch;
using prism::IoPortDevice;
using prism::IoPortSpace;
using prism::X86Cpu;
using prism::X86Gpr;
using prism::test_asm::X86Asm;

inline constexpr Addr kDramBase = 0x0ULL;
inline constexpr size_t kDramSize = 4ULL * 1024ULL * 1024ULL;  // 4 MiB

// Serial stub device capturing byte writes to COM1 (`0x3F8`).
class StubSerialPort final : public IoPortDevice {
 public:
  uint32_t ReadPort(uint16_t /*offset*/, uint8_t /*size*/) override { return 0x60U; }
  void WritePort(uint16_t offset, uint8_t size, uint32_t value) override {
    if (offset == 0U && size == 1U) {
      output_.push_back(static_cast<char>(value & 0xFFU));
    }
  }
  void Reset() override { output_.clear(); }

  const std::string& Output() const noexcept { return output_; }

 private:
  std::string output_;
};

// Minimal `X86Cpu` + `CpuContext` + `ExecutionEngine` harness mirroring how
// `Machine` wires `mark_code_page` and `on_code_page_write` for SMC safety.
struct X86TestHarness {
  AddressSpace& bus;
  IoPortSpace* io_ports = nullptr;
  CpuContext ctx;
  X86Cpu* x86 = nullptr;
  std::atomic<bool> stop{false};
  std::vector<Addr> smc_writes;

  X86TestHarness(AddressSpace& b, IoPortSpace* io, bool use_jit, uint32_t cpu_id = 0U,
                 prism::X86ApicTarget* apic_target = nullptr)
      : bus(b), io_ports(io), ctx(cpu_id) {
    auto smc_cb = [this](uint64_t paddr) {
      smc_writes.push_back(paddr);
      if (ctx.engine != nullptr) {
        ctx.engine->InvalidatePhysPage(ctx, paddr & ~prism::kPageMask);
      }
    };

    auto cpu =
        std::make_unique<X86Cpu>(bus_, ctx.tlb, cpu_id, io_ports, smc_cb,
                                 /*smp_mode=*/false, std::function<uint64_t()>{}, apic_target);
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
        if ((bus_.CodePageHartMask(paddr) & self_bit) != 0U) {
          return;
        }
        (void)bus_.MarkCodePage(paddr, c.cpu_id);
        // Match `SmpCoordinator::MarkCpuCodePage`: clear cached `write_tag`s so
        // subsequent stores into this code page trap through `on_code_page_write`.
        c.tlb.InvalidateAllWriteTags();
      };
      cbs.clear_all_code_pages = [this](CpuContext& c) { bus_.ClearAllCodePages(c.cpu_id); };
      cbs.request_shared_flush = [](CpuContext&) {};
      auto eng_res = prism::CreateJitExecutionEngine(ctx, bus_, opts, std::move(cbs));
      EXPECT_TRUE(eng_res.IsOk()) << eng_res.GetStatus().Message();
      ctx.engine = std::move(eng_res.Value());
    } else {
      ctx.engine = prism::CreateIrInterpExecutionEngine(opts);
    }

    CpuRuntimeHooks hooks{};
    hooks.bus = &bus_;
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

  void Boot(const CpuBootParams& boot) { ctx.ResetToBoot(boot, /*is_warm_reboot=*/false); }

  void RunUntilHlt(int max_slices = 64, uint64_t slice_budget = 1000U) {
    for (int slice = 0; slice < max_slices && !x86->IsWfiRequested(); ++slice) {
      auto res = ctx.engine->RunSlice(ctx, slice_budget, /*breakpoints=*/nullptr);
      ASSERT_TRUE(res.IsOk()) << res.GetStatus().Message();
    }
  }

 private:
  AddressSpace& bus_ = bus;
};

inline void WriteBytesPhys(AddressSpace& bus, Addr paddr, const std::vector<uint8_t>& bytes) {
  uint8_t* dst = bus.DramHostPtr(paddr, bytes.size());
  ASSERT_NE(dst, nullptr);
  std::memcpy(dst, bytes.data(), bytes.size());
}

inline void WriteBytesPhys(AddressSpace& bus, Addr paddr, const void* data, size_t len) {
  uint8_t* dst = bus.DramHostPtr(paddr, len);
  ASSERT_NE(dst, nullptr);
  std::memcpy(dst, data, len);
}

inline void ReadBytesPhys(const AddressSpace& bus, Addr paddr, void* dst, size_t len) {
  const uint8_t* src = bus.DramHostPtr(paddr, len);
  ASSERT_NE(src, nullptr);
  std::memcpy(dst, src, len);
}

inline uint8_t ReadU8Phys(const AddressSpace& bus, Addr paddr) {
  uint8_t val = 0U;
  ReadBytesPhys(bus, paddr, &val, sizeof(val));
  return val;
}

inline void WriteU64Phys(AddressSpace& bus, Addr paddr, uint64_t val) {
  ASSERT_TRUE(bus.WritePhys(paddr, 8U, val));
}

inline void WriteF64Phys(AddressSpace& bus, Addr paddr, double val) {
  uint64_t bits = 0ULL;
  std::memcpy(&bits, &val, sizeof(bits));
  WriteU64Phys(bus, paddr, bits);
}

inline void WriteF80Phys(AddressSpace& bus, Addr paddr, prism::softfp::Float80 val) {
  std::array<uint8_t, 10> bytes{};
  prism::softfp::StoreFloat80(val, bytes.data());
  WriteBytesPhys(bus, paddr, bytes.data(), bytes.size());
}

inline prism::softfp::Float80 ReadF80Phys(const AddressSpace& bus, Addr paddr) {
  std::array<uint8_t, 10> bytes{};
  ReadBytesPhys(bus, paddr, bytes.data(), bytes.size());
  return prism::softfp::LoadFloat80(bytes.data());
}

inline uint16_t ReadU16Phys(const AddressSpace& bus, Addr paddr) {
  uint16_t val = 0U;
  ReadBytesPhys(bus, paddr, &val, sizeof(val));
  return val;
}

inline uint32_t ReadU32Phys(const AddressSpace& bus, Addr paddr) {
  uint32_t val = 0U;
  ReadBytesPhys(bus, paddr, &val, sizeof(val));
  return val;
}

inline uint64_t ReadU64Phys(const AddressSpace& bus, Addr paddr) {
  uint64_t val = 0ULL;
  ReadBytesPhys(bus, paddr, &val, sizeof(val));
  return val;
}

inline double ReadF64Phys(const AddressSpace& bus, Addr paddr) {
  const uint64_t bits = ReadU64Phys(bus, paddr);
  double val = 0.0;
  std::memcpy(&val, &bits, sizeof(val));
  return val;
}

// Independent bitwise reference implementation of reflected Castagnoli CRC-32C
// (polynomial `0x82F6'3B78U`) for verifying guest SSE4.2 `CRC32` sequences.
inline uint32_t ReferenceCrc32c(uint32_t init, std::span<const uint8_t> data) noexcept {
  uint32_t crc = init;
  for (uint8_t byte : data) {
    crc ^= static_cast<uint32_t>(byte);
    for (unsigned bit = 0U; bit < 8U; ++bit) {
      const uint32_t mask = uint32_t{0} - (crc & 1U);
      crc = (crc >> 1) ^ (0x82F6'3B78U & mask);
    }
  }
  return crc;
}

inline void WriteRel32(std::vector<uint8_t>& code, size_t disp_offset, size_t target_offset) {
  const int32_t rel = static_cast<int32_t>(static_cast<int64_t>(target_offset) -
                                           static_cast<int64_t>(disp_offset + 4U));
  std::memcpy(code.data() + disp_offset, &rel, 4U);
}

// Emits `MOV r64, imm32` (`48 C7 C0 imm32` for RAX).
inline void EmitMovRaxImm32(X86Asm& a, uint32_t imm) {
  a.Rex(true, false, false, false).EmitByte(0xC7U).EmitByte(0xC0U).EmitU32(imm);
}

// Emits `LIDT [RAX]` (`0F 01 18`).
inline void EmitLidtRax(X86Asm& a) {
  a.EmitByte(0x0FU).EmitByte(0x01U).EmitByte(0x18U);
}

// Emits `LTR AX` (`0F 00 D8`).
inline void EmitLtrAx(X86Asm& a) {
  a.EmitByte(0x0FU).EmitByte(0x00U).EmitByte(0xD8U);
}

// Emits `INVLPG [R10]` (`41 0F 01 3A`).
inline void EmitInvlpgR10(X86Asm& a) {
  a.Rex(false, false, false, true).EmitByte(0x0FU).EmitByte(0x01U).EmitByte(0x3AU);
}

// Emits `REX.W SYSRET` (`SYSRETQ`: `48 0F 07`).
inline void EmitSysretq(X86Asm& a) {
  a.Rex(true, false, false, false).Sysret();
}

// Emits an 8-byte GDT code/data segment descriptor.
inline constexpr uint64_t MakeSegDesc64(uint8_t access, uint8_t gran_flags) noexcept {
  return 0x0000'0000'0000'FFFFULL | (static_cast<uint64_t>(access) << 40) |
         (static_cast<uint64_t>(0x0FU | gran_flags) << 48);
}

// Writes a 16-byte 64-bit IDT interrupt/trap gate descriptor.
inline void WriteIdtGate64(AddressSpace& bus, Addr idt_base, uint8_t vector, uint64_t handler_rip,
                           uint16_t selector, uint8_t type_attr, uint8_t ist = 0U) {
  std::array<uint8_t, 16> gate{};
  const uint16_t off_lo = static_cast<uint16_t>(handler_rip & 0xFFFFULL);
  const uint16_t off_mid = static_cast<uint16_t>((handler_rip >> 16) & 0xFFFFULL);
  const uint32_t off_hi = static_cast<uint32_t>((handler_rip >> 32) & 0xFFFF'FFFFULL);
  std::memcpy(gate.data() + 0, &off_lo, 2U);
  std::memcpy(gate.data() + 2, &selector, 2U);
  gate[4] = ist;
  gate[5] = type_attr;
  std::memcpy(gate.data() + 6, &off_mid, 2U);
  std::memcpy(gate.data() + 8, &off_hi, 4U);

  uint8_t* dst = bus.DramHostPtr(idt_base + static_cast<Addr>(vector) * 16U, gate.size());
  ASSERT_NE(dst, nullptr);
  std::memcpy(dst, gate.data(), gate.size());
}

}  // namespace prism::test_x86_baremetal
