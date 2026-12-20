// =============================================================================
// tests/unit/test_x86_baremetal.cpp — Bare-Metal EM_X86_64 Execution Tests
// =============================================================================
//
// End-to-end execution tests verifying `X86Cpu` (`ArchCpu` plugin) wired to
// `CpuContext`, `AddressSpace`, `IoPortSpace`, and `LoadElf64` under BOTH
// `IrInterpExecutionEngine` and `JitExecutionEngine`:
//   1. `BareMetalElf64ComputeAndIoPortOutput`:
//      Loads a real `EM_X86_64` ELF64 image into flat 4 MiB DRAM (`boot_cr3=0`),
//      checks `boot_params_addr -> RSI`, computes Fibonacci(10), copies a
//      string with `REP MOVSB`, streams bytes via `OUT DX, AL` to port `0x3F8`,
//      and halts cleanly via `HLT`.
//   2. `PagingRing3SyscallSysretAndDemandPageFault`:
//      Constructs 4-level page tables, GDT, IDT64, and TSS64; enters Ring 3
//      via `IRETQ`, triggers a demand `#PF` (handler maps page, runs `INVLPG`,
//      and returns via `IRETQ`), round-trips `SYSCALL` -> `SYSRETQ`, and halts
//      in Ring 0 via `HLT`.
//   3. `CrossPageStraddleTbAndSelfModifyingCode`:
//      Verifies a 5-byte instruction ending cleanly at `0x10FFF` never touches
//      unmapped `0x11000`, then maps `0x11000` and executes a 7-byte straddling
//      instruction (`0x10FFB..0x11001`), modifying bytes on BOTH page 1 and
//      page 0 in place to verify SMC invalidation and re-translation.
//   4. `X86CpuGdbContractAndSipiReset`:
//      Verifies `X86Cpu` GDB core register contract (`RAX..R15`, `RIP`,
//      `EFLAGS`, `target.xml`, debug memory) and AP `WAIT_FOR_SIPI` startup.
// =============================================================================

#include <gtest/gtest.h>

#include <array>
#include <atomic>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <limits>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include <elfio/elfio.hpp>

#include "common/x86_asm.hpp"
#include "core/arch/x86_64/x86_apic_interface.hpp"
#include "core/arch/x86_64/x86_defs.hpp"
#include "core/io_port_device.hpp"
#include "core/mmu/address_space.hpp"
#include "core/mmu/io_port_space.hpp"
#include "core/types.hpp"
#include "jit/backend/tb_types.hpp"
#include "machine/arch/x86_64/x86_cpu.hpp"
#include "machine/boot/elf_loader.hpp"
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
using prism::GuestArch;
using prism::IoPortDevice;
using prism::IoPortSpace;
using prism::X86Cpu;
using prism::X86Gpr;
using prism::test_asm::X86Asm;

constexpr Addr kDramBase = 0x0ULL;
constexpr size_t kDramSize = 4ULL * 1024ULL * 1024ULL;  // 4 MiB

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

  X86TestHarness(AddressSpace& b, IoPortSpace* io, bool use_jit, uint32_t cpu_id = 0U)
      : bus(b), io_ports(io), ctx(cpu_id) {
    auto smc_cb = [this](uint64_t paddr) {
      smc_writes.push_back(paddr);
      if (ctx.engine != nullptr) {
        ctx.engine->InvalidatePhysPage(ctx, paddr & ~prism::kPageMask);
      }
    };

    auto cpu = std::make_unique<X86Cpu>(bus_, ctx.tlb, cpu_id, io_ports, smc_cb);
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
    hooks.on_flush_vaddr_page = [this](uint64_t va, bool wide, bool asid) {
      ctx.engine->FlushVaddrPage(ctx, va, wide, asid);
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

void WriteBytesPhys(AddressSpace& bus, Addr paddr, const std::vector<uint8_t>& bytes) {
  uint8_t* dst = bus.DramHostPtr(paddr, bytes.size());
  ASSERT_NE(dst, nullptr);
  std::memcpy(dst, bytes.data(), bytes.size());
}

void WriteU64Phys(AddressSpace& bus, Addr paddr, uint64_t val) {
  ASSERT_TRUE(bus.WritePhys(paddr, 8U, val));
}

void WriteRel32(std::vector<uint8_t>& code, size_t disp_offset, size_t target_offset) {
  const int32_t rel = static_cast<int32_t>(static_cast<int64_t>(target_offset) -
                                           static_cast<int64_t>(disp_offset + 4U));
  std::memcpy(code.data() + disp_offset, &rel, 4U);
}

// Emits `MOV r64, imm32` (`48 C7 C0 imm32` for RAX).
void EmitMovRaxImm32(X86Asm& a, uint32_t imm) {
  a.Rex(true, false, false, false).EmitByte(0xC7U).EmitByte(0xC0U).EmitU32(imm);
}

// Emits `LIDT [RAX]` (`0F 01 18`).
void EmitLidtRax(X86Asm& a) {
  a.EmitByte(0x0FU).EmitByte(0x01U).EmitByte(0x18U);
}

// Emits `LTR AX` (`0F 00 D8`).
void EmitLtrAx(X86Asm& a) {
  a.EmitByte(0x0FU).EmitByte(0x00U).EmitByte(0xD8U);
}

// Emits `INVLPG [R10]` (`41 0F 01 3A`).
void EmitInvlpgR10(X86Asm& a) {
  a.Rex(false, false, false, true).EmitByte(0x0FU).EmitByte(0x01U).EmitByte(0x3AU);
}

// Emits `REX.W SYSRET` (`SYSRETQ`: `48 0F 07`).
void EmitSysretq(X86Asm& a) {
  a.Rex(true, false, false, false).Sysret();
}

// Emits an 8-byte GDT code/data segment descriptor.
constexpr uint64_t MakeSegDesc64(uint8_t access, uint8_t gran_flags) noexcept {
  return 0x0000'0000'0000'FFFFULL | (static_cast<uint64_t>(access) << 40) |
         (static_cast<uint64_t>(0x0FU | gran_flags) << 48);
}

// Writes a 16-byte 64-bit IDT interrupt/trap gate descriptor.
void WriteIdtGate64(AddressSpace& bus, Addr idt_base, uint8_t vector, uint64_t handler_rip,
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

// Builds a minimal `EM_X86_64` ELF64 binary for Test 1:
//   - Saves boot `RSI` into `R13`.
//   - Computes `fib(10) = 55` into `R12`.
//   - Copies `"OK!\n"` from `kSrcStr` to `kDstStr` via `REP MOVSB`.
//   - Emits `"OK!\n"` from `kDstStr` to COM1 port `0x3F8` via `OUT DX, AL`.
//   - Halts cleanly via `HLT`.
constexpr Addr kElfEntryPc = 0x1000ULL;
constexpr Addr kElfSrcStr = 0x2000ULL;
constexpr Addr kElfDstStr = 0x2100ULL;
constexpr Addr kElfBootParams = 0x3000ULL;
constexpr char kExpectedSerial[] = "OK!\n";

void BuildBareMetalX86Elf(const std::filesystem::path& elf_path) {
  X86Asm a;
  // Save `boot_params_addr` (`RSI`) into `R13`.
  a.MovRegReg(8U, X86Gpr::R13, X86Gpr::RSI);

  // Compute Fibonacci(10) = 55:
  //   RAX = 0 (a), RBX = 1 (b), RCX = 10 (n).
  a.Xor(4U, X86Gpr::RAX, X86Gpr::RAX);
  a.MovRegImm32(X86Gpr::RBX, 1U);
  a.MovRegImm32(X86Gpr::RCX, 10U);
  const size_t fib_loop = a.Size();
  a.MovRegReg(8U, X86Gpr::RDX, X86Gpr::RAX);
  a.Add(8U, X86Gpr::RDX, X86Gpr::RBX);
  a.MovRegReg(8U, X86Gpr::RAX, X86Gpr::RBX);
  a.MovRegReg(8U, X86Gpr::RBX, X86Gpr::RDX);
  a.Dec(8U, X86Gpr::RCX);
  const int8_t fib_rel =
      static_cast<int8_t>(static_cast<int64_t>(fib_loop) - static_cast<int64_t>(a.Size() + 2U));
  a.JccRel8(5U /*JNE*/, fib_rel);
  a.MovRegReg(8U, X86Gpr::R12, X86Gpr::RAX);  // R12 = fib(10) = 55

  // Copy `"OK!\n"` from `kElfSrcStr` to `kElfDstStr` using `REP MOVSB`.
  a.Cld();
  a.MovRegImm64(X86Gpr::RSI, kElfSrcStr);
  a.MovRegImm64(X86Gpr::RDI, kElfDstStr);
  a.MovRegImm32(X86Gpr::RCX, 4U);
  a.Rep().Movs(1U);

  // Emit all 4 copied bytes to COM1 (`0x3F8`) using `OUT DX, AL`.
  a.MovRegImm64(X86Gpr::RSI, kElfDstStr);
  a.MovRegImm32(X86Gpr::RCX, 4U);
  a.MovRegImm32(X86Gpr::RDX, 0x3F8U);
  const size_t out_loop = a.Size();
  a.Lods(1U);
  a.OutDx(1U);
  a.Dec(8U, X86Gpr::RCX);
  const int8_t out_rel =
      static_cast<int8_t>(static_cast<int64_t>(out_loop) - static_cast<int64_t>(a.Size() + 2U));
  a.JccRel8(5U /*JNE*/, out_rel);

  a.Hlt();

  ELFIO::elfio writer;
  writer.create(ELFIO::ELFCLASS64, ELFIO::ELFDATA2LSB);
  writer.set_os_abi(ELFIO::ELFOSABI_NONE);
  writer.set_type(ELFIO::ET_EXEC);
  writer.set_machine(ELFIO::EM_X86_64);

  auto add_seg = [&](const char* name, Addr paddr, const void* data, size_t size,
                     ELFIO::Elf_Xword sec_flags, ELFIO::Elf_Word seg_flags) {
    ELFIO::section* sec = writer.sections.add(name);
    sec->set_type(ELFIO::SHT_PROGBITS);
    sec->set_flags(sec_flags);
    sec->set_addr_align(16U);
    sec->set_data(static_cast<const char*>(data), static_cast<ELFIO::Elf_Word>(size));

    ELFIO::segment* seg = writer.segments.add();
    seg->set_type(ELFIO::PT_LOAD);
    seg->set_virtual_address(paddr);
    seg->set_physical_address(paddr);
    seg->set_flags(seg_flags);
    seg->set_align(0x1000U);
    seg->add_section_index(sec->get_index(), sec->get_addr_align());
  };

  add_seg(".text", kElfEntryPc, a.Bytes().data(), a.Bytes().size(),
          ELFIO::SHF_ALLOC | ELFIO::SHF_EXECINSTR, ELFIO::PF_R | ELFIO::PF_X);
  add_seg(".rodata", kElfSrcStr, kExpectedSerial, 4U, ELFIO::SHF_ALLOC, ELFIO::PF_R);

  writer.set_entry(kElfEntryPc);
  ASSERT_TRUE(writer.save(elf_path.string()));
}

struct BareMetalElfResult {
  prism::CpuState cpu{};
  std::string serial;
  std::string copied;
  bool halted = false;
};

BareMetalElfResult RunBareMetalElf(const std::filesystem::path& elf_path, bool use_jit) {
  AddressSpace bus(kDramBase, kDramSize);
  auto loaded = prism::LoadElf64(elf_path.string(), bus, GuestArch::X86_64);
  EXPECT_TRUE(loaded.IsOk()) << loaded.GetStatus().Message();

  IoPortSpace io_ports;
  StubSerialPort serial;
  EXPECT_TRUE(io_ports.RegisterPortRange(0x3F8U, 8U, &serial).IsOk());

  X86TestHarness h(bus, &io_ports, use_jit);
  CpuBootParams boot{};
  boot.entry_pc = loaded.Value().entry_pc;
  boot.arch_boot_args[0] = kElfBootParams;  // -> RSI
  boot.arch_boot_args[1] = 0ULL;            // flat Long Mode (CR0.PG = 0)
  boot.arch_boot_args[2] = 0ULL;
  h.Boot(boot);
  h.RunUntilHlt();

  BareMetalElfResult out{};
  out.cpu = h.ctx.cpu;
  out.serial = serial.Output();
  const uint8_t* dst = bus.DramHostPtr(kElfDstStr, 4U);
  if (dst != nullptr) {
    out.copied.assign(reinterpret_cast<const char*>(dst), 4U);
  }
  out.halted = h.x86->IsWfiRequested();
  return out;
}

TEST(X86BareMetalTest, BareMetalElf64ComputeAndIoPortOutput) {
  const auto tmp_elf = std::filesystem::temp_directory_path() / "prism_x86_baremetal_test.elf";
  BuildBareMetalX86Elf(tmp_elf);

  // Verify `LoadElf64` rejects `EM_X86_64` when a different guest arch is expected.
  {
    AddressSpace check_bus(kDramBase, kDramSize);
    EXPECT_FALSE(prism::LoadElf64(tmp_elf.string(), check_bus, GuestArch::RISCV64).IsOk());
  }

  const BareMetalElfResult ir = RunBareMetalElf(tmp_elf, /*use_jit=*/false);
  const BareMetalElfResult jit = RunBareMetalElf(tmp_elf, /*use_jit=*/true);
  std::filesystem::remove(tmp_elf);

  ASSERT_TRUE(ir.halted);
  ASSERT_TRUE(jit.halted);
  EXPECT_EQ(ir.serial, kExpectedSerial);
  EXPECT_EQ(jit.serial, kExpectedSerial);
  EXPECT_EQ(ir.copied, kExpectedSerial);
  EXPECT_EQ(jit.copied, kExpectedSerial);
  EXPECT_EQ(ir.cpu.gpr[static_cast<size_t>(X86Gpr::R12)], 55ULL);
  EXPECT_EQ(ir.cpu.gpr[static_cast<size_t>(X86Gpr::R13)], kElfBootParams);

  for (size_t r = 0U; r < 16U; ++r) {
    EXPECT_EQ(jit.cpu.gpr[r], ir.cpu.gpr[r]) << "GPR mismatch at reg " << r;
  }
}

struct Ring3RunResult {
  prism::CpuState cpu{};
  uint64_t val0 = 0ULL;
  uint64_t val1 = 0ULL;
  uint8_t final_cpl = 0xFFU;
  bool halted = false;
};

Ring3RunResult RunRing3SyscallAndDemandPf(bool use_jit) {
  constexpr uint64_t kPteP = uint64_t{1} << 0;
  constexpr uint64_t kPteRw = uint64_t{1} << 1;
  constexpr uint64_t kPteU = uint64_t{1} << 2;

  constexpr Addr kKernelEntry = 0x1000ULL;
  constexpr Addr kPfHandler = 0x2000ULL;
  constexpr Addr kSyscallHandler = 0x3000ULL;
  constexpr Addr kUserEntry = 0x4000ULL;
  constexpr Addr kKernelStackTop = 0x5FF0ULL;
  constexpr Addr kTablesPage = 0x6000ULL;
  constexpr Addr kGdtBase = kTablesPage + 0x000ULL;
  constexpr Addr kIdtBase = kTablesPage + 0x100ULL;
  constexpr Addr kIdtrDesc = kTablesPage + 0x400ULL;
  constexpr Addr kTssBase = kTablesPage + 0x500ULL;
  constexpr Addr kUserStackTop = 0x7F00ULL;

  constexpr Addr kPml4 = 0x8000ULL;
  constexpr Addr kPdpt = 0x9000ULL;
  constexpr Addr kPd = 0xA000ULL;
  constexpr Addr kPt = 0xB000ULL;

  constexpr Addr kDemandVa = 0x0002'0000ULL;
  constexpr Addr kDemandPa = 0x0003'0000ULL;
  constexpr uint64_t kPayload = 0xCAFE'BABE'1234'5678ULL;
  constexpr uint64_t kSyscallDelta = 0x42ULL;
  constexpr uint64_t kUserDelta = 0x11ULL;

  AddressSpace bus(kDramBase, kDramSize);

  // Build 4-level identity page tables (leaving `kDemandVa` initially unmapped).
  WriteU64Phys(bus, kPml4 + 0U * 8U, kPdpt | kPteP | kPteRw | kPteU);
  WriteU64Phys(bus, kPdpt + 0U * 8U, kPd | kPteP | kPteRw | kPteU);
  WriteU64Phys(bus, kPd + 0U * 8U, kPt | kPteP | kPteRw | kPteU);

  for (Addr p = 0x1ULL; p <= 0xBULL; ++p) {
    uint64_t flags = kPteP | kPteRw;
    if (p == 0x4ULL || p == 0x7ULL) {
      flags |= kPteU;  // User text (`0x4000`) and user stack (`0x7000`).
    }
    WriteU64Phys(bus, kPt + p * 8U, (p << 12) | flags);
  }
  // Explicitly leave PT entry for `kDemandVa` (`0x20`) not present (`0`).
  WriteU64Phys(bus, kPt + (kDemandVa >> 12) * 8U, 0ULL);

  // GDT layout matching `SYSCALL`/`SYSRETQ` (`STAR[47:32]=0x08`, `STAR[63:48]=0x10`):
  //   0x00: null
  //   0x08: Ring 0 64-bit code (`L=1, DPL=0`)
  //   0x10: Ring 0 data (`D/B=1, DPL=0`)
  //   0x18: Ring 3 data (`D/B=1, DPL=3`) -> SS = 0x1B
  //   0x20: Ring 3 64-bit code (`L=1, DPL=3`) -> CS = 0x23
  //   0x28: 64-bit available TSS descriptor (16 bytes)
  WriteU64Phys(bus, kGdtBase + 0x08ULL, MakeSegDesc64(0x9BU, 0xA0U));
  WriteU64Phys(bus, kGdtBase + 0x10ULL, MakeSegDesc64(0x93U, 0xC0U));
  WriteU64Phys(bus, kGdtBase + 0x18ULL, MakeSegDesc64(0xF3U, 0xC0U));
  WriteU64Phys(bus, kGdtBase + 0x20ULL, MakeSegDesc64(0xFBU, 0xA0U));

  const uint64_t tss_lo = 0x67ULL | ((kTssBase & 0xFFFFULL) << 16) |
                          (((kTssBase >> 16) & 0xFFULL) << 32) | (uint64_t{0x89} << 40) |
                          (((kTssBase >> 24) & 0xFFULL) << 56);
  const uint64_t tss_hi = (kTssBase >> 32) & 0xFFFF'FFFFULL;
  WriteU64Phys(bus, kGdtBase + 0x28ULL, tss_lo);
  WriteU64Phys(bus, kGdtBase + 0x30ULL, tss_hi);

  // TSS64.RSP0 at offset 4.
  uint8_t* tss_rsp0 = bus.DramHostPtr(kTssBase + 4U, 8U);
  EXPECT_NE(tss_rsp0, nullptr);
  std::memcpy(tss_rsp0, &kKernelStackTop, 8U);

  // IDT64 vector 14 (`#PF`) -> interrupt gate `0x8E`, selector `0x08`.
  WriteIdtGate64(bus, kIdtBase, 14U, kPfHandler, 0x08U, 0x8EU);
  const uint16_t idtr_limit = 0x01FFU;
  uint8_t* idtr_ptr = bus.DramHostPtr(kIdtrDesc, 10U);
  EXPECT_NE(idtr_ptr, nullptr);
  std::memcpy(idtr_ptr, &idtr_limit, 2U);
  std::memcpy(idtr_ptr + 2U, &kIdtBase, 8U);

  // Kernel entry (`0x1000`): load IDTR/TR, enable `SYSCALL`/`SYSRETQ`, `IRETQ` to Ring 3.
  {
    X86Asm a;
    a.MovRegImm64(X86Gpr::RSP, kKernelStackTop);
    a.MovRegImm64(X86Gpr::RAX, kIdtrDesc);
    EmitLidtRax(a);
    a.MovRegImm32(X86Gpr::RAX, 0x28U);
    EmitLtrAx(a);

    auto emit_wrmsr = [&](uint32_t msr, uint64_t val) {
      a.MovRegImm32(X86Gpr::RCX, msr);
      a.MovRegImm32(X86Gpr::RAX, static_cast<uint32_t>(val & 0xFFFF'FFFFULL));
      a.MovRegImm32(X86Gpr::RDX, static_cast<uint32_t>(val >> 32));
      a.Wrmsr();
    };
    emit_wrmsr(prism::kX86MsrEfer, prism::kX86EferLme | prism::kX86EferLma | prism::kX86EferSce);
    emit_wrmsr(prism::kX86MsrStar, (0x0010ULL << 48) | (0x0008ULL << 32));
    emit_wrmsr(prism::kX86MsrLstar, kSyscallHandler);
    emit_wrmsr(prism::kX86MsrSfmask, prism::kX86RflagsIf);

    a.Xor(4U, X86Gpr::R8, X86Gpr::R8);    // syscall completion flag = 0
    a.Xor(4U, X86Gpr::R12, X86Gpr::R12);  // #PF count = 0

    // Push Ring-3 `IRETQ` frame: SS, RSP, RFLAGS, CS, RIP.
    a.PushImm(0x1B);
    a.MovRegImm64(X86Gpr::RAX, kUserStackTop);
    a.Push(X86Gpr::RAX);
    a.PushImm(0x202);
    a.PushImm(0x23);
    a.MovRegImm64(X86Gpr::RAX, kUserEntry);
    a.Push(X86Gpr::RAX);
    a.Iretq();
    WriteBytesPhys(bus, kKernelEntry, a.Bytes());
  }

  // `#PF` handler (`0x2000`): records CR2/error code, maps `kDemandVa -> kDemandPa`,
  // executes `INVLPG [R10]`, increments `R12`, pops error code, and executes `IRETQ`
  // while preserving user GPRs (`RBX`, `RDX`) across the fault!
  {
    X86Asm a;
    a.MovFromCr(X86Gpr::R10, 2U);  // R10 = faulting linear address
    a.Pop(X86Gpr::R9);             // R9 = #PF error code (R11 is clobbered by SYSCALL)
    a.Push(X86Gpr::RBX);
    a.Push(X86Gpr::RDX);
    a.MovRegImm64(X86Gpr::RBX, kPt + (kDemandVa >> 12) * 8U);
    a.MovRegImm64(X86Gpr::RDX, kDemandPa | kPteP | kPteRw | kPteU);
    a.StoreMem(8U, X86Gpr::RBX, 0, X86Gpr::RDX);
    EmitInvlpgR10(a);
    a.Inc(8U, X86Gpr::R12);
    a.Pop(X86Gpr::RDX);
    a.Pop(X86Gpr::RBX);
    a.Iretq();
    WriteBytesPhys(bus, kPfHandler, a.Bytes());
  }

  // `SYSCALL` handler (`0x3000`):
  //   - First call (`R8 == 0`): records saved user RIP (`RCX`) in `R13`, arg in `R14`,
  //     adds `RDI` into `RAX` / `R15`, sets `R8 = 1`, and returns via `SYSRETQ`.
  //   - Second call (`R8 != 0`): halts cleanly in Ring 0 via `HLT`.
  {
    X86Asm a;
    a.CmpImm(8U, X86Gpr::R8, 0);
    const size_t jne_disp = a.Size() + 2U;
    a.JccRel32(5U /*JNE*/, 0);
    a.MovRegReg(8U, X86Gpr::R13, X86Gpr::RCX);
    a.MovRegReg(8U, X86Gpr::R14, X86Gpr::RAX);
    a.Add(8U, X86Gpr::RAX, X86Gpr::RDI);
    a.MovRegReg(8U, X86Gpr::R15, X86Gpr::RAX);
    a.MovRegImm32(X86Gpr::R8, 1U);
    EmitSysretq(a);

    const size_t halt_off = a.Size();
    a.Hlt();
    std::vector<uint8_t> code = a.Bytes();
    WriteRel32(code, jne_disp, halt_off);
    WriteBytesPhys(bus, kSyscallHandler, code);
  }

  // Ring 3 user entry (`0x4000`):
  //   - Writes `kPayload` to unmapped `kDemandVa` (triggers demand `#PF`, retried after map).
  //   - Reads it back, adds `kUserDelta`, invokes `SYSCALL` with `RDI = kSyscallDelta`.
  //   - Stores returned `RAX` to `[kDemandVa + 8]`, then invokes `SYSCALL` again to halt.
  Addr expected_user_ret_rip = 0ULL;
  {
    X86Asm a;
    a.MovRegImm64(X86Gpr::RBX, kDemandVa);
    a.MovRegImm64(X86Gpr::RAX, kPayload);
    a.StoreMem(8U, X86Gpr::RBX, 0, X86Gpr::RAX);
    a.LoadMem(8U, X86Gpr::RAX, X86Gpr::RBX, 0);
    a.AddImm(8U, X86Gpr::RAX, static_cast<int32_t>(kUserDelta));
    a.MovRegImm32(X86Gpr::RDI, static_cast<uint32_t>(kSyscallDelta));
    a.Syscall();
    expected_user_ret_rip = kUserEntry + a.Size();
    a.StoreMem(8U, X86Gpr::RBX, 8, X86Gpr::RAX);
    a.Syscall();
    WriteBytesPhys(bus, kUserEntry, a.Bytes());
  }

  X86TestHarness h(bus, /*io=*/nullptr, use_jit);
  CpuBootParams boot{};
  boot.entry_pc = kKernelEntry;
  boot.arch_boot_args[1] = kPml4;
  boot.arch_boot_args[2] = kGdtBase;
  h.Boot(boot);
  h.RunUntilHlt();

  Ring3RunResult out{};
  out.cpu = h.ctx.cpu;
  (void)bus.ReadPhys(kDemandPa, 8U, out.val0);
  (void)bus.ReadPhys(kDemandPa + 8U, 8U, out.val1);
  out.final_cpl = h.x86->SysRegs().Cpl();
  out.halted = h.x86->IsWfiRequested();
  EXPECT_EQ(out.cpu.gpr[static_cast<size_t>(X86Gpr::R13)], expected_user_ret_rip);
  return out;
}

TEST(X86BareMetalTest, PagingRing3SyscallSysretAndDemandPageFault) {
  const Ring3RunResult ir = RunRing3SyscallAndDemandPf(/*use_jit=*/false);
  const Ring3RunResult jit = RunRing3SyscallAndDemandPf(/*use_jit=*/true);

  ASSERT_TRUE(ir.halted);
  ASSERT_TRUE(jit.halted);
  EXPECT_EQ(ir.final_cpl, 0U);
  EXPECT_EQ(jit.final_cpl, 0U);

  // Demand `#PF` fired exactly once on user write to non-present `0x20000`.
  EXPECT_EQ(ir.cpu.gpr[static_cast<size_t>(X86Gpr::R10)], 0x0002'0000ULL);
  EXPECT_EQ(ir.cpu.gpr[static_cast<size_t>(X86Gpr::R9)], 0x6ULL);  // U=1, W=1, P=0
  EXPECT_EQ(ir.cpu.gpr[static_cast<size_t>(X86Gpr::R12)], 1ULL);
  EXPECT_EQ(ir.val0, 0xCAFE'BABE'1234'5678ULL);
  EXPECT_EQ(ir.val1, 0xCAFE'BABE'1234'5678ULL + 0x11ULL + 0x42ULL);
  EXPECT_EQ(jit.val0, ir.val0);
  EXPECT_EQ(jit.val1, ir.val1);

  for (size_t r = 0U; r < 16U; ++r) {
    EXPECT_EQ(jit.cpu.gpr[r], ir.cpu.gpr[r]) << "GPR mismatch at reg " << r;
  }
}

struct StraddleSmcResult {
  prism::CpuState cpu{};
  bool non_straddle_ok = false;
  bool straddle_flag_ok = false;
  size_t smc_page1_hits = 0U;
  size_t smc_page0_hits = 0U;
  uint64_t page_invalidations = 0ULL;
  bool halted = false;
};

StraddleSmcResult RunCrossPageStraddleAndSmc(bool use_jit) {
  constexpr uint64_t kPteP = uint64_t{1} << 0;
  constexpr uint64_t kPteRw = uint64_t{1} << 1;

  constexpr Addr kPml4 = 0x8000ULL;
  constexpr Addr kPdpt = 0x9000ULL;
  constexpr Addr kPd = 0xA000ULL;
  constexpr Addr kPt = 0xB000ULL;

  constexpr Addr kPage0 = 0x10000ULL;
  constexpr Addr kPage1 = 0x11000ULL;
  constexpr Addr kDriver = 0x12000ULL;
  constexpr Addr kStraddlePc = 0x10FFBULL;

  AddressSpace bus(kDramBase, kDramSize);
  WriteU64Phys(bus, kPml4, kPdpt | kPteP | kPteRw);
  WriteU64Phys(bus, kPdpt, kPd | kPteP | kPteRw);
  WriteU64Phys(bus, kPd, kPt | kPteP | kPteRw);
  WriteU64Phys(bus, kPt + (kPage0 >> 12) * 8U, kPage0 | kPteP | kPteRw);
  WriteU64Phys(bus, kPt + (kDriver >> 12) * 8U, kDriver | kPteP | kPteRw);
  // Leave `kPage1` (`0x11000`) explicitly unmapped first!
  WriteU64Phys(bus, kPt + (kPage1 >> 12) * 8U, 0ULL);

  StraddleSmcResult out{};
  X86TestHarness h(bus, /*io=*/nullptr, use_jit);

  // Part A: 5-byte `JMP rel32` at `0x10FFB..0x10FFF` ending cleanly on page 0.
  {
    X86Asm tail;
    const int32_t rel =
        static_cast<int32_t>(static_cast<int64_t>(kDriver) - static_cast<int64_t>(kStraddlePc + 5));
    tail.JmpRel32(rel);
    EXPECT_EQ(tail.Size(), 5U);
    WriteBytesPhys(bus, kStraddlePc, tail.Bytes());

    X86Asm drv;
    drv.MovRegImm32(X86Gpr::R8, 0x1111U);
    drv.Hlt();
    WriteBytesPhys(bus, kDriver, drv.Bytes());

    CpuBootParams boot{};
    boot.entry_pc = kStraddlePc;
    boot.arch_boot_args[1] = kPml4;
    h.Boot(boot);

    // `PrepareTbFetch` must NOT translate `0x11000` when the instruction ends at `0x10FFF`.
    const prism::TbFetchResult fe =
        h.x86->PrepareTbFetch(h.ctx, kStraddlePc, /*has_breakpoints=*/false, /*isa_profile=*/0U,
                              /*mark_before_lookup=*/false, nullptr, /*trace_trap=*/false, nullptr);
    EXPECT_EQ(fe.outcome, prism::TbFetchResult::Outcome::READY);
    EXPECT_FALSE(fe.is_straddle);
    EXPECT_EQ(fe.phys_page1, prism::kInvalidPhysPage);
    EXPECT_EQ(fe.spec_flags & prism::kTbSpecFlagStraddle, 0U);

    h.RunUntilHlt();
    out.non_straddle_ok =
        h.x86->IsWfiRequested() && (h.ctx.cpu.gpr[static_cast<size_t>(X86Gpr::R8)] == 0x1111ULL);
  }

  // Part B: map `kPage1` (`0x11000`), install 7-byte straddling `MOV RAX, imm32`
  // (`48 C7 C0 11 22 33 44`) at `0x10FFB..0x11001` followed by `JMP kDriver` at `0x11002`.
  WriteU64Phys(bus, kPt + (kPage1 >> 12) * 8U, kPage1 | kPteP | kPteRw);
  {
    X86Asm straddle;
    EmitMovRaxImm32(straddle, 0x4433'2211U);
    EXPECT_EQ(straddle.Size(), 7U);
    const int32_t rel = static_cast<int32_t>(static_cast<int64_t>(kDriver) -
                                             static_cast<int64_t>(kStraddlePc + 7U + 5U));
    straddle.JmpRel32(rel);
    WriteBytesPhys(bus, kStraddlePc, straddle.Bytes());

    // Driver at `0x12000` runs 3 passes over the straddling instruction:
    //   - Pass 0: records `R9 = RAX` (`0x44332211`), patches page-1 bytes
    //     `[0x11000..0x11001]` from `33 44` to `55 66`, loops back to `kStraddlePc`.
    //   - Pass 1: records `R10 = RAX` (`0x66552211`), patches page-0 byte
    //     `[0x10FFE]` from `11` to `AA`, loops back to `kStraddlePc`.
    //   - Pass 2: records `R11 = RAX` (`0x665522AA`), executes `HLT`.
    X86Asm d;
    d.CmpImm(8U, X86Gpr::RCX, 0);
    const size_t jne0 = d.Size() + 2U;
    d.JccRel32(5U /*JNE*/, 0);
    d.MovRegReg(8U, X86Gpr::R9, X86Gpr::RAX);
    d.MovRegImm64(X86Gpr::RBX, kPage1);
    d.MovRegImm32(X86Gpr::RDX, 0x6655U);
    d.StoreMem(2U, X86Gpr::RBX, 0, X86Gpr::RDX);
    d.Inc(8U, X86Gpr::RCX);
    d.MovRegImm64(X86Gpr::RBX, kStraddlePc);
    d.JmpReg(X86Gpr::RBX);

    const size_t pass1 = d.Size();
    d.CmpImm(8U, X86Gpr::RCX, 1);
    const size_t jne1 = d.Size() + 2U;
    d.JccRel32(5U /*JNE*/, 0);
    d.MovRegReg(8U, X86Gpr::R10, X86Gpr::RAX);
    d.MovRegImm64(X86Gpr::RBX, kStraddlePc + 3U);  // `0x10FFE` (page 0)
    d.MovRegImm32(X86Gpr::RDX, 0xAAU);
    d.StoreMem(1U, X86Gpr::RBX, 0, X86Gpr::RDX);
    d.Inc(8U, X86Gpr::RCX);
    d.MovRegImm64(X86Gpr::RBX, kStraddlePc);
    d.JmpReg(X86Gpr::RBX);

    const size_t pass2 = d.Size();
    d.MovRegReg(8U, X86Gpr::R11, X86Gpr::RAX);
    d.Hlt();

    std::vector<uint8_t> drv_bytes = d.Bytes();
    WriteRel32(drv_bytes, jne0, pass1);
    WriteRel32(drv_bytes, jne1, pass2);
    WriteBytesPhys(bus, kDriver, drv_bytes);
  }

  // Fresh boot after replacing Part A code pages with Part B straddle code.
  h.smc_writes.clear();
  if (use_jit) {
    h.ctx.engine->FlushAll(h.ctx);
    bus.ClearAllCodePages(0U);
  }
  CpuBootParams boot{};
  boot.entry_pc = kStraddlePc;
  boot.arch_boot_args[1] = kPml4;
  h.Boot(boot);
  h.x86->FlushAllTlb(h.ctx);

  const prism::TbFetchResult fe_straddle =
      h.x86->PrepareTbFetch(h.ctx, kStraddlePc, /*has_breakpoints=*/false, /*isa_profile=*/0U,
                            /*mark_before_lookup=*/false, nullptr, /*trace_trap=*/false, nullptr);
  out.straddle_flag_ok = (fe_straddle.outcome == prism::TbFetchResult::Outcome::READY) &&
                         fe_straddle.is_straddle && (fe_straddle.phys_page1 == kPage1) &&
                         ((fe_straddle.spec_flags & prism::kTbSpecFlagStraddle) != 0U);

  h.RunUntilHlt();
  out.cpu = h.ctx.cpu;
  out.halted = h.x86->IsWfiRequested();
  out.page_invalidations = h.ctx.stats.page_invalidations;
  for (Addr pa : h.smc_writes) {
    if ((pa & ~prism::kPageMask) == kPage1) {
      ++out.smc_page1_hits;
    } else if ((pa & ~prism::kPageMask) == kPage0) {
      ++out.smc_page0_hits;
    }
  }
  return out;
}

TEST(X86BareMetalTest, CrossPageStraddleTbAndSelfModifyingCode) {
  const StraddleSmcResult ir = RunCrossPageStraddleAndSmc(/*use_jit=*/false);
  const StraddleSmcResult jit = RunCrossPageStraddleAndSmc(/*use_jit=*/true);

  ASSERT_TRUE(ir.non_straddle_ok);
  ASSERT_TRUE(jit.non_straddle_ok);
  ASSERT_TRUE(ir.straddle_flag_ok);
  ASSERT_TRUE(jit.straddle_flag_ok);
  ASSERT_TRUE(ir.halted);
  ASSERT_TRUE(jit.halted);

  EXPECT_EQ(ir.cpu.gpr[static_cast<size_t>(X86Gpr::R9)], 0x4433'2211ULL);
  EXPECT_EQ(ir.cpu.gpr[static_cast<size_t>(X86Gpr::R10)], 0x6655'2211ULL);
  EXPECT_EQ(ir.cpu.gpr[static_cast<size_t>(X86Gpr::R11)], 0x6655'22AAULL);

  EXPECT_EQ(jit.cpu.gpr[static_cast<size_t>(X86Gpr::R9)], 0x4433'2211ULL);
  EXPECT_EQ(jit.cpu.gpr[static_cast<size_t>(X86Gpr::R10)], 0x6655'2211ULL);
  EXPECT_EQ(jit.cpu.gpr[static_cast<size_t>(X86Gpr::R11)], 0x6655'22AAULL);

  // Under JIT, overwriting both page 1 and page 0 of the straddling TB must
  // trigger `on_code_page_write` and invalidate the cached straddle TB.
  EXPECT_GE(jit.smc_page1_hits, 1U);
  EXPECT_GE(jit.smc_page0_hits, 1U);
  EXPECT_GE(jit.page_invalidations, 2ULL);
}

TEST(X86BareMetalTest, X86CpuGdbContractAndSipiReset) {
  AddressSpace bus(kDramBase, kDramSize);
  CpuContext ctx(1U);
  auto cpu = std::make_unique<X86Cpu>(bus, ctx.tlb, /*cpu_id=*/1U);
  X86Cpu* raw = cpu.get();
  ctx.arch = std::move(cpu);

  // Secondary AP starts powered off waiting for SIPI.
  CpuBootParams boot{};
  boot.entry_pc = 0x1000ULL;
  boot.secondary_start_off = true;
  ctx.ResetToBoot(boot, /*is_warm_reboot=*/false);
  EXPECT_TRUE(raw->IsPoweredOff());
  EXPECT_FALSE(raw->HasPendingPowerOn());
  EXPECT_EQ(raw->FormatThreadExtraInfo(ctx), "CPU 1 (OFF)");

  ASSERT_TRUE(raw->RequestSipi(0x08U));
  EXPECT_TRUE(raw->HasPendingPowerOn());
  ASSERT_TRUE(raw->ConsumePendingPowerOn(ctx));
  EXPECT_FALSE(raw->IsPoweredOff());
  EXPECT_EQ(raw->SysRegs().ExecMode(), prism::X86ExecMode::REAL_16);
  EXPECT_EQ(raw->SysRegs().Seg(prism::X86Seg::CS).selector, 0x0800U);
  EXPECT_EQ(raw->SysRegs().Seg(prism::X86Seg::CS).base, 0x8000ULL);
  EXPECT_EQ(ctx.cpu.pc, 0ULL);

  // Core GDB register contract (`RAX..R15`, `RIP = 16`, `EFLAGS = 17`).
  EXPECT_EQ(raw->Arch(), GuestArch::X86_64);
  EXPECT_EQ(raw->GdbCoreRegCount(), 18U);
  EXPECT_EQ(raw->GdbPcRegNum(), 16U);
  EXPECT_EQ(raw->GdbCoreRegByteSize(0U), 8U);
  EXPECT_EQ(raw->GdbCoreRegByteSize(16U), 8U);
  EXPECT_EQ(raw->GdbCoreRegByteSize(17U), 4U);

  const auto xml = raw->BuildGdbTargetXmlMap();
  ASSERT_TRUE(xml.contains("target.xml"));
  EXPECT_NE(xml.at("target.xml").find("i386:x86-64"), std::string::npos);

  const std::vector<uint8_t> rax_in = {0x78, 0x56, 0x34, 0x12, 0xEF, 0xCD, 0xAB, 0x90};
  ASSERT_TRUE(raw->WriteGdbReg(ctx, 0U, rax_in));
  std::vector<uint8_t> rax_out;
  ASSERT_TRUE(raw->ReadGdbReg(ctx, 0U, rax_out));
  EXPECT_EQ(rax_out, rax_in);

  const std::vector<uint8_t> eflags_in = {0x46, 0x02, 0x00, 0x00};  // PF|ZF|IF|reserved1
  ASSERT_TRUE(raw->WriteGdbReg(ctx, 17U, eflags_in));
  std::vector<uint8_t> eflags_out;
  ASSERT_TRUE(raw->ReadGdbReg(ctx, 17U, eflags_out));
  EXPECT_EQ(eflags_out, eflags_in);

  const std::vector<uint8_t> payload = {0xDE, 0xAD, 0xBE, 0xEF};
  ASSERT_TRUE(raw->DebugWriteMemory(ctx, 0x2000ULL, payload));
  std::vector<uint8_t> readback;
  ASSERT_TRUE(raw->DebugReadMemory(ctx, 0x2000ULL, payload.size(), readback));
  EXPECT_EQ(readback, payload);
}

// Lightweight stub `X86ApicTarget` for verifying `HLT`, `IF`, NMI, IRQ, timer
// deadline, and triple-fault wake semantics in `X86Cpu`.
class StubApicTarget final : public prism::X86ApicTarget {
 public:
  uint8_t ReadTpr() const noexcept override { return tpr; }
  void WriteTpr(uint8_t v) noexcept override { tpr = v; }
  uint64_t ReadApicBase() const noexcept override { return apic_base; }
  void WriteApicBase(uint64_t v) noexcept override { apic_base = v; }
  uint64_t ReadTscDeadline() const noexcept override { return tsc_deadline; }
  void WriteTscDeadline(uint64_t v) noexcept override { tsc_deadline = v; }

  bool AcknowledgePendingVector(uint8_t& vector_out) noexcept override {
    if (!has_irq) {
      return false;
    }
    vector_out = irq_vector;
    has_irq = false;
    return true;
  }

  bool HasPendingInterrupt(bool if_enabled) const noexcept override {
    return if_enabled && has_irq;
  }

  bool HasPendingNmi() const noexcept override { return has_nmi; }
  void ConsumePendingNmi() noexcept override { has_nmi = false; }
  uint64_t TimerDeadline() const noexcept override { return timer_deadline; }

  uint8_t tpr = 0U;
  uint64_t apic_base = prism::X86SysRegBank::kDefaultApicBase | prism::X86SysRegBank::kApicBaseBsp;
  uint64_t tsc_deadline = 0ULL;
  uint64_t timer_deadline = std::numeric_limits<uint64_t>::max();
  uint8_t irq_vector = 0x40U;
  bool has_irq = false;
  bool has_nmi = false;
};

TEST(X86BareMetalTest, HltWakeIrqTripleFaultAndAtomicSipi) {
  constexpr Addr kCodePc = 0x1000ULL;
  constexpr Addr kHandlerPc = 0x2000ULL;
  constexpr Addr kIdtBase = 0x3000ULL;
  constexpr Addr kGdtBase = 0x3800ULL;
  constexpr Addr kStackTop = 0x4FF0ULL;
  constexpr uint64_t kTimerDeadline = 1234ULL;

  AddressSpace bus(kDramBase, kDramSize);
  // Populate Ring-0 64-bit code/data descriptors in GDT for IDT64 delivery.
  WriteU64Phys(bus, kGdtBase + 0x08ULL, MakeSegDesc64(0x9BU, 0xA0U));
  WriteU64Phys(bus, kGdtBase + 0x10ULL, MakeSegDesc64(0x93U, 0xC0U));

  StubApicTarget apic;
  apic.timer_deadline = kTimerDeadline;

  CpuContext ctx(0U);
  auto cpu = std::make_unique<X86Cpu>(bus, ctx.tlb, /*cpu_id=*/0U, /*io_ports=*/nullptr,
                                      /*on_code_page_write=*/nullptr, /*smp_mode=*/false,
                                      /*tsc_source=*/nullptr, &apic);
  X86Cpu* raw = cpu.get();
  ctx.arch = std::move(cpu);
  ctx.engine = prism::CreateIrInterpExecutionEngine(ExecutionOptions{});

  CpuRuntimeHooks hooks{};
  hooks.bus = &bus;
  raw->BindRuntimeHooks(ctx, hooks);

  // Set up minimal IDT64 entries for NMI (2) and external IRQ (0x40).
  WriteIdtGate64(bus, kIdtBase, static_cast<uint8_t>(prism::X86Exception::NMI), kHandlerPc, 0x08U,
                 0x8EU);
  WriteIdtGate64(bus, kIdtBase, 0x40U, kHandlerPc, 0x08U, 0x8EU);

  // 1. `CLI; HLT` (`IF == 0`): maskable IRQ and timer must NOT wake; NMI MUST wake
  //    and `DeliverPendingIrq` must clear `hlt_requested`.
  {
    X86Asm a;
    a.Cli().Hlt();
    WriteBytesPhys(bus, kCodePc, a.Bytes());

    CpuBootParams boot{};
    boot.entry_pc = kCodePc;
    boot.arch_boot_args[2] = kGdtBase;
    ctx.ResetToBoot(boot, /*is_warm_reboot=*/false);
    ctx.cpu.gpr[static_cast<size_t>(X86Gpr::RSP)] = kStackTop;
    raw->SysRegs().SetIdtr(prism::X86DescTable{kIdtBase, 0x07FFU});

    ASSERT_TRUE(ctx.engine->RunSlice(ctx, 16U, nullptr).IsOk());
    EXPECT_TRUE(raw->IsWfiRequested());
    EXPECT_FALSE(raw->Env().hlt_if_enabled);

    apic.has_irq = true;
    EXPECT_FALSE(raw->HasWfiWakeEvent());
    uint64_t snap_deadline = 0ULL;
    EXPECT_EQ(raw->SnapshotWfiWakeMask(snap_deadline), 0ULL);
    EXPECT_EQ(snap_deadline, std::numeric_limits<uint64_t>::max());
    EXPECT_FALSE(raw->DeliverPendingIrq(ctx, false, nullptr));
    EXPECT_TRUE(raw->IsWfiRequested());

    apic.has_nmi = true;
    EXPECT_TRUE(raw->HasWfiWakeEvent());
    EXPECT_TRUE(raw->DeliverPendingIrq(ctx, false, nullptr));
    EXPECT_FALSE(raw->IsWfiRequested());
    EXPECT_FALSE(apic.has_nmi);
    EXPECT_EQ(ctx.cpu.pc, kHandlerPc);
  }

  // 2. `STI; HLT` (`IF == 1`): maskable IRQ and timer wake cleanly, and
  //    `DeliverPendingIrq` clears `hlt_requested` when consuming the sole IRQ.
  {
    X86Asm a;
    a.Sti().Hlt();
    WriteBytesPhys(bus, kCodePc, a.Bytes());

    CpuBootParams boot{};
    boot.entry_pc = kCodePc;
    boot.arch_boot_args[2] = kGdtBase;
    ctx.ResetToBoot(boot, /*is_warm_reboot=*/false);
    ctx.cpu.gpr[static_cast<size_t>(X86Gpr::RSP)] = kStackTop;
    raw->SysRegs().SetIdtr(prism::X86DescTable{kIdtBase, 0x07FFU});

    // Execute `STI` and `HLT` (note `STI` ends the slice in `HelperX86CliSti`).
    ASSERT_TRUE(ctx.engine->RunSlice(ctx, 16U, nullptr).IsOk());
    ASSERT_TRUE(ctx.engine->RunSlice(ctx, 16U, nullptr).IsOk());
    EXPECT_TRUE(raw->IsWfiRequested());
    EXPECT_TRUE(raw->Env().hlt_if_enabled);

    uint64_t snap_deadline = 0ULL;
    EXPECT_EQ(raw->SnapshotWfiWakeMask(snap_deadline), 1ULL);
    EXPECT_EQ(snap_deadline, kTimerDeadline);

    apic.has_irq = true;
    EXPECT_TRUE(raw->HasWfiWakeEvent());
    EXPECT_TRUE(raw->DeliverPendingIrq(ctx, false, nullptr));
    EXPECT_FALSE(raw->IsWfiRequested());
    EXPECT_FALSE(apic.has_irq);
    EXPECT_EQ(ctx.cpu.pc, kHandlerPc);
  }

  // 3. Triple fault keeps the vCPU in shutdown even with NMI, IRQ, and a past
  //    timer deadline armed; `ResetToBoot` clears shutdown.
  {
    CpuBootParams boot{};
    boot.entry_pc = kCodePc;
    ctx.ResetToBoot(boot, /*is_warm_reboot=*/false);
    raw->SysRegs().SetIdtr(prism::X86DescTable{0ULL, 0U});
    prism::X86Rflags(ctx.cpu) |= prism::kX86RflagsIf;

    raw->DeliverPendingTrap(ctx, prism::MakeX86Exception(prism::X86Exception::UD), false, nullptr);
    EXPECT_TRUE(raw->IsTripleFaulted());
    EXPECT_TRUE(raw->IsWfiRequested());

    apic.has_nmi = true;
    apic.has_irq = true;
    apic.timer_deadline = 10ULL;
    EXPECT_FALSE(raw->HasWfiWakeEvent());
    EXPECT_FALSE(raw->DeliverPendingIrq(ctx, false, nullptr));
    uint64_t snap_deadline = 0ULL;
    EXPECT_EQ(raw->SnapshotWfiWakeMask(snap_deadline), 0ULL);
    EXPECT_EQ(snap_deadline, std::numeric_limits<uint64_t>::max());
    uint64_t next_deadline = 0ULL;
    EXPECT_FALSE(raw->ComputeNextTimerDeadline(100ULL, 5ULL, true, next_deadline));
    EXPECT_EQ(next_deadline, std::numeric_limits<uint64_t>::max());

    ctx.ResetToBoot(boot, /*is_warm_reboot=*/false);
    EXPECT_FALSE(raw->IsTripleFaulted());
    EXPECT_FALSE(raw->IsWfiRequested());
  }

  // 4. Atomic `power_state_` SIPI transitions reject duplicate/running SIPIs
  //    and preserve the winning vector without TOCTOU tearing.
  {
    CpuContext ap_ctx(1U);
    auto ap_cpu = std::make_unique<X86Cpu>(bus, ap_ctx.tlb, /*cpu_id=*/1U);
    X86Cpu* ap = ap_cpu.get();
    ap_ctx.arch = std::move(ap_cpu);

    CpuBootParams ap_boot{};
    ap_boot.entry_pc = kCodePc;
    ap_boot.secondary_start_off = true;
    ap_ctx.ResetToBoot(ap_boot, /*is_warm_reboot=*/false);
    EXPECT_TRUE(ap->IsPoweredOff());
    EXPECT_FALSE(ap->HasPendingPowerOn());

    EXPECT_TRUE(ap->RequestSipi(0x0AU));
    EXPECT_TRUE(ap->IsPoweredOff());
    EXPECT_TRUE(ap->HasPendingPowerOn());
    // Duplicate SIPI while pending must fail rather than overwriting the vector.
    EXPECT_FALSE(ap->RequestSipi(0x0BU));

    EXPECT_TRUE(ap->ConsumePendingPowerOn(ap_ctx));
    EXPECT_FALSE(ap->IsPoweredOff());
    EXPECT_FALSE(ap->HasPendingPowerOn());
    EXPECT_EQ(ap->SysRegs().Seg(prism::X86Seg::CS).selector, 0x0A00U);
    EXPECT_EQ(ap->SysRegs().Seg(prism::X86Seg::CS).base, 0xA000ULL);
    // Second consume and SIPI while running must both fail cleanly.
    EXPECT_FALSE(ap->ConsumePendingPowerOn(ap_ctx));
    EXPECT_FALSE(ap->RequestSipi(0x0CU));
  }
}

}  // namespace
