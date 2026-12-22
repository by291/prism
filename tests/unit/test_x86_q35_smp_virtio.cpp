// =============================================================================
// tests/unit/test_x86_q35_smp_virtio.cpp — Q35 4-CPU SMP & VirtIO PCIe Tests
// =============================================================================

#include <gtest/gtest.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <mutex>
#include <span>
#include <string>
#include <thread>
#include <vector>

#include "core/arch/x86_64/x86_apic_interface.hpp"
#include "core/arch/x86_64/x86_runtime_helpers.hpp"
#include "core/arch/x86_64/x86_trap.hpp"
#include "core/cpu/cpu_state.hpp"
#include "core/mmu/address_space.hpp"
#include "host/audio/audio_backend.hpp"
#include "host/display/display_backend.hpp"
#include "host/fs/share_config.hpp"
#include "host/net/net_backend.hpp"
#include "hw/virtio/virtio_pci.hpp"
#include "machine/boards/x86_q35/x86_boot_loader.hpp"
#include "machine/boards/x86_q35/x86_q35_board.hpp"
#include "x86_q35_test_helpers.hpp"

namespace {

using namespace prism::test_x86_q35;
using prism::AddressSpace;

constexpr uint64_t kSmpTrampolineBase = 0x0000'8000ULL;
constexpr uint64_t kSmpPm32Off = 0x0100ULL;
constexpr uint64_t kSmpLm64Off = 0x0200ULL;
constexpr uint64_t kSmpGdtPtrOff = 0x0300ULL;
constexpr uint64_t kSmpFarPtrOff = 0x0310ULL;
constexpr uint64_t kSmpIdtrOff = 0x0320ULL;
constexpr uint64_t kSmpBlobSize = 0x0400ULL;
constexpr uint64_t kSmpGdtAddr = 0x0000'9000ULL;
constexpr uint64_t kSmpStateAddr = 0x0003'0000ULL;
constexpr uint64_t kSmpIdtAddr = 0x0003'1000ULL;
constexpr uint64_t kSmpApStacksBase = 0x0004'0000ULL;
constexpr uint8_t kSmpIpiVec = 0x50U;
constexpr uint32_t kSmpAtomicsPerCpu = 1000U;

// Layout within `kSmpStateAddr` (`0x30000`):
//   +0x00: online_count (u64, expected 4)
//   +0x08: go_flag (u64, BSP releases all 4 CPUs to contend together)
//   +0x10: shared_counter (u64, expected 4 * kSmpAtomicsPerCpu = 4000)
//   +0x18: done_count (u64, expected 4)
//   +0x20: ap_halted_count (u64, expected 3)
//   +0x28: ipi_ack_count (u64, expected 3)
//   +0x40 + id*8: ap_ipi_seen[id] (u64, expected 1 for ids 1..3)
//   +0x60 + id:   ap_seen[id] (u8, expected 1 for ids 1..3)

std::vector<uint8_t> AssembleApTrampolineBlob(const std::vector<uint8_t>& lm64_code) {
  auto emit_u16 = [](std::vector<uint8_t>& v, uint16_t x) {
    v.push_back(static_cast<uint8_t>(x & 0xFFU));
    v.push_back(static_cast<uint8_t>((x >> 8) & 0xFFU));
  };
  auto emit_u32 = [](std::vector<uint8_t>& v, uint32_t x) {
    for (int i = 0; i < 4; ++i) {
      v.push_back(static_cast<uint8_t>((x >> (i * 8)) & 0xFFU));
    }
  };
  auto emit_u64 = [](std::vector<uint8_t>& v, uint64_t x) {
    for (int i = 0; i < 8; ++i) {
      v.push_back(static_cast<uint8_t>((x >> (i * 8)) & 0xFFU));
    }
  };

  std::vector<uint8_t> blob(static_cast<size_t>(kSmpBlobSize), 0U);
  const uint32_t pm32_addr = static_cast<uint32_t>(kSmpTrampolineBase + kSmpPm32Off);
  const uint32_t lm64_addr = static_cast<uint32_t>(kSmpTrampolineBase + kSmpLm64Off);
  const uint32_t far_ptr_addr = static_cast<uint32_t>(kSmpTrampolineBase + kSmpFarPtrOff);

  // 16-bit Real Mode entry (`CS = 0x0800, IP = 0 -> linear 0x8000`).
  std::vector<uint8_t> rm = {
      0xFA, 0xFC,        // cli; cld
      0x0F, 0x09,        // wbinvd
      0x8C, 0xC8,        // mov %cs, %ax
      0x8E, 0xD8,        // mov %ax, %ds
      0x8E, 0xD0,        // mov %ax, %ss
      0xBC, 0x00, 0x0F,  // mov $0x0F00, %sp
      0xBB,              // mov $kSmpGdtPtrOff, %bx
  };
  emit_u16(rm, static_cast<uint16_t>(kSmpGdtPtrOff));
  rm.insert(rm.end(), {
                          0x66,
                          0x0F,
                          0x01,
                          0x17,  // 66 lgdtl (%bx)
                          0x0F,
                          0x01,
                          0xE0,  // smsw %ax
                          0x0C,
                          0x01,  // or $1, %al
                          0x0F,
                          0x01,
                          0xF0,  // lmsw %ax (CR0.PE = 1)
                          0x66,
                          0xEA,  // ljmpl $0x0008, $pm32_addr
                      });
  emit_u32(rm, pm32_addr);
  emit_u16(rm, 0x0008U);
  std::memcpy(blob.data(), rm.data(), rm.size());

  // 32-bit Protected Mode -> IA-32e Compatibility Mode -> 64-bit Long Mode.
  std::vector<uint8_t> pm32 = {
      0x66, 0xB8, 0x18, 0x00,  // mov $0x18, %ax
      0x8E, 0xD8,              // mov %ax, %ds
      0x8E, 0xC0,              // mov %ax, %es
      0x8E, 0xD0,              // mov %ax, %ss
      0xBC,                    // mov $0x0000E000, %esp
  };
  emit_u32(pm32, 0x0000'E000U);
  pm32.insert(pm32.end(), {
                              0x0F,
                              0x20,
                              0xE0,  // mov %cr4, %eax
                              0x0C,
                              0x20,  // or $0x20, %al (PAE)
                              0x0F,
                              0x22,
                              0xE0,  // mov %eax, %cr4
                              0xB8,  // mov $kBootPtBase, %eax (4 GiB identity map)
                          });
  emit_u32(pm32, static_cast<uint32_t>(q35_map::kBootPtBase));
  pm32.insert(pm32.end(), {
                              0x0F, 0x22, 0xD8,              // mov %eax, %cr3
                              0xB9, 0x80, 0x00, 0x00, 0xC0,  // mov $0xC0000080, %ecx
                              0x0F, 0x32,                    // rdmsr
                              0x0D, 0x00, 0x09, 0x00, 0x00,  // or $0x900, %eax (LME | NXE)
                              0x0F, 0x30,                    // wrmsr
                              0x0F, 0x20, 0xC0,              // mov %cr0, %eax
                              0x0D, 0x01, 0x00, 0x00, 0x80,  // or $0x80000001, %eax (PG | PE)
                              0x0F, 0x22, 0xC0,              // mov %eax, %cr0
                              0xFF, 0x2D,                    // ljmpl *far_ptr_addr
                          });
  emit_u32(pm32, far_ptr_addr);
  std::memcpy(blob.data() + kSmpPm32Off, pm32.data(), pm32.size());

  // 64-bit Long Mode AP entry (`CS = 0x10`).
  EXPECT_LE(lm64_code.size(), static_cast<size_t>(kSmpGdtPtrOff - kSmpLm64Off));
  std::memcpy(blob.data() + kSmpLm64Off, lm64_code.data(), lm64_code.size());

  // 6-byte `lgdtl` pseudo-descriptor (`limit = 0x001F, base = kSmpGdtAddr`).
  std::vector<uint8_t> gdt_ptr;
  emit_u16(gdt_ptr, 0x001FU);
  emit_u32(gdt_ptr, static_cast<uint32_t>(kSmpGdtAddr));
  std::memcpy(blob.data() + kSmpGdtPtrOff, gdt_ptr.data(), gdt_ptr.size());

  // 6-byte `m16:32` far pointer targeting `CS = 0x0010, EIP = lm64_addr`.
  std::vector<uint8_t> far_ptr;
  emit_u32(far_ptr, lm64_addr);
  emit_u16(far_ptr, 0x0010U);
  std::memcpy(blob.data() + kSmpFarPtrOff, far_ptr.data(), far_ptr.size());

  // 10-byte 64-bit `IDTR` pseudo-descriptor (`limit = 0x0FFF, base = kSmpIdtAddr`).
  std::vector<uint8_t> idtr;
  emit_u16(idtr, 0x0FFFU);
  emit_u64(idtr, kSmpIdtAddr);
  std::memcpy(blob.data() + kSmpIdtrOff, idtr.data(), idtr.size());

  return blob;
}

std::vector<uint8_t> BuildSmpApTrampolineBlob() {
  // 64-bit Long Mode AP entry (`CS = 0x10`).
  X86Asm lm;
  auto patch_rel8 = [&](size_t jcc_off, size_t target_off) {
    const int8_t rel =
        static_cast<int8_t>(static_cast<int>(target_off) - static_cast<int>(jcc_off + 2U));
    const_cast<std::vector<uint8_t>&>(lm.Bytes())[jcc_off + 1U] = static_cast<uint8_t>(rel);
  };

  // Read APIC ID (`0xFEE0'0020 >> 24`) into RBX.
  lm.MovRegImm64(X86Gpr::RDI, q35_map::kLapicBase);
  lm.LoadMem(4U, X86Gpr::RBX, X86Gpr::RDI, 0x020);
  lm.ShrImm(4U, X86Gpr::RBX, 24U);

  // Set per-CPU 64-bit stack `RSP = kSmpApStacksBase + (apic_id << 12) + 0xFF0`.
  lm.MovRegReg(4U, X86Gpr::RAX, X86Gpr::RBX);
  lm.ShlImm(8U, X86Gpr::RAX, 12U);
  lm.AddImm(8U, X86Gpr::RAX, static_cast<int32_t>(kSmpApStacksBase + 0xFF0ULL));
  lm.MovRegReg(8U, X86Gpr::RSP, X86Gpr::RAX);

  // Load shared 64-bit IDTR and software-enable LAPIC (`SVR = 0x1FF`).
  lm.MovRegImm64(X86Gpr::RAX, kSmpTrampolineBase + kSmpIdtrOff);
  EmitLidtRax(lm);
  lm.MovRegImm32(X86Gpr::RAX, 0x1FFU).StoreMem(4U, X86Gpr::RDI, 0x0F0, X86Gpr::RAX);

  // Mark `ap_seen[apic_id] = 1` and increment `online_count`.
  lm.MovRegImm64(X86Gpr::R15, kSmpStateAddr);
  lm.MovRegImm32(X86Gpr::RAX, 1U).StoreMemSib(1U, X86Gpr::R15, X86Gpr::RBX, 1U, 0x60, X86Gpr::RAX);
  lm.MovRegImm32(X86Gpr::RAX, 1U).Lock().Xadd(8U, X86Gpr::R15, 0x00, X86Gpr::RAX);

  // Wait until BSP releases `go_flag` (`[0x30008] != 0`).
  const size_t wait_go = lm.Size();
  lm.LoadMem(8U, X86Gpr::RAX, X86Gpr::R15, 0x08);
  lm.Test(8U, X86Gpr::RAX, X86Gpr::RAX);
  lm.JccRel8(4U, 0);
  patch_rel8(lm.Size() - 2U, wait_go);

  // Execute `kSmpAtomicsPerCpu` cross-CPU `LOCK XADD` increments on `shared_counter`.
  lm.MovRegImm32(X86Gpr::RCX, kSmpAtomicsPerCpu);
  const size_t xadd_loop = lm.Size();
  lm.MovRegImm32(X86Gpr::RAX, 1U).Lock().Xadd(8U, X86Gpr::R15, 0x10, X86Gpr::RAX);
  lm.Dec(4U, X86Gpr::RCX);
  lm.JccRel8(5U, 0);
  patch_rel8(lm.Size() - 2U, xadd_loop);

  // Signal completion and announce entry to `STI; HLT` wait loop.
  lm.MovRegImm32(X86Gpr::RAX, 1U).Lock().Xadd(8U, X86Gpr::R15, 0x18, X86Gpr::RAX);
  lm.MovRegImm32(X86Gpr::RAX, 1U).Lock().Xadd(8U, X86Gpr::R15, 0x20, X86Gpr::RAX);

  const size_t ipi_wait = lm.Size();
  lm.Cli();
  lm.LoadMemSib(8U, X86Gpr::RAX, X86Gpr::R15, X86Gpr::RBX, 8U, 0x40);
  lm.Test(8U, X86Gpr::RAX, X86Gpr::RAX);
  const size_t jnz_done = lm.Size();
  lm.JccRel8(5U, 0);
  lm.Sti();
  lm.Hlt();
  lm.JmpRel8(static_cast<int8_t>(static_cast<int>(ipi_wait) - static_cast<int>(lm.Size() + 2U)));
  const size_t ipi_done = lm.Size();
  patch_rel8(jnz_done, ipi_done);
  lm.Cli().Hlt().JmpRel8(-3);

  return AssembleApTrampolineBlob(lm.Bytes());
}

std::vector<uint8_t> BuildSmpFourCpuPayload() {
  const std::vector<uint8_t> tramp_blob = BuildSmpApTrampolineBlob();

  auto build_pass = [&](uint64_t ipi_isr_addr, uint64_t tramp_src_addr, size_t& out_ipi_off,
                        size_t& out_tramp_off) {
    X86Asm a;
    auto patch_rel8 = [&](size_t jcc_off, size_t target_off) {
      const int8_t rel =
          static_cast<int8_t>(static_cast<int>(target_off) - static_cast<int>(jcc_off + 2U));
      const_cast<std::vector<uint8_t>&>(a.Bytes())[jcc_off + 1U] = static_cast<uint8_t>(rel);
    };

    a.Cli().Cld();
    a.MovRegImm64(X86Gpr::R15, kSmpStateAddr);

    // 1. Copy AP trampoline blob (`0x400` bytes) to physical `0x8000`.
    a.MovRegImm64(X86Gpr::RSI, tramp_src_addr);
    a.MovRegImm64(X86Gpr::RDI, kSmpTrampolineBase);
    a.MovRegImm32(X86Gpr::RCX, static_cast<uint32_t>(kSmpBlobSize));
    a.Rep().Movs(1U);

    // 2. Write AP GDT at `kSmpGdtAddr` (`0x08`=code32, `0x10`=code64, `0x18`=data32).
    a.MovRegImm64(X86Gpr::RDI, kSmpGdtAddr);
    a.Xor(8U, X86Gpr::RAX, X86Gpr::RAX).StoreMem(8U, X86Gpr::RDI, 0x00, X86Gpr::RAX);
    a.MovRegImm64(X86Gpr::RAX, 0x00CF'9A00'0000'FFFFULL)
        .StoreMem(8U, X86Gpr::RDI, 0x08, X86Gpr::RAX);
    a.MovRegImm64(X86Gpr::RAX, 0x00AF'9A00'0000'FFFFULL)
        .StoreMem(8U, X86Gpr::RDI, 0x10, X86Gpr::RAX);
    a.MovRegImm64(X86Gpr::RAX, 0x00CF'9200'0000'FFFFULL)
        .StoreMem(8U, X86Gpr::RDI, 0x18, X86Gpr::RAX);

    // 3. Install IDT64 vector `0x50` gate (selector `0x10`, interrupt gate `0x8E`).
    EmitWriteIdtGate64(a, kSmpIpiVec, ipi_isr_addr);

    // 4. Enable BSP LAPIC (`SVR = 0x1FF`).
    a.MovRegImm64(X86Gpr::R14, q35_map::kLapicBase);
    a.MovRegImm32(X86Gpr::RAX, 0x1FFU).StoreMem(4U, X86Gpr::R14, 0x0F0, X86Gpr::RAX);

    // 5. Issue INIT assert + INIT de-assert + SIPI(0x08) + duplicate SIPI(0x08) to APs 1..3.
    for (uint32_t ap = 1U; ap <= 3U; ++ap) {
      a.MovRegImm32(X86Gpr::RAX, ap << 24U).StoreMem(4U, X86Gpr::R14, 0x310, X86Gpr::RAX);
      a.MovRegImm32(X86Gpr::RAX, 0x0000'4500U).StoreMem(4U, X86Gpr::R14, 0x300, X86Gpr::RAX);
      a.MovRegImm32(X86Gpr::RAX, 0x0000'8500U).StoreMem(4U, X86Gpr::R14, 0x300, X86Gpr::RAX);
      a.MovRegImm32(X86Gpr::RAX, 0x0000'4608U).StoreMem(4U, X86Gpr::R14, 0x300, X86Gpr::RAX);
      a.MovRegImm32(X86Gpr::RAX, 0x0000'4608U).StoreMem(4U, X86Gpr::R14, 0x300, X86Gpr::RAX);
    }

    // 6. Mark BSP online and wait for all 4 CPUs to reach 64-bit Long Mode.
    a.MovRegImm32(X86Gpr::RAX, 1U).Lock().Xadd(8U, X86Gpr::R15, 0x00, X86Gpr::RAX);
    const size_t wait_online = a.Size();
    a.LoadMem(8U, X86Gpr::RAX, X86Gpr::R15, 0x00);
    a.CmpImm(8U, X86Gpr::RAX, 4);
    a.JccRel8(5U, 0);
    patch_rel8(a.Size() - 2U, wait_online);

    // 7. Release all 4 CPUs for concurrent `LOCK XADD` contention.
    a.MovRegImm32(X86Gpr::RAX, 1U).StoreMem(8U, X86Gpr::R15, 0x08, X86Gpr::RAX);
    a.MovRegImm32(X86Gpr::RCX, kSmpAtomicsPerCpu);
    const size_t xadd_loop = a.Size();
    a.MovRegImm32(X86Gpr::RAX, 1U).Lock().Xadd(8U, X86Gpr::R15, 0x10, X86Gpr::RAX);
    a.Dec(4U, X86Gpr::RCX);
    a.JccRel8(5U, 0);
    patch_rel8(a.Size() - 2U, xadd_loop);

    // 8. Finish BSP atomics and wait for all 4 CPUs + all 3 APs entering `STI; HLT`.
    a.MovRegImm32(X86Gpr::RAX, 1U).Lock().Xadd(8U, X86Gpr::R15, 0x18, X86Gpr::RAX);
    const size_t wait_done = a.Size();
    a.LoadMem(8U, X86Gpr::RAX, X86Gpr::R15, 0x18);
    a.CmpImm(8U, X86Gpr::RAX, 4);
    a.JccRel8(5U, 0);
    patch_rel8(a.Size() - 2U, wait_done);

    const size_t wait_halted = a.Size();
    a.LoadMem(8U, X86Gpr::RAX, X86Gpr::R15, 0x20);
    a.CmpImm(8U, X86Gpr::RAX, 3);
    a.JccRel8(5U, 0);
    patch_rel8(a.Size() - 2U, wait_halted);

    // Pause briefly so APs settle inside `HLT` before broadcast wake IPI.
    a.MovRegImm32(X86Gpr::RCX, 1000U);
    const size_t pause_loop = a.Size();
    a.EmitByte(0xF3U).EmitByte(0x90U);  // pause
    a.Dec(4U, X86Gpr::RCX);
    a.JccRel8(5U, 0);
    patch_rel8(a.Size() - 2U, pause_loop);

    // 9. Broadcast Fixed IPI (vector 0x50, All Excluding Self) and wait for all 3 acks.
    a.MovRegImm32(X86Gpr::RAX, (3U << 18U) | kSmpIpiVec)
        .StoreMem(4U, X86Gpr::R14, 0x300, X86Gpr::RAX);
    const size_t wait_ack = a.Size();
    a.LoadMem(8U, X86Gpr::RAX, X86Gpr::R15, 0x28);
    a.CmpImm(8U, X86Gpr::RAX, 3);
    a.JccRel8(5U, 0);
    patch_rel8(a.Size() - 2U, wait_ack);
    // Strict acquire fence on weakly-ordered hosts (ARM64) before reading per-AP flags.
    a.Mfence();

    // 10. Validate all counts & per-AP flags; emit `'A'` on pass, `'F'` on failure.
    std::vector<size_t> fail_jumps;
    auto expect_u64 = [&](int32_t off, int32_t expected) {
      a.LoadMem(8U, X86Gpr::RAX, X86Gpr::R15, off);
      a.CmpImm(8U, X86Gpr::RAX, expected);
      fail_jumps.push_back(a.Size());
      a.JccRel8(5U, 0);  // JNE fail
    };
    auto expect_u8 = [&](int32_t off, int32_t expected) {
      a.LoadMem(1U, X86Gpr::RAX, X86Gpr::R15, off);
      a.CmpImm(1U, X86Gpr::RAX, expected);
      fail_jumps.push_back(a.Size());
      a.JccRel8(5U, 0);  // JNE fail
    };
    expect_u64(0x00, 4);
    expect_u64(0x10, 4 * static_cast<int32_t>(kSmpAtomicsPerCpu));
    expect_u64(0x18, 4);
    expect_u64(0x28, 3);
    for (int32_t ap = 1; ap <= 3; ++ap) {
      expect_u8(0x60 + ap, 1);
      expect_u64(0x40 + ap * 8, 1);
    }

    a.MovRegImm32(X86Gpr::RAX, 'A');
    const size_t jmp_emit = a.Size();
    a.JmpRel8(0);
    const size_t fail_off = a.Size();
    for (size_t j : fail_jumps) {
      patch_rel8(j, fail_off);
    }
    a.MovRegImm32(X86Gpr::RAX, 'F');
    const size_t emit_off = a.Size();
    patch_rel8(jmp_emit, emit_off);
    a.MovRegImm32(X86Gpr::RDX, q35_map::kCom1Base).OutDx(1U);

    // 11. Wait for host command byte (`'1'` -> 0x0CF9 warm reboot, `'2'` -> S5 poweroff).
    const size_t poll_lsr = a.Size();
    a.MovRegImm32(X86Gpr::RDX, q35_map::kCom1Base + 5U).InDx(1U);
    a.AndImm(1U, X86Gpr::RAX, 1);
    a.JccRel8(4U, 0);
    patch_rel8(a.Size() - 2U, poll_lsr);

    a.MovRegImm32(X86Gpr::RDX, q35_map::kCom1Base).InDx(1U);
    a.CmpImm(1U, X86Gpr::RAX, '1');
    const size_t jne_poweroff = a.Size();
    a.JccRel8(5U, 0);
    a.MovRegImm32(X86Gpr::RDX, q35_map::kCom1Base).MovRegImm32(X86Gpr::RAX, 'R').OutDx(1U);
    a.MovRegImm32(X86Gpr::RDX, q35_map::kResetCtrlPort).MovRegImm32(X86Gpr::RAX, 0x06U).OutDx(1U);
    a.Cli().Hlt().JmpRel8(-3);

    const size_t poweroff_off = a.Size();
    patch_rel8(jne_poweroff, poweroff_off);
    a.MovRegImm32(X86Gpr::RDX, q35_map::kCom1Base).MovRegImm32(X86Gpr::RAX, 'P').OutDx(1U);
    a.MovRegImm32(X86Gpr::RDX, q35_map::kAcpiPm1aCnt).MovRegImm32(X86Gpr::RAX, 0x3400U).OutDx(2U);
    a.Cli().Hlt().JmpRel8(-3);

    // Fixed IPI handler (vector 0x50) shared by APs 1..3.
    out_ipi_off = a.Size();
    a.Push(X86Gpr::RAX).Push(X86Gpr::RCX).Push(X86Gpr::RDX).Push(X86Gpr::RDI);
    a.MovRegImm64(X86Gpr::RDI, q35_map::kLapicBase);
    a.LoadMem(4U, X86Gpr::RCX, X86Gpr::RDI, 0x020);
    a.ShrImm(4U, X86Gpr::RCX, 24U);
    a.MovRegImm64(X86Gpr::RDX, kSmpStateAddr);
    a.MovRegImm32(X86Gpr::RAX, 1U).StoreMemSib(8U, X86Gpr::RDX, X86Gpr::RCX, 8U, 0x40, X86Gpr::RAX);
    a.MovRegImm32(X86Gpr::RAX, 1U).Lock().Xadd(8U, X86Gpr::RDX, 0x28, X86Gpr::RAX);
    a.Xor(4U, X86Gpr::RAX, X86Gpr::RAX).StoreMem(4U, X86Gpr::RDI, 0x0B0, X86Gpr::RAX);
    a.Pop(X86Gpr::RDI).Pop(X86Gpr::RDX).Pop(X86Gpr::RCX).Pop(X86Gpr::RAX).Iretq();

    out_tramp_off = (a.Size() + 15U) & ~size_t{15U};
    return a.Bytes();
  };

  size_t ipi_off = 0U;
  size_t tramp_off = 0U;
  (void)build_pass(kTestStartup64Addr, kTestStartup64Addr, ipi_off, tramp_off);

  size_t ipi_off2 = 0U;
  size_t tramp_off2 = 0U;
  std::vector<uint8_t> code = build_pass(kTestStartup64Addr + ipi_off,
                                         kTestStartup64Addr + tramp_off, ipi_off2, tramp_off2);
  EXPECT_EQ(ipi_off, ipi_off2);
  EXPECT_EQ(tramp_off, tramp_off2);

  std::vector<uint8_t> payload(
      static_cast<size_t>(kTestPayloadStartupOff) + tramp_off + tramp_blob.size(), 0U);
  std::memcpy(payload.data() + kTestPayloadStartupOff, code.data(), code.size());
  std::memcpy(payload.data() + kTestPayloadStartupOff + tramp_off, tramp_blob.data(),
              tramp_blob.size());
  return payload;
}

TEST(X86Q35MachineTest, SmpFourCpuInitSipiTrampolineAtomicsIpiAndWarmReboot) {
  TempDir dir("q35_smp4");
  SyntheticBzImageOptions opt;
  opt.payload = BuildSmpFourCpuPayload();
  const std::string kernel_path = dir.WriteFile("bzImage", MakeSyntheticBzImage(opt));

  for (MachineConfig::ExecMode mode : ActiveX86ExecModes()) {
    SCOPED_TRACE(::testing::Message() << "exec_mode=" << ExecModeName(mode));

    std::mutex out_mu;
    std::condition_variable out_cv;
    std::string serial_out;
    int boot_count = 0;
    int injected_count = 0;
    bool done = false;

    MachineConfig cfg{};
    cfg.platform.arch = prism::GuestArch::X86_64;
    cfg.platform.board_kind = prism::BoardKind::Q35;
    cfg.platform.exec_mode = mode;
    cfg.platform.ram_mb = 32U;
    cfg.platform.num_cpus = 4U;
    cfg.platform.no_reboot = false;
    cfg.boot.kernel_path = kernel_path;
    cfg.runtime.enable_stdin = false;
    cfg.runtime.max_insns = 50'000'000ULL;
    cfg.runtime.uart_tx_callback = [&](uint8_t b) {
      std::lock_guard<std::mutex> lock(out_mu);
      serial_out.push_back(static_cast<char>(b));
      if (b == 'A' || b == 'F') {
        ++boot_count;
        out_cv.notify_all();
      }
    };

    auto machine_res = Machine::Create(cfg);
    ASSERT_TRUE(machine_res.IsOk()) << machine_res.GetStatus().Message();
    Machine& machine = *machine_res.Value();

    std::thread rx_injector([&]() {
      while (injected_count < 2) {
        std::unique_lock<std::mutex> lock(out_mu);
        out_cv.wait(lock, [&]() { return boot_count > injected_count || done; });
        if (done) {
          return;
        }
        const uint8_t cmd = (injected_count == 0) ? '1' : '2';
        ++injected_count;
        lock.unlock();
        if (machine.PrimaryConsole() != nullptr) {
          machine.PrimaryConsole()->PushRxByte(cmd);
        }
      }
    });

    const auto run_res = machine.Run();
    {
      std::lock_guard<std::mutex> lock(out_mu);
      done = true;
    }
    out_cv.notify_all();
    rx_injector.join();

    ASSERT_TRUE(run_res.IsOk()) << run_res.GetStatus().Message();
    EXPECT_EQ(run_res.Value(), 0);
    // Boot #1 passes and triggers 0x0CF9 warm reboot ('AR'); Boot #2 passes and powers off ('AP').
    EXPECT_EQ(serial_out, "ARAP");

    const uint8_t* state = machine.Bus().DramHostPtr(kSmpStateAddr, 0x80U);
    ASSERT_NE(state, nullptr);
    EXPECT_EQ(ReadLe64(state + 0x00U), 4ULL);
    EXPECT_EQ(ReadLe64(state + 0x10U), 4ULL * kSmpAtomicsPerCpu);
    EXPECT_EQ(ReadLe64(state + 0x18U), 4ULL);
    EXPECT_EQ(ReadLe64(state + 0x20U), 3ULL);
    EXPECT_EQ(ReadLe64(state + 0x28U), 3ULL);
    for (uint32_t ap = 1U; ap <= 3U; ++ap) {
      EXPECT_EQ(state[0x60U + ap], 1U) << "ap=" << ap;
      EXPECT_EQ(ReadLe64(state + 0x40U + ap * 8U), 1ULL) << "ap=" << ap;
    }
  }
}

// Minimal headless stubs verifying all 8 VirtIO 1.2 PCIe device classes attach
// to `X86Q35Board` without binding host sockets or audio devices.
class StubNetBackend final : public prism::NetBackend {
 public:
  void SetRxCallback(RxFrameCallback) override {}
  void SendFrame(std::span<const uint8_t>) override {}
  void Reset() override {}
};

class StubDisplaySink final : public prism::DisplaySink {
 public:
  uint32_t PreferredWidth() const noexcept override { return 640U; }
  uint32_t PreferredHeight() const noexcept override { return 480U; }
  void PresentFrame(uint32_t, uint32_t, uint32_t, std::span<const uint8_t>,
                    const prism::DisplayRect&) override {}
  void BlankDisplay() override {}
  void SetKeyboardCallback(InputEventCallback) override {}
  void SetPointerCallback(InputEventCallback) override {}
  void Reset() override {}
};

class StubAudioSink final : public prism::AudioSink {
 public:
  void SetControlCompleteCallback(prism::AudioControlCompleteCallback) override {}
  void SetPcmCompleteCallback(prism::AudioPcmCompleteCallback) override {}
  void Prepare(uint32_t, uint64_t, const prism::AudioStreamParams&) override {}
  void Start(uint32_t, uint64_t) override {}
  void Stop(uint32_t, uint64_t) override {}
  void Release(uint32_t, uint64_t) override {}
  void SubmitPcm(uint32_t, uint64_t, std::vector<uint8_t>) override {}
  void Reset() override {}
};

constexpr uint64_t kVirtioStateAddr = 0x0003'0000ULL;
constexpr uint64_t kVirtioBlkBar0 = 0x1'0000'0000ULL;
constexpr uint64_t kVirtioBlkBar2 = 0x1'0001'0000ULL;
constexpr uint64_t kVirtioRngBar0 = 0x1'0002'0000ULL;
constexpr uint64_t kVirtioRngBar2 = 0x1'0003'0000ULL;

constexpr uint64_t kBlkDescAddr = 0x0005'0000ULL;
constexpr uint64_t kBlkAvailAddr = 0x0005'0100ULL;
constexpr uint64_t kBlkUsedAddr = 0x0005'0200ULL;
constexpr uint64_t kBlkReqAddr = 0x0005'0300ULL;
constexpr uint64_t kBlkDataAddr = 0x0005'0400ULL;
constexpr uint64_t kBlkStatusAddr = 0x0005'0700ULL;

constexpr uint64_t kRngDescAddr = 0x0005'1000ULL;
constexpr uint64_t kRngAvailAddr = 0x0005'1100ULL;
constexpr uint64_t kRngUsedAddr = 0x0005'1200ULL;
constexpr uint64_t kRngDataAddr = 0x0005'1300ULL;

constexpr uint8_t kBlkMsixVec = 0x50U;
constexpr uint8_t kRngMsixVec = 0x51U;
constexpr uint32_t kVirtioFsDaxMb = 4U;
constexpr uint64_t kVirtioFsDaxBytes = uint64_t{kVirtioFsDaxMb} << 20U;
constexpr uint32_t kRngReadBytes = 32U;
constexpr char kBlkSector0Magic[] = "PRISM_Q35_BLK_OK";  // 16 bytes
static_assert(sizeof(kBlkSector0Magic) - 1U == 16U);

// Result layout at `kVirtioStateAddr` (`0x30000`):
//   +0x00: ap_online       +0x08: ap_halted       +0x10: blk_irq_seen
//   +0x18: rng_irq_seen    +0x20: cpu1_done       +0x28: blk_slot
//   +0x30: rng_slot        +0x38: con_slot        +0x40: fs_slot
//   +0x48: snd_slot        +0x50: fs_bar4_lo_mask +0x58: fs_bar4_hi_mask
//   +0x60: blk_used_idx    +0x68: blk_used_len    +0x70: rng_used_idx
//   +0x78: rng_used_len    +0x80: blk_status      +0x88: magic_ok
//   +0x90: devices_mask (bit 0=blk, 1=rng, 2=con, 3=fs, 4=snd)

// Verifies all 8 VirtIO 1.2 PCIe device classes (`blk`, `rng`, `console`, `net`,
// `gpu`, `input` kbd+tablet, `snd`, `fs`+BAR4 DAX) attach to `X86Q35Board` with
// valid 64-bit BARs, MSI-X capabilities, and BAR4 DAX inside MMIO64.
void VerifyAllEightVirtioDevicesOnQ35Board(const std::string& disk_path,
                                           const std::string& share_dir) {
  StubNetBackend stub_net;
  StubDisplaySink stub_display;
  StubAudioSink stub_audio;

  prism::PlatformBoardConfig cfg{};
  cfg.arch = prism::GuestArch::X86_64;
  cfg.kind = prism::BoardKind::Q35;
  cfg.ram_mb = 32U;
  cfg.num_cpus = 2U;
  cfg.disk_path = disk_path;
  cfg.enable_virtio_rng = true;
  cfg.enable_virtio_console = true;
  cfg.net_backend = &stub_net;
  cfg.display_sink = &stub_display;
  cfg.audio_sink = &stub_audio;
  cfg.shares = {prism::ShareConfig{share_dir, "hostshare", false}};
  cfg.virtio_fs_dax_mb = kVirtioFsDaxMb;

  auto board_res = prism::X86Q35Board::Create(cfg);
  ASSERT_TRUE(board_res.IsOk()) << board_res.GetStatus().Message();
  prism::X86Q35Board& board = *board_res.Value();
  AddressSpace& bus = board.Bus();

  auto ecam_addr = [](uint8_t slot, uint16_t reg) {
    return q35_map::kPcieEcamBase + (static_cast<uint64_t>(slot) << 15U) + reg;
  };
  auto read_cfg = [&](uint8_t slot, uint16_t reg, uint8_t size) {
    uint64_t v = 0ULL;
    EXPECT_TRUE(bus.ReadPhys(ecam_addr(slot, reg), size, v));
    return v;
  };
  auto write_cfg = [&](uint8_t slot, uint16_t reg, uint8_t size, uint64_t val) {
    EXPECT_TRUE(bus.WritePhys(ecam_addr(slot, reg), size, val));
  };

  std::vector<uint16_t> found_dev_ids;
  bool verified_fs_dax = false;
  for (uint8_t slot = 1U; slot <= 15U; ++slot) {
    const uint32_t id = static_cast<uint32_t>(read_cfg(slot, 0x00U, 4U));
    const uint16_t vendor = static_cast<uint16_t>(id & 0xFFFFU);
    if (vendor == 0xFFFFU) {
      continue;
    }
    ASSERT_EQ(vendor, prism::VirtioPciDevice::kVendorIdVirtio) << "slot=" << unsigned(slot);
    const uint16_t dev_id = static_cast<uint16_t>(id >> 16U);
    found_dev_ids.push_back(dev_id);

    // Probe 64-bit BAR0 (16 KiB) and BAR2 (8 KiB).
    write_cfg(slot, prism::PciDevice::kCfgBar0 + 0U, 4U, 0xFFFF'FFFFULL);
    write_cfg(slot, prism::PciDevice::kCfgBar0 + 4U, 4U, 0xFFFF'FFFFULL);
    EXPECT_EQ(read_cfg(slot, prism::PciDevice::kCfgBar0 + 0U, 4U), 0xFFFF'C004ULL);
    EXPECT_EQ(read_cfg(slot, prism::PciDevice::kCfgBar0 + 4U, 4U), 0xFFFF'FFFFULL);
    write_cfg(slot, prism::PciDevice::kCfgBar0 + 0U, 4U, 0ULL);
    write_cfg(slot, prism::PciDevice::kCfgBar0 + 4U, 4U, 0ULL);

    write_cfg(slot, prism::PciDevice::kCfgBar0 + 8U, 4U, 0xFFFF'FFFFULL);
    write_cfg(slot, prism::PciDevice::kCfgBar0 + 12U, 4U, 0xFFFF'FFFFULL);
    EXPECT_EQ(read_cfg(slot, prism::PciDevice::kCfgBar0 + 8U, 4U), 0xFFFF'E004ULL);
    EXPECT_EQ(read_cfg(slot, prism::PciDevice::kCfgBar0 + 12U, 4U), 0xFFFF'FFFFULL);
    write_cfg(slot, prism::PciDevice::kCfgBar0 + 8U, 4U, 0ULL);
    write_cfg(slot, prism::PciDevice::kCfgBar0 + 12U, 4U, 0ULL);

    // Walk capability list: expect MSI-X (0x11) targeting BAR2 plus SHM64 on virtio-fs.
    bool saw_msix = false;
    bool saw_shm64 = false;
    uint16_t cap_ptr = static_cast<uint16_t>(read_cfg(slot, prism::PciDevice::kCfgCapPtr, 1U));
    while (cap_ptr != 0U) {
      const uint8_t cap_id = static_cast<uint8_t>(read_cfg(slot, cap_ptr, 1U));
      if (cap_id == prism::PciDevice::kPciCapIdMsix) {
        saw_msix = true;
        EXPECT_EQ(read_cfg(slot, cap_ptr + 4U, 4U),
                  prism::VirtioPciDevice::kMsixTableOffset | prism::VirtioPciDevice::kMsixBarIndex);
        EXPECT_EQ(read_cfg(slot, cap_ptr + 8U, 4U),
                  prism::VirtioPciDevice::kMsixPbaOffset | prism::VirtioPciDevice::kMsixBarIndex);
      } else if (cap_id == prism::VirtioPciDevice::kPciCapIdVendor) {
        const uint8_t cap_len = static_cast<uint8_t>(read_cfg(slot, cap_ptr + 2U, 1U));
        const uint8_t cfg_type = static_cast<uint8_t>(read_cfg(slot, cap_ptr + 3U, 1U));
        if (cfg_type == prism::VirtioPciDevice::kCapTypeSharedMemoryCfg) {
          saw_shm64 = true;
          EXPECT_EQ(cap_len, 24U);
          EXPECT_EQ(read_cfg(slot, cap_ptr + 4U, 1U), prism::VirtioPciDevice::kShmBarIndex);
          const uint64_t shm_len =
              read_cfg(slot, cap_ptr + 12U, 4U) | (read_cfg(slot, cap_ptr + 20U, 4U) << 32U);
          EXPECT_EQ(shm_len, kVirtioFsDaxBytes);
        }
      }
      cap_ptr = static_cast<uint16_t>(read_cfg(slot, cap_ptr + 1U, 1U));
    }
    EXPECT_TRUE(saw_msix) << "dev_id=0x" << std::hex << dev_id;

    if (dev_id == 0x105AU) {
      EXPECT_TRUE(saw_shm64);
      write_cfg(slot, prism::PciDevice::kCfgBar0 + 16U, 4U, 0xFFFF'FFFFULL);
      write_cfg(slot, prism::PciDevice::kCfgBar0 + 20U, 4U, 0xFFFF'FFFFULL);
      const uint32_t bar4_lo =
          static_cast<uint32_t>(read_cfg(slot, prism::PciDevice::kCfgBar0 + 16U, 4U));
      const uint32_t bar4_hi =
          static_cast<uint32_t>(read_cfg(slot, prism::PciDevice::kCfgBar0 + 20U, 4U));
      const uint64_t bar4_mask = (static_cast<uint64_t>(bar4_hi) << 32U) | (bar4_lo & ~0xFULL);
      EXPECT_EQ(bar4_lo & 0xFU,
                prism::PciDevice::kBarFlag64Bit | prism::PciDevice::kBarFlagPrefetchable);
      EXPECT_EQ(~bar4_mask + 1ULL, kVirtioFsDaxBytes);
      EXPECT_GE(board.PcieMmio64Base(), q35_map::kHighDramBase);
      EXPECT_LE(kVirtioFsDaxBytes, q35_map::kPcieMmio64Size);
      verified_fs_dax = true;
    }
  }

  std::sort(found_dev_ids.begin(), found_dev_ids.end());
  const std::vector<uint16_t> expected_ids = {
      0x1041U,  // virtio-net
      0x1042U,  // virtio-blk
      0x1043U,  // virtio-console
      0x1044U,  // virtio-rng
      0x1050U,  // virtio-gpu
      0x1052U,  // virtio-input (keyboard)
      0x1052U,  // virtio-input (tablet)
      0x1059U,  // virtio-snd
      0x105AU,  // virtio-fs (+ BAR4 DAX)
  };
  EXPECT_EQ(found_dev_ids, expected_ids);
  EXPECT_TRUE(verified_fs_dax);
}

std::vector<uint8_t> BuildVirtioApTrampolineBlob() {
  X86Asm lm;
  auto patch_rel8 = [&](size_t jcc_off, size_t target_off) {
    const int8_t rel =
        static_cast<int8_t>(static_cast<int>(target_off) - static_cast<int>(jcc_off + 2U));
    const_cast<std::vector<uint8_t>&>(lm.Bytes())[jcc_off + 1U] = static_cast<uint8_t>(rel);
  };

  // Set CPU 1 stack, load shared 64-bit IDT, and enable LAPIC (`SVR = 0x1FF`).
  lm.MovRegImm64(X86Gpr::RSP, 0x0004'1FF0ULL);
  lm.MovRegImm64(X86Gpr::RAX, kSmpTrampolineBase + kSmpIdtrOff);
  EmitLidtRax(lm);
  lm.MovRegImm64(X86Gpr::RDI, q35_map::kLapicBase);
  lm.MovRegImm32(X86Gpr::RAX, 0x1FFU).StoreMem(4U, X86Gpr::RDI, 0x0F0, X86Gpr::RAX);

  // Announce AP online and entering `STI; HLT` loop waiting for `virtio-rng` MSI-X vec 0x51.
  lm.MovRegImm64(X86Gpr::R15, kVirtioStateAddr);
  lm.MovRegImm32(X86Gpr::RAX, 1U).StoreMem(8U, X86Gpr::R15, 0x00, X86Gpr::RAX);
  lm.Sfence();
  lm.MovRegImm32(X86Gpr::RAX, 1U).StoreMem(8U, X86Gpr::R15, 0x08, X86Gpr::RAX);

  const size_t wait_rng = lm.Size();
  lm.Cli();
  lm.LoadMem(8U, X86Gpr::RAX, X86Gpr::R15, 0x18);
  lm.Test(8U, X86Gpr::RAX, X86Gpr::RAX);
  const size_t jnz_woke = lm.Size();
  lm.JccRel8(5U, 0);
  lm.Sti();
  lm.Hlt();
  lm.JmpRel8(static_cast<int8_t>(static_cast<int>(wait_rng) - static_cast<int>(lm.Size() + 2U)));

  patch_rel8(jnz_woke, lm.Size());
  // Read `rng_used.idx` and `rng_used.ring[0].len` from CPU 1 and publish `cpu1_done = 1`.
  lm.MovRegImm64(X86Gpr::RSI, kRngUsedAddr);
  lm.LoadMem(2U, X86Gpr::RAX, X86Gpr::RSI, 2);
  lm.MovZx(8U, 2U, X86Gpr::RAX, X86Gpr::RAX).StoreMem(8U, X86Gpr::R15, 0x70, X86Gpr::RAX);
  lm.LoadMem(4U, X86Gpr::RAX, X86Gpr::RSI, 8);
  lm.StoreMem(8U, X86Gpr::R15, 0x78, X86Gpr::RAX);
  lm.Sfence();
  lm.MovRegImm32(X86Gpr::RAX, 1U).StoreMem(8U, X86Gpr::R15, 0x20, X86Gpr::RAX);
  lm.Cli().Hlt().JmpRel8(-3);

  return AssembleApTrampolineBlob(lm.Bytes());
}

// Emits a minimal VirtIO 1.2 PCIe Modern driver initialization sequence assigning
// BAR0 & BAR2 into MMIO64, enabling Memory + Bus Master + MSI-X, routing queue 0
// MSI-X entry 0 to `lapic_target_addr` / `vector`, and entering `DRIVER_OK`.
void EmitInitVirtioPciQueue0Msix(X86Asm& a, int32_t slot_state_off, uint64_t bar0_addr,
                                 uint64_t bar2_addr, uint32_t lapic_target_addr, uint8_t vector,
                                 uint64_t desc_addr, uint64_t avail_addr, uint64_t used_addr,
                                 std::vector<size_t>& fail_jumps) {
  auto patch_rel8 = [&](size_t jcc_off, size_t target_off) {
    const int8_t rel =
        static_cast<int8_t>(static_cast<int>(target_off) - static_cast<int>(jcc_off + 2U));
    const_cast<std::vector<uint8_t>&>(a.Bytes())[jcc_off + 1U] = static_cast<uint8_t>(rel);
  };

  // RSI = ECAM base `0xB000'0000 + (slot << 15)`.
  a.LoadMem(8U, X86Gpr::RAX, X86Gpr::R15, slot_state_off);
  a.ShlImm(8U, X86Gpr::RAX, 15U);
  a.MovRegImm64(X86Gpr::RSI, q35_map::kPcieEcamBase).Add(8U, X86Gpr::RSI, X86Gpr::RAX);

  // Program 64-bit BAR0 (`0x10..0x17`) and BAR2 (`0x18..0x1F`) into MMIO64.
  a.MovRegImm32(X86Gpr::RAX, static_cast<uint32_t>(bar0_addr & 0xFFFF'FFFFULL))
      .StoreMem(4U, X86Gpr::RSI, 0x10, X86Gpr::RAX);
  a.MovRegImm32(X86Gpr::RAX, static_cast<uint32_t>(bar0_addr >> 32U))
      .StoreMem(4U, X86Gpr::RSI, 0x14, X86Gpr::RAX);
  a.MovRegImm32(X86Gpr::RAX, static_cast<uint32_t>(bar2_addr & 0xFFFF'FFFFULL))
      .StoreMem(4U, X86Gpr::RSI, 0x18, X86Gpr::RAX);
  a.MovRegImm32(X86Gpr::RAX, static_cast<uint32_t>(bar2_addr >> 32U))
      .StoreMem(4U, X86Gpr::RSI, 0x1C, X86Gpr::RAX);

  // Enable PCI `Memory Space | Bus Master` (`0x0006`).
  a.MovRegImm32(X86Gpr::RAX, prism::PciDevice::kCmdMemorySpace | prism::PciDevice::kCmdBusMaster)
      .StoreMem(2U, X86Gpr::RSI, prism::PciDevice::kCfgCommand, X86Gpr::RAX);

  // Walk PCI capability list from `0x34` until `cap_id == 0x11` (MSI-X).
  a.LoadMem(1U, X86Gpr::RCX, X86Gpr::RSI, prism::PciDevice::kCfgCapPtr);
  a.MovZx(4U, 1U, X86Gpr::RCX, X86Gpr::RCX);
  const size_t cap_loop = a.Size();
  a.Test(4U, X86Gpr::RCX, X86Gpr::RCX);
  fail_jumps.push_back(a.Size());
  a.JccRel32(4U, 0);  // JZ fail
  a.LoadMemSib(1U, X86Gpr::RAX, X86Gpr::RSI, X86Gpr::RCX, 1U, 0);
  a.CmpImm(1U, X86Gpr::RAX, prism::PciDevice::kPciCapIdMsix);
  const size_t je_found_msix = a.Size();
  a.JccRel8(4U, 0);  // JE found_msix
  a.LoadMemSib(1U, X86Gpr::RCX, X86Gpr::RSI, X86Gpr::RCX, 1U, 1);
  a.MovZx(4U, 1U, X86Gpr::RCX, X86Gpr::RCX);
  a.JmpRel8(static_cast<int8_t>(static_cast<int>(cap_loop) - static_cast<int>(a.Size() + 2U)));

  patch_rel8(je_found_msix, a.Size());
  // Enable MSI-X (Function Mask = 0, Enable = 1).
  a.MovRegImm32(X86Gpr::RAX, prism::PciDevice::kMsixCtrlEnable)
      .StoreMemSib(2U, X86Gpr::RSI, X86Gpr::RCX, 1U, 2, X86Gpr::RAX);

  // Program BAR2 MSI-X Table entry 0 (`addr_lo`, `addr_hi = 0`, `data = vector`, `ctrl = 0`).
  a.MovRegImm64(X86Gpr::RDI, bar2_addr);
  a.MovRegImm32(X86Gpr::RAX, lapic_target_addr).StoreMem(4U, X86Gpr::RDI, 0x00, X86Gpr::RAX);
  a.Xor(4U, X86Gpr::RAX, X86Gpr::RAX).StoreMem(4U, X86Gpr::RDI, 0x04, X86Gpr::RAX);
  a.MovRegImm32(X86Gpr::RAX, vector).StoreMem(4U, X86Gpr::RDI, 0x08, X86Gpr::RAX);
  a.Xor(4U, X86Gpr::RAX, X86Gpr::RAX).StoreMem(4U, X86Gpr::RDI, 0x0C, X86Gpr::RAX);

  // Reset & initialize VirtIO 1.2 common_cfg in BAR0.
  a.MovRegImm64(X86Gpr::RDI, bar0_addr);
  a.Xor(4U, X86Gpr::RAX, X86Gpr::RAX)
      .StoreMem(1U, X86Gpr::RDI, prism::VirtioPciDevice::kCommonDeviceStatus, X86Gpr::RAX);
  a.MovRegImm32(X86Gpr::RAX, 0x03U)  // ACKNOWLEDGE | DRIVER
      .StoreMem(1U, X86Gpr::RDI, prism::VirtioPciDevice::kCommonDeviceStatus, X86Gpr::RAX);
  a.MovRegImm32(X86Gpr::RAX, 1U)     // driver_feature_sel = 1 (VIRTIO_F_VERSION_1)
      .StoreMem(4U, X86Gpr::RDI, prism::VirtioPciDevice::kCommonDriverFeatureSel, X86Gpr::RAX);
  a.MovRegImm32(X86Gpr::RAX, 1U)
      .StoreMem(4U, X86Gpr::RDI, prism::VirtioPciDevice::kCommonDriverFeature, X86Gpr::RAX);
  a.Xor(4U, X86Gpr::RAX, X86Gpr::RAX)
      .StoreMem(4U, X86Gpr::RDI, prism::VirtioPciDevice::kCommonDriverFeatureSel, X86Gpr::RAX);
  a.StoreMem(4U, X86Gpr::RDI, prism::VirtioPciDevice::kCommonDriverFeature, X86Gpr::RAX);
  a.MovRegImm32(X86Gpr::RAX, 0x0BU)  // ACKNOWLEDGE | DRIVER | FEATURES_OK
      .StoreMem(1U, X86Gpr::RDI, prism::VirtioPciDevice::kCommonDeviceStatus, X86Gpr::RAX);
  a.MovRegImm32(X86Gpr::RAX, prism::VirtioPciDevice::kMsixNoVector)
      .StoreMem(2U, X86Gpr::RDI, prism::VirtioPciDevice::kCommonConfigMsixVector, X86Gpr::RAX);

  a.Xor(4U, X86Gpr::RAX, X86Gpr::RAX)
      .StoreMem(2U, X86Gpr::RDI, prism::VirtioPciDevice::kCommonQueueSelect, X86Gpr::RAX);
  a.MovRegImm32(X86Gpr::RAX, 8U)
      .StoreMem(2U, X86Gpr::RDI, prism::VirtioPciDevice::kCommonQueueSize, X86Gpr::RAX);
  a.Xor(4U, X86Gpr::RAX, X86Gpr::RAX)
      .StoreMem(2U, X86Gpr::RDI, prism::VirtioPciDevice::kCommonQueueMsixVector, X86Gpr::RAX);
  a.MovRegImm64(X86Gpr::RAX, desc_addr)
      .StoreMem(8U, X86Gpr::RDI, prism::VirtioPciDevice::kCommonQueueDescLow, X86Gpr::RAX);
  a.MovRegImm64(X86Gpr::RAX, avail_addr)
      .StoreMem(8U, X86Gpr::RDI, prism::VirtioPciDevice::kCommonQueueDriverLow, X86Gpr::RAX);
  a.MovRegImm64(X86Gpr::RAX, used_addr)
      .StoreMem(8U, X86Gpr::RDI, prism::VirtioPciDevice::kCommonQueueDeviceLow, X86Gpr::RAX);
  a.MovRegImm32(X86Gpr::RAX, 1U)
      .StoreMem(2U, X86Gpr::RDI, prism::VirtioPciDevice::kCommonQueueEnable, X86Gpr::RAX);
  a.MovRegImm32(X86Gpr::RAX, 0x0FU)  // ACKNOWLEDGE | DRIVER | FEATURES_OK | DRIVER_OK
      .StoreMem(1U, X86Gpr::RDI, prism::VirtioPciDevice::kCommonDeviceStatus, X86Gpr::RAX);
}

std::vector<uint8_t> BuildVirtioPcieMsixPayload() {
  const std::vector<uint8_t> tramp_blob = BuildVirtioApTrampolineBlob();

  auto build_pass = [&](uint64_t blk_isr_addr, uint64_t rng_isr_addr, uint64_t tramp_src_addr,
                        size_t& out_blk_isr_off, size_t& out_rng_isr_off, size_t& out_tramp_off) {
    X86Asm a;
    std::vector<size_t> fail_jumps;
    auto patch_rel8 = [&](size_t jcc_off, size_t target_off) {
      const int8_t rel =
          static_cast<int8_t>(static_cast<int>(target_off) - static_cast<int>(jcc_off + 2U));
      const_cast<std::vector<uint8_t>&>(a.Bytes())[jcc_off + 1U] = static_cast<uint8_t>(rel);
    };
    auto patch_rel32 = [&](size_t jcc_off, size_t target_off) {
      const int32_t rel = static_cast<int32_t>(static_cast<int64_t>(target_off) -
                                               static_cast<int64_t>(jcc_off + 6U));
      a.PatchI32(jcc_off + 2U, rel);
    };

    a.Cli().Cld();
    a.MovRegImm64(X86Gpr::R15, kVirtioStateAddr);

    // 1. Map `[0x1'0000'0000, 0x1'4000'0000)` via 1 GiB leaf `PDPT[4]` (`0x3020`)
    //    so guest accesses 64-bit MMIO64 BAR0/BAR2 directly, and flush TLB.
    a.MovRegImm64(X86Gpr::RAX, q35_map::kBootPtBase + 0x1020ULL);
    a.MovRegImm64(X86Gpr::RCX, 0x1'0000'0083ULL).StoreMem(8U, X86Gpr::RAX, 0, X86Gpr::RCX);
    a.MovFromCr(X86Gpr::RAX, 3U).MovToCr(3U, X86Gpr::RAX);

    // 2. Copy AP trampoline blob to `0x8000` and populate AP GDT at `0x9000`.
    a.MovRegImm64(X86Gpr::RSI, tramp_src_addr);
    a.MovRegImm64(X86Gpr::RDI, kSmpTrampolineBase);
    a.MovRegImm32(X86Gpr::RCX, static_cast<uint32_t>(kSmpBlobSize));
    a.Rep().Movs(1U);

    a.MovRegImm64(X86Gpr::RDI, kSmpGdtAddr);
    a.Xor(8U, X86Gpr::RAX, X86Gpr::RAX).StoreMem(8U, X86Gpr::RDI, 0x00, X86Gpr::RAX);
    a.MovRegImm64(X86Gpr::RAX, 0x00CF'9A00'0000'FFFFULL)
        .StoreMem(8U, X86Gpr::RDI, 0x08, X86Gpr::RAX);
    a.MovRegImm64(X86Gpr::RAX, 0x00AF'9A00'0000'FFFFULL)
        .StoreMem(8U, X86Gpr::RDI, 0x10, X86Gpr::RAX);
    a.MovRegImm64(X86Gpr::RAX, 0x00CF'9200'0000'FFFFULL)
        .StoreMem(8U, X86Gpr::RDI, 0x18, X86Gpr::RAX);

    // 3. Install IDT64 gates for vectors `0x50` (CPU 0 blk) and `0x51` (CPU 1 rng),
    //    load IDTR on BSP, and enable BSP LAPIC (`SVR = 0x1FF`).
    EmitWriteIdtGate64(a, kBlkMsixVec, blk_isr_addr);
    EmitWriteIdtGate64(a, kRngMsixVec, rng_isr_addr);
    a.MovRegImm64(X86Gpr::RAX, kSmpTrampolineBase + kSmpIdtrOff);
    EmitLidtRax(a);
    a.MovRegImm64(X86Gpr::R14, q35_map::kLapicBase);
    a.MovRegImm32(X86Gpr::RAX, 0x1FFU).StoreMem(4U, X86Gpr::R14, 0x0F0, X86Gpr::RAX);

    // 4. Scan ECAM (`0xB000'0000`) Bus 0 slots `1..15` for modern VirtIO devices.
    a.MovRegImm32(X86Gpr::RCX, 1U);
    const size_t scan_loop = a.Size();
    a.MovRegReg(8U, X86Gpr::RAX, X86Gpr::RCX).ShlImm(8U, X86Gpr::RAX, 15U);
    a.MovRegImm64(X86Gpr::RSI, q35_map::kPcieEcamBase).Add(8U, X86Gpr::RSI, X86Gpr::RAX);
    a.LoadMem(4U, X86Gpr::RAX, X86Gpr::RSI, 0);
    a.MovRegReg(4U, X86Gpr::RDX, X86Gpr::RAX).AndImm(4U, X86Gpr::RDX, 0xFFFF);
    a.CmpImm(4U, X86Gpr::RDX, prism::VirtioPciDevice::kVendorIdVirtio);
    const size_t jne_next_slot = a.Size();
    a.JccRel32(5U, 0);
    a.ShrImm(4U, X86Gpr::RAX, 16U);

    auto match_dev = [&](uint32_t dev_id, int32_t slot_off, uint32_t mask_bit) {
      a.CmpImm(4U, X86Gpr::RAX, static_cast<int32_t>(dev_id));
      const size_t jne_skip = a.Size();
      a.JccRel8(5U, 0);
      a.StoreMem(8U, X86Gpr::R15, slot_off, X86Gpr::RCX);
      a.LoadMem(8U, X86Gpr::RDX, X86Gpr::R15, 0x90)
          .OrImm(8U, X86Gpr::RDX, static_cast<int32_t>(mask_bit))
          .StoreMem(8U, X86Gpr::R15, 0x90, X86Gpr::RDX);
      patch_rel8(jne_skip, a.Size());
    };
    match_dev(0x1042U, 0x28, 1U << 0U);  // virtio-blk
    match_dev(0x1044U, 0x30, 1U << 1U);  // virtio-rng
    match_dev(0x1043U, 0x38, 1U << 2U);  // virtio-console
    match_dev(0x105AU, 0x40, 1U << 3U);  // virtio-fs
    match_dev(0x1059U, 0x48, 1U << 4U);  // virtio-snd

    patch_rel32(jne_next_slot, a.Size());
    a.Inc(4U, X86Gpr::RCX);
    a.CmpImm(4U, X86Gpr::RCX, 16);
    a.JccRel32(4U, 0);  // JZ scan_done
    const size_t jz_scan_done = a.Size() - 6U;
    a.JmpRel32(static_cast<int32_t>(static_cast<int64_t>(scan_loop) -
                                    static_cast<int64_t>(a.Size() + 5U)));
    patch_rel32(jz_scan_done, a.Size());

    // Require all 5 attached PCIe devices (`blk`, `rng`, `console`, `fs`, `snd`).
    a.LoadMem(8U, X86Gpr::RAX, X86Gpr::R15, 0x90);
    a.CmpImm(8U, X86Gpr::RAX, 0x1F);
    fail_jumps.push_back(a.Size());
    a.JccRel32(5U, 0);

    // 5. Probe `virtio-fs` BAR4 sizing mask (expect 64-bit prefetchable 4 MiB).
    a.LoadMem(8U, X86Gpr::RAX, X86Gpr::R15, 0x40).ShlImm(8U, X86Gpr::RAX, 15U);
    a.MovRegImm64(X86Gpr::RSI, q35_map::kPcieEcamBase).Add(8U, X86Gpr::RSI, X86Gpr::RAX);
    a.MovRegImm32(X86Gpr::RAX, 0xFFFF'FFFFU);
    a.StoreMem(4U, X86Gpr::RSI, 0x20, X86Gpr::RAX).StoreMem(4U, X86Gpr::RSI, 0x24, X86Gpr::RAX);
    a.LoadMem(4U, X86Gpr::RAX, X86Gpr::RSI, 0x20).StoreMem(8U, X86Gpr::R15, 0x50, X86Gpr::RAX);
    a.LoadMem(4U, X86Gpr::RAX, X86Gpr::RSI, 0x24).StoreMem(8U, X86Gpr::R15, 0x58, X86Gpr::RAX);
    a.Xor(4U, X86Gpr::RAX, X86Gpr::RAX);
    a.StoreMem(4U, X86Gpr::RSI, 0x20, X86Gpr::RAX).StoreMem(4U, X86Gpr::RSI, 0x24, X86Gpr::RAX);

    // 6. Boot CPU 1 via `INIT-SIPI-SIPI` and wait until it enters `STI; HLT`.
    a.MovRegImm32(X86Gpr::RAX, 1U << 24U).StoreMem(4U, X86Gpr::R14, 0x310, X86Gpr::RAX);
    a.MovRegImm32(X86Gpr::RAX, 0x0000'4500U).StoreMem(4U, X86Gpr::R14, 0x300, X86Gpr::RAX);
    a.MovRegImm32(X86Gpr::RAX, 0x0000'8500U).StoreMem(4U, X86Gpr::R14, 0x300, X86Gpr::RAX);
    a.MovRegImm32(X86Gpr::RAX, 0x0000'4608U).StoreMem(4U, X86Gpr::R14, 0x300, X86Gpr::RAX);
    a.MovRegImm32(X86Gpr::RAX, 0x0000'4608U).StoreMem(4U, X86Gpr::R14, 0x300, X86Gpr::RAX);

    const size_t wait_ap_halted = a.Size();
    a.LoadMem(8U, X86Gpr::RAX, X86Gpr::R15, 0x08);
    a.Test(8U, X86Gpr::RAX, X86Gpr::RAX);
    a.JccRel8(4U, 0);
    patch_rel8(a.Size() - 2U, wait_ap_halted);

    // 7. Configure `virtio-blk` in MMIO64 with MSI-X entry 0 -> CPU 0 (`0xFEE0'0000`, 0x50).
    EmitInitVirtioPciQueue0Msix(a, 0x28, kVirtioBlkBar0, kVirtioBlkBar2, 0xFEE0'0000U, kBlkMsixVec,
                                kBlkDescAddr, kBlkAvailAddr, kBlkUsedAddr, fail_jumps);

    // Build `VIRTIO_BLK_T_IN` sector-0 read chain (`hdr -> 512B data -> 1B status`).
    a.MovRegImm64(X86Gpr::RDI, kBlkDescAddr);
    a.MovRegImm64(X86Gpr::RAX, kBlkReqAddr).StoreMem(8U, X86Gpr::RDI, 0x00, X86Gpr::RAX);
    a.MovRegImm32(X86Gpr::RAX, 16U).StoreMem(4U, X86Gpr::RDI, 0x08, X86Gpr::RAX);
    a.MovRegImm32(X86Gpr::RAX, 0x0001'0001U).StoreMem(4U, X86Gpr::RDI, 0x0C, X86Gpr::RAX);

    a.MovRegImm64(X86Gpr::RAX, kBlkDataAddr).StoreMem(8U, X86Gpr::RDI, 0x10, X86Gpr::RAX);
    a.MovRegImm32(X86Gpr::RAX, 512U).StoreMem(4U, X86Gpr::RDI, 0x18, X86Gpr::RAX);
    a.MovRegImm32(X86Gpr::RAX, 0x0002'0003U).StoreMem(4U, X86Gpr::RDI, 0x1C, X86Gpr::RAX);

    a.MovRegImm64(X86Gpr::RAX, kBlkStatusAddr).StoreMem(8U, X86Gpr::RDI, 0x20, X86Gpr::RAX);
    a.MovRegImm32(X86Gpr::RAX, 1U).StoreMem(4U, X86Gpr::RDI, 0x28, X86Gpr::RAX);
    a.MovRegImm32(X86Gpr::RAX, 0x0000'0002U).StoreMem(4U, X86Gpr::RDI, 0x2C, X86Gpr::RAX);

    // Pre-poison status byte to `0xAA` and submit header (`type=0, sector=0`).
    a.MovRegImm64(X86Gpr::RDI, kBlkStatusAddr);
    a.MovRegImm32(X86Gpr::RAX, 0xAAU).StoreMem(1U, X86Gpr::RDI, 0, X86Gpr::RAX);
    a.MovRegImm64(X86Gpr::RDI, kBlkAvailAddr);
    a.MovRegImm32(X86Gpr::RAX, 1U).StoreMem(2U, X86Gpr::RDI, 2, X86Gpr::RAX);
    a.Sfence();

    // Notify `virtio-blk` queue 0 and wait in `STI; HLT` for CPU 0 MSI-X vector `0x50`.
    a.MovRegImm64(X86Gpr::RDI, kVirtioBlkBar0 + prism::VirtioPciDevice::kNotifyCfgOffset);
    a.Xor(4U, X86Gpr::RAX, X86Gpr::RAX).StoreMem(2U, X86Gpr::RDI, 0, X86Gpr::RAX);

    const size_t wait_blk = a.Size();
    a.Cli();
    a.LoadMem(8U, X86Gpr::RAX, X86Gpr::R15, 0x10);
    a.Test(8U, X86Gpr::RAX, X86Gpr::RAX);
    const size_t jnz_blk_done = a.Size();
    a.JccRel8(5U, 0);
    a.Sti();
    a.Hlt();
    a.JmpRel8(static_cast<int8_t>(static_cast<int>(wait_blk) - static_cast<int>(a.Size() + 2U)));
    patch_rel8(jnz_blk_done, a.Size());
    a.Cli();

    // Capture `virtio-blk` used ring, status byte, and 16-byte sector-0 magic match.
    a.MovRegImm64(X86Gpr::RSI, kBlkUsedAddr);
    a.LoadMem(2U, X86Gpr::RAX, X86Gpr::RSI, 2)
        .MovZx(8U, 2U, X86Gpr::RAX, X86Gpr::RAX)
        .StoreMem(8U, X86Gpr::R15, 0x60, X86Gpr::RAX);
    a.LoadMem(4U, X86Gpr::RAX, X86Gpr::RSI, 8).StoreMem(8U, X86Gpr::R15, 0x68, X86Gpr::RAX);
    a.MovRegImm64(X86Gpr::RSI, kBlkStatusAddr);
    a.LoadMem(1U, X86Gpr::RAX, X86Gpr::RSI, 0)
        .MovZx(8U, 1U, X86Gpr::RAX, X86Gpr::RAX)
        .StoreMem(8U, X86Gpr::R15, 0x80, X86Gpr::RAX);

    uint64_t magic_lo = 0ULL;
    uint64_t magic_hi = 0ULL;
    std::memcpy(&magic_lo, kBlkSector0Magic, 8U);
    std::memcpy(&magic_hi, kBlkSector0Magic + 8U, 8U);
    a.MovRegImm64(X86Gpr::RSI, kBlkDataAddr);
    a.LoadMem(8U, X86Gpr::RAX, X86Gpr::RSI, 0);
    a.MovRegImm64(X86Gpr::RCX, magic_lo).Cmp(8U, X86Gpr::RAX, X86Gpr::RCX);
    const size_t jne_bad_magic0 = a.Size();
    a.JccRel8(5U, 0);
    a.LoadMem(8U, X86Gpr::RAX, X86Gpr::RSI, 8);
    a.MovRegImm64(X86Gpr::RCX, magic_hi).Cmp(8U, X86Gpr::RAX, X86Gpr::RCX);
    const size_t jne_bad_magic1 = a.Size();
    a.JccRel8(5U, 0);
    a.MovRegImm32(X86Gpr::RAX, 1U).StoreMem(8U, X86Gpr::R15, 0x88, X86Gpr::RAX);
    patch_rel8(jne_bad_magic0, a.Size());
    patch_rel8(jne_bad_magic1, a.Size());

    // 8. Configure `virtio-rng` in MMIO64 with MSI-X entry 0 -> CPU 1 (`0xFEE0'1000`, 0x51).
    EmitInitVirtioPciQueue0Msix(a, 0x30, kVirtioRngBar0, kVirtioRngBar2, 0xFEE0'1000U, kRngMsixVec,
                                kRngDescAddr, kRngAvailAddr, kRngUsedAddr, fail_jumps);
    a.MovRegImm64(X86Gpr::RDI, kRngDescAddr);
    a.MovRegImm64(X86Gpr::RAX, kRngDataAddr).StoreMem(8U, X86Gpr::RDI, 0x00, X86Gpr::RAX);
    a.MovRegImm32(X86Gpr::RAX, kRngReadBytes).StoreMem(4U, X86Gpr::RDI, 0x08, X86Gpr::RAX);
    a.MovRegImm32(X86Gpr::RAX, 0x0000'0002U).StoreMem(4U, X86Gpr::RDI, 0x0C, X86Gpr::RAX);
    a.MovRegImm64(X86Gpr::RDI, kRngAvailAddr);
    a.MovRegImm32(X86Gpr::RAX, 1U).StoreMem(2U, X86Gpr::RDI, 2, X86Gpr::RAX);
    a.Sfence();

    // Pause briefly so CPU 1 settles in `HLT`, then kick `virtio-rng` queue 0.
    a.MovRegImm32(X86Gpr::RCX, 1000U);
    const size_t pause_loop = a.Size();
    a.Pause().Dec(4U, X86Gpr::RCX).JccRel8(5U, 0);
    patch_rel8(a.Size() - 2U, pause_loop);

    a.MovRegImm64(X86Gpr::RDI, kVirtioRngBar0 + prism::VirtioPciDevice::kNotifyCfgOffset);
    a.Xor(4U, X86Gpr::RAX, X86Gpr::RAX).StoreMem(2U, X86Gpr::RDI, 0, X86Gpr::RAX);

    // Wait for CPU 1 to wake via MSI-X vector `0x51` and publish `cpu1_done = 1`.
    const size_t wait_cpu1 = a.Size();
    a.LoadMem(8U, X86Gpr::RAX, X86Gpr::R15, 0x20);
    a.Test(8U, X86Gpr::RAX, X86Gpr::RAX);
    a.JccRel8(4U, 0);
    patch_rel8(a.Size() - 2U, wait_cpu1);
    a.Mfence();

    // Emit `'V'` on COM1 and power off via ACPI S5 (`'F'` on any check failure).
    auto expect_u64 = [&](int32_t off, uint64_t expected) {
      a.LoadMem(8U, X86Gpr::RAX, X86Gpr::R15, off);
      a.MovRegImm64(X86Gpr::RCX, expected).Cmp(8U, X86Gpr::RAX, X86Gpr::RCX);
      fail_jumps.push_back(a.Size());
      a.JccRel32(5U, 0);
    };
    expect_u64(0x00, 1ULL);
    expect_u64(0x10, 1ULL);
    expect_u64(0x18, 1ULL);
    expect_u64(0x20, 1ULL);
    expect_u64(0x50, 0xFFFF'FFFF'FFC0'000CULL & 0xFFFF'FFFFULL);
    expect_u64(0x58, 0xFFFF'FFFFULL);
    expect_u64(0x60, 1ULL);
    expect_u64(0x68, 513ULL);
    expect_u64(0x70, 1ULL);
    expect_u64(0x78, kRngReadBytes);
    expect_u64(0x80, 0ULL);
    expect_u64(0x88, 1ULL);

    a.MovRegImm32(X86Gpr::RAX, 'V');
    const size_t jmp_emit = a.Size();
    a.JmpRel8(0);
    const size_t fail_off = a.Size();
    for (size_t j : fail_jumps) {
      patch_rel32(j, fail_off);
    }
    a.MovRegImm32(X86Gpr::RAX, 'F');
    patch_rel8(jmp_emit, a.Size());
    a.MovRegImm32(X86Gpr::RDX, q35_map::kCom1Base).OutDx(1U);
    a.MovRegImm32(X86Gpr::RDX, q35_map::kAcpiPm1aCnt).MovRegImm32(X86Gpr::RAX, 0x3400U).OutDx(2U);
    a.Cli().Hlt().JmpRel8(-3);

    // CPU 0 MSI-X ISR (vector `0x50`, `virtio-blk`).
    out_blk_isr_off = a.Size();
    a.Push(X86Gpr::RAX).Push(X86Gpr::RDI);
    a.MovRegImm64(X86Gpr::RDI, kVirtioStateAddr);
    a.MovRegImm32(X86Gpr::RAX, 1U).StoreMem(8U, X86Gpr::RDI, 0x10, X86Gpr::RAX);
    a.MovRegImm64(X86Gpr::RDI, q35_map::kLapicBase);
    a.Xor(4U, X86Gpr::RAX, X86Gpr::RAX).StoreMem(4U, X86Gpr::RDI, 0x0B0, X86Gpr::RAX);
    a.Pop(X86Gpr::RDI).Pop(X86Gpr::RAX).Iretq();

    // CPU 1 MSI-X ISR (vector `0x51`, `virtio-rng`).
    out_rng_isr_off = a.Size();
    a.Push(X86Gpr::RAX).Push(X86Gpr::RDI);
    a.MovRegImm64(X86Gpr::RDI, kVirtioStateAddr);
    a.MovRegImm32(X86Gpr::RAX, 1U).StoreMem(8U, X86Gpr::RDI, 0x18, X86Gpr::RAX);
    a.MovRegImm64(X86Gpr::RDI, q35_map::kLapicBase);
    a.Xor(4U, X86Gpr::RAX, X86Gpr::RAX).StoreMem(4U, X86Gpr::RDI, 0x0B0, X86Gpr::RAX);
    a.Pop(X86Gpr::RDI).Pop(X86Gpr::RAX).Iretq();

    out_tramp_off = (a.Size() + 15U) & ~size_t{15U};
    return a.Bytes();
  };

  size_t blk_isr_off = 0U;
  size_t rng_isr_off = 0U;
  size_t tramp_off = 0U;
  (void)build_pass(kTestStartup64Addr, kTestStartup64Addr, kTestStartup64Addr, blk_isr_off,
                   rng_isr_off, tramp_off);

  size_t blk_isr_off2 = 0U;
  size_t rng_isr_off2 = 0U;
  size_t tramp_off2 = 0U;
  const std::vector<uint8_t> code =
      build_pass(kTestStartup64Addr + blk_isr_off, kTestStartup64Addr + rng_isr_off,
                 kTestStartup64Addr + tramp_off, blk_isr_off2, rng_isr_off2, tramp_off2);
  EXPECT_EQ(blk_isr_off, blk_isr_off2);
  EXPECT_EQ(rng_isr_off, rng_isr_off2);
  EXPECT_EQ(tramp_off, tramp_off2);

  std::vector<uint8_t> payload(
      static_cast<size_t>(kTestPayloadStartupOff) + tramp_off + tramp_blob.size(), 0U);
  std::memcpy(payload.data() + kTestPayloadStartupOff, code.data(), code.size());
  std::memcpy(payload.data() + kTestPayloadStartupOff + tramp_off, tramp_blob.data(),
              tramp_blob.size());
  return payload;
}

TEST(X86Q35MachineTest, VirtioPcieMsixDaxAndMultiCpuAffinity) {
  TempDir dir("q35_virtio_msix");
  std::vector<uint8_t> disk_bytes(4096U, 0U);
  std::memcpy(disk_bytes.data(), kBlkSector0Magic, sizeof(kBlkSector0Magic) - 1U);
  const std::string disk_path = dir.WriteFile("disk.img", disk_bytes);

  const std::filesystem::path share_path = dir.path / "hostshare";
  ASSERT_TRUE(std::filesystem::create_directory(share_path));

  // First audit that all 8 VirtIO 1.2 PCIe device classes attach cleanly to Q35.
  VerifyAllEightVirtioDevicesOnQ35Board(disk_path, share_path.string());

  SyntheticBzImageOptions opt;
  opt.payload = BuildVirtioPcieMsixPayload();
  const std::string kernel_path = dir.WriteFile("bzImage", MakeSyntheticBzImage(opt));

  for (MachineConfig::ExecMode mode : ActiveX86ExecModes()) {
    SCOPED_TRACE(::testing::Message() << "exec_mode=" << ExecModeName(mode));

    std::string serial_out;
    MachineConfig cfg{};
    cfg.platform.arch = prism::GuestArch::X86_64;
    cfg.platform.board_kind = prism::BoardKind::Q35;
    cfg.platform.exec_mode = mode;
    cfg.platform.ram_mb = 32U;
    cfg.platform.num_cpus = 2U;
    cfg.platform.enable_virtio_rng = true;
    cfg.platform.console_mode = MachineConfig::ConsoleMode::AUTO;
    cfg.platform.net_mode = MachineConfig::NetMode::NONE;
    cfg.platform.audio = prism::AudioConfig{.kind = prism::AudioBackendKind::NULL_SINK};
    cfg.platform.shares = {prism::ShareConfig{share_path.string(), "hostshare", false}};
    cfg.platform.virtio_fs_dax_mb = kVirtioFsDaxMb;
    cfg.boot.kernel_path = kernel_path;
    cfg.boot.disk_path = disk_path;
    cfg.runtime.enable_stdin = false;
    cfg.runtime.max_insns = 50'000'000ULL;
    cfg.runtime.uart_tx_callback = [&](uint8_t b) { serial_out.push_back(static_cast<char>(b)); };

    auto machine_res = Machine::Create(cfg);
    ASSERT_TRUE(machine_res.IsOk()) << machine_res.GetStatus().Message();
    Machine& machine = *machine_res.Value();

    const auto run_res = machine.Run();
    ASSERT_TRUE(run_res.IsOk()) << run_res.GetStatus().Message();
    EXPECT_EQ(run_res.Value(), 0);
    EXPECT_EQ(serial_out, "V");

    const uint8_t* state = machine.Bus().DramHostPtr(kVirtioStateAddr, 0xA0U);
    ASSERT_NE(state, nullptr);
    EXPECT_EQ(ReadLe64(state + 0x00U), 1ULL);
    EXPECT_EQ(ReadLe64(state + 0x08U), 1ULL);
    EXPECT_EQ(ReadLe64(state + 0x10U), 1ULL);
    EXPECT_EQ(ReadLe64(state + 0x18U), 1ULL);
    EXPECT_EQ(ReadLe64(state + 0x20U), 1ULL);
    EXPECT_EQ(ReadLe64(state + 0x50U), 0xFFC0'000CULL);
    EXPECT_EQ(ReadLe64(state + 0x58U), 0xFFFF'FFFFULL);
    EXPECT_EQ(ReadLe64(state + 0x60U), 1ULL);
    EXPECT_EQ(ReadLe64(state + 0x68U), 513ULL);
    EXPECT_EQ(ReadLe64(state + 0x70U), 1ULL);
    EXPECT_EQ(ReadLe64(state + 0x78U), kRngReadBytes);
    EXPECT_EQ(ReadLe64(state + 0x80U), 0ULL);
    EXPECT_EQ(ReadLe64(state + 0x88U), 1ULL);
    EXPECT_EQ(ReadLe64(state + 0x90U), 0x1FULL);

    const uint8_t* blk_buf = machine.Bus().DramHostPtr(kBlkDataAddr, 16U);
    ASSERT_NE(blk_buf, nullptr);
    EXPECT_EQ(ReadAscii(blk_buf, 16U), kBlkSector0Magic);

    const uint8_t* rng_buf = machine.Bus().DramHostPtr(kRngDataAddr, kRngReadBytes);
    ASSERT_NE(rng_buf, nullptr);
    bool any_nonzero = false;
    for (uint32_t i = 0U; i < kRngReadBytes; ++i) {
      any_nonzero |= (rng_buf[i] != 0U);
    }
    EXPECT_TRUE(any_nonzero);
  }
}

}  // namespace
