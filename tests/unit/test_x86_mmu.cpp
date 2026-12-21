// =============================================================================
// tests/unit/test_x86_mmu.cpp — Unit Tests for x86_64 Walker, SoftTlb & Atomics
// =============================================================================

#include <gtest/gtest.h>

#include <array>
#include <cstdint>
#include <cstring>
#include <limits>
#include <mutex>
#include <vector>

#include "core/arch/x86_64/x86_defs.hpp"
#include "core/arch/x86_64/x86_mmu.hpp"
#include "core/arch/x86_64/x86_page_table_walker.hpp"
#include "core/arch/x86_64/x86_sysregs.hpp"
#include "core/cpu/cpu_state.hpp"
#include "core/cpu/watchpoint.hpp"
#include "core/mmio_device.hpp"
#include "core/mmu/address_space.hpp"
#include "core/mmu/soft_tlb.hpp"

namespace {

using prism::Addr;
using prism::AddressSpace;
using prism::CpuState;
using prism::Device;
using prism::MemWidth;
using prism::SoftTlb;
using prism::TlbBank;
using prism::TrapCause;
using prism::Watchpoint;
using prism::WatchpointHit;
using prism::WatchpointType;
using prism::X86AccessType;
using prism::X86AtomicOp;
using prism::X86CpuFeatures;
using prism::X86Exception;
using prism::X86FetchTranslation;
using prism::X86Mmu;
using prism::X86SysRegBank;
using prism::X86WalkResult;

constexpr Addr kLowDramBase = 0x0ULL;
constexpr size_t kLowDramSize = 2ULL * 1024ULL * 1024ULL;   // 2 MiB
constexpr Addr kHighDramBase = 0x1'0000'0000ULL;
constexpr size_t kHighDramSize = 2ULL * 1024ULL * 1024ULL;  // 2 MiB

// x86_64 paging-structure entry bits (Intel SDM Vol. 3A §4.5).
constexpr uint64_t kPteP = uint64_t{1} << 0;
constexpr uint64_t kPteW = uint64_t{1} << 1;
constexpr uint64_t kPteU = uint64_t{1} << 2;
constexpr uint64_t kPteA = uint64_t{1} << 5;
constexpr uint64_t kPteD = uint64_t{1} << 6;
constexpr uint64_t kPtePs = uint64_t{1} << 7;
constexpr uint64_t kPteG = uint64_t{1} << 8;
constexpr uint64_t kPteNx = uint64_t{1} << 63;

// `#PF` error-code bits (Intel SDM Vol. 3A §4.7).
constexpr uint32_t kPfP = 1U << 0;
constexpr uint32_t kPfW = 1U << 1;
constexpr uint32_t kPfU = 1U << 2;
constexpr uint32_t kPfRsvd = 1U << 3;
constexpr uint32_t kPfI = 1U << 4;

constexpr uint64_t kPml4Pa = 0x0000'2000ULL;
constexpr uint64_t kPdptPa = 0x0000'3000ULL;
constexpr uint64_t kPdPa = 0x0000'4000ULL;
constexpr uint64_t kPtPa = 0x0000'5000ULL;
constexpr uint64_t kGdtPa = 0x0000'1000ULL;

constexpr uint64_t EntryAddr(uint64_t table_pa, uint64_t vaddr, unsigned shift) noexcept {
  return table_pa + (((vaddr >> shift) & 0x1FFULL) * 8ULL);
}

void WriteEntry(AddressSpace& bus, uint64_t table_pa, uint64_t vaddr, unsigned shift,
                uint64_t val) {
  ASSERT_TRUE(bus.WritePhys(EntryAddr(table_pa, vaddr, shift), 8U, val));
}

uint64_t ReadEntry(AddressSpace& bus, uint64_t table_pa, uint64_t vaddr, unsigned shift) {
  uint64_t val = 0ULL;
  EXPECT_TRUE(bus.PeekPhys(EntryAddr(table_pa, vaddr, shift), 8U, val));
  return val;
}

class ScratchMmioDevice final : public Device {
 public:
  uint64_t Read(uint64_t offset, uint8_t size) override {
    uint64_t out = 0ULL;
    if (offset + size <= data_.size()) {
      std::memcpy(&out, data_.data() + offset, size);
    }
    return out;
  }

  void Write(uint64_t offset, uint8_t size, uint64_t value) override {
    if (offset + size <= data_.size()) {
      std::memcpy(data_.data() + offset, &value, size);
    }
  }

  uint64_t Peek(uint64_t offset, uint8_t size) override {
    uint64_t out = 0ULL;
    if (offset + size <= data_.size()) {
      std::memcpy(&out, data_.data() + offset, size);
    }
    return out;
  }

 private:
  std::array<uint8_t, 4096> data_{};
};

TEST(X86WalkerTest, Translates4Kib2MibAnd1GibPages) {
  AddressSpace bus(kLowDramBase, kLowDramSize);
  X86SysRegBank sysregs(0U);
  CpuState cpu{};
  sysregs.ResetToLongMode(cpu, 0x1000ULL, kPml4Pa, kGdtPa);
  EXPECT_TRUE(sysregs.WriteCr4(sysregs.Cr4() | prism::kX86Cr4Pge).ok);

  // 4 KiB mapping: VA `0x0000'0000'0000'7000` -> PA `0x0000'0000'0002'0000` (RW, G).
  constexpr Addr kVa4k = 0x0000'0000'0000'7000ULL;
  constexpr Addr kPa4k = 0x0000'0000'0002'0000ULL;
  WriteEntry(bus, kPml4Pa, kVa4k, 39U, kPdptPa | kPteP | kPteW | kPteU);
  WriteEntry(bus, kPdptPa, kVa4k, 30U, kPdPa | kPteP | kPteW | kPteU);
  WriteEntry(bus, kPdPa, kVa4k, 21U, kPtPa | kPteP | kPteW | kPteU);
  WriteEntry(bus, kPtPa, kVa4k, 12U, kPa4k | kPteP | kPteW | kPteG);

  const X86WalkResult w4k =
      prism::WalkX86PageTable(bus, sysregs, prism::X86Rflags(cpu), kVa4k + 0x123ULL,
                              X86AccessType::READ, /*update_ad=*/true);
  ASSERT_TRUE(w4k.ok);
  EXPECT_EQ(w4k.paddr, kPa4k + 0x123ULL);
  EXPECT_EQ(w4k.page_shift, 12U);
  EXPECT_TRUE(w4k.writable);
  EXPECT_TRUE(w4k.executable);
  EXPECT_FALSE(w4k.user);
  EXPECT_TRUE(w4k.global);

  // 2 MiB leaf (`PD.PS = 1`): VA `0x0000'0000'0020'0000` -> PA `0x0000'0000'0040'0000`.
  constexpr Addr kVa2m = 0x0000'0000'0020'0000ULL;
  constexpr Addr kPa2m = 0x0000'0000'0040'0000ULL;
  WriteEntry(bus, kPdPa, kVa2m, 21U, kPa2m | kPteP | kPteW | kPtePs | kPteU);

  const X86WalkResult w2m =
      prism::WalkX86PageTable(bus, sysregs, prism::X86Rflags(cpu), kVa2m + 0x12'3456ULL,
                              X86AccessType::WRITE, /*update_ad=*/true);
  ASSERT_TRUE(w2m.ok);
  EXPECT_EQ(w2m.paddr, kPa2m + 0x12'3456ULL);
  EXPECT_EQ(w2m.page_shift, 21U);
  EXPECT_TRUE(w2m.user);
  EXPECT_FALSE(w2m.global);
  EXPECT_NE(ReadEntry(bus, kPdPa, kVa2m, 21U) & kPteA, 0ULL);
  EXPECT_NE(ReadEntry(bus, kPdPa, kVa2m, 21U) & kPteD, 0ULL);

  // 1 GiB leaf (`PDPT.PS = 1`): VA `0x0000'0000'4000'0000` -> PA `0x0000'0001'0000'0000`.
  constexpr Addr kVa1g = 0x0000'0000'4000'0000ULL;
  constexpr Addr kPa1g = 0x0000'0001'0000'0000ULL;
  WriteEntry(bus, kPdptPa, kVa1g, 30U, kPa1g | kPteP | kPtePs | kPteG);

  const X86WalkResult w1g =
      prism::WalkX86PageTable(bus, sysregs, prism::X86Rflags(cpu), kVa1g + 0x0123'4567ULL,
                              X86AccessType::READ, /*update_ad=*/true);
  ASSERT_TRUE(w1g.ok);
  EXPECT_EQ(w1g.paddr, kPa1g + 0x0123'4567ULL);
  EXPECT_EQ(w1g.page_shift, 30U);
  EXPECT_TRUE(w1g.global);

  // Disabling `CR4.PGE` clears the effective global flag on leaf entries.
  EXPECT_TRUE(sysregs.WriteCr4(sysregs.Cr4() & ~prism::kX86Cr4Pge).ok);
  const X86WalkResult w1g_nog = prism::WalkX86PageTable(bus, sysregs, prism::X86Rflags(cpu), kVa1g,
                                                        X86AccessType::READ, /*update_ad=*/false);
  ASSERT_TRUE(w1g_nog.ok);
  EXPECT_FALSE(w1g_nog.global);
}

TEST(X86WalkerTest, EnforcesWpNxeSmepSmapReservedBitsAndAtomicAd) {
  AddressSpace bus(kLowDramBase, kLowDramSize);
  X86SysRegBank sysregs(0U);
  CpuState cpu{};
  sysregs.ResetToLongMode(cpu, 0x1000ULL, kPml4Pa, kGdtPa);

  constexpr Addr kVaRo = 0x0000'0000'0000'8000ULL;
  constexpr Addr kVaUser = 0x0000'0000'0000'9000ULL;
  constexpr Addr kVaNx = 0x0000'0000'0000'A000ULL;
  constexpr Addr kVaRsvdPa = 0x0000'0000'0000'B000ULL;
  constexpr Addr kVaRsvd2m = 0x0000'0000'0020'0000ULL;
  constexpr Addr kVaRsvd1g = 0x0000'0000'4000'0000ULL;
  constexpr Addr kVaPml4Ps = 0x0000'0080'0000'0000ULL;
  constexpr Addr kVaNotPresent = 0x0000'0000'0000'C000ULL;
  constexpr Addr kVaDirtyTest = 0x0000'0000'0000'D000ULL;

  WriteEntry(bus, kPml4Pa, kVaRo, 39U, kPdptPa | kPteP | kPteW | kPteU);
  WriteEntry(bus, kPdptPa, kVaRo, 30U, kPdPa | kPteP | kPteW | kPteU);
  WriteEntry(bus, kPdPa, kVaRo, 21U, kPdPa + 0x1000ULL | kPteP | kPteW | kPteU);
  // kPtPa is kPdPa + 0x1000ULL.
  WriteEntry(bus, kPtPa, kVaRo, 12U, 0x0003'0000ULL | kPteP);
  WriteEntry(bus, kPtPa, kVaUser, 12U, 0x0003'1000ULL | kPteP | kPteU);
  WriteEntry(bus, kPtPa, kVaNx, 12U, 0x0003'2000ULL | kPteP | kPteW | kPteU | kPteNx);
  // Bit 40 set (beyond 40-bit PA).
  WriteEntry(bus, kPtPa, kVaRsvdPa, 12U, (uint64_t{1} << 40) | kPteP | kPteW);
  // 2 MiB PDE with reserved alignment bit 13 set.
  WriteEntry(bus, kPdPa, kVaRsvd2m, 21U, 0x0040'0000ULL | (uint64_t{1} << 13) | kPteP | kPtePs);
  // 1 GiB PDPTE with reserved alignment bit 20 set.
  WriteEntry(bus, kPdptPa, kVaRsvd1g, 30U, 0x4000'0000ULL | (uint64_t{1} << 20) | kPteP | kPtePs);
  // PML4E with reserved PS bit 7 set.
  WriteEntry(bus, kPml4Pa, kVaPml4Ps, 39U, kPdptPa | kPteP | kPtePs);
  // Writable page with A=0, D=0.
  WriteEntry(bus, kPtPa, kVaDirtyTest, 12U, 0x0003'3000ULL | kPteP | kPteW);

  // 1. Not-present PTE error codes (P=0, W/U/I).
  sysregs.SetCpl(3U);
  const X86WalkResult np_user_w = prism::WalkX86PageTable(bus, sysregs, prism::X86Rflags(cpu),
                                                          kVaNotPresent, X86AccessType::WRITE);
  EXPECT_FALSE(np_user_w.ok);
  EXPECT_EQ(np_user_w.pf_error_code, kPfW | kPfU);
  const X86WalkResult np_user_i = prism::WalkX86PageTable(bus, sysregs, prism::X86Rflags(cpu),
                                                          kVaNotPresent, X86AccessType::EXEC);
  EXPECT_FALSE(np_user_i.ok);
  EXPECT_EQ(np_user_i.pf_error_code, kPfU | kPfI);

  // 2. CPL=3 access to supervisor page raises P|U.
  const X86WalkResult u_to_s =
      prism::WalkX86PageTable(bus, sysregs, prism::X86Rflags(cpu), kVaRo, X86AccessType::READ);
  EXPECT_FALSE(u_to_s.ok);
  EXPECT_EQ(u_to_s.pf_error_code, kPfP | kPfU);

  // 3. CR0.WP = 0 allows CPL=0 write to RO page; CR0.WP = 1 denies with P|W.
  sysregs.SetCpl(0U);
  EXPECT_TRUE(sysregs.WriteCr0(sysregs.Cr0() & ~prism::kX86Cr0Wp).ok);
  EXPECT_TRUE(prism::WalkX86PageTable(bus, sysregs, prism::X86Rflags(cpu), kVaRo,
                                      X86AccessType::WRITE, /*update_ad=*/false)
                  .ok);
  EXPECT_TRUE(sysregs.WriteCr0(sysregs.Cr0() | prism::kX86Cr0Wp).ok);
  const X86WalkResult wp_fault =
      prism::WalkX86PageTable(bus, sysregs, prism::X86Rflags(cpu), kVaRo, X86AccessType::WRITE);
  EXPECT_FALSE(wp_fault.ok);
  EXPECT_EQ(wp_fault.pf_error_code, kPfP | kPfW);
  // Faulting write must not set A or D on the leaf entry.
  EXPECT_EQ(ReadEntry(bus, kPtPa, kVaRo, 12U) & (kPteA | kPteD), 0ULL);

  // 4. EFER.NXE = 0 with NX=1 raises P|RSVD even on READ.
  sysregs.SetEfer(sysregs.Efer() & ~prism::kX86EferNxe);
  const X86WalkResult nx_rsvd =
      prism::WalkX86PageTable(bus, sysregs, prism::X86Rflags(cpu), kVaNx, X86AccessType::READ);
  EXPECT_FALSE(nx_rsvd.ok);
  EXPECT_EQ(nx_rsvd.pf_error_code, kPfP | kPfRsvd);

  // 5. EFER.NXE = 1 allows READ on NX page, denies EXEC with P|I (and U for CPL=3).
  sysregs.SetEfer(sysregs.Efer() | prism::kX86EferNxe);
  EXPECT_TRUE(prism::WalkX86PageTable(bus, sysregs, prism::X86Rflags(cpu), kVaNx,
                                      X86AccessType::READ, /*update_ad=*/false)
                  .ok);
  const X86WalkResult nx_exec_s =
      prism::WalkX86PageTable(bus, sysregs, prism::X86Rflags(cpu), kVaNx, X86AccessType::EXEC);
  EXPECT_FALSE(nx_exec_s.ok);
  EXPECT_EQ(nx_exec_s.pf_error_code, kPfP | kPfI);
  sysregs.SetCpl(3U);
  const X86WalkResult nx_exec_u =
      prism::WalkX86PageTable(bus, sysregs, prism::X86Rflags(cpu), kVaNx, X86AccessType::EXEC);
  EXPECT_FALSE(nx_exec_u.ok);
  EXPECT_EQ(nx_exec_u.pf_error_code, kPfP | kPfU | kPfI);
  sysregs.SetCpl(0U);

  // 6. CR4.SMEP blocks supervisor EXEC of user page (P|I, U=0).
  EXPECT_TRUE(sysregs.WriteCr4(sysregs.Cr4() | prism::kX86Cr4Smep).ok);
  const X86WalkResult smep_fault =
      prism::WalkX86PageTable(bus, sysregs, prism::X86Rflags(cpu), kVaUser, X86AccessType::EXEC);
  EXPECT_FALSE(smep_fault.ok);
  EXPECT_EQ(smep_fault.pf_error_code, kPfP | kPfI);
  EXPECT_TRUE(sysregs.WriteCr4(sysregs.Cr4() & ~prism::kX86Cr4Smep).ok);
  EXPECT_TRUE(prism::WalkX86PageTable(bus, sysregs, prism::X86Rflags(cpu), kVaUser,
                                      X86AccessType::EXEC, /*update_ad=*/false)
                  .ok);

  // 7. CR4.SMAP blocks supervisor data read/write to user page unless RFLAGS.AC=1.
  EXPECT_TRUE(sysregs.WriteCr4(sysregs.Cr4() | prism::kX86Cr4Smap).ok);
  EXPECT_TRUE(sysregs.WriteCr0(sysregs.Cr0() & ~prism::kX86Cr0Wp).ok);
  const X86WalkResult smap_r =
      prism::WalkX86PageTable(bus, sysregs, prism::X86Rflags(cpu), kVaUser, X86AccessType::READ);
  EXPECT_FALSE(smap_r.ok);
  EXPECT_EQ(smap_r.pf_error_code, kPfP);
  const X86WalkResult smap_w =
      prism::WalkX86PageTable(bus, sysregs, prism::X86Rflags(cpu), kVaUser, X86AccessType::WRITE);
  EXPECT_FALSE(smap_w.ok);
  EXPECT_EQ(smap_w.pf_error_code, kPfP | kPfW);
  // Setting RFLAGS.AC allows both read and write (since CR0.WP=0).
  const uint64_t rflags_ac = prism::X86Rflags(cpu) | prism::kX86RflagsAc;
  EXPECT_TRUE(prism::WalkX86PageTable(bus, sysregs, rflags_ac, kVaUser, X86AccessType::READ,
                                      /*update_ad=*/false)
                  .ok);
  EXPECT_TRUE(prism::WalkX86PageTable(bus, sysregs, rflags_ac, kVaUser, X86AccessType::WRITE,
                                      /*update_ad=*/false)
                  .ok);
  EXPECT_TRUE(sysregs.WriteCr0(sysregs.Cr0() | prism::kX86Cr0Wp).ok);
  EXPECT_TRUE(sysregs.WriteCr4(sysregs.Cr4() & ~prism::kX86Cr4Smap).ok);

  // 8. Reserved PA bits, superpage alignment bits, and PML4.PS raise P|RSVD.
  EXPECT_EQ(
      prism::WalkX86PageTable(bus, sysregs, prism::X86Rflags(cpu), kVaRsvdPa, X86AccessType::READ)
          .pf_error_code,
      kPfP | kPfRsvd);
  EXPECT_EQ(
      prism::WalkX86PageTable(bus, sysregs, prism::X86Rflags(cpu), kVaRsvd2m, X86AccessType::READ)
          .pf_error_code,
      kPfP | kPfRsvd);
  EXPECT_EQ(
      prism::WalkX86PageTable(bus, sysregs, prism::X86Rflags(cpu), kVaRsvd1g, X86AccessType::READ)
          .pf_error_code,
      kPfP | kPfRsvd);
  EXPECT_EQ(
      prism::WalkX86PageTable(bus, sysregs, prism::X86Rflags(cpu), kVaPml4Ps, X86AccessType::READ)
          .pf_error_code,
      kPfP | kPfRsvd);

  // 9. `update_ad = false` leaves A/D untouched; READ sets A only; WRITE sets A and D.
  EXPECT_TRUE(prism::WalkX86PageTable(bus, sysregs, prism::X86Rflags(cpu), kVaDirtyTest,
                                      X86AccessType::WRITE, /*update_ad=*/false)
                  .ok);
  EXPECT_EQ(ReadEntry(bus, kPtPa, kVaDirtyTest, 12U) & (kPteA | kPteD), 0ULL);

  EXPECT_TRUE(prism::WalkX86PageTable(bus, sysregs, prism::X86Rflags(cpu), kVaDirtyTest,
                                      X86AccessType::READ, /*update_ad=*/true)
                  .ok);
  EXPECT_EQ(ReadEntry(bus, kPtPa, kVaDirtyTest, 12U) & (kPteA | kPteD), kPteA);

  EXPECT_TRUE(prism::WalkX86PageTable(bus, sysregs, prism::X86Rflags(cpu), kVaDirtyTest,
                                      X86AccessType::WRITE, /*update_ad=*/true)
                  .ok);
  EXPECT_EQ(ReadEntry(bus, kPtPa, kVaDirtyTest, 12U) & (kPteA | kPteD), kPteA | kPteD);

  // 10. 1 GiB leaf is rejected with P|RSVD when `features.pdpe1gb == false`.
  X86CpuFeatures no_1g = X86CpuFeatures::X86_64V2();
  no_1g.pdpe1gb = false;
  X86SysRegBank sysregs_no1g(0U, no_1g);
  sysregs_no1g.ResetToLongMode(cpu, 0x1000ULL, kPml4Pa, kGdtPa);
  WriteEntry(bus, kPdptPa, kVaRsvd1g, 30U, 0x4000'0000ULL | kPteP | kPtePs);
  const X86WalkResult pdpe_no1g = prism::WalkX86PageTable(bus, sysregs_no1g, prism::X86Rflags(cpu),
                                                          kVaRsvd1g, X86AccessType::READ);
  EXPECT_FALSE(pdpe_no1g.ok);
  EXPECT_EQ(pdpe_no1g.pf_error_code, kPfP | kPfRsvd);
}

TEST(X86MmuTest, MultiSegmentDramAtomicsAndCodePageWriteCallbacks) {
  AddressSpace bus(kLowDramBase, kLowDramSize);
  ASSERT_TRUE(bus.AddDramSegment(kHighDramBase, kHighDramSize).IsOk());
  SoftTlb tlb;
  std::vector<uint64_t> smc_hits;
  X86Mmu mmu(bus, tlb, [&](uint64_t pa) { smc_hits.push_back(pa); });
  X86SysRegBank sysregs(0U);
  CpuState cpu{};
  std::mutex amo_mu;

  sysregs.ResetToLongMode(cpu, 0x1000ULL, kPml4Pa, kGdtPa);
  mmu.SyncActiveTlb(cpu, sysregs);

  constexpr uint64_t kHighPdpt = 0x0000'6000ULL;
  constexpr uint64_t kHighPd = 0x0000'7000ULL;
  constexpr uint64_t kHighPt = 0x0000'8000ULL;

  constexpr Addr kVaLow = 0x0000'0000'0001'0000ULL;
  constexpr Addr kPaLow = 0x0000'0000'0001'0000ULL;
  constexpr Addr kVaHighData = 0xFFFF'8001'0000'2000ULL;
  constexpr Addr kPaHighData = kHighDramBase + 0x2000ULL;
  constexpr Addr kVaHighCode = 0xFFFF'8001'0000'3000ULL;
  constexpr Addr kPaHighCode = kHighDramBase + 0x3000ULL;

  // Low DRAM mapping.
  WriteEntry(bus, kPml4Pa, kVaLow, 39U, kPdptPa | kPteP | kPteW);
  WriteEntry(bus, kPdptPa, kVaLow, 30U, kPdPa | kPteP | kPteW);
  WriteEntry(bus, kPdPa, kVaLow, 21U, kPtPa | kPteP | kPteW);
  WriteEntry(bus, kPtPa, kVaLow, 12U, kPaLow | kPteP | kPteW);

  // High DRAM mapping (`0x1'0000'0000+`).
  WriteEntry(bus, kPml4Pa, kVaHighData, 39U, kHighPdpt | kPteP | kPteW);
  WriteEntry(bus, kHighPdpt, kVaHighData, 30U, kHighPd | kPteP | kPteW);
  WriteEntry(bus, kHighPd, kVaHighData, 21U, kHighPt | kPteP | kPteW);
  WriteEntry(bus, kHighPt, kVaHighData, 12U, kPaHighData | kPteP | kPteW);
  WriteEntry(bus, kHighPt, kVaHighCode, 12U, kPaHighCode | kPteP | kPteW);

  // `TranslateFetch` must return the exact high physical address on both miss and SoftTLB hit.
  const X86FetchTranslation f0 = mmu.TranslateFetch(cpu, sysregs, kVaHighCode);
  ASSERT_TRUE(f0.ok);
  EXPECT_EQ(f0.paddr, kPaHighCode);
  const X86FetchTranslation f1 = mmu.TranslateFetch(cpu, sysregs, kVaHighCode);
  ASSERT_TRUE(f1.ok);
  EXPECT_EQ(f1.paddr, kPaHighCode);

  // Load of writable high DRAM with D=0 must NOT install write_tag; Store sets D=1.
  ASSERT_TRUE(bus.WritePhys(kPaHighData, 8U, 0x1111'2222'3333'4444ULL));
  uint64_t val = 0ULL;
  ASSERT_TRUE(mmu.Load(cpu, sysregs, kVaHighData, MemWidth::U64, val));
  EXPECT_EQ(val, 0x1111'2222'3333'4444ULL);
  EXPECT_EQ(tlb.EntryFor(TlbBank::SUPERVISOR_SUM, kVaHighData).write_tag, prism::kInvalidTlbTag);
  ASSERT_TRUE(mmu.Store(cpu, sysregs, kVaHighData, MemWidth::U64, 100ULL));
  EXPECT_NE(ReadEntry(bus, kHighPt, kVaHighData, 12U) & kPteD, 0ULL);
  EXPECT_EQ(tlb.EntryFor(TlbBank::SUPERVISOR_SUM, kVaHighData).write_tag, kVaHighData);
  // Non-code page write does not trigger SMC callback.
  EXPECT_TRUE(smc_hits.empty());

  // Mark low and high pages as code pages and clear write_tag per Prism's SMC contract.
  ASSERT_TRUE(bus.MarkCodePage(kPaLow, 0U));
  ASSERT_TRUE(bus.MarkCodePage(kPaHighData, 0U));
  tlb.ClearWriteTagAtomic(kVaHighData);
  ASSERT_TRUE(bus.MarkCodePage(kPaHighCode, 0U));
  tlb.ClearWriteTagAtomic(kVaHighCode);

  ASSERT_TRUE(mmu.Store(cpu, sysregs, kVaLow, MemWidth::U64, 42ULL));
  ASSERT_TRUE(mmu.Store(cpu, sysregs, kVaHighData, MemWidth::U64, 10ULL));
  ASSERT_GE(smc_hits.size(), 2U);
  EXPECT_EQ(smc_hits[0], kPaLow);
  EXPECT_EQ(smc_hits[1], kPaHighData);
  smc_hits.clear();

  // `AtomicRmw` on high code page reports exact `0x1'0000'2000` PA.
  uint64_t old_val = 0ULL;
  uint64_t new_val = 0ULL;
  ASSERT_TRUE(mmu.AtomicRmw(cpu, sysregs, kVaHighData, 8U, X86AtomicOp::ADD, 5ULL, false, old_val,
                            new_val, &amo_mu));
  EXPECT_EQ(old_val, 10ULL);
  EXPECT_EQ(new_val, 15ULL);
  ASSERT_EQ(smc_hits.size(), 1U);
  EXPECT_EQ(smc_hits[0], kPaHighData);
  smc_hits.clear();

  ASSERT_TRUE(mmu.AtomicRmw(cpu, sysregs, kVaHighData, 8U, X86AtomicOp::ADC, 4ULL, true, old_val,
                            new_val, &amo_mu));
  EXPECT_EQ(old_val, 15ULL);
  EXPECT_EQ(new_val, 20ULL);

  ASSERT_TRUE(mmu.AtomicRmw(cpu, sysregs, kVaHighData, 8U, X86AtomicOp::SBB, 3ULL, true, old_val,
                            new_val, &amo_mu));
  EXPECT_EQ(old_val, 20ULL);
  EXPECT_EQ(new_val, 16ULL);

  ASSERT_TRUE(mmu.AtomicRmw(cpu, sysregs, kVaHighData, 8U, X86AtomicOp::BTS, 8ULL, false, old_val,
                            new_val, &amo_mu));
  EXPECT_EQ(new_val, 16ULL | (1ULL << 8));
  ASSERT_TRUE(mmu.AtomicRmw(cpu, sysregs, kVaHighData, 8U, X86AtomicOp::BTC, 4ULL, false, old_val,
                            new_val, &amo_mu));
  EXPECT_EQ(new_val, 1ULL << 8);
  ASSERT_TRUE(mmu.AtomicRmw(cpu, sysregs, kVaHighData, 8U, X86AtomicOp::BTR, 8ULL, false, old_val,
                            new_val, &amo_mu));
  EXPECT_EQ(new_val, 0ULL);

  ASSERT_TRUE(mmu.AtomicRmw(cpu, sysregs, kVaHighData, 8U, X86AtomicOp::XCHG, 77ULL, false, old_val,
                            new_val, &amo_mu));
  EXPECT_EQ(old_val, 0ULL);
  EXPECT_EQ(new_val, 77ULL);
  ASSERT_TRUE(mmu.AtomicRmw(cpu, sysregs, kVaHighData, 8U, X86AtomicOp::XADD, 3ULL, false, old_val,
                            new_val, &amo_mu));
  EXPECT_EQ(old_val, 77ULL);
  EXPECT_EQ(new_val, 80ULL);
  ASSERT_TRUE(mmu.AtomicRmw(cpu, sysregs, kVaHighData, 8U, X86AtomicOp::INC, 0ULL, false, old_val,
                            new_val, &amo_mu));
  EXPECT_EQ(new_val, 81ULL);
  ASSERT_TRUE(mmu.AtomicRmw(cpu, sysregs, kVaHighData, 8U, X86AtomicOp::DEC, 0ULL, false, old_val,
                            new_val, &amo_mu));
  EXPECT_EQ(new_val, 80ULL);
  ASSERT_TRUE(mmu.AtomicRmw(cpu, sysregs, kVaHighData, 8U, X86AtomicOp::NEG, 0ULL, false, old_val,
                            new_val, &amo_mu));
  EXPECT_EQ(new_val, static_cast<uint64_t>(-int64_t{80}));
  ASSERT_TRUE(mmu.AtomicRmw(cpu, sysregs, kVaHighData, 8U, X86AtomicOp::NOT, 0ULL, false, old_val,
                            new_val, &amo_mu));
  EXPECT_EQ(new_val, 79ULL);
  ASSERT_TRUE(mmu.AtomicRmw(cpu, sysregs, kVaHighData, 8U, X86AtomicOp::SUB, 9ULL, false, old_val,
                            new_val, &amo_mu));
  EXPECT_EQ(new_val, 70ULL);
  ASSERT_TRUE(mmu.AtomicRmw(cpu, sysregs, kVaHighData, 8U, X86AtomicOp::AND, 0x0FULL, false,
                            old_val, new_val, &amo_mu));
  EXPECT_EQ(new_val, 6ULL);
  ASSERT_TRUE(mmu.AtomicRmw(cpu, sysregs, kVaHighData, 8U, X86AtomicOp::OR, 0x30ULL, false, old_val,
                            new_val, &amo_mu));
  EXPECT_EQ(new_val, 0x36ULL);
  ASSERT_TRUE(mmu.AtomicRmw(cpu, sysregs, kVaHighData, 8U, X86AtomicOp::XOR, 0x36ULL, false,
                            old_val, new_val, &amo_mu));
  EXPECT_EQ(new_val, 0ULL);

  // `AtomicCmpxchg` match & mismatch on high code page.
  smc_hits.clear();
  bool matched = false;
  ASSERT_TRUE(
      mmu.AtomicCmpxchg(cpu, sysregs, kVaHighData, 8U, 123ULL, 999ULL, old_val, matched, &amo_mu));
  EXPECT_FALSE(matched);
  EXPECT_EQ(old_val, 0ULL);
  EXPECT_TRUE(smc_hits.empty());

  ASSERT_TRUE(mmu.AtomicCmpxchg(cpu, sysregs, kVaHighData, 8U, 0ULL, 0xAAAA'BBBB'CCCC'DDDDULL,
                                old_val, matched, &amo_mu));
  EXPECT_TRUE(matched);
  EXPECT_EQ(old_val, 0ULL);
  ASSERT_EQ(smc_hits.size(), 1U);
  EXPECT_EQ(smc_hits[0], kPaHighData);

  // `AtomicCmpxchg16b`: unaligned raises `#GP(0)`; aligned succeeds & notifies exact high PA.
  smc_hits.clear();
  uint64_t old_lo = 0ULL;
  uint64_t old_hi = 0ULL;
  EXPECT_FALSE(mmu.AtomicCmpxchg16b(cpu, sysregs, kVaHighData + 8ULL, 0ULL, 0ULL, 1ULL, 2ULL,
                                    old_lo, old_hi, matched, &amo_mu));
  EXPECT_TRUE(cpu.trap_pending);
  EXPECT_EQ(prism::UnpackX86TrapVector(cpu.pending_trap.code),
            static_cast<uint8_t>(X86Exception::GP));
  EXPECT_TRUE(prism::UnpackX86TrapHasErrorCode(cpu.pending_trap.code));
  EXPECT_EQ(prism::UnpackX86TrapErrorCode(cpu.pending_trap.code), 0U);
  cpu.trap_pending = false;

  ASSERT_TRUE(bus.WritePhys(kPaHighData + 8ULL, 8U, 0x1111'2222'3333'4444ULL));
  ASSERT_TRUE(mmu.AtomicCmpxchg16b(cpu, sysregs, kVaHighData, 0xAAAA'BBBB'CCCC'DDDDULL,
                                   0x1111'2222'3333'4444ULL, 0x1234ULL, 0x5678ULL, old_lo, old_hi,
                                   matched, &amo_mu));
  EXPECT_TRUE(matched);
  EXPECT_EQ(old_lo, 0xAAAA'BBBB'CCCC'DDDDULL);
  EXPECT_EQ(old_hi, 0x1111'2222'3333'4444ULL);
  ASSERT_EQ(smc_hits.size(), 1U);
  EXPECT_EQ(smc_hits[0], kPaHighData);

  uint64_t v_lo = 0ULL;
  uint64_t v_hi = 0ULL;
  ASSERT_TRUE(bus.ReadPhys(kPaHighData, 8U, v_lo));
  ASSERT_TRUE(bus.ReadPhys(kPaHighData + 8ULL, 8U, v_hi));
  EXPECT_EQ(v_lo, 0x1234ULL);
  EXPECT_EQ(v_hi, 0x5678ULL);

  // MMIO atomic fallback under `mmio_amo_mutex`.
  ScratchMmioDevice mmio;
  constexpr Addr kMmioPa = 0x0000'FEE0'1000ULL;
  constexpr Addr kVaMmio = 0xFFFF'8001'0000'4000ULL;
  ASSERT_TRUE(bus.RegisterMmio(kMmioPa, 4096U, &mmio).IsOk());
  WriteEntry(bus, kHighPt, kVaMmio, 12U, kMmioPa | kPteP | kPteW);
  mmu.FlushPagedTlb();
  ASSERT_TRUE(bus.WritePhys(kMmioPa, 4U, 20U));
  ASSERT_TRUE(mmu.AtomicRmw(cpu, sysregs, kVaMmio, 4U, X86AtomicOp::ADD, 22U, false, old_val,
                            new_val, &amo_mu));
  EXPECT_EQ(old_val, 20U);
  EXPECT_EQ(new_val, 42U);
  uint64_t mmio_readback = 0U;
  ASSERT_TRUE(bus.ReadPhys(kMmioPa, 4U, mmio_readback));
  EXPECT_EQ(mmio_readback, 42U);
}

TEST(X86MmuTest, CrossPageStoreAtomicityAndFetchBoundary) {
  AddressSpace bus(kLowDramBase, kLowDramSize);
  ASSERT_TRUE(bus.AddDramSegment(kHighDramBase, kHighDramSize).IsOk());
  SoftTlb tlb;
  X86Mmu mmu(bus, tlb);
  X86SysRegBank sysregs(0U);
  CpuState cpu{};
  std::mutex amo_mu;

  sysregs.ResetToLongMode(cpu, 0x1000ULL, kPml4Pa, kGdtPa);
  mmu.SyncActiveTlb(cpu, sysregs);

  constexpr Addr kVaPage0 = 0x0000'0000'0001'0000ULL;
  constexpr Addr kPaPage0 = 0x0000'0000'0001'0000ULL;
  constexpr Addr kVaPage1 = 0x0000'0000'0001'1000ULL;
  constexpr Addr kPaPage1 = kHighDramBase + 0x1000ULL;

  WriteEntry(bus, kPml4Pa, kVaPage0, 39U, kPdptPa | kPteP | kPteW);
  WriteEntry(bus, kPdptPa, kVaPage0, 30U, kPdPa | kPteP | kPteW);
  WriteEntry(bus, kPdPa, kVaPage0, 21U, kPtPa | kPteP | kPteW);
  WriteEntry(bus, kPtPa, kVaPage0, 12U, kPaPage0 | kPteP | kPteW);
  // kVaPage1 initially unmapped.

  ASSERT_TRUE(bus.WritePhys(kPaPage0 + 0xFFCU, 4U, 0xDEAD'BEEFU));

  // 1. Cross-page 8-byte store into unmapped page1 faults with CR2=page1, leaves page0 untouched.
  EXPECT_FALSE(mmu.Store(cpu, sysregs, kVaPage0 + 0xFFCU, MemWidth::U64, 0x1122'3344'5566'7788ULL));
  EXPECT_TRUE(cpu.trap_pending);
  EXPECT_EQ(prism::UnpackX86TrapVector(cpu.pending_trap.code),
            static_cast<uint8_t>(X86Exception::PF));
  EXPECT_EQ(prism::UnpackX86TrapErrorCode(cpu.pending_trap.code), kPfW);
  EXPECT_EQ(cpu.pending_trap.tval, kVaPage1);
  cpu.trap_pending = false;
  uint64_t check = 0ULL;
  ASSERT_TRUE(bus.ReadPhys(kPaPage0 + 0xFFCU, 4U, check));
  EXPECT_EQ(check, 0xDEAD'BEEFU);

  // 2. Cross-page 8-byte store into read-only page1 faults with P=1|W=1, leaves page0 untouched.
  WriteEntry(bus, kPtPa, kVaPage1, 12U, kPaPage1 | kPteP);
  mmu.FlushPagedTlb();
  EXPECT_FALSE(mmu.Store(cpu, sysregs, kVaPage0 + 0xFFCU, MemWidth::U64, 0xAABB'CCDD'EEFF'0011ULL));
  EXPECT_TRUE(cpu.trap_pending);
  EXPECT_EQ(prism::UnpackX86TrapVector(cpu.pending_trap.code),
            static_cast<uint8_t>(X86Exception::PF));
  EXPECT_EQ(prism::UnpackX86TrapErrorCode(cpu.pending_trap.code), kPfP | kPfW);
  EXPECT_EQ(cpu.pending_trap.tval, kVaPage1);
  cpu.trap_pending = false;
  ASSERT_TRUE(bus.ReadPhys(kPaPage0 + 0xFFCU, 4U, check));
  EXPECT_EQ(check, 0xDEAD'BEEFU);

  // 3. `FetchBytes` at page0 + 0xFFD with unmapped page1 returns 3 bytes and no fault.
  WriteEntry(bus, kPtPa, kVaPage1, 12U, 0ULL);
  mmu.FlushPagedTlb();
  ASSERT_TRUE(bus.WritePhys(kPaPage0 + 0xFFDU, 1U, 0x90U));
  ASSERT_TRUE(bus.WritePhys(kPaPage0 + 0xFFEU, 1U, 0xC3U));
  ASSERT_TRUE(bus.WritePhys(kPaPage0 + 0xFFFU, 1U, 0xCCU));

  std::array<uint8_t, 15> insn_buf{};
  size_t fetched = 0U;
  TrapCause fault{};
  ASSERT_TRUE(mmu.FetchBytes(cpu, sysregs, kVaPage0 + 0xFFDU, insn_buf.data(), insn_buf.size(),
                             fetched, fault));
  EXPECT_EQ(fetched, 3U);
  EXPECT_EQ(insn_buf[0], 0x90U);
  EXPECT_EQ(insn_buf[1], 0xC3U);
  EXPECT_EQ(insn_buf[2], 0xCCU);

  // 4. `FetchBytes` starting directly on unmapped page1 returns false with `#PF(I=1)`.
  EXPECT_FALSE(
      mmu.FetchBytes(cpu, sysregs, kVaPage1, insn_buf.data(), insn_buf.size(), fetched, fault));
  EXPECT_EQ(fetched, 0U);
  EXPECT_EQ(prism::UnpackX86TrapVector(fault.code), static_cast<uint8_t>(X86Exception::PF));
  EXPECT_EQ(prism::UnpackX86TrapErrorCode(fault.code), kPfI);
  EXPECT_EQ(fault.tval, kVaPage1);

  // 5. Cross-page store/load/atomic across low DRAM page0 and high DRAM page1 succeeds.
  WriteEntry(bus, kPtPa, kVaPage1, 12U, kPaPage1 | kPteP | kPteW);
  mmu.FlushPagedTlb();
  ASSERT_TRUE(mmu.Store(cpu, sysregs, kVaPage0 + 0xFFCU, MemWidth::U64, 0x0102'0304'0506'0708ULL));
  uint64_t loaded = 0ULL;
  ASSERT_TRUE(mmu.Load(cpu, sysregs, kVaPage0 + 0xFFCU, MemWidth::U64, loaded));
  EXPECT_EQ(loaded, 0x0102'0304'0506'0708ULL);

  uint64_t old_val = 0ULL;
  uint64_t new_val = 0ULL;
  ASSERT_TRUE(mmu.AtomicRmw(cpu, sysregs, kVaPage0 + 0xFFCU, 8U, X86AtomicOp::ADD, 1ULL, false,
                            old_val, new_val, &amo_mu));
  EXPECT_EQ(old_val, 0x0102'0304'0506'0708ULL);
  EXPECT_EQ(new_val, 0x0102'0304'0506'0709ULL);

  // 6. 5-page `StoreBytes` where page 4 is read-only leaves pages 0..3 untouched.
  for (uint64_t i = 0U; i < 4U; ++i) {
    WriteEntry(bus, kPtPa, kVaPage0 + (i * 0x1000ULL), 12U,
               (kPaPage0 + (i * 0x1000ULL)) | kPteP | kPteW);
    ASSERT_TRUE(bus.WritePhys(kPaPage0 + (i * 0x1000ULL), 1U, 0x5AU));
  }
  WriteEntry(bus, kPtPa, kVaPage0 + 0x4000ULL, 12U, (kPaPage0 + 0x4000ULL) | kPteP);
  mmu.FlushPagedTlb();
  std::vector<uint8_t> big(5U * 4096U, 0xA5U);
  EXPECT_FALSE(mmu.StoreBytes(cpu, sysregs, kVaPage0, big.data(), big.size()));
  EXPECT_TRUE(cpu.trap_pending);
  EXPECT_EQ(cpu.pending_trap.tval, kVaPage0 + 0x4000ULL);
  EXPECT_EQ(prism::UnpackX86TrapErrorCode(cpu.pending_trap.code), kPfP | kPfW);
  cpu.trap_pending = false;
  for (uint64_t i = 0U; i < 4U; ++i) {
    uint64_t byte = 0ULL;
    ASSERT_TRUE(bus.ReadPhys(kPaPage0 + (i * 0x1000ULL), 1U, byte));
    EXPECT_EQ(byte, 0x5AU);
  }
}

TEST(X86MmuTest, CanonicalChecksSmapBankSwitchInvlpgAndDebug) {
  AddressSpace bus(kLowDramBase, kLowDramSize);
  SoftTlb tlb;
  X86Mmu mmu(bus, tlb);
  X86SysRegBank sysregs(0U);
  CpuState cpu{};

  // Bare mode (`CR0.PG = 0`) selects MACHINE bank and identity-maps DRAM.
  mmu.SyncActiveTlb(cpu, sysregs);
  EXPECT_EQ(tlb.ActiveBank(), TlbBank::MACHINE);
  ASSERT_TRUE(bus.WritePhys(0x12000ULL, 8U, 0xCAFE'BABEULL));
  uint64_t val = 0ULL;
  ASSERT_TRUE(mmu.Load(cpu, sysregs, 0x12000ULL, MemWidth::U64, val));
  EXPECT_EQ(val, 0xCAFE'BABEULL);
  // Bare mode enforces 40-bit physical bound.
  EXPECT_FALSE(mmu.Load(cpu, sysregs, uint64_t{1} << 40, MemWidth::U64, val));
  EXPECT_TRUE(cpu.trap_pending);
  EXPECT_EQ(prism::UnpackX86TrapVector(cpu.pending_trap.code),
            static_cast<uint8_t>(X86Exception::GP));
  cpu.trap_pending = false;

  // Enable long mode + PGE + SMAP.
  sysregs.ResetToLongMode(cpu, 0x1000ULL, kPml4Pa, kGdtPa);
  EXPECT_TRUE(sysregs.WriteCr4(sysregs.Cr4() | prism::kX86Cr4Pge | prism::kX86Cr4Smap).ok);
  mmu.SyncActiveTlb(cpu, sysregs);
  EXPECT_EQ(tlb.ActiveBank(), TlbBank::SUPERVISOR);

  // 1. Canonical checks raise `#GP(0)` (`is_ss_seg = false`) and `#SS(0)` (`is_ss_seg = true`).
  constexpr Addr kNonCanon = 0x0000'8000'0000'0000ULL;
  EXPECT_FALSE(mmu.Load(cpu, sysregs, kNonCanon, MemWidth::U64, val, /*is_ss_seg=*/false));
  EXPECT_TRUE(cpu.trap_pending);
  EXPECT_EQ(prism::UnpackX86TrapVector(cpu.pending_trap.code),
            static_cast<uint8_t>(X86Exception::GP));
  EXPECT_EQ(prism::UnpackX86TrapErrorCode(cpu.pending_trap.code), 0U);
  cpu.trap_pending = false;

  EXPECT_FALSE(mmu.Store(cpu, sysregs, kNonCanon, MemWidth::U64, 1ULL, /*is_ss_seg=*/true));
  EXPECT_TRUE(cpu.trap_pending);
  EXPECT_EQ(prism::UnpackX86TrapVector(cpu.pending_trap.code),
            static_cast<uint8_t>(X86Exception::SS));
  EXPECT_EQ(prism::UnpackX86TrapErrorCode(cpu.pending_trap.code), 0U);
  cpu.trap_pending = false;

  // 2. Map a user page (U=1), a 4K non-global page, and a 2M global kernel block.
  constexpr uint64_t kKernPdpt = 0x0000'6000ULL;
  constexpr uint64_t kKernPd = 0x0000'7000ULL;
  constexpr Addr kVaUser = 0x0000'0000'0002'0000ULL;
  constexpr Addr kPaUser = 0x0000'0000'0002'0000ULL;
  constexpr Addr kVa4kNg = 0x0000'0000'0002'1000ULL;
  constexpr Addr kPa4kNg = 0x0000'0000'0002'1000ULL;
  constexpr Addr kVa2mBlock = 0xFFFF'8000'0020'0000ULL;
  constexpr Addr kPa2mBlock = 0x0000'0000'0000'0000ULL;

  WriteEntry(bus, kPml4Pa, kVaUser, 39U, kPdptPa | kPteP | kPteW | kPteU);
  WriteEntry(bus, kPdptPa, kVaUser, 30U, kPdPa | kPteP | kPteW | kPteU);
  WriteEntry(bus, kPdPa, kVaUser, 21U, kPtPa | kPteP | kPteW | kPteU);
  WriteEntry(bus, kPtPa, kVaUser, 12U, kPaUser | kPteP | kPteW | kPteU);
  WriteEntry(bus, kPtPa, kVa4kNg, 12U, kPa4kNg | kPteP | kPteW);

  WriteEntry(bus, kPml4Pa, kVa2mBlock, 39U, kKernPdpt | kPteP | kPteW);
  WriteEntry(bus, kKernPdpt, kVa2mBlock, 30U, kKernPd | kPteP | kPteW);
  WriteEntry(bus, kKernPd, kVa2mBlock, 21U, kPa2mBlock | kPteP | kPteW | kPtePs | kPteG);

  ASSERT_TRUE(bus.WritePhys(kPaUser, 8U, 0x1234'5678ULL));
  ASSERT_TRUE(bus.WritePhys(kPa4kNg, 8U, 0xABCD'EF01ULL));

  // Fetching user page under SMAP=1, AC=0, SMEP=0 installs `exec_tag` without `read_tag`.
  const X86FetchTranslation ufetch = mmu.TranslateFetch(cpu, sysregs, kVaUser);
  ASSERT_TRUE(ufetch.ok);
  EXPECT_EQ(tlb.EntryFor(TlbBank::SUPERVISOR, kVaUser).exec_tag, kVaUser);
  EXPECT_EQ(tlb.EntryFor(TlbBank::SUPERVISOR, kVaUser).read_tag, prism::kInvalidTlbTag);
  EXPECT_FALSE(mmu.Load(cpu, sysregs, kVaUser, MemWidth::U64, val));
  EXPECT_EQ(prism::UnpackX86TrapErrorCode(cpu.pending_trap.code), kPfP);
  cpu.trap_pending = false;

  // Toggle RFLAGS.AC=1 -> switches to SUPERVISOR_SUM in O(1) without flushing SUPERVISOR entries.
  prism::X86Rflags(cpu) |= prism::kX86RflagsAc;
  mmu.SyncActiveTlb(cpu, sysregs);
  EXPECT_EQ(tlb.ActiveBank(), TlbBank::SUPERVISOR_SUM);
  ASSERT_TRUE(mmu.Load(cpu, sysregs, kVaUser, MemWidth::U64, val));
  EXPECT_EQ(val, 0x1234'5678ULL);
  EXPECT_EQ(tlb.EntryFor(TlbBank::SUPERVISOR_SUM, kVaUser).read_tag, kVaUser);
  EXPECT_EQ(tlb.EntryFor(TlbBank::SUPERVISOR, kVaUser).exec_tag, kVaUser);

  // CPL=3 selects USER bank.
  sysregs.SetCpl(3U);
  mmu.SyncActiveTlb(cpu, sysregs);
  EXPECT_EQ(tlb.ActiveBank(), TlbBank::USER);
  ASSERT_TRUE(mmu.Load(cpu, sysregs, kVaUser, MemWidth::U64, val));
  EXPECT_EQ(val, 0x1234'5678ULL);
  sysregs.SetCpl(0U);
  prism::X86Rflags(cpu) &= ~prism::kX86RflagsAc;
  mmu.SyncActiveTlb(cpu, sysregs);

  // Populate 4K non-global entry and 2M global kernel block entry.
  ASSERT_TRUE(mmu.Load(cpu, sysregs, kVa4kNg, MemWidth::U64, val));
  ASSERT_TRUE(mmu.Load(cpu, sysregs, kVa2mBlock + 0x12000ULL, MemWidth::U64, val));
  EXPECT_EQ(tlb.EntryFor(TlbBank::SUPERVISOR, kVa4kNg).read_tag, kVa4kNg);
  EXPECT_EQ(tlb.EntryFor(TlbBank::SUPERVISOR, kVa2mBlock + 0x12000ULL).read_tag,
            kVa2mBlock + 0x12000ULL);

  // `Invlpg` on unrelated 4K page preserves the cached 2M kernel block entry.
  mmu.Invlpg(kVa4kNg);
  EXPECT_EQ(tlb.EntryFor(TlbBank::SUPERVISOR, kVa4kNg).read_tag, prism::kInvalidTlbTag);
  EXPECT_EQ(tlb.EntryFor(TlbBank::SUPERVISOR, kVa2mBlock + 0x12000ULL).read_tag,
            kVa2mBlock + 0x12000ULL);

  // `FlushNonGlobalTlb` preserves G=1 2M block while clearing G=0 user entry.
  mmu.FlushNonGlobalTlb();
  EXPECT_EQ(tlb.EntryFor(TlbBank::SUPERVISOR_SUM, kVaUser).read_tag, prism::kInvalidTlbTag);
  EXPECT_EQ(tlb.EntryFor(TlbBank::SUPERVISOR, kVa2mBlock + 0x12000ULL).read_tag,
            kVa2mBlock + 0x12000ULL);

  // `Invlpg` inside the 2M block clears the block entry.
  mmu.Invlpg(kVa2mBlock + 0x5000ULL);
  EXPECT_EQ(tlb.EntryFor(TlbBank::SUPERVISOR, kVa2mBlock + 0x12000ULL).read_tag,
            prism::kInvalidTlbTag);

  // `DebugRead` / `DebugWrite` are side-effect-free on A/D bits and trap state.
  constexpr Addr kVaDbg = 0x0000'0000'0002'2000ULL;
  constexpr Addr kPaDbg = 0x0000'0000'0002'2000ULL;
  WriteEntry(bus, kPtPa, kVaDbg, 12U, kPaDbg | kPteP);
  const std::array<uint8_t, 4> dbg_in{0xDE, 0xAD, 0xBE, 0xEF};
  std::array<uint8_t, 4> dbg_out{};
  ASSERT_TRUE(mmu.DebugWrite(cpu, sysregs, kVaDbg, dbg_in.data(), dbg_in.size()));
  ASSERT_TRUE(mmu.DebugRead(cpu, sysregs, kVaDbg, dbg_out.data(), dbg_out.size()));
  EXPECT_EQ(dbg_out, dbg_in);
  EXPECT_EQ(ReadEntry(bus, kPtPa, kVaDbg, 12U) & (kPteA | kPteD), 0ULL);
  EXPECT_FALSE(cpu.trap_pending);
}

// Simulates a paging-structure table where another vCPU clears `P` between the
// initial walk read and the atomic `A`/`D` read-modify-write.
class FlappingPteDevice final : public Device {
 public:
  explicit FlappingPteDevice(uint64_t live_entry) : live_entry_(live_entry) {}

  uint64_t Read(uint64_t /*offset*/, uint8_t /*size*/) override {
    return ((reads_++ % 2U) == 0U) ? live_entry_ : 0ULL;
  }

  void Write(uint64_t /*offset*/, uint8_t /*size*/, uint64_t /*value*/) override { ++writes_; }

  uint64_t Peek(uint64_t /*offset*/, uint8_t /*size*/) override { return live_entry_; }

  uint32_t reads() const noexcept { return reads_; }
  uint32_t writes() const noexcept { return writes_; }

 private:
  uint64_t live_entry_ = 0ULL;
  uint32_t reads_ = 0U;
  uint32_t writes_ = 0U;
};

TEST(X86WalkerTest, FailsOrRetriesWhenSetPteAdBitsFails) {
  AddressSpace bus(kLowDramBase, kLowDramSize);
  X86SysRegBank sysregs(0U);
  CpuState cpu{};
  sysregs.ResetToLongMode(cpu, 0x1000ULL, kPml4Pa, kGdtPa);

  constexpr Addr kVa = 0x0000'0000'0000'7000ULL;
  constexpr Addr kMmioPtPa = 0x0000'FEE1'0000ULL;
  FlappingPteDevice flap_pt(0x0002'0000ULL | kPteP | kPteW);
  ASSERT_TRUE(bus.RegisterMmio(kMmioPtPa, 4096U, &flap_pt).IsOk());

  WriteEntry(bus, kPml4Pa, kVa, 39U, kPdptPa | kPteP | kPteW);
  WriteEntry(bus, kPdptPa, kVa, 30U, kPdPa | kPteP | kPteW);
  WriteEntry(bus, kPdPa, kVa, 21U, kMmioPtPa | kPteP | kPteW);

  // Each attempt reads `P=1, A=0` during walk and `P=0` during `SetPteAdBits`.
  // After bounded retries, the walk must fail with not-present `#PF` instead of
  // ignoring the `SetPteAdBits` failure.
  const X86WalkResult res = prism::WalkX86PageTable(bus, sysregs, prism::X86Rflags(cpu), kVa,
                                                    X86AccessType::WRITE, /*update_ad=*/true);
  EXPECT_FALSE(res.ok);
  EXPECT_EQ(res.pf_error_code, kPfW);
  EXPECT_EQ(flap_pt.reads(), 8U);  // 4 attempts x (walk read + SetPteAdBits read).
  EXPECT_EQ(flap_pt.writes(), 0U);
}

TEST(X86MmuTest, CrossPageCanonicalPrecedesPage0PageFault) {
  AddressSpace bus(kLowDramBase, kLowDramSize);
  SoftTlb tlb;
  X86Mmu mmu(bus, tlb);
  X86SysRegBank sysregs(0U);
  CpuState cpu{};
  std::mutex amo_mu;

  sysregs.ResetToLongMode(cpu, 0x1000ULL, kPml4Pa, kGdtPa);
  mmu.SyncActiveTlb(cpu, sysregs);

  // Page 0 (`0x0000'7FFF'FFFF'F000`) is unmapped, while bytes +4..+7 enter the
  // non-canonical hole (`0x0000'8000'0000'0000..`). Canonical `#GP`/`#SS` must
  // win over page-0 `#PF`.
  constexpr Addr kStraddleNonCanon = 0x0000'7FFF'FFFF'FFFCULL;
  uint64_t val = 0ULL;
  uint64_t old_val = 0ULL;
  uint64_t new_val = 0ULL;
  bool matched = false;
  std::array<uint8_t, 8> buf{};

  auto expect_canon_fault = [&](bool is_ss) {
    ASSERT_TRUE(cpu.trap_pending);
    EXPECT_EQ(prism::UnpackX86TrapVector(cpu.pending_trap.code),
              static_cast<uint8_t>(is_ss ? X86Exception::SS : X86Exception::GP));
    EXPECT_EQ(prism::UnpackX86TrapErrorCode(cpu.pending_trap.code), 0U);
    cpu.trap_pending = false;
  };

  EXPECT_FALSE(mmu.Load(cpu, sysregs, kStraddleNonCanon, MemWidth::U64, val, false));
  expect_canon_fault(false);
  EXPECT_FALSE(mmu.Store(cpu, sysregs, kStraddleNonCanon, MemWidth::U64, 1ULL, true));
  expect_canon_fault(true);
  EXPECT_FALSE(mmu.LoadBytes(cpu, sysregs, kStraddleNonCanon, buf.data(), buf.size(), false));
  expect_canon_fault(false);
  EXPECT_FALSE(mmu.StoreBytes(cpu, sysregs, kStraddleNonCanon, buf.data(), buf.size(), true));
  expect_canon_fault(true);
  EXPECT_FALSE(mmu.AtomicRmw(cpu, sysregs, kStraddleNonCanon, 8U, X86AtomicOp::ADD, 1ULL, false,
                             old_val, new_val, &amo_mu, false));
  expect_canon_fault(false);
  EXPECT_FALSE(mmu.AtomicCmpxchg(cpu, sysregs, kStraddleNonCanon, 8U, 0ULL, 1ULL, old_val, matched,
                                 &amo_mu, true));
  expect_canon_fault(true);
}

TEST(X86MmuTest, WatchpointBoundsDoNotWrapAtUint64Max) {
  AddressSpace bus(kLowDramBase, kLowDramSize);
  SoftTlb tlb;
  X86Mmu mmu(bus, tlb);
  X86SysRegBank sysregs(0U);
  CpuState cpu{};

  // Map the top 4 KiB canonical page `[UINT64_MAX - 0xFFF, UINT64_MAX]` so
  // `#PF`-over-watchpoint validation succeeds on `[UINT64_MAX - 7, UINT64_MAX]`
  // while leaving the page immediately below it unmapped.
  constexpr Addr kMax = std::numeric_limits<Addr>::max();
  constexpr Addr kTopPageVa = kMax & ~0xFFFULL;
  constexpr Addr kTopPagePa = 0x0001'0000ULL;
  WriteEntry(bus, kPml4Pa, kTopPageVa, 39U, kPdptPa | kPteP | kPteW);
  WriteEntry(bus, kPdptPa, kTopPageVa, 30U, kPdPa | kPteP | kPteW);
  WriteEntry(bus, kPdPa, kTopPageVa, 21U, kPtPa | kPteP | kPteW);
  WriteEntry(bus, kPtPa, kTopPageVa, 12U, kTopPagePa | kPteP | kPteW);

  sysregs.ResetToLongMode(cpu, 0x1000ULL, kPml4Pa, kGdtPa);
  mmu.SyncActiveTlb(cpu, sysregs);

  const std::vector<Watchpoint> wps{
      Watchpoint{kMax, 1U, WatchpointType::WRITE},
      Watchpoint{kMax - 7ULL, 8U, WatchpointType::READ},
      Watchpoint{kMax - 15ULL, 0U, WatchpointType::ACCESS},
      Watchpoint{kTopPageVa - 8ULL, 8U, WatchpointType::WRITE},
  };
  mmu.SetWatchpoints(&wps);

  WatchpointHit hit{};
  uint64_t val = 0ULL;

  // 8-byte store spanning `[UINT64_MAX - 7, UINT64_MAX]` must hit `UINT64_MAX`.
  EXPECT_FALSE(mmu.Store(cpu, sysregs, kMax - 7ULL, MemWidth::U64, 0x42ULL, false, &hit));
  EXPECT_TRUE(cpu.debug_exit_pending);
  EXPECT_EQ(hit.addr, kMax);
  EXPECT_EQ(hit.type, WatchpointType::WRITE);
  cpu.debug_exit_pending = false;
  hit = WatchpointHit{};

  // 1-byte store directly at `UINT64_MAX` must hit.
  EXPECT_FALSE(mmu.Store(cpu, sysregs, kMax, MemWidth::U8, 0x99ULL, false, &hit));
  EXPECT_TRUE(cpu.debug_exit_pending);
  EXPECT_EQ(hit.addr, kMax);
  cpu.debug_exit_pending = false;
  hit = WatchpointHit{};

  // 1-byte read at `UINT64_MAX` must hit `[UINT64_MAX - 7, UINT64_MAX]` at the
  // first overlapped byte (`max(vaddr, wp.addr) == UINT64_MAX`).
  EXPECT_FALSE(mmu.Load(cpu, sysregs, kMax, MemWidth::U8, val, false, &hit));
  EXPECT_TRUE(cpu.debug_exit_pending);
  EXPECT_EQ(hit.addr, kMax);
  EXPECT_EQ(hit.type, WatchpointType::READ);
  cpu.debug_exit_pending = false;

  // 1-byte read at `UINT64_MAX - 8` misses the watchpoint ranges and loads cleanly.
  EXPECT_TRUE(mmu.Load(cpu, sysregs, kMax - 8ULL, MemWidth::U8, val, false, &hit));
  EXPECT_FALSE(cpu.debug_exit_pending);
  EXPECT_FALSE(cpu.trap_pending);

  // Watched store to the unmapped page below `kTopPageVa` must raise `#PF`
  // rather than a watchpoint stop (Intel SDM Vol. 3B §17.3.1.4).
  EXPECT_FALSE(mmu.Store(cpu, sysregs, kTopPageVa - 8ULL, MemWidth::U64, 0x11ULL, false, &hit));
  EXPECT_FALSE(cpu.debug_exit_pending);
  EXPECT_TRUE(cpu.trap_pending);
  cpu.trap_pending = false;
}

TEST(X86MmuTest, WatchpointReportsFirstOverlappedAddressAndMatchesRmwReads) {
  AddressSpace bus(kLowDramBase, kLowDramSize);
  SoftTlb tlb;
  X86Mmu mmu(bus, tlb);
  X86SysRegBank sysregs(0U);
  CpuState cpu{};
  std::mutex amo_mu;

  constexpr Addr kVa = 0x0000'0000'0000'2000ULL;
  constexpr Addr kPa = 0x0000'0000'0001'0000ULL;
  WriteEntry(bus, kPml4Pa, kVa, 39U, kPdptPa | kPteP | kPteW);
  WriteEntry(bus, kPdptPa, kVa, 30U, kPdPa | kPteP | kPteW);
  WriteEntry(bus, kPdPa, kVa, 21U, kPtPa | kPteP | kPteW);
  WriteEntry(bus, kPtPa, kVa, 12U, kPa | kPteP | kPteW);

  sysregs.ResetToLongMode(cpu, 0x1000ULL, kPml4Pa, kGdtPa);
  mmu.SyncActiveTlb(cpu, sysregs);

  constexpr uint64_t kInitLo = 0x1122'3344'5566'7788ULL;
  constexpr uint64_t kInitHi = 0x99AA'BBCC'DDEE'FF00ULL;
  ASSERT_TRUE(bus.WritePhys(kPa + 0x10ULL, 8U, kInitLo));
  ASSERT_TRUE(bus.WritePhys(kPa + 0x18ULL, 8U, kInitHi));

  const std::vector<Watchpoint> wps{
      Watchpoint{kVa + 0x10ULL, 8U, WatchpointType::READ},
      Watchpoint{kVa + 0x24ULL, 4U, WatchpointType::WRITE},
  };
  mmu.SetWatchpoints(&wps);

  WatchpointHit hit{};
  uint64_t val = 0ULL;

  // Case A (`vaddr > wp.addr`): 1-byte load at `va + 0x14` reports `max(va + 0x14, va + 0x10)`.
  EXPECT_FALSE(mmu.Load(cpu, sysregs, kVa + 0x14ULL, MemWidth::U8, val, false, &hit));
  EXPECT_TRUE(cpu.debug_exit_pending);
  EXPECT_FALSE(cpu.trap_pending);
  EXPECT_EQ(hit.addr, kVa + 0x14ULL);
  EXPECT_EQ(hit.type, WatchpointType::READ);
  cpu.debug_exit_pending = false;
  hit = WatchpointHit{};

  // Case B (`vaddr < wp.addr`): 8-byte store at `va + 0x20` reports `max(va + 0x20, va + 0x24)`.
  EXPECT_FALSE(mmu.Store(cpu, sysregs, kVa + 0x20ULL, MemWidth::U64, 0xCAFE'BABEULL, false, &hit));
  EXPECT_TRUE(cpu.debug_exit_pending);
  EXPECT_FALSE(cpu.trap_pending);
  EXPECT_EQ(hit.addr, kVa + 0x24ULL);
  EXPECT_EQ(hit.type, WatchpointType::WRITE);
  cpu.debug_exit_pending = false;
  hit = WatchpointHit{};

  // Case C (RMW `Z3` read watchpoint): `AtomicRmw`, `AtomicCmpxchg`, and `AtomicCmpxchg16b`
  // perform both read and write accesses, so targeting `va + 0x10` must trigger the
  // `WatchpointType::READ` watchpoint before mutating guest memory.
  uint64_t old_val = 0ULL;
  uint64_t new_val = 0ULL;
  EXPECT_FALSE(mmu.AtomicRmw(cpu, sysregs, kVa + 0x10ULL, 8U, X86AtomicOp::ADD, 1ULL, false,
                             old_val, new_val, &amo_mu, false, &hit));
  EXPECT_TRUE(cpu.debug_exit_pending);
  EXPECT_FALSE(cpu.trap_pending);
  EXPECT_EQ(hit.type, WatchpointType::READ);
  EXPECT_EQ(hit.addr, kVa + 0x10ULL);
  cpu.debug_exit_pending = false;
  hit = WatchpointHit{};

  uint64_t mem_lo = 0ULL;
  uint64_t mem_hi = 0ULL;
  ASSERT_TRUE(bus.PeekPhys(kPa + 0x10ULL, 8U, mem_lo));
  ASSERT_TRUE(bus.PeekPhys(kPa + 0x18ULL, 8U, mem_hi));
  EXPECT_EQ(mem_lo, kInitLo);
  EXPECT_EQ(mem_hi, kInitHi);

  bool matched = false;
  EXPECT_FALSE(mmu.AtomicCmpxchg(cpu, sysregs, kVa + 0x10ULL, 8U, kInitLo, 0xDEAD'BEEFULL, old_val,
                                 matched, &amo_mu, false, &hit));
  EXPECT_TRUE(cpu.debug_exit_pending);
  EXPECT_FALSE(cpu.trap_pending);
  EXPECT_EQ(hit.type, WatchpointType::READ);
  EXPECT_EQ(hit.addr, kVa + 0x10ULL);
  cpu.debug_exit_pending = false;
  hit = WatchpointHit{};

  ASSERT_TRUE(bus.PeekPhys(kPa + 0x10ULL, 8U, mem_lo));
  EXPECT_EQ(mem_lo, kInitLo);

  uint64_t old_lo = 0ULL;
  uint64_t old_hi = 0ULL;
  EXPECT_FALSE(mmu.AtomicCmpxchg16b(cpu, sysregs, kVa + 0x10ULL, kInitLo, kInitHi, 0xAAAAULL,
                                    0xBBBBULL, old_lo, old_hi, matched, &amo_mu, false, &hit));
  EXPECT_TRUE(cpu.debug_exit_pending);
  EXPECT_FALSE(cpu.trap_pending);
  EXPECT_EQ(hit.type, WatchpointType::READ);
  EXPECT_EQ(hit.addr, kVa + 0x10ULL);
  cpu.debug_exit_pending = false;

  ASSERT_TRUE(bus.PeekPhys(kPa + 0x10ULL, 8U, mem_lo));
  ASSERT_TRUE(bus.PeekPhys(kPa + 0x18ULL, 8U, mem_hi));
  EXPECT_EQ(mem_lo, kInitLo);
  EXPECT_EQ(mem_hi, kInitHi);
}

TEST(X86MmuTest, UnalignedAtomicsAndCmpxchg16bReleaseMutexBeforeSmcCallback) {
  AddressSpace bus(kLowDramBase, kLowDramSize);
  ASSERT_TRUE(bus.AddDramSegment(kHighDramBase, kHighDramSize).IsOk());
  SoftTlb tlb;
  std::mutex amo_mu;
  std::vector<uint64_t> smc_hits;
  bool mutex_was_free = true;
  X86Mmu mmu(bus, tlb, [&](uint64_t pa) {
    // Must be able to acquire `amo_mu` inside the SMC callback without deadlocking.
    const bool acquired = amo_mu.try_lock();
    mutex_was_free = mutex_was_free && acquired;
    if (acquired) {
      amo_mu.unlock();
    }
    smc_hits.push_back(pa);
  });
  X86SysRegBank sysregs(0U);
  CpuState cpu{};

  sysregs.ResetToLongMode(cpu, 0x1000ULL, kPml4Pa, kGdtPa);
  mmu.SyncActiveTlb(cpu, sysregs);

  constexpr Addr kVa0 = 0x0000'0000'0001'0000ULL;
  constexpr Addr kPa0 = 0x0000'0000'0001'0000ULL;
  constexpr Addr kVa1 = 0x0000'0000'0001'1000ULL;
  constexpr Addr kPa1 = kHighDramBase + 0x1000ULL;
  WriteEntry(bus, kPml4Pa, kVa0, 39U, kPdptPa | kPteP | kPteW);
  WriteEntry(bus, kPdptPa, kVa0, 30U, kPdPa | kPteP | kPteW);
  WriteEntry(bus, kPdPa, kVa0, 21U, kPtPa | kPteP | kPteW);
  WriteEntry(bus, kPtPa, kVa0, 12U, kPa0 | kPteP | kPteW);
  WriteEntry(bus, kPtPa, kVa1, 12U, kPa1 | kPteP | kPteW);

  ASSERT_TRUE(bus.MarkCodePage(kPa0, 0U));
  ASSERT_TRUE(bus.MarkCodePage(kPa1, 0U));

  // 1. Cross-page unaligned `AtomicRmw` updates DRAM atomically and unlocks `amo_mu` before SMC.
  constexpr Addr kSplitVa = kVa0 + 0xFFCU;
  ASSERT_TRUE(mmu.Store(cpu, sysregs, kSplitVa, MemWidth::U64, 0x0000'0001'FFFF'FFFFULL));
  smc_hits.clear();
  uint64_t old_val = 0ULL;
  uint64_t new_val = 0ULL;
  ASSERT_TRUE(mmu.AtomicRmw(cpu, sysregs, kSplitVa, 8U, X86AtomicOp::ADD, 2ULL, false, old_val,
                            new_val, &amo_mu));
  EXPECT_EQ(old_val, 0x0000'0001'FFFF'FFFFULL);
  EXPECT_EQ(new_val, 0x0000'0002'0000'0001ULL);
  EXPECT_TRUE(mutex_was_free);
  ASSERT_EQ(smc_hits.size(), 2U);
  EXPECT_EQ(smc_hits[0], kPa0 + 0xFFCU);
  EXPECT_EQ(smc_hits[1], kPa1);

  // 2. Cross-page unaligned `AtomicCmpxchg`: mismatch leaves memory & SMC untouched; match unlocks.
  smc_hits.clear();
  bool matched = false;
  ASSERT_TRUE(mmu.AtomicCmpxchg(cpu, sysregs, kSplitVa, 8U, 0xDEADULL, 0xBEEFULL, old_val, matched,
                                &amo_mu));
  EXPECT_FALSE(matched);
  EXPECT_EQ(old_val, 0x0000'0002'0000'0001ULL);
  EXPECT_TRUE(smc_hits.empty());

  ASSERT_TRUE(mmu.AtomicCmpxchg(cpu, sysregs, kSplitVa, 8U, 0x0000'0002'0000'0001ULL,
                                0x1122'3344'5566'7788ULL, old_val, matched, &amo_mu));
  EXPECT_TRUE(matched);
  EXPECT_TRUE(mutex_was_free);
  ASSERT_EQ(smc_hits.size(), 2U);
  EXPECT_EQ(smc_hits[0], kPa0 + 0xFFCU);
  EXPECT_EQ(smc_hits[1], kPa1);

  // 3. `AtomicCmpxchg16b` mismatch & match on high DRAM with unlocked SMC callback.
  constexpr Addr kCas16Va = kVa1 + 0x10ULL;
  constexpr Addr kCas16Pa = kPa1 + 0x10ULL;
  ASSERT_TRUE(bus.WritePhys(kCas16Pa, 8U, 0x0102'0304'0506'0708ULL));
  ASSERT_TRUE(bus.WritePhys(kCas16Pa + 8U, 8U, 0x1112'1314'1516'1718ULL));
  smc_hits.clear();

  uint64_t old_lo = 0ULL;
  uint64_t old_hi = 0ULL;
  ASSERT_TRUE(mmu.AtomicCmpxchg16b(cpu, sysregs, kCas16Va, 0ULL, 0ULL, 0xAAAAULL, 0xBBBBULL, old_lo,
                                   old_hi, matched, &amo_mu));
  EXPECT_FALSE(matched);
  EXPECT_EQ(old_lo, 0x0102'0304'0506'0708ULL);
  EXPECT_EQ(old_hi, 0x1112'1314'1516'1718ULL);
  EXPECT_TRUE(smc_hits.empty());

  ASSERT_TRUE(mmu.AtomicCmpxchg16b(cpu, sysregs, kCas16Va, 0x0102'0304'0506'0708ULL,
                                   0x1112'1314'1516'1718ULL, 0xCAFE'BABEULL, 0xDEAD'BEEFULL, old_lo,
                                   old_hi, matched, &amo_mu));
  EXPECT_TRUE(matched);
  EXPECT_TRUE(mutex_was_free);
  ASSERT_EQ(smc_hits.size(), 1U);
  EXPECT_EQ(smc_hits[0], kCas16Pa);
  uint64_t verify_lo = 0ULL;
  uint64_t verify_hi = 0ULL;
  ASSERT_TRUE(bus.ReadPhys(kCas16Pa, 8U, verify_lo));
  ASSERT_TRUE(bus.ReadPhys(kCas16Pa + 8U, 8U, verify_hi));
  EXPECT_EQ(verify_lo, 0xCAFE'BABEULL);
  EXPECT_EQ(verify_hi, 0xDEAD'BEEFULL);
}

class RecordingApicTarget final : public prism::X86ApicTarget {
 public:
  explicit RecordingApicTarget(uint32_t id, uint64_t base = X86SysRegBank::kDefaultApicBase)
      : apic_base_(base | ((id == 0U) ? X86SysRegBank::kApicBaseBsp : 0ULL)) {}

  uint8_t ReadTpr() const noexcept override { return tpr_; }
  void WriteTpr(uint8_t tpr) noexcept override { tpr_ = tpr; }
  uint64_t ReadApicBase() const noexcept override { return apic_base_; }
  void WriteApicBase(uint64_t val) noexcept override { apic_base_ = val; }
  uint64_t ReadTscDeadline() const noexcept override { return tsc_deadline_; }
  void WriteTscDeadline(uint64_t deadline) noexcept override { tsc_deadline_ = deadline; }
  bool AcknowledgePendingVector(uint8_t& /*vector_out*/) noexcept override { return false; }
  bool HasPendingInterrupt(bool /*if_enabled*/) const noexcept override { return false; }
  bool HasPendingNmi() const noexcept override { return false; }
  void ConsumePendingNmi() noexcept override {}
  uint64_t TimerDeadline() const noexcept override { return tsc_deadline_; }

  uint64_t ReadMmio(uint64_t offset, uint8_t size) noexcept override {
    ++read_calls;
    if (check_mutex != nullptr) {
      const bool could_lock = check_mutex->try_lock();
      mutex_locked_in_read = !could_lock;
      if (could_lock) {
        check_mutex->unlock();
      }
    }
    read_sizes.push_back(size);
    uint64_t out = 0ULL;
    if (offset + size <= regs.size()) {
      std::memcpy(&out, regs.data() + offset, size);
    }
    return out;
  }

  uint64_t PeekMmio(uint64_t offset, uint8_t size) const noexcept override {
    ++peek_calls;
    uint64_t out = 0ULL;
    if (offset + size <= regs.size()) {
      std::memcpy(&out, regs.data() + offset, size);
    }
    return out;
  }

  void WriteMmio(uint64_t offset, uint8_t size, uint64_t val) noexcept override {
    ++write_calls;
    if (check_mutex != nullptr) {
      const bool could_lock = check_mutex->try_lock();
      mutex_locked_in_write = !could_lock;
      if (could_lock) {
        check_mutex->unlock();
      }
    }
    write_sizes.push_back(size);
    if (offset + size <= regs.size()) {
      std::memcpy(regs.data() + offset, &val, size);
    }
  }

  std::array<uint8_t, 4096> regs{};
  uint32_t read_calls = 0U;
  mutable uint32_t peek_calls = 0U;
  uint32_t write_calls = 0U;
  std::vector<uint8_t> read_sizes;
  std::vector<uint8_t> write_sizes;
  std::mutex* check_mutex = nullptr;
  bool mutex_locked_in_read = false;
  bool mutex_locked_in_write = false;

 private:
  uint8_t tpr_ = 0U;
  uint64_t apic_base_ = X86SysRegBank::kDefaultApicBase;
  uint64_t tsc_deadline_ = std::numeric_limits<uint64_t>::max();
};

TEST(X86MmuTest, PerCpuXapicMmioRoutingRelocationOverDramAndDisableFallback) {
  AddressSpace bus(kLowDramBase, kLowDramSize);
  ScratchMmioDevice fallback_mmio;
  constexpr Addr kDefaultLapicPa = 0x0000'FEE0'0000ULL;
  ASSERT_TRUE(bus.RegisterMmio(kDefaultLapicPa, 4096U, &fallback_mmio).IsOk());
  ASSERT_TRUE(bus.WritePhys(kDefaultLapicPa + 0x20ULL, 4U, 0xDEAD'BEEFU));

  // Page tables mapping both `0xFEE0'0000` (default xAPIC) and `0x0003'0000` (DRAM).
  constexpr Addr kDramPa = 0x0003'0000ULL;
  constexpr Addr kVaLapic = 0xFFFF'8000'FEE0'0000ULL;
  constexpr Addr kVaDram = 0x0000'0000'0003'0000ULL;
  constexpr Addr kPdptHi = 0x0000'6000ULL;
  constexpr Addr kPdHi = 0x0000'7000ULL;
  constexpr Addr kPtHi = 0x0000'8000ULL;

  WriteEntry(bus, kPml4Pa, kVaDram, 39U, kPdptPa | kPteP | kPteW);
  WriteEntry(bus, kPdptPa, kVaDram, 30U, kPdPa | kPteP | kPteW);
  WriteEntry(bus, kPdPa, kVaDram, 21U, kPtPa | kPteP | kPteW);
  WriteEntry(bus, kPtPa, kVaDram, 12U, kDramPa | kPteP | kPteW);
  WriteEntry(bus, kPtPa, kDramPa - 0x1000ULL, 12U, (kDramPa - 0x1000ULL) | kPteP | kPteW);

  WriteEntry(bus, kPml4Pa, kVaLapic, 39U, kPdptHi | kPteP | kPteW);
  WriteEntry(bus, kPdptHi, kVaLapic, 30U, kPdHi | kPteP | kPteW);
  WriteEntry(bus, kPdHi, kVaLapic, 21U, kPtHi | kPteP | kPteW);
  WriteEntry(bus, kPtHi, kVaLapic, 12U, kDefaultLapicPa | kPteP | kPteW);

  // Two independent per-CPU xAPIC targets sharing the same `0xFEE0'0000` GPA.
  RecordingApicTarget apic0(0U);
  RecordingApicTarget apic1(1U);
  SoftTlb tlb0;
  SoftTlb tlb1;
  std::vector<uint64_t> smc_hits;
  X86Mmu mmu0(bus, tlb0, [&](uint64_t pa) { smc_hits.push_back(pa); });
  X86Mmu mmu1(bus, tlb1);
  X86SysRegBank sys0(0U);
  X86SysRegBank sys1(1U);
  sys0.SetApicTarget(&apic0);
  sys1.SetApicTarget(&apic1);
  CpuState cpu0{};
  CpuState cpu1{};
  sys0.ResetToLongMode(cpu0, 0x1000ULL, kPml4Pa, kGdtPa);
  sys1.ResetToLongMode(cpu1, 0x1000ULL, kPml4Pa, kGdtPa);
  mmu0.SyncActiveTlb(cpu0, sys0);
  mmu1.SyncActiveTlb(cpu1, sys1);

  // 1. Store/Load/Peek route independently to apic0 vs apic1 at identical VA/PA.
  ASSERT_TRUE(mmu0.Store(cpu0, sys0, kVaLapic + 0x20ULL, MemWidth::U32, 0x0000'0000U));
  ASSERT_TRUE(mmu1.Store(cpu1, sys1, kVaLapic + 0x20ULL, MemWidth::U32, 0x0100'0000U));
  uint64_t v0 = 0ULL;
  uint64_t v1 = 0ULL;
  ASSERT_TRUE(mmu0.Load(cpu0, sys0, kVaLapic + 0x20ULL, MemWidth::U32, v0));
  ASSERT_TRUE(mmu1.Load(cpu1, sys1, kVaLapic + 0x20ULL, MemWidth::U32, v1));
  EXPECT_EQ(v0, 0x0000'0000ULL);
  EXPECT_EQ(v1, 0x0100'0000ULL);

  std::array<uint8_t, 4> peek_buf{};
  ASSERT_TRUE(mmu1.DebugRead(cpu1, sys1, kVaLapic + 0x20ULL, peek_buf.data(), peek_buf.size()));
  EXPECT_EQ(peek_buf[3], 0x01U);
  EXPECT_EQ(apic1.peek_calls, 1U);
  EXPECT_EQ(apic0.peek_calls, 0U);
  // Underlying AddressSpace device remains untouched by per-CPU xAPIC accesses.
  uint64_t bus_val = 0ULL;
  ASSERT_TRUE(bus.PeekPhys(kDefaultLapicPa + 0x20ULL, 4U, bus_val));
  EXPECT_EQ(bus_val, 0xDEAD'BEEFULL);

  // 2. LoadBytes / StoreBytes chunk non-standard widths (12 bytes -> 8 + 4).
  apic0.read_sizes.clear();
  apic0.write_sizes.clear();
  const std::array<uint8_t, 12> pattern{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12};
  std::array<uint8_t, 12> readback{};
  ASSERT_TRUE(mmu0.StoreBytes(cpu0, sys0, kVaLapic + 0x100ULL, pattern.data(), pattern.size()));
  ASSERT_TRUE(mmu0.LoadBytes(cpu0, sys0, kVaLapic + 0x100ULL, readback.data(), readback.size()));
  EXPECT_EQ(readback, pattern);
  EXPECT_EQ(apic0.write_sizes, (std::vector<uint8_t>{8U, 4U}));
  EXPECT_EQ(apic0.read_sizes, (std::vector<uint8_t>{8U, 4U}));

  // 3. AtomicRmw and AtomicCmpxchg hold mmio_amo_mutex and skip SMC callbacks.
  std::mutex amo_mu;
  apic0.check_mutex = &amo_mu;
  ASSERT_TRUE(mmu0.Store(cpu0, sys0, kVaLapic + 0x200ULL, MemWidth::U32, 10U));
  uint64_t old_val = 0ULL;
  uint64_t new_val = 0ULL;
  ASSERT_TRUE(mmu0.AtomicRmw(cpu0, sys0, kVaLapic + 0x200ULL, 4U, X86AtomicOp::ADD, 32U, false,
                             old_val, new_val, &amo_mu));
  EXPECT_EQ(old_val, 10U);
  EXPECT_EQ(new_val, 42U);
  EXPECT_TRUE(apic0.mutex_locked_in_read);
  EXPECT_TRUE(apic0.mutex_locked_in_write);

  bool matched = false;
  apic0.mutex_locked_in_read = false;
  apic0.mutex_locked_in_write = false;
  ASSERT_TRUE(
      mmu0.AtomicCmpxchg(cpu0, sys0, kVaLapic + 0x200ULL, 4U, 42U, 99U, old_val, matched, &amo_mu));
  EXPECT_TRUE(matched);
  EXPECT_EQ(old_val, 42U);
  EXPECT_TRUE(apic0.mutex_locked_in_read);
  EXPECT_TRUE(apic0.mutex_locked_in_write);
  apic0.check_mutex = nullptr;

  // 4. Relocating IA32_APIC_BASE over a marked DRAM code page: SoftTLB must NOT
  //    cache DRAM for that page, and accesses route to apic0 with zero SMC hits.
  ASSERT_TRUE(bus.WritePhys(kDramPa + 0x40ULL, 4U, 0xCAFE'BABEU));
  ASSERT_TRUE(bus.MarkCodePage(kDramPa, 0U));
  ASSERT_TRUE(mmu0.Load(cpu0, sys0, kVaDram + 0x40ULL, MemWidth::U32, v0));
  EXPECT_EQ(v0, 0xCAFE'BABEULL);
  EXPECT_EQ(tlb0.EntryFor(TlbBank::SUPERVISOR_SUM, kVaDram).read_tag, kVaDram);

  uint32_t msr_chg = 0U;
  ASSERT_TRUE(sys0.WriteMsr(prism::kX86MsrApicBase, kDramPa | X86SysRegBank::kApicBaseEnable, cpu0,
                            msr_chg));
  EXPECT_NE(msr_chg & prism::x86_sysreg_change::kTlbFlushAll, 0U);
  mmu0.FlushAllTlb();
  smc_hits.clear();

  // TranslateFetch must not install a SoftTLB read_tag for the relocated LAPIC page.
  const X86FetchTranslation ft = mmu0.TranslateFetch(cpu0, sys0, kVaDram);
  ASSERT_TRUE(ft.ok);
  EXPECT_EQ(tlb0.EntryFor(TlbBank::SUPERVISOR_SUM, kVaDram).read_tag, prism::kInvalidTlbTag);

  ASSERT_TRUE(mmu0.Store(cpu0, sys0, kVaDram + 0x40ULL, MemWidth::U32, 0x1234'5678U));
  ASSERT_TRUE(mmu0.Load(cpu0, sys0, kVaDram + 0x40ULL, MemWidth::U32, v0));
  EXPECT_EQ(v0, 0x1234'5678ULL);
  EXPECT_EQ(tlb0.EntryFor(TlbBank::SUPERVISOR_SUM, kVaDram).read_tag, prism::kInvalidTlbTag);
  EXPECT_EQ(tlb0.EntryFor(TlbBank::SUPERVISOR_SUM, kVaDram).write_tag, prism::kInvalidTlbTag);
  EXPECT_TRUE(smc_hits.empty());
  ASSERT_TRUE(bus.PeekPhys(kDramPa + 0x40ULL, 4U, bus_val));
  EXPECT_EQ(bus_val, 0xCAFE'BABEULL);

  // Cross-page Store/Load spanning DRAM (`kDramPa - 2`) into relocated LAPIC (`kDramPa`).
  const std::array<uint8_t, 4> cross_in{0xAAU, 0xBBU, 0xCCU, 0xDDU};
  ASSERT_TRUE(mmu0.StoreBytes(cpu0, sys0, kVaDram - 2ULL, cross_in.data(), cross_in.size()));
  std::array<uint8_t, 4> cross_out{};
  ASSERT_TRUE(mmu0.LoadBytes(cpu0, sys0, kVaDram - 2ULL, cross_out.data(), cross_out.size()));
  EXPECT_EQ(cross_out, cross_in);
  uint64_t dram_tail = 0ULL;
  ASSERT_TRUE(bus.PeekPhys(kDramPa - 2ULL, 2U, dram_tail));
  EXPECT_EQ(dram_tail, 0xBBAAULL);
  EXPECT_EQ(apic0.PeekMmio(0ULL, 2U), 0xDDCCULL);

  // 5. Disabling IA32_APIC_BASE.ENABLE falls back cleanly to AddressSpace.
  ASSERT_TRUE(sys0.WriteMsr(prism::kX86MsrApicBase, kDefaultLapicPa, cpu0, msr_chg));
  mmu0.FlushAllTlb();
  ASSERT_TRUE(mmu0.Load(cpu0, sys0, kVaLapic + 0x20ULL, MemWidth::U32, v0));
  EXPECT_EQ(v0, 0xDEAD'BEEFULL);
  ASSERT_TRUE(mmu0.Load(cpu0, sys0, kVaDram + 0x40ULL, MemWidth::U32, v0));
  EXPECT_EQ(v0, 0xCAFE'BABEULL);
}

}  // namespace
