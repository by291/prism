// =============================================================================
// tests/unit/test_a64_mmu.cpp — Unit Tests for VMSAv8-64 MMU, SoftTlb & Atomics
// =============================================================================

#include <gtest/gtest.h>

#include <array>
#include <cstdint>
#include <mutex>

#include "core/arch/aarch64/a64_defs.hpp"
#include "core/arch/aarch64/a64_mmu.hpp"
#include "core/arch/aarch64/a64_page_table_walker.hpp"
#include "core/arch/aarch64/a64_sysregs.hpp"
#include "core/cpu/cpu_state.hpp"
#include "core/mmu/address_space.hpp"
#include "core/mmu/soft_tlb.hpp"

namespace {

using prism::A64AccessType;
using prism::A64Ec;
using prism::A64Fsc;
using prism::A64LseOp;
using prism::A64Mmu;
using prism::A64SysRegBank;
using prism::Addr;
using prism::AddressSpace;
using prism::CpuState;
using prism::MemWidth;
using prism::SoftTlb;
using prism::TlbBank;

namespace a64 = prism::a64;

constexpr Addr kDramBase = 0x4000'0000ULL;
constexpr size_t kDramSize = 4ULL * 1024ULL * 1024ULL;  // 4 MiB

// VMSAv8-64 descriptor attribute helpers.
constexpr uint64_t kDescTable = 0x3ULL;
constexpr uint64_t kDescPage = 0x3ULL;
constexpr uint64_t kDescBlock = 0x1ULL;
constexpr uint64_t kAttrAf = uint64_t{1} << 10;
constexpr uint64_t kAttrNg = uint64_t{1} << 11;
constexpr uint64_t kAttrPxn = uint64_t{1} << 53;
constexpr uint64_t kApEl1RwEl0None = 0ULL << 6;
constexpr uint64_t kApEl1RwEl0Rw = 1ULL << 6;
constexpr uint64_t kApEl1RoEl0None = 2ULL << 6;
constexpr uint64_t kApEl1RoEl0Ro = 3ULL << 6;

// MAIR_EL1: index 0 = Normal WBWA (`0xFF`), index 1 = Device-nGnRnE (`0x00`).
constexpr uint64_t kMairNormal0Device1 = 0x0000'0000'0000'00FFULL;

TEST(A64MmuTest, Walk4KiBAnd64KiBAndPermissionsPanExecuteOnlyAndWxn) {
  AddressSpace bus(kDramBase, kDramSize);
  SoftTlb tlb;
  A64Mmu mmu(bus, tlb);
  A64SysRegBank sysregs(0U);

  // Build a 4 KiB 3-level table (`T0SZ = 25` -> 39-bit VA, start_level = 1):
  //   L1 @ +0x0000 -> L2 @ +0x1000 -> L3 @ +0x2000
  const Addr l1 = kDramBase + 0x0000ULL;
  const Addr l2 = kDramBase + 0x1000ULL;
  const Addr l3 = kDramBase + 0x2000ULL;
  const Addr pa_user = kDramBase + 0x10000ULL;
  const Addr pa_shared_ro = kDramBase + 0x11000ULL;
  const Addr pa_el0_xom = kDramBase + 0x12000ULL;
  const Addr pa_device = kDramBase + 0x13000ULL;

  ASSERT_TRUE(bus.WritePhys(l1 + 0ULL, 8U, l2 | kDescTable));
  ASSERT_TRUE(bus.WritePhys(l2 + 0ULL, 8U, l3 | kDescTable));
  // Page 0 (`0x0000`): EL0+EL1 RW Normal (`AttrIndx=0`, `nG=1`).
  ASSERT_TRUE(
      bus.WritePhys(l3 + 0ULL, 8U, pa_user | kDescPage | kAttrAf | kAttrNg | kApEl1RwEl0Rw));
  // Page 1 (`0x1000`): Shared RO (`AP=11`), executable at BOTH EL1 and EL0 (`PXN=0, UXN=0`).
  ASSERT_TRUE(bus.WritePhys(l3 + 8ULL, 8U, pa_shared_ro | kDescPage | kAttrAf | kApEl1RoEl0Ro));
  // Page 2 (`0x2000`): EL0 Execute-Only (`AP=10`, `UXN=0`, `PXN=1`).
  ASSERT_TRUE(
      bus.WritePhys(l3 + 16ULL, 8U, pa_el0_xom | kDescPage | kAttrAf | kApEl1RoEl0None | kAttrPxn));
  // Page 3 (`0x3000`): Device-nGnRnE (`AttrIndx=1`), EL1 RW.
  ASSERT_TRUE(bus.WritePhys(l3 + 24ULL, 8U,
                            pa_device | kDescPage | kAttrAf | kApEl1RwEl0None | (1ULL << 2)));

  ASSERT_TRUE(bus.WritePhys(pa_user, 8U, 0x1122'3344'5566'7788ULL));
  ASSERT_TRUE(bus.WritePhys(pa_device, 8U, 0xCAFE'BABE'DEAD'BEEFULL));

  sysregs.SetTtbr0El1ForTest(l1);
  // T0SZ=25, TG0=00 (4K), TBI0=1, EPD1=1.
  sysregs.SetTcrEl1ForTest(25ULL | a64::kTcrTbi0 | a64::kTcrEpd1);
  sysregs.SetMairEl1ForTest(kMairNormal0Device1);
  sysregs.SetSctlrEl1ForTest(a64::kSctlrM);

  CpuState cpu{};
  prism::A64Pstate(cpu) = a64::kPstateEl1 | a64::kPstateSpSel;  // EL1h, PAN=0.
  mmu.SyncActiveTlb(cpu, sysregs);
  EXPECT_EQ(tlb.ActiveBank(), TlbBank::KERNEL_USER_ACCESS);

  // 1. EL1 with PAN=0 reads user page 0 (including tagged TBI0 pointer!), and
  //    installs canonical untagged VA into `SoftTlb`.
  uint64_t val = 0ULL;
  ASSERT_TRUE(mmu.Load(cpu, sysregs, 0xAB00'0000'0000'0000ULL, MemWidth::U64, val));
  EXPECT_EQ(val, 0x1122'3344'5566'7788ULL);
  EXPECT_EQ(tlb.EntryFor(TlbBank::KERNEL_USER_ACCESS, 0ULL).read_tag, 0ULL);

  // 2. Enabling `PAN = 1` switches to `TlbBank::KERNEL` and blocks EL1
  //    reads of user page 0, while `LDTR` (`unprivileged=true`) still succeeds!
  prism::A64Pstate(cpu) |= a64::kPstatePan;
  mmu.SyncActiveTlb(cpu, sysregs);
  EXPECT_EQ(tlb.ActiveBank(), TlbBank::KERNEL);
  EXPECT_FALSE(mmu.Load(cpu, sysregs, 0xAB00'0000'0000'0000ULL, MemWidth::U64, val));
  EXPECT_TRUE(cpu.trap_pending);
  EXPECT_EQ(prism::UnpackA64EsrEc(cpu.pending_trap.code), A64Ec::DATA_ABORT_SAME);
  EXPECT_EQ(cpu.pending_trap.code & 0x3FULL, static_cast<uint64_t>(A64Fsc::PERMISSION_L3));
  EXPECT_EQ(cpu.pending_trap.tval, 0xAB00'0000'0000'0000ULL);  // Original tagged VA preserved!
  cpu.trap_pending = false;

  ASSERT_TRUE(
      mmu.Load(cpu, sysregs, 0x0000'0000'0000'0000ULL, MemWidth::U64, val, /*unprivileged=*/true));
  EXPECT_EQ(val, 0x1122'3344'5566'7788ULL);

  // 3. Exact ARMv8-A execute permissions:
  //    - Page 1 (`AP=11`, shared RO): executable at EL1 AND EL0.
  //    - Page 0 (`AP=01`, EL0 RW): NOT executable at EL1 (EL0-writable implies PXN).
  //    - Page 2 (`AP=10`, `UXN=0`): Execute-Only at EL0 (fetch OK, load faults!).
  auto fetch_el1_ro = mmu.TranslateFetch(cpu, sysregs, 0x1000ULL);
  EXPECT_TRUE(fetch_el1_ro.ok);
  EXPECT_EQ(fetch_el1_ro.paddr, pa_shared_ro);

  auto fetch_el1_user_rw = mmu.TranslateFetch(cpu, sysregs, 0x0000ULL);
  EXPECT_FALSE(fetch_el1_user_rw.ok);
  EXPECT_EQ(fetch_el1_user_rw.trap.code & 0x3FULL, static_cast<uint64_t>(A64Fsc::PERMISSION_L3));

  prism::A64Pstate(cpu) = a64::kPstateEl0;
  mmu.SyncActiveTlb(cpu, sysregs);
  EXPECT_EQ(tlb.ActiveBank(), TlbBank::USER);
  auto fetch_el0_xom = mmu.TranslateFetch(cpu, sysregs, 0x2000ULL);
  EXPECT_TRUE(fetch_el0_xom.ok);
  EXPECT_EQ(fetch_el0_xom.paddr, pa_el0_xom);
  EXPECT_FALSE(mmu.Load(cpu, sysregs, 0x2000ULL, MemWidth::U64, val));
  cpu.trap_pending = false;

  // 4. Device memory (page 3) is NEVER installed into `SoftTlb`, and unaligned
  //    loads or `DC ZVA` on Device memory raise Alignment Fault (`DFSC = 0x21`).
  prism::A64Pstate(cpu) = a64::kPstateEl1 | a64::kPstateSpSel;
  mmu.SyncActiveTlb(cpu, sysregs);
  ASSERT_TRUE(mmu.Load(cpu, sysregs, 0x3000ULL, MemWidth::U64, val));
  EXPECT_EQ(val, 0xCAFE'BABE'DEAD'BEEFULL);
  EXPECT_EQ(tlb.EntryFor(TlbBank::KERNEL_USER_ACCESS, 0x3000ULL).read_tag, prism::kInvalidTlbTag);

  EXPECT_FALSE(mmu.Load(cpu, sysregs, 0x3001ULL, MemWidth::U32, val));
  EXPECT_EQ(cpu.pending_trap.code & 0x3FULL, static_cast<uint64_t>(A64Fsc::ALIGNMENT));
  cpu.trap_pending = false;

  EXPECT_FALSE(mmu.DcZva(cpu, sysregs, 0x3000ULL));
  EXPECT_EQ(cpu.pending_trap.code & 0x3FULL, static_cast<uint64_t>(A64Fsc::ALIGNMENT));
  cpu.trap_pending = false;

  // 5. `AT S1E1R` writes `PAR_EL1` on hit and sets `F = 1` on fault.
  mmu.ExecuteAt(cpu, sysregs, 0x1000ULL, /*is_write=*/false, /*el0_stage1=*/false);
  EXPECT_EQ(sysregs.ParEl1() & 1ULL, 0ULL);
  EXPECT_EQ(sysregs.ParEl1() & 0x0000'FFFF'FFFF'F000ULL, pa_shared_ro);
  EXPECT_EQ(sysregs.ParEl1() >> 56, 0xFFULL);

  mmu.ExecuteAt(cpu, sysregs, 0x9000ULL, /*is_write=*/false, /*el0_stage1=*/false);
  EXPECT_EQ(sysregs.ParEl1() & 1ULL, 1ULL);
  EXPECT_EQ((sysregs.ParEl1() >> 1) & 0x3FULL, static_cast<uint64_t>(A64Fsc::TRANSLATION_L3));
}

TEST(A64MmuTest, BlockDescriptorTlbiAnd64KiBGranule) {
  AddressSpace bus(kDramBase, kDramSize);
  SoftTlb tlb;
  A64Mmu mmu(bus, tlb);
  A64SysRegBank sysregs(0U);

  // 1. 4 KiB granule with a 2 MiB L2 block descriptor (`kDramBase` -> VA `0x0020'0000`).
  const Addr l1 = kDramBase + 0x0000ULL;
  const Addr l2 = kDramBase + 0x1000ULL;
  const Addr block_pa = kDramBase + 0x20'0000ULL;  // 2 MiB aligned!
  ASSERT_TRUE(bus.WritePhys(l1 + 0ULL, 8U, l2 | kDescTable));
  ASSERT_TRUE(bus.WritePhys(l2 + 8ULL, 8U, block_pa | kDescBlock | kAttrAf | kApEl1RwEl0None));
  ASSERT_TRUE(bus.WritePhys(block_pa + 0x1000ULL, 8U, 0x55AA'66BB'77CC'88DDULL));

  sysregs.SetTtbr0El1ForTest(l1);
  sysregs.SetTcrEl1ForTest(25ULL | a64::kTcrEpd1);  // 4 KiB, 39-bit VA.
  sysregs.SetMairEl1ForTest(kMairNormal0Device1);
  sysregs.SetSctlrEl1ForTest(a64::kSctlrM);

  CpuState cpu{};
  prism::A64Pstate(cpu) = a64::kPstateEl1 | a64::kPstateSpSel;
  mmu.SyncActiveTlb(cpu, sysregs);

  uint64_t val = 0ULL;
  ASSERT_TRUE(mmu.Load(cpu, sysregs, 0x0020'1000ULL, MemWidth::U64, val));
  EXPECT_EQ(val, 0x55AA'66BB'77CC'88DDULL);
  EXPECT_EQ(tlb.EntryFor(TlbBank::KERNEL_USER_ACCESS, 0x0020'1000ULL).read_tag, 0x0020'1000ULL);

  // `TLBI VAE1` targeting block base (`0x0020'0000`, which itself was never
  // cached!) MUST evict cached sub-page `0x0020'1000` via `has_block_tlb_entry_`.
  EXPECT_TRUE(mmu.FlushVaddrTlb(0x0020'0000ULL, sysregs));
  EXPECT_EQ(tlb.EntryFor(TlbBank::KERNEL_USER_ACCESS, 0x0020'1000ULL).read_tag,
            prism::kInvalidTlbTag);

  // 2. 64 KiB granule (`TG0 = 0b01`, `T0SZ = 22` -> 42-bit VA, start_level = 2):
  //    L2 @ +0x10000 -> L3 @ +0x20000 -> 64 KiB page @ +0x30000.
  const Addr l2_64k = kDramBase + 0x1'0000ULL;
  const Addr l3_64k = kDramBase + 0x2'0000ULL;
  const Addr pg_64k = kDramBase + 0x3'0000ULL;
  ASSERT_TRUE(bus.WritePhys(l2_64k, 8U, l3_64k | kDescTable));
  ASSERT_TRUE(bus.WritePhys(l3_64k, 8U, pg_64k | kDescPage | kAttrAf | kApEl1RwEl0None));
  ASSERT_TRUE(bus.WritePhys(pg_64k + 0xF000ULL, 8U, 0xFACE'B00C'1234'5678ULL));

  sysregs.SetTtbr0El1ForTest(l2_64k);
  sysregs.SetTcrEl1ForTest(22ULL | (1ULL << a64::kTcrTg0Shift) | a64::kTcrEpd1);
  mmu.FlushAllTlb();

  ASSERT_TRUE(mmu.Load(cpu, sysregs, 0xF000ULL, MemWidth::U64, val));
  EXPECT_EQ(val, 0xFACE'B00C'1234'5678ULL);
  EXPECT_EQ(tlb.EntryFor(TlbBank::KERNEL_USER_ACCESS, 0xF000ULL).read_tag, 0xF000ULL);
  // Flushing VA `0x0000` under 64 KiB granule clears all 16 4 KiB sub-slots.
  EXPECT_TRUE(mmu.FlushVaddrTlb(0x0000ULL, sysregs));
  EXPECT_EQ(tlb.EntryFor(TlbBank::KERNEL_USER_ACCESS, 0xF000ULL).read_tag, prism::kInvalidTlbTag);
}

TEST(A64MmuTest, ExclusiveMonitorAndLseAtomics) {
  AddressSpace bus(kDramBase, kDramSize);
  SoftTlb tlb;
  uint64_t smc_notified = 0ULL;
  A64Mmu mmu(bus, tlb, [&](uint64_t pa) { smc_notified = pa; });
  A64SysRegBank sysregs(0U);
  std::mutex amo_mu;

  CpuState cpu{};
  prism::A64Pstate(cpu) = a64::kPstateEl1 | a64::kPstateSpSel;
  mmu.SyncActiveTlb(cpu, sysregs);

  const Addr addr = kDramBase + 0x1000ULL;
  bus.MarkCodePage(addr, 0U);
  ASSERT_TRUE(bus.WritePhys(addr, 8U, 100ULL));
  ASSERT_TRUE(bus.WritePhys(addr + 8U, 8U, 200ULL));

  // 1. 128-bit `LDXP` + `STXP` succeeds when unmodified, fails on stale monitor.
  uint64_t lo = 0ULL;
  uint64_t hi = 0ULL;
  uint64_t status = 1ULL;
  ASSERT_TRUE(mmu.LoadExclusive(cpu, sysregs, addr, 16U, lo, hi, &amo_mu));
  EXPECT_EQ(lo, 100ULL);
  EXPECT_EQ(hi, 200ULL);
  ASSERT_TRUE(mmu.StoreExclusive(cpu, sysregs, addr, 16U, 300ULL, 400ULL, status, &amo_mu));
  EXPECT_EQ(status, 0ULL);
  EXPECT_EQ(smc_notified, addr);

  // Second `STXP` without fresh `LDXP` returns failure (`status == 1`).
  ASSERT_TRUE(mmu.StoreExclusive(cpu, sysregs, addr, 16U, 500ULL, 600ULL, status, &amo_mu));
  EXPECT_EQ(status, 1ULL);

  // 2. `FEAT_LSE` `LDADD`, `SWP`, `CAS`, and 128-bit `CASP`.
  uint64_t old_val = 0ULL;
  ASSERT_TRUE(mmu.AtomicLseRmw(cpu, sysregs, addr, 8U, A64LseOp::ADD, 25ULL, old_val, &amo_mu));
  EXPECT_EQ(old_val, 300ULL);
  ASSERT_TRUE(mmu.AtomicLseRmw(cpu, sysregs, addr, 8U, A64LseOp::SWP, 999ULL, old_val, &amo_mu));
  EXPECT_EQ(old_val, 325ULL);

  uint64_t old_lo = 0ULL;
  uint64_t old_hi = 0ULL;
  ASSERT_TRUE(mmu.AtomicLseCas(cpu, sysregs, addr, 16U, 999ULL, 400ULL, 1111ULL, 2222ULL, old_lo,
                               old_hi, &amo_mu));
  EXPECT_EQ(old_lo, 999ULL);
  EXPECT_EQ(old_hi, 400ULL);

  uint64_t verify_lo = 0ULL;
  uint64_t verify_hi = 0ULL;
  ASSERT_TRUE(bus.ReadPhys(addr, 8U, verify_lo));
  ASSERT_TRUE(bus.ReadPhys(addr + 8U, 8U, verify_hi));
  EXPECT_EQ(verify_lo, 1111ULL);
  EXPECT_EQ(verify_hi, 2222ULL);
}

TEST(A64MmuTest, BlockRangeFilterKeepsUnrelated4KibTlbiExact) {
  prism::BlockRangeFilter filter;
  EXPECT_FALSE(filter.AnyRecorded());
  EXPECT_FALSE(filter.MayContain(0xFFFF'8000'8000'1000ULL));

  // Record a 2 MiB block (`shift = 21`) and a 1 GiB block (`shift = 30`).
  const uint64_t k2MBlock = 0xFFFF'0000'4020'0000ULL;
  const uint64_t k1GBlock = 0xFFFF'0000'8000'0000ULL;
  const uint64_t kUnrelated4K = 0xFFFF'8000'8000'5000ULL;

  filter.Record(k2MBlock + 0x123000ULL, 21U);
  filter.Record(k1GBlock + 0x04500000ULL, 30U);

  EXPECT_TRUE(filter.AnyRecorded());
  EXPECT_TRUE(filter.MayContain(k2MBlock));
  EXPECT_TRUE(filter.MayContain(k2MBlock + 0x1F'F000ULL));
  EXPECT_TRUE(filter.MayContain(k1GBlock + 0x3FFF'F000ULL));
  EXPECT_FALSE(filter.MayContain(kUnrelated4K));

  // `RecordUnknownSize()` conservatively matches every VA until `Clear()`.
  filter.RecordUnknownSize();
  EXPECT_TRUE(filter.MayContain(kUnrelated4K));
  filter.Clear();
  EXPECT_FALSE(filter.AnyRecorded());
  EXPECT_FALSE(filter.MayContain(k2MBlock));
}

TEST(A64MmuTest, AtomicsAndExclusivesUseSoftTlbFastPathOnNonCodePages) {
  AddressSpace bus(kDramBase, kDramSize);
  SoftTlb tlb;
  A64SysRegBank sysregs(0U);
  std::mutex amo_mu;
  Addr smc_notified = 0ULL;
  A64Mmu mmu(bus, tlb, [&](uint64_t pa) { smc_notified = pa; });

  CpuState cpu{};
  prism::A64Pstate(cpu) = a64::kPstateEl1 | a64::kPstateSpSel;
  mmu.SyncActiveTlb(cpu, sysregs);

  const Addr data_addr = kDramBase + 0x2000ULL;
  ASSERT_TRUE(bus.WritePhys(data_addr, 8U, 10ULL));

  // Warm the SoftTLB slot (`read_tag` + `write_tag`) via a regular `Store`.
  ASSERT_TRUE(mmu.Store(cpu, sysregs, data_addr, prism::MemWidth::U64, 50ULL));
  EXPECT_EQ(tlb.EntryFor(prism::TlbBank::BARE, data_addr).read_tag, data_addr);
  EXPECT_EQ(tlb.EntryFor(prism::TlbBank::BARE, data_addr).write_tag, data_addr);

  // SoftTLB-hit `AtomicLseRmw`, `AtomicLseCas`, and `LDXR`/`STXR` must succeed
  // with zero SMC notifications on a non-code page.
  uint64_t old_val = 0ULL;
  ASSERT_TRUE(mmu.AtomicLseRmw(cpu, sysregs, data_addr, 8U, A64LseOp::ADD, 7ULL, old_val, &amo_mu));
  EXPECT_EQ(old_val, 50ULL);

  uint64_t old_lo = 0ULL;
  uint64_t old_hi = 0ULL;
  ASSERT_TRUE(mmu.AtomicLseCas(cpu, sysregs, data_addr, 8U, 57ULL, 0ULL, 80ULL, 0ULL, old_lo,
                               old_hi, &amo_mu));
  EXPECT_EQ(old_lo, 57ULL);

  uint64_t lo = 0ULL;
  uint64_t hi = 0ULL;
  uint64_t st = 1ULL;
  ASSERT_TRUE(mmu.LoadExclusive(cpu, sysregs, data_addr, 8U, lo, hi, &amo_mu));
  EXPECT_EQ(lo, 80ULL);
  EXPECT_TRUE(cpu.reservation_valid);
  EXPECT_EQ(mmu.Reservation().paddr, data_addr);
  ASSERT_TRUE(mmu.StoreExclusive(cpu, sysregs, data_addr, 8U, 99ULL, 0ULL, st, &amo_mu));
  EXPECT_EQ(st, 0ULL);
  EXPECT_FALSE(cpu.reservation_valid);
  EXPECT_EQ(smc_notified, 0ULL);

  // `ClearExclusive` disarms both `cpu.reservation_valid` and `mmu.Reservation()`,
  // causing a subsequent `StoreExclusive` to fail cleanly (`status == 1`).
  ASSERT_TRUE(mmu.LoadExclusive(cpu, sysregs, data_addr, 8U, lo, hi, &amo_mu));
  EXPECT_TRUE(cpu.reservation_valid);
  mmu.ClearExclusive(cpu);
  EXPECT_FALSE(cpu.reservation_valid);
  EXPECT_EQ(mmu.Reservation().paddr, 0ULL);
  st = 0ULL;
  ASSERT_TRUE(mmu.StoreExclusive(cpu, sysregs, data_addr, 8U, 123ULL, 0ULL, st, &amo_mu));
  EXPECT_EQ(st, 1ULL);

  uint64_t final_val = 0ULL;
  ASSERT_TRUE(bus.ReadPhys(data_addr, 8U, final_val));
  EXPECT_EQ(final_val, 99ULL);

  // Marking the page as code clears `write_tag`, forcing fallback & SMC notice.
  bus.MarkCodePage(data_addr, 0U);
  tlb.ClearWriteTagAtomic(data_addr);
  ASSERT_TRUE(mmu.AtomicLseRmw(cpu, sysregs, data_addr, 8U, A64LseOp::ADD, 1ULL, old_val, &amo_mu));
  EXPECT_EQ(old_val, 99ULL);
  EXPECT_EQ(smc_notified, data_addr);
}

}  // namespace
