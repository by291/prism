// =============================================================================
// tests/unit/test_shared_tb_store.cpp — Unit Tests for SharedTbStore & LocalVaddrCache
// =============================================================================

#include <gtest/gtest.h>

#include <cstdint>
#include <memory>
#include <utility>

#include "core/arch/riscv/runtime_helpers.hpp"
#include "core/arch/riscv/tb_spec_flags.hpp"
#include "core/mmu/address_space.hpp"
#include "jit/backend/code_cache.hpp"
#include "jit/backend/jit_backend.hpp"
#include "jit/backend/jit_target.hpp"
#include "jit/backend/jit_trampoline.hpp"
#include "jit/backend/local_vaddr_cache.hpp"
#include "jit/backend/shared_tb_store.hpp"
#include "jit/ir/ir_builder.hpp"

namespace {

using prism::Addr;
using prism::AddressSpace;
using prism::CachedTb;
using prism::CodeCache;
using prism::EmitResult;
using prism::EmitStatus;
using prism::IrBlock;
using prism::IrBuilder;
using prism::JitBackend;
using prism::LocalVaddrCache;
using prism::PreparedTb;
using prism::PrivMode;
using prism::RuntimeHelperTable;
using prism::SharedTbStore;
using prism::TbKey;

constexpr Addr kDramBase = 0x80000000ULL;
constexpr size_t kDramSize = 16ULL * 1024ULL * 1024ULL;
constexpr size_t kStoreCacheBytes = 256ULL * 1024ULL;

struct StoreFixture {
  AddressSpace bus;
  RuntimeHelperTable helpers;
  std::unique_ptr<JitBackend> compiler_backend;
  std::unique_ptr<SharedTbStore> store;

  explicit StoreFixture(size_t cache_bytes = kStoreCacheBytes)
      : bus(kDramBase, kDramSize), helpers(prism::MakeDefaultRuntimeHelpers()) {
    auto tramp_res = prism::GetSharedHostTrampoline();
    EXPECT_TRUE(tramp_res.IsOk());
    if (!tramp_res.IsOk()) {
      return;
    }

    auto cache_res = CodeCache::Create(cache_bytes);
    EXPECT_TRUE(cache_res.IsOk());
    if (!cache_res.IsOk()) {
      return;
    }

    auto patch_backend_res =
        prism::CreateHostJitBackend(*tramp_res.Value(), helpers.SlowPathHelpers());
    EXPECT_TRUE(patch_backend_res.IsOk());
    auto comp_backend_res =
        prism::CreateHostJitBackend(*tramp_res.Value(), helpers.SlowPathHelpers());
    EXPECT_TRUE(comp_backend_res.IsOk());
    if (!patch_backend_res.IsOk() || !comp_backend_res.IsOk()) {
      return;
    }

    compiler_backend = std::move(comp_backend_res).Value();
    store = std::make_unique<SharedTbStore>(std::move(cache_res).Value(),
                                            std::move(patch_backend_res).Value(), bus);
  }

  IrBlock MakeDirectExitBlock(Addr start_pc, Addr target_pc, bool pcrel = false) const {
    IrBuilder builder(start_pc);
    builder.SetPcRel(pcrel);
    builder.SetCurrentGuestPc(start_pc, 0U);
    builder.EmitExitDirect(0U, target_pc, 1U);
    builder.SetGuestInsnCount(1U);
    return builder.TakeBlock();
  }
};

TEST(SharedTbStoreTest, EmitDeduplicationAndLookupPhys) {
  StoreFixture fx;
  ASSERT_NE(fx.store, nullptr);

  const Addr pc0 = kDramBase + 0x100ULL;
  const IrBlock block = fx.MakeDirectExitBlock(pc0, pc0 + 4ULL, /*pcrel=*/false);
  auto prep_res = fx.compiler_backend->CompileToBuffer(block);
  ASSERT_TRUE(prep_res.IsOk());
  const PreparedTb prep = prep_res.Value();

  const TbKey key{pc0, prism::GuestArch::RISCV64, prism::PrivBankIndex(PrivMode::SUPERVISOR), 0U};
  const uint64_t gen = fx.store->FlushGen();
  const uint64_t smc_seq = fx.store->SmcWriteSeq();

  const EmitResult r1 = fx.store->EmitAndInsert(key, prep, gen, smc_seq);
  ASSERT_EQ(r1.status, EmitStatus::INSERTED);
  ASSERT_NE(r1.tb, nullptr);
  const size_t used_after_first = fx.store->CodeCacheUsed();
  EXPECT_GT(used_after_first, 0U);
  EXPECT_EQ(fx.store->LiveTbCount(), 1U);
  EXPECT_EQ(fx.store->CompiledCount(), 1U);

  // Concurrent sibling hart publishing the same physical TB must deduplicate
  // cleanly without allocating duplicate `CodeCache` bytes.
  const EmitResult r2 = fx.store->EmitAndInsert(key, prep, gen, smc_seq);
  EXPECT_EQ(r2.status, EmitStatus::HIT_EXISTING);
  EXPECT_EQ(r2.tb, r1.tb);
  EXPECT_EQ(fx.store->CodeCacheUsed(), used_after_first);
  EXPECT_EQ(fx.store->LiveTbCount(), 1U);
  EXPECT_EQ(fx.store->CompiledCount(), 1U);

  // Non-`pcrel` lookup enforces exact `vaddr == start_pc`; `allow_pcrel` allows VA aliasing.
  EXPECT_EQ(fx.store->LookupPhys(key, pc0, /*allow_pcrel=*/false), r1.tb);
  EXPECT_EQ(fx.store->LookupPhys(key, pc0 + 0x10000ULL, /*allow_pcrel=*/false), nullptr);
  EXPECT_EQ(fx.store->LookupPhys(key, pc0 + 0x10000ULL, /*allow_pcrel=*/true), r1.tb);
}

TEST(SharedTbStoreTest, RetryStaleOnZeroTbInvalidatePhysPageReviewFocus1) {
  StoreFixture fx;
  ASSERT_NE(fx.store, nullptr);

  const Addr page0 = kDramBase + 0x2000ULL;
  const IrBlock block = fx.MakeDirectExitBlock(page0, page0 + 4ULL);
  auto prep_res = fx.compiler_backend->CompileToBuffer(block);
  ASSERT_TRUE(prep_res.IsOk());

  // Snapshot sequences before any TB exists on `page0`.
  const uint64_t gen0 = fx.store->FlushGen();
  const uint64_t seq0 = fx.store->SmcWriteSeq();

  // An SMC write to `page0` while zero TBs are cached MUST still advance
  // `SmcWriteSeq()` so an in-flight lock-free compile cannot publish stale bytes.
  EXPECT_EQ(fx.store->InvalidatePhysPage(page0), 0U);
  EXPECT_GT(fx.store->SmcWriteSeq(), seq0);

  const TbKey key{page0, prism::GuestArch::RISCV64, prism::PrivBankIndex(PrivMode::MACHINE), 0U};
  const EmitResult stale = fx.store->EmitAndInsert(key, prep_res.Value(), gen0, seq0);
  EXPECT_EQ(stale.status, EmitStatus::RETRY_STALE);
  EXPECT_EQ(stale.tb, nullptr);
  EXPECT_EQ(fx.store->CodeCacheUsed(), 0U);
  EXPECT_EQ(fx.store->LiveTbCount(), 0U);

  // Retrying with the refreshed `SmcWriteSeq()` succeeds.
  const EmitResult fresh =
      fx.store->EmitAndInsert(key, prep_res.Value(), fx.store->FlushGen(), fx.store->SmcWriteSeq());
  EXPECT_EQ(fresh.status, EmitStatus::INSERTED);
  ASSERT_NE(fresh.tb, nullptr);
  EXPECT_EQ(fx.store->LiveTbCount(), 1U);
}

TEST(SharedTbStoreTest, SharedCodePageBitSurvivesPerHartUnmarksReviewFocus2) {
  StoreFixture fx;
  ASSERT_NE(fx.store, nullptr);

  const Addr page0 = kDramBase + 0x3000ULL;
  const IrBlock block = fx.MakeDirectExitBlock(page0, page0 + 4ULL);
  auto prep_res = fx.compiler_backend->CompileToBuffer(block);
  ASSERT_TRUE(prep_res.IsOk());

  // Hart 0 marks its own bit before inserting into `SharedTbStore`.
  fx.bus.MarkCodePage(page0, 0U);
  const TbKey key{page0, prism::GuestArch::RISCV64, prism::PrivBankIndex(PrivMode::SUPERVISOR), 0U};
  const EmitResult res =
      fx.store->EmitAndInsert(key, prep_res.Value(), fx.store->FlushGen(), fx.store->SmcWriteSeq());
  ASSERT_EQ(res.status, EmitStatus::INSERTED);

  const uint32_t shared_mask = uint32_t{1} << AddressSpace::kSharedCodePageBit;
  EXPECT_NE(fx.bus.CodePageHartMask(page0) & shared_mask, 0U);

  // Even after Hart 0 unmarks its own per-hart bit, `IsCodePage(page0)` MUST
  // remain true because `SharedTbStore` still owns a live TB on `page0`.
  fx.bus.UnmarkCodePage(page0, 0U);
  EXPECT_TRUE(fx.bus.IsCodePage(page0));
  EXPECT_EQ(fx.bus.CodePageHartMask(page0), shared_mask);

  // `InvalidatePhysPage` clears `kSharedCodePageBit` once zero live TBs remain.
  EXPECT_EQ(fx.store->InvalidatePhysPage(page0), 1U);
  EXPECT_FALSE(fx.bus.IsCodePage(page0));
  EXPECT_EQ(fx.bus.CodePageHartMask(page0), 0U);

  // `FlushAll` also clears `kSharedCodePageBit` across every cached page.
  const EmitResult res2 =
      fx.store->EmitAndInsert(key, prep_res.Value(), fx.store->FlushGen(), fx.store->SmcWriteSeq());
  ASSERT_EQ(res2.status, EmitStatus::INSERTED);
  EXPECT_TRUE(fx.bus.IsCodePage(page0));
  fx.store->FlushAll();
  EXPECT_FALSE(fx.bus.IsCodePage(page0));
}

TEST(SharedTbStoreTest, StraddleCowPhysPage1IsolationReviewFocus3) {
  StoreFixture fx;
  ASSERT_NE(fx.store, nullptr);

  const Addr page0 = kDramBase + 0x4000ULL;
  const Addr straddle_pc = page0 + prism::kStraddlePageOffset;
  const Addr page_q1 = kDramBase + 0x5000ULL;
  const Addr page_q2 = kDramBase + 0x6000ULL;

  const IrBlock block = fx.MakeDirectExitBlock(straddle_pc, straddle_pc + 4ULL, /*pcrel=*/false);
  auto prep_res = fx.compiler_backend->CompileToBuffer(block);
  ASSERT_TRUE(prep_res.IsOk());
  const PreparedTb prep = prep_res.Value();

  const TbKey key_q1{straddle_pc, prism::GuestArch::RISCV64, prism::PrivBankIndex(PrivMode::USER),
                     0U, page_q1};
  const TbKey key_q2{straddle_pc, prism::GuestArch::RISCV64, prism::PrivBankIndex(PrivMode::USER),
                     0U, page_q2};

  const EmitResult r1 =
      fx.store->EmitAndInsert(key_q1, prep, fx.store->FlushGen(), fx.store->SmcWriteSeq());
  ASSERT_EQ(r1.status, EmitStatus::INSERTED);
  const EmitResult r2 =
      fx.store->EmitAndInsert(key_q2, prep, fx.store->FlushGen(), fx.store->SmcWriteSeq());
  ASSERT_EQ(r2.status, EmitStatus::INSERTED);
  ASSERT_NE(r1.tb, r2.tb);
  EXPECT_EQ(fx.store->LiveTbCount(), 2U);

  // Both straddle TBs resolve independently and keep `page0`, `page_q1`, `page_q2` marked.
  EXPECT_EQ(fx.store->LookupPhys(key_q1, straddle_pc, false), r1.tb);
  EXPECT_EQ(fx.store->LookupPhys(key_q2, straddle_pc, false), r2.tb);
  EXPECT_TRUE(fx.bus.IsCodePage(page0));
  EXPECT_TRUE(fx.bus.IsCodePage(page_q1));
  EXPECT_TRUE(fx.bus.IsCodePage(page_q2));

  // Writing to COW page `Q1` invalidates only `r1` and leaves `r2` + `page0` + `Q2` live.
  EXPECT_EQ(fx.store->InvalidatePhysPage(page_q1), 1U);
  EXPECT_TRUE(r1.tb->IsInvalidated());
  EXPECT_FALSE(r2.tb->IsInvalidated());
  EXPECT_EQ(fx.store->LookupPhys(key_q1, straddle_pc, false), nullptr);
  EXPECT_EQ(fx.store->LookupPhys(key_q2, straddle_pc, false), r2.tb);
  EXPECT_FALSE(fx.bus.IsCodePage(page_q1));
  EXPECT_TRUE(fx.bus.IsCodePage(page0));
  EXPECT_TRUE(fx.bus.IsCodePage(page_q2));

  // Writing to `Q2` invalidates `r2` and clears `kSharedCodePageBit` on both `Q2` and `page0`.
  EXPECT_EQ(fx.store->InvalidatePhysPage(page_q2), 1U);
  EXPECT_TRUE(r2.tb->IsInvalidated());
  EXPECT_EQ(fx.store->LiveTbCount(), 0U);
  EXPECT_FALSE(fx.bus.IsCodePage(page_q2));
  EXPECT_FALSE(fx.bus.IsCodePage(page0));
}

TEST(SharedTbStoreTest, SamePageChainingCrossPageRejectionAndInvalidateUnchains) {
  StoreFixture fx;
  ASSERT_NE(fx.store, nullptr);

  const Addr page0 = kDramBase + 0x7000ULL;
  const Addr page1 = kDramBase + 0x8000ULL;

  const auto emit_tb = [&](Addr pc, Addr target) -> CachedTb* {
    const IrBlock blk = fx.MakeDirectExitBlock(pc, target);
    auto prep_res = fx.compiler_backend->CompileToBuffer(blk);
    EXPECT_TRUE(prep_res.IsOk());
    const TbKey key{pc, prism::GuestArch::RISCV64, prism::PrivBankIndex(PrivMode::SUPERVISOR), 0U};
    const EmitResult res = fx.store->EmitAndInsert(key, prep_res.Value(), fx.store->FlushGen(),
                                                   fx.store->SmcWriteSeq());
    EXPECT_EQ(res.status, EmitStatus::INSERTED);
    return res.tb;
  };

  CachedTb* const tb_a = emit_tb(page0 + 0x00ULL, page0 + 0x10ULL);
  CachedTb* const tb_b = emit_tb(page0 + 0x10ULL, page0 + 0x20ULL);
  CachedTb* const tb_c = emit_tb(page1 + 0x00ULL, page1 + 0x10ULL);
  ASSERT_NE(tb_a, nullptr);
  ASSERT_NE(tb_b, nullptr);
  ASSERT_NE(tb_c, nullptr);

  const uint64_t gen = fx.store->FlushGen();

  // Cross-page direct chaining is strictly disallowed in shared SMP mode.
  ASSERT_TRUE(fx.store->ChainSamePage(*tb_a, 0U, *tb_c, gen).IsOk());
  EXPECT_EQ(fx.store->ChainCount(), 0U);

  // Stale flush generation is also ignored as a harmless no-op.
  ASSERT_TRUE(fx.store->ChainSamePage(*tb_a, 0U, *tb_b, gen + 1ULL).IsOk());
  EXPECT_EQ(fx.store->ChainCount(), 0U);

  // Same-page direct chaining succeeds and patch-owner lookup resolves `(tb_a, 0)`.
  ASSERT_TRUE(fx.store->ChainSamePage(*tb_a, 0U, *tb_b, gen).IsOk());
  EXPECT_EQ(fx.store->ChainCount(), 1U);

  // Re-chaining the exact same edge is a no-op and must not increment `ChainCount()`.
  ASSERT_TRUE(fx.store->ChainSamePage(*tb_a, 0U, *tb_b, gen).IsOk());
  EXPECT_EQ(fx.store->ChainCount(), 1U);

  const auto owner = fx.store->LookupPatchOwner(tb_a->code.exit_patch_addrs[0]);
  EXPECT_EQ(owner.first, tb_a);
  EXPECT_EQ(owner.second, 0U);

  // `InvalidatePhysPage(page0)` marks both TBs invalidated, unchains `tb_a -> tb_b`,
  // clears patch owners, preserves `CodeCacheUsed()` (no UAF for concurrent readers),
  // and leaves `tb_c` on `page1` untouched.
  const size_t used_before_inv = fx.store->CodeCacheUsed();
  const uint64_t inv_gen_before = fx.store->PageInvalidationGen();
  EXPECT_EQ(fx.store->InvalidatePhysPage(page0), 2U);
  EXPECT_TRUE(tb_a->IsInvalidated());
  EXPECT_TRUE(tb_b->IsInvalidated());
  EXPECT_FALSE(tb_c->IsInvalidated());
  EXPECT_EQ(fx.store->CodeCacheUsed(), used_before_inv);
  EXPECT_GT(fx.store->PageInvalidationGen(), inv_gen_before);
  EXPECT_EQ(fx.store->LookupPatchOwner(tb_a->code.exit_patch_addrs[0]).first, nullptr);
  EXPECT_EQ(fx.store->LiveTbCount(), 1U);
}

TEST(SharedTbStoreTest, TinyCacheExhaustionSignalsCacheFullAndFlushAllResets) {
  constexpr size_t kTinyCacheBytes = 4096U;
  StoreFixture fx(kTinyCacheBytes);
  ASSERT_NE(fx.store, nullptr);

  bool saw_full = false;
  for (uint64_t i = 0; i < 512U; ++i) {
    const Addr pc = kDramBase + 0x10000ULL + i * 4ULL;
    const IrBlock blk = fx.MakeDirectExitBlock(pc, pc + 4ULL);
    auto prep_res = fx.compiler_backend->CompileToBuffer(blk);
    ASSERT_TRUE(prep_res.IsOk());

    const TbKey key{pc, prism::GuestArch::RISCV64, prism::PrivBankIndex(PrivMode::MACHINE), 0U};
    const EmitResult res = fx.store->EmitAndInsert(key, prep_res.Value(), fx.store->FlushGen(),
                                                   fx.store->SmcWriteSeq());
    if (res.status == EmitStatus::CACHE_FULL) {
      saw_full = true;
      break;
    }
    ASSERT_EQ(res.status, EmitStatus::INSERTED);
  }
  ASSERT_TRUE(saw_full);

  const uint64_t gen_before = fx.store->FlushGen();
  const uint64_t seq_before = fx.store->SmcWriteSeq();
  fx.store->FlushAll();

  EXPECT_EQ(fx.store->CodeCacheUsed(), 0U);
  EXPECT_EQ(fx.store->LiveTbCount(), 0U);
  EXPECT_EQ(fx.store->FlushGen(), gen_before + 1ULL);
  EXPECT_EQ(fx.store->SmcWriteSeq(), seq_before + 1ULL);
  EXPECT_EQ(fx.store->FlushCount(), 1ULL);

  // Insertion works cleanly again after `FlushAll()`.
  const Addr pc = kDramBase + 0x20000ULL;
  const IrBlock blk = fx.MakeDirectExitBlock(pc, pc + 4ULL);
  auto prep_res = fx.compiler_backend->CompileToBuffer(blk);
  ASSERT_TRUE(prep_res.IsOk());
  const TbKey key{pc, prism::GuestArch::RISCV64, prism::PrivBankIndex(PrivMode::MACHINE), 0U};
  const EmitResult after =
      fx.store->EmitAndInsert(key, prep_res.Value(), fx.store->FlushGen(), fx.store->SmcWriteSeq());
  EXPECT_EQ(after.status, EmitStatus::INSERTED);
  ASSERT_NE(after.tb, nullptr);
}

TEST(SharedTbStoreTest, LocalVaddrCacheThreeBankIsolationAndInvalidatedFiltering) {
  LocalVaddrCache local;

  CachedTb tb_u{};
  tb_u.code.entry = reinterpret_cast<void*>(0x1000);
  CachedTb tb_s{};
  tb_s.code.entry = reinterpret_cast<void*>(0x2000);
  CachedTb tb_m{};
  tb_m.code.entry = reinterpret_cast<void*>(0x3000);

  constexpr uint64_t kSharedVa = 0x10000ULL;
  local.SetActivePriv(prism::PrivBankIndex(PrivMode::USER));
  local.BindVaddr(kSharedVa, tb_u);
  local.SetActivePriv(prism::PrivBankIndex(PrivMode::SUPERVISOR));
  local.BindVaddr(kSharedVa, tb_s);
  local.SetActivePriv(prism::PrivBankIndex(PrivMode::MACHINE));
  local.BindVaddr(kSharedVa, tb_m);

  // Each privilege bank maintains an independent vaddr map and inline JumpCache.
  local.SetActivePriv(prism::PrivBankIndex(PrivMode::USER));
  EXPECT_EQ(local.LookupVaddr(kSharedVa), &tb_u);
  EXPECT_EQ(local.JumpCacheData()[prism::JumpCacheIndex(kSharedVa)].tb_entry, tb_u.code.entry);

  local.SetActivePriv(prism::PrivBankIndex(PrivMode::SUPERVISOR));
  EXPECT_EQ(local.LookupVaddr(kSharedVa), &tb_s);
  EXPECT_EQ(local.JumpCacheData()[prism::JumpCacheIndex(kSharedVa)].tb_entry, tb_s.code.entry);

  local.SetActivePriv(prism::PrivBankIndex(PrivMode::MACHINE));
  EXPECT_EQ(local.LookupVaddr(kSharedVa), &tb_m);
  EXPECT_EQ(local.JumpCacheData()[prism::JumpCacheIndex(kSharedVa)].tb_entry, tb_m.code.entry);

  // Marking a shared TB invalidated immediately hides it from `LookupVaddr`
  // even before `FlushAll()` runs.
  tb_m.MarkInvalidated();
  EXPECT_EQ(local.LookupVaddr(kSharedVa), nullptr);

  // `FlushAll()` clears every bank's vaddr slots and inline `JumpCache`.
  local.FlushAll();
  EXPECT_EQ(local.VaddrFlushCount(), 1ULL);
  local.SetActivePriv(prism::PrivBankIndex(PrivMode::USER));
  EXPECT_EQ(local.LookupVaddr(kSharedVa), nullptr);
  EXPECT_EQ(local.JumpCacheData()[prism::JumpCacheIndex(kSharedVa)].vaddr,
            prism::kInvalidJumpVaddr);
  local.SetActivePriv(prism::PrivBankIndex(PrivMode::SUPERVISOR));
  EXPECT_EQ(local.LookupVaddr(kSharedVa), nullptr);
}

TEST(SharedTbStoreTest, HeterogeneousIsaProfileIsolationAndSharedPageInvalidation) {
  StoreFixture fx;
  ASSERT_NE(fx.store, nullptr);

  const Addr pc0 = kDramBase + 0x200ULL;
  const IrBlock e51_block = fx.MakeDirectExitBlock(pc0, pc0 + 4ULL, /*pcrel=*/false);
  const IrBlock u54_block = fx.MakeDirectExitBlock(pc0, pc0 + 8ULL, /*pcrel=*/false);

  auto e51_prep = fx.compiler_backend->CompileToBuffer(e51_block);
  auto u54_prep = fx.compiler_backend->CompileToBuffer(u54_block);
  ASSERT_TRUE(e51_prep.IsOk());
  ASSERT_TRUE(u54_prep.IsOk());

  prism::TbSpecFlags e51_spec{};
  e51_spec.isa_profile = 0U;  // E51 monitor profile
  prism::TbSpecFlags u54_spec{};
  u54_spec.isa_profile = 1U;  // U54 application profile

  const TbKey e51_key{pc0, prism::GuestArch::RISCV64, prism::PrivBankIndex(PrivMode::MACHINE),
                      e51_spec.ToRaw()};
  const TbKey u54_key{pc0, prism::GuestArch::RISCV64, prism::PrivBankIndex(PrivMode::MACHINE),
                      u54_spec.ToRaw()};
  ASSERT_NE(e51_key, u54_key);

  const uint64_t gen = fx.store->FlushGen();
  const uint64_t smc_seq = fx.store->SmcWriteSeq();

  const EmitResult e51_res = fx.store->EmitAndInsert(e51_key, e51_prep.Value(), gen, smc_seq);
  const EmitResult u54_res = fx.store->EmitAndInsert(u54_key, u54_prep.Value(), gen, smc_seq);
  ASSERT_EQ(e51_res.status, EmitStatus::INSERTED);
  ASSERT_EQ(u54_res.status, EmitStatus::INSERTED);
  EXPECT_NE(e51_res.tb, u54_res.tb);
  EXPECT_EQ(fx.store->LiveTbCount(), 2U);

  // Each profile looks up strictly its own compiled TB at the identical `(paddr, priv)`.
  EXPECT_EQ(fx.store->LookupPhys(e51_key, pc0, /*allow_pcrel=*/false), e51_res.tb);
  EXPECT_EQ(fx.store->LookupPhys(u54_key, pc0, /*allow_pcrel=*/false), u54_res.tb);

  // Physical-page SMC invalidation evicts BOTH profiles cleanly in one sweep.
  EXPECT_EQ(fx.store->InvalidatePhysPage(kDramBase), 2U);
  EXPECT_EQ(fx.store->LiveTbCount(), 0U);
  EXPECT_EQ(fx.store->LookupPhys(e51_key, pc0, /*allow_pcrel=*/false), nullptr);
  EXPECT_EQ(fx.store->LookupPhys(u54_key, pc0, /*allow_pcrel=*/false), nullptr);
}

TEST(SharedTbStoreTest, GuestArchSeparatesTbKeysAtIdenticalPhysPcAndPrivBank) {
  if (!prism::HostHasJitBackend()) {
    GTEST_SKIP() << "Host architecture has no native JIT backend";
  }

  StoreFixture fx;
  const Addr pc0 = kDramBase + 0x400ULL;
  const IrBlock rv_block = fx.MakeDirectExitBlock(pc0, pc0 + 4ULL, /*pcrel=*/false);
  const IrBlock arm_block = fx.MakeDirectExitBlock(pc0, pc0 + 8ULL, /*pcrel=*/false);

  auto rv_prep = fx.compiler_backend->CompileToBuffer(rv_block);
  auto arm_prep = fx.compiler_backend->CompileToBuffer(arm_block);
  ASSERT_TRUE(rv_prep.IsOk());
  ASSERT_TRUE(arm_prep.IsOk());

  const TbKey rv_key{pc0, prism::GuestArch::RISCV64, prism::kPrivBankSupervisor, 0U};
  const TbKey arm_key{pc0, prism::GuestArch::AARCH64, prism::kPrivBankSupervisor, 0U};
  ASSERT_NE(rv_key, arm_key);

  const uint64_t gen = fx.store->FlushGen();
  const uint64_t smc_seq = fx.store->SmcWriteSeq();
  const EmitResult rv_res = fx.store->EmitAndInsert(rv_key, rv_prep.Value(), gen, smc_seq);
  const EmitResult arm_res = fx.store->EmitAndInsert(arm_key, arm_prep.Value(), gen, smc_seq);
  ASSERT_EQ(rv_res.status, EmitStatus::INSERTED);
  ASSERT_EQ(arm_res.status, EmitStatus::INSERTED);
  EXPECT_NE(rv_res.tb, arm_res.tb);
  EXPECT_EQ(fx.store->LookupPhys(rv_key, pc0, /*allow_pcrel=*/false), rv_res.tb);
  EXPECT_EQ(fx.store->LookupPhys(arm_key, pc0, /*allow_pcrel=*/false), arm_res.tb);
}

TEST(SharedTbStoreTest, LocalVaddrCacheVaHalfFilterAndSparseJumpCacheClear) {
  prism::LocalVaddrCache cache;
  prism::CachedTb tb_hi{};
  tb_hi.code.entry = reinterpret_cast<void*>(0x1000);
  prism::CachedTb tb_lo{};
  tb_lo.code.entry = reinterpret_cast<void*>(0x2000);

  // 1. Bind many high-half kernel pages in `SUPERVISOR` so its bloom filter
  //    gets densely populated, then verify a low-half user `FlushPageBanks`
  //    NEVER falsely flushes `SUPERVISOR` (VA-half gate eliminates false hits).
  cache.SetActivePriv(prism::kPrivBankSupervisor);
  for (uint64_t i = 0; i < 64U; ++i) {
    const uint64_t hi_va = 0xFFFF'FFC0'8000'0000ULL + (i << 12);
    cache.BindVaddr(hi_va, tb_hi, /*is_global=*/true);
  }
  cache.SetActivePriv(prism::kPrivBankUser);
  const uint64_t lo_va = 0x0000'0000'0001'0000ULL;
  cache.BindVaddr(lo_va, tb_lo, /*is_global=*/false);

  const uint8_t mask = cache.FlushPageBanks(lo_va, /*napot_active=*/false, /*asid_scoped=*/false);
  EXPECT_EQ(mask, static_cast<uint8_t>(1U << prism::kPrivBankUser));
  EXPECT_EQ(cache.LookupVaddr(lo_va), nullptr);
  EXPECT_EQ(cache.JumpCacheData(prism::kPrivBankUser)[prism::JumpCacheIndex(lo_va)].vaddr,
            prism::kInvalidJumpVaddr);

  // `SUPERVISOR` remains completely intact.
  cache.SetActivePriv(prism::kPrivBankSupervisor);
  EXPECT_EQ(cache.LookupVaddr(0xFFFF'FFC0'8000'0000ULL), &tb_hi);

  // 2. Verify overflow (> 128 distinct slots) still clears every JumpCache slot.
  cache.SetActivePriv(prism::kPrivBankUser);
  for (uint64_t i = 0; i < 200U; ++i) {
    cache.BindVaddr(0x0000'0000'0010'0000ULL + i * 4ULL, tb_lo, /*is_global=*/false);
  }
  cache.ClearBank(prism::kPrivBankUser, /*reset_exec_tracking=*/true);
  const auto* jc = cache.JumpCacheData(prism::kPrivBankUser);
  for (size_t i = 0; i < prism::kJumpCacheSize; ++i) {
    EXPECT_EQ(jc[i].vaddr, prism::kInvalidJumpVaddr);
  }

  // 3. `ClearSpecVaddr(user_only=false, fp_only=true)` skips FP-free
  //    `SUPERVISOR` bank while clearing `USER` bank that bound an FP TB.
  prism::CachedTb tb_fp{};
  tb_fp.code.entry = reinterpret_cast<void*>(0x3000);
  tb_fp.code.uses_fp = true;
  cache.SetActivePriv(prism::kPrivBankUser);
  cache.BindVaddr(lo_va, tb_fp, /*is_global=*/false);

  cache.ClearSpecVaddr(/*user_only=*/false, /*fp_only=*/true);
  EXPECT_EQ(cache.LookupVaddr(lo_va), nullptr);
  cache.SetActivePriv(prism::kPrivBankSupervisor);
  EXPECT_EQ(cache.LookupVaddr(0xFFFF'FFC0'8000'0000ULL), &tb_hi);
}

}  // namespace
