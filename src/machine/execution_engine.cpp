// =============================================================================
// machine/execution_engine.cpp — Arch-Neutral Host JIT & IR Execution Engines
// =============================================================================

#include "machine/execution_engine.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <utility>

#include <spdlog/logger.h>

#include "core/mmu/address_space.hpp"
#include "debug/disassembler.hpp"
#include "jit/backend/code_cache.hpp"
#include "jit/backend/jit_backend.hpp"
#include "jit/backend/jit_target.hpp"
#include "jit/backend/jit_trampoline.hpp"
#include "jit/backend/local_vaddr_cache.hpp"
#include "jit/backend/shared_tb_store.hpp"
#include "jit/backend/tb_cache.hpp"
#include "jit/backend/tb_types.hpp"
#include "jit/ir/ir_interpreter.hpp"
#include "jit/ir/ir_printer.hpp"
#include "machine/arch_cpu.hpp"
#include "machine/cpu_context.hpp"

namespace prism {
namespace {

constexpr uint32_t kMaxJitHopsPerSlice = 256U;

// RAII guard toggling `ArchCpu::SetGuestDebugSingleStep` around a single-insn
// `RunIrBlock` execution so transient single-step state is always restored even
// on early returns or deferred post-access watchpoint replays.
class GuestDebugStepGuard {
 public:
  GuestDebugStepGuard(ArchCpu& arch, bool active) noexcept : arch_(arch), active_(active) {
    if (active_) {
      arch_.SetGuestDebugSingleStep(true);
    }
  }

  ~GuestDebugStepGuard() {
    if (active_) {
      arch_.SetGuestDebugSingleStep(false);
    }
  }

  GuestDebugStepGuard(const GuestDebugStepGuard&) = delete;
  GuestDebugStepGuard& operator=(const GuestDebugStepGuard&) = delete;

 private:
  ArchCpu& arch_;
  bool active_ = false;
};

// Translates and executes one flat-IR block on `ctx`, checking any armed
// architectural execute trigger BEFORE fetching/translating `pc`, replaying a
// deferred post-access guest data watchpoint as a single instruction (at most
// once, guarded by `is_debug_replay`), and delivering post-instruction guest
// debug exceptions or pending synchronous traps via `ctx.arch`.
// Returns `true` if a host GDB watchpoint stopped the block (consuming
// `cpu.debug_exit_pending` without touching `trap_pending` or invoking guest
// post-instruction debug hooks).
bool RunIrInterpBlock(CpuContext& ctx, const ExecutionOptions& opts,
                      const std::unordered_set<Addr>* breakpoints, uint32_t max_insns_override,
                      bool is_debug_replay = false) {
  if (ctx.arch->CheckAndDeliverExecTrigger(ctx, opts.trace_trap, opts.logger.get())) {
    return false;
  }

  const auto* active_bps =
      (breakpoints != nullptr && !breakpoints->empty()) ? breakpoints : nullptr;
  const IrBlock block =
      ctx.arch->TranslateBlock(ctx, ctx.cpu.pc, active_bps, max_insns_override, /*spec_flags=*/0U);

  if (opts.dump_ir && opts.logger != nullptr) {
    opts.logger->info("[ir] cpu={} pc=0x{:x}\n{}", ctx.cpu_id, block.start_pc, PrintIr(block));
  }
  if (opts.trace_tb && opts.logger != nullptr) {
    opts.logger->info("[tb] cpu={} ir-interp pc=0x{:x} priv={} insns={}", ctx.cpu_id,
                      block.start_pc, ctx.arch->PrivModeLabel(ctx.cpu), block.guest_insn_count);
  }

  ctx.cpu.pc_page_base = ctx.cpu.pc & ~kPageMask;
  {
    const GuestDebugStepGuard debug_step_guard(*ctx.arch, max_insns_override == 1U);
    RunIrBlock(block, ctx.cpu, ctx.arch->IrHooks());
  }

  if (ctx.cpu.debug_exit_pending) {
    // Host GDB watchpoint fired pre-access: consume `debug_exit_pending`
    // cleanly so no caller observes an armed abort flag, leaving architectural
    // `trap_pending`, `pending_trap`, and guest post-insn debug untouched.
    ctx.cpu.debug_exit_pending = false;
    return true;
  }

  if (ctx.cpu.trap_pending) {
    if (!is_debug_replay && ctx.arch->NeedsPostAccessDebugReplay(ctx.cpu)) {
      ctx.cpu.trap_pending = false;
      ctx.cpu.pending_trap = {};
      return RunIrInterpBlock(ctx, opts, breakpoints, /*max_insns_override=*/1U,
                              /*is_debug_replay=*/true);
    }

    const TrapCause trap = ctx.cpu.pending_trap;
    ctx.cpu.trap_pending = false;
    ctx.cpu.pending_trap = {};
    (void)ctx.arch->CheckAndDeliverPostInsnDebug(ctx, /*retired_without_trap=*/false,
                                                 opts.trace_trap, opts.logger.get());
    ctx.arch->DeliverPendingTrap(ctx, trap, opts.trace_trap, opts.logger.get());
    return false;
  }

  if (ctx.arch->CheckAndDeliverPostInsnDebug(ctx, /*retired_without_trap=*/true, opts.trace_trap,
                                             opts.logger.get())) {
    ctx.cpu.exec_budget = 0;
  }

  return false;
}

// Reference flat-IR interpreter execution engine (`--exec ir-interp`).
class IrInterpExecutionEngine final : public ExecutionEngine {
 public:
  explicit IrInterpExecutionEngine(ExecutionOptions opts) : opts_(std::move(opts)) {}

  Result<SliceOutcome> RunSlice(CpuContext& ctx, uint64_t slice_budget,
                                const std::unordered_set<Addr>* breakpoints) override {
    // Clamp single-block translation to `slice_budget` when bounded so
    // `--max-insns` never overshoots in `ir-interp` mode while keeping single-TB
    // responsiveness for timers, WFI, and debugger stops unchanged.
    uint32_t max_insns = ctx.arch->MaxTbInsns();
    if (slice_budget > 0ULL && slice_budget < static_cast<uint64_t>(max_insns)) {
      max_insns = static_cast<uint32_t>(slice_budget);
    }

    // When an architectural execute trigger covers the current 4 KiB page on
    // this CPU, single-step instructions so every PC on the page is checked
    // before executing.
    if (ctx.arch->HasExecTriggerOnPage(ctx.cpu, ctx.cpu.pc)) {
      max_insns = 1U;
    }

    const bool hit_watch = RunIrInterpBlock(ctx, opts_, breakpoints, max_insns);
    return SliceOutcome{
        .hit_breakpoint = false,
        .hit_watchpoint = hit_watch,
        .max_expected_insns = max_insns,
    };
  }

  bool StepOne(CpuContext& ctx, const std::unordered_set<Addr>* breakpoints) override {
    return RunIrInterpBlock(ctx, opts_, breakpoints, /*max_insns_override=*/1U);
  }

 private:
  ExecutionOptions opts_;
};

// Direct-branch hotness filter entry shared by both single-CPU and SMP JIT
// policies so cold one-shot edges never pay W^X toggles or lock contention.
struct EdgeHotEntry {
  uintptr_t slot_addr = 0;
  uint64_t flush_gen = 0;
  uint64_t vflush_gen = 0;
  uint32_t hits = 0;
};

constexpr size_t kEdgeHotSize = 4096;
constexpr size_t kEdgeHotMask = kEdgeHotSize - 1U;

// Byte-granular avalanche hash so 1-byte aligned x86_64 patch slots distribute
// uniformly across `edge_hot_`.
size_t EdgeHotIndex(uintptr_t slot_val) noexcept {
  const uint64_t slot_mixed =
      static_cast<uint64_t>(slot_val) ^ (static_cast<uint64_t>(slot_val) >> 16);
  return static_cast<size_t>(((slot_mixed * 0x9e3779b97f4a7c15ULL) >> 52) & kEdgeHotMask);
}

// Coherent snapshot of cache invalidation epochs captured around
// `trampoline_.Enter(...)` so direct chaining and `next_tb` handoff never act
// on stale `CachedTb*` pointers after a flush, TLB invalidation, or SMC shootdown.
struct EpochSnapshot {
  uint64_t flush_gen = 0;
  uint64_t vflush_gen = 0;
  uint64_t page_inv_gen = 0;

  bool operator==(const EpochSnapshot&) const noexcept = default;
};

// Immutable bundle of per-call resolution dependencies passed to
// `ResolveTbFrontend(...)` and `StorePolicy::ResolveMiss(...)`.
struct TbResolveContext {
  CpuContext& cpu_ctx;
  JitBackend& backend;
  const ExecutionOptions& opts;
  const ExecutionCallbacks& callbacks;
  const std::unordered_set<Addr>* breakpoints;

  [[nodiscard]] const std::unordered_set<Addr>* ActiveBreakpoints() const noexcept {
    return (breakpoints != nullptr && !breakpoints->empty()) ? breakpoints : nullptr;
  }
};

// Optionally disassembles and logs a newly materialized host TB when
// `--dump-asm` is enabled.
Status MaybeDumpHostAsm(const TbResolveContext& rctx, Addr pc, const CompiledTb& compiled) {
  if (!rctx.opts.dump_asm || rctx.opts.logger == nullptr) {
    return Status::Ok();
  }

  auto asm_res = Disassembler::DisassembleHost(
      rctx.backend.Arch(), static_cast<const uint8_t*>(compiled.entry), compiled.code_size,
      reinterpret_cast<uint64_t>(compiled.entry));
  if (!asm_res.IsOk()) {
    return asm_res.GetStatus();
  }

  rctx.opts.logger->info("[asm] cpu={} pc=0x{:x}\n{}", rctx.cpu_ctx.cpu_id, pc, asm_res.Value());
  return Status::Ok();
}

// Output of `ResolveTbFrontend(...)` pairing arch-specific `TbFetchResult` with
// the normalized multi-arch `TbKey`.
struct ResolvedTbFrontend {
  TbFetchResult fetch{};
  TbKey key{};
};

// Delegates instruction-fetch translation, SMP code-page ordering, straddle
// handling, and specialization flag capture to `cpu_ctx.arch->PrepareTbFetch(...)`,
// then constructs the arch-neutral `TbKey`.
ResolvedTbFrontend ResolveTbFrontend(const TbResolveContext& rctx, Addr pc,
                                     bool mark_before_lookup) {
  CpuContext& ctx = rctx.cpu_ctx;
  const bool has_bps = (rctx.ActiveBreakpoints() != nullptr);

  TbFetchResult fetch = ctx.arch->PrepareTbFetch(ctx, pc, has_bps, rctx.opts.isa_profile,
                                                 mark_before_lookup, rctx.callbacks.mark_code_page,
                                                 rctx.opts.trace_trap, rctx.opts.logger.get());
  if (fetch.outcome != TbFetchResult::Outcome::READY) {
    return ResolvedTbFrontend{.fetch = fetch};
  }

  const TbKey key{
      .phys_pc = fetch.phys_pc,
      .arch = ctx.arch->Arch(),
      .priv_bank = ctx.arch->ActivePrivBank(ctx.cpu),
      .flags = fetch.spec_flags,
      .phys_page1 = fetch.phys_page1,
  };
  return ResolvedTbFrontend{.fetch = fetch, .key = key};
}

// Executes a single instruction via the IR interpreter when `PrepareTbFetch`
// reports a non-cacheable fetch (e.g., sub-page PMP or non-DRAM DAX window),
// propagating any pre-access GDB watchpoint hit back to `RunSlice`.
void HandleNonCacheableFallback(const TbResolveContext& rctx, Addr pc, bool& hit_watch_out) {
  rctx.cpu_ctx.cpu.pc = pc;
  hit_watch_out =
      RunIrInterpBlock(rctx.cpu_ctx, rctx.opts, rctx.breakpoints, /*max_insns_override=*/1U);
}

// Single-CPU (private `CodeCache` + `TbCache`) store policy for
// `JitExecutionEngine<PrivateTbPolicy>`. Zero locks, zero virtual dispatch,
// supports both `SAME_PAGE` (threshold 2) and `CROSS_PAGE` (threshold 4)
// direct chaining.
class PrivateTbPolicy {
 public:
  static constexpr bool kAbortOnSafepoint = false;

  PrivateTbPolicy(JitBackend& backend, CodeCache cache, ExecStats* stats)
      : code_cache_(std::move(cache)), tb_cache_(code_cache_, backend, stats) {}

  bool SyncBeforeHop() noexcept { return false; }
  void SyncBeforeResolve(CpuContext& /*ctx*/, const ExecutionCallbacks& /*callbacks*/) noexcept {}
  CachedTb* LookupVaddr(Addr pc) noexcept { return tb_cache_.LookupVaddr(pc); }
  void UpdateJumpCache(Addr pc, const CachedTb& tb) noexcept { tb_cache_.UpdateJumpCache(pc, tb); }
  void SetActivePriv(uint8_t priv_bank) noexcept { tb_cache_.SetActivePriv(priv_bank); }
  JumpCacheEntry* JumpCacheData() noexcept { return tb_cache_.JumpCacheData(); }
  void OnInvalidatePhysPage(Addr page_base) { (void)tb_cache_.InvalidatePhysPage(page_base); }
  void OnFlushAll() { tb_cache_.FlushAll(); }
  void OnFlushVaddr() { tb_cache_.FlushVaddrCache(); }
  void OnFlushNonGlobalVaddr() { tb_cache_.FlushNonGlobalVaddrCache(); }
  void OnFlushLowHalfNonGlobalVaddr() { tb_cache_.FlushLowHalfNonGlobalVaddrCache(); }
  void OnFlushSpecVaddr(bool user_only, bool fp_only) {
    tb_cache_.FlushSpecVaddrCache(user_only, fp_only);
  }
  void OnFlushVaddrPage(Addr vaddr, uint8_t inv_page_shift, bool asid_scoped) {
    tb_cache_.FlushVaddrPage(vaddr, inv_page_shift, asid_scoped);
  }

  EpochSnapshot CaptureEpoch() const noexcept {
    return EpochSnapshot{
        .flush_gen = tb_cache_.FlushCount(),
        .vflush_gen = tb_cache_.VaddrFlushCount(),
        .page_inv_gen = tb_cache_.PageInvalidationCount(),
    };
  }

  Result<CachedTb*> ResolveMiss(const TbResolveContext& rctx, Addr pc, bool& hit_watch_out) {
    CpuContext& ctx = rctx.cpu_ctx;
    const auto* bps = rctx.ActiveBreakpoints();

    ResolvedTbFrontend fe = ResolveTbFrontend(rctx, pc, /*mark_before_lookup=*/false);
    if (fe.fetch.outcome == TbFetchResult::Outcome::TRAP_DELIVERED) {
      return static_cast<CachedTb*>(nullptr);
    }
    if (fe.fetch.outcome == TbFetchResult::Outcome::NON_CACHEABLE_FALLBACK) {
      HandleNonCacheableFallback(rctx, pc, hit_watch_out);
      return static_cast<CachedTb*>(nullptr);
    }

    if (CachedTb* phys_hit = tb_cache_.LookupPhys(fe.key)) {
      if (fe.fetch.allow_pcrel || phys_hit->code.start_pc == pc) {
        tb_cache_.BindVaddr(pc, *phys_hit, fe.fetch.is_global, fe.fetch.is_superpage,
                            fe.fetch.superpage_shift);
        return phys_hit;
      }
    }

    // Non-straddle starts defer `mark_code_page` until a physical-cache miss
    // (straddle starts were already marked inside `PrepareTbFetch`).
    if (!fe.fetch.is_straddle && rctx.callbacks.mark_code_page) {
      rctx.callbacks.mark_code_page(ctx, fe.fetch.phys_pc);
    }

    IrBlock block = ctx.arch->TranslateBlock(ctx, pc, bps, 0U, fe.fetch.spec_flags);
    if (rctx.opts.dump_ir && rctx.opts.logger != nullptr) {
      rctx.opts.logger->info("[ir] cpu={} pc=0x{:x}\n{}", ctx.cpu_id, pc, PrintIr(block));
    }

    auto compiled_res = rctx.backend.Compile(block, code_cache_);
    if (!compiled_res.IsOk()) {
      return compiled_res.GetStatus();
    }
    CompiledTb compiled = compiled_res.Value();

    if (compiled.entry == nullptr) {
      // `CodeCache` is full: flushing clears this CPU's code-page bits, so we
      // MUST re-run `ResolveTbFrontend(..., mark_before_lookup=true)` to
      // re-mark page(s) and re-translate fresh IR rather than compiling stale bytes.
      tb_cache_.FlushAll();
      if (rctx.callbacks.clear_all_code_pages) {
        rctx.callbacks.clear_all_code_pages(ctx);
      }

      fe = ResolveTbFrontend(rctx, pc, /*mark_before_lookup=*/true);
      if (fe.fetch.outcome == TbFetchResult::Outcome::TRAP_DELIVERED) {
        return static_cast<CachedTb*>(nullptr);
      }
      if (fe.fetch.outcome == TbFetchResult::Outcome::NON_CACHEABLE_FALLBACK) {
        HandleNonCacheableFallback(rctx, pc, hit_watch_out);
        return static_cast<CachedTb*>(nullptr);
      }

      block = ctx.arch->TranslateBlock(ctx, pc, bps, 0U, fe.fetch.spec_flags);
      compiled_res = rctx.backend.Compile(block, code_cache_);
      if (!compiled_res.IsOk()) {
        return compiled_res.GetStatus();
      }
      compiled = compiled_res.Value();
      if (compiled.entry == nullptr) {
        return Status::Error(ErrorCode::JIT_ERROR,
                             "JitExecutionEngine::ResolveTb: CodeCache too small for single TB");
      }
    }

    ++ctx.stats.tbs_compiled;
    const Status asm_st = MaybeDumpHostAsm(rctx, pc, compiled);
    if (!asm_st.IsOk()) {
      return asm_st;
    }

    return tb_cache_.Insert(fe.key, pc, compiled, fe.fetch.is_global, fe.fetch.is_superpage,
                            fe.fetch.superpage_shift);
  }

  Status TryChainEdge(void* exit_slot, const CachedTb& target_tb, const EpochSnapshot& saved_epoch,
                      std::array<EdgeHotEntry, kEdgeHotSize>& edge_hot) {
    const auto [owner_tb, owner_slot] = tb_cache_.LookupPatchOwner(exit_slot);
    if (owner_tb == nullptr) {
      return Status::Ok();
    }

    const TbChainKind chain_kind = ClassifyTbChain(*owner_tb, target_tb);
    if (chain_kind == TbChainKind::DISALLOWED) {
      return Status::Ok();
    }

    // Defer direct-branch patching so one-shot cold edges during boot never pay
    // W^X toggles, I-cache invalidation, and patch-graph bookkeeping overhead.
    // Same-page edges chain on hit >= 2; cross-page edges chain on hit >= 4
    // within the same vaddr epoch.
    const bool cross_page = (chain_kind == TbChainKind::CROSS_PAGE);
    const uintptr_t slot_val = reinterpret_cast<uintptr_t>(exit_slot);
    auto& hot = edge_hot[EdgeHotIndex(slot_val)];
    const bool epoch_match = (hot.slot_addr == slot_val && hot.flush_gen == saved_epoch.flush_gen &&
                              (!cross_page || hot.vflush_gen == saved_epoch.vflush_gen));
    if (epoch_match) {
      ++hot.hits;
    } else {
      hot = {slot_val, saved_epoch.flush_gen, saved_epoch.vflush_gen, 1U};
    }

    const uint32_t threshold = cross_page ? 4U : 2U;
    if (hot.hits >= threshold) {
      return tb_cache_.Chain(*owner_tb, owner_slot, target_tb);
    }
    return Status::Ok();
  }

 private:
  CodeCache code_cache_;
  TbCache tb_cache_;
};

// Multi-CPU (`--smp > 1`) store policy backed by a machine-wide thread-safe
// `SharedTbStore` and a CPU-private lock-free 3-bank `LocalVaddrCache`.
// Compiles new TBs into thread-private scratch outside shared locks, permits
// atomic `SAME_PAGE` direct chaining only, and cooperates with global safepoint
// flushes on `CodeCache` exhaustion.
class SharedTbPolicy {
 public:
  static constexpr bool kAbortOnSafepoint = true;

  SharedTbPolicy(JitBackend& /*backend*/, SharedTbStore& shared_store)
      : shared_store_(shared_store), seen_flush_gen_(shared_store.FlushGen()) {}

  // Synchronizes this CPU's private `LocalVaddrCache` whenever a global
  // `SharedTbStore::FlushAll()` advanced `FlushGen()`.
  bool SyncBeforeHop() noexcept {
    const uint64_t current = shared_store_.FlushGen();
    if (seen_flush_gen_ != current) {
      local_vaddr_.FlushAll();
      seen_flush_gen_ = current;
      return true;
    }
    return false;
  }

  void SyncBeforeResolve(CpuContext& ctx, const ExecutionCallbacks& callbacks) {
    if (ctx.has_pending_smc.load(std::memory_order_acquire) && callbacks.drain_pending_smc) {
      callbacks.drain_pending_smc(ctx);
    }
    (void)SyncBeforeHop();
  }

  CachedTb* LookupVaddr(Addr pc) noexcept { return local_vaddr_.LookupVaddr(pc); }
  void UpdateJumpCache(Addr pc, const CachedTb& tb) noexcept {
    local_vaddr_.UpdateJumpCache(pc, tb);
  }
  void SetActivePriv(uint8_t priv_bank) noexcept { local_vaddr_.SetActivePriv(priv_bank); }
  JumpCacheEntry* JumpCacheData() noexcept { return local_vaddr_.JumpCacheData(); }
  void OnFlushVaddr() { local_vaddr_.FlushAll(); }
  void OnFlushNonGlobalVaddr() { (void)local_vaddr_.FlushNonGlobal(); }
  void OnFlushLowHalfNonGlobalVaddr() { (void)local_vaddr_.FlushLowHalfNonGlobal(); }
  void OnFlushSpecVaddr(bool user_only, bool fp_only) {
    local_vaddr_.ClearSpecVaddr(user_only, fp_only);
  }
  void OnFlushVaddrPage(Addr vaddr, uint8_t inv_page_shift, bool asid_scoped) {
    (void)local_vaddr_.FlushPageBanks(vaddr, inv_page_shift, asid_scoped);
  }

  void OnInvalidatePhysPage(Addr /*page_base*/) {
    // `SharedTbStore::InvalidatePhysPage()` already ran once globally inside
    // `SmpCoordinator::BroadcastCodePageWrite()`; each CPU only needs to flush
    // its private lock-free `LocalVaddrCache`.
    local_vaddr_.FlushAll();
  }

  void OnFlushAll() {
    local_vaddr_.FlushAll();
    seen_flush_gen_ = shared_store_.FlushGen();
  }

  EpochSnapshot CaptureEpoch() const noexcept {
    return EpochSnapshot{
        .flush_gen = shared_store_.FlushGen(),
        .vflush_gen = local_vaddr_.VaddrFlushCount(),
        .page_inv_gen = shared_store_.PageInvalidationGen(),
    };
  }

  Result<CachedTb*> ResolveMiss(const TbResolveContext& rctx, Addr pc, bool& hit_watch_out) {
    CpuContext& ctx = rctx.cpu_ctx;
    const auto* bps = rctx.ActiveBreakpoints();

    for (;;) {
      if (rctx.callbacks.should_stop && rctx.callbacks.should_stop()) {
        return static_cast<CachedTb*>(nullptr);
      }

      SyncBeforeResolve(ctx, rctx.callbacks);

      const ResolvedTbFrontend fe = ResolveTbFrontend(rctx, pc, /*mark_before_lookup=*/true);
      if (fe.fetch.outcome == TbFetchResult::Outcome::TRAP_DELIVERED) {
        return static_cast<CachedTb*>(nullptr);
      }
      if (fe.fetch.outcome == TbFetchResult::Outcome::NON_CACHEABLE_FALLBACK) {
        HandleNonCacheableFallback(rctx, pc, hit_watch_out);
        return static_cast<CachedTb*>(nullptr);
      }

      // Capture `(FlushGen, SmcWriteSeq)` AFTER marking this CPU's code-page
      // bit(s) inside `ResolveTbFrontend` and BEFORE probing `SharedTbStore` or
      // translating guest bytes so any concurrent SMC write or `FlushAll()`
      // rejects stale code in `EmitAndInsert()`.
      const uint64_t expected_flush_gen = shared_store_.FlushGen();
      const uint64_t expected_smc_seq = shared_store_.SmcWriteSeq();

      // Fast shared hit: reuse code compiled by any CPU with zero translation
      // or codegen overhead.
      if (CachedTb* const phys_hit = shared_store_.LookupPhys(fe.key, pc, fe.fetch.allow_pcrel)) {
        local_vaddr_.BindVaddr(pc, *phys_hit, fe.fetch.is_global, fe.fetch.is_superpage,
                               fe.fetch.superpage_shift);
        return phys_hit;
      }

      // Lock-free parallel compilation into this CPU's private backend buffer.
      IrBlock block = ctx.arch->TranslateBlock(ctx, pc, bps, 0U, fe.fetch.spec_flags);
      if (rctx.opts.dump_ir && rctx.opts.logger != nullptr) {
        rctx.opts.logger->info("[ir] cpu={} pc=0x{:x}\n{}", ctx.cpu_id, pc, PrintIr(block));
      }

      auto prep_res = rctx.backend.CompileToBuffer(block);
      if (!prep_res.IsOk()) {
        return prep_res.GetStatus();
      }
      const PreparedTb& prepared = prep_res.Value();

      const EmitResult emit_res =
          shared_store_.EmitAndInsert(fe.key, prepared, expected_flush_gen, expected_smc_seq);

      if (emit_res.status == EmitStatus::INSERTED) {
        ++ctx.stats.tbs_compiled;
        const Status asm_st = MaybeDumpHostAsm(rctx, pc, emit_res.tb->code);
        if (!asm_st.IsOk()) {
          return asm_st;
        }
        local_vaddr_.BindVaddr(pc, *emit_res.tb, fe.fetch.is_global, fe.fetch.is_superpage,
                               fe.fetch.superpage_shift);
        return emit_res.tb;
      }

      if (emit_res.status == EmitStatus::HIT_EXISTING) {
        local_vaddr_.BindVaddr(pc, *emit_res.tb, fe.fetch.is_global, fe.fetch.is_superpage,
                               fe.fetch.superpage_shift);
        return emit_res.tb;
      }

      if (emit_res.status == EmitStatus::RETRY_STALE) {
        continue;
      }

      // `EmitStatus::CACHE_FULL`: fail fast if even an empty shared `CodeCache`
      // cannot fit this single TB; otherwise coordinate a global safepoint reset
      // and retry with freshly marked code pages.
      if (prepared.bytes.size() > shared_store_.CodeCacheCapacity() ||
          shared_store_.CodeCacheUsed() == 0U) {
        return Status::Error(
            ErrorCode::JIT_ERROR,
            "SharedJitExecutionEngine::ResolveTb: shared CodeCache too small for single TB");
      }

      if (rctx.callbacks.request_shared_flush) {
        rctx.callbacks.request_shared_flush(ctx);
      }
      local_vaddr_.FlushAll();
      seen_flush_gen_ = shared_store_.FlushGen();
    }
  }

  Status TryChainEdge(void* exit_slot, const CachedTb& target_tb, const EpochSnapshot& saved_epoch,
                      std::array<EdgeHotEntry, kEdgeHotSize>& edge_hot) {
    // Only `SAME_PAGE` direct chaining is allowed in shared SMP mode so
    // `FlushVaddr()` stays 100% lock-free per CPU with zero cross-process
    // address-space aliasing hazards. Probe the CPU-private `edge_hot_` table
    // FIRST so cold edges and already-classified cross-page edges never acquire
    // `SharedTbStore::mu_` via `LookupPatchOwner()`.
    constexpr uint32_t kEdgeNotChainable = ~uint32_t{0};
    const uintptr_t slot_val = reinterpret_cast<uintptr_t>(exit_slot);
    auto& hot = edge_hot[EdgeHotIndex(slot_val)];
    if (hot.slot_addr != slot_val || hot.flush_gen != saved_epoch.flush_gen) {
      hot = {slot_val, saved_epoch.flush_gen, saved_epoch.vflush_gen, 1U};
      return Status::Ok();
    }

    if (hot.hits == kEdgeNotChainable) {
      return Status::Ok();
    }

    ++hot.hits;
    if (hot.hits < 2U) {
      return Status::Ok();
    }

    const auto [owner_tb, owner_slot] = shared_store_.LookupPatchOwner(exit_slot);
    if (owner_tb != nullptr && ClassifyTbChain(*owner_tb, target_tb) == TbChainKind::SAME_PAGE) {
      return shared_store_.ChainSamePage(*owner_tb, owner_slot, target_tb, saved_epoch.flush_gen);
    }

    // Cross-page or disallowed edge: cache classification in this flush epoch
    // so subsequent executions stay 100% lock-free.
    hot.hits = kEdgeNotChainable;
    return Status::Ok();
  }

 private:
  SharedTbStore& shared_store_;
  LocalVaddrCache local_vaddr_;
  uint64_t seen_flush_gen_ = 0;
};

// Host-agnostic, arch-neutral compile-time policy-parameterized JIT execution
// engine. Instantiated with `PrivateTbPolicy` (single-CPU) or `SharedTbPolicy`
// (`--smp > 1`) with zero virtual dispatch and zero runtime mode branching
// inside the 256-hop `RunSlice` hot loop.
template <typename StorePolicy>
class JitExecutionEngine final : public ExecutionEngine {
 public:
  template <typename... PolicyArgs>
  JitExecutionEngine(const JitTrampoline& trampoline, std::unique_ptr<JitBackend> backend,
                     ExecutionOptions opts, ExecutionCallbacks callbacks,
                     PolicyArgs&&... policy_args)
      : opts_(std::move(opts)),
        callbacks_(std::move(callbacks)),
        trampoline_(trampoline),
        backend_(std::move(backend)),
        policy_(*backend_, std::forward<PolicyArgs>(policy_args)...) {}

  void BindInitialContext(CpuContext& ctx) noexcept {
    policy_.SetActivePriv(ctx.arch->ActivePrivBank(ctx.cpu));
    ctx.cpu.jump_cache_ptr = policy_.JumpCacheData();
  }

  Result<SliceOutcome> RunSlice(CpuContext& ctx, uint64_t slice_budget,
                                const std::unordered_set<Addr>* breakpoints) override {
    const uint64_t capped_budget = std::min<uint64_t>(
        slice_budget, static_cast<uint64_t>(std::numeric_limits<int64_t>::max()));
    ctx.cpu.exec_budget = static_cast<int64_t>(capped_budget);

    const bool has_bps = (breakpoints != nullptr && !breakpoints->empty());
    bool hit_bp = false;
    bool hit_watch = false;
    CachedTb* next_tb = nullptr;

    for (uint32_t hop = 0; hop < kMaxJitHopsPerSlice; ++hop) {
      if ((callbacks_.should_stop && callbacks_.should_stop()) ||
          (callbacks_.safepoint_requested && callbacks_.safepoint_requested())) {
        break;
      }

      if (ctx.has_pending_smc.load(std::memory_order_acquire)) {
        if (callbacks_.drain_pending_smc) {
          callbacks_.drain_pending_smc(ctx);
        }
        next_tb = nullptr;
        if (ctx.cpu.exec_budget <= 0) {
          break;
        }
      }

      if (policy_.SyncBeforeHop()) {
        next_tb = nullptr;
      }

      if (has_bps && breakpoints->contains(ctx.cpu.pc)) {
        hit_bp = true;
        break;
      }

      // Per-CPU page-scoped single-step fallback for active architectural
      // execute triggers: guarantees exact pre-fetch breakpoint matching
      // without polluting TB/Jump caches.
      if (ctx.arch->HasExecTriggerOnPage(ctx.cpu, ctx.cpu.pc)) {
        next_tb = nullptr;
        const uint64_t instret_before = ctx.cpu.instret;
        if (RunIrInterpBlock(ctx, opts_, breakpoints, /*max_insns_override=*/1U)) {
          hit_watch = true;
          break;
        }
        if (ctx.cpu.instret == instret_before || ctx.arch->IsWfiRequested() ||
            ctx.cpu.exec_budget <= 0) {
          // A synchronous trap (including execute trigger or post-insn guest
          // debug exception), serializing helper, or WFI fired.
          break;
        }
        --ctx.cpu.exec_budget;
        if (ctx.cpu.exec_budget <= 0) {
          break;
        }
        continue;
      }

      if (next_tb != nullptr && next_tb->IsInvalidated()) {
        next_tb = nullptr;
      }

      CachedTb* tb = next_tb;
      next_tb = nullptr;
      if (tb == nullptr) {
        auto tb_res = ResolveTb(ctx, ctx.cpu.pc, breakpoints, hit_watch);
        if (!tb_res.IsOk()) {
          return tb_res.GetStatus();
        }
        tb = tb_res.Value();
      }
      if (tb == nullptr) {
        break;
      }

      if (opts_.trace_tb && opts_.logger != nullptr) {
        opts_.logger->info("[tb] cpu={} jit pc=0x{:x} priv={} insns={}", ctx.cpu_id, ctx.cpu.pc,
                           ctx.arch->PrivModeLabel(ctx.cpu), tb->code.guest_insns);
      }

      const EpochSnapshot saved_epoch = policy_.CaptureEpoch();

      // Anchor PC-relative TBs on the current 4 KiB virtual page base before entry.
      ctx.cpu.pc_page_base = ctx.cpu.pc & ~kPageMask;
      const Status enter_st = trampoline_.Enter(ctx.cpu, tb->code.entry);
      if (!enter_st.IsOk()) {
        return enter_st;
      }

      if (ctx.cpu.debug_exit_pending) {
        ctx.cpu.debug_exit_pending = false;
        hit_watch = true;
        break;
      }

      if (ctx.cpu.trap_pending) {
        if (ctx.arch->NeedsPostAccessDebugReplay(ctx.cpu)) {
          ctx.cpu.trap_pending = false;
          ctx.cpu.pending_trap = {};
          if (RunIrInterpBlock(ctx, opts_, breakpoints, /*max_insns_override=*/1U,
                               /*is_debug_replay=*/true)) {
            hit_watch = true;
          }
          break;
        }

        const TrapCause trap = ctx.cpu.pending_trap;
        ctx.cpu.trap_pending = false;
        ctx.cpu.pending_trap = {};
        ctx.arch->DeliverPendingTrap(ctx, trap, opts_.trace_trap, opts_.logger.get());
        break;
      }

      if (ctx.cpu.exit_reason == static_cast<uint64_t>(JitExitReason::DIRECT_UNCHAINED) &&
          ctx.cpu.exit_slot_addr != 0ULL) {
        // Stop before fetching/translating `next_pc` when the slice budget is
        // already exhausted (or a shared-store safepoint was requested) so
        // `max_insns`, `tohost`, and pending interrupts run before any
        // speculative fault can fire on `next_pc`.
        if (ctx.cpu.exec_budget <= 0) {
          break;
        }
        if constexpr (StorePolicy::kAbortOnSafepoint) {
          if (callbacks_.safepoint_requested && callbacks_.safepoint_requested()) {
            break;
          }
        }

        if (has_bps && breakpoints->contains(ctx.cpu.next_pc)) {
          // Never compile, cache, or direct-chain a TB starting at a breakpoint PC;
          // return cleanly to the dispatcher so the breakpoint fires before execution.
          hit_bp = true;
          break;
        }

        if (ctx.arch->HasExecTriggerOnPage(ctx.cpu, ctx.cpu.next_pc)) {
          // Never compile or direct-chain into an execute-trigger page;
          // loop back so the page-scoped single-step path handles `next_pc`.
          continue;
        }

        void* const exit_slot = reinterpret_cast<void*>(ctx.cpu.exit_slot_addr);

        auto target_res = ResolveTb(ctx, ctx.cpu.next_pc, breakpoints, hit_watch);
        if (!target_res.IsOk()) {
          return target_res.GetStatus();
        }
        CachedTb* const target_tb = target_res.Value();
        if (target_tb == nullptr) {
          break;
        }

        // Guard against stale patch-owner addresses if `trampoline_.Enter` or
        // `ResolveTb` triggered a cache flush, vaddr flush, or page invalidation.
        if (policy_.CaptureEpoch() == saved_epoch) {
          const Status chain_st =
              policy_.TryChainEdge(exit_slot, *target_tb, saved_epoch, edge_hot_);
          if (!chain_st.IsOk()) {
            return chain_st;
          }
        }

        if (ctx.cpu.exec_budget <= 0) {
          break;
        }
        if (policy_.CaptureEpoch() == saved_epoch && !target_tb->IsInvalidated() &&
            ctx.cpu.pc == ctx.cpu.next_pc) {
          next_tb = target_tb;
        }
        continue;
      }

      if (ctx.cpu.exit_reason == static_cast<uint64_t>(JitExitReason::INDIRECT_MISS) &&
          ctx.cpu.exec_budget > 0) {
        if constexpr (StorePolicy::kAbortOnSafepoint) {
          if (callbacks_.safepoint_requested && callbacks_.safepoint_requested()) {
            break;
          }
        }

        if (has_bps && breakpoints->contains(ctx.cpu.pc)) {
          hit_bp = true;
          break;
        }

        if (ctx.arch->HasExecTriggerOnPage(ctx.cpu, ctx.cpu.pc)) {
          // Do not install an execute-trigger page into `JumpCache`.
          continue;
        }

        auto target_res = ResolveTb(ctx, ctx.cpu.pc, breakpoints, hit_watch);
        if (!target_res.IsOk()) {
          return target_res.GetStatus();
        }
        CachedTb* const target_tb = target_res.Value();
        if (target_tb == nullptr) {
          break;
        }

        // Refresh the inline `JumpCache` slot even when `ResolveTb` hit
        // `vaddr_slots` after a prior direct-mapped `JumpCache` collision.
        policy_.UpdateJumpCache(ctx.cpu.pc, *target_tb);
        if (ctx.cpu.exec_budget > 0 && !target_tb->IsInvalidated()) {
          next_tb = target_tb;
        }
        continue;
      }

      // `BudgetExpired` (including serializing helpers that set `exec_budget = 0`).
      break;
    }

    // One JIT slice may execute up to `slice_budget + max_tb_insns` instructions
    // before the target TB's entry budget-expired check fires.
    return SliceOutcome{
        .hit_breakpoint = hit_bp,
        .hit_watchpoint = hit_watch,
        .max_expected_insns = slice_budget + ctx.arch->MaxTbInsns(),
    };
  }

  bool StepOne(CpuContext& ctx, const std::unordered_set<Addr>* breakpoints) override {
    return RunIrInterpBlock(ctx, opts_, breakpoints, /*max_insns_override=*/1U);
  }

  void InvalidatePhysPage(CpuContext& /*ctx*/, Addr page_base) override {
    policy_.OnInvalidatePhysPage(page_base);
  }

  void FlushAll(CpuContext& /*ctx*/) override { policy_.OnFlushAll(); }

  void FlushVaddr(CpuContext& /*ctx*/) override { policy_.OnFlushVaddr(); }

  void FlushNonGlobalVaddr(CpuContext& /*ctx*/) override { policy_.OnFlushNonGlobalVaddr(); }

  void FlushLowHalfNonGlobalVaddr(CpuContext& /*ctx*/) override {
    policy_.OnFlushLowHalfNonGlobalVaddr();
  }

  void FlushSpecVaddr(CpuContext& /*ctx*/, bool user_only, bool fp_only) override {
    policy_.OnFlushSpecVaddr(user_only, fp_only);
  }

  void FlushVaddrPage(CpuContext& /*ctx*/, Addr vaddr, uint8_t inv_page_shift,
                      bool asid_scoped) override {
    policy_.OnFlushVaddrPage(vaddr, inv_page_shift, asid_scoped);
  }

  void SyncPriv(CpuContext& ctx, uint8_t priv_bank) override {
    policy_.SetActivePriv(priv_bank);
    ctx.cpu.jump_cache_ptr = policy_.JumpCacheData();
  }

 private:
  Result<CachedTb*> ResolveTb(CpuContext& ctx, Addr pc, const std::unordered_set<Addr>* breakpoints,
                              bool& hit_watch_out) {
    hit_watch_out = false;

    policy_.SyncBeforeResolve(ctx, callbacks_);

    if (CachedTb* hit = policy_.LookupVaddr(pc)) {
      return hit;
    }

    const TbResolveContext rctx{
        .cpu_ctx = ctx,
        .backend = *backend_,
        .opts = opts_,
        .callbacks = callbacks_,
        .breakpoints = breakpoints,
    };
    return policy_.ResolveMiss(rctx, pc, hit_watch_out);
  }

  ExecutionOptions opts_;
  ExecutionCallbacks callbacks_;

  const JitTrampoline& trampoline_;
  std::unique_ptr<JitBackend> backend_;
  StorePolicy policy_;
  std::array<EdgeHotEntry, kEdgeHotSize> edge_hot_{};
};

}  // namespace

Result<std::unique_ptr<SharedTbStore>> CreateSharedTbStore(size_t capacity_bytes, AddressSpace& bus,
                                                           const JitSlowPathHelpers& helpers,
                                                           bool enable_inline_stats) {
  auto trampoline_res = GetSharedHostTrampoline();
  if (!trampoline_res.IsOk()) {
    return trampoline_res.GetStatus();
  }

  const size_t cache_bytes =
      (capacity_bytes > 0U) ? capacity_bytes : SharedTbStore::kDefaultCapacityBytes;
  auto cache_res = CodeCache::Create(cache_bytes);
  if (!cache_res.IsOk()) {
    return cache_res.GetStatus();
  }

  const JitBackendOptions backend_opts{
      .enable_inline_stats = enable_inline_stats,
      .verify_ir = false,
  };
  auto patch_backend_res = CreateHostJitBackend(*trampoline_res.Value(), helpers, backend_opts);
  if (!patch_backend_res.IsOk()) {
    return patch_backend_res.GetStatus();
  }

  return std::make_unique<SharedTbStore>(std::move(cache_res).Value(),
                                         std::move(patch_backend_res).Value(), bus);
}

Result<std::unique_ptr<ExecutionEngine>> CreateJitExecutionEngine(CpuContext& ctx,
                                                                  AddressSpace& /*bus*/,
                                                                  ExecutionOptions opts,
                                                                  ExecutionCallbacks callbacks,
                                                                  SharedTbStore* shared_store) {
  auto trampoline_res = GetSharedHostTrampoline();
  if (!trampoline_res.IsOk()) {
    return trampoline_res.GetStatus();
  }
  const JitTrampoline& shared_trampoline = *trampoline_res.Value();

  const JitBackendOptions backend_opts{
      .enable_inline_stats = opts.enable_inline_stats,
      .verify_ir = false,
  };
  auto backend_res =
      CreateHostJitBackend(shared_trampoline, ctx.arch->SlowPathHelpers(), backend_opts);
  if (!backend_res.IsOk()) {
    return backend_res.GetStatus();
  }

  if (shared_store != nullptr) {
    auto engine = std::make_unique<JitExecutionEngine<SharedTbPolicy>>(
        shared_trampoline, std::move(backend_res).Value(), std::move(opts), std::move(callbacks),
        *shared_store);
    engine->BindInitialContext(ctx);
    return std::unique_ptr<ExecutionEngine>(std::move(engine));
  }

  const size_t cache_bytes =
      (opts.code_cache_bytes > 0U) ? opts.code_cache_bytes : CodeCache::kDefaultCapacityBytes;
  auto cache_res = CodeCache::Create(cache_bytes);
  if (!cache_res.IsOk()) {
    return cache_res.GetStatus();
  }

  auto engine = std::make_unique<JitExecutionEngine<PrivateTbPolicy>>(
      shared_trampoline, std::move(backend_res).Value(), std::move(opts), std::move(callbacks),
      std::move(cache_res).Value(), &ctx.stats);
  engine->BindInitialContext(ctx);
  return std::unique_ptr<ExecutionEngine>(std::move(engine));
}

std::unique_ptr<ExecutionEngine> CreateIrInterpExecutionEngine(ExecutionOptions opts) {
  return std::make_unique<IrInterpExecutionEngine>(std::move(opts));
}

}  // namespace prism
