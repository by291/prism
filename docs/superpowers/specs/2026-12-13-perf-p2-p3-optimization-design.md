# P2 / P3 Performance Optimization Design Specification

**Date:** 2026-12-13
**Status:** Builder-Checked (Ready for User Approval)
**Target Baseline:** `HEAD` (`1064501`, macOS Apple Silicon ARM64, `RelWithDebInfo`) vs. `qemu-system-riscv64 11.1.4`

---

## 1. Intent & Measured Baseline

Close the final two open performance gaps in `docs/qemu-gaps.md` (`P2`: `10x e2fsck + mount + umount` and `P3`: `200x /bin/true` & `--smp 3` cold boot) so `prism-rv` achieves parity with or outperforms `qemu-system-riscv64 11.1.4` across the entire Linux 6.12 benchmark suite, while preserving 100% architectural correctness (RISC-V Privileged Spec, SMP Dekker SMC coherence, PMP, `Sdtrig`, GDB watchpoints, and TSan/ASan/UBSan cleanliness).

### Fresh Measured Baseline (`HEAD` = `1064501`, 3-run median)

| Workload | `prism-rv` | `QEMU 11.1.4` | Ratio | Status |
|---|---:|---:|---:|---|
| `Linux cold boot (--smp 1)` | **`0.670s`** | `0.708s` | **`0.95x`** | Faster than QEMU |
| `Linux cold boot (--smp 3)` | `0.729s` | `0.709s` | `1.03x` | +20 ms (P3) |
| `sha256sum 64 MiB` | **`0.808s`** | `1.095s` | **`0.74x`** | 1.36x faster |
| `10x e2fsck + mount + umount` | `0.410s` | `0.348s` | **`1.18x`** | +62 ms (P2) |
| `200x /bin/true` | `0.423s` | `0.359s` | **`1.18x`** | +64 ms (P3) |

### Root-Cause Profile Findings (macOS `sample` + `--stats` + `dmesg`)

Linux 6.12 automatically enables its **16-bit ASID allocator** (`ASID allocator using 16 bits (65536 entries)`) on `prism-rv`, executing frequent `csrw satp` (process switch) and single-page `sfence.vma vaddr, asid` (`rs1 != 0`, CoW/munmap) instructions during both `forkexec` and `e2fsck`. Sampling revealed three dominant bottlenecks:

1. **Over-broad `LocalVaddrCache` & Cross-Page Direct-Jump Flushing (~35%+ of CPU time):**
   - `LocalVaddrCache::ClearEntries()` is #1 in `forkexec` (41 samples) and #2 in `e2fsck` (38 samples).
   - Every single-page `sfence.vma vaddr` (`rs1 != 0`) and every `csrw satp` flushes all 3 privilege banks (`USER`/`SUPERVISOR`/`MACHINE`, wiping up to 96 KiB of `JumpCache`) and unchains **every** cross-page direct jump in the Linux kernel (`PhysTbIndex::UnchainCrossPage`, triggering heavy `sys_icache_invalidate` + TB re-resolution churn).
2. **Redundant 5-Level `Sv57` Page-Table Walks (~30–35% of CPU time):**
   - `PageTableWalker::Walk` + `Translate` + `DramHostPtr` account for 82 samples in `e2fsck` and 58 in `forkexec` (`617,659` SoftTLB misses in `forkexec` vs `311,027` in `boot1`).
   - `ResolveTbFrontend()` bypasses `SoftTlb::exec_tag` on every vaddr-cache miss.
   - `HelperAmo`, `HelperLr`, and `HelperSc` bypass `SoftTlb` completely, doing a full 5-level `Sv57` walk on every spinlock/refcount/futex atomic.
   - `Mmu::Load` and `Mmu::Store` install only a single permission tag per walk, forcing two 5-level walks for pages that are read then written (or vice versa).
   - `SoftTlb` does not track `PTE.G` (global kernel mappings), so `csrw satp` wipes global kernel pages in `SUPERVISOR`/`SUPERVISOR_SUM` and executes 1,024 per-slot `stlr` barriers per bank in `FlushBank()`.
   - `PageTableWalker::Walk()` performs per-level `CheckPmpRange` and `ldar` (`memory_order_acquire`) PTE loads at all 5 levels even when PMP is inactive.
3. **Per-Request Async Block Heap Allocations & Redundant `Mtime()` Syscalls (~10% of CPU time):**
   - `VirtioBlkBackend` / `VirtioAsyncDispatcher` / `AsyncIoPool` perform 3–4 heap allocations per 4 KiB I/O (`VirtqChain`, `read_descs`/`write_slices`, two nested `std::function`s).
   - `SyncHartIrqLines()` (`Clint::MtipPending`) and `CsrBank::EffectiveMip()`/`EffectiveSip()` issue redundant `mach_continuous_time` syscalls even when `mtimecmp == UINT64_MAX` (`Sstc` active) or `stimecmp == UINT64_MAX`.

---

## 2. Goals, Non-Goals, and Constraints

### Goals
- Bring `10x e2fsck + mount + umount`, `200x /bin/true`, and `Linux cold boot (--smp 3)` to parity with or faster than `qemu-system-riscv64 11.1.4` (`<= 1.00x` target).
- Maintain strict architectural fidelity across **all** guests (Linux `PTE.G=1` + ASID, `xv6` `PTE.G=0` + no ASID, bare-metal `riscv-tests`, PMP sub-page tests, `Sdtrig`, and GDB watchpoints).
- Keep zero new external dependencies and 0 violations in `scripts/check_include_dag.py` (strict 6-layer DAG).

### Non-Goals
- No speculative or unsound shortcuts (never bypass `PTE.G=0` invalidation, `sfence.vma`, PMP boundaries, `Sdtrig` triggers, GDB watchpoints, or SMP Dekker SMC ordering).
- No changes to the ARM64/`x86_64` JIT codegen ABI (`SoftTlbEntry` stays 32 bytes, `CpuState` stays standard-layout `<= 4 KiB`).
- No disabling of `Sv57`, 16-region PMP, or real `::fsync(fd)` on `VIRTIO_BLK_T_FLUSH`.

---

## 3. Approaches Considered

### Approach A: Targeted 3-Layer Hot-Path Optimization (Selected)
Keep `SoftTlbEntry` (32 B) and `CpuState` ABI unchanged, and apply three orthogonal, strictly-verified optimizations directly to the measured bottlenecks:
1. **Surgical Vaddr-Cache & Cross-Page Unchain** (per-bank executable-page bloom filter, per-privilege cross-page edge lists, `PTE.G`-aware non-global flush on `csrw satp` and `sfence.vma x0, asid`).
2. **SoftTLB Coverage & `Sv57` Walk Acceleration** (`SoftTlb` fast paths in `ResolveTbFrontend` and `HelperAmo`/`Lr`/`Sc`, single-walk multi-tag installation, `PTE.G` preservation in `SoftTlb`, batch-fenced `FlushBank`, fast-path `PageTableWalker::Walk`).
3. **Zero-Alloc Async I/O & `Mtime()` Deduplication** (inline SBO `SmallTask` in `AsyncIoPool`, small-buffer descriptor arrays + reused `VirtqChain` in `VirtioBlkBackend`/`VirtioAsyncDispatcher`, `UINT64_MAX` short-circuit & single-sample `EffectiveMip` in `Clint`/`CsrBank`).

- **Trade-offs:** Zero ABI risk, small modular diffs across existing layers, every single invariant easily unit-testable under ASan/UBSan + TSan, directly attacks >75% of sampled overhead.

### Approach B: ASID-Tagged SoftTLB (`SoftTlbEntry` Expansion to 64 B + JIT Codegen Rewrite)
Embed a 16-bit ASID tag directly into `SoftTlbEntry` and emit ASID comparisons in ARM64/`x86_64` JIT inline SoftTLB probes.
- **Trade-offs:** Doubles `SoftTlb` L1D footprint (128 KiB → 256 KiB), adds extra instructions/register pressure to every single guest load/store fast path (hurting `sha256` and `compute_bench`), and still doesn't solve `LocalVaddrCache::ClearEntries()` or `HelperAmo`/`ResolveTbFrontend` bypassing `SoftTlb`. Rejected.

### Approach C: Synchronous Single-Hart `VirtIO-blk` Bypass + Disabling `Sv57`
Force `VirtIO-blk` synchronous on `--smp 1` and downgrade default MMU to `Sv39`.
- **Trade-offs:** Creates divergent SMP vs UP device paths (violating project's single-mechanism discipline) and regresses `Sv57` architectural feature coverage. Rejected.

**Decision:** **Approach A** — addresses the exact measured hotspots cleanly across all harts and boards without sacrificing architectural features or introducing parallel code paths.

---

## 4. Detailed Component Design

### Part 1: Surgical `LocalVaddrCache` & Cross-Page Direct-Jump Invalidation

#### 1.1 Per-Bank Executable-Page Bloom Filter, Superpage & Global Tracking (`src/jit/local_vaddr_cache.hpp`)
Extend `PrivVaddrBank` (3 banks: `USER=0`, `SUPERVISOR=1`, `MACHINE=2`) with:
- `std::array<uint64_t, 64> exec_page_bloom{};` — 4096-bit (512 B/bank) 2-hash bloom filter recording virtual 4 KiB page numbers (`h1 = vpn & 4095`, `h2 = ((vpn * 0x9e3779b97f4a7c15ULL) >> 52) & 4095`) for every TB bound in that bank (low false-positive rate even with hundreds of active code pages).
  - On `BindVaddr(vaddr, tb, is_global, is_superpage)`: insert `vaddr >> 12`, and if `tb.phys_page1 != kInvalidPhysPage` (straddle TB), also insert `(vaddr + kPageSize) >> 12`.
- `bool has_non_global = false;` — set to `true` whenever `BindVaddr(..., is_global = false, ...)` binds a non-global TB in that bank.
- `bool has_superpage = false;` — set to `true` whenever `BindVaddr(..., is_superpage = true)` binds a TB fetched from a superpage (`level > 0`, e.g., 2 MiB PMD / 1 GiB PUD).
- **Soundness invariant across `TbCache::InvalidatePhysPage()`:**
  - `ClearEntries()` (used by `TbCache::InvalidatePhysPage()`, where cross-page direct jumps on unaffected pages remain live in `CodeCache`) invalidates `vaddr_slots` and wipes dirty `jump_cache`, while **preserving** `exec_page_bloom`, `has_non_global`, and `has_superpage` whenever cross-page edges may still survive.
  - `ClearBank(PrivMode priv, bool reset_exec_tracking)` only zeroes `exec_page_bloom`, `has_non_global`, and `has_superpage` when `reset_exec_tracking == true` (i.e., when `PhysTbIndex::UnchainCrossPagePriv(priv, ...)` or `PhysTbIndex::Clear()` has unchained every cross-page edge for `priv`).

Add targeted flush methods to `LocalVaddrCache`:
- `ClearBank(PrivMode priv, bool reset_exec_tracking = true) noexcept`: invalidates `vaddr_slots` (O(1) gen bump), clears dirty `jump_cache`, and (when `reset_exec_tracking` is true) zeroes `exec_page_bloom`, `has_non_global`, and `has_superpage` for **only** that bank.
- `FlushBank(PrivMode priv) noexcept`: calls `ClearBank(priv, /*reset_exec_tracking=*/true)` and increments `vaddr_flush_count_`.
- `MayContainExecPage(PrivMode priv, uint64_t vaddr) const noexcept`: returns true iff `has_superpage` is set OR both bloom hash bits for `vaddr >> 12` are set in `priv_banks_[priv].exec_page_bloom`.
- `HasNonGlobal(PrivMode priv) const noexcept`: returns `priv_banks_[priv].has_non_global`.
- `FlushAll()` clears all 3 banks with `reset_exec_tracking = true` and increments `vaddr_flush_count_`; `ClearEntries(bool reset_exec_tracking = false)` clears lookup tables across all 3 banks without inflating `vaddr_flush_count_` (`TbCache::InvalidatePhysPage` passes `false`; `TbCache::FlushAll` passes `true`).

#### 1.2 Per-Privilege Cross-Page Edge Lists (`src/jit/phys_tb_index.{hpp,cpp}`, `src/jit/tb_cache.{hpp,cpp}`)
- `ClassifyTbChain(from_tb, to_tb)` already enforces `from_tb.key.priv == to_tb.key.priv`.
- Partition `PhysTbIndex::cross_page_addrs_` into `std::array<std::vector<void*>, kNumPrivBanks> cross_page_addrs_` indexed by `PrivBankIndex(from_tb.key.priv)`.
- Add `PhysTbIndex::UnchainCrossPagePriv(PrivMode priv, JitBackend& backend, CodeCache& code_cache)` to unchain only the cross-page edges belonging to `priv`, while `UnchainCrossPage(...)` iterates all 3 banks.
- Expose on `TbCache`:
  - `FlushVaddrBank(PrivMode priv)`: flushes only `priv` in `vaddr_cache_` (`reset_exec_tracking = true`) and calls `phys_index_.UnchainCrossPagePriv(priv, ...)`.
  - `FlushNonGlobalVaddr()`: flushes `USER` bank (always if dirty/non-empty), and flushes `SUPERVISOR` bank **only** if `vaddr_cache_.HasNonGlobal(PrivMode::SUPERVISOR)` is true. Never touches `MACHINE` bank.
  - `FlushVaddrPage(uint64_t vaddr, bool napot_active, bool asid_scoped)`:
    - Never touches `MACHINE` bank (`sfence.vma` does not affect M-mode Bare).
    - For `USER`: checks `MayContainExecPage(USER, page)` (for all 16 pages of the 64 KiB aligned block if `napot_active == true`); flushes `USER` only on match.
    - For `SUPERVISOR`: if `asid_scoped && !vaddr_cache_.HasNonGlobal(SUPERVISOR)`, **skips `SUPERVISOR` completely** (legal per RISC-V Priv Spec §4.2.1 because `sfence.vma vaddr, asid` with `rs2 != 0` never invalidates `PTE.G == 1` mappings, eliminating 100% of kernel bloom false positives and preserving 2 MiB kernel `.text` superpage chains!). Otherwise checks `MayContainExecPage(SUPERVISOR, page)` (which conservatively returns `true` if `SUPERVISOR` has an executable superpage) and flushes `SUPERVISOR` only on match.
  - Note on `vaddr_flush_count_`: increment only when at least one bank is actually flushed (preserving `EdgeHotEntry` epoch invalidation whenever any cross-page edge is unchained).

#### 1.3 Distinct `satp` Change Kind & Targeted `ExecutionEngine` / `RuntimeEnv` Hooks
- In `src/core/csr.hpp` (`namespace csr_change`), distinguish:
  - `kSatpSwitch` (`1U << 7`, the remaining bit of `uint8_t`, included in `kContextChangedMask`): `satp` wrote a new `PPN` or `ASID` while keeping the **same** non-Bare paged `satp.MODE` (e.g. `Sv57 -> Sv57`, `Sv39 -> Sv39`).
  - `kAddressTranslation` (`1U << 0`): `satp.MODE` changed (`Bare <-> Paged` or `Sv39 <-> Sv48 <-> Sv57`) OR `menvcfg.PBMTE` changed.
- In `src/core/csr.cpp`: change `kSatp`'s static table `write_changes` from `csr_change::kAddressTranslation` to `csr_change::kNone` so `WriteSatp` dynamically reports:
  - `kNone` on same-value write (`val == old_satp`), unsupported/ignored `MODE`, or `Bare -> Bare`.
  - `kSatpSwitch` when `old_mode == new_mode && old_mode != Bare`.
  - `kAddressTranslation` when `old_mode != new_mode`.
- In `src/core/runtime_helpers.hpp` (`RuntimeEnv`), add optional targeted vaddr-flush callbacks alongside existing `on_flush_vaddr_cache` (falling back to `on_flush_vaddr_cache` when unset, preserving all unit test harnesses):
  - `std::function<void()> on_flush_non_global_vaddr;`
  - `std::function<void(uint64_t vaddr, bool napot_active, bool asid_scoped)> on_flush_vaddr_page;`
- Routing rules in `ApplyCsrChanges` and `HelperSfenceVma`:
  1. `csr_change::kPmp | kTriggers | kAddressTranslation`: full `FlushAllTlb()` / `FlushSv39Tlb()` + full `on_flush_vaddr_cache()`.
  2. `csr_change::kSatpSwitch`: `mmu->FlushNonGlobalSv39Tlb(csrs)` + `on_flush_non_global_vaddr()` (fallback: `on_flush_vaddr_cache()`).
  3. `HelperSfenceVma`:
     - Extract `rs2` directly from `raw`: `const RegIdx rs2 = static_cast<RegIdx>((raw >> 20U) & 0x1FU);` (zero helper ABI change).
     - Case `rs1 == 0 && rs2 == 0` (global full flush): `mmu->FlushSv39Tlb()` + `on_flush_vaddr_cache()`.
     - Case `rs1 == 0 && rs2 != 0` (ASID-scoped full flush, preserves global mappings per Priv Spec §4.2.1): `mmu->FlushNonGlobalSv39Tlb(csrs)` + `on_flush_non_global_vaddr()`.
     - Case `rs1 != 0` (single-page flush): capture `const bool napot = mmu->HasNapotTlbEntry();`, call `mmu->FlushTlbVaddr(vaddr)`, and call `on_flush_vaddr_page(vaddr, napot, /*asid_scoped=*/rs2 != 0U)`.
- **SMP `SharedTbPolicy` compatibility:**
  - `SharedTbPolicy` mirrors `PrivateTbPolicy` by exposing `OnFlushNonGlobalVaddr()` and `OnFlushVaddrPage(vaddr, napot_active, asid_scoped)` on its hart-private `local_vaddr_` (`SharedTbPolicy` already forbids cross-page chaining, so only `local_vaddr_` banks are touched!).

---

### Part 2: `SoftTlb` Coverage, `PTE.G` Preservation, & `Sv57` Walk Acceleration

#### 2.1 `PTE.G` Propagation & Leaf Permission Summary (`src/mmu/page_table_walker.{hpp,cpp}`)
- Per RISC-V Privileged Spec §4.3.1.1, track `bool is_global = false;` across all walk levels: on every valid non-leaf or leaf PTE, `is_global = is_global || ((pte & kPteG) != 0ULL);` (`kPteG = 1ULL << 5`).
- Extend `TranslateResult` with:
  - `bool is_global = false;`
  - `bool is_superpage = false;` (`true` iff the leaf PTE was resolved at `level > 0`, i.e., 2 MiB / 1 GiB / 512 GiB superpage).
  - `uint8_t ready_perms = 0;` — bitmask (`kReadyRead = 1`, `kReadyWrite = 2`, `kReadyExec = 4`) indicating which access permissions are **already** satisfied by the leaf PTE (including privilege `U`/`SUM`/`MXR`, `R`/`W`/`X`, and already-set `A`/`D` bits without requiring further PTE writes).
    - Specifically, after `CommitAdUpdate()` succeeds, compute `effective_pte = walk.original_pte | (walk.needs_ad_write ? walk.required_ad : 0ULL)`:
      - `kReadyRead`: `(effective_pte & kPteA) != 0` and `(can_read)` and privilege allows data read.
      - `kReadyWrite`: `(effective_pte & (kPteA | kPteD)) == (kPteA | kPteD)` and `(effective_pte & kPteW) != 0` and privilege allows data write.
      - `kReadyExec`: `(effective_pte & kPteA) != 0` and `(effective_pte & kPteX) != 0` and privilege allows instruction fetch (`eff_priv == U ? user_page : !user_page`).
    - Note: For bare mode (`eff_priv == MACHINE || mode == Bare`), `is_global = false` and `ready_perms = kReadyRead | kReadyWrite | kReadyExec`.
- Fast-path `PageTableWalker::Walk()`:
  - Check `const bool check_pmp = !debug_mode && csrs.HasActivePmp();` **once** before the loop, skipping `csrs.CheckPmpRange(...)` inside the 5-level loop whenever PMP has 0 active rules (the default Linux/QEMU case).
  - In `ReadPteAtomic()`, use `std::memory_order_relaxed` instead of `std::memory_order_acquire` for DRAM PTE reads (eliminating 5 `ldar` barriers per `Sv57` walk; hardware A/D updates synchronize via `CommitAdUpdate` CAS + `sfence.vma` / Dekker fences).

#### 2.2 `SoftTlb` Global/Superpage Bitmaps & Batch-Fenced Flushes (`src/mmu/soft_tlb.{hpp,cpp}`, `src/mmu/mmu.{hpp,cpp}`)
- Add per-bank `std::array<uint64_t, 16> global_bits_{}` (1024 bits = 128 B/bank), `std::array<uint64_t, 16> superpage_bits_{}` (128 B/bank), and `bool has_global_[kNumBanks]{}` to `SoftTlb`.
  - Keep `SoftTlbEntry` **100% unchanged** (`sizeof == 32`, `alignas(32)` — zero JIT codegen changes!).
  - `InstallRead/Write/Exec(vaddr, page_host_ptr, is_global = false, is_superpage = false)` and a combined `InstallTags(vaddr, page_host_ptr, tag_mask, is_global, is_superpage)` update the slot's bits in `global_bits_[bank_idx]` and `superpage_bits_[bank_idx]` whenever installing a mapping (clearing stale tags first if `host_addend` changed).
- Optimize `SoftTlb::FlushBank(bank)`:
  - Store `kInvalidTlbTag` to `entry.write_tag` with `std::memory_order_relaxed` inside the 1024-slot loop, followed by **one** `std::atomic_thread_fence(std::memory_order_release)` after the loop (replaces 1,024 ARM64 `stlr` barriers with 1 `dmb ish` while remaining 100% TSan-clean and wait-free compatible with `InvalidateAllWriteTags()`).
  - Clear `global_bits_[bank_idx]` and `has_global_[bank_idx] = false`.
- Add `SoftTlb::FlushNonGlobalBank(TlbBank bank)` and `SoftTlb::FlushNonGlobalSv39()`:
  - If `!dirty_[b]`, return immediately.
  - If `!has_global_[b]`, delegate directly to `FlushBank(bank)`.
  - Otherwise, scan the 16 `uint64_t` words of `global_bits_[b]`: for each bit `0` in `~global_bits_[b][w]` (iterating via `std::countr_zero`!), invalidate only that non-global slot (relaxed `write_tag` store), and emit one trailing `std::atomic_thread_fence(std::memory_order_release)`. Keep `dirty_[b] = true` (since global entries remain valid!).
- Update `Mmu::BankContext`:
  - Track `{uint64_t satp_mode, uint64_t satp_full, bool mxr, bool valid}`.
  - Inside `PrepareTlbBank()`: if `cached.valid && cached.satp_full != satp`, when `cached.satp_mode == mode && cached.mxr == mxr && mode != Bare`, call `tlb_.FlushNonGlobalBank(bank)`; otherwise call `tlb_.FlushBank(bank)`.
- Add `Mmu::FlushNonGlobalSv39Tlb()`:
  - Calls `tlb_.FlushNonGlobalSv39()` and clears `bank_ctx_[b].valid` only for banks that became empty (or updates `satp_full` lazily while keeping `satp_mode`/`mxr` intact so `PrepareTlbBank` does not trigger a redundant flush!). Specifically: in `FlushNonGlobalSv39Tlb()`, set `bank_ctx_[b].satp_full = 0` while keeping `bank_ctx_[b].satp_mode` and `mxr` valid — wait: even simpler and bug-free: store `uint64_t last_satp_mode` / `bool last_mxr`, and only flush when `satp` actually differs from the bank's active `satp`, calling `FlushNonGlobalBank` when only `PPN`/`ASID` changed! When `ApplyCsrChanges(kSatpSwitch)` already calls `FlushNonGlobalSv39Tlb()`, stamp all 3 paged `bank_ctx_` entries with the new `{mode, satp, mxr, true}` (wait: ONLY if `mxr` didn't change — `ApplyCsrChanges` checks `kMxr` separately, so `FlushNonGlobalSv39Tlb(satp)` can simply mark `bank_ctx_[b].satp_full = satp` for banks whose `satp_mode == mode && mxr == cur_mxr`, avoiding a redundant second flush in `SyncActiveTlb`!).

#### 2.3 Single-Walk Multi-Tag Installation (`src/mmu/mmu.cpp`)
- In `ReadSinglePageSliceCore` (after `walker_.Translate` succeeds and `use_tlb` is true):
  - Compute `uint8_t tag_mask` starting with `kTagExec` (for `FETCH`) or `kTagRead` (for `LOAD`).
  - For `LOAD`: if `(res.ready_perms & kReadyWrite) != 0`, `!bus_.IsCodePage(res.paddr)`, `!IsPageWatchedForData(csrs, vaddr, eff_priv, /*is_write=*/true)`, and `csrs.CheckPmpPageUniform(res.paddr, eff_priv, csr::kPmpW)`, ALSO set `kTagWrite`. When `smp_mode_` is true and `kTagWrite` was installed, perform the Dekker `seq_cst` fence + `bus_.IsCodePage(res.paddr)` recheck right after installing `write_tag`, calling **only** `tlb_.ClearWriteTagAtomic(vaddr)` if it became a code page (NEVER invoking `on_code_page_write_` on a `LOAD`!).
  - For `FETCH`: only piggyback `kTagRead` when `ResolveEffectivePriv(cpu, csrs, AccessType::FETCH) == ResolveEffectivePriv(cpu, csrs, AccessType::LOAD)` (guarding `MPRV == 1 && MPP < M` in Bare/no-PMP mode so U/S `Sdtrig` load triggers are never bypassed), AND `(res.ready_perms & kReadyRead) != 0`, `!IsPageWatchedForData(csrs, vaddr, eff_priv, /*is_write=*/false)`, and `csrs.CheckPmpPageUniform(res.paddr, eff_priv, csr::kPmpR)`.
  - Install all eligible tags via `tlb_.InstallTags(vaddr, page_host, tag_mask, res.is_global, res.is_superpage)`.
- In `Mmu::Store` (single-page miss path):
  - After `HandleStoreTlbAndSmc` installs `write_tag` (passing `res.is_global`, `res.is_superpage`), if `(res.ready_perms & kReadyRead) != 0`, `!IsPageWatchedForData(csrs, vaddr, eff_priv, /*is_write=*/false)`, and `csrs.CheckPmpPageUniform(res.paddr, eff_priv, csr::kPmpR)`, ALSO install `read_tag` with `res.is_global` and `res.is_superpage`.

#### 2.4 `SoftTlb` Fast Paths for `ResolveTbFrontend`, `HelperAmo`, `HelperLr`, and `HelperSc`
- **`Mmu::TryFastTranslateExec(cpu, csrs, vaddr, paddr_out, is_global_out, is_superpage_out)`:**
  - Checks `CanUseTlb(cpu, csrs, AccessType::FETCH)` and active bank (`SyncActiveTlb` when `cpu.priv` matches active bank; note `ResolveTbFrontend` runs with `cpu` mutable and `SyncActiveTlb` already aligned to `cpu.priv`).
  - Wait — subtle edge case: when `cpu.priv == SUPERVISOR && sstatus.SUM == 1`, `PrepareTlbBank` selects `TlbBank::SUPERVISOR_SUM` (still S-mode), and `InstallExec` only installs `exec_tag` when `PTE.U == 0`, so `exec_tag` in `SUPERVISOR` or `SUPERVISOR_SUM` is always strictly valid for S-mode fetch.
  - On `slot.exec_tag == page_vaddr`: computes `host_addr = vaddr + slot.host_addend`, recovers `paddr_out = dram_base + (host_addr - dram_base_host)`, reads `is_global_out = tlb_.IsGlobal(bank, vaddr)` and `is_superpage_out = tlb_.IsSuperpage(bank, vaddr)`, and returns `true`.
  - In `ResolveTbFrontend`:
    - First try `TryFastTranslateExec`: on hit, **skip** `walker_.Translate`, `bus.IsPhysMapped`, and `CheckPmpPageUniform` (all three are guaranteed invariants of `exec_tag` installation!).
    - On miss, run `hart.mmu.Translate(..., FETCH, 2U)`, validate `IsPhysMapped` and `CheckPmpPageUniform`, and if uniform + in DRAM + `CanUseTlb`, call `hart.mmu.InstallExecTlb(hart.cpu, hart.csrs, pc, tr)` so subsequent TBs on the same 4 KiB page hit O(1)!
    - Pass `tr.is_global` and `tr.is_superpage` (for `0x...FFE` straddles: `is_global = g0 && g1`, `is_superpage = sp0 || sp1`) to `LocalVaddrCache::BindVaddr(pc, tb, is_global, is_superpage)`.
- **`Mmu::TryFastTranslateRead` / `TryFastTranslateWrite` for `HelperLr`, `HelperSc`, `HelperAmo`:**
  - Inside `HelperAmo` / `HelperLr` / `HelperSc`, AFTER `CheckDataWatchOrTrigger` and alignment check:
    - `HelperAmo` & `HelperSc`: try `env->mmu->TryFastTranslateWrite(*cpu, *env->csrs, vaddr, paddr, dram_ptr)` (checks `CanUseTlb(..., STORE)`, `SyncActiveTlb`, and `LoadWriteTagAtomic(vaddr) == page_vaddr`!).
    - `HelperLr`: try `env->mmu->TryFastTranslateRead(*cpu, *env->csrs, vaddr, paddr, dram_ptr)` (checks `CanUseTlb(..., LOAD)`, `SyncActiveTlb`, and `slot.read_tag == page_vaddr`!).
    - On hit: execute the exact same `std::atomic_ref` hardware atomic + reservation/SMC check directly on `dram_ptr` with `paddr`, completely skipping `PageTableWalker::Walk()`!
    - On miss: fall back to existing `env->mmu->Translate(...)` path (and for `HelperLr`/`HelperAmo`/`HelperSc` on DRAM, populate `SoftTlb` on miss when `!IsPageWatchedForData` and PMP uniform — note: `HelperAmo`/`HelperSc` must still call `HandleStoreTlbAndSmc` / Dekker check so code pages never gain `write_tag`).

---

### Part 3: Zero-Alloc `AsyncIoPool` / `VirtIO-blk` Fast Path & `Mtime()` Deduplication

#### 3.1 Move-Only Inline-SBO `AsyncTask` in `AsyncIoPool` (`src/devices/async_io_pool.{hpp,cpp}`)
- Introduce a lightweight, zero-dependency, move-only `AsyncTask` with **256-byte** `alignas(16)` inline SBO storage (automatic heap fallback only when `sizeof(F) > 256` or `alignof(F) > 16`) used by `AsyncIoPool::SubmitReserved` / `TrySubmit` / `queue_`.
- Eliminates heap allocation for both `VirtioBlkBackend` and `VirtioFsBackend` tasks AND removes the copyability requirement of `std::function`.

#### 3.2 Compact Union Descriptors, Reused `VirtqChain`, & Single-Wrap Dispatch (`src/devices/virtio_blk.{hpp,cpp}`, `src/devices/virtio_async_dispatcher.{hpp,cpp}`)
- Inside `AsyncBlkJob`, store `read_descs` and `write_slices` in a compact mutually-exclusive union/variant (`SmallArray<VirtqDesc, 4>` = 80 B vs. `SmallArray<WriteSlice, 4>` = 112 B, with heap overflow only when a request has `> 4` scatter-gather segments) so `sizeof(AsyncBlkJob) <= 176 B`, verified with `static_assert` to fit inside `AsyncTask`'s 256-byte inline SBO alongside `VirtioBlkBackend*`, `VirtioAsyncDispatcher*`, and `uint64_t gen`.
- Keep `VirtqChain scratch_chain_` as a member of `VirtioAsyncDispatcher` (guarded by `VirtioTransport::mu_` inside `DrainQueue`), eliminating the per-kick `std::vector<VirtqDesc>` heap allocation.
- Make `VirtioAsyncDispatcher::DrainQueue` and `CompleteOnTransport` header templates where `prepare_fn(chain, transport, gen, submit)` invokes a templated `submit(F&& fn)` callback that wraps `InFlightGuard` + `F` **once** directly into `AsyncTask` (zero double-wrapping, zero `std::function` heap allocations on both `VirtioBlkBackend` and `VirtioFsBackend`).

#### 3.3 `Clint::Mtime()` & `CsrBank::EffectiveMip()` Deduplication (`src/devices/clint.hpp`, `src/core/csr.cpp`, `src/core/trap.cpp`)
- In `Clint::MtipPending(hart_id)`:
  ```cpp
  const uint64_t cmp = Mtimecmp(hart_id);
  return (cmp != std::numeric_limits<uint64_t>::max()) && (Mtime() >= cmp);
  ```
  Eliminates 100% of `mach_continuous_time` calls from `SyncHartIrqLines()` whenever Linux uses `Sstc` (`mtimecmp == UINT64_MAX`).
- In `CsrBank::EffectiveMip()`:
  ```cpp
  if (sstc_active && stimecmp_ != std::numeric_limits<uint64_t>::max() && ReadMtime() >= stimecmp_) {
    mip |= csr::kIrqStip;
  }
  ```
- In `CheckPendingInterrupt` (`src/core/trap.cpp`) and `SmpCoordinator::HandleWfiIdle`: compute `const uint64_t mip = csrs.EffectiveMip();` **once** and derive `sip` from `mip` (`csrs.EffectiveSipFromMip(mip)`) instead of invoking `EffectiveMip()` twice back-to-back!

---

## 5. Verification Plan

1. **New C++ Unit Tests (`tests/unit/test_mmu.cpp`, `tests/unit/test_jit.cpp`, `tests/unit/test_devices.cpp`):**
   - `SoftTlb` + `Mmu`: `PTE.G=1` preserved across `csrw satp` (same mode) and `sfence.vma x0, asid` (`rs2 != 0`), cleared by `sfence.vma x0, x0` and `satp.MODE` change; `PTE.G=0` (and non-leaf `G=1` propagation per §4.3.1.1) cleared on `csrw satp`; multi-tag `LOAD`/`STORE` single-walk install does NOT bypass code-page SMC or `Sdtrig`/GDB watchpoints.
   - `LocalVaddrCache` + `TbCache`: executable-page bloom filter skips flush & cross-page unchain on data-page `sfence.vma vaddr`; flushes matching bank on code-page (and 16-page `Svnapot` + `0x...FFE` straddle second-page) `sfence.vma vaddr`; `csrw satp` preserves `SUPERVISOR` bank when all S-mode TBs are global (`PTE.G=1`) and flushes `SUPERVISOR` when any non-global S-mode TB was bound (`xv6` regression guard).
   - `HelperAmo` / `HelperLr` / `HelperSc`: SoftTLB fast path respects alignment, watchpoints, `Sdtrig`, and SMC code-page invalidation.
   - `AsyncTask` SBO inline + overflow (>128 B) moves & destruction.
2. **Full Sanitizer & CI Gate:**
   - Release CTest (100% pass), `asan-ubsan` CTest (100% pass), `tsan` CTest (100% pass).
   - `scripts/check_include_dag.py --verbose` (0 violations), `clang-format --dry-run --Werror`, `unittest discover -s tests/scripts`.
   - Full 14/14 Linux 6.12 system test suite (`tests/system/test_linux_boot.py`) + `xv6-riscv` (if present).
3. **Head-to-Head Benchmark Verification (`./scripts/linux.py bench --runs 3`):**
   - Measure before/after after each of the 3 commit groups, record final numbers in `docs/qemu-gaps.md`, and verify P2 (`e2fsck`) and P3 (`forkexec` / `boot3`) improvements.
