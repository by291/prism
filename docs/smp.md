# TB Caching, SMP Execution, Memory Ordering & Global Lock Hierarchy

This document specifies `prism`'s multi-architecture translation-block (TB) caching architecture, single-CPU and multi-CPU execution policies, wait-free Dekker self-modifying-code (SMC) coherence, deadlock-free global safepoint barrier, secondary CPU power-state and inner-shareable broadcast coordination, unified WFI scheduling, and the emulator-wide lock-ordering invariants verified under ThreadSanitizer (`--preset tsan`).

---

## 1. Unified `TbKey`, `PhysTbIndex`, `LocalVaddrCache` & `JitExecutionEngine`

### Multi-Arch `TbKey` & `ClassifyTbChain` (`src/jit/backend/tb_types.hpp`)

Every compiled TB is uniquely keyed by `TbKey{phys_pc, arch, priv_bank, flags, phys_page1}`:
- **`arch` (`GuestArch`):** Separates `RISCV64`, `AARCH64`, and `X86_64` TBs even at identical physical addresses and privilege banks.
- **`priv_bank` (`0 = USER`, `1 = SUPERVISOR`, `2 = MACHINE`):** Matches the 3-bank `LocalVaddrCache` / `JumpCache`.
- **`flags` (`uint32_t`):** Carries architecture-specific specialization (`TbSpecFlags` on RV64; `A64TbSpecFlags` on AArch64; `X86TbSpecFlags` on `x86_64`, encoding `X86ExecMode`, `CR0.EM`/`TS`, `CR4.OSFXSR`/`FSGSBASE`, etc.), including per-CPU `isa_profile` so heterogeneous SMP topologies (e.g., FU540 E51 + U54) share `SharedTbStore` safely without cross-ISA collisions. Universal bit 31 (`kTbSpecFlagStraddle`) marks page-straddling TBs uniformly across all architectures.
- **`phys_page1`:** Aligned 4 KiB second physical page for page-straddling instructions — RV64 `0x...FFE` 32-bit instructions and `x86_64` variable-length instructions starting in `[0xFF1..0xFFF]` whose initial decode returns `NEED_MORE_BYTES` (collapsed to `kInvalidPhysPage` on AArch64 or when absent/same page). On `x86_64`, `X86Cpu::PrepareTbFetch` marks page 0 before peeking bytes at `0xFF1..0xFFF` so a sibling CPU cannot race to lengthen an instruction across the page boundary without shooting down the TB. Including `phys_page1` in `TbKey` prevents COW / multi-address-space collisions without separate straddle eviction tables.
- **`TbKeyHash`:** Padding-free avalanching hash (`is_avalanching`) mixing `(arch << 60) | (priv_bank << 56) | flags` with `phys_pc` and `phys_page1`.
- **`ClassifyTbChain(from, to)`:**
  - `DISALLOWED`: invalidated TB, mismatched `arch`/`priv_bank`/`pcrel`, mismatched `flags` (masking only universal bit 31 `kTbSpecFlagStraddle`), or `pcrel` crossing physical pages (would bypass `pc_page_base` update).
  - `CROSS_PAGE`: non-`pcrel` crossing a 4 KiB VA page or marked `kTbSpecFlagStraddle` (must be unchained on per-privilege `FlushVaddrCache()`).
  - `SAME_PAGE`: safe across `FlushVaddrCache()` and legal for lock-free atomic SMP chaining.

### `PhysTbIndex` (`src/jit/backend/phys_tb_index.{hpp,cpp}`)

Shared non-locking physical TB store composed directly by `TbCache` (0 locks in `--smp 1`) and by `SharedTbStore` (under `mu_` in `--smp > 1`):
- **Pointer-stable storage:** `std::deque<CachedTb> tbs_` keeps raw `CachedTb*` pointers valid across inserts and invalidations until `Clear()`, supporting non-movable `std::atomic<bool> invalidated`.
- **5 `ankerl::unordered_dense::map` indices:** `phys_table_` (`TbKey → CachedTb*`), `patch_owner_table_`, `page_tbs_`, `active_patches_`, and `incoming_patches_`, plus per-privilege `cross_page_addrs_[kNumPrivBanks]` (`UnchainCrossPagePriv`).
- **O(1) page invalidation & unchaining:** `page0_idx_`, `page1_idx_`, and `incoming_idx` support O(1) swap-and-pop removal. `InvalidatePhysPage` moves the victim vector out before erasing the bucket, unchains all incoming and outgoing edges inside one `CodeCache::BatchPatchScope`, detaches sibling straddle pages, and reports all emptied physical pages.

### `LocalVaddrCache` & 3-Bank `JumpCache` (`src/jit/backend/local_vaddr_cache.hpp`)

Private per-CPU lookup cache composed by both `TbCache` and `SharedTbPolicy`:
- **3 privilege banks (`USER`, `SUPERVISOR`, `MACHINE`):** `SetActivePriv` switches banks and updates `cpu.jump_cache_ptr` in O(1) without flushing.
- **Generation-stamped `vaddr_slots`:** Open-addressed table (initial 4,096 slots, 50% load) cleared in O(1) via `++bank.vaddr_gen` on `sfence.vma` / context switch (zero bucket writes). `LookupVaddr` checks `!slot.tb->IsInvalidated()` (`acquire`) for immediate SMP SMC visibility.
- **Surgical flush tracking per bank:** 4,096-bit 2-hash `exec_page_bloom` gated by VA half (`has_low_half_exec`/`has_high_half_exec`), `has_non_global`, `BlockRangeFilter superpage_filter` (preventing 4 KiB page flushes from wiping unrelated 2 MiB/1 GiB superpage blocks), `has_fp_tb` (skipping banks without FP TBs on RV64 `FS`/`frm` flushes), and `FlushLowHalfNonGlobal()` (preserving high-half `TTBR1_EL1` kernel TBs across KPTI `TTBR0_EL1` switches). `ClearEntries(reset_exec_tracking = false)` keeps bloom/superpage tracking intact when cross-page edges survive `InvalidatePhysPage`.
- **Sparse `JumpCache` invalidation:** `alignas(16) std::array<JumpCacheEntry, 2048>` per bank (`(vaddr >> 1) & 0x7FF`) tracks dirty indices up to `kMaxSparseJumpClears = 128` so short-lived processes (`/bin/true`) clear only touched entries instead of wiping 32 KiB.

### Policy-Parameterized `JitExecutionEngine<StorePolicy>` (`src/machine/execution_engine.cpp`)

One unified engine eliminates single-CPU vs. SMP drift with zero virtual dispatch inside the 256-hop `RunSlice` hot loop:
- **`PrivateTbPolicy` (`--smp 1`):** Owns private `CodeCache` (128 MiB default) + `TbCache`; chains both `SAME_PAGE` (threshold `>= 2`) and `CROSS_PAGE` (threshold `>= 4` within same `vflush_gen`).
- **`SharedTbPolicy` (`--smp > 1`):** Borrows `SharedTbStore&` + private `LocalVaddrCache`; compiles lock-free via `CompileToBuffer` and publishes via `EmitAndInsert` (retrying on `RETRY_STALE` and requesting a safepoint flush on `CACHE_FULL`); chains `SAME_PAGE` only (threshold `>= 2`), caching `kEdgeNotChainable = ~0U` in `edge_hot_` so cross-page edges never re-acquire `SharedTbStore::mu_`.
- **`ResolveTbFrontend`:** Shared vaddr-miss frontend delegating to `ArchCpu::PrepareTbFetch` (checking IALIGN, `SoftTlb` `exec_tag`, `IsPhysMapped`, strict SMP `mark_code_page` before reading straddle bytes, sub-page PMP or non-DRAM DAX single-instruction IR fallback, and `TbKey` assembly).
- **Hotness filter (`EdgeHotEntry`) & `EpochSnapshot` ABA guard:** A 4,096-entry avalanche-hashed hotness table filters cold one-shot branches; `{flush_gen, vflush_gen, page_inv_gen}` is captured before `trampoline_.Enter(...)` so direct chaining and `next_tb` handoff never act on stale slots or pointers across flushes or SMC shootdowns.

---

## 2. SMP Shared `CodeCache` & Parallel Compilation (`SharedTbStore`)

- `--smp 1` runs on the calling thread with private caches; `--smp 2..8` spawns worker threads for CPUs `1..N-1` sharing one `SharedTbStore` (`SharedTbStore::kDefaultCapacityBytes = 64 MiB`, fitting well within ARM64's `±128 MiB` `B` range).
- **Lock-free parallel compilation:** Each CPU owns a private translator and `JitBackend` (with private `CompileScratch`) and runs translation + `CompileToBuffer` completely outside `SharedTbStore::mu_`, after marking its code page(s) and snapshotting `(flush_gen_, smc_write_seq_)`.
- **Short lock-install (`EmitAndInsert`):** Briefly locks `mu_` to reject stale compiles (`RETRY_STALE`), deduplicate peer compiles (`HIT_EXISTING`), materialize into `CodeCache` (or return `CACHE_FULL`), insert into `phys_index_`, and mark `AddressSpace::kSharedCodePageBit` (bit `31`, isolated from per-CPU bits `0..30`).
- **Cache-line separation & zero UAF on SMC:** Read-mostly `flush_gen_`, `smc_write_seq_`, `page_inv_gen_` occupy a dedicated `alignas(64)` cache line. `SharedTbStore::InvalidatePhysPage(paddr)` always bumps `smc_write_seq_` (even when 0 TBs match, rejecting concurrent stale compiles), atomically unchains edges via `PatchU32Atomic`, marks victims `invalidated` (`release`), clears `kSharedCodePageBit`, and **preserves `tbs_` and `code_cache_` memory** until a global safepoint `FlushAll()`.

---

## 3. Wait-Free Dekker Cross-CPU SMC Shootdown

`AddressSpace::code_page_harts_` maintains one `std::atomic<uint32_t>` bitmask per 4 KiB DRAM page (bits `0..30` per-CPU residency, bit `31` `SharedTbStore` residency):

```text
Compiling CPU (CPU A)                         Storing CPU (CPU B)
─────────────────────                         ───────────────────
1. bus.MarkCodePage(P, A)  [acq_rel]          1. tlb.InstallWrite(VA, P)  [release]
2. fence(seq_cst)                             2. fence(seq_cst)
3. Remote SoftTlb::InvalidateAllWriteTags()   3. if (bus.IsCodePage(P)) [acquire]:
4. fence(seq_cst)                                  tlb.ClearWriteTagAtomic(VA)
5. Read guest instruction bytes from P             BroadcastCodePageWrite(P)
```

- **Completeness guarantee:** Either CPU A clears CPU B's `write_tag` before reading instruction bytes (forcing CPU B's next store to trap to the slow store path), or CPU B observes `IsCodePage(P) == true`, clears its own `write_tag`, and triggers `BroadcastCodePageWrite(P)`.
- **Deferred per-CPU invalidation (`BroadcastCodePageWrite` + `DrainPendingSmc`):** Never mutates a remote CPU's `LocalVaddrCache` or `cpu.exec_budget`. In SMP mode, invalidates `SharedTbStore` *first* and then re-loads `CodePageHartMask(P)` so any concurrent compiler is caught; pushes `P` into remote CPUs' `pending_smc_pages` under `cpu->smc_mu` and sets `has_pending_smc = true` (`release`). Each CPU drains its own queue at slice entry, inside `RunSlice`, before `ResolveMiss`, and on `fence.i` / `IC IALLUIS`.
- **Guest memory ordering & atomics:** `IrOp::FENCE` emits ARM64 `dmb ish` / `x86_64` `mfence` / IR `seq_cst` fence. RV64A (`AMO`/`LR`/`SC`), AArch64 (`LDXR`/`STXR`/`LDXP`/`STXP` + `FEAT_LSE`), `x86_64` (`LOCK`-prefixed RMW, `XCHG`, `CMPXCHG`, `CMPXCHG16B`), and page-table `A`/`D` updates use C++20 `std::atomic_ref` hardware atomics/CAS over DRAM; `SoftTlb` fast-path stores divert to `store_slow` while `reservation_valid != 0`.

---

## 4. `SmpCoordinator`: Safepoints, Power States, Broadcasts & WFI

### Deadlock-Free Safepoint Barrier (`RunAtSafepoint`, `IdleSafepointGuard`, `RunOnParkedCpu`)

Shared by `SharedTbStore` exhaustion resets (`RequestSharedFlush`), AArch64 inner-shareable broadcasts, and multi-CPU GDB all-stop pauses:
- **Zero lock nesting:** `safepoint_mu_`, `wake_mu_`, `SharedTbStore::mu_`, and `HvfVm/KvmVm::vcpu_mu_` are strictly disjoint (never nested).
- **Participant states:** Running CPUs poll `SafepointRequested()` and park in `CheckSafepoint()`. Both sleeping WFI CPUs and powered-off CPUs wrap `wake_mu_` in the unified RAII `IdleSafepointGuard` (calling `EnterWfiSafepoint()` *before* locking `wake_mu_` and `LeaveWfiSafepoint()` *after* unlocking `wake_mu_`), so idle/offline CPUs already count as parked without the leader touching `wake_mu_`. Exiting workers run `CpuExitGuard` (`OnThreadStop()` strictly before `MarkCpuExited()`).
- **Leader execution:** Releases `safepoint_mu_` before calling `KickRunningCpus()` (`hv_vm_->KickAllVcpus()` on HVF/KVM), waits until `parked_cpus_ >= total_active_cpus_`, **unlocks `safepoint_mu_` while `action()` runs** (keeping `safepoint_requested_ = true` so siblings remain frozen while blocking GDB sessions never stall WFI/offline transitions), then clears `safepoint_requested_`, wakes followers, and (when `wake_wfi_after == true`) bumps `wfi_wake_epoch_` and calls `NotifyWakeAll()` outside `safepoint_mu_`.
- **Owning-thread parked-CPU dispatch (`ScopedCpuThreadBind` + `RunOnParkedCpu`):** Tracks `thread_local t_bound_cpu_id`. When GDB steps a sibling HVF/KVM vCPU (which is thread-affine), `RunOnParkedCpu(target_cpu, task)` runs `task` inline if already on `target_cpu`'s thread, or dispatches `parked_task_` via `safepoint_cv_` onto `target_cpu`'s parked thread (`WaitSafepointRelease` executes `(*task)()` outside `safepoint_mu_` while all other CPUs stay parked).

### Secondary CPU Power-State (`WaitWhilePoweredOff`), Multi-Arch SMP Bring-Up & Broadcasts

All three architectures share `SmpCoordinator::WaitWhilePoweredOff(ctx)` (under `IdleSafepointGuard` + `wake_cv_`) for secondary CPU bring-up across `--smp 1..8`:

- **RISC-V (`riscv64` OpenSBI HSM):** Secondary harts boot in OpenSBI firmware and park in `WFI` until the primary hart invokes SBI HSM `HART_START` via CLINT/IMSIC MSIP IPIs.
- **AArch64 (`aarch64` PSCI 1.1 & Inner-Shareable Broadcasts):**
  - On ARM64 `virt` (JIT, IR, and HVF), secondary CPUs start with `powered_off_ = true` and park inside `SmpCoordinator::WaitWhilePoweredOff(ctx)` until `ShouldStop() || SafepointRequested() || HasPendingPowerOn() || !IsPoweredOff()`.
  - `PSCI CPU_ON` calls `target.RequestPowerOn(entry_pc, context_id)` (`release`) and wakes `SmpCoordinator`; the target thread calls `ConsumePendingPowerOn(ctx)` to reset on its own thread and enter execution. (Under Linux KVM with `in_kernel_psci == true`, secondary vCPUs sleep in-kernel inside `KVM_RUN` at 0% host CPU instead.)
  - **`TLBI *IS` / `IC IALLUIS` Broadcasts:** `BroadcastTlbFlush(origin_cpu_id, scope, vaddr, asid_scoped)` (`CRm == 3`) runs `RunAtSafepoint` and invokes `ctx->arch->FlushTlbLocal(...)` on all sibling CPUs (`VMALLE1IS`, `ASIDE1IS`, `VAE1IS`/`VAAE1IS`/`VALE1IS`/`VAALE1IS`). `BroadcastIcacheFlush(origin_cpu_id)` (`CRm == 1`) returns immediately with zero safepoint if no sibling has `ctx->has_pending_smc`, otherwise drains `pending_smc_pages` at a safepoint without wiping `CodeCache`.
- **`x86_64` (`q35` `INIT-SIPI-SIPI`, `trampoline_64.S` & LAPIC IPIs/Affinity):**
  - **Lock-free `X86Cpu::power_state_` machine (`src/machine/arch/x86_64/x86_cpu.{hpp,cpp}`):** BSP (CPU 0) boots directly into 64-bit Long Mode (`kPowerRunning = 0x000`); APs (`1..N-1`) boot parked in `kPowerOff` (`0x100`, `WAIT_FOR_SIPI`) inside `WaitWhilePoweredOff`.
  - **`INIT-SIPI-SIPI` without cross-thread races:** `X86ApicController` invokes `on_init_cb_` and `on_sipi_cb_` strictly *outside* `X86ApicController::mu_` and strictly *before* `irq_wake_cb_`. `RequestInit()` CAS-transitions running/unconsumed-SIPI CPUs to `kPowerInitPending` (`0x400`) without touching non-atomic `CpuState` from the sender thread. `RequestSipi(vector)` atomically CAS-accepts **both** `kPowerOff` and `kPowerInitPending` into `kPowerSipiPending | vector` (`0x200 | [7:0]`), guaranteeing a `SIPI` arriving closely behind `INIT` is never dropped.
  - **16/32→64 `trampoline_64.S` execution:** When the AP thread wakes, `ConsumePendingPowerOn(ctx)` performs the architectural Real Mode reset on its own thread (`CS = vector << 8`, `RIP = 0`, linear entry `vector * 4 KiB`), executing Linux's 16-bit Real Mode → 32-bit Protected Mode → 64-bit Long Mode trampoline (`trampoline_64.S`) seamlessly via `X86ExecMode::{REAL_16, PROT_32, LONG_64}`.
  - **LAPIC IPIs, TLB shootdowns & timers:** `X86ApicController` routes fixed, NMI, and shorthand broadcast IPIs (physical & logical flat/cluster modes) for Linux SMP rescheduling and TLB shootdown IPIs (`INVLPG`, `CR3` reload, `CR4.PGE` toggle), alongside per-CPU LAPIC One-Shot, Periodic, and `IA32_TSC_DEADLINE` timers.
  - **IOAPIC & PCIe MSI-X affinity routing:** 24-pin `IOREDTBL[0..23]` and Intel PCIe MSI/MSI-X writes (`0xFEE0'0000..0xFEEF'FFFF`) decode target APIC IDs / logical destination masks to route device interrupts directly to the configured vCPU's LAPIC `IRR`.

### Unified WFI / `HLT` Idle Scheduling (`HandleWfiIdle`)

Both `--smp 1` and `--smp N` (for JIT/IR across RV64 `WFI`, AArch64 `WFI`, and `x86_64` `HLT`; skipped under HVF/KVM where the host hypervisor handles guest `WFI` directly) share `wake_mu_` + `wake_cv_` + per-CPU `cpu_next_timer_[kMaxCpus]`:
- Snapshots `SnapshotWfiWakeMask(cpu_timer_deadline)` (incorporating per-CPU LAPIC timer deadlines on `x86_64`) and `wfi_wake_epoch_` before entering `IdleSafepointGuard` so the `wake_cv_` predicate inspects only lock-free board atomics (`PlatformBoard::HasPendingWfiIrq`).
- **All CPUs parked (`sleeping_cpus_ == num_cpus`):** Halts cleanly if no timer or external wake source (`stdin`, GDB, async VirtIO, active audio stream) exists; sleeps bounded real time (`[50 µs, 2 ms]`, or `10 ms` untimed) in wall-clock mode (Linux); or monotonically fast-forwards `board.AdvanceTimerTo(min_timer)` in instruction-tick mode (`xv6`/bare-metal).
- **Sibling CPU active (`sleeping_cpus_ < num_cpus`):** In wall-clock mode, waits on *this CPU's own* `next_timer` (`[50 µs, 2 ms]`) so short Linux SMP timers (`hrtimer`, RCU) never oversleep.

---

## 5. Global Lock-Ordering & Concurrency Reference

Every mutex in `prism` obeys a strict partial order enforced across all 641 unit/stress tests (with `--preset tsan` available for ThreadSanitizer verification):

| Subsystem | Strict Lock Order (Outer → Inner) | Key Invariants |
|---|---|---|
| **SMP, JIT & Accel** | `SmpCoordinator::safepoint_mu_`, `SmpCoordinator::wake_mu_`, `SharedTbStore::mu_`, `CpuContext::smc_mu`, `HvfVm/KvmVm::vcpu_mu_` | **Pairwise disjoint** (never nested); `KickRunningCpus()`, `on_ipi_wake_`, `on_irq_wake_`, and `NotifyWakeAll()` run strictly outside locks; `safepoint_mu_` unlocked before `action()` |
| **Platform MMIO & Interrupts** | `Uart16550::mu_` / `Pl011::mu_` / `SifiveUart::mu_` / `GoldfishRtc::mu_` / `Pl031::mu_` / `X86CmosRtc::mu_` / `X86AcpiPm::mu_` → `PlatformIrqController`<br>`M-Aplic::mu_` → `S-Aplic::mu_` (never nested with `Imsic::File::mu_`)<br>`Gicv3::mu_` / `X86ApicController::mu_` (leaf; `Gicv3Its` holds no mutex) | `Plic::mu_`, `Imsic::File::mu_`, `Gicv3::mu_`, and `X86ApicController::mu_` are leaf locks; `tx_callback_`, RTC timer schedule/cancel, `timer_poll_cb_`, `counter_now_fn_`, `on_init_cb_`, `on_sipi_cb_`, `msi_write_sink_`, and `on_irq_wake_` run strictly outside locks |
| **PCIe & MSI-X** | `PciHostBridge::config_mu_` → `{PciHostBridge::bar_mu_, PciDevice::msix_mu_, PciHostBridge::irq_mu_}`<br>`VirtioTransport::mu_` → `PciDevice::msix_mu_` (released before `WriteMsi`) → `{Imsic::File::mu_, Gicv3::mu_, X86ApicController::mu_}`<br>`VirtioTransport::mu_` → `PciHostBridge::irq_mu_` → `PlatformIrqController` | `bar_mu_` is a pure leaf lock released *before* `PciDevice::Bar{Read,Peek,Write,ZeroBlock}()`; `msix_mu_` released *before* `WriteMsi` |
| **VirtIO & Async I/O** | `VirtioTransport::mu_` → `{PlatformIrqController, CpuContext::smc_mu, AsyncIoPool::mu_, VirtioAsyncDispatcher::mu_, VirtioBlkBackend::flush_mu_, UserNetBackend::tx_mu_ → IoEventLoop::task_mu_}` | Never reversed; `VirtioAsyncDispatcher::mu_` and `VirtioBlkBackend::flush_mu_` never nested; `ResetAndDrain` drops `VirtioTransport::mu_` before `DrainAsync()`; blocking host syscalls never run under `VirtioTransport::mu_` |
| **Display & Audio** | `VirtioTransport::mu_` → `VncServer::fb_mu_` → `IoEventLoop::task_mu_`<br>`VirtioTransport::mu_` → `HostAudioBackend::post_mu_` → `IoEventLoop::task_mu_`<br>CoreAudio RT: `ca_mu_` → `post_mu_` → `task_mu_` | `VncServer::cb_mu_` leaf copied before invoking callbacks on `IoEventLoop`; `CoreAudioOutput::SetWakeCallback()` swaps `std::shared_ptr<const WakeCallback>` under `ca_mu_` (allocating/freeing targets strictly outside lock) so the RT callback only bumps a refcount; CoreAudio RT thread never touches `VirtioTransport::mu_`; `IoEventLoop` completions acquire `VirtioTransport::mu_` → `irq_ctrl` |
| **Cadence GEM (`sifive_u`)** | `CadenceGem::mu_` → `UserNetBackend::tx_mu_` → `IoEventLoop::task_mu_`<br>`CadenceGem::mu_` → `PlatformIrqController` | `Reset()` never calls `net_backend_->Reset()` while `IoEventLoop` is running |
| **Host Event Loop** | `IoEventLoop::lifecycle_mu_` → `IoEventLoop::task_mu_` → `SyncOp::mu` | Never held across user callbacks or `io_thread_.join()`; `Post()` takes only `task_mu_` (non-blocking) |
| **Sandboxed FUSE & DAX** | `FuseServer::inode_mu_` → `FuseHandleTable::mu_` → `DaxWindow::mu_` | Never reversed; data/handle opcodes and `HandleOpendir` never hold `inode_mu_`; `::close(fd)`, `::mmap`/`::munmap`/`::msync`, and DAX reads/writes run outside locks (DAX SHM uses shared lock on `DaxWindow::mu_` and never touches `VirtioTransport::mu_`) |
| **GDB Stub** | `GdbStub::client_fd_` is `std::atomic<int>` (lock-free); breakpoints/watchpoints mutated only inside `RunAtSafepoint` | `CloseClient` exchanges `client_fd_` to `-1` before `::close(fd)`; `SyncWatch(false)` barrier completes before socket close |
