# `prism` `0.2.0` Architecture Consolidation & Code Health Design

**Date:** 2026-12-21
**Status:** Approved
**Target Version:** `0.2.0` (breaking changes explicitly permitted on internal C++ APIs, directory/module boundaries, CLI edge options, and telemetry field names)
**Delivery Branch:** `main` (direct, grouped semantic commits — no feature branch, no `phase*` commit prefixes)

---

## 1. Intent & Why

`prism` has grown rapidly from a RISC-V-only emulator (`0.1.0`) into a full-system, multi-architecture JIT/hypervisor emulator supporting **`riscv64` (`virt`, `sifive_u`)**, **`aarch64` (`virt`, JIT + HVF/KVM)**, and **`x86_64` (`q35`, SMP 1..8, VirtIO 1.2 + DAX, desktop VNC/audio, GDB, guest hardware debug)**, currently passing 617/617 CTests at ~1,281 MIPS on x86_64 JIT.

That rapid multi-architecture expansion left real structural debt across every layer:
- **Core state & Layer-0 leakage:** `CpuState` still carries RV64-only (`priv`, `fcsr`) and AArch64-only (`nzcv`, `fpcr`, `fpsr`) fields plus 4 non-JIT `reservation_*` fields; `core/types.hpp` exports RV64-only `PrivMode` and `AiaMode`; `TrapCause::EncodedCause()` hardcodes RV64 `mcause`/`scause` encoding; `SoftTlb` still carries RV64 bank names and an AArch64-specific `bit[55]` assumption; `bool napot_active` leaks an RV64 `Svnapot` concept across 10+ generic JIT/machine files.
- **IR & JIT legacy shims:** `READ_NZCV` / `WRITE_NZCV` duplicate `READ_CPU_U64` / `WRITE_CPU_U64`; `IrRuntimeHooks` carries duplicate `guest_load`/`guest_load_flags` pairs and RV64 magic fault codes (`5`, `7`); `CBO_ZERO` uses an RV64 mnemonic for a generic 64-byte cache-line zero op; dead offsets (`kFpcrOffset`, `kFpsrOffset`), dead helpers (`HelperX86Mul128`), and legacy compat parameters (`TbCache::Insert(..., phys_page1)`) remain.
- **Debug / Machine / Board / HW duplication & leaks:** `src/debug/` still has a DAG exemption (`DEBUG_ARCH_ALLOWED_FILES`) solely for RV64 `gdb_target_xml.*`; `PlatformIrqController` still carries 4 RV64-only virtual methods; `Machine` retains RV64 `kDramBase = 0x8000'0000`, `Csrs()`, and triple-duplicated teardown; `MachineConfig` uses `*_explicit` booleans and triple-validates options across `main.cpp`/`board_factory`/`Machine`; timers, RTCs, UART FIFOs, endianness helpers, and POSIX socket setup are copy-pasted 3–10x across hardware and host modules.
- **3 subtle concurrency / edge-case bugs** uncovered during the pre-`0.2.0` audit (`VirtioAsyncDispatcher`/`AsyncIoPool` lost wakeup, `X86Mmu::CheckWatchpoint` duplicating `MatchWatchpoint` with wrong reported address, `ArmVirtBoard::HasPendingWfiIrq` ignoring `wake_mask == 0`).
- **Oversized monolithic files & docs rot:** 13 source files exceed 1,200–3,068 LOC, 8 test files exceed 3,000–4,663 LOC, `tests/system/` duplicates harness helpers 3–5x, `--stats` mislabels `direct_chains_installed` as `direct_chain_hits`, `vcpkg.json` omits `x86_64` and `0.2.0`, `--version` does not exist, and `docs/superpowers/` holds 2,283 LOC of historical implementation plans while `docs/x86_64.md` is missing.

`0.2.0` pays down all of this debt in one clean, staged architectural pass so the repository enters its next development cycle genuinely arch-neutral, lean, and maintainable.

---

## 2. Goals, Non-Goals & Breaking Changes

### Goals
1. **Fix all 3 audited correctness/concurrency bugs first**, with targeted regression tests.
2. **Purify Layer 0 (`core/`) and Layer 1 (`jit/ir/`, `jit/backend/`, `debug/`)** so `CpuState`, `core/types.hpp`, `IrOp`, `IrRuntimeHooks`, `SoftTlb`, `TbKey`/`TbCache`, and `src/debug/` contain **zero** guest-ISA-specific fields, enums, or DAG exemptions.
3. **Consolidate shared infrastructure** across `core/`, `host/`, `hw/`, and `machine/` (endianness, exclusive monitor, system counters, RTC alarms, UART FIFOs, socket setup, `HostIoSession` RAII, declarative `BoardDescriptor`, `MachineConfig` `std::optional` single-point validation, stripped `PlatformIrqController`).
4. **Split oversized source files (>1,500 LOC) and monolithic test suites (>3,000 LOC)** by clear responsibility without changing algorithms or regressing JIT performance.
5. **Ship a clean `0.2.0` release surface:** CMake + `vcpkg.json` `0.2.0`, generated `prism/version.hpp`, `--version`/`-V`, cleaned CLI (`--net` / `--hostfwd`), fixed `--stats` field (`direct_chains_installed`), consolidated permanent `docs/` (including new `docs/x86_64.md`), and complete removal of `docs/superpowers/`.

### Non-Goals & Anti-Goals
- **No new guest architectures or hardware features** (e.g., no `x86_64` KVM/HVF, no new VirtIO devices, no AVX/AVX2).
- **No rewrite of `x86_decoder.cpp` into a Python `.def` code generator.** `x86_decoder.cpp` is already table-driven via four compile-time 256-entry `constexpr OpcodeTable` maps (`kMap1`, `kMap0F`, `kMap0F38`, `kMap0F3A`) and `kSimdQuadTable`; `0.2.0` preserves that verified `constexpr` table architecture and splits the file cleanly by responsibility (`x86_decode_tables`, `x86_decode_x87`, `x86_decoder`).
- **No extra `CMakeLists.txt` files in pure organizational subdirectories.** The existing 9 `CMakeLists.txt` files strictly mirror the 6 static library DAG targets (`core`, `debug`, `host`, `jit`, `hw`, `machine`), top-level project, `prism` executable, and `tests`.
- **No JIT performance regression:** hot-path instruction counts for `CpuState` register access, SoftTLB probing, JumpCache lookup, and direct chaining must remain identical (verified via MIPS benchmark parity).

### Explicit `0.2.0` Breaking Changes
1. **Internal C++ APIs & headers:**
   - `CpuState` layout changes (arch-specific fields moved to `arch_u64[]` or per-arch structs; `fpr` renamed to `vreg_lo`).
   - `PrivMode` moves from `core/types.hpp` to `core/arch/riscv/rv_defs.hpp`; `AiaMode` moves from `core/types.hpp` to `machine/platform_config.hpp`; `TrapCause::EncodedCause()` moves to `core/arch/riscv/trap.hpp`.
   - `IrOp::READ_NZCV` / `WRITE_NZCV` removed; `IrOp::READ_FPR` / `WRITE_FPR` renamed to `READ_VREG_LO` / `WRITE_VREG_LO`; `IrOp::CBO_ZERO` renamed to `CACHE_ZERO_64`; `IrRuntimeHooks` collapses `guest_load`/`guest_load_flags` and `guest_store`/`guest_store_flags` into single signatures taking `uint8_t mem_flags`.
   - `SoftTlb` bank enum renamed from RV64-centric `TlbBank::{USER, SUPERVISOR, SUPERVISOR_SUM, MACHINE}` to arch-neutral `TlbBank::{USER, KERNEL, KERNEL_USER_ACCESS, BARE}`.
   - `src/debug/gdb_target_xml.{hpp,cpp}` moves to `src/machine/arch/riscv/riscv_gdb.{hpp,cpp}`; `DEBUG_ARCH_ALLOWED_FILES` removed from `scripts/check_include_dag.py`.
   - `Machine::kDramBase` and `Machine::Csrs()` removed (RV64 tests access CSRs via a test helper or `ArchCpu` cast in test code, keeping `Machine` strictly arch-neutral).
   - `PlatformIrqController` drops RV64-only `MeipPending`, `SeipPending`, `HartImsicTarget`, `AsPlic` (RV64 boards/controllers expose a dedicated `RiscvIrqController : public PlatformIrqController` sub-interface).
   - `MachineConfig` drops `*_explicit` booleans in favor of `std::optional<...>` fields and pre-parsed typed configs (`std::optional<VncConfig>`, `AudioConfig`).
2. **CLI & Telemetry:**
   - Add `--version` / `-V` printing `prism 0.2.0`.
   - Remove redundant inline `,hostfwd=...` parsing inside `--net` — canonicalize on `--net none|user` plus repeatable `--hostfwd tcp:[bind]:<hport>-[gip]:<gport>` (which implicitly enables `--net user` unless `--net none` was explicitly passed). *(Internal `prism` tests/scripts using `--net user,hostfwd=...` are migrated to `--net user --hostfwd ...`; `scripts/linux_tools/env.py` invokes QEMU's own `-netdev ...,hostfwd=...` and stays untouched.)*
   - Reject `--htif` with a validation error on non-RV64 architectures (`aarch64`, `x86_64`) as well as under `hvf`/`kvm` (matching the existing `--htif` help text `"riscv64 only"` instead of silently ignoring it).
   - Rename `ExecStats::direct_chain_hits` → `direct_chains_installed` and stderr `--stats` label `direct_chain_hits` → `direct_chains_installed` across C++, `tests/system/benchmark_qemu.py`, `tests/system/conftest.py`, and `docs/`.

---

## 3. Architectural Design by Subsystem

### 3.1 Priority-0 Correctness & Concurrency Fixes

Before refactoring any interfaces, fix the three audited edge-case bugs and lock each with a unit test:

1. **`VirtioAsyncDispatcher` + `AsyncIoPool` Lost-Wakeup & Generation Race**
   - **Root cause:** In `VirtioAsyncDispatcher::DrainQueue()` (`src/hw/virtio/virtio_async_dispatcher.hpp:121-124`), if `pool_->TryReserve()` returns `false`, another worker can free a slot in `AsyncIoPool::WorkerLoop()` / `CancelReservation()` and run capacity watchers *before* `pending_redrain_[queue_idx].store(true)` executes — permanently stranding the queue with no future wakeup. Additionally, the watcher callback in `virtio_async_dispatcher.cpp` does not re-check `reset_gen_` after acquiring `VirtioTransport::mu_`, and `AsyncIoPool::active_watcher_calls_` is shared globally across all watchers so unregistering one watcher can spuriously wait on unrelated watchers.
   - **Fix:**
     - Inside `DrainQueue`, set `pending_redrain_[queue_idx].store(true, std::memory_order_seq_cst)` **before** re-checking `pool_->TryReserve()` (classic Dekker store-then-recheck pair matching `WorkerLoop()` / `CancelReservation()`'s decrement-then-notify under `mu_` / `seq_cst`). If the second `TryReserve()` succeeds, clear `pending_redrain_[queue_idx]` and continue popping; if it fails, `pending_redrain_` is guaranteed visible to any subsequent slot release capacity watcher.
     - Capture `gen = ResetGen()` before `WithLockedAccess` in the capacity watcher and re-verify `gen == ResetGen()` inside the lock before re-draining.
     - Track per-watcher `in_flight` state in `AsyncIoPool` so `UnregisterCapacityWatcher(id)` waits only for that watcher ID's active invocations.

2. **`X86Mmu::CheckWatchpoint` Duplication & Fault-Address Mismatch**
   - **Root cause:** `src/core/arch/x86_64/x86_mmu.cpp:393-423` hand-rolls overlap checking instead of calling `MatchWatchpoint()` (`src/core/cpu/watchpoint.hpp:104-143`) and reports `wp.addr` rather than the canonical `std::max(vaddr, wp.addr)` hit address.
   - **Fix:** Delegate directly to `MatchWatchpoint(...)`, matching RV64 and AArch64 behavior identically.

3. **`ArmVirtBoard::HasPendingWfiIrq` Powered-Off CPU Mask Bug**
   - **Root cause:** `src/machine/boards/arm_virt/arm_virt_board.cpp:346-356` checks `gic_->HasWakePending(cpu_id)` without honoring `wake_mask == 0` (powered-off CPUs in PSCI), allowing `SmpCoordinator::HandleWfiIdle()`'s `any_sibling_waking()` to treat a stale wake flag on a powered-off CPU as an active wakeup.
   - **Fix:** Return `false` immediately when `wake_mask == 0` (or CPU is not powered on), matching `VirtBoard` and `Q35Board`.

---

### 3.2 `CpuState` Purification & Layer-0 (`core/`) Cleanup

#### Target `CpuState` Layout (`src/core/cpu/cpu_state.hpp`)

```cpp
inline constexpr size_t kNumArchHotU64 = 16;

struct CpuState {
  // Architectural register banks (strictly arch-neutral; offset 0 = gpr[0]).
  uint64_t gpr[kNumGprs]{};         // Integer GPRs (RV64 x0..x31, AArch64 X0..X30/SP, x86 RAX..R15)
  uint64_t pc = 0;                  // Next guest PC, or faulting PC on synchronous trap
  int64_t exec_budget = 0;          // Signed JIT slice budget (mirrored in host pinned reg)
  int64_t slice_start_budget = 0;   // Anchor budget for lazy instret delta accounting
  uint64_t instret = 0;             // Total retired guest instructions
  uint64_t cpu_id = 0;              // Logical CPU index (0..kMaxCpus-1)

  // Fast-path flags inspected/written inline by JIT code (all within ARM64 ldrb/strb 4 KiB window).
  bool reservation_valid = false;   // Cleared by JIT store stubs; details live in ExclusiveReservation
  bool trap_pending = false;        // Set by slow-path/helper on synchronous architectural trap
  bool debug_exit_pending = false;  // Set by helper on host GDB pre-access watchpoint hit
  TrapCause pending_trap{};         // Arch-neutral {is_interrupt, code, tval} payload

  // Hot JIT runtime pointers.
  void* tlb_ptr = nullptr;          // Active SoftTlbEntry* bank (pinned in host reg)
  void* jump_cache_ptr = nullptr;   // JumpCacheEntry* indirect-branch cache
  void* machine_ptr = nullptr;      // Owning per-arch runtime env pointer for C-ABI helpers

  // Translation Block exit/chaining handoff.
  uint64_t exit_reason = 0;         // JitExitReason written by TB exit stub
  uint64_t exit_slot_addr = 0;      // Host addr of patchable branch slot for direct chaining
  uint64_t next_pc = 0;             // Guest target PC to resume or chain toward
  uint64_t pc_page_base = 0;        // Active 4 KiB virtual page base (pc & ~0xFFF) for pcrel TBs

  // Optional inline JIT telemetry counters.
  uint64_t tlb_hits = 0;
  uint64_t indirect_cache_hits = 0;

  // Unified 128-bit FP/SIMD vector register bank (split lo/hi for 64-bit IR temps).
  uint64_t vreg_lo[kNumFprs]{};     // Low 64-bit lanes (RV64 f0..f31, AArch64 V0..V31 lo, x86 XMM/x87 lo)
  uint64_t vreg_hi[kNumFprs]{};     // High 64-bit lanes (AArch64 V0..V31 hi, x86 XMM hi / x87 exp)

  // Arch-neutral bank of 16 hot 64-bit per-ISA control/flag/TLS slots accessed
  // inline via READ_CPU_U64 / WRITE_CPU_U64 (`[base, #off]`, zero C-ABI calls).
  uint64_t arch_u64[kNumArchHotU64]{};
};
```

**Size & ABI verification:** `sizeof(CpuState)` shrinks from ~1,120 bytes to ~1,048 bytes (well under 4 KiB); every 8-byte field stays 8-byte aligned and every `bool` flag stays in single-instruction ARM64 `ldrb`/`strb` range.

#### Per-Architecture `arch_u64[16]` Slot Allocation
Every guest architecture defines its own slot namespace and inline typed accessors inside `src/core/arch/<arch>/`:

| Slot | `riscv` (`rv_slot::*` in `core/arch/riscv/rv_defs.hpp`) | `aarch64` (`a64_slot::*` in `core/arch/aarch64/a64_defs.hpp`) | `x86_64` (`x86_slot::*` in `core/arch/x86_64/x86_defs.hpp`) |
|---|---|---|---|
| `0` | `kPriv` (`PrivMode` stored as `uint64_t`) | `kPstate` | `kCcOp` |
| `1` | `kFcsr` (`frm[7:5] \| fflags[4:0]`) | `kTpidrEl0` | `kCcDst` |
| `2` | *(reserved)* | `kTpidrEl1` | `kCcSrc` |
| `3` | *(reserved)* | `kTpidrroEl0` | `kCcSrc2` |
| `4` | *(reserved)* | `kSpEl0` | `kRflags` |
| `5` | *(reserved)* | `kNzcv` *(moved from `CpuState::nzcv`)* | `kFsBase` |
| `6` | *(reserved)* | `kFpcr` *(moved from `CpuState::fpcr`)* | `kGsBase` |
| `7` | *(reserved)* | `kFpsr` *(moved from `CpuState::fpsr`)* | `kMxcsr` |
| `8..15` | *(free)* | *(free)* | *(free)* |

Key consequences:
- **RV64:** `RvPriv(cpu)` / `SetRvPriv(cpu, PrivMode)` and `RvFcsr(cpu)` / `SetRvFcsr(cpu, uint32_t)` provide zero-overhead inline access with no extra pointer dereferences in `fp_helpers.cpp`, `csr.cpp`, `trap.cpp`, or `mmu.cpp`. `PrivMode` and `PrivModeName` move out of `core/types.hpp` into `core/arch/riscv/rv_defs.hpp`. `TrapCause::EncodedCause()` moves out of `core/cpu/cpu_state.hpp` into `RiscvEncodeCause(const TrapCause&)` in `core/arch/riscv/trap.hpp`.
- **AArch64:** `A64Nzcv(cpu)`, `A64Fpcr(cpu)`, `A64Fpsr(cpu)` replace `cpu.nzcv`, `cpu.fpcr`, `cpu.fpsr`. `a64_translator` emits `READ_CPU_U64(a64_slot::kNzcv)` / `WRITE_CPU_U64(a64_slot::kNzcv)`, producing identical single-instruction `[base, #off]` host code. `accel_execution_engine.cpp` reads/writes `A64Nzcv`/`A64Fpcr`/`A64Fpsr` directly.
- **x86_64:** Deletes all dead `cpu.priv = ...` mirror assignments (`x86_sysregs.cpp`, `x86_trap.cpp`, `x86_gdb.cpp`); x86 already uses `sysregs.Cpl()` as its single source of truth.
- **Shared Exclusive Monitor (`src/core/cpu/exclusive_reservation.hpp`):**
  - Small arch-neutral POD struct `{ uint64_t paddr = 0; uint64_t value_lo = 0; uint64_t value_hi = 0; uint8_t size = 0; }` with `Set(...)`, `Matches(...)`, and `Clear()` helpers.
  - Owned by `RuntimeEnv` (RV64) and `A64Mmu` (AArch64). `CpuState::reservation_valid` remains the single 1-byte fast-path validity bit cleared by JIT store stubs and trap handlers.

#### Other Layer-0 (`core/`) Cleanups
- **`src/core/endian.hpp`:** Centralize `LoadLe16/32/64`, `StoreLe16/32/64`, `LoadBe16/32/64`, `StoreBe16/32/64`, and `AppendLe*`/`AppendBe*` buffer helpers. Replace all 10+ duplicated anonymous-namespace copies across `core/`, `hw/`, `host/`, and `machine/`.
- **`src/core/mmu/dram_atomic.hpp`:** Consolidate duplicated 1/2/4/8-byte DRAM atomic RMW and CAS loops used by `riscv/runtime_helpers.cpp`, `aarch64/a64_mmu.cpp`, and `x86_64/x86_runtime_helpers.cpp` (preserving `std::atomic_ref` natural-alignment checks).
- **`src/core/mmu/soft_tlb.{hpp,cpp}`:**
  - Rename `TlbBank::{USER, SUPERVISOR, SUPERVISOR_SUM, MACHINE}` → `TlbBank::{USER, KERNEL, KERNEL_USER_ACCESS, BARE}` (update comments and all arch callers).
  - Replace hardcoded AArch64 `bit[55]` check in `FlushLowHalf*` with an explicit parameter or clearly documented split-address-space predicate (`FlushHalfByBit(uint8_t split_bit, bool match_high)` / thin `FlushLowHalf(uint8_t split_bit = 55)`), removing hidden arch assumptions from `SoftTlb`.
- **`src/core/mmu/address_space.{hpp,cpp}`:** Add multi-segment-safe `std::optional<Addr> HostPtrToPhys(const uint8_t* host_ptr) const noexcept` (replacing all reverse `DramBase() + (host_addr - DramHostPtr(DramBase(), 0))` math in `riscv/mmu.cpp` and `aarch64/a64_mmu.cpp`) and `std::optional<DramSegment> PrimaryDramSegment() const noexcept` (used by `boot_loader.cpp` and `elf_loader.cpp`), then delete legacy single-segment `DramBase()` / `DramSize()`.
- **`src/core/types.hpp`:** Remove `PrivMode`, `PrivModeName`, and `AiaMode`. Update comments mentioning pre-refactor paths (`src/runtime/`, `src/frontend/`, `src/ir/`).
- **Dead code in `core/arch/x86_64/`:** Delete unused `X86HelperTable::mul_128` + `HelperX86Mul128` (and its unit test in `tests/unit/test_x86_core.cpp`) and deduplicate `kX86RflagsValidMask`.

---

### 3.3 Layer-1 Purification: `jit/ir/`, `jit/backend/`, and `debug/`

#### `src/jit/ir/`
- **Delete `READ_NZCV` / `WRITE_NZCV`** from `ir_ops.def`, `ir_builder.{hpp,cpp}`, `ir_interpreter.cpp`, `ir_optimizer.cpp` (removing the redundant 32-slot `nzcv_bank`!), `ir_printer.cpp`, `ir_verifier.cpp`, `arm64_lower.cpp`, and `x86_64_lower.cpp`.
- **Rename `READ_FPR` / `WRITE_FPR` → `READ_VREG_LO` / `WRITE_VREG_LO`** (symmetric with `READ_VREG_HI` / `WRITE_VREG_HI`).
- **Rename `CBO_ZERO` → `CACHE_ZERO_64`** (generic 64-byte aligned cache-block zeroing op used by RV64 `cbo.zero` and AArch64 `DC ZVA`; also rename `IrRuntimeHooks::cbo_zero` → `cache_zero_64` and `JitHelperTable::cbo_zero` → `cache_zero_64`).
- **Purify `IrRuntimeHooks` (`src/jit/ir/ir_interpreter.hpp`):**
  - Collapse `guest_load` + `guest_load_flags` into a single `guest_load(CpuState&, Addr vaddr, MemWidth width, uint8_t mem_flags, Addr pc, uint16_t insns, uint64_t& out)`.
  - Collapse `guest_store` + `guest_store_flags` into a single `guest_store(CpuState&, Addr vaddr, uint64_t val, MemWidth width, uint8_t mem_flags, Addr pc, uint16_t insns)`.
  - Delete duplicate `IrHelperFn` typedef and reuse `HelperFn` from `core/cpu/jit_helpers.hpp`.
  - Replace RV64 magic `unbound_load_fault_code = 5ULL` / `unbound_store_fault_code = 7ULL` with neutral `0ULL` (arch tests that expect a specific fault code set it explicitly).
- **`ir_printer.cpp` & `ir_verifier.cpp`:** Print non-zero `mem_flags` (`inst.imm`) on `GUEST_LOAD`/`GUEST_STORE`, and verify `inst.imm <= 0xFF` in `ir_verifier.cpp`.

#### `src/jit/backend/`
- **Remove dead `jit_abi` offsets:** Delete `kNzcvOffset`, `kFpcrOffset`, `kFpsrOffset` from `jit_abi_offsets.hpp`; rename `kFprOffset` → `kVregLoOffset`.
- **Purge RV64/arch leaks from `tb_types.hpp`, `tb_cache.{hpp,cpp}`, `local_vaddr_cache.hpp`, `shared_tb_store.hpp`:**
  - Remove `GuestArch::RISCV64` default on `TbKey::arch` (callers must supply arch explicitly, or initialize via explicit constructor/designated initializer).
  - Delete `PrivBankIndex(PrivMode)` from `tb_types.hpp`/`tb_cache.hpp` — `TbCache` and `LocalVaddrCache` take arch-neutral `uint8_t priv_bank` (`0..kMaxPrivBanks - 1`).
  - Replace `bool napot_active` across `tb_cache.{hpp,cpp}`, `local_vaddr_cache.hpp`, `execution_engine.{hpp,cpp}`, `arch_cpu.hpp`, `machine.cpp`, and runtime envs with arch-neutral `uint8_t inv_page_shift` (`12` for 4 KiB single-page invalidation; `16` for 64 KiB NAPOT; `> 12` triggers aligned range invalidation of `1ULL << inv_page_shift` bytes).
  - Remove legacy `TbCache::Insert(..., phys_page1)` overload/parameter if all callers already pass the full `TbMeta` or clean two-page span.
  - Unify shared SMP code-cache default to **`64 MiB`**: set `SharedTbStore::kDefaultCapacityBytes = 64 MiB` (matching its existing comment, keeping ARM64 `±128 MiB` direct-branch headroom, and preserving current SMP behavior), delete redundant `Machine::kSmpCodeCacheBytes`, and make `machine.cpp` + `machine_config.hpp` + `docs/{smp,architecture}.md` reference `SharedTbStore::kDefaultCapacityBytes` (`64 MiB`) as the single source of truth (single-CPU private `CodeCache::kDefaultCapacityBytes` remains `128 MiB`).

#### `src/debug/` — 100% Arch-Neutral
- **Move `src/debug/gdb_target_xml.{hpp,cpp}` → `src/machine/arch/riscv/riscv_gdb.{hpp,cpp}`.**
- **Extract AArch64 GDB Target XML & register marshaling from `src/machine/arch/aarch64/aarch64_cpu.cpp` → `src/machine/arch/aarch64/a64_gdb.{hpp,cpp}`** (matching `src/machine/arch/x86_64/x86_gdb.{hpp,cpp}` and `src/machine/arch/riscv/riscv_gdb.{hpp,cpp}`).
- **Delete `DEBUG_ARCH_ALLOWED_FILES`** from `scripts/check_include_dag.py` and update `tests/scripts/test_check_include_dag.py` so **zero** files under `src/debug/` may ever include `core/arch/*`.

---

### 3.4 Shared Hardware, Host & Machine Infrastructure Consolidation

#### `src/host/`
- **POSIX Socket Helper (`src/host/io/socket_utils.{hpp,cpp}`):** Extract duplicated `SIGPIPE`/`SO_NOSIGPIPE`, `O_NONBLOCK`, `FD_CLOEXEC`, `SO_REUSEADDR`, and loopback/wildcard `bind()`+`listen()` boilerplate shared across `gdb_stub.cpp`, `vnc_server.cpp`, and `user_net_backend.cpp`.

#### `src/hw/`
- **`SystemCounter` (`src/hw/timer/system_counter.{hpp,cpp}`):** Extract shared virtual-time counter, scale/divisor, wall-time anchor, and next-deadline logic currently duplicated 3x across `Clint`, `ArmSystemCounter`, and `X86SystemCounter`.
- **`RtcAlarmTimer` (`src/hw/rtc/rtc_alarm_timer.{hpp,cpp}`):** Extract shared UTC epoch offset + alarm deadline scheduling helper duplicated 3x across `GoldfishRtc`, `Pl031`, and `X86CmosRtc`.
- **`SerialFifoCore` (`src/hw/uart/serial_fifo_core.{hpp,cpp}`):** Extract shared bounded RX FIFO + TX sink callback + `ConsoleDevice` wiring duplicated 3x across `Uart16550`, `Pl011`, and `SifiveUart`.
- **Clean `PlatformIrqController` (`src/hw/intc/irq_controller.hpp`):**
  - Base `PlatformIrqController` keeps strictly arch-neutral methods: `RegisterMmio`, `SetIrq`, `SetIrqWakeCallback`, `WriteMsi`, `Reset`.
  - Introduce `RiscvIrqController : public PlatformIrqController` (in `src/hw/intc/riscv_irq_controller.hpp`) owning `MeipPending`, `SeipPending`, `HartImsicTarget`, and `AsPlic` — inherited by `Plic` and `AiaController`.
  - Change `AiaController` constructor from `AiaMode` to `bool enable_imsic` so `hw/intc/` has zero dependency on `AiaMode`.

#### `src/machine/`
- **Move `AiaMode` into `src/machine/platform_config.hpp`** alongside `BoardKind` and `VirtioTransportMode`.
- **Shared `ComputeDramBytes(size_t ram_mb, uint64_t max_dram_bytes)`** in `src/machine/platform_config.hpp` (deduplicating 4 identical copies across `virt_board.cpp`, `sifive_u_board.cpp`, `arm_virt_board.cpp`, `q35_board.cpp`).
- **Shared FDT/DTB Placement & Boot Helpers** in `src/machine/boot/boot_loader.{hpp,cpp}` (deduplicating DTB alignment/placement and initrd bounds checks across `virt_fdt.cpp`, `sifive_u_fdt.cpp`, `arm_virt_fdt.cpp`).
- **Declarative `BoardDescriptor` Registry (`src/machine/board_factory.{hpp,cpp}`):**
  - Replace scattered `switch (arch)` / `switch (board_kind)` capability checks across `main.cpp`, `board_factory.cpp`, and `machine.cpp` with a single static `BoardDescriptor` table indexed by `(GuestArch, BoardKind)` declaring: `min_cpus`, `max_cpus`, `default_cpus`, `supports_mmio_virtio`, `supports_pci_virtio`, `supports_virtio_console`, `supports_aia`, `supports_bios`, `supports_dtb`, `supports_htif`, `supports_hvf`, `supports_kvm`, and board factory callback.
  - Explicit validation rules driven directly by `BoardDescriptor` + `std::optional` config fields:
    - If `cfg.platform.virtio_transport.has_value()`: reject if `!desc.supports_pci_virtio && !desc.supports_mmio_virtio` (preserving `sifive_u`'s rejection of any explicit `--virtio-transport`), or if the requested transport is unsupported on that board (e.g. `mmio` on `q35`).
    - If `cfg.platform.console_mode == ConsoleMode::VIRTIO`: reject when `!desc.supports_virtio_console` (`sifive_u`), while `ConsoleMode::AUTO` and `ConsoleMode::UART` remain accepted on all boards.
    - If `cfg.runtime.enable_htif`: reject whenever `!desc.supports_htif` or `exec_mode` is `HVF`/`KVM` (making `--htif` consistently RISC-V-only instead of silently ignored on `aarch64`/`x86_64`).
- **`MachineConfig` Single-Point Parsing & Validation (`src/machine/machine_config.hpp` split out of `machine.hpp`):**
  - Replace `virtio_transport_explicit`, `console_virtio_explicit`, `virtio_fs_dax_explicit` with `std::optional<VirtioTransportMode>`, `std::optional<ConsoleMode>`, `std::optional<uint32_t> virtio_fs_dax_mb` (plus `std::optional<BoardKind>`, `std::optional<uint32_t> num_cpus`, `std::optional<std::string> isa_str`).
  - Store pre-parsed `std::optional<VncConfig>` and `AudioConfig` instead of raw strings so `main.cpp` parses once and `Machine::Create` / `BoardFactory` validate once without re-parsing strings.
  - Resolve HVF/KVM default DAX (`0` when `virtio_fs_dax_mb` is `std::nullopt`) in ONE single place inside `Machine::Create` / config normalization rather than duplicating between `main.cpp` and `machine.cpp`.
- **`HostIoSession` RAII (`src/machine/host_io_session.{hpp,cpp}`):**
  - Encapsulates `io_loop_`, `console_`, `user_net_`, `vnc_server_`, `audio_backend_` startup and deterministic reverse-order teardown, eliminating the 3x duplicated teardown blocks in `machine.cpp`.
- **Arch-neutral `Machine` (`src/machine/machine.{hpp,cpp}`):**
  - Remove RV64 `Machine::kDramBase = 0x8000'0000ULL` and `Machine::Csrs()` + `RiscvCsrsFromArchCpu` (updating the two RV64 unit tests in `tests/unit/test_machine_elf.cpp` to read CSRs via a small RV64 test accessor or direct `RiscvCpu` helper).
  - Move HTIF `tohost` polling behind an optional `PlatformBoard::PollHostExit(int& exit_code)` hook (overridden only by RV64 boards when `--htif` is enabled), keeping `machine.cpp` free of RV64 HTIF specifics.
  - Add a scoped `WatchpointSuppressGuard` RAII helper in `gdb_session_controller.cpp` replacing manual `SetSuppressWatchpointsOnce(true)` / `(false)` pairs.
  - Merge duplicate `PoweredOffSafepointGuard` and `WfiSafepointGuard` into one parameterized `IdleSafepointGuard` in `smp_coordinator.cpp`.

---

### 3.5 Oversized Source & Test File Splitting

Target: keep production `.cpp` files under ~1,200 LOC and test `.cpp` files under ~1,500 LOC where natural domain seams exist. Every split preserves existing CMake library targets (no new `CMakeLists.txt` files) and keeps `scripts/check_include_dag.py` at 0 violations.

#### Production Source Splits
| Current File (LOC) | Split Into |
|---|---|
| `src/core/arch/x86_64/x86_simd_helpers.cpp` (3,068) | `x86_simd_int.cpp`, `x86_simd_fp.cpp`, `x86_simd_sse4.cpp`, `x86_simd_internal.hpp` |
| `src/jit/frontend/x86_64/x86_decoder.cpp` (2,859) | `x86_decode_tables.{hpp,cpp}` (4 `constexpr` maps + `kSimdQuadTable`), `x86_decode_x87.cpp`, `x86_decoder.cpp` |
| `src/core/arch/x86_64/x86_runtime_helpers.cpp` (2,148) | `x86_mem_helpers.cpp`, `x86_sys_helpers.cpp`, `x86_runtime_helpers.cpp` |
| `src/core/arch/aarch64/a64_simd_helpers.cpp` (1,962) | `a64_simd_int.cpp`, `a64_simd_fp.cpp`, `a64_simd_internal.hpp` |
| `src/host/fs/fuse_server.cpp` (1,916) | `fuse_ops_meta.cpp`, `fuse_ops_io.cpp`, `fuse_server.cpp` |
| `src/core/arch/x86_64/x86_fp_helpers.cpp` (1,885) | `x86_x87_helpers.cpp`, `x86_sse_fp_helpers.cpp` |
| `src/core/arch/x86_64/x86_mmu.cpp` (1,778) | `x86_page_walker.cpp`, `x86_mmu.cpp` |
| `src/jit/backend/x86_64/x86_64_lower.cpp` (1,761) | `x86_64_lower_alu.cpp`, `x86_64_lower.cpp` |
| `src/jit/frontend/x86_64/trans_x86_fp_simd.cpp` (1,639) | `trans_x86_x87.cpp`, `trans_x86_simd.cpp` |
| `src/core/arch/riscv/csr.cpp` (1,639) | `csr_table.cpp`, `csr.cpp` |
| `src/jit/backend/arm64/arm64_lower.cpp` (1,559) | `arm64_lower_alu.cpp`, `arm64_lower.cpp` |
| `src/host/audio/host_audio_backend.cpp` (1,228) | `coreaudio_backend.cpp`, `wav_audio_backend.cpp`, `host_audio_backend.cpp` |
| `src/host/display/vnc_server.cpp` (1,203) | `vnc_protocol.cpp`, `vnc_server.cpp` |

#### Monolithic Unit Test Splits & System Test Deduplication
| Current Test File (LOC) | Split Into |
|---|---|
| `tests/unit/test_x86_frontend.cpp` (4,663) | `test_x86_decoder.cpp`, `test_x86_trans_int.cpp`, `test_x86_trans_fp_simd.cpp`, `test_x86_trans_sys.cpp` |
| `tests/unit/test_gdb_stub.cpp` (4,288) | `test_gdb_rsp.cpp`, `test_gdb_riscv.cpp`, `test_gdb_aarch64.cpp`, `test_gdb_x86.cpp` |
| `tests/unit/test_x86_ir_vs_jit.cpp` (4,052) | `test_x86_diff_int.cpp`, `test_x86_diff_fp_simd.cpp`, `test_x86_diff_sys.cpp` |
| `tests/unit/test_x86_q35.cpp` (3,522) | `test_x86_q35_platform.cpp`, `test_x86_q35_apic_acpi.cpp`, `test_x86_q35_smp_virtio.cpp` |
| `tests/unit/test_virtio_fs.cpp` (3,299) | `test_virtio_fs_ops.cpp`, `test_virtio_fs_dax_async.cpp` |
| `tests/unit/test_x86_baremetal.cpp` (3,297) | `test_x86_baremetal_int.cpp`, `test_x86_baremetal_sys_fp.cpp` |
| `tests/unit/test_devices.cpp` (3,237) | `test_devices_intc_timer.cpp`, `test_devices_uart_rtc_bus.cpp`, `test_devices_virtio.cpp` |
| `tests/unit/test_machine_components.cpp` (3,042) | `test_machine_config_board.cpp`, `test_machine_runtime_smp.cpp` |

- **`tests/system/helpers.py`:** Extract `_pick_free_tcp_port` (5x duplicated), RFB/VNC framebuffer & input helpers (3x), and HTTP `hostfwd` probe helpers (4x) into one shared module imported by the system test files.

---

### 3.6 Versioning, CLI, Telemetry & Documentation (`0.2.0`)

1. **Version Single Source of Truth:**
   - Bump `project(prism VERSION 0.2.0 ...)` in root `CMakeLists.txt` and `"version": "0.2.0"` in `vcpkg.json`.
   - Fix `vcpkg.json` description to cover all three architectures (`riscv64`, `aarch64`, and `x86_64`).
   - Generate `${CMAKE_BINARY_DIR}/generated/prism/version.hpp` from `src/core/version.hpp.in` via `configure_file(...)` exposing `prism::kVersionString` (`"0.2.0"`), `kVersionMajor`, `kVersionMinor`, `kVersionPatch`.
   - Add `-V,--version` in `src/main.cpp` using `app.set_version_flag("-V,--version", fmt::format("prism {}", prism::kVersionString))`.
2. **CLI & Telemetry Cleanup:**
   - Remove `,hostfwd=...` parsing inside `--net` (keep `--net none|user` and repeatable `--hostfwd <spec>`).
   - Rename `ExecStats::direct_chain_hits` → `ExecStats::direct_chains_installed` and update stderr formatting, `tests/system/benchmark_qemu.py`, `tests/system/conftest.py`, and docs.
3. **Permanent `docs/` Consolidation & Removal of `docs/superpowers/`:**
   - Distill all lasting architectural content from `docs/superpowers/specs/2026-12-20-x86-64-support-design.md` and `docs/superpowers/plans/2026-12-20-*.md` into permanent docs:
     - **Create `docs/x86_64.md`** (parallel to `docs/riscv.md` and `docs/aarch64.md`): x86-64-v2 + true 80-bit x87, `CpuState::arch_u64` lazy-CC & hot slots, 4-level paging + PCID/SoftTLB banks, `q35` platform memory map + ACPI tables + LAPIC/IOAPIC/HPET/PIT/CMOS/PM1 + `bzImage` boot protocol + `X86DebugUnit` + JIT tuning architecture.
     - **Update `docs/architecture.md`:** `0.2.0` arch-neutral `CpuState`, `ExclusiveReservation`, 100% arch-neutral `debug/`, `BoardDescriptor`, `HostIoSession`, `SystemCounter`/`RtcAlarmTimer`/`SerialFifoCore`.
     - **Update `docs/jit.md`:** Removed `READ_NZCV`/`WRITE_NZCV`, unified `READ_VREG_LO`/`WRITE_VREG_LO`, `CACHE_ZERO_64`, `inv_page_shift`, `direct_chains_installed`, x86_64 `constexpr` table-driven decoder structure.
     - **Update `docs/boards.md`, `docs/interrupts.md`, `docs/debugging.md`, `docs/usage.md`, and `README.md`:** Add `q35`, LAPIC/IOAPIC, `X86DebugUnit`/`A64DebugUnit` guest hardware debug, `0.2.0` CLI (`--version`, `--net`/`--hostfwd`), and updated `--stats` output.
   - **Delete `docs/superpowers/` completely** in the final docs/release commit once all useful architectural knowledge has been folded into permanent `docs/`.

---

## 4. Staged Delivery Sequence (Direct on `main`, Grouped Semantic Commits)

Each stage must leave `main` building cleanly with 0 DAG violations, 0 `clang-format` diffs, and 100% CTest pass before starting the next:

1. **Stage 1 — Correctness & Concurrency Fixes (`fix(...)`):**
   - Fix `VirtioAsyncDispatcher`/`AsyncIoPool` lost-wakeup + reset-gen + per-watcher tracking, `X86Mmu::CheckWatchpoint`, and `ArmVirtBoard::HasPendingWfiIrq` + unit regression tests.
2. **Stage 2 — Layer-0 `CpuState`, `ExclusiveReservation`, `SoftTlb`, `core/types.hpp` & Shared Primitives (`refactor(core): ...`):**
   - Add `core/endian.hpp`, `core/cpu/exclusive_reservation.hpp`, consolidate `dram_atomic.hpp`.
   - Purify `CpuState`, migrate RV64/AArch64/x86_64 accessors to `arch_u64[]` (`rv_slot`, `a64_slot`, `x86_slot`), move `PrivMode` → `core/arch/riscv/rv_defs.hpp`, move `TrapCause::EncodedCause()` → `core/arch/riscv/trap.hpp`, clean `SoftTlb` bank names & split-bit flush, delete dead x86 helpers & unused `AddressSpace` shims.
3. **Stage 3 — Layer-1 IR, JIT Backend & Arch-Neutral `debug/` (`refactor(jit): ...`, `refactor(debug): ...`):**
   - Remove `READ_NZCV`/`WRITE_NZCV`, rename `READ_FPR`/`WRITE_FPR` → `READ_VREG_LO`/`WRITE_VREG_LO`, `CBO_ZERO` → `CACHE_ZERO_64`, collapse `IrRuntimeHooks`, update `ir_printer`/`ir_verifier`.
   - Remove `napot_active` → `inv_page_shift`, remove `PrivBankIndex`/`TbKey::arch` default/dead `jit_abi` offsets/legacy `TbCache::Insert` param, fix `SharedTbStore` constant/comment.
   - Move RV64 GDB XML to `machine/arch/riscv/riscv_gdb.{hpp,cpp}`, extract AArch64 GDB XML to `machine/arch/aarch64/a64_gdb.{hpp,cpp}`, delete `DEBUG_ARCH_ALLOWED_FILES` from `check_include_dag.py`.
4. **Stage 4 — Shared `host/`, `hw/`, and `machine/` Consolidation (`refactor(hw): ...`, `refactor(machine): ...`):**
   - Extract `socket_utils`, `SystemCounter`, `RtcAlarmTimer`, `SerialFifoCore`, `RiscvIrqController`, `ComputeDramBytes`, shared FDT placement helpers.
   - Split `machine_config.hpp` with `std::optional` & pre-parsed typed configs, add `BoardDescriptor` registry, extract `HostIoSession` RAII, remove RV64 leftovers from `Machine`, add `WatchpointSuppressGuard` & unified `IdleSafepointGuard`.
5. **Stage 5 — Oversized Production & Test File Splitting (`refactor(...): split ...`, `test(...): ...`):**
   - Split the 13 oversized production `.cpp` files and 8 monolithic unit test files; extract `tests/system/helpers.py`.
6. **Stage 6 — `0.2.0` Release Surface, CLI/Telemetry Cleanup & Docs Consolidation (`feat(cli): ...`, `docs: ...`, `chore(release): ...`):**
   - Bump `CMakeLists.txt` & `vcpkg.json` to `0.2.0`, add generated `prism/version.hpp` + `--version`/`-V`, simplify `--net`/`--hostfwd`, rename `direct_chain_hits` → `direct_chains_installed`.
   - Author `docs/x86_64.md`, update permanent `docs/*.md` & `README.md`, and remove `docs/superpowers/`.

---

## 5. Verification & Acceptance Criteria

Before declaring `0.2.0` complete, every check below must pass cleanly on `main`:
1. **Build & Static Gates:**
   - Full CMake build (`cmake --build --preset default`) with 0 compiler warnings on modified/new files.
   - `python3 scripts/check_include_dag.py --verbose`: **0 violations**, with `DEBUG_ARCH_ALLOWED_FILES` completely removed.
   - `python3 -m unittest discover -s tests/scripts`: all script tests pass.
   - `clang-format --dry-run --Werror` across all touched `.hpp`/`.cpp` files: **0 diffs**.
2. **Automated Test Suites:**
   - Full `ctest --preset default --output-on-failure -j 8`: **100% pass** (all 617+ tests including new regression tests; only Linux-only KVM tests skipped on macOS).
   - `prism --version` prints `prism 0.2.0` and exits `0`.
3. **Live Regression & Performance Parity:**
   - Live Alpine Linux 6.12 boot smoke check on both **`--arch aarch64 -M virt`** and **`--arch x86_64 -M q35`** (confirming boot to shell, clean poweroff, and `--stats` reporting `direct_chains_installed`).
   - JIT MIPS spot check confirming no regression against the pre-`0.2.0` baseline (`~1,280 MIPS` on x86_64 integer workload).
4. **Repository Hygiene:**
   - `docs/superpowers/` completely deleted, `docs/x86_64.md` present, all permanent `docs/*.md` consistent with `0.2.0`, and `git status` clean with grouped Conventional Commits (zero `phase*` prefixes).
