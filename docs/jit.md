# Flat SSA IR, Shared JIT Scaffolding, Native Backends & Optimizations

This document specifies `prism` `0.2.0`'s arch-neutral dynamic binary translation compiler (`src/jit/`): the table-driven **84-opcode** flat SSA IR, 4-pass optimizer (4 register-cache banks) and verifier, shared immediate folding and linear-scan register allocator, trampoline and lazy `instret` ABI, native **ARM64 (AAPCS64)** and **SysV `x86_64`** lowering backends, W^X `CodeCache`, `SharedTbStore` (`64 MiB` SMP default), and multi-arch frontend and micro-architectural optimizations across `riscv64`, `aarch64`, and `x86_64`.

---

## 1. Flat SSA IR Pipeline (`src/jit/ir/`)

### Table-Driven 84-Op Schema (`src/jit/ir/ir_ops.def` & `src/jit/ir/ir_op.hpp`)

All **84** IR opcodes (`IrOp::COUNT == 84`, validated at compile time by `consteval ValidateIrOpTable()`) are defined once in `src/jit/ir/ir_ops.def` via `PRISM_IR_OP(ENUM_NAME, "mnemonic", num_srcs, DST_KIND, FLAGS)` and expanded into `enum class IrOp : uint8_t` and `constexpr std::array<IrOpDesc, 84> kIrOpTable`:

| Group | Count | Opcodes |
|---|---:|---|
| **Constants / Moves / Arch State** | 11 | `CONST_I64`, `MOV`, `READ_GPR`, `WRITE_GPR`, `READ_VREG_LO`, `WRITE_VREG_LO`, `READ_VREG_HI`, `WRITE_VREG_HI`, `READ_CPU_U64`, `WRITE_CPU_U64`, `READ_PC_PAGE_BASE` |
| **64-bit Integer ALU** | 16 | `ADD`, `SUB`, `MUL`, `MUL_H`, `MUL_HU`, `MUL_HSU`, `DIV`, `DIV_U`, `REM`, `REM_U`, `AND`, `OR`, `XOR`, `SHL`, `SHR_U`, `SHR_S` |
| **32-bit `W`-Variant ALU (`kSext32`)** | 10 | `ADD_W`, `SUB_W`, `MUL_W`, `DIV_W`, `DIV_UW`, `REM_W`, `REM_UW`, `SHL_W`, `SHR_UW`, `SHR_SW` |
| **Width Conversions** | 5 | `SEXT8`, `SEXT16`, `ZEXT16`, `SEXT32`, `ZEXT32` |
| **Bitmanip & Reversal (`Zbb`/`Zbc`/A64)** | 26 | `ANDN`, `ORN`, `XNOR`, `MIN`, `MIN_U`, `MAX`, `MAX_U`, `ROL`, `ROR`, `ROL_W`, `ROR_W`, `CLZ`, `CLZ_W`, `CTZ`, `CTZ_W`, `CPOP`, `CPOP_W`, `REV8`, `REV16`, `REV32`, `RBIT`, `RBIT_W`, `ORC_B`, `CLMUL`, `CLMUL_H`, `CLMUL_R` |
| **NZCV Flag Generation (`kBinaryAlu \| kZext32`)** | 4 | `NZCV_ADD`, `NZCV_SUB`, `NZCV_ADD_W`, `NZCV_SUB_W` (exact ARMv8 `C = !borrow`) |
| **Conditional Zero (`Zicond`/A64 `CSEL`)** | 2 | `CZERO_EQZ`, `CZERO_NEZ` |
| **Comparisons** | 1 | `SET_COND` (`EQ`, `NE`, `LT`, `LT_U`, `GE`, `GE_U`) |
| **SoftTLB Guest Memory (`kMemSlow`)** | 3 | `GUEST_LOAD`, `GUEST_STORE`, `CACHE_ZERO_64` |
| **Control Flow & TB Exits** | 4 | `BRANCH_COND`, `EXIT_DIRECT`, `EXIT_INDIRECT`, `EXIT_TRAP` |
| **Runtime Helper & Barrier** | 2 | `CALL_HELPER` (`CLOBBER_ALL` / `PRESERVES_GPR`), `FENCE` |

- **Arch-neutral `0.2.0` IR model:** Low 64-bit FP/SIMD lanes use `READ_VREG_LO`/`WRITE_VREG_LO`, high 64-bit lanes use `READ_VREG_HI`/`WRITE_VREG_HI`, arch-specific hot state (including RV64 `fcsr`, AArch64 `PSTATE`/`NZCV`/`FPCR`/`FPSR`/`TPIDR*`/`SP_EL0`, and `x86_64` lazy CC/`RFLAGS`/`FS`/`GS`/`MXCSR`) uses `READ_CPU_U64`/`WRITE_CPU_U64`, and 64-byte cache-block zeroing (RV64 `cbo.zero` and AArch64 `DC ZVA`) uses `CACHE_ZERO_64`.
- **Data model (`src/jit/ir/ir_block.hpp`):** Every `IrTemp` (`uint16_t`, sentinel `0xFFFF`) is an untyped 64-bit value. `IrBlock::gpr0_is_zero` (`true` for RV64 `x0`, `false` for AArch64 `X0` and `x86_64` `RAX`) is honored uniformly by `IrOptimizer`, `IrInterpreter`, `arm64_lower.cpp`, and `x86_64_lower.cpp`. Each `IrBlock` is a single-entry, multi-exit flat sequence (`start_pc`, `guest_insn_count`, `temp_count`, `pcrel`, `gpr0_is_zero`, `insts`) with per-instruction `(guest_pc, insns_so_far)` stamped by `IrBuilder` for exact mid-TB trap recovery. `GUEST_LOAD`/`GUEST_STORE` carry an 8-bit arch-neutral `mem_flags` tag in `IrInst::imm` (default `0`, `<= 0xFF`), packed into `PackMemArg` bits `[31:24]` by both native backends and passed directly to `IrRuntimeHooks::guest_load`/`guest_store`.
- **Semantic property flags (`namespace prism::ir_op_flag`):** `kBinaryAlu`, `kUnaryAlu`, `kSext32`, `kZext32`, `kShift`, `kMemSlow` (`kCanTrap | kGprBarrier | kSideEffect`), `kCanTrap`, `kTerminator`, `kGprBarrier`, `kSideEffect`. All pure integer ALU ops share one `constexpr EvalIrAlu` / `EvalIrCond` implementation (portable 128-bit `Mulhu64` without `__int128`, exact RV64 div-by-0 and `INT_MIN / -1`, exact ARMv8 `NZCV_ADD/SUB`) used by both `IrOptimizer` and `IrInterpreter`.
- **`CallHelperEffect`:** Uniform C-ABI signature `HelperFn` (`uint64_t (*)(CpuState*, uint64_t a0, a1, a2, a3)`), annotated as `CLOBBER_ALL` or `PRESERVES_GPR` (pure FP/SoftFloat, ASIMD, `Zicbom`, and `x86_64` `compute_rflags`/`eval_cond` helpers).

### 4-Pass `IrOptimizer` (`src/jit/ir/ir_optimizer.{hpp,cpp}`)

Operates in place over reusable `IrOptScratch` (zero steady-state heap allocations per TB):
1. **Pass 1 & Pass 3 — `FoldAndSimplifyPass`:** Copy propagation on `MOV`, constant folding via `EvalIrAlu`/`EvalIrCond`, algebraic identities (`x + 0`, `x ^ x`, `x & ~0`, shift by 0, preserving bit-31 sign extension on `W`-ops), and independent `is_sext32[t]` / `is_zext32[t]` tracking to collapse redundant `SEXT32`/`ZEXT32` into `MOV`.
2. **Pass 2 — `CoalesceGprsAndInsertBarriers`:** Maintains **4 register-cache banks** (`gpr_bank`, `vreg_lo_bank`, `vreg_hi_bank`, `cpu_field_bank`) plus straight-line `READ_PC_PAGE_BASE` CSE, enforcing strict trap-precision barriers:
   - Before `BRANCH_COND` targets: flush all dirty banks and invalidate caches.
   - `IrOpIsMemSlow`: flush all dirty banks beforehand; keep read-only caches warm on the non-trapping continuation.
   - `CALL_HELPER`: flush all dirty banks beforehand; `PRESERVES_GPR` keeps `gpr_bank` and `cpu_field_bank` warm while invalidating `vreg_lo_bank` and `vreg_hi_bank`; `CLOBBER_ALL` invalidates all 4 banks.
   - `FENCE` leaves private register caches intact.
3. **Pass 4 — `EliminateDeadCodeAndCompactTemps`:** Backward liveness sweep retaining all `IrOpHasSideEffects` ops (including unused `GUEST_LOAD`s for fault/MMIO fidelity), remapping `BRANCH_COND` targets, and compacting surviving temporaries into dense `[0..temp_count-1]`.

### `IrVerifier`, `IrPrinter` & `IrInterpreter`

- **`IrVerifier` (`src/jit/ir/ir_verifier.{hpp,cpp}`):** Verifies non-empty blocks, valid terminators, zero unreachable ops, valid `arch_u64` slot indices (`< kNumArchHotU64`), `mem_flags <= 0xFF` on `GUEST_LOAD`/`GUEST_STORE`, strict single-definition SSA, path-sensitive def-before-use across strictly forward `BRANCH_COND` edges (`i < target < n`), unique `EXIT_DIRECT` slots (`0..1`), and same-4-KiB-page faulting `guest_pc`s for `pcrel` blocks. Gated under `#ifndef NDEBUG` on hot translation paths.
- **`IrPrinter` (`src/jit/ir/ir_printer.{hpp,cpp}`):** Deterministic textual IR listing for `--dump-ir` and unit tests; prints non-zero `GUEST_LOAD`/`GUEST_STORE` `flags=0x{:02x}` tags and `cache_zero_64`.
- **`IrInterpreter` (`src/jit/ir/ir_interpreter.{hpp,cpp}`):** Reference oracle (`--exec ir-interp` and `prism_diff_tests` covering RV64, AArch64, and `x86_64`) driven by `IrRuntimeHooks`:
  - Single unified `guest_load(cpu, vaddr, width, mem_flags, pc, insns, out)` and `guest_store(cpu, vaddr, val, width, mem_flags, pc, insns)` callbacks (no separate `*_flags` hooks).
  - `cache_zero_64(cpu, vaddr, insns, pc)` callback for 64-byte cache-block zeroing.
  - Optional `invoke_helper` hook (falls back to calling `fn` directly via `HelperFn`).
  - Neutral `0ULL` default `unbound_load_fault_code` / `unbound_store_fault_code` so `src/jit/ir/` stays guest-ISA-neutral.
  - Dispatches pure ALU ops via `EvalIrAlu`, lowers `FENCE` to `atomic_thread_fence(seq_cst)`, and stops immediately on `cpu.HasPendingExit()` (`trap_pending || debug_exit_pending`).

---

## 2. Shared JIT Scaffolding (`src/jit/backend/`)

### `CpuState` ABI Offsets (`jit_abi_offsets.hpp`)

Provides a single `static_assert`-checked byte-offset table (`namespace prism::jit_abi`) shared by ARM64 and `x86_64`, verifying `offsetof(gpr) == 0`, `sizeof(CpuState) <= 4096`, natural alignment for all fields (`vreg_lo`, `vreg_hi`, `arch_u64`, `tlb_ptr`, `jump_cache_ptr`, `exit_*`), `SoftTlbEntry` (`sizeof == 32`, `alignof == 32`, `kSize == 1024`), and `JumpCacheEntry` (`sizeof == 16`, `alignof == 16`, `kJumpCacheSize == 2048`).

### Shared Immediate Folding & `SHL + ADD` Fusion (`folding.{hpp,cpp}`)

AsmJit-free 4-pass pre-scan parameterized by `FoldingPolicy::select_imm_fold` (reusing `FoldingPlan` inside each backend's `CompileScratch`):
1. Records `CONST_I64` values, use counts (`ForEachIrUse`), and `BRANCH_COND` targets.
2. Selects at most one immediate-folded slot (`FoldSlot::SRC1`/`SRC2`) per op via the backend policy.
3. Fuses adjacent `SHL(x, 1..3)` + `ADD(shl_dst, base)` (RV64 `Zba` `sh{1,2,3}add` & scaled A64/RV64 indexing) when `!is_branch_target[i+1]` and `use_count[shl_dst] == 1` into `ShiftedAddFusion{base, scaled, shift}` (lowering to ARM64 `add d, base, scaled, lsl #k` / `x86_64` `lea d, [base + scaled*(2|4|8)]`).
4. Marks fully-folded constants in `elided_temps[t] = 1` so `RegAlloc` allocates zero registers for them.

### Linear-Scan Register Allocator (`reg_alloc.{hpp,cpp}`, `target_reg_info.hpp`)

Poletto & Sarkar linear-scan allocator parameterized by `TargetRegInfo` (`caller_saved`, `callee_saved`, `preserve_caller_saved_in_mem_slow_stub`, per-op `OpRegConstraint`):
- **Unified use view (`RegAllocHints` + `ForEachEffectiveUse`):** Consumes `FoldingPlan` via non-owning `std::span`s, skipping `elided_shl`, substituting `{base, scaled}` on `shifted_add`, and skipping folded slots by slot index (preserving self-operand `ADD(c, c)`). Shared identically by liveness, `early_clobber_dst`, and unit tests.
- **Half-open intervals `[start, end)` & spill coloring:** Register intervals expire at `end <= start` (enabling 2-address coalescing); spill slots use conservative `slot_ends[s] < start` so spilled sources and destinations never alias one stack slot. Dead definitions (`read_count == 0`) receive `TempLocation::IsUnused()`.
- **2-address coalescing & shift clobber elision:** `tie_dst_to_src1` coalesces `dst` into dying `src1`, falling back to dying `src2` on `commutative_2addr` ops (`ADD`, `MUL`, `AND`, `OR`, `XOR`, `ADD_W`, `MUL_W`, `XNOR`). On `IrOpIsShift` ops whose `src2` is folded, `x86_64`'s `RCX` clobber and `fixed_src2` constraint are skipped.
- **Two-tier eviction:** For `!crosses_call`, evicts the furthest-ending `caller_saved` register before touching scarce `callee_saved` registers.
- **Cold `MemSlowStub` live caller-save masks:** Temps crossing `IrOpIsMemSlow` ops may live in `caller_saved` registers on the inline `SoftTlb` fast path; `mem_slow_live_caller_masks[idx]` records the exact bitmask of crossing `caller_saved` regs saved/restored strictly inside the out-of-line slow stub.

### Shared Trampoline, Lazy `instret`, `TbKey` & `SharedTbStore`

- **Process-wide immutable trampoline (`jit_trampoline.{hpp,cpp}`, `trampoline_common.{hpp,cpp}`):** Initialized once via `std::call_once` in `GetSharedHostTrampoline()` on its own `JitMemory` page (unaffected by `CodeCache::Reset()`, shared across all SMP CPUs). Provides `NullTlbFallback()` (32 KiB all-`kInvalidTlbTag` table pinned whenever `cpu.tlb_ptr == nullptr`).
- **Frame geometry:** `kDefaultSpillFrameBytes = 512` (zero TB prologue/epilogue for normal TBs) and `kMaxDynamicSpillFrameBytes = 32768` (dynamic frame setup for mega-TBs, unwound in 1 instruction on `exit_jit` via `fp`/`rbp`).
- **Lazy `instret` accounting (`JitTrampoline::Enter`):** Anchors `slice_start_budget = exec_budget`, executes host TBs that only decrement the pinned budget register, and folds unsigned `uint64_t(slice_start_budget) - uint64_t(exec_budget)` into `cpu.instret` on return (and around every C-ABI helper call so CSR/sysreg helpers reading/writing `minstret` or zeroing `exec_budget` remain bit-exact).
- **`ResolveCAbiMoves` (`c_abi_moves.hpp`):** Resolves up to 4 C-ABI helper arguments (`a0..a3`), breaking register permutation cycles via `cycle_scratch` (`x16` / `r10`), loading spilled args, and copying `cpu_base` → `cpu_arg` (`x19 → x0` / `r12 → rdi`) strictly last.
- **Explicit `TbKey::arch` & `SharedTbStore` (`tb_types.hpp`, `shared_tb_store.{hpp,cpp}`):** `TbKey` carries `{phys_pc, GuestArch arch, priv_bank, flags, phys_page1}` so `ClassifyTbChain` isolates distinct architectures, privilege banks, and specialization flags (masking universal `kTbSpecFlagStraddle`). `SharedTbStore::kDefaultCapacityBytes = 64 MiB` governs the SMP shared `CodeCache` (keeping ARM64 `±128 MiB` `B` range safe). Direct chaining telemetry is tracked via `ExecStats::direct_chains_installed` (`src/core/stats.hpp`, reported by `--stats`).

---

## 3. Native Host Backends (`src/jit/backend/arm64/` & `src/jit/backend/x86_64/`)

Each backend splits ALU/bitmanip lowering into a dedicated translation unit: `arm64_{backend,folding,lower,lower_alu,stubs}.cpp` and `x86_64_{backend,folding,lower,lower_alu,stubs}.cpp` (plus `trampoline.{hpp,cpp}` and `*_emitter.hpp`).

### Register & ABI Summary

| Role | ARM64 (AAPCS64) | SysV `x86_64` |
|---|---|---|
| **Pinned `CpuState*`** | `x19` | `r12` |
| **Pinned `exec_budget`** | `x20` | `r13` |
| **Pinned `SoftTlbEntry*`** | `x21` | `r14` |
| **Allocatable caller-saved** | `x0`–`x15` (16 GPRs) | `rax, rcx, rdx, rsi, rdi, r8, r9` (7 GPRs) |
| **Allocatable callee-saved** | `x22`–`x27` (6 GPRs) | `rbx, r15` (2 GPRs) |
| **Intra-op scratch** | `x16`, `x17`, `x28` (`x18` never touched on Darwin) | `r10`, `r11` |
| **Frame / stack** | `x29` (`fp`), `sp = x29 - 512` (default) | `rbp` (16B-aligned), `rsp = rbp - 560` (48B saved + 512B spill) |
| **Direct chain instruction** | 4B `B #imm26` (`±128 MiB`, atomic `u32`) | 5B `0xE9 rel32` (`±2 GiB`, `disp32` 4B-aligned via 0–3 `nop`s, atomic `u32` at `+1`) |
| **Default `CodeCache` size** | **128 MiB** per-CPU (`SharedTbStore`: **64 MiB** SMP) | **128 MiB** per-CPU (`SharedTbStore`: **64 MiB** SMP) |
| **Memory fence (`FENCE`)** | `dmb ish` | `mfence` |
| **Optional ISA probing** | `ARM::kPMULL` (cached in `CompileScratch`) | `BMI1`, `LZCNT`, `POPCNT`, `PCLMULQDQ` (cached via `CpuInfo::host()`) |

### Backend Safety & Fast-Path Invariants

- **W^X `JitMemory` & I-cache:**
  - **macOS (`jit_memory_macos.cpp`):** Single `MAP_JIT` mapping (`exec_base == write_base`) with `thread_local` nested-depth `WriteScope` coalescing per-thread `pthread_jit_write_protect_np(0/1)` + `sys_icache_invalidate`.
  - **Linux (`jit_memory_linux.cpp`):** Dual-mapped `RX` + `RW` `MAP_SHARED` aliases over one anonymous `memfd_create("prism-jit", MFD_CLOEXEC)` fd (fallback: `shm_open` + immediate `shm_unlink`), zero `mprotect` syscalls or RWX windows; `__builtin___clear_cache` on AArch64.
- **Zero mid-TB `rsp` mutation on `x86_64`:** Scalar `CPOP`/`CLMUL` fallbacks save/restore `rax` via baseline SSE2 `movq xmm0, rax` / `movq rax, xmm0`, keeping `rsp` strictly 16-byte aligned and invariant throughout every TB body.
- **Inline `SoftTlb` fast path:** Diverts stores to slow path when `reservation_valid != 0` or on unaligned cross-page accesses (`(vaddr & 0xFFF) > 4096 - size`), indexes `tlb_ptr + (((vaddr >> 12) & 0x3FF) << 5)`, checks `read_tag` / `write_tag`, and loads/stores via `vaddr + host_addend`. Cold `MemSlowStub` saves only `mem_slow_live_caller_masks[idx]`, invokes `load_slow`/`store_slow`/`cache_zero_64`, checks `trap_pending | debug_exit_pending`, and asserts `tlb_reg == cpu->tlb_ptr` in Debug builds.
- **Inline `JumpCache` fast path (`EXIT_INDIRECT`):** Decrements `exec_budget` and exits if `<= 0` *before* probing `JumpCache` (guaranteeing serializing helpers that set `exec_budget = 0` always return to C++), indexes `jump_cache_ptr + (((next_pc >> 1) & 0x7FF) << 4)`, refreshes `cpu.pc_page_base = next_pc & ~0xFFF`, restores the default 512 B frame on mega-TBs, and tail-jumps directly to `tb_entry`.
- **Fail-safe host flag reuse:** ARM64 (`LiveNzcv` in `arm64_emitter.hpp`) and `x86_64` (`LiveFlags`) track live host flags from `SET_COND` across whitelisted flag-preserving ops (`READ/WRITE_VREG_HI`, `READ/WRITE_CPU_U64`, `RBIT*`, `REV16/32`) so subsequent `BRANCH_COND(EQ/NE, dst, 0)` branches directly on live host flags without emitting `cmp`/`cbz`.
- **Exact `NZCV_SUB` carry on `x86_64`:** ARMv8 `C = !borrow` whereas `x86_64` `CF = borrow`; `x86_64_lower_alu.cpp` / `x86_64_lower.cpp` captures `pushfq; pop r10` and inverts `CF` to guarantee bit-exact parity across `NZCV_SUB` / `NZCV_SUB_W`.

---

## 4. Frontend & Micro-Architectural JIT Optimizations

Beyond the base IR/RegAlloc pipeline, `prism` implements a set of targeted multi-arch optimizations that deliver `0.58x–0.93x` wall-clock speedups over upstream QEMU TCG across Linux 6.12 workloads (`boot`, `e2fsck`, `sha256`, `200x /bin/true`) on both `aarch64` and `riscv64`:

1. **Inline Hot AArch64 `MRS`/`MSR`/`DAIFSet` (`trans_a64_sys.cpp`):**
   - Lowers `MRS` on `TPIDR_EL0`, `TPIDRRO_EL0`, `NZCV`, `TPIDR_EL1`, `SP_EL0` (branchless `PSTATE.SP` select via `CZERO_EQZ`/`CZERO_NEZ` for Linux `get_current()`), `CurrentEL`, `DAIF`, `PAN`, and `SPSel` directly to `READ_CPU_U64` (`a64_slot::*`, including `a64_slot::kNzcv`) with zero C-ABI helper calls.
   - Lowers `MSR` on `TPIDR_EL0`, `NZCV`, `TPIDR_EL1`, `TPIDRRO_EL0` and EL1 `MSR DAIFSet, #imm` inline without terminating the TB.
2. **AArch64 Frontend Codegen Tightening (`trans_a64_{dp_imm,dp_reg,branch}.cpp`):**
   - `A64TransCtx::sp_known_aligned`: tracks proven 16-byte SP alignment across straight-line TB segments (preserved across `ADD/SUB SP, SP, #(16*k)` and 16B-aligned pre/post-index writebacks), eliminating redundant `BRANCH_COND` SP-alignment guards.
   - Dominant `UBFM`/`SBFM` aliases (`LSR`, `LSL`, `ASR`, `UXTB`, `UXTH`, `SXTB`, `SXTH`, `SXTW`) lower directly to a single IR shift/extension op instead of 5–7 rotate/mask ops; raw-read helpers (`ReadRegRawOrZero`/`ReadRegRawOrSp`) eliminate redundant `ZEXT32` inputs to 32-bit `*_W` ops.
   - Direct flag-bit `B.cond` fast paths for single-bit (`EQ`/`NE`/`CS`/`CC`/`MI`/`PL`/`VS`/`VC`) and `HI`/`LS` conditions bypass intermediate `SET_COND + XOR 1 + CMP`.
3. **EL0 `pcrel` TB Sharing Across ASLR Processes (`riscv_cpu.cpp`, `aarch64_cpu.cpp`):**
   - Both RV64 U-mode and AArch64 EL0 (when paged and no breakpoints are active) emit VA-page-independent `pcrel` TBs anchored on `cpu.pc_page_base`, allowing PIE binaries and shared libraries (`musl`/`BusyBox`) to hit cached TBs in `PhysTbIndex` immediately across `fork`/`exec` ASLR mappings.
4. **Surgical `LocalVaddrCache`, `inv_page_shift` & Sparse `JumpCache` Invalidation (`local_vaddr_cache.hpp`, `tb_cache.{hpp,cpp}`, `phys_tb_index.*`):**
   - Per-privilege `cross_page_addrs_[3]` in `PhysTbIndex`, 4096-bit 2-hash `exec_page_bloom` gated by VA half (`has_low_half_exec`/`has_high_half_exec`), per-bank `BlockRangeFilter superpage_filter`, `has_fp_tb` gating (`fp_only = true` on RV64 `FS`/`frm` flushes; `user_only = true` on AArch64 `CPACR_EL1.FPEN` lazy FP switches), and sparse `JumpCache` dirty-index clearing (`kMaxSparseJumpClears = 128`, avoiding full 32 KiB `JumpCache` wipes on short-lived processes like `/bin/true`).
   - Generalized `uint8_t inv_page_shift` across `on_flush_vaddr_page`, `TbCache::FlushVaddrPage`, `LocalVaddrCache::FlushPageBanks`, and `MayContainExecPageRange`: handles 4 KiB pages (`<= 12`), aligned multi-page ranges up to 512 KiB (`13..19`, e.g., RV64 Svnapot 64 KiB & AArch64 64 KiB ranges), and VA-half-filtered invalidation (`>= 20`).
5. **Single-Walk Multi-Tag `SoftTlb`, Relaxed Batch Flushes & `tlb_misses` Telemetry (`soft_tlb.*`, `mmu.*`, `a64_mmu.*`, `x86_mmu.*`, `*_runtime_helpers.cpp`):**
   - Single trailing `release` fence per `SoftTlb` bank flush, `PTE.G` / low-half `TTBR0` preservation across context switches and KPTI, and O(1) `SoftTlb` fast paths for `TranslateFetch`, `LDTR`/`STTR`, `LDAR`/`STLR`, 128-bit `LoadBytes`/`StoreBytes`, and DRAM atomics/exclusives.
   - Uniform `env->stats->tlb_misses` telemetry across `riscv64`, `aarch64` (`HelperA64LoadSlow`/`StoreSlow`/`LoadSpecial`/`StoreSpecial`), and `x86_64` (`HelperX86LoadSlow`/`StoreSlow`) whenever a SoftTLB slow-path miss runs.

---

## 5. `x86_64` Frontend & JIT Performance Architecture (`src/jit/frontend/x86_64/`)

`prism`'s `x86_64` frontend compiles variable-length IA-32e (`LONG_64`) and AP bring-up (`PROT_32`/`REAL_16`) instructions onto the exact same **84-op** arch-neutral flat SSA IR and native ARM64/`x86_64` backends with zero x86-specific logic in `src/jit/ir/` or `src/jit/backend/`:

1. **Split Variable-Length Decoder (`x86_decoder.{hpp,cpp}`, `x86_decode_tables.{hpp,cpp}`, `x86_decode_x87.cpp`):** Decodes 1..15-byte instructions across `LONG_64`, `PROT_32`, and `REAL_16`, handling legacy prefixes (`LOCK`/`REP`/`REPNE`/`66`/`67`/segment overrides), `REX`, primary/0F/0F38/0F3A opcode maps, x87 escape tables (`D8..DF`), ModR/M + SIB + RIP-relative displacements, and exact `NEED_MORE_BYTES` / `TOO_LONG_GP` / `INVALID_UD` classification for precise cross-page straddle handling and `#GP`/`#UD` exceptions.
2. **Lazy `RFLAGS` & Minimal Operand-Count-Aware `FlushLazyCc` (`x86_translator_internal.hpp`, `x86_flags.*`):**
   - Arithmetic ops defer materializing `RFLAGS` into `CpuState::arch_u64` slots `x86_slot::{kCcOp, kCcDst, kCcSrc, kCcSrc2, kRflags}` (tracked in SSA temps within a TB and flushed only at barriers/exits).
   - `FlushLazyCc()` emits only the slots actually read by `x86_flags.cpp`: **2** stores (`kCcOp`, `kCcDst`) for `LOGIC*`; **3** stores (`kCcOp`, `kCcDst`, `kCcSrc`) for `ADD*`/`SUB*`; **3** stores (`kCcOp`, `kCcDst`, `kCcSrc2`) for `INC*`/`DEC*`; and **4** stores (`kCcOp`, `kCcDst`, `kCcSrc`, `kCcSrc2`) for `SHL*`/`SHR*`/`SAR*`/`ADC*`/`SBB*`.
   - `helpers.compute_rflags` and `helpers.eval_cond` are marked `CallHelperEffect::PRESERVES_GPR` so `IrOptimizer` keeps `gpr_bank` and `cpu_field_bank` warm across flag queries.
3. **Intra-TB 6-Bit Backward Flag-Liveness (`x86_flag_liveness.{hpp,cpp}`, `x86_translator.cpp`):**
   - `X86Translator` pre-decodes each TB into a reusable `std::vector<X86DecodedInsn>` scratch buffer (mirroring exact stop rules for `sti_shadow_pending`, breakpoints, page straddles, and decode errors) and runs a single backward 6-bit liveness pass (`CF`, `PF`, `AF`, `ZF`, `SF`, `OF`, initialized to `0x3F` at TB exit).
   - **Strict trap-precision barrier invariant:** Every potentially faulting instruction (`insn.is_mem`, stack/string/FP-mem opcodes, `DIV`/`IDIV`, `LOCK`-prefixed ops, control-flow/system/unknown ops) sets `is_barrier = true` (`live = 0x3F` before it), and `TempCount()` early TB splits only trigger at a `0x3F` barrier — guaranteeing every `#PF`/`#GP`/`#SS`/`#DE`/`#UD`/`#NM` handler and TB exit observes bit-exact `RFLAGS`. Variable `CL`-count shifts/rotates set `def_mask = 0` (since count `0` preserves flags).
   - **Elisions:** Skips `SetLazyCc(...)` on dead-flag straight-line ALU ops, skips `EmitMaterializeRflags()` on dead-flag `MUL`/`IMUL`/`ROL`/`ROR`/`BT*`/`BSF`/`BSR`/`POPCNT`/`TZCNT`/`LZCNT`, and skips `EmitReadCf()` (`eval_cond`) on intra-TB `INC`/`DEC` when `(live_flags_after & kCf) == 0`.
4. **Extended Inline `TryFuseCond` (`x86_translator_internal.hpp`):** Evaluates `Jcc`, `CMOVcc`, and `SETcc` directly from live SSA lazy-CC temps with zero C-ABI helper calls across:
   - `SUB8..64` / `CMP`: all standard comparisons plus `O`/`NO`.
   - `ADD8..64`: `E/NE/S/NS`, unsigned `B/AE/BE/A`, and signed `O/NO/L/GE/LE/G`.
   - `LOGIC8..64` (`AND`/`OR`/`XOR`/`TEST`): `E/NE/S/NS/B/AE/BE/A` plus constant-folded `O` (`0`) / `NO` (`1`).
   - `INC8..64` / `DEC8..64`: `E/NE/S/NS/O/NO` and single-comparison signed `L/GE/LE/G`.
   - Immediate non-zero `SHL8..64` / `SHR8..64` / `SAR8..64`: `E/NE/S/NS`.
5. **Arch-Neutral Slow-Path `mem_flags` (Zero Inline `SS` Canonical Checks):**
   - `EmitLoadMem`/`EmitStoreMem` pass `is_ss_seg ? kX86MemFlagSsSeg : 0U` via `IrBuilder::EmitGuestLoad`/`EmitGuestStore` (`IrInst::imm` → `PackMemArg` bits `[31:24]`), eliminating per-access inline canonical/range branches on `PUSH`, `POP`, `CALL`, `RET`, `LEAVE`, `[RSP+disp]`, and `[RBP+disp]`.
   - Because every cached `SoftTlb` tag is canonical 48-bit and 4 KiB-aligned and `EmitSoftTlbFastPath` diverts page-crossing accesses to `slow_label` before probing `SoftTlb`, every non-canonical or hole-crossing `SS` access is guaranteed to enter `HelperX86LoadSlow`/`HelperX86StoreSlow` and raise exact `#SS(0)`.
6. **Page-Chunked Bulk DRAM `REP MOVS` / `REP STOS` (`x86_mmu.cpp`, `x86_mem_helpers.cpp`):**
   - `X86Mmu::ResolveBulkDramPage` resolves contiguous DRAM slices (both `CR0.PG == 1` with `update_ad = true` and `CR0.PG == 0`) while rejecting active watchpoints, MMIO, and LAPIC pages without side-effecting traps.
   - `HelperX86RepString` accelerates `REP MOVS` (`std::memmove` for disjoint or backward-overlapping pages, no-op on `dst_pa == src_pa`, exact scalar fallback on forward overlap `src_pa < dst_pa < src_pa + byte_len`) and `REP STOS` (`std::memset` for byte stores, typed loops for 2/4/8-byte stores), bounded by 4 KiB page boundaries, `addr_size` wraparound (`2`/`4`/`8`-byte index spaces), and `kMaxBulkChunkBytes = 4096U` yield checks, issuing `NotifyBulkWritePage(dst_pa)` once per touched destination page.
7. **80-Bit x87 (`softfp::Float80`) & SSE4.2 (`trans_x86_x87.cpp`, `trans_x86_simd.cpp`, `trans_x86_fp_internal.hpp`, `src/core/arch/x86_64/x86_{x87,sse_fp}_helpers.cpp`, `x86_simd_{int,fp,sse4}.cpp`):** Full 80-bit x87 stack arithmetic and transcendentals backed by pure-C++20 `softfp::Float80` (with MMX register aliasing and `FXSAVE`/`FXRSTOR`), plus 128-bit SSE/SSE2/SSE3/SSSE3/SSE4.1/SSE4.2 operating on `CpuState::vreg_lo[0..15]` + `vreg_hi[0..15]` and `x86_slot::kMxcsr` with exact `CR0.EM`/`TS` (`#NM`) and `CR4.OSFXSR` gating. (AArch64 ASIMD helpers are similarly split into `src/core/arch/aarch64/a64_simd_{int,fp}.cpp` + `a64_simd_internal.hpp`.)
