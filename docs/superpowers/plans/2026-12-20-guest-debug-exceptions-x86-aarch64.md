# Unified Guest-Internal Hardware Debug Exception Architecture (`x86_64` `#DB` & `aarch64` Debug Exceptions)

> **For agentic workers:** Follow `superpowers:subagent-driven-development` task-by-task directly on `main` (per user instruction: no feature branch), using grouped semantic Conventional Commits and strict `prism` C++20 code style (`.clang-format`, `// ===...===` module banners, logical blank lines, detailed invariant comments). Do NOT push unless explicitly requested.

**Goal:** Bring `x86_64` and `aarch64` to full architectural parity with `riscv64` (`Sdtrig`) for **Guest-internal hardware debugging** (`ptrace(PTRACE_SINGLESTEP)`, in-guest `gdb`, kernel `hw_breakpoint` / `kgdb`), while maintaining **0.0% JIT hot-path overhead** when guest debug features are idle and preserving strict priority (**Host GDB > Memory/Fetch/Alignment Faults > Guest Hardware Debug**).

---

## 1. Long-Term Cross-Architecture Design

### 1.1 Unified `ArchCpu` + `ExecutionEngine` Contract (Zero `CpuState` Layout Churn)

`ExecutionEngine` (`src/machine/execution_engine.cpp`) already exposes pre-instruction execution trigger hooks (`HasExecTriggerOnPage` and `CheckAndDeliverExecTrigger`) designed for RISC-V `Sdtrig`. We extend this arch-neutral contract with just **two** lightweight hooks (`CheckAndDeliverPostInsnDebug` and `NeedsPostAccessDebugReplay`) — zero architecture-specific code in `ExecutionEngine`, zero `CpuState` layout changes, and zero overhead when idle:

1. **Broaden `ArchCpu::HasExecTriggerOnPage(const CpuState& cpu, Addr pc) const noexcept`:**
   - Contract: *"Must single-step at `pc` via `RunIrInterpBlock(..., max_insns_override=1U)` and refuse direct TB chaining / `JumpCache` installation into `pc`."*
   - **RISC-V:** `csrs_.HasExecTriggerOnPage(pc, cpu.priv)` (unchanged).
   - **x86_64:** `debug_unit_.HasExecBreakpointOnPage(pc) || ((X86Rflags(cpu) & (kX86RflagsTf | kX86RflagsRf)) != 0ULL) || HasMovSsShadow()`.
     - `HasExecBreakpointOnPage(pc)` intentionally ignores `RFLAGS.RF` so direct chaining never bypasses an armed exec BP page; live `RF` suppression is checked inside `CheckAndDeliverExecTrigger()`.
   - **AArch64:** `debug_unit_.NeedsSingleStepOnPage(pc, A64Pstate(cpu), sysregs_)` — returns `true` iff `!OSLK && !DLK && (el == 0 || KDE)` AND (`MDSCR_EL1.SS` OR (`MDSCR_EL1.MDE` && any enabled `DBGBVR[i]` overlaps `pc`'s 4 KiB page)).
     - Intentionally ignores `PSTATE.D` (mirroring RV64 `Sdtrig` ignoring `MIE`/`SIE`) so toggling `DAIF` never requires flushing `TbCache`/`JumpCache`; live `PSTATE.D` masking is enforced inside `CheckAndDeliverExecTrigger()`.
   - **Fast-path cost when idle:** Single predicted-not-taken scalar check in the outer `RunSlice` / unchained-edge resolver only; **0.0% overhead inside compiled JIT TBs or chained edges**.

2. **Reuse `ArchCpu::CheckAndDeliverExecTrigger(CpuContext& ctx, bool trace_trap, spdlog::logger* logger)` (Pre-Instruction):**
   - Called at the top of `RunIrInterpBlock` before executing 1 instruction.
   - Snapshots pre-instruction architectural debug context inside the `ArchCpu` (x86: `pre_step_tf_`, `pre_step_rf_`, `pre_step_mov_ss_shadow_`; AArch64: `pre_step_ss_active_not_pending_`, `pre_step_pc_`) and sets `in_guest_debug_step_ = true` for the duration of a single-step (`max_insns_override == 1U`).
   - **Fetch-fault priority over exec BP:** Before firing a pre-instruction exec BP (`DR0..DR3` exec on `x86_64`, `DBGBVR` on `aarch64`), validate instruction-fetch translation/alignment without mutating `A`/`D` bits or installing TLB slots. If fetch faults (`#PF` / `INSN_ABORT` / `PC_ALIGN`), return `false` so `TranslateBlock` delivers the architectural fetch fault first!
   - Delivers pre-instruction fault triggers if armed, unmasked, and fetch-valid (RV64 `Sdtrig` exec, x86 `DR0..DR3` exec `#DB`, AArch64 `Active-pending` Software Step or `DBGBVR` exec).

3. **Add `ArchCpu::CheckAndDeliverPostInsnDebug(CpuContext& ctx, bool retired_without_trap, bool trace_trap, spdlog::logger* logger)` (default `return false;`):**
   - Called in `RunIrInterpBlock` immediately after `RunIrBlock` completes when `!ctx.cpu.debug_exit_pending` (guaranteeing Host GDB watchpoints ALWAYS win first!).
   - Receives `retired_without_trap = !ctx.cpu.trap_pending` (never inferred from `instret` alone, since `SVC` and `INT`/`INT3` increment `instret` even with `trap_pending == true`).
   - When `CheckAndDeliverPostInsnDebug` delivers an exception:
     - **x86_64:** clears `env_.hlt_requested = false; env_.hlt_if_enabled = true;` (so `HLT` with `TF=1` does not sleep at the `#DB` handler entry!) and zeroes `ctx.cpu.exec_budget = 0` (so `JitExecutionEngine::RunSlice`'s hop loop exits cleanly even though `instret` incremented by 1!).
   - **Host GDB `finalize_watch_stop` (`suppress_watchpoints_once_`) interaction:**
     - On `x86_64`: suppress *only* `#DB` trap delivery during `suppress_watchpoints_once_`, while still draining/consuming `pending_data_db_mask_`, `syscall_cleared_tf_`, `retired_iret_`, and advancing `RF` / `mov_ss_shadow_` so no stale state leaks to the next instruction.
     - On `aarch64`: do **NOT** suppress `PSTATE.SS` state transitions when `suppress_watchpoints_once_` is set (used by `step_over_if_bp_or_watch`).
   - **x86_64 behavior:**
     - If `retired_without_trap`:
       - Clears `RFLAGS.RF` if `pre_step_rf_` was set AND the retired instruction was **not** `IRET` (`!retired_iret_`, preserving `RF=1` restored from the stack by `IRETQ`!).
       - Advances `MOV SS` / `POP SS` 1-instruction debug shadow per Intel SDM Vol. 3B §17.3.1.4: `MOV SS`/`POP SS` itself suppresses `#DB` on the `MOV SS`/`POP SS` retirement boundary and arms `mov_ss_shadow_active_` to suppress *exec* BP on the immediately following instruction `<insn>`; after `<insn>` retires, `mov_ss_shadow_active_` is cleared and any `TF`/data `#DB` generated by `<insn>` fires normally.
       - Combines any latched `pending_data_db_mask_` (from guest `DR0..DR3` data watchpoint) and `DR6.BS` (if `pre_step_tf_` was set, not suppressed by `MOV SS`/`POP SS` itself, and not cleared by `SYSCALL`+`SFMASK`), then delivers a trap-class `#DB` (`RIP = ctx.cpu.pc`, `RF = 0` in pushed `RFLAGS`).
     - If `!retired_without_trap`: discards `pending_data_db_mask_` (`#PF`/`#GP`/`#SS` inhibit `#DB` per Intel SDM Vol. 3B §17.3.1.4), clears transient `retired_iret_`/`syscall_cleared_tf_`, and clears `mov_ss_shadow_*` if a synchronous trap took control.
   - **AArch64 behavior:**
     - If `retired_without_trap && pre_step_ss_active_not_pending_`: if the instruction was **not** `ERET` (`!retired_eret_`, which explicitly loads `PSTATE.SS` from `SPSR_EL1`!), and `MDSCR_EL1.SS` is still `1`, clears `PSTATE.SS = 0` (transitioning `Active-not-pending` → `Active-pending` so the very next instruction fetch raises `SOFT_STEP_LOWER`/`SOFT_STEP_SAME`).

4. **Add `ArchCpu::NeedsPostAccessDebugReplay(const CpuState& cpu) const noexcept` (default `return false;`) + Replay in BOTH `RunIrInterpBlock` and `JitExecutionEngine::RunSlice`:**
   - Handles **x86_64 `DR0..DR3` data watchpoints hit during any multi-instruction TB** (`TF == 0 && RF == 0`, no exec BP on page) — across **both `jit` (`JitExecutionEngine::RunSlice`), `ir-interp` (`IrInterpExecutionEngine::RunSlice`), AND `HandleNonCacheableFallback`**:
     - Inside `X86Mmu`, when a Guest `DR0..DR3` data watchpoint matches on a validated non-faulting access while `!in_guest_debug_step_`, `X86Mmu` sets `cpu.trap_pending = true` with `TrapCause::code = kX86TrapDeferredDataDbBit` and aborts **before** mutating guest memory or `A`/`D` bits.
     - In **both** `RunIrInterpBlock` (`execution_engine.cpp:73-78`, guarded by `!is_replay` to forbid recursion) and `JitExecutionEngine::RunSlice` (`execution_engine.cpp:692-698`), BEFORE calling `DeliverPendingTrap`: if `ctx.arch->NeedsPostAccessDebugReplay(ctx.cpu)` is `true`, clear `trap_pending` and replay that 1 instruction via `RunIrInterpBlock(..., /*max_insns_override=*/1U, /*is_replay=*/true)` (where `in_guest_debug_step_ = true` lets the memory access commit, latches `pending_data_db_mask_`, and delivers the exact post-access `#DB` trap at `next_pc` via `CheckAndDeliverPostInsnDebug`!).
     - Zero recursive calls inside `DeliverPendingTrap`, bit-for-bit identical behavior in `ir-interp` and `jit`, and zero impact on `riscv64` or `aarch64`.

---

### 1.2 `x86_64` Guest Hardware Debug Unit (`X86DebugUnit`)

Create a self-contained, Layer 0 unit **`src/core/arch/x86_64/x86_debug_unit.{hpp,cpp}`** (composed into `X86SysRegBank`, mirroring `src/core/arch/riscv/trigger_unit.{hpp,cpp}`):

- **Architectural Constants & Register Semantics (`x86_defs.hpp`, `x86_sysregs.{hpp,cpp}`):**
  - Add `kX86Cr4De = 1ULL << 3` to `x86_defs.hpp` and `kCr4SupportedMask`; advertise `CPUID.01H:EDX[2]` (`DE`).
  - Add `kDebugChanged = 1U << 6` to `kX86SysRegChange` (`x86_sysregs.hpp:133`, free after `kTimerChanged = 1U << 5`).
  - Enforce exact Intel SDM Vol. 3B §17.2.3/§17.2.4 fixed bits on `WriteDr`:
    - `DR6`: reject `(val >> 32) != 0` (`#GP(0)`); store `(val & 0x0000'EFFFULL) | 0xFFFF'0FF0ULL` (bit 12 fixed-0, bits `[31:16]` & `[11:4]` fixed-1).
    - `DR7`: reject `(val >> 32) != 0` (`#GP(0)`); store `(val & 0xFFFF'27FFULL) | 0x0400ULL` (bit 10 fixed-1, bits `15, 14, 12, 11` fixed-0, bit 13 `GD` writable).
    - Verified compatible with existing `tests/unit/test_x86_core.cpp:344-348`.
  - Exact `HelperX86ReadDr` / `HelperX86WriteDr` exception priority:
    1. `CPL != 0` → `#GP(0)`
    2. `DR4` / `DR5` when `CR4.DE == 1` → `#UD` (when `CR4.DE == 0`, aliases to `DR6` / `DR7`, kept consistent in `X86SysRegBank::Dr`/`WriteDr`)
    3. `DR7.GD == 1` (bit 13) → clear `DR7.GD = 0`, latch `DR6.BD` (bit 13), raise fault-class `#DB` without accessing/mutating the target `DR`!
  - `IA32_DEBUGCTL` (MSR `0x1D9`): accept read (`0`) and write (`0`, rejecting unsupported bits cleanly).
  - `WriteCr4`: when `CR4.DE` (bit 3) toggles, recompute `X86DebugUnit` slots (in case `DR7` holds `R/W = 0b10` I/O watchpoints) and set `kDebugChanged`.
  - `HelperX86WriteDr` + `ApplySysRegChanges`: on `kDebugChanged`, call `env->mmu->FlushAllTlb()` (invalidating both paged and flat `TlbBank::MACHINE` entries!), `env->on_flush_vaddr_cache()`, and `cpu->exec_budget = 0`.
  - Full reset of `debug_unit_` and all transient debug flags in `X86SysRegBank::ResetCommonState`, `X86Cpu::ResetToBoot`, and `X86Cpu::ResetToRealModeLocal`.
- **Slot Decoding & Matching (`X86DebugUnit`):**
  - 4 hardware slots `i = 0..3` eagerly decoded on `WriteDr`/`WriteCr4` into cached `Slot{Addr aligned_addr, uint8_t len, uint8_t rw, bool enabled}` + cached 4-bit `exec_mask_` and `data_mask_` (and optional `io_mask_` when `CR4.DE == 1`):
    - Enabled iff `L_i` (`DR7[2*i]`) or `G_i` (`DR7[2*i + 1]`) is `1`.
    - `R/W_i = (DR7 >> (16 + 4*i)) & 3`: `00` = exec (`len = 1`, exact linear `pc == addr`), `01` = data write-only, `10` = I/O R/W (active only when `CR4.DE == 1`, matched in `HelperX86IoIn`/`HelperX86IoOut`), `11` = data read-or-write.
    - `LEN_i = (DR7 >> (18 + 4*i)) & 3`: `00 -> 1B`, `01 -> 2B`, `10 -> 8B`, `11 -> 4B`; `aligned_addr = dr[i] & ~(uint64_t{len} - 1ULL)`.
  - `HasExecBreakpointOnPage(Addr pc)` / `HasDataWatchOnPage(Addr vaddr)`: single zero-test (`exec_mask_ == 0` / `data_mask_ == 0`) fast path!
- **`#DB` Fault vs Trap & `MOV SS` / `REP` / `POPF` / `IRET` / `SYSCALL` Rules:**
  - Two unused `TrapCause::code` bits in `src/core/arch/x86_64/x86_trap.hpp` (alongside `kX86TrapSoftIntBit = 1 << 9`):
    - `kX86TrapSetRfBit = 1ULL << 10`: instructs `DeliverX86Trap` to set `RFLAGS.RF = 1` in the pushed `RFLAGS` image on IDT64 stack frame for fault-class code-BP `#DB` (Intel SDM Vol. 3B §17.3.1.1).
    - `kX86TrapDeferredDataDbBit = 1ULL << 11`: marks a multi-instruction TB deferred data `#DB` for 1-insn replay.
  - `DR6` latch rule (Intel SDM Vol. 3B §18.2.3): sticky accumulation — `dr6 = (dr6 | 0xFFFF'0FF0ULL | new_bits) & ~0x1000ULL` (software clears `DR6`).
  - **`MOV SS` / `POP SS` TB termination (`trans_x86_sys.cpp`, `x86_translator.cpp`, `x86_runtime_helpers.cpp`):**
    - End the TB after `MOV_TO_SREG` and after `POP_SEG`'s `WriteGpr(kRsp, ...)` whenever `static_cast<X86Seg>(insn.seg_reg) == X86Seg::SS` (and mirror in `IsStaticTbTerminator`).
    - On all 3 non-faulting `seg == X86Seg::SS` return paths of `HelperX86LoadSeg`, set `mov_ss_shadow_pending_ = true` and `cpu->exec_budget = 0` (never on `#GP`/`#SS` fault paths).
  - **`HelperX86RepString` (`x86_runtime_helpers.cpp`):**
    - Disable `allow_bulk` whenever `in_guest_debug_step_` or `(X86Rflags(*cpu) & kX86RflagsTf) != 0ULL` (and `ResolveBulkDramPage` also returns `false` on any data-watched page).
    - In the scalar loop, after committing each iteration, if `pending_data_db_mask_ != 0` OR `pre_step_tf_` is set:
      - If `has_rep && count > 0` (and NOT terminated early by `REPE`/`REPNE` `ZF` mismatch): call `RecordTrapOrWatchExit(cpu, pc, insns)` and return `1ULL` so `RIP` stays at `pc` (resuming remaining iterations after `IRETQ`).
      - Else (`count == 0` or `ZF` mismatch): return `0ULL` so `RIP` advances to `next_rip`.
  - **`HelperX86Popf` & `WriteX86GdbReg(eflags)`:** zero `cpu->exec_budget = 0` whenever `TF` or `RF` changes.
  - **`ExecuteX86Syscall` / `ExecuteX86Iretq`:** record `syscall_cleared_tf_` (when `SFMASK` clears `TF`) and `retired_iret_`.
- **`X86Mmu` SoftTLB Bypass & Priority (`x86_mmu.{hpp,cpp}`):**
  - `IsPageWatchedForData(vaddr, sysregs)`: `WatchpointsCoverPage(watchpoints_, vaddr) || sysregs.DebugUnit().HasDataWatchOnPage(vaddr)` — wired into all 5 SoftTLB/bulk bypass sites (`TranslateDataPage` lines 478 & 500, `TrySoftTlbDramHostPtr`, `TranslateFetch`, `ResolveBulkDramPage`).
  - `CheckWatchpointValidated` priority: Host GDB watchpoint > `#PF`/`#GP`/`#SS` (pre-validated with `update_ad = false`, `allow_tlb_install = false`) > Guest `DR0..DR3` data watchpoint (latch `pending_data_db_mask_` in single-step, or raise `kX86TrapDeferredDataDbBit` in normal TB).

---

### 1.3 `aarch64` Guest Hardware Debug Unit (`A64DebugUnit`)

Create a self-contained, Layer 0 unit **`src/core/arch/aarch64/a64_debug_unit.{hpp,cpp}`** (composed into `A64SysRegBank`, mirroring `riscv::TriggerUnit` and `x86::X86DebugUnit`):

- **Fix Existing Bugs & Add Constants (`a64_defs.hpp`, `a64_sysregs.{hpp,cpp}`, `a64_trap.cpp`, `trans_a64_sys.cpp`, `aarch64_cpu.cpp`):**
  - **Fix `a64_sysregs.cpp:781`:** Widen `MDSCR_EL1` write mask from `0x0000'7FFFULL` (which stripped `MDE` bit 15!) to **`0x0000'B001ULL`** (`SS` bit 0, `TDCC` bit 12, `KDE` bit 13, `MDE` bit 15; keeps `HDE` bit 14 = `0` since external halting debug is unimplemented).
  - Add `A64Ec` codes (`a64_defs.hpp`): `BREAKPOINT_LOWER = 0x30U`, `BREAKPOINT_SAME = 0x31U`, `SOFT_STEP_LOWER = 0x32U`, `SOFT_STEP_SAME = 0x33U`, `WATCHPOINT_LOWER = 0x34U`, `WATCHPOINT_SAME = 0x35U`.
  - Add `WATCHPOINT_LOWER` and `WATCHPOINT_SAME` to `ExceptionWritesFar()` in `a64_trap.cpp:11–22`.
  - Add **`a64_sysreg_change::kDebug = 1U << 8`** (avoiding collision with `kTlbFlushTtbr0 = 1 << 6` and `kSpecFlagsChangedUser = 1 << 7`!). In `ApplySysRegChanges` (`a64_runtime_helpers.cpp`), `kDebug` calls `env->mmu->FlushAllTlb()` (invalidating `TlbBank::MACHINE` too when MMU is off!), `env->on_flush_vaddr_cache()`, and `cpu->exec_budget = 0`.
  - Add `kMdscrEl1`, `kOslarEl1`, `kOsdlrEl1`, and all `DBGBVR/BCR/WVR/WCR 0..3` keys to `MsrMustEndBlock` (`trans_a64_sys.cpp:24–46`).
  - Fix `Aarch64Cpu::WriteGdbReg(kGdbRegCpsr)` (`aarch64_cpu.cpp:587–588`) to include `a64::kPstateSs` (bit 21) so Host GDB `cpsr` writes never clobber `PSTATE.SS`.
  - Reset all transient debug flags (`pre_step_ss_active_not_pending_`, `pre_step_pc_`, `retired_eret_`) in `Aarch64Cpu::ResetToBoot`.
- **ARMv8 Debug Enabling, Software Step & Priority (`A64DebugUnit`):**
  - `DebugExceptionsEnabled(uint8_t el, uint64_t pstate)`: false if `OSLK == 1` or `DLK == 1`; `el == 0` → `true`; `el == 1` → `KDE == 1 && (pstate & kPstateD) == 0`.
  - **Software Step State Machine (ARMv8-A §D2.12):**
    - **`Active-pending` (`PSTATE.SS == 0`)**: in `CheckAndDeliverExecTrigger` (higher priority than `DBGBVR` per ARMv8-A Table D2-7), raises `SOFT_STEP_LOWER` (`0x32`) / `SOFT_STEP_SAME` (`0x33`), `ELR_EL1 = pc`, `ISS = 0x0000'0022U` (`ISV=0, IFSC=0x22`).
    - **`Active-not-pending` (`PSTATE.SS == 1`)**: snapshots `pre_step_ss_active_not_pending_ = true`; executes 1 instruction; in `CheckAndDeliverPostInsnDebug`, if `retired_without_trap && !retired_eret_ && MDSCR_EL1.SS`, clears `PSTATE.SS = 0`.
    - **`SVC` while `Active-not-pending` (`a64_trap.cpp`):** Per ARMv8-A §D2.12.3, when `ec == A64Ec::SVC_A64` and `MDSCR_EL1.SS == 1` and `DebugExceptionsEnabled(old_el, old_pstate)` and `(old_pstate & kPstateSs) != 0`, save `SPSR_EL1` with `kPstateSs` cleared (`0`) so `ERET` returns to `EL0` in `Active-pending` right after the syscall. Synchronous faults (`Data Abort`, `Instruction Abort`, `BRK`, `UNKNOWN`) preserve `SPSR_EL1.SS = 1` verbatim.
  - **Hardware Breakpoints (`DBGBVR0..3_EL1` / `DBGBCR0..3_EL1`):**
    - Enabled iff `E == 1`, `BT == 0b0000`, `BAS != 0`, and `PMC` matches `el`.
    - Canonicalizes both `pc` and `dbgbvr[i]` for TBI (`CanonicalizeA64Pc`) before comparing `(va & ~3ULL)`.
    - Validates fetch alignment/translation without side effects before raising `BREAKPOINT_LOWER` (`0x30`) / `BREAKPOINT_SAME` (`0x31`), `ELR_EL1 = pc`, `ISS = 0x0000'0022U`.
  - **Hardware Watchpoints (`DBGWVR0..3_EL1` / `DBGWCR0..3_EL1`):**
    - Enabled iff `E == 1`, `PAC` matches `el`, `LSC` (`01`=load, `10`=store, `11`=both) matches access, and **NOT** reserved (`MASK == 1 || MASK == 2` disabled; `MASK == 0 && BAS == 0` disabled).
    - Canonicalizes both access VA and `dbgwvr[i]` for TBI (`CanonicalizeDataVa`) during matching, while recording the **raw** access VA in `FAR_EL1`!
    - Range matching: for `3 <= MASK <= 31`, `base = dbgwvr & ~((1ULL << MASK) - 1ULL)`, `[base, base + (1ULL << MASK))` (ignoring `BAS`); for `MASK == 0`, 8-byte aligned `base = dbgwvr & ~7ULL` with 8-bit `BAS` byte mask.
    - **Priority in `A64Mmu` (`a64_mmu.{hpp,cpp}`):**
      1. Host GDB watchpoint (`watchpoints_`).
      2. Alignment / Translation / Permission Fault (`Data Abort`, including `!walk.readable` on `AtomicLseRmw`!) validated with `update_ad = false`, `allow_tlb_install = false`.
      3. Guest `DBGWVR/WCR` watchpoint (for `AtomicLseRmw` / `AtomicLseCas`, check BOTH `LSC & 1` and `LSC & 2` since LSE atomics both read and write!): raises synchronous `WATCHPOINT_LOWER` (`0x34`) / `WATCHPOINT_SAME` (`0x35`) BEFORE committing memory, setting `FAR_EL1 = raw_matched_va`, `ELR_EL1 = pc`, `ISS = (is_write ? (1U << 6) : 0U) | 0x22U` (**`CM = 0`** even for `DC ZVA`, where `WnR = 1, CM = 0` per ARMv8-A §D13.2.37!).
    - Wire `IsPageWatchedForData` across **all 7 `A64Mmu` SoftTLB bypass sites**: `TranslateDataBytePage` (MMU-off & MMU-on), `TranslateFetch` (opportunistic `kTagRead`), `Load`, `Store`, `LoadBytes`, `StoreBytes`, and `TrySoftTlbDramHostPtr`.

---

## 2. Task Breakdown & File Map

| Task | Scope | Primary Files | Verification Gate |
|---|---|---|---|
| **Task 1** | Arch-neutral `ArchCpu` + `ExecutionEngine` post-instruction debug & deferred post-access replay hooks (`CheckAndDeliverPostInsnDebug`, `NeedsPostAccessDebugReplay` in BOTH `RunIrInterpBlock` and `JitExecutionEngine::RunSlice`) | `src/machine/arch_cpu.hpp`, `src/machine/execution_engine.cpp`, `tests/unit/test_machine_components.cpp` | `cmake --build`, `ctest -j 8` (100% pass, zero regression), `check_include_dag.py` |
| **Task 2** | `x86_64` `X86DebugUnit` (`RFLAGS.TF`, `RFLAGS.RF`, `DR0..DR7`, `CR4.DE`, `DR7.GD`, `MOV SS`/`POP SS` TB split & shadow, `REP` per-iteration `TF` & `#DB`, `SYSCALL`/`IRET`/`POPF`/`HLT` rules, `X86Mmu` data `#DB`, `X86Cpu` wiring) + unit & IR-vs-JIT diff tests | `src/core/arch/x86_64/x86_debug_unit.{hpp,cpp}`, `src/core/CMakeLists.txt`, `src/core/arch/x86_64/{x86_defs.hpp,x86_sysregs.hpp,x86_sysregs.cpp,x86_trap.hpp,x86_trap.cpp,x86_mmu.hpp,x86_mmu.cpp,x86_runtime_helpers.cpp}`, `src/jit/frontend/x86_64/{x86_translator.cpp,trans_x86_sys.cpp}`, `src/machine/arch/x86_64/{x86_cpu.hpp,x86_cpu.cpp,x86_gdb.cpp}`, `tests/unit/{test_x86_core.cpp,test_x86_baremetal.cpp,test_gdb_stub.cpp}`, `tests/diff/test_x86_ir_vs_jit.cpp` | `ctest -R "X86\|Gdb"` (`ir-interp` & `jit`), `#PF` > Guest `#DB`, Host GDB > Guest `#DB`, `REP` single-step & mid-iteration `#DB`, `MOV SS` shadow, `HLT` + `TF` |
| **Task 3** | `aarch64` `A64DebugUnit` (`MDSCR_EL1` `0xB001` fix, `a64_sysreg_change::kDebug = 1<<8`, `MDSCR_EL1.SS`/`PSTATE.SS` Software Step + `SVC`/`ERET` rules, `DBGBVR/BCR` exec BP + TBI, `DBGWVR/WCR` data WP + `MASK`/`BAS`/TBI/LSE RMW/`DC ZVA` `WnR=1,CM=0`/`FAR_EL1`, all 7 `A64Mmu` SoftTLB bypass sites, `WriteGdbReg(cpsr)` `kPstateSs` fix, `Aarch64Cpu` wiring) + unit & IR-vs-JIT diff tests | `src/core/arch/aarch64/a64_debug_unit.{hpp,cpp}`, `src/core/CMakeLists.txt`, `src/core/arch/aarch64/{a64_defs.hpp,a64_sysregs.hpp,a64_sysregs.cpp,a64_trap.cpp,a64_mmu.hpp,a64_mmu.cpp,a64_runtime_helpers.cpp}`, `src/jit/frontend/aarch64/trans_a64_sys.cpp`, `src/machine/arch/aarch64/{aarch64_cpu.hpp,aarch64_cpu.cpp}`, `tests/unit/{test_a64_core.cpp,test_a64_baremetal.cpp,test_arm_virt_machine.cpp,test_gdb_stub.cpp}`, `tests/diff/test_a64_ir_vs_jit.cpp` | `ctest -R "A64\|Arm\|Gdb"` (`ir-interp` & `jit`), Data Abort > Guest WP, Host GDB > Guest WP, `SVC`/`ERET` Software Step, TBI & `MASK`/`BAS` |
| **Task 4** | Live Linux 6.12 end-to-end `ptrace(PTRACE_SINGLESTEP)` & hardware BP/WP verification on BOTH `x86_64` and `aarch64` + zero JIT regression benchmark + docs update (`docs/debugging.md`) + final whole-branch review | `docs/debugging.md`, optional system test coverage | Live Linux 6.12 `ptrace` test on `x86_64` & `aarch64`, JIT MIPS parity check (`>= 1250 MIPS` on `x86_64`), full `ctest -j 8`, `check_include_dag.py`, `clang-format --dry-run --Werror`, final whole-branch independent review (`Ready to merge: Yes`) |

---

## 3. Mandatory Review Focus Areas

1. **Zero Hot-Path Cost When Idle:** Zero new fields in `CpuState`, zero new inline IR in normal TBs, single-branch O(1) cold-state checks in `HasExecTriggerOnPage` and `IsPageWatchedForData`, verified by live Alpine Linux 6.12 JIT benchmark parity.
2. **Strict Exception Priority Across All 3 Architectures:**
   - **Host GDB (`Z0..Z4`, `s`)** > **Memory / Fetch / Alignment / Page Faults (`#PF`/`#GP`/`#SS` / `Data/Insn Abort` / `PC_ALIGN`)** > **Guest Hardware Debug (`#DB` / `EC=0x30..0x35`)**.
   - `suppress_watchpoints_once_` during Host GDB `finalize_watch_stop` suppresses `#DB` delivery while draining transient state, and never suppresses AArch64 `PSTATE.SS` transitions.
3. **`x86_64` Subtle Architectural Edge Cases:**
   - Replay handled in BOTH `RunIrInterpBlock` (`ir-interp` + non-cacheable fallback) AND `JitExecutionEngine::RunSlice` (`jit`) with recursion guard.
   - `DR6` (`0xFFFF'0FF0` / bit 12 = 0, sticky latch), `DR7` (`0x0400` / bits 15,14,12,11 = 0), `CR4.DE` (`DR4`/`DR5` `#UD`), `DR7.GD` (`#DB` + `DR6.BD`).
   - Fault `#DB` pushes `RF=1`; `IRETQ` restores `RF=1` without clearing; next instruction clears `RF=0`; `POPF`/`IRET`/`SYSRET` `TF: 0→1` fires after *next* insn; `SYSCALL`+`SFMASK` suppresses `#DB`; `MOV SS`/`POP SS` terminates TB and applies exact 1-insn shadow; `HLT`+`TF` clears `hlt_requested` and zeroes `exec_budget`; `REP` disables bulk path under `TF`/`in_guest_debug_step_` and yields per iteration.
4. **`aarch64` Subtle Architectural Edge Cases:**
   - `MDSCR_EL1` mask `0x0000'B001ULL`; `a64_sysreg_change::kDebug = 1U << 8` calling `FlushAllTlb()`; `MsrMustEndBlock` covers all debug sysregs; `WriteGdbReg(cpsr)` preserves `kPstateSs`.
   - `OSLK`/`DLK` gate all debug exceptions; `EL0` ignores `PSTATE.D`/`KDE`; `EL1` requires `KDE && !D`.
   - Software Step (`Active-pending` > `DBGBVR` priority): does NOT clear `PSTATE.SS` on `ERET`, DOES clear `SPSR_EL1.SS` on completed `SVC`, preserves `SPSR_EL1.SS = 1` on faults.
   - `DBGWVR/WCR` TBI canonicalization + raw `FAR_EL1`, `MASK=1..2` disabled, `LSE` RMW checks both `LSC & 1` and `LSC & 2` after `!walk.readable`, `DC ZVA` sets `WnR = 1, CM = 0`, all 7 `A64Mmu` SoftTLB bypass sites covered.
5. **Code Style, Layering & Cleanliness:** `.clang-format` 0 diffs, `check_include_dag.py` 0 violations, `prism` banners/blank lines/comments, grouped semantic Conventional Commits directly on `main`.
