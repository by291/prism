# Multi-Arch & Hardware-Accelerated GDB Debugging, Watchpoints & Disassembly

This document specifies `prism`'s all-stop multi-CPU GDB Remote Serial Protocol (RSP) server across **`riscv64`** (`riscv64-elf-gdb`), **`aarch64`** (`aarch64-elf-gdb`), and **`x86_64`** (`gdb` / `x86_64-elf-gdb`) across all four execution engines (`jit`, `ir-interp`, `hvf`, `kvm`), covering Target XML generation, active/shadow SP banking, canonical `i386:x86-64` register serialization, breakpoints and pre-/post-access watchpoints (including MMU-OFF, `Sdtrig`, and x86 `#PF` priority), HVF/KVM hardware debug integration, and Capstone diagnostics.

---

## 1. GDB Subsystem Architecture & `libuv` Wakeups

`prism_debug` (Layer 1, depending only on `prism_core`, with `capstone::capstone` and `spdlog::spdlog` linked `PRIVATE`) is **100% arch-neutral with zero exemptions** (enforced by `scripts/check_include_dag.py` with no allowlist). All guest Target XML schemas and register serialization live strictly inside `src/machine/arch/{riscv,aarch64,x86_64}/{riscv,a64,x86}_gdb.{hpp,cpp}`:

| Component | Files | Responsibility |
|---|---|---|
| **RSP Wire Codec** | `src/debug/gdb_rsp.{hpp,cpp}` | Socket-free `ComputeChecksum`, `EncodePacket`, `EscapeBinary`/`UnescapeBinary`, hex/LE codecs, 7-state `RspParser` (`kMaxPacketBytes = 65536`) |
| **TCP Server & Dispatcher** | `src/debug/gdb_stub.{hpp,cpp}` | Arch-neutral single-client IPv4 TCP stub (`--gdb <port>` / `<host>:<port>`, ephemeral port `0`), RSP dispatch, `QStartNoAckMode`, mixed-width `g`/`G` serialization, atomic `client_fd_` |
| **Target Adapter** | `src/debug/gdb_target.hpp`, `src/machine/gdb_adapter.{hpp,cpp}` | Arch-neutral `GdbTarget` interface & `MachineGdbAdapter` delegating XML/registers/memory to `ArchCpu` and enforcing hardware BP/WP limits |
| **Arch GDB Plugins** | `src/machine/arch/{riscv,aarch64,x86_64}/{riscv,a64,x86}_gdb.{hpp,cpp}` | Canonical Target XML builders (`qXfer:features:read`) and register codecs for `riscv:rv64`, `aarch64`, and `i386:x86-64` |
| **Session Controller** | `src/machine/gdb_session_controller.{hpp,cpp}` | Multi-CPU all-stop safepoint coordination, `IoEventLoop` one-shot socket wakeups, `WatchpointSuppressGuard` RAII step-over & watchpoint state machine, warm-reboot & teardown safety |

- **`RspParser` & Capabilities:** 7-state incremental FSM handling fragmented TCP reads, mid-frame `$` restarts, runaway oversized frames, and pipelined `Ctrl-C` (`HasPendingEvents()`). `qSupported` advertises `PacketSize=4096;QStartNoAckMode+;qXfer:features:read+;swbreak+;hwbreak+;vContSupported+`.
- **Thread-Safe Socket Lifecycle & Zero-Poll `IoEventLoop` Integration:**
  - `std::atomic<int> client_fd_{-1}` stores the configured socket (`FD_CLOEXEC`, `O_NONBLOCK`, `TCP_NODELAY`, `SO_NOSIGPIPE`/`MSG_NOSIGNAL`) with `release`, and exchanges to `-1` (`acq_rel`) strictly *before* `::close(fd)`.
  - `GdbSessionController::SyncWatch(true)` arms a one-shot `PollEvents::kRead` watch on `IoEventLoop` (eliminating polling syscalls from JIT/accel hot loops). Readiness sets `gdb_wake_requested_` (`release`), calls `smp_.NotifyWakeAll()`, and kicks running HVF/KVM vCPUs. A synchronous `SyncWatch(false)` (`RemoveFd` barrier) runs before `PollRunningDeferredDisconnect`, `ServeSession`, and `~GdbSessionController()`.

---

## 2. Multi-Arch Register Layouts, Target XML & Memory Inspection

`GdbStub` delegates `BuildTargetXmlMap()`, `CoreRegCount()`, `CoreRegByteSize(regnum)`, `PcRegNum()`, and `ThreadExtraInfo(cpu_id)` to `MachineGdbAdapter` → `ArchCpu`, supporting both uniform 64-bit layouts (`riscv64`) and mixed-width layouts (`aarch64`, `x86_64`). On heterogeneous boards (e.g., FU540 E51 + U54), all CPUs align to `PrimaryAppCpuId()`'s XML schema via `ArchCpu::ConfigureGdbSchema(*primary->arch)`.

### RISC-V (`riscv:rv64`, `src/machine/arch/riscv/riscv_gdb.{hpp,cpp}`, `riscv_cpu.cpp`)

| Register Number(s) | Register(s) | Width / Notes |
|---|---|---|
| `0..31` | GPRs `x0..x31` | 64-bit LE (writes to `x0` validate size 8 and are ignored) |
| `32` | `pc` | 64-bit LE (writes clear `wfi_requested`) |
| `33..64` | FPRs `f0..f31` | 64-bit (`D`) or 32-bit (`F`-only, NaN-boxed `[63:32] = 0xFFFF'FFFF`); omitted if `!IsaExt::F`; writes mark `FS = Dirty` |
| `65` | Virtual `priv` | 64-bit LE (`0=U, 1=S, 3=M`); syncs `Mmu` & `ExecutionEngine` |
| `65 + csr_addr` (`66..4160`) | 12-bit CSRs | 64-bit LE via `CsrBank::DebugRead` / `DebugWriteWithChanges` + `ApplyCsrChanges` |

- `g`/`G` transfer `33 × 8 = 264` bytes with atomic rollback on mid-write failure.
- Target XML (`target.xml`, `riscv-64bit-cpu.xml`, optional `riscv-64bit-fpu.xml`, `riscv-64bit-virtual.xml`, `riscv-64bit-csr.xml`) enumerates static ISA-filtered `CsrBank::ImplementedCsrs()` with zero live `DebugRead` side effects. `ThreadExtraInfo`: `"Hart <id> (<M|S|U>[, WFI])"`.

### AArch64 (`aarch64`, `src/machine/arch/aarch64/a64_gdb.{hpp,cpp}`, `aarch64_cpu.cpp`)

| Register Number(s) | Register(s) | Width / Notes |
|---|---|---|
| `0..30` | `x0..x30` | 64-bit LE |
| `31` | Active `sp` | 64-bit LE (`cpu.gpr[31]`: `SP_EL1` in EL1h, `SP_EL0` in EL0/EL1t) |
| `32` | `pc` | 64-bit LE |
| `33` | `cpsr` | **32-bit LE** (`pstate \| nzcv`; writes call `SwapSpForTransition`, sync `A64Mmu` & `ExecutionEngine`) |
| `34..65` | `v0..v31` | 128-bit `aarch64v` union (`vreg_lo[i]` low 64 bits + `vreg_hi[i]` high 64 bits) |
| `66`, `67` | `fpsr`, `fpcr` | 32-bit LE |
| `68..86` | 19 EL1/EL0 sysregs (`aarch64-sysregs.xml`) | 64-bit LE: `sctlr_el1`, `ttbr0_el1`, `ttbr1_el1`, `tcr_el1`, `mair_el1`, `vbar_el1`, `elr_el1`, `spsr_el1`, `esr_el1`, `far_el1`, `sp_el0`, `sp_el1`, `tpidr_el0`, `tpidr_el1`, `mpidr_el1`, `currentel`, `cntvct_el0`, `cntv_ctl_el0`, `cntv_cval_el0` |

- `g`/`G` transfer `33 × 8 + 4 = 268` bytes (`x0..x30`, `sp`, `pc`, 32-bit `cpsr`).
- **Active/Shadow SP Banking:** `sp_el0` and `sp_el1` read/write whichever of `cpu.gpr[31]`, `cpu.sp_el0`, or `sysregs_.SpEl1Shadow()` currently holds that bank. Under HVF/KVM, `AccelExecutionEngine::SyncStateToContext`/`SyncStateFromContext` translate cleanly between hardware `{sp_el0, sp_el1}` and `{gpr[31], sp_el0, SpEl1Shadow()}`.
- **Writable sysregs & write-dirty tracking:** `vbar_el1`, `elr_el1`, `spsr_el1`, `sp_el0`, `sp_el1`, `tpidr_el0`, `tpidr_el1` are writable (RO/MMU-structural sysregs succeed as no-ops on bulk restore). `MachineGdbAdapter::WriteReg` calls `ctx->engine->MarkContextDirty()` so HVF/KVM pushes modified registers back on the next resume.
- **Powered-off CPUs:** `ThreadExtraInfo` reports `"CPU <id> (OFF)"` when `IsPoweredOff()` (from userspace `ArmPsciController` on JIT/IR/HVF, or live `KVM_GET_MP_STATE` on Linux KVM), else `"CPU <id> (EL<0|1>)"`. `ServeSession` refuses to `STEP` a powered-off CPU (returning `TRAP` immediately without stalling `KVM_RUN`), and `Machine::RunCpuLoop` skips breakpoint pre-checks on powered-off CPUs.

### `x86_64` (`i386:x86-64`, `src/machine/arch/x86_64/x86_gdb.{hpp,cpp}`, `x86_cpu.cpp`)

All `x86_64` Target XML and register serialization lives in `machine/arch/x86_64/x86_gdb.{hpp,cpp}` (keeping `src/debug/` 100% arch-neutral). `target.xml` (`<architecture>i386:x86-64</architecture>`) includes 4 feature annexes (`64bit-core.xml`, `64bit-sse.xml`, `64bit-segments.xml`, `x86_64-sysregs.xml`) matching GNU GDB's canonical register numbering (`0..70`):

| Register Number(s) | Feature Annex | Register(s) | Width / Notes |
|---|---|---|---|
| `0..15` | `64bit-core.xml` (`org.gnu.gdb.i386.core`) | `rax, rbx, rcx, rdx, rsi, rdi, rbp, rsp, r8..r15` | 64-bit LE (mapped from ModR/M `X86Gpr` indices via explicit lookup table; `rbp`/`rsp` typed `data_ptr`) |
| `16` | `64bit-core.xml` | `rip` | 64-bit LE (`code_ptr`, `PcRegNum() == 16`) |
| `17` | `64bit-core.xml` | `eflags` | **32-bit LE** (`i386_eflags` bitfield; writes preserve reserved bit 1, reset lazy `kCcOp = EFLAGS`, sync `X86Mmu`) |
| `18..23` | `64bit-core.xml` | `cs, ss, ds, es, fs, gs` | **32-bit LE** selector values (preserves flat `LONG_64` cache / `CS.RPL`, or updates `sel << 4` base in `REAL_16`) |
| `24..31` | `64bit-core.xml` | `st0..st7` | **80-bit (`10` B) LE** `i387_ext`, rotated through `X86FpuState::Top()` (`(Top() + i) & 7`, `softfp::Float80` `[0..7]=mant`, `[8..9]=sign_exp`) |
| `32..39` | `64bit-core.xml` | `fctrl, fstat, ftag, fiseg, fioff, foseg, fooff, fop` | **32-bit LE** (`fcw`, `fsw`, `FullTagWord()`, `fcs`, low 32b `fip`, `fds`, low 32b `fdp`, `fop[10:0]`) |
| `40..55` | `64bit-sse.xml` (`org.gnu.gdb.i386.sse`) | `xmm0..xmm15` | **128-bit (`16` B) LE** `vec128` union (`vreg_lo[i]` low 64b + `vreg_hi[i]` high 64b) |
| `56` | `64bit-sse.xml` | `mxcsr` | **32-bit LE** (`i386_mxcsr`, masked by `kX86MxcsrValidMask = 0xFFFF`) |
| `57..58` | `64bit-segments.xml` (`org.gnu.gdb.i386.segments`) | `fs_base, gs_base` | 64-bit LE (`X86FsBase` / `X86GsBase` in `CpuState::arch_u64`) |
| `59..70` | `x86_64-sysregs.xml` (`org.prism.x86_64.sysregs`) | `kernel_gs_base, cr0, cr2, cr3, cr4, cr8, efer, star, lstar, sfmask, apic_base, tsc` | 64-bit LE (`group="system"`): `cr8` bridges LAPIC `TPR[7:4]`; MSR writes route through `X86SysRegBank::WriteMsr` (enforcing `EFER` invariants); `cr0`/`cr3`/`cr4`/`efer` flush `X86Mmu` TLB + JIT vaddr/spec/priv caches; `tsc` is read-only (`return false` on write) |

- **Canonical `g`/`G` Layout:** `CoreRegCount() == 57` (`0..56`, total **536 bytes** = `1072` hex chars, matching QEMU `qemu-system-x86_64 -s` and fitting comfortably within `PacketSize=4096`) with atomic snapshot/rollback on `G`; `fs_base`, `gs_base`, and `x86_64-sysregs.xml` (`57..70`) are served via `p`/`P`.
- **Thread Descriptions:** `FormatThreadExtraInfo` reports `"CPU <id> (OFF)"` for APs parked in `WAIT_FOR_SIPI` (matching AArch64 powered-off handling) and `"CPU <id> (<LM|PM|RM> CPL<0..3>)"` for online CPUs.

### Side-Effect-Free Memory Inspection (`m`, `M`, `X`)

- Delegates to `ArchCpu::DebugReadMemory` / `DebugWriteMemory` (`GuestMemoryInspector` on RV64; `A64Mmu::DebugRead`/`DebugWrite` on AArch64; `X86Mmu::DebugRead`/`DebugWrite` on `x86_64`):
  - `m` reads cap at `2046` bytes (`PacketSize = 4096`); translation failures return `"E14"`.
  - Walks using current privilege directly (ignoring RV64 `MPRV`; on `x86_64`, walking as `CPL0` with `AC=1` and `X86AccessType::READ` so GDB can inspect and patch read-only kernel text), bypasses PTE/PMP permissions, never mutates A/D bits or `SoftTlb`, never sets `trap_pending`, and reads MMIO/LAPIC via side-effect-free `AddressSpace::PeekPhys` / `X86ApicTarget::PeekMmio`.
  - **Atomic cross-page `DebugWrite`:** Pre-validates canonicality, page translations, and physical writability (`DramHostPtr` fast path or byte-wise `IsPhysMapped` for MMIO, plus LAPIC page routing on `x86_64`) across **every** touched 4 KiB page before committing any byte (zero partial-page mutation on cross-page failure), then fires `NotifyCodePageWrite` / `on_code_page_write_` once per committed page for cross-CPU SMC coherence.

---

## 3. All-Stop Multi-CPU Protocol & Safepoint Coordination

- **Thread IDs & Packets:** 1-based two-digit hex `tid = cpu_id + 1` (`01..08`, wildcards `0`/`-1` default to `stop_cpu_`). Supports `qfThreadInfo`, `qsThreadInfo`, `qC`, `qAttached`, `T<tid>`, `qThreadExtraInfo,<tid>`, `Hg<tid>`, `Hc<tid>`, `vCont?` (`vCont;c;C;s;S`), and multi-clause `vCont` (steps first `s`/`S` CPU while siblings stay parked; otherwise resumes all CPUs).
- **Stop Replies:** `T05thread:<tid>;` (`TRAP`), `T05{swbreak,hwbreak}:;thread:<tid>;`, `T05{watch,rwatch,awatch}:<hex>;thread:<tid>;`, `S02` (`--smp 1`) / `T02thread:<tid>;` (`--smp > 1`) on `INTERRUPT`, and `W<xx>` on exit (suppressed across warm reboots so GDB stays attached).
- **Safepoint & Epoch Discipline:** Shares `SmpCoordinator::RunAtSafepoint(action, wake_wfi_after)` with `SharedTbStore` resets and `TLBI *IS` broadcasts (unlocking `safepoint_mu_` while `ServeUntilResume()` blocks so WFI/offline transitions never deadlock). `gdb_stop_epoch_` prevents dropped `Ctrl-C` and discards stale pre-safepoint watchpoint hits.
- **`--gdb` Initial Pause vs. `--gdb-nowait`:**
  - On JIT/IR, `--gdb` calls `EnterInitialPause()` before spawning workers `1..N-1`.
  - On HVF/KVM, `--gdb` spawns all worker threads first so all N vCPUs pass `AccelStartupBarrier` (finalizing `hv_gic` / `VGIC_V3 + ITS`), then CPU 0 runs `smp_->RunAtSafepoint([&]{ gdb_->EnterInitialPause(); }, true)`.
  - `--gdb-nowait` arms `SyncWatch(true)` on `listen_fd_` and resumes immediately; late attach wakes CPU 0 into `EnterStop(0, INTERRUPT)`.
- **Abrupt Disconnect:** Clears breakpoints/watchpoints inside the active safepoint (when stopped) or via `ClearBreakpointsAtSafepoint()` (when running) before re-arming `listen_fd_`.

---

## 4. Software Breakpoints, Pre-/Post-Access Watchpoints & Hardware Debug

### JIT / IR Breakpoints (`Z0`/`Z1`) & Watchpoints (`Z2`–`Z4`)

- **Virtual-PC Breakpoints:** Stored in `MachineGdbAdapter` (`sw_breakpoints_`, `hw_breakpoints_`, union `all_breakpoints_`) without patching guest DRAM with `ebreak`/`brk`/`int3`. Mutations flush all JIT caches inside the safepoint; translators truncate TBs right before any breakpoint PC, `pcrel` TBs are disabled while breakpoints exist, and `RunSlice` checks breakpoints before `UpdateJumpCache()`.
- **Zero-Overhead Page-Gated Watchpoints (`Z2` Write, `Z3` Read, `Z4` Access):**
  - Suppresses `SoftTlb` data tags on watched pages (RV64: `Mmu::IsPageWatchedForData`; AArch64: `A64Mmu::CheckWatchpoint` runs *before* `SctlrEl1MmuEnabled()`, covering both MMU-OFF and MMU-ON paths; `x86_64`: `X86Mmu` bypasses `SoftTlb` data hits and bulk `REP` acceleration whenever watchpoints are active) and flushes all 4 `SoftTlb` banks across every CPU on mutation.
  - Uses dedicated 1-byte `CpuState::debug_exit_pending` (separate from architectural `trap_pending`).
  - **Pre-Access (`riscv64`, `aarch64`):** Fires **before** memory commit and preserves RV64 `lr`/`sc` reservations across GDB's remove-step-reinsert cycle. `GdbSessionController::ServeSession` tracks `reported_watch_pc[kMaxCpus]` and `reported_bp_cpus[kMaxCpus]` and wraps single-step suppression in RAII `WatchpointSuppressGuard` (always restoring `SetSuppressWatchpointsOnce(false)` on exit): stepping at a reported watchpoint suppresses `sync_irq_and_deliver` and sets `suppress_watchpoints_once_ = true`; continuing steps over all parked sibling CPUs; co-located BP+WP runs `step_one` without suppressing watchpoints so the watchpoint fires cleanly without looping.
  - **Post-Access & `#PF` Priority (`x86_64`):** `X86Cpu::GdbWatchpointPostAccess()` returns `true` to match GNU GDB `amd64-tdep.c` (`DR0..DR3` data-breakpoint trap semantics). Per Intel SDM Vol. 3B §17.3.1.4, `X86Mmu::CheckWatchpointValidated` pre-validates canonicality and page permissions across every touched page without mutating `A`/`D` bits before latching `debug_exit_pending` — ensuring `#PF`/`#GP`/`#SS` faults always take priority over data watchpoints. Before sending `T05{watch,rwatch,awatch}:<hex>;`, `GdbSessionController::ServeSession` retires the watched instruction once under `WatchpointSuppressGuard` so guest memory reflects the store and `$rip` points to the following instruction, while `post_access_watch_stop[cid]` ensures an unreported breakpoint sitting at that next instruction is not skipped.
- **Host Watchpoints vs. Guest Architectural `Sdtrig` Priority (RISC-V):**
  - *Execute:* Host GDB breakpoint (`Z0`/`Z1`) > Guest `Sdtrig` `execute=1` > IALIGN / Fetch fault.
  - *Data:* Illegal instruction > Host GDB watchpoint (`debug_exit_pending`, preserves reservation) > Guest `Sdtrig` `load`/`store` (`ExceptionCode::BREAKPOINT`, latches `hit0`, clears reservation) > Misaligned > Access / Page Fault.

### Guest-Internal Hardware Debug Exceptions (`ptrace`, In-Guest `gdb`, `hw_breakpoint`)

All three architectures implement self-hosted guest hardware debugging across `--exec jit` and `--exec ir-interp` with **0.0% idle JIT hot-path overhead** (zero new fields in `CpuState`, single O(1) cold-state checks in `HasExecTriggerOnPage` and `IsPageWatchedForData`) and strict global priority:

> **Host GDB (`Z0`–`Z4`, `s`) > Fetch / Alignment / Memory Faults (`#PF`/`#GP`/`#SS`, `Data`/`Insn Abort`, `PC_ALIGN`) > Guest Hardware Debug (`Sdtrig`, `#DB`, `EC = 0x30..0x35`).**

#### Unified `ArchCpu` + `ExecutionEngine` Contract (`src/machine/arch_cpu.hpp`, `execution_engine.cpp`)

1. **`HasExecTriggerOnPage(const CpuState&, Addr pc)`:** Forces 1-instruction `RunIrInterpBlock(..., max_insns_override = 1U)` and refuses direct TB chaining / `JumpCache` installation into `pc`.
   - *RISC-V:* `csrs_.HasExecTriggerOnPage(pc, cpu.priv)` (ignores `MIE`/`SIE`).
   - *x86_64:* `debug_unit_.HasExecBreakpointOnPage(pc) || ((X86Rflags(cpu) & (kX86RflagsTf | kX86RflagsRf)) != 0ULL) || mov_ss_shadow_active || mov_ss_shadow_pending` (ignores `RFLAGS.RF` so direct chaining never bypasses an armed exec BP page).
   - *AArch64:* `debug_unit_.NeedsSingleStepOnPage(pc, A64Pstate(cpu), sysregs_.TcrEl1())` (ignores `PSTATE.D` so toggling `DAIF` never flushes `TbCache`/`JumpCache`).
2. **`SetGuestDebugSingleStep(bool)` & `CheckAndDeliverExecTrigger(ctx, trace_trap, logger)` (Pre-Instruction):** Snapshots per-step debug context (`pre_step_tf_`, `pre_step_rf_`, `pre_step_mov_ss_shadow_` on `x86_64`; `pre_step_ss_active_not_pending_` on `aarch64`), drains transient flags unconditionally before early returns so stale state never leaks across JIT exits, and validates instruction-fetch alignment/translation side-effect-free (`ValidateFetchAccess`) before firing exec BPs or Software Step so fetch faults always win first.
3. **`CheckAndDeliverPostInsnDebug(ctx, retired_without_trap, trace_trap, logger)` (Post-Instruction):** Runs after `RunIrBlock` when `!ctx.cpu.debug_exit_pending` (so Host GDB watchpoints always win first), receiving `retired_without_trap = !ctx.cpu.trap_pending` (never inferred from `instret`, since `SVC` and `INT`/`INT3` increment `instret` while trapping).
4. **`NeedsPostAccessDebugReplay(const CpuState&)` (Deferred Multi-Instruction TB Replay):** Handles `x86_64` `DR0..DR3` data and I/O port watchpoints hit inside normal multi-instruction TBs (`TF == 0 && RF == 0`, no exec BP on page). `X86Mmu` / `HelperX86IoIn` / `HelperX86IoOut` latch `trap_pending` with `kX86TrapDeferredDataDbBit` *before* mutating guest memory, `A`/`D` bits, or I/O ports. In **both** `RunIrInterpBlock` (guarded by `!is_debug_replay` to forbid recursion) and `JitExecutionEngine::RunSlice` (covering `jit`, `ir-interp`, and non-cacheable fallback), `ExecutionEngine` clears `trap_pending` and replays that single instruction via `RunIrInterpBlock(..., max_insns_override = 1U, is_debug_replay = true)` with `in_guest_debug_step_ = true` so the access commits once and post-access `#DB` fires cleanly at `next_pc`.

#### Architecture-Specific Units & Invariants

- **RISC-V (`Sdtrig`, `src/core/arch/riscv/trigger_unit.{hpp,cpp}`):** 4 `mcontrol6` execute/load/store triggers (`tselect`, `tdata1..3`, `tinfo`).
- **`x86_64` (`#DB`, `src/core/arch/x86_64/x86_debug_unit.{hpp,cpp}`):**
  - **Registers & fixed bits:** `DR6` enforces `(val & 0x0000'EFFF) | 0xFFFF'0FF0` (bit 12 fixed-0, `[31:16]` & `[11:4]` fixed-1, sticky latch); `DR7` enforces `(val & 0xFFFF'27FF) | 0x0400` (bit 10 fixed-1, bits `15,14,12,11` fixed-0, bit 13 `GD` writable); `(val >> 32) != 0` on either raises `#GP(0)`. `IA32_DEBUGCTL` (`0x1D9`) accepts `0` and rejects non-zero unsupported bits. `CR4.DE` (`CPUID.01H:EDX[2]`) gates `DR4`/`DR5` `#UD` (otherwise aliasing `DR6`/`DR7`) and `R/W = 0b10` I/O port watchpoints. `x86_sysreg_change::kDebugChanged` (`1U << 6`) calls `FlushAllTlb()`, `on_flush_vaddr_cache()`, and zeroes `exec_budget`.
  - **`DR` access exception priority (`HelperX86ReadDr`/`HelperX86WriteDr`):** `CPL != 0` → `#GP(0)` > `DR4`/`DR5` with `CR4.DE == 1` → `#UD` > `DR7.GD == 1` → clear `DR7.GD`, latch `DR6.BD`, raise fault-class `#DB` (`kX86TrapSetRfBit`) without accessing or mutating the register.
  - **4 slots (`DR0..DR3`) & fault vs. trap `#DB`:** `R/W = 00` exec (exact linear PC, fault-class `#DB` pushing `RFLAGS.RF = 1` via `kX86TrapSetRfBit`), `01` data write, `10` I/O R/W (`HelperX86IoIn`/`HelperX86IoOut`, deferred via `kX86TrapDeferredDataDbBit` so side effects execute strictly once), `11` data R/W; `LEN` `00/01/10/11` → naturally aligned `1/2/8/4` B (Intel SDM Vol. 3B §17.2.4). `RFLAGS.RF` auto-clears after every non-`IRET` retirement (preserving `RF = 1` restored by `IRETQ`).
  - **`MOV SS`/`POP SS` shadow, `REP`, `TF`, `SYSCALL` & `HLT`:** `MOV_TO_SREG`/`POP_SEG` targeting `X86Seg::SS` terminate the TB; all non-faulting `HelperX86LoadSeg` `SS` paths set `mov_ss_shadow_pending = true` and `exec_budget = 0`, suppressing `#DB` on the `MOV SS`/`POP SS` retirement boundary and suppressing exec BPs on the immediately following instruction (`mov_ss_shadow_active`, cleared on synchronous fault/trap). `HelperX86RepString` (`x86_mem_helpers.cpp`) disables `allow_bulk` whenever `in_guest_debug_step_`, `TF == 1`, or `DebugUnit().HasAnyData()` (`ResolveBulkDramPage` also rejects data-watched pages) and yields after each iteration with `RIP = pc` while `has_rep && count > 0` (no `ZF` mismatch) so remaining iterations resume after `IRETQ`. `POPF` zeroes `exec_budget` on `TF` changes, and GDB `eflags` writes zero `exec_budget` on `TF`/`RF` changes; `SYSCALL` records `syscall_cleared_tf` when `SFMASK` clears `TF`; a single-stepped `HLT` clears `hlt_requested = false; hlt_if_enabled = true;` and zeroes `exec_budget` before delivering `#DB`.
  - **`X86Mmu` bypass & `suppress_watchpoints_once_`:** `IsPageWatchedForData` covers all 5 SoftTLB/bulk bypass sites (`TranslateDataPage` ×2, `TrySoftTlbDramHostPtr`, `TranslateFetch`, `ResolveBulkDramPage`); `CheckWatchpointValidated` enforces Host GDB > pre-validated `#PF`/`#GP`/`#SS` (no `A`/`D` mutation) > Guest `DR0..DR3`. During Host GDB `finalize_watch_stop`, `suppress_watchpoints_once_` suppresses `#DB` delivery while still draining `pending_data_db_mask_`, `pending_io_db_mask`, `syscall_cleared_tf`, `retired_iret`, and advancing `RF` / `mov_ss_shadow`.
- **`aarch64` (ARMv8 Debug Exceptions, `src/core/arch/aarch64/a64_debug_unit.{hpp,cpp}`):**
  - **Control gates & invalidation:** `MDSCR_EL1` write mask is `0x0000'B001ULL` (`SS` bit 0, `TDCC` bit 12, `KDE` bit 13, `MDE` bit 15; `HDE` bit 14 stays `0`); `OSLAR_EL1`/`OSLSR_EL1.OSLK` and `OSDLR_EL1.DLK` gate all debug exceptions; `EL0` is always enabled (ignoring `PSTATE.D` and `KDE`), while `EL1` requires `KDE && !PSTATE.D`. `ID_AA64DFR0_EL1` advertises 4 BRPs and 4 WRPs. `a64_sysreg_change::kDebug = 1U << 8` calls `FlushAllTlb()` (including `TlbBank::BARE` when MMU is off), `on_flush_vaddr_cache()`, and zeroes `exec_budget`; `MsrMustEndBlock` covers `MDSCR_EL1`, `OSLAR_EL1`, `OSDLR_EL1`, and all `DBGBVR/BCR/WVR/WCR 0..3`; `WriteGdbReg(cpsr)` preserves `a64::kPstateSs` (bit 21).
  - **Software Step (`EC = 0x32`/`0x33`, `ISS = 0x22`):** `Active-pending` (`PSTATE.SS == 0`) takes priority over `DBGBVR` (after fetch-fault validation). `Active-not-pending` (`PSTATE.SS == 1`) clears `PSTATE.SS = 0` after 1 non-`ERET` retirement without trapping (even when `suppress_watchpoints_once_` is set for Host GDB step-over). Per ARMv8-A §D2.12.3, `SVC` executed while `Active-not-pending` clears `SPSR_EL1.SS = 0` so `ERET` returns in `Active-pending` right after the syscall, while synchronous faults (`Data Abort`, `Instruction Abort`, `BRK`, `UNKNOWN`) preserve `SPSR_EL1.SS = 1`.
  - **Breakpoints (`DBGBVR/BCR 0..3`, `EC = 0x30`/`0x31`, `ISS = 0x22`) & Watchpoints (`DBGWVR/WCR 0..3`, `EC = 0x34`/`0x35`):** Breakpoints enable iff `E == 1 && BT == 0 && BAS != 0 && PMC` matches `el`, canonicalize both PC and `DBGBVR` via `CanonicalizeA64Pc`, and yield to fetch faults. Watchpoints enable iff `E == 1 && !WT && PAC` matches `el`, `LSC` matches access (`01` load, `10` store, `11` both), `MASK != 1 && MASK != 2`, and `!(MASK == 0 && BAS == 0)`: `MASK` in `3..31` matches an aligned `2^MASK`-byte range (ignoring `BAS`), while `MASK == 0` uses the 8-byte aligned `BAS` byte mask. Both access VA and `DBGWVR` are canonicalized for TBI (`CanonicalizeDataVa`) while `FAR_EL1` records the **raw** matched VA. `FEAT_LSE` RMW/CAS matches both load (`LSC & 1`) and store (`LSC & 2`) after checking `!walk.readable`; `DC ZVA` checks Device alignment first and raises with `WnR = 1, CM = 0` (ARMv8-A §D13.2.37). `IsPageWatchedForData` covers all `A64Mmu` SoftTLB bypass sites (`TranslateDataBytePage` MMU-off & MMU-on, `TranslateFetch`, `Load`, `Store`, `LoadBytes`, `StoreBytes`, `TrySoftTlbDramHostPtr`).

### `x86_64` Q35 SMP GDB Session Example

```bash
# Terminal 1: start 2-CPU Alpine Linux 6.12 on Q35 paused at `startup_64`
./build/prism --arch x86_64 -M q35 \
  --kernel tmp/linux-x86_64/Image --initrd tmp/linux-x86_64/initramfs.cpio.gz \
  --cmdline "console=ttyS0 earlycon=uart,io,0x3f8" --ram-mb 256 --smp 2 --gdb 1234

# Terminal 2: attach with `gdb` or `x86_64-elf-gdb`
gdb -ex "target remote :1234" \
    -ex "info threads" \
    -ex "info registers" \
    -ex "p/x \$cr3" -ex "p/x \$efer" -ex "p/x \$fs_base"
```

At entry, `info threads` shows `CPU 0 (LM CPL0)` and `CPU 1 (OFF)` (waiting for `INIT-SIPI-SIPI`). Standard `stepi`, `b *<addr>`, `watch`/`rwatch`/`awatch`, `info float`, `p/x $xmm0`, `Ctrl-C` during live execution, and `detach` work identically across `--exec jit` and `--exec ir-interp`.

### HVF & KVM Hardware Debugging (`--exec hvf|kvm`)

- **Capacity & Alignment Enforcement:** `Machine::InitGdb()` passes `hv_vm_->Capabilities().{hw_breakpoints, hw_watchpoints}` (`0` = unlimited on JIT/IR) into `GdbSessionController` → `MachineGdbAdapter`. Adding breakpoints beyond hardware slots or watchpoints with `len > 8` or crossing an 8-byte boundary (`(vaddr & 7) + len > 8`) returns `false` → RSP `E01`.
- **Backend Configuration:** HVF programs `DBGBVR`/`DBGBCR`, `DBGWVR`/`DBGWCR`, `MDSCR_EL1`, `CPSR.SS`, `hv_vcpu_set_trap_debug_reg_accesses(true)` (absorbing Linux `hw_breakpoint_reset()`), and `hv_vcpu_set_trap_debug_exceptions(...)` (only when BPs/WPs/step are armed); Linux KVM configures `KVM_SET_GUEST_DEBUG` (`KVM_GUESTDBG_ENABLE | SINGLESTEP | USE_HW`).
- **`AccelExecutionEngine::StepOne()`:** Flushes `ctx_dirty_` if set, enables `single_step = true` with `include_bps = false` (so stepping over an active HW breakpoint retires cleanly) and `include_wps = !IsSuppressWatchpointsOnce()`, loops past latched `CANCELED` exits from `KickAllVcpus()`, emulates a single trapped instruction (`MMIO` + `FlushPendingMmio()`, `HYPERCALL`, `SYSREG`, `WFI`, `SYSTEM_SHUTDOWN`/`RESET`) and returns immediately, then restores normal debug config and syncs `vcpu_ → CpuContext`.
- **Thread-Affine Sibling Stepping (`SmpCoordinator::RunOnParkedCpu`):** Because HVF and KVM vCPUs are thread-affine, stepping any sibling CPU `c != current_thread_cpu` dispatches `step_one` onto CPU `c`'s parked OS thread via `RunOnParkedCpu(c, ...)` while all other CPUs remain parked at the safepoint.

---

## 5. Capstone Disassembler & CLI Diagnostics

- **`Disassembler` (`src/debug/disassembler.{hpp,cpp}`):** Lock-free `thread_local` RAII Capstone handle supporting `DisassembleRv64` (`RISCV64 | RISCV_C`), `DisassembleArm64`, `DisassembleX86_64`, and `DisassembleHost(HostArch, ...)`.
- **CLI Diagnostic Flags (`src/main.cpp`, logged to `stderr` via `spdlog`):**
  - `--dump-ir`: Logs translated flat SSA IR blocks (`[ir]`).
  - `--dump-asm`: Disassembles and logs newly compiled host machine code (`ARM64`/`x86_64`, `[asm]`).
  - `--trace <channels>`: Strictly validated comma-separated list of `tb`, `trap`, `irq`, `all`.
  - `--stats` / `--inline-stats`: Prints execution telemetry (`guest_insns`, `wall_sec`, `mips`, `tbs_compiled`, `tlb_hits`, `tlb_misses`, `direct_chains_installed`, `indirect_cache_hits`, `code_cache_flushes`, `page_invalidations`; or `vm_exits`, `mmio_exits`, `hypercall_exits`, `sysreg_exits`, `canceled_exits` under HVF/KVM).
