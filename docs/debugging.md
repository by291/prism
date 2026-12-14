# Multi-Arch & Hardware-Accelerated GDB Debugging, Watchpoints & Disassembly

This document specifies `prism`'s all-stop multi-CPU GDB Remote Serial Protocol (RSP) server across both **`riscv64`** (`riscv64-elf-gdb`) and **`aarch64`** (`aarch64-elf-gdb`) and across all four execution engines (`jit`, `ir-interp`, `hvf`, `kvm`), covering Target XML generation, active/shadow SP banking, breakpoints and pre-access watchpoints (including MMU-OFF and `Sdtrig` priority), HVF/KVM hardware debug integration, and Capstone diagnostics.

---

## 1. GDB Subsystem Architecture & `libuv` Wakeups

`prism_debug` (Layer 1, depending only on `prism_core`, with `capstone::capstone` and `spdlog::spdlog` linked `PRIVATE`) is strictly arch-neutral except for `gdb_target_xml.*`:

| Component | Files | Responsibility |
|---|---|---|
| **RSP Wire Codec** | `src/debug/gdb_rsp.{hpp,cpp}` | Socket-free `ComputeChecksum`, `EncodePacket`, `EscapeBinary`/`UnescapeBinary`, hex/LE codecs, 7-state `RspParser` (`kMaxPacketBytes = 65536`) |
| **Target XML Builder** | `src/debug/gdb_target_xml.{hpp,cpp}` | `BuildDefaultGdbCsrList(isa)` & `BuildGdbTargetXmlMap(isa, csrs)` for RISC-V `qXfer:features:read` |
| **TCP Server & Dispatcher** | `src/debug/gdb_stub.{hpp,cpp}` | Arch-neutral single-client IPv4 TCP stub (`--gdb <port>` / `<host>:<port>`, ephemeral port `0`), RSP dispatch, `QStartNoAckMode`, mixed-width `g`/`G` serialization, atomic `client_fd_` |
| **Target Adapter** | `src/debug/gdb_target.hpp`, `src/machine/gdb_adapter.{hpp,cpp}` | Arch-neutral `GdbTarget` interface & `MachineGdbAdapter` delegating XML/registers/memory to `ArchCpu` and enforcing hardware BP/WP limits |
| **Session Controller** | `src/machine/gdb_session_controller.{hpp,cpp}` | Multi-CPU all-stop safepoint coordination, `IoEventLoop` one-shot socket wakeups, step-over & watchpoint state machine, warm-reboot & teardown safety |

- **`RspParser` & Capabilities:** 7-state incremental FSM handling fragmented TCP reads, mid-frame `$` restarts, runaway oversized frames, and pipelined `Ctrl-C` (`HasPendingEvents()`). `qSupported` advertises `PacketSize=4096;QStartNoAckMode+;qXfer:features:read+;swbreak+;hwbreak+;vContSupported+`.
- **Thread-Safe Socket Lifecycle & Zero-Poll `IoEventLoop` Integration:**
  - `std::atomic<int> client_fd_{-1}` stores the configured socket (`FD_CLOEXEC`, `O_NONBLOCK`, `TCP_NODELAY`, `SO_NOSIGPIPE`/`MSG_NOSIGNAL`) with `release`, and exchanges to `-1` (`acq_rel`) strictly *before* `::close(fd)`.
  - `GdbSessionController::SyncWatch(true)` arms a one-shot `PollEvents::kRead` watch on `IoEventLoop` (eliminating polling syscalls from JIT/accel hot loops). Readiness sets `gdb_wake_requested_` (`release`), calls `smp_.NotifyWakeAll()`, and kicks running HVF/KVM vCPUs. A synchronous `SyncWatch(false)` (`RemoveFd` barrier) runs before `PollRunningDeferredDisconnect`, `ServeSession`, and `~GdbSessionController()`.

---

## 2. Multi-Arch Register Layouts, Target XML & Memory Inspection

`GdbStub` delegates `BuildTargetXmlMap()`, `CoreRegCount()`, `CoreRegByteSize(regnum)`, `PcRegNum()`, and `ThreadExtraInfo(cpu_id)` to `MachineGdbAdapter` → `ArchCpu`, supporting both uniform 64-bit layouts (`riscv64`) and mixed-width layouts (`aarch64`). On heterogeneous boards (e.g., FU540 E51 + U54), all CPUs align to `PrimaryAppCpuId()`'s XML schema via `ArchCpu::ConfigureGdbSchema(*primary->arch)`.

### RISC-V (`riscv:rv64`, `src/debug/gdb_target_xml.*`, `src/machine/arch/riscv/riscv_cpu.cpp`)

| Register Number(s) | Register(s) | Width / Notes |
|---|---|---|
| `0..31` | GPRs `x0..x31` | 64-bit LE (writes to `x0` validate size 8 and are ignored) |
| `32` | `pc` | 64-bit LE (writes clear `wfi_requested`) |
| `33..64` | FPRs `f0..f31` | 64-bit (`D`) or 32-bit (`F`-only, NaN-boxed `[63:32] = 0xFFFF'FFFF`); omitted if `!IsaExt::F`; writes mark `FS = Dirty` |
| `65` | Virtual `priv` | 64-bit LE (`0=U, 1=S, 3=M`); syncs `Mmu` & `ExecutionEngine` |
| `65 + csr_addr` (`66..4160`) | 12-bit CSRs | 64-bit LE via `CsrBank::DebugRead` / `DebugWriteWithChanges` + `ApplyCsrChanges` |

- `g`/`G` transfer `33 × 8 = 264` bytes with atomic rollback on mid-write failure.
- Target XML (`target.xml`, `riscv-64bit-cpu.xml`, optional `riscv-64bit-fpu.xml`, `riscv-64bit-virtual.xml`, `riscv-64bit-csr.xml`) enumerates static ISA-filtered `CsrBank::ImplementedCsrs()` with zero live `DebugRead` side effects. `ThreadExtraInfo`: `"Hart <id> (<M|S|U>[, WFI])"`.

### AArch64 (`aarch64`, `src/machine/arch/aarch64/aarch64_cpu.{hpp,cpp}`)

| Register Number(s) | Register(s) | Width / Notes |
|---|---|---|
| `0..30` | `x0..x30` | 64-bit LE |
| `31` | Active `sp` | 64-bit LE (`cpu.gpr[31]`: `SP_EL1` in EL1h, `SP_EL0` in EL0/EL1t) |
| `32` | `pc` | 64-bit LE |
| `33` | `cpsr` | **32-bit LE** (`pstate \| nzcv`; writes call `SwapSpForTransition`, sync `A64Mmu` & `ExecutionEngine`) |
| `34..65` | `v0..v31` | 128-bit `aarch64v` union (`fpr[i]` low 64 B + `vreg_hi[i]` high 64 B) |
| `66`, `67` | `fpsr`, `fpcr` | 32-bit LE |
| `68..86` | 19 EL1/EL0 sysregs (`aarch64-sysregs.xml`) | 64-bit LE: `sctlr_el1`, `ttbr0_el1`, `ttbr1_el1`, `tcr_el1`, `mair_el1`, `vbar_el1`, `elr_el1`, `spsr_el1`, `esr_el1`, `far_el1`, `sp_el0`, `sp_el1`, `tpidr_el0`, `tpidr_el1`, `mpidr_el1`, `currentel`, `cntvct_el0`, `cntv_ctl_el0`, `cntv_cval_el0` |

- `g`/`G` transfer `33 × 8 + 4 = 268` bytes (`x0..x30`, `sp`, `pc`, 32-bit `cpsr`).
- **Active/Shadow SP Banking:** `sp_el0` and `sp_el1` read/write whichever of `cpu.gpr[31]`, `cpu.sp_el0`, or `sysregs_.SpEl1Shadow()` currently holds that bank. Under HVF/KVM, `AccelExecutionEngine::SyncStateToContext`/`SyncStateFromContext` translate cleanly between hardware `{sp_el0, sp_el1}` and `{gpr[31], sp_el0, SpEl1Shadow()}`.
- **Writable sysregs & write-dirty tracking:** `vbar_el1`, `elr_el1`, `spsr_el1`, `sp_el0`, `sp_el1`, `tpidr_el0`, `tpidr_el1` are writable (RO/MMU-structural sysregs succeed as no-ops on bulk restore). `MachineGdbAdapter::WriteReg` calls `ctx->engine->MarkContextDirty()` so HVF/KVM pushes modified registers back on the next resume.
- **Powered-off CPUs:** `ThreadExtraInfo` reports `"CPU <id> (OFF)"` when `IsPoweredOff()` (from userspace `ArmPsciController` on JIT/IR/HVF, or live `KVM_GET_MP_STATE` on Linux KVM), else `"CPU <id> (EL<0|1>)"`. `ServeSession` refuses to `STEP` a powered-off CPU (returning `TRAP` immediately without stalling `KVM_RUN`), and `Machine::RunCpuLoop` skips breakpoint pre-checks on powered-off CPUs.

### Side-Effect-Free Memory Inspection (`m`, `M`, `X`)

- Delegates to `ArchCpu::DebugReadMemory` / `DebugWriteMemory` (`GuestMemoryInspector` on RV64; `A64Mmu::DebugRead`/`DebugWrite` on AArch64):
  - `m` reads cap at `2046` bytes (`PacketSize = 4096`); translation failures return `"E14"`.
  - Walks using current privilege directly (ignoring RV64 `MPRV`), bypasses PTE/PMP permissions, never mutates A/D bits or `SoftTlb`, never sets `trap_pending`, and reads MMIO via side-effect-free `AddressSpace::PeekPhys`.
  - `DebugWrite` validates all touched 4 KiB pages before committing any byte, then broadcasts `on_code_page_write_` for cross-CPU SMC coherence.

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

## 4. Software Breakpoints, Pre-Access Watchpoints & Hardware Debug

### JIT / IR Breakpoints (`Z0`/`Z1`) & Watchpoints (`Z2`–`Z4`)

- **Virtual-PC Breakpoints:** Stored in `MachineGdbAdapter` (`sw_breakpoints_`, `hw_breakpoints_`, union `all_breakpoints_`) without patching guest DRAM with `ebreak`/`brk`. Mutations flush all JIT caches inside the safepoint; translators truncate TBs right before any breakpoint PC, `pcrel` TBs are disabled while breakpoints exist, and `RunSlice` checks breakpoints before `UpdateJumpCache()`.
- **Zero-Overhead Page-Gated Pre-Access Watchpoints (`Z2` Write, `Z3` Read, `Z4` Access):**
  - Suppresses `SoftTlb` data tags on watched pages (RV64: `Mmu::IsPageWatchedForData`; AArch64: `A64Mmu::CheckWatchpoint` runs *before* `SctlrEl1MmuEnabled()`, covering both MMU-OFF and MMU-ON paths) and flushes all 4 `SoftTlb` banks across every CPU on mutation.
  - Uses dedicated 1-byte `CpuState::debug_exit_pending` (separate from architectural `trap_pending`), firing **before** memory commit and preserving RV64 `lr`/`sc` reservations across GDB's remove-step-reinsert cycle.
  - `GdbSessionController::ServeSession` tracks `reported_watch_pc[kMaxCpus]` and `reported_bp_cpus[kMaxCpus]`: stepping at a reported watchpoint suppresses `sync_irq_and_deliver` and sets `suppress_gdb_watchpoints_once = true`; continuing steps over all parked sibling CPUs; co-located BP+WP runs `step_one` without suppressing watchpoints so the watchpoint fires cleanly without looping.
- **Host Watchpoints vs. Guest Architectural `Sdtrig` Priority (RISC-V):**
  - *Execute:* Host GDB breakpoint (`Z0`/`Z1`) > Guest `Sdtrig` `execute=1` > IALIGN / Fetch fault.
  - *Data:* Illegal instruction > Host GDB watchpoint (`debug_exit_pending`, preserves reservation) > Guest `Sdtrig` `load`/`store` (`ExceptionCode::BREAKPOINT`, latches `hit0`, clears reservation) > Misaligned > Access / Page Fault.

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
  - `--stats` / `--inline-stats`: Prints execution telemetry (`guest_insns`, `wall_sec`, `mips`, `tbs_compiled`, `tlb_hits`, `tlb_misses`, `direct_chain_hits`, `indirect_cache_hits`, `code_cache_flushes`, `page_invalidations`; or `vm_exits`, `mmio_exits`, `hypercall_exits`, `sysreg_exits`, `canceled_exits` under HVF/KVM).
