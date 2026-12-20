# Multi-Arch & Hardware-Accelerated GDB Debugging, Watchpoints & Disassembly

This document specifies `prism`'s all-stop multi-CPU GDB Remote Serial Protocol (RSP) server across **`riscv64`** (`riscv64-elf-gdb`), **`aarch64`** (`aarch64-elf-gdb`), and **`x86_64`** (`gdb` / `x86_64-elf-gdb`) across all four execution engines (`jit`, `ir-interp`, `hvf`, `kvm`), covering Target XML generation, active/shadow SP banking, canonical `i386:x86-64` register serialization, breakpoints and pre-/post-access watchpoints (including MMU-OFF, `Sdtrig`, and x86 `#PF` priority), HVF/KVM hardware debug integration, and Capstone diagnostics.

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

`GdbStub` delegates `BuildTargetXmlMap()`, `CoreRegCount()`, `CoreRegByteSize(regnum)`, `PcRegNum()`, and `ThreadExtraInfo(cpu_id)` to `MachineGdbAdapter` → `ArchCpu`, supporting both uniform 64-bit layouts (`riscv64`) and mixed-width layouts (`aarch64`, `x86_64`). On heterogeneous boards (e.g., FU540 E51 + U54), all CPUs align to `PrimaryAppCpuId()`'s XML schema via `ArchCpu::ConfigureGdbSchema(*primary->arch)`.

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
| `40..55` | `64bit-sse.xml` (`org.gnu.gdb.i386.sse`) | `xmm0..xmm15` | **128-bit (`16` B) LE** `vec128` union (`fpr[i]` low 64b + `vreg_hi[i]` high 64b) |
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
  - **Pre-Access (`riscv64`, `aarch64`):** Fires **before** memory commit and preserves RV64 `lr`/`sc` reservations across GDB's remove-step-reinsert cycle. `GdbSessionController::ServeSession` tracks `reported_watch_pc[kMaxCpus]` and `reported_bp_cpus[kMaxCpus]`: stepping at a reported watchpoint suppresses `sync_irq_and_deliver` and sets `suppress_gdb_watchpoints_once = true`; continuing steps over all parked sibling CPUs; co-located BP+WP runs `step_one` without suppressing watchpoints so the watchpoint fires cleanly without looping.
  - **Post-Access & `#PF` Priority (`x86_64`):** `X86Cpu::GdbWatchpointPostAccess()` returns `true` to match GNU GDB `amd64-tdep.c` (`DR0..DR3` data-breakpoint trap semantics). Per Intel SDM Vol. 3B §17.3.1.4, `X86Mmu::CheckWatchpointValidated` pre-validates canonicality and page permissions across every touched page without mutating `A`/`D` bits before latching `debug_exit_pending` — ensuring `#PF`/`#GP`/`#SS` faults always take priority over data watchpoints. Before sending `T05{watch,rwatch,awatch}:<hex>;`, `GdbSessionController::ServeSession` retires the watched instruction once (with watchpoints suppressed for that step) so guest memory reflects the store and `$rip` points to the following instruction, while `post_access_watch_stop[cid]` ensures an unreported breakpoint sitting at that next instruction is not skipped.
- **Host Watchpoints vs. Guest Architectural `Sdtrig` Priority (RISC-V):**
  - *Execute:* Host GDB breakpoint (`Z0`/`Z1`) > Guest `Sdtrig` `execute=1` > IALIGN / Fetch fault.
  - *Data:* Illegal instruction > Host GDB watchpoint (`debug_exit_pending`, preserves reservation) > Guest `Sdtrig` `load`/`store` (`ExceptionCode::BREAKPOINT`, latches `hit0`, clears reservation) > Misaligned > Access / Page Fault.

### Guest-Internal Hardware Debug Exceptions (`ptrace`, In-Guest `gdb`, `hw_breakpoint`)

All three architectures implement self-hosted guest hardware debugging for `--exec jit` and `--exec ir-interp` with **0.0% idle JIT hot-path overhead** (zero new fields in `CpuState`, single O(1) cold-state checks in `HasExecTriggerOnPage` and `IsPageWatchedForData`) via arch-neutral `ArchCpu` hooks (`HasExecTriggerOnPage`, `SetGuestDebugSingleStep`, `CheckAndDeliverExecTrigger`, `CheckAndDeliverPostInsnDebug`, `NeedsPostAccessDebugReplay`):

- **RISC-V (`Sdtrig`, `src/core/arch/riscv/trigger_unit.{hpp,cpp}`):** 4 `mcontrol6` execute/load/store triggers (`tselect`, `tdata1..3`, `tinfo`).
- **`x86_64` (`#DB`, `src/core/arch/x86_64/x86_debug_unit.{hpp,cpp}`):**
  - `RFLAGS.TF` single-step `#DB` (honoring `POPF`/`IRETQ`/`SYSRET` `TF: 0→1` delay, `SYSCALL`+`SFMASK` suppression, `HLT` wake, `MOV SS`/`POP SS` 1-instruction shadow, and per-iteration `REP` stepping), `RFLAGS.RF` fault-resume suppression and auto-clear (preserved on `IRETQ`), `DR7.GD` General Detect (`#DB` + `DR6.BD`), `CR4.DE` (`CPUID.01H:EDX[2]`, `DR4`/`DR5` `#UD`, and I/O port watchpoints), and `IA32_DEBUGCTL` (`0x1D9`).
  - 4 hardware slots (`DR0..DR3`, `DR6` sticky latch with fixed bits, `DR7` fixed bits): execution breakpoints (`R/W=00`, fault-class `#DB` pushing `RF=1` on the IDT64 frame) and 1/2/4/8-byte data write / read-write watchpoints (`R/W=01/11`, post-access trap-class `#DB` via single-instruction replay in both `jit` and `ir-interp`).
  - **Priority:** Host GDB (`Z0`–`Z4`, `s`) > Fetch / Memory Faults (`#PF`/`#GP`/`#SS`) > Guest `#DB`.
- **`aarch64` (ARMv8 Debug Exceptions, `src/core/arch/aarch64/a64_debug_unit.{hpp,cpp}`):**
  - `MDSCR_EL1` (`SS`, `TDCC`, `KDE`, `MDE` mask `0x0000'B001`), `OSLAR_EL1`/`OSLSR_EL1.OSLK`, `OSDLR_EL1.DLK`, `EL0` unmasked vs `EL1` `KDE && !PSTATE.D` gating, and `ID_AA64DFR0_EL1` advertising 4 BRPs and 4 WRPs.
  - **Software Step (`EC=0x32`/`0x33`):** Full `Active-not-pending` (`PSTATE.SS=1`) → `Active-pending` (`PSTATE.SS=0`) state machine (preserving `PSTATE.SS` on `ERET`, clearing `SPSR_EL1.SS` on completed `SVC` per ARMv8-A §D2.12.3, preserving `SPSR_EL1.SS` on synchronous faults, and prioritizing `Active-pending` over `DBGBVR`).
  - **Hardware Breakpoints (`DBGBVR/BCR 0..3`, `EC=0x30`/`0x31`) & Watchpoints (`DBGWVR/WCR 0..3`, `EC=0x34`/`0x35`):** TBI canonicalization with raw VA written to `FAR_EL1`, `BAS` 8-byte masks and `MASK` `3..31` power-of-2 ranges (`MASK=1..2` & `WT=1` disabled), `FEAT_LSE` RMW/CAS matching both load and store watchpoints, `DC ZVA` (`WnR=1, CM=0`), and synchronous pre-access delivery across all `A64Mmu` paths.
  - **Priority:** Host GDB (`Z0`–`Z4`, `s`, with TBI canonicalization and LSE dual read/write matching) > Alignment / Translation / Permission Faults (`Data`/`Insn Abort`, `PC_ALIGN`) > Guest Debug Exceptions.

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
  - `--stats` / `--inline-stats`: Prints execution telemetry (`guest_insns`, `wall_sec`, `mips`, `tbs_compiled`, `tlb_hits`, `tlb_misses`, `direct_chain_hits`, `indirect_cache_hits`, `code_cache_flushes`, `page_invalidations`; or `vm_exits`, `mmio_exits`, `hypercall_exits`, `sysreg_exits`, `canceled_exits` under HVF/KVM).
