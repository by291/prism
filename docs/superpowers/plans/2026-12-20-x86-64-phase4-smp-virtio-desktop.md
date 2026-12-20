# x86_64 Phase 4: SMP (`1..8`), Full VirtIO 1.2 PCIe & Alpine Desktop Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use `superpowers:subagent-driven-development` (recommended) or `superpowers:executing-plans` to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.
>
> **Execution Contract:**
> - Work directly on `main` (per user preference — no feature branches; do NOT push unless explicitly requested).
> - Group commits cleanly using semantic Conventional Commits (`feat(...)`, `fix(...)`, `refactor(...)`, `test(...)`, `docs(...)`); NEVER use meaningless `phase4:` prefixes.
> - Follow `prism` code style strictly: `.clang-format` (Google C++20, 100 cols), `prism`-style `// ===...===` file banners, logical blank lines separating phases/blocks, and detailed comments explaining architectural invariants, lock hierarchy, and cross-CPU ordering.
> - Zero new third-party dependencies in `vcpkg.json`; `python3 scripts/check_include_dag.py` must report 0 violations after every task.

**Goal:** Bring `prism --arch x86_64 -M q35` to full multi-core parity with QEMU `q35` (`--smp 1..8` via real Linux `trampoline_64.S` `INIT-SIPI-SIPI` 16→32→64 mode switching, full VirtIO 1.2 PCIe + MSI-X desktop stack covering all 8 devices, and first-class `scripts/linux.py --arch x86_64` fetch/run/bench/desktop workflows), verified end-to-end by booting unmodified upstream Alpine Linux 6.12 LTS `x86_64` on 4 vCPUs with X11/JWM desktop.

**Architecture:** Phase 4 builds directly on Phase 0–3's multi-arch substrate without distorting any 64-bit hot path or existing `riscv64`/`aarch64` code:
1. **Zero-Cost Non-64 Mode (`REAL_16`/`PROT_32`) Execution Model:** Maintain the invariant that `CpuState::pc` ALWAYS holds the **linear instruction pointer** (`CS.base + IP/EIP/RIP`), keeping `SharedTbStore`, `LocalVaddrCache`, `JumpCache`, and GDB breakpoints 100% arch-uniform. When `spec.mode == X86ExecMode::LONG_64`, `CS.base == 0` and the JIT hot path pays **zero** overhead (0 bytes, 0 cycles, 0 extra `arch_u64` slots). When `spec.mode != X86ExecMode::LONG_64` (only during the ~80-instruction AP `trampoline_64.S` bring-up), memory/stack/string/control lowering dynamically resolves effective segment bases via a lightweight C-ABI helper (`HelperX86ReadSegBase`), enforces 16/32-bit address/stack widths, and transitions `REAL_16 → PROT_32 → IA-32e Compat → LONG_64` via `LMSW`, `MOV CR0/CR3/CR4`, `WRMSR EFER`, and far jumps/calls (`0xEA`, `0x9A`, `0xFF /3`, `0xFF /5`).
2. **Cohesive SMP `INIT-SIPI-SIPI` Lifecycle:** `X86ApicController` emits `on_init_cb_` and `on_sipi_cb_` strictly outside `mu_` (with `SIPI` setting `events.wake = true`), `X86Q35Board` maintains an atomic `X86Cpu*` registry mirroring `ArmVirtBoard`'s PSCI CPU table, and `X86Cpu` atomically transitions `kPowerOff ↔ kPowerSipiPending ↔ kPowerRunning` with idempotent `RequestInit()` support for CPU hotplug/re-INIT. Cross-CPU TLB shootdowns, `LOCK` atomics (`std::atomic_ref` + `mmio_amo_mutex`), and `text_poke` SMC broadcasts reuse `SmpCoordinator` natively.
3. **Full VirtIO 1.2 PCIe + MSI-X Stack:** Because Phase 3 composed `VirtioBoardHost` directly into `X86Q35Board` (PCIe-only, ECAM `0xB000'0000`, MMIO32 `0xC000'0000`, MMIO64 aligned above high DRAM for BAR4 DAX, INTx GSIs `16..19`, MSI-X routed to `X86ApicController::WriteMsi`), all 8 VirtIO 1.2 PCIe devices (`blk`, `rng`, `console`, `net`, `fs`+DAX, `gpu`/VNC, `input`, `snd`) are already structurally wired. Phase 4 hardens SMP MSI-X routing (`RH` bit / Lowest-Priority target selection / cluster broadcast `0xFF`) and validates all 8 devices end-to-end in both hermetic C++ integration tests and live 4-core Alpine Linux 6.12.
4. **Extensible Per-Arch `scripts/linux_tools/` Architecture:** Replace ad-hoc `aarch64` vs `riscv64` binary ternaries across `env.py`, `fetch.py`, `images.py`, `run.py`, and `bench.py` with a declarative `ARCH_PROFILES` registry in `scripts/linux_tools/env.py`, making `x86_64` (`q35`) a first-class peer and ensuring any future 4th architecture plugs in at a single definition site.

**Tech Stack:** C++20, GoogleTest/CTest, Python 3 `unittest`, Alpine Linux v3.21 `linux-lts` (6.12) `x86_64` + BusyBox + Xorg/JWM.

---

## Architectural Invariants & Long-Term Design Decisions

| Invariant / Decision | Long-Term Rationale |
|---|---|
| **`CpuState::pc` is ALWAYS Linear IP (`CS.base + offset`)** | Eliminates `CS.base` TB-cache aliasing across SIPI vectors (`0x0800:0000` vs `0x9900:0000`) without widening `X86TbSpecFlags` or modifying `SoftTlb`/`SharedTbStore`/`JumpCache`. `LONG_64` has `CS.base == 0`, paying zero cost. |
| **Segment Bases via Helper Only When `spec.mode != LONG_64`** | Preserves all 8 hot slots in `CpuState::arch_u64` (`kCc*`, `kRflags`, `kFsBase`, `kGsBase`, `kMxcsr`). Non-64 mode runs <100 trampoline instructions per AP boot; helper lookup keeps `LONG_64` IR and native code completely untouched. |
| **Single Shared `ExecuteX86FarJumpCall` in Layer 0 `x86_trap.cpp`** | Reuses `FetchLegacySegDesc` and privilege/descriptor validation shared with `ExecuteX86Iretq` and `ExecuteX86Retf`; handles `0xEA`, `0x9A`, `0xFF /3`, and `0xFF /5` uniformly in both Real Mode (`CR0.PE == 0`) and Protected/Compat/Long Mode (`CR0.PE == 1`). |
| **Lock-Outside-Callback APIC `INIT`/`SIPI` Dispatch** | Preserves `X86ApicController`'s single-leaf-mutex hierarchy: `on_init_cb_`, `on_sipi_cb_`, and `irq_wake_cb_` are snapshotted under `mu_` and invoked strictly in `DispatchEvents()` outside `mu_`, preventing lock-order inversions with `SmpCoordinator::wake_mu_`. |
| **Atomic Per-CPU Registry in `X86Q35Board`** | Mirrors `ArmVirtBoard` (`psci_.RegisterCpu`), safely handling `CreateArchCpu` and teardown order (`apic_` callbacks cleared in `~X86Q35Board()` before `cpus_` or `X86Cpu` destruction). |
| **Declarative `ARCH_PROFILES` in `scripts/linux_tools/env.py`** | Eliminates brittle `if arch == "aarch64" else ...` ternaries across 5 Python modules; centralizes default machine (`q35`), default serial cmdline, QEMU binary/machine flags, BIOS requirement, and workload dir per architecture. |

---

## Review Focus Areas (Per-Task & Final Whole-Branch Audit)

1. **Non-64 Mode Correctness & `LONG_64` Zero-Regression:** Verify `spec.mode == LONG_64` emits identical IR with zero added helper calls; verify `REAL_16` (`CS = vec << 8`, `pc = vec << 12`) → `LMSW` → `ljmpl` (`PROT_32`) → `CR4.PAE`/`CR3`/`EFER.LME`/`CR0.PG` (Compat Mode with `ApplySysRegChanges` refreshing priv bank) → `ljmpl *m16:32` (`LONG_64`) works identically in `ir-interp` and `jit`, including 16-bit `lgdtw` (24-bit base mask) vs `0x66 lgdtl` (32-bit base) and 16-bit `REP` strings (`addr_size == 2`).
2. **SMP Lock Hierarchy & `INIT-SIPI-SIPI` Race Safety:** Verify `on_init_cb_`/`on_sipi_cb_`/`irq_wake_cb_` never execute under `X86ApicController::mu_`, duplicate 2nd `SIPI` is atomically ignored without clobbering the running AP, `INIT` de-assert is ignored, and warm reboot (`0x0CF9`) re-parks APs `1..N-1` cleanly in `kPowerOff` without losing `SIPI` wakeups.
3. **PCIe MSI-X & BAR4 DAX Under SMP:** Verify `X86ApicController::WriteMsi` routes MSI-X vectors to both CPU 0 and secondary APs (`dest_id = (addr >> 12) & 0xFF`, `RH`/Lowest-Priority/Logical), and verify BAR4 64-bit prefetchable DAX apertures sit cleanly inside `PCI0._CRS` MMIO64 without overlapping high DRAM (`> 2 GiB`).
4. **Script Tooling Backwards Compatibility:** Verify existing `riscv64` (`virt` & `sifive_u`) and `aarch64` (`virt`) CLI behavior, default directories, and all 45 existing script unit tests stay 100% green alongside new `x86_64` `q35` tests.
5. **Live 4-Core Linux 6.12 & Desktop Proof:** Verify unmodified Alpine Linux 6.12 boots cleanly with `--smp 4`, all 4 CPUs online, zero fatal kernel/ACPI/MSR errors, VirtIO-blk/net/fs(DAX)/gpu/input/snd/console/rng active with MSI-X, and X11/JWM desktop running over VNC.

---

## Task Breakdown

### Task 1: Non-64 Mode (`REAL_16` / `PROT_32`) Trampoline Foundation (`trampoline_64.S` Subset)

**Files:**
- Modify: `src/core/arch/x86_64/x86_sysregs.cpp` (`ResetToRealMode` sets `cpu.pc = cs_base`; `CaptureSpecFlags` gates `pcrel` on `mode == LONG_64`; `WriteCr0` / `Lmsw` helper)
- Modify: `src/core/arch/x86_64/x86_trap.hpp`, `src/core/arch/x86_64/x86_trap.cpp` (`ExecuteX86FarJumpCall`, `ExecuteX86Retf` real-mode + non-64 `CS.base`/`SS.base` handling)
- Modify: `src/core/arch/x86_64/x86_runtime_helpers.hpp`, `src/core/arch/x86_64/x86_runtime_helpers.cpp` (`HelperX86ReadSegBase`, `HelperX86FarJumpCall`, `HelperX86Lmsw`, `HelperX86LgdtLidt`/`HelperX86SgdtSidt` 16/32/64-bit base handling, `HelperX86RepString` 16-bit `addr16` preserving bits `[63:16]` + `seg_override` in `PackX86RepStringArg[35:32]` + segment bases, `ApplySysRegChanges` `on_priv_change` using full 3-bank `ActivePrivBank` logic on `kTlbBankSwitch`)
- Modify: `src/jit/frontend/x86_64/x86_decoder.hpp`, `src/jit/frontend/x86_64/x86_decoder.cpp` (`JMP_FAR`, `CALL_FAR`, `LMSW`, `SMSW`, `WBINVD`, `INVD`, `0xEA`, `0x9A`, `0xFF /3`, `0xFF /5`, `0x0F 0x08`, `0x0F 0x09`, `0x0F 0x01 /4,/6` BOTH register & memory forms, `GRP7 /0..3` `FORCE_64_LONG` `op_size`)
- Modify: `src/jit/frontend/x86_64/x86_translator_internal.hpp` (`ComputeEa`/`ComputeMoffsEa` non-64 segment base resolution; `EmitReadSegBase` helper; stack-width helper)
- Modify: `src/jit/frontend/x86_64/trans_x86_alu.cpp` (non-64 `PUSH`/`POP` stack pointer width & `SS.base`)
- Modify: `src/jit/frontend/x86_64/trans_x86_ctrl.cpp` (non-64 `JMP`/`Jcc`/`JRCXZ`/`LOOP`/`CALL`/`RET`/`LEAVE`/`PUSHF`/`POPF` width, `IP`/`EIP` wraparound relative to `CS.base`, `SS.base`, `JMP_FAR` / `CALL_FAR`)
- Modify: `src/jit/frontend/x86_64/trans_x86_sys.cpp` (`LMSW`, `SMSW`, `WBINVD`, `INVD`, `LGDT`/`LIDT`/`SGDT`/`SIDT` `op_size`, non-64 `PUSH_SEG`/`POP_SEG`/`INS`/`OUTS`)
- Modify: `src/machine/arch/x86_64/x86_cpu.cpp` (`PrepareTbFetch` gates `pcrel` on `ExecMode() == LONG_64`)
- Modify: `tests/unit/test_x86_frontend.cpp`, `tests/unit/test_x86_baremetal.cpp`

**Key Technical Details:**
- **`cpu.pc` Linear-IP Invariant & `pcrel` Gating:**
  - `X86SysRegBank::ResetToRealMode(CpuState& cpu, uint16_t cs_selector)` sets `CS.selector = cs_selector`, `CS.base = static_cast<uint64_t>(cs_selector) << 4`, and **`cpu.pc = cs_desc.base`** (`IP = 0`, matching `CS:0000`).
  - Gate `X86TbSpecFlags::pcrel` strictly on `mode == X86ExecMode::LONG_64` in BOTH `X86SysRegBank::CaptureSpecFlags` and `X86Cpu::PrepareTbFetch`, preventing `READ_PC_PAGE_BASE` aliasing across non-64 `CS.base` values (including Compat Mode at `CPL == 3 && CR0.PG == 1`).
  - Near branches/jumps/calls/returns in non-64 mode (`spec.mode != LONG_64`): wrap relative targets for `JMP`/`Jcc`/`JRCXZ`/`LOOP`/`CALL` cleanly within 16-bit (`op_size == 2`) or 32-bit (`op_size == 4`) offset relative to `CS.base` (`cs_base + ((next_linear - cs_base + disp) & ip_mask)`), push/pop `op_size`-wide offset (`next_linear - cs_base`) on `CALL`/`RET` using `SS.base`, and add `HelperX86ReadSegBase(CS)` on indirect near `JMP r/m` / `CALL r/m` / `RET`.
- **`WBINVD` (`0x0F 0x09`) & `INVD` (`0x0F 0x08`):**
  - Linux `trampoline_64.S` begins `trampoline_start` with `cli; wbinvd;` (and Q35 FADT advertises `WBINVD`). Decode `0x0F 0x08` (`INVD`) and `0x0F 0x09` (`WBINVD`) as `CPL == 0` (`#GP(0)` otherwise, reject `LOCK` → `#UD`) architectural no-ops (emulated DRAM is coherent).
- **Far Jump / Call (`0xEA`, `0x9A`, `0xFF /3`, `0xFF /5`) & Non-64 `RETF`:**
  - `0xEA` (`JMP_FAR` direct) and `0x9A` (`CALL_FAR` direct) are valid ONLY when `mode != LONG_64` (`#UD` in `LONG_64`); they decode `ptr16:16` (`op_size == 2`: 2B offset + 2B selector) or `ptr16:32` (`op_size == 4`: 4B offset + 2B selector), storing offset in `insn.imm` and 16-bit selector in a dedicated `uint16_t far_selector` (or `disp`/`imm2`) field on `X86DecodedInsn`.
  - `0xFF /5` (`JMP_FAR` indirect `m16:16` / `m16:32` / `m16:64`) and `0xFF /3` (`CALL_FAR` indirect `m16:16` / `m16:32` / `m16:64`): memory operand only (`!insn.is_mem -> #UD`), read `op_size` bytes offset + 2 bytes selector from `[EA]`, invoke `HelperX86FarJumpCall`.
  - `ExecuteX86FarJumpCall`:
    - Real Mode (`CR0.PE == 0`): sets `CS.selector = new_sel`, `CS.base = uint64_t{new_sel} << 4`, `CS.limit = 0xFFFF`, real-mode flags, pushes `CS` & `next_ip` (`op_size` each, using `SS.base` + stack width) if `is_call`, sets `cpu.pc = CS.base + (new_off & (op_size == 2 ? 0xFFFF : 0xFFFF'FFFF))`.
    - Protected / Compat / Long Mode (`CR0.PE == 1`): fetches 8-byte GDT/LDT descriptor via `FetchLegacySegDesc`, validates `S=1`, executable, `P=1`, DPL/RPL, updates `CS` (setting `L`/`D/B` so `ExecMode()` transitions cleanly to `PROT_32` or `LONG_64`!), validates canonical RIP if `cs_is_64`, sets `cpu.pc = cs_is_64 ? new_off : (new_cs.base + new_off)`, clears `reservation_valid`, and flushes/resyncs `SoftTlb` + `on_priv_change` + `on_flush_vaddr_cache` + `exec_budget = 0`.
  - `ExecuteX86Retf`: add `CR0.PE == 0` real-mode far return (`CS.base = new_cs_sel << 4`, `pc = CS.base + new_rip`) and non-64 `CS.base`/`SS.base`/stack-width handling in Protected/Compat Mode. (Note: non-64 `IRET` remains `#UD` as `trampoline_64.S` never executes 16/32-bit `IRET`.)
- **`LMSW` (`0x0F 0x01 /6`) & `SMSW` (`0x0F 0x01 /4`) — Both Register & Memory Forms:**
  - In `GRP7`, decode `/4` (`SMSW`) and `/6` (`LMSW`) in **BOTH** `!out.is_mem` (register, e.g. Linux's `lmsw %ax` = `0F 01 F0`) AND `out.is_mem` (memory `m16`) branches.
  - `LMSW` loads `CR0[3:0]` without ever clearing `CR0.PE` (`new_cr0 = (old_cr0 & ~0x0EULL) | (val & 0x0FULL) | (old_cr0 & kX86Cr0Pe)`), enforces `CPL == 0` (`#GP(0)`), sets `kSpecFlagsChanged`, and terminates the TB.
  - `SMSW` reads `CR0[15:0]` (for memory destination always writes 16-bit `m16`; for register destination writes `op_size`-wide low bits of `CR0`).
- **`LGDT`/`LIDT`/`SGDT`/`SIDT` 16-bit vs 32-bit vs 64-bit:**
  - In `GRP7` (`0x0F 0x01 /0..3`), set `out.op_size = (mode == X86ExecMode::LONG_64) ? 8U : ComputeOpSize(OpSizeRule::FULL, mode, out.prefixes)` (i.e. `OpSizeRule::FORCE_64_LONG` semantics — NEVER bare `OpSizeRule::FULL`, which would wrongly return `4U` in `LONG_64` without `REX.W`!).
  - Pass `op_size` (`2`, `4`, or `8`) uniformly in `PackX86DescTableArg` for BOTH `HelperX86LgdtLidt` AND `HelperX86SgdtSidt`: `op_size == 2` masks `base32 &= 0x00FF'FFFFULL` (`lgdtw`/`sgdt`), `op_size == 4` preserves full 32-bit base (`0x66 lgdtl` in `REAL_16` or `lgdtl` in `PROT_32`), and `op_size == 8` reads/writes 10 bytes (`LONG_64`).
- **Non-64 Stack, String & I/O Operations:**
  - `HelperX86ReadSegBase(cpu, seg_idx, ...)`: returns `env->sysregs->Seg(seg).base`.
  - `X86TransCtx::ComputeEa` / `ComputeMoffsEa`: when `spec.mode != LONG_64`, add `EmitReadSegBase(effective_seg)` after 16/32-bit masking (`apply_seg_base == true`).
  - `PUSH`/`POP`/`CALL`/`RET`/`LEAVE`/`PUSHF`/`POPF`/`PUSH_SEG`/`POP_SEG`: when `spec.mode != LONG_64`, use stack pointer width `spec.mode == PROT_32 ? 4U : 2U` (preserving upper bits on 16-bit `SP` updates), and add `EmitReadSegBase(SS)` to the stack linear address.
  - `HelperX86RepString` & `TranslateInsOuts`: pack `seg_override` into `PackX86RepStringArg` bits `[35:32]`, handle `addr_size == 2U` (`CX`/`SI`/`DI`, preserving bits `[63:16]` on register updates!), and add effective source segment base (`DS.base` or override) / `ES.base` when `mode != LONG_64`.
- **`ApplySysRegChanges` (`x86_runtime_helpers.cpp`):**
  - When `(change_flags & x86_sysreg_change::kTlbBankSwitch) != 0U` and `env->on_priv_change` is set, invoke `env->on_priv_change(((env->sysregs->Cr0() & kX86Cr0Pg) == 0ULL) ? kPrivBankMachine : ((env->sysregs->Cpl() == 3U) ? kPrivBankUser : kPrivBankSupervisor))` (matching `X86Cpu::ActivePrivBank` for both `PG 0→1` and `PG 1→0`).

- [ ] **Step 1:** Implement `ResetToRealMode` linear-PC fix, `pcrel` `LONG_64` gating, `ExecuteX86FarJumpCall`, real-mode/non-64 `ExecuteX86Retf`, `HelperX86ReadSegBase`, `HelperX86FarJumpCall`, `HelperX86Lmsw`, `LGDT`/`LIDT`/`SGDT`/`SIDT` `op_size` handling, `HelperX86RepString` `addr16` + `seg_override` + segment bases, and `ApplySysRegChanges` 3-bank `on_priv_change`.
- [ ] **Step 2:** Update `x86_decoder.{hpp,cpp}`, `x86_translator_internal.hpp`, `trans_x86_alu.cpp`, `trans_x86_ctrl.cpp`, and `trans_x86_sys.cpp` for `0xEA`, `0x9A`, `0xFF /3,/5`, `WBINVD`, `INVD`, register+memory `LMSW`/`SMSW`, non-64 segment bases, and non-64 stack/branch/I/O widths.
- [ ] **Step 3:** Add unit tests in `tests/unit/test_x86_frontend.cpp` (decoding & lowering `0xEA`/`0x9A`/`0xFF /3,/5`/`WBINVD`/`INVD`/register+memory `LMSW`+`SMSW`/16-bit ModR/M+seg base/`lgdtw` vs `0x66 lgdtl` vs 64-bit `lgdt` without `REX.W`/16-bit `REP MOVSB`) and `tests/unit/test_x86_baremetal.cpp` (full 16-bit Real Mode at `0x9000:0000` starting with `cli; wbinvd; mov %cs, %ax; mov %ax, %ds; ...; lmsw %ax` → `66 EA` `ljmpl` 32-bit Protected Mode → `CR4.PAE`/`CR3`/`EFER.LME`/`CR0.PG` → `FF /5` `ljmpl *m16:32` 64-bit Long Mode trampoline execution under BOTH `ir-interp` and `jit`, plus verifying `LONG_64` IR is unaffected).
- [ ] **Step 4:** Build & verify:
  - `cmake --build --preset default --parallel`
  - `ctest --preset default -R "X86" --output-on-failure`
  - `clang-format --dry-run --Werror` & `python3 scripts/check_include_dag.py --verbose`
- [ ] **Step 5:** Commit on `main`:
  - `feat(x86_64): add 16/32-bit trampoline mode-switch subset (far jmp/call, LMSW, segment bases)`

---

### Task 2: SMP `INIT-SIPI-SIPI` Lifecycle, APIC SMP Hardening & `X86Q35Board` Multi-CPU Wiring

**Files:**
- Modify: `src/hw/intc/x86_apic.hpp`, `src/hw/intc/x86_apic.cpp`
- Modify: `src/machine/arch/x86_64/x86_cpu.hpp`, `src/machine/arch/x86_64/x86_cpu.cpp`
- Modify: `src/machine/smp_coordinator.cpp` (`HandleWfiIdle` `has_enabled_wake` checks `ctx.arch->IsPoweredOff()`)
- Modify: `src/machine/boards/x86_q35/x86_q35_board.hpp`, `src/machine/boards/x86_q35/x86_q35_board.cpp`
- Modify: `tests/unit/test_x86_hw.cpp`, `tests/unit/test_x86_q35.cpp`

**Key Technical Details:**
- **`X86ApicController` (`src/hw/intc/x86_apic.{hpp,cpp}`):**
  - Add `SetInitCallback(std::function<void(uint32_t target_cpu)>)` alongside `SetSipiCallback`, snapshotted under `mu_` and dispatched strictly outside `mu_` in `DispatchEvents`.
  - **Callback ordering in `DispatchEvents()`:** Invoke `on_init_cb_` / `on_sipi_cb_` strictly **BEFORE** `wake_cb()` so `X86Cpu::power_state_` is already updated when `SmpCoordinator::NotifyWakeAll()` wakes sleeping vCPUs (preventing missed/spurious wakeups).
  - In `DeliverMessageLocked` for `kDeliveryModeSipi`: set **both** `events.sipi = true` and `events.wake = true` so `wake_cb()` wakes the AP out of `WaitWhilePoweredOff` immediately.
  - In `DeliverMessageLocked` for `kDeliveryModeInit`: record `events.init = true` and `events.wake = true` so a `HLT`ing live AP wakes and observes the `INIT` power-off transition cleanly.
  - Harden `MatchDestinationLocked` for cluster logical broadcast (`0xFF`, matching Intel xAPIC spec) and `WriteMsi` for Redirection Hint (`RH = (addr >> 3) & 1`, selecting a single lowest-TPR enabled target when `delivery_mode == LowestPrio` or `RH == 1`).
- **`X86Cpu` (`src/machine/arch/x86_64/x86_cpu.{hpp,cpp}`) & `SmpCoordinator` (`src/machine/smp_coordinator.cpp`):**
  - Add atomic `void RequestInit() noexcept` (never touches non-atomic `CpuState` fields, zero TSan race):
    - If `kPowerOff`: idempotent no-op (cold SMP boot fast path).
    - If `kPowerRunning` or `kPowerSipiPending | vec`: atomically transition to `kPowerInitPending` (for which `IsPoweredOff()` returns `true` so `Machine::RunCpuLoop` enters the powered-off path cleanly on the owning AP thread!).
  - Update `X86Cpu::RequestSipi(uint8_t vector)` to use a CAS loop accepting **BOTH** `kPowerOff` and `kPowerInitPending` (so a `SIPI` arriving right after `INIT` before the AP finishes its bounded `RunSlice` is never dropped!).
  - Update `X86Cpu::ConsumePendingPowerOn(CpuContext& ctx)` (or `IsPoweredOff()` + `WaitWhilePoweredOff` transition): when `kPowerInitPending` is observed on the owning AP thread, reset `ResetToRealMode(ctx.cpu, 0)`, clear `hlt_requested`/`sti_shadow_active`/`triple_faulted_`, and transition `kPowerInitPending -> kPowerOff`; when `kPowerSipiPending | vector` is observed, consume to `kPowerRunning` and call `ResetToRealMode(ctx.cpu, static_cast<uint16_t>(vector) << 8)` (setting `ctx.cpu.pc = static_cast<uint64_t>(vector) << 12`).
  - In `SmpCoordinator::HandleWfiIdle()` (`src/machine/smp_coordinator.cpp`): include `ctx.arch->IsPoweredOff()` in `has_enabled_wake()` so an AP parked in `HLT` that receives an `INIT` IPI exits `HandleWfiIdle` immediately instead of re-sleeping or triggering a false whole-VM `RequestStop(0)` (and `ClearWfiRequested()` / `IsPoweredOff()` enters `WaitWhilePoweredOff` cleanly at the top of `RunCpuLoop`).
- **`X86Q35Board` (`src/machine/boards/x86_q35/x86_q35_board.{hpp,cpp}`):**
  - Add `std::array<std::atomic<X86Cpu*>, kMaxCpus> cpus_{}` populated in `CreateArchCpu(cpu_id, ...)`. Keep `cpus_` populated across `ResetDevices()` (warm reboot reuses existing `X86Cpu` instances) and clear `apic_` callbacks + `cpus_` strictly in `~X86Q35Board()`.
  - In `X86Q35Board::Create` (note `PlatformBoardConfig::on_irq_wake` is `std::function<void()>`, zero arguments!):
    - Wire `apic_.SetSipiCallback([board_ptr](uint32_t target_cpu, uint8_t vector) { ... target->RequestSipi(vector); })` (with `DispatchEvents` invoking `wake_cb()` right after `on_sipi_cb_`).
    - Wire `apic_.SetInitCallback([board_ptr](uint32_t target_cpu) { ... target->RequestInit(); })` (with `DispatchEvents` invoking `wake_cb()` right after `on_init_cb_`).

- [ ] **Step 1:** Update `X86ApicController` (`SetInitCallback`, `DispatchEvents` callback ordering before `wake_cb()`, `SIPI`/`INIT` `events.wake = true`, cluster broadcast `0xFF`, `WriteMsi` `RH`/Lowest-Priority handling), `X86Cpu::RequestInit()`/`RequestSipi` CAS loop, and `SmpCoordinator::HandleWfiIdle()` `IsPoweredOff()` wake predicate.
- [ ] **Step 2:** Wire `X86Q35Board` atomic CPU registry + `SetSipiCallback` + `SetInitCallback` (with safe destructor cleanup and warm-reboot persistence).
- [ ] **Step 3:** Expand `tests/unit/test_x86_hw.cpp` (INIT/SIPI callbacks + wake, cluster broadcast `0xFF`, MSI-X multi-CPU affinity/RH routing) and `tests/unit/test_x86_q35.cpp` (`X86Q35SmpMachineTest`):
  - Full `--smp 4` `Machine` test (BOTH `ir-interp` and `jit`) where BSP writes a real 16→32→64 trampoline at physical `0x8000`, sends `INIT` assert + `INIT` de-assert + `SIPI(0x08)` + duplicate `SIPI(0x08)` to APs `1..3`, waits for all 4 CPUs to reach 64-bit Long Mode, runs cross-CPU `LOCK XADD` atomic contention across all 4 threads, delivers Fixed IPIs waking `HLT`ing APs, and tests SMP `0x0CF9` warm reboot + S5 poweroff!
- [ ] **Step 4:** Build & verify:
  - `cmake --build --preset default --parallel`
  - `ctest --preset default -R "X86Apic|X86Hw|X86Q35|X86BareMetal" --output-on-failure`
  - `clang-format --dry-run --Werror` & `python3 scripts/check_include_dag.py --verbose`
- [ ] **Step 5:** Commit on `main`:
  - `feat(machine): wire x86_64 SMP INIT-SIPI-SIPI bring-up and multi-CPU Q35 tests`

---

### Task 3: Full VirtIO 1.2 PCIe + MSI-X Integration Tests & Q35 Hardening

**Files:**
- Modify (only if audit uncovers a gap): `src/machine/boards/x86_q35/x86_q35_board.cpp`, `src/hw/intc/x86_apic.cpp`, `src/hw/pci/pci_host.cpp`
- Modify: `tests/unit/test_x86_q35.cpp`

**Key Technical Details:**
- Verify end-to-end PCIe enumeration & 64-bit BAR programming across all 8 VirtIO 1.2 devices attached to `X86Q35Board`:
  - `virtio-blk` (`--drive`), `virtio-rng`, `virtio-console`, `virtio-net` (`--net user`), `virtio-fs` (`--share` + 64-bit BAR4 prefetchable DAX window), `virtio-gpu` (`--vnc`), `virtio-input` (kbd + tablet), `virtio-snd` (`--audio null`).
- Add `X86Q35MachineTest.VirtioPcieMsixDaxAndMultiCpuAffinity` in `tests/unit/test_x86_q35.cpp` (running under BOTH `ir-interp` and `jit` with `--smp 2`):
  - Attaches a temp raw disk (`drive_path`), a temp shared directory (`virtio_fs_shares` with `virtio_fs_dax_mb = 4`), `virtio-net` (`null`/user or verify PCIe presence), `virtio-snd` (`null`), `virtio-gpu`/`virtio-input` (if headless testable), plus default `virtio-rng` & `virtio-console`.
  - Guest probes ECAM (`0xB000'0000`) across Bus 0 slots `0..15`, verifies PCIe Vendor `0x1AF4` + modern Device IDs (`0x1041`..`0x105A`), programs BAR0/BAR2/BAR4 into MMIO64 (`>= 0x1'0000'0000`), enables Memory + Bus Master + MSI-X, programs MSI-X table entry 0 to deliver vector `0x50` to **CPU 0** (`0xFEE0'0000`) and verifies VirtIO-blk sector 0 read completes via MSI-X IRQ, then retargets MSI-X to **CPU 1** (`0xFEE0'1000`) and verifies VirtIO-rng completes on CPU 1 via MSI-X!
  - Verifies VirtIO-fs BAR4 64-bit prefetchable DAX window reports exact configured size (`4 MiB`) and sits inside `PCI0._CRS` MMIO64.

- [ ] **Step 1:** Audit `VirtioBoardHost` + `X86Q35Board` + `X86ApicController::WriteMsi` for all 8 VirtIO 1.2 PCIe devices (including BAR4 DAX placement and multi-CPU MSI-X delivery).
- [ ] **Step 2:** Implement `X86Q35MachineTest.VirtioPcieMsixDaxAndMultiCpuAffinity` in `tests/unit/test_x86_q35.cpp`.
- [ ] **Step 3:** Build & verify:
  - `cmake --build --preset default --parallel`
  - `ctest --preset default -R "X86Q35" --output-on-failure`
  - `clang-format --dry-run --Werror` & `python3 scripts/check_include_dag.py --verbose`
- [ ] **Step 4:** Commit on `main`:
  - `test(machine): add x86_64 Q35 VirtIO 1.2 PCIe, BAR4 DAX, and SMP MSI-X tests`

---

### Task 4: Extensible `scripts/linux.py` & `scripts/linux_tools/` Support for `--arch x86_64`

**Files:**
- Modify: `scripts/linux.py`
- Modify: `scripts/linux_tools/env.py` (introduce declarative `ARCH_PROFILES` table + `DEFAULT_X86_64_CMDLINE`, `default_linux_dir`, `build_prism_cmd`, `build_qemu_cmd`)
- Modify: `scripts/linux_tools/fetch.py` (`--arch x86_64`, reject `--sifive` on non-`riscv64`, Alpine `x86_64` `vmlinuz-lts` + modules + `--rootfs` + `--desktop`)
- Modify: `scripts/linux_tools/modules.py` (ensure `x86_64` VirtIO/HID/sound/ext4 modules such as `hid`, `hid-generic`, `crc32c-intel` are included cleanly when present as `.ko*`)
- Modify: `scripts/linux_tools/images.py` (use `ARCH_PROFILES` for `qemu_bin`, `base_cmdline`, `default_machine` instead of binary `aarch64`/`riscv64` ternaries)
- Modify: `scripts/linux_tools/run.py` (`--arch x86_64`, `--machine q35`, auto per-arch default machine when `--machine` is omitted, validate arch/machine/AIA compatibility)
- Modify: `scripts/linux_tools/bench.py` (`--arch x86_64`, `qemu-system-x86_64 -M q35`)
- Modify: `tests/scripts/test_linux_tools.py`

**Key Technical Details:**
- **`ARCH_PROFILES` in `scripts/linux_tools/env.py`:**
  - Centralizes per-arch metadata for `"riscv64"`, `"aarch64"`, and `"x86_64"`:
    - `default_machine`: `"virt"` / `"virt"` / `"q35"`
    - `supported_machines`: `("virt", "sifive_u")` / `("virt",)` / `("q35",)`
    - `default_cmdline`: `DEFAULT_CMDLINE` / `DEFAULT_ARM64_CMDLINE` / `DEFAULT_X86_64_CMDLINE` (`"console=ttyS0 earlycon=uart,io,0x3f8"`)
    - `env_dir_var`: `"LINUX_WORKLOAD_DIR"` / `"LINUX_ARM64_WORKLOAD_DIR"` / `"LINUX_X86_64_WORKLOAD_DIR"`
    - `default_dir_name`: `"linux"` / `"linux-arm64"` / `"linux-x86_64"`
    - `qemu_bin`: `"qemu-system-riscv64"` / `"qemu-system-aarch64"` / `"qemu-system-x86_64"`
    - `needs_bios`: `True` / `False` / `False`
- **`build_qemu_cmd` for `x86_64`:**
  - Uses `qemu-system-x86_64 -machine q35 -cpu qemu64` (or `-cpu max` when host accel enabled) with `-m`, `-smp`, `-kernel`, `-initrd`, `-append`, `-nographic`, `-no-reboot`, PCIe `virtio-blk-pci`, `virtio-net-pci`, `virtio-rng-pci`.
- **`run.py` Machine Defaulting:**
  - Change `--machine` default from hardcoded `"virt"` to `None`, resolving to `ARCH_PROFILES[args.arch].default_machine` after parsing (preserving 100% backward compatibility for `riscv64` and `aarch64` while letting `./scripts/linux.py run --arch x86_64` default naturally to `q35`!).
- **Unit Tests (`tests/scripts/test_linux_tools.py`):**
  - Cover `x86_64` `default_linux_dir`, `build_prism_cmd`, `build_qemu_cmd`, `run` CLI default machine (`q35`), rejecting `--arch x86_64 --machine virt` / `--aia` / `--sifive`, and `fetch`/`bench` `--arch x86_64` parsing.

- [ ] **Step 1:** Refactor `scripts/linux_tools/env.py` with `ARCH_PROFILES` and update `fetch.py`, `modules.py`, `images.py`, `run.py`, `bench.py`, and `scripts/linux.py` for `--arch x86_64`.
- [ ] **Step 2:** Expand `tests/scripts/test_linux_tools.py` with `x86_64` `q35` unit tests.
- [ ] **Step 3:** Verify:
  - `python3 -m unittest discover -s tests/scripts -v` (all pass, zero regressions on `riscv64`/`aarch64`).
- [ ] **Step 4:** Commit on `main`:
  - `feat(scripts): add x86_64 Q35 support to linux.py fetch, run, desktop, and bench workflows`

---

### Task 5: Live Upstream Alpine Linux 6.12 SMP (`--smp 4`), All 8 VirtIO Devices & X11/JWM Desktop Verification

**Files:**
- Any targeted bug fixes + regression unit tests uncovered while running unmodified upstream Alpine Linux 6.12 LTS `x86_64` across `--smp 4`, all 8 VirtIO 1.2 PCIe devices, and X11/JWM desktop (each fix committed separately as a clean semantic `fix(...)` commit with unit tests).

**Live Verification Matrix (staged in temporary scratch/tmp directory — never commit binary images to git):**
- [ ] **Step 1: Fetch Alpine `x86_64` workload (`initramfs`, `rootfs.ext4`, `desktop.ext4`) via `./scripts/linux.py fetch --arch x86_64 --rootfs --desktop` (into a temporary/ignored workload dir).**
- [ ] **Step 2: Verify live `--smp 4` SMP boot on `./build/prism --arch x86_64 -M q35 --smp 4 --exec jit`:**
  - Confirm all 4 CPUs come online via unmodified Linux `trampoline_64.S` + `INIT-SIPI-SIPI` (`nproc == 4`, `smp: Brought up 1 node, 4 CPUs`).
  - Confirm `/proc/interrupts` shows healthy `LOC`, `RES`, `CAL`, `TLB` IPIs across `CPU0..CPU3` and zero fatal `dmesg` errors (`unchecked MSR`, `ACPI Error`, `Call Trace`, `BUG`, `Oops`, `lockup`).
  - Run multi-core parallel workload across 4 CPUs, verify SMP `reboot -f` (`0x0CF9` warm reboot brings all 4 CPUs back online a second time), and clean ACPI S5 `poweroff -f`.
- [ ] **Step 3: Verify all 8 VirtIO 1.2 PCIe devices + MSI-X under `--smp 4`:**
  - Boot with `--drive rootfs.ext4 --net user --share <tmp>:hostshare --virtio-fs-dax-mb 64 --vnc 0 --audio null`:
  - Verify `virtio_blk` mounts rootfs ext4, `virtiofs` mounts `hostshare` and reads/writes files with DAX, `virtio_net` brings `eth0` up with user-mode networking, `virtio_rng` (`/dev/hwrng`), `virtio_console` (`hvc0`), `virtio_gpu` (`/dev/dri/card0` / fb), `virtio_input` (`/dev/input/event*`), and `virtio_snd` (`aplay -l`), with MSI-X interrupts visible in `/proc/interrupts`.
- [ ] **Step 4: Verify Alpine X11/JWM Desktop on `--arch x86_64 -M q35 --smp 4 --vnc 0`:**
  - Boot `desktop.ext4`, confirm `Xorg` + `jwm` launch cleanly on `virtio_gpu`, verify VNC RFB handshake + non-blank framebuffer readback (via a lightweight Python RFB probe in scratch), and shut down cleanly via S5 `poweroff`.
- [ ] **Step 5:** Commit any real-world SMP/trampoline/VirtIO/X11 fixes individually with regression unit tests.

---

### Task 6: Full Phase 4 Quality Gate & Whole-Branch Independent Review

- [ ] **Step 1: Full build & test verification:**
  - `cmake --build --preset default --parallel` (0 warnings)
  - `ctest --preset default --output-on-failure -j 8` (100% pass; 6 Linux KVM tests skipped on macOS)
  - `python3 scripts/check_include_dag.py --verbose` (0 violations)
  - `python3 -m unittest discover -s tests/scripts` (all pass)
  - `clang-format --dry-run --Werror` on all new/modified `.hpp`/`.cpp` files (0 diffs)
  - Verify `git status --short` is clean (zero untracked binary images or temp artifacts).
- [ ] **Step 2: Whole-branch independent code & spec review** covering all Phase 4 commits, Review Focus #1–#5, lock hierarchy, and `Ready to merge: Yes` gate.

---

## Success Criteria (Phase 4 Exit Gate)

1. Unmodified upstream Alpine Linux 6.12 LTS `x86_64` boots cleanly on `./build/prism --arch x86_64 -M q35 --smp 4 --exec jit` via real `trampoline_64.S` `INIT-SIPI-SIPI`, passes multi-core stress, SMP warm reboot (`0x0CF9`), and S5 `poweroff` with zero kernel/ACPI/MSR errors.
2. All 8 VirtIO 1.2 PCIe devices (`blk`, `rng`, `console`, `net`, `fs`+DAX, `gpu`/VNC, `input`, `snd`) probe with MSI-X interrupts and operate cleanly under `--smp 4`, including live Alpine X11/JWM desktop over VNC.
3. `./scripts/linux.py {fetch,run,bench} --arch x86_64` works as a first-class peer of `riscv64` and `aarch64` with full `tests/scripts` coverage.
4. Full `ctest`, `check_include_dag.py`, `tests/scripts`, and `clang-format` pass with zero regressions and `Ready to merge: Yes` from independent whole-branch review.
