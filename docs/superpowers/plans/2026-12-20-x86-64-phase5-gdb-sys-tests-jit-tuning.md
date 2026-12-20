# x86_64 Phase 5: GDB `i386:x86-64` Target XML, Pytest System Suite & Long-Term JIT Architecture Plan

> **For agentic workers:** Follow `superpowers:subagent-driven-development` task-by-task directly on `main` (per user instruction: no feature branch), using grouped semantic Conventional Commits (never `phase5:` prefixes) and strict `prism` C++20 code style (`.clang-format`, `// ===...===` module banners, logical blank lines, detailed invariant & lock-ordering comments). Do NOT push unless explicitly requested.

**Goal:** Elevate `x86_64` (`-M q35`) to full Tier-1 parity with `riscv64` and `aarch64` across three long-term architectural pillars:
1. **Standards-compliant `i386:x86-64` GDB Remote Debugging** (`target.xml` + `64bit-core.xml` + `64bit-sse.xml` + `64bit-segments.xml` + `x86_64-sysregs.xml`, canonical GNU GDB register layout, atomic cross-page `X86Mmu::DebugWrite`, SMP `vCont` / breakpoints / watchpoints / `Ctrl-C`, verified against real `gdb` and C++ machine tests).
2. **Long-Term `x86_64` JIT Compiler & Runtime Performance Architecture** (arch-neutral `IrInst` slow-path memory flags eliminating inline `EmitSsCanonicalCheck`, minimal lazy-CC flushes + `PRESERVES_GPR` pure flag helpers, intra-TB backward 6-bit flag-liveness analysis + extended `TryFuseCond` fusion, page-chunked bulk DRAM `REP MOVS`/`REP STOS`, and cross-arch `tlb_misses` telemetry — benchmarked before & after against `qemu-system-x86_64 -accel tcg`).
3. **Pytest System Test Suite (`tests/system/`) & Tier-1 Multi-Arch Documentation/CLI Parity** (`test_x86_64_linux_boot.py`, `x86_64` real-GDB tests in `test_gdb_stub.py`, `conftest.py` cleanup, `src/main.cpp` help polish, and full `README.md` / `docs/` parity).

**Master Spec:** [docs/superpowers/specs/2026-12-20-x86-64-support-design.md](../../specs/2026-12-20-x86-64-support-design.md)

---

## 1. Architectural Diagnosis & Long-Term Design Decisions

### 1.1 GDB Stub (`i386:x86-64`) Layering & Canonical Register Contract
- **Strict Include DAG Compliance (`scripts/check_include_dag.py`):**
  - `debug/` (`gdb_stub.*`, `gdb_rsp.*`, `gdb_target.hpp`) remains 100% architecture-neutral (`debug -> core` only; never include `core/arch/x86_64/*` or `machine/*`).
  - Extract all x86_64 Target XML generation and register serialization into dedicated `src/machine/arch/x86_64/x86_gdb.{hpp,cpp}` (`X86Cpu` delegates `BuildGdbTargetXmlMap`, `GdbCoreRegCount`, `GdbCoreRegByteSize`, `GdbPcRegNum`, `ReadGdbReg`, `WriteGdbReg`; remove the Phase 1 placeholder constants/comments in `x86_cpu.hpp:19-20,52-55`).
- **Fix Canonical GNU GDB `i386:x86-64` Register Order & Full Annexes:**
  - The Phase 1 stub in `x86_cpu.cpp:605-629` emitted ModR/M order (`rax, rcx, rdx, rbx, rsp, rbp, rsi, rdi`), which disagrees with GNU GDB's canonical `i386:x86-64` numbering (`0=rax, 1=rbx, 2=rcx, 3=rdx, 4=rsi, 5=rdi, 6=rbp, 7=rsp, 8..15=r8..r15`).
  - Replace with a declarative register map in `x86_gdb.cpp` matching GNU GDB `maint print registers` (`set architecture i386:x86-64`) and QEMU `gdbstub` byte-for-byte:
    - `target.xml` (`<architecture>i386:x86-64</architecture>`) including 4 annexes:
      1. `64bit-core.xml` (`org.gnu.gdb.i386.core`):
         - `0..15`: `rax, rbx, rcx, rdx, rsi, rdi, rbp, rsp, r8..r15` (`64`-bit; `rbp`/`rsp` typed `data_ptr`)
         - `16`: `rip` (`64`-bit `code_ptr`, `PcRegNum() == 16U`)
         - `17`: `eflags` (`32`-bit `i386_eflags` bitfield type)
         - `18..23`: `cs, ss, ds, es, fs, gs` (`32`-bit selector values)
         - `24..31`: `st0..st7` (`80`-bit `i387_ext`, mapped through `X86FpuState` TOP rotation: physical slot `(fpu.Top() + i) & 7`, `10` bytes little-endian from `softfp::Float80`: `[0..7] = mant`, `[8..9] = sign_exp`)
         - `32..39`: `fctrl` (`fpu.fcw`), `fstat` (`fpu.fsw`), `ftag` (`fpu.FullTagWord()` / `SetFullTagWord()`), `fiseg` (`fpu.fcs`), `fioff` (low 32 bits of `fpu.fip`), `foseg` (`fpu.fds`), `fooff` (low 32 bits of `fpu.fdp`), `fop` (`fpu.fop`) — each serialized as 32-bit little-endian per GNU GDB `64bit-core.xml`
      2. `64bit-sse.xml` (`org.gnu.gdb.i386.sse`):
         - `40..55`: `xmm0..xmm15` (`128`-bit `vec128` union matching GNU GDB standard)
         - `56`: `mxcsr` (`32`-bit `i386_mxcsr` bitfield type)
      3. `64bit-segments.xml` (`org.gnu.gdb.i386.segments`):
         - `57`: `fs_base` (`64`-bit `int`, backed by `X86FsBase(ctx.cpu)`)
         - `58`: `gs_base` (`64`-bit `int`, backed by `X86GsBase(ctx.cpu)`)
      4. `x86_64-sysregs.xml` (`org.prism.x86_64.sysregs`, mirroring `aarch64-sysregs.xml`):
         - `59..70`: `kernel_gs_base, cr0, cr2, cr3, cr4, cr8, efer, star, lstar, sfmask, apic_base, tsc` (`64`-bit, `group="system"`).
  - **`g`/`G` Packet Layout (`CoreRegCount() == 57U`):**
    - Exposes registers `0..56` (`536` bytes = `1072` hex chars, comfortably inside `PacketSize=4096`), matching QEMU `qemu-system-x86_64 -s` so GDB performs zero fallback `p` roundtrips for `info registers` / `info float` / `info all-registers`, while `G` retains `GdbStub`'s atomic snapshot/rollback.
    - Registers `57..70` (`fs_base`, `gs_base`, and `x86_64-sysregs.xml`) are served via `p`/`P`.
  - **Architectural Side-Effect Consistency on `WriteGdbReg`:**
    - `eflags`: preserves reserved bit 1 (`kX86RflagsReserved1`), resets `kCcOp = EFLAGS`, calls `mmu_.SyncActiveTlb(ctx.cpu, sysregs_)`.
    - `mxcsr`: masks with `kX86MxcsrValidMask` (`0xFFFFU`, NOT `kX86MxcsrMaskAll`) and updates `X86Mxcsr(ctx.cpu)`.
    - `fs_base` / `gs_base`: updates `X86FsBase(ctx.cpu)` / `X86GsBase(ctx.cpu)` directly (note `X86SysRegBank` does not duplicate `fs_base`/`gs_base`).
    - `kernel_gs_base`, `efer`, `star`, `lstar`, `sfmask`, `apic_base`: route writes through `sysregs_.WriteMsr(ctx.cpu, msr, val)` (ensuring `EFER` enforces `LME`-while-`PG=1` rejection and `LMA` read-only semantics).
    - `cr0` / `cr3` / `cr4` / `efer`: validate and apply via `X86SysRegBank`, call `mmu_.FlushAllTlb()`, `mmu_.SyncActiveTlb(ctx.cpu, sysregs_)`, and if `ctx.engine != nullptr`, flush both `FlushVaddr(ctx)` and `FlushSpecVaddr` / `SyncPriv` (mirroring `ApplySysRegChanges` so `CR0.EM/TS/PG`, `CR4.OSFXSR/FSGSBASE/SMEP/SMAP`, `EFER.LME`, and privilege bank stay 100% synchronized).
    - `cr8`: updates `LAPIC TPR` (`(val & 0xFU) << 4`) via `sysregs_.ApicTarget()` when present.
    - `cs..gs`: updates selector without desynchronizing `cpu.pc` or `cpl_` (in `LONG_64`, preserves flat descriptor cache and keeps `cs` RPL consistent with `sysregs_.Cpl()`; in `REAL_16`, updates non-`CS` base `sel << 4`, and for `CS` updates `cs.base = sel << 4` while preserving logical `IP = cpu.pc - old_cs_base` so `cpu.pc = new_cs_base + ip`).
    - `tsc`: read-only (`return false` on write to preserve SMP monotonic wall-clock TSC, matching `cntvct_el0` on `aarch64`).
- **Atomic `X86Mmu::DebugWrite()` (`src/core/arch/x86_64/x86_mmu.cpp`):**
  - Fix the cross-page partial-mutation bug: pre-walk and validate ALL touched pages into a small descriptor vector `(pa, src_offset, chunk_len, is_lapic)` BEFORE writing any byte.
  - Validate non-LAPIC physical chunks via `bus_.DramHostPtr(pa, chunk) != nullptr` (fast path) or byte-wise `bus_.IsPhysMapped(pa + i, 1U)` (for MMIO chunks), guaranteeing no partial page mutation when a subsequent page fails translation or mapping validation; only after all chunks validate, commit bytes and call `NotifyCodePageWrite(pa)` once per committed page.
- **Explicit Scope Boundary (Non-Goal):**
  - Full **host GDB** debugging (`Z0..Z4`, `s`, `vCont`, `Ctrl-C`, SMP, Target XML) is delivered in Phase 5. Guest-internal hardware debug exceptions (`#DB` from `DR0..DR7` / `RFLAGS.TF`) are explicitly out of scope (matching `aarch64`, which supports full host GDB without guest `MDSCR_EL1` `#DB` traps).

---

### 1.2 Long-Term `x86_64` JIT Performance Architecture

Live profiling & codebase audit revealed **four high-leverage architectural inefficiencies** (and confirmed that `tlb_hits=0` / `indirect_cache_hits=0` under plain `--stats` are normal `--inline-stats`-gated instrumentation across all 3 architectures, while `tlb_misses=0` was simply missing telemetry in `x86_64` and `aarch64`):

#### Optimization 1 (P0): Arch-Neutral Slow-Path `mem_flags` & Elimination of Inline `EmitSsCanonicalCheck`
- **Problem:** `X86TransCtx::EmitLoadMem` / `EmitStoreMem` currently emits an inline 10–14 instruction canonical + range check (`EmitSsCanonicalCheck`) plus a conditional branch and out-of-line `#SS(0)` trap stub on **every** `PUSH`, `POP`, `CALL`, `RET`, `LEAVE`, `[RSP+disp]`, and `[RBP+disp]`. This inflates TB machine code size (triggering `3` full 64 MiB shared `CodeCache` flushes in a 22s Alpine boot) and slows every stack access.
- **Verified Invariant Proof (Paged & Unpaged):**
  1. Every valid `SoftTlb` tag installed by `X86Mmu::TranslateDataPage` (`x86_mmu.cpp:422-449`) is canonical 48-bit and 4 KiB-aligned (`(tag & 0xFFF) == 0`; in unpaged `CR0.PG == 0`, `vaddr < (1ULL << 40)` is also strictly canonical).
  2. In both host backends (`arm64_stubs.cpp:319-323` and `x86_64_stubs.cpp:267-272`), `EmitSoftTlbFastPath` rejects any access with `size > 1 && (vaddr & 0xFFF) > (4096 - size)` to `slow_label` BEFORE probing `SoftTlb`.
  3. Because the non-canonical hole (`0x0000'8000'0000'0000 .. 0xFFFF'7FFF'FFFF'FFFF`) and 64-bit wraparound (`0xFFFF'FFFF'FFFF'FFFF -> 0`) are strictly page-aligned, **no non-canonical or hole-crossing access can ever hit `SoftTlb`**.
  4. Therefore, every faulting `SS`-segment access is mathematically guaranteed to take `slow_label` → `HelperX86LoadSlow` / `HelperX86StoreSlow`.
- **Clean Arch-Neutral Design:**
  - `src/core/cpu/jit_helpers.hpp`: extend `PackMemArg(MemWidth width, uint16_t insns_so_far = 0, uint8_t mem_flags = 0)` packing `mem_flags` into bits `[31:24]` (preserving `width` in `[7:0]` and `insns_so_far` in `[23:8]`), adding `UnpackMemFlags(uint64_t packed)`.
  - `src/jit/ir/ir_builder.hpp`: add default `uint8_t mem_flags = 0U` parameter to `EmitGuestLoad`/`EmitGuestStore`, stored in `IrInst::imm` (verified unused across `ir_verifier`, `ir_optimizer`, `ir_printer`, `reg_alloc`, and both backends).
  - `src/jit/backend/arm64/arm64_stubs.cpp` & `src/jit/backend/x86_64/x86_64_stubs.cpp`: pass `static_cast<uint8_t>(inst.imm)` into `PackMemArg(...)` (**zero x86_64-specific logic** in `src/jit/ir/` or `src/jit/backend/`!).
  - `src/jit/ir/ir_interpreter.{hpp,cpp}`: add optional `guest_load_flags` / `guest_store_flags` callbacks on `IrRuntimeHooks` (falling back to existing `guest_load`/`guest_store` when unset — zero churn in `riscv64`, `aarch64`, or non-x86 tests!); bind them in `x86_cpu.cpp` (and `test_x86_frontend.cpp` where needed) so `ir-interp` and `jit` stay bit-for-bit identical on `#SS(0)`.
  - `src/jit/frontend/x86_64/x86_translator_internal.hpp`: remove `EmitSsCanonicalCheck()` from `EmitLoadMem`/`EmitStoreMem` (and update stale header comments at `:20-22`), passing `is_ss_seg ? kX86MemFlagSsSeg : 0U`.
  - `src/core/arch/x86_64/x86_runtime_helpers.{hpp,cpp}`: unpack `const bool is_ss_seg = (UnpackMemFlags(packed_arg) & kX86MemFlagSsSeg) != 0U;` inside `HelperX86LoadSlow`/`HelperX86StoreSlow`. Remove unused `load_ss_slow`/`store_ss_slow` fields from `X86HelperTable` (keep the standalone `HelperX86LoadSsSlow`/`HelperX86StoreSsSlow` free functions or update `tests/unit/test_x86_core.cpp:1226,1232` to test `PackMemArg(..., kX86MemFlagSsSeg)` directly).

#### Optimization 2 (P0/P1): Minimal Lazy-CC Flushes, `PRESERVES_GPR` Pure Flag Helpers & `tlb_misses` Telemetry
- **Exact Operand-Count-Aware `FlushLazyCc()` (verified against `src/core/arch/x86_64/x86_flags.cpp:146-202`):**
  - `LOGIC8..64`: emit **2** stores (`kCcOp`, `kCcDst`).
  - `ADD8..64`, `SUB8..64`: emit **3** stores (`kCcOp`, `kCcDst`, `kCcSrc`).
  - `INC8..64`, `DEC8..64`: emit **3** stores (`kCcOp`, `kCcDst`, `kCcSrc2`; `src` is unused by `ComputeIncDecFlags`).
  - `SHL8..64`, `SHR8..64`, `SAR8..64`, `ADC32`/`ADC64`, `SBB32`/`SBB64`: emit **all 4** stores (`kCcOp`, `kCcDst`, `kCcSrc`, `kCcSrc2` — shifts read `src2` for shift count!).
- **Pure Flag Helpers (`CallHelperEffect::PRESERVES_GPR`):**
  - Switch `helpers.compute_rflags` and `helpers.eval_cond` calls in `x86_translator_internal.hpp` from `CLOBBER_ALL` to `PRESERVES_GPR` (verified safe: neither mutates `CpuState`; `ir_optimizer.cpp:552-561` preserves `gpr_bank`/`cpu_field_bank`; `reg_alloc.cpp:117` still spills/saves caller-saved host regs).
- **Telemetry Parity (`tlb_misses`):**
  - Increment `env->stats->tlb_misses` on SoftTLB slow-path fills in `HelperX86LoadSlow`/`HelperX86StoreSlow` (`x86_runtime_helpers.cpp`) and `HelperA64LoadSlow`/`HelperA64StoreSlow`/`HelperA64LoadSpecial`/`HelperA64StoreSpecial` (`a64_runtime_helpers.cpp`), matching `riscv64`.

#### Optimization 3 (P1): Intra-TB Backward Flag-Liveness Pass & Extended `TryFuseCond`
- **Intra-TB Pre-Decode & 6-Bit Backward Flag-Liveness (`src/jit/frontend/x86_64/x86_flag_liveness.{hpp,cpp}`):**
  - Reuse a member `std::vector<X86DecodedInsn>` scratch buffer on `X86Translator` (handling runtime-configurable `max_tb_insns_` and `sti_shadow_pending` `limit + 1` cleanly with zero stack overflow or per-TB heap allocation).
  - Pre-decode mirrors the exact stop rules of `TranslateBlock` (`sti_shadow_pending` extension, `breakpoints`, `crosses_page`, `NEED_MORE_BYTES`, `TOO_LONG_GP`, `INVALID_UD`, `FetchBytes` failure, and static TB terminators).
  - **Safe `TempCount()` Early-Break Invariant:** Only allow an early `TempCount()` TB split at a full `0x3F` flag barrier (check a soft threshold `kInvalidTemp - 2048U` when `live_flags_after == 0x3F`, and disable dead-flag elision once `TempCount()` exceeds a safety margin) so an early break can NEVER exit with stale `RFLAGS`.
  - **Strict Precision Invariant (`ClassifyX86InsnFlags`):**
    - Any potentially faulting instruction — `insn.is_mem`, stack/string/FP-mem opcodes (`PUSH`/`POP`/`CALL`/`RET`/`LEAVE`/`PUSHF`/`POPF`/`MOVS`/`STOS`/`LODS`/`CMPS`/`SCAS`/`FXSAVE`/`FXRSTOR`/`LDMXCSR`/`STMXCSR`), `DIV`/`IDIV`, `lock`-prefixed ops, control-flow/system/trapping/unrecognized ops — sets `is_barrier = true` (`live = 0x3F` before it). Thus every `#PF`/`#GP`/`#SS`/`#DE`/`#UD`/`#NM` and every TB exit observes bit-exact architectural `RFLAGS`.
    - Variable `CL`-count shifts & rotates (`SHL`/`SHR`/`SAR`/`ROL`/`ROR`/`RCL`/`RCR` with `CL`) have `def_mask = 0` (count may be `0`, preserving all flags!).
    - Exact Prism-consistent `def_mask` for non-faulting reg-reg ops:
      - `ADD`/`SUB`/`CMP`/`AND`/`OR`/`XOR`/`TEST`/`NEG`/`POPCNT`/`TZCNT`/`LZCNT`: `def = kAllArith`
      - `ADC`/`SBB`: `use = kCf, def = kAllArith`
      - `INC`/`DEC`: `use = 0, def = kAllArith & ~kCf`
      - `MUL`/`IMUL`: `use = 0, def = kCf | kOf` (matches `trans_x86_alu.cpp:105-109` preserving `PF|AF|ZF|SF`)
      - `BSF`/`BSR`: `use = 0, def = kZf` (matches `trans_x86_alu.cpp:1025` preserving other flags)
      - `BT`/`BTS`/`BTR`/`BTC` (reg): `use = 0, def = kCf`
      - `MOV`/`LEA`/`MOVZX`/`MOVSX`/`XCHG`/`NOP`/`BSWAP`/`CDQ`/`CQO`: `use = 0, def = 0`
      - `CMOVcc`/`SETcc`: `use = CondFlagMask(cc), def = 0`
  - **Immediate Payoffs:**
    - When `ctx.live_flags_after == 0`: skip `SetLazyCc(...)` on straight-line ALU ops, and skip `EmitMaterializeRflags()` on `MUL`/`IMUL`/`ROL`/`ROR`/`BT*`/`BSF`/`BSR`/`POPCNT`/`TZCNT`/`LZCNT`!
    - When `(ctx.live_flags_after & kCf) == 0` on intra-TB `INC`/`DEC` (e.g. `inc rax; add rbx, rcx`): skip `EmitReadCf()` (`HelperX86EvalCond(2)`).
- **Extended `TryFuseCond` (`src/jit/frontend/x86_64/x86_translator_internal.hpp`):**
  - `INC8..64` / `DEC8..64`: `E/NE/S/NS/O/NO/L/GE/LE/G` (`L/GE/LE/G` simplify cleanly to a single signed compare on `sext(lhs)` — `INC`: `L = <s -1`, `GE = >=s -1`, `LE = <s 0`, `G = >=s 0`; `DEC`: `L = <s 1`, `GE = >=s 1`, `LE = <s 2`, `G = >=s 2`).
  - `SHL8..64` / `SHR8..64` / `SAR8..64`: `E/NE/S/NS` (safe because `trans_x86_alu.cpp:588-608` only sets lazy CC for immediate non-zero shifts).
  - `ADD8..64`: `B/AE/BE/A/O/NO/L/GE/LE/G` (using `live_cc_src = lhs` and `live_cc_src2 = rhs` already captured by `ADD`/`XADD`; `SF ^ OF` = sign bit of `dst ^ ((dst ^ lhs) & (dst ^ rhs))`).
  - `SUB8..64`: `O/NO`.
  - `LOGIC8..64`: `O` (`const 0`), `NO` (`const 1`).
- **Note on `STAC`/`CLAC`:** Keep `cpu->exec_budget = 0` in `HelperX86StacClac` so the existing host JIT `tlb_ptr` (`x21`/`r14`) debug-assertion invariant (`arm64_stubs.cpp:273-289`, `x86_64_stubs.cpp:224-240`) remains untouched and zero extra `tlb_ptr` reload overhead is added to every `CALL_HELPER` across all 3 architectures.

#### Optimization 4 (P1): Page-Chunked Bulk DRAM Fast Path in `HelperX86RepString`
- **Problem:** `HelperX86RepString` (`x86_runtime_helpers.cpp:904-1006`) executes `REP MOVS` and `REP STOS` (Linux `clear_page`, `copy_page`, `memcpy`, `memset`) element-by-element via full `X86Mmu::Load`/`Store` calls + `WriteIndexReg` updates per element.
- **Clean Encapsulated Design (`X86Mmu` + `HelperX86RepString`):**
  - Add a clean `X86Mmu::ResolveBulkDramPage(...)` method (keeping `bus_`, `NotifyCodePageWrite`, and `watchpoints_` encapsulated inside `X86Mmu`) that:
    - Returns `false` if watchpoints are active, linear range fails `CheckLinearRange`, translation faults (without side-effecting traps so scalar fallback handles fault delivery identically), or the resolved physical page is MMIO or `IsLocalApicPage`.
    - Handles both `CR0.PG == 1` (via `SoftTlb` / page walk with `update_ad = true`) and `CR0.PG == 0`.
    - Returns `{uint8_t* host_ptr, Addr paddr, size_t max_bytes_in_page}` plus a `NotifyBulkWritePage(Addr pa)` helper.
  - In `HelperX86RepString` for `X86StringOp::MOVS` and `X86StringOp::STOS` when `has_rep && !df && count >= 4`:
    - Cap `elems` by: remaining bytes in destination 4 KiB page (and source 4 KiB page for `MOVS`), `addr_size` wraparound boundary (`2`/`4`/`8` byte index space — preventing wraparound across `0xFFFF`/`0xFFFF'FFFF` or `src_base + rsi` overflow!), and a bounded yield chunk (e.g. `kMaxBulkChunkBytes = 4096U`, checking `should_yield()` once per chunk so `Ctrl-C`/IPIs remain immediate).
    - For `MOVS`:
      - If `dst_pa == src_pa`: no-op copy (avoid UB).
      - If `dst_pa < src_pa || dst_pa >= src_pa + byte_len`: use `std::memmove(dst_ptr, src_ptr, byte_len)` (handles both disjoint and backward-overlapping ranges with zero UB!).
      - If `dst_pa > src_pa && dst_pa < src_pa + byte_len` (forward overlap where byte `i` feeds byte `i + k`): fall back cleanly to the exact scalar element loop!
    - For `STOS`: `std::memset` when `width == 1`; tight typed loop for `width == 2/4/8`.
    - Call `env->mmu->NotifyBulkWritePage(dst_pa)` once per touched destination page, and update `RSI`/`RDI`/`RCX` once per chunk.
    - Fall back to the exact scalar loop for `DF == 1`, MMIO/LAPIC, watchpoints, page-straddling elements, forward overlap, or faults.

#### Why `PCID`/ASID-Tagged `SoftTlb` Is Deferred
- `SoftTlbEntry` is shared across `riscv64`, `aarch64`, and `x86_64` with hand-tuned inline assembly in both host backends (`arm64_stubs.cpp` and `x86_64_stubs.cpp`). Adding ASID/PCID checks to every inline SoftTLB hit would tax all three architectures on their hottest memory path. Optimizations 1–4 deliver major `x86_64`-specific speedups with zero cross-arch hot-path regression.

---

### 1.3 Pytest System Test Suite (`tests/system/`) & Tier-1 Docs Parity
- Fix the duplicate `arm64_linux_artifacts` fixture in `tests/system/conftest.py:513-544` and add `resolve_x86_64_linux_workload_dir()` + `x86_64_linux_artifacts` fixture honoring `LINUX_X86_64_WORKLOAD_DIR` (consistent with `LINUX_WORKLOAD_DIR`, `LINUX_ARM64_WORKLOAD_DIR`, and `scripts/linux_tools/env.py:79-87`; default `tmp/linux-x86_64`).
- Add `tests/system/test_x86_64_linux_boot.py` mirroring `test_arm64_linux_boot.py` (4 end-to-end tests: SMP 4-core Q35 + MSI-X + warm reboot + `--no-reboot`, VirtIO-net DHCP/HTTP/hostfwd, VirtIO-fs PCIe BAR4 DAX multi-queue, VirtIO-GPU/VNC + VirtIO-input + VirtIO-snd WAV).
- Extend `tests/system/test_gdb_stub.py` reusing its existing helpers (`_pick_free_port`, `_wait_for_gdb_banner`, `PtyConsole`, tiny-ELF pattern) with `_find_x86_64_gdb()` (checking `x86_64-elf-gdb`, `x86_64-linux-gnu-gdb`, `gdb` via `-batch -ex "set architecture i386:x86-64"`), a bare-metal `EM_X86_64` ELF64 test, and a live Alpine Linux 6.12 `--smp 2 -s -S` SMP GDB test.
- Polish RV64-only help strings in `src/main.cpp` and update `README.md`, `docs/{usage,debugging,architecture,jit,smp}.md`, and `tests/system/README.md` to document `x86_64` (`-M q35`) as a Tier-1 architecture.

---

## 2. Task Breakdown & File Map

| Task | Scope | Primary Files | Verification Gate |
|---|---|---|---|
| **Task 1** | Complete `i386:x86-64` GDB Target XML, canonical regs (`0..70`), atomic `X86Mmu::DebugWrite`, C++ `GdbX86MachineTest` | `src/machine/arch/x86_64/x86_gdb.{hpp,cpp}`, `src/machine/arch/x86_64/x86_cpu.{hpp,cpp}`, `src/machine/CMakeLists.txt`, `src/core/arch/x86_64/x86_mmu.cpp`, `tests/unit/test_gdb_stub.cpp` | `ctest -R "Gdb\|X86"` (`ir-interp` & `jit`), `check_include_dag.py` |
| **Task 2** | Baseline benchmark + arch-neutral slow-path `mem_flags` (delete `EmitSsCanonicalCheck`), minimal `FlushLazyCc` + `PRESERVES_GPR`, `tlb_misses` telemetry, bulk DRAM `HelperX86RepString` | `src/core/cpu/jit_helpers.hpp`, `src/jit/ir/{ir_builder.hpp,ir_interpreter.hpp,ir_interpreter.cpp}`, `src/jit/backend/{arm64/arm64_stubs.cpp,x86_64/x86_64_stubs.cpp}`, `src/jit/frontend/x86_64/x86_translator_internal.hpp`, `src/machine/arch/x86_64/x86_cpu.cpp`, `src/core/arch/x86_64/{x86_mmu.hpp,x86_mmu.cpp,x86_runtime_helpers.hpp,x86_runtime_helpers.cpp}`, `src/core/arch/aarch64/a64_runtime_helpers.cpp`, `tests/unit/{test_x86_core.cpp,test_x86_frontend.cpp}` | Full `ctest` (`X86*` + `A64*` + `Rv64*` + `Jit*`), `#SS(0)` canonical fault tests, `REP MOVS/STOS` overlap/self-copy/page-cross/SMC/watchpoint tests |
| **Task 3** | Intra-TB backward 6-bit flag-liveness pass, extended `TryFuseCond` (`INC`/`DEC`/`SHL`/`SHR`/`SAR`/`ADD`/`SUB`/`LOGIC`), fast `INC`/`DEC`, before/after JIT benchmark vs QEMU TCG | `src/jit/frontend/x86_64/x86_flag_liveness.{hpp,cpp}`, `src/jit/frontend/x86_64/{x86_translator.hpp,x86_translator.cpp,x86_translator_internal.hpp,trans_x86_alu.cpp,trans_x86_ctrl.cpp}`, `src/jit/CMakeLists.txt`, `tests/unit/test_x86_frontend.cpp`, `tests/diff/test_x86_ir_vs_jit.cpp` | `ctest -R "X86"` (incl. IR-vs-JIT differential & `#PF` precise-RFLAGS tests), live Alpine 6.12 + QEMU TCG benchmark comparison |
| **Task 4** | Pytest system test suite (`tests/system/test_x86_64_linux_boot.py`, `x86_64` real-GDB tests in `test_gdb_stub.py`, `conftest.py` cleanup) | `tests/system/conftest.py`, `tests/system/test_x86_64_linux_boot.py`, `tests/system/test_gdb_stub.py` | Live `.venv/bin/pytest tests/system/test_x86_64_linux_boot.py tests/system/test_gdb_stub.py -k x86_64 -v` against cached Alpine 6.12 + `/opt/homebrew/bin/gdb` |
| **Task 5** | CLI `--help` & Tier-1 multi-arch documentation parity (`README.md`, `docs/*.md`, `tests/system/README.md`) | `src/main.cpp`, `README.md`, `docs/{usage,debugging,architecture,jit,smp}.md`, `tests/system/README.md` | Build clean, `prism --help`, doc link & accuracy audit |
| **Task 6** | Full Phase 5 quality gate & independent whole-branch review | All Phase 5 commits | `cmake --build`, `ctest -j 8` 100%, `check_include_dag.py --verbose` 0 violations, `tests/scripts` 100%, `clang-format --dry-run --Werror` 0 diffs, live `pytest` + live benchmark report, independent whole-branch review (`Ready to merge: Yes`) |

---

## 3. Detailed Task Specifications

### Task 1: Complete `i386:x86-64` GDB Target XML, Register Serialization & Atomic `DebugWrite`

1. **Create `src/machine/arch/x86_64/x86_gdb.{hpp,cpp}`** (add `arch/x86_64/x86_gdb.cpp` to `src/machine/CMakeLists.txt`):
   - Named constants for all GDB registers (`0..70`, `kX86GdbCoreRegCount = 57`, `kX86GdbRegRip = 16`).
   - Explicit canonical-to-`X86Gpr` lookup table (`{kRax, kRbx, kRcx, kRdx, kRsi, kRdi, kRbp, kRsp, kR8..kR15}`).
   - `BuildX86GdbTargetXmlMap()` returning `target.xml`, `64bit-core.xml`, `64bit-sse.xml`, `64bit-segments.xml`, and `x86_64-sysregs.xml`.
   - `X86GdbCoreRegByteSize`, `ReadX86GdbReg`, `WriteX86GdbReg`:
     - `st0..st7`: physical slot `(fpu.Top() + idx) & 7`, packing `softfp::Float80{mant, sign_exp}` into 10 little-endian bytes (`[0..7]=mant`, `[8..9]=sign_exp`).
     - `fctrl/fstat/ftag/fiseg/fioff/foseg/fooff/fop`: mapped cleanly to `fpu.fcw`, `fpu.fsw`, `fpu.FullTagWord()`/`SetFullTagWord()`, `fpu.fcs`, low 32 bits of `fpu.fip`, `fpu.fds`, low 32 bits of `fpu.fdp`, `fpu.fop`.
     - `xmm0..xmm15`: 16 bytes (`cpu.fpr[i]` + `cpu.vreg_hi[i]`); `mxcsr`: 4 bytes masked via `kX86MxcsrValidMask` (`0xFFFFU`).
     - `fs_base`/`gs_base`: `X86FsBase(ctx.cpu)` / `X86GsBase(ctx.cpu)`.
     - `kernel_gs_base`, `efer`, `star`, `lstar`, `sfmask`, `apic_base`: routed through `sysregs_.ReadMsr`/`WriteMsr` (validating `EFER` invariants).
     - `cr0`/`cr3`/`cr4`/`efer`: flush `mmu_.FlushAllTlb()`, `mmu_.SyncActiveTlb()`, and engine `FlushVaddr` + `FlushSpecVaddr` / `SyncPriv` (mirroring `ApplySysRegChanges`).
     - `cr8`: routes to `LAPIC TPR` (`(val & 0xFU) << 4`) via `sysregs_.ApicTarget()`.
     - `tsc`: read-only (`return false` on write).
2. **Update `src/machine/arch/x86_64/x86_cpu.{hpp,cpp}`:** delegate GDB methods to `x86_gdb.{hpp,cpp}` and remove Phase 1 placeholder comments/constants.
3. **Fix `X86Mmu::DebugWrite()` (`src/core/arch/x86_64/x86_mmu.cpp`):** two-phase pre-validation (all page walks + `DramHostPtr` / byte-wise `IsPhysMapped` check) before writing any byte or calling `NotifyCodePageWrite(pa)`.
4. **Add `GdbX86MachineTest` in `tests/unit/test_gdb_stub.cpp`** (`ir-interp` & `jit`): XML annexes, canonical GPR order (`rbx` vs `rcx` regression!), 536-byte `g`/`G` round-trip + rollback, `p`/`P` for segments/x87 (non-zero `TOP`)/XMM/MXCSR/`fs_base`/`gs_base`/sysregs/RO `tsc`, atomic cross-page `DebugWrite` failure rollback, `Z0..Z4` breakpoints & watchpoints + step-over, `s` single-step, SMP `--smp 2` `qThreadExtraInfo`/`Hg`/`vCont`, and `Ctrl-C` on `HLT` & spin loops.
5. **Commit:** `feat(machine,x86_64): implement full i386:x86-64 GDB Target XML, register bank, and atomic DebugWrite`

---

### Task 2: Baseline Benchmark, Slow-Path `mem_flags`, Minimal `FlushLazyCc`, `tlb_misses` Telemetry & Bulk `REP` Strings

1. **Record Baseline Benchmark Numbers** (live Alpine Linux 6.12 `--arch x86_64 -M q35 --smp 4 --exec jit --stats` + in-guest `dd | sha256sum` + `qemu-system-x86_64 -accel tcg` reference) in the SDD ledger.
2. **Arch-Neutral `mem_flags` (`src/core/cpu/jit_helpers.hpp`, `src/jit/ir/{ir_builder.hpp,ir_interpreter.hpp,ir_interpreter.cpp}`, `src/jit/backend/{arm64/arm64_stubs.cpp,x86_64/x86_64_stubs.cpp}`, `src/machine/arch/x86_64/x86_cpu.cpp`, `src/jit/frontend/x86_64/x86_translator_internal.hpp`, `src/core/arch/x86_64/x86_runtime_helpers.{hpp,cpp}`):**
   - Pack `mem_flags` in `PackMemArg` bits `[31:24]`, add `UnpackMemFlags`, wire `IrInst::imm` through both JIT backends and optional `guest_load_flags`/`guest_store_flags` in `IrRuntimeHooks`.
   - Delete `EmitSsCanonicalCheck()` from `EmitLoadMem`/`EmitStoreMem`, passing `kX86MemFlagSsSeg`; unpack `is_ss_seg` in `HelperX86LoadSlow`/`HelperX86StoreSlow`; remove unused `load_ss_slow`/`store_ss_slow` fields from `X86HelperTable`.
3. **Minimal `FlushLazyCc()` & `PRESERVES_GPR` Pure Flag Helpers (`src/jit/frontend/x86_64/x86_translator_internal.hpp`):**
   - Emit 2 stores for `LOGIC*`, 3 stores (`op, dst, src`) for `ADD*/SUB*`, 3 stores (`op, dst, src2`) for `INC*/DEC*`, and 4 stores for `SHL*/SHR*/SAR*/ADC*/SBB*`.
   - Switch `helpers.compute_rflags` and `helpers.eval_cond` to `CallHelperEffect::PRESERVES_GPR`.
4. **`tlb_misses` Telemetry Parity (`x86_runtime_helpers.cpp`, `a64_runtime_helpers.cpp`):**
   - Increment `env->stats->tlb_misses` on SoftTLB slow-path fills in both `x86_64` and `aarch64`.
5. **Page-Chunked Bulk DRAM Fast Path in `X86Mmu` + `HelperX86RepString` (`x86_mmu.{hpp,cpp}`, `x86_runtime_helpers.cpp`):**
   - Encapsulate `ResolveBulkDramPage` + `NotifyBulkWritePage` on `X86Mmu` (supporting `CR0.PG == 1` & `0`, rejecting watchpoints/MMIO/LAPIC).
   - Use `std::memmove` for non-forward-overlapping `MOVS` (no-op on `dst_pa == src_pa`; scalar fallback on forward overlap `dst_pa > src_pa && dst_pa < src_pa + bytes`), `std::memset` / typed loop for `STOS`, bounded by page boundary, `addr_size` wraparound, and `kMaxBulkChunkBytes = 4096U` yield check.
   - Add unit tests in `tests/unit/test_x86_core.cpp` and `tests/unit/test_x86_frontend.cpp` covering `#SS(0)` non-canonical/hole-straddle loads & stores (`ir-interp` + `jit`) and `REP MOVS`/`STOS` multi-page, unaligned, self-copy, backward-overlap, forward-overlap, `DF=1`, `addr_size=2/4/8`, SMC invalidation, and watchpoint fallback.
6. **Commit:** `perf(jit,x86_64): delegate SS canonical checks to slow path, trim lazy-CC flushes, and bulk-accelerate REP MOVS/STOS`

---

### Task 3: Intra-TB Backward Flag-Liveness, Extended `TryFuseCond` & Fast `INC`/`DEC`

1. **Create `src/jit/frontend/x86_64/x86_flag_liveness.{hpp,cpp}`** (add to `src/jit/CMakeLists.txt`):
   - `X86FlagMask`, `ClassifyX86InsnFlags`, `ComputeX86BlockFlagLiveness` with strict barrier rules (every memory/stack/string/FP-mem/trapping/control/system/`lock`/unknown op = `0x3F` barrier; `CL`-shifts/rotates = `def = 0`; Prism-exact `MUL`/`IMUL` `kCf|kOf` and `BSF`/`BSR` `kZf`).
2. **Integrate Pre-Decode & Flag Liveness in `X86Translator` (`x86_translator.{hpp,cpp}`, `trans_x86_alu.cpp`, `trans_x86_ctrl.cpp`):**
   - Reusable `std::vector<X86DecodedInsn>` scratch buffer mirroring exact stop rules (`sti_shadow_pending`, breakpoints, page straddle, decode errors) + barrier-safe `TempCount()` early break.
   - Elide `SetLazyCc` and `EmitMaterializeRflags` when `ctx.live_flags_after == 0U`; elide `EmitReadCf()` on intra-TB `INC`/`DEC` when `(ctx.live_flags_after & kCf) == 0U`.
3. **Extend `TryFuseCond` (`x86_translator_internal.hpp`):**
   - Fuse `INC`/`DEC` (`E/NE/S/NS/O/NO/L/GE/LE/G`), `SHL`/`SHR`/`SAR` (`E/NE/S/NS`), `ADD` (`B/AE/BE/A/O/NO/L/GE/LE/G`), `SUB` (`O/NO`), and `LOGIC` (`O/NO`).
4. **Tests & Benchmark Verification:**
   - Unit tests in `tests/unit/test_x86_frontend.cpp` (dead-flag IR elision, `#PF` precise-RFLAGS preservation, exhaustive `TryFuseCond` vs `EvalX86Cond` across 8/16/32/64-bit corner cases) + `tests/diff/test_x86_ir_vs_jit.cpp`.
   - Re-run live Alpine Linux 6.12 benchmark vs Task 2 baseline & `qemu-system-x86_64 -accel tcg`.
5. **Commit:** `perf(jit,x86_64): add intra-TB backward flag liveness and extend inline lazy-CC fusion`

---

### Task 4: Pytest System Test Suite (`tests/system/`) for `x86_64` & Real GDB Integration

1. Clean up duplicate `arm64_linux_artifacts` in `tests/system/conftest.py` and add `resolve_x86_64_linux_workload_dir()` + `x86_64_linux_artifacts` (`LINUX_X86_64_WORKLOAD_DIR`, default `tmp/linux-x86_64`).
2. Create `tests/system/test_x86_64_linux_boot.py` (4 tests mirroring `test_arm64_linux_boot.py`).
3. Extend `tests/system/test_gdb_stub.py` with `_find_x86_64_gdb()`, `_build_tiny_x86_64_elf()`, bare-metal `x86_64` GDB test, and live Alpine Linux 6.12 `--smp 2 -s -S` GDB test.
4. Run `.venv/bin/pytest tests/system/test_x86_64_linux_boot.py tests/system/test_gdb_stub.py -k x86_64 -v` live (100% pass!).
5. **Commit:** `test(system): add x86_64 Q35 Linux boot, VirtIO 1.2, and real GDB pytest suites`

---

### Task 5: CLI Help & Tier-1 Multi-Arch Documentation Parity

1. Polish RV64-only CLI `--help` descriptions in `src/main.cpp`.
2. Update `README.md`, `docs/{usage,debugging,architecture,jit,smp}.md`, and `tests/system/README.md` for full 3-architecture (`riscv64` / `aarch64` / `x86_64`) Tier-1 parity.
3. **Commit:** `docs: update README, architecture docs, and CLI help for x86_64 Q35 Tier-1 support`

---

### Task 6: Final Quality Gate, Benchmark Report & Whole-Branch Independent Review

- Full `cmake --build`, `ctest --preset default --output-on-failure -j 8`, `python3 scripts/check_include_dag.py --verbose`, `python3 -m unittest discover -s tests/scripts -v`, `clang-format --dry-run --Werror`, live `pytest` (`test_x86_64_linux_boot.py` + `test_gdb_stub.py -k x86_64`), clean `git status`, before/after benchmark report, and independent whole-branch review (`Ready to merge: Yes`).

---

## 4. Mandatory Review Focus Areas

1. **GDB Canonicality & Layering:** `src/debug/` has zero arch-specific includes (`check_include_dag.py` 0 violations); `x86_gdb.cpp` matches GNU GDB `i386:x86-64` register numbering/widths/types (`536`-byte `g`/`G` packet) including x87 `TOP` rotation, `kX86MxcsrValidMask`, MSR-routed `EFER`, and `X86Mmu::DebugWrite` cross-page atomicity.
2. **Zero Cross-Arch Regression in `SoftTlb` / `PackMemArg`:** `mem_flags` in `PackMemArg` bits `[31:24]` is 100% arch-neutral and preserves identical fast-path codegen for `riscv64` and `aarch64`; `#SS(0)` canonical/wrap checks are proven watertight in both paged and unpaged modes.
3. **Exactness of `FlushLazyCc`, Flag-Liveness & `TryFuseCond`:** `SHL`/`SHR`/`SAR` still write all 4 slots (`src2` shift count); every potentially faulting instruction (memory/stack/string/FP-mem/`DIV`/control/system/`lock`) is a full `0x3F` barrier; `TempCount()` early breaks never exit with dead-elided stale `RFLAGS`; `MUL`/`IMUL`/`BSF`/`BSR` match Prism's exact preserved-flag semantics; `TryFuseCond` matches `EvalX86Cond` across all 8/16/32/64-bit corner cases.
4. **Safety & Coherence of Bulk `REP MOVS`/`STOS`:** `std::memmove` (zero UB on self-copy / backward overlap), scalar fallback on forward overlap, `DF=1`, MMIO/LAPIC, watchpoints, `addr_size` wraparound, cross-page faults, SMC `NotifyBulkWritePage`, and bounded yield chunks.
5. **Code Style & Clean Repo Hygiene:** `.clang-format` 0 diffs, `prism` banners/blank lines/comments, grouped semantic Conventional Commits (no `phase5:` prefixes), zero untracked artifacts, and accurate Tier-1 docs across all 3 architectures.
