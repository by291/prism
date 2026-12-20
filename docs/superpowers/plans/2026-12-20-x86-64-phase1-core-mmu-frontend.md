# x86_64 Phase 1 (64-bit Integer Core, 4-Level MMU, Decoder/Translator & Bare-Metal ELF64) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build the complete, long-term 64-bit Long Mode `x86_64` integer execution stack across Layers 0–3 — `X86Flags`, `X86SysRegs`, `X86ApicTarget`, 4-level `X86PageTableWalker` & multi-segment-safe `X86Mmu`, IDT64 `X86Trap`, `X86RuntimeHelpers`, table-driven 1–15 byte `X86Decoder`, lazy-RFLAGS-fusing `X86Translator` (`alu`/`ctrl`/`sys`), and `X86Cpu` (`ArchCpu`) — verified end-to-end by bare-metal `EM_X86_64` ELF64 execution and `ir-interp` vs. native JIT differential parity tests.

**Architecture:** Every Phase 1 component is designed for zero-rewrite extensibility into Phases 2–5:
1. **`X86Decoder` (`src/jit/frontend/x86_64/`)**: Single prefix/REX/ModR/M/SIB decoder over 4 byte-indexed opcode maps (`ONE_BYTE`, `TWO_BYTE_0F`, `THREE_BYTE_0F38`, `THREE_BYTE_0F3A`) parameterized by `X86ExecMode` (`LONG_64` now; Phase 4 `trampoline_64.S` `PROT_32`/`REAL_16` and Phase 2 `MMX`/`SSE`..`SSE4.2`/`x87` add table entries without touching prefix/ModR/M logic).
2. **Lazy RFLAGS + In-Block Fusion (`x86_flags.{hpp,cpp}` + `X86TransCtx`)**: ALU ops update translator-local SSA lazy-CC temps and skip `WRITE_CPU_U64` until exit/trap/helper; immediate `ALU/CMP/TEST → Jcc/SETcc/CMOVcc` pairs fuse straight into inline `IrOp::BRANCH_COND`/`SET_COND` with zero helper calls. All helpers touching `CpuState::arch_u64` use `CallHelperEffect::CLOBBER_ALL`.
3. **Multi-Segment-Safe `X86Mmu` + 4-Bank `SoftTlb`**: Walks 4-level paging (4K/2M/1G, atomic `A`/`D` via `std::atomic_ref`), maps `CR0.PG=0` / `CPL=3` / `SMAP+!AC` / `AC=1` onto `SoftTlb`'s 4 banks (O(1) `STAC`/`CLAC`), uses `BlockRangeFilter` for surgical `INVLPG`, never assumes single-segment DRAM base subtraction, and provides precise cross-page loads/stores + `LOCK` atomics.
4. **Future-Proof Hooks**: `X86SysRegs` includes declarative `X86CpuFeatures` (CPUID), `X86ApicTarget*` (Phase 3 LAPIC/CR8/TSC-Deadline), `tsc_source` callback, and `DR0..DR7` (Phase 5 GDB); `X86RuntimeEnv` wires Phase 0 `IoPortSpace*` directly for `IN`/`OUT`; `X86Cpu::ResetToBoot()` reads `CpuBootParams::arch_boot_args[0..3]` so Phase 3 `bzImage` plugs in cleanly.

**Tech Stack:** C++20, CMake + Ninja (`CMakePresets.json`), GoogleTest (`ctest`), Python 3 (`scripts/check_include_dag.py`), `clang-format`.

**Spec:** [docs/superpowers/specs/2026-12-20-x86-64-support-design.md](file:///Users/by291/devel/cpp/prism-rv/docs/superpowers/specs/2026-12-20-x86-64-support-design.md)

## Global Constraints

- Zero new third-party dependencies in `vcpkg.json` (zero Capstone usage inside `src/jit/`).
- Zero mandatory new `IrOp` backend opcodes in Phase 1 — lower strictly onto existing Flat SSA IR (`ir_ops.def`, `IrBlock::gpr0_is_zero = false`, `READ_CPU_U64`/`WRITE_CPU_U64` on `CpuState::arch_u64[0..7]` via `x86_slot::*`).
- Strict 4-layer include DAG and sibling arch/board isolation verified by `python3 scripts/check_include_dag.py --verbose`.
- All DRAM, PTE `A`/`D` updates, and `LOCK` atomics must be C++20/TSan-clean (`std::atomic_ref` / `mmio_amo_mutex`).
- Code style: follows `.clang-format` (0 diffs under `--dry-run --Werror`) and `.clang-tidy`; includes `prism`-style file banner comments, logical blank lines, and detailed invariant/intent comments; grouped semantic conventional commits directly on `main` (never `phase1:` prefixes).
- All 487 existing CTest tests plus all new Phase 1 unit/diff/bare-metal tests must pass cleanly.

## Review Focus

1. **Multi-segment DRAM safety in `X86Mmu` & `LOCK` atomics:** `X86Mmu` must never recover physical addresses via `host_ptr - bus_.DramHostPtr(bus_.DramBase(), 0)`. Loads, stores, `LOCK XADD`/`CMPXCHG`/`CMPXCHG16B`, and SMC `on_code_page_write` notifications must work identically in high DRAM (`>= 0x1'0000'0000`) and low DRAM (`0x0`). (Pinned in Task 2.)
2. **Precise cross-page fault atomicity & variable-length fetch boundary safety:** A 4/8-byte unaligned store straddling a mapped writable page into an unmapped or read-only page must raise `#PF` (`CR2 = second_page`, `W=1`) without modifying any byte on page 0. An instruction ending at `0xFFF` must never fault if page 1 is unmapped, while a 1–15 byte instruction crossing `0xFF1..0xFFF` into page 1 must emit a 1-instruction `kTbSpecFlagStraddle` TB with exact `phys_page1`. (Pinned in Tasks 2, 4, 7.)
3. **Partial-register semantics & REX 8-bit register disambiguation:** 32-bit GPR writes (`ADD EAX, EBX`, `MOV EAX, imm`) zero-extend bits `[63:32]`; 8-bit and 16-bit writes preserve upper bits; any `REX` prefix (including bare `0x40`) redirects 8-bit encodings `4..7` from `AH/CH/DH/BH` to `SPL/BPL/SIL/DIL`. (Pinned in Tasks 4, 5, 8.)
4. **Lazy RFLAGS edge cases & `CLOBBER_ALL` helper discipline:** `INC`/`DEC` must preserve prior `CF` while updating `OF/SF/ZF/AF/PF`; shifts/rotates with masked count `== 0` leave all flags untouched; every `CALL_HELPER` that reads or mutates `CpuState::arch_u64` (`RFLAGS`, `CC_*`, `FS_BASE`, `GS_BASE`) must use `CallHelperEffect::CLOBBER_ALL` so `IrOptimizer` never forwards stale slots across the call. (Pinned in Tasks 1, 5, 8.)
5. **Privilege transitions, canonical faults & `SMAP`/`STAC` invariants:** Non-canonical `RSP`/`RBP`-based memory ops raise `#SS(0)` while other non-canonical ops raise `#GP(0)`; Ring 3→0 IDT64 traps load `TSS.RSP0` (or `IST[n]`), clear `IF` on Interrupt Gate, and switch `SoftTlb` bank; `SYSRET` to non-canonical `RCX` faults `#GP(0)` while still at CPL 0 (preventing the classic Intel `SYSRET` privilege-escalation bug); `STAC`/`CLAC` toggles `SUPERVISOR` ↔ `SUPERVISOR_SUM` in O(1) without flushing TBs. (Pinned in Tasks 2, 3, 6, 7.)

---

### Task 1: `X86Flags` Lazy RFLAGS Engine, `X86ApicTarget` Interface & `X86SysRegs`

**Files:**
- Create: `src/core/arch/x86_64/x86_apic_interface.hpp`
- Create: `src/core/arch/x86_64/x86_flags.hpp`
- Create: `src/core/arch/x86_64/x86_flags.cpp`
- Create: `src/core/arch/x86_64/x86_sysregs.hpp`
- Create: `src/core/arch/x86_64/x86_sysregs.cpp`
- Modify: `src/core/CMakeLists.txt` (register `arch/x86_64/x86_flags.cpp`, `arch/x86_64/x86_sysregs.cpp`)
- Create: `tests/unit/test_x86_core.cpp`
- Modify: `tests/CMakeLists.txt` (add `unit/test_x86_core.cpp` to `prism_core_tests`)

**Interfaces:**
- Consumes: `src/core/arch/x86_64/x86_defs.hpp` (`X86CcOp`, `X86Seg`, `X86ExecMode`, `X86TbSpecFlags`, `x86_slot::*`, `kX86Rflags*`, `kX86Cr0*`, `kX86Cr4*`, `kX86Efer*`, `kX86Msr*`).
- Produces:
  - `src/core/arch/x86_64/x86_apic_interface.hpp`:
    - `class X86ApicTarget`: pure abstract LAPIC bridge (`ReadTpr()`, `WriteTpr(uint8_t)`, `ReadApicBase()`, `WriteApicBase(uint64_t)`, `ReadTscDeadline()`, `WriteTscDeadline(uint64_t)`, `AcknowledgePendingVector(uint8_t& vector_out)`, `HasPendingInterrupt(bool if_enabled) const noexcept`, `HasPendingNmi() const noexcept`, `ConsumePendingNmi() noexcept`, `TimerDeadline() const noexcept`).
  - `src/core/arch/x86_64/x86_flags.hpp`:
    - `uint64_t ComputeX86CcFlags(X86CcOp op, uint64_t dst, uint64_t src, uint64_t src2) noexcept;` (returns 6-bit mask `CF|PF|AF|ZF|SF|OF`, using 256-entry parity lookup table; `INC`/`DEC` preserve `src2 & kX86RflagsCf`; `ADC`/`SBB` consume carry-in `src2 & 1`).
    - `uint64_t ReadMaterializedRflags(const CpuState& cpu) noexcept;` (side-effect-free read for GDB/eval).
    - `uint64_t MaterializeRflags(CpuState& cpu) noexcept;` (merges computed CC bits into `X86Rflags(cpu)`, forces bit 1 = 1, clears reserved bits, sets `X86CcOpSlot(cpu) = EFLAGS`).
    - `bool EvaluateX86Cond(uint8_t cc, const CpuState& cpu) noexcept;` (`cc` in `0..15`: `O,NO,B,AE,E,NE,BE,A,S,NS,P,NP,L,GE,LE,G`).
  - `src/core/arch/x86_64/x86_sysregs.hpp`:
    - `struct X86SegDesc { uint16_t selector = 0; uint64_t base = 0; uint32_t limit = 0; uint32_t flags = 0; };`
    - `struct X86DescTable { uint64_t base = 0; uint16_t limit = 0; };`
    - `struct X86CpuFeatures` (declarative feature profile for `CPUID`: `x87`, `mmx`, `sse`, `sse2`, `sse3`, `ssse3`, `sse4_1`, `sse4_2`, `popcnt`, `cmpxchg16b`, `lahf_lm`, `fsgsbase`, `smep`, `smap`, `erms`, `rdtscp`, `pdpe1gb`, `tsc_deadline`, `invariant_tsc`; default factory `X86CpuFeatures::X86_64V2()`).
    - `struct X86CpuidResult { uint32_t eax = 0, ebx = 0, ecx = 0, edx = 0; };`
    - `namespace x86_sysreg_change`: `kNone`, `kTlbFlushAll`, `kTlbFlushNonGlobal`, `kTlbBankSwitch`, `kSpecFlagsChanged`, `kIrqStateChanged`, `kTimerChanged`.
    - `class X86SysRegBank`:
      - Control regs (`Cr0()`, `Cr2()`, `Cr3()`, `Cr4()`, `Cr8()`, `WriteCr0/2/3/4/8` returning `x86_sysreg_change` mask + `#GP` validity bool), `Dr(0..7)` / `WriteDr`.
      - Segments (`Seg(X86Seg)`, `SetSeg(X86Seg, X86SegDesc)`, `Gdtr()`, `Idtr()`, `Ldtr()`, `Tr()`, `Cpl()`, `SetCpl(uint8_t)`, `ExecMode()`).
      - MSRs (`ReadMsr(uint32_t msr, CpuState& cpu, uint64_t& val_out)`, `WriteMsr(uint32_t msr, uint64_t val, CpuState& cpu, uint32_t& change_out)` — returning `false` for `#GP(0)` on unknown/non-canonical/reserved MSR writes; `FS_BASE`/`GS_BASE` read/write `X86FsBase(cpu)`/`X86GsBase(cpu)` directly; `SwapGs(CpuState& cpu)` swaps `X86GsBase(cpu)` ↔ `kernel_gs_base_`).
      - `ExecuteCpuid(uint32_t leaf, uint32_t subleaf) const noexcept` (leaves `0x00`, `0x01`, `0x07`, `0x0B`, `0x15`, `0x16`, `0x8000'0000..0x8000'0008`, `"GenuineIntel"`, `1,000 MHz` invariant TSC, 40-bit PA / 48-bit VA).
      - `CaptureSpecFlags(const CpuState& cpu, bool is_straddle, bool allow_pcrel, uint8_t isa_profile) const noexcept`.
      - `ResetToLongMode(CpuState& cpu, uint64_t entry_rip, uint64_t cr3, uint64_t gdt_base)` and `ResetToRealMode(CpuState& cpu, uint16_t cs_selector)` (cleanly supporting both Phase 1 bare-metal/Phase 3 BSP and Phase 4 AP SIPI!).

- [ ] **Step 1: Write failing unit tests in `tests/unit/test_x86_core.cpp` and register in `tests/CMakeLists.txt`**

Add `X86FlagsTest.ArithmeticShiftIncDecAdcSbbAndAll16Conditions` (pins Review Focus #4 on `INC`/`DEC` preserving `CF` and exact `CF/PF/AF/ZF/SF/OF` across 8/16/32/64-bit boundary cases: `0x7F+1`, `0xFF+1`, `0x80-1`, `INT64_MIN-1`, `ADC` carry-out with `src=UINT64_MAX, cf=1`, `SHL/SHR/SAR` MSB/LSB carry & OF) and `X86SysRegsTest.ControlRegsMsrsSwapGsCpuidAndSpecFlags` (verify `WriteCr0`/`WriteCr3`/`WriteCr4` change bitmasks, `FS_BASE`/`GS_BASE` canonical enforcement & `SwapGs`, `CPUID` vendor/feature/TSC/40b-PA-48b-VA leaves, `CaptureSpecFlags`, and `ResetToLongMode`).

- [ ] **Step 2: Run build to verify RED**

Run: `cmake --build --preset default --target prism_core_tests`
Expected: FAIL to compile (`x86_flags.hpp` / `x86_sysregs.hpp` not found).

- [ ] **Step 3: Implement `x86_apic_interface.hpp`, `x86_flags.{hpp,cpp}`, `x86_sysregs.{hpp,cpp}` and add to `src/core/CMakeLists.txt`**

- [ ] **Step 4: Build, run tests, check DAG & formatting**

Run: `cmake --build --preset default --target prism_core_tests --parallel && ctest --preset default -R "X86FlagsTest|X86SysRegsTest|CoreTest" --output-on-failure && python3 scripts/check_include_dag.py --verbose && clang-format --dry-run --Werror src/core/arch/x86_64/x86_apic_interface.hpp src/core/arch/x86_64/x86_flags.hpp src/core/arch/x86_64/x86_flags.cpp src/core/arch/x86_64/x86_sysregs.hpp src/core/arch/x86_64/x86_sysregs.cpp tests/unit/test_x86_core.cpp`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/core/arch/x86_64/ src/core/CMakeLists.txt tests/unit/test_x86_core.cpp tests/CMakeLists.txt
git commit -m "feat(core): add x86_64 lazy RFLAGS engine, APIC interface, and system register bank"
```

---

### Task 2: 4-Level `X86PageTableWalker` & Multi-Segment-Safe `X86Mmu`

**Files:**
- Create: `src/core/arch/x86_64/x86_page_table_walker.hpp`
- Create: `src/core/arch/x86_64/x86_page_table_walker.cpp`
- Create: `src/core/arch/x86_64/x86_mmu.hpp`
- Create: `src/core/arch/x86_64/x86_mmu.cpp`
- Modify: `src/core/CMakeLists.txt` (register `x86_page_table_walker.cpp`, `x86_mmu.cpp`)
- Create: `tests/unit/test_x86_mmu.cpp`
- Modify: `tests/CMakeLists.txt` (add `unit/test_x86_mmu.cpp` to `prism_mmu_tests`)

**Interfaces:**
- Consumes: `AddressSpace` (multi-segment `DramHostPtr`, `ReadPhys`, `WritePhys`, `IsCodePage`), `SoftTlb` (`FlushPaged`, `FlushNonGlobalPaged`, `InstallTags`), `BlockRangeFilter`, `X86SysRegBank`, `Watchpoint`.
- Produces:
  - `src/core/arch/x86_64/x86_page_table_walker.hpp`:
    - `enum class X86AccessType : uint8_t { READ = 0, WRITE = 1, EXEC = 2 };`
    - `struct X86WalkResult { bool ok = false; Addr paddr = 0; bool writable = false; bool executable = false; bool user = false; bool global = false; uint8_t page_shift = 12; uint32_t pf_error_code = 0; };`
    - `X86WalkResult WalkX86PageTable(AddressSpace& bus, const X86SysRegBank& sysregs, uint64_t rflags, Addr vaddr, X86AccessType access, bool update_ad = true) noexcept;` (4-level `PML4→PDPT→PD→PT`, 4K/2M/1G, `P`/`W`/`U`/`G`/`NX` (`EFER.NXE`), `CR0.WP`, `CR4.SMEP`, `CR4.SMAP` + `RFLAGS.AC`, reserved bits `> 40-bit PA` or `NX=1 && !NXE` → `#PF` with `RSVD` bit 3, atomic `A`/`D` updates via `std::atomic_ref<uint64_t>` CAS on DRAM PTEs).
  - `src/core/arch/x86_64/x86_mmu.hpp`:
    - `enum class X86AtomicOp : uint8_t { ADD, SUB, AND, OR, XOR, ADC, SBB, INC, DEC, NEG, NOT, BTS, BTR, BTC, XCHG, XADD };`
    - `struct X86FetchTranslation { bool ok = false; Addr paddr = 0; bool is_global = false; bool is_superpage = false; uint8_t superpage_shift = 0; TrapCause trap{}; };`
    - `class X86Mmu`:
      - `SyncActiveTlb(CpuState& cpu, const X86SysRegBank& sysregs) noexcept` (maps `CR0.PG=0 → MACHINE`, `CPL=3 → USER`, `CPL=0 && SMAP && !AC → SUPERVISOR`, `CPL=0 && (!SMAP || AC) → SUPERVISOR_SUM`).
      - `FlushAllTlb()`, `FlushPagedTlb()`, `FlushNonGlobalTlb()`, `Invlpg(Addr vaddr)` (uses `BlockRangeFilter` to avoid wiping unrelated 2M/1G kernel blocks).
      - `TranslateFetch(const CpuState& cpu, const X86SysRegBank& sysregs, Addr vaddr) noexcept`.
      - `FetchBytes(const CpuState& cpu, const X86SysRegBank& sysregs, Addr vaddr, uint8_t* dst, size_t max_len, size_t& fetched_out, TrapCause& fault_out) noexcept` (translates page 0; only translates page 1 if needed, returning bytes on page 0 without raising a premature page-1 fault when `fetched_out > 0`!).
      - `Load(CpuState&, const X86SysRegBank&, Addr vaddr, MemWidth width, uint64_t& val_out, bool is_ss_seg = false, WatchpointHit* wp_out = nullptr) noexcept`.
      - `Store(CpuState&, const X86SysRegBank&, Addr vaddr, MemWidth width, uint64_t val, bool is_ss_seg = false, WatchpointHit* wp_out = nullptr) noexcept`.
      - `LoadBytes` / `StoreBytes` (translates all touched pages BEFORE mutating memory; enforces canonical `#GP`/`#SS` first).
      - `AtomicRmw`, `AtomicCmpxchg` (1/2/4/8 B), `AtomicCmpxchg16b` (16-byte aligned check → `#GP(0)` if unaligned; uses `std::atomic_ref` on aligned DRAM, `mmio_amo_mutex` fallback for unaligned/MMIO/16-byte, always invokes `on_code_page_write_(paddr)` using the walked `paddr` — **never** `host_ptr - DramBase()`!).
      - `DebugRead` / `DebugWrite` (side-effect-free for GDB, `update_ad = false`).
      - `SetWatchpoints` / `SetSuppressWatchpointsOnce`.

- [ ] **Step 1: Write failing unit tests in `tests/unit/test_x86_mmu.cpp` and register in `tests/CMakeLists.txt`**

Cover:
- 4-level walker: 4 KiB, 2 MiB (`PD.PS`), 1 GiB (`PDPT.PS`), `CR0.WP`, `EFER.NXE` (and `RSVD` bit when `NX=1 && !NXE`), `CR4.SMEP`, `CR4.SMAP` + `RFLAGS.AC`, reserved high PA bits, atomic `A`/`D` updates, exact `#PF` error codes (`P|W|U|RSVD|I`).
- Review Focus #1 (multi-segment DRAM): create `AddressSpace(0x0, 2 MiB)` + `AddDramSegment(0x1'0000'0000ULL, 2 MiB)`; map VAs into both low and high DRAM, run `Load`/`Store`/`AtomicRmw`/`AtomicCmpxchg`/`AtomicCmpxchg16b` and verify `on_code_page_write` receives exact physical addresses in `0x1'0000'0000+`!
- Review Focus #2 (cross-page atomicity & fetch boundary): 8-byte `Store` at `page0 + 0xFFC` where `page1` is unmapped or RO must fail with `#PF(CR2 = page1, W=1)` and leave `page0 + 0xFFC..0xFFF` untouched; `FetchBytes` at `page0 + 0xFFD` with unmapped `page1` returns 3 bytes with no fault, while faulting only if fetch starts on unmapped page.
- Review Focus #5 (canonical `#GP` vs `#SS` & `SMAP` bank switch): non-canonical VA raises `#GP(0)` (`is_ss_seg=false`) and `#SS(0)` (`is_ss_seg=true`); `SyncActiveTlb` switches `SUPERVISOR` ↔ `SUPERVISOR_SUM` in O(1) without flushing `SoftTlb` entries; `Invlpg` preserves unrelated 2 MiB block entries via `BlockRangeFilter`.

- [ ] **Step 2: Run build to verify RED**

Run: `cmake --build --preset default --target prism_mmu_tests`
Expected: FAIL to compile (`x86_mmu.hpp` not found).

- [ ] **Step 3: Implement `x86_page_table_walker.{hpp,cpp}`, `x86_mmu.{hpp,cpp}` and add to `src/core/CMakeLists.txt`**

- [ ] **Step 4: Build, run tests, check DAG & formatting**

Run: `cmake --build --preset default --target prism_mmu_tests --parallel && ctest --preset default -R "X86Mmu|X86Walker" --output-on-failure && python3 scripts/check_include_dag.py --verbose && clang-format --dry-run --Werror src/core/arch/x86_64/x86_page_table_walker.{hpp,cpp} src/core/arch/x86_64/x86_mmu.{hpp,cpp} tests/unit/test_x86_mmu.cpp`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/core/arch/x86_64/x86_page_table_walker.* src/core/arch/x86_64/x86_mmu.* src/core/CMakeLists.txt tests/unit/test_x86_mmu.cpp tests/CMakeLists.txt
git commit -m "feat(core): add 4-level x86_64 page table walker and multi-segment-safe X86Mmu"
```

---

### Task 3: IDT64 `X86Trap`, `IRETQ`, `SYSCALL`/`SYSRET` & `X86RuntimeHelpers`

**Files:**
- Create: `src/core/arch/x86_64/x86_trap.hpp`
- Create: `src/core/arch/x86_64/x86_trap.cpp`
- Create: `src/core/arch/x86_64/x86_runtime_helpers.hpp`
- Create: `src/core/arch/x86_64/x86_runtime_helpers.cpp`
- Modify: `src/core/CMakeLists.txt` (register `x86_trap.cpp`, `x86_runtime_helpers.cpp`)
- Modify: `tests/unit/test_x86_core.cpp`

**Interfaces:**
- Consumes: `X86SysRegBank`, `X86Flags`, `X86Mmu`, `IoPortSpace`, `JitSlowPathHelpers`.
- Produces:
  - `src/core/arch/x86_64/x86_trap.hpp`:
    - `constexpr uint64_t PackX86TrapCode(uint8_t vector, bool has_error_code, uint32_t error_code = 0) noexcept` + `UnpackX86TrapVector`, `UnpackX86TrapHasErrorCode`, `UnpackX86TrapErrorCode`.
    - `constexpr TrapCause MakeX86Exception(X86Exception vec, bool has_err = false, uint32_t err = 0, Addr cr2 = 0) noexcept`.
    - `bool DeliverX86Trap(CpuState& cpu, X86SysRegBank& sysregs, X86Mmu& mmu, const TrapCause& trap) noexcept;` (64-bit IDT gate lookup, DPL check for software `INT n`, `TSS64.IST` / `TSS64.RSP0` stack switch, 16-byte stack align, pushes `SS/RSP/RFLAGS/CS/RIP/[err]`, sets `CR2` on `#PF`, clears `IF` on Interrupt Gate `0xE`, updates `CPL`/`CS`/`RIP`, syncs `SoftTlb`; escalates nested fault to `#DF(0)` and triple-fault returns `false`).
    - `bool ExecuteX86Iretq(CpuState& cpu, X86SysRegBank& sysregs, X86Mmu& mmu) noexcept;` (pops `RIP/CS/RFLAGS/RSP/SS`, validates canonical `RIP` and CPL transition, masks privileged `RFLAGS` bits when returning to CPL 3, updates `SoftTlb`).
    - `bool ExecuteX86Syscall(CpuState& cpu, X86SysRegBank& sysregs, X86Mmu& mmu, Addr next_rip) noexcept;` (checks `EFER.SCE`, saves `RCX = next_rip`, `R11 = materialized RFLAGS`, masks `RFLAGS &= ~SFMASK`, loads `CS`/`SS` from `STAR[47:32]`, sets `CPL = 0`, `RIP = LSTAR`, syncs `SoftTlb`).
    - `bool ExecuteX86Sysret(CpuState& cpu, X86SysRegBank& sysregs, X86Mmu& mmu, bool is_64bit) noexcept;` (CPL 0 check, validates `IsCanonicalX86Addr(RCX)` **BEFORE** dropping to CPL 3 — raising `#GP(0)` at CPL 0 on non-canonical `RCX`! — restores `RIP = RCX`, `RFLAGS = (R11 & 0x3C7FD7) | 2`, loads `CS`/`SS` from `STAR[63:48]`, sets `CPL = 3`, syncs `SoftTlb`).
  - `src/core/arch/x86_64/x86_runtime_helpers.hpp`:
    - `struct X86RuntimeEnv` (bound to `CpuState::machine_ptr`: `sysregs`, `mmu`, `tlb`, `bus`, `io_ports`, `mmio_amo_mutex`, `stats`, `stop_requested`, `hlt_requested`, `gdb_watch_info`, `tsc_source`, plus `on_flush_*` / `on_priv_change` / `on_code_page_write` hooks matching `A64RuntimeEnv`).
    - `struct X86HelperTable` + `MakeDefaultX86Helpers()` exposing C-ABI helpers: `load_slow`, `store_slow`, `load_ss_slow`, `store_ss_slow`, `compute_rflags`, `eval_cond`, `div_u64`, `div_s64`, `mul_128`, `atomic_rmw`, `cmpxchg`, `cmpxchg16b`, `rep_string`, `io_in`, `io_out`, `cpuid`, `rdmsr`, `wrmsr`, `read_cr`, `write_cr`, `rdtsc`, `invlpg`, `syscall`, `sysret`, `iretq`, `hlt`, `lgdt_lidt`, `ltr_lldt`, `load_seg`, `swapgs`, `trap`.

- [ ] **Step 1: Write failing unit tests in `tests/unit/test_x86_core.cpp`**

Add `X86TrapTest.Idt64Ring3To0IstIretqSyscallSysretAndNonCanonicalSysret` (pins Review Focus #5):
- Build a 64-bit IDT + TSS64 (`RSP0`, `IST1`) in guest DRAM; verify Ring 3 `#PF` switches to `TSS.RSP0`, pushes 6-qword frame, sets `CR2`, clears `IF` on Interrupt Gate, and `ExecuteX86Iretq` restores Ring 3 `RIP`/`RSP`/`RFLAGS`/`CS`/`SS`.
- Verify IST vector uses `TSS.IST[1]` even when already in Ring 0.
- Verify `SYSCALL` → `SYSRET` round-trip preserves `RCX`/`R11`, applies `SFMASK`, switches `CPL` `3→0→3`, and verify `SYSRET` with non-canonical `RCX = 0x0000'8000'0000'0000ULL` raises `#GP(0)` while **`sysregs.Cpl() == 0`**!
- Verify `HelperX86IoIn` / `HelperX86IoOut` dispatch cleanly through `X86RuntimeEnv::io_ports` and enforce CPL 0 / IOPL (`#GP(0)` at CPL 3 with IOPL 0).

- [ ] **Step 2: Run build to verify RED**

Run: `cmake --build --preset default --target prism_core_tests`
Expected: FAIL to compile (`x86_trap.hpp` / `x86_runtime_helpers.hpp` not found).

- [ ] **Step 3: Implement `x86_trap.{hpp,cpp}`, `x86_runtime_helpers.{hpp,cpp}` and add to `src/core/CMakeLists.txt`**

- [ ] **Step 4: Build, run tests, check DAG & formatting**

Run: `cmake --build --preset default --target prism_core_tests --parallel && ctest --preset default -R "X86" --output-on-failure && python3 scripts/check_include_dag.py --verbose && clang-format --dry-run --Werror src/core/arch/x86_64/x86_trap.{hpp,cpp} src/core/arch/x86_64/x86_runtime_helpers.{hpp,cpp} tests/unit/test_x86_core.cpp`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/core/arch/x86_64/x86_trap.* src/core/arch/x86_64/x86_runtime_helpers.* src/core/CMakeLists.txt tests/unit/test_x86_core.cpp
git commit -m "feat(core): add x86_64 IDT64 trap delivery, SYSCALL/SYSRET, and C-ABI runtime helpers"
```

---

### Task 4: Table-Driven Variable-Length `X86Decoder` & Test Assembler `tests/common/x86_asm.hpp`

**Files:**
- Create: `src/jit/frontend/x86_64/x86_decoder.hpp`
- Create: `src/jit/frontend/x86_64/x86_decoder.cpp`
- Modify: `src/jit/CMakeLists.txt` (register `frontend/x86_64/x86_decoder.cpp`)
- Create: `tests/common/x86_asm.hpp`
- Create: `tests/unit/test_x86_frontend.cpp`
- Modify: `tests/CMakeLists.txt` (add `unit/test_x86_frontend.cpp` to `prism_jit_tests`)

**Interfaces:**
- Consumes: `src/core/arch/x86_64/x86_defs.hpp` (`X86ExecMode`, `X86Gpr`, `X86Seg`).
- Produces:
  - `src/jit/frontend/x86_64/x86_decoder.hpp`:
    - `enum class X86DecodeStatus : uint8_t { OK = 0, NEED_MORE_BYTES = 1, TOO_LONG_GP = 2, INVALID_UD = 3 };`
    - `enum class X86OpcodeMap : uint8_t { ONE_BYTE = 0, TWO_BYTE_0F = 1, THREE_BYTE_0F38 = 2, THREE_BYTE_0F3A = 3 };`
    - `enum class X86OpKind : uint16_t` (clean semantic opcode enum covering all Phase 1 integer/ALU/branch/string/bitmanip/atomic/system instructions — structured by group so Phase 2 FP/SIMD/x87 and Phase 4 trampoline append cleanly).
    - `struct X86DecodedInsn`: `status`, `op`, `map`, `opcode`, `length` (`1..15`), `op_size` (`1/2/4/8`), `addr_size` (`2/4/8`), `prefixes` (`lock`, `rep`, `repne`, `p66`, `p67`, `seg_override`, `has_rex`, `rex_w/r/x/b`), `has_modrm`, `modrm_mod`, `reg` (`0..15`), `rm` (`0..15`), `is_mem`, `is_rip_rel`, `has_base`, `has_index`, `mem_base` (`0..15`), `mem_index` (`0..15`), `mem_scale` (`1/2/4/8`), `disp` (`int64_t`), `imm` (`uint64_t`), `imm2` (`uint64_t`), `cc` (`0..15`).
    - `X86DecodedInsn DecodeX86Insn(const uint8_t* bytes, size_t max_len, X86ExecMode mode = X86ExecMode::LONG_64) noexcept;`
  - `tests/common/x86_asm.hpp`:
    - Compact fluent `X86Asm` byte-vector emitter (`MovRegReg`, `MovRegImm64`, `Add`, `Sub`, `Cmp`, `Test`, `JccRel32`, `JmpRel32`, `CallRel32`, `Ret`, `Push`, `Pop`, `LoadMem`, `StoreMem`, `Syscall`, `Int`, `Iretq`, `Hlt`, `Nop`, etc.) for writing readable Phase 1–5 unit/diff/bare-metal tests.

- [ ] **Step 1: Write failing unit tests in `tests/unit/test_x86_frontend.cpp` and register in `tests/CMakeLists.txt`**

Add `X86DecoderTest.PrefixesRexModRmSibRipRelLimitsAndOpcodeMaps` (pins Review Focus #2 & #3):
- Verify 1-byte (`NOP`, `RET`, `PUSH/POP`, `MOV reg, imm64`), 2-byte (`0F 84` `JZ rel32`, `0F AF` `IMUL`, `0F B6/BE` `MOVZX/MOVSX`, `0F 4x` `CMOVcc`, `0F 9x` `SETcc`, `0F B1` `CMPXCHG`, `0F C1` `XADD`, `0F 05` `SYSCALL`, `0F A2` `CPUID`, `0F 30/32` `WRMSR/RDMSR`, `0F 20/22` `MOV CR*`, `0F 01` `LGDT/LIDT/SWAPGS/STAC/CLAC/RDTSCP`), and 3-byte (`0F 38 F0/F1` `MOVBE`, `F3 0F B8` `POPCNT`) decode with exact lengths, operands, and `op_size`.
- Verify `ModR/M` + `SIB` (`[R12 + R13*8 + disp32]`, `[RIP + disp32]`, `[disp32]` SIB `base=5, mod=0`, `R8..R15` via `REX.R/X/B`).
- Verify Review Focus #3: `REX = 0x40` sets `has_rex = true` so 8-bit `reg/rm` `4..7` decode as `SPL/BPL/SIL/DIL`, whereas without `REX` `has_rex = false` (`AH/CH/DH/BH`).
- Verify Review Focus #2: truncated buffer returns `NEED_MORE_BYTES` (never reads past `max_len`), 16-byte instruction (e.g. 15× `0x66` + `0x90`) returns `TOO_LONG_GP`, and unimplemented/invalid opcode (`0x06`, `0x0F 0x0B` `UD2` vs invalid) returns `INVALID_UD` / `UD2`.

- [ ] **Step 2: Run build to verify RED**

Run: `cmake --build --preset default --target prism_jit_tests`
Expected: FAIL to compile (`x86_decoder.hpp` not found).

- [ ] **Step 3: Implement `x86_decoder.{hpp,cpp}` and `tests/common/x86_asm.hpp`, register in `src/jit/CMakeLists.txt`**

- [ ] **Step 4: Build, run tests, check DAG & formatting**

Run: `cmake --build --preset default --target prism_jit_tests --parallel && ctest --preset default -R "X86DecoderTest" --output-on-failure && python3 scripts/check_include_dag.py --verbose && clang-format --dry-run --Werror src/jit/frontend/x86_64/x86_decoder.{hpp,cpp} tests/common/x86_asm.hpp tests/unit/test_x86_frontend.cpp`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/jit/frontend/x86_64/x86_decoder.* src/jit/CMakeLists.txt tests/common/x86_asm.hpp tests/unit/test_x86_frontend.cpp tests/CMakeLists.txt
git commit -m "feat(jit): add table-driven variable-length x86_64 decoder and test assembler"
```

---

### Task 5: `X86Translator` Core Driver, Lazy-CC Fusion & Integer ALU / Atomics (`trans_x86_alu.cpp`)

**Files:**
- Create: `src/jit/frontend/x86_64/x86_translator.hpp`
- Create: `src/jit/frontend/x86_64/x86_translator_internal.hpp`
- Create: `src/jit/frontend/x86_64/x86_translator.cpp`
- Create: `src/jit/frontend/x86_64/trans_x86_alu.cpp`
- Modify: `src/jit/CMakeLists.txt` (register `x86_translator.cpp`, `trans_x86_alu.cpp`)
- Modify: `tests/unit/test_x86_frontend.cpp`

**Interfaces:**
- Consumes: `X86Decoder`, `X86HelperTable`, `X86Mmu::FetchBytes`, `IrBuilder`, `OptimizeIr`, `VerifyIr`.
- Produces:
  - `src/jit/frontend/x86_64/x86_translator.hpp`:
    - `class X86Translator` (mirrors `A64Translator`: `TranslateBlock(const CpuState&, const X86SysRegBank&, X86Mmu&, Addr start_pc, const std::unordered_set<Addr>* breakpoints, uint32_t max_insns_override, X86TbSpecFlags spec)` + live-capture overload; sets `IrBlock::gpr0_is_zero = false`; stops before any instruction that would cross a 4 KiB page boundary unless `spec.straddle == true` which caps `max_insns = 1`).
  - `src/jit/frontend/x86_64/x86_translator_internal.hpp`:
    - `struct X86TransCtx`:
      - Partial-register helpers `ReadGpr(reg, size, has_rex)` / `WriteGpr(reg, val, size, has_rex)` (enforcing 32-bit zero-extension and 8/16-bit upper-bit preservation, plus `AH/CH/DH/BH` bit `[15:8]` extract/insert when `!has_rex && size == 1 && reg >= 4`).
      - Effective-address builder `ComputeEa(const X86DecodedInsn&, Addr next_rip, bool& is_ss_seg_out)` (inline `FS:`/`GS:` base addition via `EmitReadCpuU64(x86_slot::kFsBase / kGsBase)`, `RIP`-relative, `SIB` scaled index, 32-bit `0x67` address-size truncation).
      - Lazy-CC state tracker (`SetLazyCc`, `FlushLazyCc`, `InvalidateLazyCc`, `TryFuseCond(uint8_t cc, ...)` returning inline `BRANCH_COND`/`SET_COND` operands when `live_cc_op` matches `SUB/CMP/LOGIC/TEST/ADD`, else flushing and calling `helpers.eval_cond` with `CallHelperEffect::CLOBBER_ALL`).
      - `EmitLoadMem` / `EmitStoreMem` (inline `GUEST_LOAD`/`GUEST_STORE` for standard non-SS/non-LOCK scalar accesses, slow-path helper for `SS`-segment canonical `#SS` accuracy when needed or unified canonical check in slow path).
  - `src/jit/frontend/x86_64/trans_x86_alu.cpp`:
    - `bool TranslateX86Alu(X86TransCtx& ctx, const X86DecodedInsn& insn)` covering `MOV`/`MOVZX`/`MOVSX`/`MOVSXD`/`LEA`/`XCHG`/`BSWAP`/`CBW`/`CWDE`/`CDQE`/`CWD`/`CDQ`/`CQO`, `ADD`/`ADC`/`SUB`/`SBB`/`AND`/`OR`/`XOR`/`CMP`/`TEST`/`INC`/`DEC`/`NEG`/`NOT`, shifts/rotates (`SHL`/`SHR`/`SAR`/`ROL`/`ROR`/`RCL`/`RCR`/`SHLD`/`SHRD` with zero-count flag preservation!), `MUL`/`IMUL`/`DIV`/`IDIV`, bit ops (`BT`/`BTS`/`BTR`/`BTC`/`BSF`/`BSR`/`POPCNT`/`TZCNT`/`LZCNT`), `PUSH`/`POP`, and `LOCK` atomics (`XADD`/`CMPXCHG`/`CMPXCHG8B`/`CMPXCHG16B` + `LOCK` ALU).

- [ ] **Step 1: Write failing unit tests in `tests/unit/test_x86_frontend.cpp`**

Add `X86TranslatorAluTest.PartialRegsLazyCcDceShiftsMulDivBitOpsAndLockAtomics` (pins Review Focus #3 & #4):
- Translate and execute (via `RunIrBlock`) sequences testing:
  - 32-bit zero-extension (`MOV EAX, 0x12345678` clears upper 32 bits of `RAX`), 16-bit/8-bit preservation (`MOV AX, ...`, `MOV AL, ...`, `MOV AH, ...`, `REX MOV SIL, ...`).
  - Back-to-back ALU ops (`ADD` → `SUB` → `XOR`) verify `VerifyIr` passes and dead intermediate lazy-CC writes are eliminated from emitted IR!
  - `INC`/`DEC` preserve prior `CF`; zero-count `SHL RAX, CL` (`CL = 0` and `CL = 64`) leaves `RFLAGS` untouched.
  - `MUL`/`IMUL` (64×64→128 in `RDX:RAX`), `DIV`/`IDIV` (plus divide-by-zero `#DE`), `BSF`/`BSR`/`BT*`/`POPCNT`/`BSWAP`, `PUSH`/`POP`, and `LOCK XADD`/`CMPXCHG`/`CMPXCHG16B` (checking `CallHelperEffect::CLOBBER_ALL` on flag/slot-touching helpers).

- [ ] **Step 2: Run build to verify RED**

Run: `cmake --build --preset default --target prism_jit_tests`
Expected: FAIL to compile (`x86_translator.hpp` not found).

- [ ] **Step 3: Implement `x86_translator.{hpp,cpp}`, `x86_translator_internal.hpp`, `trans_x86_alu.cpp` and register in `src/jit/CMakeLists.txt`**

- [ ] **Step 4: Build, run tests, check DAG & formatting**

Run: `cmake --build --preset default --target prism_jit_tests --parallel && ctest --preset default -R "X86DecoderTest|X86Translator" --output-on-failure && python3 scripts/check_include_dag.py --verbose && clang-format --dry-run --Werror src/jit/frontend/x86_64/x86_translator*.{hpp,cpp} src/jit/frontend/x86_64/trans_x86_alu.cpp tests/unit/test_x86_frontend.cpp`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/jit/frontend/x86_64/x86_translator* src/jit/frontend/x86_64/trans_x86_alu.cpp src/jit/CMakeLists.txt tests/unit/test_x86_frontend.cpp
git commit -m "feat(jit): add x86_64 translator driver, lazy-CC fusion, and integer ALU/atomics lowering"
```

---

### Task 6: Control Flow, String Ops & System Translators (`trans_x86_ctrl.cpp`, `trans_x86_sys.cpp`)

**Files:**
- Create: `src/jit/frontend/x86_64/trans_x86_ctrl.cpp`
- Create: `src/jit/frontend/x86_64/trans_x86_sys.cpp`
- Modify: `src/jit/frontend/x86_64/x86_translator.cpp` (wire `TranslateX86Ctrl` and `TranslateX86Sys`)
- Modify: `src/jit/CMakeLists.txt` (register `trans_x86_ctrl.cpp`, `trans_x86_sys.cpp`)
- Modify: `tests/unit/test_x86_frontend.cpp`

**Interfaces:**
- Consumes: `X86TransCtx`, `X86HelperTable`.
- Produces:
  - `bool TranslateX86Ctrl(X86TransCtx& ctx, const X86DecodedInsn& insn)`:
    - `JMP` (rel8/rel32 → `EXIT_DIRECT`, r/m64 → `EXIT_INDIRECT`), `Jcc` (rel8/rel32 with in-block lazy-CC fusion into `BRANCH_COND` + `EXIT_DIRECT` on both slots!), `JRCXZ`/`JECXZ`, `LOOP`/`LOOPE`/`LOOPNE`, `CALL` (rel32 & r/m64 pushing `next_rip`), `RET` (`imm16` optional pop + `EXIT_INDIRECT`), `LEAVE`, `CMOVcc`, `SETcc` (both using lazy-CC fusion), `NOP`/multi-byte `NOP`, `CLC`/`STC`/`CMC`/`CLD`/`STD`/`LAHF`/`SAHF`/`PUSHF`/`POPF`, and `MOVS`/`STOS`/`LODS`/`CMPS`/`SCAS` (`REP`/`REPE`/`REPNE` via `helpers.rep_string` with bounded chunking so `REP MOVSB`/`REP STOSB` is fast and preemptible).
  - `bool TranslateX86Sys(X86TransCtx& ctx, const X86DecodedInsn& insn)`:
    - `SYSCALL`/`SYSRET`, `INT n`/`INT3`/`IRETQ`, `CLI`/`STI` (CPL 0 / IOPL check + `kIrqStateChanged` budget yield on `STI`!), `HLT` (CPL 0 check + `hlt_requested` + `EXIT_DIRECT`), `PAUSE`, `UD2`, `MOV CR*`/`MOV DR*` (CPL 0 check), `RDMSR`/`WRMSR` (CPL 0 check), `CPUID`, `RDTSC`/`RDTSCP`, `IN`/`OUT`/`INS`/`OUTS`, `INVLPG`, `SWAPGS`, `STAC`/`CLAC` (CPL 0 + `CR4.SMAP` check + O(1) `SoftTlb` bank switch!), `LGDT`/`LIDT`/`SGDT`/`SIDT`/`LTR`/`STR`/`LLDT`/`SLDT`/`LAR`/`LSL`/`VERR`/`VERW`, `RDFSBASE`/`RDGSBASE`/`WRFSBASE`/`WRGSBASE` (inline `READ_CPU_U64`/`WRITE_CPU_U64` gated on `spec.fsgsbase_en`!), `LFENCE`/`SFENCE`/`MFENCE` (`IrOp::FENCE`), `CLFLUSH`/`CLFLUSHOPT`.

- [ ] **Step 1: Write failing unit tests in `tests/unit/test_x86_frontend.cpp`**

Add `X86TranslatorCtrlSysTest.FusedJccCmovSetccCallRetRepStringsAndSysOps` (pins Review Focus #4 & #5):
- Verify `CMP RAX, RBX; JGE target` fuses into inline `BRANCH_COND` with zero `CALL_HELPER` instructions in the resulting `IrBlock`!
- Verify `CALL`/`RET`/`LEAVE`, `CMOVcc`/`SETcc`, `REP MOVSB`/`REP STOSQ`/`REPE CMPSB`/`REPNE SCASB` (both `DF=0` forward and `DF=1` backward).
- Verify `RDFSBASE`/`WRGSBASE` inline lowering (and `#UD` when `CR4.FSGSBASE == 0`), `SWAPGS`, `STAC`/`CLAC` O(1) `SoftTlb` bank toggle, `IN`/`OUT` through `IoPortSpace`, `CPUID`, `RDMSR`/`WRMSR`, `SYSCALL`/`SYSRET`, and `HLT` CPL 3 `#GP(0)` trap.

- [ ] **Step 2: Run build to verify RED**

Run: `cmake --build --preset default --target prism_jit_tests && ctest --preset default -R "X86TranslatorCtrlSysTest" --output-on-failure`
Expected: FAIL (`TranslateX86Ctrl` / `TranslateX86Sys` not yet wired; instructions trap `#UD`).

- [ ] **Step 3: Implement `trans_x86_ctrl.cpp`, `trans_x86_sys.cpp`, wire into `x86_translator.cpp` and `src/jit/CMakeLists.txt`**

- [ ] **Step 4: Build, run tests, check DAG & formatting**

Run: `cmake --build --preset default --target prism_jit_tests --parallel && ctest --preset default -R "X86" --output-on-failure && python3 scripts/check_include_dag.py --verbose && clang-format --dry-run --Werror src/jit/frontend/x86_64/trans_x86_{ctrl,sys}.cpp src/jit/frontend/x86_64/x86_translator.cpp tests/unit/test_x86_frontend.cpp`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/jit/frontend/x86_64/trans_x86_ctrl.cpp src/jit/frontend/x86_64/trans_x86_sys.cpp src/jit/frontend/x86_64/x86_translator.cpp src/jit/CMakeLists.txt tests/unit/test_x86_frontend.cpp
git commit -m "feat(jit): add x86_64 control-flow, string, and system instruction translators"
```

---

### Task 7: `X86Cpu` (`ArchCpu` Plugin) & Bare-Metal `EM_X86_64` ELF64 Execution Tests

**Files:**
- Create: `src/machine/arch/x86_64/x86_cpu.hpp`
- Create: `src/machine/arch/x86_64/x86_cpu.cpp`
- Modify: `src/machine/CMakeLists.txt` (register `arch/x86_64/x86_cpu.cpp`)
- Create: `tests/unit/test_x86_baremetal.cpp`
- Modify: `tests/CMakeLists.txt` (add `unit/test_x86_baremetal.cpp` to `prism_machine_tests`)

**Interfaces:**
- Consumes: `ArchCpu`, `X86SysRegBank`, `X86Mmu`, `X86Translator`, `X86RuntimeEnv`, `X86ApicTarget`, `IoPortSpace`, `LoadElf64`.
- Produces:
  - `src/machine/arch/x86_64/x86_cpu.hpp`:
    - `class X86Cpu final : public ArchCpu`:
      - Constructor: `(AddressSpace& bus, SoftTlb& tlb, uint32_t cpu_id, IoPortSpace* io_ports = nullptr, std::function<void(uint64_t)> on_code_page_write = {}, bool smp_mode = false, std::function<uint64_t()> tsc_source = {}, X86ApicTarget* apic_target = nullptr)`.
      - `Arch() == GuestArch::X86_64`, `ActivePrivBank(cpu)` (`CR0.PG==0` → `MACHINE`, `CPL==3` → `USER`, `CPL==0` → `SUPERVISOR`), `GdbPcRegNum() == 16U` (basic core regs `RAX..R15`, `RIP`, `EFLAGS` stub ready for full Phase 5 GDB Target XML).
      - `PrepareTbFetch(...)`: translates page 0; if `(pc & kPageMask) > (kPageSize - 15U)`, peeks page 0 bytes with `DecodeX86Insn` — ONLY when `NEED_MORE_BYTES` does it translate `(pc & ~kPageMask) + kPageSize` into `phys_page1`, set `is_straddle = true`, and pack `kTbSpecFlagStraddle` into `spec_flags`!
      - `ResetToBoot(ctx, boot, is_warm_reboot)`: reads `boot.arch_boot_args` (`[0]=boot_params_addr` → `RSI`, `[1]=boot_cr3`, `[2]=boot_gdt_base`, `[3]=boot_flags`), sets `RIP = boot.entry_pc`, handles `boot.secondary_start_off` (parks AP in `WAIT_FOR_SIPI` powered-off state via `RequestSipi` / `ConsumePendingPowerOn` ready for Phase 4!).
      - `DeliverPendingTrap`, `DeliverPendingIrq` (delegating to `apic_target_` when `IF=1` or NMI), `SnapshotWfiWakeMask` / `ComputeNextTimerDeadline` (for `HLT` + Phase 3 LAPIC Timer).

- [ ] **Step 1: Write failing bare-metal tests in `tests/unit/test_x86_baremetal.cpp` and register in `tests/CMakeLists.txt`**

Add `X86BareMetalTest` running real `EM_X86_64` code under **both** `JitExecutionEngine` and `IrInterpExecutionEngine`:
1. `BareMetalElf64ComputeAndIoPortOutput`: loads a real `EM_X86_64` ELF64 into `AddressSpace(0x0, 4 MiB)`, computes Fibonacci + string copy + `OUT 0x3F8, AL` to a stub `IoPortDevice`, halts cleanly via `HLT`, and verifies exact serial bytes and registers.
2. `PagingRing3SyscallSysretAndDemandPageFault`: builds 4-level page tables, enters Ring 3 via `IRETQ`, triggers a demand `#PF` (handler maps page & `INVLPG` & `IRETQ`), invokes `SYSCALL` → `SYSRET`, and verifies clean Ring 0/3 transitions.
3. `CrossPageStraddleTbAndSelfModifyingCode` (pins Review Focus #2): places a 7-byte instruction starting at `0x10FFB` straddling into `0x11000` (and another ending cleanly at `0x10FFF` with `0x11000` unmapped), executes under JIT, then overwrites the straddling instruction in place (SMC) and verifies clean invalidation & re-execution!

- [ ] **Step 2: Run build to verify RED**

Run: `cmake --build --preset default --target prism_machine_tests`
Expected: FAIL to compile (`machine/arch/x86_64/x86_cpu.hpp` not found).

- [ ] **Step 3: Implement `src/machine/arch/x86_64/x86_cpu.{hpp,cpp}` and register in `src/machine/CMakeLists.txt`**

- [ ] **Step 4: Build, run tests, check DAG & formatting**

Run: `cmake --build --preset default --target prism_machine_tests --parallel && ctest --preset default -R "X86BareMetalTest" --output-on-failure && python3 scripts/check_include_dag.py --verbose && clang-format --dry-run --Werror src/machine/arch/x86_64/x86_cpu.{hpp,cpp} tests/unit/test_x86_baremetal.cpp`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/machine/arch/x86_64/x86_cpu.* src/machine/CMakeLists.txt tests/unit/test_x86_baremetal.cpp tests/CMakeLists.txt
git commit -m "feat(machine): add X86Cpu ArchCpu plugin and bare-metal EM_X86_64 execution tests"
```

---

### Task 8: `ir-interp` vs. Native JIT Differential Suite (`test_x86_ir_vs_jit.cpp`) & Full Phase 1 Quality Gate

**Files:**
- Create: `tests/diff/test_x86_ir_vs_jit.cpp`
- Modify: `tests/CMakeLists.txt` (add `diff/test_x86_ir_vs_jit.cpp` to `prism_diff_tests`)
- Modify (Phase 0 minor comment polish): `src/jit/backend/tb_types.hpp:32-36` (tighten `~0ULL` canonicality wording), `src/machine/boot/elf_loader.{hpp,cpp}` (multi-arch header doc + multi-segment error text), `src/core/arch/aarch64/a64_sysregs.hpp:152-153` (reference `CpuState::arch_u64`), `src/jit/ir/ir_optimizer.cpp:350` (add `static_assert(kNumArchHotU64 <= 32U)`), `tests/unit/test_core.cpp` (add `REAL_16` round-trip check).

**Interfaces:**
- Consumes: `X86Cpu`, `X86Asm`, `CreateJitExecutionEngine`, `CreateIrInterpExecutionEngine`, `MaterializeRflags`.
- Produces:
  - `tests/diff/test_x86_ir_vs_jit.cpp` comparing `ir-interp` vs. native JIT (`ARM64` / `x86_64` host) bit-for-bit across all 16 GPRs, `RIP`, materialized `RFLAGS`, `FS_BASE`/`GS_BASE`, `instret`, and guest DRAM bytes over:
    1. Full 8/16/32/64-bit integer ALU, partial-register zero/upper-bit semantics, REX `SIL/DIL/BPL/SPL` vs `AH/CH/DH/BH` (pins Review Focus #3).
    2. Shifts/rotates (`SHL`/`SHR`/`SAR`/`ROL`/`ROR`/`RCL`/`RCR`/`SHLD`/`SHRD`, including masked count `0`), `INC`/`DEC` preserving `CF`, `ADC`/`SBB`, `MUL`/`IMUL`/`DIV`/`IDIV` (pins Review Focus #4).
    3. Bitmanip (`BT`/`BTS`/`BTR`/`BTC`/`BSF`/`BSR`/`POPCNT`/`TZCNT`/`LZCNT`/`BSWAP`) and `LOCK` atomics (`XADD`/`CMPXCHG`/`CMPXCHG8B`/`CMPXCHG16B`).
    4. Fused and unfused `Jcc`/`CMOVcc`/`SETcc` across all 16 condition codes, `CALL`/`RET`/`LEAVE`, `LOOP`/`JRCXZ`, and `REP MOVSB`/`STOSQ`/`CMPSB`/`SCASB` (`DF=0` and `DF=1`).
    5. `SYSCALL`/`SYSRET`, `INT n`/`IRETQ`, `#DE`/`#PF`/`#GP` traps, `STAC`/`CLAC`, `SWAPGS`, `RDFSBASE`/`WRGSBASE`, and `IN`/`OUT`.

- [ ] **Step 1: Write `tests/diff/test_x86_ir_vs_jit.cpp` and register in `tests/CMakeLists.txt`, plus apply the minor Phase 0 comment/assert polish**

- [ ] **Step 2: Build and run differential tests**

Run: `cmake --build --preset default --target prism_diff_tests --parallel && ctest --preset default -R "X86IrVsJit" --output-on-failure`
Expected: PASS (100% bit-exact parity between `ir-interp` and native JIT on every test).

- [ ] **Step 3: Run full Phase 1 verification gate**

Run:
1. `cmake --build --preset default --parallel`
2. `ctest --preset default --output-on-failure -j 8` (full unsandboxed suite including HVF, GDB, Net, Display, VNC, Diff, and all new `X86*` tests)
3. `python3 scripts/check_include_dag.py --verbose`
4. `python3 -m unittest discover -s tests/scripts`
5. `clang-format --dry-run --Werror` on all new/modified `.hpp`/`.cpp` files.

Expected: 100% CTest PASS, 0 DAG violations, 45/45 script tests PASS, 0 `clang-format` diffs.

- [ ] **Step 4: Commit**

Group into two clean commits:
1. `test(diff): add x86_64 IR-vs-JIT differential verification suite`
2. `docs(core,jit,machine): tighten multi-arch comments and arch_u64 slot static_assert`
