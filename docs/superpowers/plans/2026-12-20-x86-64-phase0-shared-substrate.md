# x86_64 Phase 0 (Long-Term Multi-Arch Shared Substrate) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Refactor `prism`'s shared Layer 0–3 substrate into a genuinely arch-neutral multi-architecture foundation — removing legacy RV64/AArch64 special cases (`CpuFieldId`, single-DRAM `AddressSpace`, `SoftTlb::FlushSv39`, `GuestArch`-branching `ClassifyTbChain`, DTB-centric `CpuBootParams`, RV64-hardcoded CLI defaults) and establishing Layer 0 `IoPortSpace` and `x86_defs.hpp` — so `x86_64` Phases 1–5 (and any future 4th guest ISA or `x86_64` KVM backend) plug in with zero architectural debt.

**Architecture:** Six clean substrate pillars respecting `prism`'s 6-module / 4-layer include DAG (`core` ← `jit`/`host`/`debug` ← `hw` ← `machine` ← `main.cpp`):
1. Replace per-arch `CpuState` hot fields & `CpuFieldId` switches with an arch-neutral 16-slot `CpuState::arch_u64[16]` bank (AArch64 migrated to typed accessors in `a64_defs.hpp`, x86_64 mapped in `x86_defs.hpp`).
2. Generalize `AddressSpace` to up to `kMaxDramSegments = 4` disjoint DRAM segments (segment 0 inline fast path preserved) with unified `DramSegments()` iteration for hypervisor mapping.
3. Add first-class Layer 0 `IoPortDevice` + `IoPortSpace` (`0x0000..0xFFFF`) mirroring `Device` + `AddressSpace`.
4. Rename `SoftTlb::FlushSv39*` → `FlushPaged*` and eliminate `GuestArch` branching in `ClassifyTbChain()` via universal Layer 0 `kTbSpecFlagStraddle = uint32_t{1} << 31` + `phys_page1 != kInvalidPhysPage`.
5. Generalize `PlatformBootInfo` / `CpuBootParams` (`boot_args[4]`) and centralize per-arch defaults (`DefaultBoardKindForArch`, `DefaultIsaForArch`) alongside `BoardKind::Q35` and `EM_X86_64` ELF64 loading.
6. Establish `src/core/arch/x86_64/x86_defs.hpp` and verify multi-arch isolation gates under `check_include_dag.py` and sanitizers.

**Tech Stack:** C++20, CMake + Ninja (`CMakePresets.json`), GoogleTest (`ctest`), Python 3 (`scripts/check_include_dag.py`), `clang-format`.

**Spec:** [docs/superpowers/specs/2026-12-20-x86-64-support-design.md](file:///Users/by291/devel/cpp/prism-rv/docs/superpowers/specs/2026-12-20-x86-64-support-design.md)

## Global Constraints

- Zero new third-party dependencies in `vcpkg.json`.
- `CpuState` remains strictly standard-layout, trivially copyable, `offsetof(CpuState, gpr) == 0`, `sizeof(CpuState) <= 4096`, with zero union type-punning (UBSan/TSan clean) and zero shift to RV64 fields (`gpr`, `pc`, `fpr`, `fcsr`).
- Strict 4-layer include DAG and sibling arch/board isolation verified by `python3 scripts/check_include_dag.py --verbose`.
- All DRAM and code-page operations remain C++20/TSan-clean (`std::atomic_ref` / `std::atomic`).
- All 478 existing tests plus all new Phase 0 tests pass under `default` (and `asan-ubsan` sanity check), plus `clang-format --dry-run --Werror`.
- This plan covers **Phase 0 only**; Phases 1–5 each get a dedicated plan after the preceding phase lands green.

## Review Focus

1. **Zero arch leakage in `CpuState` & `IrInterpreter`:** Reading/writing every slot `0..15` of `CpuState::arch_u64` via `READ_CPU_U64`/`WRITE_CPU_U64` must pass `VerifyIr` (and reject `slot >= 16`), forward/DCE cleanly in `IrOptimizer`, and produce bit-identical results between `RunIrBlock()` and native JIT code — while all existing AArch64 tests remain 100% green after migrating `PSTATE`/`TPIDR*`/`SP_EL0` onto `arch_u64[0..4]`. (Pinned in Task 1.)
2. **Multi-segment DRAM boundary straddle & code-page isolation:** In `AddressSpace`, an access straddling the end of segment 0 into a PCI hole, straddling from a hole into segment 1, or wrapping `UINT64_MAX` must return `nullptr`/`false`; code-page bitmaps across segments must never alias and `ClearDram()`/`ClearAllCodePages()`/`ClearAllSharedCodePages()` must clear every segment. (Pinned in Task 2.)
3. **16-bit I/O port wraparound, partial-overlap, and RAZ/WI behavior:** In `IoPortSpace`, an access spanning past the end of a registered port range (e.g., 4-byte read at `0x3FE` on `[0x3F8, +8)`), wrapping `0xFFFF` (`port = 0xFFFE, size = 4`), or hitting an unmapped port must never read out of bounds (RAZ on reads, silent drop on writes, `RegisterPort` rejects overlaps/zero/wrapping). (Pinned in Task 3.)
4. **1-byte-aligned odd vs. even `x86_64` PCs & zero-arch-branch straddle chaining:** `ClassifyTbChain()` must classify any `phys_page1 != kInvalidPhysPage` TB (e.g., x86_64 at `0x10FF5`) as `CROSS_PAGE` without inspecting `GuestArch`, mask `kTbSpecFlagStraddle` uniformly, and `LocalVaddrCache`/`JumpCache` must distinguish adjacent odd/even PCs (`0x1000` vs `0x1001`) cleanly. (Pinned in Task 4.)
5. **CLI multi-arch defaults & cross-board rejection:** Passing `--arch x86_64` without `-M` must select `BoardKind::Q35` (and empty default ISA, not `kDefaultRiscv64Isa`); passing mismatched `(arch, board)` or unsupported flags (`--bios`, `--aia`, `--virtio-transport mmio`, `--exec hvf|kvm`) must fail fast in `ValidateBoardConfig()`. (Pinned in Task 5.)

---

### Task 1: Arch-Neutral `CpuState::arch_u64[16]` Hot-Slot Bank & `GuestArch::X86_64`

**Files:**
- Modify: `src/core/types.hpp:29-56`
- Modify: `src/core/cpu/cpu_state.hpp:120-206`
- Modify: `src/core/arch/aarch64/a64_defs.hpp` (add `a64_slot` constants & typed `A64Pstate`/`A64TpidrEl0`/`A64TpidrEl1`/`A64TpidrroEl0`/`A64SpEl0` inline accessors)
- Modify: `src/core/arch/aarch64/{a64_mmu.cpp,a64_sysregs.hpp,a64_sysregs.cpp,a64_trap.cpp}`, `src/jit/frontend/aarch64/trans_a64_sys.cpp`, `src/machine/arch/aarch64/aarch64_cpu.cpp`, `src/machine/accel/accel_execution_engine.cpp` (switch direct `.pstate`/`.tpidr_*`/`.sp_el0` accesses to `A64*(cpu)` accessors and `a64_slot::*`)
- Modify: `src/jit/ir/{ir_builder.hpp,ir_builder.cpp,ir_interpreter.cpp,ir_printer.cpp,ir_verifier.cpp}`
- Modify: `src/jit/backend/{arm64/arm64_lower.cpp,x86_64/x86_64_lower.cpp}`
- Modify (tests migrating AArch64 accessors): `tests/unit/{test_a64_core.cpp,test_a64_frontend.cpp,test_a64_mmu.cpp,test_a64_baremetal.cpp,test_arm_virt_machine.cpp}`, `tests/diff/test_a64_ir_vs_jit.cpp`
- Test: `tests/unit/test_core.cpp`, `tests/unit/test_ir.cpp`

**Interfaces:**
- Produces:
  - `GuestArch::X86_64 = 2`, `GuestArchName(GuestArch::X86_64) == "x86_64"`, `ParseGuestArch("x86_64") == GuestArch::X86_64`.
  - In `src/core/cpu/cpu_state.hpp`:
    - `inline constexpr size_t kNumArchHotU64 = 16;`
    - `uint64_t arch_u64[kNumArchHotU64]{};` inside `CpuState` (replacing individual `pstate`, `tpidr_el0`, `tpidr_el1`, `tpidrro_el0`, `sp_el0` fields; keeping `vreg_hi`, `nzcv`, `fpcr`, `fpsr`, `reservation_value_hi` aligned and `sizeof(CpuState) <= 4096`).
    - `constexpr int32_t CpuArchU64Offset(uint8_t slot) noexcept` returning `static_cast<int32_t>(offsetof(CpuState, arch_u64) + static_cast<size_t>(slot) * sizeof(uint64_t))`.
    - `IrBuilder::EmitReadCpuU64(uint8_t slot)` / `EmitWriteCpuU64(uint8_t slot, IrTemp val)`.
    - `ir_verifier.cpp` checks `inst.subop < kNumArchHotU64`; `ir_printer.cpp` formats `arch_u64[N]`; `ir_interpreter.cpp` executes `temps[inst.dst] = cpu.arch_u64[inst.subop]` / `cpu.arch_u64[inst.subop] = temps[inst.src1]`; `arm64_lower.cpp` and `x86_64_lower.cpp` use `CpuArchU64Offset(inst.subop)`.
  - In `src/core/arch/aarch64/a64_defs.hpp`:
    - `namespace a64_slot { inline constexpr uint8_t kPstate = 0, kTpidrEl0 = 1, kTpidrEl1 = 2, kTpidrroEl0 = 3, kSpEl0 = 4; }`
    - Inline `uint64_t& A64Pstate(CpuState&) noexcept` (+ `const` overload), and likewise `A64TpidrEl0`, `A64TpidrEl1`, `A64TpidrroEl0`, `A64SpEl0`.

- [ ] **Step 1: Write failing unit tests in `tests/unit/test_core.cpp` and `tests/unit/test_ir.cpp`**

- In `tests/unit/test_core.cpp`, add `TEST(CoreTest, X86GuestArchAndArchNeutralHotSlots)`:
  - Assert `GuestArchName(GuestArch::X86_64) == "x86_64"` and `ParseGuestArch("x86_64") == GuestArch::X86_64`.
  - Assert `kNumArchHotU64 == 16U`, `CpuArchU64Offset(0) == static_cast<int32_t>(offsetof(CpuState, arch_u64))`, `CpuArchU64Offset(15) == static_cast<int32_t>(offsetof(CpuState, arch_u64) + 15 * 8)`, and `sizeof(CpuState) <= 4096U`.
- In `tests/unit/test_ir.cpp`, add `TEST(IrTest, ArchNeutralCpuU64SlotsVerifyOptimizeAndJitParity)` (pins Review Focus #1):
  - Verify `VerifyIr()` rejects `READ_CPU_U64` / `WRITE_CPU_U64` with `subop == kNumArchHotU64` (`16`).
  - Build an `IrBlock` writing and reading slots `0..15` (including a dead overwritten write to slot `7` to verify `IrOptimizer` DCE + forwarding).
  - Assert `VerifyIr()` succeeds, `OptimizeIr()` eliminates the dead write, and `RunIrBlock()` matches native `JitBackend::Compile()` + trampoline execution across all 16 `cpu.arch_u64[0..15]` entries.

- [ ] **Step 2: Run build to verify failure**

Run: `cmake --build --preset default --target prism_core_tests prism_jit_tests`
Expected: FAIL to compile (`GuestArch::X86_64`, `kNumArchHotU64`, `CpuArchU64Offset` not declared).

- [ ] **Step 3: Implement `GuestArch::X86_64`, `CpuState::arch_u64[16]`, IR/JIT slot wiring, and migrate AArch64 accessors**

- Update `src/core/types.hpp` and `src/core/cpu/cpu_state.hpp`.
- Update `src/jit/ir/{ir_builder.*,ir_interpreter.cpp,ir_printer.cpp,ir_verifier.cpp}` and `src/jit/backend/{arm64/arm64_lower.cpp,x86_64/x86_64_lower.cpp}` to use `uint8_t slot` (`0..kNumArchHotU64 - 1`) and `CpuArchU64Offset(slot)`.
- Add `a64_slot` and `A64Pstate`/`A64Tpidr*`/`A64SpEl0` accessors to `src/core/arch/aarch64/a64_defs.hpp` and update all AArch64 call sites (including AArch64 unit/diff tests).

- [ ] **Step 4: Build and run full test suite to verify zero AArch64/RV64 regressions**

Run: `cmake --build --preset default --parallel && ctest --preset default --output-on-failure -j 8`
Expected: PASS (all existing 478 + 2 new tests green).

- [ ] **Step 5: Commit**

```bash
git add src/core/ src/jit/ src/machine/ tests/
git commit -m "refactor(core,jit): replace arch-specific CpuFieldId with arch-neutral CpuState::arch_u64 bank"
```

---

### Task 2: Multi-Segment RAM (`DramSegment`) in `AddressSpace` & Multi-Slot Hypervisor Mapping

**Files:**
- Modify: `src/core/mmu/address_space.hpp:118-228`
- Modify: `src/core/mmu/address_space.cpp:137-428`
- Modify: `src/machine/machine.cpp` (iterate `bus.DramSegments()` when calling `hv_vm_->MapMemory(...)`)
- Test: `tests/unit/test_mmu_tlb.cpp`

**Interfaces:**
- Produces on `AddressSpace`:
  - `static constexpr size_t kMaxDramSegments = 4;`
  - `struct DramSegmentView { uint64_t base = 0; uint8_t* host_ptr = nullptr; size_t size = 0; };`
  - `Status AddDramSegment(uint64_t base, size_t size);`
  - `size_t DramSegmentCount() const noexcept;`
  - `DramSegmentView DramSegmentAt(size_t index) const noexcept;`
  - `size_t TotalDramSize() const noexcept;`
  - Backward-compatible `DramBase()` / `DramSize()` returning segment 0's base/size.
- Contract:
  - `AddDramSegment(base, size)` rejects `size == 0`, 64-bit wrap, `segment_count_ >= kMaxDramSegments`, overlap with any existing DRAM segment, or overlap with any already-registered `mmio_regions_` (`ErrorCode::INVALID_ARGUMENT`).
  - `RegisterMmio()` rejects overlap with *any* registered DRAM segment.
  - `DramHostPtr(paddr, len)` checks segment 0 first (inline zero-overhead fast path when `segment_count_ <= 1`), then checks segments `1..segment_count_ - 1`; accesses straddling past a segment boundary return `nullptr`.
  - Code-page tracking (`MarkCodePage`, `UnmarkCodePage`, `MarkSharedCodePage`, `UnmarkSharedCodePage`, `CodePageHartMask`, `IsCodePage`, `ClearAllCodePages`, `ClearAllSharedCodePages`, `ClearDram`) resolves the owning segment and updates its private `code_page_harts_` atomic bitmap; `ClearAll*` and `ClearDram()` iterate all active segments.

- [ ] **Step 1: Write failing unit tests in `tests/unit/test_mmu_tlb.cpp`**

Add `TEST(AddressSpaceTest, MultiSegmentDramRoutingMmioHoleAndCodePages)` (pins Review Focus #2):
- Create `AddressSpace(0x0000'0000ULL, 64 KiB)`, register an MMIO device in the hole `[0x0002'0000, 4 KiB)`, and call `AddDramSegment(0x1'0000'0000ULL, 64 KiB)` and `AddDramSegment(0x2'0000'0000ULL, 16 KiB)`.
- Assert `DramSegmentCount() == 3U`, `DramBase() == 0x0`, `DramSize() == 65536U`, `TotalDramSize() == 147456U`, and `DramSegmentAt(1)` reports `{0x1'0000'0000ULL, non-null, 65536U}`.
- Verify `ReadPhys`/`WritePhys`/`PeekPhys`/`DramHostPtr` work independently across all 3 DRAM segments and the MMIO hole.
- Verify Review Focus #2 (straddle/wrap): `DramHostPtr(0xFFFCULL, 8)`, `DramHostPtr(0xFFFF'FFFCULL, 8)`, `DramHostPtr(UINT64_MAX - 2ULL, 8)` return `nullptr` and `ReadPhys`/`WritePhys` return `false`.
- Verify `AddDramSegment` rejects zero size, wrapping range, segment overlap, MMIO overlap, and exceeding `kMaxDramSegments` (5th segment); `RegisterMmio` rejects overlap with segment 1.
- Verify code-page isolation: `MarkCodePage(0x1'0000'1000ULL, 2)` does not set bits on `0x1000ULL`; `MarkSharedCodePage(0x1'0000'2000ULL)` sets bit 31; `ClearAllCodePages(2)` clears hart 2 across all segments while keeping bit 31; `ClearAllSharedCodePages()` clears bit 31 across all segments; `ClearDram()` zeroes all segments and clears all code-page bits.

- [ ] **Step 2: Run build to verify failure**

Run: `cmake --build --preset default --target prism_mmu_tests`
Expected: FAIL to compile (`AddDramSegment` / `DramSegmentCount` not declared).

- [ ] **Step 3: Implement multi-segment `AddressSpace` and update `Machine::InitPlatform()`**

- Refactor `AddressSpace` internal storage to `struct DramSegment { uint64_t base = 0; AlignedDramBuffer buffer; uint64_t base_page = 0; size_t num_pages = 0; std::unique_ptr<std::atomic<uint32_t>[]> code_page_harts; };` stored in `std::array<DramSegment, kMaxDramSegments>` + `size_t segment_count_ = 0`.
- Update `Machine::InitPlatform()` in `src/machine/machine.cpp` to loop `for (size_t i = 0; i < bus.DramSegmentCount(); ++i)` when mapping DRAM into `hv_vm_`.

- [ ] **Step 4: Build and run tests**

Run: `cmake --build --preset default --target prism_mmu_tests prism_machine_tests --parallel && ctest --preset default -R "AddressSpaceTest|Mmu|Machine" --output-on-failure`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/core/mmu/address_space.hpp src/core/mmu/address_space.cpp src/machine/machine.cpp tests/unit/test_mmu_tlb.cpp
git commit -m "feat(core): generalize AddressSpace to multi-segment DRAM"
```

---

### Task 3: First-Class Layer 0 I/O Port Bus (`IoPortDevice` & `IoPortSpace`)

**Files:**
- Create: `src/core/io_port_device.hpp`
- Create: `src/core/mmu/io_port_space.hpp`
- Create: `src/core/mmu/io_port_space.cpp`
- Modify: `src/core/CMakeLists.txt` (add `mmu/io_port_space.cpp`)
- Test: `tests/unit/test_mmu_tlb.cpp`

**Interfaces:**
- Produces in `src/core/io_port_device.hpp`:
  - `class IoPortDevice`: pure abstract contract mirroring `Device` (`mmio_device.hpp`):
    - `virtual uint32_t ReadPort(uint16_t offset, uint8_t size) = 0;`
    - `virtual uint32_t PeekPort(uint16_t offset, uint8_t size) { return ReadPort(offset, size); }`
    - `virtual void WritePort(uint16_t offset, uint8_t size, uint32_t value) = 0;`
    - `virtual void Reset() = 0;`
- Produces in `src/core/mmu/io_port_space.hpp`:
  - `class IoPortSpace`:
    - `Status RegisterPortRange(uint16_t base, uint32_t count, IoPortDevice* dev);` (rejects `dev == nullptr`, `count == 0`, `uint32_t(base) + count > 0x10000U`, or overlap with an existing range; maintains sorted disjoint table).
    - `uint32_t Read(uint16_t port, uint8_t size);` (accepts `size` in `{1, 2, 4}`; returns all-ones `static_cast<uint32_t>(WidthMask(size))` — `0xFF`/`0xFFFF`/`0xFFFFFFFF` — on unmapped, out-of-range, straddling, or wrapping ports, matching standard x86 floating bus semantics expected by Linux PCI/ISA/UART probes; returns `0` on invalid widths outside `{1, 2, 4}`).
    - `uint32_t Peek(uint16_t port, uint8_t size) const;` (dispatches `PeekPort` side-effect-free).
    - `void Write(uint16_t port, uint8_t size, uint32_t value);` (silently drops writes to unmapped/straddling/invalid-size ports).
    - `bool IsPortMapped(uint16_t port, uint8_t size) const noexcept;`
    - `void ResetAll();`

- [ ] **Step 1: Write failing unit tests in `tests/unit/test_mmu_tlb.cpp`**

Add `TEST(IoPortSpaceTest, DisjointRegistrationDispatchBoundsAndUnmappedSemantics)` (pins Review Focus #3):
- Register two stub `IoPortDevice`s at `[0x03F8, +8)` (COM1) and `[0x0CF8, +8)` (PCI).
- Verify 1/2/4-byte `Write`/`Read`/`Peek` route with exact relative `offset` and width masking, and `Peek` does not trigger side-effect counter.
- Verify unmapped port reads return `0xFF` (size 1), `0xFFFF` (size 2), `0xFFFFFFFF` (size 4), and unmapped writes are ignored.
- Verify Review Focus #3: straddling 4-byte read/write at `0x03FE` (spans past `0x03FF`) returns `0xFFFFFFFF` without calling the device; wrapping 4-byte read at `0xFFFE` returns `0xFFFFFFFF`; invalid size `3` or `8` returns `0` without calling any device.
- Verify `RegisterPortRange` rejects `nullptr`, `count == 0`, `base = 0xFFFC, count = 8` (past `0x10000`), and overlapping ranges.

- [ ] **Step 2: Run build to verify failure**

Run: `cmake --build --preset default --target prism_mmu_tests`
Expected: FAIL to compile (`core/mmu/io_port_space.hpp` not found).

- [ ] **Step 3: Implement `io_port_device.hpp` and `io_port_space.{hpp,cpp}` and add to `src/core/CMakeLists.txt`**

- Keep `io_port_device.hpp` in `src/core/` root and `io_port_space.{hpp,cpp}` in `src/core/mmu/` (strictly respecting `CORE_SUB_ALLOWED`: `mmu -> {"", "cpu"}`).

- [ ] **Step 4: Build, run tests, and check DAG**

Run: `cmake --build --preset default --target prism_mmu_tests --parallel && ctest --preset default -R "IoPortSpaceTest" --output-on-failure && python3 scripts/check_include_dag.py --verbose`
Expected: PASS with 0 DAG violations.

- [ ] **Step 5: Commit**

```bash
git add src/core/io_port_device.hpp src/core/mmu/io_port_space.hpp src/core/mmu/io_port_space.cpp src/core/CMakeLists.txt tests/unit/test_mmu_tlb.cpp
git commit -m "feat(core): add Layer 0 IoPortDevice and IoPortSpace 16-bit port bus"
```

---

### Task 4: Arch-Neutral `SoftTlb` (`FlushPaged`) & Zero-Arch-Branch `ClassifyTbChain`

**Files:**
- Modify: `src/core/types.hpp` (define universal `kTbSpecFlagStraddle`)
- Modify: `src/core/mmu/soft_tlb.hpp`, `src/core/mmu/soft_tlb.cpp`
- Modify: `src/core/arch/riscv/{mmu.hpp,mmu.cpp,runtime_helpers.cpp,tb_spec_flags.hpp}`, `src/core/arch/aarch64/a64_mmu.cpp`
- Modify: `src/jit/backend/tb_types.hpp:179-230`
- Test: `tests/unit/test_mmu_tlb.cpp`, `tests/unit/test_chaining.cpp`

**Interfaces:**
- Produces in `src/core/types.hpp`:
  - `inline constexpr uint32_t kTbSpecFlagStraddle = uint32_t{1} << 31;` (Layer 0 universal straddle bit shared across `core/arch/*` and `jit/backend/tb_types.hpp`).
- Produces on `SoftTlb`:
  - `static constexpr size_t kPagedBankCount = 3;` (replacing `kSv39BankCount`)
  - `void FlushPaged() noexcept;` (replacing `FlushSv39()`)
  - `void FlushNonGlobalPaged() noexcept;` (replacing `FlushNonGlobalSv39()`)
- Produces in `src/jit/backend/tb_types.hpp`:
  - `ClassifyTbChain()` has **zero `GuestArch` branching**: it unconditionally masks `~kTbSpecFlagStraddle` when comparing `TbKey::flags`, and defines `from_straddle = (from_tb.phys_page1 != kInvalidPhysPage) || ((from_tb.Key().flags & kTbSpecFlagStraddle) != 0U)` (and identically for `to_straddle`).
  - RV64 `TbSpecFlags::ToRaw()` / `FromRaw()` (`src/core/arch/riscv/tb_spec_flags.hpp`) pack/unpack `straddle` at `kTbSpecFlagStraddle` (bit 31).

- [ ] **Step 1: Write failing unit tests in `tests/unit/test_chaining.cpp` and update `SoftTlb` test calls**

Add `TEST(ChainingTest, ArchNeutralStraddleClassifyChainAndOddPcJumpCache)` (pins Review Focus #4):
- Assert `kTbSpecFlagStraddle == (uint32_t{1} << 31)`.
- With `GuestArch::X86_64` `CachedTb`s:
  - Same-page non-straddle (`0x10000` → `0x10FF3`, `phys_page1 == kInvalidPhysPage`) → `SAME_PAGE`.
  - Variable-length straddle (`0x10000` → `0x10FF5`, `phys_page1 = kDramBase + 0x1000`, `to_tb` key flags include `kTbSpecFlagStraddle`) → `CROSS_PAGE`.
  - Straddle source (`0x10FF5`, `phys_page1 != kInvalidPhysPage`) → same-page target (`0x10040`) → `CROSS_PAGE`.
  - `pcrel` x86_64 straddle (`phys_page1 != kInvalidPhysPage`, same `phys_page0`) → `CROSS_PAGE`.
  - Cross-arch (`RISCV64` ↔ `X86_64`) → `DISALLOWED`.
- With `LocalVaddrCache`:
  - Bind adjacent odd/even PCs `0x1000` and `0x1001` to two distinct `CachedTb`s; assert `LookupVaddr(0x1000)` and `LookupVaddr(0x1001)` return distinct TBs, `JumpCacheData()[JumpCacheIndex(0x1001)].vaddr` never falsely matches `0x1000`, and cleared slots hold `{kInvalidJumpVaddr, nullptr}`.

- [ ] **Step 2: Run build to verify failure**

Run: `cmake --build --preset default --target prism_jit_tests`
Expected: FAIL to compile (`kTbSpecFlagStraddle` not declared).

- [ ] **Step 3: Refactor `SoftTlb::FlushPaged*` and zero-arch-branch `ClassifyTbChain`**

- Rename `kSv39BankCount` → `kPagedBankCount`, `FlushSv39()` → `FlushPaged()`, `FlushNonGlobalSv39()` → `FlushNonGlobalPaged()` in `soft_tlb.{hpp,cpp}` and update all RV64/AArch64/test callers.
- Define `kTbSpecFlagStraddle = uint32_t{1} << 31` in `src/core/types.hpp`, align RV64 `TbSpecFlags` (`src/core/arch/riscv/tb_spec_flags.hpp`) to pack/unpack `straddle` using `kTbSpecFlagStraddle`, remove `GuestArch`-conditional logic from `ClassifyTbChain()` in `src/jit/backend/tb_types.hpp`, and update the synthetic `0x10FFE` straddle subtest in `tests/unit/test_chaining.cpp:1584` to set `b.phys_page1 = kDramBase + 0x1000ULL`.

- [ ] **Step 4: Build and run tests**

Run: `cmake --build --preset default --parallel && ctest --preset default --output-on-failure -j 8`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/core/ src/jit/ tests/
git commit -m "refactor(core,jit): make SoftTlb paged flush and ClassifyTbChain straddling arch-neutral"
```

---

### Task 5: Arch-Neutral Boot Handoff (`CpuBootParams`/`PlatformBootInfo`), `BoardKind::Q35`, `EM_X86_64` ELF64 & Per-Arch CLI Defaults

**Files:**
- Modify: `src/machine/platform_config.hpp`
- Modify: `src/machine/platform_board.hpp:52-60`
- Modify: `src/machine/cpu_context.hpp:39-50`
- Modify: `src/machine/machine.cpp` (copy `boot_args` from `PlatformBootInfo` to `CpuBootParams`)
- Modify: `src/machine/boot/elf_loader.cpp:31-38`
- Modify: `src/machine/board_factory.cpp:23-208`
- Modify: `src/main.cpp:24-68,138-165`
- Test: `tests/unit/test_machine_components.cpp`, `tests/unit/test_machine_elf.cpp`

**Interfaces:**
- Produces in `src/machine/platform_config.hpp`:
  - `BoardKind::Q35 = 2`, `BoardKindName(BoardKind::Q35) == "q35"`, `ParseBoardKind("q35") == BoardKind::Q35`.
  - `constexpr BoardKind DefaultBoardKindForArch(GuestArch arch) noexcept` (`Q35` for `X86_64`, `VIRT` otherwise).
  - `constexpr std::string_view DefaultIsaForArch(GuestArch arch) noexcept` (`kDefaultRiscv64Isa` for `RISCV64`, `""` for `AARCH64` / `X86_64`).
- Produces in `PlatformBootInfo` & `CpuBootParams`:
  - Add `std::array<uint64_t, 4> arch_boot_args{};` (arch-neutral boot handoff carried across cold boot and warm reboot: e.g., x86_64 `boot_params_addr`, `boot_cr3`, `boot_gdt_addr`, `boot_flags`) alongside existing `entry_pc`, `dtb_addr`, `fw_dynamic_info_addr`, `secondary_start_off`.
- Produces in `LoadElf64`:
  - Supports `GuestArch::X86_64` (`ELFIO::EM_X86_64`, `"x86_64"`).
- Produces in `ValidateBoardConfig` / `CreateBoard` / `src/main.cpp`:
  - `main.cpp` accepts `--arch x86_64` and `-M q35`, defaulting `-M` via `DefaultBoardKindForArch(arch)` and `--isa` via `DefaultIsaForArch(arch)` when omitted.
  - `ValidateBoardConfig` accepts `X86_64 + Q35` (`smp 1..kMaxCpus`, `jit`/`ir-interp`, PCI VirtIO) and rejects `X86_64 + VIRT|SIFIVE_U`, `RISCV64|AARCH64 + Q35`, `--bios`, `--aia`, explicit `--virtio-transport mmio`, and `--exec hvf|kvm` on `x86_64`.
  - `CreateBoard` for `X86_64 + Q35` returns `ErrorCode::UNIMPLEMENTED` cleanly until Phase 3 wires `X86Q35Board`.

- [ ] **Step 1: Write failing unit tests in `tests/unit/test_machine_components.cpp` and `tests/unit/test_machine_elf.cpp`**

- In `tests/unit/test_machine_components.cpp`, add `TEST(MachineComponentsTest, X86Q35BoardDefaultsValidationAndBootArgs)` (pins Review Focus #5):
  - Assert `BoardKindName(BoardKind::Q35) == "q35"`, `ParseBoardKind("q35") == BoardKind::Q35`, `DefaultBoardKindForArch(GuestArch::X86_64) == BoardKind::Q35`, `DefaultBoardKindForArch(GuestArch::RISCV64) == BoardKind::VIRT`, `DefaultIsaForArch(GuestArch::RISCV64) == kDefaultRiscv64Isa`, `DefaultIsaForArch(GuestArch::X86_64).empty()`.
  - Assert `ValidateBoardConfig` accepts valid `X86_64 + Q35` (`jit` and `ir-interp`) and rejects every disallowed combination listed in Interfaces.
  - Assert `CreateBoard({arch=X86_64, kind=Q35})` returns `ErrorCode::UNIMPLEMENTED`.
  - Assert `CpuBootParams::arch_boot_args` defaults to all zeros and stores 4 independent 64-bit handoff values.
- In `tests/unit/test_machine_elf.cpp`, add `TEST(ElfLoaderTest, LoadsX86_64Elf64AndRejectsArchMismatch)`:
  - Write a minimal `ELFCLASS64`/`ELFDATA2LSB`/`EM_X86_64` ELF with a `PT_LOAD` segment at `0x100000` (payload + `.bss`) into a temp file, load into `AddressSpace(0x0, 2 MiB)`, verify entry/bytes/zero-fill, and verify `GuestArch::RISCV64` / `GuestArch::AARCH64` reject it with `ErrorCode::ELF_ERROR`.

- [ ] **Step 2: Run build to verify failure**

Run: `cmake --build --preset default --target prism_machine_tests`
Expected: FAIL to compile (`BoardKind::Q35` / `DefaultBoardKindForArch` not declared).

- [ ] **Step 3: Implement boot handoff, `BoardKind::Q35`, `EM_X86_64` ELF64, `board_factory.cpp`, and `main.cpp`**

- Update `platform_config.hpp`, `platform_board.hpp`, `cpu_context.hpp`, `machine.cpp`, `elf_loader.cpp`, `board_factory.cpp`, and `main.cpp`.

- [ ] **Step 4: Build and run tests**

Run: `cmake --build --preset default --target prism prism_machine_tests --parallel && ctest --preset default -R "X86Q35BoardDefaults|ElfLoaderTest" --output-on-failure`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/machine/ src/main.cpp tests/unit/test_machine_components.cpp tests/unit/test_machine_elf.cpp
git commit -m "feat(machine): add BoardKind::Q35, arch-neutral boot args, EM_X86_64 ELF64, and per-arch CLI defaults"
```

---

### Task 6: `src/core/arch/x86_64/x86_defs.hpp` Foundation & Full Phase 0 Quality Gate

**Files:**
- Create: `src/core/arch/x86_64/x86_defs.hpp`
- Modify: `tests/unit/test_core.cpp`
- Modify: `tests/scripts/test_check_include_dag.py`

**Interfaces:**
- Produces in `src/core/arch/x86_64/x86_defs.hpp` (Layer 0 header-only, includes only `<cstdint>`, `"core/cpu/cpu_state.hpp"`, and `"core/types.hpp"`):
  - `enum class X86Gpr : uint8_t` (`RAX = 0` .. `R15 = 15`), `enum class X86Seg : uint8_t` (`ES = 0 .. GS = 5`), `enum class X86ExecMode : uint8_t` (`LONG_64 = 0, PROT_32 = 1, REAL_16 = 2`).
  - `namespace x86_slot`: `kCcOp = 0`, `kCcDst = 1`, `kCcSrc = 2`, `kCcSrc2 = 3`, `kRflags = 4`, `kFsBase = 5`, `kGsBase = 6`, `kMxcsr = 7` (all `< kNumArchHotU64`), with typed inline accessors `X86CcOpSlot(CpuState&)`, `X86CcDst(CpuState&)`, `X86CcSrc(CpuState&)`, `X86CcSrc2(CpuState&)`, `X86Rflags(CpuState&)`, `X86FsBase(CpuState&)`, `X86GsBase(CpuState&)`, `X86Mxcsr(CpuState&)` (+ `const` overloads).
  - `enum class X86CcOp : uint8_t` (lazy-flag operation codes: `EFLAGS = 0`, `ADD{8,16,32,64}`, `SUB{8,16,32,64}`, `LOGIC{8,16,32,64}`, `INC{8,16,32,64}`, `DEC{8,16,32,64}`, `SHL{8,16,32,64}`, `SHR{8,16,32,64}`, `SAR{8,16,32,64}`, `ADC{32,64}`, `SBB{32,64}`).
  - `enum class X86Exception : uint8_t` (`DE = 0` .. `XM = 19`).
  - Architectural constants (`kX86Rflags*`, `kX86Cr0*`, `kX86Cr4*`, `kX86Efer*`, `kX86Msr*`, `kX86DefaultRflags = 0x2ULL`, `kX86DefaultMxcsr = 0x1F80ULL`).
  - `constexpr bool IsCanonicalX86Addr(uint64_t addr) noexcept` (48-bit canonical sign-extension check: `static_cast<int64_t>(addr << 16) >> 16 == static_cast<int64_t>(addr)`).
  - `struct X86TbSpecFlags` with `Pack()` / `Unpack()`, placing `straddle` at **bit 31** (matching `tb_types.hpp`'s universal `kTbSpecFlagStraddle = 1U << 31`), `cpl` at `[0]`, `mode` at `[2:1]`, `pg` at `[3]`, `sse_en` at `[4]`, `fsgsbase_en` at `[5]`, `pcrel` at `[6]`, `isa_profile` at `[23:16]`.

- [ ] **Step 1: Write failing tests in `tests/unit/test_core.cpp` and `tests/scripts/test_check_include_dag.py`**

- In `tests/unit/test_core.cpp`, add `TEST(CoreTest, X86DefsHotSlotsSpecFlagsAndCanonicalAddr)`:
  - Verify all 8 `x86_slot` typed accessors round-trip cleanly on a `CpuState` without aliasing each other.
  - Verify `X86TbSpecFlags` pack/unpack round-trip and `(flags.Pack() & (1U << 31)) != 0U` when `straddle == true`.
  - Verify `IsCanonicalX86Addr` accepts `0x0`, `0x0000'7FFF'FFFF'FFFFULL`, `0xFFFF'8000'0000'0000ULL`, `0xFFFF'FFFF'FFFF'FFFFULL`, and rejects `0x0000'8000'0000'0000ULL` and `0xFFFF'7FFF'FFFF'FFFFULL`.
- In `tests/scripts/test_check_include_dag.py`, add a test verifying `check_include_dag.py` enforces sibling isolation for `core/arch/x86_64 -> core/arch/aarch64`, `jit/frontend/x86_64 -> jit/frontend/riscv`, and `machine/boards/x86_q35 -> machine/boards/virt`.

- [ ] **Step 2: Run build to verify failure**

Run: `cmake --build --preset default --target prism_core_tests`
Expected: FAIL to compile (`core/arch/x86_64/x86_defs.hpp` not found).

- [ ] **Step 3: Create `src/core/arch/x86_64/x86_defs.hpp`**

Implement all types, constants, slot accessors, `IsCanonicalX86Addr`, and `X86TbSpecFlags` with `static_assert` checking `x86_slot::kMxcsr < kNumArchHotU64` and `straddle` bit 31 alignment.

- [ ] **Step 4: Run full Phase 0 verification gate**

Run:
1. `cmake --build --preset default --parallel`
2. `ctest --preset default --output-on-failure -j 8`
3. `python3 scripts/check_include_dag.py --verbose`
4. `python3 -m unittest discover -s tests/scripts`
5. `clang-format --dry-run --Werror` on all created/modified `.hpp`/`.cpp` files.

Expected: All 480+ CTest tests PASS, DAG check PASS (0 violations), script tests PASS, `clang-format` PASS (0 diffs).

- [ ] **Step 5: Commit**

```bash
git add src/core/arch/x86_64/x86_defs.hpp tests/unit/test_core.cpp tests/scripts/test_check_include_dag.py
git commit -m "feat(core): add x86_defs.hpp foundation and verify multi-arch DAG isolation"
```
