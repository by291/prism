# `prism` `0.2.0` Batch 2 — Layer-0 `CpuState` & `core/` Purification Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Purify Layer 0 (`src/core/`) so `CpuState`, `TrapCause`, `core/types.hpp`, `SoftTlb`, and `AddressSpace` contain zero guest-ISA-specific fields, enums, or hidden single-segment/bit-position assumptions, while consolidating duplicated endianness, atomic DRAM RMW/CAS, and exclusive-reservation primitives into shared Layer-0 utilities.

**Architecture:** Five strictly incremental, independently buildable and reviewable tasks on `main`: (1) shared `core/endian.hpp`, `dram_atomic.hpp` RMW/CAS templates, and dead x86 cleanup; (2) multi-segment-safe `AddressSpace::HostPtrToPhys` / `PrimaryDramSegment` (deleting `DramBase`/`DramSize`) and arch-neutral `SoftTlb` banks + configurable `address_split_bit_`; (3) shared `ExclusiveReservation` struct moving 4 non-JIT `reservation_*` fields out of `CpuState`; (4) purifying `CpuState` (moving RV64 `priv` into `CsrBank::Priv()`, RV64 `fcsr` into `arch_u64[rv_slot::kFcsr]`, AArch64 `nzcv`/`fpcr`/`fpsr` into `arch_u64[a64_slot::{kNzcv,kFpcr,kFpsr}]`, deleting `READ_NZCV`/`WRITE_NZCV`, and renaming `CpuState::fpr` → `vreg_lo` + `READ_FPR`/`WRITE_FPR` → `READ_VREG_LO`/`WRITE_VREG_LO`); (5) purifying `core/types.hpp` and `TrapCause` (moving `PrivMode` → `core/arch/riscv/rv_defs.hpp`, `TrapCause::EncodedCause()` → `RiscvEncodeCause()` in `core/arch/riscv/trap.hpp`, `AiaMode` → `machine/platform_config.hpp`, `AiaController` → `bool enable_imsic`).

**Design Refinement vs Spec §3.2 (`PrivMode` storage):** Instead of storing RV64 `PrivMode` in `CpuState::arch_u64[0]` (where zero-initialization would silently default to `USER = 0` rather than `MACHINE = 3`, and JIT code never reads RV64 privilege inline), RV64 privilege lives directly in `CsrBank::Priv()` / `CsrBank::SetPriv(PrivMode)` defaulting to `PrivMode::MACHINE` — matching `X86SysRegBank::Cpl()` and keeping `CpuState::arch_u64` strictly zero-initialized for all three architectures.

**Tech Stack:** C++20, CMake/Ninja, GoogleTest (`ctest --preset default`), `scripts/check_include_dag.py`, `clang-format`.

**Spec:** `docs/superpowers/specs/2026-12-21-prism-0-2-0-architecture-cleanup-design.md` (§3.2, §3.3 partial IR/JIT offsets coupled to `CpuState`, §4 Stage 2, §5)

---

## Global Constraints

- **Target branch:** Direct commits on `main` (no feature branch; never push).
- **Commit style:** Grouped semantic Conventional Commits (`refactor(core): ...`, `refactor(jit): ...`, `refactor(hw): ...`); never use `phase*` or `batch*` prefixes.
- **Code style:** Strict `.clang-format` (Google C++20, 100-column limit), `// ===...===` file banners, logical blank lines, detailed comments explaining ABI/alignment/concurrency invariants.
- **Layering gate:** `python3 scripts/check_include_dag.py --verbose` must report **0 violations** after every task (and `jit/ir/`, `jit/backend/`, generic `core/` must never include `core/arch/*`).
- **`CpuState` ABI invariants:** Standard-layout, trivially copyable, `offsetof(CpuState, gpr) == 0`, all 8-byte fields 8-byte aligned and `<= 4088`, all `bool` flags `<= 4095`, `sizeof(CpuState) <= 4096`.
- **Verification gate:** Full `ctest --preset default --output-on-failure -j 8`, `python3 -m unittest discover -s tests/scripts`, and `clang-format --dry-run --Werror` on all touched files must pass with 0 failures/diffs.
- **No JIT perf regression:** `READ_CPU_U64(a64_slot::kNzcv)` / `WRITE_CPU_U64(a64_slot::kNzcv)` must lower to single-instruction `[base, #offset]` loads/stores identical to the removed `READ_NZCV`/`WRITE_NZCV` ops.

## Review Focus

1. **Multi-segment `AddressSpace::HostPtrToPhys` boundary safety:** Pointers belonging to DRAM segment 1..3 (e.g. Q35 high RAM above 4 GiB), one-past-the-end pointers (`seg_ptr + seg_size`), `nullptr`, and pointers before `seg_ptr` must never underflow or return a bogus physical address (pinned by Task 2 tests).
2. **`SoftTlb` `address_split_bit_` consistency across `InstallTagsInBank` and `FlushLowHalfBank`:** Changing `address_split_bit_` (e.g., `55` for AArch64 `TTBR0/TTBR1`, `63` default) must match both low-half tracking and flushing; `SetAddressSplitBit` on a non-empty TLB must flush or handle `has_low_half_` safely so stale low-half entries are never missed (pinned by Task 2 tests).
3. **Exclusive reservation invalidation across traps & stores:** Keeping `CpuState::reservation_valid` as the fast-path flag while storing `{paddr, value_lo, value_hi, size}` in `ExclusiveReservation` must still fail `SC`/`STXR`/`STXP` whenever a JIT store stub or trap clears `cpu.reservation_valid = false` — even if `ExclusiveReservation::paddr` still holds the prior address (pinned by Task 3 tests).
4. **RV64 default privilege & zero-init safety after removing `CpuState::priv`:** Constructing `CpuState cpu{}; CsrBank csrs;` in any test or CPU reset must start in `PrivMode::MACHINE`, and `CpuState::arch_u64` zero-init must cleanly initialize `RvFcsr(cpu) == 0`, `A64Nzcv(cpu) == 0`, `A64Fpcr(cpu) == 0`, `A64Fpsr(cpu) == 0` (pinned by Task 4 tests).
5. **`READ_CPU_U64(a64_slot::kNzcv)` CSE & helper barrier preservation:** Replacing `READ_NZCV`/`WRITE_NZCV` (and deleting `nzcv_bank` in `ir_optimizer.cpp`) must keep CSE/store-forwarding working via `arch_u64_bank`, and any `CALL_HELPER` that reads/mutates `A64Nzcv` (or `A64Pstate`) must still invalidate `arch_u64_bank` (pinned by Task 4 IR optimizer & AArch64 differential tests).

---

### Task 1: Add `core/endian.hpp`, Consolidate `dram_atomic.hpp` RMW/CAS, and Clean Dead x86 Symbols

**Files:**
- Create: `src/core/endian.hpp`
- Modify: `src/core/mmu/dram_atomic.hpp`
- Modify: `src/core/arch/x86_64/x86_defs.hpp`, `src/core/arch/x86_64/x86_flags.cpp`, `src/jit/frontend/x86_64/x86_translator_internal.hpp`
- Modify: `src/core/arch/x86_64/x86_runtime_helpers.{hpp,cpp}`
- Modify: `src/core/arch/aarch64/a64_mmu.cpp`, `src/core/arch/x86_64/x86_mmu.cpp`, `src/core/arch/riscv/runtime_helpers.cpp`
- Modify: callers with duplicated local `LoadLe*`/`StoreLe*`/`ReadBe*`/`AppendBe*` across `src/{core,host,hw,jit/frontend/x86_64,machine}/`
- Test: `tests/unit/test_core.cpp`, `tests/unit/test_mmu_tlb.cpp`, `tests/unit/test_x86_core.cpp`

**Interfaces:**
- Produces in `src/core/endian.hpp` (`namespace prism`):
  - `constexpr uint16_t LoadLe16(const uint8_t* p) noexcept`, `LoadLe32`, `LoadLe64`
  - `constexpr void StoreLe16(uint8_t* p, uint16_t v) noexcept`, `StoreLe32`, `StoreLe64`
  - `constexpr uint16_t LoadBe16(const uint8_t* p) noexcept`, `LoadBe32`, `LoadBe64`
  - `constexpr void StoreBe16(uint8_t* p, uint16_t v) noexcept`, `StoreBe32`, `StoreBe64`
  - `inline void AppendLe16(std::vector<uint8_t>& out, uint16_t v)`, `AppendLe32`, `AppendLe64`, `AppendBe16`, `AppendBe32`, `AppendBe64`
- Produces in `src/core/mmu/dram_atomic.hpp` (`namespace prism`):
  - `struct DramRmwResult { uint64_t old_val = 0; uint64_t new_val = 0; };`
  - `template <typename T, typename ComputeFn> inline DramRmwResult DramAtomicRmw(uint8_t* ptr, ComputeFn&& compute_next, std::memory_order order = std::memory_order_acq_rel) noexcept`
  - `template <typename T> inline bool DramAtomicCas(uint8_t* ptr, uint64_t expected_val, uint64_t desired_val, uint64_t& old_val_out, std::memory_order succ = std::memory_order_acq_rel, std::memory_order fail = std::memory_order_acquire) noexcept`
- Produces in `src/core/arch/x86_64/x86_defs.hpp`:
  - Single canonical `inline constexpr uint64_t kX86RflagsValidMask` (removed from `x86_flags.cpp` and `x86_translator_internal.hpp`).
- Removes: `X86HelperTable::mul_128`, `HelperX86Mul128` declaration/definition/test.

- [ ] **Step 1: Write unit tests for `core/endian.hpp` and `DramAtomicRmw`/`DramAtomicCas`**

Add:
- `TEST(CoreTest, EndianLoadStoreAndAppendHelpers)` in `tests/unit/test_core.cpp`: verifies little-endian and big-endian round-trips for 16/32/64-bit values (`0x1234`, `0x12345678`, `0x0102030405060708ULL`), unaligned byte buffer offsets, and `AppendLe*`/`AppendBe*` exact byte order.
- `TEST(MmuTlbTest, DramAtomicRmwAndCasHelpers)` in `tests/unit/test_mmu_tlb.cpp`: verifies `DramAtomicRmw<uint8_t/uint16_t/uint32_t/uint64_t>` returns exact `{old_val, new_val}` and mutates storage atomically, and `DramAtomicCas<uint8_t/uint16_t/uint32_t/uint64_t>` covers both matching (returns `true`, updates cell) and mismatching (returns `false`, reports actual `old_val_out` without mutating cell).
- Remove obsolete `HelperX86Mul128` assertion from `tests/unit/test_x86_core.cpp`.

- [ ] **Step 2: Run targeted tests to verify RED**

Run `cmake --build --preset default --target prism_core_tests prism_mmu_tests -j 8`
Expected: FAIL (missing `core/endian.hpp` and `DramAtomicRmw`/`DramAtomicCas`).

- [ ] **Step 3: Implement `src/core/endian.hpp`, extend `src/core/mmu/dram_atomic.hpp`, deduplicate callers, and remove dead x86 symbols**

- Create `src/core/endian.hpp` using portable shift/byte operations (`constexpr`-friendly, zero UB on unaligned pointers, zero `<cstring>` aliasing issues).
- Replace duplicated anonymous-namespace `LoadLe*`/`StoreLe*`/`ReadLe*`/`WriteLe*`/`ReadBe*`/`AppendLe*`/`AppendBe*` helpers across `src/` with `#include "core/endian.hpp"` (only replacing clean byte-buffer endian helpers, NOT MMIO/register-specific helpers with side effects).
- Add `DramRmwResult`, `DramAtomicRmw<T>`, and `DramAtomicCas<T>` to `src/core/mmu/dram_atomic.hpp` (using `std::atomic_ref<T>` with `compare_exchange_weak`/`compare_exchange_strong`). Refactor `a64_mmu.cpp`, `x86_mmu.cpp`, and `riscv/runtime_helpers.cpp` CAS/RMW loops to delegate to these shared helpers.
- Move `kX86RflagsValidMask` into `src/core/arch/x86_64/x86_defs.hpp`, delete duplicates in `x86_flags.cpp` and `x86_translator_internal.hpp`, and remove `X86HelperTable::mul_128` + `HelperX86Mul128`.

- [ ] **Step 4: Build, run tests, check DAG & formatting**

Run:
```bash
cmake --build --preset default -j 8 && \
ctest --preset default --output-on-failure -j 8 && \
python3 scripts/check_include_dag.py --verbose && \
clang-format --dry-run --Werror <touched files>
```
Expected: All CTests PASS, 0 DAG violations, 0 formatting diffs.

- [ ] **Step 5: Commit Task 1**

```bash
git add <touched files>
git commit -m "refactor(core): consolidate endian and atomic DRAM helpers and drop dead x86 helpers"
```

---

### Task 2: Multi-Segment `AddressSpace::HostPtrToPhys` / `PrimaryDramSegment` & Arch-Neutral `SoftTlb`

**Files:**
- Modify: `src/core/mmu/address_space.{hpp,cpp}`
- Modify: `src/core/mmu/soft_tlb.{hpp,cpp}`
- Modify: `src/core/arch/riscv/mmu.cpp`, `src/core/arch/aarch64/a64_mmu.{hpp,cpp}`, `src/core/arch/aarch64/a64_runtime_helpers.cpp`, `src/core/arch/x86_64/x86_mmu.{hpp,cpp}`, `src/core/arch/x86_64/x86_sysregs.cpp`, `src/core/arch/x86_64/x86_runtime_helpers.cpp`
- Modify: `src/machine/arch/riscv/riscv_cpu.cpp`, `src/machine/boot/boot_loader.cpp`, `src/machine/boot/elf_loader.cpp`
- Test: `tests/unit/test_mmu_tlb.cpp`, `tests/unit/test_csr_trap.cpp`, `tests/unit/test_a64_mmu.cpp`, `tests/unit/test_a64_core.cpp`, `tests/unit/test_x86_mmu.cpp`, `tests/unit/test_x86_core.cpp`, `tests/unit/test_x86_frontend.cpp`, `tests/unit/test_jit_runtime.cpp`, `tests/unit/test_machine_components.cpp`, `tests/unit/test_machine_elf.cpp`, `tests/unit/test_arm_virt_machine.cpp`, `tests/diff/test_ir_vs_jit.cpp`

**Interfaces:**
- Produces in `src/core/mmu/address_space.hpp`:
  - `std::optional<DramSegmentView> PrimaryDramSegment() const noexcept` (returns `DramSegmentAt(0)` when `segment_count_ > 0`, else `std::nullopt`).
  - `std::optional<Addr> HostPtrToPhys(const uint8_t* host_ptr) const noexcept` (scans registered segments `0..segment_count_ - 1` using `uintptr_t` range check `ptr >= seg_start && ptr < seg_start + seg_size`, returning `seg.base + (ptr - seg_start)`, or `std::nullopt` for null / out-of-range / one-past-end pointers).
  - Removes `AddressSpace::DramBase()` and `AddressSpace::DramSize()`.
- Produces in `src/core/mmu/soft_tlb.hpp`:
  - `enum class TlbBank : uint8_t { USER = 0, KERNEL = 1, KERNEL_USER_ACCESS = 2, BARE = 3 };`
  - `explicit SoftTlb(uint8_t address_split_bit = 63U) noexcept;`
  - `void SetAddressSplitBit(uint8_t bit) noexcept;` (asserts `bit <= 63U`; if `bit != address_split_bit_`, calls `FlushAll()` before updating `address_split_bit_` so `has_low_half_` tracking never goes stale).
  - `uint8_t AddressSplitBit() const noexcept { return address_split_bit_; }`
  - `A64Mmu` constructor calls `tlb_.SetAddressSplitBit(55U)`.

- [ ] **Step 1: Write failing tests in `tests/unit/test_mmu_tlb.cpp`**

Add:
- `TEST(MmuTlbTest, AddressSpaceHostPtrToPhysAndPrimaryDramSegment)`:
  - Creates a multi-segment `AddressSpace` with low segment `[0x0, 0x10000)` and high segment `[0x1'0000'0000, 0x20000)`.
  - Verifies `PrimaryDramSegment()` returns `{0x0, ptr0, 0x10000}` and returns `std::nullopt` on a moved-from `AddressSpace`.
  - Verifies `HostPtrToPhys` resolves offsets in both segment 0 and segment 1 accurately, and returns `std::nullopt` for `nullptr`, `ptr0 - 1`, `ptr0 + 0x10000` (one-past-end), and stack addresses.
- `TEST(MmuTlbTest, SoftTlbConfigurableAddressSplitBitAndNeutralBanks)`:
  - Verifies `TlbBank::{USER, KERNEL, KERNEL_USER_ACCESS, BARE}` behavior.
  - Verifies default `address_split_bit == 63U` treats `0x0080'0000'0000'0000ULL` (bit 55 set, bit 63 clear) as low-half and flushes it on `FlushLowHalf()`, while `0xFFFF'8000'0000'0000ULL` (bit 63 set) survives.
  - Verifies `SetAddressSplitBit(55U)` flushes prior state, then treats `0x0000'0000'0001'0000ULL` (bit 55 clear) as low-half and preserves `0x0080'0000'0000'0000ULL` (bit 55 set, e.g. AArch64 TTBR1/TBI) across `FlushLowHalf()`.

- [ ] **Step 2: Run targeted tests to verify RED**

Run `cmake --build --preset default --target prism_mmu_tests -j 8`
Expected: FAIL (missing `HostPtrToPhys`, `PrimaryDramSegment`, `TlbBank::KERNEL`/`BARE`, `SetAddressSplitBit`).

- [ ] **Step 3: Implement `AddressSpace` and `SoftTlb` changes and migrate all callers/tests**

- Implement `PrimaryDramSegment()` and `HostPtrToPhys()` in `src/core/mmu/address_space.{hpp,cpp}`; delete `DramBase()` and `DramSize()`.
- Migrate reverse host-to-phys calculations in `src/core/arch/riscv/mmu.cpp` (5 sites) and `src/core/arch/aarch64/a64_mmu.cpp` (2 sites) to `bus_.HostPtrToPhys(...)`.
- Migrate `src/machine/boot/boot_loader.cpp` and `src/machine/boot/elf_loader.cpp` to `bus.PrimaryDramSegment()` (returning clean `ErrorCode::INVALID_ARGUMENT` if `std::nullopt`).
- Rename `TlbBank` enumerators (`USER`, `KERNEL`, `KERNEL_USER_ACCESS`, `BARE`) and replace hardcoded `55` in `soft_tlb.cpp` with `address_split_bit_`. Call `tlb_.SetAddressSplitBit(55U)` in `A64Mmu`'s constructor.
- Update all remaining `TlbBank::SUPERVISOR` / `SUPERVISOR_SUM` / `MACHINE` and `DramBase()` / `DramSize()` references across `src/` and `tests/`.

- [ ] **Step 4: Build, run full CTest, DAG & formatting checks**

Run:
```bash
cmake --build --preset default -j 8 && \
ctest --preset default --output-on-failure -j 8 && \
python3 scripts/check_include_dag.py --verbose && \
clang-format --dry-run --Werror <touched files>
```
Expected: All CTests PASS, 0 DAG violations, 0 formatting diffs.

- [ ] **Step 5: Commit Task 2**

```bash
git add <touched files>
git commit -m "refactor(core): add multi-segment HostPtrToPhys and make SoftTlb arch-neutral"
```

---

### Task 3: Extract `ExclusiveReservation` & Remove Non-JIT `reservation_*` Fields from `CpuState`

**Files:**
- Create: `src/core/cpu/exclusive_reservation.hpp`
- Modify: `src/core/cpu/cpu_state.hpp`
- Modify: `src/core/arch/riscv/runtime_helpers.{hpp,cpp}`, `src/core/arch/riscv/trap.cpp`
- Modify: `src/core/arch/aarch64/a64_mmu.{hpp,cpp}`
- Test: `tests/unit/test_core.cpp`, `tests/unit/test_a64_mmu.cpp`, `tests/unit/test_jit_runtime.cpp`, `tests/unit/test_csr_trap.cpp` (any test directly inspecting `cpu.reservation_*`)

**Interfaces:**
- Produces in `src/core/cpu/exclusive_reservation.hpp` (`namespace prism`):
  ```cpp
  struct ExclusiveReservation {
    uint64_t paddr = 0;
    uint64_t value_lo = 0;
    uint64_t value_hi = 0;
    uint8_t size = 0;

    constexpr void Set(CpuState& cpu, uint64_t pa, uint8_t width, uint64_t lo,
                       uint64_t hi = 0ULL) noexcept;
    constexpr bool Matches(const CpuState& cpu, uint64_t pa, uint8_t width) const noexcept;
    constexpr void Clear(CpuState& cpu) noexcept;
  };
  ```
- Modifies `CpuState`: keeps ONLY `bool reservation_valid = false;`; removes `reservation_paddr`, `reservation_value`, `reservation_value_hi`, `reservation_size`.
- Embeds `ExclusiveReservation reservation{}` inside `RuntimeEnv` (RV64) and `ExclusiveReservation reservation_{}` inside `A64Mmu` (AArch64), resetting it in `A64Mmu::Reset()` / CPU reset paths.

- [ ] **Step 1: Write failing unit tests for `ExclusiveReservation`**

Add `TEST(CoreTest, ExclusiveReservationLifecycleAndFastPathInvalidation)` in `tests/unit/test_core.cpp`:
- Verifies `Set(cpu, pa, 8U, lo, hi)` sets `cpu.reservation_valid = true` and `Matches(cpu, pa, 8U)` returns `true`.
- Verifies mismatching address or width returns `false`.
- Verifies clearing ONLY `cpu.reservation_valid = false` (simulating a JIT store stub or trap handler) immediately makes `Matches(cpu, pa, 8U)` return `false` even while `reservation.paddr` still equals `pa`.
- Verifies `Clear(cpu)` zeroes metadata and clears `cpu.reservation_valid`.

- [ ] **Step 2: Run targeted test to verify RED**

Run `cmake --build --preset default --target prism_core_tests -j 8`
Expected: FAIL (missing `core/cpu/exclusive_reservation.hpp`).

- [ ] **Step 3: Implement `ExclusiveReservation`, remove 4 fields from `CpuState`, and migrate RV64 & AArch64**

- Create `src/core/cpu/exclusive_reservation.hpp` (`Set`, `Matches`, `Clear`).
- Remove `reservation_paddr`, `reservation_value`, `reservation_value_hi`, `reservation_size` (and their `static_assert`) from `src/core/cpu/cpu_state.hpp`, keeping `bool reservation_valid = false;`.
- Update `RuntimeEnv` + `HelperLr` / `HelperSc` (`src/core/arch/riscv/runtime_helpers.{hpp,cpp}`) to use `env->reservation.Set(...)` / `Matches(...)` / `Clear(...)`; in `src/core/arch/riscv/trap.cpp`, clear `cpu.reservation_valid = false;` (dropping `cpu.reservation_paddr = 0;`).
- Update `A64Mmu` (`src/core/arch/aarch64/a64_mmu.{hpp,cpp}`) to own `ExclusiveReservation reservation_{}` and use it in `LoadExclusive` / `StoreExclusive` / `ClearExclusive`.
- Update any unit tests referencing `cpu.reservation_paddr` / `reservation_value` / `reservation_size`.

- [ ] **Step 4: Build, run full CTest, DAG & formatting checks**

Run:
```bash
cmake --build --preset default -j 8 && \
ctest --preset default --output-on-failure -j 8 && \
python3 scripts/check_include_dag.py --verbose && \
clang-format --dry-run --Werror <touched files>
```
Expected: All CTests PASS, 0 DAG violations, 0 formatting diffs.

- [ ] **Step 5: Commit Task 3**

```bash
git add <touched files>
git commit -m "refactor(core): extract ExclusiveReservation out of CpuState"
```

---

### Task 4: Purify `CpuState` (`arch_u64[]` + `CsrBank::Priv()` + `vreg_lo`) and Remove `READ_NZCV` / `WRITE_NZCV`

**Files:**
- Create: `src/core/arch/riscv/rv_defs.hpp`
- Modify: `src/core/cpu/cpu_state.hpp`
- Modify: `src/core/arch/aarch64/a64_defs.hpp`, `a64_sysregs.cpp`, `a64_simd_helpers.cpp`, `a64_trap.cpp`
- Modify: `src/core/arch/riscv/csr.{hpp,cpp}`, `trap.cpp`, `mmu.cpp`, `page_table_walker.cpp`, `fp_helpers.cpp`, `runtime_helpers.{hpp,cpp}`, `tb_spec_flags.hpp`
- Modify: `src/core/arch/x86_64/x86_sysregs.cpp`, `x86_trap.cpp`, `x86_fp_helpers.cpp`, `x86_simd_helpers.cpp`, `x86_runtime_helpers.cpp`
- Modify: `src/jit/ir/ir_ops.def`, `ir_block.hpp`, `ir_builder.{hpp,cpp}`, `ir_interpreter.cpp`, `ir_optimizer.cpp`, `ir_printer.cpp`, `ir_verifier.cpp`
- Modify: `src/jit/backend/jit_abi_offsets.hpp`, `arm64/arm64_lower.cpp`, `x86_64/x86_64_lower.cpp`
- Modify: `src/jit/frontend/riscv/trans_*.cpp`, `src/jit/frontend/aarch64/a64_translator*.{hpp,cpp}`, `src/jit/frontend/x86_64/trans_x86_*.cpp`
- Modify: `src/machine/arch/riscv/riscv_cpu.cpp`, `src/machine/arch/aarch64/aarch64_cpu.cpp`, `src/machine/arch/x86_64/x86_gdb.cpp`, `src/machine/accel/accel_execution_engine.cpp`
- Test: `tests/unit/test_core.cpp`, `tests/unit/test_ir_*.cpp`, `tests/unit/test_csr_trap.cpp`, `tests/unit/test_a64_*.cpp`, `tests/unit/test_x86_*.cpp`, `tests/unit/test_jit_*.cpp`, `tests/diff/*.cpp` (all tests touching `.priv`, `.fcsr`, `.nzcv`, `.fpcr`, `.fpsr`, `.fpr`, `READ_NZCV`, `WRITE_NZCV`, `READ_FPR`, `WRITE_FPR`)

**Interfaces:**
- Produces in `src/core/arch/riscv/rv_defs.hpp`:
  - `namespace rv_slot { inline constexpr uint8_t kFcsr = 0U; }`
  - `inline uint32_t RvFcsr(const CpuState& cpu) noexcept` and `inline void SetRvFcsr(CpuState& cpu, uint32_t val) noexcept`
- Produces in `src/core/arch/riscv/csr.hpp` (`CsrBank`):
  - `PrivMode Priv() const noexcept { return priv_; }`
  - `void SetPriv(PrivMode priv) noexcept { priv_ = priv; }` (initialized to `PrivMode::MACHINE`, reset to `PrivMode::MACHINE` in `CsrBank::Reset()`).
- Produces in `src/core/arch/aarch64/a64_defs.hpp`:
  - Extends `a64_slot`: `kNzcv = 5U`, `kFpcr = 6U`, `kFpsr = 7U` (with `static_assert` `< kNumArchHotU64`).
  - `inline uint64_t& A64Nzcv(CpuState& cpu) noexcept` + `const` overload
  - `inline uint32_t A64Fpcr(const CpuState& cpu) noexcept` / `SetA64Fpcr(CpuState& cpu, uint32_t val)`
  - `inline uint32_t A64Fpsr(const CpuState& cpu) noexcept` / `SetA64Fpsr(CpuState& cpu, uint32_t val)`
- Modifies `CpuState` (`src/core/cpu/cpu_state.hpp`):
  - Removes `priv`, `fcsr`, `nzcv`, `fpcr`, `fpsr`.
  - Renames `fpr[kNumFprs]` → `vreg_lo[kNumFprs]` (alongside `vreg_hi[kNumFprs]`).
- Modifies IR & JIT backend:
  - Deletes `IrOp::READ_NZCV`, `IrOp::WRITE_NZCV`, `IrBuilder::EmitReadNzcv`, `EmitWriteNzcv`, `nzcv_bank` in `ir_optimizer.cpp`, and `jit_abi::{kNzcvOffset, kFpcrOffset, kFpsrOffset}`.
  - Renames `IrOp::READ_FPR` / `WRITE_FPR` → `IrOp::READ_VREG_LO` / `WRITE_VREG_LO` (`"read_vreg_lo"` / `"write_vreg_lo"`), `IrBuilder::EmitReadFpr`/`EmitWriteFpr` → `EmitReadVregLo`/`EmitWriteVregLo`, `jit_abi::kFprOffset` → `jit_abi::kVregLoOffset`.
  - AArch64 translator emits `READ_CPU_U64(a64_slot::kNzcv)` / `WRITE_CPU_U64(a64_slot::kNzcv)`.

- [ ] **Step 1: Add failing unit tests for arch-neutral `CpuState`, `rv_slot`, `a64_slot`, and `CsrBank::Priv()`**

Add in `tests/unit/test_core.cpp`:
- `TEST(CoreTest, CpuStateIsStrictlyArchNeutralAndZeroInitSafe)`:
  - Verifies `CpuState cpu{};` has `RvFcsr(cpu) == 0U`, `A64Nzcv(cpu) == 0ULL`, `A64Fpcr(cpu) == 0U`, `A64Fpsr(cpu) == 0U`, and `vreg_lo[0] == 0ULL`.
  - Verifies `SetRvFcsr`, `A64Nzcv`, `SetA64Fpcr`, `SetA64Fpsr` round-trip through `cpu.arch_u64` without overlapping existing AArch64 slots (`0..4`).
  - Verifies `CsrBank csrs;` defaults to `csrs.Priv() == PrivMode::MACHINE` and `csrs.Reset()` restores `PrivMode::MACHINE`.
- Update existing IR optimizer/printer/verifier/lowering tests that checked `READ_NZCV`/`WRITE_NZCV` or `READ_FPR`/`WRITE_FPR` to assert `READ_CPU_U64(a64_slot::kNzcv)` CSE via `arch_u64_bank` and `READ_VREG_LO`/`WRITE_VREG_LO`.

- [ ] **Step 2: Run targeted tests to verify RED**

Run `cmake --build --preset default --target prism_core_tests -j 8`
Expected: FAIL (missing `rv_defs.hpp`, `A64Nzcv`/`SetA64Fpcr`/`SetA64Fpsr`, `vreg_lo`, `CsrBank::Priv()`).

- [ ] **Step 3: Execute the `CpuState` + IR/JIT migration cleanly across all three architectures**

1. Add `src/core/arch/riscv/rv_defs.hpp` and `CsrBank::priv_` (`Priv()` / `SetPriv()`).
2. Add `a64_slot::{kNzcv, kFpcr, kFpsr}` and inline accessors to `src/core/arch/aarch64/a64_defs.hpp`.
3. Update `src/core/cpu/cpu_state.hpp` (remove `priv`, `fcsr`, `nzcv`, `fpcr`, `fpsr`; rename `fpr` → `vreg_lo`; update `static_assert`s).
4. Migrate all RV64 callers (`cpu.priv` → `csrs.Priv()`/`csrs.SetPriv(...)`, `cpu.fcsr` → `RvFcsr(cpu)`/`SetRvFcsr(cpu, ...)`, `cpu.fpr` → `cpu.vreg_lo`). Note: `EffectiveDataPriv(const CpuState&, const CsrBank&)` simplifies cleanly to `EffectiveDataPriv(const CsrBank&)` (or keeps a forwarding overload if helpful, preferable to simplify directly in `0.2.0`).
5. Migrate all AArch64 callers (`cpu.nzcv` → `A64Nzcv(cpu)`, `cpu.fpcr`/`fpsr` → `A64Fpcr`/`SetA64Fpcr`/`A64Fpsr`/`SetA64Fpsr`, `cpu.fpr` → `cpu.vreg_lo`, `a64_translator` `EmitReadNzcv`/`EmitWriteNzcv` → `EmitReadCpuU64(a64_slot::kNzcv)`/`EmitWriteCpuU64(a64_slot::kNzcv)`).
6. Migrate all x86_64 callers (delete dead `cpu.priv = ...` writes; `cpu.fpr` → `cpu.vreg_lo`).
7. Update `src/jit/ir/` and `src/jit/backend/` (remove `READ_NZCV`/`WRITE_NZCV` + `nzcv_bank` + `kNzcvOffset`/`kFpcrOffset`/`kFpsrOffset`; rename `READ_FPR`/`WRITE_FPR` → `READ_VREG_LO`/`WRITE_VREG_LO`, `kFprOffset` → `kVregLoOffset`).
8. Migrate all affected tests (`tests/unit/*`, `tests/diff/*`).

- [ ] **Step 4: Build, run full CTest (including all IR-vs-JIT differential tests!), DAG & formatting checks**

Run:
```bash
cmake --build --preset default -j 8 && \
ctest --preset default --output-on-failure -j 8 && \
python3 scripts/check_include_dag.py --verbose && \
clang-format --dry-run --Werror <touched files>
```
Expected: 100% CTests PASS (including all RV64/AArch64/x86_64 diff tests), 0 DAG violations, 0 formatting diffs.

- [ ] **Step 5: Commit Task 4**

```bash
git add <touched files>
git commit -m "refactor(core,jit): purify CpuState via arch_u64 and unify vreg_lo IR ops"
```

---

### Task 5: Purify `core/types.hpp`, `TrapCause`, `tb_types.hpp`, and `AiaController`

**Files:**
- Modify: `src/core/types.hpp`
- Modify: `src/core/cpu/cpu_state.hpp`
- Modify: `src/core/arch/riscv/rv_defs.hpp`
- Modify: `src/core/arch/riscv/trap.{hpp,cpp}`
- Modify: `src/core/arch/riscv/pmp_unit.hpp`, `trigger_unit.hpp`, `csr.hpp`, `mmu.hpp`, `runtime_helpers.hpp` (ensure `#include "core/arch/riscv/rv_defs.hpp"` wherever `PrivMode` is used)
- Modify: `src/jit/backend/tb_types.hpp`, `src/jit/backend/tb_cache.hpp`
- Modify: `src/machine/platform_config.hpp`, `src/machine/arch/riscv/riscv_cpu.cpp`, `src/machine/boards/virt/virt_board.cpp`
- Modify: `src/hw/intc/aia_controller.{hpp,cpp}`
- Test: `tests/unit/test_core.cpp`, `tests/unit/test_aia.cpp`, `tests/unit/test_chaining.cpp`, `tests/unit/test_shared_tb_store.cpp`, `tests/unit/test_csr_trap.cpp`

**Interfaces:**
- Moves `PrivMode` and `PrivModeName(PrivMode)` from `src/core/types.hpp` → `src/core/arch/riscv/rv_defs.hpp`.
- Adds `constexpr uint8_t RvPrivBankIndex(PrivMode priv) noexcept` in `src/core/arch/riscv/rv_defs.hpp`; deletes `PrivBankIndex(PrivMode)` from `src/jit/backend/tb_types.hpp` and `src/jit/backend/tb_cache.hpp`.
- Moves `TrapCause::EncodedCause()` from `src/core/cpu/cpu_state.hpp` → `constexpr uint64_t RiscvEncodeCause(const TrapCause& trap) noexcept` in `src/core/arch/riscv/trap.hpp`.
- Moves `enum class AiaMode : uint8_t` from `src/core/types.hpp` → `src/machine/platform_config.hpp`.
- Updates `AiaController` (`src/hw/intc/aia_controller.{hpp,cpp}`):
  - `AiaController(bool enable_imsic, uint32_t num_harts, std::function<void()> on_irq_wake = {}, AiaControllerConfig cfg = {});`
  - `bool ImsicEnabled() const noexcept { return imsic_ != nullptr; }` (replaces `Mode()`).

- [ ] **Step 1: Update unit tests to exercise the new arch-neutral boundaries**

- In `tests/unit/test_core.cpp`: migrate `exc.EncodedCause()` / `irq.EncodedCause()` assertions to `prism::RiscvEncodeCause(exc)` / `prism::RiscvEncodeCause(irq)` (including `core/arch/riscv/trap.hpp`).
- In `tests/unit/test_aia.cpp`: migrate `AiaController(AiaMode::APLIC, ...)` → `AiaController(/*enable_imsic=*/false, ...)` and `AiaMode::APLIC_IMSIC` → `/*enable_imsic=*/true`, verifying `aia.ImsicEnabled()`.
- In `tests/unit/test_chaining.cpp` and `tests/unit/test_shared_tb_store.cpp`: replace `prism::PrivBankIndex(PrivMode::...)` with `prism::RvPrivBankIndex(...)` or arch-neutral numeric bank constants `0U`/`1U`/`2U` (removing unnecessary `PrivMode` coupling from backend TB cache tests!).

- [ ] **Step 2: Run targeted tests to verify RED**

Run `cmake --build --preset default --target prism_core_tests prism_hw_host_tests -j 8`
Expected: FAIL (missing `RiscvEncodeCause`, `ImsicEnabled`, `AiaController(bool, ...)`).

- [ ] **Step 3: Move `PrivMode`, `TrapCause::EncodedCause()`, and `AiaMode`, and update `AiaController` + stale comments**

- Move `PrivMode` and `PrivModeName` from `src/core/types.hpp` into `src/core/arch/riscv/rv_defs.hpp`, add `RvPrivBankIndex(PrivMode)`, and ensure all `core/arch/riscv/*.hpp` files using `PrivMode` include `core/arch/riscv/rv_defs.hpp`.
- Delete `PrivBankIndex` from `src/jit/backend/tb_types.hpp` and `src/jit/backend/tb_cache.hpp`; update `src/machine/arch/riscv/riscv_cpu.cpp` to call `RvPrivBankIndex(...)`.
- Remove `TrapCause::EncodedCause()` from `src/core/cpu/cpu_state.hpp`; add `RiscvEncodeCause(const TrapCause&)` in `src/core/arch/riscv/trap.hpp` and call it in `src/core/arch/riscv/trap.cpp`.
- Move `enum class AiaMode : uint8_t` from `src/core/types.hpp` into `src/machine/platform_config.hpp`; update `src/hw/intc/aia_controller.{hpp,cpp}` to take `bool enable_imsic`; update `src/machine/boards/virt/virt_board.cpp` (`MakeIrqController` passes `mode == virt_map::AiaMode::APLIC_IMSIC`).
- Clean stale pre-refactor path comments (`src/runtime/`, `src/frontend/`, `src/ir/`) in `src/core/types.hpp` and `src/core/cpu/cpu_state.hpp`.

- [ ] **Step 4: Build, run full verification gate (CTest + DAG + script tests + clang-format)**

Run:
```bash
cmake --build --preset default -j 8 && \
ctest --preset default --output-on-failure -j 8 && \
python3 scripts/check_include_dag.py --verbose && \
python3 -m unittest discover -s tests/scripts && \
clang-format --dry-run --Werror <touched files>
```
Expected: 100% CTests PASS, 0 DAG violations, all script tests PASS, 0 formatting diffs.

- [ ] **Step 5: Commit Task 5**

```bash
git add <touched files>
git commit -m "refactor(core): move PrivMode, AiaMode, and EncodedCause out of Layer 0"
```
