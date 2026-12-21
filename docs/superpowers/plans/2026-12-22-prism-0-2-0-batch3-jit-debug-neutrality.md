# `prism` `0.2.0` Batch 3 — Layer-1 IR, JIT Backend & Arch-Neutral `debug/` Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make Layer 1 (`src/jit/ir/`, `src/jit/backend/`, and `src/debug/`) 100% guest-architecture-neutral by purifying flat IR memory/cache ops and runtime hooks, generalizing backend page-invalidation & code-cache defaults, unifying per-architecture GDB XML/register modules under `src/machine/arch/*`, and removing the `DEBUG_ARCH_ALLOWED_FILES` DAG exemption completely.

**Architecture:** Three cohesive, independently buildable and reviewable tasks directly on `main`: (1) purify `src/jit/ir/` (`CBO_ZERO` → `CACHE_ZERO_64`, collapse `IrRuntimeHooks` to single `uint8_t mem_flags` load/store callbacks, drop duplicate `IrHelperFn` and RV64 magic fault codes `5`/`7`, print & verify `mem_flags`, format `ir_ops.def`, clean stale comments); (2) purify `src/jit/backend/` (`bool napot_active` → `uint8_t inv_page_shift`, remove `GuestArch::RISCV64` default on `TbKey::arch`, drop legacy `phys_page1` param from `TbCache::Insert`, unify `SharedTbStore::kDefaultCapacityBytes = 64 MiB` and delete `Machine::kSmpCodeCacheBytes`); (3) move RV64 GDB Target XML + register marshaling into `src/machine/arch/riscv/riscv_gdb.{hpp,cpp}`, extract AArch64 GDB Target XML + register marshaling into `src/machine/arch/aarch64/a64_gdb.{hpp,cpp}` (matching `x86_gdb.{hpp,cpp}`), delegate GDB endian helpers across all 3 ISAs to `src/core/endian.hpp`, and delete `DEBUG_ARCH_ALLOWED_FILES` from `scripts/check_include_dag.py`.

**Tech Stack:** C++20, CMake/Ninja, GoogleTest (`ctest --preset default`), Python `unittest` (`tests/scripts`), `scripts/check_include_dag.py`, `clang-format`.

**Spec:** `docs/superpowers/specs/2026-12-21-prism-0-2-0-architecture-cleanup-design.md` (§3.3, §4 Stage 3, §5)

---

## Global Constraints

- **Target branch:** Direct commits on `main` (no feature branch; never push).
- **Commit style:** Grouped semantic Conventional Commits (`refactor(jit): ...`, `refactor(debug): ...`); never use `phase*` or `batch*` prefixes.
- **Code style:** Strict `.clang-format` (Google C++20, 100-column limit), `// ===...===` file banners, logical blank lines, detailed comments explaining invariants.
- **Layering gate:** `python3 scripts/check_include_dag.py --verbose` must report **0 violations** after every task — and after Task 3, `DEBUG_ARCH_ALLOWED_FILES` must no longer exist so **no** file under `src/debug/` may ever include `core/arch/*`.
- **Host backend safety:** `src/jit/backend/x86_64/x86_64_{lower,stubs}.cpp` are not compiled on the ARM64 macOS host; review every edit in those files line-by-line against `ir_ops.def`, `jit_helpers.hpp`, and `arm64_{lower,stubs}.cpp`.
- **Verification gate:** Full `ctest --preset default --output-on-failure -j 8`, `python3 -m unittest discover -s tests/scripts`, and `clang-format --dry-run --Werror` on all touched files (including `src/jit/ir/ir_ops.def`) must pass with 0 failures/diffs.

## Review Focus

1. **`GUEST_LOAD`/`GUEST_STORE` `mem_flags` verification & printing:** `ir_verifier.cpp` must reject any `GUEST_LOAD`/`GUEST_STORE` whose `inst.imm > 0xFFULL` (catching accidental truncation when packed into 8-bit `PackMemArg[31:24]`), and `ir_printer.cpp` must emit `flags=0x..` when non-zero while keeping clean output when `0` (pinned by Task 1 tests).
2. **`IrRuntimeHooks` unbound fallback codes (`0ULL`) vs explicit overrides:** Replacing RV64 magic `5ULL`/`7ULL` defaults with `0ULL` must not break any existing IR/unit tests expecting specific codes — tests that assert RV64 fault codes must bind `unbound_load_fault_code`/`unbound_store_fault_code` explicitly, and a dedicated test verifies neutral `0ULL` defaults (pinned by Task 1 tests).
3. **`LocalVaddrCache::MayContainExecPageRange` shift bounds (`inv_page_shift`):** Single-page `inv_page_shift <= kPageShift` (`12`) must take the O(1) fast path; `13..19` (including `16` = 64 KiB NAPOT) must align `vaddr` down to `1ULL << inv_page_shift` and probe every 4 KiB page in the block; `>= 20` (large multi-megabyte range) must safely return `true` once the VA-half check passes without shifting `1ULL << 64` UB or running an unbounded loop (pinned by Task 2 tests).
4. **64 MiB `SharedTbStore` single source of truth:** Removing `Machine::kSmpCodeCacheBytes` and changing `SharedTbStore::kDefaultCapacityBytes` from `128 MiB` to `64 MiB` must keep `CreateSharedTbStore(0, ...)` and `Machine` SMP mode aligned at `64 MiB` while keeping single-CPU `CodeCache::kDefaultCapacityBytes` at `128 MiB` (pinned by Task 2 tests).
5. **100% arch-neutral `src/debug/` & GDB XML parity across all 3 ISAs:** Moving `gdb_target_xml.{hpp,cpp}` → `machine/arch/riscv/riscv_gdb.{hpp,cpp}` and extracting `a64_gdb.{hpp,cpp}` must preserve byte-for-byte GDB Target XML and register read/write semantics for RV64, AArch64, and x86_64, while `check_include_dag.py` unconditionally rejects any `debug/*` → `core/arch/*` include (pinned by Task 3 C++ and Python tests).

---

### Task 1: Purify `src/jit/ir/` (`CACHE_ZERO_64`, Unified `IrRuntimeHooks`, `HelperFn`, `mem_flags` Print/Verify)

**Files:**
- Modify: `src/core/cpu/jit_helpers.hpp` (`JitHelperTable::cbo_zero` → `cache_zero_64`)
- Modify: `src/jit/ir/ir_ops.def`, `ir_block.hpp`, `ir_builder.{hpp,cpp}`, `ir_interpreter.{hpp,cpp}`, `ir_optimizer.cpp`, `ir_printer.cpp`, `ir_verifier.cpp`
- Modify: `src/jit/frontend/riscv/trans_priv.cpp`, `src/jit/frontend/aarch64/trans_a64_sys.cpp`
- Modify: `src/jit/backend/arm64/arm64_lower.cpp`, `arm64_stubs.cpp`, `src/jit/backend/x86_64/x86_64_lower.cpp`, `x86_64_stubs.cpp`
- Modify: `src/machine/arch/riscv/riscv_cpu.cpp`, `src/machine/arch/aarch64/aarch64_cpu.cpp`, `src/machine/arch/x86_64/x86_cpu.cpp`
- Modify: stale pre-refactor path comments in `src/core/arch/riscv/csr.hpp` and `src/core/arch/riscv/runtime_helpers.hpp`
- Test: `tests/unit/test_ir.cpp`, `tests/unit/test_decoder.cpp`, `tests/unit/test_translators.cpp`, `tests/unit/test_translator_tb.cpp`, `tests/unit/test_a64_frontend.cpp`, `tests/unit/test_x86_frontend.cpp`, `tests/unit/test_reg_alloc.cpp`, `tests/unit/test_machine_components.cpp`, `tests/diff/test_ir_vs_jit.cpp`, `tests/diff/test_a64_ir_vs_jit.cpp`, `tests/diff/test_x86_ir_vs_jit.cpp`

**Interfaces:**
- Produces in `src/jit/ir/ir_ops.def` & `ir_builder.hpp`:
  - `IrOp::CACHE_ZERO_64` with mnemonic `"cache_zero_64"` (replaces `IrOp::CBO_ZERO` / `"cbo.zero"`).
  - `void IrBuilder::EmitCacheZero64(TempId addr, Addr pc, uint16_t insns)` (replaces `EmitCboZero`).
- Produces in `src/core/cpu/jit_helpers.hpp`:
  - `HelperFn cache_zero_64 = nullptr;` inside `JitHelperTable` (replaces `cbo_zero`).
- Produces in `src/jit/ir/ir_interpreter.hpp`:
  - Removes `using IrHelperFn = ...;` (uses `HelperFn` from `core/cpu/jit_helpers.hpp`).
  - `IrRuntimeHooks` has single unified callbacks:
    - `std::function<bool(CpuState& cpu, Addr vaddr, MemWidth width, uint8_t mem_flags, Addr pc, uint16_t insns, uint64_t& out)> guest_load;`
    - `std::function<bool(CpuState& cpu, Addr vaddr, uint64_t val, MemWidth width, uint8_t mem_flags, Addr pc, uint16_t insns)> guest_store;`
    - `std::function<bool(CpuState& cpu, Addr vaddr, uint16_t insns, Addr pc)> cache_zero_64;`
    - `uint64_t unbound_load_fault_code = 0ULL;`
    - `uint64_t unbound_store_fault_code = 0ULL;`
- Produces in `src/jit/ir/ir_printer.cpp` & `ir_verifier.cpp`:
  - `ir_printer.cpp` prints `flags=0x{:02x}` on `GUEST_LOAD`/`GUEST_STORE` when `inst.imm != 0ULL` (and omits it when `0ULL`), and prints `cache_zero_64` for `CACHE_ZERO_64`.
  - `ir_verifier.cpp` rejects `GUEST_LOAD`/`GUEST_STORE` with `inst.imm > 0xFFULL`.

- [ ] **Step 1: Add & update failing tests in `tests/unit/test_ir.cpp`**

Add tests in `tests/unit/test_ir.cpp`:
1. `TEST(IrTest, GuestLoadStoreMemFlagsVerifyAndPrint)`:
   - Verifies `GUEST_LOAD` / `GUEST_STORE` with `mem_flags = 0x15` passes `VerifyIrBlock` and `FormatIrBlock` includes `flags=0x15`, while `mem_flags = 0` omits `flags=`.
   - Verifies `GUEST_LOAD` or `GUEST_STORE` with `inst.imm = 0x100ULL` (`> 0xFF`) is rejected by `VerifyIrBlock`.
2. `TEST(IrTest, CacheZero64AndUnifiedRuntimeHooksNeutralFaultCodes)`:
   - Verifies `EmitCacheZero64` prints `"cache_zero_64"` and invokes `hooks.cache_zero_64`.
   - Verifies default `IrRuntimeHooks{}` (unbound `guest_load`/`guest_store`/`cache_zero_64`) raises `pending_trap.code == 0ULL` (arch-neutral default).
   - Verifies unified `guest_load`/`guest_store` receives exact `uint8_t mem_flags`.

- [ ] **Step 2: Run targeted test to verify RED**

Run `cmake --build --preset default --target prism_ir_tests -j 8` (check `tests/CMakeLists.txt` for exact target name)
Expected: FAIL (missing `EmitCacheZero64`, `cache_zero_64`, `mem_flags` parameter on `guest_load`/`guest_store`).

- [ ] **Step 3: Implement IR, frontend, backend (ARM64 + x86_64), machine, and test updates**

- Rename `CBO_ZERO` → `CACHE_ZERO_64` (`"cache_zero_64"`), `EmitCboZero` → `EmitCacheZero64`, `cbo_zero` → `cache_zero_64` across `jit_helpers.hpp`, `jit/ir/*`, `jit/frontend/{riscv,aarch64}/*`, `jit/backend/{arm64,x86_64}/*`, `machine/arch/*`, and tests.
- Collapse `IrRuntimeHooks::{guest_load, guest_load_flags}` and `{guest_store, guest_store_flags}` into single `mem_flags`-taking signatures, delete `IrHelperFn` (use `HelperFn`), set `unbound_{load,store}_fault_code = 0ULL`, and update all hook builders (`riscv_cpu.cpp`, `aarch64_cpu.cpp`, `x86_cpu.cpp`, unit/diff tests).
- Add `mem_flags` printing in `ir_printer.cpp` and `inst.imm <= 0xFFULL` check in `ir_verifier.cpp`.
- Format `src/jit/ir/ir_ops.def` cleanly (`clang-format -i`), refine the `PRESERVES_GPR` comment in `src/jit/ir/ir_optimizer.cpp:534-538` ("Helpers that write an IR-cached `arch_u64` slot"), and clean stale `src/ir/` / `src/frontend/` / `src/runtime/` path comments in `ir_ops.def`, `ir_interpreter.hpp`, `csr.hpp`, `runtime_helpers.hpp`.
- Carefully line-review `src/jit/backend/x86_64/x86_64_lower.cpp` and `x86_64_stubs.cpp` since they are not compiled on ARM64 macOS.

- [ ] **Step 4: Build, run full CTest + DAG + clang-format checks**

Run:
```bash
cmake --build --preset default -j 8 && \
ctest --preset default --output-on-failure -j 8 && \
python3 scripts/check_include_dag.py --verbose && \
clang-format --dry-run --Werror <all touched files including src/jit/ir/ir_ops.def>
```
Expected: 100% CTests PASS, 0 DAG violations, 0 formatting diffs.

- [ ] **Step 5: Commit Task 1**

```bash
git add <touched files>
git commit -m "refactor(jit): purify flat IR ops, runtime hooks, and mem_flags verification"
```

---

### Task 2: Purify `src/jit/backend/` (`inv_page_shift`, `TbKey::arch`, `TbCache::Insert`, Unified 64 MiB `SharedTbStore`)

**Files:**
- Modify: `src/jit/backend/tb_types.hpp`, `src/jit/backend/local_vaddr_cache.hpp`, `src/jit/backend/tb_cache.{hpp,cpp}`, `src/jit/backend/shared_tb_store.hpp`
- Modify: `src/core/arch/riscv/runtime_helpers.{hpp,cpp}`, `src/core/arch/aarch64/a64_runtime_helpers.hpp`, `src/core/arch/x86_64/x86_runtime_helpers.{hpp,cpp}`
- Modify: `src/machine/arch_cpu.hpp`, `src/machine/execution_engine.{hpp,cpp}`, `src/machine/machine.{hpp,cpp}`, `src/machine/arch/riscv/riscv_cpu.cpp`, `src/machine/arch/aarch64/aarch64_cpu.cpp`, `src/machine/arch/x86_64/x86_cpu.cpp`
- Test: `tests/unit/test_chaining.cpp`, `tests/unit/test_shared_tb_store.cpp`, `tests/unit/test_machine_components.cpp` (plus any test calling `FlushVaddrPage` / `FlushPageBanks` / `MayContainExecPageRange` / `TbCache::Insert(..., phys_page1)`)

**Interfaces:**
- Modifies `TbKey` (`src/jit/backend/tb_types.hpp`):
  - `GuestArch arch;` (no `= GuestArch::RISCV64` default member initializer; explicit arch required).
- Modifies `LocalVaddrCache` (`src/jit/backend/local_vaddr_cache.hpp`) & `TbCache` (`src/jit/backend/tb_cache.{hpp,cpp}`):
  - `bool MayContainExecPageRange(uint8_t priv_bank, uint64_t vaddr, uint8_t inv_page_shift = static_cast<uint8_t>(kPageShift)) const noexcept;`
    - `inv_page_shift <= kPageShift`: calls `MayContainExecPage(priv_bank, vaddr)`.
    - `inv_page_shift >= 20U`: after VA-half check passes, returns `true` conservatively (avoiding large probe loops or shift UB).
    - `kPageShift < inv_page_shift < 20U`: computes `range_bytes = uint64_t{1} << inv_page_shift`, aligns `base = vaddr & ~(range_bytes - 1ULL)`, probes all `1U << (inv_page_shift - kPageShift)` 4 KiB pages.
  - `uint8_t FlushPageBanks(uint64_t vaddr, uint8_t inv_page_shift, bool asid_scoped) noexcept;`
  - `void TbCache::FlushVaddrPage(uint64_t vaddr, uint8_t inv_page_shift, bool asid_scoped);`
  - `CachedTb* TbCache::Insert(const TbKey& key, uint64_t vaddr, const CompiledTb& tb, bool is_global = false, bool is_superpage = false, uint8_t superpage_shift = 0U);` (legacy `phys_page1` parameter removed).
- Modifies runtime/machine callbacks:
  - `on_tlb_flush_page(uint64_t vaddr, uint8_t inv_page_shift, bool asid_scoped)` across `RuntimeEnv`, `A64RuntimeEnv`, `X86RuntimeEnv`, `ArchCpuHooks`, `ExecutionEngine::OnTlbFlushPage`, and `Machine`.
  - RV64 passes `env->csrs->NapotActive() ? uint8_t{16U} : static_cast<uint8_t>(kPageShift)`; AArch64 and x86_64 pass `static_cast<uint8_t>(kPageShift)`.
- Unifies `SharedTbStore::kDefaultCapacityBytes`:
  - `SharedTbStore::kDefaultCapacityBytes = 64ULL * 1024ULL * 1024ULL;` (`64 MiB`).
  - Removes `Machine::kSmpCodeCacheBytes`; `machine.cpp` and `machine.hpp` / `execution_engine.hpp` comments reference `SharedTbStore::kDefaultCapacityBytes` (`64 MiB`).

- [ ] **Step 1: Add & update failing tests in `tests/unit/test_chaining.cpp` and `tests/unit/test_shared_tb_store.cpp`**

1. In `tests/unit/test_chaining.cpp`:
   - Add `TEST(TbCacheTest, LocalVaddrCacheInvPageShiftRangesAndConservativeLargeShift)`:
     - Bind an exec TB on page `base + 7 * 4096` inside a 64 KiB block (`base = 0x100000ULL`).
     - Verify `MayContainExecPageRange(kPrivBankUser, base, 12U)` is `false` (single 4 KiB page miss).
     - Verify `MayContainExecPageRange(kPrivBankUser, base, 16U)` is `true` (64 KiB aligned range hit).
     - Verify `MayContainExecPageRange(kPrivBankUser, base + 0x100000ULL, 21U)` is `true` (conservative >= 20 shift hit in active low-half bank) while high-half address `0xFFFF'8000'0000'0000ULL` with shift `21U` is `false` (VA-half filter rejects).
   - Migrate `test_chaining.cpp:1635-1636` to set `key.phys_page1` directly on `TbKey` instead of passing legacy 4th argument to `tb_cache.Insert(...)`.
2. In `tests/unit/test_shared_tb_store.cpp`:
   - Add explicit `#include "jit/backend/tb_types.hpp"` (IWYU cleanup from Batch 2 review).
   - Assert `SharedTbStore::kDefaultCapacityBytes == 64ULL * 1024ULL * 1024ULL`.

- [ ] **Step 2: Run targeted tests to verify RED**

Run `cmake --build --preset default --target prism_jit_tests -j 8` (check exact target name in `tests/CMakeLists.txt`)
Expected: FAIL (`MayContainExecPageRange` takes `bool`, `kDefaultCapacityBytes` is `128 MiB`, `TbCache::Insert` mismatch).

- [ ] **Step 3: Implement `inv_page_shift`, `TbKey::arch`, `TbCache::Insert`, and unified 64 MiB `SharedTbStore`**

- Update `local_vaddr_cache.hpp`, `tb_cache.{hpp,cpp}`, `tb_types.hpp`, `shared_tb_store.hpp`.
- Replace `bool napot_active` with `uint8_t inv_page_shift` across `core/arch/*`, `machine/arch_cpu.hpp`, `machine/execution_engine.{hpp,cpp}`, `machine/machine.{hpp,cpp}`, and `machine/arch/*`.
- Remove `Machine::kSmpCodeCacheBytes`, update `machine.cpp` to pass `SharedTbStore::kDefaultCapacityBytes` when `shared_code_cache_bytes == 0`, and update comments in `machine.hpp` and `execution_engine.hpp`.
- Update all remaining test call sites (`FlushVaddrPage`, `FlushPageBanks`, `TbKey`).

- [ ] **Step 4: Build, run full CTest + DAG + clang-format checks**

Run:
```bash
cmake --build --preset default -j 8 && \
ctest --preset default --output-on-failure -j 8 && \
python3 scripts/check_include_dag.py --verbose && \
clang-format --dry-run --Werror <touched files>
```
Expected: 100% CTests PASS, 0 DAG violations, 0 formatting diffs.

- [ ] **Step 5: Commit Task 2**

```bash
git add <touched files>
git commit -m "refactor(jit): generalize page invalidation shift and unify SharedTbStore defaults"
```

---

### Task 3: Make `src/debug/` 100% Arch-Neutral & Unify Per-Arch GDB Modules (`riscv_gdb`, `a64_gdb`, `x86_gdb`)

**Files:**
- Delete: `src/debug/gdb_target_xml.hpp`, `src/debug/gdb_target_xml.cpp`
- Create: `src/machine/arch/riscv/riscv_gdb.hpp`, `src/machine/arch/riscv/riscv_gdb.cpp`
- Create: `src/machine/arch/aarch64/a64_gdb.hpp`, `src/machine/arch/aarch64/a64_gdb.cpp`
- Modify: `src/debug/CMakeLists.txt`, `src/machine/CMakeLists.txt`
- Modify: `src/machine/arch/riscv/riscv_cpu.{hpp,cpp}`, `src/machine/arch/aarch64/aarch64_cpu.{hpp,cpp}`, `src/machine/arch/x86_64/x86_gdb.cpp`
- Modify: `scripts/check_include_dag.py`
- Test: `tests/unit/test_gdb_stub.cpp`, `tests/scripts/test_check_include_dag.py`

**Interfaces:**
- Produces in `src/machine/arch/riscv/riscv_gdb.hpp`:
  - Preserves existing RV64 GDB constants (`kGdbRegCountGpr`, `kGdbRegPc`, `kGdbRegCountCore`, `kGdbRegFprBase`, `kGdbRegCountFpr`, `kGdbRegPriv`, `kGdbRegCsrBase`), `GdbCsrEntry`, `BuildDefaultGdbCsrList(const IsaConfig&)`, and `BuildGdbTargetXmlMap(const IsaConfig&, std::span<const GdbCsrEntry>)`.
  - Extracts RV64 register marshaling from `riscv_cpu.cpp`:
    - `bool ReadRiscvGdbReg(const CpuContext& ctx, const CsrBank& csrs, const IsaConfig& schema_isa, uint32_t regnum, std::vector<uint8_t>& out);`
    - `bool WriteRiscvGdbReg(CpuContext& ctx, CsrBank& csrs, Mmu& mmu, const IsaConfig& schema_isa, uint32_t regnum, std::span<const uint8_t> data, const std::function<void(uint8_t)>& apply_csr_changes);`
    *(Exact helper parameters may follow `x86_gdb.hpp`'s style cleanly as long as `RiscvCpu::{ReadGdbReg, WriteGdbReg}` become thin 1-line delegations with identical behavior!)*
- Produces in `src/machine/arch/aarch64/a64_gdb.hpp`:
  - Extracts AArch64 GDB register constants, `BuildA64GdbTargetXmlMap()`, `ReadA64GdbReg(...)`, and `WriteA64GdbReg(...)` from `aarch64_cpu.cpp` (mirroring `x86_gdb.hpp`).
- Modifies `src/machine/arch/riscv/riscv_gdb.cpp`, `src/machine/arch/aarch64/a64_gdb.cpp`, `src/machine/arch/x86_64/x86_gdb.cpp`:
  - Delegates `LoadLe32/64` and `StoreLe32/64` byte conversions to `src/core/endian.hpp` (`prism::LoadLe32/64`, `prism::StoreLe32/64`).
- Modifies `scripts/check_include_dag.py`:
  - Deletes `DEBUG_ARCH_ALLOWED_FILES` completely so **any** file under `src/debug/` including `core/arch/*` fails with `"forbidden arch-specific include ... from arch-neutral debug/ file"`.

- [ ] **Step 1: Update `tests/scripts/test_check_include_dag.py` and `tests/unit/test_gdb_stub.cpp` to verify RED**

- In `tests/scripts/test_check_include_dag.py`:
  - Remove `"debug/gdb_target_xml.cpp": '#include "core/arch/riscv/csr.hpp"\n'` from `test_valid_multi_arch_layout_passes` (replace with `"machine/arch/riscv/riscv_gdb.cpp": '#include "core/arch/riscv/csr.hpp"\n'`).
  - Update `test_forbids_debug_stub_arch_include` (or add assertion) verifying even `"debug/gdb_target_xml.cpp": '#include "core/arch/riscv/csr.hpp"\n'` is now rejected as a violation!
- In `tests/unit/test_gdb_stub.cpp`:
  - Change `#include "debug/gdb_target_xml.hpp"` → `#include "machine/arch/riscv/riscv_gdb.hpp"`.

- [ ] **Step 2: Run DAG script test to verify RED**

Run `python3 -m unittest tests/scripts/test_check_include_dag.py`
Expected: FAIL (`debug/gdb_target_xml.cpp` is still exempt in `DEBUG_ARCH_ALLOWED_FILES`).

- [ ] **Step 3: Move RV64 GDB, extract AArch64 GDB, deduplicate GDB endian helpers, and tighten `check_include_dag.py`**

- Move `src/debug/gdb_target_xml.{hpp,cpp}` → `src/machine/arch/riscv/riscv_gdb.{hpp,cpp}`, extract RV64 `ReadGdbReg`/`WriteGdbReg` from `riscv_cpu.cpp`, and have `RiscvCpu` delegate to `riscv_gdb`.
- Extract AArch64 GDB Target XML and `ReadGdbReg`/`WriteGdbReg` from `aarch64_cpu.cpp` → `src/machine/arch/aarch64/a64_gdb.{hpp,cpp}`, and have `Aarch64Cpu` delegate to `a64_gdb`.
- Delegate duplicated LE byte-packing helpers in `riscv_gdb.cpp`, `a64_gdb.cpp`, and `x86_gdb.cpp` to `src/core/endian.hpp`.
- Update `src/debug/CMakeLists.txt` (remove `gdb_target_xml.cpp`, update banner comment) and `src/machine/CMakeLists.txt` (add `arch/aarch64/a64_gdb.cpp` and `arch/riscv/riscv_gdb.cpp`).
- Delete `DEBUG_ARCH_ALLOWED_FILES` and update docstrings/comments in `scripts/check_include_dag.py`.

- [ ] **Step 4: Build, run full verification gate (CTest + DAG + script tests + clang-format)**

Run:
```bash
cmake --build --preset default -j 8 && \
ctest --preset default --output-on-failure -j 8 && \
python3 scripts/check_include_dag.py --verbose && \
python3 -m unittest discover -s tests/scripts && \
clang-format --dry-run --Werror <touched files>
```
Expected: 100% CTests PASS (including all RV64/AArch64/x86_64 GDB tests), 0 DAG violations, 51+ script tests PASS, 0 formatting diffs.

- [ ] **Step 5: Commit Task 3**

```bash
git add -A src/debug/ src/machine/ scripts/check_include_dag.py tests/unit/test_gdb_stub.cpp tests/scripts/test_check_include_dag.py
git commit -m "refactor(debug,machine): make src/debug arch-neutral and unify per-arch GDB modules"
```
