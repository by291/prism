# Prism 0.2.0 Batch 5 — Oversized Production & Test File Splitting Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Split all 13 oversized production `.cpp` files (under ~1,200 LOC per TU) and all 8 monolithic 3k–4.6k LOC C++ test files (under ~1,500 LOC per TU) along natural domain seams, and deduplicate repeated TCP/RFB/HTTP helpers in `tests/system/*.py` into `tests/system/helpers.py`, with zero public API breakage, zero DAG violations, and 100% CTest / script-test preservation.

**Architecture:** Every split is a behavior-preserving modular decomposition inside the existing 6 static libraries (`prism_core`, `prism_debug`, `prism_host`, `prism_jit`, `prism_hw`, `prism_machine`) and 6 layered CTest executables — zero new `CMakeLists.txt` files are created. Shared TU-private helpers live in sibling `*_internal.hpp` headers (using `inline` helpers or declared free functions inside module-private `*_detail` namespaces) with strict header hygiene (zero third-party OS/C headers in `.hpp` files, zero `constexpr` `.rodata` regressions).

**Tech Stack:** C++20, CMake + Ninja (`--preset default`), GoogleTest, Python 3 (`unittest` + `pytest`), `clang-format`, `scripts/check_include_dag.py`.

**Spec:** `docs/superpowers/specs/2026-12-21-prism-0-2-0-architecture-cleanup-design.md` (§3.5 Oversized Source & Test File Splitting, §4 Stage 5).

## Global Constraints

- **Branch & commits:** Commit directly on `main` using grouped Conventional Commits (`refactor(core): ...`, `refactor(jit): ...`, `refactor(host): ...`, `test(x86): ...`, `test(unit): ...`, `test(system): ...`). NEVER push unless requested; NEVER use `phase*` or `batch*` commit prefixes.
- **No new `CMakeLists.txt` files:** Only update the existing `src/core/CMakeLists.txt`, `src/jit/CMakeLists.txt`, `src/host/CMakeLists.txt`, and `tests/CMakeLists.txt`.
- **Target LOC discipline:** Keep split production `.cpp` files under ~1,200 LOC and split unit/diff test `.cpp` files under ~1,500 LOC (unless a single atomic domain table or test case naturally sits slightly above).
- **Zero public API or test-name regressions:** All existing public headers (`x86_simd_helpers.hpp`, `x86_fp_helpers.hpp`, `x86_runtime_helpers.hpp`, `x86_mmu.hpp`, `a64_simd_helpers.hpp`, `csr.hpp`, `x86_decoder.hpp`, `fuse_server.hpp`, `host_audio_backend.hpp`, `vnc_server.hpp`) remain source-compatible for all external callers. Every existing `TEST(...)` / `TEST_F(...)` / `TEST_P(...)` keeps its exact suite and test name so CTest discovers the exact same **638 tests** (plus any new unit tests added to `tests/scripts/`).
- **Header & DAG hygiene:** `python3 scripts/check_include_dag.py --verbose` must pass with **0 violations**. No `.hpp` file may include `AudioToolbox/`, `uv.h`, `libslirp.h`, `spdlog/`, or `Hypervisor/`. Only `src/jit/backend/*/*_emitter.hpp` and `trampoline.hpp` may include `asmjit/`.
- **Code style:** Every new or touched `.hpp`/`.cpp` file carries the `// ===...===` top banner, logical blank lines, concise invariants/comments, and passes `clang-format --dry-run --Werror` with 0 diffs and 0 compiler warnings.
- **macOS build/git sandbox note:** On this macOS Apple Silicon host, `cmake --build`, `ctest`, and `git add`/`git commit` access paths outside the standard sandbox (vcpkg / `.git/index.lock`); run them with `BypassSandbox: true` when sandboxed execution is blocked.

## Review Focus

1. **OS header containment in `src/host/audio/`:** `scripts/check_include_dag.py` forbids `AudioToolbox/` in any `.hpp` file. `coreaudio_backend.hpp` MUST use an opaque pImpl (`class CoreAudioOutput`) so `#include <AudioToolbox/AudioToolbox.h>` stays 100% inside `coreaudio_backend.cpp` under `#ifdef __APPLE__`. Verified by `check_include_dag.py --verbose` in Task 4.
2. **Uncompiled `x86_64` host backend on macOS arm64:** `src/jit/backend/x86_64/x86_64_lower.cpp` and `x86_64_lower_alu.cpp` are not compiled on this Apple Silicon host. Task 3 implementer and reviewer MUST inspect every include, symbol, `EmitCtx` method call, and declaration in `x86_64_emitter.hpp` / `x86_64_lower_alu.cpp` / `x86_64_lower.cpp` line-by-line (plus run `clang-format` and `check_include_dag.py` on them) to guarantee zero Linux/x86_64 build breaks.
3. **`constexpr` `.rodata` preservation in `x86_decode_tables.{hpp,cpp}` and `csr_table.cpp`:** Splitting `x86_decoder.cpp` and `csr.cpp` MUST NOT degrade `kMap1`/`kMap0F`/`kMap0F38`/`kMap0F3A`/`kSimdQuadTable` or `CsrStaticTable` into runtime-initialized globals. Keep them `inline constexpr` or `extern const` backed by `constexpr`/`constinit` definitions with `static_assert` validation intact (verified in Tasks 2 & 3).
4. **Zero CTest test drops or accidental duplicates during monolithic test splits:** Compare `ctest --preset default -N` test count (exact `638` tests, 0 duplicate names, 0 missing tests) before and after Tasks 5 and 6.
5. **System test helper parity & standalone regression coverage:** Extracting `tests/system/helpers.py` touches 6 system test files whose full Linux boot tests are not run on every unit-test pass. Task 7 pins `pick_free_tcp_port`, `rfb38_connect`, `rfb_fetch_raw_rect`, `parse_linux_input_events`, and `start_payload_http_server` / `probe_tcp_hostfwd` with a real loopback unittest suite in `tests/scripts/test_system_helpers.py` AND syntax/import-checks every touched `tests/system/*.py` file (`python3 -m py_compile` + `pytest --collect-only` if available).

---

## File Structure Overview

### Production Source Splits (13 Oversized Files)

| # | Existing File (Current LOC) | New / Resulting Files | Task |
|---|---|---|---|
| 1 | `src/core/arch/x86_64/x86_simd_helpers.cpp` (3,039) | `x86_simd_internal.hpp`, `x86_simd_int.cpp`, `x86_simd_fp.cpp`, `x86_simd_sse4.cpp` *(delete `x86_simd_helpers.cpp`)* | Task 1 |
| 2 | `src/core/arch/x86_64/x86_fp_helpers.cpp` (1,865) | `x86_sse_fp_helpers.cpp`, `x86_x87_helpers.cpp` *(delete `x86_fp_helpers.cpp`)* | Task 1 |
| 3 | `src/core/arch/x86_64/x86_runtime_helpers.cpp` (2,084) | `x86_runtime_internal.hpp`, `x86_mem_helpers.cpp`, `x86_sys_helpers.cpp`, `x86_runtime_helpers.cpp` | Task 1 |
| 4 | `src/core/arch/x86_64/x86_mmu.cpp` (1,753) | `x86_mmu_atomic.cpp`, `x86_mmu.cpp` *(note: `x86_page_table_walker.cpp` already exists at 271 LOC)* | Task 1 |
| 5 | `src/core/arch/aarch64/a64_simd_helpers.cpp` (1,962) | `a64_simd_internal.hpp`, `a64_simd_int.cpp`, `a64_simd_fp.cpp` *(delete `a64_simd_helpers.cpp`)* | Task 2 |
| 6 | `src/core/arch/riscv/csr.cpp` (1,645) | `csr_internal.hpp`, `csr_table.cpp`, `csr.cpp` | Task 2 |
| 7 | `src/jit/frontend/x86_64/x86_decoder.cpp` (2,859) | `x86_decode_tables.hpp`, `x86_decode_tables.cpp`, `x86_decode_x87.cpp`, `x86_decoder.cpp` | Task 3 |
| 8 | `src/jit/frontend/x86_64/trans_x86_fp_simd.cpp` (1,639) | `trans_x86_fp_internal.hpp`, `trans_x86_x87.cpp`, `trans_x86_simd.cpp` *(delete `trans_x86_fp_simd.cpp`)* | Task 3 |
| 9 | `src/jit/backend/arm64/arm64_lower.cpp` (1,543) | `arm64_lower_alu.cpp`, `arm64_lower.cpp` *(declarations added to `arm64_emitter.hpp`)* | Task 3 |
| 10 | `src/jit/backend/x86_64/x86_64_lower.cpp` (1,744) | `x86_64_lower_alu.cpp`, `x86_64_lower.cpp` *(declarations added to `x86_64_emitter.hpp`)* | Task 3 |
| 11 | `src/host/fs/fuse_server.cpp` (1,916) | `fuse_ops_meta.cpp`, `fuse_ops_io.cpp`, `fuse_server.cpp` | Task 4 |
| 12 | `src/host/audio/host_audio_backend.cpp` (1,228) | `wav_audio_backend.{hpp,cpp}`, `coreaudio_backend.{hpp,cpp}`, `host_audio_backend.cpp` | Task 4 |
| 13 | `src/host/display/vnc_server.cpp` (1,124) | `vnc_protocol.cpp`, `vnc_server.cpp` | Task 4 |

### Monolithic Test Splits (8 Files) & System Helper Extraction

| # | Existing File (Current LOC) | New / Resulting Files | Task |
|---|---|---|---|
| 1 | `tests/unit/test_x86_frontend.cpp` (4,651) | `x86_frontend_test_helpers.hpp`, `test_x86_decoder.cpp`, `test_x86_trans_int.cpp`, `test_x86_trans_fp_simd.cpp`, `test_x86_trans_sys.cpp` | Task 5 |
| 2 | `tests/diff/test_x86_ir_vs_jit.cpp` (4,052) | `x86_diff_test_helpers.hpp`, `test_x86_diff_int.cpp`, `test_x86_diff_fp_simd.cpp`, `test_x86_diff_sys.cpp` | Task 5 |
| 3 | `tests/unit/test_x86_baremetal.cpp` (3,297) | `x86_baremetal_test_helpers.hpp`, `test_x86_baremetal_int.cpp`, `test_x86_baremetal_sys_fp.cpp` | Task 5 |
| 4 | `tests/unit/test_x86_q35.cpp` (3,522) | `x86_q35_test_helpers.hpp`, `test_x86_q35_platform.cpp`, `test_x86_q35_apic_acpi.cpp`, `test_x86_q35_smp_virtio.cpp` | Task 5 |
| 5 | `tests/unit/test_gdb_stub.cpp` (4,283) | `gdb_test_helpers.hpp`, `test_gdb_rsp.cpp`, `test_gdb_riscv.cpp`, `test_gdb_aarch64.cpp`, `test_gdb_x86.cpp` | Task 6 |
| 6 | `tests/unit/test_virtio_fs.cpp` (3,299) | `virtio_fs_test_helpers.hpp`, `test_virtio_fs_ops.cpp`, `test_virtio_fs_dax_async.cpp` | Task 6 |
| 7 | `tests/unit/test_devices.cpp` (3,853) | `devices_test_helpers.hpp`, `test_devices_intc_timer.cpp`, `test_devices_uart_rtc_bus.cpp`, `test_devices_virtio.cpp` | Task 6 |
| 8 | `tests/unit/test_machine_components.cpp` (3,313) | `machine_components_test_helpers.hpp`, `test_machine_config_board.cpp`, `test_machine_runtime_smp.cpp` | Task 6 |
| 9 | 6 `tests/system/*.py` files | `tests/system/helpers.py` + `tests/scripts/test_system_helpers.py` | Task 7 |

---

### Task 1: Split x86_64 Core SIMD, FP, Runtime, and MMU Atomic Helpers

**Files:**
- Create: `src/core/arch/x86_64/x86_simd_internal.hpp`
- Create: `src/core/arch/x86_64/x86_simd_int.cpp`
- Create: `src/core/arch/x86_64/x86_simd_fp.cpp`
- Create: `src/core/arch/x86_64/x86_simd_sse4.cpp`
- Delete: `src/core/arch/x86_64/x86_simd_helpers.cpp`
- Create: `src/core/arch/x86_64/x86_sse_fp_helpers.cpp`
- Create: `src/core/arch/x86_64/x86_x87_helpers.cpp`
- Delete: `src/core/arch/x86_64/x86_fp_helpers.cpp`
- Create: `src/core/arch/x86_64/x86_runtime_internal.hpp`
- Create: `src/core/arch/x86_64/x86_mem_helpers.cpp`
- Create: `src/core/arch/x86_64/x86_sys_helpers.cpp`
- Modify: `src/core/arch/x86_64/x86_runtime_helpers.cpp`
- Create: `src/core/arch/x86_64/x86_mmu_atomic.cpp`
- Modify: `src/core/arch/x86_64/x86_mmu.cpp`
- Modify: `src/core/CMakeLists.txt`

**Interfaces:**
- Consumes: Existing public headers `x86_simd_helpers.hpp`, `x86_fp_helpers.hpp`, `x86_runtime_helpers.hpp`, `x86_mmu.hpp` (zero public signature changes).
- Produces:
  - `src/core/arch/x86_64/x86_simd_internal.hpp` (`namespace prism::x86_simd_detail`): `inline` env/fault/LE utilities, `struct Vec128` + saturation/lane accessors, and `EvalPcmpStr(...)` declaration consumed by `x86_simd_int.cpp`, `x86_simd_fp.cpp`, and `x86_simd_sse4.cpp`.
  - `src/core/arch/x86_64/x86_runtime_internal.hpp` (`namespace prism::x86_rt_detail`): shared `inline` env/fault/ring/segment/flag helpers currently in the anonymous namespace of `x86_runtime_helpers.cpp` (lines 21–368), consumed by `x86_mem_helpers.cpp`, `x86_sys_helpers.cpp`, and `x86_runtime_helpers.cpp`.

- [ ] **Step 1: Split `x86_simd_helpers.cpp` (3,039 LOC) into `x86_simd_internal.hpp` + 3 focused TUs**

Move shared `Vec128`, env/fault/LE helpers, and saturation utilities (lines 45–234) into `src/core/arch/x86_64/x86_simd_internal.hpp` inside `namespace prism::x86_simd_detail` (all `inline` or `constexpr`). Split the C-ABI entrypoints and their private helpers cleanly across:
- `src/core/arch/x86_64/x86_simd_fp.cpp` (~750 LOC): SSE/SSE2/SSE3/SSE4.1 FP execution helpers + `HelperX86LoadXmm`, `HelperX86StoreXmm`, `HelperX86SseFpExec`.
- `src/core/arch/x86_64/x86_simd_int.cpp` (~1,100 LOC): SIMD integer memory operand sizing helpers + `HelperX86SimdIntExec` (calling `x86_simd_detail::EvalPcmpStr(...)` defined in `x86_simd_sse4.cpp` for SSE4.2 string-compare opcodes, or moving SSE4.2 string/blend/extract helpers cleanly so both files stay under ~1,150 LOC).
- `src/core/arch/x86_64/x86_simd_sse4.cpp` (~950 LOC): SSE4.2 `PCMPESTRM`/`PCMPESTRI`/`PCMPISTRM`/`PCMPISTRI` engine + x87 helper subroutines + `HelperX86X87Exec`, `HelperX86FxsaveFxrstor`, `HelperX86Crc32`, `HelperX86Clts`.
Delete `src/core/arch/x86_64/x86_simd_helpers.cpp`.

- [ ] **Step 2: Split `x86_fp_helpers.cpp` (1,865 LOC) into `x86_sse_fp_helpers.cpp` and `x86_x87_helpers.cpp`**

Keep `src/core/arch/x86_64/x86_fp_helpers.hpp` unchanged:
- `src/core/arch/x86_64/x86_sse_fp_helpers.cpp` (~730 LOC): rounding-mode mapping, `X86HardFloatTraits<float/double>`, SSE/SSE2/SSE4.1 `f32`/`f64` operations, precision/signed-integer conversions, and Castagnoli `CRC32`.
- `src/core/arch/x86_64/x86_x87_helpers.cpp` (~1,150 LOC): x87 CW/SW helpers, exact 80-bit IEEE constants, 80-bit stack/arithmetic/reductions/compares, constants/stack manipulation, 28B/108B env save/restore, and transcendentals.
Delete `src/core/arch/x86_64/x86_fp_helpers.cpp`.

- [ ] **Step 3: Split `x86_runtime_helpers.cpp` (2,084 LOC) into `x86_runtime_internal.hpp`, `x86_mem_helpers.cpp`, `x86_sys_helpers.cpp`, and `x86_runtime_helpers.cpp`**

Move the shared anonymous-namespace helpers (lines 21–368: env access, trap raising, ring/segment checks, flag commit helpers) into `src/core/arch/x86_64/x86_runtime_internal.hpp` (`namespace prism::x86_rt_detail`, `inline`). Split the `HelperX86*` functions across:
- `src/core/arch/x86_64/x86_mem_helpers.cpp` (~650 LOC): `HelperX86LoadSlow`, `HelperX86StoreSlow`, `HelperX86AtomicRmw`, `HelperX86Cmpxchg`, `HelperX86Cmpxchg16b`, `HelperX86RepString`.
- `src/core/arch/x86_64/x86_sys_helpers.cpp` (~1,050 LOC): `HelperX86IoIn`, `HelperX86IoOut`, `HelperX86Cpuid`, `HelperX86Rdmsr`, `HelperX86Wrmsr`, `HelperX86ReadCr`, `HelperX86WriteCr`, `HelperX86Rdtsc`, `HelperX86Invlpg`, `HelperX86Syscall`, `HelperX86Sysret`, `HelperX86Iretq`, `HelperX86Retf`, `HelperX86Hlt`, `HelperX86LgdtLidt`, `HelperX86LtrLldt`, `HelperX86LoadSeg`, `HelperX86SgdtSidt`, `HelperX86StrSldt`, `HelperX86ReadSeg`, `HelperX86ReadSegBase`, `HelperX86FarJumpCall`, `HelperX86Lmsw`, `HelperX86Smsw`, `HelperX86SegQuery`, `HelperX86ReadDr`, `HelperX86WriteDr`, `HelperX86CliSti`, `HelperX86StacClac`, `HelperX86Popf`, `HelperX86Swapgs`, `HelperX86Trap`.
- `src/core/arch/x86_64/x86_runtime_helpers.cpp` (~250 LOC): `HelperX86ComputeRflags`, `HelperX86EvalCond`, `HelperX86DivU64`, `HelperX86DivS64`, and `DefaultX86HelperTable()` (or `MakeX86HelperTable`).

- [ ] **Step 4: Split `X86Mmu` atomic RMW/CAS methods out of `x86_mmu.cpp` (1,753 LOC) into `x86_mmu_atomic.cpp`**

`src/core/arch/x86_64/x86_page_table_walker.cpp` (271 LOC) already exists separately. Move `X86Mmu::AtomicRmw`, `X86Mmu::AtomicCmpxchg`, and `X86Mmu::AtomicCmpxchg16b` plus their atomic-only file-local helpers (approx. lines 1117–1613, ~550 LOC) into `src/core/arch/x86_64/x86_mmu_atomic.cpp`, bringing `x86_mmu.cpp` down to ~1,200 LOC. Both TUs automatically inherit `-fno-strict-aliasing` from `prism_core`.

- [ ] **Step 5: Update `src/core/CMakeLists.txt` and verify build, tests, DAG, and formatting**

Replace removed `.cpp` entries with the new `.cpp` entries in alphabetical order under the x86_64 section of `src/core/CMakeLists.txt`. Run:
- `python3 scripts/check_include_dag.py --verbose` (Expected: 0 violations)
- `clang-format --dry-run --Werror src/core/arch/x86_64/*.{hpp,cpp}` (Expected: 0 diffs)
- `cmake --build --preset default -j 8 && ctest --preset default --output-on-failure -j 8` (Expected: 0 warnings on touched files, 638/638 tests pass)
- Verify line counts (`wc -l src/core/arch/x86_64/*.cpp`): every split `.cpp` under ~1,250 LOC.

- [ ] **Step 6: Commit Task 1**

```bash
git add -A src/core/arch/x86_64 src/core/CMakeLists.txt
git commit -m "refactor(core): split x86_64 SIMD, FP, runtime, and MMU atomic helpers"
```

---

### Task 2: Split AArch64 SIMD Helpers and RISC-V Static CSR Table

**Files:**
- Create: `src/core/arch/aarch64/a64_simd_internal.hpp`
- Create: `src/core/arch/aarch64/a64_simd_fp.cpp`
- Create: `src/core/arch/aarch64/a64_simd_int.cpp`
- Delete: `src/core/arch/aarch64/a64_simd_helpers.cpp`
- Create: `src/core/arch/riscv/csr_internal.hpp`
- Create: `src/core/arch/riscv/csr_table.cpp`
- Modify: `src/core/arch/riscv/csr.cpp`
- Modify: `src/core/CMakeLists.txt`

**Interfaces:**
- Consumes: Existing `a64_simd_helpers.hpp` and `csr.hpp` (unchanged for all external callers).
- Produces:
  - `src/core/arch/aarch64/a64_simd_internal.hpp` (`namespace prism::a64_simd_detail`): `struct VReg`, lane read/write utilities, saturation/rounding helpers, and internal declarations `ExecA64FpGroup(...)` (defined in `a64_simd_fp.cpp`) and `ExecA64SimdGroup(...)` (defined in `a64_simd_int.cpp`).
  - `src/core/arch/riscv/csr_internal.hpp` (`namespace prism::csr_detail`): `const BuiltinCsrEntry* LookupBuiltinCsr(uint16_t addr) noexcept` and `std::span<const BuiltinCsrEntry> AllBuiltinCsrs() noexcept` (matching `CsrStaticTable`'s exact entry struct) backed by the `constexpr` / `consteval`-validated table in `csr_table.cpp`.

- [ ] **Step 1: Split `a64_simd_helpers.cpp` (1,962 LOC) into `a64_simd_internal.hpp`, `a64_simd_fp.cpp`, and `a64_simd_int.cpp`**

Move `struct VReg` and shared lane/FP/saturation helpers (lines 24–230) into `src/core/arch/aarch64/a64_simd_internal.hpp` (`namespace prism::a64_simd_detail`). Split the implementation across:
- `src/core/arch/aarch64/a64_simd_fp.cpp` (~650 LOC): scalar FP execution (`A64FpGroup`) + scalar FP / vector FP C-ABI entrypoints (plus FP sub-dispatch called from `A64SimdGroup` if needed to keep `a64_simd_int.cpp` comfortably under ~1,200 LOC!).
- `src/core/arch/aarch64/a64_simd_int.cpp` (~1,150 LOC): 128-bit ASIMD/NEON integer, logical, shift, permute, table, and polynomial execution (`A64SimdGroup`) + C-ABI SIMD entrypoint.
Delete `src/core/arch/aarch64/a64_simd_helpers.cpp`.

- [ ] **Step 2: Split `csr.cpp` (1,645 LOC) into `csr_internal.hpp`, `csr_table.cpp`, and `csr.cpp`**

Move the 62-entry `constexpr` `CsrStaticTable`, its `consteval`-validated O(1) lookup index builder, and the static read/write CSR handler thunks (lines 14–1094) into `src/core/arch/riscv/csr_table.cpp`, exposing only the minimal lookup interface through `src/core/arch/riscv/csr_internal.hpp` (using `friend struct csr_detail::CsrTableAccess` if handlers touch private `CsrBank` fields — zero changes to public `CsrBank` API). Retain `CsrBank` lifecycle, custom CSR overlay, access gating, timer/IRQ/PMP/Sdtrig methods (~580 LOC) in `src/core/arch/riscv/csr.cpp`. Keep all `static_assert` table invariants intact so the table stays 100% `.rodata` `constexpr`.

- [ ] **Step 3: Update `src/core/CMakeLists.txt` and verify**

Update `src/core/CMakeLists.txt` (`arch/aarch64/a64_simd_fp.cpp`, `arch/aarch64/a64_simd_int.cpp`, `arch/riscv/csr_table.cpp`). Run:
- `python3 scripts/check_include_dag.py --verbose` (Expected: 0 violations)
- `clang-format --dry-run --Werror src/core/arch/aarch64/a64_simd_*.{hpp,cpp} src/core/arch/riscv/csr*.{hpp,cpp}` (Expected: 0 diffs)
- `cmake --build --preset default -j 8 && ctest --preset default --output-on-failure -j 8` (Expected: 0 warnings, 638/638 tests pass)

- [ ] **Step 4: Commit Task 2**

```bash
git add -A src/core/arch/aarch64 src/core/arch/riscv src/core/CMakeLists.txt
git commit -m "refactor(core): split AArch64 SIMD helpers and RISC-V static CSR table"
```

---

### Task 3: Split x86_64 Decoder, FP/SIMD Translator, and ARM64/x86_64 Native Lowerers

**Files:**
- Create: `src/jit/frontend/x86_64/x86_decode_tables.hpp`
- Create: `src/jit/frontend/x86_64/x86_decode_tables.cpp`
- Create: `src/jit/frontend/x86_64/x86_decode_x87.cpp`
- Modify: `src/jit/frontend/x86_64/x86_decoder.cpp`
- Create: `src/jit/frontend/x86_64/trans_x86_fp_internal.hpp`
- Create: `src/jit/frontend/x86_64/trans_x86_x87.cpp`
- Create: `src/jit/frontend/x86_64/trans_x86_simd.cpp`
- Delete: `src/jit/frontend/x86_64/trans_x86_fp_simd.cpp`
- Modify: `src/jit/backend/arm64/arm64_emitter.hpp`
- Create: `src/jit/backend/arm64/arm64_lower_alu.cpp`
- Modify: `src/jit/backend/arm64/arm64_lower.cpp`
- Modify: `src/jit/backend/x86_64/x86_64_emitter.hpp`
- Create: `src/jit/backend/x86_64/x86_64_lower_alu.cpp`
- Modify: `src/jit/backend/x86_64/x86_64_lower.cpp`
- Modify: `src/jit/CMakeLists.txt`

**Interfaces:**
- Consumes: Existing `x86_decoder.hpp`, `x86_translator_internal.hpp`, `arm64_emitter.hpp`, `x86_64_emitter.hpp`.
- Produces:
  - `src/jit/frontend/x86_64/x86_decode_tables.hpp` (`namespace prism::x86_dec_detail`): `OpcodeEntry`, `SimdQuadEntry`, `ByteReader`, `extern const std::array<OpcodeEntry, 256> kMap1`, `kMap0F`, `kMap0F38`, `kMap0F3A`, `extern const std::array<SimdQuadEntry, ...> kSimdQuadTable` (defined `constinit` from `constexpr` builders in `x86_decode_tables.cpp` so they reside in `.rodata` with zero runtime initialization and compile once!), plus `DecodeModRmSib(...)` and `DecodeX87Escape(...)` declarations.
  - `src/jit/frontend/x86_64/trans_x86_fp_internal.hpp` (`namespace prism::x86_fp_detail`): compile-time CR0/CR4 FP & SIMD trap gate helpers + `CALL_HELPER` emission utilities + `bool TranslateX86X87(X86TransCtx& ctx, const X86DecodedInsn& insn)` declaration.
  - `arm64_emitter.hpp` (`namespace prism::arm64_detail`): adds `EmitCmpImm64`, `EmitAluAndShiftInst`, `EmitBitmanipAndExtInst` declarations (defined in `arm64_lower_alu.cpp`).
  - `x86_64_emitter.hpp` (`namespace prism::x86_64_detail`): adds `EmitCmpImm64`, `EmitAluAndShiftInst`, `EmitBitmanipAndExtInst` declarations (defined in `x86_64_lower_alu.cpp`).

- [ ] **Step 1: Split `x86_decoder.cpp` (2,859 LOC) into `x86_decode_tables.{hpp,cpp}`, `x86_decode_x87.cpp`, and `x86_decoder.cpp`**

- `x86_decode_tables.hpp` (~300 LOC): `OpcodeEntry`, `SimdQuadEntry`, `ByteReader`, `extern const` declarations for the 4 maps + `kSimdQuadTable`, plus `DecodeModRmSib` / `DecodeX87Escape` declarations in `namespace prism::x86_dec_detail`.
- `x86_decode_tables.cpp` (~700 LOC): `constinit const` definitions of `kMap1`, `kMap0F`, `kMap0F38`, `kMap0F3A`, and `kSimdQuadTable` built via `consteval`/`constexpr` lambdas (preserving 100% `.rodata` table-driven design!).
- `x86_decode_x87.cpp` (~520 LOC): dedicated x87 escape decoder (`D8..DF`, memory & register forms).
- `x86_decoder.cpp` (~1,150 LOC): operand/address width & prefix helpers, ModR/M/SIB/displacement/immediate decoders, and top-level `DecodeX86Insn`.

- [ ] **Step 2: Split `trans_x86_fp_simd.cpp` (1,639 LOC) into `trans_x86_fp_internal.hpp`, `trans_x86_x87.cpp`, and `trans_x86_simd.cpp`**

- `trans_x86_fp_internal.hpp` (~230 LOC): CR0/CR4 FP & SIMD trap gates + structured `CALL_HELPER` emission utilities (`inline`) + `TranslateX86X87` declaration.
- `trans_x86_x87.cpp` (~450 LOC): all x87 instruction translation (`FLD`/`FST`/`FADD`/transcendentals/`FWAIT`/`FNSTENV`/etc.) exposed via `TranslateX86X87`.
- `trans_x86_simd.cpp` (~1,050 LOC): inline XMM fast paths, SSE/SSE2/SSE3/SSSE3/SSE4.1/SSE4.2/MMX/CRC32/FXSAVE/MXCSR translation + `TranslateX86FpSimd` delegating x87 opcodes to `TranslateX86X87`.
Delete `src/jit/frontend/x86_64/trans_x86_fp_simd.cpp`.

- [ ] **Step 3: Split `arm64_lower.cpp` (1,543 LOC) into `arm64_lower_alu.cpp` and `arm64_lower.cpp`**

Move `EmitAddSubImm32`, `EmitAddSubImm64`, `EmitCmpImm64`, `EmitSignedDivRem`, `EmitUnsignedDivRem`, `EmitArm64Clmul`, `EmitAluAndShiftInst`, and `EmitBitmanipAndExtInst` (plus their ALU-only helpers) into `src/jit/backend/arm64/arm64_lower_alu.cpp` (~950 LOC). Keep `EmitStateAndMoveInst`, `EmitMemoryInst`, `EmitControlAndExitInst`, `EmitInstBody`, `EmitInst` (~600 LOC) in `arm64_lower.cpp`. Declare `EmitCmpImm64`, `EmitAluAndShiftInst`, and `EmitBitmanipAndExtInst` in `arm64_emitter.hpp`.

- [ ] **Step 4: Split `x86_64_lower.cpp` (1,744 LOC) into `x86_64_lower_alu.cpp` and `x86_64_lower.cpp` (with strict line-by-line review)**

Move `EmitX86Cpop`, `EmitX86Clmul`, `EmitSignedDivRem`, `EmitUnsignedDivRem`, `EmitVarShift`, `EmitCmpImm64`, `EmitAluAndShiftInst`, and `EmitBitmanipAndExtInst` (plus ALU-only helpers) into `src/jit/backend/x86_64/x86_64_lower_alu.cpp` (~1,050 LOC). Keep `EmitStateAndMoveInst`, `EmitMemoryInst`, `EmitControlAndExitInst`, `EmitInstBody`, `EmitInst` (~700 LOC) in `x86_64_lower.cpp`. Declare `EmitCmpImm64`, `EmitAluAndShiftInst`, and `EmitBitmanipAndExtInst` in `x86_64_emitter.hpp`. **Carefully audit every helper referenced by both TUs** (e.g., `RegOrScratch`, `CondToX86`, `EmitCmpImm64`, etc.) since macOS arm64 does not compile `backend/x86_64/*.cpp`!

- [ ] **Step 5: Update `src/jit/CMakeLists.txt` and verify**

Register `x86_decode_tables.cpp`, `x86_decode_x87.cpp`, `trans_x86_simd.cpp`, `trans_x86_x87.cpp`, `backend/arm64/arm64_lower_alu.cpp`, and `backend/x86_64/x86_64_lower_alu.cpp` in `src/jit/CMakeLists.txt` (removing `trans_x86_fp_simd.cpp`). Run:
- `python3 scripts/check_include_dag.py --verbose` (Expected: 0 violations)
- `clang-format --dry-run --Werror src/jit/frontend/x86_64/*.{hpp,cpp} src/jit/backend/arm64/*.{hpp,cpp} src/jit/backend/x86_64/*.{hpp,cpp}` (Expected: 0 diffs)
- `cmake --build --preset default -j 8 && ctest --preset default --output-on-failure -j 8` (Expected: 0 warnings, 638/638 tests pass)

- [ ] **Step 6: Commit Task 3**

```bash
git add -A src/jit/frontend/x86_64 src/jit/backend/arm64 src/jit/backend/x86_64 src/jit/CMakeLists.txt
git commit -m "refactor(jit): split x86_64 decoder, FP/SIMD translator, and native lowerers"
```

---

### Task 4: Split FUSE Handlers, VNC Protocol, and Host Audio Backends

**Files:**
- Create: `src/host/fs/fuse_ops_meta.cpp`
- Create: `src/host/fs/fuse_ops_io.cpp`
- Modify: `src/host/fs/fuse_server.cpp`
- Create: `src/host/audio/wav_audio_backend.hpp`
- Create: `src/host/audio/wav_audio_backend.cpp`
- Create: `src/host/audio/coreaudio_backend.hpp`
- Create: `src/host/audio/coreaudio_backend.cpp`
- Modify: `src/host/audio/host_audio_backend.cpp`
- Create: `src/host/display/vnc_protocol.cpp`
- Modify: `src/host/display/vnc_server.cpp`
- Modify: `src/host/CMakeLists.txt`

**Interfaces:**
- Consumes: Existing `fuse_server.hpp`, `host_audio_backend.hpp`, `vnc_server.hpp` (zero public signature changes).
- Produces:
  - `src/host/audio/wav_audio_backend.hpp` (`class WavAudioWriter`): `Open(const std::string& path, const AudioStreamParams& params) -> bool`, `WritePcm(std::span<const uint8_t>)`, `FlushHeader()`, `Close()`, `IsOpen() const noexcept`. Zero OS headers.
  - `src/host/audio/coreaudio_backend.hpp` (`class CoreAudioOutput`): strictly OS-header-free pImpl class (`std::unique_ptr<Impl>`) encapsulating `AudioQueueRef`, buffer slots, waiting FIFO, and completion draining (`Prepare`, `Start`, `SubmitPcm`, `StopAndDispose`, `DrainCompletions`, `IsActive`, `TakeFallbackNeeded`, callbacks for loop wakeup / PCM completion). On non-Apple builds, compiles as a trivial no-op returning `false` from `Prepare`. Zero `AudioToolbox/` includes in any `.hpp` file!

- [ ] **Step 1: Split `fuse_server.cpp` (1,916 LOC) into `fuse_ops_meta.cpp`, `fuse_ops_io.cpp`, and `fuse_server.cpp`**

All `FuseServer::Handle*` methods are already declared in `fuse_server.hpp`:
- `fuse_server.cpp` (~380 LOC): `Create`, `Reset`, `ResetLocked`, counters (`IsInitialized`, `LiveInodeCount`, `OpenFileHandleCount`, `OpenDirHandleCount`), and `HandleRequest` dispatch.
- `fuse_ops_meta.cpp` (~880 LOC): `RenameNoReplaceAt`, `StatInode`, `HandleInit`, `HandleLookup`, `HandleForget`, `HandleBatchForget`, `HandleGetattr`, `HandleSetattr`, `HandleReadlink`, `HandleSymlink`, `HandleMknod`, `HandleMkdir`, `HandleUnlink`, `HandleRename`, `HandleLink`, `HandleStatfs`, `HandleAccess`.
- `fuse_ops_io.cpp` (~750 LOC): `HandleOpen`, `HandleCreate`, `HandleRead`, `HandleWrite`, `HandleFlush`, `HandleRelease`, `HandleFsync`, `HandleOpendir`, `HandleReaddir`, `HandleReleasedir`, `HandleFallocate`, `HandleSetupMapping`, `HandleRemoveMapping`.

- [ ] **Step 2: Split `host_audio_backend.cpp` (1,228 LOC) into `wav_audio_backend.{hpp,cpp}`, `coreaudio_backend.{hpp,cpp}`, and `host_audio_backend.cpp`**

- `wav_audio_backend.{hpp,cpp}` (~130 LOC): `WavAudioWriter` owning `std::ofstream`, byte counter, RIFF/fmt/data header emission, PCM append, and header flush on stop/dtor.
- `coreaudio_backend.{hpp,cpp}` (~470 LOC): `CoreAudioOutput` pImpl keeping `#include <AudioToolbox/AudioToolbox.h>` strictly inside `coreaudio_backend.cpp` (`#ifdef __APPLE__`), preserving exact lock ordering (`ca_mu_` never held across `AudioQueue*` calls, callback posts wake to `IoEventLoop` via injected `std::function<void()>`).
- `host_audio_backend.cpp` (~620 LOC): `HostAudioBackend::Impl` (loop-thread posting, paced null timer, composing `WavAudioWriter` + `CoreAudioOutput` with headless fallback to paced null) + public `HostAudioBackend` API.

- [ ] **Step 3: Split `vnc_server.cpp` (1,124 LOC) into `vnc_protocol.cpp` and `vnc_server.cpp`**

All `VncServer::*OnLoop` methods are already declared in `vnc_server.hpp`:
- `vnc_protocol.cpp` (~680 LOC): `SendServerInitOnLoop`, `ParseClientRxOnLoop`, `TrySendFramebufferUpdateOnLoop`, `DispatchKeyEventOnLoop`, `DispatchPointerEventOnLoop` (plus RFB big-endian / pixel-format / dirty-tile helpers).
- `vnc_server.cpp` (~480 LOC): `Create`, `AttachToEventLoop`, `DetachFromEventLoop`, `SetKeyboardCallback`, `SetPointerCallback`, `ScheduleFlushLocked`, `PresentFrame`, `BlankDisplay`, `Reset`, `OnListenReadable`, `DisconnectClientOnLoop`, `UpdateClientWatchOnLoop`, `QueueTxOnLoop`, `FlushTxOnLoop`, `OnClientEvents`.

- [ ] **Step 4: Update `src/host/CMakeLists.txt` and verify**

Register `fs/fuse_ops_meta.cpp`, `fs/fuse_ops_io.cpp`, `display/vnc_protocol.cpp`, `audio/coreaudio_backend.cpp`, `audio/wav_audio_backend.cpp` in `src/host/CMakeLists.txt`. Run:
- `python3 scripts/check_include_dag.py --verbose` (Expected: 0 violations — confirms `AudioToolbox/` did NOT leak into any `.hpp`!)
- `clang-format --dry-run --Werror src/host/fs/fuse_*.cpp src/host/audio/*.{hpp,cpp} src/host/display/vnc_*.cpp` (Expected: 0 diffs)
- `cmake --build --preset default -j 8 && ctest --preset default --output-on-failure -j 8` (Expected: 0 warnings, 638/638 tests pass)

- [ ] **Step 5: Commit Task 4**

```bash
git add -A src/host/fs src/host/audio src/host/display src/host/CMakeLists.txt
git commit -m "refactor(host): split FUSE handlers, VNC protocol, and host audio backends"
```

---

### Task 5: Split Monolithic x86 Frontend, Differential, Bare-Metal, and Q35 Test Suites

**Files:**
- Create: `tests/unit/x86_frontend_test_helpers.hpp`
- Create: `tests/unit/test_x86_decoder.cpp`
- Create: `tests/unit/test_x86_trans_int.cpp`
- Create: `tests/unit/test_x86_trans_fp_simd.cpp`
- Create: `tests/unit/test_x86_trans_sys.cpp`
- Delete: `tests/unit/test_x86_frontend.cpp`
- Create: `tests/diff/x86_diff_test_helpers.hpp`
- Create: `tests/diff/test_x86_diff_int.cpp`
- Create: `tests/diff/test_x86_diff_fp_simd.cpp`
- Create: `tests/diff/test_x86_diff_sys.cpp`
- Delete: `tests/diff/test_x86_ir_vs_jit.cpp`
- Create: `tests/unit/x86_baremetal_test_helpers.hpp`
- Create: `tests/unit/test_x86_baremetal_int.cpp`
- Create: `tests/unit/test_x86_baremetal_sys_fp.cpp`
- Delete: `tests/unit/test_x86_baremetal.cpp`
- Create: `tests/unit/x86_q35_test_helpers.hpp`
- Create: `tests/unit/test_x86_q35_platform.cpp`
- Create: `tests/unit/test_x86_q35_apic_acpi.cpp`
- Create: `tests/unit/test_x86_q35_smp_virtio.cpp`
- Delete: `tests/unit/test_x86_q35.cpp`
- Modify: `tests/CMakeLists.txt`

**Interfaces:**
- Consumes: Existing `prism_jit`, `prism_machine`, `prism_diff_tests` libraries and `tests/x86_asm.hpp` / test utilities.
- Produces: 12 focused test TUs + 4 `*_test_helpers.hpp` inline fixture headers preserving **100% of existing GoogleTest suite & test names** (exact 638 CTests before and after).

- [ ] **Step 1: Split `tests/unit/test_x86_frontend.cpp` (4,651 LOC) into 4 test files + shared helper header**

- `x86_frontend_test_helpers.hpp`: shared decode/translate/IR-run helper harness (`inline` functions/structs inside `namespace prism::test`).
- `test_x86_decoder.cpp` (~1,400 LOC): all `X86DecoderTest.*` tests (lines 64–1457 + `Phase4FarBranchesLmswSmswCacheAndGrp7Sizes`).
- `test_x86_trans_int.cpp` (~1,500 LOC): all `X86TranslatorAluTest.*` + `X86FlagLivenessTest.*` tests.
- `test_x86_trans_fp_simd.cpp` (~600 LOC): all `X86TranslatorFpSimdTest.*` tests.
- `test_x86_trans_sys.cpp` (~1,100 LOC): `X86TranslatorCtrlSysTest.*` + `X86TranslatorTest.*` tests.
Delete `tests/unit/test_x86_frontend.cpp`.

- [ ] **Step 2: Split `tests/diff/test_x86_ir_vs_jit.cpp` (4,052 LOC) into 3 test files + shared helper header**

- `x86_diff_test_helpers.hpp`: shared IR-vs-JIT dual runner, state comparator, and code-buffer fixtures (lines 1–658).
- `test_x86_diff_int.cpp` (~1,050 LOC): `IntegerAluPartialRegsAndHighByteRexParity`, `ShiftsRotatesIncDecAdcSbbMulDivParity`, `BitmanipAndLockAtomicsParity`, `ControlFlowAll16CondsLoopsAndRepStringsParity`.
- `test_x86_diff_fp_simd.cpp` (~1,550 LOC): `SseScalarAndPackedFpParity`, `SimdPackedIntSsse3Sse4AndCrc32Parity`, `X87Extended80BitAndTranscendentalsParity`, `MmxAliasingEmmsAndFxsaveFxrstorParity`, `FpSimdExceptionsAndGatingParity`.
- `test_x86_diff_sys.cpp` (~550 LOC): `SystemTrapsSmapFsGsAndPortIoParity`, `GuestDebugSingleStepExecAndDataWatchpointsParity`.
Delete `tests/diff/test_x86_ir_vs_jit.cpp`.

- [ ] **Step 3: Split `tests/unit/test_x86_baremetal.cpp` (3,297 LOC) into 2 test files + shared helper header**

- `x86_baremetal_test_helpers.hpp`: shared ELF64 builder & bare-metal runner (lines 1–453).
- `test_x86_baremetal_int.cpp` (~1,450 LOC): `BareMetalElf64ComputeAndIoPortOutput`, `PagingRing3SyscallSysretAndDemandPageFault`, `CrossPageStraddleTbAndSelfModifyingCode`, `X86CpuGdbContractAndSipiReset`, `HltWakeIrqTripleFaultAndAtomicSipi`, `LinuxBootParamsHandoffAndNumCpusTopology`, `RetfqSameAndOuterPrivilegeAndInvalidCsFault`, `StiInterruptShadowAcrossPageBoundaryAndSingleStep`, `Trampoline16To32To64AndRealModeCallFarRetf`.
- `test_x86_baremetal_sys_fp.cpp` (~1,450 LOC): `X87LongDoubleAndFxsave64ContextSwitch`, `OsLazyFpuContextSwitchViaNmAndClts`, `MmxAliasingEmmsAndSse42StrAndCrc32Kernel`, `GuestDebugSingleStepPopfIretqSyscallSysretAndHlt`, `GuestDebugExecBreakpointRfDataWatchpointsAndPfPriority`, `GuestDebugMovSsShadowRepIterationAndIoWatchpoint`.
Delete `tests/unit/test_x86_baremetal.cpp`.

- [ ] **Step 4: Split `tests/unit/test_x86_q35.cpp` (3,522 LOC) into 3 test files + shared helper header**

- `x86_q35_test_helpers.hpp`: shared synthetic `bzImage` / ELF64 / ACPI builders (lines 1–438).
- `test_x86_q35_apic_acpi.cpp` (~800 LOC): all `AcpiBuilderTest.*` and `X86AcpiTest.*` tests.
- `test_x86_q35_platform.cpp` (~1,200 LOC): all `X86BootLoaderTest.*` tests plus `X86Q35MachineTest.SyntheticBzImageEndToEndIrAndJit`, `ResetPort0Cf9NoRebootAndWarmRebootCycle`, `RejectsInvalidBoardConfigAndSupportsSplitDramAboveTwoGiB`, `CliHltGatesMaskableTimersAndWakesOnLockFreeNmi`.
- `test_x86_q35_smp_virtio.cpp` (~850 LOC): `X86Q35MachineTest.SmpFourCpuInitSipiTrampolineAtomicsIpiAndWarmReboot`, `VirtioPcieMsixDaxAndMultiCpuAffinity`.
Delete `tests/unit/test_x86_q35.cpp`.

- [ ] **Step 5: Update `tests/CMakeLists.txt` and verify exact CTest count (638/638)**

Update `prism_jit_tests`, `prism_machine_tests`, and `prism_diff_tests` in `tests/CMakeLists.txt`. Run:
- `clang-format --dry-run --Werror tests/unit/x86_*_helpers.hpp tests/unit/test_x86_*.cpp tests/diff/x86_diff_test_helpers.hpp tests/diff/test_x86_diff_*.cpp` (Expected: 0 diffs)
- `cmake --build --preset default -j 8 && ctest --preset default --output-on-failure -j 8` (Expected: 0 warnings, **exact 638/638 tests**)

- [ ] **Step 6: Commit Task 5**

```bash
git add -A tests/unit tests/diff tests/CMakeLists.txt
git commit -m "test(x86): split monolithic frontend, differential, baremetal, and Q35 suites"
```

---

### Task 6: Split Monolithic GDB, VirtIO-fs, Devices, and Machine Component Test Suites

**Files:**
- Create: `tests/unit/gdb_test_helpers.hpp`
- Create: `tests/unit/test_gdb_rsp.cpp`
- Create: `tests/unit/test_gdb_riscv.cpp`
- Create: `tests/unit/test_gdb_aarch64.cpp`
- Create: `tests/unit/test_gdb_x86.cpp`
- Delete: `tests/unit/test_gdb_stub.cpp`
- Create: `tests/unit/virtio_fs_test_helpers.hpp`
- Create: `tests/unit/test_virtio_fs_ops.cpp`
- Create: `tests/unit/test_virtio_fs_dax_async.cpp`
- Delete: `tests/unit/test_virtio_fs.cpp`
- Create: `tests/unit/devices_test_helpers.hpp`
- Create: `tests/unit/test_devices_intc_timer.cpp`
- Create: `tests/unit/test_devices_uart_rtc_bus.cpp`
- Create: `tests/unit/test_devices_virtio.cpp`
- Delete: `tests/unit/test_devices.cpp`
- Create: `tests/unit/machine_components_test_helpers.hpp`
- Create: `tests/unit/test_machine_config_board.cpp`
- Create: `tests/unit/test_machine_runtime_smp.cpp`
- Delete: `tests/unit/test_machine_components.cpp`
- Modify: `tests/CMakeLists.txt`

**Interfaces:**
- Consumes: Existing `prism_hw_host_tests` and `prism_machine_tests` libraries.
- Produces: 11 focused test TUs + 4 `*_test_helpers.hpp` inline fixture headers preserving **100% of existing GoogleTest suite & test names** (exact 638 CTests before and after).

- [ ] **Step 1: Split `tests/unit/test_gdb_stub.cpp` (4,283 LOC) into 4 test files + shared helper header**

- `gdb_test_helpers.hpp`: shared RSP packet framing/checksum helpers, TCP loopback client, and mock target fixtures.
- `test_gdb_rsp.cpp` (~1,200 LOC): all `GdbRspTest.*`, `GdbStubTest.*`, `GdbWatchpointTest.*` tests (pure arch-neutral protocol & stub tests).
- `test_gdb_riscv.cpp` (~1,450 LOC): `GdbMachineTest` (`TEST_P` + `INSTANTIATE_TEST_SUITE_P(BothBackends, GdbMachineTest, ...)`), `GdbMachineReviewFixesTest.*`, `GdbTargetXmlTest.*`.
- `test_gdb_aarch64.cpp` (~450 LOC): all `GdbA64MachineTest.*` tests.
- `test_gdb_x86.cpp` (~1,100 LOC): all `GdbX86MachineTest.*` tests.
Delete `tests/unit/test_gdb_stub.cpp`.

- [ ] **Step 2: Split `tests/unit/test_virtio_fs.cpp` (3,299 LOC) into 2 test files + shared helper header**

- `virtio_fs_test_helpers.hpp`: shared temporary directory fixture, FUSE request/response builders, and VirtIO-fs ring helpers (lines 1–140).
- `test_virtio_fs_ops.cpp` (~1,650 LOC): `ShareOptionParserAndValidation`, `FuseAbiTranslationMatchesLinuxValues`, `FuseServerFullLifecycleReaddirPlusAndOpenUnlink`, `FuseServerRejectsPathTraversalSymlinkEscapeAndReadOnlyWrites`, `SelfRenameAndSameInodeHardlinkRenamePreserveInodeAnchors`, `FhNodeidMismatchRejectedAcrossAllHandleOpcodesAndDirGetattrFhWorks`, `ChmodOnZeroModeFileAndRootDotDotInoConfinement`, `ResourceLimitsCapDirInodesLiveInodesSnapshotsAndPreventOrphans`, `SandboxInodeTableChildIndexAndEvictionInvariants`, `FuseHandleTableSlotReservationOwnershipAndResetGen`.
- `test_virtio_fs_dax_async.cpp` (~1,500 LOC): `VirtioFsTransportConfigScatterGatherSmcForgetAndReset`, `ConcurrentReadWriteFsyncReleaseAndMetadataStress`, `AsyncConcurrentRequestsBackpressureAndResetUnderLoad`, `ClampsHugeGuestReadAndResponseBuffers`, `FuseServerConcurrentOpendirReadWriteLookupAndResetStress`, `DaxWindowMappingLifecycleTruncateZeroBlockSplitAndConcurrentStress`, `FuseDaxOpcodesMapAlignmentFhFallbackReadOnlyAndFallocate`, `AsyncMultiQueueAboveFourQueuesCompletesAndRedrains`.
Delete `tests/unit/test_virtio_fs.cpp`.

- [ ] **Step 3: Split `tests/unit/test_devices.cpp` (3,853 LOC) into 3 test files + shared helper header**

- `devices_test_helpers.hpp`: shared dummy IRQ sink, MMIO bus helpers, and VirtIO split-ring builders (lines 1–208).
- `test_devices_intc_timer.cpp` (~600 LOC): `Clint*`, `Plic*`, `SifiveTest*`, `HwPrimitivesTest.SystemCounter*`, `PlatformPeripheralsResetClearsGuestStateAndIrqs`.
- `test_devices_uart_rtc_bus.cpp` (~800 LOC): `Uart16550*`, `GoldfishRtc*`, `CrossPageDmaCodePageInvalidationAndAddressSpaceMmioDispatch`, `HwPrimitivesTest.RtcAlarmTimer*`, `HwPrimitivesTest.SerialFifoCore*`.
- `test_devices_virtio.cpp` (~2,200 LOC or split cleanly by VirtIO device + async pool — ensure `VirtioBlk*`, `VirtioConsole*`, `VirtioNet*`, `VirtioRng*`, `VirtioMmioTest.*`, `VirtioAsyncDispatcherTest.*`, `AsyncIoPoolTest.*`, `GuestBufferCaps*`, `VirtqChain*` are all cleanly covered; if `test_devices_virtio.cpp` exceeds ~1,500 LOC, split `AsyncIoPoolTest` + `VirtioAsyncDispatcherTest` into `test_devices_async_io.cpp`!).
Delete `tests/unit/test_devices.cpp`.

- [ ] **Step 4: Split `tests/unit/test_machine_components.cpp` (3,313 LOC) into 2 test files + shared helper header**

- `machine_components_test_helpers.hpp`: shared mock board/CPU/loop helpers.
- `test_machine_config_board.cpp` (~1,650 LOC): `VirtBoard*` registration/mounting/async-IO tests, `BoardFactoryTest.*`, `X86Q35BoardDefaultsValidationAndBootArgs`, `BoardDescriptorLookupAndValidationRules`, `ComputeDramBytesBoundsAndOverflow`, `HostIoSessionLifecycleAndIdempotentStop`.
- `test_machine_runtime_smp.cpp` (~1,550 LOC): `HostConsole*`, `IoEventLoop*`, `SmpCoordinator*` / `SmpWfi*` / `Safepoint*`, `ExecutionEngineIrAndJitStepAndBreakpoints`, `IrInterpRunSliceHonorsSliceBudget`, `PostInsnDebugHooksRespectTrapAndHostGdbPriority`, `DeferredPostAccessDebugReplayInIrInterpAndJit`.
Delete `tests/unit/test_machine_components.cpp`.

- [ ] **Step 5: Update `tests/CMakeLists.txt` and verify exact CTest count (638/638)**

Update `prism_hw_host_tests` and `prism_machine_tests` in `tests/CMakeLists.txt`. Run:
- `clang-format --dry-run --Werror tests/unit/*_helpers.hpp tests/unit/test_gdb_*.cpp tests/unit/test_virtio_fs_*.cpp tests/unit/test_devices_*.cpp tests/unit/test_machine_*.cpp` (Expected: 0 diffs)
- `cmake --build --preset default -j 8 && ctest --preset default --output-on-failure -j 8` (Expected: 0 warnings, **exact 638/638 tests**)

- [ ] **Step 6: Commit Task 6**

```bash
git add -A tests/unit tests/CMakeLists.txt
git commit -m "test(unit): split monolithic GDB, VirtIO-fs, devices, and machine component suites"
```

---

### Task 7: Extract Shared `tests/system/helpers.py` and Deduplicate System Tests

**Files:**
- Create: `tests/system/helpers.py`
- Create: `tests/scripts/test_system_helpers.py`
- Modify: `tests/system/test_linux_boot.py`
- Modify: `tests/system/test_arm64_linux_boot.py`
- Modify: `tests/system/test_x86_64_linux_boot.py`
- Modify: `tests/system/test_arm64_hvf.py`
- Modify: `tests/system/test_arm64_kvm.py`
- Modify: `tests/system/test_gdb_stub.py`

**Interfaces:**
- Consumes: `PtyConsole` from `tests/system/conftest.py` (passed into `verify_tcp_hostfwd_roundtrip`).
- Produces (`tests/system/helpers.py`):
  - `pick_free_tcp_port() -> int`
  - `recv_exact(sock: socket.socket, n: int) -> bytes`
  - `rfb38_connect(port: int, timeout: float = 10.0) -> tuple[socket.socket, int, int, str]`
  - `rfb_fetch_raw_rect(sock: socket.socket, x: int, y: int, w: int, h: int) -> tuple[int, int, int, int, bytes]`
  - `parse_linux_input_events(hex_text: str) -> list[tuple[int, int, int]]`
  - `PayloadHttpServer` (context manager wrapping `ThreadingHTTPServer` serving fixed `payload: bytes` at `/payload`, exposing `.port` and `.sha256`)
  - `verify_tcp_hostfwd_roundtrip(console: Any, fwd_port: int, start_pos: int, tag: str, reply_prefix: str = "GUEST_REPLY", guest_port: int = 9000) -> int`

- [ ] **Step 1: Write `tests/scripts/test_system_helpers.py` (RED)**

Add `unittest.TestCase` tests covering:
- `pick_free_tcp_port()` returns a valid bindable ephemeral port (`1..65535`).
- `rfb38_connect()` + `rfb_fetch_raw_rect()` complete a full RFB 3.8 handshake (Security None, ServerInit name/geometry) and decode a 2×2 Raw BGRX rect against an in-process loopback mock RFB server thread.
- `parse_linux_input_events()` unpacks little-endian 24-byte `struct input_event` records and ignores trailing incomplete bytes.
- `PayloadHttpServer` serves `/payload` with matching `sha256` and returns `404` on unknown paths.

Run: `python3 -m unittest tests/scripts/test_system_helpers.py`
Expected: FAIL (`ModuleNotFoundError: No module named 'helpers'`).

- [ ] **Step 2: Implement `tests/system/helpers.py`**

Implement all 7 exported helpers with clear docstrings and exact wire behavior matching the prior duplicated copies.

- [ ] **Step 3: Refactor all 6 `tests/system/*.py` files to import from `helpers`**

- Replace every duplicate `_pick_free_tcp_port` / `_pick_free_port` (6 copies across all 6 files, including the two duplicate definitions inside `test_linux_boot.py`) with `from helpers import pick_free_tcp_port`.
- Replace every duplicate `_recv_exact`, `_rfb38_connect`, `_rfb_fetch_raw_rect`, and `_parse_linux_input_events` in `test_linux_boot.py`, `test_arm64_linux_boot.py`, and `test_x86_64_linux_boot.py` with imports from `helpers`.
- Replace the 4 duplicated local HTTP payload servers and `verify_hostfwd_roundtrip` closures across `test_linux_boot.py` (2x: `virt` + `sifive_u`), `test_arm64_linux_boot.py`, and `test_x86_64_linux_boot.py` with `PayloadHttpServer` and `verify_tcp_hostfwd_roundtrip`.

- [ ] **Step 4: Run script tests & syntax/import verification**

Run:
- `python3 -m unittest discover -s tests/scripts -v` (Expected: all existing 51+ script tests + new `test_system_helpers.py` PASS)
- `python3 -m py_compile tests/system/helpers.py tests/system/test_linux_boot.py tests/system/test_arm64_linux_boot.py tests/system/test_x86_64_linux_boot.py tests/system/test_arm64_hvf.py tests/system/test_arm64_kvm.py tests/system/test_gdb_stub.py` (Expected: exit 0)
- `PYTHONPATH=tests/system python3 -c "import helpers, conftest; print('OK')"` (Expected: `OK`)

- [ ] **Step 5: Commit Task 7**

```bash
git add tests/system/helpers.py tests/scripts/test_system_helpers.py tests/system/test_linux_boot.py tests/system/test_arm64_linux_boot.py tests/system/test_x86_64_linux_boot.py tests/system/test_arm64_hvf.py tests/system/test_arm64_kvm.py tests/system/test_gdb_stub.py
git commit -m "test(system): extract shared TCP, RFB/VNC, and HTTP hostfwd helpers"
```

---

## Final Whole-Batch Verification Gate

Before declaring Batch 5 complete, verify all of the following on `main`:
1. `cmake --build --preset default -j 8` — 0 warnings on all touched/new files.
2. `ctest --preset default --output-on-failure -j 8` — **638/638 pass** (0 regressions, 0 dropped tests).
3. `python3 scripts/check_include_dag.py --verbose` — **0 violations**.
4. `python3 -m unittest discover -s tests/scripts -v` — **100% pass**.
5. `clang-format --dry-run --Werror` across all touched/new `.hpp`/`.cpp` files — **0 diffs**.
6. `git log --oneline` — 7 clean, grouped Conventional Commits with zero `phase*`/`batch*` prefixes.
