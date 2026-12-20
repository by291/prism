# `x86_64` Phase 2 — Floating-Point & SIMD (`x86-64-v2` + 80-bit `x87` + `MMX`) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use `superpowers:subagent-driven-development` (recommended) or `superpowers:executing-plans` to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Implement the complete `x86-64-v2` floating-point and SIMD ISA (`SSE`, `SSE2`, `SSE3`, `SSSE3`, `SSE4.1`, `SSE4.2` including `PCMP*STR*` and `CRC32`), true 80-bit extended-precision `x87` (arithmetic, reductions, stack/control, and transcendentals), baseline `MMX` physically aliasing `ST(0..7)` (`EMMS`/`FXSAVE`/`FXRSTOR`), and `CR0`/`CR4` FPU/SSE trap gating (`#NM`/`#UD`/`#MF`/`#XM`), verified bit-for-bit between `ir-interp` and native host JIT.

**Architecture:** Extends Layer 0 `prism::softfp` with x86 IEEE-754 policy options (`DAZ`/`FTZ`/`DE`, dst-first NaN propagation, negative QNaN Indefinite, signed integer indefinite `INT_MIN`) and a dedicated pure-C++20 `Float80` engine (`softfp_f80.{hpp,cpp}`); embeds `X86FpuState` (`st_phys[8]`, `FCW`, `FSW`, `FTW`, `FOP`/`FIP`/`FDP`) directly in `X86SysRegBank` while keeping `XMM0..15` in `CpuState::fpr`/`vreg_hi` and `MXCSR` in `CpuState::arch_u64[kMxcsr]`; adds HardFloat fast paths in `x86_fp_helpers.{hpp,cpp}` and shared 64-bit MMX / 128-bit SSE vector kernels in `x86_simd_helpers.{hpp,cpp}`; extends the zero-dependency table-driven `X86Decoder` across maps `1`/`0F`/`0F38`/`0F3A` + `D8..DF`; and adds `trans_x86_fp_simd.cpp` with zero-helper inline lowering for hot XMM moves/bitwise ops and `CLOBBER_ALL` helpers for complex vector/FP/x87 ops. Strictly adheres to `scripts/check_include_dag.py` with zero new third-party dependencies.

**Tech Stack:** C++20, CMake + Ninja (`default` preset), GoogleTest (`prism_core_tests`, `prism_jit_tests`, `prism_machine_tests`, `prism_diff_tests`), `clang-format`, `scripts/check_include_dag.py`.

**Design Spec Reference:** `docs/superpowers/specs/2026-12-20-x86-64-support-design.md` (§2, §3, §5.1, §5.3A, §6 Phase 2).

**User Execution & Style Contract:**
- Commit directly on `main` (no feature branch; never push unless asked).
- Group commits semantically by module/feature using Conventional Commits (`feat(...)`, `fix(...)`, `test(...)`) — never use meaningless `phase2:` prefixes.
- Follow `.clang-format` (Google C++20, 100-column limit) and `.clang-tidy`; include `prism`-style `// ===...===` file banner headers, logical blank lines separating phases/blocks, and detailed comments explaining architectural invariants and design intent.

---

## Architectural Design Overview & Long-Term Invariants

### 1. Layer 0 `prism::softfp` & Pure-C++20 `Float80`
- **Unified Multi-Arch `softfp::Policy` (`src/core/cpu/softfp.{hpp,cpp}`):**
  - Preserves 100% bit-identical defaults for `riscv64` and `aarch64` while cleanly parameterizing x86_64 IEEE-754 rules:
    - `NanToIntPolicy::RETURN_INDEFINITE_MIN`: returns signed integer indefinite (`INT32_MIN` / `INT64_MIN`) with `flag::kInvalid` not only on NaN, but also on `+Inf`, `-Inf`, and signed positive/negative overflow (exact Intel SDM `CVT*2SI`/`CVT*2DQ` semantics).
    - Separate input vs. output subnormal handling: `flush_inputs_to_zero` (`ARMv8 FPCR.FZ` or `x86 MXCSR.DAZ`), `flush_to_zero` (output underflow FTZ: `ARMv8 FPCR.FZ` or `x86 MXCSR.FTZ`), `flag_flushed_input_denormal` (`true` on ARMv8 `IDC`, `false` on x86 `DAZ`), and `flag_unflushed_input_denormal` (`true` on x86 `MXCSR.DE` when `DAZ == 0`, `false` on RV64/ARMv8).
    - `x86_nan_policy = true`: canonical NaN generated from non-NaN invalid ops (`0/0`, `Inf - Inf`, `0 * Inf`, `sqrt(-x)`) is **negative QNaN Indefinite** (`0xFFC0'0000U` for `f32`, `0xFFF8'0000'0000'0000ULL` for `f64`), and binary NaN propagation picks operand 1 (dst) first if it is any NaN (quietening sNaN), otherwise operand 2 (src), while still raising `flag::kInvalid` if either operand is sNaN.
    - x86 uses `TininessMode::AFTER_ROUNDING` (Intel SDM Vol. 1 §4.9.1.5).
- **Dedicated Pure-C++20 `Float80` Engine (`src/core/cpu/softfp_f80.{hpp,cpp}`):**
  - Exact 80-bit x87 extended double representation: `struct Float80 { uint64_t mant = 0ULL; uint16_t sign_exp = 0U; };` (sign at bit 15 of `sign_exp`, biased exponent `[14:0]` with bias `16383`, explicit integer bit `mant[63]`, 63 fraction bits `mant[62:0]`).
  - Zero `__int128`, zero `<cfenv>`, zero global/TLS state; portable 128-bit unsigned arithmetic (`U128`) shared internally.
  - Supports `F80Precision` (`PC_24`, `PC_53`, `PC_64`) for `FADD`/`FSUB`/`FMUL`/`FDIV`/`FSQRT`: rounds significand to 24/53/64 bits while keeping full 15-bit exponent range (exact Intel SDM Vol. 1 §8.1.5.2).
  - Handles pseudo-denormals (`exp == 0 && mant[63] == 1`, treated as `exp = 1`) and rejects unsupported unnormals/pseudo-NaNs/pseudo-infinities as `#IA` returning 80-bit negative QNaN Indefinite (`{0xC000'0000'0000'0000ULL, 0xFFFFU}`).
  - Implements exact `F80Add`, `F80Sub`, `F80Mul`, `F80Div`, `F80Sqrt`, `F80Compare`, `F80RoundToInt`, `F80Rem` (`FPREM` truncating & `FPREM1` IEEE nearest-even, returning `C2` incomplete flag + low 3 quotient bits `Q2,Q1,Q0`), `F80Scale`, `F80Extract`, `F32ToF80`, `F64ToF80`, `F80ToF32`, `F80ToF64`, `Int64ToF80`, `F80ToInt16`/`32`/`64` (with signed integer indefinite on invalid), `BcdToF80`/`F80ToBcd`, and 10-byte little-endian `LoadFloat80`/`StoreFloat80`.

### 2. Architectural State Ownership & Physical `x87`/`MMX` Aliasing
- **`XMM0..15`:** Stored directly in `CpuState::fpr[0..15]` (low 64 bits) and `CpuState::vreg_hi[0..15]` (high 64 bits) — zero `CpuState` layout changes, zero offset shift for RV64/AArch64.
- **`MXCSR`:** Stored directly in `CpuState::arch_u64[x86_slot::kMxcsr]` (`X86Mxcsr(cpu)`), reset to `0x1F80ULL`.
- **`X86FpuState` (embedded inside `X86SysRegBank` in `src/core/arch/x86_64/x86_sysregs.hpp`):**
  - `std::array<softfp::Float80, 8> st_phys{}`: physical registers `R0..R7`; logical `ST(i)` maps to `st_phys[(Top() + i) & 7U]`.
  - `uint16_t fcw = 0x037FU`, `uint16_t fsw = 0x0000U`, `uint8_t ftw_abridged = 0x00U` (bit `k == 1` iff physical reg `R[k]` is non-empty, matching `FXSAVE`/`FXRSTOR` 8-bit abridged tag word; 16-bit legacy `FTW` for `FSAVE`/`FNSTENV` is derived dynamically from `ftw_abridged` + `st_phys[k]` classification).
  - `uint16_t fop = 0U`, `uint64_t fip = 0ULL`, `uint64_t fdp = 0ULL`, `uint16_t fcs = 0U`, `uint16_t fds = 0U`.
  - **Physical `MMX` aliasing:** `MM0..MM7` directly read/write `st_phys[0..7].mant`. Any MMX write (and non-`EMMS` MMX transition per Intel SDM Vol. 1 §9.2.1/§9.4.2) sets `FSW.TOP = 0`, `ftw_abridged = 0xFFU`, and writes `st_phys[k].sign_exp = 0xFFFFU`. `EMMS` sets `ftw_abridged = 0x00U`.

### 3. Compile-Time `CR0`/`CR4` FP/SSE Trap Gating (`X86TbSpecFlags`)
- Extend `X86TbSpecFlags` (`src/core/arch/x86_64/x86_defs.hpp`) using free bits `[9:7]`:
  - Bit 7 (`fp_ts`): `CR0.TS == 1`
  - Bit 8 (`fp_em`): `CR0.EM == 1`
  - Bit 9 (`fp_mp`): `CR0.MP == 1`
  - Existing bit 4 (`sse_en`): `!CR0.EM && CR4.OSFXSR`
- `WriteCr0()` emits `kSpecFlagsChanged` on `CR0.TS` and `CR0.MP` toggles (in addition to `PG`/`EM`/`PE`), and `CLTS` (`0F 06`, Ring 0) clears `CR0.TS` with `kSpecFlagsChanged` + TB termination.
- Exact Intel SDM Vol. 3A Table 2-2 gating emitted directly by `trans_x86_fp_simd.cpp`:
  - **x87 (non-`FWAIT`):** `fp_em || fp_ts` → `#NM`
  - **`FWAIT` (`0x9B`):** `fp_mp && fp_ts` → `#NM` (then helper checks pending unmasked `#MF`)
  - **MMX:** `fp_em` → `#UD`; else `fp_ts` → `#NM`
  - **SSE..SSE4.2 & `LDMXCSR`/`STMXCSR`:** `!sse_en` (`fp_em || !CR4.OSFXSR`) → `#UD`; else `fp_ts` → `#NM`
  - **`FXSAVE`/`FXRSTOR`:** `!CR4.OSFXSR` (`!sse_en && !fp_em`) → `#UD`; else `fp_ts` → `#NM` (`CR0.EM` alone does NOT fault `FXSAVE`/`FXRSTOR`!).
  - **`CRC32` & `MOVNTI` & `PREFETCH*`:** unaffected by `CR0.TS`/`CR0.EM`/`CR4.OSFXSR` (integer/cache hints).

### 4. Decoder, Translator & Helper Boundary
- **Mandatory Prefix Precedence (`x86_decoder.cpp`):** Track `last_rep_prefix` (`0`, `0xF2`, `0xF3`) during prefix scan and compute `mandatory_prefix` (`0xF2`/`0xF3` over `0x66`, except `CRC32` `F2 [66] 0F 38 F0/F1` and `MOVBE` `[66] 0F 38 F0/F1`).
- **`0x9B` (`FWAIT`) as Standalone Instruction:** Decoding `0x9B` as `X86OpKind::FWAIT` automatically gives exact hardware semantics for standalone `WAIT`/`FWAIT` AND all waiting x87 forms (`FINIT`, `FCLEX`, `FSTCW`, `FSTSW`, `FSAVE`, `FSTENV` = `0x9B` followed by `FN*`) with zero opcode duplication.
- **Hot-Path Inline IR vs. Structured Helpers:**
  - Inline zero-helper IR in `trans_x86_fp_simd.cpp`: reg-reg 128-bit moves (`MOVAPS`/`APD`/`UPS`/`UPD`/`DQA`/`DQU`), reg-reg `MOVSS`/`MOVSD`/`MOVD`/`MOVQ`, reg-reg 128-bit bitwise ops (`PXOR`/`POR`/`PAND`/`PANDN`/`XORP*`/`ORP*`/`ANDP*`/`ANDNP*`), 4/8-byte scalar loads/stores via SoftTLB `GUEST_LOAD`/`GUEST_STORE`, and `MOVBE` via `REV16`/`REV32`/`REV8`.
  - Compact C-ABI helpers in `X86HelperTable` (`load_xmm`, `store_xmm`, `sse_fp_exec`, `simd_int_exec`, `x87_exec`, `fxsave_fxrstor`, `crc32`, `clts`) — every helper uses `CallHelperEffect::CLOBBER_ALL`, enforces 16-byte alignment `#GP(0)` where required by legacy SSE/FXSAVE, performs all memory reads before mutating architectural state, and checks unmasked `#XM`/`#MF` before committing destinations.
  - `FlushLazyCc()` is called before every trapping or `RFLAGS`-reading helper (`FCMOVcc`), and `ResetLazyCc()` is called after every `RFLAGS`-writing helper (`COMISS`/`UCOMISS`/`COMISD`/`UCOMISD`, `PTEST`, `PCMP*STR*`, `FCOMI*`/`FUCOMI*`).

### 5. Review Focus (Critical Invariants to Verify Across Every Task)
1. **Zero RV64/AArch64 Regression & Exact x86 IEEE-754 Semantics:** `DAZ` vs `FTZ` vs `DE`, dst-first NaN precedence, negative QNaN Indefinite, `MIN`/`MAX` operand-2 tie/NaN rule, signed integer indefinite `INT_MIN` on NaN/±Inf/overflow, HardFloat fast-path guard soundness.
2. **True 80-bit `Float80` & `x87`/`MMX` Aliasing:** Explicit integer bit, `FCW.PC` 24/53/64 precision, `TOP` mod-8 stack semantics & `#IS`, `MM0..7` ↔ `st_phys[0..7].mant` (`TOP = 0`, `sign_exp = 0xFFFF`, `ftw_abridged = 0xFF`), `EMMS`, and exact 512-byte 64-bit `FXSAVE`/`FXRSTOR` layout.
3. **Prefix Precedence, 16-Byte Alignment & Fault Precision:** `F2`/`F3` vs `66`, strict `#UD` on `LOCK` + FP/SIMD and VEX `C4`/`C5`, `#GP(0)` on unaligned legacy `m128` and reserved `MXCSR[31:16]`, zero partial state mutation on `#PF`/`#GP`/`#XM`/`#MF`.
4. **Lazy RFLAGS & `X86TbSpecFlags` Coherence:** `CR0.TS`/`EM`/`MP`/`CR4.OSFXSR` gating, `CLTS` TB exit, `FlushLazyCc()`/`ResetLazyCc()` around `RFLAGS`-touching FP/SIMD helpers, `CallHelperEffect::CLOBBER_ALL` everywhere.
5. **DAG, Dependency & Code Style Discipline:** Zero new deps in `vcpkg.json`, 0 violations in `check_include_dag.py`, `clang-format --dry-run --Werror` clean, semantic conventional commits directly on `main`.

---

## Task Breakdown

### Task 1: Layer 0 `prism::softfp` x86 Policy Extensions & Pure-C++20 80-bit `Float80` Engine

**Files:**
- Modify: `src/core/cpu/softfp.hpp`, `src/core/cpu/softfp.cpp`
- Modify: `src/core/arch/aarch64/a64_fp_helpers.cpp` (pass explicit `flush_inputs_to_zero = st.FlushToZero()` & `flag_flushed_input_denormal = true` in `MakeA64Policy`)
- Create: `src/core/cpu/softfp_f80.hpp`, `src/core/cpu/softfp_f80.cpp`
- Modify: `src/core/CMakeLists.txt` (add `cpu/softfp_f80.cpp`)
- Modify: `tests/unit/test_fp_helpers.cpp`

**Interfaces:**
- Produces in `prism::softfp`:
  - `NanToIntPolicy::RETURN_INDEFINITE_MIN`
  - Extended `softfp::Policy` fields (all defaulting so RV64/AArch64 call sites stay 100% compatible): `flush_inputs_to_zero`, `flag_flushed_input_denormal`, `flag_unflushed_input_denormal`, `x86_nan_policy`.
  - `struct Float80 { uint64_t mant = 0ULL; uint16_t sign_exp = 0U; };`, `enum class F80Precision : uint8_t { PC_24, PC_53, PC_64 };`, `enum class F80CmpResult : uint8_t { LT, EQ, GT, UNORDERED };`, `struct F80RemResult { Float80 rem; uint8_t low_quotient; bool incomplete; };`, `struct F80ExtractResult { Float80 exp_val; Float80 sig_val; };`.
  - Pure-C++20 `Float80` operations: `F80Add`, `F80Sub`, `F80Mul`, `F80Div`, `F80Sqrt`, `F80Compare`, `F80RoundToInt`, `F80Rem`, `F80Scale`, `F80Extract`, `F32ToF80`, `F64ToF80`, `F80ToF32`, `F80ToF64`, `Int64ToF80`, `F80ToInt16`, `F80ToInt32`, `F80ToInt64`, `BcdToF80`, `F80ToBcd`, `LoadFloat80`, `StoreFloat80`, plus classification helpers (`F80IsNan`, `F80IsSnan`, `F80IsInf`, `F80IsZero`, `F80IsSubnormal`, `F80IsUnsupported`).

- [ ] **Step 1: Extend `softfp::Policy` and `FpToInt`/`ProcessNan*`/`FlushInputIfFz` in `src/core/cpu/softfp.{hpp,cpp}` and update `MakeA64Policy` in `src/core/arch/aarch64/a64_fp_helpers.cpp`**
- [ ] **Step 2: Implement `src/core/cpu/softfp_f80.{hpp,cpp}` and register in `src/core/CMakeLists.txt`**
- [ ] **Step 3: Add unit tests in `tests/unit/test_fp_helpers.cpp` covering x86 `softfp::Policy` (`DAZ`/`FTZ`/`DE`/dst-first NaN/negative QNaN Indefinite/`INT_MIN` indefinite) and full `Float80` operations (`PC_24`/`53`/`64`, `2^10000` exponent range, 64-bit significand precision, `FPREM`/`FPREM1`, `FSCALE`/`FXTRACT`, `BCD`, pseudo-denormals/unsupported encodings)**
- [ ] **Step 4: Build & verify**
  - Run: `cmake --build --preset default --target prism_core_tests --parallel && ctest --preset default -R "FpHelpersTest|A64Core" --output-on-failure`
  - Run: `clang-format --dry-run --Werror` on all touched files & `python3 scripts/check_include_dag.py --verbose`
- [ ] **Step 5: Commit**
  - `feat(core): add x86 IEEE-754 SoftFP policy and pure-C++20 80-bit Float80 engine`

---

### Task 2: `X86FpuState`, `X86TbSpecFlags` FP Gating & `x86_fp_helpers.{hpp,cpp}` (SSE FP Adapter + HardFloat + `x87` Core + `CRC32`)

**Files:**
- Modify: `src/core/arch/x86_64/x86_defs.hpp` (`X86TbSpecFlags` `fp_ts`/`fp_em`/`fp_mp` bits `[9:7]`; `kX86Mxcsr*` & `kX86Fcw*`/`kX86Fsw*` bitmasks)
- Modify: `src/core/arch/x86_64/x86_sysregs.{hpp,cpp}` (`X86FpuState`, `Fpu()`, reset in `ResetCommonState`, `ClearCr0Ts()`, `WriteCr0` `TS`/`MP` `kSpecFlagsChanged`, `CaptureSpecFlags`)
- Create: `src/core/arch/x86_64/x86_fp_helpers.{hpp,cpp}`
- Modify: `src/core/CMakeLists.txt` (add `arch/x86_64/x86_fp_helpers.cpp`)
- Create: `tests/unit/test_x86_fp_simd.cpp`
- Modify: `tests/CMakeLists.txt` (add `unit/test_x86_fp_simd.cpp` to `prism_core_tests`)

**Interfaces:**
- Consumes: `prism::softfp`, `prism::softfp::Float80`, `X86SysRegBank`, `CpuState`.
- Produces:
  - `X86FpuState` (`st_phys[8]`, `fcw`, `fsw`, `ftw_abridged`, `fop`, `fip`, `fdp`, `fcs`, `fds`, `Top()`, `SetTop()`, `St(i)`, `Push()`, `Pop()`, `EnterMmx()`, `Emms()`, `FullTagWord()`, `SetFullTagWord()`, `HasPendingUnmaskedException()`).
  - `X86SseFpState` & scalar/lane SSE FP ops: `X86F32{Add,Sub,Mul,Div,Sqrt,Min,Max,Rcp,Rsqrt,Round,CmpMask,ComiRflags}`, `X86F64{Add,Sub,Mul,Div,Sqrt,Min,Max,Round,CmpMask,ComiRflags}`, `X86F32ToF64`, `X86F64ToF32`, `X86IntToF32`/`F64`, `X86F32ToInt`/`F64ToInt` (with HardFloat fast path matching `a64_fp_helpers.cpp` when `RM == RN && !FTZ && !DAZ && all_masked && PE == 1`, and `#XM` unmasked exception reporting).
  - Complete `x87` architectural core (`X87ExecResult` indicating `#MF` vs OK): arithmetic, stack/load/store/constants, compares (`FCOM*`/`FUCOM*`/`FCOMI*`/`FTST`/`FXAM`), `FCMOVcc`, `FPREM`/`FPREM1`/`FSCALE`/`FXTRACT`, control/env (`FNINIT`/`FLDCW`/`FNSTCW`/`FNSTSW`/`FNCLEX`/`FFREE`/`FDECSTP`/`FINCSTP`/`FNSAVE`/`FRSTOR`/`FNSTENV`/`FLDENV`), and transcendentals (`FSIN`/`FCOS`/`FSINCOS`/`FPTAN`/`FPATAN`/`FYL2X`/`FYL2XP1`/`F2XM1` with exact special-case rules and `|x| >= 2^63` setting `FSW.C2 = 1`).
  - `X86Crc32(uint32_t acc, uint64_t data, uint8_t bytes)` (SSE4.2 Castagnoli CRC32C).

- [ ] **Step 1: Add `X86TbSpecFlags` FP bits & `MXCSR`/`FCW`/`FSW` constants in `x86_defs.hpp`, and embed `X86FpuState` + `ClearCr0Ts()` in `x86_sysregs.{hpp,cpp}`**
- [ ] **Step 2: Implement `src/core/arch/x86_64/x86_fp_helpers.{hpp,cpp}` and register in `src/core/CMakeLists.txt`**
- [ ] **Step 3: Create `tests/unit/test_x86_fp_simd.cpp` (register in `tests/CMakeLists.txt`) testing SSE FP (`MIN`/`MAX`, `RCP`/`RSQRT`, `ROUND`, `COMI`/`UCOMI`, `DAZ`/`FTZ`/`DE`, `#XM`, HardFloat parity), `x87` (80-bit precision, `FCW.PC`, stack `#IS`, `FPREM1`, `FXAM`, transcendentals, `FNSAVE`/`FRSTOR`), and `X86Crc32`**
- [ ] **Step 4: Build & verify**
  - Run: `cmake --build --preset default --target prism_core_tests --parallel && ctest --preset default -R "X86Fp|X86SysRegs|CoreTest" --output-on-failure`
  - Run: `clang-format --dry-run --Werror` & `python3 scripts/check_include_dag.py --verbose`
- [ ] **Step 5: Commit**
  - `feat(core): add x86_64 FPU state, SSE FP helpers, 80-bit x87 core, and CRC32`

---

### Task 3: `MMX` & `SSE`..`SSE4.2` SIMD Execution Helpers, `FXSAVE`/`FXRSTOR` & `X86HelperTable` Integration

**Files:**
- Create: `src/core/arch/x86_64/x86_simd_helpers.{hpp,cpp}`
- Modify: `src/core/arch/x86_64/x86_runtime_helpers.{hpp,cpp}`
- Modify: `src/core/CMakeLists.txt` (add `arch/x86_64/x86_simd_helpers.cpp`)
- Modify: `tests/unit/test_x86_fp_simd.cpp`

**Interfaces:**
- Consumes: `X86Mmu`, `X86SysRegBank`, `X86FpuState`, `x86_fp_helpers.hpp`, `X86Flags`.
- Produces (exposed in `X86HelperTable` & `MakeDefaultX86Helpers()`):
  - `HelperX86LoadXmm` / `HelperX86StoreXmm`: precise 4/8/16-byte canonical + optional 16-byte alignment (`#GP(0)`) XMM/MMX memory transfer (`MOVAPS`/`APD`/`UPS`/`UPD`/`DQA`/`DQU`/`HPS`/`LPS`/`HPD`/`LPD`/`LDDQU`/`MOVNT*`).
  - `HelperX86SseFpExec`: unified C-ABI dispatcher for all scalar & packed `SSE`/`SSE2`/`SSE3`/`SSE4.1` FP ops (`ADD`/`SUB`/`MUL`/`DIV`/`SQRT`/`MIN`/`MAX`/`RCP`/`RSQRT`/`ADDSUB`/`HADD`/`HSUB`/`ROUND`/`DP`/`CMP`/`COMI`/`UCOMI`/`CVT*` including MMX `CVTPI2P*`/`CVTP*2PI`), enforcing 16-byte alignment on `m128`, pre-mutation `#PF`/`#GP(0)`, and unmasked `#XM` (or `#UD` when `!CR4.OSXMMEXCPT`).
  - `HelperX86SimdIntExec`: unified C-ABI dispatcher for all 64-bit `MMX` (aliasing `st_phys[0..7].mant`) & 128-bit `SSE2`/`SSSE3`/`SSE4.1`/`SSE4.2` packed integer ALU, saturating ops, multiplies (`PMUL*`/`PMADD*`/`PMULHRSW`), `PAVG*`/`PSADBW`/`MPSADBW`/`PHMINPOSUW`, shifts (`PSLL`/`PSRL`/`PSRA`/`PSLLDQ`/`PSRLDQ`), shuffles/packs/unpacks/blends (`SHUF*`/`UNPCK*`/`PUNPCK*`/`PACK*`/`PSHUF*`/`PALIGNR`/`BLEND*`/`PBLEND*`), sign/zero extensions (`PMOVSX*`/`PMOVZX*`), insert/extract (`PINSR*`/`PEXTR*`/`INSERTPS`/`EXTRACTPS`), masks (`PMOVMSKB`/`MOVMSK*`), `PTEST`, `MASKMOVQ`/`MASKMOVDQU`, and SSE4.2 `PCMPESTRM`/`PCMPESTRI`/`PCMPISTRM`/`PCMPISTRI`.
  - `HelperX86X87Exec`: unified C-ABI dispatcher for all `D8..DF` x87 instructions + `FWAIT` (`#MF` when `CR0.NE == 1` & pending unmasked exception) + `EMMS`, with precise `X86Mmu` `m16`/`m32`/`m64`/`m80` memory reads/writes and `FIP`/`FDP`/`FOP` tracking.
  - `HelperX86FxsaveFxrstor`: exact 512-byte 64-bit `FXSAVE`/`FXSAVE64`/`FXRSTOR`/`FXRSTOR64` + `LDMXCSR`/`STMXCSR` (enforcing 16-byte alignment `#GP(0)` on `FXSAVE`/`FXRSTOR` and reserved `MXCSR[31:16]` `#GP(0)` on `LDMXCSR`/`FXRSTOR`).
  - `HelperX86Crc32` & `HelperX86Clts` (`CR0.TS = 0` at CPL 0, `#GP(0)` at CPL > 0, sets `exec_budget = 0` + `on_flush_spec_vaddr`).

- [ ] **Step 1: Define compact packing codecs & enum opcodes in `src/core/arch/x86_64/x86_simd_helpers.hpp` and implement `x86_simd_helpers.cpp`**
- [ ] **Step 2: Wire all 8 new helper pointers into `X86HelperTable` and `MakeDefaultX86Helpers()` in `src/core/arch/x86_64/x86_runtime_helpers.{hpp,cpp}` and add `x86_simd_helpers.cpp` to `src/core/CMakeLists.txt`**
- [ ] **Step 3: Expand `tests/unit/test_x86_fp_simd.cpp` to test `MMX`↔`ST` aliasing & `EMMS`, `SSE2`/`SSSE3`/`SSE4.1`/`SSE4.2` packed integer/shuffle/blend/`PTEST`/`PCMPESTRI`/`PCMPISTRI`/`PCMPESTRM`/`PCMPISTRM`, `FXSAVE64`/`FXRSTOR64` byte-level layout & `#GP(0)` alignment/MXCSR traps, and `HelperX86X87Exec` / `HelperX86Clts`**
- [ ] **Step 4: Build & verify**
  - Run: `cmake --build --preset default --target prism_core_tests --parallel && ctest --preset default -R "X86" --output-on-failure`
  - Run: `clang-format --dry-run --Werror` & `python3 scripts/check_include_dag.py --verbose`
- [ ] **Step 5: Commit**
  - `feat(core): add MMX, SSE-SSE4.2 SIMD, FXSAVE/FXRSTOR, and x87 runtime helpers`

---

### Task 4: Table-Driven `X86Decoder` & `X86Asm` Extension for `x87`, `MMX`, and `SSE`..`SSE4.2`

**Files:**
- Modify: `src/jit/frontend/x86_64/x86_decoder.hpp`, `src/jit/frontend/x86_64/x86_decoder.cpp`
- Modify: `tests/common/x86_asm.hpp`
- Modify: `tests/unit/test_x86_frontend.cpp`

**Interfaces:**
- Produces:
  - `X86DecodedInsn::mandatory_prefix` (`0`, `0x66`, `0xF2`, `0xF3`) and `X86Prefixes::last_rep_prefix` resolved cleanly in `DecodeX86Insn`.
  - Complete `X86OpKind` enumerators and compile-time table entries across:
    - `kMap1`: `0x9B` (`FWAIT`), `0xD8..0xDF` (`X87` escape decoder covering all memory & register forms including SSE3 `FISTTP` and `FCOMI*`/`FUCOMI*`/`FCMOV*`/`FNSTSW AX`), and `0xC4`/`0xC5` explicitly `#UD` in `LONG_64` (no VEX/AVX).
    - `kMap0F`: `0F 06` (`CLTS`), `0F 10..17` (SSE moves), `0F 18` (`PREFETCH*`), `0F 28..2F` (aligned/NT moves, `CVT*`, `COMI*`/`UCOMI*`), `0F 50..5F` (SSE FP arithmetic/bitwise/sqrt/rcp/rsqrt/min/max), `0F 60..7F` (MMX/SSE2 packed integer, `MOVD`/`MOVQ`, `PSHUF*`, `Grp12..14` packed shifts, `EMMS`, `HADDP*`/`HSUBP*`), `0F AE` (`Grp15` extended with `FXSAVE`/`FXRSTOR`/`LDMXCSR`/`STMXCSR`), `0F C2..C6` (`CMP*`, `MOVNTI`, `PINSRW`, `PEXTRW`, `SHUF*`), `0F D0..FF` (`ADDSUB*`, `MOVQ2DQ`/`MOVDQ2Q`, `LDDQU`, `MASKMOVQ`/`MASKMOVDQU`, full `PADD*`/`PSUB*`/`PMUL*`/`PAND*`/`POR`/`PXOR`/`PAVG*`/`PSADBW`/`PMIN*`/`PMAX*`/`PMOVMSKB`/`PSLL*`/`PSRL*`/`PSRA*`).
    - `kMap0F38`: full `SSSE3` (`PSHUFB`, `PHADD*`, `PHSUB*`, `PMADDUBSW`, `PMULHRSW`, `PSIGN*`, `PABS*`), `SSE4.1` (`PBLENDVB`, `BLENDVPS`, `BLENDVPD`, `PTEST`, `PMOVSX*`, `PMOVZX*`, `PMULDQ`, `PCMPEQQ`, `MOVNTDQA`, `PACKUSDW`, `PMIN*`/`PMAX*`, `PMULLD`, `PHMINPOSUW`), and `SSE4.2` (`PCMPGTQ`, `CRC32` `F2 [66] 0F 38 F0/F1` coexisting cleanly with `MOVBE` `[66] 0F 38 F0/F1`).
    - `kMap0F3A`: full `SSSE3` (`PALIGNR`), `SSE4.1` (`ROUND*`, `BLENDPS`/`PD`, `PBLENDW`, `PEXTR*`, `EXTRACTPS`, `INSERTPS`, `PINSR*`, `DPPS`/`DPPD`, `MPSADBW`), and `SSE4.2` (`PCMPESTRM`, `PCMPESTRI`, `PCMPISTRM`, `PCMPISTRI`).
  - Strict validation: `LOCK` prefix on any FP/SIMD/x87/CRC32/CLTS instruction returns `INVALID_UD`; memory-only encodings (`FXSAVE`, `FXRSTOR`, `LDMXCSR`, `STMXCSR`, `MOVNTI`, `MOVNTPS/PD/DQ/DQA/Q`, `MOVLPS/HPS/LPD/HPD`, `LDDQU`) reject `mod == 3` with `INVALID_UD`; reg-only encodings (`MOVHLPS`, `MOVLHPS`, `MOVMSK*`, `PMOVMSKB`, `MASKMOVQ/DQU`, `MOVQ2DQ`, `MOVDQ2Q`, `PEXTRW 0F C5`) reject `mod != 3`.
  - Clean `X86Asm` emitter methods in `tests/common/x86_asm.hpp` for SSE/MMX/x87/FXSAVE/CRC32/CLTS sequences.

- [ ] **Step 1: Extend `X86OpKind`, `X86Prefixes`, `X86DecodedInsn`, and the 4 compile-time maps + group/x87 decoders in `src/jit/frontend/x86_64/x86_decoder.{hpp,cpp}`**
- [ ] **Step 2: Extend `tests/common/x86_asm.hpp` with SSE/MMX/x87/FXSAVE/CRC32/CLTS assembler helpers**
- [ ] **Step 3: Add thorough decoder unit tests in `tests/unit/test_x86_frontend.cpp` covering all 4 maps, prefix precedence, REX `XMM8..15`, `D8..DF` reg/mem x87 escapes, `Grp12..15`, `CRC32` vs `MOVBE`, and `#UD` rejections**
- [ ] **Step 4: Build & verify**
  - Run: `cmake --build --preset default --target prism_jit_tests --parallel && ctest --preset default -R "X86Decoder" --output-on-failure`
  - Run: `clang-format --dry-run --Werror` & `python3 scripts/check_include_dag.py --verbose`
- [ ] **Step 5: Commit**
  - `feat(jit): extend x86_64 table-driven decoder and test assembler for x87, MMX, and SSE-SSE4.2`

---

### Task 5: `trans_x86_fp_simd.cpp` Lowering & `X86Translator` Integration

**Files:**
- Create: `src/jit/frontend/x86_64/trans_x86_fp_simd.cpp`
- Modify: `src/jit/frontend/x86_64/x86_translator_internal.hpp` (declare `TranslateX86FpSimd`, add helper to emit `ReadXmmLo`/`Hi`, `WriteXmmLo`/`Hi`, `ResetLazyCc`)
- Modify: `src/jit/frontend/x86_64/x86_translator.cpp` (dispatch `TranslateX86FpSimd(ctx, decoded)`)
- Modify: `src/jit/frontend/x86_64/trans_x86_alu.cpp` (lower `MOVBE` via `REV16`/`REV32`/`REV8`)
- Modify: `src/jit/frontend/x86_64/trans_x86_sys.cpp` (lower `CLTS` with CPL 0 check + `HelperX86Clts` + TB termination)
- Modify: `src/jit/CMakeLists.txt` (add `frontend/x86_64/trans_x86_fp_simd.cpp`)
- Modify: `tests/unit/test_x86_frontend.cpp`

**Interfaces:**
- Consumes: `X86DecodedInsn`, `X86HelperTable`, `X86TbSpecFlags` (`sse_en`, `fp_ts`, `fp_em`, `fp_mp`), `IrBuilder`, `x86_simd_helpers.hpp`.
- Produces:
  - Complete `TranslateX86FpSimd(X86TransCtx&, const X86DecodedInsn&)`:
    - Compile-time `#NM` / `#UD` gating matching Intel SDM Vol. 3A Table 2-2.
    - Inline zero-helper IR for hot reg-reg XMM moves & 128-bit bitwise ops (`MOVAPS`/`APD`/`UPS`/`UPD`/`DQA`/`DQU`/`MOVSS`/`MOVSD`/`MOVD`/`MOVQ`/`PXOR`/`POR`/`PAND`/`PANDN`/`XORP*`/`ORP*`/`ANDP*`/`ANDNP*`) and inline SoftTLB `GUEST_LOAD`/`GUEST_STORE` for 4/8-byte scalar moves (`MOVSS`/`MOVSD`/`MOVD`/`MOVQ`, preserving upper XMM bits on `MOVSS`/`MOVSD` reg-reg and zeroing upper bits on memory loads & `MOVD`/`MOVQ`!).
    - `CALL_HELPER` (`CLOBBER_ALL`) lowering for `load_xmm`/`store_xmm` (16-byte aligned/unaligned), `sse_fp_exec`, `simd_int_exec`, `x87_exec`, `fxsave_fxrstor`, `crc32`, and `PREFETCH*` (architectural NOP after valid EA decode).
    - Exact `FlushLazyCc()` before trapping/`RFLAGS`-reading helpers (`FCMOVcc`) and `ResetLazyCc()` after `RFLAGS`-writing helpers (`COMI*`/`UCOMI*`/`PTEST`/`PCMP*STR*`/`FCOMI*`).
    - `MOVBE` lowering in `trans_x86_alu.cpp` (16/32/64-bit byte-swapped load/store) and `CLTS` in `trans_x86_sys.cpp`.

- [ ] **Step 1: Implement `src/jit/frontend/x86_64/trans_x86_fp_simd.cpp` and wire into `x86_translator_internal.hpp`, `x86_translator.cpp`, `trans_x86_alu.cpp` (`MOVBE`), `trans_x86_sys.cpp` (`CLTS`), and `src/jit/CMakeLists.txt`**
- [ ] **Step 2: Add translator execution unit tests in `tests/unit/test_x86_frontend.cpp` covering inline XMM fast paths, `CR0.TS`/`CR0.EM`/`CR4.OSFXSR` `#NM`/`#UD` gates, `CLTS`, `COMISD`+`Jcc`, `PTEST`+`JZ`/`JC`, 16B alignment `#GP(0)`, `#XM`/`#MF` faults, `MOVBE`, `CRC32`, `MMX`/`EMMS`, and `x87` sequences**
- [ ] **Step 3: Build & verify**
  - Run: `cmake --build --preset default --target prism_jit_tests --parallel && ctest --preset default -R "X86" --output-on-failure`
  - Run: `clang-format --dry-run --Werror` & `python3 scripts/check_include_dag.py --verbose`
- [ ] **Step 4: Commit**
  - `feat(jit): add x86_64 FP, SIMD, MMX, and x87 translator lowering`

---

### Task 6: `X86Cpu` FP/SIMD State Integration & Bare-Metal `long double` / Lazy-FPU / SSE4.2 Tests

**Files:**
- Modify: `src/machine/arch/x86_64/x86_cpu.cpp` (ensure `ResetToBoot` zeroes `fpr`/`vreg_hi` cleanly alongside `sysregs_.Fpu()` & `MXCSR`, and verify `WriteCr0`/`CLTS` `on_flush_spec_vaddr` invalidation hook keeps TB spec cache coherent on `CR0.TS`/`EM`/`MP` changes)
- Modify: `tests/unit/test_x86_baremetal.cpp`

**Interfaces:**
- Consumes: `X86Cpu`, `X86Asm`, `CreateIrInterpExecutionEngine`, `CreateJitExecutionEngine`.
- Produces:
  - End-to-end bare-metal `EM_X86_64` execution tests (run under BOTH `ir-interp` and `jit`):
    1. **80-bit `x87` `long double` + `FXSAVE64`/`FXRSTOR64` workload:** exercises `FLD`/`FMUL`/`FADD`/`FSQRT`/`FSIN`/`FCOS`/`FYL2X`/`FPREM1`/`FISTP` + full 512-byte `FXSAVE64` → clobber XMM & x87 → `FXRSTOR64` restoration.
    2. **OS Lazy FPU Context Switch (`CR0.TS = 1` → `#NM` → `CLTS` + `FXRSTOR` → `IRETQ`):** Ring 3 executes SSE instruction with `CR0.TS = 1`, traps to Ring 0 IDT64 `#NM` handler (vector 7), handler executes `CLTS` + `FXRSTOR` + `IRETQ`, Ring 3 transparently resumes and finishes the SSE computation!
    3. **`MMX`/`EMMS`/`x87` Aliasing & SSE4.2 String/CRC32 Kernel:** verifies `MM0..7` ↔ `ST(0..7)` aliasing, `EMMS`, `PCMPISTRI` null-terminated `strlen`/`strchr`, and Castagnoli `CRC32` over a multi-byte buffer.

- [ ] **Step 1: Verify/tighten `X86Cpu` reset, `MXCSR`/`fpr`/`vreg_hi` hygiene, and `on_flush_spec_vaddr` wiring in `src/machine/arch/x86_64/x86_cpu.cpp`**
- [ ] **Step 2: Add the 3 end-to-end bare-metal FP/SIMD/x87/lazy-FPU tests in `tests/unit/test_x86_baremetal.cpp` (both `ir-interp` and `jit`)**
- [ ] **Step 3: Build & verify**
  - Run: `cmake --build --preset default --target prism_machine_tests --parallel && ctest --preset default -R "X86Baremetal" --output-on-failure`
  - Run: `clang-format --dry-run --Werror` & `python3 scripts/check_include_dag.py --verbose`
- [ ] **Step 4: Commit**
  - `test(machine): add x86_64 bare-metal x87, lazy-FPU #NM, MMX, and SSE4.2 execution tests`

---

### Task 7: FP / SIMD / `x87` / `MMX` `ir-interp` vs. Native JIT Differential Verification & Full Phase 2 Quality Gate

**Files:**
- Modify: `tests/diff/test_x86_ir_vs_jit.cpp`

**Interfaces:**
- Upgrades `CompareX86` to verify bit-exact equality of:
  - All 16 GPRs, `RIP`, materialized `RFLAGS`, `FS_BASE`/`GS_BASE`/`KERNEL_GS_BASE`, `CR2`, `CPL`, `instret`, `trap_pending`/`pending_trap`, DRAM, and Port I/O logs (existing Phase 1 checks)
  - **PLUS** all 16 128-bit `XMM0..15` (`cpu.fpr[0..15]`, `cpu.vreg_hi[0..15]`), `X86Mxcsr(cpu)`, and complete `X86FpuState` (`st_phys[0..7]` `{mant, sign_exp}`, `fcw`, `fsw`, `ftw_abridged`, `fop`, `fip`, `fdp`).
- Adds 5 comprehensive differential test suites (each with explicit architectural post-checks):
  1. `SseScalarAndPackedFpParity`: `ADD`/`SUB`/`MUL`/`DIV`/`SQRT`/`MIN`/`MAX`/`RCP`/`RSQRT`/`ADDSUB`/`HADD`/`HSUB`/`ROUND`/`DP`/`CMP`/`COMI`/`UCOMI`/`CVT*` across normal/subnormal/`±0`/`±Inf`/`qNaN`/`sNaN`, all 4 `MXCSR.RC` modes, `DAZ`/`FTZ`, and HardFloat vs SoftFP parity.
  2. `SimdPackedIntSsse3Sse4AndCrc32Parity`: `SSE2`/`SSSE3`/`SSE4.1`/`SSE4.2` integer ALU, saturating ops, multiplies, shifts, shuffles/blends/`PSHUFB`/`PALIGNR`, `PMOVSX*`/`PMOVZX*`, `PINSR*`/`PEXTR*`/`INSERTPS`/`EXTRACTPS`, `PTEST`, `PCMPESTRM`/`PCMPESTRI`/`PCMPISTRM`/`PCMPISTRI`, `MOVBE`, and `CRC32`.
  3. `X87Extended80BitAndTranscendentalsParity`: 64-bit significand precision beyond `f64`, `FCW.PC` 24/53/64, `FPREM`/`FPREM1`, `FSCALE`/`FXTRACT`, `FCOMI`/`FUCOMI` + `FCMOVcc`, `FBLD`/`FBSTP`, `FSIN`/`FCOS`/`FSINCOS`/`FPTAN`/`FPATAN`/`FYL2X`/`FYL2XP1`/`F2XM1`, `FNSAVE`/`FRSTOR`/`FNSTENV`/`FLDENV`.
  4. `MmxAliasingEmmsAndFxsaveFxrstorParity`: `MM0..7` ↔ `ST(0..7)` aliasing, `EMMS`, `MOVQ2DQ`/`MOVDQ2Q`, `CVTPI2PD`/`CVTPD2PI`, `LDMXCSR`/`STMXCSR`, and 512-byte `FXSAVE64`/`FXRSTOR64` round-trip.
  5. `FpSimdExceptionsAndGatingParity`: `#NM` (`CR0.TS=1`) + `CLTS` recovery, `#UD` (`CR4.OSFXSR=0`/`CR0.EM=1`), `#GP(0)` (unaligned 16B `MOVAPS`/`MOVDQA`/`FXSAVE`, reserved `MXCSR`), `#XM` unmasked SSE exception, and `#MF` unmasked x87 exception via `FWAIT`.

- [ ] **Step 1: Upgrade `CompareX86` and add all 5 FP/SIMD/x87/MMX differential tests in `tests/diff/test_x86_ir_vs_jit.cpp`**
- [ ] **Step 2: Run full Phase 2 verification gate**
  - `cmake --build --preset default --parallel`
  - `ctest --preset default --output-on-failure -j 8` (full unsandboxed suite: 100% pass)
  - `python3 scripts/check_include_dag.py --verbose` (0 violations)
  - `python3 -m unittest discover -s tests/scripts` (45/45 pass)
  - `clang-format --dry-run --Werror` on all new/modified `.hpp`/`.cpp` files (0 diffs)
- [ ] **Step 3: Commit**
  - `test(diff): add x86_64 FP, SIMD, MMX, and x87 IR-vs-JIT differential verification`
