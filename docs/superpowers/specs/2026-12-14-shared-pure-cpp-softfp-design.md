# Shared Pure-C++20 IEEE-754 SoftFP Core & Removal of `berkeley-softfloat-riscv`

**Date:** 2026-12-14  
**Scope:** Replace the external `berkeley-softfloat-riscv` local vcpkg overlay (`cmake/vcpkg-ports/`) with a single shared, zero-dependency, pure-C++20 IEEE 754-2008 SoftFP engine under `src/core/cpu/softfp.{hpp,cpp}` consumed by both `riscv64` and `aarch64`.

---

## 1. Intent & Why

Today, `prism` maintains two separate software floating-point implementations:
1. `src/core/arch/aarch64/a64_fp_helpers.cpp`: a complete, self-contained pure-C++20 IEEE 754-2008 engine (`f16`/`f32`/`f64`, 128-bit single-rounding FMA, exact division/sqrt, 5 rounding modes, fixed-point & integer conversions).
2. `src/core/arch/riscv/fp_helpers.cpp`: a host-FPU hardfloat fast path backed on cold/edge/conversion paths by `berkeley-softfloat-riscv`, which is the **sole** reason `cmake/vcpkg-ports/berkeley-softfloat-riscv/` and `VCPKG_OVERLAY_PORTS` in `CMakePresets.json` exist.

Consolidating both architectures onto one pure-C++20 Layer 0 SoftFP core eliminates the custom vcpkg overlay port entirely, removes a C third-party dependency and its `THREAD_LOCAL` global state, and gives both `riscv64` and `aarch64` a single audited IEEE-754 arithmetic substrate with explicit per-architecture policy flags.

---

## 2. Goals, Non-Goals & Anti-Goals

### Goals
- **Zero external SoftFloat dependency:** Delete `cmake/vcpkg-ports/berkeley-softfloat-riscv/` (and empty `cmake/vcpkg-ports/`), remove `berkeley-softfloat-riscv` from `vcpkg.json`, `CMakeLists.txt`, `src/core/CMakeLists.txt`, and remove `VCPKG_OVERLAY_PORTS` from `CMakePresets.json`.
- **100% bit-exact RISC-V RV64FD compliance (Unprivileged Spec §§11–12 & IEEE 754-2008):**
  - Canonical quiet NaN outputs (`0x7FC0'0000` / `0x7FF8'0000'0000'0000`).
  - Exact **after-rounding** tininess detection (IEEE 754-2008 §7.5, RV64 Spec §11.2).
  - Exact `0 * Inf + qNaN` invalid flag in FMA, exact `FMIN`/`FMAX` signed-zero/NaN rules, exact `FCVT` NaN → `MAX_POS` saturation without `NX`, and exact `-0.x → 0` unsigned conversion (`NX`, not `NV`).
  - Preserve the existing zero-frame hardfloat fast path in `src/core/arch/riscv/fp_helpers.cpp` (zero runtime regression on hot FP workloads).
- **100% bit-exact ARMv8 FP compliance:** Preserve every existing `A64FpState` behavior (before-rounding tininess, `FPCR.DN` NaN propagation vs default NaN, `FPCR.FZ` input/output flush-to-zero + `IDC`/`UFC`, `FMULX`, `f16` conversions, fixed-point `fbits`, `FRINT*`, `FCMP`/`FCMPE`, `FRECPE`/`FRSQRTE`/`FRECPS`/`FRSQRTS`).
- **Zero thread-local mutable globals:** All exception flags are returned explicitly through a stack-local `uint32_t& flags` output mask (structurally TSan-clean and re-entrant).
- **Zero include-DAG changes:** Place the shared engine in `src/core/cpu/softfp.{hpp,cpp}`, which already satisfies `CORE_SUB_ALLOWED` (`cpu -> {""}`, `arch -> {"", "cpu", "mmu"}`) in `scripts/check_include_dag.py`.

### Non-Goals
- Implementing RISC-V `Zfh` (`f16`) or `Q` (`f128`) extensions.
- Changing any JIT IR ops, translator codegen, or C-ABI helper signatures (`HelperFpArith`, `HelperFpFma`, `HelperFpCmp`, `HelperFpCvt`, `HelperFpMarkDirty`).
- Modifying AArch64 `FEAT_CRC32` (`A64Crc32` stays in `a64_fp_helpers.cpp`).

### Anti-Goals
- Introducing `__int128` (must stay portable C++20 `U128` for `-Wpedantic` on Linux GCC 15 and AppleClang).
- Introducing any host `<cfenv>` (`fesetround`/`fetestexcept`) dependency in the SoftFP core.

---

## 3. Approaches Considered

| Approach | Description | Trade-offs |
|---|---|---|
| **A (Selected): Shared Layer 0 `src/core/cpu/softfp.{hpp,cpp}`** | Extract the pure-C++20 IEEE-754 engine from `a64_fp_helpers.cpp` into `src/core/cpu/softfp.{hpp,cpp}`, parameterized by a lightweight `SoftFpPolicy` struct; wire both `riscv/fp_helpers.cpp` and `aarch64/a64_fp_helpers.cpp` to it and delete the vcpkg overlay. | Eliminates ~500 lines of duplicated 128-bit IEEE-754 arithmetic; one audited core for both architectures; requires full regression verification on both RV64 and AArch64 FP tests. |
| **B (Rejected): Standalone RV64 SoftFP inside `riscv/fp_helpers.cpp`** | Copy/rewrite a separate SoftFP engine inside `src/core/arch/riscv/fp_helpers.cpp`, leaving `a64_fp_helpers.cpp` untouched. | Zero touch on AArch64, but duplicates subtle 128-bit FMA/div/sqrt/rounding code across two files. |

---

## 4. Detailed Design

### 4.1 Module Placement & Public Contract (`src/core/cpu/softfp.hpp`)

```cpp
namespace prism::softfp {

enum class RoundMode : uint8_t {
  TIE_EVEN = 0,  // IEEE RNE (RV64 rm=0, ARMv8 RN)
  ZERO     = 1,  // IEEE RTZ (RV64 rm=1, ARMv8 RZ)
  NEG_INF  = 2,  // IEEE RDN (RV64 rm=2, ARMv8 RM)
  POS_INF  = 3,  // IEEE RUP (RV64 rm=3, ARMv8 RP)
  TIE_AWAY = 4,  // IEEE RMM (RV64 rm=4, ARMv8 RA)
};

// Architecture-neutral exception flag bits (explicitly mapped by RV64 / ARMv8 adapters).
namespace flag {
constexpr uint32_t kInexact       = 1U << 0;  // NX / IXC
constexpr uint32_t kUnderflow     = 1U << 1;  // UF / UFC
constexpr uint32_t kOverflow      = 1U << 2;  // OF / OFC
constexpr uint32_t kDivideByZero  = 1U << 3;  // DZ / DZC
constexpr uint32_t kInvalid       = 1U << 4;  // NV / IOC
constexpr uint32_t kInputDenormal = 1U << 5;  // ARMv8 IDC (unused on RV64)
}  // namespace flag

enum class TininessMode : uint8_t {
  BEFORE_ROUNDING = 0,  // ARMv8-A
  AFTER_ROUNDING  = 1,  // RISC-V Spec §11.2
};

enum class NanToIntPolicy : uint8_t {
  RETURN_ZERO    = 0,  // ARMv8-A
  RETURN_MAX_POS = 1,  // RISC-V Spec §11.7
};

struct Policy {
  RoundMode round_mode = RoundMode::TIE_EVEN;
  TininessMode tininess = TininessMode::BEFORE_ROUNDING;
  NanToIntPolicy nan_to_int = NanToIntPolicy::RETURN_ZERO;
  bool default_nan = false;    // true on RISC-V always; FPCR.DN on ARMv8
  bool flush_to_zero = false;  // false on RISC-V always; FPCR.FZ on ARMv8
};

struct ResultFlags {
  uint32_t flags = 0U;  // Bitwise OR of `softfp::flag::k*`
};

}  // namespace prism::softfp
```

**Notice:** `softfp::flag::kInexact..kInvalid` (`bits 0..4`) intentionally match RISC-V `fcsr.fflags[4:0]` 1-to-1 (enforced by `static_assert`), while `a64_fp_helpers.cpp` maps them cleanly into ARMv8 `FPSR` (`IOC=bit0`, `DZC=bit1`, `OFC=bit2`, `UFC=bit3`, `IXC=bit4`, `IDC=bit7`).

**Exported Operations (`src/core/cpu/softfp.{hpp,cpp}`):**
- **Classification & ordering:** `IsNan`, `IsSnan`, `IsInf`, `IsZero`, `IsSubnormal`, `LessWithSignedZero` (templated on `uint32_t` / `uint64_t` in header), `ProcessNan1/2/3`.
- **Single (`uint32_t`) & Double (`uint64_t`) arithmetic:** `Add`, `Sub`, `Mul`, `Mulx` (ARMv8 `0 * Inf = ±2.0`), `Div`, `Sqrt`, `Fma`, `RoundToInt`.
- **Precision conversions:** `F32ToF64`, `F64ToF32`, `F16ToF32`, `F32ToF16`, `F16ToF64`, `F64ToF16`.
- **Integer / Fixed-point conversions:** `IntToF32`, `IntToF64`, `F32ToInt`, `F64ToInt` (supporting `is_signed`, `is_64bit`, `fbits`, explicit `RoundMode`, and `Policy::nan_to_int`).

### 4.2 Exact After-Rounding Tininess Algorithm (IEEE 754-2008 §7.5)

Inside `RoundPackFp<Bits>(bool sign, int32_t exp, uint64_t sig, RoundMode rm, const Policy& policy, uint32_t& flags)`:
1. Normalize `sig` so its MSB sits at `kLeadBit = kFracBits + 3` (`guard = bit 2`, `round = bit 1`, `sticky = bit 0`) and compute `biased_exp = exp + kExpBias`.
2. When `biased_exp <= 0`:
   - If `policy.flush_to_zero`: raise `kUnderflow` and return signed zero (ARMv8 `FZ=1`).
   - Compute `tiny`:
     - If `policy.tininess == TininessMode::BEFORE_ROUNDING`: `tiny = true`.
     - If `policy.tininess == TininessMode::AFTER_ROUNDING`:
       - If `biased_exp < 0`: `tiny = true` (unrounded magnitude `< 0.5 * min_normal`, so unbounded-exponent rounding can never reach `min_normal`).
       - If `biased_exp == 0`: check unbounded-exponent rounding at full `kFracBits + 1` precision *before* subnormal shifting:
         ```cpp
         const uint64_t unbounded_mant = sig >> 3;
         const uint64_t unbounded_rb = sig & 7ULL;
         const bool unbounded_inc = ShouldIncrement(sign, unbounded_mant, unbounded_rb, rm);
         tiny = (unbounded_mant + (unbounded_inc ? 1ULL : 0ULL)) < (uint64_t{2} << T::kFracBits);
         ```
   - Shift `sig = Shr64Jam(sig, static_cast<unsigned>(1 - biased_exp))` and set `biased_exp = 0`.
3. Round `mant = sig >> 3` using `round_bits = sig & 7ULL` and `ShouldIncrement(sign, mant, round_bits, rm)`.
4. Apply carry into `biased_exp` (`biased_exp == 0 && mant == (1ULL << kFracBits) → biased_exp = 1`; normal carry `→ mant >>= 1, ++biased_exp`).
5. Handle overflow (`biased_exp >= kExpMax → kOverflow | kInexact`).
6. If `round_bits != 0`: raise `kInexact`, and if `tiny`: raise `kUnderflow`.

This guarantees both subtle IEEE-754 boundary cases on `f32` and `f64` across all 5 rounding modes:
- `|x| = (2^(p) - 0.5) * 2^(emin - p)` under `RNE` → rounds to `min_normal` with **`NX` only (no `UF`)** on RISC-V, and **`UF | NX`** on ARMv8.
- `|x| = (2^(p) - 1.5) * 2^(emin - p)` under `RNE` → rounds to `min_normal` with **`UF | NX`** on both RISC-V and ARMv8.

### 4.3 RISC-V Adapter (`src/core/arch/riscv/fp_helpers.cpp`)

- Remove `#include <berkeley-softfloat-riscv/softfloat.h>` and all `softfloat_*` global state accesses.
- Keep `FpTraits<float>` / `FpTraits<double>`, `CanUseHardFloat`, `TryHardFloatArith`, `EvalFpArithFast`, `EvalFpFmaFast`, `EvalFpCmpFast`, `Classify`, and `MarkFsDirtyAndFlushVaddr` completely intact so hot hardfloat performance is unchanged.
- Build a `constexpr softfp::Policy MakeRiscvFpPolicy(uint8_t inst_rm, const CpuState* cpu)`:
  - `round_mode`: maps RV64 `rm` (`0..4`, or `fcsr.frm` when `rm == 7`).
  - `tininess = TininessMode::AFTER_ROUNDING`, `nan_to_int = NanToIntPolicy::RETURN_MAX_POS`, `default_nan = true`, `flush_to_zero = false`.
- Replace cold `SfAdd/SfSub/SfMul/SfDiv/SfSqrt/SfMulAdd`, `EvalFminMax`, `EvalFpCmpSlow` (`FEQ`/`FLT`/`FLE` exact sNaN/qNaN signaling rules), and `HelperFpCvt` (all 18 conversions, preserving `Sext32` for `.W`/`.WU`) with direct calls into `prism::softfp::*`, committing `raised = flags & 0x1FU` via `CommitFpEffects(cpu, raised, writes_fpr)`.

### 4.4 ARMv8 Adapter (`src/core/arch/aarch64/a64_fp_helpers.cpp`)

- Keep `a64_fp_helpers.hpp` public API 100% unchanged (zero caller churn in `a64_runtime_helpers.cpp`, `a64_simd_helpers.cpp`, or `test_a64_core.cpp`).
- Map `A64FpState` ↔ `softfp::Policy` (`BEFORE_ROUNDING`, `RETURN_ZERO`, `default_nan = st.DefaultNan()`, `flush_to_zero = st.FlushToZero()`) and translate `softfp::flag::*` → `a64::kFpsr*`.
- Delegate all `f32`/`f64`/`f16`/integer/fixed-point operations to `prism::softfp::*`, leaving ARMv8-specific wrappers (`Min`/`Max`/`MinNm`/`MaxNm`, `CompareNzcv`, `Recpe`/`Rsqrte`/`Recps`/`Rsqrts`, `A64Crc32`) cleanly in `a64_fp_helpers.cpp`.

### 4.5 Build, Dependency & Documentation Cleanup

- Delete `cmake/vcpkg-ports/berkeley-softfloat-riscv/` (and remove the empty `cmake/vcpkg-ports/` and `cmake/` directories if empty).
- `vcpkg.json`: remove `"berkeley-softfloat-riscv"` (also update stale RV64-only `"description"` if desired — builder call).
- `CMakePresets.json`: remove `"VCPKG_OVERLAY_PORTS": "${sourceDir}/cmake/vcpkg-ports"` from `default` preset.
- `CMakeLists.txt`: remove `find_package(berkeley-softfloat-riscv CONFIG REQUIRED)` and `berkeley-softfloat-riscv::softfloat` from the target verification loop.
- `src/core/CMakeLists.txt`: add `cpu/softfp.cpp` and remove `berkeley-softfloat-riscv::softfloat` from `PRIVATE` link libraries.
- Docs: update [docs/architecture.md](../../architecture.md), [docs/riscv.md](../../riscv.md), [docs/aarch64.md](../../aarch64.md), and [README.md](../../../README.md) to reflect the unified zero-dependency pure-C++20 SoftFP core.

---

## 5. Verification Plan

1. **Exhaustive Unit Tests (`tests/unit/test_fp_helpers.cpp` + `tests/unit/test_a64_core.cpp`):**
   - Existing `FpHelpersTest.*` and `A64CoreTest.SoftFp*` suites must pass 100% unchanged.
   - Add dedicated tests in `test_fp_helpers.cpp` targeting every subtle IEEE-754 / RISC-V corner case:
     - **After-rounding vs before-rounding tininess** on `f32` and `f64` (`FADD`, `FMUL`, `FDIV`, `FMADD`, `FCVT.S.D`) for both the "rounds to `min_normal` without `UF`" case and the "rounds to `min_normal` with `UF`" case across all 5 rounding modes (`RNE`, `RTZ`, `RDN`, `RUP`, `RMM`).
     - **FMA edge cases:** `0 * Inf + qNaN` (`NV` + canon qNaN), massive cancellation to exact `+0.0`/`-0.0` (under `RNE` vs `RDN`), single-rounding vs double-rounding witness inputs, `FNMSUB`/`FNMADD` sign-flip cases.
     - **`FCVT` boundaries:** NaN → `MAX_POS` (`NV`, no `NX`), `±Inf`, `-0.4`/`-0.6`/`-1.0` to `WU`/`LU` (`NX` vs `NV`), `±2^31`, `±2^63`, `2^64 - 1024`, `Sext32` on `.WU` (`0x80000000` → `0xFFFFFFFF80000000`), and `RMM` ties-away.
     - **`FEQ`/`FLT`/`FLE` & `FMIN`/`FMAX`:** `sNaN` vs `qNaN`, `-0.0` vs `+0.0`, unboxed `.S` inputs.
     - **Differential sanity check** against host `<cmath>` / hardware FPU (`std::fma`, `std::sqrt`, `+`, `-`, `*`, `/`) across hundreds of pseudo-random normal, subnormal, and boundary bit patterns.
2. **Full Build & Test Matrix:**
   - Clean reconfigure & build across `default` (`-Werror`), `asan-ubsan`, and `tsan` presets (verifying vcpkg runs cleanly with **zero** `VCPKG_OVERLAY_PORTS`).
   - Run all **473+** CTest unit & IR-vs-JIT differential tests (`prism_diff_tests` covering both RV64 and AArch64).
   - Run `python3 scripts/check_include_dag.py --verbose` (0 violations) and `clang-format --dry-run --Werror` (0 drift).
   - If `riscv-tests` or Linux workloads are available, run live Linux `sha256` / FP smoke tests on both `riscv64` and `aarch64`.

---

## 6. Left to the Builder

- Whether to also update the one-line `"description"` string in `vcpkg.json` while removing `"berkeley-softfloat-riscv"`.
- Helper organization inside `src/core/cpu/softfp.cpp` (splitting `f16` helpers cleanly from templated `f32`/`f64` ops).
