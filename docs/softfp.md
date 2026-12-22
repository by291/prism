# Floating-Point Architecture: Pure-C++20 `prism::softfp` & HardFloat Fast Paths

This document specifies `prism`'s floating-point architecture shared across `riscv64`, `aarch64`, and `x86_64`: the zero-dependency Layer 0 pure-C++20 IEEE 754-2008 SoftFP core (`src/core/cpu/softfp.{hpp,cpp}`, plus 80-bit `Float80` for x87), per-architecture `softfp::Policy` parameterization, exact `AFTER_ROUNDING` vs. `BEFORE_ROUNDING` tininess detection, O(1) exact `FpDiv`/`FpSqrt` algorithms, and the QEMU-style host-FPU HardFloat fast paths in `src/core/arch/riscv/fp_helpers.cpp`, `src/core/arch/aarch64/a64_fp_helpers.cpp`, `src/core/arch/aarch64/a64_simd_fp.cpp`, `src/core/arch/x86_64/x86_sse_fp_helpers.cpp`, and `src/core/arch/x86_64/x86_x87_helpers.cpp`.

For architecture-specific instruction coverage and CSR/`FPCR`/`MXCSR` trapping rules, see [docs/riscv.md](riscv.md), [docs/aarch64.md](aarch64.md), and [docs/x86_64.md](x86_64.md).

---

## 1. Architecture & Layering

```mermaid
flowchart TD
    RV["src/core/arch/riscv/fp_helpers.cpp<br/>RV64FD HardFloat fast path +<br/>NaN-boxing + fcsr.fflags adapter"]
    A64["src/core/arch/aarch64/a64_fp_helpers.cpp<br/>ARMv8 HardFloat fast path +<br/>FPCR/FPSR + Min/Max/Recp/CRC32 adapter"]
    SIMD["src/core/arch/aarch64/a64_simd_fp.cpp<br/>128-bit ASIMD / NEON FP lanes"]
    X86SSE["src/core/arch/x86_64/x86_sse_fp_helpers.cpp<br/>x86_64 SSE/SSE2/SSE4.1 FP + MXCSR + CRC32"]
    X86X87["src/core/arch/x86_64/x86_x87_helpers.cpp<br/>80-bit x87 architectural core (Float80)"]
    CORE["src/core/cpu/softfp.{hpp,cpp}<br/>Zero-dependency Layer 0 pure-C++20 IEEE 754-2008 SoftFP<br/>(f16 / f32 / f64 / Float80, U128 FMA, O(1) Div/Sqrt, Int/Fixed-Point)"]

    SIMD --> A64
    RV --> CORE
    A64 --> CORE
    X86SSE --> CORE
    X86X87 --> CORE
```

### Design Invariants

- **Zero external SoftFloat dependency:** `prism_core` has no dependency on `berkeley-softfloat-riscv`, custom vcpkg overlay ports, compiler `__int128` extensions (portable C++20 `U128` keeps `-Wpedantic` clean on both AppleClang and Linux GCC 15), or host `<cfenv>` (`fesetround` / `fetestexcept`).
- **Zero `thread_local` mutable state:** Every `prism::softfp` operation returns its raised exception mask exclusively through an explicit stack-local `uint32_t& flags` out-parameter. All FP paths are structurally re-entrant and TSan-clean.
- **Strict Layer 0 DAG containment:** `src/core/cpu/softfp.{hpp,cpp}` sits in `core/cpu/` (`cpu -> {""}`), below `core/arch/riscv/`, `core/arch/aarch64/`, and `core/arch/x86_64/` (`arch -> {"", "cpu", "mmu"}`), preserving zero cross-arch coupling under `scripts/check_include_dag.py`.

---

## 2. Policy Parameterization & Flag Mapping (`src/core/cpu/softfp.hpp`)

All behavioral differences between RISC-V RV64FD (Unprivileged Spec §§11–12) and ARMv8-A FP are captured declaratively in `prism::softfp::Policy`:

| `softfp::Policy` Field | RISC-V (`riscv64`) | ARMv8-A (`aarch64`) |
|---|---|---|
| `round_mode` (`RoundMode`) | `rm` (`0..4`), or `fcsr.frm` when `rm == 7` | `FPCR.RMode` (`RN`/`RP`/`RM`/`RZ`), or `TIE_AWAY` (`FRINTA`/`FCVTA*`) |
| `tininess` (`TininessMode`) | `AFTER_ROUNDING` (Spec §11.2) | `BEFORE_ROUNDING` |
| `nan_to_int` (`NanToIntPolicy`) | `RETURN_MAX_POS` (Spec §11.7; NaN → max positive int, `NV` only) | `RETURN_ZERO` (`FCVT*` returns `0` on NaN) |
| `default_nan` (`bool`) | Always `true` (canonical `0x7FC0'0000` / `0x7FF8'0000'0000'0000`) | `FPCR.DN` (`0` = ARMv8 first-sNaN-else-first-qNaN propagation; `1` = canonical) |
| `flush_to_zero` (`bool`) | Always `false` | `FPCR.FZ` (flushes subnormal inputs with `IDC` and subnormal outputs with `UFC`; `f16` unaffected) |

### Exception Flag Mapping

`softfp::flag::*` aligns bits `[4:0]` 1-to-1 with RISC-V `fcsr.fflags[4:0]` (enforced by `static_assert` in `fp_helpers.cpp`), while `a64_fp_helpers.cpp` maps each bit into ARMv8 `FPSR`:

| `softfp::flag` Constant | Bit | RISC-V `fcsr.fflags` | ARMv8 `FPSR` |
|---|---:|---|---|
| `kInexact` | `0` | `NX` (bit 0) | `IXC` (bit 4) |
| `kUnderflow` | `1` | `UF` (bit 1) | `UFC` (bit 3) |
| `kOverflow` | `2` | `OF` (bit 2) | `OFC` (bit 2) |
| `kDivideByZero` | `3` | `DZ` (bit 3) | `DZC` (bit 1) |
| `kInvalid` | `4` | `NV` (bit 4) | `IOC` (bit 0) |
| `kInputDenormal` | `5` | *(unused)* | `IDC` (bit 7) |

### Exported Operations

- **Classification & NaN propagation (inline in header):** `FormatTraits<uint32_t|uint64_t>`, `IsNan`, `IsSnan`, `IsInf`, `IsZero`, `IsSubnormal`, `LessWithSignedZero` (exact `-0.0 < +0.0`), `ProcessNan1/2/3`, `FlushInputIfFz`.
- **Single (`f32`) & double (`f64`) arithmetic:** `Add`, `Sub`, `Mul`, `Mulx` (ARMv8 `0 * Inf = ±2.0`), `Div`, `Sqrt`, `Fma`, `RoundToInt`.
- **Precision conversions:** `F32ToF64`, `F64ToF32`, `F16ToF32`, `F32ToF16`, `F16ToF64`, `F64ToF16`.
- **Integer & fixed-point conversions:** `IntToF32`, `IntToF64`, `F32ToInt`, `F64ToInt` supporting `is_signed`, `is_64bit`, arbitrary fixed-point `fbits`, explicit `RoundMode`, and `Policy::nan_to_int`.

---

## 3. Core Algorithms (`src/core/cpu/softfp.cpp`)

### 3.1 Portable 128-Bit Arithmetic (`U128`) & Single-Rounding FMA

- `U128 { uint64_t hi, lo; }` implements exact 64×64 → 128-bit multiplication (`Mul64To128` via 32-bit partial products), 128-bit addition/subtraction/comparison, and sticky-jamming right shifts (`Shr128Jam`).
- `FpFma<Bits>(a, b, c)` computes the exact full-width product `a * b` in `U128`, aligns `c` against the product exponent without intermediate rounding, cancels/accumulates in 128-bit precision (handling exact cancellation to `+0.0` in `RNE` vs `-0.0` in `RDN`), and hands the normalized significand + sticky bit to `RoundPackFp` for a single IEEE 754-2008 rounding step.
- Handles the subtle `0 * Inf + qNaN` corner case explicitly: raises `flag::kInvalid` and produces the policy-selected NaN (canonical qNaN on RISC-V per Spec §11.6; ARMv8 NaN propagation when `FPCR.DN == 0`).

### 3.2 Exact `AFTER_ROUNDING` vs. `BEFORE_ROUNDING` Tininess (IEEE 754-2008 §7.5)

Inside `RoundPackFp<Bits>(sign, exp, sig, rm, policy, flags)` (and symmetrically in `RoundPackF16`):

1. Normalize `sig` so its MSB sits at `kLeadBit = kFracBits + 3` (`bit 2 = guard`, `bit 1 = round`, `bit 0 = sticky`) and compute `biased_exp = exp + kExpBias`.
2. When `biased_exp <= 0`:
   - If `policy.flush_to_zero`: raise `kUnderflow` and return signed zero.
   - Determine `tiny`:
     - Under `BEFORE_ROUNDING` or whenever `biased_exp < 0` (exact magnitude `< 0.5 * min_normal`): `tiny = true`.
     - Under `AFTER_ROUNDING` with `biased_exp == 0`: test unbounded-exponent rounding at full `kFracBits + 1` precision *before* applying the subnormal right-shift:
       ```cpp
       const uint64_t unbounded_mant = sig >> 3;
       const uint64_t unbounded_rb = sig & 7ULL;
       const bool unbounded_inc = ShouldIncrement(sign, unbounded_mant, unbounded_rb, rm);
       tiny = (unbounded_mant + (unbounded_inc ? 1ULL : 0ULL)) < (uint64_t{2} << T::kFracBits);
       ```
   - Apply the subnormal shift `sig = Shr64Jam(sig, 1 - biased_exp)` and set `biased_exp = 0`.
3. Round `mant = sig >> 3` using `round_bits = sig & 7ULL` and `ShouldIncrement`, propagate any carry into `biased_exp`, check overflow (`biased_exp >= kExpMax`), and raise `kInexact` (plus `kUnderflow` iff `tiny`) whenever `round_bits != 0`.

**Boundary witnesses verified by `FpHelpersTest.AfterRoundingVsBeforeRoundingTininess`:**

- $|x| = (2^p - 0.5) \cdot 2^{e_{\min} - p}$ under `RNE` → rounds to `min_normal` with **`NX` only** under `AFTER_ROUNDING` (RISC-V), and **`UF | NX`** under `BEFORE_ROUNDING` (ARMv8).
- $|x| = (2^p - 0.75) \cdot 2^{e_{\min} - p}$ under `RNE` → rounds to `min_normal` with **`UF | NX`** under **both** `AFTER_ROUNDING` and `BEFORE_ROUNDING`.

### 3.3 O(1) Bit-Exact `FpDiv` and `FpSqrt`

Both cold-path division and square root run in O(1) time without lookup tables or host FPU rounding-mode dependencies:

- **`FpDiv<uint32_t>` (`f32`):** Since `ma` has 24 bits and `kShift = 25`, `num = ma << 25 < 2^50` fits cleanly in `uint64_t`. A single native 64-bit `UDIV` yields the exact 26-bit quotient `q = num / mb` and remainder `rem = num % mb`, setting bit 0 sticky iff `rem != 0`.
- **`FpDiv<uint64_t>` (`f64`):** Pure-integer two-step reciprocal division on normalized 53-bit `ma`, `mb ∈ [2^52, 2^53)`:
  1. Compute a guaranteed lower-bound 31-bit reciprocal `d32 = (mb >> 21) + 1`, `r0 = (1ULL << 62) / d32` (`r0 <= 2^62 / (mb / 2^21)`).
  2. Split the 107-bit dividend `num = ma << 54` into two 27-bit quotient chunks (`q_hi` from `Mul64To128(ma, r0)` + exact `U128` remainder `r1`; `q_lo` from `Mul64To128(r1, r0)` + exact `U128` remainder `r2`).
  3. Because `r0` is a tight lower bound, at most ~2 constant-time `r2 >= mb` adjustments leave exact `0 <= r2 < mb` and exact 55-bit quotient `q`, with sticky bit `r2 != 0`.
- **`FpSqrt<Bits>` (`f32` and `f64`):**
  1. Form the exact integer radicand `rad` (`U128` for `f64`, `uint64_t` for `f32`) scaled so the exact integer square root `root = floor(sqrt(rad))` sits directly at `kFracBits + 2` bits.
  2. Obtain a 53-bit seed from host `std::sqrt(double)` (used strictly as a fast initial guess) and refine with one integer Newton step `root = (root + rad / root) >> 1`.
  3. Enforce the exact integer square-root invariant via `U128` squaring (`Mul64To128(root, root)`): decrement while `root^2 > rad`, increment while `(root + 1)^2 <= rad`.
  4. The final result satisfies $\text{root}^2 \le \text{rad} < (\text{root} + 1)^2$ with exact sticky remainder $\text{rad} - \text{root}^2 \ne 0$, guaranteeing 100% bit-exactness regardless of the host FPU's rounding mode.

---

## 4. QEMU-Style HardFloat Fast Paths & Underflow Guard

Both architecture adapters wrap `prism::softfp` with a fast path that executes common finite/normal operations directly on the host FPU while preserving bit-exact IEEE-754 and architectural flag semantics:

| Property | RISC-V (`src/core/arch/riscv/fp_helpers.cpp`) | ARMv8 (`src/core/arch/aarch64/a64_fp_helpers.cpp`) |
|---|---|---|
| **Eligibility predicate** | `eff_rm == 0 (RNE) && (cpu->fcsr & kFlagNx) != 0` | `st.RoundMode() == TIE_EVEN && !st.FlushToZero() && (st.fpsr & kFpsrIxc) != 0` |
| **Covered ops (`f32` & `f64`)** | `ADD`, `SUB`, `MUL`, `DIV`, `SQRT`, `MADD`/`MSUB`/`NMADD`/`NMSUB` | `Add`, `Sub`, `Mul`, `Mulx`, `Div`, `Sqrt`, `Fma` |
| **Input preconditions** | Unboxed `.S` rejected; `ADD`/`SUB`/`FMA`: finite; `MUL`/`DIV`: normal; `SQRT`: positive normal | `Add`/`Sub`: finite; `Mul`/`Mulx`/`Div`/`Fma`: normal (or finite `c` in `Fma`); `Sqrt`: positive normal |
| **Output guard** | `ADD`/`SUB`: `IsNormal(res) \|\| IsZero(res)` (with exact `a + (-a) == +0.0` in `RNE`); `MUL`/`DIV`/`FMA`: **`IsStrictlyAboveMinNormal(res)`**; `SQRT`: `IsNormal(res)` | Identical `IsStrictlyAboveMinNormal(res)` guard on `Mul`/`Mulx`/`Div`/`Fma`, `IsNormalBits \|\| res == 0` on `Add`/`Sub`, `IsNormalBits` on `Sqrt` |
| **Fallback** | `[[gnu::noinline]]` tail-call to `prism::softfp::*` | `[[gnu::noinline]]` fallback to `prism::softfp::*` |

### Why `IsStrictlyAboveMinNormal(res)` Is Essential

A naive `IsNormal(res)` check on `MUL`/`DIV`/`FMA` is **unsound** under IEEE 754-2008 §7.5: two completely normal inputs can produce an exact mathematical value strictly below `min_normal` that rounds **up** to `±min_normal` (`0x0080'0000` for `f32`, `0x0010'0000'0000'0000` for `f64`) while still requiring the Underflow (`UF`/`UFC`) flag:

- **ARMv8 (`BEFORE_ROUNDING`) witness:** `0x001F'FFFF'FFFF'FFFE * 0x3FE0'0000'0000'0001` = $2^{-1022}(1 - 2^{-104})$ → rounds to `min_normal`, must raise `UFC | IXC`.
- **RISC-V (`AFTER_ROUNDING`) witness:** `0x2000'0000'0280'0000 * 0x1FFF'FFFF'FB00'0000` = $2^{-1022}(1 - 1.5625 \cdot 2^{-54})$ → rounds to `min_normal` in `f64`, yet rounds below `min_normal` in unbounded 53-bit `RNE`, so it must raise `UF | NX` even on RISC-V.

Restricting the fast-path output check to `abs_bits > kMinNormal && abs_bits < kExpMask` (`IsStrictlyAboveMinNormal`) guarantees that any exact-boundary result landing on `±min_normal` falls back to `prism::softfp` and computes the exact architectural underflow flag. (For `ADD`/`SUB`, Sterbenz-style exact subnormal results can never be inexact, so `|res| >= min_normal` or `res == 0` is already exact; for `SQRT`, the square root of any normal `a >= 2^{e_{\min}}` is $\ge 2^{e_{\min}/2} \gg 2^{e_{\min}}$, so underflow is mathematically impossible.)

---

## 5. Microbenchmark Reference & Test Coverage

### Apple Silicon (`-O2`, 5M iterations)

| Operation / Path | Latency (ns/op) | Notes |
|---|---:|---|
| `A64F64{Add,Mul,Div,Sqrt}` (`IXC=1` HardFloat) | `1.26–1.32` | Native host FPU fast path (`~4.2×–45×` vs. pre-opt SoftFP) |
| `A64F64Fma` (`IXC=1` HardFloat) | `1.51` | Native `std::fma` fast path (`~6.4×` vs. cold SoftFP) |
| `RV64 HelperFpArith` / `HelperFpFma` (`NX=1` HardFloat) | `1.87–2.40` | Includes packed `uint64_t` C-ABI argument decode + `FS` check |
| `softfp::F64Add` / `F64Mul` / `F64Fma` (cold) | `5.22` / `6.54` / `9.37` | Portable C++20 `U128` cold path |
| `softfp::F64Div` / `F64Sqrt` (cold, O(1)) | `9.93` / `11.70` | `5.66×` and `4.87×` faster than 55-iteration loops (`56.2` / `57.0 ns/op`) |
| `softfp::F64ToInt` / `IntToF64` | `3.97` / `3.03` | Exact saturation, rounding, and fixed-point `fbits` |

### Unit & Differential Verification

- **`tests/unit/test_fp_helpers.cpp`:** Covers RV64FD NaN-boxing, `FMIN`/`FMAX` signed-zero/NaN rules, `FEQ`/`FLT`/`FLE` signaling, `AFTER_ROUNDING` vs. `BEFORE_ROUNDING` tininess across `FCVT.S.D`, `FMADD.D`, and normal-input `FMUL.D` (`fcsr = NX`), `0 * Inf + qNaN` FMA & cancellation, `FCVT` boundaries (`MAX_POS`, `-0.x → 0`, `Sext32`, `RMM`), plus 1,000-case randomized host-FPU differential tests for `F32`/`F64` arithmetic, `Div`, `Sqrt`, and `Fma`.
- **`tests/unit/test_a64_core.cpp`:** Covers `A64FpState` (`FPCR.RMode`, `FPCR.DN`, `FPCR.FZ` + `IDC`/`UFC`, `f16` conversions, fixed-point `fbits`, `FRINT*`, `FCMP`/`FCMPE`, `FRECPE`/`FRSQRTE`), plus `HardFloatFastPathMatchesSoftFpAndPreservesMinNormalUnderflow` verifying `IXC=1` vs. `IXC=0` bit-exact parity, the `res == min_normal` ARMv8 underflow witness, and `OFC`/`DZC`/`IOC`/`FZ` fallbacks.
