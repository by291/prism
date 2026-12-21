#pragma once

// =============================================================================
// core/arch/aarch64/a64_defs.hpp — ARMv8-A (AArch64) Architectural Constants
// =============================================================================
//
// Defines the foundational AArch64 EL1/EL0 architectural bitfields, condition
// codes, exception classes (`ESR_EL1.EC`), fault status codes (`DFSC`/`IFSC`),
// system-register encoding keys, and Translation Block specialization flags:
//   - `a64_slot::*` & `A64*` inline accessors: AArch64 slot assignments into
//     the arch-neutral `CpuState::arch_u64` hot register bank.
//   - `a64::kPstate*`: PSTATE bitmasks (`NZCV`, `PAN`, `DAIF`, `EL`, `SPSEL`).
//   - `A64Cond` & `EvalA64Cond`: 4-bit A64 condition codes (`EQ`..`NV`).
//   - `A64Ec` & `A64Fsc`: exact ARMv8-A `ESR_EL1` syndrome encodings.
//   - `a64_sysreg::k*`: canonical 15-bit `(op0, op1, CRn, CRm, op2)` keys.
//   - `a64_sysreg_change::*`: pure architectural side-effect flags emitted by
//     `A64SysRegBank::Write` and consumed by `A64RuntimeEnv` / `A64Mmu`.
//   - `A64TbSpecFlags`: packed 32-bit `TbKey::flags` specialization word
//     (deliberately excluding `PSTATE.PAN`, which is handled in O(1) by the
//     4-bank `SoftTlb`).
// =============================================================================

#include <cstdint>

#include "core/cpu/cpu_state.hpp"

namespace prism {

// -----------------------------------------------------------------------------
// AArch64 hot-slot mapping into `CpuState::arch_u64[kNumArchHotU64]`
// -----------------------------------------------------------------------------

namespace a64_slot {

inline constexpr uint8_t kPstate = 0;    // Cold PSTATE bits: DAIF[9:6], EL[3:2], SPSEL[0], PAN[22]
inline constexpr uint8_t kTpidrEl0 = 1;  // `TPIDR_EL0` (user TLS base)
inline constexpr uint8_t kTpidrEl1 = 2;  // `TPIDR_EL1` (Linux per-CPU offset)
inline constexpr uint8_t kTpidrroEl0 = 3;  // `TPIDRRO_EL0` (EL0 read-only TLS)
inline constexpr uint8_t kSpEl0 = 4;       // Shadow `SP_EL0` (Linux `current` task pointer in EL1)
inline constexpr uint8_t kNzcv = 5U;       // Hot condition flags (`NZCV` bits `[31:28]`)
inline constexpr uint8_t kFpcr = 6U;       // Floating-point control register (zero-extended u32)
inline constexpr uint8_t kFpsr = 7U;       // Floating-point status register (zero-extended u32)

static_assert(kPstate < kNumArchHotU64 && kTpidrEl0 < kNumArchHotU64 &&
                  kTpidrEl1 < kNumArchHotU64 && kTpidrroEl0 < kNumArchHotU64 &&
                  kSpEl0 < kNumArchHotU64 && kNzcv < kNumArchHotU64 && kFpcr < kNumArchHotU64 &&
                  kFpsr < kNumArchHotU64,
              "AArch64 hot slots must fit within CpuState::arch_u64");

}  // namespace a64_slot

// Typed inline accessors for AArch64 registers stored in `CpuState::arch_u64`.
inline constexpr uint64_t& A64Pstate(CpuState& cpu) noexcept {
  return cpu.arch_u64[a64_slot::kPstate];
}
inline constexpr const uint64_t& A64Pstate(const CpuState& cpu) noexcept {
  return cpu.arch_u64[a64_slot::kPstate];
}
inline constexpr uint64_t& A64TpidrEl0(CpuState& cpu) noexcept {
  return cpu.arch_u64[a64_slot::kTpidrEl0];
}
inline constexpr const uint64_t& A64TpidrEl0(const CpuState& cpu) noexcept {
  return cpu.arch_u64[a64_slot::kTpidrEl0];
}
inline constexpr uint64_t& A64TpidrEl1(CpuState& cpu) noexcept {
  return cpu.arch_u64[a64_slot::kTpidrEl1];
}
inline constexpr const uint64_t& A64TpidrEl1(const CpuState& cpu) noexcept {
  return cpu.arch_u64[a64_slot::kTpidrEl1];
}
inline constexpr uint64_t& A64TpidrroEl0(CpuState& cpu) noexcept {
  return cpu.arch_u64[a64_slot::kTpidrroEl0];
}
inline constexpr const uint64_t& A64TpidrroEl0(const CpuState& cpu) noexcept {
  return cpu.arch_u64[a64_slot::kTpidrroEl0];
}
inline constexpr uint64_t& A64SpEl0(CpuState& cpu) noexcept {
  return cpu.arch_u64[a64_slot::kSpEl0];
}
inline constexpr const uint64_t& A64SpEl0(const CpuState& cpu) noexcept {
  return cpu.arch_u64[a64_slot::kSpEl0];
}
inline constexpr uint64_t& A64Nzcv(CpuState& cpu) noexcept {
  return cpu.arch_u64[a64_slot::kNzcv];
}
inline constexpr const uint64_t& A64Nzcv(const CpuState& cpu) noexcept {
  return cpu.arch_u64[a64_slot::kNzcv];
}
inline constexpr uint32_t A64Fpcr(const CpuState& cpu) noexcept {
  return static_cast<uint32_t>(cpu.arch_u64[a64_slot::kFpcr]);
}
inline constexpr void SetA64Fpcr(CpuState& cpu, uint32_t val) noexcept {
  cpu.arch_u64[a64_slot::kFpcr] = static_cast<uint64_t>(val);
}
inline constexpr uint32_t A64Fpsr(const CpuState& cpu) noexcept {
  return static_cast<uint32_t>(cpu.arch_u64[a64_slot::kFpsr]);
}
inline constexpr void SetA64Fpsr(CpuState& cpu, uint32_t val) noexcept {
  cpu.arch_u64[a64_slot::kFpsr] = static_cast<uint64_t>(val);
}

namespace a64 {

// -----------------------------------------------------------------------------
// PSTATE / SPSR_EL1 bit layout (ARMv8-A ARM §C5.2.18)
// -----------------------------------------------------------------------------

inline constexpr uint64_t kPstateN = uint64_t{1} << 31;  // Negative condition flag.
inline constexpr uint64_t kPstateZ = uint64_t{1} << 30;  // Zero condition flag.
inline constexpr uint64_t kPstateC = uint64_t{1} << 29;  // Carry (unsigned >=) flag.
inline constexpr uint64_t kPstateV = uint64_t{1} << 28;  // Signed overflow flag.
inline constexpr uint64_t kPstateNzcvMask = kPstateN | kPstateZ | kPstateC | kPstateV;

inline constexpr uint64_t kPstatePan = uint64_t{1} << 22;  // Privileged Access Never (`FEAT_PAN`).
inline constexpr uint64_t kPstateIl = uint64_t{1} << 20;   // Illegal Execution state.
inline constexpr uint64_t kPstateSs = uint64_t{1} << 21;   // Software Step.

inline constexpr uint64_t kPstateD = uint64_t{1} << 9;     // Debug exception mask.
inline constexpr uint64_t kPstateA = uint64_t{1} << 8;     // SError interrupt mask.
inline constexpr uint64_t kPstateI = uint64_t{1} << 7;     // IRQ interrupt mask.
inline constexpr uint64_t kPstateF = uint64_t{1} << 6;     // FIQ interrupt mask.
inline constexpr uint64_t kPstateDaifMask = kPstateD | kPstateA | kPstateI | kPstateF;

inline constexpr uint64_t kPstateAArch32 = uint64_t{1} << 4;  // M[4]: 0 = AArch64, 1 = AArch32.
inline constexpr uint64_t kPstateElMask = uint64_t{3} << 2;   // M[3:2]: Exception Level.
inline constexpr uint64_t kPstateEl0 = uint64_t{0} << 2;      // EL0t.
inline constexpr uint64_t kPstateEl1 = uint64_t{1} << 2;      // EL1t / EL1h.
inline constexpr uint64_t kPstateSpSel = uint64_t{1} << 0;    // M[0]: 0 = SP_EL0, 1 = SP_ELx.

// Helper accessors for extracting current EL (`0` or `1`) and SPSEL from `pstate`.
constexpr uint8_t CurrentEl(uint64_t pstate) noexcept {
  return static_cast<uint8_t>((pstate & kPstateElMask) >> 2);
}

constexpr bool UsesSpElx(uint64_t pstate) noexcept {
  return (CurrentEl(pstate) > 0U) && ((pstate & kPstateSpSel) != 0ULL);
}

// -----------------------------------------------------------------------------
// SCTLR_EL1 bit layout (ARMv8-A ARM §D13.2.118)
// -----------------------------------------------------------------------------

inline constexpr uint64_t kSctlrM = uint64_t{1} << 0;      // Stage-1 MMU enable.
inline constexpr uint64_t kSctlrA = uint64_t{1} << 1;      // Strict alignment check enable.
inline constexpr uint64_t kSctlrC = uint64_t{1} << 2;      // Data cacheability enable.
inline constexpr uint64_t kSctlrSa = uint64_t{1} << 3;     // EL1 SP alignment check enable.
inline constexpr uint64_t kSctlrSa0 = uint64_t{1} << 4;    // EL0 SP alignment check enable.
inline constexpr uint64_t kSctlrI = uint64_t{1} << 12;     // Instruction cacheability enable.
inline constexpr uint64_t kSctlrDze = uint64_t{1} << 14;   // Allow EL0 `DC ZVA`.
inline constexpr uint64_t kSctlrUct = uint64_t{1} << 15;   // Allow EL0 `CTR_EL0`.
inline constexpr uint64_t kSctlrWxn = uint64_t{1} << 19;   // Write permission implies XN.
inline constexpr uint64_t kSctlrSpan = uint64_t{1} << 23;  // Set PAN=1 on EL1 entry when 0.
inline constexpr uint64_t kSctlrE0e = uint64_t{1} << 24;   // EL0 big-endian data (0 = LE).
inline constexpr uint64_t kSctlrEe = uint64_t{1} << 25;    // EL1 big-endian data/TTW (0 = LE).
inline constexpr uint64_t kSctlrUci = uint64_t{1} << 26;   // Allow EL0 cache maintenance.

// Standard ARMv8.1-A RES1 reset value for `SCTLR_EL1` (bits 29,28,23,22,20,11 = 1).
// Note bit 23 (`SPAN`) resets to `1` per ARMv8.1 so `PSTATE.PAN` is preserved
// on exception entry until Linux explicitly clears `SPAN = 0`.
inline constexpr uint64_t kSctlrEl1Res1 = (uint64_t{1} << 29) | (uint64_t{1} << 28) |
                                          (uint64_t{1} << 22) | (uint64_t{1} << 20) |
                                          (uint64_t{1} << 11);
inline constexpr uint64_t kSctlrEl1Reset = kSctlrEl1Res1 | kSctlrSpan;

// -----------------------------------------------------------------------------
// CPACR_EL1 bit layout (ARMv8-A ARM §D13.2.29)
// -----------------------------------------------------------------------------

inline constexpr uint64_t kCpacrFpenShift = 20U;
inline constexpr uint64_t kCpacrFpenMask = uint64_t{3} << kCpacrFpenShift;

// Returns `true` when FP/ASIMD instructions are enabled at `el` (`0` or `1`)
// under `cpacr_el1`: `FPEN == 0b11` enables EL1+EL0, `0b01` enables EL1 only,
// and `0b00`/`0b10` trap at both EL1 and EL0.
constexpr bool IsFpAsimdEnabled(uint64_t cpacr_el1, uint8_t el) noexcept {
  const uint64_t fpen = (cpacr_el1 & kCpacrFpenMask) >> kCpacrFpenShift;
  if (el == 0U) {
    return fpen == 3ULL;
  }
  return (fpen == 1ULL) || (fpen == 3ULL);
}

// -----------------------------------------------------------------------------
// TCR_EL1 bit layout (ARMv8-A ARM §D13.2.131)
// -----------------------------------------------------------------------------

inline constexpr uint64_t kTcrT0szMask = 0x3FULL;
inline constexpr uint64_t kTcrEpd0 = uint64_t{1} << 7;
inline constexpr uint64_t kTcrTg0Shift = 14U;
inline constexpr uint64_t kTcrTg0Mask = uint64_t{3} << kTcrTg0Shift;
inline constexpr uint64_t kTcrT1szShift = 16U;
inline constexpr uint64_t kTcrT1szMask = 0x3FULL << kTcrT1szShift;
inline constexpr uint64_t kTcrA1 = uint64_t{1} << 22;
inline constexpr uint64_t kTcrEpd1 = uint64_t{1} << 23;
inline constexpr uint64_t kTcrTg1Shift = 30U;
inline constexpr uint64_t kTcrTg1Mask = uint64_t{3} << kTcrTg1Shift;
inline constexpr uint64_t kTcrIpsShift = 32U;
inline constexpr uint64_t kTcrIpsMask = uint64_t{7} << kTcrIpsShift;
inline constexpr uint64_t kTcrAs = uint64_t{1} << 36;
inline constexpr uint64_t kTcrTbi0 = uint64_t{1} << 37;
inline constexpr uint64_t kTcrTbi1 = uint64_t{1} << 38;
inline constexpr uint64_t kTcrTbid0 = uint64_t{1} << 51;
inline constexpr uint64_t kTcrTbid1 = uint64_t{1} << 52;

// Sign-extends bit 55 across `[63:56]` when Top Byte Ignore applies to `va`.
constexpr uint64_t StripTbiTag(uint64_t va) noexcept {
  const bool bit55 = ((va >> 55) & 1ULL) != 0ULL;
  return bit55 ? (va | 0xFF00'0000'0000'0000ULL) : (va & 0x00FF'FFFF'FFFF'FFFFULL);
}

// Canonicalizes an instruction fetch or branch target PC when TBI applies
// (`TBIx == 1 && TBIDx == 0` for the half selected by bit 55).
constexpr uint64_t CanonicalizeA64Pc(uint64_t pc, uint64_t tcr_el1) noexcept {
  const bool high = ((pc >> 55) & 1ULL) != 0ULL;
  const bool strip = high ? (((tcr_el1 & kTcrTbi1) != 0ULL) && ((tcr_el1 & kTcrTbid1) == 0ULL))
                          : (((tcr_el1 & kTcrTbi0) != 0ULL) && ((tcr_el1 & kTcrTbid0) == 0ULL));
  return strip ? StripTbiTag(pc) : pc;
}

// Canonicalizes a data virtual address when Top Byte Ignore applies
// (`TBIx == 1` for the half selected by bit 55).
constexpr uint64_t CanonicalizeDataVa(uint64_t va, uint64_t tcr_el1) noexcept {
  const bool high = ((va >> 55) & 1ULL) != 0ULL;
  const bool strip = high ? ((tcr_el1 & kTcrTbi1) != 0ULL) : ((tcr_el1 & kTcrTbi0) != 0ULL);
  return strip ? StripTbiTag(va) : va;
}

// -----------------------------------------------------------------------------
// FPCR / FPSR bit layout (ARMv8-A ARM §C5.2.7–C5.2.8)
// -----------------------------------------------------------------------------

inline constexpr uint32_t kFpcrDn = uint32_t{1} << 25;  // Default NaN mode.
inline constexpr uint32_t kFpcrFz = uint32_t{1} << 24;  // Flush-to-zero mode.
inline constexpr uint32_t kFpcrRmodeShift = 22U;
inline constexpr uint32_t kFpcrRmodeMask = uint32_t{3} << kFpcrRmodeShift;

inline constexpr uint32_t kFpsrIoc = uint32_t{1} << 0;  // Invalid Operation.
inline constexpr uint32_t kFpsrDzc = uint32_t{1} << 1;  // Divide by Zero.
inline constexpr uint32_t kFpsrOfc = uint32_t{1} << 2;  // Overflow.
inline constexpr uint32_t kFpsrUfc = uint32_t{1} << 3;  // Underflow.
inline constexpr uint32_t kFpsrIxc = uint32_t{1} << 4;  // Inexact.
inline constexpr uint32_t kFpsrIdc = uint32_t{1} << 7;  // Input Denormal.
inline constexpr uint32_t kFpsrQc = uint32_t{1} << 27;  // Cumulative saturation (ASIMD).

// -----------------------------------------------------------------------------
// Generic Timer `CNT*_CTL_EL0` & `CNTKCTL_EL1` bits
// -----------------------------------------------------------------------------

inline constexpr uint64_t kTimerCtlEnable = uint64_t{1} << 0;
inline constexpr uint64_t kTimerCtlImask = uint64_t{1} << 1;
inline constexpr uint64_t kTimerCtlIstatus = uint64_t{1} << 2;

inline constexpr uint64_t kCntkctlEl0PctEn = uint64_t{1} << 0;
inline constexpr uint64_t kCntkctlEl0VctEn = uint64_t{1} << 1;
inline constexpr uint64_t kCntkctlEl0VtEn = uint64_t{1} << 8;
inline constexpr uint64_t kCntkctlEl0PtEn = uint64_t{1} << 9;

// -----------------------------------------------------------------------------
// Exception vector table offsets from `VBAR_EL1` (ARMv8-A ARM Table D1-7)
// -----------------------------------------------------------------------------

inline constexpr uint64_t kVecCurElSp0Sync = 0x000ULL;
inline constexpr uint64_t kVecCurElSp0Irq = 0x080ULL;
inline constexpr uint64_t kVecCurElSp0Fiq = 0x100ULL;
inline constexpr uint64_t kVecCurElSpxSync = 0x200ULL;
inline constexpr uint64_t kVecCurElSpxIrq = 0x280ULL;
inline constexpr uint64_t kVecCurElSpxFiq = 0x300ULL;
inline constexpr uint64_t kVecLowerEl64Sync = 0x400ULL;
inline constexpr uint64_t kVecLowerEl64Irq = 0x480ULL;
inline constexpr uint64_t kVecLowerEl64Fiq = 0x500ULL;

// Asynchronous interrupt codes packed in `TrapCause::code` when `is_interrupt == true`.
inline constexpr uint64_t kA64IrqCode = 0ULL;
inline constexpr uint64_t kA64FiqCode = 1ULL;

}  // namespace a64

// -----------------------------------------------------------------------------
// 4-bit A64 condition codes (`B.cond`, `CSEL`, `CCMP`, `FCSEL`)
// -----------------------------------------------------------------------------

enum class A64Cond : uint8_t {
  EQ = 0x0,  // Z == 1
  NE = 0x1,  // Z == 0
  CS = 0x2,  // C == 1 (HS)
  CC = 0x3,  // C == 0 (LO)
  MI = 0x4,  // N == 1
  PL = 0x5,  // N == 0
  VS = 0x6,  // V == 1
  VC = 0x7,  // V == 0
  HI = 0x8,  // C == 1 && Z == 0
  LS = 0x9,  // !(C == 1 && Z == 0)
  GE = 0xA,  // N == V
  LT = 0xB,  // N != V
  GT = 0xC,  // Z == 0 && N == V
  LE = 0xD,  // !(Z == 0 && N == V)
  AL = 0xE,  // Always true
  NV = 0xF,  // Always true in A64 (ARMv8-A §C1.2.4)
};

// Evaluates an A64 4-bit condition code against packed `nzcv` bits `[31:28]`.
constexpr bool EvalA64Cond(A64Cond cond, uint64_t nzcv) noexcept {
  const bool n = (nzcv & a64::kPstateN) != 0ULL;
  const bool z = (nzcv & a64::kPstateZ) != 0ULL;
  const bool c = (nzcv & a64::kPstateC) != 0ULL;
  const bool v = (nzcv & a64::kPstateV) != 0ULL;

  switch (cond) {
    case A64Cond::EQ:
      return z;
    case A64Cond::NE:
      return !z;
    case A64Cond::CS:
      return c;
    case A64Cond::CC:
      return !c;
    case A64Cond::MI:
      return n;
    case A64Cond::PL:
      return !n;
    case A64Cond::VS:
      return v;
    case A64Cond::VC:
      return !v;
    case A64Cond::HI:
      return c && !z;
    case A64Cond::LS:
      return !c || z;
    case A64Cond::GE:
      return n == v;
    case A64Cond::LT:
      return n != v;
    case A64Cond::GT:
      return !z && (n == v);
    case A64Cond::LE:
      return z || (n != v);
    case A64Cond::AL:
    case A64Cond::NV:
      return true;
  }

  return false;
}

// -----------------------------------------------------------------------------
// `ESR_EL1.EC` Exception Class codes & `DFSC`/`IFSC` Fault Status Codes
// -----------------------------------------------------------------------------

enum class A64Ec : uint8_t {
  UNKNOWN = 0x00,
  WFI_WFE = 0x01,
  FP_ASIMD_ACCESS = 0x07,
  ILLEGAL_EXEC_STATE = 0x0E,
  SVC_A64 = 0x15,
  HVC_A64 = 0x16,
  SMC_A64 = 0x17,
  SYS_REG = 0x18,
  INSN_ABORT_LOWER = 0x20,
  INSN_ABORT_SAME = 0x21,
  PC_ALIGN = 0x22,
  DATA_ABORT_LOWER = 0x24,
  DATA_ABORT_SAME = 0x25,
  SP_ALIGN = 0x26,
  BREAKPOINT_LOWER = 0x30,
  BREAKPOINT_SAME = 0x31,
  SOFT_STEP_LOWER = 0x32,
  SOFT_STEP_SAME = 0x33,
  WATCHPOINT_LOWER = 0x34,
  WATCHPOINT_SAME = 0x35,
  BRK_A64 = 0x3C,
};

// `ESR_EL1.ISS[5:0]` Fault Status Codes for Instruction & Data Aborts.
enum class A64Fsc : uint8_t {
  ADDR_SIZE_L0 = 0x00,
  ADDR_SIZE_L1 = 0x01,
  ADDR_SIZE_L2 = 0x02,
  ADDR_SIZE_L3 = 0x03,
  TRANSLATION_L0 = 0x04,
  TRANSLATION_L1 = 0x05,
  TRANSLATION_L2 = 0x06,
  TRANSLATION_L3 = 0x07,
  ACCESS_FLAG_L1 = 0x09,
  ACCESS_FLAG_L2 = 0x0A,
  ACCESS_FLAG_L3 = 0x0B,
  PERMISSION_L1 = 0x0D,
  PERMISSION_L2 = 0x0E,
  PERMISSION_L3 = 0x0F,
  SYNC_EXTERNAL = 0x10,
  ALIGNMENT = 0x21,
};

// Packs `(ec, iss, il_32bit)` into the canonical 32-bit `ESR_EL1` encoding.
constexpr uint64_t PackA64Esr(A64Ec ec, uint32_t iss, bool il_32bit = true) noexcept {
  return (static_cast<uint64_t>(ec) << 26) | (il_32bit ? (uint64_t{1} << 25) : 0ULL) |
         static_cast<uint64_t>(iss & 0x01FF'FFFFU);
}

// Extracts the 6-bit Exception Class (`EC`) from an `ESR_EL1` value.
constexpr A64Ec UnpackA64EsrEc(uint64_t esr) noexcept {
  return static_cast<A64Ec>((esr >> 26) & 0x3FULL);
}

// `ESR_EL1.ISS` helper bits for Data Aborts.
inline constexpr uint32_t kA64DataAbortWnr = uint32_t{1} << 6;  // Write-not-Read.
inline constexpr uint32_t kA64DataAbortCm = uint32_t{1} << 8;   // Cache maintenance.

// -----------------------------------------------------------------------------
// Canonical 15-bit System Register Key (`op0[15:14] | op1[13:11] | CRn[10:7] | CRm[6:3] |
// op2[2:0]`)
// -----------------------------------------------------------------------------

constexpr uint16_t EncodeA64SysRegKey(uint8_t op0, uint8_t op1, uint8_t crn, uint8_t crm,
                                      uint8_t op2) noexcept {
  return static_cast<uint16_t>(((op0 & 3U) << 14) | ((op1 & 7U) << 11) | ((crn & 15U) << 7) |
                               ((crm & 15U) << 3) | (op2 & 7U));
}

constexpr uint8_t SysRegKeyOp0(uint16_t key) noexcept {
  return static_cast<uint8_t>((key >> 14) & 3U);
}
constexpr uint8_t SysRegKeyOp1(uint16_t key) noexcept {
  return static_cast<uint8_t>((key >> 11) & 7U);
}
constexpr uint8_t SysRegKeyCrn(uint16_t key) noexcept {
  return static_cast<uint8_t>((key >> 7) & 15U);
}
constexpr uint8_t SysRegKeyCrm(uint16_t key) noexcept {
  return static_cast<uint8_t>((key >> 3) & 15U);
}
constexpr uint8_t SysRegKeyOp2(uint16_t key) noexcept {
  return static_cast<uint8_t>(key & 7U);
}

namespace a64_sysreg {

// Identification & cache-type registers.
inline constexpr uint16_t kMidrEl1 = EncodeA64SysRegKey(3, 0, 0, 0, 0);
inline constexpr uint16_t kMpidrEl1 = EncodeA64SysRegKey(3, 0, 0, 0, 5);
inline constexpr uint16_t kRevidrEl1 = EncodeA64SysRegKey(3, 0, 0, 0, 6);
inline constexpr uint16_t kIdAa64Pfr0El1 = EncodeA64SysRegKey(3, 0, 0, 4, 0);
inline constexpr uint16_t kIdAa64Pfr1El1 = EncodeA64SysRegKey(3, 0, 0, 4, 1);
inline constexpr uint16_t kIdAa64Dfr0El1 = EncodeA64SysRegKey(3, 0, 0, 5, 0);
inline constexpr uint16_t kIdAa64Dfr1El1 = EncodeA64SysRegKey(3, 0, 0, 5, 1);
inline constexpr uint16_t kIdAa64Isar0El1 = EncodeA64SysRegKey(3, 0, 0, 6, 0);
inline constexpr uint16_t kIdAa64Isar1El1 = EncodeA64SysRegKey(3, 0, 0, 6, 1);
inline constexpr uint16_t kIdAa64Isar2El1 = EncodeA64SysRegKey(3, 0, 0, 6, 2);
inline constexpr uint16_t kIdAa64Mmfr0El1 = EncodeA64SysRegKey(3, 0, 0, 7, 0);
inline constexpr uint16_t kIdAa64Mmfr1El1 = EncodeA64SysRegKey(3, 0, 0, 7, 1);
inline constexpr uint16_t kIdAa64Mmfr2El1 = EncodeA64SysRegKey(3, 0, 0, 7, 2);
inline constexpr uint16_t kMvfr0El1 = EncodeA64SysRegKey(3, 0, 0, 3, 0);
inline constexpr uint16_t kMvfr1El1 = EncodeA64SysRegKey(3, 0, 0, 3, 1);
inline constexpr uint16_t kMvfr2El1 = EncodeA64SysRegKey(3, 0, 0, 3, 2);

inline constexpr uint16_t kCcsidrEl1 = EncodeA64SysRegKey(3, 1, 0, 0, 0);
inline constexpr uint16_t kClidrEl1 = EncodeA64SysRegKey(3, 1, 0, 0, 1);
inline constexpr uint16_t kAidrEl1 = EncodeA64SysRegKey(3, 1, 0, 0, 7);
inline constexpr uint16_t kCsselrEl1 = EncodeA64SysRegKey(3, 2, 0, 0, 0);
inline constexpr uint16_t kCtrEl0 = EncodeA64SysRegKey(3, 3, 0, 0, 1);
inline constexpr uint16_t kDczidEl0 = EncodeA64SysRegKey(3, 3, 0, 0, 7);

// System control, MMU, and memory attributes.
inline constexpr uint16_t kSctlrEl1 = EncodeA64SysRegKey(3, 0, 1, 0, 0);
inline constexpr uint16_t kActlrEl1 = EncodeA64SysRegKey(3, 0, 1, 0, 1);
inline constexpr uint16_t kCpacrEl1 = EncodeA64SysRegKey(3, 0, 1, 0, 2);
inline constexpr uint16_t kTtbr0El1 = EncodeA64SysRegKey(3, 0, 2, 0, 0);
inline constexpr uint16_t kTtbr1El1 = EncodeA64SysRegKey(3, 0, 2, 0, 1);
inline constexpr uint16_t kTcrEl1 = EncodeA64SysRegKey(3, 0, 2, 0, 2);
inline constexpr uint16_t kAfsr0El1 = EncodeA64SysRegKey(3, 0, 5, 1, 0);
inline constexpr uint16_t kAfsr1El1 = EncodeA64SysRegKey(3, 0, 5, 1, 1);
inline constexpr uint16_t kEsrEl1 = EncodeA64SysRegKey(3, 0, 5, 2, 0);
inline constexpr uint16_t kFarEl1 = EncodeA64SysRegKey(3, 0, 6, 0, 0);
inline constexpr uint16_t kParEl1 = EncodeA64SysRegKey(3, 0, 7, 4, 0);
inline constexpr uint16_t kMairEl1 = EncodeA64SysRegKey(3, 0, 10, 2, 0);
inline constexpr uint16_t kAmairEl1 = EncodeA64SysRegKey(3, 0, 10, 3, 0);
inline constexpr uint16_t kVbarEl1 = EncodeA64SysRegKey(3, 0, 12, 0, 0);
inline constexpr uint16_t kContextidrEl1 = EncodeA64SysRegKey(3, 0, 13, 0, 1);
inline constexpr uint16_t kTpidrEl1 = EncodeA64SysRegKey(3, 0, 13, 0, 4);
inline constexpr uint16_t kTpidrEl0 = EncodeA64SysRegKey(3, 3, 13, 0, 2);
inline constexpr uint16_t kTpidrroEl0 = EncodeA64SysRegKey(3, 3, 13, 0, 3);

// Special-purpose PSTATE / exception / FP control registers.
inline constexpr uint16_t kSpsrEl1 = EncodeA64SysRegKey(3, 0, 4, 0, 0);
inline constexpr uint16_t kElrEl1 = EncodeA64SysRegKey(3, 0, 4, 0, 1);
inline constexpr uint16_t kSpEl0 = EncodeA64SysRegKey(3, 0, 4, 1, 0);
inline constexpr uint16_t kSpSel = EncodeA64SysRegKey(3, 0, 4, 2, 0);
inline constexpr uint16_t kCurrentEl = EncodeA64SysRegKey(3, 0, 4, 2, 2);
inline constexpr uint16_t kPan = EncodeA64SysRegKey(3, 0, 4, 2, 3);
inline constexpr uint16_t kNzcv = EncodeA64SysRegKey(3, 3, 4, 2, 0);
inline constexpr uint16_t kDaif = EncodeA64SysRegKey(3, 3, 4, 2, 1);
inline constexpr uint16_t kFpcr = EncodeA64SysRegKey(3, 3, 4, 4, 0);
inline constexpr uint16_t kFpsr = EncodeA64SysRegKey(3, 3, 4, 4, 1);

// Debug / OS lock registers probed during Linux boot.
inline constexpr uint16_t kMdscrEl1 = EncodeA64SysRegKey(2, 0, 0, 2, 2);
inline constexpr uint16_t kOslarEl1 = EncodeA64SysRegKey(2, 0, 1, 0, 4);
inline constexpr uint16_t kOslsrEl1 = EncodeA64SysRegKey(2, 0, 1, 1, 4);
inline constexpr uint16_t kOsdlrEl1 = EncodeA64SysRegKey(2, 0, 1, 3, 4);
inline constexpr uint16_t kDbgprcrEl1 = EncodeA64SysRegKey(2, 0, 1, 4, 4);
inline constexpr uint16_t kDbgclaimsetEl1 = EncodeA64SysRegKey(2, 0, 7, 8, 6);
inline constexpr uint16_t kDbgclaimclrEl1 = EncodeA64SysRegKey(2, 0, 7, 9, 6);
inline constexpr uint16_t kDbgauthstatusEl1 = EncodeA64SysRegKey(2, 0, 7, 14, 6);

// Hardware breakpoint/watchpoint system register encoders (`idx` in `0..3`).
constexpr uint16_t DbgBvrEl1(uint8_t idx) noexcept {
  return EncodeA64SysRegKey(2, 0, 0, idx, 4);
}
constexpr uint16_t DbgBcrEl1(uint8_t idx) noexcept {
  return EncodeA64SysRegKey(2, 0, 0, idx, 5);
}
constexpr uint16_t DbgWvrEl1(uint8_t idx) noexcept {
  return EncodeA64SysRegKey(2, 0, 0, idx, 6);
}
constexpr uint16_t DbgWcrEl1(uint8_t idx) noexcept {
  return EncodeA64SysRegKey(2, 0, 0, idx, 7);
}
constexpr bool IsDebugBpWpSysReg(uint16_t key) noexcept {
  return SysRegKeyOp0(key) == 2U && SysRegKeyOp1(key) == 0U && SysRegKeyCrn(key) == 0U &&
         SysRegKeyCrm(key) < 4U && SysRegKeyOp2(key) >= 4U && SysRegKeyOp2(key) <= 7U;
}

// Performance monitor minimal stub registers (`PMCR_EL0`, etc.).
inline constexpr uint16_t kPmcrEl0 = EncodeA64SysRegKey(3, 3, 9, 12, 0);
inline constexpr uint16_t kPmcntensetEl0 = EncodeA64SysRegKey(3, 3, 9, 12, 1);
inline constexpr uint16_t kPmcntenclrEl0 = EncodeA64SysRegKey(3, 3, 9, 12, 2);
inline constexpr uint16_t kPmuserenrEl0 = EncodeA64SysRegKey(3, 3, 9, 14, 0);
inline constexpr uint16_t kPmccntrEl0 = EncodeA64SysRegKey(3, 3, 9, 13, 0);

// Generic Timer registers.
inline constexpr uint16_t kCntkctlEl1 = EncodeA64SysRegKey(3, 0, 14, 1, 0);
inline constexpr uint16_t kCntfrqEl0 = EncodeA64SysRegKey(3, 3, 14, 0, 0);
inline constexpr uint16_t kCntpctEl0 = EncodeA64SysRegKey(3, 3, 14, 0, 1);
inline constexpr uint16_t kCntvctEl0 = EncodeA64SysRegKey(3, 3, 14, 0, 2);
inline constexpr uint16_t kCntpTvalEl0 = EncodeA64SysRegKey(3, 3, 14, 2, 0);
inline constexpr uint16_t kCntpCtlEl0 = EncodeA64SysRegKey(3, 3, 14, 2, 1);
inline constexpr uint16_t kCntpCvalEl0 = EncodeA64SysRegKey(3, 3, 14, 2, 2);
inline constexpr uint16_t kCntvTvalEl0 = EncodeA64SysRegKey(3, 3, 14, 3, 0);
inline constexpr uint16_t kCntvCtlEl0 = EncodeA64SysRegKey(3, 3, 14, 3, 1);
inline constexpr uint16_t kCntvCvalEl0 = EncodeA64SysRegKey(3, 3, 14, 3, 2);

// Returns `true` for GICv3 CPU-interface system registers (`ICC_*_EL1`):
//   - `ICC_PMR_EL1` (`op0 == 3, op1 == 0, CRn == 4, CRm == 6, op2 == 0`)
//   - `ICC_*_EL1`   (`op0 == 3, op1 == 0, CRn == 12, CRm in 8..12`)
constexpr bool IsGicIccSysReg(uint16_t key) noexcept {
  if (SysRegKeyOp0(key) != 3U || SysRegKeyOp1(key) != 0U) {
    return false;
  }
  const uint8_t crn = SysRegKeyCrn(key);
  const uint8_t crm = SysRegKeyCrm(key);
  const uint8_t op2 = SysRegKeyOp2(key);
  if (crn == 4U && crm == 6U && op2 == 0U) {
    return true;  // `ICC_PMR_EL1`
  }
  return crn == 12U && crm >= 8U && crm <= 12U;
}

}  // namespace a64_sysreg

// -----------------------------------------------------------------------------
// Pure architectural side-effect flags returned by `A64SysRegBank::Write`
// -----------------------------------------------------------------------------

namespace a64_sysreg_change {

inline constexpr uint32_t kNone = 0U;
inline constexpr uint32_t kTlbFlushAll = 1U << 0;        // Flush all paged SoftTLB entries.
inline constexpr uint32_t kTlbFlushNonGlobal = 1U << 1;  // Flush non-global SoftTLB entries.
inline constexpr uint32_t kTlbBankSwitch = 1U << 2;      // Re-sync active SoftTLB bank & `tlb_ptr`.
inline constexpr uint32_t kSpecFlagsChanged =
    1U << 3;  // Clear all spec-sensitive vaddr lookups & exit slice.
inline constexpr uint32_t kTimerChanged = 1U << 4;     // Re-evaluate timer interrupt state.
inline constexpr uint32_t kIrqStateChanged = 1U << 5;  // Exit slice promptly to evaluate IRQs.
inline constexpr uint32_t kTlbFlushTtbr0 =
    1U << 6;  // Flush low-half (`TTBR0_EL1`) non-global entries only.
inline constexpr uint32_t kSpecFlagsChangedUser =
    1U << 7;  // Clear EL0 (`kPrivBankUser`) vaddr lookups only.
inline constexpr uint32_t kDebug =
    1U << 8;  // Debug sysreg write: flush ALL SoftTLB banks, vaddr cache, and exit slice.

}  // namespace a64_sysreg_change

// -----------------------------------------------------------------------------
// Translation Block specialization flags packed into `TbKey::flags`
// -----------------------------------------------------------------------------
//
// Deliberately EXCLUDES `PSTATE.PAN` (handled in O(1) by the 4-bank `SoftTlb`).
// Any sysreg write modifying a bit below sets `a64_sysreg_change::kSpecFlagsChanged`
// so `LocalVaddrCache` / `JumpCache` are flushed and `cpu.exec_budget = 0`.
struct A64TbSpecFlags {
  uint8_t el = 1U;              // Current exception level (`0` or `1`).
  bool fp_en = false;           // Effective FP/ASIMD enable from `CPACR_EL1.FPEN`.
  bool sp_align_check = false;  // Active SP 16-byte alignment check (`SA`/`SA0`).
  bool align_check = false;     // Strict data alignment check (`SCTLR_EL1.A`).
  bool dze = false;             // EL0 `DC ZVA` allowed (`SCTLR_EL1.DZE`).
  bool uci = false;             // EL0 cache maintenance allowed (`SCTLR_EL1.UCI`).
  bool uct = false;             // EL0 `CTR_EL0` allowed (`SCTLR_EL1.UCT`).
  bool tbi0_fetch = false;      // `TCR_EL1.TBI0 && !TBID0` (canonicalize low PCs).
  bool tbi1_fetch = false;      // `TCR_EL1.TBI1 && !TBID1` (canonicalize high PCs).
  bool pcrel = false;           // VA-page-independent TB encoding.
  uint8_t isa_profile = 0U;     // Board-assigned heterogeneous CPU profile (`0..255`).

  constexpr uint32_t Pack() const noexcept {
    return (static_cast<uint32_t>(el & 3U) << 0) | (fp_en ? (uint32_t{1} << 2) : 0U) |
           (sp_align_check ? (uint32_t{1} << 3) : 0U) | (align_check ? (uint32_t{1} << 4) : 0U) |
           (dze ? (uint32_t{1} << 5) : 0U) | (uci ? (uint32_t{1} << 6) : 0U) |
           (uct ? (uint32_t{1} << 7) : 0U) | (tbi0_fetch ? (uint32_t{1} << 8) : 0U) |
           (tbi1_fetch ? (uint32_t{1} << 9) : 0U) | (pcrel ? (uint32_t{1} << 10) : 0U) |
           (static_cast<uint32_t>(isa_profile) << 16);
  }

  static constexpr A64TbSpecFlags Unpack(uint32_t bits) noexcept {
    A64TbSpecFlags f{};
    f.el = static_cast<uint8_t>(bits & 3U);
    f.fp_en = ((bits >> 2) & 1U) != 0U;
    f.sp_align_check = ((bits >> 3) & 1U) != 0U;
    f.align_check = ((bits >> 4) & 1U) != 0U;
    f.dze = ((bits >> 5) & 1U) != 0U;
    f.uci = ((bits >> 6) & 1U) != 0U;
    f.uct = ((bits >> 7) & 1U) != 0U;
    f.tbi0_fetch = ((bits >> 8) & 1U) != 0U;
    f.tbi1_fetch = ((bits >> 9) & 1U) != 0U;
    f.pcrel = ((bits >> 10) & 1U) != 0U;
    f.isa_profile = static_cast<uint8_t>((bits >> 16) & 0xFFU);
    return f;
  }
};

// -----------------------------------------------------------------------------
// `SnapshotWfiWakeMask` / `HasPendingWfiIrq` WFI wake bitmask flags
// -----------------------------------------------------------------------------
//
// Opaque bit flags shared by `Aarch64Cpu` and `ArmVirtBoard` inside
// `SmpCoordinator`'s lock-free WFI poll (mirroring `kX86WfiWakeMaskable` in
// `core/arch/x86_64/x86_apic_interface.hpp`). Powered-off and non-sleeping CPUs
// publish `wake_mask == 0ULL`, while active AArch64 WFI sleepers publish
// `kA64WfiWakeIrq` (per ARMv8-A WFI, any pending IRQ/FIQ wakes WFI even when
// `PSTATE.I` is masked).
inline constexpr uint64_t kA64WfiWakeIrq = uint64_t{1} << 0;

}  // namespace prism
