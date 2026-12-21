// =============================================================================
// core/arch/aarch64/a64_trap.cpp — AArch64 EL1/EL0 Exception & `ERET` Delivery
// =============================================================================

#include "core/arch/aarch64/a64_trap.hpp"

namespace prism {
namespace {

// Returns `true` when `ec` requires writing the faulting VA into `FAR_EL1`.
constexpr bool ExceptionWritesFar(A64Ec ec) noexcept {
  switch (ec) {
    case A64Ec::INSN_ABORT_LOWER:
    case A64Ec::INSN_ABORT_SAME:
    case A64Ec::PC_ALIGN:
    case A64Ec::DATA_ABORT_LOWER:
    case A64Ec::DATA_ABORT_SAME:
    case A64Ec::WATCHPOINT_LOWER:
    case A64Ec::WATCHPOINT_SAME:
      return true;
    default:
      return false;
  }
}

}  // namespace

bool DeliverA64Exception(CpuState& cpu, A64SysRegBank& sysregs, const TrapCause& trap) noexcept {
  uint64_t& pstate = A64Pstate(cpu);
  const uint64_t old_pstate = pstate;
  const uint8_t old_el = a64::CurrentEl(old_pstate);
  const bool old_spsel = (old_pstate & a64::kPstateSpSel) != 0ULL;

  // Select the ARMv8-A vector table entry from `(old_el, old_spsel, trap kind)`.
  uint64_t vec_offset = a64::kVecCurElSpxSync;
  if (old_el == 0U) {
    if (!trap.is_interrupt) {
      vec_offset = a64::kVecLowerEl64Sync;
    } else if (trap.code == a64::kA64FiqCode) {
      vec_offset = a64::kVecLowerEl64Fiq;
    } else {
      vec_offset = a64::kVecLowerEl64Irq;
    }
  } else if (!old_spsel) {
    if (!trap.is_interrupt) {
      vec_offset = a64::kVecCurElSp0Sync;
    } else if (trap.code == a64::kA64FiqCode) {
      vec_offset = a64::kVecCurElSp0Fiq;
    } else {
      vec_offset = a64::kVecCurElSp0Irq;
    }
  } else {
    if (!trap.is_interrupt) {
      vec_offset = a64::kVecCurElSpxSync;
    } else if (trap.code == a64::kA64FiqCode) {
      vec_offset = a64::kVecCurElSpxFiq;
    } else {
      vec_offset = a64::kVecCurElSpxIrq;
    }
  }

  // Save return address and packed `SPSR_EL1` (`pstate` + hot `nzcv`).
  sysregs.SetElrEl1(cpu.pc);
  uint64_t packed_spsr =
      (old_pstate & ~a64::kPstateNzcvMask) | (A64Nzcv(cpu) & a64::kPstateNzcvMask);

  // ARMv8-A §D2.12.3: An `SVC` executed while Software Step is active and
  // enabled (`Active-not-pending`, `PSTATE.SS == 1`) completes the stepped
  // instruction by clearing `SPSR_EL1.SS = 0` so `ERET` returns in
  // `Active-pending` immediately after the syscall. Synchronous faults
  // (`Data Abort`, `Instruction Abort`, `BRK`, `UNKNOWN`) preserve
  // `SPSR_EL1.SS = 1` verbatim.
  if (!trap.is_interrupt && UnpackA64EsrEc(trap.code) == A64Ec::SVC_A64 &&
      sysregs.DebugUnit().SoftStepEnabled() &&
      sysregs.DebugUnit().DebugExceptionsEnabled(old_el, old_pstate) &&
      ((old_pstate & a64::kPstateSs) != 0ULL)) {
    packed_spsr &= ~a64::kPstateSs;
  }
  sysregs.SetSpsrEl1(packed_spsr);

  // Per ARMv8-A §D1.10.2, `ESR_EL1` and `FAR_EL1` are updated ONLY for
  // synchronous exceptions — asynchronous IRQs/FIQs leave them untouched.
  if (!trap.is_interrupt) {
    sysregs.SetEsrEl1(trap.code);
    if (ExceptionWritesFar(UnpackA64EsrEc(trap.code))) {
      sysregs.SetFarEl1(trap.tval);
    }
  }

  // Swap `SP_EL0` / `SP_EL1` into `cpu.gpr[31]` for EL1h entry.
  sysregs.SwapSpForTransition(cpu, old_el, old_spsel, /*new_el=*/1U, /*new_spsel=*/true);

  // Per ARMv8.1 §D13.2.118 (`SCTLR_EL1.SPAN`):
  //   - `SPAN == 1` preserves the previous `PSTATE.PAN` bit unchanged.
  //   - `SPAN == 0` forces `PSTATE.PAN = 1` on EL1 entry.
  const uint64_t new_pan =
      sysregs.SctlrEl1Span() ? (old_pstate & a64::kPstatePan) : a64::kPstatePan;
  pstate = a64::kPstateEl1 | a64::kPstateSpSel | a64::kPstateDaifMask | new_pan;

  // Jump to `VBAR_EL1 + vec_offset`, clear exclusive monitor and pending trap.
  cpu.pc = (sysregs.VbarEl1() & ~0x7FFULL) + vec_offset;
  cpu.reservation_valid = false;
  cpu.trap_pending = false;
  cpu.pending_trap = TrapCause{};

  return (old_el != 1U) || ((old_pstate & a64::kPstatePan) != new_pan);
}

bool ExecuteA64Eret(CpuState& cpu, A64SysRegBank& sysregs) noexcept {
  uint64_t& pstate = A64Pstate(cpu);
  const uint64_t old_pstate = pstate;
  const uint8_t old_el = a64::CurrentEl(old_pstate);
  const bool old_spsel = (old_pstate & a64::kPstateSpSel) != 0ULL;

  const uint64_t spsr = sysregs.SpsrEl1();
  const bool is_aarch32 = (spsr & a64::kPstateAArch32) != 0ULL;
  const uint8_t req_el = static_cast<uint8_t>((spsr & a64::kPstateElMask) >> 2);
  const bool req_spsel = (spsr & a64::kPstateSpSel) != 0ULL;

  // Illegal exception return check: AArch32, EL > 1, or EL0 with SPSEL=1.
  const bool illegal = is_aarch32 || (req_el > 1U) || (req_el == 0U && req_spsel);
  const uint8_t new_el = illegal ? old_el : req_el;
  const bool new_spsel = illegal ? old_spsel : req_spsel;

  sysregs.SwapSpForTransition(cpu, old_el, old_spsel, new_el, new_spsel);

  A64Nzcv(cpu) = spsr & a64::kPstateNzcvMask;
  const uint64_t kept_bits = a64::kPstatePan | a64::kPstateDaifMask | a64::kPstateSs;
  pstate = (spsr & kept_bits) | (static_cast<uint64_t>(new_el) << 2) |
           (new_spsel ? a64::kPstateSpSel : 0ULL) | (illegal ? a64::kPstateIl : 0ULL);

  // Canonicalize `ELR_EL1` if Top Byte Ignore applies to instruction fetch.
  cpu.pc = a64::CanonicalizeA64Pc(sysregs.ElrEl1(), sysregs.TcrEl1());
  cpu.reservation_valid = false;

  return (old_el != new_el) || ((old_pstate & a64::kPstatePan) != (pstate & a64::kPstatePan));
}

}  // namespace prism
