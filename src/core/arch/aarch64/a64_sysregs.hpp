#pragma once

// =============================================================================
// core/arch/aarch64/a64_sysregs.hpp — AArch64 EL1/EL0 System Register Bank
// =============================================================================
//
// Owns all cold architectural EL1/EL0 system registers for a single AArch64 CPU:
//   - Identification registers (`MIDR_EL1`, `MPIDR_EL1`, `ID_AA64*`, `CTR_EL0`,
//     `DCZID_EL0` with dynamic EL0 `DZP` gating).
//   - Control, MMU, exception, and thread-ID registers (`SCTLR_EL1`, `CPACR_EL1`,
//     `TTBR0/1_EL1`, `TCR_EL1`, `MAIR_EL1`, `VBAR_EL1`, `ESR_EL1`, `FAR_EL1`,
//     `ELR_EL1`, `SPSR_EL1`, `PAR_EL1`, `TPIDR*_EL0/1`, `CONTEXTIDR_EL1`).
//   - Shadow stack pointer storage (`sp_el0_`, `sp_el1_`) kept synchronized with
//     `CpuState::gpr[31]` via `SwapSpForTransition` so JIT always accesses the
//     active stack pointer directly at `[x19, #31*8]`.
//   - ARM Generic Timer virtual & physical timer state (`CNTFRQ_EL0`,
//     `CNTKCTL_EL1`, `CNTV_*_EL0`, `CNTP_*_EL0`) backed by a pluggable counter
//     source callback.
//   - Optional `A64GicSysRegTarget*` bridge for GICv3 `ICC_*_EL1` registers.
// =============================================================================

#include <array>
#include <cstdint>
#include <functional>

#include "core/arch/aarch64/a64_debug_unit.hpp"
#include "core/arch/aarch64/a64_defs.hpp"
#include "core/arch/aarch64/a64_gic_interface.hpp"
#include "core/cpu/cpu_state.hpp"

namespace prism {

// Result of an architectural `MSR` system register write.
struct A64SysRegWriteResult {
  bool ok = false;             // `false` if unimplemented, read-only, or EL0-forbidden.
  uint32_t change_flags = 0U;  // Bitmask of `a64_sysreg_change::*`.
};

// Per-CPU EL1/EL0 system register state and privilege-checked accessors.
class A64SysRegBank {
 public:
  // Default QEMU `virt` generic timer frequency (62.5 MHz).
  static constexpr uint64_t kDefaultCntFrqHz = 62'500'000ULL;

  explicit A64SysRegBank(uint32_t cpu_id = 0U);

  // Resets all system registers to their ARMv8.1-A cold-boot state (preserving
  // `cpu_id_`, attached counter source, and GIC target pointer).
  void Reset() noexcept;

  // Attaches a board/test counter source for `CNTVCT_EL0` / `CNTPCT_EL0`.
  void SetCounterSource(std::function<uint64_t()> source) { counter_source_ = std::move(source); }

  // Attaches an optional GICv3 CPU-interface system register handler.
  void SetGicTarget(A64GicSysRegTarget* target) noexcept { gic_target_ = target; }

  // Architectural `MRS` / `MSR` entry points enforcing EL0/EL1 privilege rules.
  bool Read(uint16_t key, const CpuState& cpu, uint64_t& val_out) const noexcept;
  A64SysRegWriteResult Write(uint16_t key, CpuState& cpu, uint64_t val) noexcept;

  // Atomically swaps `cpu.gpr[31]` (active SP) with shadow `sp_el0_`/`sp_el1_`
  // whenever `(old_el, old_spsel)` transitions to `(new_el, new_spsel)`.
  void SwapSpForTransition(CpuState& cpu, uint8_t old_el, bool old_spsel, uint8_t new_el,
                           bool new_spsel) noexcept;

  // Captures live `A64TbSpecFlags` from `A64Pstate(cpu)` and current system registers.
  A64TbSpecFlags CaptureTbSpecFlags(const CpuState& cpu, uint8_t isa_profile = 0U,
                                    bool pcrel = false) const noexcept;

  // Direct fast accessors for MMU, trap delivery, translator, and tests.
  uint32_t CpuId() const noexcept { return cpu_id_; }
  uint64_t SctlrEl1() const noexcept { return sctlr_el1_; }
  bool SctlrEl1MmuEnabled() const noexcept { return (sctlr_el1_ & a64::kSctlrM) != 0ULL; }
  bool SctlrEl1Span() const noexcept { return (sctlr_el1_ & a64::kSctlrSpan) != 0ULL; }
  bool SctlrEl1Wxn() const noexcept { return (sctlr_el1_ & a64::kSctlrWxn) != 0ULL; }
  bool SctlrEl1AlignCheck() const noexcept { return (sctlr_el1_ & a64::kSctlrA) != 0ULL; }
  uint64_t CpacrEl1() const noexcept { return cpacr_el1_; }
  uint64_t Ttbr0El1() const noexcept { return ttbr0_el1_; }
  uint64_t Ttbr1El1() const noexcept { return ttbr1_el1_; }
  uint64_t TcrEl1() const noexcept { return tcr_el1_; }
  uint64_t MairEl1() const noexcept { return mair_el1_; }
  uint64_t VbarEl1() const noexcept { return vbar_el1_; }
  uint64_t EsrEl1() const noexcept { return esr_el1_; }
  uint64_t FarEl1() const noexcept { return far_el1_; }
  uint64_t ElrEl1() const noexcept { return elr_el1_; }
  uint64_t SpsrEl1() const noexcept { return spsr_el1_; }
  uint64_t ParEl1() const noexcept { return par_el1_; }
  uint64_t SpEl1Shadow() const noexcept { return sp_el1_; }
  uint64_t MpidrEl1() const noexcept { return 0x8000'0000ULL | static_cast<uint64_t>(cpu_id_); }
  uint64_t CntvCtlEl0() const noexcept { return cntv_ctl_el0_; }
  uint64_t CntvCvalEl0() const noexcept { return cntv_cval_el0_; }
  uint64_t CntpCtlEl0() const noexcept { return cntp_ctl_el0_; }
  uint64_t CntpCvalEl0() const noexcept { return cntp_cval_el0_; }
  uint64_t CntkctlEl1() const noexcept { return cntkctl_el1_; }
  uint64_t ContextidrEl1() const noexcept { return contextidr_el1_; }
  const A64DebugUnit& DebugUnit() const noexcept { return debug_unit_; }
  uint64_t MdscrEl1() const noexcept { return mdscr_el1_; }
  uint64_t OslsrEl1() const noexcept { return oslsr_el1_; }
  uint64_t OsdlrEl1() const noexcept { return osdlr_el1_; }
  uint64_t DbgBvr(size_t idx) const noexcept { return dbgbvr_[idx]; }
  uint64_t DbgBcr(size_t idx) const noexcept { return dbgbcr_[idx]; }
  uint64_t DbgWvr(size_t idx) const noexcept { return dbgwvr_[idx]; }
  uint64_t DbgWcr(size_t idx) const noexcept { return dbgwcr_[idx]; }

  // Direct mutators used by `DeliverA64Exception`, `AT`, HVF state sync, and tests.
  void SetEsrEl1(uint64_t val) noexcept { esr_el1_ = val; }
  void SetFarEl1(uint64_t val) noexcept { far_el1_ = val; }
  void SetElrEl1(uint64_t val) noexcept { elr_el1_ = val; }
  void SetSpsrEl1(uint64_t val) noexcept { spsr_el1_ = val; }
  void SetParEl1(uint64_t val) noexcept { par_el1_ = val; }
  void SetSpEl1Shadow(uint64_t val) noexcept { sp_el1_ = val; }
  void SetVbarEl1(uint64_t val) noexcept { vbar_el1_ = val; }
  void SetSctlrEl1Raw(uint64_t val) noexcept { sctlr_el1_ = val; }
  void SetContextidrEl1(uint64_t val) noexcept { contextidr_el1_ = val; }
  void SetCntkctlEl1(uint64_t val) noexcept { cntkctl_el1_ = val; }
  void SetCntvCtlEl0(uint64_t val) noexcept { cntv_ctl_el0_ = val; }
  void SetCntvCvalEl0(uint64_t val) noexcept { cntv_cval_el0_ = val; }
  void SetCntpCtlEl0(uint64_t val) noexcept { cntp_ctl_el0_ = val; }
  void SetCntpCvalEl0(uint64_t val) noexcept { cntp_cval_el0_ = val; }
  void SetSctlrEl1ForTest(uint64_t val) noexcept { sctlr_el1_ = val | a64::kSctlrEl1Res1; }
  void SetTcrEl1ForTest(uint64_t val) noexcept { tcr_el1_ = val; }
  void SetTtbr0El1ForTest(uint64_t val) noexcept { ttbr0_el1_ = val; }
  void SetTtbr1El1ForTest(uint64_t val) noexcept { ttbr1_el1_ = val; }
  void SetMairEl1ForTest(uint64_t val) noexcept { mair_el1_ = val; }
  void SetCpacrEl1ForTest(uint64_t val) noexcept { cpacr_el1_ = val; }
  void SetVbarEl1ForTest(uint64_t val) noexcept { vbar_el1_ = val; }
  void SetCntFrqEl0(uint64_t hz) noexcept { cntfrq_el0_ = hz; }

  // Generic Timer queries used by GICv3 PPI wiring and `SmpCoordinator` WFI.
  uint64_t CounterNow() const noexcept;
  bool TimerPendingVirtual() const noexcept;
  bool TimerPendingPhysical() const noexcept;
  // Returns earliest enabled & unmasked timer comparator deadline (`UINT64_MAX` if none).
  uint64_t NextEnabledTimerDeadline() const noexcept;

 private:
  void RebuildDebugUnit() noexcept;

  uint32_t cpu_id_ = 0U;
  std::function<uint64_t()> counter_source_;
  A64GicSysRegTarget* gic_target_ = nullptr;

  // Control, MMU, exception, and thread registers.
  uint64_t sctlr_el1_ = a64::kSctlrEl1Reset;
  uint64_t actlr_el1_ = 0ULL;
  uint64_t cpacr_el1_ = 0ULL;
  uint64_t ttbr0_el1_ = 0ULL;
  uint64_t ttbr1_el1_ = 0ULL;
  uint64_t tcr_el1_ = 0ULL;
  uint64_t mair_el1_ = 0ULL;
  uint64_t amair_el1_ = 0ULL;
  uint64_t vbar_el1_ = 0ULL;
  uint64_t esr_el1_ = 0ULL;
  uint64_t far_el1_ = 0ULL;
  uint64_t elr_el1_ = 0ULL;
  uint64_t spsr_el1_ = 0ULL;
  uint64_t par_el1_ = 0ULL;
  uint64_t afsr0_el1_ = 0ULL;
  uint64_t afsr1_el1_ = 0ULL;
  uint64_t contextidr_el1_ = 0ULL;
  uint64_t csselr_el1_ = 0ULL;

  // Shadow `SP_EL1` synchronized with `CpuState::gpr[31]` (`sp_el0`, `tpidr_el0`,
  // `tpidr_el1`, and `tpidrro_el0` live in `CpuState::arch_u64` for inline JIT).
  uint64_t sp_el1_ = 0ULL;

  // Debug / OS lock / PMU registers.
  uint64_t mdscr_el1_ = 0ULL;
  uint64_t oslsr_el1_ = 0x8ULL;  // OSLM = 0b10 (OS Lock implemented, unlocked).
  uint64_t osdlr_el1_ = 0ULL;
  uint64_t dbgclaim_ = 0ULL;
  std::array<uint64_t, 4> dbgbvr_{};
  std::array<uint64_t, 4> dbgbcr_{};
  std::array<uint64_t, 4> dbgwvr_{};
  std::array<uint64_t, 4> dbgwcr_{};
  A64DebugUnit debug_unit_{};
  uint64_t pmcr_el0_ = 0ULL;
  uint64_t pmcnten_el0_ = 0ULL;
  uint64_t pmuserenr_el0_ = 0ULL;

  // ARM Generic Timer registers.
  uint64_t cntfrq_el0_ = kDefaultCntFrqHz;
  uint64_t cntkctl_el1_ = 0ULL;
  uint64_t cntv_ctl_el0_ = 0ULL;
  uint64_t cntv_cval_el0_ = 0ULL;
  uint64_t cntp_ctl_el0_ = 0ULL;
  uint64_t cntp_cval_el0_ = 0ULL;
};

}  // namespace prism
