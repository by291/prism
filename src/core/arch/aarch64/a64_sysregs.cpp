// =============================================================================
// core/arch/aarch64/a64_sysregs.cpp — AArch64 EL1/EL0 System Register Bank
// =============================================================================

#include "core/arch/aarch64/a64_sysregs.hpp"

#include <algorithm>
#include <limits>

namespace prism {
namespace {

// ARM Cortex-A57 r1p0 MIDR baseline matching QEMU `virt` default CPU ID.
constexpr uint64_t kDefaultMidrEl1 = 0x411F'D070ULL;

// CTR_EL0: 64-byte I/D cachelines (IminLine=4, DminLine=4), PIPT (L1Ip=3),
// 64-byte ERG/CWG (`0x8444'8004`).
constexpr uint64_t kDefaultCtrEl0 = 0x8444'8004ULL;

// 64-byte `DC ZVA` block size (`BS = 4` -> `4 << 4 = 64` bytes).
constexpr uint64_t kDczidBs64Bytes = 0x4ULL;
constexpr uint64_t kDczidDzpBit = uint64_t{1} << 4;

// `SCTLR_EL1` bits that specialize compiled Translation Blocks (`A64TbSpecFlags`).
constexpr uint64_t kSctlrSpecFlagMask = a64::kSctlrA | a64::kSctlrSa | a64::kSctlrSa0 |
                                        a64::kSctlrDze | a64::kSctlrUct | a64::kSctlrUci;

// `TCR_EL1` bits that specialize indirect-branch/fetch PC canonicalization.
constexpr uint64_t kTcrFetchTbiMask =
    a64::kTcrTbi0 | a64::kTcrTbi1 | a64::kTcrTbid0 | a64::kTcrTbid1;

constexpr uint64_t MaskSctlrEl1Write(uint64_t val) noexcept {
  // Preserve RES1 bits and disallow unimplemented big-endian modes (`EE`/`E0E`).
  constexpr uint64_t kWritableMask =
      a64::kSctlrM | a64::kSctlrA | a64::kSctlrC | a64::kSctlrSa | a64::kSctlrSa0 | a64::kSctlrI |
      a64::kSctlrDze | a64::kSctlrUct | a64::kSctlrWxn | a64::kSctlrSpan | a64::kSctlrUci;
  return (val & kWritableMask) | a64::kSctlrEl1Res1;
}

// Decodes ARMv8 debug breakpoint/watchpoint register indices (`op0=2, op1=0, crn=0`).
bool IsDebugBpWpReg(uint16_t key, uint8_t& kind_out, uint8_t& idx_out) noexcept {
  if (SysRegKeyOp0(key) != 2U || SysRegKeyOp1(key) != 0U || SysRegKeyCrn(key) != 0U) {
    return false;
  }
  const uint8_t crm = SysRegKeyCrm(key);
  const uint8_t op2 = SysRegKeyOp2(key);
  if (crm >= 4U || op2 < 4U || op2 > 7U) {
    return false;
  }
  kind_out = static_cast<uint8_t>(op2 - 4U);  // 0=BVR, 1=BCR, 2=WVR, 3=WCR.
  idx_out = crm;
  return true;
}

}  // namespace

A64SysRegBank::A64SysRegBank(uint32_t cpu_id) : cpu_id_(cpu_id) {
  Reset();
}

void A64SysRegBank::Reset() noexcept {
  sctlr_el1_ = a64::kSctlrEl1Reset;
  actlr_el1_ = 0ULL;
  cpacr_el1_ = 0ULL;
  ttbr0_el1_ = 0ULL;
  ttbr1_el1_ = 0ULL;
  tcr_el1_ = 0ULL;
  mair_el1_ = 0ULL;
  amair_el1_ = 0ULL;
  vbar_el1_ = 0ULL;
  esr_el1_ = 0ULL;
  far_el1_ = 0ULL;
  elr_el1_ = 0ULL;
  spsr_el1_ = 0ULL;
  par_el1_ = 0ULL;
  afsr0_el1_ = 0ULL;
  afsr1_el1_ = 0ULL;
  contextidr_el1_ = 0ULL;
  csselr_el1_ = 0ULL;

  sp_el1_ = 0ULL;

  mdscr_el1_ = 0ULL;
  oslsr_el1_ = 0x8ULL;
  osdlr_el1_ = 0ULL;
  dbgclaim_ = 0ULL;
  dbgbvr_.fill(0ULL);
  dbgbcr_.fill(0ULL);
  dbgwvr_.fill(0ULL);
  dbgwcr_.fill(0ULL);
  RebuildDebugUnit();
  pmcr_el0_ = 0ULL;
  pmcnten_el0_ = 0ULL;
  pmuserenr_el0_ = 0ULL;

  cntfrq_el0_ = kDefaultCntFrqHz;
  cntkctl_el1_ = 0ULL;
  cntv_ctl_el0_ = 0ULL;
  cntv_cval_el0_ = 0ULL;
  cntp_ctl_el0_ = 0ULL;
  cntp_cval_el0_ = 0ULL;
}

void A64SysRegBank::RebuildDebugUnit() noexcept {
  debug_unit_.Rebuild(mdscr_el1_, oslsr_el1_, osdlr_el1_, dbgbvr_, dbgbcr_, dbgwvr_, dbgwcr_);
}

void A64SysRegBank::SwapSpForTransition(CpuState& cpu, uint8_t old_el, bool old_spsel,
                                        uint8_t new_el, bool new_spsel) noexcept {
  const bool old_uses_sp1 = (old_el > 0U) && old_spsel;
  const bool new_uses_sp1 = (new_el > 0U) && new_spsel;
  if (old_uses_sp1 == new_uses_sp1) {
    return;
  }

  // Save the outgoing active SP into its shadow slot and load the incoming SP
  // into `cpu.gpr[31]` so JIT always accesses active SP at `[x19, #31*8]`.
  if (old_uses_sp1) {
    sp_el1_ = cpu.gpr[31];
    cpu.gpr[31] = A64SpEl0(cpu);
  } else {
    A64SpEl0(cpu) = cpu.gpr[31];
    cpu.gpr[31] = sp_el1_;
  }
}

A64TbSpecFlags A64SysRegBank::CaptureTbSpecFlags(const CpuState& cpu, uint8_t isa_profile,
                                                 bool pcrel) const noexcept {
  const uint8_t el = a64::CurrentEl(A64Pstate(cpu));
  A64TbSpecFlags flags{};
  flags.el = el;
  flags.fp_en = a64::IsFpAsimdEnabled(cpacr_el1_, el);
  flags.sp_align_check =
      (el == 0U) ? ((sctlr_el1_ & a64::kSctlrSa0) != 0ULL) : ((sctlr_el1_ & a64::kSctlrSa) != 0ULL);
  flags.align_check = (sctlr_el1_ & a64::kSctlrA) != 0ULL;
  flags.dze = (sctlr_el1_ & a64::kSctlrDze) != 0ULL;
  flags.uci = (sctlr_el1_ & a64::kSctlrUci) != 0ULL;
  flags.uct = (sctlr_el1_ & a64::kSctlrUct) != 0ULL;
  flags.tbi0_fetch = ((tcr_el1_ & a64::kTcrTbi0) != 0ULL) && ((tcr_el1_ & a64::kTcrTbid0) == 0ULL);
  flags.tbi1_fetch = ((tcr_el1_ & a64::kTcrTbi1) != 0ULL) && ((tcr_el1_ & a64::kTcrTbid1) == 0ULL);
  flags.pcrel = pcrel;
  flags.isa_profile = isa_profile;
  return flags;
}

uint64_t A64SysRegBank::CounterNow() const noexcept {
  return counter_source_ ? counter_source_() : 0ULL;
}

bool A64SysRegBank::TimerPendingVirtual() const noexcept {
  const bool enabled = (cntv_ctl_el0_ & a64::kTimerCtlEnable) != 0ULL;
  const bool masked = (cntv_ctl_el0_ & a64::kTimerCtlImask) != 0ULL;
  return enabled && !masked && (CounterNow() >= cntv_cval_el0_);
}

bool A64SysRegBank::TimerPendingPhysical() const noexcept {
  const bool enabled = (cntp_ctl_el0_ & a64::kTimerCtlEnable) != 0ULL;
  const bool masked = (cntp_ctl_el0_ & a64::kTimerCtlImask) != 0ULL;
  return enabled && !masked && (CounterNow() >= cntp_cval_el0_);
}

uint64_t A64SysRegBank::NextEnabledTimerDeadline() const noexcept {
  uint64_t best = std::numeric_limits<uint64_t>::max();
  if (((cntv_ctl_el0_ & a64::kTimerCtlEnable) != 0ULL) &&
      ((cntv_ctl_el0_ & a64::kTimerCtlImask) == 0ULL)) {
    best = std::min(best, cntv_cval_el0_);
  }
  if (((cntp_ctl_el0_ & a64::kTimerCtlEnable) != 0ULL) &&
      ((cntp_ctl_el0_ & a64::kTimerCtlImask) == 0ULL)) {
    best = std::min(best, cntp_cval_el0_);
  }
  return best;
}

bool A64SysRegBank::Read(uint16_t key, const CpuState& cpu, uint64_t& val_out) const noexcept {
  const uint8_t el = a64::CurrentEl(A64Pstate(cpu));
  const uint8_t op1 = SysRegKeyOp1(key);

  // Only `op1 == 3` (`*_EL0`) registers may ever be accessed from EL0.
  if (el == 0U && op1 != 3U) {
    return false;
  }

  // Delegate GICv3 `ICC_*_EL1` system registers when a GIC target is attached.
  if (a64_sysreg::IsGicIccSysReg(key)) {
    if (gic_target_ != nullptr) {
      return gic_target_->ReadIccSysReg(key, val_out);
    }
    return false;
  }

  // Debug breakpoint/watchpoint registers (`DBGBVR/BCR/WVR/WCR 0..3`).
  uint8_t dbg_kind = 0U;
  uint8_t dbg_idx = 0U;
  if (IsDebugBpWpReg(key, dbg_kind, dbg_idx)) {
    switch (dbg_kind) {
      case 0U:
        val_out = dbgbvr_[dbg_idx];
        return true;
      case 1U:
        val_out = dbgbcr_[dbg_idx];
        return true;
      case 2U:
        val_out = dbgwvr_[dbg_idx];
        return true;
      case 3U:
        val_out = dbgwcr_[dbg_idx];
        return true;
      default:
        return false;
    }
  }

  switch (key) {
    // -------------------------------------------------------------------------
    // Identification & cache-type registers
    // -------------------------------------------------------------------------
    case a64_sysreg::kMidrEl1:
      val_out = kDefaultMidrEl1;
      return true;
    case a64_sysreg::kMpidrEl1:
      val_out = (uint64_t{1} << 31) | static_cast<uint64_t>(cpu_id_ & 0xFFU);
      return true;
    case a64_sysreg::kRevidrEl1:
      val_out = 0ULL;
      return true;
    case a64_sysreg::kIdAa64Pfr0El1: {
      // EL0=1 (AArch64), EL1=1 (AArch64), FP=0 (present), AdvSIMD=0 (present),
      // GIC=1 when GICv3 CPU interface is attached.
      const uint64_t gic_field = (gic_target_ != nullptr) ? (uint64_t{1} << 24) : 0ULL;
      val_out = 0x0000'0000'0000'0011ULL | gic_field;
      return true;
    }
    case a64_sysreg::kIdAa64Pfr1El1:
      val_out = 0ULL;
      return true;
    case a64_sysreg::kIdAa64Dfr0El1:
      // DebugVer=6 (ARMv8), BRPs=3 (4 BPs), WRPs=3 (4 WPs).
      val_out = 0x0000'0000'0030'3006ULL;
      return true;
    case a64_sysreg::kIdAa64Dfr1El1:
      val_out = 0ULL;
      return true;
    case a64_sysreg::kIdAa64Isar0El1:
      // Atomic=2 (`FEAT_LSE`), CRC32=1 (`FEAT_CRC32`).
      val_out = (uint64_t{2} << 20) | (uint64_t{1} << 16);
      return true;
    case a64_sysreg::kIdAa64Isar1El1:
    case a64_sysreg::kIdAa64Isar2El1:
      val_out = 0ULL;
      return true;
    case a64_sysreg::kIdAa64Mmfr0El1:
      // PARange=2 (40-bit), ASIDBits=2 (16-bit), TGran16=1 (supported),
      // TGran64=0 (supported), TGran4=0 (supported).
      val_out = (uint64_t{1} << 20) | (uint64_t{2} << 4) | 2ULL;
      return true;
    case a64_sysreg::kIdAa64Mmfr1El1:
      // PAN=1 (`FEAT_PAN`).
      val_out = uint64_t{1} << 20;
      return true;
    case a64_sysreg::kIdAa64Mmfr2El1:
      val_out = 0ULL;
      return true;
    case a64_sysreg::kMvfr0El1:
      val_out = 0x1011'0222ULL;
      return true;
    case a64_sysreg::kMvfr1El1:
      val_out = 0x1211'1111ULL;
      return true;
    case a64_sysreg::kMvfr2El1:
      val_out = 0x0000'0043ULL;
      return true;

    case a64_sysreg::kClidrEl1:
      // L1 separate I+D (0b011), LoC=1, LoUIS=1.
      val_out = 0x0920'0003ULL;
      return true;
    case a64_sysreg::kCcsidrEl1:
      // 64-byte line (LineSize=2), 4-way (Associativity=3), 128 sets (NumSets=127).
      val_out = (uint64_t{127} << 13) | (uint64_t{3} << 3) | 2ULL;
      return true;
    case a64_sysreg::kAidrEl1:
      val_out = 0ULL;
      return true;
    case a64_sysreg::kCsselrEl1:
      val_out = csselr_el1_;
      return true;
    case a64_sysreg::kCtrEl0:
      if (el == 0U && (sctlr_el1_ & a64::kSctlrUct) == 0ULL) {
        return false;
      }
      val_out = kDefaultCtrEl0;
      return true;
    case a64_sysreg::kDczidEl0:
      // When read at EL0 with `SCTLR_EL1.DZE == 0`, set `DZP = 1` (bit 4) so
      // libc `memset` probes detect that `DC ZVA` is prohibited at EL0.
      if (el == 0U && (sctlr_el1_ & a64::kSctlrDze) == 0ULL) {
        val_out = kDczidBs64Bytes | kDczidDzpBit;
      } else {
        val_out = kDczidBs64Bytes;
      }
      return true;

    // -------------------------------------------------------------------------
    // System control, MMU, exception, and thread-ID registers
    // -------------------------------------------------------------------------
    case a64_sysreg::kSctlrEl1:
      val_out = sctlr_el1_;
      return true;
    case a64_sysreg::kActlrEl1:
      val_out = actlr_el1_;
      return true;
    case a64_sysreg::kCpacrEl1:
      val_out = cpacr_el1_;
      return true;
    case a64_sysreg::kTtbr0El1:
      val_out = ttbr0_el1_;
      return true;
    case a64_sysreg::kTtbr1El1:
      val_out = ttbr1_el1_;
      return true;
    case a64_sysreg::kTcrEl1:
      val_out = tcr_el1_;
      return true;
    case a64_sysreg::kAfsr0El1:
      val_out = afsr0_el1_;
      return true;
    case a64_sysreg::kAfsr1El1:
      val_out = afsr1_el1_;
      return true;
    case a64_sysreg::kEsrEl1:
      val_out = esr_el1_;
      return true;
    case a64_sysreg::kFarEl1:
      val_out = far_el1_;
      return true;
    case a64_sysreg::kParEl1:
      val_out = par_el1_;
      return true;
    case a64_sysreg::kMairEl1:
      val_out = mair_el1_;
      return true;
    case a64_sysreg::kAmairEl1:
      val_out = amair_el1_;
      return true;
    case a64_sysreg::kVbarEl1:
      val_out = vbar_el1_;
      return true;
    case a64_sysreg::kContextidrEl1:
      val_out = contextidr_el1_;
      return true;
    case a64_sysreg::kTpidrEl1:
      val_out = A64TpidrEl1(cpu);
      return true;
    case a64_sysreg::kTpidrEl0:
      val_out = A64TpidrEl0(cpu);
      return true;
    case a64_sysreg::kTpidrroEl0:
      val_out = A64TpidrroEl0(cpu);
      return true;

    // -------------------------------------------------------------------------
    // Special-purpose PSTATE / exception / FP control registers
    // -------------------------------------------------------------------------
    case a64_sysreg::kSpsrEl1:
      val_out = spsr_el1_;
      return true;
    case a64_sysreg::kElrEl1:
      val_out = elr_el1_;
      return true;
    case a64_sysreg::kSpEl0:
      // If currently executing on `SP_EL0`, live value resides in `cpu.gpr[31]`.
      val_out = a64::UsesSpElx(A64Pstate(cpu)) ? A64SpEl0(cpu) : cpu.gpr[31];
      return true;
    case a64_sysreg::kSpSel:
      val_out = A64Pstate(cpu) & a64::kPstateSpSel;
      return true;
    case a64_sysreg::kCurrentEl:
      val_out = A64Pstate(cpu) & a64::kPstateElMask;
      return true;
    case a64_sysreg::kPan:
      val_out = A64Pstate(cpu) & a64::kPstatePan;
      return true;
    case a64_sysreg::kNzcv:
      val_out = cpu.nzcv & a64::kPstateNzcvMask;
      return true;
    case a64_sysreg::kDaif:
      if (el == 0U) {
        return false;
      }
      val_out = A64Pstate(cpu) & a64::kPstateDaifMask;
      return true;
    case a64_sysreg::kFpcr:
      val_out = static_cast<uint64_t>(cpu.fpcr);
      return true;
    case a64_sysreg::kFpsr:
      val_out = static_cast<uint64_t>(cpu.fpsr);
      return true;

    // -------------------------------------------------------------------------
    // Debug / OS lock / PMU registers
    // -------------------------------------------------------------------------
    case a64_sysreg::kMdscrEl1:
      val_out = mdscr_el1_;
      return true;
    case a64_sysreg::kOslsrEl1:
      val_out = oslsr_el1_;
      return true;
    case a64_sysreg::kOsdlrEl1:
      val_out = osdlr_el1_;
      return true;
    case a64_sysreg::kDbgprcrEl1:
      val_out = 0ULL;
      return true;
    case a64_sysreg::kDbgclaimsetEl1:
      val_out = 0xFFULL;
      return true;
    case a64_sysreg::kDbgclaimclrEl1:
      val_out = dbgclaim_;
      return true;
    case a64_sysreg::kDbgauthstatusEl1:
      val_out = 0ULL;
      return true;
    case a64_sysreg::kPmcrEl0:
      if (el == 0U && (pmuserenr_el0_ & 1ULL) == 0ULL) {
        return false;
      }
      val_out = pmcr_el0_;
      return true;
    case a64_sysreg::kPmcntensetEl0:
    case a64_sysreg::kPmcntenclrEl0:
      if (el == 0U && (pmuserenr_el0_ & 1ULL) == 0ULL) {
        return false;
      }
      val_out = pmcnten_el0_;
      return true;
    case a64_sysreg::kPmuserenrEl0:
      val_out = pmuserenr_el0_;
      return true;
    case a64_sysreg::kPmccntrEl0:
      if (el == 0U && (pmuserenr_el0_ & 5ULL) == 0ULL) {
        return false;
      }
      val_out = cpu.instret;
      return true;

    // -------------------------------------------------------------------------
    // ARM Generic Timer registers
    // -------------------------------------------------------------------------
    case a64_sysreg::kCntkctlEl1:
      val_out = cntkctl_el1_;
      return true;
    case a64_sysreg::kCntfrqEl0:
      if (el == 0U && (cntkctl_el1_ & (a64::kCntkctlEl0PctEn | a64::kCntkctlEl0VctEn)) == 0ULL) {
        return false;
      }
      val_out = cntfrq_el0_;
      return true;
    case a64_sysreg::kCntpctEl0:
      if (el == 0U && (cntkctl_el1_ & a64::kCntkctlEl0PctEn) == 0ULL) {
        return false;
      }
      val_out = CounterNow();
      return true;
    case a64_sysreg::kCntvctEl0:
      if (el == 0U && (cntkctl_el1_ & a64::kCntkctlEl0VctEn) == 0ULL) {
        return false;
      }
      val_out = CounterNow();
      return true;
    case a64_sysreg::kCntvCtlEl0: {
      if (el == 0U && (cntkctl_el1_ & a64::kCntkctlEl0VtEn) == 0ULL) {
        return false;
      }
      const bool istatus =
          ((cntv_ctl_el0_ & a64::kTimerCtlEnable) != 0ULL) && (CounterNow() >= cntv_cval_el0_);
      val_out = (cntv_ctl_el0_ & 3ULL) | (istatus ? a64::kTimerCtlIstatus : 0ULL);
      return true;
    }
    case a64_sysreg::kCntvCvalEl0:
      if (el == 0U && (cntkctl_el1_ & a64::kCntkctlEl0VtEn) == 0ULL) {
        return false;
      }
      val_out = cntv_cval_el0_;
      return true;
    case a64_sysreg::kCntvTvalEl0: {
      if (el == 0U && (cntkctl_el1_ & a64::kCntkctlEl0VtEn) == 0ULL) {
        return false;
      }
      const uint32_t diff = static_cast<uint32_t>(cntv_cval_el0_ - CounterNow());
      val_out = static_cast<uint64_t>(diff);
      return true;
    }
    case a64_sysreg::kCntpCtlEl0: {
      if (el == 0U && (cntkctl_el1_ & a64::kCntkctlEl0PtEn) == 0ULL) {
        return false;
      }
      const bool istatus =
          ((cntp_ctl_el0_ & a64::kTimerCtlEnable) != 0ULL) && (CounterNow() >= cntp_cval_el0_);
      val_out = (cntp_ctl_el0_ & 3ULL) | (istatus ? a64::kTimerCtlIstatus : 0ULL);
      return true;
    }
    case a64_sysreg::kCntpCvalEl0:
      if (el == 0U && (cntkctl_el1_ & a64::kCntkctlEl0PtEn) == 0ULL) {
        return false;
      }
      val_out = cntp_cval_el0_;
      return true;
    case a64_sysreg::kCntpTvalEl0: {
      if (el == 0U && (cntkctl_el1_ & a64::kCntkctlEl0PtEn) == 0ULL) {
        return false;
      }
      const uint32_t diff = static_cast<uint32_t>(cntp_cval_el0_ - CounterNow());
      val_out = static_cast<uint64_t>(diff);
      return true;
    }

    default: {
      // ARMv8-A ARM §D13.1.4: unimplemented ID-space registers
      // (`op0=3, op1=0, CRn=0, CRm=1..7`) are RAZ at EL1 (required by Linux
      // `cpufeature.c` probing `ID_AA64MMFR3/4_EL1`, `ID_AA64PFR2_EL1`, etc.).
      if (el > 0U && SysRegKeyOp0(key) == 3U && SysRegKeyOp1(key) == 0U &&
          SysRegKeyCrn(key) == 0U && SysRegKeyCrm(key) >= 1U && SysRegKeyCrm(key) <= 7U) {
        val_out = 0ULL;
        return true;
      }
      return false;
    }
  }
}

A64SysRegWriteResult A64SysRegBank::Write(uint16_t key, CpuState& cpu, uint64_t val) noexcept {
  const uint8_t el = a64::CurrentEl(A64Pstate(cpu));
  const uint8_t op1 = SysRegKeyOp1(key);

  if (el == 0U && op1 != 3U) {
    return A64SysRegWriteResult{false, a64_sysreg_change::kNone};
  }

  // Delegate GICv3 `ICC_*_EL1` writes when attached; exit slice promptly so
  // priority-mask (`ICC_PMR_EL1`), group-enable, or `EOIR1` changes deliver
  // newly unmasked IRQs immediately.
  if (a64_sysreg::IsGicIccSysReg(key)) {
    if (gic_target_ != nullptr && gic_target_->WriteIccSysReg(key, val)) {
      return A64SysRegWriteResult{true, a64_sysreg_change::kIrqStateChanged};
    }
    return A64SysRegWriteResult{false, a64_sysreg_change::kNone};
  }

  uint8_t dbg_kind = 0U;
  uint8_t dbg_idx = 0U;
  if (IsDebugBpWpReg(key, dbg_kind, dbg_idx)) {
    switch (dbg_kind) {
      case 0U:
        dbgbvr_[dbg_idx] = val;
        break;
      case 1U:
        dbgbcr_[dbg_idx] = val;
        break;
      case 2U:
        dbgwvr_[dbg_idx] = val;
        break;
      case 3U:
        dbgwcr_[dbg_idx] = val;
        break;
      default:
        return A64SysRegWriteResult{false, a64_sysreg_change::kNone};
    }
    RebuildDebugUnit();
    return A64SysRegWriteResult{true, a64_sysreg_change::kDebug};
  }

  switch (key) {
    case a64_sysreg::kCsselrEl1:
      csselr_el1_ = val & 0xFULL;
      return A64SysRegWriteResult{true, a64_sysreg_change::kNone};

    case a64_sysreg::kSctlrEl1: {
      const uint64_t old_val = sctlr_el1_;
      sctlr_el1_ = MaskSctlrEl1Write(val);
      uint32_t flags = a64_sysreg_change::kNone;
      if (((old_val ^ sctlr_el1_) & (a64::kSctlrM | a64::kSctlrWxn)) != 0ULL) {
        flags |= a64_sysreg_change::kTlbFlushAll | a64_sysreg_change::kTlbBankSwitch |
                 a64_sysreg_change::kSpecFlagsChanged;
      }
      if (((old_val ^ sctlr_el1_) & kSctlrSpecFlagMask) != 0ULL) {
        flags |= a64_sysreg_change::kSpecFlagsChanged;
      }
      return A64SysRegWriteResult{true, flags};
    }

    case a64_sysreg::kActlrEl1:
      actlr_el1_ = val;
      return A64SysRegWriteResult{true, a64_sysreg_change::kNone};

    case a64_sysreg::kCpacrEl1: {
      const uint64_t old_val = cpacr_el1_;
      cpacr_el1_ = val & a64::kCpacrFpenMask;

      // Distinguish EL1 vs. EL0 FP-enable transitions: Linux lazy FP context
      // switches toggle `CPACR_EL1.FPEN` between `0b01` and `0b11`, leaving
      // EL1 `fp_enabled` unchanged (`true -> true`). Returning
      // `kSpecFlagsChangedUser` avoids wiping kernel `LocalVaddrCache` or
      // forcing an EL1 slice exit on every process switch.
      const bool el1_fp_changed =
          a64::IsFpAsimdEnabled(old_val, /*el=*/1U) != a64::IsFpAsimdEnabled(cpacr_el1_, /*el=*/1U);
      const bool el0_fp_changed =
          a64::IsFpAsimdEnabled(old_val, /*el=*/0U) != a64::IsFpAsimdEnabled(cpacr_el1_, /*el=*/0U);
      uint32_t flags = a64_sysreg_change::kNone;
      if (el1_fp_changed) {
        flags = a64_sysreg_change::kSpecFlagsChanged;
      } else if (el0_fp_changed) {
        flags = a64_sysreg_change::kSpecFlagsChangedUser;
      }
      return A64SysRegWriteResult{true, flags};
    }

    case a64_sysreg::kTtbr0El1: {
      const bool changed = (ttbr0_el1_ != val);
      ttbr0_el1_ = val;
      // Writing `TTBR0_EL1` only modifies the low VA half (`bit[55] == 0`);
      // high-half `TTBR1_EL1` kernel translations stay valid even under KPTI.
      return A64SysRegWriteResult{
          true, changed ? a64_sysreg_change::kTlbFlushTtbr0 : a64_sysreg_change::kNone};
    }

    case a64_sysreg::kTtbr1El1: {
      const uint64_t old_val = ttbr1_el1_;
      ttbr1_el1_ = val;
      const uint64_t diff = old_val ^ ttbr1_el1_;
      if (diff == 0ULL) {
        return A64SysRegWriteResult{true, a64_sysreg_change::kNone};
      }

      // Bits `[47:0]` carry `BADDR` and `CnP`; bits `[63:48]` carry `ASID`.
      // Linux `cpu_do_switch_mm` mirrors the incoming process ASID into
      // `TTBR1_EL1[63:48]` on EVERY context switch while leaving `BADDR`
      // unchanged. When `TCR_EL1.A1 == 0` (active ASID comes from `TTBR0_EL1`),
      // an ASID-only write to `TTBR1_EL1` changes zero translations; when
      // `TCR_EL1.A1 == 1`, it only invalidates non-global entries.
      constexpr uint64_t kTtbrBaddrCnpMask = 0x0000'FFFF'FFFF'FFFFULL;
      if ((diff & kTtbrBaddrCnpMask) != 0ULL) {
        return A64SysRegWriteResult{true, a64_sysreg_change::kTlbFlushAll};
      }
      const bool a1_selects_ttbr1 = ((tcr_el1_ >> 22) & 1ULL) != 0ULL;
      return A64SysRegWriteResult{true, a1_selects_ttbr1 ? a64_sysreg_change::kTlbFlushNonGlobal
                                                         : a64_sysreg_change::kNone};
    }

    case a64_sysreg::kTcrEl1: {
      const uint64_t old_val = tcr_el1_;
      tcr_el1_ = val;
      const uint64_t diff = old_val ^ tcr_el1_;
      uint32_t flags = a64_sysreg_change::kNone;
      if (diff != 0ULL) {
        // Fields that exclusively govern `TTBR0_EL1` (low VA half, `bit[55] == 0`):
        // `T0SZ[5:0]`, `EPD0[7]`, `IRGN0[9:8]`, `ORGN0[11:10]`, `SH0[13:12]`,
        // `TG0[15:14]`, `TBI0[37]`, `HPD0[41]`, `TBID0[51]`, `E0PD0[55]`.
        // Linux toggles `TCR_EL1.EPD0` on every `TTBR0_EL1` / `SW_TTBR0_PAN`
        // switch; scoping low-half-only updates to `kTlbFlushTtbr0` keeps all
        // high-half `TTBR1_EL1` kernel SoftTLB entries and cross-page TB chains
        // completely intact.
        constexpr uint64_t kTcrTtbr0OnlyMask =
            0x0000'0000'0000'FFBFULL | (1ULL << 37) | (1ULL << 41) | (1ULL << 51) | (1ULL << 55);
        if ((diff & ~kTcrTtbr0OnlyMask) != 0ULL) {
          flags |= a64_sysreg_change::kTlbFlushAll;
        } else {
          flags |= a64_sysreg_change::kTlbFlushTtbr0;
        }
      }
      if ((diff & kTcrFetchTbiMask) != 0ULL) {
        flags |= a64_sysreg_change::kSpecFlagsChanged;
      }
      return A64SysRegWriteResult{true, flags};
    }

    case a64_sysreg::kMairEl1: {
      const bool changed = (mair_el1_ != val);
      mair_el1_ = val;
      return A64SysRegWriteResult{
          true, changed ? a64_sysreg_change::kTlbFlushAll : a64_sysreg_change::kNone};
    }

    case a64_sysreg::kAmairEl1:
      amair_el1_ = val;
      return A64SysRegWriteResult{true, a64_sysreg_change::kNone};

    case a64_sysreg::kAfsr0El1:
      afsr0_el1_ = val;
      return A64SysRegWriteResult{true, a64_sysreg_change::kNone};

    case a64_sysreg::kAfsr1El1:
      afsr1_el1_ = val;
      return A64SysRegWriteResult{true, a64_sysreg_change::kNone};

    case a64_sysreg::kEsrEl1:
      esr_el1_ = val;
      return A64SysRegWriteResult{true, a64_sysreg_change::kNone};

    case a64_sysreg::kFarEl1:
      far_el1_ = val;
      return A64SysRegWriteResult{true, a64_sysreg_change::kNone};

    case a64_sysreg::kParEl1:
      par_el1_ = val;
      return A64SysRegWriteResult{true, a64_sysreg_change::kNone};

    case a64_sysreg::kVbarEl1:
      vbar_el1_ = val & ~0x7FFULL;
      return A64SysRegWriteResult{true, a64_sysreg_change::kNone};

    case a64_sysreg::kContextidrEl1:
      contextidr_el1_ = val & 0xFFFF'FFFFULL;
      return A64SysRegWriteResult{true, a64_sysreg_change::kNone};

    case a64_sysreg::kTpidrEl1:
      A64TpidrEl1(cpu) = val;
      return A64SysRegWriteResult{true, a64_sysreg_change::kNone};

    case a64_sysreg::kTpidrEl0:
      A64TpidrEl0(cpu) = val;
      return A64SysRegWriteResult{true, a64_sysreg_change::kNone};

    case a64_sysreg::kTpidrroEl0:
      if (el == 0U) {
        return A64SysRegWriteResult{false, a64_sysreg_change::kNone};
      }
      A64TpidrroEl0(cpu) = val;
      return A64SysRegWriteResult{true, a64_sysreg_change::kNone};

    case a64_sysreg::kSpsrEl1:
      spsr_el1_ = val & 0xFFFF'FFFFULL;
      return A64SysRegWriteResult{true, a64_sysreg_change::kNone};

    case a64_sysreg::kElrEl1:
      elr_el1_ = val;
      return A64SysRegWriteResult{true, a64_sysreg_change::kNone};

    case a64_sysreg::kSpEl0:
      if (a64::UsesSpElx(A64Pstate(cpu))) {
        A64SpEl0(cpu) = val;
      } else {
        cpu.gpr[31] = val;
      }
      return A64SysRegWriteResult{true, a64_sysreg_change::kNone};

    case a64_sysreg::kSpSel: {
      uint64_t& pstate = A64Pstate(cpu);
      const bool old_spsel = (pstate & a64::kPstateSpSel) != 0ULL;
      const bool new_spsel = (val & 1ULL) != 0ULL;
      SwapSpForTransition(cpu, el, old_spsel, el, new_spsel);
      pstate = (pstate & ~a64::kPstateSpSel) | (new_spsel ? a64::kPstateSpSel : 0ULL);
      return A64SysRegWriteResult{true, a64_sysreg_change::kNone};
    }

    case a64_sysreg::kPan: {
      uint64_t& pstate = A64Pstate(cpu);
      const uint64_t new_pan = ((val & a64::kPstatePan) != 0ULL) ? a64::kPstatePan : 0ULL;
      const bool changed = ((pstate & a64::kPstatePan) != new_pan);
      pstate = (pstate & ~a64::kPstatePan) | new_pan;
      return A64SysRegWriteResult{
          true, changed ? a64_sysreg_change::kTlbBankSwitch : a64_sysreg_change::kNone};
    }

    case a64_sysreg::kNzcv:
      cpu.nzcv = val & a64::kPstateNzcvMask;
      return A64SysRegWriteResult{true, a64_sysreg_change::kNone};

    case a64_sysreg::kDaif: {
      if (el == 0U) {
        return A64SysRegWriteResult{false, a64_sysreg_change::kNone};
      }
      uint64_t& pstate = A64Pstate(cpu);
      pstate = (pstate & ~a64::kPstateDaifMask) | (val & a64::kPstateDaifMask);
      return A64SysRegWriteResult{true, a64_sysreg_change::kIrqStateChanged};
    }

    case a64_sysreg::kFpcr:
      cpu.fpcr = static_cast<uint32_t>(val & 0x07C0'0000ULL);
      return A64SysRegWriteResult{true, a64_sysreg_change::kNone};

    case a64_sysreg::kFpsr:
      cpu.fpsr = static_cast<uint32_t>(val & 0x0800'009FULL);
      return A64SysRegWriteResult{true, a64_sysreg_change::kNone};

    // Debug / OS lock / PMU writes.
    case a64_sysreg::kMdscrEl1:
      // Retain architectural writable bits (`SS[0]`, `TDCC[12]`, `KDE[13]`,
      // `MDE[15]`); `HDE[14]` remains 0 (no external halting debug).
      mdscr_el1_ = val & kA64MdscrWritableMask;
      RebuildDebugUnit();
      return A64SysRegWriteResult{true, a64_sysreg_change::kDebug};
    case a64_sysreg::kOslarEl1:
      // Bit 0 controls `OSLSR_EL1.OSLK` (bit 1).
      oslsr_el1_ = (oslsr_el1_ & ~uint64_t{2}) | ((val & 1ULL) << 1);
      RebuildDebugUnit();
      return A64SysRegWriteResult{true, a64_sysreg_change::kDebug};
    case a64_sysreg::kOsdlrEl1:
      osdlr_el1_ = val & 1ULL;
      RebuildDebugUnit();
      return A64SysRegWriteResult{true, a64_sysreg_change::kDebug};
    case a64_sysreg::kDbgprcrEl1:
      return A64SysRegWriteResult{true, a64_sysreg_change::kNone};
    case a64_sysreg::kDbgclaimsetEl1:
      dbgclaim_ |= (val & 0xFFULL);
      return A64SysRegWriteResult{true, a64_sysreg_change::kNone};
    case a64_sysreg::kDbgclaimclrEl1:
      dbgclaim_ &= ~(val & 0xFFULL);
      return A64SysRegWriteResult{true, a64_sysreg_change::kNone};
    case a64_sysreg::kPmcrEl0:
      if (el == 0U && (pmuserenr_el0_ & 1ULL) == 0ULL) {
        return A64SysRegWriteResult{false, a64_sysreg_change::kNone};
      }
      pmcr_el0_ = val & 0x39ULL;
      return A64SysRegWriteResult{true, a64_sysreg_change::kNone};
    case a64_sysreg::kPmcntensetEl0:
      if (el == 0U && (pmuserenr_el0_ & 1ULL) == 0ULL) {
        return A64SysRegWriteResult{false, a64_sysreg_change::kNone};
      }
      pmcnten_el0_ |= val;
      return A64SysRegWriteResult{true, a64_sysreg_change::kNone};
    case a64_sysreg::kPmcntenclrEl0:
      if (el == 0U && (pmuserenr_el0_ & 1ULL) == 0ULL) {
        return A64SysRegWriteResult{false, a64_sysreg_change::kNone};
      }
      pmcnten_el0_ &= ~val;
      return A64SysRegWriteResult{true, a64_sysreg_change::kNone};
    case a64_sysreg::kPmuserenrEl0:
      if (el == 0U) {
        return A64SysRegWriteResult{false, a64_sysreg_change::kNone};
      }
      pmuserenr_el0_ = val & 0xFULL;
      return A64SysRegWriteResult{true, a64_sysreg_change::kNone};

    // Generic Timer writes.
    case a64_sysreg::kCntkctlEl1:
      cntkctl_el1_ = val & 0x3FFULL;
      return A64SysRegWriteResult{true, a64_sysreg_change::kNone};
    case a64_sysreg::kCntfrqEl0:
      if (el == 0U) {
        return A64SysRegWriteResult{false, a64_sysreg_change::kNone};
      }
      cntfrq_el0_ = val & 0xFFFF'FFFFULL;
      return A64SysRegWriteResult{true, a64_sysreg_change::kNone};
    case a64_sysreg::kCntvCtlEl0:
      if (el == 0U && (cntkctl_el1_ & a64::kCntkctlEl0VtEn) == 0ULL) {
        return A64SysRegWriteResult{false, a64_sysreg_change::kNone};
      }
      cntv_ctl_el0_ = val & 3ULL;
      return A64SysRegWriteResult{true, a64_sysreg_change::kTimerChanged};
    case a64_sysreg::kCntvCvalEl0:
      if (el == 0U && (cntkctl_el1_ & a64::kCntkctlEl0VtEn) == 0ULL) {
        return A64SysRegWriteResult{false, a64_sysreg_change::kNone};
      }
      cntv_cval_el0_ = val;
      return A64SysRegWriteResult{true, a64_sysreg_change::kTimerChanged};
    case a64_sysreg::kCntvTvalEl0: {
      if (el == 0U && (cntkctl_el1_ & a64::kCntkctlEl0VtEn) == 0ULL) {
        return A64SysRegWriteResult{false, a64_sysreg_change::kNone};
      }
      const int64_t signed_tval = static_cast<int64_t>(static_cast<int32_t>(val));
      cntv_cval_el0_ = CounterNow() + static_cast<uint64_t>(signed_tval);
      return A64SysRegWriteResult{true, a64_sysreg_change::kTimerChanged};
    }
    case a64_sysreg::kCntpCtlEl0:
      if (el == 0U && (cntkctl_el1_ & a64::kCntkctlEl0PtEn) == 0ULL) {
        return A64SysRegWriteResult{false, a64_sysreg_change::kNone};
      }
      cntp_ctl_el0_ = val & 3ULL;
      return A64SysRegWriteResult{true, a64_sysreg_change::kTimerChanged};
    case a64_sysreg::kCntpCvalEl0:
      if (el == 0U && (cntkctl_el1_ & a64::kCntkctlEl0PtEn) == 0ULL) {
        return A64SysRegWriteResult{false, a64_sysreg_change::kNone};
      }
      cntp_cval_el0_ = val;
      return A64SysRegWriteResult{true, a64_sysreg_change::kTimerChanged};
    case a64_sysreg::kCntpTvalEl0: {
      if (el == 0U && (cntkctl_el1_ & a64::kCntkctlEl0PtEn) == 0ULL) {
        return A64SysRegWriteResult{false, a64_sysreg_change::kNone};
      }
      const int64_t signed_tval = static_cast<int64_t>(static_cast<int32_t>(val));
      cntp_cval_el0_ = CounterNow() + static_cast<uint64_t>(signed_tval);
      return A64SysRegWriteResult{true, a64_sysreg_change::kTimerChanged};
    }

    default:
      return A64SysRegWriteResult{false, a64_sysreg_change::kNone};
  }
}

}  // namespace prism
