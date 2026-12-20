// =============================================================================
// core/arch/x86_64/x86_sysregs.cpp — x86_64 Control, Segment, MSR & CPUID Bank
// =============================================================================

#include "core/arch/x86_64/x86_sysregs.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <cstring>
#include <utility>

namespace prism {
namespace {

constexpr uint64_t kMaxPhysAddrMask = (uint64_t{1} << X86SysRegBank::kPhysAddrBits) - 1ULL;
constexpr uint64_t kCr3NoFlushBit = uint64_t{1} << 63;

constexpr uint64_t kCr0WritableMask = kX86Cr0Pe | kX86Cr0Mp | kX86Cr0Em | kX86Cr0Ts | kX86Cr0Et |
                                      kX86Cr0Ne | kX86Cr0Wp | kX86Cr0Am | kX86Cr0Nw | kX86Cr0Cd |
                                      kX86Cr0Pg;

constexpr uint64_t kCr4SupportedMask = kX86Cr4De | kX86Cr4Pse | kX86Cr4Pae | kX86Cr4Mce |
                                       kX86Cr4Pge | kX86Cr4Osfxsr | kX86Cr4Osxmmexcpt |
                                       kX86Cr4Fsgsbase | kX86Cr4Pcide | kX86Cr4Smep | kX86Cr4Smap;

constexpr uint64_t kEferKnownMask = kX86EferSce | kX86EferLme | kX86EferLma | kX86EferNxe;

constexpr uint64_t kDr6Reset = kX86Dr6FixedOneMask;
constexpr uint64_t kDr7Reset = kX86Dr7FixedOneMask;

// Intel SDM Vol. 3A §11.12.4: valid PAT memory types are UC(0), WC(1), WT(4),
// WP(5), WB(6), and UC-(7); encodings 2, 3, and bits [7:3] are reserved.
constexpr bool IsValidPatValue(uint64_t pat) noexcept {
  for (unsigned i = 0U; i < 8U; ++i) {
    const uint64_t entry = (pat >> (i * 8U)) & 0xFFULL;
    if (entry > 7ULL || entry == 2ULL || entry == 3ULL) {
      return false;
    }
  }
  return true;
}

constexpr uint32_t PackAscii4(char a, char b, char c, char d) noexcept {
  return static_cast<uint32_t>(static_cast<uint8_t>(a)) |
         (static_cast<uint32_t>(static_cast<uint8_t>(b)) << 8) |
         (static_cast<uint32_t>(static_cast<uint8_t>(c)) << 16) |
         (static_cast<uint32_t>(static_cast<uint8_t>(d)) << 24);
}

X86CpuidResult BrandStringLeaf(uint32_t leaf_index) noexcept {
  constexpr char kBrand[49] = "Prism x86_64 Virtual CPU                        ";
  const size_t offset = static_cast<size_t>(leaf_index) * 16U;
  X86CpuidResult res{};
  std::memcpy(&res.eax, kBrand + offset, 4U);
  std::memcpy(&res.ebx, kBrand + offset + 4U, 4U);
  std::memcpy(&res.ecx, kBrand + offset + 8U, 4U);
  std::memcpy(&res.edx, kBrand + offset + 12U, 4U);
  return res;
}

}  // namespace

X86SysRegBank::X86SysRegBank(uint32_t cpu_id, X86CpuFeatures features, uint32_t num_cpus) noexcept
    : cpu_id_(cpu_id), num_cpus_(std::max(1U, num_cpus)), features_(features) {
  apic_base_ = kDefaultApicBase | ((cpu_id_ == 0U) ? kApicBaseBsp : 0ULL);
  dr_[6] = kDr6Reset;
  dr_[7] = kDr7Reset;
}

void X86SysRegBank::ResetCommonState(CpuState& cpu) noexcept {
  cr2_ = 0ULL;
  cr8_ = 0ULL;
  dr_.fill(0ULL);
  dr_[6] = kDr6Reset;
  dr_[7] = kDr7Reset;
  debug_unit_.Reset();

  star_ = 0ULL;
  lstar_ = 0ULL;
  cstar_ = 0ULL;
  sfmask_ = 0ULL;
  kernel_gs_base_ = 0ULL;
  apic_base_ = kDefaultApicBase | ((cpu_id_ == 0U) ? kApicBaseBsp : 0ULL);
  tsc_aux_ = 0ULL;
  tsc_adjust_ = 0ULL;
  sysenter_cs_ = 0ULL;
  sysenter_esp_ = 0ULL;
  sysenter_eip_ = 0ULL;
  pat_ = kDefaultPat;
  mtrr_def_type_ = kDefaultMtrrDefType;
  misc_enable_ = kDefaultMiscEnable;
  cpl_ = 0U;

  X86CcOpSlot(cpu) = static_cast<uint64_t>(X86CcOp::EFLAGS);
  X86CcDst(cpu) = 0ULL;
  X86CcSrc(cpu) = 0ULL;
  X86CcSrc2(cpu) = 0ULL;
  X86Rflags(cpu) = kX86DefaultRflags;
  X86FsBase(cpu) = 0ULL;
  X86GsBase(cpu) = 0ULL;
  X86Mxcsr(cpu) = kX86DefaultMxcsr;
  fpu_.Reset();
  for (size_t i = 0U; i < 16U; ++i) {
    cpu.fpr[i] = 0ULL;
    cpu.vreg_hi[i] = 0ULL;
  }
  cpu.priv = PrivMode::SUPERVISOR;
  cpu.reservation_valid = false;
}

void X86SysRegBank::ResetToLongMode(CpuState& cpu, uint64_t entry_rip, uint64_t cr3,
                                    uint64_t gdt_base) noexcept {
  ResetCommonState(cpu);

  // Enable paging (`CR0.PG`) when a non-zero page-table root is supplied; leave
  // `CR0.PG = 0` for flat bare-metal Long Mode (`TlbBank::MACHINE`) while still
  // keeping `CR4.PAE = 1` so guest code may enable paging later via `MOV CR0`.
  cr0_ = kX86Cr0Pe | kX86Cr0Mp | kX86Cr0Et | kX86Cr0Ne | kX86Cr0Wp |
         ((cr3 != 0ULL) ? kX86Cr0Pg : 0ULL);
  cr3_ = cr3;
  cr4_ = kX86Cr4Pae | kX86Cr4Osfxsr | kX86Cr4Osxmmexcpt;
  efer_ = kX86EferLme | kX86EferLma;

  // Flat 64-bit code segment (`L = 1, D/B = 0`) and flat data segments.
  const X86SegDesc code64{
      0x08U,
      0ULL,
      0xFFFF'FFFFU,
      x86_seg_flag::kP | x86_seg_flag::kS | x86_seg_flag::kG | x86_seg_flag::kL |
          x86_seg_flag::kTypeCodeReadExec,
  };
  const X86SegDesc data_flat{
      0x10U,
      0ULL,
      0xFFFF'FFFFU,
      x86_seg_flag::kP | x86_seg_flag::kS | x86_seg_flag::kG | x86_seg_flag::kDb |
          x86_seg_flag::kTypeDataReadWrite,
  };
  segs_.fill(data_flat);
  segs_[static_cast<size_t>(X86Seg::CS)] = code64;

  gdtr_ = X86DescTable{gdt_base, 0xFFFFU};
  idtr_ = X86DescTable{0ULL, 0U};
  ldtr_ = X86SegDesc{};
  tr_ = X86SegDesc{0U, 0ULL, 0xFFFFU, x86_seg_flag::kP | x86_seg_flag::kTypeTss64Busy};

  cpu.pc = entry_rip;
}

void X86SysRegBank::ResetToRealMode(CpuState& cpu, uint16_t cs_selector) noexcept {
  ResetCommonState(cpu);

  cr0_ = kX86Cr0Et | kX86Cr0Nw | kX86Cr0Cd;
  cr3_ = 0ULL;
  cr4_ = 0ULL;
  efer_ = 0ULL;

  const X86SegDesc real_data{
      0U,
      0ULL,
      0xFFFFU,
      x86_seg_flag::kP | x86_seg_flag::kS | x86_seg_flag::kTypeDataReadWrite,
  };
  segs_.fill(real_data);
  segs_[static_cast<size_t>(X86Seg::CS)] = X86SegDesc{
      cs_selector,
      static_cast<uint64_t>(cs_selector) << 4,
      0xFFFFU,
      x86_seg_flag::kP | x86_seg_flag::kS | x86_seg_flag::kTypeCodeReadExec,
  };

  gdtr_ = X86DescTable{0ULL, 0xFFFFU};
  idtr_ = X86DescTable{0ULL, 0xFFFFU};
  ldtr_ = X86SegDesc{0U, 0ULL, 0xFFFFU, x86_seg_flag::kP | x86_seg_flag::kTypeLdt};
  tr_ = X86SegDesc{0U, 0ULL, 0xFFFFU, x86_seg_flag::kP | x86_seg_flag::kTypeTss16Busy};

  // Real-mode reset/SIPI begins at IP = 0 with linear `cpu.pc = CS.base = cs_selector << 4`
  // so TB caches, SoftTLB, and JumpCache index linear IP uniformly across modes.
  cpu.pc = static_cast<uint64_t>(cs_selector) << 4;
}

uint64_t X86SysRegBank::Cr8() const noexcept {
  if (apic_target_ != nullptr) {
    return static_cast<uint64_t>((apic_target_->ReadTpr() >> 4) & 0x0FU);
  }
  return cr8_;
}

X86SysRegWriteResult X86SysRegBank::WriteCr0(uint64_t val) noexcept {
  if ((val >> 32) != 0ULL) {
    return X86SysRegWriteResult{false, x86_sysreg_change::kNone};
  }
  // Intel SDM Vol. 3A §2.5: `PG=1 && PE=0` and `NW=1 && CD=0` are illegal.
  if (((val & kX86Cr0Pg) != 0ULL) && ((val & kX86Cr0Pe) == 0ULL)) {
    return X86SysRegWriteResult{false, x86_sysreg_change::kNone};
  }
  if (((val & kX86Cr0Nw) != 0ULL) && ((val & kX86Cr0Cd) == 0ULL)) {
    return X86SysRegWriteResult{false, x86_sysreg_change::kNone};
  }

  const bool old_pg = (cr0_ & kX86Cr0Pg) != 0ULL;
  const bool new_pg = (val & kX86Cr0Pg) != 0ULL;
  if (old_pg && !new_pg && ExecMode() == X86ExecMode::LONG_64) {
    // Clearing `CR0.PG` directly from 64-bit mode (`CS.L == 1`) raises `#GP(0)`.
    return X86SysRegWriteResult{false, x86_sysreg_change::kNone};
  }
  if (!old_pg && new_pg && ((efer_ & kX86EferLme) != 0ULL) && ((cr4_ & kX86Cr4Pae) == 0ULL)) {
    // Activating IA-32e mode requires `CR4.PAE == 1`.
    return X86SysRegWriteResult{false, x86_sysreg_change::kNone};
  }

  const uint64_t old_cr0 = cr0_;
  cr0_ = (val & kCr0WritableMask) | kX86Cr0Et;
  const uint64_t diff = old_cr0 ^ cr0_;

  uint32_t flags = x86_sysreg_change::kNone;
  if ((diff & kX86Cr0Pg) != 0ULL) {
    if (new_pg && ((efer_ & kX86EferLme) != 0ULL)) {
      efer_ |= kX86EferLma;
    } else if (!new_pg) {
      efer_ &= ~kX86EferLma;
    }
    flags |= x86_sysreg_change::kTlbFlushAll | x86_sysreg_change::kTlbBankSwitch |
             x86_sysreg_change::kSpecFlagsChanged;
  }
  if ((diff & kX86Cr0Wp) != 0ULL) {
    flags |= x86_sysreg_change::kTlbFlushAll;
  }
  if ((diff & (kX86Cr0Em | kX86Cr0Pe | kX86Cr0Ts | kX86Cr0Mp)) != 0ULL) {
    flags |= x86_sysreg_change::kSpecFlagsChanged;
  }
  return X86SysRegWriteResult{true, flags};
}

uint32_t X86SysRegBank::ClearCr0Ts() noexcept {
  if ((cr0_ & kX86Cr0Ts) == 0ULL) {
    return x86_sysreg_change::kNone;
  }
  cr0_ &= ~kX86Cr0Ts;
  return x86_sysreg_change::kSpecFlagsChanged;
}

X86SysRegWriteResult X86SysRegBank::WriteCr2(uint64_t val) noexcept {
  cr2_ = val;
  return X86SysRegWriteResult{true, x86_sysreg_change::kNone};
}

X86SysRegWriteResult X86SysRegBank::WriteCr3(uint64_t val) noexcept {
  const bool pcide = (cr4_ & kX86Cr4Pcide) != 0ULL;
  const bool no_flush = pcide && ((val & kCr3NoFlushBit) != 0ULL);
  const uint64_t stored = pcide ? (val & ~kCr3NoFlushBit) : val;
  if ((stored & ~kMaxPhysAddrMask) != 0ULL) {
    return X86SysRegWriteResult{false, x86_sysreg_change::kNone};
  }

  const bool changed = (stored != cr3_);
  cr3_ = stored;

  if (no_flush && !changed) {
    return X86SysRegWriteResult{true, x86_sysreg_change::kNone};
  }
  // When `CR4.PGE == 1`, `MOV CR3` preserves global entries.
  const uint32_t flush = ((cr4_ & kX86Cr4Pge) != 0ULL) ? x86_sysreg_change::kTlbFlushNonGlobal
                                                       : x86_sysreg_change::kTlbFlushAll;
  return X86SysRegWriteResult{true, flush};
}

X86SysRegWriteResult X86SysRegBank::WriteCr4(uint64_t val) noexcept {
  if ((val & ~kCr4SupportedMask) != 0ULL) {
    return X86SysRegWriteResult{false, x86_sysreg_change::kNone};
  }
  if (!features_.fsgsbase && ((val & kX86Cr4Fsgsbase) != 0ULL)) {
    return X86SysRegWriteResult{false, x86_sysreg_change::kNone};
  }
  if (!features_.smep && ((val & kX86Cr4Smep) != 0ULL)) {
    return X86SysRegWriteResult{false, x86_sysreg_change::kNone};
  }
  if (!features_.smap && ((val & kX86Cr4Smap) != 0ULL)) {
    return X86SysRegWriteResult{false, x86_sysreg_change::kNone};
  }
  // Disabling `CR4.PAE` while IA-32e mode is active raises `#GP(0)`.
  if (((efer_ & kX86EferLma) != 0ULL) && ((val & kX86Cr4Pae) == 0ULL)) {
    return X86SysRegWriteResult{false, x86_sysreg_change::kNone};
  }
  // Enabling `CR4.PCIDE` requires IA-32e mode and `CR3[11:0] == 0`.
  if (((cr4_ & kX86Cr4Pcide) == 0ULL) && ((val & kX86Cr4Pcide) != 0ULL)) {
    if (((efer_ & kX86EferLma) == 0ULL) || ((cr3_ & 0xFFFULL) != 0ULL)) {
      return X86SysRegWriteResult{false, x86_sysreg_change::kNone};
    }
  }

  const uint64_t diff = cr4_ ^ val;
  cr4_ = val;

  uint32_t flags = x86_sysreg_change::kNone;
  constexpr uint64_t kTlbMask =
      kX86Cr4Pae | kX86Cr4Pse | kX86Cr4Pge | kX86Cr4Smep | kX86Cr4Smap | kX86Cr4Pcide;
  if ((diff & kTlbMask) != 0ULL) {
    flags |= x86_sysreg_change::kTlbFlushAll;
  }
  if ((diff & (kX86Cr4Smep | kX86Cr4Smap)) != 0ULL) {
    flags |= x86_sysreg_change::kTlbBankSwitch;
  }
  if ((diff & (kX86Cr4Osfxsr | kX86Cr4Fsgsbase)) != 0ULL) {
    flags |= x86_sysreg_change::kSpecFlagsChanged;
  }
  if ((diff & kX86Cr4De) != 0ULL) {
    debug_unit_.Rebuild(dr_, (cr4_ & kX86Cr4De) != 0ULL);
    flags |= x86_sysreg_change::kDebugChanged;
  }
  return X86SysRegWriteResult{true, flags};
}

X86SysRegWriteResult X86SysRegBank::WriteCr8(uint64_t val) noexcept {
  if ((val & ~0x0FULL) != 0ULL) {
    return X86SysRegWriteResult{false, x86_sysreg_change::kNone};
  }
  const uint64_t old_cr8 = cr8_;
  cr8_ = val;

  if (apic_target_ != nullptr) {
    const uint8_t old_tpr = apic_target_->ReadTpr();
    const uint8_t new_tpr = static_cast<uint8_t>(val << 4);
    apic_target_->WriteTpr(new_tpr);
    return X86SysRegWriteResult{true, (old_tpr != new_tpr) ? x86_sysreg_change::kIrqStateChanged
                                                           : x86_sysreg_change::kNone};
  }
  return X86SysRegWriteResult{
      true, (old_cr8 != val) ? x86_sysreg_change::kIrqStateChanged : x86_sysreg_change::kNone};
}

uint64_t X86SysRegBank::Dr(size_t idx) const noexcept {
  if (idx >= dr_.size()) {
    return 0ULL;
  }
  // `DR4`/`DR5` alias `DR6`/`DR7` when `CR4.DE == 0`.
  if (idx == 4U || idx == 5U) {
    return dr_[idx + 2U];
  }
  return dr_[idx];
}

bool X86SysRegBank::WriteDr(size_t idx, uint64_t val) noexcept {
  return WriteDrWithChanges(idx, val).ok;
}

X86SysRegWriteResult X86SysRegBank::WriteDrWithChanges(size_t idx, uint64_t val) noexcept {
  if (idx >= dr_.size()) {
    return X86SysRegWriteResult{false, x86_sysreg_change::kNone};
  }
  // `DR4`/`DR5` alias `DR6`/`DR7` when `CR4.DE == 0` (when `CR4.DE == 1`,
  // `HelperX86ReadDr`/`HelperX86WriteDr` raise `#UD` before reaching here).
  if (idx == 4U || idx == 5U) {
    idx += 2U;
  }
  if (idx == 6U) {
    if ((val >> 32) != 0ULL) {
      return X86SysRegWriteResult{false, x86_sysreg_change::kNone};
    }
    dr_[6] = (val & kX86Dr6WritableMask) | kX86Dr6FixedOneMask;
    return X86SysRegWriteResult{true, x86_sysreg_change::kNone};
  }
  if (idx == 7U) {
    if ((val >> 32) != 0ULL) {
      return X86SysRegWriteResult{false, x86_sysreg_change::kNone};
    }
    const uint64_t next = (val & kX86Dr7WritableMask) | kX86Dr7FixedOneMask;
    const bool changed = (dr_[7] != next);
    dr_[7] = next;
    if (changed) {
      debug_unit_.Rebuild(dr_, (cr4_ & kX86Cr4De) != 0ULL);
      return X86SysRegWriteResult{true, x86_sysreg_change::kDebugChanged};
    }
    return X86SysRegWriteResult{true, x86_sysreg_change::kNone};
  }

  const bool changed = (dr_[idx] != val);
  dr_[idx] = val;
  if (changed) {
    debug_unit_.Rebuild(dr_, (cr4_ & kX86Cr4De) != 0ULL);
    return X86SysRegWriteResult{true, x86_sysreg_change::kDebugChanged};
  }
  return X86SysRegWriteResult{true, x86_sysreg_change::kNone};
}

void X86SysRegBank::LatchDr6Bits(uint64_t new_bits) noexcept {
  dr_[6] = (dr_[6] | kX86Dr6FixedOneMask | (new_bits & kX86Dr6WritableMask)) & ~kX86Dr6FixedZeroBit;
}

void X86SysRegBank::ClearDr7Gd() noexcept {
  dr_[7] &= ~kX86Dr7Gd;
}

void X86SysRegBank::SetSeg(X86Seg seg, const X86SegDesc& desc) noexcept {
  const auto idx = static_cast<size_t>(seg);
  if (idx < segs_.size()) {
    segs_[idx] = desc;
  }
}

X86ExecMode X86SysRegBank::ExecMode() const noexcept {
  const uint32_t cs_flags = segs_[static_cast<size_t>(X86Seg::CS)].flags;
  if ((efer_ & kX86EferLma) != 0ULL) {
    if ((cs_flags & x86_seg_flag::kL) != 0U) {
      return X86ExecMode::LONG_64;
    }
    return ((cs_flags & x86_seg_flag::kDb) != 0U) ? X86ExecMode::PROT_32 : X86ExecMode::REAL_16;
  }
  if ((cr0_ & kX86Cr0Pe) == 0ULL) {
    return X86ExecMode::REAL_16;
  }
  return ((cs_flags & x86_seg_flag::kDb) != 0U) ? X86ExecMode::PROT_32 : X86ExecMode::REAL_16;
}

uint64_t X86SysRegBank::ApicBase() const noexcept {
  return (apic_target_ != nullptr) ? apic_target_->ReadApicBase() : apic_base_;
}

bool X86SysRegBank::ReadMsr(uint32_t msr, const CpuState& cpu, uint64_t& val_out) const noexcept {
  switch (msr) {
    case kX86MsrPlatformId:
      // Synthetic virtual platform ID 0 (read-only).
      val_out = 0ULL;
      return true;
    case kX86MsrApicBase:
      val_out = ApicBase();
      return true;
    case kX86MsrTscAdjust:
      val_out = tsc_adjust_;
      return true;
    case kX86MsrBiosSignId:
      // Report a clean synthetic microcode revision (`0xF0` in EDX, `>= 0x52`)
      // so Linux does not disable `TSC_DEADLINE` due to Kaby Lake errata.
      val_out = uint64_t{0xF0U} << 32;
      return true;
    case kX86MsrMtrrCap:
      // Advertise 0 variable MTRR ranges and no fixed-range MTRRs.
      val_out = 0ULL;
      return true;
    case kX86MsrSysenterCs:
      val_out = sysenter_cs_;
      return true;
    case kX86MsrSysenterEsp:
      val_out = sysenter_esp_;
      return true;
    case kX86MsrSysenterEip:
      val_out = sysenter_eip_;
      return true;
    case kX86MsrMiscEnable:
      val_out = misc_enable_;
      return true;
    case kX86MsrDebugCtl:
      // `IA32_DEBUGCTL`: LBR/BTF/BTS/TR extensions are not implemented.
      val_out = 0ULL;
      return true;
    case kX86MsrPat:
      val_out = pat_;
      return true;
    case kX86MsrMtrrDefType:
      val_out = mtrr_def_type_;
      return true;
    case kX86MsrTscDeadline:
      if (!features_.tsc_deadline) {
        return false;
      }
      val_out = (apic_target_ != nullptr) ? apic_target_->ReadTscDeadline() : 0ULL;
      return true;
    case kX86MsrEfer:
      val_out = efer_;
      return true;
    case kX86MsrStar:
      val_out = star_;
      return true;
    case kX86MsrLstar:
      val_out = lstar_;
      return true;
    case kX86MsrCstar:
      val_out = cstar_;
      return true;
    case kX86MsrSfmask:
      val_out = sfmask_;
      return true;
    case kX86MsrFsBase:
      val_out = X86FsBase(cpu);
      return true;
    case kX86MsrGsBase:
      val_out = X86GsBase(cpu);
      return true;
    case kX86MsrKernelGsBase:
      val_out = kernel_gs_base_;
      return true;
    case kX86MsrTscAux:
      val_out = tsc_aux_;
      return true;
    default:
      return false;
  }
}

bool X86SysRegBank::WriteMsr(uint32_t msr, uint64_t val, CpuState& cpu,
                             uint32_t& change_out) noexcept {
  change_out = x86_sysreg_change::kNone;

  switch (msr) {
    case kX86MsrPlatformId:
      // `IA32_PLATFORM_ID` is read-only.
      return false;

    case kX86MsrApicBase: {
      // Bits [63:40], [10:9] (x2APIC disabled), and [7:0] are reserved.
      constexpr uint64_t kApicBaseReserved = ~kMaxPhysAddrMask | (uint64_t{3} << 9) | 0xFFULL;
      if ((val & kApicBaseReserved) != 0ULL) {
        return false;
      }
      const uint64_t old_val = ApicBase();
      apic_base_ = val;
      if (apic_target_ != nullptr) {
        apic_target_->WriteApicBase(val);
      }
      if (old_val != val) {
        change_out |= x86_sysreg_change::kIrqStateChanged;
        // Relocating or toggling `IA32_APIC_BASE` can shadow or expose a DRAM
        // page; flush cached SoftTLB entries so reads/writes cannot bypass xAPIC.
        constexpr uint64_t kApicRelocMask = (~kPageMask & kMaxPhysAddrMask) | kApicBaseEnable;
        if (((old_val ^ val) & kApicRelocMask) != 0ULL) {
          change_out |= x86_sysreg_change::kTlbFlushAll;
        }
      }
      return true;
    }

    case kX86MsrTscAdjust:
      tsc_adjust_ = val;
      change_out = x86_sysreg_change::kTimerChanged;
      return true;

    case kX86MsrBiosSignId:
      // Writing `0` (or any value) before `CPUID` clears the hardware buffer on
      // Intel CPUs; accept silently as a no-op.
      return true;

    case kX86MsrMtrrCap:
      // `IA32_MTRRCAP` is read-only.
      return false;

    case kX86MsrSysenterCs:
      if ((val >> 32) != 0ULL) {
        return false;
      }
      sysenter_cs_ = val;
      return true;

    case kX86MsrSysenterEsp:
      if (!IsCanonicalX86Addr(val)) {
        return false;
      }
      sysenter_esp_ = val;
      return true;

    case kX86MsrSysenterEip:
      if (!IsCanonicalX86Addr(val)) {
        return false;
      }
      sysenter_eip_ = val;
      return true;

    case kX86MsrMiscEnable:
      misc_enable_ = val;
      return true;

    case kX86MsrDebugCtl:
      // Accept clearing `IA32_DEBUGCTL` to `0`; reject unsupported non-zero bits.
      return val == 0ULL;

    case kX86MsrPat:
      if (!IsValidPatValue(val)) {
        return false;
      }
      if (pat_ != val) {
        pat_ = val;
        change_out = x86_sysreg_change::kTlbFlushAll;
      }
      return true;

    case kX86MsrMtrrDefType: {
      // Bits [63:12] and [9:8] are reserved; valid default memory types are
      // UC(0), WC(1), WT(4), WP(5), and WB(6) (Intel SDM Vol. 3A §11.11.2.1).
      const uint64_t mem_type = val & 0xFFULL;
      const bool valid_type = (mem_type == 0ULL || mem_type == 1ULL || mem_type == 4ULL ||
                               mem_type == 5ULL || mem_type == 6ULL);
      if ((val & ~0x0CFFULL) != 0ULL || !valid_type) {
        return false;
      }
      mtrr_def_type_ = val;
      return true;
    }

    case kX86MsrTscDeadline:
      if (!features_.tsc_deadline) {
        return false;
      }
      if (apic_target_ != nullptr) {
        apic_target_->WriteTscDeadline(val);
      }
      change_out = x86_sysreg_change::kTimerChanged;
      return true;

    case kX86MsrEfer: {
      if ((val & ~kEferKnownMask) != 0ULL) {
        return false;
      }
      // `IA32_EFER.LME` cannot be toggled while paging is active (`CR0.PG == 1`).
      if (((cr0_ & kX86Cr0Pg) != 0ULL) && (((val ^ efer_) & kX86EferLme) != 0ULL)) {
        return false;
      }
      // `IA32_EFER.LMA` is read-only hardware state derived from `LME` and `CR0.PG`.
      const uint64_t next_efer = (val & ~kX86EferLma) | (efer_ & kX86EferLma);
      const uint64_t diff = efer_ ^ next_efer;
      efer_ = next_efer;
      if ((diff & kX86EferNxe) != 0ULL) {
        change_out |= x86_sysreg_change::kTlbFlushAll;
      }
      if ((diff & kX86EferLme) != 0ULL) {
        change_out |= x86_sysreg_change::kSpecFlagsChanged;
      }
      return true;
    }

    case kX86MsrStar:
      star_ = val;
      return true;

    case kX86MsrLstar:
      if (!IsCanonicalX86Addr(val)) {
        return false;
      }
      lstar_ = val;
      return true;

    case kX86MsrCstar:
      if (!IsCanonicalX86Addr(val)) {
        return false;
      }
      cstar_ = val;
      return true;

    case kX86MsrSfmask:
      if ((val >> 32) != 0ULL) {
        return false;
      }
      sfmask_ = val;
      return true;

    case kX86MsrFsBase:
      if (!IsCanonicalX86Addr(val)) {
        return false;
      }
      X86FsBase(cpu) = val;
      return true;

    case kX86MsrGsBase:
      if (!IsCanonicalX86Addr(val)) {
        return false;
      }
      X86GsBase(cpu) = val;
      return true;

    case kX86MsrKernelGsBase:
      if (!IsCanonicalX86Addr(val)) {
        return false;
      }
      kernel_gs_base_ = val;
      return true;

    case kX86MsrTscAux:
      if ((val >> 32) != 0ULL) {
        return false;
      }
      tsc_aux_ = val;
      return true;

    default:
      return false;
  }
}

void X86SysRegBank::SwapGs(CpuState& cpu) noexcept {
  std::swap(X86GsBase(cpu), kernel_gs_base_);
}

X86CpuidResult X86SysRegBank::ExecuteCpuid(uint32_t leaf, uint32_t subleaf) const noexcept {
  X86CpuidResult res{};
  switch (leaf) {
    case 0x00U:
      res.eax = 0x16U;
      res.ebx = PackAscii4('G', 'e', 'n', 'u');
      res.edx = PackAscii4('i', 'n', 'e', 'I');
      res.ecx = PackAscii4('n', 't', 'e', 'l');
      return res;

    case 0x01U: {
      // Family 6, Model 0x8E, Stepping 9; CLFLUSH line = 64 B (`8 * 8`).
      res.eax = 0x0008'06E9U;
      const uint32_t max_logical_ids =
          (num_cpus_ > 1U) ? std::bit_ceil(std::min<uint32_t>(num_cpus_, 128U)) : 1U;
      res.ebx = ((cpu_id_ & 0xFFU) << 24) | (max_logical_ids << 16) | (8U << 8);
      if (features_.sse3) {
        res.ecx |= uint32_t{1} << 0;
      }
      if (features_.ssse3) {
        res.ecx |= uint32_t{1} << 9;
      }
      if (features_.cmpxchg16b) {
        res.ecx |= uint32_t{1} << 13;
      }
      if (features_.sse4_1) {
        res.ecx |= uint32_t{1} << 19;
      }
      if (features_.sse4_2) {
        res.ecx |= uint32_t{1} << 20;
      }
      if (features_.popcnt) {
        res.ecx |= uint32_t{1} << 23;
      }
      if (features_.tsc_deadline) {
        res.ecx |= uint32_t{1} << 24;
      }
      // Advertise hypervisor presence (`CPUID.01H:ECX[31]`) so guest kernels
      // skip bare-metal model-specific uncore/PMU MSR probing.
      res.ecx |= uint32_t{1} << 31;

      if (features_.x87) {
        res.edx |= uint32_t{1} << 0;
      }
      // Architectural baseline bits: DE, PSE, TSC, MSR, PAE, CX8, APIC, PGE, CMOV, PAT, CLFSH,
      // FXSR.
      res.edx |= (uint32_t{1} << 2) | (uint32_t{1} << 3) | (uint32_t{1} << 4) | (uint32_t{1} << 5) |
                 (uint32_t{1} << 6) | (uint32_t{1} << 8) | (uint32_t{1} << 9) |
                 (uint32_t{1} << 13) | (uint32_t{1} << 15) | (uint32_t{1} << 16) |
                 (uint32_t{1} << 19) | (uint32_t{1} << 24);
      if (features_.mmx) {
        res.edx |= uint32_t{1} << 23;
      }
      if (features_.sse) {
        res.edx |= uint32_t{1} << 25;
      }
      if (features_.sse2) {
        res.edx |= uint32_t{1} << 26;
      }
      if (num_cpus_ > 1U) {
        res.edx |= uint32_t{1} << 28;  // HTT: multi-logical-processor package.
      }
      return res;
    }

    case 0x07U:
      if (subleaf == 0U) {
        res.eax = 0U;
        if (features_.fsgsbase) {
          res.ebx |= uint32_t{1} << 0;
        }
        if (features_.smep) {
          res.ebx |= uint32_t{1} << 7;
        }
        if (features_.erms) {
          res.ebx |= uint32_t{1} << 9;
        }
        if (features_.smap) {
          res.ebx |= uint32_t{1} << 20;
        }
      }
      return res;

    case 0x0BU:
      res.edx = cpu_id_;
      if (subleaf == 0U) {
        res.ebx = 1U;
        res.ecx = (1U << 8) | 0U;  // Level type 1 = SMT.
      } else if (subleaf == 1U) {
        const uint32_t logical_count = std::max(1U, num_cpus_);
        // Bit shift to extract the package ID from the APIC ID (`ceil(log2(logical_count))`).
        res.eax = static_cast<uint32_t>(std::bit_width(logical_count - 1U));
        res.ebx = logical_count;
        res.ecx = (2U << 8) | 1U;  // Level type 2 = Core.
      } else {
        res.ecx = subleaf & 0xFFU;
      }
      return res;

    case 0x15U:
      // 1,000 MHz core crystal clock * 1 / 1 = 1,000 MHz invariant TSC, aligned
      // 1:1 with `X86ApicController`'s 1,000 MHz legacy LAPIC timer counter so
      // TSC, APIC timer, and `acpi_pm` never exhibit clocksource watchdog skew.
      res.eax = 1U;
      res.ebx = 1U;
      res.ecx = 1'000'000'000U;
      res.edx = 0U;
      return res;

    case 0x16U:
      res.eax = 1000U;  // Base frequency (MHz).
      res.ebx = 1000U;  // Max frequency (MHz).
      res.ecx = 1000U;  // Bus frequency (MHz, matches crystal clock).
      res.edx = 0U;
      return res;

    case 0x4000'0000U:
      // Standard hypervisor identification leaf (`"PrismVMM\0\0\0\0"`).
      res.eax = 0x4000'0000U;
      res.ebx = PackAscii4('P', 'r', 'i', 's');
      res.ecx = PackAscii4('m', 'V', 'M', 'M');
      res.edx = 0U;
      return res;

    case 0x8000'0000U:
      res.eax = 0x8000'0008U;
      return res;

    case 0x8000'0001U:
      if (features_.lahf_lm) {
        res.ecx |= uint32_t{1} << 0;
      }
      // SYSCALL/SYSRET (11), NX (20), Long Mode (29).
      res.edx |= (uint32_t{1} << 11) | (uint32_t{1} << 20) | (uint32_t{1} << 29);
      if (features_.pdpe1gb) {
        res.edx |= uint32_t{1} << 26;
      }
      if (features_.rdtscp) {
        res.edx |= uint32_t{1} << 27;
      }
      return res;

    case 0x8000'0002U:
    case 0x8000'0003U:
    case 0x8000'0004U:
      return BrandStringLeaf(leaf - 0x8000'0002U);

    case 0x8000'0007U:
      if (features_.invariant_tsc) {
        res.edx |= uint32_t{1} << 8;
      }
      return res;

    case 0x8000'0008U:
      res.eax = (kVirtAddrBits << 8) | kPhysAddrBits;
      return res;

    default:
      return res;
  }
}

X86TbSpecFlags X86SysRegBank::CaptureSpecFlags(const CpuState& /*cpu*/, bool is_straddle,
                                               bool allow_pcrel,
                                               uint8_t isa_profile) const noexcept {
  X86TbSpecFlags flags{};
  flags.cpl = static_cast<uint8_t>((cpl_ != 0U) ? 1U : 0U);
  flags.mode = ExecMode();
  flags.pg = (cr0_ & kX86Cr0Pg) != 0ULL;
  flags.sse_en = ((cr0_ & kX86Cr0Em) == 0ULL) && ((cr4_ & kX86Cr4Osfxsr) != 0ULL);
  flags.fsgsbase_en = (cr4_ & kX86Cr4Fsgsbase) != 0ULL;
  // Gate `pcrel` strictly on `LONG_64` so `READ_PC_PAGE_BASE` can never alias across
  // non-64 `CS.base` values (including IA-32e Compatibility Mode at CPL 3 with PG = 1).
  flags.pcrel = allow_pcrel && (flags.mode == X86ExecMode::LONG_64);
  flags.fp_ts = (cr0_ & kX86Cr0Ts) != 0ULL;
  flags.fp_em = (cr0_ & kX86Cr0Em) != 0ULL;
  flags.fp_mp = (cr0_ & kX86Cr0Mp) != 0ULL;
  flags.osfxsr = (cr4_ & kX86Cr4Osfxsr) != 0ULL;
  flags.isa_profile = isa_profile;
  flags.straddle = is_straddle;
  return flags;
}

}  // namespace prism
