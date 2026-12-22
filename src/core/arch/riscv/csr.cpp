// =============================================================================
// core/arch/riscv/csr.cpp — Architectural RISC-V CSR Bank Implementation
// =============================================================================
//
// Implements `CsrBank` lifecycle, custom CSR overlay registration, privilege/
// ISA/dynamic-gate checked dispatch (backed by `csr_table.cpp`), timer/IRQ/
// CMO/FP state helpers, and PMP/`Sdtrig` sub-unit delegations.
// =============================================================================

#include "core/arch/riscv/csr.hpp"
#include "core/arch/riscv/csr_internal.hpp"

#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <utility>
#include <vector>

namespace prism {

CsrBank::CsrBank(const IsaConfig& isa) : isa_(isa), misa_(isa.MisaValue()) {
  Reset();
}

void CsrBank::Reset() noexcept {
  // Restore M-mode privilege and RV64 `UXL = 2` / `SXL = 2` in `mstatus` for
  // implemented modes while clearing all dynamic interrupt, trap, PMP, and
  // trigger state.
  priv_ = PrivMode::MACHINE;
  mstatus_ = 0ULL;
  if (isa_.HasUser()) {
    mstatus_ |= uint64_t{2} << csr::kMstatusUxlShift;
  } else {
    // On M-only configurations (`!HasUser()`), `MPP = 0` is illegal; initialize
    // `MPP` to the lowest (and only) implemented privilege mode (`MACHINE`).
    mstatus_ |= static_cast<uint64_t>(PrivMode::MACHINE) << csr::kMstatusMppShift;
  }
  if (isa_.HasSupervisor()) {
    mstatus_ |= uint64_t{2} << csr::kMstatusSxlShift;
  }

  medeleg_ = 0ULL;
  mideleg_ = 0ULL;
  mvien_ = 0ULL;
  mvip_ = 0ULL;
  vsie_ = 0ULL;
  mie_ = 0ULL;
  mtvec_ = 0ULL;
  mcounteren_ = 0ULL;
  menvcfg_ = 0ULL;
  mscratch_ = 0ULL;
  mepc_ = 0ULL;
  mcause_ = 0ULL;
  mtval_ = 0ULL;
  mip_ = 0ULL;
  hw_irq_pending_ = 0ULL;
  miselect_ = 0ULL;
  mcycle_offset_ = 0ULL;

  stvec_ = 0ULL;
  scounteren_ = 0ULL;
  senvcfg_ = 0ULL;
  sscratch_ = 0ULL;
  sepc_ = 0ULL;
  scause_ = 0ULL;
  stval_ = 0ULL;
  stimecmp_ = 0ULL;
  siselect_ = 0ULL;
  satp_ = 0ULL;

  pmp_.Reset();
  triggers_.Reset();
}

std::span<const CsrMeta> CsrBank::BuiltinCsrs() noexcept {
  return csr_detail::AllBuiltinCsrMetas();
}

Status CsrBank::RegisterCsr(CsrDescriptor desc) {
  if (desc.addr >= kCsrSpaceSize) {
    return Status::Error(ErrorCode::INVALID_ARGUMENT,
                         "CSR address must be a 12-bit value (< 4096)");
  }

  // Normalize null CSR names so `ImplementedCsrs()` callers can safely assume
  // every entry carries a valid non-null C-string.
  if (desc.name == nullptr) {
    desc.name = "";
  }

  for (CsrDescriptor& existing : custom_descriptors_) {
    if (existing.addr == desc.addr) {
      existing = std::move(desc);
      return Status::Ok();
    }
  }

  custom_descriptors_.push_back(std::move(desc));
  return Status::Ok();
}

const CsrDescriptor* CsrBank::FindCustomDescriptor(uint16_t addr) const noexcept {
  if (custom_descriptors_.empty()) {
    return nullptr;
  }

  for (const CsrDescriptor& desc : custom_descriptors_) {
    if (desc.addr == addr) {
      return &desc;
    }
  }

  return nullptr;
}

bool CsrBank::IsImplemented(uint16_t addr) const noexcept {
  if (addr >= kCsrSpaceSize) {
    return false;
  }

  if (const CsrDescriptor* custom = FindCustomDescriptor(addr); custom != nullptr) {
    return !custom->required_ext.has_value() || isa_.Has(*custom->required_ext);
  }

  const csr_detail::BuiltinCsrEntry* entry = csr_detail::LookupBuiltinCsr(addr);
  if (entry == nullptr) {
    return false;
  }

  return IsImplementedForIsa(entry->meta, isa_);
}

std::vector<CsrMeta> CsrBank::ImplementedCsrs() const {
  const std::span<const CsrMeta> builtin_metas = csr_detail::AllBuiltinCsrMetas();
  std::vector<CsrMeta> result;
  result.reserve(builtin_metas.size() + custom_descriptors_.size());

  // Emit all ISA-enabled built-in CSRs in declaration order, substituting any
  // custom overlay registered at the same address in place to prevent duplicates.
  for (const CsrMeta& meta : builtin_metas) {
    if (const CsrDescriptor* custom = FindCustomDescriptor(meta.addr); custom != nullptr) {
      if (!custom->required_ext.has_value() || isa_.Has(*custom->required_ext)) {
        result.push_back(CsrMeta{
            .addr = custom->addr,
            .name = custom->name,
            .min_priv = custom->min_priv,
            .read_only = custom->read_only,
            .required_ext = custom->required_ext,
        });
      }
      continue;
    }

    if (IsImplementedForIsa(meta, isa_)) {
      result.push_back(meta);
    }
  }

  // Append any custom CSRs registered at non-builtin addresses.
  if (!custom_descriptors_.empty()) {
    for (const CsrDescriptor& desc : custom_descriptors_) {
      if (csr_detail::LookupBuiltinCsr(desc.addr) != nullptr) {
        continue;
      }
      if (!desc.required_ext.has_value() || isa_.Has(*desc.required_ext)) {
        result.push_back(CsrMeta{
            .addr = desc.addr,
            .name = desc.name,
            .min_priv = desc.min_priv,
            .read_only = desc.read_only,
            .required_ext = desc.required_ext,
        });
      }
    }
  }

  return result;
}

bool CsrBank::CanAccess(const CsrDescriptor& desc, const CpuState& cpu) const noexcept {
  if (static_cast<uint8_t>(priv_) < static_cast<uint8_t>(desc.min_priv)) {
    return false;
  }

  if (desc.required_ext.has_value() && !isa_.Has(*desc.required_ext)) {
    return false;
  }

  if (desc.can_access && !desc.can_access(*this, cpu)) {
    return false;
  }

  return true;
}

uint8_t CsrBank::InvokeWrite(const CsrDescriptor& desc, CpuState& cpu, uint64_t val) {
  if (desc.write_with_changes) {
    return static_cast<uint8_t>(desc.write_changes | desc.write_with_changes(*this, cpu, val));
  }

  desc.write(*this, cpu, val);
  return desc.write_changes;
}

CsrResult CsrBank::Read(uint16_t addr, const CpuState& cpu) const {
  if (addr >= kCsrSpaceSize) {
    return CsrResult{false, 0};
  }

  if (const CsrDescriptor* custom = FindCustomDescriptor(addr); custom != nullptr) {
    if (!custom->read || !CanAccess(*custom, cpu)) {
      return CsrResult{false, 0};
    }
    return CsrResult{true, custom->read(*this, cpu)};
  }

  const csr_detail::BuiltinCsrEntry* entry = csr_detail::LookupBuiltinCsr(addr);
  if (entry == nullptr) {
    return CsrResult{false, 0};
  }

  if (!IsImplementedForIsa(entry->meta, isa_)) {
    return CsrResult{false, 0};
  }
  if (static_cast<uint8_t>(priv_) < static_cast<uint8_t>(entry->meta.min_priv)) {
    return CsrResult{false, 0};
  }
  if (entry->can_access != nullptr && !entry->can_access(*this, cpu, addr)) {
    return CsrResult{false, 0};
  }

  return CsrResult{true, entry->read(*this, cpu, addr)};
}

CsrWriteResult CsrBank::WriteWithChanges(uint16_t addr, CpuState& cpu, uint64_t val) {
  if (addr >= kCsrSpaceSize) {
    return CsrWriteResult{false, csr_change::kNone};
  }

  if (const CsrDescriptor* custom = FindCustomDescriptor(addr); custom != nullptr) {
    const bool has_writer = custom->write || custom->write_with_changes;
    if (custom->read_only || !has_writer || !CanAccess(*custom, cpu)) {
      return CsrWriteResult{false, csr_change::kNone};
    }
    return CsrWriteResult{true, InvokeWrite(*custom, cpu, val)};
  }

  const csr_detail::BuiltinCsrEntry* entry = csr_detail::LookupBuiltinCsr(addr);
  if (entry == nullptr) {
    return CsrWriteResult{false, csr_change::kNone};
  }

  if (entry->meta.read_only || !IsImplementedForIsa(entry->meta, isa_)) {
    return CsrWriteResult{false, csr_change::kNone};
  }
  if (static_cast<uint8_t>(priv_) < static_cast<uint8_t>(entry->meta.min_priv)) {
    return CsrWriteResult{false, csr_change::kNone};
  }
  if (entry->can_access != nullptr && !entry->can_access(*this, cpu, addr)) {
    return CsrWriteResult{false, csr_change::kNone};
  }

  // Architectural writes to `mtopei`/`stopei` atomically claim the top pending
  // IMSIC external interrupt (while `DebugWriteWithChanges` stays non-destructive).
  if ((addr == csr::kMtopei || addr == csr::kStopei) && imsic_target_ != nullptr) {
    (void)imsic_target_->ClaimTopei(addr == csr::kMtopei);
    return CsrWriteResult{true, csr_change::kInterruptOrTrapCtrl};
  }

  const uint8_t dynamic_changes = entry->write(*this, cpu, addr, val);
  return CsrWriteResult{true, static_cast<uint8_t>(entry->write_changes | dynamic_changes)};
}

CsrResult CsrBank::AccessTopei(uint16_t addr, const CpuState&, bool perform_claim) {
  if (addr != csr::kMtopei && addr != csr::kStopei) {
    return CsrResult{false, 0ULL};
  }

  const csr_detail::BuiltinCsrEntry* entry = csr_detail::LookupBuiltinCsr(addr);
  if (entry == nullptr) {
    return CsrResult{false, 0ULL};
  }

  if (!IsImplementedForIsa(entry->meta, isa_) ||
      static_cast<uint8_t>(priv_) < static_cast<uint8_t>(entry->meta.min_priv) ||
      imsic_target_ == nullptr) {
    return CsrResult{false, 0ULL};
  }

  const bool is_m = (addr == csr::kMtopei);
  const uint64_t val =
      perform_claim ? imsic_target_->ClaimTopei(is_m) : imsic_target_->ReadTopei(is_m);
  return CsrResult{true, val};
}

bool CsrBank::Write(uint16_t addr, CpuState& cpu, uint64_t val, bool& context_changed) {
  const CsrWriteResult res = WriteWithChanges(addr, cpu, val);
  context_changed = (res.changes & csr_change::kContextChangedMask) != 0U;
  return res.ok;
}

CsrResult CsrBank::DebugRead(uint16_t addr, const CpuState& cpu) const {
  if (addr >= kCsrSpaceSize) {
    return CsrResult{false, 0};
  }

  if (const CsrDescriptor* custom = FindCustomDescriptor(addr); custom != nullptr) {
    if (!custom->read) {
      return CsrResult{false, 0};
    }
    if (custom->required_ext.has_value() && !isa_.Has(*custom->required_ext)) {
      return CsrResult{false, 0};
    }
    return CsrResult{true, custom->read(*this, cpu)};
  }

  const csr_detail::BuiltinCsrEntry* entry = csr_detail::LookupBuiltinCsr(addr);
  if (entry == nullptr) {
    return CsrResult{false, 0};
  }

  if (!IsImplementedForIsa(entry->meta, isa_)) {
    return CsrResult{false, 0};
  }

  return CsrResult{true, entry->read(*this, cpu, addr)};
}

CsrWriteResult CsrBank::DebugWriteWithChanges(uint16_t addr, CpuState& cpu, uint64_t val) {
  if (addr >= kCsrSpaceSize) {
    return CsrWriteResult{false, csr_change::kNone};
  }

  if (const CsrDescriptor* custom = FindCustomDescriptor(addr); custom != nullptr) {
    const bool has_writer = custom->write || custom->write_with_changes;
    if (custom->read_only || !has_writer) {
      return CsrWriteResult{false, csr_change::kNone};
    }
    if (custom->required_ext.has_value() && !isa_.Has(*custom->required_ext)) {
      return CsrWriteResult{false, csr_change::kNone};
    }
    return CsrWriteResult{true, InvokeWrite(*custom, cpu, val)};
  }

  const csr_detail::BuiltinCsrEntry* entry = csr_detail::LookupBuiltinCsr(addr);
  if (entry == nullptr) {
    return CsrWriteResult{false, csr_change::kNone};
  }

  if (entry->meta.read_only || !IsImplementedForIsa(entry->meta, isa_)) {
    return CsrWriteResult{false, csr_change::kNone};
  }

  const uint8_t dynamic_changes = entry->write(*this, cpu, addr, val);
  return CsrWriteResult{true, static_cast<uint8_t>(entry->write_changes | dynamic_changes)};
}

bool CsrBank::DebugWrite(uint16_t addr, CpuState& cpu, uint64_t val, bool& context_changed) {
  const CsrWriteResult res = DebugWriteWithChanges(addr, cpu, val);
  context_changed = (res.changes & csr_change::kContextChangedMask) != 0U;
  return res.ok;
}

void CsrBank::SetMtimeSource(std::function<uint64_t()> fn) {
  mtime_source_ = std::move(fn);
}

void CsrBank::SetIrqBits(uint64_t mask, bool asserted) {
  if (asserted) {
    hw_irq_pending_ |= mask;
  } else {
    hw_irq_pending_ &= ~mask;
  }
}

uint64_t CsrBank::ReadMtime() const {
  return mtime_source_ ? mtime_source_() : 0ULL;
}

bool CsrBank::SstcTimerActive() const noexcept {
  return isa_.Has(IsaExt::SSTC) && (menvcfg_ & csr::kMenvcfgStce) != 0;
}

bool CsrBank::CanExecuteCboZero(PrivMode priv) const noexcept {
  if (!isa_.Has(IsaExt::ZICBOZ)) {
    return false;
  }

  if (priv == PrivMode::MACHINE) {
    return true;
  }
  if (priv == PrivMode::SUPERVISOR) {
    return (menvcfg_ & csr::kEnvcfgCbze) != 0ULL;
  }

  return ((menvcfg_ & senvcfg_) & csr::kEnvcfgCbze) != 0ULL;
}

bool CsrBank::CanExecuteCboCleanFlush(PrivMode priv) const noexcept {
  if (!isa_.Has(IsaExt::ZICBOM)) {
    return false;
  }

  if (priv == PrivMode::MACHINE) {
    return true;
  }
  if (priv == PrivMode::SUPERVISOR) {
    return (menvcfg_ & csr::kEnvcfgCbcfe) != 0ULL;
  }

  return ((menvcfg_ & senvcfg_) & csr::kEnvcfgCbcfe) != 0ULL;
}

uint8_t CsrBank::EffectiveCboInvalMode(PrivMode priv) const noexcept {
  if (!isa_.Has(IsaExt::ZICBOM)) {
    return 0U;
  }

  if (priv == PrivMode::MACHINE) {
    return static_cast<uint8_t>(csr::kEnvcfgCbieInval);
  }

  const uint8_t m_cbie =
      static_cast<uint8_t>((menvcfg_ & csr::kEnvcfgCbieMask) >> csr::kEnvcfgCbieShift);
  if (priv == PrivMode::SUPERVISOR) {
    return m_cbie;
  }

  // U-mode requires BOTH `menvcfg.CBIE != 0` and `senvcfg.CBIE != 0`; if either
  // degrades `cbo.inval` to flush (`0b01`), the effective U-mode action is flush.
  const uint8_t s_cbie =
      static_cast<uint8_t>((senvcfg_ & csr::kEnvcfgCbieMask) >> csr::kEnvcfgCbieShift);
  if (m_cbie == 0U || s_cbie == 0U) {
    return 0U;
  }

  return (m_cbie == csr::kEnvcfgCbieFlush || s_cbie == csr::kEnvcfgCbieFlush)
             ? static_cast<uint8_t>(csr::kEnvcfgCbieFlush)
             : static_cast<uint8_t>(csr::kEnvcfgCbieInval);
}

uint64_t CsrBank::EffectiveMip() const {
  const bool sstc_active = SstcTimerActive();

  // When `Sstc` is active (`menvcfg.STCE == 1`), `STIP` (bit 5) is driven
  // purely by `mtime >= stimecmp` rather than software `mip.STIP`.
  const uint64_t sw_mip = sstc_active ? (mip_ & ~csr::kIrqStip) : mip_;

  // When an IMSIC is attached, drive `MEIP`/`SEIP` live from lock-free IMSIC
  // pending flags so `stopei` claims and self-MSI writes are instantaneously
  // reflected in `mip`/`sip`/`mtopi`/`stopi` within the same JIT slice.
  uint64_t hw = hw_irq_pending_;
  if (imsic_target_ != nullptr) {
    hw &= ~(csr::kIrqMeip | csr::kIrqSeip);
    if (imsic_target_->MeipPending()) {
      hw |= csr::kIrqMeip;
    }
    if (imsic_target_->SeipPending()) {
      hw |= csr::kIrqSeip;
    }
  }

  uint64_t mip = sw_mip | hw;
  if (sstc_active && stimecmp_ != std::numeric_limits<uint64_t>::max() &&
      ReadMtime() >= stimecmp_) {
    mip |= csr::kIrqStip;
  }

  return mip;
}

uint64_t CsrBank::EffectiveSipFromMip(uint64_t effective_mip) const noexcept {
  const uint64_t deleg_bits = effective_mip & mideleg_ & csr_detail::kSupervisorIrqMask;
  const uint64_t virt_bits = mvip_ & (~mideleg_) & mvien_ & csr_detail::kMvienWritableMask;
  return deleg_bits | virt_bits;
}

uint64_t CsrBank::EffectiveSip() const {
  return EffectiveSipFromMip(EffectiveMip());
}

uint64_t CsrBank::EffectiveSie() const noexcept {
  const uint64_t deleg_bits = mie_ & mideleg_ & csr_detail::kSupervisorIrqMask;
  const uint64_t virt_bits = vsie_ & (~mideleg_) & mvien_ & csr_detail::kMvienWritableMask;
  return deleg_bits | virt_bits;
}

uint64_t CsrBank::SoftwareSip() const noexcept {
  const uint64_t deleg_sw = mip_ & mideleg_ & csr::kIrqSsip;
  const uint64_t virt_sw = mvip_ & (~mideleg_) & mvien_ & csr::kIrqSsip;
  return deleg_sw | virt_sw;
}

uint64_t CsrBank::Sstatus() const noexcept {
  const uint64_t read_mask = csr_detail::kSstatusBaseReadMask |
                             (isa_.Has(IsaExt::F) ? (csr::kSstatusFsMask | csr::kSstatusSd) : 0ULL);
  return mstatus_ & read_mask;
}

bool CsrBank::MarkFsDirty() noexcept {
  if (!isa_.Has(IsaExt::F) || (mstatus_ & csr::kMstatusFsMask) == csr::kMstatusFsDirty) {
    return false;
  }

  mstatus_ = (mstatus_ & ~csr::kMstatusFsMask) | csr::kMstatusFsDirty | csr::kMstatusSd;
  return true;
}

uint8_t CsrBank::FsState() const noexcept {
  if (!isa_.Has(IsaExt::F)) {
    return 0U;
  }

  const uint64_t fs = mstatus_ & csr::kMstatusFsMask;
  if (fs == csr::kMstatusFsOff) {
    return 0U;
  }
  if (fs == csr::kMstatusFsDirty) {
    return 2U;
  }
  return 1U;
}

uint64_t CsrBank::ReadPmpCfg(uint16_t addr) const noexcept {
  return pmp_.ReadCfg(addr);
}

uint8_t CsrBank::WritePmpCfg(uint16_t addr, uint64_t val) noexcept {
  return pmp_.WriteCfg(addr, val) ? csr_change::kPmp : csr_change::kNone;
}

uint64_t CsrBank::ReadPmpAddr(uint16_t addr) const noexcept {
  return pmp_.ReadAddr(addr);
}

uint8_t CsrBank::WritePmpAddr(uint16_t addr, uint64_t val) noexcept {
  return pmp_.WriteAddr(addr, val) ? csr_change::kPmp : csr_change::kNone;
}

uint64_t CsrBank::ReadTselect() const noexcept {
  return triggers_.ReadTselect();
}

void CsrBank::WriteTselect(uint64_t val) noexcept {
  triggers_.WriteTselect(val);
}

uint64_t CsrBank::ReadTdata(uint16_t addr) const noexcept {
  return triggers_.ReadTdata(addr);
}

uint8_t CsrBank::WriteTdata(uint16_t addr, uint64_t val) noexcept {
  return triggers_.WriteTdata(addr, val, isa_) ? csr_change::kTriggers : csr_change::kNone;
}

uint64_t CsrBank::ReadTinfo() const noexcept {
  return TriggerUnit::ReadTinfo();
}

}  // namespace prism
