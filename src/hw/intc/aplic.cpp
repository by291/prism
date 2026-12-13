// =============================================================================
// hw/intc/aplic.cpp — RISC-V AIA APLIC Implementation (Direct + MSI + Delegation)
// =============================================================================

#include "hw/intc/aplic.hpp"

#include <algorithm>
#include <bit>
#include <cstdint>
#include <mutex>
#include <utility>
#include <vector>

namespace prism {
namespace {

constexpr uint32_t ByteSwap32(uint32_t v) noexcept {
  return ((v & 0x0000'00FFU) << 24U) | ((v & 0x0000'FF00U) << 8U) | ((v & 0x00FF'0000U) >> 8U) |
         ((v & 0xFF00'0000U) >> 24U);
}

// Packs `MsiAddrCfg` (`44 + 4 + 3 + 3 + 5 = 59` bits) into one atomic `uint64_t`.
constexpr uint64_t PackMsiAddrCfg(const Aplic::MsiAddrCfg& cfg) noexcept {
  return (cfg.base_ppn & 0x0FFF'FFFF'FFFFULL) | (static_cast<uint64_t>(cfg.lhxw & 0xFU) << 44U) |
         (static_cast<uint64_t>(cfg.hhxw & 0x7U) << 48U) |
         (static_cast<uint64_t>(cfg.lhxs & 0x7U) << 51U) |
         (static_cast<uint64_t>(cfg.hhxs & 0x1FU) << 54U);
}

constexpr Aplic::MsiAddrCfg UnpackMsiAddrCfg(uint64_t raw) noexcept {
  return Aplic::MsiAddrCfg{
      .base_ppn = raw & 0x0FFF'FFFF'FFFFULL,
      .lhxw = static_cast<uint8_t>((raw >> 44U) & 0xFU),
      .hhxw = static_cast<uint8_t>((raw >> 48U) & 0x7U),
      .lhxs = static_cast<uint8_t>((raw >> 51U) & 0x7U),
      .hhxs = static_cast<uint8_t>((raw >> 54U) & 0x1FU),
  };
}

// Computes target IMSIC physical address per RISC-V AIA Spec §4.9.1.
constexpr uint64_t ComputeMsiAddress(const Aplic::MsiAddrCfg& cfg, uint32_t hart_idx,
                                     uint32_t guest_idx) noexcept {
  const uint64_t h = (cfg.lhxw > 0U)
                         ? (static_cast<uint64_t>(hart_idx) & ((uint64_t{1} << cfg.lhxw) - 1ULL))
                         : 0ULL;
  const uint64_t g =
      (cfg.hhxw > 0U)
          ? ((static_cast<uint64_t>(hart_idx) >> cfg.lhxw) & ((uint64_t{1} << cfg.hhxw) - 1ULL))
          : 0ULL;
  const uint64_t ppn = cfg.base_ppn | (g << (static_cast<uint32_t>(cfg.hhxs) + 12U)) |
                       (h << cfg.lhxs) | static_cast<uint64_t>(guest_idx);
  return ppn << 12U;
}

constexpr uint8_t DefaultLhxwForHarts(uint32_t num_harts) noexcept {
  return (num_harts <= 1U) ? 0U : static_cast<uint8_t>(std::bit_width(num_harts - 1U));
}

constexpr uint8_t LegalizeSourceMode(uint32_t raw_sm) noexcept {
  const uint32_t sm = raw_sm & 0x7U;
  // Reserved values `2` and `3` WARL-legalize to `0` (`INACTIVE`) per AIA §4.5.3.
  if (sm == 2U || sm == 3U) {
    return static_cast<uint8_t>(Aplic::kSmInactive);
  }
  return static_cast<uint8_t>(sm);
}

}  // namespace

Aplic::Aplic(bool is_root, bool msi_supported, uint32_t num_harts, uint32_t num_sources,
             uint64_t default_imsic_m_base, uint64_t default_imsic_s_base)
    : is_root_(is_root),
      msi_supported_(msi_supported),
      num_harts_(std::clamp(num_harts, 1U, kMaxHarts)),
      num_sources_(std::clamp(num_sources, 1U, kMaxSources - 1U)),
      default_imsic_m_base_(default_imsic_m_base),
      default_imsic_s_base_(default_imsic_s_base) {
  Reset();
}

void Aplic::SetMsiWriteSink(std::function<void(uint64_t addr, uint32_t data)> sink) {
  std::lock_guard<std::mutex> lock(mu_);
  msi_write_sink_ = std::move(sink);
}

void Aplic::SetIrqWakeCallback(std::function<void()> cb) {
  std::lock_guard<std::mutex> lock(mu_);
  on_irq_wake_ = std::move(cb);
}

bool Aplic::HartPending(uint32_t hart_id) const noexcept {
  if (hart_id >= num_harts_) {
    return false;
  }
  return hart_pending_[hart_id].load(std::memory_order_acquire);
}

Aplic::MsiAddrCfg Aplic::EffectiveSMsiConfig() const noexcept {
  return UnpackMsiAddrCfg(packed_s_msi_cfg_.load(std::memory_order_acquire));
}

void Aplic::PublishSMsiConfigLocked() noexcept {
  packed_s_msi_cfg_.store(PackMsiAddrCfg(s_msi_cfg_), std::memory_order_release);
}

Aplic::MsiAddrCfg Aplic::ActiveMsiConfigLocked() const noexcept {
  if (is_root_) {
    return m_msi_cfg_;
  }
  if (parent_ != nullptr) {
    return parent_->EffectiveSMsiConfig();
  }
  return s_msi_cfg_;
}

bool Aplic::SourceActiveInDomainLocked(uint32_t irq) const noexcept {
  if (irq == 0U || irq > num_sources_) {
    return false;
  }
  if (is_root_) {
    return !delegated_to_child_[irq];
  }
  return delegated_from_parent_[irq];
}

bool Aplic::IsLevelModeLocked(uint32_t irq) const noexcept {
  const uint8_t sm = source_mode_[irq];
  return sm == kSmLevel1 || sm == kSmLevel0;
}

bool Aplic::RectifiedInputLocked(uint32_t irq) const noexcept {
  if (!SourceActiveInDomainLocked(irq)) {
    return false;
  }
  switch (source_mode_[irq]) {
    case kSmEdge1:
    case kSmLevel1:
      return raw_input_[irq];
    case kSmEdge0:
    case kSmLevel0:
      return !raw_input_[irq];
    default:
      // `INACTIVE` and `DETACHED` always have rectified input 0 (AIA §4.5.3).
      return false;
  }
}

void Aplic::QueueSourceMsiLocked(uint32_t irq, std::vector<PendingMsi>& out_msis) {
  if (!dm_ || !ie_ || !SourceActiveInDomainLocked(irq) || source_mode_[irq] == kSmInactive) {
    return;
  }
  if (!pending_[irq] || !enabled_[irq]) {
    return;
  }

  pending_[irq] = false;
  const uint32_t target = target_raw_[irq];
  const uint32_t hart_idx = (target >> 18U) & 0x3FFFU;
  const uint32_t guest_idx = (target >> 12U) & 0x3FU;
  const uint32_t eiid = target & 0x7FFU;

  const MsiAddrCfg cfg = ActiveMsiConfigLocked();
  const uint64_t msi_addr = ComputeMsiAddress(cfg, hart_idx, guest_idx);
  out_msis.push_back(PendingMsi{.addr = msi_addr, .data = eiid});
}

void Aplic::CollectDeliverableMsisLocked(std::vector<PendingMsi>& out_msis) {
  if (!dm_ || !ie_) {
    return;
  }
  for (uint32_t irq = 1U; irq <= num_sources_; ++irq) {
    if (pending_[irq] && enabled_[irq]) {
      QueueSourceMsiLocked(irq, out_msis);
    }
  }
}

uint32_t Aplic::ComputeIdcTopiLocked(uint32_t hart_id) const noexcept {
  if (dm_ || !ie_ || hart_id >= num_harts_) {
    return 0U;
  }

  const uint32_t threshold = idc_[hart_id].ithreshold;
  uint32_t best_src = 0U;
  uint32_t best_prio = 256U;

  for (uint32_t irq = 1U; irq <= num_sources_; ++irq) {
    if (!SourceActiveInDomainLocked(irq) || source_mode_[irq] == kSmInactive) {
      continue;
    }
    if (!pending_[irq] || !enabled_[irq]) {
      continue;
    }

    const uint32_t target = target_raw_[irq];
    const uint32_t target_hart = (target >> 18U) & 0x3FFFU;
    if (target_hart != hart_id) {
      continue;
    }

    uint32_t prio = target & 0xFFU;
    if (prio == 0U) {
      prio = 1U;
    }
    if (threshold != 0U && prio >= threshold) {
      continue;
    }

    // Smaller priority number wins; lowest source ID breaks ties (AIA §4.8.1).
    if (prio < best_prio) {
      best_prio = prio;
      best_src = irq;
    }
  }

  return (best_src != 0U) ? ((best_src << 16U) | best_prio) : 0ULL;
}

bool Aplic::RefreshDirectOutputsLocked() noexcept {
  bool any_rising = false;
  for (uint32_t h = 0U; h < num_harts_; ++h) {
    bool next = false;
    if (!dm_ && idc_[h].idelivery == 1U) {
      // Per AIA §4.8.1, `iforce` asserts the external IRQ even if `domaincfg.IE == 0`.
      next = (idc_[h].iforce != 0U) || (ie_ && ComputeIdcTopiLocked(h) != 0U);
    }
    const bool prev = hart_pending_[h].exchange(next, std::memory_order_acq_rel);
    if (!prev && next) {
      any_rising = true;
    }
  }
  return any_rising;
}

void Aplic::ApplyRawInputLocked(uint32_t irq, bool level, std::vector<PendingMsi>& out_msis,
                                bool& out_wake) {
  const bool old_rect = RectifiedInputLocked(irq);
  raw_input_[irq] = level;
  const bool new_rect = RectifiedInputLocked(irq);

  if (!SourceActiveInDomainLocked(irq) || source_mode_[irq] == kSmInactive ||
      source_mode_[irq] == kSmDetached) {
    return;
  }

  if (IsLevelModeLocked(irq)) {
    if (!dm_) {
      // Direct mode: level pending continuously tracks rectified input (AIA §4.5.6).
      pending_[irq] = new_rect;
    } else {
      // MSI mode: rising edge latches pending; falling edge clears pending.
      if (!old_rect && new_rect) {
        pending_[irq] = true;
        QueueSourceMsiLocked(irq, out_msis);
      } else if (!new_rect) {
        pending_[irq] = false;
      }
    }
  } else {
    // Edge-sensitive (`EDGE1` / `EDGE0`): rising edge of rectified input latches pending.
    if (!old_rect && new_rect) {
      pending_[irq] = true;
      if (dm_) {
        QueueSourceMsiLocked(irq, out_msis);
      }
    }
  }

  if (!dm_ && RefreshDirectOutputsLocked()) {
    out_wake = true;
  }
}

void Aplic::SetPendingLocked(uint32_t irq, bool allow_level_in_msi,
                             std::vector<PendingMsi>& out_msis, bool& out_wake) {
  if (!SourceActiveInDomainLocked(irq) || source_mode_[irq] == kSmInactive) {
    return;
  }

  if (IsLevelModeLocked(irq)) {
    // Per AIA §4.5.6: writes to `setip*` have no effect on level sources in
    // Direct mode, and in MSI mode set `pending` ONLY IF rectified input is 1
    // (the EOI re-trigger path used by Linux `aplic_msi_irq_eoi`).
    if (!dm_ || !allow_level_in_msi || !RectifiedInputLocked(irq)) {
      return;
    }
    pending_[irq] = true;
    QueueSourceMsiLocked(irq, out_msis);
    return;
  }

  pending_[irq] = true;
  if (dm_) {
    QueueSourceMsiLocked(irq, out_msis);
  } else if (RefreshDirectOutputsLocked()) {
    out_wake = true;
  }
}

void Aplic::ClearPendingLocked(uint32_t irq, bool& out_wake) {
  if (!SourceActiveInDomainLocked(irq) || source_mode_[irq] == kSmInactive) {
    return;
  }
  if (!dm_ && IsLevelModeLocked(irq)) {
    // Direct-mode level pending tracks live rectified input; `clrip` is ignored.
    return;
  }

  pending_[irq] = false;
  if (!dm_ && RefreshDirectOutputsLocked()) {
    out_wake = true;
  }
}

void Aplic::SetDelegationFromParentLocked(uint32_t irq, bool delegated, bool current_raw_level,
                                          std::vector<PendingMsi>& out_msis, bool& out_wake) {
  std::lock_guard<std::mutex> lock(mu_);
  if (irq == 0U || irq > num_sources_) {
    return;
  }

  delegated_from_parent_[irq] = delegated;
  if (!delegated) {
    // Un-delegated source becomes inactive and RO-0 in child domain (AIA §4.5.3).
    source_mode_[irq] = static_cast<uint8_t>(kSmInactive);
    pending_[irq] = false;
    enabled_[irq] = false;
    target_raw_[irq] = 0U;
    raw_input_[irq] = false;
    if (!dm_ && RefreshDirectOutputsLocked()) {
      out_wake = true;
    }
    return;
  }

  ApplyRawInputLocked(irq, current_raw_level, out_msis, out_wake);
}

void Aplic::SetIrqFromParentLocked(uint32_t irq, bool level, std::vector<PendingMsi>& out_msis,
                                   bool& out_wake) {
  std::lock_guard<std::mutex> lock(mu_);
  if (irq == 0U || irq > num_sources_) {
    return;
  }
  ApplyRawInputLocked(irq, level, out_msis, out_wake);
}

void Aplic::DispatchOutsideLocks(const std::vector<PendingMsi>& msis, bool wake) {
  if (!msis.empty()) {
    std::function<void(uint64_t, uint32_t)> sink;
    {
      std::lock_guard<std::mutex> lock(mu_);
      sink = msi_write_sink_;
    }
    if (sink) {
      for (const PendingMsi& m : msis) {
        sink(m.addr, m.data);
      }
    }
  }

  if (wake) {
    std::function<void()> cb;
    {
      std::lock_guard<std::mutex> lock(mu_);
      cb = on_irq_wake_;
    }
    if (cb) {
      cb();
    }
  }
}

void Aplic::SetIrq(uint32_t irq, bool level) {
  if (irq == 0U || irq > num_sources_) {
    return;
  }

  std::vector<PendingMsi> msis;
  bool wake = false;
  {
    std::lock_guard<std::mutex> lock(mu_);
    if (is_root_ && delegated_to_child_[irq] && child_ != nullptr) {
      // Strictly one-way `parent.mu_ -> child.mu_` prevents SetIrq reordering.
      raw_input_[irq] = level;
      child_->SetIrqFromParentLocked(irq, level, msis, wake);
    } else {
      ApplyRawInputLocked(irq, level, msis, wake);
    }
  }

  DispatchOutsideLocks(msis, wake);
}

uint64_t Aplic::Read(uint64_t offset, uint8_t size) {
  return ReadImpl(offset, size, /*side_effects=*/true);
}

uint64_t Aplic::Peek(uint64_t offset, uint8_t size) {
  return ReadImpl(offset, size, /*side_effects=*/false);
}

uint64_t Aplic::ReadImpl(uint64_t offset, uint8_t size, bool side_effects) {
  // RISC-V AIA Spec §4.5: APLIC registers are 32-bit naturally aligned.
  if (size != 4U || (offset & 3ULL) != 0ULL || offset >= kSize) {
    return 0ULL;
  }

  std::lock_guard<std::mutex> lock(mu_);

  if (offset == kRegDomainCfg) {
    uint32_t val = kDomainCfgRoTop;
    if (ie_) {
      val |= kDomainCfgIe;
    }
    if (dm_) {
      val |= kDomainCfgDm;
    }
    return val;
  }

  if (offset >= kRegSourceCfgBase && offset < kRegSourceCfgBase + (kMaxSources * 4ULL)) {
    const uint32_t irq = static_cast<uint32_t>(offset >> 2U);
    if (irq == 0U || irq > num_sources_) {
      return 0ULL;
    }
    if (is_root_ && delegated_to_child_[irq]) {
      return kSourceCfgDelegate;  // Delegated to child index 0.
    }
    if (!SourceActiveInDomainLocked(irq)) {
      return 0ULL;
    }
    return source_mode_[irq];
  }

  // Root-only MSI address configuration registers (AIA §4.5.4).
  if (is_root_ && msi_supported_) {
    if (offset == kRegMMsiAddrCfg) {
      return msi_cfg_locked_ ? 0ULL : static_cast<uint32_t>(m_msi_cfg_.base_ppn & 0xFFFF'FFFFULL);
    }
    if (offset == kRegMMsiAddrCfgH) {
      if (msi_cfg_locked_) {
        return 0x8000'0000ULL;
      }
      return static_cast<uint32_t>(((m_msi_cfg_.base_ppn >> 32U) & 0xFFFULL) |
                                   (static_cast<uint64_t>(m_msi_cfg_.lhxw & 0xFU) << 12U) |
                                   (static_cast<uint64_t>(m_msi_cfg_.hhxw & 0x7U) << 16U) |
                                   (static_cast<uint64_t>(m_msi_cfg_.lhxs & 0x7U) << 20U) |
                                   (static_cast<uint64_t>(m_msi_cfg_.hhxs & 0x1FU) << 24U));
    }
    if (offset == kRegSMsiAddrCfg) {
      return msi_cfg_locked_ ? 0ULL : static_cast<uint32_t>(s_msi_cfg_.base_ppn & 0xFFFF'FFFFULL);
    }
    if (offset == kRegSMsiAddrCfgH) {
      if (msi_cfg_locked_) {
        return 0ULL;
      }
      return static_cast<uint32_t>(((s_msi_cfg_.base_ppn >> 32U) & 0xFFFULL) |
                                   (static_cast<uint64_t>(s_msi_cfg_.lhxs & 0x7U) << 20U));
    }
  }

  // `setip[0..3]` reads pending bitmap.
  if (offset >= kRegSetIpBase && offset < kRegSetIpBase + (kNumWords * 4ULL)) {
    const uint32_t word = static_cast<uint32_t>((offset - kRegSetIpBase) >> 2U);
    uint32_t bits = 0U;
    for (uint32_t b = 0U; b < 32U; ++b) {
      const uint32_t irq = word * 32U + b;
      if (irq >= 1U && irq <= num_sources_ && SourceActiveInDomainLocked(irq) && pending_[irq]) {
        bits |= (1U << b);
      }
    }
    return bits;
  }

  // `in_clrip[0..3]` reads rectified input bitmap (AIA §4.5.7).
  if (offset >= kRegInClrIpBase && offset < kRegInClrIpBase + (kNumWords * 4ULL)) {
    const uint32_t word = static_cast<uint32_t>((offset - kRegInClrIpBase) >> 2U);
    uint32_t bits = 0U;
    for (uint32_t b = 0U; b < 32U; ++b) {
      const uint32_t irq = word * 32U + b;
      if (irq >= 1U && irq <= num_sources_ && RectifiedInputLocked(irq)) {
        bits |= (1U << b);
      }
    }
    return bits;
  }

  // `setie[0..3]` reads enable bitmap.
  if (offset >= kRegSetIeBase && offset < kRegSetIeBase + (kNumWords * 4ULL)) {
    const uint32_t word = static_cast<uint32_t>((offset - kRegSetIeBase) >> 2U);
    uint32_t bits = 0U;
    for (uint32_t b = 0U; b < 32U; ++b) {
      const uint32_t irq = word * 32U + b;
      if (irq >= 1U && irq <= num_sources_ && SourceActiveInDomainLocked(irq) && enabled_[irq]) {
        bits |= (1U << b);
      }
    }
    return bits;
  }

  if (offset == kRegGenMsi) {
    return dm_ ? genmsi_last_ : 0ULL;
  }

  if (offset >= kRegTargetBase && offset < kRegTargetBase + (kMaxSources * 4ULL)) {
    const uint32_t irq = static_cast<uint32_t>((offset - 0x3000ULL) >> 2U);
    if (irq == 0U || irq > num_sources_ || !SourceActiveInDomainLocked(irq) ||
        source_mode_[irq] == kSmInactive) {
      return 0ULL;
    }
    return target_raw_[irq];
  }

  // Per-hart IDC registers (`DM == 0` only; RO-0 when `DM == 1`).
  if (!dm_ && offset >= kRegIdcBase) {
    const uint64_t rel = offset - kRegIdcBase;
    const uint32_t hart = static_cast<uint32_t>(rel / kIdcStride);
    const uint64_t reg = rel % kIdcStride;
    if (hart >= num_harts_) {
      return 0ULL;
    }

    switch (reg) {
      case kIdcDelivery:
        return idc_[hart].idelivery;
      case kIdcForce:
        return idc_[hart].iforce;
      case kIdcThreshold:
        return idc_[hart].ithreshold;
      case kIdcTopi:
        return ComputeIdcTopiLocked(hart);
      case kIdcClaimi: {
        const uint32_t topi = ComputeIdcTopiLocked(hart);
        if (side_effects) {
          const uint32_t src = topi >> 16U;
          if (src != 0U) {
            // Claim clears pending for edge/detached sources; level sources stay
            // asserted until the originating device lowers its line (AIA §4.8.2).
            if (!IsLevelModeLocked(src)) {
              pending_[src] = false;
            }
          } else {
            idc_[hart].iforce = 0U;
          }
          (void)RefreshDirectOutputsLocked();
        }
        return topi;
      }
      default:
        return 0ULL;
    }
  }

  return 0ULL;
}

void Aplic::Write(uint64_t offset, uint8_t size, uint64_t value) {
  if (size != 4U || (offset & 3ULL) != 0ULL || offset >= kSize) {
    return;
  }

  const uint32_t val = static_cast<uint32_t>(value & 0xFFFF'FFFFULL);
  std::vector<PendingMsi> msis;
  bool wake = false;

  {
    std::lock_guard<std::mutex> lock(mu_);

    if (offset == kRegDomainCfg) {
      const bool old_dm = dm_;
      ie_ = (val & kDomainCfgIe) != 0U;
      dm_ = msi_supported_ && ((val & kDomainCfgDm) != 0U);

      if (old_dm != dm_) {
        // Re-synchronize level-triggered pending bits across DM transition.
        for (uint32_t irq = 1U; irq <= num_sources_; ++irq) {
          if (SourceActiveInDomainLocked(irq) && IsLevelModeLocked(irq)) {
            pending_[irq] = RectifiedInputLocked(irq);
          }
        }
      }

      if (dm_) {
        (void)RefreshDirectOutputsLocked();  // Deassert all Direct IDC lines.
        CollectDeliverableMsisLocked(msis);
      } else if (RefreshDirectOutputsLocked()) {
        wake = true;
      }
    } else if (offset >= kRegSourceCfgBase && offset < kRegSourceCfgBase + (kMaxSources * 4ULL)) {
      const uint32_t irq = static_cast<uint32_t>(offset >> 2U);
      if (irq >= 1U && irq <= num_sources_) {
        if (is_root_ && child_ != nullptr && (val & kSourceCfgDelegate) != 0U) {
          delegated_to_child_[irq] = true;
          source_mode_[irq] = static_cast<uint8_t>(kSmInactive);
          pending_[irq] = false;
          enabled_[irq] = false;
          target_raw_[irq] = 0U;
          child_->SetDelegationFromParentLocked(irq, /*delegated=*/true, raw_input_[irq], msis,
                                                wake);
          if (!dm_ && RefreshDirectOutputsLocked()) {
            wake = true;
          }
        } else if (is_root_ || delegated_from_parent_[irq]) {
          if (is_root_ && delegated_to_child_[irq]) {
            delegated_to_child_[irq] = false;
            if (child_ != nullptr) {
              child_->SetDelegationFromParentLocked(irq, /*delegated=*/false, false, msis, wake);
            }
          }

          const uint8_t new_sm = LegalizeSourceMode(val);
          source_mode_[irq] = new_sm;
          if (new_sm == kSmInactive) {
            pending_[irq] = false;
            enabled_[irq] = false;
            target_raw_[irq] = 0U;
          } else {
            // Ensure default valid Direct-mode target priority `1` if zeroed.
            if (!dm_ && (target_raw_[irq] & 0xFFU) == 0U) {
              target_raw_[irq] |= 1U;
            }
            if (IsLevelModeLocked(irq)) {
              pending_[irq] = RectifiedInputLocked(irq);
              if (dm_) {
                QueueSourceMsiLocked(irq, msis);
              }
            }
          }

          if (!dm_ && RefreshDirectOutputsLocked()) {
            wake = true;
          }
        }
      }
    } else if (is_root_ && msi_supported_ && !msi_cfg_locked_ &&
               (offset == kRegMMsiAddrCfg || offset == kRegMMsiAddrCfgH ||
                offset == kRegSMsiAddrCfg || offset == kRegSMsiAddrCfgH)) {
      if (offset == kRegMMsiAddrCfg) {
        m_msi_cfg_.base_ppn =
            (m_msi_cfg_.base_ppn & 0x0FFF'0000'0000ULL) | static_cast<uint64_t>(val);
      } else if (offset == kRegMMsiAddrCfgH) {
        m_msi_cfg_.base_ppn =
            (m_msi_cfg_.base_ppn & 0xFFFF'FFFFULL) | (static_cast<uint64_t>(val & 0xFFFU) << 32U);
        m_msi_cfg_.lhxw = static_cast<uint8_t>((val >> 12U) & 0xFU);
        m_msi_cfg_.hhxw = static_cast<uint8_t>((val >> 16U) & 0x7U);
        m_msi_cfg_.lhxs = static_cast<uint8_t>((val >> 20U) & 0x7U);
        m_msi_cfg_.hhxs = static_cast<uint8_t>((val >> 24U) & 0x1FU);
        // S-mode inherits `LHXW`, `HHXW`, and `HHXS` from `mmsiaddrcfgh` (AIA §4.5.4).
        s_msi_cfg_.lhxw = m_msi_cfg_.lhxw;
        s_msi_cfg_.hhxw = m_msi_cfg_.hhxw;
        s_msi_cfg_.hhxs = m_msi_cfg_.hhxs;
        if ((val & 0x8000'0000U) != 0U) {
          msi_cfg_locked_ = true;
        }
        PublishSMsiConfigLocked();
      } else if (offset == kRegSMsiAddrCfg) {
        s_msi_cfg_.base_ppn =
            (s_msi_cfg_.base_ppn & 0x0FFF'0000'0000ULL) | static_cast<uint64_t>(val);
        PublishSMsiConfigLocked();
      } else if (offset == kRegSMsiAddrCfgH) {
        s_msi_cfg_.base_ppn =
            (s_msi_cfg_.base_ppn & 0xFFFF'FFFFULL) | (static_cast<uint64_t>(val & 0xFFFU) << 32U);
        s_msi_cfg_.lhxs = static_cast<uint8_t>((val >> 20U) & 0x7U);
        PublishSMsiConfigLocked();
      }
    } else if (offset >= kRegSetIpBase && offset < kRegSetIpBase + (kNumWords * 4ULL)) {
      const uint32_t word = static_cast<uint32_t>((offset - kRegSetIpBase) >> 2U);
      for (uint32_t b = 0U; b < 32U; ++b) {
        if ((val & (1U << b)) != 0U) {
          SetPendingLocked(word * 32U + b, /*allow_level_in_msi=*/true, msis, wake);
        }
      }
    } else if (offset == kRegSetIpNum || offset == kRegSetIpNumLe || offset == kRegSetIpNumBe) {
      const uint32_t irq = (offset == kRegSetIpNumBe) ? ByteSwap32(val) : val;
      SetPendingLocked(irq, /*allow_level_in_msi=*/true, msis, wake);
    } else if (offset >= kRegInClrIpBase && offset < kRegInClrIpBase + (kNumWords * 4ULL)) {
      const uint32_t word = static_cast<uint32_t>((offset - kRegInClrIpBase) >> 2U);
      for (uint32_t b = 0U; b < 32U; ++b) {
        if ((val & (1U << b)) != 0U) {
          ClearPendingLocked(word * 32U + b, wake);
        }
      }
    } else if (offset == kRegClrIpNum) {
      ClearPendingLocked(val, wake);
    } else if (offset >= kRegSetIeBase && offset < kRegSetIeBase + (kNumWords * 4ULL)) {
      const uint32_t word = static_cast<uint32_t>((offset - kRegSetIeBase) >> 2U);
      for (uint32_t b = 0U; b < 32U; ++b) {
        if ((val & (1U << b)) != 0U) {
          const uint32_t irq = word * 32U + b;
          if (irq >= 1U && irq <= num_sources_ && SourceActiveInDomainLocked(irq) &&
              source_mode_[irq] != kSmInactive) {
            enabled_[irq] = true;
            if (dm_) {
              QueueSourceMsiLocked(irq, msis);
            }
          }
        }
      }
      if (!dm_ && RefreshDirectOutputsLocked()) {
        wake = true;
      }
    } else if (offset == kRegSetIeNum) {
      if (val >= 1U && val <= num_sources_ && SourceActiveInDomainLocked(val) &&
          source_mode_[val] != kSmInactive) {
        enabled_[val] = true;
        if (dm_) {
          QueueSourceMsiLocked(val, msis);
        } else if (RefreshDirectOutputsLocked()) {
          wake = true;
        }
      }
    } else if (offset >= kRegClrIeBase && offset < kRegClrIeBase + (kNumWords * 4ULL)) {
      const uint32_t word = static_cast<uint32_t>((offset - kRegClrIeBase) >> 2U);
      for (uint32_t b = 0U; b < 32U; ++b) {
        if ((val & (1U << b)) != 0U) {
          const uint32_t irq = word * 32U + b;
          if (irq >= 1U && irq <= num_sources_ && SourceActiveInDomainLocked(irq)) {
            enabled_[irq] = false;
          }
        }
      }
      if (!dm_ && RefreshDirectOutputsLocked()) {
        wake = true;
      }
    } else if (offset == kRegClrIeNum) {
      if (val >= 1U && val <= num_sources_ && SourceActiveInDomainLocked(val)) {
        enabled_[val] = false;
        if (!dm_ && RefreshDirectOutputsLocked()) {
          wake = true;
        }
      }
    } else if (offset == kRegGenMsi) {
      if (dm_) {
        const uint32_t hart_idx = (val >> 18U) & 0x3FFFU;
        const uint32_t eiid = val & 0x7FFU;
        // `busy` (bit 12) is always 0 because MSI emission is synchronous here.
        genmsi_last_ = (hart_idx << 18U) | eiid;
        const MsiAddrCfg cfg = ActiveMsiConfigLocked();
        msis.push_back(PendingMsi{
            .addr = ComputeMsiAddress(cfg, hart_idx, /*guest_idx=*/0U),
            .data = eiid,
        });
      }
    } else if (offset >= kRegTargetBase && offset < kRegTargetBase + (kMaxSources * 4ULL)) {
      const uint32_t irq = static_cast<uint32_t>((offset - 0x3000ULL) >> 2U);
      if (irq >= 1U && irq <= num_sources_ && SourceActiveInDomainLocked(irq) &&
          source_mode_[irq] != kSmInactive) {
        if (!dm_) {
          uint32_t hart_idx = (val >> 18U) & 0x3FFFU;
          if (hart_idx >= num_harts_) {
            hart_idx = 0U;
          }
          uint32_t prio = val & 0xFFU;
          if (prio == 0U) {
            prio = 1U;
          }
          target_raw_[irq] = (hart_idx << 18U) | prio;
          if (RefreshDirectOutputsLocked()) {
            wake = true;
          }
        } else {
          const uint32_t hart_idx = (val >> 18U) & 0x3FFFU;
          const uint32_t guest_idx = (val >> 12U) & 0x3FU;
          const uint32_t eiid = val & 0x7FFU;
          target_raw_[irq] = (hart_idx << 18U) | (guest_idx << 12U) | eiid;
          QueueSourceMsiLocked(irq, msis);
        }
      }
    } else if (!dm_ && offset >= kRegIdcBase) {
      const uint64_t rel = offset - kRegIdcBase;
      const uint32_t hart = static_cast<uint32_t>(rel / kIdcStride);
      const uint64_t reg = rel % kIdcStride;
      if (hart < num_harts_) {
        if (reg == kIdcDelivery) {
          idc_[hart].idelivery = val & 1U;
          if (RefreshDirectOutputsLocked()) {
            wake = true;
          }
        } else if (reg == kIdcForce) {
          idc_[hart].iforce = val & 1U;
          if (RefreshDirectOutputsLocked()) {
            wake = true;
          }
        } else if (reg == kIdcThreshold) {
          idc_[hart].ithreshold = val & 0xFFU;
          if (RefreshDirectOutputsLocked()) {
            wake = true;
          }
        }
      }
    }
  }

  DispatchOutsideLocks(msis, wake);
}

void Aplic::Reset() {
  std::lock_guard<std::mutex> lock(mu_);
  ie_ = false;
  dm_ = false;
  msi_cfg_locked_ = false;
  genmsi_last_ = 0U;

  const uint8_t lhxw = DefaultLhxwForHarts(num_harts_);
  m_msi_cfg_ = MsiAddrCfg{
      .base_ppn = default_imsic_m_base_ >> 12U,
      .lhxw = lhxw,
      .hhxw = 0U,
      .lhxs = 0U,
      .hhxs = 0U,
  };
  s_msi_cfg_ = MsiAddrCfg{
      .base_ppn = default_imsic_s_base_ >> 12U,
      .lhxw = lhxw,
      .hhxw = 0U,
      .lhxs = 0U,
      .hhxs = 0U,
  };
  PublishSMsiConfigLocked();

  source_mode_.fill(static_cast<uint8_t>(kSmInactive));
  delegated_to_child_.fill(false);
  delegated_from_parent_.fill(false);
  raw_input_.fill(false);
  pending_.fill(false);
  enabled_.fill(false);
  target_raw_.fill(0U);

  for (auto& idc : idc_) {
    idc = IdcState{};
  }
  for (auto& flag : hart_pending_) {
    flag.store(false, std::memory_order_release);
  }
}

}  // namespace prism
