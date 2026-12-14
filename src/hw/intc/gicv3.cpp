// =============================================================================
// hw/intc/gicv3.cpp — ARM GICv3 Interrupt Controller Implementation
// =============================================================================

#include "hw/intc/gicv3.hpp"

#include <algorithm>
#include <cstdint>
#include <utility>

#include "core/arch/aarch64/a64_defs.hpp"
#include "core/mmu/address_space.hpp"

namespace prism {

namespace {

// GICv3 architectural `PIDR2` (`ArchRev = 3`, JEDEC ARM).
constexpr uint32_t kGicv3Pidr2 = (0x3U << 4) | 0xBU;
// ARM Ltd GIC-500-compatible `IIDR` (Implementer `0x43B`, Revision `1`).
constexpr uint32_t kGicv3Iidr = 0x0001'043BU;

// `GICD_CTLR` flags (single security state `DS = 1`, affinity routing `ARE_NS = 1`).
constexpr uint32_t kGicdCtlrEnableG0 = 1U << 0;
constexpr uint32_t kGicdCtlrEnableG1Ns = 1U << 1;
constexpr uint32_t kGicdCtlrAreNs = 1U << 4;
constexpr uint32_t kGicdCtlrDs = 1U << 6;

// `GICR_WAKER` flags.
constexpr uint32_t kGicrWakerProcessorSleep = 1U << 1;
constexpr uint32_t kGicrWakerChildrenAsleep = 1U << 2;

// `ICC_*_EL1` system register keys (`op0, op1, CRn, CRm, op2`).
constexpr uint16_t kIccPmrEl1 = EncodeA64SysRegKey(3, 0, 4, 6, 0);
constexpr uint16_t kIccIar0El1 = EncodeA64SysRegKey(3, 0, 12, 8, 0);
constexpr uint16_t kIccEoir0El1 = EncodeA64SysRegKey(3, 0, 12, 8, 1);
constexpr uint16_t kIccHppir0El1 = EncodeA64SysRegKey(3, 0, 12, 8, 2);
constexpr uint16_t kIccBpr0El1 = EncodeA64SysRegKey(3, 0, 12, 8, 3);
constexpr uint16_t kIccAp0r0El1 = EncodeA64SysRegKey(3, 0, 12, 8, 4);
constexpr uint16_t kIccAp0r3El1 = EncodeA64SysRegKey(3, 0, 12, 8, 7);
constexpr uint16_t kIccAp1r0El1 = EncodeA64SysRegKey(3, 0, 12, 9, 0);
constexpr uint16_t kIccAp1r3El1 = EncodeA64SysRegKey(3, 0, 12, 9, 3);
constexpr uint16_t kIccDirEl1 = EncodeA64SysRegKey(3, 0, 12, 11, 1);
constexpr uint16_t kIccRprEl1 = EncodeA64SysRegKey(3, 0, 12, 11, 3);
constexpr uint16_t kIccSgi1rEl1 = EncodeA64SysRegKey(3, 0, 12, 11, 5);
constexpr uint16_t kIccAsgi1rEl1 = EncodeA64SysRegKey(3, 0, 12, 11, 6);
constexpr uint16_t kIccSgi0rEl1 = EncodeA64SysRegKey(3, 0, 12, 11, 7);
constexpr uint16_t kIccIar1El1 = EncodeA64SysRegKey(3, 0, 12, 12, 0);
constexpr uint16_t kIccEoir1El1 = EncodeA64SysRegKey(3, 0, 12, 12, 1);
constexpr uint16_t kIccHppir1El1 = EncodeA64SysRegKey(3, 0, 12, 12, 2);
constexpr uint16_t kIccBpr1El1 = EncodeA64SysRegKey(3, 0, 12, 12, 3);
constexpr uint16_t kIccCtlrEl1 = EncodeA64SysRegKey(3, 0, 12, 12, 4);
constexpr uint16_t kIccSreEl1 = EncodeA64SysRegKey(3, 0, 12, 12, 5);
constexpr uint16_t kIccIgrpen0El1 = EncodeA64SysRegKey(3, 0, 12, 12, 6);
constexpr uint16_t kIccIgrpen1El1 = EncodeA64SysRegKey(3, 0, 12, 12, 7);

// `GICR_PROPBASER` / `GICR_PENDBASER` bitmasks.
constexpr uint64_t kPropbaserAddrMask = 0x000F'FFFF'FFFF'F000ULL;
constexpr uint64_t kPendbaserPtzBit = uint64_t{1} << 62;

uint64_t ReadReg64Slice(uint64_t reg, uint64_t offset, uint8_t size) noexcept {
  if (size == 8U && (offset & 7ULL) == 0ULL) {
    return reg;
  }
  const uint64_t shift = (offset & 7ULL) * 8ULL;
  return (reg >> shift) & WidthMask(size);
}

void WriteReg64Slice(uint64_t& reg, uint64_t offset, uint8_t size, uint64_t value) noexcept {
  if (size == 8U && (offset & 7ULL) == 0ULL) {
    reg = value;
    return;
  }
  const uint64_t shift = (offset & 7ULL) * 8ULL;
  const uint64_t mask = WidthMask(size) << shift;
  reg = (reg & ~mask) | ((value << shift) & mask);
}

constexpr bool TestBit(const std::array<uint32_t, 8>& words, uint32_t idx) noexcept {
  return ((words[idx >> 5] >> (idx & 31U)) & 1U) != 0U;
}

constexpr void SetBit(std::array<uint32_t, 8>& words, uint32_t idx) noexcept {
  words[idx >> 5] |= (uint32_t{1} << (idx & 31U));
}

constexpr void ClearBit(std::array<uint32_t, 8>& words, uint32_t idx) noexcept {
  words[idx >> 5] &= ~(uint32_t{1} << (idx & 31U));
}

constexpr bool IsSpiEdge(const std::array<uint32_t, 16>& icfgr, uint32_t intid) noexcept {
  const uint32_t word = icfgr[intid >> 4];
  const uint32_t shift = (intid & 15U) * 2U + 1U;
  return ((word >> shift) & 1U) != 0U;
}

constexpr bool IsPpiEdge(uint32_t icfgr1, uint32_t ppi_intid) noexcept {
  const uint32_t shift = (ppi_intid - 16U) * 2U + 1U;
  return ((icfgr1 >> shift) & 1U) != 0U;
}

}  // namespace

Gicv3::Gicv3(uint32_t num_cpus, uint64_t gicd_base, uint64_t gicr_base, uint64_t gits_base)
    : num_cpus_(std::clamp(num_cpus, 1U, kMaxCpus)),
      gicd_base_(gicd_base),
      gicr_base_(gicr_base),
      gits_base_(gits_base),
      lpi_sink_(*this),
      its_(gits_base != 0ULL ? std::make_unique<Gicv3Its>(num_cpus_, lpi_sink_) : nullptr),
      gicd_view_(*this),
      gicr_view_(*this),
      gits_view_(*this) {
  cpu_targets_.reserve(num_cpus_);
  for (uint32_t c = 0U; c < num_cpus_; ++c) {
    cpu_targets_.emplace_back(*this, c);
  }
  Reset();
}

void Gicv3::AttachBus(AddressSpace& bus) noexcept {
  std::lock_guard<std::mutex> lock(mu_);
  bus_ = &bus;
}

Status Gicv3::RegisterMmio(AddressSpace& bus) {
  AttachBus(bus);

  if (const Status st = bus.RegisterMmio(gicd_base_, kGicdSize, &gicd_view_); !st.IsOk()) {
    return st;
  }
  if (its_ != nullptr) {
    if (const Status st = bus.RegisterMmio(gits_base_, kGitsSize, &gits_view_); !st.IsOk()) {
      return st;
    }
  }
  return bus.RegisterMmio(gicr_base_, static_cast<uint64_t>(num_cpus_) * kGicrStride, &gicr_view_);
}

void Gicv3::SetIrqWakeCallback(std::function<void()> cb) {
  std::lock_guard<std::mutex> lock(mu_);
  irq_wake_cb_ = std::move(cb);
}

void Gicv3::SetCpuTimerPoll(uint32_t cpu_id, TimerPollFn cb) {
  if (cpu_id >= num_cpus_) {
    return;
  }
  std::lock_guard<std::mutex> lock(mu_);
  timer_polls_[cpu_id] = std::move(cb);
}

void Gicv3::Reset() {
  std::lock_guard<std::mutex> lock(mu_);
  gicd_enable_grp1_ = false;
  spi_igroup_.fill(0xFFFF'FFFFU);
  spi_enabled_.fill(0U);
  spi_sw_pending_.fill(0U);
  spi_level_high_.fill(0U);
  spi_active_.fill(0U);
  spi_icfgr_.fill(0U);
  spi_prio_.fill(0U);
  spi_irouter_.fill(0ULL);

  for (uint32_t c = 0U; c < kMaxCpus; ++c) {
    cpus_[c] = CpuGicState{};
    irq_pending_[c].store(false, std::memory_order_release);
    wake_pending_[c].store(false, std::memory_order_release);
  }
  if (its_ != nullptr) {
    its_->ResetLocked();
  }
}

void Gicv3::WriteMsi(uint64_t addr, uint32_t data, uint32_t requester_id) {
  if (its_ == nullptr || addr != gits_base_ + Gicv3Its::kTranslaterOffset) {
    return;
  }

  bool wake = false;
  {
    std::lock_guard<std::mutex> lock(mu_);
    wake = its_->TranslateMsiLocked(requester_id, data);
  }
  NotifyWake(wake);
}

bool Gicv3::LoadLpiConfigByteLocked(uint32_t cpu_id, uint32_t intid, bool& enabled_out,
                                    uint8_t& prio_out) const noexcept {
  if (cpu_id >= num_cpus_ || bus_ == nullptr || intid < kFirstLpi || intid >= kMaxIntidExclusive) {
    return false;
  }

  uint64_t propbaser = cpus_[cpu_id].propbaser;
  if (propbaser == 0ULL) {
    propbaser = cpus_[0].propbaser;
  }
  const uint64_t table_base = propbaser & kPropbaserAddrMask;
  if (table_base == 0ULL) {
    return false;
  }

  const uint32_t id_bits =
      std::clamp<uint32_t>(static_cast<uint32_t>(propbaser & 0x1FULL) + 1U, 14U, 16U);
  if (intid >= (uint32_t{1} << id_bits)) {
    return false;
  }

  const uint8_t* const cfg_ptr = bus_->DramHostPtr(table_base + (intid - kFirstLpi), 1U);
  if (cfg_ptr == nullptr) {
    return false;
  }

  const uint8_t raw = *cfg_ptr;
  enabled_out = (raw & 1U) != 0U;
  prio_out = static_cast<uint8_t>(raw & 0xFCU);
  return true;
}

bool Gicv3::SetLpiPendingLocked(uint32_t cpu_id, uint32_t intid, bool pending) {
  if (cpu_id >= num_cpus_ || intid < kFirstLpi || intid >= kMaxIntidExclusive) {
    return false;
  }

  CpuGicState& cs = cpus_[cpu_id];
  if (!pending) {
    if (auto it = cs.lpis.find(intid); it != cs.lpis.end()) {
      it->second.pending = false;
      return RecomputeCpuLocked(cpu_id);
    }
    return false;
  }

  LpiEntry& entry = cs.lpis[intid];
  // Refresh live LPI enable/priority from guest `PROPBASER` table so newly
  // unmasked LPIs are observed immediately even without a redundant `INV`.
  bool cfg_enabled = entry.enabled;
  uint8_t cfg_prio = entry.prio;
  if (LoadLpiConfigByteLocked(cpu_id, intid, cfg_enabled, cfg_prio)) {
    entry.enabled = cfg_enabled;
    entry.prio = cfg_prio;
  }
  entry.pending = true;
  return RecomputeCpuLocked(cpu_id);
}

bool Gicv3::RefreshLpiConfigLocked(uint32_t cpu_id, uint32_t intid) {
  if (cpu_id >= num_cpus_ || intid < kFirstLpi || intid >= kMaxIntidExclusive) {
    return false;
  }

  bool cfg_enabled = false;
  uint8_t cfg_prio = 0xA0U;
  if (!LoadLpiConfigByteLocked(cpu_id, intid, cfg_enabled, cfg_prio)) {
    return false;
  }

  LpiEntry& entry = cpus_[cpu_id].lpis[intid];
  entry.enabled = cfg_enabled;
  entry.prio = cfg_prio;
  return RecomputeCpuLocked(cpu_id);
}

bool Gicv3::RefreshAllLpiConfigsLocked(uint32_t cpu_id) {
  if (cpu_id >= num_cpus_) {
    return false;
  }

  CpuGicState& cs = cpus_[cpu_id];
  for (auto& [intid, entry] : cs.lpis) {
    bool cfg_enabled = entry.enabled;
    uint8_t cfg_prio = entry.prio;
    if (LoadLpiConfigByteLocked(cpu_id, intid, cfg_enabled, cfg_prio)) {
      entry.enabled = cfg_enabled;
      entry.prio = cfg_prio;
    }
  }
  return RecomputeCpuLocked(cpu_id);
}

bool Gicv3::DiscardLpiLocked(uint32_t cpu_id, uint32_t intid) {
  if (cpu_id >= num_cpus_) {
    return false;
  }

  if (cpus_[cpu_id].lpis.erase(intid) > 0U) {
    return RecomputeCpuLocked(cpu_id);
  }
  return false;
}

bool Gicv3::MoveLpiLocked(uint32_t old_cpu, uint32_t new_cpu, uint32_t intid) {
  if (old_cpu >= num_cpus_ || new_cpu >= num_cpus_ || old_cpu == new_cpu) {
    return false;
  }

  auto& old_map = cpus_[old_cpu].lpis;
  const auto it = old_map.find(intid);
  if (it == old_map.end()) {
    return false;
  }

  const LpiEntry moved = it->second;
  old_map.erase(it);
  cpus_[new_cpu].lpis[intid] = moved;

  const bool w1 = RecomputeCpuLocked(old_cpu);
  const bool w2 = RecomputeCpuLocked(new_cpu);
  return w1 || w2;
}

void Gicv3::NotifyWake(bool should_wake) const {
  if (!should_wake) {
    return;
  }
  std::function<void()> cb;
  {
    std::lock_guard<std::mutex> lock(mu_);
    cb = irq_wake_cb_;
  }
  if (cb) {
    cb();
  }
}

void Gicv3::SetIrq(uint32_t spi_intid, bool level) {
  if (spi_intid < kFirstSpi || spi_intid >= kNumIntids) {
    return;
  }

  bool wake = false;
  {
    std::lock_guard<std::mutex> lock(mu_);
    const bool prev_level = TestBit(spi_level_high_, spi_intid);
    if (level) {
      SetBit(spi_level_high_, spi_intid);
      if (IsSpiEdge(spi_icfgr_, spi_intid) && !prev_level) {
        SetBit(spi_sw_pending_, spi_intid);
      }
    } else {
      ClearBit(spi_level_high_, spi_intid);
    }

    const uint64_t route = spi_irouter_[spi_intid];
    const uint32_t target =
        ((route & (uint64_t{1} << 31)) != 0ULL) ? 0U : static_cast<uint32_t>(route & 0xFFULL);
    if (target < num_cpus_) {
      wake = RecomputeCpuLocked(target);
    }
  }
  NotifyWake(wake);
}

void Gicv3::UpdatePpiLocked(uint32_t cpu_id, uint32_t ppi_intid, bool level) {
  if (cpu_id >= num_cpus_ || ppi_intid < kFirstPpi || ppi_intid >= kFirstSpi) {
    return;
  }

  CpuGicState& cs = cpus_[cpu_id];
  const uint32_t bit = uint32_t{1} << ppi_intid;
  const bool prev_level = (cs.level_high & bit) != 0U;
  if (level) {
    cs.level_high |= bit;
    if (IsPpiEdge(cs.icfgr1, ppi_intid) && !prev_level) {
      cs.sw_pending |= bit;
    }
  } else {
    cs.level_high &= ~bit;
  }
}

void Gicv3::SetPpi(uint32_t cpu_id, uint32_t ppi_intid, bool level) {
  if (cpu_id >= num_cpus_ || ppi_intid < kFirstPpi || ppi_intid >= kFirstSpi) {
    return;
  }

  bool wake = false;
  {
    std::lock_guard<std::mutex> lock(mu_);
    UpdatePpiLocked(cpu_id, ppi_intid, level);
    wake = RecomputeCpuLocked(cpu_id);
  }
  NotifyWake(wake);
}

void Gicv3::RefreshCpuTimersUnlocked(uint32_t cpu_id) {
  if (cpu_id >= num_cpus_) {
    return;
  }

  TimerPollFn poll_fn;
  {
    std::lock_guard<std::mutex> lock(mu_);
    poll_fn = timer_polls_[cpu_id];
  }
  if (!poll_fn) {
    return;
  }

  bool vtimer = false;
  bool ptimer = false;
  poll_fn(vtimer, ptimer);

  std::lock_guard<std::mutex> lock(mu_);
  UpdatePpiLocked(cpu_id, kPpiVtimer, vtimer);
  UpdatePpiLocked(cpu_id, kPpiPtimerNs, ptimer);
  (void)RecomputeCpuLocked(cpu_id);
}

uint32_t Gicv3::FindHighestPendingLocked(uint32_t cpu_id, uint8_t& prio_out) const noexcept {
  const CpuGicState& cs = cpus_[cpu_id];
  uint32_t best_id = kSpuriousIntid;
  uint8_t best_prio = 0xFFU;

  // 1. Scan per-CPU SGIs (`0..15`) and PPIs (`16..31`) in Redistributor.
  const uint32_t local_eff_pending = cs.sw_pending | cs.level_high;
  const uint32_t local_candidates = local_eff_pending & cs.enabled & ~cs.active;
  if (local_candidates != 0U) {
    for (uint32_t id = 0U; id < kFirstSpi; ++id) {
      if ((local_candidates & (uint32_t{1} << id)) == 0U) {
        continue;
      }
      // For edge-triggered PPIs, only `sw_pending` represents a latched edge.
      if (id >= kFirstPpi && IsPpiEdge(cs.icfgr1, id) &&
          (cs.sw_pending & (uint32_t{1} << id)) == 0U) {
        continue;
      }
      const uint8_t p = cs.prio[id];
      if (p < best_prio) {
        best_prio = p;
        best_id = id;
      }
    }
  }

  // 2. Scan shared SPIs (`32..255`) routed to `cpu_id` when Distributor is enabled.
  if (gicd_enable_grp1_) {
    for (uint32_t w = 1U; w < 8U; ++w) {
      const uint32_t eff_pending = spi_sw_pending_[w] | spi_level_high_[w];
      uint32_t mask = eff_pending & spi_enabled_[w] & ~spi_active_[w];
      while (mask != 0U) {
        const uint32_t bit = static_cast<uint32_t>(__builtin_ctz(mask));
        mask &= (mask - 1U);
        const uint32_t id = (w << 5) | bit;

        if (IsSpiEdge(spi_icfgr_, id) && !TestBit(spi_sw_pending_, id)) {
          continue;
        }
        const uint64_t route = spi_irouter_[id];
        const uint32_t target =
            ((route & (uint64_t{1} << 31)) != 0ULL) ? 0U : static_cast<uint32_t>(route & 0xFFULL);
        if (target != cpu_id) {
          continue;
        }
        const uint8_t p = spi_prio_[id];
        if (p < best_prio) {
          best_prio = p;
          best_id = id;
        }
      }
    }
  }

  // 3. Scan per-CPU Physical LPIs (`>= 8192`) when `GICR_CTLR.EnableLPIs == 1`.
  if (cs.lpis_enabled) {
    for (const auto& [intid, entry] : cs.lpis) {
      if (!entry.pending || !entry.enabled) {
        continue;
      }
      if (entry.prio < best_prio || (entry.prio == best_prio && intid < best_id)) {
        best_prio = entry.prio;
        best_id = intid;
      }
    }
  }

  prio_out = best_prio;
  return best_id;
}

bool Gicv3::RecomputeCpuLocked(uint32_t cpu_id) noexcept {
  const CpuGicState& cs = cpus_[cpu_id];
  uint8_t hppi_prio = 0xFFU;
  const uint32_t hppi_id = FindHighestPendingLocked(cpu_id, hppi_prio);

  const bool has_pending = (hppi_id != kSpuriousIntid);
  const uint8_t threshold = std::min(cs.icc_pmr, cs.RunningPriority());
  const bool deliver_irq = cs.icc_igrpen1 && has_pending && (hppi_prio < threshold);

  const bool prev_wake = wake_pending_[cpu_id].exchange(has_pending, std::memory_order_acq_rel);
  const bool prev_irq = irq_pending_[cpu_id].exchange(deliver_irq, std::memory_order_acq_rel);
  return (!prev_wake && has_pending) || (!prev_irq && deliver_irq);
}

bool Gicv3::RecomputeAllLocked() noexcept {
  bool any_wake = false;
  for (uint32_t c = 0U; c < num_cpus_; ++c) {
    if (RecomputeCpuLocked(c)) {
      any_wake = true;
    }
  }
  return any_wake;
}

// -----------------------------------------------------------------------------
// Distributor (`GICD`, 64 KiB) MMIO Read / Write
// -----------------------------------------------------------------------------

uint64_t Gicv3::ReadGicd(uint64_t offset, uint8_t size) {
  std::lock_guard<std::mutex> lock(mu_);

  if (offset == 0x0000ULL) {
    // `GICD_CTLR`: `ARE_NS = 1`, `DS = 1`, `RWP = 0`.
    uint32_t val = kGicdCtlrAreNs | kGicdCtlrDs;
    if (gicd_enable_grp1_) {
      val |= kGicdCtlrEnableG1Ns | kGicdCtlrEnableG0;
    }
    return val;
  }

  if (offset == 0x0004ULL) {
    // `GICD_TYPER`: ITLinesNumber = 7 (256 INTIDs), LPIS = 1 (bit 17 when ITS enabled),
    // IDbits = 15 (16-bit INTIDs supporting LPIs 8192..65535).
    constexpr uint32_t kItLines = (kNumIntids / 32U) - 1U;
    constexpr uint32_t kIdBits = 15U << 19;
    const uint32_t lpis = (its_ != nullptr) ? (1U << 17) : 0U;
    return kItLines | lpis | kIdBits;
  }

  if (offset == 0x0008ULL) {
    return kGicv3Iidr;
  }

  if (offset == 0xFFE8ULL) {
    return kGicv3Pidr2;
  }

  // `GICD_IGROUPR<0..7>` (`0x0080..0x009F`).
  if (offset >= 0x0080ULL && offset < 0x00A0ULL) {
    const uint32_t idx = static_cast<uint32_t>((offset - 0x0080ULL) >> 2);
    return spi_igroup_[idx];
  }

  // `GICD_ISENABLER` / `GICD_ICENABLER` (`0x0100..0x011F` / `0x0180..0x019F`).
  if ((offset >= 0x0100ULL && offset < 0x0120ULL) || (offset >= 0x0180ULL && offset < 0x01A0ULL)) {
    const uint64_t base = (offset < 0x0180ULL) ? 0x0100ULL : 0x0180ULL;
    const uint32_t idx = static_cast<uint32_t>((offset - base) >> 2);
    return (idx == 0U) ? 0U : spi_enabled_[idx];
  }

  // `GICD_ISPENDR` / `GICD_ICPENDR` (`0x0200..0x021F` / `0x0280..0x029F`).
  if ((offset >= 0x0200ULL && offset < 0x0220ULL) || (offset >= 0x0280ULL && offset < 0x02A0ULL)) {
    const uint64_t base = (offset < 0x0280ULL) ? 0x0200ULL : 0x0280ULL;
    const uint32_t idx = static_cast<uint32_t>((offset - base) >> 2);
    return (idx == 0U) ? 0U : (spi_sw_pending_[idx] | spi_level_high_[idx]);
  }

  // `GICD_ISACTIVER` / `GICD_ICACTIVER` (`0x0300..0x031F` / `0x0380..0x039F`).
  if ((offset >= 0x0300ULL && offset < 0x0320ULL) || (offset >= 0x0380ULL && offset < 0x03A0ULL)) {
    const uint64_t base = (offset < 0x0380ULL) ? 0x0300ULL : 0x0380ULL;
    const uint32_t idx = static_cast<uint32_t>((offset - base) >> 2);
    return (idx == 0U) ? 0U : spi_active_[idx];
  }

  // `GICD_IPRIORITYR` (`0x0400..0x04FF`, byte/half/word accessible).
  if (offset >= 0x0400ULL && offset < 0x0400ULL + kNumIntids) {
    const uint32_t start = static_cast<uint32_t>(offset - 0x0400ULL);
    uint64_t out = 0ULL;
    for (uint8_t b = 0U; b < size && (start + b) < kNumIntids; ++b) {
      out |= static_cast<uint64_t>(spi_prio_[start + b]) << (b * 8U);
    }
    return out;
  }

  // `GICD_ICFGR` (`0x0C00..0x0C3F`).
  if (offset >= 0x0C00ULL && offset < 0x0C40ULL) {
    const uint32_t idx = static_cast<uint32_t>((offset - 0x0C00ULL) >> 2);
    return spi_icfgr_[idx];
  }

  // `GICD_IROUTER<32..255>` (`0x6100..0x67FF`, 64-bit or split 32-bit).
  if (offset >= 0x6100ULL && offset < 0x6000ULL + static_cast<uint64_t>(kNumIntids) * 8ULL) {
    const uint32_t intid = static_cast<uint32_t>((offset - 0x6000ULL) >> 3);
    const uint64_t val = spi_irouter_[intid];
    if (size == 8U) {
      return val;
    }
    return ((offset & 4ULL) == 0ULL) ? (val & 0xFFFF'FFFFULL) : (val >> 32);
  }

  return 0ULL;
}

void Gicv3::WriteGicd(uint64_t offset, uint8_t size, uint64_t value) {
  bool wake = false;
  {
    std::lock_guard<std::mutex> lock(mu_);

    if (offset == 0x0000ULL) {
      gicd_enable_grp1_ = (value & (kGicdCtlrEnableG0 | kGicdCtlrEnableG1Ns)) != 0ULL;
      wake = RecomputeAllLocked();
    } else if (offset >= 0x0080ULL && offset < 0x00A0ULL) {
      const uint32_t idx = static_cast<uint32_t>((offset - 0x0080ULL) >> 2);
      spi_igroup_[idx] = static_cast<uint32_t>(value);
    } else if (offset >= 0x0100ULL && offset < 0x0120ULL) {
      const uint32_t idx = static_cast<uint32_t>((offset - 0x0100ULL) >> 2);
      if (idx > 0U) {
        spi_enabled_[idx] |= static_cast<uint32_t>(value);
        wake = RecomputeAllLocked();
      }
    } else if (offset >= 0x0180ULL && offset < 0x01A0ULL) {
      const uint32_t idx = static_cast<uint32_t>((offset - 0x0180ULL) >> 2);
      if (idx > 0U) {
        spi_enabled_[idx] &= ~static_cast<uint32_t>(value);
        wake = RecomputeAllLocked();
      }
    } else if (offset >= 0x0200ULL && offset < 0x0220ULL) {
      const uint32_t idx = static_cast<uint32_t>((offset - 0x0200ULL) >> 2);
      if (idx > 0U) {
        spi_sw_pending_[idx] |= static_cast<uint32_t>(value);
        wake = RecomputeAllLocked();
      }
    } else if (offset >= 0x0280ULL && offset < 0x02A0ULL) {
      const uint32_t idx = static_cast<uint32_t>((offset - 0x0280ULL) >> 2);
      if (idx > 0U) {
        spi_sw_pending_[idx] &= ~static_cast<uint32_t>(value);
        wake = RecomputeAllLocked();
      }
    } else if (offset >= 0x0300ULL && offset < 0x0320ULL) {
      const uint32_t idx = static_cast<uint32_t>((offset - 0x0300ULL) >> 2);
      if (idx > 0U) {
        spi_active_[idx] |= static_cast<uint32_t>(value);
        wake = RecomputeAllLocked();
      }
    } else if (offset >= 0x0380ULL && offset < 0x03A0ULL) {
      const uint32_t idx = static_cast<uint32_t>((offset - 0x0380ULL) >> 2);
      if (idx > 0U) {
        spi_active_[idx] &= ~static_cast<uint32_t>(value);
        wake = RecomputeAllLocked();
      }
    } else if (offset >= 0x0400ULL && offset < 0x0400ULL + kNumIntids) {
      const uint32_t start = static_cast<uint32_t>(offset - 0x0400ULL);
      for (uint8_t b = 0U; b < size && (start + b) < kNumIntids; ++b) {
        spi_prio_[start + b] = static_cast<uint8_t>((value >> (b * 8U)) & 0xFFU);
      }
      wake = RecomputeAllLocked();
    } else if (offset >= 0x0C00ULL && offset < 0x0C40ULL) {
      const uint32_t idx = static_cast<uint32_t>((offset - 0x0C00ULL) >> 2);
      if (idx >= 2U) {
        spi_icfgr_[idx] = static_cast<uint32_t>(value) & 0xAAAA'AAAAU;
      }
    } else if (offset >= 0x6100ULL &&
               offset < 0x6000ULL + static_cast<uint64_t>(kNumIntids) * 8ULL) {
      const uint32_t intid = static_cast<uint32_t>((offset - 0x6000ULL) >> 3);
      if (size == 8U) {
        spi_irouter_[intid] = value & 0x0000'00FF'80FF'FFFFULL;
      } else if ((offset & 4ULL) == 0ULL) {
        spi_irouter_[intid] =
            (spi_irouter_[intid] & 0xFFFF'FFFF'0000'0000ULL) | (value & 0x80FF'FFFFULL);
      } else {
        spi_irouter_[intid] =
            (spi_irouter_[intid] & 0x0000'0000'FFFF'FFFFULL) | ((value & 0xFFULL) << 32);
      }
      wake = RecomputeAllLocked();
    }
  }
  NotifyWake(wake);
}

// -----------------------------------------------------------------------------
// Redistributor (`GICR`, 128 KiB per CPU) MMIO Read / Write
// -----------------------------------------------------------------------------

uint64_t Gicv3::ReadGicr(uint64_t offset, uint8_t size) {
  std::lock_guard<std::mutex> lock(mu_);

  const uint32_t cpu_id = static_cast<uint32_t>(offset / kGicrStride);
  if (cpu_id >= num_cpus_) {
    return 0ULL;
  }

  const uint64_t local = offset % kGicrStride;
  const CpuGicState& cs = cpus_[cpu_id];

  // RD_base frame (`+0x00000..+0x0FFFF`).
  if (local < 0x10000ULL) {
    if (local == 0x0000ULL) {
      return cs.lpis_enabled ? 1ULL : 0ULL;  // `GICR_CTLR` (`EnableLPIs` bit 0, `RWP = 0`)
    }
    if (local == 0x0004ULL) {
      return kGicv3Iidr;
    }
    if (local >= 0x0008ULL && local < 0x0010ULL) {
      // `GICR_TYPER` (64-bit): PLPIS = 1 (when ITS enabled), Last in [4],
      // ProcNum = cpu_id in [23:8], Aff0 = cpu_id in [39:32].
      const uint64_t typer = ((its_ != nullptr) ? 1ULL : 0ULL) |
                             ((cpu_id + 1U == num_cpus_) ? (uint64_t{1} << 4) : 0ULL) |
                             (static_cast<uint64_t>(cpu_id) << 8) |
                             (static_cast<uint64_t>(cpu_id) << 32);
      return ReadReg64Slice(typer, local, size);
    }
    if (local == 0x0014ULL) {
      return cs.processor_sleep ? (kGicrWakerProcessorSleep | kGicrWakerChildrenAsleep) : 0ULL;
    }
    if (local >= 0x0070ULL && local < 0x0078ULL) {
      return ReadReg64Slice(cs.propbaser, local, size);
    }
    if (local >= 0x0078ULL && local < 0x0080ULL) {
      // Clear `PTZ` (bit 62) on readback per ARM IHI 0069.
      return ReadReg64Slice(cs.pendbaser & ~kPendbaserPtzBit, local, size);
    }
    if (local == 0xFFE8ULL) {
      return kGicv3Pidr2;
    }
    return 0ULL;
  }

  // SGI_base frame (`+0x10000..+0x1FFFF`).
  const uint64_t sgi_off = local - 0x10000ULL;
  if (sgi_off == 0x0080ULL) {
    return cs.igroup;
  }
  if (sgi_off == 0x0100ULL || sgi_off == 0x0180ULL) {
    return cs.enabled;
  }
  if (sgi_off == 0x0200ULL || sgi_off == 0x0280ULL) {
    return cs.sw_pending | cs.level_high;
  }
  if (sgi_off == 0x0300ULL || sgi_off == 0x0380ULL) {
    return cs.active;
  }
  if (sgi_off >= 0x0400ULL && sgi_off < 0x0420ULL) {
    const uint32_t start = static_cast<uint32_t>(sgi_off - 0x0400ULL);
    uint64_t out = 0ULL;
    for (uint8_t b = 0U; b < size && (start + b) < 32U; ++b) {
      out |= static_cast<uint64_t>(cs.prio[start + b]) << (b * 8U);
    }
    return out;
  }
  if (sgi_off == 0x0C00ULL) {
    return 0xAAAA'AAAAU;  // SGIs `0..15` are always edge-triggered.
  }
  if (sgi_off == 0x0C04ULL) {
    return cs.icfgr1;
  }
  return 0ULL;
}

void Gicv3::WriteGicr(uint64_t offset, uint8_t size, uint64_t value) {
  const uint32_t cpu_id = static_cast<uint32_t>(offset / kGicrStride);
  if (cpu_id >= num_cpus_) {
    return;
  }

  bool wake = false;
  {
    std::lock_guard<std::mutex> lock(mu_);
    const uint64_t local = offset % kGicrStride;
    CpuGicState& cs = cpus_[cpu_id];

    if (local < 0x10000ULL) {
      if (local == 0x0000ULL) {
        cs.lpis_enabled = (value & 1ULL) != 0ULL;
        wake = RecomputeCpuLocked(cpu_id);
      } else if (local == 0x0014ULL) {
        cs.processor_sleep = (value & kGicrWakerProcessorSleep) != 0ULL;
        wake = RecomputeCpuLocked(cpu_id);
      } else if (local == 0x0040ULL) {
        wake = SetLpiPendingLocked(cpu_id, static_cast<uint32_t>(value), true);
      } else if (local == 0x0048ULL) {
        wake = SetLpiPendingLocked(cpu_id, static_cast<uint32_t>(value), false);
      } else if (local >= 0x0070ULL && local < 0x0078ULL) {
        WriteReg64Slice(cs.propbaser, local, size, value);
      } else if (local >= 0x0078ULL && local < 0x0080ULL) {
        WriteReg64Slice(cs.pendbaser, local, size, value);
      } else if (local == 0x00A0ULL) {
        wake = RefreshLpiConfigLocked(cpu_id, static_cast<uint32_t>(value));
      } else if (local == 0x00B0ULL) {
        wake = RefreshAllLpiConfigsLocked(cpu_id);
      }
    } else {
      const uint64_t sgi_off = local - 0x10000ULL;
      if (sgi_off == 0x0080ULL) {
        cs.igroup = static_cast<uint32_t>(value);
      } else if (sgi_off == 0x0100ULL) {
        cs.enabled |= static_cast<uint32_t>(value);
        wake = RecomputeCpuLocked(cpu_id);
      } else if (sgi_off == 0x0180ULL) {
        cs.enabled &= ~static_cast<uint32_t>(value);
        wake = RecomputeCpuLocked(cpu_id);
      } else if (sgi_off == 0x0200ULL) {
        cs.sw_pending |= static_cast<uint32_t>(value);
        wake = RecomputeCpuLocked(cpu_id);
      } else if (sgi_off == 0x0280ULL) {
        cs.sw_pending &= ~static_cast<uint32_t>(value);
        wake = RecomputeCpuLocked(cpu_id);
      } else if (sgi_off == 0x0300ULL) {
        cs.active |= static_cast<uint32_t>(value);
        wake = RecomputeCpuLocked(cpu_id);
      } else if (sgi_off == 0x0380ULL) {
        cs.active &= ~static_cast<uint32_t>(value);
        wake = RecomputeCpuLocked(cpu_id);
      } else if (sgi_off >= 0x0400ULL && sgi_off < 0x0420ULL) {
        const uint32_t start = static_cast<uint32_t>(sgi_off - 0x0400ULL);
        for (uint8_t b = 0U; b < size && (start + b) < 32U; ++b) {
          cs.prio[start + b] = static_cast<uint8_t>((value >> (b * 8U)) & 0xFFU);
        }
        wake = RecomputeCpuLocked(cpu_id);
      } else if (sgi_off == 0x0C04ULL) {
        cs.icfgr1 = static_cast<uint32_t>(value) & 0xAAAA'AAAAU;
      }
    }
  }
  NotifyWake(wake);
}

// -----------------------------------------------------------------------------
// ITS (`GITS`, 128 KiB) MMIO Read / Write
// -----------------------------------------------------------------------------

uint64_t Gicv3::ReadGits(uint64_t offset, uint8_t size) {
  if (its_ == nullptr) {
    return 0ULL;
  }
  std::lock_guard<std::mutex> lock(mu_);
  return its_->ReadMmioLocked(offset, size);
}

void Gicv3::WriteGits(uint64_t offset, uint8_t size, uint64_t value) {
  if (its_ == nullptr) {
    return;
  }
  bool wake = false;
  {
    std::lock_guard<std::mutex> lock(mu_);
    wake = its_->WriteMmioLocked(offset, size, value, bus_);
  }
  NotifyWake(wake);
}

// -----------------------------------------------------------------------------
// Per-CPU `ICC_*_EL1` System Register Bridge
// -----------------------------------------------------------------------------

bool Gicv3::ReadIcc(uint32_t cpu_id, uint16_t key, uint64_t& val_out) noexcept {
  if (cpu_id >= num_cpus_) {
    return false;
  }

  // Refresh live Generic Timer PPIs on `cpu_id`'s own thread before claiming or
  // inspecting the highest-priority pending interrupt.
  if (key == kIccIar1El1 || key == kIccHppir1El1) {
    RefreshCpuTimersUnlocked(cpu_id);
  }

  std::lock_guard<std::mutex> lock(mu_);
  CpuGicState& cs = cpus_[cpu_id];

  switch (key) {
    case kIccSreEl1:
      val_out = 0x7ULL;  // SRE=1 | DFB=1 | DIB=1
      return true;
    case kIccPmrEl1:
      val_out = cs.icc_pmr;
      return true;
    case kIccBpr0El1:
      val_out = cs.icc_bpr0;
      return true;
    case kIccBpr1El1:
      val_out = cs.icc_bpr1;
      return true;
    case kIccCtlrEl1:
      // `PRIbits = 7` (8 priority bits), `IDbits = 0` (16-bit INTIDs), `EOImode` at bit 1.
      val_out = (uint64_t{7} << 8) | (cs.icc_eoi_mode ? (uint64_t{1} << 1) : 0ULL);
      return true;
    case kIccIgrpen0El1:
      val_out = 0ULL;
      return true;
    case kIccIgrpen1El1:
      val_out = cs.icc_igrpen1 ? 1ULL : 0ULL;
      return true;
    case kIccRprEl1:
      val_out = cs.RunningPriority();
      return true;
    case kIccIar0El1:
    case kIccHppir0El1:
      val_out = kSpuriousIntid;
      return true;
    case kIccHppir1El1: {
      uint8_t p = 0xFFU;
      val_out = FindHighestPendingLocked(cpu_id, p);
      return true;
    }
    case kIccIar1El1: {
      uint8_t prio = 0xFFU;
      const uint32_t intid = FindHighestPendingLocked(cpu_id, prio);
      const uint8_t threshold = std::min(cs.icc_pmr, cs.RunningPriority());
      if (!cs.icc_igrpen1 || intid == kSpuriousIntid || prio >= threshold) {
        val_out = kSpuriousIntid;
        return true;
      }

      // Transition claimed INTID: LPIs (`>= 8192`) are always edge-triggered
      // with no Active state (ARM IHI 0069 §5.1); SGI/PPI/SPI enter Active.
      if (intid >= kFirstLpi) {
        if (auto it = cs.lpis.find(intid); it != cs.lpis.end()) {
          it->second.pending = false;
        }
      } else if (intid < kFirstSpi) {
        const uint32_t bit = uint32_t{1} << intid;
        cs.active |= bit;
        if (intid < kFirstPpi || IsPpiEdge(cs.icfgr1, intid)) {
          cs.sw_pending &= ~bit;
        }
      } else {
        SetBit(spi_active_, intid);
        if (IsSpiEdge(spi_icfgr_, intid)) {
          ClearBit(spi_sw_pending_, intid);
        }
      }

      if (cs.active_prio_depth < cs.active_prio_stack.size()) {
        cs.active_prio_stack[cs.active_prio_depth++] = prio;
      }
      const uint32_t group_prio = prio >> 3;  // 0..31
      cs.icc_ap1r[0] |= (uint32_t{1} << group_prio);

      (void)RecomputeCpuLocked(cpu_id);
      val_out = intid;
      return true;
    }
    default:
      if (key >= kIccAp0r0El1 && key <= kIccAp0r3El1) {
        val_out = cs.icc_ap0r[key - kIccAp0r0El1];
        return true;
      }
      if (key >= kIccAp1r0El1 && key <= kIccAp1r3El1) {
        val_out = cs.icc_ap1r[key - kIccAp1r0El1];
        return true;
      }
      return false;
  }
}

bool Gicv3::WriteIcc(uint32_t cpu_id, uint16_t key, uint64_t val) noexcept {
  if (cpu_id >= num_cpus_) {
    return false;
  }

  // Refresh live Generic Timer PPIs before `EOIR1`/`DIR` so newly reprogrammed
  // `CNTV_CVAL_EL0` / `CNTV_CTL_EL0` deasserts PPI 27 before deactivation!
  if (key == kIccEoir1El1 || key == kIccDirEl1) {
    RefreshCpuTimersUnlocked(cpu_id);
  }

  bool wake = false;
  bool ok = true;
  {
    std::lock_guard<std::mutex> lock(mu_);
    CpuGicState& cs = cpus_[cpu_id];

    switch (key) {
      case kIccSreEl1:
      case kIccIgrpen0El1:
      case kIccEoir0El1:
      case kIccSgi0rEl1:
        break;
      case kIccPmrEl1:
        cs.icc_pmr = static_cast<uint8_t>(val & 0xFFU);
        wake = RecomputeCpuLocked(cpu_id);
        break;
      case kIccBpr0El1:
        cs.icc_bpr0 = static_cast<uint8_t>(val & 7U);
        break;
      case kIccBpr1El1:
        cs.icc_bpr1 = static_cast<uint8_t>(val & 7U);
        break;
      case kIccCtlrEl1:
        cs.icc_eoi_mode = ((val >> 1) & 1ULL) != 0ULL;
        break;
      case kIccIgrpen1El1:
        cs.icc_igrpen1 = (val & 1ULL) != 0ULL;
        wake = RecomputeCpuLocked(cpu_id);
        break;
      case kIccEoir1El1: {
        const uint32_t intid = static_cast<uint32_t>(val & 0xFF'FFFFU);
        if (cs.active_prio_depth > 0U) {
          const uint8_t popped = cs.active_prio_stack[--cs.active_prio_depth];
          cs.icc_ap1r[0] &= ~(uint32_t{1} << (popped >> 3));
        }
        if (!cs.icc_eoi_mode && intid < kNumIntids) {
          if (intid < kFirstSpi) {
            cs.active &= ~(uint32_t{1} << intid);
          } else {
            ClearBit(spi_active_, intid);
          }
        }
        wake = RecomputeCpuLocked(cpu_id);
        break;
      }
      case kIccDirEl1: {
        const uint32_t intid = static_cast<uint32_t>(val & 0xFF'FFFFU);
        if (intid < kFirstSpi) {
          cs.active &= ~(uint32_t{1} << intid);
        } else if (intid < kNumIntids) {
          ClearBit(spi_active_, intid);
        }
        wake = RecomputeCpuLocked(cpu_id);
        break;
      }
      case kIccSgi1rEl1:
      case kIccAsgi1rEl1: {
        const uint32_t sgi_id = static_cast<uint32_t>((val >> 24) & 0xFULL);
        const bool irm = ((val >> 40) & 1ULL) != 0ULL;
        const uint32_t aff1 = static_cast<uint32_t>((val >> 16) & 0xFFULL);
        const uint32_t target_list = static_cast<uint32_t>(val & 0xFFFFULL);
        const uint32_t bit = uint32_t{1} << sgi_id;

        if (irm) {
          for (uint32_t t = 0U; t < num_cpus_; ++t) {
            if (t == cpu_id) {
              continue;
            }
            cpus_[t].sw_pending |= bit;
            if (RecomputeCpuLocked(t)) {
              wake = true;
            }
          }
        } else if (aff1 == 0U) {
          for (uint32_t t = 0U; t < num_cpus_ && t < 16U; ++t) {
            if ((target_list & (uint32_t{1} << t)) == 0U) {
              continue;
            }
            cpus_[t].sw_pending |= bit;
            if (RecomputeCpuLocked(t)) {
              wake = true;
            }
          }
        }
        break;
      }
      default:
        if (key >= kIccAp0r0El1 && key <= kIccAp0r3El1) {
          cs.icc_ap0r[key - kIccAp0r0El1] = static_cast<uint32_t>(val);
        } else if (key >= kIccAp1r0El1 && key <= kIccAp1r3El1) {
          cs.icc_ap1r[key - kIccAp1r0El1] = static_cast<uint32_t>(val);
        } else {
          ok = false;
        }
        break;
    }
  }

  NotifyWake(wake);
  return ok;
}

}  // namespace prism
