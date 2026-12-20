// =============================================================================
// hw/intc/x86_apic.cpp — Cohesive x86_64 xAPIC, IOAPIC, Timer & MSI Controller
// =============================================================================

#include "hw/intc/x86_apic.hpp"

#include <algorithm>
#include <bit>
#include <utility>

#include "core/mmu/address_space.hpp"

namespace prism {

namespace {

// IOAPIC MMIO register offsets (Intel 82093AA §3.1).
constexpr uint64_t kIoapicRegSelOffset = 0x00ULL;
constexpr uint64_t kIoapicWinOffset = 0x10ULL;

// IOAPIC indirect register indices (Intel 82093AA §3.2).
constexpr uint8_t kIoapicRegId = 0x00U;
constexpr uint8_t kIoapicRegVer = 0x01U;
constexpr uint8_t kIoapicRegArb = 0x02U;
constexpr uint8_t kIoapicRegRedTblBase = 0x10U;
constexpr uint8_t kIoapicRegRedTblEnd =
    static_cast<uint8_t>(kIoapicRegRedTblBase + X86ApicController::kNumIoapicPins * 2U);

// `IOAPICVER`: version `0x11`, max redirection entry `23` (24 pins total).
constexpr uint32_t kIoapicVersionVal = ((X86ApicController::kNumIoapicPins - 1U) << 16) | 0x11U;

// `IOREDTBL` low 32-bit field masks.
constexpr uint64_t kIoapicRedirVectorMask = 0xFFULL;
constexpr uint64_t kIoapicRedirRemoteIrr = uint64_t{1} << 14;
constexpr uint64_t kIoapicRedirTriggerLevel = uint64_t{1} << 15;
constexpr uint64_t kIoapicRedirMask = uint64_t{1} << 16;
// Writable low bits: vector[7:0], delivery_mode[10:8], dest_mode[11], polarity[13],
// trigger_mode[15], mask[16]. Bits 12 (`delivery_status`) and 14 (`remote_irr`) are RO.
constexpr uint32_t kIoapicRedirLoWriteMask = 0x0001'AFFFU;
constexpr uint32_t kIoapicRedirHiWriteMask = 0xFF00'0000U;

// Local APIC MMIO register offsets (Intel SDM Vol. 3A Table 10-1).
constexpr uint32_t kLapicRegId = 0x020U;
constexpr uint32_t kLapicRegVersion = 0x030U;
constexpr uint32_t kLapicRegTpr = 0x080U;
constexpr uint32_t kLapicRegApr = 0x090U;
constexpr uint32_t kLapicRegPpr = 0x0A0U;
constexpr uint32_t kLapicRegEoi = 0x0B0U;
constexpr uint32_t kLapicRegLdr = 0x0D0U;
constexpr uint32_t kLapicRegDfr = 0x0E0U;
constexpr uint32_t kLapicRegSvr = 0x0F0U;
constexpr uint32_t kLapicRegIsrBase = 0x100U;
constexpr uint32_t kLapicRegTmrBase = 0x180U;
constexpr uint32_t kLapicRegIrrBase = 0x200U;
constexpr uint32_t kLapicRegEsr = 0x280U;
constexpr uint32_t kLapicRegIcrLo = 0x300U;
constexpr uint32_t kLapicRegIcrHi = 0x310U;
constexpr uint32_t kLapicRegLvtTimer = 0x320U;
constexpr uint32_t kLapicRegLvtThermal = 0x330U;
constexpr uint32_t kLapicRegLvtPerf = 0x340U;
constexpr uint32_t kLapicRegLvtLint0 = 0x350U;
constexpr uint32_t kLapicRegLvtLint1 = 0x360U;
constexpr uint32_t kLapicRegLvtError = 0x370U;
constexpr uint32_t kLapicRegTimerIcr = 0x380U;
constexpr uint32_t kLapicRegTimerCcr = 0x390U;
constexpr uint32_t kLapicRegTimerDcr = 0x3E0U;

// `APIC_VERSION`: version `0x14`, max LVT entry `5` (6 LVT registers).
constexpr uint32_t kLapicVersionVal = 0x0005'0014U;

// `APIC_SVR` bits.
constexpr uint32_t kSvrEnableBit = 1U << 8;
constexpr uint32_t kSvrWriteMask = 0x0000'13FFU;

// `LVT` / `ICR` field bits and delivery modes.
constexpr uint32_t kLvtMaskBit = 1U << 16;
constexpr uint32_t kLvtTimerModeShift = 17U;
constexpr uint32_t kLvtTimerModeMask = 3U << kLvtTimerModeShift;
constexpr uint32_t kLvtTimerWriteMask = 0x0007'00FFU;
constexpr uint32_t kLvtGenericWriteMask = 0x0001'A7FFU;

constexpr uint32_t kTimerModePeriodic = 1U;
constexpr uint32_t kTimerModeTscDeadline = 2U;

constexpr uint32_t kDeliveryModeFixed = 0U;
constexpr uint32_t kDeliveryModeLowestPrio = 1U;
constexpr uint32_t kDeliveryModeNmi = 4U;
constexpr uint32_t kDeliveryModeInit = 5U;
constexpr uint32_t kDeliveryModeSipi = 6U;

constexpr uint32_t kIcrDestModeLogical = 1U << 11;
constexpr uint32_t kIcrDeliveryStatus = 1U << 12;
constexpr uint32_t kIcrLevelAssert = 1U << 14;
constexpr uint32_t kIcrTriggerLevel = 1U << 15;

// Vectors 0..15 are reserved for CPU exceptions and ignored by APIC delivery.
constexpr uint8_t kMinApicVector = 16U;

constexpr bool TestVecBit(const std::array<uint32_t, 8>& words, uint8_t vec) noexcept {
  return ((words[vec >> 5] >> (vec & 31U)) & 1U) != 0U;
}

constexpr void SetVecBit(std::array<uint32_t, 8>& words, uint8_t vec) noexcept {
  words[vec >> 5] |= (uint32_t{1} << (vec & 31U));
}

constexpr void ClearVecBit(std::array<uint32_t, 8>& words, uint8_t vec) noexcept {
  words[vec >> 5] &= ~(uint32_t{1} << (vec & 31U));
}

constexpr int HighestVecBit(const std::array<uint32_t, 8>& words) noexcept {
  for (int i = 7; i >= 0; --i) {
    if (words[static_cast<size_t>(i)] != 0U) {
      return (i * 32) + (std::bit_width(words[static_cast<size_t>(i)]) - 1);
    }
  }
  return -1;
}

// Decodes `TIMER_DCR` (`[3]` and `[1:0]`) per Intel SDM Vol. 3A Figure 10-10.
constexpr std::array<uint64_t, 8> kTimerDivisors = {2ULL,  4ULL,  8ULL,   16ULL,
                                                    32ULL, 64ULL, 128ULL, 1ULL};

constexpr uint64_t TimerDivisor(uint32_t dcr) noexcept {
  const uint32_t code = ((dcr & 0x8U) >> 1) | (dcr & 0x3U);
  return kTimerDivisors[code & 7U];
}

constexpr uint64_t ReadReg32Slice(uint32_t reg, uint64_t byte_off, uint8_t size) noexcept {
  if (byte_off >= 4ULL) {
    return 0ULL;
  }
  return (static_cast<uint64_t>(reg) >> (byte_off * 8ULL)) & WidthMask(size);
}

constexpr uint32_t MergeReg32Slice(uint32_t old_reg, uint64_t byte_off, uint8_t size,
                                   uint64_t val) noexcept {
  if (byte_off >= 4ULL) {
    return old_reg;
  }
  if (size >= 4U && byte_off == 0ULL) {
    return static_cast<uint32_t>(val);
  }
  const uint64_t shift = byte_off * 8ULL;
  const uint32_t mask = static_cast<uint32_t>(WidthMask(size) << shift);
  return (old_reg & ~mask) | (static_cast<uint32_t>(val << shift) & mask);
}

}  // namespace

// -----------------------------------------------------------------------------
// CpuTarget Adapter Forwarding to `X86ApicController`
// -----------------------------------------------------------------------------

uint8_t X86ApicController::CpuTarget::ReadTpr() const noexcept {
  return parent_.ReadTpr(cpu_id_);
}

void X86ApicController::CpuTarget::WriteTpr(uint8_t tpr) noexcept {
  parent_.WriteTpr(cpu_id_, tpr);
}

uint64_t X86ApicController::CpuTarget::ReadApicBase() const noexcept {
  return parent_.ReadApicBase(cpu_id_);
}

void X86ApicController::CpuTarget::WriteApicBase(uint64_t val) noexcept {
  parent_.WriteApicBase(cpu_id_, val);
}

uint64_t X86ApicController::CpuTarget::ReadTscDeadline() const noexcept {
  return parent_.ReadTscDeadline(cpu_id_);
}

void X86ApicController::CpuTarget::WriteTscDeadline(uint64_t deadline) noexcept {
  parent_.WriteTscDeadline(cpu_id_, deadline);
}

bool X86ApicController::CpuTarget::AcknowledgePendingVector(uint8_t& vector_out) noexcept {
  return parent_.AcknowledgePendingVector(cpu_id_, vector_out);
}

bool X86ApicController::CpuTarget::HasPendingInterrupt(bool if_enabled) const noexcept {
  return parent_.HasPendingInterrupt(cpu_id_, if_enabled);
}

bool X86ApicController::CpuTarget::HasPendingNmi() const noexcept {
  return parent_.HasPendingNmi(cpu_id_);
}

void X86ApicController::CpuTarget::ConsumePendingNmi() noexcept {
  parent_.ConsumePendingNmi(cpu_id_);
}

uint64_t X86ApicController::CpuTarget::TimerDeadline() const noexcept {
  return parent_.TimerDeadline(cpu_id_);
}

uint64_t X86ApicController::CpuTarget::ReadMmio(uint64_t offset, uint8_t size) noexcept {
  return parent_.ReadLapic(cpu_id_, offset, size);
}

uint64_t X86ApicController::CpuTarget::PeekMmio(uint64_t offset, uint8_t size) const noexcept {
  return parent_.PeekLapic(cpu_id_, offset, size);
}

void X86ApicController::CpuTarget::WriteMmio(uint64_t offset, uint8_t size, uint64_t val) noexcept {
  parent_.WriteLapic(cpu_id_, offset, size, val);
}

void X86ApicController::CpuTarget::PollTimer(uint64_t now_ticks) noexcept {
  parent_.PollTimers(cpu_id_, now_ticks);
}

// -----------------------------------------------------------------------------
// Lifecycle, Registration & Callbacks
// -----------------------------------------------------------------------------

X86ApicController::X86ApicController(uint32_t num_cpus, CounterNowFn counter_now_fn,
                                     uint64_t lapic_base, uint64_t ioapic_base)
    : num_cpus_(std::clamp(num_cpus, 1U, kMaxCpus)),
      lapic_base_(lapic_base & ~kPageMask),
      ioapic_base_(ioapic_base & ~kPageMask),
      counter_now_fn_(std::move(counter_now_fn)),
      ioapic_view_(*this),
      lapic_view_(*this) {
  cpu_targets_.reserve(num_cpus_);
  for (uint32_t c = 0U; c < num_cpus_; ++c) {
    cpu_targets_.emplace_back(*this, c);
  }
  Reset();
}

Status X86ApicController::RegisterMmio(AddressSpace& bus) {
  if (const Status st = bus.RegisterMmio(ioapic_base_, kIoapicSize, &ioapic_view_); !st.IsOk()) {
    return st;
  }
  return bus.RegisterMmio(lapic_base_, kLapicSize, &lapic_view_);
}

void X86ApicController::SetIrqWakeCallback(std::function<void()> cb) {
  std::lock_guard<std::mutex> lock(mu_);
  irq_wake_cb_ = std::move(cb);
}

void X86ApicController::SetInitCallback(InitCallback cb) {
  std::lock_guard<std::mutex> lock(mu_);
  on_init_cb_ = std::move(cb);
}

void X86ApicController::SetSipiCallback(SipiCallback cb) {
  std::lock_guard<std::mutex> lock(mu_);
  on_sipi_cb_ = std::move(cb);
}

void X86ApicController::SetCounterSource(CounterNowFn counter_now_fn) {
  std::lock_guard<std::mutex> lock(mu_);
  counter_now_fn_ = std::move(counter_now_fn);
}

void X86ApicController::Reset() {
  std::lock_guard<std::mutex> lock(mu_);
  ioapic_id_ = 0U;
  ioapic_regsel_ = 0U;
  ioapic_redtbl_.fill(kIoapicRedirMask);
  ioapic_level_.fill(false);

  for (uint32_t c = 0U; c < kMaxCpus; ++c) {
    ResetLapicLocked(c);
  }
}

void X86ApicController::ResetLapicLocked(uint32_t cpu_id) noexcept {
  LapicState& lapic = lapics_[cpu_id];
  lapic = LapicState{};
  lapic.apic_id = cpu_id << 24;
  lapic.apic_base = lapic_base_ | kApicBaseEnableBit | ((cpu_id == 0U) ? kApicBaseBspBit : 0ULL);
  nmi_pending_atomic_[cpu_id].store(false, std::memory_order_release);
  wake_pending_[cpu_id].store(false, std::memory_order_release);
  timer_deadline_[cpu_id].store(UINT64_MAX, std::memory_order_release);
}

uint64_t X86ApicController::ReadCounterUnlocked() const {
  CounterNowFn fn;
  {
    std::lock_guard<std::mutex> lock(mu_);
    fn = counter_now_fn_;
  }
  return fn ? fn() : 0ULL;
}

void X86ApicController::CaptureCallbacksLocked(PendingEvents& events) const {
  if (events.wake) {
    events.wake_cb = irq_wake_cb_;
  }
  if (events.init_mask != 0U) {
    events.init_cb = on_init_cb_;
  }
  if (events.sipi_mask != 0U) {
    events.sipi_cb = on_sipi_cb_;
  }
}

void X86ApicController::DispatchEvents(PendingEvents& events) const noexcept {
  // Always invoke INIT/SIPI state transitions strictly BEFORE `wake_cb()` so
  // `X86Cpu::power_state_` updates are already visible when `NotifyWakeAll()`
  // wakes sleeping threads out of `HandleWfiIdle()` or `WaitWhilePoweredOff()`.
  if (events.init_mask != 0U && events.init_cb) {
    for (uint32_t c = 0U; c < num_cpus_; ++c) {
      if ((events.init_mask & (uint32_t{1} << c)) != 0U) {
        events.init_cb(c);
      }
    }
  }
  if (events.sipi_mask != 0U && events.sipi_cb) {
    for (uint32_t c = 0U; c < num_cpus_; ++c) {
      if ((events.sipi_mask & (uint32_t{1} << c)) != 0U) {
        events.sipi_cb(c, events.sipi_vectors[c]);
      }
    }
  }
  if (events.wake && events.wake_cb) {
    events.wake_cb();
  }
}

// -----------------------------------------------------------------------------
// Priority, Wake Tracking & Delivery Helpers
// -----------------------------------------------------------------------------

uint8_t X86ApicController::ComputePprLocked(const LapicState& lapic) const noexcept {
  const int highest_isr = HighestVecBit(lapic.isr);
  const uint8_t isr_class = (highest_isr >= 0) ? static_cast<uint8_t>(highest_isr & 0xF0) : 0U;
  const uint8_t tpr_class = static_cast<uint8_t>(lapic.tpr & 0xF0U);
  return std::max(tpr_class, isr_class);
}

bool X86ApicController::HasDeliverableIrqLocked(const LapicState& lapic) const noexcept {
  if ((lapic.apic_base & kApicBaseEnableBit) == 0ULL || (lapic.svr & kSvrEnableBit) == 0U) {
    return false;
  }
  const int highest_irr = HighestVecBit(lapic.irr);
  if (highest_irr < static_cast<int>(kMinApicVector)) {
    return false;
  }
  return (static_cast<uint8_t>(highest_irr) >> 4) > (ComputePprLocked(lapic) >> 4);
}

void X86ApicController::UpdateTimerDeadlineAtomicLocked(uint32_t cpu_id) noexcept {
  if (cpu_id >= num_cpus_) {
    return;
  }
  const LapicState& lapic = lapics_[cpu_id];
  const bool visible = lapic.timer_active && ((lapic.lvt_timer & kLvtMaskBit) == 0U) &&
                       ((lapic.svr & kSvrEnableBit) != 0U) &&
                       ((lapic.apic_base & kApicBaseEnableBit) != 0ULL);
  timer_deadline_[cpu_id].store(visible ? lapic.active_deadline : UINT64_MAX,
                                std::memory_order_release);
}

void X86ApicController::UpdateWakeAtomicLocked(uint32_t cpu_id, PendingEvents& events) noexcept {
  if (cpu_id >= num_cpus_) {
    return;
  }
  const LapicState& lapic = lapics_[cpu_id];
  const bool prev = wake_pending_[cpu_id].load(std::memory_order_relaxed);
  const bool now = lapic.nmi_pending || HasDeliverableIrqLocked(lapic);
  wake_pending_[cpu_id].store(now, std::memory_order_release);
  if (!prev && now) {
    events.wake = true;
  }
}

uint32_t X86ApicController::MatchDestinationLocked(uint8_t dest_field,
                                                   bool is_logical) const noexcept {
  const uint32_t all_mask = (uint32_t{1} << num_cpus_) - 1U;
  if (!is_logical) {
    if (dest_field == 0xFFU) {
      return all_mask;
    }
    uint32_t mask = 0U;
    for (uint32_t c = 0U; c < num_cpus_; ++c) {
      if (((lapics_[c].apic_id >> 24) & 0xFFU) == dest_field) {
        mask |= (uint32_t{1} << c);
      }
    }
    return mask;
  }

  uint32_t mask = 0U;
  for (uint32_t c = 0U; c < num_cpus_; ++c) {
    const uint8_t ldr = static_cast<uint8_t>((lapics_[c].ldr >> 24) & 0xFFU);
    const uint8_t dfr = static_cast<uint8_t>((lapics_[c].dfr >> 28) & 0x0FU);
    if (dfr == 0x0FU) {
      // Flat logical destination model.
      if ((ldr & dest_field) != 0U) {
        mask |= (uint32_t{1} << c);
      }
    } else if (dfr == 0x00U) {
      // Cluster logical destination model (upper nibble cluster, lower nibble mask).
      // Per Intel SDM Vol. 3A §10.6.2.2, `0xFF` broadcasts to all clusters/CPUs.
      if (dest_field == 0xFFU ||
          (((ldr & 0xF0U) == (dest_field & 0xF0U)) && ((ldr & dest_field & 0x0FU) != 0U))) {
        mask |= (uint32_t{1} << c);
      }
    }
  }
  return mask;
}

bool X86ApicController::DeliverFixedToCpuLocked(uint32_t cpu_id, uint8_t vector,
                                                bool level_triggered,
                                                PendingEvents& events) noexcept {
  if (cpu_id >= num_cpus_ || vector < kMinApicVector) {
    return false;
  }
  LapicState& lapic = lapics_[cpu_id];
  if ((lapic.apic_base & kApicBaseEnableBit) == 0ULL) {
    return false;
  }
  SetVecBit(lapic.irr, vector);
  if (level_triggered) {
    SetVecBit(lapic.tmr, vector);
  } else {
    ClearVecBit(lapic.tmr, vector);
  }
  UpdateWakeAtomicLocked(cpu_id, events);
  return true;
}

bool X86ApicController::DeliverMessageLocked(uint32_t target_mask, uint32_t delivery_mode,
                                             uint8_t vector, bool level_triggered,
                                             PendingEvents& events) noexcept {
  target_mask &= (uint32_t{1} << num_cpus_) - 1U;
  if (target_mask == 0U) {
    return false;
  }

  switch (delivery_mode) {
    case kDeliveryModeFixed: {
      if (vector < kMinApicVector) {
        return false;
      }
      bool delivered = false;
      for (uint32_t c = 0U; c < num_cpus_; ++c) {
        if ((target_mask & (uint32_t{1} << c)) != 0U) {
          delivered |= DeliverFixedToCpuLocked(c, vector, level_triggered, events);
        }
      }
      return delivered;
    }

    case kDeliveryModeLowestPrio: {
      if (vector < kMinApicVector) {
        return false;
      }
      uint32_t best_cpu = num_cpus_;
      uint8_t best_ppr = 0xFFU;
      for (uint32_t c = 0U; c < num_cpus_; ++c) {
        if ((target_mask & (uint32_t{1} << c)) == 0U ||
            (lapics_[c].apic_base & kApicBaseEnableBit) == 0ULL ||
            (lapics_[c].svr & kSvrEnableBit) == 0U) {
          continue;
        }
        const uint8_t ppr = ComputePprLocked(lapics_[c]);
        if (best_cpu == num_cpus_ || ppr < best_ppr) {
          best_cpu = c;
          best_ppr = ppr;
        }
      }
      if (best_cpu < num_cpus_) {
        return DeliverFixedToCpuLocked(best_cpu, vector, level_triggered, events);
      }
      return false;
    }

    case kDeliveryModeNmi:
      for (uint32_t c = 0U; c < num_cpus_; ++c) {
        if ((target_mask & (uint32_t{1} << c)) == 0U) {
          continue;
        }
        const bool was_nmi = lapics_[c].nmi_pending;
        lapics_[c].nmi_pending = true;
        nmi_pending_atomic_[c].store(true, std::memory_order_release);
        UpdateWakeAtomicLocked(c, events);
        if (!was_nmi) {
          // Ensure an NMI wakes a halted CPU even if a maskable IRQ was already latched.
          events.wake = true;
        }
      }
      return true;

    case kDeliveryModeInit:
      for (uint32_t c = 0U; c < num_cpus_; ++c) {
        if ((target_mask & (uint32_t{1} << c)) == 0U) {
          continue;
        }
        LapicState& lapic = lapics_[c];
        const uint32_t saved_apic_id = lapic.apic_id;
        const uint64_t saved_apic_base = lapic.apic_base;
        // Per Intel SDM Vol. 3A Table 10-7, INIT resets LAPIC registers
        // (including SVR[8]=0, LDR=0, DFR=0xFFFFFFFF, masked LVTs, timers, and
        // ESR) while preserving APIC ID and IA32_APIC_BASE so an INIT-parked AP
        // cannot absorb Lowest-Priority / RH=1 interrupts.
        lapic = LapicState{};
        lapic.apic_id = saved_apic_id;
        lapic.apic_base = saved_apic_base;
        nmi_pending_atomic_[c].store(false, std::memory_order_release);
        timer_deadline_[c].store(UINT64_MAX, std::memory_order_release);
        wake_pending_[c].store(false, std::memory_order_release);
        events.init_mask |= (uint32_t{1} << c);
        events.wake = true;
      }
      return true;

    case kDeliveryModeSipi:
      for (uint32_t c = 0U; c < num_cpus_; ++c) {
        if ((target_mask & (uint32_t{1} << c)) != 0U) {
          events.sipi_mask |= (uint32_t{1} << c);
          events.sipi_vectors[c] = vector;
          events.wake = true;
        }
      }
      return true;

    default:
      return false;
  }
}

// -----------------------------------------------------------------------------
// IOAPIC (`0xFEC0'0000`) & PCIe MSI
// -----------------------------------------------------------------------------

void X86ApicController::SetIrq(uint32_t gsi, bool level) {
  if (gsi >= kNumIoapicPins) {
    return;
  }

  PendingEvents events;
  {
    std::lock_guard<std::mutex> lock(mu_);
    const bool prev_level = ioapic_level_[gsi];
    // Peripherals supply already-normalized logical assertion (`true` = asserted),
    // independent of the guest-programmed `IOREDTBL` active-low polarity bit.
    ioapic_level_[gsi] = level;

    const uint64_t entry = ioapic_redtbl_[gsi];
    if ((entry & kIoapicRedirMask) != 0ULL) {
      return;
    }

    const bool is_level = (entry & kIoapicRedirTriggerLevel) != 0ULL;
    if (is_level) {
      if (level && (entry & kIoapicRedirRemoteIrr) == 0ULL) {
        DeliverIoapicLocked(gsi, events);
      }
    } else if (!prev_level && level) {
      DeliverIoapicLocked(gsi, events);
    }

    CaptureCallbacksLocked(events);
  }
  DispatchEvents(events);
}

void X86ApicController::WriteMsi(uint64_t addr, uint32_t data, uint32_t /*requester_id*/) {
  if (addr < kMsiApertureBase || (addr - kMsiApertureBase) >= kMsiApertureSize) {
    return;
  }

  const uint8_t dest_id = static_cast<uint8_t>((addr >> 12) & 0xFFULL);
  const bool is_logical = ((addr >> 2) & 1ULL) != 0ULL;
  const bool redir_hint = ((addr >> 3) & 1ULL) != 0ULL;
  const uint8_t vector = static_cast<uint8_t>(data & 0xFFU);
  uint32_t delivery_mode = (data >> 8) & 7U;
  // Honor DM regardless of RH for compatibility with Linux logical Fixed MSIs
  // (`RH=0, DM=1`) and QEMU's xAPIC sink; when Redirection Hint (`RH=1`) is set
  // on a Fixed message, route to a single lowest-PPR enabled target CPU.
  if (redir_hint && delivery_mode == kDeliveryModeFixed) {
    delivery_mode = kDeliveryModeLowestPrio;
  }

  PendingEvents events;
  {
    std::lock_guard<std::mutex> lock(mu_);
    const uint32_t targets = MatchDestinationLocked(dest_id, is_logical);
    (void)DeliverMessageLocked(targets, delivery_mode, vector, /*level_triggered=*/false, events);
    CaptureCallbacksLocked(events);
  }
  DispatchEvents(events);
}

void X86ApicController::DeliverIoapicLocked(uint32_t gsi, PendingEvents& events) noexcept {
  uint64_t& entry = ioapic_redtbl_[gsi];
  const uint8_t vector = static_cast<uint8_t>(entry & kIoapicRedirVectorMask);
  const uint32_t delivery_mode = static_cast<uint32_t>((entry >> 8) & 7ULL);
  const bool is_logical = ((entry >> 11) & 1ULL) != 0ULL;
  const bool is_level = (entry & kIoapicRedirTriggerLevel) != 0ULL;
  const uint8_t dest = static_cast<uint8_t>((entry >> 56) & 0xFFULL);

  const uint32_t targets = MatchDestinationLocked(dest, is_logical);
  const bool delivered = DeliverMessageLocked(targets, delivery_mode, vector, is_level, events);
  if (delivered && is_level &&
      (delivery_mode == kDeliveryModeFixed || delivery_mode == kDeliveryModeLowestPrio)) {
    entry |= kIoapicRedirRemoteIrr;
  }
}

uint32_t X86ApicController::ReadIoapicRegLocked(uint8_t reg) const noexcept {
  if (reg == kIoapicRegId) {
    return ioapic_id_;
  }
  if (reg == kIoapicRegVer) {
    return kIoapicVersionVal;
  }
  if (reg == kIoapicRegArb) {
    return 0U;
  }
  if (reg >= kIoapicRegRedTblBase && reg < kIoapicRegRedTblEnd) {
    const uint32_t gsi = static_cast<uint32_t>((reg - kIoapicRegRedTblBase) >> 1);
    const bool is_high = ((reg - kIoapicRegRedTblBase) & 1U) != 0U;
    const uint64_t entry = ioapic_redtbl_[gsi];
    return is_high ? static_cast<uint32_t>(entry >> 32) : static_cast<uint32_t>(entry);
  }
  return 0U;
}

void X86ApicController::WriteIoapicRegLocked(uint8_t reg, uint32_t val,
                                             PendingEvents& events) noexcept {
  if (reg == kIoapicRegId) {
    ioapic_id_ = val & 0x0F00'0000U;
    return;
  }
  if (reg < kIoapicRegRedTblBase || reg >= kIoapicRegRedTblEnd) {
    return;
  }

  const uint32_t gsi = static_cast<uint32_t>((reg - kIoapicRegRedTblBase) >> 1);
  const bool is_high = ((reg - kIoapicRegRedTblBase) & 1U) != 0U;
  uint64_t& entry = ioapic_redtbl_[gsi];

  if (is_high) {
    entry = (entry & 0x0000'0000'FFFF'FFFFULL) |
            (static_cast<uint64_t>(val & kIoapicRedirHiWriteMask) << 32);
    return;
  }

  const uint64_t ro_bits = entry & ((uint64_t{1} << 12) | kIoapicRedirRemoteIrr);
  uint64_t next_lo = static_cast<uint64_t>(val & kIoapicRedirLoWriteMask) | ro_bits;
  if ((next_lo & kIoapicRedirTriggerLevel) == 0ULL) {
    // Switching an entry to edge-triggered clears any latched Remote IRR.
    next_lo &= ~kIoapicRedirRemoteIrr;
  }
  entry = (entry & 0xFFFF'FFFF'0000'0000ULL) | next_lo;

  // Deliver immediately when unmasking an already-asserted level line without Remote IRR.
  if ((entry & kIoapicRedirTriggerLevel) != 0ULL && (entry & kIoapicRedirMask) == 0ULL &&
      (entry & kIoapicRedirRemoteIrr) == 0ULL && ioapic_level_[gsi]) {
    DeliverIoapicLocked(gsi, events);
  }
}

uint64_t X86ApicController::ReadIoapic(uint64_t offset, uint8_t size) {
  return PeekIoapic(offset, size);
}

uint64_t X86ApicController::PeekIoapic(uint64_t offset, uint8_t size) const {
  std::lock_guard<std::mutex> lock(mu_);
  const uint64_t reg_off = offset & ~uint64_t{3};
  const uint64_t byte_off = offset & uint64_t{3};
  if (reg_off == kIoapicRegSelOffset) {
    return ReadReg32Slice(ioapic_regsel_, byte_off, size);
  }
  if (reg_off == kIoapicWinOffset) {
    return ReadReg32Slice(ReadIoapicRegLocked(ioapic_regsel_), byte_off, size);
  }
  return 0ULL;
}

void X86ApicController::WriteIoapic(uint64_t offset, uint8_t size, uint64_t value) {
  PendingEvents events;
  {
    std::lock_guard<std::mutex> lock(mu_);
    const uint64_t reg_off = offset & ~uint64_t{3};
    const uint64_t byte_off = offset & uint64_t{3};
    if (reg_off == kIoapicRegSelOffset) {
      ioapic_regsel_ =
          static_cast<uint8_t>(MergeReg32Slice(ioapic_regsel_, byte_off, size, value) & 0xFFU);
    } else if (reg_off == kIoapicWinOffset) {
      const uint32_t old_val = ReadIoapicRegLocked(ioapic_regsel_);
      const uint32_t next_val = MergeReg32Slice(old_val, byte_off, size, value);
      WriteIoapicRegLocked(ioapic_regsel_, next_val, events);
      CaptureCallbacksLocked(events);
    }
  }
  DispatchEvents(events);
}

// -----------------------------------------------------------------------------
// Local APIC Registers, EOI, ICR & Timers
// -----------------------------------------------------------------------------

void X86ApicController::HandleEoiLocked(uint32_t cpu_id, PendingEvents& events) noexcept {
  LapicState& lapic = lapics_[cpu_id];
  const int highest_isr = HighestVecBit(lapic.isr);
  if (highest_isr < 0) {
    return;
  }

  const uint8_t vec = static_cast<uint8_t>(highest_isr);
  ClearVecBit(lapic.isr, vec);

  if (TestVecBit(lapic.tmr, vec)) {
    ClearVecBit(lapic.tmr, vec);
    for (uint32_t gsi = 0U; gsi < kNumIoapicPins; ++gsi) {
      uint64_t& entry = ioapic_redtbl_[gsi];
      if ((entry & kIoapicRedirVectorMask) != vec || (entry & kIoapicRedirTriggerLevel) == 0ULL ||
          (entry & kIoapicRedirRemoteIrr) == 0ULL) {
        continue;
      }
      entry &= ~kIoapicRedirRemoteIrr;
      if (ioapic_level_[gsi] && (entry & kIoapicRedirMask) == 0ULL) {
        DeliverIoapicLocked(gsi, events);
      }
    }
  }

  UpdateWakeAtomicLocked(cpu_id, events);
}

void X86ApicController::HandleIcrWriteLocked(uint32_t cpu_id, uint32_t val,
                                             PendingEvents& events) noexcept {
  LapicState& lapic = lapics_[cpu_id];
  lapic.icr_lo = val & ~kIcrDeliveryStatus;

  const uint32_t delivery_mode = (val >> 8) & 7U;
  const bool is_logical = (val & kIcrDestModeLogical) != 0U;
  const bool level_assert = (val & kIcrLevelAssert) != 0U;
  const bool level_trigger = (val & kIcrTriggerLevel) != 0U;
  const uint32_t shorthand = (val >> 18) & 3U;
  const uint8_t vector = static_cast<uint8_t>(val & 0xFFU);

  // Ignore INIT level de-assert cycles (used only for legacy 82489DX arbitration).
  if (delivery_mode == kDeliveryModeInit && !level_assert && level_trigger) {
    return;
  }

  const uint32_t all_mask = (uint32_t{1} << num_cpus_) - 1U;
  uint32_t targets = 0U;
  switch (shorthand) {
    case 0U:
      targets =
          MatchDestinationLocked(static_cast<uint8_t>((lapic.icr_hi >> 24) & 0xFFU), is_logical);
      break;
    case 1U:
      targets = uint32_t{1} << cpu_id;
      break;
    case 2U:
      targets = all_mask;
      break;
    case 3U:
      targets = all_mask & ~(uint32_t{1} << cpu_id);
      break;
    default:
      break;
  }

  (void)DeliverMessageLocked(targets, delivery_mode, vector, /*level_triggered=*/false, events);
}

void X86ApicController::FireTimerLocked(uint32_t cpu_id, uint64_t now_ticks,
                                        PendingEvents& events) noexcept {
  LapicState& lapic = lapics_[cpu_id];
  const uint32_t mode = (lapic.lvt_timer & kLvtTimerModeMask) >> kLvtTimerModeShift;
  const bool can_deliver = ((lapic.lvt_timer & kLvtMaskBit) == 0U) &&
                           ((lapic.svr & kSvrEnableBit) != 0U) &&
                           ((lapic.apic_base & kApicBaseEnableBit) != 0ULL);
  const uint8_t vec = static_cast<uint8_t>(lapic.lvt_timer & 0xFFU);

  if (mode == kTimerModePeriodic && lapic.timer_period > 0ULL) {
    // Advance cleanly past `now_ticks` without losing phase or risking overflow.
    const uint64_t elapsed = now_ticks - lapic.active_deadline;
    const uint64_t steps = (elapsed / lapic.timer_period) + 1ULL;
    const uint64_t max_steps = (UINT64_MAX - lapic.active_deadline) / lapic.timer_period;
    if (steps <= max_steps && (lapic.active_deadline + steps * lapic.timer_period) < UINT64_MAX) {
      lapic.active_deadline += steps * lapic.timer_period;
    } else {
      lapic.active_deadline = UINT64_MAX - 1ULL;
    }
  } else {
    lapic.timer_active = false;
    lapic.active_deadline = UINT64_MAX;
    if (mode == kTimerModeTscDeadline) {
      lapic.tsc_deadline = 0ULL;
    }
  }
  UpdateTimerDeadlineAtomicLocked(cpu_id);

  if (can_deliver) {
    (void)DeliverFixedToCpuLocked(cpu_id, vec, /*level_triggered=*/false, events);
  }
}

uint32_t X86ApicController::ReadLapicRegLocked(uint32_t cpu_id, uint32_t reg_offset,
                                               uint64_t now_ticks) const noexcept {
  const LapicState& lapic = lapics_[cpu_id];

  if (reg_offset >= kLapicRegIsrBase && reg_offset < kLapicRegIsrBase + 0x80U) {
    return lapic.isr[(reg_offset - kLapicRegIsrBase) >> 4];
  }
  if (reg_offset >= kLapicRegTmrBase && reg_offset < kLapicRegTmrBase + 0x80U) {
    return lapic.tmr[(reg_offset - kLapicRegTmrBase) >> 4];
  }
  if (reg_offset >= kLapicRegIrrBase && reg_offset < kLapicRegIrrBase + 0x80U) {
    return lapic.irr[(reg_offset - kLapicRegIrrBase) >> 4];
  }

  switch (reg_offset) {
    case kLapicRegId:
      return lapic.apic_id;
    case kLapicRegVersion:
      return kLapicVersionVal;
    case kLapicRegTpr:
      return lapic.tpr;
    case kLapicRegApr:
      return 0U;
    case kLapicRegPpr:
      return ComputePprLocked(lapic);
    case kLapicRegEoi:
      return 0U;
    case kLapicRegLdr:
      return lapic.ldr;
    case kLapicRegDfr:
      return lapic.dfr;
    case kLapicRegSvr:
      return lapic.svr;
    case kLapicRegEsr:
      return lapic.esr;
    case kLapicRegIcrLo:
      return lapic.icr_lo;
    case kLapicRegIcrHi:
      return lapic.icr_hi;
    case kLapicRegLvtTimer:
      return lapic.lvt_timer;
    case kLapicRegLvtThermal:
      return lapic.lvt_thermal;
    case kLapicRegLvtPerf:
      return lapic.lvt_perf;
    case kLapicRegLvtLint0:
      return lapic.lvt_lint0;
    case kLapicRegLvtLint1:
      return lapic.lvt_lint1;
    case kLapicRegLvtError:
      return lapic.lvt_error;
    case kLapicRegTimerIcr:
      return lapic.timer_icr;
    case kLapicRegTimerCcr: {
      const uint32_t mode = (lapic.lvt_timer & kLvtTimerModeMask) >> kLvtTimerModeShift;
      if (!lapic.timer_active || mode == kTimerModeTscDeadline ||
          now_ticks >= lapic.active_deadline) {
        return 0U;
      }
      const uint64_t remaining_ticks = lapic.active_deadline - now_ticks;
      const uint64_t count = remaining_ticks / TimerDivisor(lapic.timer_dcr);
      return static_cast<uint32_t>(std::min<uint64_t>(count, 0xFFFF'FFFFULL));
    }
    case kLapicRegTimerDcr:
      return lapic.timer_dcr;
    default:
      return 0U;
  }
}

void X86ApicController::WriteLapicRegLocked(uint32_t cpu_id, uint32_t reg_offset, uint32_t val,
                                            uint64_t now_ticks, PendingEvents& events) noexcept {
  LapicState& lapic = lapics_[cpu_id];

  switch (reg_offset) {
    case kLapicRegId:
      lapic.apic_id = val & 0xFF00'0000U;
      break;
    case kLapicRegTpr:
      lapic.tpr = val & 0xFFU;
      UpdateWakeAtomicLocked(cpu_id, events);
      break;
    case kLapicRegEoi:
      HandleEoiLocked(cpu_id, events);
      break;
    case kLapicRegLdr:
      lapic.ldr = val & 0xFF00'0000U;
      break;
    case kLapicRegDfr:
      lapic.dfr = (val & 0xF000'0000U) | 0x0FFF'FFFFU;
      break;
    case kLapicRegSvr: {
      const uint32_t old_svr = lapic.svr;
      const uint32_t next_svr = val & kSvrWriteMask;
      if ((old_svr & kSvrEnableBit) == 0U && (next_svr & kSvrEnableBit) != 0U &&
          lapic.timer_active && now_ticks >= lapic.active_deadline) {
        // Advance/disarm any timer that expired while software-disabled before enabling delivery.
        FireTimerLocked(cpu_id, now_ticks, events);
      }
      lapic.svr = next_svr;
      UpdateTimerDeadlineAtomicLocked(cpu_id);
      UpdateWakeAtomicLocked(cpu_id, events);
      break;
    }
    case kLapicRegEsr:
      lapic.esr = 0U;
      break;
    case kLapicRegIcrLo:
      HandleIcrWriteLocked(cpu_id, val, events);
      break;
    case kLapicRegIcrHi:
      lapic.icr_hi = val & 0xFF00'0000U;
      break;
    case kLapicRegLvtTimer: {
      const uint32_t old_lvt = lapic.lvt_timer;
      const uint32_t old_mode = old_lvt & kLvtTimerModeMask;
      const uint32_t next_lvt = val & kLvtTimerWriteMask;
      const uint32_t new_mode = next_lvt & kLvtTimerModeMask;
      if (new_mode != old_mode) {
        // Intel SDM Vol. 3A §10.5.4.1: switching timer mode disarms any active deadline.
        lapic.timer_active = false;
        lapic.timer_period = 0ULL;
        lapic.active_deadline = UINT64_MAX;
        lapic.tsc_deadline = 0ULL;
      } else if ((old_lvt & kLvtMaskBit) != 0U && (next_lvt & kLvtMaskBit) == 0U &&
                 lapic.timer_active && now_ticks >= lapic.active_deadline) {
        // Advance/disarm any timer that expired while masked before unmasking.
        FireTimerLocked(cpu_id, now_ticks, events);
      }
      lapic.lvt_timer = next_lvt;
      UpdateTimerDeadlineAtomicLocked(cpu_id);
      break;
    }
    case kLapicRegLvtThermal:
      lapic.lvt_thermal = val & kLvtGenericWriteMask;
      break;
    case kLapicRegLvtPerf:
      lapic.lvt_perf = val & kLvtGenericWriteMask;
      break;
    case kLapicRegLvtLint0:
      lapic.lvt_lint0 = val & kLvtGenericWriteMask;
      break;
    case kLapicRegLvtLint1:
      lapic.lvt_lint1 = val & kLvtGenericWriteMask;
      break;
    case kLapicRegLvtError:
      lapic.lvt_error = val & kLvtGenericWriteMask;
      break;
    case kLapicRegTimerIcr: {
      lapic.timer_icr = val;
      const uint32_t mode = (lapic.lvt_timer & kLvtTimerModeMask) >> kLvtTimerModeShift;
      if (mode == kTimerModeTscDeadline) {
        break;
      }
      if (val == 0U) {
        lapic.timer_active = false;
        lapic.timer_period = 0ULL;
        lapic.active_deadline = UINT64_MAX;
        UpdateTimerDeadlineAtomicLocked(cpu_id);
        break;
      }
      const uint64_t period = static_cast<uint64_t>(val) * TimerDivisor(lapic.timer_dcr);
      lapic.timer_period = period;
      lapic.timer_active = true;
      lapic.active_deadline =
          (UINT64_MAX - now_ticks <= period) ? (UINT64_MAX - 1ULL) : (now_ticks + period);
      UpdateTimerDeadlineAtomicLocked(cpu_id);
      break;
    }
    case kLapicRegTimerDcr:
      lapic.timer_dcr = val & 0x0BU;
      break;
    default:
      break;
  }
}

uint64_t X86ApicController::ReadLapic(uint32_t cpu_id, uint64_t offset, uint8_t size) {
  return PeekLapic(cpu_id, offset, size);
}

uint64_t X86ApicController::PeekLapic(uint32_t cpu_id, uint64_t offset, uint8_t size) const {
  if (cpu_id >= num_cpus_) {
    return 0ULL;
  }
  const uint32_t reg_off = static_cast<uint32_t>(offset & 0xFF0ULL);
  const uint64_t byte_off = offset & 0x00FULL;
  if (byte_off >= 4ULL) {
    return 0ULL;
  }
  const uint64_t now_ticks = (reg_off == kLapicRegTimerCcr) ? ReadCounterUnlocked() : 0ULL;
  std::lock_guard<std::mutex> lock(mu_);
  return ReadReg32Slice(ReadLapicRegLocked(cpu_id, reg_off, now_ticks), byte_off, size);
}

void X86ApicController::WriteLapic(uint32_t cpu_id, uint64_t offset, uint8_t size, uint64_t value) {
  if (cpu_id >= num_cpus_) {
    return;
  }
  const uint32_t reg_off = static_cast<uint32_t>(offset & 0xFF0ULL);
  const uint64_t byte_off = offset & 0x00FULL;
  if (byte_off >= 4ULL) {
    return;
  }
  const bool needs_now =
      reg_off == kLapicRegTimerIcr || reg_off == kLapicRegLvtTimer || reg_off == kLapicRegSvr;
  const uint64_t now_ticks = needs_now ? ReadCounterUnlocked() : 0ULL;

  PendingEvents events;
  {
    std::lock_guard<std::mutex> lock(mu_);
    uint32_t write_val = static_cast<uint32_t>(value);
    if (reg_off != kLapicRegEoi && (size < 4U || byte_off != 0ULL)) {
      const uint32_t old_val = ReadLapicRegLocked(cpu_id, reg_off, now_ticks);
      write_val = MergeReg32Slice(old_val, byte_off, size, value);
    }
    WriteLapicRegLocked(cpu_id, reg_off, write_val, now_ticks, events);
    CaptureCallbacksLocked(events);
  }
  DispatchEvents(events);
}

void X86ApicController::PollTimers(uint32_t cpu_id, uint64_t now_ticks) noexcept {
  if (cpu_id >= num_cpus_) {
    return;
  }

  PendingEvents events;
  {
    std::lock_guard<std::mutex> lock(mu_);
    const LapicState& lapic = lapics_[cpu_id];
    if (!lapic.timer_active || now_ticks < lapic.active_deadline) {
      return;
    }
    FireTimerLocked(cpu_id, now_ticks, events);
    CaptureCallbacksLocked(events);
  }
  DispatchEvents(events);
}

void X86ApicController::SyncCpuTimer(uint32_t cpu_id) {
  if (cpu_id >= num_cpus_) {
    return;
  }
  PollTimers(cpu_id, ReadCounterUnlocked());
}

// -----------------------------------------------------------------------------
// Per-CPU `X86ApicTarget` Implementations
// -----------------------------------------------------------------------------

uint8_t X86ApicController::ReadTpr(uint32_t cpu_id) const noexcept {
  if (cpu_id >= num_cpus_) {
    return 0U;
  }
  std::lock_guard<std::mutex> lock(mu_);
  return static_cast<uint8_t>(lapics_[cpu_id].tpr & 0xFFU);
}

void X86ApicController::WriteTpr(uint32_t cpu_id, uint8_t tpr) noexcept {
  if (cpu_id >= num_cpus_) {
    return;
  }
  PendingEvents events;
  {
    std::lock_guard<std::mutex> lock(mu_);
    lapics_[cpu_id].tpr = tpr;
    UpdateWakeAtomicLocked(cpu_id, events);
    CaptureCallbacksLocked(events);
  }
  DispatchEvents(events);
}

uint64_t X86ApicController::ReadApicBase(uint32_t cpu_id) const noexcept {
  if (cpu_id >= num_cpus_) {
    return 0ULL;
  }
  std::lock_guard<std::mutex> lock(mu_);
  return lapics_[cpu_id].apic_base;
}

void X86ApicController::WriteApicBase(uint32_t cpu_id, uint64_t val) noexcept {
  if (cpu_id >= num_cpus_) {
    return;
  }
  const uint64_t now_ticks = ReadCounterUnlocked();

  PendingEvents events;
  {
    std::lock_guard<std::mutex> lock(mu_);
    LapicState& lapic = lapics_[cpu_id];
    const uint64_t old_base = lapic.apic_base;
    // Bit 8 (`BSP`) is read-only per Intel SDM Vol. 3A §10.4.4.
    const uint64_t next_base = (val & ~kApicBaseBspBit) | (old_base & kApicBaseBspBit);
    if ((old_base & kApicBaseEnableBit) == 0ULL && (next_base & kApicBaseEnableBit) != 0ULL &&
        lapic.timer_active && now_ticks >= lapic.active_deadline) {
      // Advance/disarm any timer that expired while globally disabled before re-enabling.
      FireTimerLocked(cpu_id, now_ticks, events);
    }
    lapic.apic_base = next_base;
    UpdateTimerDeadlineAtomicLocked(cpu_id);
    UpdateWakeAtomicLocked(cpu_id, events);
    CaptureCallbacksLocked(events);
  }
  DispatchEvents(events);
}

uint64_t X86ApicController::ReadTscDeadline(uint32_t cpu_id) const noexcept {
  if (cpu_id >= num_cpus_) {
    return 0ULL;
  }
  std::lock_guard<std::mutex> lock(mu_);
  return lapics_[cpu_id].tsc_deadline;
}

void X86ApicController::WriteTscDeadline(uint32_t cpu_id, uint64_t deadline) noexcept {
  if (cpu_id >= num_cpus_) {
    return;
  }
  const uint64_t now_ticks = ReadCounterUnlocked();

  PendingEvents events;
  {
    std::lock_guard<std::mutex> lock(mu_);
    LapicState& lapic = lapics_[cpu_id];
    const uint32_t mode = (lapic.lvt_timer & kLvtTimerModeMask) >> kLvtTimerModeShift;
    if (mode != kTimerModeTscDeadline) {
      return;
    }
    if (deadline == 0ULL) {
      lapic.tsc_deadline = 0ULL;
      lapic.timer_active = false;
      lapic.active_deadline = UINT64_MAX;
      UpdateTimerDeadlineAtomicLocked(cpu_id);
      return;
    }
    lapic.tsc_deadline = deadline;
    lapic.timer_active = true;
    lapic.active_deadline = deadline;
    if (now_ticks >= deadline) {
      // Never transiently publish an already-expired deadline to lock-free waiters.
      FireTimerLocked(cpu_id, now_ticks, events);
    } else {
      UpdateTimerDeadlineAtomicLocked(cpu_id);
    }
    CaptureCallbacksLocked(events);
  }
  DispatchEvents(events);
}

bool X86ApicController::AcknowledgePendingVector(uint32_t cpu_id, uint8_t& vector_out) noexcept {
  if (cpu_id >= num_cpus_) {
    return false;
  }
  const bool timer_armed = timer_deadline_[cpu_id].load(std::memory_order_acquire) != UINT64_MAX;
  const uint64_t now_ticks = timer_armed ? ReadCounterUnlocked() : 0ULL;

  PendingEvents events;
  std::lock_guard<std::mutex> lock(mu_);
  LapicState& lapic = lapics_[cpu_id];
  if (timer_armed && lapic.timer_active && now_ticks >= lapic.active_deadline) {
    FireTimerLocked(cpu_id, now_ticks, events);
  }
  if (!HasDeliverableIrqLocked(lapic)) {
    return false;
  }
  const int highest_irr = HighestVecBit(lapic.irr);
  const uint8_t vec = static_cast<uint8_t>(highest_irr);
  ClearVecBit(lapic.irr, vec);
  SetVecBit(lapic.isr, vec);
  vector_out = vec;
  const bool still_wake = lapic.nmi_pending || HasDeliverableIrqLocked(lapic);
  wake_pending_[cpu_id].store(still_wake, std::memory_order_release);
  return true;
}

bool X86ApicController::HasPendingInterrupt(uint32_t cpu_id, bool if_enabled) const noexcept {
  if (!if_enabled || cpu_id >= num_cpus_) {
    return false;
  }
  std::lock_guard<std::mutex> lock(mu_);
  return HasDeliverableIrqLocked(lapics_[cpu_id]);
}

bool X86ApicController::HasPendingNmi(uint32_t cpu_id) const noexcept {
  if (cpu_id >= num_cpus_) {
    return false;
  }
  std::lock_guard<std::mutex> lock(mu_);
  return lapics_[cpu_id].nmi_pending;
}

void X86ApicController::ConsumePendingNmi(uint32_t cpu_id) noexcept {
  if (cpu_id >= num_cpus_) {
    return;
  }
  std::lock_guard<std::mutex> lock(mu_);
  LapicState& lapic = lapics_[cpu_id];
  lapic.nmi_pending = false;
  nmi_pending_atomic_[cpu_id].store(false, std::memory_order_release);
  const bool still_wake = HasDeliverableIrqLocked(lapic);
  wake_pending_[cpu_id].store(still_wake, std::memory_order_release);
}

}  // namespace prism
