#pragma once

// =============================================================================
// hw/intc/x86_apic.hpp — Cohesive x86_64 xAPIC, IOAPIC, Timer & MSI Controller
// =============================================================================
//
// Implements a single-lock x86_64 interrupt subsystem combining:
//   - 24-pin I/O APIC (default `0xFEC0'0000`, 4 KiB): `IOREGSEL`/`IOWIN`,
//     `IOAPICID`, `IOAPICVER` (`0x0017'0011`), `IOAPICARB`, and `IOREDTBL[0..23]`
//     with edge-triggered rising-edge delivery and level-triggered `Remote IRR`
//     latch/clear/re-trigger on matching LAPIC `EOI`.
//   - Per-CPU Local APIC (`num_cpus` xAPIC banks, default `0xFEE0'0000`, 4 KiB):
//     exposed directly to `X86Mmu` via per-CPU `X86ApicTarget` adapters
//     (`CpuApicTarget(cpu_id)`) plus a fallback `Device` view routing to CPU 0.
//     Supports `TPR`/`PPR`/`IRR`/`ISR`/`TMR`/`EOI`/`SVR`, physical & logical
//     (flat/cluster) destination matching, `ICR` IPI/NMI/INIT/SIPI delivery,
//     and One-Shot, Periodic, and `IA32_TSC_DEADLINE` timer modes.
//   - Intel PCIe MSI / MSI-X write sink (`WriteMsi`) decoding writes targeting
//     `0xFEE0'0000..0xFEEF'FFFF` and silently dropping out-of-aperture writes.
//
// CONCURRENCY & LOCK HIERARCHY:
// 1. Single internal `mu_` protects the IOAPIC and all per-CPU LAPIC register
//    banks — zero cross-object lock ordering hazards.
// 2. Lock-free `wake_pending_` and `timer_deadline_` atomics let `SmpCoordinator`
//    and board `HasPendingWfiIrq()` polls stay strictly lock-free.
// 3. External callbacks (`counter_now_fn_`, `on_init_cb_`, `on_sipi_cb_`,
//    `irq_wake_cb_`) are ALWAYS invoked strictly OUTSIDE `mu_`. `on_init_cb_`
//    and `on_sipi_cb_` run strictly before `irq_wake_cb_` so target
//    `X86Cpu::power_state_` updates are visible before sleeping vCPUs wake.
// 4. Lock order: peripheral mutex -> `X86ApicController::mu_` (leaf).
// =============================================================================

#include <array>
#include <atomic>
#include <cstdint>
#include <functional>
#include <mutex>
#include <vector>

#include "core/arch/x86_64/x86_apic_interface.hpp"
#include "core/mmio_device.hpp"
#include "core/status.hpp"
#include "core/types.hpp"
#include "hw/intc/irq_controller.hpp"

namespace prism {

class X86ApicController final : public PlatformIrqController {
 public:
  static constexpr uint64_t kDefaultLapicBase = 0xFEE0'0000ULL;
  static constexpr uint64_t kLapicSize = 0x0000'1000ULL;        // 4 KiB per-CPU xAPIC window
  static constexpr uint64_t kMsiApertureBase = 0xFEE0'0000ULL;
  static constexpr uint64_t kMsiApertureSize = 0x0010'0000ULL;  // 0xFEE0'0000..0xFEEF'FFFF
  static constexpr uint64_t kDefaultIoapicBase = 0xFEC0'0000ULL;
  static constexpr uint64_t kIoapicSize = 0x0000'1000ULL;       // 4 KiB IOAPIC window
  static constexpr uint32_t kNumIoapicPins = 24U;

  // `IA32_APIC_BASE` architectural control bits.
  static constexpr uint64_t kApicBaseBspBit = uint64_t{1} << 8;
  static constexpr uint64_t kApicBaseEnableBit = uint64_t{1} << 11;

  using CounterNowFn = std::function<uint64_t()>;
  using InitCallback = std::function<void(uint32_t target_cpu)>;
  using SipiCallback = std::function<void(uint32_t target_cpu, uint8_t vector)>;

  explicit X86ApicController(uint32_t num_cpus, CounterNowFn counter_now_fn = {},
                             uint64_t lapic_base = kDefaultLapicBase,
                             uint64_t ioapic_base = kDefaultIoapicBase);
  ~X86ApicController() override = default;

  X86ApicController(const X86ApicController&) = delete;
  X86ApicController& operator=(const X86ApicController&) = delete;

  // `PlatformIrqController` overrides (`SetIrq` takes IOAPIC GSI `0..23`).
  Status RegisterMmio(AddressSpace& bus) override;
  void SetIrq(uint32_t gsi, bool level) override;
  void SetIrqWakeCallback(std::function<void()> cb) override;
  void WriteMsi(uint64_t addr, uint32_t data, uint32_t requester_id = 0U) override;
  void Reset() override;

  // Per-CPU `X86ApicTarget` bridge consumed by `X86SysRegBank`, `X86Mmu`, and `X86Trap`.
  X86ApicTarget* CpuApicTarget(uint32_t cpu_id) noexcept {
    return (cpu_id < num_cpus_) ? &cpu_targets_[cpu_id] : nullptr;
  }

  // Lock-free wake, NMI, and timer-deadline queries for `SmpCoordinator` / `HLT` polling.
  bool HasPendingWake(uint32_t cpu_id) const noexcept {
    return cpu_id < num_cpus_ && wake_pending_[cpu_id].load(std::memory_order_acquire);
  }
  bool HasPendingNmiAtomic(uint32_t cpu_id) const noexcept {
    return cpu_id < num_cpus_ && nmi_pending_atomic_[cpu_id].load(std::memory_order_acquire);
  }
  uint64_t TimerDeadline(uint32_t cpu_id) const noexcept {
    return (cpu_id < num_cpus_) ? timer_deadline_[cpu_id].load(std::memory_order_acquire)
                                : UINT64_MAX;
  }

  // Advances `cpu_id`'s Local APIC timer state to `now_ticks` (TSC domain).
  void PollTimers(uint32_t cpu_id, uint64_t now_ticks) noexcept;
  // Samples the configured counter source outside `mu_` and calls `PollTimers`.
  void SyncCpuTimer(uint32_t cpu_id);

  // Installs or replaces the INIT callback (invoked strictly outside `mu_`,
  // before `irq_wake_cb_`).
  void SetInitCallback(InitCallback cb);
  // Installs or replaces the SIPI callback (invoked strictly outside `mu_`,
  // before `irq_wake_cb_`).
  void SetSipiCallback(SipiCallback cb);
  // Installs or replaces the monotonic TSC counter callback (invoked outside `mu_`).
  void SetCounterSource(CounterNowFn counter_now_fn);

  // Direct MMIO accessors (used by `Device` views, `CpuTarget`, and unit tests).
  uint64_t ReadIoapic(uint64_t offset, uint8_t size);
  uint64_t PeekIoapic(uint64_t offset, uint8_t size) const;
  void WriteIoapic(uint64_t offset, uint8_t size, uint64_t value);
  uint64_t ReadLapic(uint32_t cpu_id, uint64_t offset, uint8_t size);
  uint64_t PeekLapic(uint32_t cpu_id, uint64_t offset, uint8_t size) const;
  void WriteLapic(uint32_t cpu_id, uint64_t offset, uint8_t size, uint64_t value);

 private:
  // Thin IOAPIC MMIO `Device` view at `ioapic_base_`.
  class IoapicView final : public Device {
   public:
    explicit IoapicView(X86ApicController& parent) : parent_(parent) {}
    uint64_t Read(uint64_t offset, uint8_t size) override {
      return parent_.ReadIoapic(offset, size);
    }
    uint64_t Peek(uint64_t offset, uint8_t size) override {
      return parent_.PeekIoapic(offset, size);
    }
    void Write(uint64_t offset, uint8_t size, uint64_t value) override {
      parent_.WriteIoapic(offset, size, value);
    }
    void Reset() override {}

   private:
    X86ApicController& parent_;
  };

  // Fallback xAPIC MMIO `Device` view at `lapic_base_` routing to CPU 0.
  class LapicView final : public Device {
   public:
    explicit LapicView(X86ApicController& parent) : parent_(parent) {}
    uint64_t Read(uint64_t offset, uint8_t size) override {
      return parent_.ReadLapic(0U, offset, size);
    }
    uint64_t Peek(uint64_t offset, uint8_t size) override {
      return parent_.PeekLapic(0U, offset, size);
    }
    void Write(uint64_t offset, uint8_t size, uint64_t value) override {
      parent_.WriteLapic(0U, offset, size, value);
    }
    void Reset() override {}

   private:
    X86ApicController& parent_;
  };

  // Per-CPU `X86ApicTarget` adapter forwarding all MSR/MMIO/IRQ operations to `parent_`.
  class CpuTarget final : public X86ApicTarget {
   public:
    CpuTarget(X86ApicController& parent, uint32_t cpu_id) : parent_(parent), cpu_id_(cpu_id) {}

    uint8_t ReadTpr() const noexcept override;
    void WriteTpr(uint8_t tpr) noexcept override;
    uint64_t ReadApicBase() const noexcept override;
    void WriteApicBase(uint64_t val) noexcept override;
    uint64_t ReadTscDeadline() const noexcept override;
    void WriteTscDeadline(uint64_t deadline) noexcept override;
    bool AcknowledgePendingVector(uint8_t& vector_out) noexcept override;
    bool HasPendingInterrupt(bool if_enabled) const noexcept override;
    bool HasPendingNmi() const noexcept override;
    void ConsumePendingNmi() noexcept override;
    uint64_t TimerDeadline() const noexcept override;
    uint64_t ReadMmio(uint64_t offset, uint8_t size) noexcept override;
    uint64_t PeekMmio(uint64_t offset, uint8_t size) const noexcept override;
    void WriteMmio(uint64_t offset, uint8_t size, uint64_t val) noexcept override;
    void PollTimer(uint64_t now_ticks) noexcept override;

   private:
    X86ApicController& parent_;
    uint32_t cpu_id_;
  };

  struct LapicState {
    uint32_t apic_id = 0U;
    uint64_t apic_base = 0ULL;
    uint32_t tpr = 0U;
    uint32_t ldr = 0U;
    uint32_t dfr = 0xFFFF'FFFFU;
    uint32_t svr = 0x0000'00FFU;
    uint32_t esr = 0U;
    std::array<uint32_t, 8> isr{};
    std::array<uint32_t, 8> tmr{};
    std::array<uint32_t, 8> irr{};
    uint32_t icr_lo = 0U;
    uint32_t icr_hi = 0U;
    uint32_t lvt_timer = 0x0001'0000U;
    uint32_t lvt_thermal = 0x0001'0000U;
    uint32_t lvt_perf = 0x0001'0000U;
    uint32_t lvt_lint0 = 0x0001'0000U;
    uint32_t lvt_lint1 = 0x0001'0000U;
    uint32_t lvt_error = 0x0001'0000U;
    uint32_t timer_icr = 0U;
    uint32_t timer_dcr = 0U;
    uint64_t timer_period = 0ULL;
    uint64_t active_deadline = UINT64_MAX;
    uint64_t tsc_deadline = 0ULL;
    bool timer_active = false;
    bool nmi_pending = false;
  };

  // Deferred external callbacks gathered under `mu_` and dispatched after unlock.
  struct PendingEvents {
    bool wake = false;
    uint32_t init_mask = 0U;
    uint32_t sipi_mask = 0U;
    std::array<uint8_t, kMaxCpus> sipi_vectors{};
    std::function<void()> wake_cb;
    InitCallback init_cb;
    SipiCallback sipi_cb;
  };

  uint64_t ReadCounterUnlocked() const;
  void CaptureCallbacksLocked(PendingEvents& events) const;
  void DispatchEvents(PendingEvents& events) const noexcept;

  void ResetLapicLocked(uint32_t cpu_id) noexcept;
  void UpdateTimerDeadlineAtomicLocked(uint32_t cpu_id) noexcept;
  void UpdateWakeAtomicLocked(uint32_t cpu_id, PendingEvents& events) noexcept;
  bool HasDeliverableIrqLocked(const LapicState& lapic) const noexcept;
  uint8_t ComputePprLocked(const LapicState& lapic) const noexcept;

  uint32_t ReadIoapicRegLocked(uint8_t reg) const noexcept;
  void WriteIoapicRegLocked(uint8_t reg, uint32_t val, PendingEvents& events) noexcept;
  void DeliverIoapicLocked(uint32_t gsi, PendingEvents& events) noexcept;

  uint32_t MatchDestinationLocked(uint8_t dest_field, bool is_logical) const noexcept;
  bool DeliverMessageLocked(uint32_t target_mask, uint32_t delivery_mode, uint8_t vector,
                            bool level_triggered, PendingEvents& events) noexcept;
  bool DeliverFixedToCpuLocked(uint32_t cpu_id, uint8_t vector, bool level_triggered,
                               PendingEvents& events) noexcept;
  void HandleEoiLocked(uint32_t cpu_id, PendingEvents& events) noexcept;
  void HandleIcrWriteLocked(uint32_t cpu_id, uint32_t val, PendingEvents& events) noexcept;
  void FireTimerLocked(uint32_t cpu_id, uint64_t now_ticks, PendingEvents& events) noexcept;

  uint32_t ReadLapicRegLocked(uint32_t cpu_id, uint32_t reg_offset,
                              uint64_t now_ticks) const noexcept;
  void WriteLapicRegLocked(uint32_t cpu_id, uint32_t reg_offset, uint32_t val, uint64_t now_ticks,
                           PendingEvents& events) noexcept;

  // Per-CPU `X86ApicTarget` helper implementations.
  uint8_t ReadTpr(uint32_t cpu_id) const noexcept;
  void WriteTpr(uint32_t cpu_id, uint8_t tpr) noexcept;
  uint64_t ReadApicBase(uint32_t cpu_id) const noexcept;
  void WriteApicBase(uint32_t cpu_id, uint64_t val) noexcept;
  uint64_t ReadTscDeadline(uint32_t cpu_id) const noexcept;
  void WriteTscDeadline(uint32_t cpu_id, uint64_t deadline) noexcept;
  bool AcknowledgePendingVector(uint32_t cpu_id, uint8_t& vector_out) noexcept;
  bool HasPendingInterrupt(uint32_t cpu_id, bool if_enabled) const noexcept;
  bool HasPendingNmi(uint32_t cpu_id) const noexcept;
  void ConsumePendingNmi(uint32_t cpu_id) noexcept;

  uint32_t num_cpus_ = 1U;
  uint64_t lapic_base_ = kDefaultLapicBase;
  uint64_t ioapic_base_ = kDefaultIoapicBase;

  mutable std::mutex mu_;

  // IOAPIC state (`0xFEC0'0000`).
  uint32_t ioapic_id_ = 0U;
  uint8_t ioapic_regsel_ = 0U;
  std::array<uint64_t, kNumIoapicPins> ioapic_redtbl_{};
  std::array<bool, kNumIoapicPins> ioapic_level_{};

  // Per-CPU LAPIC banks and lock-free coordinator mirrors.
  std::array<LapicState, kMaxCpus> lapics_{};
  std::array<std::atomic<bool>, kMaxCpus> wake_pending_{};
  std::array<std::atomic<bool>, kMaxCpus> nmi_pending_atomic_{};
  std::array<std::atomic<uint64_t>, kMaxCpus> timer_deadline_{};

  // External callbacks (always copied under `mu_` and called outside `mu_`).
  CounterNowFn counter_now_fn_;
  std::function<void()> irq_wake_cb_;
  InitCallback on_init_cb_;
  SipiCallback on_sipi_cb_;

  IoapicView ioapic_view_;
  LapicView lapic_view_;
  std::vector<CpuTarget> cpu_targets_;
};

}  // namespace prism
