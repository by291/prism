#pragma once

// =============================================================================
// hw/intc/gicv3.hpp — ARM GICv3 Interrupt Controller (GICD + GICR + ICC_*_EL1)
// =============================================================================
//
// Cohesive single-lock GICv3 controller (ARM IHI 0069) supporting EL1 Non-Secure
// Group 1 interrupts (`DS = 1`, `ARE_NS = 1`) for QEMU `virt` ARM64:
//   - Distributor (`GICD`, default `0x0800'0000`, 64 KiB): Shared Peripheral
//     Interrupts (SPIs `32..255`), enable/pending/active/priority/config/irouter.
//   - Redistributor (`GICR`, default `0x080A'0000`, `num_cpus * 128 KiB`):
//     per-CPU RD_base (`+0x00000`) + SGI_base (`+0x10000`) for SGIs (`0..15`)
//     and PPIs (`16..31`).
//   - Per-CPU CPU Interface (`A64GicSysRegTarget` adapters): `ICC_SRE_EL1`,
//     `ICC_PMR_EL1`, `ICC_BPR1_EL1`, `ICC_CTLR_EL1` (`EOImode`),
//     `ICC_IGRPEN1_EL1`, `ICC_IAR1_EL1`, `ICC_EOIR1_EL1`, `ICC_DIR_EL1`,
//     `ICC_HPPIR1_EL1`, `ICC_RPR_EL1`, `ICC_AP1R0..3_EL1`, `ICC_SGI1R_EL1`.
//
// CONCURRENCY & LOCK HIERARCHY:
// 1. Single internal `mu_` protects all Distributor, Redistributor, and CPU
//    interface state — zero multi-object lock ordering hazards.
// 2. Lock-free `irq_pending_` and `wake_pending_` atomics allow `Machine` and
//    `SmpCoordinator::HandleWfiIdle()` to poll pending IRQs without locking.
// 3. `irq_wake_cb_` and per-CPU `timer_poll_cb_` are ALWAYS invoked strictly
//    OUTSIDE `mu_`.
// =============================================================================

#include <array>
#include <atomic>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <vector>

#include "core/arch/aarch64/a64_gic_interface.hpp"
#include "core/mmio_device.hpp"
#include "core/types.hpp"
#include "hw/intc/gicv3_its.hpp"
#include "hw/intc/irq_controller.hpp"

namespace prism {

class Gicv3 final : public PlatformIrqController {
 public:
  static constexpr uint64_t kDefaultGicdBase = 0x0800'0000ULL;
  static constexpr uint64_t kGicdSize = 0x0001'0000ULL;    // 64 KiB
  static constexpr uint64_t kDefaultGitsBase = Gicv3Its::kDefaultBase;
  static constexpr uint64_t kGitsSize = Gicv3Its::kSize;   // 128 KiB
  static constexpr uint64_t kDefaultGicrBase = 0x080A'0000ULL;
  static constexpr uint64_t kGicrStride = 0x0002'0000ULL;  // 128 KiB per CPU (RD + SGI frames)

  static constexpr uint32_t kNumIntids = 256U;             // 0..15 SGI, 16..31 PPI, 32..255 SPI
  static constexpr uint32_t kFirstPpi = 16U;
  static constexpr uint32_t kFirstSpi = 32U;
  static constexpr uint32_t kFirstLpi = Gicv3Its::kFirstLpi;
  static constexpr uint32_t kMaxIntidExclusive = Gicv3Its::kMaxIntidExclusive;
  static constexpr uint32_t kSpuriousIntid = 1023U;
  static constexpr uint32_t kPpiVtimer = 27U;
  static constexpr uint32_t kPpiPtimerNs = 30U;

  // Per-CPU callback polling live Generic Timer pending lines on that CPU's own
  // thread before `ICC_IAR1_EL1`/`ICC_EOIR1_EL1`/`ICC_HPPIR1_EL1` operations.
  using TimerPollFn = std::function<void(bool& vtimer_pending, bool& ptimer_pending)>;

  explicit Gicv3(uint32_t num_cpus, uint64_t gicd_base = kDefaultGicdBase,
                 uint64_t gicr_base = kDefaultGicrBase, uint64_t gits_base = kDefaultGitsBase);
  ~Gicv3() override = default;

  Gicv3(const Gicv3&) = delete;
  Gicv3& operator=(const Gicv3&) = delete;

  // `PlatformIrqController` overrides (`SetIrq` takes full GIC SPI INTID `32..255`).
  Status RegisterMmio(AddressSpace& bus) override;
  void SetIrq(uint32_t spi_intid, bool level) override;
  bool MeipPending(uint32_t /*hart_id*/) const noexcept override { return false; }
  bool SeipPending(uint32_t /*hart_id*/) const noexcept override { return false; }
  void SetIrqWakeCallback(std::function<void()> cb) override;
  void WriteMsi(uint64_t addr, uint32_t data, uint32_t requester_id = 0U) override;
  void Reset() override;

  // Attaches `bus` for lock-free guest DRAM reads (`GICR_PROPBASER`, ITS queue).
  // Invoked automatically by `RegisterMmio(bus)`.
  void AttachBus(AddressSpace& bus) noexcept;

  // AArch64-specific per-CPU PPI, timer refresh, wake, and `ICC_*_EL1` hooks.
  void SetPpi(uint32_t cpu_id, uint32_t ppi_intid, bool level);
  void SetCpuTimerPoll(uint32_t cpu_id, TimerPollFn cb);

  bool IrqPending(uint32_t cpu_id) const noexcept {
    return cpu_id < num_cpus_ && irq_pending_[cpu_id].load(std::memory_order_acquire);
  }
  bool FiqPending(uint32_t /*cpu_id*/) const noexcept { return false; }
  bool HasPendingWake(uint32_t cpu_id) const noexcept {
    return cpu_id < num_cpus_ && wake_pending_[cpu_id].load(std::memory_order_acquire);
  }

  A64GicSysRegTarget* CpuGicTarget(uint32_t cpu_id) noexcept {
    return (cpu_id < num_cpus_) ? &cpu_targets_[cpu_id] : nullptr;
  }

  // Direct MMIO accessors (also exposed for unit tests).
  uint64_t ReadGicd(uint64_t offset, uint8_t size);
  void WriteGicd(uint64_t offset, uint8_t size, uint64_t value);
  uint64_t ReadGicr(uint64_t offset, uint8_t size);
  void WriteGicr(uint64_t offset, uint8_t size, uint64_t value);
  uint64_t ReadGits(uint64_t offset, uint8_t size);
  void WriteGits(uint64_t offset, uint8_t size, uint64_t value);

 private:
  // Thin MMIO `Device` views forwarding to `Gicv3` without extra locks.
  class GicdView final : public Device {
   public:
    explicit GicdView(Gicv3& parent) : parent_(parent) {}
    uint64_t Read(uint64_t offset, uint8_t size) override { return parent_.ReadGicd(offset, size); }
    uint64_t Peek(uint64_t offset, uint8_t size) override { return parent_.ReadGicd(offset, size); }
    void Write(uint64_t offset, uint8_t size, uint64_t value) override {
      parent_.WriteGicd(offset, size, value);
    }
    void Reset() override {}

   private:
    Gicv3& parent_;
  };

  class GicrView final : public Device {
   public:
    explicit GicrView(Gicv3& parent) : parent_(parent) {}
    uint64_t Read(uint64_t offset, uint8_t size) override { return parent_.ReadGicr(offset, size); }
    uint64_t Peek(uint64_t offset, uint8_t size) override { return parent_.ReadGicr(offset, size); }
    void Write(uint64_t offset, uint8_t size, uint64_t value) override {
      parent_.WriteGicr(offset, size, value);
    }
    void Reset() override {}

   private:
    Gicv3& parent_;
  };

  class GitsView final : public Device {
   public:
    explicit GitsView(Gicv3& parent) : parent_(parent) {}
    uint64_t Read(uint64_t offset, uint8_t size) override { return parent_.ReadGits(offset, size); }
    uint64_t Peek(uint64_t offset, uint8_t size) override { return parent_.ReadGits(offset, size); }
    void Write(uint64_t offset, uint8_t size, uint64_t value) override {
      parent_.WriteGits(offset, size, value);
    }
    void Reset() override {}

   private:
    Gicv3& parent_;
  };

  class LpiSinkAdapter final : public Gicv3LpiSink {
   public:
    explicit LpiSinkAdapter(Gicv3& parent) : parent_(parent) {}
    bool SetLpiPendingLocked(uint32_t cpu_id, uint32_t intid, bool pending) override {
      return parent_.SetLpiPendingLocked(cpu_id, intid, pending);
    }
    bool RefreshLpiConfigLocked(uint32_t cpu_id, uint32_t intid) override {
      return parent_.RefreshLpiConfigLocked(cpu_id, intid);
    }
    bool RefreshAllLpiConfigsLocked(uint32_t cpu_id) override {
      return parent_.RefreshAllLpiConfigsLocked(cpu_id);
    }
    bool DiscardLpiLocked(uint32_t cpu_id, uint32_t intid) override {
      return parent_.DiscardLpiLocked(cpu_id, intid);
    }
    bool MoveLpiLocked(uint32_t old_cpu, uint32_t new_cpu, uint32_t intid) override {
      return parent_.MoveLpiLocked(old_cpu, new_cpu, intid);
    }

   private:
    Gicv3& parent_;
  };

  class CpuTarget final : public A64GicSysRegTarget {
   public:
    CpuTarget(Gicv3& parent, uint32_t cpu_id) : parent_(parent), cpu_id_(cpu_id) {}
    bool ReadIccSysReg(uint16_t key, uint64_t& val_out) noexcept override {
      return parent_.ReadIcc(cpu_id_, key, val_out);
    }
    bool WriteIccSysReg(uint16_t key, uint64_t val) noexcept override {
      return parent_.WriteIcc(cpu_id_, key, val);
    }

   private:
    Gicv3& parent_;
    uint32_t cpu_id_;
  };

  struct LpiEntry {
    bool pending = false;
    bool enabled = false;
    uint8_t prio = 0xA0U;
  };

  struct CpuGicState {
    // GICR RD_base state.
    bool processor_sleep = true;
    bool lpis_enabled = false;
    uint64_t propbaser = 0ULL;
    uint64_t pendbaser = 0ULL;
    std::unordered_map<uint32_t, LpiEntry> lpis;

    // GICR SGI_base state (INTIDs `0..31`).
    uint32_t igroup = 0xFFFF'FFFFU;
    uint32_t enabled = 0U;
    uint32_t sw_pending = 0U;
    uint32_t level_high = 0U;
    uint32_t active = 0U;
    uint32_t icfgr1 = 0U;  // PPIs `16..31` (default level-sensitive)
    std::array<uint8_t, 32> prio{};

    // CPU Interface (`ICC_*_EL1`) state.
    uint8_t icc_pmr = 0U;
    uint8_t icc_bpr0 = 3U;
    uint8_t icc_bpr1 = 3U;
    bool icc_igrpen1 = false;
    bool icc_eoi_mode = false;
    std::array<uint32_t, 4> icc_ap0r{};
    std::array<uint32_t, 4> icc_ap1r{};
    std::array<uint8_t, 32> active_prio_stack{};
    uint32_t active_prio_depth = 0U;

    uint8_t RunningPriority() const noexcept {
      return (active_prio_depth == 0U) ? 0xFFU : active_prio_stack[active_prio_depth - 1U];
    }
  };

  bool ReadIcc(uint32_t cpu_id, uint16_t key, uint64_t& val_out) noexcept;
  bool WriteIcc(uint32_t cpu_id, uint16_t key, uint64_t val) noexcept;

  // Lock-held LPI helpers invoked by `Gicv3Its` and `GICR_*LPIR` registers.
  bool LoadLpiConfigByteLocked(uint32_t cpu_id, uint32_t intid, bool& enabled_out,
                               uint8_t& prio_out) const noexcept;
  bool SetLpiPendingLocked(uint32_t cpu_id, uint32_t intid, bool pending);
  bool RefreshLpiConfigLocked(uint32_t cpu_id, uint32_t intid);
  bool RefreshAllLpiConfigsLocked(uint32_t cpu_id);
  bool DiscardLpiLocked(uint32_t cpu_id, uint32_t intid);
  bool MoveLpiLocked(uint32_t old_cpu, uint32_t new_cpu, uint32_t intid);

  void RefreshCpuTimersUnlocked(uint32_t cpu_id);
  void UpdatePpiLocked(uint32_t cpu_id, uint32_t ppi_intid, bool level);
  uint32_t FindHighestPendingLocked(uint32_t cpu_id, uint8_t& prio_out) const noexcept;
  bool RecomputeCpuLocked(uint32_t cpu_id) noexcept;
  bool RecomputeAllLocked() noexcept;
  void NotifyWake(bool should_wake) const;

  uint32_t num_cpus_ = 1U;
  uint64_t gicd_base_ = kDefaultGicdBase;
  uint64_t gicr_base_ = kDefaultGicrBase;
  uint64_t gits_base_ = kDefaultGitsBase;
  const AddressSpace* bus_ = nullptr;

  mutable std::mutex mu_;

  // Distributor (`GICD`) shared SPI state (`INTID 32..255`).
  bool gicd_enable_grp1_ = false;
  std::array<uint32_t, 8> spi_igroup_{};
  std::array<uint32_t, 8> spi_enabled_{};
  std::array<uint32_t, 8> spi_sw_pending_{};
  std::array<uint32_t, 8> spi_level_high_{};
  std::array<uint32_t, 8> spi_active_{};
  std::array<uint32_t, 16> spi_icfgr_{};
  std::array<uint8_t, kNumIntids> spi_prio_{};
  std::array<uint64_t, kNumIntids> spi_irouter_{};

  std::array<CpuGicState, kMaxCpus> cpus_{};
  std::array<std::atomic<bool>, kMaxCpus> irq_pending_{};
  std::array<std::atomic<bool>, kMaxCpus> wake_pending_{};
  std::array<TimerPollFn, kMaxCpus> timer_polls_{};

  std::function<void()> irq_wake_cb_;
  LpiSinkAdapter lpi_sink_;
  std::unique_ptr<Gicv3Its> its_;
  GicdView gicd_view_;
  GicrView gicr_view_;
  GitsView gits_view_;
  std::vector<CpuTarget> cpu_targets_;
};

}  // namespace prism
