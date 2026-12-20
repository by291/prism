#pragma once

// =============================================================================
// hw/x86/x86_acpi_pm.hpp — Q35 ACPI PM Registers & Minimal 8254 PIT Ch2 Stub
// =============================================================================
//
// Exposes three disjoint `IoPortDevice` views registered into `IoPortSpace`:
//   1. `AcpiPmDevice()` (`0x0600..0x060F`, 16 bytes):
//        - `+0x00` `PM1_STS` (2B W1C)
//        - `+0x02` `PM1_EN`  (2B RW)
//        - `+0x04` `PM1a_CNT` (2B RW): writing `SLP_EN | SLP_TYP=5` (S5) clears
//          `SLP_EN` and invokes `on_poweroff_(0)` strictly outside `mu_`.
//        - `+0x08` `PM_TMR`  (4B RO): 32-bit monotonic counter scaled from
//          `counter_now_fn_()` to exact `3,579,545 Hz` with zero overflow.
//   2. `PitDevice()` (`0x0040..0x0043`, 4 bytes):
//        - Minimal 8254 PIT (`ch0..ch2` data ports and `0x43` latch/mode byte)
//          driven monotonically from `counter_now_fn_()` at `1,193,182 Hz`.
//   3. `PortBDevice()` (`0x0061`, 1 byte):
//        - Bit 0 `GATE2` (RW; rising edge starts PIT ch2 countdown).
//        - Bit 1 `SPKR` (RW).
//        - Bit 4 `REFRESH` (toggles on each non-peek read).
//        - Bit 5 `OUT2` (RO; `1` once `GATE2 == 1` and elapsed PIT ticks >=
//          programmed ch2 reload value, letting Linux PIT/TSC calibration pass).
//
// CONCURRENCY:
// - `counter_now_fn_()` and `on_poweroff_(0)` are ALWAYS invoked strictly
//   outside `mu_`.
// =============================================================================

#include <array>
#include <cstdint>
#include <functional>
#include <mutex>

#include "core/io_port_device.hpp"

namespace prism {

// Q35 ACPI PM block plus minimal 8254 PIT / Port B calibration views.
class X86AcpiPm final {
 public:
  static constexpr uint16_t kAcpiPmBase = 0x0600U;
  static constexpr uint32_t kAcpiPmSize = 16U;
  static constexpr uint16_t kPitBase = 0x0040U;
  static constexpr uint32_t kPitSize = 4U;
  static constexpr uint16_t kPortBBase = 0x0061U;
  static constexpr uint32_t kPortBSize = 1U;

  static constexpr uint64_t kPmTimerFreqHz = 3'579'545ULL;
  static constexpr uint64_t kPitFreqHz = 1'193'182ULL;

  // ACPI PM register offsets relative to `kAcpiPmBase`.
  static constexpr uint16_t kRegPm1Sts = 0x00U;
  static constexpr uint16_t kRegPm1En = 0x02U;
  static constexpr uint16_t kRegPm1Cnt = 0x04U;
  static constexpr uint16_t kRegPmTmr = 0x08U;

  // `PM1a_CNT` bit fields.
  static constexpr uint16_t kPm1CntSciEn = 1U << 0;
  static constexpr uint16_t kPm1CntSlpTypShift = 10U;
  static constexpr uint16_t kPm1CntSlpTypMask = 7U;
  static constexpr uint16_t kPm1CntSlpEn = 1U << 13;
  static constexpr uint16_t kSlpTypS5 = 5U;

  // Port B (`0x61`) bit fields.
  static constexpr uint8_t kPortBGate2 = 1U << 0;
  static constexpr uint8_t kPortBSpkr = 1U << 1;
  static constexpr uint8_t kPortBRefresh = 1U << 4;
  static constexpr uint8_t kPortBOut2 = 1U << 5;

  using CounterNowFn = std::function<uint64_t()>;
  using PoweroffFn = std::function<void(int exit_code)>;

  X86AcpiPm(CounterNowFn counter_now_fn, uint64_t counter_freq_hz, PoweroffFn on_poweroff = {});
  ~X86AcpiPm() = default;

  X86AcpiPm(const X86AcpiPm&) = delete;
  X86AcpiPm& operator=(const X86AcpiPm&) = delete;

  IoPortDevice* AcpiPmDevice() noexcept { return &pm_view_; }
  IoPortDevice* PitDevice() noexcept { return &pit_view_; }
  IoPortDevice* PortBDevice() noexcept { return &port_b_view_; }

  void Reset();

 private:
  class AcpiPmView final : public IoPortDevice {
   public:
    explicit AcpiPmView(X86AcpiPm& parent) noexcept : parent_(parent) {}
    uint32_t ReadPort(uint16_t offset, uint8_t size) override {
      return parent_.ReadPm(offset, size);
    }
    uint32_t PeekPort(uint16_t offset, uint8_t size) override {
      return parent_.ReadPm(offset, size);
    }
    void WritePort(uint16_t offset, uint8_t size, uint32_t value) override {
      parent_.WritePm(offset, size, value);
    }
    void Reset() override { parent_.ResetPm(); }

   private:
    X86AcpiPm& parent_;
  };

  class PitView final : public IoPortDevice {
   public:
    explicit PitView(X86AcpiPm& parent) noexcept : parent_(parent) {}
    uint32_t ReadPort(uint16_t offset, uint8_t size) override {
      return parent_.ReadPit(offset, size, /*peek=*/false);
    }
    uint32_t PeekPort(uint16_t offset, uint8_t size) override {
      return parent_.ReadPit(offset, size, /*peek=*/true);
    }
    void WritePort(uint16_t offset, uint8_t size, uint32_t value) override {
      parent_.WritePit(offset, size, value);
    }
    void Reset() override { parent_.ResetPit(); }

   private:
    X86AcpiPm& parent_;
  };

  class PortBView final : public IoPortDevice {
   public:
    explicit PortBView(X86AcpiPm& parent) noexcept : parent_(parent) {}
    uint32_t ReadPort(uint16_t offset, uint8_t size) override {
      return parent_.ReadPortB(offset, size, /*peek=*/false);
    }
    uint32_t PeekPort(uint16_t offset, uint8_t size) override {
      return parent_.ReadPortB(offset, size, /*peek=*/true);
    }
    void WritePort(uint16_t offset, uint8_t size, uint32_t value) override {
      parent_.WritePortB(offset, size, value);
    }
    void Reset() override { parent_.ResetPortB(); }

   private:
    X86AcpiPm& parent_;
  };

  struct PitChannel {
    uint16_t reload = 0U;
    uint16_t latched_count = 0U;
    uint64_t start_ticks = 0ULL;
    uint8_t access_mode = 3U;  // 1=lo, 2=hi, 3=lo/hi
    uint8_t mode = 0U;
    bool read_high = false;
    bool write_high = false;
    bool count_latched = false;
    bool running = false;
    bool has_reload = false;
  };

  uint64_t SampleCounterUnlocked() const;
  uint32_t ReadPm(uint16_t offset, uint8_t size);
  void WritePm(uint16_t offset, uint8_t size, uint32_t value);
  uint32_t ReadPit(uint16_t offset, uint8_t size, bool peek);
  void WritePit(uint16_t offset, uint8_t size, uint32_t value);
  uint32_t ReadPortB(uint16_t offset, uint8_t size, bool peek);
  void WritePortB(uint16_t offset, uint8_t size, uint32_t value);

  void ResetPm();
  void ResetPit();
  void ResetPortB();

  uint16_t ComputePitCountLocked(size_t ch_idx, uint64_t now_ticks) const noexcept;
  bool ComputeOut2Locked(uint64_t now_ticks) const noexcept;

  CounterNowFn counter_now_fn_;
  uint64_t counter_freq_hz_ = 1ULL;
  PoweroffFn on_poweroff_;

  mutable std::mutex mu_;
  uint16_t pm1_sts_ = 0U;
  uint16_t pm1_en_ = 0U;
  uint16_t pm1_cnt_ = 0U;

  std::array<PitChannel, 3> pit_{};
  uint8_t port_b_ = 0U;
  bool port_b_refresh_ = false;

  AcpiPmView pm_view_;
  PitView pit_view_;
  PortBView port_b_view_;
};

}  // namespace prism
