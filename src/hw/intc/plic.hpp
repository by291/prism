#pragma once

// =============================================================================
// hw/intc/plic.hpp — Multi-Hart RISC-V Platform-Level Interrupt Controller
// =============================================================================
//
// Models a multi-hart RISC-V PLIC (default `0x0C00_0000`, `6 MiB`) supporting
// up to `kMaxIrqs - 1` (`1023`, default `95`) interrupt sources across two
// context layouts:
//   - `SYMMETRIC_MS` (QEMU `virt`): `2 * num_harts` contexts (`2 * h` = M-mode,
//     `2 * h + 1` = S-mode).
//   - `HART0_M_ONLY` (SiFive FU540 / `sifive_u`): `2 * num_harts - 1` contexts
//     (Hart 0 E51 monitor has context `0` = M-mode only; Hart `h >= 1` U54 has
//     `2 * h - 1` = M-mode and `2 * h` = S-mode).
//   - `0x000000 + irq * 4`: Source priority (`irq = 0` hardwired 0).
//   - `0x001000 + (irq / 32) * 4`: Read-only interrupt pending bitmap.
//   - `0x002000 + ctx * 0x80 + (irq / 32) * 4`: Per-context enable bitmap.
//   - `0x200000 + ctx * 0x1000`: Context priority threshold.
//   - `0x200004 + ctx * 0x1000`: Context claim (read) / complete (write).
//
// ARCHITECTURAL & CONCURRENCY INVARIANTS:
// 1. Level-triggered gateway semantics: `ClaimIrq` atomically returns the
//    highest-priority pending+enabled+unclaimed IRQ with `priority > threshold`
//    (lowest IRQ ID breaks ties), clears its pending bit, and marks it in-flight.
//    `CompleteIrq` clears in-flight and immediately re-latches pending if the
//    device line is still asserted.
// 2. `mu_` serializes `SetIrq`, `Read`, and `Write`, while `MeipPending(h)` and
//    `SeipPending(h)` perform lock-free atomic loads.
// 3. `on_irq_wake_` is always invoked OUTSIDE `mu_` when any context transitions
//    from not-pending to pending, waking sleeping `WFI` harts cleanly.
// =============================================================================

#include <array>
#include <atomic>
#include <cstdint>
#include <functional>
#include <mutex>

#include "core/mmio_device.hpp"
#include "core/mmu/address_space.hpp"
#include "core/platform_config.hpp"
#include "hw/intc/irq_controller.hpp"

namespace prism {

// Mapping between `(hart_id, privilege)` and flat PLIC context indices.
enum class PlicContextLayout : uint8_t {
  SYMMETRIC_MS = 0,  // Every hart has 2 contexts: `M = 2*h`, `S = 2*h + 1`.
  HART0_M_ONLY = 1,  // Hart 0 has M-only (`0`); Hart `h>=1` has `M = 2*h-1`, `S = 2*h`.
};

// Multi-hart PLIC driving `MEIP`/`SEIP` for up to `kMaxHarts` harts.
class Plic final : public Device, public PlatformIrqController {
 public:
  static constexpr uint64_t kBaseAddr = 0x0C00'0000ULL;
  static constexpr uint64_t kSize = 0x0060'0000ULL;

  static constexpr uint32_t kMaxIrqs = 1024U;
  static constexpr uint32_t kDefaultNumSources = 95U;
  static constexpr uint32_t kNumWords = kMaxIrqs / 32U;
  static constexpr uint32_t kMaxHarts = prism::kMaxHarts;
  static constexpr uint32_t kMaxContexts = kMaxHarts * 2U;
  static constexpr uint32_t kNoContext = ~uint32_t{0};

  static constexpr uint32_t kContextMMode = 0U;
  static constexpr uint32_t kContextSMode = 1U;

  static constexpr uint64_t kPriorityBase = 0x000000ULL;
  static constexpr uint64_t kPendingBase = 0x001000ULL;
  static constexpr uint64_t kEnableBase = 0x002000ULL;
  static constexpr uint64_t kEnableStride = 0x80ULL;
  static constexpr uint64_t kContextBase = 0x200000ULL;
  static constexpr uint64_t kContextStride = 0x1000ULL;

  explicit Plic(uint32_t num_harts = 1U, std::function<void()> on_irq_wake = {},
                uint32_t num_sources = kDefaultNumSources, uint64_t base_addr = kBaseAddr,
                uint64_t size = kSize, PlicContextLayout layout = PlicContextLayout::SYMMETRIC_MS);

  Status RegisterMmio(AddressSpace& bus) override {
    return bus.RegisterMmio(base_addr_, size_, this);
  }

  // Installs or replaces the callback invoked when any context becomes pending.
  void SetIrqWakeCallback(std::function<void()> cb) override;

  // Updates the external level-triggered interrupt line for `irq` (`1..num_sources_`).
  void SetIrq(uint32_t irq, bool level) override;

  uint32_t NumHarts() const noexcept { return num_harts_; }
  uint32_t NumContexts() const noexcept { return num_contexts_; }
  uint32_t NumSources() const noexcept { return num_sources_; }
  uint64_t BaseAddr() const noexcept { return base_addr_; }
  uint64_t Size() const noexcept { return size_; }
  PlicContextLayout ContextLayout() const noexcept { return layout_; }

  // Returns the flat PLIC context index for `(hart_id, is_supervisor)`, or
  // `kNoContext` when that privilege mode has no PLIC context on `hart_id`.
  uint32_t ContextFor(uint32_t hart_id, bool is_supervisor) const noexcept {
    if (hart_id >= num_harts_) {
      return kNoContext;
    }
    if (layout_ == PlicContextLayout::HART0_M_ONLY) {
      if (hart_id == 0U) {
        return is_supervisor ? kNoContext : 0U;
      }
      return is_supervisor ? (hart_id * 2U) : (hart_id * 2U - 1U);
    }
    return hart_id * 2U + (is_supervisor ? 1U : 0U);
  }

  bool MeipPending(uint32_t hart_id = 0U) const noexcept override {
    const uint32_t ctx = ContextFor(hart_id, /*is_supervisor=*/false);
    if (ctx == kNoContext) {
      return false;
    }
    return context_pending_[ctx].load(std::memory_order_acquire);
  }

  bool SeipPending(uint32_t hart_id = 0U) const noexcept override {
    const uint32_t ctx = ContextFor(hart_id, /*is_supervisor=*/true);
    if (ctx == kNoContext) {
      return false;
    }
    return context_pending_[ctx].load(std::memory_order_acquire);
  }

  Plic* AsPlic() noexcept override { return this; }
  const Plic* AsPlic() const noexcept override { return this; }

  uint64_t Read(uint64_t offset, uint8_t size) override;
  uint64_t Peek(uint64_t offset, uint8_t size) override;
  void Write(uint64_t offset, uint8_t size, uint64_t value) override;
  void Reset() override;

 private:
  uint64_t ReadImpl(uint64_t offset, uint8_t size, bool side_effects);
  uint32_t HighestPendingIrqLocked(uint32_t ctx) const noexcept;
  uint32_t ClaimIrqLocked(uint32_t ctx) noexcept;
  bool CompleteIrqLocked(uint32_t ctx, uint32_t irq) noexcept;
  bool UpdateContextOutputsLocked() noexcept;

  uint32_t num_harts_ = 1U;
  uint32_t num_contexts_ = 2U;
  uint32_t num_sources_ = kDefaultNumSources;
  uint64_t base_addr_ = kBaseAddr;
  uint64_t size_ = kSize;
  PlicContextLayout layout_ = PlicContextLayout::SYMMETRIC_MS;
  uint32_t active_words_ = (kDefaultNumSources + 32U) / 32U;
  uint32_t last_word_mask_ = ~uint32_t{0};

  mutable std::mutex mu_;
  std::function<void()> on_irq_wake_;

  std::array<uint32_t, kMaxIrqs> priorities_{};
  std::array<uint32_t, kNumWords> level_words_{};
  std::array<uint32_t, kNumWords> pending_words_{};
  std::array<uint32_t, kNumWords> claimed_words_{};
  std::array<std::array<uint32_t, kNumWords>, kMaxContexts> enable_words_{};
  std::array<uint32_t, kMaxContexts> thresholds_{};
  std::array<std::atomic<bool>, kMaxContexts> context_pending_{};
};

}  // namespace prism
