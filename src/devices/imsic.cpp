// =============================================================================
// devices/imsic.cpp — RISC-V AIA IMSIC Implementation
// =============================================================================

#include "devices/imsic.hpp"

#include <algorithm>
#include <bit>
#include <cstdint>
#include <mutex>
#include <utility>

namespace prism {
namespace {

constexpr uint32_t ByteSwap32(uint32_t v) noexcept {
  return ((v & 0x0000'00FFU) << 24U) | ((v & 0x0000'FF00U) << 8U) | ((v & 0x00FF'0000U) >> 8U) |
         ((v & 0xFF00'0000U) >> 24U);
}

constexpr bool IsLegalRv64ImsicSelector(uint32_t isel) noexcept {
  if (isel == Imsic::kSelEiDelivery || isel == Imsic::kSelEiThreshold) {
    return true;
  }
  if (isel >= Imsic::kSelEipBase && isel <= Imsic::kSelEipEnd) {
    return (isel & 1U) == 0U;
  }
  if (isel >= Imsic::kSelEieBase && isel <= Imsic::kSelEieEnd) {
    return (isel & 1U) == 0U;
  }
  return false;
}

}  // namespace

// -----------------------------------------------------------------------------
// `Imsic::InterruptFile`
// -----------------------------------------------------------------------------

uint32_t Imsic::InterruptFile::ComputeTopEiidLocked() const noexcept {
  if (eidelivery != 1U) {
    return 0U;
  }

  for (uint32_t w = 0U; w < kNumWords; ++w) {
    const uint64_t active = eip[w] & eie[w];
    if (active == 0ULL) {
      continue;
    }

    // Smallest minor interrupt identity has highest priority (AIA Spec §3.2).
    const uint32_t id = (w * 64U) + static_cast<uint32_t>(std::countr_zero(active));
    if (id == 0U || id > kNumIds) {
      continue;
    }
    if (eithreshold != 0U && id >= eithreshold) {
      return 0U;
    }
    return id;
  }

  return 0U;
}

bool Imsic::InterruptFile::RefreshPendingLocked() noexcept {
  const bool next = (ComputeTopEiidLocked() != 0U);
  const bool prev = irq_pending.exchange(next, std::memory_order_acq_rel);
  return !prev && next;
}

// -----------------------------------------------------------------------------
// `Imsic::FileMmioView`
// -----------------------------------------------------------------------------

uint64_t Imsic::FileMmioView::Read(uint64_t /*offset*/, uint8_t /*size*/) {
  // Per RISC-V AIA Spec §3.5, reads from an IMSIC interrupt file return 0.
  return 0ULL;
}

uint64_t Imsic::FileMmioView::Peek(uint64_t /*offset*/, uint8_t /*size*/) {
  return 0ULL;
}

void Imsic::FileMmioView::Write(uint64_t offset, uint8_t size, uint64_t value) {
  parent_.HandleMmioWrite(is_machine_, offset, size, value);
}

// -----------------------------------------------------------------------------
// `Imsic::HartTarget` (`ImsicCsrTarget`)
// -----------------------------------------------------------------------------

bool Imsic::HartTarget::IsValidSelector(uint32_t isel) const noexcept {
  return IsLegalRv64ImsicSelector(isel);
}

uint64_t Imsic::HartTarget::ReadIndirect(bool is_machine, uint32_t isel) const {
  if (parent_ == nullptr || hart_id_ >= parent_->num_harts_) {
    return 0ULL;
  }

  const InterruptFile& f = parent_->FileFor(hart_id_, is_machine);
  std::lock_guard<std::mutex> lock(f.mu);

  if (isel == kSelEiDelivery) {
    return f.eidelivery;
  }
  if (isel == kSelEiThreshold) {
    return f.eithreshold;
  }

  if (isel >= kSelEipBase && isel <= kSelEipEnd && (isel & 1U) == 0U) {
    const uint32_t word_idx = (isel - kSelEipBase) >> 1U;
    return (word_idx < kNumWords) ? f.eip[word_idx] : 0ULL;
  }

  if (isel >= kSelEieBase && isel <= kSelEieEnd && (isel & 1U) == 0U) {
    const uint32_t word_idx = (isel - kSelEieBase) >> 1U;
    return (word_idx < kNumWords) ? f.eie[word_idx] : 0ULL;
  }

  return 0ULL;
}

void Imsic::HartTarget::WriteIndirect(bool is_machine, uint32_t isel, uint64_t val) {
  if (parent_ == nullptr || hart_id_ >= parent_->num_harts_) {
    return;
  }

  bool wake = false;
  {
    InterruptFile& f = parent_->FileFor(hart_id_, is_machine);
    std::lock_guard<std::mutex> lock(f.mu);

    if (isel == kSelEiDelivery) {
      // WARL `{0, 1}` (pass-through `0x40000000` is unused in `aplic-imsic`).
      const uint32_t req = static_cast<uint32_t>(val & 0xFFFF'FFFFULL);
      if (req == 0U || req == 1U) {
        f.eidelivery = req;
      }
      wake = f.RefreshPendingLocked();
    } else if (isel == kSelEiThreshold) {
      // WARL masked to implemented ID range `0..kNumIds` (`0..255`).
      f.eithreshold = static_cast<uint32_t>(val & 0xFFULL);
      wake = f.RefreshPendingLocked();
    } else if (isel >= kSelEipBase && isel <= kSelEipEnd && (isel & 1U) == 0U) {
      const uint32_t word_idx = (isel - kSelEipBase) >> 1U;
      if (word_idx < kNumWords) {
        f.eip[word_idx] = (word_idx == 0U) ? (val & ~uint64_t{1}) : val;
        wake = f.RefreshPendingLocked();
      }
    } else if (isel >= kSelEieBase && isel <= kSelEieEnd && (isel & 1U) == 0U) {
      const uint32_t word_idx = (isel - kSelEieBase) >> 1U;
      if (word_idx < kNumWords) {
        f.eie[word_idx] = (word_idx == 0U) ? (val & ~uint64_t{1}) : val;
        wake = f.RefreshPendingLocked();
      }
    }
  }

  if (wake) {
    parent_->NotifyWake();
  }
}

uint64_t Imsic::HartTarget::ReadTopei(bool is_machine) const {
  if (parent_ == nullptr || hart_id_ >= parent_->num_harts_) {
    return 0ULL;
  }

  const InterruptFile& f = parent_->FileFor(hart_id_, is_machine);
  std::lock_guard<std::mutex> lock(f.mu);
  const uint32_t id = f.ComputeTopEiidLocked();
  return (id != 0U) ? ((static_cast<uint64_t>(id) << 16U) | static_cast<uint64_t>(id)) : 0ULL;
}

uint64_t Imsic::HartTarget::ClaimTopei(bool is_machine) {
  if (parent_ == nullptr || hart_id_ >= parent_->num_harts_) {
    return 0ULL;
  }

  InterruptFile& f = parent_->FileFor(hart_id_, is_machine);
  std::lock_guard<std::mutex> lock(f.mu);
  const uint32_t id = f.ComputeTopEiidLocked();
  if (id == 0U) {
    return 0ULL;
  }

  f.eip[id >> 6U] &= ~(uint64_t{1} << (id & 63U));
  (void)f.RefreshPendingLocked();
  return (static_cast<uint64_t>(id) << 16U) | static_cast<uint64_t>(id);
}

bool Imsic::HartTarget::MeipPending() const noexcept {
  return (parent_ != nullptr) && parent_->MeipPending(hart_id_);
}

bool Imsic::HartTarget::SeipPending() const noexcept {
  return (parent_ != nullptr) && parent_->SeipPending(hart_id_);
}

// -----------------------------------------------------------------------------
// `Imsic` Public API
// -----------------------------------------------------------------------------

Imsic::Imsic(uint32_t num_harts, std::function<void()> on_irq_wake, uint64_t m_base_addr,
             uint64_t s_base_addr)
    : num_harts_(std::clamp(num_harts, 1U, kMaxHarts)),
      m_base_addr_(m_base_addr),
      s_base_addr_(s_base_addr),
      on_irq_wake_(std::move(on_irq_wake)),
      m_mmio_view_(*this, /*is_machine=*/true),
      s_mmio_view_(*this, /*is_machine=*/false) {
  for (uint32_t h = 0U; h < kMaxHarts; ++h) {
    hart_targets_[h].Bind(this, h);
  }
}

ImsicCsrTarget* Imsic::HartCsrTarget(uint32_t hart_id) noexcept {
  return (hart_id < num_harts_) ? &hart_targets_[hart_id] : nullptr;
}

void Imsic::SetIrqWakeCallback(std::function<void()> cb) {
  std::lock_guard<std::mutex> lock(wake_mu_);
  on_irq_wake_ = std::move(cb);
}

void Imsic::NotifyWake() {
  std::function<void()> cb;
  {
    std::lock_guard<std::mutex> lock(wake_mu_);
    cb = on_irq_wake_;
  }
  if (cb) {
    cb();
  }
}

void Imsic::DeliverInterrupt(uint32_t hart_id, bool is_machine, uint32_t eiid) {
  if (hart_id >= num_harts_ || eiid == 0U || eiid > kNumIds) {
    return;
  }

  bool wake = false;
  {
    InterruptFile& f = FileFor(hart_id, is_machine);
    std::lock_guard<std::mutex> lock(f.mu);
    f.eip[eiid >> 6U] |= (uint64_t{1} << (eiid & 63U));
    wake = f.RefreshPendingLocked();
  }

  if (wake) {
    NotifyWake();
  }
}

void Imsic::HandleMmioWrite(bool is_machine, uint64_t offset, uint8_t size, uint64_t value) {
  // Per AIA Spec §3.5, only naturally aligned 32-bit writes to `seteipnum_le`
  // (`+0x00`) or `seteipnum_be` (`+0x04`) trigger interrupt delivery.
  if (size != 4U) {
    return;
  }

  const uint64_t hart = offset / kHartStride;
  const uint64_t page_off = offset % kHartStride;
  if (hart >= num_harts_) {
    return;
  }

  uint32_t eiid = 0U;
  if (page_off == kRegSetEipNumLe) {
    eiid = static_cast<uint32_t>(value & 0xFFFF'FFFFULL);
  } else if (page_off == kRegSetEipNumBe) {
    eiid = ByteSwap32(static_cast<uint32_t>(value & 0xFFFF'FFFFULL));
  } else {
    return;
  }

  DeliverInterrupt(static_cast<uint32_t>(hart), is_machine, eiid);
}

void Imsic::WriteMsi(uint64_t addr, uint32_t data) {
  const uint64_t window_bytes = ApertureSize();

  if (addr >= s_base_addr_ && addr - s_base_addr_ < window_bytes) {
    HandleMmioWrite(/*is_machine=*/false, addr - s_base_addr_, 4U, data);
    return;
  }

  if (addr >= m_base_addr_ && addr - m_base_addr_ < window_bytes) {
    HandleMmioWrite(/*is_machine=*/true, addr - m_base_addr_, 4U, data);
    return;
  }

  // Silently ignore any MSI targeting outside IMSIC apertures (prevents guest
  // MSI-X table entries from re-entering other MMIO devices under device locks).
}

bool Imsic::MeipPending(uint32_t hart_id) const noexcept {
  if (hart_id >= num_harts_) {
    return false;
  }
  return m_files_[hart_id].irq_pending.load(std::memory_order_acquire);
}

bool Imsic::SeipPending(uint32_t hart_id) const noexcept {
  if (hart_id >= num_harts_) {
    return false;
  }
  return s_files_[hart_id].irq_pending.load(std::memory_order_acquire);
}

void Imsic::Reset() {
  for (uint32_t h = 0U; h < num_harts_; ++h) {
    for (bool is_m : {true, false}) {
      InterruptFile& f = FileFor(h, is_m);
      std::lock_guard<std::mutex> lock(f.mu);
      f.eidelivery = 0U;
      f.eithreshold = 0U;
      f.eip.fill(0ULL);
      f.eie.fill(0ULL);
      f.irq_pending.store(false, std::memory_order_release);
    }
  }
}

}  // namespace prism
