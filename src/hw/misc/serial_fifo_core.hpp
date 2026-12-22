#pragma once

// =============================================================================
// hw/misc/serial_fifo_core.hpp — Shared Bounded RX FIFO & TX Callback Helper
// =============================================================================
//
// Lightweight value helper composed by `Uart16550`, `Pl011`, and `SifiveUart`:
//   - Owns a bounded `std::deque<uint8_t>` RX queue with explicit capacity so
//     an unread guest (or loopback writes) cannot grow host memory unboundedly.
//   - Owns the host TX byte sink `std::function<void(uint8_t)>`.
//
// CONCURRENCY & LOCK HIERARCHY:
// `SerialFifoCore` intentionally holds no mutex so each UART preserves its
// single `mu_` (`Uart::mu_` -> leaf `PlatformIrqController`). Callers MUST
// hold their owning `mu_` across all accesses and invoke the callback returned
// by `CopyTxCallback()` strictly outside `mu_`.
// =============================================================================

#include <cstddef>
#include <cstdint>
#include <deque>
#include <functional>
#include <utility>

namespace prism {

// Bounded RX FIFO and host TX callback storage shared by UART peripherals.
class SerialFifoCore {
 public:
  using TxCallback = std::function<void(uint8_t)>;

  explicit SerialFifoCore(size_t capacity, TxCallback tx_cb = {})
      : capacity_(capacity), tx_cb_(std::move(tx_cb)) {}

  // Enqueues `byte` if capacity permits; returns `false` and drops when full.
  bool PushRx(uint8_t byte) {
    if (rx_fifo_.size() >= capacity_) {
      return false;
    }
    rx_fifo_.push_back(byte);
    return true;
  }

  // Pops the oldest RX byte into `out`; returns `false` if the FIFO is empty.
  bool PopRx(uint8_t& out) {
    if (rx_fifo_.empty()) {
      return false;
    }
    out = rx_fifo_.front();
    rx_fifo_.pop_front();
    return true;
  }

  // Copies the oldest RX byte into `out` without removing it.
  bool PeekRx(uint8_t& out) const noexcept {
    if (rx_fifo_.empty()) {
      return false;
    }
    out = rx_fifo_.front();
    return true;
  }

  void ClearRx() noexcept { rx_fifo_.clear(); }

  bool RxEmpty() const noexcept { return rx_fifo_.empty(); }
  bool RxFull() const noexcept { return rx_fifo_.size() >= capacity_; }
  size_t RxSize() const noexcept { return rx_fifo_.size(); }
  size_t Capacity() const noexcept { return capacity_; }

  void SetTxCallback(TxCallback cb) { tx_cb_ = std::move(cb); }

  // Copies the TX callback under `mu_` so the caller invokes it outside `mu_`.
  TxCallback CopyTxCallback() const { return tx_cb_; }

 private:
  size_t capacity_ = 0U;
  std::deque<uint8_t> rx_fifo_;
  TxCallback tx_cb_;
};

}  // namespace prism
