#pragma once

// =============================================================================
// hw/intc/imsic.hpp — RISC-V AIA Incoming Message-Signaled Interrupt Controller
// =============================================================================
//
// Models QEMU `virt`-compatible per-hart Machine (`0x2400_0000`) and Supervisor
// (`0x2800_0000`) IMSIC interrupt files (`4 KiB` stride per hart, `255` minor
// interrupt identities `1..255`, zero guest interrupt files):
//   - MMIO doorbells per hart (`base + hart * 0x1000`):
//       * `+0x00` `seteipnum_le` (32-bit LE write sets `eip[val]`)
//       * `+0x04` `seteipnum_be` (32-bit BE write sets `eip[bswap32(val)]`)
//       * Reads return `0` (AIA Spec §3.5).
//   - Per-hart indirect CSR files exposed via `ImsicCsrTarget` (`0x70..0xFF`):
//       * `0x70` `eidelivery`  (WARL `{0, 1}`)
//       * `0x72` `eithreshold` (WARL `val & 0xFF`)
//       * `0x80, 0x82, 0x84, 0x86` `eip0, eip2, eip4, eip6` (`eip0[0]` RO-0)
//       * `0x88..0xBE` (even) read-only zero (writes ignored, never traps)
//       * `0xC0, 0xC2, 0xC4, 0xC6` `eie0, eie2, eie4, eie6` (`eie0[0]` RO-0)
//       * `0xC8..0xFE` (even) read-only zero (writes ignored, never traps)
//       * `mtopei`/`stopei`: peek vs. atomic read-and-clear `ClaimTopei()`.
//
// CONCURRENCY & LOCK ORDERING:
//   - Each `(hart, privilege)` file owns an independent leaf `std::mutex mu_`.
//   - `MeipPending(h)` / `SeipPending(h)` are lock-free `acquire` loads.
//   - `on_irq_wake_` is copied under leaf `wake_mu_` and invoked strictly
//     OUTSIDE `File::mu_` on `false -> true` transitions.
//   - `WriteMsi(addr, data)` strictly bounds-checks `addr` against M/S-IMSIC
//     apertures and drops all other addresses, guaranteeing leaf-only locking
//     even if a guest programs an arbitrary MSI-X target address.
// =============================================================================

#include <array>
#include <atomic>
#include <cstdint>
#include <functional>
#include <mutex>

#include "core/cpu/aia_interface.hpp"
#include "core/mmio_device.hpp"
#include "core/platform_config.hpp"

namespace prism {

// Multi-hart M/S-mode RISC-V AIA IMSIC interrupt files.
class Imsic final {
 public:
  static constexpr uint64_t kMBaseAddr = 0x2400'0000ULL;
  static constexpr uint64_t kSBaseAddr = 0x2800'0000ULL;
  static constexpr uint64_t kHartStride = 0x1000ULL;
  static constexpr uint32_t kNumIds = 255U;
  static constexpr uint32_t kMaxHarts = prism::kMaxHarts;
  static constexpr uint32_t kNumWords = 4U;  // 4 * 64 = 256 bits (`0..255`).

  static constexpr uint64_t kRegSetEipNumLe = 0x00ULL;
  static constexpr uint64_t kRegSetEipNumBe = 0x04ULL;

  // Indirect CSR selectors (RISC-V AIA Spec §3.7).
  static constexpr uint32_t kSelEiDelivery = 0x70U;
  static constexpr uint32_t kSelEiThreshold = 0x72U;
  static constexpr uint32_t kSelEipBase = 0x80U;
  static constexpr uint32_t kSelEipEnd = 0xBEU;
  static constexpr uint32_t kSelEieBase = 0xC0U;
  static constexpr uint32_t kSelEieEnd = 0xFEU;

  explicit Imsic(uint32_t num_harts = 1U, std::function<void()> on_irq_wake = {},
                 uint64_t m_base_addr = kMBaseAddr, uint64_t s_base_addr = kSBaseAddr);

  Imsic(const Imsic&) = delete;
  Imsic& operator=(const Imsic&) = delete;

  uint32_t NumHarts() const noexcept { return num_harts_; }
  uint64_t MBaseAddr() const noexcept { return m_base_addr_; }
  uint64_t SBaseAddr() const noexcept { return s_base_addr_; }
  uint64_t ApertureSize() const noexcept { return static_cast<uint64_t>(num_harts_) * kHartStride; }

  // Static MMIO views registered into `AddressSpace` at `kMBaseAddr` & `kSBaseAddr`.
  Device* MFileDevice() noexcept { return &m_mmio_view_; }
  Device* SFileDevice() noexcept { return &s_mmio_view_; }

  // Per-hart CSR bridge wired into `HartContext`'s `CsrBank::SetImsicTarget()`.
  ImsicCsrTarget* HartCsrTarget(uint32_t hart_id) noexcept;

  // Installs or replaces the WFI wakeup callback fired outside all file locks.
  void SetIrqWakeCallback(std::function<void()> cb);

  // Dedicated posted-MSI write sink (`Aplic` & `PciHostBridge`): accepts ONLY
  // writes targeting M-IMSIC or S-IMSIC apertures (`+0x00` LE / `+0x04` BE).
  void WriteMsi(uint64_t addr, uint32_t data);

  // Direct programmatic delivery helper (`1 <= eiid <= kNumIds`).
  void DeliverInterrupt(uint32_t hart_id, bool is_machine, uint32_t eiid);

  // Lock-free per-hart external interrupt pending lines (`MEIP` / `SEIP`).
  bool MeipPending(uint32_t hart_id) const noexcept;
  bool SeipPending(uint32_t hart_id) const noexcept;

  // Resets all M/S interrupt files to power-on state (`eidelivery=0`, cleared `eip`/`eie`).
  void Reset();

 private:
  struct InterruptFile {
    mutable std::mutex mu;
    uint32_t eidelivery = 0U;
    uint32_t eithreshold = 0U;
    std::array<uint64_t, kNumWords> eip{};
    std::array<uint64_t, kNumWords> eie{};
    std::atomic<bool> irq_pending{false};

    uint32_t ComputeTopEiidLocked() const noexcept;
    bool RefreshPendingLocked() noexcept;
  };

  class FileMmioView final : public Device {
   public:
    FileMmioView(Imsic& parent, bool is_machine) noexcept
        : parent_(parent), is_machine_(is_machine) {}
    uint64_t Read(uint64_t offset, uint8_t size) override;
    uint64_t Peek(uint64_t offset, uint8_t size) override;
    void Write(uint64_t offset, uint8_t size, uint64_t value) override;
    void Reset() override {}

   private:
    Imsic& parent_;
    bool is_machine_ = false;
  };

  class HartTarget final : public ImsicCsrTarget {
   public:
    void Bind(Imsic* parent, uint32_t hart_id) noexcept {
      parent_ = parent;
      hart_id_ = hart_id;
    }

    bool IsValidSelector(uint32_t isel) const noexcept override;
    uint64_t ReadIndirect(bool is_machine, uint32_t isel) const override;
    void WriteIndirect(bool is_machine, uint32_t isel, uint64_t val) override;
    uint64_t ReadTopei(bool is_machine) const override;
    uint64_t ClaimTopei(bool is_machine) override;
    bool MeipPending() const noexcept override;
    bool SeipPending() const noexcept override;

   private:
    Imsic* parent_ = nullptr;
    uint32_t hart_id_ = 0U;
  };

  InterruptFile& FileFor(uint32_t hart_id, bool is_machine) noexcept {
    return is_machine ? m_files_[hart_id] : s_files_[hart_id];
  }
  const InterruptFile& FileFor(uint32_t hart_id, bool is_machine) const noexcept {
    return is_machine ? m_files_[hart_id] : s_files_[hart_id];
  }

  void HandleMmioWrite(bool is_machine, uint64_t offset, uint8_t size, uint64_t value);
  void NotifyWake();

  uint32_t num_harts_ = 1U;
  uint64_t m_base_addr_ = kMBaseAddr;
  uint64_t s_base_addr_ = kSBaseAddr;
  mutable std::mutex wake_mu_;
  std::function<void()> on_irq_wake_;

  std::array<InterruptFile, kMaxHarts> m_files_{};
  std::array<InterruptFile, kMaxHarts> s_files_{};
  std::array<HartTarget, kMaxHarts> hart_targets_{};

  FileMmioView m_mmio_view_;
  FileMmioView s_mmio_view_;
};

}  // namespace prism
