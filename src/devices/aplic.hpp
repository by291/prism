#pragma once

// =============================================================================
// devices/aplic.hpp — RISC-V AIA Advanced Platform-Level Interrupt Controller
// =============================================================================
//
// Models one RISC-V AIA v1.0 APLIC domain (`32 KiB`, 32-bit little-endian MMIO)
// supporting both Direct Delivery mode (`DM = 0`, `--aia aplic`) and MSI
// Delivery mode (`DM = 1`, `--aia aplic-imsic`), plus root-to-child domain
// delegation (`M-APLIC` at `0x0C00_0000` -> `S-APLIC` at `0x0D00_0000`):
//   - `0x0000` `domaincfg` (`0x80` top byte, `IE` bit 8, `DM` bit 2, `BE=0`).
//   - `0x0004..0x0180` `sourcecfg[1..96]` (`D` bit 10 delegation on root, or
//     `SM` in `{INACTIVE=0, DETACHED=1, EDGE1=4, EDGE0=5, LEVEL1=6, LEVEL0=7}`).
//   - `0x1BC0..0x1BCC` `mmsiaddrcfg/h` & `smsiaddrcfg/h` (root domain only;
//     full AIA §4.5.4/§4.9.1 `Base PPN`, `LHXW`, `HHXW`, `LHXS`, `HHXS`, and
//     lock bit `L` bit 31).
//   - `0x1C00..0x2004` `setip*`, `in_clrip*`, `setie*`, `clrie*`,
//     `setipnum_le`, `setipnum_be`.
//   - `0x3000` `genmsi` (MSI mode immediate delivery, `busy=0`),
//     `0x3004..0x3180` `target[1..96]`.
//   - `0x4000 + 0x20 * h` per-hart IDC (`idelivery`, `iforce`, `ithreshold`,
//     `topi`, `claimi`) active in Direct Delivery mode (`DM = 0`).
//
// CONCURRENCY & LOCK ORDERING (verified acyclic for TSan):
//   - Strict one-way parent->child hierarchy: `M-Aplic::mu_ -> S-Aplic::mu_`.
//   - Child `S-APLIC` reads parent `M-APLIC`'s effective S-MSI address config
//     from a single tear-free `std::atomic<uint64_t>` (`release`/`acquire`),
//     never acquiring `M-Aplic::mu_` from `S-Aplic`.
//   - `msi_write_sink_` (`Imsic::WriteMsi`) and `on_irq_wake_` are ALWAYS
//     invoked strictly OUTSIDE both `M-Aplic::mu_` and `S-Aplic::mu_`.
// =============================================================================

#include <array>
#include <atomic>
#include <cstdint>
#include <functional>
#include <mutex>
#include <utility>
#include <vector>

#include "core/mmio_device.hpp"
#include "core/platform_config.hpp"

namespace prism {

// Single RISC-V AIA APLIC interrupt domain (root M-mode or child S-mode).
class Aplic final : public Device {
 public:
  static constexpr uint64_t kSize = 0x8000ULL;
  static constexpr uint32_t kMaxSources = 128U;  // Supports up to 127 sources (default 96).
  static constexpr uint32_t kDefaultNumSources = 96U;
  static constexpr uint32_t kNumWords = kMaxSources / 32U;
  static constexpr uint32_t kMaxHarts = prism::kMaxHarts;
  static constexpr uint64_t kDefaultImsicMBase = 0x2400'0000ULL;
  static constexpr uint64_t kDefaultImsicSBase = 0x2800'0000ULL;

  // Register offsets (RISC-V AIA Spec §4.5).
  static constexpr uint64_t kRegDomainCfg = 0x0000ULL;
  static constexpr uint64_t kRegSourceCfgBase = 0x0004ULL;
  static constexpr uint64_t kRegMMsiAddrCfg = 0x1BC0ULL;
  static constexpr uint64_t kRegMMsiAddrCfgH = 0x1BC4ULL;
  static constexpr uint64_t kRegSMsiAddrCfg = 0x1BC8ULL;
  static constexpr uint64_t kRegSMsiAddrCfgH = 0x1BCCULL;
  static constexpr uint64_t kRegSetIpBase = 0x1C00ULL;
  static constexpr uint64_t kRegSetIpNum = 0x1CDCULL;
  static constexpr uint64_t kRegInClrIpBase = 0x1D00ULL;
  static constexpr uint64_t kRegClrIpNum = 0x1DDCULL;
  static constexpr uint64_t kRegSetIeBase = 0x1E00ULL;
  static constexpr uint64_t kRegSetIeNum = 0x1EDCULL;
  static constexpr uint64_t kRegClrIeBase = 0x1F00ULL;
  static constexpr uint64_t kRegClrIeNum = 0x1FDCULL;
  static constexpr uint64_t kRegSetIpNumLe = 0x2000ULL;
  static constexpr uint64_t kRegSetIpNumBe = 0x2004ULL;
  static constexpr uint64_t kRegGenMsi = 0x3000ULL;
  static constexpr uint64_t kRegTargetBase = 0x3004ULL;
  static constexpr uint64_t kRegIdcBase = 0x4000ULL;
  static constexpr uint64_t kIdcStride = 0x20ULL;

  // Per-IDC register offsets (`kRegIdcBase + h * kIdcStride + ...`).
  static constexpr uint64_t kIdcDelivery = 0x00ULL;
  static constexpr uint64_t kIdcForce = 0x04ULL;
  static constexpr uint64_t kIdcThreshold = 0x08ULL;
  static constexpr uint64_t kIdcTopi = 0x18ULL;
  static constexpr uint64_t kIdcClaimi = 0x1CULL;

  // `domaincfg` bitmasks.
  static constexpr uint32_t kDomainCfgRoTop = 0x8000'0000U;
  static constexpr uint32_t kDomainCfgIe = 1U << 8;
  static constexpr uint32_t kDomainCfgDm = 1U << 2;

  // `sourcecfg` delegation flag and source modes (`SM`).
  static constexpr uint32_t kSourceCfgDelegate = 1U << 10;
  static constexpr uint32_t kSmInactive = 0U;
  static constexpr uint32_t kSmDetached = 1U;
  static constexpr uint32_t kSmEdge1 = 4U;
  static constexpr uint32_t kSmEdge0 = 5U;
  static constexpr uint32_t kSmLevel1 = 6U;
  static constexpr uint32_t kSmLevel0 = 7U;

  // Decoded MSI address configuration parameters (AIA Spec §4.5.4 & §4.9.1).
  struct MsiAddrCfg {
    uint64_t base_ppn = 0ULL;  // 44-bit base PPN (`bits[43:0]`).
    uint8_t lhxw = 0U;         // 4-bit low hart index width.
    uint8_t hhxw = 0U;         // 3-bit high hart index width.
    uint8_t lhxs = 0U;         // 3-bit low hart index shift.
    uint8_t hhxs = 0U;         // 5-bit high hart index shift (`+ 12`).
  };

  struct PendingMsi {
    uint64_t addr = 0ULL;
    uint32_t data = 0U;
  };

  Aplic(bool is_root, bool msi_supported, uint32_t num_harts,
        uint32_t num_sources = kDefaultNumSources,
        uint64_t default_imsic_m_base = kDefaultImsicMBase,
        uint64_t default_imsic_s_base = kDefaultImsicSBase);

  Aplic(const Aplic&) = delete;
  Aplic& operator=(const Aplic&) = delete;

  // Links root (`M-APLIC`) and child (`S-APLIC`) domains once during board setup.
  void SetChildDomain(Aplic* child) noexcept { child_ = child; }
  void SetParentDomain(const Aplic* parent) noexcept { parent_ = parent; }

  // Installs the posted-MSI write sink (`Imsic::WriteMsi`) and WFI wake callback.
  void SetMsiWriteSink(std::function<void(uint64_t addr, uint32_t data)> sink);
  void SetIrqWakeCallback(std::function<void()> cb);

  // Updates wired external interrupt line `irq` (`1..num_sources_`).
  void SetIrq(uint32_t irq, bool level);

  // Lock-free Direct-mode (`DM == 0`) per-hart external interrupt pending flag.
  bool HartPending(uint32_t hart_id) const noexcept;

  // Lock-free snapshot of the root domain's effective S-mode MSI address config
  // (read by child `S-APLIC` without acquiring `M-APLIC::mu_`).
  MsiAddrCfg EffectiveSMsiConfig() const noexcept;

  uint32_t NumHarts() const noexcept { return num_harts_; }
  uint32_t NumSources() const noexcept { return num_sources_; }

  uint64_t Read(uint64_t offset, uint8_t size) override;
  uint64_t Peek(uint64_t offset, uint8_t size) override;
  void Write(uint64_t offset, uint8_t size, uint64_t value) override;
  void Reset() override;

 private:
  struct IdcState {
    uint32_t idelivery = 0U;
    uint32_t iforce = 0U;
    uint32_t ithreshold = 0U;
  };

  // Called strictly under `parent.mu_` during delegation/routing.
  void SetDelegationFromParentLocked(uint32_t irq, bool delegated, bool current_raw_level,
                                     std::vector<PendingMsi>& out_msis, bool& out_wake);
  void SetIrqFromParentLocked(uint32_t irq, bool level, std::vector<PendingMsi>& out_msis,
                              bool& out_wake);

  uint64_t ReadImpl(uint64_t offset, uint8_t size, bool side_effects);
  bool SourceActiveInDomainLocked(uint32_t irq) const noexcept;
  bool IsLevelModeLocked(uint32_t irq) const noexcept;
  bool RectifiedInputLocked(uint32_t irq) const noexcept;
  void ApplyRawInputLocked(uint32_t irq, bool level, std::vector<PendingMsi>& out_msis,
                           bool& out_wake);
  void SetPendingLocked(uint32_t irq, bool allow_level_in_msi, std::vector<PendingMsi>& out_msis,
                        bool& out_wake);
  void ClearPendingLocked(uint32_t irq, bool& out_wake);
  void CollectDeliverableMsisLocked(std::vector<PendingMsi>& out_msis);
  void QueueSourceMsiLocked(uint32_t irq, std::vector<PendingMsi>& out_msis);
  uint32_t ComputeIdcTopiLocked(uint32_t hart_id) const noexcept;
  bool RefreshDirectOutputsLocked() noexcept;
  void PublishSMsiConfigLocked() noexcept;
  MsiAddrCfg ActiveMsiConfigLocked() const noexcept;
  void DispatchOutsideLocks(const std::vector<PendingMsi>& msis, bool wake);

  bool is_root_ = true;
  bool msi_supported_ = false;
  uint32_t num_harts_ = 1U;
  uint32_t num_sources_ = kDefaultNumSources;
  uint64_t default_imsic_m_base_ = kDefaultImsicMBase;
  uint64_t default_imsic_s_base_ = kDefaultImsicSBase;

  Aplic* child_ = nullptr;
  const Aplic* parent_ = nullptr;

  mutable std::mutex mu_;
  std::function<void(uint64_t addr, uint32_t data)> msi_write_sink_;
  std::function<void()> on_irq_wake_;

  // Domain control state.
  bool ie_ = false;
  bool dm_ = false;

  // Root-only MSI address configuration registers (AIA §4.5.4).
  bool msi_cfg_locked_ = false;
  MsiAddrCfg m_msi_cfg_{};
  MsiAddrCfg s_msi_cfg_{};
  std::atomic<uint64_t> packed_s_msi_cfg_{0ULL};
  uint32_t genmsi_last_ = 0U;

  // Per-source configuration and interrupt state (index `0` unused).
  std::array<uint8_t, kMaxSources> source_mode_{};
  std::array<bool, kMaxSources> delegated_to_child_{};
  std::array<bool, kMaxSources> delegated_from_parent_{};
  std::array<bool, kMaxSources> raw_input_{};
  std::array<bool, kMaxSources> pending_{};
  std::array<bool, kMaxSources> enabled_{};
  std::array<uint32_t, kMaxSources> target_raw_{};

  // Per-hart Direct-mode IDC state and lock-free output pending lines.
  std::array<IdcState, kMaxHarts> idc_{};
  std::array<std::atomic<bool>, kMaxHarts> hart_pending_{};
};

}  // namespace prism
