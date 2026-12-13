#pragma once

// =============================================================================
// hw/sifive/cadence_gem.hpp — Cadence GEM Gigabit Ethernet & SiFive GEMGXL Block
// =============================================================================
//
// Models the SiFive FU540-C000 Cadence GEM Gigabit Ethernet MAC (`0x1009_0000`,
// 8 KiB, PLIC IRQ 53) and companion GEMGXL TX clock management register block
// (`0x100A_0000`, 4 KiB), compatible with QEMU `hw/net/cadence_gem.c`,
// `hw/net/sifive_u_gem_gxl.c`, and upstream Linux
// `drivers/net/ethernet/cadence/macb_main.c` (`sifive,fu540-c000-gem`):
//   - Single-queue (Queue 0) DMA supporting both 32-bit (8-byte) and 64-bit
//     (16-byte extended, `DESIGNCFG6.DAW64=1` / `DMACFG.ADDR64=1`) descriptor
//     rings (`RBQP`/`RBQPH`, `TBQP`/`TBQPH`).
//   - Built-in IEEE 802.3 Clause-22 MDIO Gigabit Generic PHY at address 0
//     (`ethernet-phy@0`), reporting 1000BASE-T Full Duplex link up.
//   - Full RX framing (`NWCFG.RXOFFS` alignment offset, `NWCFG.FCS_REMOVE` or
//     IEEE 802.3 CRC-32 FCS append, L2 broadcast / unicast SA1..SA4 / multicast
//     hash filtering, `RSR.BNA` on ring exhaustion).
//   - Plugs directly into the existing Layer 2 `NetBackend` / Layer 3
//     `UserNetBackend` (`libslirp`) stack without introducing any Layer 2 ->
//     Layer 3 dependency.
//
// CONCURRENCY & LOCK ORDERING:
//   - `CadenceGem::mu_` -> `UserNetBackend::tx_mu_` -> `IoEventLoop::task_mu_`
//     (TX path, matching `VirtioNet`).
//   - `CadenceGem::mu_` -> `PlatformIrqController::mu_` (TX/RX IRQ updates).
//   - `Reset()` resets GEM/PHY hardware registers only and NEVER calls
//     `net_backend_->Reset()` (owned by `Machine` while `IoEventLoop` is stopped).
// =============================================================================

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <mutex>
#include <span>

#include "core/mmio_device.hpp"
#include "core/mmu/address_space.hpp"
#include "host/net/net_backend.hpp"
#include "hw/intc/irq_controller.hpp"

namespace prism {

// SiFive FU540 GEMGXL TX clock management block (`0x100A_0000`, 4 KiB).
class SifiveGemGxl final : public Device {
 public:
  static constexpr uint64_t kSize = 0x1000ULL;
  static constexpr uint64_t kRegTxClkSel = 0x00ULL;

  SifiveGemGxl() = default;

  uint64_t Read(uint64_t offset, uint8_t size) override;
  uint64_t Peek(uint64_t offset, uint8_t size) override;
  void Write(uint64_t offset, uint8_t size, uint64_t value) override;
  void Reset() override;

 private:
  mutable std::mutex mu_;
  uint32_t tx_clk_sel_ = 0U;
};

// Cadence GEM Gigabit Ethernet MAC + DMA + Clause-22 MDIO PHY (`0x1009_0000`).
class CadenceGem final : public Device {
 public:
  using DmaCodePageWriteCallback = std::function<void(uint64_t paddr)>;

  static constexpr uint64_t kSize = 0x2000ULL;
  static constexpr size_t kMinEthFrameSize = 14U;
  static constexpr size_t kMinPaddedFrameSize = 60U;
  static constexpr size_t kMaxEthFrameSize = 2048U;
  static constexpr size_t kMaxTxBurstDescs = 256U;
  static constexpr uint8_t kPhyAddr = 0U;

  static constexpr std::array<uint8_t, 6> kDefaultMac = {0x52U, 0x54U, 0x00U, 0x12U, 0x34U, 0x56U};

  // Core Cadence GEM 32-bit register offsets (matching Linux `macb.h`).
  static constexpr uint64_t kRegNwCtrl = 0x000ULL;
  static constexpr uint64_t kRegNwCfg = 0x004ULL;
  static constexpr uint64_t kRegNwSr = 0x008ULL;
  static constexpr uint64_t kRegDmaCfg = 0x010ULL;
  static constexpr uint64_t kRegTsr = 0x014ULL;
  static constexpr uint64_t kRegRbqp = 0x018ULL;
  static constexpr uint64_t kRegTbqp = 0x01CULL;
  static constexpr uint64_t kRegRsr = 0x020ULL;
  static constexpr uint64_t kRegIsr = 0x024ULL;
  static constexpr uint64_t kRegIer = 0x028ULL;
  static constexpr uint64_t kRegIdr = 0x02CULL;
  static constexpr uint64_t kRegImr = 0x030ULL;
  static constexpr uint64_t kRegPhyMaint = 0x034ULL;
  static constexpr uint64_t kRegHashBot = 0x080ULL;
  static constexpr uint64_t kRegHashTop = 0x084ULL;
  static constexpr uint64_t kRegSa1B = 0x088ULL;
  static constexpr uint64_t kRegSa1T = 0x08CULL;
  static constexpr uint64_t kRegSa4T = 0x0A4ULL;
  static constexpr uint64_t kRegMid = 0x0FCULL;
  static constexpr uint64_t kRegStatStart = 0x100ULL;
  static constexpr uint64_t kRegStatEnd = 0x1B0ULL;
  static constexpr uint64_t kRegDesignCfg1 = 0x280ULL;
  static constexpr uint64_t kRegDesignCfg2 = 0x284ULL;
  static constexpr uint64_t kRegDesignCfg6 = 0x294ULL;
  static constexpr uint64_t kRegTbqph = 0x4C8ULL;
  static constexpr uint64_t kRegRbqph = 0x4D4ULL;

  // `NWCTRL` bits.
  static constexpr uint32_t kNwCtrlRxEn = 1U << 2U;
  static constexpr uint32_t kNwCtrlTxEn = 1U << 3U;
  static constexpr uint32_t kNwCtrlManPortEn = 1U << 4U;
  static constexpr uint32_t kNwCtrlClrStat = 1U << 5U;
  static constexpr uint32_t kNwCtrlStartTx = 1U << 9U;
  static constexpr uint32_t kNwCtrlHaltTx = 1U << 10U;

  // `NWCFG` bits.
  static constexpr uint32_t kNwCfgCopyAll = 1U << 4U;
  static constexpr uint32_t kNwCfgNoBcast = 1U << 5U;
  static constexpr uint32_t kNwCfgUniHash = 1U << 6U;
  static constexpr uint32_t kNwCfgMultiHash = 1U << 7U;
  static constexpr uint32_t kNwCfgRxOffsShift = 14U;
  static constexpr uint32_t kNwCfgRxOffsMask = 0x3U << kNwCfgRxOffsShift;
  static constexpr uint32_t kNwCfgFcsRemove = 1U << 17U;

  // `NWSR` bits.
  static constexpr uint32_t kNwSrMdioIdle = 1U << 2U;

  // `DMACFG` bits.
  static constexpr uint32_t kDmaCfgRxBufSzShift = 16U;
  static constexpr uint32_t kDmaCfgAddr64 = 1U << 30U;

  // `TSR` / `RSR` status bits.
  static constexpr uint32_t kTsrUsed = 1U << 0U;
  static constexpr uint32_t kTsrTxComp = 1U << 5U;
  static constexpr uint32_t kRsrBna = 1U << 0U;
  static constexpr uint32_t kRsrRec = 1U << 1U;

  // `ISR` / `IER` / `IDR` / `IMR` interrupt bits.
  static constexpr uint32_t kIrqMgmt = 1U << 0U;
  static constexpr uint32_t kIrqRxComp = 1U << 1U;
  static constexpr uint32_t kIrqRxUsed = 1U << 2U;
  static constexpr uint32_t kIrqTxUsed = 1U << 3U;
  static constexpr uint32_t kIrqTxComp = 1U << 7U;

  // TX/RX DMA descriptor control/address bits.
  static constexpr uint32_t kTxDescLenMask = 0x3FFFU;
  static constexpr uint32_t kTxDescLast = 1U << 15U;
  static constexpr uint32_t kTxDescWrap = 1U << 30U;
  static constexpr uint32_t kTxDescUsed = 1U << 31U;

  static constexpr uint32_t kRxDescUsed = 1U << 0U;
  static constexpr uint32_t kRxDescWrap = 1U << 1U;
  static constexpr uint32_t kRxDescLenMask = 0x1FFFU;
  static constexpr uint32_t kRxDescSof = 1U << 14U;
  static constexpr uint32_t kRxDescEof = 1U << 15U;
  static constexpr uint32_t kRxDescSarMatch = 1U << 27U;
  static constexpr uint32_t kRxDescBcast = 1U << 31U;

  // Hardware identity & capability constants (matching QEMU `cadence_gem.c` + FU540).
  static constexpr uint32_t kModuleId = 0x0002'0118U;
  static constexpr uint32_t kDesignCfg1 = 0x0404'0000U;  // IRQCOR=0 (W1C ISR), 64-bit DBW.
  static constexpr uint32_t kDesignCfg2 = 0x0000'0111U;  // Software checksums (TX/RX_PKT_BUFF=0).
  static constexpr uint32_t kDesignCfg6 = 0x0080'0000U;  // DAW64=1, single Queue 0.

  CadenceGem(AddressSpace& bus, PlatformIrqController& irq_ctrl, uint32_t irq_id,
             NetBackend* net_backend = nullptr,
             DmaCodePageWriteCallback on_dma_code_page_write = {},
             std::array<uint8_t, 6> mac = kDefaultMac);

  // Delivers one inbound raw L2 Ethernet frame (no FCS) from `NetBackend` into
  // the guest RX descriptor ring. Thread-safe (invoked on `IoEventLoop` thread).
  void ReceiveFrame(std::span<const uint8_t> frame);

  const std::array<uint8_t, 6>& Mac() const noexcept { return initial_mac_; }

  uint64_t Read(uint64_t offset, uint8_t size) override;
  uint64_t Peek(uint64_t offset, uint8_t size) override;
  void Write(uint64_t offset, uint8_t size, uint64_t value) override;
  void Reset() override;

 private:
  void InitResetStateLocked();
  void InitPhyLocked();
  void UpdateIrqLocked();
  bool IsAddr64Locked() const noexcept { return (dmacfg_ & kDmaCfgAddr64) != 0U; }
  uint64_t RxRingBaseLocked() const noexcept;
  uint64_t TxRingBaseLocked() const noexcept;
  void HandlePhyMaintLocked(uint32_t val);
  void ProcessTxRingLocked();
  bool AcceptRxAddressLocked(std::span<const uint8_t> frame, bool& is_bcast,
                             bool& is_sar_match) const noexcept;
  bool ReadDmaBytesLocked(uint64_t paddr, uint8_t* dst, size_t len);
  bool WriteDmaBytesLocked(uint64_t paddr, const uint8_t* src, size_t len);

  AddressSpace& bus_;
  PlatformIrqController& irq_ctrl_;
  uint32_t irq_id_ = 0U;
  NetBackend* net_backend_ = nullptr;
  DmaCodePageWriteCallback on_dma_code_page_write_;
  std::array<uint8_t, 6> initial_mac_ = kDefaultMac;

  mutable std::mutex mu_;
  uint32_t nwctrl_ = 0U;
  uint32_t nwcfg_ = 0x0008'0000U;
  uint32_t dmacfg_ = 0x0002'0784U;
  uint32_t tsr_ = 0U;
  uint32_t rsr_ = 0U;
  uint32_t rbqp_ = 0U;
  uint32_t rbqph_ = 0U;
  uint32_t tbqp_ = 0U;
  uint32_t tbqph_ = 0U;
  uint64_t rx_desc_addr_ = 0ULL;
  uint64_t tx_desc_addr_ = 0ULL;
  uint32_t isr_ = 0U;
  uint32_t imr_ = 0xFFFF'FFFFU;
  uint32_t phy_maint_ = 0U;
  uint32_t hash_bot_ = 0U;
  uint32_t hash_top_ = 0U;
  std::array<uint32_t, 8> spec_addr_{};  // SA1B/T .. SA4B/T
  std::array<uint8_t, 4> spec_addr_valid_{};
  std::array<uint16_t, 32> phy_regs_{};
  bool irq_asserted_ = false;
};

}  // namespace prism
