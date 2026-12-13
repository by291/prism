#pragma once

// =============================================================================
// hw/sifive/sifive_pdma.hpp — SiFive FU540-C000 4-Channel Platform DMA Engine
// =============================================================================
//
// Models the SiFive FU540-C000 Platform DMA controller (`0x0300_0000`, 1 MiB,
// 4 independent channels spaced at `0x1000` stride, PLIC IRQs `23..30`),
// matching FU540-C000 Manual §12 and QEMU `hw/dma/sifive_pdma.c`:
//   - Per-channel PLIC IRQs:
//       * `irq_base + 2 * ch + 0`: Transfer `DONE` interrupt
//       * `irq_base + 2 * ch + 1`: Transfer `ERR` interrupt
//   - Per-channel register map (`ch * 0x1000`):
//       * `0x000` `CONTROL`     (CLAIM, RUN, DONE_IE, ERR_IE, DONE, ERR)
//       * `0x004` `NEXT_CONFIG` (REPEAT, ORDER, WSIZE, RSIZE)
//       * `0x008` `NEXT_BYTES`  (64-bit byte count)
//       * `0x010` `NEXT_DEST`   (64-bit destination physical address)
//       * `0x018` `NEXT_SRC`    (64-bit source physical address)
//       * `0x104` `EXEC_CONFIG` (RO snapshot of active/last transfer)
//       * `0x108` `EXEC_BYTES`  (RO remaining bytes)
//       * `0x110` `EXEC_DEST`   (RO current destination address)
//       * `0x118` `EXEC_SRC`    (RO current source address)
//
// DMA EXECUTION & SMP COHERENCY:
//   Writing `CONTROL` with `RUN=1` while `CLAIM=1` executes the transfer
//   synchronously through `AddressSpace::ReadPhys`/`WritePhys`, broadcasting
//   `on_dma_code_page_write_` for every 4 KiB DRAM page touched so SMP JIT
//   translation caches invalidate cleanly.
// =============================================================================

#include <array>
#include <cstdint>
#include <functional>
#include <mutex>

#include "core/mmio_device.hpp"
#include "core/mmu/address_space.hpp"
#include "hw/intc/irq_controller.hpp"

namespace prism {

// SiFive FU540 4-channel memory-to-memory Platform DMA engine (`0x0300_0000`).
class SifivePdma final : public Device {
 public:
  using DmaCodePageWriteCallback = std::function<void(uint64_t paddr)>;

  static constexpr uint64_t kSize = 0x0010'0000ULL;
  static constexpr uint32_t kNumChannels = 4U;
  static constexpr uint64_t kChannelStride = 0x1000ULL;

  // Hard transfer cap (64 MiB) guarding against corrupt guest byte counts.
  static constexpr uint64_t kMaxTransferBytes = 64ULL * 1024ULL * 1024ULL;

  // Per-channel register offsets (FU540-C000 Manual §12.4).
  static constexpr uint64_t kRegControl = 0x000ULL;
  static constexpr uint64_t kRegNextConfig = 0x004ULL;
  static constexpr uint64_t kRegNextBytes = 0x008ULL;
  static constexpr uint64_t kRegNextBytesHi = 0x00CULL;
  static constexpr uint64_t kRegNextDest = 0x010ULL;
  static constexpr uint64_t kRegNextDestHi = 0x014ULL;
  static constexpr uint64_t kRegNextSrc = 0x018ULL;
  static constexpr uint64_t kRegNextSrcHi = 0x01CULL;
  static constexpr uint64_t kRegExecConfig = 0x104ULL;
  static constexpr uint64_t kRegExecBytes = 0x108ULL;
  static constexpr uint64_t kRegExecBytesHi = 0x10CULL;
  static constexpr uint64_t kRegExecDest = 0x110ULL;
  static constexpr uint64_t kRegExecDestHi = 0x114ULL;
  static constexpr uint64_t kRegExecSrc = 0x118ULL;
  static constexpr uint64_t kRegExecSrcHi = 0x11CULL;

  // `CONTROL` register bit masks.
  static constexpr uint32_t kCtrlClaim = 1U << 0U;
  static constexpr uint32_t kCtrlRun = 1U << 1U;
  static constexpr uint32_t kCtrlDoneIe = 1U << 14U;
  static constexpr uint32_t kCtrlErrIe = 1U << 15U;
  static constexpr uint32_t kCtrlDone = 1U << 30U;
  static constexpr uint32_t kCtrlErr = 1U << 31U;

  // `NEXT_CONFIG` bit masks.
  static constexpr uint32_t kCfgRepeat = 1U << 2U;
  static constexpr uint32_t kCfgOrder = 1U << 3U;
  static constexpr uint32_t kCfgWsizeShift = 24U;
  static constexpr uint32_t kCfgRsizeShift = 28U;

  SifivePdma(AddressSpace& bus, PlatformIrqController& irq_ctrl, uint32_t irq_base,
             DmaCodePageWriteCallback on_dma_code_page_write = {});

  uint64_t Read(uint64_t offset, uint8_t size) override;
  uint64_t Peek(uint64_t offset, uint8_t size) override;
  void Write(uint64_t offset, uint8_t size, uint64_t value) override;
  void Reset() override;

 private:
  struct Channel {
    uint32_t control = 0U;
    uint32_t next_config = 0U;
    uint64_t next_bytes = 0ULL;
    uint64_t next_dest = 0ULL;
    uint64_t next_src = 0ULL;
    uint32_t exec_config = 0U;
    uint64_t exec_bytes = 0ULL;
    uint64_t exec_dest = 0ULL;
    uint64_t exec_src = 0ULL;
    bool done_irq_asserted = false;
    bool err_irq_asserted = false;
  };

  void ExecuteChannelLocked(uint32_t ch_idx);
  void SyncChannelIrqsLocked(uint32_t ch_idx);

  AddressSpace& bus_;
  PlatformIrqController& irq_ctrl_;
  uint32_t irq_base_ = 0U;
  DmaCodePageWriteCallback on_dma_code_page_write_;

  mutable std::mutex mu_;
  std::array<Channel, kNumChannels> channels_{};
};

}  // namespace prism
