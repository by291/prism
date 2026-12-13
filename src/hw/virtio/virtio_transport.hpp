#pragma once

// =============================================================================
// hw/virtio/virtio_transport.hpp — Shared VirtIO 1.2 Transport & Split Virtqueue
// =============================================================================
//
// Implements the transport-independent VirtIO 1.2 modern core shared across
// both VirtIO-MMIO v2 (`VirtioMmioDevice`, §4.2) and VirtIO-PCI Modern
// (`VirtioPciDevice`, §4.1), hosting any `VirtioDeviceBackend` (`blk`, `rng`,
// `console`, `net`, `fs`):
//   - Multi-queue split virtqueues (`0..N-1`) with configurable per-queue
//     `max_size`, acquire/release atomic ring indices (with unaligned
//     fallback), and `VIRTQ_DESC_F_INDIRECT` descriptor table expansion.
//   - Overflow-safe bounded `VirtqChain` scatter/gather helpers.
//   - Guest DRAM DMA read/write helpers with automatic 4 KiB SMC code-page
//     notification so JIT translation blocks stay coherent across DMA writes.
//   - Thread-safe asynchronous completion hook (`WithLockedAccess`) allowing
//     host I/O callbacks and `AsyncIoPool` workers to pop buffers, push used
//     entries, or raise config-change interrupts under the transport mutex.
//   - Deadlock-free two-phase reset/drain gate (`ResetAndDrain`) per VirtIO
//     1.2 §4.2.2.1 / §4.1.4.3 so concurrent async I/O completes or aborts
//     cleanly before guests can re-initialize queues.
//   - Transport-agnostic IRQ signaling via `std::function<void(bool)>` so MMIO
//     wires directly to `Plic::SetIrq` while PCI wires into `PciHostBridge`
//     shared INTx aggregation.
//
// CONCURRENCY & LOCK HIERARCHY:
// 1. `VirtioTransport::mu_` serializes all register accesses, `Reset()`, and
//    async `WithLockedAccess()` operations.
// 2. Strict lock ordering: `VirtioTransport::mu_` -> leaf locks
//    (`PciHostBridge::irq_mu_` -> `Plic::mu_`, `HartContext::smc_mu`,
//    `VirtioAsyncDispatcher::mu_`, `VirtioBlkBackend::flush_mu_`,
//    `UserNetBackend::tx_mu_` -> `IoEventLoop::task_mu_`). Never reversed, and
//    backends must never execute blocking host syscalls while holding `mu_`.
// =============================================================================

#include <algorithm>
#include <array>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <vector>

#include "core/mmu/address_space.hpp"

namespace prism {

class VirtioTransport;
class VirtioTransportAccess;

// Per-virtqueue static capabilities declared by a `VirtioDeviceBackend`.
struct VirtqueueConfig {
  uint32_t max_size = 256U;  // Maximum ring size advertised to the guest driver.
};

// VirtIO 1.2 §2.10 / §4.1.4.7 shared memory region descriptor (e.g., VirtIO-fs
// DAX cache window `VIRTIO_FS_SHMCAP_ID_CACHE = 0`).
struct VirtioShmRegion {
  uint8_t id = 0U;       // Device-specific shared memory region ID.
  uint64_t size = 0ULL;  // Power-of-two byte length (`>= 4096`).
};

// Packed 16-byte split virtqueue descriptor (VirtIO 1.2 §2.7.5).
struct VirtqDesc {
  static constexpr uint16_t kFlagNext = 1U;
  static constexpr uint16_t kFlagWrite = 2U;
  static constexpr uint16_t kFlagIndirect = 4U;

  uint64_t addr = 0ULL;
  uint32_t len = 0U;
  uint16_t flags = 0U;
  uint16_t next = 0U;
};

// Result of partitioning a VirtIO descriptor chain into a device-readable
// prefix `descs[0..write_start-1]` and device-writable suffix
// `descs[write_start..size-1]` per VirtIO 1.2 §2.7.5.
struct VirtqDescriptorPartition {
  size_t write_start = 0U;
  size_t total_readable = 0U;
  size_t total_writable = 0U;
};

// Flattened descriptor chain popped from a virtqueue's available ring.
// Any `VIRTQ_DESC_F_INDIRECT` table referenced by the head chain has already
// been validated and expanded into `descs`.
struct VirtqChain {
  uint16_t head_idx = 0U;
  std::vector<VirtqDesc> descs;

  // Partitions `descs` into readable prefix `[0, write_start)` and writable
  // suffix `[write_start, size)`. Enforces VirtIO 1.2 §2.7.5 ordering (no
  // readable descriptor after a writable one), rejects readable byte sums
  // exceeding `max_readable_bytes` using overflow-safe arithmetic, and
  // saturates `out.total_writable` at `max_writable_bytes` to guard against
  // host OOM on huge or wrapping guest writable descriptors.
  bool Partition(size_t max_readable_bytes, size_t max_writable_bytes,
                 VirtqDescriptorPartition& out) const noexcept;

  // Computes the overflow-safe byte sum of `descs[start_idx..end_idx)`,
  // verifying `start_idx <= end_idx <= descs.size()`, every descriptor's
  // direction flag matching `expect_writable`, and total `<= max_bytes`.
  bool SumBytes(size_t start_idx, size_t end_idx, bool expect_writable, size_t max_bytes,
                size_t& out_total) const noexcept;

  // Overflow-safe saturating sum of writable descriptor lengths starting at
  // `start_idx` (saturating at `SIZE_MAX`).
  size_t TotalWritableBytes(size_t start_idx = 0U) const noexcept;

  // Gathers all non-empty readable descriptors in
  // `[start_idx, min(end_idx, descs.size()))` into `dst` via
  // `transport.DmaRead`, enforcing an overflow-safe `max_bytes` cap and
  // `uint64_t` address-range overflow guard. Clears `dst` and returns `false`
  // on cap violation or DMA error.
  bool GatherReadable(const VirtioTransportAccess& transport, std::vector<uint8_t>& dst,
                      size_t max_bytes, size_t start_idx = 0U,
                      size_t end_idx = std::numeric_limits<size_t>::max()) const;

  // Streams non-empty readable descriptors in 4 KiB stack chunks up to
  // `max_bytes` with zero heap allocation, invoking `sink(std::span<const uint8_t>)`
  // per chunk. Stops cleanly at `max_bytes` (`dma_ok == true`) or immediately on
  // address-offset overflow / DMA failure (`dma_ok == false`), returning exact
  // bytes delivered to `sink`.
  template <typename SinkFn>
  size_t StreamReadable(const VirtioTransportAccess& transport, size_t max_bytes, SinkFn&& sink,
                        bool& dma_ok) const;

  // Scatters `src` across non-empty writable descriptors in
  // `[start_idx, min(end_idx, descs.size()))` via `transport.DmaWrite` with
  // `uint64_t` address-offset overflow protection. Sets `out_written` to exact
  // bytes committed before completion, descriptor exhaustion, or DMA failure.
  bool ScatterWritable(VirtioTransportAccess& transport, std::span<const uint8_t> src,
                       size_t& out_written, size_t start_idx = 0U,
                       size_t end_idx = std::numeric_limits<size_t>::max()) const;

  // Scatters multiple contiguous `spans` sequentially across non-empty writable
  // descriptors in `[start_idx, min(end_idx, descs.size()))` without an
  // intermediate copy, guarding against `uint64_t` address-offset overflow and
  // reporting exact bytes committed in `out_written`.
  bool ScatterWritableSpans(VirtioTransportAccess& transport,
                            std::span<const std::span<const uint8_t>> spans, size_t& out_written,
                            size_t start_idx = 0U,
                            size_t end_idx = std::numeric_limits<size_t>::max()) const;

  // Scatters `src` across a standalone descriptor slice (shared by
  // `ScatterWritable` and async worker writebacks over pre-captured
  // `std::vector<VirtqDesc>`).
  static bool ScatterToDescs(VirtioTransportAccess& transport, std::span<const VirtqDesc> descs,
                             std::span<const uint8_t> src, size_t& out_written);
};

// Lock-scoped transport facade passed into `VirtioDeviceBackend::OnQueueNotify`
// and `VirtioTransport::WithLockedAccess`. Valid strictly while the transport's
// mutex is held by the caller.
class VirtioTransportAccess {
 public:
  explicit VirtioTransportAccess(VirtioTransport& transport) noexcept : transport_(transport) {}

  bool QueueReady(uint32_t queue_idx) const noexcept;
  uint32_t QueueSize(uint32_t queue_idx) const noexcept;
  uint64_t DriverFeatures() const noexcept;

  // Pops the next available descriptor chain from `queue_idx`, expanding any
  // indirect descriptor table. Returns `false` if the queue is not ready, has
  // no pending available entries, or the descriptor chain is malformed.
  bool PopAvail(uint32_t queue_idx, VirtqChain& out_chain);

  // Appends `{head_idx, bytes_written}` to `queue_idx`'s used ring and
  // publishes `used->idx` with release semantics plus SMC code-page checks.
  bool PushUsed(uint32_t queue_idx, uint16_t head_idx, uint32_t bytes_written);

  // Latches `kIrqUsedRing` and asserts the transport's IRQ callback.
  void RaiseUsedIrq();

  // Increments `ConfigGeneration`, latches `kIrqConfigChange`, and asserts the
  // transport's IRQ callback.
  void NotifyConfigChange();

  // Guest DRAM DMA helpers (writes automatically trigger SMC code-page hooks).
  bool DmaRead(uint64_t paddr, void* dst, size_t len) const;
  bool DmaWrite(uint64_t paddr, const void* src, size_t len);
  uint8_t* DramHostPtr(uint64_t paddr, size_t len) const;
  void NotifyCodePages(uint64_t paddr, size_t len) const;

 private:
  VirtioTransport& transport_;
};

template <typename SinkFn>
size_t VirtqChain::StreamReadable(const VirtioTransportAccess& transport, size_t max_bytes,
                                  SinkFn&& sink, bool& dma_ok) const {
  dma_ok = true;
  std::array<uint8_t, 4096U> buf{};
  size_t total_streamed = 0U;

  for (const VirtqDesc& desc : descs) {
    if ((desc.flags & VirtqDesc::kFlagWrite) != 0U || desc.len == 0U) {
      continue;
    }
    if (total_streamed >= max_bytes) {
      break;
    }

    uint32_t offset = 0U;
    while (offset < desc.len && total_streamed < max_bytes) {
      const size_t remaining_desc = static_cast<size_t>(desc.len - offset);
      const size_t remaining_cap = max_bytes - total_streamed;
      const size_t chunk_len = std::min<size_t>({buf.size(), remaining_desc, remaining_cap});
      constexpr uint64_t kMaxAddr = std::numeric_limits<uint64_t>::max();
      const uint64_t off_u64 = static_cast<uint64_t>(offset);

      if (desc.addr > kMaxAddr - off_u64 ||
          desc.addr + off_u64 > kMaxAddr - static_cast<uint64_t>(chunk_len - 1U) ||
          !transport.DmaRead(desc.addr + off_u64, buf.data(), chunk_len)) {
        dma_ok = false;
        return total_streamed;
      }

      sink(std::span<const uint8_t>(buf.data(), chunk_len));
      offset += static_cast<uint32_t>(chunk_len);
      total_streamed += chunk_len;
    }
  }

  return total_streamed;
}

// Device-specific VirtIO 1.2 backend hosted by a `VirtioTransport` (MMIO or PCI).
class VirtioDeviceBackend {
 public:
  virtual ~VirtioDeviceBackend() = default;

  // VirtIO 1.2 device ID (`0` indicates an unpopulated MMIO slot per §4.2.2).
  virtual uint32_t DeviceId() const noexcept = 0;

  // Device-specific 64-bit feature mask. The transport automatically ORs in
  // `VIRTIO_F_VERSION_1` (bit 32) and `VIRTIO_F_INDIRECT_DESC` (bit 28).
  virtual uint64_t DeviceFeatures() const noexcept = 0;

  // Static list of virtqueues exposed by this backend (`0..size()-1`).
  virtual std::span<const VirtqueueConfig> QueueConfigs() const noexcept = 0;

  // Reads `size` (`1`, `2`, `4`, or `8`) bytes from device config space at
  // byte `offset` relative to the device-specific config base.
  virtual uint64_t ReadConfig(uint64_t offset, uint8_t size) const = 0;

  // Writes `size` (`1`, `2`, `4`, or `8`) bytes to device config space at
  // byte `offset` relative to the device-specific config base.
  virtual void WriteConfig(uint64_t offset, uint8_t size, uint64_t value) {
    (void)offset;
    (void)size;
    (void)value;
  }

  // Called synchronously under `VirtioTransport::mu_` when the guest notifies
  // `queue_idx` on a ready queue.
  virtual void OnQueueNotify(uint32_t queue_idx, VirtioTransportAccess& transport) = 0;

  // Called under `VirtioTransport::mu_` on guest `Status = 0` or `Reset()`.
  // Backends must keep this non-blocking (e.g. bump a reset generation counter
  // and wake internal barriers); blocking waits belong in `DrainAsync()`.
  virtual void OnReset() {}

  // Called AFTER `VirtioTransport::mu_` is released during the second phase of
  // a reset (`Status = 0`, `Reset()`, or `~VirtioTransport()`). Async backends
  // block here until all in-flight worker tasks have exited.
  virtual void DrainAsync() {}

  // Optional VirtIO 1.2 §2.10 shared memory region exposed over PCI BAR4.
  // `ReadShm`/`PeekShm`/`WriteShm`/`ZeroShmBlock` are invoked WITHOUT holding
  // `VirtioTransport::mu_` and must perform their own internal synchronization.
  virtual std::optional<VirtioShmRegion> SharedMemoryRegion() const noexcept {
    return std::nullopt;
  }
  virtual uint64_t ReadShm(uint64_t offset, uint8_t size) {
    (void)offset;
    (void)size;
    return 0ULL;
  }
  virtual uint64_t PeekShm(uint64_t offset, uint8_t size) { return ReadShm(offset, size); }
  virtual void WriteShm(uint64_t offset, uint8_t size, uint64_t value) {
    (void)offset;
    (void)size;
    (void)value;
  }
  virtual bool ZeroShmBlock(uint64_t offset, size_t len) {
    (void)offset;
    (void)len;
    return false;
  }
};

// Transport-agnostic VirtIO 1.2 device engine shared by `VirtioMmioDevice` and
// `VirtioPciDevice`. Owns the split virtqueues, negotiated feature/status
// state, DMA + SMC coherence helpers, and two-phase reset drain barrier.
class VirtioTransport final {
 public:
  // Transport-level VirtIO 1.2 feature bits (VirtIO 1.2 §6).
  static constexpr uint64_t kFeatureIndirectDesc = uint64_t{1} << 28;  // `VIRTIO_F_INDIRECT_DESC`.
  static constexpr uint64_t kFeatureVersion1 = uint64_t{1} << 32;      // `VIRTIO_F_VERSION_1`.

  // Split virtqueue descriptor flags (VirtIO 1.2 §2.7.5).
  static constexpr uint16_t kDescFlagNext = VirtqDesc::kFlagNext;
  static constexpr uint16_t kDescFlagWrite = VirtqDesc::kFlagWrite;
  static constexpr uint16_t kDescFlagIndirect = VirtqDesc::kFlagIndirect;

  // Upper bound on entries inside a single indirect descriptor table.
  static constexpr uint32_t kMaxIndirectDescriptors = 1024U;

  // Interrupt status / ACK bitmasks (VirtIO 1.2 §4.1.4.5 & §4.2.2).
  static constexpr uint32_t kIrqUsedRing = 1U << 0;
  static constexpr uint32_t kIrqConfigChange = 1U << 1;

  // Device status flags (VirtIO 1.2 §2.1).
  static constexpr uint32_t kStatusDriverOk = 1U << 2;

  // Constructs a VirtIO 1.2 transport hosting `backend`.
  // `set_irq` is invoked under `mu_` whenever the transport asserts or clears
  // its interrupt line (MMIO -> `Plic::SetIrq`, PCI -> `PciHostBridge` INTx).
  // When `init_queue_size_to_max` is `true` (VirtIO-PCI §4.1.4.3.1), each
  // queue's active `num` resets to `max_size`; when `false` (VirtIO-MMIO
  // §4.2.2), `num` resets to `0` while `max_size` is read via `QueueNumMax`.
  VirtioTransport(AddressSpace& bus, std::function<void(bool)> set_irq,
                  std::unique_ptr<VirtioDeviceBackend> backend,
                  std::function<void(uint64_t paddr)> on_code_page_write = {},
                  bool init_queue_size_to_max = false);
  ~VirtioTransport();

  VirtioTransport(const VirtioTransport&) = delete;
  VirtioTransport& operator=(const VirtioTransport&) = delete;

  // Binds optional per-queue / config MSI-X hooks and transport-reset hook
  // (used by `VirtioPciDevice`). When `on_used_irq` / `on_config_irq` return
  // `true`, MSI-X handled the interrupt and `interrupt_status_`/INTx are skipped.
  void SetMsixHooks(std::function<bool(uint64_t dirty_queue_mask)> on_used_irq,
                    std::function<bool()> on_config_irq, std::function<void()> on_transport_reset);

  uint32_t DeviceId() const noexcept;
  uint16_t NumQueues() const noexcept;

  // Returns `true` iff the guest has completed initialization (`DRIVER_OK`) and
  // marked `queue_idx` ready with a non-zero ring size.
  bool IsDriverOkAndQueueReady(uint32_t queue_idx) const noexcept;

  VirtioDeviceBackend* Backend() noexcept { return backend_.get(); }
  const VirtioDeviceBackend* Backend() const noexcept { return backend_.get(); }

  // Executes `fn(VirtioTransportAccess&)` while holding `mu_`, enabling
  // host I/O callbacks and async workers to safely push completions or config
  // changes without racing guest register accesses or resets.
  template <typename Fn>
  void WithLockedAccess(Fn&& fn) {
    std::lock_guard<std::mutex> lock(mu_);
    VirtioTransportAccess access(*this);
    fn(access);
  }

  // Performs a full two-phase reset (`ResetLocked` + unlocked `DrainAsync`).
  void Reset();

  // ---------------------------------------------------------------------------
  // Register-model interface consumed by `VirtioMmioDevice` & `VirtioPciDevice`
  // ---------------------------------------------------------------------------

  uint32_t ReadDeviceFeaturesSel() const noexcept;
  void WriteDeviceFeaturesSel(uint32_t sel);
  uint32_t ReadDeviceFeatures() const;

  uint32_t ReadDriverFeaturesSel() const noexcept;
  void WriteDriverFeaturesSel(uint32_t sel);
  uint32_t ReadDriverFeatures() const noexcept;
  void WriteDriverFeatures(uint32_t val);

  uint8_t ReadStatus() const noexcept;
  void WriteStatus(uint8_t val);

  uint8_t ReadConfigGeneration() const noexcept;

  uint32_t ReadQueueSel() const noexcept;
  void WriteQueueSel(uint32_t sel);

  uint32_t ReadQueueNumMax() const noexcept;
  uint32_t ReadQueueSize() const noexcept;
  void WriteQueueSize(uint32_t val);

  bool ReadQueueReady() const noexcept;
  void WriteQueueReady(bool ready);

  uint64_t ReadQueueDesc() const noexcept;
  void WriteQueueDescLow(uint32_t lo);
  void WriteQueueDescHigh(uint32_t hi);
  void WriteQueueDesc(uint64_t addr);

  uint64_t ReadQueueDriver() const noexcept;
  void WriteQueueDriverLow(uint32_t lo);
  void WriteQueueDriverHigh(uint32_t hi);
  void WriteQueueDriver(uint64_t addr);

  uint64_t ReadQueueDevice() const noexcept;
  void WriteQueueDeviceLow(uint32_t lo);
  void WriteQueueDeviceHigh(uint32_t hi);
  void WriteQueueDevice(uint64_t addr);

  // Notifies `queue_idx` if ready, invoking `backend_->OnQueueNotify` under `mu_`.
  void NotifyQueue(uint32_t queue_idx);

  // Side-effect-free ISR status read (used by MMIO `InterruptStatus` and PCI
  // `ISR_CFG` debugger `Peek()`).
  uint32_t ReadInterruptStatus() const noexcept;

  // VirtIO-MMIO explicit interrupt acknowledgment: clears `mask` bits and
  // updates the IRQ line to `interrupt_status_ != 0`.
  void AckInterruptStatus(uint32_t mask);

  // VirtIO-PCI §4.1.4.5 read-to-clear ISR status: atomically returns the
  // latched `interrupt_status_`, clears it to `0`, and deasserts the IRQ line.
  uint32_t ConsumeInterruptStatus();

  uint64_t ReadDeviceConfig(uint64_t offset, uint8_t size) const;
  void WriteDeviceConfig(uint64_t offset, uint8_t size, uint64_t value);

  // Lock-free shared-memory region forwarders (safe because `backend_` is
  // immutable for the lifetime of `VirtioTransport` and backends synchronize
  // their own SHM windows independently of `mu_`).
  std::optional<VirtioShmRegion> SharedMemoryRegion() const noexcept;
  uint64_t ReadShm(uint64_t offset, uint8_t size);
  uint64_t PeekShm(uint64_t offset, uint8_t size);
  void WriteShm(uint64_t offset, uint8_t size, uint64_t value);
  bool ZeroShmBlock(uint64_t offset, size_t len);

 private:
  friend class VirtioTransportAccess;

  struct QueueState {
    uint32_t max_size = 0U;
    uint32_t num = 0U;
    bool ready = false;
    uint64_t desc = 0ULL;
    uint64_t driver = 0ULL;
    uint64_t device = 0ULL;
    uint16_t last_avail_idx = 0U;

    void Reset(bool init_size_to_max) noexcept {
      num = init_size_to_max ? max_size : 0U;
      ready = false;
      desc = 0ULL;
      driver = 0ULL;
      device = 0ULL;
      last_avail_idx = 0U;
    }
  };

  void ResetLocked();
  void ResetAndDrain(std::unique_lock<std::mutex>& lock);

  bool ReadDescAt(uint64_t table_paddr, uint16_t idx, VirtqDesc& out) const;
  bool ExpandIndirectTable(const VirtqDesc& indirect_desc, std::vector<VirtqDesc>& out_descs) const;
  bool CollectChainLocked(const QueueState& q, uint16_t head_idx,
                          std::vector<VirtqDesc>& out_descs) const;

  bool QueueReadyLocked(uint32_t queue_idx) const noexcept;
  uint32_t QueueSizeLocked(uint32_t queue_idx) const noexcept;
  bool PopAvailLocked(uint32_t queue_idx, VirtqChain& out_chain);
  bool PushUsedLocked(uint32_t queue_idx, uint16_t head_idx, uint32_t bytes_written);
  void RaiseUsedIrqLocked();
  void NotifyConfigChangeLocked();

  bool DmaReadLocked(uint64_t paddr, void* dst, size_t len) const;
  bool DmaWriteLocked(uint64_t paddr, const void* src, size_t len);
  void NotifyCodePagesLocked(uint64_t paddr, size_t len) const;

  AddressSpace& bus_;
  std::function<void(bool)> set_irq_;
  std::function<bool(uint64_t dirty_queue_mask)> on_used_irq_;
  std::function<bool()> on_config_irq_;
  std::function<void()> on_transport_reset_;
  std::unique_ptr<VirtioDeviceBackend> backend_;
  std::function<void(uint64_t paddr)> on_code_page_write_;
  bool init_queue_size_to_max_ = false;

  mutable std::mutex mu_;
  std::condition_variable reset_cv_;
  bool resetting_ = false;

  std::vector<QueueState> queues_;
  uint64_t dirty_used_queues_ = 0ULL;
  uint32_t status_ = 0U;
  uint32_t device_features_sel_ = 0U;
  uint32_t driver_features_sel_ = 0U;
  uint64_t driver_features_ = 0ULL;
  uint32_t queue_sel_ = 0U;
  uint32_t interrupt_status_ = 0U;
  uint32_t config_generation_ = 0U;
};

}  // namespace prism
