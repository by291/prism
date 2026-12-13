#pragma once

// =============================================================================
// hw/virtio/virtio_blk.hpp — VirtIO 1.2 Block Device Backend
// =============================================================================
//
// Implements the VirtIO 1.2 §5.2 block peripheral as a `VirtioDeviceBackend`
// hosted by `VirtioTransport` (MMIO or PCI):
//   - Device ID `2` (`kDeviceIdBlk`) when an image is attached, or `0` when
//     unpopulated (VirtIO 1.2 §4.2.2).
//   - Advertises `VIRTIO_BLK_F_FLUSH` (bit 9) for ext4 write barriers.
//   - Single request virtqueue (`queue 0`, `max_size = 128`, supporting both
//     `xv6-riscv`'s `QueueNum = 8` and upstream Linux batched requests).
//   - 8-byte device config space (`0x100..0x107`: 64-bit sector capacity).
//   - Supports both POSIX file-backed (`AttachImage` using stateless `pread`,
//     `pwrite`, and `fsync`) and in-memory (`AttachMemoryImage` guarded by
//     `std::shared_mutex`) raw 512-byte-sectored disk images.
//   - Supports optional asynchronous offloading onto a shared `AsyncIoPool`
//     via `AttachAsyncIo()` with FIFO write-sequence barriers for
//     `VIRTIO_BLK_T_FLUSH`, two-step `TryReserve()` backpressure, and
//     generation-guarded two-phase reset draining (`OnReset` + `DrainAsync`).
//     When unattached (`AttachAsyncIo` not called), `OnQueueNotify` executes
//     synchronously inline for deterministic standalone unit tests.
// =============================================================================

#include <array>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <span>
#include <string>
#include <vector>

#include "hw/virtio/virtio_async_dispatcher.hpp"
#include "hw/virtio/virtio_transport.hpp"

namespace prism {

class AsyncIoPool;

// VirtIO 1.2 block device backend executed inside a `VirtioTransport`.
class VirtioBlkBackend final : public VirtioDeviceBackend {
 public:
  static constexpr uint32_t kDeviceIdBlk = 2U;
  static constexpr uint32_t kQueueNumMax = 128U;
  static constexpr uint64_t kSectorSize = 512ULL;
  static constexpr uint64_t kFeatureFlush = uint64_t{1} << 9;  // `VIRTIO_BLK_F_FLUSH`.

  // Hard per-request payload cap (4 MiB) across all data descriptors in a chain,
  // preventing multi-descriptor chains aliasing guest DRAM from triggering
  // unbounded `tls_read_buf` heap allocations or host I/O stalls.
  static constexpr size_t kMaxRequestBytes = 4U * 1024U * 1024U;

  // `virtio_blk_req::type` operations & status codes (VirtIO 1.2 §5.2.6).
  static constexpr uint32_t kReqIn = 0U;
  static constexpr uint32_t kReqOut = 1U;
  static constexpr uint32_t kReqFlush = 4U;

  static constexpr uint8_t kStatusOk = 0U;
  static constexpr uint8_t kStatusIoErr = 1U;
  static constexpr uint8_t kStatusUnsupp = 2U;

  VirtioBlkBackend() = default;
  ~VirtioBlkBackend() override;

  VirtioBlkBackend(const VirtioBlkBackend&) = delete;
  VirtioBlkBackend& operator=(const VirtioBlkBackend&) = delete;

  // Attaches a raw disk image file in read/write mode (`fs.img` / `disk.ext4`).
  bool AttachImage(const std::string& path);

  // Attaches an in-memory raw disk image buffer (used primarily by unit tests).
  void AttachMemoryImage(std::vector<uint8_t> data);

  // Attaches (or detaches when null) a shared `AsyncIoPool` and owning
  // `VirtioTransport` to offload block I/O off vCPU threads.
  void AttachAsyncIo(AsyncIoPool* pool, VirtioTransport* transport);

  // Returns `true` when a file-backed or in-memory disk image is attached.
  bool HasImage() const noexcept { return fd_ >= 0 || !mem_image_.empty(); }

  uint64_t CapacitySectors() const noexcept { return disk_size_bytes_ / kSectorSize; }

  uint32_t DeviceId() const noexcept override;
  uint64_t DeviceFeatures() const noexcept override;
  std::span<const VirtqueueConfig> QueueConfigs() const noexcept override;
  uint64_t ReadConfig(uint64_t offset, uint8_t size) const override;
  void OnQueueNotify(uint32_t queue_idx, VirtioTransportAccess& transport) override;
  void OnReset() override;
  void DrainAsync() override;

 private:
  // Block request header in descriptor 0 (16 bytes, VirtIO 1.2 §5.2.6).
  struct BlkReqHeader {
    uint32_t type = 0U;
    uint32_t reserved = 0U;
    uint64_t sector = 0ULL;
  };

  // Pre-validated guest DMA segment for an asynchronous block write (`kReqOut`).
  struct WriteSlice {
    uint64_t disk_offset = 0ULL;
    const uint8_t* host_ptr = nullptr;
    uint32_t len = 0U;
  };

  // Self-contained work item executed on an `AsyncIoPool` worker thread.
  // Keeps up to 4 scatter-gather descriptors inline in a mutually-exclusive
  // union (`read_descs` vs. `write_slices`) so 99.9% of ext4 I/O requests fit
  // directly inside `AsyncTask`'s 256-byte inline SBO with zero heap allocation.
  struct AsyncBlkJob {
    static constexpr size_t kInlineSegs = 4U;

    uint64_t gen = 0ULL;
    uint64_t status_addr = 0ULL;
    // `read_disk_offset` for `kReqIn`, `write_seq` for `kReqOut`, `barrier_seq` for `kReqFlush`.
    uint64_t aux_val = 0ULL;
    size_t total_read_bytes = 0U;
    uint32_t type = 0U;
    uint16_t head_idx = 0U;
    uint16_t inline_count = 0U;

    union InlineSegments {
      std::array<VirtqDesc, kInlineSegs> read_descs;
      std::array<WriteSlice, kInlineSegs> write_slices;

      InlineSegments() noexcept : read_descs{} {}
    } segs{};

    // Heap overflow storage allocated ONLY when a request spans > 4 segments.
    std::unique_ptr<std::vector<VirtqDesc>> read_overflow;
    std::unique_ptr<std::vector<WriteSlice>> write_overflow;

    void PushReadDesc(const VirtqDesc& desc) {
      if (read_overflow) {
        read_overflow->push_back(desc);
        return;
      }
      if (inline_count < kInlineSegs) {
        segs.read_descs[inline_count++] = desc;
        return;
      }
      read_overflow = std::make_unique<std::vector<VirtqDesc>>();
      read_overflow->reserve(kInlineSegs * 2U);
      for (uint16_t i = 0U; i < inline_count; ++i) {
        read_overflow->push_back(segs.read_descs[i]);
      }
      read_overflow->push_back(desc);
    }

    void PushWriteSlice(const WriteSlice& slice) {
      if (write_overflow) {
        write_overflow->push_back(slice);
        return;
      }
      if (inline_count < kInlineSegs) {
        segs.write_slices[inline_count++] = slice;
        return;
      }
      write_overflow = std::make_unique<std::vector<WriteSlice>>();
      write_overflow->reserve(kInlineSegs * 2U);
      for (uint16_t i = 0U; i < inline_count; ++i) {
        write_overflow->push_back(segs.write_slices[i]);
      }
      write_overflow->push_back(slice);
    }

    std::span<const VirtqDesc> ReadDescs() const noexcept {
      return read_overflow ? std::span<const VirtqDesc>(*read_overflow)
                           : std::span<const VirtqDesc>(segs.read_descs.data(), inline_count);
    }

    std::span<const WriteSlice> WriteSlices() const noexcept {
      return write_overflow ? std::span<const WriteSlice>(*write_overflow)
                            : std::span<const WriteSlice>(segs.write_slices.data(), inline_count);
    }
  };

  void CloseFileLocked() noexcept;
  void OnQueueNotifySync(VirtioTransportAccess& transport);
  void OnQueueNotifyAsync(VirtioTransportAccess& transport);
  void ExecuteAsyncJob(AsyncBlkJob job);

  uint32_t ProcessChainSync(const VirtqChain& chain, VirtioTransportAccess& transport);
  uint8_t ExecuteBlkIoSync(const BlkReqHeader& req, const VirtqChain& chain,
                           VirtioTransportAccess& transport, uint32_t& bytes_written);

  bool ReadDisk(uint64_t offset, uint8_t* dst, size_t len) const;
  bool WriteDisk(uint64_t offset, const uint8_t* src, size_t len);
  void FlushDisk() const;

  // Backing storage (either POSIX `fd_ >= 0` or `mem_image_` is active).
  mutable std::shared_mutex mem_mu_;
  std::vector<uint8_t> mem_image_;
  int fd_ = -1;
  uint64_t disk_size_bytes_ = 0ULL;

  // Leaf synchronization for `VIRTIO_BLK_T_FLUSH` write-sequence barriers.
  // Lock ordering: `VirtioTransport::mu_` -> `flush_mu_` (never nested with
  // `VirtioAsyncDispatcher::mu_`).
  std::mutex flush_mu_;
  std::condition_variable flush_cv_;
  uint64_t next_write_seq_ = 0ULL;
  std::vector<uint64_t> active_write_seqs_;

  // Shared async pool dispatcher. MUST remain the last member so any fallback
  // destruction drains workers before `flush_mu_` or backing storage tears down
  // (`~VirtioBlkBackend()` also explicitly detaches before `CloseFileLocked()`).
  VirtioAsyncDispatcher dispatcher_{1U};
};

}  // namespace prism
