// =============================================================================
// hw/virtio/virtio_fs.cpp — VirtIO-MMIO v2 Filesystem Device Backend (VirtIO 1.2)
// =============================================================================

#include "hw/virtio/virtio_fs.hpp"

#include <algorithm>
#include <cassert>
#include <cstring>
#include <utility>

namespace prism {

namespace {

uint32_t ClampRequestQueueCount(uint32_t requested) noexcept {
  return std::clamp(requested, 1U, VirtioFsBackend::kMaxRequestQueues);
}

// Cap thread-local FUSE response buffer retention at 4 MiB per worker thread.
constexpr size_t kMaxRetainedScratchBytes = 4U * 1024U * 1024U;

}  // namespace

// Compile-time guard ensuring `VirtioAsyncDispatcher` never silently clamps
// multi-queue `VirtioFsBackend` instances (`1` hiprio + `kMaxRequestQueues`).
static_assert(VirtioAsyncDispatcher::kMaxQueues >=
                  1U + static_cast<size_t>(VirtioFsBackend::kMaxRequestQueues),
              "VirtioAsyncDispatcher::kMaxQueues must cover hiprio + all VirtioFs request queues");

VirtioFsBackend::VirtioFsBackend(std::unique_ptr<FuseServer> server, uint32_t num_request_queues)
    : server_(std::move(server)),
      dax_window_(server_ != nullptr ? server_->Dax() : nullptr),
      num_request_queues_(ClampRequestQueueCount(num_request_queues)),
      dispatcher_(1U + static_cast<size_t>(num_request_queues_)) {
  assert(server_ != nullptr);

  // Queue `0` is `hiprio`; queues `1..num_request_queues_` are request queues.
  queue_configs_.reserve(1U + static_cast<size_t>(num_request_queues_));
  queue_configs_.push_back(VirtqueueConfig{.max_size = kHiprioQueueMax});
  for (uint32_t i = 0U; i < num_request_queues_; ++i) {
    queue_configs_.push_back(VirtqueueConfig{.max_size = kRequestQueueMax});
  }

  // Populate VirtIO 1.2 §5.11.4 `struct virtio_fs_config`:
  //   [0..35]  UTF-8 mount tag (zero-padded when shorter than 36 bytes)
  //   [36..39] little-endian `num_request_queues` (`1..kMaxRequestQueues`)
  config_bytes_.fill(0U);
  const std::string& tag = server_->Config().tag;
  const size_t copy_len = std::min(tag.size(), fuse::kMaxTagLength);
  std::memcpy(config_bytes_.data(), tag.data(), copy_len);

  std::memcpy(config_bytes_.data() + fuse::kMaxTagLength, &num_request_queues_,
              sizeof(num_request_queues_));
}

VirtioFsBackend::~VirtioFsBackend() {
  // Drain and detach async workers strictly BEFORE `server_` is destroyed.
  dispatcher_.Detach([this]() {
    if (needs_server_reset_.exchange(false, std::memory_order_acq_rel) && server_ != nullptr) {
      server_->Reset();
    }
  });
}

void VirtioFsBackend::AttachAsyncIo(AsyncIoPool* pool, VirtioTransport* transport) {
  dispatcher_.Attach(
      pool, transport,
      [this](uint32_t queue_idx, VirtioTransportAccess& access) {
        OnQueueNotifyAsync(queue_idx, access);
      },
      [this]() {
        if (needs_server_reset_.exchange(false, std::memory_order_acq_rel) && server_ != nullptr) {
          server_->Reset();
        }
      });
}

uint32_t VirtioFsBackend::DeviceId() const noexcept {
  return (server_ != nullptr) ? kDeviceIdFs : 0U;
}

uint64_t VirtioFsBackend::DeviceFeatures() const noexcept {
  // Transport automatically ORs in `VIRTIO_F_VERSION_1 | VIRTIO_F_INDIRECT_DESC`.
  // `VIRTIO_FS_F_NOTIFICATION` is intentionally omitted (no notification queue).
  return 0ULL;
}

std::span<const VirtqueueConfig> VirtioFsBackend::QueueConfigs() const noexcept {
  return queue_configs_;
}

uint64_t VirtioFsBackend::ReadConfig(uint64_t offset, uint8_t size) const {
  if (size == 0U || size > 8U) {
    return 0ULL;
  }

  uint64_t result = 0ULL;
  for (uint8_t i = 0U; i < size; ++i) {
    const uint64_t pos = offset + i;
    if (pos < config_bytes_.size()) {
      result |= static_cast<uint64_t>(config_bytes_[static_cast<size_t>(pos)]) << (i * 8U);
    }
  }

  return result;
}

void VirtioFsBackend::OnQueueNotifySync(uint32_t queue_idx, VirtioTransportAccess& transport) {
  bool completed_any = false;
  VirtqChain chain{};
  while (transport.PopAvail(queue_idx, chain)) {
    const uint32_t bytes_written = ProcessChainSync(chain, transport);
    (void)transport.PushUsed(queue_idx, chain.head_idx, bytes_written);
    completed_any = true;
  }

  if (completed_any) {
    transport.RaiseUsedIrq();
  }
}

void VirtioFsBackend::OnQueueNotifyAsync(uint32_t queue_idx, VirtioTransportAccess& transport) {
  dispatcher_.DrainQueue(
      queue_idx, transport,
      [this, queue_idx](const VirtqChain& chain, VirtioTransportAccess& access, uint64_t gen,
                        auto&& submit) -> VirtioAsyncDispatcher::PrepareResult {
        VirtqDescriptorPartition part{};
        if (!chain.Partition(kMaxRequestBytes, kMaxResponseBytes, part) ||
            part.total_readable < sizeof(fuse::FuseInHeader)) {
          return VirtioAsyncDispatcher::PrepareResult{
              .outcome = VirtioAsyncDispatcher::PrepareOutcome::COMPLETED_INLINE,
              .inline_bytes_written = 0U,
          };
        }

        AsyncFsJob job{};
        job.gen = gen;
        job.queue_idx = queue_idx;
        job.head_idx = chain.head_idx;
        job.total_out = part.total_writable;

        if (!chain.GatherReadable(access, job.in_buf, kMaxRequestBytes, 0U, part.write_start)) {
          return VirtioAsyncDispatcher::PrepareResult{
              .outcome = VirtioAsyncDispatcher::PrepareOutcome::COMPLETED_INLINE,
              .inline_bytes_written = 0U,
          };
        }

        job.out_descs.reserve(chain.descs.size() - part.write_start);
        for (size_t i = part.write_start; i < chain.descs.size(); ++i) {
          const VirtqDesc& desc = chain.descs[i];
          if (desc.len > 0U) {
            job.out_descs.push_back(desc);
          }
        }

        submit([this, job = std::move(job)]() mutable { ExecuteAsyncJob(std::move(job)); });
        return VirtioAsyncDispatcher::PrepareResult{
            .outcome = VirtioAsyncDispatcher::PrepareOutcome::SUBMIT,
            .inline_bytes_written = 0U,
        };
      });
}

void VirtioFsBackend::ExecuteAsyncJob(AsyncFsJob job) {
  thread_local std::vector<uint8_t> tls_out_buf;
  server_->HandleRequest(job.in_buf, tls_out_buf, job.total_out);

  dispatcher_.CompleteOnTransport(
      job.gen, job.queue_idx, job.head_idx, [&](VirtioTransportAccess& access) {
        size_t out_written = 0U;
        if (!tls_out_buf.empty()) {
          (void)VirtqChain::ScatterToDescs(access, job.out_descs, tls_out_buf, out_written);
        }
        return static_cast<uint32_t>(out_written);
      });

  if (tls_out_buf.capacity() > kMaxRetainedScratchBytes) {
    std::vector<uint8_t>().swap(tls_out_buf);
  }
}

void VirtioFsBackend::OnQueueNotify(uint32_t queue_idx, VirtioTransportAccess& transport) {
  if (server_ == nullptr || queue_idx >= queue_configs_.size()) {
    return;
  }

  if (!dispatcher_.IsAttached()) {
    OnQueueNotifySync(queue_idx, transport);
    return;
  }

  OnQueueNotifyAsync(queue_idx, transport);
}

std::optional<VirtioShmRegion> VirtioFsBackend::SharedMemoryRegion() const noexcept {
  if (dax_window_ == nullptr) {
    return std::nullopt;
  }

  return VirtioShmRegion{
      .id = kShmCapIdCache,
      .size = dax_window_->Size(),
  };
}

uint64_t VirtioFsBackend::ReadShm(uint64_t offset, uint8_t size) {
  return (dax_window_ != nullptr) ? dax_window_->Read(offset, size) : 0ULL;
}

uint64_t VirtioFsBackend::PeekShm(uint64_t offset, uint8_t size) {
  return (dax_window_ != nullptr) ? dax_window_->Peek(offset, size) : 0ULL;
}

void VirtioFsBackend::WriteShm(uint64_t offset, uint8_t size, uint64_t value) {
  if (dax_window_ != nullptr) {
    dax_window_->Write(offset, size, value);
  }
}

bool VirtioFsBackend::ZeroShmBlock(uint64_t offset, size_t len) {
  return (dax_window_ != nullptr) ? dax_window_->ZeroBlock(offset, len) : false;
}

void VirtioFsBackend::OnReset() {
  (void)dispatcher_.BeginReset();

  if (dispatcher_.IsAttached()) {
    // Defer `FuseServer::Reset()` to `DrainAsync()` (outside `VirtioTransport::mu_`)
    // so no worker still executing `HandleRequest()` races with handle teardown.
    needs_server_reset_.store(true, std::memory_order_release);
    return;
  }

  if (server_ != nullptr) {
    server_->Reset();
  }
}

void VirtioFsBackend::DrainAsync() {
  dispatcher_.Drain([this]() {
    if (needs_server_reset_.exchange(false, std::memory_order_acq_rel) && server_ != nullptr) {
      server_->Reset();
    }
  });
}

uint32_t VirtioFsBackend::ProcessChainSync(const VirtqChain& chain,
                                           VirtioTransportAccess& transport) {
  VirtqDescriptorPartition part{};
  if (!chain.Partition(kMaxRequestBytes, kMaxResponseBytes, part) ||
      part.total_readable < sizeof(fuse::FuseInHeader)) {
    return 0U;
  }

  // Gather all device-readable descriptors into `in_buf_`.
  if (!chain.GatherReadable(transport, in_buf_, kMaxRequestBytes, 0U, part.write_start)) {
    return 0U;
  }

  // Execute the FUSE request synchronously against the sandboxed `FuseServer`.
  server_->HandleRequest(in_buf_, out_buf_, part.total_writable);

  // No-reply opcodes (`FORGET` / `BATCH_FORGET`) leave `out_buf_` empty and
  // legitimately have zero device-writable descriptors.
  if (out_buf_.empty()) {
    return 0U;
  }

  // Scatter-write `out_buf_` into device-writable descriptors. `DmaWrite`
  // automatically notifies JIT SMC code pages for every modified guest page.
  size_t out_written = 0U;
  (void)chain.ScatterWritable(transport, out_buf_, out_written, part.write_start);
  return static_cast<uint32_t>(out_written);
}

}  // namespace prism
