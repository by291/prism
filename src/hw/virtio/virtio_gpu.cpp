// =============================================================================
// hw/virtio/virtio_gpu.cpp — VirtIO 1.2 §5.7 2D Graphics Device Implementation
// =============================================================================

#include "hw/virtio/virtio_gpu.hpp"

#include <algorithm>
#include <array>
#include <cstring>
#include <limits>

namespace prism {
namespace {

constexpr std::array<VirtqueueConfig, 2> kGpuQueueConfigs = {{
    VirtqueueConfig{.max_size = VirtioGpuBackend::kControlQueueMax},
    VirtqueueConfig{.max_size = VirtioGpuBackend::kCursorQueueMax},
}};

// Wire structures per VirtIO 1.2 §5.7.6.7 (all little-endian).
struct GpuRectWire {
  uint32_t x = 0U;
  uint32_t y = 0U;
  uint32_t width = 0U;
  uint32_t height = 0U;
};
static_assert(sizeof(GpuRectWire) == 16U);

struct GpuDisplayOneWire {
  GpuRectWire r{};
  uint32_t enabled = 0U;
  uint32_t flags = 0U;
};
static_assert(sizeof(GpuDisplayOneWire) == 24U);

struct GpuResourceCreate2dWire {
  uint8_t hdr[24];
  uint32_t resource_id;
  uint32_t format;
  uint32_t width;
  uint32_t height;
};
static_assert(sizeof(GpuResourceCreate2dWire) == 40U);

struct GpuResourceUnrefWire {
  uint8_t hdr[24];
  uint32_t resource_id;
  uint32_t padding;
};
static_assert(sizeof(GpuResourceUnrefWire) == 32U);

struct GpuSetScanoutWire {
  uint8_t hdr[24];
  GpuRectWire r;
  uint32_t scanout_id;
  uint32_t resource_id;
};
static_assert(sizeof(GpuSetScanoutWire) == 48U);

struct GpuResourceFlushWire {
  uint8_t hdr[24];
  GpuRectWire r;
  uint32_t resource_id;
  uint32_t padding;
};
static_assert(sizeof(GpuResourceFlushWire) == 48U);

struct GpuTransferToHost2dWire {
  uint8_t hdr[24];
  GpuRectWire r;
  uint64_t offset;
  uint32_t resource_id;
  uint32_t padding;
};
static_assert(sizeof(GpuTransferToHost2dWire) == 56U);

struct GpuAttachBackingWire {
  uint8_t hdr[24];
  uint32_t resource_id;
  uint32_t nr_entries;
};
static_assert(sizeof(GpuAttachBackingWire) == 32U);

struct GpuMemEntryWire {
  uint64_t addr;
  uint32_t length;
  uint32_t padding;
};
static_assert(sizeof(GpuMemEntryWire) == 16U);

struct GpuDetachBackingWire {
  uint8_t hdr[24];
  uint32_t resource_id;
  uint32_t padding;
};
static_assert(sizeof(GpuDetachBackingWire) == 32U);

bool RectFitsInBounds(const GpuRectWire& r, uint32_t max_w, uint32_t max_h) noexcept {
  return r.x <= max_w && r.width <= max_w - r.x && r.y <= max_h && r.height <= max_h - r.y;
}

}  // namespace

VirtioGpuBackend::VirtioGpuBackend(DisplaySink* sink, uint32_t default_width,
                                   uint32_t default_height)
    : sink_(sink),
      display_width_(sink != nullptr ? sink->PreferredWidth() : default_width),
      display_height_(sink != nullptr ? sink->PreferredHeight() : default_height) {}

uint32_t VirtioGpuBackend::DeviceId() const noexcept {
  return kDeviceIdGpu;
}

uint64_t VirtioGpuBackend::DeviceFeatures() const noexcept {
  // 2D-only software framebuffer (no `VIRTIO_GPU_F_VIRGL`, no `VIRTIO_GPU_F_EDID`).
  return 0ULL;
}

std::span<const VirtqueueConfig> VirtioGpuBackend::QueueConfigs() const noexcept {
  return kGpuQueueConfigs;
}

uint64_t VirtioGpuBackend::ReadConfig(uint64_t offset, uint8_t size) const {
  if (size == 0U || offset >= 16ULL) {
    return 0ULL;
  }

  std::array<uint8_t, 16> cfg{};
  const uint32_t num_scanouts = kNumScanouts;
  const uint32_t num_capsets = 0U;
  std::memcpy(cfg.data() + kCfgEventsRead, &events_read_, sizeof(uint32_t));
  std::memcpy(cfg.data() + kCfgNumScanouts, &num_scanouts, sizeof(uint32_t));
  std::memcpy(cfg.data() + kCfgNumCapsets, &num_capsets, sizeof(uint32_t));

  uint64_t out = 0ULL;
  const size_t copy_len = std::min<size_t>(size, cfg.size() - static_cast<size_t>(offset));
  std::memcpy(&out, cfg.data() + offset, copy_len);
  return out;
}

void VirtioGpuBackend::WriteConfig(uint64_t offset, uint8_t size, uint64_t value) {
  if (offset == kCfgEventsClear && size == 4U) {
    events_read_ &= ~static_cast<uint32_t>(value);
  }
}

void VirtioGpuBackend::OnReset() {
  resources_.clear();
  total_resource_bytes_ = 0U;
  scanout_resource_id_ = 0U;
  scanout_rect_ = {};
  events_read_ = 0U;

  if (sink_ != nullptr) {
    sink_->BlankDisplay();
  }
}

bool VirtioGpuBackend::IsSupportedFormat(uint32_t format) noexcept {
  switch (format) {
    case kFormatB8G8R8A8Unorm:
    case kFormatB8G8R8X8Unorm:
    case kFormatA8R8G8B8Unorm:
    case kFormatX8R8G8B8Unorm:
    case kFormatR8G8B8A8Unorm:
    case kFormatX8B8G8R8Unorm:
    case kFormatA8B8G8R8Unorm:
    case kFormatR8G8B8X8Unorm:
      return true;
    default:
      return false;
  }
}

void VirtioGpuBackend::ConvertRowToBgrx(uint32_t format, const uint8_t* src, uint8_t* dst,
                                        uint32_t pixel_count) noexcept {
  const size_t byte_len = static_cast<size_t>(pixel_count) * 4U;

  // Fast path: Linux DRM `XRGB8888` / `ARGB8888` maps directly to VirtIO
  // `B8G8R8X8_UNORM` / `B8G8R8A8_UNORM` (`[B, G, R, X]` in memory).
  if (format == kFormatB8G8R8X8Unorm || format == kFormatB8G8R8A8Unorm) {
    std::memcpy(dst, src, byte_len);
    return;
  }

  for (uint32_t i = 0U; i < pixel_count; ++i) {
    const uint8_t c0 = src[i * 4U + 0U];
    const uint8_t c1 = src[i * 4U + 1U];
    const uint8_t c2 = src[i * 4U + 2U];
    const uint8_t c3 = src[i * 4U + 3U];

    uint8_t r = 0U;
    uint8_t g = 0U;
    uint8_t b = 0U;
    switch (format) {
      case kFormatA8R8G8B8Unorm:
      case kFormatX8R8G8B8Unorm:
        // Little-endian `[A/X, R, G, B]`.
        r = c1;
        g = c2;
        b = c3;
        break;

      case kFormatR8G8B8A8Unorm:
      case kFormatR8G8B8X8Unorm:
        // Little-endian `[R, G, B, A/X]`.
        r = c0;
        g = c1;
        b = c2;
        break;

      case kFormatA8B8G8R8Unorm:
      case kFormatX8B8G8R8Unorm:
        // Little-endian `[A/X, B, G, R]`.
        b = c1;
        g = c2;
        r = c3;
        break;

      default:
        break;
    }

    dst[i * 4U + 0U] = b;
    dst[i * 4U + 1U] = g;
    dst[i * 4U + 2U] = r;
    dst[i * 4U + 3U] = 0xFFU;
  }
}

bool VirtioGpuBackend::ReadBackingSlice(const std::vector<BackingEntry>& backing,
                                        const VirtioTransportAccess& transport,
                                        uint64_t byte_offset, uint8_t* dst, size_t len) {
  if (len == 0U) {
    return true;
  }

  uint64_t cur_off = 0ULL;
  size_t copied = 0U;

  for (const BackingEntry& seg : backing) {
    const uint64_t seg_len = static_cast<uint64_t>(seg.length);
    if (seg_len == 0ULL) {
      continue;
    }

    // Check overflow on running backing offset.
    if (cur_off > std::numeric_limits<uint64_t>::max() - seg_len) {
      return false;
    }
    const uint64_t seg_end = cur_off + seg_len;

    if (byte_offset < seg_end) {
      const uint64_t in_seg = (byte_offset > cur_off) ? (byte_offset - cur_off) : 0ULL;
      const size_t avail = static_cast<size_t>(seg_len - in_seg);
      const size_t chunk = std::min(len - copied, avail);

      if (seg.addr > std::numeric_limits<uint64_t>::max() - in_seg ||
          !transport.DmaRead(seg.addr + in_seg, dst + copied, chunk)) {
        return false;
      }

      copied += chunk;
      byte_offset += static_cast<uint64_t>(chunk);
      if (copied == len) {
        return true;
      }
    }

    cur_off = seg_end;
  }

  return copied == len;
}

uint32_t VirtioGpuBackend::HandleGetDisplayInfo(const CtrlHeader& req_hdr,
                                                std::vector<uint8_t>& resp_buf) const {
  resp_buf.assign(sizeof(CtrlHeader) + kMaxScanoutsWire * sizeof(GpuDisplayOneWire), 0U);

  CtrlHeader resp_hdr{};
  resp_hdr.type = kRespOkDisplayInfo;
  resp_hdr.flags = req_hdr.flags & kFlagFence;
  resp_hdr.fence_id = (resp_hdr.flags & kFlagFence) != 0U ? req_hdr.fence_id : 0ULL;
  std::memcpy(resp_buf.data(), &resp_hdr, sizeof(resp_hdr));

  GpuDisplayOneWire pmode0{};
  pmode0.r.x = 0U;
  pmode0.r.y = 0U;
  pmode0.r.width = display_width_;
  pmode0.r.height = display_height_;
  pmode0.enabled = 1U;
  pmode0.flags = 0U;
  std::memcpy(resp_buf.data() + sizeof(CtrlHeader), &pmode0, sizeof(pmode0));

  return kRespOkDisplayInfo;
}

uint32_t VirtioGpuBackend::HandleResourceCreate2d(std::span<const uint8_t> req) {
  if (req.size() < sizeof(GpuResourceCreate2dWire)) {
    return kRespErrInvalidParameter;
  }

  GpuResourceCreate2dWire cmd{};
  std::memcpy(&cmd, req.data(), sizeof(cmd));

  if (cmd.resource_id == 0U || resources_.contains(cmd.resource_id)) {
    return kRespErrInvalidResourceId;
  }
  if (!IsSupportedFormat(cmd.format) || cmd.width == 0U || cmd.height == 0U ||
      cmd.width > kMaxDimension || cmd.height > kMaxDimension) {
    return kRespErrInvalidParameter;
  }
  if (resources_.size() >= kMaxResources) {
    return kRespErrOutOfMemory;
  }

  const uint64_t bytes_u64 =
      static_cast<uint64_t>(cmd.width) * static_cast<uint64_t>(cmd.height) * 4ULL;
  if (bytes_u64 > kMaxTotalResourceBytes ||
      total_resource_bytes_ > kMaxTotalResourceBytes - static_cast<size_t>(bytes_u64)) {
    return kRespErrOutOfMemory;
  }

  Resource2d res{};
  res.width = cmd.width;
  res.height = cmd.height;
  res.format = cmd.format;
  res.pixels_bgrx.assign(static_cast<size_t>(bytes_u64), 0U);

  total_resource_bytes_ += res.pixels_bgrx.size();
  resources_.emplace(cmd.resource_id, std::move(res));
  return kRespOkNodata;
}

uint32_t VirtioGpuBackend::HandleResourceUnref(std::span<const uint8_t> req) {
  if (req.size() < sizeof(GpuResourceUnrefWire)) {
    return kRespErrInvalidParameter;
  }

  GpuResourceUnrefWire cmd{};
  std::memcpy(&cmd, req.data(), sizeof(cmd));

  const auto it = resources_.find(cmd.resource_id);
  if (it == resources_.end()) {
    return kRespErrInvalidResourceId;
  }

  if (scanout_resource_id_ == cmd.resource_id) {
    scanout_resource_id_ = 0U;
    scanout_rect_ = {};
    if (sink_ != nullptr) {
      sink_->BlankDisplay();
    }
  }

  total_resource_bytes_ -= it->second.pixels_bgrx.size();
  resources_.erase(it);
  return kRespOkNodata;
}

uint32_t VirtioGpuBackend::HandleSetScanout(std::span<const uint8_t> req) {
  if (req.size() < sizeof(GpuSetScanoutWire)) {
    return kRespErrInvalidParameter;
  }

  GpuSetScanoutWire cmd{};
  std::memcpy(&cmd, req.data(), sizeof(cmd));

  if (cmd.scanout_id >= kNumScanouts) {
    return kRespErrInvalidScanoutId;
  }

  // `resource_id == 0` disables the scanout cleanly per VirtIO 1.2 §5.7.6.7.
  if (cmd.resource_id == 0U) {
    scanout_resource_id_ = 0U;
    scanout_rect_ = {};
    if (sink_ != nullptr) {
      sink_->BlankDisplay();
    }
    return kRespOkNodata;
  }

  const auto it = resources_.find(cmd.resource_id);
  if (it == resources_.end()) {
    return kRespErrInvalidResourceId;
  }

  const Resource2d& res = it->second;
  if (cmd.r.width == 0U || cmd.r.height == 0U || !RectFitsInBounds(cmd.r, res.width, res.height)) {
    return kRespErrInvalidParameter;
  }

  scanout_resource_id_ = cmd.resource_id;
  scanout_rect_ = DisplayRect{
      .x = cmd.r.x,
      .y = cmd.r.y,
      .width = cmd.r.width,
      .height = cmd.r.height,
  };
  return kRespOkNodata;
}

uint32_t VirtioGpuBackend::HandleResourceAttachBacking(std::span<const uint8_t> req) {
  if (req.size() < sizeof(GpuAttachBackingWire)) {
    return kRespErrInvalidParameter;
  }

  GpuAttachBackingWire cmd{};
  std::memcpy(&cmd, req.data(), sizeof(cmd));

  const auto it = resources_.find(cmd.resource_id);
  if (it == resources_.end()) {
    return kRespErrInvalidResourceId;
  }
  if (cmd.nr_entries > kMaxBackingEntries) {
    return kRespErrOutOfMemory;
  }

  const size_t entries_bytes = static_cast<size_t>(cmd.nr_entries) * sizeof(GpuMemEntryWire);
  if (req.size() - sizeof(GpuAttachBackingWire) < entries_bytes) {
    return kRespErrInvalidParameter;
  }

  std::vector<BackingEntry> backing;
  backing.reserve(cmd.nr_entries);
  const uint8_t* ptr = req.data() + sizeof(GpuAttachBackingWire);
  for (uint32_t i = 0U; i < cmd.nr_entries; ++i) {
    GpuMemEntryWire entry{};
    std::memcpy(&entry, ptr + static_cast<size_t>(i) * sizeof(GpuMemEntryWire), sizeof(entry));
    backing.push_back(BackingEntry{.addr = entry.addr, .length = entry.length});
  }

  it->second.backing = std::move(backing);
  return kRespOkNodata;
}

uint32_t VirtioGpuBackend::HandleResourceDetachBacking(std::span<const uint8_t> req) {
  if (req.size() < sizeof(GpuDetachBackingWire)) {
    return kRespErrInvalidParameter;
  }

  GpuDetachBackingWire cmd{};
  std::memcpy(&cmd, req.data(), sizeof(cmd));

  const auto it = resources_.find(cmd.resource_id);
  if (it == resources_.end()) {
    return kRespErrInvalidResourceId;
  }

  it->second.backing.clear();
  return kRespOkNodata;
}

uint32_t VirtioGpuBackend::HandleTransferToHost2d(std::span<const uint8_t> req,
                                                  const VirtioTransportAccess& transport) {
  if (req.size() < sizeof(GpuTransferToHost2dWire)) {
    return kRespErrInvalidParameter;
  }

  GpuTransferToHost2dWire cmd{};
  std::memcpy(&cmd, req.data(), sizeof(cmd));

  const auto it = resources_.find(cmd.resource_id);
  if (it == resources_.end()) {
    return kRespErrInvalidResourceId;
  }

  Resource2d& res = it->second;
  if (!RectFitsInBounds(cmd.r, res.width, res.height)) {
    return kRespErrInvalidParameter;
  }
  if (cmd.r.width == 0U || cmd.r.height == 0U) {
    return kRespOkNodata;
  }
  if (res.backing.empty()) {
    return kRespErrInvalidParameter;
  }

  const uint64_t row_stride = static_cast<uint64_t>(res.width) * 4ULL;
  const size_t copy_row_bytes = static_cast<size_t>(cmd.r.width) * 4U;
  row_scratch_.resize(copy_row_bytes);

  for (uint32_t row = 0U; row < cmd.r.height; ++row) {
    const uint64_t src_off = cmd.offset + static_cast<uint64_t>(row) * row_stride;
    if (!ReadBackingSlice(res.backing, transport, src_off, row_scratch_.data(), copy_row_bytes)) {
      return kRespErrInvalidParameter;
    }

    const size_t dst_off =
        (static_cast<size_t>(cmd.r.y + row) * static_cast<size_t>(res.width) + cmd.r.x) * 4U;
    ConvertRowToBgrx(res.format, row_scratch_.data(), res.pixels_bgrx.data() + dst_off,
                     cmd.r.width);
  }

  return kRespOkNodata;
}

uint32_t VirtioGpuBackend::HandleResourceFlush(std::span<const uint8_t> req) {
  if (req.size() < sizeof(GpuResourceFlushWire)) {
    return kRespErrInvalidParameter;
  }

  GpuResourceFlushWire cmd{};
  std::memcpy(&cmd, req.data(), sizeof(cmd));

  const auto it = resources_.find(cmd.resource_id);
  if (it == resources_.end()) {
    return kRespErrInvalidResourceId;
  }

  const Resource2d& res = it->second;
  if (!RectFitsInBounds(cmd.r, res.width, res.height)) {
    return kRespErrInvalidParameter;
  }

  if (sink_ == nullptr || cmd.resource_id != scanout_resource_id_ || scanout_rect_.width == 0U ||
      scanout_rect_.height == 0U) {
    return kRespOkNodata;
  }

  // Intersect the flushed rectangle with the active scanout viewport.
  const uint32_t ix0 = std::max(cmd.r.x, scanout_rect_.x);
  const uint32_t iy0 = std::max(cmd.r.y, scanout_rect_.y);
  const uint32_t ix1 = std::min(cmd.r.x + cmd.r.width, scanout_rect_.x + scanout_rect_.width);
  const uint32_t iy1 = std::min(cmd.r.y + cmd.r.height, scanout_rect_.y + scanout_rect_.height);
  if (ix0 >= ix1 || iy0 >= iy1) {
    return kRespOkNodata;
  }

  const uint32_t stride_bytes = res.width * 4U;
  const size_t base_off = (static_cast<size_t>(scanout_rect_.y) * res.width + scanout_rect_.x) * 4U;
  const std::span<const uint8_t> viewport_pixels(res.pixels_bgrx.data() + base_off,
                                                 res.pixels_bgrx.size() - base_off);
  const DisplayRect dirty{
      .x = ix0 - scanout_rect_.x,
      .y = iy0 - scanout_rect_.y,
      .width = ix1 - ix0,
      .height = iy1 - iy0,
  };

  sink_->PresentFrame(scanout_rect_.width, scanout_rect_.height, stride_bytes, viewport_pixels,
                      dirty);
  return kRespOkNodata;
}

void VirtioGpuBackend::ProcessControlQueue(VirtioTransportAccess& transport) {
  VirtqChain chain{};
  chain.descs.reserve(8U);
  bool pushed_any = false;

  while (transport.PopAvail(kQueueControl, chain)) {
    VirtqDescriptorPartition part{};
    if (!chain.Partition(kMaxCtrlRequestBytes, 4096U, part) ||
        !chain.GatherReadable(transport, req_buf_, kMaxCtrlRequestBytes, 0U, part.write_start) ||
        req_buf_.size() < sizeof(CtrlHeader)) {
      if (transport.PushUsed(kQueueControl, chain.head_idx, 0U)) {
        pushed_any = true;
      }
      continue;
    }

    CtrlHeader req_hdr{};
    std::memcpy(&req_hdr, req_buf_.data(), sizeof(req_hdr));

    uint32_t resp_type = kRespErrUnspec;
    resp_buf_.clear();

    switch (req_hdr.type) {
      case kCmdGetDisplayInfo:
        resp_type = HandleGetDisplayInfo(req_hdr, resp_buf_);
        break;

      case kCmdResourceCreate2d:
        resp_type = HandleResourceCreate2d(req_buf_);
        break;

      case kCmdResourceUnref:
        resp_type = HandleResourceUnref(req_buf_);
        break;

      case kCmdSetScanout:
        resp_type = HandleSetScanout(req_buf_);
        break;

      case kCmdResourceAttachBacking:
        resp_type = HandleResourceAttachBacking(req_buf_);
        break;

      case kCmdResourceDetachBacking:
        resp_type = HandleResourceDetachBacking(req_buf_);
        break;

      case kCmdTransferToHost2d:
        resp_type = HandleTransferToHost2d(req_buf_, transport);
        break;

      case kCmdResourceFlush:
        resp_type = HandleResourceFlush(req_buf_);
        break;

      default:
        resp_type = kRespErrUnspec;
        break;
    }

    // Standard 24-byte `virtio_gpu_ctrl_hdr` response for commands without extra payload.
    if (resp_buf_.empty()) {
      resp_buf_.resize(sizeof(CtrlHeader));
      CtrlHeader resp_hdr{};
      resp_hdr.type = resp_type;
      resp_hdr.flags = req_hdr.flags & kFlagFence;
      resp_hdr.fence_id = (resp_hdr.flags & kFlagFence) != 0U ? req_hdr.fence_id : 0ULL;
      std::memcpy(resp_buf_.data(), &resp_hdr, sizeof(resp_hdr));
    }

    size_t written = 0U;
    (void)chain.ScatterWritable(transport, resp_buf_, written, part.write_start);
    if (transport.PushUsed(kQueueControl, chain.head_idx, static_cast<uint32_t>(written))) {
      pushed_any = true;
    }
  }

  if (pushed_any) {
    transport.RaiseUsedIrq();
  }
}

void VirtioGpuBackend::ProcessCursorQueue(VirtioTransportAccess& transport) {
  VirtqChain chain{};
  chain.descs.reserve(4U);
  bool pushed_any = false;

  while (transport.PopAvail(kQueueCursor, chain)) {
    VirtqDescriptorPartition part{};
    size_t written = 0U;

    if (chain.Partition(4096U, 256U, part) && part.total_writable >= sizeof(CtrlHeader)) {
      CtrlHeader req_hdr{};
      if (chain.GatherReadable(transport, req_buf_, 4096U, 0U, part.write_start) &&
          req_buf_.size() >= sizeof(CtrlHeader)) {
        std::memcpy(&req_hdr, req_buf_.data(), sizeof(req_hdr));
      }

      CtrlHeader resp_hdr{};
      resp_hdr.type = kRespOkNodata;
      resp_hdr.flags = req_hdr.flags & kFlagFence;
      resp_hdr.fence_id = (resp_hdr.flags & kFlagFence) != 0U ? req_hdr.fence_id : 0ULL;

      std::array<uint8_t, sizeof(CtrlHeader)> raw{};
      std::memcpy(raw.data(), &resp_hdr, sizeof(resp_hdr));
      (void)chain.ScatterWritable(transport, raw, written, part.write_start);
    }

    if (transport.PushUsed(kQueueCursor, chain.head_idx, static_cast<uint32_t>(written))) {
      pushed_any = true;
    }
  }

  if (pushed_any) {
    transport.RaiseUsedIrq();
  }
}

void VirtioGpuBackend::OnQueueNotify(uint32_t queue_idx, VirtioTransportAccess& transport) {
  if (queue_idx == kQueueControl) {
    ProcessControlQueue(transport);
  } else if (queue_idx == kQueueCursor) {
    ProcessCursorQueue(transport);
  }
}

}  // namespace prism
