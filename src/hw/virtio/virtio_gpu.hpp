#pragma once

// =============================================================================
// hw/virtio/virtio_gpu.hpp — VirtIO 1.2 §5.7 2D Graphics Device Backend
// =============================================================================
//
// Implements a VirtIO 1.2 §5.7 2D GPU peripheral (`DeviceID = 16`, PCI
// `0x1AF4:0x1050`, class `0x038000`) compatible with upstream Linux
// `virtio-gpu.ko` (`CONFIG_DRM_VIRTIO_GPU`, `CONFIG_DRM_FBDEV_EMULATION`,
// `CONFIG_FRAMEBUFFER_CONSOLE`):
//   - Single enabled 2D scanout (`num_scanouts = 1`, `num_capsets = 0`,
//     preferred resolution from `DisplaySink`, defaulting to `1024x768`).
//   - Two split virtqueues:
//       * Queue `0` (`controlq`, `max_size = 64`): 2D resource & scanout cmds
//       * Queue `1` (`cursorq`,  `max_size = 16`): cursor update/move acks
//   - Full 2D command set: `GET_DISPLAY_INFO`, `RESOURCE_CREATE_2D`,
//     `RESOURCE_UNREF`, `SET_SCANOUT`, `RESOURCE_ATTACH_BACKING`,
//     `RESOURCE_DETACH_BACKING`, `TRANSFER_TO_HOST_2D`, `RESOURCE_FLUSH`.
//   - Supports all 8 standard 32-bpp VirtIO-GPU formats, converting pixels
//     into canonical little-endian `B8G8R8X8` (`[B, G, R, X]`) with a zero-copy
//     fast path for `B8G8R8A8_UNORM` and `B8G8R8X8_UNORM`.
//   - Enforces strict host-OOM caps on resource count (`256`), dimensions
//     (`4096x4096`), total resource memory (`128 MiB`), and backing scatter-
//     gather entries (`16384`).
// =============================================================================

#include <cstddef>
#include <cstdint>
#include <span>
#include <unordered_map>
#include <vector>

#include "host/display/display_backend.hpp"
#include "hw/virtio/virtio_transport.hpp"

namespace prism {

// VirtIO 1.2 §5.7 2D GPU device backend driving a pluggable `DisplaySink`.
class VirtioGpuBackend final : public VirtioDeviceBackend {
 public:
  static constexpr uint32_t kDeviceIdGpu = 16U;
  static constexpr uint32_t kQueueControl = 0U;
  static constexpr uint32_t kQueueCursor = 1U;
  static constexpr uint32_t kControlQueueMax = 64U;
  static constexpr uint32_t kCursorQueueMax = 16U;
  static constexpr uint32_t kNumScanouts = 1U;
  static constexpr uint32_t kMaxScanoutsWire = 16U;

  // Device config space offsets (`struct virtio_gpu_config`, 16 bytes).
  static constexpr uint64_t kCfgEventsRead = 0x00ULL;
  static constexpr uint64_t kCfgEventsClear = 0x04ULL;
  static constexpr uint64_t kCfgNumScanouts = 0x08ULL;
  static constexpr uint64_t kCfgNumCapsets = 0x0CULL;

  // Control command & response opcodes (VirtIO 1.2 §5.7.6.7).
  static constexpr uint32_t kCmdGetDisplayInfo = 0x0100U;
  static constexpr uint32_t kCmdResourceCreate2d = 0x0101U;
  static constexpr uint32_t kCmdResourceUnref = 0x0102U;
  static constexpr uint32_t kCmdSetScanout = 0x0103U;
  static constexpr uint32_t kCmdResourceFlush = 0x0104U;
  static constexpr uint32_t kCmdTransferToHost2d = 0x0105U;
  static constexpr uint32_t kCmdResourceAttachBacking = 0x0106U;
  static constexpr uint32_t kCmdResourceDetachBacking = 0x0107U;
  static constexpr uint32_t kCmdUpdateCursor = 0x0300U;
  static constexpr uint32_t kCmdMoveCursor = 0x0301U;

  static constexpr uint32_t kRespOkNodata = 0x1100U;
  static constexpr uint32_t kRespOkDisplayInfo = 0x1101U;
  static constexpr uint32_t kRespErrUnspec = 0x1200U;
  static constexpr uint32_t kRespErrOutOfMemory = 0x1201U;
  static constexpr uint32_t kRespErrInvalidScanoutId = 0x1202U;
  static constexpr uint32_t kRespErrInvalidResourceId = 0x1203U;
  static constexpr uint32_t kRespErrInvalidParameter = 0x1205U;

  static constexpr uint32_t kFlagFence = 1U << 0;

  // Supported 32-bpp `virtio_gpu_formats` (VirtIO 1.2 §5.7.6.7).
  static constexpr uint32_t kFormatB8G8R8A8Unorm = 1U;
  static constexpr uint32_t kFormatB8G8R8X8Unorm = 2U;
  static constexpr uint32_t kFormatA8R8G8B8Unorm = 3U;
  static constexpr uint32_t kFormatX8R8G8B8Unorm = 4U;
  static constexpr uint32_t kFormatR8G8B8A8Unorm = 67U;
  static constexpr uint32_t kFormatX8B8G8R8Unorm = 68U;
  static constexpr uint32_t kFormatA8B8G8R8Unorm = 121U;
  static constexpr uint32_t kFormatR8G8B8X8Unorm = 134U;

  // Defensive host-OOM bounds against malformed or hostile guest commands.
  static constexpr size_t kMaxResources = 256U;
  static constexpr uint32_t kMaxDimension = 4096U;
  static constexpr size_t kMaxTotalResourceBytes = 128U * 1024U * 1024U;
  static constexpr uint32_t kMaxBackingEntries = 16384U;
  static constexpr size_t kMaxCtrlRequestBytes = 512U * 1024U;

  explicit VirtioGpuBackend(DisplaySink* sink = nullptr, uint32_t default_width = 1024U,
                            uint32_t default_height = 768U);

  uint32_t DeviceId() const noexcept override;
  uint64_t DeviceFeatures() const noexcept override;
  std::span<const VirtqueueConfig> QueueConfigs() const noexcept override;
  uint64_t ReadConfig(uint64_t offset, uint8_t size) const override;
  void WriteConfig(uint64_t offset, uint8_t size, uint64_t value) override;
  void OnQueueNotify(uint32_t queue_idx, VirtioTransportAccess& transport) override;
  void OnReset() override;

 private:
  struct BackingEntry {
    uint64_t addr = 0ULL;
    uint32_t length = 0U;
  };

  struct Resource2d {
    uint32_t width = 0U;
    uint32_t height = 0U;
    uint32_t format = kFormatB8G8R8X8Unorm;
    std::vector<uint8_t> pixels_bgrx;
    std::vector<BackingEntry> backing;
  };

  struct CtrlHeader {
    uint32_t type = 0U;
    uint32_t flags = 0U;
    uint64_t fence_id = 0ULL;
    uint32_t ctx_id = 0U;
    uint8_t ring_idx = 0U;
    uint8_t padding[3] = {0U, 0U, 0U};
  };
  static_assert(sizeof(CtrlHeader) == 24U, "virtio_gpu_ctrl_hdr must be 24 bytes");

  void ProcessControlQueue(VirtioTransportAccess& transport);
  void ProcessCursorQueue(VirtioTransportAccess& transport);

  uint32_t HandleGetDisplayInfo(const CtrlHeader& req_hdr, std::vector<uint8_t>& resp_buf) const;
  uint32_t HandleResourceCreate2d(std::span<const uint8_t> req);
  uint32_t HandleResourceUnref(std::span<const uint8_t> req);
  uint32_t HandleSetScanout(std::span<const uint8_t> req);
  uint32_t HandleResourceAttachBacking(std::span<const uint8_t> req);
  uint32_t HandleResourceDetachBacking(std::span<const uint8_t> req);
  uint32_t HandleTransferToHost2d(std::span<const uint8_t> req,
                                  const VirtioTransportAccess& transport);
  uint32_t HandleResourceFlush(std::span<const uint8_t> req);

  static bool IsSupportedFormat(uint32_t format) noexcept;
  static void ConvertRowToBgrx(uint32_t format, const uint8_t* src, uint8_t* dst,
                               uint32_t pixel_count) noexcept;
  static bool ReadBackingSlice(const std::vector<BackingEntry>& backing,
                               const VirtioTransportAccess& transport, uint64_t byte_offset,
                               uint8_t* dst, size_t len);

  DisplaySink* sink_ = nullptr;
  uint32_t display_width_ = 1024U;
  uint32_t display_height_ = 768U;
  uint32_t events_read_ = 0U;

  std::unordered_map<uint32_t, Resource2d> resources_;
  size_t total_resource_bytes_ = 0U;
  uint32_t scanout_resource_id_ = 0U;
  DisplayRect scanout_rect_{};

  // Reusable scratch buffers for controlq processing (guarded by `VirtioTransport::mu_`).
  std::vector<uint8_t> req_buf_;
  std::vector<uint8_t> resp_buf_;
  std::vector<uint8_t> row_scratch_;
};

}  // namespace prism
