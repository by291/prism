// =============================================================================
// tests/unit/test_display.cpp — VirtIO-GPU 2D, VirtIO-Input & VNC Server Tests
// =============================================================================

#include <gtest/gtest.h>

#include <array>
#include <cstdint>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#include "core/virt_map.hpp"
#include "devices/display_backend.hpp"
#include "devices/plic.hpp"
#include "devices/virtio_gpu.hpp"
#include "devices/virtio_input.hpp"
#include "devices/virtio_mmio.hpp"
#include "mmu/address_space.hpp"

namespace {

using prism::AddressSpace;
using prism::DisplayRect;
using prism::DisplaySink;
using prism::InputEvent;
using prism::Plic;
using prism::VirtioGpuBackend;
using prism::VirtioInputBackend;
using prism::VirtioInputKind;
using prism::VirtioMmioDevice;
using prism::VirtioTransport;
using prism::VirtqDesc;

// Deterministic in-memory `DisplaySink` recording presented frames and blanks.
class CaptureDisplaySink final : public DisplaySink {
 public:
  CaptureDisplaySink(uint32_t w, uint32_t h) : pref_w_(w), pref_h_(h) {}

  uint32_t PreferredWidth() const noexcept override { return pref_w_; }
  uint32_t PreferredHeight() const noexcept override { return pref_h_; }

  void PresentFrame(uint32_t fb_width, uint32_t fb_height, uint32_t stride_bytes,
                    std::span<const uint8_t> bgrx_pixels, const DisplayRect& dirty) override {
    ++present_count;
    last_w = fb_width;
    last_h = fb_height;
    last_stride = stride_bytes;
    last_dirty = dirty;
    last_pixels.assign(bgrx_pixels.begin(), bgrx_pixels.end());
  }

  void BlankDisplay() override { ++blank_count; }
  void SetKeyboardCallback(InputEventCallback cb) override { kbd_cb = std::move(cb); }
  void SetPointerCallback(InputEventCallback cb) override { ptr_cb = std::move(cb); }
  void Reset() override { ++reset_count; }

  uint32_t pref_w_ = 640U;
  uint32_t pref_h_ = 480U;
  uint32_t present_count = 0U;
  uint32_t blank_count = 0U;
  uint32_t reset_count = 0U;
  uint32_t last_w = 0U;
  uint32_t last_h = 0U;
  uint32_t last_stride = 0U;
  DisplayRect last_dirty{};
  std::vector<uint8_t> last_pixels;
  InputEventCallback kbd_cb;
  InputEventCallback ptr_cb;
};

void SetupQueue(VirtioMmioDevice& dev, uint32_t qidx, uint32_t qnum, uint64_t desc_pa,
                uint64_t avail_pa, uint64_t used_pa) {
  dev.Write(VirtioMmioDevice::kRegQueueSel, 4U, qidx);
  dev.Write(VirtioMmioDevice::kRegQueueNum, 4U, qnum);
  dev.Write(VirtioMmioDevice::kRegQueueDescLow, 4U, static_cast<uint32_t>(desc_pa));
  dev.Write(VirtioMmioDevice::kRegQueueDescHigh, 4U, static_cast<uint32_t>(desc_pa >> 32));
  dev.Write(VirtioMmioDevice::kRegQueueDriverLow, 4U, static_cast<uint32_t>(avail_pa));
  dev.Write(VirtioMmioDevice::kRegQueueDriverHigh, 4U, static_cast<uint32_t>(avail_pa >> 32));
  dev.Write(VirtioMmioDevice::kRegQueueDeviceLow, 4U, static_cast<uint32_t>(used_pa));
  dev.Write(VirtioMmioDevice::kRegQueueDeviceHigh, 4U, static_cast<uint32_t>(used_pa >> 32));
  dev.Write(VirtioMmioDevice::kRegQueueReady, 4U, 1U);
  dev.Write(VirtioMmioDevice::kRegStatus, 4U, VirtioMmioDevice::kStatusDriverOk);
}

TEST(VirtioGpuTest, DisplayInfoResource2dScatterTransferFlushFormatsCursorAndCaps) {
  namespace vm = prism::virt_map;
  AddressSpace bus(vm::kDramBase, 4ULL * 1024ULL * 1024ULL);
  Plic plic(/*num_harts=*/1U, {}, vm::kPlicNumSources);
  CaptureDisplaySink sink(800U, 600U);

  VirtioMmioDevice dev(bus, plic, 5U, std::make_unique<VirtioGpuBackend>(&sink));

  EXPECT_EQ(dev.DeviceId(), VirtioGpuBackend::kDeviceIdGpu);
  EXPECT_EQ(dev.Read(VirtioMmioDevice::kRegConfigBase + VirtioGpuBackend::kCfgNumScanouts, 4U), 1U);
  EXPECT_EQ(dev.Read(VirtioMmioDevice::kRegConfigBase + VirtioGpuBackend::kCfgNumCapsets, 4U), 0U);

  constexpr uint64_t kCtrlDesc = vm::kDramBase + 0x1000ULL;
  constexpr uint64_t kCtrlAvail = vm::kDramBase + 0x2000ULL;
  constexpr uint64_t kCtrlUsed = vm::kDramBase + 0x3000ULL;
  constexpr uint64_t kCurDesc = vm::kDramBase + 0x4000ULL;
  constexpr uint64_t kCurAvail = vm::kDramBase + 0x5000ULL;
  constexpr uint64_t kCurUsed = vm::kDramBase + 0x6000ULL;
  constexpr uint64_t kReqPa = vm::kDramBase + 0x10000ULL;
  constexpr uint64_t kRespPa = vm::kDramBase + 0x20000ULL;

  SetupQueue(dev, VirtioGpuBackend::kQueueControl, 16U, kCtrlDesc, kCtrlAvail, kCtrlUsed);
  SetupQueue(dev, VirtioGpuBackend::kQueueCursor, 8U, kCurDesc, kCurAvail, kCurUsed);

  uint16_t avail_idx = 0U;
  auto submit_ctrl = [&](std::span<const uint8_t> req, uint32_t resp_cap) -> std::vector<uint8_t> {
    std::memcpy(bus.DramHostPtr(kReqPa, req.size()), req.data(), req.size());
    std::memset(bus.DramHostPtr(kRespPa, resp_cap), 0, resp_cap);

    const std::array<VirtqDesc, 2> descs = {{
        {kReqPa, static_cast<uint32_t>(req.size()), VirtqDesc::kFlagNext, 1U},
        {kRespPa, resp_cap, VirtqDesc::kFlagWrite, 0U},
    }};
    std::memcpy(bus.DramHostPtr(kCtrlDesc, sizeof(descs)), descs.data(), sizeof(descs));

    const uint16_t slot = static_cast<uint16_t>(avail_idx % 16U);
    const uint16_t head = 0U;
    std::memcpy(bus.DramHostPtr(kCtrlAvail + 4ULL + slot * 2ULL, 2U), &head, 2U);
    ++avail_idx;
    std::memcpy(bus.DramHostPtr(kCtrlAvail + 2ULL, 2U), &avail_idx, 2U);

    dev.Write(VirtioMmioDevice::kRegQueueNotify, 4U, VirtioGpuBackend::kQueueControl);

    std::vector<uint8_t> out(resp_cap, 0U);
    std::memcpy(out.data(), bus.DramHostPtr(kRespPa, resp_cap), resp_cap);
    return out;
  };

  auto read_u32 = [](const std::vector<uint8_t>& buf, size_t off) {
    uint32_t v = 0U;
    std::memcpy(&v, buf.data() + off, 4U);
    return v;
  };
  auto read_u64 = [](const std::vector<uint8_t>& buf, size_t off) {
    uint64_t v = 0ULL;
    std::memcpy(&v, buf.data() + off, 8U);
    return v;
  };
  auto put_u32 = [](std::vector<uint8_t>& buf, size_t off, uint32_t v) {
    std::memcpy(buf.data() + off, &v, 4U);
  };
  auto put_u64 = [](std::vector<uint8_t>& buf, size_t off, uint64_t v) {
    std::memcpy(buf.data() + off, &v, 8U);
  };

  // 1. `GET_DISPLAY_INFO` with fence flag echoes fence_id and reports 800x600 enabled.
  {
    std::vector<uint8_t> req(24U, 0U);
    put_u32(req, 0U, VirtioGpuBackend::kCmdGetDisplayInfo);
    put_u32(req, 4U, VirtioGpuBackend::kFlagFence);
    put_u64(req, 8U, 0x1234'5678'9ABC'DEF0ULL);
    const auto resp = submit_ctrl(req, 408U);
    EXPECT_EQ(read_u32(resp, 0U), VirtioGpuBackend::kRespOkDisplayInfo);
    EXPECT_EQ(read_u32(resp, 4U), VirtioGpuBackend::kFlagFence);
    EXPECT_EQ(read_u64(resp, 8U), 0x1234'5678'9ABC'DEF0ULL);
    EXPECT_EQ(read_u32(resp, 24U + 8U), 800U);   // pmodes[0].r.width
    EXPECT_EQ(read_u32(resp, 24U + 12U), 600U);  // pmodes[0].r.height
    EXPECT_EQ(read_u32(resp, 24U + 16U), 1U);    // pmodes[0].enabled
  }

  // 2. Create 4x2 `R8G8B8A8` resource (tests format conversion to canonical `B8G8R8X8`).
  {
    std::vector<uint8_t> req(40U, 0U);
    put_u32(req, 0U, VirtioGpuBackend::kCmdResourceCreate2d);
    put_u32(req, 24U, 7U);                                      // resource_id
    put_u32(req, 28U, VirtioGpuBackend::kFormatR8G8B8A8Unorm);  // `[R, G, B, A]`
    put_u32(req, 32U, 4U);                                      // width
    put_u32(req, 36U, 2U);                                      // height
    const auto resp = submit_ctrl(req, 24U);
    EXPECT_EQ(read_u32(resp, 0U), VirtioGpuBackend::kRespOkNodata);
  }

  // 3. Attach 2-segment split backing memory (16 bytes each = 1 row per segment).
  constexpr uint64_t kRow0Pa = vm::kDramBase + 0x30000ULL;
  constexpr uint64_t kRow1Pa = vm::kDramBase + 0x31000ULL;
  // Row 0: `[R=0xAA, G=0xBB, B=0xCC, A=0xFF]` repeated; Row 1: `[R=0x11, G=0x22, B=0x33, A=0xFF]`.
  for (uint32_t x = 0U; x < 4U; ++x) {
    const std::array<uint8_t, 4> p0 = {0xAAU, 0xBBU, 0xCCU, 0xFFU};
    const std::array<uint8_t, 4> p1 = {0x11U, 0x22U, 0x33U, 0xFFU};
    std::memcpy(bus.DramHostPtr(kRow0Pa + x * 4ULL, 4U), p0.data(), 4U);
    std::memcpy(bus.DramHostPtr(kRow1Pa + x * 4ULL, 4U), p1.data(), 4U);
  }

  {
    std::vector<uint8_t> req(32U + 2U * 16U, 0U);
    put_u32(req, 0U, VirtioGpuBackend::kCmdResourceAttachBacking);
    put_u32(req, 24U, 7U);  // resource_id
    put_u32(req, 28U, 2U);  // nr_entries
    put_u64(req, 32U, kRow0Pa);
    put_u32(req, 40U, 16U);
    put_u64(req, 48U, kRow1Pa);
    put_u32(req, 56U, 16U);
    const auto resp = submit_ctrl(req, 24U);
    EXPECT_EQ(read_u32(resp, 0U), VirtioGpuBackend::kRespOkNodata);
  }

  // 4. `TRANSFER_TO_HOST_2D`, `SET_SCANOUT`, and `RESOURCE_FLUSH`.
  {
    std::vector<uint8_t> req(56U, 0U);
    put_u32(req, 0U, VirtioGpuBackend::kCmdTransferToHost2d);
    put_u32(req, 24U + 8U, 4U);   // r.width
    put_u32(req, 24U + 12U, 2U);  // r.height
    put_u64(req, 40U, 0ULL);      // offset
    put_u32(req, 48U, 7U);        // resource_id
    const auto resp = submit_ctrl(req, 24U);
    EXPECT_EQ(read_u32(resp, 0U), VirtioGpuBackend::kRespOkNodata);
  }

  {
    std::vector<uint8_t> req(48U, 0U);
    put_u32(req, 0U, VirtioGpuBackend::kCmdSetScanout);
    put_u32(req, 24U + 8U, 4U);
    put_u32(req, 24U + 12U, 2U);
    put_u32(req, 40U, 0U);  // scanout_id
    put_u32(req, 44U, 7U);  // resource_id
    const auto resp = submit_ctrl(req, 24U);
    EXPECT_EQ(read_u32(resp, 0U), VirtioGpuBackend::kRespOkNodata);
  }

  {
    std::vector<uint8_t> req(48U, 0U);
    put_u32(req, 0U, VirtioGpuBackend::kCmdResourceFlush);
    put_u32(req, 24U + 0U, 1U);   // dirty x = 1
    put_u32(req, 24U + 4U, 0U);   // dirty y = 0
    put_u32(req, 24U + 8U, 2U);   // dirty w = 2
    put_u32(req, 24U + 12U, 2U);  // dirty h = 2
    put_u32(req, 40U, 7U);        // resource_id
    const auto resp = submit_ctrl(req, 24U);
    EXPECT_EQ(read_u32(resp, 0U), VirtioGpuBackend::kRespOkNodata);
  }

  ASSERT_EQ(sink.present_count, 1U);
  EXPECT_EQ(sink.last_w, 4U);
  EXPECT_EQ(sink.last_h, 2U);
  EXPECT_EQ(sink.last_dirty.x, 1U);
  EXPECT_EQ(sink.last_dirty.width, 2U);
  ASSERT_EQ(sink.last_pixels.size(), 32U);
  // Converted from `R8G8B8A8` `[0xAA, 0xBB, 0xCC, 0xFF]` -> canonical `B8G8R8X8` `[0xCC, 0xBB,
  // 0xAA, 0xFF]`.
  EXPECT_EQ(sink.last_pixels[0], 0xCCU);
  EXPECT_EQ(sink.last_pixels[1], 0xBBU);
  EXPECT_EQ(sink.last_pixels[2], 0xAAU);
  EXPECT_EQ(sink.last_pixels[16], 0x33U);
  EXPECT_EQ(sink.last_pixels[17], 0x22U);
  EXPECT_EQ(sink.last_pixels[18], 0x11U);

  // 5. Defensive rejections: invalid scanout ID & oversized resource dimensions.
  {
    std::vector<uint8_t> req(48U, 0U);
    put_u32(req, 0U, VirtioGpuBackend::kCmdSetScanout);
    put_u32(req, 40U, 1U);  // scanout_id = 1 (out of range)
    put_u32(req, 44U, 7U);
    EXPECT_EQ(read_u32(submit_ctrl(req, 24U), 0U), VirtioGpuBackend::kRespErrInvalidScanoutId);
  }
  {
    std::vector<uint8_t> req(40U, 0U);
    put_u32(req, 0U, VirtioGpuBackend::kCmdResourceCreate2d);
    put_u32(req, 24U, 99U);
    put_u32(req, 28U, VirtioGpuBackend::kFormatB8G8R8X8Unorm);
    put_u32(req, 32U, VirtioGpuBackend::kMaxDimension + 1U);
    put_u32(req, 36U, 16U);
    EXPECT_EQ(read_u32(submit_ctrl(req, 24U), 0U), VirtioGpuBackend::kRespErrInvalidParameter);
  }

  // 6. Cursor queue acknowledges `UPDATE_CURSOR` with fence preserved.
  {
    std::vector<uint8_t> cur_req(56U, 0U);
    put_u32(cur_req, 0U, VirtioGpuBackend::kCmdUpdateCursor);
    put_u32(cur_req, 4U, VirtioGpuBackend::kFlagFence);
    put_u64(cur_req, 8U, 42ULL);
    std::memcpy(bus.DramHostPtr(kReqPa, cur_req.size()), cur_req.data(), cur_req.size());
    std::memset(bus.DramHostPtr(kRespPa, 24U), 0, 24U);

    const std::array<VirtqDesc, 2> descs = {{
        {kReqPa, static_cast<uint32_t>(cur_req.size()), VirtqDesc::kFlagNext, 1U},
        {kRespPa, 24U, VirtqDesc::kFlagWrite, 0U},
    }};
    std::memcpy(bus.DramHostPtr(kCurDesc, sizeof(descs)), descs.data(), sizeof(descs));
    const uint16_t head = 0U;
    const uint16_t idx = 1U;
    std::memcpy(bus.DramHostPtr(kCurAvail + 4ULL, 2U), &head, 2U);
    std::memcpy(bus.DramHostPtr(kCurAvail + 2ULL, 2U), &idx, 2U);
    dev.Write(VirtioMmioDevice::kRegQueueNotify, 4U, VirtioGpuBackend::kQueueCursor);

    std::vector<uint8_t> resp(24U, 0U);
    std::memcpy(resp.data(), bus.DramHostPtr(kRespPa, 24U), 24U);
    EXPECT_EQ(read_u32(resp, 0U), VirtioGpuBackend::kRespOkNodata);
    EXPECT_EQ(read_u64(resp, 8U), 42ULL);
  }

  // 7. `Reset()` frees resources and blanks the display.
  dev.Reset();
  EXPECT_GE(sink.blank_count, 1U);
}

TEST(VirtioInputTest, KeyboardAndTabletConfigSpaceAndEventQueueDelivery) {
  namespace vm = prism::virt_map;
  AddressSpace bus(vm::kDramBase, 4ULL * 1024ULL * 1024ULL);
  Plic plic(/*num_harts=*/1U, {}, vm::kPlicNumSources);

  // 1. Verify Keyboard config queries (`ID_NAME`, `EV_BITS` for `EV_KEY`) & event delivery.
  auto kbd_owned = std::make_unique<VirtioInputBackend>(VirtioInputKind::KEYBOARD);
  VirtioInputBackend* kbd = kbd_owned.get();
  VirtioMmioDevice kbd_dev(bus, plic, 6U, std::move(kbd_owned));

  EXPECT_EQ(kbd_dev.DeviceId(), VirtioInputBackend::kDeviceIdInput);
  kbd_dev.Write(VirtioMmioDevice::kRegConfigBase + 0ULL, 1U, VirtioInputBackend::kCfgIdName);
  const uint64_t name_len = kbd_dev.Read(VirtioMmioDevice::kRegConfigBase + 2ULL, 1U);
  EXPECT_GT(name_len, 0ULL);

  kbd_dev.Write(VirtioMmioDevice::kRegConfigBase + 0ULL, 1U, VirtioInputBackend::kCfgEvBits);
  kbd_dev.Write(VirtioMmioDevice::kRegConfigBase + 1ULL, 1U, VirtioInputBackend::kEvKey);
  const uint64_t key_bits_len = kbd_dev.Read(VirtioMmioDevice::kRegConfigBase + 2ULL, 1U);
  EXPECT_EQ(key_bits_len, 16U);  // Covers bits 1..127.

  constexpr uint64_t kDescPa = vm::kDramBase + 0x1000ULL;
  constexpr uint64_t kAvailPa = vm::kDramBase + 0x2000ULL;
  constexpr uint64_t kUsedPa = vm::kDramBase + 0x3000ULL;
  constexpr uint64_t kEvBufPa = vm::kDramBase + 0x4000ULL;
  SetupQueue(kbd_dev, VirtioInputBackend::kQueueEvent, 8U, kDescPa, kAvailPa, kUsedPa);

  // Post 2 writable 8-byte event buffers into `eventq`.
  const std::array<VirtqDesc, 2> descs = {{
      {kEvBufPa + 0ULL, 8U, VirtqDesc::kFlagWrite, 0U},
      {kEvBufPa + 8ULL, 8U, VirtqDesc::kFlagWrite, 0U},
  }};
  std::memcpy(bus.DramHostPtr(kDescPa, sizeof(descs)), descs.data(), sizeof(descs));
  const std::array<uint16_t, 2> ring = {0U, 1U};
  const uint16_t avail_idx = 2U;
  std::memcpy(bus.DramHostPtr(kAvailPa + 4ULL, sizeof(ring)), ring.data(), sizeof(ring));
  std::memcpy(bus.DramHostPtr(kAvailPa + 2ULL, 2U), &avail_idx, 2U);

  const std::array<InputEvent, 2> batch = {{
      InputEvent{.type = VirtioInputBackend::kEvKey, .code = 30U, .value = 1U},  // KEY_A down
      InputEvent{.type = VirtioInputBackend::kEvSyn, .code = 0U, .value = 0U},
  }};
  kbd_dev.WithLockedAccess(
      [&](prism::VirtioTransportAccess& access) { kbd->PushEvents(batch, access); });

  uint16_t used_idx = 0U;
  std::memcpy(&used_idx, bus.DramHostPtr(kUsedPa + 2ULL, 2U), 2U);
  EXPECT_EQ(used_idx, 2U);

  InputEvent got0{};
  InputEvent got1{};
  std::memcpy(&got0, bus.DramHostPtr(kEvBufPa + 0ULL, 8U), 8U);
  std::memcpy(&got1, bus.DramHostPtr(kEvBufPa + 8ULL, 8U), 8U);
  EXPECT_EQ(got0.type, VirtioInputBackend::kEvKey);
  EXPECT_EQ(got0.code, 30U);
  EXPECT_EQ(got0.value, 1U);
  EXPECT_EQ(got1.type, VirtioInputBackend::kEvSyn);

  // 2. Verify Tablet config queries (`EV_ABS` + `ABS_INFO` `0..32767`).
  VirtioMmioDevice tab_dev(bus, plic, 7U,
                           std::make_unique<VirtioInputBackend>(VirtioInputKind::TABLET));
  tab_dev.Write(VirtioMmioDevice::kRegConfigBase + 0ULL, 1U, VirtioInputBackend::kCfgAbsInfo);
  tab_dev.Write(VirtioMmioDevice::kRegConfigBase + 1ULL, 1U, VirtioInputBackend::kAbsX);
  EXPECT_EQ(tab_dev.Read(VirtioMmioDevice::kRegConfigBase + 2ULL, 1U), 20U);
  EXPECT_EQ(tab_dev.Read(VirtioMmioDevice::kRegConfigBase + 8ULL, 4U), 0U);
  EXPECT_EQ(tab_dev.Read(VirtioMmioDevice::kRegConfigBase + 12ULL, 4U),
            VirtioInputBackend::kTabletAbsMax);
}

}  // namespace
