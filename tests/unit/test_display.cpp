// =============================================================================
// tests/unit/test_display.cpp — VirtIO-GPU 2D, VirtIO-Input & VNC Server Tests
// =============================================================================

#include <arpa/inet.h>
#include <gtest/gtest.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <unistd.h>

#include <array>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include "core/mmu/address_space.hpp"
#include "host/display/display_backend.hpp"
#include "host/display/vnc_auth.hpp"
#include "host/display/vnc_config.hpp"
#include "host/display/vnc_keymap.hpp"
#include "host/display/vnc_server.hpp"
#include "host/io/io_event_loop.hpp"
#include "hw/intc/plic.hpp"
#include "hw/virtio/virtio_gpu.hpp"
#include "hw/virtio/virtio_input.hpp"
#include "hw/virtio/virtio_mmio.hpp"
#include "machine/boards/virt/virt_map.hpp"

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

// =============================================================================
// Layer 3 VNC Configuration, Keymap & RFB 3.8 Server Tests
// =============================================================================

uint16_t ReadBe16(const uint8_t* p) {
  return static_cast<uint16_t>((static_cast<uint16_t>(p[0]) << 8U) | p[1]);
}

uint32_t ReadBe32(const uint8_t* p) {
  return (static_cast<uint32_t>(p[0]) << 24U) | (static_cast<uint32_t>(p[1]) << 16U) |
         (static_cast<uint32_t>(p[2]) << 8U) | static_cast<uint32_t>(p[3]);
}

void AppendBe16(std::vector<uint8_t>& out, uint16_t v) {
  out.push_back(static_cast<uint8_t>((v >> 8U) & 0xFFU));
  out.push_back(static_cast<uint8_t>(v & 0xFFU));
}

void AppendBe32(std::vector<uint8_t>& out, uint32_t v) {
  out.push_back(static_cast<uint8_t>((v >> 24U) & 0xFFU));
  out.push_back(static_cast<uint8_t>((v >> 16U) & 0xFFU));
  out.push_back(static_cast<uint8_t>((v >> 8U) & 0xFFU));
  out.push_back(static_cast<uint8_t>(v & 0xFFU));
}

// Minimal blocking TCP helper with a 5s socket timeout for loopback RFB tests.
class TestTcpClient {
 public:
  TestTcpClient() = default;
  ~TestTcpClient() { Close(); }

  TestTcpClient(const TestTcpClient&) = delete;
  TestTcpClient& operator=(const TestTcpClient&) = delete;

  bool Connect(uint16_t port) {
    fd_ = ::socket(AF_INET, SOCK_STREAM, 0);
    if (fd_ < 0)
      return false;

    timeval tv{};
    tv.tv_sec = 5;
    tv.tv_usec = 0;
    (void)::setsockopt(fd_, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    (void)::setsockopt(fd_, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(port);
    ::inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr);
    if (::connect(fd_, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
      Close();
      return false;
    }
    return true;
  }

  void Close() {
    if (fd_ >= 0) {
      ::close(fd_);
      fd_ = -1;
    }
  }

  bool SendAll(const void* data, size_t len) {
    const auto* p = static_cast<const uint8_t*>(data);
    size_t sent = 0U;
    while (sent < len) {
      const ssize_t n = ::send(fd_, p + sent, len - sent, 0);
      if (n <= 0)
        return false;
      sent += static_cast<size_t>(n);
    }
    return true;
  }

  bool RecvExact(void* data, size_t len) {
    auto* p = static_cast<uint8_t*>(data);
    size_t got = 0U;
    while (got < len) {
      const ssize_t n = ::recv(fd_, p + got, len - got, 0);
      if (n <= 0)
        return false;
      got += static_cast<size_t>(n);
    }
    return true;
  }

  bool DoRfb38Handshake(uint16_t& out_w, uint16_t& out_h, std::string* err = nullptr) {
    auto fail = [&](const char* step) {
      if (err != nullptr) {
        *err = std::string(step) + " errno=" + std::to_string(errno);
      }
      return false;
    };
    std::array<char, 12> banner{};
    if (!RecvExact(banner.data(), banner.size()))
      return fail("recv_banner");
    if (std::string_view(banner.data(), banner.size()) != "RFB 003.008\n")
      return fail("bad_banner");
    if (!SendAll("RFB 003.008\n", 12U))
      return fail("send_banner");

    std::array<uint8_t, 2> sec{};
    if (!RecvExact(sec.data(), sec.size()))
      return fail("recv_sec");
    if (sec[0] != 1U || sec[1] != 1U)
      return fail("bad_sec");
    const uint8_t chosen = 1U;
    if (!SendAll(&chosen, 1U))
      return fail("send_sec");

    std::array<uint8_t, 4> sec_res{};
    if (!RecvExact(sec_res.data(), sec_res.size()))
      return fail("recv_sec_res");
    if (ReadBe32(sec_res.data()) != 0U)
      return fail("bad_sec_res");

    const uint8_t shared = 1U;
    if (!SendAll(&shared, 1U))
      return fail("send_client_init");

    std::array<uint8_t, 24> init{};
    if (!RecvExact(init.data(), init.size()))
      return fail("recv_server_init");
    out_w = ReadBe16(init.data() + 0U);
    out_h = ReadBe16(init.data() + 2U);
    const uint32_t name_len = ReadBe32(init.data() + 20U);
    std::string name(name_len, '\0');
    if (name_len > 0U && !RecvExact(name.data(), name_len))
      return fail("recv_name");
    if (name != "prism-rv")
      return fail("bad_name");
    return true;
  }

 private:
  int fd_ = -1;
};

TEST(VncServerTest, ConfigAndKeymapParsing) {
  auto c1 = prism::ParseVncOption("5900");
  ASSERT_TRUE(c1.IsOk());
  EXPECT_EQ(c1.Value().bind_host, "127.0.0.1");
  EXPECT_EQ(c1.Value().port, 5900U);

  auto c2 = prism::ParseVncOption(":0");
  ASSERT_TRUE(c2.IsOk());
  EXPECT_EQ(c2.Value().bind_host, "127.0.0.1");
  EXPECT_EQ(c2.Value().port, 0U);

  auto c3 = prism::ParseVncOption("0.0.0.0:5901");
  ASSERT_TRUE(c3.IsOk());
  EXPECT_EQ(c3.Value().bind_host, "0.0.0.0");
  EXPECT_EQ(c3.Value().port, 5901U);
  EXPECT_TRUE(c3.Value().password.empty());

  auto c4 = prism::ParseVncOption("5901,password=prism");
  ASSERT_TRUE(c4.IsOk());
  EXPECT_EQ(c4.Value().bind_host, "127.0.0.1");
  EXPECT_EQ(c4.Value().port, 5901U);
  EXPECT_EQ(c4.Value().password, "prism");

  auto c5 = prism::ParseVncOption("0.0.0.0:5902,password=secret12");
  ASSERT_TRUE(c5.IsOk());
  EXPECT_EQ(c5.Value().bind_host, "0.0.0.0");
  EXPECT_EQ(c5.Value().port, 5902U);
  EXPECT_EQ(c5.Value().password, "secret12");

  EXPECT_FALSE(prism::ParseVncOption("").IsOk());
  EXPECT_FALSE(prism::ParseVncOption("99999").IsOk());
  EXPECT_FALSE(prism::ParseVncOption("127.0.0.1:abc").IsOk());
  EXPECT_FALSE(prism::ParseVncOption("5901,password=").IsOk());
  EXPECT_FALSE(prism::ParseVncOption("5901,unknown=1").IsOk());

  uint32_t w = 0U;
  uint32_t h = 0U;
  EXPECT_TRUE(prism::ParseDisplayResolution("800x600", w, h).IsOk());
  EXPECT_EQ(w, 800U);
  EXPECT_EQ(h, 600U);
  EXPECT_FALSE(prism::ParseDisplayResolution("801x600", w, h).IsOk());    // Odd width.
  EXPECT_FALSE(prism::ParseDisplayResolution("100x100", w, h).IsOk());    // Below min.
  EXPECT_FALSE(prism::ParseDisplayResolution("4096x2160", w, h).IsOk());  // Above max.

  EXPECT_EQ(prism::KeysymToLinuxKeycode('a'), 30U);
  EXPECT_EQ(prism::KeysymToLinuxKeycode('A'), 30U);
  EXPECT_EQ(prism::KeysymToLinuxKeycode(0xFF0DU), 28U);   // Return -> KEY_ENTER
  EXPECT_EQ(prism::KeysymToLinuxKeycode(0xFF1BU), 1U);    // Escape -> KEY_ESC
  EXPECT_EQ(prism::KeysymToLinuxKeycode(0xFF52U), 103U);  // Up -> KEY_UP
  EXPECT_EQ(prism::KeysymToLinuxKeycode(0xFFE1U), 42U);   // Shift_L -> KEY_LEFTSHIFT
  EXPECT_EQ(prism::KeysymToLinuxKeycode(0xFE20U), 15U);   // ISO_Left_Tab -> KEY_TAB
  EXPECT_EQ(prism::KeysymToLinuxKeycode(0xFFE7U), 125U);  // Meta_L -> KEY_LEFTMETA
  EXPECT_EQ(prism::KeysymToLinuxKeycode(0x123456U), 0U);  // Unmapped
}

TEST(VncServerTest, HandshakePixelFormatsDesktopSizeInputAndWarmReset) {
  prism::VncConfig cfg{};
  cfg.bind_host = "127.0.0.1";
  cfg.port = 0U;
  cfg.width = 320U;
  cfg.height = 200U;

  // Declare `loop` before `vnc` so stack unwinding on any early assertion
  // destroys `vnc` (calling `DetachFromEventLoop()`) before `~IoEventLoop()`.
  auto loop_res = prism::IoEventLoop::Create();
  ASSERT_TRUE(loop_res.IsOk()) << loop_res.GetStatus().Message();
  auto loop = std::move(loop_res.Value());

  auto vnc_res = prism::VncServer::Create(cfg);
  ASSERT_TRUE(vnc_res.IsOk()) << vnc_res.GetStatus().Message();
  auto vnc = std::move(vnc_res.Value());
  const uint16_t port = vnc->BoundPort();
  ASSERT_NE(port, 0U);

  std::mutex ev_mu;
  std::condition_variable ev_cv;
  std::vector<InputEvent> kbd_events;
  std::vector<InputEvent> ptr_events;

  vnc->SetKeyboardCallback([&](std::span<const InputEvent> evs) {
    std::lock_guard<std::mutex> lock(ev_mu);
    kbd_events.insert(kbd_events.end(), evs.begin(), evs.end());
    ev_cv.notify_all();
  });
  vnc->SetPointerCallback([&](std::span<const InputEvent> evs) {
    std::lock_guard<std::mutex> lock(ev_mu);
    ptr_events.insert(ptr_events.end(), evs.begin(), evs.end());
    ev_cv.notify_all();
  });

  vnc->AttachToEventLoop(*loop);
  ASSERT_TRUE(loop->Start().IsOk());

  TestTcpClient client;
  ASSERT_TRUE(client.Connect(port));
  uint16_t init_w = 0U;
  uint16_t init_h = 0U;
  ASSERT_TRUE(client.DoRfb38Handshake(init_w, init_h));
  EXPECT_EQ(init_w, 320U);
  EXPECT_EQ(init_h, 200U);

  // Advertise Raw (0) and DesktopSize (-223).
  std::vector<uint8_t> enc_msg = {2U, 0U};
  AppendBe16(enc_msg, 2U);
  AppendBe32(enc_msg, 0U);
  AppendBe32(enc_msg, static_cast<uint32_t>(-223));
  ASSERT_TRUE(client.SendAll(enc_msg.data(), enc_msg.size()));

  // Drain the initial full-screen blank framebuffer first (standard RFB viewer flow).
  std::vector<uint8_t> init_req = {3U, 0U};
  AppendBe16(init_req, 0U);
  AppendBe16(init_req, 0U);
  AppendBe16(init_req, 320U);
  AppendBe16(init_req, 200U);
  ASSERT_TRUE(client.SendAll(init_req.data(), init_req.size()));

  std::array<uint8_t, 4> upd_hdr{};
  std::array<uint8_t, 12> rect_hdr{};
  ASSERT_TRUE(client.RecvExact(upd_hdr.data(), upd_hdr.size()));
  EXPECT_EQ(upd_hdr[0], 0U);
  EXPECT_EQ(ReadBe16(upd_hdr.data() + 2U), 1U);
  ASSERT_TRUE(client.RecvExact(rect_hdr.data(), rect_hdr.size()));
  EXPECT_EQ(ReadBe16(rect_hdr.data() + 4U), 320U);
  EXPECT_EQ(ReadBe16(rect_hdr.data() + 6U), 200U);
  std::vector<uint8_t> init_pixels(320U * 200U * 4U, 0U);
  ASSERT_TRUE(client.RecvExact(init_pixels.data(), init_pixels.size()));

  // Present a 320x200 BGRX frame with a red pixel at (10, 20) inside dirty rect (8, 16, 16, 16).
  std::vector<uint8_t> fb(320U * 200U * 4U, 0U);
  const size_t red_off = (20U * 320U + 10U) * 4U;
  fb[red_off + 0U] = 0x00U;  // B
  fb[red_off + 1U] = 0x00U;  // G
  fb[red_off + 2U] = 0xFFU;  // R
  fb[red_off + 3U] = 0x00U;  // X
  vnc->PresentFrame(320U, 200U, 320U * 4U, fb, DisplayRect{8U, 16U, 16U, 16U});

  // Request an incremental update -> should receive ONLY the 16x16 dirty rectangle in native BGRX.
  std::vector<uint8_t> fb_req = {3U, 1U};
  AppendBe16(fb_req, 0U);
  AppendBe16(fb_req, 0U);
  AppendBe16(fb_req, 320U);
  AppendBe16(fb_req, 200U);
  ASSERT_TRUE(client.SendAll(fb_req.data(), fb_req.size()));

  ASSERT_TRUE(client.RecvExact(upd_hdr.data(), upd_hdr.size()));
  EXPECT_EQ(upd_hdr[0], 0U);
  EXPECT_EQ(ReadBe16(upd_hdr.data() + 2U), 1U);

  ASSERT_TRUE(client.RecvExact(rect_hdr.data(), rect_hdr.size()));
  EXPECT_EQ(ReadBe16(rect_hdr.data() + 0U), 8U);
  EXPECT_EQ(ReadBe16(rect_hdr.data() + 2U), 16U);
  EXPECT_EQ(ReadBe16(rect_hdr.data() + 4U), 16U);
  EXPECT_EQ(ReadBe16(rect_hdr.data() + 6U), 16U);
  EXPECT_EQ(ReadBe32(rect_hdr.data() + 8U), 0U);

  std::vector<uint8_t> raw_rect(16U * 16U * 4U, 0U);
  ASSERT_TRUE(client.RecvExact(raw_rect.data(), raw_rect.size()));
  const size_t local_off = ((20U - 16U) * 16U + (10U - 8U)) * 4U;
  EXPECT_EQ(raw_rect[local_off + 0U], 0x00U);
  EXPECT_EQ(raw_rect[local_off + 1U], 0x00U);
  EXPECT_EQ(raw_rect[local_off + 2U], 0xFFU);

  // Switch client format to 16-bpp little-endian RGB565 and fetch pixel (10, 20).
  std::vector<uint8_t> set_pf = {
      0U,  0U, 0U, 0U,      // SetPixelFormat + 3-byte pad
      16U,                  // bits-per-pixel
      16U,                  // depth
      0U,                   // little-endian
      1U,                   // true-color
  };
  AppendBe16(set_pf, 31U);  // red-max
  AppendBe16(set_pf, 63U);  // green-max
  AppendBe16(set_pf, 31U);  // blue-max
  set_pf.push_back(11U);    // red-shift
  set_pf.push_back(5U);     // green-shift
  set_pf.push_back(0U);     // blue-shift
  set_pf.push_back(0U);
  set_pf.push_back(0U);
  set_pf.push_back(0U);
  ASSERT_TRUE(client.SendAll(set_pf.data(), set_pf.size()));

  std::vector<uint8_t> px_req = {3U, 0U};  // non-incremental
  AppendBe16(px_req, 10U);
  AppendBe16(px_req, 20U);
  AppendBe16(px_req, 1U);
  AppendBe16(px_req, 1U);
  ASSERT_TRUE(client.SendAll(px_req.data(), px_req.size()));

  ASSERT_TRUE(client.RecvExact(upd_hdr.data(), upd_hdr.size()));
  ASSERT_TRUE(client.RecvExact(rect_hdr.data(), rect_hdr.size()));
  std::array<uint8_t, 2> rgb565{};
  ASSERT_TRUE(client.RecvExact(rgb565.data(), rgb565.size()));
  // Pure red in LE RGB565 is `0xF800` -> bytes `[0x00, 0xF8]`.
  EXPECT_EQ(rgb565[0], 0x00U);
  EXPECT_EQ(rgb565[1], 0xF8U);

  // Dynamic resize to 320x240 should emit a `DesktopSize (-223)` pseudo-rect.
  std::vector<uint8_t> resized_fb(320U * 240U * 4U, 0U);
  vnc->PresentFrame(320U, 240U, 320U * 4U, resized_fb, DisplayRect{0U, 0U, 320U, 240U});

  std::vector<uint8_t> resize_req = {3U, 1U};
  AppendBe16(resize_req, 0U);
  AppendBe16(resize_req, 0U);
  AppendBe16(resize_req, 320U);
  AppendBe16(resize_req, 200U);
  ASSERT_TRUE(client.SendAll(resize_req.data(), resize_req.size()));

  ASSERT_TRUE(client.RecvExact(upd_hdr.data(), upd_hdr.size()));
  ASSERT_TRUE(client.RecvExact(rect_hdr.data(), rect_hdr.size()));
  EXPECT_EQ(ReadBe16(rect_hdr.data() + 4U), 320U);
  EXPECT_EQ(ReadBe16(rect_hdr.data() + 6U), 240U);
  EXPECT_EQ(static_cast<int32_t>(ReadBe32(rect_hdr.data() + 8U)), -223);

  // Send KeyEvent ('a' down) and PointerEvent (left button + scroll up at (160, 120)).
  std::vector<uint8_t> key_msg = {4U, 1U, 0U, 0U};
  AppendBe32(key_msg, static_cast<uint32_t>('a'));
  ASSERT_TRUE(client.SendAll(key_msg.data(), key_msg.size()));

  std::vector<uint8_t> ptr_msg = {5U, static_cast<uint8_t>(0x01U | 0x08U)};
  AppendBe16(ptr_msg, 160U);
  AppendBe16(ptr_msg, 120U);
  ASSERT_TRUE(client.SendAll(ptr_msg.data(), ptr_msg.size()));

  {
    std::unique_lock<std::mutex> lock(ev_mu);
    ASSERT_TRUE(ev_cv.wait_for(lock, std::chrono::seconds(3),
                               [&] { return kbd_events.size() >= 2U && ptr_events.size() >= 5U; }));
    EXPECT_EQ(kbd_events[0].type, VirtioInputBackend::kEvKey);
    EXPECT_EQ(kbd_events[0].code, 30U);  // KEY_A
    EXPECT_EQ(kbd_events[0].value, 1U);
    EXPECT_EQ(kbd_events[1].type, VirtioInputBackend::kEvSyn);

    bool saw_abs_x = false;
    bool saw_btn_left = false;
    bool saw_wheel_up = false;
    for (const auto& ev : ptr_events) {
      if (ev.type == VirtioInputBackend::kEvAbs && ev.code == VirtioInputBackend::kAbsX) {
        saw_abs_x = (ev.value > 16000U && ev.value < 17000U);
      }
      if (ev.type == VirtioInputBackend::kEvKey && ev.code == VirtioInputBackend::kBtnLeft) {
        saw_btn_left = (ev.value == 1U);
      }
      if (ev.type == VirtioInputBackend::kEvRel && ev.code == VirtioInputBackend::kRelWheel) {
        saw_wheel_up = (ev.value == 1U);
      }
    }
    EXPECT_TRUE(saw_abs_x);
    EXPECT_TRUE(saw_btn_left);
    EXPECT_TRUE(saw_wheel_up);
  }

  client.Close();

  // Simulate warm reboot: stop loop, Reset() server, restart loop, and reconnect on the same port.
  vnc->DetachFromEventLoop();
  loop->Stop();
  vnc->Reset();
  EXPECT_EQ(vnc->BoundPort(), port);

  vnc->AttachToEventLoop(*loop);
  ASSERT_TRUE(loop->Start().IsOk());

  TestTcpClient client2;
  ASSERT_TRUE(client2.Connect(port));
  std::string err2;
  ASSERT_TRUE(client2.DoRfb38Handshake(init_w, init_h, &err2)) << err2;
  EXPECT_EQ(init_w, 320U);
  EXPECT_EQ(init_h, 200U);

  client2.Close();
  vnc->DetachFromEventLoop();
  loop->Stop();
}

TEST(VncServerTest, DesKnownAnswerVectorsAndVncAuthHandshake) {
  // 1. Official NIST FIPS 46-3 / SP 800-17 DES known-answer test vectors.
  {
    const std::array<uint8_t, 8> key = {0x13, 0x34, 0x57, 0x79, 0x9B, 0xBC, 0xDF, 0xF1};
    const std::array<uint8_t, 8> pt = {0x01, 0x23, 0x45, 0x67, 0x89, 0xAB, 0xCD, 0xEF};
    const std::array<uint8_t, 8> expected = {0x85, 0xE8, 0x13, 0x54, 0x0F, 0x0A, 0xB4, 0x05};
    EXPECT_EQ(prism::DesEncryptBlock(key, pt), expected);
  }
  {
    const std::array<uint8_t, 8> key = {0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01};
    const std::array<uint8_t, 8> pt = {0x95, 0xF8, 0xA5, 0xE5, 0xDD, 0x31, 0xD9, 0x00};
    const std::array<uint8_t, 8> expected = {0x80, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00};
    EXPECT_EQ(prism::DesEncryptBlock(key, pt), expected);
  }

  // 2. Live VncServer configured with `VncAuth` (`SecurityType = 2`).
  auto loop_res = prism::IoEventLoop::Create();
  ASSERT_TRUE(loop_res.IsOk()) << loop_res.GetStatus().Message();
  auto loop = std::move(loop_res.Value());

  prism::VncConfig cfg{};
  cfg.bind_host = "127.0.0.1";
  cfg.port = 0U;
  cfg.width = 320U;
  cfg.height = 200U;
  cfg.password = "prism";

  auto vnc_res = prism::VncServer::Create(cfg);
  ASSERT_TRUE(vnc_res.IsOk()) << vnc_res.GetStatus().Message();
  auto vnc = std::move(vnc_res.Value());
  const uint16_t port = vnc->BoundPort();
  ASSERT_NE(port, 0U);

  vnc->AttachToEventLoop(*loop);
  ASSERT_TRUE(loop->Start().IsOk());

  // 2a. Wrong password (using macOS Screen Sharing's `RFB 003.889\n` banner) must be rejected.
  {
    TestTcpClient bad_client;
    ASSERT_TRUE(bad_client.Connect(port));
    std::array<char, 12> banner{};
    ASSERT_TRUE(bad_client.RecvExact(banner.data(), banner.size()));
    EXPECT_EQ(std::string_view(banner.data(), banner.size()), "RFB 003.008\n");
    ASSERT_TRUE(bad_client.SendAll("RFB 003.889\n", 12U));

    std::array<uint8_t, 2> sec{};
    ASSERT_TRUE(bad_client.RecvExact(sec.data(), sec.size()));
    EXPECT_EQ(sec[0], 1U);
    EXPECT_EQ(sec[1], 2U);  // VncAuth

    const uint8_t choose_vnc_auth = 2U;
    ASSERT_TRUE(bad_client.SendAll(&choose_vnc_auth, 1U));

    std::array<uint8_t, 16> challenge{};
    ASSERT_TRUE(bad_client.RecvExact(challenge.data(), challenge.size()));

    const auto wrong_resp = prism::VncEncryptChallenge("wrongpwd", challenge);
    ASSERT_TRUE(bad_client.SendAll(wrong_resp.data(), wrong_resp.size()));

    std::array<uint8_t, 4> sec_res{};
    ASSERT_TRUE(bad_client.RecvExact(sec_res.data(), sec_res.size()));
    EXPECT_EQ(ReadBe32(sec_res.data()), 1U);

    std::array<uint8_t, 4> reason_len_bytes{};
    ASSERT_TRUE(bad_client.RecvExact(reason_len_bytes.data(), reason_len_bytes.size()));
    const uint32_t reason_len = ReadBe32(reason_len_bytes.data());
    std::string reason(reason_len, '\0');
    ASSERT_TRUE(bad_client.RecvExact(reason.data(), reason.size()));
    EXPECT_EQ(reason, "Authentication failed");
  }

  // 2b. Correct password must succeed and deliver `ServerInit`.
  {
    TestTcpClient ok_client;
    ASSERT_TRUE(ok_client.Connect(port));
    std::array<char, 12> banner{};
    ASSERT_TRUE(ok_client.RecvExact(banner.data(), banner.size()));
    ASSERT_TRUE(ok_client.SendAll("RFB 003.889\n", 12U));

    std::array<uint8_t, 2> sec{};
    ASSERT_TRUE(ok_client.RecvExact(sec.data(), sec.size()));
    EXPECT_EQ(sec[0], 1U);
    EXPECT_EQ(sec[1], 2U);

    const uint8_t choose_vnc_auth = 2U;
    ASSERT_TRUE(ok_client.SendAll(&choose_vnc_auth, 1U));

    std::array<uint8_t, 16> challenge{};
    ASSERT_TRUE(ok_client.RecvExact(challenge.data(), challenge.size()));

    const auto good_resp = prism::VncEncryptChallenge("prism", challenge);
    ASSERT_TRUE(ok_client.SendAll(good_resp.data(), good_resp.size()));

    std::array<uint8_t, 4> sec_res{};
    ASSERT_TRUE(ok_client.RecvExact(sec_res.data(), sec_res.size()));
    EXPECT_EQ(ReadBe32(sec_res.data()), 0U);

    const uint8_t shared = 1U;
    ASSERT_TRUE(ok_client.SendAll(&shared, 1U));

    std::array<uint8_t, 24> init{};
    ASSERT_TRUE(ok_client.RecvExact(init.data(), init.size()));
    EXPECT_EQ(ReadBe16(init.data() + 0U), 320U);
    EXPECT_EQ(ReadBe16(init.data() + 2U), 200U);
    const uint32_t name_len = ReadBe32(init.data() + 20U);
    std::string name(name_len, '\0');
    ASSERT_TRUE(ok_client.RecvExact(name.data(), name.size()));
    EXPECT_EQ(name, "prism-rv");
  }

  vnc->DetachFromEventLoop();
  loop->Stop();
}

TEST(VncServerTest, HextileEncodingReconstructsAllTileTypes) {
  auto loop_res = prism::IoEventLoop::Create();
  ASSERT_TRUE(loop_res.IsOk()) << loop_res.GetStatus().Message();
  auto loop = std::move(loop_res.Value());

  // Use 324x204 (not divisible by 16) to exercise partial right/bottom edge tiles too.
  constexpr uint32_t kW = 324U;
  constexpr uint32_t kH = 204U;
  prism::VncConfig cfg{};
  cfg.bind_host = "127.0.0.1";
  cfg.port = 0U;
  cfg.width = kW;
  cfg.height = kH;

  auto vnc_res = prism::VncServer::Create(cfg);
  ASSERT_TRUE(vnc_res.IsOk()) << vnc_res.GetStatus().Message();
  auto vnc = std::move(vnc_res.Value());
  const uint16_t port = vnc->BoundPort();
  ASSERT_NE(port, 0U);

  vnc->AttachToEventLoop(*loop);
  ASSERT_TRUE(loop->Start().IsOk());

  // Compose a synthetic frame exercising all 3 Hextile paths:
  //   1. Mostly solid slate background (1-byte repeated tiles).
  //   2. 2-color monochrome rectangle & stripes inside tile (16, 16) (subrect compression).
  //   3. 4-color gradient inside tile (48, 16) (Raw tile fallback + bg/fg invalidation).
  //   4. Non-16-aligned right/bottom edge stripe at x=320..323, y=200..203.
  std::vector<uint8_t> expected(kW * kH * 4U, 0U);
  auto set_px = [&](uint32_t x, uint32_t y, uint8_t b, uint8_t g, uint8_t r) {
    const size_t off = (static_cast<size_t>(y) * kW + x) * 4U;
    expected[off + 0U] = b;
    expected[off + 1U] = g;
    expected[off + 2U] = r;
    expected[off + 3U] = 0U;
  };

  for (uint32_t y = 0U; y < kH; ++y) {
    for (uint32_t x = 0U; x < kW; ++x) {
      set_px(x, y, 0x4AU, 0x3AU, 0x2BU);  // Slate desktop background.
    }
  }
  for (uint32_t y = 18U; y < 28U; ++y) {
    for (uint32_t x = 20U; x < 30U; ++x) {
      set_px(x, y, 0xFFU, 0xFFU, 0xFFU);  // 2-color foreground box.
    }
  }
  for (uint32_t y = 16U; y < 32U; ++y) {
    for (uint32_t x = 48U; x < 64U; ++x) {
      set_px(x, y, static_cast<uint8_t>(x * 4U), static_cast<uint8_t>(y * 7U),
             static_cast<uint8_t>((x + y) * 3U));  // Multi-color Raw tile fallback.
    }
  }
  for (uint32_t y = 200U; y < kH; ++y) {
    for (uint32_t x = 320U; x < kW; ++x) {
      set_px(x, y, 0x00U, 0xCCU, 0xFFU);  // Bottom-right partial edge tile.
    }
  }

  vnc->PresentFrame(kW, kH, kW * 4U, expected, DisplayRect{0U, 0U, kW, kH});

  TestTcpClient client;
  ASSERT_TRUE(client.Connect(port));
  uint16_t init_w = 0U;
  uint16_t init_h = 0U;
  ASSERT_TRUE(client.DoRfb38Handshake(init_w, init_h));
  EXPECT_EQ(init_w, kW);
  EXPECT_EQ(init_h, kH);

  // Advertise Hextile (5) + Raw (0).
  std::vector<uint8_t> enc_msg = {2U, 0U};
  AppendBe16(enc_msg, 2U);
  AppendBe32(enc_msg, 5U);  // Hextile
  AppendBe32(enc_msg, 0U);  // Raw
  ASSERT_TRUE(client.SendAll(enc_msg.data(), enc_msg.size()));

  std::vector<uint8_t> req = {3U, 0U};
  AppendBe16(req, 0U);
  AppendBe16(req, 0U);
  AppendBe16(req, static_cast<uint16_t>(kW));
  AppendBe16(req, static_cast<uint16_t>(kH));
  ASSERT_TRUE(client.SendAll(req.data(), req.size()));

  std::array<uint8_t, 4> upd_hdr{};
  std::array<uint8_t, 12> rect_hdr{};
  ASSERT_TRUE(client.RecvExact(upd_hdr.data(), upd_hdr.size()));
  EXPECT_EQ(upd_hdr[0], 0U);
  EXPECT_EQ(ReadBe16(upd_hdr.data() + 2U), 1U);
  ASSERT_TRUE(client.RecvExact(rect_hdr.data(), rect_hdr.size()));
  EXPECT_EQ(ReadBe16(rect_hdr.data() + 4U), kW);
  EXPECT_EQ(ReadBe16(rect_hdr.data() + 6U), kH);
  EXPECT_EQ(static_cast<int32_t>(ReadBe32(rect_hdr.data() + 8U)), 5);  // Hextile

  // Decode Hextile stream per RFC 6143 §7.7.4 and verify pixel-exact equality + compression.
  std::vector<uint8_t> decoded(kW * kH * 4U, 0U);
  std::array<uint8_t, 4> bg{};
  std::array<uint8_t, 4> fg{};
  size_t wire_bytes = 0U;

  for (uint32_t ty = 0U; ty < kH; ty += 16U) {
    const uint32_t th = std::min<uint32_t>(16U, kH - ty);
    for (uint32_t tx = 0U; tx < kW; tx += 16U) {
      const uint32_t tw = std::min<uint32_t>(16U, kW - tx);

      uint8_t subenc = 0U;
      ASSERT_TRUE(client.RecvExact(&subenc, 1U));
      wire_bytes += 1U;

      if ((subenc & 0x01U) != 0U) {
        std::vector<uint8_t> raw_tile(tw * th * 4U, 0U);
        ASSERT_TRUE(client.RecvExact(raw_tile.data(), raw_tile.size()));
        wire_bytes += raw_tile.size();
        for (uint32_t y = 0U; y < th; ++y) {
          std::memcpy(decoded.data() + (static_cast<size_t>(ty + y) * kW + tx) * 4U,
                      raw_tile.data() + static_cast<size_t>(y) * tw * 4U, tw * 4U);
        }
        continue;
      }

      if ((subenc & 0x02U) != 0U) {
        ASSERT_TRUE(client.RecvExact(bg.data(), 4U));
        wire_bytes += 4U;
      }
      if ((subenc & 0x04U) != 0U) {
        ASSERT_TRUE(client.RecvExact(fg.data(), 4U));
        wire_bytes += 4U;
      }

      for (uint32_t y = 0U; y < th; ++y) {
        for (uint32_t x = 0U; x < tw; ++x) {
          std::memcpy(decoded.data() + (static_cast<size_t>(ty + y) * kW + (tx + x)) * 4U,
                      bg.data(), 4U);
        }
      }

      if ((subenc & 0x08U) != 0U) {
        uint8_t n_sub = 0U;
        ASSERT_TRUE(client.RecvExact(&n_sub, 1U));
        wire_bytes += 1U;
        const bool coloured = (subenc & 0x10U) != 0U;
        for (uint8_t s = 0U; s < n_sub; ++s) {
          std::array<uint8_t, 4> col = fg;
          if (coloured) {
            ASSERT_TRUE(client.RecvExact(col.data(), 4U));
            wire_bytes += 4U;
          }
          std::array<uint8_t, 2> xywh{};
          ASSERT_TRUE(client.RecvExact(xywh.data(), 2U));
          wire_bytes += 2U;
          const uint32_t sx = (xywh[0] >> 4U) & 0x0FU;
          const uint32_t sy = xywh[0] & 0x0FU;
          const uint32_t sw = ((xywh[1] >> 4U) & 0x0FU) + 1U;
          const uint32_t sh = (xywh[1] & 0x0FU) + 1U;
          for (uint32_t y = sy; y < sy + sh; ++y) {
            for (uint32_t x = sx; x < sx + sw; ++x) {
              std::memcpy(decoded.data() + (static_cast<size_t>(ty + y) * kW + (tx + x)) * 4U,
                          col.data(), 4U);
            }
          }
        }
      }
    }
  }

  EXPECT_EQ(decoded, expected);
  // Raw would be 324 * 204 * 4 = 264,384 bytes; Hextile must compress > 50x here.
  EXPECT_LT(wire_bytes, 4096U);

  client.Close();
  vnc->DetachFromEventLoop();
  loop->Stop();
}

}  // namespace
