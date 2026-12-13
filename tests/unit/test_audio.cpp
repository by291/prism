// =============================================================================
// tests/unit/test_audio.cpp — VirtIO-snd 1.2 & Host Audio Backend Unit Tests
// =============================================================================

#include <gtest/gtest.h>

#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "common/wait_helpers.hpp"
#include "core/mmu/address_space.hpp"
#include "host/audio/audio_backend.hpp"
#include "host/audio/audio_config.hpp"
#include "host/audio/host_audio_backend.hpp"
#include "host/io/io_event_loop.hpp"
#include "hw/intc/plic.hpp"
#include "hw/virtio/virtio_mmio.hpp"
#include "hw/virtio/virtio_pci.hpp"
#include "hw/virtio/virtio_snd.hpp"
#include "machine/boards/virt/virt_map.hpp"

namespace {

using prism::AddressSpace;
using prism::AudioBackendKind;
using prism::AudioBackendKindName;
using prism::AudioConfig;
using prism::AudioControlCompleteCallback;
using prism::AudioPcmCompleteCallback;
using prism::AudioSampleFormat;
using prism::AudioSink;
using prism::AudioStreamParams;
using prism::HostAudioBackend;
using prism::IoEventLoop;
using prism::ParseAudioOption;
using prism::Plic;
using prism::VirtioMmioDevice;
using prism::VirtioPciDevice;
using prism::VirtioSndBackend;
using prism::VirtqDesc;

uint16_t ReadLe16(const uint8_t* p) noexcept {
  return static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8U);
}

uint32_t ReadLe32(const uint8_t* p) noexcept {
  return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8U) |
         (static_cast<uint32_t>(p[2]) << 16U) | (static_cast<uint32_t>(p[3]) << 24U);
}

uint64_t ReadLe64(const uint8_t* p) noexcept {
  return static_cast<uint64_t>(ReadLe32(p)) | (static_cast<uint64_t>(ReadLe32(p + 4U)) << 32U);
}

void WriteLe32(uint8_t* dst, uint32_t val) noexcept {
  dst[0] = static_cast<uint8_t>(val & 0xFFU);
  dst[1] = static_cast<uint8_t>((val >> 8U) & 0xFFU);
  dst[2] = static_cast<uint8_t>((val >> 16U) & 0xFFU);
  dst[3] = static_cast<uint8_t>((val >> 24U) & 0xFFU);
}

// Deterministic in-memory `AudioSink` capturing async control & PCM operations
// so `VirtioSndBackend` state transitions can be verified without host audio HW.
class CaptureAudioSink final : public AudioSink {
 public:
  struct PendingPcm {
    uint64_t token = 0ULL;
    std::vector<uint8_t> pcm;
  };

  void SetControlCompleteCallback(AudioControlCompleteCallback cb) override {
    ctrl_cb_ = std::move(cb);
  }

  void SetPcmCompleteCallback(AudioPcmCompleteCallback cb) override { pcm_cb_ = std::move(cb); }

  void Prepare(uint32_t /*stream_id*/, uint64_t ctrl_token,
               const AudioStreamParams& params) override {
    last_params = params;
    ++prepare_calls;
    pending_ctrl_tokens.push_back(ctrl_token);
  }

  void Start(uint32_t /*stream_id*/, uint64_t ctrl_token) override {
    ++start_calls;
    pending_ctrl_tokens.push_back(ctrl_token);
  }

  void Stop(uint32_t /*stream_id*/, uint64_t ctrl_token) override {
    ++stop_calls;
    pending_stop_ctrl_tokens.push_back(ctrl_token);
  }

  void Release(uint32_t /*stream_id*/, uint64_t ctrl_token) override {
    ++release_calls;
    pending_stop_ctrl_tokens.push_back(ctrl_token);
  }

  void SubmitPcm(uint32_t /*stream_id*/, uint64_t pcm_token,
                 std::vector<uint8_t> pcm_bytes) override {
    pending_pcm.push_back(PendingPcm{.token = pcm_token, .pcm = std::move(pcm_bytes)});
  }

  void Reset() override {
    ++reset_calls;
    pending_ctrl_tokens.clear();
    pending_stop_ctrl_tokens.clear();
    pending_pcm.clear();
  }

  // Simulates async `IoEventLoop` completion of a queued `Prepare`/`Start` command.
  void CompleteNextControl(bool ok = true) {
    ASSERT_FALSE(pending_ctrl_tokens.empty());
    const uint64_t token = pending_ctrl_tokens.front();
    pending_ctrl_tokens.erase(pending_ctrl_tokens.begin());
    if (ctrl_cb_) {
      ctrl_cb_(token, ok);
    }
  }

  // Simulates async `Stop`/`Release`: drains all pending PCM buffers first,
  // then completes the control command (matching the `AudioSink` contract).
  void CompleteNextStopOrRelease(bool ok = true) {
    ASSERT_FALSE(pending_stop_ctrl_tokens.empty());
    const uint64_t ctrl_token = pending_stop_ctrl_tokens.front();
    pending_stop_ctrl_tokens.erase(pending_stop_ctrl_tokens.begin());

    auto drained = std::move(pending_pcm);
    pending_pcm.clear();
    for (const auto& p : drained) {
      if (pcm_cb_) {
        pcm_cb_(p.token, true, 0U);
      }
    }
    if (ctrl_cb_) {
      ctrl_cb_(ctrl_token, ok);
    }
  }

  // Simulates hardware playback completion of the oldest queued PCM buffer.
  void CompleteNextPcm(bool ok = true, uint32_t latency_bytes = 256U) {
    ASSERT_FALSE(pending_pcm.empty());
    const uint64_t token = pending_pcm.front().token;
    played_pcm.insert(played_pcm.end(), pending_pcm.front().pcm.begin(),
                      pending_pcm.front().pcm.end());
    pending_pcm.erase(pending_pcm.begin());
    if (pcm_cb_) {
      pcm_cb_(token, ok, latency_bytes);
    }
  }

  AudioStreamParams last_params{};
  int prepare_calls = 0;
  int start_calls = 0;
  int stop_calls = 0;
  int release_calls = 0;
  int reset_calls = 0;
  std::vector<uint64_t> pending_ctrl_tokens;
  std::vector<uint64_t> pending_stop_ctrl_tokens;
  std::vector<PendingPcm> pending_pcm;
  std::vector<uint8_t> played_pcm;

 private:
  AudioControlCompleteCallback ctrl_cb_;
  AudioPcmCompleteCallback pcm_cb_;
};

void SetupQueue(VirtioMmioDevice& dev, uint32_t qidx, uint32_t qsize, uint64_t desc_pa,
                uint64_t avail_pa, uint64_t used_pa) {
  dev.Write(VirtioMmioDevice::kRegQueueSel, 4U, qidx);
  dev.Write(VirtioMmioDevice::kRegQueueNum, 4U, qsize);
  dev.Write(VirtioMmioDevice::kRegQueueDescLow, 4U, static_cast<uint32_t>(desc_pa));
  dev.Write(VirtioMmioDevice::kRegQueueDescHigh, 4U, static_cast<uint32_t>(desc_pa >> 32U));
  dev.Write(VirtioMmioDevice::kRegQueueDriverLow, 4U, static_cast<uint32_t>(avail_pa));
  dev.Write(VirtioMmioDevice::kRegQueueDriverHigh, 4U, static_cast<uint32_t>(avail_pa >> 32U));
  dev.Write(VirtioMmioDevice::kRegQueueDeviceLow, 4U, static_cast<uint32_t>(used_pa));
  dev.Write(VirtioMmioDevice::kRegQueueDeviceHigh, 4U, static_cast<uint32_t>(used_pa >> 32U));
  dev.Write(VirtioMmioDevice::kRegQueueReady, 4U, 1U);
  dev.Write(VirtioMmioDevice::kRegStatus, 4U, VirtioMmioDevice::kStatusDriverOk);
}

TEST(VirtioSndTest, ConfigQueriesLifecycleAsyncTxDrainRxNotSuppAndReset) {
  namespace vm = prism::virt_map;
  AddressSpace bus(vm::kDramBase, 4ULL * 1024ULL * 1024ULL);
  Plic plic(/*num_harts=*/1U, {}, vm::kPlicNumSources);

  CaptureAudioSink sink;
  auto backend_owned = std::make_unique<VirtioSndBackend>(&sink);
  VirtioSndBackend* backend = backend_owned.get();
  VirtioMmioDevice dev(bus, plic, 5U, std::move(backend_owned));
  backend->AttachTransport(&dev.Transport());

  // 1. Verify VirtIO-snd DeviceID, PCI identity/class (`0x1AF4:0x1059`, `0x040100`),
  //    and 16-byte config space.
  EXPECT_EQ(dev.DeviceId(), VirtioSndBackend::kDeviceIdSnd);
  {
    VirtioPciDevice pci_probe(bus, std::make_unique<VirtioSndBackend>(nullptr));
    const uint32_t vid_did = pci_probe.ConfigRead(0x00U, 4U);
    const uint32_t rev_class = pci_probe.ConfigRead(0x08U, 4U);
    EXPECT_EQ(vid_did & 0xFFFFU, VirtioPciDevice::kVendorIdVirtio);
    EXPECT_EQ(vid_did >> 16U, static_cast<uint32_t>(0x1040U + 25U));
    EXPECT_EQ(rev_class >> 8U, 0x040100U);
  }

  EXPECT_EQ(dev.Read(VirtioMmioDevice::kRegConfigBase + 0ULL, 4U), 0U);   // jacks
  EXPECT_EQ(dev.Read(VirtioMmioDevice::kRegConfigBase + 4ULL, 4U), 1U);   // streams
  EXPECT_EQ(dev.Read(VirtioMmioDevice::kRegConfigBase + 8ULL, 4U), 1U);   // chmaps
  EXPECT_EQ(dev.Read(VirtioMmioDevice::kRegConfigBase + 12ULL, 4U), 0U);  // controls

  // Set up all four virtqueues (`controlq`, `eventq`, `txq`, `rxq`).
  constexpr uint64_t kCtrlDesc = vm::kDramBase + 0x10000ULL;
  constexpr uint64_t kCtrlAvail = vm::kDramBase + 0x11000ULL;
  constexpr uint64_t kCtrlUsed = vm::kDramBase + 0x12000ULL;
  constexpr uint64_t kEvtDesc = vm::kDramBase + 0x13000ULL;
  constexpr uint64_t kEvtAvail = vm::kDramBase + 0x14000ULL;
  constexpr uint64_t kEvtUsed = vm::kDramBase + 0x15000ULL;
  constexpr uint64_t kTxDesc = vm::kDramBase + 0x16000ULL;
  constexpr uint64_t kTxAvail = vm::kDramBase + 0x17000ULL;
  constexpr uint64_t kTxUsed = vm::kDramBase + 0x18000ULL;
  constexpr uint64_t kRxDesc = vm::kDramBase + 0x19000ULL;
  constexpr uint64_t kRxAvail = vm::kDramBase + 0x1A000ULL;
  constexpr uint64_t kRxUsed = vm::kDramBase + 0x1B000ULL;

  SetupQueue(dev, VirtioSndBackend::kQueueControl, 16U, kCtrlDesc, kCtrlAvail, kCtrlUsed);
  SetupQueue(dev, VirtioSndBackend::kQueueEvent, 8U, kEvtDesc, kEvtAvail, kEvtUsed);
  SetupQueue(dev, VirtioSndBackend::kQueueTx, 16U, kTxDesc, kTxAvail, kTxUsed);
  SetupQueue(dev, VirtioSndBackend::kQueueRx, 8U, kRxDesc, kRxAvail, kRxUsed);

  uint16_t ctrl_avail_idx = 0U;
  auto submit_ctrl = [&](const std::vector<uint8_t>& req, uint32_t resp_len,
                         uint64_t& out_resp_pa) {
    const uint16_t slot = static_cast<uint16_t>((ctrl_avail_idx * 2U) % 16U);
    const uint64_t req_pa = vm::kDramBase + 0x20000ULL + ctrl_avail_idx * 256ULL;
    const uint64_t resp_pa = vm::kDramBase + 0x30000ULL + ctrl_avail_idx * 256ULL;
    out_resp_pa = resp_pa;

    std::memcpy(bus.DramHostPtr(req_pa, req.size()), req.data(), req.size());
    std::memset(bus.DramHostPtr(resp_pa, resp_len), 0xCC, resp_len);

    const std::array<VirtqDesc, 2> descs = {{
        {req_pa, static_cast<uint32_t>(req.size()), VirtqDesc::kFlagNext,
         static_cast<uint16_t>(slot + 1U)},
        {resp_pa, resp_len, VirtqDesc::kFlagWrite, 0U},
    }};
    std::memcpy(bus.DramHostPtr(kCtrlDesc + slot * sizeof(VirtqDesc), sizeof(descs)), descs.data(),
                sizeof(descs));
    const uint16_t ring_idx = static_cast<uint16_t>(ctrl_avail_idx % 16U);
    std::memcpy(bus.DramHostPtr(kCtrlAvail + 4ULL + ring_idx * 2ULL, 2U), &slot, 2U);
    ++ctrl_avail_idx;
    std::memcpy(bus.DramHostPtr(kCtrlAvail + 2ULL, 2U), &ctrl_avail_idx, 2U);
    dev.Write(VirtioMmioDevice::kRegQueueNotify, 4U, VirtioSndBackend::kQueueControl);
  };

  // 2. `eventq` pre-fill notify must be a no-op (`used->idx` stays 0).
  {
    const VirtqDesc evt_d{vm::kDramBase + 0x40000ULL, 8U, VirtqDesc::kFlagWrite, 0U};
    std::memcpy(bus.DramHostPtr(kEvtDesc, sizeof(evt_d)), &evt_d, sizeof(evt_d));
    const uint16_t zero = 0U;
    const uint16_t one = 1U;
    std::memcpy(bus.DramHostPtr(kEvtAvail + 4ULL, 2U), &zero, 2U);
    std::memcpy(bus.DramHostPtr(kEvtAvail + 2ULL, 2U), &one, 2U);
    dev.Write(VirtioMmioDevice::kRegQueueNotify, 4U, VirtioSndBackend::kQueueEvent);
    EXPECT_EQ(prism::test::AtomicLoadU16Acquire(bus.DramHostPtr(kEvtUsed + 2ULL, 2U)), 0U);
  }

  // 3. `PCM_INFO` with oversized stride (`40 > 32`) returns OK + zero-padded trailing bytes.
  {
    std::vector<uint8_t> req(16U, 0U);
    WriteLe32(req.data() + 0U, VirtioSndBackend::kReqPcmInfo);
    WriteLe32(req.data() + 4U, 0U);    // start_id
    WriteLe32(req.data() + 8U, 1U);    // count
    WriteLe32(req.data() + 12U, 40U);  // stride > 32
    uint64_t resp_pa = 0ULL;
    submit_ctrl(req, 44U, resp_pa);

    const uint8_t* resp = bus.DramHostPtr(resp_pa, 44U);
    EXPECT_EQ(ReadLe32(resp), VirtioSndBackend::kStatusOk);
    const uint64_t formats = ReadLe64(resp + 4U + 8U);
    const uint64_t rates = ReadLe64(resp + 4U + 16U);
    EXPECT_NE(formats & (1ULL << VirtioSndBackend::kFmtS16), 0ULL);
    EXPECT_NE(formats & (1ULL << VirtioSndBackend::kFmtFloat), 0ULL);
    EXPECT_NE(rates & (1ULL << VirtioSndBackend::kRate48000), 0ULL);
    EXPECT_EQ(resp[4U + 24U], VirtioSndBackend::kDirOutput);
    EXPECT_EQ(resp[4U + 25U], 1U);
    EXPECT_EQ(resp[4U + 26U], 2U);
    for (size_t pad = 36U; pad < 44U; ++pad) {
      EXPECT_EQ(resp[pad], 0U);  // Padding bytes zeroed per §5.14.6.4.
    }
  }

  // 4. `CHMAP_INFO` reports stereo `FL`/`FR`; `JACK_INFO` returns `BAD_MSG`.
  {
    std::vector<uint8_t> req(16U, 0U);
    WriteLe32(req.data() + 0U, VirtioSndBackend::kReqChmapInfo);
    WriteLe32(req.data() + 8U, 1U);
    WriteLe32(req.data() + 12U, 24U);
    uint64_t resp_pa = 0ULL;
    submit_ctrl(req, 28U, resp_pa);
    const uint8_t* resp = bus.DramHostPtr(resp_pa, 28U);
    EXPECT_EQ(ReadLe32(resp), VirtioSndBackend::kStatusOk);
    EXPECT_EQ(resp[4U + 5U], 2U);
    EXPECT_EQ(resp[4U + 6U], VirtioSndBackend::kChmapFl);
    EXPECT_EQ(resp[4U + 7U], VirtioSndBackend::kChmapFr);

    WriteLe32(req.data() + 0U, VirtioSndBackend::kReqJackInfo);
    submit_ctrl(req, 4U, resp_pa);
    EXPECT_EQ(ReadLe32(bus.DramHostPtr(resp_pa, 4U)), VirtioSndBackend::kStatusBadMsg);
  }

  // 5. `SET_PARAMS` (48 kHz stereo S16_LE, 4096 B buffer, 1024 B period) -> `PREPARE`.
  {
    std::vector<uint8_t> req(24U, 0U);
    WriteLe32(req.data() + 0U, VirtioSndBackend::kReqPcmSetParams);
    WriteLe32(req.data() + 4U, 0U);      // stream_id
    WriteLe32(req.data() + 8U, 4096U);   // buffer_bytes
    WriteLe32(req.data() + 12U, 1024U);  // period_bytes
    WriteLe32(req.data() + 16U, 0U);     // features
    req[20] = 2U;                        // stereo
    req[21] = VirtioSndBackend::kFmtS16;
    req[22] = VirtioSndBackend::kRate48000;
    uint64_t resp_pa = 0ULL;
    submit_ctrl(req, 4U, resp_pa);
    EXPECT_EQ(ReadLe32(bus.DramHostPtr(resp_pa, 4U)), VirtioSndBackend::kStatusOk);

    std::vector<uint8_t> prep(8U, 0U);
    WriteLe32(prep.data() + 0U, VirtioSndBackend::kReqPcmPrepare);
    submit_ctrl(prep, 4U, resp_pa);
    EXPECT_EQ(sink.prepare_calls, 1);
    EXPECT_EQ(sink.last_params.sample_rate, 48000U);
    EXPECT_EQ(sink.last_params.channels, 2U);
    EXPECT_EQ(sink.last_params.format, AudioSampleFormat::S16_LE);
    sink.CompleteNextControl(true);
    EXPECT_EQ(ReadLe32(bus.DramHostPtr(resp_pa, 4U)), VirtioSndBackend::kStatusOk);
  }

  // 6. Pre-fill 2 PCM periods into `txq` while `PREPARED`, then `START`, complete 1st
  //    period asynchronously, and verify `STOP` drains the 2nd period cleanly.
  uint16_t tx_avail_idx = 0U;
  auto submit_tx = [&](uint8_t fill_byte, uint32_t pcm_bytes, uint64_t& out_st_pa) {
    const uint16_t slot = static_cast<uint16_t>((tx_avail_idx * 2U) % 16U);
    const uint64_t xfer_pa = vm::kDramBase + 0x50000ULL + tx_avail_idx * 2048ULL;
    const uint64_t st_pa = vm::kDramBase + 0x60000ULL + tx_avail_idx * 32ULL;
    out_st_pa = st_pa;

    WriteLe32(bus.DramHostPtr(xfer_pa, 4U), 0U);  // stream_id = 0
    std::memset(bus.DramHostPtr(xfer_pa + 4ULL, pcm_bytes), fill_byte, pcm_bytes);
    std::memset(bus.DramHostPtr(st_pa, 8U), 0xEE, 8U);

    const std::array<VirtqDesc, 2> descs = {{
        {xfer_pa, 4U + pcm_bytes, VirtqDesc::kFlagNext, static_cast<uint16_t>(slot + 1U)},
        {st_pa, 8U, VirtqDesc::kFlagWrite, 0U},
    }};
    std::memcpy(bus.DramHostPtr(kTxDesc + slot * sizeof(VirtqDesc), sizeof(descs)), descs.data(),
                sizeof(descs));
    const uint16_t ring_idx = static_cast<uint16_t>(tx_avail_idx % 16U);
    std::memcpy(bus.DramHostPtr(kTxAvail + 4ULL + ring_idx * 2ULL, 2U), &slot, 2U);
    ++tx_avail_idx;
    std::memcpy(bus.DramHostPtr(kTxAvail + 2ULL, 2U), &tx_avail_idx, 2U);
    dev.Write(VirtioMmioDevice::kRegQueueNotify, 4U, VirtioSndBackend::kQueueTx);
  };

  uint64_t tx0_st_pa = 0ULL;
  uint64_t tx1_st_pa = 0ULL;
  submit_tx(0x11U, 1024U, tx0_st_pa);
  submit_tx(0x22U, 1024U, tx1_st_pa);
  EXPECT_EQ(sink.pending_pcm.size(), 2U);
  EXPECT_EQ(prism::test::AtomicLoadU16Acquire(bus.DramHostPtr(kTxUsed + 2ULL, 2U)), 0U);

  {
    std::vector<uint8_t> start_req(8U, 0U);
    WriteLe32(start_req.data(), VirtioSndBackend::kReqPcmStart);
    uint64_t resp_pa = 0ULL;
    submit_ctrl(start_req, 4U, resp_pa);
    sink.CompleteNextControl(true);
    EXPECT_EQ(ReadLe32(bus.DramHostPtr(resp_pa, 4U)), VirtioSndBackend::kStatusOk);
  }

  sink.CompleteNextPcm(true, 512U);
  EXPECT_EQ(prism::test::AtomicLoadU16Acquire(bus.DramHostPtr(kTxUsed + 2ULL, 2U)), 1U);
  EXPECT_EQ(ReadLe32(bus.DramHostPtr(tx0_st_pa + 0ULL, 4U)), VirtioSndBackend::kStatusOk);
  EXPECT_EQ(ReadLe32(bus.DramHostPtr(tx0_st_pa + 4ULL, 4U)), 512U);
  EXPECT_EQ(sink.played_pcm.size(), 1024U);
  EXPECT_EQ(sink.played_pcm[0], 0x11U);

  {
    std::vector<uint8_t> stop_req(8U, 0U);
    WriteLe32(stop_req.data(), VirtioSndBackend::kReqPcmStop);
    uint64_t resp_pa = 0ULL;
    submit_ctrl(stop_req, 4U, resp_pa);
    sink.CompleteNextStopOrRelease(true);
    EXPECT_EQ(prism::test::AtomicLoadU16Acquire(bus.DramHostPtr(kTxUsed + 2ULL, 2U)), 2U);
    EXPECT_EQ(ReadLe32(bus.DramHostPtr(tx1_st_pa + 0ULL, 4U)), VirtioSndBackend::kStatusOk);
    EXPECT_EQ(ReadLe32(bus.DramHostPtr(resp_pa, 4U)), VirtioSndBackend::kStatusOk);
  }

  // 7. `rxq` submission returns `NOT_SUPP` at the final 8 writable bytes (`total_writable - 8`).
  {
    const uint64_t rx_hdr_pa = vm::kDramBase + 0x70000ULL;
    const uint64_t rx_buf_pa = vm::kDramBase + 0x71000ULL;
    WriteLe32(bus.DramHostPtr(rx_hdr_pa, 4U), 0U);
    std::memset(bus.DramHostPtr(rx_buf_pa, 40U), 0xAA, 40U);

    const std::array<VirtqDesc, 2> rx_descs = {{
        {rx_hdr_pa, 4U, VirtqDesc::kFlagNext, 1U},
        {rx_buf_pa, 40U, VirtqDesc::kFlagWrite, 0U},
    }};
    std::memcpy(bus.DramHostPtr(kRxDesc, sizeof(rx_descs)), rx_descs.data(), sizeof(rx_descs));
    const uint16_t zero = 0U;
    const uint16_t one = 1U;
    std::memcpy(bus.DramHostPtr(kRxAvail + 4ULL, 2U), &zero, 2U);
    std::memcpy(bus.DramHostPtr(kRxAvail + 2ULL, 2U), &one, 2U);
    dev.Write(VirtioMmioDevice::kRegQueueNotify, 4U, VirtioSndBackend::kQueueRx);

    EXPECT_EQ(prism::test::AtomicLoadU16Acquire(bus.DramHostPtr(kRxUsed + 2ULL, 2U)), 1U);
    EXPECT_EQ(ReadLe32(bus.DramHostPtr(rx_buf_pa + 32ULL, 4U)), VirtioSndBackend::kStatusNotSupp);
  }

  // 8. Non-destructive `DrainAsync()` does not reset sink; `dev.Reset()` resets once.
  backend->DrainAsync();
  EXPECT_EQ(sink.reset_calls, 0);
  dev.Reset();
  EXPECT_EQ(sink.reset_calls, 1);
}

// -----------------------------------------------------------------------------
// AudioConfig Parsing Tests
// -----------------------------------------------------------------------------

TEST(AudioConfigTest, ParsesValidOptionsAndRejectsInvalidSpecs) {
  {
    const auto res = ParseAudioOption("none");
    ASSERT_TRUE(res.IsOk());
    EXPECT_EQ(res.Value().kind, AudioBackendKind::NONE);
    EXPECT_TRUE(res.Value().wav_path.empty());
    EXPECT_STREQ(AudioBackendKindName(res.Value().kind), "none");
  }
  {
    const auto res = ParseAudioOption("auto");
    ASSERT_TRUE(res.IsOk());
    EXPECT_EQ(res.Value().kind, AudioBackendKind::AUTO);
    EXPECT_STREQ(AudioBackendKindName(res.Value().kind), "auto");
  }
  {
    const auto res = ParseAudioOption("coreaudio");
    ASSERT_TRUE(res.IsOk());
    EXPECT_EQ(res.Value().kind, AudioBackendKind::COREAUDIO);
    EXPECT_STREQ(AudioBackendKindName(res.Value().kind), "coreaudio");
  }
  {
    const auto res = ParseAudioOption("null");
    ASSERT_TRUE(res.IsOk());
    EXPECT_EQ(res.Value().kind, AudioBackendKind::NULL_SINK);
    EXPECT_STREQ(AudioBackendKindName(res.Value().kind), "null");
  }
  {
    const auto res = ParseAudioOption("wav:/tmp/prism_capture.wav");
    ASSERT_TRUE(res.IsOk());
    EXPECT_EQ(res.Value().kind, AudioBackendKind::WAV);
    EXPECT_EQ(res.Value().wav_path, "/tmp/prism_capture.wav");
    EXPECT_STREQ(AudioBackendKindName(res.Value().kind), "wav");
  }

  EXPECT_FALSE(ParseAudioOption("").IsOk());
  EXPECT_FALSE(ParseAudioOption("alsa").IsOk());
  EXPECT_FALSE(ParseAudioOption("wav:").IsOk());
  EXPECT_FALSE(ParseAudioOption("coreaudio:0").IsOk());

  // `HostAudioBackend::Create` rejects `NONE` and unopenable WAV paths.
  AudioConfig none_cfg;
  none_cfg.kind = AudioBackendKind::NONE;
  EXPECT_FALSE(HostAudioBackend::Create(none_cfg).IsOk());

  AudioConfig bad_wav;
  bad_wav.kind = AudioBackendKind::WAV;
  bad_wav.wav_path = "/nonexistent_prism_audio_dir_42/out.wav";
  EXPECT_FALSE(HostAudioBackend::Create(bad_wav).IsOk());
}

// -----------------------------------------------------------------------------
// HostAudioBackend Tests (`null`, `wav:<path>`, and Concurrency Stress)
// -----------------------------------------------------------------------------

namespace {

struct RecordedEvent {
  bool is_ctrl = false;
  uint64_t token = 0ULL;
  bool ok = false;
  uint32_t latency = 0U;
};

class SyncEventRecorder {
 public:
  void OnCtrl(uint64_t token, bool ok) {
    {
      std::lock_guard<std::mutex> lock(mu_);
      events_.push_back(RecordedEvent{.is_ctrl = true, .token = token, .ok = ok, .latency = 0U});
    }
    cv_.notify_all();
  }

  void OnPcm(uint64_t token, bool ok, uint32_t latency) {
    {
      std::lock_guard<std::mutex> lock(mu_);
      events_.push_back(
          RecordedEvent{.is_ctrl = false, .token = token, .ok = ok, .latency = latency});
    }
    cv_.notify_all();
  }

  bool WaitForCtrl(uint64_t token, std::chrono::milliseconds timeout = std::chrono::seconds(2)) {
    std::unique_lock<std::mutex> lock(mu_);
    return cv_.wait_for(lock, timeout, [&] {
      for (const auto& ev : events_) {
        if (ev.is_ctrl && ev.token == token) {
          return true;
        }
      }
      return false;
    });
  }

  bool WaitForPcmCount(size_t count, std::chrono::milliseconds timeout = std::chrono::seconds(2)) {
    std::unique_lock<std::mutex> lock(mu_);
    return cv_.wait_for(lock, timeout, [&] { return CountPcmLocked() >= count; });
  }

  size_t PcmCount() const {
    std::lock_guard<std::mutex> lock(mu_);
    return CountPcmLocked();
  }

  std::vector<RecordedEvent> Snapshot() const {
    std::lock_guard<std::mutex> lock(mu_);
    return events_;
  }

  void Clear() {
    std::lock_guard<std::mutex> lock(mu_);
    events_.clear();
  }

 private:
  size_t CountPcmLocked() const {
    size_t n = 0U;
    for (const auto& ev : events_) {
      if (!ev.is_ctrl) {
        ++n;
      }
    }
    return n;
  }

  mutable std::mutex mu_;
  std::condition_variable cv_;
  std::vector<RecordedEvent> events_;
};

}  // namespace

TEST(HostAudioBackendTest, NullSinkRealTimePacingAndStopDrainOrdering) {
  auto loop_res = IoEventLoop::Create();
  ASSERT_TRUE(loop_res.IsOk());
  auto loop = std::move(loop_res.Value());

  AudioConfig cfg;
  cfg.kind = AudioBackendKind::NULL_SINK;
  auto backend_res = HostAudioBackend::Create(cfg);
  ASSERT_TRUE(backend_res.IsOk());
  auto backend = std::move(backend_res.Value());

  SyncEventRecorder rec;
  backend->SetControlCompleteCallback([&](uint64_t tok, bool ok) { rec.OnCtrl(tok, ok); });
  backend->SetPcmCompleteCallback(
      [&](uint64_t tok, bool ok, uint32_t lat) { rec.OnPcm(tok, ok, lat); });

  backend->AttachToEventLoop(*loop);
  ASSERT_TRUE(loop->Start().IsOk());

  // 48 kHz stereo S16_LE => 192,000 bytes/sec => 1920 bytes = 10 ms period.
  AudioStreamParams params{
      .sample_rate = 48000U,
      .channels = 2U,
      .format = AudioSampleFormat::S16_LE,
      .buffer_bytes = 7680U,
      .period_bytes = 1920U,
  };

  backend->Prepare(0U, 100U, params);
  ASSERT_TRUE(rec.WaitForCtrl(100U));

  // Pre-fill 2 periods while PREPARED: neither must complete until Start.
  backend->SubmitPcm(0U, 1001U, std::vector<uint8_t>(1920U, 0x11U));
  backend->SubmitPcm(0U, 1002U, std::vector<uint8_t>(1920U, 0x22U));
  std::this_thread::sleep_for(std::chrono::milliseconds(25));
  EXPECT_EQ(rec.PcmCount(), 0U);

  const auto start_t = std::chrono::steady_clock::now();
  backend->Start(0U, 101U);
  ASSERT_TRUE(rec.WaitForCtrl(101U));
  EXPECT_TRUE(backend->HasActiveStream());

  ASSERT_TRUE(rec.WaitForPcmCount(2U));
  const auto elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                              std::chrono::steady_clock::now() - start_t)
                              .count();
  // Two 10 ms periods paced monotonically should take ~20 ms (allow modest scheduling jitter).
  EXPECT_GE(elapsed_ms, 12);

  // Queue two long 100 ms periods and immediately Stop: both PCM tokens MUST
  // drain strictly BEFORE Stop's control completion arrives.
  rec.Clear();
  backend->SubmitPcm(0U, 2001U, std::vector<uint8_t>(19200U, 0x33U));
  backend->SubmitPcm(0U, 2002U, std::vector<uint8_t>(19200U, 0x44U));
  backend->Stop(0U, 102U);
  ASSERT_TRUE(rec.WaitForCtrl(102U));

  const auto events = rec.Snapshot();
  ASSERT_EQ(events.size(), 3U);
  EXPECT_FALSE(events[0].is_ctrl);
  EXPECT_EQ(events[0].token, 2001U);
  EXPECT_TRUE(events[0].ok);
  EXPECT_FALSE(events[1].is_ctrl);
  EXPECT_EQ(events[1].token, 2002U);
  EXPECT_TRUE(events[1].ok);
  EXPECT_TRUE(events[2].is_ctrl);
  EXPECT_EQ(events[2].token, 102U);
  EXPECT_TRUE(events[2].ok);

  backend->Release(0U, 103U);
  ASSERT_TRUE(rec.WaitForCtrl(103U));
  EXPECT_TRUE(
      prism::test::WaitUntil([&] { return !backend->HasActiveStream(); }, std::chrono::seconds(1)));

  backend->DetachFromEventLoop();
  loop->Stop();
}

TEST(HostAudioBackendTest, WavSinkCapturesValidRiffAndRewritesOnFormatChange) {
  const auto uniq = std::chrono::steady_clock::now().time_since_epoch().count();
  const auto wav_path = std::filesystem::temp_directory_path() /
                        ("prism_audio_test_" + std::to_string(uniq) + ".wav");

  auto read_file_bytes = [&]() -> std::vector<uint8_t> {
    std::ifstream in(wav_path, std::ios::binary);
    return std::vector<uint8_t>((std::istreambuf_iterator<char>(in)),
                                std::istreambuf_iterator<char>());
  };

  auto loop_res = IoEventLoop::Create();
  ASSERT_TRUE(loop_res.IsOk());
  auto loop = std::move(loop_res.Value());

  AudioConfig cfg;
  cfg.kind = AudioBackendKind::WAV;
  cfg.wav_path = wav_path.string();
  auto backend_res = HostAudioBackend::Create(cfg);
  ASSERT_TRUE(backend_res.IsOk());
  auto backend = std::move(backend_res.Value());

  SyncEventRecorder rec;
  backend->SetControlCompleteCallback([&](uint64_t tok, bool ok) { rec.OnCtrl(tok, ok); });
  backend->SetPcmCompleteCallback(
      [&](uint64_t tok, bool ok, uint32_t lat) { rec.OnPcm(tok, ok, lat); });

  backend->AttachToEventLoop(*loop);
  ASSERT_TRUE(loop->Start().IsOk());

  // 1. Capture two 5 ms S16_LE periods at 48 kHz stereo (960 bytes each).
  AudioStreamParams s16_params{
      .sample_rate = 48000U,
      .channels = 2U,
      .format = AudioSampleFormat::S16_LE,
      .buffer_bytes = 3840U,
      .period_bytes = 960U,
  };

  std::vector<uint8_t> p0(960U, 0x5AU);
  std::vector<uint8_t> p1(960U, 0xA5U);

  backend->Prepare(0U, 1U, s16_params);
  ASSERT_TRUE(rec.WaitForCtrl(1U));
  backend->SubmitPcm(0U, 10U, p0);
  backend->SubmitPcm(0U, 11U, p1);
  backend->Start(0U, 2U);
  ASSERT_TRUE(rec.WaitForCtrl(2U));
  ASSERT_TRUE(rec.WaitForPcmCount(2U));
  backend->Stop(0U, 3U);
  ASSERT_TRUE(rec.WaitForCtrl(3U));

  {
    const auto raw = read_file_bytes();
    ASSERT_EQ(raw.size(), 44U + 1920U);
    EXPECT_EQ(std::memcmp(raw.data() + 0U, "RIFF", 4U), 0);
    EXPECT_EQ(ReadLe32(raw.data() + 4U), 36U + 1920U);
    EXPECT_EQ(std::memcmp(raw.data() + 8U, "WAVE", 4U), 0);
    EXPECT_EQ(std::memcmp(raw.data() + 12U, "fmt ", 4U), 0);
    EXPECT_EQ(ReadLe32(raw.data() + 16U), 16U);
    EXPECT_EQ(ReadLe16(raw.data() + 20U), 1U);  // WAVE_FORMAT_PCM
    EXPECT_EQ(ReadLe16(raw.data() + 22U), 2U);
    EXPECT_EQ(ReadLe32(raw.data() + 24U), 48000U);
    EXPECT_EQ(ReadLe32(raw.data() + 28U), 192000U);
    EXPECT_EQ(ReadLe16(raw.data() + 32U), 4U);
    EXPECT_EQ(ReadLe16(raw.data() + 34U), 16U);
    EXPECT_EQ(std::memcmp(raw.data() + 36U, "data", 4U), 0);
    EXPECT_EQ(ReadLe32(raw.data() + 40U), 1920U);
    EXPECT_EQ(std::memcmp(raw.data() + 44U, p0.data(), p0.size()), 0);
    EXPECT_EQ(std::memcmp(raw.data() + 44U + p0.size(), p1.data(), p1.size()), 0);
  }

  // 2. Re-prepare with FLOAT_LE at 44.1 kHz stereo and verify clean header rewrite.
  rec.Clear();
  AudioStreamParams flt_params{
      .sample_rate = 44100U,
      .channels = 2U,
      .format = AudioSampleFormat::FLOAT_LE,
      .buffer_bytes = 3528U,
      .period_bytes = 1764U,  // ~5 ms
  };
  // 220 frames * 8 bytes/frame = 1760 bytes.
  std::vector<uint8_t> pf(1760U, 0x3CU);

  backend->Prepare(0U, 4U, flt_params);
  ASSERT_TRUE(rec.WaitForCtrl(4U));
  backend->SubmitPcm(0U, 20U, pf);
  backend->Start(0U, 5U);
  ASSERT_TRUE(rec.WaitForCtrl(5U));
  ASSERT_TRUE(rec.WaitForPcmCount(1U));
  backend->Stop(0U, 6U);
  ASSERT_TRUE(rec.WaitForCtrl(6U));

  {
    const auto raw = read_file_bytes();
    ASSERT_EQ(raw.size(), 44U + 1760U);
    EXPECT_EQ(ReadLe16(raw.data() + 20U), 3U);  // WAVE_FORMAT_IEEE_FLOAT
    EXPECT_EQ(ReadLe16(raw.data() + 22U), 2U);
    EXPECT_EQ(ReadLe32(raw.data() + 24U), 44100U);
    EXPECT_EQ(ReadLe32(raw.data() + 28U), 44100U * 8U);
    EXPECT_EQ(ReadLe16(raw.data() + 32U), 8U);
    EXPECT_EQ(ReadLe16(raw.data() + 34U), 32U);
    EXPECT_EQ(ReadLe32(raw.data() + 40U), 1760U);
    EXPECT_EQ(std::memcmp(raw.data() + 44U, pf.data(), pf.size()), 0);
  }

  backend->DetachFromEventLoop();
  loop->Stop();
  std::error_code ec;
  std::filesystem::remove(wav_path, ec);
}

TEST(HostAudioBackendTest, ConcurrentSubmitStopResetAndDetachStress) {
  auto loop_res = IoEventLoop::Create();
  ASSERT_TRUE(loop_res.IsOk());
  auto loop = std::move(loop_res.Value());

  AudioConfig cfg;
  cfg.kind = AudioBackendKind::NULL_SINK;
  auto backend_res = HostAudioBackend::Create(cfg);
  ASSERT_TRUE(backend_res.IsOk());
  auto backend = std::move(backend_res.Value());

  SyncEventRecorder rec;
  backend->SetControlCompleteCallback([&](uint64_t tok, bool ok) { rec.OnCtrl(tok, ok); });
  backend->SetPcmCompleteCallback(
      [&](uint64_t tok, bool ok, uint32_t lat) { rec.OnPcm(tok, ok, lat); });

  backend->AttachToEventLoop(*loop);
  ASSERT_TRUE(loop->Start().IsOk());

  AudioStreamParams params{
      .sample_rate = 48000U,
      .channels = 2U,
      .format = AudioSampleFormat::S16_LE,
      .buffer_bytes = 3840U,
      .period_bytes = 384U,  // 2 ms
  };

  // Hammer concurrent SubmitPcm + Stop + Reset across two threads to exercise
  // token invalidation, timer cancellation, and `RunOnLoopSync` barriers.
  std::atomic<bool> stop_worker{false};
  std::thread submitter([&]() {
    uint64_t tok = 1ULL;
    while (!stop_worker.load(std::memory_order_acquire)) {
      backend->Prepare(0U, tok++, params);
      backend->Start(0U, tok++);
      for (int i = 0; i < 4; ++i) {
        backend->SubmitPcm(0U, tok++, std::vector<uint8_t>(384U, 0x7FU));
      }
      backend->Stop(0U, tok++);
    }
  });

  for (int i = 0; i < 6; ++i) {
    std::this_thread::sleep_for(std::chrono::milliseconds(4));
    backend->Reset();
  }

  stop_worker.store(true, std::memory_order_release);
  submitter.join();

  // Final Reset preserves event-loop attachment: a fresh stream must play cleanly.
  backend->Reset();
  rec.Clear();
  backend->Prepare(0U, 9001U, params);
  ASSERT_TRUE(rec.WaitForCtrl(9001U));
  backend->SubmitPcm(0U, 9002U, std::vector<uint8_t>(384U, 0x2AU));
  backend->Start(0U, 9003U);
  ASSERT_TRUE(rec.WaitForCtrl(9003U));
  ASSERT_TRUE(rec.WaitForPcmCount(1U));
  backend->Stop(0U, 9004U);
  ASSERT_TRUE(rec.WaitForCtrl(9004U));

  backend->DetachFromEventLoop();
  loop->Stop();
}

TEST(HostAudioBackendTest, AutoModePreparesStartsAndStopsCleanly) {
  auto loop_res = IoEventLoop::Create();
  ASSERT_TRUE(loop_res.IsOk());
  auto loop = std::move(loop_res.Value());

  AudioConfig cfg;
  cfg.kind = AudioBackendKind::AUTO;
  auto backend_res = HostAudioBackend::Create(cfg);
  ASSERT_TRUE(backend_res.IsOk());
  auto backend = std::move(backend_res.Value());

  SyncEventRecorder rec;
  backend->SetControlCompleteCallback([&](uint64_t tok, bool ok) { rec.OnCtrl(tok, ok); });
  backend->SetPcmCompleteCallback(
      [&](uint64_t tok, bool ok, uint32_t lat) { rec.OnPcm(tok, ok, lat); });

  backend->AttachToEventLoop(*loop);
  ASSERT_TRUE(loop->Start().IsOk());

  AudioStreamParams params{
      .sample_rate = 48000U,
      .channels = 2U,
      .format = AudioSampleFormat::S16_LE,
      .buffer_bytes = 15360U,
      .period_bytes = 3840U,  // 20 ms silence
  };

  backend->Prepare(0U, 501U, params);
  ASSERT_TRUE(rec.WaitForCtrl(501U));

  // Submit 20 ms of silence so macOS AudioQueue / fallback null executes end-to-end.
  backend->SubmitPcm(0U, 601U, std::vector<uint8_t>(3840U, 0U));
  backend->Start(0U, 502U);
  ASSERT_TRUE(rec.WaitForCtrl(502U));
  ASSERT_TRUE(rec.WaitForPcmCount(1U, std::chrono::seconds(3)));

  backend->Stop(0U, 503U);
  ASSERT_TRUE(rec.WaitForCtrl(503U));
  backend->Release(0U, 504U);
  ASSERT_TRUE(rec.WaitForCtrl(504U));

  backend->DetachFromEventLoop();
  loop->Stop();
}

}  // namespace
