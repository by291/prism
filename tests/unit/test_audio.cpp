// =============================================================================
// tests/unit/test_audio.cpp — VirtIO-snd 1.2 & Host Audio Backend Unit Tests
// =============================================================================

#include <gtest/gtest.h>

#include <array>
#include <cstdint>
#include <cstring>
#include <memory>
#include <utility>
#include <vector>

#include "common/wait_helpers.hpp"
#include "core/virt_map.hpp"
#include "devices/audio_backend.hpp"
#include "devices/plic.hpp"
#include "devices/virtio_mmio.hpp"
#include "devices/virtio_pci.hpp"
#include "devices/virtio_snd.hpp"
#include "mmu/address_space.hpp"

namespace {

using prism::AddressSpace;
using prism::AudioControlCompleteCallback;
using prism::AudioPcmCompleteCallback;
using prism::AudioSampleFormat;
using prism::AudioSink;
using prism::AudioStreamParams;
using prism::Plic;
using prism::VirtioMmioDevice;
using prism::VirtioPciDevice;
using prism::VirtioSndBackend;
using prism::VirtqDesc;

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

}  // namespace
