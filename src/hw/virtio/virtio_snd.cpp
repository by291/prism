// =============================================================================
// hw/virtio/virtio_snd.cpp — VirtIO 1.2 §5.14 Sound Device Implementation
// =============================================================================

#include "hw/virtio/virtio_snd.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <span>
#include <utility>
#include <vector>

namespace prism {
namespace {

constexpr uint32_t kNumJacks = 0U;
constexpr uint32_t kNumStreams = 1U;
constexpr uint32_t kNumChmaps = 1U;
constexpr uint32_t kNumControls = 0U;

constexpr size_t kConfigSpaceBytes = 16U;
constexpr size_t kPcmInfoBytes = 32U;
constexpr size_t kChmapInfoBytes = 24U;
constexpr size_t kQueryInfoBytes = 16U;
constexpr size_t kPcmHdrBytes = 8U;
constexpr size_t kPcmSetParamsBytes = 24U;
constexpr size_t kPcmXferHdrBytes = 4U;
constexpr size_t kPcmStatusBytes = 8U;
constexpr size_t kControlRespHdrBytes = 4U;

constexpr size_t kMaxControlReqBytes = 4096U;
constexpr size_t kMaxControlRespBytes = 65536U;

uint32_t ReadLe32(const uint8_t* p) noexcept {
  return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8U) |
         (static_cast<uint32_t>(p[2]) << 16U) | (static_cast<uint32_t>(p[3]) << 24U);
}

void WriteLe32(uint8_t* dst, uint32_t val) noexcept {
  dst[0] = static_cast<uint8_t>(val & 0xFFU);
  dst[1] = static_cast<uint8_t>((val >> 8U) & 0xFFU);
  dst[2] = static_cast<uint8_t>((val >> 16U) & 0xFFU);
  dst[3] = static_cast<uint8_t>((val >> 24U) & 0xFFU);
}

void WriteLe64(uint8_t* dst, uint64_t val) noexcept {
  WriteLe32(dst, static_cast<uint32_t>(val & 0xFFFF'FFFFULL));
  WriteLe32(dst + 4U, static_cast<uint32_t>(val >> 32U));
}

bool DecodePcmFormat(uint8_t wire_fmt, AudioSampleFormat& out) noexcept {
  switch (wire_fmt) {
    case VirtioSndBackend::kFmtS16:
      out = AudioSampleFormat::S16_LE;
      return true;
    case VirtioSndBackend::kFmtS32:
      out = AudioSampleFormat::S32_LE;
      return true;
    case VirtioSndBackend::kFmtFloat:
      out = AudioSampleFormat::FLOAT_LE;
      return true;
    default:
      return false;
  }
}

bool DecodePcmRate(uint8_t wire_rate, uint32_t& out_hz) noexcept {
  switch (wire_rate) {
    case VirtioSndBackend::kRate8000:
      out_hz = 8000U;
      return true;
    case VirtioSndBackend::kRate11025:
      out_hz = 11025U;
      return true;
    case VirtioSndBackend::kRate16000:
      out_hz = 16000U;
      return true;
    case VirtioSndBackend::kRate22050:
      out_hz = 22050U;
      return true;
    case VirtioSndBackend::kRate32000:
      out_hz = 32000U;
      return true;
    case VirtioSndBackend::kRate44100:
      out_hz = 44100U;
      return true;
    case VirtioSndBackend::kRate48000:
      out_hz = 48000U;
      return true;
    default:
      return false;
  }
}

std::array<uint8_t, kPcmInfoBytes> BuildStream0PcmInfo() noexcept {
  std::array<uint8_t, kPcmInfoBytes> info{};
  // `+0x00`: `hda_fn_nid = 0`, `+0x04`: `features = 0`.
  const uint64_t formats = (1ULL << VirtioSndBackend::kFmtS16) |
                           (1ULL << VirtioSndBackend::kFmtS32) |
                           (1ULL << VirtioSndBackend::kFmtFloat);
  const uint64_t rates =
      (1ULL << VirtioSndBackend::kRate8000) | (1ULL << VirtioSndBackend::kRate11025) |
      (1ULL << VirtioSndBackend::kRate16000) | (1ULL << VirtioSndBackend::kRate22050) |
      (1ULL << VirtioSndBackend::kRate32000) | (1ULL << VirtioSndBackend::kRate44100) |
      (1ULL << VirtioSndBackend::kRate48000);
  WriteLe64(info.data() + 8U, formats);
  WriteLe64(info.data() + 16U, rates);
  info[24] = VirtioSndBackend::kDirOutput;  // direction = OUTPUT
  info[25] = 1U;                            // channels_min = 1
  info[26] = 2U;                            // channels_max = 2
  return info;
}

std::array<uint8_t, kChmapInfoBytes> BuildChmap0Info() noexcept {
  std::array<uint8_t, kChmapInfoBytes> info{};
  // `+0x00`: `hda_fn_nid = 0`.
  info[4] = VirtioSndBackend::kDirOutput;  // direction = OUTPUT
  info[5] = 2U;                            // channels = 2
  info[6] = VirtioSndBackend::kChmapFl;    // Front Left
  info[7] = VirtioSndBackend::kChmapFr;    // Front Right
  return info;
}

// Writes `src` into the tail starting at byte offset `skip_bytes` inside
// `writable_descs` (required by VirtIO 1.2 §5.14.6.8.2 for `rxq` status).
bool WriteWritableAtOffset(VirtioTransportAccess& transport, std::span<const VirtqDesc> descs,
                           size_t skip_bytes, std::span<const uint8_t> src,
                           size_t& out_end_offset) {
  size_t pos = 0U;
  size_t src_off = 0U;
  for (const VirtqDesc& d : descs) {
    if (src_off >= src.size()) {
      break;
    }
    if (d.len == 0U) {
      continue;
    }

    const size_t d_len = static_cast<size_t>(d.len);
    if (pos + d_len <= skip_bytes) {
      pos += d_len;
      continue;
    }

    const size_t local_off = (skip_bytes > pos) ? (skip_bytes - pos) : 0U;
    const size_t avail = d_len - local_off;
    const size_t chunk = std::min(avail, src.size() - src_off);
    if (d.addr > std::numeric_limits<uint64_t>::max() - static_cast<uint64_t>(local_off) ||
        !transport.DmaWrite(d.addr + static_cast<uint64_t>(local_off), src.data() + src_off,
                            chunk)) {
      return false;
    }

    pos += d_len;
    src_off += chunk;
  }

  out_end_offset = skip_bytes + src_off;
  return src_off == src.size();
}

}  // namespace

VirtioSndBackend::VirtioSndBackend(AudioSink* sink) : sink_(sink) {
  if (sink_ != nullptr) {
    sink_->SetControlCompleteCallback(
        [this](uint64_t ctrl_token, bool ok) { OnControlComplete(ctrl_token, ok); });
    sink_->SetPcmCompleteCallback([this](uint64_t pcm_token, bool ok, uint32_t latency_bytes) {
      OnPcmComplete(pcm_token, ok, latency_bytes);
    });
  }
}

VirtioSndBackend::~VirtioSndBackend() {
  if (sink_ != nullptr) {
    sink_->SetControlCompleteCallback({});
    sink_->SetPcmCompleteCallback({});
  }
}

void VirtioSndBackend::AttachTransport(VirtioTransport* transport) {
  transport_ = transport;
}

std::span<const VirtqueueConfig> VirtioSndBackend::QueueConfigs() const noexcept {
  static constexpr std::array<VirtqueueConfig, kNumQueues> kQueues = {{
      {.max_size = kControlQueueSize},
      {.max_size = kEventQueueSize},
      {.max_size = kTxQueueSize},
      {.max_size = kRxQueueSize},
  }};
  return kQueues;
}

uint64_t VirtioSndBackend::ReadConfig(uint64_t offset, uint8_t size) const {
  if (size == 0U || size > 8U || offset >= kConfigSpaceBytes) {
    return 0ULL;
  }

  std::array<uint8_t, kConfigSpaceBytes> cfg{};
  WriteLe32(cfg.data() + 0U, kNumJacks);
  WriteLe32(cfg.data() + 4U, kNumStreams);
  WriteLe32(cfg.data() + 8U, kNumChmaps);
  WriteLe32(cfg.data() + 12U, kNumControls);

  uint64_t val = 0ULL;
  for (uint8_t i = 0U; i < size; ++i) {
    if (offset + i < kConfigSpaceBytes) {
      val |= static_cast<uint64_t>(cfg[static_cast<size_t>(offset + i)]) << (i * 8U);
    }
  }
  return val;
}

void VirtioSndBackend::WriteConfig(uint64_t /*offset*/, uint8_t /*size*/, uint64_t /*value*/) {
  // VirtIO-snd config space (`jacks`, `streams`, `chmaps`, `controls`) is read-only.
}

void VirtioSndBackend::OnReset() {
  // Non-blocking Phase 1 under `VirtioTransport::mu_`: invalidate all pending
  // tokens and mark `needs_sink_reset_` so Phase 2 (`DrainAsync`) performs the
  // synchronous `AudioSink::Reset()` strictly outside `VirtioTransport::mu_`.
  reset_gen_.fetch_add(1ULL, std::memory_order_acq_rel);
  needs_sink_reset_.store(true, std::memory_order_release);
  stream_state_ = StreamState::IDLE;
  params_ = AudioStreamParams{};
  total_in_flight_bytes_ = 0U;
  pending_ctrl_.clear();
  pending_tx_.clear();
}

void VirtioSndBackend::DrainAsync() {
  // Preserve `VirtBoard::DrainAsyncIo()` non-destructive semantics: only invoke
  // `AudioSink::Reset()` when `OnReset()` explicitly armed `needs_sink_reset_`.
  if (needs_sink_reset_.exchange(false, std::memory_order_acq_rel) && sink_ != nullptr) {
    sink_->Reset();
  }
}

void VirtioSndBackend::OnQueueNotify(uint32_t queue_idx, VirtioTransportAccess& transport) {
  switch (queue_idx) {
    case kQueueControl:
      ProcessControlQueue(transport);
      break;
    case kQueueEvent:
      // Linux `virtsnd_event_populate()` pre-fills writable event buffers during
      // probe; leave them parked in `eventq` until an async device event occurs.
      break;
    case kQueueTx:
      ProcessTxQueue(transport);
      break;
    case kQueueRx:
      ProcessRxQueue(transport);
      break;
    default:
      break;
  }
}

void VirtioSndBackend::CompleteControlChain(VirtioTransportAccess& transport, uint16_t head_index,
                                            const std::vector<VirtqDesc>& writable_descs,
                                            uint32_t status_code) {
  std::array<uint8_t, kControlRespHdrBytes> hdr{};
  WriteLe32(hdr.data(), status_code);

  size_t written = 0U;
  (void)VirtqChain::ScatterToDescs(transport, writable_descs, hdr, written);
  if (transport.PushUsed(kQueueControl, head_index, static_cast<uint32_t>(written))) {
    transport.RaiseUsedIrq();
  }
}

void VirtioSndBackend::CompleteControlPayload(VirtioTransportAccess& transport, uint16_t head_index,
                                              const std::vector<VirtqDesc>& writable_descs,
                                              const std::vector<uint8_t>& payload) {
  size_t written = 0U;
  (void)VirtqChain::ScatterToDescs(transport, writable_descs, payload, written);
  if (transport.PushUsed(kQueueControl, head_index, static_cast<uint32_t>(written))) {
    transport.RaiseUsedIrq();
  }
}

void VirtioSndBackend::CompleteTxChain(VirtioTransportAccess& transport, uint16_t head_index,
                                       const std::vector<VirtqDesc>& writable_descs,
                                       uint32_t status_code, uint32_t latency_bytes) {
  std::array<uint8_t, kPcmStatusBytes> status{};
  WriteLe32(status.data() + 0U, status_code);
  WriteLe32(status.data() + 4U, latency_bytes);

  size_t written = 0U;
  (void)VirtqChain::ScatterToDescs(transport, writable_descs, status, written);
  if (transport.PushUsed(kQueueTx, head_index, static_cast<uint32_t>(written))) {
    transport.RaiseUsedIrq();
  }
}

void VirtioSndBackend::ProcessControlQueue(VirtioTransportAccess& transport) {
  VirtqChain chain;
  while (transport.PopAvail(kQueueControl, chain)) {
    VirtqDescriptorPartition part{};
    if (!chain.Partition(kMaxControlReqBytes, kMaxControlRespBytes, part) ||
        part.total_readable < 4U || part.total_writable < kControlRespHdrBytes) {
      if (transport.PushUsed(kQueueControl, chain.head_idx, 0U)) {
        transport.RaiseUsedIrq();
      }
      continue;
    }

    std::vector<VirtqDesc> writable_descs(
        chain.descs.begin() + static_cast<ptrdiff_t>(part.write_start), chain.descs.end());

    std::vector<uint8_t> req;
    if (!chain.GatherReadable(transport, req, kMaxControlReqBytes, 0U, part.write_start) ||
        req.size() < 4U) {
      CompleteControlChain(transport, chain.head_idx, writable_descs, kStatusBadMsg);
      continue;
    }

    const uint32_t code = ReadLe32(req.data());

    // 1. Synchronous in-memory query & jack commands.
    if (code == kReqJackInfo) {
      // `jacks == 0`, so any jack query range is out of bounds.
      CompleteControlChain(transport, chain.head_idx, writable_descs, kStatusBadMsg);
      continue;
    }

    if (code == kReqJackRemap) {
      CompleteControlChain(transport, chain.head_idx, writable_descs, kStatusNotSupp);
      continue;
    }

    if (code == kReqPcmInfo || code == kReqChmapInfo) {
      if (req.size() < kQueryInfoBytes) {
        CompleteControlChain(transport, chain.head_idx, writable_descs, kStatusBadMsg);
        continue;
      }

      const uint32_t start_id = ReadLe32(req.data() + 4U);
      const uint32_t count = ReadLe32(req.data() + 8U);
      const uint32_t item_size = ReadLe32(req.data() + 12U);
      const uint32_t total_items = (code == kReqPcmInfo) ? kNumStreams : kNumChmaps;
      const size_t min_item_bytes = (code == kReqPcmInfo) ? kPcmInfoBytes : kChmapInfoBytes;

      if (count == 0U || start_id > total_items || count > total_items - start_id ||
          item_size < min_item_bytes ||
          item_size > (kMaxControlRespBytes - kControlRespHdrBytes) / count) {
        CompleteControlChain(transport, chain.head_idx, writable_descs, kStatusBadMsg);
        continue;
      }

      const size_t total_resp =
          kControlRespHdrBytes + static_cast<size_t>(count) * static_cast<size_t>(item_size);
      if (part.total_writable < total_resp) {
        CompleteControlChain(transport, chain.head_idx, writable_descs, kStatusBadMsg);
        continue;
      }

      // Zero-initialize full response so `item_size - min_item_bytes` padding
      // bytes are always zeroed per VirtIO 1.2 §5.14.6.4.
      std::vector<uint8_t> resp(total_resp, 0U);
      WriteLe32(resp.data(), kStatusOk);
      if (code == kReqPcmInfo) {
        const auto info = BuildStream0PcmInfo();
        std::memcpy(resp.data() + kControlRespHdrBytes, info.data(), info.size());
      } else {
        const auto info = BuildChmap0Info();
        std::memcpy(resp.data() + kControlRespHdrBytes, info.data(), info.size());
      }

      CompleteControlPayload(transport, chain.head_idx, writable_descs, resp);
      continue;
    }

    // 2. `VIRTIO_SND_R_PCM_SET_PARAMS` (24-byte request).
    if (code == kReqPcmSetParams) {
      if (req.size() < kPcmSetParamsBytes) {
        CompleteControlChain(transport, chain.head_idx, writable_descs, kStatusBadMsg);
        continue;
      }

      const uint32_t stream_id = ReadLe32(req.data() + 4U);
      const uint32_t buffer_bytes = ReadLe32(req.data() + 8U);
      const uint32_t period_bytes = ReadLe32(req.data() + 12U);
      const uint32_t features = ReadLe32(req.data() + 16U);
      const uint8_t channels = req[20];
      const uint8_t wire_fmt = req[21];
      const uint8_t wire_rate = req[22];

      AudioSampleFormat fmt = AudioSampleFormat::S16_LE;
      uint32_t rate_hz = 0U;
      if (stream_id >= kNumStreams || channels < 1U || channels > 2U ||
          !DecodePcmFormat(wire_fmt, fmt) || !DecodePcmRate(wire_rate, rate_hz)) {
        CompleteControlChain(transport, chain.head_idx, writable_descs, kStatusNotSupp);
        continue;
      }

      if (features != 0U) {
        CompleteControlChain(transport, chain.head_idx, writable_descs, kStatusNotSupp);
        continue;
      }

      AudioStreamParams next_params{};
      next_params.sample_rate = rate_hz;
      next_params.channels = channels;
      next_params.format = fmt;
      next_params.buffer_bytes = buffer_bytes;
      next_params.period_bytes = period_bytes;

      const uint32_t frame_bytes = next_params.BytesPerFrame();
      if (period_bytes == 0U || period_bytes > kMaxPeriodBytes || buffer_bytes < period_bytes ||
          buffer_bytes > kMaxBufferBytes || (period_bytes % frame_bytes) != 0U ||
          (buffer_bytes % frame_bytes) != 0U) {
        CompleteControlChain(transport, chain.head_idx, writable_descs, kStatusBadMsg);
        continue;
      }

      if (stream_state_ == StreamState::RUNNING) {
        CompleteControlChain(transport, chain.head_idx, writable_descs, kStatusIoErr);
        continue;
      }

      params_ = next_params;
      if (stream_state_ == StreamState::PREPARED && sink_ != nullptr) {
        // Release prior prepared host resources asynchronously before settling
        // into `PARAMS_SET` so any pre-filled `txq` buffers drain cleanly first.
        const uint64_t token = next_token_++;
        pending_ctrl_.emplace(token, PendingControl{
                                         .head_index = chain.head_idx,
                                         .status_descs = std::move(writable_descs),
                                         .target_state = StreamState::PARAMS_SET,
                                         .reset_gen = reset_gen_.load(std::memory_order_acquire),
                                     });
        sink_->Release(stream_id, token);
      } else {
        stream_state_ = StreamState::PARAMS_SET;
        CompleteControlChain(transport, chain.head_idx, writable_descs, kStatusOk);
      }
      continue;
    }

    // 3. Async PCM lifecycle commands (`PREPARE` / `START` / `STOP` / `RELEASE`).
    if (code == kReqPcmPrepare || code == kReqPcmStart || code == kReqPcmStop ||
        code == kReqPcmRelease) {
      if (req.size() < kPcmHdrBytes) {
        CompleteControlChain(transport, chain.head_idx, writable_descs, kStatusBadMsg);
        continue;
      }

      const uint32_t stream_id = ReadLe32(req.data() + 4U);
      if (stream_id >= kNumStreams) {
        CompleteControlChain(transport, chain.head_idx, writable_descs, kStatusBadMsg);
        continue;
      }

      if (sink_ == nullptr) {
        CompleteControlChain(transport, chain.head_idx, writable_descs, kStatusIoErr);
        continue;
      }

      if (code == kReqPcmPrepare) {
        if (stream_state_ != StreamState::PARAMS_SET && stream_state_ != StreamState::PREPARED) {
          CompleteControlChain(transport, chain.head_idx, writable_descs, kStatusIoErr);
          continue;
        }
        const uint64_t token = next_token_++;
        pending_ctrl_.emplace(token, PendingControl{
                                         .head_index = chain.head_idx,
                                         .status_descs = std::move(writable_descs),
                                         .target_state = StreamState::PREPARED,
                                         .reset_gen = reset_gen_.load(std::memory_order_acquire),
                                     });
        sink_->Prepare(stream_id, token, params_);
        continue;
      }

      if (code == kReqPcmStart) {
        if (stream_state_ != StreamState::PREPARED) {
          CompleteControlChain(transport, chain.head_idx, writable_descs, kStatusIoErr);
          continue;
        }
        const uint64_t token = next_token_++;
        pending_ctrl_.emplace(token, PendingControl{
                                         .head_index = chain.head_idx,
                                         .status_descs = std::move(writable_descs),
                                         .target_state = StreamState::RUNNING,
                                         .reset_gen = reset_gen_.load(std::memory_order_acquire),
                                     });
        sink_->Start(stream_id, token);
        continue;
      }

      if (code == kReqPcmStop) {
        if (stream_state_ == StreamState::PREPARED) {
          CompleteControlChain(transport, chain.head_idx, writable_descs, kStatusOk);
          continue;
        }
        if (stream_state_ != StreamState::RUNNING) {
          CompleteControlChain(transport, chain.head_idx, writable_descs, kStatusIoErr);
          continue;
        }
        const uint64_t token = next_token_++;
        pending_ctrl_.emplace(token, PendingControl{
                                         .head_index = chain.head_idx,
                                         .status_descs = std::move(writable_descs),
                                         .target_state = StreamState::PREPARED,
                                         .reset_gen = reset_gen_.load(std::memory_order_acquire),
                                     });
        sink_->Stop(stream_id, token);
        continue;
      }

      // `kReqPcmRelease`: allowed in `PREPARED`, `RUNNING`, `PARAMS_SET`, and
      // idempotently in `IDLE` so ALSA `hw_free()` never fails.
      if (stream_state_ == StreamState::IDLE || stream_state_ == StreamState::PARAMS_SET) {
        stream_state_ = StreamState::IDLE;
        CompleteControlChain(transport, chain.head_idx, writable_descs, kStatusOk);
        continue;
      }

      const uint64_t token = next_token_++;
      pending_ctrl_.emplace(token, PendingControl{
                                       .head_index = chain.head_idx,
                                       .status_descs = std::move(writable_descs),
                                       .target_state = StreamState::IDLE,
                                       .reset_gen = reset_gen_.load(std::memory_order_acquire),
                                   });
      sink_->Release(stream_id, token);
      continue;
    }

    CompleteControlChain(transport, chain.head_idx, writable_descs, kStatusNotSupp);
  }
}

void VirtioSndBackend::ProcessTxQueue(VirtioTransportAccess& transport) {
  VirtqChain chain;
  while (transport.PopAvail(kQueueTx, chain)) {
    VirtqDescriptorPartition part{};
    if (!chain.Partition(kPcmXferHdrBytes + kMaxPcmXferBytes, kMaxControlRespBytes, part) ||
        part.total_readable < kPcmXferHdrBytes || part.total_writable < kPcmStatusBytes) {
      if (transport.PushUsed(kQueueTx, chain.head_idx, 0U)) {
        transport.RaiseUsedIrq();
      }
      continue;
    }

    std::vector<VirtqDesc> writable_descs(
        chain.descs.begin() + static_cast<ptrdiff_t>(part.write_start), chain.descs.end());

    if (sink_ == nullptr ||
        (stream_state_ != StreamState::PREPARED && stream_state_ != StreamState::RUNNING)) {
      CompleteTxChain(transport, chain.head_idx, writable_descs, kStatusIoErr, 0U);
      continue;
    }

    std::vector<uint8_t> raw;
    if (!chain.GatherReadable(transport, raw, kPcmXferHdrBytes + kMaxPcmXferBytes, 0U,
                              part.write_start) ||
        raw.size() <= kPcmXferHdrBytes) {
      CompleteTxChain(transport, chain.head_idx, writable_descs, kStatusBadMsg, 0U);
      continue;
    }

    const uint32_t stream_id = ReadLe32(raw.data());
    const size_t pcm_len = raw.size() - kPcmXferHdrBytes;
    const uint32_t frame_bytes = params_.BytesPerFrame();
    if (stream_id >= kNumStreams || frame_bytes == 0U || (pcm_len % frame_bytes) != 0U) {
      CompleteTxChain(transport, chain.head_idx, writable_descs, kStatusBadMsg, 0U);
      continue;
    }

    if (pending_tx_.size() >= kMaxInFlightTx ||
        pcm_len > kMaxTotalInFlightBytes - total_in_flight_bytes_) {
      CompleteTxChain(transport, chain.head_idx, writable_descs, kStatusIoErr, 0U);
      continue;
    }

    std::vector<uint8_t> pcm_bytes(raw.begin() + static_cast<ptrdiff_t>(kPcmXferHdrBytes),
                                   raw.end());
    const uint64_t token = next_token_++;
    total_in_flight_bytes_ += pcm_len;
    pending_tx_.emplace(token, PendingTx{
                                   .head_index = chain.head_idx,
                                   .status_descs = std::move(writable_descs),
                                   .payload_bytes = pcm_len,
                                   .reset_gen = reset_gen_.load(std::memory_order_acquire),
                               });
    sink_->SubmitPcm(stream_id, token, std::move(pcm_bytes));
  }
}

void VirtioSndBackend::ProcessRxQueue(VirtioTransportAccess& transport) {
  // Capture streams are not advertised (`stream 0` is `OUTPUT`), but per
  // VirtIO 1.2 §5.14.6.8.2 any unexpected `rxq` submission receives an 8-byte
  // `virtio_snd_pcm_status` at the very end of the writable buffer.
  VirtqChain chain;
  while (transport.PopAvail(kQueueRx, chain)) {
    VirtqDescriptorPartition part{};
    if (!chain.Partition(kMaxControlReqBytes, kMaxPcmXferBytes + kPcmStatusBytes, part) ||
        part.total_writable < kPcmStatusBytes) {
      if (transport.PushUsed(kQueueRx, chain.head_idx, 0U)) {
        transport.RaiseUsedIrq();
      }
      continue;
    }

    std::vector<VirtqDesc> writable_descs(
        chain.descs.begin() + static_cast<ptrdiff_t>(part.write_start), chain.descs.end());

    std::array<uint8_t, kPcmStatusBytes> status{};
    WriteLe32(status.data() + 0U, kStatusNotSupp);
    WriteLe32(status.data() + 4U, 0U);

    const size_t status_offset = part.total_writable - kPcmStatusBytes;
    size_t end_written = 0U;
    (void)WriteWritableAtOffset(transport, writable_descs, status_offset, status, end_written);
    if (transport.PushUsed(kQueueRx, chain.head_idx, static_cast<uint32_t>(end_written))) {
      transport.RaiseUsedIrq();
    }
  }
}

void VirtioSndBackend::OnControlComplete(uint64_t ctrl_token, bool ok) {
  if (transport_ == nullptr) {
    return;
  }

  transport_->WithLockedAccess([&](VirtioTransportAccess& access) {
    const auto it = pending_ctrl_.find(ctrl_token);
    if (it == pending_ctrl_.end()) {
      return;
    }

    PendingControl req = std::move(it->second);
    pending_ctrl_.erase(it);

    if (req.reset_gen != reset_gen_.load(std::memory_order_acquire)) {
      return;
    }

    if (ok) {
      stream_state_ = req.target_state;
    }

    CompleteControlChain(access, req.head_index, req.status_descs, ok ? kStatusOk : kStatusIoErr);
  });
}

void VirtioSndBackend::OnPcmComplete(uint64_t pcm_token, bool ok, uint32_t latency_bytes) {
  if (transport_ == nullptr) {
    return;
  }

  transport_->WithLockedAccess([&](VirtioTransportAccess& access) {
    const auto it = pending_tx_.find(pcm_token);
    if (it == pending_tx_.end()) {
      return;
    }

    PendingTx tx = std::move(it->second);
    pending_tx_.erase(it);
    total_in_flight_bytes_ = (total_in_flight_bytes_ >= tx.payload_bytes)
                                 ? (total_in_flight_bytes_ - tx.payload_bytes)
                                 : 0U;

    if (tx.reset_gen != reset_gen_.load(std::memory_order_acquire)) {
      return;
    }

    CompleteTxChain(access, tx.head_index, tx.status_descs, ok ? kStatusOk : kStatusIoErr,
                    latency_bytes);
  });
}

}  // namespace prism
