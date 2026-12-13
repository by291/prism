#pragma once

// =============================================================================
// hw/virtio/virtio_snd.hpp — VirtIO 1.2 §5.14 Sound Device Backend (`DeviceID=25`)
// =============================================================================
//
// Implements a transport-agnostic VirtIO 1.2 §5.14 Sound Device (`VIRTIO_ID_SOUND`
// = 25, PCI `0x1AF4:0x1059` / class `0x040100`) advertising one stereo PCM
// playback stream (`stream_id = 0`, `S16_LE` / `S32_LE` / `FLOAT_LE`,
// `8000..48000 Hz`, stereo `FL`/`FR` channel map) over four virtqueues:
//   - Queue 0 (`controlq`, 64): synchronous query/config commands (`PCM_INFO`,
//     `CHMAP_INFO`, `SET_PARAMS`) and non-blocking async lifecycle commands
//     (`PREPARE`, `START`, `STOP`, `RELEASE`) completed via `AudioSink`.
//   - Queue 1 (`eventq`, 16):   optional async device events (no-op on notify
//     while Linux `virtsnd_event_populate()` pre-fills writable buffers).
//   - Queue 2 (`txq`, 128):     asynchronous real-time-paced PCM playback
//     periods completed by `AudioSink` as hardware/timers consume them.
//   - Queue 3 (`rxq`, 16):      present per §5.14.2; returns `NOT_SUPP` in the
//     final 8 writable bytes if unexpectedly notified.
//
// LOCK ORDER & LIFECYCLE INVARIANTS:
//   - `OnQueueNotify()` runs under `VirtioTransport::mu_` and NEVER performs
//     blocking host audio, file I/O, or `IoEventLoop::RunOnLoopSync` calls.
//   - `OnReset()` sets `needs_sink_reset_` and bumps `reset_gen_` non-blockingly;
//     `DrainAsync()` (outside `mu_`) resets `AudioSink` only when
//     `needs_sink_reset_` was armed, preserving `VirtBoard::DrainAsyncIo()`.
// =============================================================================

#include <atomic>
#include <cstdint>
#include <span>
#include <unordered_map>
#include <vector>

#include "host/audio/audio_backend.hpp"
#include "hw/virtio/virtio_transport.hpp"

namespace prism {

// VirtIO 1.2 §5.14 Sound device backend driving an abstract `AudioSink`.
class VirtioSndBackend final : public VirtioDeviceBackend {
 public:
  // VirtIO 1.2 §5.14 identity, virtqueue indices, and capacity bounds.
  static constexpr uint32_t kDeviceIdSnd = 25U;
  static constexpr uint32_t kQueueControl = 0U;
  static constexpr uint32_t kQueueEvent = 1U;
  static constexpr uint32_t kQueueTx = 2U;
  static constexpr uint32_t kQueueRx = 3U;
  static constexpr uint32_t kNumQueues = 4U;

  static constexpr uint16_t kControlQueueSize = 64U;
  static constexpr uint16_t kEventQueueSize = 16U;
  static constexpr uint16_t kTxQueueSize = 128U;
  static constexpr uint16_t kRxQueueSize = 16U;

  // Bounded host memory caps guarding against malicious guest descriptors.
  static constexpr uint32_t kMaxBufferBytes = 4U * 1024U * 1024U;
  static constexpr uint32_t kMaxPeriodBytes = 1U * 1024U * 1024U;
  static constexpr uint32_t kMaxPcmXferBytes = 1U * 1024U * 1024U;
  static constexpr size_t kMaxInFlightTx = kTxQueueSize;
  static constexpr size_t kMaxTotalInFlightBytes = 16U * 1024U * 1024U;

  // VirtIO 1.2 §5.14.6 control request codes.
  static constexpr uint32_t kReqJackInfo = 0x0001U;
  static constexpr uint32_t kReqJackRemap = 0x0002U;
  static constexpr uint32_t kReqPcmInfo = 0x0100U;
  static constexpr uint32_t kReqPcmSetParams = 0x0101U;
  static constexpr uint32_t kReqPcmPrepare = 0x0102U;
  static constexpr uint32_t kReqPcmRelease = 0x0103U;
  static constexpr uint32_t kReqPcmStart = 0x0104U;
  static constexpr uint32_t kReqPcmStop = 0x0105U;
  static constexpr uint32_t kReqChmapInfo = 0x0200U;

  // VirtIO 1.2 §5.14.6 status codes.
  static constexpr uint32_t kStatusOk = 0x8000U;
  static constexpr uint32_t kStatusBadMsg = 0x8001U;
  static constexpr uint32_t kStatusNotSupp = 0x8002U;
  static constexpr uint32_t kStatusIoErr = 0x8003U;

  // VirtIO 1.2 §5.14.6.6 dataflow directions, PCM formats, rates, and chmaps.
  static constexpr uint8_t kDirOutput = 0U;
  static constexpr uint8_t kDirInput = 1U;

  static constexpr uint8_t kFmtS16 = 5U;
  static constexpr uint8_t kFmtS32 = 17U;
  static constexpr uint8_t kFmtFloat = 19U;

  static constexpr uint8_t kRate8000 = 1U;
  static constexpr uint8_t kRate11025 = 2U;
  static constexpr uint8_t kRate16000 = 3U;
  static constexpr uint8_t kRate22050 = 4U;
  static constexpr uint8_t kRate32000 = 5U;
  static constexpr uint8_t kRate44100 = 6U;
  static constexpr uint8_t kRate48000 = 7U;

  static constexpr uint8_t kChmapFl = 3U;
  static constexpr uint8_t kChmapFr = 4U;

  // `sink` must remain alive for the lifetime of this backend (or until
  // `~VirtioSndBackend()` unregisters its callbacks).
  explicit VirtioSndBackend(AudioSink* sink);
  ~VirtioSndBackend() override;

  VirtioSndBackend(const VirtioSndBackend&) = delete;
  VirtioSndBackend& operator=(const VirtioSndBackend&) = delete;

  // Binds the owning `VirtioTransport` so async `AudioSink` completions can
  // acquire `WithLockedAccess()` and return descriptors to guest virtqueues.
  void AttachTransport(VirtioTransport* transport);

  // `VirtioDeviceBackend` overrides.
  uint32_t DeviceId() const noexcept override { return kDeviceIdSnd; }
  uint64_t DeviceFeatures() const noexcept override { return 0ULL; }
  std::span<const VirtqueueConfig> QueueConfigs() const noexcept override;
  uint64_t ReadConfig(uint64_t offset, uint8_t size) const override;
  void WriteConfig(uint64_t offset, uint8_t size, uint64_t value) override;
  void OnQueueNotify(uint32_t queue_idx, VirtioTransportAccess& transport) override;
  void OnReset() override;
  void DrainAsync() override;

 private:
  enum class StreamState : uint8_t {
    IDLE,
    PARAMS_SET,
    PREPARED,
    RUNNING,
  };

  struct PendingControl {
    uint16_t head_index = 0U;
    std::vector<VirtqDesc> status_descs;
    StreamState target_state = StreamState::IDLE;
    uint64_t reset_gen = 0ULL;
  };

  struct PendingTx {
    uint16_t head_index = 0U;
    std::vector<VirtqDesc> status_descs;
    size_t payload_bytes = 0U;
    uint64_t reset_gen = 0ULL;
  };

  void ProcessControlQueue(VirtioTransportAccess& transport);
  void ProcessTxQueue(VirtioTransportAccess& transport);
  void ProcessRxQueue(VirtioTransportAccess& transport);

  void CompleteControlChain(VirtioTransportAccess& transport, uint16_t head_index,
                            const std::vector<VirtqDesc>& writable_descs, uint32_t status_code);
  void CompleteControlPayload(VirtioTransportAccess& transport, uint16_t head_index,
                              const std::vector<VirtqDesc>& writable_descs,
                              const std::vector<uint8_t>& payload);
  void CompleteTxChain(VirtioTransportAccess& transport, uint16_t head_index,
                       const std::vector<VirtqDesc>& writable_descs, uint32_t status_code,
                       uint32_t latency_bytes);

  void OnControlComplete(uint64_t ctrl_token, bool ok);
  void OnPcmComplete(uint64_t pcm_token, bool ok, uint32_t latency_bytes);

  AudioSink* sink_ = nullptr;
  VirtioTransport* transport_ = nullptr;

  // All fields below except `reset_gen_` and `needs_sink_reset_` are accessed
  // strictly under `VirtioTransport::mu_` (inside `OnQueueNotify`, `OnReset`,
  // or `WithLockedAccess` completion handlers).
  StreamState stream_state_ = StreamState::IDLE;
  AudioStreamParams params_{};
  uint64_t next_token_ = 1ULL;
  size_t total_in_flight_bytes_ = 0U;
  std::unordered_map<uint64_t, PendingControl> pending_ctrl_;
  std::unordered_map<uint64_t, PendingTx> pending_tx_;

  std::atomic<uint64_t> reset_gen_{0ULL};
  std::atomic<bool> needs_sink_reset_{false};
};

}  // namespace prism
