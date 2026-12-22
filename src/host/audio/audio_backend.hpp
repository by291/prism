#pragma once

// =============================================================================
// host/audio/audio_backend.hpp — Abstract Host Audio Sink Contract (Layer 2)
// =============================================================================
//
// Decouples Layer 2 `VirtioSndBackend` from concrete Layer 3 host audio
// implementations (such as `HostAudioBackend` in `src/host/audio/` backed by macOS
// CoreAudio `AudioQueue`, `IoEventLoop`-paced `null`, or `.wav` capture).
//
// CONCURRENCY & LOCK-ORDER CONTRACT:
//   - `Prepare()`, `Start()`, `Stop()`, `Release()`, and `SubmitPcm()` are
//     strictly non-blocking and safe to invoke while holding
//     `VirtioTransport::mu_`. Concrete implementations marshal all blocking
//     host audio / file / timer work onto `IoEventLoop` via `Post()`.
//   - Registered `AudioControlCompleteCallback` and `AudioPcmCompleteCallback`
//     are invoked strictly on the `IoEventLoop` thread outside
//     `VirtioTransport::mu_`.
//   - `Stop()` and `Release()` guarantee that every previously submitted
//     `pcm_token` for `stream_id` has had its `AudioPcmCompleteCallback`
//     invoked strictly BEFORE `ctrl_token`'s `AudioControlCompleteCallback`
//     completes (matching Linux `virtsnd_pcm_sync_stop` expectations).
//   - `Reset()` MUST be called strictly OUTSIDE `VirtioTransport::mu_` (from
//     `VirtioSndBackend::DrainAsync()` or warm reboot). It is safe to call
//     both while `IoEventLoop` is running and while stopped/detached, and
//     guarantees zero stale callbacks remain in flight after return.
// =============================================================================

#include <cstdint>
#include <functional>
#include <vector>

#include "core/status.hpp"

namespace prism {

// Supported interleaved linear PCM sample formats exposed to VirtIO-snd guests.
enum class AudioSampleFormat : uint8_t {
  S16_LE,    // 16-bit signed integer little-endian (2 bytes/sample)
  S32_LE,    // 32-bit signed integer little-endian (4 bytes/sample)
  FLOAT_LE,  // 32-bit IEEE 754 float little-endian (4 bytes/sample)
};

// Negotiated PCM stream parameters configured via `VIRTIO_SND_R_PCM_SET_PARAMS`.
struct AudioStreamParams {
  uint32_t sample_rate = 48000U;
  uint8_t channels = 2U;  // 1 (mono) or 2 (stereo)
  AudioSampleFormat format = AudioSampleFormat::S16_LE;
  uint32_t buffer_bytes = 0U;
  uint32_t period_bytes = 0U;

  constexpr uint32_t BytesPerSample() const noexcept {
    return (format == AudioSampleFormat::S16_LE) ? 2U : 4U;
  }

  constexpr uint32_t BytesPerFrame() const noexcept {
    return BytesPerSample() * static_cast<uint32_t>(channels);
  }

  constexpr uint32_t BytesPerSecond() const noexcept { return BytesPerFrame() * sample_rate; }
};

// Invoked asynchronously on `IoEventLoop` when a host PCM lifecycle command
// (`Prepare` / `Start` / `Stop` / `Release`) completes.
using AudioControlCompleteCallback = std::function<void(uint64_t ctrl_token, bool ok)>;

// Invoked asynchronously on `IoEventLoop` when a submitted PCM playback buffer
// has finished playing (or been drained during `Stop`/`Release`).
using AudioPcmCompleteCallback =
    std::function<void(uint64_t pcm_token, bool ok, uint32_t latency_bytes)>;

// Abstract host audio output sink consumed by `VirtioSndBackend`.
class AudioSink {
 public:
  virtual ~AudioSink() = default;

  // Registers callbacks invoked strictly on the `IoEventLoop` thread outside
  // `VirtioTransport::mu_`. Passing empty callbacks unregisters them.
  virtual void SetControlCompleteCallback(AudioControlCompleteCallback cb) = 0;
  virtual void SetPcmCompleteCallback(AudioPcmCompleteCallback cb) = 0;

  // Non-blocking async PCM lifecycle requests (safe under `VirtioTransport::mu_`).
  virtual void Prepare(uint32_t stream_id, uint64_t ctrl_token,
                       const AudioStreamParams& params) = 0;
  virtual void Start(uint32_t stream_id, uint64_t ctrl_token) = 0;
  virtual void Stop(uint32_t stream_id, uint64_t ctrl_token) = 0;
  virtual void Release(uint32_t stream_id, uint64_t ctrl_token) = 0;

  // Non-blocking submission of one interleaved PCM period buffer (`pcm_token`
  // uniquely identifies the in-flight `txq` descriptor chain). May be called
  // in `PREPARED` (pre-fill before `Start`) or `RUNNING` state.
  virtual void SubmitPcm(uint32_t stream_id, uint64_t pcm_token,
                         std::vector<uint8_t> pcm_bytes) = 0;

  // Synchronous hard reset (MUST be called strictly outside `VirtioTransport::mu_`).
  // Stops playback, cancels timers/buffers, synchronizes with `IoEventLoop` so
  // zero stale callbacks fire after return, and preserves event-loop attachment.
  virtual void Reset() = 0;
};

}  // namespace prism
