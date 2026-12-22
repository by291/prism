#pragma once

// =============================================================================
// host/audio/host_audio_backend.hpp — Layer 3 Host Audio Sink (CoreAudio / Null / WAV)
// =============================================================================
//
// Concrete Layer 3 implementation of `AudioSink` bridging `VirtioSndBackend`
// (Layer 2) with `IoEventLoop` (Layer 1) and native host audio playback:
//   - Zero external package dependencies: links macOS system
//     `AudioToolbox.framework` (`AudioQueue`) on Apple platforms behind a pImpl
//     boundary, and provides cross-platform `IoEventLoop`-paced `null` and
//     `wav:<path>` sinks everywhere.
//   - Non-blocking `AudioSink` entry points: `Prepare`, `Start`, `Stop`,
//     `Release`, and `SubmitPcm` marshal asynchronously onto the `IoEventLoop`
//     thread via `IoEventLoop::Post()`, never acquiring OS audio locks or
//     calling `IoEventLoop::RunOnLoopSync()` while the caller holds
//     `VirtioTransport::mu_`.
//   - Strict VirtIO 1.2 §5.14.6.6.5 completion ordering: `Stop` and `Release`
//     always drain every uncompleted `SubmitPcm` token before invoking the
//     control completion callback.
//   - Warm-reboot safe: `Reset()` cancels timers, stops/disposes any active
//     `AudioQueue`, flushes the WAV header, and clears stale tokens while
//     preserving `IoEventLoop` attachment for the rebooted guest.
//
// LOCK ORDERING (verified acyclic for TSan):
//   - `VirtioTransport::mu_` -> `HostAudioBackend::post_mu_` -> `IoEventLoop::task_mu_`
//   - `HostAudioBackend::cb_mu_` is a leaf lock copied before invoking callbacks
//     on the `IoEventLoop` thread outside all locks.
//   - On Apple hosts, `ca_mu_` is a leaf lock shared between the `IoEventLoop`
//     thread and CoreAudio's real-time callback thread. CoreAudio callbacks
//     never touch `VirtioTransport::mu_` or `cb_mu_`, and `AudioQueueStop(...,
//     true)` is always called outside `ca_mu_` on the `IoEventLoop` thread.
//
// HEADER HYGIENE: keeps `<AudioToolbox/AudioToolbox.h>` strictly private inside
// `src/host/audio/host_audio_backend.cpp`.
// =============================================================================

#include <cstdint>
#include <memory>
#include <vector>

#include "core/status.hpp"
#include "host/audio/audio_backend.hpp"
#include "host/audio/audio_config.hpp"
#include "host/io/io_event_loop.hpp"

namespace prism {

// Event-driven host audio backend implementing `AudioSink`.
class HostAudioBackend final : public AudioSink {
 public:
  // Creates and validates a host audio backend from `cfg`:
  //   - Rejects `AudioBackendKind::NONE` (callers should omit mounting).
  //   - Rejects `AudioBackendKind::COREAUDIO` on non-Apple hosts (`UNIMPLEMENTED`).
  //   - Resolves `AudioBackendKind::AUTO` to `COREAUDIO` on Apple hosts (with
  //     runtime fallback to `NULL_SINK` if `AudioQueueNewOutput` fails on a
  //     headless host) and `NULL_SINK` on other platforms.
  //   - Eagerly opens/truncates `cfg.wav_path` on `AudioBackendKind::WAV`.
  static Result<std::unique_ptr<HostAudioBackend>> Create(const AudioConfig& cfg);

  ~HostAudioBackend() override;

  HostAudioBackend(const HostAudioBackend&) = delete;
  HostAudioBackend& operator=(const HostAudioBackend&) = delete;

  // Attaches this backend to `loop` so posted commands and pacing timers execute
  // on `loop`'s thread. Must be called before starting guest execution.
  void AttachToEventLoop(IoEventLoop& loop);

  // Detaches synchronously from `IoEventLoop` via `RunOnLoopSync()`, stopping
  // any active `AudioQueue`, cancelling timers, and flushing WAV headers so no
  // callbacks remain in flight after return. Safe to call multiple times.
  void DetachFromEventLoop();

  // Returns `true` while a playback stream is actively running or async
  // control/PCM work is still queued on `IoEventLoop`. Wired into `Machine`
  // WFI wake checks so headless guests waiting on audio IRQs never halt early.
  bool HasActiveStream() const noexcept;

  // Effective runtime backend kind (`AUTO` resolved to `COREAUDIO` or
  // `NULL_SINK`; reflects any headless CoreAudio fallback).
  AudioBackendKind EffectiveKind() const noexcept;

  // `AudioSink` implementation.
  void SetControlCompleteCallback(AudioControlCompleteCallback cb) override;
  void SetPcmCompleteCallback(AudioPcmCompleteCallback cb) override;
  void Prepare(uint32_t stream_id, uint64_t ctrl_token, const AudioStreamParams& params) override;
  void Start(uint32_t stream_id, uint64_t ctrl_token) override;
  void Stop(uint32_t stream_id, uint64_t ctrl_token) override;
  void Release(uint32_t stream_id, uint64_t ctrl_token) override;
  void SubmitPcm(uint32_t stream_id, uint64_t pcm_token, std::vector<uint8_t> pcm_bytes) override;
  void Reset() override;

 private:
  struct Impl;
  explicit HostAudioBackend(std::unique_ptr<Impl> impl);

  std::unique_ptr<Impl> impl_;
};

}  // namespace prism
