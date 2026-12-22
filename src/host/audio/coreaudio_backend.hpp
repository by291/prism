#pragma once

// =============================================================================
// host/audio/coreaudio_backend.hpp — OS-Header-Free CoreAudio Output pImpl
// =============================================================================
//
// Encapsulates macOS `AudioToolbox` (`AudioQueue`) playback behind a strict
// pImpl boundary so `<AudioToolbox/AudioToolbox.h>` never leaks into any `.hpp`
// header under `src/`. On non-Apple platforms, compiles as a trivial no-op
// whose `Prepare()` returns `false`.
//
// CONCURRENCY & LOCK ORDERING:
//   - All public methods (`Prepare`, `Start`, `SubmitPcm`, `StopAndDispose`,
//     `DrainCompletions`, `IsActive`, `TakeFallbackNeeded`,
//     `SetPcmCompleteCallback`) are owned by the `IoEventLoop` thread.
//   - Internal `ca_mu_` is a leaf lock shared between the `IoEventLoop` thread
//     and CoreAudio's real-time output callback. It is NEVER held across
//     `AudioQueue*` API calls or while invoking either injected callback.
//   - `SetWakeCallback()` updates the callback copied under `ca_mu_` by the
//     real-time output callback; callers must pass a non-blocking, token-guarded
//     function that posts onto `IoEventLoop`.
// =============================================================================

#include <cstdint>
#include <functional>
#include <memory>
#include <vector>

#include "host/audio/audio_backend.hpp"

namespace prism {

// Opaque CoreAudio `AudioQueue` output wrapper (no-op stub off macOS).
class CoreAudioOutput {
 public:
  // Non-blocking wakeup invoked from CoreAudio's real-time thread outside
  // `ca_mu_` when completed PCM buffers are ready to drain on `IoEventLoop`.
  using WakeCallback = std::function<void()>;

  // Invoked strictly on the `IoEventLoop` thread outside `ca_mu_` for completed
  // or cancelled PCM buffers.
  using PcmCompleteCallback =
      std::function<void(uint64_t pcm_token, bool ok, uint32_t latency_bytes)>;

  CoreAudioOutput();
  ~CoreAudioOutput();

  CoreAudioOutput(const CoreAudioOutput&) = delete;
  CoreAudioOutput& operator=(const CoreAudioOutput&) = delete;

  void SetWakeCallback(WakeCallback cb);
  void SetPcmCompleteCallback(PcmCompleteCallback cb);

  // Disposes any previous queue and creates a new `AudioQueue` for `params`.
  // Returns `false` on failure (sets `TakeFallbackNeeded()` on Apple hosts).
  bool Prepare(const AudioStreamParams& params);

  // Starts the prepared `AudioQueue`. Returns `false` if unprepared or if
  // `AudioQueueStart` fails (sets `TakeFallbackNeeded()` on `AudioQueueStart`
  // failure so `AUTO` mode can fall back to paced null).
  bool Start();

  // Enqueues one PCM period onto a free slot or appends it to the waiting FIFO.
  // Returns `false` only on synchronous CoreAudio failure or stopping state.
  bool SubmitPcm(uint64_t pcm_token, std::vector<uint8_t> pcm_bytes);

  // Stops the queue outside `ca_mu_` (waiting for any in-flight real-time
  // callback to return), optionally disposes it, and optionally emits completed
  // followed by cancelled PCM callbacks in submission order.
  void StopAndDispose(bool dispose_queue, bool emit_completions);

  // Drains completed PCM tokens outside `ca_mu_` and refills free hardware
  // slots from the waiting FIFO. Must run on the `IoEventLoop` thread.
  void DrainCompletions();

  // Returns `true` when an `AudioQueue` instance is currently allocated.
  bool IsActive() const noexcept;

  // Returns and clears whether the last `Prepare()` / `Start()` failure
  // indicates an unavailable audio output device suitable for paced-null
  // fallback in `AUTO` mode.
  bool TakeFallbackNeeded() noexcept;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace prism
