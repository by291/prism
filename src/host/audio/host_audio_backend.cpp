// =============================================================================
// host/audio/host_audio_backend.cpp — Layer 3 Host Audio Backend Orchestrator
// =============================================================================
//
// Composes `CoreAudioOutput` (macOS `AudioQueue`, pImpl-isolated) and
// `WavAudioWriter` (RIFF/WAVE capture) with `IoEventLoop`-paced real-time
// playback (`NULL_SINK` / `WAV`), providing non-blocking async command posting
// and headless CoreAudio fallback to paced null in `AUTO` mode.
//
// THREADING INVARIANT:
//   - Every `AudioSink` command (`Prepare`, `Start`, `Stop`, `Release`,
//     `SubmitPcm`) immediately posts a token-guarded task onto `IoEventLoop`
//     without blocking, so callers holding `VirtioTransport::mu_` never contend
//     with OS audio frameworks or synchronous loop barriers.
//   - All `CoreAudioOutput` lifecycle calls, `IoEventLoop` timer calls, and WAV
//     file writes execute single-threaded on the `IoEventLoop` thread.
//   - Lock order: `post_mu_` is never held while calling `CoreAudioOutput`
//     methods (which acquire leaf lock `ca_mu_`), and `cb_mu_` is a leaf lock
//     copied before invoking user callbacks outside all locks.
// =============================================================================

#include "host/audio/host_audio_backend.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <limits>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

#include "host/audio/coreaudio_backend.hpp"
#include "host/audio/wav_audio_backend.hpp"

namespace prism {

namespace {

using SteadyClock = std::chrono::steady_clock;

// Snap monotonic pacing deadlines if the host stalled for >200 ms (e.g., host
// sleep or debugger pause) so catch-up bursts stay bounded.
constexpr auto kMaxPacingCatchupLag = std::chrono::milliseconds(200);

bool WavFormatMatches(const AudioStreamParams& a, const AudioStreamParams& b) noexcept {
  return a.sample_rate == b.sample_rate && a.channels == b.channels && a.format == b.format;
}

uint64_t ComputeBufferDurationNs(size_t byte_count, const AudioStreamParams& params) noexcept {
  const uint64_t bytes_per_sec = static_cast<uint64_t>(params.BytesPerSecond());
  if (byte_count == 0U || bytes_per_sec == 0ULL) {
    return 0ULL;
  }

  // Compute `(byte_count * 1e9) / bytes_per_sec` in portable standard C++20
  // 64-bit arithmetic without `__int128` extensions (clean under `-Wpedantic`).
  constexpr uint64_t kNsPerSec = 1'000'000'000ULL;
  const uint64_t bytes = static_cast<uint64_t>(byte_count);
  const uint64_t whole_secs = bytes / bytes_per_sec;
  const uint64_t rem_bytes = bytes % bytes_per_sec;
  const uint64_t frac_ns = (rem_bytes <= std::numeric_limits<uint64_t>::max() / kNsPerSec)
                               ? ((rem_bytes * kNsPerSec) / bytes_per_sec)
                               : (rem_bytes / std::max<uint64_t>(1ULL, bytes_per_sec / kNsPerSec));
  return whole_secs * kNsPerSec + frac_ns;
}

}  // namespace

struct HostAudioBackend::Impl {
  struct PendingPcm {
    uint64_t token = 0ULL;
    std::vector<uint8_t> bytes;
  };

  AudioBackendKind requested_kind = AudioBackendKind::NULL_SINK;
  std::atomic<AudioBackendKind> effective_kind{AudioBackendKind::NULL_SINK};

  // Cross-thread dispatch state guarded by `post_mu_` (leaf lock over
  // `IoEventLoop::Post`, never held across `RunOnLoopSync` or `ca_mu_`).
  mutable std::mutex post_mu_;
  IoEventLoop* attached_loop_ = nullptr;
  std::shared_ptr<std::atomic<bool>> attach_token_ = std::make_shared<std::atomic<bool>>(false);
  std::shared_ptr<std::atomic<bool>> reset_token_ = std::make_shared<std::atomic<bool>>(true);
  std::shared_ptr<std::atomic<uint64_t>> pending_ops_ = std::make_shared<std::atomic<uint64_t>>(0U);

  // Leaf lock protecting registered completion callbacks (copied before invoke).
  mutable std::mutex cb_mu_;
  AudioControlCompleteCallback ctrl_cb_;
  AudioPcmCompleteCallback pcm_cb_;

  // Set true while playback is active (`StartOnLoop` .. `Stop/Release/Reset`).
  std::atomic<bool> stream_running_{false};

  // Loop-thread-only state (only touched on `IoEventLoop` thread or while
  // detached / inside `RunOnLoopSync`).
  IoEventLoop* loop_on_thread_ = nullptr;
  AudioStreamParams current_params_{};
  bool prepared_ = false;
  bool running_ = false;

  // Paced `NULL_SINK` / `WAV` playback state (loop-thread-only).
  std::deque<PendingPcm> paced_queue_;
  size_t paced_queued_bytes_ = 0U;
  TimerId paced_timer_id_ = kInvalidTimerId;
  SteadyClock::time_point next_due_{};

  // WAV capture state (loop-thread-only after `Create()`).
  std::string wav_path;
  WavAudioWriter wav_writer;
  AudioStreamParams wav_params_{};
  bool wav_has_params_ = false;

  // OS-header-free CoreAudio pImpl backend (no-op stub off macOS).
  CoreAudioOutput ca_output;

  // ---------------------------------------------------------------------------
  // Non-blocking Cross-Thread Posting Helpers
  // ---------------------------------------------------------------------------

  template <typename Fn>
  bool PostToLoop(Fn&& fn) {
    std::lock_guard<std::mutex> lock(post_mu_);
    if (attached_loop_ == nullptr || !attach_token_ ||
        !attach_token_->load(std::memory_order_acquire)) {
      return false;
    }

    auto a_tok = attach_token_;
    auto r_tok = reset_token_;
    auto ops = pending_ops_;
    ops->fetch_add(1U, std::memory_order_acq_rel);

    // The custom-deleter shared_ptr guarantees `pending_ops_` is decremented
    // exactly once even if the task is cancelled by `a_tok`/`r_tok` or dropped
    // during event-loop teardown, without ever dereferencing `this`.
    std::shared_ptr<void> op_guard(
        nullptr, [ops = std::move(ops)](void*) { ops->fetch_sub(1U, std::memory_order_acq_rel); });

    attached_loop_->Post([a_tok = std::move(a_tok), r_tok = std::move(r_tok),
                          op_guard = std::move(op_guard), fn = std::forward<Fn>(fn)]() mutable {
      (void)op_guard;
      if (!a_tok->load(std::memory_order_acquire) || !r_tok->load(std::memory_order_acquire)) {
        return;
      }
      fn();
    });
    return true;
  }

  CoreAudioOutput::WakeCallback MakeCoreAudioWakeCallback(
      IoEventLoop* loop, std::shared_ptr<std::atomic<bool>> a_tok,
      std::shared_ptr<std::atomic<bool>> r_tok, std::shared_ptr<std::atomic<uint64_t>> ops) {
    if (loop == nullptr || !a_tok || !r_tok || !ops) {
      return nullptr;
    }

    return [this, loop, a_tok = std::move(a_tok), r_tok = std::move(r_tok),
            ops = std::move(ops)]() {
      if (!a_tok->load(std::memory_order_acquire) || !r_tok->load(std::memory_order_acquire)) {
        return;
      }

      ops->fetch_add(1U, std::memory_order_acq_rel);
      std::shared_ptr<void> op_guard(
          nullptr, [ops](void*) { ops->fetch_sub(1U, std::memory_order_acq_rel); });

      loop->Post([this, a_tok, r_tok, op_guard = std::move(op_guard)]() {
        (void)op_guard;
        if (!a_tok->load(std::memory_order_acquire) || !r_tok->load(std::memory_order_acquire)) {
          return;
        }
        ca_output.DrainCompletions();
      });
    };
  }

  // Copies tokens under `post_mu_` first, then updates `ca_output` outside
  // `post_mu_` so `post_mu_` and `ca_mu_` are never nested.
  void RefreshCoreAudioWakeOnLoop(std::shared_ptr<std::atomic<bool>> override_reset_token) {
    std::shared_ptr<std::atomic<bool>> a_tok;
    std::shared_ptr<std::atomic<bool>> r_tok;
    std::shared_ptr<std::atomic<uint64_t>> ops;
    {
      std::lock_guard<std::mutex> lock(post_mu_);
      a_tok = attach_token_;
      r_tok = override_reset_token ? std::move(override_reset_token) : reset_token_;
      ops = pending_ops_;
    }
    ca_output.SetWakeCallback(
        MakeCoreAudioWakeCallback(loop_on_thread_, std::move(a_tok), std::move(r_tok), ops));
  }

  // ---------------------------------------------------------------------------
  // Callback Invocation Helpers (Loop Thread, Zero Locks Held)
  // ---------------------------------------------------------------------------

  void InvokeControlCallbackOnLoop(uint64_t ctrl_token, bool ok) {
    AudioControlCompleteCallback cb;
    {
      std::lock_guard<std::mutex> lock(cb_mu_);
      cb = ctrl_cb_;
    }
    if (cb) {
      cb(ctrl_token, ok);
    }
  }

  void InvokePcmCallbackOnLoop(uint64_t pcm_token, bool ok, uint32_t latency_bytes) {
    AudioPcmCompleteCallback cb;
    {
      std::lock_guard<std::mutex> lock(cb_mu_);
      cb = pcm_cb_;
    }
    if (cb) {
      cb(pcm_token, ok, latency_bytes);
    }
  }

  // ---------------------------------------------------------------------------
  // Paced `NULL_SINK` / `WAV` Helpers (Loop Thread)
  // ---------------------------------------------------------------------------

  void CancelPacedTimerOnLoop() {
    if (paced_timer_id_ != kInvalidTimerId && loop_on_thread_ != nullptr) {
      loop_on_thread_->RemoveTimer(paced_timer_id_);
      paced_timer_id_ = kInvalidTimerId;
    }
  }

  void ArmPacedTimerOnLoop() {
    if (!running_ || paced_queue_.empty() || paced_timer_id_ != kInvalidTimerId ||
        loop_on_thread_ == nullptr) {
      return;
    }

    const uint64_t period_ns =
        ComputeBufferDurationNs(paced_queue_.front().bytes.size(), current_params_);
    next_due_ += std::chrono::nanoseconds(period_ns);

    const auto now = SteadyClock::now();
    if (next_due_ + kMaxPacingCatchupLag < now) {
      next_due_ = now;
    }

    uint64_t wait_ms = 0ULL;
    if (next_due_ > now) {
      const uint64_t rem_ns = static_cast<uint64_t>(
          std::chrono::duration_cast<std::chrono::nanoseconds>(next_due_ - now).count());
      wait_ms = (rem_ns + 999'999ULL) / 1'000'000ULL;
    }

    std::shared_ptr<std::atomic<bool>> a_tok;
    std::shared_ptr<std::atomic<bool>> r_tok;
    {
      std::lock_guard<std::mutex> lock(post_mu_);
      a_tok = attach_token_;
      r_tok = reset_token_;
    }

    paced_timer_id_ =
        loop_on_thread_->AddTimer(std::chrono::milliseconds(wait_ms), /*repeating=*/false,
                                  [this, a_tok = std::move(a_tok), r_tok = std::move(r_tok)]() {
                                    if (!a_tok || !a_tok->load(std::memory_order_acquire) ||
                                        !r_tok || !r_tok->load(std::memory_order_acquire)) {
                                      return;
                                    }
                                    OnPacedTimerOnLoop();
                                  });
  }

  void OnPacedTimerOnLoop() {
    paced_timer_id_ = kInvalidTimerId;
    if (!running_ || paced_queue_.empty()) {
      return;
    }

    PendingPcm front = std::move(paced_queue_.front());
    paced_queue_.pop_front();
    if (paced_queued_bytes_ >= front.bytes.size()) {
      paced_queued_bytes_ -= front.bytes.size();
    } else {
      paced_queued_bytes_ = 0U;
    }

    if (effective_kind.load(std::memory_order_acquire) == AudioBackendKind::WAV) {
      wav_writer.WritePcm(front.bytes);
    }

    const uint32_t latency_bytes = static_cast<uint32_t>(
        std::min<size_t>(paced_queued_bytes_, std::numeric_limits<uint32_t>::max()));

    if (!paced_queue_.empty()) {
      ArmPacedTimerOnLoop();
    }

    InvokePcmCallbackOnLoop(front.token, /*ok=*/true, latency_bytes);
  }

  std::vector<uint64_t> DrainPacedQueueOnLoop() {
    CancelPacedTimerOnLoop();
    std::vector<uint64_t> drained;
    drained.reserve(paced_queue_.size());
    for (const auto& item : paced_queue_) {
      drained.push_back(item.token);
    }
    paced_queue_.clear();
    paced_queued_bytes_ = 0U;
    return drained;
  }

  // ---------------------------------------------------------------------------
  // Loop-Thread Command Handlers
  // ---------------------------------------------------------------------------

  void PrepareOnLoop(uint32_t stream_id, uint64_t ctrl_token, const AudioStreamParams& params) {
    if (stream_id != 0U) {
      InvokeControlCallbackOnLoop(ctrl_token, /*ok=*/false);
      return;
    }

    // Drain any prior buffers left from an earlier lifecycle before re-preparing.
    const auto drained_paced = DrainPacedQueueOnLoop();
    for (uint64_t tok : drained_paced) {
      InvokePcmCallbackOnLoop(tok, /*ok=*/true, 0U);
    }

    running_ = false;
    stream_running_.store(false, std::memory_order_release);
    current_params_ = params;

    const AudioBackendKind mode = effective_kind.load(std::memory_order_acquire);

    if (mode == AudioBackendKind::WAV) {
      if (!wav_has_params_ || !WavFormatMatches(wav_params_, params)) {
        if (!wav_writer.Open(wav_path, params)) {
          prepared_ = false;
          InvokeControlCallbackOnLoop(ctrl_token, /*ok=*/false);
          return;
        }
        wav_params_ = params;
        wav_has_params_ = true;
      }
      prepared_ = true;
      InvokeControlCallbackOnLoop(ctrl_token, /*ok=*/true);
      return;
    }

    if (mode == AudioBackendKind::COREAUDIO) {
      RefreshCoreAudioWakeOnLoop(nullptr);
      if (ca_output.Prepare(params)) {
        prepared_ = true;
        InvokeControlCallbackOnLoop(ctrl_token, /*ok=*/true);
        return;
      }

      if (requested_kind == AudioBackendKind::AUTO && ca_output.TakeFallbackNeeded()) {
        // Headless macOS fallback: seamlessly switch to real-time paced null.
        effective_kind.store(AudioBackendKind::NULL_SINK, std::memory_order_release);
        prepared_ = true;
        InvokeControlCallbackOnLoop(ctrl_token, /*ok=*/true);
        return;
      }

      (void)ca_output.TakeFallbackNeeded();
      prepared_ = false;
      InvokeControlCallbackOnLoop(ctrl_token, /*ok=*/false);
      return;
    }

    prepared_ = true;
    InvokeControlCallbackOnLoop(ctrl_token, /*ok=*/true);
  }

  void StartOnLoop(uint32_t stream_id, uint64_t ctrl_token) {
    if (stream_id != 0U || !prepared_) {
      InvokeControlCallbackOnLoop(ctrl_token, /*ok=*/false);
      return;
    }

    if (effective_kind.load(std::memory_order_acquire) == AudioBackendKind::COREAUDIO) {
      if (!ca_output.Start()) {
        const bool can_fallback =
            (requested_kind == AudioBackendKind::AUTO) && ca_output.TakeFallbackNeeded();
        if (can_fallback) {
          // Audio device disappeared or headless sandbox blocked start: drop
          // CoreAudio and continue with real-time paced null.
          ca_output.StopAndDispose(/*dispose_queue=*/true, /*emit_completions=*/true);
          effective_kind.store(AudioBackendKind::NULL_SINK, std::memory_order_release);
        } else {
          (void)ca_output.TakeFallbackNeeded();
          InvokeControlCallbackOnLoop(ctrl_token, /*ok=*/false);
          return;
        }
      } else {
        running_ = true;
        stream_running_.store(true, std::memory_order_release);
        InvokeControlCallbackOnLoop(ctrl_token, /*ok=*/true);
        return;
      }
    }

    running_ = true;
    stream_running_.store(true, std::memory_order_release);
    next_due_ = SteadyClock::now();
    ArmPacedTimerOnLoop();
    InvokeControlCallbackOnLoop(ctrl_token, /*ok=*/true);
  }

  void StopOnLoop(uint32_t stream_id, uint64_t ctrl_token) {
    if (stream_id != 0U) {
      InvokeControlCallbackOnLoop(ctrl_token, /*ok=*/false);
      return;
    }

    running_ = false;
    stream_running_.store(false, std::memory_order_release);

    if (effective_kind.load(std::memory_order_acquire) == AudioBackendKind::COREAUDIO) {
      ca_output.StopAndDispose(/*dispose_queue=*/false, /*emit_completions=*/true);
    }

    const auto drained_paced = DrainPacedQueueOnLoop();
    for (uint64_t tok : drained_paced) {
      InvokePcmCallbackOnLoop(tok, /*ok=*/true, 0U);
    }

    if (effective_kind.load(std::memory_order_acquire) == AudioBackendKind::WAV) {
      wav_writer.FlushHeader();
    }

    InvokeControlCallbackOnLoop(ctrl_token, /*ok=*/true);
  }

  void ReleaseOnLoop(uint32_t stream_id, uint64_t ctrl_token) {
    if (stream_id != 0U) {
      InvokeControlCallbackOnLoop(ctrl_token, /*ok=*/false);
      return;
    }

    running_ = false;
    prepared_ = false;
    stream_running_.store(false, std::memory_order_release);

    if (effective_kind.load(std::memory_order_acquire) == AudioBackendKind::COREAUDIO) {
      ca_output.StopAndDispose(/*dispose_queue=*/true, /*emit_completions=*/true);
    }

    const auto drained_paced = DrainPacedQueueOnLoop();
    for (uint64_t tok : drained_paced) {
      InvokePcmCallbackOnLoop(tok, /*ok=*/true, 0U);
    }

    if (effective_kind.load(std::memory_order_acquire) == AudioBackendKind::WAV) {
      wav_writer.FlushHeader();
    }

    InvokeControlCallbackOnLoop(ctrl_token, /*ok=*/true);
  }

  void SubmitPcmOnLoop(uint32_t stream_id, uint64_t pcm_token, std::vector<uint8_t> pcm_bytes) {
    if (stream_id != 0U || !prepared_) {
      InvokePcmCallbackOnLoop(pcm_token, /*ok=*/false, 0U);
      return;
    }

    if (pcm_bytes.empty()) {
      InvokePcmCallbackOnLoop(pcm_token, /*ok=*/true, 0U);
      return;
    }

    if (effective_kind.load(std::memory_order_acquire) == AudioBackendKind::COREAUDIO) {
      if (!ca_output.SubmitPcm(pcm_token, std::move(pcm_bytes))) {
        InvokePcmCallbackOnLoop(pcm_token, /*ok=*/false, 0U);
      }
      return;
    }

    const bool was_empty = paced_queue_.empty();
    paced_queued_bytes_ += pcm_bytes.size();
    paced_queue_.push_back(PendingPcm{
        .token = pcm_token,
        .bytes = std::move(pcm_bytes),
    });

    if (running_ && was_empty) {
      next_due_ = SteadyClock::now();
      ArmPacedTimerOnLoop();
    }
  }

  void CleanupOnLoop(bool clear_loop, std::shared_ptr<std::atomic<bool>> new_reset_token) {
    CancelPacedTimerOnLoop();
    paced_queue_.clear();
    paced_queued_bytes_ = 0U;
    running_ = false;
    prepared_ = false;
    stream_running_.store(false, std::memory_order_release);

    ca_output.StopAndDispose(/*dispose_queue=*/true, /*emit_completions=*/false);
    if (clear_loop) {
      ca_output.SetWakeCallback(nullptr);
    } else if (new_reset_token) {
      RefreshCoreAudioWakeOnLoop(std::move(new_reset_token));
    }

    if (effective_kind.load(std::memory_order_acquire) == AudioBackendKind::WAV) {
      wav_writer.FlushHeader();
    }

    if (clear_loop) {
      loop_on_thread_ = nullptr;
    }
  }
};

// =============================================================================
// Public `HostAudioBackend` API
// =============================================================================

HostAudioBackend::HostAudioBackend(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}

HostAudioBackend::~HostAudioBackend() {
  DetachFromEventLoop();
  if (impl_) {
    impl_->wav_writer.Close();
  }
}

Result<std::unique_ptr<HostAudioBackend>> HostAudioBackend::Create(const AudioConfig& cfg) {
  if (cfg.kind == AudioBackendKind::NONE) {
    return Status::Error(ErrorCode::INVALID_ARGUMENT,
                         "Cannot create HostAudioBackend for AudioBackendKind::NONE");
  }

  auto impl = std::make_unique<Impl>();
  impl->requested_kind = cfg.kind;
  impl->ca_output.SetPcmCompleteCallback(
      [raw = impl.get()](uint64_t pcm_token, bool ok, uint32_t latency_bytes) {
        raw->InvokePcmCallbackOnLoop(pcm_token, ok, latency_bytes);
      });

  switch (cfg.kind) {
    case AudioBackendKind::COREAUDIO:
#ifdef __APPLE__
      impl->effective_kind.store(AudioBackendKind::COREAUDIO, std::memory_order_release);
#else
      return Status::Error(ErrorCode::UNIMPLEMENTED,
                           "--audio coreaudio is only supported on macOS hosts (use 'auto', "
                           "'null', or 'wav:<path>')");
#endif
      break;

    case AudioBackendKind::AUTO:
#ifdef __APPLE__
      impl->effective_kind.store(AudioBackendKind::COREAUDIO, std::memory_order_release);
#else
      impl->effective_kind.store(AudioBackendKind::NULL_SINK, std::memory_order_release);
#endif
      break;

    case AudioBackendKind::NULL_SINK:
      impl->effective_kind.store(AudioBackendKind::NULL_SINK, std::memory_order_release);
      break;

    case AudioBackendKind::WAV: {
      if (cfg.wav_path.empty()) {
        return Status::Error(ErrorCode::INVALID_ARGUMENT,
                             "WAV audio backend requires a non-empty output path");
      }
      impl->effective_kind.store(AudioBackendKind::WAV, std::memory_order_release);
      impl->wav_path = cfg.wav_path;

      // Eagerly create/truncate the target WAV file so path/permission errors
      // fail fast at emulator startup rather than mid-playback.
      AudioStreamParams default_params{};
      if (!impl->wav_writer.Open(impl->wav_path, default_params)) {
        return Status::Error(ErrorCode::IO_ERROR,
                             "Failed to open WAV output file '" + cfg.wav_path + "' for writing");
      }
      break;
    }

    case AudioBackendKind::NONE:
      return Status::Error(ErrorCode::INVALID_ARGUMENT,
                           "AudioBackendKind::NONE is not instantiable");
  }

  return std::unique_ptr<HostAudioBackend>(new HostAudioBackend(std::move(impl)));
}

void HostAudioBackend::AttachToEventLoop(IoEventLoop& loop) {
  auto new_attach_token = std::make_shared<std::atomic<bool>>(true);
  std::shared_ptr<std::atomic<bool>> cur_reset_token;
  std::shared_ptr<std::atomic<uint64_t>> ops;
  {
    std::lock_guard<std::mutex> lock(impl_->post_mu_);
    impl_->attached_loop_ = &loop;
    impl_->attach_token_ = new_attach_token;
    if (!impl_->reset_token_ || !impl_->reset_token_->load(std::memory_order_acquire)) {
      impl_->reset_token_ = std::make_shared<std::atomic<bool>>(true);
    }
    cur_reset_token = impl_->reset_token_;
    ops = impl_->pending_ops_;
  }

  loop.RunOnLoopSync([this, &loop, new_attach_token = std::move(new_attach_token),
                      cur_reset_token = std::move(cur_reset_token),
                      ops = std::move(ops)]() mutable {
    impl_->loop_on_thread_ = &loop;
    impl_->ca_output.SetWakeCallback(impl_->MakeCoreAudioWakeCallback(
        &loop, std::move(new_attach_token), std::move(cur_reset_token), std::move(ops)));
  });
}

void HostAudioBackend::DetachFromEventLoop() {
  if (!impl_) {
    return;
  }

  IoEventLoop* loop = nullptr;
  {
    std::lock_guard<std::mutex> lock(impl_->post_mu_);
    loop = impl_->attached_loop_;
    if (impl_->attach_token_) {
      impl_->attach_token_->store(false, std::memory_order_release);
    }
    impl_->attached_loop_ = nullptr;
  }

  if (loop != nullptr) {
    loop->RunOnLoopSync([this]() { impl_->CleanupOnLoop(/*clear_loop=*/true, nullptr); });
  } else {
    impl_->CleanupOnLoop(/*clear_loop=*/true, nullptr);
  }
}

bool HostAudioBackend::HasActiveStream() const noexcept {
  if (!impl_) {
    return false;
  }
  return impl_->stream_running_.load(std::memory_order_acquire) ||
         impl_->pending_ops_->load(std::memory_order_acquire) > 0U;
}

AudioBackendKind HostAudioBackend::EffectiveKind() const noexcept {
  return impl_->effective_kind.load(std::memory_order_acquire);
}

void HostAudioBackend::SetControlCompleteCallback(AudioControlCompleteCallback cb) {
  std::lock_guard<std::mutex> lock(impl_->cb_mu_);
  impl_->ctrl_cb_ = std::move(cb);
}

void HostAudioBackend::SetPcmCompleteCallback(AudioPcmCompleteCallback cb) {
  std::lock_guard<std::mutex> lock(impl_->cb_mu_);
  impl_->pcm_cb_ = std::move(cb);
}

void HostAudioBackend::Prepare(uint32_t stream_id, uint64_t ctrl_token,
                               const AudioStreamParams& params) {
  (void)impl_->PostToLoop([this, stream_id, ctrl_token, params]() {
    impl_->PrepareOnLoop(stream_id, ctrl_token, params);
  });
}

void HostAudioBackend::Start(uint32_t stream_id, uint64_t ctrl_token) {
  (void)impl_->PostToLoop(
      [this, stream_id, ctrl_token]() { impl_->StartOnLoop(stream_id, ctrl_token); });
}

void HostAudioBackend::Stop(uint32_t stream_id, uint64_t ctrl_token) {
  (void)impl_->PostToLoop(
      [this, stream_id, ctrl_token]() { impl_->StopOnLoop(stream_id, ctrl_token); });
}

void HostAudioBackend::Release(uint32_t stream_id, uint64_t ctrl_token) {
  (void)impl_->PostToLoop(
      [this, stream_id, ctrl_token]() { impl_->ReleaseOnLoop(stream_id, ctrl_token); });
}

void HostAudioBackend::SubmitPcm(uint32_t stream_id, uint64_t pcm_token,
                                 std::vector<uint8_t> pcm_bytes) {
  (void)impl_->PostToLoop([this, stream_id, pcm_token, bytes = std::move(pcm_bytes)]() mutable {
    impl_->SubmitPcmOnLoop(stream_id, pcm_token, std::move(bytes));
  });
}

void HostAudioBackend::Reset() {
  auto new_reset_token = std::make_shared<std::atomic<bool>>(true);
  IoEventLoop* loop = nullptr;
  {
    std::lock_guard<std::mutex> lock(impl_->post_mu_);
    if (impl_->reset_token_) {
      impl_->reset_token_->store(false, std::memory_order_release);
    }
    impl_->reset_token_ = new_reset_token;
    loop = impl_->attached_loop_;
  }

  if (loop != nullptr) {
    loop->RunOnLoopSync([this, new_reset_token = std::move(new_reset_token)]() mutable {
      impl_->CleanupOnLoop(/*clear_loop=*/false, std::move(new_reset_token));
    });
  } else {
    impl_->CleanupOnLoop(/*clear_loop=*/false, std::move(new_reset_token));
  }
}

}  // namespace prism
