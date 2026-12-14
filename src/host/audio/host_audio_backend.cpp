// =============================================================================
// host/audio/host_audio_backend.cpp — Layer 3 Host Audio Backend Implementation
// =============================================================================
//
// Implements `HostAudioBackend` for three playback modes:
//   1. macOS native `AudioToolbox` (`AudioQueue`) under `#ifdef __APPLE__`,
//      with automatic graceful fallback to paced `NULL_SINK` in `AUTO` mode if
//      the host has no audio output device available.
//   2. Cross-platform `IoEventLoop`-paced `NULL_SINK`, simulating exact
//      real-time audio consumption via monotonic nanosecond deadline tracking
//      so ALSA's period timing matches real hardware without cumulative drift.
//   3. Cross-platform `IoEventLoop`-paced `WAV` capture, writing a standard
//      44-byte RIFF/WAVE header (PCM for S16/S32, IEEE float for FLOAT_LE) and
//      streaming played PCM periods to disk.
//
// THREADING INVARIANT:
//   - Every `AudioSink` command (`Prepare`, `Start`, `Stop`, `Release`,
//     `SubmitPcm`) immediately posts a token-guarded task onto `IoEventLoop`
//     without blocking, so callers holding `VirtioTransport::mu_` never contend
//     with OS audio frameworks or synchronous loop barriers.
//   - All `AudioQueue` lifecycle calls (`NewOutput`, `Start`, `Stop`,
//     `Dispose`), `IoEventLoop` timer calls, and WAV file writes execute
//     single-threaded on the `IoEventLoop` thread.
//   - On Apple platforms, CoreAudio's real-time `OnAudioQueueOutput` callback
//     only touches the leaf mutex `ca_mu_` and calls non-blocking `Post()`.
// =============================================================================

#include "host/audio/host_audio_backend.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <deque>
#include <fstream>
#include <limits>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

#ifdef __APPLE__
#include <AudioToolbox/AudioToolbox.h>
#endif

namespace prism {

namespace {

using SteadyClock = std::chrono::steady_clock;

// Cap individual CoreAudio buffer allocations at the VirtIO-snd period limit.
constexpr uint32_t kDefaultCoreAudioBufferBytes = 65536U;
constexpr uint32_t kMaxCoreAudioBufferBytes = 1024U * 1024U;
constexpr size_t kNumCoreAudioBuffers = 8U;

// Snap monotonic pacing deadlines if the host stalled for >200 ms (e.g., host
// sleep or debugger pause) so catch-up bursts stay bounded.
constexpr auto kMaxPacingCatchupLag = std::chrono::milliseconds(200);

// Encodes a standard 44-byte RIFF/WAVE header for linear PCM or IEEE float.
std::array<uint8_t, 44> BuildWavHeader(const AudioStreamParams& params, uint64_t data_bytes) {
  std::array<uint8_t, 44> hdr{};

  auto put_u16 = [&hdr](size_t off, uint16_t val) {
    hdr[off] = static_cast<uint8_t>(val & 0xFFU);
    hdr[off + 1U] = static_cast<uint8_t>((val >> 8U) & 0xFFU);
  };
  auto put_u32 = [&hdr](size_t off, uint32_t val) {
    hdr[off] = static_cast<uint8_t>(val & 0xFFU);
    hdr[off + 1U] = static_cast<uint8_t>((val >> 8U) & 0xFFU);
    hdr[off + 2U] = static_cast<uint8_t>((val >> 16U) & 0xFFU);
    hdr[off + 3U] = static_cast<uint8_t>((val >> 24U) & 0xFFU);
  };

  constexpr uint64_t kMaxWavDataBytes =
      static_cast<uint64_t>(std::numeric_limits<uint32_t>::max()) - 36ULL;
  const uint32_t clamped_data = static_cast<uint32_t>(std::min(data_bytes, kMaxWavDataBytes));
  const uint32_t riff_size = 36U + clamped_data;

  const uint16_t audio_format = (params.format == AudioSampleFormat::FLOAT_LE) ? 3U : 1U;
  const uint16_t channels = static_cast<uint16_t>(params.channels);
  const uint32_t sample_rate = params.sample_rate;
  const uint16_t bits_per_sample = static_cast<uint16_t>(params.BytesPerSample() * 8U);
  const uint16_t block_align = static_cast<uint16_t>(params.BytesPerFrame());
  const uint32_t byte_rate = params.BytesPerSecond();

  std::memcpy(hdr.data() + 0U, "RIFF", 4U);
  put_u32(4U, riff_size);
  std::memcpy(hdr.data() + 8U, "WAVE", 4U);
  std::memcpy(hdr.data() + 12U, "fmt ", 4U);
  put_u32(16U, 16U);
  put_u16(20U, audio_format);
  put_u16(22U, channels);
  put_u32(24U, sample_rate);
  put_u32(28U, byte_rate);
  put_u16(32U, block_align);
  put_u16(34U, bits_per_sample);
  std::memcpy(hdr.data() + 36U, "data", 4U);
  put_u32(40U, clamped_data);

  return hdr;
}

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

#ifdef __APPLE__
  struct CoreAudioSlot {
    AudioQueueBufferRef buf = nullptr;
    uint32_t capacity = 0U;
    bool in_use = false;
    uint64_t pcm_token = 0ULL;
    uint32_t byte_size = 0U;
  };

  struct CompletedPcm {
    uint64_t token = 0ULL;
    bool ok = true;
    uint32_t latency_bytes = 0U;
  };
#endif

  AudioBackendKind requested_kind = AudioBackendKind::NULL_SINK;
  std::atomic<AudioBackendKind> effective_kind{AudioBackendKind::NULL_SINK};
  std::string wav_path;

  // Cross-thread dispatch state guarded by `post_mu_` (leaf lock over
  // `IoEventLoop::Post`, never held across `RunOnLoopSync`).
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
  std::ofstream wav_file_;
  AudioStreamParams wav_params_{};
  bool wav_has_params_ = false;
  uint64_t wav_data_bytes_ = 0ULL;
  bool wav_header_dirty_ = false;

#ifdef __APPLE__
  // CoreAudio handle owned strictly by the `IoEventLoop` thread.
  AudioQueueRef ca_queue_ = nullptr;

  // Leaf lock shared between the `IoEventLoop` thread and CoreAudio's
  // real-time callback thread. Never held while calling `AudioQueueStop`,
  // `AudioQueueDispose`, `AudioQueueEnqueueBuffer`, or invoking user callbacks.
  std::mutex ca_mu_;
  bool ca_stopping_ = false;
  std::array<CoreAudioSlot, kNumCoreAudioBuffers> ca_slots_{};
  std::deque<PendingPcm> ca_waiting_queue_;
  std::deque<CompletedPcm> ca_completed_queue_;
  size_t ca_inflight_bytes_ = 0U;
  IoEventLoop* ca_loop_ = nullptr;
  std::shared_ptr<std::atomic<bool>> ca_attach_token_;
  std::shared_ptr<std::atomic<bool>> ca_reset_token_;
#endif

  // ---------------------------------------------------------------------------
  // Non-blocking Cross-Thread Posting Helper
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
  // WAV File Helpers (Loop Thread / Create / Dtor)
  // ---------------------------------------------------------------------------

  bool OpenWavFileForParams(const AudioStreamParams& params) {
    if (wav_file_.is_open()) {
      wav_file_.close();
    }

    wav_file_.open(wav_path, std::ios::binary | std::ios::out | std::ios::trunc);
    if (!wav_file_.is_open()) {
      return false;
    }

    const auto hdr = BuildWavHeader(params, 0ULL);
    wav_file_.write(reinterpret_cast<const char*>(hdr.data()),
                    static_cast<std::streamsize>(hdr.size()));
    wav_file_.flush();
    if (!wav_file_.good()) {
      return false;
    }

    wav_params_ = params;
    wav_data_bytes_ = 0ULL;
    wav_header_dirty_ = false;
    return true;
  }

  void WriteWavPcmOnLoop(const std::vector<uint8_t>& pcm_bytes) {
    if (!wav_file_.is_open() || pcm_bytes.empty()) {
      return;
    }

    wav_file_.write(reinterpret_cast<const char*>(pcm_bytes.data()),
                    static_cast<std::streamsize>(pcm_bytes.size()));
    if (wav_file_.good()) {
      wav_data_bytes_ += static_cast<uint64_t>(pcm_bytes.size());
      wav_header_dirty_ = true;
    }
  }

  void FlushWavHeaderOnLoop() {
    if (!wav_file_.is_open()) {
      return;
    }

    if (wav_header_dirty_) {
      const auto hdr = BuildWavHeader(wav_params_, wav_data_bytes_);
      wav_file_.seekp(0, std::ios::beg);
      wav_file_.write(reinterpret_cast<const char*>(hdr.data()),
                      static_cast<std::streamsize>(hdr.size()));
      wav_file_.seekp(0, std::ios::end);
      wav_header_dirty_ = false;
    }
    wav_file_.flush();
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
      WriteWavPcmOnLoop(front.bytes);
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
  // macOS CoreAudio (`AudioQueue`) Helpers
  // ---------------------------------------------------------------------------

#ifdef __APPLE__
  static void OnAudioQueueOutput(void* user_data, AudioQueueRef aq, AudioQueueBufferRef buf) {
    auto* self = static_cast<Impl*>(user_data);
    if (self == nullptr || buf == nullptr) {
      return;
    }

    bool need_enqueue = false;
    uint64_t enqueued_token = 0ULL;
    size_t enqueued_bytes = 0U;
    size_t slot_idx = kNumCoreAudioBuffers;

    IoEventLoop* loop = nullptr;
    std::shared_ptr<std::atomic<bool>> a_tok;
    std::shared_ptr<std::atomic<bool>> r_tok;
    std::shared_ptr<std::atomic<uint64_t>> ops;

    {
      std::lock_guard<std::mutex> lock(self->ca_mu_);
      if (self->ca_stopping_) {
        return;
      }

      slot_idx = static_cast<size_t>(reinterpret_cast<uintptr_t>(buf->mUserData));
      if (slot_idx >= kNumCoreAudioBuffers || self->ca_slots_[slot_idx].buf != buf) {
        return;
      }

      CoreAudioSlot& slot = self->ca_slots_[slot_idx];
      const uint64_t completed_token = slot.pcm_token;
      if (self->ca_inflight_bytes_ >= slot.byte_size) {
        self->ca_inflight_bytes_ -= slot.byte_size;
      } else {
        self->ca_inflight_bytes_ = 0U;
      }

      // Immediately refill this hardware buffer from the waiting FIFO if the
      // next queued period fits within its allocated capacity.
      if (!self->ca_waiting_queue_.empty() &&
          self->ca_waiting_queue_.front().bytes.size() <= slot.capacity) {
        PendingPcm next = std::move(self->ca_waiting_queue_.front());
        self->ca_waiting_queue_.pop_front();

        std::memcpy(buf->mAudioData, next.bytes.data(), next.bytes.size());
        buf->mAudioDataByteSize = static_cast<UInt32>(next.bytes.size());

        slot.pcm_token = next.token;
        slot.byte_size = static_cast<uint32_t>(next.bytes.size());
        slot.in_use = true;

        need_enqueue = true;
        enqueued_token = next.token;
        enqueued_bytes = next.bytes.size();
      } else {
        slot.in_use = false;
        slot.pcm_token = 0ULL;
        slot.byte_size = 0U;
      }

      const uint32_t latency_bytes = static_cast<uint32_t>(
          std::min<size_t>(self->ca_inflight_bytes_, std::numeric_limits<uint32_t>::max()));
      self->ca_completed_queue_.push_back(CompletedPcm{
          .token = completed_token,
          .ok = true,
          .latency_bytes = latency_bytes,
      });

      loop = self->ca_loop_;
      a_tok = self->ca_attach_token_;
      r_tok = self->ca_reset_token_;
      ops = self->pending_ops_;
    }

    // Re-enqueue outside `ca_mu_` so AudioToolbox never sees a held mutex.
    if (need_enqueue) {
      const OSStatus st = AudioQueueEnqueueBuffer(aq, buf, 0U, nullptr);
      if (st != noErr) {
        std::lock_guard<std::mutex> lock(self->ca_mu_);
        if (!self->ca_stopping_ && slot_idx < kNumCoreAudioBuffers &&
            self->ca_slots_[slot_idx].buf == buf) {
          self->ca_slots_[slot_idx].in_use = false;
          self->ca_slots_[slot_idx].pcm_token = 0ULL;
          self->ca_slots_[slot_idx].byte_size = 0U;
          if (self->ca_inflight_bytes_ >= enqueued_bytes) {
            self->ca_inflight_bytes_ -= enqueued_bytes;
          } else {
            self->ca_inflight_bytes_ = 0U;
          }
          self->ca_completed_queue_.push_back(CompletedPcm{
              .token = enqueued_token,
              .ok = false,
              .latency_bytes = 0U,
          });
        }
      }
    }

    if (loop != nullptr && a_tok && r_tok && a_tok->load(std::memory_order_acquire) &&
        r_tok->load(std::memory_order_acquire)) {
      ops->fetch_add(1U, std::memory_order_acq_rel);
      std::shared_ptr<void> op_guard(nullptr, [ops = std::move(ops)](void*) {
        ops->fetch_sub(1U, std::memory_order_acq_rel);
      });

      loop->Post([self, a_tok = std::move(a_tok), r_tok = std::move(r_tok),
                  op_guard = std::move(op_guard)]() {
        (void)op_guard;
        if (!a_tok->load(std::memory_order_acquire) || !r_tok->load(std::memory_order_acquire)) {
          return;
        }
        self->DrainCoreAudioCompletionsOnLoop();
        self->PumpCoreAudioWaitingQueueOnLoop();
      });
    }
  }

  void DrainCoreAudioCompletionsOnLoop() {
    std::deque<CompletedPcm> completed;
    {
      std::lock_guard<std::mutex> lock(ca_mu_);
      completed.swap(ca_completed_queue_);
    }

    for (const auto& entry : completed) {
      InvokePcmCallbackOnLoop(entry.token, entry.ok, entry.latency_bytes);
    }
  }

  bool EnqueueOneCoreAudioBufferOnLoop(uint64_t pcm_token, std::vector<uint8_t> pcm_bytes) {
    if (ca_queue_ == nullptr) {
      return false;
    }

    // Reserve a free slot under `ca_mu_` and release the lock before touching
    // AudioToolbox APIs (`FreeBuffer`, `AllocateBuffer`, `EnqueueBuffer`).
    size_t slot_idx = kNumCoreAudioBuffers;
    AudioQueueBufferRef buf = nullptr;
    uint32_t capacity = 0U;

    {
      std::lock_guard<std::mutex> lock(ca_mu_);
      if (ca_stopping_) {
        return false;
      }

      for (size_t i = 0U; i < kNumCoreAudioBuffers; ++i) {
        if (!ca_slots_[i].in_use && ca_slots_[i].buf != nullptr) {
          slot_idx = i;
          buf = ca_slots_[i].buf;
          capacity = ca_slots_[i].capacity;
          ca_slots_[i].in_use = true;
          ca_slots_[i].pcm_token = pcm_token;
          ca_slots_[i].byte_size = static_cast<uint32_t>(pcm_bytes.size());
          ca_inflight_bytes_ += pcm_bytes.size();
          break;
        }
      }

      if (slot_idx == kNumCoreAudioBuffers) {
        ca_inflight_bytes_ += pcm_bytes.size();
        ca_waiting_queue_.push_back(PendingPcm{
            .token = pcm_token,
            .bytes = std::move(pcm_bytes),
        });
        return true;
      }
    }

    // Reallocate this slot's buffer if the guest submitted a larger period than
    // initially allocated (capped at `kMaxCoreAudioBufferBytes`).
    if (pcm_bytes.size() > capacity) {
      const uint32_t new_cap = static_cast<uint32_t>(
          std::min<size_t>(pcm_bytes.size(), static_cast<size_t>(kMaxCoreAudioBufferBytes)));
      AudioQueueBufferRef new_buf = nullptr;
      const OSStatus alloc_st = AudioQueueAllocateBuffer(ca_queue_, new_cap, &new_buf);
      if (alloc_st != noErr || new_buf == nullptr) {
        std::lock_guard<std::mutex> lock(ca_mu_);
        ca_slots_[slot_idx].in_use = false;
        ca_slots_[slot_idx].pcm_token = 0ULL;
        ca_slots_[slot_idx].byte_size = 0U;
        if (ca_inflight_bytes_ >= pcm_bytes.size()) {
          ca_inflight_bytes_ -= pcm_bytes.size();
        } else {
          ca_inflight_bytes_ = 0U;
        }
        return false;
      }

      (void)AudioQueueFreeBuffer(ca_queue_, buf);
      new_buf->mUserData = reinterpret_cast<void*>(static_cast<uintptr_t>(slot_idx));
      buf = new_buf;
      capacity = new_cap;

      std::lock_guard<std::mutex> lock(ca_mu_);
      ca_slots_[slot_idx].buf = new_buf;
      ca_slots_[slot_idx].capacity = new_cap;
    }

    const size_t copy_bytes = std::min<size_t>(pcm_bytes.size(), static_cast<size_t>(capacity));
    std::memcpy(buf->mAudioData, pcm_bytes.data(), copy_bytes);
    buf->mAudioDataByteSize = static_cast<UInt32>(copy_bytes);

    const OSStatus enq_st = AudioQueueEnqueueBuffer(ca_queue_, buf, 0U, nullptr);
    if (enq_st != noErr) {
      std::lock_guard<std::mutex> lock(ca_mu_);
      ca_slots_[slot_idx].in_use = false;
      ca_slots_[slot_idx].pcm_token = 0ULL;
      ca_slots_[slot_idx].byte_size = 0U;
      if (ca_inflight_bytes_ >= pcm_bytes.size()) {
        ca_inflight_bytes_ -= pcm_bytes.size();
      } else {
        ca_inflight_bytes_ = 0U;
      }
      return false;
    }

    return true;
  }

  void PumpCoreAudioWaitingQueueOnLoop() {
    while (ca_queue_ != nullptr) {
      PendingPcm next;
      {
        std::lock_guard<std::mutex> lock(ca_mu_);
        if (ca_stopping_ || ca_waiting_queue_.empty()) {
          return;
        }

        bool has_free_slot = false;
        for (const auto& slot : ca_slots_) {
          if (!slot.in_use && slot.buf != nullptr) {
            has_free_slot = true;
            break;
          }
        }
        if (!has_free_slot) {
          return;
        }

        next = std::move(ca_waiting_queue_.front());
        ca_waiting_queue_.pop_front();
        if (ca_inflight_bytes_ >= next.bytes.size()) {
          ca_inflight_bytes_ -= next.bytes.size();
        } else {
          ca_inflight_bytes_ = 0U;
        }
      }

      if (!EnqueueOneCoreAudioBufferOnLoop(next.token, std::move(next.bytes))) {
        InvokePcmCallbackOnLoop(next.token, /*ok=*/false, 0U);
      }
    }
  }

  bool PrepareCoreAudioOnLoop(const AudioStreamParams& params) {
    // Dispose any previous queue cleanly before creating a new format queue.
    StopAndDisposeCoreAudioOnLoop(/*dispose_queue=*/true, /*emit_completions=*/false);

    AudioStreamBasicDescription asbd{};
    asbd.mSampleRate = static_cast<Float64>(params.sample_rate);
    asbd.mFormatID = kAudioFormatLinearPCM;
    asbd.mFormatFlags = kAudioFormatFlagIsPacked;
    if (params.format == AudioSampleFormat::FLOAT_LE) {
      asbd.mFormatFlags |= kAudioFormatFlagIsFloat;
    } else {
      asbd.mFormatFlags |= kAudioFormatFlagIsSignedInteger;
    }
    asbd.mChannelsPerFrame = static_cast<UInt32>(params.channels);
    asbd.mBitsPerChannel = static_cast<UInt32>(params.BytesPerSample() * 8U);
    asbd.mBytesPerFrame = static_cast<UInt32>(params.BytesPerFrame());
    asbd.mFramesPerPacket = 1U;
    asbd.mBytesPerPacket = asbd.mBytesPerFrame;

    AudioQueueRef new_queue = nullptr;
    const OSStatus new_st = AudioQueueNewOutput(&asbd, &Impl::OnAudioQueueOutput, this, nullptr,
                                                nullptr, 0U, &new_queue);
    if (new_st != noErr || new_queue == nullptr) {
      return false;
    }

    const uint32_t alloc_bytes = std::clamp<uint32_t>(
        params.period_bytes, kDefaultCoreAudioBufferBytes, kMaxCoreAudioBufferBytes);
    std::array<CoreAudioSlot, kNumCoreAudioBuffers> new_slots{};
    for (size_t i = 0U; i < kNumCoreAudioBuffers; ++i) {
      AudioQueueBufferRef buf = nullptr;
      const OSStatus alloc_st = AudioQueueAllocateBuffer(new_queue, alloc_bytes, &buf);
      if (alloc_st != noErr || buf == nullptr) {
        (void)AudioQueueDispose(new_queue, /*inImmediate=*/true);
        return false;
      }
      buf->mUserData = reinterpret_cast<void*>(static_cast<uintptr_t>(i));
      new_slots[i] = CoreAudioSlot{
          .buf = buf,
          .capacity = alloc_bytes,
          .in_use = false,
          .pcm_token = 0ULL,
          .byte_size = 0U,
      };
    }

    std::shared_ptr<std::atomic<bool>> a_tok;
    std::shared_ptr<std::atomic<bool>> r_tok;
    {
      std::lock_guard<std::mutex> lock(post_mu_);
      a_tok = attach_token_;
      r_tok = reset_token_;
    }

    ca_queue_ = new_queue;
    {
      std::lock_guard<std::mutex> lock(ca_mu_);
      ca_stopping_ = false;
      ca_slots_ = new_slots;
      ca_waiting_queue_.clear();
      ca_completed_queue_.clear();
      ca_inflight_bytes_ = 0U;
      ca_loop_ = loop_on_thread_;
      ca_attach_token_ = std::move(a_tok);
      ca_reset_token_ = std::move(r_tok);
    }

    return true;
  }

  void StopAndDisposeCoreAudioOnLoop(bool dispose_queue, bool emit_completions) {
    {
      std::lock_guard<std::mutex> lock(ca_mu_);
      ca_stopping_ = true;
    }

    // `AudioQueueStop(..., true)` is invoked outside `ca_mu_`; it blocks until
    // any in-flight `OnAudioQueueOutput` callback has returned.
    if (ca_queue_ != nullptr) {
      (void)AudioQueueStop(ca_queue_, /*inImmediate=*/true);
      if (dispose_queue) {
        (void)AudioQueueDispose(ca_queue_, /*inImmediate=*/true);
        ca_queue_ = nullptr;
      }
    }

    // No CoreAudio callback can run now. Harvest already-completed tokens first
    // and then any remaining enqueued/waiting tokens in submission order.
    std::deque<CompletedPcm> completed;
    std::vector<uint64_t> cancelled_tokens;
    {
      std::lock_guard<std::mutex> lock(ca_mu_);
      completed.swap(ca_completed_queue_);

      for (auto& slot : ca_slots_) {
        if (slot.in_use) {
          cancelled_tokens.push_back(slot.pcm_token);
          slot.in_use = false;
          slot.pcm_token = 0ULL;
          slot.byte_size = 0U;
        }
        if (dispose_queue) {
          slot.buf = nullptr;
          slot.capacity = 0U;
        }
      }

      for (const auto& item : ca_waiting_queue_) {
        cancelled_tokens.push_back(item.token);
      }
      ca_waiting_queue_.clear();
      ca_inflight_bytes_ = 0U;

      if (!dispose_queue) {
        ca_stopping_ = false;
      }
    }

    if (emit_completions) {
      for (const auto& entry : completed) {
        InvokePcmCallbackOnLoop(entry.token, entry.ok, entry.latency_bytes);
      }
      for (uint64_t tok : cancelled_tokens) {
        InvokePcmCallbackOnLoop(tok, /*ok=*/true, 0U);
      }
    }
  }
#endif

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
        if (!OpenWavFileForParams(params)) {
          prepared_ = false;
          InvokeControlCallbackOnLoop(ctrl_token, /*ok=*/false);
          return;
        }
        wav_has_params_ = true;
      }
      prepared_ = true;
      InvokeControlCallbackOnLoop(ctrl_token, /*ok=*/true);
      return;
    }

#ifdef __APPLE__
    if (mode == AudioBackendKind::COREAUDIO) {
      if (PrepareCoreAudioOnLoop(params)) {
        prepared_ = true;
        InvokeControlCallbackOnLoop(ctrl_token, /*ok=*/true);
        return;
      }

      if (requested_kind == AudioBackendKind::AUTO) {
        // Headless macOS fallback: seamlessly switch to real-time paced null.
        effective_kind.store(AudioBackendKind::NULL_SINK, std::memory_order_release);
        prepared_ = true;
        InvokeControlCallbackOnLoop(ctrl_token, /*ok=*/true);
        return;
      }

      prepared_ = false;
      InvokeControlCallbackOnLoop(ctrl_token, /*ok=*/false);
      return;
    }
#endif

    prepared_ = true;
    InvokeControlCallbackOnLoop(ctrl_token, /*ok=*/true);
  }

  void StartOnLoop(uint32_t stream_id, uint64_t ctrl_token) {
    if (stream_id != 0U || !prepared_) {
      InvokeControlCallbackOnLoop(ctrl_token, /*ok=*/false);
      return;
    }

#ifdef __APPLE__
    if (effective_kind.load(std::memory_order_acquire) == AudioBackendKind::COREAUDIO) {
      if (ca_queue_ == nullptr) {
        InvokeControlCallbackOnLoop(ctrl_token, /*ok=*/false);
        return;
      }

      const OSStatus st = AudioQueueStart(ca_queue_, nullptr);
      if (st != noErr) {
        if (requested_kind == AudioBackendKind::AUTO) {
          // Audio device disappeared or headless sandbox blocked start: drop
          // CoreAudio and continue with real-time paced null.
          StopAndDisposeCoreAudioOnLoop(/*dispose_queue=*/true, /*emit_completions=*/true);
          effective_kind.store(AudioBackendKind::NULL_SINK, std::memory_order_release);
        } else {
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
#endif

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

#ifdef __APPLE__
    if (effective_kind.load(std::memory_order_acquire) == AudioBackendKind::COREAUDIO) {
      StopAndDisposeCoreAudioOnLoop(/*dispose_queue=*/false, /*emit_completions=*/true);
    }
#endif

    const auto drained_paced = DrainPacedQueueOnLoop();
    for (uint64_t tok : drained_paced) {
      InvokePcmCallbackOnLoop(tok, /*ok=*/true, 0U);
    }

    if (effective_kind.load(std::memory_order_acquire) == AudioBackendKind::WAV) {
      FlushWavHeaderOnLoop();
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

#ifdef __APPLE__
    if (effective_kind.load(std::memory_order_acquire) == AudioBackendKind::COREAUDIO) {
      StopAndDisposeCoreAudioOnLoop(/*dispose_queue=*/true, /*emit_completions=*/true);
    }
#endif

    const auto drained_paced = DrainPacedQueueOnLoop();
    for (uint64_t tok : drained_paced) {
      InvokePcmCallbackOnLoop(tok, /*ok=*/true, 0U);
    }

    if (effective_kind.load(std::memory_order_acquire) == AudioBackendKind::WAV) {
      FlushWavHeaderOnLoop();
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

#ifdef __APPLE__
    if (effective_kind.load(std::memory_order_acquire) == AudioBackendKind::COREAUDIO) {
      if (!EnqueueOneCoreAudioBufferOnLoop(pcm_token, std::move(pcm_bytes))) {
        InvokePcmCallbackOnLoop(pcm_token, /*ok=*/false, 0U);
      }
      return;
    }
#endif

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

#ifdef __APPLE__
    StopAndDisposeCoreAudioOnLoop(/*dispose_queue=*/true, /*emit_completions=*/false);
    {
      std::lock_guard<std::mutex> lock(ca_mu_);
      if (clear_loop) {
        ca_loop_ = nullptr;
        ca_attach_token_.reset();
      }
      if (new_reset_token) {
        ca_reset_token_ = std::move(new_reset_token);
      }
    }
#else
    (void)new_reset_token;
#endif

    if (effective_kind.load(std::memory_order_acquire) == AudioBackendKind::WAV) {
      FlushWavHeaderOnLoop();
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
  if (impl_ && impl_->wav_file_.is_open()) {
    impl_->FlushWavHeaderOnLoop();
    impl_->wav_file_.close();
  }
}

Result<std::unique_ptr<HostAudioBackend>> HostAudioBackend::Create(const AudioConfig& cfg) {
  if (cfg.kind == AudioBackendKind::NONE) {
    return Status::Error(ErrorCode::INVALID_ARGUMENT,
                         "Cannot create HostAudioBackend for AudioBackendKind::NONE");
  }

  auto impl = std::make_unique<Impl>();
  impl->requested_kind = cfg.kind;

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
      if (!impl->OpenWavFileForParams(default_params)) {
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
  {
    std::lock_guard<std::mutex> lock(impl_->post_mu_);
    impl_->attached_loop_ = &loop;
    impl_->attach_token_ = new_attach_token;
    if (!impl_->reset_token_ || !impl_->reset_token_->load(std::memory_order_acquire)) {
      impl_->reset_token_ = std::make_shared<std::atomic<bool>>(true);
    }
    cur_reset_token = impl_->reset_token_;
  }

  loop.RunOnLoopSync([this, &loop, new_attach_token = std::move(new_attach_token),
                      cur_reset_token = std::move(cur_reset_token)]() mutable {
    impl_->loop_on_thread_ = &loop;
#ifdef __APPLE__
    {
      std::lock_guard<std::mutex> lock(impl_->ca_mu_);
      impl_->ca_loop_ = &loop;
      impl_->ca_attach_token_ = std::move(new_attach_token);
      impl_->ca_reset_token_ = std::move(cur_reset_token);
    }
#else
    (void)new_attach_token;
    (void)cur_reset_token;
#endif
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
