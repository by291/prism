// =============================================================================
// host/audio/coreaudio_backend.cpp — macOS CoreAudio `AudioQueue` Output Backend
// =============================================================================
//
// Keeps `<AudioToolbox/AudioToolbox.h>` strictly confined to this translation
// unit under `#ifdef __APPLE__`. Non-Apple builds compile a zero-overhead stub.
// =============================================================================

#include "host/audio/coreaudio_backend.hpp"

#ifdef __APPLE__
#include <AudioToolbox/AudioToolbox.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstring>
#include <deque>
#include <limits>
#include <mutex>
#include <utility>
#endif

namespace prism {

#ifdef __APPLE__
namespace {

// Cap individual CoreAudio buffer allocations at the VirtIO-snd period limit.
constexpr uint32_t kDefaultCoreAudioBufferBytes = 65536U;
constexpr uint32_t kMaxCoreAudioBufferBytes = 1024U * 1024U;
constexpr size_t kNumCoreAudioBuffers = 8U;

}  // namespace

struct CoreAudioOutput::Impl {
  struct PendingPcm {
    uint64_t token = 0ULL;
    std::vector<uint8_t> bytes;
  };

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

  // CoreAudio handle owned strictly by the `IoEventLoop` thread.
  AudioQueueRef ca_queue_ = nullptr;
  bool fallback_needed_ = false;
  PcmCompleteCallback pcm_cb_;

  // Leaf lock shared between the `IoEventLoop` thread and CoreAudio's
  // real-time callback thread. Never held while calling `AudioQueueStop`,
  // `AudioQueueDispose`, `AudioQueueEnqueueBuffer`, or invoking user callbacks.
  std::mutex ca_mu_;
  bool ca_stopping_ = false;
  std::array<CoreAudioSlot, kNumCoreAudioBuffers> ca_slots_{};
  std::deque<PendingPcm> ca_waiting_queue_;
  std::deque<CompletedPcm> ca_completed_queue_;
  size_t ca_inflight_bytes_ = 0U;
  // Immutable shared wrapper so the RT callback only bumps a refcount under
  // `ca_mu_` and never allocates or frees a `std::function` target under lock.
  std::shared_ptr<const WakeCallback> wake_cb_;

  void InvokePcmCallbackOnLoop(uint64_t pcm_token, bool ok, uint32_t latency_bytes) {
    if (pcm_cb_) {
      pcm_cb_(pcm_token, ok, latency_bytes);
    }
  }

  static void OnAudioQueueOutput(void* user_data, AudioQueueRef aq, AudioQueueBufferRef buf) {
    auto* self = static_cast<Impl*>(user_data);
    if (self == nullptr || buf == nullptr) {
      return;
    }

    bool need_enqueue = false;
    uint64_t enqueued_token = 0ULL;
    size_t enqueued_bytes = 0U;
    size_t slot_idx = kNumCoreAudioBuffers;
    std::shared_ptr<const WakeCallback> wake_cb;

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

      wake_cb = self->wake_cb_;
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

    if (wake_cb && *wake_cb) {
      (*wake_cb)();
    }
  }

  void DrainCompletionsOnLoop() {
    std::deque<CompletedPcm> completed;
    {
      std::lock_guard<std::mutex> lock(ca_mu_);
      completed.swap(ca_completed_queue_);
    }

    for (const auto& entry : completed) {
      InvokePcmCallbackOnLoop(entry.token, entry.ok, entry.latency_bytes);
    }
  }

  bool EnqueueOneBufferOnLoop(uint64_t pcm_token, std::vector<uint8_t> pcm_bytes) {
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

  void PumpWaitingQueueOnLoop() {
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

      if (!EnqueueOneBufferOnLoop(next.token, std::move(next.bytes))) {
        InvokePcmCallbackOnLoop(next.token, /*ok=*/false, 0U);
      }
    }
  }

  bool PrepareOnLoop(const AudioStreamParams& params) {
    // Dispose any previous queue cleanly before creating a new format queue.
    StopAndDisposeOnLoop(/*dispose_queue=*/true, /*emit_completions=*/false);
    fallback_needed_ = false;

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
      fallback_needed_ = true;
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
        fallback_needed_ = true;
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

    ca_queue_ = new_queue;
    {
      std::lock_guard<std::mutex> lock(ca_mu_);
      ca_stopping_ = false;
      ca_slots_ = new_slots;
      ca_waiting_queue_.clear();
      ca_completed_queue_.clear();
      ca_inflight_bytes_ = 0U;
    }

    return true;
  }

  void StopAndDisposeOnLoop(bool dispose_queue, bool emit_completions) {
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
};

CoreAudioOutput::CoreAudioOutput() : impl_(std::make_unique<Impl>()) {}

CoreAudioOutput::~CoreAudioOutput() {
  if (impl_) {
    impl_->StopAndDisposeOnLoop(/*dispose_queue=*/true, /*emit_completions=*/false);
  }
}

void CoreAudioOutput::SetWakeCallback(WakeCallback cb) {
  // Allocate the replacement target and destroy the previous target strictly
  // outside `ca_mu_` so CoreAudio's RT callback only bumps a refcount inside
  // the lock and never contends with heap allocation/free.
  std::shared_ptr<const WakeCallback> next =
      cb ? std::make_shared<const WakeCallback>(std::move(cb)) : nullptr;
  {
    std::lock_guard<std::mutex> lock(impl_->ca_mu_);
    impl_->wake_cb_.swap(next);
  }
}

void CoreAudioOutput::SetPcmCompleteCallback(PcmCompleteCallback cb) {
  impl_->pcm_cb_ = std::move(cb);
}

bool CoreAudioOutput::Prepare(const AudioStreamParams& params) {
  return impl_->PrepareOnLoop(params);
}

bool CoreAudioOutput::Start() {
  if (impl_->ca_queue_ == nullptr) {
    impl_->fallback_needed_ = false;
    return false;
  }

  const OSStatus st = AudioQueueStart(impl_->ca_queue_, nullptr);
  if (st != noErr) {
    impl_->fallback_needed_ = true;
    return false;
  }

  impl_->fallback_needed_ = false;
  return true;
}

bool CoreAudioOutput::SubmitPcm(uint64_t pcm_token, std::vector<uint8_t> pcm_bytes) {
  return impl_->EnqueueOneBufferOnLoop(pcm_token, std::move(pcm_bytes));
}

void CoreAudioOutput::StopAndDispose(bool dispose_queue, bool emit_completions) {
  impl_->StopAndDisposeOnLoop(dispose_queue, emit_completions);
}

void CoreAudioOutput::DrainCompletions() {
  impl_->DrainCompletionsOnLoop();
  impl_->PumpWaitingQueueOnLoop();
}

bool CoreAudioOutput::IsActive() const noexcept {
  return impl_ && impl_->ca_queue_ != nullptr;
}

bool CoreAudioOutput::TakeFallbackNeeded() noexcept {
  if (!impl_) {
    return false;
  }
  const bool needed = impl_->fallback_needed_;
  impl_->fallback_needed_ = false;
  return needed;
}

#else

struct CoreAudioOutput::Impl {};

CoreAudioOutput::CoreAudioOutput() = default;
CoreAudioOutput::~CoreAudioOutput() = default;

void CoreAudioOutput::SetWakeCallback(WakeCallback /*cb*/) {}
void CoreAudioOutput::SetPcmCompleteCallback(PcmCompleteCallback /*cb*/) {}

bool CoreAudioOutput::Prepare(const AudioStreamParams& /*params*/) {
  return false;
}

bool CoreAudioOutput::Start() {
  return false;
}

bool CoreAudioOutput::SubmitPcm(uint64_t /*pcm_token*/, std::vector<uint8_t> /*pcm_bytes*/) {
  return false;
}

void CoreAudioOutput::StopAndDispose(bool /*dispose_queue*/, bool /*emit_completions*/) {}
void CoreAudioOutput::DrainCompletions() {}

bool CoreAudioOutput::IsActive() const noexcept {
  return false;
}

bool CoreAudioOutput::TakeFallbackNeeded() noexcept {
  return false;
}

#endif

}  // namespace prism
