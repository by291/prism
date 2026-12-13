# VirtIO-snd Audio Device & Host Audio Backend Design

**Date:** 2026-12-13
**Status:** Implemented
**Scope:** VirtIO 1.2 §5.14 Sound Device (`DeviceID = 25`), Layer 2 abstract `AudioSink` contract, Layer 3 zero-external-dependency host audio backend (`src/audio/` — macOS native `AudioToolbox` CoreAudio `AudioQueue`, cross-platform real-time `IoEventLoop`-paced `null` & `wav:<path>` capture), Linux ALSA/initramfs/desktop integration, and full verification plan.

---

## 1. Intent & Why

With PCIe ECAM, VirtIO-PCI Modern 1.2, VirtIO-GPU 2D, VirtIO-Input (keyboard + absolute tablet), RFB 3.8 VNC (with VncAuth + Hextile compression), and a standalone Alpine X11/JWM desktop rootfs (`desktop.ext4`) all working end-to-end, audio output is the final piece needed to complete a full multimedia RISC-V workstation.

Upstream Alpine `linux-lts` (already cached in `tmp/linux/apks/linux-lts-6.12.120-r0.apk`) ships `virtio_snd.ko.gz` along with all four ALSA core dependencies (`soundcore.ko.gz`, `snd.ko.gz`, `snd-timer.ko.gz`, `snd-pcm.ko.gz`) — zero custom kernel builds required. On macOS, Apple's system `AudioToolbox.framework` (`AudioQueueNewOutput`) provides low-latency hardware-paced PCM playback with **zero new `vcpkg` dependencies**, while a real-time `IoEventLoop`-paced `null` / `wav:<path>` backend ensures 100% deterministic, headless-safe verification on Linux CI and macOS alike.

---

## 2. Goals, Non-Goals & Anti-Goals

### Goals
- Add a clean Layer 2 `AudioSink` contract (`src/devices/audio_backend.hpp`), matching `NetBackend` (`src/devices/net_backend.hpp`) and `DisplaySink` (`src/devices/display_backend.hpp`).
- Implement `VirtioSndBackend` (`src/devices/virtio_snd.{hpp,cpp}`) conforming to VirtIO 1.2 §5.14 / Linux 6.12 `include/uapi/linux/virtio_snd.h` (`DeviceID = 25`, PCI `0x1AF4:0x1059`, class `0x040100`, 4 virtqueues, 1 stereo PCM playback stream).
- Implement Layer 3 `src/audio/` (`prism_audio` static library) with **zero new `vcpkg` dependencies**:
  - `audio_config.{hpp,cpp}`: parses `--audio <none|auto|coreaudio|null|wav:<path>>`.
  - `host_audio_backend.{hpp,cpp}`: concrete `AudioSink` behind pImpl so `<AudioToolbox/...>` never leaks into any `.hpp` header.
- Execute **all** host audio operations (`AudioQueue` lifecycle, `IoEventLoop` timers, and WAV file I/O) asynchronously on the `IoEventLoop` thread so vCPU threads never block on host audio IPC/file I/O and the global lock graph stays strictly acyclic.
- Guarantee accurate real-time PCM pacing (hardware-paced via macOS `AudioQueue` callbacks or deadline-accumulated timers via `IoEventLoop` in `null` / `wav:<path>` modes) so ALSA playback neither underruns nor runs faster than wall clock.
- Integrate cleanly into `VirtBoard`, `Machine`, `main.cpp`, `scripts/linux.py`, `initramfs`, and `desktop.ext4` (with `alsa-utils` for `speaker-test` / `aplay`).
- Maintain strict 6-layer Include DAG hygiene, zero TSan/ASan/UBSan findings, and race-free warm reboot (`reboot -f`) and shutdown.

### Non-Goals (First Iteration)
- Microphone / PCM capture (`VIRTIO_SND_D_INPUT` on `rxq`): `rxq` (queue 3) is declared per VirtIO 1.2 §5.14.2, but only stream 0 (`VIRTIO_SND_D_OUTPUT`) is advertised; any unexpected `rxq` submission returns `VIRTIO_SND_S_NOT_SUPP`.
- Physical jacks (`jacks = 0`) and ALSA hardware mixer controls (`VIRTIO_SND_F_CTLS` not negotiated; `controls = 0`).
- Multi-stream hardware mixing (`streams = 1`; ALSA `dmix` or applications handle software mixing if needed).
- Linux ALSA/PulseAudio/PipeWire live host speaker output (Linux builds compile cleanly and use the `IoEventLoop`-paced `null` or `wav:<path>` backend; native Linux output can be added behind `HostAudioBackend` pImpl later without touching Layer 2).

### Anti-Goals
- Never add SDL2, PortAudio, OpenAL, or miniaudio to `vcpkg.json`.
- Never complete `txq` PCM playback buffers synchronously inside `OnQueueNotify` (which breaks ALSA real-time pacing).
- Never hold `VirtioTransport::mu_` across CoreAudio API calls (`AudioQueueNewOutput`/`Start`/`Stop`/`Dispose`), WAV file I/O, or `IoEventLoop::RunOnLoopSync` barriers (`AddTimer`/`RemoveTimer`).

---

## 3. Architecture & 6-Layer DAG Placement

```
Layer 5: src/main.cpp                  (--audio CLI parsing & validation)
             │
Layer 4: src/machine/                  (Machine owns HostAudioBackend; VirtBoard mounts VirtioSndBackend)
             │
Layer 3: src/audio/                    (prism_audio: AudioConfig + HostAudioBackend : AudioSink)
         ├── src/display/              (existing VncServer)
         └── src/net/                  (existing UserNetBackend)
             │
Layer 2: src/devices/                  (audio_backend.hpp + VirtioSndBackend + VirtioPciDevice class 0x040100)
             │
Layer 1: src/io/ (IoEventLoop), src/pci/, src/mmu/
             │
Layer 0: src/core/ (Status, types, virt_map)
```

### Include DAG & CMake Registration
- **`scripts/check_include_dag.py`:**
  - Add Layer 3 module `"audio": {"core", "devices", "io"}`.
  - Add `"audio"` to Layer 4 `"machine"` and Layer 5 `"."` allowlists.
  - Add `"AudioToolbox/"` to `FORBIDDEN_PUBLIC_PREFIXES` so macOS system audio headers remain strictly confined to `src/audio/host_audio_backend.cpp`.
- **`CMakeLists.txt`:**
  - Add `src/devices/virtio_snd.cpp` to `prism_devices`.
  - Add `prism_audio` static library (`src/audio/audio_config.cpp`, `src/audio/host_audio_backend.cpp`) linking `PUBLIC prism_core prism_devices prism_io`, `PRIVATE prism_warnings`, and on `APPLE`:
    ```cmake
    find_library(PRISM_AUDIOTOOLBOX_FRAMEWORK AudioToolbox REQUIRED)
    target_link_libraries(prism_audio PRIVATE ${PRISM_AUDIOTOOLBOX_FRAMEWORK})
    ```
  - Link `PUBLIC prism_audio` into `prism_machine` and `prism_devices_fs_net_tests`.

---

## 4. Layer 2 Contract & VirtIO-snd Protocol (`src/devices/`)

### 4.1 Unified `AudioSink` Contract (`src/devices/audio_backend.hpp`)

All host-side PCM lifecycle and buffer submission calls on `AudioSink` are **non-blocking** when invoked under `VirtioTransport::mu_` (posting work to `IoEventLoop` in `HostAudioBackend`), completing asynchronously via two registered callbacks:

```cpp
#include "core/status.hpp"

enum class AudioSampleFormat : uint8_t {
  S16_LE,    // 16-bit signed integer little-endian (2 bytes/sample)
  S32_LE,    // 32-bit signed integer little-endian (4 bytes/sample)
  FLOAT_LE,  // 32-bit IEEE 754 float little-endian (4 bytes/sample)
};

struct AudioStreamParams {
  uint32_t sample_rate = 48000U;
  uint8_t channels = 2U;  // 1 or 2
  AudioSampleFormat format = AudioSampleFormat::S16_LE;
  uint32_t buffer_bytes = 0U;
  uint32_t period_bytes = 0U;

  constexpr uint32_t BytesPerSample() const noexcept {
    return (format == AudioSampleFormat::S16_LE) ? 2U : 4U;
  }
  constexpr uint32_t BytesPerFrame() const noexcept {
    return BytesPerSample() * static_cast<uint32_t>(channels);
  }
  constexpr uint32_t BytesPerSecond() const noexcept {
    return BytesPerFrame() * sample_rate;
  }
};

// Invoked asynchronously on `IoEventLoop` when a control command (`Prepare` /
// `Start` / `Stop` / `Release`) finishes on the host audio backend.
using AudioControlCompleteCallback = std::function<void(uint64_t ctrl_token, bool ok)>;

// Invoked asynchronously on `IoEventLoop` when a submitted PCM playback buffer
// has finished playing (or been drained during `Stop`/`Release`).
using AudioPcmCompleteCallback =
    std::function<void(uint64_t pcm_token, bool ok, uint32_t latency_bytes)>;

class AudioSink {
 public:
  virtual ~AudioSink() = default;

  // Registers callbacks invoked strictly on the `IoEventLoop` thread (outside
  // `VirtioTransport::mu_`). Passing empty callbacks unregisters them.
  virtual void SetControlCompleteCallback(AudioControlCompleteCallback cb) = 0;
  virtual void SetPcmCompleteCallback(AudioPcmCompleteCallback cb) = 0;

  // Non-blocking async PCM lifecycle requests (safe to call under
  // `VirtioTransport::mu_`). Each invokes `AudioControlCompleteCallback` once
  // with `ctrl_token`. `Stop` and `Release` guarantee that every previously
  // submitted `pcm_token` for `stream_id` has had its `AudioPcmCompleteCallback`
  // invoked strictly BEFORE `ctrl_token` completes.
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
  // Safe both while `IoEventLoop` is running (guest VirtIO `Status=0` reset) and
  // while stopped/detached (warm reboot / teardown). Stops audio, cancels pending
  // timers/buffers, synchronizes with `IoEventLoop` so zero stale callbacks remain
  // in flight after return, and preserves the `IoEventLoop` attachment.
  virtual void Reset() = 0;
};
```

### 4.2 `VirtioSndBackend` (`src/devices/virtio_snd.{hpp,cpp}`)

#### Identity & Config Space
- `kDeviceIdSnd = 25U` (PCI `0x1AF4:0x1059`, class `0x040100` added to `ClassCodeForVirtioDevice` in `src/devices/virtio_pci.cpp`).
- Device features: `0ULL` (`VIRTIO_F_VERSION_1 | VIRTIO_F_INDIRECT_DESC` added by `VirtioTransport`; `VIRTIO_SND_F_CTLS` omitted).
- Config space (16 bytes, `struct virtio_snd_config`, little-endian):
  - `+0x00`: `jacks = 0`
  - `+0x04`: `streams = 1`
  - `+0x08`: `chmaps = 1`
  - `+0x0C`: `controls = 0`
- Virtqueues (§5.14.2):
  - Queue `0` (`kQueueControl`): `max_size = 64`
  - Queue `1` (`kQueueEvent`): `max_size = 16` — `OnQueueNotify(kQueueEvent)` is a deliberate **no-op** (Linux `virtsnd_event_populate()` pre-fills writable 8-byte event buffers during probe; they remain available until an event is emitted).
  - Queue `2` (`kQueueTx`): `max_size = 128`
  - Queue `3` (`kQueueRx`): `max_size = 16` — unexpected `rxq` submissions complete inline with `VIRTIO_SND_S_NOT_SUPP` (`0x8002`) written to the **final 8 bytes** (`total_writable - 8`) of the writable chain per VirtIO 1.2 §5.14.6.8.2.

#### Advertised PCM & Channel Map Capabilities (Verified Against Linux 6.12 `virtio_snd.h`)
- **Stream `0` (`VIRTIO_SND_R_PCM_INFO`, 32-byte `virtio_snd_pcm_info`):**
  - `hda_fn_nid = 0`, `features = 0`, `direction = 0` (`VIRTIO_SND_D_OUTPUT`)
  - `channels_min = 1`, `channels_max = 2`
  - `formats` bitmask: `(1ULL << 5)` (`S16`) `|` `(1ULL << 17)` (`S32`) `|` `(1ULL << 19)` (`FLOAT`)
  - `rates` bitmask: bits `1..7` (`8000`, `11025`, `16000`, `22050`, `32000`, `44100`, `48000`)
- **Channel Map `0` (`VIRTIO_SND_R_CHMAP_INFO`, 24-byte `virtio_snd_chmap_info`):**
  - `hda_fn_nid = 0`, `direction = 0` (`VIRTIO_SND_D_OUTPUT`), `channels = 2`
  - `positions[0] = 3` (`VIRTIO_SND_CHMAP_FL`), `positions[1] = 4` (`VIRTIO_SND_CHMAP_FR`), `positions[2..17] = 0`

#### Control Queue (`Queue 0`) Protocol & State Machine
- **Query commands (completed synchronously inline — pure in-memory, zero host I/O):**
  - `VIRTIO_SND_R_JACK_INFO (0x0001)`: returns `VIRTIO_SND_S_BAD_MSG` (since `jacks == 0`, no valid `start_id + count`).
  - `VIRTIO_SND_R_JACK_REMAP (0x0002)`: returns `VIRTIO_SND_S_NOT_SUPP`.
  - `VIRTIO_SND_R_PCM_INFO (0x0100)` & `VIRTIO_SND_R_CHMAP_INFO (0x0200)`: validate `count > 0`, overflow-safe `start_id <= N && count <= N - start_id`, `size >= sizeof(info)`, and writable tail `>= 4 + count * size` (overflow-checked); write `VIRTIO_SND_S_OK` + `count` items zero-padded to `size` bytes each per §5.14.6.4.
- **`VIRTIO_SND_R_PCM_SET_PARAMS (0x0101)` (24-byte request):**
  - Validates `stream_id == 0`, `features == 0`, `channels ∈ {1, 2}`, wire enum `format ∈ {5, 17, 19}`, wire enum `rate ∈ {1..7}`, `period_bytes > 0`, `period_bytes <= kMaxPeriodBytes (1 MiB)`, `buffer_bytes >= period_bytes`, `buffer_bytes <= kMaxBufferBytes (4 MiB)`, and both divisible by `BytesPerFrame()`.
  - Allowed in `IDLE` and `PARAMS_SET` (completes synchronously inline and sets state to `PARAMS_SET`). If called in `PREPARED` (ALSA re-configuring params without explicit `RELEASE`), dispatches async `audio_sink_->Release(0, ctrl_token)` first and transitions to `PARAMS_SET` on completion. Rejected with `VIRTIO_SND_S_IO_ERR` in `RUNNING`.
- **Async PCM lifecycle commands (`PREPARE`, `START`, `STOP`, `RELEASE`):**
  - `PREPARE (0x0102)`: valid in `PARAMS_SET` or `PREPARED` → dispatches `audio_sink_->Prepare(0, ctrl_token, params_)` → completes `controlq` with `VIRTIO_SND_S_OK` and sets state `PREPARED` (or `VIRTIO_SND_S_IO_ERR` on failure).
  - `START (0x0104)`: valid in `PREPARED` → dispatches `audio_sink_->Start(0, ctrl_token)` → sets state `RUNNING`.
  - `STOP (0x0105)`: valid in `RUNNING` (and idempotent in `PREPARED`) → dispatches `audio_sink_->Stop(0, ctrl_token)` → all in-flight `txq` buffers complete first, then `controlq` completes and sets state `PREPARED`.
  - `RELEASE (0x0103)`: valid in `PREPARED`, `RUNNING`, `PARAMS_SET`, and idempotently in `IDLE` → dispatches `audio_sink_->Release(0, ctrl_token)` (when `PREPARED`/`RUNNING`) or completes inline (when `PARAMS_SET`/`IDLE`) → sets state `IDLE`.
- **TX Queue (`Queue 2`) Handling & OOM Bounds:**
  - Caps: `kMaxPcmXferBytes = 1 MiB` per buffer, `kMaxInFlightTx = 128` (matching `kQueueTx` `max_size = 128`), and `kMaxTotalInFlightBytes = 16 MiB` total buffered PCM bytes across all in-flight `txq` descriptors.
  - Rejects `stream_id != 0`, state not in `{PREPARED, RUNNING}`, `pcm_len == 0`, `pcm_len > kMaxPcmXferBytes`, `pcm_len % BytesPerFrame() != 0`, or total in-flight bytes exceeding `16 MiB` inline with `VIRTIO_SND_S_BAD_MSG` / `VIRTIO_SND_S_IO_ERR`.
  - Valid chains allocate a monotonic `pcm_token`, save `{head_index, status_descs, payload_bytes, reset_gen}` in `pending_tx_` (protected by `VirtioTransport::mu_`), and call `audio_sink_->SubmitPcm(0, pcm_token, std::move(pcm_bytes))`.

### 4.3 Deadlock-Free Lock Hierarchy, Teardown & Reset Invariants

1. **Strict Acyclic Lock Graph:**
   - Guest CPU hart (`OnQueueNotify`): `VirtioTransport::mu_` → `HostAudioBackend::post_mu_` → `IoEventLoop::task_mu_` (non-blocking `Post()` only — NEVER calls `RunOnLoopSync`, CoreAudio, or file I/O).
   - CoreAudio real-time thread (`OnAudioQueueOutput`): `HostAudioBackend::ca_mu_` → `HostAudioBackend::post_mu_` → `IoEventLoop::task_mu_` (non-blocking `Post()` only — NEVER touches `VirtioTransport::mu_`).
   - `IoEventLoop` thread (async control / PCM callbacks): `VirtioTransport::mu_` → `Plic::mu_` (identical to `VirtioNetBackend` RX and `VirtioInputBackend` events).
   - **Zero cycles; TSan-clean by construction.**
2. **Non-Destructive `DrainAsync()` vs Reset (`VirtioFsBackend` Pattern):**
   - `OnReset()` (called under `VirtioTransport::mu_`): increments `reset_gen_`, sets `needs_sink_reset_.store(true, release)`, clears `pending_ctrl_` and `pending_tx_`, resets `stream_state_ = IDLE`.
   - `DrainAsync()` (called strictly OUTSIDE `VirtioTransport::mu_`): invokes `audio_sink_->Reset()` **only** when `needs_sink_reset_.exchange(false, acq_rel)` is `true` — preserving `VirtBoard::DrainAsyncIo()`'s non-destructive semantics while guaranteeing a full synchronous drain on VirtIO reset and `~VirtioTransport()`.
   - `~VirtioSndBackend()` unregisters `SetControlCompleteCallback({})` and `SetPcmCompleteCallback({})` cleanly.
3. **Zero UAF on Reset & Detach:**
   - `HostAudioBackend` guards all posted `IoEventLoop` lambdas with a `shared_ptr<atomic<bool>>` generation token (matching `VncServer::attach_active_` / `UserNetBackend::attach_active_`).
   - `HostAudioBackend::Reset()` flips the reset token, runs a synchronous `RunOnLoopSync` cleanup on `IoEventLoop` (disposing `AudioQueue`, removing timers, finalizing WAV header, clearing pending buffers) when attached, and leaves the `IoEventLoop` attachment intact for subsequent boots/streams.
   - `HostAudioBackend::DetachFromEventLoop()` flips `attach_active_`, runs `RunOnLoopSync` to dispose `AudioQueue` / remove timers / flush WAV header / clear `loop_on_thread_ = nullptr` strictly BEFORE `io_loop_->Stop()`.

---

## 5. Layer 3 Host Audio Backends (`src/audio/`)

### 5.1 CLI Configuration (`src/audio/audio_config.{hpp,cpp}`)
- `--audio <spec>` (default `"none"`):
  - `"none"`: `VirtioSndBackend` not mounted (zero overhead for bare-metal / CLI tests).
  - `"auto"`: selects `COREAUDIO` on macOS (`#ifdef __APPLE__`), `NULL_SINK` on Linux/other platforms.
  - `"coreaudio"`: explicit macOS `AudioToolbox` `AudioQueueNewOutput` (returns `UNIMPLEMENTED` on non-Apple hosts).
  - `"null"`: cross-platform `IoEventLoop`-paced silent sink (exact real-time period timing).
  - `"wav:<path>"`: cross-platform `IoEventLoop`-paced sink writing a valid RIFF/WAVE file to `<path>`.
    - `HostAudioBackend::Create()` eagerly validates/opens `<path>` (truncating to create/verify writability) so invalid CLI paths fail fast before booting.
    - If a guest re-issues `Prepare` with identical format/rate/channels, subsequent playback appends to the WAV stream; if format/rate/channels change (or 0 payload bytes have been written), the file rewinds and writes a fresh 44-byte RIFF/WAVE header matching the new parameters.

### 5.2 `HostAudioBackend` (`src/audio/host_audio_backend.{hpp,cpp}`)

All `Prepare`/`Start`/`Stop`/`Release`/`SubmitPcm` calls enqueue onto the `IoEventLoop` thread via non-blocking `Post()` (so every `AudioQueue` lifecycle call, `IoEventLoop` timer call, and WAV write runs single-threaded on the `IoEventLoop` thread).

- **macOS `AudioToolbox` (`COREAUDIO`, under `#ifdef __APPLE__` inside `.cpp` pImpl):**
  - `PrepareOnLoop`: disposes any previous `AudioQueueRef`, builds `AudioStreamBasicDescription` (`kAudioFormatLinearPCM`, packed signed integer or IEEE float, exact `sample_rate`/`channels`/`BytesPerFrame`), calls `AudioQueueNewOutput(&asbd, &OnAudioQueueOutput, impl, nullptr, nullptr, 0, &queue_)`, allocates `kNumQueueBuffers = 8` buffers. If `AudioQueueNewOutput` fails on a headless macOS host with no audio device and mode was `auto`, logs a warning and falls back seamlessly to `NULL_SINK` pacing!
  - `SubmitPcmOnLoop`: copies PCM into a free `AudioQueueBufferRef` and calls `AudioQueueEnqueueBuffer` (works in both `PREPARED` pre-fill and `RUNNING`!), queueing excess periods in a FIFO deque if all 8 hardware buffers are active.
  - `StartOnLoop`: calls `AudioQueueStart(queue_, nullptr)`.
  - `OnAudioQueueOutput` (CoreAudio real-time thread): under `ca_mu_`, if `stopping` is set, ignores callback; otherwise pops completed `pcm_token`, immediately refills & re-enqueues the buffer from the FIFO deque if available, and posts `OnPcmPlayedOnLoop(pcm_token, latency_bytes)` via non-blocking `Post()`.
  - `StopOnLoop` / `ReleaseOnLoop`: sets `stopping = true` under `ca_mu_`, calls `AudioQueueStop(queue_, true)` outside `ca_mu_` (safe because `OnAudioQueueOutput` never blocks on `VirtioTransport::mu_`), drains every uncompleted `pcm_token` by invoking `pcm_cb_(token, true, 0)`, disposes `queue_` on `Release`, and finally invokes `ctrl_cb_(ctrl_token, true)`.
- **Cross-Platform Paced `NULL_SINK` & `WAV`:**
  - In `PREPARED` state, `SubmitPcmOnLoop` appends `{pcm_token, pcm_bytes}` to `paced_queue_` **without** arming the pacing timer or writing WAV bytes.
  - `StartOnLoop` sets `running = true`, initializes `next_due_ = steady_clock::now()`, and arms a single `IoEventLoop::AddTimer` for the front buffer's exact duration `period_ns = (pcm_bytes.size() * 1'000'000'000ULL) / params.BytesPerSecond()` (with sub-millisecond remainder accumulated monotonically so 44.1 kHz / 48 kHz never drift).
  - When the timer fires on `IoEventLoop`: pops the front buffer, writes its PCM bytes to the WAV file (if `WAV` mode), computes `latency_bytes`, invokes `pcm_cb_(token, true, latency_bytes)`, and re-arms the timer if more buffers are queued.
  - `StopOnLoop` / `ReleaseOnLoop`: cancels the pacing timer via `RemoveTimer`, drains all remaining queued buffers via `pcm_cb_(token, true, 0)`, updates the WAV RIFF/data header sizes, and invokes `ctrl_cb_(ctrl_token, true)`.
- **Headless WFI Wake Continuity:**
  - Exposes `bool HasActiveStream() const noexcept` (`std::atomic<bool>`) set to `true` while any stream is `RUNNING` or has pending async control/PCM work, wired into `has_external_wake_sources` in `Machine::RunHartLoop` so headless guests parked in `WFI` waiting on audio IRQs never halt prematurely.

---

## 6. Machine, CLI, Linux Initramfs & Desktop Integration

1. **`VirtBoard` (`src/machine/virt_board.{hpp,cpp}`):**
   - Forward-declare `AudioSink`, `VirtioSndBackend`.
   - Add `AudioSink* audio_sink = nullptr;` to `VirtBoardConfig`.
   - When `cfg.audio_sink != nullptr`, mount `VirtioSndBackend(cfg.audio_sink)` via `AttachVirtioBackend(...)` and call `snd_raw->AttachTransport(snd_res.Value())`.
   - Expose `VirtioSndDev()` (`VirtioTransport*`) and `VirtioSnd()` (`VirtioSndBackend*`) accessors.
2. **`Machine` (`src/machine/machine.{hpp,cpp}`):**
   - Forward-declare `HostAudioBackend`.
   - Add `std::string audio_spec = "none";` to `MachineConfig::PlatformConfig`.
   - Declare `std::unique_ptr<HostAudioBackend> audio_backend_;` alongside `vnc_server_` and `user_net_` (AFTER `io_loop_`, BEFORE `board_` so reverse destruction destroys `board_` → `audio_backend_` → `io_loop_`).
   - Wire `AttachToEventLoop(*io_loop_)` (with rollback in `if (!io_st.IsOk())`), `DetachFromEventLoop()` in `detach_io_and_stop()` and `~Machine()`, `audio_backend_->Reset()` in `PerformWarmReboot()`, and `audio_backend_->HasActiveStream()` in `has_external_wake_sources`.
3. **`src/main.cpp`:**
   - Add `--audio <none|auto|coreaudio|null|wav:<path>>` (default `"none"`), validated eagerly via `ParseAudioOption`.
4. **Linux Initramfs & `desktop.ext4` (`scripts/`):**
   - `scripts/linux_tools/fetch.py`: add `"soundcore"`, `"snd"`, `"snd-timer"`, `"snd-pcm"`, `"virtio_snd"` to `VIRTIO_MODULES`, and `"alsa-utils"` to `DESKTOP_PACKAGES`.
   - `scripts/linux_assets/initramfs/init`: `insmod` all 5 audio modules (`2>/dev/null || true`).
   - `scripts/linux_tools/{env,run}.py`: add `audio: str | None = None` to `build_prism_cmd` and `--audio` to `scripts/linux.py run` (defaulting to `"auto"` when `--desktop` is used unless overridden).

---

## 7. Verification & Testing Plan

1. **Unit Tests (`tests/unit/test_audio.cpp`, linked into `prism_devices_fs_net_tests`):**
   - `AudioConfigTest`: parses `none`, `auto`, `coreaudio`, `null`, `wav:/tmp/out.wav`, rejects empty/unknown specs and empty `wav:`.
   - `VirtioSndTest`: verifies config space (`jacks=0, streams=1, chmaps=1, controls=0`), `JACK_INFO`/`JACK_REMAP`, `PCM_INFO`/`CHMAP_INFO` (including stride zero-padding & overflow rejection), `SET_PARAMS` validation, `eventq` no-op notify, `rxq` `NOT_SUPP` at `total_writable - 8`, full async `SET_PARAMS` → `PREPARE` → pre-fill `txq` → `START` → async completion → `STOP` draining in-flight `txq` → `RELEASE` → `Reset()`.
   - `HostAudioBackendTest`: verifies `null` real-time pacing over `IoEventLoop`, `wav:<tmp>` RIFF header + exact PCM payload round-trip (including format change rewrite), and concurrent `SubmitPcm`/`Stop`/`Reset`/`DetachFromEventLoop` stress under **ASan/UBSan** and **TSan** (0 warnings, 0 leaks, 0 races).
   - `VirtBoardTest`: verifies PCI (`0x1AF4:0x1059`, class `0x040100`) and MMIO mounting when `audio_sink != nullptr`, and zero sound devices when `audio_sink == nullptr`.
2. **End-to-End Linux 6.12 System Test (`tests/system/test_linux_boot.py`):**
   - `test_linux_virtio_snd_alsa_probe_playback_wav_and_warm_reboot`:
     - Boots Alpine Linux 6.12 with `--audio wav:<tmp_path>/out.wav`.
     - Verifies `/proc/asound/cards` reports `VirtIO SoundCard` (`virtio_snd`), `/dev/snd/pcmC0D0p` exists, and `/proc/asound/card0/pcm0p/info` is valid.
     - If `desktop.ext4` (with `alsa-utils`) is present, or via an in-guest ALSA playback check, plays a known 440 Hz stereo `S16_LE` sine tone and asserts `<tmp_path>/out.wav` contains a valid RIFF/WAVE header and non-zero periodic PCM waveform.
     - Executes `reboot -f` warm reboot and `poweroff -f` clean exit with zero kernel panics or Oops.
3. **Static & Sanitizer Gates:**
   - `python3 scripts/check_include_dag.py --verbose` (0 violations).
   - `clang-format --dry-run --Werror` across all C++ files.
   - Full Release CTest, ASan/UBSan, and TSan verification.

---

## 8. Grouped Commit Plan

1. `feat(devices): add AudioSink contract and VirtioSndBackend 1.2 playback device`
2. `feat(audio): add Layer 3 HostAudioBackend with macOS CoreAudio, paced null, and WAV sinks`
3. `feat(machine): wire HostAudioBackend, VirtioSndBackend, and --audio CLI`
4. `feat(scripts,tests): bundle ALSA/virtio_snd modules, add alsa-utils to desktop, and add Linux audio test`
5. `docs: document VirtIO-snd audio subsystem and CoreAudio/WAV backends`
