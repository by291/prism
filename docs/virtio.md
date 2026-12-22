# PCIe ECAM, VirtIO 1.2 (PCI MSI-X & MMIO), Async I/O & Host Backends

This document specifies `prism`'s arch-neutral `VirtioBoardHost` (`src/machine/boards/virtio_board_host.{hpp,cpp}`), Layer 2 PCIe ECAM + MSI-X bus (`src/hw/pci/`), unified `VirtioTransport` core and thin PCI/MMIO adapters (`src/hw/virtio/`), shared `AsyncIoPool` & `VirtioAsyncDispatcher`, and the VirtIO device + host backend pairs for block storage, RNG, console, rootless `libslirp` networking, VNC 2D graphics/input, and audio playback.

For VirtIO-fs multi-queue, DAX shared memory windows, and the embedded FUSE v7.31 server, see [docs/virtio-fs.md](virtio-fs.md).

---

## 1. Shared `VirtioBoardHost` & Device Mounting Matrix

`VirtioBoardHost` (`src/machine/boards/virtio_board_host.{hpp,cpp}`) is shared identically by both RISC-V `VirtBoard` and ARM64 `ArmVirtBoard`, configured via `VirtioBoardTopology` (ECAM/MMIO32/MMIO64 bases, PCIe INTx IRQ base, VirtIO-MMIO base/stride/IRQ base, and `--virtio-transport pci|mmio`):

- **Default Transport:** `--virtio-transport pci` (matching upstream QEMU `virt`); `--virtio-transport mmio` mounts up to 8 VirtIO-MMIO v2 slots for bare-metal `xv6` or minimal MMIO-only kernels.
- **PCIe Bus 0 Allocation:** Slot `0` (`00:00.0`) is `gpex-root`; slots `1..31` dynamically attach active VirtIO PCI endpoints with Requester-ID `slot << 3` wired to `PlatformIrqController::WriteMsi(addr, data, requester_id)`.
- **Destruction Order Invariant:** `VirtioBoardHost` declares `io_pool_` *before* `pci_host_` and `virtio_mmio_slots_` (out-of-line destructor), and boards declare `irq_ctrl_` / `gic_` *before* `virtio_host_`, guaranteeing every VirtIO backend detaches and drains before `AsyncIoPool` joins workers and before interrupt controllers or `AddressSpace` destroy.

| Peripheral | DeviceID | PCI ID (`0x1AF4`) & Class | MMIO Slot | Mounting Policy |
|---|---:|---|---:|---|
| **Block** | `2` | `0x1042` (`0x010000`) | Slot `0` | Mounted only when `--drive <disk>` is specified |
| **RNG** | `4` | `0x1044` (`0x00FF00`) | Slot `1` | Enabled by default |
| **Console** | `3` | `0x1043` (`0x078000`) | Slot `2` | `/dev/hvc0`; mounted unless `--console uart` |
| **Network** | `1` | `0x1041` (`0x020000`) | Slot `3` | Mounted when `--net user` or `--hostfwd` is active |
| **Filesystem** | `26` | `0x105A` (`0x018000`) | Slots `4..7` | `--share` (up to **16** PCI / **4** MMIO; `1..16` queues; PCI BAR4 DAX) |
| **GPU (2D)** | `16` | `0x1050` (`0x038000`) | Next free | Mounted when `--vnc` is specified |
| **Input (Kbd + Tablet)** | `18` | `0x1052` (`0x098000`) | Next 2 free | 2× `VirtioInputBackend` (`KEYBOARD` + `TABLET`) when `--vnc` is specified |
| **Sound** | `25` | `0x1059` (`0x040100`) | Next free | Mounted when `--audio != none` |

---

## 2. PCIe ECAM Bus, MSI-X & Unified `VirtioTransport`

### Layer 2 PCIe ECAM Host Bridge (`src/hw/pci/pci_device.{hpp,cpp}`, `pci_host.{hpp,cpp}`)

- **`PciDevice`:** Standard Type 0 PCIe function (256 B config space zero-extended to 4 KiB ECAM), 32-bit/64-bit MMIO BAR sizing protocol (`>= 4 KiB` power-of-2), `Command` (`MSE`/`BME`/`INTX_DISABLE`), live `Status.INTX_STATUS`, 4-byte-aligned Capability builder starting at `0x40`, and generic **PCIe MSI-X (`cap_id = 0x11`, `kMaxMsixVectors = 64`)**:
  - 12-byte capability (`MsgCtrl`: `N-1`, `FuncMask` bit 14, `Enable` bit 15; Table BIR/off; PBA BIR/off).
  - Leaf `msix_mu_` guards table entries (`ctrl` resets to `1` = masked) and RO `uint64_t msix_pba_`. Enabling MSI-X suppresses INTx immediately (PCIe §6.8.3.3); unmasking collects pending PBA entries under `msix_mu_` and invokes `on_msi_write_` strictly outside `msix_mu_`.
- **`PciHostBridge`:** Built-in QEMU `gpex-root` (`0x1B36:0x0008`, class `0x060000`) at `00:00.0` + 31 Bus 0 endpoint slots. Registers three static `Device` views (`EcamDevice`, `Mmio32Device`, `Mmio64Device`) into `AddressSpace` so `AddressSpace::mmio_regions_` stays static and lock-free while BAR remapping updates `active_bars_` under leaf `bar_mu_` (released *before* invoking `PciDevice::Bar{Read,Peek,Write,ZeroBlock}`). Swizzles shared INTx `(slot, pin)` onto 4 board IRQs (`irq_base + ((slot + pin - 1) & 3)`) using per-line 32-bit slot bitmasks under `irq_mu_`.

### Unified `VirtioTransport` Core & Thin Adapters (`src/hw/virtio/virtio_{transport,pci,mmio}.{hpp,cpp}`)

- **`VirtioTransport`:** Single VirtIO 1.2 modern core shared by both transports and all 8 device classes:
  - Automatically negotiates `VIRTIO_F_VERSION_1` (bit 32) and `VIRTIO_F_INDIRECT_DESC` (bit 28). Enforces power-of-two `QueueNum` (`<= 32768`, `<= max_size`), loads `avail->idx` (`acquire`) / publishes `used->idx` (`release`) via `std::atomic_ref<uint16_t>` with unaligned fallback, guards all address arithmetic with `CheckedAddU64`, and expands `VIRTQ_DESC_F_INDIRECT` tables (up to `1024` entries, cycle/nesting checked) into flat `VirtqChain`s.
  - Bounded `VirtqChain` helpers (`Partition`, `SumBytes`, `TotalWritableBytes`, `GatherReadable`, `StreamReadable`, `ScatterWritable`, `ScatterWritableSpans`, `ScatterToDescs`) and automatic 4 KiB DMA SMC code-page notification (`DmaWriteLocked`, `PushUsedLocked`, `NotifyCodePages`).
  - **Two-phase `ResetAndDrain` gate:** Under `mu_`, waits on `reset_cv_`, sets `resetting_ = true`, runs `ResetLocked()` (clears state/queues, invokes non-blocking `backend_->OnReset()`, lowers IRQ), releases `mu_` for `backend_->DrainAsync()`, then clears `resetting_`. While `resetting_ == true`, guest status reads return `1` and non-reset writes are ignored while `WithLockedAccess()` stays open for exiting workers.
- **`VirtioPciDevice` (VirtIO 1.2 §4.1 Modern non-transitional):**
  - **BAR0+1 (`16 KiB`, 64-bit non-prefetch):** `0x0000` `COMMON_CFG` (56 B), `0x1000` `NOTIFY_CFG` (`mult = 4`), `0x2000` `ISR_CFG` (read-to-clear; `BarPeek` side-effect-free), `0x3000` `DEVICE_CFG` — advertised via 4 Vendor-Specific Capabilities (`cap_id = 0x09`).
  - **BAR2+3 (`8 KiB`, 64-bit non-prefetch):** `0x0000` MSI-X Table, `0x1000` MSI-X PBA (`1 + NumQueues()` vectors; `config_msix_vector_` & `queue_msix_vectors_` atomic, reset to `0xFFFF` on reset).
  - **BAR4+5 (optional, 64-bit prefetchable):** Registered automatically when `backend->SharedMemoryRegion()` is present (VirtIO-fs DAX), appending 24-byte `VIRTIO_PCI_CAP_SHARED_MEMORY_CFG` (`cap_type = 8`, `bar = 4`, `id = 0`) and enabling `BarZeroBlock` for `cbo.zero` (returning `false` on BAR0/BAR2).
- **`VirtioMmioDevice` (VirtIO 1.2 §4.2 MMIO v2):** `MagicValue = 0x74726976`, `Version = 2`, `VendorID = 0x554D4551`, wired to a dedicated board IRQ line.

---

## 3. `AsyncIoPool` & Shared `VirtioAsyncDispatcher`

### `AsyncIoPool` (`src/hw/virtio/async_io_pool.{hpp,cpp}`)

Shared bounded FIFO worker pool (`clamp(hardware_concurrency, 2, 4)` workers, `kDefaultMaxQueueDepth = 2048`) backing `VirtioBlkBackend` and `VirtioFsBackend`:
- **Zero-alloc SBO tasks:** Uses a move-only 256-byte `alignas(16)` small-buffer-optimized `AsyncTask` (avoiding heap allocations per I/O request).
- **Two-step reservation backpressure:** Callers invoke non-blocking `TryReserve()` *before* `PopAvail`. If full or stopping, `TryReserve()` sets `had_backpressure_ = true` without consuming guest descriptors; otherwise `SubmitReserved(task)` cannot fail, and `CancelReservation()` releases unused reservations.
- **Cross-device capacity watchers:** `RegisterCapacityWatcher` / `UnregisterCapacityWatcher` notify backends strictly on worker threads whenever capacity opens after backpressure, preventing starvation across sibling devices. Per-watcher `in_flight` tracking wraps each individual callback invocation so unregistering sibling watcher B never blocks behind unrelated slow watcher A.
- **Deadlock-free `Shutdown()` & WFI tracking:** Workers exit only when `stopping_ && queue_.empty() && !capacity_notify_pending_ && reserved_ == 0U`. Dropping `active_tasks_` `1 → 0` fires `on_idle_wake_()` outside `mu_`.

### `VirtioAsyncDispatcher` (`src/hw/virtio/virtio_async_dispatcher.{hpp,cpp}`)

Shared async queue dispatcher (`kMaxQueues = 64`, matching `VirtioTransport`'s 64-bit `dirty_queue_mask` and covering VirtIO-blk's 1 queue and VirtIO-fs's hiprio + up to 16 request queues):
- **Zero-alloc hot path:** Reuses `VirtqChain scratch_chain_` and a templated single-wrap `DrainQueue` loop (`TryReserve → PopAvail → prepare_fn`).
- **Dekker wakeup recheck & reset-epoch safety:** When `TryReserve()` fails under backpressure, `DrainQueue` publishes `pending_redrain_[queue_idx]` with `seq_cst` before probing `TryReserve()` a second time against `AsyncIoPool::WorkerLoop()` / `CancelReservation()`, eliminating lost wakeups. The capacity watcher captures `reset_gen_` before scanning `pending_redrain_` and re-checks it under `VirtioTransport::mu_` so stale pre-reset wakeups are dropped cleanly. Wraps submitted jobs in RAII `InFlightGuard` (task captures destroy strictly before `in_flight_` drops to zero); pre-reset jobs abort early when `reset_gen_ != gen`; `CompleteOnTransport` re-checks `reset_gen_` under `VirtioTransport::mu_` before writeback, raises IRQ only when `PushUsed` succeeds, and re-drains queues flagged `pending_redrain_`.
- **Destruction invariant:** Declared as the **last** data member of owning backends, calling `dispatcher_.Detach(on_drained)` at the top of the backend destructor.

---

## 4. VirtIO Block, RNG, Console & Rootless `libslirp` Networking

### `VirtioBlkBackend` (`src/hw/virtio/virtio_blk.{hpp,cpp}`)

- `DeviceID = 2`, `VIRTIO_BLK_F_FLUSH`, 1 queue (`max_size = 128`). Stateless POSIX `pread`/`pwrite`/`fsync` on `O_RDWR | O_CLOEXEC` fds (or `std::shared_mutex`-guarded `mem_image_` in tests), enforcing `kMaxRequestBytes = 4 MiB` with compact `SmallArray<..., 4>` descriptors (zero heap allocation on typical 4 KiB–64 KiB requests).
- **`VIRTIO_BLK_T_FLUSH` write-sequence barrier:** Under leaf lock `flush_mu_` (`VirtioTransport::mu_ → flush_mu_`), each `kReqOut` allocates `write_seq = ++next_write_seq_` in `active_write_seqs_`, while `kReqFlush` captures `barrier_seq = next_write_seq_`. `kReqOut` removes its sequence via RAII `WriteSeqGuard` and notifies `flush_cv_` after `WriteDisk()`. `kReqFlush` waits until `dispatcher_.ResetGen() != job.gen` or no `seq <= barrier_seq` remains (deadlock-free via FIFO `AsyncIoPool`), then runs `fsync`. `OnReset()` calls `dispatcher_.BeginReset()` and notifies `flush_cv_` under `flush_mu_`.

### `VirtioRngBackend` (`src/hw/virtio/virtio_rng.{hpp,cpp}`)

- `DeviceID = 4`, 1 queue (`max_size = 64`). Synchronously fills writable descriptors via `DramHostPtr` + `FillHostEntropy` (`arc4random_buf` on macOS/BSD, `getrandom`/`/dev/urandom` on Linux) + `NotifyCodePages`.

### `VirtioConsoleBackend` (`src/hw/virtio/virtio_console.{hpp,cpp}`)

- `DeviceID = 3`, `/dev/hvc0`, `VIRTIO_CONSOLE_F_SIZE`, RX queue `0` + TX queue `1` (`max_size = 64`), 4-byte `cols`/`rows` config defaulting to `80x24`.
- `ProcessTx` streams via `chain.StreamReadable` capped at `64 KiB` (zero heap allocation). `DrainRx` bounds `rx_buffer_` at `4096 B` and pops strictly `written` bytes to preserve rollback on partial/failed DMA. `SetSize` updates config and fires `NotifyConfigChange()` on host `SIGWINCH`.

### `VirtioNetBackend` & `UserNetBackend` (`src/hw/virtio/virtio_net.{hpp,cpp}`, `src/host/net/`)

- **`VirtioNetBackend`:** `DeviceID = 1`, `VIRTIO_NET_F_MAC | VIRTIO_NET_F_STATUS`, 12-byte `virtio_net_hdr_v1`, RX queue `0` + TX queue `1` (`max_size = 256`), Ethernet frame bounds `14..1522 B`, `rx_pending_` capped at `128` frames (tail-drop). `OnReset()` clears only `rx_pending_`.
- **`UserNetBackend` (`libslirp` + `IoEventLoop`):**
  - Confines `<libslirp.h>` / `<glib.h>` to `user_net_backend.cpp` behind pImpl; zero global state; ignores `SIGPIPE` once via `std::call_once`.
  - Virtual IPv4 NAT subnet `10.0.2.0/24`: Guest `10.0.2.15` (built-in DHCPv4), Gateway `10.0.2.2` (host loopback alias), DNS `10.0.2.3:53` (host resolver).
  - **100% event-driven on `IoEventLoop`:** All `libslirp` calls run on the single I/O loop thread. `SyncSlirpPollState()` reconciles `slirp_pollfds_fill_socket()` onto `IoEventLoop` watches and arms a one-shot timer only when `timeout_ms != UINT32_MAX`; `OnUnregisterPollSocket` removes the `libuv` watch synchronously before `libslirp` closes the fd.
  - **Non-blocking TX & warm reboot:** `SendFrame()` queues under `tx_mu_` (cap `256` frames) and posts a token-guarded drain task (`VirtioTransport::mu_ → tx_mu_ → IoEventLoop::task_mu_`). Repeatable `--hostfwd tcp:[bind_addr]:<host_port>-[guest_ip]:<guest_port>` supports ephemeral `host_port = 0` (`BoundHostFwdPorts()`); `Reset()` recreates `Slirp*` during warm reboot while re-binding every rule on its exact pinned host port.

---

## 5. VirtIO-GPU 2D, VirtIO-Input & Zero-Dependency `VncServer`

- **`DisplaySink` contract (`src/host/display/display_backend.hpp`):** Decouples Layer 2 GPU/Input devices from Layer 1 `VncServer` via canonical 32-bpp little-endian `B8G8R8X8` (`[B,G,R,X]`, zero-swap from Linux `DRM_FORMAT_XRGB8888`), exposing `PresentFrame`, `BlankDisplay`, `SetKeyboardCallback`, `SetPointerCallback`, and `Reset`.
- **`VirtioGpuBackend` (`src/hw/virtio/virtio_gpu.{hpp,cpp}`, `DeviceID = 16`, PCI `0x1050`):**
  - 16-byte config (`num_scanouts = 1`, `num_capsets = 0`), `controlq` (`0`, `max 64`), `cursorq` (`1`, `max 16`).
  - Full 2D command set (`0x0100..0x0107` + cursor `0x0300`/`0x0301`), echoing `VIRTIO_GPU_FLAG_FENCE` + `fence_id` on every response, supporting all 8 32-bpp VirtIO-GPU formats with a zero-conversion fast path for `B8G8R8{X,A}8_UNORM`.
  - OOM guards: `256` resources, `4096×4096` max surface, `128 MiB` total VRAM, `16,384` backing entries, `512 KiB` max control request.
- **`VirtioInputBackend` (`src/hw/virtio/virtio_input.{hpp,cpp}`, `DeviceID = 18`, PCI `0x1052`):**
  - Two instances when `--vnc` is active: `KEYBOARD` (`KEY_ESC..KEY_COMPOSE`, `EV_SYN`, `EV_REP`) and `TABLET` (`ABS_X`/`ABS_Y` `0..32767`, `BTN_LEFT`/`MIDDLE`/`RIGHT`, `REL_WHEEL`/`HWHEEL`). Serves 136-byte `select`/`subsel` config space and delivers 8-byte `virtio_input_event` structs over `eventq` (bounded `512`-event FIFO, plus `statusq` LED acks).
- **`VncServer` (`src/host/display/vnc_{auth,config,keymap,server}.{hpp,cpp}`, `vnc_protocol.cpp`):**
  - Pure C++20 RFC 6143 (RFB `3.3`/`3.7`/`3.8`) server with **zero extra external dependencies**, driven strictly by `IoEventLoop` non-blocking TCP watches (`--vnc <port|host:port>[,password=<pwd>]`, `--display <WxH>` default `1024x768`, even `320x200..3840x2160`).
  - Supports `SecurityType::None (1)` and RFC 6143 §7.2.2 **`VncAuth (2)`** DES challenge-response (compatible with macOS Screen Sharing.app), **RFC 6143 §7.7.4 Hextile (`encoding = 5`)** compression alongside `Raw (0)`, arbitrary `SetPixelFormat`, `DesktopSize (-223)`, dirty-rectangle coalescing, `32 MiB` TX / `2 MiB` RX / `1 MiB` CutText caps, X11 keysym → Linux `KEY_*` translation, and warm-reboot `Reset()` preserving the listening socket and viewer.
  - Lock order: `VirtioTransport::mu_ → VncServer::fb_mu_ → IoEventLoop::task_mu_`; `cb_mu_` leaf copied before invoking input callbacks on `IoEventLoop`.

---

## 6. VirtIO-snd & Zero-Dependency `HostAudioBackend`

- **`AudioSink` contract (`src/host/audio/audio_backend.hpp`):** Non-blocking async `Prepare`/`Start`/`Stop`/`Release`/`SubmitPcm` + synchronous out-of-lock `Reset()`; `Stop`/`Release` strictly complete every in-flight `pcm_token` *before* `ctrl_token` (VirtIO 1.2 §5.14.6.6.5).
- **`VirtioSndBackend` (`src/hw/virtio/virtio_snd.{hpp,cpp}`, `DeviceID = 25`, PCI `0x1059`):**
  - 16-byte RO config (`jacks = 0`, `streams = 1`, `chmaps = 1`, `controls = 0`), 4 queues: `controlq` (`0`, `64`), `eventq` (`1`, `16`, parks buffers), `txq` (`2`, `128`), `rxq` (`3`, `16`, writes `VIRTIO_SND_S_NOT_SUPP` at final 8 writable bytes).
  - Stream 0 (`OUTPUT`): `1..2` channels, `S16_LE` / `S32_LE` / `FLOAT_LE`, `8000..48000 Hz`, channel map `FL`/`FR`; state machine `IDLE → PARAMS_SET → PREPARED ↔ RUNNING → IDLE`.
  - OOM guards: `4 MiB` max buffer, `1 MiB` max period/xfer, `128` max in-flight TX buffers, `16 MiB` total in-flight PCM. Non-destructive `DrainAsync()` resets `AudioSink` only when `OnReset()` armed `needs_sink_reset_`.
- **`HostAudioBackend` (`src/host/audio/audio_config.{hpp,cpp}`, `host_audio_backend.{hpp,cpp}`, `coreaudio_backend.{hpp,cpp}`, `wav_audio_backend.{hpp,cpp}`):**
  - `--audio <none|auto|coreaudio|null|wav:<path>>` with zero extra `vcpkg` dependencies: `coreaudio_backend.{hpp,cpp}` links macOS `AudioToolbox.framework` (`AudioQueueNewOutput`, 8 buffers, auto-reallocating on larger periods, automatic fallback to paced `null` on headless macOS) behind pImpl (`AudioToolbox/*` forbidden in `.hpp`). `CoreAudioOutput::SetWakeCallback()` swaps a `std::shared_ptr<const WakeCallback>` under `ca_mu_` (allocating/freeing targets strictly outside lock) so the RT callback only bumps a refcount.
  - `null` and `wav:<path>` (`wav_audio_backend.{hpp,cpp}`, 44-byte RIFF/WAVE PCM or IEEE float header, rewritten cleanly on format change) pace completions via monotonic nanosecond deadlines on `IoEventLoop`. Exposes `HasActiveStream()` for headless WFI continuity.
  - Lock order: `VirtioTransport::mu_ → HostAudioBackend::post_mu_ → IoEventLoop::task_mu_`; CoreAudio RT thread `ca_mu_ → post_mu_ → task_mu_` (never touches `VirtioTransport::mu_`).
