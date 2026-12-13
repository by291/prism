# VirtIO-GPU 2D, VirtIO-Input & Built-In VNC Display Design

**Date:** 2026-12-13
**Status:** Implemented
**Scope:** VirtIO-GPU 2D (`DeviceID = 16`), VirtIO-Input keyboard + tablet (`DeviceID = 18`), abstract `DisplaySink` contract, and a zero-external-dependency RFB 3.8 (VNC) server (`src/display/`) running on `IoEventLoop`.

---

## 1. Intent & Why

With PCIe ECAM and VirtIO-PCI Modern 1.2 in place, `prism-rv` can now attach rich modern peripherals cleanly over Bus 0. Adding `VirtIO-GPU 2D`, `VirtIO-Input` (keyboard + absolute tablet), and an embedded VNC server enables full graphical Linux workloads (`fbcon`, `/dev/fb0`, `/dev/dri/card0`, DOOM, lightweight X11/Wayland) while staying 100% headless-friendly, cross-platform (macOS + Linux CI), and free of heavy GUI toolkit dependencies.

Upstream Alpine `linux-lts` (already cached in `tmp/linux/apks/linux-lts-6.12.120-r0.apk`) ships with `CONFIG_DRM=y`, `CONFIG_DRM_FBDEV_EMULATION=y`, `CONFIG_FB=y`, `CONFIG_FRAMEBUFFER_CONSOLE=y`, and `CONFIG_VT=y` built into `Image`, plus `virtio_dma_buf.ko`, `virtio-gpu.ko`, `virtio_input.ko`, and `evdev.ko` ready as modules.

---

## 2. Goals, Non-Goals & Anti-Goals

### Goals
- Add a clean Layer 2 display/input contract (`src/devices/display_backend.hpp`) decoupling VirtIO device models from concrete display frontends (matching `src/devices/net_backend.hpp`).
- Implement `VirtioGpuBackend` (`src/devices/virtio_gpu.{hpp,cpp}`): VirtIO 1.2 §5.7 2D GPU (`DeviceID = 16`, PCI `0x1050`, class `0x038000`) with full 2D resource management, scatter-gather backing DMA, format conversion, dirty-rectangle flush to `DisplaySink`, and cursor queue acknowledgment.
- Implement `VirtioInputBackend` (`src/devices/virtio_input.{hpp,cpp}`): VirtIO 1.2 §5.8 input device (`DeviceID = 18`, PCI `0x1052`, class `0x098000`) supporting both a **Keyboard** instance (`EV_KEY` + `EV_SYN` + `EV_REP`) and an **Absolute Tablet** instance (`EV_ABS` `0..32767` + `BTN_LEFT/MIDDLE/RIGHT` + `REL_WHEEL` + `EV_SYN`).
- Add a new Layer 3 module `src/display/` (`prism_display -> {core, devices, io}`, symmetric with `src/net/`) containing:
  - `vnc_config.{hpp,cpp}`: parses `--vnc <port|host:port>` (including ephemeral port `:0` for tests) and `--display <WxH>` (default `1024x768`).
  - `vnc_keymap.{hpp,cpp}`: X11 keysym (`uint32_t`) → Linux `evdev` `KEY_*` translation.
  - `vnc_server.{hpp,cpp}`: pure C++20 RFC 6143 (RFB 3.8) TCP server driven 100% by `IoEventLoop` (`libuv`), supporting `Raw` dirty-rectangle updates, arbitrary client `SetPixelFormat`, `DesktopSize` (`-223`) pseudo-encoding, `KeyEvent`, and `PointerEvent`, with **zero new third-party dependencies**.
- Wire `--vnc` and `--display` through `MachineConfig`, `VirtBoard`, `Machine`, `main.cpp`, and `scripts/linux.py run --vnc`.
- Bundle `virtio_dma_buf.ko`, `virtio-gpu.ko`, `virtio_input.ko`, and `evdev.ko` into `initramfs.cpio.gz` and verify end-to-end Linux graphical boot, `/dev/fb0` pixel rendering readback over real RFB 3.8 TCP client, and VNC keyboard/pointer event injection into guest `/dev/input/event*`!

### Non-Goals
- **3D / Virgl / Venus / Vulkan acceleration (`VIRTIO_GPU_F_VIRGL`)** and **Blob resources / Host-visible SHM BARs**: 2D software framebuffer only.
- **EDID (`VIRTIO_GPU_F_EDID`) & Multi-head (`num_scanouts > 1`)**: Single scanout (`scanout 0`) advertised via `GET_DISPLAY_INFO`.
- **VNC authentication / TLS / Tight / Hextile encodings**: `SecurityType::None (1)` bound to `127.0.0.1` by default + `Raw` dirty rectangles + `DesktopSize (-223)`.
- **Native SDL2 / Cocoa window**: Deferred; the `DisplaySink` abstraction allows adding one later without touching `VirtioGpuBackend` or `VirtioInputBackend`.

### Anti-Goals (Failure Conditions)
- **No new third-party `vcpkg` dependencies** (no `libvncserver`, no `sdl2`).
- **Zero overhead when `--vnc` is disabled:** No GPU/input VirtIO devices, no framebuffer allocations, and no listening sockets are created unless `--vnc` is specified.
- **No host OOM from malicious guest GPU commands:** Resource count, dimensions, total allocated framebuffer bytes, and backing scatter-gather entry counts MUST all enforce hard overflow-safe caps.
- **No blocking socket I/O on CPU hart threads or `IoEventLoop`:** `PresentFrame()` never performs syscalls under `VirtioTransport::mu_`; all socket I/O runs non-blocking on `IoEventLoop` with bounded TX buffering and dirty-rect coalescing.
- **No warm-reboot viewer disconnect or teardown races:** `reboot -f` clears guest GPU resources and resets the display cleanly without dropping the bound VNC listener or crashing active viewers; `~Machine()` detaches `VncServer` from `IoEventLoop` before stopping `io_loop_` and destroying `board_`.

---

## 3. Architectural Constraints

1. **Strict 6-Layer Include DAG (`scripts/check_include_dag.py`):**
   - Add Layer 3 `"display": {"core", "devices", "io"}` (parallel to `"net": {"core", "devices", "io"}`).
   - Add `"display"` to `"machine"` (Layer 4) and `"."` (`src/main.cpp`, Layer 5).
   - Zero third-party headers leaked in `.hpp` files.
2. **Transport Agnosticism:**
   - `VirtioGpuBackend` and `VirtioInputBackend` implement `VirtioDeviceBackend` and attach via `VirtBoard::AttachVirtioBackend()` — working automatically over both default `VirtioPciDevice` and `VirtioMmioDevice`.
   - Update `ClassCodeForVirtioDevice` in `src/devices/virtio_pci.cpp` for DeviceID `16` (`0x038000`) and DeviceID `18` (`0x098000`).
3. **Destruction & Teardown Ordering (`Machine`):**
   - `vnc_server_` sits alongside `user_net_` in `Machine` (declared *after* `io_loop_`, *before* `board_`):
     - `~Machine()` calls `vnc_server_->DetachFromEventLoop()` alongside `user_net_->DetachFromEventLoop()` BEFORE `io_loop_->Stop()`.
     - Reverse destruction destroys `board_` (detaching GPU/input devices) BEFORE `vnc_server_`, and `vnc_server_` BEFORE `io_loop_`.
4. **Lock Hierarchy (Verified Acyclic for TSan):**
   - `VirtioTransport::mu_` → `VncServer::fb_mu_` → `IoEventLoop::task_mu_` (via non-blocking `Post()`).
   - Inbound VNC `KeyEvent`/`PointerEvent` run on the `IoEventLoop` thread (holding NO `VncServer::fb_mu_`) and invoke `VirtioTransport::WithLockedAccess` (`VirtioTransport::mu_` → `PciHostBridge::irq_mu_` → `Plic::mu_`).
   - `VncServer::fb_mu_` is NEVER held while calling keyboard/pointer callbacks or socket syscalls.

---

## 4. Detailed Design

### 4.1 Module Layering & Build Targets

```
Layer 2: devices   (prism_devices -> core, fs, mmu, pci)
           ├── display_backend.hpp         (NEW: DisplayRect, InputEvent, DisplaySink interface)
           ├── virtio_gpu.{hpp,cpp}        (NEW: VirtIO 1.2 §5.7 2D GPU backend)
           ├── virtio_input.{hpp,cpp}      (NEW: VirtIO 1.2 §5.8 Keyboard & Tablet backend)
           └── virtio_pci.cpp              (UPDATED: class codes for DeviceID 16 & 18)
Layer 3: display   (NEW: prism_display -> core, devices, io)
           ├── vnc_config.{hpp,cpp}        (--vnc & --display option parsing/validation)
           ├── vnc_keymap.{hpp,cpp}        (X11 keysym -> Linux evdev KEY_* table)
           └── vnc_server.{hpp,cpp}        (RFC 6143 RFB 3.8 server on IoEventLoop)
Layer 4: machine   (prism_machine -> ..., display)
           ├── virt_board.{hpp,cpp}        (mounts GPU + Keyboard + Tablet when display_sink != nullptr)
           └── machine.{hpp,cpp}           (owns VncServer, wires keyboard/pointer callbacks & warm reboot)
Layer 5: main.cpp  (--vnc <port|host:port>, --display <WxH>)
```

---

### 4.2 Layer 2 Display/Input Contract (`src/devices/display_backend.hpp`)

```cpp
struct DisplayRect {
  uint32_t x = 0U;
  uint32_t y = 0U;
  uint32_t width = 0U;
  uint32_t height = 0U;
};

// Matches VirtIO 1.2 §5.8.6 `struct virtio_input_event` and Linux `input_event`.
struct InputEvent {
  uint16_t type = 0U;
  uint16_t code = 0U;
  uint32_t value = 0U;
};

class DisplaySink {
 public:
  using InputEventCallback = std::function<void(std::span<const InputEvent> events)>;

  virtual ~DisplaySink() = default;

  // Preferred initial scanout resolution advertised by `VIRTIO_GPU_CMD_GET_DISPLAY_INFO`.
  virtual uint32_t PreferredWidth() const noexcept = 0;
  virtual uint32_t PreferredHeight() const noexcept = 0;

  // Commits a 32-bpp little-endian `B8G8R8X8` (`[B, G, R, X]` bytes per pixel)
  // scanout frame and dirty rectangle. Non-blocking; safe under `VirtioTransport::mu_`.
  virtual void PresentFrame(uint32_t fb_width, uint32_t fb_height, uint32_t stride_bytes,
                            std::span<const uint8_t> bgrx_pixels, const DisplayRect& dirty) = 0;

  // Clears the display to black (e.g. guest `SET_SCANOUT(resource_id = 0)` or reset).
  virtual void BlankDisplay() = 0;

  // Binds callbacks invoked on the host I/O thread when keyboard or pointer input arrives.
  virtual void SetKeyboardCallback(InputEventCallback cb) = 0;
  virtual void SetPointerCallback(InputEventCallback cb) = 0;

  // Resets guest-visible framebuffer to black during warm reboot while keeping
  // the host listener and active viewer intact. Called only while `IoEventLoop` is stopped.
  virtual void Reset() = 0;
};
```

Using canonical little-endian **`B8G8R8X8`** (`[B, G, R, X]` in memory — matching Linux DRM `DRM_FORMAT_XRGB8888`, `VIRTIO_GPU_FORMAT_B8G8R8X8_UNORM`, and standard 32-bpp VNC little-endian BGRX pixel format!) means the hot path from Linux DRM framebuffer → `VirtioGpuBackend` → `VncServer` → macOS Screen Sharing / TigerVNC requires **zero per-pixel byte swapping**!

---

### 4.3 `VirtioGpuBackend` (`src/devices/virtio_gpu.{hpp,cpp}`)

- **VirtIO Identity:** `DeviceID = 16`, `DeviceFeatures() = 0` (transport adds `VERSION_1 | INDIRECT_DESC`).
- **Config Space (`16 bytes`, VirtIO 1.2 §5.7.4):**
  - `+0x00` (u32 RO): `events_read` (`0`, or `VIRTIO_GPU_EVENT_DISPLAY = 1` if resize event pending)
  - `+0x04` (u32 WO): `events_clear` (clears matching bits in `events_read`)
  - `+0x08` (u32 RO): `num_scanouts = 1`
  - `+0x0C` (u32 RO): `num_capsets = 0`
- **Virtqueues:**
  - Queue `0` (`controlq`, `max_size = 64`): synchronous command processing.
  - Queue `1` (`cursorq`, `max_size = 16`): pops cursor commands (`UPDATE_CURSOR` `0x0300`, `MOVE_CURSOR` `0x0301`) and replies with `RESP_OK_NODATA` (preserving `fence_id` if fenced).
- **Defensive Resource Limits:**
  - `kMaxResources = 256U`
  - `kMaxWidth = 4096U`, `kMaxHeight = 4096U`
  - `kMaxTotalResourceBytes = 128U * 1024U * 1024U` (128 MiB across all live 2D resources)
  - `kMaxBackingEntries = 16384U` (enough for a 64 MiB fragmented 4 KiB-paged framebuffer)
  - `kMaxCtrlRequestBytes = 512U * 1024U` (bounds `GatherReadable` for large `ATTACH_BACKING` tables)
- **Supported 2D Control Commands (VirtIO 1.2 §5.7.6.7):**
  - `GET_DISPLAY_INFO (0x0100)` → `RESP_OK_DISPLAY_INFO (0x1101)` (408 bytes: 24 B header + 16× 24 B `pmodes`, with `pmodes[0] = { {0, 0, display_w, display_h}, enabled=1, flags=0 }`).
  - `RESOURCE_CREATE_2D (0x0101)` → validates `resource_id != 0`, unique ID, supported format (`B8G8R8A8=1`, `B8G8R8X8=2`, `A8R8G8B8=3`, `X8R8G8B8=4`, `R8G8B8A8=67`, `X8B8G8R8=68`, `A8B8G8R8=121`, `R8G8B8X8=134`), `1 <= w <= 4096`, `1 <= h <= 4096`, total memory cap → allocates `w * h * 4` zeroed BGRX buffer → `RESP_OK_NODATA (0x1100)`.
  - `RESOURCE_UNREF (0x0102)` → frees resource (clearing `scanout_resource_id_` if referenced and blanking display) → `RESP_OK_NODATA`.
  - `SET_SCANOUT (0x0103)` → validates `scanout_id == 0`; `resource_id == 0` disables scanout and calls `sink_->BlankDisplay()`; otherwise validates resource exists and `rect` fits within resource bounds, binds `scanout_resource_id_` + `scanout_rect_` → `RESP_OK_NODATA`.
  - `RESOURCE_ATTACH_BACKING (0x0106)` → parses `nr_entries` (`<= kMaxBackingEntries`) of `{uint64_t addr, uint32_t length, uint32_t padding}` from the remaining readable payload and replaces the resource's backing scatter-gather vector → `RESP_OK_NODATA`.
  - `RESOURCE_DETACH_BACKING (0x0107)` → clears the resource's backing vector → `RESP_OK_NODATA`.
  - `TRANSFER_TO_HOST_2D (0x0105)` → validates resource exists, has backing entries, and `rect (x, y, w, h)` lies inside `[0, res.w) x [0, res.h)` using overflow-safe arithmetic; copies `h` rows of `w * 4` bytes from the backing scatter-gather list starting at byte offset `cmd.offset` with row stride `res.w * 4` into the host resource's canonical `B8G8R8X8` buffer (converting pixel channels inline if the resource format is not already `B8G8R8A8`/`B8G8R8X8`) → `RESP_OK_NODATA`.
  - `RESOURCE_FLUSH (0x0104)` → validates resource exists and `rect` fits; if `resource_id == scanout_resource_id_`, intersects `rect` with `scanout_rect_` and invokes `sink_->PresentFrame(...)` → `RESP_OK_NODATA`.
  - Unknown/unsupported commands or invalid parameters return the appropriate VirtIO-GPU error code (`RESP_ERR_UNSPEC`, `RESP_ERR_OUT_OF_MEMORY`, `RESP_ERR_INVALID_SCANOUT_ID`, `RESP_ERR_INVALID_RESOURCE_ID`, `RESP_ERR_INVALID_PARAMETER`).
  - **Fence preservation:** Every response copies `req_hdr.flags & VIRTIO_GPU_FLAG_FENCE` and `req_hdr.fence_id` into `resp_hdr` per VirtIO 1.2 §5.7.6.7!
- **`OnReset()`:** Clears all resources, `scanout_resource_id_ = 0`, `events_read_ = 0`, and calls `sink_->BlankDisplay()`.

---

### 4.4 `VirtioInputBackend` (`src/devices/virtio_input.{hpp,cpp}`)

- **VirtIO Identity:** `DeviceID = 18`, `DeviceFeatures() = 0`.
- **Two Modes (`enum class VirtioInputKind : uint8_t { KEYBOARD, TABLET };`):**
  - `KEYBOARD`:
    - `ID_NAME`: `"prism-rv VirtIO Keyboard"`, `ID_SERIAL`: `"prism-kbd-0"`
    - `ID_DEVIDS`: `{bustype=0x06 (BUS_VIRTUAL), vendor=0x0627, product=0x0001, version=1}`
    - `EV_BITS` (`subsel=0` `EV_SYN`: bits `0`; `subsel=1` `EV_KEY`: standard Linux keycodes `KEY_ESC (1) .. KEY_COMPOSE (127)` plus media/edit keys; `subsel=20` `EV_REP`: `REP_DELAY`/`REP_PERIOD`).
  - `TABLET`:
    - `ID_NAME`: `"prism-rv VirtIO Tablet"`, `ID_SERIAL`: `"prism-tablet-0"`
    - `ID_DEVIDS`: `{bustype=0x06, vendor=0x0627, product=0x0002, version=1}`
    - `EV_BITS` (`subsel=0` `EV_SYN`: bit 0; `subsel=1` `EV_KEY`: `BTN_LEFT (0x110)`, `BTN_RIGHT (0x111)`, `BTN_MIDDLE (0x112)`; `subsel=2` `EV_REL`: `REL_WHEEL (8)`, `REL_HWHEEL (6)`; `subsel=3` `EV_ABS`: `ABS_X (0)`, `ABS_Y (1)`).
    - `ABS_INFO` (`subsel=0` `ABS_X`, `subsel=1` `ABS_Y`): `{min=0, max=32767, fuzz=0, flat=0, res=0}` (`20 bytes`).
- **Config Space (`136 bytes`, VirtIO 1.2 §5.8.2):**
  - `WriteConfig`: writes to `0x00` (`select_`) and `0x01` (`subsel_`) immediately recompute `size_` and `payload_[128]`.
  - `ReadConfig`: serves 1/2/4/8-byte reads from `{select_, subsel_, size_, reserved[5], payload_[128]}`.
- **Virtqueues:**
  - Queue `0` (`eventq`, `max_size = 64`): `PushEvents(span<const InputEvent>, VirtioTransportAccess&)` appends into bounded `pending_events_` (cap `kMaxPendingEvents = 512`, dropping oldest on overflow) and drains into posted writable descriptors (each 8 bytes `{le16 type, le16 code, le32 value}`), raising used IRQ once per batch. `OnQueueNotify(0)` also drains any queued events.
  - Queue `1` (`statusq`, `max_size = 16`): pops and immediately returns used descriptors (`0` bytes written).
- **`OnReset()`:** Clears `select_`, `subsel_`, `pending_events_`.

---

### 4.5 Layer 3 Zero-Dependency VNC Server (`src/display/`)

#### Configuration (`src/display/vnc_config.{hpp,cpp}`)
- `struct VncConfig`:
  - `std::string bind_host = "127.0.0.1";`
  - `uint16_t port = 0U;` (`0` permitted when explicitly requested as `:0` or `127.0.0.1:0` for ephemeral test binding)
  - `uint32_t width = 1024U;`
  - `uint32_t height = 768U;`
- `ParseVncOption(std::string_view spec)` accepts:
  - `"5900"` or `":0"` / `":5900"` (note: explicit port `5900` binds `127.0.0.1:5900`; `<host>:<port>` binds `<host>:<port>`; `":0"` binds `127.0.0.1:0` ephemeral port — matching `--gdb` syntax in `prism-rv`!).
- `ParseDisplayResolution(std::string_view spec, uint32_t& out_w, uint32_t& out_h)` parses `"<W>x<H>"` validated within `320..3840` × `200..2160` (even dimensions).

#### X11 Keysym Mapping (`src/display/vnc_keymap.{hpp,cpp}`)
- `uint16_t KeysymToLinuxKeycode(uint32_t keysym) noexcept`: maps X11 keysyms (`0x0020..0x007E` ASCII lowercase/uppercase/punctuation, `0xFF08..0xFFFF` Backspace/Tab/Return/Escape/Home/Left/Up/Right/Down/PageUp/PageDown/End/Insert/Delete/F1..F12/Shift/Control/Alt/Super/CapsLock/Numpad) to standard Linux `KEY_*` constants (returns `0` for unmapped keysyms).

#### `VncServer` (`src/display/vnc_server.{hpp,cpp}`)
- **Lifecycle (identical to `UserNetBackend`):**
  - `static Result<std::unique_ptr<VncServer>> Create(const VncConfig& cfg);` — creates and binds non-blocking TCP listening socket immediately (`SO_REUSEADDR`, `O_NONBLOCK`), exposing `uint16_t BoundPort() const noexcept`.
  - `void AttachToEventLoop(IoEventLoop& loop);` — registers listening fd (`PollEvents::kRead`) on `IoEventLoop`.
  - `void DetachFromEventLoop();` — invalidates shared `attach_active_` token, runs synchronous `RunOnLoopSync` removing listener & active client fd watches cleanly before returning.
  - `void Reset() override;` — zeroes framebuffer to black and marks entire frame dirty (preserving bound listening socket and any connected VNC viewer across warm reboot!).
- **Framebuffer & Dirty-Rect Coalescing (`fb_mu_`):**
  - Maintains `fb_width_`, `fb_height_`, `std::vector<uint8_t> fb_bgrx_` (canonical `B8G8R8X8`), `bool dirty_`, `DisplayRect dirty_rect_`, and `bool size_changed_`.
  - `PresentFrame(...)` locks `fb_mu_`, resizes `fb_bgrx_` if dimensions changed (setting `size_changed_ = true`), copies the dirty rows, unions `dirty_rect_`, unlocks `fb_mu_`, and posts a token-guarded `FlushPendingUpdate()` task onto `IoEventLoop` (only if a client is waiting for an update and no flush is already queued — avoiding `Post()` storms!).
  - `BlankDisplay()` zeroes `fb_bgrx_`, marks full rect dirty, and triggers flush.
- **RFB 3.8 State Machine (runs strictly on `IoEventLoop` thread):**
  1. On `accept()`: closes any previous client cleanly, sets `O_NONBLOCK` + `TCP_NODELAY`, registers fd watch on `IoEventLoop`, sends `"RFB 003.008\n"`.
  2. `WAIT_VERSION` (12 B) → validates `"RFB 003."` → sends `[1, 1]` (1 security type: `None = 1`).
  3. `WAIT_SEC_TYPE` (1 B) → expects `1` → sends `0x00000000` (`SecurityResult OK`).
  4. `WAIT_CLIENT_INIT` (1 B) → sends `ServerInit` (width, height, native 32-bpp little-endian BGRX pixel format `{bpp=32, depth=24, big_endian=0, true_color=1, rmax=255, gmax=255, bmax=255, rshift=16, gshift=8, bshift=0}`, name `"prism-rv"`).
  5. `RUNNING` loop:
     - `0` `SetPixelFormat` (20 B): stores client pixel format.
     - `2` `SetEncodings` (4 + 4×N B): records whether client supports `DesktopSize (-223)`.
     - `3` `FramebufferUpdateRequest` (10 B): if `incremental == 0`, forces full-frame dirty; sets `update_requested_ = true` and immediately calls `TrySendFramebufferUpdate()`.
     - `4` `KeyEvent` (8 B): translates X11 keysym → Linux `KEY_*`; invokes `kbd_cb_` with `{EV_KEY, keycode, down}` + `{EV_SYN, 0, 0}`.
     - `5` `PointerEvent` (6 B): converts `(x, y)` to `[0, 32767]` (`ABS_X`, `ABS_Y`), computes button press/release edges (`BTN_LEFT`/`BTN_MIDDLE`/`BTN_RIGHT`) and scroll wheel pulses (bit 3 → `REL_WHEEL +1`, bit 4 → `REL_WHEEL -1`), invokes `ptr_cb_` ending with `{EV_SYN, 0, 0}`.
     - `6` `ClientCutText` (8 + len B): skips payload cleanly (capped at 1 MiB to prevent DoS).
  - **Asynchronous TX Queue:** Outgoing bytes append to `tx_buf_` (capped at `32 MiB`; disconnects slow/stalled client cleanly on overflow). Flushes immediately with non-blocking `::send(..., MSG_NOSIGNAL)` (or `SO_NOSIGPIPE` on macOS + existing `SIGPIPE` ignore), arming `PollEvents::kWrite` on `IoEventLoop` whenever partial writes remain.

---

### 4.6 Integration: `VirtBoard`, `Machine`, CLI & Linux Initramfs

1. **CLI (`src/main.cpp`) & `MachineConfig`:**
   - `--vnc <port|host:port>`: enables VirtIO-GPU 2D + VirtIO-Input (Keyboard + Tablet) backed by `VncServer` (disabled when omitted).
   - `--display <WxH>`: sets initial VirtIO-GPU scanout resolution (default `1024x768`, validated `320x200..3840x2160`).
   - `Machine::VncBoundPort() const noexcept` exposes the bound TCP port (supporting `:0` in unit & system tests).
2. **`VirtBoard` (`src/machine/virt_board.{hpp,cpp}`):**
   - `VirtBoardConfig::display_sink = nullptr;`
   - When `display_sink != nullptr`, mounts three VirtIO backends uniformly via `AttachVirtioBackend(...)`:
     - `VirtioGpuBackend(display_sink)`
     - `VirtioInputBackend(VirtioInputKind::KEYBOARD)`
     - `VirtioInputBackend(VirtioInputKind::TABLET)`
   - Exposes `VirtioKeyboardDev()`/`VirtioKeyboard()` and `VirtioTabletDev()`/`VirtioTablet()` returning `VirtioTransport*` / `VirtioInputBackend*`.
3. **`Machine` (`src/machine/machine.{hpp,cpp}`):**
   - Creates `vnc_server_` when `cfg.platform.vnc_listen` is non-empty, passes `vnc_server_.get()` to `VirtBoardConfig::display_sink`.
   - Wires `vnc_server_->SetKeyboardCallback(...)` and `SetPointerCallback(...)` to push events under `WithLockedAccess(...)`.
   - Attaches/detaches `vnc_server_` on `IoEventLoop` in `attach_io_and_start()` / `detach_io_and_stop()` / `~Machine()`, and calls `vnc_server_->Reset()` in `PerformWarmReboot()`.
4. **Linux Initramfs & Helper (`scripts/linux_tools/`):**
   - `fetch.py`: add `"virtio_dma_buf"`, `"virtio-gpu"`, `"virtio_input"`, `"evdev"` to `VIRTIO_MODULES`.
   - `init`: `insmod` `virtio_dma_buf.ko`, `virtio-gpu.ko`, `evdev.ko`, `virtio_input.ko` (`2>/dev/null || true`).
   - `scripts/linux_tools/run.py` + `env.py`: add optional `--vnc` (default `5900` when flag passed without value, like `--gdb`) and `--display` passthrough!

---

### 4.7 Verification & Test Matrix

1. **Unit tests (`tests/unit/test_display.cpp` in a new `prism_display_tests` or inside `prism_devices_fs_net_tests` linked against `prism_display`):**
   - `VirtioGpuTest`:
     - `GET_DISPLAY_INFO`, `RESOURCE_CREATE_2D`, `ATTACH_BACKING` (multi-page scatter-gather), `TRANSFER_TO_HOST_2D` (sub-rect & format conversions `B8G8R8X8`, `R8G8B8A8`, `X8R8G8B8`), `SET_SCANOUT`, `RESOURCE_FLUSH` dirty-rect delivery, `fence_id` echo, `CURSOR` queue ack, `UNREF`/`OnReset` blanking.
     - Defensive caps: oversized dimensions, >256 resources, total memory cap overflow, invalid `scanout_id`/`resource_id`, out-of-bounds rect/offset.
   - `VirtioInputTest`:
     - Config space `select`/`subsel` queries (`ID_NAME`, `ID_SERIAL`, `ID_DEVIDS`, `EV_BITS`, `ABS_INFO` `0..32767`) for both `KEYBOARD` and `TABLET`.
     - `PushEvents` batch delivery into `eventq` (including overflow drop cap `512` and `statusq` completion).
   - `VncServerTest`:
     - Ephemeral port `:0` listen + RFB 3.8 handshake + `ServerInit` + `SetPixelFormat` (both native BGRX and non-native RGB565/big-endian) + `FramebufferUpdateRequest` (full & incremental dirty-rect pixel verification) + `DesktopSize` resize + `KeyEvent` → Linux `KEY_*` callback + `PointerEvent` (scaled `ABS_X`/`ABS_Y`, button press/release, scroll wheel) + warm `Reset()` keeping listener intact.
2. **End-to-End Linux System Test (`tests/system/test_linux_boot.py`):**
   - Boot upstream OpenSBI + Alpine Linux 6.12 with `--vnc 127.0.0.1:0 --display 640x480` (or ephemeral port parsed from stderr / fixed free port via `_pick_free_tcp_port()`):
     - Confirm `/dev/fb0`, `/dev/dri/card0`, and `/dev/input/event*` exist in guest Linux!
     - Write a known color pattern into `/dev/fb0` (e.g., solid red/green/blue stripes via `dd`/`printf` or BusyBox script).
     - Connect a pure-Python RFB 3.8 test client to the VNC port, perform handshake + `FramebufferUpdateRequest`, and assert the received RGB pixels match the pattern written into guest `/dev/fb0`!
     - Send VNC `KeyEvent` & `PointerEvent` packets and verify guest `/dev/input/event*` receives the exact `EV_KEY` / `EV_ABS` events!
     - Trigger `reboot -f` warm reboot and verify clean recovery + `poweroff -f` clean exit!
3. **CI Gates:** `scripts/check_include_dag.py --verbose`, `clang-format --dry-run --Werror`, `build` (Release), `build-asan` (ASan+UBSan), `build-tsan` (TSan).

---

## 5. Left to the Builder

- Exact internal helper organization inside `vnc_server.cpp` and `vnc_keymap.cpp`.
- Exact stderr startup log line for VNC listening address (mirroring `"GDB stub listening on {}:{}""`).
- Whether `VncServer` prints connection/disconnection info via `spdlog` or stays quiet in unit tests.
- Updating `docs/architecture.md`, `docs/devices-and-networking.md`, and `docs/qemu-gaps.md` once implementation lands.
