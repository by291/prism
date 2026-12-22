# VirtIO-fs: Multi-Queue, DAX Shared Memory Window & Sandboxed FUSE v7.31 Server

`prism` provides native host-to-guest directory sharing compatible with upstream Linux `virtiofs` (`CONFIG_VIRTIO_FS=m`) across `riscv64`, `aarch64`, and `x86_64` (`q35`) guests via an embedded, zero-external-dependency C++20 FUSE v7.31 server (`src/host/fs/`) paired with `VirtioFsBackend` (`src/hw/virtio/virtio_fs.{hpp,cpp}`). No host `libfuse`, `macFUSE`, or external `virtiofsd` daemon is required.

---

## 1. CLI Configuration, Multi-Queue & VirtIO-fs Device Binding

- **CLI syntax (`src/host/fs/share_config.{hpp,cpp}`):**
  - Repeatable `--share <host_dir>[:<tag>][:ro|:rw]` supporting up to **`kMaxVirtioFsSharesPci = 16`** concurrent shares on PCI (default) or **`kMaxVirtioFsShares = 4`** shares on VirtIO-MMIO (Slots `4..7`).
  - Mount tags are unique UTF-8 strings (`1..36` bytes, no NUL, `/`, or whitespace; defaults to the basename of `host_dir`). Access mode defaults to `:rw`; `:ro` enforces strict `-EROFS` at the FUSE server boundary.
  - `--virtio-fs-queues <N>`: Configures `num_request_queues` (`1..16`; `0` = auto `clamp(num_cpus, 1, 4)`).
  - `--virtio-fs-dax-mb <M>`: Configures the per-share PCI BAR4+5 DAX shared memory window size (`0` disables DAX; default `64 MiB` on JIT/IR PCI, power-of-2 in `2..1024 MiB`, combined `shares * dax_bytes <= pcie_mmio64_size / 2`; automatically `0` under `--exec hvf|kvm` where guests use DMA VirtIO-fs).
- **`VirtioFsBackend` (`src/hw/virtio/virtio_fs.{hpp,cpp}`):**
  - VirtIO 1.2 §5.11 filesystem device (`DeviceID = 26`, PCI `0x1AF4:0x105A`, class `0x018000`, 40-byte config space: 36-byte zero-padded `tag` + LE `u32 num_request_queues`).
  - Split virtqueues: `kQueueHiprio = 0` (`max_size = 128`, `FORGET`/`BATCH_FORGET`/`INTERRUPT`) + `1..num_request_queues` request queues (`max_size = 256`), offloaded asynchronously through `AsyncIoPool` + `VirtioAsyncDispatcher` (falling back to synchronous execution when unattached in unit tests).
  - Enforces `kMaxRequestBytes = 256 KiB + 4 KiB` and `kMaxResponseBytes = 256 KiB + 4 KiB` via `VirtqChain::Partition`.
  - Exposes `SharedMemoryRegion()` (`id = 0`) backed by `FuseServer::Dax()` when DAX is enabled, plus lock-free `ReadShm`/`PeekShm`/`WriteShm`/`ZeroShmBlock` callbacks (never acquiring `VirtioTransport::mu_`).
  - On guest `Status = 0` reset, `OnReset()` sets `needs_server_reset_ = true` and defers `FuseServer::Reset()` (and `DaxWindow::Reset()`) to `DrainAsync()` once `in_flight_ == 0`.

---

## 2. DAX Shared Memory Window (`src/host/fs/dax_window.{hpp,cpp}`)

When mounted over VirtIO-PCI (`--virtio-fs-dax-mb > 0`), `VirtioPciDevice` automatically exposes a 64-bit prefetchable **BAR4+5** (`VIRTIO_PCI_CAP_SHARED_MEMORY_CFG`, `cap_type = 8`, `bar = 4`, `id = 0`) so Linux `mount -t virtiofs -o dax=always <tag> /mnt` maps host files directly into the guest physical address space:

- **Alignment & Negotiation:** `kMinWindowSize = 2 MiB`; queries `sysconf(_SC_PAGESIZE)` (`map_alignment_shift_ = 14` on 16 KiB macOS ARM64, `12` on 4 KiB hosts) and negotiates `FUSE_MAP_ALIGNMENT` (`1 << 26`) in `FUSE_INIT`.
- **Sorted Disjoint Mappings & `SIGBUS`-Free Tail Fallback:**
  - `mappings_` is a sorted vector of disjoint window slices guarded by leaf `std::shared_mutex mu_` (shared lock for guest reads/writes, exclusive lock for `SETUPMAPPING`/`REMOVEMAPPING`/`OnInodeTruncate`). All `::mmap`, `::munmap`, `::msync`, and fd drops execute strictly **outside** `mu_`.
  - In-EOF bytes (`rel + size <= mmap_end`) hit host `mmap(MAP_SHARED)` wrapped in `std::shared_ptr<MappedRegion>` (zero-syscall split on partial `REMOVEMAPPING`) accessed via relaxed C++20 `std::atomic_ref`.
  - Past-EOF or post-truncate tail bytes transparently fall back to `::pread`/`::pwrite` on the pinned file descriptor, making `DaxWindow` structurally **`SIGBUS`-free**.
- **Coherence & Safety Hooks:**
  - `OnInodeTruncate()` clamps `mmap_end` strictly **before** host `::ftruncate` executes.
  - `SyncInode()` invokes `::msync(MS_SYNC)` strictly **before** `::fsync` / `::fdatasync`.
  - `cbo.zero` / `clear_page` support: opt-in `Device::ZeroBlock` → `AddressSpace::ZeroMmioBlock` → `PciDevice::BarZeroBlock` → `DaxWindow::ZeroBlock` zeros BAR4 DAX pages cleanly while keeping CMO §2.3 access faults on register MMIO (BAR0/BAR2).
  - `PROT_EXEC` safety: `ResolveTbFrontend` falls back to non-cached single-instruction IR fetch when `DramHostPtr == nullptr` (DAX BAR4), preventing stale JIT TBs across DAX slot reclaims.
- **DAX & Allocation Opcodes in `FuseServer`:**
  - `FUSE_SETUPMAPPING (48)`: parses 40-byte `FuseSetupmappingIn`, enforces `:ro` (`-EROFS`), `O_NOFOLLOW`, `S_ISREG`, and handles Linux `fh == UINT64_MAX` by opening the regular file via `inodes_`.
  - `FUSE_REMOVEMAPPING (49)`: batch-unmaps up to `1024` slices per request.
  - `FUSE_FALLOCATE (43)`: supports basic file extension via `ftruncate`.

---

## 3. Internal Component Decomposition (`src/host/fs/`)

| Component | Files | Responsibility |
|---|---|---|
| **Protocol & ABI** | `fuse_protocol.hpp`, `fuse_abi_translate.hpp`, `fuse_limits.hpp` | FUSE v7.31 packed wire structs (`static_assert(sizeof(...))`), Linux ↔ host `errno`/`O_*`/`stat` translation, shared `FuseServerLimits` |
| **`FuseCodec`** | `fuse_codec.{hpp,cpp}` | Stateless wire parsing (`ParseInHeader`, `ReadPod`, `ExtractCString`), reply packing (`WriteErrorReply`, `WritePayloadReply`, `WriteStructReply`), 8-byte aligned `AppendDirent` / `AppendDirentplus`, `<dirent.h>` `DT_*` mapping |
| **`SandboxInodeTable`** | `sandbox_inode_table.{hpp,cpp}` | O(1) sandboxed inode and directory-entry table backed by three `ankerl::unordered_dense::map`s (`inodes_`, `host_ino_to_nodeid_`, transparent-lookup `child_to_nodeid_`) |
| **`FuseHandleTable`** | `fuse_handle_table.{hpp,cpp}` | Independently locked open file handles (`OwnedFd`), immutable directory snapshot handles, RAII `HandleSlotReservation`, and `reset_gen_` epoch tracking |
| **`DaxWindow`** | `dax_window.{hpp,cpp}` | Leaf `shared_mutex` host `mmap` window manager for `FUSE_SETUPMAPPING` / `FUSE_REMOVEMAPPING` |
| **`FuseServer`** | `fuse_server.{hpp,cpp}`, `fuse_ops_io.cpp`, `fuse_ops_meta.cpp` | FUSE v7.31 opcode dispatcher (`INIT`, `LOOKUP`, `GETATTR`, `SETATTR`, `OPEN`, `CREATE`, `READ`, `WRITE`, `FSYNC`, `FLUSH`, `RELEASE`, `OPENDIR`, `READDIR`, `READDIRPLUS`, `RELEASEDIR`, `FSYNCDIR`, `SYNCFS`, `MKDIR`, `UNLINK`, `RMDIR`, `RENAME`/`RENAME2`, `SYMLINK`, `READLINK`, `LINK`, `MKNOD`, `ACCESS`, `STATFS`, `FALLOCATE`, `SETUPMAPPING`, `REMOVEMAPPING`, `FORGET`/`BATCH_FORGET`, `DESTROY`) |

### `FUSE_INIT` Negotiated Parameters

`FuseServer` negotiates FUSE protocol `7.31` with `max_write = 128 KiB`, `max_readahead = 128 KiB`, `max_pages = 32`, `max_background = 16`, `congestion_threshold = 12`, `time_gran = 1`, and flags `FUSE_ATOMIC_O_TRUNC | FUSE_BIG_WRITES | FUSE_DO_READDIRPLUS | FUSE_READDIRPLUS_AUTO | FUSE_MAX_PAGES` (plus `FUSE_MAP_ALIGNMENT` when DAX is enabled). Unsupported opcodes (xattrs, POSIX locks) return `-ENOSYS`.

---

## 4. Concurrency Model & Strict Three-Lock Hierarchy

```text
FuseServer::inode_mu_  ──▶  FuseHandleTable::mu_  ──▶  DaxWindow::mu_
```

- **Never reversed:** `FuseHandleTable` has zero dependency on `SandboxInodeTable` or `FuseServer`, and `DaxWindow` is a pure leaf lock. All `::close(fd)`, `::mmap`/`::munmap`/`::msync`, and large snapshot frees execute strictly outside locks.
- **Lock-free data & handle fast paths (never touch `inode_mu_`):** `FUSE_READ`, `FUSE_WRITE`, `FUSE_FSYNC`, `FUSE_FSYNCDIR`, `FUSE_SYNCFS` (`::fsync(RootFd())`), `FUSE_INTERRUPT`, `FUSE_FLUSH`, `FUSE_RELEASE`, `FUSE_RELEASEDIR`, and plain `FUSE_READDIR` (`plus == false`, iterating an immutable `std::shared_ptr<const std::vector<DirSnapEntry>>`) run concurrently across `AsyncIoPool` workers without contending on metadata mutations.
- **`FUSE_READDIRPLUS`:** Fetches the immutable snapshot under `handle_table_.mu_`, unlocks it, then acquires `inode_mu_` — checking `DirentplusRecordSize` fit *before* calling `LookupOrInsertChild` so truncated entries never leak `nlookup` refcounts.
- **Lock-free concurrent `HandleOpendir`:**
  1. Pre-reserves a handle slot (`TryReserveSlot(slot, /*require_dir_snapshot_headroom=*/true)`) outside `inode_mu_`.
  2. Briefly locks `inode_mu_` to validate `FindDir(nodeid)`, capture `expected_gen = handle_table_.ResetGen()`, open an **independent kernel open file description** via `::openat(inode->dir_fd, ".", O_RDONLY | O_DIRECTORY | O_CLOEXEC)` (avoiding shared kernel directory-stream offset corruption across concurrent `OPENDIR`s), and duplicate `keep_fd = ::fcntl(inode->dir_fd, F_DUPFD_CLOEXEC, 0)`.
  3. Scans `fdopendir`/`readdir` completely unlocked (confining root `.`/`..` `ino` to `kRootNodeId = 1` and enforcing the snapshot byte cap), then commits with `CommitDirHandle(slot, expected_gen, ...)` (rejecting raced resets with `-ESTALE` and budget overflows with `-ENOMEM`).
- **Mandatory `(fh, nodeid)` ownership & RAII reservations:** Every handle lookup/release verifies `handle.nodeid == nodeid` (`-EBADF` on mismatch); `HandleSetattr` pins `std::shared_ptr<OwnedFd>` once up front; `HandleOpen`, `HandleCreate`, and `HandleOpendir` reserve against `max_open_handles` *before* host `openat`/`O_CREAT`/`O_TRUNC`, eliminating TOCTOU orphan files on `-EMFILE`.
- **O(1) `SandboxInodeTable` invariants:** Synchronizes `inodes_`, `host_ino_to_nodeid_`, and `child_to_nodeid_`; detaches stale links if the host externally replaced a path with a different `(st_dev, st_ino)`; treats self-rename and POSIX same-inode hardlink rename as no-ops; copies scalar fields before mutating `unordered_dense::map`; keeps root inode `kRootNodeId = 1` pinned across `Reset()` and `FORGET`.

---

## 5. Security Sandbox, ABI Translation & Resource Limits

- **Zero path traversal (`dir_fd` + `O_NOFOLLOW`):** Every cached directory holds an open `dir_fd` acquired via `openat(parent.dir_fd, name, O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC)`. Non-directories are anchored by `{parent_dir_fd, validated_single_component}` and accessed strictly with `O_NOFOLLOW` / `AT_SYMLINK_NOFOLLOW`. `IsValidSingleComponent()` rejects empty names, `.`, `..`, `/`, embedded `\0`, or names `> 255` B. Open-then-unlink POSIX semantics fall back to pinned `OwnedFd` handles (`FindOpenFdForNode`).
- **Atomic `RENAME_NOREPLACE`:** Uses native atomic host syscalls (`renameatx_np(..., RENAME_EXCL)` on macOS with explicit same-path/same-inode `-EEXIST` check; `syscall(SYS_renameat2, ..., 1U)` on Linux).
- **Special nodes, `chmod 0000` & `:ro`:** `HandleMknod` permits only `S_ISREG` (`-EPERM` for char/block/FIFO). `chmod` on mode-`0000` files without an open handle uses `fchmodat(..., AT_SYMLINK_NOFOLLOW)` on macOS and `O_PATH | O_NOFOLLOW | O_CLOEXEC` + `::chmod("/proc/self/fd/<fd>", mode)` on Linux. Read-only (`:ro`) shares reject all mutating opcodes, write/truncate/append `OPEN`, writable `SETUPMAPPING`, and `ACCESS(W_OK)` with `-EROFS`.
- **Linux ↔ Host ABI translation (`fuse_abi_translate.hpp`):** Translates host `errno` values (including Darwin divergences) to canonical negative Linux `errno`; maps Linux `O_*` bits to host `openat` flags while always adding `O_NOFOLLOW | O_CLOEXEC` and stripping `O_APPEND` (on macOS `pwrite` on `O_APPEND` fds ignores the offset while FUSE supplies resolved offsets), `O_NONBLOCK`, and stray `O_CREAT`/`O_EXCL`; squashes reported `uid`/`gid` to `0` while preserving `st_mode` and nanosecond timestamps.

| Guest OOM Resource Cap (`fuse_limits.hpp`) | Default | Error on Exceed | Notes |
|---|---|---|---|
| `max_open_handles` | `1,024` | `-EMFILE` | Pre-reserved via `HandleSlotReservation` |
| `max_open_dir_inodes` | `1,024` | `-EMFILE` | Caps cached non-root `dir_fd` count against `RLIMIT_NOFILE` |
| `max_live_inodes` | `65,536` | `-ENOMEM` | Pre-checked before creation syscalls |
| `max_total_dir_snapshot_bytes` | `16 MiB` | `-ENOMEM` | Aggregate across all open `OPENDIR` snapshots |
| `FuseServer::kMaxReadBytes` | `256 KiB` | Clamped | Single `READ` / `READDIR` / `READDIRPLUS` payload cap |

---

## 6. Persistent Alpine Rootfs & Desktop Workflows

- `make fetch ROOTFS=1` (or `scripts/linux.py fetch --arch <arch> --rootfs`) builds `<linux-dir>/rootfs.ext4` (256 MiB) from SHA-256 verified official `alpine-minirootfs` + indexed kernel modules (`fuse.ko`, `virtiofs.ko`, `virtio_net.ko`, etc.) with ELF64 verification and content-hash `.stamp` caching. When host `mke2fs` is absent (e.g., stock macOS), it self-bootstraps inside `prism` via `VirtIO-fs` + guest BusyBox `mkfs.ext4`. `make run ROOTFS=1` boots with `root=/dev/vda` → `switch_root` while keeping `--share` available (`mount -t virtiofs <tag> /mnt/host`).
- `make fetch DESKTOP=1` / `make run DESKTOP=1 VNC=5900,password=prism` builds and boots an isolated 512 MiB Alpine X11/JWM desktop image (`<linux-dir>/desktop.ext4`, enabling `--audio auto` by default) with Xorg DRM KMS `modesetting`, `xf86-input-evdev`, `jwm`, `xterm`, `pcmanfm`, and `alsa-utils`.
