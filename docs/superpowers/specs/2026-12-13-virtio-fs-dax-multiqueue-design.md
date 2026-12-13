# VirtIO-fs DAX Window & Multi-Queue Design Specification

**Date:** 2026-12-13  
**Status:** Builder-Checked (Pending User Approval)  
**Target:** Close the final remaining item in `docs/qemu-gaps.md` — VirtIO-fs DAX shared memory windows (`FUSE_SETUPMAPPING` / `FUSE_REMOVEMAPPING`) and multi-queue request sharding (`num_request_queues > 1`).

---

## 1. Intent & Why

`prism-rv` already ships a rootless, sandboxed FUSE v7.31 server (`FuseServer`) backed by `AsyncIoPool` over both VirtIO-PCI Modern 1.2 (default, up to 16 shares) and VirtIO-MMIO v2 (up to 4 shares). However, `VirtioFsBackend` currently exposes only a single request virtqueue (`num_request_queues = 1`) and no VirtIO Shared Memory (`DAX`) window (`FUSE_SETUPMAPPING` / `FUSE_REMOVEMAPPING` return `-ENOSYS`).

Adding both features completes QEMU `vhost-user-fs-pci` protocol parity on `virt`:
1. **Multi-queue (`num_request_queues > 1`)** lets SMP Linux guests spread concurrent FUSE requests across multiple per-CPU virtqueues (and dedicated per-queue MSI-X vectors under `--aia aplic-imsic`), feeding `FuseServer`'s lock-free `READ`/`WRITE`/`FSYNC`/`READDIR` paths on `AsyncIoPool` workers.
2. **DAX mapping windows (`FUSE_SETUPMAPPING` / `FUSE_REMOVEMAPPING`)** expose a VirtIO 1.2 §4.1.4.7 / §5.11.5 shared-memory cache BAR (`VIRTIO_PCI_CAP_SHARED_MEMORY_CFG`, `id = 0`, 64-bit prefetchable `BAR4`), enabling `mount -t virtiofs -o dax=always` on DAX-enabled Linux 6.12 kernels (including our local Debian 6.12 `tmp/linux/Image-sifive` kernel) with real host `mmap(MAP_SHARED)` backing and zero-`SIGBUS` safety.

---

## 2. Goals, Non-Goals & Anti-Goals

### Goals
- **VirtIO-fs Multi-Queue (PCI & MMIO):**
  - Advertise configurable `num_request_queues` (`1..16`) in `virtio_fs_config[36..39]` and expose `1 + num_request_queues` split virtqueues (`queue 0` = `hiprio`, `queues 1..N` = `request`).
  - Default automatically to `std::clamp(num_harts, 1U, 4U)` (`--virtio-fs-queues 0`), overridable via `--virtio-fs-queues <1..16>`.
  - Automatically leverage per-queue MSI-X vectors in `VirtioPciDevice` when `--aia aplic-imsic` is active.
- **VirtIO-fs DAX Window (PCI Transport):**
  - Expose a generic `VirtioDeviceBackend` shared-memory hook (`SharedMemoryRegion`, `ReadShm`, `PeekShm`, `WriteShm`) so `VirtioPciDevice` automatically registers 64-bit prefetchable `BAR4` (+ `BAR5`) and appends the 24-byte `VIRTIO_PCI_CAP_SHARED_MEMORY_CFG` (`cfg_type = 8`) capability with zero VirtIO-fs-specific coupling.
  - Default DAX window size to `64 MiB` on PCI (`--virtio-fs-dax-mb 64`), configurable as `0` (disabled) or a power of two in `[2, 1024]` MiB.
  - Implement `FUSE_INIT` `FUSE_MAP_ALIGNMENT` (`1 << 26`) + `map_alignment` negotiation (reporting `log2(host_page_size)`: `14` on 16 KiB Apple Silicon macOS, `12` on 4 KiB hosts), `FUSE_SETUPMAPPING` (`48`), and `FUSE_REMOVEMAPPING` (`49`) in `FuseServer`.
  - Implement Layer 1 `DaxWindow` (`src/fs/dax_window.{hpp,cpp}`) with host `mmap(MAP_SHARED)` for active in-EOF file extents and automatic `pread`/`pwrite` tail fallback past EOF or after truncation so `SIGBUS` is structurally impossible.
- **Compatibility, Sandboxing & Verification:**
  - Preserve full backward compatibility with `--share <host_dir>[:<tag>][:ro|:rw]` and Alpine 6.12 guests (`CONFIG_FUSE_DAX=n` cleanly ignores the DAX BAR and uses multi-queue FUSE normally).
  - Enforce `:ro` share protection (`-EROFS` on `FUSE_SETUPMAPPING_FLAG_WRITE`), `O_NOFOLLOW` symlink rejection, regular-file-only `S_ISREG` checks, warm-reboot cleanup (`DaxWindow::Reset()`), strict 6-layer Include DAG (`0` violations), and ASan+UBSan + TSan cleanliness.
  - Verify end-to-end on real Linux 6.12 guests: multi-queue on Alpine 6.12 (`--smp 3`, both PCI/MSI-X and MMIO) and `mount -t virtiofs -o dax=always` + `mmap` read/write/truncate/warm-reboot on Debian 6.12 (`tmp/linux/Image-sifive` on `--machine virt`).

### Non-Goals
- No JIT `SoftTlb` raw host-pointer bypass for DAX BAR4 (explicitly rejected in favor of Approach A).
- No VirtIO-MMIO SHM register aperture (`SHMSel`/`SHMBase`/`SHMLen`) — DAX is PCI-only (matching QEMU `vhost-user-fs-pci`); MMIO gets multi-queue only.
- No `VIRTIO_FS_F_NOTIFICATION` notification queue or `FUSE_NOTIFY_*` host-to-guest invalidations.
- No `FUSE_FALLOCATE` hole-punching beyond what Linux DAX needs for normal file I/O (note: if Linux `dax=always` invokes `FUSE_FALLOCATE` on extending writes, see §5.4 for explicit handling).

### Anti-Goals
- Never allow a short/truncated host file or malicious guest `moffset`/`foffset`/`len` to trigger host `SIGBUS`, out-of-bounds access, or sandbox escape.
- Never leak `VirtioFsBackend` internals into `VirtioPciDevice`, `PciHostBridge`, or `AddressSpace`.
- Never hold `VirtioTransport::mu_` during DAX BAR4 reads/writes or during `mmap`/`munmap`/`msync`.

---

## 3. Approaches Considered

| Approach | Summary | Trade-offs | Decision |
|---|---|---|---|
| **Approach A (Selected)** | PCI 64-bit prefetchable `BAR4` + `VIRTIO_PCI_CAP_SHARED_MEMORY_CFG` (`id = 0`) routing through `PciHostBridge` `Mmio64` into a Layer 1 `DaxWindow` backed by host `mmap(MAP_SHARED)` (for in-EOF bytes) + `pread`/`pwrite` tail fallback, guarded by `std::shared_mutex`, plus an opt-in generic `Device::ZeroBlock` path for `cbo.zero` and non-DRAM single-step IR fetch fallback for `PROT_EXEC` coherence. | **Pros:** 100% VirtIO 1.2 + Linux 6.12 `fs/fuse/dax.c` compliant; zero `SoftTlb` dangling-pointer risk; no SMP STW TLB shootdown on `REMOVEMAPPING`; zero `SIGBUS`; preserves RISC-V CMO §2.3 `cbo.zero` faults on register MMIO while supporting Linux `dax_zero_page_range`/`clear_page` on BAR4; zero stale JIT TBs on `PROT_EXEC` DAX slot reuse; inherits `PMP`, `Sdtrig`, GDB watchpoint, `AMO`/`LR`/`SC`, and TSan safety cleanly. **Cons:** Guest DAX loads/stores traverse the MMIO path rather than JIT inline `SoftTlb`, and binaries executed directly off a DAX mount run via single-instruction IR fallback. | **Picked by user** |
| **Approach B (Rejected)** | Extend `AddressSpace` with dynamic host-memory regions and admit DAX host pointers directly into JIT `SoftTlb`, paired with full-hart SMP safepoint `SoftTlb`/code-page shootdowns on every `FUSE_REMOVEMAPPING` / overwrite. | **Pros:** Near-RAM sequential throughput on guest `mmap`. **Cons:** Breaks `Mmu`'s single-base `DramHostPtr` reverse `paddr` invariant, requires SMP safepoint shootdowns on FUSE worker threads, adds `code_page_harts_` complexity for `PROT_EXEC` DAX pages, and expands TSan surface significantly. | Rejected |

---

## 4. Constraints & Architecture Invariants

1. **Strict 6-Layer Include DAG (`scripts/check_include_dag.py`):**
   - Layer 0 (`core`): `mmio_device.hpp` (generic opt-in `Device::ZeroBlock`), `platform_config.hpp`, `virt_map.hpp` — pure contracts/constants.
   - Layer 1 (`fs`, `mmu`, `pci`):
     - `fs`: `fuse_protocol.hpp`, `dax_window.{hpp,cpp}`, `fuse_server.{hpp,cpp}`, `share_config.{hpp,cpp}` — depends ONLY on `core` (NEVER on `mmu`, `pci`, or `devices`). Atomic memory accesses inside `dax_window.cpp` use standard C++20 `std::atomic_ref` directly rather than including `mmu/dram_atomic.hpp`.
     - `mmu`: `address_space.{hpp,cpp}` (`ZeroMmioBlock`), `mmu.cpp` (`Mmu::CboZero` fallback to `ZeroMmioBlock`).
     - `pci`: `pci_device.hpp` (`BarZeroBlock`), `pci_host.{hpp,cpp}` (`MmioWindowView::ZeroBlock` routing to `BarZeroBlock`).
   - Layer 2 (`devices`): `virtio_transport.{hpp,cpp}`, `virtio_pci.{hpp,cpp}`, `virtio_fs.{hpp,cpp}` — depends on `core`, `fs`, `mmu`, `pci`.
   - Layer 4 (`machine`): `execution_engine.cpp` (non-DRAM JIT fetch bypass), `virt_board.{hpp,cpp}`, `machine.hpp`, `platform_board.hpp`.
   - Layer 5 (`.`): `main.cpp`.
2. **Zero New External Dependencies:** Uses only POSIX `<sys/mman.h>` (`mmap`/`munmap`/`msync`) and `<unistd.h>` (`sysconf(_SC_PAGESIZE)`, `pread`, `pwrite`, `ftruncate`).
3. **Host Page Size Portability (16 KiB macOS ARM64 vs 4 KiB Linux/x86_64):**
   - Query `sysconf(_SC_PAGESIZE)` once at `DaxWindow` construction (fallback `4096` if invalid).
   - Advertise `map_alignment = std::countr_zero(host_page_size)` (`14` on macOS ARM64, `12` on 4 KiB hosts) when client offers `FUSE_MAP_ALIGNMENT`.
   - Enforce `moffset`, `foffset`, and `len` alignment to `host_page_size` in `DaxWindow::SetupMapping` / `RemoveMapping` (Linux `FUSE_DAX_SZ = 2 MiB` is always a multiple of both 4 KiB and 16 KiB).
4. **Lock Hierarchy (Verified Acyclic):**
   - `FuseServer::inode_mu_` -> `FuseHandleTable::mu_` -> `DaxWindow::mu_` (leaf lock, NEVER calls back into `FuseServer`, `FuseHandleTable`, or `VirtioTransport`).
   - `PciHostBridge::bar_mu_` is released BEFORE calling `VirtioPciDevice::BarRead/Peek/Write` -> `VirtioTransport::ReadShm/PeekShm/WriteShm` (lock-free forward) -> `DaxWindow::Read/Peek/Write` (acquires `DaxWindow::mu_` in shared mode only).
   - `VirtioTransport::mu_` is NEVER acquired on the DAX BAR4 read/write path.

---

## 5. Detailed Design

### 5.1 Configuration & CLI (`core`, `machine`, `main`)

Add two fields to `PlatformBoardConfig` (`src/core/platform_config.hpp`) and `VirtBoardConfig` (`src/machine/virt_board.hpp`):
- `uint32_t virtio_fs_queues = 0U;`
  - `0` = auto: `std::clamp(cfg.num_harts, 1U, 4U)` request queues per VirtIO-fs device.
  - Explicit `1..16` (`virt_map::kVirtioFsMaxRequestQueues = 16U`): exact number of request queues per VirtIO-fs device (total virtqueues = `1 + N`, well within `VirtioTransport`'s 64-queue bitmask and `PciDevice::kMaxMsixVectors = 64`).
  - Values `> 16` return `ErrorCode::INVALID_ARGUMENT`.
- `uint32_t virtio_fs_dax_mb = 64U;`
  - `0` = DAX disabled.
  - Otherwise MUST be a power of two in `[2, 1024]` (`std::has_single_bit(v) && v >= 2U && v <= 1024U`), matching Linux's `2 MiB` `FUSE_DAX_SZ` granularity and PCI BAR power-of-two sizing.
  - Active only when `virtio_transport == VirtioTransportMode::PCI`. Under `VirtioTransportMode::MMIO`, DAX is silently inactive (`dax_window = nullptr`) so `--virtio-transport mmio --share ...` works without requiring `--virtio-fs-dax-mb 0`.
  - Total PCI DAX aperture guardrail: validate `shares.size() * (uint64_t{dax_mb} << 20) <= virt_map::kPcieMmio64Size / 2` (`<= 8 GiB` inside the 16 GiB `Mmio64` window), returning `ErrorCode::INVALID_ARGUMENT` if exceeded.

CLI options in `src/main.cpp`:
- `--virtio-fs-queues <N>` (default `0`): "Request virtqueues per VirtIO-fs share (0 = auto match --smp up to 4, max 16)"
- `--virtio-fs-dax-mb <MB>` (default `64`): "VirtIO-fs PCI DAX cache window size in MiB per share (0 = disable, power of two 2..1024)"

### 5.2 VirtIO-PCI Shared Memory BAR4 & Generic Backend Hook (`devices`)

#### `VirtioDeviceBackend` (`src/devices/virtio_transport.hpp`)
Add a minimal transport-agnostic SHM interface:
```cpp
struct VirtioShmRegion {
  uint8_t id = 0U;       // Device-specific region ID (0 = VIRTIO_FS_SHMCAP_ID_CACHE).
  uint64_t size = 0ULL;  // Power-of-two byte length (>= 4096).
};
```
Virtual methods on `VirtioDeviceBackend` (defaulting to disabled/no-op):
- `virtual std::optional<VirtioShmRegion> SharedMemoryRegion() const noexcept { return std::nullopt; }`
- `virtual uint64_t ReadShm(uint64_t offset, uint8_t size) { ... return 0ULL; }`
- `virtual uint64_t PeekShm(uint64_t offset, uint8_t size) { ... return 0ULL; }`
- `virtual void WriteShm(uint64_t offset, uint8_t size, uint64_t value) { ... }`
- `virtual bool ZeroShmBlock(uint64_t offset, size_t len) { ... return false; }`

Forwarding helpers on `VirtioTransport`:
- `std::optional<VirtioShmRegion> SharedMemoryRegion() const noexcept;`
- `uint64_t ReadShm(uint64_t offset, uint8_t size);`
- `uint64_t PeekShm(uint64_t offset, uint8_t size);`
- `void WriteShm(uint64_t offset, uint8_t size, uint64_t value);`
- `bool ZeroShmBlock(uint64_t offset, size_t len);`

These call `backend_` directly WITHOUT locking `VirtioTransport::mu_` (safe because `backend_` is immutable for `VirtioTransport`'s lifetime and `DaxWindow` provides its own `std::shared_mutex`).

#### `VirtioPciDevice` (`src/devices/virtio_pci.{hpp,cpp}`)
- Constants:
  - `kCapTypeSharedMemoryCfg = 8U` (`VIRTIO_PCI_CAP_SHARED_MEMORY_CFG`, VirtIO 1.2 §4.1.4.7).
  - `kShmBarIndex = 4U` (consumes `BAR4` + `BAR5` as a 64-bit prefetchable BAR; `BAR0+1` = VirtIO regs, `BAR2+3` = MSI-X).
- In constructor:
  - Query `shm_region_ = transport_.SharedMemoryRegion()`.
  - If present and valid (`size >= PciDevice::kMinBarSize && std::has_single_bit(size)`):
    - Call `RegisterBar(kShmBarIndex, shm_region_->size, /*is_64bit=*/true, /*prefetchable=*/true)`.
    - In `RegisterVirtioCapabilities()`, append the 24-byte `virtio_pci_cap64` (22-byte body passed to `AddCapability(0x09, body)`):
      - `body[0] = 24U` (`cap_len`)
      - `body[1] = kCapTypeSharedMemoryCfg` (`8`)
      - `body[2] = kShmBarIndex` (`4`)
      - `body[3] = shm_region_->id` (`0`)
      - `body[4..5] = 0` (`padding`)
      - `body[6..9] = 0` (`offset_lo`)
      - `body[10..13] = low32(size)` (`length_lo`)
      - `body[14..17] = 0` (`offset_hi`)
      - `body[18..21] = high32(size)` (`length_hi`)
    - Total PCI config capabilities consumed: `16 + 20 + 16 + 16 + 24 + 12 = 104` bytes out of `192` bytes (`0x40..0xFF`).
- In `BarRead` / `BarPeek` / `BarWrite` / `BarZeroBlock`:
  - If `bar_idx == kShmBarIndex && shm_region_.has_value() && offset < shm_region_->size && static_cast<uint64_t>(size) <= shm_region_->size - offset`:
    - Dispatch directly to `transport_.ReadShm` / `PeekShm` / `WriteShm` / `ZeroShmBlock`.
  - For all non-SHM BARs (`BAR0`, `BAR2`), `BarZeroBlock` returns `false`, preserving RISC-V CMO §2.3 `STORE_AMO_ACCESS_FAULT` on register MMIO.
- PCIe FDT compatibility note: `virt_fdt.cpp` already matches QEMU `virt`'s exact `ranges` (`0x02000000` 32-bit MMIO + `0x03000000` 16 GiB 64-bit MMIO). Linux's `pci_bus_alloc_resource` allocates 64-bit prefetchable BARs into the 64-bit `0x03000000` window cleanly (verified live during integration testing).

### 5.2.1 `Zicboz` (`cbo.zero`) & `PROT_EXEC` Coherence on DAX BAR4 (Design Calls from Builder Check)

1. **Opt-in `Device::ZeroBlock` for `cbo.zero` (Design Call):**
   - Linux 6.12 maps VirtIO-fs DAX BAR4 as cacheable normal memory (`devm_memremap_pages`) and executes `cbo.zero` inside `clear_page` / `dax_zero_page_range` when `zicboz` is enabled (our default ISA).
   - Meanwhile, RISC-V CMO §2.3 (and `MmuTlbTest.CboZeroAndCheckCboMPermissionsSmcAndMmioFaults`) requires `cbo.zero` on regular register MMIO (UART, PLIC, CLINT, VirtIO BAR0) to raise `STORE_AMO_ACCESS_FAULT`.
   - **Resolution:** Add `virtual bool ZeroBlock(uint64_t offset, size_t len) { return false; }` to Layer 0 `Device` (`src/core/mmio_device.hpp`), `bool AddressSpace::ZeroMmioBlock(uint64_t paddr, size_t len)` in `src/mmu/address_space.{hpp,cpp}`, `virtual bool PciDevice::BarZeroBlock(uint8_t bar_idx, uint64_t offset, size_t len) { return false; }` in `src/pci/pci_device.hpp`, and `PciHostBridge::MmioWindowView::ZeroBlock` in `src/pci/pci_host.{hpp,cpp}`.
   - In `Mmu::CboZero` (`src/mmu/mmu.cpp`): when `bus_.DramHostPtr(res.paddr, csr::kCacheBlockSize)` is null, invoke `bus_.ZeroMmioBlock(res.paddr, csr::kCacheBlockSize)`. Only if that returns `false` does `Mmu::CboZero` raise `STORE_AMO_ACCESS_FAULT`.
   - Only `VirtioPciDevice` BAR4 (`kShmBarIndex`) opts in, forwarding to `DaxWindow::ZeroBlock(offset, len)` (which zeros the 64-byte block via relaxed `std::atomic_ref<uint64_t>` on `MAP_SHARED` memory or `::pwrite` zeros on the tail path, ignoring unmapped/read-only offsets cleanly and returning `true` for any in-bounds BAR4 block).
   - Regular register MMIO stays 100% fault-preserving per CMO §2.3 with zero VirtIO-fs leakage into `core`/`mmu`/`pci`.

2. **Non-DRAM Instruction Fetch Bypass in `ResolveTbFrontend` (Design Call):**
   - `AddressSpace::IsCodePage()` / `code_page_harts_` only tracks DRAM; caching JIT TBs keyed by PCIe DAX BAR4 `paddr` would risk stale code execution if Linux reclaims/remaps a 2 MiB DAX slot (`FUSE_REMOVEMAPPING` / overlapping `FUSE_SETUPMAPPING`) or modifies an executable file without issuing `fence.i`.
   - **Resolution:** In `ResolveTbFrontend` (`src/machine/execution_engine.cpp`), if `ctx.bus.DramHostPtr(paddr1, 2) == nullptr` (or a `0x...FFE` straddle's second page has `DramHostPtr(*straddle_paddr2, 2) == nullptr`), return `Outcome::PMP_SUBPAGE_FALLBACK` (renamed/documented as single-instruction non-cacheable IR fallback).
   - Effect: zero stale TBs across DAX slot reclaim/modification, zero cross-layer shootdown callbacks from `DaxWindow` into `SmpCoordinator`/`TbCache`, and zero overhead on normal DRAM code (which hits `TryFastTranslateExec` -> DRAM JIT).

### 5.3 Multi-Queue `VirtioFsBackend` (`src/devices/virtio_fs.{hpp,cpp}`)

- Constructor:
  ```cpp
  explicit VirtioFsBackend(std::unique_ptr<FuseServer> server,
                           uint32_t num_request_queues = kDefaultNumRequestQueues,
                           std::shared_ptr<DaxWindow> dax_window = nullptr);
  ```
  - Clamp/validate `num_request_queues` into `[1U, kMaxRequestQueues]` (`16U`).
  - Build `queue_configs_` with `1 + num_request_queues` entries: index `0` (`kHiprioQueueMax = 128`), indices `1..N` (`kRequestQueueMax = 256`).
  - Write little-endian `num_request_queues` into `config_bytes_[36..39]`.
  - Initialize `VirtioAsyncDispatcher dispatcher_{1U + num_request_queues}` (member initialized with the actual queue count).
- `OnQueueNotify`: accept any `queue_idx < queue_configs_.size()` (`0` = hiprio, `1..N` = request).
- SHM hooks:
  - `SharedMemoryRegion()`: returns `VirtioShmRegion{.id = kShmCapIdCache /*0*/, .size = dax_window_->Size()}` when `dax_window_ != nullptr`, else `std::nullopt`.
  - `ReadShm` / `PeekShm` / `WriteShm`: forward directly to `dax_window_->Read` / `Peek` / `Write`.
- Reset & teardown:
  - `FuseServer::Reset()` (called synchronously on sync reset, or in `DrainAsync()` / `~VirtioFsBackend()` after all async workers exit) calls `dax_window_->Reset()`, unmapping every host `mmap` cleanly across warm reboots.

### 5.4 Layer 1 `DaxWindow` & FUSE Protocol (`src/fs/`)

#### Wire Protocol (`src/fs/fuse_protocol.hpp`)
Add FUSE DAX constants & structs (verified against `include/uapi/linux/fuse.h`):
- `kInitMapAlignment = 1U << 26` (`FUSE_MAP_ALIGNMENT`)
- `kSetupmappingFlagWrite = 1ULL << 0`
- `kSetupmappingFlagRead = 1ULL << 1`
- `FuseSetupmappingIn` (`40` bytes: `fh`, `foffset`, `len`, `flags`, `moffset`; `static_assert(sizeof == 40U)`)
- `FuseRemovemappingIn` (`4` bytes: `count`; `static_assert(sizeof == 4U)`)
- `FuseRemovemappingOne` (`16` bytes: `moffset`, `len`; `static_assert(sizeof == 16U)`)

#### `DaxWindow` (`src/fs/dax_window.{hpp,cpp}`)
- Owns:
  - `uint64_t window_size_` (immutable, power-of-two `>= 2 MiB`).
  - `size_t host_page_size_` (queried via `sysconf(_SC_PAGESIZE)` at construction, power-of-two).
  - `mutable std::shared_mutex mu_;`
  - `std::vector<Mapping> mappings_;` sorted by ascending `moffset`, strictly non-overlapping.
- Each `Mapping` holds:
  - `uint64_t moffset`, `uint64_t len` (guest DAX window byte range `[moffset, moffset + len)`).
  - `uint64_t nodeid`, `uint64_t foffset`, `bool writable`.
  - `std::shared_ptr<OwnedFd> fd` (keeps POSIX fd alive even if guest sends `FUSE_RELEASE` before `FUSE_REMOVEMAPPING`).
  - `uint8_t* map_ptr` (host `mmap(MAP_SHARED)` pointer, or `nullptr` if `foffset >= file_size` at setup time).
  - `size_t map_len` (host-page-aligned length passed to `mmap`/`munmap`).
  - `uint64_t mmap_end` (exact in-EOF byte count `<= std::min(len, map_len)` guaranteed safe to dereference without `SIGBUS`).
- **`SetupMapping(nodeid, fd, foffset, len, moffset, writable)` -> `int32_t` (0 or negative Linux errno):**
  1. Validate `len > 0`, `moffset <= window_size_ && len <= window_size_ - moffset`, `foffset <= INT64_MAX - len`, and `(moffset | foffset | len)` aligned to `host_page_size_`; reject with `-EINVAL`.
  2. Call `::fstat(fd->fd, &st)`: verify `S_ISREG(st.st_mode)` (else `-EINVAL`).
  3. Compute `avail_bytes = (st.st_size > 0 && static_cast<uint64_t>(st.st_size) > foffset) ? std::min<uint64_t>(len, static_cast<uint64_t>(st.st_size) - foffset) : 0ULL`.
  4. If `avail_bytes > 0`:
     - `map_len = AlignUp(avail_bytes, host_page_size_)` (clamped so `map_len <= len`).
     - Call `::mmap(nullptr, map_len, writable ? (PROT_READ | PROT_WRITE) : PROT_READ, MAP_SHARED, fd->fd, static_cast<off_t>(foffset))`.
     - If `MAP_FAILED`, return `HostErrnoToLinux(errno)`.
  5. Under `std::unique_lock lock(mu_)`:
     - Evict/trim any existing mappings overlapping `[moffset, moffset + len)` (Linux `fs/fuse/dax.c` reclaims occupied slots by issuing `FUSE_SETUPMAPPING` directly without a prior `REMOVEMAPPING`).
     - Insert the new `Mapping` in sorted order.
     - Collect displaced host `mmap` descriptors and `::munmap` them (after releasing `mu_` or safely once detached from `mappings_` under `mu_` — detaching under `mu_` and calling `::munmap` + dropping `OwnedFd` strictly OUTSIDE `mu_` avoids holding the lock across syscalls).
- **`RemoveMapping(moffset, len)` -> `int32_t`:**
  1. Validate `len > 0`, overflow-safe bounds inside `window_size_`, and alignment to `host_page_size_` (else `-EINVAL`).
  2. Under `std::unique_lock lock(mu_)`: remove or split/trim every mapping overlapping `[moffset, moffset + len)` (if an existing mapping strictly contains the removed sub-range on both sides, split into left + right segments; for simplicity and safety when trimming a sub-range, re-`mmap` or keep `map_ptr` base+suboffset using an explicit `std::shared_ptr<MappedRegion>` RAII wrapper!).
     - **Builder detail (clean RAII):** Wrapping `(void* base, size_t map_len)` in `struct MappedRegion` held via `std::shared_ptr<MappedRegion>` makes partial-range splitting trivial, zero-syscall, and leak-free: left and right split entries simply share ownership of the `MappedRegion` with adjusted `map_offset` and `mmap_end`, and `::munmap` runs automatically when the last slice drops outside `mu_`!
  3. Removing an already-unmapped range succeeds with `0` (idempotent, matching `virtiofsd`).
- **`Read(offset, size)` / `Peek(offset, size)` (`size` in `{1, 2, 4, 8}`):**
  - Acquire `std::shared_lock lock(mu_)`.
  - Binary-search `mappings_` for the entry covering `[offset, offset + size)`. If none, return `0ULL`.
  - Let `rel = offset - m.moffset`.
  - **Fast path (`rel + size <= m.mmap_end && m.region != nullptr`):** load `size` little-endian bytes from `m.region->ptr + m.region_offset + rel` using C++20 `std::atomic_ref` (naturally aligned `uint8_t`/`uint16_t`/`uint32_t`/`uint64_t`, or byte-wise `std::atomic_ref<uint8_t>` if unaligned) with `memory_order_relaxed`.
  - **Tail / extended-file path (`rel + size > m.mmap_end`):** zero-init an 8-byte stack buffer and call `::pread(m.fd->fd, buf, size, static_cast<off_t>(m.foffset + rel))` (bytes beyond EOF stay `0`; completely side-effect-free for `Peek` too).
- **`Write(offset, size, value)` (`size` in `{1, 2, 4, 8}`):**
  - Acquire `std::shared_lock lock(mu_)`.
  - Binary-search `mappings_` for the entry covering `[offset, offset + size)`. If none or `!m.writable`, return silently.
  - Let `rel = offset - m.moffset`.
  - **Fast path (`rel + size <= m.mmap_end && m.region != nullptr`):** store `size` little-endian bytes via `std::atomic_ref` (`memory_order_relaxed`).
  - **Tail / append path (`rel + size > m.mmap_end`):** call `::pwrite(m.fd->fd, buf, size, static_cast<off_t>(m.foffset + rel))` (safely extends the host file without ever triggering `SIGBUS`!).
- **Coherence hooks called by `FuseServer`:**
  - `OnInodeTruncate(uint64_t nodeid, uint64_t new_file_size)`: called **BEFORE** `::ftruncate` in `FuseServer::HandleSetattr`. Acquires `unique_lock` and clamps every matching mapping's `mmap_end` down to `(new_file_size > m.foffset) ? std::min(m.mmap_end, new_file_size - m.foffset) : 0ULL`. Guarantees no concurrent reader can ever touch a truncated `mmap` page (`SIGBUS`-free).
  - `SyncInode(uint64_t nodeid)`: called in `FuseServer::HandleFsync` before `::fsync`. Collects `(ptr, len)` of writable `MappedRegion`s for `nodeid` under `shared_lock` (holding `std::shared_ptr<MappedRegion>` so unmap cannot race) and runs `::msync(ptr, len, MS_SYNC)` outside `mu_`.
  - `Reset()`: swaps out `mappings_` under `unique_lock`, then drops all `MappedRegion` (`::munmap`) and `OwnedFd` handles outside `mu_`.

#### `FuseServer` Integration (`src/fs/fuse_server.{hpp,cpp}`)
- `FuseServer::Create(ShareConfig cfg, FuseServerLimits limits = {}, std::shared_ptr<DaxWindow> dax_window = nullptr)`.
- **`HandleInit`:**
  - If `dax_window_ != nullptr && (in.flags & fuse::kInitMapAlignment) != 0U`:
    - `out.flags |= fuse::kInitMapAlignment;`
    - `out.map_alignment = dax_window_->MapAlignmentShift();`
- **`HandleSetupMapping` (`fuse::kOpSetupMapping = 48`):**
  - If `dax_window_ == nullptr`: reply `-ENOSYS`.
  - Parse `FuseSetupmappingIn` (`40` bytes; reject unknown flag bits outside `READ | WRITE` with `-EINVAL`).
  - Let `want_write = (in.flags & fuse::kSetupmappingFlagWrite) != 0ULL`.
  - If `want_write && cfg_.read_only`: reply `-EROFS`.
  - **File descriptor resolution (handles Linux `fs/fuse/dax.c`'s `fh = -1` / `UINT64_MAX`!):**
    1. If `in.fh != UINT64_MAX && in.fh != 0ULL`: try `handle_table_.LookupFile(in.fh, hdr.nodeid)`. If found, check access mode via `::fcntl(fd->fd, F_GETFL)` — use it if `!want_write` or `(acc == O_WRONLY || acc == O_RDWR)` (note: `mmap(PROT_READ|PROT_WRITE)` requires `O_RDWR`, so if `acc == O_WRONLY`, re-open `O_RDWR` below).
    2. Otherwise (when `fh == UINT64_MAX` or `0`, or the existing `fh` lacks `O_RDWR` for a writable mapping): under `inode_mu_`, resolve `hdr.nodeid` via `inodes_`, reject directories (`-EISDIR`), open `(parent_fd, name)` with `(want_write ? O_RDWR : O_RDONLY) | O_NOFOLLOW | O_CLOEXEC` (falling back to `handle_table_.FindOpenFdForNode(hdr.nodeid)` if unlinked while open), and release `inode_mu_` before calling `dax_window_->SetupMapping(...)`.
  - Reply `0` on success or negative Linux errno.
- **`HandleRemoveMapping` (`fuse::kOpRemoveMapping = 49`):**
  - If `dax_window_ == nullptr`: reply `-ENOSYS`.
  - Parse `FuseRemovemappingIn` (`count`), validate `count` fits in `body` (`count <= (body.size() - 4) / 16` and defensive cap `count <= 1024U`), iterate each `FuseRemovemappingOne`, call `dax_window_->RemoveMapping(one.moffset, one.len)`, and return first error or `0`.
- **`HandleFallocate` (`fuse::kOpFallocate = 43`, defensive DAX support):**
  - Check whether Linux 6.12 `fuse_dax_write_iter` / `iomap` emits `FUSE_FALLOCATE` when appending to a DAX file: supporting basic `mode == 0` (`FALLOC_FL_KEEP_SIZE` optional) by extending the file via `::ftruncate` when `offset + length > st_size` (and rejecting unsupported punch/collapse modes with `-EOPNOTSUPP`, `:ro` with `-EROFS`) is ~35 lines and ensures DAX file creation/append works seamlessly across all Linux 6.12 paths.
- **`HandleSetattr` (`FATTR_SIZE`)**: call `dax_window_->OnInodeTruncate(inode->nodeid, in.size)` before `::ftruncate`.
- **`HandleFsync` (non-dir)**: call `dax_window_->SyncInode(hdr.nodeid)` before `::fsync`.
- **`Reset()`**: call `dax_window_->Reset()` after clearing handles/inodes.

---

## 6. Verification Plan

- **Unit Tests (`tests/unit/test_mmu_tlb.cpp` & `tests/unit/test_pci.cpp`):**
  - Verify `Mmu::CboZero` succeeds on an opt-in `ZeroBlock` memory-like device while continuing to raise `STORE_AMO_ACCESS_FAULT` on regular register MMIO (preserving existing CMO §2.3 assertion).
  - Verify non-DRAM `ResolveTbFrontend` execution skips JIT TB caching and immediately observes updated bytes on an MMIO/DAX backing without `fence.i`.
- **Unit Tests (`tests/unit/test_virtio_fs.cpp` & `tests/unit/test_pci.cpp`):**
     - `DaxWindow` lifecycle: aligned/unaligned rejection, out-of-bounds rejection, `MAP_SHARED` read/write visibility on host file, read-only mapping write suppression, tail read/write beyond EOF (zero-read + `pwrite` extension without `SIGBUS`), `OnInodeTruncate` safety before `ftruncate`, overlapping `SetupMapping` replacement, partial-range `RemoveMapping` splitting, `Reset()`, and concurrent multi-thread read/write + setup/remove stress under TSan.
     - `FuseServer` DAX opcodes: `FUSE_INIT` `FUSE_MAP_ALIGNMENT` negotiation, `FUSE_SETUPMAPPING` with valid `fh`, `fh == UINT64_MAX`, `:ro` `-EROFS`, symlink/dir rejection, `FUSE_REMOVEMAPPING` batch (`count > 1`), `FUSE_FALLOCATE` basic extend, and disabled-DAX `-ENOSYS`.
     - `VirtioFsBackend` multi-queue (`num_request_queues = 4`): config space bytes `[36..39]`, `QueueConfigs().size() == 5`, concurrent dispatch across queues `1..4` via `AsyncIoPool`.
   - `tests/unit/test_pci.cpp`:
     - `VirtioPciDevice` BAR4 64-bit prefetchable registration, `VIRTIO_PCI_CAP_SHARED_MEMORY_CFG` (`cfg_type = 8`, `cap_len = 24`, `bar = 4`, `id = 0`, 64-bit length) parsing, BAR4 `BarRead`/`BarPeek`/`BarWrite` routing, and multi-queue MSI-X vector routing.
2. **Real Linux 6.12 End-to-End System Tests (`tests/system/test_linux_boot.py`):**
   - Existing Alpine 6.12 VirtIO-fs tests (`smp1`, `smp3`): verify multi-queue negotiation (`num_request_queues == 3` on `--smp 3`), bidirectional read/write, `:ro` enforcement, and warm reboot (also verifying Alpine `CONFIG_FUSE_DAX=n` cleanly ignores the PCI DAX BAR4).
   - New Debian 6.12 DAX test on `--machine virt` (`tmp/linux/Image-sifive` + `tmp/linux/initramfs-sifive.cpio.gz` with `--smp 3 --aia aplic-imsic --share <rw_dir>:daxrw --share <ro_dir>:daxro:ro`):
     - Verify `dmesg` shows VirtIO-fs DAX window discovery + per-queue MSI-X IRQs (`virtio*-req.0`, `req.1`, `req.2`).
     - Mount with `mount -t virtiofs -o dax=always daxrw /mnt/rw` and `mount -t virtiofs -o dax=always,ro daxro /mnt/ro` (confirm `/proc/mounts` shows `dax=always`!).
     - Run host-to-guest read, guest-to-host write, `mmap(MAP_SHARED)` modification, `truncate` (shrink + extend), `fsync`, `:ro` write rejection, `umount`, and warm reboot + remount!
3. **Full Regression & Quality Gate:**
   - Release, ASan+UBSan, and TSan CTest (`100%` pass)
   - `scripts/check_include_dag.py --verbose` (`0` violations)
   - `clang-format --dry-run --Werror` (`0` violations)
   - `python3 -m unittest discover -s tests/scripts -v`
   - Full `pytest tests/system/test_linux_boot.py -v`

---

## 7. Left to the Builder

- Exact helper naming inside `src/fs/dax_window.cpp` for little-endian `std::atomic_ref` load/store and interval splitting.
- Exact `FUSE_FALLOCATE` struct (`FuseFallocateIn`, 32 bytes) placement in `src/fs/fuse_protocol.hpp`.
- Exact helper script/command inside the new Linux DAX system test (using busybox/python/dd/sh tools available in `initramfs-sifive.cpio.gz` — verify what tools exist in `initramfs-sifive.cpio.gz` before writing the test).
