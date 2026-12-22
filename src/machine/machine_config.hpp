#pragma once

// =============================================================================
// machine/machine_config.hpp — Arch-Neutral Machine Configuration Schema
// =============================================================================
//
// Defines `MachineConfig` and its four semantic sub-structs (`boot`,
// `platform`, `debug`, `runtime`) shared by `src/main.cpp`, `Machine`,
// `ValidateBoardConfig()`, and unit tests without pulling in any `Machine`
// implementation headers or concrete host/board/arch dependencies.
//
// Single-point defaulting invariants on `MachineConfig::PlatformConfig`:
//   - `virtio_transport`: `std::nullopt` means omitted on CLI / unset by
//     embedding caller; `EffectiveVirtioTransport()` resolves to `PCI` while
//     letting boards without VirtIO (`sifive_u`) reject explicit overrides.
//   - `virtio_fs_dax_mb`: `std::nullopt` means omitted / unset;
//     `EffectiveVirtioFsDaxMb()` resolves to `0` under `HVF`/`KVM` (standard
//     DMA VirtIO-fs) and `kVirtioFsDefaultDaxMb` under `JIT`/`IR_INTERP`.
//
// HEADER HYGIENE: strictly arch-neutral — only includes pure config structs
// from `core/` and `host/` (no OS, libuv, libslirp, libfdt, or arch headers).
// =============================================================================

#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <string>
#include <vector>

#include "core/types.hpp"
#include "host/audio/audio_config.hpp"
#include "host/display/vnc_config.hpp"
#include "host/fs/share_config.hpp"
#include "host/net/net_config.hpp"
#include "machine/platform_config.hpp"

namespace prism {

// Configuration parameters controlling `Machine` instantiation and execution,
// grouped into four semantic sub-structs (`boot`, `platform`, `debug`,
// `runtime`).
struct MachineConfig {
  enum class ExecMode {
    JIT,
    IR_INTERP,
    HVF,
    KVM,
  };

  enum class ConsoleMode {
    AUTO,    // Mount VirtIO-console; route stdin to UART until guest activates hvc0.
    UART,    // Omit VirtIO-console; keep 100% of stdin/stdout on primary UART.
    VIRTIO,  // Mount VirtIO-console; route all host stdin unconditionally to hvc0.
  };

  enum class NetMode {
    NONE,  // Omit VirtIO-net (zero extra sockets/timers for bare-metal / unit tests).
    USER,  // Mount VirtIO-net backed by rootless `libslirp` user-mode NAT & `hostfwd`.
  };

  // Boot images, guest command line, DTB dump path, and backing disk image.
  struct BootConfig {
    std::string bios_path;      // Optional firmware (e.g., OpenSBI fw_dynamic.bin / fw_jump.bin).
    std::string kernel_path;    // Guest ELF64 executable or raw Linux `Image`.
    std::string initrd_path;    // Optional Linux `initramfs` (`cpio` / `cpio.gz`).
    std::string cmdline;        // Optional Linux `/chosen/bootargs`.
    std::string dtb_dump_path;  // Optional path to write the generated DTB for inspection.
    std::string disk_path;      // Optional raw disk image backing VirtIO-blk / SD.
  } boot;

  // Virtual hardware topology, guest architecture, ISA profile, execution
  // engine, and host I/O backends.
  struct PlatformConfig {
    GuestArch arch = GuestArch::RISCV64;
    BoardKind board_kind = BoardKind::VIRT;
    std::string isa_str = std::string(kDefaultRiscv64Isa);
    size_t ram_mb = 128;
    uint32_t num_cpus = 1U;  // Number of guest CPUs (`1..kMaxCpus`, default `1`).
    ExecMode exec_mode = ExecMode::JIT;
    // Explicit VirtIO bus transport (`std::nullopt` resolves to `PCI`).
    std::optional<VirtioTransportMode> virtio_transport;
    AiaMode aia_mode = AiaMode::NONE;
    ConsoleMode console_mode = ConsoleMode::AUTO;
    NetMode net_mode = NetMode::NONE;
    std::vector<HostFwdRule> hostfwd_rules;
    std::vector<ShareConfig> shares;  // Up to 16 (PCI) or 4 (MMIO) VirtIO-fs shares (`--share`).
    uint32_t virtio_fs_queues = 0U;   // 0 = auto (`clamp(num_cpus, 1, 4)`), else `1..16`.
    // Explicit PCI DAX cache window in MiB (`std::nullopt` resolves to `0` under
    // HVF/KVM and `kVirtioFsDefaultDaxMb` under JIT/IR_INTERP).
    std::optional<uint32_t> virtio_fs_dax_mb;
    // Engaged `vnc` enables the RFB 3.8 VNC server + VirtIO-GPU + VirtIO-Input.
    std::optional<VncConfig> vnc;
    AudioConfig audio{};     // Host audio backend (`--audio`, default `NONE`).
    bool enable_virtio_rng = true;
    bool no_reboot = false;  // Treat guest reset as clean poweroff (`exit 0`).

    // Resolves effective VirtIO bus transport when unset.
    constexpr VirtioTransportMode EffectiveVirtioTransport() const noexcept {
      return virtio_transport.value_or(VirtioTransportMode::PCI);
    }

    // Resolves effective VirtIO-fs PCI DAX window size when unset.
    constexpr uint32_t EffectiveVirtioFsDaxMb() const noexcept {
      return virtio_fs_dax_mb.value_or(
          (exec_mode == ExecMode::HVF || exec_mode == ExecMode::KVM) ? 0U : kVirtioFsDefaultDaxMb);
    }
  } platform;

  // GDB Remote Serial Protocol (RSP) stub, IR/ASM dumps, stats, and tracing channels.
  struct DebugConfig {
    // Non-empty `gdb_listen` (`<port>` or `<host>:<port>`) enables the all-stop
    // multi-CPU GDB stub; `gdb_wait` pauses all CPUs at the entry PC until a
    // debugger attaches.
    std::string gdb_listen;
    bool gdb_wait = true;
    bool dump_ir = false;
    bool dump_asm = false;
    bool print_stats = false;
    bool enable_inline_stats = false;  // Emit inline SoftTLB/JumpCache hit counters in JIT code.
    std::string trace_channels;
  } debug;

  // Runtime execution controls and embedding/test hooks (defaults match CLI behavior).
  struct RuntimeConfig {
    bool enable_htif = false;
    uint64_t max_insns = 0;
    bool enable_stdin = true;
    uint64_t insns_per_tick = 1;
    size_t shared_code_cache_bytes =
        0;  // 0 selects `SharedTbStore::kDefaultCapacityBytes` (64 MiB).
    std::function<void(uint8_t)> uart_tx_callback;
  } runtime;
};

}  // namespace prism
