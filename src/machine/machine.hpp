#pragma once

// =============================================================================
// machine/machine.hpp — Arch-Neutral Full-System Multi-CPU Machine Orchestrator
// =============================================================================
//
// Thin top-level orchestrator composing the full-system emulator from focused
// arch-neutral sub-components under `src/machine/`:
//   - `PlatformBoard`:        Physical `AddressSpace`, board peripherals, timer,
//                             IRQ routing, `ArchCpu` factory, and boot loaders.
//   - `HostConsole`:          POSIX raw TTY session, `SIGINT`, `Ctrl-A` escapes,
//                             and multiplexed `stdin` polling.
//   - `CpuContext`:           Cache-line-isolated per-CPU state + `ArchCpu`.
//   - `ExecutionEngine`:      Pluggable per-CPU `JIT` or `IR_INTERP` backend.
//   - `SmpCoordinator`:       Dekker cross-CPU SMC coherence, unified `WFI`
//                             idle scheduling, and shutdown/error coordination.
//   - `GdbSessionController`: All-stop multi-CPU GDB RSP server, breakpoints,
//                             watchpoints, and `IoEventLoop` socket wakeups.
//
// HEADER HYGIENE: strictly arch-neutral — forward-declares all internal
// subsystems and never includes `core/arch/*`, `hw/intc/*`, `jit/*`, or `AsmJit`.
// =============================================================================

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include "core/stats.hpp"
#include "core/status.hpp"
#include "core/types.hpp"
#include "host/fs/share_config.hpp"
#include "host/net/net_config.hpp"
#include "machine/platform_config.hpp"

namespace spdlog {
class logger;
}  // namespace spdlog

namespace prism {

class AccelStartupBarrier;
class AddressSpace;
class ConsoleDevice;
struct CpuContext;
struct CpuState;
class CsrBank;
class GdbSessionController;
class HostAudioBackend;
class HostConsole;
class HypervisorVm;
class IoEventLoop;
class PlatformBoard;
class PlatformIrqController;
class SharedTbStore;
class SmpCoordinator;
class UserNetBackend;
class VncServer;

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
    VirtioTransportMode virtio_transport = VirtioTransportMode::PCI;
    bool virtio_transport_explicit = false;
    AiaMode aia_mode = AiaMode::NONE;
    ConsoleMode console_mode = ConsoleMode::AUTO;
    bool console_virtio_explicit = false;
    NetMode net_mode = NetMode::NONE;
    std::vector<HostFwdRule> hostfwd_rules;
    std::vector<ShareConfig> shares;  // Up to 16 (PCI) or 4 (MMIO) VirtIO-fs shares (`--share`).
    uint32_t virtio_fs_queues = 0U;   // 0 = auto (`clamp(num_cpus, 1, 4)`), else `1..16`.
    uint32_t virtio_fs_dax_mb = kVirtioFsDefaultDaxMb;  // PCI DAX window size in MiB.
    bool virtio_fs_dax_explicit = false;                // True iff `--virtio-fs-dax-mb` was set.
    std::string vnc_listen;           // Non-empty enables VNC server + VirtIO-GPU + VirtIO-Input.
    uint32_t display_width = 1024U;   // Initial VirtIO-GPU scanout width (`--display`).
    uint32_t display_height = 768U;   // Initial VirtIO-GPU scanout height (`--display`).
    std::string audio_spec = "none";  // Host audio backend (`--audio`).
    bool enable_virtio_rng = true;
    bool no_reboot = false;           // Treat guest reset as clean poweroff (`exit 0`).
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
        0;  // 0 selects `SharedTbStore::kDefaultCapacityBytes` (128 MiB).
    std::function<void(uint8_t)> uart_tx_callback;
  } runtime;
};

// Returns the default SMP CPU count for `(arch, kind)` when `--smp` is omitted
// (`1` for `virt`, `2` for heterogeneous `sifive_u`).
uint32_t DefaultCpuCountForBoard(GuestArch arch, BoardKind kind) noexcept;

// Full-system multi-architecture machine owning 1..kMaxCpus CPUs,
// `PlatformBoard`, and runtime orchestration.
class Machine {
 public:
  static constexpr uint64_t kDramBase = 0x8000'0000ULL;
  static constexpr uint32_t kMaxCpus = prism::kMaxCpus;

  // Default shared JIT code cache in SMP mode (`64 MiB`, matching QEMU's
  // `ram_size / 4` sizing for 256 MiB guests while staying inside ARM64 `±128 MiB` `B` range).
  static constexpr size_t kSmpCodeCacheBytes = 64ULL * 1024ULL * 1024ULL;

  static Result<std::unique_ptr<Machine>> Create(const MachineConfig& cfg);
  ~Machine();

  Machine(const Machine&) = delete;
  Machine& operator=(const Machine&) = delete;

  // Executes until guest poweroff, HTIF `tohost`, `--max-insns`, interactive
  // `Ctrl-A x` / `SIGINT`, or an unrecoverable `WFI` halt.
  Result<int> Run();

  const ExecStats& Stats() const noexcept { return stats_; }
  double WallSeconds() const noexcept { return wall_seconds_; }

  // Returns the bound TCP port of the active GDB stub, or `0` if `--gdb` is disabled.
  uint16_t GdbBoundPort() const noexcept;

  // Returns bound host ports for configured `hostfwd` rules (empty when `--net none`).
  std::vector<uint16_t> BoundHostFwdPorts() const;

  // Returns the bound TCP port of the active VNC server, or `0` if `--vnc` is disabled.
  uint16_t VncBoundPort() const noexcept;

  uint32_t CpuCount() const noexcept { return static_cast<uint32_t>(cpus_.size()); }
  ConsoleDevice* PrimaryConsole() noexcept;
  const ConsoleDevice* PrimaryConsole() const noexcept;
  const CpuState& Cpu(uint32_t cpu_id = 0U) const noexcept;
  // RISC-V convenience accessor for unit tests (requires `GuestArch::RISCV64`).
  const CsrBank& Csrs(uint32_t cpu_id = 0U) const noexcept;
  const AddressSpace& Bus() const noexcept;
  AddressSpace& Bus() noexcept;

 private:
  explicit Machine(const MachineConfig& cfg);

  Status ConfigureTracing();
  Status InitHostBackends();
  Status InitPlatform();
  Status InitCpuEngines();
  Status InitGdb();
  Status PerformWarmReboot();
  Status RunCpuLoop(CpuContext& ctx, bool is_primary, bool enter_initial_gdb_pause = false);
  bool SyncAfterSlice(CpuContext& ctx, uint64_t max_expected_delta, int& exit_code);
  void AdvanceTimerFromRetired(CpuContext& ctx, uint64_t max_expected_delta);
  bool DeliverPendingIrq(CpuContext& ctx);
  bool StepOneInstruction(CpuContext& ctx, int& exit_code, bool& hit_watchpoint);
  void PrintStatsSummary() const;

  MachineConfig cfg_;
  std::shared_ptr<spdlog::logger> logger_;
  std::mutex mmio_amo_mutex_;

  // Destruction order (exact reverse of declaration, after `~Machine()` runs
  // `board_->ShutdownAsyncIo()`, clears board timers, detaches
  // `gdb_`/`console_`/`user_net_`/`vnc_server_`/`audio_backend_`, and stops
  // `io_loop_`):
  //   1. `gdb_` (`~GdbSessionController` unwatches fd on `io_loop_` then closes stub)
  //   2. `smp_` (stops any worker coordination referencing `cpus_`/`board_`)
  //   3. `cpus_` (engines, `ArchCpu`s, SoftTLBs referencing `shared_tb_store_`/`board_`)
  //   4. `shared_tb_store_` (code-page invalidation hooks into `board_->Bus()`)
  //   5. `board_` (VirtIO-snd holds `audio_backend_.get()`; GPU holds `vnc_server_.get()`;
  //      VirtIO-net holds `user_net_.get()`; peripherals may hold `hv_irq_ctrl_.get()`)
  //   6. `accel_startup_barrier_` / `hv_irq_ctrl_` / `hv_vm_` (destroyed after all vCPUs & board!)
  //   7. `audio_backend_` (`~HostAudioBackend` detaches cleanly from live `io_loop_`)
  //   8. `vnc_server_` (`~VncServer` detaches cleanly from live `io_loop_`)
  //   9. `user_net_` (`~UserNetBackend` detaches cleanly from live `io_loop_`)
  //  10. `console_` (`~HostConsole` detaches cleanly from live `io_loop_`)
  //  11. `io_loop_` (destroyed LAST after every watcher/console/net/vnc/audio/gdb has detached)
  std::unique_ptr<IoEventLoop> io_loop_;
  std::unique_ptr<HostConsole> console_;
  std::unique_ptr<UserNetBackend> user_net_;
  std::unique_ptr<VncServer> vnc_server_;
  std::unique_ptr<HostAudioBackend> audio_backend_;
  std::unique_ptr<HypervisorVm> hv_vm_;
  std::shared_ptr<PlatformIrqController> hv_irq_ctrl_;
  std::shared_ptr<AccelStartupBarrier> accel_startup_barrier_;
  std::unique_ptr<PlatformBoard> board_;
  std::unique_ptr<SharedTbStore> shared_tb_store_;
  std::vector<std::unique_ptr<CpuContext>> cpus_;
  std::unique_ptr<SmpCoordinator> smp_;
  std::unique_ptr<GdbSessionController> gdb_;

  ExecStats stats_{};
  uint64_t insns_per_tick_ = 1;
  double wall_seconds_ = 0.0;

  bool trace_tb_ = false;
  bool trace_trap_ = false;
  bool trace_irq_ = false;
};

}  // namespace prism
