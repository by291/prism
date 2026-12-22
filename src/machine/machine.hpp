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
#include "machine/machine_config.hpp"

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

// Returns the default SMP CPU count for `(arch, kind)` when `--smp` is omitted
// (`1` for `virt`, `2` for heterogeneous `sifive_u`).
uint32_t DefaultCpuCountForBoard(GuestArch arch, BoardKind kind) noexcept;

// Full-system multi-architecture machine owning 1..kMaxCpus CPUs,
// `PlatformBoard`, and runtime orchestration.
class Machine {
 public:
  static constexpr uint64_t kDramBase = 0x8000'0000ULL;
  static constexpr uint32_t kMaxCpus = prism::kMaxCpus;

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
