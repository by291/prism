#pragma once

// =============================================================================
// machine/machine.hpp — Arch-Neutral Full-System Multi-CPU Machine Orchestrator
// =============================================================================
//
// Thin top-level orchestrator composing the full-system emulator from focused
// arch-neutral sub-components under `src/machine/`:
//   - `PlatformBoard`:        Physical `AddressSpace`, board peripherals, timer,
//                             IRQ routing, `ArchCpu` factory, and boot loaders.
//   - `HostIoSession`:        RAII owner for `IoEventLoop`, `HostConsole`,
//                             user-mode net, VNC, and audio backends.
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
#include <memory>
#include <mutex>
#include <vector>

#include "core/stats.hpp"
#include "core/status.hpp"
#include "core/types.hpp"
#include "machine/host_io_session.hpp"
#include "machine/machine_config.hpp"

namespace spdlog {
class logger;
}  // namespace spdlog

namespace prism {

class AccelStartupBarrier;
class AddressSpace;
class ArchCpu;
class ConsoleDevice;
struct CpuContext;
struct CpuState;
class GdbSessionController;
class HypervisorVm;
class PlatformBoard;
class PlatformIrqController;
class SharedTbStore;
class SmpCoordinator;

// Returns the default SMP CPU count for `(arch, kind)` when `--smp` is omitted
// (`1` for `virt`, `2` for heterogeneous `sifive_u`).
uint32_t DefaultCpuCountForBoard(GuestArch arch, BoardKind kind) noexcept;

// Full-system multi-architecture machine owning 1..kMaxCpus CPUs,
// `PlatformBoard`, and runtime orchestration.
class Machine {
 public:
  static constexpr uint32_t kMaxCpus = prism::kMaxCpus;

  static Result<std::unique_ptr<Machine>> Create(const MachineConfig& cfg);
  ~Machine();

  Machine(const Machine&) = delete;
  Machine& operator=(const Machine&) = delete;

  // Executes until guest poweroff, board host-exit hook, `--max-insns`,
  // interactive `Ctrl-A x` / `SIGINT`, or an unrecoverable `WFI` halt.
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
  const ArchCpu& ArchCpuAt(uint32_t cpu_id = 0U) const noexcept;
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

  // Destruction order (exact reverse of declaration, after `~Machine()` calls
  // `host_io_.DetachAndStop(board_.get(), gdb_.get(), /*drain_async_io=*/false,
  // /*shutdown_async_io=*/true)`):
  //   1. `gdb_` (`~GdbSessionController` unwatches fd on `io_loop_` then closes stub)
  //   2. `smp_` (stops any worker coordination referencing `cpus_`/`board_`)
  //   3. `cpus_` (engines, `ArchCpu`s, SoftTLBs referencing `shared_tb_store_`/`board_`)
  //   4. `shared_tb_store_` (code-page invalidation hooks into `board_->Bus()`)
  //   5. `board_` (VirtIO-snd holds `Audio()`; GPU holds `Vnc()`; VirtIO-net
  //      holds `UserNet()`; peripherals may hold `hv_irq_ctrl_.get()`)
  //   6. `accel_startup_barrier_` / `hv_irq_ctrl_` / `hv_vm_` (destroyed after all vCPUs & board!)
  //   7. `host_io_` (`audio_backend_` -> `vnc_server_` -> `user_net_` ->
  //      `console_` -> `io_loop_`, destroyed strictly LAST)
  HostIoSession host_io_;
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
