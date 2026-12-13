#pragma once

// =============================================================================
// machine/boards/arm_virt/arm_psci.hpp — Built-In ARM PSCI 1.1 / SMCCC 1.1
// =============================================================================
//
// Implements QEMU `virt`-compatible firmware-less PSCI 1.1 & SMCCC 1.1 (`hvc`
// conduit, DEN0022D) for `ArmVirtBoard`:
//   - `SMCCC_VERSION` (`1.1`), `SMCCC_ARCH_FEATURES`
//   - `PSCI_VERSION` (`1.1`), `PSCI_FEATURES`
//   - `CPU_ON` (32/64-bit): atomically posts `{entry_pc, context_id}` to the
//     target `Aarch64Cpu` and wakes `SmpCoordinator`.
//   - `CPU_OFF`, `AFFINITY_INFO`, `CPU_SUSPEND`, `MIGRATE_INFO_TYPE`
//   - `SYSTEM_OFF` -> `on_poweroff(0)`, `SYSTEM_RESET` -> `on_reset()`.
// =============================================================================

#include <array>
#include <cstdint>
#include <functional>
#include <mutex>

#include "core/cpu/cpu_state.hpp"
#include "core/types.hpp"

namespace prism {

class Aarch64Cpu;

class ArmPsciController {
 public:
  ArmPsciController(uint32_t num_cpus, std::function<void(int)> on_poweroff,
                    std::function<void()> on_reset, std::function<void()> on_wake_all);

  // Registers each `Aarch64Cpu*` owned by `Machine` (`CreateArchCpu`).
  void RegisterCpu(uint32_t cpu_id, Aarch64Cpu* cpu) noexcept;

  // Resets logical power-state tracking for cold boot / warm reboot (CPU 0 ON,
  // secondary CPUs OFF when `secondary_start_off == true`).
  void Reset(bool secondary_start_off = true) noexcept;

  // Returns the per-CPU `HVC`/`SMC` PSCI handler bound into `Aarch64Cpu`.
  std::function<bool(CpuState&, uint32_t imm16, bool is_smc)> MakeHandler(uint32_t cpu_id);

  // Direct handler invoked by `MakeHandler` (also usable in unit tests).
  bool HandleCall(uint32_t caller_cpu, CpuState& cpu, uint32_t imm16, bool is_smc);

 private:
  uint32_t num_cpus_ = 1U;
  std::function<void(int)> on_poweroff_;
  std::function<void()> on_reset_;
  std::function<void()> on_wake_all_;

  mutable std::mutex mu_;
  std::array<Aarch64Cpu*, kMaxCpus> cpus_{};
  std::array<bool, kMaxCpus> cpu_online_{};
};

}  // namespace prism
