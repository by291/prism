// =============================================================================
// machine/boards/arm_virt/arm_psci.cpp — Built-In ARM PSCI 1.1 / SMCCC 1.1
// =============================================================================

#include "machine/boards/arm_virt/arm_psci.hpp"

#include <algorithm>
#include <cstdint>
#include <utility>

#include "machine/arch/aarch64/aarch64_cpu.hpp"

namespace prism {

namespace {

// Standard SMCCC 1.1 / PSCI 1.1 function IDs (ARM DEN0022D).
constexpr uint32_t kSmcccVersion = 0x8000'0000U;
constexpr uint32_t kSmcccArchFeatures = 0x8000'0001U;

constexpr uint32_t kPsciVersion = 0x8400'0000U;
constexpr uint32_t kPsciCpuSuspend32 = 0x8400'0001U;
constexpr uint32_t kPsciCpuSuspend64 = 0xC400'0001U;
constexpr uint32_t kPsciCpuOff = 0x8400'0002U;
constexpr uint32_t kPsciCpuOn32 = 0x8400'0003U;
constexpr uint32_t kPsciCpuOn64 = 0xC400'0003U;
constexpr uint32_t kPsciAffinityInfo32 = 0x8400'0004U;
constexpr uint32_t kPsciAffinityInfo64 = 0xC400'0004U;
constexpr uint32_t kPsciMigrateInfoType = 0x8400'0006U;
constexpr uint32_t kPsciSystemOff = 0x8400'0008U;
constexpr uint32_t kPsciSystemReset = 0x8400'0009U;
constexpr uint32_t kPsciFeatures = 0x8400'000AU;

// PSCI return codes (signed 32-bit sign-extended to 64-bit in `X0`).
constexpr uint64_t kPsciSuccess = 0ULL;
constexpr uint64_t kPsciNotSupported = static_cast<uint64_t>(int64_t{-1});
constexpr uint64_t kPsciInvalidParams = static_cast<uint64_t>(int64_t{-2});
constexpr uint64_t kPsciAlreadyOn = static_cast<uint64_t>(int64_t{-4});

constexpr bool IsSupportedPsciFeature(uint32_t fid) noexcept {
  switch (fid) {
    case kSmcccVersion:
    case kPsciVersion:
    case kPsciCpuSuspend32:
    case kPsciCpuSuspend64:
    case kPsciCpuOff:
    case kPsciCpuOn32:
    case kPsciCpuOn64:
    case kPsciAffinityInfo32:
    case kPsciAffinityInfo64:
    case kPsciMigrateInfoType:
    case kPsciSystemOff:
    case kPsciSystemReset:
    case kPsciFeatures:
      return true;
    default:
      return false;
  }
}

}  // namespace

ArmPsciController::ArmPsciController(uint32_t num_cpus, std::function<void(int)> on_poweroff,
                                     std::function<void()> on_reset,
                                     std::function<void()> on_wake_all)
    : num_cpus_(std::clamp(num_cpus, 1U, kMaxCpus)),
      on_poweroff_(std::move(on_poweroff)),
      on_reset_(std::move(on_reset)),
      on_wake_all_(std::move(on_wake_all)) {
  Reset(/*secondary_start_off=*/true);
}

void ArmPsciController::RegisterCpu(uint32_t cpu_id, Aarch64Cpu* cpu) noexcept {
  if (cpu_id >= kMaxCpus) {
    return;
  }
  std::lock_guard<std::mutex> lock(mu_);
  cpus_[cpu_id] = cpu;
}

void ArmPsciController::Reset(bool secondary_start_off) noexcept {
  std::lock_guard<std::mutex> lock(mu_);
  for (uint32_t c = 0U; c < kMaxCpus; ++c) {
    cpu_online_[c] = (c < num_cpus_) && (!secondary_start_off || c == 0U);
  }
}

std::function<bool(CpuState&, uint32_t, bool)> ArmPsciController::MakeHandler(uint32_t cpu_id) {
  return [this, cpu_id](CpuState& cpu, uint32_t imm16, bool is_smc) -> bool {
    return HandleCall(cpu_id, cpu, imm16, is_smc);
  };
}

bool ArmPsciController::HandleCall(uint32_t caller_cpu, CpuState& cpu, uint32_t imm16,
                                   bool /*is_smc*/) {
  if (imm16 != 0U) {
    return false;
  }

  const uint32_t fid = static_cast<uint32_t>(cpu.gpr[0] & 0xFFFF'FFFFULL);

  switch (fid) {
    case kSmcccVersion:
      cpu.gpr[0] = 0x0001'0001ULL;  // SMCCC 1.1
      return true;

    case kSmcccArchFeatures: {
      const uint32_t q = static_cast<uint32_t>(cpu.gpr[1] & 0xFFFF'FFFFULL);
      cpu.gpr[0] = (q == kSmcccVersion) ? kPsciSuccess : kPsciNotSupported;
      return true;
    }

    case kPsciVersion:
      cpu.gpr[0] = 0x0001'0001ULL;  // PSCI 1.1
      return true;

    case kPsciFeatures: {
      const uint32_t q = static_cast<uint32_t>(cpu.gpr[1] & 0xFFFF'FFFFULL);
      cpu.gpr[0] = IsSupportedPsciFeature(q) ? kPsciSuccess : kPsciNotSupported;
      return true;
    }

    case kPsciMigrateInfoType:
      cpu.gpr[0] = 2ULL;  // Trusted OS not present / migration not required
      return true;

    case kPsciCpuOn32:
    case kPsciCpuOn64: {
      const uint64_t mpidr = cpu.gpr[1];
      const Addr entry_pc = cpu.gpr[2];
      const uint64_t context_id = cpu.gpr[3];

      // Validate Aff3/Aff2/Aff1 == 0 and Aff0 < num_cpus_.
      if ((mpidr & ~0xFFULL) != 0ULL || mpidr >= num_cpus_) {
        cpu.gpr[0] = kPsciInvalidParams;
        return true;
      }

      const uint32_t target = static_cast<uint32_t>(mpidr);
      bool wake = false;
      {
        std::lock_guard<std::mutex> lock(mu_);
        if (cpu_online_[target] || cpus_[target] == nullptr) {
          cpu.gpr[0] = kPsciAlreadyOn;
          return true;
        }
        if (!cpus_[target]->RequestPowerOn(entry_pc, context_id)) {
          cpu.gpr[0] = kPsciAlreadyOn;
          return true;
        }
        cpu_online_[target] = true;
        wake = true;
      }

      if (wake && on_wake_all_) {
        on_wake_all_();
      }
      cpu.gpr[0] = kPsciSuccess;
      return true;
    }

    case kPsciCpuOff: {
      if (caller_cpu < num_cpus_) {
        std::lock_guard<std::mutex> lock(mu_);
        cpu_online_[caller_cpu] = false;
        if (cpus_[caller_cpu] != nullptr) {
          cpus_[caller_cpu]->RequestPowerOff();
        }
      }
      cpu.exec_budget = 0;
      cpu.gpr[0] = kPsciSuccess;
      return true;
    }

    case kPsciAffinityInfo32:
    case kPsciAffinityInfo64: {
      const uint64_t mpidr = cpu.gpr[1];
      if ((mpidr & ~0xFFULL) != 0ULL || mpidr >= num_cpus_) {
        cpu.gpr[0] = kPsciInvalidParams;
        return true;
      }
      std::lock_guard<std::mutex> lock(mu_);
      // 0 = ON, 1 = OFF (ARM DEN0022D §5.1.5).
      cpu.gpr[0] = cpu_online_[static_cast<uint32_t>(mpidr)] ? 0ULL : 1ULL;
      return true;
    }

    case kPsciCpuSuspend32:
    case kPsciCpuSuspend64: {
      // Treat as shallow standby (`WFI` equivalent) and return `SUCCESS`.
      if (caller_cpu < num_cpus_) {
        std::lock_guard<std::mutex> lock(mu_);
        if (cpus_[caller_cpu] != nullptr) {
          cpus_[caller_cpu]->Env().wfi_requested = true;
        }
      }
      cpu.exec_budget = 0;
      cpu.gpr[0] = kPsciSuccess;
      return true;
    }

    case kPsciSystemOff:
      cpu.exec_budget = 0;
      cpu.gpr[0] = kPsciSuccess;
      if (on_poweroff_) {
        on_poweroff_(0);
      }
      return true;

    case kPsciSystemReset:
      cpu.exec_budget = 0;
      cpu.gpr[0] = kPsciSuccess;
      if (on_reset_) {
        on_reset_();
      }
      return true;

    default:
      // Return `NOT_SUPPORTED` cleanly for unrecognized SMCCC/PSCI queries.
      cpu.gpr[0] = kPsciNotSupported;
      return true;
  }
}

}  // namespace prism
