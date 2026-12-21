#pragma once

// =============================================================================
// machine/arch/aarch64/aarch64_cpu.hpp — AArch64 (ARMv8-A) `ArchCpu` Plugin
// =============================================================================
//
// Concrete `ArchCpu` implementation encapsulating all AArch64 cold-path state
// for a single guest CPU:
//   - `A64SysRegBank`, `A64Mmu` (VMSAv8-64 Stage-1 + 4-bank `SoftTlb` +
//     exclusives & `FEAT_LSE`), `A64Translator`, and `A64RuntimeEnv` /
//     `A64HelperTable`.
//   - TBI-canonicalized, 4-byte-aligned instruction fetch translation & live
//     `A64TbSpecFlags` specialization (`PrepareTbFetch` / `TranslateBlock`).
//   - EL1/EL0 exception delivery, board-driven IRQ injection, Generic Timer
//     deadline reporting, and optional PSCI / GICv3 callbacks.
//   - AArch64 GDB Target XML and register serialization (`0..86` delegated to
//     `a64_gdb.{hpp,cpp}`: `X0..X30`, `SP`, `PC`, 32-bit `CPSR`, `V0..V31`,
//     `FPSR`, `FPCR`, and EL1/EL0 debugging system registers).
// =============================================================================

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "core/arch/aarch64/a64_defs.hpp"
#include "core/arch/aarch64/a64_gic_interface.hpp"
#include "core/arch/aarch64/a64_mmu.hpp"
#include "core/arch/aarch64/a64_runtime_helpers.hpp"
#include "core/arch/aarch64/a64_sysregs.hpp"
#include "core/types.hpp"
#include "jit/frontend/aarch64/a64_translator.hpp"
#include "machine/arch/aarch64/a64_gdb.hpp"
#include "machine/arch_cpu.hpp"

namespace prism {

class AddressSpace;
class SoftTlb;

// Concrete AArch64 (ARMv8.0-A + LSE + PAN + CRC32) implementation of `ArchCpu`.
class Aarch64Cpu final : public ArchCpu {
 public:
  // AArch64 GDB register number aliases (canonical definitions in `a64_gdb.hpp`).
  static constexpr uint32_t kGdbRegCountCore = kA64GdbRegCountCore;
  static constexpr uint32_t kGdbRegSp = kA64GdbRegSp;
  static constexpr uint32_t kGdbRegPc = kA64GdbRegPc;
  static constexpr uint32_t kGdbRegCpsr = kA64GdbRegCpsr;
  static constexpr uint32_t kGdbRegV0 = kA64GdbRegV0;
  static constexpr uint32_t kGdbRegFpsr = kA64GdbRegFpsr;
  static constexpr uint32_t kGdbRegFpcr = kA64GdbRegFpcr;
  static constexpr uint32_t kGdbRegSysBase = kA64GdbRegSysBase;
  static constexpr uint32_t kGdbRegSysCount = kA64GdbRegSysCount;

  Aarch64Cpu(AddressSpace& bus, SoftTlb& tlb, uint32_t cpu_id,
             std::function<void(uint64_t)> on_code_page_write = {}, bool smp_mode = false,
             std::function<uint64_t()> counter_source = {},
             A64GicSysRegTarget* gic_target = nullptr,
             std::function<bool(CpuState&, uint32_t imm16, bool is_smc)> psci_handler = {});

  ~Aarch64Cpu() override = default;

  // Direct AArch64 component accessors for boards and unit tests.
  A64SysRegBank& SysRegs() noexcept { return sysregs_; }
  const A64SysRegBank& SysRegs() const noexcept { return sysregs_; }
  A64Mmu& MmuDev() noexcept { return mmu_; }
  const A64Mmu& MmuDev() const noexcept { return mmu_; }
  A64Translator& TranslatorDev() noexcept { return translator_; }
  const A64Translator& TranslatorDev() const noexcept { return translator_; }
  A64RuntimeEnv& Env() noexcept { return env_; }
  const A64RuntimeEnv& Env() const noexcept { return env_; }

  // Board-driven IRQ/FIQ line control (used by GICv3 in Project 3 and tests).
  void SetPendingIrq(bool pending) noexcept {
    pending_irq_.store(pending, std::memory_order_release);
  }
  void SetPendingFiq(bool pending) noexcept {
    pending_fiq_.store(pending, std::memory_order_release);
  }

  // Thread-safe PSCI power-state transitions (`CPU_ON` / `CPU_OFF`):
  // `RequestPowerOn` may be called from a sibling CPU thread and atomically
  // hands off `{entry_pc, context_id}` for the target CPU to apply on its own thread.
  bool RequestPowerOn(Addr entry_pc, uint64_t context_id) noexcept;
  void RequestPowerOff() noexcept;

  // `ArchCpu` overrides.
  GuestArch Arch() const noexcept override { return GuestArch::AARCH64; }
  uint8_t ActivePrivBank(const CpuState& cpu) const noexcept override;
  std::string_view PrivModeLabel(const CpuState& cpu) const noexcept override;
  uint32_t MaxTbInsns() const noexcept override { return translator_.MaxTbInsns(); }

  JitSlowPathHelpers SlowPathHelpers() const noexcept override {
    return helpers_.SlowPathHelpers();
  }
  const IrRuntimeHooks& IrHooks() const noexcept override;
  void BindRuntimeHooks(CpuContext& ctx, const CpuRuntimeHooks& hooks) override;

  bool HasExecTriggerOnPage(const CpuState& cpu, Addr pc) const noexcept override;
  bool CheckAndDeliverExecTrigger(CpuContext& ctx, bool trace_trap,
                                  spdlog::logger* logger) override;
  bool CheckAndDeliverPostInsnDebug(CpuContext& ctx, bool retired_without_trap, bool trace_trap,
                                    spdlog::logger* logger) override;
  TbFetchResult PrepareTbFetch(CpuContext& ctx, Addr pc, bool has_breakpoints, uint8_t isa_profile,
                               bool mark_before_lookup,
                               const std::function<void(CpuContext&, Addr)>& mark_code_page,
                               bool trace_trap, spdlog::logger* logger) override;
  IrBlock TranslateBlock(CpuContext& ctx, Addr pc, const std::unordered_set<Addr>* breakpoints,
                         uint32_t max_insns_override, uint32_t spec_flags) override;
  void DeliverPendingTrap(CpuContext& ctx, const TrapCause& trap, bool trace_trap,
                          spdlog::logger* logger) override;
  bool DeliverPendingIrq(CpuContext& ctx, bool trace_irq, spdlog::logger* logger) override;

  bool IsWfiRequested() const noexcept override { return env_.wfi_requested; }
  void ClearWfiRequested() noexcept override { env_.wfi_requested = false; }
  bool HasWfiWakeEvent() const noexcept override;
  uint64_t SnapshotWfiWakeMask(uint64_t& cpu_timer_deadline_out) const noexcept override;
  bool ComputeNextTimerDeadline(uint64_t timer_now, uint64_t board_timer_cmp,
                                bool board_timer_cmp_valid,
                                uint64_t& next_deadline_out) const noexcept override;

  void ResetToBoot(CpuContext& ctx, const CpuBootParams& boot, bool is_warm_reboot) override;
  bool IsPoweredOff() const noexcept override {
    return powered_off_.load(std::memory_order_acquire);
  }
  void SetPoweredOff(bool powered_off) noexcept override {
    powered_off_.store(powered_off, std::memory_order_release);
  }
  bool HasPendingPowerOn() const noexcept override {
    return pending_power_on_.load(std::memory_order_acquire);
  }
  bool ConsumePendingPowerOn(CpuContext& ctx) override;
  void FlushAllTlb(CpuContext& ctx) override;
  void FlushTlbLocal(CpuContext& ctx, uint8_t scope, Addr vaddr, bool asid_scoped) override;
  void SetGdbWatchpoints(const std::vector<Watchpoint>* watchpoints) override;
  void SetSuppressWatchpointsOnce(bool suppress) noexcept override;
  bool IsSuppressWatchpointsOnce() const noexcept override { return suppress_watchpoints_once_; }
  WatchpointHit LastWatchpointHit() const noexcept override { return env_.gdb_watch_info; }
  void SetLastWatchpointHit(WatchpointHit hit) noexcept { env_.gdb_watch_info = hit; }
  const std::vector<Watchpoint>* GdbWatchpoints() const noexcept { return gdb_watchpoints_; }
  bool HandleHypercall(CpuState& cpu, uint32_t imm16, bool is_smc) override {
    return env_.psci_handler ? env_.psci_handler(cpu, imm16, is_smc) : false;
  }

  std::unordered_map<std::string, std::string> BuildGdbTargetXmlMap() const override;
  uint32_t GdbCoreRegCount() const noexcept override { return kA64GdbRegCountCore; }
  size_t GdbCoreRegByteSize(uint32_t regnum) const noexcept override {
    return A64GdbCoreRegByteSize(regnum);
  }
  uint32_t GdbPcRegNum() const noexcept override { return kA64GdbRegPc; }
  bool ReadGdbReg(const CpuContext& ctx, uint32_t regnum, std::vector<uint8_t>& out) const override;
  bool WriteGdbReg(CpuContext& ctx, uint32_t regnum, std::span<const uint8_t> data) override;
  bool DebugReadMemory(const CpuContext& ctx, Addr vaddr, size_t len,
                       std::vector<uint8_t>& out) const override;
  bool DebugWriteMemory(const CpuContext& ctx, Addr vaddr, std::span<const uint8_t> data) override;
  std::string FormatThreadExtraInfo(const CpuContext& ctx) const override;

 private:
  A64HelperTable helpers_;
  AddressSpace& bus_;
  A64SysRegBank sysregs_;
  A64RuntimeEnv env_{};
  A64Translator translator_;
  A64Mmu mmu_;

  std::atomic<bool> pending_irq_{false};
  std::atomic<bool> pending_fiq_{false};

  // PSCI secondary-CPU power state & lock-free handoff slot.
  std::atomic<bool> powered_off_{false};
  std::atomic<bool> pending_power_on_{false};
  Addr pending_start_pc_ = 0ULL;
  uint64_t pending_context_id_ = 0ULL;

  // Cached GDB watchpoint configuration mirrored for hardware-accelerated engines.
  const std::vector<Watchpoint>* gdb_watchpoints_ = nullptr;
  bool suppress_watchpoints_once_ = false;

  // Per-step Software Step snapshot captured in `CheckAndDeliverExecTrigger`
  // when `MDSCR_EL1.SS == 1`, debug exceptions are enabled, and
  // `PSTATE.SS == 1` (`Active-not-pending`).
  bool pre_step_ss_active_not_pending_ = false;
};

}  // namespace prism
