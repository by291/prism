#pragma once

// =============================================================================
// machine/arch/x86_64/x86_cpu.hpp — x86_64 (IA-32e) `ArchCpu` Plugin
// =============================================================================
//
// Concrete `ArchCpu` implementation encapsulating all x86_64 cold-path state
// for a single guest vCPU:
//   - `X86SysRegBank`, `X86Mmu` (4-level paging + 4-bank `SoftTlb` + atomics),
//     `X86Translator`, and `X86RuntimeEnv` / `X86HelperTable`.
//   - Variable-length instruction-fetch translation with exact cross-page
//     straddle detection (`PrepareTbFetch` / `TranslateBlock`). Only when an
//     instruction starting in `[0xFF1..0xFFF]` decodes as `NEED_MORE_BYTES`
//     does `PrepareTbFetch` translate the next page, mark both pages for SMC
//     tracking, set `phys_page1`, and pack `kTbSpecFlagStraddle`.
//   - IDT64 trap delivery, triple-fault halt, LAPIC NMI/IRQ delegation, `HLT`
//     wake/timer deadline hooks, and thread-safe AP `WAIT_FOR_SIPI` startup.
//   - Canonical `i386:x86-64` GDB Target XML (`target.xml` + 4 feature annexes),
//     full register serialization (`0..70` delegated to `x86_gdb.{hpp,cpp}`),
//     and atomic side-effect-free debug memory inspection.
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

#include "core/arch/x86_64/x86_apic_interface.hpp"
#include "core/arch/x86_64/x86_defs.hpp"
#include "core/arch/x86_64/x86_mmu.hpp"
#include "core/arch/x86_64/x86_runtime_helpers.hpp"
#include "core/arch/x86_64/x86_sysregs.hpp"
#include "core/types.hpp"
#include "jit/frontend/x86_64/x86_translator.hpp"
#include "machine/arch/x86_64/x86_gdb.hpp"
#include "machine/arch_cpu.hpp"

namespace prism {

class AddressSpace;
class IoPortSpace;
class SoftTlb;

// Concrete x86_64 (IA-32e Long Mode + Real Mode reset/SIPI) `ArchCpu` plugin.
class X86Cpu final : public ArchCpu {
 public:
  X86Cpu(AddressSpace& bus, SoftTlb& tlb, uint32_t cpu_id, IoPortSpace* io_ports = nullptr,
         std::function<void(uint64_t)> on_code_page_write = {}, bool smp_mode = false,
         std::function<uint64_t()> tsc_source = {}, X86ApicTarget* apic_target = nullptr,
         uint32_t num_cpus = 1U);

  ~X86Cpu() override = default;

  // Direct x86_64 component accessors for boards and unit tests.
  X86SysRegBank& SysRegs() noexcept { return sysregs_; }
  const X86SysRegBank& SysRegs() const noexcept { return sysregs_; }
  X86Mmu& MmuDev() noexcept { return mmu_; }
  const X86Mmu& MmuDev() const noexcept { return mmu_; }
  X86Translator& TranslatorDev() noexcept { return translator_; }
  const X86Translator& TranslatorDev() const noexcept { return translator_; }
  X86RuntimeEnv& Env() noexcept { return env_; }
  const X86RuntimeEnv& Env() const noexcept { return env_; }

  // Thread-safe INIT and Startup IPI (SIPI) handoff for SMP bring-up and AP
  // re-INIT. `RequestInit` never mutates non-atomic `CpuState` fields; the
  // owning AP thread performs the architectural Real Mode reset inside
  // `ConsumePendingPowerOn`. `RequestSipi` atomically accepts both `kPowerOff`
  // and `kPowerInitPending` so a SIPI closely following INIT is never dropped.
  void RequestInit() noexcept;
  bool RequestSipi(uint8_t vector) noexcept;
  bool IsTripleFaulted() const noexcept { return triple_faulted_; }

  // `ArchCpu` overrides.
  GuestArch Arch() const noexcept override { return GuestArch::X86_64; }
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
  void SetGuestDebugSingleStep(bool active) noexcept override;
  bool CheckAndDeliverPostInsnDebug(CpuContext& ctx, bool retired_without_trap, bool trace_trap,
                                    spdlog::logger* logger) override;
  bool NeedsPostAccessDebugReplay(const CpuState& cpu) const noexcept override;
  TbFetchResult PrepareTbFetch(CpuContext& ctx, Addr pc, bool has_breakpoints, uint8_t isa_profile,
                               bool mark_before_lookup,
                               const std::function<void(CpuContext&, Addr)>& mark_code_page,
                               bool trace_trap, spdlog::logger* logger) override;
  IrBlock TranslateBlock(CpuContext& ctx, Addr pc, const std::unordered_set<Addr>* breakpoints,
                         uint32_t max_insns_override, uint32_t spec_flags) override;
  void DeliverPendingTrap(CpuContext& ctx, const TrapCause& trap, bool trace_trap,
                          spdlog::logger* logger) override;
  bool DeliverPendingIrq(CpuContext& ctx, bool trace_irq, spdlog::logger* logger) override;

  bool IsWfiRequested() const noexcept override { return env_.hlt_requested; }
  void ClearWfiRequested() noexcept override { env_.hlt_requested = false; }
  bool HasWfiWakeEvent() const noexcept override;
  uint64_t SnapshotWfiWakeMask(uint64_t& cpu_timer_deadline_out) const noexcept override;
  bool ComputeNextTimerDeadline(uint64_t timer_now, uint64_t board_timer_cmp,
                                bool board_timer_cmp_valid,
                                uint64_t& next_deadline_out) const noexcept override;

  void ResetToBoot(CpuContext& ctx, const CpuBootParams& boot, bool is_warm_reboot) override;
  bool IsPoweredOff() const noexcept override {
    return power_state_.load(std::memory_order_acquire) != kPowerRunning;
  }
  void SetPoweredOff(bool powered_off) noexcept override {
    power_state_.store(powered_off ? kPowerOff : kPowerRunning, std::memory_order_release);
  }
  bool HasPendingPowerOn() const noexcept override {
    return (power_state_.load(std::memory_order_acquire) & kPowerSipiPending) != 0U;
  }
  bool ConsumePendingPowerOn(CpuContext& ctx) override;
  void FlushAllTlb(CpuContext& ctx) override;
  void FlushTlbLocal(CpuContext& ctx, uint8_t scope, Addr vaddr, bool asid_scoped) override;
  void SetGdbWatchpoints(const std::vector<Watchpoint>* watchpoints) override;
  void SetSuppressWatchpointsOnce(bool suppress) noexcept override;
  bool IsSuppressWatchpointsOnce() const noexcept override { return suppress_watchpoints_once_; }
  bool GdbWatchpointPostAccess() const noexcept override { return true; }
  WatchpointHit LastWatchpointHit() const noexcept override { return env_.gdb_watch_info; }

  std::unordered_map<std::string, std::string> BuildGdbTargetXmlMap() const override;
  uint32_t GdbCoreRegCount() const noexcept override { return kX86GdbCoreRegCount; }
  size_t GdbCoreRegByteSize(uint32_t regnum) const noexcept override {
    return X86GdbCoreRegByteSize(regnum);
  }
  uint32_t GdbPcRegNum() const noexcept override { return kX86GdbRegRip; }
  bool ReadGdbReg(const CpuContext& ctx, uint32_t regnum, std::vector<uint8_t>& out) const override;
  bool WriteGdbReg(CpuContext& ctx, uint32_t regnum, std::span<const uint8_t> data) override;
  bool DebugReadMemory(const CpuContext& ctx, Addr vaddr, size_t len,
                       std::vector<uint8_t>& out) const override;
  bool DebugWriteMemory(const CpuContext& ctx, Addr vaddr, std::span<const uint8_t> data) override;
  std::string FormatThreadExtraInfo(const CpuContext& ctx) const override;

 private:
  void ResetToRealModeLocal(CpuContext& ctx, uint16_t cs_selector);
  void ResetTransientDebugState() noexcept;

  X86HelperTable helpers_;
  AddressSpace& bus_;
  X86SysRegBank sysregs_;
  X86RuntimeEnv env_{};
  X86Translator translator_;
  X86Mmu mmu_;
  X86ApicTarget* apic_target_ = nullptr;

  // Packed AP `WAIT_FOR_SIPI` power state & atomic INIT/SIPI handoff:
  //   - `kPowerRunning` (0x000): online / executing
  //   - `kPowerOff` (0x100): parked in `WAIT_FOR_SIPI`
  //   - `kPowerSipiPending | vector` (0x200 | [7:0]): SIPI pending with vector
  //   - `kPowerInitPending` (0x400): INIT received; AP thread must reset to
  //     Real Mode and park in `kPowerOff` on its own loop iteration
  static constexpr uint32_t kPowerRunning = 0x000U;
  static constexpr uint32_t kPowerOff = 0x100U;
  static constexpr uint32_t kPowerSipiPending = 0x200U;
  static constexpr uint32_t kPowerInitPending = 0x400U;
  static constexpr uint32_t kPowerSipiVectorMask = 0xFFU;

  std::atomic<uint32_t> power_state_{kPowerRunning};
  bool triple_faulted_ = false;

  const std::vector<Watchpoint>* gdb_watchpoints_ = nullptr;
  bool suppress_watchpoints_once_ = false;

  // Per-step pre-instruction snapshots captured in `CheckAndDeliverExecTrigger`
  // and consumed in `CheckAndDeliverPostInsnDebug`.
  bool pre_step_tf_ = false;
  bool pre_step_rf_ = false;
  bool pre_step_mov_ss_shadow_ = false;
};

}  // namespace prism
