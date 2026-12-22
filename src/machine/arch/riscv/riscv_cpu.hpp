#pragma once

// =============================================================================
// machine/arch/riscv/riscv_cpu.hpp — RISC-V RV64 `ArchCpu` Plugin
// =============================================================================
//
// Concrete `ArchCpu` implementation encapsulating all RISC-V architectural
// cold-path state for a single guest CPU (hart):
//   - `IsaConfig` profile, `CsrBank`, `Mmu` (Sv39/Sv48/Sv57 + PMP + watchpoints),
//     `Translator` (RV64GC + Bitmanip + Zicboz/Zicbom/Sstc/AIA), and C-ABI
//     `RuntimeEnv` / `RuntimeHelperTable`.
//   - Instruction-fetch translation with `0x...FFE` straddle handling, SMP
//     code-page marking order, and `TbSpecFlags` specialization.
//   - RISC-V GDB register layout (`x0..x31`, `pc`, `f0..f31`, `priv`, CSRs)
//     and Target XML generation delegated to `riscv_gdb.{hpp,cpp}` (including
//     heterogeneous E51/U54 schema sharing).
//   - Lock-free WFI wake bitmask encoding (`kRiscvWfiWake*`) shared with
//     RISC-V boards (`VirtBoard`, `SifiveUBoard`).
// =============================================================================

#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "core/arch/riscv/csr.hpp"
#include "core/arch/riscv/isa_config.hpp"
#include "core/arch/riscv/mmu.hpp"
#include "core/arch/riscv/runtime_helpers.hpp"
#include "core/types.hpp"
#include "jit/frontend/riscv/translator.hpp"
#include "machine/arch/riscv/riscv_gdb.hpp"
#include "machine/arch_cpu.hpp"

namespace prism {

class AddressSpace;
class ImsicCsrTarget;
class SoftTlb;

// Opaque WFI wake bitmask bits exchanged between `RiscvCpu::SnapshotWfiWakeMask`
// and RISC-V `PlatformBoard::HasPendingWfiIrq` (lock-free board atomic checks).
inline constexpr uint64_t kRiscvWfiWakeMsip = uint64_t{1} << 0;
inline constexpr uint64_t kRiscvWfiWakeMtip = uint64_t{1} << 1;
inline constexpr uint64_t kRiscvWfiWakeMeip = uint64_t{1} << 2;
inline constexpr uint64_t kRiscvWfiWakeSeip = uint64_t{1} << 3;

// Concrete RISC-V RV64 implementation of `ArchCpu`.
class RiscvCpu final : public ArchCpu {
 public:
  RiscvCpu(const IsaConfig& isa, AddressSpace& bus, SoftTlb& tlb,
           std::function<void(uint64_t)> on_code_page_write, bool smp_mode,
           std::function<uint64_t()> mtime_source = {}, ImsicCsrTarget* imsic_target = nullptr);

  ~RiscvCpu() override = default;

  // Direct RISC-V component accessors for RISC-V boards and unit tests.
  CsrBank& Csrs() noexcept { return csrs_; }
  const CsrBank& Csrs() const noexcept { return csrs_; }
  Mmu& MmuDev() noexcept { return mmu_; }
  const Mmu& MmuDev() const noexcept { return mmu_; }
  Translator& TranslatorDev() noexcept { return translator_; }
  const Translator& TranslatorDev() const noexcept { return translator_; }
  RuntimeEnv& Env() noexcept { return env_; }
  const RuntimeEnv& Env() const noexcept { return env_; }
  const IsaConfig& Isa() const noexcept { return isa_; }

  // `ArchCpu` overrides.
  GuestArch Arch() const noexcept override { return GuestArch::RISCV64; }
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
  void FlushAllTlb(CpuContext& ctx) override;
  void SetGdbWatchpoints(const std::vector<Watchpoint>* watchpoints) override;
  void SetSuppressWatchpointsOnce(bool suppress) noexcept override;
  WatchpointHit LastWatchpointHit() const noexcept override { return env_.gdb_watch_info; }

  void ConfigureGdbSchema(const ArchCpu& primary_cpu) override;
  std::unordered_map<std::string, std::string> BuildGdbTargetXmlMap() const override;
  uint32_t GdbCoreRegCount() const noexcept override { return kGdbRegCountCore; }
  size_t GdbCoreRegByteSize(uint32_t /*regnum*/) const noexcept override { return 8U; }
  uint32_t GdbPcRegNum() const noexcept override { return kGdbRegPc; }
  bool ReadGdbReg(const CpuContext& ctx, uint32_t regnum, std::vector<uint8_t>& out) const override;
  bool WriteGdbReg(CpuContext& ctx, uint32_t regnum, std::span<const uint8_t> data) override;
  bool DebugReadMemory(const CpuContext& ctx, Addr vaddr, size_t len,
                       std::vector<uint8_t>& out) const override;
  bool DebugWriteMemory(const CpuContext& ctx, Addr vaddr, std::span<const uint8_t> data) override;
  std::string FormatThreadExtraInfo(const CpuContext& ctx) const override;

 private:
  void RebuildGdbCsrList(const CsrBank& schema_csrs);

  IsaConfig isa_;
  RuntimeHelperTable helpers_;
  AddressSpace& bus_;
  CsrBank csrs_;
  RuntimeEnv env_{};
  Translator translator_;
  Mmu mmu_;

  // Shared GDB schema metadata (matches this CPU's own `isa_`/`csrs_` by
  // default, or the board's primary application CPU on heterogeneous boards
  // like FU540 E51/U54 so `info all-registers` returns 0 for unavailable regs).
  IsaConfig gdb_schema_isa_;
  std::vector<GdbCsrEntry> gdb_csr_list_;
  std::unordered_set<uint16_t> gdb_csr_addrs_;
};

// Polls an optional RISC-V HTIF `tohost` DRAM cell using acquire semantics
// (or `memcpy` if unaligned). Returns `true` and sets `exit_code_out` once a
// non-zero exit command is observed.
bool PollRiscvHtifTohost(const AddressSpace& bus, std::optional<Addr> tohost_addr,
                         int& exit_code_out) noexcept;

// Validates a RISC-V `--isa` profile string (falling back to
// `kDefaultRiscv64Isa` when empty) and rejects any unimplemented extensions.
Status ValidateRiscvIsaProfile(std::string_view isa_str);

}  // namespace prism
