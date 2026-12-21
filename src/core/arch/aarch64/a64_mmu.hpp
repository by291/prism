#pragma once

// =============================================================================
// core/arch/aarch64/a64_mmu.hpp — AArch64 Stage-1 MMU, 4-Bank SoftTLB & Atomics
// =============================================================================
//
// Bridges `WalkVmsa64Stage1`, `SoftTlb`, and `AddressSpace` for an AArch64 CPU:
//   - Maps AArch64 privilege & PAN cleanly onto `SoftTlb`'s 4 banks:
//       * `SCTLR_EL1.M == 0`         -> `TlbBank::BARE` (bare identity)
//       * `EL == 0`                  -> `TlbBank::USER`
//       * `EL == 1 && PAN == 1`      -> `TlbBank::KERNEL`
//       * `EL == 1 && PAN == 0`      -> `TlbBank::KERNEL_USER_ACCESS`
//   - Never caches `MAIR_EL1` Device pages or non-DRAM pages in `SoftTlb`, and
//     always installs canonical untagged VAs into `SoftTlb` so `TLBI VAE1` and
//     tagged-VA `FAR_EL1` remain exact.
//   - Tracks `has_block_tlb_entry_` so `TLBI VAE1`/`VAAE1` never leaves stale
//     4 KiB sub-page slots behind from L1/L2 block descriptors.
//   - Implements aligned/unaligned/cross-page loads & stores, `LDTR`/`STTR`,
//     `DC ZVA` (64-byte zero), `AT` (`PAR_EL1`), `TLBI`, exclusive monitor
//     (`LDXR`/`STXR`/`LDXP`/`STXP`), and `FEAT_LSE` atomics (`CAS`/`CASP`/
//     `SWP`/`LDADD`..`LDUMIN`).
// =============================================================================

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <mutex>
#include <vector>

#include "core/arch/aarch64/a64_defs.hpp"
#include "core/arch/aarch64/a64_page_table_walker.hpp"
#include "core/arch/aarch64/a64_sysregs.hpp"
#include "core/cpu/cpu_state.hpp"
#include "core/cpu/exclusive_reservation.hpp"
#include "core/cpu/watchpoint.hpp"
#include "core/mmu/block_range_filter.hpp"
#include "core/mmu/soft_tlb.hpp"
#include "core/types.hpp"

namespace prism {

class AddressSpace;

// `FEAT_LSE` atomic read-modify-write operations.
enum class A64LseOp : uint8_t {
  ADD = 0,
  CLR = 1,
  EOR = 2,
  SET = 3,
  SMAX = 4,
  SMIN = 5,
  UMAX = 6,
  UMIN = 7,
  SWP = 8,
};

// Result of an AArch64 Stage-1 instruction-fetch translation.
struct A64FetchTranslation {
  bool ok = false;
  Addr paddr = 0ULL;
  bool is_global = false;
  bool is_superpage = false;
  uint8_t superpage_shift = 0U;  // Exact block shift (`21`, `30`, etc.), or `0` for 4 KiB.
  TrapCause trap{};
};

// Per-CPU AArch64 Stage-1 MMU and atomic memory access unit.
class A64Mmu {
 public:
  A64Mmu(AddressSpace& bus, SoftTlb& tlb, std::function<void(uint64_t)> on_code_page_write = {},
         bool smp_mode = false);

  // Resets TLB state, block filters, and cached exclusive monitor metadata.
  void Reset() noexcept;

  // Selects the active `SoftTlb` bank matching `(SCTLR_EL1.M, EL, PAN)` and
  // updates `cpu.tlb_ptr` in O(1).
  void SyncActiveTlb(CpuState& cpu, const A64SysRegBank& sysregs) noexcept;

  // TLB invalidation primitives invoked by `MSR` change flags and `TLBI` ops.
  void FlushAllTlb() noexcept;
  void FlushPagedTlb() noexcept;
  void FlushNonGlobalTlb() noexcept;
  // Invalidates only low-half (`TTBR0_EL1`, `bit[55] == 0`) non-global SoftTLB
  // entries and resets low-half block tracking, preserving high-half `TTBR1_EL1`
  // kernel entries even under KPTI.
  void FlushTtbr0Tlb() noexcept;
  // Invalidates `vaddr` across active granule (`1 / 4 / 16` 4 KiB slots),
  // upgrading to `FlushPagedTlb()` if any L1/L2 block descriptor was cached.
  // Returns `true` when `page_shift > 12` (16K/64K granule) or full flush occurred.
  bool FlushVaddrTlb(Addr vaddr, const A64SysRegBank& sysregs) noexcept;

  // Host GDB watchpoint integration (identical contract to RV64 `Mmu`).
  void SetWatchpoints(const std::vector<Watchpoint>* watchpoints) noexcept {
    watchpoints_ = watchpoints;
  }
  void SetSuppressWatchpointsOnce(bool suppress) noexcept { suppress_watchpoints_once_ = suppress; }

  // Validates 4-byte PC alignment, Stage-1 execute translation/permissions, and
  // physical mapping WITHOUT mutating page-table state, installing SoftTLB
  // slots, or raising traps. Used so `PC_ALIGN` / `INSN_ABORT` take priority
  // over `Active-pending` Software Step and `DBGBVR` execution breakpoints.
  [[nodiscard]] bool ValidateFetchAccess(const CpuState& cpu, const A64SysRegBank& sysregs,
                                         Addr pc) const noexcept;

  // Translates a 4-byte-aligned instruction fetch at `vaddr`.
  A64FetchTranslation TranslateFetch(const CpuState& cpu, const A64SysRegBank& sysregs,
                                     Addr vaddr) noexcept;

  // Translates and reads a 32-bit A64 instruction word without mutating `cpu`.
  // Returns `false` and fills `fault_out` on alignment, translation, permission,
  // or external bus fetch abort.
  bool FetchInsn(const CpuState& cpu, const A64SysRegBank& sysregs, Addr vaddr, uint32_t& insn_out,
                 TrapCause& fault_out) noexcept;

  // Reads/writes a guest data value (`1`, `2`, `4`, or `8` bytes). Populates
  // `cpu.trap_pending`/`cpu.pending_trap` on fault or `watch_hit_out` on GDB hit.
  bool Load(CpuState& cpu, const A64SysRegBank& sysregs, Addr vaddr, MemWidth width,
            uint64_t& val_out, bool unprivileged = false, bool require_aligned = false,
            WatchpointHit* watch_hit_out = nullptr) noexcept;

  bool Store(CpuState& cpu, const A64SysRegBank& sysregs, Addr vaddr, MemWidth width, uint64_t val,
             bool unprivileged = false, bool require_aligned = false,
             WatchpointHit* watch_hit_out = nullptr) noexcept;

  // Raw byte-range load/store (used by 128-bit FP/ASIMD `LDR Q`/`STR Q` and
  // structure loads/stores `LD1..LD4`/`ST1..ST4`). Translates all touched pages
  // before mutating memory so mid-access faults are 100% precise.
  bool LoadBytes(CpuState& cpu, const A64SysRegBank& sysregs, Addr vaddr, uint8_t* dst, size_t len,
                 bool require_aligned = false, WatchpointHit* watch_hit_out = nullptr) noexcept;

  bool StoreBytes(CpuState& cpu, const A64SysRegBank& sysregs, Addr vaddr, const uint8_t* src,
                  size_t len, bool require_aligned = false,
                  WatchpointHit* watch_hit_out = nullptr) noexcept;

  // Executes `DC ZVA` (zeroes the 64-byte aligned block containing `vaddr`).
  // Raises Alignment Fault (`DFSC = 0x21`) if target maps to Device memory.
  bool DcZva(CpuState& cpu, const A64SysRegBank& sysregs, Addr vaddr,
             WatchpointHit* watch_hit_out = nullptr) noexcept;

  // Executes `AT S1E1R/W` / `AT S1E0R/W`, updating `sysregs.SetParEl1(...)`.
  void ExecuteAt(const CpuState& cpu, A64SysRegBank& sysregs, Addr vaddr, bool is_write,
                 bool el0_stage1) noexcept;

  // Exclusive monitor (`LDXR`/`LDAXR`/`LDXP`/`LDAXP` and `STXR`/`STLXR`/`STXP`/`STLXP`).
  // `size` is `1`, `2`, `4`, `8`, or `16` bytes (pair).
  bool LoadExclusive(CpuState& cpu, const A64SysRegBank& sysregs, Addr vaddr, uint8_t size,
                     uint64_t& lo_out, uint64_t& hi_out, std::mutex* mmio_amo_mutex,
                     WatchpointHit* watch_hit_out = nullptr) noexcept;

  // Returns `true` if no fault occurred; writes `status_out` = `0` (success) or `1` (failed).
  bool StoreExclusive(CpuState& cpu, const A64SysRegBank& sysregs, Addr vaddr, uint8_t size,
                      uint64_t lo_val, uint64_t hi_val, uint64_t& status_out,
                      std::mutex* mmio_amo_mutex, WatchpointHit* watch_hit_out = nullptr) noexcept;

  // Clears the local exclusive monitor (`CLREX` / CPU reset).
  void ClearExclusive(CpuState& cpu) noexcept;

  // Read-only view of the local exclusive monitor metadata (for tests/diagnostics).
  [[nodiscard]] const ExclusiveReservation& Reservation() const noexcept { return reservation_; }

  // `FEAT_LSE` atomic RMW (`LDADD*`/`SWP*`, `size` in `{1, 2, 4, 8}`).
  bool AtomicLseRmw(CpuState& cpu, const A64SysRegBank& sysregs, Addr vaddr, uint8_t size,
                    A64LseOp op, uint64_t operand, uint64_t& old_val_out,
                    std::mutex* mmio_amo_mutex, WatchpointHit* watch_hit_out = nullptr) noexcept;

  // `FEAT_LSE` Compare-And-Swap (`CAS` for `size` in `{1, 2, 4, 8}`, `CASP` for `size == 16`).
  bool AtomicLseCas(CpuState& cpu, const A64SysRegBank& sysregs, Addr vaddr, uint8_t size,
                    uint64_t expected_lo, uint64_t expected_hi, uint64_t desired_lo,
                    uint64_t desired_hi, uint64_t& old_lo_out, uint64_t& old_hi_out,
                    std::mutex* mmio_amo_mutex, WatchpointHit* watch_hit_out = nullptr) noexcept;

  // Side-effect-free debug memory read/write for GDB stub inspection.
  bool DebugRead(const CpuState& cpu, const A64SysRegBank& sysregs, Addr vaddr, uint8_t* dst,
                 size_t len) const noexcept;
  bool DebugWrite(const CpuState& cpu, const A64SysRegBank& sysregs, Addr vaddr, const uint8_t* src,
                  size_t len) noexcept;

 private:
  TlbBank SelectBank(const CpuState& cpu, const A64SysRegBank& sysregs) const noexcept;
  A64WalkConfig MakeWalkConfig(const CpuState& cpu, const A64SysRegBank& sysregs, bool unprivileged,
                               bool is_cache_maint = false) const noexcept;
  bool TranslateDataBytePage(const CpuState& cpu, const A64SysRegBank& sysregs, Addr vaddr,
                             A64AccessType access, bool unprivileged, bool is_cache_maint,
                             bool allow_tlb_install, A64WalkResult& out) noexcept;
  // O(1) SoftTLB fast path for aligned DRAM atomics/exclusives. Returns `true`
  // iff every requested permission tag (`read_tag` / `write_tag`) hits the
  // active bank, populating `host_ptr_out` (and optional `paddr_out`).
  bool TrySoftTlbDramHostPtr(const CpuState& cpu, const A64SysRegBank& sysregs, Addr vaddr,
                             bool need_read, bool need_write, uint8_t*& host_ptr_out,
                             Addr* paddr_out = nullptr) noexcept;
  [[nodiscard]] bool IsPageWatchedForData(Addr vaddr, uint8_t el,
                                          const A64SysRegBank& sysregs) const noexcept;
  bool CheckWatchpoint(const A64SysRegBank& sysregs, Addr vaddr, size_t len, bool is_read,
                       bool is_write, WatchpointHit* watch_hit_out) noexcept;
  bool CheckGuestDataWatchpoint(CpuState& cpu, const A64SysRegBank& sysregs, Addr vaddr,
                                size_t size, bool is_read, bool is_write,
                                bool iss_wnr) const noexcept;
  void RaiseDataFault(CpuState& cpu, const A64WalkResult& walk, Addr raw_vaddr) const noexcept;
  void RaiseAlignmentFault(CpuState& cpu, Addr raw_vaddr, bool is_write,
                           bool is_cache_maint = false) const noexcept;
  void NotifyCodePageWrite(Addr paddr) const noexcept;

  AddressSpace& bus_;
  SoftTlb& tlb_;
  std::function<void(uint64_t)> on_code_page_write_;
  // Per-TTBR-half block/superpage range filters (`bit[55] == 0` vs `1`) so
  // single-VA `TLBI VAE1IS` on 4 KiB `vmalloc`/`fixmap`/user pages stays O(1)
  // even while Linux maps kernel RAM & text with 2 MiB / 1 GiB blocks.
  BlockRangeFilter block_filter_lo_{};
  BlockRangeFilter block_filter_hi_{};
  ExclusiveReservation reservation_{};

  const std::vector<Watchpoint>* watchpoints_ = nullptr;
  bool suppress_watchpoints_once_ = false;
};

}  // namespace prism
