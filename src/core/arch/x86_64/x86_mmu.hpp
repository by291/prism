#pragma once

// =============================================================================
// core/arch/x86_64/x86_mmu.hpp — x86_64 MMU, Multi-Segment SoftTLB & Atomics
// =============================================================================
//
// Bridges `WalkX86PageTable`, `SoftTlb`, `BlockRangeFilter`, and multi-segment
// `AddressSpace` for an x86_64 vCPU:
//   - Maps x86_64 paging, privilege, and `SMAP` state onto `SoftTlb`'s 4 banks:
//       * `CR0.PG == 0`                  -> `TlbBank::MACHINE` (bare identity)
//       * `CPL == 3`                     -> `TlbBank::USER`
//       * `CPL < 3 && SMAP && !AC`       -> `TlbBank::SUPERVISOR`
//       * `CPL < 3 && (!SMAP || AC)`     -> `TlbBank::SUPERVISOR_SUM`
//     Switching `RFLAGS.AC` (`STAC`/`CLAC`) updates `cpu.tlb_ptr` in O(1)
//     without flushing cached entries.
//   - Multi-segment DRAM safety (Q35 split low + high RAM at `0x1'0000'0000+`):
//     NEVER recovers `paddr` via `host_ptr - bus_.DramHostPtr(DramBase(), 0)`.
//     `TranslateFetch` consults a small parallel per-bank `(vtag, paddr)` cache
//     populated alongside `SoftTlb`, while `SoftTlb` `write_tag` hits are
//     guaranteed non-code-page DRAM and misses pass the walked `paddr` directly
//     to `on_code_page_write_(paddr)`.
//   - Dirty-bit invariant: `SoftTlb::kTagWrite` is installed ONLY when
//     `walk.writable && walk.dirty && !bus_.IsCodePage(page_pa)` so a prior
//     `Load` never skips setting `PTE.D = 1` on the first `Store`.
//   - Precise cross-page faults: `Load`/`Store`/`LoadBytes`/`StoreBytes`
//     canonical-check and pre-validate ALL touched pages before mutating any
//     byte of guest memory or `A`/`D` bits.
//   - Fetch boundary safety: `FetchBytes` copies page 0 bytes first and only
//     attempts page 1 if `max_len` extends across the boundary, returning
//     `fetched_out` bytes without raising a premature page-1 fault.
// =============================================================================

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <mutex>
#include <vector>

#include "core/arch/x86_64/x86_defs.hpp"
#include "core/arch/x86_64/x86_page_table_walker.hpp"
#include "core/arch/x86_64/x86_sysregs.hpp"
#include "core/cpu/cpu_state.hpp"
#include "core/cpu/watchpoint.hpp"
#include "core/mmu/block_range_filter.hpp"
#include "core/mmu/soft_tlb.hpp"
#include "core/types.hpp"

namespace prism {

class AddressSpace;

// `LOCK`-prefixed atomic read-modify-write operations supported by `X86Mmu`.
// For `BTS`, `BTR`, and `BTC`, `operand` is the bit index masked modulo the
// access bit width (`size * 8 - 1`).
enum class X86AtomicOp : uint8_t {
  ADD,
  SUB,
  AND,
  OR,
  XOR,
  ADC,
  SBB,
  INC,
  DEC,
  NEG,
  NOT,
  BTS,
  BTR,
  BTC,
  XCHG,
  XADD,
};

// Result of an x86_64 instruction-fetch translation.
struct X86FetchTranslation {
  bool ok = false;
  Addr paddr = 0ULL;
  bool is_global = false;
  bool is_superpage = false;
  uint8_t superpage_shift = 0U;  // `21` / `30` for 2 MiB / 1 GiB leaves, or `0` for 4 KiB.
  TrapCause trap{};
};

// Per-CPU x86_64 MMU, TLB controller, and atomic memory access unit.
class X86Mmu {
 public:
  X86Mmu(AddressSpace& bus, SoftTlb& tlb, std::function<void(uint64_t)> on_code_page_write = {},
         bool smp_mode = false);

  // Selects the active `SoftTlb` bank matching `(CR0.PG, CPL, CR4.SMAP, AC)`
  // and updates `cpu.tlb_ptr` in O(1) without flushing entries.
  void SyncActiveTlb(CpuState& cpu, const X86SysRegBank& sysregs) noexcept;

  // TLB invalidation primitives for `CR0`/`CR3`/`CR4` writes and `INVLPG`.
  void FlushAllTlb() noexcept;
  void FlushPagedTlb() noexcept;
  void FlushNonGlobalTlb() noexcept;
  // Invalidates the 4 KiB slot containing `vaddr`, upgrading to `FlushPagedTlb`
  // only when `BlockRangeFilter` indicates a cached 2 MiB / 1 GiB block in the
  // same address half may contain `vaddr`. Non-canonical inputs are ignored.
  void Invlpg(Addr vaddr) noexcept;

  // Host GDB watchpoint & Guest `DR0..DR3` hardware debug integration.
  void SetWatchpoints(const std::vector<Watchpoint>* watchpoints) noexcept {
    watchpoints_ = watchpoints;
  }
  void SetSuppressWatchpointsOnce(bool suppress) noexcept { suppress_watchpoints_once_ = suppress; }
  [[nodiscard]] bool IsSuppressWatchpointsOnce() const noexcept {
    return suppress_watchpoints_once_;
  }
  void SetInGuestDebugStep(bool active) noexcept { in_guest_debug_step_ = active; }
  [[nodiscard]] bool IsInGuestDebugStep() const noexcept { return in_guest_debug_step_; }
  void SetSuppressGuestDataDb(bool suppress) noexcept { suppress_guest_data_db_ = suppress; }
  [[nodiscard]] bool HasPendingDataDb() const noexcept { return pending_data_db_mask_ != 0U; }
  [[nodiscard]] uint8_t ConsumePendingDataDbMask() noexcept {
    const uint8_t mask = pending_data_db_mask_;
    pending_data_db_mask_ = 0U;
    return mask;
  }
  void ResetDebugState() noexcept {
    in_guest_debug_step_ = false;
    suppress_guest_data_db_ = false;
    pending_data_db_mask_ = 0U;
  }

  // Side-effect-free instruction-fetch canonicality, page-table, and bus
  // mapping check (`update_ad = false`, no TLB install, no traps raised on
  // `cpu`) used to enforce `#PF`/`#GP` priority over `DR0..DR3` exec `#DB`.
  [[nodiscard]] bool ValidateFetchAccess(const CpuState& cpu, const X86SysRegBank& sysregs,
                                         Addr pc) const noexcept;

  // Translates an instruction fetch at `vaddr` (raises `#GP(0)` on non-canonical
  // linear addresses and `#PF` with `I = 1` on paging faults).
  X86FetchTranslation TranslateFetch(const CpuState& cpu, const X86SysRegBank& sysregs,
                                     Addr vaddr) noexcept;

  // Fetches up to `max_len` instruction bytes starting at `vaddr`.
  // Fails (`false` + `fault_out`) only if page 0 cannot be translated or read.
  // If `max_len` crosses onto a faulting subsequent page, returns `true` with
  // `fetched_out` equal to the bytes successfully fetched from earlier pages.
  bool FetchBytes(const CpuState& cpu, const X86SysRegBank& sysregs, Addr vaddr, uint8_t* dst,
                  size_t max_len, size_t& fetched_out, TrapCause& fault_out) noexcept;

  // Guest scalar data load/store (`1`, `2`, `4`, or `8` bytes). Populates
  // `cpu.trap_pending` / `cpu.pending_trap` on `#GP(0)`, `#SS(0)`, or `#PF`,
  // and `cpu.debug_exit_pending` / `wp_out` on GDB watchpoint hit.
  bool Load(CpuState& cpu, const X86SysRegBank& sysregs, Addr vaddr, MemWidth width,
            uint64_t& val_out, bool is_ss_seg = false, WatchpointHit* wp_out = nullptr) noexcept;

  bool Store(CpuState& cpu, const X86SysRegBank& sysregs, Addr vaddr, MemWidth width, uint64_t val,
             bool is_ss_seg = false, WatchpointHit* wp_out = nullptr) noexcept;

  // Arbitrary byte-range load/store (e.g., SSE/AVX `MOVDQU`, `FXSAVE`, string
  // ops). Validates canonicality and translates ALL touched pages before
  // mutating memory or `A`/`D` bits so mid-access faults are precise.
  bool LoadBytes(CpuState& cpu, const X86SysRegBank& sysregs, Addr vaddr, uint8_t* dst, size_t len,
                 bool is_ss_seg = false, WatchpointHit* wp_out = nullptr) noexcept;

  bool StoreBytes(CpuState& cpu, const X86SysRegBank& sysregs, Addr vaddr, const uint8_t* src,
                  size_t len, bool is_ss_seg = false, WatchpointHit* wp_out = nullptr) noexcept;

  // Read-only write-permission pre-validation (`update_ad = false`, no TLB
  // install, no guest mutation) used by sparse masked stores (`MASKMOV*`) to
  // raise canonical or write `#PF` (`err & 2 == 2`) before committing any byte.
  bool ValidateWriteByte(const CpuState& cpu, const X86SysRegBank& sysregs, Addr vaddr,
                         bool is_ss_seg, TrapCause& fault_out) noexcept;

  // Resolved single-page DRAM slice returned by `ResolveBulkDramPage` for
  // page-chunked bulk string operations (`REP MOVS` / `REP STOS`).
  struct BulkDramPage {
    uint8_t* host_ptr = nullptr;
    Addr paddr = 0ULL;
    size_t avail_bytes = 0U;
  };

  // Resolves a single-page host DRAM slice starting at `vaddr` with at least
  // `min_bytes` remaining in the 4 KiB page (`CR0.PG == 1` via SoftTLB or page
  // walk with `update_ad = true`, or `CR0.PG == 0`). Returns `false` without
  // raising a guest trap if watchpoints are active, `min_bytes` crosses the
  // page boundary, linear/page translation faults, or the target is MMIO/LAPIC.
  bool ResolveBulkDramPage(const CpuState& cpu, const X86SysRegBank& sysregs, Addr vaddr,
                           size_t min_bytes, bool is_write, bool is_ss_seg,
                           BulkDramPage& out) noexcept;

  // Invokes self-modifying-code invalidation once per destination physical page
  // written through `ResolveBulkDramPage`.
  void NotifyBulkWritePage(Addr paddr) const noexcept;

  // `LOCK` read-modify-write for `size` in `{1, 2, 4, 8}`. Returns both the
  // pre-operation `old_val_out` and post-operation `new_val_out` (zero-extended
  // to `size` bytes) so callers can feed lazy `RFLAGS` directly.
  // Uses `std::atomic_ref` CAS on aligned single-page DRAM and `mmio_amo_mutex`
  // on unaligned, split-lock cross-page, or MMIO targets.
  bool AtomicRmw(CpuState& cpu, const X86SysRegBank& sysregs, Addr vaddr, uint8_t size,
                 X86AtomicOp op, uint64_t operand, bool carry_in, uint64_t& old_val_out,
                 uint64_t& new_val_out, std::mutex* mmio_amo_mutex = nullptr,
                 bool is_ss_seg = false, WatchpointHit* wp_out = nullptr) noexcept;

  // `LOCK CMPXCHG` for `size` in `{1, 2, 4, 8}`. Always sets `old_val_out` to
  // the observed memory value and `matched_out` to whether the exchange wrote.
  bool AtomicCmpxchg(CpuState& cpu, const X86SysRegBank& sysregs, Addr vaddr, uint8_t size,
                     uint64_t expected, uint64_t desired, uint64_t& old_val_out, bool& matched_out,
                     std::mutex* mmio_amo_mutex = nullptr, bool is_ss_seg = false,
                     WatchpointHit* wp_out = nullptr) noexcept;

  // `LOCK CMPXCHG16B`: enforces canonicality (`#GP`/`#SS`) and 16-byte
  // alignment (`#GP(0)` if `(vaddr & 0xF) != 0`). Uses `std::atomic_ref<uint64_t>`
  // under `mmio_amo_mutex` for DRAM and `ReadPhys`/`WritePhys` for MMIO.
  bool AtomicCmpxchg16b(CpuState& cpu, const X86SysRegBank& sysregs, Addr vaddr,
                        uint64_t expected_lo, uint64_t expected_hi, uint64_t desired_lo,
                        uint64_t desired_hi, uint64_t& old_lo_out, uint64_t& old_hi_out,
                        bool& matched_out, std::mutex* mmio_amo_mutex = nullptr,
                        bool is_ss_seg = false, WatchpointHit* wp_out = nullptr) noexcept;

  // Side-effect-free debug read/write for GDB (`update_ad = false`, bypasses
  // watchpoints, `CPL` checks, and `SMAP`, and uses `PeekPhys` on reads).
  bool DebugRead(const CpuState& cpu, const X86SysRegBank& sysregs, Addr vaddr, uint8_t* dst,
                 size_t len) const noexcept;
  bool DebugWrite(const CpuState& cpu, const X86SysRegBank& sysregs, Addr vaddr, const uint8_t* src,
                  size_t len) noexcept;

 private:
  // Parallel per-bank physical-address cache paired with `SoftTlb` so
  // `TranslateFetch` hits remain O(1) across disjoint multi-segment DRAM
  // without ever subtracting `DramHostPtr(DramBase(), 0)`.
  struct PaddrCacheEntry {
    Addr vtag = kInvalidTlbTag;
    Addr paddr = 0ULL;
  };

  struct PageSpan {
    Addr vaddr = 0ULL;
    Addr paddr = 0ULL;
    size_t offset = 0U;
    size_t chunk = 0U;
  };

  TlbBank SelectBank(const CpuState& cpu, const X86SysRegBank& sysregs) const noexcept;
  bool CheckLinearAddr(const X86SysRegBank& sysregs, Addr vaddr, bool is_ss_seg,
                       TrapCause& fault_out) const noexcept;
  bool CheckLinearRange(const X86SysRegBank& sysregs, Addr vaddr, size_t len, bool is_ss_seg,
                        TrapCause& fault_out) const noexcept;
  bool IsPageWatchedForData(Addr vaddr, const X86SysRegBank& sysregs) const noexcept;
  bool CheckWatchpoint(Addr vaddr, uint64_t len, bool is_read, bool is_write,
                       WatchpointHit* wp_out) noexcept;
  // Validates translation, permissions, and physical mapping across every
  // touched page (without mutating A/D bits or guest memory) before flagging a
  // watchpoint stop so `#PF`/`#GP`/`#SS` take priority over data watchpoints
  // (Intel SDM Vol. 3B §17.3.1.4).
  bool CheckWatchpointValidated(CpuState& cpu, const X86SysRegBank& sysregs, Addr vaddr, size_t len,
                                bool is_read, bool is_write, bool is_ss_seg,
                                WatchpointHit* wp_out) noexcept;
  void InstallTlbSlot(TlbBank bank, Addr page_va, Addr page_pa, uint8_t* host_ptr, uint8_t tag_mask,
                      bool is_global, bool is_super, uint8_t super_shift) noexcept;
  bool TranslateDataPage(const CpuState& cpu, const X86SysRegBank& sysregs, Addr vaddr,
                         X86AccessType access, bool is_ss_seg, bool update_ad,
                         bool allow_tlb_install, X86WalkResult& out, TrapCause& fault_out) noexcept;
  bool TrySoftTlbDramHostPtr(const CpuState& cpu, const X86SysRegBank& sysregs, Addr vaddr,
                             bool need_read, bool need_write, uint8_t*& host_ptr_out) noexcept;
  void RaiseTrap(CpuState& cpu, const TrapCause& trap) const noexcept;
  void NotifyCodePageWrite(Addr paddr) const noexcept;

  AddressSpace& bus_;
  SoftTlb& tlb_;
  std::function<void(uint64_t)> on_code_page_write_;

  // Per-half (`bit[63] == 0` user vs `1` kernel) block/superpage range filters
  // keeping unrelated 4 KiB `INVLPG` calls O(1) while preserving 2M/1G blocks.
  BlockRangeFilter block_filter_lo_{};
  BlockRangeFilter block_filter_hi_{};
  std::array<std::array<PaddrCacheEntry, SoftTlb::kSize>, SoftTlb::kNumBanks> cached_paddr_{};

  const std::vector<Watchpoint>* watchpoints_ = nullptr;
  bool suppress_watchpoints_once_ = false;
  bool in_guest_debug_step_ = false;
  bool suppress_guest_data_db_ = false;
  uint8_t pending_data_db_mask_ = 0U;
};

}  // namespace prism
