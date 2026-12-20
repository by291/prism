// =============================================================================
// core/arch/x86_64/x86_page_table_walker.cpp — IA-32e 4-Level Page Table Walker
// =============================================================================

#include "core/arch/x86_64/x86_page_table_walker.hpp"

#include <array>
#include <atomic>
#include <cstdint>

#include "core/arch/x86_64/x86_defs.hpp"
#include "core/arch/x86_64/x86_sysregs.hpp"
#include "core/mmu/address_space.hpp"

namespace prism {
namespace {

// IA-32e paging-structure entry bit definitions (Intel SDM Vol. 3A §4.5).
constexpr uint64_t kPteP = uint64_t{1} << 0;    // Present.
constexpr uint64_t kPteW = uint64_t{1} << 1;    // Read/Write.
constexpr uint64_t kPteU = uint64_t{1} << 2;    // User/Supervisor.
constexpr uint64_t kPteA = uint64_t{1} << 5;    // Accessed.
constexpr uint64_t kPteD = uint64_t{1} << 6;    // Dirty (leaf only).
constexpr uint64_t kPtePs = uint64_t{1} << 7;   // Page Size (1G PDPT / 2M PD; reserved on PML4).
constexpr uint64_t kPteG = uint64_t{1} << 8;    // Global (leaf only when `CR4.PGE == 1`).
constexpr uint64_t kPteNx = uint64_t{1} << 63;  // Execute-Disable (`EFER.NXE == 1`).

// Physical address field masks derived from `X86SysRegBank::kPhysAddrBits` (40).
constexpr uint64_t kPteAddrFieldMask = 0x000F'FFFF'FFFF'F000ULL;  // Bits [51:12].
constexpr uint64_t kMaxPhysAddr = uint64_t{1} << X86SysRegBank::kPhysAddrBits;
constexpr uint64_t kValidPhysAddrMask = kMaxPhysAddr - 1ULL;
constexpr uint64_t kRsvdPhysMask = kPteAddrFieldMask & ~kValidPhysAddrMask;  // Bits [51:40].

// Leaf superpage alignment reserved bits (bit 12 is PAT on 2 MiB / 1 GiB leaves).
constexpr uint64_t kPde2mRsvdMask = 0x0000'0000'001F'E000ULL;    // Bits [20:13].
constexpr uint64_t kPdpte1gRsvdMask = 0x0000'0000'3FFF'E000ULL;  // Bits [29:13].

struct WalkStep {
  Addr entry_addr = 0ULL;
  uint64_t entry = 0ULL;
};

constexpr X86WalkResult MakePageFault(uint32_t err) noexcept {
  X86WalkResult res{};
  res.ok = false;
  res.pf_error_code = err;
  return res;
}

// Atomically reads an 8-byte paging-structure entry from DRAM so concurrent
// `A`/`D` CAS updates from sibling vCPUs remain data-race-free under C++20.
// Falls back to `PeekPhys` (when `update_ad == false`) or `ReadPhys` otherwise.
bool ReadPte(AddressSpace& bus, Addr entry_addr, bool update_ad, uint64_t& entry_out) noexcept {
  if (uint8_t* const ptr = bus.DramHostPtr(entry_addr, 8U); ptr != nullptr) {
    if ((reinterpret_cast<uintptr_t>(ptr) & 7ULL) == 0ULL) {
      entry_out = std::atomic_ref<uint64_t>(*reinterpret_cast<uint64_t*>(ptr))
                      .load(std::memory_order_relaxed);
      return true;
    }
  }
  return update_ad ? bus.ReadPhys(entry_addr, 8U, entry_out)
                   : bus.PeekPhys(entry_addr, 8U, entry_out);
}

// Atomically sets `add_bits` (`A` and optionally `D`) on a present PTE.
// Returns `true` iff `add_bits` are confirmed set (either already present or
// committed via CAS). Stops without overwriting if another CPU cleared `P`.
bool SetPteAdBits(AddressSpace& bus, Addr entry_addr, uint64_t add_bits) noexcept {
  if (uint8_t* const ptr = bus.DramHostPtr(entry_addr, 8U); ptr != nullptr) {
    if ((reinterpret_cast<uintptr_t>(ptr) & 7ULL) == 0ULL) {
      std::atomic_ref<uint64_t> cell(*reinterpret_cast<uint64_t*>(ptr));
      uint64_t expected = cell.load(std::memory_order_acquire);
      for (;;) {
        if ((expected & kPteP) == 0ULL) {
          return false;
        }
        if ((expected & add_bits) == add_bits) {
          return true;
        }
        if (cell.compare_exchange_weak(expected, expected | add_bits, std::memory_order_acq_rel,
                                       std::memory_order_acquire)) {
          return true;
        }
      }
    }
  }

  uint64_t cur = 0ULL;
  if (!bus.ReadPhys(entry_addr, 8U, cur) || (cur & kPteP) == 0ULL) {
    return false;
  }
  if ((cur & add_bits) == add_bits) {
    return true;
  }
  return bus.WritePhys(entry_addr, 8U, cur | add_bits);
}

}  // namespace

X86WalkResult WalkX86PageTable(AddressSpace& bus, const X86SysRegBank& sysregs, uint64_t rflags,
                               Addr vaddr, X86AccessType access, bool update_ad) noexcept {
  const uint64_t cr0 = sysregs.Cr0();
  if ((cr0 & kX86Cr0Pg) == 0ULL) {
    if (vaddr >= kMaxPhysAddr) {
      return X86WalkResult{};
    }
    X86WalkResult bare{};
    bare.ok = true;
    bare.paddr = vaddr;
    bare.readable = true;
    bare.writable = true;
    bare.executable = true;
    bare.user = false;
    bare.global = true;
    bare.page_shift = 12U;
    bare.dirty = true;
    return bare;
  }

  if (!IsCanonicalX86Addr(vaddr)) {
    return X86WalkResult{};
  }

  const uint64_t cr4 = sysregs.Cr4();
  const uint64_t efer = sysregs.Efer();
  const bool is_write = (access == X86AccessType::WRITE);
  const bool is_exec = (access == X86AccessType::EXEC);
  const bool is_user_cpl = (sysregs.Cpl() == 3U);
  const bool nxe = (efer & kX86EferNxe) != 0ULL;
  const bool wp = (cr0 & kX86Cr0Wp) != 0ULL;
  const bool smep = (cr4 & kX86Cr4Smep) != 0ULL;
  const bool smap = (cr4 & kX86Cr4Smap) != 0ULL;
  const bool ac = (rflags & kX86RflagsAc) != 0ULL;

  // Base `#PF` error-code bits common to all fault outcomes for this access.
  const uint32_t base_err = (is_write ? kX86PfErrWrite : 0U) | (is_user_cpl ? kX86PfErrUser : 0U) |
                            (is_exec ? kX86PfErrExec : 0U);

  // Strip PCID ([11:0]) and CR3 no-flush bit (63) to obtain PML4 base address.
  const Addr root_table_base = sysregs.Cr3() & kValidPhysAddrMask & ~kPageMask;

  // Retry the walk up to `kMaxAdRetries` times if an atomic `A`/`D` CAS fails
  // (e.g., a sibling vCPU concurrently cleared `P` or replaced the entry).
  constexpr unsigned kMaxAdRetries = 4U;
  for (unsigned attempt = 0U; attempt < kMaxAdRetries; ++attempt) {
    Addr table_base = root_table_base;
    bool all_writable = true;
    bool all_user = true;
    bool any_nx = false;

    std::array<WalkStep, 4> steps{};
    size_t step_count = 0U;
    bool ad_failed = false;

    for (unsigned level = 4U; level >= 1U; --level) {
      const unsigned shift = 12U + ((level - 1U) * 9U);
      const uint64_t idx = (vaddr >> shift) & 0x1FFULL;
      const Addr entry_addr = table_base + (idx * 8ULL);

      uint64_t entry = 0ULL;
      if (!ReadPte(bus, entry_addr, update_ad, entry)) {
        return MakePageFault(base_err);
      }

      // Absent entry raises `#PF` with `P = 0`.
      if ((entry & kPteP) == 0ULL) {
        return MakePageFault(base_err);
      }

      // Reserved-bit violations take precedence over permission checks and must
      // never set `A`/`D` flags (Intel SDM Vol. 3A §4.7).
      const bool ps = (entry & kPtePs) != 0ULL;
      const bool rsvd_pa = (entry & kRsvdPhysMask) != 0ULL;
      const bool rsvd_nx = !nxe && ((entry & kPteNx) != 0ULL);
      const bool rsvd_pml4_ps = (level == 4U) && ps;
      const bool rsvd_pdpt_1g =
          (level == 3U) && ps &&
          (!sysregs.Features().pdpe1gb || ((entry & kPdpte1gRsvdMask) != 0ULL));
      const bool rsvd_pd_2m = (level == 2U) && ps && ((entry & kPde2mRsvdMask) != 0ULL);
      if (rsvd_pa || rsvd_nx || rsvd_pml4_ps || rsvd_pdpt_1g || rsvd_pd_2m) {
        return MakePageFault(base_err | kX86PfErrPresent | kX86PfErrRsvd);
      }

      all_writable = all_writable && ((entry & kPteW) != 0ULL);
      all_user = all_user && ((entry & kPteU) != 0ULL);
      if (nxe && ((entry & kPteNx) != 0ULL)) {
        any_nx = true;
      }

      steps[step_count++] = WalkStep{entry_addr, entry};

      // Non-leaf entry referencing the next paging-structure table.
      const bool is_leaf = (level == 1U) || (ps && (level == 2U || level == 3U));
      if (!is_leaf) {
        table_base = entry & kValidPhysAddrMask & ~kPageMask;
        continue;
      }

      // Compute effective permissions for `(CPL, CR0.WP, CR4.SMEP, CR4.SMAP, AC)`
      // matching Intel SDM Vol. 3A §4.6.1 access-rights rules.
      bool readable = false;
      bool writable = false;
      bool executable = false;
      if (is_user_cpl) {
        readable = all_user;
        writable = all_user && all_writable;
        executable = all_user && !any_nx;
      } else {
        const bool smap_blocked = smap && !ac && all_user;
        readable = !smap_blocked;
        writable = !smap_blocked && (all_writable || !wp);
        executable = !any_nx && (!smep || !all_user);
      }

      const bool perm_ok = is_exec ? executable : (is_write ? writable : readable);
      if (!perm_ok) {
        return MakePageFault(base_err | kX86PfErrPresent);
      }

      // Commit `A` on all traversed levels and `D` on the leaf for writes only
      // after every reserved-bit and protection check succeeds. If `SetPteAdBits`
      // fails (concurrent `P=0` clear or bus error), restart the walk instead of
      // returning success against a stale entry.
      bool leaf_dirty = (entry & kPteD) != 0ULL;
      if (update_ad) {
        for (size_t i = 0U; i < step_count; ++i) {
          const bool is_last = (i + 1U == step_count);
          const uint64_t add_bits = kPteA | ((is_last && is_write) ? kPteD : 0ULL);
          if ((steps[i].entry & add_bits) != add_bits) {
            if (!SetPteAdBits(bus, steps[i].entry_addr, add_bits)) {
              ad_failed = true;
              break;
            }
            if (is_last && is_write) {
              leaf_dirty = true;
            }
          }
        }
        if (ad_failed) {
          break;
        }
      }

      const uint8_t page_shift = static_cast<uint8_t>(shift);
      const uint64_t offset_mask = (uint64_t{1} << page_shift) - 1ULL;
      const Addr page_pa = entry & kValidPhysAddrMask & ~offset_mask;

      X86WalkResult ok_res{};
      ok_res.ok = true;
      ok_res.paddr = page_pa | (vaddr & offset_mask);
      ok_res.writable = writable;
      ok_res.executable = executable;
      ok_res.user = all_user;
      // `G` applies strictly to leaf entries when `CR4.PGE == 1`.
      ok_res.global = ((cr4 & kX86Cr4Pge) != 0ULL) && ((entry & kPteG) != 0ULL);
      ok_res.page_shift = page_shift;
      ok_res.pf_error_code = 0U;
      ok_res.readable = readable;
      ok_res.dirty = leaf_dirty;
      return ok_res;
    }

    if (!ad_failed) {
      break;
    }
  }

  return MakePageFault(base_err);
}

}  // namespace prism
