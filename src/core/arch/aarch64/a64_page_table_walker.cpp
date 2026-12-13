// =============================================================================
// core/arch/aarch64/a64_page_table_walker.cpp — VMSAv8-64 Stage-1 Page Walker
// =============================================================================

#include "core/arch/aarch64/a64_page_table_walker.hpp"

#include "core/mmu/address_space.hpp"

namespace prism {
namespace {

// 40-bit Physical Address limit advertised in `ID_AA64MMFR0_EL1.PARange = 2`.
constexpr uint64_t kMaxPhysAddr = uint64_t{1} << 40;

A64WalkResult MakeFault(const A64WalkConfig& cfg, A64AccessType access, A64Fsc fsc,
                        Addr canonical_va, uint8_t page_shift = 12U, uint8_t level = 0U) noexcept {
  A64WalkResult res{};
  res.ok = false;
  res.canonical_vaddr = canonical_va;
  res.page_shift = page_shift;
  res.level = level;
  res.fsc = fsc;

  const bool from_el0 = (cfg.current_el == 0U);
  if (access == A64AccessType::FETCH) {
    res.ec = from_el0 ? A64Ec::INSN_ABORT_LOWER : A64Ec::INSN_ABORT_SAME;
    res.iss = static_cast<uint32_t>(fsc);
  } else {
    res.ec = from_el0 ? A64Ec::DATA_ABORT_LOWER : A64Ec::DATA_ABORT_SAME;
    res.iss = static_cast<uint32_t>(fsc) |
              ((access == A64AccessType::STORE) ? kA64DataAbortWnr : 0U) |
              (cfg.is_cache_maint ? kA64DataAbortCm : 0U);
  }
  return res;
}

// Computes the starting lookup level (`0..3`) for `ia_bits = 64 - TxSZ` and
// granule shift `page_shift` (`12`, `14`, or `16`).
uint8_t ComputeStartLevel(uint32_t ia_bits, uint8_t page_shift) noexcept {
  const uint32_t bits_per_level = static_cast<uint32_t>(page_shift) - 3U;
  if (page_shift == 12U) {
    if (ia_bits > 39U) {
      return 0U;
    }
    if (ia_bits > 30U) {
      return 1U;
    }
    return 2U;
  }
  if (page_shift == 14U) {
    if (ia_bits > 47U) {
      return 0U;
    }
    if (ia_bits > 36U) {
      return 1U;
    }
    if (ia_bits > 25U) {
      return 2U;
    }
    return 3U;
  }
  // 64 KiB granule (`page_shift == 16`, `bits_per_level == 13`).
  (void)bits_per_level;
  if (ia_bits > 42U) {
    return 1U;
  }
  if (ia_bits > 29U) {
    return 2U;
  }
  return 3U;
}

// Returns `true` if a block descriptor (`desc[1:0] == 0b01`) is architecturally
// valid at `level` for the given granule `page_shift`.
bool BlockAllowedAtLevel(uint8_t page_shift, uint8_t level) noexcept {
  if (page_shift == 12U) {
    return level == 1U || level == 2U;  // 1 GiB (L1) or 2 MiB (L2).
  }
  if (page_shift == 14U) {
    return level == 2U;  // 32 MiB (L2).
  }
  if (page_shift == 16U) {
    return level == 2U;  // 512 MiB (L2).
  }
  return false;
}

}  // namespace

uint8_t DecodeA64GranuleShift(uint64_t tcr_el1, bool high_half) noexcept {
  if (!high_half) {
    const uint32_t tg0 = static_cast<uint32_t>((tcr_el1 & a64::kTcrTg0Mask) >> a64::kTcrTg0Shift);
    switch (tg0) {
      case 0U:
        return 12U;  // 4 KiB
      case 1U:
        return 16U;  // 64 KiB
      case 2U:
        return 14U;  // 16 KiB
      default:
        return 0U;   // Reserved
    }
  }

  const uint32_t tg1 = static_cast<uint32_t>((tcr_el1 & a64::kTcrTg1Mask) >> a64::kTcrTg1Shift);
  switch (tg1) {
    case 1U:
      return 14U;  // 16 KiB
    case 2U:
      return 12U;  // 4 KiB
    case 3U:
      return 16U;  // 64 KiB
    default:
      return 0U;   // Reserved
  }
}

A64WalkResult WalkVmsa64Stage1(AddressSpace& bus, const A64WalkConfig& cfg, Addr vaddr,
                               A64AccessType access) noexcept {
  // 1. Select TTBR0 (low VA) vs. TTBR1 (high VA) from bit 55 and apply TBI.
  const bool high_half = ((vaddr >> 55) & 1ULL) != 0ULL;
  const bool tbi_en =
      high_half ? ((cfg.tcr_el1 & a64::kTcrTbi1) != 0ULL) : ((cfg.tcr_el1 & a64::kTcrTbi0) != 0ULL);
  const bool tbid_en = high_half ? ((cfg.tcr_el1 & a64::kTcrTbid1) != 0ULL)
                                 : ((cfg.tcr_el1 & a64::kTcrTbid0) != 0ULL);
  const bool strip_tbi = tbi_en && (access != A64AccessType::FETCH || !tbid_en);
  const Addr canonical_va = strip_tbi ? a64::StripTbiTag(vaddr) : vaddr;

  // 2. Check EPDx disable, granule encoding, and TxSZ valid range (`16..39`).
  const bool epd =
      high_half ? ((cfg.tcr_el1 & a64::kTcrEpd1) != 0ULL) : ((cfg.tcr_el1 & a64::kTcrEpd0) != 0ULL);
  if (epd) {
    return MakeFault(cfg, access, A64Fsc::TRANSLATION_L0, canonical_va);
  }

  const uint8_t page_shift = DecodeA64GranuleShift(cfg.tcr_el1, high_half);
  if (page_shift == 0U) {
    return MakeFault(cfg, access, A64Fsc::TRANSLATION_L0, canonical_va);
  }

  const uint32_t txsz =
      static_cast<uint32_t>(high_half ? ((cfg.tcr_el1 & a64::kTcrT1szMask) >> a64::kTcrT1szShift)
                                      : (cfg.tcr_el1 & a64::kTcrT0szMask));
  if (txsz < 16U || txsz > 39U) {
    return MakeFault(cfg, access, A64Fsc::TRANSLATION_L0, canonical_va, page_shift);
  }

  const uint32_t ia_bits = 64U - txsz;
  const uint64_t upper_bits = canonical_va >> ia_bits;
  const uint64_t expected_upper = high_half ? ((uint64_t{1} << txsz) - 1ULL) : 0ULL;
  if (upper_bits != expected_upper) {
    return MakeFault(cfg, access, A64Fsc::TRANSLATION_L0, canonical_va, page_shift);
  }

  // 3. Extract TTBR base physical address and validate PARange (40-bit).
  const uint8_t start_level = ComputeStartLevel(ia_bits, page_shift);
  const uint32_t bits_per_level = static_cast<uint32_t>(page_shift) - 3U;
  const uint32_t start_shift = page_shift + (3U - start_level) * bits_per_level;
  const uint32_t start_idx_bits = ia_bits - start_shift;
  const uint64_t start_table_align = uint64_t{1} << (start_idx_bits + 3U);

  const uint64_t raw_ttbr = high_half ? cfg.ttbr1_el1 : cfg.ttbr0_el1;
  // Bits `[47:1]` hold BADDR (clearing ASID `[63:48]` and CnP `[0]`).
  Addr table_base = (raw_ttbr & 0x0000'FFFF'FFFF'FFFEULL) & ~(start_table_align - 1ULL);
  if (table_base >= kMaxPhysAddr) {
    return MakeFault(cfg, access, A64Fsc::ADDR_SIZE_L0, canonical_va, page_shift, start_level);
  }

  // 4. Multi-level descriptor walk accumulating hierarchical table attributes.
  bool pxn_table = false;
  bool uxn_table = false;
  uint8_t ap_table = 0U;

  for (uint8_t level = start_level; level <= 3U; ++level) {
    const uint32_t shift = page_shift + (3U - level) * bits_per_level;
    const uint32_t idx_bits = (level == start_level) ? start_idx_bits : bits_per_level;
    const uint64_t idx = (canonical_va >> shift) & ((uint64_t{1} << idx_bits) - 1ULL);
    const Addr desc_addr = table_base + (idx * 8ULL);

    uint64_t desc = 0ULL;
    if (!bus.PeekPhys(desc_addr, 8U, desc)) {
      return MakeFault(cfg, access, A64Fsc::SYNC_EXTERNAL, canonical_va, page_shift, level);
    }

    const uint64_t desc_type = desc & 3ULL;
    if ((desc_type & 1ULL) == 0ULL) {
      return MakeFault(cfg, access,
                       static_cast<A64Fsc>(static_cast<uint8_t>(A64Fsc::TRANSLATION_L0) + level),
                       canonical_va, page_shift, level);
    }

    // Table descriptor at non-leaf level (`level < 3 && desc[1:0] == 0b11`).
    if (level < 3U && desc_type == 3ULL) {
      const Addr next_table =
          (desc & 0x0000'FFFF'FFFF'F000ULL) & ~((uint64_t{1} << page_shift) - 1ULL);
      if (next_table >= kMaxPhysAddr) {
        return MakeFault(cfg, access,
                         static_cast<A64Fsc>(static_cast<uint8_t>(A64Fsc::ADDR_SIZE_L0) + level),
                         canonical_va, page_shift, level);
      }

      pxn_table = pxn_table || (((desc >> 59) & 1ULL) != 0ULL);
      uxn_table = uxn_table || (((desc >> 60) & 1ULL) != 0ULL);
      ap_table |= static_cast<uint8_t>((desc >> 61) & 3ULL);
      table_base = next_table;
      continue;
    }

    // Leaf descriptor: `desc[1:0] == 0b11` at L3, or `0b01` at an allowed block level.
    const bool valid_leaf = (level == 3U && desc_type == 3ULL) ||
                            (desc_type == 1ULL && BlockAllowedAtLevel(page_shift, level));
    if (!valid_leaf) {
      return MakeFault(cfg, access,
                       static_cast<A64Fsc>(static_cast<uint8_t>(A64Fsc::TRANSLATION_L0) + level),
                       canonical_va, page_shift, level);
    }

    const uint64_t oa_mask = 0x0000'FFFF'FFFF'F000ULL & ~((uint64_t{1} << shift) - 1ULL);
    const Addr oa_base = desc & oa_mask;
    if (oa_base >= kMaxPhysAddr) {
      return MakeFault(cfg, access,
                       static_cast<A64Fsc>(static_cast<uint8_t>(A64Fsc::ADDR_SIZE_L0) + level),
                       canonical_va, page_shift, level);
    }

    // Access Flag check (`AF == 0` -> Access Flag Fault).
    if (((desc >> 10) & 1ULL) == 0ULL) {
      return MakeFault(
          cfg, access,
          static_cast<A64Fsc>(static_cast<uint8_t>(A64Fsc::ACCESS_FLAG_L1) + (level - 1U)),
          canonical_va, page_shift, level);
    }

    // Combine leaf attributes with accumulated hierarchical table restrictions.
    uint8_t ap = static_cast<uint8_t>((desc >> 6) & 3ULL);
    bool pxn = ((desc >> 53) & 1ULL) != 0ULL;
    bool uxn = ((desc >> 54) & 1ULL) != 0ULL;
    if (pxn_table) {
      pxn = true;
    }
    if (uxn_table) {
      uxn = true;
    }
    if ((ap_table & 1U) != 0U) {
      ap &= ~uint8_t{1};  // Table denies EL0 access.
    }
    if ((ap_table & 2U) != 0U) {
      ap |= uint8_t{2};  // Table forces read-only.
    }

    const uint8_t effective_el = (cfg.current_el == 0U || cfg.unprivileged) ? 0U : 1U;
    const bool effective_pan = (cfg.current_el == 1U) && !cfg.unprivileged && cfg.pan;
    const bool el0_accessible = (ap & 1U) != 0U;
    const bool ap_writable = (ap & 2U) == 0U;
    const bool wxn_deny = ((cfg.sctlr_el1 & a64::kSctlrWxn) != 0ULL) && ap_writable;

    // Exact ARMv8-A Table D5-33 data & execute permissions:
    //   - EL1 execute is denied by `PXN || (AP[2:1] == 0b01) || (WXN && writable)`.
    //     Shared RO (`AP[2:1] == 0b11`) stays executable at EL1 when `PXN == 0`.
    //   - EL0 execute is denied by `UXN || (WXN && writable)`.
    //     Execute-Only (`AP[2:1] == 0b10`) stays executable at EL0 when `UXN == 0`.
    bool readable = false;
    bool writable = false;
    bool executable = false;
    if (effective_el == 0U) {
      readable = el0_accessible;
      writable = el0_accessible && ap_writable;
      executable = !uxn && !wxn_deny;
    } else {
      const bool pan_blocked = effective_pan && el0_accessible;
      readable = !pan_blocked;
      writable = !pan_blocked && ap_writable;
      executable = !pxn && (ap != 1U) && !wxn_deny;
    }

    const bool perm_ok = (access == A64AccessType::LOAD)    ? readable
                         : (access == A64AccessType::STORE) ? writable
                                                            : executable;
    if (!perm_ok) {
      return MakeFault(
          cfg, access,
          static_cast<A64Fsc>(static_cast<uint8_t>(A64Fsc::PERMISSION_L1) + (level - 1U)),
          canonical_va, page_shift, level);
    }

    const uint8_t attr_idx = static_cast<uint8_t>((desc >> 2) & 7ULL);
    const uint8_t mair_attr = static_cast<uint8_t>((cfg.mair_el1 >> (attr_idx * 8U)) & 0xFFULL);
    // In `MAIR_EL1`, upper nibble `0b0000` encodes Device-nGnRnE / nGnRE / nGRE / GRE.
    const bool is_device = (mair_attr & 0xF0U) == 0U;

    A64WalkResult ok_res{};
    ok_res.ok = true;
    ok_res.paddr = oa_base | (canonical_va & ((uint64_t{1} << shift) - 1ULL));
    ok_res.canonical_vaddr = canonical_va;
    ok_res.page_shift = page_shift;
    ok_res.level = level;
    ok_res.is_block = (level < 3U);
    ok_res.is_global = (((desc >> 11) & 1ULL) == 0ULL);
    ok_res.is_device = is_device;
    ok_res.mair_attr = mair_attr;
    ok_res.sh = static_cast<uint8_t>((desc >> 8) & 3ULL);
    ok_res.readable = readable;
    ok_res.writable = writable;
    ok_res.executable = executable;
    return ok_res;
  }

  return MakeFault(cfg, access, A64Fsc::TRANSLATION_L3, canonical_va, page_shift, 3U);
}

}  // namespace prism
