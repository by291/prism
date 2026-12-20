#pragma once

// =============================================================================
// core/arch/x86_64/x86_sysregs.hpp — x86_64 Control, Segment, MSR & CPUID Bank
// =============================================================================
//
// Owns all cold architectural per-CPU system state for an x86_64 vCPU:
//   - Control registers (`CR0`, `CR2`, `CR3`, `CR4`, `CR8` bridged to LAPIC
//     `TPR[7:4]` via optional `X86ApicTarget*`) and debug registers (`DR0..DR7`).
//   - Segment descriptor caches (`ES..GS`, `GDTR`, `IDTR`, `LDTR`, `TR`), `CPL`,
//     and effective `X86ExecMode` derivation (`LONG_64`, `PROT_32`, `REAL_16`).
//   - MSR dispatch (`EFER`, `STAR`, `LSTAR`, `CSTAR`, `SFMASK`, `FS_BASE`,
//     `GS_BASE`, `KERNEL_GS_BASE`, `APIC_BASE`, `TSC_DEADLINE`, `TSC_AUX`,
//     `TSC_ADJUST`, `PAT`, `MISC_ENABLE`) with canonical-address enforcement
//     and `SwapGs()` directly against `CpuState` hot slots `X86FsBase`/`X86GsBase`.
//   - Declarative `X86CpuFeatures` profile driving deterministic `CPUID` leaves
//     (`0x00`, `0x01`, `0x07`, `0x0B`, `0x15`, `0x16`, `0x8000'0000..0x8000'0008`)
//     advertising `"GenuineIntel"`, 1,000 MHz invariant TSC, and 40b PA / 48b VA.
//   - `CaptureSpecFlags` for `TbKey::flags` and reset helpers for both 64-bit
//     long mode and 16-bit real mode (BSP reset / AP SIPI).
// =============================================================================

#include <array>
#include <cstddef>
#include <cstdint>

#include "core/arch/x86_64/x86_apic_interface.hpp"
#include "core/arch/x86_64/x86_debug_unit.hpp"
#include "core/arch/x86_64/x86_defs.hpp"
#include "core/cpu/cpu_state.hpp"
#include "core/cpu/softfp_f80.hpp"
#include "core/types.hpp"

namespace prism {

// Segment descriptor upper-dword flag bits (Intel SDM Vol. 3A §3.4.5, bits [23:8]).
namespace x86_seg_flag {

inline constexpr uint32_t kTypeMask = 0x0000'0F00U;
inline constexpr uint32_t kTypeDataReadWrite = 0x0000'0300U;  // Data R/W, accessed.
inline constexpr uint32_t kTypeCodeReadExec = 0x0000'0B00U;   // Code R/X, accessed.
inline constexpr uint32_t kTypeLdt = 0x0000'0200U;            // LDT descriptor.
inline constexpr uint32_t kTypeTss16Busy = 0x0000'0300U;      // 16-bit busy TSS.
inline constexpr uint32_t kTypeTss64Busy = 0x0000'0B00U;      // 64-bit busy TSS.
inline constexpr uint32_t kS = uint32_t{1} << 12;             // 1 = code/data, 0 = system.
inline constexpr uint32_t kDplShift = 13U;
inline constexpr uint32_t kDplMask = uint32_t{3} << kDplShift;
inline constexpr uint32_t kP = uint32_t{1} << 15;   // Segment present.
inline constexpr uint32_t kL = uint32_t{1} << 21;   // 64-bit code segment.
inline constexpr uint32_t kDb = uint32_t{1} << 22;  // 32-bit default operand/stack.
inline constexpr uint32_t kG = uint32_t{1} << 23;   // 4 KiB limit granularity.

}  // namespace x86_seg_flag

// Cached architectural segment register state (visible selector + hidden cache).
struct X86SegDesc {
  uint16_t selector = 0U;
  uint64_t base = 0ULL;
  uint32_t limit = 0U;
  uint32_t flags = 0U;
};

// Descriptor table register (`GDTR` / `IDTR`).
struct X86DescTable {
  uint64_t base = 0ULL;
  uint16_t limit = 0U;
};

// Declarative CPU feature profile governing `CPUID` advertisement and `CR4` gating.
struct X86CpuFeatures {
  bool x87 = false;
  bool mmx = false;
  bool sse = false;
  bool sse2 = false;
  bool sse3 = false;
  bool ssse3 = false;
  bool sse4_1 = false;
  bool sse4_2 = false;
  bool popcnt = false;
  bool cmpxchg16b = false;
  bool lahf_lm = false;
  bool fsgsbase = false;
  bool smep = false;
  bool smap = false;
  bool erms = false;
  bool rdtscp = false;
  bool pdpe1gb = false;
  bool tsc_deadline = false;
  bool invariant_tsc = false;

  // Baseline x86-64-v2 profile extended with core OS features for Linux boot.
  static constexpr X86CpuFeatures X86_64V2() noexcept {
    X86CpuFeatures f{};
    f.x87 = true;
    f.mmx = true;
    f.sse = true;
    f.sse2 = true;
    f.sse3 = true;
    f.ssse3 = true;
    f.sse4_1 = true;
    f.sse4_2 = true;
    f.popcnt = true;
    f.cmpxchg16b = true;
    f.lahf_lm = true;
    f.fsgsbase = true;
    f.smep = true;
    f.smap = true;
    f.erms = true;
    f.rdtscp = true;
    f.pdpe1gb = true;
    f.tsc_deadline = true;
    f.invariant_tsc = true;
    return f;
  }
};

// Register tuple returned by `CPUID`.
struct X86CpuidResult {
  uint32_t eax = 0U;
  uint32_t ebx = 0U;
  uint32_t ecx = 0U;
  uint32_t edx = 0U;
};

// Side-effect bitmask emitted by control-register and MSR writes.
namespace x86_sysreg_change {

inline constexpr uint32_t kNone = 0U;
inline constexpr uint32_t kTlbFlushAll = 1U << 0;        // Flush all SoftTLB entries.
inline constexpr uint32_t kTlbFlushNonGlobal = 1U << 1;  // Flush non-global SoftTLB entries.
inline constexpr uint32_t kTlbBankSwitch = 1U << 2;      // Re-sync active SoftTLB bank.
inline constexpr uint32_t kSpecFlagsChanged = 1U << 3;   // Invalidate TB spec cache & exit slice.
inline constexpr uint32_t kIrqStateChanged = 1U << 4;    // Re-evaluate deliverable interrupts.
inline constexpr uint32_t kTimerChanged = 1U << 5;       // Re-evaluate APIC / TSC timer state.
inline constexpr uint32_t kDebugChanged = 1U << 6;       // Guest debug registers / CR4.DE changed.

}  // namespace x86_sysreg_change

// Physical x87 FPU and aliased MMX architectural state.
//
// `MM0..MM7` physically alias `st_phys[0..7].mant`. The abridged tag word
// (`ftw_abridged`) matches `FXSAVE`/`FXRSTOR`: bit `k == 1` indicates physical
// register `R[k]` is non-empty. Legacy 16-bit `FTW` (`FNSTENV`/`FNSAVE`) is
// derived dynamically via `FullTagWord()`.
struct X86FpuState {
  std::array<softfp::Float80, 8> st_phys{};
  uint16_t fcw = kX86DefaultFcw;
  uint16_t fsw = 0U;
  uint8_t ftw_abridged = 0U;  // Bit k == 1 iff physical reg k is non-empty.
  uint16_t fop = 0U;
  uint64_t fip = 0ULL;
  uint64_t fdp = 0ULL;
  uint16_t fcs = 0U;
  uint16_t fds = 0U;

  constexpr void Reset() noexcept {
    st_phys.fill(softfp::Float80{});
    fcw = kX86DefaultFcw;
    fsw = 0U;
    ftw_abridged = 0U;
    fop = 0U;
    fip = 0ULL;
    fdp = 0ULL;
    fcs = 0U;
    fds = 0U;
  }

  constexpr uint8_t Top() const noexcept {
    return static_cast<uint8_t>((fsw >> kX86FswTopShift) & 7U);
  }

  constexpr void SetTop(uint8_t top) noexcept {
    fsw = static_cast<uint16_t>((fsw & ~kX86FswTopMask) |
                                (static_cast<uint16_t>(top & 7U) << kX86FswTopShift));
  }

  constexpr uint8_t PhysIndex(uint8_t st_idx) const noexcept {
    return static_cast<uint8_t>((Top() + st_idx) & 7U);
  }

  constexpr bool IsEmpty(uint8_t phys) const noexcept {
    return (ftw_abridged & static_cast<uint8_t>(1U << (phys & 7U))) == 0U;
  }

  constexpr void SetNonEmpty(uint8_t phys) noexcept {
    ftw_abridged = static_cast<uint8_t>(ftw_abridged | static_cast<uint8_t>(1U << (phys & 7U)));
  }

  constexpr void SetEmpty(uint8_t phys) noexcept {
    ftw_abridged = static_cast<uint8_t>(ftw_abridged & static_cast<uint8_t>(~(1U << (phys & 7U))));
  }

  constexpr softfp::Float80& St(uint8_t st_idx) noexcept { return st_phys[PhysIndex(st_idx)]; }
  constexpr const softfp::Float80& ConstSt(uint8_t st_idx) const noexcept {
    return st_phys[PhysIndex(st_idx)];
  }

  constexpr bool HasPendingUnmaskedException() const noexcept {
    return ((fsw & ~fcw) & kX86FswExcMask) != 0U;
  }

  constexpr void SyncEsAndBusy() noexcept {
    if (HasPendingUnmaskedException()) {
      fsw = static_cast<uint16_t>(fsw | kX86FswEs | kX86FswBusy);
    } else {
      fsw = static_cast<uint16_t>(fsw & ~(kX86FswEs | kX86FswBusy));
    }
  }

  // Pushes `val` onto the x87 stack. On overflow sets `IE|SF|C1` (`#IS`); when
  // masked writes `kF80Indefinite` and decrements `TOP`, when unmasked leaves
  // `TOP` and the target slot unchanged. Returns `true` if no `#IS` occurred.
  constexpr bool Push(softfp::Float80 val) noexcept {
    const uint8_t new_top = static_cast<uint8_t>((Top() - 1U) & 7U);
    if (!IsEmpty(new_top)) {
      fsw = static_cast<uint16_t>(fsw | kX86FswIe | kX86FswSf | kX86FswC1);
      SyncEsAndBusy();
      if ((fcw & kX86FcwIm) != 0U) {
        SetTop(new_top);
        st_phys[new_top] = softfp::kF80Indefinite;
        SetNonEmpty(new_top);
      }
      return false;
    }
    fsw = static_cast<uint16_t>(fsw & ~kX86FswC1);
    SetTop(new_top);
    st_phys[new_top] = val;
    SetNonEmpty(new_top);
    return true;
  }

  // Pops `ST(0)`. On underflow sets `IE|SF` and clears `C1` (`#IS`); when
  // masked advances `TOP`, when unmasked leaves `TOP` unchanged.
  constexpr bool Pop() noexcept {
    const uint8_t top = Top();
    if (IsEmpty(top)) {
      fsw = static_cast<uint16_t>((fsw & ~kX86FswC1) | kX86FswIe | kX86FswSf);
      SyncEsAndBusy();
      if ((fcw & kX86FcwIm) != 0U) {
        SetTop(static_cast<uint8_t>((top + 1U) & 7U));
      }
      return false;
    }
    fsw = static_cast<uint16_t>(fsw & ~kX86FswC1);
    SetEmpty(top);
    SetTop(static_cast<uint8_t>((top + 1U) & 7U));
    return true;
  }

  // Intel SDM Vol. 1 §9.2.1/§9.4.2: entering MMX state clears `TOP` to 0 and
  // marks all 8 physical registers non-empty.
  constexpr void EnterMmx() noexcept {
    SetTop(0U);
    ftw_abridged = 0xFFU;
  }

  constexpr void WriteMmx(uint8_t idx, uint64_t val) noexcept {
    EnterMmx();
    st_phys[idx & 7U] = softfp::Float80{val, 0xFFFFU};
  }

  constexpr uint64_t ReadMmx(uint8_t idx) const noexcept { return st_phys[idx & 7U].mant; }

  constexpr void Emms() noexcept { ftw_abridged = 0x00U; }

  // Derives the legacy 16-bit x87 tag word: `11` = empty, `01` = zero,
  // `10` = special (NaN, Inf, denormal, pseudo-denormal, unsupported), `00` = valid normal.
  constexpr uint16_t FullTagWord() const noexcept {
    uint16_t tag_word = 0U;
    for (uint8_t phys = 0U; phys < 8U; ++phys) {
      uint16_t tag = 0U;
      if (IsEmpty(phys)) {
        tag = 3U;
      } else {
        const softfp::Float80 v = st_phys[phys];
        if (softfp::F80IsZero(v)) {
          tag = 1U;
        } else if (softfp::F80IsNan(v) || softfp::F80IsInf(v) || softfp::F80IsSubnormal(v) ||
                   softfp::F80IsPseudoDenormal(v) || softfp::F80IsUnsupported(v)) {
          tag = 2U;
        } else {
          tag = 0U;
        }
      }
      tag_word = static_cast<uint16_t>(tag_word | static_cast<uint16_t>(tag << (phys * 2U)));
    }
    return tag_word;
  }

  constexpr void SetFullTagWord(uint16_t ftw) noexcept {
    uint8_t abridged = 0U;
    for (uint8_t phys = 0U; phys < 8U; ++phys) {
      if (((ftw >> (phys * 2U)) & 3U) != 3U) {
        abridged = static_cast<uint8_t>(abridged | static_cast<uint8_t>(1U << phys));
      }
    }
    ftw_abridged = abridged;
  }
};

// Result of a privilege-checked control-register write (`MOV CRn`).
struct X86SysRegWriteResult {
  bool ok = false;             // `false` signals `#GP(0)` on reserved/invalid writes.
  uint32_t change_flags = 0U;  // Bitmask of `x86_sysreg_change::*`.
};

// Per-CPU x86_64 control, segment, debug, MSR, and CPUID state bank.
class X86SysRegBank {
 public:
  // Default physical xAPIC MMIO base with global enable (bit 11).
  static constexpr uint64_t kDefaultApicBase = 0x0000'0000'FEE0'0800ULL;
  // Default `IA32_APIC_BASE` BSP flag (bit 8).
  static constexpr uint64_t kApicBaseBsp = uint64_t{1} << 8;
  // Default `IA32_APIC_BASE` global enable flag (bit 11).
  static constexpr uint64_t kApicBaseEnable = uint64_t{1} << 11;
  // Default `IA32_PAT` reset value (WB, WT, UC-, UC, WB, WT, UC-, UC).
  static constexpr uint64_t kDefaultPat = 0x0007'0406'0007'0406ULL;
  // Default `IA32_MISC_ENABLE` value (fast strings enabled, bit 0).
  static constexpr uint64_t kDefaultMiscEnable = 0x0000'0000'0000'0001ULL;
  // Default `IA32_MTRR_DEF_TYPE` value (MTRRs enabled, no fixed ranges, WB = 6).
  static constexpr uint64_t kDefaultMtrrDefType = 0x0000'0000'0000'0806ULL;
  // Advertised physical/virtual address widths matching CPUID leaf `0x8000'0008`.
  static constexpr uint32_t kPhysAddrBits = 40U;
  static constexpr uint32_t kVirtAddrBits = 48U;

  explicit X86SysRegBank(uint32_t cpu_id = 0U, X86CpuFeatures features = X86CpuFeatures::X86_64V2(),
                         uint32_t num_cpus = 1U) noexcept;

  // Initializes the vCPU directly in 64-bit ring-0 long mode (`CS.L = 1`,
  // `CR4.PAE = 1`, `EFER.LME|LMA = 1`) at `entry_rip`. Enables paging
  // (`CR0.PG = 1`) when `cr3 != 0`, or leaves `CR0.PG = 0` for flat bare-metal
  // identity-mapped Long Mode when `cr3 == 0`.
  void ResetToLongMode(CpuState& cpu, uint64_t entry_rip, uint64_t cr3, uint64_t gdt_base) noexcept;

  // Initializes the vCPU in 16-bit real mode (`IP = 0`, `CS.base = cs_selector << 4`)
  // for cold boot or AP SIPI startup.
  void ResetToRealMode(CpuState& cpu, uint16_t cs_selector) noexcept;

  // Control registers (`CR0`, `CR2`, `CR3`, `CR4`, `CR8`).
  uint64_t Cr0() const noexcept { return cr0_; }
  uint64_t Cr2() const noexcept { return cr2_; }
  void SetCr2(Addr addr) noexcept { cr2_ = addr; }
  uint64_t Cr3() const noexcept { return cr3_; }
  uint64_t Cr4() const noexcept { return cr4_; }
  uint64_t Cr8() const noexcept;

  X86SysRegWriteResult WriteCr0(uint64_t val) noexcept;
  X86SysRegWriteResult WriteCr2(uint64_t val) noexcept;
  X86SysRegWriteResult WriteCr3(uint64_t val) noexcept;
  X86SysRegWriteResult WriteCr4(uint64_t val) noexcept;
  X86SysRegWriteResult WriteCr8(uint64_t val) noexcept;
  // Architectural `CLTS` helper: clears `CR0.TS` and returns `kSpecFlagsChanged` iff modified.
  uint32_t ClearCr0Ts() noexcept;

  // x87 FPU / aliased MMX register state bank.
  X86FpuState& Fpu() noexcept { return fpu_; }
  const X86FpuState& Fpu() const noexcept { return fpu_; }

  // Debug registers (`DR0..DR7`) and hardware breakpoint/watchpoint unit.
  uint64_t Dr(size_t idx) const noexcept;
  bool WriteDr(size_t idx, uint64_t val) noexcept;
  X86SysRegWriteResult WriteDrWithChanges(size_t idx, uint64_t val) noexcept;
  const X86DebugUnit& DebugUnit() const noexcept { return debug_unit_; }
  // Sticky `DR6` status latch per Intel SDM Vol. 3B §18.2.3: merges `new_bits`
  // into `DR6` while keeping fixed-1 bits (`0xFFFF'0FF0`) set and bit 12 clear.
  void LatchDr6Bits(uint64_t new_bits) noexcept;
  // Clears `DR7.GD` (bit 13) on a general-detect `#DB` fault.
  void ClearDr7Gd() noexcept;

  // Segment registers, descriptor tables, CPL, and effective execution mode.
  const X86SegDesc& Seg(X86Seg seg) const noexcept { return segs_[static_cast<size_t>(seg)]; }
  void SetSeg(X86Seg seg, const X86SegDesc& desc) noexcept;
  const X86DescTable& Gdtr() const noexcept { return gdtr_; }
  void SetGdtr(const X86DescTable& dt) noexcept { gdtr_ = dt; }
  const X86DescTable& Idtr() const noexcept { return idtr_; }
  void SetIdtr(const X86DescTable& dt) noexcept { idtr_ = dt; }
  const X86SegDesc& Ldtr() const noexcept { return ldtr_; }
  void SetLdtr(const X86SegDesc& desc) noexcept { ldtr_ = desc; }
  const X86SegDesc& Tr() const noexcept { return tr_; }
  void SetTr(const X86SegDesc& desc) noexcept { tr_ = desc; }
  uint8_t Cpl() const noexcept { return cpl_; }
  void SetCpl(uint8_t cpl) noexcept { cpl_ = static_cast<uint8_t>(cpl & 3U); }
  X86ExecMode ExecMode() const noexcept;

  // Direct MSR accessors/mutators used by MMU, trap delivery, and tests.
  uint64_t Efer() const noexcept { return efer_; }
  void SetEfer(uint64_t val) noexcept { efer_ = val; }
  uint64_t Star() const noexcept { return star_; }
  uint64_t Lstar() const noexcept { return lstar_; }
  uint64_t Cstar() const noexcept { return cstar_; }
  uint64_t Sfmask() const noexcept { return sfmask_; }
  uint64_t KernelGsBase() const noexcept { return kernel_gs_base_; }
  uint64_t ApicBase() const noexcept;
  uint64_t TscAux() const noexcept { return tsc_aux_; }
  uint64_t TscAdjust() const noexcept { return tsc_adjust_; }
  uint64_t SysenterCs() const noexcept { return sysenter_cs_; }
  uint64_t SysenterEsp() const noexcept { return sysenter_esp_; }
  uint64_t SysenterEip() const noexcept { return sysenter_eip_; }
  uint64_t Pat() const noexcept { return pat_; }
  uint64_t MtrrDefType() const noexcept { return mtrr_def_type_; }
  uint64_t MiscEnable() const noexcept { return misc_enable_; }

  // Architectural `RDMSR` / `WRMSR` / `SWAPGS`. Returns `false` for `#GP(0)`.
  bool ReadMsr(uint32_t msr, const CpuState& cpu, uint64_t& val_out) const noexcept;
  bool WriteMsr(uint32_t msr, uint64_t val, CpuState& cpu, uint32_t& change_out) noexcept;
  void SwapGs(CpuState& cpu) noexcept;

  // Deterministic `CPUID` leaf/subleaf evaluation.
  X86CpuidResult ExecuteCpuid(uint32_t leaf, uint32_t subleaf) const noexcept;

  // Captures live `X86TbSpecFlags` (`cpl` normalized to `0` for ring 0, `1` otherwise).
  X86TbSpecFlags CaptureSpecFlags(const CpuState& cpu, bool is_straddle, bool allow_pcrel,
                                  uint8_t isa_profile) const noexcept;

  // Optional LAPIC bridge and CPU identification metadata.
  void SetApicTarget(X86ApicTarget* target) noexcept { apic_target_ = target; }
  X86ApicTarget* ApicTarget() const noexcept { return apic_target_; }
  uint32_t CpuId() const noexcept { return cpu_id_; }
  void SetCpuId(uint32_t cpu_id) noexcept { cpu_id_ = cpu_id; }
  uint32_t NumCpus() const noexcept { return num_cpus_; }
  void SetNumCpus(uint32_t num_cpus) noexcept { num_cpus_ = (num_cpus > 0U) ? num_cpus : 1U; }
  const X86CpuFeatures& Features() const noexcept { return features_; }

 private:
  void ResetCommonState(CpuState& cpu) noexcept;

  uint32_t cpu_id_ = 0U;
  uint32_t num_cpus_ = 1U;
  X86CpuFeatures features_{};
  X86ApicTarget* apic_target_ = nullptr;

  uint64_t cr0_ = kX86Cr0Et | kX86Cr0Nw | kX86Cr0Cd;
  uint64_t cr2_ = 0ULL;
  uint64_t cr3_ = 0ULL;
  uint64_t cr4_ = 0ULL;
  uint64_t cr8_ = 0ULL;
  std::array<uint64_t, 8> dr_{};
  X86DebugUnit debug_unit_{};

  std::array<X86SegDesc, 6> segs_{};
  X86DescTable gdtr_{};
  X86DescTable idtr_{};
  X86SegDesc ldtr_{};
  X86SegDesc tr_{};
  uint8_t cpl_ = 0U;

  uint64_t efer_ = 0ULL;
  uint64_t star_ = 0ULL;
  uint64_t lstar_ = 0ULL;
  uint64_t cstar_ = 0ULL;
  uint64_t sfmask_ = 0ULL;
  uint64_t kernel_gs_base_ = 0ULL;
  uint64_t apic_base_ = kDefaultApicBase | kApicBaseBsp;
  uint64_t tsc_aux_ = 0ULL;
  uint64_t tsc_adjust_ = 0ULL;
  uint64_t sysenter_cs_ = 0ULL;
  uint64_t sysenter_esp_ = 0ULL;
  uint64_t sysenter_eip_ = 0ULL;
  uint64_t pat_ = kDefaultPat;
  uint64_t mtrr_def_type_ = kDefaultMtrrDefType;
  uint64_t misc_enable_ = kDefaultMiscEnable;
  X86FpuState fpu_{};
};

}  // namespace prism
