// =============================================================================
// machine/arch/x86_64/x86_gdb.cpp — i386:x86-64 GDB Target XML & Register Bank
// =============================================================================

#include "machine/arch/x86_64/x86_gdb.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#include <fmt/format.h>

#include "core/arch/x86_64/x86_defs.hpp"
#include "core/arch/x86_64/x86_flags.hpp"
#include "core/arch/x86_64/x86_mmu.hpp"
#include "core/arch/x86_64/x86_runtime_helpers.hpp"
#include "core/arch/x86_64/x86_sysregs.hpp"
#include "core/cpu/softfp_f80.hpp"
#include "jit/backend/tb_types.hpp"
#include "machine/cpu_context.hpp"
#include "machine/execution_engine.hpp"

namespace prism {
namespace {

// Maps canonical GNU GDB `i386:x86-64` GPR regnums (`0..15`) to Prism's
// hardware ModR/M `X86Gpr` storage indices in `CpuState::gpr[]`.
constexpr std::array<X86Gpr, 16> kGdbToX86Gpr = {
    X86Gpr::RAX, X86Gpr::RBX, X86Gpr::RCX, X86Gpr::RDX, X86Gpr::RSI, X86Gpr::RDI,
    X86Gpr::RBP, X86Gpr::RSP, X86Gpr::R8,  X86Gpr::R9,  X86Gpr::R10, X86Gpr::R11,
    X86Gpr::R12, X86Gpr::R13, X86Gpr::R14, X86Gpr::R15,
};

constexpr std::array<std::string_view, 16> kGdbGprNames = {
    "rax", "rbx", "rcx", "rdx", "rsi", "rdi", "rbp", "rsp",
    "r8",  "r9",  "r10", "r11", "r12", "r13", "r14", "r15",
};

// Maps canonical GNU GDB segment regnums (`18..23`: `cs, ss, ds, es, fs, gs`)
// to Prism's hardware ModR/M `X86Seg` indices.
constexpr std::array<X86Seg, 6> kGdbToX86Seg = {
    X86Seg::CS, X86Seg::SS, X86Seg::DS, X86Seg::ES, X86Seg::FS, X86Seg::GS,
};

constexpr std::array<std::string_view, 6> kGdbSegNames = {
    "cs", "ss", "ds", "es", "fs", "gs",
};

constexpr std::array<std::string_view, 8> kGdbFpuCtrlNames = {
    "fctrl", "fstat", "ftag", "fiseg", "fioff", "foseg", "fooff", "fop",
};

constexpr std::array<std::string_view, kX86GdbRegSysCount> kGdbSysRegNames = {
    "kernel_gs_base", "cr0",  "cr2",   "cr3",    "cr4",       "cr8",
    "efer",           "star", "lstar", "sfmask", "apic_base", "tsc",
};

constexpr uint16_t kX86FopMask = 0x07FFU;

void StoreLe64(uint64_t val, std::vector<uint8_t>& out) {
  out.resize(8U);
  for (size_t i = 0U; i < 8U; ++i) {
    out[i] = static_cast<uint8_t>((val >> (i * 8U)) & 0xFFULL);
  }
}

void StoreLe32(uint32_t val, std::vector<uint8_t>& out) {
  out.resize(4U);
  for (size_t i = 0U; i < 4U; ++i) {
    out[i] = static_cast<uint8_t>((val >> (i * 8U)) & 0xFFU);
  }
}

uint64_t LoadLe64(std::span<const uint8_t> data) noexcept {
  uint64_t val = 0ULL;
  for (size_t i = 0U; i < 8U; ++i) {
    val |= static_cast<uint64_t>(data[i]) << (i * 8U);
  }
  return val;
}

uint32_t LoadLe32(std::span<const uint8_t> data) noexcept {
  uint32_t val = 0U;
  for (size_t i = 0U; i < 4U; ++i) {
    val |= static_cast<uint32_t>(data[i]) << (i * 8U);
  }
  return val;
}

uint8_t ActivePrivBankFor(const X86SysRegBank& sysregs) noexcept {
  if ((sysregs.Cr0() & kX86Cr0Pg) == 0ULL) {
    return kPrivBankMachine;
  }
  return (sysregs.Cpl() == 3U) ? kPrivBankUser : kPrivBankSupervisor;
}

// Synchronizes SoftTLB banks and optional JIT vaddr/spec/privilege caches after
// debugger mutations to control registers, `EFER`, `APIC_BASE`, or `CS.CPL`.
void SyncAfterSysRegWrite(CpuContext& ctx, const X86SysRegBank& sysregs, X86Mmu& mmu,
                          bool flush_all_tlb, bool sync_spec_and_priv) {
  if (flush_all_tlb) {
    mmu.FlushAllTlb();
  }
  mmu.SyncActiveTlb(ctx.cpu, sysregs);
  if (ctx.engine != nullptr) {
    if (flush_all_tlb) {
      ctx.engine->FlushVaddr(ctx);
    }
    if (sync_spec_and_priv) {
      ctx.engine->FlushSpecVaddr(ctx, /*user_only=*/false, /*fp_only=*/false);
      ctx.engine->SyncPriv(ctx, ActivePrivBankFor(sysregs));
    }
  }
}

std::string BuildCoreXml() {
  std::string xml =
      "<?xml version=\"1.0\"?>\n"
      "<!DOCTYPE feature SYSTEM \"gdb-target.dtd\">\n"
      "<feature name=\"org.gnu.gdb.i386.core\">\n"
      "  <flags id=\"i386_eflags\" size=\"4\">\n"
      "    <field name=\"CF\" start=\"0\" end=\"0\"/>\n"
      "    <field name=\"\" start=\"1\" end=\"1\"/>\n"
      "    <field name=\"PF\" start=\"2\" end=\"2\"/>\n"
      "    <field name=\"AF\" start=\"4\" end=\"4\"/>\n"
      "    <field name=\"ZF\" start=\"6\" end=\"6\"/>\n"
      "    <field name=\"SF\" start=\"7\" end=\"7\"/>\n"
      "    <field name=\"TF\" start=\"8\" end=\"8\"/>\n"
      "    <field name=\"IF\" start=\"9\" end=\"9\"/>\n"
      "    <field name=\"DF\" start=\"10\" end=\"10\"/>\n"
      "    <field name=\"OF\" start=\"11\" end=\"11\"/>\n"
      "    <field name=\"IOPL\" start=\"12\" end=\"13\"/>\n"
      "    <field name=\"NT\" start=\"14\" end=\"14\"/>\n"
      "    <field name=\"RF\" start=\"16\" end=\"16\"/>\n"
      "    <field name=\"VM\" start=\"17\" end=\"17\"/>\n"
      "    <field name=\"AC\" start=\"18\" end=\"18\"/>\n"
      "    <field name=\"VIF\" start=\"19\" end=\"19\"/>\n"
      "    <field name=\"VIP\" start=\"20\" end=\"20\"/>\n"
      "    <field name=\"ID\" start=\"21\" end=\"21\"/>\n"
      "  </flags>\n";

  for (uint32_t i = 0U; i < kGdbGprNames.size(); ++i) {
    // GNU GDB types `rbp` (6) and `rsp` (7) as `data_ptr`, other GPRs as `int64`.
    const char* type_name = (i == 6U || i == 7U) ? "data_ptr" : "int64";
    xml += fmt::format("  <reg name=\"{}\" bitsize=\"64\" type=\"{}\" regnum=\"{}\"/>\n",
                       kGdbGprNames[i], type_name, kX86GdbRegGprBase + i);
  }

  xml += fmt::format(
      "  <reg name=\"rip\" bitsize=\"64\" type=\"code_ptr\" regnum=\"{}\"/>\n"
      "  <reg name=\"eflags\" bitsize=\"32\" type=\"i386_eflags\" regnum=\"{}\"/>\n",
      kX86GdbRegRip, kX86GdbRegEflags);

  for (uint32_t i = 0U; i < kGdbSegNames.size(); ++i) {
    xml += fmt::format("  <reg name=\"{}\" bitsize=\"32\" type=\"int32\" regnum=\"{}\"/>\n",
                       kGdbSegNames[i], kX86GdbRegSegBase + i);
  }

  for (uint32_t i = 0U; i < 8U; ++i) {
    xml += fmt::format("  <reg name=\"st{}\" bitsize=\"80\" type=\"i387_ext\" regnum=\"{}\"/>\n", i,
                       kX86GdbRegStBase + i);
  }

  for (uint32_t i = 0U; i < kGdbFpuCtrlNames.size(); ++i) {
    xml += fmt::format(
        "  <reg name=\"{}\" bitsize=\"32\" type=\"int\" group=\"float\" regnum=\"{}\"/>\n",
        kGdbFpuCtrlNames[i], kX86GdbRegFctrl + i);
  }

  xml += "</feature>\n";
  return xml;
}

std::string BuildSseXml() {
  std::string xml =
      "<?xml version=\"1.0\"?>\n"
      "<!DOCTYPE feature SYSTEM \"gdb-target.dtd\">\n"
      "<feature name=\"org.gnu.gdb.i386.sse\">\n"
      "  <vector id=\"v4f\" type=\"ieee_single\" count=\"4\"/>\n"
      "  <vector id=\"v2d\" type=\"ieee_double\" count=\"2\"/>\n"
      "  <vector id=\"v16i8\" type=\"int8\" count=\"16\"/>\n"
      "  <vector id=\"v8i16\" type=\"int16\" count=\"8\"/>\n"
      "  <vector id=\"v4i32\" type=\"int32\" count=\"4\"/>\n"
      "  <vector id=\"v2i64\" type=\"int64\" count=\"2\"/>\n"
      "  <union id=\"vec128\">\n"
      "    <field name=\"v4_float\" type=\"v4f\"/>\n"
      "    <field name=\"v2_double\" type=\"v2d\"/>\n"
      "    <field name=\"v16_int8\" type=\"v16i8\"/>\n"
      "    <field name=\"v8_int16\" type=\"v8i16\"/>\n"
      "    <field name=\"v4_int32\" type=\"v4i32\"/>\n"
      "    <field name=\"v2_int64\" type=\"v2i64\"/>\n"
      "    <field name=\"uint128\" type=\"uint128\"/>\n"
      "  </union>\n"
      "  <flags id=\"i386_mxcsr\" size=\"4\">\n"
      "    <field name=\"IE\" start=\"0\" end=\"0\"/>\n"
      "    <field name=\"DE\" start=\"1\" end=\"1\"/>\n"
      "    <field name=\"ZE\" start=\"2\" end=\"2\"/>\n"
      "    <field name=\"OE\" start=\"3\" end=\"3\"/>\n"
      "    <field name=\"UE\" start=\"4\" end=\"4\"/>\n"
      "    <field name=\"PE\" start=\"5\" end=\"5\"/>\n"
      "    <field name=\"DAZ\" start=\"6\" end=\"6\"/>\n"
      "    <field name=\"IM\" start=\"7\" end=\"7\"/>\n"
      "    <field name=\"DM\" start=\"8\" end=\"8\"/>\n"
      "    <field name=\"ZM\" start=\"9\" end=\"9\"/>\n"
      "    <field name=\"OM\" start=\"10\" end=\"10\"/>\n"
      "    <field name=\"UM\" start=\"11\" end=\"11\"/>\n"
      "    <field name=\"PM\" start=\"12\" end=\"12\"/>\n"
      "    <field name=\"FZ\" start=\"15\" end=\"15\"/>\n"
      "  </flags>\n";

  for (uint32_t i = 0U; i < 16U; ++i) {
    xml += fmt::format("  <reg name=\"xmm{}\" bitsize=\"128\" type=\"vec128\" regnum=\"{}\"/>\n", i,
                       kX86GdbRegXmmBase + i);
  }

  xml += fmt::format(
      "  <reg name=\"mxcsr\" bitsize=\"32\" type=\"i386_mxcsr\" group=\"vector\" regnum=\"{}\"/>\n"
      "</feature>\n",
      kX86GdbRegMxcsr);
  return xml;
}

std::string BuildSegmentsXml() {
  return fmt::format(
      "<?xml version=\"1.0\"?>\n"
      "<!DOCTYPE feature SYSTEM \"gdb-target.dtd\">\n"
      "<feature name=\"org.gnu.gdb.i386.segments\">\n"
      "  <reg name=\"fs_base\" bitsize=\"64\" type=\"int\" regnum=\"{}\"/>\n"
      "  <reg name=\"gs_base\" bitsize=\"64\" type=\"int\" regnum=\"{}\"/>\n"
      "</feature>\n",
      kX86GdbRegFsBase, kX86GdbRegGsBase);
}

std::string BuildSysRegsXml() {
  std::string xml =
      "<?xml version=\"1.0\"?>\n"
      "<!DOCTYPE feature SYSTEM \"gdb-target.dtd\">\n"
      "<feature name=\"org.prism.x86_64.sysregs\">\n";
  for (uint32_t i = 0U; i < kGdbSysRegNames.size(); ++i) {
    xml += fmt::format("  <reg name=\"{}\" bitsize=\"64\" group=\"system\" regnum=\"{}\"/>\n",
                       kGdbSysRegNames[i], kX86GdbRegSysBase + i);
  }
  xml += "</feature>\n";
  return xml;
}

}  // namespace

std::unordered_map<std::string, std::string> BuildX86GdbTargetXmlMap() {
  std::string target_xml =
      "<?xml version=\"1.0\"?>\n"
      "<!DOCTYPE target SYSTEM \"gdb-target.dtd\">\n"
      "<target version=\"1.0\">\n"
      "  <architecture>i386:x86-64</architecture>\n"
      "  <xi:include href=\"64bit-core.xml\"/>\n"
      "  <xi:include href=\"64bit-sse.xml\"/>\n"
      "  <xi:include href=\"64bit-segments.xml\"/>\n"
      "  <xi:include href=\"x86_64-sysregs.xml\"/>\n"
      "</target>\n";

  return {
      {"target.xml", std::move(target_xml)},     {"64bit-core.xml", BuildCoreXml()},
      {"64bit-sse.xml", BuildSseXml()},          {"64bit-segments.xml", BuildSegmentsXml()},
      {"x86_64-sysregs.xml", BuildSysRegsXml()},
  };
}

size_t X86GdbCoreRegByteSize(uint32_t regnum) noexcept {
  if (regnum <= kX86GdbRegRip) {
    return 8U;
  }
  if (regnum <= kX86GdbRegGs) {
    return 4U;
  }
  if (regnum < kX86GdbRegStBase + 8U) {
    return 10U;
  }
  if (regnum <= kX86GdbRegFop) {
    return 4U;
  }
  if (regnum < kX86GdbRegXmmBase + 16U) {
    return 16U;
  }
  if (regnum == kX86GdbRegMxcsr) {
    return 4U;
  }
  return 0U;
}

bool ReadX86GdbReg(const CpuContext& ctx, const X86SysRegBank& sysregs, const X86RuntimeEnv& env,
                   uint32_t regnum, std::vector<uint8_t>& out) {
  if (regnum < 16U) {
    StoreLe64(ctx.cpu.gpr[static_cast<size_t>(kGdbToX86Gpr[regnum])], out);
    return true;
  }
  if (regnum == kX86GdbRegRip) {
    StoreLe64(ctx.cpu.pc, out);
    return true;
  }
  if (regnum == kX86GdbRegEflags) {
    StoreLe32(static_cast<uint32_t>(ReadMaterializedRflags(ctx.cpu)), out);
    return true;
  }
  if (regnum >= kX86GdbRegSegBase && regnum < kX86GdbRegSegBase + kGdbToX86Seg.size()) {
    const X86Seg seg = kGdbToX86Seg[regnum - kX86GdbRegSegBase];
    StoreLe32(sysregs.Seg(seg).selector, out);
    return true;
  }
  if (regnum >= kX86GdbRegStBase && regnum < kX86GdbRegStBase + 8U) {
    const X86FpuState& fpu = sysregs.Fpu();
    const softfp::Float80& st = fpu.ConstSt(static_cast<uint8_t>(regnum - kX86GdbRegStBase));
    out.resize(10U);
    for (size_t i = 0U; i < 8U; ++i) {
      out[i] = static_cast<uint8_t>((st.mant >> (i * 8U)) & 0xFFULL);
    }
    out[8] = static_cast<uint8_t>(st.sign_exp & 0xFFU);
    out[9] = static_cast<uint8_t>((st.sign_exp >> 8U) & 0xFFU);
    return true;
  }
  if (regnum >= kX86GdbRegFctrl && regnum <= kX86GdbRegFop) {
    const X86FpuState& fpu = sysregs.Fpu();
    switch (regnum) {
      case kX86GdbRegFctrl:
        StoreLe32(fpu.fcw, out);
        return true;
      case kX86GdbRegFstat:
        StoreLe32(fpu.fsw, out);
        return true;
      case kX86GdbRegFtag:
        StoreLe32(fpu.FullTagWord(), out);
        return true;
      case kX86GdbRegFiseg:
        StoreLe32(fpu.fcs, out);
        return true;
      case kX86GdbRegFioff:
        StoreLe32(static_cast<uint32_t>(fpu.fip & 0xFFFF'FFFFULL), out);
        return true;
      case kX86GdbRegFoseg:
        StoreLe32(fpu.fds, out);
        return true;
      case kX86GdbRegFooff:
        StoreLe32(static_cast<uint32_t>(fpu.fdp & 0xFFFF'FFFFULL), out);
        return true;
      case kX86GdbRegFop:
        StoreLe32(fpu.fop & kX86FopMask, out);
        return true;
      default:
        return false;
    }
  }
  if (regnum >= kX86GdbRegXmmBase && regnum < kX86GdbRegXmmBase + 16U) {
    const uint32_t idx = regnum - kX86GdbRegXmmBase;
    const uint64_t lo = ctx.cpu.fpr[idx];
    const uint64_t hi = ctx.cpu.vreg_hi[idx];
    out.resize(16U);
    for (size_t i = 0U; i < 8U; ++i) {
      out[i] = static_cast<uint8_t>((lo >> (i * 8U)) & 0xFFULL);
      out[8U + i] = static_cast<uint8_t>((hi >> (i * 8U)) & 0xFFULL);
    }
    return true;
  }
  if (regnum == kX86GdbRegMxcsr) {
    StoreLe32(static_cast<uint32_t>(X86Mxcsr(ctx.cpu) & kX86MxcsrValidMask), out);
    return true;
  }
  if (regnum == kX86GdbRegFsBase) {
    StoreLe64(X86FsBase(ctx.cpu), out);
    return true;
  }
  if (regnum == kX86GdbRegGsBase) {
    StoreLe64(X86GsBase(ctx.cpu), out);
    return true;
  }
  if (regnum >= kX86GdbRegSysBase && regnum < kX86GdbRegSysBase + kX86GdbRegSysCount) {
    uint64_t val = 0ULL;
    switch (regnum) {
      case kX86GdbRegKernelGsBase:
        if (!sysregs.ReadMsr(kX86MsrKernelGsBase, ctx.cpu, val)) {
          return false;
        }
        break;
      case kX86GdbRegCr0:
        val = sysregs.Cr0();
        break;
      case kX86GdbRegCr2:
        val = sysregs.Cr2();
        break;
      case kX86GdbRegCr3:
        val = sysregs.Cr3();
        break;
      case kX86GdbRegCr4:
        val = sysregs.Cr4();
        break;
      case kX86GdbRegCr8:
        val = sysregs.Cr8();
        break;
      case kX86GdbRegEfer:
        if (!sysregs.ReadMsr(kX86MsrEfer, ctx.cpu, val)) {
          return false;
        }
        break;
      case kX86GdbRegStar:
        if (!sysregs.ReadMsr(kX86MsrStar, ctx.cpu, val)) {
          return false;
        }
        break;
      case kX86GdbRegLstar:
        if (!sysregs.ReadMsr(kX86MsrLstar, ctx.cpu, val)) {
          return false;
        }
        break;
      case kX86GdbRegSfmask:
        if (!sysregs.ReadMsr(kX86MsrSfmask, ctx.cpu, val)) {
          return false;
        }
        break;
      case kX86GdbRegApicBase:
        if (!sysregs.ReadMsr(kX86MsrApicBase, ctx.cpu, val)) {
          return false;
        }
        break;
      case kX86GdbRegTsc: {
        const uint64_t base_tsc = env.tsc_source ? env.tsc_source() : ctx.cpu.instret;
        val = base_tsc + sysregs.TscAdjust();
        break;
      }
      default:
        return false;
    }
    StoreLe64(val, out);
    return true;
  }
  return false;
}

bool WriteX86GdbReg(CpuContext& ctx, X86SysRegBank& sysregs, X86Mmu& mmu, uint32_t regnum,
                    std::span<const uint8_t> data) {
  if (regnum < 16U) {
    if (data.size() != 8U) {
      return false;
    }
    ctx.cpu.gpr[static_cast<size_t>(kGdbToX86Gpr[regnum])] = LoadLe64(data);
    return true;
  }
  if (regnum == kX86GdbRegRip) {
    if (data.size() != 8U) {
      return false;
    }
    ctx.cpu.pc = LoadLe64(data);
    ctx.cpu.next_pc = ctx.cpu.pc;
    return true;
  }
  if (regnum == kX86GdbRegEflags) {
    if (data.size() != 4U) {
      return false;
    }
    const uint64_t old_rflags = X86Rflags(ctx.cpu);
    const uint64_t next_low = static_cast<uint64_t>(LoadLe32(data));
    const uint64_t next_rflags = ((old_rflags & ~0xFFFF'FFFFULL) | next_low) | kX86RflagsReserved1;
    X86Rflags(ctx.cpu) = next_rflags;
    X86CcOpSlot(ctx.cpu) = static_cast<uint64_t>(X86CcOp::EFLAGS);
    if (((old_rflags ^ next_rflags) & (kX86RflagsTf | kX86RflagsRf)) != 0ULL) {
      ctx.cpu.exec_budget = 0;
    }
    mmu.SyncActiveTlb(ctx.cpu, sysregs);
    return true;
  }
  if (regnum >= kX86GdbRegSegBase && regnum < kX86GdbRegSegBase + kGdbToX86Seg.size()) {
    if (data.size() != 4U) {
      return false;
    }
    const X86Seg seg = kGdbToX86Seg[regnum - kX86GdbRegSegBase];
    const uint16_t sel = static_cast<uint16_t>(LoadLe32(data) & 0xFFFFU);
    X86SegDesc desc = sysregs.Seg(seg);

    // True 16-bit Real Mode (`CR0.PE == 0`): update `base = selector << 4` and,
    // for `CS`, preserve the 16-bit logical `IP = cpu.pc - old_cs_base` so
    // linear `cpu.pc` tracks `new_cs_base + ip`.
    if ((sysregs.Cr0() & kX86Cr0Pe) == 0ULL) {
      const uint64_t new_base = static_cast<uint64_t>(sel) << 4;
      if (seg == X86Seg::CS) {
        if (new_base != desc.base) {
          const uint64_t ip = (ctx.cpu.pc - desc.base) & 0xFFFFULL;
          ctx.cpu.pc = new_base + ip;
          ctx.cpu.next_pc = ctx.cpu.pc;
        }
        desc.selector = sel;
        desc.base = new_base;
        sysregs.SetSeg(X86Seg::CS, desc);
      } else {
        desc.selector = sel;
        desc.base = new_base;
        sysregs.SetSeg(seg, desc);
        if (seg == X86Seg::FS) {
          X86FsBase(ctx.cpu) = new_base;
        } else if (seg == X86Seg::GS) {
          X86GsBase(ctx.cpu) = new_base;
        }
      }
      return true;
    }

    // Long Mode / Protected Mode: preserve the hidden flat descriptor cache
    // (`base`/`limit`/`flags`) and keep `CS` RPL synchronized with `sysregs.Cpl()`.
    desc.selector = sel;
    sysregs.SetSeg(seg, desc);
    if (seg == X86Seg::CS) {
      const uint8_t new_cpl = static_cast<uint8_t>(sel & 3U);
      if (new_cpl != sysregs.Cpl()) {
        sysregs.SetCpl(new_cpl);
        ctx.cpu.priv = (new_cpl == 3U) ? PrivMode::USER : PrivMode::SUPERVISOR;
        SyncAfterSysRegWrite(ctx, sysregs, mmu, /*flush_all_tlb=*/false,
                             /*sync_spec_and_priv=*/true);
      }
    }
    return true;
  }
  if (regnum >= kX86GdbRegStBase && regnum < kX86GdbRegStBase + 8U) {
    if (data.size() != 10U) {
      return false;
    }
    X86FpuState& fpu = sysregs.Fpu();
    const uint8_t phys = fpu.PhysIndex(static_cast<uint8_t>(regnum - kX86GdbRegStBase));
    softfp::Float80 v{};
    v.mant = LoadLe64(data.subspan(0U, 8U));
    v.sign_exp = static_cast<uint16_t>(data[8]) |
                 static_cast<uint16_t>(static_cast<uint16_t>(data[9]) << 8U);
    fpu.st_phys[phys] = v;
    // Mark slot non-empty unconditionally so standalone `P` writes of `+0.0`
    // and `-0.0` behave identically (`G` restores `ftag` afterward at reg 34).
    fpu.SetNonEmpty(phys);
    return true;
  }
  if (regnum >= kX86GdbRegFctrl && regnum <= kX86GdbRegFop) {
    if (data.size() != 4U) {
      return false;
    }
    const uint32_t raw = LoadLe32(data);
    X86FpuState& fpu = sysregs.Fpu();
    switch (regnum) {
      case kX86GdbRegFctrl:
        fpu.fcw = static_cast<uint16_t>(raw & 0xFFFFU);
        return true;
      case kX86GdbRegFstat:
        fpu.fsw = static_cast<uint16_t>(raw & 0xFFFFU);
        return true;
      case kX86GdbRegFtag:
        fpu.SetFullTagWord(static_cast<uint16_t>(raw & 0xFFFFU));
        return true;
      case kX86GdbRegFiseg:
        fpu.fcs = static_cast<uint16_t>(raw & 0xFFFFU);
        return true;
      case kX86GdbRegFioff:
        fpu.fip = (fpu.fip & ~0xFFFF'FFFFULL) | static_cast<uint64_t>(raw);
        return true;
      case kX86GdbRegFoseg:
        fpu.fds = static_cast<uint16_t>(raw & 0xFFFFU);
        return true;
      case kX86GdbRegFooff:
        fpu.fdp = (fpu.fdp & ~0xFFFF'FFFFULL) | static_cast<uint64_t>(raw);
        return true;
      case kX86GdbRegFop:
        fpu.fop = static_cast<uint16_t>(raw & kX86FopMask);
        return true;
      default:
        return false;
    }
  }
  if (regnum >= kX86GdbRegXmmBase && regnum < kX86GdbRegXmmBase + 16U) {
    if (data.size() != 16U) {
      return false;
    }
    const uint32_t idx = regnum - kX86GdbRegXmmBase;
    ctx.cpu.fpr[idx] = LoadLe64(data.subspan(0U, 8U));
    ctx.cpu.vreg_hi[idx] = LoadLe64(data.subspan(8U, 8U));
    return true;
  }
  if (regnum == kX86GdbRegMxcsr) {
    if (data.size() != 4U) {
      return false;
    }
    X86Mxcsr(ctx.cpu) = static_cast<uint64_t>(LoadLe32(data) & kX86MxcsrValidMask);
    return true;
  }
  if (regnum == kX86GdbRegFsBase) {
    if (data.size() != 8U) {
      return false;
    }
    const uint64_t val = LoadLe64(data);
    if (!IsCanonicalX86Addr(val)) {
      return false;
    }
    X86FsBase(ctx.cpu) = val;
    return true;
  }
  if (regnum == kX86GdbRegGsBase) {
    if (data.size() != 8U) {
      return false;
    }
    const uint64_t val = LoadLe64(data);
    if (!IsCanonicalX86Addr(val)) {
      return false;
    }
    X86GsBase(ctx.cpu) = val;
    return true;
  }
  if (regnum >= kX86GdbRegSysBase && regnum < kX86GdbRegSysBase + kX86GdbRegSysCount) {
    if (data.size() != 8U) {
      return false;
    }
    const uint64_t val = LoadLe64(data);
    uint32_t change_flags = x86_sysreg_change::kNone;

    switch (regnum) {
      case kX86GdbRegKernelGsBase:
        return sysregs.WriteMsr(kX86MsrKernelGsBase, val, ctx.cpu, change_flags);
      case kX86GdbRegCr0: {
        const X86SysRegWriteResult res = sysregs.WriteCr0(val);
        if (!res.ok) {
          return false;
        }
        SyncAfterSysRegWrite(ctx, sysregs, mmu, /*flush_all_tlb=*/true,
                             /*sync_spec_and_priv=*/true);
        return true;
      }
      case kX86GdbRegCr2:
        return sysregs.WriteCr2(val).ok;
      case kX86GdbRegCr3: {
        const X86SysRegWriteResult res = sysregs.WriteCr3(val);
        if (!res.ok) {
          return false;
        }
        SyncAfterSysRegWrite(ctx, sysregs, mmu, /*flush_all_tlb=*/true,
                             /*sync_spec_and_priv=*/true);
        return true;
      }
      case kX86GdbRegCr4: {
        const X86SysRegWriteResult res = sysregs.WriteCr4(val);
        if (!res.ok) {
          return false;
        }
        SyncAfterSysRegWrite(ctx, sysregs, mmu, /*flush_all_tlb=*/true,
                             /*sync_spec_and_priv=*/true);
        return true;
      }
      case kX86GdbRegCr8:
        return sysregs.WriteCr8(val).ok;
      case kX86GdbRegEfer:
        if (!sysregs.WriteMsr(kX86MsrEfer, val, ctx.cpu, change_flags)) {
          return false;
        }
        SyncAfterSysRegWrite(ctx, sysregs, mmu, /*flush_all_tlb=*/true,
                             /*sync_spec_and_priv=*/true);
        return true;
      case kX86GdbRegStar:
        return sysregs.WriteMsr(kX86MsrStar, val, ctx.cpu, change_flags);
      case kX86GdbRegLstar:
        return sysregs.WriteMsr(kX86MsrLstar, val, ctx.cpu, change_flags);
      case kX86GdbRegSfmask:
        return sysregs.WriteMsr(kX86MsrSfmask, val, ctx.cpu, change_flags);
      case kX86GdbRegApicBase:
        if (!sysregs.WriteMsr(kX86MsrApicBase, val, ctx.cpu, change_flags)) {
          return false;
        }
        if ((change_flags & x86_sysreg_change::kTlbFlushAll) != 0U) {
          SyncAfterSysRegWrite(ctx, sysregs, mmu, /*flush_all_tlb=*/true,
                               /*sync_spec_and_priv=*/false);
        }
        return true;
      case kX86GdbRegTsc:
        // Monotonic SMP wall-clock TSC is read-only (mirroring AArch64 `cntvct_el0`).
        return false;
      default:
        return false;
    }
  }
  return false;
}

}  // namespace prism
