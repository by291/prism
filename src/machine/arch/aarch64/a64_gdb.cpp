// =============================================================================
// machine/arch/aarch64/a64_gdb.cpp — AArch64 GDB Target XML & Register Bank
// =============================================================================

#include "machine/arch/aarch64/a64_gdb.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#include <fmt/format.h>

#include "core/arch/aarch64/a64_defs.hpp"
#include "core/arch/aarch64/a64_mmu.hpp"
#include "core/arch/aarch64/a64_sysregs.hpp"
#include "core/endian.hpp"
#include "jit/backend/tb_types.hpp"
#include "machine/cpu_context.hpp"
#include "machine/execution_engine.hpp"

namespace prism {
namespace {

void WriteLe64(uint64_t val, std::vector<uint8_t>& out) {
  out.resize(8U);
  StoreLe64(out.data(), val);
}

void WriteLe32(uint32_t val, std::vector<uint8_t>& out) {
  out.resize(4U);
  StoreLe32(out.data(), val);
}

uint8_t ActivePrivBankFor(const CpuState& cpu) noexcept {
  return (a64::CurrentEl(A64Pstate(cpu)) == 0U) ? kPrivBankUser : kPrivBankSupervisor;
}

}  // namespace

std::unordered_map<std::string, std::string> BuildA64GdbTargetXmlMap() {
  // Full AArch64 GDB Target XML covering core (`X0..X30`, `SP`, `PC`, 32-bit
  // `CPSR`), FPU/NEON (`V0..V31` using standard `aarch64v` union types, `FPSR`,
  // `FPCR`), and included `aarch64-sysregs.xml` (EL1/EL0 debugging sysregs).
  std::string target_xml =
      "<?xml version=\"1.0\"?>\n"
      "<!DOCTYPE target SYSTEM \"gdb-target.dtd\">\n"
      "<target version=\"1.0\">\n"
      "  <architecture>aarch64</architecture>\n"
      "  <feature name=\"org.gnu.gdb.aarch64.core\">\n";
  for (uint32_t i = 0; i <= 30U; ++i) {
    target_xml += fmt::format("    <reg name=\"x{}\" bitsize=\"64\" regnum=\"{}\"/>\n", i, i);
  }
  target_xml +=
      "    <reg name=\"sp\" bitsize=\"64\" type=\"data_ptr\" regnum=\"31\"/>\n"
      "    <reg name=\"pc\" bitsize=\"64\" type=\"code_ptr\" regnum=\"32\"/>\n"
      "    <reg name=\"cpsr\" bitsize=\"32\" regnum=\"33\"/>\n"
      "  </feature>\n"
      "  <feature name=\"org.gnu.gdb.aarch64.fpu\">\n"
      "    <vector id=\"v2d\" type=\"ieee_double\" count=\"2\"/>\n"
      "    <vector id=\"v2u\" type=\"uint64\" count=\"2\"/>\n"
      "    <vector id=\"v2i\" type=\"int64\" count=\"2\"/>\n"
      "    <vector id=\"v4f\" type=\"ieee_single\" count=\"4\"/>\n"
      "    <vector id=\"v4u\" type=\"uint32\" count=\"4\"/>\n"
      "    <vector id=\"v4i\" type=\"int32\" count=\"4\"/>\n"
      "    <vector id=\"v8u\" type=\"uint16\" count=\"8\"/>\n"
      "    <vector id=\"v8i\" type=\"int16\" count=\"8\"/>\n"
      "    <vector id=\"v16u\" type=\"uint8\" count=\"16\"/>\n"
      "    <vector id=\"v16i\" type=\"int8\" count=\"16\"/>\n"
      "    <vector id=\"v1u\" type=\"uint128\" count=\"1\"/>\n"
      "    <vector id=\"v1i\" type=\"int128\" count=\"1\"/>\n"
      "    <union id=\"vnd\">\n"
      "      <field name=\"f\" type=\"v2d\"/>\n"
      "      <field name=\"u\" type=\"v2u\"/>\n"
      "      <field name=\"s\" type=\"v2i\"/>\n"
      "    </union>\n"
      "    <union id=\"vns\">\n"
      "      <field name=\"f\" type=\"v4f\"/>\n"
      "      <field name=\"u\" type=\"v4u\"/>\n"
      "      <field name=\"s\" type=\"v4i\"/>\n"
      "    </union>\n"
      "    <union id=\"vnh\">\n"
      "      <field name=\"u\" type=\"v8u\"/>\n"
      "      <field name=\"s\" type=\"v8i\"/>\n"
      "    </union>\n"
      "    <union id=\"vnb\">\n"
      "      <field name=\"u\" type=\"v16u\"/>\n"
      "      <field name=\"s\" type=\"v16i\"/>\n"
      "    </union>\n"
      "    <union id=\"vnq\">\n"
      "      <field name=\"u\" type=\"v1u\"/>\n"
      "      <field name=\"s\" type=\"v1i\"/>\n"
      "    </union>\n"
      "    <union id=\"aarch64v\">\n"
      "      <field name=\"d\" type=\"vnd\"/>\n"
      "      <field name=\"s\" type=\"vns\"/>\n"
      "      <field name=\"h\" type=\"vnh\"/>\n"
      "      <field name=\"b\" type=\"vnb\"/>\n"
      "      <field name=\"q\" type=\"vnq\"/>\n"
      "    </union>\n";
  for (uint32_t i = 0; i < 32U; ++i) {
    target_xml +=
        fmt::format("    <reg name=\"v{}\" bitsize=\"128\" type=\"aarch64v\" regnum=\"{}\"/>\n", i,
                    kA64GdbRegV0 + i);
  }
  target_xml +=
      "    <reg name=\"fpsr\" bitsize=\"32\" regnum=\"66\"/>\n"
      "    <reg name=\"fpcr\" bitsize=\"32\" regnum=\"67\"/>\n"
      "  </feature>\n"
      "  <xi:include href=\"aarch64-sysregs.xml\"/>\n"
      "</target>\n";

  static constexpr std::array<std::string_view, kA64GdbRegSysCount> kSysRegNames = {
      "sctlr_el1", "ttbr0_el1",  "ttbr1_el1",    "tcr_el1",       "mair_el1",
      "vbar_el1",  "elr_el1",    "spsr_el1",     "esr_el1",       "far_el1",
      "sp_el0",    "sp_el1",     "tpidr_el0",    "tpidr_el1",     "mpidr_el1",
      "currentel", "cntvct_el0", "cntv_ctl_el0", "cntv_cval_el0",
  };
  std::string sysregs_xml =
      "<?xml version=\"1.0\"?>\n"
      "<!DOCTYPE feature SYSTEM \"gdb-target.dtd\">\n"
      "<feature name=\"org.prism.aarch64.sysregs\">\n";
  for (uint32_t i = 0U; i < kSysRegNames.size(); ++i) {
    sysregs_xml +=
        fmt::format("  <reg name=\"{}\" bitsize=\"64\" group=\"system\" regnum=\"{}\"/>\n",
                    kSysRegNames[i], kA64GdbRegSysBase + i);
  }
  sysregs_xml += "</feature>\n";

  return {
      {"target.xml", std::move(target_xml)},
      {"aarch64-sysregs.xml", std::move(sysregs_xml)},
  };
}

size_t A64GdbCoreRegByteSize(uint32_t regnum) noexcept {
  if (regnum < kA64GdbRegCpsr) {
    return 8U;
  }
  if (regnum == kA64GdbRegCpsr) {
    return 4U;
  }
  return 0U;
}

bool ReadA64GdbReg(const CpuContext& ctx, const A64SysRegBank& sysregs, uint32_t regnum,
                   std::vector<uint8_t>& out) {
  if (regnum <= 31U) {
    WriteLe64(ctx.cpu.gpr[regnum], out);
    return true;
  }
  if (regnum == kA64GdbRegPc) {
    WriteLe64(ctx.cpu.pc, out);
    return true;
  }
  if (regnum == kA64GdbRegCpsr) {
    const uint32_t cpsr = static_cast<uint32_t>((A64Pstate(ctx.cpu) & ~a64::kPstateNzcvMask) |
                                                (A64Nzcv(ctx.cpu) & a64::kPstateNzcvMask));
    WriteLe32(cpsr, out);
    return true;
  }
  if (regnum >= kA64GdbRegV0 && regnum < kA64GdbRegV0 + 32U) {
    const uint32_t v = regnum - kA64GdbRegV0;
    out.resize(16U);
    StoreLe64(out.data(), ctx.cpu.vreg_lo[v]);
    StoreLe64(out.data() + 8U, ctx.cpu.vreg_hi[v]);
    return true;
  }
  if (regnum == kA64GdbRegFpsr) {
    WriteLe32(A64Fpsr(ctx.cpu), out);
    return true;
  }
  if (regnum == kA64GdbRegFpcr) {
    WriteLe32(A64Fpcr(ctx.cpu), out);
    return true;
  }
  if (regnum >= kA64GdbRegSysBase && regnum < kA64GdbRegSysBase + kA64GdbRegSysCount) {
    const bool uses_sp_el1 = a64::UsesSpElx(A64Pstate(ctx.cpu));
    uint64_t val = 0ULL;
    switch (regnum - kA64GdbRegSysBase) {
      case 0U:  // sctlr_el1
        val = sysregs.SctlrEl1();
        break;
      case 1U:  // ttbr0_el1
        val = sysregs.Ttbr0El1();
        break;
      case 2U:  // ttbr1_el1
        val = sysregs.Ttbr1El1();
        break;
      case 3U:  // tcr_el1
        val = sysregs.TcrEl1();
        break;
      case 4U:  // mair_el1
        val = sysregs.MairEl1();
        break;
      case 5U:  // vbar_el1
        val = sysregs.VbarEl1();
        break;
      case 6U:  // elr_el1
        val = sysregs.ElrEl1();
        break;
      case 7U:  // spsr_el1
        val = sysregs.SpsrEl1();
        break;
      case 8U:  // esr_el1
        val = sysregs.EsrEl1();
        break;
      case 9U:  // far_el1
        val = sysregs.FarEl1();
        break;
      case 10U:  // sp_el0 (active in `gpr[31]` when EL0 or EL1t)
        val = uses_sp_el1 ? A64SpEl0(ctx.cpu) : ctx.cpu.gpr[31];
        break;
      case 11U:  // sp_el1 (active in `gpr[31]` when EL1h)
        val = uses_sp_el1 ? ctx.cpu.gpr[31] : sysregs.SpEl1Shadow();
        break;
      case 12U:  // tpidr_el0
        val = A64TpidrEl0(ctx.cpu);
        break;
      case 13U:  // tpidr_el1
        val = A64TpidrEl1(ctx.cpu);
        break;
      case 14U:  // mpidr_el1
        val = sysregs.MpidrEl1();
        break;
      case 15U:  // currentel
        val = static_cast<uint64_t>(a64::CurrentEl(A64Pstate(ctx.cpu))) << 2;
        break;
      case 16U:  // cntvct_el0
        val = sysregs.CounterNow();
        break;
      case 17U:  // cntv_ctl_el0
        val = sysregs.CntvCtlEl0();
        break;
      case 18U:  // cntv_cval_el0
        val = sysregs.CntvCvalEl0();
        break;
      default:
        return false;
    }
    WriteLe64(val, out);
    return true;
  }
  return false;
}

bool WriteA64GdbReg(CpuContext& ctx, A64SysRegBank& sysregs, A64Mmu& mmu, uint32_t regnum,
                    std::span<const uint8_t> data) {
  if (regnum <= 31U) {
    if (data.size() != 8U) {
      return false;
    }
    ctx.cpu.gpr[regnum] = LoadLe64(data.data());
    return true;
  }
  if (regnum == kA64GdbRegPc) {
    if (data.size() != 8U) {
      return false;
    }
    ctx.cpu.pc = LoadLe64(data.data());
    ctx.cpu.next_pc = ctx.cpu.pc;
    return true;
  }
  if (regnum == kA64GdbRegCpsr) {
    if (data.size() != 4U) {
      return false;
    }
    const uint64_t raw = LoadLe32(data.data());
    uint64_t& pstate = A64Pstate(ctx.cpu);
    const uint64_t old_pstate = pstate;
    const uint64_t new_el =
        ((raw & a64::kPstateElMask) == a64::kPstateEl0) ? a64::kPstateEl0 : a64::kPstateEl1;
    const uint64_t new_spsel = (new_el == a64::kPstateEl0) ? 0ULL : (raw & a64::kPstateSpSel);
    const uint64_t new_pstate =
        new_el | new_spsel | (raw & (a64::kPstateDaifMask | a64::kPstatePan | a64::kPstateSs));

    sysregs.SwapSpForTransition(ctx.cpu, a64::CurrentEl(old_pstate), a64::UsesSpElx(old_pstate),
                                a64::CurrentEl(new_pstate), a64::UsesSpElx(new_pstate));
    pstate = new_pstate;
    A64Nzcv(ctx.cpu) = raw & a64::kPstateNzcvMask;
    if (((old_pstate ^ new_pstate) & (a64::kPstateSs | a64::kPstateD)) != 0ULL) {
      ctx.cpu.exec_budget = 0;
    }
    mmu.SyncActiveTlb(ctx.cpu, sysregs);
    if (ctx.engine != nullptr) {
      ctx.engine->SyncPriv(ctx, ActivePrivBankFor(ctx.cpu));
    }
    return true;
  }
  if (regnum >= kA64GdbRegV0 && regnum < kA64GdbRegV0 + 32U) {
    if (data.size() != 16U) {
      return false;
    }
    const uint32_t v = regnum - kA64GdbRegV0;
    ctx.cpu.vreg_lo[v] = LoadLe64(data.data());
    ctx.cpu.vreg_hi[v] = LoadLe64(data.data() + 8U);
    return true;
  }
  if (regnum == kA64GdbRegFpsr) {
    if (data.size() != 4U) {
      return false;
    }
    SetA64Fpsr(ctx.cpu, LoadLe32(data.data()));
    return true;
  }
  if (regnum == kA64GdbRegFpcr) {
    if (data.size() != 4U) {
      return false;
    }
    SetA64Fpcr(ctx.cpu, LoadLe32(data.data()));
    return true;
  }
  if (regnum >= kA64GdbRegSysBase && regnum < kA64GdbRegSysBase + kA64GdbRegSysCount) {
    if (data.size() != 8U) {
      return false;
    }
    const uint64_t val = LoadLe64(data.data());
    const bool uses_sp_el1 = a64::UsesSpElx(A64Pstate(ctx.cpu));
    switch (regnum - kA64GdbRegSysBase) {
      case 5U:  // vbar_el1
        sysregs.SetVbarEl1(val);
        return true;
      case 6U:  // elr_el1
        sysregs.SetElrEl1(val);
        return true;
      case 7U:  // spsr_el1
        sysregs.SetSpsrEl1(val);
        return true;
      case 10U:  // sp_el0
        if (uses_sp_el1) {
          A64SpEl0(ctx.cpu) = val;
        } else {
          ctx.cpu.gpr[31] = val;
        }
        return true;
      case 11U:  // sp_el1
        if (uses_sp_el1) {
          ctx.cpu.gpr[31] = val;
        } else {
          sysregs.SetSpEl1Shadow(val);
        }
        return true;
      case 12U:  // tpidr_el0
        A64TpidrEl0(ctx.cpu) = val;
        return true;
      case 13U:  // tpidr_el1
        A64TpidrEl1(ctx.cpu) = val;
        return true;
      default:
        // Read-only / MMU-structural sysregs are ignored safely rather than
        // returning an RSP error on bulk register restore.
        return true;
    }
  }
  return false;
}

}  // namespace prism
