// =============================================================================
// machine/arch/riscv/riscv_gdb.cpp — RISC-V RV64 GDB Target XML & Register Bank
// =============================================================================

#include "machine/arch/riscv/riscv_gdb.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <utility>

#include <fmt/format.h>

#include "core/arch/riscv/csr.hpp"
#include "core/arch/riscv/mmu.hpp"
#include "core/arch/riscv/runtime_helpers.hpp"
#include "core/arch/riscv/rv_defs.hpp"
#include "core/endian.hpp"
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

}  // namespace

std::vector<GdbCsrEntry> BuildDefaultGdbCsrList(const IsaConfig& isa) {
  const std::span<const CsrMeta> builtins = CsrBank::BuiltinCsrs();
  std::vector<GdbCsrEntry> csrs;
  csrs.reserve(builtins.size());

  for (const CsrMeta& meta : builtins) {
    if (!CsrBank::IsImplementedForIsa(meta, isa)) {
      continue;
    }
    if (meta.name == nullptr || meta.name[0] == '\0') {
      continue;
    }
    csrs.push_back(GdbCsrEntry{meta.addr, meta.name});
  }

  return csrs;
}

std::unordered_map<std::string, std::string> BuildGdbTargetXmlMap(
    const IsaConfig& isa, std::span<const GdbCsrEntry> csrs) {
  std::unordered_map<std::string, std::string> xml_docs;
  const bool has_f = isa.Has(IsaExt::F);
  const bool has_d = isa.Has(IsaExt::D);

  // 1. Top-level `target.xml` tying together architecture and feature annexes.
  std::string target_xml =
      "<?xml version=\"1.0\"?>\n"
      "<!DOCTYPE target SYSTEM \"gdb-target.dtd\">\n"
      "<target version=\"1.0\">\n"
      "  <architecture>riscv:rv64</architecture>\n"
      "  <xi:include href=\"riscv-64bit-cpu.xml\"/>\n";
  if (has_f) {
    target_xml += "  <xi:include href=\"riscv-64bit-fpu.xml\"/>\n";
  }
  target_xml +=
      "  <xi:include href=\"riscv-64bit-virtual.xml\"/>\n"
      "  <xi:include href=\"riscv-64bit-csr.xml\"/>\n"
      "</target>\n";
  xml_docs["target.xml"] = std::move(target_xml);

  // 2. Core integer GPRs (`0..31`) + `pc` (`32`).
  static constexpr std::array<std::pair<const char*, const char*>, 33> kCpuRegs{{
      {"zero", "int"},    {"ra", "code_ptr"}, {"sp", "data_ptr"}, {"gp", "data_ptr"},
      {"tp", "data_ptr"}, {"t0", "int"},      {"t1", "int"},      {"t2", "int"},
      {"fp", "data_ptr"}, {"s1", "int"},      {"a0", "int"},      {"a1", "int"},
      {"a2", "int"},      {"a3", "int"},      {"a4", "int"},      {"a5", "int"},
      {"a6", "int"},      {"a7", "int"},      {"s2", "int"},      {"s3", "int"},
      {"s4", "int"},      {"s5", "int"},      {"s6", "int"},      {"s7", "int"},
      {"s8", "int"},      {"s9", "int"},      {"s10", "int"},     {"s11", "int"},
      {"t3", "int"},      {"t4", "int"},      {"t5", "int"},      {"t6", "int"},
      {"pc", "code_ptr"},
  }};

  std::string cpu_xml =
      "<?xml version=\"1.0\"?>\n"
      "<!DOCTYPE feature SYSTEM \"gdb-target.dtd\">\n"
      "<feature name=\"org.gnu.gdb.riscv.cpu\">\n";
  for (uint32_t i = 0; i < kCpuRegs.size(); ++i) {
    cpu_xml += fmt::format("  <reg name=\"{}\" bitsize=\"64\" type=\"{}\" regnum=\"{}\"/>\n",
                           kCpuRegs[i].first, kCpuRegs[i].second, i);
  }
  cpu_xml += "</feature>\n";
  xml_docs["riscv-64bit-cpu.xml"] = std::move(cpu_xml);

  // 3. Floating-point registers (`33..64`) when `IsaExt::F` is enabled.
  if (has_f) {
    static constexpr std::array<const char*, 32> kFprNames{
        "ft0", "ft1", "ft2", "ft3", "ft4",  "ft5",  "ft6", "ft7", "fs0",  "fs1",  "fa0",
        "fa1", "fa2", "fa3", "fa4", "fa5",  "fa6",  "fa7", "fs2", "fs3",  "fs4",  "fs5",
        "fs6", "fs7", "fs8", "fs9", "fs10", "fs11", "ft8", "ft9", "ft10", "ft11",
    };

    std::string fpu_xml =
        "<?xml version=\"1.0\"?>\n"
        "<!DOCTYPE feature SYSTEM \"gdb-target.dtd\">\n"
        "<feature name=\"org.gnu.gdb.riscv.fpu\">\n";
    if (has_d) {
      fpu_xml +=
          "  <union id=\"riscv_double\">\n"
          "    <field name=\"float\" type=\"ieee_single\"/>\n"
          "    <field name=\"double\" type=\"ieee_double\"/>\n"
          "  </union>\n";
    }
    for (uint32_t i = 0; i < kFprNames.size(); ++i) {
      if (has_d) {
        fpu_xml +=
            fmt::format("  <reg name=\"{}\" bitsize=\"64\" type=\"riscv_double\" regnum=\"{}\"/>\n",
                        kFprNames[i], kGdbRegFprBase + i);
      } else {
        fpu_xml +=
            fmt::format("  <reg name=\"{}\" bitsize=\"32\" type=\"ieee_single\" regnum=\"{}\"/>\n",
                        kFprNames[i], kGdbRegFprBase + i);
      }
    }
    fpu_xml += "</feature>\n";
    xml_docs["riscv-64bit-fpu.xml"] = std::move(fpu_xml);
  }

  // 4. Virtual privilege register (`priv` at regnum `65`).
  xml_docs["riscv-64bit-virtual.xml"] = fmt::format(
      "<?xml version=\"1.0\"?>\n"
      "<!DOCTYPE feature SYSTEM \"gdb-target.dtd\">\n"
      "<feature name=\"org.gnu.gdb.riscv.virtual\">\n"
      "  <reg name=\"priv\" bitsize=\"64\" regnum=\"{}\"/>\n"
      "</feature>\n",
      kGdbRegPriv);

  // 5. Architectural CSRs at canonical `65 + csr_addr`.
  std::string csr_xml =
      "<?xml version=\"1.0\"?>\n"
      "<!DOCTYPE feature SYSTEM \"gdb-target.dtd\">\n"
      "<feature name=\"org.gnu.gdb.riscv.csr\">\n";
  for (const GdbCsrEntry& entry : csrs) {
    if (entry.name == nullptr || entry.name[0] == '\0') {
      continue;
    }
    csr_xml += fmt::format("  <reg name=\"{}\" bitsize=\"64\" regnum=\"{}\"/>\n", entry.name,
                           kGdbRegCsrBase + static_cast<uint32_t>(entry.addr));
  }
  csr_xml += "</feature>\n";
  xml_docs["riscv-64bit-csr.xml"] = std::move(csr_xml);

  return xml_docs;
}

bool ReadRiscvGdbReg(const CpuContext& ctx, const CsrBank& csrs, const IsaConfig& schema_isa,
                     const std::unordered_set<uint16_t>& schema_csr_addrs, uint32_t regnum,
                     std::vector<uint8_t>& out) {
  if (regnum < kGdbRegCountGpr) {
    WriteLe64(ctx.cpu.gpr[regnum], out);
    return true;
  }

  if (regnum == kGdbRegPc) {
    WriteLe64(ctx.cpu.pc, out);
    return true;
  }

  if (regnum >= kGdbRegFprBase && regnum < kGdbRegFprBase + kGdbRegCountFpr) {
    if (!schema_isa.Has(IsaExt::F)) {
      return false;
    }
    // On heterogeneous boards (e.g., FU540 E51 Hart 0 without F/D), return 0
    // for Target-XML-advertised FPRs so `info all-registers` never fails.
    const uint64_t raw =
        csrs.Isa().Has(IsaExt::F) ? ctx.cpu.vreg_lo[regnum - kGdbRegFprBase] : 0ULL;
    if (schema_isa.Has(IsaExt::D)) {
      WriteLe64(raw, out);
    } else {
      WriteLe32(static_cast<uint32_t>(raw), out);
    }
    return true;
  }

  if (regnum == kGdbRegPriv) {
    WriteLe64(static_cast<uint64_t>(csrs.Priv()), out);
    return true;
  }

  if (regnum > kGdbRegCsrBase && regnum < kGdbRegCsrBase + CsrBank::kCsrSpaceSize) {
    const uint16_t addr = static_cast<uint16_t>(regnum - kGdbRegCsrBase);
    const CsrResult res = csrs.DebugRead(addr, ctx.cpu);
    if (!res.ok) {
      // Unavailable-as-zero for CSRs advertised in the shared Target XML
      // (e.g., S-mode or FP CSRs queried while focused on Hart 0 E51).
      if (schema_csr_addrs.contains(addr)) {
        WriteLe64(0ULL, out);
        return true;
      }
      return false;
    }
    WriteLe64(res.value, out);
    return true;
  }

  return false;
}

bool WriteRiscvGdbReg(CpuContext& ctx, CsrBank& csrs, Mmu& mmu, RuntimeEnv& env,
                      const IsaConfig& schema_isa, uint32_t regnum, std::span<const uint8_t> data) {
  if (regnum == 0U) {
    return data.size() == 8U;  // `x0` is architecturally hardwired to zero.
  }

  if (regnum < kGdbRegCountGpr) {
    if (data.size() != 8U) {
      return false;
    }
    ctx.cpu.gpr[regnum] = LoadLe64(data.data());
    return true;
  }

  if (regnum == kGdbRegPc) {
    if (data.size() != 8U) {
      return false;
    }
    ctx.cpu.pc = LoadLe64(data.data());
    env.wfi_requested = false;
    return true;
  }

  if (regnum >= kGdbRegFprBase && regnum < kGdbRegFprBase + kGdbRegCountFpr) {
    if (!schema_isa.Has(IsaExt::F) || !csrs.Isa().Has(IsaExt::F)) {
      return false;
    }

    const size_t idx = regnum - kGdbRegFprBase;
    if (schema_isa.Has(IsaExt::D)) {
      if (data.size() != 8U) {
        return false;
      }
      ctx.cpu.vreg_lo[idx] = LoadLe64(data.data());
    } else {
      if (data.size() != 4U) {
        return false;
      }
      // NaN-box single-precision writes into 64-bit FPR storage.
      ctx.cpu.vreg_lo[idx] =
          0xFFFF'FFFF'0000'0000ULL | static_cast<uint64_t>(LoadLe32(data.data()));
    }

    if (csrs.MarkFsDirty() && ctx.engine != nullptr) {
      ctx.engine->FlushVaddr(ctx);
    }
    return true;
  }

  if (regnum == kGdbRegPriv) {
    if (data.size() != 8U) {
      return false;
    }

    const uint64_t val = LoadLe64(data.data());
    if (val != static_cast<uint64_t>(PrivMode::USER) &&
        val != static_cast<uint64_t>(PrivMode::SUPERVISOR) &&
        val != static_cast<uint64_t>(PrivMode::MACHINE)) {
      return false;
    }
    if (val == static_cast<uint64_t>(PrivMode::SUPERVISOR) && !csrs.Isa().HasSupervisor()) {
      return false;
    }
    if (val == static_cast<uint64_t>(PrivMode::USER) && !csrs.Isa().HasUser()) {
      return false;
    }

    csrs.SetPriv(static_cast<PrivMode>(val));
    mmu.SyncActiveTlb(ctx.cpu, csrs);
    if (ctx.engine != nullptr) {
      ctx.engine->SyncPriv(ctx, RvPrivBankIndex(csrs.Priv()));
    }
    return true;
  }

  if (regnum > kGdbRegCsrBase && regnum < kGdbRegCsrBase + CsrBank::kCsrSpaceSize) {
    if (data.size() != 8U) {
      return false;
    }

    const uint16_t addr = static_cast<uint16_t>(regnum - kGdbRegCsrBase);
    const CsrWriteResult wr = csrs.DebugWriteWithChanges(addr, ctx.cpu, LoadLe64(data.data()));
    if (!wr.ok) {
      return false;
    }

    ApplyCsrChanges(wr.changes, ctx.cpu, csrs, &mmu, &ctx.tlb, [&ctx]() {
      if (ctx.engine != nullptr) {
        ctx.engine->FlushVaddr(ctx);
      }
    });
    return true;
  }

  return false;
}

}  // namespace prism
