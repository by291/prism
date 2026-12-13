#!/usr/bin/env python3
"""Generate AArch64 (A64) opcode, 16-bucket decode table, and test assembler headers.

Reads `src/jit/frontend/aarch64/a64_isa.def`, validates 32-bit bit-pattern syntax
and O(N^2) pairwise disjointness within each `(op0_bucket, prio)` partition
(emitting a concrete 32-bit hex witness word on any unintentional overlap), and
atomically writes (only on content diff):
  1. `jit/frontend/aarch64/a64_opcodes_gen.hpp`      — `A64Opcode`, `A64OpcodeName`
  2. `jit/frontend/aarch64/a64_decode_table_gen.hpp` — 16-bucket `op0` dispatch table
  3. `tests/a64_asm_gen.hpp`                         — `constexpr uint32_t` test encoders

Python 3 stdlib only.
"""

from __future__ import annotations

import argparse
import os
import re
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

VALID_GROUPS = frozenset(
    {
        "DP_IMM",
        "DP_REG",
        "BRANCH",
        "LDST",
        "LSE",
        "SYS",
        "FP",
        "SIMD",
        "CRC32",
    }
)

_MNEMONIC_RE = re.compile(r"^[a-z][a-z0-9_]*$")
_EXCL_RE = re.compile(r"^excl\((\d+):(\d+)==((?:0x[0-9a-fA-F]+)|(?:0b[01]+)|\d+)\)$")
_PRIO_RE = re.compile(r"^prio=(\d+)$")


@dataclass(frozen=True)
class A64InsnDef:
    line_no: int
    group: str
    mnemonic: str
    pattern: str
    mask: int
    value: int
    prio: int
    excl_mask: int
    excl_val: int

    @property
    def enum_name(self) -> str:
        return self.mnemonic.upper()

    @property
    def specificity(self) -> int:
        return self.mask.bit_count()


def _parse_int(token: str) -> int:
    if token.startswith("0x") or token.startswith("0X"):
        return int(token, 16)
    if token.startswith("0b") or token.startswith("0B"):
        return int(token, 2)
    return int(token, 10)


def parse_isa_def(text: str, source_name: str = "<input>") -> list[A64InsnDef]:
    entries: list[A64InsnDef] = []
    seen_mnemonics: dict[str, int] = {}

    for line_no, raw_line in enumerate(text.splitlines(), start=1):
        line = raw_line.split("#", 1)[0].strip()
        if not line:
            continue

        parts = line.split()
        if len(parts) < 3:
            raise ValueError(
                f"{source_name}:{line_no}: expected 'GROUP MNEMONIC PATTERN [CONSTRAINTS...]', "
                f"got {raw_line!r}"
            )

        group, mnemonic, raw_pattern = parts[0], parts[1], parts[2]
        if group not in VALID_GROUPS:
            raise ValueError(
                f"{source_name}:{line_no}: unknown group {group!r}; "
                f"valid groups: {sorted(VALID_GROUPS)}"
            )
        if not _MNEMONIC_RE.match(mnemonic):
            raise ValueError(
                f"{source_name}:{line_no}: invalid mnemonic {mnemonic!r} "
                f"(must match {_MNEMONIC_RE.pattern})"
            )
        if mnemonic in seen_mnemonics:
            raise ValueError(
                f"{source_name}:{line_no}: duplicate mnemonic {mnemonic!r} "
                f"(first defined at line {seen_mnemonics[mnemonic]})"
            )
        seen_mnemonics[mnemonic] = line_no

        clean_pat = raw_pattern.replace("_", "")
        if len(clean_pat) != 32:
            raise ValueError(
                f"{source_name}:{line_no}: pattern {raw_pattern!r} for {mnemonic!r} "
                f"has {len(clean_pat)} bits (expected 32)"
            )

        mask = 0
        value = 0
        for idx, ch in enumerate(clean_pat):
            bit = 31 - idx
            if ch == "0":
                mask |= 1 << bit
            elif ch == "1":
                mask |= 1 << bit
                value |= 1 << bit
            elif ch == "-":
                pass
            else:
                raise ValueError(
                    f"{source_name}:{line_no}: invalid pattern character {ch!r} "
                    f"in {raw_pattern!r} (only '0', '1', '-', '_' allowed)"
                )

        prio = 0
        excl_mask = 0
        excl_val = 0
        for opt in parts[3:]:
            m_prio = _PRIO_RE.match(opt)
            if m_prio:
                prio = int(m_prio.group(1))
                continue
            m_excl = _EXCL_RE.match(opt)
            if m_excl:
                if excl_mask != 0:
                    raise ValueError(
                        f"{source_name}:{line_no}: at most one excl(...) predicate supported "
                        f"per entry ({mnemonic!r})"
                    )
                hi = int(m_excl.group(1))
                lo = int(m_excl.group(2))
                val = _parse_int(m_excl.group(3))
                if not (0 <= lo <= hi <= 31):
                    raise ValueError(
                        f"{source_name}:{line_no}: invalid bit range {hi}:{lo} in {opt!r}"
                    )
                width = hi - lo + 1
                if val < 0 or val >= (1 << width):
                    raise ValueError(
                        f"{source_name}:{line_no}: excl value {val} out of range for {width} bits"
                    )
                excl_mask = ((1 << width) - 1) << lo
                excl_val = val << lo
                continue
            raise ValueError(
                f"{source_name}:{line_no}: unrecognized constraint {opt!r} on {mnemonic!r}"
            )

        entries.append(
            A64InsnDef(
                line_no=line_no,
                group=group,
                mnemonic=mnemonic,
                pattern=clean_pat,
                mask=mask,
                value=value,
                prio=prio,
                excl_mask=excl_mask,
                excl_val=excl_val,
            )
        )

    if not entries:
        raise ValueError(f"{source_name}: ISA definition table is empty")
    return entries


def _matches_buckets(entry: A64InsnDef) -> list[int]:
    """Return every 4-bit `op0 = insn[28:25]` bucket that `entry` can match."""
    op0_mask = (entry.mask >> 25) & 0xF
    op0_val = (entry.value >> 25) & 0xF
    return [b for b in range(16) if (b & op0_mask) == op0_val]


def _find_overlap_witness(a: A64InsnDef, b: A64InsnDef) -> int | None:
    """Return a concrete 32-bit witness word matching both `a` and `b`, or None."""
    common_mask = a.mask & b.mask
    if (common_mask & (a.value ^ b.value)) != 0:
        return None

    fixed_mask = a.mask | b.mask
    fixed_val = a.value | b.value
    free_mask = (~fixed_mask) & 0xFFFFFFFF

    # Start with all unconstrained bits set to 0; if that violates either entry's
    # `excl(...)` predicate, try toggling individual free bits inside the excluded
    # field(s) to construct a valid common witness.
    candidates = [fixed_val]
    for e_mask in (a.excl_mask, b.excl_mask):
        if e_mask == 0:
            continue
        toggles = free_mask & e_mask
        bit = 0
        while toggles:
            if toggles & 1:
                candidates.append(fixed_val | (1 << bit))
            toggles >>= 1
            bit += 1
        candidates.append(fixed_val | (free_mask & e_mask))

    if a.excl_mask != 0 and b.excl_mask != 0:
        candidates.append(fixed_val | (free_mask & (a.excl_mask | b.excl_mask)))

    for word in candidates:
        if (word & a.mask) != a.value or (word & b.mask) != b.value:
            continue
        if a.excl_mask != 0 and (word & a.excl_mask) == a.excl_val:
            continue
        if b.excl_mask != 0 and (word & b.excl_mask) == b.excl_val:
            continue
        return word
    return None


def validate_entries(entries: list[A64InsnDef], source_name: str = "<input>") -> None:
    """Reject any pairwise overlap among entries sharing the same `(op0, prio)`."""
    buckets: dict[tuple[int, int], list[A64InsnDef]] = {}
    for entry in entries:
        for b in _matches_buckets(entry):
            buckets.setdefault((b, entry.prio), []).append(entry)

    for (op0, prio), group in sorted(buckets.items()):
        n = len(group)
        for i in range(n):
            for j in range(i + 1, n):
                witness = _find_overlap_witness(group[i], group[j])
                if witness is not None:
                    raise ValueError(
                        f"{source_name}: ambiguous A64 decode overlap in op0=0b{op0:04b} "
                        f"(prio={prio}) between {group[i].mnemonic!r} (line {group[i].line_no}) "
                        f"and {group[j].mnemonic!r} (line {group[j].line_no}); "
                        f"witness word = 0x{witness:08X}"
                    )


def render_opcodes_hpp(entries: list[A64InsnDef]) -> str:
    lines: list[str] = [
        "#pragma once",
        "",
        "// =============================================================================",
        "// GENERATED FILE — DO NOT EDIT DIRECTLY.",
        "// Source: src/jit/frontend/aarch64/a64_isa.def",
        "// Generator: scripts/gen_a64_decoder.py",
        "// =============================================================================",
        "",
        "#include <array>",
        "#include <cstddef>",
        "#include <cstdint>",
        "#include <string_view>",
        "",
        "namespace prism {",
        "",
        "enum class A64Opcode : uint16_t {",
        "  ILLEGAL = 0,",
    ]
    for e in entries:
        lines.append(f"  {e.enum_name},")
    lines.append("  COUNT,")
    lines.append("};")
    lines.append("")
    lines.append(
        "inline constexpr std::array<std::string_view, "
        "static_cast<size_t>(A64Opcode::COUNT)> kA64OpcodeNames = {"
    )
    lines.append('    "illegal",')
    for e in entries:
        lines.append(f'    "{e.mnemonic}",')
    lines.append("};")
    lines.append("")
    lines.append("constexpr std::string_view A64OpcodeName(A64Opcode op) noexcept {")
    lines.append("  const auto idx = static_cast<size_t>(op);")
    lines.append("  return (idx < kA64OpcodeNames.size()) ? kA64OpcodeNames[idx] : \"illegal\";")
    lines.append("}")
    lines.append("")
    lines.append("}  // namespace prism")
    lines.append("")
    return "\n".join(lines)


def render_decode_table_hpp(entries: list[A64InsnDef]) -> str:
    buckets: list[list[A64InsnDef]] = [[] for _ in range(16)]
    for e in entries:
        for b in _matches_buckets(e):
            buckets[b].append(e)

    # Sort each bucket by descending priority, then descending fixed-bit specificity,
    # then declaration order for total determinism.
    for b in range(16):
        buckets[b].sort(key=lambda e: (-e.prio, -e.specificity, e.line_no))

    lines: list[str] = [
        "#pragma once",
        "",
        "// =============================================================================",
        "// GENERATED FILE — DO NOT EDIT DIRECTLY.",
        "// Source: src/jit/frontend/aarch64/a64_isa.def",
        "// Generator: scripts/gen_a64_decoder.py",
        "// =============================================================================",
        "",
        "#include <array>",
        "#include <cstddef>",
        "#include <cstdint>",
        "#include <span>",
        "",
        '#include "jit/frontend/aarch64/a64_opcodes_gen.hpp"',
        "",
        "namespace prism {",
        "",
        "enum class A64Group : uint8_t {",
        "  ILLEGAL = 0,",
        "  DP_IMM,",
        "  DP_REG,",
        "  BRANCH,",
        "  LDST,",
        "  LSE,",
        "  SYS,",
        "  FP,",
        "  SIMD,",
        "  CRC32,",
        "};",
        "",
        "struct A64DecodeEntry {",
        "  uint32_t mask;",
        "  uint32_t value;",
        "  uint32_t excl_mask;",
        "  uint32_t excl_val;",
        "  A64Opcode opcode;",
        "  A64Group group;",
        "};",
        "",
    ]

    for b in range(16):
        b_entries = buckets[b]
        if not b_entries:
            continue
        lines.append(f"inline constexpr std::array<A64DecodeEntry, {len(b_entries)}> kA64Bucket{b} = {{{{")
        for e in b_entries:
            lines.append(
                f"    {{0x{e.mask:08X}U, 0x{e.value:08X}U, 0x{e.excl_mask:08X}U, "
                f"0x{e.excl_val:08X}U, A64Opcode::{e.enum_name}, A64Group::{e.group}}},"
            )
        lines.append("}};")
        lines.append("")

    lines.append("inline constexpr std::array<std::span<const A64DecodeEntry>, 16> kA64DecodeBuckets = {")
    for b in range(16):
        if buckets[b]:
            lines.append(f"    std::span<const A64DecodeEntry>{{kA64Bucket{b}}},")
        else:
            lines.append("    std::span<const A64DecodeEntry>{},")
    lines.append("};")
    lines.append("")
    lines.append("}  // namespace prism")
    lines.append("")
    return "\n".join(lines)


def render_asm_hpp(entries: list[A64InsnDef]) -> str:
    """Emit typed `constexpr uint32_t` A64 instruction encoders for unit & diff tests."""
    _ = entries
    return """#pragma once

// =============================================================================
// GENERATED FILE — DO NOT EDIT DIRECTLY.
// Source: src/jit/frontend/aarch64/a64_isa.def
// Generator: scripts/gen_a64_decoder.py
// =============================================================================
//
// Typed `constexpr uint32_t` AArch64 (A64) instruction encoders for unit,
// IR-vs-JIT differential, and bare-metal ELF64 tests.
// =============================================================================

#include <cstdint>

namespace prism::a64_asm {

// Data Processing — Immediate
constexpr uint32_t Adr(uint8_t rd, int32_t imm21) noexcept {
  const uint32_t u = static_cast<uint32_t>(imm21) & 0x1F'FFFFU;
  return 0x1000'0000U | ((u & 3U) << 29) | (((u >> 2) & 0x7'FFFFU) << 5) | (rd & 31U);
}

constexpr uint32_t Adrp(uint8_t rd, int32_t page_off21) noexcept {
  const uint32_t u = static_cast<uint32_t>(page_off21) & 0x1F'FFFFU;
  return 0x9000'0000U | ((u & 3U) << 29) | (((u >> 2) & 0x7'FFFFU) << 5) | (rd & 31U);
}

constexpr uint32_t AddImm(bool is64, uint8_t rd, uint8_t rn, uint16_t imm12, bool sh12 = false) noexcept {
  return (is64 ? 0x9100'0000U : 0x1100'0000U) | (sh12 ? (1U << 22) : 0U) |
         ((static_cast<uint32_t>(imm12) & 0xFFFU) << 10) | ((rn & 31U) << 5) | (rd & 31U);
}

constexpr uint32_t AddsImm(bool is64, uint8_t rd, uint8_t rn, uint16_t imm12, bool sh12 = false) noexcept {
  return AddImm(is64, rd, rn, imm12, sh12) | (1U << 29);
}

constexpr uint32_t SubImm(bool is64, uint8_t rd, uint8_t rn, uint16_t imm12, bool sh12 = false) noexcept {
  return AddImm(is64, rd, rn, imm12, sh12) | (1U << 30);
}

constexpr uint32_t SubsImm(bool is64, uint8_t rd, uint8_t rn, uint16_t imm12, bool sh12 = false) noexcept {
  return AddImm(is64, rd, rn, imm12, sh12) | (3U << 29);
}

constexpr uint32_t LogicalImm(bool is64, uint8_t opc, uint8_t rd, uint8_t rn, bool n, uint8_t immr,
                              uint8_t imms) noexcept {
  return (is64 ? 0x9200'0000U : 0x1200'0000U) | ((opc & 3U) << 29) | (n ? (1U << 22) : 0U) |
         ((immr & 63U) << 16) | ((imms & 63U) << 10) | ((rn & 31U) << 5) | (rd & 31U);
}

constexpr uint32_t Movn(bool is64, uint8_t rd, uint16_t imm16, uint8_t hw = 0) noexcept {
  return (is64 ? 0x9280'0000U : 0x1280'0000U) | ((hw & 3U) << 21) |
         (static_cast<uint32_t>(imm16) << 5) | (rd & 31U);
}

constexpr uint32_t Movz(bool is64, uint8_t rd, uint16_t imm16, uint8_t hw = 0) noexcept {
  return (is64 ? 0xD280'0000U : 0x5280'0000U) | ((hw & 3U) << 21) |
         (static_cast<uint32_t>(imm16) << 5) | (rd & 31U);
}

constexpr uint32_t Movk(bool is64, uint8_t rd, uint16_t imm16, uint8_t hw = 0) noexcept {
  return (is64 ? 0xF280'0000U : 0x7280'0000U) | ((hw & 3U) << 21) |
         (static_cast<uint32_t>(imm16) << 5) | (rd & 31U);
}

constexpr uint32_t Bitfield(bool is64, uint8_t opc, uint8_t rd, uint8_t rn, uint8_t immr,
                            uint8_t imms) noexcept {
  return (is64 ? 0x9340'0000U : 0x1300'0000U) | ((opc & 3U) << 29) | ((immr & 63U) << 16) |
         ((imms & 63U) << 10) | ((rn & 31U) << 5) | (rd & 31U);
}

constexpr uint32_t Extr(bool is64, uint8_t rd, uint8_t rn, uint8_t rm, uint8_t imms) noexcept {
  return (is64 ? 0x93C0'0000U : 0x1380'0000U) | ((rm & 31U) << 16) | ((imms & 63U) << 10) |
         ((rn & 31U) << 5) | (rd & 31U);
}

// Data Processing — Register
constexpr uint32_t LogicalShifted(bool is64, uint8_t opc, bool invert_m, uint8_t rd, uint8_t rn,
                                  uint8_t rm, uint8_t shift = 0, uint8_t imm6 = 0) noexcept {
  return (is64 ? 0x8A00'0000U : 0x0A00'0000U) | ((opc & 3U) << 29) | ((shift & 3U) << 22) |
         (invert_m ? (1U << 21) : 0U) | ((rm & 31U) << 16) | ((imm6 & 63U) << 10) |
         ((rn & 31U) << 5) | (rd & 31U);
}

constexpr uint32_t AddSubShifted(bool is64, bool is_sub, bool set_flags, uint8_t rd, uint8_t rn,
                                 uint8_t rm, uint8_t shift = 0, uint8_t imm6 = 0) noexcept {
  return (is64 ? 0x8B00'0000U : 0x0B00'0000U) | (is_sub ? (1U << 30) : 0U) |
         (set_flags ? (1U << 29) : 0U) | ((shift & 3U) << 22) | ((rm & 31U) << 16) |
         ((imm6 & 63U) << 10) | ((rn & 31U) << 5) | (rd & 31U);
}

constexpr uint32_t AddSubExtended(bool is64, bool is_sub, bool set_flags, uint8_t rd, uint8_t rn,
                                  uint8_t rm, uint8_t option, uint8_t imm3 = 0) noexcept {
  return (is64 ? 0x8B20'0000U : 0x0B20'0000U) | (is_sub ? (1U << 30) : 0U) |
         (set_flags ? (1U << 29) : 0U) | ((rm & 31U) << 16) | ((option & 7U) << 13) |
         ((imm3 & 7U) << 10) | ((rn & 31U) << 5) | (rd & 31U);
}

constexpr uint32_t AdcSbc(bool is64, bool is_sub, bool set_flags, uint8_t rd, uint8_t rn,
                          uint8_t rm) noexcept {
  return (is64 ? 0x9A00'0000U : 0x1A00'0000U) | (is_sub ? (1U << 30) : 0U) |
         (set_flags ? (1U << 29) : 0U) | ((rm & 31U) << 16) | ((rn & 31U) << 5) | (rd & 31U);
}

constexpr uint32_t CcmpReg(bool is64, bool is_sub, uint8_t rn, uint8_t rm, uint8_t nzcv,
                           uint8_t cond) noexcept {
  return (is64 ? 0xBA40'0000U : 0x3A40'0000U) | (is_sub ? (1U << 30) : 0U) | ((rm & 31U) << 16) |
         ((cond & 15U) << 12) | ((rn & 31U) << 5) | (nzcv & 15U);
}

constexpr uint32_t CcmpImm(bool is64, bool is_sub, uint8_t rn, uint8_t imm5, uint8_t nzcv,
                           uint8_t cond) noexcept {
  return CcmpReg(is64, is_sub, rn, imm5, nzcv, cond) | (1U << 11);
}

constexpr uint32_t CondSel(bool is64, bool invert, bool inc, uint8_t rd, uint8_t rn, uint8_t rm,
                           uint8_t cond) noexcept {
  return (is64 ? 0x9A80'0000U : 0x1A80'0000U) | (invert ? (1U << 30) : 0U) | ((rm & 31U) << 16) |
         ((cond & 15U) << 12) | (inc ? (1U << 10) : 0U) | ((rn & 31U) << 5) | (rd & 31U);
}

constexpr uint32_t DataProc2(bool is64, uint8_t opcode, uint8_t rd, uint8_t rn,
                             uint8_t rm) noexcept {
  return (is64 ? 0x9AC0'0000U : 0x1AC0'0000U) | ((rm & 31U) << 16) | ((opcode & 63U) << 10) |
         ((rn & 31U) << 5) | (rd & 31U);
}

constexpr uint32_t DataProc1(bool is64, uint8_t opcode, uint8_t rd, uint8_t rn) noexcept {
  return (is64 ? 0xDAC0'0000U : 0x5AC0'0000U) | ((opcode & 63U) << 10) | ((rn & 31U) << 5) |
         (rd & 31U);
}

constexpr uint32_t Madd(bool is64, bool is_sub, uint8_t rd, uint8_t rn, uint8_t rm,
                        uint8_t ra) noexcept {
  return (is64 ? 0x9B00'0000U : 0x1B00'0000U) | ((rm & 31U) << 16) | (is_sub ? (1U << 15) : 0U) |
         ((ra & 31U) << 10) | ((rn & 31U) << 5) | (rd & 31U);
}

constexpr uint32_t MulHigh(bool is_unsigned, uint8_t rd, uint8_t rn, uint8_t rm) noexcept {
  return (is_unsigned ? 0x9BC0'7C00U : 0x9B40'7C00U) | ((rm & 31U) << 16) | ((rn & 31U) << 5) |
         (rd & 31U);
}

constexpr uint32_t MulAddLong(bool is_unsigned, bool is_sub, uint8_t rd, uint8_t rn, uint8_t rm,
                              uint8_t ra) noexcept {
  return (is_unsigned ? 0x9BA0'0000U : 0x9B20'0000U) | ((rm & 31U) << 16) |
         (is_sub ? (1U << 15) : 0U) | ((ra & 31U) << 10) | ((rn & 31U) << 5) | (rd & 31U);
}

// Branches
constexpr uint32_t B(int32_t byte_off) noexcept {
  return 0x1400'0000U | ((static_cast<uint32_t>(byte_off) >> 2) & 0x03FF'FFFFU);
}

constexpr uint32_t Bl(int32_t byte_off) noexcept {
  return 0x9400'0000U | ((static_cast<uint32_t>(byte_off) >> 2) & 0x03FF'FFFFU);
}

constexpr uint32_t BCond(uint8_t cond, int32_t byte_off) noexcept {
  return 0x5400'0000U | (((static_cast<uint32_t>(byte_off) >> 2) & 0x7'FFFFU) << 5) | (cond & 15U);
}

constexpr uint32_t Cbz(bool is64, bool nz, uint8_t rt, int32_t byte_off) noexcept {
  return (is64 ? 0xB400'0000U : 0x3400'0000U) | (nz ? (1U << 24) : 0U) |
         (((static_cast<uint32_t>(byte_off) >> 2) & 0x7'FFFFU) << 5) | (rt & 31U);
}

constexpr uint32_t Tbz(bool nz, uint8_t rt, uint8_t bit_pos, int32_t byte_off) noexcept {
  return 0x3600'0000U | ((bit_pos & 32U) ? (1U << 31) : 0U) | (nz ? (1U << 24) : 0U) |
         ((bit_pos & 31U) << 19) | (((static_cast<uint32_t>(byte_off) >> 2) & 0x3FFFU) << 5) |
         (rt & 31U);
}

constexpr uint32_t Br(uint8_t rn) noexcept { return 0xD61F'0000U | ((rn & 31U) << 5); }
constexpr uint32_t Blr(uint8_t rn) noexcept { return 0xD63F'0000U | ((rn & 31U) << 5); }
constexpr uint32_t Ret(uint8_t rn = 30) noexcept { return 0xD65F'0000U | ((rn & 31U) << 5); }
constexpr uint32_t Eret() noexcept { return 0xD69F'03E0U; }

// Loads and Stores
constexpr uint32_t LdrStrUimm(uint8_t size, uint8_t opc, uint8_t rt, uint8_t rn,
                              uint16_t scaled_imm12, bool is_fp = false) noexcept {
  return 0x3900'0000U | ((size & 3U) << 30) | (is_fp ? (1U << 26) : 0U) | ((opc & 3U) << 22) |
         ((static_cast<uint32_t>(scaled_imm12) & 0xFFFU) << 10) | ((rn & 31U) << 5) | (rt & 31U);
}

constexpr uint32_t LdrStrImm9(uint8_t size, uint8_t opc, uint8_t mode, uint8_t rt, uint8_t rn,
                              int16_t simm9, bool is_fp = false) noexcept {
  return 0x3800'0000U | ((size & 3U) << 30) | (is_fp ? (1U << 26) : 0U) | ((opc & 3U) << 22) |
         ((static_cast<uint32_t>(simm9) & 0x1FFU) << 12) | ((mode & 3U) << 10) | ((rn & 31U) << 5) |
         (rt & 31U);
}

constexpr uint32_t LdrStrPair(uint8_t opc, bool is_load, uint8_t mode, uint8_t rt, uint8_t rt2,
                              uint8_t rn, int8_t scaled_imm7, bool is_fp = false) noexcept {
  return 0x2800'0000U | ((opc & 3U) << 30) | (is_fp ? (1U << 26) : 0U) | ((mode & 3U) << 23) |
         (is_load ? (1U << 22) : 0U) | ((static_cast<uint32_t>(scaled_imm7) & 0x7FU) << 15) |
         ((rt2 & 31U) << 10) | ((rn & 31U) << 5) | (rt & 31U);
}

constexpr uint32_t Ldar(uint8_t size, uint8_t rt, uint8_t rn) noexcept {
  return 0x08DF'FC00U | ((size & 3U) << 30) | ((rn & 31U) << 5) | (rt & 31U);
}

constexpr uint32_t Stlr(uint8_t size, uint8_t rt, uint8_t rn) noexcept {
  return 0x089F'FC00U | ((size & 3U) << 30) | ((rn & 31U) << 5) | (rt & 31U);
}

constexpr uint32_t Ldxr(uint8_t size, bool acq, uint8_t rt, uint8_t rn) noexcept {
  return 0x085F'7C00U | ((size & 3U) << 30) | (acq ? (1U << 15) : 0U) | ((rn & 31U) << 5) |
         (rt & 31U);
}

constexpr uint32_t Stxr(uint8_t size, bool rel, uint8_t rs, uint8_t rt, uint8_t rn) noexcept {
  return 0x0800'7C00U | ((size & 3U) << 30) | ((rs & 31U) << 16) | (rel ? (1U << 15) : 0U) |
         ((rn & 31U) << 5) | (rt & 31U);
}

constexpr uint32_t Cas(uint8_t size, bool acq, bool rel, uint8_t rs, uint8_t rt,
                       uint8_t rn) noexcept {
  return 0x08A0'7C00U | ((size & 3U) << 30) | (acq ? (1U << 22) : 0U) | ((rs & 31U) << 16) |
         (rel ? (1U << 15) : 0U) | ((rn & 31U) << 5) | (rt & 31U);
}

constexpr uint32_t Casp(bool is64, bool acq, bool rel, uint8_t rs, uint8_t rt,
                        uint8_t rn) noexcept {
  return 0x0820'7C00U | (is64 ? (1U << 30) : 0U) | (acq ? (1U << 22) : 0U) | ((rs & 31U) << 16) |
         (rel ? (1U << 15) : 0U) | ((rn & 31U) << 5) | (rt & 31U);
}

constexpr uint32_t LseLdop(uint8_t size, uint8_t opc, bool is_swp, uint8_t rs, uint8_t rt,
                           uint8_t rn, bool acq = false, bool rel = false) noexcept {
  return 0x3820'0000U | ((size & 3U) << 30) | (acq ? (1U << 23) : 0U) | (rel ? (1U << 22) : 0U) |
         ((rs & 31U) << 16) | (is_swp ? (1U << 15) : 0U) | ((opc & 7U) << 12) | ((rn & 31U) << 5) |
         (rt & 31U);
}

// System / Exceptions
constexpr uint32_t Svc(uint16_t imm16) noexcept {
  return 0xD400'0001U | (static_cast<uint32_t>(imm16) << 5);
}

constexpr uint32_t Hvc(uint16_t imm16) noexcept {
  return 0xD400'0002U | (static_cast<uint32_t>(imm16) << 5);
}

constexpr uint32_t Brk(uint16_t imm16) noexcept {
  return 0xD420'0000U | (static_cast<uint32_t>(imm16) << 5);
}

constexpr uint32_t Nop() noexcept { return 0xD503'201FU; }
constexpr uint32_t Wfi() noexcept { return 0xD503'207FU; }
constexpr uint32_t Clrex() noexcept { return 0xD503'3F5FU; }
constexpr uint32_t DsbSy() noexcept { return 0xD503'3F9FU; }
constexpr uint32_t DmbSy() noexcept { return 0xD503'3FBFU; }
constexpr uint32_t Isb() noexcept { return 0xD503'3FDFU; }

constexpr uint32_t Mrs(uint8_t rt, uint16_t sysreg_key) noexcept {
  return 0xD520'0000U | (static_cast<uint32_t>(sysreg_key & 0xFFFFU) << 5) | (rt & 31U);
}

constexpr uint32_t Msr(uint16_t sysreg_key, uint8_t rt) noexcept {
  return 0xD500'0000U | (static_cast<uint32_t>(sysreg_key & 0xFFFFU) << 5) | (rt & 31U);
}

constexpr uint32_t Sys(uint8_t op1, uint8_t crn, uint8_t crm, uint8_t op2, uint8_t rt = 31) noexcept {
  return 0xD508'0000U | ((op1 & 7U) << 16) | ((crn & 15U) << 12) | ((crm & 15U) << 8) |
         ((op2 & 7U) << 5) | (rt & 31U);
}

constexpr uint32_t MsrPstateImm(uint8_t op1, uint8_t crm, uint8_t op2) noexcept {
  return 0xD500'401FU | ((op1 & 7U) << 16) | ((crm & 15U) << 8) | ((op2 & 7U) << 5);
}

}  // namespace prism::a64_asm
"""


def _write_if_changed(path: Path, content: str) -> bool:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        try:
            if path.read_text(encoding="utf-8") == content:
                return False
        except OSError:
            pass

    fd, tmp_name = tempfile.mkstemp(prefix=".a64gen_", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(content)
        os.replace(tmp_name, path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise
    return True


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate AArch64 (A64) decoder headers.")
    parser.add_argument("--input", required=True, type=Path, help="Path to a64_isa.def")
    parser.add_argument("--validate-only", action="store_true", help="Validate only; do not write")
    parser.add_argument("--out-opcodes", type=Path, help="Output a64_opcodes_gen.hpp")
    parser.add_argument("--out-table", type=Path, help="Output a64_decode_table_gen.hpp")
    parser.add_argument("--out-asm", type=Path, help="Output a64_asm_gen.hpp")
    args = parser.parse_args(argv)

    try:
        text = args.input.read_text(encoding="utf-8")
        entries = parse_isa_def(text, str(args.input))
        validate_entries(entries, str(args.input))
    except (OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    if args.validate_only:
        print(f"A64 ISA table OK: {len(entries)} encodings validated ({args.input})")
        return 0

    if not (args.out_opcodes and args.out_table and args.out_asm):
        print(
            "error: --out-opcodes, --out-table, and --out-asm are required unless --validate-only",
            file=sys.stderr,
        )
        return 1

    _write_if_changed(args.out_opcodes, render_opcodes_hpp(entries))
    _write_if_changed(args.out_table, render_decode_table_hpp(entries))
    _write_if_changed(args.out_asm, render_asm_hpp(entries))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
