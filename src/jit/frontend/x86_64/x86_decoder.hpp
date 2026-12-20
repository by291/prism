#pragma once

// =============================================================================
// jit/frontend/x86_64/x86_decoder.hpp — Table-Driven x86_64 Instruction Decoder
// =============================================================================
//
// Zero-dependency Layer 1 (`jit/frontend/x86_64`) variable-length x86_64
// instruction decoder parameterized by `X86ExecMode`.
//
// Architecture:
//   - Four `constexpr` 256-entry opcode maps (`ONE_BYTE`, `TWO_BYTE_0F`,
//     `THREE_BYTE_0F38`, `THREE_BYTE_0F3A`) backed by dedicated group decoders
//     (`Grp1`..`Grp15`) so Phase 2 FP/SIMD/x87 and Phase 4 16/32-bit trampoline
//     support extend the tables without rewriting prefix or ModR/M/SIB logic.
//   - Enforces the architectural 15-byte instruction limit (`TOO_LONG_GP`) and
//     strict buffer bounds (`NEED_MORE_BYTES` without ever reading past
//     `max_len`).
//   - Preserves active `REX` semantics (`REX = 0x40` sets `has_rex = true` so
//     8-bit `reg`/`rm` indices `4..7` resolve to `SPL/BPL/SIL/DIL` rather than
//     `AH/CH/DH/BH`; any legacy prefix following a `REX` byte clears it).
//   - Populates explicit `operand_form`, `dst_is_mem`, `src_size`, `has_imm`,
//     `has_imm2`, `imm_size`, and `disp_size` fields so translators never
//     re-decode raw opcode bytes.
// =============================================================================

#include <cstddef>
#include <cstdint>

#include "core/arch/x86_64/x86_defs.hpp"

namespace prism {

// Architectural maximum encoded length of a single x86_64 instruction.
inline constexpr size_t kX86MaxInsnLen = 15U;

// Sentinel value indicating no segment-register override prefix was present.
inline constexpr uint8_t kX86NoSegOverride = 0xFFU;

// Result status returned by `DecodeX86Insn`.
enum class X86DecodeStatus : uint8_t {
  OK = 0,               // Decoded a supported instruction within `max_len` and 15 bytes.
  NEED_MORE_BYTES = 1,  // Buffer ended before the instruction completed (still <= 15 bytes).
  TOO_LONG_GP = 2,      // Instruction encoding would exceed 15 bytes (architectural #GP).
  INVALID_UD = 3,       // Unimplemented, reserved, or mode-invalid encoding (#UD).
};

// x86_64 primary and escape opcode maps.
enum class X86OpcodeMap : uint8_t {
  ONE_BYTE = 0,
  TWO_BYTE_0F = 1,
  THREE_BYTE_0F38 = 2,
  THREE_BYTE_0F3A = 3,
};

// Operand layout descriptor populated by the decoder so translators dispatch
// directly on semantic operand roles without re-inspecting opcode bytes.
enum class X86OperandForm : uint8_t {
  NONE = 0,      // Implicit operands only (NOP, RET, SYSCALL, CPUID, HLT, ...).
  RM_REG,        // dst = r/m, src = reg.
  REG_RM,        // dst = reg, src = r/m.
  RM_IMM,        // dst = r/m, src = imm.
  REG_IMM,       // dst = reg (opcode+r or implicit rAX), src = imm.
  REG_RM_IMM,    // dst = reg, src = r/m, imm (IMUL r, r/m, imm).
  RM_REG_IMM,    // dst = r/m, src = reg, imm (SHLD/SHRD r/m, r, imm8).
  RM_CL,         // dst = r/m, shift/rotate count = CL (D2/D3).
  RM_REG_CL,     // dst = r/m, src = reg, shift count = CL (SHLD/SHRD r/m, r, CL).
  REG_ONLY,      // Single GPR in `reg` (PUSH/POP r, BSWAP r, INC/DEC r in 32/16-bit).
  RM_ONLY,       // Single r/m operand (NOT/NEG/INC/DEC/MUL/DIV/JMP/CALL/SETcc/...).
  TWO_REGS,      // Two GPRs: `reg` and `rm` (XCHG r, rAX).
  REL_BRANCH,    // PC-relative signed offset stored in `disp` (JMP/Jcc/CALL/LOOP/JRCXZ).
  MOFFS_TO_ACC,  // MOV rAX, moffs (`A0`/`A1`); moffs address stored in `imm`.
  ACC_TO_MOFFS,  // MOV moffs, rAX (`A2`/`A3`); moffs address stored in `imm`.
  IMM_ONLY,      // Single immediate operand in `imm` (PUSH imm, INT imm8, RET imm16).
  ACC_IMM_IO,    // IN AL/eAX, imm8 / OUT imm8, AL/eAX.
  ACC_DX_IO,     // IN AL/eAX, DX / OUT DX, AL/eAX.
  STRING,        // Implicit string op (MOVS/STOS/LODS/CMPS/SCAS/INS/OUTS).
  REG_CR,        // MOV gpr(`rm`), CR(`reg`) (`0F 20`).
  CR_REG,        // MOV CR(`reg`), gpr(`rm`) (`0F 22`).
  REG_DR,        // MOV gpr(`rm`), DR(`reg`) (`0F 21`).
  DR_REG,        // MOV DR(`reg`), gpr(`rm`) (`0F 23`).
};

// Semantic instruction kind covering Phase 1 Long Mode integer, control, string,
// bitmanip, atomic, and system instructions. Future phases (x87/SSE/AVX and
// 16/32-bit trampoline helpers) append new values at the end to preserve enum
// stability.
enum class X86OpKind : uint16_t {
  INVALID = 0,

  // NOP / fault markers.
  NOP,    // 90, 48 90, 0F 1F /r, F3 0F 1E /r (ENDBR64/32).
  PAUSE,  // F3 90.
  UD2,    // 0F 0B.

  // Data movement & sign/zero extension.
  MOV,
  MOVZX,
  MOVSX,
  MOVSXD,
  MOVBE,
  MOV_FROM_SREG,
  MOV_TO_SREG,
  MOV_FROM_CR,
  MOV_TO_CR,
  MOV_FROM_DR,
  MOV_TO_DR,
  LEA,
  XCHG,
  BSWAP,
  CBW_CWDE_CDQE,  // 98 (`op_size` = 2/4/8).
  CWD_CDQ_CQO,    // 99 (`op_size` = 2/4/8).
  PUSH,
  POP,
  PUSH_SEG,  // `seg_reg` holds `X86Seg` index.
  POP_SEG,   // `seg_reg` holds `X86Seg` index.

  // Integer ALU.
  ADD,
  OR,
  ADC,
  SBB,
  AND,
  SUB,
  XOR,
  CMP,
  TEST,
  INC,
  DEC,
  NOT,
  NEG,
  MUL,
  IMUL,
  DIV,
  IDIV,

  // Shifts & rotates.
  ROL,
  ROR,
  RCL,
  RCR,
  SHL,
  SHR,
  SAR,
  SHLD,
  SHRD,

  // Bit manipulation & atomics.
  BT,
  BTS,
  BTR,
  BTC,
  BSF,
  BSR,
  TZCNT,
  LZCNT,
  POPCNT,
  XADD,
  CMPXCHG,
  CMPXCHG8B,   // 0F C7 /1 (no REX.W), mem only (`op_size` = 8).
  CMPXCHG16B,  // 0F C7 /1 (REX.W = 1), mem only (`op_size` = 8; 16-byte pair).

  // Control flow, conditional ops, and flags.
  JMP,
  JCC,
  JRCXZ,  // E3 (JRCXZ/JECXZ/JCXZ based on `addr_size`).
  LOOP,
  LOOPE,
  LOOPNE,
  CALL,
  RET,
  LEAVE,
  CMOVCC,
  SETCC,
  CLC,
  STC,
  CMC,
  CLD,
  STD,
  LAHF,
  SAHF,
  PUSHF,
  POPF,

  // String operations.
  MOVS,
  CMPS,
  STOS,
  LODS,
  SCAS,
  INS,
  OUTS,

  // System, I/O, fences, and descriptor/segment helpers.
  SYSCALL,
  SYSRET,
  INT3,
  INT,
  IRET,  // CF (`op_size` = 8 for IRETQ, 4 for IRETD, 2 for IRET).
  CLI,
  STI,
  HLT,
  RDMSR,
  WRMSR,
  CPUID,
  RDTSC,
  RDTSCP,
  IN,
  OUT,
  INVLPG,
  SWAPGS,
  CLAC,
  STAC,
  SGDT,
  SIDT,
  LGDT,
  LIDT,
  SLDT,
  STR,
  LLDT,
  LTR,
  VERR,
  VERW,
  LAR,
  LSL,
  RDFSBASE,
  RDGSBASE,
  WRFSBASE,
  WRGSBASE,
  LFENCE,
  MFENCE,
  SFENCE,
  CLFLUSH,
  CLFLUSHOPT,
};

// Legacy and REX prefix state parsed before the opcode byte.
struct X86Prefixes {
  bool lock = false;                         // 0xF0.
  bool rep = false;                          // 0xF3 (REP/REPE/REPZ or mandatory prefix).
  bool repne = false;                        // 0xF2 (REPNE/REPNZ or mandatory prefix).
  bool p66 = false;                          // 0x66 (operand-size override or mandatory prefix).
  bool p67 = false;                          // 0x67 (address-size override).
  uint8_t seg_override = kX86NoSegOverride;  // `X86Seg` value or `kX86NoSegOverride`.
  bool has_rex = false;                      // True iff an active REX byte preceded the opcode.
  uint8_t rex = 0U;                          // Raw active REX byte (0 when `!has_rex`).
  bool rex_w = false;                        // REX.W (bit 3): 64-bit operand width.
  bool rex_r = false;                        // REX.R (bit 2): ModR/M `reg` extension.
  bool rex_x = false;                        // REX.X (bit 1): SIB `index` extension.
  bool rex_b = false;                        // REX.B (bit 0): ModR/M `rm`/SIB `base`/op-reg ext.
};

// Complete decoded representation of a single x86_64 instruction.
struct X86DecodedInsn {
  X86DecodeStatus status = X86DecodeStatus::INVALID_UD;
  X86OpKind op = X86OpKind::INVALID;
  X86OpcodeMap map = X86OpcodeMap::ONE_BYTE;
  X86OperandForm operand_form = X86OperandForm::NONE;
  uint8_t opcode = 0U;     // Final opcode byte within `map`.
  uint8_t length = 0U;     // Total encoded length (`1..15` on `OK`).

  uint8_t op_size = 0U;    // Destination/effective operand width in bytes (`1/2/4/8`).
  uint8_t src_size = 0U;   // Source operand width in bytes (differs on MOVZX/MOVSX/MOVSXD).
  uint8_t addr_size = 0U;  // Effective address calculation width in bytes (`2/4/8`).

  X86Prefixes prefixes{};

  bool has_modrm = false;
  uint8_t modrm_mod = 0U;   // Raw `mod` field (`0..3`).
  uint8_t reg = 0U;         // Extended `reg` or opcode-encoded GPR index (`0..15`).
  uint8_t rm = 0U;          // Extended `rm` register index (`0..15`).
  uint8_t seg_reg = 0U;     // `X86Seg` index for `MOV Sreg` / `PUSH_SEG` / `POP_SEG`.

  bool dst_is_mem = false;  // True when the instruction writes to the decoded memory operand.
  bool is_mem = false;      // True when ModR/M specifies a memory operand (`mod != 3`).
  bool is_rip_rel = false;  // True when `mod == 0 && raw_rm == 5` in `LONG_64`.
  bool has_base = false;
  bool has_index = false;
  uint8_t mem_base = 0U;   // Extended base GPR index (`0..15`).
  uint8_t mem_index = 0U;  // Extended index GPR index (`0..15`).
  uint8_t mem_scale = 1U;  // SIB scale factor (`1/2/4/8`).

  uint8_t disp_size = 0U;  // Encoded displacement or rel-branch width (`0/1/2/4`).
  int64_t disp = 0;        // Sign-extended displacement or relative branch offset.

  bool has_imm = false;
  bool has_imm2 = false;
  uint8_t imm_size = 0U;  // Encoded primary immediate byte width (`0/1/2/4/8`).
  uint64_t imm = 0ULL;    // Primary immediate (sign-extended where architecturally defined).
  uint64_t imm2 = 0ULL;   // Secondary immediate for multi-immediate extensions.

  uint8_t cc = 0U;        // Architectural condition code (`0..15`) for `JCC`/`CMOVCC`/`SETCC`.
};

// Decodes a single x86_64 instruction starting at `bytes[0..max_len - 1]` in
// execution mode `mode`. Never reads past `max_len`.
X86DecodedInsn DecodeX86Insn(const uint8_t* bytes, size_t max_len,
                             X86ExecMode mode = X86ExecMode::LONG_64) noexcept;

}  // namespace prism
