// =============================================================================
// jit/frontend/x86_64/x86_flag_liveness.cpp — Intra-TB x86_64 Flag Liveness
// =============================================================================

#include "jit/frontend/x86_64/x86_flag_liveness.hpp"

#include <cstddef>

namespace prism {

uint8_t X86CondFlagMask(uint8_t cc) noexcept {
  switch (cc & 0x0EU) {
    case 0x0U:  // O / NO
      return X86FlagMask::kOf;
    case 0x2U:  // B / AE
      return X86FlagMask::kCf;
    case 0x4U:  // E / NE
      return X86FlagMask::kZf;
    case 0x6U:  // BE / A
      return static_cast<uint8_t>(X86FlagMask::kCf | X86FlagMask::kZf);
    case 0x8U:  // S / NS
      return X86FlagMask::kSf;
    case 0xAU:  // P / NP
      return X86FlagMask::kPf;
    case 0xCU:  // L / GE
      return static_cast<uint8_t>(X86FlagMask::kSf | X86FlagMask::kOf);
    case 0xEU:  // LE / G
      return static_cast<uint8_t>(X86FlagMask::kZf | X86FlagMask::kSf | X86FlagMask::kOf);
    default:
      return X86FlagMask::kAllArith;
  }
}

X86InsnFlagEffect ClassifyX86InsnFlags(const X86DecodedInsn& insn) noexcept {
  constexpr X86InsnFlagEffect kBarrier{0U, 0U, /*is_barrier=*/true};

  // Any decode error (`TOO_LONG_GP`, `INVALID_UD`, `NEED_MORE_BYTES`) or `LOCK`
  // prefix may trap (`#GP`/`#UD`) or execute an atomic memory helper.
  if (insn.status != X86DecodeStatus::OK || insn.prefixes.lock) {
    return kBarrier;
  }

  // `NOP`, `PAUSE`, and `LEA` never touch memory or fault (even when `LEA` or
  // multi-byte `0F 1F` `NOP` carries a ModR/M memory encoding `is_mem == true`).
  if (insn.op == X86OpKind::NOP || insn.op == X86OpKind::PAUSE || insn.op == X86OpKind::LEA) {
    return X86InsnFlagEffect{0U, 0U, /*is_barrier=*/false};
  }

  // Any instruction with an explicit memory operand (ModR/M or `moffs` direct
  // offset) can trap `#PF`/`#SS`/`#GP` and must observe exact architectural RFLAGS.
  if (insn.is_mem || insn.dst_is_mem || insn.operand_form == X86OperandForm::MOFFS_TO_ACC ||
      insn.operand_form == X86OperandForm::ACC_TO_MOFFS) {
    return kBarrier;
  }

  const uint64_t shift_count_mask = (insn.op_size == 8U) ? 63ULL : 31ULL;

  switch (insn.op) {
    // Pure non-faulting register moves, extensions, swaps, and `NOT`/`CLD`/`STD`.
    case X86OpKind::MOV:
    case X86OpKind::MOVZX:
    case X86OpKind::MOVSX:
    case X86OpKind::MOVSXD:
    case X86OpKind::XCHG:
    case X86OpKind::BSWAP:
    case X86OpKind::CBW_CWDE_CDQE:
    case X86OpKind::CWD_CDQ_CQO:
    case X86OpKind::NOT:
    case X86OpKind::CLD:
    case X86OpKind::STD:
      return X86InsnFlagEffect{0U, 0U, /*is_barrier=*/false};

    // Pure register ALU & bit-count ops unconditionally overwriting all 6 flags.
    case X86OpKind::ADD:
    case X86OpKind::SUB:
    case X86OpKind::CMP:
    case X86OpKind::AND:
    case X86OpKind::OR:
    case X86OpKind::XOR:
    case X86OpKind::TEST:
    case X86OpKind::NEG:
    case X86OpKind::XADD:
    case X86OpKind::CMPXCHG:
    case X86OpKind::POPCNT:
    case X86OpKind::TZCNT:
    case X86OpKind::LZCNT:
      return X86InsnFlagEffect{0U, X86FlagMask::kAllArith, /*is_barrier=*/false};

    // Carry-consuming ALU ops: read `CF`, overwrite all 6 arithmetic flags.
    case X86OpKind::ADC:
    case X86OpKind::SBB:
      return X86InsnFlagEffect{X86FlagMask::kCf, X86FlagMask::kAllArith, /*is_barrier=*/false};

    // `INC`/`DEC`: overwrite `PF|AF|ZF|SF|OF` and preserve prior `CF`.
    case X86OpKind::INC:
    case X86OpKind::DEC:
      return X86InsnFlagEffect{0U, static_cast<uint8_t>(X86FlagMask::kAllArith & ~X86FlagMask::kCf),
                               /*is_barrier=*/false};

    // `MUL`/`IMUL`: matches `trans_x86_alu.cpp` overwriting `CF|OF` and
    // preserving `PF|AF|ZF|SF`.
    case X86OpKind::MUL:
    case X86OpKind::IMUL:
      return X86InsnFlagEffect{0U, static_cast<uint8_t>(X86FlagMask::kCf | X86FlagMask::kOf),
                               /*is_barrier=*/false};

    // `BSF`/`BSR`: matches `trans_x86_alu.cpp` overwriting `ZF` only.
    case X86OpKind::BSF:
    case X86OpKind::BSR:
      return X86InsnFlagEffect{0U, X86FlagMask::kZf, /*is_barrier=*/false};

    // Register `BT`/`BTS`/`BTR`/`BTC`: overwrite `CF` only.
    case X86OpKind::BT:
    case X86OpKind::BTS:
    case X86OpKind::BTR:
    case X86OpKind::BTC:
      return X86InsnFlagEffect{0U, X86FlagMask::kCf, /*is_barrier=*/false};

    // Immediate non-zero shifts overwrite all 6 arithmetic flags; zero-count or
    // variable `CL` shifts preserve all prior flags when count == 0 (`def = 0`).
    case X86OpKind::SHL:
    case X86OpKind::SHR:
    case X86OpKind::SAR:
      if (insn.operand_form == X86OperandForm::RM_IMM && (insn.imm & shift_count_mask) != 0ULL) {
        return X86InsnFlagEffect{0U, X86FlagMask::kAllArith, /*is_barrier=*/false};
      }
      return X86InsnFlagEffect{0U, 0U, /*is_barrier=*/false};

    // Immediate non-zero double-precision shifts overwrite all 6 arithmetic flags;
    // zero-count or variable `CL` double shifts preserve all flags when count == 0.
    case X86OpKind::SHLD:
    case X86OpKind::SHRD:
      if (insn.operand_form == X86OperandForm::RM_REG_IMM &&
          (insn.imm & shift_count_mask) != 0ULL) {
        return X86InsnFlagEffect{0U, X86FlagMask::kAllArith, /*is_barrier=*/false};
      }
      return X86InsnFlagEffect{0U, 0U, /*is_barrier=*/false};

    // Immediate non-zero rotates overwrite `CF` (and `OF` iff masked count == 1);
    // zero-count or variable `CL` rotates may leave all flags unchanged (`def = 0`).
    case X86OpKind::ROL:
    case X86OpKind::ROR:
      if (insn.operand_form == X86OperandForm::RM_IMM) {
        const uint64_t cnt = insn.imm & shift_count_mask;
        if (cnt == 1ULL) {
          return X86InsnFlagEffect{0U, static_cast<uint8_t>(X86FlagMask::kCf | X86FlagMask::kOf),
                                   /*is_barrier=*/false};
        }
        if (cnt != 0ULL) {
          return X86InsnFlagEffect{0U, X86FlagMask::kCf, /*is_barrier=*/false};
        }
      }
      return X86InsnFlagEffect{0U, 0U, /*is_barrier=*/false};

    // `RCL`/`RCR` always consume `CF` (when count != 0) and overwrite `CF` (plus
    // `OF` iff masked count == 1) on non-zero immediate counts.
    case X86OpKind::RCL:
    case X86OpKind::RCR:
      if (insn.operand_form == X86OperandForm::RM_IMM) {
        const uint64_t cnt = insn.imm & shift_count_mask;
        if (cnt == 1ULL) {
          return X86InsnFlagEffect{X86FlagMask::kCf,
                                   static_cast<uint8_t>(X86FlagMask::kCf | X86FlagMask::kOf),
                                   /*is_barrier=*/false};
        }
        if (cnt != 0ULL) {
          return X86InsnFlagEffect{X86FlagMask::kCf, X86FlagMask::kCf, /*is_barrier=*/false};
        }
        return X86InsnFlagEffect{0U, 0U, /*is_barrier=*/false};
      }
      return X86InsnFlagEffect{X86FlagMask::kCf, 0U, /*is_barrier=*/false};

    // Register-only conditional move / set: read only the flags tested by `cc`.
    case X86OpKind::CMOVCC:
    case X86OpKind::SETCC:
      return X86InsnFlagEffect{X86CondFlagMask(insn.cc), 0U, /*is_barrier=*/false};

    // Explicit `CF` / `AH` flag-manipulation instructions (never fault without `LOCK`).
    case X86OpKind::CLC:
    case X86OpKind::STC:
      return X86InsnFlagEffect{0U, X86FlagMask::kCf, /*is_barrier=*/false};
    case X86OpKind::CMC:
      return X86InsnFlagEffect{X86FlagMask::kCf, X86FlagMask::kCf, /*is_barrier=*/false};
    case X86OpKind::LAHF:
      return X86InsnFlagEffect{
          static_cast<uint8_t>(X86FlagMask::kSf | X86FlagMask::kZf | X86FlagMask::kAf |
                               X86FlagMask::kPf | X86FlagMask::kCf),
          0U, /*is_barrier=*/false};
    case X86OpKind::SAHF:
      return X86InsnFlagEffect{
          0U,
          static_cast<uint8_t>(X86FlagMask::kSf | X86FlagMask::kZf | X86FlagMask::kAf |
                               X86FlagMask::kPf | X86FlagMask::kCf),
          /*is_barrier=*/false};

    // Conservative barrier for every stack, string, divide, control-flow,
    // system, FP/SIMD/x87, trap, or unrecognized opcode.
    default:
      return kBarrier;
  }
}

void ComputeX86BlockFlagLiveness(std::span<const X86DecodedInsn> insns,
                                 std::vector<uint8_t>& live_after_out) {
  const size_t n = insns.size();
  live_after_out.resize(n);

  uint8_t live = X86FlagMask::kAllArith;
  for (size_t idx = n; idx-- > 0U;) {
    live_after_out[idx] = live;
    const X86InsnFlagEffect eff = ClassifyX86InsnFlags(insns[idx]);
    if (eff.is_barrier) {
      live = X86FlagMask::kAllArith;
    } else {
      live = static_cast<uint8_t>((live & ~eff.def_mask) | eff.use_mask);
    }
  }
}

}  // namespace prism
