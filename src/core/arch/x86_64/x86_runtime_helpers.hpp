#pragma once

// =============================================================================
// core/arch/x86_64/x86_runtime_helpers.hpp — x86_64 C-ABI Runtime Helpers
// =============================================================================
//
// Defines `X86RuntimeEnv` (bound to `CpuState::machine_ptr`), `X86HelperTable`,
// argument-packing codecs, and the complete C-ABI helper surface consumed by
// the x86_64 translator, IR interpreter, and JIT backends.
//
// Every helper matches Prism's uniform 5-parameter C-ABI signature (`HelperFn`):
//   `uint64_t fn(CpuState* cpu, uint64_t a0, uint64_t a1, uint64_t a2, uint64_t a3)`
//
// Exact per-helper argument layouts are documented inline beside each declaration.
// =============================================================================

#include <atomic>
#include <cstdint>
#include <functional>
#include <mutex>

#include "core/arch/x86_64/x86_mmu.hpp"
#include "core/arch/x86_64/x86_sysregs.hpp"
#include "core/cpu/cpu_state.hpp"
#include "core/cpu/jit_helpers.hpp"
#include "core/cpu/watchpoint.hpp"
#include "core/stats.hpp"

namespace prism {

class AddressSpace;
class IoPortSpace;
class SoftTlb;

// String-instruction opcode kind for `HelperX86RepString`.
enum class X86StringOp : uint8_t {
  MOVS = 0,
  STOS = 1,
  LODS = 2,
  CMPS = 3,
  SCAS = 4,
};

// Repetition prefix kind for `HelperX86RepString`.
// `REP` and `REPE`/`REPZ` share opcode prefix `0xF3` (`1`).
enum class X86RepPrefix : uint8_t {
  NONE = 0,
  REP = 1,
  REPE = 1,
  REPNE = 2,
};

// Descriptor query operation kind for `HelperX86SegQuery`.
enum class X86SegQueryKind : uint8_t {
  LAR = 0,
  LSL = 1,
  VERR = 2,
  VERW = 3,
};

// -----------------------------------------------------------------------------
// Argument Packing Codecs for `X86RuntimeHelpers`
// -----------------------------------------------------------------------------

// `HelperX86AtomicRmw` `a1`: [7:0] size, [15:8] X86AtomicOp, [16] is_ss_seg, [47:32] insns.
constexpr uint64_t PackX86AtomicArg(uint8_t size, X86AtomicOp op, bool is_ss_seg,
                                    uint16_t insns) noexcept {
  return static_cast<uint64_t>(size) | (static_cast<uint64_t>(op) << 8) |
         (is_ss_seg ? (uint64_t{1} << 16) : 0ULL) | (static_cast<uint64_t>(insns) << 32);
}

// `HelperX86Cmpxchg` `a1`: [7:0] size, [8] is_ss_seg, [31:16] insns.
constexpr uint64_t PackX86CmpxchgArg(uint8_t size, bool is_ss_seg, uint16_t insns) noexcept {
  return static_cast<uint64_t>(size) | (is_ss_seg ? (uint64_t{1} << 8) : 0ULL) |
         (static_cast<uint64_t>(insns) << 16);
}

// `HelperX86Cmpxchg16b` `a1`: [0] is_ss_seg, [1] is_8b, [31:16] insns.
constexpr uint64_t PackX86Cmpxchg16bArg(bool is_ss_seg, uint16_t insns,
                                        bool is_8b = false) noexcept {
  return (is_ss_seg ? 1ULL : 0ULL) | (is_8b ? 2ULL : 0ULL) | (static_cast<uint64_t>(insns) << 16);
}

// `HelperX86RepString` `a0`:
//   [3:0] X86StringOp, [7:4] width (1/2/4/8), [11:8] X86RepPrefix,
//   [15:12] addr_size_bytes (0 or 8 -> 64-bit, 4 -> 32-bit, 2 -> 16-bit),
//   [31:16] insns, [35:32] seg_override (`X86Seg` 0..5, or `0xF` for default `DS`).
constexpr uint64_t PackX86RepStringArg(X86StringOp op, uint8_t width, X86RepPrefix rep,
                                       uint8_t addr_size_bytes, uint16_t insns,
                                       uint8_t seg_override = 0xFFU) noexcept {
  return (static_cast<uint64_t>(op) & 0xFULL) | ((static_cast<uint64_t>(width) & 0xFULL) << 4) |
         ((static_cast<uint64_t>(rep) & 0xFULL) << 8) |
         ((static_cast<uint64_t>(addr_size_bytes) & 0xFULL) << 12) |
         (static_cast<uint64_t>(insns) << 16) |
         ((static_cast<uint64_t>(seg_override) & 0xFULL) << 32);
}

// `HelperX86IoOut` `a2`: [7:0] byte width (1/2/4), [23:8] insns.
constexpr uint64_t PackX86IoOutArg(uint8_t width, uint16_t insns) noexcept {
  return static_cast<uint64_t>(width) | (static_cast<uint64_t>(insns) << 8);
}

// `HelperX86LgdtLidt` / `HelperX86SgdtSidt` `a1`:
//   [0] is_lidt/is_sidt, [1] is_64bit_operand, [15:8] op_size (2, 4, or 8;
//   0 falls back to `is_64bit_operand ? 8 : 4`), [31:16] insns.
constexpr uint64_t PackX86DescTableArg(bool is_lidt, bool is_64bit_operand, uint16_t insns,
                                       uint8_t op_size = 0U) noexcept {
  return (is_lidt ? 1ULL : 0ULL) | (is_64bit_operand ? 2ULL : 0ULL) |
         (static_cast<uint64_t>(op_size) << 8) | (static_cast<uint64_t>(insns) << 16);
}

// `HelperX86FarJumpCall` `a1` metadata bits OR'd with runtime 16-bit `new_sel`:
//   [15:0] new_sel, [23:16] op_size (2/4/8), [24] is_call, [47:32] insns.
constexpr uint64_t PackX86FarBranchMeta(bool is_call, uint8_t op_size, uint16_t insns) noexcept {
  return (static_cast<uint64_t>(op_size) << 16) | (is_call ? (uint64_t{1} << 24) : 0ULL) |
         (static_cast<uint64_t>(insns) << 32);
}

// `HelperX86LtrLldt` `a1`: [0] is_ltr, [31:16] insns.
constexpr uint64_t PackX86SysSelArg(bool is_ltr, uint16_t insns) noexcept {
  return (is_ltr ? 1ULL : 0ULL) | (static_cast<uint64_t>(insns) << 16);
}

// `HelperX86LoadSeg` `a1`: [3:0] X86Seg, [31:16] insns.
constexpr uint64_t PackX86LoadSegArg(X86Seg seg, uint16_t insns) noexcept {
  return (static_cast<uint64_t>(seg) & 0xFULL) | (static_cast<uint64_t>(insns) << 16);
}

// `HelperX86SegQuery` `a1`:
//   [1:0] X86SegQueryKind, [5:2] dst_reg, [9:6] op_size (2/4/8), [31:16] insns.
constexpr uint64_t PackX86SegQueryArg(X86SegQueryKind kind, uint8_t dst_reg, uint8_t op_size,
                                      uint16_t insns) noexcept {
  return (static_cast<uint64_t>(kind) & 0x3ULL) | ((static_cast<uint64_t>(dst_reg) & 0xFULL) << 2) |
         ((static_cast<uint64_t>(op_size) & 0xFULL) << 6) | (static_cast<uint64_t>(insns) << 16);
}

// Per-CPU x86_64 runtime environment pointed to by `CpuState::machine_ptr`.
struct X86RuntimeEnv {
  X86SysRegBank* sysregs = nullptr;
  X86Mmu* mmu = nullptr;
  SoftTlb* tlb = nullptr;
  AddressSpace* bus = nullptr;
  IoPortSpace* io_ports = nullptr;
  std::mutex* mmio_amo_mutex = nullptr;
  ExecStats* stats = nullptr;
  const std::atomic<bool>* stop_requested = nullptr;

  bool hlt_requested = false;
  // Latched `RFLAGS.IF` snapshot captured by `HelperX86Hlt` so `CLI; HLT`
  // ignores maskable interrupts and timers while still waking on NMI/reset.
  bool hlt_if_enabled = true;
  // Architectural 1-instruction `STI` interrupt shadow backstop (Intel SDM
  // Vol. 2B `STI`): set when `STI` transitions `IF` `0 -> 1` and cleared on the
  // next `DeliverPendingIrq` / trap / reset. Ensures maskable IRQs cannot slip
  // between `STI` and a shadowed `HLT` even across 4 KiB page boundaries or
  // single-step TB exits.
  bool sti_shadow_active = false;
  Addr sti_shadow_pc = 0ULL;

  // Transient guest-debug tracking flags (Intel SDM Vol. 3B Ch. 17/18), reset
  // on boot/real-mode reset and drained across single-step boundaries:
  //   - `mov_ss_shadow_pending`: armed by non-faulting `MOV SS` / `POP SS` in
  //     `HelperX86LoadSeg` to suppress `#DB` on its own retirement boundary
  //     and activate `mov_ss_shadow_active` for the immediately following insn.
  //   - `mov_ss_shadow_active`: active across the 1 instruction following
  //     `MOV SS` / `POP SS` to suppress pre-instruction exec `#DB` and IRQs.
  //   - `retired_iret`: set by non-faulting `HelperX86Iretq` so post-insn
  //     cleanup preserves `RFLAGS.RF` restored from the stack frame.
  //   - `syscall_cleared_tf`: set when `HelperX86Syscall` clears `RFLAGS.TF`
  //     via `IA32_FMASK` (`SFMASK`), suppressing `#DB` at `LSTAR`.
  //   - `pre_step_tf`: pre-instruction `RFLAGS.TF` snapshot consumed by
  //     `HelperX86RepString` to yield after each single iteration.
  //   - `pending_io_db_mask`: `DR6.B0..B3` mask latched by `HelperX86IoIn` /
  //     `HelperX86IoOut` when `CR4.DE == 1` and an I/O watchpoint matches.
  bool mov_ss_shadow_pending = false;
  bool mov_ss_shadow_active = false;
  bool retired_iret = false;
  bool syscall_cleared_tf = false;
  bool pre_step_tf = false;
  uint8_t pending_io_db_mask = 0U;

  WatchpointHit gdb_watch_info{};

  // Optional deterministic guest TSC callback used by `RDTSC`/`RDTSCP` (falls
  // back to `cpu->instret` when unset; `IA32_TSC_ADJUST` is always added).
  std::function<uint64_t()> tsc_source;

  // Engine / SMP coherency hooks mirroring `A64RuntimeEnv` (`priv_bank`:
  // `0` = Ring 3 user, `1` = supervisor, `2` = flat/unpaged machine).
  std::function<void()> on_flush_vaddr_cache;
  std::function<void()> on_flush_non_global_vaddr;
  std::function<void(bool user_only, bool fp_only)> on_flush_spec_vaddr;
  std::function<void(uint64_t vaddr, bool napot_active, bool asid_scoped)> on_flush_vaddr_page;
  std::function<void(uint8_t priv_bank)> on_priv_change;
  std::function<void(uint64_t paddr)> on_code_page_write;
  std::function<void()> on_drain_smc;
  std::function<void(uint8_t scope, uint64_t vaddr, bool asid_scoped)> on_broadcast_tlb_flush;
  std::function<void()> on_broadcast_icache_flush;
};

// Table of C-ABI helper function pointers consumed by x86_64 translators and
// JIT backends (`SlowPathHelpers()`).
struct X86HelperTable {
  HelperFn load_slow = nullptr;
  HelperFn store_slow = nullptr;
  HelperFn compute_rflags = nullptr;
  HelperFn eval_cond = nullptr;
  HelperFn div_u64 = nullptr;
  HelperFn div_s64 = nullptr;
  HelperFn mul_128 = nullptr;
  HelperFn atomic_rmw = nullptr;
  HelperFn cmpxchg = nullptr;
  HelperFn cmpxchg16b = nullptr;
  HelperFn rep_string = nullptr;
  HelperFn io_in = nullptr;
  HelperFn io_out = nullptr;
  HelperFn cpuid = nullptr;
  HelperFn rdmsr = nullptr;
  HelperFn wrmsr = nullptr;
  HelperFn read_cr = nullptr;
  HelperFn write_cr = nullptr;
  HelperFn rdtsc = nullptr;
  HelperFn invlpg = nullptr;
  HelperFn syscall = nullptr;
  HelperFn sysret = nullptr;
  HelperFn iretq = nullptr;
  HelperFn retf = nullptr;
  HelperFn hlt = nullptr;
  HelperFn lgdt_lidt = nullptr;
  HelperFn sgdt_sidt = nullptr;
  HelperFn ltr_lldt = nullptr;
  HelperFn str_sldt = nullptr;
  HelperFn load_seg = nullptr;
  HelperFn read_seg = nullptr;
  HelperFn seg_query = nullptr;
  HelperFn read_dr = nullptr;
  HelperFn write_dr = nullptr;
  HelperFn cli_sti = nullptr;
  HelperFn stac_clac = nullptr;
  HelperFn popf = nullptr;
  HelperFn swapgs = nullptr;
  HelperFn trap = nullptr;
  HelperFn load_xmm = nullptr;
  HelperFn store_xmm = nullptr;
  HelperFn sse_fp_exec = nullptr;
  HelperFn simd_int_exec = nullptr;
  HelperFn x87_exec = nullptr;
  HelperFn fxsave_fxrstor = nullptr;
  HelperFn crc32 = nullptr;
  HelperFn clts = nullptr;
  HelperFn read_seg_base = nullptr;
  HelperFn far_jmp_call = nullptr;
  HelperFn lmsw = nullptr;
  HelperFn smsw = nullptr;

  constexpr JitSlowPathHelpers SlowPathHelpers() const noexcept {
    return JitSlowPathHelpers{load_slow, store_slow, nullptr};
  }
};

// Returns the default x86_64 C-ABI helper table.
X86HelperTable MakeDefaultX86Helpers() noexcept;

// -----------------------------------------------------------------------------
// Direct C-ABI Helper Declarations (all follow `HelperFn`)
// -----------------------------------------------------------------------------

// `a0 = vaddr, a1 = PackMemArg(width, insns, mem_flags), a2 = pc, a3 = unused -> val`
uint64_t HelperX86LoadSlow(CpuState* cpu, uint64_t vaddr, uint64_t mem_arg, uint64_t pc,
                           uint64_t unused) noexcept;
// `a0 = vaddr, a1 = val, a2 = PackMemArg(width, insns, mem_flags), a3 = pc -> 0`
uint64_t HelperX86StoreSlow(CpuState* cpu, uint64_t vaddr, uint64_t val, uint64_t mem_arg,
                            uint64_t pc) noexcept;

// `a0 = X86CcOp, a1 = dst, a2 = src, a3 = src2 -> CF|PF|AF|ZF|SF|OF mask`
uint64_t HelperX86ComputeRflags(CpuState* cpu, uint64_t cc_op, uint64_t dst, uint64_t src,
                                uint64_t src2) noexcept;
// `a0 = cc (0..15), a1..a3 = unused -> 0 or 1`
uint64_t HelperX86EvalCond(CpuState* cpu, uint64_t cc, uint64_t unused1, uint64_t unused2,
                           uint64_t unused3) noexcept;

// `a0 = divisor, a1 = width (1/2/4/8), a2 = pc, a3 = insns -> 0` (updates `RAX`/`RDX`, `#DE`)
uint64_t HelperX86DivU64(CpuState* cpu, uint64_t divisor, uint64_t width, uint64_t pc,
                         uint64_t insns) noexcept;
uint64_t HelperX86DivS64(CpuState* cpu, uint64_t divisor, uint64_t width, uint64_t pc,
                         uint64_t insns) noexcept;
// `a0 = lhs, a1 = rhs, a2 = is_signed (0/1), a3 = unused -> lo` (writes `RDX:RAX`, sets `CF`/`OF`)
uint64_t HelperX86Mul128(CpuState* cpu, uint64_t lhs, uint64_t rhs, uint64_t is_signed,
                         uint64_t unused) noexcept;

// `a0 = vaddr, a1 = PackX86AtomicArg(...), a2 = operand, a3 = pc -> old_val` (updates flags)
uint64_t HelperX86AtomicRmw(CpuState* cpu, uint64_t vaddr, uint64_t packed, uint64_t operand,
                            uint64_t pc) noexcept;
// `a0 = vaddr, a1 = PackX86CmpxchgArg(...), a2 = desired, a3 = pc -> matched (0/1)`
uint64_t HelperX86Cmpxchg(CpuState* cpu, uint64_t vaddr, uint64_t packed, uint64_t desired,
                          uint64_t pc) noexcept;
// `a0 = vaddr, a1 = PackX86Cmpxchg16bArg(...), a2 = pc, a3 = unused -> matched (0/1)`
uint64_t HelperX86Cmpxchg16b(CpuState* cpu, uint64_t vaddr, uint64_t packed, uint64_t pc,
                             uint64_t unused) noexcept;

// `a0 = PackX86RepStringArg(...), a1 = pc, a2..a3 = unused -> 0` on completion
// or fault, or `1` when yielded mid-loop on `stop_requested` with `RCX > 0`
// (rewinding `cpu->pc = pc`, retiring `insns`, and zeroing `exec_budget` so
// the translator can branch to `EXIT_DIRECT(pc)`).
uint64_t HelperX86RepString(CpuState* cpu, uint64_t packed, uint64_t pc, uint64_t unused1,
                            uint64_t unused2) noexcept;

// `a0 = port, a1 = width (1/2/4), a2 = pc, a3 = insns -> value` (enforces `CPL <= IOPL`)
uint64_t HelperX86IoIn(CpuState* cpu, uint64_t port, uint64_t width, uint64_t pc,
                       uint64_t insns) noexcept;
// `a0 = port, a1 = value, a2 = PackX86IoOutArg(width, insns), a3 = pc -> 0`
uint64_t HelperX86IoOut(CpuState* cpu, uint64_t port, uint64_t value, uint64_t packed,
                        uint64_t pc) noexcept;

// `a0..a3 = unused -> 0` (reads `EAX`/`ECX`, writes `RAX`/`RBX`/`RCX`/`RDX`)
uint64_t HelperX86Cpuid(CpuState* cpu, uint64_t unused1, uint64_t unused2, uint64_t unused3,
                        uint64_t unused4) noexcept;
// `a0 = msr, a1 = pc, a2 = insns, a3 = unused -> 0` (CPL 0; writes `EAX`/`EDX`)
uint64_t HelperX86Rdmsr(CpuState* cpu, uint64_t msr, uint64_t pc, uint64_t insns,
                        uint64_t unused) noexcept;
// `a0 = msr, a1 = val, a2 = pc, a3 = insns -> 0` (CPL 0)
uint64_t HelperX86Wrmsr(CpuState* cpu, uint64_t msr, uint64_t val, uint64_t pc,
                        uint64_t insns) noexcept;
// `a0 = cr_idx (0/2/3/4/8), a1 = pc, a2 = insns, a3 = unused -> val` (CPL 0)
uint64_t HelperX86ReadCr(CpuState* cpu, uint64_t cr_idx, uint64_t pc, uint64_t insns,
                         uint64_t unused) noexcept;
// `a0 = cr_idx (0/2/3/4/8), a1 = val, a2 = pc, a3 = insns -> 0` (CPL 0)
uint64_t HelperX86WriteCr(CpuState* cpu, uint64_t cr_idx, uint64_t val, uint64_t pc,
                          uint64_t insns) noexcept;
// `a0 = is_rdtscp (0/1), a1..a3 = unused -> tsc` (writes `EAX`/`EDX`, and `ECX` if `is_rdtscp`)
uint64_t HelperX86Rdtsc(CpuState* cpu, uint64_t is_rdtscp, uint64_t unused1, uint64_t unused2,
                        uint64_t unused3) noexcept;
// `a0 = vaddr, a1 = pc, a2 = insns, a3 = unused -> 0` (CPL 0)
uint64_t HelperX86Invlpg(CpuState* cpu, uint64_t vaddr, uint64_t pc, uint64_t insns,
                         uint64_t unused) noexcept;

// `a0 = next_rip, a1 = pc, a2 = insns, a3 = unused -> target_rip`
uint64_t HelperX86Syscall(CpuState* cpu, uint64_t next_rip, uint64_t pc, uint64_t insns,
                          uint64_t unused) noexcept;
// `a0 = is_64bit (0/1), a1 = pc, a2 = insns, a3 = unused -> target_rip`
uint64_t HelperX86Sysret(CpuState* cpu, uint64_t is_64bit, uint64_t pc, uint64_t insns,
                         uint64_t unused) noexcept;
// `a0 = pc, a1 = insns, a2..a3 = unused -> target_rip`
uint64_t HelperX86Iretq(CpuState* cpu, uint64_t pc, uint64_t insns, uint64_t unused1,
                        uint64_t unused2) noexcept;
// `a0 = op_size | (imm16 << 16), a1 = pc, a2 = insns, a3 = unused -> target_rip`
uint64_t HelperX86Retf(CpuState* cpu, uint64_t packed, uint64_t pc, uint64_t insns,
                       uint64_t unused) noexcept;
// `a0 = next_rip, a1 = pc, a2 = insns, a3 = unused -> 0` (CPL 0)
uint64_t HelperX86Hlt(CpuState* cpu, uint64_t next_rip, uint64_t pc, uint64_t insns,
                      uint64_t unused) noexcept;

// `a0 = vaddr, a1 = PackX86DescTableArg(...), a2 = pc, a3 = unused -> 0` (CPL 0)
uint64_t HelperX86LgdtLidt(CpuState* cpu, uint64_t vaddr, uint64_t packed, uint64_t pc,
                           uint64_t unused) noexcept;
// `a0 = vaddr, a1 = PackX86DescTableArg(...), a2 = pc, a3 = unused -> 0` (unprivileged)
uint64_t HelperX86SgdtSidt(CpuState* cpu, uint64_t vaddr, uint64_t packed, uint64_t pc,
                           uint64_t unused) noexcept;
// `a0 = selector, a1 = PackX86SysSelArg(...), a2 = pc, a3 = unused -> 0` (CPL 0)
uint64_t HelperX86LtrLldt(CpuState* cpu, uint64_t selector, uint64_t packed, uint64_t pc,
                          uint64_t unused) noexcept;
// `a0 = is_str (0/1), a1..a3 = unused -> selector`
uint64_t HelperX86StrSldt(CpuState* cpu, uint64_t is_str, uint64_t unused1, uint64_t unused2,
                          uint64_t unused3) noexcept;
// `a0 = selector, a1 = PackX86LoadSegArg(...), a2 = pc, a3 = unused -> 0`
uint64_t HelperX86LoadSeg(CpuState* cpu, uint64_t selector, uint64_t packed, uint64_t pc,
                          uint64_t unused) noexcept;
// `a0 = X86Seg, a1..a3 = unused -> selector`
uint64_t HelperX86ReadSeg(CpuState* cpu, uint64_t seg_idx, uint64_t unused1, uint64_t unused2,
                          uint64_t unused3) noexcept;
// `a0 = X86Seg, a1..a3 = unused -> segment base` (used only in non-64 modes)
uint64_t HelperX86ReadSegBase(CpuState* cpu, uint64_t seg_idx, uint64_t unused1, uint64_t unused2,
                              uint64_t unused3) noexcept;
// `a0 = new_off, a1 = new_sel | PackX86FarBranchMeta(...), a2 = pc, a3 = next_linear -> target`
uint64_t HelperX86FarJumpCall(CpuState* cpu, uint64_t new_off, uint64_t sel_and_meta, uint64_t pc,
                              uint64_t next_linear) noexcept;
// `a0 = val16, a1 = pc, a2 = insns, a3 = unused -> 0` (CPL 0; preserves `CR0.PE` once set)
uint64_t HelperX86Lmsw(CpuState* cpu, uint64_t val, uint64_t pc, uint64_t insns,
                       uint64_t unused) noexcept;
// `a0..a3 = unused -> CR0[15:0]` (unprivileged MSW read)
uint64_t HelperX86Smsw(CpuState* cpu, uint64_t unused1, uint64_t unused2, uint64_t unused3,
                       uint64_t unused4) noexcept;
// `a0 = selector, a1 = PackX86SegQueryArg(...), a2 = pc, a3 = unused -> 0` (updates `ZF`)
uint64_t HelperX86SegQuery(CpuState* cpu, uint64_t selector, uint64_t packed, uint64_t pc,
                           uint64_t unused) noexcept;
// `a0 = dr_idx (0..7), a1 = pc, a2 = insns, a3 = unused -> val` (CPL 0)
uint64_t HelperX86ReadDr(CpuState* cpu, uint64_t dr_idx, uint64_t pc, uint64_t insns,
                         uint64_t unused) noexcept;
// `a0 = dr_idx (0..7), a1 = val, a2 = pc, a3 = insns -> 0` (CPL 0)
uint64_t HelperX86WriteDr(CpuState* cpu, uint64_t dr_idx, uint64_t val, uint64_t pc,
                          uint64_t insns) noexcept;
// `a0 = is_sti (0/1), a1 = pc, a2 = insns, a3 = next_rip -> 0` (enforces `CPL <= IOPL`)
uint64_t HelperX86CliSti(CpuState* cpu, uint64_t is_sti, uint64_t pc, uint64_t insns,
                         uint64_t next_rip) noexcept;
// `a0 = is_stac (0/1), a1 = pc, a2 = insns, a3 = unused -> 0` (CPL 0 + `CR4.SMAP`; O(1) TLB sync)
uint64_t HelperX86StacClac(CpuState* cpu, uint64_t is_stac, uint64_t pc, uint64_t insns,
                           uint64_t unused) noexcept;
// `a0 = popped_rflags, a1 = op_size (2/8), a2..a3 = unused -> 0` (enforces `CPL`/`IOPL` rules)
uint64_t HelperX86Popf(CpuState* cpu, uint64_t popped, uint64_t op_size, uint64_t unused1,
                       uint64_t unused2) noexcept;
// `a0 = pc, a1 = insns, a2..a3 = unused -> 0` (CPL 0, long mode)
uint64_t HelperX86Swapgs(CpuState* cpu, uint64_t pc, uint64_t insns, uint64_t unused1,
                         uint64_t unused2) noexcept;

// `a0 = packed trap code (PackX86TrapCode | optional kX86TrapSoftIntBit), a1 = tval, a2 = insns,
//  a3 = pc -> 0`
uint64_t HelperX86Trap(CpuState* cpu, uint64_t trap_code, uint64_t tval, uint64_t insns,
                       uint64_t pc) noexcept;

}  // namespace prism
