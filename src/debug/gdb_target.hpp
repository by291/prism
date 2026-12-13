#pragma once

// =============================================================================
// debug/gdb_target.hpp — Arch-Neutral Debugger Target Interface
// =============================================================================
//
// Decouples the GDB Remote Serial Protocol server (`GdbStub`) from `Machine`
// and guest ISA internals so protocol dispatch, XML serving, and TCP handling
// work identically across guest architectures (RV64, AArch64) and can be
// tested deterministically with lightweight mock targets.
//
// ARCHITECTURAL INVARIANTS:
//   - Strictly arch-neutral: never includes `core/arch/*` or assumes a fixed
//     register count or uniform 8-byte core register width.
//   - Core register layout for `g`/`G` packets is queried via `CoreRegCount()`
//     and `CoreRegByteSize(regnum)`, supporting both uniform 64-bit layouts
//     (RV64: 33 × 8 B) and mixed-width layouts (AArch64: 33 × 8 B + 4 B CPSR).
//   - All RSP thread-selection state (`Hg`, `Hc`, stop thread) lives in
//     `GdbStub`, which passes the resolved 0-based `cpu_id` explicitly.
// =============================================================================

#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <unordered_map>
#include <vector>

#include "core/cpu/watchpoint.hpp"
#include "core/types.hpp"

namespace prism {

// Reason the guest transitioned from running/stepping to stopped in `GdbStub`.
enum class GdbStopReason : uint8_t {
  NONE,
  TRAP,          // Entry pause or single-step (`T05thread:01;`).
  SW_BREAK,      // Software breakpoint `Z0` (`T05swbreak:;thread:01;`).
  HW_BREAK,      // Hardware breakpoint `Z1` (`T05hwbreak:;thread:01;`).
  WATCH_WRITE,   // Write watchpoint `Z2` (`T05watch:<hex>;thread:01;`).
  WATCH_READ,    // Read watchpoint `Z3` (`T05rwatch:<hex>;thread:01;`).
  WATCH_ACCESS,  // Access watchpoint `Z4` (`T05awatch:<hex>;thread:01;`).
  INTERRUPT,     // Asynchronous `Ctrl-C` (`S02` on 1-CPU, `T02thread:<tid>;` on SMP).
  EXITED,        // Guest terminated cleanly (`W<exit_code>`).
};

// Execution command returned by `GdbStub::ServeUntilResume` to `Machine::Run`.
enum class GdbAction : uint8_t {
  NONE,
  CONTINUE,
  STEP,
  DETACH,
  KILL,
};

// Resume directive returned by `GdbStub::ServeUntilResume`, pairing the
// requested action with the 0-based guest CPU index targeted by `s`/`vCont;s`.
struct GdbResumeRequest {
  GdbAction action = GdbAction::NONE;
  uint32_t target_cpu = 0U;
};

// Abstract stateless multi-CPU target inspected and controlled by `GdbStub`.
// All RSP thread-selection state (`Hg`, `Hc`, stop thread) lives in `GdbStub`,
// which passes the resolved 0-based `cpu_id` explicitly on each call.
class GdbTarget {
 public:
  virtual ~GdbTarget() = default;

  // Returns the GDB Target Description XML map (`target.xml` and feature
  // annexes) served via `qXfer:features:read`.
  virtual std::unordered_map<std::string, std::string> BuildTargetXmlMap() const = 0;

  // Number of core registers serialized consecutively in `g`/`G` packets
  // (`33` for RV64 `x0..x31 + pc`; `34` for AArch64 `x0..x30 + sp + pc + cpsr`).
  virtual uint32_t CoreRegCount() const noexcept = 0;

  // Byte width of core register `regnum` (`0 <= regnum < CoreRegCount()`) in
  // `g`/`G` packets (`8` for RV64 GPRs/PC; `8` for AArch64 X/SP/PC, `4` for CPSR).
  virtual size_t CoreRegByteSize(uint32_t regnum) const noexcept = 0;

  // Architectural GDB register number for the program counter (used when a
  // client sends `c<addr>` or `s<addr>`).
  virtual uint32_t PcRegNum() const noexcept { return 32U; }

  // Number of guest CPUs exposed as 1-based GDB threads (`1..CpuCount()`).
  virtual uint32_t CpuCount() const noexcept { return 1U; }

  // Human-readable per-CPU summary returned for `qThreadExtraInfo,<tid>`
  // (for example, `"Hart 0 (M)"` on RV64 or `"CPU 1 (EL1, WFI)"` on AArch64).
  virtual std::string ThreadExtraInfo(uint32_t cpu_id) const {
    return "CPU " + std::to_string(cpu_id);
  }

  // Reads register `regnum` on `cpu_id` into `out` in target little-endian
  // byte order. Returns `false` if `cpu_id` or `regnum` is unsupported.
  virtual bool ReadReg(uint32_t cpu_id, uint32_t regnum, std::vector<uint8_t>& out) const = 0;

  // Writes register `regnum` on `cpu_id` from little-endian `data`. Returns
  // `false` if `cpu_id`/`regnum` is unsupported, read-only, or size mismatches.
  virtual bool WriteReg(uint32_t cpu_id, uint32_t regnum, std::span<const uint8_t> data) = 0;

  // Side-effect-free virtual/physical guest memory read using `cpu_id`'s MMU (`m`).
  virtual bool ReadMemory(uint32_t cpu_id, Addr vaddr, size_t len,
                          std::vector<uint8_t>& out) const = 0;

  // Side-effect-free atomic guest memory write using `cpu_id`'s MMU (`M` / `X`).
  virtual bool WriteMemory(uint32_t cpu_id, Addr vaddr, std::span<const uint8_t> data) = 0;

  // Adds/removes software (`is_hw == false`) or hardware (`is_hw == true`)
  // instruction breakpoints at guest virtual PC `vaddr` across all CPUs.
  virtual bool AddBreakpoint(Addr vaddr, bool is_hw) = 0;
  virtual bool RemoveBreakpoint(Addr vaddr, bool is_hw) = 0;

  // Adds/removes host-managed data watchpoints (`Z2` write, `Z3` read, `Z4`
  // access) over guest virtual byte range `[vaddr, vaddr + len)` across all
  // CPUs. Default returns `false` for targets without watchpoint support.
  virtual bool AddWatchpoint(Addr /*vaddr*/, uint64_t /*len*/, WatchpointType /*type*/) {
    return false;
  }
  virtual bool RemoveWatchpoint(Addr /*vaddr*/, uint64_t /*len*/, WatchpointType /*type*/) {
    return false;
  }

  // Clears all active breakpoints and watchpoints (called on detach/kill/EOF).
  virtual void ClearAllBreakpoints() = 0;
};

}  // namespace prism
