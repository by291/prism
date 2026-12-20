#pragma once

// =============================================================================
// core/types.hpp — Fundamental Guest Architecture, Address, and Privilege Types
// =============================================================================
//
// Shared architectural primitives used across the core, JIT, debug, hardware,
// and machine layers:
//   - `GuestArch` / `HostArch`: target guest and native host ISA identifiers.
//   - `Addr` / `RegIdx`: 64-bit guest addresses and 5-bit GPR indices (0..31).
//   - `kMaxCpus`: upper bound on simultaneous SMP CPUs across all boards.
//   - Page geometry constants (`kPageShift`, `kPageSize`, `kPageMask`,
//     `kStraddlePageOffset`) for 4 KiB base pages and universal
//     `kTbSpecFlagStraddle` bit in `TbKey::flags`.
//   - `PrivMode` & `AiaMode`: compact architectural enums kept in Layer 0 so
//     board/device configs remain free of `core/arch/*` dependencies.
//   - `MemWidth`, `MemWidthName`, `MemWidthBytes`, `Sext32`, and
//     `NormalizeLoadValue`: shared guest memory access width and sign-extension
//     contracts kept in Layer 0 (`core`) so runtime helpers never depend on IR.
// =============================================================================

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string_view>

namespace prism {

// Guest ISA architecture emulated by a `Machine` instance (`--arch`).
enum class GuestArch : uint8_t {
  RISCV64 = 0,
  AARCH64 = 1,
  X86_64 = 2,
};

// Returns the canonical lowercase CLI name for `arch`.
constexpr std::string_view GuestArchName(GuestArch arch) noexcept {
  switch (arch) {
    case GuestArch::RISCV64:
      return "riscv64";
    case GuestArch::AARCH64:
      return "aarch64";
    case GuestArch::X86_64:
      return "x86_64";
  }

  return "unknown";
}

// Parses a canonical `--arch` CLI value (`"riscv64"`, `"aarch64"`, or `"x86_64"`).
constexpr std::optional<GuestArch> ParseGuestArch(std::string_view name) noexcept {
  if (name == "riscv64") {
    return GuestArch::RISCV64;
  }
  if (name == "aarch64") {
    return GuestArch::AARCH64;
  }
  if (name == "x86_64") {
    return GuestArch::X86_64;
  }

  return std::nullopt;
}

// Guest virtual or physical address (64-bit effective addresses on RV64/AArch64).
using Addr = uint64_t;

// Architectural general-purpose register index (`0..31`).
using RegIdx = uint8_t;

inline constexpr std::size_t kNumGprs = 32;  // Integer registers (`x0..x31` / `X0..X30,SP`)
inline constexpr std::size_t kNumFprs =
    32;  // Floating-point / SIMD low lanes (`f0..f31` / `V0..V31`)

// Maximum supported simultaneous SMP CPUs across all boards (bounded by
// `AddressSpace::kMaxHartBits = 31` per-CPU code-page tracking bits).
inline constexpr uint32_t kMaxCpus = 8U;

// Standard 4 KiB base page geometry (shared by RV64 Sv39/48/57 and AArch64 4K).
inline constexpr uint64_t kPageShift = 12;
inline constexpr uint64_t kPageSize = 1ULL << kPageShift;
inline constexpr uint64_t kPageMask = kPageSize - 1ULL;

// Byte offset within a 4 KiB page where a 32-bit instruction in a 2-byte-aligned
// ISA (such as RV64C) straddles into the next page.
inline constexpr uint64_t kStraddlePageOffset = kPageSize - 2ULL;

// Universal `TbKey::flags` bit marking a page-straddling Translation Block
// across all guest architectures (`core/arch/*` and `jit/backend/tb_types.hpp`).
// Reserved at bit 31 outside every arch-specific specialization field so
// `ClassifyTbChain()` can mask and inspect straddling with zero `GuestArch`
// branching.
inline constexpr uint32_t kTbSpecFlagStraddle = uint32_t{1} << 31;

// RISC-V privilege levels (Privileged Architecture Spec §1.2).
// Values match the 2-bit architectural encoding stored in `mstatus.MPP` and
// `sstatus.SPP`; encoding `2` is reserved by the specification.
enum class PrivMode : uint8_t {
  USER = 0,
  SUPERVISOR = 1,
  MACHINE = 3,
};

// RISC-V Advanced Interrupt Architecture (AIA) platform interrupt controller
// mode (`--aia none|aplic|aplic-imsic`). Kept in Layer 0 `core/types.hpp` so
// platform configs and interrupt controller abstractions do not depend on
// `core/arch/riscv/*`.
enum class AiaMode : uint8_t {
  NONE = 0,         // Traditional SiFive PLIC.
  APLIC = 1,        // Dual-domain M/S APLIC in Direct Delivery mode.
  APLIC_IMSIC = 2,  // Dual-domain M/S APLIC (MSI mode) + per-hart M/S IMSIC + MSI-X.
};

// Native host ISA targeted by a `JitBackend`, `JitTrampoline`, or `Disassembler`.
enum class HostArch : uint8_t {
  ARM64 = 0,
  X86_64 = 1,
};

// Guest memory access width and sign-extension rule shared across `IrOp`
// (`GUEST_LOAD`/`GUEST_STORE`), JIT emitters, and `src/runtime/` C-ABI helpers.
enum class MemWidth : uint8_t {
  I8 = 0,   // 1-byte load sign-extended to 64 bits (or 1-byte store).
  U8 = 1,   // 1-byte load zero-extended to 64 bits (or 1-byte store).
  I16 = 2,  // 2-byte load sign-extended to 64 bits (or 2-byte store).
  U16 = 3,  // 2-byte load zero-extended to 64 bits (or 2-byte store).
  I32 = 4,  // 4-byte load sign-extended to 64 bits (or 4-byte store).
  U32 = 5,  // 4-byte load zero-extended to 64 bits (or 4-byte store).
  U64 = 6,  // 8-byte load/store.
};

// Returns the lowercase width suffix for `width`.
constexpr std::string_view MemWidthName(MemWidth width) noexcept {
  switch (width) {
    case MemWidth::I8:
      return "i8";
    case MemWidth::U8:
      return "u8";
    case MemWidth::I16:
      return "i16";
    case MemWidth::U16:
      return "u16";
    case MemWidth::I32:
      return "i32";
    case MemWidth::U32:
      return "u32";
    case MemWidth::U64:
      return "u64";
  }

  return "?";
}

// Byte width (`1`, `2`, `4`, or `8`) corresponding to `width`.
constexpr uint8_t MemWidthBytes(MemWidth width) noexcept {
  switch (width) {
    case MemWidth::I8:
    case MemWidth::U8:
      return 1;
    case MemWidth::I16:
    case MemWidth::U16:
      return 2;
    case MemWidth::I32:
    case MemWidth::U32:
      return 4;
    case MemWidth::U64:
      return 8;
  }

  return 0;
}

// Sign-extends the low 32 bits of `v` into a 64-bit unsigned representation.
constexpr uint64_t Sext32(uint32_t v) noexcept {
  return static_cast<uint64_t>(static_cast<int64_t>(static_cast<int32_t>(v)));
}

// Normalizes a raw guest memory load value according to `width`.
constexpr uint64_t NormalizeLoadValue(MemWidth width, uint64_t raw) noexcept {
  switch (width) {
    case MemWidth::I8:
      return static_cast<uint64_t>(static_cast<int64_t>(static_cast<int8_t>(raw)));
    case MemWidth::U8:
      return static_cast<uint8_t>(raw);
    case MemWidth::I16:
      return static_cast<uint64_t>(static_cast<int64_t>(static_cast<int16_t>(raw)));
    case MemWidth::U16:
      return static_cast<uint16_t>(raw);
    case MemWidth::I32:
      return Sext32(static_cast<uint32_t>(raw));
    case MemWidth::U32:
      return static_cast<uint32_t>(raw);
    case MemWidth::U64:
      return raw;
  }

  return raw;
}

// Returns `true` iff `size` is a valid RISC-V / MMIO scalar bus access width
// (`1`, `2`, `4`, or `8` bytes).
constexpr bool IsValidAccessSize(uint8_t size) noexcept {
  return size == 1U || size == 2U || size == 4U || size == 8U;
}

// Returns a little-endian low-byte mask covering `bytes` bytes (`0` -> `0`,
// `1` -> `0xFF`, ..., `>= 8` -> `~0ULL`), avoiding UB from shifting by 64.
constexpr uint64_t WidthMask(uint8_t bytes) noexcept {
  if (bytes == 0U) {
    return 0ULL;
  }
  if (bytes >= 8U) {
    return ~uint64_t{0};
  }
  return (uint64_t{1} << (static_cast<uint64_t>(bytes) * 8ULL)) - 1ULL;
}

// Overflow-safe half-open interval overlap check for `[a_start, a_start + a_len)`
// and `[b_start, b_start + b_len)`. Adjacent touching intervals (`a_end == b_start`)
// and zero-length intervals do NOT overlap.
constexpr bool RangesOverlap(uint64_t a_start, uint64_t a_len, uint64_t b_start,
                             uint64_t b_len) noexcept {
  if (a_len == 0ULL || b_len == 0ULL) {
    return false;
  }
  return (a_start < b_start) ? ((b_start - a_start) < a_len) : ((a_start - b_start) < b_len);
}

// Human-readable label for trace logs and diagnostic dumps.
constexpr std::string_view PrivModeName(PrivMode mode) noexcept {
  switch (mode) {
    case PrivMode::USER:
      return "U";
    case PrivMode::SUPERVISOR:
      return "S";
    case PrivMode::MACHINE:
      return "M";
  }

  return "?";
}

}  // namespace prism
