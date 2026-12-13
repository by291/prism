#pragma once

// =============================================================================
// core/sifive_u_map.hpp — Single Source of Truth for SiFive FU540 (`sifive_u`)
// =============================================================================
//
// Centralizes every SiFive HiFive Unleashed (FU540-C000, QEMU `-M sifive_u`)
// physical address, MMIO aperture size, PLIC IRQ line, clock frequency, and
// hart count limit shared between `SifiveUBoard` and `BuildSifiveUFdt`:
//   - Heterogeneous hart count: `2..5` (`1` E51 M-only monitor + `1..4` U54 Sv39).
//   - DRAM:       `0x8000_0000` (configurable MiB)
//   - CLINT:      `0x0200_0000` (64 KiB, `1 MHz` `rtcclk` timebase)
//   - L2 CCache:  `0x0201_0000` (4 KiB, PLIC IRQs `1..3`, 2 MiB 16-way L2)
//   - PLIC:       `0x0C00_0000` (64 MiB, `53` sources, asymmetric E51/U54 contexts)
//   - PRCI:       `0x1000_0000` (4 KiB, `hfclk` 33.333 MHz + `rtcclk` 1 MHz)
//   - UART0/1:    `0x1001_0000` (IRQ `4`), `0x1001_1000` (IRQ `5`)
//   - GPIO:       `0x1006_0000` (4 KiB, 16 pins, IRQs `7..22`; pin 10 reset, pin 11 poweroff)
//   - OTP:        `0x1007_0000` (4 KiB, 1024-word fuse memory)
// =============================================================================

#include <cstdint>

namespace prism::sifive_u_map {

// FU540 heterogeneous hart topology limits (matching QEMU `sifive_u`):
// Hart 0 is always the E51 M-mode monitor core; Harts `1..num_harts-1` are U54
// Sv39 application cores.
inline constexpr uint32_t kMinHarts = 2U;
inline constexpr uint32_t kMaxHarts = 5U;
inline constexpr uint32_t kDefaultHarts = 2U;
inline constexpr uint32_t kMonitorHartId = 0U;
inline constexpr uint32_t kFirstAppHartId = 1U;

// Main DRAM physical base address (`0x8000_0000`).
inline constexpr uint64_t kDramBase = 0x8000'0000ULL;

// FU540 reference clocks advertised in Devicetree (`hfclk` & `rtcclk`).
inline constexpr uint32_t kHfclkHz = 33'333'333U;  // 0x1FCA055 external crystal oscillator.
inline constexpr uint32_t kRtcclkHz = 1'000'000U;  // 1 MHz RTCCLK / CLINT timebase.
inline constexpr uint32_t kTimebaseHz = kRtcclkHz;

// Core Local Interruptor (`0x0200_0000`, 64 KiB).
inline constexpr uint64_t kClintBase = 0x0200'0000ULL;
inline constexpr uint64_t kClintSize = 0x10000ULL;

// SiFive FU540 L2 Composable Cache controller (`0x0201_0000`, 4 KiB, IRQs 1..3).
inline constexpr uint64_t kCCacheBase = 0x0201'0000ULL;
inline constexpr uint64_t kCCacheSize = 0x1000ULL;
inline constexpr uint32_t kCCacheIrqDirError = 1U;
inline constexpr uint32_t kCCacheIrqDataError = 2U;
inline constexpr uint32_t kCCacheIrqDataFail = 3U;

// SiFive FU540 Platform-Level Interrupt Controller (`0x0C00_0000`, 64 MiB, 53 sources).
inline constexpr uint64_t kPlicBase = 0x0C00'0000ULL;
inline constexpr uint64_t kPlicSize = 0x0400'0000ULL;
inline constexpr uint32_t kPlicNumSources = 53U;

// SiFive FU540 Power, Reset, Clock, Interrupt controller (`0x1000_0000`, 4 KiB).
inline constexpr uint64_t kPrciBase = 0x1000'0000ULL;
inline constexpr uint64_t kPrciSize = 0x1000ULL;

// SiFive UART0 (`0x1001_0000`, IRQ 4) and UART1 (`0x1001_1000`, IRQ 5).
inline constexpr uint64_t kUart0Base = 0x1001'0000ULL;
inline constexpr uint64_t kUart0Size = 0x1000ULL;
inline constexpr uint32_t kUart0Irq = 4U;

inline constexpr uint64_t kUart1Base = 0x1001'1000ULL;
inline constexpr uint64_t kUart1Size = 0x1000ULL;
inline constexpr uint32_t kUart1Irq = 5U;

// SiFive 16-pin GPIO controller (`0x1006_0000`, 4 KiB, IRQs 7..22).
// Pin 10 (`GPIO_ACTIVE_LOW`) drives `gpio-restart` (exact QEMU `sifive_u` pin);
// Pin 11 (`GPIO_ACTIVE_LOW`, free pin on FU540) drives `gpio-poweroff` for clean
// OpenSBI SRST shutdown.
inline constexpr uint64_t kGpioBase = 0x1006'0000ULL;
inline constexpr uint64_t kGpioSize = 0x1000ULL;
inline constexpr uint32_t kGpioIrqBase = 7U;
inline constexpr uint32_t kGpioNumPins = 16U;
inline constexpr uint32_t kGpioResetPin = 10U;
inline constexpr uint32_t kGpioPoweroffPin = 11U;

// SiFive FU540 One-Time Programmable (OTP) memory (`0x1007_0000`, 4 KiB).
inline constexpr uint64_t kOtpBase = 0x1007'0000ULL;
inline constexpr uint64_t kOtpSize = 0x1000ULL;
inline constexpr uint32_t kOtpNumFuses = 1024U;

}  // namespace prism::sifive_u_map
