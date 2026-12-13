#pragma once

// =============================================================================
// host/display/vnc_keymap.hpp — X11 Keysym to Linux evdev Keycode Translation
// =============================================================================
//
// Translates RFB 3.8 `KeyEvent` X11 keysyms (`uint32_t`) into standard Linux
// `input-event-codes.h` `KEY_*` codes delivered via `VirtioInputBackend`.
// =============================================================================

#include <cstdint>

namespace prism {

// Converts an X11 keysym (`0x0020..0xFFFF`) into a Linux evdev `KEY_*` code,
// or returns `0` if unmapped.
uint16_t KeysymToLinuxKeycode(uint32_t keysym) noexcept;

}  // namespace prism
