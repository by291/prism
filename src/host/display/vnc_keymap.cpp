// =============================================================================
// host/display/vnc_keymap.cpp — X11 Keysym to Linux evdev Keycode Translation
// =============================================================================

#include "host/display/vnc_keymap.hpp"

namespace prism {

uint16_t KeysymToLinuxKeycode(uint32_t keysym) noexcept {
  // Standard Linux `KEY_*` constants (`include/uapi/linux/input-event-codes.h`).
  switch (keysym) {
    // Digits & shifted US-QWERTY symbols on the number row.
    case '1':
    case '!':
      return 2U;  // KEY_1
    case '2':
    case '@':
      return 3U;  // KEY_2
    case '3':
    case '#':
      return 4U;  // KEY_3
    case '4':
    case '$':
      return 5U;  // KEY_4
    case '5':
    case '%':
      return 6U;  // KEY_5
    case '6':
    case '^':
      return 7U;  // KEY_6
    case '7':
    case '&':
      return 8U;  // KEY_7
    case '8':
    case '*':
      return 9U;  // KEY_8
    case '9':
    case '(':
      return 10U;  // KEY_9
    case '0':
    case ')':
      return 11U;  // KEY_0
    case '-':
    case '_':
      return 12U;  // KEY_MINUS
    case '=':
    case '+':
      return 13U;  // KEY_EQUAL

    // Letters (`a`..`z` and shifted `A`..`Z`).
    case 'q':
    case 'Q':
      return 16U;
    case 'w':
    case 'W':
      return 17U;
    case 'e':
    case 'E':
      return 18U;
    case 'r':
    case 'R':
      return 19U;
    case 't':
    case 'T':
      return 20U;
    case 'y':
    case 'Y':
      return 21U;
    case 'u':
    case 'U':
      return 22U;
    case 'i':
    case 'I':
      return 23U;
    case 'o':
    case 'O':
      return 24U;
    case 'p':
    case 'P':
      return 25U;
    case '[':
    case '{':
      return 26U;  // KEY_LEFTBRACE
    case ']':
    case '}':
      return 27U;  // KEY_RIGHTBRACE

    case 'a':
    case 'A':
      return 30U;
    case 's':
    case 'S':
      return 31U;
    case 'd':
    case 'D':
      return 32U;
    case 'f':
    case 'F':
      return 33U;
    case 'g':
    case 'G':
      return 34U;
    case 'h':
    case 'H':
      return 35U;
    case 'j':
    case 'J':
      return 36U;
    case 'k':
    case 'K':
      return 37U;
    case 'l':
    case 'L':
      return 38U;
    case ';':
    case ':':
      return 39U;  // KEY_SEMICOLON
    case '\'':
    case '"':
      return 40U;  // KEY_APOSTROPHE
    case '`':
    case '~':
      return 41U;  // KEY_GRAVE
    case '\\':
    case '|':
      return 43U;  // KEY_BACKSLASH

    case 'z':
    case 'Z':
      return 44U;
    case 'x':
    case 'X':
      return 45U;
    case 'c':
    case 'C':
      return 46U;
    case 'v':
    case 'V':
      return 47U;
    case 'b':
    case 'B':
      return 48U;
    case 'n':
    case 'N':
      return 49U;
    case 'm':
    case 'M':
      return 50U;
    case ',':
    case '<':
      return 51U;  // KEY_COMMA
    case '.':
    case '>':
      return 52U;  // KEY_DOT
    case '/':
    case '?':
      return 53U;  // KEY_SLASH
    case ' ':
      return 57U;  // KEY_SPACE

    // Special / control keys (`XK_*`).
    case 0xFF08U:   // XK_BackSpace
      return 14U;   // KEY_BACKSPACE
    case 0xFF09U:   // XK_Tab
    case 0xFE20U:   // XK_ISO_Left_Tab (Shift+Tab)
      return 15U;   // KEY_TAB
    case 0xFF0DU:   // XK_Return
      return 28U;   // KEY_ENTER
    case 0xFF13U:   // XK_Pause
      return 119U;  // KEY_PAUSE
    case 0xFF14U:   // XK_Scroll_Lock
      return 70U;   // KEY_SCROLLLOCK
    case 0xFF1BU:   // XK_Escape
      return 1U;    // KEY_ESC
    case 0xFF61U:   // XK_Print
      return 99U;   // KEY_SYSRQ
    case 0xFF7FU:   // XK_Num_Lock
      return 69U;   // KEY_NUMLOCK
    case 0xFF50U:   // XK_Home
      return 102U;  // KEY_HOME
    case 0xFF51U:   // XK_Left
      return 105U;  // KEY_LEFT
    case 0xFF52U:   // XK_Up
      return 103U;  // KEY_UP
    case 0xFF53U:   // XK_Right
      return 106U;  // KEY_RIGHT
    case 0xFF54U:   // XK_Down
      return 108U;  // KEY_DOWN
    case 0xFF55U:   // XK_Page_Up
      return 104U;  // KEY_PAGEUP
    case 0xFF56U:   // XK_Page_Down
      return 109U;  // KEY_PAGEDOWN
    case 0xFF57U:   // XK_End
      return 107U;  // KEY_END
    case 0xFF63U:   // XK_Insert
      return 110U;  // KEY_INSERT
    case 0xFFFFU:   // XK_Delete
      return 111U;  // KEY_DELETE

    // Function keys F1..F12.
    case 0xFFBEU:
      return 59U;  // KEY_F1
    case 0xFFBFU:
      return 60U;  // KEY_F2
    case 0xFFC0U:
      return 61U;  // KEY_F3
    case 0xFFC1U:
      return 62U;  // KEY_F4
    case 0xFFC2U:
      return 63U;  // KEY_F5
    case 0xFFC3U:
      return 64U;  // KEY_F6
    case 0xFFC4U:
      return 65U;  // KEY_F7
    case 0xFFC5U:
      return 66U;  // KEY_F8
    case 0xFFC6U:
      return 67U;  // KEY_F9
    case 0xFFC7U:
      return 68U;  // KEY_F10
    case 0xFFC8U:
      return 87U;  // KEY_F11
    case 0xFFC9U:
      return 88U;  // KEY_F12

    // Modifiers.
    case 0xFFE1U:   // XK_Shift_L
      return 42U;   // KEY_LEFTSHIFT
    case 0xFFE2U:   // XK_Shift_R
      return 54U;   // KEY_RIGHTSHIFT
    case 0xFFE3U:   // XK_Control_L
      return 29U;   // KEY_LEFTCTRL
    case 0xFFE4U:   // XK_Control_R
      return 97U;   // KEY_RIGHTCTRL
    case 0xFFE5U:   // XK_Caps_Lock
      return 58U;   // KEY_CAPSLOCK
    case 0xFFE9U:   // XK_Alt_L
      return 56U;   // KEY_LEFTALT
    case 0xFFEAU:   // XK_Alt_R
    case 0xFE03U:   // XK_ISO_Level3_Shift
      return 100U;  // KEY_RIGHTALT
    case 0xFFE7U:   // XK_Meta_L
    case 0xFFEBU:   // XK_Super_L
      return 125U;  // KEY_LEFTMETA
    case 0xFFE8U:   // XK_Meta_R
    case 0xFFECU:   // XK_Super_R
      return 126U;  // KEY_RIGHTMETA

    // Keypad.
    case 0xFF8DU:  // XK_KP_Enter
      return 96U;  // KEY_KPENTER
    case 0xFFAAU:  // XK_KP_Multiply
      return 55U;  // KEY_KPASTERISK
    case 0xFFABU:  // XK_KP_Add
      return 78U;  // KEY_KPPLUS
    case 0xFFADU:  // XK_KP_Subtract
      return 74U;  // KEY_KPMINUS
    case 0xFFAEU:  // XK_KP_Decimal
      return 83U;  // KEY_KPDOT
    case 0xFFAFU:  // XK_KP_Divide
      return 98U;  // KEY_KPSLASH
    case 0xFFB0U:
      return 82U;  // KEY_KP0
    case 0xFFB1U:
      return 79U;  // KEY_KP1
    case 0xFFB2U:
      return 80U;  // KEY_KP2
    case 0xFFB3U:
      return 81U;  // KEY_KP3
    case 0xFFB4U:
      return 75U;  // KEY_KP4
    case 0xFFB5U:
      return 76U;  // KEY_KP5
    case 0xFFB6U:
      return 77U;  // KEY_KP6
    case 0xFFB7U:
      return 71U;  // KEY_KP7
    case 0xFFB8U:
      return 72U;  // KEY_KP8
    case 0xFFB9U:
      return 73U;  // KEY_KP9

    default:
      return 0U;
  }
}

}  // namespace prism
