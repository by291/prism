#pragma once

// =============================================================================
// cli.hpp — Command-Line Parsing & `MachineConfig` Normalization
// =============================================================================
//
// Decouples `src/main.cpp` from CLI11 option registration, per-architecture /
// per-board default resolution, and host-backend option parsing (`--net`,
// `--hostfwd`, `--share`, `--vnc`/`--display`, `--audio`). Keeps `<CLI/CLI.hpp>`
// strictly private to `src/cli.cpp` while making CLI-to-`MachineConfig` mapping
// directly unit-testable.
// =============================================================================

#include <cstdint>

#include "machine/machine_config.hpp"

namespace prism {

// Result of parsing command-line arguments into a normalized `MachineConfig`.
struct CliParseResult {
  enum class Action : uint8_t {
    RUN,       // Parsed cleanly into `config`; proceed to `Machine::Create`.
    EXIT_OK,   // Handled `--help` or `--version`; exit cleanly with code 0.
    EXIT_ERR,  // Parse or validation failure (diagnostic already printed to stderr).
  };

  Action action = Action::RUN;
  int exit_code = 0;
  MachineConfig config{};
};

// Parses `argc`/`argv` into a normalized `MachineConfig` with per-arch and
// per-board defaults resolved. Prints user-facing diagnostics to `stderr` on
// failure (or help/version text to `stdout` on `EXIT_OK`).
CliParseResult ParseCliArgs(int argc, const char* const* argv);

}  // namespace prism
