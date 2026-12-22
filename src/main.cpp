// =============================================================================
// main.cpp — `prism` Full-System Multi-Architecture Emulator CLI Entrypoint
// =============================================================================

#include <cstdio>

#include <fmt/format.h>

#include "cli.hpp"
#include "machine/machine.hpp"

int main(int argc, char** argv) {
  prism::CliParseResult cli = prism::ParseCliArgs(argc, argv);
  if (cli.action == prism::CliParseResult::Action::EXIT_OK) {
    return 0;
  }
  if (cli.action == prism::CliParseResult::Action::EXIT_ERR) {
    return cli.exit_code;
  }

  auto machine_res = prism::Machine::Create(cli.config);
  if (!machine_res.IsOk()) {
    fmt::print(stderr, "Error: {}\n", machine_res.GetStatus().Message());
    return 1;
  }

  auto rc = machine_res.Value()->Run();
  if (!rc.IsOk()) {
    fmt::print(stderr, "Error: {}\n", rc.GetStatus().Message());
    return 1;
  }
  return rc.Value();
}
