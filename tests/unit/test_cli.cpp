// =============================================================================
// tests/unit/test_cli.cpp — CLI Argument Parsing & Default Resolution Tests
// =============================================================================

#include <gtest/gtest.h>

#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include "cli.hpp"
#include "host/audio/audio_config.hpp"
#include "host/virt/hypervisor.hpp"
#include "machine/platform_config.hpp"

namespace {

// RAII temporary placeholder file satisfying `CLI::ExistingFile` for `--kernel`.
class ScopedTempFile {
 public:
  explicit ScopedTempFile(const std::string& name)
      : path_(std::filesystem::temp_directory_path() / name) {
    std::ofstream out(path_, std::ios::binary);
    out << "stub";
  }

  ~ScopedTempFile() {
    std::error_code ec;
    std::filesystem::remove(path_, ec);
  }

  std::string PathStr() const { return path_.string(); }

 private:
  std::filesystem::path path_;
};

prism::CliParseResult RunParse(std::vector<std::string> args) {
  std::vector<const char*> argv;
  argv.reserve(args.size());
  for (const std::string& arg : args) {
    argv.push_back(arg.c_str());
  }
  return prism::ParseCliArgs(static_cast<int>(argv.size()), argv.data());
}

TEST(CliParseTest, RequiresExplicitArchAndResolvesAliasesAndBoardDefaults) {
  ScopedTempFile kernel("prism_cli_test_kernel_defaults.bin");

  // 0. Omitting `--arch` is rejected cleanly (no legacy single-arch default).
  const auto missing_arch = RunParse({"prism", "--kernel", kernel.PathStr()});
  EXPECT_EQ(missing_arch.action, prism::CliParseResult::Action::EXIT_ERR);
  EXPECT_NE(missing_arch.exit_code, 0);

  // 1. Explicit `--arch riscv64` -> `virt`, `smp=1`, `isa=kDefaultRiscv64Isa`,
  //    `exec_mode=JIT`, optional overrides left as `std::nullopt`.
  const auto rv = RunParse({"prism", "--arch", "riscv64", "--kernel", kernel.PathStr()});
  ASSERT_EQ(rv.action, prism::CliParseResult::Action::RUN);
  EXPECT_EQ(rv.config.platform.arch, prism::GuestArch::RISCV64);
  EXPECT_EQ(rv.config.platform.board_kind, prism::BoardKind::VIRT);
  EXPECT_EQ(rv.config.platform.exec_mode, prism::MachineConfig::ExecMode::JIT);
  EXPECT_EQ(rv.config.platform.num_cpus, 1U);
  EXPECT_EQ(rv.config.platform.isa_str, prism::kDefaultRiscv64Isa);
  EXPECT_FALSE(rv.config.platform.virtio_transport.has_value());
  EXPECT_FALSE(rv.config.platform.virtio_fs_dax_mb.has_value());
  EXPECT_TRUE(rv.config.debug.gdb_wait);
  EXPECT_FALSE(rv.config.debug.print_stats);

  // 2. `--arch amd64` alias maps to `x86_64`, auto-selecting `-M q35` and `smp=1`.
  const auto x86 = RunParse({"prism", "--arch", "amd64", "--kernel", kernel.PathStr()});
  ASSERT_EQ(x86.action, prism::CliParseResult::Action::RUN);
  EXPECT_EQ(x86.config.platform.arch, prism::GuestArch::X86_64);
  EXPECT_EQ(x86.config.platform.board_kind, prism::BoardKind::Q35);
  EXPECT_EQ(x86.config.platform.num_cpus, 1U);

  // 3. `--arch arm64` alias maps to `aarch64`, auto-selecting `-M virt` and `smp=1`.
  const auto arm = RunParse({"prism", "--arch", "arm64", "--kernel", kernel.PathStr()});
  ASSERT_EQ(arm.action, prism::CliParseResult::Action::RUN);
  EXPECT_EQ(arm.config.platform.arch, prism::GuestArch::AARCH64);
  EXPECT_EQ(arm.config.platform.board_kind, prism::BoardKind::VIRT);
  EXPECT_EQ(arm.config.platform.num_cpus, 1U);

  // 4. `-M sifive_u` automatically selects `smp=2` (heterogeneous E51 + U54).
  const auto fu =
      RunParse({"prism", "--arch", "riscv64", "-M", "sifive_u", "--kernel", kernel.PathStr()});
  ASSERT_EQ(fu.action, prism::CliParseResult::Action::RUN);
  EXPECT_EQ(fu.config.platform.board_kind, prism::BoardKind::SIFIVE_U);
  EXPECT_EQ(fu.config.platform.num_cpus, 2U);
}

TEST(CliParseTest, ResolvesExecAutoBasedOnHostHypervisorAndJitOnlyFlags) {
  ScopedTempFile kernel("prism_cli_test_kernel_exec_auto.bin");

  // Non-virtualized target architectures always resolve `--exec auto` to `JIT`.
  const auto rv_auto =
      RunParse({"prism", "--arch", "riscv64", "--exec", "auto", "--kernel", kernel.PathStr()});
  ASSERT_EQ(rv_auto.action, prism::CliParseResult::Action::RUN);
  EXPECT_EQ(rv_auto.config.platform.exec_mode, prism::MachineConfig::ExecMode::JIT);

  const auto x86_auto =
      RunParse({"prism", "--arch", "x86_64", "--exec", "auto", "--kernel", kernel.PathStr()});
  ASSERT_EQ(x86_auto.action, prism::CliParseResult::Action::RUN);
  EXPECT_EQ(x86_auto.config.platform.exec_mode, prism::MachineConfig::ExecMode::JIT);

  // On `aarch64 virt`, `--exec auto` selects the host hypervisor when available.
  const auto arm_auto =
      RunParse({"prism", "--arch", "aarch64", "--exec", "auto", "--kernel", kernel.PathStr()});
  ASSERT_EQ(arm_auto.action, prism::CliParseResult::Action::RUN);
  const auto caps = prism::QueryHostHypervisorCapabilities();
  if (caps.available && caps.in_kernel_gic.supported &&
      caps.backend == prism::HypervisorBackendKind::HVF) {
    EXPECT_EQ(arm_auto.config.platform.exec_mode, prism::MachineConfig::ExecMode::HVF);
  } else if (caps.available && caps.in_kernel_gic.supported &&
             caps.backend == prism::HypervisorBackendKind::KVM) {
    EXPECT_EQ(arm_auto.config.platform.exec_mode, prism::MachineConfig::ExecMode::KVM);
  } else {
    EXPECT_EQ(arm_auto.config.platform.exec_mode, prism::MachineConfig::ExecMode::JIT);
  }

  // JIT-only overrides force `--exec auto` to fall back cleanly to `JIT`.
  const std::vector<std::vector<std::string>> jit_only_cases{
      {"prism", "--arch", "aarch64", "--exec", "auto", "--kernel", kernel.PathStr(), "--dump-ir"},
      {"prism", "--arch", "aarch64", "--exec", "auto", "--kernel", kernel.PathStr(), "--max-insns",
       "1000"},
      {"prism", "--arch", "aarch64", "--exec", "auto", "--kernel", kernel.PathStr(),
       "--inline-stats"},
      {"prism", "--arch", "aarch64", "--exec", "auto", "--kernel", kernel.PathStr(), "--trace",
       "tb"},
      {"prism", "--arch", "aarch64", "--exec", "auto", "--kernel", kernel.PathStr(),
       "--virtio-fs-dax-mb", "64"},
  };
  for (const auto& argv : jit_only_cases) {
    const auto res = RunParse(argv);
    ASSERT_EQ(res.action, prism::CliParseResult::Action::RUN);
    EXPECT_EQ(res.config.platform.exec_mode, prism::MachineConfig::ExecMode::JIT);
  }
}

TEST(CliParseTest, ParsesHostIoDebugFlagsAndRejectsConflictingNetOptions) {
  ScopedTempFile kernel("prism_cli_test_kernel_flags.bin");

  // Explicit overrides, repeatable `--hostfwd` (auto-enabling user net),
  // `--vnc`/`--display`, `--audio`, `--inline-stats`, and `--gdb-nowait`.
  const auto ok = RunParse({
      "prism",
      "--arch",
      "aarch64",
      "--exec",
      "hvf",
      "--kernel",
      kernel.PathStr(),
      "--virtio-transport",
      "mmio",
      "--virtio-fs-dax-mb",
      "0",
      "--console",
      "virtio",
      "--hostfwd",
      "tcp::8080-:80",
      "--vnc",
      "5900,password=prism",
      "--display",
      "1280x720",
      "--audio",
      "null",
      "--inline-stats",
      "--gdb",
      "1234",
      "--gdb-nowait",
  });
  ASSERT_EQ(ok.action, prism::CliParseResult::Action::RUN);
  EXPECT_EQ(ok.config.platform.arch, prism::GuestArch::AARCH64);
  EXPECT_EQ(ok.config.platform.exec_mode, prism::MachineConfig::ExecMode::HVF);
  ASSERT_TRUE(ok.config.platform.virtio_transport.has_value());
  EXPECT_EQ(*ok.config.platform.virtio_transport, prism::VirtioTransportMode::MMIO);
  ASSERT_TRUE(ok.config.platform.virtio_fs_dax_mb.has_value());
  EXPECT_EQ(*ok.config.platform.virtio_fs_dax_mb, 0U);
  EXPECT_EQ(ok.config.platform.console_mode, prism::MachineConfig::ConsoleMode::VIRTIO);
  EXPECT_EQ(ok.config.platform.net_mode, prism::MachineConfig::NetMode::USER);
  ASSERT_EQ(ok.config.platform.hostfwd_rules.size(), 1U);
  EXPECT_EQ(ok.config.platform.hostfwd_rules[0].host_port, 8080U);
  EXPECT_EQ(ok.config.platform.hostfwd_rules[0].guest_port, 80U);
  ASSERT_TRUE(ok.config.platform.vnc.has_value());
  EXPECT_EQ(ok.config.platform.vnc->port, 5900U);
  EXPECT_EQ(ok.config.platform.vnc->width, 1280U);
  EXPECT_EQ(ok.config.platform.vnc->height, 720U);
  EXPECT_EQ(ok.config.platform.audio.kind, prism::AudioBackendKind::NULL_SINK);
  EXPECT_TRUE(ok.config.debug.enable_inline_stats);
  EXPECT_TRUE(ok.config.debug.print_stats);
  EXPECT_EQ(ok.config.debug.gdb_listen, "1234");
  EXPECT_FALSE(ok.config.debug.gdb_wait);

  // `--net none` combined with `--hostfwd` fails cleanly.
  const auto conflict = RunParse({
      "prism",
      "--arch",
      "riscv64",
      "--kernel",
      kernel.PathStr(),
      "--net",
      "none",
      "--hostfwd",
      "tcp::8080-:80",
  });
  EXPECT_EQ(conflict.action, prism::CliParseResult::Action::EXIT_ERR);
  EXPECT_NE(conflict.exit_code, 0);

  // Removed legacy `--net user,hostfwd=...` fails cleanly.
  const auto legacy_net = RunParse({
      "prism",
      "--arch",
      "riscv64",
      "--kernel",
      kernel.PathStr(),
      "--net",
      "user,hostfwd=tcp::8080-:80",
  });
  EXPECT_EQ(legacy_net.action, prism::CliParseResult::Action::EXIT_ERR);
  EXPECT_NE(legacy_net.exit_code, 0);

  // `--version` exits cleanly with code 0.
  const auto ver = RunParse({"prism", "--version"});
  EXPECT_EQ(ver.action, prism::CliParseResult::Action::EXIT_OK);
  EXPECT_EQ(ver.exit_code, 0);
}

}  // namespace
