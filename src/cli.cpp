// =============================================================================
// cli.cpp — Command-Line Parsing & `MachineConfig` Normalization
// =============================================================================
//
// Registers all `prism` CLI11 flags grouped by domain (Boot, Platform, Host
// I/O, Debug & Runtime), uses declarative `CLI::CheckedTransformer` tables for
// enum flags, resolves architecture- and board-specific defaults in one place,
// and parses host-side networking, VirtIO-fs, VNC/display, and audio specs into
// strongly-typed `MachineConfig` fields before `Machine::Create()`.
// =============================================================================

#include "cli.hpp"

#include <cstdint>
#include <cstdio>
#include <map>
#include <string>
#include <utility>
#include <vector>

#include <fmt/format.h>
#include <CLI/CLI.hpp>

#include "core/status.hpp"
#include "host/audio/audio_config.hpp"
#include "host/display/vnc_config.hpp"
#include "host/fs/share_config.hpp"
#include "host/net/net_config.hpp"
#include "host/virt/hypervisor.hpp"
#include "machine/board_factory.hpp"
#include "machine/platform_config.hpp"
#include "prism/version.hpp"

namespace prism {
namespace {

// CLI-only execution mode allowing `--exec auto` resolution without leaking
// unresolved `auto` into `MachineConfig::ExecMode`.
enum class CliExecMode : uint8_t {
  AUTO,
  JIT,
  IR_INTERP,
  HVF,
  KVM,
};

// -----------------------------------------------------------------------------
// Declarative String-to-Enum Mapping Tables (`CLI::CheckedTransformer`)
// -----------------------------------------------------------------------------

const std::map<std::string, GuestArch> kGuestArchMap{
    {"riscv64", GuestArch::RISCV64}, {"aarch64", GuestArch::AARCH64}, {"arm64", GuestArch::AARCH64},
    {"x86_64", GuestArch::X86_64},   {"amd64", GuestArch::X86_64},
};

const std::map<std::string, BoardKind> kBoardKindMap{
    {"virt", BoardKind::VIRT},
    {"sifive_u", BoardKind::SIFIVE_U},
    {"q35", BoardKind::Q35},
};

const std::map<std::string, CliExecMode> kExecModeMap{
    {"auto", CliExecMode::AUTO}, {"jit", CliExecMode::JIT}, {"ir-interp", CliExecMode::IR_INTERP},
    {"hvf", CliExecMode::HVF},   {"kvm", CliExecMode::KVM},
};

const std::map<std::string, VirtioTransportMode> kVirtioTransportMap{
    {"pci", VirtioTransportMode::PCI},
    {"mmio", VirtioTransportMode::MMIO},
};

const std::map<std::string, AiaMode> kAiaModeMap{
    {"none", AiaMode::NONE},
    {"aplic", AiaMode::APLIC},
    {"aplic-imsic", AiaMode::APLIC_IMSIC},
};

const std::map<std::string, MachineConfig::ConsoleMode> kConsoleModeMap{
    {"auto", MachineConfig::ConsoleMode::AUTO},
    {"uart", MachineConfig::ConsoleMode::UART},
    {"virtio", MachineConfig::ConsoleMode::VIRTIO},
};

// Raw CLI-only option values and presence handles resolved after `app.parse()`.
struct RawCliOptions {
  // Presence handles for options whose omitted default depends on `--arch`,
  // `--machine`, or `--exec`, or whose explicit presence changes validation.
  CLI::Option* machine_opt = nullptr;
  CLI::Option* smp_opt = nullptr;
  CLI::Option* isa_opt = nullptr;
  CLI::Option* virtio_transport_opt = nullptr;
  CLI::Option* virtio_fs_dax_opt = nullptr;
  CLI::Option* net_opt = nullptr;

  // Staging variables for optional/composite CLI flags.
  CliExecMode exec_mode = CliExecMode::JIT;
  VirtioTransportMode virtio_transport = VirtioTransportMode::PCI;
  uint32_t virtio_fs_dax_mb = kVirtioFsDefaultDaxMb;
  std::string net_spec = "none";
  std::vector<std::string> hostfwd_specs;
  std::vector<std::string> share_specs;
  std::string vnc_spec;
  std::string display_spec = "1024x768";
  std::string audio_spec = "none";
  bool gdb_nowait = false;
};

// -----------------------------------------------------------------------------
// Grouped CLI11 Option Registration
// -----------------------------------------------------------------------------

template <typename EnumT>
CLI::Option* AddEnumOption(CLI::App& app, const char* flag, EnumT& target, const char* description,
                           const char* group, const std::map<std::string, EnumT>& map,
                           const char* choices_text, const char* default_label = nullptr) {
  CLI::Option* opt = app.add_option(flag, target, description)
                         ->group(group)
                         ->transform(CLI::CheckedTransformer(map))
                         ->option_text(choices_text);
  if (default_label != nullptr) {
    opt->default_str(default_label);
  }
  return opt;
}

void RegisterBootOptions(CLI::App& app, MachineConfig& cfg) {
  constexpr const char* kGroup = "Boot & Images";

  app.add_option("--bios", cfg.boot.bios_path,
                 "Path to firmware (riscv64 only; e.g. OpenSBI fw_dynamic.bin / fw_jump.bin)")
      ->group(kGroup)
      ->check(CLI::ExistingFile);

  app.add_option("--kernel", cfg.boot.kernel_path,
                 "Path to guest ELF64 binary, Linux Image (rv64/arm64), or bzImage (x86_64)")
      ->group(kGroup)
      ->required()
      ->check(CLI::ExistingFile);

  app.add_option("--initrd", cfg.boot.initrd_path,
                 "Path to Linux initramfs archive (cpio / cpio.gz)")
      ->group(kGroup)
      ->check(CLI::ExistingFile);

  app.add_option(
         "--cmdline", cfg.boot.cmdline,
         "Kernel command line for DTB /chosen/bootargs (rv64/arm64) or Linux boot_params (x86_64)")
      ->group(kGroup);

  app.add_option("--dtb-dump", cfg.boot.dtb_dump_path,
                 "Optional output path to dump generated DTB binary (riscv64/aarch64)")
      ->group(kGroup);

  app.add_option("--drive", cfg.boot.disk_path, "Path to VirtIO-blk / SD raw disk image")
      ->group(kGroup)
      ->check(CLI::ExistingFile);
}

void RegisterPlatformOptions(CLI::App& app, MachineConfig& cfg, RawCliOptions& raw) {
  constexpr const char* kGroup = "Platform & Execution";

  AddEnumOption(app, "--arch", cfg.platform.arch,
                "Guest ISA architecture (required; aliases: arm64, amd64)", kGroup, kGuestArchMap,
                "{riscv64|aarch64|x86_64}")
      ->required();

  raw.machine_opt =
      AddEnumOption(app, "-M,--machine", cfg.platform.board_kind,
                    "Target hardware board: virt (riscv64/aarch64 default), sifive_u (FU540), "
                    "or q35 (x86_64 default)",
                    kGroup, kBoardKindMap, "{virt|sifive_u|q35}");

  app.add_option("--ram-mb", cfg.platform.ram_mb, "Guest DRAM size in MiB (default: 128)")
      ->group(kGroup)
      ->default_val(128U)
      ->check(CLI::PositiveNumber);

  raw.smp_opt =
      app.add_option("--smp", cfg.platform.num_cpus,
                     "Number of guest CPUs (virt/q35: 1..8 default 1; sifive_u: 2..5 default 2)")
          ->group(kGroup)
          ->default_val(1U)
          ->check(CLI::Range(1U, kMaxCpus));

  raw.isa_opt = app.add_option("--isa", cfg.platform.isa_str,
                               "Guest ISA / CPU profile string (default: arch-specific)")
                    ->group(kGroup);

  AddEnumOption(app, "--exec", raw.exec_mode,
                "Execution mode: jit (default), auto (prefer host HVF/KVM when available), "
                "ir-interp, hvf, or kvm",
                kGroup, kExecModeMap, "{jit|auto|ir-interp|hvf|kvm} [jit]", "jit");

  raw.virtio_transport_opt =
      AddEnumOption(app, "--virtio-transport", raw.virtio_transport,
                    "VirtIO transport bus: pci (default; required on q35) or mmio (virt)", kGroup,
                    kVirtioTransportMap, "{pci|mmio} [pci]", "pci");

  AddEnumOption(app, "--aia", cfg.platform.aia_mode,
                "RISC-V AIA interrupt mode: none (PLIC, default), aplic, or aplic-imsic", kGroup,
                kAiaModeMap, "{none|aplic|aplic-imsic} [none]", "none");

  app.add_flag("--no-reboot", cfg.platform.no_reboot,
               "Exit cleanly on guest reboot (SiFive Test / PSCI / Q35 0x0CF9) instead of warm "
               "rebooting")
      ->group(kGroup);
}

void RegisterHostIoOptions(CLI::App& app, MachineConfig& cfg, RawCliOptions& raw) {
  constexpr const char* kGroup = "Host I/O & VirtIO";

  AddEnumOption(app, "--console", cfg.platform.console_mode,
                "Console input routing: auto (UART -> VirtIO-console), uart, or virtio", kGroup,
                kConsoleModeMap, "{auto|uart|virtio} [auto]", "auto");

  raw.net_opt =
      app.add_option("--net", raw.net_spec,
                     "Networking mode: none (default) or user (pass port forwards via repeatable "
                     "--hostfwd)")
          ->group(kGroup)
          ->default_val("none");

  app.add_option("--hostfwd", raw.hostfwd_specs,
                 "Host-to-guest TCP port forward (repeatable): "
                 "tcp:[bind_addr]:<host_port>-[guest_ip]:<guest_port>")
      ->group(kGroup);

  app.add_option("--share", raw.share_specs,
                 "Host directory to share via VirtIO-fs (repeatable, max 16 PCI / 4 MMIO): "
                 "<host_dir>[:<tag>][:ro|:rw]")
      ->group(kGroup);

  app.add_option("--virtio-fs-queues", cfg.platform.virtio_fs_queues,
                 "Request virtqueues per VirtIO-fs share (0 = auto match --smp up to 4, max 16)")
      ->group(kGroup)
      ->default_val(0U);

  raw.virtio_fs_dax_opt =
      app.add_option("--virtio-fs-dax-mb", raw.virtio_fs_dax_mb,
                     "VirtIO-fs PCI DAX cache window size in MiB per share (0 = disable, power of "
                     "two 2..1024)")
          ->group(kGroup)
          ->default_val(kVirtioFsDefaultDaxMb);

  app.add_option("--vnc", raw.vnc_spec,
                 "Enable VNC (RFB 3.8) display server with VirtIO-GPU & VirtIO-Input on "
                 "<port|host:port>[,password=<pwd>] (0 = ephemeral port)")
      ->group(kGroup);

  app.add_option("--display", raw.display_spec,
                 "Initial VirtIO-GPU framebuffer resolution <W>x<H> (default: 1024x768)")
      ->group(kGroup)
      ->default_val("1024x768");

  app.add_option("--audio", raw.audio_spec,
                 "Enable VirtIO-snd audio backend: none (default), auto, coreaudio, null, or "
                 "wav:<path>")
      ->group(kGroup)
      ->default_val("none");
}

void RegisterDebugAndRuntimeOptions(CLI::App& app, MachineConfig& cfg, RawCliOptions& raw) {
  constexpr const char* kGroup = "Debug & Runtime";

  app.add_flag("--htif", cfg.runtime.enable_htif,
               "Enable HTIF tohost exit handling for riscv-tests (riscv64 only)")
      ->group(kGroup);

  app.add_flag("--dump-ir", cfg.debug.dump_ir, "Dump translated flat IR blocks to stderr")
      ->group(kGroup);

  app.add_flag("--dump-asm", cfg.debug.dump_asm,
               "Dump compiled host machine code (ARM64/x86_64) to stderr")
      ->group(kGroup);

  app.add_option("--trace", cfg.debug.trace_channels,
                 "Comma-separated trace channels (tb,trap,irq,all)")
      ->group(kGroup);

  app.add_flag("--stats", cfg.debug.print_stats, "Print execution statistics summary to stderr")
      ->group(kGroup);

  app.add_flag("--inline-stats", cfg.debug.enable_inline_stats,
               "Emit inline JIT SoftTLB/JumpCache hit counters (implies --stats)")
      ->group(kGroup);

  app.add_option("--max-insns", cfg.runtime.max_insns,
                 "Maximum guest instructions to execute before halting (0 = unlimited)")
      ->group(kGroup)
      ->default_val(0ULL);

  app.add_option("--gdb", cfg.debug.gdb_listen,
                 "Enable GDB remote stub on <port> or <host>:<port> (pauses at entry by default)")
      ->group(kGroup);

  app.add_flag("--gdb-nowait", raw.gdb_nowait,
               "Start running immediately when --gdb is enabled instead of pausing at entry")
      ->group(kGroup);
}

// -----------------------------------------------------------------------------
// Post-Parse Default Resolution & Composite Host-Backend Option Parsing
// -----------------------------------------------------------------------------

// Resolves `--exec auto` to the host's native hardware accelerator (HVF/KVM)
// when the selected board supports it and no JIT-only flags were requested;
// otherwise falls back cleanly to `ExecMode::JIT`.
MachineConfig::ExecMode ResolveAutoExecMode(const MachineConfig& cfg) {
  // Any JIT-only inspection, budget, or DAX override requires the software JIT.
  if (cfg.debug.dump_ir || cfg.debug.dump_asm || cfg.debug.enable_inline_stats ||
      !cfg.debug.trace_channels.empty() || cfg.runtime.max_insns > 0ULL ||
      cfg.runtime.enable_htif ||
      (cfg.platform.virtio_fs_dax_mb.has_value() && *cfg.platform.virtio_fs_dax_mb > 0U)) {
    return MachineConfig::ExecMode::JIT;
  }

  const BoardDescriptor* desc = FindBoardDescriptor(cfg.platform.arch, cfg.platform.board_kind);
  if (desc == nullptr) {
    return MachineConfig::ExecMode::JIT;
  }

  const HypervisorCapabilities caps = QueryHostHypervisorCapabilities();
  if (!caps.available || !caps.in_kernel_gic.supported) {
    return MachineConfig::ExecMode::JIT;
  }

  if (caps.backend == HypervisorBackendKind::HVF &&
      desc->SupportsExecMode(MachineConfig::ExecMode::HVF)) {
    return MachineConfig::ExecMode::HVF;
  }
  if (caps.backend == HypervisorBackendKind::KVM &&
      desc->SupportsExecMode(MachineConfig::ExecMode::KVM)) {
    return MachineConfig::ExecMode::KVM;
  }

  return MachineConfig::ExecMode::JIT;
}

void ResolveDefaults(const RawCliOptions& raw, MachineConfig& cfg) {
  // Apply per-architecture defaults whenever `-M,--machine` or `--isa` is omitted.
  if (raw.machine_opt->count() == 0U) {
    cfg.platform.board_kind = DefaultBoardKindForArch(cfg.platform.arch);
  }
  if (raw.isa_opt->count() == 0U) {
    cfg.platform.isa_str = std::string(DefaultIsaForArch(cfg.platform.arch));
  }

  // Apply the selected board's default CPU count (`1` on `virt`/`q35`, `2` on
  // heterogeneous `sifive_u`) whenever `--smp` was not passed explicitly.
  if (raw.smp_opt->count() == 0U) {
    cfg.platform.num_cpus = DefaultCpuCountForBoard(cfg.platform.arch, cfg.platform.board_kind);
  }

  // Preserve `std::nullopt` for omitted optional overrides so `ValidateBoardConfig`
  // can distinguish explicit user requests from board/exec defaults.
  if (raw.virtio_transport_opt->count() > 0U) {
    cfg.platform.virtio_transport = raw.virtio_transport;
  }
  if (raw.virtio_fs_dax_opt->count() > 0U) {
    cfg.platform.virtio_fs_dax_mb = raw.virtio_fs_dax_mb;
  }

  cfg.debug.gdb_wait = !raw.gdb_nowait;
  if (cfg.debug.enable_inline_stats) {
    cfg.debug.print_stats = true;
  }

  // Resolve CLI execution mode after board/optional flags are populated so
  // `--exec auto` can inspect board support and JIT-only overrides accurately.
  switch (raw.exec_mode) {
    case CliExecMode::AUTO:
      cfg.platform.exec_mode = ResolveAutoExecMode(cfg);
      break;
    case CliExecMode::JIT:
      cfg.platform.exec_mode = MachineConfig::ExecMode::JIT;
      break;
    case CliExecMode::IR_INTERP:
      cfg.platform.exec_mode = MachineConfig::ExecMode::IR_INTERP;
      break;
    case CliExecMode::HVF:
      cfg.platform.exec_mode = MachineConfig::ExecMode::HVF;
      break;
    case CliExecMode::KVM:
      cfg.platform.exec_mode = MachineConfig::ExecMode::KVM;
      break;
  }
}

Status BuildNetworkConfig(const RawCliOptions& raw, MachineConfig& cfg) {
  bool enable_user_net = false;
  if (const Status st = ParseNetOption(raw.net_spec, enable_user_net); !st.IsOk()) {
    return st;
  }

  for (const std::string& spec : raw.hostfwd_specs) {
    auto rule_res = ParseHostFwdRule(spec);
    if (!rule_res.IsOk()) {
      return rule_res.GetStatus();
    }
    cfg.platform.hostfwd_rules.push_back(std::move(rule_res).Value());
  }

  if (!raw.hostfwd_specs.empty()) {
    if (raw.net_opt->count() > 0U && !enable_user_net) {
      return Status::Error(ErrorCode::INVALID_ARGUMENT,
                           "--hostfwd cannot be combined with --net none");
    }
    enable_user_net = true;
  }

  cfg.platform.net_mode =
      enable_user_net ? MachineConfig::NetMode::USER : MachineConfig::NetMode::NONE;
  return Status::Ok();
}

Status BuildHostIoConfigs(const RawCliOptions& raw, MachineConfig& cfg) {
  // 1. Parse and validate `--share` VirtIO-fs specifications.
  for (const std::string& spec : raw.share_specs) {
    auto share_res = ParseShareOption(spec);
    if (!share_res.IsOk()) {
      return share_res.GetStatus();
    }
    cfg.platform.shares.push_back(std::move(share_res).Value());
  }

  if (!cfg.platform.shares.empty()) {
    const size_t max_shares = (cfg.platform.EffectiveVirtioTransport() == VirtioTransportMode::PCI)
                                  ? kMaxVirtioFsSharesPci
                                  : kMaxVirtioFsShares;
    if (const Status st = ValidateShareConfigs(cfg.platform.shares, max_shares); !st.IsOk()) {
      return st;
    }
  }

  // 2. Parse `--display` and optional `--vnc` server configuration.
  uint32_t display_width = VncConfig::kDefaultWidth;
  uint32_t display_height = VncConfig::kDefaultHeight;
  if (const Status st = ParseDisplayResolution(raw.display_spec, display_width, display_height);
      !st.IsOk()) {
    return st;
  }

  if (!raw.vnc_spec.empty()) {
    auto vnc_res = ParseVncOption(raw.vnc_spec);
    if (!vnc_res.IsOk()) {
      return vnc_res.GetStatus();
    }
    vnc_res.Value().width = display_width;
    vnc_res.Value().height = display_height;
    cfg.platform.vnc = std::move(vnc_res).Value();
  }

  // 3. Parse `--audio` VirtIO-snd backend configuration.
  auto audio_res = ParseAudioOption(raw.audio_spec);
  if (!audio_res.IsOk()) {
    return audio_res.GetStatus();
  }
  cfg.platform.audio = std::move(audio_res).Value();

  return Status::Ok();
}

}  // namespace

CliParseResult ParseCliArgs(int argc, const char* const* argv) {
  CLI::App app{"prism — Full-system multi-architecture QEMU-inspired JIT emulator", "prism"};
  app.set_version_flag("-V,--version", fmt::format("prism {}", kVersionString));

  CliParseResult result{};
  RawCliOptions raw{};

  RegisterBootOptions(app, result.config);
  RegisterPlatformOptions(app, result.config, raw);
  RegisterHostIoOptions(app, result.config, raw);
  RegisterDebugAndRuntimeOptions(app, result.config, raw);

  try {
    app.parse(argc, argv);
  } catch (const CLI::ParseError& err) {
    result.exit_code = app.exit(err);
    result.action = (result.exit_code == 0) ? CliParseResult::Action::EXIT_OK
                                            : CliParseResult::Action::EXIT_ERR;
    return result;
  }

  ResolveDefaults(raw, result.config);

  if (const Status st = BuildNetworkConfig(raw, result.config); !st.IsOk()) {
    fmt::print(stderr, "Error: {}\n", st.Message());
    result.action = CliParseResult::Action::EXIT_ERR;
    result.exit_code = 1;
    return result;
  }

  if (const Status st = BuildHostIoConfigs(raw, result.config); !st.IsOk()) {
    fmt::print(stderr, "Error: {}\n", st.Message());
    result.action = CliParseResult::Action::EXIT_ERR;
    result.exit_code = 1;
    return result;
  }

  result.action = CliParseResult::Action::RUN;
  return result;
}

}  // namespace prism
