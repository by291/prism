// =============================================================================
// main.cpp — `prism` Full-System Multi-Architecture Emulator CLI Entrypoint
// =============================================================================

#include <cstdint>
#include <cstdio>
#include <string>
#include <utility>
#include <vector>

#include <fmt/format.h>
#include <CLI/CLI.hpp>

#include "host/audio/audio_config.hpp"
#include "host/display/vnc_config.hpp"
#include "host/fs/share_config.hpp"
#include "host/net/net_config.hpp"
#include "machine/machine.hpp"
#include "machine/platform_config.hpp"
#include "prism/version.hpp"

int main(int argc, char** argv) {
  CLI::App app{"prism — Full-system multi-architecture QEMU-inspired JIT emulator", "prism"};
  app.set_version_flag("-V,--version", fmt::format("prism {}", prism::kVersionString));

  prism::MachineConfig cfg;
  std::string arch_name = "riscv64";
  std::string machine_name;
  std::string exec_mode = "jit";
  std::string virtio_transport = "pci";
  std::string aia_mode = "none";
  std::string console_mode = "auto";
  std::string net_spec = "none";
  std::string vnc_spec;
  std::string display_spec = "1024x768";
  std::string audio_spec = "none";
  uint32_t virtio_fs_dax_mb = prism::kVirtioFsDefaultDaxMb;
  std::vector<std::string> hostfwd_specs;
  std::vector<std::string> share_specs;

  app.add_option("--arch", arch_name,
                 "Guest ISA architecture: riscv64 (default), aarch64, or x86_64")
      ->default_val("riscv64")
      ->check(CLI::IsMember({"riscv64", "aarch64", "x86_64"}));
  auto* machine_opt =
      app.add_option("-M,--machine", machine_name,
                     "Target hardware board: virt (riscv64/aarch64 default), sifive_u (FU540), "
                     "or q35 (x86_64 default)");
  machine_opt->check(CLI::IsMember({"virt", "sifive_u", "q35"}));
  app.add_option("--bios", cfg.boot.bios_path,
                 "Path to firmware (riscv64 only; e.g. OpenSBI fw_dynamic.bin / fw_jump.bin)")
      ->check(CLI::ExistingFile);
  app.add_option("--kernel", cfg.boot.kernel_path,
                 "Path to guest ELF64 binary, Linux Image (rv64/arm64), or bzImage (x86_64)")
      ->required()
      ->check(CLI::ExistingFile);
  app.add_option("--initrd", cfg.boot.initrd_path,
                 "Path to Linux initramfs archive (cpio / cpio.gz)")
      ->check(CLI::ExistingFile);
  app.add_option(
      "--cmdline", cfg.boot.cmdline,
      "Kernel command line for DTB /chosen/bootargs (rv64/arm64) or Linux boot_params (x86_64)");
  app.add_option("--dtb-dump", cfg.boot.dtb_dump_path,
                 "Optional output path to dump generated DTB binary (riscv64/aarch64)");
  app.add_option("--drive", cfg.boot.disk_path, "Path to VirtIO-blk / SD raw disk image")
      ->check(CLI::ExistingFile);
  app.add_option("--ram-mb", cfg.platform.ram_mb, "Guest DRAM size in MiB (default: 128)")
      ->default_val(128)
      ->check(CLI::PositiveNumber);
  auto* smp_opt =
      app.add_option("--smp", cfg.platform.num_cpus,
                     "Number of guest CPUs (virt/q35: 1..8 default 1; sifive_u: 2..5 default 2)");
  smp_opt->default_val(1U)->check(CLI::Range(1U, prism::Machine::kMaxCpus));
  auto* isa_opt = app.add_option("--isa", cfg.platform.isa_str,
                                 "Guest ISA / CPU profile string (default: arch-specific)");
  app.add_option("--exec", exec_mode,
                 "Execution mode: jit (default), ir-interp (all arches), hvf or kvm (aarch64 virt)")
      ->default_val("jit")
      ->check(CLI::IsMember({"jit", "ir-interp", "hvf", "kvm"}));
  auto* virtio_transport_opt =
      app.add_option("--virtio-transport", virtio_transport,
                     "VirtIO transport bus: pci (default; required on q35) or mmio (virt)");
  virtio_transport_opt->default_val("pci")->check(CLI::IsMember({"pci", "mmio"}));
  app.add_option("--aia", aia_mode,
                 "RISC-V AIA interrupt mode: none (PLIC, default), aplic, or aplic-imsic")
      ->default_val("none")
      ->check(CLI::IsMember({"none", "aplic", "aplic-imsic"}));
  auto* console_opt =
      app.add_option("--console", console_mode,
                     "Console input routing: auto (UART -> VirtIO-console), uart, or virtio");
  console_opt->default_val("auto")->check(CLI::IsMember({"auto", "uart", "virtio"}));
  auto* net_opt = app.add_option(
      "--net", net_spec,
      "Networking mode: none (default) or user (pass port forwards via repeatable --hostfwd)");
  net_opt->default_val("none");
  app.add_option("--hostfwd", hostfwd_specs,
                 "Host-to-guest TCP port forward (repeatable): "
                 "tcp:[bind_addr]:<host_port>-[guest_ip]:<guest_port>");
  app.add_option("--share", share_specs,
                 "Host directory to share via VirtIO-fs (repeatable, max 16 PCI / 4 MMIO): "
                 "<host_dir>[:<tag>][:ro|:rw]");
  app.add_option("--virtio-fs-queues", cfg.platform.virtio_fs_queues,
                 "Request virtqueues per VirtIO-fs share (0 = auto match --smp up to 4, max 16)")
      ->default_val(0);
  auto* virtio_fs_dax_opt = app.add_option(
      "--virtio-fs-dax-mb", virtio_fs_dax_mb,
      "VirtIO-fs PCI DAX cache window size in MiB per share (0 = disable, power of two 2..1024)");
  virtio_fs_dax_opt->default_val(prism::kVirtioFsDefaultDaxMb);
  app.add_option("--vnc", vnc_spec,
                 "Enable VNC (RFB 3.8) display server with VirtIO-GPU & VirtIO-Input on "
                 "<port|host:port>[,password=<pwd>] (0 = ephemeral port)");
  app.add_option("--display", display_spec,
                 "Initial VirtIO-GPU framebuffer resolution <W>x<H> (default: 1024x768)")
      ->default_val("1024x768");
  app.add_option("--audio", audio_spec,
                 "Enable VirtIO-snd audio backend: none (default), auto, coreaudio, null, or "
                 "wav:<path>")
      ->default_val("none");
  app.add_flag("--no-reboot", cfg.platform.no_reboot,
               "Exit cleanly on guest reboot (SiFive Test / PSCI / Q35 0x0CF9) instead of warm "
               "rebooting");
  app.add_flag("--htif", cfg.runtime.enable_htif,
               "Enable HTIF tohost exit handling for riscv-tests (riscv64 only)");
  app.add_flag("--dump-ir", cfg.debug.dump_ir, "Dump translated flat IR blocks to stderr");
  app.add_flag("--dump-asm", cfg.debug.dump_asm,
               "Dump compiled host machine code (ARM64/x86_64) to stderr");
  app.add_option("--trace", cfg.debug.trace_channels,
                 "Comma-separated trace channels (tb,trap,irq,all)");
  app.add_flag("--stats", cfg.debug.print_stats, "Print execution statistics summary to stderr");
  app.add_flag("--inline-stats", cfg.debug.enable_inline_stats,
               "Emit inline JIT SoftTLB/JumpCache hit counters (implies --stats)");
  app.add_option("--max-insns", cfg.runtime.max_insns,
                 "Maximum guest instructions to execute before halting (0 = unlimited)")
      ->default_val(0);

  bool gdb_nowait = false;
  app.add_option("--gdb", cfg.debug.gdb_listen,
                 "Enable GDB remote stub on <port> or <host>:<port> (pauses at entry by default)");
  app.add_flag("--gdb-nowait", gdb_nowait,
               "Start running immediately when --gdb is enabled instead of pausing at entry");

  CLI11_PARSE(app, argc, argv);

  cfg.debug.gdb_wait = !gdb_nowait;

  if (cfg.debug.enable_inline_stats) {
    cfg.debug.print_stats = true;
  }

  const auto parsed_arch = prism::ParseGuestArch(arch_name);
  if (!parsed_arch.has_value()) {
    fmt::print(stderr, "Error: unknown --arch '{}'\n", arch_name);
    return 1;
  }
  cfg.platform.arch = *parsed_arch;

  // Apply per-architecture defaults for `-M,--machine` and `--isa` whenever omitted.
  if (machine_opt->count() == 0U) {
    cfg.platform.board_kind = prism::DefaultBoardKindForArch(cfg.platform.arch);
  } else {
    const auto parsed_board = prism::ParseBoardKind(machine_name);
    if (!parsed_board.has_value()) {
      fmt::print(stderr, "Error: unknown --machine '{}'\n", machine_name);
      return 1;
    }
    cfg.platform.board_kind = *parsed_board;
  }

  if (isa_opt->count() == 0U) {
    cfg.platform.isa_str = std::string(prism::DefaultIsaForArch(cfg.platform.arch));
  }

  // Apply the selected board's default SMP CPU count (`1` on `virt`/`q35`, `2`
  // on heterogeneous `sifive_u`) whenever `--smp` was not passed explicitly.
  if (smp_opt->count() == 0U) {
    cfg.platform.num_cpus =
        prism::DefaultCpuCountForBoard(cfg.platform.arch, cfg.platform.board_kind);
  }

  if (virtio_transport_opt->count() > 0U) {
    cfg.platform.virtio_transport = (virtio_transport == "mmio") ? prism::VirtioTransportMode::MMIO
                                                                 : prism::VirtioTransportMode::PCI;
  }
  if (virtio_fs_dax_opt->count() > 0U) {
    cfg.platform.virtio_fs_dax_mb = virtio_fs_dax_mb;
  }

  if (exec_mode == "ir-interp") {
    cfg.platform.exec_mode = prism::MachineConfig::ExecMode::IR_INTERP;
  } else if (exec_mode == "hvf" || exec_mode == "kvm") {
    cfg.platform.exec_mode = (exec_mode == "kvm") ? prism::MachineConfig::ExecMode::KVM
                                                  : prism::MachineConfig::ExecMode::HVF;
  } else {
    cfg.platform.exec_mode = prism::MachineConfig::ExecMode::JIT;
  }
  if (aia_mode == "aplic") {
    cfg.platform.aia_mode = prism::AiaMode::APLIC;
  } else if (aia_mode == "aplic-imsic") {
    cfg.platform.aia_mode = prism::AiaMode::APLIC_IMSIC;
  } else {
    cfg.platform.aia_mode = prism::AiaMode::NONE;
  }
  if (console_mode == "uart") {
    cfg.platform.console_mode = prism::MachineConfig::ConsoleMode::UART;
  } else if (console_mode == "virtio") {
    cfg.platform.console_mode = prism::MachineConfig::ConsoleMode::VIRTIO;
  } else {
    cfg.platform.console_mode = prism::MachineConfig::ConsoleMode::AUTO;
  }

  bool enable_user_net = false;
  if (const prism::Status net_st = prism::ParseNetOption(net_spec, enable_user_net);
      !net_st.IsOk()) {
    fmt::print(stderr, "Error: {}\n", net_st.Message());
    return 1;
  }

  for (const std::string& spec : hostfwd_specs) {
    auto rule_res = prism::ParseHostFwdRule(spec);
    if (!rule_res.IsOk()) {
      fmt::print(stderr, "Error: {}\n", rule_res.GetStatus().Message());
      return 1;
    }
    cfg.platform.hostfwd_rules.push_back(std::move(rule_res).Value());
  }

  if (!hostfwd_specs.empty()) {
    if (net_opt->count() > 0 && !enable_user_net) {
      fmt::print(stderr, "Error: --hostfwd cannot be combined with --net none\n");
      return 1;
    }
    enable_user_net = true;
  }
  cfg.platform.net_mode =
      enable_user_net ? prism::MachineConfig::NetMode::USER : prism::MachineConfig::NetMode::NONE;

  for (const std::string& spec : share_specs) {
    auto share_res = prism::ParseShareOption(spec);
    if (!share_res.IsOk()) {
      fmt::print(stderr, "Error: {}\n", share_res.GetStatus().Message());
      return 1;
    }
    cfg.platform.shares.push_back(std::move(share_res).Value());
  }

  if (!cfg.platform.shares.empty()) {
    const size_t max_shares =
        (cfg.platform.EffectiveVirtioTransport() == prism::VirtioTransportMode::PCI)
            ? prism::kMaxVirtioFsSharesPci
            : prism::kMaxVirtioFsShares;
    if (const prism::Status share_st = prism::ValidateShareConfigs(cfg.platform.shares, max_shares);
        !share_st.IsOk()) {
      fmt::print(stderr, "Error: {}\n", share_st.Message());
      return 1;
    }
  }

  uint32_t display_width = prism::VncConfig::kDefaultWidth;
  uint32_t display_height = prism::VncConfig::kDefaultHeight;
  if (const prism::Status disp_st =
          prism::ParseDisplayResolution(display_spec, display_width, display_height);
      !disp_st.IsOk()) {
    fmt::print(stderr, "Error: {}\n", disp_st.Message());
    return 1;
  }

  if (!vnc_spec.empty()) {
    auto vnc_res = prism::ParseVncOption(vnc_spec);
    if (!vnc_res.IsOk()) {
      fmt::print(stderr, "Error: {}\n", vnc_res.GetStatus().Message());
      return 1;
    }
    vnc_res.Value().width = display_width;
    vnc_res.Value().height = display_height;
    cfg.platform.vnc = std::move(vnc_res).Value();
  }

  auto audio_res = prism::ParseAudioOption(audio_spec);
  if (!audio_res.IsOk()) {
    fmt::print(stderr, "Error: {}\n", audio_res.GetStatus().Message());
    return 1;
  }
  cfg.platform.audio = std::move(audio_res).Value();

  auto machine_res = prism::Machine::Create(cfg);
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
