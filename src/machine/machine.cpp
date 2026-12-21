// =============================================================================
// machine/machine.cpp — Arch-Neutral Full-System Multi-CPU Machine Orchestrator
// =============================================================================

#include "machine/machine.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <string>
#include <string_view>
#include <thread>
#include <utility>

#include <fmt/format.h>
#include <spdlog/logger.h>
#include <spdlog/sinks/stdout_color_sinks.h>

#include "core/mmu/address_space.hpp"
#include "debug/gdb_target.hpp"
#include "host/audio/audio_config.hpp"
#include "host/audio/host_audio_backend.hpp"
#include "host/display/vnc_config.hpp"
#include "host/display/vnc_server.hpp"
#include "host/io/io_event_loop.hpp"
#include "host/net/user_net_backend.hpp"
#include "host/virt/hypervisor.hpp"
#include "hw/misc/console_device.hpp"
#include "hw/virtio/virtio_console.hpp"
#include "hw/virtio/virtio_transport.hpp"
#include "jit/backend/shared_tb_store.hpp"
#include "machine/accel/accel_execution_engine.hpp"
#include "machine/arch_cpu.hpp"
#include "machine/board_factory.hpp"
#include "machine/cpu_context.hpp"
#include "machine/execution_engine.hpp"
#include "machine/gdb_session_controller.hpp"
#include "machine/host_console.hpp"
#include "machine/platform_board.hpp"
#include "machine/smp_coordinator.hpp"

namespace prism {
namespace {

constexpr uint64_t kDefaultSliceBudget = 4096ULL;
constexpr uint64_t kHtifSliceBudget = 256ULL;

constexpr bool IsAccelExecMode(MachineConfig::ExecMode mode) noexcept {
  return mode == MachineConfig::ExecMode::HVF || mode == MachineConfig::ExecMode::KVM;
}

// Validates top-level CLI / embedding invariants before allocating any host
// backends, hypervisor handles, or guest memory.
Status ValidateMachineConfig(const MachineConfig& cfg) {
  if (cfg.boot.kernel_path.empty()) {
    return Status::Error(ErrorCode::INVALID_ARGUMENT,
                         "MachineConfig::boot.kernel_path must not be empty");
  }

  if (cfg.platform.num_cpus == 0U || cfg.platform.num_cpus > Machine::kMaxCpus) {
    return Status::Errorf(ErrorCode::INVALID_ARGUMENT,
                          "MachineConfig::platform.num_cpus must be in range 1..{} (got {})",
                          Machine::kMaxCpus, cfg.platform.num_cpus);
  }

  // Validate architecture, board topology, ISA profile, and feature
  // compatibility strictly BEFORE creating host networking/VNC/audio backends.
  if (const Status board_st = ValidateBoardConfig(cfg); !board_st.IsOk()) {
    return board_st;
  }

  if (cfg.platform.arch == GuestArch::RISCV64) {
    if (cfg.boot.bios_path.empty() && !cfg.boot.initrd_path.empty()) {
      return Status::Error(ErrorCode::INVALID_ARGUMENT,
                           "Machine: --initrd requires --bios (OpenSBI firmware)");
    }

    if (cfg.boot.bios_path.empty() && !cfg.boot.dtb_dump_path.empty()) {
      return Status::Error(ErrorCode::INVALID_ARGUMENT,
                           "Machine: --dtb-dump requires --bios (OpenSBI firmware)");
    }
  }

  return Status::Ok();
}

// Creates the host hardware hypervisor VM, validates IPA bounds, provisions the
// in-kernel GIC, and produces the board-facing GIC layout description.
struct HypervisorPlatformBundle {
  std::unique_ptr<HypervisorVm> vm;
  std::shared_ptr<PlatformIrqController> irq_ctrl;
  std::shared_ptr<AccelStartupBarrier> startup_barrier;
  PlatformBoardConfig::InKernelGicLayout gic_layout{};
};

Result<HypervisorPlatformBundle> CreateHypervisorPlatform(const MachineConfig& cfg) {
  const HypervisorBackendKind requested_backend =
      (cfg.platform.exec_mode == MachineConfig::ExecMode::KVM) ? HypervisorBackendKind::KVM
                                                               : HypervisorBackendKind::HVF;
  auto vm_res = CreateHostHypervisorVm(HypervisorVmConfig{
      .backend = requested_backend,
      .arch = cfg.platform.arch,
      .num_cpus = cfg.platform.num_cpus,
      .ipa_bits = 40U,
      .enable_in_kernel_gic = true,
  });
  if (!vm_res.IsOk()) {
    return vm_res.GetStatus();
  }

  HypervisorPlatformBundle bundle{};
  bundle.vm = std::move(vm_res).Value();

  auto irq_cfg_res = BuildHypervisorIrqChipConfig(cfg.platform.arch, cfg.platform.board_kind,
                                                  bundle.vm->Capabilities(), cfg.platform.num_cpus);
  if (!irq_cfg_res.IsOk()) {
    return irq_cfg_res.GetStatus();
  }
  const HypervisorIrqChipConfig& irq_cfg = irq_cfg_res.Value();

  if (const Status ipa_st =
          ValidateHypervisorIpaBounds(cfg.platform.arch, cfg.platform.board_kind,
                                      cfg.platform.ram_mb, bundle.vm->ConfiguredIpaBits());
      !ipa_st.IsOk()) {
    return ipa_st;
  }

  if (const Status gic_st = bundle.vm->CreateIrqChip(irq_cfg); !gic_st.IsOk()) {
    return gic_st;
  }

  bundle.irq_ctrl = CreateHypervisorIrqController(*bundle.vm, irq_cfg);
  bundle.startup_barrier = std::make_shared<AccelStartupBarrier>(cfg.platform.num_cpus);
  bundle.gic_layout = PlatformBoardConfig::InKernelGicLayout{
      .uses_its = (irq_cfg.msi_kind == HypervisorMsiKind::ITS),
      .gicr_base = irq_cfg.gicr_base,
      .gicr_size = irq_cfg.gicr_size,
  };
  return bundle;
}

}  // namespace

Machine::Machine(const MachineConfig& cfg)
    : cfg_(cfg),
      logger_(std::make_shared<spdlog::logger>(
          "prism", std::make_shared<spdlog::sinks::stderr_color_sink_mt>())),
      console_(std::make_unique<HostConsole>(cfg.runtime.enable_stdin)),
      insns_per_tick_(std::max<uint64_t>(1ULL, cfg.runtime.insns_per_tick)) {}

Machine::~Machine() {
  // 1. Shut down the board's async VirtIO worker pool strictly BEFORE `smp_`,
  //    `cpus_`, and `shared_tb_store_` are destroyed so background workers
  //    cannot invoke `on_dma_code_page_write` or `on_irq_wake` on destroyed
  //    members, and clear board timers so no live callback fires during teardown.
  if (board_ != nullptr) {
    board_->ShutdownAsyncIo();
    board_->DetachEventLoop();
  }

  // 2. Detach all active watchers (`gdb_`, `console_`, `user_net_`,
  //    `vnc_server_`, `audio_backend_`) from `io_loop_` before stopping the
  //    host I/O thread so abnormal exits or never-run machines unwind cleanly.
  if (gdb_ != nullptr) {
    gdb_->SyncWatch(false);
  }
  if (console_ != nullptr) {
    console_->DetachFromEventLoop();
  }
  if (user_net_ != nullptr) {
    user_net_->DetachFromEventLoop();
  }
  if (vnc_server_ != nullptr) {
    vnc_server_->DetachFromEventLoop();
  }
  if (audio_backend_ != nullptr) {
    audio_backend_->DetachFromEventLoop();
  }

  // 3. Join the host I/O loop thread before reverse member destruction tears
  //    down `gdb_` -> `smp_` -> `cpus_` -> `shared_tb_store_` -> `board_` ->
  //    `audio_backend_` -> `vnc_server_` -> `user_net_` -> `console_` -> `io_loop_`.
  if (io_loop_ != nullptr) {
    io_loop_->Stop();
  }
}

Result<std::unique_ptr<Machine>> Machine::Create(const MachineConfig& cfg) {
  // 1. Validate CLI / embedding configuration before allocating any hardware.
  if (const Status valid_st = ValidateMachineConfig(cfg); !valid_st.IsOk()) {
    return valid_st;
  }

  std::unique_ptr<Machine> machine(new Machine(cfg));
  machine->logger_->set_pattern("%v");
  if (const Status trace_st = machine->ConfigureTracing(); !trace_st.IsOk()) {
    return trace_st;
  }

  // 2. Initialize optional host I/O backends (networking, VNC, audio).
  if (const Status host_st = machine->InitHostBackends(); !host_st.IsOk()) {
    return host_st;
  }

  // 3. Provision optional hardware hypervisor VM, assemble the board, map DRAM,
  //    and construct the SMP coordinator and host async I/O event loop.
  if (const Status plat_st = machine->InitPlatform(); !plat_st.IsOk()) {
    return plat_st;
  }

  // 4. Construct per-CPU contexts, optional shared SMP code cache, pluggable
  //    execution engines, runtime hooks, and reset all CPUs to boot state.
  if (const Status cpu_st = machine->InitCpuEngines(); !cpu_st.IsOk()) {
    return cpu_st;
  }

  // 5. Optionally bind the all-stop multi-CPU GDB RSP server across all CPUs.
  if (const Status gdb_st = machine->InitGdb(); !gdb_st.IsOk()) {
    return gdb_st;
  }

  return machine;
}

Status Machine::InitHostBackends() {
  // 1. Optionally initialize user-mode networking (`libslirp` NAT + eager `hostfwd` bind).
  if (cfg_.platform.net_mode == MachineConfig::NetMode::USER) {
    UserNetConfig net_cfg{};
    net_cfg.hostfwd_rules = cfg_.platform.hostfwd_rules;
    auto net_res = UserNetBackend::Create(net_cfg);
    if (!net_res.IsOk()) {
      return net_res.GetStatus();
    }
    user_net_ = std::move(net_res).Value();
  }

  // 2. Optionally initialize the RFB 3.8 VNC display server (`--vnc`).
  if (!cfg_.platform.vnc_listen.empty()) {
    auto vnc_cfg_res = ParseVncOption(cfg_.platform.vnc_listen);
    if (!vnc_cfg_res.IsOk()) {
      return vnc_cfg_res.GetStatus();
    }

    VncConfig vnc_cfg = vnc_cfg_res.Value();
    vnc_cfg.width = cfg_.platform.display_width;
    vnc_cfg.height = cfg_.platform.display_height;

    auto vnc_res = VncServer::Create(vnc_cfg);
    if (!vnc_res.IsOk()) {
      return vnc_res.GetStatus();
    }
    vnc_server_ = std::move(vnc_res).Value();
    logger_->info("[vnc] listening on {}:{} ({}x{})", vnc_server_->BoundHost(),
                  vnc_server_->BoundPort(), vnc_cfg.width, vnc_cfg.height);
  }

  // 3. Optionally initialize the host audio backend (`--audio`).
  if (!cfg_.platform.audio_spec.empty()) {
    auto audio_cfg_res = ParseAudioOption(cfg_.platform.audio_spec);
    if (!audio_cfg_res.IsOk()) {
      return audio_cfg_res.GetStatus();
    }
    if (audio_cfg_res.Value().kind != AudioBackendKind::NONE) {
      auto audio_res = HostAudioBackend::Create(audio_cfg_res.Value());
      if (!audio_res.IsOk()) {
        return audio_res.GetStatus();
      }
      audio_backend_ = std::move(audio_res).Value();
      if (audio_cfg_res.Value().kind == AudioBackendKind::WAV) {
        logger_->info("[audio] VirtIO-snd enabled (wav -> {})", audio_cfg_res.Value().wav_path);
      } else {
        logger_->info("[audio] VirtIO-snd enabled (backend={})",
                      AudioBackendKindName(audio_backend_->EffectiveKind()));
      }
    }
  }

  return Status::Ok();
}

Status Machine::InitPlatform() {
  // 1. Provision the host hardware hypervisor VM and in-kernel GIC strictly
  //    BEFORE assembling the board so `ArmVirtBoard` binds its peripherals to
  //    `HypervisorIrqController` and emits the backend-matched GICv3 FDT layout
  //    (GICv2m on HVF; ITS on Linux KVM).
  const bool use_accel = IsAccelExecMode(cfg_.platform.exec_mode);
  PlatformBoardConfig board_cfg{};
  if (use_accel) {
    auto hv_res = CreateHypervisorPlatform(cfg_);
    if (!hv_res.IsOk()) {
      return hv_res.GetStatus();
    }
    HypervisorPlatformBundle hv = std::move(hv_res).Value();
    hv_vm_ = std::move(hv.vm);
    hv_irq_ctrl_ = std::move(hv.irq_ctrl);
    accel_startup_barrier_ = std::move(hv.startup_barrier);
    board_cfg.in_kernel_gic = hv.gic_layout;
  }

  // 2. Assemble the selected `PlatformBoard` (DRAM, MMIO devices, optional
  //    VirtIO backends, and boot images) via `CreateBoard()`.
  board_cfg.arch = cfg_.platform.arch;
  board_cfg.kind = cfg_.platform.board_kind;
  board_cfg.ram_mb = cfg_.platform.ram_mb;
  board_cfg.num_cpus = cfg_.platform.num_cpus;
  board_cfg.isa_str = cfg_.platform.isa_str;
  board_cfg.virtio_transport = cfg_.platform.virtio_transport;
  board_cfg.aia_mode = cfg_.platform.aia_mode;
  board_cfg.bios_path = cfg_.boot.bios_path;
  board_cfg.kernel_path = cfg_.boot.kernel_path;
  board_cfg.initrd_path = cfg_.boot.initrd_path;
  board_cfg.cmdline = cfg_.boot.cmdline;
  board_cfg.dtb_dump_path = cfg_.boot.dtb_dump_path;
  board_cfg.disk_path = cfg_.boot.disk_path;
  board_cfg.enable_virtio_rng = cfg_.platform.enable_virtio_rng;
  board_cfg.enable_virtio_console =
      (cfg_.platform.console_mode != MachineConfig::ConsoleMode::UART);
  board_cfg.net_backend = user_net_.get();
  board_cfg.display_sink = vnc_server_.get();
  board_cfg.audio_sink = audio_backend_.get();
  board_cfg.shares = cfg_.platform.shares;
  board_cfg.virtio_fs_queues = cfg_.platform.virtio_fs_queues;
  board_cfg.virtio_fs_dax_mb = use_accel ? 0U : cfg_.platform.virtio_fs_dax_mb;
  board_cfg.external_irq_ctrl = hv_irq_ctrl_.get();
  board_cfg.uart_tx_callback = cfg_.runtime.uart_tx_callback;
  board_cfg.on_poweroff = [this](int exit_code) {
    if (smp_ != nullptr) {
      smp_->RequestStop(exit_code);
    }
  };
  board_cfg.on_reset = [this]() {
    if (smp_ != nullptr) {
      if (cfg_.platform.no_reboot) {
        smp_->RequestStop(0);
      } else {
        smp_->RequestReboot();
      }
    }
  };
  board_cfg.on_dma_code_page_write = [this](uint64_t paddr) {
    if (smp_ != nullptr) {
      // VirtIO DMA broadcasts with `origin_cpu_id = -1`; the initiating CPU
      // drains its own SMC queue immediately on return from slow store.
      smp_->BroadcastCodePageWrite(paddr, /*origin_cpu_id=*/-1);
    }
  };
  // Wire `on_irq_wake` unconditionally for both `--smp 1` and `--smp N` so
  // async host I/O events (UART RX, VirtIO-net/console/blk/fs, RTC alarms) wake
  // parked WFI CPUs immediately on a single unified path.
  board_cfg.on_irq_wake = [this]() {
    if (smp_ != nullptr) {
      smp_->NotifyWakeAll();
    }
  };

  auto board_res = CreateBoard(board_cfg);
  if (!board_res.IsOk()) {
    return board_res.GetStatus();
  }
  board_ = std::move(board_res).Value();
  board_->BindHostBackends(user_net_.get(), vnc_server_.get());

  // 3. Map every guest DRAM segment zero-copy into the hardware VM
  //    (`AlignedDramBuffer` guarantees host-page / 2 MiB THP alignment).
  if (hv_vm_ != nullptr) {
    const AddressSpace& bus = board_->Bus();
    for (size_t i = 0U; i < bus.DramSegmentCount(); ++i) {
      const AddressSpace::DramSegmentView seg = bus.DramSegmentAt(i);
      if (const Status map_st =
              hv_vm_->MapMemory(seg.host_ptr, seg.base, seg.size, /*writable=*/true,
                                /*executable=*/true);
          !map_st.IsOk()) {
        return map_st;
      }
    }
  }

  // 4. Create the SMP coordinator and portable host async I/O event loop.
  smp_ = std::make_unique<SmpCoordinator>(*board_, cpus_, *console_, logger_);
  if (hv_vm_ != nullptr) {
    smp_->SetKickCpusCallback([this]() {
      if (hv_vm_ != nullptr) {
        hv_vm_->KickAllVcpus();
      }
    });
  }

  auto io_loop_res = IoEventLoop::Create();
  if (!io_loop_res.IsOk()) {
    return io_loop_res.GetStatus();
  }
  io_loop_ = std::move(io_loop_res).Value();
  return Status::Ok();
}

Status Machine::InitCpuEngines() {
  const bool smp_mode = (cfg_.platform.num_cpus > 1U);
  const bool use_accel = IsAccelExecMode(cfg_.platform.exec_mode);
  const PlatformBootInfo& boot = board_->BootInfo();
  const CpuBootParams cpu_boot{
      .entry_pc = boot.entry_pc,
      .dtb_addr = boot.dtb_addr,
      .fw_dynamic_info_addr = boot.fw_dynamic_info_addr,
      .secondary_start_off = boot.secondary_start_off,
      .arch_boot_args = boot.arch_boot_args,
  };

  // 1. Allocate per-CPU contexts and `ArchCpu` plugins.
  cpus_.reserve(cfg_.platform.num_cpus);
  for (uint32_t c = 0U; c < cfg_.platform.num_cpus; ++c) {
    auto code_page_cb = [this, c](uint64_t paddr) {
      smp_->BroadcastCodePageWrite(paddr, static_cast<int32_t>(c));
    };

    auto ctx = std::make_unique<CpuContext>(c);
    ctx->arch = board_->CreateArchCpu(c, ctx->tlb, code_page_cb, smp_mode);
    cpus_.push_back(std::move(ctx));
  }

  // 2. Provision the shared SMP JIT code cache when running multi-CPU JIT.
  if (smp_mode && cfg_.platform.exec_mode == MachineConfig::ExecMode::JIT) {
    const size_t shared_bytes = (cfg_.runtime.shared_code_cache_bytes > 0U)
                                    ? cfg_.runtime.shared_code_cache_bytes
                                    : SharedTbStore::kDefaultCapacityBytes;
    auto shared_res =
        CreateSharedTbStore(shared_bytes, board_->Bus(), cpus_[0]->arch->SlowPathHelpers(),
                            cfg_.debug.enable_inline_stats);
    if (!shared_res.IsOk()) {
      return shared_res.GetStatus();
    }
    shared_tb_store_ = std::move(shared_res).Value();
    smp_->AttachSharedTbStore(shared_tb_store_.get());
  }

  // 3. Configure shared execution options and coordinator callbacks.
  ExecutionOptions exec_opts{};
  exec_opts.dump_ir = cfg_.debug.dump_ir;
  exec_opts.dump_asm = cfg_.debug.dump_asm;
  exec_opts.trace_tb = trace_tb_;
  exec_opts.trace_trap = trace_trap_;
  exec_opts.enable_inline_stats = cfg_.debug.enable_inline_stats;
  exec_opts.code_cache_bytes = 0U;
  exec_opts.logger = logger_;

  ExecutionCallbacks exec_cbs{};
  exec_cbs.should_stop = [this]() { return smp_->ShouldStop(); };
  exec_cbs.safepoint_requested = [this]() { return smp_->SafepointRequested(); };
  exec_cbs.drain_pending_smc = [this](CpuContext& ctx) { smp_->DrainPendingSmc(ctx); };
  exec_cbs.mark_code_page = [this](CpuContext& ctx, Addr paddr) {
    smp_->MarkCpuCodePage(ctx, paddr);
  };
  exec_cbs.clear_all_code_pages = [this](CpuContext& ctx) {
    board_->Bus().ClearAllCodePages(ctx.cpu_id);
  };
  exec_cbs.request_shared_flush = [this](CpuContext&) { smp_->RequestSharedFlush(); };
  exec_cbs.on_poweroff = [this](int exit_code) {
    if (smp_ != nullptr) {
      smp_->RequestStop(exit_code);
    }
  };
  exec_cbs.on_reset = [this]() {
    if (smp_ != nullptr) {
      if (cfg_.platform.no_reboot) {
        smp_->RequestStop(0);
      } else {
        smp_->RequestReboot();
      }
    }
  };

  // 4. Attach per-CPU execution engines, runtime hooks, and reset to boot.
  for (uint32_t c = 0U; c < cfg_.platform.num_cpus; ++c) {
    CpuContext& ctx = *cpus_[c];
    auto code_page_cb = [this, c](uint64_t paddr) {
      smp_->BroadcastCodePageWrite(paddr, static_cast<int32_t>(c));
    };

    ExecutionOptions cpu_exec_opts = exec_opts;
    cpu_exec_opts.isa_profile = board_->CpuIsaProfile(c);
    if (cfg_.platform.exec_mode == MachineConfig::ExecMode::JIT) {
      auto eng_res = CreateJitExecutionEngine(ctx, board_->Bus(), cpu_exec_opts, exec_cbs,
                                              shared_tb_store_.get());
      if (!eng_res.IsOk()) {
        return eng_res.GetStatus();
      }
      ctx.engine = std::move(eng_res).Value();
    } else if (use_accel) {
      ctx.engine =
          CreateAccelExecutionEngine(*hv_vm_, board_->Bus(), accel_startup_barrier_, cpu_exec_opts,
                                     exec_cbs, !cfg_.debug.gdb_listen.empty());
    } else {
      ctx.engine = CreateIrInterpExecutionEngine(cpu_exec_opts);
    }

    CpuRuntimeHooks hooks{};
    hooks.bus = &board_->Bus();
    hooks.mmio_amo_mutex = &mmio_amo_mutex_;
    hooks.stop_requested = smp_->StopRequestedFlag();
    hooks.on_flush_vaddr_cache = [this, c]() {
      CpuContext& target = *cpus_[c];
      target.engine->FlushVaddr(target);
    };
    hooks.on_flush_non_global_vaddr = [this, c]() {
      CpuContext& target = *cpus_[c];
      target.engine->FlushNonGlobalVaddr(target);
    };
    hooks.on_flush_low_half_vaddr = [this, c]() {
      CpuContext& target = *cpus_[c];
      target.engine->FlushLowHalfNonGlobalVaddr(target);
    };
    hooks.on_flush_spec_vaddr = [this, c](bool user_only, bool fp_only) {
      CpuContext& target = *cpus_[c];
      target.engine->FlushSpecVaddr(target, user_only, fp_only);
    };
    hooks.on_flush_vaddr_page = [this, c](uint64_t vaddr, uint8_t inv_page_shift,
                                          bool asid_scoped) {
      CpuContext& target = *cpus_[c];
      target.engine->FlushVaddrPage(target, vaddr, inv_page_shift, asid_scoped);
    };
    hooks.on_priv_change = [this, c](uint8_t priv_bank) {
      CpuContext& target = *cpus_[c];
      target.engine->SyncPriv(target, priv_bank);
    };
    hooks.on_code_page_write = code_page_cb;
    hooks.on_drain_smc = [this, c]() { smp_->DrainPendingSmc(*cpus_[c]); };
    hooks.on_broadcast_tlb_flush = [this, c](uint8_t scope, uint64_t vaddr, bool asid_scoped) {
      smp_->BroadcastTlbFlush(c, scope, vaddr, asid_scoped);
    };
    hooks.on_broadcast_icache_flush = [this, c]() { smp_->BroadcastIcacheFlush(c); };

    ctx.arch->BindRuntimeHooks(ctx, hooks);
    ctx.ResetToBoot(cpu_boot, /*is_warm_reboot=*/false);
  }

  return Status::Ok();
}

Status Machine::InitGdb() {
  if (cfg_.debug.gdb_listen.empty()) {
    return Status::Ok();
  }

  GdbHostHooks gdb_hooks{};
  gdb_hooks.step_one = [this](CpuContext& ctx, int& exit_code, bool& hit_watchpoint) {
    return StepOneInstruction(ctx, exit_code, hit_watchpoint);
  };
  gdb_hooks.sync_irq_and_deliver = [this](CpuContext& ctx) {
    board_->SyncCpuIrqLines(ctx.cpu_id, *ctx.arch);
    return DeliverPendingIrq(ctx);
  };
  gdb_hooks.sigint_received = [this]() { return console_->SigintReceived(); };
  gdb_hooks.flush_all_jit = [this]() {
    // Always invoked while all CPUs are parked at GDB's all-stop safepoint
    // (or before worker threads spawn), so flush `shared_tb_store_` directly
    // without re-entering `RunAtSafepoint`.
    if (shared_tb_store_ != nullptr) {
      shared_tb_store_->FlushAll();
    }
    for (auto& ctx : cpus_) {
      smp_->FlushAllCpuJit(*ctx);
    }
  };

  const uint32_t primary_app_cpu = board_->PrimaryAppCpuId();
  const uint32_t max_hw_bps = (hv_vm_ != nullptr) ? hv_vm_->Capabilities().hw_breakpoints : 0U;
  const uint32_t max_hw_wps = (hv_vm_ != nullptr) ? hv_vm_->Capabilities().hw_watchpoints : 0U;
  auto gdb_res = GdbSessionController::Create(
      logger_, cpus_, *smp_, *io_loop_, cfg_.debug.gdb_listen, cfg_.debug.gdb_wait,
      cfg_.platform.no_reboot, cfg_.runtime.max_insns, std::move(gdb_hooks), primary_app_cpu,
      max_hw_bps, max_hw_wps);
  if (!gdb_res.IsOk()) {
    return gdb_res.GetStatus();
  }
  gdb_ = std::move(gdb_res).Value();
  return Status::Ok();
}

uint16_t Machine::GdbBoundPort() const noexcept {
  return gdb_ ? gdb_->BoundPort() : 0U;
}

std::vector<uint16_t> Machine::BoundHostFwdPorts() const {
  return user_net_ ? user_net_->BoundHostFwdPorts() : std::vector<uint16_t>{};
}

uint16_t Machine::VncBoundPort() const noexcept {
  return vnc_server_ ? vnc_server_->BoundPort() : 0U;
}

ConsoleDevice* Machine::PrimaryConsole() noexcept {
  return board_->PrimaryConsole();
}

const ConsoleDevice* Machine::PrimaryConsole() const noexcept {
  return board_->PrimaryConsole();
}

const CpuState& Machine::Cpu(uint32_t cpu_id) const noexcept {
  return cpus_[cpu_id]->cpu;
}

const CsrBank& Machine::Csrs(uint32_t cpu_id) const noexcept {
  return RiscvCsrsFromArchCpu(*cpus_[cpu_id]->arch);
}

const AddressSpace& Machine::Bus() const noexcept {
  return board_->Bus();
}

AddressSpace& Machine::Bus() noexcept {
  return board_->Bus();
}

Status Machine::ConfigureTracing() {
  const std::string_view spec(cfg_.debug.trace_channels);
  if (spec.empty()) {
    return Status::Ok();
  }

  size_t pos = 0U;
  while (true) {
    const size_t comma = spec.find(',', pos);
    const std::string_view token =
        (comma == std::string_view::npos) ? spec.substr(pos) : spec.substr(pos, comma - pos);

    if (token == "all") {
      trace_tb_ = true;
      trace_trap_ = true;
      trace_irq_ = true;
    } else if (token == "tb") {
      trace_tb_ = true;
    } else if (token == "trap") {
      trace_trap_ = true;
    } else if (token == "irq") {
      trace_irq_ = true;
    } else {
      return Status::Errorf(ErrorCode::INVALID_ARGUMENT,
                            "Machine: invalid --trace channel '{}' (valid channels: tb, trap, "
                            "irq, all)",
                            token);
    }

    if (comma == std::string_view::npos) {
      break;
    }
    pos = comma + 1U;
  }

  return Status::Ok();
}

void Machine::AdvanceTimerFromRetired(CpuContext& ctx, uint64_t max_expected_delta) {
  uint64_t delta = 0;
  if (ctx.cpu.instret >= ctx.last_instret &&
      (ctx.cpu.instret - ctx.last_instret) <= max_expected_delta) {
    delta = ctx.cpu.instret - ctx.last_instret;
  } else {
    // Guest wrote its retired-instruction counter explicitly during the
    // previous slice; count the instruction itself without jumping or underflowing.
    delta = 1ULL;
  }

  ctx.last_instret = ctx.cpu.instret;
  smp_->AddRetiredInsns(ctx, delta);

  // Scale ticks by `num_cpus` so aggregate timer progression stays steady
  // across SMP core counts while still advancing whenever any single CPU runs.
  const uint64_t effective_insns_per_tick = insns_per_tick_ * static_cast<uint64_t>(cpus_.size());
  const uint64_t total = ctx.tick_remainder + delta;
  const uint64_t ticks = total / effective_insns_per_tick;
  ctx.tick_remainder = total % effective_insns_per_tick;
  if (ticks > 0ULL) {
    board_->AdvanceTimerTicks(ticks);
  }
}

bool Machine::DeliverPendingIrq(CpuContext& ctx) {
  return ctx.arch->DeliverPendingIrq(ctx, trace_irq_, logger_.get());
}

bool Machine::StepOneInstruction(CpuContext& ctx, int& exit_code, bool& hit_watchpoint) {
  const auto* bps = gdb_ ? gdb_->ActiveBreakpoints() : nullptr;
  hit_watchpoint = ctx.engine->StepOne(ctx, bps);
  return SyncAfterSlice(ctx, 1ULL, exit_code);
}

bool Machine::SyncAfterSlice(CpuContext& ctx, uint64_t max_expected_delta, int& exit_code) {
  ctx.stats.tlb_hits = ctx.cpu.tlb_hits;
  ctx.stats.indirect_cache_hits = ctx.cpu.indirect_cache_hits;
  AdvanceTimerFromRetired(ctx, max_expected_delta);

  if (smp_->StopRequested()) {
    exit_code = smp_->FinalExitCode();
    return true;
  }

  const auto& tohost_addr = board_->BootInfo().tohost_addr;
  if (cfg_.runtime.enable_htif && tohost_addr.has_value()) {
    if (uint8_t* ptr = board_->Bus().DramHostPtr(*tohost_addr, sizeof(uint64_t))) {
      uint64_t tohost = 0;
      if ((reinterpret_cast<uintptr_t>(ptr) & 7ULL) == 0ULL) {
        tohost = std::atomic_ref<uint64_t>(*reinterpret_cast<uint64_t*>(ptr))
                     .load(std::memory_order_acquire);
      } else {
        std::memcpy(&tohost, ptr, sizeof(tohost));
      }

      if (tohost != 0ULL) {
        int code = 0;
        if (tohost != 1ULL) {
          const int raw_code = static_cast<int>(tohost >> 1);
          code = (raw_code != 0) ? raw_code : 1;
        }
        smp_->RequestStop(code);
        exit_code = smp_->FinalExitCode();
        return true;
      }
    }
  }

  if (cfg_.runtime.max_insns > 0ULL && smp_->TotalGuestInsns() >= cfg_.runtime.max_insns) {
    smp_->RequestStop(0);
    exit_code = smp_->FinalExitCode();
    return true;
  }

  return false;
}

void Machine::PrintStatsSummary() const {
  if (hv_vm_ != nullptr) {
    fmt::print(stderr,
               "\n--- prism stats ({}) ---\n"
               "wall_sec={:.6f}\n"
               "vm_exits={}\n"
               "mmio_exits={}\n"
               "hypercall_exits={}\n"
               "sysreg_exits={}\n"
               "canceled_exits={}\n",
               HypervisorBackendName(hv_vm_->Backend()), wall_seconds_, stats_.vm_exits,
               stats_.mmio_exits, stats_.hypercall_exits, stats_.sysreg_exits,
               stats_.canceled_exits);
    return;
  }

  const double mips = (wall_seconds_ > 0.0)
                          ? (static_cast<double>(stats_.guest_insns) / (wall_seconds_ * 1.0e6))
                          : 0.0;
  fmt::print(stderr,
             "\n--- prism stats ---\n"
             "guest_insns={}\n"
             "wall_sec={:.6f}\n"
             "mips={:.2f}\n"
             "tbs_compiled={}\n"
             "tlb_hits={}\n"
             "tlb_misses={}\n"
             "direct_chain_hits={}\n"
             "indirect_cache_hits={}\n"
             "code_cache_flushes={}\n"
             "page_invalidations={}\n",
             stats_.guest_insns, wall_seconds_, mips, stats_.tbs_compiled, stats_.tlb_hits,
             stats_.tlb_misses, stats_.direct_chain_hits, stats_.indirect_cache_hits,
             stats_.code_cache_flushes, stats_.page_invalidations);
}

Status Machine::PerformWarmReboot() {
  // All CPU worker threads and `IoEventLoop` are guaranteed stopped here, so
  // all hardware vCPUs have been destroyed on their owning threads and we can
  // recreate the HVF VM + `hv_gic` + DRAM mapping, reset peripherals, reload
  // boot images, and reinitialize every CPU cleanly without data races.
  if (hv_vm_ != nullptr) {
    if (const Status reset_st = hv_vm_->ResetVm(); !reset_st.IsOk()) {
      return reset_st;
    }
  }

  board_->ResetDevices();
  if (user_net_ != nullptr) {
    user_net_->Reset();
  }
  if (vnc_server_ != nullptr) {
    vnc_server_->Reset();
  }
  if (audio_backend_ != nullptr) {
    audio_backend_->Reset();
  }

  if (const Status reload_st = board_->ReloadBootImages(); !reload_st.IsOk()) {
    return reload_st;
  }

  // All worker threads are joined here, so resetting the shared `CodeCache`
  // directly is race-free before reinitializing each CPU's local cache.
  if (shared_tb_store_ != nullptr) {
    shared_tb_store_->FlushAll();
  }

  const PlatformBootInfo& boot = board_->BootInfo();
  const CpuBootParams cpu_boot{
      .entry_pc = boot.entry_pc,
      .dtb_addr = boot.dtb_addr,
      .fw_dynamic_info_addr = boot.fw_dynamic_info_addr,
      .secondary_start_off = boot.secondary_start_off,
      .arch_boot_args = boot.arch_boot_args,
  };
  for (auto& ctx : cpus_) {
    smp_->FlushAllCpuJit(*ctx);
    ctx->ResetToBoot(cpu_boot, /*is_warm_reboot=*/true);
  }

  if (gdb_ != nullptr) {
    gdb_->ResetForWarmReboot();
  }
  smp_->PrepareForReboot();
  return Status::Ok();
}

Status Machine::RunCpuLoop(CpuContext& ctx, bool is_primary, bool enter_initial_gdb_pause) {
  SmpCoordinator::ScopedCpuThreadBind cpu_thread_bind(ctx.cpu_id);

  // Always tear down any thread-affine hardware vCPU and deregister this CPU
  // from the global safepoint barrier on ANY exit path (normal shutdown, WFI
  // halt, or error) so a sibling CPU leading a safepoint can never stall.
  struct CpuExitGuard {
    SmpCoordinator& smp;
    CpuContext& ctx;
    CpuExitGuard(SmpCoordinator& s, CpuContext& c) : smp(s), ctx(c) {}
    ~CpuExitGuard() {
      ctx.engine->OnThreadStop(ctx);
      smp.MarkCpuExited();
    }
  };
  CpuExitGuard exit_guard(*smp_, ctx);

  if (const Status start_st = ctx.engine->OnThreadStart(ctx); !start_st.IsOk()) {
    smp_->RequestStop(1);
    return start_st;
  }

  const bool is_hw_accel = ctx.engine->IsHardwareAccelerated();
  const bool in_kernel_psci = (hv_vm_ != nullptr && hv_vm_->Capabilities().in_kernel_psci);

  // In HVF mode, initial `--gdb` entry pause runs right after all N vCPUs have
  // been created and passed `AccelStartupBarrier`, parking secondary CPUs via
  // `RunAtSafepoint` so GDB can inspect and step any CPU with finalized `hv_gic`
  // topology.
  if (is_primary && is_hw_accel && gdb_ != nullptr) {
    if (enter_initial_gdb_pause) {
      (void)smp_->RunAtSafepoint([this]() { gdb_->EnterInitialPause(); },
                                 /*wake_wfi_after=*/true);
    } else {
      gdb_->SyncWatch(true);
    }
  }

  int exit_code = 0;
  const uint64_t base_slice_budget =
      (cfg_.runtime.enable_htif && board_->BootInfo().tohost_addr.has_value())
          ? kHtifSliceBudget
          : kDefaultSliceBudget;

  // `ActiveBreakpoints()` is mutated strictly while all CPUs are parked at
  // GDB's all-stop safepoint, so every CPU can probe it lock-free while running.
  const auto* const active_bps = (gdb_ != nullptr) ? gdb_->ActiveBreakpoints() : nullptr;

  auto has_external_wake_sources = [this]() -> bool {
    // Keep GDB, active audio playback, and in-flight async VirtIO disk/fs I/O
    // counted as live external wake sources so headless guests parked in `WFI`
    // while waiting for an async completion IRQ never halt prematurely.
    return (io_loop_ != nullptr && io_loop_->HasActiveFdWatches()) ||
           (gdb_ != nullptr && gdb_->HasPollFd()) || board_->HasInFlightAsyncIo() ||
           (audio_backend_ != nullptr && audio_backend_->HasActiveStream());
  };
  auto extra_wake_ready = [this, is_primary]() -> bool {
    return is_primary && gdb_ != nullptr && gdb_->IsWakeRequested();
  };

  for (;;) {
    if (console_->SigintReceived()) {
      smp_->RequestStop(0);
      break;
    }

    if (smp_->StopRequested()) {
      break;
    }

    smp_->CheckSafepoint();
    smp_->DrainPendingSmc(ctx);

    // Secondary CPUs started in powered-off state under userspace PSCI (JIT,
    // IR, HVF) park safepoint-safely on `wake_cv_` until `PSCI CPU_ON` posts a
    // start request. Under in-kernel PSCI (Linux KVM), secondary vCPUs enter
    // `RunSlice() -> KVM_RUN` directly and sleep inside the kernel in
    // `KVM_MP_STATE_STOPPED` until CPU 0 issues `PSCI CPU_ON` or a host kick.
    if (!in_kernel_psci && ctx.arch->IsPoweredOff()) {
      if (ctx.arch->ConsumePendingPowerOn(ctx)) {
        smp_->FlushAllCpuJit(ctx);
        ctx.engine->OnCpuPoweredOn(ctx);
      } else {
        if (!smp_->WaitWhilePoweredOff(ctx)) {
          break;
        }
        continue;
      }
    }

    // Primary-CPU GDB socket event servicing (`Ctrl-C`, late attach, disconnect).
    if (is_primary && gdb_ != nullptr && gdb_->PollPrimarySocket(ctx)) {
      continue;
    }

    if (!is_hw_accel) {
      board_->SyncCpuIrqLines(ctx.cpu_id, *ctx.arch);
      (void)DeliverPendingIrq(ctx);
    }

    if (gdb_ != nullptr && active_bps != nullptr && !ctx.arch->IsPoweredOff() &&
        active_bps->contains(ctx.cpu.pc)) {
      if (const auto bp_reason = gdb_->BreakpointStopReason(ctx.cpu.pc); bp_reason.has_value()) {
        gdb_->EnterStop(ctx.cpu_id, *bp_reason);
        continue;
      }
    }

    if (!is_hw_accel && ctx.arch->IsWfiRequested()) {
      const WfiOutcome wfi = smp_->HandleWfiIdle(ctx, has_external_wake_sources, extra_wake_ready);
      if (wfi.external_wake && gdb_ != nullptr) {
        gdb_->MarkWfiInterrupted();
      }
      if (!wfi.keep_running) {
        if (cpus_.size() == 1U) {
          smp_->RequestStop(0);
        }
        break;
      }
      continue;
    }

    uint64_t slice_budget = base_slice_budget;
    if (cfg_.runtime.max_insns > 0ULL) {
      const uint64_t retired = smp_->TotalGuestInsns();
      if (retired >= cfg_.runtime.max_insns) {
        smp_->RequestStop(0);
        break;
      }
      slice_budget = std::min(slice_budget, cfg_.runtime.max_insns - retired);
    }

    const uint64_t slice_stop_epoch = (gdb_ != nullptr) ? gdb_->StopEpoch() : 0ULL;

    auto slice_res = ctx.engine->RunSlice(ctx, slice_budget, active_bps);
    if (!slice_res.IsOk()) {
      smp_->RequestStop(1);
      return slice_res.GetStatus();
    }

    // Park immediately if a sibling CPU requested a shared `CodeCache` flush
    // or GDB all-stop pause while this CPU was exiting `RunSlice`.
    smp_->CheckSafepoint();

    if (SyncAfterSlice(ctx, slice_res.Value().max_expected_insns, exit_code)) {
      break;
    }

    if (gdb_ != nullptr && slice_res.Value().hit_watchpoint) {
      const WatchpointHit hit = ctx.arch->LastWatchpointHit();
      // If a sibling CPU ran a GDB session while we were parked at
      // `CheckSafepoint()`, drop this potentially stale hit and let `pc`
      // re-execute cleanly on the next loop iteration.
      if (gdb_->StopEpoch() == slice_stop_epoch) {
        const GdbStopReason wp_reason =
            (hit.type == WatchpointType::WRITE)  ? GdbStopReason::WATCH_WRITE
            : (hit.type == WatchpointType::READ) ? GdbStopReason::WATCH_READ
                                                 : GdbStopReason::WATCH_ACCESS;
        gdb_->EnterStop(ctx.cpu_id, wp_reason, hit.addr, slice_stop_epoch);
      }
      continue;
    }

    if (gdb_ != nullptr && slice_res.Value().hit_breakpoint) {
      if (const auto bp_reason = gdb_->BreakpointStopReason(ctx.cpu.pc); bp_reason.has_value()) {
        gdb_->EnterStop(ctx.cpu_id, *bp_reason);
      }
    }
  }

  return Status::Ok();
}

Result<int> Machine::Run() {
  smp_->ResetRunState();
  if (gdb_ != nullptr) {
    gdb_->ResetForRun();
  }

  // Activate raw TTY mode (if interactive) and `SIGINT`/`SIGWINCH` capture for
  // this run, seed initial VirtIO-console dimensions, wire board timers, attach
  // stdin/resize watches to `IoEventLoop`, and start the host I/O thread.
  auto console_session = console_->BeginSession();

  auto sync_console_size = [this](uint16_t cols, uint16_t rows, bool notify_guest) {
    VirtioTransport* vcon_dev = board_->VirtioConsoleDev();
    VirtioConsoleBackend* vcon = board_->VirtioConsole();
    if (vcon_dev == nullptr || vcon == nullptr) {
      return;
    }
    vcon_dev->WithLockedAccess([&](VirtioTransportAccess& access) {
      vcon->SetSize(cols, rows, notify_guest ? &access : nullptr);
    });
  };

  auto attach_io_and_start = [&]() -> Status {
    uint16_t init_cols = 0U;
    uint16_t init_rows = 0U;
    if (console_->QueryTerminalSize(init_cols, init_rows)) {
      sync_console_size(init_cols, init_rows, /*notify_guest=*/false);
    }

    board_->AttachEventLoop(*io_loop_);

    auto route_rx_byte = [this](uint8_t b) {
      VirtioTransport* vcon_dev = board_->VirtioConsoleDev();
      VirtioConsoleBackend* vcon = board_->VirtioConsole();
      const bool use_virtio = (vcon_dev != nullptr && vcon != nullptr) &&
                              (cfg_.platform.console_mode == MachineConfig::ConsoleMode::VIRTIO ||
                               (cfg_.platform.console_mode == MachineConfig::ConsoleMode::AUTO &&
                                vcon_dev->IsDriverOkAndQueueReady(VirtioConsoleBackend::kQueueRx)));
      if (use_virtio) {
        vcon_dev->WithLockedAccess(
            [&](VirtioTransportAccess& access) { vcon->PushRxByte(b, access); });
      } else if (ConsoleDevice* console = board_->PrimaryConsole(); console != nullptr) {
        console->PushRxByte(b);
      }
    };

    console_->AttachToEventLoop(
        *io_loop_, std::move(route_rx_byte), [this]() { smp_->RequestStop(0); },
        [this]() {
          smp_->NotifyWakeAll();
          if (console_->SigintReceived()) {
            smp_->KickRunningCpus();
          }
        },
        [&](uint16_t cols, uint16_t rows) {
          sync_console_size(cols, rows, /*notify_guest=*/true);
        });

    if (user_net_ != nullptr) {
      user_net_->AttachToEventLoop(*io_loop_);
    }
    if (vnc_server_ != nullptr) {
      vnc_server_->AttachToEventLoop(*io_loop_);
    }
    if (audio_backend_ != nullptr) {
      audio_backend_->AttachToEventLoop(*io_loop_);
    }

    const Status io_st = io_loop_->Start();
    if (!io_st.IsOk()) {
      if (audio_backend_ != nullptr) {
        audio_backend_->DetachFromEventLoop();
      }
      if (vnc_server_ != nullptr) {
        vnc_server_->DetachFromEventLoop();
      }
      if (user_net_ != nullptr) {
        user_net_->DetachFromEventLoop();
      }
      board_->DetachEventLoop();
      console_->DetachFromEventLoop();
    }
    return io_st;
  };

  auto detach_io_and_stop = [&]() {
    // Tear down all host I/O watches, networking, VNC, audio, and board timers,
    // join the I/O thread, and drain any in-flight async VirtIO requests
    // strictly BEFORE `PerformWarmReboot()`, `console_session` teardown, or
    // returning.
    if (gdb_ != nullptr) {
      gdb_->SyncWatch(false);
    }
    if (audio_backend_ != nullptr) {
      audio_backend_->DetachFromEventLoop();
    }
    if (vnc_server_ != nullptr) {
      vnc_server_->DetachFromEventLoop();
    }
    if (user_net_ != nullptr) {
      user_net_->DetachFromEventLoop();
    }
    board_->DetachEventLoop();
    console_->DetachFromEventLoop();
    io_loop_->Stop();
    board_->DrainAsyncIo();
  };

  if (const Status io_st = attach_io_and_start(); !io_st.IsOk()) {
    return io_st;
  }

  const auto t_start = std::chrono::steady_clock::now();

  Status primary_st = Status::Ok();
  const bool is_hw_accel = (hv_vm_ != nullptr);
  for (size_t boot_idx = 0;; ++boot_idx) {
    const bool want_initial_gdb_pause = (boot_idx == 0U && gdb_ != nullptr && gdb_->WaitOnStart());

    if (accel_startup_barrier_ != nullptr) {
      accel_startup_barrier_->Reset(static_cast<uint32_t>(cpus_.size()));
    }

    // In JIT/IR mode, serve initial `--gdb` entry pause BEFORE spawning worker
    // threads. In HVF mode, all N vCPUs must be created first to finalize
    // `hv_gic` topology, so CPU 0 enters the initial pause right after the
    // startup barrier inside `RunCpuLoop()`.
    if (!is_hw_accel && gdb_ != nullptr) {
      if (want_initial_gdb_pause) {
        gdb_->EnterInitialPause();
      } else {
        gdb_->SyncWatch(true);
      }
    }

    if (!smp_->StopRequested()) {
      if (cpus_.size() == 1U) {
        primary_st = RunCpuLoop(*cpus_[0], /*is_primary=*/true, want_initial_gdb_pause);
      } else {
        std::vector<std::thread> workers;
        workers.reserve(cpus_.size() - 1U);
        for (size_t c = 1; c < cpus_.size(); ++c) {
          workers.emplace_back([this, c]() {
            const Status st = RunCpuLoop(*cpus_[c], /*is_primary=*/false);
            if (!st.IsOk()) {
              smp_->RecordWorkerError(st);
            }
          });
        }

        primary_st = RunCpuLoop(*cpus_[0], /*is_primary=*/true, want_initial_gdb_pause);

        // Ensure all worker threads observe termination and wake from WFI/HVF cleanly.
        smp_->RequestStop(smp_->FinalExitCode());
        for (std::thread& worker : workers) {
          if (worker.joinable()) {
            worker.join();
          }
        }
      }
    }

    detach_io_and_stop();

    const bool reached_insn_limit =
        (cfg_.runtime.max_insns > 0ULL && smp_->TotalGuestInsns() >= cfg_.runtime.max_insns);
    const bool should_reboot = primary_st.IsOk() && !smp_->HasWorkerError() &&
                               !console_->SigintReceived() && !reached_insn_limit &&
                               smp_->RebootRequested() && !cfg_.platform.no_reboot;
    if (!should_reboot) {
      if (gdb_ != nullptr) {
        gdb_->NotifyExit(smp_->FinalExitCode());
      }
      break;
    }

    primary_st = PerformWarmReboot();
    if (!primary_st.IsOk()) {
      break;
    }

    if (const Status io_st = attach_io_and_start(); !io_st.IsOk()) {
      primary_st = io_st;
      break;
    }
  }

  const auto t_end = std::chrono::steady_clock::now();
  wall_seconds_ = std::chrono::duration<double>(t_end - t_start).count();

  // Aggregate execution statistics across all CPUs (plus shared SMP store counters).
  stats_ = ExecStats{};
  for (const auto& ctx : cpus_) {
    stats_.guest_insns += ctx->stats.guest_insns;
    stats_.tbs_compiled += ctx->stats.tbs_compiled;
    stats_.tlb_hits += ctx->stats.tlb_hits;
    stats_.tlb_misses += ctx->stats.tlb_misses;
    stats_.direct_chain_hits += ctx->stats.direct_chain_hits;
    stats_.indirect_cache_hits += ctx->stats.indirect_cache_hits;
    stats_.code_cache_flushes += ctx->stats.code_cache_flushes;
    stats_.page_invalidations += ctx->stats.page_invalidations;
    stats_.vm_exits += ctx->stats.vm_exits;
    stats_.mmio_exits += ctx->stats.mmio_exits;
    stats_.hypercall_exits += ctx->stats.hypercall_exits;
    stats_.sysreg_exits += ctx->stats.sysreg_exits;
    stats_.canceled_exits += ctx->stats.canceled_exits;
  }
  if (shared_tb_store_ != nullptr) {
    stats_.direct_chain_hits += shared_tb_store_->ChainCount();
    stats_.code_cache_flushes += shared_tb_store_->FlushCount();
    stats_.page_invalidations += shared_tb_store_->PageInvalidationCount();
  }

  if (cfg_.debug.print_stats) {
    PrintStatsSummary();
  }

  if (!primary_st.IsOk()) {
    return primary_st;
  }
  if (smp_->HasWorkerError()) {
    return smp_->WorkerError();
  }

  return smp_->FinalExitCode();
}

}  // namespace prism
