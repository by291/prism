// =============================================================================
// machine/board_factory.cpp — Multi-Arch Board Validation & Instantiation
// =============================================================================

#include "machine/board_factory.hpp"

#include <memory>
#include <string_view>
#include <utility>

#include "core/arch/riscv/isa_config.hpp"
#include "machine/accel/hypervisor_irq_controller.hpp"
#include "machine/boards/arm_virt/arm_virt_board.hpp"
#include "machine/boards/arm_virt/arm_virt_map.hpp"
#include "machine/boards/sifive_u/sifive_u_board.hpp"
#include "machine/boards/sifive_u/sifive_u_map.hpp"
#include "machine/boards/virt/virt_board.hpp"
#include "machine/boards/x86_q35/x86_q35_board.hpp"
#include "machine/machine.hpp"
#include "machine/platform_config.hpp"

namespace prism {

uint32_t DefaultCpuCountForBoard(GuestArch arch, BoardKind kind) noexcept {
  if (arch == GuestArch::RISCV64 && kind == BoardKind::SIFIVE_U) {
    return sifive_u_map::kDefaultHarts;
  }

  return 1U;
}

Status ValidateBoardConfig(const MachineConfig& cfg) {
  const bool is_hw_accel = (cfg.platform.exec_mode == MachineConfig::ExecMode::HVF ||
                            cfg.platform.exec_mode == MachineConfig::ExecMode::KVM);
  if (is_hw_accel) {
    const std::string_view exec_name =
        (cfg.platform.exec_mode == MachineConfig::ExecMode::KVM) ? "kvm" : "hvf";
    if (cfg.platform.arch != GuestArch::AARCH64 || cfg.platform.board_kind != BoardKind::VIRT) {
      return Status::Errorf(ErrorCode::INVALID_ARGUMENT,
                            "--exec {} is only supported with --arch aarch64 --machine virt",
                            exec_name);
    }
    if (cfg.runtime.enable_htif) {
      return Status::Errorf(ErrorCode::INVALID_ARGUMENT, "--exec {} does not support --htif",
                            exec_name);
    }
    if (cfg.debug.dump_ir || cfg.debug.dump_asm) {
      return Status::Errorf(ErrorCode::INVALID_ARGUMENT,
                            "--exec {} does not support --dump-ir or --dump-asm", exec_name);
    }
    if (cfg.runtime.max_insns > 0ULL) {
      return Status::Errorf(ErrorCode::INVALID_ARGUMENT,
                            "--exec {} does not support --max-insns instruction budgets",
                            exec_name);
    }
    if (cfg.platform.virtio_fs_dax_explicit && cfg.platform.virtio_fs_dax_mb > 0U) {
      return Status::Errorf(ErrorCode::INVALID_ARGUMENT,
                            "--exec {} does not support --virtio-fs-dax-mb > 0 yet (omit or pass "
                            "--virtio-fs-dax-mb 0 to use standard DMA VirtIO-fs)",
                            exec_name);
    }
  }

  if (cfg.platform.arch == GuestArch::AARCH64) {
    switch (cfg.platform.board_kind) {
      case BoardKind::SIFIVE_U:
        return Status::Error(ErrorCode::INVALID_ARGUMENT,
                             "aarch64: board 'sifive_u' is only supported for --arch riscv64");
      case BoardKind::Q35:
        return Status::Error(ErrorCode::INVALID_ARGUMENT,
                             "aarch64: board 'q35' is only supported for --arch x86_64");
      case BoardKind::VIRT: {
        if (cfg.platform.num_cpus == 0U || cfg.platform.num_cpus > kMaxCpus) {
          return Status::Errorf(ErrorCode::INVALID_ARGUMENT,
                                "aarch64 virt: --smp must be in range 1..{} (got {})", kMaxCpus,
                                cfg.platform.num_cpus);
        }
        if (!cfg.boot.bios_path.empty()) {
          return Status::Error(
              ErrorCode::INVALID_ARGUMENT,
              "aarch64 virt: --bios is not supported (built-in PSCI 1.1 boots --kernel directly)");
        }
        if (cfg.platform.aia_mode != AiaMode::NONE) {
          return Status::Error(ErrorCode::INVALID_ARGUMENT,
                               "aarch64 virt: --aia is RISC-V only (board uses ARM GICv3 + ITS)");
        }
        return Status::Ok();
      }
    }
    return Status::Errorf(ErrorCode::INVALID_ARGUMENT, "Unknown board kind ({})",
                          static_cast<int>(cfg.platform.board_kind));
  }

  if (cfg.platform.arch == GuestArch::X86_64) {
    switch (cfg.platform.board_kind) {
      case BoardKind::VIRT:
        return Status::Error(
            ErrorCode::INVALID_ARGUMENT,
            "x86_64: board 'virt' is only supported for --arch riscv64 or --arch aarch64");
      case BoardKind::SIFIVE_U:
        return Status::Error(ErrorCode::INVALID_ARGUMENT,
                             "x86_64: board 'sifive_u' is only supported for --arch riscv64");
      case BoardKind::Q35: {
        if (cfg.platform.num_cpus == 0U || cfg.platform.num_cpus > kMaxCpus) {
          return Status::Errorf(ErrorCode::INVALID_ARGUMENT,
                                "x86_64 q35: --smp must be in range 1..{} (got {})", kMaxCpus,
                                cfg.platform.num_cpus);
        }
        if (!cfg.boot.bios_path.empty()) {
          return Status::Error(
              ErrorCode::INVALID_ARGUMENT,
              "x86_64 q35: --bios is not supported (direct long-mode boot loads --kernel)");
        }
        if (cfg.platform.aia_mode != AiaMode::NONE) {
          return Status::Error(ErrorCode::INVALID_ARGUMENT,
                               "x86_64 q35: --aia is RISC-V only (board uses LAPIC/IOAPIC)");
        }
        if (cfg.platform.virtio_transport == VirtioTransportMode::MMIO) {
          return Status::Error(ErrorCode::INVALID_ARGUMENT,
                               "x86_64 q35: --virtio-transport mmio is not supported (use pci)");
        }
        return Status::Ok();
      }
    }
    return Status::Errorf(ErrorCode::INVALID_ARGUMENT, "Unknown board kind ({})",
                          static_cast<int>(cfg.platform.board_kind));
  }

  if (cfg.platform.arch != GuestArch::RISCV64) {
    return Status::Errorf(ErrorCode::INVALID_ARGUMENT, "Unknown guest architecture ({})",
                          static_cast<int>(cfg.platform.arch));
  }

  // Validate RV64 board constraints before parsing ISA or allocating host I/O.
  switch (cfg.platform.board_kind) {
    case BoardKind::VIRT: {
      if (cfg.platform.num_cpus == 0U || cfg.platform.num_cpus > kMaxCpus) {
        return Status::Errorf(ErrorCode::INVALID_ARGUMENT,
                              "MachineConfig::platform.num_cpus must be in range 1..{} (got {})",
                              kMaxCpus, cfg.platform.num_cpus);
      }
      break;
    }

    case BoardKind::SIFIVE_U: {
      if (cfg.platform.num_cpus < sifive_u_map::kMinHarts ||
          cfg.platform.num_cpus > sifive_u_map::kMaxHarts) {
        return Status::Errorf(ErrorCode::INVALID_ARGUMENT,
                              "sifive_u: invalid --smp {} (supported range is {}..{}, "
                              "Hart 0 = E51 monitor, Harts 1..N-1 = U54)",
                              cfg.platform.num_cpus, sifive_u_map::kMinHarts,
                              sifive_u_map::kMaxHarts);
      }
      if (cfg.platform.aia_mode != AiaMode::NONE) {
        return Status::Error(ErrorCode::INVALID_ARGUMENT,
                             "sifive_u: --aia is not supported (FU540 uses a 53-source PLIC)");
      }
      if (!cfg.platform.vnc_listen.empty()) {
        return Status::Error(ErrorCode::INVALID_ARGUMENT,
                             "sifive_u: --vnc (VirtIO-GPU/Input) is not supported on this board");
      }
      if (!cfg.platform.shares.empty()) {
        return Status::Error(ErrorCode::INVALID_ARGUMENT,
                             "sifive_u: --share (VirtIO-fs) is not supported on this board");
      }
      if (!cfg.platform.audio_spec.empty() && cfg.platform.audio_spec != "none") {
        return Status::Error(ErrorCode::INVALID_ARGUMENT,
                             "sifive_u: --audio (VirtIO-snd) is not supported on this board");
      }
      if (cfg.platform.console_mode == MachineConfig::ConsoleMode::VIRTIO ||
          cfg.platform.console_virtio_explicit) {
        return Status::Error(ErrorCode::INVALID_ARGUMENT,
                             "sifive_u: --console virtio is not supported (use SiFive UART0)");
      }
      if (cfg.platform.virtio_transport_explicit) {
        return Status::Error(ErrorCode::INVALID_ARGUMENT,
                             "sifive_u: --virtio-transport is not supported on this board");
      }
      break;
    }

    case BoardKind::Q35:
      return Status::Error(ErrorCode::INVALID_ARGUMENT,
                           "riscv64: board 'q35' is only supported for --arch x86_64");
  }

  // Validate RV64 ISA string upfront so invalid or unimplemented extensions
  // (e.g. `V`) fail fast before creating host sockets/VNC/audio backends.
  const std::string_view isa_text =
      cfg.platform.isa_str.empty() ? kDefaultRiscv64Isa : std::string_view(cfg.platform.isa_str);
  auto isa_res = IsaConfig::Parse(isa_text);
  if (!isa_res.IsOk()) {
    return isa_res.GetStatus();
  }
  if (isa_res.Value().UnimplementedMask() != 0ULL) {
    return Status::Errorf(ErrorCode::INVALID_ARGUMENT,
                          "Machine: unimplemented RV64 ISA extension(s) requested: {}",
                          isa_res.Value().FormatUnimplemented());
  }

  return Status::Ok();
}

Result<std::unique_ptr<PlatformBoard>> CreateBoard(const PlatformBoardConfig& cfg) {
  if (cfg.arch == GuestArch::AARCH64) {
    switch (cfg.kind) {
      case BoardKind::SIFIVE_U:
        return Status::Error(ErrorCode::INVALID_ARGUMENT,
                             "aarch64: board 'sifive_u' is only supported for --arch riscv64");
      case BoardKind::Q35:
        return Status::Error(ErrorCode::INVALID_ARGUMENT,
                             "aarch64: board 'q35' is only supported for --arch x86_64");
      case BoardKind::VIRT: {
        auto res = ArmVirtBoard::Create(cfg);
        if (!res.IsOk()) {
          return res.GetStatus();
        }
        return std::unique_ptr<PlatformBoard>(std::move(res).Value());
      }
    }
    return Status::Errorf(ErrorCode::INVALID_ARGUMENT, "Unknown board kind ({})",
                          static_cast<int>(cfg.kind));
  }

  if (cfg.arch == GuestArch::X86_64) {
    switch (cfg.kind) {
      case BoardKind::VIRT:
        return Status::Error(
            ErrorCode::INVALID_ARGUMENT,
            "x86_64: board 'virt' is only supported for --arch riscv64 or --arch aarch64");
      case BoardKind::SIFIVE_U:
        return Status::Error(ErrorCode::INVALID_ARGUMENT,
                             "x86_64: board 'sifive_u' is only supported for --arch riscv64");
      case BoardKind::Q35: {
        auto res = X86Q35Board::Create(cfg);
        if (!res.IsOk()) {
          return res.GetStatus();
        }
        return std::unique_ptr<PlatformBoard>(std::move(res).Value());
      }
    }
    return Status::Errorf(ErrorCode::INVALID_ARGUMENT, "Unknown board kind ({})",
                          static_cast<int>(cfg.kind));
  }

  if (cfg.arch != GuestArch::RISCV64) {
    return Status::Errorf(ErrorCode::INVALID_ARGUMENT, "Unknown guest architecture ({})",
                          static_cast<int>(cfg.arch));
  }

  switch (cfg.kind) {
    case BoardKind::VIRT: {
      auto res = VirtBoard::Create(cfg);
      if (!res.IsOk()) {
        return res.GetStatus();
      }
      return std::unique_ptr<PlatformBoard>(std::move(res).Value());
    }

    case BoardKind::SIFIVE_U: {
      auto res = SifiveUBoard::Create(cfg);
      if (!res.IsOk()) {
        return res.GetStatus();
      }
      return std::unique_ptr<PlatformBoard>(std::move(res).Value());
    }

    case BoardKind::Q35:
      return Status::Error(ErrorCode::INVALID_ARGUMENT,
                           "riscv64: board 'q35' is only supported for --arch x86_64");
  }

  return Status::Errorf(ErrorCode::INVALID_ARGUMENT, "Unknown board kind ({})",
                        static_cast<int>(cfg.kind));
}

Result<HypervisorIrqChipConfig> BuildHypervisorIrqChipConfig(GuestArch arch, BoardKind kind,
                                                             const HypervisorCapabilities& caps,
                                                             uint32_t num_cpus) {
  if (arch != GuestArch::AARCH64 || kind != BoardKind::VIRT) {
    return Status::Error(ErrorCode::INVALID_ARGUMENT,
                         "Hardware virtualization (--exec hvf/kvm) is only supported for --arch "
                         "aarch64 --machine virt");
  }

  if (caps.in_kernel_gic.msi_kind == HypervisorMsiKind::ITS) {
    // Linux ARM64 KVM (`VGIC_V3 + VGIC_ITS`) matches the standard QEMU `virt`
    // GICD / GITS / GICR physical address layout.
    return HypervisorIrqChipConfig{
        .msi_kind = HypervisorMsiKind::ITS,
        .gicd_base = arm_virt_map::kGicdBase,
        .gicr_base = arm_virt_map::kGicrBase,
        .gicr_size = static_cast<uint64_t>(num_cpus) * arm_virt_map::kGicrStride,
        .msi_base = arm_virt_map::kGitsBase,
        .msi_spi_base = 0U,
        .msi_spi_count = 0U,
    };
  }

  return HypervisorIrqChipConfig{
      .msi_kind = HypervisorMsiKind::GICV2M,
      .gicd_base = arm_virt_map::kGicdBase,
      .gicr_base = arm_virt_map::kHvfGicrBase,
      .gicr_size = arm_virt_map::kHvfGicrSize,
      .msi_base = arm_virt_map::kGicv2mBase,
      .msi_spi_base = arm_virt_map::kGicv2mSpiBase,
      .msi_spi_count = arm_virt_map::kGicv2mSpiCount,
  };
}

Status ValidateHypervisorIpaBounds(GuestArch arch, BoardKind kind, size_t ram_mb,
                                   uint32_t ipa_bits) {
  if (arch != GuestArch::AARCH64 || kind != BoardKind::VIRT) {
    return Status::Error(ErrorCode::INVALID_ARGUMENT,
                         "Hardware virtualization (--exec hvf/kvm) is only supported for --arch "
                         "aarch64 --machine virt");
  }

  const uint64_t ipa_limit = (ipa_bits >= 64U) ? ~uint64_t{0} : (1ULL << ipa_bits);
  const uint64_t dram_bytes = static_cast<uint64_t>(ram_mb) * 1024ULL * 1024ULL;
  const uint64_t mmio64_base =
      arm_virt_map::ComputePcieMmio64Base(arm_virt_map::kDramBase, dram_bytes);
  if (mmio64_base > ipa_limit || arm_virt_map::kPcieMmio64Size > ipa_limit - mmio64_base) {
    return Status::Errorf(ErrorCode::OUT_OF_RANGE,
                          "Hypervisor: --ram-mb {} pushes PCIe MMIO64 end (0x{:x}) past host "
                          "{}-bit IPA limit (0x{:x})",
                          ram_mb, mmio64_base + arm_virt_map::kPcieMmio64Size, ipa_bits, ipa_limit);
  }

  return Status::Ok();
}

std::shared_ptr<PlatformIrqController> CreateHypervisorIrqController(
    HypervisorVm& vm, const HypervisorIrqChipConfig& cfg) {
  return std::make_shared<HypervisorIrqController>(vm, cfg);
}

}  // namespace prism
