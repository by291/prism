# =============================================================================
# src/machine/CMakeLists.txt — Layer 3 Full-System Machine & Board Library
# =============================================================================
#
# Builds `prism_machine`: top-level `Machine` orchestrator, SMP coordinator,
# interactive host console, GDB session controller, ELF64/OpenSBI boot loaders,
# generic `libfdt` builder, and self-contained hardware boards (`virt` and
# `sifive_u`). Exposes a minimal `PUBLIC` link surface (`prism_core`,
# `prism_host`) while encapsulating JIT, hardware, debug, ELF, and FDT privately.
# =============================================================================

add_library(prism_machine STATIC
  # Arch-neutral machine orchestration, execution engines, SMP, console, and GDB.
  board_factory.cpp
  cpu_context.cpp
  execution_engine.cpp
  gdb_adapter.cpp
  gdb_session_controller.cpp
  host_console.cpp
  host_io_session.cpp
  machine.cpp
  smp_coordinator.cpp

  # Hardware-accelerated virtualization adapters (`HypervisorIrqController`, HVF engine).
  accel/accel_execution_engine.cpp
  accel/hypervisor_irq_controller.cpp

  # Guest architecture CPU plugins (`ArchCpu` implementations) & GDB modules.
  arch/aarch64/a64_gdb.cpp
  arch/aarch64/aarch64_cpu.cpp
  arch/riscv/riscv_cpu.cpp
  arch/riscv/riscv_gdb.cpp
  arch/x86_64/x86_cpu.cpp
  arch/x86_64/x86_gdb.cpp

  # Firmware/ELF64 boot image loaders, `libfdt` v17 builder, and ACPI/AML encoder.
  boot/acpi_builder.cpp
  boot/boot_loader.cpp
  boot/elf_loader.cpp
  boot/fdt_builder.cpp

  # Shared arch-neutral PCIe & VirtIO board assembly component.
  boards/virtio_board_host.cpp

  # Self-contained ARM64 QEMU `virt` board assembly, PSCI 1.1, and Devicetree.
  boards/arm_virt/arm_psci.cpp
  boards/arm_virt/arm_virt_board.cpp
  boards/arm_virt/arm_virt_fdt.cpp

  # Self-contained x86_64 QEMU `q35` board, static ACPI tables, and boot loader.
  boards/x86_q35/x86_acpi.cpp
  boards/x86_q35/x86_boot_loader.cpp
  boards/x86_q35/x86_q35_board.cpp

  # Self-contained QEMU `virt` board assembly and Devicetree builder.
  boards/virt/virt_board.cpp
  boards/virt/virt_fdt.cpp

  # Self-contained SiFive HiFive Unleashed (`sifive_u` / FU540) board & FDT.
  boards/sifive_u/sifive_u_board.cpp
  boards/sifive_u/sifive_u_fdt.cpp
)

target_link_libraries(prism_machine
  PUBLIC
    prism_core
    prism_host
  PRIVATE
    elfio::elfio
    prism_debug
    prism_hw
    prism_jit
    prism_libfdt
    prism_warnings
    spdlog::spdlog
)

# HTIF `tohost` polling uses `std::atomic_ref<uint64_t>` over `uint8_t`-backed DRAM.
set_source_files_properties(arch/riscv/riscv_cpu.cpp
  PROPERTIES COMPILE_OPTIONS "-fno-strict-aliasing"
)
