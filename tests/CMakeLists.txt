# =============================================================================
# tests/CMakeLists.txt — Layered Unit & Differential CTest Executables
# =============================================================================
#
# Registers 6 focused GoogleTest executables, each linked strictly against the
# minimal library slice for its architectural layer so missing dependencies
# surface at link time rather than hiding behind a monolithic test binary.
# =============================================================================

include(GoogleTest)

# Helper registering a layered unit-test binary with shared include paths,
# warning flags, optional `-fno-strict-aliasing`, optional HVF entitlement
# signing (strictly before `gtest_discover_tests`), and GoogleTest discovery.
function(prism_add_unit_test_target TARGET_NAME)
  cmake_parse_arguments(ARG "NO_STRICT_ALIASING;SIGN_HYPERVISOR" "" "SOURCES;LIBS" ${ARGN})

  add_executable(${TARGET_NAME} ${ARG_SOURCES})
  target_include_directories(${TARGET_NAME} PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
  )

  if(ARG_NO_STRICT_ALIASING)
    # Required by test binaries whose tests or shared helpers inspect
    # `uint8_t`-backed DRAM/SHM buffers via `std::atomic_ref` (e.g., VirtIO
    # rings, MMU/SMP atomic helpers, and HTIF `tohost` polling).
    target_compile_options(${TARGET_NAME} PRIVATE -fno-strict-aliasing)
  endif()

  target_link_libraries(${TARGET_NAME} PRIVATE
    ${ARG_LIBS}
    prism_warnings
    GTest::gtest_main
  )

  if(ARG_SIGN_HYPERVISOR)
    prism_sign_hypervisor_target(${TARGET_NAME})
  endif()

  gtest_discover_tests(${TARGET_NAME})
endfunction()

# Layer 0/1 core tests: CPU state, CSRs, PMP, Sdtrig, traps, SoftFloat, disassembler.
prism_add_unit_test_target(prism_core_tests
  NO_STRICT_ALIASING
  SOURCES
    unit/test_a64_core.cpp
    unit/test_core.cpp
    unit/test_csr_trap.cpp
    unit/test_fp_helpers.cpp
    unit/test_x86_core.cpp
    unit/test_x86_fp_simd.cpp
  LIBS
    prism_core
    prism_debug
)

# Layer 0/2 MMU tests: Sv39/48/57 walker, Svnapot/Svpbmt, SoftTLB, and MMIO routing.
prism_add_unit_test_target(prism_mmu_tests
  NO_STRICT_ALIASING
  SOURCES
    unit/test_a64_mmu.cpp
    unit/test_mmu_tlb.cpp
    unit/test_x86_mmu.cpp
  LIBS
    prism_core
    prism_hw
)

# Layer 1 JIT tests: flat SSA IR, decoder/translators, linear-scan RegAlloc,
# ARM64/x86_64 backends, TB chaining, and SMP SharedTbStore. Only this target
# links `asmjit::asmjit` directly.
prism_add_unit_test_target(prism_jit_tests
  SOURCES
    unit/test_a64_frontend.cpp
    unit/test_x86_decoder.cpp
    unit/test_x86_trans_int.cpp
    unit/test_x86_trans_fp_simd.cpp
    unit/test_x86_trans_sys.cpp
    unit/test_ir.cpp
    unit/test_decoder.cpp
    unit/test_translators.cpp
    unit/test_translator_tb.cpp
    unit/test_reg_alloc.cpp
    unit/test_jit_runtime.cpp
    unit/test_chaining.cpp
    unit/test_shared_tb_store.cpp
  LIBS
    prism_jit
    asmjit::asmjit
)

# Layer 1/2 host backend & emulated hardware tests: AIA, PCIe/MSI-X, VirtIO,
# SiFive FU540 peripherals, FUSE/DAX, libslirp networking, VNC display, audio, HVF.
prism_add_unit_test_target(prism_hw_host_tests
  NO_STRICT_ALIASING
  SIGN_HYPERVISOR
  SOURCES
    unit/test_aia.cpp
    unit/test_arm_hw.cpp
    unit/test_audio.cpp
    unit/test_devices_async_io.cpp
    unit/test_devices_intc_timer.cpp
    unit/test_devices_uart_rtc_bus.cpp
    unit/test_devices_virtio.cpp
    unit/test_display.cpp
    unit/test_hvf.cpp
    unit/test_kvm.cpp
    unit/test_net.cpp
    unit/test_pci.cpp
    unit/test_sifive_u.cpp
    unit/test_virtio_fs_dax_async.cpp
    unit/test_virtio_fs_ops.cpp
    unit/test_x86_hw.cpp
  LIBS
    prism_hw
    prism_host
)

# Layer 3 full-system tests: ELF/FDT boot, VirtBoard, ArmVirtBoard & SifiveUBoard, SMP, GDB stub.
prism_add_unit_test_target(prism_machine_tests
  NO_STRICT_ALIASING
  SIGN_HYPERVISOR
  SOURCES
    ../src/cli.cpp
    unit/test_a64_baremetal.cpp
    unit/test_arm_virt_machine.cpp
    unit/test_cli.cpp
    unit/test_fdt_boot.cpp
    unit/test_gdb_aarch64.cpp
    unit/test_gdb_riscv.cpp
    unit/test_gdb_rsp.cpp
    unit/test_gdb_x86.cpp
    unit/test_machine_config_board.cpp
    unit/test_machine_elf.cpp
    unit/test_machine_runtime_smp.cpp
    unit/test_smp.cpp
    unit/test_x86_baremetal_int.cpp
    unit/test_x86_baremetal_sys_fp.cpp
    unit/test_x86_q35_apic_acpi.cpp
    unit/test_x86_q35_platform.cpp
    unit/test_x86_q35_smp_virtio.cpp
  LIBS
    CLI11::CLI11
    prism_machine
    prism_debug
    prism_hw
    prism_isa_codegen
    prism_jit
    prism_libfdt
    elfio::elfio
)

# Differential parity tests comparing the flat-IR interpreter against native JIT.
prism_add_unit_test_target(prism_diff_tests
  NO_STRICT_ALIASING
  SOURCES
    diff/test_a64_ir_vs_jit.cpp
    diff/test_ir_vs_jit.cpp
    diff/test_x86_diff_int.cpp
    diff/test_x86_diff_fp_simd.cpp
    diff/test_x86_diff_sys.cpp
  LIBS
    prism_machine
    prism_debug
    prism_jit
)
