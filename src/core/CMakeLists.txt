# =============================================================================
# src/core/CMakeLists.txt — Layer 0 Core CPU, MMU, and Runtime Library
# =============================================================================
#
# Builds `prism_core`: fundamental types/contracts, RV64 architectural state
# (CSR, PMP, Sdtrig, traps), physical AddressSpace + Sv39/48/57 MMU + SoftTLB,
# and C-ABI runtime/SoftFloat helpers.
# =============================================================================

add_library(prism_core STATIC
  # Arch-neutral core contracts, SoftFP engine, OS entropy/sockets, physical bus, and SoftTLB.
  cpu/softfp.cpp
  cpu/softfp_f80.cpp
  host_entropy.cpp
  posix_socket.cpp
  mmu/address_space.cpp
  mmu/io_port_space.cpp
  mmu/soft_tlb.cpp

  # RISC-V architectural CPU state, CSRs, ISA config, PMP, traps, triggers,
  # Sv39/48/57 MMU, and C-ABI slow-path/SoftFloat runtime helpers.
  arch/riscv/csr.cpp
  arch/riscv/csr_table.cpp
  arch/riscv/fp_helpers.cpp
  arch/riscv/guest_memory_inspector.cpp
  arch/riscv/isa_config.cpp
  arch/riscv/mmu.cpp
  arch/riscv/page_table_walker.cpp
  arch/riscv/pmp_unit.cpp
  arch/riscv/runtime_helpers.cpp
  arch/riscv/trap.cpp
  arch/riscv/trigger_unit.cpp

  # AArch64 architectural hardware debug unit, system registers, traps, VMSAv8-64
  # MMU, deterministic ARMv8 soft-FP/ASIMD/CRC32, and C-ABI runtime helpers.
  arch/aarch64/a64_debug_unit.cpp
  arch/aarch64/a64_fp_helpers.cpp
  arch/aarch64/a64_mmu.cpp
  arch/aarch64/a64_page_table_walker.cpp
  arch/aarch64/a64_runtime_helpers.cpp
  arch/aarch64/a64_simd_fp.cpp
  arch/aarch64/a64_simd_int.cpp
  arch/aarch64/a64_sysregs.cpp
  arch/aarch64/a64_trap.cpp

  # x86_64 architectural hardware debug unit, lazy RFLAGS engine, system register
  # bank, FP/x87/SIMD/CRC32 helpers, MMU, traps, and C-ABI runtime helpers.
  arch/x86_64/x86_debug_unit.cpp
  arch/x86_64/x86_flags.cpp
  arch/x86_64/x86_mem_helpers.cpp
  arch/x86_64/x86_mmu.cpp
  arch/x86_64/x86_mmu_atomic.cpp
  arch/x86_64/x86_page_table_walker.cpp
  arch/x86_64/x86_runtime_helpers.cpp
  arch/x86_64/x86_simd_fp.cpp
  arch/x86_64/x86_simd_int.cpp
  arch/x86_64/x86_simd_sse4.cpp
  arch/x86_64/x86_sse_fp_helpers.cpp
  arch/x86_64/x86_sys_helpers.cpp
  arch/x86_64/x86_sysregs.cpp
  arch/x86_64/x86_trap.cpp
  arch/x86_64/x86_x87_helpers.cpp
)

configure_file(
  ${CMAKE_CURRENT_SOURCE_DIR}/version.hpp.in
  ${PROJECT_BINARY_DIR}/generated/prism/version.hpp
  @ONLY
)

target_include_directories(prism_core PUBLIC
  ${PROJECT_SOURCE_DIR}/src
  ${PROJECT_BINARY_DIR}/generated
)

target_link_libraries(prism_core
  PUBLIC
    fmt::fmt
    Threads::Threads
  PRIVATE
    prism_warnings
)

# Paged PTE reads, atomic A/D CAS updates, and RV64A AMO/LR/SC helpers use
# `std::atomic_ref<uint32_t/uint64_t>` over `uint8_t`-backed guest DRAM.
target_compile_options(prism_core PRIVATE -fno-strict-aliasing)
