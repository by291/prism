# =============================================================================
# src/core/CMakeLists.txt — Layer 0 Core CPU, MMU, and Runtime Library
# =============================================================================
#
# Builds `prism_core`: fundamental types/contracts, RV64 architectural state
# (CSR, PMP, Sdtrig, traps), physical AddressSpace + Sv39/48/57 MMU + SoftTLB,
# and C-ABI runtime/SoftFloat helpers.
# =============================================================================

add_library(prism_core STATIC
  # Base contracts and OS entropy utilities.
  host_entropy.cpp

  # RV64 architectural CPU state, CSRs, ISA configuration, PMP, traps, triggers.
  cpu/csr.cpp
  cpu/isa_config.cpp
  cpu/pmp_unit.cpp
  cpu/trap.cpp
  cpu/trigger_unit.cpp

  # Physical address space, Sv39/Sv48/Sv57 page-table walker, and SoftTLB.
  mmu/address_space.cpp
  mmu/guest_memory_inspector.cpp
  mmu/mmu.cpp
  mmu/page_table_walker.cpp
  mmu/soft_tlb.cpp

  # C-ABI slow-path runtime helpers and SoftFloat-3 RV64FD arithmetic.
  runtime/fp_helpers.cpp
  runtime/runtime_helpers.cpp
)

target_include_directories(prism_core PUBLIC
  ${PROJECT_SOURCE_DIR}/src
)

target_link_libraries(prism_core
  PUBLIC
    fmt::fmt
    Threads::Threads
  PRIVATE
    berkeley-softfloat-riscv::softfloat
    prism_warnings
)

# Paged PTE reads, atomic A/D CAS updates, and RV64A AMO/LR/SC helpers use
# `std::atomic_ref<uint32_t/uint64_t>` over `uint8_t`-backed guest DRAM.
target_compile_options(prism_core PRIVATE -fno-strict-aliasing)
