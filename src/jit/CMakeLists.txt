# =============================================================================
# src/jit/CMakeLists.txt — Layer 1 RV64 Translation & JIT Compiler Library
# =============================================================================
#
# Runs build-time ISA decoder/assembler codegen (`prism_isa_codegen`) and
# builds `prism_jit`, unifying the three stages of the execution compiler:
#   - `ir/`:       Flat SSA IR, verifier, optimizer, printer, and interpreter.
#   - `frontend/`: RVC expander, 32-bit decode tables, and extension translators.
#   - `backend/`:  Register allocator, W^X code cache, TB store, and ARM64/x86_64
#                  native lowering backends (`asmjit` kept strictly `PRIVATE`).
# =============================================================================

# -----------------------------------------------------------------------------
# Build-Time RV64 ISA Code Generation (`src/jit/frontend/riscv/rv64_isa.def`)
# -----------------------------------------------------------------------------

set(PRISM_ISA_DEF ${CMAKE_CURRENT_SOURCE_DIR}/frontend/riscv/rv64_isa.def)
set(PRISM_GEN_RV64_DECODER ${PROJECT_SOURCE_DIR}/scripts/gen_rv64_decoder.py)
set(PRISM_GENERATED_DIR ${PROJECT_BINARY_DIR}/generated)
set(PRISM_GEN_OPCODES_HPP ${PRISM_GENERATED_DIR}/jit/frontend/riscv/rv64_opcodes_gen.hpp)
set(PRISM_GEN_DECODE_TABLE_HPP ${PRISM_GENERATED_DIR}/jit/frontend/riscv/rv64_decode_table_gen.hpp)
set(PRISM_GEN_ASM_HPP ${PRISM_GENERATED_DIR}/tests/rv64_asm_gen.hpp)

add_custom_command(
  OUTPUT
    ${PRISM_GEN_OPCODES_HPP}
    ${PRISM_GEN_DECODE_TABLE_HPP}
    ${PRISM_GEN_ASM_HPP}
  COMMAND ${Python3_EXECUTABLE} ${PRISM_GEN_RV64_DECODER}
    --input ${PRISM_ISA_DEF}
    --out-opcodes ${PRISM_GEN_OPCODES_HPP}
    --out-table ${PRISM_GEN_DECODE_TABLE_HPP}
    --out-asm ${PRISM_GEN_ASM_HPP}
  DEPENDS
    ${PRISM_ISA_DEF}
    ${PRISM_GEN_RV64_DECODER}
  COMMENT "Generating RV64 ISA opcode, decode table, and test assembler headers"
  VERBATIM
)

add_custom_target(prism_generate_isa
  DEPENDS
    ${PRISM_GEN_OPCODES_HPP}
    ${PRISM_GEN_DECODE_TABLE_HPP}
    ${PRISM_GEN_ASM_HPP}
)

# -----------------------------------------------------------------------------
# Build-Time AArch64 (A64) ISA Code Generation (`a64_isa.def`)
# -----------------------------------------------------------------------------

set(PRISM_A64_ISA_DEF ${CMAKE_CURRENT_SOURCE_DIR}/frontend/aarch64/a64_isa.def)
set(PRISM_GEN_A64_DECODER ${PROJECT_SOURCE_DIR}/scripts/gen_a64_decoder.py)
set(PRISM_GEN_A64_OPCODES_HPP ${PRISM_GENERATED_DIR}/jit/frontend/aarch64/a64_opcodes_gen.hpp)
set(PRISM_GEN_A64_DECODE_TABLE_HPP
    ${PRISM_GENERATED_DIR}/jit/frontend/aarch64/a64_decode_table_gen.hpp)
set(PRISM_GEN_A64_ASM_HPP ${PRISM_GENERATED_DIR}/tests/a64_asm_gen.hpp)

add_custom_command(
  OUTPUT
    ${PRISM_GEN_A64_OPCODES_HPP}
    ${PRISM_GEN_A64_DECODE_TABLE_HPP}
    ${PRISM_GEN_A64_ASM_HPP}
  COMMAND ${Python3_EXECUTABLE} ${PRISM_GEN_A64_DECODER}
    --input ${PRISM_A64_ISA_DEF}
    --out-opcodes ${PRISM_GEN_A64_OPCODES_HPP}
    --out-table ${PRISM_GEN_A64_DECODE_TABLE_HPP}
    --out-asm ${PRISM_GEN_A64_ASM_HPP}
  DEPENDS
    ${PRISM_A64_ISA_DEF}
    ${PRISM_GEN_A64_DECODER}
  COMMENT "Generating AArch64 (A64) opcode, decode table, and test assembler headers"
  VERBATIM
)

add_custom_target(prism_generate_a64_isa
  DEPENDS
    ${PRISM_GEN_A64_OPCODES_HPP}
    ${PRISM_GEN_A64_DECODE_TABLE_HPP}
    ${PRISM_GEN_A64_ASM_HPP}
)

# Header-only INTERFACE target propagating the generated include root and
# build-order dependency to `prism_jit` and unit test binaries.
add_library(prism_isa_codegen INTERFACE)
add_dependencies(prism_isa_codegen prism_generate_isa prism_generate_a64_isa)
target_include_directories(prism_isa_codegen INTERFACE ${PRISM_GENERATED_DIR})

# -----------------------------------------------------------------------------
# Host OS W^X Memory & Host Architecture Backend Selection
# -----------------------------------------------------------------------------

set(PRISM_JIT_EXTRA_LIBS)
if(APPLE)
  set(PRISM_JIT_MEMORY_SRC backend/jit_memory_macos.cpp)
elseif(UNIX)
  set(PRISM_JIT_MEMORY_SRC backend/jit_memory_linux.cpp)
  include(CheckSymbolExists)
  check_symbol_exists(shm_open "sys/mman.h" PRISM_SHM_OPEN_IN_LIBC)
  if(NOT PRISM_SHM_OPEN_IN_LIBC)
    list(APPEND PRISM_JIT_EXTRA_LIBS rt)
  endif()
else()
  message(FATAL_ERROR "Unsupported host OS for prism_jit JitMemory implementation.")
endif()

string(TOLOWER "${CMAKE_SYSTEM_PROCESSOR}" _prism_host_arch)
if(_prism_host_arch MATCHES "^(arm64|aarch64)$")
  set(PRISM_HOST_ARCH_DEFINE PRISM_HOST_ARM64=1)
  set(PRISM_JIT_BACKEND_SRCS
    backend/arm64/arm64_backend.cpp
    backend/arm64/arm64_folding.cpp
    backend/arm64/arm64_lower.cpp
    backend/arm64/arm64_lower_alu.cpp
    backend/arm64/arm64_stubs.cpp
    backend/arm64/trampoline.cpp
  )
elseif(_prism_host_arch MATCHES "^(x86_64|amd64)$")
  set(PRISM_HOST_ARCH_DEFINE PRISM_HOST_X86_64=1)
  set(PRISM_JIT_BACKEND_SRCS
    backend/x86_64/trampoline.cpp
    backend/x86_64/x86_64_backend.cpp
    backend/x86_64/x86_64_folding.cpp
    backend/x86_64/x86_64_lower.cpp
    backend/x86_64/x86_64_lower_alu.cpp
    backend/x86_64/x86_64_stubs.cpp
  )
else()
  message(FATAL_ERROR "Unsupported host architecture '${CMAKE_SYSTEM_PROCESSOR}' for prism_jit.")
endif()

# -----------------------------------------------------------------------------
# `prism_jit` Static Library
# -----------------------------------------------------------------------------

add_library(prism_jit STATIC
  # Flat SSA IR, verifier, optimizer, printer, and reference interpreter.
  ir/ir_builder.cpp
  ir/ir_interpreter.cpp
  ir/ir_optimizer.cpp
  ir/ir_printer.cpp
  ir/ir_verifier.cpp

  # RV64 frontend: RVC expander, 32-bit decode table, and extension translators.
  frontend/riscv/decode_table.cpp
  frontend/riscv/rvc_decoder.cpp
  frontend/riscv/trans_priv.cpp
  frontend/riscv/trans_rva.cpp
  frontend/riscv/trans_rvb.cpp
  frontend/riscv/trans_rvd.cpp
  frontend/riscv/trans_rvf.cpp
  frontend/riscv/trans_rvi.cpp
  frontend/riscv/trans_rvm.cpp
  frontend/riscv/trans_zicsr.cpp
  frontend/riscv/translator.cpp

  # AArch64 (A64) frontend: declarative decoder and modular translators.
  frontend/aarch64/a64_decoder.cpp
  frontend/aarch64/a64_translator.cpp
  frontend/aarch64/trans_a64_branch.cpp
  frontend/aarch64/trans_a64_dp_imm.cpp
  frontend/aarch64/trans_a64_dp_reg.cpp
  frontend/aarch64/trans_a64_fp_simd.cpp
  frontend/aarch64/trans_a64_ldst.cpp
  frontend/aarch64/trans_a64_sys.cpp

  # x86_64 frontend: table-driven variable-length decoder and translators.
  frontend/x86_64/trans_x86_alu.cpp
  frontend/x86_64/trans_x86_ctrl.cpp
  frontend/x86_64/trans_x86_simd.cpp
  frontend/x86_64/trans_x86_sys.cpp
  frontend/x86_64/trans_x86_x87.cpp
  frontend/x86_64/x86_decode_tables.cpp
  frontend/x86_64/x86_decode_x87.cpp
  frontend/x86_64/x86_decoder.cpp
  frontend/x86_64/x86_flag_liveness.cpp
  frontend/x86_64/x86_translator.cpp

  # Host-independent JIT code cache, register allocator, TB store, and backend.
  backend/code_cache.cpp
  backend/folding.cpp
  backend/jit_backend.cpp
  backend/jit_target.cpp
  backend/jit_trampoline.cpp
  ${PRISM_JIT_MEMORY_SRC}
  backend/phys_tb_index.cpp
  backend/reg_alloc.cpp
  backend/shared_tb_store.cpp
  backend/tb_cache.cpp
  backend/trampoline_common.cpp
  ${PRISM_JIT_BACKEND_SRCS}
)

target_compile_definitions(prism_jit PUBLIC ${PRISM_HOST_ARCH_DEFINE})

target_link_libraries(prism_jit
  PUBLIC
    prism_core
    prism_isa_codegen
    unordered_dense::unordered_dense
  PRIVATE
    asmjit::asmjit
    prism_warnings
    ${PRISM_JIT_EXTRA_LIBS}
)

# Atomic 32-bit direct-jump patching (`CodeCache::PatchU32Atomic`) uses
# `std::atomic_ref<uint32_t>` over `uint8_t`-backed executable JIT memory.
target_compile_options(prism_jit PRIVATE -fno-strict-aliasing)
