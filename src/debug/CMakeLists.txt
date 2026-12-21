# =============================================================================
# src/debug/CMakeLists.txt — Layer 1 Disassembler & GDB RSP Protocol Library
# =============================================================================
#
# Builds `prism_debug`: arch-neutral Capstone-backed multi-arch disassembler
# plus the GDB Remote Serial Protocol (RSP) codec and stub server.
# =============================================================================

add_library(prism_debug STATIC
  disassembler.cpp
  gdb_rsp.cpp
  gdb_stub.cpp
)

target_link_libraries(prism_debug
  PUBLIC
    prism_core
  PRIVATE
    capstone::capstone
    prism_warnings
    spdlog::spdlog
)
