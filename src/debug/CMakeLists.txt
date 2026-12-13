# =============================================================================
# src/debug/CMakeLists.txt — Layer 1 Disassembler & GDB RSP Protocol Library
# =============================================================================
#
# Builds `prism_debug`: Capstone-backed RV64 and host (ARM64/x86_64)
# disassembler plus the GDB Remote Serial Protocol (RSP) stub and Target XML.
# =============================================================================

add_library(prism_debug STATIC
  disassembler.cpp
  gdb_rsp.cpp
  gdb_stub.cpp
  gdb_target_xml.cpp
)

target_link_libraries(prism_debug
  PUBLIC
    prism_core
  PRIVATE
    capstone::capstone
    prism_warnings
    spdlog::spdlog
)
