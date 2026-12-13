# =============================================================================
# src/CMakeLists.txt — 6-Module / 4-Layer Library Topology
# =============================================================================
#
# Registers the 6 first-party static libraries in strict topological order
# matching `scripts/check_include_dag.py`:
#   - Layer 0: `prism_core`    (types/contracts, RV64 CPU, MMU, C-ABI runtime)
#   - Layer 1: `prism_jit`     (SSA IR, RV64 frontend + codegen, ARM64/x86_64 JIT)
#              `prism_host`    (libuv loop, FUSE/DAX fs, libslirp net, VNC, audio)
#              `prism_debug`   (Capstone disassembler, GDB RSP stub)
#   - Layer 2: `prism_hw`      (intc, PCIe ECAM, VirtIO, SiFive FU540, UART/RTC)
#   - Layer 3: `prism_machine` (Machine orchestration, boot/FDT, virt & sifive_u)
# =============================================================================

# Layer 0: Fundamental types, CPU state, MMU/SoftTLB, and C-ABI runtime helpers.
add_subdirectory(core)

# Layer 1: Independent foundational engines and host backends.
add_subdirectory(jit)
add_subdirectory(host)
add_subdirectory(debug)

# Layer 2: Emulated hardware peripherals and buses.
add_subdirectory(hw)

# Layer 3: Full-system virtual machine orchestration, boot loaders, and boards.
add_subdirectory(machine)
