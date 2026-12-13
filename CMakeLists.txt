# =============================================================================
# CMakeLists.txt — `prism-rv` Top-Level Build Configuration
# =============================================================================
#
# Configures C++20 toolchain flags, validates pinned vcpkg dependencies,
# builds the 6 layered domain libraries under `src/`, links the `prism-rv`
# CLI executable, and registers the layered CTest suite under `tests/`.
# =============================================================================

cmake_minimum_required(VERSION 3.24)

project(prism-rv VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# -----------------------------------------------------------------------------
# Third-Party Dependencies (Provisioned via vcpkg Manifest Mode)
# -----------------------------------------------------------------------------

find_package(asmjit CONFIG REQUIRED)
find_package(berkeley-softfloat-riscv CONFIG REQUIRED)
find_package(capstone CONFIG REQUIRED)
find_package(CLI11 CONFIG REQUIRED)
find_package(elfio CONFIG REQUIRED)
find_package(fmt CONFIG REQUIRED)
find_package(GTest CONFIG REQUIRED)
find_package(libuv CONFIG REQUIRED)
find_package(PkgConfig REQUIRED)
find_package(Python3 COMPONENTS Interpreter REQUIRED)
find_package(spdlog CONFIG REQUIRED)
find_package(Threads REQUIRED)
find_package(unordered_dense CONFIG REQUIRED)

# Meson-based vcpkg ports (`libslirp` and `dtc`/`libfdt`) expose pkg-config metadata.
pkg_check_modules(SLIRP REQUIRED IMPORTED_TARGET slirp)
pkg_check_modules(FDT QUIET IMPORTED_TARGET libfdt)

# Normalize static vs. shared `libuv` target names behind one internal alias.
add_library(prism_libuv INTERFACE)
if(TARGET libuv::uv_a)
  target_link_libraries(prism_libuv INTERFACE libuv::uv_a)
elseif(TARGET libuv::uv)
  target_link_libraries(prism_libuv INTERFACE libuv::uv)
else()
  message(FATAL_ERROR "Expected libuv target 'libuv::uv_a' or 'libuv::uv' was not defined.")
endif()

# Expose `libfdt` uniformly whether resolved through pkg-config or raw header/lib lookup.
add_library(prism_libfdt INTERFACE)
if(TARGET PkgConfig::FDT)
  target_link_libraries(prism_libfdt INTERFACE PkgConfig::FDT)
else()
  find_path(PRISM_FDT_INCLUDE_DIR libfdt.h REQUIRED)
  find_library(PRISM_FDT_LIBRARY NAMES fdt REQUIRED)
  target_include_directories(prism_libfdt SYSTEM INTERFACE "${PRISM_FDT_INCLUDE_DIR}")
  target_link_libraries(prism_libfdt INTERFACE "${PRISM_FDT_LIBRARY}")
endif()

# Verify every imported vcpkg and wrapper target name at configure time so
# downstream modules fail fast rather than producing obscure linker errors.
foreach(_prism_dep IN ITEMS
    asmjit::asmjit
    berkeley-softfloat-riscv::softfloat
    capstone::capstone
    CLI11::CLI11
    elfio::elfio
    fmt::fmt
    GTest::gtest
    GTest::gtest_main
    PkgConfig::SLIRP
    prism_libfdt
    prism_libuv
    spdlog::spdlog
    unordered_dense::unordered_dense)
  if(NOT TARGET "${_prism_dep}")
    message(FATAL_ERROR "Expected vcpkg target '${_prism_dep}' was not defined.")
  endif()
endforeach()

# -----------------------------------------------------------------------------
# First-Party Compiler Warning Policy
# -----------------------------------------------------------------------------

# Opt-in strict mode used by CI to prevent new compiler warnings from entering `main`.
option(PRISM_WARNINGS_AS_ERRORS "Treat first-party compiler warnings as errors" OFF)

add_library(prism_warnings INTERFACE)
target_compile_options(prism_warnings INTERFACE
  -Wall
  -Wextra
  -Wpedantic
)
if(PRISM_WARNINGS_AS_ERRORS)
  target_compile_options(prism_warnings INTERFACE -Werror)
endif()

# -----------------------------------------------------------------------------
# Domain Libraries (6 Static Modules in 4 Layers) & Top-Level CLI Executable
# -----------------------------------------------------------------------------

add_subdirectory(src)

# Keep `prism-rv` at the top-level binary directory (`build/prism-rv`) to match
# `scripts/linux_tools/` and developer workflows.
add_executable(prism-rv
  src/main.cpp
)
target_link_libraries(prism-rv PRIVATE
  CLI11::CLI11
  prism_machine
  prism_warnings
)

# -----------------------------------------------------------------------------
# Layered Unit & Differential Test Suite
# -----------------------------------------------------------------------------

enable_testing()
add_subdirectory(tests)
