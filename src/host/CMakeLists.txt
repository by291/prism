# =============================================================================
# src/host/CMakeLists.txt — Layer 1 Unified Host I/O & Platform Backends
# =============================================================================
#
# Builds `prism_host`: portable `libuv` event loop, sandboxed FUSE v7.31 + DAX
# filesystem server, rootless `libslirp` user-mode networking, RFB 3.8 (VNC)
# display server, and host audio output (CoreAudio / paced null / WAV).
# All third-party C/OS libraries remain strictly `PRIVATE` behind pImpl headers.
# =============================================================================

set(PRISM_HOST_EXTRA_LIBS)
set(PRISM_HOST_EXTRA_SOURCES)
set(PRISM_HOST_EXTRA_DEFS)
if(APPLE)
  find_library(PRISM_AUDIOTOOLBOX_FRAMEWORK AudioToolbox REQUIRED)
  list(APPEND PRISM_HOST_EXTRA_LIBS ${PRISM_AUDIOTOOLBOX_FRAMEWORK})
endif()

if(PRISM_ENABLE_HVF)
  find_library(PRISM_HYPERVISOR_FRAMEWORK Hypervisor REQUIRED)
  list(APPEND PRISM_HOST_EXTRA_LIBS ${PRISM_HYPERVISOR_FRAMEWORK})
  list(APPEND PRISM_HOST_EXTRA_SOURCES
    virt/hvf/hvf_vm.cpp
    virt/hvf/hvf_vcpu.cpp
  )
  list(APPEND PRISM_HOST_EXTRA_DEFS PRISM_ENABLE_HVF=1)
endif()

if(PRISM_ENABLE_KVM)
  list(APPEND PRISM_HOST_EXTRA_SOURCES
    virt/kvm/kvm_vm.cpp
    virt/kvm/kvm_vcpu.cpp
  )
  list(APPEND PRISM_HOST_EXTRA_DEFS PRISM_ENABLE_KVM=1)
endif()

add_library(prism_host STATIC
  # Cross-platform `libuv`-backed async host I/O event loop.
  io/io_event_loop.cpp

  # Sandboxed FUSE v7.31 server, host DAX mmap window, and `--share` parser.
  fs/dax_window.cpp
  fs/fuse_codec.cpp
  fs/fuse_handle_table.cpp
  fs/fuse_ops_io.cpp
  fs/fuse_ops_meta.cpp
  fs/fuse_server.cpp
  fs/sandbox_inode_table.cpp
  fs/share_config.cpp

  # Rootless user-mode IPv4 NAT, DHCP, DNS, and TCP `hostfwd` (`libslirp`).
  net/net_config.cpp
  net/user_net_backend.cpp

  # RFB 3.8 (VNC) display server, DES auth, keymap, and CLI parser.
  display/vnc_auth.cpp
  display/vnc_config.cpp
  display/vnc_keymap.cpp
  display/vnc_protocol.cpp
  display/vnc_server.cpp

  # Host audio backend (macOS CoreAudio, paced null, WAV capture) and parser.
  audio/audio_config.cpp
  audio/coreaudio_backend.cpp
  audio/host_audio_backend.cpp
  audio/wav_audio_backend.cpp

  # Platform-neutral host hypervisor contracts and optional native backend.
  virt/hypervisor.cpp
  ${PRISM_HOST_EXTRA_SOURCES}
)

target_compile_definitions(prism_host
  PRIVATE
    ${PRISM_HOST_EXTRA_DEFS}
)

target_link_libraries(prism_host
  PUBLIC
    prism_core
    unordered_dense::unordered_dense
  PRIVATE
    PkgConfig::SLIRP
    prism_libuv
    prism_warnings
    ${PRISM_HOST_EXTRA_LIBS}
)

# `DaxWindow` uses `std::atomic_ref<uint16_t/uint32_t/uint64_t>` over
# `uint8_t`-backed `MAP_SHARED` host memory windows.
set_source_files_properties(fs/dax_window.cpp
  PROPERTIES COMPILE_OPTIONS "-fno-strict-aliasing"
)
