# Building, Running Linux & CLI Usage Guide

This guide covers building `prism`, running local static checks, booting upstream Alpine/Debian Linux 6.12 LTS (`riscv64` and `aarch64`), running head-to-head QEMU benchmarks, and invoking the `prism` CLI directly for bare-metal ELFs and GDB debugging.

For automated end-to-end `pytest` suites (`riscv-tests`, `xv6-riscv`, Linux, HVF, KVM, GDB), see [tests/system/README.md](../tests/system/README.md).

---

## 1. Prerequisites & Building

### Prerequisites

- C++20 compiler (Apple Clang, Clang, or GCC), CMake >= 3.24, Ninja, Python 3, `pkg-config`, and [vcpkg](https://github.com/microsoft/vcpkg) with `VCPKG_ROOT` set in your environment.
- All 11 dependencies are pinned via `vcpkg.json` (`asmjit`, `capstone`, `cli11`, `dtc`/`libfdt`, `elfio`, `fmt`, `gtest`, `libslirp`, `libuv`, `spdlog`, `unordered-dense`). Native OS integrations (`AudioToolbox.framework`, `Hypervisor.framework`, Linux `/dev/kvm`) require no extra packages.

### CMake Presets

```bash
# Configure & build (RelWithDebInfo)
cmake --preset default
cmake --build --preset default --parallel

# Run all 6 layered CTest binaries (478 unit & IR-vs-JIT differential tests)
ctest --preset default --output-on-failure -j 8
```

Available presets in `CMakePresets.json`:

| Preset | Build Directory | Configuration |
|---|---|---|
| `default` | `build/` | `RelWithDebInfo` (recommended for JIT/HVF/KVM performance) |
| `debug` | `build-debug/` | `Debug` |
| `asan-ubsan` | `build-asan/` | AddressSanitizer + UndefinedBehaviorSanitizer |
| `tsan` | `build-tsan/` | ThreadSanitizer |

### Local Static & Format Checks

Run from the repository root:

```bash
python3 scripts/check_include_dag.py --verbose
python3 scripts/gen_rv64_decoder.py --input src/jit/frontend/riscv/rv64_isa.def --validate-only
python3 scripts/gen_a64_decoder.py --input src/jit/frontend/aarch64/a64_isa.def --validate-only
python3 -m unittest discover -s tests/scripts -p 'test_*.py' -v
find src tests -type f \( -name '*.hpp' -o -name '*.cpp' \) -print0 | xargs -0 clang-format --dry-run --Werror
```

---

## 2. Interactive Linux 6.12 LTS (`scripts/linux.py`)

### RISC-V (`riscv64`) & ARM64 (`aarch64`) Quick Runs

```bash
# RISC-V: fetch upstream Alpine Linux 6.12 LTS + BusyBox initramfs + ext4 disk into tmp/linux/
./scripts/linux.py fetch
./scripts/linux.py run --smp 3 --share ./src:src:ro --hostfwd tcp::8080-:80 --stats

# ARM64: fetch Alpine Linux 6.12 LTS aarch64 into tmp/linux-arm64/
./scripts/linux.py fetch --arch aarch64
./scripts/linux.py run --arch aarch64 --smp 4 --stats                 # JIT
./scripts/linux.py run --arch aarch64 --exec hvf --smp 4 --stats      # macOS Apple Silicon HVF
./scripts/linux.py run --arch aarch64 --exec kvm --smp 4 --stats      # Linux ARM64 /dev/kvm
```

### Additional Platforms & Modes

```bash
# SiFive HiFive Unleashed (FU540): heterogeneous 3-hart Linux (/dev/ttySIF0, GEM eth0, SD, SPI NOR, PWM)
./scripts/linux.py fetch --sifive
./scripts/linux.py run --machine sifive_u --smp 3 --hostfwd tcp::8080-:80

# RISC-V AIA (APLIC + IMSIC) with per-queue VirtIO-PCI MSI-X (check: cat /proc/interrupts)
./scripts/linux.py run --smp 2 --aia aplic-imsic

# Persistent CLI Alpine ext4 rootfs
./scripts/linux.py fetch --rootfs
./scripts/linux.py run --rootfs --smp 3

# Standalone graphical Alpine X11/JWM desktop over VNC (enables --audio auto)
./scripts/linux.py fetch --desktop
./scripts/linux.py run --desktop --vnc 5900,password=prism --display 1024x768
# Connect on macOS Screen Sharing: open vnc://:prism@127.0.0.1:5900
# Test audio inside the desktop terminal: speaker-test -t sine -f 440 -l 1
```

### Head-to-Head Benchmarks vs. QEMU

```bash
./scripts/linux.py bench --arch riscv64 --runs 3                      # RV64 JIT vs QEMU TCG
./scripts/linux.py bench --arch aarch64 --runs 3                      # ARM64 JIT vs QEMU TCG
./scripts/linux.py bench --arch aarch64 --exec hvf --runs 3           # macOS HVF vs QEMU -accel hvf
./scripts/linux.py bench --arch aarch64 --exec kvm --runs 3           # Linux KVM vs QEMU -accel kvm
```

### Interactive TTY Shortcuts

Inside interactive TTY mode:
- `Ctrl-A x`: exit immediately
- `Ctrl-A a`: send literal `0x01`
- `Ctrl-A h` / `Ctrl-A ?`: print help
- `poweroff -f` / `reboot -f`: clean guest shutdown or warm reboot (via OpenSBI SRST / PSCI / SiFive GPIO)

---

## 3. Direct CLI & GDB Examples

```bash
# Run a bare-metal / riscv-tests ELF with HTIF exit detection
./build/prism --kernel path/to/rv64ui-p-add --htif --stats

# Attach GDB on TCP port 1234 (pauses at entry; pass --gdb-nowait to run immediately)
./build/prism --bios fw_dynamic.bin --kernel Image --initrd initramfs.cpio.gz --smp 3 --gdb 1234
# In another terminal:
riscv64-elf-gdb -ex "target remote :1234"
```

Useful debugging & inspection flags:
- `--trace tb,trap,irq` (or `--trace all`)
- `--dump-ir`, `--dump-asm`
- `--stats`, `--inline-stats`
- `--dtb-dump <path>`
- `--exec ir-interp`
