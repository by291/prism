# Building, Running Linux & CLI Usage Guide

This guide covers building `prism`, running local static checks, booting upstream Alpine/Debian Linux 6.12 LTS (`riscv64`, `aarch64`, and `x86_64`), running head-to-head QEMU benchmarks, and invoking the `prism` CLI directly for bare-metal ELFs, Linux kernels, and GDB debugging.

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

# Run all layered CTest binaries (639 unit & IR-vs-JIT differential tests)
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

### RISC-V (`riscv64`), ARM64 (`aarch64`) & `x86_64` Quick Runs

```bash
# RISC-V: fetch upstream Alpine Linux 6.12 LTS + BusyBox initramfs + ext4 disk into tmp/linux/
./scripts/linux.py fetch
./scripts/linux.py run --smp 3 --share ./src:src:ro --hostfwd tcp::8080-:80 --stats

# ARM64: fetch Alpine Linux 6.12 LTS aarch64 into tmp/linux-arm64/
./scripts/linux.py fetch --arch aarch64
./scripts/linux.py run --arch aarch64 --smp 4 --stats                 # JIT
./scripts/linux.py run --arch aarch64 --exec hvf --smp 4 --stats      # macOS Apple Silicon HVF
./scripts/linux.py run --arch aarch64 --exec kvm --smp 4 --stats      # Linux ARM64 /dev/kvm

# x86_64 (Q35): fetch Alpine Linux 6.12 LTS x86_64 bzImage into tmp/linux-x86_64/
./scripts/linux.py fetch --arch x86_64
./scripts/linux.py run --arch x86_64 --smp 4 --share ./src:src:ro --hostfwd tcp::8080-:80 --stats
```

### `x86_64` Q35 Platform Notes (`--arch x86_64 -M q35`)

- **Direct 64-bit Boot (No `--bios`):** `q35` auto-detects bare-metal `EM_X86_64` ELF64 executables or 64-bit Linux `bzImage` kernels (`HdrS` protocol `>= 2.08`), synthesizing 4-level identity page tables, a 64-bit boot GDT, static ACPI v2/v6 tables (`RSDP`/`XSDT`/`FADT`/`MADT`/`MCFG`/`DSDT`), and Linux `boot_params` (carrying `--cmdline` and E820 RAM map) before jumping directly to 64-bit entry (`startup_64`).
- **PCIe-Only VirtIO 1.2:** All 8 VirtIO device classes (`blk`, `rng`, `console`, `net`, `fs` with PCI BAR4 DAX, `gpu`, `input`, `snd`) attach exclusively via PCIe ECAM + MSI-X (`--virtio-transport mmio` is rejected on `q35`).
- **Poweroff & Warm Reboot:** ACPI S5 writes to `PM1a_CNT` (`0x0604`) exit cleanly with status `0`; ICH9 `0x0CF9` resets perform a full warm reboot (or exit cleanly with status `0` when `--no-reboot` is passed).

### Additional Platforms & Modes

```bash
# SiFive HiFive Unleashed (FU540): heterogeneous 3-hart Linux (/dev/ttySIF0, GEM eth0, SD, SPI NOR, PWM)
./scripts/linux.py fetch --sifive
./scripts/linux.py run --machine sifive_u --smp 3 --hostfwd tcp::8080-:80

# RISC-V AIA (APLIC + IMSIC) with per-queue VirtIO-PCI MSI-X (check: cat /proc/interrupts)
./scripts/linux.py run --smp 2 --aia aplic-imsic

# Persistent CLI Alpine ext4 rootfs (supports --arch riscv64|aarch64|x86_64)
./scripts/linux.py fetch --rootfs
./scripts/linux.py run --rootfs --smp 3
./scripts/linux.py fetch --arch x86_64 --rootfs
./scripts/linux.py run --arch x86_64 --rootfs --smp 4

# Standalone graphical Alpine X11/JWM desktop over VNC (enables --audio auto; supports --arch riscv64|aarch64|x86_64)
./scripts/linux.py fetch --desktop
./scripts/linux.py run --desktop --vnc 5900,password=prism --display 1024x768
./scripts/linux.py fetch --arch x86_64 --desktop
./scripts/linux.py run --arch x86_64 --desktop --vnc 5900,password=prism --display 1024x768
# Connect on macOS Screen Sharing: open vnc://:prism@127.0.0.1:5900
# Test audio inside the desktop terminal: speaker-test -t sine -f 440 -l 1
```

### Head-to-Head Benchmarks vs. QEMU

```bash
./scripts/linux.py bench --arch riscv64 --runs 3                      # RV64 JIT vs QEMU TCG
./scripts/linux.py bench --arch aarch64 --runs 3                      # ARM64 JIT vs QEMU TCG
./scripts/linux.py bench --arch x86_64 --runs 3                       # x86_64 JIT vs QEMU TCG
./scripts/linux.py bench --arch aarch64 --exec hvf --runs 3           # macOS HVF vs QEMU -accel hvf
./scripts/linux.py bench --arch aarch64 --exec kvm --runs 3           # Linux KVM vs QEMU -accel kvm
```

### Interactive TTY Shortcuts

Inside interactive TTY mode:
- `Ctrl-A x`: exit immediately
- `Ctrl-A a`: send literal `0x01`
- `Ctrl-A h` / `Ctrl-A ?`: print help
- `poweroff -f` / `reboot -f`: clean guest shutdown or warm reboot (via OpenSBI SRST / PSCI / SiFive GPIO / Q35 ACPI S5 & `0x0CF9`)

---

## 3. Direct CLI & GDB Examples

```bash
# Print release version and exit 0 (outputs `prism 0.2.0`)
./build/prism --version   # or -V

# Run a bare-metal / riscv-tests ELF with HTIF exit detection (riscv64 only)
./build/prism --kernel path/to/rv64ui-p-add --htif --stats

# User-mode networking (`--net none|user`) with repeatable `--hostfwd <spec>`
# Passing `--hostfwd` implicitly enables `--net user` (cannot be combined with explicit `--net none`).
./build/prism --arch x86_64 -M q35 \
  --kernel tmp/linux-x86_64/Image --initrd tmp/linux-x86_64/initramfs.cpio.gz \
  --net user --hostfwd tcp::8080-:80 --hostfwd tcp:127.0.0.1:2222-:22 --ram-mb 256 --smp 2

# Direct x86_64 Q35 Linux 6.12 boot with VirtIO-blk, VirtIO-fs (BAR4 DAX), and SMP 4
./build/prism --arch x86_64 -M q35 \
  --kernel tmp/linux-x86_64/Image --initrd tmp/linux-x86_64/initramfs.cpio.gz \
  --cmdline "console=ttyS0 earlycon=uart,io,0x3f8" \
  --drive tmp/linux-x86_64/disk.ext4 --share ./src:src:ro --ram-mb 256 --smp 4 --stats

# Attach GDB on TCP port 1234 (pauses at entry; pass --gdb-nowait to run immediately)
./build/prism --bios fw_dynamic.bin --kernel Image --initrd initramfs.cpio.gz --smp 3 --gdb 1234
# In another terminal (RISC-V):
riscv64-elf-gdb -ex "target remote :1234"

# Attach GDB to a 2-CPU x86_64 Q35 Linux guest:
./build/prism --arch x86_64 -M q35 --kernel tmp/linux-x86_64/Image \
  --initrd tmp/linux-x86_64/initramfs.cpio.gz --ram-mb 256 --smp 2 --gdb 1234
# In another terminal (x86_64):
gdb -ex "target remote :1234"
```

Useful debugging & inspection flags:
- `--version` / `-V` (prints `prism 0.2.0` and exits `0`)
- `--net none|user` and repeatable `--hostfwd tcp:[bind_addr]:<host_port>-[guest_ip]:<guest_port>` (`--hostfwd` implicitly enables `--net user`; combining with explicit `--net none` or passing legacy inline `hostfwd=` inside `--net` is rejected)
- `--trace tb,trap,irq` (or `--trace all`)
- `--dump-ir`, `--dump-asm`
- `--stats`, `--inline-stats` (reports `guest_insns`, `wall_sec`, `mips`, `tbs_compiled`, `tlb_hits`, `tlb_misses`, `direct_chains_installed`, `indirect_cache_hits`, `code_cache_flushes`, `page_invalidations`, or hypervisor exit counters under HVF/KVM)
- `--dtb-dump <path>` (`riscv64` / `aarch64`)
- `--exec ir-interp`
