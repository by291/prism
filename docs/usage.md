# Building, Running Linux & CLI Usage Guide

This guide covers building `prism`, running local static checks, booting upstream Alpine/Debian Linux 6.12 LTS (`riscv64`, `aarch64`, and `x86_64`), running head-to-head QEMU benchmarks, and invoking the `prism` CLI directly for bare-metal ELFs, Linux kernels, and GDB debugging.

For automated end-to-end `pytest` suites (`riscv-tests`, `xv6-riscv`, Linux, HVF, KVM, GDB), see [tests/system/README.md](../tests/system/README.md).

---

## 1. Prerequisites & Building

### Prerequisites

- C++20 compiler (Apple Clang, Clang, or GCC), CMake >= 3.24, Ninja, Python 3, `pkg-config`, and [vcpkg](https://github.com/microsoft/vcpkg) with `VCPKG_ROOT` set in your environment.
- All 11 dependencies are pinned via `vcpkg.json` (`asmjit`, `capstone`, `cli11`, `dtc`/`libfdt`, `elfio`, `fmt`, `gtest`, `libslirp`, `libuv`, `spdlog`, `unordered-dense`). Native OS integrations (`AudioToolbox.framework`, `Hypervisor.framework`, Linux `/dev/kvm`) require no extra packages.

### Top-Level `Makefile` & CMake Presets

The repository ships a unified multi-architecture `Makefile` (run `make help` for the complete list of targets and knobs). `ARCH` defaults to the host ISA (`aarch64` on Apple Silicon/ARM64, `x86_64` on x86_64, fallback `riscv64`; aliases `arm64` and `amd64` accepted), and `EXEC` defaults to `auto` (selecting host `hvf`/`kvm` on supported `aarch64` hosts and falling back to `jit`):

```bash
# Configure & build (default preset: RelWithDebInfo in build/)
make build                             # or: cmake --preset default && cmake --build --preset default --parallel
make build PRESET=asan-ubsan           # ASan + UBSan preset in build-asan/

# Run all layered CTest binaries (642 unit/diff tests) + Python script tests (69 tests)
make test
make test-unit TEST_FILTER=CliParse    # filter CTest subset
make test-system                       # run pytest end-to-end suites under tests/system/
```

Available presets in `CMakePresets.json`:

| Preset | Build Directory | Configuration |
|---|---|---|
| `default` | `build/` | `RelWithDebInfo` (recommended for JIT/HVF/KVM performance) |
| `debug` | `build-debug/` | `Debug` |
| `asan-ubsan` | `build-asan/` | AddressSanitizer + UndefinedBehaviorSanitizer |
| `tsan` | `build-tsan/` | ThreadSanitizer |

### Local Static & Format Checks

Run all architectural, codegen, hygiene, formatting, cross-host `x86_64` JIT backend syntax, and script unit checks in one command:

```bash
make check          # check-dag + check-codegen + check-hygiene + check-format + check-x86-backend + test-scripts
make format         # auto-format all C++ sources under src/ and tests/
```

Individual commands (also runnable directly):

```bash
python3 -B scripts/check_include_dag.py --verbose
python3 -B scripts/gen_rv64_decoder.py --input src/jit/frontend/riscv/rv64_isa.def --validate-only
python3 -B scripts/gen_a64_decoder.py --input src/jit/frontend/aarch64/a64_isa.def --validate-only
python3 -B scripts/check_hygiene.py --strict
python3 -B -m unittest discover -s tests/scripts -p 'test_*.py' -v
find src tests -type f \( -name '*.hpp' -o -name '*.cpp' \) -print0 | xargs -0 clang-format --dry-run --Werror
```

---

## 2. Interactive Linux 6.12 LTS (`Makefile` & `scripts/linux.py`)

Both `make fetch`/`make run`/`make bench` and `./scripts/linux.py` default `--arch` to the host ISA and `--exec` to `auto` (engaging host `hvf`/`kvm` on `aarch64` when supported, else `jit`). `fetch` verifies Alpine `minirootfs` SHA-256 checksums, extracts multi-stream APKs safely in pure Python with ELF64 `e_machine` verification, and records content-hash `.stamp` files so editing guest assets under `scripts/linux_assets/` automatically triggers an offline incremental rebuild.

### RISC-V (`riscv64`), ARM64 (`aarch64`) & `x86_64` Quick Runs

```bash
# Host ISA default (e.g. aarch64 + HVF on Apple Silicon; auto-builds prism and fetches artifacts)
make run STATS=1

# RISC-V: fetch & boot Alpine Linux 6.12 LTS into tmp/linux/
make run ARCH=riscv64 SMP=3 SHARE='./src:src:ro' HOSTFWD='tcp::8080-:80' STATS=1
# Equivalent direct script calls:
./scripts/linux.py fetch --arch riscv64
./scripts/linux.py run --arch riscv64 --smp 3 --share ./src:src:ro --hostfwd tcp::8080-:80 --stats

# ARM64: Alpine Linux 6.12 LTS aarch64 in tmp/linux-arm64/ (EXEC=auto picks HVF/KVM on arm64 hosts)
./scripts/linux.py fetch --arch aarch64
./scripts/linux.py run --arch aarch64 --smp 4 --stats                 # auto (HVF/KVM on arm64 host, else JIT)
./scripts/linux.py run --arch aarch64 --exec jit --smp 4 --stats      # force software JIT
./scripts/linux.py run --arch aarch64 --exec hvf --smp 4 --stats      # explicit macOS Apple Silicon HVF
./scripts/linux.py run --arch aarch64 --exec kvm --smp 4 --stats      # explicit Linux ARM64 /dev/kvm

# x86_64 (Q35): fetch Alpine Linux 6.12 LTS x86_64 bzImage into tmp/linux-x86_64/
make run ARCH=x86_64 SMP=4 SHARE='./src:src:ro' HOSTFWD='tcp::8080-:80' STATS=1
```

### `x86_64` Q35 Platform Notes (`--arch x86_64 -M q35`)

- **Direct 64-bit Boot (No `--bios`):** `q35` auto-detects bare-metal `EM_X86_64` ELF64 executables or 64-bit Linux `bzImage` kernels (`HdrS` protocol `>= 2.08`), synthesizing 4-level identity page tables, a 64-bit boot GDT, static ACPI v2/v6 tables (`RSDP`/`XSDT`/`FADT`/`MADT`/`MCFG`/`DSDT`), and Linux `boot_params` (carrying `--cmdline` and E820 RAM map) before jumping directly to 64-bit entry (`startup_64`).
- **PCIe-Only VirtIO 1.2:** All 8 VirtIO device classes (`blk`, `rng`, `console`, `net`, `fs` with PCI BAR4 DAX, `gpu`, `input`, `snd`) attach exclusively via PCIe ECAM + MSI-X (`--virtio-transport mmio` is rejected on `q35`).
- **Poweroff & Warm Reboot:** ACPI S5 writes to `PM1a_CNT` (`0x0604`) exit cleanly with status `0`; ICH9 `0x0CF9` resets perform a full warm reboot (or exit cleanly with status `0` when `--no-reboot` is passed).

### Additional Platforms & Modes

```bash
# SiFive HiFive Unleashed (FU540): heterogeneous 3-hart Linux (/dev/ttySIF0, GEM eth0, SD, SPI NOR, PWM)
make fetch ARCH=riscv64 SIFIVE=1
make run ARCH=riscv64 MACHINE=sifive_u SMP=3 HOSTFWD='tcp::8080-:80'

# RISC-V AIA (APLIC + IMSIC) with per-queue VirtIO-PCI MSI-X (check: cat /proc/interrupts)
./scripts/linux.py run --arch riscv64 --smp 2 --aia aplic-imsic

# Persistent CLI Alpine ext4 rootfs (supports ARCH=riscv64|aarch64|x86_64)
make run ARCH=riscv64 ROOTFS=1 SMP=3
make run ARCH=x86_64 ROOTFS=1 SMP=4

# Standalone graphical Alpine X11/JWM desktop over VNC (enables --audio auto; supports all 3 arches)
make run ARCH=riscv64 DESKTOP=1 VNC=5900,password=prism DISPLAY_RES=1024x768
make run ARCH=x86_64 DESKTOP=1 VNC=5900,password=prism DISPLAY_RES=1024x768
# Connect on macOS Screen Sharing: open vnc://:prism@127.0.0.1:5900
# Test audio inside the desktop terminal: speaker-test -t sine -f 440 -l 1
```

### Head-to-Head Benchmarks vs. QEMU (`scripts/bench.py`)

All benchmark suites (`linux`, `compute`, `xv6`, `elf`) live under `./scripts/bench.py` with JSON baseline persistence (`--save` / `--compare` under `build/bench-baselines/`):

```bash
make bench ARCH=riscv64 RUNS=3                        # RV64 JIT vs QEMU TCG
make bench ARCH=aarch64 EXEC=jit RUNS=3               # ARM64 JIT vs QEMU TCG
make bench ARCH=aarch64 EXEC=auto RUNS=3              # macOS HVF / Linux KVM vs QEMU -accel hvf/kvm
make bench ARCH=x86_64 RUNS=3 SAVE=x86-base           # save JSON baseline to build/bench-baselines/x86-base.json
make bench ARCH=x86_64 RUNS=3 COMPARE=x86-base        # diff current run against saved baseline
make bench-compute                                    # freestanding RV64 compute_bench vs QEMU
XV6_DIR=/tmp/prism-workloads/xv6-riscv make bench-xv6 # xv6-riscv benchmark vs QEMU (VirtIO-MMIO)
```

### Interactive TTY Shortcuts

Inside interactive TTY mode:
- `Ctrl-A x`: exit immediately
- `Ctrl-A a`: send literal `0x01`
- `Ctrl-A h` / `Ctrl-A ?`: print help
- `poweroff -f` / `reboot -f`: clean guest shutdown or warm reboot (via OpenSBI SRST / PSCI / SiFive GPIO / Q35 ACPI S5 & `0x0CF9`)

---

## 3. Direct CLI & GDB Examples

`--arch` is **required** on direct `prism` CLI invocations (`riscv64`, `aarch64`, or `x86_64`, plus aliases `arm64` and `amd64`). `--exec` defaults to deterministic `jit` and also accepts `auto` (selecting host `hvf`/`kvm` when available for `aarch64 virt` and no JIT-only flags are passed).

```bash
# Print release version and exit 0 (outputs `prism 0.2.0`)
./build/prism --version   # or -V

# Run a bare-metal / riscv-tests ELF with HTIF exit detection (riscv64 only)
./build/prism --arch riscv64 --kernel path/to/rv64ui-p-add --htif --stats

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
./build/prism --arch riscv64 --bios fw_dynamic.bin --kernel Image --initrd initramfs.cpio.gz --smp 3 --gdb 1234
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
- `--arch {riscv64|aarch64|x86_64}` (required; accepts `arm64` and `amd64` aliases)
- `--exec {jit|auto|ir-interp|hvf|kvm}` (default `jit`; `auto` prefers host HVF/KVM when supported and compatible)
- `--net none|user` and repeatable `--hostfwd tcp:[bind_addr]:<host_port>-[guest_ip]:<guest_port>` (`--hostfwd` implicitly enables `--net user`; combining with explicit `--net none` or passing legacy inline `hostfwd=` inside `--net` is rejected)
- `--trace tb,trap,irq` (or `--trace all`)
- `--dump-ir`, `--dump-asm`
- `--stats`, `--inline-stats` (reports `guest_insns`, `wall_sec`, `mips`, `tbs_compiled`, `tlb_hits`, `tlb_misses`, `direct_chains_installed`, `indirect_cache_hits`, `code_cache_flushes`, `page_invalidations`, or hypervisor exit counters under HVF/KVM)
- `--dtb-dump <path>` (`riscv64` / `aarch64`)
- `--exec ir-interp`
