# prism — Multi-architecture (riscv64 / aarch64 / x86_64) full-system emulator & VMM
# Run `make help` for targets and configuration options.

.DEFAULT_GOAL := help

# ---------------------------------------------------------------------------
# Architecture & Build Preset Selection
# ---------------------------------------------------------------------------

HOST_UNAME_M := $(shell uname -m)
DEFAULT_ARCH := $(if $(filter arm64 aarch64,$(HOST_UNAME_M)),aarch64,$(if $(filter x86_64 amd64,$(HOST_UNAME_M)),x86_64,riscv64))
ARCH         ?= $(DEFAULT_ARCH)
override ARCH := $(strip $(ARCH))
ifeq ($(ARCH),arm64)
override ARCH := aarch64
else ifeq ($(ARCH),amd64)
override ARCH := x86_64
endif
ifeq ($(filter $(ARCH),riscv64 aarch64 x86_64),)
$(error Unsupported ARCH=$(ARCH); expected riscv64, aarch64 (arm64), or x86_64 (amd64))
endif

PRESET ?= default
ifeq ($(PRESET),default)
BUILD_DIR := build
else ifeq ($(PRESET),debug)
BUILD_DIR := build-debug
else ifeq ($(PRESET),asan-ubsan)
BUILD_DIR := build-asan
else ifeq ($(PRESET),tsan)
BUILD_DIR := build-tsan
else
$(error Unsupported PRESET=$(PRESET); expected default, debug, asan-ubsan, or tsan)
endif

PRISM_BIN := $(BUILD_DIR)/prism
JOBS      ?= $(shell nproc 2>/dev/null || sysctl -n hw.ncpu 2>/dev/null || echo 4)
PYTHON    ?= python3
PY        := $(PYTHON) -B
PYTEST    := $(if $(wildcard .venv/bin/pytest),.venv/bin/pytest,pytest)

# ---------------------------------------------------------------------------
# Runtime, Linux Guest & Benchmark Knobs
# ---------------------------------------------------------------------------

EXEC ?= auto
ifeq ($(filter $(EXEC),auto jit ir-interp hvf kvm),)
$(error Unsupported EXEC=$(EXEC); expected auto, jit, ir-interp, hvf, or kvm)
endif

MACHINE     ?=
SMP         ?= 2
RAM         ?=
ROOTFS      ?= 0
DESKTOP     ?= 0
SIFIVE      ?= 0
FORCE       ?= 0
QEMU        ?= 0
STATS       ?= 0
VNC         ?=
DISPLAY_RES ?=
AUDIO       ?=
SHARE       ?=
HOSTFWD     ?=
GDB          ?= 1234
RUNS         ?= 3
ONLY         ?=
PRISM_ONLY   ?= 0
SAVE         ?=
COMPARE      ?=
XV6_WORKLOAD ?= usertests-q
TEST_FILTER  ?=
PYTEST_ARGS  ?=
EXTRA_ARGS   ?=

FETCH_FLAGS = \
	--arch "$(ARCH)" \
	$(if $(filter 1,$(ROOTFS)),--rootfs,) \
	$(if $(filter 1,$(DESKTOP)),--desktop,) \
	$(if $(filter 1,$(SIFIVE)),--sifive,) \
	$(if $(filter 1,$(FORCE)),--force,)

RUN_FLAGS = \
	--arch "$(ARCH)" \
	--exec "$(EXEC)" \
	--smp "$(SMP)" \
	--fetch \
	$(if $(MACHINE),--machine "$(MACHINE)",) \
	$(if $(RAM),--ram-mb "$(RAM)",) \
	$(if $(filter 1,$(ROOTFS)),--rootfs,) \
	$(if $(filter 1,$(DESKTOP)),--desktop,) \
	$(if $(filter 1,$(QEMU)),--qemu,) \
	$(if $(filter 1,$(STATS)),--stats,) \
	$(if $(VNC),--vnc "$(VNC)",) \
	$(if $(DISPLAY_RES),--display "$(DISPLAY_RES)",) \
	$(if $(AUDIO),--audio "$(AUDIO)",) \
	$(foreach s,$(SHARE),--share "$(s)") \
	$(foreach f,$(HOSTFWD),--hostfwd "$(f)") \
	$(if $(EXTRA_ARGS),-- $(EXTRA_ARGS),)

BENCH_FLAGS = \
	--arch "$(ARCH)" \
	--exec "$(EXEC)" \
	--runs "$(RUNS)" \
	$(if $(ONLY),--only "$(ONLY)",) \
	$(if $(filter 1,$(PRISM_ONLY)),--prism-only,) \
	$(if $(SAVE),--save "$(SAVE)",) \
	$(if $(COMPARE),--compare "$(COMPARE)",)

BAREMETAL_BENCH_FLAGS = \
	$(if $(filter 1,$(PRISM_ONLY)),--prism-only,) \
	$(if $(SAVE),--save "$(SAVE)",) \
	$(if $(COMPARE),--compare "$(COMPARE)",)

RUN_DEPS := $(if $(filter 1,$(QEMU)),,build)

# ---------------------------------------------------------------------------
# Targets
# ---------------------------------------------------------------------------

.PHONY: help configure build test test-unit test-scripts test-system \
        check check-dag check-codegen check-hygiene check-format check-x86-backend \
        format fetch run gdb bench bench-compute bench-xv6 clean clean-all

help:
	@echo "prism build & guest workflow (default ARCH=$(DEFAULT_ARCH) from host $(HOST_UNAME_M), PRESET=$(PRESET), EXEC=$(EXEC))"
	@echo ""
	@echo "Build & Test:"
	@echo "  make build              Configure (if needed) and build prism ($(BUILD_DIR)/prism)"
	@echo "  make test               Build and run all CTest unit/diff tests + script unit tests"
	@echo "  make test-unit          Run CTest suite only (filter with TEST_FILTER=<regex>)"
	@echo "  make test-scripts       Run Python script unit tests under tests/scripts/"
	@echo "  make test-system        Run end-to-end pytest suites under tests/system/"
	@echo "  make check              Run all static gates (DAG, codegen, hygiene, format, x86 backend, scripts)"
	@echo "  make format             Format all C++ sources under src/ and tests/ with clang-format"
	@echo ""
	@echo "Linux Guest & Benchmarks:"
	@echo "  make fetch              Fetch/update Alpine Linux artifacts for ARCH=$(ARCH)"
	@echo "  make run                Build prism (unless QEMU=1), ensure artifacts, and boot interactive Linux"
	@echo "  make gdb                Boot Linux with GDB stub listening on :$(GDB)"
	@echo "  make bench              Run Linux 6.12 benchmarks (prism vs QEMU; SAVE/COMPARE supported)"
	@echo "  make bench-compute      Run freestanding RV64 compute_bench vs QEMU"
	@echo "  make bench-xv6          Run xv6-riscv benchmark vs QEMU (XV6_WORKLOAD=$(XV6_WORKLOAD))"
	@echo "  make clean              Remove current preset build directory ($(BUILD_DIR))"
	@echo "  make clean-all          Remove all preset build directories (build, build-debug, build-asan, build-tsan)"
	@echo ""
	@echo "Common options:"
	@echo "  ARCH=riscv64|aarch64|x86_64   Target guest ISA (default: $(DEFAULT_ARCH); aliases: arm64, amd64)"
	@echo "  PRESET=default|debug|asan-ubsan|tsan  CMake preset (default: default)"
	@echo "  EXEC=auto|jit|ir-interp|hvf|kvm       Execution backend (default: auto -> host HVF/KVM when supported)"
	@echo "  MACHINE=virt|sifive_u|q35     Override board (default: per-arch standard board)"
	@echo "  SMP=N / RAM=MiB               Guest vCPUs (default: 2) and RAM size"
	@echo "  ROOTFS=0|1 / DESKTOP=0|1      Boot or fetch persistent Alpine CLI / X11 desktop ext4 image"
	@echo "  SIFIVE=0|1 / FORCE=0|1        Include Debian sifive_u kernel / force fresh download & rebuild"
	@echo "  VNC=SPEC / DISPLAY_RES=WxH    Enable VNC server (e.g. 5900,password=prism) and GPU resolution"
	@echo "  SHARE='dir:tag:ro'            Host VirtIO-fs share specs (space-separated for multiple)"
	@echo "  HOSTFWD='tcp::8080-:80'       Host-to-guest TCP forward specs (space-separated for multiple)"
	@echo "  QEMU=0|1 / STATS=0|1          Run in upstream QEMU instead of prism / print --stats on exit"
	@echo "  SAVE=<name> / COMPARE=<name>  Save/compare benchmark JSON baseline under build/bench-baselines/"

configure:
	@if [ ! -f "$(BUILD_DIR)/CMakeCache.txt" ]; then \
		cmake --preset "$(PRESET)"; \
	fi

build: configure
	cmake --build --preset "$(PRESET)" -j "$(JOBS)"

test-unit:
	ctest --preset "$(PRESET)" --output-on-failure -j "$(JOBS)" \
		$(if $(TEST_FILTER),-R "$(TEST_FILTER)",)

test-scripts:
	$(PY) -m unittest discover -s tests/scripts -p 'test_*.py' -v

test: build test-unit test-scripts

test-system: build
	PRISM_BIN="$(abspath $(PRISM_BIN))" $(PYTEST) tests/system -v $(PYTEST_ARGS)

check-dag:
	$(PY) scripts/check_include_dag.py --verbose

check-codegen:
	$(PY) scripts/gen_rv64_decoder.py --input src/jit/frontend/riscv/rv64_isa.def --validate-only
	$(PY) scripts/gen_a64_decoder.py --input src/jit/frontend/aarch64/a64_isa.def --validate-only

check-hygiene:
	$(PY) scripts/check_hygiene.py --strict

check-format:
	find src tests -type f \( -name '*.hpp' -o -name '*.cpp' \) -print0 | xargs -0 clang-format --dry-run --Werror

check-x86-backend:
	@if [ "$(HOST_UNAME_M)" = "x86_64" ] || [ "$(HOST_UNAME_M)" = "amd64" ]; then \
		echo "[check-x86-backend] skipped (x86_64 backend compiled natively on $(HOST_UNAME_M))"; \
	else \
		inc_dir="$$(ls -d $(BUILD_DIR)/vcpkg_installed/*/include 2>/dev/null | head -n 1)"; \
		if [ -z "$$inc_dir" ]; then \
			echo "[check-x86-backend] skipped (run 'make configure' first to populate vcpkg headers)"; \
		else \
			echo "[check-x86-backend] syntax-checking src/jit/backend/x86_64/*.cpp using $$inc_dir"; \
			clang++ -fsyntax-only -DPRISM_HOST_X86_64=1 -std=c++20 -DASMJIT_STATIC \
				-Wall -Wextra -Wpedantic -Werror \
				-Isrc -isystem "$$inc_dir" \
				src/jit/backend/x86_64/x86_64_backend.cpp \
				src/jit/backend/x86_64/x86_64_folding.cpp \
				src/jit/backend/x86_64/x86_64_lower.cpp \
				src/jit/backend/x86_64/x86_64_lower_alu.cpp \
				src/jit/backend/x86_64/x86_64_stubs.cpp; \
		fi; \
	fi

check: check-dag check-codegen check-hygiene check-format check-x86-backend test-scripts

format:
	find src tests -type f \( -name '*.hpp' -o -name '*.cpp' \) -print0 | xargs -0 clang-format -i

fetch:
	PRISM_BIN="$(abspath $(PRISM_BIN))" $(PY) scripts/linux.py fetch $(FETCH_FLAGS)

run: $(RUN_DEPS)
	PRISM_BIN="$(abspath $(PRISM_BIN))" $(PY) scripts/linux.py run $(RUN_FLAGS)

gdb: $(RUN_DEPS)
	PRISM_BIN="$(abspath $(PRISM_BIN))" $(PY) scripts/linux.py run $(RUN_FLAGS) --gdb "$(GDB)"

bench: build
	PRISM_BIN="$(abspath $(PRISM_BIN))" $(PY) scripts/bench.py linux $(BENCH_FLAGS)

bench-compute: build
	PRISM_BIN="$(abspath $(PRISM_BIN))" $(PY) scripts/bench.py compute $(BAREMETAL_BENCH_FLAGS)

bench-xv6: build
	PRISM_BIN="$(abspath $(PRISM_BIN))" $(PY) scripts/bench.py xv6 \
		--workload "$(XV6_WORKLOAD)" --smp "$(SMP)" $(BAREMETAL_BENCH_FLAGS)

clean:
	rm -rf "$(BUILD_DIR)"

clean-all:
	rm -rf build build-debug build-asan build-tsan
