#!/usr/bin/env python3
"""Verify prism's 6-module / 4-layer src/ include DAG and hygiene rules.

Enforces four architectural invariants across every `.hpp` and `.cpp` under
`src/` (after comment and raw-string stripping that preserves exact line numbers):
  1. Top-level 4-layer library DAG + CLI entrypoint (`ALLOWED_EDGES`) with
     explicit registration of every top-level directory under `src/`.
  2. Intra-module layering & multi-arch isolation gates preventing internal rot
     inside consolidated libraries:
       - `core/`:    root -> `cpu/` -> `mmu/` -> `arch/<arch>/`; generic `core/`
                     never includes `core/arch/*`, and sibling `core/arch/<arch>/`
                     trees never include each other
       - `jit/`:     `ir/` <- `frontend/<arch>/` and `ir/` <- `backend/`
                     (disjoint); `jit/ir/` and `jit/backend/` never include
                     `core/arch/*`; sibling `jit/frontend/<arch>/` trees stay
                     isolated
       - `debug/`:   arch-neutral `debug/` (`disassembler`, `gdb_rsp`,
                     `gdb_stub`, `gdb_target`) never includes `core/arch/*`
                     (only `gdb_target_xml.*` may)
       - `hw/`:      may include `host/fs/*` and pure abstract host contracts
                     only (never concrete `host/io/`, `UserNetBackend`, `Vnc*`,
                     or `HostAudioBackend`)
       - `machine/`: generic `machine/*.{hpp,cpp}` (except `board_factory.cpp`)
                     and `machine/boot/*` never include `core/arch/*`,
                     `jit/frontend/*`, `hw/intc/*`, `machine/arch/*`, or
                     `machine/boards/*`; sibling `machine/arch/<arch>/` and
                     `machine/boards/<board>/` trees never include each other
  3. Kahn's topological sort acyclicity on both the policy and observed graphs.
  4. Third-party header containment: C/OS/logging headers stay out of `.hpp`
     files, and `asmjit/` stays inside `src/jit/backend/` `.cpp` files plus
     4 internal emitter/trampoline headers.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

# Strict top-level module allowlist (6 static library modules + CLI `.`).
# Every top-level directory under `src/` must be registered here.
ALLOWED_EDGES: dict[str, set[str]] = {
    # Layer 0: Core types/contracts, RV64 CPU state, MMU, and C-ABI runtime helpers.
    "core": set(),
    # Layer 1: Independent foundational subsystems depending only on `core`.
    "debug": {"core"},
    "host": {"core"},
    "jit": {"core"},
    # Layer 2: Emulated hardware peripherals & buses (`hw -> core, host`).
    "hw": {"core", "host"},
    # Layer 3: Full-system machine orchestration, boot/FDT, and boards.
    "machine": {"core", "debug", "host", "hw", "jit"},
    # Layer 4: Thin CLI11 entrypoint (`src/main.cpp`).
    ".": {"core", "host", "machine"},
}

# Allowed intra-module dependencies inside `src/core/`:
#   root (`""`) -> {}
#   `cpu`       -> {""}
#   `mmu`       -> {"", "cpu"}
#   `arch`      -> {"", "cpu", "mmu"}
CORE_SUB_ALLOWED: dict[str, set[str]] = {
    "": set(),
    "cpu": {""},
    "mmu": {"", "cpu"},
    "arch": {"", "cpu", "mmu"},
}

# Allowed intra-module dependencies inside `src/jit/`:
#   `ir`       -> {}
#   `frontend` -> {"ir"}
#   `backend`  -> {"ir"}
JIT_SUB_ALLOWED: dict[str, set[str]] = {
    "ir": set(),
    "frontend": {"ir"},
    "backend": {"ir"},
}

# Exact `host/` headers that `src/hw/` is allowed to include (in addition to
# `host/fs/*`, which backs `VirtioFsBackend` directly). All concrete host I/O
# implementations (`host/io/*`, `user_net_backend.hpp`, `vnc_*.hpp`,
# `host_audio_backend.hpp`) are strictly forbidden from `src/hw/`.
HW_ALLOWED_HOST_HEADERS = frozenset(
    {
        "host/audio/audio_backend.hpp",
        "host/display/display_backend.hpp",
        "host/net/net_backend.hpp",
    }
)

# Only these `debug/` files may include `core/arch/*` (for arch-specific GDB
# Target XML generation). All core RSP/stub/disassembler files stay arch-neutral.
DEBUG_ARCH_ALLOWED_FILES = frozenset(
    {
        "debug/gdb_target_xml.hpp",
        "debug/gdb_target_xml.cpp",
    }
)

# `machine/board_factory.cpp` is the sole composition root in top-level
# `src/machine/` allowed to dispatch to concrete boards and arch ISA validators.
MACHINE_GENERIC_ARCH_EXEMPT_FILES = frozenset({"machine/board_factory.cpp"})

# Forbidden include prefixes from arch-neutral `machine/*.{hpp,cpp}` (excluding
# `MACHINE_GENERIC_ARCH_EXEMPT_FILES`) and `machine/boot/*`.
MACHINE_GENERIC_FORBIDDEN_PREFIXES = (
    "core/arch/",
    "jit/frontend/",
    "hw/intc/",
    "machine/arch/",
    "machine/boards/",
)

# External C/logging headers forbidden in any `.hpp` under `src/`.
FORBIDDEN_PUBLIC_HEADERS = frozenset(
    {
        "uv.h",
        "libslirp.h",
        "slirp/libslirp.h",
        "glib.h",
        "libfdt.h",
        "linux/kvm.h",
        "asm/kvm.h",
    }
)
FORBIDDEN_PUBLIC_PREFIXES = ("spdlog/", "AudioToolbox/", "Hypervisor/")

# Only these internal JIT backend headers (plus `.cpp` files under
# `src/jit/backend/`) may pull in `asmjit/`; all public JIT headers and
# non-backend modules stay asmjit-free.
ALLOWED_ASMJIT_HEADERS = frozenset(
    {
        "jit/backend/jit_abi_offsets.hpp",
        "jit/backend/trampoline_common.hpp",
        "jit/backend/arm64/arm64_emitter.hpp",
        "jit/backend/x86_64/x86_64_emitter.hpp",
    }
)

SOURCE_EXTENSIONS = frozenset({".hpp", ".cpp"})

# Match raw/normal string & char literals alongside comments so comment markers
# inside literals (e.g. `"http://..."`) never mask real `#include` lines.
_CPP_LEXER_RE = re.compile(
    r'R"(?P<delim>[^ ()\\\t\r\n]{0,16})\([\s\S]*?\)(?P=delim)"'
    r'|"(?:\\.|[^"\\\n])*"'
    r"|'(?:\\.|[^'\\\n])*'"
    r"|(?P<comment>//(?:\\\r?\n|[^\n])*|/\*[\s\S]*?\*/)"
)
_INCLUDE_RE = re.compile(r'^\s*#\s*include\s*(?:"([^"]+)"|<([^>]+)>)')
_NON_NEWLINE_RE = re.compile(r"[^\n]")


def strip_cpp_comments(source: str) -> str:
    """Replace comments and raw string bodies with spaces, preserving `\\n`."""

    def _replace(match: re.Match[str]) -> str:
        text = match.group(0)
        if match.group("comment") is not None or text.startswith('R"'):
            return _NON_NEWLINE_RE.sub(" ", text)
        return text

    return _CPP_LEXER_RE.sub(_replace, source)


def extract_includes(source: str) -> list[tuple[int, str, bool, str]]:
    """Return `(line_no, normalized_target, is_quoted, raw_syntax)` entries."""
    includes: list[tuple[int, str, bool, str]] = []
    for line_no, line in enumerate(strip_cpp_comments(source).splitlines(), 1):
        match = _INCLUDE_RE.match(line)
        if not match:
            continue
        quoted, angled = match.group(1), match.group(2)
        if quoted is not None:
            includes.append((line_no, quoted.replace("\\", "/"), True, f'"{quoted}"'))
        else:
            includes.append((line_no, angled.replace("\\", "/"), False, f"<{angled}>"))
    return includes


def kahn_topological_sort(
    graph: dict[str, set[str]],
) -> tuple[list[list[str]], list[str]]:
    """Return `(layers, cycle_nodes)` via layer-by-layer Kahn's sort.

    `graph[m]` is the set of modules `m` depends on; dependencies appear in
    earlier layers than their dependents. `cycle_nodes` is empty iff acyclic.
    """
    nodes = set(graph).union(*graph.values())
    in_degree = {n: 0 for n in nodes}
    dependents: dict[str, set[str]] = {n: set() for n in nodes}

    for node, deps in graph.items():
        for dep in deps:
            in_degree[node] += 1
            dependents[dep].add(node)

    frontier = sorted(n for n, deg in in_degree.items() if deg == 0)
    layers: list[list[str]] = []
    visited = 0

    while frontier:
        layers.append(frontier)
        visited += len(frontier)
        next_ready: list[str] = []
        for node in frontier:
            for dep_of in sorted(dependents[node]):
                in_degree[dep_of] -= 1
                if in_degree[dep_of] == 0:
                    next_ready.append(dep_of)
        frontier = sorted(next_ready)

    if visited != len(nodes):
        return layers, sorted(n for n, deg in in_degree.items() if deg > 0)
    return layers, []


def resolve_quoted_target(
    file_path: Path, src_root: Path, target: str, known_modules: set[str]
) -> tuple[str | None, str | None]:
    """Resolve `(to_module, normalized_src_rel_path)` for a quoted `#include`."""
    # Resolve relative paths (`./`, `../`) so they cannot sidestep DAG checks.
    if target.startswith(("./", "../")) or target == "..":
        try:
            rel = (file_path.parent / target).resolve().relative_to(src_root)
        except ValueError:
            return None, None
        parts = rel.parts
        return (parts[0] if len(parts) >= 2 else "."), rel.as_posix()

    parts = target.split("/")
    if len(parts) >= 2 and parts[0] in known_modules:
        return parts[0], target
    return None, None


def _sub_bucket(rel_posix: str, module: str) -> str:
    """Return first subdirectory under `module/`, or `""` for root files."""
    rest = rel_posix[len(module) + 1 :]
    return rest.split("/", 1)[0] if "/" in rest else ""


def _nested_bucket(rel_posix: str, prefix: str) -> str | None:
    """Return the path segment immediately after `prefix` if nested beneath it."""
    if not rel_posix.startswith(prefix):
        return None
    rest = rel_posix[len(prefix) :]
    return rest.split("/", 1)[0] if "/" in rest else None


def check_intra_module_hygiene(
    display_path: str,
    rel_posix: str,
    from_dir: str,
    to_dir: str,
    target_rel: str,
    line_no: int,
    raw_syntax: str,
) -> list[str]:
    """Enforce intra-module layering, multi-arch isolation, and contract boundaries."""
    violations: list[str] = []

    # 1. `core/` internal hierarchy: root -> cpu -> mmu -> arch/<arch>/, plus
    #    sibling architecture isolation inside `core/arch/<arch>/`.
    if from_dir == "core" and to_dir == "core":
        from_sub = _sub_bucket(rel_posix, "core")
        to_sub = _sub_bucket(target_rel, "core")
        if from_sub != to_sub and from_sub in CORE_SUB_ALLOWED:
            if to_sub not in CORE_SUB_ALLOWED[from_sub]:
                allowed = ", ".join(sorted(CORE_SUB_ALLOWED[from_sub])) or "(none)"
                violations.append(
                    f"{display_path}:{line_no}: forbidden core/ sub-layer include "
                    f"{raw_syntax} (core/{from_sub or '<root>'} -> core/{to_sub or '<root>'}); "
                    f"allowed sub-layers: {allowed}"
                )
        from_arch = _nested_bucket(rel_posix, "core/arch/")
        to_arch = _nested_bucket(target_rel, "core/arch/")
        if from_arch is not None and to_arch is not None and from_arch != to_arch:
            violations.append(
                f"{display_path}:{line_no}: forbidden cross-arch include "
                f"{raw_syntax} (core/arch/{from_arch} -> core/arch/{to_arch})"
            )

    # 2. `jit/` internal pipeline (`ir` <- `frontend` and `ir` <- `backend`),
    #    sibling frontend arch isolation, and `jit/{ir,backend}/` arch neutrality.
    if from_dir == "jit":
        from_sub = _sub_bucket(rel_posix, "jit")
        if to_dir == "jit":
            to_sub = _sub_bucket(target_rel, "jit")
            if from_sub != to_sub and from_sub in JIT_SUB_ALLOWED:
                if to_sub not in JIT_SUB_ALLOWED[from_sub]:
                    allowed = ", ".join(sorted(JIT_SUB_ALLOWED[from_sub])) or "(none)"
                    violations.append(
                        f"{display_path}:{line_no}: forbidden jit/ pipeline include "
                        f"{raw_syntax} (jit/{from_sub} -> jit/{to_sub}); "
                        f"allowed sub-layers: {allowed}"
                    )
            from_arch = _nested_bucket(rel_posix, "jit/frontend/")
            to_arch = _nested_bucket(target_rel, "jit/frontend/")
            if from_arch is not None and to_arch is not None and from_arch != to_arch:
                violations.append(
                    f"{display_path}:{line_no}: forbidden cross-arch JIT frontend include "
                    f"{raw_syntax} (jit/frontend/{from_arch} -> jit/frontend/{to_arch})"
                )
        if from_sub in {"ir", "backend"} and target_rel.startswith("core/arch/"):
            violations.append(
                f"{display_path}:{line_no}: forbidden arch-specific include "
                f"{raw_syntax} from arch-neutral jit/{from_sub}/"
            )

    # 3. `debug/` arch neutrality: RSP, stub, disassembler, and `gdb_target.hpp`
    #    must not include `core/arch/*`; only `gdb_target_xml.*` may.
    if from_dir == "debug" and target_rel.startswith("core/arch/"):
        if rel_posix not in DEBUG_ARCH_ALLOWED_FILES:
            violations.append(
                f"{display_path}:{line_no}: forbidden arch-specific include "
                f"{raw_syntax} from arch-neutral debug/ file"
            )

    # 4. `hw/` -> `host/` contract boundary: only `host/fs/*` and pure abstract
    #    backend interfaces are permitted; concrete host implementations are not.
    if from_dir == "hw" and to_dir == "host":
        if not target_rel.startswith("host/fs/") and target_rel not in HW_ALLOWED_HOST_HEADERS:
            allowed = ", ".join(sorted(HW_ALLOWED_HOST_HEADERS))
            violations.append(
                f"{display_path}:{line_no}: forbidden concrete host include "
                f"{raw_syntax} from hw/; hw/ may only include host/fs/* or "
                f"abstract contracts ({allowed})"
            )

    # 5. `machine/` multi-arch & board isolation:
    #    - Generic `machine/*.{hpp,cpp}` (except `board_factory.cpp`) and
    #      `machine/boot/*` stay arch- and board-neutral.
    #    - Sibling `machine/arch/<arch>/` and `machine/boards/<board>/` trees
    #      never include each other.
    if from_dir == "machine":
        from_sub = _sub_bucket(rel_posix, "machine")
        is_generic_machine = (
            from_sub in {"", "boot"}
            and rel_posix not in MACHINE_GENERIC_ARCH_EXEMPT_FILES
        )
        if is_generic_machine and target_rel.startswith(MACHINE_GENERIC_FORBIDDEN_PREFIXES):
            violations.append(
                f"{display_path}:{line_no}: forbidden arch/board-specific include "
                f"{raw_syntax} from arch-neutral {rel_posix}"
            )

        if to_dir == "machine":
            from_arch = _nested_bucket(rel_posix, "machine/arch/")
            to_arch = _nested_bucket(target_rel, "machine/arch/")
            if from_arch is not None and to_arch is not None and from_arch != to_arch:
                violations.append(
                    f"{display_path}:{line_no}: forbidden cross-arch machine include "
                    f"{raw_syntax} (machine/arch/{from_arch} -> machine/arch/{to_arch})"
                )

            from_board = _nested_bucket(rel_posix, "machine/boards/")
            to_board = _nested_bucket(target_rel, "machine/boards/")
            if from_board is not None and to_board is not None and from_board != to_board:
                violations.append(
                    f"{display_path}:{line_no}: forbidden cross-board include "
                    f"{raw_syntax} (boards/{from_board} -> boards/{to_board})"
                )

    return violations


def check_third_party_hygiene(
    display_path: str,
    rel_posix: str,
    from_dir: str,
    suffix: str,
    line_no: int,
    target: str,
    raw_syntax: str,
) -> list[str]:
    """Enforce third-party header containment on both `<...>` and `"..."`."""
    violations: list[str] = []

    if suffix == ".hpp" and (
        target in FORBIDDEN_PUBLIC_HEADERS
        or target.startswith(FORBIDDEN_PUBLIC_PREFIXES)
    ):
        violations.append(
            f"{display_path}:{line_no}: forbidden third-party include "
            f"{raw_syntax} in header (.hpp); confine to .cpp files"
        )

    if target.startswith("asmjit/") or target == "asmjit.h":
        if from_dir != "jit" or not rel_posix.startswith("jit/backend/"):
            violations.append(
                f"{display_path}:{line_no}: forbidden asmjit include "
                f"{raw_syntax} outside src/jit/backend/"
            )
        elif suffix != ".cpp" and rel_posix not in ALLOWED_ASMJIT_HEADERS:
            allowed = ", ".join(sorted(ALLOWED_ASMJIT_HEADERS))
            violations.append(
                f"{display_path}:{line_no}: forbidden asmjit include "
                f"{raw_syntax} in public JIT header '{rel_posix}'; only .cpp "
                f"files and internal headers ({allowed}) may include asmjit"
            )

    return violations


def run_checks(
    src_root: Path, verbose: bool = False
) -> tuple[list[str], dict[str, set[str]], list[list[str]], int, int]:
    """Run all architectural gates against `src_root`."""
    violations: list[str] = []
    root = src_root.resolve()
    root_label = root.name

    policy_layers, policy_cycle = kahn_topological_sort(ALLOWED_EDGES)
    if policy_cycle:
        violations.append(
            f"{root_label}:0: ALLOWED_EDGES policy contains a cycle involving: "
            f"{', '.join(policy_cycle)}"
        )

    # Every non-hidden top-level directory under `src/` must be registered.
    discovered_dirs: set[str] = set()
    for entry in sorted(root.iterdir()):
        if entry.is_dir() and not entry.name.startswith("."):
            discovered_dirs.add(entry.name)
            if entry.name not in ALLOWED_EDGES:
                violations.append(
                    f"{root_label}/{entry.name}:1: unregistered top-level "
                    f"directory '{entry.name}' under {root_label}/; register "
                    f"it in ALLOWED_EDGES in scripts/check_include_dag.py"
                )

    known_modules = (set(ALLOWED_EDGES) - {"."}) | discovered_dirs
    observed_edges: dict[str, set[str]] = {
        m: set() for m in (set(ALLOWED_EDGES) | discovered_dirs)
    }

    source_files = sorted(
        p for p in root.rglob("*") if p.is_file() and p.suffix in SOURCE_EXTENSIONS
    )
    include_count = 0

    for file_path in source_files:
        rel_path = file_path.relative_to(root)
        rel_posix = rel_path.as_posix()
        display_path = f"{root_label}/{rel_posix}"
        from_dir = "." if len(rel_path.parts) == 1 else rel_path.parts[0]

        includes = extract_includes(file_path.read_text(encoding="utf-8"))
        include_count += len(includes)

        for line_no, target, is_quoted, raw_syntax in includes:
            violations.extend(
                check_third_party_hygiene(
                    display_path,
                    rel_posix,
                    from_dir,
                    file_path.suffix,
                    line_no,
                    target,
                    raw_syntax,
                )
            )

            if not is_quoted:
                continue

            to_dir, target_rel = resolve_quoted_target(
                file_path, root, target, known_modules
            )
            if to_dir is None or target_rel is None:
                continue

            violations.extend(
                check_intra_module_hygiene(
                    display_path,
                    rel_posix,
                    from_dir,
                    to_dir,
                    target_rel,
                    line_no,
                    raw_syntax,
                )
            )

            if to_dir == from_dir:
                continue

            observed_edges.setdefault(from_dir, set()).add(to_dir)
            if from_dir in ALLOWED_EDGES and to_dir not in ALLOWED_EDGES[from_dir]:
                allowed = ", ".join(sorted(ALLOWED_EDGES[from_dir])) or "(none)"
                violations.append(
                    f"{display_path}:{line_no}: forbidden include {raw_syntax} "
                    f"({from_dir} -> {to_dir}); allowed dependencies for "
                    f"'{from_dir}': {allowed}"
                )

    _, observed_cycle = kahn_topological_sort(observed_edges)
    if observed_cycle:
        violations.append(
            f"{root_label}:0: observed include graph contains a cycle "
            f"involving: {', '.join(observed_cycle)}"
        )

    if verbose and not violations:
        print(f"Include DAG & header hygiene OK ({root})\n")
        print("Verified 6-module topological order (Kahn's algorithm):")
        for idx, layer in enumerate(policy_layers):
            print(f"  Layer {idx}: {', '.join(layer)}")

        print("\nObserved cross-module edges:")
        total_edges = 0
        for module in (m for layer in policy_layers for m in layer):
            deps = sorted(observed_edges.get(module, set()))
            total_edges += len(deps)
            print(f"  {module:10s} -> {', '.join(deps) or '(none)'}")

        print(
            f"\nSummary: {len(source_files)} files scanned, "
            f"{include_count} #include directives checked, "
            f"{total_edges} cross-module DAG edges verified, 0 violations."
        )

    return violations, observed_edges, policy_layers, len(source_files), include_count


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Verify prism's 6-module src/ include DAG and header hygiene."
    )
    parser.add_argument(
        "--src-root",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "src",
        help="Path to the src/ directory to inspect (default: <repo>/src).",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Print verified topological order, observed edges, and counts.",
    )
    args = parser.parse_args(argv)

    if not args.src_root.is_dir():
        print(
            f"error: --src-root '{args.src_root}' is not an existing directory",
            file=sys.stderr,
        )
        return 2

    violations, _, _, _, _ = run_checks(args.src_root, verbose=args.verbose)
    if violations:
        for violation in violations:
            print(violation, file=sys.stderr)
        print(
            f"\nFound {len(violations)} include DAG / header hygiene violation(s).",
            file=sys.stderr,
        )
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
