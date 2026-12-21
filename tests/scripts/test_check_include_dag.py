"""Unit tests for multi-arch DAG & intra-module isolation rules in check_include_dag.py."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parent.parent.parent / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import check_include_dag as dag  # noqa: E402


class MultiArchIncludeDagTest(unittest.TestCase):
    """Verify multi-arch isolation gates on synthetic `src/` trees."""

    def _run_on_tree(self, files: dict[str, str]) -> list[str]:
        with tempfile.TemporaryDirectory() as tmp:
            src_root = Path(tmp) / "src"
            for rel, content in files.items():
                path = src_root / rel
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(content, encoding="utf-8")
            violations, _, _, _, _ = dag.run_checks(src_root)
            return violations

    def test_valid_multi_arch_layout_passes(self) -> None:
        violations = self._run_on_tree(
            {
                "core/types.hpp": "#pragma once\n",
                "core/cpu/cpu_state.hpp": '#include "core/types.hpp"\n',
                "core/arch/riscv/csr.hpp": '#include "core/cpu/cpu_state.hpp"\n',
                "core/arch/aarch64/sysreg.hpp": '#include "core/cpu/cpu_state.hpp"\n',
                "jit/ir/ir_block.hpp": '#include "core/types.hpp"\n',
                "jit/backend/tb_cache.hpp": '#include "jit/ir/ir_block.hpp"\n',
                "jit/frontend/riscv/translator.hpp": (
                    '#include "core/arch/riscv/csr.hpp"\n'
                    '#include "jit/ir/ir_block.hpp"\n'
                ),
                "debug/gdb_stub.cpp": '#include "core/types.hpp"\n',
                "hw/intc/clint.hpp": '#include "core/types.hpp"\n',
                "machine/arch_cpu.hpp": '#include "core/cpu/cpu_state.hpp"\n',
                "machine/machine.cpp": '#include "machine/arch_cpu.hpp"\n',
                "machine/board_factory.cpp": (
                    '#include "core/arch/riscv/csr.hpp"\n'
                    '#include "machine/boards/virt/virt_board.hpp"\n'
                ),
                "machine/arch/riscv/riscv_cpu.cpp": (
                    '#include "core/arch/riscv/csr.hpp"\n'
                    '#include "jit/frontend/riscv/translator.hpp"\n'
                ),
                "machine/arch/riscv/riscv_gdb.cpp": '#include "core/arch/riscv/csr.hpp"\n',
                "machine/boards/virt/virt_board.hpp": '#include "hw/intc/clint.hpp"\n',
            }
        )
        self.assertEqual(violations, [])

    def test_forbids_generic_core_and_cross_arch_core_includes(self) -> None:
        violations = self._run_on_tree(
            {
                "core/cpu/cpu_state.hpp": '#include "core/arch/riscv/csr.hpp"\n',
                "core/arch/riscv/csr.hpp": "#pragma once\n",
                "core/arch/aarch64/sysreg.hpp": '#include "core/arch/riscv/csr.hpp"\n',
            }
        )
        self.assertEqual(len(violations), 2)
        self.assertTrue(any("forbidden core/ sub-layer include" in v for v in violations))
        self.assertTrue(any("core/arch/aarch64 -> core/arch/riscv" in v for v in violations))

    def test_forbids_jit_backend_and_cross_arch_frontend_leaks(self) -> None:
        violations = self._run_on_tree(
            {
                "core/arch/riscv/csr.hpp": "#pragma once\n",
                "jit/ir/ir_interpreter.cpp": '#include "core/arch/riscv/csr.hpp"\n',
                "jit/backend/arm64/arm64_backend.cpp": '#include "core/arch/riscv/csr.hpp"\n',
                "jit/frontend/riscv/translator.hpp": "#pragma once\n",
                "jit/frontend/aarch64/translator.cpp": (
                    '#include "jit/frontend/riscv/translator.hpp"\n'
                ),
            }
        )
        self.assertEqual(len(violations), 3)
        self.assertTrue(any("jit/ir/" in v for v in violations))
        self.assertTrue(any("jit/backend/" in v for v in violations))
        self.assertTrue(
            any("jit/frontend/aarch64 -> jit/frontend/riscv" in v for v in violations)
        )

    def test_forbids_debug_stub_arch_include(self) -> None:
        violations = self._run_on_tree(
            {
                "core/arch/riscv/csr.hpp": "#pragma once\n",
                "debug/gdb_stub.cpp": '#include "core/arch/riscv/csr.hpp"\n',
                "debug/gdb_target_xml.cpp": '#include "core/arch/riscv/csr.hpp"\n',
            }
        )
        self.assertEqual(len(violations), 2)
        self.assertTrue(all("arch-neutral debug/ file" in v for v in violations))

    def test_forbids_generic_machine_and_cross_arch_machine_includes(self) -> None:
        violations = self._run_on_tree(
            {
                "core/arch/riscv/csr.hpp": "#pragma once\n",
                "jit/frontend/riscv/translator.hpp": "#pragma once\n",
                "hw/intc/clint.hpp": "#pragma once\n",
                "machine/arch/riscv/riscv_cpu.hpp": "#pragma once\n",
                "machine/arch/aarch64/aarch64_cpu.cpp": (
                    '#include "machine/arch/riscv/riscv_cpu.hpp"\n'
                ),
                "machine/boards/virt/virt_board.hpp": "#pragma once\n",
                "machine/smp_coordinator.cpp": (
                    '#include "core/arch/riscv/csr.hpp"\n'
                    '#include "hw/intc/clint.hpp"\n'
                    '#include "machine/arch/riscv/riscv_cpu.hpp"\n'
                ),
                "machine/boot/boot_loader.cpp": (
                    '#include "jit/frontend/riscv/translator.hpp"\n'
                    '#include "machine/boards/virt/virt_board.hpp"\n'
                ),
            }
        )
        self.assertEqual(len(violations), 6)
        self.assertTrue(
            any("machine/arch/aarch64 -> machine/arch/riscv" in v for v in violations)
        )
        self.assertEqual(
            sum("arch-neutral machine/" in v for v in violations),
            5,
        )

    def test_forbids_x86_64_cross_arch_and_cross_board_includes(self) -> None:
        violations = self._run_on_tree(
            {
                "core/arch/aarch64/a64_defs.hpp": "#pragma once\n",
                "core/arch/x86_64/x86_defs.hpp": '#include "core/arch/aarch64/a64_defs.hpp"\n',
                "jit/frontend/riscv/translator.hpp": "#pragma once\n",
                "jit/frontend/x86_64/translator.cpp": (
                    '#include "jit/frontend/riscv/translator.hpp"\n'
                ),
                "machine/boards/virt/virt_board.hpp": "#pragma once\n",
                "machine/boards/x86_q35/q35_board.cpp": (
                    '#include "machine/boards/virt/virt_board.hpp"\n'
                ),
            }
        )
        self.assertEqual(len(violations), 3)
        self.assertTrue(any("core/arch/x86_64 -> core/arch/aarch64" in v for v in violations))
        self.assertTrue(
            any("jit/frontend/x86_64 -> jit/frontend/riscv" in v for v in violations)
        )
        self.assertTrue(any("boards/x86_q35 -> boards/virt" in v for v in violations))


if __name__ == "__main__":
    unittest.main()
