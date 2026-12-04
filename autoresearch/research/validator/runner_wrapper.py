#!/usr/bin/env python3
"""
Sandboxed Python launcher invoked by `validate` inside macOS Seatbelt (`sandbox-exec`).

Installs a hard sys.meta_path import blocker for forbidden external Rydberg toolkits
(arc, pairinteraction, mqdtfit, rydcalc) before executing <candidate-dir>/solve.py.
"""

from __future__ import annotations

import importlib.abc
import os
import runpy
import sys
from pathlib import Path

FORBIDDEN_ROOTS = frozenset({
    "arc",
    "pairinteraction",
    "pairinteraction_gui",
    "mqdtfit",
    "rydcalc",
})


class ForbiddenImportBlocker(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        root = fullname.split(".")[0]
        if root in FORBIDDEN_ROOTS:
            raise ImportError(
                f"FORBIDDEN_IMPORT: candidate attempted to import banned external toolkit '{fullname}'"
            )
        return None


def main():
    if len(sys.argv) < 2:
        sys.stderr.write("Usage: runner_wrapper.py <solve.py> [args...]\n")
        sys.exit(2)

    solve_path = Path(sys.argv[1]).resolve()
    cand_dir = str(solve_path.parent)

    # Install blocker at front of sys.meta_path AND purge any preloaded modules
    sys.meta_path.insert(0, ForbiddenImportBlocker())
    for mod in list(sys.modules):
        if mod.split(".")[0] in FORBIDDEN_ROOTS:
            del sys.modules[mod]

    # Put candidate directory first on sys.path and set argv for solve.py
    sys.path.insert(0, cand_dir)
    sys.argv = [str(solve_path)] + sys.argv[2:]
    os.chdir(cand_dir)
    runpy.run_path(str(solve_path), run_name="__main__")


if __name__ == "__main__":
    main()
