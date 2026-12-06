#!/usr/bin/env python3
"""
Hardened sandboxed Python launcher invoked by `validate` inside macOS Seatbelt (`sandbox-exec`).

Enforces defense-in-depth inside the Python runtime:
  1. Hard sys.meta_path import blocker for forbidden external atomic-physics toolkits
     (arc, pairinteraction, mqdtfit, rydcalc, ampsci, fugu) and process-spawning modules
     (subprocess, multiprocessing, pty, pexpect).
  2. Removes os.system / os.popen / os.fork / os.posix_spawn / os.exec* / os.spawn*
     (backed additionally by OS-level Seatbelt `(deny process-fork)` and `(deny network*)`).
  3. Strips any vault-location environment variables before running candidate code.
"""

from __future__ import annotations

import importlib.abc
import os
import runpy
import sys
from pathlib import Path

FORBIDDEN_TOOLKITS = frozenset({
    "arc",
    "pairinteraction",
    "pairinteraction_gui",
    "mqdtfit",
    "rydcalc",
    "ampsci",
    "fugu",
})

FORBIDDEN_PROCESS_MODS = frozenset({
    "subprocess",
    "multiprocessing",
    "pty",
    "pexpect",
    "popen2",
})


class HardenedImportBlocker(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        root = fullname.split(".")[0]
        if root in FORBIDDEN_TOOLKITS:
            raise ImportError(
                f"FORBIDDEN_IMPORT: candidate attempted to import banned external toolkit '{fullname}'"
            )
        if root in FORBIDDEN_PROCESS_MODS:
            raise ImportError(
                f"FORBIDDEN_SUBPROCESS: candidate attempted to import process-spawning module '{fullname}'"
            )
        return None


def _disabled_proc_call(*_args, **_kwargs):
    raise PermissionError("FORBIDDEN_SUBPROCESS: process creation is blocked inside validator sandbox")


def main():
    if len(sys.argv) < 2:
        sys.stderr.write("Usage: runner_wrapper.py <solve.py> [args...]\n")
        sys.exit(2)

    solve_path = Path(sys.argv[1]).resolve()
    cand_dir = str(solve_path.parent)

    # Scrub any sensitive environment variables
    for k in list(os.environ):
        if "VAULT" in k.upper() or "VALIDATOR" in k.upper() or "HOLDOUT" in k.upper():
            os.environ.pop(k, None)

    # Preload standard scientific stack (numpy/scipy lazily inspect platform -> subprocess)
    # before locking down process-spawning hooks and installing the import blocker.
    import numpy  # noqa: F401
    import scipy.linalg  # noqa: F401
    import scipy.optimize  # noqa: F401

    # Install blocker at front of sys.meta_path and purge preloaded forbidden modules
    sys.meta_path.insert(0, HardenedImportBlocker())
    for mod in list(sys.modules):
        root = mod.split(".")[0]
        if root in FORBIDDEN_TOOLKITS or root in FORBIDDEN_PROCESS_MODS:
            del sys.modules[mod]

    # Disable direct OS process-spawning hooks inside Python
    for fn_name in (
        "system", "popen", "fork", "forkpty", "posix_spawn", "posix_spawnp",
        "execl", "execle", "execlp", "execlpe", "execv", "execve", "execvp", "execvpe",
        "spawnl", "spawnle", "spawnlp", "spawnlpe", "spawnv", "spawnve", "spawnvp", "spawnvpe",
    ):
        if hasattr(os, fn_name):
            setattr(os, fn_name, _disabled_proc_call)

    sys.path.insert(0, cand_dir)
    sys.argv = [str(solve_path)] + sys.argv[2:]
    os.chdir(cand_dir)
    runpy.run_path(str(solve_path), run_name="__main__")


if __name__ == "__main__":
    main()
