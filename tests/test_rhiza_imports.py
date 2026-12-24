# Copyright (c) 2025 Jebel Quant Research
# SPDX-License-Identifier: MIT
"""Every module of the package imports.

This file flows down via a SYNC action from the jebel-quant/rhiza repository
(https://github.com/jebel-quant/rhiza).

**Why it exists (#1904).** The test, typecheck and coverage gates all run in an
environment synced with every extra and every dependency group. A module that imports an
*optional* package when it loads therefore passes all of them, and fails for every user who
installs the plain package. cvxcla v3.0.0 shipped exactly that: ``certificate.py`` imported
scipy at module level, scipy was only an extra, ``__init__`` imported the module, and
``import cvxcla`` raised ``ModuleNotFoundError`` on a bare install -- with CI green and
coverage at 100%. ``deptry`` does not catch it either: it counts a package in an extra as
declared.

This test imports each module on its own, so it also reaches the ones ``__init__`` never
imports. In the full suite it proves little, because everything is installed. Its job is in
``test-minimal``, which runs it in an environment holding only the core dependencies plus
pytest. There a module-level import of an optional package fails here, naming the module.

**What it walks.** The packages under the source folder: ``[tool.rhiza-task]
source-folder`` in ``pyproject.toml`` (or ``rhiza.toml``), ``src`` by default. A source
folder with an ``__init__.py`` of its own is itself the package, otherwise each
subdirectory with one is. Modules are found on disk, never by importing, so collection
cannot fail for the reason the test exists to report. ``__main__`` modules are left out:
importing one runs the program.

A project with no package there (a virtual project, a scripts folder) has nothing to
import, and the test skips.

Deliberately self-contained, for the same reason as ``test_rhiza_packaging.py``: it lives
in *your* ``tests/`` and must run with nothing but pytest installed.
"""

from __future__ import annotations

import importlib
import os
import tomllib
from pathlib import Path

import pytest

# `.absolute()`, never `.resolve()`: in rhiza's own repository this file is a symlink into
# `bundles/python-core/tests/`. See `test_rhiza_packaging.py` for the trap.
_ROOT = Path(__file__).absolute().parent.parent

_DEFAULT_SOURCE_FOLDER = "src"


def _source_folder() -> Path:
    """Return the configured source folder, as rhiza-task resolves it.

    The same precedence rhiza-task applies: ``RHIZA_SOURCE_FOLDER`` in the environment,
    then ``[tool.rhiza-task]`` in ``pyproject.toml``, then ``rhiza.toml`` (its
    ``[tool.rhiza-task]`` table or its top level), then ``src``.

    Returns:
        The source folder's path under the project root.
    """
    if folder := os.environ.get("RHIZA_SOURCE_FOLDER", "").strip():
        return _ROOT / folder
    for name in ("pyproject.toml", "rhiza.toml"):
        config = _ROOT / name
        if not config.is_file():
            continue
        with config.open("rb") as handle:
            data = tomllib.load(handle)
        table = data.get("tool", {}).get("rhiza-task")
        if table is None and name == "rhiza.toml":
            table = data
        if not isinstance(table, dict):
            continue
        folder = table.get("source-folder", table.get("source_folder"))
        if isinstance(folder, str) and folder.strip():
            return _ROOT / folder
    return _ROOT / _DEFAULT_SOURCE_FOLDER


def _packages(source: Path) -> list[Path]:
    """Return the package directories the source folder holds.

    Args:
        source: The source folder.

    Returns:
        The source folder itself when it is a package, else its package subdirectories.
    """
    if not source.is_dir():
        return []
    if (source / "__init__.py").is_file():
        return [source]
    return sorted(child for child in source.iterdir() if (child / "__init__.py").is_file())


def _modules() -> list[str]:
    """Return the dotted name of every module in every package, found on disk.

    Returns:
        Module names, sorted, without ``__main__`` modules.
    """
    names: set[str] = set()
    for package in _packages(_source_folder()):
        for path in package.rglob("*.py"):
            relative = path.relative_to(package.parent).with_suffix("")
            parts = relative.parts
            # A directory without __init__.py is not part of the package's import tree.
            if any(not (package.parent.joinpath(*parts[:i]) / "__init__.py").is_file() for i in range(1, len(parts))):
                continue
            if parts[-1] == "__main__":
                continue
            if parts[-1] == "__init__":
                parts = parts[:-1]
            names.add(".".join(parts))
    return sorted(names)


_MODULES = _modules()


@pytest.mark.parametrize("module", _MODULES or [pytest.param(None, marks=pytest.mark.skip(reason="no package found"))])
def test_the_module_imports(module: str) -> None:
    """The module loads without any package the project does not require.

    Args:
        module: The module's dotted name.
    """
    try:
        importlib.import_module(module)
    except ModuleNotFoundError as error:
        pytest.fail(
            f"`import {module}` needs {error.name!r}, which is not installed. If {error.name!r} "
            f"is an optional extra or a dependency group, import it inside the function that "
            f"uses it instead of at module level, or make it a required dependency.",
        )
