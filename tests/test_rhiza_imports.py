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
folder with an ``__init__.py`` of its own is itself the package. Otherwise each subdirectory
holding a package at any depth is walked, so a namespace package (PEP 420), such as
``src/cvx/risk`` with no ``src/cvx/__init__.py``, is covered too (#1962). A source folder with
no ``__init__.py`` anywhere is walked for plain modules. Modules are found on disk, never by importing, so collection
cannot fail for the reason the test exists to report. ``__main__`` modules are left out:
importing one runs the program.

A project with no Python there has nothing to import, and the test skips. So does one without
a ``[build-system]`` and without a package: it installs nothing, so its files are scripts. In
any other project, Python in the source folder with no module found is a failure, because a
skip would pass ``test-minimal`` having checked nothing.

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


def _is_built() -> bool:
    """Report whether ``pyproject.toml`` declares a build system, so installing it installs code.

    Returns:
        True when there is a ``[build-system]`` table.
    """
    config = _ROOT / "pyproject.toml"
    if not config.is_file():
        return False
    with config.open("rb") as handle:
        return "build-system" in tomllib.load(handle)


def _roots(source: Path) -> list[Path]:
    """Return the directories to walk for modules.

    Args:
        source: The source folder.

    Returns:
        The source folder itself when it is a package, else its subdirectories that are or
        contain one. With no package at all, the source folder of a project that is built.
    """
    if not source.is_dir():
        return []
    if (source / "__init__.py").is_file():
        return [source]
    holders = sorted(child for child in source.iterdir() if any(child.rglob("__init__.py")))
    return holders or ([source] if _is_built() else [])


def _is_importable(base: Path, parts: tuple[str, ...]) -> bool:
    """Report whether the module at ``parts`` below ``base`` belongs to an import tree.

    Directories above the first package are namespace packages. Below a regular package, a
    directory without ``__init__.py`` holds data or templates, not modules.

    Args:
        base: The directory on the import path.
        parts: The module's path components, without the suffix.

    Returns:
        True when every component is an identifier and no package is interrupted.
    """
    if not all(part.isidentifier() for part in parts):
        return False
    regular = [(base.joinpath(*parts[:i]) / "__init__.py").is_file() for i in range(1, len(parts))]
    return regular == sorted(regular)


def _modules() -> list[str]:
    """Return the dotted name of every module under the source folder, found on disk.

    Returns:
        Module names, sorted, without ``__main__`` modules.
    """
    source = _source_folder()
    base = source.parent if (source / "__init__.py").is_file() else source
    names: set[str] = set()
    for root in _roots(source):
        for path in root.rglob("*.py"):
            parts = path.relative_to(base).with_suffix("").parts
            if parts[-1] == "__main__" or not _is_importable(base, parts):
                continue
            if parts[-1] == "__init__":
                parts = parts[:-1]
            names.add(".".join(parts))
    return sorted(names)


def _cases() -> list[object]:
    """Return one case per module, or a single one saying why there is none.

    Returns:
        The module names. Without any: ``None``, which fails the test when the project is
        built and its source folder holds Python, and is skipped otherwise.
    """
    if modules := _modules():
        return list(modules)
    if _is_built() and any(_source_folder().rglob("*.py")):
        return [None]
    return [pytest.param(None, marks=pytest.mark.skip(reason="no package found"))]


@pytest.mark.parametrize("module", _cases())
def test_the_module_imports(module: str | None) -> None:
    """The module loads without any package the project does not require.

    Args:
        module: The module's dotted name, or None when the source folder holds Python but no
            module was found in it.
    """
    if module is None:
        pytest.fail(
            f"{_source_folder().relative_to(_ROOT)}/ holds Python files but no importable module, so "
            f"nothing was checked. Check [tool.rhiza-task] source-folder and the file names.",
        )
    try:
        importlib.import_module(module)
    except ModuleNotFoundError as error:
        pytest.fail(
            f"`import {module}` needs {error.name!r}, which is not installed. If {error.name!r} "
            f"is an optional extra or a dependency group, import it inside the function that "
            f"uses it instead of at module level, or make it a required dependency.",
        )
