"""Packaging must expose what the project actually guarantees.

`benchmark/` is checked with `mypy --strict` and ships complete annotations,
but without a PEP 561 marker type checkers ignore all of it for anyone who
installs MemTuner as a library.
"""

from __future__ import annotations

import tomllib
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.unit
def test_py_typed_marker_exists() -> None:
    assert (REPO_ROOT / "benchmark" / "py.typed").is_file(), (
        "benchmark/py.typed is required for PEP 561 so downstream type checkers "
        "use the annotations this project already maintains"
    )


@pytest.mark.unit
def test_py_typed_is_declared_as_package_data() -> None:
    """A marker that is not packaged does nothing in an installed wheel."""
    config = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    package_data = config["tool"]["setuptools"]["package-data"]
    declared = [entry for patterns in package_data.values() for entry in patterns]

    assert any("py.typed" in entry for entry in declared), (
        f"py.typed must be listed in [tool.setuptools.package-data]; got {declared}"
    )
