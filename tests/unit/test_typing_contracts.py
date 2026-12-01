"""Check static API declarations against the installed runtime's public signatures."""

from __future__ import annotations

import ast
import importlib
import inspect
import runpy
from collections.abc import Callable
from pathlib import Path
from typing import cast

import pytest

ROOT = Path(__file__).resolve().parents[2]


def _check_signature(declaration: ast.FunctionDef, actual: object) -> None:
    """Ensure the declared parameter subset is accepted by the real API."""
    assert callable(actual)
    parameters = inspect.signature(actual).parameters
    arguments = declaration.args
    names = {arg.arg for arg in (*arguments.posonlyargs, *arguments.args, *arguments.kwonlyargs)}
    assert names <= parameters.keys(), f"{declaration.name}: {names - parameters.keys()}"


@pytest.mark.parametrize("path", sorted((ROOT / "typings" / "sklearn").glob("*.pyi")))
def test_sklearn_stub_signature_subset(path: Path) -> None:
    """Fail if a scikit-learn upgrade invalidates any declared symbol or parameter."""
    name = "sklearn" if path.stem == "__init__" else f"sklearn.{path.stem}"
    module = importlib.import_module(name)
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for declaration in tree.body:
        if isinstance(declaration, ast.FunctionDef):
            _check_signature(declaration, getattr(module, declaration.name))
        elif isinstance(declaration, ast.ClassDef):
            actual = getattr(module, declaration.name)
            assert isinstance(actual, type)
            for method in declaration.body:
                if isinstance(method, ast.FunctionDef):
                    _check_signature(method, getattr(actual, method.name))


def test_dev_lock_guard_rejects_runtime_changes() -> None:
    """Check graph traversal and rejection of a changed runtime version."""
    # run_path loads only these repository-owned helper definitions, not main().
    helpers = runpy.run_path(str(ROOT / "scripts" / "refresh_dev_lock.py"))
    snapshot = cast(Callable[[bytes], dict[str, set[tuple[str, str]]]], helpers["runtime_snapshot"])
    compare = cast(
        Callable[[dict[str, set[tuple[str, str]]], dict[str, set[tuple[str, str]]]], None],
        helpers["compare_runtime"],
    )
    lock = (ROOT / "uv.lock").read_bytes()
    before = snapshot(lock)
    assert "pytest" not in before
    assert "pandas" in before
    compare(before, before)
    changed = {**before, "pandas": {("0.0.0", '{"registry": "https://pypi.org/simple"}')}}
    with pytest.raises(ValueError, match="pandas"):
        compare(before, changed)
