"""The rules of this folder, checked."""

from __future__ import annotations

import ast
import json
from pathlib import Path

FOLDER = Path(__file__).parent
#: Packages that only the adapter modules may import.
LIBRARY = {"pathpyG", "torch", "torch_geometric"}


def _is_adapter(path: Path) -> bool:
    return path.name == "adapter.py" or path.name.startswith("adapter_")


def _imports(path: Path) -> tuple[set[str], set[str]]:
    """Return the top-level packages a module imports and the sibling modules it imports."""
    packages, siblings = set(), set()
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.Import):
            packages.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            if node.level == 0 and node.module:
                packages.add(node.module.split(".")[0])
            elif node.module:
                siblings.add(node.module.split(".")[0])
            else:
                siblings.update(alias.name for alias in node.names)
    return packages, siblings


def test_only_the_adapter_modules_import_the_library():
    offenders = {
        path.name: sorted(_imports(path)[0] & LIBRARY)
        for path in sorted(FOLDER.glob("*.py"))
        if not _is_adapter(path) and _imports(path)[0] & LIBRARY
    }
    assert not offenders, f"only adapter modules may import {sorted(LIBRARY)}: {offenders}"


def test_oracles_do_not_use_the_adapter():
    offenders = {
        path.name: sorted(name for name in _imports(path)[1] if name.startswith("adapter"))
        for path in sorted(FOLDER.glob("oracle_*.py"))
        if any(name.startswith("adapter") for name in _imports(path)[1])
    }
    assert not offenders, f"an oracle must not depend on pathpyG through the adapter: {offenders}"


def test_recorded_files_state_their_origin():
    files = sorted((FOLDER / "recorded").glob("*.json"))
    assert files, "no recorded results found"
    for path in files:
        content = json.loads(path.read_text())
        assert isinstance(content.get("origin"), str) and content["origin"], f"{path.name} has no origin"
