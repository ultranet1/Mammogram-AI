#!/usr/bin/env python3
"""Fail if code outside archive/ defines the same helper twice, or a notebook re-defines package code."""

from __future__ import annotations

import ast
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCAN = ["model", "backend", "training", "tools", "legacy"]
SKIP_PARTS = {"archive", "node_modules", "migrations", "tests", "__pycache__", ".ipynb_checkpoints"}
ALLOWED = {"main", "Meta", "Config", "Command", "TritonPythonModel", "ready", "handle", "add_arguments", "get_queryset"}


def module_definitions(source: str) -> list[str]:
    return [n.name for n in ast.parse(source).body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))]


def notebook_source(path: Path) -> str:
    cells = json.loads(path.read_text())["cells"]
    lines = []
    for cell in cells:
        if cell["cell_type"] == "code":
            src = "".join(cell["source"])
            lines.append("\n".join(l for l in src.splitlines() if not l.lstrip().startswith(("%", "!"))))
    return "\n\n".join(lines)


def main() -> int:
    where: dict[str, list[str]] = defaultdict(list)
    for top in SCAN:
        for path in (ROOT / top).rglob("*.py"):
            rel = path.relative_to(ROOT)
            if SKIP_PARTS & set(rel.parts) or path.name.startswith("test_") or path.name == "conftest.py":
                continue
            for name in module_definitions(path.read_text()):
                if name not in ALLOWED:
                    where[name].append(str(rel))

    problems = [f"{name} is defined in {len(files)} modules: {', '.join(sorted(files))}"
                for name, files in sorted(where.items()) if len(files) > 1]

    package_names = {n for n, files in where.items() if any(f.startswith("model/mammo_model/") for f in files)}
    for nb in (ROOT / "training").rglob("*.ipynb"):
        if ".ipynb_checkpoints" in nb.parts:
            continue
        for name in module_definitions(notebook_source(nb)):
            if name in package_names:
                problems.append(f"{nb.relative_to(ROOT)} defines {name}, which mammo_model already provides")

    if problems:
        print("Duplicate definitions found:\n  " + "\n  ".join(problems))
        return 1
    print(f"OK: {len(where)} module-level names, each defined once; notebooks define nothing from mammo_model.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
