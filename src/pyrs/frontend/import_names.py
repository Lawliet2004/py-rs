"""How a file spells the names it imports."""

from __future__ import annotations

import ast


def imported_names(module: ast.Module) -> dict[str, str]:
    """How a file spells what it imports, for example `{"lru_cache": "functools.lru_cache"}`."""
    found: dict[str, str] = {}
    for n in ast.walk(module):
        if isinstance(n, ast.ImportFrom) and n.module and not n.level:
            found.update({a.asname or a.name: f"{n.module}.{a.name}" for a in n.names})
        elif isinstance(n, ast.Import):
            found.update({a.asname: a.name for a in n.names if a.asname})
            found.update({p: p for a in n.names if not a.asname for p in [a.name.split(".")[0]]})
    return found


def full_name(node: ast.AST, imported: dict[str, str]) -> str | None:
    """`functools.lru_cache` for whichever way `node` refers to it."""
    if isinstance(node, ast.Name):
        return imported.get(node.id, node.id)
    if isinstance(node, ast.Attribute):
        owner = full_name(node.value, imported)
        return owner and f"{owner}.{node.attr}"
    return None
