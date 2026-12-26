"""Scope analysis for nested functions.

A nested function becomes an ordinary module-level function that takes the enclosing variables it
reads as extra parameters. Passing them at each call gives the same result as a CPython closure
cell, because the call always sees the current value.
"""

from __future__ import annotations

import ast
import copy
from collections.abc import Iterable, Iterator

FunctionNode = ast.FunctionDef


def _scope_nodes(func: FunctionNode) -> Iterator[ast.AST]:
    """Nodes that belong to `func` itself, without the bodies of functions nested in it."""
    todo: list[ast.AST] = list(func.body)
    while todo:
        node = todo.pop()
        yield node
        if isinstance(node, ast.FunctionDef):
            todo += node.args.defaults
        else:
            todo += ast.iter_child_nodes(node)


def param_names(func: FunctionNode) -> set[str]:
    a = func.args
    names = {x.arg for x in (*a.posonlyargs, *a.args, *a.kwonlyargs)}
    return names | {x.arg for x in (a.vararg, a.kwarg) if x is not None}


def nested_functions(func: FunctionNode) -> dict[str, FunctionNode]:
    return {n.name: n for n in func.body if isinstance(n, ast.FunctionDef)}


def local_names(func: FunctionNode) -> set[str]:
    """Names bound in `func`; comprehension and lambda variables do not count."""
    names = param_names(func)
    outer: set[str] = set()
    for n in _scope_nodes(func):
        if isinstance(n, ast.Name) and isinstance(n.ctx, (ast.Store, ast.Del)):
            names.add(n.id)
        elif isinstance(n, (ast.FunctionDef, ast.ClassDef)):
            names.add(n.name)
        elif isinstance(n, ast.ExceptHandler) and n.name:
            names.add(n.name)
        elif isinstance(n, (ast.Nonlocal, ast.Global)):
            outer |= set(n.names)
    for n in _scope_nodes(func):
        if isinstance(n, ast.comprehension):
            hidden = {t.id for t in ast.walk(n.target) if isinstance(t, ast.Name)}
            names -= hidden - _stores_outside_comprehensions(func)
    return names - outer


def _stores_outside_comprehensions(func: FunctionNode) -> set[str]:
    names = param_names(func)
    todo: list[ast.AST] = list(func.body)
    while todo:
        node = todo.pop()
        if isinstance(node, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
            continue
        if isinstance(node, ast.FunctionDef):
            names.add(node.name)
            continue
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
            names.add(node.id)
        todo += ast.iter_child_nodes(node)
    return names


def free_names(func: FunctionNode) -> set[str]:
    """Names `func` reads or rebinds that are bound somewhere outside of it."""
    used = {n.id for n in _scope_nodes(func) if isinstance(n, ast.Name)}
    for n in _scope_nodes(func):
        if isinstance(n, ast.FunctionDef):
            used |= free_names(n)
        elif isinstance(n, ast.Nonlocal):
            used |= set(n.names)
    return used - local_names(func)


def captures(func: FunctionNode, outer: frozenset[str] = frozenset()) -> dict[str, tuple[str, ...]]:
    """For each function nested in `func`, the variables of `func` that it needs.

    A nested function also needs whatever the sibling functions it calls need. `outer` names the
    variables that `func` itself captured.
    """
    nested = nested_functions(func)
    visible = local_names(func) | outer
    direct = {name: free_names(node) & visible for name, node in nested.items()}
    changed = True
    while changed:
        changed = False
        for needed in direct.values():
            for other in needed & nested.keys():
                extra = direct[other] - needed
                if extra:
                    needed |= extra
                    changed = True
    return {name: tuple(sorted(needed - nested.keys())) for name, needed in direct.items()}


class _BoxNames(ast.NodeTransformer):
    """Replace a variable by element 0 of a one-element list, which is what a closure cell is."""

    def __init__(self, names: frozenset[str]) -> None:
        self.names = names

    def visit_Name(self, node: ast.Name) -> ast.expr:
        if node.id not in self.names:
            return node
        cell = ast.Name(id=cell_name(node.id), ctx=ast.Load())
        return ast.copy_location(
            ast.Subscript(value=cell, slice=ast.Constant(0), ctx=node.ctx), node
        )

    def visit_Nonlocal(self, node: ast.Nonlocal) -> ast.stmt:
        return ast.copy_location(ast.Pass(), node)

    def visit_AnnAssign(self, node: ast.AnnAssign) -> ast.stmt:
        node.value = self.visit(node.value) if node.value is not None else None
        if isinstance(node.target, ast.Name) and node.target.id in self.names and node.value:
            target = self.visit(node.target)
            return ast.copy_location(ast.Assign(targets=[target], value=node.value), node)
        return node

    def visit_FunctionDef(self, node: ast.FunctionDef) -> ast.stmt:
        inner = _BoxNames(self.names - (local_names(node) & self.names))
        node.body = [inner.visit(s) for s in node.body]
        return node


def cell_name(name: str) -> str:
    return f"{name}__cell"


def box_nonlocals(func: FunctionNode) -> FunctionNode | str:
    """Rewrite variables that a nested function rebinds with `nonlocal`.

    Returns the rewritten function, or the name of a variable that cannot be handled.
    """
    names: set[str] = set()
    todo = list(nested_functions(func).values())
    while todo:
        node = todo.pop()
        todo += nested_functions(node).values()
        for n in _scope_nodes(node):
            if isinstance(n, ast.Nonlocal):
                names |= set(n.names)
    names &= local_names(func)
    if not names:
        return func
    func = copy.deepcopy(func)
    boxer = _BoxNames(frozenset(names))
    out: list[ast.stmt] = []
    pending = set(names)
    for p in sorted(names & param_names(func)):
        cell = ast.Name(id=cell_name(p), ctx=ast.Store())
        held = ast.List(elts=[ast.Name(id=p, ctx=ast.Load())], ctx=ast.Load())
        out.append(ast.copy_location(ast.Assign(targets=[cell], value=held), func))
        pending.discard(p)
    for stmt in func.body:
        target = None
        if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1:
            target = stmt.targets[0]
        elif isinstance(stmt, ast.AnnAssign) and stmt.value is not None:
            target = stmt.target
        if isinstance(target, ast.Name) and target.id in pending:
            # The first assignment creates the cell.
            assert isinstance(stmt, (ast.Assign, ast.AnnAssign)) and stmt.value is not None
            pending.discard(target.id)
            held = ast.List(elts=[boxer.visit(stmt.value)], ctx=ast.Load())
            cell = ast.Name(id=cell_name(target.id), ctx=ast.Store())
            made: ast.stmt = ast.Assign(targets=[cell], value=held)
            if isinstance(stmt, ast.AnnAssign):
                boxed = ast.Subscript(
                    value=ast.Name(id="list", ctx=ast.Load()),
                    slice=stmt.annotation,
                    ctx=ast.Load(),
                )
                made = ast.AnnAssign(target=cell, annotation=boxed, value=held, simple=1)
            out.append(ast.copy_location(made, stmt))
            continue
        if any(
            isinstance(n, ast.Name) and n.id in pending
            for n in ([] if isinstance(stmt, ast.FunctionDef) else ast.walk(stmt))
        ):
            return sorted(pending)[0]
        out.append(boxer.visit(stmt))
    if pending:
        return sorted(pending)[0]
    func.body = out
    return ast.fix_missing_locations(func)


def target_names(target: ast.AST) -> list[str]:
    return [n.id for n in ast.walk(target) if isinstance(n, ast.Name)]


class Substitute(ast.NodeTransformer):
    """Replace loads of names by expressions, respecting comprehension and lambda scopes."""

    def __init__(self, mapping: dict[str, ast.expr]) -> None:
        self.mapping = mapping

    def visit_Name(self, node: ast.Name) -> ast.expr:
        if isinstance(node.ctx, ast.Load) and node.id in self.mapping:
            return ast.copy_location(copy.deepcopy(self.mapping[node.id]), node)
        return node

    def _without(self, names: Iterable[str]) -> Substitute:
        hidden = set(names)
        return Substitute({k: v for k, v in self.mapping.items() if k not in hidden})

    def visit_Lambda(self, node: ast.Lambda) -> ast.expr:
        node.body = self._without(a.arg for a in node.args.args).visit(node.body)
        return node

    def _visit_comp(self, node: ast.expr) -> ast.expr:
        gens: list[ast.comprehension] = node.generators  # type: ignore[attr-defined]
        gens[0].iter = self.visit(gens[0].iter)
        inner = self._without(n for g in gens for n in target_names(g.target))
        for i, g in enumerate(gens):
            if i:
                g.iter = inner.visit(g.iter)
            g.ifs = [inner.visit(c) for c in g.ifs]
        for attr in ("elt", "key", "value"):
            if hasattr(node, attr):
                setattr(node, attr, inner.visit(getattr(node, attr)))
        return node

    visit_ListComp = visit_SetComp = visit_DictComp = visit_GeneratorExp = _visit_comp
