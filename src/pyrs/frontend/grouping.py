"""`itertools.groupby`: each group is a view of the iterator, which the next group empties."""

from __future__ import annotations

import ast

_READERS = frozenset(
    "list tuple set sorted sum min max any all enumerate dict deque Counter frozenset".split()
)


def mark_groupby(target: ast.expr, source: ast.expr, body: list[ast.stmt] | list[ast.expr]) -> None:
    """Mark `groupby(...)` as usable if the loop body reads each group at most once."""
    if not isinstance(source, ast.Call) or not ast.unparse(source.func).endswith("groupby"):
        return
    if not isinstance(target, ast.Tuple) or len(target.elts) != 2:
        return
    group = target.elts[1]
    if not isinstance(group, ast.Name):
        return
    uses: list[bool] = []

    def visit(node: ast.AST, *, repeated: bool) -> None:
        for name, child in ast.iter_fields(node):
            for c in child if isinstance(child, list) else [child]:
                if not isinstance(c, ast.AST):
                    continue
                if isinstance(c, ast.Name) and c.id == group.id:
                    reads = (
                        isinstance(node, ast.Call)
                        and name == "args"
                        and (
                            isinstance(node.func, ast.Name)
                            and node.func.id in _READERS
                            or isinstance(node.func, ast.Attribute)
                            and node.func.attr in ("join", "extend", "update")
                        )
                        or isinstance(node, ast.For | ast.comprehension)
                        and name == "iter"
                    )
                    uses.append(reads and not repeated)
                loops = isinstance(node, ast.While | ast.FunctionDef | ast.Lambda) or (
                    isinstance(node, ast.For) and name != "iter"
                )
                inner = isinstance(
                    node, ast.ListComp | ast.SetComp | ast.DictComp | ast.GeneratorExp
                )
                if inner:
                    # The first iterable is read once, everything else for each element.
                    generators = getattr(node, "generators", [])
                    loops = c is not generators[0]
                visit(c, repeated=repeated or loops)

    for part in body:
        holder = ast.Module([part], []) if isinstance(part, ast.stmt) else ast.Expression(part)
        visit(holder, repeated=False)
    if len(uses) <= 1 and all(uses):
        source.pyrs_direct = True  # type: ignore[attr-defined]


def mark_groups_in(node: ast.ListComp | ast.SetComp | ast.DictComp | ast.GeneratorExp) -> None:
    """The same for comprehensions such as `[(k, len(list(g))) for k, g in groupby(xs)]`."""
    made = [node.key, node.value] if isinstance(node, ast.DictComp) else [node.elt]
    for i, gen in enumerate(node.generators):
        rest = node.generators[i + 1 :]
        body: list[ast.expr] = made
        if rest:
            body = [ast.GeneratorExp(ast.Tuple(made, ast.Load()), rest)]
        mark_groupby(gen.target, gen.iter, [*gen.ifs, *body])
