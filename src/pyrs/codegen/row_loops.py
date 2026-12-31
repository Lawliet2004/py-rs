"""Loops over positions of lists, with the bounds checked once instead of for every element.

    for j in range(a, b):          if every position exists:
        c[i][j] += v * d[k][j]         for j in a..b: c_i[j] += v * d_k[j]     (no checks)
                                   else:
                                       the ordinary loop, which raises where Python does

The short loop does the same steps in the same order, and the CPU can do several at once.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from pyrs.codegen.helpers import _rust_ident
from pyrs.ir import (
    AssignStmt,
    BinOpExpr,
    BinOpKind,
    CallExpr,
    ConstExpr,
    DictCompExpr,
    Expr,
    FieldAccessExpr,
    ForDictItemsStmt,
    ForEachStmt,
    ForEnumerateStmt,
    ForRangeStmt,
    ForZipStmt,
    GenReduceExpr,
    IndexAssignStmt,
    IndexExpr,
    ListCompExpr,
    ListType,
    PlaceAssignStmt,
    SetCompExpr,
    Type,
    VarExpr,
    WhileStmt,
    find_mutations,
    place_root,
    walk,
)

_INNER = (
    WhileStmt,
    ForRangeStmt,
    ForEachStmt,
    ForEnumerateStmt,
    ForZipStmt,
    ForDictItemsStmt,
    ListCompExpr,
    SetCompExpr,
    DictCompExpr,
    GenReduceExpr,
)
_FARTHEST = 64  # of `xs[i + 64]`
_LARGEST = 150  # IR nodes in a body that is worth having twice


@dataclass
class _Row:
    place: Expr
    ident: str
    written: bool = False
    low: int = 0
    high: int = 0
    # Rust for each element used, by its distance from the position.
    elements: dict[int, str] = field(default_factory=dict)


@dataclass(frozen=True)
class RowLoop:
    """The loop whose body is being emitted, if its lists were checked before."""

    names: frozenset[str]  # variables that hold the position
    rows: tuple[_Row, ...]


class _RowLoopsMixin:
    def _row_element(self, place: Expr, index: Expr) -> str | None:
        """`row[position]` for an element of a list, or a byte of an ASCII text, that was checked
        before the loop."""
        loop = self._row_loop
        if loop is None:
            return None
        far = _distance(index, loop.names)
        if far is None:
            return None
        for row in loop.rows:
            if row.place == place:
                return row.elements[far]
        return None

    def _find_rows(self, stmt: ForRangeStmt) -> tuple[frozenset[str], list[_Row]] | None:
        if stmt.is_mut or stmt.orelse or self._row_loop is not None:
            return None
        size = 0
        for node in walk(stmt.body):
            size += 1
            if size > _LARGEST or isinstance(node, _INNER):
                return None
            if isinstance(node, CallExpr) and not node.is_builtin:
                return None
        names = {stmt.target}
        renamed = None  # `j = position`
        first = stmt.body[0] if stmt.body else None
        if isinstance(first, AssignStmt) and first.value == VarExpr(stmt.target, Type.INT):
            names.add(first.target)
            renamed = first
        rows: list[_Row] = []

        def note(place: Expr, index: Expr, *, written: bool) -> object:
            far = _distance(index, names)
            if far is None:
                return None
            if place.ty == Type.STR:
                is_text_var = isinstance(place, VarExpr) and place.name in self._texts
                is_text_field = isinstance(place, FieldAccessExpr) and not place.is_property
                if not (is_text_var or is_text_field):
                    return None
            elif type(place.ty) is not ListType or not place.ty.elem.is_copy:
                return None
            row = next((r for r in rows if r.place == place), None)
            if row is None:
                row = _Row(place, self._next_tmp("row"), low=far, high=far)
                rows.append(row)
            row.written |= written
            row.elements[far] = ""
            row.low, row.high = min(row.low, far), max(row.high, far)
            return row

        changed: dict[str, set[int]] = {}
        for m in find_mutations(stmt.body, call_modes=self._call_modes, self_mut=self._is_self_mut):
            if m.node is not renamed:
                changed.setdefault(m.root, set()).add(id(m.node))
        if names & changed.keys():
            return None
        stores: set[int] = set()
        uses: dict[str, int] = {}  # of each variable at the base of a list
        in_rows: dict[str, int] = {}
        for node in walk(stmt.body):
            found = None
            if isinstance(node, IndexExpr):
                found = note(node.value, node.index, written=False)
                place = node.value
            elif isinstance(node, IndexAssignStmt):
                place = VarExpr(node.target, node.container_ty)
                found = note(place, node.index, written=True)
                uses[node.target] = uses.get(node.target, 0) + 1
            elif isinstance(node, PlaceAssignStmt) and isinstance(node.place, IndexExpr):
                place = node.place.value
                # The walk also reaches `node.place` as an expression.
                found = note(place, node.place.index, written=True)
                if found is not None:
                    stores.add(id(node))
                    continue
            elif isinstance(node, VarExpr):
                uses[node.name] = uses.get(node.name, 0) + 1
            if found is not None:
                root = place_root(place)
                assert root is not None
                in_rows[root] = in_rows.get(root, 0) + 1
                if isinstance(node, IndexAssignStmt):
                    stores.add(id(node))
        fine = []
        for row in rows:
            root = place_root(row.place)
            if root is None or not self._is_steady(row.place, names | changed.keys()):
                return None
            others = changed.get(root, set())
            if others:
                # Written, so that nothing else may look at any part of the same variable.
                same = [r for r in rows if place_root(r.place) == root]
                if others - stores or len(same) > 1 or uses[root] != in_rows[root]:
                    return None
            fine.append(row)
        if not fine or max(abs(d) for r in fine for d in (r.low, r.high)) > _FARTHEST:
            return None
        return frozenset(names), fine

    def _is_steady(self, place: Expr, changed: set[str]) -> bool:
        """Whether a place is `xs`, `self.text`, or `rows[k]` with `k` unchanged by the loop."""
        while isinstance(place, (IndexExpr, FieldAccessExpr)):
            if isinstance(place, FieldAccessExpr):
                if place.is_property:
                    return False
                place = place.receiver
                continue
            if type(place.value.ty) is not ListType:
                return False
            index = place.index
            if isinstance(index, VarExpr):
                if index.name in changed or index.name in self._cursors:
                    return False
            elif not isinstance(index, ConstExpr):
                return False
            place = place.value
        return isinstance(place, VarExpr) and place.name not in self._cursors

    def _emit_row_loop(self, stmt: ForRangeStmt, *, indent: int, checked: bool) -> list[str] | None:
        """The loop in both forms, or None if it is not of this kind."""
        found = self._find_rows(stmt)
        if found is None:
            return None
        names, rows = found
        pad = " " * indent
        lo, hi, by, at = (self._next_tmp(n) for n in ("from", "to", "by", "at"))
        start, stop = (self._emit_expr(e, checked=checked) for e in (stmt.start, stmt.stop))
        lines = [f"{pad}let ({lo}, {hi}): (i64, i64) = ({start}, {stop});"]
        step: Expr | None = stmt.step
        if step is not None:
            lines.append(f"{pad}let {by}: i64 = {self._emit_expr(step, checked=checked)};")
            step = VarExpr(by, Type.INT)
        lowest = min(row.low for row in rows)
        tests = [f"{lo} >= {max(0, -lowest)}", f"{lo} < {hi}"]
        if step is not None:
            # Ctrl-C has to wait for the whole loop.
            tests += [f"{by} > 0", f"({hi} - {lo}) / {by} < 1 << 22"]
        parts = []
        for row in rows:
            if row.place.ty == Type.STR:
                text = self._emit_ref_expr(row.place, checked=checked)
                if isinstance(row.place, VarExpr) and row.place.name in self._texts:
                    parts.append(f"{self._texts[row.place.name]}.row({text}, {hi}, {row.high})")
                else:
                    helper = self._use_helper("py_str_row")
                    parts.append(f"{helper}({text}, {hi}, {row.high})")
                continue
            mut = "_mut" if row.written else ""
            helper = self._use_helper(f"py_row{mut}")
            if isinstance(row.place, VarExpr):
                ref = (
                    self._emit_mut_ref_var(row.place.name)
                    if row.written
                    else self._emit_ref_expr(row.place, checked=checked)
                )
                owner = f"Some({ref})"
            else:
                owner = self._row_owner(row.place, written=row.written, checked=checked)
            parts.append(f"{helper}({owner}, {hi}, {row.high})")
        pats = ", ".join(f"Some({row.ident})" for row in rows)
        lines += [
            f"{pad}if {' && '.join(tests)}",
            f"{pad}    && let ({pats},) = ({', '.join(parts)},)",
            f"{pad}{{",
        ]
        inner = indent + 4
        part, first, size = (self._next_tmp(n) for n in ("part", "first", "size"))
        if step is None:
            source, steps = f"{self._use_helper('PyParts')}::new({lo}, {hi})", f"0..{size}"
        else:
            source = f"std::iter::once({lo}..{hi})"
            steps = f"(0..{size}).step_by({by} as usize)"
        windows = [
            f"let ({first}, {size}) = "
            f"({part}.start as usize, ({part}.end - {part}.start) as usize);"
        ]
        for row in rows:
            windows += self._emit_windows(row, first, size, at)
        deep = " " * (inner + 8)
        saved, self._row_loop = self._row_loop, RowLoop(names, tuple(rows))
        try:
            lines += self._emit_loop_with_orelse(
                f"{' ' * inner}for {at} in {steps} {{",
                stmt,
                stmt.body,
                (),
                indent=inner,
                checked=checked,
                body_prefix=[
                    f"{deep}#[allow(unused_variables)]",
                    f"{deep}let {_rust_ident(stmt.target)}: i64 = {part}.start + {at} as i64;",
                ],
                parts=(part, source),
                part_prefix=windows,
            )
        finally:
            self._row_loop = saved
        lines.append(f"{pad}}} else {{")
        again = ForRangeStmt(
            stmt.target,
            VarExpr(lo, Type.INT),
            VarExpr(hi, Type.INT),
            step,
            stmt.body,
            stmt.is_mut,
        )
        self._slow_loops.add(id(again))
        lines += self._emit_stmt(again, indent=inner, checked=checked)
        self._slow_loops.discard(id(again))
        lines.append(f"{pad}}}")
        return lines

    def _emit_windows(self, row: _Row, first: str, size: str, at: str) -> list[str]:
        """Exactly the elements that a part of the loop uses, so that rustc drops the checks."""

        def begin(far: int) -> str:
            return f"{first}.." if far == 0 else f"{first} {'+' if far > 0 else '-'} {abs(far)}.."

        if row.written and len(row.elements) > 1:
            for far in row.elements:
                moved = far - row.low
                row.elements[far] = (
                    f"{row.ident}[{at} + {moved}]" if moved else f"{row.ident}[{at}]"
                )
            more = row.high - row.low
            return [f"let {row.ident} = &mut {row.ident}[{begin(row.low)}][..{size} + {more}];"]
        lines = []
        mut = "mut " if row.written else ""
        for number, far in enumerate(row.elements):
            name = f"{row.ident}_{number}"
            row.elements[far] = f"{name}[{at}]"
            lines.append(f"let {name} = &{mut}{row.ident}[{begin(far)}][..{size}];")
        return lines

    def _row_owner(self, place: Expr, *, written: bool, checked: bool) -> str:
        """`Some(&place)`, or `None` if there is no such row."""
        assert isinstance(place, IndexExpr)
        mut = "_mut" if written else ""
        if isinstance(place.value, VarExpr):
            ref = (
                self._emit_mut_ref_var(place.value.name)
                if written
                else self._emit_ref_expr(place.value, checked=checked)
            )
            owner = f"Some({ref})"
        else:
            owner = self._row_owner(place.value, written=written, checked=checked)
        index = self._emit_expr(place.index, checked=checked)
        return f"{self._use_helper(f'py_row_at{mut}')}({owner}, {index})"


def _distance(index: Expr, names: frozenset[str] | set[str]) -> int | None:
    """`c` if an index is one of the variables plus the constant `c`."""
    if isinstance(index, VarExpr):
        return 0 if index.name in names else None
    if (
        isinstance(index, BinOpExpr)
        and index.op in (BinOpKind.ADD, BinOpKind.SUB)
        and isinstance(index.left, VarExpr)
        and index.left.name in names
        and isinstance(index.right, ConstExpr)
        and type(index.right.value) is int
    ):
        return index.right.value if index.op == BinOpKind.ADD else -index.right.value
    return None
