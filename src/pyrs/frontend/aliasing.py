"""Reject programs whose result depends on two names sharing one mutable object.

CPython binds `row = grid[0]` to the same list that `grid` holds; generated Rust copies it. The two
only differ if one side is changed in place and the other is then observed. This flow-sensitive
analysis tracks which variables may share mutable parts and turns exactly that pattern into a
compile error, so that compiled code never silently disagrees with CPython.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass, field

from pyrs.errors import PyrsCompileError
from pyrs.frontend.parser import ParsedSource
from pyrs.ir import (
    ArrayType,
    AssignStmt,
    AugAssignStmt,
    BinOpExpr,
    BreakStmt,
    CallExpr,
    ClassType,
    ConstructExpr,
    ContinueStmt,
    DelSubscriptStmt,
    DictCompExpr,
    DictType,
    Expr,
    FieldAccessExpr,
    FieldAssignStmt,
    ForDictItemsStmt,
    ForEachStmt,
    ForEnumerateStmt,
    ForRangeStmt,
    ForZipStmt,
    FunctionIR,
    IfExpExpr,
    IfStmt,
    IndexAssignStmt,
    IndexExpr,
    IndexFieldAssignStmt,
    ListCompExpr,
    ListType,
    MethodCallExpr,
    ModuleIR,
    Mutation,
    ParamMode,
    PlaceAssignStmt,
    PyrsType,
    RaiseStmt,
    ReturnStmt,
    SetCompExpr,
    SetType,
    SliceExpr,
    SomeExpr,
    SortedCallExpr,
    StaticMethodCallExpr,
    Stmt,
    TryStmt,
    TupleUnpackStmt,
    UnionUnwrapExpr,
    UnionWrapExpr,
    UnwrapOptExpr,
    VarExpr,
    WhileStmt,
    element_types,
    find_mutations,
    is_mutable,
    iteration_changes,
    place_root,
    walk,
)

_LoopStmt = (
    WhileStmt | ForRangeStmt | ForEachStmt | ForEnumerateStmt | ForZipStmt | ForDictItemsStmt
)
_LOOPS = (WhileStmt, ForRangeStmt, ForEachStmt, ForEnumerateStmt, ForZipStmt, ForDictItemsStmt)


def _caller(param: str) -> str:
    """Pseudo-variable for the caller's own reference to an argument."""
    return f"{param} (caller)"


@dataclass
class _State:
    edges: set[frozenset[str]] = field(default_factory=set)
    elements: set[str] = field(default_factory=set)  # variables bound to an element of another
    params: dict[str, str] = field(default_factory=dict)  # variable -> argument object it still is
    doubled: set[str] = field(default_factory=set)  # containers holding one object twice
    stale: dict[str, str] = field(default_factory=dict)  # variable -> name used for the change

    def copy(self) -> _State:
        return _State(
            set(self.edges),
            set(self.elements),
            dict(self.params),
            set(self.doubled),
            dict(self.stale),
        )

    def merge(self, other: _State) -> None:
        self.edges |= other.edges
        self.elements |= other.elements
        self.params.update(other.params)
        self.doubled |= other.doubled
        self.stale.update(other.stale)

    def neighbours(self, name: str) -> set[str]:
        return {n for e in self.edges if name in e for n in e if n != name}

    def forget(self, name: str) -> None:
        self.edges = {e for e in self.edges if name not in e}
        self.elements.discard(name)
        self.params.pop(name, None)
        self.doubled.discard(name)
        self.stale.pop(name, None)

    def rename(self, old: str, new: str) -> None:
        """`new = old` moves the object, together with everything known about it."""
        linked = self.neighbours(old) - {new}
        element, param = old in self.elements, self.params.get(old)
        doubled = old in self.doubled
        self.forget(old)
        self.forget(new)
        self.edges |= {frozenset((new, n)) for n in linked}
        if element:
            self.elements.add(new)
        if param is not None:
            self.params[new] = param
        if doubled:
            self.doubled.add(new)

    def link(self, name: str, sources: Iterable[str]) -> None:
        group: set[str] = set()
        for s in sources:
            group |= {s} | self.neighbours(s)
        self.edges |= {frozenset((name, n)) for n in group if n != name}

    def key(self) -> tuple[object, ...]:
        return (
            frozenset(self.edges),
            frozenset(self.elements),
            frozenset(self.params.items()),
            frozenset(self.doubled),
            frozenset(self.stale),
        )


@dataclass
class _Loop:
    breaks: list[_State] = field(default_factory=list)
    continues: list[_State] = field(default_factory=list)


@dataclass(frozen=True)
class _Summary:
    """Which parameters may share objects with the result, and with each other, after a call."""

    result: frozenset[int] = frozenset()
    pairs: frozenset[frozenset[int]] = frozenset()


class _Checker:
    def __init__(
        self,
        parsed: ParsedSource,
        params: list[tuple[str, PyrsType]],
        body: tuple[Stmt, ...],
        *,
        is_public: bool,
        summaries: dict[str, _Summary],
        call_modes: Callable[[CallExpr], tuple[ParamMode, ...]],
        self_mut: Callable[[str, str], bool],
    ) -> None:
        self.parsed = parsed
        self.params = params
        self.body = body
        self.is_public = is_public
        self.summaries = summaries
        self.call_modes = call_modes
        self.self_mut = self_mut
        self.loops: list[_Loop] = []
        self.observers: list[_State] = []
        self.result: set[int] = set()
        self.pairs: set[frozenset[int]] = set()
        self.types = dict(params)

    def run(self) -> _Summary:
        state = _State()
        for name, ty in self.params:
            if is_mutable(ty):
                state.edges.add(frozenset((name, _caller(name))))
                state.params[name] = name
        end = self.block(self.body, state)
        if end is not None:
            self.leave(end)
        return _Summary(frozenset(self.result), frozenset(self.pairs))

    def leave(self, state: _State) -> None:
        names = [_caller(n) for n, _ in self.params]
        for e in state.edges:
            idx = [names.index(n) for n in e if n in names]
            if len(idx) == 2:
                self.pairs.add(frozenset(idx))

    # --- errors ---

    def fail(self, node: object, message: str, hint: str) -> PyrsCompileError:
        line = next(
            (n.lineno for n in walk(node) if isinstance(n, VarExpr) and n.lineno is not None),
            None,
        )
        lines = self.parsed.source.splitlines()
        return PyrsCompileError(
            message,
            filename=self.parsed.filename,
            lineno=line + self.parsed.line_offset if line is not None else None,
            source_line=lines[line - 1] if line is not None and line <= len(lines) else None,
            hint=hint,
        )

    # --- which variables an expression's value may share objects with ---

    def sources(self, expr: Expr, scope: dict[str, set[str]]) -> tuple[set[str], bool]:
        """Return (variables, whether the value itself is an element of one of them)."""
        if not is_mutable(expr.ty):
            return set(), False
        if isinstance(expr, VarExpr):
            if expr.name in scope:
                return set(scope[expr.name]), True
            return {expr.name}, False
        if isinstance(expr, (IndexExpr, FieldAccessExpr)):
            owner = expr.value if isinstance(expr, IndexExpr) else expr.receiver
            if isinstance(expr, FieldAccessExpr) and expr.is_property:
                return self.call(self.method_key(expr.receiver, expr.field_name), (owner,), scope)
            found, _ = self.sources(owner, scope)
            return found, bool(found)
        if isinstance(expr, (SomeExpr, UnwrapOptExpr, UnionWrapExpr, UnionUnwrapExpr)):
            return self.sources(expr.value, scope)
        if isinstance(expr, IfExpExpr):
            a, a_elem = self.sources(expr.body, scope)
            b, b_elem = self.sources(expr.orelse, scope)
            return a | b, a_elem or b_elem
        if isinstance(expr, SliceExpr):
            return self.contents(expr.value, scope), False
        if isinstance(expr, SortedCallExpr):
            return self.contents(expr.iterable, scope), expr.pick is not None
        if isinstance(expr, BinOpExpr):
            return self.contents(expr.left, scope) | self.contents(expr.right, scope), False
        if isinstance(expr, (ListCompExpr, SetCompExpr)):
            inner = scope | {expr.target: self.contents(expr.iterable, scope)}
            return self.sources(expr.elt, inner)[0], False
        if isinstance(expr, DictCompExpr):
            held = self.contents(expr.iterable, scope)
            inner = scope | {expr.key_target: held}
            if expr.val_target is not None:
                inner[expr.val_target] = held
            return self.sources(expr.val_expr, inner)[0], False
        if isinstance(expr, MethodCallExpr):
            if isinstance(expr.receiver.ty, ClassType):
                key = self.method_key(expr.receiver, expr.method)
                return self.call(key, (expr.receiver, *expr.args), scope)
            found = self.contents(expr.receiver, scope)
            for a in expr.args:
                found |= self.sources(a, scope)[0]
            if expr.method in ("pop", "popitem"):
                root = place_root(expr.receiver)
                if root is not None and root not in scope:
                    found.discard(root)  # the element has left the container
                return found, False
            return found, expr.method in ("get", "setdefault") and bool(found)
        if isinstance(expr, StaticMethodCallExpr):
            return self.call(f"{expr.class_name}.{expr.method}", expr.args, scope)
        if isinstance(expr, CallExpr):
            if not expr.is_builtin:
                return self.call(expr.func_name, expr.args, scope)
            if expr.func_name in ("__or", "__and"):
                found = set().union(*(self.sources(a, scope)[0] for a in expr.args))
                return found, True
            found = set().union(*(self.contents(a, scope) for a in expr.args))
            return found, expr.func_name in ("min_iter", "max_iter") and bool(found)
        # Literals, constructors and anything else that builds a new object from parts.
        parts: tuple[Expr, ...] = ()
        if isinstance(expr, ConstructExpr):
            parts = expr.args
        else:
            parts = tuple(getattr(expr, "elements", ())) + tuple(getattr(expr, "values", ()))
        return set().union(*(self.sources(p, scope)[0] for p in parts)), False

    def contents(self, expr: Expr, scope: dict[str, set[str]]) -> set[str]:
        """Variables sharing the elements of a container whose outer object is new."""
        if not any(is_mutable(t) for t in element_types(expr.ty)):
            return set()
        return self.sources(expr, scope)[0]

    @staticmethod
    def method_key(receiver: Expr, method: str) -> str:
        assert isinstance(receiver.ty, ClassType)
        return f"{receiver.ty.name}.{method}"

    def call(
        self, key: str, args: tuple[Expr, ...], scope: dict[str, set[str]]
    ) -> tuple[set[str], bool]:
        found: set[str] = set()
        for i in self.summaries.get(key, _Summary()).result:
            if i < len(args):
                found |= self.sources(args[i], scope)[0]
        return found, bool(found)

    # --- statements ---

    def bind(self, name: str, ty: PyrsType, value: Expr, state: _State) -> None:
        if isinstance(value, VarExpr) and is_mutable(value.ty):
            if value.name != name:
                state.rename(value.name, name)
            return
        found, element = self.sources(value, {})
        self.bind_from(name, ty, found, element, state)

    def bind_from(
        self, name: str, ty: PyrsType, found: set[str], element: bool, state: _State
    ) -> None:
        # `h = h[0]` keeps sharing with whatever the old `h` shared with.
        reach = set(found)
        for n in found:
            reach |= state.neighbours(n)
        state.forget(name)
        self.types[name] = ty
        if is_mutable(ty) and reach:
            state.link(name, reach - {name})
            if element:
                state.elements.add(name)

    def store(self, root: str, value: Expr, state: _State, *, spreads: bool = False) -> None:
        """An object, or each of its elements, becomes part of the container `root`."""
        found = self.contents(value, {}) if spreads else self.sources(value, {})[0]
        if not found:
            return
        if root in found or any(frozenset((root, f)) in state.edges for f in found):
            state.doubled.add(root)
        state.link(root, found - {root})

    def check_reads(self, node: object, state: _State) -> None:
        for n in walk(node):
            if isinstance(n, VarExpr) and n.name in state.stale and is_mutable(n.ty):
                other = state.stale[n.name].removesuffix(" (caller)")
                raise self.fail(
                    n,
                    f"'{n.name}' may share data with '{other}', which was changed in place",
                    f"Compiled code keeps separate copies. Copy what you need explicitly before "
                    f"the change, or read it again from '{other}' afterwards",
                )

    def mutate(self, m: Mutation, state: _State) -> None:
        name = m.root
        if m.kind == "rebind":
            return
        if name in state.elements:
            raise self.fail(
                m.node,
                f"Cannot mutate '{name}' because it was copied from a container element",
                f"Mutating '{name}' would not update the container in compiled Rust. "
                "Mutate the element directly (e.g. xs[i].field = ... or xs[i].append(...)), "
                "or call '.copy()' if you want an independent copy.",
            )
        if m.deep and name in state.doubled:
            raise self.fail(
                m.node,
                f"Elements of '{name}' may be the same object, so changing one is ambiguous",
                "Store a '.copy()' of the element instead",
            )
        param = state.params.get(name)
        visible = param is not None and (
            not self.is_public
            or (name == param and isinstance(self.types.get(name), ArrayType))
            or name == "self"
        )
        shared = state.neighbours(name)
        for other in shared:
            if other.endswith(" (caller)"):
                owner = other.removesuffix(" (caller)")
                if visible and owner == param:
                    continue
                if m.deep or param is not None:
                    raise self.fail(
                        m.node,
                        f"Changing '{name}' would also change the caller's argument '{owner}' "
                        "in CPython, but not in compiled code",
                        f"Build a new value, or copy the elements of '{owner}' that you change",
                    )
            elif m.deep or param is not None and state.params.get(other) == param:
                state.stale[other] = name

    def effects(self, node: object, state: _State) -> None:
        """Apply reads, in-place changes and stores performed by an expression or statement."""
        self.check_reads(node, state)
        for m in find_mutations(node, call_modes=self.call_modes, self_mut=self.self_mut):
            self.mutate(m, state)
        for n in walk(node):
            if isinstance(n, MethodCallExpr):
                root = place_root(n.receiver)
                if isinstance(n.receiver.ty, ClassType):
                    self.link_args(
                        self.method_key(n.receiver, n.method), (n.receiver, *n.args), state
                    )
                elif root is not None and n.method in (
                    "append", "extend", "insert", "update", "setdefault", "setdefault_append",
                    "set_slice", "add",
                ):  # fmt: skip
                    spreads = n.method in ("extend", "update", "set_slice")
                    for a in n.args:
                        self.store(root, a, state, spreads=spreads)
            elif isinstance(n, CallExpr) and not n.is_builtin:
                self.link_args(n.func_name, n.args, state)

    def link_args(self, key: str, args: tuple[Expr, ...], state: _State) -> None:
        for pair in self.summaries.get(key, _Summary()).pairs:
            idx = [i for i in pair if i < len(args)]
            if len(idx) != 2:
                continue
            a, b = (self.sources(args[i], {})[0] for i in idx)
            for x in a:
                state.link(x, b - {x})

    def block(self, body: tuple[Stmt, ...], state: _State | None) -> _State | None:
        for stmt in body:
            if state is None:
                return None
            state = self.stmt(stmt, state)
            if state is not None:
                for seen in self.observers:
                    seen.merge(state)
        return state

    def stmt(self, stmt: Stmt, state: _State) -> _State | None:
        if isinstance(stmt, IfStmt):
            self.effects(stmt.test, state)
            then = self.block(stmt.body, state.copy())
            other = self.block(stmt.orelse, state)
            if then is None or other is None:
                return then or other
            then.merge(other)
            return then
        if isinstance(stmt, _LOOPS):
            return self.loop(stmt, state)
        if isinstance(stmt, TryStmt):
            return self.try_stmt(stmt, state)
        if isinstance(stmt, BreakStmt):
            self.loops[-1].breaks.append(state)
            return None
        if isinstance(stmt, ContinueStmt):
            self.loops[-1].continues.append(state)
            return None

        self.effects(stmt, state)
        if isinstance(stmt, AssignStmt):
            self.bind(stmt.target, stmt.target_ty, stmt.value, state)
        elif isinstance(stmt, TupleUnpackStmt):
            parts = getattr(stmt.value, "elements", None)
            before = state.copy()
            for i, (t, ty) in enumerate(zip(stmt.targets, stmt.target_tys, strict=True)):
                found, element = self.sources(parts[i] if parts else stmt.value, {})
                reach = found | {n for f in found for n in before.neighbours(f)}
                self.bind_from(t, ty, reach, element or parts is None, state)
        elif isinstance(stmt, (IndexAssignStmt, FieldAssignStmt, IndexFieldAssignStmt)):
            self.store(stmt.target, stmt.value, state)
        elif isinstance(stmt, PlaceAssignStmt):
            root = place_root(stmt.place)
            if root is not None:
                self.store(root, stmt.value, state)
        elif isinstance(stmt, AugAssignStmt) and is_mutable(stmt.target_ty):
            self.store(stmt.target, stmt.value, state, spreads=True)
        elif isinstance(stmt, ReturnStmt):
            if stmt.value is not None:
                found, _ = self.sources(stmt.value, {})
                reach = found | {n for f in found for n in state.neighbours(f)}
                for i, (name, _ty) in enumerate(self.params):
                    if _caller(name) in reach:
                        self.result.add(i)
            self.leave(state)
            return None
        elif isinstance(stmt, RaiseStmt):
            return None
        return state

    def try_stmt(self, stmt: TryStmt, state: _State) -> _State | None:
        # An exception may leave the body after any of its statements.
        raised = state.copy()
        self.observers.append(raised)
        out = self.block(stmt.orelse, self.block(stmt.body, state))
        self.observers.pop()
        failed = raised.copy()
        for h in stmt.handlers:
            end = self.block(h.body, raised.copy())
            if end is not None:
                failed.merge(end)
                if out is None:
                    out = end
                else:
                    out.merge(end)
        if stmt.finalbody:
            self.block(stmt.finalbody, failed)
            out = self.block(stmt.finalbody, out)
        return out

    def loop(self, stmt: Stmt, state: _State) -> _State | None:
        targets: list[tuple[str, PyrsType, Expr]] = []
        if isinstance(stmt, ForEachStmt):
            targets = [(stmt.target, stmt.target_ty, stmt.iterable)]
        elif isinstance(stmt, ForEnumerateStmt):
            targets = [(stmt.val_target, stmt.val_ty, stmt.iterable)]
        elif isinstance(stmt, ForZipStmt):
            targets = list(zip(stmt.targets, stmt.target_tys, stmt.iterables, strict=True))
        elif isinstance(stmt, ForDictItemsStmt):
            targets = [(stmt.val_target, stmt.val_ty, stmt.dict_expr)]
        for _, _, it in targets:
            self.effects(it, state)
        if isinstance(stmt, ForRangeStmt):
            self.effects((stmt.start, stmt.stop, stmt.step), state)
        assert isinstance(stmt, _LOOPS)
        self.check_iterated(stmt)

        head = state
        while True:
            ctx = _Loop()
            self.loops.append(ctx)
            entry = head.copy()
            if isinstance(stmt, WhileStmt):
                self.effects(stmt.test, entry)
            for name, ty, it in targets:
                found = self.contents(it, {})
                self.bind_from(name, ty, found, True, entry)
            end = self.block(stmt.body, entry)
            self.loops.pop()
            merged = head.copy()
            for s in (end, *ctx.continues):
                if s is not None:
                    merged.merge(s)
            if merged.key() == head.key():
                break
            head = merged
        out = self.block(stmt.orelse, head)
        for s in ctx.breaks:
            if out is None:
                out = s
            else:
                out.merge(s)
        return out

    def check_iterated(self, stmt: _LoopStmt) -> None:
        """CPython raises when a dict or set changes size while it is being iterated."""
        for it in (
            *(getattr(stmt, "iterables", ())),
            *([stmt.iterable] if isinstance(stmt, (ForEachStmt, ForEnumerateStmt)) else []),
        ):
            change = iteration_changes(
                stmt.body, it, call_modes=self.call_modes, self_mut=self.self_mut
            )
            if change.replaced and change.in_place and isinstance(it.ty, ListType):
                raise self.fail(
                    it,
                    "The list being iterated is both replaced and changed inside the loop",
                    "Iterate over a copy: list(...)",
                )
        if isinstance(stmt, ForEachStmt):
            source, key = stmt.iterable, stmt.target
        elif isinstance(stmt, ForDictItemsStmt):
            source, key = stmt.dict_expr, stmt.key_target
        else:
            return
        if isinstance(source, MethodCallExpr) and source.method in ("keys", "values", "items"):
            source = source.receiver
        if not isinstance(source, VarExpr) or not isinstance(source.ty, (DictType, SetType)):
            return

        def scan(body: tuple[Stmt, ...], leaves: bool) -> None:
            exits = leaves or (
                bool(body) and isinstance(body[-1], (BreakStmt, ReturnStmt, RaiseStmt))
            )
            for s in body:
                nested = [
                    b
                    for b in (
                        getattr(s, "body", ()),
                        getattr(s, "orelse", ()),
                        getattr(s, "finalbody", ()),
                        *(h.body for h in getattr(s, "handlers", ())),
                    )
                    if b
                ]
                for b in nested:
                    scan(b, exits and not isinstance(s, _LOOPS))
                if nested or exits:
                    continue
                for m in find_mutations(s, call_modes=self.call_modes, self_mut=self.self_mut):
                    if m.root != source.name or m.kind == "rebind":
                        continue
                    if m.kind == "setitem" and (
                        m.deep
                        or not isinstance(s, IndexAssignStmt)
                        or (isinstance(s.index, VarExpr) and s.index.name == key)
                    ):
                        continue
                    if m.deep and not isinstance(s, DelSubscriptStmt):
                        continue
                    raise self.fail(
                        s,
                        f"'{source.name}' may change size while it is being iterated",
                        f"Iterate over a copy: list({source.name})",
                    )

        scan(stmt.body, False)


def check_aliasing(
    module: ModuleIR,
    parsed: ParsedSource,
    *,
    call_modes: Callable[[CallExpr], tuple[ParamMode, ...]],
    self_mut: Callable[[str, str], bool],
) -> None:
    """Raise a compile error for code whose meaning depends on shared mutable objects."""
    units: list[tuple[str, FunctionIR]] = [(f.name, f) for f in module.functions]
    params = {f.name: [(p.name, p.ty) for p in f.params] for f in module.functions}
    for cls in module.classes:
        for m in cls.methods:
            key = f"{cls.name}.{m.name}"
            own = [(p.name, p.ty) for p in m.params if p.name != "self"]
            if m.kind != "staticmethod":
                own.insert(0, ("self", ClassType(cls.name, cls.frozen)))
            params[key] = own
            units.append((key, FunctionIR(key, m.params, m.return_ty, m.body)))

    summaries: dict[str, _Summary] = {}
    while True:
        updated = {
            key: _Checker(
                parsed,
                params[key],
                fn.body,
                is_public=not fn.is_private,
                summaries=summaries,
                call_modes=call_modes,
                self_mut=self_mut,
            ).run()
            for key, fn in units
        }
        if updated == summaries:
            return
        summaries = updated
