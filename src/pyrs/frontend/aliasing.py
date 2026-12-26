"""Reject programs whose result depends on two names sharing one mutable object.

CPython binds `row = grid[0]` to the same list that `grid` holds; generated Rust copies it. The two
only differ if one side is changed in place and the other is then observed. This flow-sensitive
analysis tracks which variables may share mutable parts and turns exactly that pattern into a
compile error, so that compiled code never silently disagrees with CPython.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass, field, replace

from pyrs.errors import PyrsCompileError
from pyrs.frontend.arrays import is_view
from pyrs.frontend.effects import Effects, are_apart, iteration_changes
from pyrs.frontend.parser import ParsedSource
from pyrs.frontend.updating import updated_argument
from pyrs.ir import (
    ArrayType,
    AssignStmt,
    AugAssignStmt,
    BinOpExpr,
    BinOpKind,
    BreakStmt,
    CallExpr,
    ClassType,
    ConstExpr,
    ConstructExpr,
    ContinueStmt,
    DelSubscriptStmt,
    DequeType,
    DictCompExpr,
    DictLitExpr,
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
    GenReduceExpr,
    IfExpExpr,
    IfStmt,
    IndexAssignStmt,
    IndexExpr,
    IndexFieldAssignStmt,
    ListCompExpr,
    ListLitExpr,
    ListType,
    MethodCallExpr,
    ModuleIR,
    NoneExpr,
    OptionalType,
    ParamMode,
    PlaceAssignStmt,
    PyrsType,
    RaiseStmt,
    ReplaceStmt,
    ReturnStmt,
    SetCompExpr,
    SetLitExpr,
    SetType,
    SliceExpr,
    SomeExpr,
    SortedCallExpr,
    StaticMethodCallExpr,
    Stmt,
    TryStmt,
    TupleLitExpr,
    TupleType,
    TupleUnpackStmt,
    UnionType,
    UnionUnwrapExpr,
    UnionWrapExpr,
    UnwrapOptExpr,
    VarExpr,
    WhileStmt,
    element_types,
    find_mutations,
    is_mutable,
    place_root,
    walk,
)

_LoopStmt = (
    WhileStmt | ForRangeStmt | ForEachStmt | ForEnumerateStmt | ForZipStmt | ForDictItemsStmt
)
_LOOPS = (WhileStmt, ForRangeStmt, ForEachStmt, ForEnumerateStmt, ForZipStmt, ForDictItemsStmt)


_BUILDS = (ConstructExpr, ListLitExpr, DictLitExpr, SetLitExpr, TupleLitExpr, ListCompExpr,
    SetCompExpr, DictCompExpr, SliceExpr, BinOpExpr)  # fmt: skip


def _caller(param: str) -> str:
    """Pseudo-variable for the caller's own reference to an argument."""
    return f"{param} (caller)"


@dataclass
class _State:
    edges: set[frozenset[str]] = field(default_factory=set)  # variables sharing some object
    holds: set[tuple[str, str]] = field(default_factory=set)  # (a, b): `a` is or contains `b`
    elements: set[str] = field(default_factory=set)  # variables bound to an element of another
    params: set[tuple[str, str]] = field(default_factory=set)  # (variable, argument it may be)
    doubled: set[str] = field(default_factory=set)  # containers holding one object twice
    stale: dict[str, str] = field(default_factory=dict)  # variable -> name used for the change

    def copy(self) -> _State:
        return _State(
            set(self.edges),
            set(self.holds),
            set(self.elements),
            set(self.params),
            set(self.doubled),
            dict(self.stale),
        )

    def merge(self, other: _State) -> None:
        self.edges |= other.edges
        self.holds |= other.holds
        self.elements |= other.elements
        self.params |= other.params
        self.doubled |= other.doubled
        self.stale.update(other.stale)

    def neighbours(self, name: str) -> set[str]:
        return {n for e in self.edges if name in e for n in e if n != name}

    def forget(self, name: str) -> None:
        self.edges = {e for e in self.edges if name not in e}
        self.holds = {h for h in self.holds if name not in h}
        self.elements.discard(name)
        self.params = {p for p in self.params if p[0] != name}
        self.doubled.discard(name)
        self.stale.pop(name, None)

    def owners(self, name: str) -> set[str]:
        """Parameters whose argument `name` may still refer to."""
        return {p for v, p in self.params if v == name}

    def held(self, name: str) -> set[str]:
        return {b for a, b in self.holds if a == name}

    def holders(self, name: str) -> set[str]:
        return {a for a, b in self.holds if b == name}

    def hold(self, name: str, objects: Iterable[str]) -> None:
        """`name`, and whatever already holds it, now holds `objects`."""
        for holder in {name} | self.holders(name):
            self.holds |= {(holder, o) for o in objects if o != holder}

    def rename(self, old: str, new: str) -> None:
        """Everything known about `old` is now true of `new`."""
        linked = self.neighbours(old) - {new}
        held, holders = self.held(old) - {new}, self.holders(old) - {new}
        element, owners = old in self.elements, self.owners(old)
        doubled, stale = old in self.doubled, self.stale.get(old)
        self.forget(old)
        self.forget(new)
        self.holds |= {(new, o) for o in held} | {(h, new) for h in holders}
        if stale is not None:
            self.stale[new] = stale
        self.edges |= {frozenset((new, n)) for n in linked}
        if element:
            self.elements.add(new)
        self.params |= {(new, o) for o in owners}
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
            frozenset(self.holds),
            frozenset(self.elements),
            frozenset(self.params),
            frozenset(self.doubled),
            frozenset(self.stale),
        )


@dataclass
class _Loop:
    breaks: list[_State] = field(default_factory=list)
    continues: list[_State] = field(default_factory=list)


@dataclass(frozen=True)
class _ParamChange:
    """An in-place change that CPython makes to an argument."""

    index: int
    ty: PyrsType | None  # type of the changed object, if known
    deep: bool  # an object inside the argument changes, not the argument itself
    lost: bool = False  # compiled code changes a copy, so the caller's object is outdated


@dataclass(frozen=True)
class _Summary:
    """What a call may do to the objects passed to it; parameters are given by position."""

    result: frozenset[int] = frozenset()  # share an object with the result
    whole: frozenset[int] = frozenset()  # are the result, or are contained in it
    pairs: frozenset[frozenset[int]] = frozenset()  # share an object with each other
    holds: frozenset[tuple[int, int]] = frozenset()  # (i, j): `i` now contains `j`
    changes: frozenset[_ParamChange] = frozenset()
    doubled: frozenset[int] = frozenset()  # now contain one object twice
    doubled_result: bool = False


@dataclass(frozen=True)
class _Change:
    """An in-place change of the object in variable `root`, or of an object inside it (deep)."""

    root: str
    ty: PyrsType | None  # type of the changed object, if known
    deep: bool
    node: object
    lost: str = ""  # the called function, if it changes a copy instead of the object itself


_RETURNED = "(returned)"


def _readable(text: str) -> str:
    """Names of generated functions and variables, as the source shows them."""
    text = re.sub(r"\b_generic_(\w+)\(\)", r"\1()", text)
    return re.sub(r"'__pyrs_\w+'", "a value kept from a generator", text)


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
        in_place: frozenset[str] = frozenset(),
        fields: dict[str, tuple[PyrsType, ...]] | None = None,
        doubled_classes: frozenset[str] = frozenset(),
        effects: Effects | None = None,
    ) -> None:
        self.effects_of = effects or {}
        self.fields = fields or {}
        self.doubled_classes = doubled_classes
        self.state = _State()
        self.in_place = in_place
        self.parsed = parsed
        self.params = params
        self.body = body
        self.is_public = is_public
        self.summaries = summaries
        self.call_modes = call_modes
        self.self_mut = self_mut
        self.loops: list[_Loop] = []
        self.observers: list[_State] = []
        # Values returned inside each enclosing `try`, whose `finally` still has to run.
        self.finals: list[list[tuple[_State, Expr]]] = []
        self.result: set[int] = set()
        self.whole_result: set[int] = set()
        self.pairs: set[frozenset[int]] = set()
        self.held_pairs: set[tuple[int, int]] = set()
        self.changed: set[_ParamChange] = set()
        self.doubled_params: set[int] = set()
        self.doubled_result = False
        self.types = dict(params)
        self.index = {name: i for i, (name, _) in enumerate(params)}

    def run(self) -> _Summary:
        state = _State()
        for name, ty in self.params:
            if is_mutable(ty):
                state.edges.add(frozenset((name, _caller(name))))
                state.holds |= {(name, _caller(name)), (_caller(name), name)}
                state.params.add((name, name))
                if any(
                    isinstance(t, ClassType) and t.name in self.doubled_classes
                    for t in self.reachable(ty)
                ):
                    state.doubled.add(name)
        end = self.block(self.body, state)
        if end is not None:
            self.leave(end)
        return _Summary(
            result=frozenset(self.result),
            whole=frozenset(self.whole_result),
            pairs=frozenset(self.pairs),
            holds=frozenset(self.held_pairs),
            changes=frozenset(self.changed),
            doubled=frozenset(self.doubled_params),
            doubled_result=self.doubled_result,
        )

    def leave(self, state: _State) -> None:
        names = [_caller(n) for n, _ in self.params]
        for e in state.edges:
            idx = [names.index(n) for n in e if n in names]
            if len(idx) == 2:
                self.pairs.add(frozenset(idx))
        for a, b in state.holds:
            if a in names and b in names:
                self.held_pairs.add((names.index(a), names.index(b)))

    def type_of(self, name: str) -> PyrsType | None:
        return self.types.get(name.removesuffix(" (caller)"))

    def inner(self, ty: PyrsType) -> tuple[PyrsType, ...]:
        """Types of the objects directly inside an object of type `ty`."""
        if isinstance(ty, ClassType):
            return self.fields.get(ty.name, ())
        if isinstance(ty, OptionalType):
            return self.inner(ty.inner)
        if isinstance(ty, UnionType):
            return tuple(t for v in ty.variants for t in self.inner(v))
        return element_types(ty)

    def reachable(self, ty: PyrsType) -> set[PyrsType]:
        """`ty` and the types of all objects that can be inside it."""
        found: set[PyrsType] = set()
        todo = [ty]
        while todo:
            t = todo.pop()
            if t in found:
                continue
            found.add(t)
            todo += self.fields.get(t.name, ()) if isinstance(t, ClassType) else element_types(t)
            if isinstance(t, UnionType):
                todo += t.variants
        return found

    def has_two_paths(self, name: str, ty: PyrsType | None) -> bool:
        """Whether an object of type `ty` can be at two places inside the variable `name`."""
        outer = self.type_of(name)
        if outer is None or ty is None:
            return True
        kinds = self.kinds(ty)

        def paths(t: PyrsType, within: tuple[PyrsType, ...]) -> int:
            if t in within:
                return 2  # any number of them
            if isinstance(t, (OptionalType, UnionType)):
                return max((paths(k, within) for k in self.kinds(t)), default=0)
            count = int(t in kinds)
            if isinstance(t, ClassType):
                return count + sum(paths(f, (*within, t)) for f in self.fields.get(t.name, ()))
            if isinstance(t, TupleType):
                return count + sum(paths(e, (*within, t)) for e in t.elems)
            return count + 2 * sum(paths(e, (*within, t)) for e in element_types(t))

        return paths(outer, ()) > 1

    def can_contain(self, outer: PyrsType | None, ty: PyrsType) -> bool:
        """Whether an object of type `ty` can be somewhere inside one of type `outer`."""
        if outer is None:
            return True
        inside = set().union(*(self.reachable(t) for t in self.inner(outer)))
        return bool(self.kinds(ty) & inside)

    def affects(self, change: _Change, name: str) -> bool:
        """Whether an object inside the variable `name` can be of the type that changes."""
        ty = self.type_of(name)
        return change.ty is None or ty is None or change.ty in self.reachable(ty)

    # --- errors ---

    def fail(self, node: object, message: str, hint: str) -> PyrsCompileError:
        line = next(
            (n.lineno for n in walk(node) if isinstance(n, VarExpr) and n.lineno is not None),
            None,
        )
        message, hint = _readable(message), _readable(hint)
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
                key = self.method_key(expr.receiver, expr.field_name)
                return self.call(key, (owner,), expr.ty, scope)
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
            found = self.contents(expr.iterable, scope)
            if expr.default is not None:
                found |= self.sources(expr.default, scope)[0]
            return found, expr.pick is not None
        if isinstance(expr, BinOpExpr):
            return self.contents(expr.left, scope) | self.contents(expr.right, scope), False
        if isinstance(expr, (ListCompExpr, SetCompExpr)):
            inner = scope | {expr.target: self.contents(expr.iterable, scope)}
            return self.sources(expr.elt, inner)[0], False
        if isinstance(expr, GenReduceExpr):
            inner = scope | {expr.target: self.contents(expr.iterable, scope)}
            found = self.sources(expr.elt, inner)[0]
            if expr.default is not None:
                found |= self.sources(expr.default, scope)[0]
            return found, bool(found)
        if isinstance(expr, DictCompExpr):
            held = self.contents(expr.iterable, scope)
            inner = scope | {expr.key_target: held}
            if expr.val_target is not None:
                inner[expr.val_target] = held
            return self.sources(expr.val_expr, inner)[0], False
        if isinstance(expr, MethodCallExpr):
            if isinstance(expr.receiver.ty, ClassType):
                key = self.method_key(expr.receiver, expr.method)
                return self.call(key, (expr.receiver, *expr.args), expr.ty, scope)
            found = self.contents(expr.receiver, scope)
            for a in expr.args:
                found |= self.sources(a, scope)[0]
            if expr.method in ("pop", "pop_opt", "popitem", "popleft"):
                root = place_root(expr.receiver)
                if root is None or root in scope or not isinstance(expr.receiver, VarExpr):
                    return found, bool(found)
                if root in self.state.doubled:
                    return found, True
                # The element has left this container, but others may still hold it.
                others = self.state.neighbours(root)
                kept = any(self.can_contain(self.type_of(n), expr.ty) for n in others)
                return (found - {root}) | others, kept
            return found, expr.method in ("get", "setdefault") and bool(found)
        if isinstance(expr, StaticMethodCallExpr):
            return self.call(f"{expr.class_name}.{expr.method}", expr.args, expr.ty, scope)
        if isinstance(expr, CallExpr):
            if not expr.is_builtin:
                return self.call(expr.func_name, expr.args, expr.ty, scope)
            if expr.func_name == "__deepcopy":
                return set(), False
            if is_view(expr):
                return self.sources(expr.args[0], scope)[0], True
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

    def whole(self, expr: Expr, scope: frozenset[str], *, spread: bool = False) -> set[str]:
        """Variables whose own object is the value of `expr` or is contained in it.

        With `spread`, only the elements of the value count, not the value itself.
        """
        if not is_mutable(expr.ty):
            return set()
        if spread and not any(is_mutable(t) for t in self.inner(expr.ty)):
            return set()
        if isinstance(expr, CallExpr) and expr.is_builtin and expr.func_name == "__deepcopy":
            return set()
        if isinstance(expr, CallExpr) and expr.func_name.startswith("np:"):
            return self.whole(expr.args[0], scope) if is_view(expr) else set()
        if isinstance(expr, VarExpr):
            if expr.name in scope:
                return set()
            held = self.state.held(expr.name)
            if not spread:
                return held | {expr.name}
            # Other names for this very object are not among its elements.
            inside = set().union(*(self.reachable(t) for t in self.inner(expr.ty)))
            return {
                n
                for n in held
                if n not in self.state.holders(expr.name) or self.kinds(self.type_of(n)) & inside
            }
        if isinstance(expr, (IndexExpr, FieldAccessExpr)):
            owner = expr.value if isinstance(expr, IndexExpr) else expr.receiver
            return self.whole(owner, scope, spread=True)
        if isinstance(expr, (SomeExpr, UnwrapOptExpr, UnionWrapExpr, UnionUnwrapExpr)):
            return self.whole(expr.value, scope, spread=spread)
        if isinstance(expr, IfExpExpr):
            return self.whole(expr.body, scope, spread=spread) | self.whole(
                expr.orelse, scope, spread=spread
            )
        if isinstance(expr, SliceExpr):
            return self.whole(expr.value, scope, spread=True)
        if isinstance(expr, SortedCallExpr):
            inside = self.whole(expr.iterable, scope, spread=True)
            if expr.default is not None:
                inside |= self.whole(expr.default, scope, spread=spread)
            return inside
        if isinstance(expr, BinOpExpr):
            return self.whole(expr.left, scope, spread=True) | self.whole(
                expr.right, scope, spread=True
            )
        if isinstance(expr, GenReduceExpr):
            inside = self.whole(expr.iterable, scope, spread=True)
            if expr.default is not None:
                inside |= self.whole(expr.default, scope, spread=spread)
            return inside | self.whole(expr.elt, scope | {expr.target}, spread=spread)
        if isinstance(expr, (ListCompExpr, SetCompExpr)):
            inside = self.whole(expr.iterable, scope, spread=True)
            return inside | self.whole(expr.elt, scope | {expr.target})
        if isinstance(expr, DictCompExpr):
            names = {expr.key_target} | ({expr.val_target} if expr.val_target else set())
            inside = self.whole(expr.iterable, scope, spread=True)
            return inside | self.whole(expr.val_expr, scope | names)
        target = self.callee(expr)
        if target is not None:
            key, args = target
            summary = self.summaries.get(key, _Summary())
            found = set()
            for i in summary.result | summary.whole:
                if i < len(args):
                    found |= self.whole(args[i], scope, spread=i not in summary.whole)
            return found
        if isinstance(expr, MethodCallExpr):
            found = self.whole(expr.receiver, scope, spread=True)
            return found.union(*(self.whole(a, scope) for a in expr.args))
        if isinstance(expr, CallExpr):
            alone = len(expr.args) == 1
            return set().union(*(self.whole(a, scope, spread=alone) for a in expr.args))
        return set().union(*(self.whole(p, scope) for p in self.parts(expr)))

    @staticmethod
    def parts(expr: Expr) -> tuple[Expr, ...]:
        """Expressions whose values a literal or constructor call puts into the new object."""
        if isinstance(expr, ConstructExpr):
            return expr.args
        return tuple(getattr(expr, "elements", ())) + tuple(getattr(expr, "values", ()))

    def callee(self, expr: object) -> tuple[str, tuple[Expr, ...]] | None:
        """Key of the compiled function an expression calls, and all arguments including self."""
        if isinstance(expr, MethodCallExpr) and isinstance(expr.receiver.ty, ClassType):
            return self.method_key(expr.receiver, expr.method), (expr.receiver, *expr.args)
        if isinstance(expr, FieldAccessExpr) and expr.is_property:
            return self.method_key(expr.receiver, expr.field_name), (expr.receiver,)
        if isinstance(expr, StaticMethodCallExpr):
            return f"{expr.class_name}.{expr.method}", expr.args
        if isinstance(expr, CallExpr) and not expr.is_builtin:
            return expr.func_name, expr.args
        return None

    def overlap(self, a: Expr, b: Expr) -> bool:
        """Whether two expressions may give the same object, or one that is inside the other."""
        if (
            isinstance(a, IndexExpr)
            and isinstance(b, IndexExpr)
            and isinstance(a.index, ConstExpr)
            and isinstance(b.index, ConstExpr)
            and a.index.value != b.index.value
        ):
            return False
        in_a, in_b = self.sources(a, {})[0], self.sources(b, {})[0]
        if in_a & in_b:
            return True
        holds = self.state.holds
        return any((x, y) in holds or (y, x) in holds for x in in_a for y in in_b)

    def doubles(self, expr: Expr, scope: frozenset[str] = frozenset()) -> bool:
        """Whether the value of `expr` may contain one mutable object in two places."""
        if not any(is_mutable(t) for t in self.reachable(expr.ty) - {expr.ty}):
            return False
        if isinstance(expr, VarExpr):
            return expr.name in self.state.doubled
        if isinstance(expr, GenReduceExpr):
            return self.doubles(expr.iterable, scope) or self.doubles(expr.elt, scope)
        if isinstance(expr, (ListCompExpr, SetCompExpr, DictCompExpr)):
            elt = expr.val_expr if isinstance(expr, DictCompExpr) else expr.elt
            names = set(scope)
            for attr in ("target", "key_target", "val_target"):
                names |= {getattr(expr, attr, None) or ""}
            outside = self.sources(elt, {n: set() for n in names})[0]
            return bool(outside) or self.doubles(expr.iterable, scope) or self.doubles(elt, scope)
        if isinstance(expr, BinOpExpr):
            if expr.op == BinOpKind.MULT:
                return True
            shared = self.contents(expr.left, {}) & self.contents(expr.right, {})
            return bool(shared) or self.doubles(expr.left, scope) or self.doubles(expr.right, scope)
        target = self.callee(expr)
        if target is not None:
            summary = self.summaries.get(target[0], _Summary())
            used = [target[1][i] for i in sorted(summary.result) if i < len(target[1])]
            if summary.doubled_result:
                return True
        elif isinstance(expr, (MethodCallExpr, CallExpr)):
            used = [*expr.args, *([expr.receiver] if isinstance(expr, MethodCallExpr) else [])]
        else:
            used = list(self.parts(expr))
            for attr in ("value", "receiver", "iterable", "body", "orelse"):
                nested = getattr(expr, attr, None)
                if isinstance(nested, Expr):
                    if self.doubles(nested, scope):
                        return True
        if any(self.doubles(u, scope) for u in used):
            return True
        return any(self.overlap(a, b) for i, a in enumerate(used) for b in used[i + 1 :])

    @staticmethod
    def method_key(receiver: Expr, method: str) -> str:
        assert isinstance(receiver.ty, ClassType)
        return f"{receiver.ty.name}.{method}"

    def call(
        self,
        key: str,
        args: tuple[Expr, ...],
        ty: PyrsType,
        scope: dict[str, set[str]],
    ) -> tuple[set[str], bool]:
        found: set[str] = set()
        for i in self.summaries.get(key, _Summary()).result:
            if i < len(args):
                found |= self.sources(args[i], scope)[0]
        # A constructor's result holds its arguments, but cannot be a part of them.
        return found, any(self.can_contain(self.type_of(n), ty) for n in found)

    # --- statements ---

    def bind(self, name: str, ty: PyrsType, value: Expr, state: _State) -> None:
        self.state = state
        plain = value
        while isinstance(plain, (SomeExpr, UnwrapOptExpr, UnionWrapExpr, UnionUnwrapExpr)):
            plain = plain.value
        if isinstance(plain, VarExpr) and plain.name == name:
            return
        found, element = self.sources(value, {})
        whole = self.whole(value, frozenset()) - {name}
        doubled = self.doubles(value)
        # A new object only contains the others; anything else may be one of them.
        same: set[str] = set()
        if not isinstance(value, _BUILDS):
            for v in whole:
                if self.kinds(self.type_of(v)) & self.kinds(ty):
                    same.add(v)
        owners = state.owners(plain.name) if isinstance(plain, VarExpr) else set()
        if isinstance(plain, VarExpr):
            element = plain.name in state.elements
        self.bind_from(name, ty, found, element, state)
        if not is_mutable(ty):
            return
        state.hold(name, whole)
        for v in same:
            state.holds.add((v, name))
            for h in state.holders(v) - {name}:
                state.holds.add((h, name))
        state.params |= {(name, o) for o in owners}
        if doubled:
            state.doubled.add(name)

    @staticmethod
    def kinds(ty: PyrsType | None) -> set[PyrsType]:
        if isinstance(ty, OptionalType):
            return _Checker.kinds(ty.inner)
        if isinstance(ty, UnionType):
            return set(ty.variants)
        return set() if ty is None else {ty}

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
        self.state = state
        found = self.contents(value, {}) if spreads else self.sources(value, {})[0]
        whole = self.whole(value, frozenset(), spread=spreads)
        doubled = self.doubles(value)
        if found and (root in found or any(frozenset((root, f)) in state.edges for f in found)):
            doubled = True
        if doubled:
            self.mark_doubled(root, state)
        if found:
            for name in {root} | state.holders(root):
                state.link(name, found - {root, name})
            state.hold(root, whole)

    def replace(self, target: str, value: Expr, state: _State) -> None:
        """`value` takes the place that `target` came from."""
        self.state = state
        found = self.sources(value, {})[0] - {target}
        found -= state.holders(target)
        for name in {target} | state.holders(target):
            state.link(name, found - {name})
        state.hold(target, self.whole(value, frozenset()) - {target})
        if self.doubles(value):
            self.mark_doubled(target, state)

    def mark_doubled(self, root: str, state: _State) -> None:
        for name in {root} | state.holders(root):
            state.doubled.add(name)
            owners = state.owners(name)
            if name.endswith(" (caller)"):
                owners = {name.removesuffix(" (caller)")}
            self.doubled_params |= {self.index[o] for o in owners}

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

    def changes(self, node: object) -> Iterator[_Change]:
        """Every in-place change made by an expression or statement, including inside calls."""
        local = _comprehensions(node)
        for m in find_mutations(node, call_modes=self.call_modes, self_mut=self.self_mut):
            n = m.node
            if m.kind in ("rebind", "call"):
                continue
            if m.root in local:
                yield from self.element_changes(node, m.root, n, local)
                continue
            ty: PyrsType | None = None
            if isinstance(n, MethodCallExpr):
                if isinstance(n.receiver.ty, ClassType):
                    continue
                ty = n.receiver.ty
            elif isinstance(n, PlaceAssignStmt):
                place = n.place
                ty = (place.value if isinstance(place, IndexExpr) else place.receiver).ty
            elif not isinstance(n, IndexFieldAssignStmt):
                ty = n.target_ty if isinstance(n, ReplaceStmt) else self.types.get(m.root)
            if isinstance(ty, ArrayType):
                # Rows and other parts of the array show the change as well.
                yield _Change(m.root, None, True, n)
                continue
            yield _Change(m.root, ty, m.deep, n)
        for n in walk(node):
            target = self.callee(n)
            if target is None:
                continue
            key, args = target
            modes = self.call_modes(n) if isinstance(n, CallExpr) else ()
            for change in self.summaries.get(key, _Summary()).changes:
                i = change.index
                if i >= len(args):
                    continue
                self.check_overlap(n, args, i, change.ty)
                if is_view(args[i]):
                    raise self.fail(
                        n,
                        f"'{key}()' would change a part of an array through its argument",
                        "Pass the whole array and the positions to change",
                    )
                root = place_root(args[i])
                is_self = i == 0 and isinstance(n, (MethodCallExpr, FieldAccessExpr))
                by_value = modes[i] == ParamMode.OWNED if i < len(modes) else not is_self
                lost = f"{key}()" if change.lost or by_value or root is None else ""
                deep = change.deep or change.lost or not isinstance(args[i], VarExpr)
                scope = {name: {name} for name in local}
                for name in [root] if root is not None else self.sources(args[i], scope)[0]:
                    if name in local:
                        yield from self.element_changes(node, name, n, local)
                    else:
                        yield _Change(name, change.ty, deep, n, lost)

    def element_changes(
        self, node: object, name: str, change: object, local: dict[str, _Comprehension]
    ) -> Iterator[_Change]:
        """Changes of `name`, a variable of a comprehension: they are made to copies of elements.

        That goes unnoticed if nothing looks at the elements again.
        """
        outer = {name}
        iterables = []
        todo = [name]
        while todo:
            made_by = local[todo.pop()]
            iterables.append(made_by.iterable)
            if isinstance(made_by, SortedCallExpr) or self.doubles(made_by.iterable, set(local)):
                raise self.lost_change(change, name)
            scope = {n: {n} for n in local}
            found = self.contents(made_by.iterable, scope) - outer
            outer |= found
            todo += found & local.keys()
        sources = outer - local.keys()
        near = outer.union(*(self.state.neighbours(s) | self.state.holders(s) for s in sources))
        first = {id(n) for it in iterables for n in walk(it)}
        for n in walk(node):
            if isinstance(n, VarExpr) and n.name in near - {name} and id(n) not in first:
                raise self.lost_change(change, name)
        for source in sources:
            yield _Change(source, None, True, change, _readable(name))

    def lost_change(self, node: object, name: str) -> PyrsCompileError:
        return self.fail(
            node,
            f"'{name}' is a copy of an element here, so changing it would not change the element",
            "Use a 'for' loop",
        )

    def check_overlap(
        self, node: object, args: tuple[Expr, ...], i: int, ty: PyrsType | None
    ) -> None:
        for j, other in enumerate(args):
            if j == i or not is_mutable(other.ty):
                continue
            if ty is not None and ty not in self.reachable(other.ty):
                continue
            a, b = self.sources(args[i], {})[0], self.sources(other, {})[0]
            if isinstance(node, CallExpr) and are_apart(node, i, j, self.effects_of):
                if not a & self.state.doubled:
                    continue
            linked = any(frozenset((x, y)) in self.state.edges for x in a for y in b)
            if linked or self.overlap(args[i], other):
                raise self.fail(
                    node,
                    "One object is passed twice to a call that changes it through a mutable "
                    "parameter",
                    "Pass a '.copy()' for the argument that should stay unchanged",
                )

    def mutate(self, c: _Change, state: _State) -> None:
        name = c.root
        if name in state.elements and not c.lost:
            raise self.fail(
                c.node,
                f"Cannot mutate '{name}' because it was copied from a container element",
                f"Mutating '{name}' would not update the container in compiled Rust. "
                "Mutate the element directly (e.g. xs[i].field = ... or xs[i].append(...)), "
                "or call '.copy()' if you want an independent copy.",
            )
        if c.deep and name in state.doubled and self.has_two_paths(name, c.ty):
            raise self.fail(
                c.node,
                f"Elements of '{name}' may be the same object, so changing one is ambiguous",
                "Store a '.copy()' of the element instead",
            )
        owners = state.owners(name)
        visible = bool(owners) and (
            not self.is_public or name == "self" or (name in owners and name in self.in_place)
        )
        if c.lost:
            # The callee got its own copy, so not even this variable sees the change.
            state.stale[name] = c.lost
            visible = False
        if visible:
            self.changed |= {_ParamChange(self.index[o], c.ty, c.deep) for o in owners}
        deep = c.deep or name in state.elements  # it is itself part of something else
        for other in state.neighbours(name) | state.holders(name):
            if (other, name) not in state.holds and not (deep and self.affects(c, other)):
                continue
            if other.endswith(" (caller)"):
                owner = other.removesuffix(" (caller)")
                if visible and owner in owners:
                    continue
                if not self.is_public:
                    self.changed.add(_ParamChange(self.index[owner], c.ty, True, lost=True))
                    continue
                raise self.fail(
                    c.node,
                    f"Changing '{name}' would also change the caller's argument '{owner}' "
                    "in CPython, but not in compiled code",
                    f"Build a new value, or copy the elements of '{owner}' that you change",
                )
            state.stale[other] = c.lost or name

    def effects(self, node: object, state: _State) -> None:
        """Apply reads, in-place changes and stores performed by an expression or statement."""
        self.state = state
        self.check_reads(node, state)
        for change in list(self.changes(node)):
            self.mutate(change, state)
        for n in walk(node):
            if isinstance(n, MethodCallExpr):
                root = place_root(n.receiver)
                if isinstance(n.receiver.ty, ClassType):
                    pass
                elif root is not None and n.method in (
                    "append", "extend", "insert", "update", "setdefault", "setdefault_append",
                    "set_slice", "add", "appendleft", "extendleft",
                ):  # fmt: skip
                    spreads = n.method in ("extend", "update", "set_slice", "extendleft")
                    for a in n.args:
                        self.store(root, a, state, spreads=spreads)
            target = self.callee(n)
            if target is not None:
                self.link_args(*target, state)

    def link_args(self, key: str, args: tuple[Expr, ...], state: _State) -> None:
        summary = self.summaries.get(key, _Summary())
        for i, j in summary.holds:
            root = place_root(args[i])
            if root is not None:
                if self.overlap(args[i], args[j]):
                    self.mark_doubled(root, state)
                for name in {root} | state.holders(root):
                    state.link(name, self.sources(args[j], {})[0] - {name})
                state.hold(root, self.whole(args[j], frozenset()))
        for i in summary.doubled:
            root = place_root(args[i])
            if root is not None:
                self.mark_doubled(root, state)
        for pair in summary.pairs:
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

        given = None
        if isinstance(stmt, (FieldAssignStmt, PlaceAssignStmt)):
            given = updated_argument(stmt)
        root = place_root(given[0].args[given[1]]) if given is not None else None
        outdated = root in state.stale
        self.effects(stmt, state)
        for seen in self.observers:
            seen.merge(state)  # a call may fail after it has changed something
        if given is not None and root is not None:
            # The call got this part of `root` and returns what takes its place.
            if not outdated:
                state.stale.pop(root, None)
            call, index = given
            rest = tuple(
                NoneExpr(ty=OptionalType(a.ty)) if i == index else a
                for i, a in enumerate(call.args)
            )
            self.store(root, replace(call, args=rest), state)
        elif isinstance(stmt, AssignStmt):
            self.bind(stmt.target, stmt.target_ty, stmt.value, state)
        elif isinstance(stmt, TupleUnpackStmt):
            parts = getattr(stmt.value, "elements", None)
            # All values are evaluated before the first variable changes.
            for i, ty in enumerate(stmt.target_tys):
                self.bind(f"{i} (new)", ty, parts[i] if parts else stmt.value, state)
                if parts is None and is_mutable(ty):
                    state.elements |= {f"{i} (new)"} if state.neighbours(f"{i} (new)") else set()
            for t in stmt.targets:
                state.forget(t)
            for i, (t, ty) in enumerate(zip(stmt.targets, stmt.target_tys, strict=True)):
                state.rename(f"{i} (new)", t)
                self.types[t] = ty
        elif isinstance(stmt, (IndexAssignStmt, FieldAssignStmt, IndexFieldAssignStmt)):
            self.store(stmt.target, stmt.value, state)
        elif isinstance(stmt, ReplaceStmt):
            self.replace(stmt.target, stmt.value, state)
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
                whole = self.whole(stmt.value, frozenset())
                for i, (name, _ty) in enumerate(self.params):
                    if _caller(name) in reach:
                        self.result.add(i)
                    if _caller(name) in whole:
                        self.whole_result.add(i)
                self.doubled_result |= self.doubles(stmt.value)
                if self.finals and is_mutable(stmt.value.ty):
                    kept = state.copy()
                    self.bind(_RETURNED, stmt.value.ty, stmt.value, kept)
                    self.finals[-1].append((kept, stmt.value))
            self.leave(state)
            return None
        elif isinstance(stmt, RaiseStmt):
            return None
        return state

    def try_stmt(self, stmt: TryStmt, state: _State) -> _State | None:
        # An exception may leave the body after any of its statements.
        raised = state.copy()
        self.finals.append([])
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
        returning = self.finals.pop()
        if stmt.finalbody:
            self.block(stmt.finalbody, failed)
            out = self.block(stmt.finalbody, out)
            for kept, value in list(returning):
                end = self.block(stmt.finalbody, kept)
                if end is not None and _RETURNED in end.stale:
                    raise self.fail(
                        value,
                        "The 'finally' block changes the value that is being returned",
                        "Return a copy, or change it before the 'return'",
                    )
        if self.finals:
            self.finals[-1] += returning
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
                self.state = entry
                found = self.contents(it, {})
                whole = self.whole(it, frozenset(), spread=True) - {name}
                doubled = self.doubles(it)
                self.bind_from(name, ty, found, True, entry)
                if is_mutable(ty):
                    entry.hold(name, whole)
                    entry.doubled |= {name} if doubled else set()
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

    def check_iterated_field(self, stmt: _LoopStmt, source: Expr, key: str) -> None:
        """The same for a dict or set in a field, where only assigning to current keys is fine."""

        def sets_key(s: object) -> bool:
            return (
                isinstance(s, PlaceAssignStmt)
                and isinstance(s.place, IndexExpr)
                and s.place.value == source
                and isinstance(s.place.index, VarExpr)
                and s.place.index.name == key
            )

        def scan(body: tuple[Stmt, ...], leaves: bool) -> None:
            exits = leaves or (
                bool(body) and isinstance(body[-1], (BreakStmt, ReturnStmt, RaiseStmt))
            )
            for s in body:
                nested = [b for b in _nested_bodies(s) if b]
                for b in nested:
                    scan(b, exits and not isinstance(s, _LOOPS))
                checked: object = s
                if nested:
                    checked = tuple(getattr(s, a, None) for a in ("test", "iterable", "dict_expr"))
                if exits or sets_key(s):
                    continue
                nodes = [
                    m.node
                    for m in find_mutations(
                        checked, call_modes=self.call_modes, self_mut=self.self_mut
                    )
                    if not all(_inside_element(p, source) for p in _changed_places(m.node))
                ]
                change = iteration_changes(
                    tuple(nodes),
                    source,
                    call_modes=self.call_modes,
                    self_mut=self.self_mut,
                    effects=self.effects_of,
                )
                if change.in_place:
                    raise self.fail(
                        s,
                        "The dict or set may change size while it is being iterated",
                        "Iterate over a copy: list(...)",
                    )

        scan(stmt.body, False)

    def check_iterated(self, stmt: _LoopStmt) -> None:
        """CPython raises when a dict or set changes size while it is being iterated."""
        for it in (
            *(getattr(stmt, "iterables", ())),
            *([stmt.iterable] if isinstance(stmt, (ForEachStmt, ForEnumerateStmt)) else []),
        ):
            change = iteration_changes(
                stmt.body,
                it,
                call_modes=self.call_modes,
                self_mut=self.self_mut,
                effects=self.effects_of,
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
        if isinstance(source, CallExpr) and source.func_name == "__deque_list":
            source = source.args[0]
        if not isinstance(source.ty, (DictType, SetType, DequeType)):
            return
        if not isinstance(source, VarExpr):
            self.check_iterated_field(stmt, source, key)
            return

        def scan(body: tuple[Stmt, ...], leaves: bool) -> None:
            exits = leaves or (
                bool(body) and isinstance(body[-1], (BreakStmt, ReturnStmt, RaiseStmt))
            )
            for s in body:
                nested = [b for b in _nested_bodies(s) if b]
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


_Comprehension = ListCompExpr | SetCompExpr | DictCompExpr | GenReduceExpr | SortedCallExpr


def _comprehensions(node: object) -> dict[str, _Comprehension]:
    """The variables of all comprehensions and key functions inside `node`."""
    found: dict[str, _Comprehension] = {}
    for n in walk(node):
        if isinstance(n, _Comprehension):
            for attr in ("target", "key_target", "val_target", "key_param"):
                name = getattr(n, attr, None)
                if name is not None:
                    found[name] = n
    return found


class SharingError(PyrsCompileError):
    """A change that another name for the same object would have to show."""

    def __init__(
        self,
        error: PyrsCompileError,
        function: FunctionIR,
        call_modes: Callable[[CallExpr], tuple[ParamMode, ...]],
        effects: Effects,
    ) -> None:
        super().__init__(
            error.message,
            filename=error.filename,
            lineno=error.lineno,
            col_offset=error.col_offset,
            end_col_offset=error.end_col_offset,
            source_line=error.source_line,
            hint=error.hint,
        )
        self.function = function
        self.call_modes = call_modes
        self.effects = effects


def _nested_bodies(s: Stmt) -> tuple[tuple[Stmt, ...], ...]:
    return (
        getattr(s, "body", ()),
        getattr(s, "orelse", ()),
        getattr(s, "finalbody", ()),
        *(h.body for h in getattr(s, "handlers", ())),
    )


def _changed_places(node: object) -> list[Expr | None]:
    """The containers that a statement or call changes, None if unknown."""
    if isinstance(node, PlaceAssignStmt):
        place = node.place
        return [place.value if isinstance(place, IndexExpr) else place.receiver]
    if isinstance(node, MethodCallExpr):
        return [node.receiver]
    return [None]


def _inside_element(place: Expr | None, source: Expr) -> bool:
    """Whether `place` is an element of the container `source`, or a part of one."""
    while place is not None:
        if isinstance(place, IndexExpr) and place.value == source:
            return True
        place = getattr(place, "receiver", None) or getattr(place, "value", None)
    return False


def _is_helper(fn: FunctionIR) -> bool:
    """A method that is private by name; Python code cannot call it if that would be wrong."""
    name = (fn.method or "").rpartition(".")[2]
    return name.startswith("_") and not name.endswith("__")


def check_aliasing(
    module: ModuleIR,
    parsed: ParsedSource,
    *,
    call_modes: Callable[[CallExpr], tuple[ParamMode, ...]],
    self_mut: Callable[[str, str], bool],
    in_place: set[tuple[str, str]],
    effects: Effects,
) -> set[tuple[str, str]]:
    """Raise a compile error for code whose meaning depends on shared mutable objects.

    Returns the (function, parameter) pairs of private functions that change a copy of an argument
    which CPython would change itself.
    """
    units: list[tuple[str, FunctionIR]] = [(f.name, f) for f in module.functions]
    params = {f.name: [(p.name, p.ty) for p in f.params] for f in module.functions}
    fields = {c.name: tuple(f.ty for f in c.fields) for c in module.classes}
    constructors = {c.init: c.name for c in module.classes if c.init is not None}

    def doubled_classes(known: dict[str, _Summary]) -> frozenset[str]:
        """Classes whose instances may hold one object in two places."""
        found = {name for init, name in constructors.items() if known[init].doubled_result}
        for key, summary in known.items():
            types = [params[key][i][1] for i in summary.doubled]
            found |= {t.name for t in types if isinstance(t, ClassType)}
        return frozenset(found)

    summaries: dict[str, _Summary] = {}
    doubled: frozenset[str] = frozenset()
    while True:
        updated: dict[str, _Summary] = {}
        for key, fn in units:
            checker = _Checker(
                parsed,
                params[key],
                fn.body,
                is_public=not fn.is_private or (fn.from_python and not _is_helper(fn)),
                summaries=summaries,
                call_modes=call_modes,
                self_mut=self_mut,
                in_place=frozenset(p for f, p in in_place if f == key),
                fields=fields,
                doubled_classes=doubled,
                effects=effects,
            )
            try:
                updated[key] = checker.run()
            except PyrsCompileError as exc:
                raise SharingError(exc, fn, call_modes, effects) from None
        if updated == summaries and doubled_classes(updated) == doubled:
            return {
                (key, params[key][c.index][0])
                for key, summary in summaries.items()
                for c in summary.changes
                if c.lost
            }
        summaries, doubled = updated, doubled_classes(updated)
