"""Variables that stand for an element of a container: `acc = self.accounts[name]`.

Compiled values are copies, so changing `acc` would leave the container as it was. When a function
does that, `acc` is compiled as the position of the element instead, and every use of it as
`self.accounts[<position>]`. The same goes for loop variables, for `d.get(k)`, and for new objects
from the moment they are stored: `row = []`, `rows.append(row)`, `row.append(1)`.

A position is only as good as the container is stable. If elements may have moved or been replaced
before the variable is used again, the function is left alone and the original error stands.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import dataclass, field, fields, is_dataclass, replace
from typing import Any

from pyrs.frontend.effects import ANYTHING, Effects, field_below, iteration_changes
from pyrs.ir import (
    AssignStmt,
    AugAssignStmt,
    BinOpExpr,
    BinOpKind,
    BoolOpExpr,
    BoolOpKind,
    BreakStmt,
    CallExpr,
    ClassType,
    CmpOpKind,
    CompareExpr,
    ConstExpr,
    ContinueStmt,
    DeclLocalStmt,
    DelSubscriptStmt,
    DequeType,
    DictCompExpr,
    DictType,
    Expr,
    ExprStmt,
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
    ListType,
    MethodCallExpr,
    NoneExpr,
    OptionalType,
    ParamMode,
    PassStmt,
    PlaceAssignStmt,
    PositionExpr,
    PyrsType,
    RaiseStmt,
    ReplaceStmt,
    ReturnStmt,
    SetCompExpr,
    SomeExpr,
    Stmt,
    TryStmt,
    TupleUnpackStmt,
    Type,
    UnionUnwrapExpr,
    UnwrapOptExpr,
    VarExpr,
    WhileStmt,
    find_mutations,
    is_mutable,
    place_root,
    walk,
)

CallModes = Callable[[CallExpr], tuple[ParamMode, ...]]
_FOR = (ForRangeStmt, ForEachStmt, ForEnumerateStmt, ForZipStmt, ForDictItemsStmt)
_COMPREHENSIONS = (ListCompExpr, SetCompExpr, DictCompExpr, GenReduceExpr)
_KEEP_ORDER = frozenset({"append", "extend", "setdefault", "add"})


class _NotPossible(Exception):
    pass


@dataclass(frozen=True)
class _Binding:
    """One way the variable gets its value; `container` is None for a value of its own."""

    where: int
    container: Expr | None
    is_none: bool = False


_State = frozenset[tuple[_Binding, bool]]  # bindings that may be current, and if they are outdated


def _plain(expr: Expr) -> Expr:
    while isinstance(expr, (SomeExpr, UnwrapOptExpr)):
        expr = expr.value
    return expr


def _copied(node: Any) -> Any:
    """A copy in which every node is an object of its own."""
    if isinstance(node, tuple):
        return tuple(_copied(n) for n in node)
    if is_dataclass(node) and not isinstance(node, type) and type(node).__module__ == "pyrs.ir":
        if hasattr(node, "rust_type"):
            return node  # a type
        return replace(node, **{f.name: _copied(getattr(node, f.name)) for f in fields(node)})
    return node


def _mapped(node: Any, change: Callable[[Any], Any]) -> Any:
    """Rebuild `node` from the outside in; `change` returns a replacement or None to go on."""
    if isinstance(node, tuple):
        return tuple(_mapped(n, change) for n in node)
    if not is_dataclass(node) or isinstance(node, type) or hasattr(node, "rust_type"):
        return node
    done = change(node)
    if done is not None:
        return done
    parts = {f.name: getattr(node, f.name) for f in fields(node)}
    made = {k: _mapped(v, change) for k, v in parts.items()}
    return replace(node, **made) if any(made[k] is not v for k, v in parts.items()) else node


def _comp_targets(node: Any) -> dict[str, str]:
    names = {a: getattr(node, a, None) for a in ("target", "key_target", "val_target")}
    return {a: n for a, n in names.items() if isinstance(n, str)}


def _without_shadows(body: Any, name: str) -> Any:
    """Give comprehension variables called `name` another name."""
    count = 0

    def change(node: Any) -> Any:
        nonlocal count
        if not isinstance(node, _COMPREHENSIONS):
            return None
        hit = [a for a, n in _comp_targets(node).items() if n == name]
        if not hit:
            return None
        count += 1
        fresh = f"{name}__each{count}"

        def rename(n: Any) -> Any:
            return replace(n, name=fresh) if isinstance(n, VarExpr) and n.name == name else None

        source = _mapped(node.iterable, change)
        inner = {
            f.name: _mapped(getattr(node, f.name), rename)
            for f in fields(node)
            if f.name not in ("iterable", "default")
        }
        default = getattr(node, "default", None)
        if default is not None:
            inner["default"] = _mapped(default, change)
        return replace(node, **inner | dict.fromkeys(hit, fresh), iterable=source)

    return _mapped(body, change)


def _chain(place: Expr) -> Iterator[Expr]:
    """`place` and the places it is in, from the inside out."""
    while True:
        yield place
        if isinstance(place, FieldAccessExpr) and not place.is_property:
            place = place.receiver
        elif isinstance(place, (IndexExpr, UnwrapOptExpr, UnionUnwrapExpr)):
            place = place.value
        else:
            return


def _alike(a: Expr, b: Expr) -> bool:
    """Whether two places can be the same one, whatever their indices are."""
    while isinstance(a, (UnwrapOptExpr, UnionUnwrapExpr)):
        a = a.value
    while isinstance(b, (UnwrapOptExpr, UnionUnwrapExpr)):
        b = b.value
    if isinstance(a, VarExpr) and isinstance(b, VarExpr):
        return a.name == b.name
    if isinstance(a, FieldAccessExpr) and isinstance(b, FieldAccessExpr):
        return a.field_name == b.field_name and _alike(a.receiver, b.receiver)
    if isinstance(a, IndexExpr) and isinstance(b, IndexExpr):
        return _alike(a.value, b.value)
    return False


def _contains(outer: Expr, place: Expr) -> bool:
    """Whether `place` is `outer` or a part of it."""
    return any(_alike(outer, p) for p in _chain(place))


def _is_container(place: Expr) -> bool:
    """A list or dict whose elements can be found again by position."""
    if not isinstance(place.ty, (ListType, DictType)) or isinstance(place.ty, DequeType):
        return False
    elem = place.ty.value if isinstance(place.ty, DictType) else place.ty.elem
    if not is_mutable(elem) or place_root(place) is None:
        return False
    indices = [p.index for p in _chain(place) if isinstance(p, IndexExpr)]
    simple = (VarExpr, ConstExpr, PositionExpr)
    return all(isinstance(i, simple) for i in indices)


def _element_type(place: Expr) -> PyrsType:
    assert isinstance(place.ty, (ListType, DictType))
    return place.ty.value if isinstance(place.ty, DictType) else place.ty.elem


def _is_quiet(expr: Expr) -> bool:
    """Whether evaluating `expr` twice, or later, makes no difference."""
    return not any(isinstance(n, (CallExpr, MethodCallExpr)) for n in walk(expr))


def _is_none(expr: Expr) -> bool:
    return isinstance(expr, NoneExpr) or (isinstance(expr, ConstExpr) and expr.value is None)


def _int(value: int) -> ConstExpr:
    return ConstExpr(value, Type.INT)


def _builtin(name: str, *args: Expr, ty: PyrsType = Type.INT) -> CallExpr:
    return CallExpr(name, args, ty, is_builtin=True)


def _nested(stmt: Any) -> Iterator[tuple[Stmt, ...]]:
    for part in ("body", "orelse", "finalbody"):
        if block := getattr(stmt, part, None):
            yield block
    for h in getattr(stmt, "handlers", ()):
        yield h.body


@dataclass
class _Loop:
    breaks: _State = frozenset()
    continues: _State = frozenset()


@dataclass
class _Variable:
    """One variable of a function that is to be replaced by positions."""

    name: str
    body: tuple[Stmt, ...]
    call_modes: CallModes
    effects: Effects
    ty: PyrsType = field(init=False)
    uses: dict[int, _State] = field(default_factory=dict)
    loops: list[_Loop] = field(default_factory=list)
    raised: list[_State] = field(default_factory=list)
    temporaries: int = 0

    def __post_init__(self) -> None:
        self.at = f"{self.name}__at"
        types = {n.ty for n in walk(self.body) if isinstance(n, VarExpr) and n.name == self.name}
        types |= {
            n.target_ty
            for n in walk(self.body)
            if isinstance(n, AssignStmt) and n.target == self.name
        }
        types |= {ty for n in walk(self.body) for name, ty in _bound_types(n) if name == self.name}
        if len(types) != 1:
            raise _NotPossible
        self.ty = types.pop()

    # --- finding out where the variable can point ---

    def run(self) -> tuple[Stmt, ...]:
        self.body = _copied(_without_shadows(self.body, self.name))
        self.block(self.body, frozenset())
        containers = [b.container for state in self.uses.values() for b, _ in state]
        if all(c is None for c in containers):
            raise _NotPossible
        for state in self.uses.values():
            self.meaning(state)
        optional = isinstance(self.ty, OptionalType)
        start: Expr = NoneExpr(ty=OptionalType(Type.INT)) if optional else _int(0)
        ty: PyrsType = OptionalType(Type.INT) if optional else Type.INT
        declared = AssignStmt(self.at, start, ty, is_declaration=True, is_mut=True)
        body = self.rewritten(self.body)
        kept = any(
            getattr(n, "target", None) == self.name
            or (isinstance(n, VarExpr) and n.name == self.name)
            for n in walk(body)
        )
        if not kept:
            return (declared, *self.undeclared(body))
        value = DeclLocalStmt(self.name, self.ty, is_mut=True, needs_value=True)
        return (value, declared, *self.undeclared(body))

    def undeclared(self, body: tuple[Stmt, ...]) -> tuple[Stmt, ...]:
        """`body` without declarations of the variable, whose own values are declared in front."""

        def change(n: Any) -> Any:
            if isinstance(n, DeclLocalStmt) and n.name == self.name:
                return PassStmt()
            if isinstance(n, AssignStmt) and n.target == self.name and n.is_declaration:
                return replace(n, is_declaration=False)
            return None

        done: tuple[Stmt, ...] = _mapped(body, change)
        return done

    def meaning(self, state: _State) -> Expr | None:
        """The container the variable points into, None if it has a value of its own."""
        real = [b for b, _ in state if not b.is_none]
        found = {b.container for b in real}
        if len(found) > 1 or (real and any(late for b, late in state if not b.is_none)):
            raise _NotPossible
        return found.pop() if found else None

    def use(self, node: object, state: _State) -> None:
        self.uses[id(node)] = self.uses.get(id(node), frozenset()) | state

    def look(self, node: object, state: _State) -> None:
        for n in walk(node):
            if isinstance(n, VarExpr) and n.name == self.name:
                self.use(n, state)

    def outdated(self, node: object, state: _State) -> _State:
        if all(b.container is None for b, _ in state):
            return state
        return frozenset(
            (b, late or (b.container is not None and self.moves(node, b.container)))
            for b, late in state
        )

    def moves(self, node: object, container: Expr) -> bool:
        """Whether running `node` can move or replace elements of `container`."""
        names = {n.name for n in walk(container) if isinstance(n, VarExpr)}
        for m in find_mutations(node, call_modes=self.call_modes, self_mut=lambda *_: False):
            n = m.node
            if m.kind == "rebind":
                if m.root in names:
                    return True
            elif m.root != place_root(container):
                continue
            elif isinstance(n, CallExpr):
                if any(self.call_moves(n, i, container) for i in range(len(n.args))):
                    return True
            elif isinstance(n, MethodCallExpr):
                if n.method not in _KEEP_ORDER and _contains(n.receiver, container):
                    return True
            elif isinstance(n, AugAssignStmt):
                if isinstance(n.target_ty, DictType):
                    return True
            elif self.assignment_moves(n, container):
                return True
        return False

    def call_moves(self, call: CallExpr, i: int, container: Expr) -> bool:
        modes = self.call_modes(call)
        arg = call.args[i]
        if i >= len(modes) or modes[i] != ParamMode.BORROW_MUT:
            return False
        below = field_below(arg, container)
        if below is not None:
            known = self.effects.get((call.func_name, i), ANYTHING)
            return any(f is None or below[0] in f for f in (known.replaces, known.changes))
        return _contains(arg, container)

    def assignment_moves(self, node: object, container: Expr) -> bool:
        root = VarExpr(place_root(container) or "", container.ty)
        if isinstance(node, (IndexAssignStmt, DelSubscriptStmt)):
            return _contains(root, container)
        if isinstance(node, FieldAssignStmt):
            place: Expr = FieldAccessExpr(root, node.field_name, node.field_ty)
        elif isinstance(node, IndexFieldAssignStmt):
            place = IndexExpr(root, node.index, node.container_ty.elem)
            place = FieldAccessExpr(place, node.field_name, node.field_ty)
        elif isinstance(node, PlaceAssignStmt):
            place = node.place
            if isinstance(place, IndexExpr) and _alike(place.value, container):
                return True
        else:
            return True
        return _contains(place, container)

    # --- statements ---

    def block(self, body: tuple[Stmt, ...], state: _State | None) -> _State | None:
        for stmt in body:
            if state is None:
                return None
            state = self.stmt(stmt, state)
        return state

    def binding(self, stmt: Stmt) -> _Binding | None:
        """What a statement makes the variable refer to, if it binds it."""
        name = self.name
        here = id(stmt)
        if isinstance(stmt, AssignStmt) and stmt.target == name:
            value = _plain(stmt.value)
            if _is_none(value):
                return _Binding(here, None, is_none=True)
            return _Binding(here, self.element_of(value))
        stored = self.stored_in(stmt)
        if stored is not None:
            return _Binding(here, stored)
        if isinstance(stmt, (ForEachStmt, ForEnumerateStmt, ForZipStmt, ForDictItemsStmt)):
            source = self.loop_container(stmt)
            return None if source is None else _Binding(here, source)
        return None

    def element_of(self, value: Expr) -> Expr | None:
        found = self.element_in(value)
        if found is not None and place_root(found) == self.name:
            raise _NotPossible  # `node = node.children[0]`
        if found is not None and not isinstance(value, IndexExpr):
            if isinstance(_element_type(found), OptionalType):
                return None  # None may be the element itself, or mean that there is none
        return found

    def element_in(self, value: Expr) -> Expr | None:
        if isinstance(value, IndexExpr) and _is_container(value.value):
            return value.value if _is_quiet(value.index) else None
        if (
            isinstance(value, MethodCallExpr)
            and value.method in ("get_opt", "setdefault")
            and _is_container(value.receiver)
            and isinstance(value.receiver.ty, DictType)
            and len(value.args) == (1 if value.method == "get_opt" else 2)
            and all(_is_quiet(a) for a in value.args)
        ):
            return value.receiver
        found = self.search(value)
        return found.iterable if found is not None else None

    @staticmethod
    def search(value: Expr) -> GenReduceExpr | None:
        """`next((x for x in xs if ...), None)`, which gives an element of `xs`."""
        if (
            isinstance(value, GenReduceExpr)
            and value.func == "next"
            and isinstance(_plain(value.elt), VarExpr)
            and _plain(value.elt).name == value.target  # type: ignore[union-attr]
            and (value.default is None or _is_none(value.default))
            and isinstance(value.iterable.ty, ListType)
            and _is_container(value.iterable)
        ):
            return value
        return None

    def stored_in(self, stmt: Stmt) -> Expr | None:
        """The container that `xs.append(v)` or `d[k] = v` puts the variable's value into."""
        container: Expr | None = None
        value: Expr | None = None
        if isinstance(stmt, ExprStmt) and isinstance(stmt.value, MethodCallExpr):
            call = stmt.value
            if call.method == "append" and len(call.args) == 1:
                container, value = call.receiver, call.args[0]
        elif isinstance(stmt, IndexAssignStmt):
            container, value = VarExpr(stmt.target, stmt.container_ty), stmt.value
            if not _is_quiet(stmt.index):
                return None
        elif isinstance(stmt, PlaceAssignStmt) and isinstance(stmt.place, IndexExpr):
            container, value = stmt.place.value, stmt.value
            if not _is_quiet(stmt.place.index):
                return None
        if container is None or value is None or not _is_container(container):
            return None
        plain = _plain(value)
        return container if isinstance(plain, VarExpr) and plain.name == self.name else None

    def loop_container(self, stmt: Any) -> Expr | None:
        """The container whose elements a loop binds the variable to."""
        source: Expr | None = None
        if isinstance(stmt, ForEachStmt) and stmt.target == self.name:
            source = stmt.iterable
            if isinstance(source, MethodCallExpr) and source.method == "values":
                source = source.receiver
            elif isinstance(source.ty, DictType):
                raise _NotPossible
        elif isinstance(stmt, ForEnumerateStmt) and stmt.val_target == self.name:
            source = stmt.iterable
        elif isinstance(stmt, ForDictItemsStmt) and stmt.val_target == self.name:
            source = stmt.dict_expr
        elif isinstance(stmt, ForZipStmt) and self.name in stmt.targets:
            if stmt.targets.count(self.name) > 1:
                raise _NotPossible
            source = stmt.iterables[stmt.targets.index(self.name)]
            others = [i for i in stmt.iterables if i is not source]
            if not all(_is_container(o) or place_root(o) for o in others):
                raise _NotPossible
        if source is None:
            return None
        if not _is_container(source):
            raise _NotPossible
        change = iteration_changes(
            stmt.body,
            source,
            call_modes=self.call_modes,
            self_mut=lambda *_: False,
            effects=self.effects,
        )
        names = {n.name for n in walk(source) if isinstance(n, VarExpr)}
        rebound = any(
            m.kind == "rebind" and m.root in names
            for m in find_mutations(
                stmt.body, call_modes=self.call_modes, self_mut=lambda *_: False
            )
        )
        if isinstance(source.ty, DictType):
            # A dict must not change size; its values may change.
            if rebound or self.changes_dict(stmt.body, source):
                raise _NotPossible
        elif rebound or (change.replaced and self.replaces(stmt.body, source)):
            raise _NotPossible
        return source

    def changes_dict(self, body: tuple[Stmt, ...], container: Expr) -> bool:
        for m in find_mutations(body, call_modes=self.call_modes, self_mut=lambda *_: False):
            n = m.node
            if m.root != place_root(container) or m.kind == "rebind":
                continue
            if isinstance(n, MethodCallExpr) and not _contains(n.receiver, container):
                continue
            if isinstance(n, CallExpr) and not any(
                self.call_moves(n, i, container) for i in range(len(n.args))
            ):
                continue
            if isinstance(n, PlaceAssignStmt) and not self.assignment_moves(n, container):
                continue
            if isinstance(n, (FieldAssignStmt, IndexFieldAssignStmt)):
                if not self.assignment_moves(n, container):
                    continue
            if isinstance(n, AugAssignStmt):
                return True
            return True
        return False

    def replaces(self, body: tuple[Stmt, ...], container: Expr) -> bool:
        """Whether the list itself may be exchanged, so that a loop goes on over the old one."""
        for m in find_mutations(body, call_modes=self.call_modes, self_mut=lambda *_: False):
            n = m.node
            if m.root != place_root(container) or m.kind == "rebind":
                continue
            if isinstance(n, CallExpr):
                for i, arg in enumerate(n.args):
                    below = field_below(arg, container)
                    known = self.effects.get((n.func_name, i), ANYTHING)
                    if below is not None and (
                        known.replaces is None
                        or below[0] in known.replaces
                        or (not below[1] and (known.changes is None or below[0] in known.changes))
                    ):
                        return True
            elif isinstance(n, MethodCallExpr):
                if _contains(n.receiver, container) and not _alike(n.receiver, container):
                    return True
            elif isinstance(n, PlaceAssignStmt):
                if _contains(n.place, container):
                    return True
            elif isinstance(n, FieldAssignStmt):
                if self.assignment_moves(n, container):
                    return True
            elif not isinstance(container, VarExpr) and self.assignment_moves(n, container):
                return True
        return False

    def stmt(self, stmt: Stmt, state: _State) -> _State | None:
        if isinstance(stmt, IfStmt):
            self.look(stmt.test, state)
            state = self.outdated(stmt.test, state)
            return _joined(self.block(stmt.body, state), self.block(stmt.orelse, state))
        if isinstance(stmt, WhileStmt):
            return self.loop(stmt, state, stmt.test, None)
        if isinstance(stmt, _FOR):
            header = tuple(
                getattr(stmt, a, None)
                for a in ("start", "stop", "step", "iterable", "iterables", "dict_expr")
            )
            self.look(header, state)
            state = self.outdated(header, state)
            bound = self.binding(stmt)
            if bound is None and self.name in _loop_targets(stmt):
                raise _NotPossible
            return self.loop(stmt, state, None, bound)
        if isinstance(stmt, TryStmt):
            return self.try_stmt(stmt, state)

        for attr in ("target", "name"):
            bound_name = getattr(stmt, attr, None)
            if bound_name == self.name and not isinstance(stmt, (AssignStmt, DeclLocalStmt)):
                if isinstance(stmt, (AugAssignStmt, ReplaceStmt, DelSubscriptStmt)):
                    raise _NotPossible
                self.use(stmt, state)
        if isinstance(stmt, TupleUnpackStmt) and self.name in stmt.targets:
            raise _NotPossible
        self.look(stmt, state)
        after = self.outdated(stmt, state)
        if after != state and not self.last_step_moves(stmt):
            # The variable may be read after the change within this very statement.
            self.look(stmt, after)
        for r in range(len(self.raised)):
            self.raised[r] |= after | state
        bound = self.binding(stmt)
        if bound is not None:
            if not isinstance(stmt, AssignStmt) and self.meaning(state) is not None:
                return after  # it is an element of something else already
            return frozenset({(bound, False)})
        if isinstance(stmt, (ReturnStmt, RaiseStmt)):
            return None
        if isinstance(stmt, BreakStmt):
            self.loops[-1].breaks |= state
            return None
        if isinstance(stmt, ContinueStmt):
            self.loops[-1].continues |= state
            return None
        return after

    @staticmethod
    def last_step_moves(stmt: Stmt) -> bool:
        """Whether the change is what the statement does after evaluating everything."""
        value = getattr(stmt, "value", None)
        if isinstance(value, (CallExpr, MethodCallExpr)):
            parts = [*value.args, *([value.receiver] if isinstance(value, MethodCallExpr) else [])]
            return all(_is_quiet(p) for p in parts)
        return not isinstance(value, Expr) or _is_quiet(value)

    def loop(self, stmt: Any, state: _State, test: Expr | None, bound: _Binding | None) -> _State:
        head = state
        while True:
            ctx = _Loop()
            self.loops.append(ctx)
            entry = head
            if test is not None:
                self.look(test, entry)
                entry = self.outdated(test, entry)
            start = frozenset({(bound, False)}) if bound is not None else entry
            end = self.block(stmt.body, start)
            self.loops.pop()
            merged = head | (end or frozenset()) | ctx.continues
            if merged == head:
                break
            head = merged
        after = self.block(stmt.orelse, head)
        return ctx.breaks | (after if after is not None else frozenset())

    def try_stmt(self, stmt: TryStmt, state: _State) -> _State | None:
        self.raised.append(state)
        end = self.block(stmt.body, state)
        seen = self.raised.pop()
        for r in range(len(self.raised)):
            self.raised[r] |= seen
        out = self.block(stmt.orelse, end)
        for h in stmt.handlers:
            if h.bind_name == self.name:
                raise _NotPossible
            out = _joined(out, self.block(h.body, seen))
        if stmt.finalbody:
            self.block(stmt.finalbody, seen | (out or frozenset()))
            return self.block(stmt.finalbody, out)
        return out

    # --- the new body ---

    def place(self, container: Expr) -> IndexExpr:
        at: Expr = VarExpr(self.at, Type.INT)
        if isinstance(self.ty, OptionalType):
            at = UnwrapOptExpr(value=VarExpr(self.at, OptionalType(Type.INT)), ty=Type.INT)
        return self.at_position(container, at)

    @staticmethod
    def at_position(container: Expr, at: Expr) -> IndexExpr:
        index = PositionExpr(at) if isinstance(container.ty, DictType) else at
        return IndexExpr(container, index, _element_type(container))

    def container_at(self, node: object) -> Expr | None:
        state = self.uses.get(id(node), frozenset())
        return self.meaning(state)

    def only_none(self, node: object) -> bool:
        state = self.uses.get(id(node), frozenset())
        return bool(state) and all(b.is_none for b, _ in state)

    def expr(self, node: Any) -> Any:
        """Replace the uses of the variable inside an expression."""

        def element(n: object) -> Expr | None:
            if isinstance(n, VarExpr) and n.name == self.name:
                return self.container_at(n)
            return None

        def change(n: Any) -> Any:
            optional = OptionalType(Type.INT)
            if isinstance(n, UnwrapOptExpr) and (c := element(n.value)) is not None:
                at = UnwrapOptExpr(VarExpr(self.at, optional), Type.INT, attr=n.attr)
                return self.at_position(c, at)
            if isinstance(n, CompareExpr) and element(n.left) is not None:
                if all(_is_none(c) for c in n.comparators):
                    return replace(n, left=VarExpr(self.at, optional))
            if (
                isinstance(n, CallExpr)
                and n.func_name == "bool"
                and isinstance(n.args[0].ty, OptionalType)
                and (c := element(n.args[0])) is not None
            ):
                known = CompareExpr(
                    VarExpr(self.at, optional),
                    (CmpOpKind.IS_NOT,),
                    (ConstExpr(None, Type.VOID),),
                    Type.BOOL,
                )
                if isinstance(_element_type(c), ClassType):
                    return known
                filled = _builtin("bool", self.place(c), ty=Type.BOOL)
                return BoolOpExpr(BoolOpKind.AND, (known, filled), Type.BOOL)
            c = element(n)
            if c is None:
                return None
            if not isinstance(self.ty, OptionalType):
                return self.place(c)
            missing = CompareExpr(
                VarExpr(self.at, optional),
                (CmpOpKind.IS,),
                (ConstExpr(None, Type.VOID),),
                Type.BOOL,
            )
            return IfExpExpr(
                test=missing,
                body=NoneExpr(ty=self.ty),
                orelse=SomeExpr(self.place(c), self.ty),
                ty=self.ty,
            )

        return _mapped(node, change)

    def temporary(self, kind: str) -> str:
        self.temporaries += 1
        return f"{self.name}__{kind}{self.temporaries}"

    def point(self, value: Expr) -> Stmt:
        """Make the variable refer to the element at position `value`."""
        ty: PyrsType = Type.INT
        if isinstance(self.ty, OptionalType):
            ty = OptionalType(Type.INT)
            if not isinstance(value.ty, OptionalType):
                value = SomeExpr(value, ty)
        elif isinstance(value.ty, OptionalType):
            raise _NotPossible
        return AssignStmt(self.at, value, ty, is_declaration=False, is_mut=False)

    def rewritten(self, body: tuple[Stmt, ...]) -> tuple[Stmt, ...]:
        out: list[Stmt] = []
        for stmt in body:
            out += self.new_stmt(stmt)
        return tuple(out)

    def new_stmt(self, stmt: Any) -> list[Stmt]:
        if isinstance(stmt, AssignStmt) and stmt.target == self.name:
            return self.new_assignment(stmt)
        if isinstance(stmt, (ForEachStmt, ForEnumerateStmt, ForZipStmt, ForDictItemsStmt)):
            if self.name in _loop_targets(stmt):
                return self.new_loop(stmt)
        target = self.uses.get(id(stmt))
        if target is not None and (c := self.meaning(target)) is not None:
            return [self.new_target(stmt, self.place(c))]
        nested = {
            part: self.rewritten(getattr(stmt, part))
            for part in ("body", "orelse", "finalbody")
            if getattr(stmt, part, None)
        }
        if isinstance(stmt, TryStmt):
            nested["handlers"] = tuple(
                replace(h, body=self.rewritten(h.body)) for h in stmt.handlers
            )
        rest = {
            f.name: self.expr(getattr(stmt, f.name))
            for f in fields(stmt)
            if f.name not in (*nested, "handlers", "body", "orelse", "finalbody")
        }
        made: list[Stmt] = [replace(stmt, **rest, **nested)]
        container = self.stored_in(stmt)
        if container is not None and self.stores_own_value(stmt):
            if isinstance(stmt, ExprStmt):
                last = BinOpExpr(BinOpKind.SUB, _builtin("len", container), _int(1), Type.INT)
                made.append(self.point(last))
            else:
                index = stmt.index if isinstance(stmt, IndexAssignStmt) else stmt.place.index
                made.append(self.point(_builtin("__position", container, index)))
        return made

    def stores_own_value(self, stmt: Stmt) -> bool:
        for n in walk(stmt):
            if isinstance(n, VarExpr) and n.name == self.name:
                return self.container_at(n) is None
        return False

    def new_target(self, stmt: Stmt, place: Expr) -> Stmt:
        if isinstance(stmt, FieldAssignStmt):
            target = FieldAccessExpr(place, stmt.field_name, stmt.field_ty, is_boxed=stmt.is_boxed)
            return PlaceAssignStmt(target, self.expr(stmt.value))
        if isinstance(stmt, IndexAssignStmt):
            ty = stmt.container_ty
            assert isinstance(ty, (ListType, DictType))
            elem = ty.value if isinstance(ty, DictType) else ty.elem
            target_at = IndexExpr(place, self.expr(stmt.index), elem)
            return PlaceAssignStmt(target_at, self.expr(stmt.value))
        if isinstance(stmt, IndexFieldAssignStmt):
            item = IndexExpr(place, self.expr(stmt.index), stmt.container_ty.elem)
            target = FieldAccessExpr(item, stmt.field_name, stmt.field_ty, is_boxed=stmt.is_boxed)
            return PlaceAssignStmt(target, self.expr(stmt.value))
        raise _NotPossible

    def new_assignment(self, stmt: AssignStmt) -> list[Stmt]:
        value = _plain(stmt.value)
        if _is_none(value):
            return [stmt, self.point(NoneExpr(ty=OptionalType(Type.INT)))]
        container = self.element_of(value)
        if container is None:
            return [replace(stmt, value=self.expr(stmt.value))]
        container = self.expr(container)
        if isinstance(value, IndexExpr):
            index = value.index.value if isinstance(value.index, PositionExpr) else value.index
            if isinstance(value.index, PositionExpr):
                return [self.point(self.expr(index))]
            return [self.point(_builtin("__position", container, self.expr(index)))]
        if isinstance(value, GenReduceExpr):
            return [self.point(self.first_match(value))]
        assert isinstance(value, MethodCallExpr)
        key = self.expr(value.args[0])
        if value.method == "get_opt":
            return [self.point(_builtin("__find", container, key, ty=OptionalType(Type.INT)))]
        missing = CompareExpr(key, (CmpOpKind.NOT_IN,), (container,), Type.BOOL)
        add = PlaceAssignStmt(
            IndexExpr(container, key, _element_type(container)), self.expr(value.args[1])
        )
        return [
            IfStmt(missing, (add,), ()),
            self.point(_builtin("__position", container, key)),
        ]

    def first_match(self, value: GenReduceExpr) -> Expr:
        container = self.expr(value.iterable)
        each = self.temporary("n")
        here = self.at_position(container, VarExpr(each, Type.INT))

        def change(n: Any) -> Any:
            return here if isinstance(n, VarExpr) and n.name == value.target else None

        ty: PyrsType = Type.INT if value.default is None else OptionalType(Type.INT)
        found: Expr = VarExpr(each, Type.INT)
        count = _builtin("__range", _int(0), _builtin("len", container), _int(1))
        return GenReduceExpr(
            func="next",
            target=each,
            target_ty=Type.INT,
            iterable=replace(count, ty=ListType(Type.INT)),
            elt=found if value.default is None else SomeExpr(found, ty),
            cond=None if value.cond is None else _mapped(self.expr(value.cond), change),
            ty=ty,
            default=None if value.default is None else NoneExpr(ty=ty),
        )

    def new_loop(self, stmt: Any) -> list[Stmt]:
        """A loop over positions; like CPython's, it notices when a list grows or shrinks."""
        step, here = self.temporary("next"), self.temporary("i")
        before: list[Stmt] = []
        backwards = isinstance(stmt, ForEachStmt) and stmt.reversed_iter
        sources = stmt.iterables if isinstance(stmt, ForZipStmt) else (self.loop_container(stmt),)
        sources = tuple(self.expr(s) for s in sources)
        counter = VarExpr(step, Type.INT)

        def let(name: str, value: Expr, *, mut: bool = False) -> Stmt:
            return AssignStmt(name, value, value.ty, is_declaration=True, is_mut=mut)

        size = _builtin("len", sources[0])
        first: Expr = _int(0)
        if backwards:
            first = BinOpExpr(BinOpKind.SUB, size, _int(1), Type.INT)
        before.append(let(step, first, mut=True))
        tests: list[Expr] = [
            CompareExpr(counter, (CmpOpKind.LT,), (_builtin("len", s),), Type.BOOL) for s in sources
        ]
        if backwards:
            tests.append(CompareExpr(counter, (CmpOpKind.GT_E,), (_int(0),), Type.BOOL))
        test = tests[0] if len(tests) == 1 else BoolOpExpr(BoolOpKind.AND, tuple(tests), Type.BOOL)
        body: list[Stmt] = [
            let(here, counter),
            AugAssignStmt(step, BinOpKind.SUB if backwards else BinOpKind.ADD, _int(1), Type.INT),
        ]
        at = VarExpr(here, Type.INT)
        if isinstance(stmt, ForEnumerateStmt):
            number: Expr = at
            if stmt.start is not None:
                offset = self.temporary("start")
                before.append(let(offset, self.expr(stmt.start)))
                number = BinOpExpr(BinOpKind.ADD, VarExpr(offset, Type.INT), at, Type.INT)
            body.append(let(stmt.idx_target, number, mut=stmt.idx_is_mut))
        elif isinstance(stmt, ForDictItemsStmt):
            key = _builtin("__key_at", sources[0], at, ty=stmt.key_ty)
            body.append(let(stmt.key_target, key, mut=stmt.key_is_mut))
        elif isinstance(stmt, ForZipStmt):
            for name, ty, source, mut in zip(
                stmt.targets, stmt.target_tys, sources, stmt.is_muts, strict=True
            ):
                if name != self.name:
                    body.append(let(name, IndexExpr(source, at, ty), mut=mut))
        body.append(self.point(at))
        return [
            *before,
            WhileStmt(test, (*body, *self.rewritten(stmt.body)), self.rewritten(stmt.orelse)),
        ]


def _joined(a: _State | None, b: _State | None) -> _State | None:
    if a is None or b is None:
        return b if a is None else a
    return a | b


def _bound_types(stmt: Any) -> Iterator[tuple[str, PyrsType]]:
    """The variables a loop over a container binds to its elements, with their types."""
    if isinstance(stmt, ForEachStmt):
        yield stmt.target, stmt.target_ty
    elif isinstance(stmt, (ForEnumerateStmt, ForDictItemsStmt)):
        yield stmt.val_target, stmt.val_ty
    elif isinstance(stmt, ForZipStmt):
        yield from zip(stmt.targets, stmt.target_tys, strict=True)


def _loop_targets(stmt: Any) -> set[str]:
    found: set[str] = set()
    for attr in ("target", "targets", "idx_target", "val_target", "key_target"):
        bound = getattr(stmt, attr, ())
        found.update((bound,) if isinstance(bound, str) else bound)
    return found


def _changed_names(fn: FunctionIR, call_modes: CallModes) -> list[str]:
    """Local variables that are changed in place, after the variables they get their value from."""
    params = {p.name for p in fn.params}
    names: list[str] = []
    todo = [
        m.root
        for m in find_mutations(fn.body, call_modes=call_modes, self_mut=lambda *_: False)
        if m.kind != "rebind" and m.root not in params
    ]
    while todo:
        name = todo.pop(0)
        if name in names:
            names.remove(name)
        elif len(names) > 50:
            break
        names.insert(0, name)
        for n in walk(fn.body):
            if isinstance(n, AssignStmt) and n.target == name:
                value = _plain(n.value)
                if isinstance(value, VarExpr) and value.name not in params | set(names):
                    todo.append(value.name)
    return names


def follow_elements(fn: FunctionIR, call_modes: CallModes, effects: Effects) -> FunctionIR | None:
    """`fn` with variables turned into positions where possible, None if there are none."""
    body = fn.body
    tried: set[str] = set()
    while True:
        # Replacing one variable shows which others are changed through it.
        names = _changed_names(replace(fn, body=body), call_modes)
        name = next((n for n in names if n not in tried), None)
        if name is None:
            return None if body is fn.body else replace(fn, body=body)
        tried.add(name)
        try:
            body = _Variable(name, body, call_modes, effects).run()
        except _NotPossible:
            continue
