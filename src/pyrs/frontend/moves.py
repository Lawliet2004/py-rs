"""Flow-sensitive move checking and inter-procedural borrow/mut-borrow inference."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

from pyrs.errors import PyrsCompileError
from pyrs.frontend.aliasing import SharingError, check_aliasing
from pyrs.frontend.cursors import find_cursors
from pyrs.frontend.effects import Effects, are_apart, field_effects
from pyrs.frontend.in_place import fixed_params, is_rows, is_writable, reshaped_params
from pyrs.frontend.lift import lift_methods
from pyrs.frontend.mirrors import holds_containers, is_writable_object
from pyrs.frontend.parser import ParsedSource
from pyrs.frontend.places import follow_elements
from pyrs.frontend.updating import NotUpdatable, drop_unused_self, update_in_place
from pyrs.ir import (
    MUTATING_METHODS,
    ArrayAllocExpr,
    ArrayAttrExpr,
    ArrayType,
    AssertStmt,
    AssignStmt,
    AugAssignStmt,
    BinOpExpr,
    BoolOpExpr,
    BreakStmt,
    CallExpr,
    ClassType,
    CompareExpr,
    ConstExpr,
    ConstRefExpr,
    ConstructExpr,
    ContinueStmt,
    DeclLocalStmt,
    DelSubscriptStmt,
    DequeType,
    DictCompExpr,
    DictLitExpr,
    Expr,
    ExprStmt,
    FieldAccessExpr,
    FieldAssignStmt,
    ForDictItemsStmt,
    ForEachStmt,
    ForEnumerateStmt,
    ForRangeStmt,
    ForZipStmt,
    FrozenSetType,
    FStringExpr,
    FStringPart,
    FunctionIR,
    GenReduceExpr,
    IfExpExpr,
    IfStmt,
    IndexAssignStmt,
    IndexExpr,
    IndexFieldAssignStmt,
    IsInstanceExpr,
    ListCompExpr,
    ListLitExpr,
    MathCallExpr,
    MathConstExpr,
    MethodCallExpr,
    ModuleIR,
    NoneExpr,
    ParamMode,
    PassStmt,
    PlaceAssignStmt,
    RaiseStmt,
    ReplaceStmt,
    ReturnStmt,
    SetCompExpr,
    SetLitExpr,
    SliceExpr,
    SomeExpr,
    SortedCallExpr,
    StaticMethodCallExpr,
    Stmt,
    TryStmt,
    TupleLitExpr,
    TupleUnpackStmt,
    UnaryOpExpr,
    UnionUnwrapExpr,
    UnionWrapExpr,
    UnwrapOptExpr,
    VarExpr,
    VarTupleType,
    WhileStmt,
    find_mutations,
    is_mutable,
    place_root,
    walk,
)


def _source_line(parsed: ParsedSource, lineno: int | None) -> str | None:
    if lineno is None or lineno < 1:
        return None
    lines = parsed.source.splitlines()
    if lineno <= len(lines):
        return lines[lineno - 1]
    return None


def _move_error(
    parsed: ParsedSource,
    var_name: str,
    use_line: int | None,
    moved_line: int | None,
) -> _MovedError:
    actual_use = (use_line + parsed.line_offset) if use_line is not None else None
    actual_moved = (moved_line + parsed.line_offset) if moved_line is not None else None
    where = f" (moved on line {actual_moved})" if actual_moved is not None else ""
    hint_where = f" on line {actual_moved}" if actual_moved is not None else ""
    error = _MovedError(
        f"Use of moved value '{var_name}'{where}",
        filename=parsed.filename,
        lineno=actual_use,
        source_line=_source_line(parsed, use_line),
        hint=f"Use '{var_name}.copy()'{hint_where} if you need to keep '{var_name}'",
    )
    error.name = var_name
    return error


def _stmt_always_exits(stmts: tuple[Stmt, ...]) -> bool:
    for stmt in stmts:
        if isinstance(stmt, (ReturnStmt, BreakStmt, ContinueStmt, RaiseStmt)):
            return True
        if isinstance(stmt, IfStmt):
            if stmt.orelse and _stmt_always_exits(stmt.body) and _stmt_always_exits(stmt.orelse):
                return True
    return False


def _infer_param_modes(
    functions: tuple[FunctionIR, ...],
    mut_class_methods: frozenset[tuple[str, str]] = frozenset(),
    keep: dict[str, frozenset[str]] | None = None,
) -> tuple[dict[str, dict[str, ParamMode]], dict[str, frozenset[str]]]:
    """Infer ParamMode (BORROW, BORROW_MUT, OWNED) for every move-type parameter via fixed-point.

    Also returns each function's variables that can be references, see cursors.py.
    """
    modes: dict[str, dict[str, ParamMode]] = {}
    func_map: dict[str, FunctionIR] = {fn.name: fn for fn in functions}

    for fn in functions:
        fn_modes: dict[str, ParamMode] = {}
        for p in fn.params:
            if p.ty.is_move_type:
                fn_modes[p.name] = ParamMode.BORROW
            else:
                fn_modes[p.name] = ParamMode.OWNED
        modes[fn.name] = fn_modes

    def promote(fn_name: str, param_name: str, target: ParamMode) -> bool:
        cur = modes[fn_name].get(param_name)
        if cur is None or cur == ParamMode.OWNED:
            return False
        if target == ParamMode.OWNED:
            modes[fn_name][param_name] = ParamMode.OWNED
            return True
        if target == ParamMode.BORROW_MUT and cur == ParamMode.BORROW:
            modes[fn_name][param_name] = ParamMode.BORROW_MUT
            return True
        return False

    def visit_expr(fn_name: str, expr: Expr, *, consumed: bool) -> bool:
        changed = False
        if isinstance(expr, VarExpr):
            if consumed:
                moved[fn_name].add(expr.name)
                if expr.ty.is_move_type and expr.name not in cursors[fn_name]:
                    changed |= promote(fn_name, expr.name, ParamMode.OWNED)
            return changed
        if isinstance(expr, (ConstExpr, ConstRefExpr, MathConstExpr, NoneExpr)):
            return False
        if isinstance(expr, SomeExpr):
            return visit_expr(fn_name, expr.value, consumed=consumed)
        if isinstance(expr, (UnwrapOptExpr, UnionWrapExpr, UnionUnwrapExpr)):
            return visit_expr(fn_name, expr.value, consumed=consumed)
        if isinstance(expr, IsInstanceExpr):
            return visit_expr(fn_name, expr.value, consumed=False)
        if isinstance(expr, UnaryOpExpr):
            return visit_expr(fn_name, expr.operand, consumed=False)
        if isinstance(expr, BinOpExpr):
            c1 = visit_expr(fn_name, expr.left, consumed=False)
            c2 = visit_expr(fn_name, expr.right, consumed=False)
            return c1 or c2
        if isinstance(expr, BoolOpExpr):
            for v in expr.values:
                changed |= visit_expr(fn_name, v, consumed=False)
            return changed
        if isinstance(expr, CompareExpr):
            changed |= visit_expr(fn_name, expr.left, consumed=False)
            for c in expr.comparators:
                changed |= visit_expr(fn_name, c, consumed=False)
            return changed
        if isinstance(expr, IfExpExpr):
            changed |= visit_expr(fn_name, expr.test, consumed=False)
            changed |= visit_expr(fn_name, expr.body, consumed=consumed)
            changed |= visit_expr(fn_name, expr.orelse, consumed=consumed)
            return changed
        if isinstance(expr, FStringExpr):
            for part in expr.parts:
                if isinstance(part, FStringPart):
                    changed |= visit_expr(fn_name, part.expr, consumed=False)
            return changed
        if isinstance(expr, (ListCompExpr, SetCompExpr)):
            changed |= visit_expr(fn_name, expr.iterable, consumed=False)
            if expr.cond is not None:
                changed |= visit_expr(fn_name, expr.cond, consumed=False)
            changed |= visit_expr(fn_name, expr.elt, consumed=True)
            return changed
        if isinstance(expr, DictCompExpr):
            changed |= visit_expr(fn_name, expr.iterable, consumed=False)
            if expr.cond is not None:
                changed |= visit_expr(fn_name, expr.cond, consumed=False)
            changed |= visit_expr(fn_name, expr.key_expr, consumed=True)
            changed |= visit_expr(fn_name, expr.val_expr, consumed=True)
            return changed
        if isinstance(expr, SortedCallExpr):
            changed |= visit_expr(fn_name, expr.iterable, consumed=False)
            if expr.reverse is not None:
                changed |= visit_expr(fn_name, expr.reverse, consumed=False)
            return changed
        if isinstance(expr, GenReduceExpr):
            changed |= visit_expr(fn_name, expr.iterable, consumed=False)
            if expr.cond is not None:
                changed |= visit_expr(fn_name, expr.cond, consumed=False)
            changed |= visit_expr(fn_name, expr.elt, consumed=expr.func == "next")
            if expr.default is not None:
                changed |= visit_expr(fn_name, expr.default, consumed=True)
            return changed
        if isinstance(expr, (ListLitExpr, TupleLitExpr, SetLitExpr)):
            for e in expr.elements:
                changed |= visit_expr(fn_name, e, consumed=True)
            return changed
        if isinstance(expr, DictLitExpr):
            for k, v in zip(expr.keys, expr.values, strict=True):
                changed |= visit_expr(fn_name, k, consumed=True)
                changed |= visit_expr(fn_name, v, consumed=True)
            return changed
        if isinstance(expr, IndexExpr):
            changed |= visit_expr(fn_name, expr.value, consumed=False)
            changed |= visit_expr(fn_name, expr.index, consumed=False)
            return changed
        if isinstance(expr, SliceExpr):
            changed |= visit_expr(fn_name, expr.value, consumed=False)
            if expr.start is not None:
                changed |= visit_expr(fn_name, expr.start, consumed=False)
            if expr.stop is not None:
                changed |= visit_expr(fn_name, expr.stop, consumed=False)
            if expr.step is not None:
                changed |= visit_expr(fn_name, expr.step, consumed=False)
            return changed
        if isinstance(expr, ArrayAllocExpr):
            for a in expr.args:
                changed |= visit_expr(fn_name, a, consumed=False)
            return changed
        if isinstance(expr, ArrayAttrExpr):
            return visit_expr(fn_name, expr.array, consumed=False)
        if isinstance(expr, ConstructExpr):
            for a in expr.args:
                changed |= visit_expr(fn_name, a, consumed=True)
            return changed
        if isinstance(expr, FieldAccessExpr):
            return visit_expr(fn_name, expr.receiver, consumed=False)
        if isinstance(expr, StaticMethodCallExpr):
            for a in expr.args:
                changed |= visit_expr(fn_name, a, consumed=True)
            return changed
        if isinstance(expr, MethodCallExpr):
            is_mut_method = expr.method in MUTATING_METHODS - {"__np_store"} or (
                isinstance(expr.receiver.ty, ClassType)
                and (expr.receiver.ty.name, expr.method) in mut_class_methods
            )
            if is_mut_method:
                changed |= visit_expr(fn_name, expr.receiver, consumed=False)
                for a in expr.args:
                    changed |= visit_expr(fn_name, a, consumed=True)
            else:
                changed |= visit_expr(fn_name, expr.receiver, consumed=False)
                for a in expr.args:
                    changed |= visit_expr(fn_name, a, consumed=False)
            return changed
        if isinstance(expr, MathCallExpr):
            for a in expr.args:
                changed |= visit_expr(fn_name, a, consumed=False)
            return changed
        if isinstance(expr, CallExpr):
            if expr.is_builtin:
                for a in expr.args:
                    changed |= visit_expr(fn_name, a, consumed=False)
                return changed
            callee = func_map.get(expr.func_name)
            if callee is None:
                for a in expr.args:
                    changed |= visit_expr(fn_name, a, consumed=True)
                return changed
            callee_modes = modes[callee.name]
            for a, p in zip(expr.args, callee.params, strict=True):
                pm = callee_modes[p.name]
                if pm == ParamMode.BORROW:
                    changed |= visit_expr(fn_name, a, consumed=False)
                elif pm == ParamMode.BORROW_MUT:
                    changed |= visit_expr(fn_name, a, consumed=False)
                else:
                    changed |= visit_expr(fn_name, a, consumed=True)
            return changed
        return False

    def visit_stmts(fn_name: str, stmts: tuple[Stmt, ...]) -> bool:
        changed = False
        for stmt in stmts:
            if isinstance(stmt, AssignStmt) and stmt.target in cursors[fn_name]:
                changed |= visit_expr(fn_name, stmt.value, consumed=False)
            elif isinstance(stmt, AssignStmt):
                changed |= visit_expr(fn_name, stmt.value, consumed=True)
                if stmt.target in modes[fn_name] and stmt.target_ty.is_move_type:
                    changed |= promote(fn_name, stmt.target, ParamMode.OWNED)
            elif isinstance(stmt, (FieldAssignStmt, ReplaceStmt)):
                changed |= visit_expr(fn_name, stmt.value, consumed=True)
            elif isinstance(stmt, IndexFieldAssignStmt):
                changed |= visit_expr(fn_name, stmt.index, consumed=False)
                changed |= visit_expr(fn_name, stmt.value, consumed=True)
            elif isinstance(stmt, DelSubscriptStmt):
                changed |= visit_expr(fn_name, stmt.index, consumed=False)
            elif isinstance(stmt, IndexAssignStmt):
                changed |= visit_expr(fn_name, stmt.index, consumed=False)
                changed |= visit_expr(fn_name, stmt.value, consumed=True)
            elif isinstance(stmt, PlaceAssignStmt):
                changed |= visit_expr(fn_name, stmt.place, consumed=False)
                changed |= visit_expr(fn_name, stmt.value, consumed=True)
            elif isinstance(stmt, TupleUnpackStmt):
                changed |= visit_expr(fn_name, stmt.value, consumed=True)
                for t, ty in zip(stmt.targets, stmt.target_tys, strict=True):
                    if t in modes[fn_name] and ty.is_move_type:
                        changed |= promote(fn_name, t, ParamMode.OWNED)
            elif isinstance(stmt, AugAssignStmt):
                changed |= visit_expr(fn_name, stmt.value, consumed=False)
            elif isinstance(stmt, IfStmt):
                changed |= visit_expr(fn_name, stmt.test, consumed=False)
                changed |= visit_stmts(fn_name, stmt.body)
                changed |= visit_stmts(fn_name, stmt.orelse)
            elif isinstance(stmt, WhileStmt):
                changed |= visit_expr(fn_name, stmt.test, consumed=False)
                changed |= visit_stmts(fn_name, stmt.body)
                changed |= visit_stmts(fn_name, stmt.orelse)
            elif isinstance(stmt, ForRangeStmt):
                changed |= visit_expr(fn_name, stmt.start, consumed=False)
                changed |= visit_expr(fn_name, stmt.stop, consumed=False)
                if stmt.step is not None:
                    changed |= visit_expr(fn_name, stmt.step, consumed=False)
                changed |= visit_stmts(fn_name, stmt.body)
                changed |= visit_stmts(fn_name, stmt.orelse)
            elif isinstance(stmt, ForEachStmt):
                changed |= visit_expr(fn_name, stmt.iterable, consumed=False)
                changed |= visit_stmts(fn_name, stmt.body)
                changed |= visit_stmts(fn_name, stmt.orelse)
            elif isinstance(stmt, ForEnumerateStmt):
                changed |= visit_expr(fn_name, stmt.iterable, consumed=False)
                if stmt.start is not None:
                    changed |= visit_expr(fn_name, stmt.start, consumed=False)
                changed |= visit_stmts(fn_name, stmt.body)
                changed |= visit_stmts(fn_name, stmt.orelse)
            elif isinstance(stmt, ForZipStmt):
                for it in stmt.iterables:
                    changed |= visit_expr(fn_name, it, consumed=False)
                changed |= visit_stmts(fn_name, stmt.body)
                changed |= visit_stmts(fn_name, stmt.orelse)
            elif isinstance(stmt, ForDictItemsStmt):
                changed |= visit_expr(fn_name, stmt.dict_expr, consumed=False)
                changed |= visit_stmts(fn_name, stmt.body)
                changed |= visit_stmts(fn_name, stmt.orelse)
            elif isinstance(stmt, AssertStmt):
                changed |= visit_expr(fn_name, stmt.test, consumed=False)
                if stmt.msg is not None:
                    changed |= visit_expr(fn_name, stmt.msg, consumed=False)
            elif isinstance(stmt, RaiseStmt):
                if stmt.message is not None:
                    changed |= visit_expr(fn_name, stmt.message, consumed=False)
            elif isinstance(stmt, TryStmt):
                changed |= visit_stmts(fn_name, stmt.body)
                for h in stmt.handlers:
                    changed |= visit_stmts(fn_name, h.body)
                changed |= visit_stmts(fn_name, stmt.orelse)
                changed |= visit_stmts(fn_name, stmt.finalbody)
            elif isinstance(stmt, ReturnStmt):
                if stmt.value is not None:
                    kept = (
                        isinstance(stmt.value, VarExpr) and stmt.value.name in kept_params[fn_name]
                    )
                    changed |= visit_expr(fn_name, stmt.value, consumed=not kept)
            elif isinstance(stmt, ExprStmt):
                changed |= visit_expr(fn_name, stmt.value, consumed=False)
            elif isinstance(stmt, (DeclLocalStmt, BreakStmt, ContinueStmt, PassStmt)):
                pass
        return changed

    kept_params = {fn.name: (keep or {}).get(fn.name, frozenset()) for fn in functions}
    moved: dict[str, set[str]] = {fn.name: set() for fn in functions}

    def call_modes(call: CallExpr) -> tuple[ParamMode, ...]:
        return _call_modes(call, func_map, modes)

    cursors = {
        fn.name: find_cursors(fn, modes[fn.name], call_modes, moved[fn.name]) for fn in functions
    }
    changed = True
    while changed:
        changed = False
        for fn in functions:
            changed |= visit_stmts(fn.name, fn.body)
            if cursors[fn.name]:
                # What was learned about modes can only rule out more of them.
                still = find_cursors(fn, modes[fn.name], call_modes, moved[fn.name])
                changed |= still != cursors[fn.name]
                cursors[fn.name] &= still
            for m in find_mutations(
                fn.body,
                call_modes=call_modes,
                self_mut=lambda cls, method: (cls, method) in mut_class_methods,
            ):
                if m.kind != "rebind":
                    changed |= promote(fn.name, m.root, ParamMode.BORROW_MUT)
        if not changed:
            # Returning a parameter that turned out never to change moves it, as usual.
            # An array is the caller's own object even then.
            for name, params in kept_params.items():
                arrays = {p.name for p in func_map[name].params if isinstance(p.ty, ArrayType)}
                unchanged = {
                    p for p in params - arrays if modes[name].get(p) != ParamMode.BORROW_MUT
                }
                if unchanged:
                    kept_params[name] = params - unchanged
                    changed = True

    return modes, cursors


def _call_modes(
    call: CallExpr,
    func_map: dict[str, FunctionIR],
    modes: dict[str, dict[str, ParamMode]],
) -> tuple[ParamMode, ...]:
    callee = func_map.get(call.func_name)
    if callee is None:
        return ()
    return tuple(modes[callee.name][p.name] for p in callee.params)


class _MovedError(PyrsCompileError):
    """A variable is used after its value was given away."""

    name = ""


def _check_function_moves(
    fn: FunctionIR,
    modes: dict[str, dict[str, ParamMode]],
    func_map: dict[str, FunctionIR],
    parsed: ParsedSource,
    mut_class_methods: frozenset[tuple[str, str]],
    effects: Effects,
) -> tuple[FunctionIR, set[str]]:
    """Check moves, copying values that are still needed after they were stored elsewhere.

    CPython shares one object there. `check_aliasing` has already rejected every function in which
    a copy could be told apart from that, so copying is safe. Arrays may be views and stay errors.
    """
    types = {p.name: p.ty for p in fn.params}
    types |= {n.name: n.ty for n in walk(fn.body) if isinstance(n, VarExpr)}
    clones: set[str] = set()
    while True:
        try:
            checked, extra = _check_moves_once(
                fn, modes, func_map, parsed, mut_class_methods, frozenset(clones), effects
            )
            return replace(checked, clones=frozenset(clones)), extra
        except _MovedError as exc:
            has_array = any(isinstance(t, ArrayType) for t in walk(types.get(exc.name)))
            if exc.name in clones or has_array:
                raise
            clones.add(exc.name)


def _check_moves_once(
    fn: FunctionIR,
    modes: dict[str, dict[str, ParamMode]],
    func_map: dict[str, FunctionIR],
    parsed: ParsedSource,
    mut_class_methods: frozenset[tuple[str, str]],
    clones: frozenset[str],
    effects: Effects,
) -> tuple[FunctionIR, set[str]]:
    """Run flow-sensitive move check on one function; return updated IR and extra mutated locals."""
    # state[var_name] = None (Live) or int (Moved at lineno, 0 if unknown)
    state: dict[str, int | None] = {}
    for p in fn.params:
        if p.ty.is_move_type:
            state[p.name] = None

    extra_mutated = {
        m.root
        for m in find_mutations(
            fn.body,
            call_modes=lambda call: _call_modes(call, func_map, modes),
            self_mut=lambda cls, method: (cls, method) in mut_class_methods,
        )
        if m.kind != "rebind"
    }

    def check_repeated(
        targets: tuple[str, ...],
        cond: Expr | None,
        built: tuple[Expr, ...],
        cur: dict[str, int | None],
    ) -> None:
        """Check the parts of a comprehension that run once per element."""
        shadowed = {t: cur[t] for t in targets if t in cur}
        for _ in range(2):  # a value given away by one element is missing for the next
            for t in targets:
                cur[t] = None
            if cond is not None:
                check_expr(cond, cur, consumed=False)
            for e in built:
                check_expr(e, cur, consumed=True)
        for t in targets:
            del cur[t]
        cur.update(shadowed)

    def check_expr(expr: Expr, cur: dict[str, int | None], *, consumed: bool) -> None:
        if isinstance(expr, VarExpr):
            if expr.ty.is_move_type:
                moved_at = cur.get(expr.name)
                if moved_at is not None:
                    raise _move_error(
                        parsed,
                        expr.name,
                        expr.lineno,
                        moved_at if moved_at > 0 else None,
                    )
                if consumed and expr.name not in clones and expr.name not in fn.cursors:
                    cur[expr.name] = expr.lineno if expr.lineno is not None else 0
            return
        if isinstance(expr, (ConstExpr, ConstRefExpr, MathConstExpr, NoneExpr)):
            return
        if isinstance(expr, SomeExpr):
            check_expr(expr.value, cur, consumed=consumed)
            return
        if isinstance(expr, (UnwrapOptExpr, UnionWrapExpr, UnionUnwrapExpr)):
            check_expr(expr.value, cur, consumed=consumed)
            return
        if isinstance(expr, IsInstanceExpr):
            check_expr(expr.value, cur, consumed=False)
            return
        if isinstance(expr, FStringExpr):
            for part in expr.parts:
                if isinstance(part, FStringPart):
                    check_expr(part.expr, cur, consumed=False)
            return
        if isinstance(expr, (ListCompExpr, SetCompExpr)):
            check_expr(expr.iterable, cur, consumed=False)
            check_repeated((expr.target,), expr.cond, (expr.elt,), cur)
            return
        if isinstance(expr, DictCompExpr):
            check_expr(expr.iterable, cur, consumed=False)
            names = (expr.key_target, *((expr.val_target,) if expr.val_target else ()))
            check_repeated(names, expr.cond, (expr.key_expr, expr.val_expr), cur)
            return
        if isinstance(expr, SortedCallExpr):
            check_expr(expr.iterable, cur, consumed=False)
            if expr.reverse is not None:
                check_expr(expr.reverse, cur, consumed=False)
            if expr.key_body is not None:
                check_expr(expr.key_body, cur, consumed=False)
            return
        if isinstance(expr, GenReduceExpr):
            if expr.default is not None:
                check_expr(expr.default, cur, consumed=True)
            check_expr(expr.iterable, cur, consumed=False)
            check_repeated((expr.target,), expr.cond, (expr.elt,), cur)
            return
        if isinstance(expr, UnaryOpExpr):
            check_expr(expr.operand, cur, consumed=False)
            return
        if isinstance(expr, BinOpExpr):
            check_expr(expr.left, cur, consumed=False)
            check_expr(expr.right, cur, consumed=False)
            return
        if isinstance(expr, BoolOpExpr):
            for v in expr.values:
                check_expr(v, cur, consumed=False)
            return
        if isinstance(expr, CompareExpr):
            check_expr(expr.left, cur, consumed=False)
            for c in expr.comparators:
                check_expr(c, cur, consumed=False)
            return
        if isinstance(expr, IfExpExpr):
            check_expr(expr.test, cur, consumed=False)
            body_state = dict(cur)
            else_state = dict(cur)
            check_expr(expr.body, body_state, consumed=consumed)
            check_expr(expr.orelse, else_state, consumed=consumed)
            for k in set(body_state) | set(else_state):
                cur[k] = body_state.get(k) if body_state.get(k) is not None else else_state.get(k)
            return
        if isinstance(expr, (ListLitExpr, TupleLitExpr, SetLitExpr)):
            for e in expr.elements:
                check_expr(e, cur, consumed=True)
            return
        if isinstance(expr, DictLitExpr):
            for k, v in zip(expr.keys, expr.values, strict=True):
                check_expr(k, cur, consumed=True)
                check_expr(v, cur, consumed=True)
            return
        if isinstance(expr, IndexExpr):
            check_expr(expr.value, cur, consumed=False)
            check_expr(expr.index, cur, consumed=False)
            return
        if isinstance(expr, SliceExpr):
            check_expr(expr.value, cur, consumed=False)
            if expr.start is not None:
                check_expr(expr.start, cur, consumed=False)
            if expr.stop is not None:
                check_expr(expr.stop, cur, consumed=False)
            if expr.step is not None:
                check_expr(expr.step, cur, consumed=False)
            return
        if isinstance(expr, ArrayAllocExpr):
            for a in expr.args:
                check_expr(a, cur, consumed=False)
            return
        if isinstance(expr, ArrayAttrExpr):
            check_expr(expr.array, cur, consumed=False)
            return
        if isinstance(expr, ConstructExpr):
            for a in expr.args:
                check_expr(a, cur, consumed=True)
            return
        if isinstance(expr, FieldAccessExpr):
            check_expr(expr.receiver, cur, consumed=False)
            return
        if isinstance(expr, StaticMethodCallExpr):
            for a in expr.args:
                check_expr(a, cur, consumed=True)
            return
        if isinstance(expr, MethodCallExpr):
            is_mut_method = expr.method in MUTATING_METHODS - {"__np_store"} or (
                isinstance(expr.receiver.ty, ClassType)
                and (expr.receiver.ty.name, expr.method) in mut_class_methods
            )
            if is_mut_method:
                check_expr(expr.receiver, cur, consumed=False)
                for a in expr.args:
                    check_expr(a, cur, consumed=True)
            else:
                check_expr(expr.receiver, cur, consumed=False)
                for a in expr.args:
                    check_expr(a, cur, consumed=False)
            return
        if isinstance(expr, MathCallExpr):
            for a in expr.args:
                check_expr(a, cur, consumed=False)
            return
        if isinstance(expr, CallExpr):
            if expr.is_builtin:
                for a in expr.args:
                    check_expr(a, cur, consumed=False)
                return
            callee = func_map.get(expr.func_name)
            if callee is None:
                for a in expr.args:
                    check_expr(a, cur, consumed=True)
                return
            callee_modes = modes[callee.name]
            for i, (a, p) in enumerate(zip(expr.args, callee.params, strict=True)):
                root = place_root(a)
                if callee_modes[p.name] != ParamMode.BORROW_MUT or root is None:
                    continue
                for j, other in enumerate(expr.args):
                    if i == j or not is_mutable(other.ty) or place_root(other) != root:
                        continue
                    if are_apart(expr, i, j, effects):
                        continue
                    var = next(n for n in walk(a) if isinstance(n, VarExpr))
                    both = callee_modes[callee.params[j].name] == ParamMode.BORROW_MUT
                    raise PyrsCompileError(
                        f"Cannot pass '{root}' as mutable argument more than once "
                        f"to '{callee.title}()'"
                        if both
                        else f"Cannot borrow '{root}' while it is also mutably borrowed "
                        f"in call to '{callee.title}()'",
                        filename=parsed.filename,
                        lineno=var.lineno + parsed.line_offset if var.lineno is not None else None,
                        source_line=_source_line(parsed, var.lineno),
                        hint="Copy one argument with '.copy()' or restructure the call",
                    )
            for a, p in zip(expr.args, callee.params, strict=True):
                pm = callee_modes[p.name]
                if pm == ParamMode.BORROW:
                    check_expr(a, cur, consumed=False)
                elif pm == ParamMode.BORROW_MUT:
                    check_expr(a, cur, consumed=False)
                else:
                    check_expr(a, cur, consumed=True)
            # `f(&xs, xs)`: one argument is still borrowed when the other gives the value away.
            for a, p in zip(expr.args, callee.params, strict=True):
                lent = place_root(a)
                if lent is None or callee_modes[p.name] == ParamMode.OWNED:
                    continue
                if cur.get(lent) is not None:
                    raise _move_error(parsed, lent, None, None)

    def check_stmts(stmts: tuple[Stmt, ...], cur: dict[str, int | None]) -> tuple[Stmt, ...]:
        updated: list[Stmt] = []
        for stmt in stmts:
            if isinstance(stmt, AssignStmt):
                check_expr(stmt.value, cur, consumed=stmt.target not in fn.cursors)
                is_move = isinstance(stmt.value, VarExpr) and stmt.value.ty.is_move_type
                if stmt.target_ty.is_move_type:
                    cur[stmt.target] = None
                updated.append(replace(stmt, is_move=is_move))
            elif isinstance(stmt, FieldAssignStmt):
                if stmt.target in cur and cur[stmt.target] is not None:
                    moved_at = cur[stmt.target]
                    raise _move_error(
                        parsed,
                        stmt.target,
                        None,
                        moved_at if moved_at and moved_at > 0 else None,
                    )
                check_expr(stmt.value, cur, consumed=True)
                updated.append(stmt)
            elif isinstance(stmt, IndexFieldAssignStmt):
                if stmt.target in cur and cur[stmt.target] is not None:
                    moved_at = cur[stmt.target]
                    raise _move_error(
                        parsed,
                        stmt.target,
                        None,
                        moved_at if moved_at and moved_at > 0 else None,
                    )
                check_expr(stmt.index, cur, consumed=False)
                check_expr(stmt.value, cur, consumed=True)
                updated.append(stmt)
            elif isinstance(stmt, DelSubscriptStmt):
                if stmt.target in cur and cur[stmt.target] is not None:
                    moved_at = cur[stmt.target]
                    raise _move_error(
                        parsed,
                        stmt.target,
                        None,
                        moved_at if moved_at and moved_at > 0 else None,
                    )
                check_expr(stmt.index, cur, consumed=False)
                updated.append(stmt)
            elif isinstance(stmt, IndexAssignStmt):
                if stmt.target in cur and cur[stmt.target] is not None:
                    moved_at = cur[stmt.target]
                    raise _move_error(
                        parsed,
                        stmt.target,
                        None,
                        moved_at if moved_at and moved_at > 0 else None,
                    )
                check_expr(stmt.index, cur, consumed=False)
                check_expr(stmt.value, cur, consumed=True)
                updated.append(stmt)
            elif isinstance(stmt, ReplaceStmt):
                check_expr(stmt.value, cur, consumed=True)
                updated.append(stmt)
            elif isinstance(stmt, PlaceAssignStmt):
                check_expr(stmt.place, cur, consumed=False)
                check_expr(stmt.value, cur, consumed=True)
                updated.append(stmt)
            elif isinstance(stmt, TupleUnpackStmt):
                check_expr(stmt.value, cur, consumed=True)
                for t, ty in zip(stmt.targets, stmt.target_tys, strict=True):
                    if ty.is_move_type:
                        cur[t] = None
                updated.append(stmt)
            elif isinstance(stmt, AugAssignStmt):
                if stmt.target in cur and cur[stmt.target] is not None:
                    moved_at = cur[stmt.target]
                    raise _move_error(
                        parsed,
                        stmt.target,
                        None,
                        moved_at if moved_at and moved_at > 0 else None,
                    )
                check_expr(stmt.value, cur, consumed=False)
                updated.append(stmt)
            elif isinstance(stmt, IfStmt):
                check_expr(stmt.test, cur, consumed=False)
                then_state = dict(cur)
                else_state = dict(cur)
                new_body = check_stmts(stmt.body, then_state)
                new_else = check_stmts(stmt.orelse, else_state)
                then_exits = _stmt_always_exits(new_body)
                else_exits = _stmt_always_exits(new_else)
                if then_exits and not else_exits:
                    cur.clear()
                    cur.update(else_state)
                elif else_exits and not then_exits:
                    cur.clear()
                    cur.update(then_state)
                elif not then_exits and not else_exits:
                    for k in set(then_state) | set(else_state):
                        t_val = then_state.get(k)
                        e_val = else_state.get(k)
                        cur[k] = t_val if t_val is not None else e_val
                updated.append(replace(stmt, body=new_body, orelse=new_else))
            elif isinstance(stmt, WhileStmt):
                check_expr(stmt.test, cur, consumed=False)
                loop_state = dict(cur)
                new_body = check_stmts(stmt.body, loop_state)
                # Second pass catches values moved on iteration 1 and used on iteration 2.
                if not _stmt_always_exits(new_body):
                    check_expr(stmt.test, loop_state, consumed=False)
                    check_stmts(stmt.body, dict(loop_state))
                    for k, v in loop_state.items():
                        if k in cur and v is not None:
                            cur[k] = v
                new_else = check_stmts(stmt.orelse, cur) if stmt.orelse else ()
                updated.append(replace(stmt, body=new_body, orelse=new_else))
            elif isinstance(stmt, ForRangeStmt):
                check_expr(stmt.start, cur, consumed=False)
                check_expr(stmt.stop, cur, consumed=False)
                if stmt.step is not None:
                    check_expr(stmt.step, cur, consumed=False)
                loop_state = dict(cur)
                new_body = check_stmts(stmt.body, loop_state)
                if not _stmt_always_exits(new_body):
                    check_stmts(stmt.body, dict(loop_state))
                    for k, v in loop_state.items():
                        if k in cur and v is not None:
                            cur[k] = v
                new_else = check_stmts(stmt.orelse, cur) if stmt.orelse else ()
                updated.append(replace(stmt, body=new_body, orelse=new_else))
            elif isinstance(stmt, ForEachStmt):
                check_expr(stmt.iterable, cur, consumed=False)
                loop_state = dict(cur)
                if stmt.target_ty.is_move_type:
                    loop_state[stmt.target] = None
                new_body = check_stmts(stmt.body, loop_state)
                if not _stmt_always_exits(new_body):
                    loop_state2 = dict(loop_state)
                    if stmt.target_ty.is_move_type:
                        loop_state2[stmt.target] = None
                    check_stmts(stmt.body, loop_state2)
                    for k, v in loop_state.items():
                        if k in cur and v is not None:
                            cur[k] = v
                new_else = check_stmts(stmt.orelse, cur) if stmt.orelse else ()
                updated.append(replace(stmt, body=new_body, orelse=new_else))
            elif isinstance(stmt, ForDictItemsStmt):
                check_expr(stmt.dict_expr, cur, consumed=False)
                loop_state = dict(cur)
                if stmt.key_ty.is_move_type:
                    loop_state[stmt.key_target] = None
                if stmt.val_ty.is_move_type:
                    loop_state[stmt.val_target] = None
                new_body = check_stmts(stmt.body, loop_state)
                if not _stmt_always_exits(new_body):
                    loop_state2 = dict(loop_state)
                    if stmt.key_ty.is_move_type:
                        loop_state2[stmt.key_target] = None
                    if stmt.val_ty.is_move_type:
                        loop_state2[stmt.val_target] = None
                    check_stmts(stmt.body, loop_state2)
                    for k, v in loop_state.items():
                        if k in cur and v is not None:
                            cur[k] = v
                new_else = check_stmts(stmt.orelse, cur) if stmt.orelse else ()
                updated.append(replace(stmt, body=new_body, orelse=new_else))
            elif isinstance(stmt, ForEnumerateStmt):
                check_expr(stmt.iterable, cur, consumed=False)
                if stmt.start is not None:
                    check_expr(stmt.start, cur, consumed=False)
                loop_state = dict(cur)
                if stmt.val_ty.is_move_type:
                    loop_state[stmt.val_target] = None
                new_body = check_stmts(stmt.body, loop_state)
                if not _stmt_always_exits(new_body):
                    loop_state2 = dict(loop_state)
                    if stmt.val_ty.is_move_type:
                        loop_state2[stmt.val_target] = None
                    check_stmts(stmt.body, loop_state2)
                    for k, v in loop_state.items():
                        if k in cur and v is not None:
                            cur[k] = v
                new_else = check_stmts(stmt.orelse, cur) if stmt.orelse else ()
                updated.append(replace(stmt, body=new_body, orelse=new_else))
            elif isinstance(stmt, ForZipStmt):
                for it in stmt.iterables:
                    check_expr(it, cur, consumed=False)
                loop_state = dict(cur)
                for t, ty in zip(stmt.targets, stmt.target_tys, strict=True):
                    if ty.is_move_type:
                        loop_state[t] = None
                new_body = check_stmts(stmt.body, loop_state)
                if not _stmt_always_exits(new_body):
                    loop_state2 = dict(loop_state)
                    for t, ty in zip(stmt.targets, stmt.target_tys, strict=True):
                        if ty.is_move_type:
                            loop_state2[t] = None
                    check_stmts(stmt.body, loop_state2)
                    for k, v in loop_state.items():
                        if k in cur and v is not None:
                            cur[k] = v
                new_else = check_stmts(stmt.orelse, cur) if stmt.orelse else ()
                updated.append(replace(stmt, body=new_body, orelse=new_else))
            elif isinstance(stmt, AssertStmt):
                check_expr(stmt.test, cur, consumed=False)
                if stmt.msg is not None:
                    check_expr(stmt.msg, cur, consumed=False)
                updated.append(stmt)
            elif isinstance(stmt, RaiseStmt):
                if stmt.message is not None:
                    check_expr(stmt.message, cur, consumed=False)
                updated.append(stmt)
            elif isinstance(stmt, TryStmt):
                body_state = dict(cur)
                new_body = check_stmts(stmt.body, body_state)
                new_handlers = []
                branch_states: list[dict[str, int | None]] = []
                if not _stmt_always_exits(new_body):
                    orelse_state = dict(body_state)
                    new_orelse = check_stmts(stmt.orelse, orelse_state) if stmt.orelse else ()
                    if not _stmt_always_exits(new_orelse):
                        branch_states.append(orelse_state)
                else:
                    new_orelse = stmt.orelse
                for h in stmt.handlers:
                    h_state = dict(cur)
                    new_h_body = check_stmts(h.body, h_state)
                    new_handlers.append(replace(h, body=new_h_body))
                    if not _stmt_always_exits(new_h_body):
                        branch_states.append(h_state)
                if branch_states:
                    merged: dict[str, int | None] = {}
                    all_keys: set[str] = set()
                    for bs in branch_states:
                        all_keys |= bs.keys()
                    for k in all_keys:
                        moved_line = next(
                            (bs[k] for bs in branch_states if bs.get(k) is not None), None
                        )
                        merged[k] = moved_line
                    cur.clear()
                    cur.update(merged)
                else:
                    # Also conservatively reflect body moves if no normal branch info remains
                    for k, v in body_state.items():
                        if k in cur and v is not None:
                            cur[k] = v
                new_final = check_stmts(stmt.finalbody, cur) if stmt.finalbody else ()
                updated.append(
                    replace(
                        stmt,
                        body=new_body,
                        handlers=tuple(new_handlers),
                        orelse=new_orelse,
                        finalbody=new_final,
                    )
                )
            elif isinstance(stmt, ReturnStmt):
                if stmt.value is not None:
                    check_expr(stmt.value, cur, consumed=True)
                updated.append(stmt)
            elif isinstance(stmt, ExprStmt):
                check_expr(stmt.value, cur, consumed=False)
                updated.append(stmt)
            else:
                updated.append(stmt)
        return tuple(updated)

    new_body = check_stmts(fn.body, state)
    return replace(fn, body=new_body), extra_mutated


def _apply_extra_mut(stmts: tuple[Stmt, ...], extra_mut: set[str]) -> tuple[Stmt, ...]:
    if not extra_mut:
        return stmts
    out: list[Stmt] = []
    for stmt in stmts:
        if isinstance(stmt, DeclLocalStmt) and stmt.name in extra_mut:
            out.append(replace(stmt, is_mut=True))
        elif isinstance(stmt, AssignStmt) and stmt.is_declaration and stmt.target in extra_mut:
            out.append(replace(stmt, is_mut=True))
        elif isinstance(stmt, TupleUnpackStmt):
            new_muts = tuple(
                m or (d and t in extra_mut)
                for t, d, m in zip(stmt.targets, stmt.is_declarations, stmt.is_muts, strict=True)
            )
            out.append(replace(stmt, is_muts=new_muts))
        elif isinstance(stmt, IfStmt):
            out.append(
                replace(
                    stmt,
                    body=_apply_extra_mut(stmt.body, extra_mut),
                    orelse=_apply_extra_mut(stmt.orelse, extra_mut),
                )
            )
        elif isinstance(
            stmt,
            (WhileStmt, ForRangeStmt, ForEachStmt, ForEnumerateStmt, ForZipStmt, ForDictItemsStmt),
        ):
            out.append(
                replace(
                    stmt,
                    body=_apply_extra_mut(stmt.body, extra_mut),
                    orelse=_apply_extra_mut(stmt.orelse, extra_mut),
                )
            )
        elif isinstance(stmt, TryStmt):
            out.append(
                replace(
                    stmt,
                    body=_apply_extra_mut(stmt.body, extra_mut),
                    handlers=tuple(
                        replace(h, body=_apply_extra_mut(h.body, extra_mut)) for h in stmt.handlers
                    ),
                    orelse=_apply_extra_mut(stmt.orelse, extra_mut),
                    finalbody=_apply_extra_mut(stmt.finalbody, extra_mut),
                )
            )
        else:
            out.append(stmt)
    return tuple(out)


def _return_copies(stmts: tuple[Stmt, ...], changed: set[str]) -> tuple[Stmt, ...]:
    """Turn `return xs` into `return xs.copy()` where `xs` is borrowed from the caller."""
    out: list[Stmt] = []
    for s in stmts:
        if isinstance(s, ReturnStmt):
            v = s.value
            if isinstance(v, VarExpr) and v.name in changed:
                copied: Expr = MethodCallExpr(v, "copy", (), v.ty)
                if isinstance(v.ty, ArrayType):
                    copied = CallExpr("np:un:copy", (v,), v.ty, is_builtin=True)
                s = ReturnStmt(copied, gives_param=v.name)
        elif not isinstance(s, (AssignStmt, ExprStmt)):
            nested: dict[str, tuple[Any, ...]] = {
                f: _return_copies(getattr(s, f), changed)
                for f in ("body", "orelse", "finalbody")
                if isinstance(getattr(s, f, None), tuple)
            }
            if isinstance(s, TryStmt):
                nested["handlers"] = tuple(
                    replace(h, body=_return_copies(h.body, changed)) for h in s.handlers
                )
            if nested:
                s = replace(s, **nested)
        out.append(s)
    return tuple(out)


def analyze_moves_and_borrows(module: ModuleIR, parsed: ParsedSource) -> ModuleIR:
    """Infer parameter borrow modes, validate Python FFI boundary mutability, and check moves."""
    module = drop_unused_self(lift_methods(module))
    first: PyrsCompileError | None = None
    excluded: frozenset[str] = frozenset()
    tried: set[str] = set()
    while True:
        version = update_in_place(module, excluded)
        failed: list[PyrsCompileError] = []
        # Handing a list over and back is cheaper, but only works if the caller is done with it.
        try:
            for keep_private in (False, True):
                try:
                    return _analyze(version, parsed, keep_private=keep_private)
                except PyrsCompileError as exc:
                    failed.append(exc)
        except NotUpdatable as exc:
            excluded |= {str(exc)}
            continue
        first = first or failed[0]
        followed = _with_positions(module, failed, tried)
        if followed is not None:
            module = followed
            continue
        if version is module:
            break
        excluded |= {f.name for f in module.functions}
    assert first is not None
    raise first


def _with_positions(
    module: ModuleIR, errors: list[PyrsCompileError], tried: set[str]
) -> ModuleIR | None:
    """Try to let the variables of a refused function refer to elements, see places.py."""
    known = {f.name: f for f in module.functions}
    for exc in errors:
        if not isinstance(exc, SharingError):
            continue
        name = exc.function.name
        if name not in known:
            name = name.rpartition("__update")[0]
        if name in tried or name not in known:
            continue
        tried.add(name)
        fixed = follow_elements(known[name], exc.call_modes, exc.effects)
        if fixed is not None:
            functions = tuple(fixed if f.name == name else f for f in module.functions)
            return replace(module, functions=functions)
    return None


def _unshared_params(
    fn: FunctionIR, lost: set[tuple[str, str]], parsed: ParsedSource
) -> frozenset[str]:
    """Constructor parameters for which Python code must use the default."""
    names = frozenset(p.name for p in fn.params if (fn.name, p.name) in lost)
    for p in fn.params:
        if p.name in names and p.default is None:
            raise PyrsCompileError(
                f"The constructor changes its argument '{p.name}', which the caller would not see",
                filename=parsed.filename,
                hint=f"Store a copy: self.{p.name} = {p.name}.copy()",
            )
    return names


def _analyze(module: ModuleIR, parsed: ParsedSource, *, keep_private: bool) -> ModuleIR:
    mut_class_methods: frozenset[tuple[str, str]] = frozenset()  # methods are functions here
    func_map = {fn.name: fn for fn in module.functions}
    # Only functions that Python calls write to its objects.
    writable = {
        p.ty for fn in module.functions for p in fn.params if is_writable_object(p.ty, module)
    }
    fixed = {
        fn.name: fixed_params(fn, lambda ty: ty in writable and not fn.is_private)  # noqa: B023
        for fn in module.functions
    }
    keep = {
        fn.name: fixed[fn.name]
        for fn in module.functions
        if keep_private or fn.method or not fn.is_private
    }
    modes, cursors = _infer_param_modes(module.functions, mut_class_methods, keep)
    reshaped = reshaped_params(module.functions, lambda call: _call_modes(call, func_map, modes))
    in_place = {
        (fn.name, p.name)
        for fn in module.functions
        for p in fn.params
        if modes[fn.name][p.name] == ParamMode.BORROW_MUT
        and p.name in fixed[fn.name]
        and (
            is_writable(p.ty)
            or isinstance(p.ty, (ArrayType, ClassType))
            or (fn.name, p.name) not in reshaped
        )
    }

    # Python code cannot make these calls (`_changed_arguments`), compiled code can.
    in_place |= {
        (fn.name, p.name)
        for fn in module.functions
        for p in fn.params
        if fn.method and p.name != "self" and modes[fn.name][p.name] == ParamMode.BORROW_MUT
    }

    # Validate public boundary functions: BORROW_MUT on Python containers would silently diverge.
    # ArrayType IS allowed to be BORROW_MUT because PyReadwriteArray mutates NumPy buffers in-place.
    constructors = {c.init for c in module.classes if c.exported}
    for fn in module.functions:
        if fn.is_private and fn.name not in constructors:
            continue
        for ty in (fn.return_ty, *(p.ty for p in fn.params)):
            if any(isinstance(t, DequeType) for t in walk(ty)):
                raise PyrsCompileError(
                    f"'{ty}' cannot be passed between Python and '{fn.title}'",
                    filename=parsed.filename,
                    hint="Use list in the signature, and deque inside the function",
                )
        fn_modes = modes[fn.name]
        for p in fn.params:
            if (
                fn_modes[p.name] == ParamMode.BORROW_MUT
                and not isinstance(p.ty, ArrayType)
                and (
                    (fn.name, p.name) not in in_place
                    or fn.name in constructors
                    or any(
                        isinstance(t, (VarTupleType, ArrayType, FrozenSetType)) for t in walk(p.ty)
                    )
                )
            ):
                raise PyrsCompileError(
                    f"Cannot mutate '{p.ty}' parameter '{p.name}' in public function '{fn.title}'",
                    filename=parsed.filename,
                    hint=(
                        "PyO3 copies Python containers across the boundary so in-place edits "
                        "would not be visible to the caller. Copy it with '.copy()', return the "
                        "modified container, use a NumPy array, or prefix the helper with '_'."
                    ),
                )

        changed = [p for p in fn.params if fn_modes[p.name] == ParamMode.BORROW_MUT]
        for p in fn.params:
            if any(is_writable(c.ty) or is_rows(c.ty) for c in changed if c is not p):
                if holds_containers(p.ty, module):
                    raise PyrsCompileError(
                        f"'{fn.title}' changes a container, which objects in '{p.name}' could hold",
                        filename=parsed.filename,
                    )

    for fn in module.functions:
        for n in walk(fn.body):
            if isinstance(n, ReplaceStmt) and modes[fn.name][n.target] != ParamMode.BORROW_MUT:
                raise NotUpdatable(fn.name.rpartition("__update")[0])

    effects = field_effects(module.functions, lambda call: _call_modes(call, func_map, modes))
    lost = check_aliasing(
        module,
        parsed,
        call_modes=lambda call: _call_modes(call, func_map, modes),
        self_mut=lambda cls, method: (cls, method) in mut_class_methods,
        in_place=in_place,
        effects=effects,
    )

    new_funcs: list[FunctionIR] = []
    for fn in module.functions:
        if fn.name in constructors:
            fn = replace(fn, unshared=_unshared_params(fn, lost, parsed))
        elif fn.from_python:
            fn = replace(fn, unshared=frozenset(p for f, p in lost if f == fn.name))
        changed = {p for p, mode in modes[fn.name].items() if mode == ParamMode.BORROW_MUT}
        # An array that is returned is the caller's own, changed or not.
        changed |= {
            p.name
            for p in fn.params
            if isinstance(p.ty, ArrayType) and modes[fn.name][p.name] == ParamMode.BORROW
        }
        fn = replace(fn, body=_return_copies(fn.body, changed), cursors=cursors[fn.name])
        given = {n.gives_param for n in walk(fn.body) if isinstance(n, ReturnStmt)}
        if isinstance(fn.return_ty, ArrayType) and len(given) > 1 and not fn.is_private:
            raise PyrsCompileError(
                f"'{fn.title}' returns its argument '{next(n for n in given if n)}' only sometimes",
                filename=parsed.filename,
                hint="Return a copy with .copy(), so that the result is always a new array",
            )
        checked_fn, extra_mut = _check_function_moves(
            fn, modes, func_map, parsed, mut_class_methods, effects
        )
        fn_modes = modes[fn.name]
        updated_params = tuple(
            replace(
                p,
                is_mut=(fn_modes[p.name] == ParamMode.OWNED and (p.is_mut or p.name in extra_mut)),
                mode=fn_modes[p.name],
            )
            for p in checked_fn.params
        )
        updated_body = _apply_extra_mut(checked_fn.body, extra_mut)
        new_funcs.append(replace(checked_fn, params=updated_params, body=updated_body))

    new_classes = [
        replace(
            cls,
            methods=tuple(
                replace(m, self_mut=modes[m.function].get("self") == ParamMode.BORROW_MUT)
                for m in cls.methods
            ),
        )
        for cls in module.classes
    ]
    return replace(module, functions=tuple(new_funcs), classes=tuple(new_classes))
