"""Flow-sensitive move checking and inter-procedural borrow/mut-borrow inference."""

from __future__ import annotations

from dataclasses import replace

from pyrs.errors import PyrsCompileError
from pyrs.frontend.parser import ParsedSource
from pyrs.ir import (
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
    ParamIR,
    ParamMode,
    PassStmt,
    RaiseStmt,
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
    WhileStmt,
)

# Methods that mutate their receiver in place.
MUTATING_METHODS = frozenset(
    {
        "append",
        "pop",
        "extend",
        "insert",
        "sort",
        "reverse",
        "clear",
        "add",
        "remove",
        "discard",
        "update",
        "setdefault",
    }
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
) -> PyrsCompileError:
    actual_use = (use_line + parsed.line_offset) if use_line is not None else None
    actual_moved = (moved_line + parsed.line_offset) if moved_line is not None else None
    where = f" (moved on line {actual_moved})" if actual_moved is not None else ""
    hint_where = f" on line {actual_moved}" if actual_moved is not None else ""
    return PyrsCompileError(
        f"Use of moved value '{var_name}'{where}",
        filename=parsed.filename,
        lineno=actual_use,
        source_line=_source_line(parsed, use_line),
        hint=f"Use '{var_name}.copy()'{hint_where} if you need to keep '{var_name}'",
    )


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
) -> dict[str, dict[str, ParamMode]]:
    """Infer ParamMode (BORROW, BORROW_MUT, OWNED) for every move-type parameter via fixed-point."""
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
            if consumed and expr.ty.is_move_type and expr.name in modes[fn_name]:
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
            changed |= visit_expr(fn_name, expr.elt, consumed=False)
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
            is_mut_method = expr.method in MUTATING_METHODS or (
                isinstance(expr.receiver.ty, ClassType)
                and (expr.receiver.ty.name, expr.method) in mut_class_methods
            )
            if is_mut_method:
                if isinstance(expr.receiver, VarExpr) and expr.receiver.name in modes[fn_name]:
                    changed |= promote(fn_name, expr.receiver.name, ParamMode.BORROW_MUT)
                elif (
                    isinstance(expr.receiver, IndexExpr)
                    and isinstance(expr.receiver.value, VarExpr)
                    and expr.receiver.value.name in modes[fn_name]
                ):
                    changed |= promote(fn_name, expr.receiver.value.name, ParamMode.BORROW_MUT)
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
                    if isinstance(a, VarExpr) and a.name in modes[fn_name]:
                        changed |= promote(fn_name, a.name, ParamMode.BORROW_MUT)
                    else:
                        changed |= visit_expr(fn_name, a, consumed=False)
                else:
                    changed |= visit_expr(fn_name, a, consumed=True)
            return changed
        return False

    def visit_stmts(fn_name: str, stmts: tuple[Stmt, ...]) -> bool:
        changed = False
        for stmt in stmts:
            if isinstance(stmt, AssignStmt):
                changed |= visit_expr(fn_name, stmt.value, consumed=True)
                if stmt.target in modes[fn_name] and stmt.target_ty.is_move_type:
                    changed |= promote(fn_name, stmt.target, ParamMode.OWNED)
            elif isinstance(stmt, FieldAssignStmt):
                if stmt.target in modes[fn_name]:
                    changed |= promote(fn_name, stmt.target, ParamMode.BORROW_MUT)
                changed |= visit_expr(fn_name, stmt.value, consumed=True)
            elif isinstance(stmt, IndexFieldAssignStmt):
                if stmt.target in modes[fn_name]:
                    changed |= promote(fn_name, stmt.target, ParamMode.BORROW_MUT)
                changed |= visit_expr(fn_name, stmt.index, consumed=False)
                changed |= visit_expr(fn_name, stmt.value, consumed=True)
            elif isinstance(stmt, DelSubscriptStmt):
                if stmt.target in modes[fn_name]:
                    changed |= promote(fn_name, stmt.target, ParamMode.BORROW_MUT)
                changed |= visit_expr(fn_name, stmt.index, consumed=False)
            elif isinstance(stmt, IndexAssignStmt):
                if stmt.target in modes[fn_name]:
                    changed |= promote(fn_name, stmt.target, ParamMode.BORROW_MUT)
                changed |= visit_expr(fn_name, stmt.index, consumed=False)
                changed |= visit_expr(fn_name, stmt.value, consumed=True)
            elif isinstance(stmt, TupleUnpackStmt):
                changed |= visit_expr(fn_name, stmt.value, consumed=True)
                for t, ty in zip(stmt.targets, stmt.target_tys, strict=True):
                    if t in modes[fn_name] and ty.is_move_type:
                        changed |= promote(fn_name, t, ParamMode.OWNED)
            elif isinstance(stmt, AugAssignStmt):
                if stmt.target in modes[fn_name]:
                    changed |= promote(fn_name, stmt.target, ParamMode.BORROW_MUT)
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
                    changed |= visit_expr(fn_name, stmt.value, consumed=True)
            elif isinstance(stmt, ExprStmt):
                changed |= visit_expr(fn_name, stmt.value, consumed=False)
            elif isinstance(stmt, (DeclLocalStmt, BreakStmt, ContinueStmt, PassStmt)):
                pass
        return changed

    changed = True
    while changed:
        changed = False
        for fn in functions:
            changed |= visit_stmts(fn.name, fn.body)

    return modes


def _check_function_moves(
    fn: FunctionIR,
    modes: dict[str, dict[str, ParamMode]],
    func_map: dict[str, FunctionIR],
    parsed: ParsedSource,
    mut_class_methods: frozenset[tuple[str, str]] = frozenset(),
) -> tuple[FunctionIR, set[str]]:
    """Run flow-sensitive move check on one function; return updated IR and extra mutated locals."""
    # state[var_name] = None (Live) or int (Moved at lineno, 0 if unknown)
    state: dict[str, int | None] = {}
    for p in fn.params:
        if p.ty.is_move_type:
            state[p.name] = None

    extra_mutated: set[str] = set()
    # Track variables assigned directly from `xs[i]` where the element is mutable (aliasing hazard).
    indexed_copies: set[str] = set()

    def _reject_indexed_mutation(var_name: str, lineno: int | None = None) -> None:
        if var_name in indexed_copies:
            actual_line = (lineno + parsed.line_offset) if lineno is not None else None
            raise PyrsCompileError(
                f"Cannot mutate '{var_name}' because it was copied from a container element",
                filename=parsed.filename,
                lineno=actual_line,
                source_line=_source_line(parsed, lineno),
                hint=(
                    f"Mutating '{var_name}' would not update the container in compiled Rust. "
                    "Mutate the element directly (e.g. xs[i].field = ... or xs[i].append(...)), "
                    "or call '.copy()' if you want an independent copy."
                ),
            )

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
                if consumed:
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
            if expr.cond is not None:
                check_expr(expr.cond, cur, consumed=False)
            check_expr(expr.elt, cur, consumed=False)
            return
        if isinstance(expr, DictCompExpr):
            check_expr(expr.iterable, cur, consumed=False)
            if expr.cond is not None:
                check_expr(expr.cond, cur, consumed=False)
            check_expr(expr.key_expr, cur, consumed=False)
            check_expr(expr.val_expr, cur, consumed=False)
            return
        if isinstance(expr, SortedCallExpr):
            check_expr(expr.iterable, cur, consumed=False)
            if expr.reverse is not None:
                check_expr(expr.reverse, cur, consumed=False)
            if expr.key_body is not None:
                check_expr(expr.key_body, cur, consumed=False)
            return
        if isinstance(expr, GenReduceExpr):
            check_expr(expr.iterable, cur, consumed=False)
            if expr.cond is not None:
                check_expr(expr.cond, cur, consumed=False)
            check_expr(expr.elt, cur, consumed=False)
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
            is_mut_method = expr.method in MUTATING_METHODS or (
                isinstance(expr.receiver.ty, ClassType)
                and (expr.receiver.ty.name, expr.method) in mut_class_methods
            )
            if is_mut_method:
                check_expr(expr.receiver, cur, consumed=False)
                if isinstance(expr.receiver, VarExpr):
                    _reject_indexed_mutation(expr.receiver.name, expr.receiver.lineno)
                    extra_mutated.add(expr.receiver.name)
                elif isinstance(expr.receiver, IndexExpr) and isinstance(
                    expr.receiver.value, VarExpr
                ):
                    extra_mutated.add(expr.receiver.value.name)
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
            mut_borrowed: dict[str, int | None] = {}
            imm_borrowed: set[str] = set()
            for a, p in zip(expr.args, callee.params, strict=True):
                pm = callee_modes[p.name]
                if pm == ParamMode.BORROW_MUT and isinstance(a, VarExpr):
                    if a.name in mut_borrowed or a.name in imm_borrowed:
                        actual_line = (
                            (a.lineno + parsed.line_offset) if a.lineno is not None else None
                        )
                        raise PyrsCompileError(
                            f"Cannot pass '{a.name}' as mutable argument more than once "
                            f"to '{callee.name}()'",
                            filename=parsed.filename,
                            lineno=actual_line,
                            source_line=_source_line(parsed, a.lineno),
                            hint="Copy one argument with '.copy()' or restructure the call",
                        )
                    mut_borrowed[a.name] = a.lineno
                elif pm == ParamMode.BORROW and isinstance(a, VarExpr):
                    if a.name in mut_borrowed:
                        actual_line = (
                            (a.lineno + parsed.line_offset) if a.lineno is not None else None
                        )
                        raise PyrsCompileError(
                            f"Cannot borrow '{a.name}' while it is also mutably borrowed "
                            f"in call to '{callee.name}()'",
                            filename=parsed.filename,
                            lineno=actual_line,
                            source_line=_source_line(parsed, a.lineno),
                            hint="Copy one argument with '.copy()' or restructure the call",
                        )
                    imm_borrowed.add(a.name)
            for a, p in zip(expr.args, callee.params, strict=True):
                pm = callee_modes[p.name]
                if pm == ParamMode.BORROW:
                    check_expr(a, cur, consumed=False)
                elif pm == ParamMode.BORROW_MUT:
                    check_expr(a, cur, consumed=False)
                    if isinstance(a, VarExpr):
                        extra_mutated.add(a.name)
                else:
                    check_expr(a, cur, consumed=True)

    def check_stmts(stmts: tuple[Stmt, ...], cur: dict[str, int | None]) -> tuple[Stmt, ...]:
        updated: list[Stmt] = []
        for stmt in stmts:
            if isinstance(stmt, AssignStmt):
                check_expr(stmt.value, cur, consumed=True)
                is_move = isinstance(stmt.value, VarExpr) and stmt.value.ty.is_move_type
                if stmt.target_ty.is_move_type:
                    cur[stmt.target] = None
                    if isinstance(stmt.value, IndexExpr):
                        indexed_copies.add(stmt.target)
                    else:
                        indexed_copies.discard(stmt.target)
                updated.append(replace(stmt, is_move=is_move))
            elif isinstance(stmt, FieldAssignStmt):
                _reject_indexed_mutation(stmt.target)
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
                _reject_indexed_mutation(stmt.target)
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
                _reject_indexed_mutation(stmt.target)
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


def analyze_moves_and_borrows(module: ModuleIR, parsed: ParsedSource) -> ModuleIR:
    """Infer parameter borrow modes, validate Python FFI boundary mutability, and check moves."""
    mut_class_methods = frozenset(
        (c.name, m.name) for c in module.classes for m in c.methods if m.self_mut
    )
    modes = _infer_param_modes(module.functions, mut_class_methods)
    func_map = {fn.name: fn for fn in module.functions}

    # Validate public boundary functions: BORROW_MUT on Python containers would silently diverge.
    # ArrayType IS allowed to be BORROW_MUT because PyReadwriteArray mutates NumPy buffers in-place.
    for fn in module.functions:
        if fn.is_private:
            continue
        fn_modes = modes[fn.name]
        for p in fn.params:
            if fn_modes[p.name] == ParamMode.BORROW_MUT and not isinstance(p.ty, ArrayType):
                raise PyrsCompileError(
                    f"Cannot mutate '{p.ty}' parameter '{p.name}' in public function '{fn.name}'",
                    filename=parsed.filename,
                    hint=(
                        "PyO3 copies Python containers across the boundary so in-place edits "
                        "would not be visible to the caller. Copy it with '.copy()', return the "
                        "modified container, use a NumPy array, or prefix the helper with '_'."
                    ),
                )

    new_funcs: list[FunctionIR] = []
    for fn in module.functions:
        checked_fn, extra_mut = _check_function_moves(
            fn, modes, func_map, parsed, mut_class_methods
        )
        fn_modes = modes[fn.name]
        updated_params = tuple(
            ParamIR(
                name=p.name,
                ty=p.ty,
                is_mut=(
                    (p.is_mut or p.name in extra_mut)
                    if fn_modes[p.name] == ParamMode.OWNED
                    else False
                ),
                mode=fn_modes[p.name],
            )
            for p in checked_fn.params
        )
        updated_body = _apply_extra_mut(checked_fn.body, extra_mut)
        new_funcs.append(replace(checked_fn, params=updated_params, body=updated_body))

    new_classes = []
    for cls in module.classes:
        new_methods = []
        for m in cls.methods:
            synth_fn = FunctionIR(
                name=f"{cls.name}.{m.name}",
                params=m.params,
                return_ty=m.return_ty,
                body=m.body,
                checked_overflow=m.checked_overflow,
                is_private=True,
            )
            checked_m, extra_mut = _check_function_moves(
                synth_fn, modes, func_map, parsed, mut_class_methods
            )
            updated_params = tuple(
                ParamIR(name=p.name, ty=p.ty, is_mut=(p.is_mut or p.name in extra_mut), mode=p.mode)
                for p in checked_m.params
            )
            updated_body = _apply_extra_mut(checked_m.body, extra_mut)
            new_methods.append(replace(m, params=updated_params, body=updated_body))
        new_classes.append(replace(cls, methods=tuple(new_methods)))

    return replace(module, functions=tuple(new_funcs), classes=tuple(new_classes))
