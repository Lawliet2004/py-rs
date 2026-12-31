"""Which values integer expressions can have, to leave out checks for overflow that cannot fail.

Every variable gets one range for the whole function, which covers all places that set it. What is
not understood has the full range of 64 bits, so its operations keep their checks.
"""

from __future__ import annotations

from dataclasses import fields

from pyrs.ir import (
    AssignStmt,
    AugAssignStmt,
    BinOpExpr,
    BinOpKind,
    BoolOpExpr,
    BoolOpKind,
    CallExpr,
    CmpOpKind,
    CompareExpr,
    ConstExpr,
    DeclLocalStmt,
    DictCompExpr,
    Expr,
    ForEnumerateStmt,
    ForRangeStmt,
    FunctionIR,
    GenReduceExpr,
    IfExpExpr,
    ListCompExpr,
    SetCompExpr,
    Type,
    UnaryOpExpr,
    UnaryOpKind,
    VarExpr,
    walk,
)

Range = tuple[int, int]

LOWEST, HIGHEST = -(2**63), 2**63 - 1
FULL: Range = (LOWEST, HIGHEST)
# No machine has the memory for longer containers.
_LONGEST = 2**57
# A variable that starts small and changes by at most this much in each step would need centuries
# to reach the end of 64 bits.
_SMALL_STEP = 256
_COUNTER = 2**62


def _strings(value: object) -> set[str]:
    if isinstance(value, str):
        return {value}
    if isinstance(value, tuple):
        return {s for item in value for s in _strings(item)}
    return set()


class ValueRanges:
    def __init__(self, fn: FunctionIR, changed: set[str]) -> None:
        """`changed` names the variables that calls inside of the function can set."""
        self._known: dict[str, Range] = {}
        self._active: set[str] = set()
        self._params = {p.name for p in fn.params}
        # What sets each variable: a value, the two ends of a range, or None if it is unclear.
        self._set_by: dict[str, list[object]] = {p.name: [None] for p in fn.params}
        for name in changed:
            self._add(name, None)
        for node in walk(fn.body):
            if isinstance(node, (VarExpr, ConstExpr, DeclLocalStmt)):
                continue
            clear: str | None = None
            if isinstance(node, AssignStmt) and node.target_ty == Type.INT:
                clear = node.target
                self._add(clear, node.value)
            elif isinstance(node, AugAssignStmt) and node.value.ty == Type.INT:
                clear = node.target
                own = VarExpr(clear, Type.INT)
                self._add(clear, BinOpExpr(node.op, own, node.value, Type.INT))
            elif isinstance(node, ForRangeStmt):
                clear = node.target
                self._add(clear, (node.start, node.stop, node.step))
            elif (
                isinstance(node, ForEnumerateStmt)
                and node.start is None
                and node.idx_target != node.val_target
            ):
                clear = node.idx_target
                self._add(clear, (ConstExpr(0, Type.INT), ConstExpr(_LONGEST, Type.INT), None))
            elif isinstance(node, (ListCompExpr, SetCompExpr, GenReduceExpr, DictCompExpr)):
                by = node.iterable
                name = node.key_target if isinstance(node, DictCompExpr) else node.target
                if isinstance(by, CallExpr) and by.is_builtin and by.func_name == "__range":
                    zero, clear, args = ConstExpr(0, Type.INT), name, by.args
                    start, stop = (zero, args[0]) if len(args) == 1 else args[:2]
                    self._add(name, (start, stop, args[2] if len(args) == 3 else None))
            for f in fields(node):  # type: ignore[arg-type]
                for name in _strings(getattr(node, f.name)):
                    if name != clear:
                        self._add(name, None)

    def _add(self, name: str, value: object) -> None:
        self._set_by.setdefault(name, []).append(value)

    def rule_out(self, test: Expr) -> None:
        """A test at the start of a function that ends it if true: `if n < 2: return n`. What was
        worked out from the same argument before the test holds as well for all that follows."""
        if isinstance(test, BoolOpExpr) and test.op == BoolOpKind.OR:
            for part in test.values:
                self.rule_out(part)
        if not isinstance(test, CompareExpr) or len(test.ops) != 1:
            return
        var, op, limit = test.left, test.ops[0], test.comparators[0]
        if not (isinstance(var, VarExpr) and var.ty == Type.INT and isinstance(limit, ConstExpr)):
            return
        if var.name not in self._params or len(self._set_by[var.name]) != 1:
            return
        if type(limit.value) is not int:
            return
        low, high = self._variable(var.name)
        if op in (CmpOpKind.LT, CmpOpKind.LT_E):
            low = max(low, limit.value + (op == CmpOpKind.LT_E))
        elif op in (CmpOpKind.GT, CmpOpKind.GT_E):
            high = min(high, limit.value - (op == CmpOpKind.GT_E))
        elif op == CmpOpKind.EQ:
            low += limit.value == low
            high -= limit.value == high
        if low <= high:
            # Others may have been worked out from the wider range, which is only too careful.
            self._known[var.name] = low, high

    def fits(self, expr: BinOpExpr) -> bool:
        """Whether `+`, `-` or `*` cannot leave 64 bits."""
        low, high = self._result(expr)
        return low >= LOWEST and high <= HIGHEST

    def of(self, expr: Expr) -> Range:
        """The lowest and highest value of an `int` expression."""
        if expr.ty != Type.INT:
            return FULL
        if isinstance(expr, ConstExpr):
            return (expr.value, expr.value) if type(expr.value) is int else FULL
        if isinstance(expr, VarExpr):
            return self._variable(expr.name)
        if isinstance(expr, CallExpr) and expr.is_builtin and expr.func_name == "len":
            arg = expr.args[0]
            is_range = isinstance(arg, CallExpr) and arg.func_name == "__range"
            return FULL if is_range else (0, _LONGEST)
        if isinstance(expr, IfExpExpr):
            return self._either([self.of(expr.body), self.of(expr.orelse)])
        if isinstance(expr, UnaryOpExpr) and expr.op == UnaryOpKind.NEG:
            low, high = self.of(expr.operand)
            return self._checked((-high, -low))
        if isinstance(expr, BinOpExpr):
            return self._checked(self._result(expr))
        return FULL

    @staticmethod
    def _checked(found: Range) -> Range:
        """An operation that leaves 64 bits raises, so its result is always inside of them."""
        return max(found[0], LOWEST), min(found[1], HIGHEST)

    @staticmethod
    def _either(found: list[Range]) -> Range:
        return min(low for low, _ in found), max(high for _, high in found)

    def _result(self, expr: BinOpExpr) -> Range:
        by = expr.right.value if isinstance(expr.right, ConstExpr) else None
        if expr.left.ty != Type.INT or expr.right.ty != Type.INT:
            return LOWEST - 1, HIGHEST + 1
        if type(by) is int and by > 0:
            if expr.op == BinOpKind.MOD:
                return 0, by - 1
            if expr.op == BinOpKind.BIT_AND:
                return 0, by
            if expr.op == BinOpKind.FLOOR_DIV:
                low, high = self.of(expr.left)
                return low // by, high // by
        if expr.op not in (BinOpKind.ADD, BinOpKind.SUB, BinOpKind.MULT):
            return LOWEST - 1, HIGHEST + 1
        (a, b), (c, d) = self.of(expr.left), self.of(expr.right)
        if expr.op == BinOpKind.ADD:
            return a + c, b + d
        if expr.op == BinOpKind.SUB:
            return a - d, b - c
        ends = (a * c, a * d, b * c, b * d)
        return min(ends), max(ends)

    def _variable(self, name: str) -> Range:
        if name in self._known:
            return self._known[name]
        if name in self._active:
            return FULL  # depends on itself
        values = self._set_by.get(name)
        if not values or None in values:
            return FULL
        self._active.add(name)
        try:
            steps = [v for v in values if self._is_small_step(v, name)]
            found = [self._set_to(v) for v in values if not any(v is s for s in steps)]
            result = self._either(found) if found else FULL
            if steps:
                near = found and -_COUNTER <= result[0] and result[1] <= _COUNTER
                up = any(self._step(v) > 0 for v in steps)
                down = any(self._step(v) < 0 for v in steps)
                result = (result[0] - _COUNTER * down, result[1] + _COUNTER * up) if near else FULL
                result = self._checked(result)
        finally:
            self._active.discard(name)
        # Found while others are being worked out, it may be too wide, but never too narrow.
        self._known[name] = result
        return result

    def _set_to(self, value: object) -> Range:
        if isinstance(value, tuple):
            start, stop, step = value
            (low, first), (last, high) = self.of(start), self.of(stop)
            if step is not None and not (
                isinstance(step, ConstExpr) and type(step.value) is int and step.value > 0
            ):
                return self._either([(low, first), (last, high)])
            return low, max(high - 1, low)
        return self.of(value)  # type: ignore[arg-type]

    @staticmethod
    def _step(value: object) -> int:
        assert isinstance(value, BinOpExpr) and isinstance(value.right, ConstExpr)
        by = value.right.value
        assert isinstance(by, int)
        return by if value.op == BinOpKind.ADD else -by

    @staticmethod
    def _is_small_step(value: object, name: str) -> bool:
        """`name + 1` and the like."""
        return (
            isinstance(value, BinOpExpr)
            and value.op in (BinOpKind.ADD, BinOpKind.SUB)
            and isinstance(value.left, VarExpr)
            and value.left.name == name
            and isinstance(value.right, ConstExpr)
            and type(value.right.value) is int
            and abs(value.right.value) <= _SMALL_STEP
        )
