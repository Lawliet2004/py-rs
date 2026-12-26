"""NumPy operations on whole arrays: operators, reductions, parts of arrays and `np.*` functions.

Simple operations are compiled (`_runtime/arrays.rs`). Everything whose last digit depends on
NumPy's own kernels, such as `np.exp` or a matrix product, is computed by NumPy itself.

A part of an array (`a[1:]`, `m[i]`, `m.T`) shares its memory in NumPy. Used directly it is a view
here too; stored in a variable it is a copy, and the aliasing analysis refuses programs that could
tell the difference.
"""

from __future__ import annotations

import ast
from collections.abc import Callable

from pyrs.frontend.types import BINOP_MAP, _parse_numpy_dtype
from pyrs.ir import (
    ArrayAttrExpr,
    ArrayType,
    BinOpExpr,
    BinOpKind,
    CallExpr,
    CmpOpKind,
    ConstExpr,
    Expr,
    ExprStmt,
    IndexExpr,
    ListType,
    MethodCallExpr,
    PyrsType,
    TupleLitExpr,
    TupleType,
    Type,
    UnaryOpExpr,
    UnaryOpKind,
    VarExpr,
)

_REALS = ("f64", "f32")
_INTS = ("i64", "i32")
_NONE = ConstExpr(None, Type.VOID)

_REAL_FUNCTIONS = frozenset(
    "exp exp2 log log2 log10 expm1 log1p sin cos tan arcsin arccos arctan sinh cosh tanh arcsinh "
    "arccosh arctanh cbrt deg2rad rad2deg degrees radians".split()
)
_SIMPLE_FUNCTIONS = frozenset(
    "sqrt abs absolute floor ceil trunc square sign isnan isinf isfinite negative "
    "logical_not".split()
)
ARRAY_REDUCTIONS = frozenset(
    "sum mean min max amin amax argmin argmax any all std var prod".split()
)
_OPERATORS = {
    "add": BinOpKind.ADD,
    "subtract": BinOpKind.SUB,
    "multiply": BinOpKind.MULT,
    "divide": BinOpKind.DIV,
    "true_divide": BinOpKind.DIV,
    "floor_divide": BinOpKind.FLOOR_DIV,
    "mod": BinOpKind.MOD,
    "remainder": BinOpKind.MOD,
    "power": BinOpKind.POW,
    "logical_and": BinOpKind.BIT_AND,
    "logical_or": BinOpKind.BIT_OR,
}
# Methods that do what the function of the same name does.
_METHODS = ARRAY_REDUCTIONS - {"amin", "amax"} | {
    "cumsum",
    "dot",
    "round",
    "clip",
    "repeat",
    "argsort",
    "trace",
}
_OWN_METHODS = frozenset("copy flatten tolist astype reshape fill sort transpose".split())
_VIEWS = ("np:view", "np:T")


def is_array(ty: PyrsType) -> bool:
    return isinstance(ty, ArrayType)


def is_view(expr: Expr) -> bool:
    """Whether NumPy gives an object here that shares the memory of another array."""
    return isinstance(expr, CallExpr) and expr.is_builtin and expr.func_name in _VIEWS


def joint_dtype(a: str, b: str) -> str:
    if a == b or b == "bool":
        return a
    if a == "bool":
        return b
    if a in _INTS and b in _INTS:
        return "i64"
    return "f64"


def _of(ty: PyrsType, ndim: int) -> bool:
    return isinstance(ty, ArrayType) and ty.ndim == ndim and ty.dtype != "bool"


def _real(ty: PyrsType) -> str:
    return ty.dtype if isinstance(ty, ArrayType) and ty.dtype in _REALS else "f64"


def _joint(a: PyrsType, b: PyrsType) -> str:
    assert isinstance(a, ArrayType) and isinstance(b, ArrayType)
    return joint_dtype(a.dtype, b.dtype)


def _scalar(dtype: str) -> PyrsType | None:
    return {"f64": Type.FLOAT, "i64": Type.INT}.get(dtype)


def _product(*tys: PyrsType) -> PyrsType | None:
    if len(tys) != 2 or not all(_of(t, 1) or _of(t, 2) for t in tys):
        return None
    a, b = tys
    assert isinstance(a, ArrayType) and isinstance(b, ArrayType)
    dims = a.ndim + b.ndim - 2
    return _scalar(_joint(a, b)) if dims == 0 else ArrayType(_joint(a, b), dims)


def _running(*tys: PyrsType) -> PyrsType | None:
    a = tys[0]
    if len(tys) != 1 or not isinstance(a, ArrayType) or a.ndim != 1:
        return None
    return a if a.dtype in _REALS else ArrayType("i64", 1)


def _given(ndims: tuple[int, ...], *rest: Type) -> Callable[..., bool]:
    def fits(*tys: PyrsType) -> bool:
        return (
            len(tys) == 1 + len(rest)
            and any(_of(tys[0], n) for n in ndims)
            and all(
                t == r or (t, r) == (Type.INT, Type.FLOAT)
                for t, r in zip(tys[1:], rest, strict=True)
            )
        )

    return fits


def _same(ndims: tuple[int, ...], *rest: Type) -> Callable[..., PyrsType | None]:
    fits = _given(ndims, *rest)
    return lambda *tys: tys[0] if fits(*tys) else None


def _number(
    ndims: tuple[int, ...], result: PyrsType, *rest: Type
) -> Callable[..., PyrsType | None]:
    fits = _given(ndims, *rest)
    return lambda *tys: result if fits(*tys) else None


def _pair(
    result: Callable[[PyrsType, PyrsType], PyrsType], first: int, second: int
) -> Callable[..., PyrsType | None]:
    return lambda *tys: (
        result(*tys) if len(tys) == 2 and _of(tys[0], first) and _of(tys[1], second) else None
    )


def _solution(*tys: PyrsType) -> PyrsType | None:
    if len(tys) != 2 or not _of(tys[0], 2) or not (_of(tys[1], 1) or _of(tys[1], 2)):
        return None
    if "f32" in (_real(tys[0]), _real(tys[1])):
        return None
    assert isinstance(tys[1], ArrayType)
    return ArrayType("f64", tys[1].ndim)


def _found(*tys: PyrsType) -> PyrsType | None:
    if len(tys) != 2 or not _of(tys[0], 1):
        return None
    if tys[1] in (Type.INT, Type.FLOAT):
        return Type.INT
    return ArrayType("i64", 1) if _of(tys[1], 1) else None


def _between(*tys: PyrsType) -> PyrsType | None:
    a = tys[0]
    if len(tys) != 3 or not isinstance(a, ArrayType) or a.dtype not in ("f64", "i64"):
        return None
    allowed = (Type.INT, Type.FLOAT) if a.dtype == "f64" else (Type.INT,)
    return a if tys[1] in allowed and tys[2] in allowed else None


# Functions that NumPy itself computes: the type of the result for the types of the arguments, or
# None if they are not supported, and whether the result depends on how the array is laid out.
_CALLS: dict[str, tuple[Callable[..., PyrsType | None], bool]] = {
    "dot": (_product, True),
    "matmul": (_product, True),
    "inner": (_pair(lambda a, b: _scalar(_joint(a, b)) or Type.VOID, 1, 1), True),
    "outer": (_pair(lambda a, b: ArrayType(_joint(a, b), 2), 1, 1), False),
    "convolve": (_pair(lambda a, b: ArrayType(_joint(a, b), 1), 1, 1), True),
    "cross": (_pair(lambda a, b: ArrayType(_joint(a, b), 1), 1, 1), False),
    "cumsum": (_running, False),
    "cumprod": (_running, False),
    "sort": (_same((1, 2)), False),
    "argsort": (_number((1,), ArrayType("i64", 1)), False),
    "diff": (_same((1,)), False),
    "unique": (_same((1,)), False),
    "roll": (_same((1,), Type.INT), False),
    "repeat": (_same((1,), Type.INT), False),
    "tile": (_same((1,), Type.INT), False),
    "triu": (_same((2,)), False),
    "tril": (_same((2,)), False),
    "clip": (_between, False),
    "median": (_number((1, 2), Type.FLOAT), True),
    "percentile": (_number((1, 2), Type.FLOAT, Type.FLOAT), False),
    "quantile": (_number((1, 2), Type.FLOAT, Type.FLOAT), False),
    "count_nonzero": (lambda *tys: Type.INT if len(tys) == 1 and is_array(tys[0]) else None, False),
    "flatnonzero": (
        lambda *tys: ArrayType("i64", 1) if len(tys) == 1 and is_array(tys[0]) else None,
        False,
    ),
    "searchsorted": (_found, False),
    "bincount": (
        lambda *tys: tys[0] if tys == (ArrayType("i64", 1),) else None,
        False,
    ),
    "interp": (
        lambda *tys: ArrayType("f64", 1) if len(tys) == 3 and all(_of(t, 1) for t in tys) else None,
        False,
    ),
    "array_equal": (
        lambda *tys: Type.BOOL if len(tys) == 2 and all(map(is_array, tys)) else None,
        False,
    ),
    "allclose": (
        lambda *tys: Type.BOOL if len(tys) == 2 and all(map(is_array, tys)) else None,
        False,
    ),
    "linspace": (
        lambda *tys: (
            ArrayType("f64", 1)
            if len(tys) in (2, 3)
            and all(t in (Type.INT, Type.FLOAT) for t in tys[:2])
            and tys[2:] in ((), (Type.INT,))
            else None
        ),
        False,
    ),
    "eye": (lambda *tys: ArrayType("f64", 2) if tys == (Type.INT,) else None, False),
    "identity": (lambda *tys: ArrayType("f64", 2) if tys == (Type.INT,) else None, False),
    "linalg.norm": (_number((1, 2), Type.FLOAT), True),
    "linalg.det": (_number((2,), Type.FLOAT), True),
    "linalg.inv": (lambda *tys: _solution(tys[0], tys[0]) if len(tys) == 1 else None, True),
    "linalg.solve": (_solution, True),
}
_JOINS = {"concatenate": 0, "hstack": 0, "vstack": 2, "stack": 2, "column_stack": 2}


def _stored_parts(func: ast.FunctionDef) -> set[str]:
    def pairs(target: ast.expr, value: ast.expr) -> list[tuple[ast.expr, ast.expr]]:
        if isinstance(target, ast.Tuple) and isinstance(value, ast.Tuple):
            return [p for t, v in zip(target.elts, value.elts, strict=False) for p in pairs(t, v)]
        return [(target, value)]

    stored: list[tuple[ast.expr, ast.expr]] = []
    for n in ast.walk(func):
        if isinstance(n, ast.Assign):
            stored += [p for t in n.targets for p in pairs(t, n.value)]
        elif isinstance(n, ast.AnnAssign | ast.NamedExpr) and n.value is not None:
            stored.append((n.target, n.value))
    params = {a.arg for a in func.args.args}
    # A parameter that gets another value is copied when the function starts.
    found = {t.id for t, _ in stored if isinstance(t, ast.Name) and t.id in params}

    def is_part(value: ast.expr) -> bool:
        if isinstance(value, ast.Name):
            return value.id in found or value.id in params
        if isinstance(value, ast.IfExp):
            return is_part(value.body) or is_part(value.orelse)
        if isinstance(value, ast.Call):
            return isinstance(value.func, ast.Attribute) and value.func.attr == "transpose"
        if isinstance(value, ast.BinOp | ast.Compare | ast.UnaryOp | ast.Constant):
            return False
        return isinstance(value, ast.Subscript | ast.Attribute | ast.BoolOp)

    while True:
        more = {
            n.id
            for target, value in stored
            if is_part(value)
            for n in ast.walk(target)
            if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)
        }
        if more <= found:
            return found
        found |= more


class _ArraysMixin:
    """Whole-array operations for `_FunctionLowerer`."""

    # --- operators ---

    def _np(self, name: str, args: tuple[Expr, ...], ty: PyrsType) -> CallExpr:
        self.uses_numpy = True
        for arg in args:
            real_sum = name in ("red:sum", "red:mean", "red:std", "red:var") and arg.ty != Type.INT
            if name.startswith("solid:") or (
                real_sum and isinstance(arg.ty, ArrayType) and arg.ty.ndim == 2
            ):
                self._check_layout(arg, name.partition(":")[2])
        return CallExpr(f"np:{name}", args, ty, is_builtin=True)

    def _np_product(self, left: Expr, right: Expr, node: ast.Call) -> Expr:
        ty = _product(left.ty, right.ty)
        if ty is None:
            raise self._err(node, f"Unsupported operands for '@': '{left.ty}' and '{right.ty}'")
        return self._np("solid:matmul", (left, right), ty)

    def _check_layout(self, array: Expr, name: str) -> None:
        """Compiled code stores parts of arrays without the gaps that they have in NumPy."""
        if not (isinstance(array, VarExpr) and array.name in self._stored_parts()):
            return
        node = next(
            n for n in ast.walk(self.func) if isinstance(n, ast.Name) and n.id == array.name
        )
        raise self._err(
            node,
            f"'{array.name}' may be a part of another array, and the last digit of np.{name}() "
            "depends on how the array is stored",
            hint=f"Store a copy: {array.name} = ....copy(), or use the part directly",
        )

    def _check_returned_array(self, value: Expr, node: ast.AST) -> None:
        part = isinstance(value, VarExpr) and value.name in self._stored_parts()
        if is_array(value.ty) and (is_view(value) or part):
            # A parameter with a new value is a new array.
            known = [n for n in self.param_names if isinstance(value, VarExpr) and n == value.name]
            if not known:
                raise self._err(
                    node,
                    "Returning a part of an array would return a copy instead of a view",
                    hint="Return a copy explicitly with .copy()",
                )

    def _array_statement(self, node: ast.stmt, cur_init: set[str]) -> ExprStmt | None:
        """`a[1:] = x`, `a += x`, `self.w[i] -= x`; None for anything else."""
        op: BinOpKind | None = None
        index: ast.expr | None = None
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            target = node.targets[0]
            if not isinstance(target, ast.Subscript):
                return None
        elif isinstance(node, ast.AugAssign):
            target = node.target
        else:
            return None
        if isinstance(target, ast.Subscript):
            target, index = target.value, target.slice
        if isinstance(target, ast.Name) and target.id not in cur_init:
            return None
        if not is_array(self._declared_type(target) or Type.VOID):
            return None
        if isinstance(node, ast.AugAssign):
            if type(node.op) not in BINOP_MAP:
                raise self._err(node, "Unsupported operator for a NumPy array")
            op = BINOP_MAP[type(node.op)]
        return self._array_store(target, index, op, node.value, cur_init)

    def _stored_parts(self) -> set[str]:
        """Variables that may hold a part of an array, such as `row = m[i]`."""
        if self.array_parts is None:
            self.array_parts = _stored_parts(self.func)
        return self.array_parts

    def _full(self, node: ast.Call, cur_init: set[str]) -> Expr:
        value = self._lower_expr(node.args[1], cur_init)
        kinds = {Type.BOOL: "bool", Type.INT: "i64", Type.FLOAT: "f64"}
        if value.ty not in kinds:
            raise self._err(node.args[1], f"np.full() cannot store '{value.ty}'")
        dtype = kinds[value.ty]
        for kw in node.keywords:
            if kw.arg != "dtype":
                raise self._err(kw, f"Unsupported keyword '{kw.arg}' in np.full()")
            dtype = _parse_numpy_dtype(kw.value, self.parsed)
        if joint_dtype(dtype, kinds[value.ty]) != dtype and not (
            dtype in _REALS or value.ty == Type.INT and dtype == "i32"
        ):
            raise self._err(node, "np.full() would cut off this value")
        shape = node.args[0]
        raw = shape.elts if isinstance(shape, ast.Tuple) else [shape]
        sizes = tuple(self._lower_expr(n, cur_init) for n in raw)
        if len(sizes) not in (1, 2) or any(n.ty != Type.INT for n in sizes):
            raise self._err(shape, "Array shape must be 'int' or '(int, int)'")
        return self._np("full", (value, *sizes), ArrayType(dtype, len(sizes)))

    def _table(self, rows: Expr, node: ast.Call) -> Expr:
        assert isinstance(rows.ty, ListType) and isinstance(rows.ty.elem, ListType)
        kinds = {Type.BOOL: "bool", Type.INT: "i64", Type.FLOAT: "f64"}
        elem = rows.ty.elem.elem
        if elem not in kinds:
            raise self._err(node, "np.array() expects lists of int, float, or bool")
        dtype = kinds[elem]
        for kw in node.keywords:
            if kw.arg != "dtype":
                raise self._err(kw, f"Unsupported keyword '{kw.arg}' in np.array()")
            dtype = _parse_numpy_dtype(kw.value, self.parsed)
        if elem == Type.FLOAT and dtype not in _REALS:
            raise self._err(node, "np.array() would cut off these values")
        return self._np(f"table:{elem}", (rows,), ArrayType(dtype, 2))

    def _array_operand(self, scalar: Expr, dtype: str, node: ast.AST) -> str:
        """Element type of the result of combining an array with one number."""
        kind = {Type.BOOL: "bool", Type.INT: "i64", Type.FLOAT: "f64"}.get(scalar.ty)
        if kind is None:
            raise self._err(node, f"Cannot combine a NumPy array with '{scalar.ty}'")
        if kind == "bool" or dtype == "f64":
            return dtype
        if dtype in ("bool", "i64"):
            return kind
        # NumPy looks at where a number comes from: `x32 * 2.0` stays float32, but
        # `x32 * other[0]` is float64.
        value = scalar.operand if isinstance(scalar, UnaryOpExpr) else scalar
        plain = isinstance(value, ConstExpr) or (
            isinstance(value, CallExpr) and value.is_builtin and value.func_name in ("float", "len")
        )
        if dtype == "i32" and kind == "f64":
            return "f64"
        if not plain:
            raise self._err(
                node,
                f"NumPy's result type for a {'float32' if dtype == 'f32' else 'int32'} array and "
                "this number depends on whether it is a NumPy or a Python number",
                hint="Use a literal or float(...), or convert the array with .astype(...)",
            )
        if dtype == "i32" and isinstance(value, ConstExpr) and not -(2**31) < value.value < 2**31:
            raise self._err(node, "This number does not fit into an int32 array")
        return dtype

    def _joint_type(self, left: Expr, right: Expr, node: ast.AST) -> tuple[str, int]:
        if isinstance(left.ty, ArrayType) and isinstance(right.ty, ArrayType):
            return joint_dtype(left.ty.dtype, right.ty.dtype), max(left.ty.ndim, right.ty.ndim)
        array, number = (left, right) if is_array(left.ty) else (right, left)
        assert isinstance(array.ty, ArrayType)
        return self._array_operand(number, array.ty.dtype, node), array.ty.ndim

    def _array_binop(self, op: BinOpKind, left: Expr, right: Expr, node: ast.AST) -> Expr | None:
        if not (is_array(left.ty) or is_array(right.ty)):
            return None
        for side in (left, right):
            if isinstance(side.ty, ListType):
                raise self._err(node, "Use np.array(...) to combine a list with an array")
        dtype, ndim = self._joint_type(left, right, node)
        bitwise = op in (BinOpKind.BIT_AND, BinOpKind.BIT_OR, BinOpKind.BIT_XOR)
        if op in (BinOpKind.LSHIFT, BinOpKind.RSHIFT) or (bitwise and dtype in _REALS):
            raise self._err(node, f"Unsupported operator '{op.value}' for these arrays")
        if dtype == "bool" and not bitwise and op != BinOpKind.DIV:
            if op not in (BinOpKind.ADD, BinOpKind.MULT):
                raise self._err(
                    node,
                    f"NumPy does not support '{op.value}' for bool arrays in a useful way",
                    hint="Use '&', '|' and '^', or convert with .astype(np.int64)",
                )
            op = BinOpKind.BIT_OR if op == BinOpKind.ADD else BinOpKind.BIT_AND
        if op == BinOpKind.DIV and dtype not in _REALS:
            dtype = "f64"
        if op == BinOpKind.POW and dtype in _REALS:
            return self._real_power(left, right, dtype, ndim)
        return self._np(f"bin:{op.name}", (left, right), ArrayType(dtype, ndim))

    def _real_power(self, left: Expr, right: Expr, dtype: str, ndim: int) -> Expr:
        ty = ArrayType(dtype, ndim)
        if isinstance(right, ConstExpr) and isinstance(left.ty, ArrayType):
            if right.value == 2:
                return self._np("un:square", (left,), ty)
            if right.value == 0.5 and left.ty.dtype in _REALS:
                return self._np("un:sqrt", (left,), ty)
        return self._np("call:power", (left, right), ty)

    def _array_compare(self, op: CmpOpKind, left: Expr, right: Expr, node: ast.AST) -> Expr | None:
        if not (is_array(left.ty) or is_array(right.ty)):
            return None
        if op in (CmpOpKind.IN, CmpOpKind.NOT_IN, CmpOpKind.IS, CmpOpKind.IS_NOT):
            raise self._err(node, f"Unsupported comparison '{op.value}' with a NumPy array")
        _, ndim = self._joint_type(left, right, node)
        return self._np(f"cmp:{op.name}", (left, right), ArrayType("bool", ndim))

    def _array_unary(self, op: UnaryOpKind, operand: Expr, node: ast.AST) -> Expr | None:
        ty = operand.ty
        if not isinstance(ty, ArrayType):
            return None
        if op == UnaryOpKind.NOT:
            raise self._truth_of_array(node)
        if op == UnaryOpKind.INVERT:
            if ty.dtype in _REALS:
                raise self._err(node, "'~' needs an array of bool or int")
            return self._np("un:invert", (operand,), ty)
        if ty.dtype == "bool":
            raise self._err(node, "NumPy has no '-' for bool arrays", hint="Use '~'")
        return self._np("un:neg" if op == UnaryOpKind.NEG else "un:copy", (operand,), ty)

    def _truth_of_array(self, node: ast.AST) -> Exception:
        return self._err(
            node,
            "The truth value of an array with more than one element is ambiguous",
            hint="Use a.any() or a.all()",
        )

    # --- parts ---

    def _array_axes(
        self, index: ast.expr, ty: ArrayType, cur_init: set[str]
    ) -> tuple[tuple[Expr, ...], int]:
        """The index for each axis, and how many axes are left."""
        given = list(index.elts) if isinstance(index, ast.Tuple) else [index]
        if len(given) > ty.ndim:
            raise self._err(index, f"Too many indices: the array has {ty.ndim} dimension(s)")
        everything = ast.copy_location(ast.Slice(None, None, None), index)
        given += [everything] * (ty.ndim - len(given))
        axes: list[Expr] = []
        for part in given:
            if isinstance(part, ast.Slice):
                bounds = []
                for bound in (part.lower, part.upper, part.step):
                    value = self._lower_expr(bound, cur_init) if bound is not None else _NONE
                    if bound is not None and value.ty != Type.INT:
                        raise self._err(bound, f"Slice bounds must be 'int', got '{value.ty}'")
                    bounds.append(value)
                axes.append(CallExpr("np:range", tuple(bounds), Type.VOID, is_builtin=True))
                continue
            value = self._lower_expr(part, cur_init)
            if value.ty != Type.INT:
                raise self._err(part, f"Unsupported array index of type '{value.ty}'")
            axes.append(value)
        left = sum(isinstance(a, CallExpr) and a.func_name == "np:range" for a in axes)
        return tuple(axes), left

    def _array_part(self, array: Expr, index: ast.expr, cur_init: set[str]) -> Expr | None:
        """`a[1:]`, `m[i]`, `m[:, j]`, `a[mask]` or `a[positions]`; None for a single element."""
        ty = array.ty
        assert isinstance(ty, ArrayType)
        if not isinstance(index, (ast.Slice, ast.Tuple)):
            chosen = self._lower_expr(index, cur_init)
            if isinstance(chosen.ty, ArrayType):
                if chosen.ty.dtype == "bool" and chosen.ty.ndim == ty.ndim:
                    return self._np("select", (array, chosen), ArrayType(ty.dtype, 1))
                if chosen.ty == ArrayType("i64", 1) and ty.ndim == 1:
                    return self._np("take", (array, chosen), ty)
                raise self._err(index, f"Unsupported array index of type '{chosen.ty}'")
        axes, left = self._array_axes(index, ty, cur_init)
        if left == 0:
            return None
        return self._np("view", (array, *axes), ArrayType(ty.dtype, left))

    def _array_store(
        self,
        owner: ast.expr,
        index: ast.expr | None,
        op: BinOpKind | None,
        raw: ast.expr,
        cur_init: set[str],
    ) -> ExprStmt | None:
        """`a[1:] = x`, `a[mask] += x` or `a += x`; None for one element of a variable."""
        array = self._lower_place(owner, cur_init)
        ty = array.ty
        assert isinstance(ty, ArrayType)
        place: tuple[Expr, ...] = ()
        ndim = ty.ndim
        if index is not None:
            if not isinstance(index, (ast.Slice, ast.Tuple)):
                chosen = self._lower_expr(index, cur_init)
                if isinstance(chosen.ty, ArrayType):
                    if chosen.ty != ArrayType("bool", ty.ndim):
                        raise self._err(index, "Only a mask of the same shape can select elements")
                    place = (chosen,)
            if not place:
                place, ndim = self._array_axes(index, ty, cur_init)
                if ndim == 0:
                    if isinstance(array, VarExpr):
                        return None
                    return self._element_store(array, place, op, raw, cur_init)
        value = self._lower_expr(raw, cur_init)
        if isinstance(value.ty, ArrayType):
            if place and is_array(place[0].ty):
                raise self._err(raw, "Only one number can be stored through a mask")
            if value.ty.ndim > ndim:
                raise self._err(
                    raw, f"Cannot store a {value.ty.ndim}-D array in {ndim} dimension(s)"
                )
        target = ArrayType(ty.dtype, ndim)
        if op is None:
            result = target
            if isinstance(value.ty, ArrayType):
                result = ArrayType(joint_dtype(ty.dtype, value.ty.dtype), ndim)
            elif value.ty not in (Type.BOOL, Type.INT, Type.FLOAT):
                raise self._err(raw, f"Cannot store '{value.ty}' in a NumPy array")
            elif (
                value.ty == Type.FLOAT and ty.dtype not in _REALS or ty.dtype == "bool" != value.ty
            ):
                result = ArrayType("bool" if ty.dtype != "bool" else "i64", ndim)
            action = "SET"
        else:
            joint = self._array_binop(op, VarExpr("", target), value, raw)
            assert isinstance(joint, CallExpr)
            result, action = joint.ty, joint.func_name.removeprefix("np:")
            if action.startswith("call:"):
                raise self._err(raw, "Unsupported exponent for '**='", hint="Write a = a ** b")
        if result != target:
            raise self._err(
                raw,
                f"NumPy would have to convert these values to store them in '{ty}'",
                hint="Convert them explicitly with .astype(...)",
            )
        self.uses_numpy = True
        args = (ConstExpr(action, Type.STR), value, *place)
        return ExprStmt(MethodCallExpr(array, "__np_store", args, Type.VOID))

    def _element_store(
        self,
        array: Expr,
        place: tuple[Expr, ...],
        op: BinOpKind | None,
        raw: ast.expr,
        cur_init: set[str],
    ) -> ExprStmt:
        assert isinstance(array.ty, ArrayType)
        elem = array.ty.elem_py_type
        value = self._lower_expr(raw, cur_init, expected_ty=elem)
        if op is not None:
            at = place[0] if len(place) == 1 else TupleLitExpr(place, TupleType((Type.INT,) * 2))
            result = self._check_binop_types(op, elem, value.ty, raw)
            value = BinOpExpr(op, IndexExpr(array, at, elem), value, result)
        value = self._coerce_assign(value, elem, raw)
        self.uses_numpy = True
        args = (ConstExpr("ELEMENT", Type.STR), value, *place)
        return ExprStmt(MethodCallExpr(array, "__np_store", args, Type.VOID))

    # --- attributes and methods ---

    def _array_attribute(self, array: Expr, name: str, node: ast.AST) -> Expr | None:
        ty = array.ty
        assert isinstance(ty, ArrayType)
        if name == "T":
            return self._np("T", (array,), ty) if ty.ndim == 2 else array
        if name == "ndim":
            return ConstExpr(ty.ndim, Type.INT)
        return None

    def _array_method(self, array: Expr, node: ast.Call, cur_init: set[str]) -> Expr:
        assert isinstance(node.func, ast.Attribute) and isinstance(array.ty, ArrayType)
        name, ty = node.func.attr, array.ty
        if name in _METHODS:
            return self._numpy_function(name, node, cur_init, first=array)
        if name in ("copy", "flatten", "ravel", "tolist", "transpose") and not (
            node.args or node.keywords
        ):
            if name == "copy":
                return self._np("un:solid", (array,), ty)
            if name == "transpose":
                return self._np("T", (array,), ty) if ty.ndim == 2 else array
            if name == "tolist":
                return self._to_list(array)
            if name == "ravel":
                raise self._err(
                    node, ".ravel() may share memory with the array", hint="Use .flatten()"
                )
            return self._np("flat", (array,), ArrayType(ty.dtype, 1))
        if name == "astype" and len(node.args) == 1 and not node.keywords:
            dtype = _parse_numpy_dtype(node.args[0], self.parsed)
            if ty.dtype in _REALS and dtype in _INTS:
                return self._np("un:truncate", (array,), ArrayType(dtype, ty.ndim))
            return self._np("un:convert", (array,), ArrayType(dtype, ty.ndim))
        if name == "reshape" and not node.keywords:
            sizes = node.args
            if len(sizes) == 1 and isinstance(sizes[0], ast.Tuple):
                sizes = sizes[0].elts
            return self._reshaped(array, sizes, node, cur_init)
        if name in ("fill", "sort"):
            raw: ast.expr = node.args[0] if name == "fill" and len(node.args) == 1 else node
            if raw is not node:
                everything = ast.copy_location(ast.Slice(None, None, None), node)
                stored = self._array_store(node.func.value, everything, None, raw, cur_init)
                assert stored is not None
                return stored.value
            if name == "sort" and not (node.args or node.keywords):
                array = self._lower_place(node.func.value, cur_init)
                value = self._np("call:sort", (array,), ty)
                args = (ConstExpr("SET", Type.STR), value)
                return MethodCallExpr(array, "__np_store", args, Type.VOID)
        raise self._err(
            node,
            f"Unsupported NumPy array method '.{name}()'",
            hint=f"Supported: {', '.join(sorted(_METHODS | _OWN_METHODS))}",
        )

    def _to_list(self, array: Expr) -> Expr:
        assert isinstance(array.ty, ArrayType)
        ty: PyrsType = ListType(array.ty.elem_py_type)
        return self._np("list", (array,), ty if array.ty.ndim == 1 else ListType(ty))

    def _reshaped(
        self, array: Expr, sizes: list[ast.expr], node: ast.AST, cur_init: set[str]
    ) -> Expr:
        """A new array; NumPy may share the memory, so the argument must not be a variable."""
        assert isinstance(array.ty, ArrayType)
        if isinstance(array, VarExpr) or is_view(array):
            raise self._err(
                node,
                ".reshape() may share memory with the array",
                hint="Write a.copy().reshape(...)",
            )
        shape = [self._lower_expr(s, cur_init) for s in sizes]
        if len(shape) not in (1, 2) or any(s.ty != Type.INT for s in shape):
            raise self._err(node, ".reshape() needs one or two sizes of type 'int'")
        if len(shape) == 1:
            if not (isinstance(shape[0], ConstExpr | UnaryOpExpr)):
                raise self._err(node, "Reshaping to one dimension needs the size -1")
            return self._np("flat", (array,), ArrayType(array.ty.dtype, 1))
        return self._np("rows", (array, *shape), ArrayType(array.ty.dtype, 2))

    # --- functions ---

    def _numpy_function(
        self, name: str, node: ast.Call, cur_init: set[str], *, first: Expr | None = None
    ) -> Expr:
        self.uses_numpy = True
        if name in _JOINS and len(node.args) == 1 and not node.keywords:
            return self._joined_arrays(name, node, cur_init)
        raw = list(node.args)
        given = [first] if first is not None else []
        options = {k.arg: k.value for k in node.keywords}
        axis: ast.expr | None = None
        if name in ARRAY_REDUCTIONS:
            axis = options.pop("axis", None)
            if axis is None and len(raw) + len(given) == 2:
                axis = raw.pop()
        if options and name not in ("zeros_like", "ones_like"):
            raise self._err(node, f"Unsupported keyword '{next(iter(options))}' in np.{name}()")
        args = given + [self._lower_expr(a, cur_init) for a in raw]
        if name in ARRAY_REDUCTIONS and len(args) == 1:
            return self._reduction(name, args[0], axis, node)
        op = _OPERATORS.get(name)
        if op is not None and len(args) == 2:
            if name.startswith("logical_") and any(
                a.ty not in (ArrayType("bool", 1), ArrayType("bool", 2)) for a in args
            ):
                raise self._err(node, f"np.{name}() needs two arrays of bool")
            found = self._array_binop(op, args[0], args[1], node)
            if found is not None:
                return found
        if len(args) == 1:
            found = self._elementwise(name, args[0], node)
            if found is not None:
                return found
        if name in ("minimum", "maximum") and len(args) == 2 and any(is_array(a.ty) for a in args):
            dtype, ndim = self._joint_type(args[0], args[1], node)
            return self._np(f"bin:{name}", tuple(args), ArrayType(dtype, ndim))
        if name in ("arctan2", "hypot") and len(args) == 2:
            if any(is_array(a.ty) for a in args):
                dtype, ndim = self._joint_type(args[0], args[1], node)
                if dtype in _REALS:
                    return self._np(f"call:{name}", tuple(args), ArrayType(dtype, ndim))
            elif all(a.ty in (Type.INT, Type.FLOAT) for a in args):
                return self._np(f"call:{name}", tuple(args), Type.FLOAT)
        if name == "where" and len(args) == 3:
            return self._where(args, node)
        if name in ("zeros_like", "ones_like") and len(args) == 1 and is_array(args[0].ty):
            assert isinstance(args[0].ty, ArrayType)
            dtype = args[0].ty.dtype
            if "dtype" in options:
                dtype = _parse_numpy_dtype(options["dtype"], self.parsed)
            return self._np(f"un:{name}", (args[0],), ArrayType(dtype, args[0].ty.ndim))
        if name == "arange" and 1 <= len(args) <= 3 and all(a.ty == Type.INT for a in args):
            return self._np("count", tuple(args), ArrayType("i64", 1))
        if name == "copy" and len(args) == 1 and is_array(args[0].ty):
            return self._np("un:solid", (args[0],), args[0].ty)
        if name == "round" and args and isinstance(args[0].ty, ArrayType):
            if args[0].ty.dtype in _REALS and [a.ty for a in args[1:]] in ([], [Type.INT]):
                return self._np("call:round", tuple(args), args[0].ty)
        if name == "trace" and len(args) == 1 and _of(args[0].ty, 2):
            return self._np("call:trace", (args[0],), self._checked_scalar(args[0], node))
        rule, solid = _CALLS.get(name, (None, False))
        ty = rule(*(a.ty for a in args)) if rule is not None and args else None
        if ty is not None and ty != Type.VOID:
            return self._np(f"{'solid' if solid else 'call'}:{name}", tuple(args), ty)
        types = ", ".join(f"'{a.ty}'" for a in args)
        known = rule is not None or name in ARRAY_REDUCTIONS or name in _OPERATORS
        raise self._err(
            node,
            f"np.{name}() is not supported for ({types})"
            if known
            else f"Unsupported numpy function 'np.{name}()'",
            hint="Supported numpy constructors: zeros, ones, empty, full, array, arange, linspace; "
            "see docs/LANGUAGE.md for the other functions",
        )

    def _checked_scalar(self, array: Expr, node: ast.AST) -> PyrsType:
        assert isinstance(array.ty, ArrayType)
        if array.ty.dtype == "f32":
            raise self._err(
                node,
                "One number computed from a float32 array stays float32 in NumPy",
                hint="Convert the array first with .astype(np.float64)",
            )
        return Type.FLOAT if array.ty.dtype == "f64" else Type.INT

    def _elementwise(self, name: str, arg: Expr, node: ast.AST) -> Expr | None:
        ty = arg.ty
        if name in _REAL_FUNCTIONS:
            if ty in (Type.INT, Type.FLOAT):
                return self._np(f"call:{name}", (arg,), Type.FLOAT)
            if isinstance(ty, ArrayType) and ty.dtype != "bool":
                return self._np(f"call:{name}", (arg,), ArrayType(_real(ty), ty.ndim))
            return None
        if name not in _SIMPLE_FUNCTIONS:
            return None
        if ty in (Type.INT, Type.FLOAT):
            if name in ("isnan", "isinf", "isfinite"):
                return self._np(f"call:{name}", (arg,), Type.BOOL)
            if name == "sqrt" or ty == Type.FLOAT and name in ("floor", "ceil", "abs", "square"):
                return self._np(f"call:{name}", (arg,), Type.FLOAT)
            return None
        if not isinstance(ty, ArrayType):
            return None
        if name == "logical_not":
            return self._np("un:invert", (arg,), ty) if ty.dtype == "bool" else None
        if ty.dtype == "bool":
            return None
        if name == "sqrt":
            return self._np("un:sqrt", (arg,), ArrayType(_real(ty), ty.ndim))
        if name in ("isnan", "isinf", "isfinite"):
            return self._np(f"un:{name}", (arg,), ArrayType("bool", ty.ndim))
        if name in ("floor", "ceil", "trunc") and ty.dtype in _INTS:
            return self._np("un:copy", (arg,), ty)
        name = {"absolute": "abs", "negative": "neg"}.get(name, name)
        return self._np(f"un:{name}", (arg,), ty)

    def _reduction(self, name: str, array: Expr, axis: ast.expr | None, node: ast.AST) -> Expr:
        ty = array.ty
        if not isinstance(ty, ArrayType):
            raise self._err(node, f"np.{name}() needs an array, got '{ty}'")
        name = {"amin": "min", "amax": "max"}.get(name, name)
        if axis is not None:
            at = ast.literal_eval(axis) if isinstance(axis, ast.Constant | ast.UnaryOp) else None
            if type(at) is not int or not -ty.ndim <= at < ty.ndim:
                raise self._err(axis, "axis must be the number of one of the array's dimensions")
            if ty.ndim == 2:
                dtype = ty.dtype
                if name in ("argmin", "argmax") or name in ("sum", "prod") and dtype not in _REALS:
                    dtype = "i64"
                elif name in ("any", "all"):
                    dtype = "bool"
                elif name in ("mean", "std", "var"):
                    dtype = _real(ty)
                args = (array, ConstExpr(at, Type.INT))
                return self._np(f"solid:{name}", args, ArrayType(dtype, 1))
        if name in ("any", "all"):
            return self._np(f"red:{name}", (array,), Type.BOOL)
        if name in ("argmin", "argmax"):
            return self._np(f"red:{name}", (array,), Type.INT)
        if name in ("min", "max") and ty.dtype == "bool":
            return self._np(f"red:{'all' if name == 'min' else 'any'}", (array,), Type.BOOL)
        scalar = self._checked_scalar(array, node)
        if name in ("mean", "std", "var"):
            return self._np(f"red:{name}", (array,), Type.FLOAT)
        if name == "prod" and scalar == Type.FLOAT:
            return self._np("solid:prod", (array,), scalar)
        return self._np(f"red:{name}", (array,), scalar)

    def _where(self, args: list[Expr], node: ast.AST) -> Expr:
        mask, a, b = args
        if not isinstance(mask.ty, ArrayType) or mask.ty.dtype != "bool":
            raise self._err(node, "np.where() needs an array of bool first")
        if is_array(a.ty) or is_array(b.ty):
            dtype, ndim = self._joint_type(a, b, node)
        else:
            kinds = {Type.BOOL: "bool", Type.INT: "i64", Type.FLOAT: "f64"}
            if a.ty not in kinds or b.ty not in kinds:
                raise self._err(node, "np.where() needs arrays or numbers")
            dtype, ndim = joint_dtype(kinds[a.ty], kinds[b.ty]), mask.ty.ndim
        if ndim != mask.ty.ndim:
            raise self._err(node, "np.where() needs arrays with the same number of dimensions")
        return self._np("where", (mask, a, b), ArrayType(dtype, ndim))

    def _joined_arrays(self, name: str, node: ast.Call, cur_init: set[str]) -> Expr:
        parts = node.args[0]
        if not isinstance(parts, ast.Tuple | ast.List) or not parts.elts:
            raise self._err(node, f"np.{name}() needs a literal tuple or list of arrays")
        args = tuple(self._lower_expr(p, cur_init) for p in parts.elts)
        ty = args[0].ty
        if not isinstance(ty, ArrayType) or any(a.ty != ty for a in args):
            raise self._err(node, f"np.{name}() needs arrays of one type")
        if name == "stack" and ty.ndim == 2:
            raise self._err(node, "Arrays can have at most two dimensions")
        return self._np(f"join:{name}", args, ArrayType(ty.dtype, max(ty.ndim, _JOINS[name])))

    def _array_builtin(self, name: str, args: tuple[Expr, ...], node: ast.AST) -> Expr | None:
        """`abs(a)` and `sum(a)`, which work element by element."""
        if len(args) != 1 or not isinstance(args[0].ty, ArrayType):
            return None
        ty = args[0].ty
        if name == "abs":
            return self._elementwise("abs", args[0], node)
        if name == "sum" and ty.ndim == 1:
            return self._np("one_by_one", args, self._checked_scalar(args[0], node))
        return None


__all__ = ["ArrayAttrExpr", "_ArraysMixin", "is_array", "is_view", "joint_dtype"]
