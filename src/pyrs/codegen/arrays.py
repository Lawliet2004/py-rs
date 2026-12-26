"""Rust code for NumPy operations on whole arrays (see `frontend/arrays.py`)."""

from __future__ import annotations

from pyrs.codegen.helpers import _rust_ident
from pyrs.frontend.arrays import is_array, is_view, joint_dtype
from pyrs.ir import (
    ArrayType,
    CallExpr,
    CmpOpKind,
    ConstExpr,
    Expr,
    MethodCallExpr,
    PyrsType,
    Type,
    VarExpr,
    place_root,
    walk,
)

_KINDS = {Type.BOOL: "bool", Type.INT: "i64", Type.FLOAT: "f64"}
_RANKS = {"bool": 0, "i32": 1, "i64": 1, "f32": 2, "f64": 2}
_REAL = {"ADD": "+", "SUB": "-", "MULT": "*", "DIV": "/"}
_WHOLE = {"ADD": "wrapping_add", "SUB": "wrapping_sub", "MULT": "wrapping_mul"}
_BITS = {"BIT_AND": "&", "BIT_OR": "|", "BIT_XOR": "^"}
_DIVISIONS = {"FLOOR_DIV": "div", "MOD": "mod"}


def _dtype(ty: PyrsType) -> str:
    return ty.dtype if isinstance(ty, ArrayType) else _KINDS[ty]  # type: ignore[index]


def _common(a: PyrsType, b: PyrsType) -> str:
    """Element type in which NumPy combines or compares two operands."""
    x, y = _dtype(a), _dtype(b)
    if is_array(a) and is_array(b):
        return joint_dtype(x, y)
    array, number = (x, y) if is_array(a) else (y, x)
    return number if _RANKS[number] > _RANKS[array] else array


def _cast(code: str, source: str, target: str) -> str:
    if source == target:
        return code
    if target == "bool":
        return f"({code} != {'0' if source.startswith('i') else '0.0'})"
    if source == "bool" and target.startswith("f"):
        return f"({code} as u8 as {target})"
    return f"({code} as {target})"


def _binary(op: str, dtype: str, x: str, y: str) -> str:
    if op in ("minimum", "maximum"):
        return f"arrays::{'smaller' if op == 'minimum' else 'larger'}({x}, {y})"
    if op in _BITS:
        return f"{x} {_BITS[op]} {y}"
    if dtype.startswith("f"):
        if op in _REAL:
            return f"{x} {_REAL[op]} {y}"
        return f"arrays::real_{_DIVISIONS[op]}{'32' if dtype == 'f32' else ''}({x}, {y})"
    if op in _WHOLE:
        return f"{x}.{_WHOLE[op]}({y})"
    function = "int_pow" if op == "POW" else f"int_{_DIVISIONS[op]}"
    if dtype == "i64":
        return f"arrays::{function}({x}, {y})"
    return f"(arrays::{function}({x} as i64, {y} as i64) as {dtype})"


def _unary(name: str, x: str, source: str, target: str) -> str:
    whole = source.startswith("i")
    if name in ("copy", "convert"):
        return _cast(x, source, target)
    if name in ("zeros_like", "ones_like"):
        return _cast("true" if name == "ones_like" else "false", "bool", target)
    if name == "truncate":
        return f"arrays::whole({_cast(x, source, 'f64')})"
    if name == "invert":
        return f"!{x}"
    if name == "sqrt":
        return f"{_cast(x, source, target)}.sqrt()"
    if name == "square":
        return f"{x}.wrapping_mul({x})" if whole else f"{x} * {x}"
    if name == "sign":
        return (
            f"{x}.signum()"
            if whole
            else f"if {x} == 0.0 || {x}.is_nan() {{ {x} + 0.0 }} else {{ {x}.signum() }}"
        )
    if name in ("isnan", "isinf", "isfinite"):
        if whole:
            return "true" if name == "isfinite" else "false"
        method = {"isnan": "is_nan", "isinf": "is_infinite", "isfinite": "is_finite"}[name]
        return f"{x}.{method}()"
    if name == "neg":
        return f"{x}.wrapping_neg()" if whole else f"-{x}"
    if name == "abs" and whole:
        return f"{x}.wrapping_abs()"
    return f"{x}.{name}()"


class _ArraysMixin:
    """Mixed into `RustEmitter`."""

    def _array_in(self, expr: Expr, setup: list[str], *, checked: bool) -> str:
        """A view of the array `expr`; what it needs first is added to `setup`."""
        if isinstance(expr, VarExpr):
            return f"{_rust_ident(expr.name)}.view()"
        if not is_view(expr):
            if self._is_place(expr):
                return f"({self._emit_ref_expr(expr, checked=checked)}).view()"
            tmp = self._next_tmp("array")
            setup.append(f"let {tmp} = {self._emit_expr(expr, checked=checked)};")
            return f"{tmp}.view()"
        assert isinstance(expr, CallExpr)
        base = self._array_in(expr.args[0], setup, checked=checked)
        if expr.func_name == "np:T":
            return f"{base}.reversed_axes()"
        return self._array_place(
            base, expr.args[0].ty, expr.args[1:], expr.ty, setup, checked=checked
        )

    def _array_place(
        self,
        base: str,
        base_ty: PyrsType,
        axes: tuple[Expr, ...],
        ty: PyrsType,
        setup: list[str],
        *,
        checked: bool,
        changing: bool = False,
    ) -> str:
        assert isinstance(base_ty, ArrayType) and isinstance(ty, ArrayType)
        if not axes:
            return base
        given = []
        for axis in axes:
            tmp = self._next_tmp("at")
            if isinstance(axis, CallExpr) and axis.func_name == "np:range":
                bounds = ", ".join(
                    "None"
                    if isinstance(b, ConstExpr) and b.value is None
                    else f"Some({self._emit_expr(b, checked=checked)})"
                    for b in axis.args
                )
                setup.append(f"let {tmp} = arrays::At::Range({bounds});")
            else:
                index = self._emit_expr(axis, checked=checked)
                setup.append(f"let {tmp} = arrays::At::Index({index});")
            given.append(tmp)
        kind = "line" if base_ty.ndim == 1 else "row" if ty.ndim == 1 else "block"
        suffix = "_mut" if changing else ""
        tmp = self._next_tmp("part")
        found = self._prop(f"arrays::{kind}{suffix}({base}, {', '.join(given)})")
        setup.append(f"let {tmp} = {found};")
        return tmp

    def _array_or_number(self, expr: Expr, setup: list[str], *, checked: bool) -> str:
        if is_array(expr.ty):
            return self._array_in(expr, setup, checked=checked)
        tmp = self._next_tmp("number")
        setup.append(f"let {tmp} = {self._emit_expr(expr, checked=checked)};")
        return tmp

    def _emit_array_op(self, expr: CallExpr, *, checked: bool) -> str:
        self._use_helper("arrays")
        setup: list[str] = []
        kind, _, name = expr.func_name.removeprefix("np:").partition(":")
        if kind in ("call", "solid", "join"):
            code = self._array_call(expr, name, setup, solid=kind == "solid", checked=checked)
        else:
            args = (
                [self._array_or_number(a, setup, checked=checked) for a in expr.args]
                if (kind not in _VIEW_KINDS)
                else []
            )
            code = getattr(self, f"_array_{_EMITTERS.get(kind, kind)}")(
                expr, name, args, setup, checked=checked
            )
        return f"{{ {' '.join(setup)} {code} }}" if setup else code

    def _array_view(
        self, expr: CallExpr, name: str, args: list[str], setup: list[str], *, checked: bool
    ) -> str:
        view = self._array_in(expr, setup, checked=checked)
        return self._prop(f"arrays::map({view}, |__x| __x)")

    def _array_combined(
        self, expr: CallExpr, name: str, args: list[str], setup: list[str], *, checked: bool
    ) -> str:
        left, right = expr.args
        compares = expr.func_name.startswith("np:cmp:")
        dtype = _common(left.ty, right.ty) if compares else _dtype(expr.ty)
        a, b = args
        if name == "POW":
            self._check_exponents(right, b, setup)

        def body(x: str, y: str) -> str:
            x, y = _cast(x, _dtype(left.ty), dtype), _cast(y, _dtype(right.ty), dtype)
            return f"{x} {CmpOpKind[name].value} {y}" if compares else _binary(name, dtype, x, y)

        if not is_array(left.ty):
            return self._prop(f"arrays::map({b}, |__y| {body(a, '__y')})")
        if not is_array(right.ty):
            return self._prop(f"arrays::map({a}, |__x| {body('__x', b)})")
        return self._prop(
            f"arrays::zip::<_, _, _, _, _, ndarray::Ix{expr.ty.ndim}>"
            f"({a}, {b}, |__x, __y| {body('__x', '__y')})"
        )

    def _check_exponents(self, exponent: Expr, code: str, setup: list[str]) -> None:
        if _dtype(exponent.ty) == "bool":
            return
        if not is_array(exponent.ty):
            code = f"ndarray::arr0({code}).view()"
        elif _dtype(exponent.ty) == "i32":
            code = f"{code}.mapv(|__x| __x as i64).view()"
        setup.append(f"{self._prop(f'arrays::check_exponents({code})')};")

    def _array_one(
        self, expr: CallExpr, name: str, args: list[str], setup: list[str], *, checked: bool
    ) -> str:
        if name == "solid":
            return self._prop(f"arrays::copy({args[0]})")
        body = _unary(name, "__x", _dtype(expr.args[0].ty), _dtype(expr.ty))
        param = "__x" if "__x" in body else "_"
        ty = _dtype(expr.args[0].ty)
        return self._prop(f"arrays::map({args[0]}, |{param}: {ty}| {body})")

    def _array_reduced(
        self, expr: CallExpr, name: str, args: list[str], setup: list[str], *, checked: bool
    ) -> str:
        a, dtype = args[0], _dtype(expr.args[0].ty)
        real = dtype.startswith("f")
        as_real = f"|__x| {_cast('*__x', dtype, 'f64')}"
        if name in ("any", "all"):
            return f"{a}.iter().{name}(|__x| {_cast('*__x', dtype, 'bool')})"
        if name in ("argmin", "argmax"):
            better = "<" if name == "argmin" else ">"
            return self._prop(f'arrays::arg_extreme({a}, "{name}", |__x, __y| __x {better} __y)')
        if name in ("min", "max"):
            pick, long = ("smaller", "minimum") if name == "min" else ("larger", "maximum")
            found = self._prop(f'arrays::extreme({a}, "{long}", arrays::{pick})')
            return _cast(found, dtype, _KINDS[expr.ty])
        if name == "sum" and not real:
            return f"arrays::sum_int({a}, |__x| {_cast('*__x', dtype, 'i64')})"
        if name == "prod":
            each = _cast("*__x", dtype, "i64")
            return f"arrays::product({a}, 1i64, |__p, __x| __p.wrapping_mul({each}))"
        total = (
            self._prop(f"arrays::sum({a}, |__x| *__x)")
            if real
            else f"arrays::sum_converted({a}, {as_real})"
        )
        if name == "sum":
            return total
        mean = f"{total} / {a}.len() as f64"
        if name == "mean":
            return mean
        found = f"arrays::variance({a}, {mean}, {as_real})"
        return f"{found}.sqrt()" if name == "std" else found

    def _array_one_by_one(
        self, expr: CallExpr, name: str, args: list[str], setup: list[str], *, checked: bool
    ) -> str:
        if expr.ty == Type.FLOAT:
            return f"{args[0]}.iter().fold(0.0, |__s, __x| __s + *__x)"
        each = _cast("*__x", _dtype(expr.args[0].ty), "i64")
        return f"arrays::sum_int({args[0]}, |__x| {each})"

    def _array_select(
        self, expr: CallExpr, name: str, args: list[str], setup: list[str], *, checked: bool
    ) -> str:
        return self._prop(f"arrays::select({args[0]}, {args[1]})")

    def _array_take(
        self, expr: CallExpr, name: str, args: list[str], setup: list[str], *, checked: bool
    ) -> str:
        return self._prop(f"arrays::take({args[0]}, {args[1]})")

    def _array_where(
        self, expr: CallExpr, name: str, args: list[str], setup: list[str], *, checked: bool
    ) -> str:
        assert isinstance(expr.ty, ArrayType)
        dim = f"ndarray::Ix{expr.ty.ndim}"
        mask, picks = args[0], []
        sides = [(a, code) for a, code in zip(expr.args[1:], args[1:], strict=True)]
        pair = self._next_tmp("pair")
        for (side, code), at in zip(sides, ("__a", "__b"), strict=True):
            picks.append(_cast(at if is_array(side.ty) else code, _dtype(side.ty), expr.ty.dtype))
        arrays = [code for side, code in sides if is_array(side.ty)]
        choice = f"if __m {{ {picks[0]} }} else {{ {picks[1]} }}"
        if not arrays:
            return self._prop(f"arrays::map({mask}, |__m| {choice})")
        if len(arrays) == 1:
            at = "__a" if is_array(sides[0][0].ty) else "__b"
            return self._prop(
                f"arrays::zip::<_, _, _, _, _, {dim}>({mask}, {arrays[0]}, |__m, {at}| {choice})"
            )
        both = (
            f"arrays::zip::<_, _, _, _, _, {dim}>({arrays[0]}, {arrays[1]}, |__a, __b| (__a, __b))"
        )
        setup.append(f"let {pair} = {self._prop(both)};")
        return self._prop(
            f"arrays::zip::<_, _, _, _, _, {dim}>"
            f"({mask}, {pair}.view(), |__m, (__a, __b)| {choice})"
        )

    def _array_list(
        self, expr: CallExpr, name: str, args: list[str], setup: list[str], *, checked: bool
    ) -> str:
        source = expr.args[0].ty
        assert isinstance(source, ArrayType)
        element = _cast("*__x", source.dtype, _KINDS[source.elem_py_type])
        each = f".iter().map(|__x| {element}).collect::<Vec<_>>()"
        if source.ndim == 1:
            return f"{args[0]}{each}"
        return f"{args[0]}.outer_iter().map(|__r| __r{each}).collect::<Vec<_>>()"

    def _array_count(
        self, expr: CallExpr, name: str, args: list[str], setup: list[str], *, checked: bool
    ) -> str:
        if len(args) == 1:
            args = ["0", *args]
        return self._prop(f"arrays::count({', '.join(args)}{', 1' if len(args) == 2 else ''})")

    def _array_flat(
        self, expr: CallExpr, name: str, args: list[str], setup: list[str], *, checked: bool
    ) -> str:
        return f"arrays::flat({args[0]})"

    def _array_rows(
        self, expr: CallExpr, name: str, args: list[str], setup: list[str], *, checked: bool
    ) -> str:
        return self._prop(f"arrays::rows({', '.join(args)})")

    def _array_full(
        self, expr: CallExpr, name: str, args: list[str], setup: list[str], *, checked: bool
    ) -> str:
        assert isinstance(expr.ty, ArrayType)
        value = _cast(args[0], _dtype(expr.args[0].ty), expr.ty.dtype)
        sizes = ", ".join(self._prop(f"arrays::size({n})") for n in args[1:])
        shape = f"({sizes},)" if len(args) == 2 else f"({sizes})"
        return f"ndarray::Array{expr.ty.ndim}::from_elem({shape}, {value})"

    def _array_table(
        self, expr: CallExpr, name: str, args: list[str], setup: list[str], *, checked: bool
    ) -> str:
        assert isinstance(expr.ty, ArrayType)
        found = self._prop(f"arrays::table(&{args[0]})")
        source = {"int": "i64", "float": "f64", "bool": "bool"}[name]
        if source == expr.ty.dtype:
            return found
        return f"{found}.mapv(|__x| {_cast('__x', source, expr.ty.dtype)})"

    def _array_call(
        self, expr: CallExpr, name: str, setup: list[str], *, solid: bool, checked: bool
    ) -> str:
        """Let NumPy itself compute it."""

        def passed(arg: Expr) -> str:
            code = self._array_or_number(arg, setup, checked=checked)
            if not is_array(arg.ty):
                return f"pyo3::IntoPyObjectExt::into_bound_py_any({code}, __py)?"
            if solid:
                tmp = self._next_tmp("whole")
                setup.append(f"let {tmp} = {self._prop(f'arrays::solid({code})')};")
                code = tmp
            return f"numpy::ToPyArray::to_pyarray(&{code}, __py).into_any()"

        module, _, function = f"numpy.{name}".rpartition(".")
        args = ", ".join(passed(a) for a in expr.args)
        if expr.func_name.startswith("np:join:"):
            args = f"pyo3::types::PyTuple::new(__py, [{args}])?.into_any()"
        self._use_helper("python_error")
        if isinstance(expr.ty, ArrayType):
            ty = f"numpy::PyReadonlyArray{expr.ty.ndim}<'_, {expr.ty.dtype}>"
            read = (
                f"pyo3::types::PyAnyMethods::extract::<{ty}>(__v)"
                ".map(|__a| __a.as_array().to_owned()).map_err(Into::into)"
            )
        else:
            read = f"pyo3::types::PyAnyMethods::extract::<{_KINDS[expr.ty]}>(__v)"  # type: ignore[index]
        return self._prop(
            f'{self._use_helper("np_call")}("{module}", "{function}", '
            f"|__py| pyo3::types::PyTuple::new(__py, [{args}]), |__v| {read})"
        )

    def _emit_array_store(self, expr: MethodCallExpr, *, checked: bool) -> str:
        """`a[1:] = x`, `a += x`, `a[mask] = x`."""
        self._use_helper("arrays")
        action, value, *place = expr.args
        array = expr.receiver
        assert isinstance(action, ConstExpr)
        assert isinstance(array.ty, ArrayType)
        dtype = array.ty.dtype
        setup: list[str] = []

        def separate(source: Expr) -> str:
            """A view that does not read the array while it changes."""
            shares = self._is_place(source) or is_view(source)
            if shares and any(isinstance(n, VarExpr) and n.name == root for n in walk(source)):
                tmp = self._next_tmp("array")
                view = self._array_in(source, setup, checked=checked)
                setup.append(f"let {tmp} = {self._prop(f'arrays::map({view}, |__x| __x)')};")
                return f"{tmp}.view()"
            return self._array_or_number(source, setup, checked=checked)

        root = place_root(array)
        given = separate(value)
        if isinstance(array, VarExpr):
            whole = f"{_rust_ident(array.name)}.view_mut()"
        else:
            whole = f"({self._emit_place_mut(array, checked=checked)}).view_mut()"
        if action.value == "ELEMENT":
            at = [self._array_or_number(i, setup, checked=checked) for i in place]
            element = _cast(given, _dtype(value.ty), dtype)
            helper = self._use_helper(f"py_arr{array.ty.ndim}_set")
            code = self._prop(f"{helper}({', '.join([whole, *at, element])})")
            return f"{{ {' '.join(setup)} {code}; }}"
        kind, _, op = str(action.value).partition(":")
        many = is_array(value.ty)
        new = _cast("__y" if many else given, _dtype(value.ty), dtype)
        if kind == "bin":
            if op == "POW":
                self._check_exponents(value, given, setup)
            new = _binary(op, dtype, "*__x" if not many else "__x", new)
            new = new.replace("*__x.", "(*__x).")
        elif kind == "un":
            new = _unary(op, "(*__x)", dtype, dtype)
        old = "__x" if "__x" in new else "_"
        if place and is_array(place[0].ty):
            mask = separate(place[0])
            code = self._prop(f"arrays::fill_where({whole}, {mask}, |{old}| {new})")
        else:
            ndim = array.ty.ndim - sum(
                not isinstance(a, CallExpr) or a.func_name != "np:range" for a in place
            )
            target = self._array_place(
                whole,
                array.ty,
                tuple(place),
                ArrayType(dtype, ndim),
                setup,
                checked=checked,
                changing=True,
            )
            if not many or kind == "un":
                code = f"arrays::fill({target}, |{old}| {new})"
            elif kind == "bin":
                code = self._prop(f"arrays::update({target}, {given}, |__x, __y| {new})")
            else:
                code = self._prop(f"arrays::assign({target}, {given}, |__y| {new})")
        return f"{{ {' '.join(setup)} {code}; }}"


_VIEW_KINDS = ("view", "T")
_EMITTERS = {"T": "view", "bin": "combined", "cmp": "combined", "un": "one", "red": "reduced"}
