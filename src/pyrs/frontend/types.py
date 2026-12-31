"""Type parsing, normalization, constants, and frontend metadata."""

from __future__ import annotations

import ast
from dataclasses import dataclass, field

from pyrs.errors import PyrsCompileError
from pyrs.frontend.generic_classes import GenericClass
from pyrs.frontend.parser import ParsedSource, source_of
from pyrs.ir import (
    ArrayType,
    BinOpKind,
    ByteArrayType,
    BytesType,
    CallableType,
    ClassType,
    CmpOpKind,
    DequeType,
    DictType,
    Expr,
    FieldIR,
    FrozenSetType,
    ListType,
    OptionalType,
    PyrsType,
    SetType,
    TupleType,
    Type,
    UnaryOpKind,
    UnionType,
    VarTupleType,
)

FORBIDDEN_CALLS = frozenset(
    {
        "eval",
        "exec",
        "compile",
        "open",
        "__import__",
        "globals",
        "locals",
        "getattr",
        "setattr",
        "delattr",
        "input",
    }
)

FORBIDDEN_IDENTS = frozenset({"self", "Self", "super", "crate"})

TYPE_MAP: dict[str, Type] = {
    "int": Type.INT,
    "float": Type.FLOAT,
    "bool": Type.BOOL,
    "str": Type.STR,
    "Any": Type.ANY,
    "bytes": BytesType(Type.INT),
    "bytearray": ByteArrayType(Type.INT),
    "None": Type.VOID,
}

BUILTIN_EXCEPTIONS: frozenset[str] = frozenset(
    {
        "Exception",
        "ValueError",
        "ZeroDivisionError",
        "OverflowError",
        "IndexError",
        "KeyError",
        "TypeError",
        "RuntimeError",
        "AssertionError",
        "NotImplementedError",
        "LookupError",
        "ArithmeticError",
        "RecursionError",
        "AttributeError",
        "StopIteration",
        "MemoryError",
    }
)

# Only Python itself raises these, from something that compiled code called.
CAUGHT_EXCEPTIONS = BUILTIN_EXCEPTIONS | {"UnicodeError", "UnicodeDecodeError"}
RAISABLE_BUILTIN_EXCEPTIONS: frozenset[str] = frozenset(
    {
        "ValueError",
        "ZeroDivisionError",
        "OverflowError",
        "IndexError",
        "KeyError",
        "TypeError",
        "RuntimeError",
        "AssertionError",
        "NotImplementedError",
        "RecursionError",
        "Exception",
        "LookupError",
        "ArithmeticError",
        "AttributeError",
        "StopIteration",
        "MemoryError",
    }
)

MATH_CONSTANTS = frozenset({"pi", "e", "tau", "inf", "nan"})

# name -> (accepted argument counts, result type)
MATH_FUNCTIONS: dict[str, tuple[tuple[int, ...], PyrsType]] = {
    **{
        name: ((1,), Type.FLOAT)
        for name in (
            "sqrt",
            "sin",
            "cos",
            "tan",
            "asin",
            "acos",
            "atan",
            "sinh",
            "cosh",
            "tanh",
            "exp",
            "exp2",
            "expm1",
            "log1p",
            "log2",
            "log10",
            "fabs",
            "degrees",
            "radians",
        )
    },
    "log": ((1, 2), Type.FLOAT),
    **{name: ((2,), Type.FLOAT) for name in ("pow", "atan2", "hypot", "copysign", "fmod")},
    **{name: ((1,), Type.INT) for name in ("floor", "ceil", "trunc")},
    **{name: ((1,), Type.BOOL) for name in ("isnan", "isinf", "isfinite")},
    **{name: ((2,), Type.INT) for name in ("gcd", "lcm", "comb")},
    **{name: ((1,), Type.INT) for name in ("isqrt", "factorial")},
}

INT_ONLY_MATH = frozenset({"gcd", "lcm", "comb", "isqrt", "factorial"})

BINOP_MAP: dict[type[ast.operator], BinOpKind] = {
    ast.Add: BinOpKind.ADD,
    ast.Sub: BinOpKind.SUB,
    ast.Mult: BinOpKind.MULT,
    ast.Div: BinOpKind.DIV,
    ast.FloorDiv: BinOpKind.FLOOR_DIV,
    ast.Mod: BinOpKind.MOD,
    ast.Pow: BinOpKind.POW,
    ast.BitAnd: BinOpKind.BIT_AND,
    ast.BitOr: BinOpKind.BIT_OR,
    ast.BitXor: BinOpKind.BIT_XOR,
    ast.LShift: BinOpKind.LSHIFT,
    ast.RShift: BinOpKind.RSHIFT,
}

UNARYOP_MAP: dict[type[ast.unaryop], UnaryOpKind] = {
    ast.USub: UnaryOpKind.NEG,
    ast.UAdd: UnaryOpKind.POS,
    ast.Not: UnaryOpKind.NOT,
    ast.Invert: UnaryOpKind.INVERT,
}

CMPOP_MAP: dict[type[ast.cmpop], CmpOpKind] = {
    ast.Eq: CmpOpKind.EQ,
    ast.NotEq: CmpOpKind.NOT_EQ,
    ast.Lt: CmpOpKind.LT,
    ast.LtE: CmpOpKind.LT_E,
    ast.Gt: CmpOpKind.GT,
    ast.GtE: CmpOpKind.GT_E,
    ast.In: CmpOpKind.IN,
    ast.NotIn: CmpOpKind.NOT_IN,
    ast.Is: CmpOpKind.IS,
    ast.IsNot: CmpOpKind.IS_NOT,
}


@dataclass(frozen=True)
class FuncSig:
    name: str
    params: tuple[tuple[str, PyrsType], ...]
    return_ty: PyrsType
    defaults: dict[str, Expr] = field(default_factory=dict)
    kinds: dict[str, str] = field(default_factory=dict)  # only "posonly" and "kwonly" entries
    iterables: frozenset[str] = frozenset()  # list parameters annotated Iterable[...] or similar


@dataclass(frozen=True)
class MethodSig:
    name: str
    params: tuple[tuple[str, PyrsType], ...]
    return_ty: PyrsType
    kind: str  # "instance" | "staticmethod" | "property"
    self_mut: bool = False
    defaults: dict[str, Expr] = field(default_factory=dict)
    returns_self: bool = False
    kinds: dict[str, str] = field(default_factory=dict)  # only "kwonly" and "vararg" entries


@dataclass(frozen=True)
class ClassMeta:
    name: str
    ty: ClassType
    fields: tuple[FieldIR, ...]
    methods: dict[str, MethodSig]
    frozen: bool
    order: bool
    init: str | None = None  # function that builds an instance, if fields alone do not
    identity: bool = False  # instances are equal only to themselves
    shows_fields: bool = True  # repr() lists the fields
    like_tuple: bool = False  # a NamedTuple
    members: int = 0  # how many an enum has
    generators: dict[str, str] = field(default_factory=dict)  # functions behind such methods
    shown: str = ""  # its name in the source, if that is a different one
    families: tuple[str, ...] = ()  # base classes and protocols used as types, see families.py

    def field_by_name(self, name: str) -> FieldIR | None:
        for f in self.fields:
            if f.name == name:
                return f
        return None


@dataclass(frozen=True)
class MathImports:
    module_aliases: frozenset[str] = frozenset({"math"})
    direct_symbols: dict[str, str] | None = None

    def resolve_direct(self, name: str) -> str | None:
        if self.direct_symbols is None:
            return None
        return self.direct_symbols.get(name)


# Read-only views from `collections.abc` and `typing`, compiled as the concrete container.
LIST_LIKE = frozenset({"Sequence", "MutableSequence", "Iterable", "Collection"})
DICT_LIKE = frozenset({"Mapping", "MutableMapping"})


def _generic_name(node: ast.expr) -> str | None:
    """`List` for `List[int]`, `typing.List[int]` and `collections.abc.Sequence[int]` alike."""
    if isinstance(node, ast.Subscript):
        node = node.value
    if isinstance(node, ast.Attribute):
        owner = ast.unparse(node.value)
        return node.attr if owner in ("typing", "t", "collections.abc", "abc") else None
    return node.id if isinstance(node, ast.Name) else None


def _source_line_for(parsed: ParsedSource, lineno: int | None) -> str | None:
    if lineno is None or lineno < 1:
        return None
    lines = parsed.source.splitlines()
    if lineno <= len(lines):
        return lines[lineno - 1]
    return None


def _make_compile_error(
    parsed: ParsedSource,
    node: ast.AST | None,
    message: str,
    *,
    hint: str | None = None,
) -> PyrsCompileError:
    parsed = source_of(node, parsed) if node is not None else parsed
    lineno = getattr(node, "lineno", None) if node is not None else None
    col = getattr(node, "col_offset", None) if node is not None else None
    end_col = getattr(node, "end_col_offset", None) if node is not None else None
    end_lineno = getattr(node, "end_lineno", None) if node is not None else None
    if end_lineno is not None and lineno is not None and end_lineno != lineno:
        end_col = None
    actual_line = (lineno + parsed.line_offset) if lineno is not None else None
    return PyrsCompileError(
        message,
        filename=parsed.filename,
        lineno=actual_line,
        col_offset=col,
        end_col_offset=end_col,
        source_line=_source_line_for(parsed, lineno),
        hint=hint,
    )


def _build_union_type(members: list[PyrsType]) -> PyrsType:
    """Normalize a list of union member types into OptionalType / UnionType."""
    flat: list[PyrsType] = []
    has_none = False
    for m in members:
        if m == Type.VOID:
            has_none = True
        elif isinstance(m, OptionalType):
            has_none = True
            if isinstance(m.inner, UnionType):
                flat.extend(m.inner.variants)
            else:
                flat.append(m.inner)
        elif isinstance(m, UnionType):
            flat.extend(m.variants)
        else:
            flat.append(m)
    # Deduplicate while preserving order, placing BOOL before INT (Python bool is subclass of int).
    dedup: list[PyrsType] = []
    for t in flat:
        if t not in dedup:
            dedup.append(t)
    if Type.BOOL in dedup and Type.INT in dedup:
        if dedup.index(Type.BOOL) > dedup.index(Type.INT):
            dedup.remove(Type.BOOL)
            dedup.insert(dedup.index(Type.INT), Type.BOOL)
    if len(dedup) == 1:
        base: PyrsType = dedup[0]
    else:
        base = UnionType(tuple(dedup))
    return OptionalType(base) if has_none else base


def _flatten_bitor(node: ast.expr) -> list[ast.expr]:
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.BitOr):
        return _flatten_bitor(node.left) + _flatten_bitor(node.right)
    return [node]


DTYPE_MAP: dict[str, str] = {
    "float": "f64",
    "float64": "f64",
    "float32": "f32",
    "int": "i64",
    "int64": "i64",
    "int32": "i32",
    "bool": "bool",
    "bool_": "bool",
}


def _parse_numpy_dtype(node: ast.expr, parsed: ParsedSource) -> str:
    if isinstance(node, ast.Name) and node.id in DTYPE_MAP:
        return DTYPE_MAP[node.id]
    if isinstance(node, ast.Attribute) and node.attr in DTYPE_MAP:
        return DTYPE_MAP[node.attr]
    raise _make_compile_error(
        parsed,
        node,
        f"Unsupported NumPy dtype '{ast.unparse(node)}'",
        hint="Supported dtypes: float64 (float), float32, int64 (int), int32, bool",
    )


def _parse_callable(
    node: ast.Subscript, parsed: ParsedSource, known_classes: dict[str, ClassType] | None
) -> CallableType:
    """`Callable[[A, B], R]`, which only parameters of module-level functions may have."""
    if "Callable" not in (known_classes or {}):
        raise _make_compile_error(
            parsed,
            node,
            "Functions can only be passed as arguments to module-level functions",
            hint="Compiled code cannot store or return functions, or get them from Python",
        )
    parts = node.slice
    if not (
        isinstance(parts, ast.Tuple)
        and len(parts.elts) == 2
        and isinstance(parts.elts[0], (ast.List, ast.Tuple))
    ):
        raise _make_compile_error(parsed, node, "Write the full type: Callable[[int, str], bool]")

    def read(part: ast.expr, allow_none: bool = False) -> PyrsType:
        return _parse_type_annotation(
            part,
            parsed=parsed,
            fallback_node=node,
            allow_none=allow_none,
            known_classes=known_classes,
        )

    params = tuple(read(p) for p in parts.elts[0].elts)
    return CallableType(params, read(parts.elts[1], allow_none=True))


def _parse_type_annotation(
    node: ast.expr | None,
    *,
    parsed: ParsedSource,
    fallback_node: ast.AST,
    allow_none: bool = False,
    known_classes: dict[str, ClassType] | None = None,
) -> PyrsType:
    if node is None:
        raise _make_compile_error(
            parsed,
            fallback_node,
            "Missing required type annotation",
            hint=(
                "Annotate all parameters and return types "
                "(int, float, bool, str, list[T], tuple[...], dict[K, V], None)"
            ),
        )

    if isinstance(node, ast.Constant):
        if node.value is None:
            if allow_none:
                return Type.VOID
            raise _make_compile_error(
                parsed, node, "Variables and parameters cannot have type None"
            )
        if isinstance(node.value, str):
            try:
                expr_ast = ast.parse(node.value, mode="eval").body
            except SyntaxError as exc:
                raise _make_compile_error(
                    parsed, node, f"Invalid stringified type annotation: {node.value!r}"
                ) from exc
            return _parse_type_annotation(
                expr_ast,
                parsed=parsed,
                fallback_node=node,
                allow_none=allow_none,
                known_classes=known_classes,
            )

    if isinstance(node, ast.Name):
        if node.id in TYPE_MAP:
            ty = TYPE_MAP[node.id]
            if ty == Type.VOID and not allow_none:
                raise _make_compile_error(
                    parsed, node, "Variables and parameters cannot have type None"
                )
            return ty
        if known_classes and node.id in known_classes:
            known = known_classes[node.id]
            if isinstance(known, GenericClass):
                raise _make_compile_error(
                    parsed,
                    node,
                    f"'{node.id}' needs its type arguments here",
                    hint=f"Write {node.id}[{', '.join(known.params)}] with the actual types",
                )
            return known

    # PEP 604 `A | B | None`
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.BitOr):
        raw_parts = _flatten_bitor(node)
        parsed_parts = [
            _parse_type_annotation(
                p,
                parsed=parsed,
                fallback_node=p,
                allow_none=True,
                known_classes=known_classes,
            )
            for p in raw_parts
        ]
        if all(p == Type.VOID for p in parsed_parts):
            raise _make_compile_error(parsed, node, "Union cannot contain only None")
        return _build_union_type(parsed_parts)

    # Array annotations: NDArray[np.float64], Array1[float], Array2[np.float32], pyrs.Array1[float]
    if isinstance(node, ast.Subscript):
        arr_name: str | None = None
        if isinstance(node.value, ast.Name) and node.value.id in ("NDArray", "Array1", "Array2"):
            arr_name = node.value.id
        elif (
            isinstance(node.value, ast.Attribute)
            and isinstance(node.value.value, ast.Name)
            and node.value.value.id == "pyrs"
            and node.value.attr in ("Array1", "Array2")
        ):
            arr_name = node.value.attr
        if arr_name is not None:
            ndim = 2 if arr_name == "Array2" else 1
            dtype = _parse_numpy_dtype(node.slice, parsed)
            return ArrayType(dtype=dtype, ndim=ndim)

    if isinstance(node, ast.Subscript) and _generic_name(node) is not None:
        container = _generic_name(node)
        generic = (known_classes or {}).get(container or "")
        if isinstance(generic, GenericClass):
            given = node.slice.elts if isinstance(node.slice, ast.Tuple) else [node.slice]
            if len(given) != len(generic.params):
                wanted = len(generic.params)
                raise _make_compile_error(
                    parsed, node, f"'{container}' has {wanted} type parameter(s), got {len(given)}"
                )
            return generic.of(
                tuple(
                    _parse_type_annotation(
                        g, parsed=parsed, fallback_node=g, known_classes=known_classes
                    )
                    for g in given
                )
            )
        if container in ("Annotated", "Final"):
            first = node.slice.elts[0] if isinstance(node.slice, ast.Tuple) else node.slice
            return _parse_type_annotation(
                first,
                parsed=parsed,
                fallback_node=node,
                allow_none=allow_none,
                known_classes=known_classes,
            )
        if container == "Literal":
            values = node.slice.elts if isinstance(node.slice, ast.Tuple) else [node.slice]
            kinds = {type(v.value) for v in values if isinstance(v, ast.Constant)}
            if len(kinds) == 1 and all(isinstance(v, ast.Constant) for v in values):
                literal = {int: Type.INT, str: Type.STR, bool: Type.BOOL}.get(kinds.pop())
                if literal is not None:
                    return literal
        if container == "Callable":
            return _parse_callable(node, parsed, known_classes)
        if container == "Union":
            if not isinstance(node.slice, ast.Tuple) or len(node.slice.elts) < 2:
                raise _make_compile_error(parsed, node, "Union[...] requires at least 2 types")
            parsed_parts = [
                _parse_type_annotation(
                    e,
                    parsed=parsed,
                    fallback_node=e,
                    allow_none=True,
                    known_classes=known_classes,
                )
                for e in node.slice.elts
            ]
            return _build_union_type(parsed_parts)
        if container == "Optional":
            inner = _parse_type_annotation(
                node.slice,
                parsed=parsed,
                fallback_node=node.slice,
                allow_none=True,
                known_classes=known_classes,
            )
            return _build_union_type([inner, Type.VOID])
        if container in ("list", "List", "deque", "Deque") or container in LIST_LIKE:
            elem_ty = _parse_type_annotation(
                node.slice,
                parsed=parsed,
                fallback_node=node,
                allow_none=False,
                known_classes=known_classes,
            )
            return DequeType(elem_ty) if container in ("deque", "Deque") else ListType(elem_ty)
        if container in ("set", "Set", "frozenset", "FrozenSet"):
            elem_ty = _parse_type_annotation(
                node.slice,
                parsed=parsed,
                fallback_node=node,
                allow_none=False,
                known_classes=known_classes,
            )
            if not elem_ty.is_hashable:
                raise _make_compile_error(
                    parsed,
                    node.slice,
                    f"Set element type '{elem_ty}' is not hashable",
                    hint="Use int, bool, str, or tuples of hashable types as set elements",
                )
            return (FrozenSetType if container.lower() == "frozenset" else SetType)(elem_ty)
        if container in ("tuple", "Tuple"):
            if isinstance(node.slice, ast.Tuple):
                if not node.slice.elts:
                    raise _make_compile_error(
                        parsed, node, "Empty tuple type 'tuple[()]' is not supported"
                    )
                last = node.slice.elts[-1]
                if len(node.slice.elts) == 2 and isinstance(last, ast.Constant):
                    if last.value is Ellipsis:
                        first = node.slice.elts[0]
                        return VarTupleType(
                            _parse_type_annotation(
                                first,
                                parsed=parsed,
                                fallback_node=first,
                                allow_none=False,
                                known_classes=known_classes,
                            )
                        )
                elems = tuple(
                    _parse_type_annotation(
                        e,
                        parsed=parsed,
                        fallback_node=e,
                        allow_none=False,
                        known_classes=known_classes,
                    )
                    for e in node.slice.elts
                )
                return TupleType(elems)
            single = _parse_type_annotation(
                node.slice,
                parsed=parsed,
                fallback_node=node,
                allow_none=False,
                known_classes=known_classes,
            )
            return TupleType((single,))
        if container in ("dict", "Dict") or container in DICT_LIKE:
            if not isinstance(node.slice, ast.Tuple) or len(node.slice.elts) != 2:
                raise _make_compile_error(
                    parsed,
                    node,
                    "dict type annotation requires exactly 2 type arguments: dict[K, V]",
                )
            key_ty = _parse_type_annotation(
                node.slice.elts[0],
                parsed=parsed,
                fallback_node=node.slice.elts[0],
                allow_none=False,
                known_classes=known_classes,
            )
            if not key_ty.is_hashable:
                raise _make_compile_error(
                    parsed,
                    node.slice.elts[0],
                    f"Dictionary key type '{key_ty}' is not hashable",
                    hint="Use int, bool, str, or tuples of hashable types as dict keys",
                )
            val_ty = _parse_type_annotation(
                node.slice.elts[1],
                parsed=parsed,
                fallback_node=node.slice.elts[1],
                allow_none=False,
                known_classes=known_classes,
            )
            return DictType(key_ty, val_ty)

    raise _make_compile_error(
        parsed,
        node,
        f"Unsupported type annotation: {ast.unparse(node)}",
        hint="Supported types: int, float, bool, str, bytes, list[T], tuple[...], dict[K, V], "
        "set[T], T | None, NumPy arrays, and your own classes" + (", None" if allow_none else ""),
    )


def _is_docstring_stmt(stmt: ast.stmt) -> bool:
    return (
        isinstance(stmt, ast.Expr)
        and isinstance(stmt.value, ast.Constant)
        and isinstance(stmt.value.value, str)
    )


def _is_main_guard(stmt: ast.stmt) -> bool:
    """`if __name__ == "__main__":` never runs in an imported extension module."""
    return (
        isinstance(stmt, ast.If)
        and not stmt.orelse
        and isinstance(stmt.test, ast.Compare)
        and isinstance(stmt.test.left, ast.Name)
        and stmt.test.left.id == "__name__"
        and len(stmt.test.ops) == 1
        and isinstance(stmt.test.ops[0], ast.Eq)
        and isinstance(stmt.test.comparators[0], ast.Constant)
        and stmt.test.comparators[0].value == "__main__"
    )


def _is_ignored_top_level(stmt: ast.stmt) -> bool:
    """Allow harmless import/docstring statements when compiling a full .py file."""
    if _is_docstring_stmt(stmt) or _is_main_guard(stmt):
        return True
    if isinstance(stmt, ast.Assign) and all(
        isinstance(t, ast.Name) and t.id.startswith("__") and t.id.endswith("__")
        for t in stmt.targets
    ):
        return True  # metadata such as __all__ and __version__
    if isinstance(stmt, ast.ImportFrom):
        return stmt.module in (
            "__future__",
            "pyrs",
            "pyrs.types",
            "typing",
            "typing_extensions",
            "abc",
            "enum",
            "collections.abc",
            "dataclasses",
            "numpy",
            "numpy.typing",
        )
    if isinstance(stmt, ast.Import):
        ignored = ("pyrs", "typing", "dataclasses", "numpy", "collections.abc")
        return all(alias.name in ignored for alias in stmt.names)
    return False
