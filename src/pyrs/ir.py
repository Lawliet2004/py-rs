"""Typed Intermediate Representation (HIR) for py-rs."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import dataclass, field, fields, is_dataclass
from enum import StrEnum

# Type names that generated Rust code relies on; user classes may not shadow them.
RUST_TYPE_NAMES = frozenset(
    {
        "Vec", "String", "Option", "Some", "None", "Ok", "Err", "Box", "Result", "CoreError",
        "Clone", "Copy", "Debug", "Default", "Drop", "Eq", "Ord", "PartialEq", "PartialOrd",
        "Fn", "FnMut", "FnOnce", "From", "Into", "Iterator", "IntoIterator", "Extend", "Send",
        "Sync", "Sized", "ToString", "ToOwned", "AsRef", "AsMut", "TryFrom", "TryInto",
        "FormatSpec", "Python", "Bound", "Py", "PyRepr", "PyRange", "PyParts", "PyFloatSum",
        "SetTable", "Slot", "PyHasher", "SetIter", "SetIntoIter", "PyVal",
    }
)  # fmt: skip

_PYO3_SUFFIXES = frozenset(
    {
        "Any", "Err", "Result", "Module", "Ref", "RefMut", "Repr", "Range", "FloatSum", "List",
        "Dict", "Set", "Tuple", "String", "Bool", "Int", "Float", "Bytes", "Object", "Type",
        "Exception",
    }
)  # fmt: skip


def py_class_ident(name: str) -> str:
    """Rust name of the `#[pyclass]` wrapper for a user class."""
    clash = name in _PYO3_SUFFIXES or name.endswith("Error") or name.startswith("ReadonlyArray")
    return f"Py{name}_" if clash else f"Py{name}"


class ParamMode(StrEnum):
    OWNED = "owned"
    BORROW = "borrow"
    BORROW_MUT = "borrow_mut"


class Type(StrEnum):
    INT = "int"
    FLOAT = "float"
    BOOL = "bool"
    STR = "str"
    ANY = "Any"
    RE_MATCH = "re.Match"
    VOID = "None"
    UNKNOWN = "?"  # element type of an empty literal until inference pins it down

    def rust_type(self) -> str:
        return {
            Type.INT: "i64",
            Type.FLOAT: "f64",
            Type.BOOL: "bool",
            Type.STR: "String",
            Type.ANY: "PyVal",
            Type.RE_MATCH: "regex_rt::Match",
            Type.VOID: "()",
            Type.UNKNOWN: "_",
        }[self]

    @property
    def is_numeric(self) -> bool:
        return self in (Type.INT, Type.FLOAT)

    @property
    def is_copy(self) -> bool:
        return self in (Type.INT, Type.FLOAT, Type.BOOL, Type.VOID)

    @property
    def is_hashable(self) -> bool:
        return self in (Type.INT, Type.BOOL, Type.STR, Type.UNKNOWN)

    @property
    def is_move_type(self) -> bool:
        return False


@dataclass(frozen=True)
class ListType:
    """Typed homogeneous Python list lowered to Rust `Vec<T>`."""

    elem: PyrsType

    def rust_type(self) -> str:
        return f"Vec<{self.elem.rust_type()}>"

    @property
    def is_numeric(self) -> bool:
        return False

    @property
    def is_copy(self) -> bool:
        return False

    @property
    def is_hashable(self) -> bool:
        return False

    @property
    def is_move_type(self) -> bool:
        return True

    def __str__(self) -> str:
        return f"list[{self.elem}]"


@dataclass(frozen=True)
class DequeType(ListType):
    """`collections.deque[T]`. Everything a list can do goes through `list(q)` instead."""

    def rust_type(self) -> str:
        return f"std::collections::VecDeque<{self.elem.rust_type()}>"

    def __str__(self) -> str:
        return f"deque[{self.elem}]"


@dataclass(frozen=True)
class VarTupleType(ListType):
    """`tuple[T, ...]`: stored like a list, but it cannot change and can be a key."""

    @property
    def is_hashable(self) -> bool:
        return self.elem.is_hashable

    def __str__(self) -> str:
        return f"tuple[{self.elem}, ...]"


@dataclass(frozen=True)
class BytesType(VarTupleType):
    """`bytes`: numbers from 0 to 255 that cannot change."""

    def __str__(self) -> str:
        return "bytes"


@dataclass(frozen=True)
class ByteArrayType(BytesType):
    """`bytearray`: only `frontend/bytes.py` knows which operations may change it."""

    @property
    def is_hashable(self) -> bool:
        return False

    def __str__(self) -> str:
        return "bytearray"


@dataclass(frozen=True)
class CallableType:
    """Type of a parameter that takes a function; only occurs in signatures of templates."""

    params: tuple[PyrsType, ...]
    result: PyrsType
    is_numeric: bool = False
    is_copy: bool = False
    is_hashable: bool = False
    is_move_type: bool = True

    def rust_type(self) -> str:
        raise AssertionError("Function parameters are replaced before code is generated")

    def __str__(self) -> str:
        return f"Callable[[{', '.join(map(str, self.params))}], {self.result}]"


@dataclass(frozen=True)
class TupleType:
    """Fixed-size heterogeneous Python tuple lowered to a Rust tuple."""

    elems: tuple[PyrsType, ...]

    def rust_type(self) -> str:
        if len(self.elems) == 1:
            return f"({self.elems[0].rust_type()},)"
        return "(" + ", ".join(e.rust_type() for e in self.elems) + ")"

    @property
    def is_numeric(self) -> bool:
        return False

    @property
    def is_copy(self) -> bool:
        return all(e.is_copy for e in self.elems)

    @property
    def is_hashable(self) -> bool:
        return all(e.is_hashable for e in self.elems)

    @property
    def is_move_type(self) -> bool:
        return any(e.is_move_type for e in self.elems)

    def __str__(self) -> str:
        return "tuple[" + ", ".join(str(e) for e in self.elems) + "]"


@dataclass(frozen=True)
class DictType:
    """Typed Python dict lowered to an insertion-ordered `PyDictMap<K, V>`."""

    key: PyrsType
    value: PyrsType

    def rust_type(self) -> str:
        return f"PyDictMap<{self.key.rust_type()}, {self.value.rust_type()}>"

    @property
    def is_numeric(self) -> bool:
        return False

    @property
    def is_copy(self) -> bool:
        return False

    @property
    def is_hashable(self) -> bool:
        return False

    @property
    def is_move_type(self) -> bool:
        return True

    def __str__(self) -> str:
        return f"dict[{self.key}, {self.value}]"


@dataclass(frozen=True)
class SetType:
    """Typed Python set lowered to `SetTable<T>` of the runtime, which has the order of CPython."""

    elem: PyrsType

    def rust_type(self) -> str:
        return f"SetTable<{self.elem.rust_type()}>"

    @property
    def is_numeric(self) -> bool:
        return False

    @property
    def is_copy(self) -> bool:
        return False

    @property
    def is_hashable(self) -> bool:
        return False

    @property
    def is_move_type(self) -> bool:
        return True

    def __str__(self) -> str:
        return f"set[{self.elem}]"


@dataclass(frozen=True)
class FrozenSetType(SetType):
    """`frozenset[T]`: a set that cannot change and can be a key."""

    def rust_type(self) -> str:
        return f"FrozenSet<{self.elem.rust_type()}>"

    @property
    def is_hashable(self) -> bool:
        return self.elem.is_hashable

    def __str__(self) -> str:
        return f"frozenset[{self.elem}]"


@dataclass(frozen=True)
class OptionalType:
    """Typed Python Optional[T] / T | None lowered to Rust `Option<T>`."""

    inner: PyrsType

    def rust_type(self) -> str:
        return f"Option<{self.inner.rust_type()}>"

    @property
    def is_numeric(self) -> bool:
        return False

    @property
    def is_copy(self) -> bool:
        return self.inner.is_copy

    @property
    def is_hashable(self) -> bool:
        return self.inner.is_hashable

    @property
    def is_move_type(self) -> bool:
        return self.inner.is_move_type

    def __str__(self) -> str:
        return f"{self.inner} | None"


@dataclass(frozen=True)
class ClassType:
    """User-defined @dataclass lowered to a Rust struct + #[pyclass]."""

    name: str
    frozen: bool = False
    hashable: bool = field(default=False, compare=False)
    ordered: bool = field(default=False, compare=False)  # total order, field by field

    def rust_type(self) -> str:
        return f"{self.name}_" if self.name in RUST_TYPE_NAMES else self.name

    @property
    def is_numeric(self) -> bool:
        return False

    @property
    def is_copy(self) -> bool:
        return False

    @property
    def is_hashable(self) -> bool:
        return self.hashable

    @property
    def is_move_type(self) -> bool:
        return not self.frozen

    def __str__(self) -> str:
        return self.name


def _type_variant_tag(ty: PyrsType) -> str:
    if ty == Type.INT:
        return "Int"
    if ty == Type.FLOAT:
        return "Float"
    if ty == Type.BOOL:
        return "Bool"
    if ty == Type.STR:
        return "Str"
    if isinstance(ty, ClassType):
        return ty.name
    if isinstance(ty, BytesType):
        return "ByteArray" if isinstance(ty, ByteArrayType) else "Bytes"
    if isinstance(ty, ListType):
        kind = "Seq" if isinstance(ty, VarTupleType) else "List"
        return f"{kind}{_type_variant_tag(ty.elem)}"
    if isinstance(ty, FrozenSetType):
        return f"Frozen{_type_variant_tag(ty.elem)}"
    if isinstance(ty, SetType):
        return f"Set{_type_variant_tag(ty.elem)}"
    if isinstance(ty, DictType):
        return f"Dict{_type_variant_tag(ty.key)}{_type_variant_tag(ty.value)}"
    if isinstance(ty, TupleType):
        return "Tuple" + "".join(_type_variant_tag(e) for e in ty.elems)
    if isinstance(ty, OptionalType):
        return f"Opt{_type_variant_tag(ty.inner)}"
    return "Val"


@dataclass(frozen=True)
class UnionType:
    """General union `A | B` lowered to a generated Rust enum."""

    variants: tuple[PyrsType, ...]

    @property
    def enum_name(self) -> str:
        return "U_" + "_".join(_type_variant_tag(v) for v in self.variants)

    def variant_name(self, member: PyrsType) -> str:
        return _type_variant_tag(member)

    def rust_type(self) -> str:
        return self.enum_name

    @property
    def is_numeric(self) -> bool:
        return False

    @property
    def is_copy(self) -> bool:
        return all(v.is_copy for v in self.variants)

    @property
    def is_hashable(self) -> bool:
        return False

    @property
    def is_move_type(self) -> bool:
        return any(v.is_move_type for v in self.variants)

    def __str__(self) -> str:
        return " | ".join(str(v) for v in self.variants)


@dataclass(frozen=True)
class ArrayType:
    """Zero-copy NumPy array lowered to ndarray::ArrayView / ArrayViewMut / Array."""

    dtype: str  # "f64" | "f32" | "i64" | "i32" | "bool"
    ndim: int = 1  # 1 or 2

    @property
    def elem_py_type(self) -> Type:
        if self.dtype in ("f64", "f32"):
            return Type.FLOAT
        if self.dtype in ("i64", "i32"):
            return Type.INT
        return Type.BOOL

    def rust_type(self) -> str:
        return f"ndarray::Array{self.ndim}<{self.dtype}>"

    def rust_view_type(self, *, mutable: bool = False) -> str:
        kind = "ArrayViewMut" if mutable else "ArrayView"
        return f"ndarray::{kind}{self.ndim}<'_, {self.dtype}>"

    def py_param_type(self, *, mutable: bool = False) -> str:
        kind = "PyReadwriteArray" if mutable else "PyReadonlyArray"
        return f"numpy::{kind}{self.ndim}<'py, {self.dtype}>"

    def py_return_type(self) -> str:
        return f"Bound<'py, numpy::PyArray{self.ndim}<{self.dtype}>>"

    @property
    def is_numeric(self) -> bool:
        return False

    @property
    def is_copy(self) -> bool:
        return False

    @property
    def is_hashable(self) -> bool:
        return False

    @property
    def is_move_type(self) -> bool:
        return True

    def __str__(self) -> str:
        return f"Array{self.ndim}[{self.dtype}]"


PyrsType = (
    Type
    | ListType
    | TupleType
    | DictType
    | SetType
    | OptionalType
    | ClassType
    | UnionType
    | ArrayType
    | CallableType
)


class BinOpKind(StrEnum):
    ADD = "+"
    SUB = "-"
    MULT = "*"
    DIV = "/"
    FLOOR_DIV = "//"
    MOD = "%"
    POW = "**"
    BIT_AND = "&"
    BIT_OR = "|"
    BIT_XOR = "^"
    LSHIFT = "<<"
    RSHIFT = ">>"


class UnaryOpKind(StrEnum):
    NEG = "-"
    POS = "+"
    NOT = "not"
    INVERT = "~"


class CmpOpKind(StrEnum):
    EQ = "=="
    NOT_EQ = "!="
    LT = "<"
    LT_E = "<="
    GT = ">"
    GT_E = ">="
    IN = "in"
    NOT_IN = "not in"
    IS = "is"
    IS_NOT = "is not"


class BoolOpKind(StrEnum):
    AND = "and"
    OR = "or"


# --- Expressions ---


@dataclass(frozen=True)
class ConstExpr:
    value: int | float | bool | str | None
    ty: PyrsType


@dataclass(frozen=True)
class VarExpr:
    name: str
    ty: PyrsType
    lineno: int | None = field(default=None, compare=False)


@dataclass(frozen=True)
class UnaryOpExpr:
    op: UnaryOpKind
    operand: Expr
    ty: PyrsType


@dataclass(frozen=True)
class BinOpExpr:
    op: BinOpKind
    left: Expr
    right: Expr
    ty: PyrsType


@dataclass(frozen=True)
class BoolOpExpr:
    op: BoolOpKind
    values: tuple[Expr, ...]
    ty: PyrsType = Type.BOOL


@dataclass(frozen=True)
class CompareExpr:
    left: Expr
    ops: tuple[CmpOpKind, ...]
    comparators: tuple[Expr, ...]
    ty: PyrsType = Type.BOOL


@dataclass(frozen=True)
class IfExpExpr:
    test: Expr
    body: Expr
    orelse: Expr
    ty: PyrsType


@dataclass(frozen=True)
class CallExpr:
    func_name: str
    args: tuple[Expr, ...]
    ty: PyrsType
    is_builtin: bool = False


@dataclass(frozen=True)
class ListLitExpr:
    elements: tuple[Expr, ...]
    ty: ListType


@dataclass(frozen=True)
class TupleLitExpr:
    elements: tuple[Expr, ...]
    ty: TupleType


@dataclass(frozen=True)
class DictLitExpr:
    keys: tuple[Expr, ...]
    values: tuple[Expr, ...]
    ty: DictType


@dataclass(frozen=True)
class IndexExpr:
    value: Expr
    index: Expr
    ty: PyrsType


@dataclass(frozen=True)
class PositionExpr:
    """As the index of a dict: the entry at a position instead of the one with a key."""

    value: Expr
    ty: PyrsType = Type.INT


@dataclass(frozen=True)
class SliceExpr:
    value: Expr
    start: Expr | None
    stop: Expr | None
    ty: PyrsType
    step: Expr | None = None


@dataclass(frozen=True)
class MethodCallExpr:
    receiver: Expr
    method: str
    args: tuple[Expr, ...]
    ty: PyrsType


@dataclass(frozen=True)
class MathConstExpr:
    name: str
    ty: PyrsType = Type.FLOAT


@dataclass(frozen=True)
class MathCallExpr:
    name: str
    args: tuple[Expr, ...]
    ty: PyrsType


@dataclass(frozen=True)
class SetLitExpr:
    elements: tuple[Expr, ...]
    ty: SetType


@dataclass(frozen=True)
class SomeExpr:
    """Wrap a non-None value into `Some(value)` for `Option<T>`."""

    value: Expr
    ty: OptionalType


@dataclass(frozen=True)
class NoneExpr:
    """Typed `None` literal for `Option<T>`."""

    ty: OptionalType


@dataclass(frozen=True)
class UnwrapOptExpr:
    """Unwrap an `Option<T>`, proven non-None by narrowing or checked when it runs.

    `attr` is the attribute being read, which CPython's error message for None names.
    """

    value: Expr
    ty: PyrsType
    attr: str | None = None


@dataclass(frozen=True)
class FStringPart:
    expr: Expr
    spec: Expr | None = None  # str expression holding the format spec, if any
    is_repr: bool = False


@dataclass(frozen=True)
class FStringExpr:
    parts: tuple[str | FStringPart, ...]
    ty: PyrsType = Type.STR


@dataclass(frozen=True)
class ListCompExpr:
    target: str
    target_ty: PyrsType
    iterable: Expr
    elt: Expr
    cond: Expr | None
    ty: ListType


@dataclass(frozen=True)
class SetCompExpr:
    target: str
    target_ty: PyrsType
    iterable: Expr
    elt: Expr
    cond: Expr | None
    ty: SetType


@dataclass(frozen=True)
class DictCompExpr:
    key_target: str
    val_target: str | None  # None when iterating a single sequence
    key_target_ty: PyrsType
    val_target_ty: PyrsType | None
    iterable: Expr
    key_expr: Expr
    val_expr: Expr
    cond: Expr | None
    ty: DictType


@dataclass(frozen=True)
class SortedCallExpr:
    """`sorted(xs, key=..., reverse=...)`, or `min`/`max` with a key when `pick` is set."""

    iterable: Expr
    reverse: Expr | None
    key_param: str | None
    key_body: Expr | None
    ty: PyrsType
    pick: str | None = None  # None | "min" | "max"
    default: Expr | None = None  # of min() and max()


@dataclass(frozen=True)
class GenReduceExpr:
    """`any(expr for x in it [if c])` / `all(...)` / `sum(...)` / `next(..., default)`."""

    func: str  # "any" | "all" | "sum" | "next"
    target: str
    target_ty: PyrsType
    iterable: Expr
    elt: Expr
    cond: Expr | None
    ty: PyrsType
    default: Expr | None = None  # of next()


@dataclass(frozen=True)
class ConstRefExpr:
    """Reference to a module-level Final constant."""

    name: str
    ty: PyrsType


@dataclass(frozen=True)
class ConstructExpr:
    class_name: str
    args: tuple[Expr, ...]
    ty: ClassType


@dataclass(frozen=True)
class FieldAccessExpr:
    receiver: Expr
    field_name: str
    ty: PyrsType
    is_boxed: bool = False
    is_property: bool = False


@dataclass(frozen=True)
class StaticMethodCallExpr:
    class_name: str
    method: str
    args: tuple[Expr, ...]
    ty: PyrsType


@dataclass(frozen=True)
class UnionWrapExpr:
    value: Expr
    variant_name: str
    ty: UnionType


@dataclass(frozen=True)
class UnionUnwrapExpr:
    value: Expr
    variant_name: str
    ty: PyrsType


@dataclass(frozen=True)
class IsInstanceExpr:
    value: Expr
    target_tys: tuple[PyrsType, ...]
    ty: PyrsType = Type.BOOL


@dataclass(frozen=True)
class ArrayAllocExpr:
    kind: str  # "zeros" | "ones" | "empty" | "from_list"
    args: tuple[Expr, ...]
    ty: ArrayType


@dataclass(frozen=True)
class ArrayAttrExpr:
    array: Expr
    attr: str  # "shape" | "size"
    ty: PyrsType


Expr = (
    ConstExpr
    | ConstRefExpr
    | VarExpr
    | UnaryOpExpr
    | BinOpExpr
    | BoolOpExpr
    | CompareExpr
    | IfExpExpr
    | CallExpr
    | ConstructExpr
    | FieldAccessExpr
    | StaticMethodCallExpr
    | UnionWrapExpr
    | UnionUnwrapExpr
    | IsInstanceExpr
    | ArrayAllocExpr
    | ArrayAttrExpr
    | ListLitExpr
    | TupleLitExpr
    | DictLitExpr
    | SetLitExpr
    | SomeExpr
    | NoneExpr
    | UnwrapOptExpr
    | FStringExpr
    | ListCompExpr
    | SetCompExpr
    | DictCompExpr
    | SortedCallExpr
    | GenReduceExpr
    | IndexExpr
    | PositionExpr
    | SliceExpr
    | MethodCallExpr
    | MathConstExpr
    | MathCallExpr
)


# --- Statements ---


@dataclass(frozen=True)
class DeclLocalStmt:
    """Hoisted uninitialized local declaration for branch-initialized variables."""

    name: str
    ty: PyrsType
    is_mut: bool
    # Rust cannot see that a variable assigned inside `try` always has a value afterwards.
    needs_value: bool = False


@dataclass(frozen=True)
class AssignStmt:
    target: str
    value: Expr
    target_ty: PyrsType
    is_declaration: bool
    is_mut: bool
    is_move: bool = False
    lineno: int | None = field(default=None, compare=False)


@dataclass(frozen=True)
class FieldAssignStmt:
    target: str
    field_name: str
    value: Expr
    field_ty: PyrsType
    is_boxed: bool = False


@dataclass(frozen=True)
class IndexFieldAssignStmt:
    """In-place field assignment on a list element: `xs[i].field = val`."""

    target: str
    index: Expr
    field_name: str
    value: Expr
    container_ty: ListType
    field_ty: PyrsType
    is_boxed: bool = False


@dataclass(frozen=True)
class IndexAssignStmt:
    target: str
    index: Expr
    value: Expr
    container_ty: PyrsType


@dataclass(frozen=True)
class PlaceAssignStmt:
    """Assignment through a nested place: `g[i][j] = v`, `self.xs[i] = v`, `d[k].f = v`."""

    place: IndexExpr | FieldAccessExpr
    value: Expr


@dataclass(frozen=True)
class ReplaceStmt:
    """Store a new value where a parameter came from, see updating.py."""

    target: str
    target_ty: PyrsType
    value: Expr


@dataclass(frozen=True)
class TupleUnpackStmt:
    targets: tuple[str, ...]
    target_tys: tuple[PyrsType, ...]
    value: Expr
    is_declarations: tuple[bool, ...]
    is_muts: tuple[bool, ...]


@dataclass(frozen=True)
class AugAssignStmt:
    target: str
    op: BinOpKind
    value: Expr
    target_ty: PyrsType


@dataclass(frozen=True)
class IfStmt:
    test: Expr
    body: tuple[Stmt, ...]
    orelse: tuple[Stmt, ...]


@dataclass(frozen=True)
class WhileStmt:
    test: Expr
    body: tuple[Stmt, ...]
    orelse: tuple[Stmt, ...] = ()


@dataclass(frozen=True)
class ForRangeStmt:
    target: str
    start: Expr
    stop: Expr
    step: Expr | None
    body: tuple[Stmt, ...]
    is_mut: bool
    orelse: tuple[Stmt, ...] = ()


@dataclass(frozen=True)
class ForEachStmt:
    target: str
    target_ty: PyrsType
    iterable: Expr
    body: tuple[Stmt, ...]
    is_mut: bool
    reversed_iter: bool = False
    orelse: tuple[Stmt, ...] = ()


@dataclass(frozen=True)
class ForEnumerateStmt:
    idx_target: str
    val_target: str
    val_ty: PyrsType
    iterable: Expr
    start: Expr | None
    body: tuple[Stmt, ...]
    idx_is_mut: bool = False
    val_is_mut: bool = False
    orelse: tuple[Stmt, ...] = ()


@dataclass(frozen=True)
class ForZipStmt:
    targets: tuple[str, ...]
    target_tys: tuple[PyrsType, ...]
    iterables: tuple[Expr, ...]
    body: tuple[Stmt, ...]
    is_muts: tuple[bool, ...]
    orelse: tuple[Stmt, ...] = ()


@dataclass(frozen=True)
class ForDictItemsStmt:
    key_target: str
    val_target: str
    key_ty: PyrsType
    val_ty: PyrsType
    dict_expr: Expr
    body: tuple[Stmt, ...]
    key_is_mut: bool
    val_is_mut: bool
    orelse: tuple[Stmt, ...] = ()


@dataclass(frozen=True)
class AssertStmt:
    test: Expr
    msg: Expr | None = None
    lineno: int | None = field(default=None, compare=False)


@dataclass(frozen=True)
class RaiseStmt:
    exc_name: str | None  # None means bare `raise`
    message: Expr | None = None
    message_repr: bool = False  # `message` is already the repr of a non-str KeyError key
    lineno: int | None = field(default=None, compare=False)


@dataclass(frozen=True)
class ExceptHandlerIR:
    exc_names: tuple[str, ...]  # empty means catch-all Exception
    bind_name: str | None
    body: tuple[Stmt, ...]


@dataclass(frozen=True)
class TryStmt:
    body: tuple[Stmt, ...]
    handlers: tuple[ExceptHandlerIR, ...]
    orelse: tuple[Stmt, ...] = ()
    finalbody: tuple[Stmt, ...] = ()


@dataclass(frozen=True)
class ReturnStmt:
    value: Expr | None
    # Set when the value is a copy of a parameter that the function changes in place.
    gives_param: str | None = None


@dataclass(frozen=True)
class BreakStmt:
    pass


@dataclass(frozen=True)
class ContinueStmt:
    pass


@dataclass(frozen=True)
class PassStmt:
    pass


@dataclass(frozen=True)
class DelSubscriptStmt:
    target: str
    index: Expr
    container_ty: PyrsType


@dataclass(frozen=True)
class ExprStmt:
    value: Expr


Stmt = (
    DeclLocalStmt
    | AssignStmt
    | FieldAssignStmt
    | IndexFieldAssignStmt
    | IndexAssignStmt
    | PlaceAssignStmt
    | ReplaceStmt
    | DelSubscriptStmt
    | TupleUnpackStmt
    | AugAssignStmt
    | IfStmt
    | WhileStmt
    | ForRangeStmt
    | ForEachStmt
    | ForEnumerateStmt
    | ForZipStmt
    | ForDictItemsStmt
    | AssertStmt
    | RaiseStmt
    | TryStmt
    | ReturnStmt
    | BreakStmt
    | ContinueStmt
    | PassStmt
    | ExprStmt
)


# --- Functions & Modules ---


@dataclass(frozen=True)
class ParamIR:
    name: str
    ty: PyrsType
    is_mut: bool = False
    mode: ParamMode = ParamMode.OWNED
    default: Expr | None = None
    kind: str = "normal"  # "posonly" | "normal" | "kwonly"


@dataclass(frozen=True)
class FunctionIR:
    name: str
    params: tuple[ParamIR, ...]
    return_ty: PyrsType
    body: tuple[Stmt, ...]
    checked_overflow: bool = False
    is_private: bool = False
    clones: frozenset[str] = frozenset()  # variables copied, not moved, when stored elsewhere
    cursors: frozenset[str] = frozenset()  # variables that only refer into others, see cursors.py
    unshared: frozenset[str] = frozenset()  # parameters Python code may not pass, see moves.py
    cached: bool = False  # results are kept, up to `cache_limit` of them
    cache_limit: int | None = None
    method: str | None = None  # "Class.name" if this is a method, see lift.py
    from_python: bool = False  # a method that Python code can call
    globals_read: tuple[str, ...] = ()  # module-level mutable variables read
    globals_written: tuple[str, ...] = ()  # module-level mutable variables written

    @property
    def title(self) -> str:
        """Name to show in messages."""
        return self.method or self.name


@dataclass(frozen=True)
class ConstDeclIR:
    name: str
    ty: PyrsType
    value: Expr


@dataclass(frozen=True)
class GlobalVarIR:
    name: str
    ty: PyrsType


@dataclass(frozen=True)
class CustomExceptionIR:
    name: str
    base: str
    exc_id: int
    home: str | None = None  # Python module that defines the class, if it is not compiled here


@dataclass(frozen=True)
class FieldIR:
    name: str
    ty: PyrsType
    default: Expr | None = None
    default_factory: str | None = None  # "list" | "dict" | "set"
    is_boxed: bool = False


@dataclass(frozen=True)
class MethodIR:
    name: str
    params: tuple[ParamIR, ...]
    return_ty: PyrsType
    body: tuple[Stmt, ...]
    kind: str = "instance"  # "instance" | "staticmethod" | "property"
    self_mut: bool = False
    checked_overflow: bool = False
    function: str = ""  # the function that holds the body, see lift.py
    iterator: str = ""  # "values": Python gets an iterator over what is added to the first argument


RUNS_PYTHON = frozenset({"__print", "__python"})  # builtins that call back into Python


@dataclass(frozen=True)
class ClassIR:
    name: str
    fields: tuple[FieldIR, ...]
    methods: tuple[MethodIR, ...] = ()
    frozen: bool = False
    order: bool = False
    python_order: bool = False  # order=True, but only CPython can compare the fields
    init: str | None = None  # function that builds an instance
    identity: bool = False  # no __eq__: equal only to itself
    exported: bool = True  # Python code can create instances and call methods
    constants: tuple[tuple[str, int | float | str | bool], ...] = ()
    members: tuple[tuple[str, tuple[int | float | str, ...]], ...] = ()  # of an enum
    like_tuple: bool = False  # a NamedTuple
    hashable: bool = False
    ordered: bool = False
    shows_fields: bool = True
    own_iterator: bool = False  # __iter__ returns the object itself
    shown: str = ""  # its name in the source, if that is a different one
    home: tuple[str, str] | None = None  # module and name of Python's own class, see mirrors.py
    keeps_origin: bool = False  # instances remember the Python object they were read from


@dataclass(frozen=True)
class ModuleIR:
    name: str
    functions: tuple[FunctionIR, ...]
    constants: tuple[ConstDeclIR, ...] = ()
    globals: tuple[GlobalVarIR, ...] = ()
    exceptions: tuple[CustomExceptionIR, ...] = ()
    classes: tuple[ClassIR, ...] = ()
    uses_numpy: bool = False
    source_filename: str | None = None
    home_module: str | None = None
    exact_arguments: bool = False  # `1` is no `float`: such calls go back to the Python function
    nogil_arrays: bool = False  # the caller promises that no thread changes arrays meanwhile


# --- Traversal helpers ---


def place_root(expr: Expr) -> str | None:
    """Variable at the base of an index/field chain such as `g[i].xs[j]`, if there is one."""
    while isinstance(expr, (IndexExpr, FieldAccessExpr, UnwrapOptExpr, UnionUnwrapExpr)):
        if isinstance(expr, FieldAccessExpr):
            if expr.is_property:
                return None
            expr = expr.receiver
        else:
            expr = expr.value
    return expr.name if isinstance(expr, VarExpr) else None


def walk(node: object) -> Iterator[object]:
    """Yield `node` and every IR node nested inside it."""
    if isinstance(node, tuple):
        for item in node:
            yield from walk(item)
    elif is_dataclass(node) and not isinstance(node, type):
        yield node
        for f in fields(node):
            yield from walk(getattr(node, f.name))


def called_functions(body: tuple[Stmt, ...]) -> set[str]:
    """Names of module functions called anywhere in `body`."""
    return {n.func_name for n in walk(body) if isinstance(n, CallExpr) and not n.is_builtin}


def contains_any(node: object) -> bool:
    """Whether `Type.ANY` appears anywhere inside a type or IR node."""
    if node == Type.ANY:
        return True
    if isinstance(node, tuple):
        return any(contains_any(item) for item in node)
    if is_dataclass(node) and not isinstance(node, type):
        return any(contains_any(getattr(node, f.name)) for f in fields(node))
    return False


def contains_float(ty: PyrsType) -> bool:
    """Whether values of `ty` hold floats, which need NaN-aware comparison."""
    if isinstance(ty, TupleType):
        return any(contains_float(e) for e in ty.elems)
    if isinstance(ty, ListType):
        return contains_float(ty.elem)
    return ty == Type.FLOAT


def is_orderable(ty: PyrsType) -> bool:
    """Types that `sorted`, `min`, `max` and `<` can order exactly as CPython does."""
    if isinstance(ty, ClassType):
        return ty.ordered
    if isinstance(ty, TupleType):
        return all(is_orderable(e) for e in ty.elems)
    if isinstance(ty, ListType):
        return is_orderable(ty.elem) and not contains_float(ty.elem)
    return ty in (Type.INT, Type.FLOAT, Type.BOOL, Type.STR)


# Methods that mutate their receiver in place.
MUTATING_METHODS = frozenset(
    {
        "appendleft",
        "popleft",
        "pop_byte",
        "reorder",
        "set_byte",
        "extendleft",
        "rotate",
        "append",
        "pop",
        "popitem",
        "pop_opt",
        "del_at",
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
        "setdefault_append",
        "set_slice",
        "difference_update",
        "intersection_update",
        "symmetric_difference_update",
        "__swap",
        "__np_store",
    }
)


@dataclass(frozen=True)
class Mutation:
    """One in-place change found by `find_mutations`."""

    root: str
    kind: str  # "rebind" | "setitem" | "resize"
    deep: bool  # True when the change happens inside an element of `root`
    node: object = field(compare=False)


def find_mutations(
    body: object,
    *,
    call_modes: Callable[[CallExpr], tuple[ParamMode, ...]],
    self_mut: Callable[[str, str], bool],
) -> Iterator[Mutation]:
    """Yield every rebinding or in-place mutation of a variable inside `body`."""

    def at(place: Expr, kind: str, node: object) -> Iterator[Mutation]:
        root = place_root(place)
        if root is not None:
            yield Mutation(root, kind, not isinstance(place, VarExpr), node)

    for n in walk(body):
        if isinstance(n, AssignStmt):
            yield Mutation(n.target, "rebind", False, n)
        elif isinstance(n, TupleUnpackStmt):
            for t in n.targets:
                yield Mutation(t, "rebind", False, n)
        elif isinstance(n, AugAssignStmt):
            kind = "resize" if n.target_ty.is_move_type else "rebind"
            yield Mutation(n.target, kind, False, n)
        elif isinstance(n, (IndexAssignStmt, FieldAssignStmt, ReplaceStmt)):
            yield Mutation(n.target, "setitem", False, n)
        elif isinstance(n, IndexFieldAssignStmt):
            yield Mutation(n.target, "setitem", True, n)
        elif isinstance(n, DelSubscriptStmt):
            yield Mutation(n.target, "resize", False, n)
        elif isinstance(n, PlaceAssignStmt):
            owner = n.place.value if isinstance(n.place, IndexExpr) else n.place.receiver
            yield from at(owner, "setitem", n)
        elif isinstance(n, MethodCallExpr):
            recv_ty = n.receiver.ty
            mutates = (
                self_mut(recv_ty.name, n.method)
                if isinstance(recv_ty, ClassType)
                else n.method in MUTATING_METHODS
            )
            if mutates:
                kind = (
                    "setitem"
                    if n.method in ("sort", "reverse", "__swap", "__np_store")
                    else "resize"
                )
                yield from at(n.receiver, kind, n)
        elif isinstance(n, CallExpr) and not n.is_builtin:
            for arg, mode in zip(n.args, call_modes(n), strict=False):
                if mode == ParamMode.BORROW_MUT:
                    root = place_root(arg)
                    if root is not None:
                        yield Mutation(root, "call", True, n)


def has_unknown(ty: PyrsType) -> bool:
    if isinstance(ty, (ListType, SetType)):
        return has_unknown(ty.elem)
    if isinstance(ty, DictType):
        return has_unknown(ty.key) or has_unknown(ty.value)
    if isinstance(ty, OptionalType):
        return has_unknown(ty.inner)
    if isinstance(ty, TupleType):
        return any(has_unknown(e) for e in ty.elems)
    return ty == Type.UNKNOWN


def is_mutable(ty: PyrsType) -> bool:
    """Whether CPython objects of this type can be changed in place (so aliasing matters)."""
    if isinstance(ty, TupleType):
        return any(is_mutable(e) for e in ty.elems)
    if isinstance(ty, VarTupleType):
        return isinstance(ty, ByteArrayType) or is_mutable(ty.elem)
    if isinstance(ty, OptionalType):
        return is_mutable(ty.inner)
    if isinstance(ty, UnionType):
        return any(is_mutable(v) for v in ty.variants)
    if isinstance(ty, ClassType):
        return not ty.frozen
    if isinstance(ty, FrozenSetType):
        return is_mutable(ty.elem)
    return ty == Type.ANY or isinstance(ty, (ListType, DictType, SetType, ArrayType))


def element_types(ty: PyrsType) -> tuple[PyrsType, ...]:
    """Types of the objects directly held by a container."""
    if isinstance(ty, (ListType, SetType)):
        return (ty.elem,)
    if isinstance(ty, DictType):
        return (ty.key, ty.value)
    if isinstance(ty, TupleType):
        return ty.elems
    if isinstance(ty, OptionalType):
        return (ty.inner,)
    return ()
