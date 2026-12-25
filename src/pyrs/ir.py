"""Typed Intermediate Representation (HIR) for py-rs."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum


class ParamMode(StrEnum):
    OWNED = "owned"
    BORROW = "borrow"
    BORROW_MUT = "borrow_mut"


class Type(StrEnum):
    INT = "int"
    FLOAT = "float"
    BOOL = "bool"
    STR = "str"
    VOID = "None"

    def rust_type(self) -> str:
        return {
            Type.INT: "i64",
            Type.FLOAT: "f64",
            Type.BOOL: "bool",
            Type.STR: "String",
            Type.VOID: "()",
        }[self]

    @property
    def is_numeric(self) -> bool:
        return self in (Type.INT, Type.FLOAT)

    @property
    def is_copy(self) -> bool:
        return self in (Type.INT, Type.FLOAT, Type.BOOL, Type.VOID)

    @property
    def is_hashable(self) -> bool:
        return self in (Type.INT, Type.BOOL, Type.STR)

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
    """Typed Python dict lowered to Rust `std::collections::HashMap<K, V>`."""

    key: PyrsType
    value: PyrsType

    def rust_type(self) -> str:
        return f"std::collections::HashMap<{self.key.rust_type()}, {self.value.rust_type()}>"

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
    """Typed Python set lowered to Rust `std::collections::HashSet<T>`."""

    elem: PyrsType

    def rust_type(self) -> str:
        return f"std::collections::HashSet<{self.elem.rust_type()}>"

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

    def rust_type(self) -> str:
        return self.name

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
    if isinstance(ty, ListType):
        return f"List{_type_variant_tag(ty.elem)}"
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
    """Unwrap an `Option<T>` proven non-None by flow-sensitive narrowing."""

    value: Expr
    ty: PyrsType


@dataclass(frozen=True)
class FStringPart:
    expr: Expr
    rust_fmt: str  # e.g. "", ":.3", ":>10", etc.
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
    iterable: Expr
    reverse: Expr | None
    key_param: str | None
    key_body: Expr | None
    ty: ListType


@dataclass(frozen=True)
class GenReduceExpr:
    """`any(expr for x in it [if c])` / `all(...)` / `sum(...)`."""

    func: str  # "any" | "all" | "sum"
    target: str
    target_ty: PyrsType
    iterable: Expr
    elt: Expr
    cond: Expr | None
    ty: PyrsType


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


@dataclass(frozen=True)
class FunctionIR:
    name: str
    params: tuple[ParamIR, ...]
    return_ty: PyrsType
    body: tuple[Stmt, ...]
    checked_overflow: bool = False
    is_private: bool = False


@dataclass(frozen=True)
class ConstDeclIR:
    name: str
    ty: PyrsType
    value: ConstExpr


@dataclass(frozen=True)
class CustomExceptionIR:
    name: str
    base: str
    exc_id: int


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


@dataclass(frozen=True)
class ClassIR:
    name: str
    fields: tuple[FieldIR, ...]
    methods: tuple[MethodIR, ...] = ()
    frozen: bool = False
    order: bool = False


@dataclass(frozen=True)
class ModuleIR:
    name: str
    functions: tuple[FunctionIR, ...]
    constants: tuple[ConstDeclIR, ...] = ()
    exceptions: tuple[CustomExceptionIR, ...] = ()
    classes: tuple[ClassIR, ...] = ()
    uses_numpy: bool = False
    source_filename: str | None = None
