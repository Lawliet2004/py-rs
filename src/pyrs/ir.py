"""Typed Intermediate Representation (HIR) for py-rs."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum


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

    def __str__(self) -> str:
        return f"dict[{self.key}, {self.value}]"


PyrsType = Type | ListType | TupleType | DictType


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


Expr = (
    ConstExpr
    | VarExpr
    | UnaryOpExpr
    | BinOpExpr
    | BoolOpExpr
    | CompareExpr
    | IfExpExpr
    | CallExpr
    | ListLitExpr
    | TupleLitExpr
    | DictLitExpr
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


@dataclass(frozen=True)
class ForRangeStmt:
    target: str
    start: Expr
    stop: Expr
    step: Expr | None
    body: tuple[Stmt, ...]
    is_mut: bool


@dataclass(frozen=True)
class ForEachStmt:
    target: str
    target_ty: PyrsType
    iterable: Expr
    body: tuple[Stmt, ...]
    is_mut: bool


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
class ExprStmt:
    value: Expr


Stmt = (
    DeclLocalStmt
    | AssignStmt
    | IndexAssignStmt
    | TupleUnpackStmt
    | AugAssignStmt
    | IfStmt
    | WhileStmt
    | ForRangeStmt
    | ForEachStmt
    | ForDictItemsStmt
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


@dataclass(frozen=True)
class FunctionIR:
    name: str
    params: tuple[ParamIR, ...]
    return_ty: PyrsType
    body: tuple[Stmt, ...]
    checked_overflow: bool = False


@dataclass(frozen=True)
class ModuleIR:
    name: str
    functions: tuple[FunctionIR, ...]
