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


class BoolOpKind(StrEnum):
    AND = "and"
    OR = "or"


# --- Expressions ---


@dataclass(frozen=True)
class ConstExpr:
    value: int | float | bool | str | None
    ty: Type


@dataclass(frozen=True)
class VarExpr:
    name: str
    ty: Type


@dataclass(frozen=True)
class UnaryOpExpr:
    op: UnaryOpKind
    operand: Expr
    ty: Type


@dataclass(frozen=True)
class BinOpExpr:
    op: BinOpKind
    left: Expr
    right: Expr
    ty: Type


@dataclass(frozen=True)
class BoolOpExpr:
    op: BoolOpKind
    values: tuple[Expr, ...]
    ty: Type = Type.BOOL


@dataclass(frozen=True)
class CompareExpr:
    left: Expr
    ops: tuple[CmpOpKind, ...]
    comparators: tuple[Expr, ...]
    ty: Type = Type.BOOL


@dataclass(frozen=True)
class IfExpExpr:
    test: Expr
    body: Expr
    orelse: Expr
    ty: Type


@dataclass(frozen=True)
class CallExpr:
    func_name: str
    args: tuple[Expr, ...]
    ty: Type
    is_builtin: bool = False


Expr = (
    ConstExpr
    | VarExpr
    | UnaryOpExpr
    | BinOpExpr
    | BoolOpExpr
    | CompareExpr
    | IfExpExpr
    | CallExpr
)


# --- Statements ---


@dataclass(frozen=True)
class DeclLocalStmt:
    """Hoisted uninitialized local declaration for branch-initialized variables."""

    name: str
    ty: Type
    is_mut: bool


@dataclass(frozen=True)
class AssignStmt:
    target: str
    value: Expr
    target_ty: Type
    is_declaration: bool
    is_mut: bool


@dataclass(frozen=True)
class AugAssignStmt:
    target: str
    op: BinOpKind
    value: Expr
    target_ty: Type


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
    | AugAssignStmt
    | IfStmt
    | WhileStmt
    | ForRangeStmt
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
    ty: Type
    is_mut: bool = False


@dataclass(frozen=True)
class FunctionIR:
    name: str
    params: tuple[ParamIR, ...]
    return_ty: Type
    body: tuple[Stmt, ...]
    checked_overflow: bool = False


@dataclass(frozen=True)
class ModuleIR:
    name: str
    functions: tuple[FunctionIR, ...]
