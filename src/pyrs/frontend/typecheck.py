"""AST validation, static type checking, definite assignment, and IR lowering."""

from __future__ import annotations

import ast
from dataclasses import dataclass

from pyrs.errors import PyrsCompileError
from pyrs.frontend.fstring import translate_format_spec
from pyrs.frontend.moves import analyze_moves_and_borrows
from pyrs.frontend.parser import ParsedSource
from pyrs.ir import (
    ArrayAllocExpr,
    ArrayAttrExpr,
    ArrayType,
    AssertStmt,
    AssignStmt,
    AugAssignStmt,
    BinOpExpr,
    BinOpKind,
    BoolOpExpr,
    BoolOpKind,
    BreakStmt,
    CallExpr,
    ClassIR,
    ClassType,
    CmpOpKind,
    CompareExpr,
    ConstDeclIR,
    ConstExpr,
    ConstRefExpr,
    ConstructExpr,
    ContinueStmt,
    CustomExceptionIR,
    DeclLocalStmt,
    DictCompExpr,
    DictLitExpr,
    DictType,
    ExceptHandlerIR,
    Expr,
    ExprStmt,
    FieldAccessExpr,
    FieldAssignStmt,
    FieldIR,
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
    ListType,
    MathCallExpr,
    MathConstExpr,
    MethodCallExpr,
    MethodIR,
    ModuleIR,
    NoneExpr,
    OptionalType,
    ParamIR,
    PassStmt,
    PyrsType,
    RaiseStmt,
    ReturnStmt,
    SetCompExpr,
    SetLitExpr,
    SetType,
    SliceExpr,
    SomeExpr,
    SortedCallExpr,
    StaticMethodCallExpr,
    Stmt,
    TryStmt,
    TupleLitExpr,
    TupleType,
    TupleUnpackStmt,
    Type,
    UnaryOpExpr,
    UnaryOpKind,
    UnionType,
    UnionUnwrapExpr,
    UnionWrapExpr,
    UnwrapOptExpr,
    VarExpr,
    WhileStmt,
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
    }
)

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
    }
)

MATH_CONSTANTS = frozenset({"pi", "e", "inf"})

# math function name -> (arity, return_type)
MATH_FUNCTIONS: dict[str, tuple[int, PyrsType]] = {
    "sqrt": (1, Type.FLOAT),
    "sin": (1, Type.FLOAT),
    "cos": (1, Type.FLOAT),
    "tan": (1, Type.FLOAT),
    "exp": (1, Type.FLOAT),
    "log": (1, Type.FLOAT),
    "log10": (1, Type.FLOAT),
    "floor": (1, Type.INT),
    "ceil": (1, Type.INT),
    "fabs": (1, Type.FLOAT),
    "pow": (2, Type.FLOAT),
    "isnan": (1, Type.BOOL),
    "isinf": (1, Type.BOOL),
}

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


@dataclass(frozen=True)
class MethodSig:
    name: str
    params: tuple[tuple[str, PyrsType], ...]
    return_ty: PyrsType
    kind: str  # "instance" | "staticmethod" | "property"
    self_mut: bool = False


@dataclass(frozen=True)
class ClassMeta:
    name: str
    ty: ClassType
    fields: tuple[FieldIR, ...]
    methods: dict[str, MethodSig]
    frozen: bool
    order: bool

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
            return known_classes[node.id]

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

    if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name):
        container = node.value.id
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
                allow_none=False,
                known_classes=known_classes,
            )
            return OptionalType(inner)
        if container == "list":
            elem_ty = _parse_type_annotation(
                node.slice,
                parsed=parsed,
                fallback_node=node,
                allow_none=False,
                known_classes=known_classes,
            )
            return ListType(elem_ty)
        if container == "set":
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
            return SetType(elem_ty)
        if container == "tuple":
            if isinstance(node.slice, ast.Tuple):
                if not node.slice.elts:
                    raise _make_compile_error(
                        parsed, node, "Empty tuple type 'tuple[()]' is not supported"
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
        if container == "dict":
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
        hint="Supported types: int, float, bool, str, list[T], tuple[...], dict[K, V]"
        + (", None" if allow_none else ""),
    )


def _is_docstring_stmt(stmt: ast.stmt) -> bool:
    return (
        isinstance(stmt, ast.Expr)
        and isinstance(stmt.value, ast.Constant)
        and isinstance(stmt.value.value, str)
    )


def _is_ignored_top_level(stmt: ast.stmt) -> bool:
    """Allow harmless import/docstring statements when compiling a full .py file."""
    if _is_docstring_stmt(stmt):
        return True
    if isinstance(stmt, ast.ImportFrom):
        return stmt.module in (
            "__future__",
            "pyrs",
            "pyrs.types",
            "typing",
            "dataclasses",
            "numpy",
            "numpy.typing",
        )
    if isinstance(stmt, ast.Import):
        return all(alias.name in ("pyrs", "typing", "dataclasses", "numpy") for alias in stmt.names)
    return False


class _FunctionLowerer:
    """Type-checks and lowers a single Python function into FunctionIR."""

    def __init__(
        self,
        func: ast.FunctionDef,
        sig: FuncSig,
        module_sigs: dict[str, FuncSig],
        parsed: ParsedSource,
        checked_overflow: bool,
        math_imports: MathImports,
        module_consts: dict[str, ConstDeclIR] | None = None,
        module_exceptions: dict[str, CustomExceptionIR] | None = None,
        module_classes: dict[str, ClassMeta] | None = None,
        numpy_aliases: frozenset[str] = frozenset({"np", "numpy"}),
        allow_self_param: bool = False,
    ) -> None:
        self.func = func
        self.sig = sig
        self.module_sigs = module_sigs
        self.parsed = parsed
        self.checked_overflow = checked_overflow
        self.math_imports = math_imports
        self.module_consts: dict[str, ConstDeclIR] = module_consts or {}
        self.module_exceptions: dict[str, CustomExceptionIR] = module_exceptions or {}
        self.module_classes: dict[str, ClassMeta] = module_classes or {}
        self.numpy_aliases = numpy_aliases
        self.uses_numpy = any(isinstance(ty, ArrayType) for _, ty in sig.params) or isinstance(
            sig.return_ty, ArrayType
        )
        self.known_class_types: dict[str, ClassType] = {
            name: cm.ty for name, cm in self.module_classes.items()
        }
        self.allow_self_param = allow_self_param

        # Function-wide symbol table: name -> PyrsType
        self.var_types: dict[str, PyrsType] = {name: ty for name, ty in sig.params}
        self.param_names: set[str] = {name for name, _ in sig.params}
        self.mutated_vars: set[str] = set()
        self.hoisted_vars: set[str] = set()
        self.narrowed: dict[str, PyrsType] = {}
        self._loop_depth = 0
        self._except_depth = 0

    def _err(
        self,
        node: ast.AST,
        message: str,
        *,
        hint: str | None = None,
    ) -> PyrsCompileError:
        return _make_compile_error(self.parsed, node, message, hint=hint)

    def _parse_annotation(self, node: ast.expr | None, *, allow_none: bool = False) -> PyrsType:
        return _parse_type_annotation(
            node,
            parsed=self.parsed,
            fallback_node=self.func,
            allow_none=allow_none,
            known_classes=self.known_class_types,
        )

    def _validate_ident(self, name: str, node: ast.AST) -> None:
        if name == "self" and self.allow_self_param:
            return
        if name in FORBIDDEN_IDENTS:
            raise self._err(
                node,
                f"Identifier '{name}' is reserved in Rust and cannot be used",
                hint=f"Rename '{name}' to a different variable name",
            )

    def lower(self) -> FunctionIR:
        body_nodes = list(self.func.body)
        if body_nodes and _is_docstring_stmt(body_nodes[0]):
            body_nodes = body_nodes[1:]

        init_vars = set(self.param_names)
        declared_in_scope = set(self.param_names)

        # Lower body and determine definite returns + variable mutations/hoisting.
        stmts, _post_init, definitely_returns = self._lower_block(
            body_nodes,
            init_vars=init_vars,
            declared_in_scope=declared_in_scope,
            in_nested_branch=False,
        )

        if self.sig.return_ty != Type.VOID and not definitely_returns:
            raise self._err(
                self.func,
                f"Function '{self.sig.name}' may exit without returning '{self.sig.return_ty}'",
                hint="Ensure every control-flow path ends with a return statement",
            )

        # Rewrite declaration/mutability flags cleanly now that full mutation info is known.
        final_stmts = self._finalize_stmts(stmts, declared_so_far=set(self.param_names))

        params = tuple(
            ParamIR(name=name, ty=ty, is_mut=(name in self.mutated_vars))
            for name, ty in self.sig.params
        )
        return FunctionIR(
            name=self.sig.name,
            params=params,
            return_ty=self.sig.return_ty,
            body=final_stmts,
            checked_overflow=self.checked_overflow,
            is_private=self.sig.name.startswith("_"),
        )

    def _lower_block(
        self,
        nodes: list[ast.stmt],
        *,
        init_vars: set[str],
        declared_in_scope: set[str],
        in_nested_branch: bool,
    ) -> tuple[list[Stmt], set[str], bool]:
        """Lower a sequence of statements.

        Returns (ir_stmts, definitely_initialized_after, definitely_returns).
        """
        stmts: list[Stmt] = []
        cur_init = set(init_vars)
        cur_declared = set(declared_in_scope)
        def_returns = False

        for node in nodes:
            if def_returns:
                continue

            if isinstance(node, ast.Assign):
                stmt = self._lower_assign(node, cur_init, cur_declared)
                stmts.append(stmt)
                if isinstance(stmt, AssignStmt):
                    cur_init.add(stmt.target)
                    cur_declared.add(stmt.target)
                elif isinstance(stmt, TupleUnpackStmt):
                    for t in stmt.targets:
                        cur_init.add(t)
                        cur_declared.add(t)
            elif isinstance(node, ast.AnnAssign):
                stmt = self._lower_ann_assign(node, cur_init, cur_declared)
                stmts.append(stmt)
                cur_init.add(stmt.target)
                cur_declared.add(stmt.target)
            elif isinstance(node, ast.AugAssign):
                stmt = self._lower_aug_assign(node, cur_init)
                stmts.append(stmt)
            elif isinstance(node, ast.If):
                if_stmts, cur_init, branch_returns = self._lower_if(
                    node, cur_init, cur_declared, in_nested_branch
                )
                stmts.extend(if_stmts)
                for s in if_stmts:
                    if isinstance(s, DeclLocalStmt):
                        cur_declared.add(s.name)
                if branch_returns:
                    def_returns = True
            elif isinstance(node, ast.While):
                while_stmt = self._lower_while(node, cur_init, cur_declared)
                stmts.append(while_stmt)
            elif isinstance(node, ast.For):
                for_stmt = self._lower_for(node, cur_init, cur_declared)
                stmts.append(for_stmt)
            elif isinstance(node, ast.Return):
                ret_stmt = self._lower_return(node, cur_init)
                stmts.append(ret_stmt)
                def_returns = True
            elif isinstance(node, ast.Break):
                if self._loop_depth == 0:
                    raise self._err(node, "'break' outside loop")
                stmts.append(BreakStmt())
                def_returns = True
            elif isinstance(node, ast.Continue):
                if self._loop_depth == 0:
                    raise self._err(node, "'continue' outside loop")
                stmts.append(ContinueStmt())
                def_returns = True
            elif isinstance(node, ast.Assert):
                test = self._lower_bool_condition(node.test, cur_init)
                msg_ir = self._lower_expr(node.msg, cur_init) if node.msg is not None else None
                if msg_ir is not None and msg_ir.ty != Type.STR:
                    msg_ir = CallExpr("str", (msg_ir,), Type.STR, is_builtin=True)
                stmts.append(
                    AssertStmt(test=test, msg=msg_ir, lineno=node.lineno + self.parsed.line_offset)
                )
            elif isinstance(node, ast.Raise):
                raise_stmt = self._lower_raise(node, cur_init)
                stmts.append(raise_stmt)
                def_returns = True
            elif isinstance(node, ast.Try):
                try_stmts, cur_init, try_returns = self._lower_try(node, cur_init, cur_declared)
                stmts.extend(try_stmts)
                for s in try_stmts:
                    if isinstance(s, DeclLocalStmt):
                        cur_declared.add(s.name)
                if try_returns:
                    def_returns = True
            elif isinstance(node, ast.Pass):
                stmts.append(PassStmt())
            elif isinstance(node, ast.Expr):
                if _is_docstring_stmt(node):
                    continue
                expr = self._lower_expr(node.value, cur_init)
                stmts.append(ExprStmt(expr))
            else:
                raise self._err(
                    node,
                    f"Unsupported statement '{type(node).__name__}'",
                    hint=(
                        "Supported statements: assignments, tuple unpacking, index assignments, "
                        "if/elif/else, while, for, return, break, continue"
                    ),
                )

        return stmts, cur_init, def_returns

    def _lower_assign(
        self,
        node: ast.Assign,
        cur_init: set[str],
        cur_declared: set[str],
    ) -> AssignStmt | IndexAssignStmt | TupleUnpackStmt:
        if len(node.targets) != 1:
            raise self._err(
                node,
                "Chained assignments (a = b = value) are not supported",
                hint="Assign one target per statement",
            )
        target_node = node.targets[0]

        # Field assignment: p.x = val, self.x = val, or xs[i].x = val
        if isinstance(target_node, ast.Attribute):
            if isinstance(target_node.value, ast.Subscript) and isinstance(
                target_node.value.value, ast.Name
            ):
                var_name = target_node.value.value.id
                if var_name not in cur_init or var_name not in self.var_types:
                    raise self._err(
                        target_node.value.value,
                        f"Variable '{var_name}' referenced before assignment",
                    )
                cty = self.var_types[var_name]
                if not isinstance(cty, ListType) or not isinstance(cty.elem, ClassType):
                    raise self._err(
                        target_node,
                        f"Indexed field assignment requires a list of dataclasses, got '{cty}'",
                    )
                cls_meta = self.module_classes[cty.elem.name]
                if cls_meta.frozen:
                    raise self._err(
                        target_node,
                        f"Cannot assign to field '{target_node.attr}' of "
                        f"frozen dataclass '{cls_meta.name}'",
                    )
                fld = cls_meta.field_by_name(target_node.attr)
                if fld is None:
                    raise self._err(
                        target_node,
                        f"Dataclass '{cls_meta.name}' has no field '{target_node.attr}'",
                    )
                idx = self._lower_expr(target_node.value.slice, cur_init)
                if idx.ty != Type.INT:
                    raise self._err(target_node.value.slice, "List index must be 'int'")
                val = self._lower_expr(node.value, cur_init, expected_ty=fld.ty)
                val = self._coerce_assign(val, fld.ty, node)
                self.mutated_vars.add(var_name)
                return IndexFieldAssignStmt(
                    target=var_name,
                    index=idx,
                    field_name=fld.name,
                    value=val,
                    container_ty=cty,
                    field_ty=fld.ty,
                    is_boxed=fld.is_boxed,
                )
            if not isinstance(target_node.value, ast.Name):
                raise self._err(
                    target_node,
                    "Field assignment target must be a simple variable name (e.g. p.x = v)",
                )
            var_name = target_node.value.id
            if var_name not in cur_init or var_name not in self.var_types:
                raise self._err(
                    target_node.value, f"Variable '{var_name}' referenced before assignment"
                )
            recv_ty = self.var_types[var_name]
            if not isinstance(recv_ty, ClassType) or recv_ty.name not in self.module_classes:
                raise self._err(target_node, f"Type '{recv_ty}' does not support field assignment")
            cls_meta = self.module_classes[recv_ty.name]
            if cls_meta.frozen:
                raise self._err(
                    target_node,
                    f"Cannot assign to field '{target_node.attr}' of "
                    f"frozen dataclass '{cls_meta.name}'",
                )
            fld = cls_meta.field_by_name(target_node.attr)
            if fld is None:
                raise self._err(
                    target_node,
                    f"Dataclass '{cls_meta.name}' has no field '{target_node.attr}'",
                )
            val = self._lower_expr(node.value, cur_init, expected_ty=fld.ty)
            val = self._coerce_assign(val, fld.ty, node)
            self.mutated_vars.add(var_name)
            return FieldAssignStmt(
                target=var_name,
                field_name=fld.name,
                value=val,
                field_ty=fld.ty,
                is_boxed=fld.is_boxed,
            )

        # Index assignment: xs[i] = val or d[k] = val
        if isinstance(target_node, ast.Subscript):
            if not isinstance(target_node.value, ast.Name):
                raise self._err(
                    target_node,
                    "Index assignment target must be a simple variable name (e.g. xs[i] = v)",
                )
            var_name = target_node.value.id
            if var_name not in cur_init or var_name not in self.var_types:
                raise self._err(
                    target_node.value, f"Variable '{var_name}' referenced before assignment"
                )
            container_ty = self.var_types[var_name]
            if isinstance(container_ty, ListType):
                idx = self._lower_expr(target_node.slice, cur_init)
                if idx.ty != Type.INT:
                    raise self._err(
                        target_node.slice,
                        f"List index must be 'int', got '{idx.ty}'",
                    )
                val = self._lower_expr(node.value, cur_init, expected_ty=container_ty.elem)
                val = self._coerce_assign(val, container_ty.elem, node)
                self.mutated_vars.add(var_name)
                return IndexAssignStmt(
                    target=var_name, index=idx, value=val, container_ty=container_ty
                )
            if isinstance(container_ty, DictType):
                idx = self._lower_expr(target_node.slice, cur_init, expected_ty=container_ty.key)
                idx = self._coerce_assign(idx, container_ty.key, target_node.slice)
                val = self._lower_expr(node.value, cur_init, expected_ty=container_ty.value)
                val = self._coerce_assign(val, container_ty.value, node)
                self.mutated_vars.add(var_name)
                return IndexAssignStmt(
                    target=var_name, index=idx, value=val, container_ty=container_ty
                )
            if isinstance(container_ty, ArrayType):
                self.uses_numpy = True
                idx_ir = self._lower_array_index(target_node.slice, container_ty, cur_init)
                val = self._lower_expr(node.value, cur_init, expected_ty=container_ty.elem_py_type)
                val = self._coerce_assign(val, container_ty.elem_py_type, node)
                self.mutated_vars.add(var_name)
                return IndexAssignStmt(
                    target=var_name, index=idx_ir, value=val, container_ty=container_ty
                )
            raise self._err(
                target_node,
                f"Type '{container_ty}' does not support item assignment",
            )

        # Tuple unpacking: a, b = expr
        if isinstance(target_node, (ast.Tuple, ast.List)):
            if not target_node.elts or not all(isinstance(e, ast.Name) for e in target_node.elts):
                raise self._err(
                    target_node,
                    "Tuple unpacking targets must be simple variable names",
                )
            val = self._lower_expr(node.value, cur_init)
            if not isinstance(val.ty, TupleType):
                raise self._err(
                    node.value,
                    f"Cannot unpack non-tuple type '{val.ty}'",
                    hint="Tuple unpacking requires a fixed-size tuple value",
                )
            if len(target_node.elts) != len(val.ty.elems):
                raise self._err(
                    target_node,
                    f"Tuple unpacking arity mismatch: expected {len(val.ty.elems)} "
                    f"target(s), got {len(target_node.elts)}",
                )
            names: list[str] = []
            tys: list[PyrsType] = []
            is_decls: list[bool] = []
            for elt, elem_ty in zip(target_node.elts, val.ty.elems, strict=True):
                assert isinstance(elt, ast.Name)
                name = elt.id
                self._validate_ident(name, elt)
                if name in self.var_types:
                    if self.var_types[name] != elem_ty:
                        raise self._err(
                            elt,
                            f"Type mismatch unpacking into '{name}': expected "
                            f"'{self.var_types[name]}', got '{elem_ty}'",
                        )
                    if name in cur_declared:
                        self.mutated_vars.add(name)
                    is_decls.append(name not in cur_declared)
                else:
                    self.var_types[name] = elem_ty
                    is_decls.append(True)
                names.append(name)
                tys.append(elem_ty)
            return TupleUnpackStmt(
                targets=tuple(names),
                target_tys=tuple(tys),
                value=val,
                is_declarations=tuple(is_decls),
                is_muts=tuple(False for _ in names),
            )

        if not isinstance(target_node, ast.Name):
            raise self._err(
                node,
                "Only simple variable, tuple unpacking, or index assignments are supported",
                hint="Assign one variable per statement (e.g. x = value)",
            )
        target = target_node.id
        self._validate_ident(target, target_node)
        expected = self.var_types.get(target)
        val = self._lower_expr(node.value, cur_init, expected_ty=expected)
        if val.ty == Type.VOID and not isinstance(expected, OptionalType):
            raise self._err(node, f"Cannot assign None/void expression to variable '{target}'")

        if target in self.var_types:
            existing_ty = self.var_types[target]
            val = self._coerce_assign(val, existing_ty, node)
            if isinstance(existing_ty, OptionalType):
                if isinstance(val, SomeExpr):
                    self.narrowed[target] = existing_ty.inner
                else:
                    self.narrowed.pop(target, None)
            if target in cur_declared:
                self.mutated_vars.add(target)
            return AssignStmt(
                target=target,
                value=val,
                target_ty=existing_ty,
                is_declaration=(target not in cur_declared),
                is_mut=False,
            )

        self.var_types[target] = val.ty
        return AssignStmt(
            target=target,
            value=val,
            target_ty=val.ty,
            is_declaration=True,
            is_mut=False,
        )

    def _lower_ann_assign(
        self,
        node: ast.AnnAssign,
        cur_init: set[str],
        cur_declared: set[str],
    ) -> AssignStmt:
        if not isinstance(node.target, ast.Name):
            raise self._err(node, "Annotated assignment target must be a simple variable name")
        if node.value is None:
            raise self._err(
                node,
                f"Annotated variable '{node.target.id}' must have an initial value",
                hint=f"Initialize '{node.target.id}' when declaring it",
            )
        target = node.target.id
        self._validate_ident(target, node.target)
        ann_ty = self._parse_annotation(node.annotation, allow_none=False)
        val = self._lower_expr(node.value, cur_init, expected_ty=ann_ty)
        val = self._coerce_assign(val, ann_ty, node)

        if target in self.var_types:
            if self.var_types[target] != ann_ty:
                raise self._err(
                    node,
                    f"Cannot redeclare variable '{target}' with type '{ann_ty}' "
                    f"(previously '{self.var_types[target]}')",
                )
            if target in cur_declared:
                self.mutated_vars.add(target)
            return AssignStmt(
                target=target,
                value=val,
                target_ty=ann_ty,
                is_declaration=(target not in cur_declared),
                is_mut=False,
            )

        self.var_types[target] = ann_ty
        return AssignStmt(
            target=target,
            value=val,
            target_ty=ann_ty,
            is_declaration=True,
            is_mut=False,
        )

    def _lower_array_index(
        self, slice_node: ast.expr, arr_ty: ArrayType, cur_init: set[str]
    ) -> Expr:
        if arr_ty.ndim == 1:
            idx = self._lower_expr(slice_node, cur_init)
            if idx.ty != Type.INT:
                raise self._err(slice_node, f"1D array index must be 'int', got '{idx.ty}'")
            return idx
        if isinstance(slice_node, ast.Tuple) and len(slice_node.elts) == 2:
            i0 = self._lower_expr(slice_node.elts[0], cur_init)
            i1 = self._lower_expr(slice_node.elts[1], cur_init)
            if i0.ty != Type.INT or i1.ty != Type.INT:
                raise self._err(slice_node, "2D array indices must be (int, int)")
            return TupleLitExpr(elements=(i0, i1), ty=TupleType((Type.INT, Type.INT)))
        raise self._err(slice_node, "2D array requires a 2-tuple index: a[i, j]")

    def _lower_aug_assign(
        self, node: ast.AugAssign, cur_init: set[str]
    ) -> AugAssignStmt | FieldAssignStmt | IndexAssignStmt:
        if isinstance(node.target, ast.Subscript) and isinstance(node.target.value, ast.Name):
            var_name = node.target.value.id
            if var_name not in cur_init or var_name not in self.var_types:
                raise self._err(
                    node.target.value, f"Variable '{var_name}' referenced before assignment"
                )
            cty = self.var_types[var_name]
            if isinstance(cty, ArrayType):
                self.uses_numpy = True
                idx_ir = self._lower_array_index(node.target.slice, cty, cur_init)
                op_type = type(node.op)
                if op_type not in BINOP_MAP:
                    raise self._err(
                        node, f"Unsupported augmented assignment operator '{op_type.__name__}'"
                    )
                op = BINOP_MAP[op_type]
                rhs = self._lower_expr(node.value, cur_init)
                res_ty = self._check_binop_types(op, cty.elem_py_type, rhs.ty, node)
                if res_ty != cty.elem_py_type:
                    raise self._err(
                        node,
                        f"Augmented array assignment produces '{res_ty}', "
                        f"expected '{cty.elem_py_type}'",
                    )
                self.mutated_vars.add(var_name)
                lhs = IndexExpr(
                    value=VarExpr(var_name, cty, lineno=node.target.lineno),
                    index=idx_ir,
                    ty=cty.elem_py_type,
                )
                return IndexAssignStmt(
                    target=var_name,
                    index=idx_ir,
                    value=BinOpExpr(op=op, left=lhs, right=rhs, ty=cty.elem_py_type),
                    container_ty=cty,
                )
        if (
            isinstance(node.target, ast.Attribute)
            and isinstance(node.target.value, ast.Subscript)
            and isinstance(node.target.value.value, ast.Name)
        ):
            var_name = node.target.value.value.id
            if var_name not in cur_init or var_name not in self.var_types:
                raise self._err(
                    node.target.value.value, f"Variable '{var_name}' referenced before assignment"
                )
            cty = self.var_types[var_name]
            if not isinstance(cty, ListType) or not isinstance(cty.elem, ClassType):
                raise self._err(
                    node.target,
                    f"Indexed field assignment requires a list of dataclasses, got '{cty}'",
                )
            cls_meta = self.module_classes[cty.elem.name]
            if cls_meta.frozen:
                raise self._err(
                    node.target,
                    f"Cannot mutate field '{node.target.attr}' of "
                    f"frozen dataclass '{cls_meta.name}'",
                )
            fld = cls_meta.field_by_name(node.target.attr)
            if fld is None:
                raise self._err(
                    node.target, f"Dataclass '{cls_meta.name}' has no field '{node.target.attr}'"
                )
            idx = self._lower_expr(node.target.value.slice, cur_init)
            if idx.ty != Type.INT:
                raise self._err(node.target.value.slice, "List index must be 'int'")
            op_type = type(node.op)
            if op_type not in BINOP_MAP:
                raise self._err(
                    node, f"Unsupported augmented assignment operator '{op_type.__name__}'"
                )
            op = BINOP_MAP[op_type]
            rhs = self._lower_expr(node.value, cur_init)
            result_ty = self._check_binop_types(op, fld.ty, rhs.ty, node)
            if result_ty != fld.ty:
                raise self._err(
                    node, f"Augmented field assignment produces '{result_ty}', expected '{fld.ty}'"
                )
            self.mutated_vars.add(var_name)
            lhs = FieldAccessExpr(
                receiver=IndexExpr(
                    value=VarExpr(var_name, cty, lineno=node.target.lineno),
                    index=idx,
                    ty=cty.elem,
                ),
                field_name=fld.name,
                ty=fld.ty,
                is_boxed=fld.is_boxed,
            )
            return IndexFieldAssignStmt(
                target=var_name,
                index=idx,
                field_name=fld.name,
                value=BinOpExpr(op=op, left=lhs, right=rhs, ty=fld.ty),
                container_ty=cty,
                field_ty=fld.ty,
                is_boxed=fld.is_boxed,
            )
        if isinstance(node.target, ast.Attribute) and isinstance(node.target.value, ast.Name):
            var_name = node.target.value.id
            if var_name not in cur_init or var_name not in self.var_types:
                raise self._err(
                    node.target.value, f"Variable '{var_name}' referenced before assignment"
                )
            recv_ty = self.var_types[var_name]
            if not isinstance(recv_ty, ClassType) or recv_ty.name not in self.module_classes:
                raise self._err(node.target, f"Type '{recv_ty}' does not support field assignment")
            cls_meta = self.module_classes[recv_ty.name]
            if cls_meta.frozen:
                raise self._err(
                    node.target,
                    f"Cannot mutate field '{node.target.attr}' of "
                    f"frozen dataclass '{cls_meta.name}'",
                )
            fld = cls_meta.field_by_name(node.target.attr)
            if fld is None:
                raise self._err(
                    node.target, f"Dataclass '{cls_meta.name}' has no field '{node.target.attr}'"
                )
            op_type = type(node.op)
            if op_type not in BINOP_MAP:
                raise self._err(
                    node, f"Unsupported augmented assignment operator '{op_type.__name__}'"
                )
            op = BINOP_MAP[op_type]
            rhs = self._lower_expr(node.value, cur_init)
            result_ty = self._check_binop_types(op, fld.ty, rhs.ty, node)
            if result_ty != fld.ty:
                raise self._err(
                    node, f"Augmented field assignment produces '{result_ty}', expected '{fld.ty}'"
                )
            self.mutated_vars.add(var_name)
            lhs = FieldAccessExpr(
                receiver=VarExpr(var_name, recv_ty, lineno=node.target.lineno),
                field_name=fld.name,
                ty=fld.ty,
                is_boxed=fld.is_boxed,
            )
            return FieldAssignStmt(
                target=var_name,
                field_name=fld.name,
                value=BinOpExpr(op=op, left=lhs, right=rhs, ty=fld.ty),
                field_ty=fld.ty,
                is_boxed=fld.is_boxed,
            )
        if not isinstance(node.target, ast.Name):
            raise self._err(node, "Augmented assignment target must be a simple variable name")
        target = node.target.id
        if target not in cur_init or target not in self.var_types:
            raise self._err(
                node,
                f"Variable '{target}' referenced before assignment",
                hint=f"Initialize '{target}' before using augmented assignment",
            )
        op_type = type(node.op)
        if op_type not in BINOP_MAP:
            raise self._err(node, f"Unsupported augmented assignment operator '{op_type.__name__}'")
        op = BINOP_MAP[op_type]
        target_ty = self.var_types[target]
        rhs = self._lower_expr(node.value, cur_init)
        result_ty = self._check_binop_types(op, target_ty, rhs.ty, node)
        if result_ty != target_ty:
            raise self._err(
                node,
                f"Augmented assignment '{target} {op.value}= ...' produces '{result_ty}' "
                f"which does not match variable type '{target_ty}'",
                hint=f"Declare '{target}' as '{result_ty}' or use an explicit cast",
            )
        self.mutated_vars.add(target)
        return AugAssignStmt(target=target, op=op, value=rhs, target_ty=target_ty)

    def _extract_none_narrowing(self, test: ast.expr) -> tuple[str, bool] | None:
        """Detect `x is not None` -> (x, True) or `x is None` -> (x, False)."""
        if isinstance(test, ast.Compare) and len(test.ops) == 1 and len(test.comparators) == 1:
            op = test.ops[0]
            lhs, rhs = test.left, test.comparators[0]
            if isinstance(op, (ast.Is, ast.IsNot)):
                is_not = isinstance(op, ast.IsNot)
                if (
                    isinstance(lhs, ast.Name)
                    and isinstance(rhs, ast.Constant)
                    and rhs.value is None
                ):
                    if isinstance(self.var_types.get(lhs.id), OptionalType):
                        return (lhs.id, is_not)
                if (
                    isinstance(rhs, ast.Name)
                    and isinstance(lhs, ast.Constant)
                    and lhs.value is None
                ):
                    if isinstance(self.var_types.get(rhs.id), OptionalType):
                        return (rhs.id, is_not)
        if isinstance(test, ast.UnaryOp) and isinstance(test.op, ast.Not):
            inner = self._extract_none_narrowing(test.operand)
            if inner is not None:
                return (inner[0], not inner[1])
        return None

    def _extract_isinstance_narrowing(
        self, test: ast.expr
    ) -> tuple[str, tuple[PyrsType, ...], bool] | None:
        """Detect `isinstance(x, T)` or `isinstance(x, (A, B))` on a Union variable."""
        if (
            isinstance(test, ast.Call)
            and isinstance(test.func, ast.Name)
            and test.func.id == "isinstance"
            and len(test.args) == 2
            and isinstance(test.args[0], ast.Name)
        ):
            vname = test.args[0].id
            cur_ty = self.narrowed.get(vname, self.var_types.get(vname))
            if not isinstance(cur_ty, UnionType):
                return None
            raw_t = test.args[1]
            t_nodes = list(raw_t.elts) if isinstance(raw_t, ast.Tuple) else [raw_t]
            target_tys: list[PyrsType] = []
            for tn in t_nodes:
                if isinstance(tn, ast.Name):
                    if tn.id in TYPE_MAP and TYPE_MAP[tn.id] != Type.VOID:
                        target_tys.append(TYPE_MAP[tn.id])
                    elif tn.id in self.known_class_types:
                        target_tys.append(self.known_class_types[tn.id])
                    else:
                        return None
                else:
                    return None
            return (vname, tuple(target_tys), True)
        if isinstance(test, ast.UnaryOp) and isinstance(test.op, ast.Not):
            inner = self._extract_isinstance_narrowing(test.operand)
            if inner is not None:
                return (inner[0], inner[1], not inner[2])
        return None

    def _lower_if(
        self,
        node: ast.If,
        cur_init: set[str],
        cur_declared: set[str],
        in_nested_branch: bool,
    ) -> tuple[list[Stmt], set[str], bool]:
        test = self._lower_bool_condition(node.test, cur_init)
        narrow = self._extract_none_narrowing(node.test)
        inst_narrow = self._extract_isinstance_narrowing(node.test) if narrow is None else None
        saved_narrow = dict(self.narrowed)

        # Narrow inside `if` body
        self.narrowed = dict(saved_narrow)
        if narrow is not None and narrow[1]:
            opt_ty = self.var_types[narrow[0]]
            assert isinstance(opt_ty, OptionalType)
            self.narrowed[narrow[0]] = opt_ty.inner
        elif inst_narrow is not None:
            vname, target_tys, is_pos = inst_narrow
            cur_u = saved_narrow.get(vname, self.var_types[vname])
            assert isinstance(cur_u, UnionType)
            if is_pos and len(target_tys) == 1 and target_tys[0] in cur_u.variants:
                self.narrowed[vname] = target_tys[0]
            elif not is_pos:
                rem = tuple(v for v in cur_u.variants if v not in target_tys)
                if len(rem) == 1:
                    self.narrowed[vname] = rem[0]
        body_stmts, body_init, body_returns = self._lower_block(
            node.body,
            init_vars=cur_init,
            declared_in_scope=cur_declared,
            in_nested_branch=True,
        )

        # Narrow inside `else` body
        self.narrowed = dict(saved_narrow)
        if narrow is not None and not narrow[1]:
            opt_ty = self.var_types[narrow[0]]
            assert isinstance(opt_ty, OptionalType)
            self.narrowed[narrow[0]] = opt_ty.inner
        elif inst_narrow is not None:
            vname, target_tys, is_pos = inst_narrow
            cur_u = saved_narrow.get(vname, self.var_types[vname])
            assert isinstance(cur_u, UnionType)
            if is_pos:
                rem = tuple(v for v in cur_u.variants if v not in target_tys)
                if len(rem) == 1:
                    self.narrowed[vname] = rem[0]
            elif len(target_tys) == 1 and target_tys[0] in cur_u.variants:
                self.narrowed[vname] = target_tys[0]
        else_stmts, else_init, else_returns = self._lower_block(
            node.orelse,
            init_vars=cur_init,
            declared_in_scope=cur_declared,
            in_nested_branch=True,
        )

        # Propagate narrowing after `if` when the opposite branch definitely exits.
        self.narrowed = dict(saved_narrow)
        if narrow is not None:
            opt_ty = self.var_types[narrow[0]]
            assert isinstance(opt_ty, OptionalType)
            if not narrow[1] and body_returns and not else_returns:
                self.narrowed[narrow[0]] = opt_ty.inner
            elif narrow[1] and else_returns and not body_returns:
                self.narrowed[narrow[0]] = opt_ty.inner
        elif inst_narrow is not None:
            vname, target_tys, is_pos = inst_narrow
            cur_u = saved_narrow.get(vname, self.var_types[vname])
            assert isinstance(cur_u, UnionType)
            if is_pos and body_returns and not else_returns:
                rem = tuple(v for v in cur_u.variants if v not in target_tys)
                if len(rem) == 1:
                    self.narrowed[vname] = rem[0]
            elif not is_pos and body_returns and not else_returns:
                if len(target_tys) == 1 and target_tys[0] in cur_u.variants:
                    self.narrowed[vname] = target_tys[0]

        if body_returns and else_returns:
            post_init = set(cur_init)
            both_return = True
        elif body_returns:
            post_init = set(else_init)
            both_return = False
        elif else_returns:
            post_init = set(body_init)
            both_return = False
        else:
            post_init = body_init & else_init
            both_return = False

        newly_defined = sorted(post_init - cur_declared)
        prefix_decls: list[Stmt] = []
        for name in newly_defined:
            self.hoisted_vars.add(name)
            prefix_decls.append(DeclLocalStmt(name=name, ty=self.var_types[name], is_mut=False))

        if_stmt = IfStmt(test=test, body=tuple(body_stmts), orelse=tuple(else_stmts))
        return [*prefix_decls, if_stmt], post_init, both_return

    def _lower_while(
        self,
        node: ast.While,
        cur_init: set[str],
        cur_declared: set[str],
    ) -> WhileStmt:
        test = self._lower_bool_condition(node.test, cur_init)
        narrow = self._extract_none_narrowing(node.test)
        saved_narrow = dict(self.narrowed)
        if narrow is not None and narrow[1]:
            opt_ty = self.var_types[narrow[0]]
            assert isinstance(opt_ty, OptionalType)
            self.narrowed[narrow[0]] = opt_ty.inner

        self._loop_depth += 1
        try:
            body_stmts, _, _ = self._lower_block(
                node.body,
                init_vars=cur_init,
                declared_in_scope=cur_declared,
                in_nested_branch=True,
            )
        finally:
            self._loop_depth -= 1
            self.narrowed = saved_narrow

        else_stmts: list[Stmt] = []
        if node.orelse:
            else_stmts, _, _ = self._lower_block(
                node.orelse,
                init_vars=cur_init,
                declared_in_scope=cur_declared,
                in_nested_branch=True,
            )

        for name in self._assigned_targets(body_stmts) | self._assigned_targets(else_stmts):
            if name in cur_declared:
                self.mutated_vars.add(name)

        return WhileStmt(test=test, body=tuple(body_stmts), orelse=tuple(else_stmts))

    def _lower_for(
        self,
        node: ast.For,
        cur_init: set[str],
        cur_declared: set[str],
    ) -> ForRangeStmt | ForEachStmt | ForEnumerateStmt | ForZipStmt | ForDictItemsStmt:
        def lower_orelse() -> tuple[Stmt, ...]:
            if not node.orelse:
                return ()
            else_stmts, _, _ = self._lower_block(
                node.orelse,
                init_vars=cur_init,
                declared_in_scope=cur_declared,
                in_nested_branch=True,
            )
            for name in self._assigned_targets(else_stmts):
                if name in cur_declared:
                    self.mutated_vars.add(name)
            return tuple(else_stmts)

        # 1. `for k, v in d.items():`
        if (
            isinstance(node.iter, ast.Call)
            and isinstance(node.iter.func, ast.Attribute)
            and node.iter.func.attr == "items"
            and not node.iter.args
            and not node.iter.keywords
        ):
            dict_expr = self._lower_expr(node.iter.func.value, cur_init)
            if not isinstance(dict_expr.ty, DictType):
                raise self._err(
                    node.iter,
                    f"'.items()' is only supported on dict, got '{dict_expr.ty}'",
                )
            if (
                not isinstance(node.target, (ast.Tuple, ast.List))
                or len(node.target.elts) != 2
                or not all(isinstance(e, ast.Name) for e in node.target.elts)
            ):
                raise self._err(
                    node.target,
                    "for ... in dict.items() requires two loop variables "
                    "(e.g. for k, v in d.items():)",
                )
            k_node, v_node = node.target.elts
            assert isinstance(k_node, ast.Name) and isinstance(v_node, ast.Name)
            k_name, v_name = k_node.id, v_node.id
            self._validate_ident(k_name, k_node)
            self._validate_ident(v_name, v_node)
            if k_name in self.var_types and self.var_types[k_name] != dict_expr.ty.key:
                raise self._err(
                    k_node,
                    f"Loop variable '{k_name}' conflicts with existing type "
                    f"'{self.var_types[k_name]}'",
                )
            if v_name in self.var_types and self.var_types[v_name] != dict_expr.ty.value:
                raise self._err(
                    v_node,
                    f"Loop variable '{v_name}' conflicts with existing type "
                    f"'{self.var_types[v_name]}'",
                )
            self.var_types[k_name] = dict_expr.ty.key
            self.var_types[v_name] = dict_expr.ty.value

            loop_init = cur_init | {k_name, v_name}
            loop_declared = cur_declared | {k_name, v_name}
            self._loop_depth += 1
            try:
                body_stmts, _, _ = self._lower_block(
                    node.body,
                    init_vars=loop_init,
                    declared_in_scope=loop_declared,
                    in_nested_branch=True,
                )
            finally:
                self._loop_depth -= 1

            assigned_in_body = self._assigned_targets(body_stmts)
            for name in assigned_in_body:
                if name in cur_declared:
                    self.mutated_vars.add(name)

            return ForDictItemsStmt(
                key_target=k_name,
                val_target=v_name,
                key_ty=dict_expr.ty.key,
                val_ty=dict_expr.ty.value,
                dict_expr=dict_expr,
                body=tuple(body_stmts),
                key_is_mut=(k_name in assigned_in_body),
                val_is_mut=(v_name in assigned_in_body),
                orelse=lower_orelse(),
            )

        # 1b. `for i, x in enumerate(xs[, start]):`
        if (
            isinstance(node.iter, ast.Call)
            and isinstance(node.iter.func, ast.Name)
            and node.iter.func.id == "enumerate"
            and not node.iter.keywords
        ):
            if not (1 <= len(node.iter.args) <= 2):
                raise self._err(node.iter, "enumerate() expects 1 or 2 arguments")
            if (
                not isinstance(node.target, (ast.Tuple, ast.List))
                or len(node.target.elts) != 2
                or not all(isinstance(e, ast.Name) for e in node.target.elts)
            ):
                raise self._err(
                    node.target, "for ... in enumerate() requires two loop variables: i, x"
                )
            it_expr = self._lower_expr(node.iter.args[0], cur_init)
            if not isinstance(it_expr.ty, ListType):
                raise self._err(
                    node.iter.args[0], f"enumerate() expects a list, got '{it_expr.ty}'"
                )
            start_ir: Expr | None = None
            if len(node.iter.args) == 2:
                start_ir = self._lower_expr(node.iter.args[1], cur_init)
                if start_ir.ty != Type.INT:
                    raise self._err(node.iter.args[1], "enumerate() start must be 'int'")
            i_node, x_node = node.target.elts
            assert isinstance(i_node, ast.Name) and isinstance(x_node, ast.Name)
            i_name, x_name = i_node.id, x_node.id
            self._validate_ident(i_name, i_node)
            self._validate_ident(x_name, x_node)
            if i_name in self.var_types and self.var_types[i_name] != Type.INT:
                raise self._err(i_node, f"Loop variable '{i_name}' conflicts with existing type")
            if x_name in self.var_types and self.var_types[x_name] != it_expr.ty.elem:
                raise self._err(x_node, f"Loop variable '{x_name}' conflicts with existing type")
            self.var_types[i_name] = Type.INT
            self.var_types[x_name] = it_expr.ty.elem
            self._loop_depth += 1
            try:
                body_stmts, _, _ = self._lower_block(
                    node.body,
                    init_vars=cur_init | {i_name, x_name},
                    declared_in_scope=cur_declared | {i_name, x_name},
                    in_nested_branch=True,
                )
            finally:
                self._loop_depth -= 1
            assigned_in_body = self._assigned_targets(body_stmts)
            for name in assigned_in_body:
                if name in cur_declared:
                    self.mutated_vars.add(name)
            return ForEnumerateStmt(
                idx_target=i_name,
                val_target=x_name,
                val_ty=it_expr.ty.elem,
                iterable=it_expr,
                start=start_ir,
                body=tuple(body_stmts),
                idx_is_mut=(i_name in assigned_in_body),
                val_is_mut=(x_name in assigned_in_body),
                orelse=lower_orelse(),
            )

        # 1c. `for a, b in zip(xs, ys):`
        if (
            isinstance(node.iter, ast.Call)
            and isinstance(node.iter.func, ast.Name)
            and node.iter.func.id == "zip"
            and not node.iter.keywords
        ):
            if len(node.iter.args) < 2:
                raise self._err(node.iter, "zip() expects at least 2 list arguments")
            if (
                not isinstance(node.target, (ast.Tuple, ast.List))
                or len(node.target.elts) != len(node.iter.args)
                or not all(isinstance(e, ast.Name) for e in node.target.elts)
            ):
                raise self._err(
                    node.target,
                    f"for ... in zip() requires {len(node.iter.args)} loop variables",
                )
            iterables: list[Expr] = []
            elem_tys: list[PyrsType] = []
            for raw_it in node.iter.args:
                it_e = self._lower_expr(raw_it, cur_init)
                if not isinstance(it_e.ty, ListType):
                    raise self._err(raw_it, f"zip() expects list arguments, got '{it_e.ty}'")
                iterables.append(it_e)
                elem_tys.append(it_e.ty.elem)
            t_names: list[str] = []
            for t_node, ety in zip(node.target.elts, elem_tys, strict=True):
                assert isinstance(t_node, ast.Name)
                self._validate_ident(t_node.id, t_node)
                if t_node.id in self.var_types and self.var_types[t_node.id] != ety:
                    raise self._err(
                        t_node, f"Loop variable '{t_node.id}' conflicts with existing type"
                    )
                self.var_types[t_node.id] = ety
                t_names.append(t_node.id)
            self._loop_depth += 1
            try:
                body_stmts, _, _ = self._lower_block(
                    node.body,
                    init_vars=cur_init | set(t_names),
                    declared_in_scope=cur_declared | set(t_names),
                    in_nested_branch=True,
                )
            finally:
                self._loop_depth -= 1
            assigned_in_body = self._assigned_targets(body_stmts)
            for name in assigned_in_body:
                if name in cur_declared:
                    self.mutated_vars.add(name)
            return ForZipStmt(
                targets=tuple(t_names),
                target_tys=tuple(elem_tys),
                iterables=tuple(iterables),
                body=tuple(body_stmts),
                is_muts=tuple(n in assigned_in_body for n in t_names),
                orelse=lower_orelse(),
            )

        if not isinstance(node.target, ast.Name):
            raise self._err(node, "Loop target must be a simple variable name")

        # 2. `for i in range(...):`
        if (
            isinstance(node.iter, ast.Call)
            and isinstance(node.iter.func, ast.Name)
            and node.iter.func.id == "range"
            and not node.iter.keywords
        ):
            args = node.iter.args
            if not (1 <= len(args) <= 3):
                raise self._err(node.iter, f"range() expects 1 to 3 arguments, got {len(args)}")

            lowered_args = [self._lower_expr(arg, cur_init) for arg in args]
            for idx, arg_ir in enumerate(lowered_args):
                if arg_ir.ty != Type.INT:
                    raise self._err(
                        args[idx],
                        f"range() argument {idx + 1} must be 'int', got '{arg_ir.ty}'",
                    )

            if len(lowered_args) == 1:
                r_start: Expr = ConstExpr(0, Type.INT)
                stop_ir = lowered_args[0]
                step_ir: Expr | None = None
            elif len(lowered_args) == 2:
                r_start, stop_ir = lowered_args
                step_ir = None
            else:
                r_start, stop_ir, step_ir = lowered_args

            target = node.target.id
            self._validate_ident(target, node.target)
            if target in self.var_types and self.var_types[target] != Type.INT:
                raise self._err(
                    node.target,
                    f"Loop variable '{target}' conflicts with existing variable of type "
                    f"'{self.var_types[target]}'",
                )
            self.var_types[target] = Type.INT

            loop_init = cur_init | {target}
            loop_declared = cur_declared | {target}

            self._loop_depth += 1
            try:
                body_stmts, _, _ = self._lower_block(
                    node.body,
                    init_vars=loop_init,
                    declared_in_scope=loop_declared,
                    in_nested_branch=True,
                )
            finally:
                self._loop_depth -= 1

            assigned_in_body = self._assigned_targets(body_stmts)
            for name in assigned_in_body:
                if name in cur_declared:
                    self.mutated_vars.add(name)

            return ForRangeStmt(
                target=target,
                start=r_start,
                stop=stop_ir,
                step=step_ir,
                body=tuple(body_stmts),
                is_mut=(target in assigned_in_body),
                orelse=lower_orelse(),
            )

        # 2b. `for x in reversed(xs):`
        reversed_iter = False
        raw_iter_node = node.iter
        if (
            isinstance(node.iter, ast.Call)
            and isinstance(node.iter.func, ast.Name)
            and node.iter.func.id == "reversed"
            and len(node.iter.args) == 1
            and not node.iter.keywords
        ):
            reversed_iter = True
            raw_iter_node = node.iter.args[0]

        # 3. `for x in xs:` (list, set, or dict keys)
        iterable = self._lower_expr(raw_iter_node, cur_init)
        if isinstance(iterable.ty, ListType):
            elem_ty = iterable.ty.elem
        elif isinstance(iterable.ty, ArrayType):
            if iterable.ty.ndim != 1:
                raise self._err(node.iter, "Direct iteration is only supported on 1D arrays")
            if reversed_iter:
                raise self._err(node.iter, "reversed() is not supported on NumPy arrays")
            self.uses_numpy = True
            elem_ty = iterable.ty.elem_py_type
        elif isinstance(iterable.ty, SetType):
            if reversed_iter:
                raise self._err(node.iter, "reversed() is not supported on set")
            elem_ty = iterable.ty.elem
        elif isinstance(iterable.ty, DictType):
            if reversed_iter:
                raise self._err(node.iter, "reversed() is not supported on dict")
            elem_ty = iterable.ty.key
        else:
            raise self._err(
                node.iter,
                f"Cannot iterate over type '{iterable.ty}'",
                hint=(
                    "Supported iterables: range(...), list[T], set[T], dict[K, V], "
                    "enumerate(...), zip(...), reversed(...), and dict.items()"
                ),
            )

        target = node.target.id
        self._validate_ident(target, node.target)
        if target in self.var_types and self.var_types[target] != elem_ty:
            raise self._err(
                node.target,
                f"Loop variable '{target}' conflicts with existing variable of type "
                f"'{self.var_types[target]}'",
            )
        self.var_types[target] = elem_ty

        loop_init = cur_init | {target}
        loop_declared = cur_declared | {target}

        self._loop_depth += 1
        try:
            body_stmts, _, _ = self._lower_block(
                node.body,
                init_vars=loop_init,
                declared_in_scope=loop_declared,
                in_nested_branch=True,
            )
        finally:
            self._loop_depth -= 1

        assigned_in_body = self._assigned_targets(body_stmts)
        for name in assigned_in_body:
            if name in cur_declared:
                self.mutated_vars.add(name)

        return ForEachStmt(
            target=target,
            target_ty=elem_ty,
            iterable=iterable,
            body=tuple(body_stmts),
            is_mut=(target in assigned_in_body),
            reversed_iter=reversed_iter,
            orelse=lower_orelse(),
        )

    def _lower_raise(self, node: ast.Raise, cur_init: set[str]) -> RaiseStmt:
        if node.cause is not None:
            raise self._err(node.cause, "'raise ... from ...' is not supported")
        if node.exc is None:
            if self._except_depth == 0:
                raise self._err(node, "Bare 'raise' is only allowed inside an 'except' block")
            return RaiseStmt(
                exc_name=None, message=None, lineno=node.lineno + self.parsed.line_offset
            )

        if isinstance(node.exc, ast.Name):
            exc_name = node.exc.id
            msg_ir: Expr | None = None
        elif isinstance(node.exc, ast.Call) and isinstance(node.exc.func, ast.Name):
            if node.exc.keywords:
                raise self._err(node.exc, "Exception constructors do not accept keyword arguments")
            if len(node.exc.args) > 1:
                raise self._err(node.exc, "Exception constructor expects 0 or 1 message argument")
            exc_name = node.exc.func.id
            msg_ir = None
            if len(node.exc.args) == 1:
                msg_ir = self._lower_expr(node.exc.args[0], cur_init)
                if msg_ir.ty != Type.STR:
                    msg_ir = CallExpr("str", (msg_ir,), Type.STR, is_builtin=True)
        else:
            raise self._err(
                node, "Unsupported 'raise' expression; use e.g. raise ValueError('msg')"
            )

        if exc_name not in RAISABLE_BUILTIN_EXCEPTIONS and exc_name not in self.module_exceptions:
            raise self._err(
                node,
                f"Unsupported exception type '{exc_name}'",
                hint=(
                    f"Supported built-ins: {', '.join(sorted(RAISABLE_BUILTIN_EXCEPTIONS))}, "
                    "or a custom exception subclass defined in this module"
                ),
            )
        return RaiseStmt(
            exc_name=exc_name, message=msg_ir, lineno=node.lineno + self.parsed.line_offset
        )

    def _lower_try(
        self,
        node: ast.Try,
        cur_init: set[str],
        cur_declared: set[str],
    ) -> tuple[list[Stmt], set[str], bool]:
        if not node.handlers and not node.finalbody:
            raise self._err(node, "'try' requires at least one 'except' or 'finally' block")

        body_stmts, body_init, body_returns = self._lower_block(
            node.body,
            init_vars=cur_init,
            declared_in_scope=cur_declared,
            in_nested_branch=True,
        )

        # Lower `else:` block (runs only if `try` completes without exception)
        else_stmts: list[Stmt] = []
        else_init = set(body_init)
        else_returns = body_returns
        if node.orelse:
            else_stmts, else_init, orelse_ret = self._lower_block(
                node.orelse,
                init_vars=body_init,
                declared_in_scope=cur_declared,
                in_nested_branch=True,
            )
            else_returns = body_returns or orelse_ret

        handlers_ir: list[ExceptHandlerIR] = []
        branch_inits: list[set[str]] = []
        if not else_returns:
            branch_inits.append(else_init)
        all_handlers_return = bool(node.handlers)

        for handler in node.handlers:
            exc_names: list[str] = []
            if handler.type is None:
                exc_names = []
            elif isinstance(handler.type, ast.Name):
                exc_names = [handler.type.id]
            elif isinstance(handler.type, ast.Tuple):
                for elt in handler.type.elts:
                    if not isinstance(elt, ast.Name):
                        raise self._err(elt, "Exception handler tuple must contain exception names")
                    exc_names.append(elt.id)
            else:
                raise self._err(handler.type, "Unsupported exception handler type")

            for ename in exc_names:
                if ename not in BUILTIN_EXCEPTIONS and ename not in self.module_exceptions:
                    raise self._err(handler, f"Unknown or unsupported exception type '{ename}'")

            bind_name = handler.name
            prev_bind_ty: PyrsType | None = None
            h_init = set(cur_init)
            h_decl = set(cur_declared)
            if bind_name is not None:
                self._validate_ident(bind_name, handler)
                prev_bind_ty = self.var_types.get(bind_name)
                if prev_bind_ty is not None and prev_bind_ty != Type.STR:
                    raise self._err(
                        handler,
                        f"Exception binding '{bind_name}' conflicts with existing variable of "
                        f"type '{prev_bind_ty}'",
                    )
                self.var_types[bind_name] = Type.STR
                h_init.add(bind_name)
                h_decl.add(bind_name)

            self._except_depth += 1
            try:
                h_stmts, h_post_init, h_returns = self._lower_block(
                    handler.body,
                    init_vars=h_init,
                    declared_in_scope=h_decl,
                    in_nested_branch=True,
                )
            finally:
                self._except_depth -= 1
                if bind_name is not None and prev_bind_ty is None:
                    self.var_types.pop(bind_name, None)

            if not h_returns:
                all_handlers_return = False
                branch_inits.append(h_post_init - ({bind_name} if bind_name else set()))
            handlers_ir.append(
                ExceptHandlerIR(
                    exc_names=tuple(exc_names),
                    bind_name=bind_name,
                    body=tuple(h_stmts),
                )
            )

        final_stmts: list[Stmt] = []
        final_returns = False
        if node.finalbody:
            final_stmts, _, final_returns = self._lower_block(
                node.finalbody,
                init_vars=cur_init,
                declared_in_scope=cur_declared,
                in_nested_branch=True,
            )

        # Mark outer-scope variables mutated inside try/except/else/finally
        all_assigned = (
            self._assigned_targets(body_stmts)
            | self._assigned_targets(else_stmts)
            | self._assigned_targets(final_stmts)
        )
        for h in handlers_ir:
            all_assigned |= self._assigned_targets(h.body)
        for name in all_assigned:
            if name in cur_declared:
                self.mutated_vars.add(name)

        if branch_inits:
            post_init = set.intersection(*branch_inits)
            def_returns = final_returns
        else:
            post_init = set(cur_init)
            def_returns = (else_returns and all_handlers_return) or final_returns

        newly_defined = sorted(post_init - cur_declared)
        prefix_decls: list[Stmt] = []
        for name in newly_defined:
            self.hoisted_vars.add(name)
            prefix_decls.append(DeclLocalStmt(name=name, ty=self.var_types[name], is_mut=False))

        try_stmt = TryStmt(
            body=tuple(body_stmts),
            handlers=tuple(handlers_ir),
            orelse=tuple(else_stmts),
            finalbody=tuple(final_stmts),
        )
        return [*prefix_decls, try_stmt], post_init, def_returns

    def _lower_return(self, node: ast.Return, cur_init: set[str]) -> ReturnStmt:
        if node.value is None:
            if self.sig.return_ty != Type.VOID:
                raise self._err(
                    node,
                    f"Function '{self.sig.name}' must return '{self.sig.return_ty}', not None",
                )
            return ReturnStmt(None)

        val = self._lower_expr(node.value, cur_init, expected_ty=self.sig.return_ty)
        if self.sig.return_ty == Type.VOID:
            if val.ty == Type.VOID:
                return ReturnStmt(None)
            raise self._err(
                node,
                f"Function '{self.sig.name}' is annotated '-> None' but returns '{val.ty}'",
            )
        val = self._coerce_assign(val, self.sig.return_ty, node)
        return ReturnStmt(val)

    def _lower_bool_condition(self, node: ast.expr, cur_init: set[str]) -> Expr:
        expr = self._lower_expr(node, cur_init)
        if expr.ty == Type.BOOL:
            return expr
        if expr.ty == Type.INT:
            return CompareExpr(expr, (CmpOpKind.NOT_EQ,), (ConstExpr(0, Type.INT),), Type.BOOL)
        if expr.ty == Type.FLOAT:
            return CompareExpr(expr, (CmpOpKind.NOT_EQ,), (ConstExpr(0.0, Type.FLOAT),), Type.BOOL)
        if expr.ty == Type.STR or isinstance(expr.ty, (ListType, DictType, SetType, OptionalType)):
            return CallExpr("bool", (expr,), Type.BOOL, is_builtin=True)
        raise self._err(node, f"Cannot use '{expr.ty}' as a boolean condition")

    def _lower_expr(
        self,
        node: ast.expr,
        cur_init: set[str],
        *,
        expected_ty: PyrsType | None = None,
    ) -> Expr:
        if isinstance(node, ast.Constant):
            val = node.value
            if isinstance(val, bool):
                return ConstExpr(val, Type.BOOL)
            if isinstance(val, int):
                if not (-(2**63) <= val <= 2**63 - 1):
                    raise self._err(
                        node,
                        f"Integer literal {val} overflows 64-bit signed integer (i64)",
                        hint="py-rs integers map to i64",
                    )
                return ConstExpr(val, Type.INT)
            if isinstance(val, float):
                return ConstExpr(val, Type.FLOAT)
            if isinstance(val, str):
                return ConstExpr(val, Type.STR)
            if val is None:
                return ConstExpr(None, Type.VOID)
            raise self._err(node, f"Unsupported constant literal type '{type(val).__name__}'")

        if isinstance(node, ast.Name):
            name = node.id
            if name in cur_init and name in self.var_types:
                base_ty = self.var_types[name]
                raw_var: Expr = VarExpr(name=name, ty=base_ty, lineno=node.lineno)
                if name in self.narrowed:
                    target_n = self.narrowed[name]
                    if isinstance(base_ty, OptionalType):
                        unwrapped: Expr = UnwrapOptExpr(value=raw_var, ty=base_ty.inner)
                        if (
                            isinstance(base_ty.inner, UnionType)
                            and target_n in base_ty.inner.variants
                        ):
                            return UnionUnwrapExpr(
                                value=unwrapped,
                                variant_name=base_ty.inner.variant_name(target_n),
                                ty=target_n,
                            )
                        return unwrapped
                    if isinstance(base_ty, UnionType) and target_n in base_ty.variants:
                        return UnionUnwrapExpr(
                            value=raw_var,
                            variant_name=base_ty.variant_name(target_n),
                            ty=target_n,
                        )
                return raw_var
            if name in self.var_types:
                raise self._err(
                    node,
                    f"Variable '{name}' may be uninitialized when read here",
                    hint=f"Initialize '{name}' before the branch or loop",
                )
            if name in self.module_consts:
                c = self.module_consts[name]
                return ConstRefExpr(name=name, ty=c.ty)
            direct_math = self.math_imports.resolve_direct(name)
            if direct_math in MATH_CONSTANTS:
                return MathConstExpr(name=direct_math, ty=Type.FLOAT)
            raise self._err(node, f"Undefined variable '{name}'")

        if isinstance(node, ast.Attribute):
            if (
                isinstance(node.value, ast.Name)
                and node.value.id in self.math_imports.module_aliases
                and node.value.id not in self.var_types
            ):
                if node.attr in MATH_CONSTANTS:
                    return MathConstExpr(name=node.attr, ty=Type.FLOAT)
                raise self._err(
                    node,
                    f"Unsupported math attribute 'math.{node.attr}'",
                    hint=f"Supported math constants: {', '.join(sorted(MATH_CONSTANTS))}",
                )
            recv = self._lower_expr(node.value, cur_init)
            if isinstance(recv.ty, ArrayType):
                self.uses_numpy = True
                if node.attr == "shape":
                    shape_ty = TupleType(tuple(Type.INT for _ in range(recv.ty.ndim)))
                    return ArrayAttrExpr(array=recv, attr="shape", ty=shape_ty)
                if node.attr == "size":
                    return ArrayAttrExpr(array=recv, attr="size", ty=Type.INT)
                raise self._err(
                    node,
                    f"Unsupported NumPy array attribute '.{node.attr}'",
                    hint="Supported array attributes: .shape, .size",
                )
            if isinstance(recv.ty, ClassType) and recv.ty.name in self.module_classes:
                cls_meta = self.module_classes[recv.ty.name]
                fld = cls_meta.field_by_name(node.attr)
                if fld is not None:
                    return FieldAccessExpr(
                        receiver=recv,
                        field_name=fld.name,
                        ty=fld.ty,
                        is_boxed=fld.is_boxed,
                        is_property=False,
                    )
                msig = cls_meta.methods.get(node.attr)
                if msig is not None and msig.kind == "property":
                    return FieldAccessExpr(
                        receiver=recv,
                        field_name=msig.name,
                        ty=msig.return_ty,
                        is_boxed=False,
                        is_property=True,
                    )
                raise self._err(
                    node,
                    f"Dataclass '{cls_meta.name}' has no field or property '{node.attr}'",
                )
            raise self._err(
                node,
                f"Unsupported attribute access '{ast.unparse(node)}'",
            )

        if isinstance(node, ast.List):
            if not node.elts:
                if isinstance(expected_ty, ListType):
                    return ListLitExpr(elements=(), ty=expected_ty)
                raise self._err(
                    node,
                    "Empty list literal '[]' requires an explicit type annotation",
                    hint="Annotate the variable, e.g. 'items: list[int] = []'",
                )
            elem_expected = expected_ty.elem if isinstance(expected_ty, ListType) else None
            elems = [self._lower_expr(e, cur_init, expected_ty=elem_expected) for e in node.elts]
            elem_ty = elems[0].ty
            if elem_ty == Type.VOID:
                raise self._err(node, "List elements cannot have type None")
            coerced: list[Expr] = []
            # Allow int + float -> float widening inside numeric list literals.
            if all(e.ty.is_numeric for e in elems) and any(e.ty == Type.FLOAT for e in elems):
                elem_ty = Type.FLOAT
            elif elem_expected == Type.FLOAT and all(e.ty.is_numeric for e in elems):
                elem_ty = Type.FLOAT
            for raw_e, e in zip(node.elts, elems, strict=True):
                coerced.append(self._coerce_assign(e, elem_ty, raw_e))
            return ListLitExpr(elements=tuple(coerced), ty=ListType(elem_ty))

        if isinstance(node, ast.Tuple):
            if not node.elts:
                raise self._err(node, "Empty tuple '()' is not supported")
            exp_elems = (
                expected_ty.elems
                if isinstance(expected_ty, TupleType) and len(expected_ty.elems) == len(node.elts)
                else None
            )
            elems_out: list[Expr] = []
            for idx, raw_e in enumerate(node.elts):
                exp_i = exp_elems[idx] if exp_elems is not None else None
                e = self._lower_expr(raw_e, cur_init, expected_ty=exp_i)
                if e.ty == Type.VOID:
                    raise self._err(raw_e, "Tuple elements cannot have type None")
                if exp_i is not None:
                    e = self._coerce_assign(e, exp_i, raw_e)
                elems_out.append(e)
            return TupleLitExpr(
                elements=tuple(elems_out), ty=TupleType(tuple(e.ty for e in elems_out))
            )

        if isinstance(node, ast.Dict):
            if not node.keys:
                if isinstance(expected_ty, DictType):
                    return DictLitExpr(keys=(), values=(), ty=expected_ty)
                raise self._err(
                    node,
                    "Empty dict literal '{}' requires an explicit type annotation",
                    hint="Annotate the variable, e.g. 'counts: dict[str, int] = {}'",
                )
            exp_k = expected_ty.key if isinstance(expected_ty, DictType) else None
            exp_v = expected_ty.value if isinstance(expected_ty, DictType) else None
            raw_keys: list[ast.expr] = []
            for k in node.keys:
                if k is None:
                    raise self._err(node, "Dict unpacking (**d) is not supported")
                raw_keys.append(k)
            keys = [self._lower_expr(k, cur_init, expected_ty=exp_k) for k in raw_keys]
            vals = [self._lower_expr(v, cur_init, expected_ty=exp_v) for v in node.values]
            key_ty = exp_k or keys[0].ty
            if not key_ty.is_hashable:
                raise self._err(
                    raw_keys[0],
                    f"Dictionary key type '{key_ty}' is not hashable",
                    hint="Use int, bool, str, or tuples of hashable types as dict keys",
                )
            val_ty = exp_v or vals[0].ty
            if all(v.ty.is_numeric for v in vals) and any(v.ty == Type.FLOAT for v in vals):
                val_ty = Type.FLOAT
            coerced_keys = tuple(
                self._coerce_assign(k, key_ty, rk) for rk, k in zip(raw_keys, keys, strict=True)
            )
            coerced_vals = tuple(
                self._coerce_assign(v, val_ty, rv) for rv, v in zip(node.values, vals, strict=True)
            )
            return DictLitExpr(keys=coerced_keys, values=coerced_vals, ty=DictType(key_ty, val_ty))

        if isinstance(node, ast.Set):
            exp_elem = expected_ty.elem if isinstance(expected_ty, SetType) else None
            elems = [self._lower_expr(e, cur_init, expected_ty=exp_elem) for e in node.elts]
            elem_ty = exp_elem or elems[0].ty
            if not elem_ty.is_hashable:
                raise self._err(
                    node,
                    f"Set element type '{elem_ty}' is not hashable",
                    hint="Use int, bool, str, or tuples of hashable types as set elements",
                )
            coerced = tuple(
                self._coerce_assign(e, elem_ty, raw_e)
                for raw_e, e in zip(node.elts, elems, strict=True)
            )
            return SetLitExpr(elements=coerced, ty=SetType(elem_ty))

        if isinstance(node, ast.JoinedStr):
            parts: list[str | FStringPart] = []
            for v in node.values:
                if isinstance(v, ast.Constant) and isinstance(v.value, str):
                    parts.append(v.value)
                elif isinstance(v, ast.FormattedValue):
                    expr_ir = self._lower_expr(v.value, cur_init)
                    if expr_ir.ty not in (Type.INT, Type.FLOAT, Type.BOOL, Type.STR):
                        raise self._err(
                            v.value,
                            f"f-string formatting of '{expr_ir.ty}' is not supported",
                            hint="Format int, float, bool, or str values",
                        )
                    is_repr = v.conversion == ord("r")
                    if v.conversion not in (-1, ord("r"), ord("s")):
                        raise self._err(v, "Unsupported f-string conversion (only !r and !s)")
                    spec_str = ""
                    if v.format_spec is not None:
                        if (
                            isinstance(v.format_spec, ast.JoinedStr)
                            and len(v.format_spec.values) == 1
                            and isinstance(v.format_spec.values[0], ast.Constant)
                            and isinstance(v.format_spec.values[0].value, str)
                        ):
                            spec_str = v.format_spec.values[0].value
                        else:
                            raise self._err(v.format_spec, "Dynamic f-string specs not supported")
                    rust_fmt = translate_format_spec(spec_str, expr_ir.ty)
                    if rust_fmt is None:
                        raise self._err(
                            v,
                            f"Unsupported f-string format spec '{spec_str}' for '{expr_ir.ty}'",
                        )
                    parts.append(FStringPart(expr=expr_ir, rust_fmt=rust_fmt, is_repr=is_repr))
                else:
                    raise self._err(v, "Unsupported f-string component")
            return FStringExpr(parts=tuple(parts), ty=Type.STR)

        if isinstance(node, (ast.ListComp, ast.SetComp)):
            return self._lower_seq_comp(node, cur_init, expected_ty=expected_ty)

        if isinstance(node, ast.DictComp):
            return self._lower_dict_comp(node, cur_init, expected_ty=expected_ty)

        if isinstance(node, ast.Subscript):
            return self._lower_subscript(node, cur_init)

        if isinstance(node, ast.UnaryOp):
            if (
                isinstance(node.op, ast.USub)
                and isinstance(node.operand, ast.Constant)
                and type(node.operand.value) is int
                and node.operand.value == 2**63
            ):
                return ConstExpr(-(2**63), Type.INT)
            op_type = type(node.op)
            if op_type not in UNARYOP_MAP:
                raise self._err(node, f"Unsupported unary operator '{op_type.__name__}'")
            op = UNARYOP_MAP[op_type]
            operand = self._lower_expr(node.operand, cur_init)
            if op == UnaryOpKind.NOT:
                cond = self._lower_bool_condition(node.operand, cur_init)
                return UnaryOpExpr(op=op, operand=cond, ty=Type.BOOL)
            if op in (UnaryOpKind.NEG, UnaryOpKind.POS):
                if not operand.ty.is_numeric:
                    raise self._err(
                        node,
                        f"Unary '{op.value}' requires numeric operand, got '{operand.ty}'",
                    )
                return UnaryOpExpr(op=op, operand=operand, ty=operand.ty)
            if op == UnaryOpKind.INVERT:
                if operand.ty != Type.INT:
                    raise self._err(node, f"Bitwise '~' requires 'int', got '{operand.ty}'")
                return UnaryOpExpr(op=op, operand=operand, ty=Type.INT)

        if isinstance(node, ast.BinOp):
            op_type = type(node.op)
            if op_type not in BINOP_MAP:
                raise self._err(node, f"Unsupported binary operator '{op_type.__name__}'")
            op = BINOP_MAP[op_type]
            left = self._lower_expr(node.left, cur_init)
            right = self._lower_expr(node.right, cur_init)
            result_ty = self._check_binop_types(op, left.ty, right.ty, node)
            return BinOpExpr(op=op, left=left, right=right, ty=result_ty)

        if isinstance(node, ast.BoolOp):
            op = BoolOpKind.AND if isinstance(node.op, ast.And) else BoolOpKind.OR
            values = tuple(self._lower_bool_condition(v, cur_init) for v in node.values)
            return BoolOpExpr(op=op, values=values, ty=Type.BOOL)

        if isinstance(node, ast.Compare):
            # Special-case `x is None` / `x is not None` so narrowed Optional vars work cleanly.
            if (
                len(node.ops) == 1
                and isinstance(node.ops[0], (ast.Is, ast.IsNot))
                and (
                    (
                        isinstance(node.comparators[0], ast.Constant)
                        and node.comparators[0].value is None
                    )
                    or (isinstance(node.left, ast.Constant) and node.left.value is None)
                )
            ):
                cmp_op = CMPOP_MAP[type(node.ops[0])]
                saved = self.narrowed
                self.narrowed = {}
                try:
                    left = self._lower_expr(node.left, cur_init)
                    comp = self._lower_expr(node.comparators[0], cur_init)
                finally:
                    self.narrowed = saved
                self._check_cmp_types(cmp_op, left.ty, comp.ty, node)
                return CompareExpr(left=left, ops=(cmp_op,), comparators=(comp,), ty=Type.BOOL)

            left = self._lower_expr(node.left, cur_init)
            ops: list[CmpOpKind] = []
            comps: list[Expr] = []
            prev_ty = left.ty
            for raw_op, raw_comp in zip(node.ops, node.comparators, strict=True):
                if type(raw_op) not in CMPOP_MAP:
                    raise self._err(
                        node, f"Unsupported comparison operator '{type(raw_op).__name__}'"
                    )
                cmp_op = CMPOP_MAP[type(raw_op)]
                comp = self._lower_expr(raw_comp, cur_init)
                self._check_cmp_types(cmp_op, prev_ty, comp.ty, node)
                ops.append(cmp_op)
                comps.append(comp)
                prev_ty = comp.ty
            return CompareExpr(left=left, ops=tuple(ops), comparators=tuple(comps), ty=Type.BOOL)

        if isinstance(node, ast.IfExp):
            test = self._lower_bool_condition(node.test, cur_init)
            body = self._lower_expr(node.body, cur_init, expected_ty=expected_ty)
            orelse = self._lower_expr(node.orelse, cur_init, expected_ty=expected_ty)
            if body.ty == orelse.ty:
                return IfExpExpr(test=test, body=body, orelse=orelse, ty=body.ty)
            if body.ty.is_numeric and orelse.ty.is_numeric:
                return IfExpExpr(test=test, body=body, orelse=orelse, ty=Type.FLOAT)
            raise self._err(
                node,
                f"Ternary branches must have compatible types, got '{body.ty}' and '{orelse.ty}'",
            )

        if isinstance(node, ast.Call):
            return self._lower_call(node, cur_init, expected_ty=expected_ty)

        raise self._err(
            node,
            f"Unsupported expression '{type(node).__name__}'",
            hint=(
                "Use typed primitives, collections, arithmetic/comparisons, or supported built-ins"
            ),
        )

    def _lower_subscript(self, node: ast.Subscript, cur_init: set[str]) -> IndexExpr | SliceExpr:
        container = self._lower_expr(node.value, cur_init)

        # Slicing: xs[start:stop] or s[start:stop]
        if isinstance(node.slice, ast.Slice):
            if node.slice.step is not None:
                raise self._err(node.slice.step, "Slice step is not supported yet")
            if not isinstance(container.ty, ListType) and container.ty != Type.STR:
                raise self._err(
                    node, f"Slicing is only supported on list and str, got '{container.ty}'"
                )
            start_ir: Expr | None = None
            stop_ir: Expr | None = None
            if node.slice.lower is not None:
                start_ir = self._lower_expr(node.slice.lower, cur_init)
                if start_ir.ty != Type.INT:
                    raise self._err(
                        node.slice.lower, f"Slice start must be 'int', got '{start_ir.ty}'"
                    )
            if node.slice.upper is not None:
                stop_ir = self._lower_expr(node.slice.upper, cur_init)
                if stop_ir.ty != Type.INT:
                    raise self._err(
                        node.slice.upper, f"Slice stop must be 'int', got '{stop_ir.ty}'"
                    )
            return SliceExpr(value=container, start=start_ir, stop=stop_ir, ty=container.ty)

        # Indexing
        if isinstance(container.ty, ListType):
            idx = self._lower_expr(node.slice, cur_init)
            if idx.ty != Type.INT:
                raise self._err(node.slice, f"List index must be 'int', got '{idx.ty}'")
            return IndexExpr(value=container, index=idx, ty=container.ty.elem)

        if isinstance(container.ty, DictType):
            idx = self._lower_expr(node.slice, cur_init, expected_ty=container.ty.key)
            idx = self._coerce_assign(idx, container.ty.key, node.slice)
            return IndexExpr(value=container, index=idx, ty=container.ty.value)

        if isinstance(container.ty, TupleType):
            if not (
                isinstance(node.slice, ast.Constant)
                and type(node.slice.value) is int
                and 0 <= node.slice.value < len(container.ty.elems)
            ):
                raise self._err(
                    node.slice,
                    f"Tuple index must be a constant integer in 0..{len(container.ty.elems) - 1}",
                )
            idx_val = node.slice.value
            return IndexExpr(
                value=container,
                index=ConstExpr(idx_val, Type.INT),
                ty=container.ty.elems[idx_val],
            )

        if container.ty == Type.STR:
            idx = self._lower_expr(node.slice, cur_init)
            if idx.ty != Type.INT:
                raise self._err(node.slice, f"String index must be 'int', got '{idx.ty}'")
            return IndexExpr(value=container, index=idx, ty=Type.STR)

        if isinstance(container.ty, ArrayType):
            self.uses_numpy = True
            idx_ir = self._lower_array_index(node.slice, container.ty, cur_init)
            return IndexExpr(value=container, index=idx_ir, ty=container.ty.elem_py_type)

        raise self._err(node, f"Type '{container.ty}' is not subscriptable")

    def _lower_comp_iterable(
        self, iter_node: ast.expr, cur_init: set[str]
    ) -> tuple[Expr, PyrsType]:
        # Support range(...) in comprehensions by lowering to a synthetic CallExpr("__range", ...)
        if (
            isinstance(iter_node, ast.Call)
            and isinstance(iter_node.func, ast.Name)
            and iter_node.func.id == "range"
            and not iter_node.keywords
        ):
            if not (1 <= len(iter_node.args) <= 3):
                raise self._err(iter_node, "range() expects 1 to 3 arguments")
            r_args = tuple(self._lower_expr(a, cur_init) for a in iter_node.args)
            for idx, a in enumerate(r_args):
                if a.ty != Type.INT:
                    raise self._err(iter_node.args[idx], "range() arguments must be 'int'")
            return CallExpr("__range", r_args, ListType(Type.INT), is_builtin=True), Type.INT
        it = self._lower_expr(iter_node, cur_init)
        if isinstance(it.ty, (ListType, SetType)):
            return it, it.ty.elem
        if isinstance(it.ty, DictType):
            return it, it.ty.key
        raise self._err(iter_node, f"Cannot iterate over '{it.ty}' in comprehension")

    def _lower_seq_comp(
        self,
        node: ast.ListComp | ast.SetComp,
        cur_init: set[str],
        *,
        expected_ty: PyrsType | None = None,
    ) -> ListCompExpr | SetCompExpr:
        if len(node.generators) != 1:
            raise self._err(node, "Only single-generator comprehensions are supported")
        gen = node.generators[0]
        if gen.is_async or len(gen.ifs) > 1:
            raise self._err(node, "Comprehensions support at most one 'if' filter")
        if not isinstance(gen.target, ast.Name):
            raise self._err(gen.target, "Comprehension target must be a simple variable name")
        target = gen.target.id
        self._validate_ident(target, gen.target)
        it_expr, elem_ty = self._lower_comp_iterable(gen.iter, cur_init)

        prev_ty = self.var_types.get(target)
        self.var_types[target] = elem_ty
        comp_init = cur_init | {target}
        try:
            cond_ir = self._lower_bool_condition(gen.ifs[0], comp_init) if gen.ifs else None
            elt_expected = (
                expected_ty.elem if isinstance(expected_ty, (ListType, SetType)) else None
            )
            elt_ir = self._lower_expr(node.elt, comp_init, expected_ty=elt_expected)
            if elt_expected is not None:
                elt_ir = self._coerce_assign(elt_ir, elt_expected, node.elt)
        finally:
            if prev_ty is None:
                self.var_types.pop(target, None)
            else:
                self.var_types[target] = prev_ty

        if isinstance(node, ast.SetComp):
            if not elt_ir.ty.is_hashable:
                raise self._err(node.elt, f"Set element type '{elt_ir.ty}' is not hashable")
            return SetCompExpr(
                target=target,
                target_ty=elem_ty,
                iterable=it_expr,
                elt=elt_ir,
                cond=cond_ir,
                ty=SetType(elt_ir.ty),
            )
        return ListCompExpr(
            target=target,
            target_ty=elem_ty,
            iterable=it_expr,
            elt=elt_ir,
            cond=cond_ir,
            ty=ListType(elt_ir.ty),
        )

    def _lower_dict_comp(
        self,
        node: ast.DictComp,
        cur_init: set[str],
        *,
        expected_ty: PyrsType | None = None,
    ) -> DictCompExpr:
        if len(node.generators) != 1:
            raise self._err(node, "Only single-generator dict comprehensions are supported")
        gen = node.generators[0]
        if gen.is_async or len(gen.ifs) > 1:
            raise self._err(node, "Dict comprehensions support at most one 'if' filter")

        # Support `for k, v in d.items()` or `for x in xs`
        val_target: str | None = None
        val_target_ty: PyrsType | None = None
        if (
            isinstance(gen.iter, ast.Call)
            and isinstance(gen.iter.func, ast.Attribute)
            and gen.iter.func.attr == "items"
            and not gen.iter.args
        ):
            it_expr = self._lower_expr(gen.iter.func.value, cur_init)
            if not isinstance(it_expr.ty, DictType):
                raise self._err(gen.iter, "'.items()' requires a dict")
            if (
                not isinstance(gen.target, (ast.Tuple, ast.List))
                or len(gen.target.elts) != 2
                or not all(isinstance(e, ast.Name) for e in gen.target.elts)
            ):
                raise self._err(gen.target, "Expected 'k, v' target for dict.items()")
            k_node, v_node = gen.target.elts
            assert isinstance(k_node, ast.Name) and isinstance(v_node, ast.Name)
            key_target, val_target = k_node.id, v_node.id
            key_target_ty, val_target_ty = it_expr.ty.key, it_expr.ty.value
            self._validate_ident(key_target, k_node)
            self._validate_ident(val_target, v_node)
        else:
            if not isinstance(gen.target, ast.Name):
                raise self._err(gen.target, "Dict comprehension target must be a variable name")
            key_target = gen.target.id
            self._validate_ident(key_target, gen.target)
            it_expr, key_target_ty = self._lower_comp_iterable(gen.iter, cur_init)

        prev_k = self.var_types.get(key_target)
        prev_v = self.var_types.get(val_target) if val_target is not None else None
        self.var_types[key_target] = key_target_ty
        comp_init = cur_init | {key_target}
        if val_target is not None and val_target_ty is not None:
            self.var_types[val_target] = val_target_ty
            comp_init.add(val_target)
        try:
            cond_ir = self._lower_bool_condition(gen.ifs[0], comp_init) if gen.ifs else None
            exp_k = expected_ty.key if isinstance(expected_ty, DictType) else None
            exp_v = expected_ty.value if isinstance(expected_ty, DictType) else None
            k_ir = self._lower_expr(node.key, comp_init, expected_ty=exp_k)
            v_ir = self._lower_expr(node.value, comp_init, expected_ty=exp_v)
            if exp_k is not None:
                k_ir = self._coerce_assign(k_ir, exp_k, node.key)
            if exp_v is not None:
                v_ir = self._coerce_assign(v_ir, exp_v, node.value)
        finally:
            if prev_k is None:
                self.var_types.pop(key_target, None)
            else:
                self.var_types[key_target] = prev_k
            if val_target is not None:
                if prev_v is None:
                    self.var_types.pop(val_target, None)
                else:
                    self.var_types[val_target] = prev_v

        if not k_ir.ty.is_hashable:
            raise self._err(node.key, f"Dictionary key type '{k_ir.ty}' is not hashable")
        return DictCompExpr(
            key_target=key_target,
            val_target=val_target,
            key_target_ty=key_target_ty,
            val_target_ty=val_target_ty,
            iterable=it_expr,
            key_expr=k_ir,
            val_expr=v_ir,
            cond=cond_ir,
            ty=DictType(k_ir.ty, v_ir.ty),
        )

    def _lower_call(
        self,
        node: ast.Call,
        cur_init: set[str],
        *,
        expected_ty: PyrsType | None = None,
    ) -> CallExpr | MethodCallExpr | MathCallExpr | SetLitExpr | SortedCallExpr | GenReduceExpr:
        # Allow kwargs on sorted(), list.sort(), dataclass ctors, and np.zeros/ones/empty
        if node.keywords:
            is_sorted = isinstance(node.func, ast.Name) and node.func.id == "sorted"
            is_list_sort = isinstance(node.func, ast.Attribute) and node.func.attr == "sort"
            is_ctor = isinstance(node.func, ast.Name) and node.func.id in self.module_classes
            is_np_alloc = (
                isinstance(node.func, ast.Attribute)
                and isinstance(node.func.value, ast.Name)
                and node.func.value.id in self.numpy_aliases
                and node.func.attr in ("zeros", "ones", "empty", "array")
            )
            if not (is_sorted or is_list_sort or is_ctor or is_np_alloc):
                raise self._err(node, "Keyword arguments are not supported on this call")

        # Attribute calls: math.fn(), np.zeros(), ClassName.static_method(), or recv.method()
        if isinstance(node.func, ast.Attribute):
            if (
                isinstance(node.func.value, ast.Name)
                and node.func.value.id in self.numpy_aliases
                and node.func.value.id not in self.var_types
            ):
                return self._lower_numpy_call(
                    node.func.attr, node, cur_init, expected_ty=expected_ty
                )
            if (
                isinstance(node.func.value, ast.Name)
                and node.func.value.id in self.math_imports.module_aliases
                and node.func.value.id not in self.var_types
            ):
                return self._lower_math_call(node.func.attr, node.args, node, cur_init)
            if (
                isinstance(node.func.value, ast.Name)
                and node.func.value.id in self.module_classes
                and node.func.value.id not in self.var_types
            ):
                cls_meta = self.module_classes[node.func.value.id]
                msig = cls_meta.methods.get(node.func.attr)
                if msig is None or msig.kind != "staticmethod":
                    raise self._err(
                        node,
                        f"Class '{cls_meta.name}' has no @staticmethod '{node.func.attr}'",
                    )
                if len(node.args) != len(msig.params):
                    raise self._err(
                        node,
                        f"{cls_meta.name}.{msig.name}() expects {len(msig.params)} argument(s)",
                    )
                s_args = tuple(
                    self._coerce_assign(self._lower_expr(a, cur_init, expected_ty=pty), pty, a)
                    for a, (_pn, pty) in zip(node.args, msig.params, strict=True)
                )
                return StaticMethodCallExpr(
                    class_name=cls_meta.name,
                    method=msig.name,
                    args=s_args,
                    ty=msig.return_ty,
                )
            return self._lower_method_call(node, cur_init)

        if not isinstance(node.func, ast.Name):
            raise self._err(
                node,
                "Only direct function calls and supported method calls are allowed",
            )

        name = node.func.id
        if name in FORBIDDEN_CALLS:
            raise self._err(
                node,
                f"Call to '{name}()' is forbidden in py-rs for memory and execution safety",
            )

        # Dataclass construction: Point(1.0, 2.0) or Point(x=1.0, y=2.0)
        if name in self.module_classes:
            cls_meta = self.module_classes[name]
            fields = cls_meta.fields
            if len(node.args) > len(fields):
                raise self._err(
                    node,
                    f"{name}() takes at most {len(fields)} positional argument(s), "
                    f"got {len(node.args)}",
                )
            bound: dict[str, Expr] = {}
            for idx, raw_a in enumerate(node.args):
                fld = fields[idx]
                val_ir = self._lower_expr(raw_a, cur_init, expected_ty=fld.ty)
                bound[fld.name] = self._coerce_assign(val_ir, fld.ty, raw_a)
            for kw in node.keywords:
                if kw.arg is None:
                    raise self._err(kw, "**kwargs unpacking is not supported")
                fld = cls_meta.field_by_name(kw.arg)
                if fld is None:
                    raise self._err(kw, f"{name}() got unexpected keyword argument '{kw.arg}'")
                if kw.arg in bound:
                    raise self._err(kw, f"{name}() got multiple values for argument '{kw.arg}'")
                val_ir = self._lower_expr(kw.value, cur_init, expected_ty=fld.ty)
                bound[fld.name] = self._coerce_assign(val_ir, fld.ty, kw.value)
            ordered_args: list[Expr] = []
            for fld in fields:
                if fld.name in bound:
                    ordered_args.append(bound[fld.name])
                elif fld.default is not None:
                    ordered_args.append(fld.default)
                elif fld.default_factory == "list":
                    assert isinstance(fld.ty, ListType)
                    ordered_args.append(ListLitExpr(elements=(), ty=fld.ty))
                elif fld.default_factory == "dict":
                    assert isinstance(fld.ty, DictType)
                    ordered_args.append(DictLitExpr(keys=(), values=(), ty=fld.ty))
                elif fld.default_factory == "set":
                    assert isinstance(fld.ty, SetType)
                    ordered_args.append(SetLitExpr(elements=(), ty=fld.ty))
                else:
                    raise self._err(node, f"{name}() missing required argument '{fld.name}'")
            return ConstructExpr(class_name=name, args=tuple(ordered_args), ty=cls_meta.ty)

        # Direct `from math import sqrt` calls
        direct_math = self.math_imports.resolve_direct(name)
        if direct_math is not None and name not in self.module_sigs:
            return self._lower_math_call(direct_math, node.args, node, cur_init)

        # `isinstance(x, T)` / `isinstance(x, (A, B))`
        if name == "isinstance":
            if len(node.args) != 2:
                raise self._err(node, "isinstance() expects 2 arguments: isinstance(x, T)")
            val_ir = self._lower_expr(node.args[0], cur_init)
            raw_t = node.args[1]
            t_nodes = list(raw_t.elts) if isinstance(raw_t, ast.Tuple) else [raw_t]
            target_tys: list[PyrsType] = []
            for tn in t_nodes:
                if isinstance(tn, ast.Name):
                    if tn.id in TYPE_MAP and TYPE_MAP[tn.id] != Type.VOID:
                        target_tys.append(TYPE_MAP[tn.id])
                    elif tn.id in self.known_class_types:
                        target_tys.append(self.known_class_types[tn.id])
                    else:
                        raise self._err(tn, f"Unsupported isinstance() type '{tn.id}'")
                else:
                    raise self._err(tn, "isinstance() type argument must be a type name or tuple")
            return IsInstanceExpr(value=val_ir, target_tys=tuple(target_tys), ty=Type.BOOL)

        # `set()` empty set constructor
        if name == "set":
            if len(node.args) == 0:
                if isinstance(expected_ty, SetType):
                    return SetLitExpr(elements=(), ty=expected_ty)
                raise self._err(
                    node,
                    "Empty set() requires an explicit type annotation",
                    hint="Annotate the variable, e.g. 'seen: set[int] = set()'",
                )
            if len(node.args) == 1:
                arg = self._lower_expr(node.args[0], cur_init)
                if isinstance(arg.ty, ListType) and arg.ty.elem.is_hashable:
                    return CallExpr("set", (arg,), SetType(arg.ty.elem), is_builtin=True)
            raise self._err(node, "set() expects 0 arguments or 1 hashable list argument")

        # `sorted(xs, key=lambda x: ..., reverse=...)`
        if name == "sorted":
            if len(node.args) != 1:
                raise self._err(node, "sorted() expects 1 positional list argument")
            it = self._lower_expr(node.args[0], cur_init)
            if not isinstance(it.ty, ListType):
                raise self._err(node.args[0], f"sorted() expects a list, got '{it.ty}'")
            rev_ir: Expr | None = None
            key_param: str | None = None
            key_body: Expr | None = None
            for kw in node.keywords:
                if kw.arg == "reverse":
                    rev_ir = self._lower_bool_condition(kw.value, cur_init)
                elif kw.arg == "key":
                    if not isinstance(kw.value, ast.Lambda) or len(kw.value.args.args) != 1:
                        raise self._err(kw.value, "sorted(key=...) requires a 1-argument lambda")
                    key_param = kw.value.args.args[0].arg
                    self._validate_ident(key_param, kw.value)
                    prev_ty = self.var_types.get(key_param)
                    self.var_types[key_param] = it.ty.elem
                    try:
                        key_body = self._lower_expr(kw.value.body, cur_init | {key_param})
                    finally:
                        if prev_ty is None:
                            self.var_types.pop(key_param, None)
                        else:
                            self.var_types[key_param] = prev_ty
                    if key_body.ty not in (Type.INT, Type.FLOAT, Type.STR, Type.BOOL):
                        raise self._err(
                            kw.value.body,
                            f"sorted() key type '{key_body.ty}' is not orderable",
                        )
                else:
                    raise self._err(kw, f"Unsupported keyword argument '{kw.arg}' in sorted()")
            if key_body is None and it.ty.elem not in (Type.INT, Type.FLOAT, Type.STR, Type.BOOL):
                raise self._err(node, f"Cannot sort list of '{it.ty.elem}' without a key=")
            return SortedCallExpr(
                iterable=it, reverse=rev_ir, key_param=key_param, key_body=key_body, ty=it.ty
            )

        # Generator-expression reductions: any(...), all(...), sum(...)
        if (
            name in ("any", "all", "sum")
            and len(node.args) == 1
            and isinstance(node.args[0], ast.GeneratorExp)
        ):
            ge = node.args[0]
            if (
                len(ge.generators) != 1
                or ge.generators[0].is_async
                or len(ge.generators[0].ifs) > 1
            ):
                raise self._err(ge, "Generator expression supports one 'for' and at most one 'if'")
            gen = ge.generators[0]
            if not isinstance(gen.target, ast.Name):
                raise self._err(gen.target, "Generator target must be a simple variable name")
            target = gen.target.id
            self._validate_ident(target, gen.target)
            it_expr, elem_ty = self._lower_comp_iterable(gen.iter, cur_init)
            prev_ty = self.var_types.get(target)
            self.var_types[target] = elem_ty
            g_init = cur_init | {target}
            try:
                cond_ir = self._lower_bool_condition(gen.ifs[0], g_init) if gen.ifs else None
                if name in ("any", "all"):
                    elt_ir = self._lower_bool_condition(ge.elt, g_init)
                    out_ty: PyrsType = Type.BOOL
                else:
                    elt_ir = self._lower_expr(ge.elt, g_init)
                    if not elt_ir.ty.is_numeric:
                        raise self._err(
                            ge.elt, f"sum() requires numeric elements, got '{elt_ir.ty}'"
                        )
                    out_ty = elt_ir.ty
            finally:
                if prev_ty is None:
                    self.var_types.pop(target, None)
                else:
                    self.var_types[target] = prev_ty
            return GenReduceExpr(
                func=name,
                target=target,
                target_ty=elem_ty,
                iterable=it_expr,
                elt=elt_ir,
                cond=cond_ir,
                ty=out_ty,
            )

        args = tuple(self._lower_expr(a, cur_init) for a in node.args)

        # Safe built-in conversions and helpers.
        if name == "len":
            if len(args) == 1 and isinstance(args[0].ty, ClassType):
                cls_meta = self.module_classes.get(args[0].ty.name)
                if cls_meta is not None and "__len__" in cls_meta.methods:
                    return MethodCallExpr(receiver=args[0], method="__len__", args=(), ty=Type.INT)
            if len(args) != 1 or not (
                args[0].ty == Type.STR
                or isinstance(args[0].ty, (ListType, DictType, SetType, TupleType, ArrayType))
            ):
                raise self._err(
                    node,
                    "len() expects 1 argument of type str, list, set, dict, tuple, or array",
                )
            return CallExpr("len", args, Type.INT, is_builtin=True)
        if name == "int":
            if len(args) == 1 and args[0].ty in (Type.INT, Type.FLOAT, Type.BOOL, Type.STR):
                return CallExpr("int", args, Type.INT, is_builtin=True)
            if len(args) == 2 and args[0].ty == Type.STR and args[1].ty == Type.INT:
                return CallExpr("int", args, Type.INT, is_builtin=True)
            raise self._err(node, "int() expects (int|float|bool|str) or (str, base)")
        if name == "float":
            if len(args) != 1 or args[0].ty not in (Type.INT, Type.FLOAT, Type.BOOL, Type.STR):
                raise self._err(node, "float() expects 1 argument of type int, float, bool, or str")
            return CallExpr("float", args, Type.FLOAT, is_builtin=True)
        if name == "str":
            if len(args) != 1 or args[0].ty not in (Type.INT, Type.FLOAT, Type.BOOL, Type.STR):
                raise self._err(node, "str() expects 1 argument of type int, float, bool, or str")
            return CallExpr("str", args, Type.STR, is_builtin=True)
        if name == "bool":
            if len(args) != 1 or args[0].ty == Type.VOID:
                raise self._err(node, "bool() expects 1 non-None argument")
            return CallExpr("bool", args, Type.BOOL, is_builtin=True)
        if name == "abs":
            if len(args) != 1 or not args[0].ty.is_numeric:
                raise self._err(node, "abs() expects 1 numeric argument (int or float)")
            return CallExpr("abs", args, args[0].ty, is_builtin=True)
        if name == "round":
            if len(args) == 1 and args[0].ty.is_numeric:
                return CallExpr("round", args, Type.INT, is_builtin=True)
            if len(args) == 2 and args[0].ty.is_numeric and args[1].ty == Type.INT:
                return CallExpr("round", args, Type.FLOAT, is_builtin=True)
            raise self._err(node, "round() expects (num) or (num, int)")
        if name == "divmod":
            if len(args) == 2 and args[0].ty == Type.INT and args[1].ty == Type.INT:
                return CallExpr("divmod", args, TupleType((Type.INT, Type.INT)), is_builtin=True)
            raise self._err(node, "divmod() expects 2 int arguments")
        if name == "pow":
            if len(args) == 2 and args[0].ty.is_numeric and args[1].ty.is_numeric:
                out_ty = (
                    Type.INT if (args[0].ty == Type.INT and args[1].ty == Type.INT) else Type.FLOAT
                )
                return CallExpr("pow", args, out_ty, is_builtin=True)
            if (
                len(args) == 3
                and args[0].ty == Type.INT
                and args[1].ty == Type.INT
                and args[2].ty == Type.INT
            ):
                return CallExpr("pow", args, Type.INT, is_builtin=True)
            raise self._err(node, "pow() expects (num, num) or (int, int, int)")
        if name == "sum":
            if (
                len(args) == 1
                and isinstance(args[0].ty, (ListType, SetType))
                and args[0].ty.elem.is_numeric
            ):
                return CallExpr("sum", args, args[0].ty.elem, is_builtin=True)
            if (
                len(args) == 2
                and isinstance(args[0].ty, (ListType, SetType))
                and args[0].ty.elem.is_numeric
                and args[1].ty.is_numeric
            ):
                out_ty = (
                    Type.FLOAT
                    if (args[0].ty.elem == Type.FLOAT or args[1].ty == Type.FLOAT)
                    else Type.INT
                )
                return CallExpr("sum", args, out_ty, is_builtin=True)
            raise self._err(node, "sum() expects a numeric list/set and optional numeric start")
        if name in ("any", "all"):
            if (
                len(args) == 1
                and isinstance(args[0].ty, (ListType, SetType))
                and args[0].ty.elem == Type.BOOL
            ):
                return CallExpr(name, args, Type.BOOL, is_builtin=True)
            raise self._err(
                node, f"{name}() expects a list[bool], set[bool], or generator expression"
            )
        if name in ("min", "max"):
            if (
                len(args) == 1
                and isinstance(args[0].ty, (ListType, SetType))
                and args[0].ty.elem
                in (
                    Type.INT,
                    Type.FLOAT,
                    Type.STR,
                )
            ):
                return CallExpr(f"{name}_iter", args, args[0].ty.elem, is_builtin=True)
            if len(args) >= 2 and all(a.ty.is_numeric for a in args):
                out_ty = Type.INT if all(a.ty == Type.INT for a in args) else Type.FLOAT
                return CallExpr(name, args, out_ty, is_builtin=True)
            raise self._err(node, f"{name}() expects a list/set or 2+ numeric arguments")

        # Sibling or recursive function call inside the compiled module.
        if name in self.module_sigs:
            callee = self.module_sigs[name]
            if len(args) != len(callee.params):
                raise self._err(
                    node,
                    f"Function '{name}' expects {len(callee.params)} argument(s), got {len(args)}",
                )
            coerced_args: list[Expr] = []
            for idx, (arg_expr, (_param_name, param_ty)) in enumerate(
                zip(args, callee.params, strict=True)
            ):
                if arg_expr.ty == param_ty:
                    coerced_args.append(arg_expr)
                elif arg_expr.ty == Type.INT and param_ty == Type.FLOAT:
                    coerced_args.append(CallExpr("float", (arg_expr,), Type.FLOAT, is_builtin=True))
                else:
                    raise self._err(
                        node.args[idx],
                        f"Argument {idx + 1} to '{name}' expects '{param_ty}', got '{arg_expr.ty}'",
                    )
            return CallExpr(name, tuple(coerced_args), callee.return_ty, is_builtin=False)

        raise self._err(
            node,
            f"Unknown or unsupported function '{name}'",
            hint=(
                "Supported built-ins: len, int, float, bool, abs, min, max, math.*, "
                "or functions defined in the same module"
            ),
        )

    def _lower_numpy_call(
        self,
        fn_name: str,
        node: ast.Call,
        cur_init: set[str],
        *,
        expected_ty: PyrsType | None = None,
    ) -> ArrayAllocExpr:
        self.uses_numpy = True
        if fn_name in ("zeros", "ones", "empty"):
            if len(node.args) != 1:
                raise self._err(node, f"np.{fn_name}() expects 1 shape argument")
            dtype = expected_ty.dtype if isinstance(expected_ty, ArrayType) else "f64"
            for kw in node.keywords:
                if kw.arg == "dtype":
                    dtype = _parse_numpy_dtype(kw.value, self.parsed)
                else:
                    raise self._err(kw, f"Unsupported keyword '{kw.arg}' in np.{fn_name}()")
            shape_arg = node.args[0]
            if isinstance(shape_arg, ast.Tuple):
                if len(shape_arg.elts) == 1:
                    s0 = self._lower_expr(shape_arg.elts[0], cur_init)
                    if s0.ty != Type.INT:
                        raise self._err(shape_arg, "Array shape dimensions must be 'int'")
                    return ArrayAllocExpr(
                        kind=fn_name, args=(s0,), ty=ArrayType(dtype=dtype, ndim=1)
                    )
                if len(shape_arg.elts) == 2:
                    s0 = self._lower_expr(shape_arg.elts[0], cur_init)
                    s1 = self._lower_expr(shape_arg.elts[1], cur_init)
                    if s0.ty != Type.INT or s1.ty != Type.INT:
                        raise self._err(shape_arg, "2D array shape dimensions must be (int, int)")
                    return ArrayAllocExpr(
                        kind=fn_name, args=(s0, s1), ty=ArrayType(dtype=dtype, ndim=2)
                    )
                raise self._err(shape_arg, "Only 1D and 2D arrays are supported")
            s0 = self._lower_expr(shape_arg, cur_init)
            if s0.ty != Type.INT:
                raise self._err(shape_arg, "Array shape must be 'int' or '(int, int)'")
            return ArrayAllocExpr(kind=fn_name, args=(s0,), ty=ArrayType(dtype=dtype, ndim=1))

        if fn_name == "array":
            if len(node.args) != 1:
                raise self._err(node, "np.array() expects 1 list argument")
            src_list = self._lower_expr(node.args[0], cur_init)
            if not isinstance(src_list.ty, ListType) or src_list.ty.elem not in (
                Type.INT,
                Type.FLOAT,
                Type.BOOL,
            ):
                raise self._err(
                    node.args[0],
                    "np.array() expects a list of int, float, or bool",
                )
            default_dtype = {Type.FLOAT: "f64", Type.INT: "i64", Type.BOOL: "bool"}[
                src_list.ty.elem
            ]
            dtype = default_dtype
            for kw in node.keywords:
                if kw.arg == "dtype":
                    dtype = _parse_numpy_dtype(kw.value, self.parsed)
                else:
                    raise self._err(kw, f"Unsupported keyword '{kw.arg}' in np.array()")
            return ArrayAllocExpr(
                kind="from_list", args=(src_list,), ty=ArrayType(dtype=dtype, ndim=1)
            )

        raise self._err(
            node,
            f"Unsupported numpy function 'np.{fn_name}()'",
            hint="Supported numpy constructors: zeros, ones, empty, array",
        )

    def _lower_math_call(
        self,
        fn_name: str,
        raw_args: list[ast.expr],
        node: ast.AST,
        cur_init: set[str],
    ) -> MathCallExpr:
        if fn_name not in MATH_FUNCTIONS:
            raise self._err(
                node,
                f"Unsupported math function 'math.{fn_name}'",
                hint=f"Supported math functions: {', '.join(sorted(MATH_FUNCTIONS))}",
            )
        arity, ret_ty = MATH_FUNCTIONS[fn_name]
        if len(raw_args) != arity:
            raise self._err(
                node,
                f"math.{fn_name}() expects {arity} argument(s), got {len(raw_args)}",
            )
        args = tuple(self._lower_expr(a, cur_init) for a in raw_args)
        for idx, arg in enumerate(args):
            if not arg.ty.is_numeric:
                raise self._err(
                    raw_args[idx],
                    f"math.{fn_name}() argument {idx + 1} must be numeric, got '{arg.ty}'",
                )
        return MathCallExpr(name=fn_name, args=args, ty=ret_ty)

    def _lower_method_call(self, node: ast.Call, cur_init: set[str]) -> MethodCallExpr:
        assert isinstance(node.func, ast.Attribute)
        method = node.func.attr
        receiver = self._lower_expr(node.func.value, cur_init)

        # list[T] methods
        if isinstance(receiver.ty, ListType):

            def _mut_list_target() -> str:
                if isinstance(node.func.value, ast.Name):
                    return node.func.value.id
                if (
                    isinstance(node.func.value, ast.Subscript)
                    and isinstance(node.func.value.value, ast.Name)
                    and isinstance(self.var_types.get(node.func.value.value.id), ListType)
                ):
                    return node.func.value.value.id
                raise self._err(
                    node, f"list.{method}() must be called on a named list variable or xs[i]"
                )

            if method == "append":
                if len(node.args) != 1:
                    raise self._err(node, "list.append() expects exactly 1 argument")
                tname = _mut_list_target()
                arg = self._lower_expr(node.args[0], cur_init, expected_ty=receiver.ty.elem)
                arg = self._coerce_assign(arg, receiver.ty.elem, node.args[0])
                self.mutated_vars.add(tname)
                return MethodCallExpr(receiver=receiver, method="append", args=(arg,), ty=Type.VOID)
            if method == "pop":
                if len(node.args) > 1:
                    raise self._err(node, "list.pop() expects 0 or 1 int argument")
                tname = _mut_list_target()
                pop_args: tuple[Expr, ...] = ()
                if len(node.args) == 1:
                    idx_a = self._lower_expr(node.args[0], cur_init)
                    if idx_a.ty != Type.INT:
                        raise self._err(node.args[0], "list.pop() index must be 'int'")
                    pop_args = (idx_a,)
                self.mutated_vars.add(tname)
                return MethodCallExpr(
                    receiver=receiver, method="pop", args=pop_args, ty=receiver.ty.elem
                )
            if method == "extend":
                if len(node.args) != 1:
                    raise self._err(node, "list.extend() expects 1 list argument")
                if not isinstance(node.func.value, ast.Name):
                    raise self._err(node, "list.extend() must be called on a named list variable")
                arg = self._lower_expr(node.args[0], cur_init, expected_ty=receiver.ty)
                if arg.ty != receiver.ty:
                    raise self._err(
                        node.args[0], f"list.extend() expects '{receiver.ty}', got '{arg.ty}'"
                    )
                self.mutated_vars.add(node.func.value.id)
                return MethodCallExpr(receiver=receiver, method="extend", args=(arg,), ty=Type.VOID)
            if method == "insert":
                if len(node.args) != 2:
                    raise self._err(node, "list.insert() expects 2 arguments (index, value)")
                if not isinstance(node.func.value, ast.Name):
                    raise self._err(node, "list.insert() must be called on a named list variable")
                idx_a = self._lower_expr(node.args[0], cur_init)
                if idx_a.ty != Type.INT:
                    raise self._err(node.args[0], "list.insert() index must be 'int'")
                val_a = self._lower_expr(node.args[1], cur_init, expected_ty=receiver.ty.elem)
                val_a = self._coerce_assign(val_a, receiver.ty.elem, node.args[1])
                self.mutated_vars.add(node.func.value.id)
                return MethodCallExpr(
                    receiver=receiver, method="insert", args=(idx_a, val_a), ty=Type.VOID
                )
            if method == "index":
                if len(node.args) != 1:
                    raise self._err(node, "list.index() expects 1 argument")
                val_a = self._lower_expr(node.args[0], cur_init, expected_ty=receiver.ty.elem)
                val_a = self._coerce_assign(val_a, receiver.ty.elem, node.args[0])
                return MethodCallExpr(receiver=receiver, method="index", args=(val_a,), ty=Type.INT)
            if method == "count":
                if len(node.args) != 1:
                    raise self._err(node, "list.count() expects 1 argument")
                val_a = self._lower_expr(node.args[0], cur_init, expected_ty=receiver.ty.elem)
                val_a = self._coerce_assign(val_a, receiver.ty.elem, node.args[0])
                return MethodCallExpr(receiver=receiver, method="count", args=(val_a,), ty=Type.INT)
            if method == "sort":
                if len(node.args) != 0:
                    raise self._err(node, "list.sort() takes no positional arguments")
                if not isinstance(node.func.value, ast.Name):
                    raise self._err(node, "list.sort() must be called on a named list variable")
                if receiver.ty.elem not in (Type.INT, Type.FLOAT, Type.STR, Type.BOOL):
                    raise self._err(node, f"Cannot sort list of '{receiver.ty.elem}'")
                rev_args: tuple[Expr, ...] = ()
                for kw in node.keywords:
                    if kw.arg == "reverse":
                        rev_args = (self._lower_bool_condition(kw.value, cur_init),)
                    else:
                        raise self._err(kw, f"Unsupported list.sort() keyword '{kw.arg}'")
                self.mutated_vars.add(node.func.value.id)
                return MethodCallExpr(receiver=receiver, method="sort", args=rev_args, ty=Type.VOID)
            if method in ("reverse", "clear"):
                if len(node.args) != 0:
                    raise self._err(node, f"list.{method}() takes no arguments")
                if not isinstance(node.func.value, ast.Name):
                    raise self._err(
                        node, f"list.{method}() must be called on a named list variable"
                    )
                self.mutated_vars.add(node.func.value.id)
                return MethodCallExpr(receiver=receiver, method=method, args=(), ty=Type.VOID)
            if method == "copy":
                if len(node.args) != 0:
                    raise self._err(node, "list.copy() takes no arguments")
                return MethodCallExpr(receiver=receiver, method="copy", args=(), ty=receiver.ty)
            raise self._err(
                node,
                f"Unsupported list method '.{method}()'",
                hint=(
                    "Supported list methods: append, pop, extend, insert, index, count, "
                    "sort, reverse, clear, copy"
                ),
            )

        # set[T] methods
        if isinstance(receiver.ty, SetType):
            if method in ("add", "remove", "discard"):
                if len(node.args) != 1:
                    raise self._err(node, f"set.{method}() expects 1 argument")
                if not isinstance(node.func.value, ast.Name):
                    raise self._err(node, f"set.{method}() must be called on a named set variable")
                arg = self._lower_expr(node.args[0], cur_init, expected_ty=receiver.ty.elem)
                arg = self._coerce_assign(arg, receiver.ty.elem, node.args[0])
                self.mutated_vars.add(node.func.value.id)
                return MethodCallExpr(receiver=receiver, method=method, args=(arg,), ty=Type.VOID)
            if method == "clear":
                if len(node.args) != 0:
                    raise self._err(node, "set.clear() takes no arguments")
                if not isinstance(node.func.value, ast.Name):
                    raise self._err(node, "set.clear() must be called on a named set variable")
                self.mutated_vars.add(node.func.value.id)
                return MethodCallExpr(receiver=receiver, method="clear", args=(), ty=Type.VOID)
            if method == "copy":
                if len(node.args) != 0:
                    raise self._err(node, "set.copy() takes no arguments")
                return MethodCallExpr(receiver=receiver, method="copy", args=(), ty=receiver.ty)
            raise self._err(
                node,
                f"Unsupported set method '.{method}()'",
                hint="Supported set methods: add, remove, discard, clear, copy",
            )

        # str methods
        if receiver.ty == Type.STR:
            if method in ("strip", "lstrip", "rstrip", "lower", "upper"):
                if len(node.args) != 0:
                    raise self._err(node, f"str.{method}() takes no arguments in py-rs")
                return MethodCallExpr(receiver=receiver, method=method, args=(), ty=Type.STR)
            if method in ("isdigit", "isalpha", "isspace"):
                if len(node.args) != 0:
                    raise self._err(node, f"str.{method}() takes no arguments")
                return MethodCallExpr(receiver=receiver, method=method, args=(), ty=Type.BOOL)
            if method == "splitlines":
                if len(node.args) != 0:
                    raise self._err(node, "str.splitlines() takes no arguments in py-rs")
                return MethodCallExpr(
                    receiver=receiver, method="splitlines", args=(), ty=ListType(Type.STR)
                )
            if method in ("startswith", "endswith"):
                if len(node.args) != 1:
                    raise self._err(node, f"str.{method}() expects 1 str argument")
                arg = self._lower_expr(node.args[0], cur_init)
                if arg.ty != Type.STR:
                    raise self._err(node.args[0], f"str.{method}() expects 'str', got '{arg.ty}'")
                return MethodCallExpr(receiver=receiver, method=method, args=(arg,), ty=Type.BOOL)
            if method in ("find", "count"):
                if len(node.args) != 1:
                    raise self._err(node, f"str.{method}() expects 1 str argument")
                arg = self._lower_expr(node.args[0], cur_init)
                if arg.ty != Type.STR:
                    raise self._err(node.args[0], f"str.{method}() expects 'str', got '{arg.ty}'")
                return MethodCallExpr(receiver=receiver, method=method, args=(arg,), ty=Type.INT)
            if method == "replace":
                if len(node.args) != 2:
                    raise self._err(node, "str.replace() expects 2 str arguments (old, new)")
                a0 = self._lower_expr(node.args[0], cur_init)
                a1 = self._lower_expr(node.args[1], cur_init)
                if a0.ty != Type.STR or a1.ty != Type.STR:
                    raise self._err(node, "str.replace() expects str arguments")
                return MethodCallExpr(
                    receiver=receiver, method="replace", args=(a0, a1), ty=Type.STR
                )
            if method in ("zfill", "ljust", "rjust"):
                if len(node.args) != 1:
                    raise self._err(node, f"str.{method}() expects 1 int width argument")
                w = self._lower_expr(node.args[0], cur_init)
                if w.ty != Type.INT:
                    raise self._err(node.args[0], f"str.{method}() width must be 'int'")
                return MethodCallExpr(receiver=receiver, method=method, args=(w,), ty=Type.STR)
            if method == "partition":
                if len(node.args) != 1:
                    raise self._err(node, "str.partition() expects 1 str separator")
                sep = self._lower_expr(node.args[0], cur_init)
                if sep.ty != Type.STR:
                    raise self._err(node.args[0], "str.partition() separator must be 'str'")
                return MethodCallExpr(
                    receiver=receiver,
                    method="partition",
                    args=(sep,),
                    ty=TupleType((Type.STR, Type.STR, Type.STR)),
                )
            if method == "split":
                if len(node.args) == 0:
                    return MethodCallExpr(
                        receiver=receiver, method="split_whitespace", args=(), ty=ListType(Type.STR)
                    )
                if len(node.args) != 1:
                    raise self._err(node, "str.split() expects 0 or 1 str separator argument")
                arg = self._lower_expr(node.args[0], cur_init)
                if arg.ty != Type.STR:
                    raise self._err(
                        node.args[0], f"str.split() separator must be 'str', got '{arg.ty}'"
                    )
                return MethodCallExpr(
                    receiver=receiver, method="split", args=(arg,), ty=ListType(Type.STR)
                )
            if method == "join":
                if len(node.args) != 1:
                    raise self._err(node, "str.join() expects 1 list[str] argument")
                arg = self._lower_expr(node.args[0], cur_init, expected_ty=ListType(Type.STR))
                if arg.ty != ListType(Type.STR):
                    raise self._err(node.args[0], f"str.join() expects 'list[str]', got '{arg.ty}'")
                return MethodCallExpr(receiver=receiver, method="join", args=(arg,), ty=Type.STR)
            raise self._err(
                node,
                f"Unsupported str method '.{method}()'",
                hint=(
                    "Supported str methods: strip, lstrip, rstrip, lower, upper, startswith, "
                    "endswith, split, join, find, replace, count, isdigit, isalpha, isspace, "
                    "zfill, ljust, rjust, partition, splitlines"
                ),
            )

        # dict[K, V] methods
        if isinstance(receiver.ty, DictType):
            if method == "get":
                if len(node.args) == 1:
                    k = self._lower_expr(node.args[0], cur_init, expected_ty=receiver.ty.key)
                    k = self._coerce_assign(k, receiver.ty.key, node.args[0])
                    return MethodCallExpr(
                        receiver=receiver,
                        method="get_opt",
                        args=(k,),
                        ty=OptionalType(receiver.ty.value),
                    )
                if len(node.args) == 2:
                    k = self._lower_expr(node.args[0], cur_init, expected_ty=receiver.ty.key)
                    k = self._coerce_assign(k, receiver.ty.key, node.args[0])
                    d = self._lower_expr(node.args[1], cur_init, expected_ty=receiver.ty.value)
                    d = self._coerce_assign(d, receiver.ty.value, node.args[1])
                    return MethodCallExpr(
                        receiver=receiver, method="get", args=(k, d), ty=receiver.ty.value
                    )
                raise self._err(node, "dict.get() expects 1 or 2 arguments")
            if method == "keys":
                if len(node.args) != 0:
                    raise self._err(node, "dict.keys() takes no arguments")
                return MethodCallExpr(
                    receiver=receiver, method="keys", args=(), ty=ListType(receiver.ty.key)
                )
            if method == "values":
                if len(node.args) != 0:
                    raise self._err(node, "dict.values() takes no arguments")
                return MethodCallExpr(
                    receiver=receiver, method="values", args=(), ty=ListType(receiver.ty.value)
                )
            if method == "setdefault":
                if len(node.args) != 2:
                    raise self._err(node, "dict.setdefault() expects 2 arguments (key, default)")
                if not isinstance(node.func.value, ast.Name):
                    raise self._err(node, "dict.setdefault() must be called on a named dict")
                k = self._lower_expr(node.args[0], cur_init, expected_ty=receiver.ty.key)
                k = self._coerce_assign(k, receiver.ty.key, node.args[0])
                d = self._lower_expr(node.args[1], cur_init, expected_ty=receiver.ty.value)
                d = self._coerce_assign(d, receiver.ty.value, node.args[1])
                self.mutated_vars.add(node.func.value.id)
                return MethodCallExpr(
                    receiver=receiver, method="setdefault", args=(k, d), ty=receiver.ty.value
                )
            if method == "pop":
                if len(node.args) not in (1, 2):
                    raise self._err(node, "dict.pop() expects 1 or 2 arguments")
                if not isinstance(node.func.value, ast.Name):
                    raise self._err(node, "dict.pop() must be called on a named dict")
                k = self._lower_expr(node.args[0], cur_init, expected_ty=receiver.ty.key)
                k = self._coerce_assign(k, receiver.ty.key, node.args[0])
                pop_d_args: tuple[Expr, ...] = (k,)
                if len(node.args) == 2:
                    d = self._lower_expr(node.args[1], cur_init, expected_ty=receiver.ty.value)
                    d = self._coerce_assign(d, receiver.ty.value, node.args[1])
                    pop_d_args = (k, d)
                self.mutated_vars.add(node.func.value.id)
                return MethodCallExpr(
                    receiver=receiver, method="pop", args=pop_d_args, ty=receiver.ty.value
                )
            if method == "update":
                if len(node.args) != 1:
                    raise self._err(node, "dict.update() expects 1 dict argument")
                if not isinstance(node.func.value, ast.Name):
                    raise self._err(node, "dict.update() must be called on a named dict")
                other = self._lower_expr(node.args[0], cur_init, expected_ty=receiver.ty)
                if other.ty != receiver.ty:
                    raise self._err(
                        node.args[0], f"dict.update() expects '{receiver.ty}', got '{other.ty}'"
                    )
                self.mutated_vars.add(node.func.value.id)
                return MethodCallExpr(
                    receiver=receiver, method="update", args=(other,), ty=Type.VOID
                )
            if method == "clear":
                if len(node.args) != 0:
                    raise self._err(node, "dict.clear() takes no arguments")
                if not isinstance(node.func.value, ast.Name):
                    raise self._err(node, "dict.clear() must be called on a named dict")
                self.mutated_vars.add(node.func.value.id)
                return MethodCallExpr(receiver=receiver, method="clear", args=(), ty=Type.VOID)
            if method == "copy":
                if len(node.args) != 0:
                    raise self._err(node, "dict.copy() takes no arguments")
                return MethodCallExpr(receiver=receiver, method="copy", args=(), ty=receiver.ty)
            raise self._err(
                node,
                f"Unsupported dict method '.{method}()'",
                hint=(
                    "Supported dict methods: get, keys, values, setdefault, pop, update, "
                    "clear, copy, items() in for-loops"
                ),
            )

        # User-defined @dataclass instance methods
        if isinstance(receiver.ty, ClassType) and receiver.ty.name in self.module_classes:
            cls_meta = self.module_classes[receiver.ty.name]
            if method == "copy":
                if len(node.args) != 0:
                    raise self._err(node, f"{cls_meta.name}.copy() takes no arguments")
                return MethodCallExpr(receiver=receiver, method="copy", args=(), ty=receiver.ty)
            msig = cls_meta.methods.get(method)
            if msig is None or msig.kind != "instance":
                raise self._err(
                    node,
                    f"Dataclass '{cls_meta.name}' has no method '.{method}()'",
                )
            if len(node.args) != len(msig.params):
                raise self._err(
                    node,
                    f"{cls_meta.name}.{method}() expects {len(msig.params)} argument(s), "
                    f"got {len(node.args)}",
                )
            m_args = tuple(
                self._coerce_assign(self._lower_expr(a, cur_init, expected_ty=pty), pty, a)
                for a, (_pn, pty) in zip(node.args, msig.params, strict=True)
            )
            if msig.self_mut and isinstance(node.func.value, ast.Name):
                self.mutated_vars.add(node.func.value.id)
            return MethodCallExpr(receiver=receiver, method=method, args=m_args, ty=msig.return_ty)

        raise self._err(
            node,
            f"Type '{receiver.ty}' has no supported method '.{method}()'",
        )

    def _coerce_assign(self, val: Expr, target_ty: PyrsType, node: ast.AST) -> Expr:
        if val.ty == target_ty:
            return val
        if target_ty == Type.FLOAT and val.ty == Type.INT:
            return CallExpr("float", (val,), Type.FLOAT, is_builtin=True)
        if isinstance(target_ty, UnionType):
            if val.ty in target_ty.variants:
                return UnionWrapExpr(
                    value=val, variant_name=target_ty.variant_name(val.ty), ty=target_ty
                )
        if isinstance(target_ty, OptionalType):
            if val.ty == Type.VOID:
                return NoneExpr(ty=target_ty)
            if val.ty == target_ty.inner:
                return SomeExpr(value=val, ty=target_ty)
            if isinstance(target_ty.inner, UnionType) and val.ty in target_ty.inner.variants:
                wrapped = UnionWrapExpr(
                    value=val,
                    variant_name=target_ty.inner.variant_name(val.ty),
                    ty=target_ty.inner,
                )
                return SomeExpr(value=wrapped, ty=target_ty)
            if target_ty.inner == Type.FLOAT and val.ty == Type.INT:
                return SomeExpr(
                    value=CallExpr("float", (val,), Type.FLOAT, is_builtin=True), ty=target_ty
                )
        raise self._err(
            node,
            f"Type mismatch: expected '{target_ty}', got '{val.ty}'",
            hint="Variables keep one static type across a function in py-rs",
        )

    def _check_binop_types(
        self, op: BinOpKind, left: PyrsType, right: PyrsType, node: ast.AST
    ) -> PyrsType:
        if op == BinOpKind.ADD and left == Type.STR and right == Type.STR:
            return Type.STR
        if (
            isinstance(left, SetType)
            and left == right
            and op in (BinOpKind.BIT_OR, BinOpKind.BIT_AND, BinOpKind.SUB)
        ):
            return left
        if op in (
            BinOpKind.BIT_AND,
            BinOpKind.BIT_OR,
            BinOpKind.BIT_XOR,
            BinOpKind.LSHIFT,
            BinOpKind.RSHIFT,
        ):
            if left == Type.INT and right == Type.INT:
                return Type.INT
            raise self._err(
                node,
                f"Bitwise operator '{op.value}' requires 'int' operands, "
                f"got '{left}' and '{right}'",
            )
        if not (left.is_numeric and right.is_numeric):
            raise self._err(
                node,
                f"Operator '{op.value}' is not supported for '{left}' and '{right}'",
            )
        if op == BinOpKind.DIV:
            return Type.FLOAT
        if left == Type.FLOAT or right == Type.FLOAT:
            return Type.FLOAT
        return Type.INT

    def _check_cmp_types(
        self, op: CmpOpKind, left: PyrsType, right: PyrsType, node: ast.AST
    ) -> None:
        if op in (CmpOpKind.IS, CmpOpKind.IS_NOT):
            if (isinstance(left, OptionalType) and right == Type.VOID) or (
                left == Type.VOID and isinstance(right, OptionalType)
            ):
                return
            if left == Type.VOID and right == Type.VOID:
                return
            raise self._err(
                node,
                f"'{op.value}' is only supported for Optional/None checks, "
                f"got '{left}' and '{right}'",
            )
        if op in (CmpOpKind.IN, CmpOpKind.NOT_IN):
            if right == Type.STR and left == Type.STR:
                return
            if isinstance(right, ListType) and (
                left == right.elem or (left.is_numeric and right.elem.is_numeric)
            ):
                return
            if isinstance(right, SetType) and left == right.elem:
                return
            if isinstance(right, DictType) and left == right.key:
                return
            raise self._err(
                node,
                f"Operator '{op.value}' is not supported for '{left}' and '{right}'",
            )
        if left.is_numeric and right.is_numeric:
            return
        if left == right and left in (Type.BOOL, Type.STR):
            if left == Type.BOOL and op not in (CmpOpKind.EQ, CmpOpKind.NOT_EQ):
                raise self._err(node, f"Ordered comparison '{op.value}' on bool is not allowed")
            return
        if left == right and isinstance(left, ClassType):
            if op in (CmpOpKind.EQ, CmpOpKind.NOT_EQ):
                return
            cls_meta = self.module_classes.get(left.name)
            if cls_meta is not None and (cls_meta.order or "__lt__" in cls_meta.methods):
                return
            raise self._err(
                node,
                f"Ordered comparison '{op.value}' on '{left}' requires @dataclass(order=True)",
            )
        if left == right and isinstance(
            left, (ListType, TupleType, DictType, SetType, OptionalType, UnionType)
        ):
            if op in (CmpOpKind.EQ, CmpOpKind.NOT_EQ):
                return
            raise self._err(node, f"Ordered comparison '{op.value}' on '{left}' is not supported")
        raise self._err(
            node,
            f"Cannot compare '{left}' and '{right}' with '{op.value}'",
        )

    def _assigned_targets(self, stmts: list[Stmt] | tuple[Stmt, ...]) -> set[str]:
        targets: set[str] = set()
        for stmt in stmts:
            if isinstance(stmt, AssignStmt):
                targets.add(stmt.target)
            elif isinstance(stmt, (FieldAssignStmt, IndexFieldAssignStmt)):
                targets.add(stmt.target)
            elif isinstance(stmt, IndexAssignStmt):
                targets.add(stmt.target)
            elif isinstance(stmt, TupleUnpackStmt):
                targets.update(stmt.targets)
            elif isinstance(stmt, AugAssignStmt):
                targets.add(stmt.target)
            elif isinstance(stmt, IfStmt):
                targets |= self._assigned_targets(stmt.body)
                targets |= self._assigned_targets(stmt.orelse)
            elif isinstance(
                stmt,
                (
                    WhileStmt,
                    ForRangeStmt,
                    ForEachStmt,
                    ForEnumerateStmt,
                    ForZipStmt,
                    ForDictItemsStmt,
                ),
            ):
                targets |= self._assigned_targets(stmt.body)
                targets |= self._assigned_targets(stmt.orelse)
            elif isinstance(stmt, TryStmt):
                targets |= self._assigned_targets(stmt.body)
                for h in stmt.handlers:
                    targets |= self._assigned_targets(h.body)
                targets |= self._assigned_targets(stmt.orelse)
                targets |= self._assigned_targets(stmt.finalbody)
        return targets

    def _is_mutated_in_scope(self, name: str, stmts: list[Stmt] | tuple[Stmt, ...]) -> bool:
        """Check whether `name` is mutated anywhere inside `stmts` (scoped to current binding)."""
        from pyrs.frontend.moves import MUTATING_METHODS

        def expr_mutates(expr: Expr) -> bool:
            if isinstance(expr, MethodCallExpr):
                is_mut = expr.method in MUTATING_METHODS or (
                    isinstance(expr.receiver.ty, ClassType)
                    and expr.receiver.ty.name in self.module_classes
                    and self.module_classes[expr.receiver.ty.name].methods.get(expr.method)
                    is not None
                    and self.module_classes[expr.receiver.ty.name].methods[expr.method].self_mut
                )
                if is_mut:
                    if isinstance(expr.receiver, VarExpr) and expr.receiver.name == name:
                        return True
                    if (
                        isinstance(expr.receiver, IndexExpr)
                        and isinstance(expr.receiver.value, VarExpr)
                        and expr.receiver.value.name == name
                    ):
                        return True
                return expr_mutates(expr.receiver) or any(expr_mutates(a) for a in expr.args)
            if isinstance(expr, UnaryOpExpr):
                return expr_mutates(expr.operand)
            if isinstance(expr, BinOpExpr):
                return expr_mutates(expr.left) or expr_mutates(expr.right)
            if isinstance(expr, BoolOpExpr):
                return any(expr_mutates(v) for v in expr.values)
            if isinstance(expr, CompareExpr):
                return expr_mutates(expr.left) or any(expr_mutates(c) for c in expr.comparators)
            if isinstance(expr, IfExpExpr):
                return (
                    expr_mutates(expr.test) or expr_mutates(expr.body) or expr_mutates(expr.orelse)
                )
            if isinstance(expr, (CallExpr, MathCallExpr, ConstructExpr, StaticMethodCallExpr)):
                return any(expr_mutates(a) for a in expr.args)
            if isinstance(expr, (ListLitExpr, TupleLitExpr, SetLitExpr)):
                return any(expr_mutates(e) for e in expr.elements)
            if isinstance(expr, DictLitExpr):
                return any(
                    expr_mutates(k) or expr_mutates(v)
                    for k, v in zip(expr.keys, expr.values, strict=True)
                )
            if isinstance(expr, IndexExpr):
                return expr_mutates(expr.value) or expr_mutates(expr.index)
            if isinstance(expr, FieldAccessExpr):
                return expr_mutates(expr.receiver)
            if isinstance(expr, (SomeExpr, UnwrapOptExpr, UnionWrapExpr, UnionUnwrapExpr)):
                return expr_mutates(expr.value)
            return False

        for s in stmts:
            if isinstance(s, AssignStmt):
                if expr_mutates(s.value):
                    return True
                if s.target == name:
                    return True
            elif isinstance(
                s, (AugAssignStmt, FieldAssignStmt, IndexAssignStmt, IndexFieldAssignStmt)
            ):
                if s.target == name:
                    return True
                if expr_mutates(s.value):
                    return True
            elif isinstance(s, TupleUnpackStmt):
                if expr_mutates(s.value) or name in s.targets:
                    return True
            elif isinstance(s, ExprStmt):
                if expr_mutates(s.value):
                    return True
            elif isinstance(s, ReturnStmt):
                if s.value is not None and expr_mutates(s.value):
                    return True
            elif isinstance(s, IfStmt):
                if (
                    expr_mutates(s.test)
                    or self._is_mutated_in_scope(name, s.body)
                    or self._is_mutated_in_scope(name, s.orelse)
                ):
                    return True
            elif isinstance(
                s,
                (
                    WhileStmt,
                    ForRangeStmt,
                    ForEachStmt,
                    ForEnumerateStmt,
                    ForZipStmt,
                    ForDictItemsStmt,
                ),
            ):
                if self._is_mutated_in_scope(name, s.body) or self._is_mutated_in_scope(
                    name, s.orelse
                ):
                    return True
            elif isinstance(s, TryStmt):
                if (
                    self._is_mutated_in_scope(name, s.body)
                    or any(self._is_mutated_in_scope(name, h.body) for h in s.handlers)
                    or self._is_mutated_in_scope(name, s.orelse)
                    or self._is_mutated_in_scope(name, s.finalbody)
                ):
                    return True
        return False

    def _finalize_stmts(
        self,
        stmts: list[Stmt] | tuple[Stmt, ...],
        *,
        declared_so_far: set[str],
    ) -> tuple[Stmt, ...]:
        """Resolve exact `is_declaration` and `is_mut` flags for clean warning-free Rust."""
        result: list[Stmt] = []
        declared = set(declared_so_far)

        for idx, stmt in enumerate(stmts):
            rest = stmts[idx + 1 :]
            if isinstance(stmt, DeclLocalStmt):
                if stmt.name in declared:
                    continue
                declared.add(stmt.name)
                result.append(
                    DeclLocalStmt(
                        name=stmt.name,
                        ty=stmt.ty,
                        is_mut=(stmt.name in self.mutated_vars),
                    )
                )
            elif isinstance(stmt, AssignStmt):
                is_decl = stmt.target not in declared
                if is_decl:
                    declared.add(stmt.target)
                result.append(
                    AssignStmt(
                        target=stmt.target,
                        value=stmt.value,
                        target_ty=stmt.target_ty,
                        is_declaration=is_decl,
                        is_mut=self._is_mutated_in_scope(stmt.target, rest) if is_decl else False,
                    )
                )
            elif isinstance(stmt, TupleUnpackStmt):
                is_decls: list[bool] = []
                is_muts: list[bool] = []
                for t in stmt.targets:
                    is_decl = t not in declared
                    if is_decl:
                        declared.add(t)
                    is_decls.append(is_decl)
                    is_muts.append(self._is_mutated_in_scope(t, rest) if is_decl else False)
                result.append(
                    TupleUnpackStmt(
                        targets=stmt.targets,
                        target_tys=stmt.target_tys,
                        value=stmt.value,
                        is_declarations=tuple(is_decls),
                        is_muts=tuple(is_muts),
                    )
                )
            elif isinstance(stmt, IfStmt):
                new_body = self._finalize_stmts(stmt.body, declared_so_far=declared)
                new_else = self._finalize_stmts(stmt.orelse, declared_so_far=declared)
                result.append(IfStmt(test=stmt.test, body=new_body, orelse=new_else))
            elif isinstance(stmt, WhileStmt):
                new_body = self._finalize_stmts(stmt.body, declared_so_far=declared)
                new_else = self._finalize_stmts(stmt.orelse, declared_so_far=declared)
                result.append(WhileStmt(test=stmt.test, body=new_body, orelse=new_else))
            elif isinstance(stmt, ForRangeStmt):
                loop_declared = declared | {stmt.target}
                new_body = self._finalize_stmts(stmt.body, declared_so_far=loop_declared)
                new_else = self._finalize_stmts(stmt.orelse, declared_so_far=declared)
                result.append(
                    ForRangeStmt(
                        target=stmt.target,
                        start=stmt.start,
                        stop=stmt.stop,
                        step=stmt.step,
                        body=new_body,
                        is_mut=stmt.is_mut,
                        orelse=new_else,
                    )
                )
            elif isinstance(stmt, ForEachStmt):
                loop_declared = declared | {stmt.target}
                new_body = self._finalize_stmts(stmt.body, declared_so_far=loop_declared)
                new_else = self._finalize_stmts(stmt.orelse, declared_so_far=declared)
                result.append(
                    ForEachStmt(
                        target=stmt.target,
                        target_ty=stmt.target_ty,
                        iterable=stmt.iterable,
                        body=new_body,
                        is_mut=stmt.is_mut,
                        reversed_iter=stmt.reversed_iter,
                        orelse=new_else,
                    )
                )
            elif isinstance(stmt, ForEnumerateStmt):
                loop_declared = declared | {stmt.idx_target, stmt.val_target}
                new_body = self._finalize_stmts(stmt.body, declared_so_far=loop_declared)
                new_else = self._finalize_stmts(stmt.orelse, declared_so_far=declared)
                result.append(
                    ForEnumerateStmt(
                        idx_target=stmt.idx_target,
                        val_target=stmt.val_target,
                        val_ty=stmt.val_ty,
                        iterable=stmt.iterable,
                        start=stmt.start,
                        body=new_body,
                        idx_is_mut=stmt.idx_is_mut,
                        val_is_mut=stmt.val_is_mut,
                        orelse=new_else,
                    )
                )
            elif isinstance(stmt, ForZipStmt):
                loop_declared = declared | set(stmt.targets)
                new_body = self._finalize_stmts(stmt.body, declared_so_far=loop_declared)
                new_else = self._finalize_stmts(stmt.orelse, declared_so_far=declared)
                result.append(
                    ForZipStmt(
                        targets=stmt.targets,
                        target_tys=stmt.target_tys,
                        iterables=stmt.iterables,
                        body=new_body,
                        is_muts=stmt.is_muts,
                        orelse=new_else,
                    )
                )
            elif isinstance(stmt, ForDictItemsStmt):
                loop_declared = declared | {stmt.key_target, stmt.val_target}
                new_body = self._finalize_stmts(stmt.body, declared_so_far=loop_declared)
                new_else = self._finalize_stmts(stmt.orelse, declared_so_far=declared)
                result.append(
                    ForDictItemsStmt(
                        key_target=stmt.key_target,
                        val_target=stmt.val_target,
                        key_ty=stmt.key_ty,
                        val_ty=stmt.val_ty,
                        dict_expr=stmt.dict_expr,
                        body=new_body,
                        key_is_mut=stmt.key_is_mut,
                        val_is_mut=stmt.val_is_mut,
                        orelse=new_else,
                    )
                )
            elif isinstance(stmt, TryStmt):
                new_body = self._finalize_stmts(stmt.body, declared_so_far=declared)
                new_handlers = tuple(
                    ExceptHandlerIR(
                        exc_names=h.exc_names,
                        bind_name=h.bind_name,
                        body=self._finalize_stmts(
                            h.body,
                            declared_so_far=(
                                declared | {h.bind_name} if h.bind_name is not None else declared
                            ),
                        ),
                    )
                    for h in stmt.handlers
                )
                new_orelse = self._finalize_stmts(stmt.orelse, declared_so_far=declared)
                new_final = self._finalize_stmts(stmt.finalbody, declared_so_far=declared)
                result.append(
                    TryStmt(
                        body=new_body,
                        handlers=new_handlers,
                        orelse=new_orelse,
                        finalbody=new_final,
                    )
                )
            else:
                result.append(stmt)

        return tuple(result)


def _extract_signature(
    func: ast.FunctionDef,
    parsed: ParsedSource,
    known_classes: dict[str, ClassType] | None = None,
) -> FuncSig:
    def err(node: ast.AST, msg: str, hint: str | None = None) -> PyrsCompileError:
        return _make_compile_error(parsed, node, msg, hint=hint)

    if func.name in FORBIDDEN_IDENTS:
        raise err(func, f"Function name '{func.name}' is reserved in Rust")

    args = func.args
    if args.vararg or args.kwarg or args.kwonlyargs or args.posonlyargs or args.defaults:
        raise err(
            func,
            f"Function '{func.name}' uses unsupported parameter features "
            "(*args, **kwargs, defaults, or positional-only)",
            hint="Use plain positional typed parameters",
        )

    params: list[tuple[str, PyrsType]] = []
    for arg in args.args:
        if arg.arg in FORBIDDEN_IDENTS:
            raise err(arg, f"Parameter name '{arg.arg}' is reserved in Rust")
        if arg.annotation is None:
            raise err(
                arg,
                f"Parameter '{arg.arg}' in '{func.name}' is missing a type annotation",
                hint=f"Add a type annotation such as '{arg.arg}: int'",
            )
        ty = _parse_type_annotation(
            arg.annotation,
            parsed=parsed,
            fallback_node=arg,
            allow_none=False,
            known_classes=known_classes,
        )
        params.append((arg.arg, ty))

    if func.returns is None:
        raise err(
            func,
            f"Function '{func.name}' is missing a return type annotation",
            hint="Add a return annotation such as '-> int' or '-> None'",
        )
    ret_ty = _parse_type_annotation(
        func.returns,
        parsed=parsed,
        fallback_node=func,
        allow_none=True,
        known_classes=known_classes,
    )
    return FuncSig(name=func.name, params=tuple(params), return_ty=ret_ty)


ALLOWED_DUNDERS = frozenset({"__eq__", "__lt__", "__repr__", "__len__"})


def _parse_dataclass_decorator(
    node: ast.ClassDef, parsed: ParsedSource
) -> tuple[bool, bool] | None:
    """If `node` is decorated with `@dataclass(...)`, return (frozen, order); else None."""
    for dec in node.decorator_list:
        if isinstance(dec, ast.Name) and dec.id == "dataclass":
            return (False, False)
        if isinstance(dec, ast.Attribute) and dec.attr == "dataclass":
            return (False, False)
        if isinstance(dec, ast.Call):
            fn = dec.func
            is_dc = (isinstance(fn, ast.Name) and fn.id == "dataclass") or (
                isinstance(fn, ast.Attribute) and fn.attr == "dataclass"
            )
            if is_dc:
                frozen = False
                order = False
                for kw in dec.keywords:
                    if (
                        kw.arg == "frozen"
                        and isinstance(kw.value, ast.Constant)
                        and isinstance(kw.value.value, bool)
                    ):
                        frozen = kw.value.value
                    elif (
                        kw.arg == "order"
                        and isinstance(kw.value, ast.Constant)
                        and isinstance(kw.value.value, bool)
                    ):
                        order = kw.value.value
                    elif kw.arg == "slots":
                        raise _make_compile_error(
                            parsed, kw, "@dataclass(slots=...) is not supported in py-rs"
                        )
                    else:
                        raise _make_compile_error(
                            parsed, kw, f"Unsupported @dataclass option '{kw.arg}'"
                        )
                return (frozen, order)
    return None


def _parse_field_default(
    val_node: ast.expr,
    fty: PyrsType,
    parsed: ParsedSource,
) -> tuple[Expr | None, str | None]:
    """Parse an immutable field default or `field(default_factory=...)`."""
    if isinstance(val_node, ast.Call):
        fn = val_node.func
        is_field = (isinstance(fn, ast.Name) and fn.id == "field") or (
            isinstance(fn, ast.Attribute) and fn.attr == "field"
        )
        if is_field:
            for kw in val_node.keywords:
                if kw.arg == "default_factory" and isinstance(kw.value, ast.Name):
                    fac = kw.value.id
                    if fac == "list" and isinstance(fty, ListType):
                        return None, "list"
                    if fac == "dict" and isinstance(fty, DictType):
                        return None, "dict"
                    if fac == "set" and isinstance(fty, SetType):
                        return None, "set"
                    raise _make_compile_error(
                        parsed,
                        kw,
                        f"default_factory={fac} does not match field type '{fty}'",
                    )
            raise _make_compile_error(
                parsed,
                val_node,
                "field() only supports default_factory=list|dict|set in py-rs",
            )
    neg = False
    inner = val_node
    if isinstance(inner, ast.UnaryOp) and isinstance(inner.op, ast.USub):
        neg = True
        inner = inner.operand
    if isinstance(inner, ast.Constant):
        v = inner.value
        if v is None and isinstance(fty, OptionalType):
            return NoneExpr(ty=fty), None
        if isinstance(v, bool) and fty == Type.BOOL and not neg:
            return ConstExpr(v, Type.BOOL), None
        if isinstance(v, int) and not isinstance(v, bool):
            iv = -v if neg else v
            if fty == Type.INT:
                return ConstExpr(iv, Type.INT), None
            if fty == Type.FLOAT:
                return ConstExpr(float(iv), Type.FLOAT), None
            if isinstance(fty, OptionalType) and fty.inner == Type.INT:
                return SomeExpr(ConstExpr(iv, Type.INT), fty), None
        if isinstance(v, float):
            fv = -v if neg else v
            if fty == Type.FLOAT:
                return ConstExpr(fv, Type.FLOAT), None
            if isinstance(fty, OptionalType) and fty.inner == Type.FLOAT:
                return SomeExpr(ConstExpr(fv, Type.FLOAT), fty), None
        if isinstance(v, str) and not neg:
            if fty == Type.STR:
                return ConstExpr(v, Type.STR), None
            if isinstance(fty, OptionalType) and fty.inner == Type.STR:
                return SomeExpr(ConstExpr(v, Type.STR), fty), None
    raise _make_compile_error(
        parsed,
        val_node,
        f"Dataclass field default must be an immutable literal matching '{fty}' or "
        "field(default_factory=...)",
    )


def _method_mutates_self(func: ast.FunctionDef) -> bool:
    """Quick AST scan to determine if an instance method mutates `self`."""
    for node in ast.walk(func):
        if isinstance(node, ast.Assign):
            for t in node.targets:
                if (
                    isinstance(t, ast.Attribute)
                    and isinstance(t.value, ast.Name)
                    and t.value.id == "self"
                ):
                    return True
        if isinstance(node, ast.AugAssign):
            if (
                isinstance(node.target, ast.Attribute)
                and isinstance(node.target.value, ast.Name)
                and node.target.value.id == "self"
            ):
                return True
    return False


def lower_module(
    parsed: ParsedSource,
    *,
    module_name: str,
    checked_overflow: bool = True,
) -> ModuleIR:
    """Validate, type-check, and lower all functions in a parsed Python module."""
    func_nodes: list[ast.FunctionDef] = []
    dataclass_nodes: list[tuple[ast.ClassDef, bool, bool]] = []
    module_consts: dict[str, ConstDeclIR] = {}
    module_exceptions: dict[str, CustomExceptionIR] = {}
    math_aliases: set[str] = {"math"}
    math_direct: dict[str, str] = {}
    numpy_aliases: set[str] = {"np", "numpy"}

    for node in parsed.module.body:
        if isinstance(node, ast.FunctionDef):
            func_nodes.append(node)
        elif isinstance(node, ast.Import) and any(a.name == "numpy" for a in node.names):
            for alias in node.names:
                if alias.name == "numpy":
                    numpy_aliases.add(alias.asname or "numpy")
                elif alias.name == "math":
                    math_aliases.add(alias.asname or "math")
        elif isinstance(node, ast.ClassDef):
            dc_opts = _parse_dataclass_decorator(node, parsed)
            if dc_opts is not None:
                if node.bases:
                    raise _make_compile_error(
                        parsed,
                        node,
                        f"Dataclass '{node.name}' inheritance is not supported in py-rs",
                        hint="Use composition (nested dataclass fields) instead of inheritance",
                    )
                if node.keywords:
                    raise _make_compile_error(
                        parsed, node, f"Metaclasses on '{node.name}' are not supported in py-rs"
                    )
                dataclass_nodes.append((node, dc_opts[0], dc_opts[1]))
            elif not node.decorator_list and len(node.bases) == 1:
                base_node = node.bases[0]
                if isinstance(base_node, ast.Name) and (
                    base_node.id in BUILTIN_EXCEPTIONS or base_node.id in module_exceptions
                ):
                    if not all(isinstance(s, ast.Pass) or _is_docstring_stmt(s) for s in node.body):
                        raise _make_compile_error(
                            parsed,
                            node,
                            f"Custom exception '{node.name}' body may only contain "
                            "'pass' or a docstring",
                        )
                    if node.name in module_exceptions or node.name in BUILTIN_EXCEPTIONS:
                        raise _make_compile_error(
                            parsed, node, f"Duplicate exception definition '{node.name}'"
                        )
                    exc_id = len(module_exceptions) + 1
                    module_exceptions[node.name] = CustomExceptionIR(
                        name=node.name, base=base_node.id, exc_id=exc_id
                    )
                else:
                    raise _make_compile_error(
                        parsed,
                        node,
                        f"Unsupported class '{node.name}'",
                        hint=(
                            "Use @dataclass for structs or inherit from a built-in exception class"
                        ),
                    )
            else:
                raise _make_compile_error(
                    parsed,
                    node,
                    f"Unsupported class '{node.name}'",
                    hint="Use @dataclass for structs or inherit from a built-in exception class",
                )
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            # Module-level Final constant: `N: Final = 1024` or `N: Final[int] = 1024`
            ann = node.annotation
            is_final = (isinstance(ann, ast.Name) and ann.id == "Final") or (
                isinstance(ann, ast.Subscript)
                and isinstance(ann.value, ast.Name)
                and ann.value.id == "Final"
            )
            if not is_final or node.value is None:
                raise _make_compile_error(
                    parsed,
                    node,
                    "Module-level variables must be annotated with Final and initialized",
                    hint="Example: LIMIT: Final = 1024",
                )
            cname = node.target.id
            if cname in FORBIDDEN_IDENTS:
                raise _make_compile_error(parsed, node, f"Constant name '{cname}' is reserved")
            val_node = node.value
            neg = False
            if isinstance(val_node, ast.UnaryOp) and isinstance(val_node.op, ast.USub):
                neg = True
                val_node = val_node.operand
            if not isinstance(val_node, ast.Constant) or val_node.value is None:
                raise _make_compile_error(
                    parsed, node.value, "Final constant must be a literal (int, float, bool, str)"
                )
            raw_v = val_node.value
            if isinstance(raw_v, bool):
                if neg:
                    raise _make_compile_error(parsed, node.value, "Cannot negate bool constant")
                cty, cval = Type.BOOL, ConstExpr(raw_v, Type.BOOL)
            elif isinstance(raw_v, int):
                iv = -raw_v if neg else raw_v
                cty, cval = Type.INT, ConstExpr(iv, Type.INT)
            elif isinstance(raw_v, float):
                fv = -raw_v if neg else raw_v
                cty, cval = Type.FLOAT, ConstExpr(fv, Type.FLOAT)
            elif isinstance(raw_v, str):
                if neg:
                    raise _make_compile_error(parsed, node.value, "Cannot negate str constant")
                cty, cval = Type.STR, ConstExpr(raw_v, Type.STR)
            else:
                raise _make_compile_error(parsed, node.value, "Unsupported Final constant type")
            if isinstance(ann, ast.Subscript):
                explicit_ty = _parse_type_annotation(
                    ann.slice, parsed=parsed, fallback_node=ann, allow_none=False
                )
                if explicit_ty == Type.FLOAT and cty == Type.INT:
                    cty = Type.FLOAT
                    cval = ConstExpr(float(cval.value), Type.FLOAT)  # type: ignore[arg-type]
                elif explicit_ty != cty:
                    raise _make_compile_error(
                        parsed,
                        node,
                        f"Final constant '{cname}' declared '{explicit_ty}' but got '{cty}'",
                    )
            module_consts[cname] = ConstDeclIR(name=cname, ty=cty, value=cval)
        elif isinstance(node, ast.Import) and all(
            a.name in ("math", "pyrs", "typing") for a in node.names
        ):
            for alias in node.names:
                if alias.name == "math":
                    math_aliases.add(alias.asname or "math")
        elif isinstance(node, ast.ImportFrom) and node.module == "math":
            for alias in node.names:
                if alias.name not in MATH_FUNCTIONS and alias.name not in MATH_CONSTANTS:
                    raise _make_compile_error(
                        parsed,
                        node,
                        f"Unsupported math import '{alias.name}'",
                        hint=(
                            "Supported math symbols: "
                            f"{', '.join(sorted(set(MATH_FUNCTIONS) | MATH_CONSTANTS))}"
                        ),
                    )
                math_direct[alias.asname or alias.name] = alias.name
        elif _is_ignored_top_level(node):
            continue
        else:
            raise _make_compile_error(
                parsed,
                node,
                f"Unsupported top-level statement '{type(node).__name__}' in py-rs module",
                hint="Define typed functions at module top level",
            )

    if not func_nodes and not dataclass_nodes:
        raise _make_compile_error(
            parsed,
            None,
            "No functions or dataclasses found to compile",
            hint="Add at least one typed 'def' function or '@dataclass' class",
        )

    # Pass 1: register @dataclass names so they can be referenced in annotations
    known_classes: dict[str, ClassType] = {}
    for cls_node, frozen, _order in dataclass_nodes:
        if cls_node.name in known_classes or cls_node.name in FORBIDDEN_IDENTS:
            raise _make_compile_error(
                parsed, cls_node, f"Invalid or duplicate class name '{cls_node.name}'"
            )
        known_classes[cls_node.name] = ClassType(name=cls_node.name, frozen=frozen)

    # Pass 2: parse dataclass fields and method signatures
    module_classes: dict[str, ClassMeta] = {}
    cls_method_nodes: dict[str, list[tuple[ast.FunctionDef, MethodSig]]] = {}
    for cls_node, frozen, order in dataclass_nodes:
        fields_list: list[FieldIR] = []
        methods_map: dict[str, MethodSig] = {}
        method_defs: list[tuple[ast.FunctionDef, MethodSig]] = []
        for item in cls_node.body:
            if _is_docstring_stmt(item) or isinstance(item, ast.Pass):
                continue
            if isinstance(item, ast.AnnAssign) and isinstance(item.target, ast.Name):
                fname = item.target.id
                if fname == "__slots__":
                    raise _make_compile_error(parsed, item, "__slots__ is not supported in py-rs")
                if fname in FORBIDDEN_IDENTS:
                    raise _make_compile_error(parsed, item, f"Field name '{fname}' is reserved")
                fty = _parse_type_annotation(
                    item.annotation,
                    parsed=parsed,
                    fallback_node=item,
                    allow_none=False,
                    known_classes=known_classes,
                )
                is_boxed = (
                    isinstance(fty, OptionalType) and fty.inner == known_classes[cls_node.name]
                )
                default_ir: Expr | None = None
                default_fac: str | None = None
                if item.value is not None:
                    default_ir, default_fac = _parse_field_default(item.value, fty, parsed)
                fields_list.append(
                    FieldIR(
                        name=fname,
                        ty=fty,
                        default=default_ir,
                        default_factory=default_fac,
                        is_boxed=is_boxed,
                    )
                )
            elif isinstance(item, ast.FunctionDef):
                if (
                    item.name.startswith("__")
                    and item.name.endswith("__")
                    and item.name not in ALLOWED_DUNDERS
                ):
                    raise _make_compile_error(
                        parsed,
                        item,
                        f"Dunder method '{item.name}' is not supported on @dataclass",
                        hint=f"Supported dunders: {', '.join(sorted(ALLOWED_DUNDERS))}",
                    )
                kind = "instance"
                for dec in item.decorator_list:
                    if isinstance(dec, ast.Name) and dec.id == "staticmethod":
                        kind = "staticmethod"
                    elif isinstance(dec, ast.Name) and dec.id == "property":
                        kind = "property"
                    else:
                        raise _make_compile_error(
                            parsed, dec, "Unsupported method decorator on @dataclass"
                        )
                raw_args = item.args.args
                if kind in ("instance", "property"):
                    if not raw_args or raw_args[0].arg != "self":
                        raise _make_compile_error(
                            parsed, item, f"Method '{item.name}' must take 'self' as first param"
                        )
                    m_params_raw = raw_args[1:]
                else:
                    m_params_raw = raw_args
                m_params: list[tuple[str, PyrsType]] = []
                for a in m_params_raw:
                    if a.arg in FORBIDDEN_IDENTS:
                        raise _make_compile_error(parsed, a, f"Parameter '{a.arg}' is reserved")
                    pty = _parse_type_annotation(
                        a.annotation,
                        parsed=parsed,
                        fallback_node=a,
                        allow_none=False,
                        known_classes=known_classes,
                    )
                    m_params.append((a.arg, pty))
                if item.returns is None:
                    raise _make_compile_error(
                        parsed, item, f"Method '{item.name}' is missing a return type annotation"
                    )
                ret_ty = _parse_type_annotation(
                    item.returns,
                    parsed=parsed,
                    fallback_node=item,
                    allow_none=True,
                    known_classes=known_classes,
                )
                s_mut = _method_mutates_self(item) if kind == "instance" else False
                msig = MethodSig(
                    name=item.name,
                    params=tuple(m_params),
                    return_ty=ret_ty,
                    kind=kind,
                    self_mut=s_mut,
                )
                methods_map[item.name] = msig
                method_defs.append((item, msig))
            elif isinstance(item, ast.Assign):
                if any(isinstance(t, ast.Name) and t.id == "__slots__" for t in item.targets):
                    raise _make_compile_error(parsed, item, "__slots__ is not supported in py-rs")
                raise _make_compile_error(
                    parsed, item, "All @dataclass fields must have type annotations"
                )
            else:
                raise _make_compile_error(
                    parsed, item, f"Unsupported statement '{type(item).__name__}' in @dataclass"
                )
        module_classes[cls_node.name] = ClassMeta(
            name=cls_node.name,
            ty=known_classes[cls_node.name],
            fields=tuple(fields_list),
            methods=methods_map,
            frozen=frozen,
            order=order,
        )
        cls_method_nodes[cls_node.name] = method_defs

    sigs: dict[str, FuncSig] = {}
    for func in func_nodes:
        if func.name in sigs:
            raise _make_compile_error(parsed, func, f"Duplicate function definition '{func.name}'")
        sigs[func.name] = _extract_signature(func, parsed, known_classes=known_classes)

    math_imports = MathImports(
        module_aliases=frozenset(math_aliases),
        direct_symbols=math_direct or None,
    )

    # Pass 3: lower dataclass methods
    lowered_classes: list[ClassIR] = []
    for cls_node, frozen, order in dataclass_nodes:
        cmeta = module_classes[cls_node.name]
        lowered_methods: list[MethodIR] = []
        for m_node, msig in cls_method_nodes[cls_node.name]:
            if msig.kind in ("instance", "property"):
                full_sig = FuncSig(
                    name=msig.name,
                    params=(("self", cmeta.ty), *msig.params),
                    return_ty=msig.return_ty,
                )
            else:
                full_sig = FuncSig(name=msig.name, params=msig.params, return_ty=msig.return_ty)
            lowerer = _FunctionLowerer(
                func=m_node,
                sig=full_sig,
                module_sigs=sigs,
                parsed=parsed,
                checked_overflow=checked_overflow,
                math_imports=math_imports,
                module_consts=module_consts,
                module_exceptions=module_exceptions,
                module_classes=module_classes,
                allow_self_param=(msig.kind in ("instance", "property")),
            )
            fn_ir = lowerer.lower()
            actual_self_mut = "self" in lowerer.mutated_vars
            if actual_self_mut and frozen:
                raise _make_compile_error(
                    parsed,
                    m_node,
                    f"Method '{msig.name}' cannot mutate 'self' on frozen dataclass '{cmeta.name}'",
                )
            m_params_ir = (
                fn_ir.params[1:] if msig.kind in ("instance", "property") else fn_ir.params
            )
            lowered_methods.append(
                MethodIR(
                    name=msig.name,
                    params=m_params_ir,
                    return_ty=msig.return_ty,
                    body=fn_ir.body,
                    kind=msig.kind,
                    self_mut=actual_self_mut,
                    checked_overflow=checked_overflow,
                )
            )
        lowered_classes.append(
            ClassIR(
                name=cmeta.name,
                fields=cmeta.fields,
                methods=tuple(lowered_methods),
                frozen=frozen,
                order=order,
            )
        )

    lowered_func_list: list[FunctionIR] = []
    module_uses_numpy = False
    for func in func_nodes:
        fl = _FunctionLowerer(
            func=func,
            sig=sigs[func.name],
            module_sigs=sigs,
            parsed=parsed,
            checked_overflow=checked_overflow,
            math_imports=math_imports,
            module_consts=module_consts,
            module_exceptions=module_exceptions,
            module_classes=module_classes,
            numpy_aliases=frozenset(numpy_aliases),
        )
        lowered_func_list.append(fl.lower())
        if fl.uses_numpy:
            module_uses_numpy = True
    module_ir = ModuleIR(
        name=module_name,
        functions=tuple(lowered_func_list),
        constants=tuple(module_consts.values()),
        exceptions=tuple(module_exceptions.values()),
        classes=tuple(lowered_classes),
        uses_numpy=module_uses_numpy,
        source_filename=parsed.filename,
    )
    return analyze_moves_and_borrows(module_ir, parsed)
