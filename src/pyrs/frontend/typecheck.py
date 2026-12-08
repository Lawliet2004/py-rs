"""AST validation, static type checking, definite assignment, and IR lowering."""

from __future__ import annotations

import ast
from dataclasses import dataclass

from pyrs.errors import PyrsCompileError
from pyrs.frontend.parser import ParsedSource
from pyrs.ir import (
    AssignStmt,
    AugAssignStmt,
    BinOpExpr,
    BinOpKind,
    BoolOpExpr,
    BoolOpKind,
    BreakStmt,
    CallExpr,
    CmpOpKind,
    CompareExpr,
    ConstExpr,
    ContinueStmt,
    DeclLocalStmt,
    DictLitExpr,
    DictType,
    Expr,
    ExprStmt,
    ForDictItemsStmt,
    ForEachStmt,
    ForRangeStmt,
    FunctionIR,
    IfExpExpr,
    IfStmt,
    IndexAssignStmt,
    IndexExpr,
    ListLitExpr,
    ListType,
    MathCallExpr,
    MathConstExpr,
    MethodCallExpr,
    ModuleIR,
    ParamIR,
    PassStmt,
    PyrsType,
    ReturnStmt,
    SliceExpr,
    Stmt,
    TupleLitExpr,
    TupleType,
    TupleUnpackStmt,
    Type,
    UnaryOpExpr,
    UnaryOpKind,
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
}


@dataclass(frozen=True)
class FuncSig:
    name: str
    params: tuple[tuple[str, PyrsType], ...]
    return_ty: PyrsType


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


def _parse_type_annotation(
    node: ast.expr | None,
    *,
    parsed: ParsedSource,
    fallback_node: ast.AST,
    allow_none: bool = False,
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
                expr_ast, parsed=parsed, fallback_node=node, allow_none=allow_none
            )

    if isinstance(node, ast.Name) and node.id in TYPE_MAP:
        ty = TYPE_MAP[node.id]
        if ty == Type.VOID and not allow_none:
            raise _make_compile_error(
                parsed, node, "Variables and parameters cannot have type None"
            )
        return ty

    if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name):
        container = node.value.id
        if container == "list":
            elem_ty = _parse_type_annotation(
                node.slice, parsed=parsed, fallback_node=node, allow_none=False
            )
            return ListType(elem_ty)
        if container == "tuple":
            if isinstance(node.slice, ast.Tuple):
                if not node.slice.elts:
                    raise _make_compile_error(
                        parsed, node, "Empty tuple type 'tuple[()]' is not supported"
                    )
                elems = tuple(
                    _parse_type_annotation(e, parsed=parsed, fallback_node=e, allow_none=False)
                    for e in node.slice.elts
                )
                return TupleType(elems)
            single = _parse_type_annotation(
                node.slice, parsed=parsed, fallback_node=node, allow_none=False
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
        return stmt.module in ("__future__", "pyrs", "typing")
    if isinstance(stmt, ast.Import):
        return all(alias.name in ("pyrs", "typing") for alias in stmt.names)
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
    ) -> None:
        self.func = func
        self.sig = sig
        self.module_sigs = module_sigs
        self.parsed = parsed
        self.checked_overflow = checked_overflow
        self.math_imports = math_imports

        # Function-wide symbol table: name -> PyrsType
        self.var_types: dict[str, PyrsType] = {name: ty for name, ty in sig.params}
        self.param_names: set[str] = {name for name, _ in sig.params}
        self.mutated_vars: set[str] = set()
        self.hoisted_vars: set[str] = set()
        self._loop_depth = 0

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
            node, parsed=self.parsed, fallback_node=self.func, allow_none=allow_none
        )

    def _validate_ident(self, name: str, node: ast.AST) -> None:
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
        if val.ty == Type.VOID:
            raise self._err(node, f"Cannot assign None/void expression to variable '{target}'")

        if target in self.var_types:
            existing_ty = self.var_types[target]
            val = self._coerce_assign(val, existing_ty, node)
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

    def _lower_aug_assign(self, node: ast.AugAssign, cur_init: set[str]) -> AugAssignStmt:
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

    def _lower_if(
        self,
        node: ast.If,
        cur_init: set[str],
        cur_declared: set[str],
        in_nested_branch: bool,
    ) -> tuple[list[Stmt], set[str], bool]:
        test = self._lower_bool_condition(node.test, cur_init)

        body_stmts, body_init, body_returns = self._lower_block(
            node.body,
            init_vars=cur_init,
            declared_in_scope=cur_declared,
            in_nested_branch=True,
        )
        else_stmts, else_init, else_returns = self._lower_block(
            node.orelse,
            init_vars=cur_init,
            declared_in_scope=cur_declared,
            in_nested_branch=True,
        )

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
        if node.orelse:
            raise self._err(node, "'while ... else' is not supported")
        test = self._lower_bool_condition(node.test, cur_init)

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

        for name in self._assigned_targets(body_stmts):
            if name in cur_declared:
                self.mutated_vars.add(name)

        return WhileStmt(test=test, body=tuple(body_stmts))

    def _lower_for(
        self,
        node: ast.For,
        cur_init: set[str],
        cur_declared: set[str],
    ) -> ForRangeStmt | ForEachStmt | ForDictItemsStmt:
        if node.orelse:
            raise self._err(node, "'for ... else' is not supported")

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
                start_ir: Expr = ConstExpr(0, Type.INT)
                stop_ir = lowered_args[0]
                step_ir: Expr | None = None
            elif len(lowered_args) == 2:
                start_ir, stop_ir = lowered_args
                step_ir = None
            else:
                start_ir, stop_ir, step_ir = lowered_args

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
                start=start_ir,
                stop=stop_ir,
                step=step_ir,
                body=tuple(body_stmts),
                is_mut=(target in assigned_in_body),
            )

        # 3. `for x in xs:` (list or dict keys)
        iterable = self._lower_expr(node.iter, cur_init)
        if isinstance(iterable.ty, ListType):
            elem_ty = iterable.ty.elem
        elif isinstance(iterable.ty, DictType):
            elem_ty = iterable.ty.key
        else:
            raise self._err(
                node.iter,
                f"Cannot iterate over type '{iterable.ty}'",
                hint="Supported iterables: range(...), list[T], dict[K, V], and dict.items()",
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
        )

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
        if expr.ty == Type.STR or isinstance(expr.ty, (ListType, DictType)):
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
                return VarExpr(name=name, ty=self.var_types[name])
            if name in self.var_types:
                raise self._err(
                    node,
                    f"Variable '{name}' may be uninitialized when read here",
                    hint=f"Initialize '{name}' before the branch or loop",
                )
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
            return self._lower_call(node, cur_init)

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

        raise self._err(node, f"Type '{container.ty}' is not subscriptable")

    def _lower_call(
        self, node: ast.Call, cur_init: set[str]
    ) -> CallExpr | MethodCallExpr | MathCallExpr:
        if node.keywords:
            raise self._err(node, "Keyword arguments are not supported yet")

        # Attribute calls: math.fn(...) or receiver.method(...)
        if isinstance(node.func, ast.Attribute):
            # math.fn(...)
            if (
                isinstance(node.func.value, ast.Name)
                and node.func.value.id in self.math_imports.module_aliases
                and node.func.value.id not in self.var_types
            ):
                return self._lower_math_call(node.func.attr, node.args, node, cur_init)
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

        # Direct `from math import sqrt` calls
        direct_math = self.math_imports.resolve_direct(name)
        if direct_math is not None and name not in self.module_sigs:
            return self._lower_math_call(direct_math, node.args, node, cur_init)

        args = tuple(self._lower_expr(a, cur_init) for a in node.args)

        # Safe built-in conversions and helpers.
        if name == "len":
            if len(args) != 1 or not (
                args[0].ty == Type.STR or isinstance(args[0].ty, (ListType, DictType, TupleType))
            ):
                raise self._err(node, "len() expects 1 argument of type str, list, dict, or tuple")
            return CallExpr("len", args, Type.INT, is_builtin=True)
        if name == "int":
            if len(args) != 1 or args[0].ty not in (Type.INT, Type.FLOAT, Type.BOOL):
                raise self._err(node, "int() expects 1 argument of type int, float, or bool")
            return CallExpr("int", args, Type.INT, is_builtin=True)
        if name == "float":
            if len(args) != 1 or args[0].ty not in (Type.INT, Type.FLOAT, Type.BOOL):
                raise self._err(node, "float() expects 1 argument of type int, float, or bool")
            return CallExpr("float", args, Type.FLOAT, is_builtin=True)
        if name == "bool":
            if len(args) != 1 or args[0].ty == Type.VOID:
                raise self._err(node, "bool() expects 1 non-None argument")
            return CallExpr("bool", args, Type.BOOL, is_builtin=True)
        if name == "abs":
            if len(args) != 1 or not args[0].ty.is_numeric:
                raise self._err(node, "abs() expects 1 numeric argument (int or float)")
            return CallExpr("abs", args, args[0].ty, is_builtin=True)
        if name in ("min", "max"):
            if len(args) != 2 or not (args[0].ty.is_numeric and args[1].ty.is_numeric):
                raise self._err(node, f"{name}() expects 2 numeric arguments (int or float)")
            out_ty = Type.INT if (args[0].ty == Type.INT and args[1].ty == Type.INT) else Type.FLOAT
            return CallExpr(name, args, out_ty, is_builtin=True)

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
            if method == "append":
                if len(node.args) != 1:
                    raise self._err(node, "list.append() expects exactly 1 argument")
                if not isinstance(node.func.value, ast.Name):
                    raise self._err(node, "list.append() must be called on a named list variable")
                arg = self._lower_expr(node.args[0], cur_init, expected_ty=receiver.ty.elem)
                arg = self._coerce_assign(arg, receiver.ty.elem, node.args[0])
                self.mutated_vars.add(node.func.value.id)
                return MethodCallExpr(receiver=receiver, method="append", args=(arg,), ty=Type.VOID)
            if method == "pop":
                if len(node.args) != 0:
                    raise self._err(
                        node, "list.pop() with index is not supported yet; use list.pop()"
                    )
                if not isinstance(node.func.value, ast.Name):
                    raise self._err(node, "list.pop() must be called on a named list variable")
                self.mutated_vars.add(node.func.value.id)
                return MethodCallExpr(receiver=receiver, method="pop", args=(), ty=receiver.ty.elem)
            raise self._err(
                node,
                f"Unsupported list method '.{method}()'",
                hint="Supported list methods: append, pop",
            )

        # str methods
        if receiver.ty == Type.STR:
            if method in ("strip", "lstrip", "rstrip", "lower", "upper"):
                if len(node.args) != 0:
                    raise self._err(node, f"str.{method}() takes no arguments in py-rs")
                return MethodCallExpr(receiver=receiver, method=method, args=(), ty=Type.STR)
            if method in ("startswith", "endswith"):
                if len(node.args) != 1:
                    raise self._err(node, f"str.{method}() expects 1 str argument")
                arg = self._lower_expr(node.args[0], cur_init)
                if arg.ty != Type.STR:
                    raise self._err(node.args[0], f"str.{method}() expects 'str', got '{arg.ty}'")
                return MethodCallExpr(receiver=receiver, method=method, args=(arg,), ty=Type.BOOL)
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
                    "Supported str methods: strip, lstrip, rstrip, lower, upper, "
                    "startswith, endswith, split, join"
                ),
            )

        # dict[K, V] methods
        if isinstance(receiver.ty, DictType):
            if method == "get":
                if len(node.args) != 2:
                    raise self._err(
                        node,
                        "dict.get() requires 2 arguments: d.get(key, default)",
                        hint="Provide a typed default value since py-rs has no Optional[T] yet",
                    )
                k = self._lower_expr(node.args[0], cur_init, expected_ty=receiver.ty.key)
                k = self._coerce_assign(k, receiver.ty.key, node.args[0])
                d = self._lower_expr(node.args[1], cur_init, expected_ty=receiver.ty.value)
                d = self._coerce_assign(d, receiver.ty.value, node.args[1])
                return MethodCallExpr(
                    receiver=receiver, method="get", args=(k, d), ty=receiver.ty.value
                )
            raise self._err(
                node,
                f"Unsupported dict method '.{method}()'",
                hint="Supported dict methods: get(key, default), items() in for-loops",
            )

        raise self._err(
            node,
            f"Type '{receiver.ty}' has no supported method '.{method}()'",
        )

    def _coerce_assign(self, val: Expr, target_ty: PyrsType, node: ast.AST) -> Expr:
        if val.ty == target_ty:
            return val
        if target_ty == Type.FLOAT and val.ty == Type.INT:
            return CallExpr("float", (val,), Type.FLOAT, is_builtin=True)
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
        if op in (CmpOpKind.IN, CmpOpKind.NOT_IN):
            if right == Type.STR and left == Type.STR:
                return
            if isinstance(right, ListType) and (
                left == right.elem or (left.is_numeric and right.elem.is_numeric)
            ):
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
        if left == right and isinstance(left, (ListType, TupleType, DictType)):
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
            elif isinstance(stmt, IndexAssignStmt):
                targets.add(stmt.target)
            elif isinstance(stmt, TupleUnpackStmt):
                targets.update(stmt.targets)
            elif isinstance(stmt, AugAssignStmt):
                targets.add(stmt.target)
            elif isinstance(stmt, IfStmt):
                targets |= self._assigned_targets(stmt.body)
                targets |= self._assigned_targets(stmt.orelse)
            elif isinstance(stmt, (WhileStmt, ForRangeStmt, ForEachStmt, ForDictItemsStmt)):
                targets |= self._assigned_targets(stmt.body)
        return targets

    def _finalize_stmts(
        self,
        stmts: list[Stmt] | tuple[Stmt, ...],
        *,
        declared_so_far: set[str],
    ) -> tuple[Stmt, ...]:
        """Resolve exact `is_declaration` and `is_mut` flags for clean warning-free Rust."""
        result: list[Stmt] = []
        declared = set(declared_so_far)

        for stmt in stmts:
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
                        is_mut=(stmt.target in self.mutated_vars) if is_decl else False,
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
                    is_muts.append((t in self.mutated_vars) if is_decl else False)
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
                result.append(WhileStmt(test=stmt.test, body=new_body))
            elif isinstance(stmt, ForRangeStmt):
                loop_declared = declared | {stmt.target}
                new_body = self._finalize_stmts(stmt.body, declared_so_far=loop_declared)
                result.append(
                    ForRangeStmt(
                        target=stmt.target,
                        start=stmt.start,
                        stop=stmt.stop,
                        step=stmt.step,
                        body=new_body,
                        is_mut=stmt.is_mut,
                    )
                )
            elif isinstance(stmt, ForEachStmt):
                loop_declared = declared | {stmt.target}
                new_body = self._finalize_stmts(stmt.body, declared_so_far=loop_declared)
                result.append(
                    ForEachStmt(
                        target=stmt.target,
                        target_ty=stmt.target_ty,
                        iterable=stmt.iterable,
                        body=new_body,
                        is_mut=stmt.is_mut,
                    )
                )
            elif isinstance(stmt, ForDictItemsStmt):
                loop_declared = declared | {stmt.key_target, stmt.val_target}
                new_body = self._finalize_stmts(stmt.body, declared_so_far=loop_declared)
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
                    )
                )
            else:
                result.append(stmt)

        return tuple(result)


def _extract_signature(func: ast.FunctionDef, parsed: ParsedSource) -> FuncSig:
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
            arg.annotation, parsed=parsed, fallback_node=arg, allow_none=False
        )
        params.append((arg.arg, ty))

    if func.returns is None:
        raise err(
            func,
            f"Function '{func.name}' is missing a return type annotation",
            hint="Add a return annotation such as '-> int' or '-> None'",
        )
    ret_ty = _parse_type_annotation(
        func.returns, parsed=parsed, fallback_node=func, allow_none=True
    )
    return FuncSig(name=func.name, params=tuple(params), return_ty=ret_ty)


def lower_module(
    parsed: ParsedSource,
    *,
    module_name: str,
    checked_overflow: bool = False,
) -> ModuleIR:
    """Validate, type-check, and lower all functions in a parsed Python module."""
    func_nodes: list[ast.FunctionDef] = []
    math_aliases: set[str] = {"math"}
    math_direct: dict[str, str] = {}

    for node in parsed.module.body:
        if isinstance(node, ast.FunctionDef):
            func_nodes.append(node)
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

    if not func_nodes:
        raise _make_compile_error(
            parsed,
            None,
            "No functions found to compile",
            hint="Add at least one typed 'def' function",
        )

    sigs: dict[str, FuncSig] = {}
    for func in func_nodes:
        if func.name in sigs:
            raise _make_compile_error(parsed, func, f"Duplicate function definition '{func.name}'")
        sigs[func.name] = _extract_signature(func, parsed)

    math_imports = MathImports(
        module_aliases=frozenset(math_aliases),
        direct_symbols=math_direct or None,
    )

    lowered_funcs = tuple(
        _FunctionLowerer(
            func=func,
            sig=sigs[func.name],
            module_sigs=sigs,
            parsed=parsed,
            checked_overflow=checked_overflow,
            math_imports=math_imports,
        ).lower()
        for func in func_nodes
    )
    return ModuleIR(name=module_name, functions=lowered_funcs)
