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
    Expr,
    ExprStmt,
    ForRangeStmt,
    FunctionIR,
    IfExpExpr,
    IfStmt,
    ModuleIR,
    ParamIR,
    PassStmt,
    ReturnStmt,
    Stmt,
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
}


@dataclass(frozen=True)
class FuncSig:
    name: str
    params: tuple[tuple[str, Type], ...]
    return_ty: Type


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
    ) -> None:
        self.func = func
        self.sig = sig
        self.module_sigs = module_sigs
        self.parsed = parsed
        self.checked_overflow = checked_overflow

        # Function-wide symbol table: name -> Type
        self.var_types: dict[str, Type] = {name: ty for name, ty in sig.params}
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
        lineno = getattr(node, "lineno", None)
        col = getattr(node, "col_offset", None)
        actual_line = (lineno + self.parsed.line_offset) if lineno is not None else None
        return PyrsCompileError(
            message,
            filename=self.parsed.filename,
            lineno=actual_line,
            col_offset=col,
            hint=hint,
        )

    def _parse_annotation(self, node: ast.expr | None, *, allow_none: bool = False) -> Type:
        if node is None:
            raise self._err(
                self.func,
                "Missing required type annotation",
                hint="Annotate all parameters and return types (int, float, bool, str, None)",
            )
        if isinstance(node, ast.Constant):
            if node.value is None and allow_none:
                return Type.VOID
            if isinstance(node.value, str) and node.value in TYPE_MAP:
                ty = TYPE_MAP[node.value]
                if ty == Type.VOID and not allow_none:
                    raise self._err(node, "Variables and parameters cannot have type None")
                return ty
        if isinstance(node, ast.Name) and node.id in TYPE_MAP:
            ty = TYPE_MAP[node.id]
            if ty == Type.VOID and not allow_none:
                raise self._err(node, "Variables and parameters cannot have type None")
            return ty
        raise self._err(
            node,
            f"Unsupported type annotation: {ast.unparse(node)}",
            hint="Supported types: int, float, bool, str" + (", None" if allow_none else ""),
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
                f"Function '{self.sig.name}' may exit without returning "
                f"'{self.sig.return_ty.value}'",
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
                # Unreachable code after an unconditional return/break/continue; still validate?
                # Skip emitting dead statements so Rust doesn't emit unreachable_code warnings.
                continue

            if isinstance(node, ast.Assign):
                stmt = self._lower_assign(node, cur_init, cur_declared)
                stmts.append(stmt)
                cur_init.add(stmt.target)
                cur_declared.add(stmt.target)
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
                # Variables hoisted before the `if` are now declared in this enclosing scope.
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
                        "Supported Day-1 statements: assignments, if/elif/else, "
                        "while, for range(), return, break, continue"
                    ),
                )

        return stmts, cur_init, def_returns

    def _lower_assign(
        self,
        node: ast.Assign,
        cur_init: set[str],
        cur_declared: set[str],
    ) -> AssignStmt:
        if len(node.targets) != 1 or not isinstance(node.targets[0], ast.Name):
            raise self._err(
                node,
                "Only simple single-variable assignments are supported",
                hint="Assign one variable per statement (e.g. x = value)",
            )
        target = node.targets[0].id
        self._validate_ident(target, node.targets[0])
        val = self._lower_expr(node.value, cur_init)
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
        val = self._lower_expr(node.value, cur_init)
        val = self._coerce_assign(val, ann_ty, node)

        if target in self.var_types:
            if self.var_types[target] != ann_ty:
                raise self._err(
                    node,
                    f"Cannot redeclare variable '{target}' with type '{ann_ty.value}' "
                    f"(previously '{self.var_types[target].value}')",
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
                f"Augmented assignment '{target} {op.value}= ...' produces '{result_ty.value}' "
                f"which does not match variable type '{target_ty.value}'",
                hint=f"Declare '{target}' as '{result_ty.value}' or use an explicit cast",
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

        # Compute post-branch definite initialization.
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

        # Any variable newly definitely initialized across the if/else and not yet declared in
        # the enclosing scope must be hoisted before the `if` so code after the `if` can read it.
        newly_defined = sorted(post_init - cur_declared)
        prefix_decls: list[Stmt] = []
        for name in newly_defined:
            self.hoisted_vars.add(name)
            prefix_decls.append(
                DeclLocalStmt(name=name, ty=self.var_types[name], is_mut=False)
            )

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

        # Any outer variable assigned inside a loop may be written across multiple iterations.
        for name in self._assigned_targets(body_stmts):
            if name in cur_declared:
                self.mutated_vars.add(name)

        return WhileStmt(test=test, body=tuple(body_stmts))

    def _lower_for(
        self,
        node: ast.For,
        cur_init: set[str],
        cur_declared: set[str],
    ) -> ForRangeStmt:
        if node.orelse:
            raise self._err(node, "'for ... else' is not supported")
        if not isinstance(node.target, ast.Name):
            raise self._err(node, "Loop target must be a simple variable name")
        if not (
            isinstance(node.iter, ast.Call)
            and isinstance(node.iter.func, ast.Name)
            and node.iter.func.id == "range"
            and not node.iter.keywords
        ):
            raise self._err(
                node.iter,
                "Only 'for i in range(...)' loops are supported in Day-1 py-rs",
                hint="Use range(stop), range(start, stop), or range(start, stop, step)",
            )

        args = node.iter.args
        if not (1 <= len(args) <= 3):
            raise self._err(node.iter, f"range() expects 1 to 3 arguments, got {len(args)}")

        lowered_args = [self._lower_expr(arg, cur_init) for arg in args]
        for idx, arg_ir in enumerate(lowered_args):
            if arg_ir.ty != Type.INT:
                raise self._err(
                    args[idx],
                    f"range() argument {idx + 1} must be 'int', got '{arg_ir.ty.value}'",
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
                f"'{self.var_types[target].value}'",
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

        target_mutated = target in assigned_in_body
        return ForRangeStmt(
            target=target,
            start=start_ir,
            stop=stop_ir,
            step=step_ir,
            body=tuple(body_stmts),
            is_mut=target_mutated,
        )

    def _lower_return(self, node: ast.Return, cur_init: set[str]) -> ReturnStmt:
        if node.value is None:
            if self.sig.return_ty != Type.VOID:
                raise self._err(
                    node,
                    f"Function '{self.sig.name}' must return '{self.sig.return_ty.value}', "
                    "not None",
                )
            return ReturnStmt(None)

        val = self._lower_expr(node.value, cur_init)
        if self.sig.return_ty == Type.VOID:
            if val.ty == Type.VOID:
                return ReturnStmt(None)
            raise self._err(
                node,
                f"Function '{self.sig.name}' is annotated '-> None' but returns '{val.ty.value}'",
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
        if expr.ty == Type.STR:
            return CallExpr("bool", (expr,), Type.BOOL, is_builtin=True)
        raise self._err(node, f"Cannot use '{expr.ty.value}' as a boolean condition")

    def _lower_expr(self, node: ast.expr, cur_init: set[str]) -> Expr:
        if isinstance(node, ast.Constant):
            val = node.value
            if isinstance(val, bool):
                return ConstExpr(val, Type.BOOL)
            if isinstance(val, int):
                if not (-(2**63) <= val <= 2**63 - 1):
                    raise self._err(
                        node,
                        f"Integer literal {val} overflows 64-bit signed integer (i64)",
                        hint="Day-1 py-rs integers map to i64",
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
            if name not in cur_init or name not in self.var_types:
                if name in self.var_types:
                    raise self._err(
                        node,
                        f"Variable '{name}' may be uninitialized when read here",
                        hint=f"Initialize '{name}' before the branch or loop",
                    )
                raise self._err(node, f"Undefined variable '{name}'")
            return VarExpr(name=name, ty=self.var_types[name])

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
                        f"Unary '{op.value}' requires numeric operand, got '{operand.ty.value}'",
                    )
                return UnaryOpExpr(op=op, operand=operand, ty=operand.ty)
            if op == UnaryOpKind.INVERT:
                if operand.ty != Type.INT:
                    raise self._err(
                        node, f"Bitwise '~' requires 'int', got '{operand.ty.value}'"
                    )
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
            body = self._lower_expr(node.body, cur_init)
            orelse = self._lower_expr(node.orelse, cur_init)
            if body.ty == orelse.ty:
                return IfExpExpr(test=test, body=body, orelse=orelse, ty=body.ty)
            if body.ty.is_numeric and orelse.ty.is_numeric:
                return IfExpExpr(test=test, body=body, orelse=orelse, ty=Type.FLOAT)
            raise self._err(
                node,
                "Ternary branches must have compatible types, "
                f"got '{body.ty.value}' and '{orelse.ty.value}'",
            )

        if isinstance(node, ast.Call):
            return self._lower_call(node, cur_init)

        raise self._err(
            node,
            f"Unsupported expression '{type(node).__name__}'",
            hint="Use typed primitives, arithmetic/comparisons, or supported built-ins",
        )

    def _lower_call(self, node: ast.Call, cur_init: set[str]) -> CallExpr:
        if not isinstance(node.func, ast.Name):
            raise self._err(
                node,
                "Only direct function calls are supported (no method calls or lambdas yet)",
            )
        if node.keywords:
            raise self._err(node, "Keyword arguments are not supported yet")

        name = node.func.id
        if name in FORBIDDEN_CALLS:
            raise self._err(
                node,
                f"Call to '{name}()' is forbidden in py-rs for memory and execution safety",
            )

        args = tuple(self._lower_expr(a, cur_init) for a in node.args)

        # Safe built-in conversions and numeric helpers.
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
                        f"Argument {idx + 1} to '{name}' expects '{param_ty.value}', "
                        f"got '{arg_expr.ty.value}'",
                    )
            return CallExpr(name, tuple(coerced_args), callee.return_ty, is_builtin=False)

        raise self._err(
            node,
            f"Unknown or unsupported function '{name}'",
            hint=(
                "Supported built-ins: int, float, bool, abs, min, max, "
                "or functions defined in the same module"
            ),
        )

    def _coerce_assign(self, val: Expr, target_ty: Type, node: ast.AST) -> Expr:
        if val.ty == target_ty:
            return val
        if target_ty == Type.FLOAT and val.ty == Type.INT:
            return CallExpr("float", (val,), Type.FLOAT, is_builtin=True)
        raise self._err(
            node,
            f"Type mismatch: expected '{target_ty.value}', got '{val.ty.value}'",
            hint="Variables keep one static type across a function in py-rs",
        )

    def _check_binop_types(self, op: BinOpKind, left: Type, right: Type, node: ast.AST) -> Type:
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
                f"got '{left.value}' and '{right.value}'",
            )
        if not (left.is_numeric and right.is_numeric):
            raise self._err(
                node,
                f"Operator '{op.value}' is not supported for '{left.value}' and '{right.value}'",
            )
        if op == BinOpKind.DIV:
            return Type.FLOAT
        if left == Type.FLOAT or right == Type.FLOAT:
            return Type.FLOAT
        return Type.INT

    def _check_cmp_types(self, op: CmpOpKind, left: Type, right: Type, node: ast.AST) -> None:
        if left.is_numeric and right.is_numeric:
            return
        if left == right and left in (Type.BOOL, Type.STR):
            if left == Type.BOOL and op not in (CmpOpKind.EQ, CmpOpKind.NOT_EQ):
                raise self._err(node, f"Ordered comparison '{op.value}' on bool is not allowed")
            return
        raise self._err(
            node,
            f"Cannot compare '{left.value}' and '{right.value}' with '{op.value}'",
        )

    def _assigned_targets(self, stmts: list[Stmt] | tuple[Stmt, ...]) -> set[str]:
        targets: set[str] = set()
        for stmt in stmts:
            if isinstance(stmt, AssignStmt):
                targets.add(stmt.target)
            elif isinstance(stmt, AugAssignStmt):
                targets.add(stmt.target)
            elif isinstance(stmt, IfStmt):
                targets |= self._assigned_targets(stmt.body)
                targets |= self._assigned_targets(stmt.orelse)
            elif isinstance(stmt, WhileStmt):
                targets |= self._assigned_targets(stmt.body)
            elif isinstance(stmt, ForRangeStmt):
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
            elif isinstance(stmt, IfStmt):
                # Copy `declared` so branch-local variables stay scoped to their branch.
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
            else:
                result.append(stmt)

        return tuple(result)


def _extract_signature(func: ast.FunctionDef, parsed: ParsedSource) -> FuncSig:
    def err(node: ast.AST, msg: str, hint: str | None = None) -> PyrsCompileError:
        lineno = getattr(node, "lineno", None)
        return PyrsCompileError(
            msg,
            filename=parsed.filename,
            lineno=(lineno + parsed.line_offset) if lineno is not None else None,
            col_offset=getattr(node, "col_offset", None),
            hint=hint,
        )

    def parse_ann(node: ast.expr | None, *, allow_none: bool) -> Type:
        if node is None:
            raise err(
                func,
                f"Function '{func.name}' is missing a required type annotation",
                hint="Annotate every parameter and return type (e.g. def f(n: int) -> int:)",
            )
        if isinstance(node, ast.Constant):
            if node.value is None and allow_none:
                return Type.VOID
            if isinstance(node.value, str) and node.value in TYPE_MAP:
                ty = TYPE_MAP[node.value]
                if ty == Type.VOID and not allow_none:
                    raise err(node, "Parameters cannot have type None")
                return ty
        if isinstance(node, ast.Name) and node.id in TYPE_MAP:
            ty = TYPE_MAP[node.id]
            if ty == Type.VOID and not allow_none:
                raise err(node, "Parameters cannot have type None")
            return ty
        raise err(
            node,
            f"Unsupported type annotation '{ast.unparse(node)}'",
            hint="Supported types: int, float, bool, str" + (", None" if allow_none else ""),
        )

    if func.name in FORBIDDEN_IDENTS:
        raise err(func, f"Function name '{func.name}' is reserved in Rust")

    args = func.args
    if args.vararg or args.kwarg or args.kwonlyargs or args.posonlyargs or args.defaults:
        raise err(
            func,
            f"Function '{func.name}' uses unsupported parameter features "
            "(*args, **kwargs, defaults, or positional-only)",
            hint="Use plain positional typed parameters in Day-1 py-rs",
        )

    params: list[tuple[str, Type]] = []
    for arg in args.args:
        if arg.arg in FORBIDDEN_IDENTS:
            raise err(arg, f"Parameter name '{arg.arg}' is reserved in Rust")
        if arg.annotation is None:
            raise err(
                arg,
                f"Parameter '{arg.arg}' in '{func.name}' is missing a type annotation",
                hint=f"Add a type annotation such as '{arg.arg}: int'",
            )
        params.append((arg.arg, parse_ann(arg.annotation, allow_none=False)))

    if func.returns is None:
        raise err(
            func,
            f"Function '{func.name}' is missing a return type annotation",
            hint="Add a return annotation such as '-> int' or '-> None'",
        )
    ret_ty = parse_ann(func.returns, allow_none=True)
    return FuncSig(name=func.name, params=tuple(params), return_ty=ret_ty)


def lower_module(
    parsed: ParsedSource,
    *,
    module_name: str,
    checked_overflow: bool = False,
) -> ModuleIR:
    """Validate, type-check, and lower all functions in a parsed Python module."""
    func_nodes: list[ast.FunctionDef] = []
    for node in parsed.module.body:
        if isinstance(node, ast.FunctionDef):
            func_nodes.append(node)
        elif _is_ignored_top_level(node):
            continue
        else:
            lineno = getattr(node, "lineno", None)
            raise PyrsCompileError(
                f"Unsupported top-level statement '{type(node).__name__}' in py-rs module",
                filename=parsed.filename,
                lineno=(lineno + parsed.line_offset) if lineno is not None else None,
                col_offset=getattr(node, "col_offset", None),
                hint="Define typed functions at module top level",
            )

    if not func_nodes:
        raise PyrsCompileError(
            "No functions found to compile",
            filename=parsed.filename,
            hint="Add at least one typed 'def' function",
        )

    sigs: dict[str, FuncSig] = {}
    for func in func_nodes:
        if func.name in sigs:
            lineno = getattr(func, "lineno", None)
            raise PyrsCompileError(
                f"Duplicate function definition '{func.name}'",
                filename=parsed.filename,
                lineno=(lineno + parsed.line_offset) if lineno is not None else None,
            )
        sigs[func.name] = _extract_signature(func, parsed)

    lowered_funcs = tuple(
        _FunctionLowerer(
            func=func,
            sig=sigs[func.name],
            module_sigs=sigs,
            parsed=parsed,
            checked_overflow=checked_overflow,
        ).lower()
        for func in func_nodes
    )
    return ModuleIR(name=module_name, functions=lowered_funcs)
