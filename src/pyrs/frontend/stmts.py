"""Statement lowering mixin for _FunctionLowerer."""

from __future__ import annotations

import ast

from pyrs.frontend.types import (
    BINOP_MAP,
    BUILTIN_EXCEPTIONS,
    RAISABLE_BUILTIN_EXCEPTIONS,
    _is_docstring_stmt,
)
from pyrs.ir import (
    ArrayType,
    AssertStmt,
    AssignStmt,
    AugAssignStmt,
    BinOpExpr,
    BoolOpExpr,
    BreakStmt,
    CallExpr,
    ClassType,
    CompareExpr,
    ConstExpr,
    ConstructExpr,
    ContinueStmt,
    DeclLocalStmt,
    DelSubscriptStmt,
    DictLitExpr,
    DictType,
    ExceptHandlerIR,
    Expr,
    ExprStmt,
    FieldAccessExpr,
    FieldAssignStmt,
    ForDictItemsStmt,
    ForEachStmt,
    ForEnumerateStmt,
    ForRangeStmt,
    ForZipStmt,
    IfExpExpr,
    IfStmt,
    IndexAssignStmt,
    IndexExpr,
    IndexFieldAssignStmt,
    ListLitExpr,
    ListType,
    MathCallExpr,
    MethodCallExpr,
    OptionalType,
    PassStmt,
    PyrsType,
    RaiseStmt,
    ReturnStmt,
    SetLitExpr,
    SetType,
    SomeExpr,
    StaticMethodCallExpr,
    Stmt,
    TryStmt,
    TupleLitExpr,
    TupleType,
    TupleUnpackStmt,
    Type,
    UnaryOpExpr,
    UnionType,
    UnionUnwrapExpr,
    UnionWrapExpr,
    UnwrapOptExpr,
    VarExpr,
    WhileStmt,
)


class _StmtsMixin:
    """Statement lowering mixin for _FunctionLowerer."""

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

            if isinstance(node, ast.Assign) and len(node.targets) > 1:
                if not all(isinstance(t, ast.Name) for t in node.targets):
                    raise self._err(
                        node,
                        "Chained assignments only support simple variable names (a = b = value)",
                    )
                first_t = node.targets[0]
                assert isinstance(first_t, ast.Name)
                first_assign = ast.Assign(targets=[first_t], value=node.value)
                ast.copy_location(first_assign, node)
                a_stmt = self._lower_assign(first_assign, cur_init, cur_declared)
                stmts.append(a_stmt)
                if isinstance(a_stmt, AssignStmt):
                    cur_declared.add(a_stmt.target)
                cur_init.add(first_t.id)
                for extra_t in node.targets[1:]:
                    assert isinstance(extra_t, ast.Name)
                    ref_val = ast.Name(id=first_t.id, ctx=ast.Load())
                    ast.copy_location(ref_val, extra_t)
                    sub_assign = ast.Assign(targets=[extra_t], value=ref_val)
                    ast.copy_location(sub_assign, node)
                    s_stmt = self._lower_assign(sub_assign, cur_init, cur_declared)
                    stmts.append(s_stmt)
                    if isinstance(s_stmt, AssignStmt):
                        cur_declared.add(s_stmt.target)
                    cur_init.add(extra_t.id)
            elif isinstance(node, ast.Assign):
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
            elif isinstance(node, ast.Delete):
                for tgt in node.targets:
                    if not isinstance(tgt, ast.Subscript) or not isinstance(tgt.value, ast.Name):
                        raise self._err(
                            tgt, "del only supports subscript targets (del xs[i] or del d[k])"
                        )
                    vname = tgt.value.id
                    if vname not in cur_init or vname not in self.var_types:
                        raise self._err(tgt.value, f"Variable '{vname}' referenced before del")
                    cty = self.var_types[vname]
                    if isinstance(cty, ListType):
                        idx_ir = self._lower_expr(tgt.slice, cur_init)
                        if idx_ir.ty != Type.INT:
                            raise self._err(tgt.slice, "List index must be 'int'")
                    elif isinstance(cty, DictType):
                        idx_ir = self._lower_expr(tgt.slice, cur_init, expected_ty=cty.key)
                        idx_ir = self._coerce_assign(idx_ir, cty.key, tgt.slice)
                    else:
                        raise self._err(tgt, f"del does not support subscripting '{cty}'")
                    self.mutated_vars.add(vname)
                    stmts.append(DelSubscriptStmt(target=vname, index=idx_ir, container_ty=cty))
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
            if isinstance(cty, (ListType, DictType)):
                op_type = type(node.op)
                if op_type not in BINOP_MAP:
                    raise self._err(
                        node, f"Unsupported augmented assignment operator '{op_type.__name__}'"
                    )
                op = BINOP_MAP[op_type]
                if isinstance(cty, ListType):
                    idx_ir = self._lower_expr(node.target.slice, cur_init)
                    if idx_ir.ty != Type.INT:
                        raise self._err(
                            node.target.slice, f"List index must be 'int', got '{idx_ir.ty}'"
                        )
                    elem_ty = cty.elem
                else:
                    idx_ir = self._lower_expr(node.target.slice, cur_init, expected_ty=cty.key)
                    idx_ir = self._coerce_assign(idx_ir, cty.key, node.target.slice)
                    elem_ty = cty.value
                rhs = self._lower_expr(node.value, cur_init)
                res_ty = self._check_binop_types(op, elem_ty, rhs.ty, node)
                if res_ty != elem_ty:
                    raise self._err(
                        node,
                        f"Augmented subscript assignment produces '{res_ty}', "
                        f"expected '{elem_ty}'",
                    )
                self.mutated_vars.add(var_name)
                lhs = IndexExpr(
                    value=VarExpr(var_name, cty, lineno=node.target.lineno),
                    index=idx_ir,
                    ty=elem_ty,
                )
                return IndexAssignStmt(
                    target=var_name,
                    index=idx_ir,
                    value=BinOpExpr(op=op, left=lhs, right=rhs, ty=elem_ty),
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

    def _assigned_targets(self, stmts: list[Stmt] | tuple[Stmt, ...]) -> set[str]:
        targets: set[str] = set()
        for stmt in stmts:
            if isinstance(stmt, AssignStmt):
                targets.add(stmt.target)
            elif isinstance(stmt, (FieldAssignStmt, IndexFieldAssignStmt)):
                targets.add(stmt.target)
            elif isinstance(stmt, (IndexAssignStmt, DelSubscriptStmt)):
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
            elif isinstance(s, DelSubscriptStmt):
                if s.target == name:
                    return True
                if expr_mutates(s.index):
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
