"""Statement lowering mixin for _FunctionLowerer."""

from __future__ import annotations

import ast
import copy
from dataclasses import replace

from pyrs.frontend.bytes import is_bytes
from pyrs.frontend.desugar import has_own_break
from pyrs.frontend.narrowing import place_key
from pyrs.frontend.types import (
    BINOP_MAP,
    CAUGHT_EXCEPTIONS,
    RAISABLE_BUILTIN_EXCEPTIONS,
    _is_docstring_stmt,
)
from pyrs.ir import (
    ArrayType,
    AssertStmt,
    AssignStmt,
    AugAssignStmt,
    BinOpExpr,
    BreakStmt,
    BytesType,
    CallExpr,
    ClassType,
    ConstExpr,
    ContinueStmt,
    DeclLocalStmt,
    DelSubscriptStmt,
    DequeType,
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
    FrozenSetType,
    IfStmt,
    IndexAssignStmt,
    IndexExpr,
    IndexFieldAssignStmt,
    ListType,
    MethodCallExpr,
    NoneExpr,
    OptionalType,
    PassStmt,
    PlaceAssignStmt,
    PyrsType,
    RaiseStmt,
    ReturnStmt,
    SetType,
    Stmt,
    TryStmt,
    TupleType,
    TupleUnpackStmt,
    Type,
    UnionType,
    UnwrapOptExpr,
    VarExpr,
    VarTupleType,
    WhileStmt,
    find_mutations,
    has_unknown,
    place_root,
    walk,
)


class Retype(Exception):
    """Restart lowering of a function with a better type for one of its variables."""

    def __init__(self, name: str, ty: PyrsType) -> None:
        super().__init__(f"{name}: {ty}")
        self.name = name
        self.ty = ty


# Calls whose result has no length in Python.
_LAZY_CALLS = frozenset({"range", "map", "filter", "zip", "enumerate", "reversed", "iter"})


def _is_int_literal(node: ast.expr) -> bool:
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        node = node.operand
    return isinstance(node, ast.Constant) and type(node.value) is int


def _merge_unknown(known: PyrsType, found: PyrsType) -> PyrsType:
    """Fill the unknown parts of `known` from `found`."""
    if known == Type.UNKNOWN:
        return found
    if isinstance(known, ListType) and isinstance(found, ListType):
        return type(known)(_merge_unknown(known.elem, found.elem))
    if isinstance(known, SetType) and isinstance(found, SetType):
        return SetType(_merge_unknown(known.elem, found.elem))
    if isinstance(known, DictType) and isinstance(found, DictType):
        return DictType(
            _merge_unknown(known.key, found.key), _merge_unknown(known.value, found.value)
        )
    return known


class OuterRetype(Exception):
    """A nested function learned the element type of a container it captured."""

    def __init__(self, name: str, ty: PyrsType) -> None:
        super().__init__(f"{name}: {ty}")
        self.name = name
        self.ty = ty


def _kind(ty: PyrsType) -> str:
    """The name of an immutable sequence type in CPython's messages."""
    return str(ty) if is_bytes(ty) else "tuple"


_SET_UPDATES: dict[type[ast.operator], str] = {
    ast.BitOr: "update",
    ast.BitAnd: "intersection_update",
    ast.Sub: "difference_update",
    ast.BitXor: "symmetric_difference_update",
}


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

            if isinstance(node, ast.With):
                expanded = self._with_block(node, cur_init)
                with_stmts, cur_init, with_returns = self._lower_block(
                    expanded,
                    init_vars=cur_init,
                    declared_in_scope=cur_declared,
                    in_nested_branch=in_nested_branch,
                )
                stmts.extend(with_stmts)
                cur_declared |= self._declared_by(with_stmts)
                def_returns |= with_returns
                continue
            node = self._changed_set(node, cur_init)
            if isinstance(node, ast.AugAssign):
                spelled = self._changed_by_method(node, cur_init)
                if spelled is not None:
                    node = spelled[0]
            stored_array = self._array_statement(node, cur_init)
            if stored_array is not None:
                stmts.append(stored_array)
                continue
            stored_byte = self._byte_statement(node, cur_init)
            if stored_byte is not None:
                stmts.append(ExprStmt(stored_byte))
                continue
            if isinstance(node, ast.Assign) and len(node.targets) == 1:
                stored = self._stored_by_method(node.targets[0], node.value, cur_init)
                if stored is not None:
                    stmts.append(ExprStmt(stored))
                    self._learn_assigned(node)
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
                for step in self._unpacking_steps(node, cur_init):
                    stmt = self._lower_assign(step, cur_init, cur_declared)
                    stmts.append(stmt)
                    if isinstance(stmt, AssignStmt):
                        cur_init.add(stmt.target)
                        cur_declared.add(stmt.target)
                    elif isinstance(stmt, TupleUnpackStmt):
                        for t in stmt.targets:
                            cur_init.add(t)
                            cur_declared.add(t)
            elif isinstance(node, ast.AnnAssign) and node.value is None:
                declared = self._lower_bare_annotation(node, cur_declared)
                stmts.extend(declared)
                cur_declared |= {d.name for d in declared}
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
                if while_stmt.test == ConstExpr(True, Type.BOOL) and not has_own_break(node.body):
                    def_returns = True
            elif isinstance(node, ast.For):
                self._forget_narrowing([node])
                kept = dict(self.narrowed)
                for_stmt = self._lower_for(node, cur_init, cur_declared)
                self.narrowed = kept
                stmts.append(for_stmt)
            elif isinstance(node, ast.Return):
                ret_stmt = self._lower_return(node, cur_init)
                if self.sig.return_ty == Type.VOID and ret_stmt.value is not None:
                    # The value is None, but the call that gives it still has to run.
                    stmts.append(ExprStmt(ret_stmt.value))
                    ret_stmt = ReturnStmt(None)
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
                self._learn(self._facts(node.test)[0])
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
                    deleted = self._stored_by_method(tgt, None, cur_init)
                    if deleted is not None:
                        stmts.append(ExprStmt(deleted))
                        continue
                    if isinstance(tgt, ast.Subscript) and isinstance(tgt.slice, ast.Slice):
                        empty = ast.Assign(targets=[tgt], value=ast.List(elts=[], ctx=ast.Load()))
                        ast.fix_missing_locations(ast.copy_location(empty, tgt))
                        stmts.append(self._lower_slice_assign(tgt, empty, cur_init))
                        continue
                    if isinstance(tgt, ast.Subscript) and not isinstance(tgt.value, ast.Name):
                        owner = self._lower_expr(tgt.value, cur_init)
                        if isinstance(owner.ty, ListType) and not is_bytes(owner.ty):
                            if isinstance(owner.ty, VarTupleType):
                                raise self._err(tgt, f"del does not support '{owner.ty}'")
                            idx_ir = self._lower_expr(tgt.slice, cur_init)
                            if idx_ir.ty != Type.INT:
                                raise self._err(tgt.slice, "List index must be 'int'")
                            self._lower_place(tgt.value, cur_init)
                            gone = MethodCallExpr(owner, "del_at", (idx_ir,), Type.VOID)
                            stmts.append(ExprStmt(gone))
                            continue
                        pop = ast.Call(
                            func=ast.Attribute(value=tgt.value, attr="pop", ctx=ast.Load()),
                            args=[tgt.slice],
                            keywords=[],
                        )
                        ast.fix_missing_locations(ast.copy_location(pop, tgt))
                        stmts.append(ExprStmt(self._lower_expr(pop, cur_init)))
                        continue
                    if not isinstance(tgt, ast.Subscript) or not isinstance(tgt.value, ast.Name):
                        raise self._err(
                            tgt, "del only supports subscript targets (del xs[i] or del d[k])"
                        )
                    vname = tgt.value.id
                    if vname not in cur_init or vname not in self.var_types:
                        raise self._err(tgt.value, f"Variable '{vname}' referenced before del")
                    cty = self.var_types[vname]
                    if isinstance(cty, ListType) and not isinstance(cty, VarTupleType):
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
            elif isinstance(node, ast.FunctionDef):
                self._define_nested(node, in_branch=in_nested_branch)
            elif isinstance(node, ast.Pass):
                stmts.append(PassStmt())
            elif isinstance(node, ast.Global):
                for gname in node.names:
                    if gname not in self.module_globals:
                        raise self._err(
                            node,
                            f"Global variable '{gname}' cannot be modified by compiled code",
                            hint="Declare it at module level with an immutable type",
                        )
                    self.declared_globals.add(gname)
            elif isinstance(node, ast.Expr):
                if _is_docstring_stmt(node):
                    continue
                ordered = self._sort_objects(node.value, cur_init)
                if ordered is not None:
                    stmts.append(self._lower_assign(ordered, cur_init, cur_declared))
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
            if not isinstance(node, (ast.If, ast.While, ast.For, ast.Try)):
                self._learn_assigned(node)

        return stmts, cur_init, def_returns

    @staticmethod
    def _declared_by(stmts: list[Stmt]) -> set[str]:
        """Variables that `stmts` declare in the scope they are placed in."""
        names: set[str] = set()
        for s in stmts:
            if isinstance(s, DeclLocalStmt):
                names.add(s.name)
            elif isinstance(s, AssignStmt):
                names.add(s.target)
            elif isinstance(s, TupleUnpackStmt):
                names.update(s.targets)
        return names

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
                if isinstance(cty, DictType):
                    return self._lower_place_assign(target_node, node, cur_init)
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
                return self._lower_place_assign(target_node, node, cur_init)
            var_name = target_node.value.id
            if var_name not in cur_init or var_name not in self.var_types:
                raise self._err(
                    target_node.value, f"Variable '{var_name}' referenced before assignment"
                )
            recv_ty = self.var_types[var_name]
            if isinstance(recv_ty, (OptionalType, UnionType)):
                return self._lower_place_assign(target_node, node, cur_init)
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
            if isinstance(target_node.slice, ast.Slice):
                return self._lower_slice_assign(target_node, node, cur_init)
            if not isinstance(target_node.value, ast.Name):
                return self._lower_place_assign(target_node, node, cur_init)
            var_name = target_node.value.id
            if var_name not in cur_init or var_name not in self.var_types:
                raise self._err(
                    target_node.value, f"Variable '{var_name}' referenced before assignment"
                )
            container_ty = self.var_types[var_name]
            if isinstance(container_ty, VarTupleType):
                raise self._err(
                    target_node, f"'{_kind(container_ty)}' object does not support item assignment"
                )
            if isinstance(container_ty, ListType):
                idx = self._lower_expr(target_node.slice, cur_init)
                if idx.ty != Type.INT:
                    raise self._err(
                        target_node.slice,
                        f"List index must be 'int', got '{idx.ty}'",
                    )
                val = self._lower_expr(node.value, cur_init, expected_ty=container_ty.elem)
                self._refine(target_node.value, ListType(val.ty))
                val = self._coerce_assign(val, container_ty.elem, node)
                self.mutated_vars.add(var_name)
                return IndexAssignStmt(
                    target=var_name, index=idx, value=val, container_ty=container_ty
                )
            if isinstance(container_ty, DictType):
                idx = self._lower_expr(target_node.slice, cur_init, expected_ty=container_ty.key)
                if container_ty.key == Type.UNKNOWN:
                    self._refine(target_node.value, DictType(idx.ty, Type.UNKNOWN))
                idx = self._coerce_assign(idx, container_ty.key, target_node.slice)
                val = self._lower_expr(node.value, cur_init, expected_ty=container_ty.value)
                self._refine(target_node.value, DictType(idx.ty, val.ty))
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
            # Python takes the values of these one by one.
            single = val.ty == Type.STR or isinstance(val.ty, (BytesType, DequeType))
            made = node.value.func if isinstance(node.value, ast.Call) else None
            single |= isinstance(made, ast.Name) and made.id in _LAZY_CALLS
            single |= getattr(node, "pyrs_lazy", False)
            if val.ty == Type.STR:
                val = CallExpr("list", (val,), ListType(Type.STR), is_builtin=True)
            if isinstance(val.ty, ListType):
                many = TupleType(tuple(val.ty.elem for _ in target_node.elts))
                check = "__unpack_items" if single else "__unpack"
                val = CallExpr(check, (val,), many, is_builtin=True)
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
                        self._widen_to_float(name, elem_ty)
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
        expected = self.var_types.get(target) or self.hints.get(target)
        val = self._lower_expr(node.value, cur_init, expected_ty=expected)
        if target not in self.var_types and target in self.hints:
            val = self._coerce_assign(val, self.hints[target], node)
        elif target not in self.var_types and _is_int_literal(node.value):
            self.literal_ints.add(target)
        if val.ty == Type.VOID and not isinstance(expected, OptionalType):
            raise self._err(node, f"Cannot assign None/void expression to variable '{target}'")

        if target in self.var_types:
            existing_ty = self.var_types[target]
            self._widen_to_float(target, val.ty)
            self._refine(target_node, val.ty)
            known = not isinstance(val.ty, OptionalType) and val.ty != Type.VOID
            val = self._coerce_assign(val, existing_ty, node)
            if isinstance(existing_ty, OptionalType):
                if known:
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

    def _widen_to_float(self, name: str, ty: PyrsType) -> None:
        """`total = 0` followed by `total += 1.5`: the variable was a float all along."""
        if ty == Type.FLOAT and self.var_types.get(name) == Type.INT and name in self.literal_ints:
            raise Retype(name, Type.FLOAT)

    def _refine(self, place: ast.expr, found: PyrsType) -> None:
        """Learn the element type of an unannotated `[]`, `{}` or `set()` from its first use."""
        wrap: list[str] = []
        node = place
        while isinstance(node, ast.Subscript):
            wrap.append("item")
            node = node.value
        if not isinstance(node, ast.Name):
            return
        current = self.var_types.get(node.id)
        captured = node.id in self.captured_names
        if current is None or not has_unknown(current):
            return
        if node.id in self.param_names and not captured:
            return
        path: list[PyrsType] = []
        ty = current
        for _ in wrap:
            path.append(ty)
            if isinstance(ty, ListType):
                ty = ty.elem
            elif isinstance(ty, DictType):
                ty = ty.value
            else:
                return
        learned = _merge_unknown(ty, found)
        for outer in reversed(path):
            if isinstance(outer, ListType):
                learned = type(outer)(learned)
            else:
                assert isinstance(outer, DictType)
                learned = DictType(outer.key, learned)
        if learned != current:
            raise (OuterRetype if captured else Retype)(node.id, learned)

    def _lower_place(self, node: ast.expr, cur_init: set[str]) -> Expr:
        """Lower a container or dataclass that is about to be changed in place."""
        place = self._lower_expr(node, cur_init)
        root = place_root(place)
        if root is None:
            raise self._err(
                node,
                "Only a variable, or an element or field of one, can be changed in place",
                hint="Store the value in a variable first",
            )
        for n in walk(place):
            if (
                isinstance(n, FieldAccessExpr)
                and isinstance(n.receiver.ty, ClassType)
                and n.is_property
            ):
                raise self._err(node, "Cannot change the result of a property in place")
        self.mutated_vars.add(root)
        return place

    def _lower_place_assign(
        self, target: ast.Subscript | ast.Attribute, node: ast.Assign, cur_init: set[str]
    ) -> Stmt:
        """`g[i][j] = v`, `self.items[i] = v`, `d[k].field = v`."""
        owner = self._lower_place(target.value, cur_init)
        place: IndexExpr | FieldAccessExpr
        if isinstance(target, ast.Attribute):
            if isinstance(owner.ty, OptionalType):
                owner = UnwrapOptExpr(value=owner, ty=owner.ty.inner, attr=target.attr)
            stored = self._dispatch_store(owner, target, node.value, cur_init)
            if stored is not None:
                return ExprStmt(stored)
            if not isinstance(owner.ty, ClassType):
                raise self._err(target, f"Type '{owner.ty}' does not support field assignment")
            cls_meta = self.module_classes[owner.ty.name]
            fld = cls_meta.field_by_name(target.attr)
            if fld is None:
                raise self._err(target, f"Dataclass '{cls_meta.name}' has no field '{target.attr}'")
            if cls_meta.frozen:
                raise self._err(
                    target,
                    f"Cannot assign to field '{target.attr}' of frozen dataclass '{cls_meta.name}'",
                )
            slot_ty = fld.ty
            place = FieldAccessExpr(owner, fld.name, fld.ty, is_boxed=fld.is_boxed)
        elif isinstance(owner.ty, VarTupleType):
            raise self._err(target, f"'{_kind(owner.ty)}' object does not support item assignment")
        elif isinstance(owner.ty, ListType):
            idx = self._lower_expr(target.slice, cur_init)
            if idx.ty != Type.INT:
                raise self._err(target.slice, f"List index must be 'int', got '{idx.ty}'")
            slot_ty = owner.ty.elem
            place = IndexExpr(owner, idx, slot_ty)
        elif isinstance(owner.ty, DictType):
            idx = self._lower_expr(target.slice, cur_init, expected_ty=owner.ty.key)
            if owner.ty.key == Type.UNKNOWN:
                self._refine(target.value, DictType(idx.ty, Type.UNKNOWN))
            idx = self._coerce_assign(idx, owner.ty.key, target.slice)
            slot_ty = owner.ty.value
            place = IndexExpr(owner, idx, slot_ty)
        else:
            raise self._err(target, f"Type '{owner.ty}' does not support item assignment")
        val = self._lower_expr(node.value, cur_init, expected_ty=slot_ty)
        if isinstance(target, ast.Subscript):
            self._refine(target, val.ty)
        return PlaceAssignStmt(place=place, value=self._coerce_assign(val, slot_ty, node))

    def _lower_slice_assign(
        self, target: ast.Subscript, node: ast.Assign, cur_init: set[str]
    ) -> ExprStmt:
        assert isinstance(target.slice, ast.Slice)
        owner = self._lower_place(target.value, cur_init)
        if not isinstance(owner.ty, ListType) or isinstance(owner.ty, (VarTupleType, DequeType)):
            raise self._err(target, f"Slice assignment requires a list, got '{owner.ty}'")
        if target.slice.step is not None:
            raise self._err(target, "Slice assignment with a step is not supported")
        bounds: list[Expr] = []
        for b in (target.slice.lower, target.slice.upper):
            bound = NoneExpr(OptionalType(Type.INT)) if b is None else self._lower_expr(b, cur_init)
            if b is not None and bound.ty != Type.INT:
                raise self._err(b, "Slice bounds must be 'int'")
            bounds.append(bound)
        val = self._lower_expr(node.value, cur_init, expected_ty=owner.ty)
        if val.ty != owner.ty:
            raise self._err(node.value, f"Expected '{owner.ty}', got '{val.ty}'")
        if getattr(node, "pyrs_reorders", False):
            # The same elements in another order, so nothing becomes shared.
            return ExprStmt(MethodCallExpr(owner, "reorder", (val,), Type.VOID))
        return ExprStmt(MethodCallExpr(owner, "set_slice", (*bounds, val), Type.VOID))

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
                op_type = type(node.op)
                if op_type not in BINOP_MAP:
                    raise self._err(
                        node, f"Unsupported augmented assignment operator '{op_type.__name__}'"
                    )
                op = BINOP_MAP[op_type]
                idx_ir = self._lower_array_index(node.target.slice, cty, cur_init)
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
            if isinstance(cty, VarTupleType):
                raise self._err(node, f"'{_kind(cty)}' object does not support item assignment")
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
                    if has_unknown(cty):
                        rhs_ty = self._lower_expr(node.value, cur_init).ty
                        self._refine(node.target.value, DictType(idx_ir.ty, rhs_ty))
                    idx_ir = self._coerce_assign(idx_ir, cty.key, node.target.slice)
                    elem_ty = cty.value
                rhs = self._lower_expr(node.value, cur_init)
                res_ty = self._check_binop_types(op, elem_ty, rhs.ty, node)
                if res_ty != elem_ty:
                    raise self._err(
                        node,
                        f"Augmented subscript assignment produces '{res_ty}', expected '{elem_ty}'",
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
            if isinstance(fld.ty, VarTupleType) and isinstance(rhs.ty, TupleType):
                rhs = self._coerce_assign(rhs, fld.ty, node)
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
        if isinstance(node.target, ast.Attribute) and (
            isinstance(self._declared_type(node.target), OptionalType)
            or isinstance(self._declared_type(node.target.value), (OptionalType, UnionType))
        ):
            now = ast.Attribute(value=node.target.value, attr=node.target.attr, ctx=ast.Load())
            changed = ast.BinOp(left=now, op=node.op, right=node.value)
            assign = ast.Assign(targets=[node.target], value=changed)
            ast.fix_missing_locations(ast.copy_location(assign, node))
            return self._lower_place_assign(node.target, assign, cur_init)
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
            if isinstance(fld.ty, VarTupleType) and isinstance(rhs.ty, TupleType):
                rhs = self._coerce_assign(rhs, fld.ty, node)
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
        if isinstance(target_ty, VarTupleType) and isinstance(rhs.ty, TupleType):
            rhs = self._coerce_assign(rhs, target_ty, node)
        self._refine(node.target, rhs.ty)
        result_ty = self._check_binop_types(op, target_ty, rhs.ty, node)
        if result_ty != target_ty:
            self._widen_to_float(target, result_ty)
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
        self._forget_fields(node.test)
        when_true, when_false = self._facts(node.test)
        if not node.orelse and self._covers_the_rest(node.test):
            test = ConstExpr(True, Type.BOOL)
        self._note_member(node)
        if isinstance(test, ConstExpr):  # only one branch can ever run
            self._learn(when_true if test.value else when_false)
            return self._lower_block(
                node.body if test.value else node.orelse,
                init_vars=cur_init,
                declared_in_scope=cur_declared,
                in_nested_branch=in_nested_branch,
            )
        saved_narrow = dict(self.narrowed)

        # Narrow inside `if` body
        self.narrowed = dict(saved_narrow)
        self._learn(when_true)
        body_stmts, body_init, body_returns = self._lower_block(
            node.body,
            init_vars=cur_init,
            declared_in_scope=cur_declared,
            in_nested_branch=True,
        )

        body_narrow = self.narrowed

        # Narrow inside `else` body
        self.narrowed = dict(saved_narrow)
        self._learn(when_false)
        else_stmts, else_init, else_returns = self._lower_block(
            node.orelse,
            init_vars=cur_init,
            declared_in_scope=cur_declared,
            in_nested_branch=True,
        )

        # After the `if`, keep facts that hold on every path that reaches this point.
        else_narrow = self.narrowed
        if body_returns:
            self.narrowed = else_narrow
        elif else_returns:
            self.narrowed = body_narrow
        else:
            self.narrowed = {k: v for k, v in body_narrow.items() if else_narrow.get(k) == v}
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
        self._forget_narrowing([node])
        saved_narrow = dict(self.narrowed)
        if isinstance(node.test, ast.Constant) and node.test.value:
            test: Expr = ConstExpr(True, Type.BOOL)
        else:
            test = self._lower_bool_condition(node.test, cur_init)
        self._learn(self._facts(node.test)[0])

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

    def _changed_set(self, node: ast.stmt, cur_init: set[str]) -> ast.stmt:
        """`a |= b` gives `a` a new value if it is a `frozenset`, and changes other sets."""
        if not isinstance(node, ast.AugAssign) or place_key(node.target) is None:
            return node
        read = copy.deepcopy(node.target)
        read.ctx = ast.Load()
        kind = self._lower_expr_or_none(read, cur_init)
        method = _SET_UPDATES.get(type(node.op))
        if type(kind) is SetType and method is not None:
            if not isinstance(self._lower_expr_or_none(node.value, cur_init), SetType):
                return node
            call = ast.Call(ast.Attribute(read, method, ast.Load()), [node.value], [])
            return ast.fix_missing_locations(ast.copy_location(ast.Expr(call), node))
        if not isinstance(kind, FrozenSetType):
            return node
        value = ast.BinOp(read, node.op, node.value)
        made = ast.copy_location(ast.Assign([node.target], value), node)
        return ast.fix_missing_locations(made)

    def _over_rows(self, node: ast.For, cur_init: set[str]) -> ast.For | None:
        """`for row in a`, `enumerate(a)` or `zip(a, b)` for 2-D arrays as a loop over indexes."""
        call = node.iter
        name = ast.unparse(call.func) if isinstance(call, ast.Call) else ""
        sources = call.args if isinstance(call, ast.Call) else [call]
        if name not in ("", "enumerate", "zip") or any(place_key(s) is None for s in sources):
            return None
        if isinstance(call, ast.Call) and call.keywords or not sources:
            return None
        if name == "enumerate" and len(sources) != 1:
            return None
        types = [self._lower_expr_or_none(s, cur_init) for s in sources]
        if not any(isinstance(t, ArrayType) and t.ndim == 2 for t in types):
            return None
        if not all(isinstance(t, (ArrayType, ListType)) for t in types):
            return None
        used = {n.id for s in sources for n in ast.walk(s) if isinstance(n, ast.Name)}
        changed = {
            n.id
            for s in [node.target, *node.body]
            for n in ast.walk(s)
            if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)
        }
        if used & changed:
            raise self._err(node, "The loop gives a new value to the array that it goes through")
        self.row_loops += 1
        index = f"__pyrs_row{self.row_loops}"
        at = ast.Name(index, ast.Load())
        rows: list[ast.expr] = [ast.Subscript(s, at, ast.Load()) for s in sources]
        value: ast.expr = rows[0] if not name else ast.Tuple(rows, ast.Load())
        if name == "enumerate":
            value = ast.Tuple([at, rows[0]], ast.Load())
        sizes: list[ast.expr] = [
            ast.Call(ast.Name("len", ast.Load()), [copy.deepcopy(s)], []) for s in sources
        ]
        stop = sizes[0]
        if len(sizes) > 1:
            stop = ast.Call(ast.Name("min", ast.Load()), sizes, [])
        count = ast.Call(ast.Name("range", ast.Load()), [stop], [])
        assigned: list[ast.stmt] = [ast.Assign([node.target], value)]
        if isinstance(node.target, ast.Tuple) and isinstance(value, ast.Tuple):
            if len(node.target.elts) != len(value.elts):
                raise self._err(node.target, "The loop needs one variable for each value")
            pairs = zip(node.target.elts, value.elts, strict=True)
            assigned = [ast.Assign([t], v) for t, v in pairs]
        body = [*assigned, *node.body]
        made = ast.For(ast.Name(index, ast.Store()), count, body, node.orelse)
        for n in ast.walk(made):
            if isinstance(n, (ast.expr, ast.stmt)) and not hasattr(n, "lineno"):
                ast.copy_location(n, node)
        return made

    def _sort_objects(self, call: ast.expr, cur_init: set[str]) -> ast.Assign | None:
        """`xs.sort()` as `xs = sorted(xs)` where the elements are objects."""
        if not isinstance(call, ast.Call) or not isinstance(call.func, ast.Attribute):
            return None
        items = call.func.value
        if call.func.attr != "sort" or call.args or place_key(items) is None:
            return None
        ty = self._lower_expr_or_none(items, cur_init)
        if not isinstance(ty, ListType) or not isinstance(ty.elem, ClassType) or ty.elem.ordered:
            return None
        store = ast.Subscript(copy.deepcopy(items), ast.Slice(), ast.Store())
        value = ast.Call(ast.Name("sorted", ast.Load()), [items], call.keywords)
        made = ast.copy_location(ast.Assign([store], value), call)
        made.pyrs_reorders = True  # type: ignore[attr-defined]
        return ast.fix_missing_locations(made)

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

        by_row = self._over_rows(node, cur_init)
        if by_row is not None:
            node = by_row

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
                key_is_mut=self._is_mutated_in_scope(k_name, body_stmts),
                val_is_mut=self._is_mutated_in_scope(v_name, body_stmts),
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
            it_expr = self._lower_iterable(node.iter.args[0], cur_init)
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
                idx_is_mut=self._is_mutated_in_scope(i_name, body_stmts),
                val_is_mut=self._is_mutated_in_scope(x_name, body_stmts),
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
                it_e = self._lower_iterable(raw_it, cur_init)
                assert isinstance(it_e.ty, ListType)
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
                is_muts=tuple(self._is_mutated_in_scope(n, body_stmts) for n in t_names),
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
                is_mut=self._is_mutated_in_scope(target, body_stmts),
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
        iterable = self._lower_sequence(raw_iter_node, cur_init)
        if not isinstance(iterable.ty, ArrayType):
            iterable = self._as_list(iterable)
        if iterable.ty == Type.STR:
            iterable = CallExpr("list", (iterable,), ListType(Type.STR), is_builtin=True)
        elif reversed_iter and isinstance(iterable.ty, DictType):
            iterable = CallExpr("list", (iterable,), ListType(iterable.ty.key), is_builtin=True)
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
            is_mut=self._is_mutated_in_scope(target, body_stmts),
            reversed_iter=reversed_iter,
            orelse=lower_orelse(),
        )

    def _lower_bare_annotation(
        self, node: ast.AnnAssign, cur_declared: set[str]
    ) -> list[DeclLocalStmt]:
        """`x: int` fixes the type of `x`; the value follows in a later assignment."""
        if not isinstance(node.target, ast.Name):
            raise self._err(node, "Annotated assignment target must be a simple variable name")
        name = node.target.id
        self._validate_ident(name, node.target)
        ty = self._parse_annotation(node.annotation, allow_none=False)
        if self.var_types.setdefault(name, ty) != ty:
            raise self._err(
                node,
                f"Cannot redeclare variable '{name}' with type '{ty}' "
                f"(previously '{self.var_types[name]}')",
            )
        return [] if name in cur_declared else [DeclLocalStmt(name=name, ty=ty, is_mut=False)]

    def _lower_raise(self, node: ast.Raise, cur_init: set[str]) -> RaiseStmt:
        key_repr = False
        cause = node.cause
        if cause is not None and not (
            isinstance(cause, ast.Name)
            and cause.id in cur_init
            or isinstance(cause, ast.Constant)
            and cause.value is None
        ):
            # The cause only appears in tracebacks, so a caught exception or None may be dropped.
            raise self._err(cause, "'raise ... from' accepts a caught exception or None")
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
                    self._require_printable(msg_ir.ty, node.exc.args[0])
                    key_repr = exc_name == "KeyError"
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
            exc_name=exc_name,
            message=msg_ir,
            message_repr=key_repr,
            lineno=node.lineno + self.parsed.line_offset,
        )

    def _lower_try(
        self,
        node: ast.Try,
        cur_init: set[str],
        cur_declared: set[str],
    ) -> tuple[list[Stmt], set[str], bool]:
        if not node.handlers and not node.finalbody:
            raise self._err(node, "'try' requires at least one 'except' or 'finally' block")

        for block in (node.body, node.orelse, node.finalbody, *(h.body for h in node.handlers)):
            self._forget_narrowing(block)
        kept_narrow = dict(self.narrowed)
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
        all_handlers_return = True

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
                if ename not in CAUGHT_EXCEPTIONS and ename not in self.module_exceptions:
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
            self.narrowed = dict(kept_narrow)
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

        self.narrowed = dict(kept_narrow)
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
            if isinstance(self.sig.return_ty, OptionalType):
                return ReturnStmt(NoneExpr(ty=self.sig.return_ty))
            if self.sig.return_ty != Type.VOID:
                raise self._err(
                    node,
                    f"Function '{self.sig.name}' must return '{self.sig.return_ty}', not None",
                )
            return ReturnStmt(None)

        if self.sig.return_ty == Type.UNKNOWN:  # a lambda
            val = self._lower_expr(node.value, cur_init)
            self.sig = replace(self.sig, return_ty=val.ty)
            return ReturnStmt(None if val.ty == Type.VOID and isinstance(val, ConstExpr) else val)
        val = self._lower_expr(node.value, cur_init, expected_ty=self.sig.return_ty)
        self._check_returned_array(val, node)
        if self.sig.return_ty == Type.VOID:
            if val.ty == Type.VOID:
                return ReturnStmt(None if isinstance(val, ConstExpr) else val)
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
            elif isinstance(stmt, PlaceAssignStmt):
                root = place_root(stmt.place)
                if root is not None:
                    targets.add(root)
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
        # Mutation through helper calls is added later, once parameter modes are known.
        return any(
            m.root == name
            for m in find_mutations(
                tuple(stmts), call_modes=lambda _call: (), self_mut=self._is_self_mut
            )
        )

    def _is_self_mut(self, class_name: str, method: str) -> bool:
        meta = self.module_classes.get(class_name)
        sig = meta.methods.get(method) if meta is not None else None
        return sig is not None and sig.self_mut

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
                needs_value = any(
                    isinstance(t, TryStmt) and stmt.name in self._assigned_targets([t])
                    for t in walk(tuple(rest))
                )
                result.append(
                    DeclLocalStmt(
                        name=stmt.name,
                        ty=stmt.ty,
                        is_mut=needs_value or stmt.name in self.mutated_vars,
                        needs_value=needs_value,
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
