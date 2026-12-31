"""Statement and control-flow code emission mixin."""

from __future__ import annotations

from collections.abc import Sequence

from pyrs.codegen.exprs import _is_char_list
from pyrs.codegen.helpers import (
    EXC_TO_VARIANT,
    _mut,
    _rust_ident,
    _rust_str,
    _strip_outer_parens,
)
from pyrs.frontend.types import CAUGHT_EXCEPTIONS
from pyrs.frontend.updating import updated_argument
from pyrs.ir import (
    ArrayType,
    AssertStmt,
    AssignStmt,
    AugAssignStmt,
    BinOpExpr,
    BinOpKind,
    BreakStmt,
    ClassType,
    ConstExpr,
    ContinueStmt,
    DeclLocalStmt,
    DelSubscriptStmt,
    DequeType,
    DictType,
    Expr,
    ExprStmt,
    FieldAccessExpr,
    FieldAssignStmt,
    ForDictItemsStmt,
    ForEachStmt,
    ForEnumerateStmt,
    ForRangeStmt,
    ForZipStmt,
    IfStmt,
    IndexAssignStmt,
    IndexExpr,
    IndexFieldAssignStmt,
    ListType,
    MethodCallExpr,
    OptionalType,
    ParamMode,
    PassStmt,
    PlaceAssignStmt,
    PyrsType,
    RaiseStmt,
    ReplaceStmt,
    ReturnStmt,
    SetType,
    SliceExpr,
    Stmt,
    TryStmt,
    TupleLitExpr,
    TupleType,
    TupleUnpackStmt,
    Type,
    UnionType,
    UnwrapOptExpr,
    VarExpr,
    WhileStmt,
    place_root,
    walk,
)

_WITH_ELSE = (
    WhileStmt,
    ForRangeStmt,
    ForEachStmt,
    ForEnumerateStmt,
    ForZipStmt,
    ForDictItemsStmt,
)


def _is_cheap_key(key: Expr) -> bool:
    """Keys that may be evaluated twice without side effects or extra failures."""
    if isinstance(key, TupleLitExpr):
        return all(_is_cheap_key(e) for e in key.elements)
    return isinstance(key, (VarExpr, ConstExpr))


class _StmtsMixin:
    """Statement and control-flow code emission mixin."""

    @staticmethod
    def _set_helper(ty: PyrsType) -> str:
        return "py_deque_set" if isinstance(ty, DequeType) else "py_list_set"

    def _with_location(self, msg_code: str, has_message: bool, lineno: int | None) -> str:
        """Append `file:line` to an error message when source locations are switched on."""
        if not self._source_locations or lineno is None or not self.module.source_filename:
            return msg_code
        loc = _rust_str(f"{self.module.source_filename}:{lineno}")
        return f'format!("{{}} [{{}}]", {msg_code}, {loc})' if has_message else f"{loc}.to_string()"

    def _placeholder(self, ty: PyrsType) -> str:
        """Some value of type `ty`, for a variable that is always assigned before it is read."""
        simple = {Type.INT: "0_i64", Type.FLOAT: "0.0_f64", Type.BOOL: "false"}
        if isinstance(ty, Type) and ty in simple:
            return simple[ty]
        if ty == Type.STR:
            return "String::new()"
        if isinstance(ty, OptionalType):
            return "None"
        if isinstance(ty, TupleType):
            return "(" + "".join(f"{self._placeholder(e)}, " for e in ty.elems) + ")"
        if isinstance(ty, UnionType):
            first = ty.variants[0]
            return f"{ty.enum_name}::{ty.variant_name(first)}({self._placeholder(first)})"
        if isinstance(ty, ClassType):
            fields = ", ".join(
                f"{_rust_ident(f.name)}: {self._placeholder(f.ty)}"
                for f in self._class_map[ty.name].fields
            )
            return f"{_rust_ident(ty.name)} {{ {fields} }}"
        return "Default::default()"

    def _emit_taken(self, stmt: AssignStmt, *, checked: bool) -> str | None:
        """`node = node.next`: move the field out, since the rest of `node` is dropped anyway."""
        if stmt.is_declaration or self._cur_param_modes.get(stmt.target) in (
            ParamMode.BORROW,
            ParamMode.BORROW_MUT,
        ):
            return None
        return self._taken_field(stmt.value, stmt.target, checked=checked)

    def _taken_field(self, place: Expr, root: str, *, checked: bool) -> str | None:
        """Code that moves an optional field out of the variable `root`."""
        wanted = place if isinstance(place, UnwrapOptExpr) else None
        if wanted is not None:
            place = wanted.value
        if (
            not isinstance(place, FieldAccessExpr)
            or not isinstance(place.ty, OptionalType)
            or place_root(place) != root
        ):
            return None
        taken = f"({self._emit_place_mut(place, checked=checked)}).take()"
        if wanted is None:
            return taken
        return self._prop(f"{taken}.ok_or_else(|| {self._none_error(wanted)})")

    def _emit_stmt(self, stmt: Stmt, *, indent: int, checked: bool) -> list[str]:
        saved = self._expr_mutated
        # A loop may keep a reference to what it iterates over while its body runs.
        parts: object = stmt
        if isinstance(stmt, (IfStmt, WhileStmt)):
            parts = stmt.test
        elif isinstance(stmt, TryStmt):
            parts = ()
        self._expr_mutated = self._changed_inside(parts)
        outer = self._texts
        texts = {name: self._next_tmp("text") for name in self._texts_to_index(stmt)}
        self._texts = outer | texts
        try:
            lines = self._emit_with_given(stmt, indent=indent, checked=checked)
        finally:
            self._expr_mutated = saved
            self._texts = outer
        code = "\n".join(lines) if texts else ""
        refs = {
            tmp: self._emit_ref_expr(VarExpr(name, Type.STR), checked=checked)
            for name, tmp in texts.items()
        }
        used = [tmp for tmp in texts.values() if f"{tmp}." in code]
        if used:
            self._use_helper("PyText")
        return [f"{' ' * indent}let {tmp} = PyText::new({refs[tmp]});" for tmp in used] + lines

    def _emit_with_given(self, stmt: Stmt, *, indent: int, checked: bool) -> list[str]:
        if isinstance(stmt, (FieldAssignStmt, PlaceAssignStmt)):
            given = updated_argument(stmt)
            arg = given[0].args[given[1]] if given is not None else None
            root = place_root(arg) if arg is not None else None
            borrowed = (ParamMode.BORROW, ParamMode.BORROW_MUT)
            if arg is not None and root and self._cur_param_modes.get(root) not in borrowed:
                self._given = (arg, root)
                try:
                    return self._emit_statement(stmt, indent=indent, checked=checked)
                finally:
                    self._given = None
        return self._emit_statement(stmt, indent=indent, checked=checked)

    def _emit_statement(self, stmt: Stmt, *, indent: int, checked: bool) -> list[str]:
        pad = " " * indent

        if isinstance(stmt, DeclLocalStmt):
            mut_kw = _mut(stmt.name, stmt.is_mut)
            decl = f"{pad}let {mut_kw}{_rust_ident(stmt.name)}: {stmt.ty.rust_type()}"
            if stmt.needs_value:
                allow = f"{pad}#[allow(unused_assignments)]"
                return [allow, f"{decl} = {self._placeholder(stmt.ty)};"]
            return [f"{decl};"]

        if isinstance(stmt, AssignStmt) and stmt.target in self._cursors:
            ref = _strip_outer_parens(self._emit_ref_expr(stmt.value, checked=checked))
            ident = _rust_ident(stmt.target)
            if stmt.is_declaration:
                mut_kw = _mut(stmt.target, stmt.is_mut)
                return [f"{pad}let {mut_kw}{ident}: &{stmt.target_ty.rust_type()} = {ref};"]
            return [f"{pad}{ident} = {ref};"]

        if isinstance(stmt, AssignStmt):
            if stmt.is_declaration and not stmt.is_mut and self._bindings.get(stmt.target) == 1:
                char = self._char_of(stmt.value, checked=checked)
                if char is not None and stmt.target_ty == Type.STR:
                    self._chars |= {stmt.target}
                    return [f"{pad}let {_rust_ident(stmt.target)}: char = {char};"]
            taken = self._emit_taken(stmt, checked=checked)
            if taken is not None:
                return [f"{pad}{_rust_ident(stmt.target)} = {taken};"]
            val_code = self._emit_expr(stmt.value, checked=checked)
            if not isinstance(stmt.value, TupleLitExpr):
                val_code = _strip_outer_parens(val_code)
            ident = _rust_ident(stmt.target)
            if stmt.target in self._fn_globals_written:
                return [f"{pad}*__g_{ident} = {val_code};"]
            if stmt.is_declaration:
                mut_kw = _mut(stmt.target, stmt.is_mut)
                return [f"{pad}let {mut_kw}{ident}: {stmt.target_ty.rust_type()} = {val_code};"]
            return [f"{pad}{ident} = {val_code};"]

        if isinstance(stmt, FieldAssignStmt):
            ident = _rust_ident(stmt.target)
            fname = _rust_ident(stmt.field_name)
            if (
                not stmt.is_boxed
                and isinstance(stmt.value, BinOpExpr)
                and stmt.value.op in (BinOpKind.ADD, BinOpKind.SUB, BinOpKind.MULT)
                and isinstance(stmt.value.left, FieldAccessExpr)
                and isinstance(stmt.value.left.receiver, VarExpr)
                and stmt.value.left.receiver.name == stmt.target
                and stmt.value.left.field_name == stmt.field_name
                and (not checked or stmt.field_ty == Type.FLOAT)
            ):
                rhs = _strip_outer_parens(self._emit_expr(stmt.value.right, checked=checked))
                return [f"{pad}{ident}.{fname} {stmt.value.op.value}= {rhs};"]
            val_code = _strip_outer_parens(self._emit_expr(stmt.value, checked=checked))
            if stmt.is_boxed:
                return [f"{pad}{ident}.{fname} = {self._boxed(stmt.field_ty)}::new({val_code});"]
            return [f"{pad}{ident}.{fname} = {val_code};"]

        if isinstance(stmt, IndexFieldAssignStmt):
            mut_ref = self._emit_mut_ref_var(stmt.target)
            pre_idx, idx_code = self._hoist(stmt.index, checked=checked)
            fname = _rust_ident(stmt.field_name)
            helper = self._use_helper("py_list_get_mut")
            if (
                not stmt.is_boxed
                and isinstance(stmt.value, BinOpExpr)
                and stmt.value.op in (BinOpKind.ADD, BinOpKind.SUB, BinOpKind.MULT)
                and isinstance(stmt.value.left, FieldAccessExpr)
                and isinstance(stmt.value.left.receiver, IndexExpr)
                and isinstance(stmt.value.left.receiver.value, VarExpr)
                and stmt.value.left.receiver.value.name == stmt.target
                and stmt.value.left.field_name == stmt.field_name
                and (not checked or stmt.field_ty == Type.FLOAT)
            ):
                rhs = _strip_outer_parens(self._emit_expr(stmt.value.right, checked=checked))
                tmp_v = self._next_tmp("rhs")
                elem_ref = self._prop(f"{helper}({mut_ref}, {idx_code})")
                return [
                    f"{pad}let {tmp_v} = {rhs};",
                    *([f"{pad}{pre_idx.strip()}"] if pre_idx else []),
                    f"{pad}({elem_ref}).{fname} {stmt.value.op.value}= {tmp_v};",
                ]
            val_code = _strip_outer_parens(self._emit_expr(stmt.value, checked=checked))
            tmp_val = self._next_tmp("val")
            elem_ref = self._prop(f"{helper}({mut_ref}, {idx_code})")
            if stmt.is_boxed:
                return [
                    f"{pad}let {tmp_val} = {val_code};",
                    *([f"{pad}{pre_idx.strip()}"] if pre_idx else []),
                    f"{pad}({elem_ref}).{fname} = {self._boxed(stmt.field_ty)}::new({tmp_val});",
                ]
            return [
                f"{pad}let {tmp_val} = {val_code};",
                *([f"{pad}{pre_idx.strip()}"] if pre_idx else []),
                f"{pad}({elem_ref}).{fname} = {tmp_val};",
            ]

        if isinstance(stmt, DelSubscriptStmt):
            owner_expr = VarExpr(stmt.target, stmt.container_ty)
            if isinstance(stmt.container_ty, ListType):
                gone = MethodCallExpr(owner_expr, "del_at", (stmt.index,), Type.VOID)
                return [f"{pad}{self._emit_method_call(gone, checked=checked)};"]
            value_ty = stmt.container_ty.value  # type: ignore[union-attr]
            pop = MethodCallExpr(owner_expr, "pop", (stmt.index,), value_ty)
            return [f"{pad}let _ = {self._emit_method_call(pop, checked=checked)};"]

        if isinstance(stmt, ReplaceStmt):
            code = self._taken_field(stmt.value, stmt.target, checked=checked)
            if code is None:
                code = _strip_outer_parens(self._emit_expr(stmt.value, checked=checked))
            tmp_val = self._next_tmp("val")
            declared = f"{pad}let {tmp_val}: {stmt.target_ty.rust_type()} = {code};"
            return [declared, f"{pad}*{_rust_ident(stmt.target)} = {tmp_val};"]

        if isinstance(stmt, PlaceAssignStmt) and isinstance(stmt.place, IndexExpr):
            element = self._row_element(stmt.place.value, stmt.place.index)
            if element is not None:
                value = _strip_outer_parens(self._emit_expr(stmt.value, checked=checked))
                return [f"{pad}{element} = {value};"]

        if isinstance(stmt, PlaceAssignStmt):
            val_ty = stmt.value.ty.rust_type()
            tmp_val = self._next_tmp("val")
            val_code = _strip_outer_parens(self._emit_expr(stmt.value, checked=checked))
            lines = [f"{pad}let {tmp_val}: {val_ty} = {val_code};"]
            if isinstance(stmt.place, FieldAccessExpr):
                owner = self._emit_place_mut(stmt.place.receiver, checked=checked)
                stored = (
                    f"{self._boxed(stmt.place.ty)}::new({tmp_val})"
                    if stmt.place.is_boxed
                    else tmp_val
                )
                return [
                    *lines,
                    f"{pad}({owner}).{_rust_ident(stmt.place.field_name)} = {stored};",
                ]
            owner = self._emit_place_mut(stmt.place.value, checked=checked)
            pre, idx_code = self._hoist(stmt.place.index, checked=checked)
            if isinstance(stmt.place.value.ty, ListType):
                helper = self._use_helper(self._set_helper(stmt.place.value.ty))
                store = self._prop(f"{helper}({owner}, {idx_code}, {tmp_val})")
            else:
                store = f"let _ = ({owner}).insert({idx_code}, {tmp_val})"
            return [*lines, f"{pad}{{ {pre}{store}; }}"]

        if isinstance(stmt, IndexAssignStmt):
            ident = _rust_ident(stmt.target)
            element = self._row_element(VarExpr(stmt.target, stmt.container_ty), stmt.index)
            if element is not None:
                value = _strip_outer_parens(self._emit_expr(stmt.value, checked=checked))
                return [f"{pad}{element} = {value};"]
            val_code = _strip_outer_parens(self._emit_expr(stmt.value, checked=checked))
            tmp_val = self._next_tmp("val")
            if not isinstance(stmt.container_ty, ArrayType):
                pre_idx, idx_code = self._hoist(stmt.index, checked=checked)
                pre_lines = [f"{pad}{pre_idx.strip()}"] if pre_idx else []
            if isinstance(stmt.container_ty, ListType):
                helper = self._use_helper(self._set_helper(stmt.container_ty))
                mut_ref = self._emit_mut_ref_var(stmt.target)
                call = self._prop(f"{helper}({mut_ref}, {idx_code}, {tmp_val})")
                return [
                    f"{pad}let {tmp_val} = {val_code};",
                    *pre_lines,
                    f"{pad}{call};",
                ]
            if isinstance(stmt.container_ty, DictType):
                # Fast-path counter/accumulator pattern: `d[k] = d.get(k, init) + delta`
                # Avoids double lookup and avoids cloning `k` on every hit.
                if (
                    isinstance(stmt.value, BinOpExpr)
                    and stmt.value.op in (BinOpKind.ADD, BinOpKind.SUB)
                    and stmt.container_ty.value in (Type.INT, Type.FLOAT)
                    and isinstance(stmt.value.left, MethodCallExpr)
                    and stmt.value.left.method == "get"
                    and isinstance(stmt.value.left.receiver, VarExpr)
                    and stmt.value.left.receiver.name == stmt.target
                    and stmt.value.left.args[0] == stmt.index
                    and _is_cheap_key(stmt.index)
                    and not any(
                        isinstance(n, VarExpr) and n.name == stmt.target
                        for n in walk((stmt.index, stmt.value.left.args[1], stmt.value.right))
                    )
                ):
                    k_ref = (
                        self._emit_str_arg(stmt.index, checked=checked)
                        if stmt.index.ty == Type.STR
                        else self._emit_ref_expr(stmt.index, checked=checked)
                    )
                    k_owned = _strip_outer_parens(self._emit_expr(stmt.index, checked=checked))
                    init_c = _strip_outer_parens(
                        self._emit_expr(stmt.value.left.args[1], checked=checked)
                    )
                    delta_c = _strip_outer_parens(
                        self._emit_expr(stmt.value.right, checked=checked)
                    )
                    slot = self._next_tmp("entry")
                    if checked and stmt.container_ty.value == Type.INT:
                        h = self._use_helper(
                            "py_checked_add" if stmt.value.op == BinOpKind.ADD else "py_checked_sub"
                        )
                        upd = f"*{slot} = {self._prop(f'{h}(*{slot}, {delta_c})')};"
                        ins_val = self._prop(f"{h}({init_c}, {delta_c})")
                    else:
                        op_s = stmt.value.op.value
                        upd = f"*{slot} {op_s}= {delta_c};"
                        ins_val = f"{init_c} {op_s} {delta_c}"
                    return [
                        f"{pad}if let Some({slot}) = {ident}.get_mut({k_ref}) {{",
                        f"{pad}    {upd}",
                        f"{pad}}} else {{",
                        f"{pad}    {ident}.insert({k_owned}, {ins_val});",
                        f"{pad}}}",
                    ]
                return [
                    f"{pad}let {tmp_val} = {val_code};",
                    *pre_lines,
                    f"{pad}{ident}.insert({idx_code}, {tmp_val});",
                ]
            if isinstance(stmt.container_ty, ArrayType):
                cast_val = tmp_val
                if stmt.container_ty.dtype == "f32":
                    cast_val = f"({tmp_val} as f32)"
                elif stmt.container_ty.dtype == "i32":
                    cast_val = f"({tmp_val} as i32)"
                if stmt.container_ty.ndim == 1:
                    helper = self._use_helper("py_arr1_set")
                    pre, idx_code = self._hoist(stmt.index, checked=checked)
                    call = self._prop(f"{helper}({ident}.view_mut(), {idx_code}, {cast_val})")
                    return [f"{pad}let {tmp_val} = {val_code};", f"{pad}{{ {pre}{call}; }}"]
                assert isinstance(stmt.index, TupleLitExpr) and len(stmt.index.elements) == 2
                pre0, i0 = self._hoist(stmt.index.elements[0], checked=checked)
                pre1, i1 = self._hoist(stmt.index.elements[1], checked=checked)
                helper = self._use_helper("py_arr2_set")
                call = self._prop(f"{helper}({ident}.view_mut(), {i0}, {i1}, {cast_val})")
                return [f"{pad}let {tmp_val} = {val_code};", f"{pad}{{ {pre0}{pre1}{call}; }}"]
            raise AssertionError(f"Unsupported index assignment container: {stmt.container_ty!r}")

        if isinstance(stmt, TupleUnpackStmt):
            tmp = self._next_tmp("unpack")
            val_code = self._emit_expr(stmt.value, checked=checked)
            lines = [f"{pad}let {tmp} = {val_code};"]
            for idx, (target, ty, is_decl, is_mut) in enumerate(
                zip(
                    stmt.targets,
                    stmt.target_tys,
                    stmt.is_declarations,
                    stmt.is_muts,
                    strict=True,
                )
            ):
                ident = _rust_ident(target)
                field_access = f"{tmp}.{idx}"
                if is_decl:
                    mut_kw = _mut(target, is_mut)
                    lines.append(f"{pad}let {mut_kw}{ident}: {ty.rust_type()} = {field_access};")
                else:
                    lines.append(f"{pad}{ident} = {field_access};")
            return lines

        if isinstance(stmt, AugAssignStmt):
            ident = _rust_ident(stmt.target)
            is_glob = stmt.target in self._fn_globals_written
            place = f"(*__g_{ident})" if is_glob else ident
            if isinstance(stmt.target_ty, ListType) and stmt.op == BinOpKind.ADD:
                grow = MethodCallExpr(
                    VarExpr(stmt.target, stmt.target_ty), "extend", (stmt.value,), Type.VOID
                )
                return [f"{pad}{self._emit_method_call(grow, checked=checked)};"]
            if stmt.target_ty == Type.STR and stmt.op == BinOpKind.ADD:
                char = self._char_of(stmt.value, checked=checked)
                if char is not None:
                    return [f"{pad}{place}.push({char});"]
                if isinstance(stmt.value, (ConstExpr, SliceExpr)):
                    part = self._emit_str_view(stmt.value, checked=checked)
                    return [f"{pad}{place}.push_str({part});"]
            rhs = _strip_outer_parens(self._emit_expr(stmt.value, checked=checked))
            if stmt.target_ty == Type.STR and stmt.op == BinOpKind.ADD:
                return [f"{pad}{place}.push_str(&({rhs}));"]
            if (
                not checked
                and stmt.target_ty == Type.INT
                and stmt.op
                in (
                    BinOpKind.ADD,
                    BinOpKind.SUB,
                    BinOpKind.MULT,
                    BinOpKind.BIT_AND,
                    BinOpKind.BIT_OR,
                    BinOpKind.BIT_XOR,
                )
            ):
                return [f"{pad}{place} {stmt.op.value}= {rhs};"]
            if stmt.target_ty == Type.FLOAT and stmt.op in (
                BinOpKind.ADD,
                BinOpKind.SUB,
                BinOpKind.MULT,
            ):
                rhs_f = f"({rhs} as f64)" if stmt.value.ty == Type.INT else rhs
                return [f"{pad}{place} {stmt.op.value}= {rhs_f};"]
            synthetic = BinOpExpr(
                op=stmt.op,
                left=VarExpr(stmt.target, stmt.target_ty),
                right=stmt.value,
                ty=stmt.target_ty,
            )
            val_code = self._emit_expr(synthetic, checked=checked)
            return [f"{pad}{place} = {val_code};"]

        if isinstance(stmt, IfStmt):
            cond = _strip_outer_parens(self._emit_expr(stmt.test, checked=checked))
            lines = [f"{pad}if {cond} {{"]
            for s in stmt.body:
                lines.extend(self._emit_stmt(s, indent=indent + 4, checked=checked))
            if stmt.orelse:
                if len(stmt.orelse) == 1 and isinstance(stmt.orelse[0], IfStmt):
                    elif_lines = self._emit_stmt(stmt.orelse[0], indent=indent, checked=checked)
                    elif_lines[0] = f"{pad}}} else {elif_lines[0].lstrip()}"
                    lines.extend(elif_lines)
                    return lines
                lines.append(f"{pad}}} else {{")
                for s in stmt.orelse:
                    lines.extend(self._emit_stmt(s, indent=indent + 4, checked=checked))
            lines.append(f"{pad}}}")
            return lines

        if isinstance(stmt, WhileStmt):
            if stmt.test == ConstExpr(True, Type.BOOL):
                # `loop` lets rustc see that code after it is only reached through `break`.
                return self._emit_loop_with_orelse(
                    f"{pad}loop {{", stmt, stmt.body, (), indent=indent, checked=checked
                )
            cond = _strip_outer_parens(self._emit_expr(stmt.test, checked=checked))
            return self._emit_loop_with_orelse(
                f"{pad}while {cond} {{",
                stmt,
                stmt.body,
                stmt.orelse,
                indent=indent,
                checked=checked,
            )

        if isinstance(stmt, ForRangeStmt):
            if id(stmt) not in self._slow_loops:
                rows = self._emit_row_loop(stmt, indent=indent, checked=checked)
                if rows is not None:
                    return rows
            target = _rust_ident(stmt.target)
            mut_kw = _mut(stmt.target, stmt.is_mut)
            start_code = self._emit_expr(stmt.start, checked=checked)
            stop_code = self._emit_expr(stmt.stop, checked=checked)
            if stmt.step is None:
                iter_code = f"{start_code}..{stop_code}"
            elif (
                isinstance(stmt.step, ConstExpr)
                and isinstance(stmt.step.value, int)
                and stmt.step.value > 0
            ):
                iter_code = f"({start_code}..{stop_code}).step_by({stmt.step.value}usize)"
            else:
                self._use_helper("PyRange")
                step_code = self._emit_expr(stmt.step, checked=checked)
                iter_code = self._prop(f"PyRange::new({start_code}, {stop_code}, {step_code})")

            if stmt.step is None and self._poll(stmt) and not self._has_long_parts(stmt):
                # Counting each of these short steps would take longer than the steps.
                part = self._next_tmp("part")
                parts = f"{self._use_helper('PyParts')}::new({start_code}, {stop_code})"
                return self._emit_loop_with_orelse(
                    f"{pad}for {mut_kw}{target} in {part} {{",
                    stmt,
                    stmt.body,
                    stmt.orelse,
                    indent=indent,
                    checked=checked,
                    parts=(part, parts),
                )

            return self._emit_loop_with_orelse(
                f"{pad}for {mut_kw}{target} in {iter_code} {{",
                stmt,
                stmt.body,
                stmt.orelse,
                indent=indent,
                checked=checked,
            )

        if isinstance(stmt, ForEachStmt):
            target = _rust_ident(stmt.target)
            mut_kw = _mut(stmt.target, stmt.is_mut)
            if _is_char_list(stmt.iterable):
                char = not stmt.is_mut and self._binds_char(stmt.target, stmt.iterable)
                src = self._emit_comp_iter_source(stmt.iterable, checked=checked, borrow=char)
                if self._changed_in(stmt.body, stmt.iterable.args[0]):
                    src = f"({src}).collect::<Vec<_>>().into_iter()"
                rev = ".rev()" if stmt.reversed_iter else ""
                if char:
                    self._chars |= {stmt.target}
                return self._emit_loop_with_orelse(
                    f"{pad}for {mut_kw}{target} in {src}{rev} {{",
                    stmt,
                    stmt.body,
                    stmt.orelse,
                    indent=indent,
                    checked=checked,
                )
            setup: list[str] = []
            if isinstance(stmt.iterable.ty, ListType):
                setup, iter_ref, changed = self._loop_source(
                    stmt.body, stmt.iterable, pad=pad, checked=checked
                )
            else:
                iter_ref = self._emit_ref_expr(stmt.iterable, checked=checked)
                changed = self._changed_in(stmt.body, stmt.iterable)
            if changed:
                if isinstance(stmt.iterable.ty, DictType):
                    return self._emit_loop_with_orelse(
                        f"{pad}for {mut_kw}{target} in "
                        f"({iter_ref}).keys().cloned().collect::<Vec<_>>() {{",
                        stmt,
                        stmt.body,
                        stmt.orelse,
                        indent=indent,
                        checked=checked,
                    )
                if isinstance(stmt.iterable.ty, ListType):
                    # Index like CPython's list iterator so the body sees live contents.
                    pos = self._next_tmp("pos")
                    first = f"({iter_ref}).len()" if stmt.reversed_iter else "0_usize"
                    step = f"{pos} += 1;"
                    get = f"({iter_ref}).get({pos}).cloned()"
                    if stmt.reversed_iter:
                        step = f"{pos} -= 1;"
                        get = f"{pos}.checked_sub(1).and_then(|__i| ({iter_ref}).get(__i).cloned())"
                    return [
                        *setup,
                        f"{pad}let mut {pos} = {first};",
                        *self._emit_loop_with_orelse(
                            f"{pad}while let Some({mut_kw}{target}) = {get} {{",
                            stmt,
                            stmt.body,
                            stmt.orelse,
                            indent=indent,
                            checked=checked,
                            body_prefix=[f"{pad}    {step}"],
                        ),
                    ]
            borrow_var = (
                not stmt.is_mut
                and not stmt.target_ty.is_copy
                and (
                    not stmt.target_ty.is_move_type
                    or self._only_reads(stmt.target, stmt.target_ty, stmt.iterable, stmt.body)
                )
                and isinstance(stmt.iterable.ty, (ListType, SetType, DictType))
            )
            if isinstance(stmt.iterable.ty, ListType):
                rev = ".rev()" if stmt.reversed_iter else ""
                if borrow_var:
                    iter_code = f"({iter_ref}).iter(){rev}"
                elif stmt.target_ty.is_copy:
                    iter_code = f"({iter_ref}).iter(){rev}.copied()"
                else:
                    iter_code = f"({iter_ref}).iter(){rev}.cloned()"
            elif isinstance(stmt.iterable.ty, ArrayType):
                cast_map = ""
                if stmt.iterable.ty.dtype == "f32":
                    cast_map = ".map(|__x| __x as f64)"
                elif stmt.iterable.ty.dtype == "i32":
                    cast_map = ".map(|__x| __x as i64)"
                iter_code = f"({iter_ref}).iter().copied(){cast_map}"
            elif isinstance(stmt.iterable.ty, SetType):
                iter_code = (
                    f"({iter_ref}).iter()" if borrow_var else f"({iter_ref}).iter().cloned()"
                )
            elif isinstance(stmt.iterable.ty, DictType):
                iter_code = (
                    f"({iter_ref}).keys()" if borrow_var else f"({iter_ref}).keys().cloned()"
                )
            else:
                raise AssertionError(f"Unsupported ForEachStmt iterable: {stmt.iterable.ty!r}")
            prev_mode = self._cur_param_modes.get(stmt.target)
            if borrow_var:
                self._cur_param_modes[stmt.target] = ParamMode.BORROW
            try:
                return setup + self._emit_loop_with_orelse(
                    f"{pad}for {mut_kw}{target} in {iter_code} {{",
                    stmt,
                    stmt.body,
                    stmt.orelse,
                    indent=indent,
                    checked=checked,
                )
            finally:
                if borrow_var:
                    if prev_mode is None:
                        self._cur_param_modes.pop(stmt.target, None)
                    else:
                        self._cur_param_modes[stmt.target] = prev_mode

        if isinstance(stmt, ForEnumerateStmt):
            i_ident = _rust_ident(stmt.idx_target)
            v_ident = _rust_ident(stmt.val_target)
            i_mut = _mut(stmt.idx_target, stmt.idx_is_mut)
            v_mut = _mut(stmt.val_target, stmt.val_is_mut)
            head, iter_ref, changed = self._loop_source(
                stmt.body, stmt.iterable, pad=pad, checked=checked
            )
            raw_i = self._next_tmp("enum_i")
            start_off = ""
            if stmt.start is not None:
                offset = self._next_tmp("start")
                start_code = _strip_outer_parens(self._emit_expr(stmt.start, checked=checked))
                head.append(f"{pad}let {offset}: i64 = {start_code};")
                start_off = f" + {offset}"
            prefix = [
                f"{' ' * (indent + 4)}let {i_mut}{i_ident}: i64 = ({raw_i} as i64){start_off};"
            ]
            if changed:
                head.append(f"{pad}let mut {raw_i} = 0_usize;")
                hdr = (
                    f"{pad}while let Some({v_mut}{v_ident}) = ({iter_ref}).get({raw_i}).cloned() {{"
                )
                prefix.append(f"{pad}    {raw_i} += 1;")
            else:
                if _is_char_list(stmt.iterable):
                    char = not stmt.val_is_mut and self._binds_char(stmt.val_target, stmt.iterable)
                    source = self._emit_comp_iter_source(
                        stmt.iterable, checked=checked, borrow=char
                    )
                    if char:
                        self._chars |= {stmt.val_target}
                    if self._changed_in(stmt.body, stmt.iterable.args[0]):
                        source = f"({source}).collect::<Vec<_>>().into_iter()"
                else:
                    source = f"({iter_ref}).iter().cloned()"
                hdr = f"{pad}for ({raw_i}, {v_mut}{v_ident}) in {source}.enumerate() {{"
            return head + self._emit_loop_with_orelse(
                hdr,
                stmt,
                stmt.body,
                stmt.orelse,
                indent=indent,
                checked=checked,
                body_prefix=prefix,
            )

        if isinstance(stmt, ForZipStmt):
            sources = [
                self._loop_source(stmt.body, it, pad=pad, checked=checked) for it in stmt.iterables
            ]
            zip_setup = [line for lines, _, _ in sources for line in lines]
            iter_refs = [ref for _, ref, _ in sources]
            if any(changed for _, _, changed in sources):
                pos = self._next_tmp("pos")
                pats = [
                    f"Some({_mut(t, m)}{_rust_ident(t)})"
                    for t, m in zip(stmt.targets, stmt.is_muts, strict=True)
                ]
                gets = [f"({ir}).get({pos}).cloned()" for ir in iter_refs]
                return [
                    *zip_setup,
                    f"{pad}let mut {pos} = 0_usize;",
                    *self._emit_loop_with_orelse(
                        f"{pad}while let ({', '.join(pats)}) = ({', '.join(gets)}) {{",
                        stmt,
                        stmt.body,
                        stmt.orelse,
                        indent=indent,
                        checked=checked,
                        body_prefix=[f"{pad}    {pos} += 1;"],
                    ),
                ]
            chain = f"({iter_refs[0]}).iter().cloned()"
            for ir in iter_refs[1:]:
                chain = f"{chain}.zip(({ir}).iter().cloned())"
            # Rust's .zip() nests left-associatively: ((a, b), c)
            pat = f"{_mut(stmt.targets[0], stmt.is_muts[0])}{_rust_ident(stmt.targets[0])}"
            for t, m in zip(stmt.targets[1:], stmt.is_muts[1:], strict=True):
                pat = f"({pat}, {_mut(t, m)}{_rust_ident(t)})"
            return zip_setup + self._emit_loop_with_orelse(
                f"{pad}for {pat} in {chain} {{",
                stmt,
                stmt.body,
                stmt.orelse,
                indent=indent,
                checked=checked,
            )

        if isinstance(stmt, ForDictItemsStmt):
            k_ident = _rust_ident(stmt.key_target)
            v_ident = _rust_ident(stmt.val_target)
            k_mut = _mut(stmt.key_target, stmt.key_is_mut)
            v_mut = _mut(stmt.val_target, stmt.val_is_mut)
            dict_ref = self._emit_ref_expr(stmt.dict_expr, checked=checked)
            k_borrow = (
                not stmt.key_is_mut and not stmt.key_ty.is_copy and not stmt.key_ty.is_move_type
            )
            v_borrow = (
                not stmt.val_is_mut and not stmt.val_ty.is_copy and not stmt.val_ty.is_move_type
            )
            changed = self._changed_in(stmt.body, stmt.dict_expr)
            if changed:
                k_borrow = v_borrow = False
                iter_code = (
                    f"({dict_ref}).iter().map(|(k, v)| (k.clone(), v.clone())).collect::<Vec<_>>()"
                )
                pat = f"({k_mut}{k_ident}, {v_mut}{v_ident})"
            elif k_borrow and stmt.val_ty.is_copy and not stmt.val_is_mut:
                iter_code = f"({dict_ref}).iter()"
                pat = f"({k_ident}, &{v_ident})"
            elif k_borrow and v_borrow:
                iter_code = f"({dict_ref}).iter()"
                pat = f"({k_ident}, {v_ident})"
            else:
                k_borrow = False
                v_borrow = False
                iter_code = f"({dict_ref}).iter().map(|(k, v)| (k.clone(), v.clone()))"
                pat = f"({k_mut}{k_ident}, {v_mut}{v_ident})"
            prev_k = self._cur_param_modes.get(stmt.key_target)
            prev_v = self._cur_param_modes.get(stmt.val_target)
            if k_borrow:
                self._cur_param_modes[stmt.key_target] = ParamMode.BORROW
            if v_borrow:
                self._cur_param_modes[stmt.val_target] = ParamMode.BORROW
            try:
                return self._emit_loop_with_orelse(
                    f"{pad}for {pat} in {iter_code} {{",
                    stmt,
                    stmt.body,
                    stmt.orelse,
                    indent=indent,
                    checked=checked,
                )
            finally:
                if k_borrow:
                    if prev_k is None:
                        self._cur_param_modes.pop(stmt.key_target, None)
                    else:
                        self._cur_param_modes[stmt.key_target] = prev_k
                if v_borrow:
                    if prev_v is None:
                        self._cur_param_modes.pop(stmt.val_target, None)
                    else:
                        self._cur_param_modes[stmt.val_target] = prev_v

        if isinstance(stmt, AssertStmt):
            cond = _strip_outer_parens(self._emit_expr(stmt.test, checked=checked))
            msg_code = (
                self._emit_expr(stmt.msg, checked=checked)
                if stmt.msg is not None
                else "String::new()"
            )
            msg_code = self._with_location(msg_code, stmt.msg is not None, stmt.lineno)
            err_lines = self._raise_err_expr(
                f"CoreError::Assertion({msg_code})",
                pad=pad + "    ",
                indent=indent + 4,
                checked=checked,
            )
            return [
                f"{pad}if !({cond}) {{",
                *err_lines,
                f"{pad}}}",
            ]

        if isinstance(stmt, RaiseStmt):
            if stmt.exc_name is None:
                assert self._active_exc_var is not None
                return self._raise_err_expr(
                    f"{self._active_exc_var}.clone()", pad=pad, indent=indent, checked=checked
                )
            msg_code = (
                self._emit_expr(stmt.message, checked=checked)
                if stmt.message is not None
                else "String::new()"
            )
            msg_code = self._with_location(msg_code, stmt.message is not None, stmt.lineno)
            if stmt.exc_name in self._exc_map:
                ce = self._exc_map[stmt.exc_name]
                err_code = f"CoreError::Custom({ce.exc_id}_u32, {msg_code})"
            elif stmt.exc_name == "KeyError" and stmt.message_repr:
                err_code = f"CoreError::KeyRepr({msg_code})"
            else:
                variant = EXC_TO_VARIANT[stmt.exc_name]
                err_code = f"CoreError::{variant}({msg_code})"
            return self._raise_err_expr(err_code, pad=pad, indent=indent, checked=checked)

        if isinstance(stmt, TryStmt):
            return self._emit_try(stmt, indent=indent, checked=checked)

        if isinstance(stmt, ReturnStmt):
            if self._finally_stack:
                lines: list[str] = []
                if stmt.value is None:
                    saved_f = self._finally_stack
                    self._finally_stack = []
                    try:
                        for fb, _depth in reversed(saved_f):
                            for s in fb:
                                lines.extend(self._emit_stmt(s, indent=indent, checked=checked))
                    finally:
                        self._finally_stack = saved_f
                    lines.append(f"{pad}return Ok(());")
                    return lines
                ret_tmp = self._next_tmp("ret")
                val_code = self._emit_expr(stmt.value, checked=checked)
                if not isinstance(stmt.value, TupleLitExpr):
                    val_code = _strip_outer_parens(val_code)
                lines.append(f"{pad}let {ret_tmp} = {val_code};")
                saved_f = self._finally_stack
                self._finally_stack = []
                try:
                    for fb, _depth in reversed(saved_f):
                        for s in fb:
                            lines.extend(self._emit_stmt(s, indent=indent, checked=checked))
                finally:
                    self._finally_stack = saved_f
                lines.append(f"{pad}return Ok({ret_tmp});")
                return lines
            if stmt.value is None:
                return [f"{pad}return Ok(());"]
            val_code = self._emit_expr(stmt.value, checked=checked)
            if not isinstance(stmt.value, TupleLitExpr):
                val_code = _strip_outer_parens(val_code)
            return [f"{pad}return Ok({val_code});"]

        if isinstance(stmt, BreakStmt):
            lines = []
            active_f = [(fb, d) for fb, d in self._finally_stack if d == self._loop_depth]
            if active_f:
                saved_f = self._finally_stack
                self._finally_stack = [e for e in saved_f if e[1] != self._loop_depth]
                try:
                    for fb, _d in reversed(active_f):
                        for s in fb:
                            lines.extend(self._emit_stmt(s, indent=indent, checked=checked))
                finally:
                    self._finally_stack = saved_f
            if self._loop_break_flag is not None:
                lines.append(f"{pad}{self._loop_break_flag} = true;")
            if self._break_label is not None:
                lines.append(f"{pad}break '{self._break_label};")
            else:
                lines.append(f"{pad}break;")
            return lines

        if isinstance(stmt, ContinueStmt):
            lines = []
            active_f = [(fb, d) for fb, d in self._finally_stack if d == self._loop_depth]
            if active_f:
                saved_f = self._finally_stack
                self._finally_stack = [e for e in saved_f if e[1] != self._loop_depth]
                try:
                    for fb, _d in reversed(active_f):
                        for s in fb:
                            lines.extend(self._emit_stmt(s, indent=indent, checked=checked))
                finally:
                    self._finally_stack = saved_f
            if self._loop_label is not None:
                lines.append(f"{pad}continue '{self._loop_label};")
            else:
                lines.append(f"{pad}continue;")
            return lines

        if isinstance(stmt, PassStmt):
            return []

        if isinstance(stmt, ExprStmt):
            if isinstance(stmt.value, MethodCallExpr) and stmt.value.ty == Type.VOID:
                return [f"{pad}{self._emit_method_call(stmt.value, checked=checked)};"]
            expr_code = self._emit_expr(stmt.value, checked=checked)
            return [f"{pad}let _ = {expr_code};"]

        raise AssertionError(f"Unhandled statement node: {stmt!r}")

    def _stmts_always_exit(self, stmts: tuple[Stmt, ...]) -> bool:
        for s in stmts:
            if isinstance(s, (ReturnStmt, BreakStmt, ContinueStmt, RaiseStmt)):
                return True
            if isinstance(s, IfStmt):
                if (
                    s.orelse
                    and self._stmts_always_exit(s.body)
                    and self._stmts_always_exit(s.orelse)
                ):
                    return True
            if isinstance(s, TryStmt):
                if (
                    self._stmts_always_exit(s.body)
                    and s.handlers
                    and all(self._stmts_always_exit(h.body) for h in s.handlers)
                ):
                    return True
        return False

    def _emit_try(self, stmt: TryStmt, *, indent: int, checked: bool) -> list[str]:
        pad = " " * indent
        has_fin = bool(stmt.finalbody)
        outer_label = self._try_label
        fin_label = self._next_tmp("fin") if has_fin else None
        fin_res = self._next_tmp("fin_res") if has_fin else None
        label = self._next_tmp("try")
        res_var = self._next_tmp("try_res")
        body_exits = self._stmts_always_exit(stmt.body)
        orelse_exits = bool(stmt.orelse) and self._stmts_always_exit(stmt.orelse)
        normal_exits = body_exits or orelse_exits
        lines: list[str] = []
        inner_indent = indent
        if has_fin:
            assert fin_label is not None
            assert fin_res is not None
            lines.append(f"{pad}let {fin_res}: Result<(), CoreError> = '{fin_label}: {{")
            inner_indent = indent + 4
        ipad = " " * inner_indent
        lines.append(f"{ipad}let {res_var}: Result<(), CoreError> = '{label}: {{")

        self._try_label = label
        if has_fin:
            self._finally_stack.append((stmt.finalbody, self._loop_depth))
        try:
            for s in stmt.body:
                lines.extend(self._emit_stmt(s, indent=inner_indent + 4, checked=checked))
        finally:
            self._try_label = fin_label if has_fin else outer_label
        if stmt.orelse and not body_exits:
            for s in stmt.orelse:
                lines.extend(self._emit_stmt(s, indent=inner_indent + 4, checked=checked))
        if not normal_exits:
            lines.append(f"{ipad}    Ok(())")
        lines.append(f"{ipad}}};")

        lines.append(f"{ipad}match {res_var} {{")
        lines.append(f"{ipad}    Ok(()) => {{}}")

        has_catch_all = limit_handled = False
        for h in stmt.handlers:
            pat = self._matching_patterns(h.exc_names)
            if pat == "_":
                has_catch_all = True
                # A 64-bit limit is not an error CPython would raise, so `except Exception`
                # must not turn it into a wrong answer. Neither may it stop Ctrl-C.
                passed = "CoreError::Interrupt(_)"
                if not limit_handled:
                    passed = f"(CoreError::Limit(_) | {passed})"
                limit = self._next_tmp("limit")
                lines.append(f"{ipad}    Err({limit} @ {passed}) => {{")
                lines.extend(
                    self._raise_err_expr(
                        limit, pad=ipad + "        ", indent=inner_indent + 8, checked=checked
                    )
                )
                lines.append(f"{ipad}    }}")
            elif "CoreError::Limit" in pat:
                limit_handled = True
            err_bind = self._next_tmp("exc")
            if self._calls_python and h.exc_names and pat != "_":
                self._use_helper("python_error")
                names = ", ".join(f'"{n}"' for n in h.exc_names if n in CAUGHT_EXCEPTIONS)
                caught = f"{self._use_helper('python_error_is')}(&{err_bind}, &[{names}])"
                known = f"matches!(&{err_bind}, {pat}) || " if pat else ""
                arm_pat = f"Err({err_bind}) if {known}{caught}"
            elif not pat:
                arm_pat = f"Err({err_bind}) if false"  # nothing here raises it
            elif pat == "_":
                arm_pat = f"Err({err_bind})"
            elif " | " in pat:
                arm_pat = f"Err({err_bind} @ ({pat}))"
            else:
                arm_pat = f"Err({err_bind} @ {pat})"
            lines.append(f"{ipad}    {arm_pat} => {{")
            if h.bind_name is not None:
                lines.append(
                    f"{ipad}        let {_rust_ident(h.bind_name)}: String = {err_bind}.message();"
                )
            else:
                lines.append(f"{ipad}        let _ = &{err_bind};")
            prev_exc = self._active_exc_var
            self._active_exc_var = err_bind
            try:
                for s in h.body:
                    lines.extend(self._emit_stmt(s, indent=inner_indent + 8, checked=checked))
            finally:
                self._active_exc_var = prev_exc
            lines.append(f"{ipad}    }}")

        if not has_catch_all:
            uncaught = self._next_tmp("uncaught")
            lines.append(f"{ipad}    Err({uncaught}) => {{")
            re_lines = self._raise_err_expr(
                uncaught, pad=ipad + "        ", indent=inner_indent + 8, checked=checked
            )
            lines.extend(re_lines)
            lines.append(f"{ipad}    }}")

        lines.append(f"{ipad}}};")

        self._try_label = outer_label
        if has_fin:
            assert fin_res is not None
            self._finally_stack.pop()
            lines.append(f"{ipad}Ok(())")
            lines.append(f"{pad}}};")
            for s in stmt.finalbody:
                lines.extend(self._emit_stmt(s, indent=indent, checked=checked))
            err_fin = self._next_tmp("fin_err")
            lines.append(f"{pad}if let Err({err_fin}) = {fin_res} {{")
            lines.extend(
                self._raise_err_expr(err_fin, pad=pad + "    ", indent=indent + 4, checked=checked)
            )
            lines.append(f"{pad}}}")

        normal_exits = body_exits or (bool(stmt.orelse) and self._stmts_always_exit(stmt.orelse))
        if normal_exits and (
            not stmt.handlers or all(self._stmts_always_exit(h.body) for h in stmt.handlers)
        ):
            lines.append(f"{pad}unreachable!();")

        return lines

    def _loop_needs_label(self, stmts: tuple[Stmt, ...], *, in_try: bool = False) -> bool:
        for s in stmts:
            if isinstance(s, (BreakStmt, ContinueStmt)) and in_try:
                return True
            if isinstance(s, IfStmt):
                if self._loop_needs_label(s.body, in_try=in_try) or self._loop_needs_label(
                    s.orelse, in_try=in_try
                ):
                    return True
            elif isinstance(s, TryStmt):
                if (
                    self._loop_needs_label(s.body, in_try=True)
                    or self._loop_needs_label(s.orelse, in_try=True)
                    or any(self._loop_needs_label(h.body, in_try=True) for h in s.handlers)
                    or self._loop_needs_label(s.finalbody, in_try=in_try)
                ):
                    return True
        return False

    def _emit_loop_with_orelse(
        self,
        header: str,
        loop: Stmt,
        body: tuple[Stmt, ...],
        orelse: tuple[Stmt, ...],
        *,
        indent: int,
        checked: bool,
        body_prefix: list[str] | None = None,
        parts: tuple[str, str] | None = None,
        part_prefix: Sequence[str] = (),
    ) -> list[str]:
        """`parts` names the ranges, and where they come from, that a loop goes through in turn."""
        pad = " " * indent
        lines: list[str] = []
        flag: str | None = None
        if orelse:
            flag = self._next_tmp("broke")
            lines.append(f"{pad}let mut {flag}: bool = false;")
        loop_lbl = self._next_tmp("loop") if self._loop_needs_label(body) else None
        break_lbl = loop_lbl
        ends = [f"{pad}}}"]
        if parts is not None:
            part, source = parts
            break_lbl = self._next_tmp("parts") if self._breaks(body) else None
            label = f"'{break_lbl}: " if break_lbl is not None else ""
            poll = self._poll(loop, by=f"({part}.end - {part}.start) as u32")
            lines.append(f"{pad}{label}for {part} in {source} {{")
            lines += self._on_lines(poll, pad)
            lines += [f"{pad}    {line}" for line in part_prefix]
            header, indent = f"    {header}", indent + 4
            ends.insert(0, f"{pad}    }}")
        inner = " " * indent
        if loop_lbl is not None:
            lines.append(f"{inner}'{loop_lbl}: {header.lstrip()}")
        else:
            lines.append(header)
        if body_prefix:
            lines.extend(body_prefix)
        if parts is None:
            lines += self._on_lines(self._poll(loop), inner)
        saved = self._loop_break_flag, self._loop_label, self._break_label
        self._loop_break_flag, self._loop_label, self._break_label = flag, loop_lbl, break_lbl
        self._loop_depth += 1
        try:
            for s in body:
                lines.extend(self._emit_stmt(s, indent=indent + 4, checked=checked))
        finally:
            self._loop_depth -= 1
            self._loop_break_flag, self._loop_label, self._break_label = saved
        lines += ends
        if orelse and flag is not None:
            lines.append(f"{pad}if !{flag} {{")
            for s in orelse:
                lines.extend(self._emit_stmt(s, indent=len(pad) + 4, checked=checked))
            lines.append(f"{pad}}}")
        return lines

    @staticmethod
    def _on_lines(poll: str, pad: str) -> list[str]:
        """`if due { check?; }` as a statement of its own in the body of a loop."""
        if not poll:
            return []
        test, check = poll.rstrip().removesuffix(" }").split(" { ", 1)
        return [f"{pad}    {test} {{", f"{pad}        {check}", f"{pad}    }}"]

    def _breaks(self, stmts: tuple[Stmt, ...]) -> bool:
        """Whether `break` leaves the loop that these statements are the body of."""
        return any(
            isinstance(s, BreakStmt)
            or (isinstance(s, IfStmt) and self._breaks((*s.body, *s.orelse)))
            or (
                isinstance(s, TryStmt)
                and self._breaks(
                    (*s.body, *s.orelse, *s.finalbody, *(x for h in s.handlers for x in h.body))
                )
            )
            # The `else` of an inner loop belongs to this one.
            or (isinstance(s, _WITH_ELSE) and self._breaks(s.orelse))
            for s in stmts
        )
