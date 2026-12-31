"""Builtin, math, sorted, and generator reduction emission mixin."""

from __future__ import annotations

from pyrs.codegen.helpers import (
    _deep_ident,
    _function_ident,
    _rust_ident,
    _rust_str,
    _strip_outer_parens,
)
from pyrs.frontend.effects import are_apart
from pyrs.ir import (
    ArrayType,
    BinOpExpr,
    CallExpr,
    ClassType,
    ConstExpr,
    DictType,
    Expr,
    GenReduceExpr,
    IfExpExpr,
    IndexExpr,
    ListCompExpr,
    ListType,
    MathCallExpr,
    MethodCallExpr,
    OptionalType,
    ParamMode,
    PyrsType,
    SetType,
    SortedCallExpr,
    TupleType,
    Type,
    UnaryOpExpr,
    VarExpr,
    place_root,
    walk,
)

# math functions on integers, implemented as `py_<name>` in the runtime.
_INT_MATH = frozenset({"gcd", "lcm", "isqrt", "factorial", "comb"})

# math functions that can hit a domain or range error, mapped to the f64 method.
_CHECKED_MATH = {
    "sin": "sin",
    "cos": "cos",
    "tan": "tan",
    "asin": "asin",
    "acos": "acos",
    "sinh": "sinh",
    "cosh": "cosh",
    "exp": "exp",
    "exp2": "exp2",
    "expm1": "exp_m1",
}


# How CPython 3.14 describes the values that a function accepts.
_ACCEPTED = {
    **dict.fromkeys(("sin", "cos", "tan"), "a finite input"),
    **dict.fromkeys(("asin", "acos"), "a number in range from -1 up to 1"),
}


def _over_array(iterable: Expr) -> bool:
    return isinstance(iterable, CallExpr) and iterable.func_name == "np:list"


def is_numpy_number(expr: Expr, names: set[str]) -> bool:
    """Whether a real number is a NumPy scalar in Python, which `sum()` adds without care."""
    if isinstance(expr, IndexExpr):
        return isinstance(expr.value.ty, ArrayType)
    if isinstance(expr, VarExpr):
        return expr.name in names
    if isinstance(expr, BinOpExpr):
        return is_numpy_number(expr.left, names) or is_numpy_number(expr.right, names)
    if isinstance(expr, UnaryOpExpr):
        return is_numpy_number(expr.operand, names)
    if isinstance(expr, IfExpExpr):
        return is_numpy_number(expr.body, names) and is_numpy_number(expr.orelse, names)
    if isinstance(expr, CallExpr) and expr.is_builtin:
        if expr.func_name == "abs":
            return is_numpy_number(expr.args[0], names)
        return expr.func_name.startswith("np:")
    return False


def _was_int(expr: Expr) -> bool:
    """Whether a number is an `int`, or was one before it was made a `float`."""
    converted = isinstance(expr, CallExpr) and expr.func_name == "float" and expr.is_builtin
    return expr.ty == Type.INT or (converted and expr.args[0].ty == Type.INT)


class _BuiltinsMixin:
    """Builtin, math, sorted, and generator reduction emission mixin."""

    def _emit_math_call(self, expr: MathCallExpr, *, checked: bool) -> str:
        name = expr.name
        if name in _INT_MATH:
            args = ", ".join(self._emit_expr(a, checked=checked) for a in expr.args)
            return self._prop(f"{self._use_helper(f'py_{name}')}({args})")
        if name in ("floor", "ceil", "trunc") and expr.args[0].ty == Type.INT:
            return self._emit_expr(expr.args[0], checked=checked)
        args_f = [_strip_outer_parens(self._as_float(a, checked=checked)) for a in expr.args]
        a0 = args_f[0]
        if name in ("log", "log2", "log10"):
            check = self._use_helper("py_math_log_arg")
            method = {"log": "ln"}.get(name, name)
            num = f"{self._prop(f'{check}({a0})')}.{method}()"
            if len(args_f) == 1:
                return num
            den = f"{self._prop(f'{check}({args_f[1]})')}.ln()"
            return self._prop(f"{self._use_helper('py_div_f64')}({num}, {den})")
        if name == "trunc":
            return self._prop(f"{self._use_helper('py_float_to_i64')}({a0})")
        if name in ("sqrt", "floor", "ceil", "log1p", "pow", "fmod"):
            return self._prop(f"{self._use_helper(f'py_math_{name}')}({', '.join(args_f)})")
        if name in _CHECKED_MATH:
            tmp = self._next_tmp("m")
            helper = self._use_helper("py_math_check")
            result = f"{tmp}.{_CHECKED_MATH[name]}()"
            call = self._prop(f'{helper}({tmp}, {result}, "{_ACCEPTED.get(name, "")}")')
            return f"{{ let {tmp}: f64 = {a0}; {call} }}"
        if name in ("atan2", "hypot", "copysign"):
            return f"({a0}).{name}({args_f[1]})"
        if name == "degrees":
            return f"(({a0}) * (180.0_f64 / std::f64::consts::PI))"
        if name == "radians":
            return f"(({a0}) * (std::f64::consts::PI / 180.0_f64))"
        method = {
            "fabs": "abs",
            "isnan": "is_nan",
            "isinf": "is_infinite",
            "isfinite": "is_finite",
        }.get(name, name)
        return f"({a0}).{method}()"

    def _emit_python_call(self, expr: CallExpr, *, checked: bool) -> str:
        target, *args = expr.args
        assert isinstance(target, ConstExpr)
        module, _, name = str(target.value).rpartition(".")
        given = [
            self._emit_expr(a, checked=checked)
            if a.ty.is_copy
            else self._emit_ref_expr(a, checked=checked)
            for a in args
        ]
        passed = f"({', '.join(given)}{',' if len(given) == 1 else ''})"
        read = "Ok(())"
        if expr.ty != Type.VOID:
            read = f"Ok(pyo3::types::PyAnyMethods::extract::<{expr.ty.rust_type()}>(__v)?)"
        self._use_helper("python_error")
        call = self._use_helper("py_call_python")
        shown = "_" if expr.ty == Type.VOID else "__v"
        return self._prop(f'{call}("{module}", "{name}", {passed}, |{shown}| {read})')

    def _emit_sorted_call(self, expr: SortedCallExpr, *, checked: bool) -> str:
        assert isinstance(expr.iterable.ty, ListType)
        elem = expr.iterable.ty.elem
        it_ref = self._emit_ref_expr(expr.iterable, checked=checked)
        if expr.key_body is None or expr.key_param is None:
            tmp = self._next_tmp("sorted")
            return (
                f"{{ let mut {tmp} = (*({it_ref})).clone(); "
                f"{self._emit_sort_in_place(tmp, elem, expr.reverse, checked=checked)}; {tmp} }}"
            )
        kp = _rust_ident(expr.key_param)
        kty = expr.key_body.ty
        with self._shadowing(expr.key_param):
            kcode = self._emit_expr(expr.key_body, checked=checked)
        if expr.pick is not None:
            best = self._next_tmp("best")
            better = "is_lt" if expr.pick == "min" else "is_gt"
            replace = f"{self._ordering(kty, '&__k', '&__b.0')}.{better}()"
            if kty == Type.FLOAT:  # nothing is smaller or larger than NaN
                replace = f"__k {'<' if expr.pick == 'min' else '>'} __b.0"
            loop = (
                f"let mut {best}: Option<({kty.rust_type()}, {elem.rust_type()})> = None; "
                f"for {kp} in ({it_ref}).iter().cloned() {{ let __k = {kcode}; "
                f"if {best}.as_ref().is_none_or(|__b| {replace}) "
                f"{{ {best} = Some((__k, {kp})); }} }}"
            )
            if expr.default is not None:
                wrap = "|__b| Some(__b.1)" if expr.ty != elem else "|__b| __b.1"
                default = self._emit_copied(expr.default, checked=checked)
                return (
                    f"{{ {loop} match {best}.map({wrap}) "
                    f"{{ Some(__v) => __v, None => {default} }} }}"
                )
            found = self._prop(
                f"{best}.map(|__b| __b.1).ok_or_else(|| CoreError::Value("
                f'"{expr.pick}() iterable argument is empty".to_string()))'
            )
            return f"{{ {loop} {found} }}"
        ktmp = self._next_tmp("keyed")
        return (
            f"{{ let mut {ktmp}: Vec<({kty.rust_type()}, {elem.rust_type()})> = Vec::new(); "
            f"for {kp} in ({it_ref}).iter().cloned() {{ "
            f"let __k = {kcode}; {ktmp}.push((__k, {kp})); }} "
            f"{self._emit_sort_in_place(ktmp, kty, expr.reverse, checked=checked, field='.0')}; "
            f"{ktmp}.into_iter().map(|(_, v)| v).collect::<{expr.ty.rust_type()}>() }}"
        )

    def _emit_sort_in_place(
        self,
        target: str,
        ty: PyrsType,
        reverse: Expr | None,
        *,
        checked: bool,
        field: str = "",
    ) -> str:
        """Stable in-place sort. `reverse=True` keeps equal elements in order, as CPython does."""
        fwd = self._ordering(ty, f"&a{field}" if field else "a", f"&b{field}" if field else "b")
        nan = self._has_nan(ty, f"__x{field}")
        if nan is not None:
            check = f"({target}).len() > 1 && ({target}).iter().any(|__x| {nan})"
            check = self._prop(f"{self._use_helper('py_check_sortable')}({check})")
            sort = self._emit_sort(target, fwd, reverse, checked=checked)
            return f"{{ {check}; {sort} }}"
        return self._emit_sort(target, fwd, reverse, checked=checked)

    @classmethod
    def _has_nan(cls, ty: PyrsType, place: str) -> str | None:
        """Rust condition for a NaN in a value that is sorted; None if there cannot be one."""
        if ty == Type.FLOAT:
            return f"{place}.is_nan()"
        if isinstance(ty, TupleType):
            parts = [cls._has_nan(e, f"{place}.{i}") for i, e in enumerate(ty.elems)]
            return " || ".join(p for p in parts if p is not None) or None
        return None

    def _emit_sort(self, target: str, fwd: str, reverse: Expr | None, *, checked: bool) -> str:
        if reverse is None:
            return f"{target}.sort_by(|a, b| {fwd})"
        rev = self._emit_expr(reverse, checked=checked)
        return (
            f"if {rev} {{ {target}.sort_by(|a, b| {fwd}.reverse()) }} "
            f"else {{ {target}.sort_by(|a, b| {fwd}) }}"
        )

    def _emit_gen_reduce(self, expr: GenReduceExpr, *, checked: bool) -> str:
        target = _rust_ident(expr.target)
        borrow = self._only_reads(expr.target, expr.target_ty, expr.iterable, (expr.elt, expr.cond))
        char = self._binds_char(expr.target, expr.iterable)
        src = self._emit_comp_iter_source(expr.iterable, checked=checked, borrow=borrow or char)
        with self._shadowing(expr.target, borrowed=borrow, char=char):
            elt_code = self._emit_expr(expr.elt, checked=checked)
            cc = (
                _strip_outer_parens(self._emit_expr(expr.cond, checked=checked))
                if expr.cond is not None
                else None
            )
        target = self._mut_if_changed(expr.target, (expr.elt, expr.cond)) + target
        acc = self._next_tmp("red")
        poll = self._poll(expr)
        if expr.func == "next":
            step = f"{{ {acc} = Some({elt_code}); break; }}"
            step = f"if {cc} {step}" if cc is not None else step
            loop = f"for {target} in {src} {{ {poll}{step} }}"
            start = f"let mut {acc}: Option<{expr.ty.rust_type()}> = None;"
            if expr.default is None:
                end = f"{acc}.ok_or_else(|| CoreError::StopIteration(String::new()))"
                return f"{{ {start} {loop} {self._prop(end)} }}"
            default = self._emit_copied(expr.default, checked=checked)
            return f"{{ {start} {loop} match {acc} {{ Some(v) => v, None => {default} }} }}"
        if expr.func == "any":
            step = f"if {elt_code} {{ {acc} = true; break; }}"
            if cc is not None:
                step = f"if {cc} {{ {step} }}"
            return (
                f"{{ let mut {acc}: bool = false; for {target} in {src} {{ {poll}{step} }} {acc} }}"
            )
        if expr.func == "all":
            step = f"if !({elt_code}) {{ {acc} = false; break; }}"
            if cc is not None:
                step = f"if {cc} {{ {step} }}"
            return (
                f"{{ let mut {acc}: bool = true; for {target} in {src} {{ {poll}{step} }} {acc} }}"
            )
        # sum
        zero = "0.0_f64" if expr.ty == Type.FLOAT else "0_i64"
        targets = {expr.target} if _over_array(expr.iterable) else set()
        if (
            expr.ty == Type.FLOAT
            and self._compensated_sum
            and not is_numpy_number(expr.elt, targets)
        ):
            guard = f"if {cc} " if cc is not None else ""
            before, note, after = self._int_if_empty(acc)
            add = f"{note}{acc}.add({elt_code});"
            add = f"{guard}{{ {add} }}" if guard else add
            return (
                f"{{ {before}let mut {acc} = {self._use_helper('PyFloatSum')}::new(0.0_f64); "
                f"for {target} in {src} {{ {poll}{add} }} {after}{acc}.finish() }}"
            )
        if checked and expr.ty == Type.INT:
            helper = self._use_helper("py_checked_add")
            step = f"{acc} = {self._prop(f'{helper}({acc}, {elt_code})')};"
        else:
            step = f"{acc} += {elt_code};"
        before, note, after = self._int_if_empty(acc) if expr.ty == Type.FLOAT else ("", "", "")
        step = note + step
        if cc is not None:
            step = f"if {cc} {{ {step} }}"
        return (
            f"{{ {before}let mut {acc}: {expr.ty.rust_type()} = {zero}; "
            f"for {target} in {src} {{ {poll}{step} }} {after}{acc} }}"
        )

    def _int_if_empty(self, name: str) -> tuple[str, str, str]:
        """Code around and in the loop of `sum()`: without floats, its result is the `int` 0."""
        if not self.module.exact_arguments:
            return "", "", ""
        fail = self._bail('CoreError::Limit("sum() of no floats is an int".to_string())')
        after = f"if !{name}_any {{ {fail}; }} "
        return f"let mut {name}_any = false; ", f"{name}_any = true; ", after

    def _is_part_of_argument(self, call: CallExpr, idx: int) -> bool:
        """Whether an argument is a field of a variable that is passed, and changed, as well."""
        arg = call.args[idx]
        root = place_root(arg)
        if isinstance(arg, VarExpr) or root is None or arg.ty.is_copy:
            return False
        modes = self._call_modes(call)
        return any(
            isinstance(other, VarExpr)
            and other.name == root
            and modes[i] == ParamMode.BORROW_MUT
            and are_apart(call, i, idx, self._effects)
            for i, other in enumerate(call.args)
        )

    def _is_separate_place(self, call: CallExpr, idx: int) -> bool:
        """Whether an argument can be borrowed while others are borrowed for writing."""
        arg = call.args[idx]
        root = place_root(arg)
        if root is None or arg.ty.is_copy or not self._borrowable(arg):
            return False
        if any(isinstance(n, (CallExpr, MethodCallExpr)) for a in call.args for n in walk(a)):
            return False
        modes = self._call_modes(call)
        return all(
            modes[i] != ParamMode.BORROW_MUT
            or place_root(other) != root
            or (not isinstance(other, VarExpr) and are_apart(call, i, idx, self._effects))
            for i, other in enumerate(call.args)
            if i != idx
        )

    def _emit_call(self, expr: CallExpr, *, checked: bool) -> str:
        if not expr.is_builtin:
            callee = self._func_map.get(expr.func_name)
            arg_strs: list[str] = []
            changes = any(p.mode == ParamMode.BORROW_MUT for p in (callee.params if callee else ()))
            setup = take = after = ""
            for idx, a in enumerate(expr.args):
                mode = callee.params[idx].mode if callee is not None else ParamMode.OWNED
                if changes and mode != ParamMode.OWNED and self._is_part_of_argument(expr, idx):
                    # The callee never looks at this field of the object it gets as a whole.
                    tmp = self._next_tmp("part")
                    place = self._emit_place_mut(a, checked=checked)
                    take += f"let mut {tmp} = std::mem::take({place}); "
                    after += f"*{place} = {tmp}; "
                    arg_strs.append(f"&mut {tmp}" if mode == ParamMode.BORROW_MUT else f"&{tmp}")
                    continue
                if isinstance(a.ty, ArrayType):
                    if mode == ParamMode.BORROW:
                        arg_strs.append(f"({self._emit_ref_expr(a, checked=checked)}).view()")
                    elif mode == ParamMode.BORROW_MUT and isinstance(a, VarExpr):
                        arg_strs.append(f"{_rust_ident(a.name)}.view_mut()")
                    else:
                        arg_strs.append(self._emit_expr(a, checked=checked))
                elif mode == ParamMode.BORROW_MUT:
                    arg_strs.append(self._emit_place_mut(a, checked=checked))
                elif changes:
                    if mode == ParamMode.BORROW and self._is_separate_place(expr, idx):
                        arg_strs.append(self._emit_ref_expr(a, checked=checked))
                        continue
                    # Finish the other arguments before anything is borrowed for writing.
                    hoist = self._hoist_ref if mode == ParamMode.BORROW else self._hoist
                    pre, code = hoist(a, checked=checked)
                    setup += pre
                    arg_strs.append(code)
                elif mode == ParamMode.BORROW:
                    arg_strs.append(self._emit_ref_expr(a, checked=checked))
                else:
                    taken = None
                    if self._given is not None and self._given[0] is a:
                        taken = self._taken_field(a, self._given[1], checked=checked)
                    arg_strs.append(taken or self._emit_expr(a, checked=checked))
            fname = _function_ident(expr.func_name)
            if callee is not None:
                for g in callee.globals_written:
                    arg_strs.append(f"__g_{_rust_ident(g)}")
                for g in callee.globals_read:
                    if g not in callee.globals_written:
                        arg_strs.append(f"&*__g_{_rust_ident(g)}")
            if (
                self._has_stack
                and callee is not None
                and expr.func_name in self._recursive_fns
                and not callee.cached
            ):
                fname = _deep_ident(expr.func_name)
                arg_strs.append(self._stack_ref())
            args_code = ", ".join(arg_strs)
            if after:
                tmp = self._next_tmp("result")
                setup += f"{take}let {tmp} = {fname}({args_code}); {after}"
                return self._block(setup, self._prop(tmp))
            return self._block(setup, self._prop(f"{fname}({args_code})"))

        name = expr.func_name
        if name in ("__position", "__find"):
            container, key = expr.args
            ref = self._emit_ref_expr(container, checked=checked)
            if isinstance(container.ty, ListType):
                idx = _strip_outer_parens(self._emit_expr(key, checked=checked))
                return self._prop(f"{self._use_helper('py_position')}(({ref}).len(), {idx})")
            found = f"({ref}).get_index_of(__PYRS_KEY__).map(|__i| __i as i64)"
            if name == "__position":
                return self._emit_dict_lookup(found, key, checked=checked)
            pre, code = self._hoist_ref(key, checked=checked)
            return self._block(pre, found.replace("__PYRS_KEY__", code))
        if name == "__key_at":
            ref = self._emit_ref_expr(expr.args[0], checked=checked)
            at = _strip_outer_parens(self._emit_expr(expr.args[1], checked=checked))
            code = self._prop(f"{self._use_helper('py_dict_key_at')}({ref}, {at})")
            return f"*{code}" if expr.ty.is_copy else f"({code}).clone()"
        if name.startswith("np:"):
            return self._emit_array_op(expr, checked=checked)
        if name == "frozenset":
            return self._frozen(self._emit_copied(expr.args[0], checked=checked))
        if name.startswith("bytes:"):
            return self._emit_bytes_op(expr, checked=checked)
        if name == "__print":
            text = self._emit_ref_expr(expr.args[0], checked=checked)
            flush = self._emit_expr(expr.args[1], checked=checked)
            self._use_helper("python_error")
            return self._prop(f"{self._use_helper('py_print')}({text}, {flush})")
        if name == "__json_dumps":
            self._use_helper("json_rt")
            self._use_helper("py_float_str")
            obj = self._emit_ref_expr(expr.args[0], checked=checked)
            ea = self._emit_expr(expr.args[1], checked=checked)
            sk = self._emit_expr(expr.args[2], checked=checked)
            isep = self._emit_str_view(expr.args[3], checked=checked)
            ksep = self._emit_str_view(expr.args[4], checked=checked)
            return f"json_rt::dumps({obj}, {ea}, {sk}, {isep}, {ksep})"
        if name.startswith("re:"):
            return self._emit_re_op(expr, checked=checked)
        if name in ("__copy", "__deepcopy"):
            made = self._emit_copied(expr.args[0], checked=checked)
            return self._emit_new_copy(made, expr.ty, deep=name == "__deepcopy")
        if name == "__python":
            return self._emit_python_call(expr, checked=checked)
        if name == "__join_str":
            src = self._emit_comp_iter_source(expr.args[0], checked=checked)
            sep = self._emit_str_view(expr.args[1], checked=checked)
            assert isinstance(expr.args[0].ty, ListType)
            tmp = self._next_tmp("item")
            with self._shadowing(tmp):
                shown = self._emit_str_of(VarExpr(tmp, expr.args[0].ty.elem), checked=checked)
            parts = f"({src}).map(|{tmp}| {shown}).collect::<Vec<String>>()"
            return self._prop(f"{self._use_helper('py_str_join')}({sep}, &{parts})")
        if name == "__range":
            source = self._emit_comp_iter_source(expr, checked=checked)
            return self._prop(f"{self._use_helper('py_collect')}({source})")
        if name == "__flatten":
            nested = self._emit_expr(expr.args[0], checked=checked)
            return f"({nested}).into_iter().flatten().collect::<Vec<_>>()"
        if name in ("__unpack", "__unpack_items"):
            assert isinstance(expr.ty, TupleType)
            n = len(expr.ty.elems)
            tmp = self._next_tmp("seq")
            seq = self._emit_ref_expr(expr.args[0], checked=checked)
            helper = self._use_helper(name.replace("__", "py_check_"))
            check = self._prop(f"{helper}({tmp}.len(), {n})")
            items = ", ".join(f"{tmp}[{i}].clone()" for i in range(n)) + ("," if n == 1 else "")
            return f"{{ let {tmp} = {seq}; {check}; ({items}) }}"
        if name in ("__and", "__or"):
            left, right = expr.args
            tmp = self._next_tmp("bool")
            left_c = self._emit_expr(left, checked=checked)
            right_c = self._emit_expr(right, checked=checked)
            if name == "__or" and isinstance(left.ty, OptionalType) and left.ty != right.ty:
                truthy = self._truthy(left.ty.inner, f"&{tmp}")
                return f"match {left_c} {{ Some({tmp}) if {truthy} => {tmp}, _ => {right_c} }}"
            keep = "" if name == "__or" else "!"
            return (
                f"{{ let {tmp} = {left_c}; "
                f"if {keep}({self._truthy(left.ty, f'&{tmp}')}) {{ {tmp} }} else {{ {right_c} }} }}"
            )
        if name == "enumerate":
            src = self._emit_comp_iter_source(expr.args[0], checked=checked)
            off = self._emit_expr(expr.args[1], checked=checked) if len(expr.args) == 2 else "0_i64"
            tmp = self._next_tmp("start")
            items = f"({src}).enumerate().map(|(__i, __v)| (__i as i64 + {tmp}, __v))"
            found = self._prop(f"{self._use_helper('py_collect')}({items})")
            return f"{{ let {tmp}: i64 = {off}; {found} }}"
        if name == "zip":
            srcs = [self._emit_comp_iter_source(a, checked=checked) for a in expr.args]
            names = [f"__z{i}" for i in range(len(srcs))]
            chain, pat = f"({srcs[0]})", names[0]
            for src, var in zip(srcs[1:], names[1:], strict=True):
                chain, pat = f"{chain}.zip({src})", f"({pat}, {var})"
            items = f"{chain}.map(|{pat}| ({', '.join(names)}))"
            return self._prop(f"{self._use_helper('py_collect')}({items})")
        if name == "len":
            arg = expr.args[0]
            if isinstance(arg.ty, TupleType):
                return self._known(
                    f"{len(arg.ty.elems)}_i64", self._emit_ref_expr(arg, checked=checked)
                )
            if isinstance(arg.ty, ClassType):  # a NamedTuple
                size = len(self._class_map[arg.ty.name].fields)
                return self._known(f"{size}_i64", self._emit_ref_expr(arg, checked=checked))
            if isinstance(arg, VarExpr):
                recv = _rust_ident(arg.name)
            else:
                recv = f"({self._emit_ref_expr(arg, checked=checked)})"
            if isinstance(arg.ty, ArrayType):
                return f"({recv}.shape()[0] as i64)"
            if isinstance(arg, VarExpr) and arg.name in self._texts:
                return f"{self._texts[arg.name]}.size()"
            if isinstance(arg, VarExpr) and arg.name in self._chars:
                return "1_i64"
            if arg.ty == Type.STR:
                return f"({recv}.chars().count() as i64)"
            return f"({recv}.len() as i64)"
        if name == "set":
            arg = expr.args[0]
            if isinstance(arg.ty, SetType):
                return f"({self._emit_ref_expr(arg, checked=checked)}).copied()"
            if isinstance(arg.ty, DictType):
                keys = f"({self._emit_ref_expr(arg, checked=checked)}).keys().cloned()"
                return f"crate::core_impl::SetTable::of_keys({keys})"
            src = self._emit_comp_iter_source(arg, checked=checked)
            return f"({src}).collect::<crate::core_impl::SetTable<_>>()"
        if name == "int":
            if not expr.args:
                return "0_i64"
            arg = expr.args[0]
            if arg.ty == Type.STR:
                helper = self._use_helper("py_parse_int")
                s_ref = self._emit_ref_expr(arg, checked=checked)
                base = (
                    self._emit_expr(expr.args[1], checked=checked)
                    if len(expr.args) == 2
                    else "10_i64"
                )
                return self._prop(f"{helper}({s_ref}, {base})")
            code = self._emit_expr(arg, checked=checked)
            if arg.ty == Type.INT:
                return code
            if arg.ty == Type.FLOAT:
                helper = self._use_helper("py_float_to_i64")
                return self._prop(f"{helper}({code})")
            if arg.ty == Type.BOOL:
                return f"(if {code} {{ 1_i64 }} else {{ 0_i64 }})"
        if name == "float":
            if not expr.args:
                return "0.0_f64"
            arg = expr.args[0]
            if arg.ty == Type.STR:
                helper = self._use_helper("py_parse_float")
                s_ref = self._emit_ref_expr(arg, checked=checked)
                return self._prop(f"{helper}({s_ref})")
            code = self._emit_expr(arg, checked=checked)
            if arg.ty == Type.FLOAT:
                return code
            if arg.ty == Type.INT:
                return f"({code} as f64)"
            if arg.ty == Type.BOOL:
                return f"(if {code} {{ 1.0_f64 }} else {{ 0.0_f64 }})"
        if name == "str":
            if not expr.args:
                return "String::new()"
            return self._emit_str_of(expr.args[0], checked=checked)
        if name == "bool":
            if not expr.args:
                return "false"
            arg = expr.args[0]
            if arg.ty == Type.BOOL:
                return self._emit_expr(arg, checked=checked)
            return f"({self._truthy(arg.ty, self._emit_ref_expr(arg, checked=checked))})"
        if name == "list":
            if not expr.args:
                return "Vec::new()"
            src = self._emit_comp_iter_source(expr.args[0], checked=checked)
            return self._prop(f"{self._use_helper('py_collect')}({src})")
        if name == "dict":
            if not expr.args:
                return "PyDictMap::default()"
            arg_ref = self._emit_ref_expr(expr.args[0], checked=checked)
            if isinstance(expr.args[0].ty, ListType):
                return f"({arg_ref}).iter().cloned().collect::<PyDictMap<_, _>>()"
            return f"(*({arg_ref})).clone()"
        if name == "ord":
            char = self._char_of(expr.args[0], checked=checked)
            if char is not None:
                return f"i64::from(u32::from({char}))"
            helper = self._use_helper("py_ord")
            s_ref = self._emit_str_arg(expr.args[0], checked=checked)
            return self._prop(f"{helper}({s_ref})")
        if name == "chr":
            helper = self._use_helper("py_chr")
            code = self._emit_expr(expr.args[0], checked=checked)
            return self._prop(f"{helper}({code})")
        if name in ("hex", "oct", "bin"):
            helper = self._use_helper(f"py_{name}")
            code = self._emit_expr(expr.args[0], checked=checked)
            return f"{helper}({code})"
        if name == "repr":
            return self._emit_str_of(expr.args[0], checked=checked, is_repr=True)
        if name == "abs":
            arg = expr.args[0]
            code = self._emit_expr(arg, checked=checked)
            if arg.ty == Type.INT:
                return self._prop(f"{self._use_helper('py_abs_i64')}({code})")
            return f"({code}).abs()"
        if name == "round":
            if len(expr.args) == 1:
                if expr.args[0].ty == Type.INT:
                    return self._emit_expr(expr.args[0], checked=checked)
                helper = self._use_helper("py_round_i64")
                a0 = _strip_outer_parens(self._as_float(expr.args[0], checked=checked))
                return self._prop(f"{helper}({a0})")
            is_int = expr.args[0].ty == Type.INT
            helper = self._use_helper("py_round_int_ndigits" if is_int else "py_round_ndigits")
            a0 = self._emit_expr(expr.args[0], checked=checked)
            a1 = self._emit_expr(expr.args[1], checked=checked)
            return self._prop(f"{helper}({a0}, {a1})")
        if name == "divmod":
            is_int = expr.ty == TupleType((Type.INT, Type.INT))
            helper = self._use_helper("py_divmod_i64" if is_int else "py_divmod_f64")
            emit = self._emit_expr if is_int else self._as_float
            a0 = emit(expr.args[0], checked=checked)
            a1 = emit(expr.args[1], checked=checked)
            return self._prop(f"{helper}({a0}, {a1})")
        if name == "pow":
            if len(expr.args) == 3:
                helper = self._use_helper("py_pow_mod_i64")
                a0 = self._emit_expr(expr.args[0], checked=checked)
                a1 = self._emit_expr(expr.args[1], checked=checked)
                a2 = self._emit_expr(expr.args[2], checked=checked)
                return self._prop(f"{helper}({a0}, {a1}, {a2})")
            if expr.ty == Type.INT:
                helper = self._use_helper("py_pow_i64")
                a0 = self._emit_expr(expr.args[0], checked=checked)
                a1 = self._emit_expr(expr.args[1], checked=checked)
                return self._prop(f"{helper}({a0}, {a1})")
            a0 = self._as_float(expr.args[0], checked=checked)
            a1 = self._as_float(expr.args[1], checked=checked)
            return self._prop(f"{self._use_helper('py_pow_f64')}({a0}, {a1})")
        if name == "sum":
            ref_it = self._emit_ref_expr(expr.args[0], checked=checked)
            acc = self._next_tmp("sum")
            if len(expr.args) == 2:
                init = (
                    self._as_float(expr.args[1], checked=checked)
                    if expr.ty == Type.FLOAT
                    else self._emit_expr(expr.args[1], checked=checked)
                )
            else:
                init = "0.0_f64" if expr.ty == Type.FLOAT else "0_i64"
            elem_ty = expr.args[0].ty.elem  # type: ignore[union-attr]
            before, note, after = "", "", ""
            if elem_ty == Type.FLOAT and (len(expr.args) == 1 or _was_int(expr.args[1])):
                before, note, after = self._int_if_empty(acc)
            cast = " as f64" if (expr.ty == Type.FLOAT and elem_ty == Type.INT) else ""
            items = expr.args[0]
            from_array = isinstance(items, ListCompExpr) and is_numpy_number(
                items.elt, {items.target} if _over_array(items.iterable) else set()
            )
            if elem_ty == Type.FLOAT and self._compensated_sum and not from_array:
                return (
                    f"{{ {before}let mut {acc} = {self._use_helper('PyFloatSum')}::new({init}); "
                    f"for __x in ({ref_it}).iter() {{ {note}{acc}.add(*__x); }} "
                    f"{after}{acc}.finish() }}"
                )
            if checked and expr.ty == Type.INT:
                helper = self._use_helper("py_checked_add")
                step = f"{acc} = {self._prop(f'{helper}({acc}, *__x{cast})')};"
            else:
                step = f"{acc} += *__x{cast};"
            return (
                f"{{ {before}let mut {acc}: {expr.ty.rust_type()} = {init}; "
                f"for __x in ({ref_it}).iter() {{ {note}{step} }} {after}{acc} }}"
            )
        if name == "__deque_list":
            ref_it = self._emit_ref_expr(expr.args[0], checked=checked)
            return f"({ref_it}).iter().cloned().collect::<Vec<_>>()"
        if name == "deque":
            if not expr.args:
                return "std::collections::VecDeque::new()"
            items = self._emit_copied(expr.args[0], checked=checked)
            return f"std::collections::VecDeque::from({items})"
        if name == "any":
            ref_it = self._emit_ref_expr(expr.args[0], checked=checked)
            return f"({ref_it}).iter().any(|&b| b)"
        if name == "all":
            ref_it = self._emit_ref_expr(expr.args[0], checked=checked)
            return f"({ref_it}).iter().all(|&b| b)"
        if name in ("min_iter", "max_iter"):
            ref_it = self._emit_ref_expr(expr.args[0], checked=checked)
            fn = name.removesuffix("_iter")
            # Ties keep the first element, as CPython does.
            better = "is_lt" if fn == "min" else "is_gt"
            elem_ty = expr.args[0].ty.elem  # type: ignore[union-attr]
            if elem_ty == Type.FLOAT:
                better_c = f"__b {'<' if fn == 'min' else '>'} __a"
            else:
                better_c = f"{self._ordering(elem_ty, '__b', '__a')}.{better}()"
            best = (
                f"({ref_it}).iter().reduce(|__a, __b| if {better_c} {{ __b }} else {{ __a }})"
                ".cloned()"
            )
            if len(expr.args) == 2:
                tmp = self._next_tmp("default")
                dflt = self._emit_copied(expr.args[1], checked=checked)
                return f"{{ let {tmp} = {dflt}; {best}.unwrap_or({tmp}) }}"
            return self._prop(
                f'{best}.ok_or_else(|| CoreError::Value("{fn}() iterable argument is empty"'
                ".to_string()))"
            )
        if name in ("min", "max"):
            if expr.ty == Type.STR:
                acc = self._emit_expr(expr.args[0], checked=checked)
                for a in expr.args[1:]:
                    c = self._emit_expr(a, checked=checked)
                    acc = f"({acc}).{name}({c})"
                return acc
            if expr.ty == Type.INT:
                acc = self._emit_expr(expr.args[0], checked=checked)
                for a in expr.args[1:]:
                    c = self._emit_expr(a, checked=checked)
                    acc = f"({acc}).{name}({c})"
                return acc
            acc = self._as_float(expr.args[0], checked=checked)
            for a in expr.args[1:]:
                c = self._as_float(a, checked=checked)
                acc = f"{self._use_helper(f'py_{name}_f64')}({acc}, {c})"
            return acc

        raise AssertionError(f"Unhandled builtin call: {expr!r}")

    def _emit_re_op(self, expr: CallExpr, *, checked: bool) -> str:
        """Emit a `re.*` call with a compile-time literal pattern cached in `OnceLock`."""
        self._use_helper("regex_rt")
        op = expr.func_name.split(":", 1)[1]
        assert isinstance(expr.args[0], ConstExpr) and isinstance(expr.args[0].value, str)
        assert isinstance(expr.args[1], ConstExpr) and isinstance(expr.args[1].value, int)
        pat = _rust_str(expr.args[0].value)
        flags = expr.args[1].value
        re_expr = (
            "{ static __RE: std::sync::OnceLock<regex_rt::Regex> = std::sync::OnceLock::new(); "
            f"__RE.get_or_init(|| regex_rt::Regex::new({pat}, {flags})) }}"
        )
        if op in ("search", "match", "fullmatch"):
            method = "match_start" if op == "match" else op
            text = self._emit_str_view(expr.args[2], checked=checked)
            return f"{re_expr}.{method}({text})"
        if op == "findall_str":
            text = self._emit_str_view(expr.args[2], checked=checked)
            return f"{re_expr}.findall_str({text})"
        if op.startswith("findall_tuple:"):
            k = int(op.split(":")[1])
            text = self._emit_str_view(expr.args[2], checked=checked)
            picks = ", ".join("__g.next().unwrap_or_default()" for _ in range(k))
            return (
                f"{re_expr}.findall_groups({text}).into_iter().map(|__v| {{ "
                f"let mut __g = __v.into_iter(); ({picks}) }}).collect::<Vec<_>>()"
            )
        if op == "sub":
            repl = self._emit_str_view(expr.args[2], checked=checked)
            text = self._emit_str_view(expr.args[3], checked=checked)
            count = self._emit_expr(expr.args[4], checked=checked)
            return f"{re_expr}.sub({repl}, {text}, {count})"
        if op == "split":
            text = self._emit_str_view(expr.args[2], checked=checked)
            maxsplit = self._emit_expr(expr.args[3], checked=checked)
            return f"{re_expr}.split({text}, {maxsplit})"
        raise AssertionError(f"Unhandled re op: {op}")
