"""Builtin, math, and numpy call lowering mixin."""

from __future__ import annotations

import ast

from pyrs.frontend.types import (
    FORBIDDEN_CALLS,
    MATH_FUNCTIONS,
    TYPE_MAP,
    _parse_numpy_dtype,
)
from pyrs.ir import (
    ArrayAllocExpr,
    ArrayType,
    CallExpr,
    ClassType,
    ConstructExpr,
    DictLitExpr,
    DictType,
    Expr,
    GenReduceExpr,
    IsInstanceExpr,
    ListLitExpr,
    ListType,
    MathCallExpr,
    MethodCallExpr,
    PyrsType,
    SetLitExpr,
    SetType,
    SortedCallExpr,
    StaticMethodCallExpr,
    TupleType,
    Type,
)


class _BuiltinsMixin:
    """Builtin, math, and numpy call lowering mixin."""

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

        # Sibling or recursive function call inside the compiled module.
        if name in self.module_sigs and name not in {
            "len", "int", "float", "str", "bool", "abs", "round", "divmod", "pow",
            "sum", "any", "all", "min", "max", "sorted", "set", "isinstance",
            "ord", "chr", "hex", "oct", "bin", "repr", "list", "dict",
        }:
            callee = self.module_sigs[name]
            if len(node.args) != len(callee.params):
                raise self._err(
                    node,
                    f"Function '{name}' expects {len(callee.params)} argument(s), "
                    f"got {len(node.args)}",
                )
            coerced_args: list[Expr] = []
            for raw_arg, (_param_name, param_ty) in zip(
                node.args, callee.params, strict=True
            ):
                arg_expr = self._lower_expr(raw_arg, cur_init, expected_ty=param_ty)
                coerced_args.append(self._coerce_assign(arg_expr, param_ty, raw_arg))
            return CallExpr(name, tuple(coerced_args), callee.return_ty, is_builtin=False)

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
            if len(args) == 0:
                return CallExpr("int", (), Type.INT, is_builtin=True)
            if len(args) == 1 and args[0].ty in (Type.INT, Type.FLOAT, Type.BOOL, Type.STR):
                return CallExpr("int", args, Type.INT, is_builtin=True)
            if len(args) == 2 and args[0].ty == Type.STR and args[1].ty == Type.INT:
                return CallExpr("int", args, Type.INT, is_builtin=True)
            raise self._err(node, "int() expects (), (int|float|bool|str), or (str, base)")
        if name == "float":
            if len(args) == 0:
                return CallExpr("float", (), Type.FLOAT, is_builtin=True)
            if len(args) != 1 or args[0].ty not in (Type.INT, Type.FLOAT, Type.BOOL, Type.STR):
                raise self._err(node, "float() expects 1 argument of type int, float, bool, or str")
            return CallExpr("float", args, Type.FLOAT, is_builtin=True)
        if name == "str":
            if len(args) == 0:
                return CallExpr("str", (), Type.STR, is_builtin=True)
            if len(args) != 1 or args[0].ty not in (Type.INT, Type.FLOAT, Type.BOOL, Type.STR):
                raise self._err(node, "str() expects 1 argument of type int, float, bool, or str")
            return CallExpr("str", args, Type.STR, is_builtin=True)
        if name == "bool":
            if len(args) == 0:
                return CallExpr("bool", (), Type.BOOL, is_builtin=True)
            if len(args) != 1 or args[0].ty == Type.VOID:
                raise self._err(node, "bool() expects 1 non-None argument")
            return CallExpr("bool", args, Type.BOOL, is_builtin=True)
        if name == "list":
            if len(args) == 0:
                if isinstance(expected_ty, ListType):
                    return CallExpr("list", (), expected_ty, is_builtin=True)
                raise self._err(node, "Empty list() requires an explicit type annotation")
            if len(args) == 1 and isinstance(args[0].ty, (ListType, SetType)):
                return CallExpr("list", args, ListType(args[0].ty.elem), is_builtin=True)
            raise self._err(node, "list() expects 0 arguments or a list/set")
        if name == "dict":
            if len(args) == 0:
                if isinstance(expected_ty, DictType):
                    return CallExpr("dict", (), expected_ty, is_builtin=True)
                raise self._err(node, "Empty dict() requires an explicit type annotation")
            if len(args) == 1 and isinstance(args[0].ty, DictType):
                return CallExpr("dict", args, args[0].ty, is_builtin=True)
            raise self._err(node, "dict() expects 0 arguments or a dict")
        if name == "ord":
            if len(args) != 1 or args[0].ty != Type.STR:
                raise self._err(node, "ord() expects 1 str argument")
            return CallExpr("ord", args, Type.INT, is_builtin=True)
        if name == "chr":
            if len(args) != 1 or args[0].ty != Type.INT:
                raise self._err(node, "chr() expects 1 int argument")
            return CallExpr("chr", args, Type.STR, is_builtin=True)
        if name in ("hex", "oct", "bin"):
            if len(args) != 1 or args[0].ty != Type.INT:
                raise self._err(node, f"{name}() expects 1 int argument")
            return CallExpr(name, args, Type.STR, is_builtin=True)
        if name == "repr":
            if len(args) != 1 or args[0].ty not in (Type.INT, Type.FLOAT, Type.BOOL, Type.STR):
                raise self._err(node, "repr() expects 1 primitive argument (int, float, bool, str)")
            return CallExpr("repr", args, Type.STR, is_builtin=True)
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
            if len(args) >= 2 and all(a.ty == Type.STR for a in args):
                return CallExpr(name, args, Type.STR, is_builtin=True)
            raise self._err(node, f"{name}() expects a list/set or 2+ numeric/str arguments")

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
