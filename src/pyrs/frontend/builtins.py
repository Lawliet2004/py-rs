"""Builtin, math, and numpy call lowering mixin."""

from __future__ import annotations

import ast

from pyrs.frontend.arrays import ARRAY_REDUCTIONS
from pyrs.frontend.bytes import is_bytes
from pyrs.frontend.generators import UsesGenerator
from pyrs.frontend.generic_classes import GenericClass
from pyrs.frontend.library import load_library
from pyrs.frontend.narrowing import place_key
from pyrs.frontend.types import (
    FORBIDDEN_CALLS,
    INT_ONLY_MATH,
    MATH_FUNCTIONS,
    TYPE_MAP,
    FuncSig,
    _parse_numpy_dtype,
)
from pyrs.ir import (
    ArrayAllocExpr,
    ArrayType,
    BoolOpExpr,
    BoolOpKind,
    ByteArrayType,
    BytesType,
    CallExpr,
    ClassType,
    CmpOpKind,
    CompareExpr,
    ConstExpr,
    ConstructExpr,
    DequeType,
    DictLitExpr,
    DictType,
    Expr,
    FrozenSetType,
    GenReduceExpr,
    IsInstanceExpr,
    ListLitExpr,
    ListType,
    MathCallExpr,
    MethodCallExpr,
    NoneExpr,
    OptionalType,
    PyrsType,
    SetLitExpr,
    SetType,
    SliceExpr,
    SomeExpr,
    SortedCallExpr,
    StaticMethodCallExpr,
    TupleType,
    Type,
    UnionType,
    UnwrapOptExpr,
    VarTupleType,
    has_unknown,
    is_orderable,
    walk,
)

# The class of a value, and those of its types here that belong to other classes in Python.
_CONTAINERS: dict[str, tuple[tuple[type, ...], tuple[type, ...]]] = {
    "list": ((ListType,), (VarTupleType, DequeType)),
    "dict": ((DictType,), ()),
    "set": ((SetType,), (FrozenSetType,)),
    "frozenset": ((FrozenSetType,), ()),
    "tuple": ((TupleType, VarTupleType), (BytesType,)),
    "bytes": ((BytesType,), (ByteArrayType,)),
    "bytearray": ((ByteArrayType,), ()),
    "deque": ((DequeType,), ()),
}


def _is_a(ty: PyrsType, name: str) -> bool:
    classes, others = _CONTAINERS[name]
    return isinstance(ty, classes) and not isinstance(ty, others)


# Builtins that go through the values of their arguments.
_TAKES_VALUES = frozenset(
    "sum min max sorted list tuple set frozenset any all enumerate zip map filter reversed".split()
)


def _load(name: str) -> ast.Name:
    return ast.Name(name, ast.Load())


class _BuiltinsMixin:
    """Builtin, math, and numpy call lowering mixin."""

    def _accepts_keywords(self, func: ast.expr) -> bool:
        if isinstance(func, ast.Name):
            return (
                func.id in ("sorted", "min", "max")
                or func.id in self.module_classes
                or func.id in self.module_sigs
                or self.math_imports.resolve_direct(func.id) in load_library("_math_more")
            )
        if not isinstance(func, ast.Attribute):
            return False
        if isinstance(func.value, ast.Name) and func.value.id not in self.var_types:
            if func.value.id in self.numpy_aliases:
                return True
            if func.value.id in self.math_imports.module_aliases:
                return func.attr in load_library("_math_more")
        if ast.unparse(func.value) in {f"{name}.linalg" for name in self.numpy_aliases}:
            return True
        if func.attr in ARRAY_REDUCTIONS:
            return True
        known = any(func.attr in m.methods for m in self.module_classes.values())
        return known or func.attr in (
            *("sort", "split", "rsplit", "replace", "update"),
            *("from_bytes", "to_bytes", "_replace"),
        )

    def _lower_call(
        self,
        node: ast.Call,
        cur_init: set[str],
        *,
        expected_ty: PyrsType | None = None,
    ) -> Expr:
        special = self._lower_special_call(node, cur_init, expected_ty)
        if special is not None:
            return special
        chosen = self._generic_construction(node, cur_init, expected_ty)
        if chosen is not None:
            return self._lower_call(chosen, cur_init, expected_ty=expected_ty)
        if node.keywords and not self._accepts_keywords(node.func):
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
            if ast.unparse(node.func.value) in {f"{name}.linalg" for name in self.numpy_aliases}:
                return self._numpy_function(f"linalg.{node.func.attr}", node, cur_init)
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
                s_args = self._bind_method_args(cls_meta.name, msig, node, cur_init)
                return StaticMethodCallExpr(
                    class_name=cls_meta.name,
                    method=msig.name,
                    args=s_args,
                    ty=msig.return_ty,
                )
            return self._lower_method_call(node, cur_init)

        called = self._called_object(node, cur_init)
        if called is not None:
            return called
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
            if cls_meta.init is not None and not getattr(node, "pyrs_raw", False):
                return self._lower_sibling_call(self.module_sigs[cls_meta.init], node, cur_init)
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
        if name in ("__is_sequence", "__is_mapping"):  # patterns, see desugar.py
            found = self._lower_expr(node.args[0], cur_init).ty
            if isinstance(found, (OptionalType, UnionType)):
                raise self._err(node, f"Cannot match this pattern against '{found}'")
            kinds = (ListType, TupleType) if name == "__is_sequence" else DictType
            return ConstExpr(isinstance(found, kinds), Type.BOOL)
        if name == "__has_length":
            value, size, exact = node.args
            assert isinstance(size, ast.Constant) and isinstance(exact, ast.Constant)
            found = self._lower_expr(value, cur_init).ty
            if isinstance(found, TupleType):
                have, want = len(found.elems), size.value
                return ConstExpr(have == want if exact.value else have >= want, Type.BOOL)
            length = ast.Call(func=ast.Name(id="len", ctx=ast.Load()), args=[value], keywords=[])
            op = ast.Eq() if exact.value else ast.GtE()
            compare = ast.Compare(left=length, ops=[op], comparators=[size])
            ast.fix_missing_locations(ast.copy_location(compare, node))
            return self._lower_expr(compare, cur_init)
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
                    elif isinstance(generic := self.known_class_types.get(tn.id), GenericClass):
                        target_tys += self._copies_in(generic, val_ir.ty)
                    elif tn.id in self.known_class_types:
                        target_tys.append(self.known_class_types[tn.id])
                    elif tn.id in _CONTAINERS and not isinstance(
                        val_ir.ty, (UnionType, OptionalType)
                    ):
                        # The static type already answers the question.
                        named = tn.id == "tuple" and self._named_tuple(val_ir.ty) is not None
                        if named or _is_a(val_ir.ty, tn.id):
                            target_tys.append(val_ir.ty)
                    else:
                        raise self._err(tn, f"Unsupported isinstance() type '{tn.id}'")
                else:
                    raise self._err(tn, "isinstance() type argument must be a type name or tuple")
            if Type.INT in target_tys:
                target_tys.append(Type.BOOL)  # bool is a subclass of int
            if isinstance(val_ir.ty, OptionalType):
                if place_key(node.args[0]) is None:  # it is used twice below
                    raise self._err(
                        node.args[0],
                        "isinstance() needs a variable for a value that may be None",
                        hint="Store the value in a variable first",
                    )
                # None is an instance of none of these.
                known = UnwrapOptExpr(value=val_ir, ty=val_ir.ty.inner)
                there = CompareExpr(
                    left=val_ir,
                    ops=(CmpOpKind.IS_NOT,),
                    comparators=(ConstExpr(None, Type.VOID),),
                    ty=Type.BOOL,
                )
                fits = IsInstanceExpr(value=known, target_tys=tuple(target_tys), ty=Type.BOOL)
                return BoolOpExpr(op=BoolOpKind.AND, values=(there, fits), ty=Type.BOOL)
            return IsInstanceExpr(value=val_ir, target_tys=tuple(target_tys), ty=Type.BOOL)

        # `set()` empty set constructor
        if name == "frozenset":
            if not node.args and isinstance(expected_ty, FrozenSetType):
                return SetLitExpr(elements=(), ty=expected_ty)
            if len(node.args) != 1:
                raise self._err(node, "An empty frozenset() needs a type annotation")
            given = self._lower_expr(node.args[0], cur_init)
            if isinstance(given.ty, FrozenSetType):
                return given
            if not isinstance(given.ty, SetType):
                func = ast.copy_location(ast.Name("set", ast.Load()), node)
                made = ast.copy_location(ast.Call(func, node.args, []), node)
                given = self._lower_call(made, cur_init)
            assert isinstance(given.ty, SetType)
            return CallExpr("frozenset", (given,), FrozenSetType(given.ty.elem), is_builtin=True)
        if name == "set":
            if len(node.args) == 0:
                if type(expected_ty) is SetType:
                    return SetLitExpr(elements=(), ty=expected_ty)
                if self.infer_empty:
                    return SetLitExpr(elements=(), ty=SetType(Type.UNKNOWN))
                raise self._err(
                    node,
                    "Empty set() requires an explicit type annotation",
                    hint="Annotate the variable, e.g. 'seen: set[int] = set()'",
                )
            if len(node.args) == 1:
                kind = self._lower_expr_or_none(node.args[0], cur_init)
                if isinstance(kind, (SetType, DictType)) and not has_unknown(kind):
                    # CPython copies their tables, which decides the order of the new set.
                    elem = kind.elem if isinstance(kind, SetType) else kind.key
                    given = self._lower_expr(node.args[0], cur_init)
                    return CallExpr("set", (given,), SetType(elem), is_builtin=True)
                arg = self._lower_iterable(node.args[0], cur_init)
                if isinstance(arg.ty, ListType) and arg.ty.elem.is_hashable:
                    return CallExpr("set", (arg,), SetType(arg.ty.elem), is_builtin=True)
            raise self._err(node, "set() expects 0 arguments or 1 hashable list argument")

        # `sorted(xs, key=lambda x: ..., reverse=...)`
        if name == "sorted":
            if len(node.args) != 1:
                raise self._err(node, "sorted() expects 1 positional list argument")
            it = self._lower_iterable(node.args[0], cur_init)
            assert isinstance(it.ty, ListType)
            rev_ir: Expr | None = None
            key: tuple[str, Expr] | None = None
            for kw in node.keywords:
                if kw.arg == "reverse":
                    rev_ir = self._lower_bool_condition(kw.value, cur_init)
                elif kw.arg == "key":
                    key = self._lower_key("sorted", kw.value, it.ty.elem, cur_init)
                else:
                    raise self._err(kw, f"Unsupported keyword argument '{kw.arg}' in sorted()")
            if key is None and not is_orderable(it.ty.elem):
                by_object = self._lower_ordered(name, node, it.ty.elem, cur_init)
                if by_object is not None:
                    return by_object
                raise self._err(node, f"Cannot sort list of '{it.ty.elem}' without a key=")
            return SortedCallExpr(
                iterable=it,
                reverse=rev_ir,
                key_param=key[0] if key else None,
                key_body=key[1] if key else None,
                ty=ListType(it.ty.elem),
            )

        if name in ("min", "max") and (node.keywords or len(node.args) == 1):
            return self._lower_min_max(name, node, cur_init)

        if name == "__flatten":
            nested = self._lower_expr(
                node.args[0],
                cur_init,
                expected_ty=ListType(expected_ty) if isinstance(expected_ty, ListType) else None,
            )
            assert isinstance(nested.ty, ListType)
            return CallExpr("__flatten", (nested,), nested.ty.elem, is_builtin=True)

        if name in ("range", "enumerate", "zip", "reversed") and name not in self.module_sigs:
            return self._lower_lazy_iterable(name, node, cur_init)

        # Generator-expression reductions: any(...), all(...), sum(...)
        if (
            name in ("any", "all", "sum", "next")
            and len(node.args) in ((1, 2) if name == "next" else (1,))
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
            prev_narrowed = self.narrowed.pop(target, None)
            self.var_types[target] = elem_ty
            g_init = cur_init | {target}
            try:
                cond_ir = self._lower_bool_condition(gen.ifs[0], g_init) if gen.ifs else None
                if name in ("any", "all"):
                    elt_ir = self._lower_bool_condition(ge.elt, g_init)
                    out_ty: PyrsType = Type.BOOL
                elif name == "next":
                    elt_ir = self._lower_expr(ge.elt, g_init)
                    out_ty = elt_ir.ty
                else:
                    elt_ir = self._as_int(self._lower_expr(ge.elt, g_init))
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
                if prev_narrowed is not None:
                    self.narrowed[target] = prev_narrowed
            default: Expr | None = None
            if len(node.args) == 2:
                raw = node.args[1]
                if isinstance(raw, ast.Constant) and raw.value is None:
                    if not isinstance(out_ty, OptionalType):
                        elt_ir = SomeExpr(value=elt_ir, ty=OptionalType(out_ty))
                    out_ty = elt_ir.ty
                    default = NoneExpr(ty=out_ty)
                else:
                    default = self._lower_expr(raw, cur_init, expected_ty=out_ty)
                    if isinstance(default.ty, OptionalType) and default.ty.inner == out_ty:
                        elt_ir = SomeExpr(value=elt_ir, ty=default.ty)
                        out_ty = default.ty
                    default = self._coerce_assign(default, out_ty, raw)
                    if any(isinstance(n, (CallExpr, MethodCallExpr)) for n in walk(default)):
                        raise self._err(raw, "Store the default of next() in a variable first")
            return GenReduceExpr(
                default=default,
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
            "len",
            "int",
            "float",
            "str",
            "bool",
            "abs",
            "round",
            "divmod",
            "pow",
            "sum",
            "any",
            "all",
            "min",
            "max",
            "sorted",
            "set",
            "isinstance",
            "ord",
            "chr",
            "hex",
            "oct",
            "bin",
            "repr",
            "list",
            "tuple",
            "dict",
        }:
            return self._lower_sibling_call(self.module_sigs[name], node, cur_init)

        args = tuple(self._lower_expr(a, cur_init) for a in node.args)
        if name in _TAKES_VALUES:
            for a, arg in zip(node.args, args, strict=True):
                function = self._generator_method(arg.ty, "__iter__")
                if function is not None:
                    raise UsesGenerator(a, function)
        on_array = self._array_builtin(name, args, node)
        if on_array is not None:
            return on_array
        if name not in ("len", "bool", "str", "repr", "isinstance"):
            args = tuple(map(self._as_list, args))

        # Safe built-in conversions and helpers.
        if name == "len":
            if len(args) == 1 and isinstance(args[0].ty, ClassType):
                cls_meta = self.module_classes.get(args[0].ty.name)
                if cls_meta is not None and "__len__" in cls_meta.methods:
                    return MethodCallExpr(receiver=args[0], method="__len__", args=(), ty=Type.INT)
                if cls_meta is not None and cls_meta.like_tuple:
                    return CallExpr("len", args, Type.INT, is_builtin=True)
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
            if len(args) != 1:
                raise self._err(node, "str() expects 1 argument")
            shown = self._shown(args[0], node.args[0])
            return CallExpr("str", (shown,), Type.STR, is_builtin=True)
        if name == "bool":
            if len(args) == 0:
                return CallExpr("bool", (), Type.BOOL, is_builtin=True)
            if len(args) != 1 or args[0].ty == Type.VOID:
                raise self._err(node, "bool() expects 1 non-None argument")
            if isinstance(args[0].ty, ClassType):
                return self._lower_bool_condition(node.args[0], cur_init)
            return CallExpr("bool", args, Type.BOOL, is_builtin=True)
        if name == "list":
            if len(args) == 0:
                if isinstance(expected_ty, ListType):
                    return CallExpr("list", (), expected_ty, is_builtin=True)
                if self.infer_empty:
                    return ListLitExpr(elements=(), ty=ListType(Type.UNKNOWN))
                raise self._err(node, "Empty list() requires an explicit type annotation")
            if len(args) == 1:
                it = self._lower_iterable(node.args[0], cur_init)
                if isinstance(args[0].ty, ListType):
                    assert isinstance(it.ty, ListType)
                    return CallExpr("list", (it,), ListType(it.ty.elem), is_builtin=True)
                return it
            raise self._err(node, "list() expects 0 or 1 arguments")
        if name in ("bytes", "bytearray"):
            return self._make_bytes(name, node, cur_init)
        if name == "tuple":
            if len(args) == 0:
                return self._lower_expr(
                    ast.copy_location(ast.Tuple([], ast.Load()), node), cur_init, expected_ty
                )
            if (
                len(args) == 1
                and not is_bytes(args[0].ty)
                and isinstance(args[0].ty, (TupleType, VarTupleType))
            ):
                return args[0]
            if len(args) == 1:
                it = self._lower_iterable(node.args[0], cur_init)
                assert isinstance(it.ty, ListType)
                return CallExpr("list", (it,), VarTupleType(it.ty.elem), is_builtin=True)
            raise self._err(node, "tuple() expects 0 or 1 arguments")
        if name == "dict":
            if len(args) == 0:
                if isinstance(expected_ty, DictType):
                    return CallExpr("dict", (), expected_ty, is_builtin=True)
                if self.infer_empty:
                    unknown = DictType(Type.UNKNOWN, Type.UNKNOWN)
                    return DictLitExpr(keys=(), values=(), ty=unknown)
                raise self._err(node, "Empty dict() requires an explicit type annotation")
            if len(args) == 1 and isinstance(args[0].ty, DictType):
                return CallExpr("dict", args, args[0].ty, is_builtin=True)
            if (
                len(args) == 1
                and isinstance(args[0].ty, ListType)
                and isinstance(args[0].ty.elem, TupleType)
                and len(args[0].ty.elem.elems) == 2
                and args[0].ty.elem.elems[0].is_hashable
            ):
                k_ty, v_ty = args[0].ty.elem.elems
                return CallExpr("dict", args, DictType(k_ty, v_ty), is_builtin=True)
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
            if len(args) != 1:
                raise self._err(node, "repr() expects 1 argument")
            shown = self._shown(args[0], node.args[0], is_repr=True)
            if shown is not args[0]:
                return shown
            return CallExpr("repr", args, Type.STR, is_builtin=True)
        if name in ("abs", "int", "float") and len(args) == 1 and isinstance(args[0].ty, ClassType):
            return self._call_special(args[0], f"__{name}__", (), node)
        if name == "abs":
            if len(args) != 1 or not args[0].ty.is_numeric:
                raise self._err(node, "abs() expects 1 numeric argument (int or float)")
            return CallExpr("abs", args, args[0].ty, is_builtin=True)
        if name == "round":
            if len(args) == 1 and args[0].ty.is_numeric:
                return CallExpr("round", args, Type.INT, is_builtin=True)
            if len(args) == 2 and args[0].ty.is_numeric and args[1].ty == Type.INT:
                return CallExpr("round", args, args[0].ty, is_builtin=True)
            raise self._err(node, "round() expects (num) or (num, int)")
        if name == "divmod":
            if len(args) == 2 and args[0].ty == Type.INT and args[1].ty == Type.INT:
                return CallExpr("divmod", args, TupleType((Type.INT, Type.INT)), is_builtin=True)
            if len(args) == 2 and args[0].ty.is_numeric and args[1].ty.is_numeric:
                return CallExpr(
                    "divmod", args, TupleType((Type.FLOAT, Type.FLOAT)), is_builtin=True
                )
            raise self._err(node, "divmod() expects 2 numeric arguments")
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
            if len(args) == 1:
                # any(xs) is any(x for x in xs), which tests the truth of each element.
                var = ast.Name(id="__pyrs_any", ctx=ast.Load())
                store = ast.Name(id="__pyrs_any", ctx=ast.Store())
                gen = ast.comprehension(target=store, iter=node.args[0], ifs=[], is_async=0)
                each = ast.GeneratorExp(elt=var, generators=[gen])
                call = ast.Call(func=node.func, args=[each], keywords=[])
                ast.fix_missing_locations(ast.copy_location(call, node))
                return self._lower_call(call, cur_init)
            raise self._err(node, f"{name}() expects 1 iterable argument")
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
                for a, raw in zip(args, node.args, strict=True):
                    if a.ty != out_ty:
                        self._require_same_number(a, raw)
                return CallExpr(name, args, out_ty, is_builtin=True)
            if len(args) >= 2 and all(a.ty == Type.STR for a in args):
                return CallExpr(name, args, Type.STR, is_builtin=True)
            kinds = (ClassType, TupleType, ListType)
            if len(args) == 1 and isinstance(args[0].ty, ListType):
                values = node.args[0]
            elif len(args) >= 2 and args[0].ty == args[1].ty and isinstance(args[0].ty, kinds):
                values = ast.List(node.args, ast.Load())
            else:
                raise self._err(node, f"{name}() expects a list/set or 2+ numeric/str arguments")
            one = ast.copy_location(ast.Call(node.func, [values], []), node)
            return self._lower_min_max(name, ast.fix_missing_locations(one), cur_init)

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
        if fn_name == "full" and len(node.args) == 2:
            return self._full(node, cur_init)
        if fn_name not in ("zeros", "ones", "empty", "array"):
            return self._numpy_function(fn_name, node, cur_init)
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
            if isinstance(src_list.ty, ListType) and isinstance(src_list.ty.elem, ListType):
                return self._table(src_list, node)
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

        raise AssertionError(fn_name)

    def _lower_math_call(
        self,
        fn_name: str,
        raw_args: list[ast.expr],
        node: ast.AST,
        cur_init: set[str],
    ) -> Expr:
        more = load_library("_math_more")
        variant = f"_hypot{len(raw_args)}" if fn_name == "hypot" else fn_name
        if variant in more and isinstance(node, ast.Call):
            return self._lower_generic_call(more[variant], node, cur_init)
        if fn_name not in MATH_FUNCTIONS:
            raise self._err(
                node,
                f"Unsupported math function 'math.{fn_name}'",
                hint=f"Supported math functions: {', '.join(sorted(MATH_FUNCTIONS))}",
            )
        arities, ret_ty = MATH_FUNCTIONS[fn_name]
        if len(raw_args) not in arities:
            wanted = " or ".join(str(n) for n in arities)
            raise self._err(
                node,
                f"math.{fn_name}() expects {wanted} argument(s), got {len(raw_args)}",
            )
        args = tuple(self._as_int(self._lower_expr(a, cur_init)) for a in raw_args)
        for idx, arg in enumerate(args):
            if fn_name in INT_ONLY_MATH and arg.ty != Type.INT:
                raise self._err(
                    raw_args[idx], f"math.{fn_name}() argument must be 'int', got '{arg.ty}'"
                )
            if not arg.ty.is_numeric:
                raise self._err(
                    raw_args[idx],
                    f"math.{fn_name}() argument {idx + 1} must be numeric, got '{arg.ty}'",
                )
        return MathCallExpr(name=fn_name, args=args, ty=ret_ty)

    def _ordering_fields(self, node: ast.expr, ty: PyrsType) -> ast.expr | None:
        """What `@dataclass(order=True)` compares: the tuple of all fields."""
        meta = self.module_classes.get(ty.name) if isinstance(ty, ClassType) else None
        if meta is None or not meta.order or place_key(node) is None:
            return None
        parts: list[ast.expr] = []
        for f in meta.fields:
            part: ast.expr = ast.Attribute(node, f.name, ast.Load())
            if not is_orderable(f.ty):
                inner = self._ordering_fields(part, f.ty)
                if inner is None:
                    return None
                part = inner
            parts.append(part)
        made = ast.Tuple(parts, ast.Load())
        return ast.fix_missing_locations(ast.copy_location(made, node))

    def _lower_ordered(
        self, name: str, node: ast.Call, elem: PyrsType, cur_init: set[str]
    ) -> Expr | None:
        """`sorted`, `min` or `max` of objects, by their fields or their `__lt__` method."""
        meta = self.module_classes.get(elem.name) if isinstance(elem, ClassType) else None
        if meta is None:
            return None
        if meta.order:
            item = ast.arguments([], [ast.arg("__item")], None, [], [], None, [])
            same = ast.Lambda(item, ast.Name("__item", ast.Load()))
            call = ast.Call(node.func, node.args, [*node.keywords, ast.keyword("key", same)])
        else:
            reverse = [k for k in node.keywords if k.arg == "reverse"]
            fixed = reverse and isinstance(reverse[0].value, ast.Constant)
            if "__lt__" not in meta.methods or len(reverse) != len(node.keywords):
                return None
            if reverse and not fixed:
                return None
            back = bool(reverse) and bool(reverse[0].value.value)  # type: ignore[attr-defined]
            function = load_library("_ordering")[f"_{name}{'_reversed' if back else ''}"]
            call = ast.Call(node.func, node.args, [])
            ast.fix_missing_locations(ast.copy_location(call, node))
            return self._lower_generic_call(function, call, cur_init)
        ast.fix_missing_locations(ast.copy_location(call, node))
        return self._lower_call(call, cur_init)

    def _lower_key(
        self, func: str, node: ast.expr, elem_ty: PyrsType, cur_init: set[str]
    ) -> tuple[str, Expr]:
        """Lower `key=lambda x: ...`; returns the parameter name and the body."""
        if not isinstance(node, ast.Lambda) or len(node.args.args) != 1 or node.args.defaults:
            raise self._err(node, f"{func}(key=...) requires a 1-argument lambda or function name")
        param = node.args.args[0].arg
        self._validate_ident(param, node)
        prev_ty = self.var_types.get(param)
        prev_narrowed = self.narrowed.pop(param, None)
        self.var_types[param] = elem_ty
        try:
            body = self._lower_expr(node.body, cur_init | {param})
            fields = None if is_orderable(body.ty) else self._ordering_fields(node.body, body.ty)
            if fields is not None:
                body = self._lower_expr(fields, cur_init | {param})
        finally:
            if prev_ty is None:
                self.var_types.pop(param, None)
            else:
                self.var_types[param] = prev_ty
            if prev_narrowed is not None:
                self.narrowed[param] = prev_narrowed
        if not is_orderable(body.ty):
            raise self._err(node.body, f"{func}() key type '{body.ty}' is not orderable")
        return param, body

    def _lower_min_max(self, name: str, node: ast.Call, cur_init: set[str]) -> Expr:
        """`min(xs)`, `min(xs, default=d)` and `min(xs, key=f)`."""
        options = {kw.arg: kw.value for kw in node.keywords}
        if len(node.args) > 1 and "key" in options:
            # min(a, b, key=f) compares the same values as min([a, b], key=f).
            values = ast.copy_location(ast.List(elts=node.args, ctx=ast.Load()), node)
            node = ast.copy_location(
                ast.Call(func=node.func, args=[values], keywords=node.keywords), node
            )
        if len(node.args) != 1 or not set(options) <= {"key", "default"}:
            raise self._err(
                node,
                f"{name}() supports one iterable with key= and default=, "
                "or two or more plain values",
            )
        it = self._lower_iterable(node.args[0], cur_init)
        assert isinstance(it.ty, ListType)
        elem = it.ty.elem
        if "key" in options:
            param, body = self._lower_key(name, options["key"], elem, cur_init)
            if "default" not in options:
                return SortedCallExpr(it, None, param, body, elem, pick=name)
            raw = options["default"]
            none = isinstance(raw, ast.Constant) and raw.value is None
            ty = OptionalType(elem) if none and not isinstance(elem, OptionalType) else elem
            default = self._lower_expr(raw, cur_init, expected_ty=ty)
            default = self._coerce_assign(default, ty, raw)
            return SortedCallExpr(it, None, param, body, ty, pick=name, default=default)
        if not is_orderable(elem):
            by_object = self._lower_ordered(name, node, elem, cur_init)
            if by_object is not None:
                return by_object
            raise self._err(node, f"{name}() cannot compare values of type '{elem}'")
        args: tuple[Expr, ...] = (it,)
        if "default" in options:
            raw = options["default"]
            if isinstance(raw, ast.Constant) and raw.value is None:
                # min(xs, default=None) is min(xs, key=lambda x: x, default=None).
                same = ast.Lambda(
                    ast.arguments([], [ast.arg("__item")], None, [], [], None, []),
                    ast.Name("__item", ast.Load()),
                )
                keywords = [*node.keywords, ast.keyword("key", same)]
                keyed = ast.Call(node.func, node.args, keywords)
                ast.fix_missing_locations(ast.copy_location(keyed, node))
                return self._lower_min_max(name, keyed, cur_init)
            default = self._lower_expr(raw, cur_init, expected_ty=elem)
            args = (it, self._coerce_assign(default, elem, raw))
        return CallExpr(f"{name}_iter", args, elem, is_builtin=True)

    def _lower_lazy_iterable(self, name: str, node: ast.Call, cur_init: set[str]) -> Expr:
        """range/enumerate/zip/reversed outside a `for` header, materialised as a list."""
        if node.keywords:
            raise self._err(node, f"Unsupported keyword argument in {name}()")
        if name == "range":
            return self._lower_comp_iterable(node, cur_init)[0]
        if name == "reversed" and len(node.args) == 1:
            it = self._lower_iterable(node.args[0], cur_init)
            back = ConstExpr(-1, Type.INT)
            return SliceExpr(value=it, start=None, stop=None, ty=it.ty, step=back)
        if name == "enumerate" and len(node.args) in (1, 2):
            it = self._lower_iterable(node.args[0], cur_init)
            assert isinstance(it.ty, ListType)
            args: tuple[Expr, ...] = (it,)
            if len(node.args) == 2:
                start = self._lower_expr(node.args[1], cur_init)
                if start.ty != Type.INT:
                    raise self._err(node.args[1], "enumerate() start must be 'int'")
                args = (it, start)
            pair = TupleType((Type.INT, it.ty.elem))
            return CallExpr("enumerate", args, ListType(pair), is_builtin=True)
        if name == "zip" and len(node.args) == 1 and isinstance(node.args[0], ast.Starred):
            rows = ast.copy_location(ast.Call(node.func, [node.args[0].value], []), node)
            return self._lower_generic_call(load_library("itertools")["_transpose"], rows, cur_init)
        if name == "zip" and len(node.args) >= 2:
            its = tuple(self._lower_iterable(a, cur_init) for a in node.args)
            row = TupleType(tuple(i.ty.elem for i in its))  # type: ignore[union-attr]
            return CallExpr("zip", its, ListType(row), is_builtin=True)
        raise self._err(node, f"Unsupported arguments for {name}()")

    def _pack_rest(
        self, name: str, params: list[str], kinds: dict[str, str], node: ast.Call
    ) -> ast.Call:
        """`f(1, 2, 3)` as `f(1, rest=(2, 3))` for a function `f(a, *rest)`."""
        rest = next((p for p in params if kinds.get(p) == "vararg"), None)
        if rest is None:
            return node
        count = params.index(rest)
        if any(isinstance(a, ast.Starred) for a in node.args[:count]):
            raise self._err(node, "Argument unpacking (*args) is not supported here")
        if any(k.arg == rest for k in node.keywords):
            raise self._err(node, f"{name}() got an unexpected keyword argument '{rest}'")
        pieces: list[ast.expr] = []
        plain: list[ast.expr] = []
        for a in node.args[count:]:
            if isinstance(a, ast.Starred):
                if plain:
                    pieces.append(ast.Call(_load("tuple"), [ast.List(plain, ast.Load())], []))
                    plain = []
                pieces.append(ast.Call(_load("tuple"), [a.value], []))
            else:
                plain.append(a)
        if plain or not pieces:
            pieces.append(ast.Tuple(plain, ast.Load()))
        packed = pieces[0]
        for piece in pieces[1:]:
            packed = ast.BinOp(packed, ast.Add(), piece)
        packed = ast.fix_missing_locations(ast.copy_location(packed, node))
        keywords = [ast.keyword(rest, packed), *node.keywords]
        return ast.copy_location(ast.Call(node.func, node.args[:count], keywords), node)

    def _lower_sibling_call(self, callee: FuncSig, node: ast.Call, cur_init: set[str]) -> CallExpr:
        """Bind positional, keyword and default arguments the way CPython does."""
        name = callee.name
        params = [p for p, _ in callee.params]
        types = dict(callee.params)
        positional = [p for p in params if callee.kinds.get(p) not in ("kwonly", "vararg")]
        node = self._pack_rest(name, params, callee.kinds, node)
        if any(isinstance(a, ast.Starred) for a in node.args):
            raise self._err(node, "Argument unpacking (*args) is not supported")
        if len(node.args) > len(positional):
            raise self._err(
                node,
                f"Function '{name}' expects {len(params)} argument(s), got {len(node.args)}",
            )
        given = dict(zip(positional, node.args, strict=False))
        for kw in node.keywords:
            if kw.arg is None:
                raise self._err(kw, "Argument unpacking (**kwargs) is not supported")
            if kw.arg not in types or callee.kinds.get(kw.arg) == "posonly":
                raise self._err(kw, f"{name}() got an unexpected keyword argument '{kw.arg}'")
            if kw.arg in given:
                raise self._err(kw, f"{name}() got multiple values for argument '{kw.arg}'")
            given[kw.arg] = kw.value
        order = list(given)
        calls = [p for p, a in given.items() if any(isinstance(n, ast.Call) for n in ast.walk(a))]
        if len(calls) > 1 and sorted(order, key=params.index) != order:
            raise self._err(
                node,
                "Keyword arguments containing calls must follow the parameter order",
                hint="Store the results in variables first",
            )
        out: list[Expr] = []
        for p in params:
            if p in given:
                raw = given[p]
                val = self._lower_expr(raw, cur_init, expected_ty=types[p])
                if p in callee.iterables and not isinstance(val.ty, ListType):
                    val = self._lower_iterable(raw, cur_init)
                out.append(self._coerce_assign(val, types[p], raw))
            elif p in callee.defaults:
                out.append(callee.defaults[p])
            else:
                raise self._err(
                    node,
                    f"Function '{name}' expects {len(params)} argument(s), got {len(given)}: "
                    f"missing '{p}'",
                )
        return CallExpr(name, tuple(out), callee.return_ty, is_builtin=False)
