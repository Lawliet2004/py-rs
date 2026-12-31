"""Type-directed method call lowering mixin."""

from __future__ import annotations

import ast

from pyrs.frontend.bytes import is_bytes
from pyrs.frontend.generators import UsesGenerator
from pyrs.frontend.library import load_library
from pyrs.ir import (
    ArrayType,
    BoolOpExpr,
    BoolOpKind,
    ByteArrayType,
    BytesType,
    CallExpr,
    ClassType,
    ConstExpr,
    ConstructExpr,
    DequeType,
    DictType,
    Expr,
    FrozenSetType,
    ListType,
    MethodCallExpr,
    OptionalType,
    PyrsType,
    SetType,
    StaticMethodCallExpr,
    TupleType,
    Type,
    UnwrapOptExpr,
    VarExpr,
    VarTupleType,
    has_unknown,
    is_orderable,
)

_NEW_VALUES = (CallExpr, MethodCallExpr, StaticMethodCallExpr, ConstructExpr)


class NotAList(Exception):
    """An element swap was tried on something other than a list; desugar it differently."""

    def __init__(self, place: str) -> None:
        super().__init__(place)
        self.place = place


_SET_CHANGES = frozenset(
    "add remove discard pop clear update difference_update intersection_update "
    "symmetric_difference_update".split()
)


def same_elements(a: PyrsType, b: PyrsType) -> bool:
    """Whether `a` and `b` are both sets, frozen or not, of the same type of elements."""
    return isinstance(a, SetType) and isinstance(b, SetType) and a.elem == b.elem


class _MethodsMixin:
    """Type-directed method call lowering mixin."""

    def _lower_deque_method(
        self, receiver: Expr, node: ast.Call, cur_init: set[str]
    ) -> MethodCallExpr:
        assert isinstance(node.func, ast.Attribute) and isinstance(receiver.ty, DequeType)
        method, place, elem = node.func.attr, node.func.value, receiver.ty.elem
        counts = {
            **dict.fromkeys(("append", "appendleft", "extend", "extendleft", "count"), (1, 1)),
            **dict.fromkeys(("pop", "popleft", "clear", "copy", "reverse"), (0, 0)),
            "rotate": (0, 1),
        }
        if method not in counts:
            raise self._err(node, f"Unsupported deque method '{method}'")
        low, high = counts[method]
        if not low <= len(node.args) <= high or node.keywords:
            raise self._err(node, f"deque.{method}() got the wrong number of arguments")
        args: tuple[Expr, ...] = ()
        ty: PyrsType = Type.VOID
        if method in ("append", "appendleft", "count"):
            arg = self._lower_expr(node.args[0], cur_init, expected_ty=elem)
            self._refine(place, DequeType(arg.ty))
            args = (self._coerce_assign(arg, elem, node.args[0]),)
            ty = Type.INT if method == "count" else Type.VOID
        elif method in ("extend", "extendleft"):
            items = self._lower_iterable(node.args[0], cur_init)
            assert isinstance(items.ty, ListType)
            self._refine(place, DequeType(items.ty.elem))
            args = (self._coerce_assign(items, ListType(elem), node.args[0]),)
        elif method == "rotate":
            steps: Expr = ConstExpr(1, Type.INT)
            if node.args:
                steps = self._lower_expr(node.args[0], cur_init)
            args = (self._coerce_assign(steps, Type.INT, node),)
        elif method in ("pop", "popleft"):
            ty = elem
        elif method == "copy":
            ty = receiver.ty
        if method not in ("count", "copy"):
            self._lower_place(place, cur_init)
        return MethodCallExpr(receiver=receiver, method=method, args=args, ty=ty)

    def _translated(self, node: ast.Call, cur_init: set[str]) -> Expr:
        assert isinstance(node.func, ast.Attribute)
        table = self._lower_expr(node.args[0], cur_init).ty
        kinds: dict[PyrsType, str] = {
            DictType(Type.INT, Type.INT): "codes",
            DictType(Type.INT, OptionalType(Type.INT)): "optional",
            DictType(Type.INT, Type.STR): "texts",
        }
        if table not in kinds:
            raise self._err(
                node, f"str.translate() needs a table from str.maketrans(), got '{table}'"
            )
        call = ast.Call(node.func, [node.func.value, node.args[0]], [])
        function = load_library("_strings")[f"_translate_{kinds[table]}"]
        return self._lower_generic_call(function, ast.copy_location(call, node), cur_init)

    def _lower_method_call(self, node: ast.Call, cur_init: set[str]) -> MethodCallExpr:
        assert isinstance(node.func, ast.Attribute)
        method = node.func.attr
        inner = node.func.value
        if (
            method in ("append", "add")
            and len(node.args) == 1
            and isinstance(inner, ast.Call)
            and isinstance(inner.func, ast.Attribute)
            and inner.func.attr == "setdefault"
            and len(inner.args) == 2
        ):
            grouped = self._lower_setdefault_append(inner.func.value, inner.args, node, cur_init)
            if grouped is not None:
                return grouped
        if method == "maketrans" and ast.unparse(inner) == "str" and "str" not in self.var_types:
            made = load_library("_strings").get(f"_maketrans{len(node.args)}")
            if made is None or node.keywords:
                raise self._err(node, "str.maketrans() needs one dict or two or three strings")
            return self._lower_generic_call(made, node, cur_init)
        changed = self._named_tuple_method(node, cur_init)
        if changed is not None:
            return changed
        number = self._int_conversion(node, cur_init)
        if number is not None:
            return number
        receiver = self._lower_expr(inner, cur_init)
        if method == "translate" and receiver.ty == Type.STR and len(node.args) == 1:
            return self._translated(node, cur_init)
        if method == "__swap":
            if isinstance(receiver.ty, VarTupleType) and not isinstance(receiver.ty, ByteArrayType):
                kind = "bytes" if isinstance(receiver.ty, BytesType) else "tuple"
                raise self._err(node, f"'{kind}' object does not support item assignment")
            if not isinstance(receiver.ty, ListType) or isinstance(
                receiver.ty, (ByteArrayType, DequeType)
            ):
                raise NotAList(ast.dump(inner))
            self._lower_place(inner, cur_init)
            idx = tuple(self._lower_expr(a, cur_init) for a in node.args)
            for i, a in zip(idx, node.args, strict=True):
                if i.ty != Type.INT:
                    raise self._err(a, f"List index must be 'int', got '{i.ty}'")
            return MethodCallExpr(receiver, "__swap", idx, Type.VOID)
        if isinstance(receiver.ty, OptionalType):
            receiver = UnwrapOptExpr(value=receiver, ty=receiver.ty.inner, attr=method)
        if isinstance(receiver.ty, DequeType):
            return self._lower_deque_method(receiver, node, cur_init)
        if isinstance(receiver.ty, ArrayType):
            return self._array_method(receiver, node, cur_init)
        if isinstance(receiver.ty, FrozenSetType) and method in _SET_CHANGES:
            raise self._err(node, f"'frozenset' object has no attribute '{method}'")
        if is_bytes(receiver.ty):
            return self._bytes_method(receiver, node, cur_init)
        if method == "encode" and receiver.ty == Type.STR and self._is_utf8(node.args):
            if not node.keywords:
                return CallExpr("bytes:encode", (receiver,), BytesType(Type.INT), is_builtin=True)
        generator = self._generator_method(receiver.ty, method)
        if generator is not None:
            raise UsesGenerator(node, generator, method=True)
        special = self._lower_optional_method(receiver, node, cur_init)
        if special is not None:
            return special

        # list[T] methods
        if isinstance(receiver.ty, VarTupleType) and method not in ("count", "index"):
            raise self._err(node, f"'tuple' object has no attribute '{method}'")
        if isinstance(receiver.ty, ListType):
            if method == "append":
                if len(node.args) != 1:
                    raise self._err(node, "list.append() expects exactly 1 argument")
                arg = self._lower_expr(node.args[0], cur_init, expected_ty=receiver.ty.elem)
                self._refine(inner, ListType(arg.ty))
                arg = self._coerce_assign(arg, receiver.ty.elem, node.args[0])
                self._lower_place(node.func.value, cur_init)
                return MethodCallExpr(receiver=receiver, method="append", args=(arg,), ty=Type.VOID)
            if method == "remove":
                if len(node.args) != 1:
                    raise self._err(node, "list.remove() expects exactly 1 argument")
                arg = self._lower_expr(node.args[0], cur_init, expected_ty=receiver.ty.elem)
                arg = self._coerce_assign(arg, receiver.ty.elem, node.args[0])
                self._lower_place(node.func.value, cur_init)
                return MethodCallExpr(receiver=receiver, method="remove", args=(arg,), ty=Type.VOID)
            if method == "pop":
                if len(node.args) > 1:
                    raise self._err(node, "list.pop() expects 0 or 1 int argument")
                pop_args: tuple[Expr, ...] = ()
                if len(node.args) == 1:
                    idx_a = self._lower_expr(node.args[0], cur_init)
                    if idx_a.ty != Type.INT:
                        raise self._err(node.args[0], "list.pop() index must be 'int'")
                    pop_args = (idx_a,)
                self._lower_place(node.func.value, cur_init)
                return MethodCallExpr(
                    receiver=receiver, method="pop", args=pop_args, ty=receiver.ty.elem
                )
            if method == "extend":
                if len(node.args) != 1:
                    raise self._err(node, "list.extend() expects 1 list argument")
                arg = self._lower_expr(node.args[0], cur_init, expected_ty=receiver.ty)
                if not isinstance(arg.ty, ListType):
                    arg = self._lower_iterable(node.args[0], cur_init)
                self._refine(inner, arg.ty)
                if arg.ty != receiver.ty:
                    raise self._err(
                        node.args[0], f"list.extend() expects '{receiver.ty}', got '{arg.ty}'"
                    )
                self._lower_place(node.func.value, cur_init)
                return MethodCallExpr(receiver=receiver, method="extend", args=(arg,), ty=Type.VOID)
            if method == "insert":
                if len(node.args) != 2:
                    raise self._err(node, "list.insert() expects 2 arguments (index, value)")
                idx_a = self._lower_expr(node.args[0], cur_init)
                if idx_a.ty != Type.INT:
                    raise self._err(node.args[0], "list.insert() index must be 'int'")
                val_a = self._lower_expr(node.args[1], cur_init, expected_ty=receiver.ty.elem)
                self._refine(inner, ListType(val_a.ty))
                val_a = self._coerce_assign(val_a, receiver.ty.elem, node.args[1])
                self._lower_place(node.func.value, cur_init)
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
                if not is_orderable(receiver.ty.elem):
                    raise self._err(node, f"Cannot sort list of '{receiver.ty.elem}'")
                rev_args: tuple[Expr, ...] = ()
                for kw in node.keywords:
                    if kw.arg == "reverse":
                        rev_args = (self._lower_bool_condition(kw.value, cur_init),)
                    else:
                        raise self._err(kw, f"Unsupported list.sort() keyword '{kw.arg}'")
                self._lower_place(node.func.value, cur_init)
                return MethodCallExpr(receiver=receiver, method="sort", args=rev_args, ty=Type.VOID)
            if method in ("reverse", "clear"):
                if len(node.args) != 0:
                    raise self._err(node, f"list.{method}() takes no arguments")
                self._lower_place(node.func.value, cur_init)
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
                arg = self._lower_expr(node.args[0], cur_init, expected_ty=receiver.ty.elem)
                self._refine(inner, SetType(arg.ty))
                if not arg.ty.is_hashable:
                    raise self._err(node.args[0], f"Set element type '{arg.ty}' is not hashable")
                arg = self._coerce_assign(arg, receiver.ty.elem, node.args[0])
                self._lower_place(node.func.value, cur_init)
                return MethodCallExpr(receiver=receiver, method=method, args=(arg,), ty=Type.VOID)
            if method == "pop":
                if len(node.args) != 0:
                    raise self._err(node, "set.pop() takes no arguments")
                self._lower_place(node.func.value, cur_init)
                return MethodCallExpr(receiver=receiver, method="pop", args=(), ty=receiver.ty.elem)
            if method == "update":
                if len(node.args) != 1:
                    raise self._err(node, "set.update() expects 1 set argument")
                other = self._lower_expr(node.args[0], cur_init, expected_ty=receiver.ty)
                if not isinstance(other.ty, SetType):
                    other = self._lower_iterable(node.args[0], cur_init)
                    assert isinstance(other.ty, ListType)
                    if other.ty.elem.is_hashable:
                        other = CallExpr("set", (other,), SetType(other.ty.elem), is_builtin=True)
                self._refine(inner, other.ty)
                if other.ty != receiver.ty:
                    raise self._err(
                        node.args[0], f"set.update() expects '{receiver.ty}', got '{other.ty}'"
                    )
                self._lower_place(node.func.value, cur_init)
                return MethodCallExpr(
                    receiver=receiver, method="update", args=(other,), ty=Type.VOID
                )
            if method in ("union", "intersection", "difference", "symmetric_difference"):
                if len(node.args) != 1:
                    raise self._err(node, f"set.{method}() expects 1 set argument")
                other = self._lower_expr(node.args[0], cur_init, expected_ty=receiver.ty)
                if not same_elements(other.ty, receiver.ty):
                    raise self._err(
                        node.args[0], f"set.{method}() expects '{receiver.ty}', got '{other.ty}'"
                    )
                return MethodCallExpr(
                    receiver=receiver, method=method, args=(other,), ty=receiver.ty
                )
            if method in ("issubset", "issuperset", "isdisjoint"):
                if len(node.args) != 1:
                    raise self._err(node, f"set.{method}() expects 1 set argument")
                other = self._lower_expr(node.args[0], cur_init, expected_ty=receiver.ty)
                if not same_elements(other.ty, receiver.ty):
                    raise self._err(
                        node.args[0], f"set.{method}() expects '{receiver.ty}', got '{other.ty}'"
                    )
                return MethodCallExpr(receiver=receiver, method=method, args=(other,), ty=Type.BOOL)
            if method == "clear":
                if len(node.args) != 0:
                    raise self._err(node, "set.clear() takes no arguments")
                self._lower_place(node.func.value, cur_init)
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
            if method in ("strip", "lstrip", "rstrip") and len(node.args) == 1:
                chars = self._lower_expr(node.args[0], cur_init)
                if chars.ty != Type.STR:
                    raise self._err(node.args[0], f"str.{method}() expects 'str'")
                return MethodCallExpr(receiver=receiver, method=method, args=(chars,), ty=Type.STR)
            if method in (
                "strip",
                "lstrip",
                "rstrip",
                "lower",
                "upper",
                "title",
                "capitalize",
                "swapcase",
            ):
                if len(node.args) != 0:
                    raise self._err(node, f"str.{method}() takes no arguments in py-rs")
                return MethodCallExpr(receiver=receiver, method=method, args=(), ty=Type.STR)
            if method in ("isdigit", "isalpha", "isspace", "isalnum", "islower", "isupper"):
                if len(node.args) != 0:
                    raise self._err(node, f"str.{method}() takes no arguments")
                return MethodCallExpr(receiver=receiver, method=method, args=(), ty=Type.BOOL)
            if method in ("removeprefix", "removesuffix"):
                if len(node.args) != 1:
                    raise self._err(node, f"str.{method}() expects 1 str argument")
                arg = self._lower_expr(node.args[0], cur_init)
                if arg.ty != Type.STR:
                    raise self._err(node.args[0], f"str.{method}() expects 'str', got '{arg.ty}'")
                return MethodCallExpr(receiver=receiver, method=method, args=(arg,), ty=Type.STR)
            if method == "splitlines":
                if len(node.args) != 0:
                    raise self._err(node, "str.splitlines() takes no arguments in py-rs")
                return MethodCallExpr(
                    receiver=receiver, method="splitlines", args=(), ty=ListType(Type.STR)
                )
            if (
                method in ("startswith", "endswith")
                and len(node.args) == 1
                and isinstance(node.args[0], ast.Tuple)
                and node.args[0].elts
                and isinstance(receiver, (VarExpr, ConstExpr))
            ):
                options = tuple(self._lower_expr(e, cur_init) for e in node.args[0].elts)
                if any(o.ty != Type.STR for o in options):
                    raise self._err(node.args[0], f"str.{method}() expects 'str' options")
                checks = tuple(MethodCallExpr(receiver, method, (o,), Type.BOOL) for o in options)
                return BoolOpExpr(op=BoolOpKind.OR, values=checks)
            if method in ("startswith", "endswith"):
                if len(node.args) != 1:
                    raise self._err(node, f"str.{method}() expects 1 str argument")
                arg = self._lower_expr(node.args[0], cur_init)
                if arg.ty != Type.STR:
                    raise self._err(node.args[0], f"str.{method}() expects 'str', got '{arg.ty}'")
                return MethodCallExpr(receiver=receiver, method=method, args=(arg,), ty=Type.BOOL)
            if method in ("find", "rfind", "index", "rindex", "count"):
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
            if method in ("zfill", "ljust", "rjust", "center"):
                if len(node.args) != 1:
                    raise self._err(node, f"str.{method}() expects 1 int width argument")
                w = self._lower_expr(node.args[0], cur_init)
                if w.ty != Type.INT:
                    raise self._err(node.args[0], f"str.{method}() width must be 'int'")
                return MethodCallExpr(receiver=receiver, method=method, args=(w,), ty=Type.STR)
            if method in ("partition", "rpartition"):
                if len(node.args) != 1:
                    raise self._err(node, f"str.{method}() expects 1 str separator")
                sep = self._lower_expr(node.args[0], cur_init)
                if sep.ty != Type.STR:
                    raise self._err(node.args[0], f"str.{method}() separator must be 'str'")
                return MethodCallExpr(
                    receiver=receiver,
                    method=method,
                    args=(sep,),
                    ty=TupleType((Type.STR, Type.STR, Type.STR)),
                )
            if method == "split":
                limit_node = node.args[1] if len(node.args) == 2 else None
                for kw in node.keywords:
                    if kw.arg != "maxsplit" or limit_node is not None:
                        raise self._err(kw, f"Unsupported str.split() keyword '{kw.arg}'")
                    limit_node = kw.value
                if limit_node is not None:
                    sep = self._lower_expr(node.args[0], cur_init) if node.args else None
                    limit = self._lower_expr(limit_node, cur_init)
                    if sep is None or sep.ty != Type.STR or limit.ty != Type.INT:
                        raise self._err(node, "str.split() with maxsplit expects (str, int)")
                    return MethodCallExpr(receiver, "splitn", (sep, limit), ListType(Type.STR))
            if method in ("split", "rsplit"):
                if len(node.args) == 0:
                    return MethodCallExpr(
                        receiver=receiver, method="split_whitespace", args=(), ty=ListType(Type.STR)
                    )
                if len(node.args) != 1:
                    raise self._err(node, f"str.{method}() expects 0 or 1 str separator argument")
                arg = self._lower_expr(node.args[0], cur_init)
                if arg.ty != Type.STR:
                    raise self._err(
                        node.args[0], f"str.{method}() separator must be 'str', got '{arg.ty}'"
                    )
                return MethodCallExpr(
                    receiver=receiver, method=method, args=(arg,), ty=ListType(Type.STR)
                )
            if method == "join":
                if len(node.args) != 1:
                    raise self._err(node, "str.join() expects 1 list[str] argument")
                arg = self._lower_iterable(node.args[0], cur_init)
                if not isinstance(arg.ty, ListType) or arg.ty.elem != Type.STR:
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
            if method == "items":
                if node.args:
                    raise self._err(node, "dict.items() takes no arguments")
                pair = TupleType((receiver.ty.key, receiver.ty.value))
                return MethodCallExpr(receiver, "items", (), ListType(pair))
            if method == "popitem":
                if node.args:
                    raise self._err(node, "dict.popitem() takes no arguments")
                self._lower_place(inner, cur_init)
                pair = TupleType((receiver.ty.key, receiver.ty.value))
                return MethodCallExpr(receiver, "popitem", (), pair)
            if has_unknown(receiver.ty) and method in ("get", "setdefault") and len(node.args) == 2:
                k_ty = self._lower_expr(node.args[0], cur_init).ty
                v_ty = self._lower_expr(node.args[1], cur_init).ty
                self._refine(inner, DictType(k_ty, v_ty))
            if has_unknown(receiver.ty) and method in ("get", "pop") and node.args:
                k_ty = self._lower_expr(node.args[0], cur_init).ty
                self._refine(inner, DictType(k_ty, Type.UNKNOWN))
            if method == "get":
                if len(node.args) == 1:
                    k = self._lower_expr(node.args[0], cur_init, expected_ty=receiver.ty.key)
                    k = self._coerce_assign(k, receiver.ty.key, node.args[0])
                    return MethodCallExpr(
                        receiver=receiver,
                        method="get_opt",
                        args=(k,),
                        ty=receiver.ty.value
                        if isinstance(receiver.ty.value, OptionalType)
                        else OptionalType(receiver.ty.value),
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
                k = self._lower_expr(node.args[0], cur_init, expected_ty=receiver.ty.key)
                k = self._coerce_assign(k, receiver.ty.key, node.args[0])
                d = self._lower_expr(node.args[1], cur_init, expected_ty=receiver.ty.value)
                d = self._coerce_assign(d, receiver.ty.value, node.args[1])
                self._lower_place(node.func.value, cur_init)
                return MethodCallExpr(
                    receiver=receiver, method="setdefault", args=(k, d), ty=receiver.ty.value
                )
            if method == "pop":
                if len(node.args) not in (1, 2):
                    raise self._err(node, "dict.pop() expects 1 or 2 arguments")
                k = self._lower_expr(node.args[0], cur_init, expected_ty=receiver.ty.key)
                k = self._coerce_assign(k, receiver.ty.key, node.args[0])
                value_ty = receiver.ty.value
                if (
                    len(node.args) == 2
                    and ast.unparse(node.args[1]) == "None"
                    and not isinstance(value_ty, OptionalType)
                    and not has_unknown(value_ty)
                ):
                    self._lower_place(node.func.value, cur_init)
                    return MethodCallExpr(receiver, "pop_opt", (k,), OptionalType(value_ty))
                pop_d_args: tuple[Expr, ...] = (k,)
                if len(node.args) == 2:
                    d = self._lower_expr(node.args[1], cur_init, expected_ty=receiver.ty.value)
                    d = self._coerce_assign(d, receiver.ty.value, node.args[1])
                    pop_d_args = (k, d)
                self._lower_place(node.func.value, cur_init)
                return MethodCallExpr(
                    receiver=receiver, method="pop", args=pop_d_args, ty=receiver.ty.value
                )
            if method == "update":
                if len(node.args) != 1:
                    raise self._err(node, "dict.update() expects 1 dict argument")
                other = self._lower_expr(node.args[0], cur_init, expected_ty=receiver.ty)
                self._refine(inner, other.ty)
                if other.ty != receiver.ty:
                    raise self._err(
                        node.args[0], f"dict.update() expects '{receiver.ty}', got '{other.ty}'"
                    )
                self._lower_place(node.func.value, cur_init)
                return MethodCallExpr(
                    receiver=receiver, method="update", args=(other,), ty=Type.VOID
                )
            if method == "clear":
                if len(node.args) != 0:
                    raise self._err(node, "dict.clear() takes no arguments")
                self._lower_place(node.func.value, cur_init)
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

        # int methods
        if receiver.ty == Type.INT and method in ("bit_length", "bit_count"):
            if len(node.args) != 0:
                raise self._err(node, f"int.{method}() takes no arguments")
            return MethodCallExpr(receiver=receiver, method=method, args=(), ty=Type.INT)

        # float methods
        if receiver.ty == Type.FLOAT and method == "is_integer":
            if len(node.args) != 0:
                raise self._err(node, "float.is_integer() takes no arguments")
            return MethodCallExpr(receiver=receiver, method="is_integer", args=(), ty=Type.BOOL)

        # User-defined @dataclass instance methods
        if isinstance(receiver.ty, ClassType) and receiver.ty.name in self.module_classes:
            cls_meta = self.module_classes[receiver.ty.name]
            if method == "copy" and method not in cls_meta.methods:
                if len(node.args) != 0:
                    raise self._err(node, f"{cls_meta.name}.copy() takes no arguments")
                return MethodCallExpr(receiver=receiver, method="copy", args=(), ty=receiver.ty)
            msig = cls_meta.methods.get(method)
            if msig is None or msig.kind != "instance":
                raise self._err(
                    node,
                    f"Dataclass '{cls_meta.name}' has no method '.{method}()'",
                )
            m_args = self._bind_method_args(cls_meta.name, msig, node, cur_init)
            if msig.self_mut and not isinstance(receiver, _NEW_VALUES):
                self._lower_place(node.func.value, cur_init)
            return MethodCallExpr(receiver=receiver, method=method, args=m_args, ty=msig.return_ty)

        chosen = self._dispatch_method(receiver, method, node, cur_init)
        if chosen is not None:
            return chosen
        if (
            isinstance(receiver.ty, OptionalType)
            and isinstance(inner, ast.Name)
            and receiver.ty.inner is not None
        ):
            raise self._err(
                node,
                f"'{inner.id}' may be None here, so '.{method}()' is not safe",
                hint=f"Check 'if {inner.id} is not None' first",
            )
        if receiver.ty == Type.RE_MATCH and method in ("group", "start", "end", "span"):
            if node.keywords or len(node.args) > 1:
                raise self._err(node, f"re.Match.{method}() expects 0 or 1 positional argument")
            idx: Expr = ConstExpr(0, Type.INT)
            if len(node.args) == 1:
                idx = self._lower_expr(node.args[0], cur_init, expected_ty=Type.INT)
                if idx.ty != Type.INT:
                    raise self._err(node.args[0], f"re.Match.{method}() group index must be int")
            res_ty: PyrsType = (
                Type.STR
                if method == "group"
                else (TupleType((Type.INT, Type.INT)) if method == "span" else Type.INT)
            )
            return MethodCallExpr(receiver=receiver, method=method, args=(idx,), ty=res_ty)

        raise self._err(
            node,
            f"Type '{receiver.ty}' has no supported method '.{method}()'",
        )

    def _lower_setdefault_append(
        self,
        dict_node: ast.expr,
        defaults: list[ast.expr],
        node: ast.Call,
        cur_init: set[str],
    ) -> MethodCallExpr | None:
        """`d.setdefault(k, []).append(v)`, or `add` for sets, in one lookup.

        None if the values of `d` have another type, or `d` is no dict.
        """
        assert isinstance(node.func, ast.Attribute)
        group = ListType if node.func.attr == "append" else SetType
        owner = self._lower_expr(dict_node, cur_init)
        if not isinstance(owner.ty, DictType):
            return None
        key = self._lower_expr(defaults[0], cur_init, expected_ty=owner.ty.key)
        value_ty = owner.ty.value
        if value_ty != Type.UNKNOWN and type(value_ty) is not group:
            return None
        elem_ty = value_ty.elem if isinstance(value_ty, (ListType, SetType)) else None
        val = self._lower_expr(node.args[0], cur_init, expected_ty=elem_ty)
        if group is SetType and not val.ty.is_hashable:
            raise self._err(node.args[0], f"Set element type '{val.ty}' is not hashable")
        self._refine(dict_node, DictType(key.ty, group(val.ty)))
        assert isinstance(value_ty, (ListType, SetType))
        default = self._lower_expr(defaults[1], cur_init, expected_ty=value_ty)
        self._lower_place(dict_node, cur_init)
        return MethodCallExpr(
            receiver=owner,
            method="setdefault_append",
            args=(
                self._coerce_assign(key, owner.ty.key, defaults[0]),
                self._coerce_assign(default, value_ty, defaults[1]),
                self._coerce_assign(val, value_ty.elem, node.args[0]),
            ),
            ty=Type.VOID,
        )
