"""Type-directed method call lowering mixin."""

from __future__ import annotations

import ast

from pyrs.ir import (
    ClassType,
    DictType,
    Expr,
    ListType,
    MethodCallExpr,
    OptionalType,
    SetType,
    TupleType,
    Type,
)


class _MethodsMixin:
    """Type-directed method call lowering mixin."""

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
            if method == "remove":
                if len(node.args) != 1:
                    raise self._err(node, "list.remove() expects exactly 1 argument")
                tname = _mut_list_target()
                arg = self._lower_expr(node.args[0], cur_init, expected_ty=receiver.ty.elem)
                arg = self._coerce_assign(arg, receiver.ty.elem, node.args[0])
                self.mutated_vars.add(tname)
                return MethodCallExpr(receiver=receiver, method="remove", args=(arg,), ty=Type.VOID)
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
            if method == "pop":
                if len(node.args) != 0:
                    raise self._err(node, "set.pop() takes no arguments")
                if not isinstance(node.func.value, ast.Name):
                    raise self._err(node, "set.pop() must be called on a named set variable")
                self.mutated_vars.add(node.func.value.id)
                return MethodCallExpr(
                    receiver=receiver, method="pop", args=(), ty=receiver.ty.elem
                )
            if method == "update":
                if len(node.args) != 1:
                    raise self._err(node, "set.update() expects 1 set argument")
                if not isinstance(node.func.value, ast.Name):
                    raise self._err(node, "set.update() must be called on a named set variable")
                other = self._lower_expr(node.args[0], cur_init, expected_ty=receiver.ty)
                if other.ty != receiver.ty:
                    raise self._err(
                        node.args[0], f"set.update() expects '{receiver.ty}', got '{other.ty}'"
                    )
                self.mutated_vars.add(node.func.value.id)
                return MethodCallExpr(
                    receiver=receiver, method="update", args=(other,), ty=Type.VOID
                )
            if method in ("union", "intersection", "difference", "symmetric_difference"):
                if len(node.args) != 1:
                    raise self._err(node, f"set.{method}() expects 1 set argument")
                other = self._lower_expr(node.args[0], cur_init, expected_ty=receiver.ty)
                if other.ty != receiver.ty:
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
                if other.ty != receiver.ty:
                    raise self._err(
                        node.args[0], f"set.{method}() expects '{receiver.ty}', got '{other.ty}'"
                    )
                return MethodCallExpr(
                    receiver=receiver, method=method, args=(other,), ty=Type.BOOL
                )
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
            if method in (
                "strip", "lstrip", "rstrip", "lower", "upper", "title", "capitalize", "swapcase",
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
            if method == "pop":
                if len(node.args) != 0:
                    raise self._err(node, "set.pop() takes no arguments")
                if not isinstance(node.func.value, ast.Name):
                    raise self._err(node, "set.pop() must be called on a named set variable")
                self.mutated_vars.add(node.func.value.id)
                return MethodCallExpr(
                    receiver=receiver, method="pop", args=(), ty=receiver.ty.elem
                )
            if method == "update":
                if len(node.args) != 1:
                    raise self._err(node, "set.update() expects 1 set argument")
                if not isinstance(node.func.value, ast.Name):
                    raise self._err(node, "set.update() must be called on a named set variable")
                other = self._lower_expr(node.args[0], cur_init, expected_ty=receiver.ty)
                if other.ty != receiver.ty:
                    raise self._err(
                        node.args[0], f"set.update() expects '{receiver.ty}', got '{other.ty}'"
                    )
                self.mutated_vars.add(node.func.value.id)
                return MethodCallExpr(
                    receiver=receiver, method="update", args=(other,), ty=Type.VOID
                )
            if method in ("union", "intersection", "difference", "symmetric_difference"):
                if len(node.args) != 1:
                    raise self._err(node, f"set.{method}() expects 1 set argument")
                other = self._lower_expr(node.args[0], cur_init, expected_ty=receiver.ty)
                if other.ty != receiver.ty:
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
                if other.ty != receiver.ty:
                    raise self._err(
                        node.args[0], f"set.{method}() expects '{receiver.ty}', got '{other.ty}'"
                    )
                return MethodCallExpr(
                    receiver=receiver, method=method, args=(other,), ty=Type.BOOL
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
