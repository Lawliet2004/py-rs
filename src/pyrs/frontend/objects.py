"""Calls into user-defined classes: method arguments, operators and text conversion."""

from __future__ import annotations

import ast
import copy
from typing import TYPE_CHECKING

from pyrs.frontend.arrays import is_array
from pyrs.frontend.classes import SETTER_PREFIX
from pyrs.frontend.generators import UsesGenerator
from pyrs.ir import (
    ArrayType,
    BinOpKind,
    ClassType,
    CmpOpKind,
    DictType,
    Expr,
    ListType,
    MethodCallExpr,
    OptionalType,
    PyrsType,
    SetType,
    TupleType,
    Type,
    UnaryOpExpr,
    UnaryOpKind,
    UnionType,
    contains_any,
    walk,
)

if TYPE_CHECKING:
    from pyrs.frontend.types import MethodSig

_AUGMENTED = {ast.Add: "iadd", ast.Sub: "isub", ast.Mult: "imul", ast.Div: "itruediv"}
_BINARY = {
    BinOpKind.POW: "pow",
    BinOpKind.ADD: "add",
    BinOpKind.SUB: "sub",
    BinOpKind.MULT: "mul",
    BinOpKind.DIV: "truediv",
    BinOpKind.FLOOR_DIV: "floordiv",
    BinOpKind.MOD: "mod",
    BinOpKind.BIT_AND: "and",
    BinOpKind.BIT_OR: "or",
    BinOpKind.BIT_XOR: "xor",
}
# operator -> (method on the left operand, method on the right operand with sides swapped)
_ORDERING = {
    CmpOpKind.LT: ("__lt__", "__gt__"),
    CmpOpKind.GT: ("__gt__", "__lt__"),
    CmpOpKind.LT_E: ("__le__", "__ge__"),
    CmpOpKind.GT_E: ("__ge__", "__le__"),
}


class _ObjectsMixin:
    """Support for instances of classes defined in the module."""

    def _bind_method_args(
        self, owner: str, msig: MethodSig, node: ast.Call, cur_init: set[str]
    ) -> tuple[Expr, ...]:
        """Bind positional, keyword and default arguments of a method call."""
        names = [n for n, _ in msig.params]
        types = dict(msig.params)
        node = self._pack_rest(f"{owner}.{msig.name}", names, msig.kinds, node)
        positional = [n for n in names if msig.kinds.get(n) != "kwonly"]
        if len(node.args) > len(positional):
            raise self._err(
                node,
                f"{owner}.{msig.name}() expects {len(names)} argument(s), got {len(node.args)}",
            )
        given: dict[str, ast.expr] = dict(zip(positional, node.args, strict=False))
        for kw in node.keywords:
            if kw.arg is None or kw.arg not in types:
                raise self._err(kw, f"{owner}.{msig.name}() has no parameter '{kw.arg}'")
            if kw.arg in given:
                raise self._err(kw, f"{owner}.{msig.name}() got '{kw.arg}' twice")
            given[kw.arg] = kw.value
        out: list[Expr] = []
        for name in names:
            raw = given.get(name)
            if raw is None:
                default = msig.defaults.get(name)
                if default is None:
                    raise self._err(
                        node,
                        f"{owner}.{msig.name}() expects {len(names)} argument(s), got {len(given)}",
                    )
                out.append(default)
                continue
            value = self._lower_expr(raw, cur_init, expected_ty=types[name])
            out.append(self._coerce_assign(value, types[name], raw))
        return tuple(out)

    def _owner_type(self, place: ast.expr, cur_init: set[str]) -> PyrsType | None:
        """Type of the object whose item or attribute is being stored, None aside."""
        ty = self._declared_type(place)
        if ty is None and not isinstance(place, ast.Name):
            ty = self._lower_expr(place, cur_init).ty
        return ty.inner if isinstance(ty, OptionalType) else ty

    def _stored_by_method(
        self, target: ast.expr, value: ast.expr | None, cur_init: set[str]
    ) -> Expr | None:
        """`obj[i] = v`, `del obj[i]` or `obj.prop = v` where the class defines what that does."""
        if not isinstance(target, (ast.Subscript, ast.Attribute)):
            return None
        owner = self._owner_type(target.value, cur_init)
        args = [] if value is None else [value]
        if isinstance(target, ast.Attribute):
            name = SETTER_PREFIX + target.attr
        else:
            name = "__setitem__" if value is not None else "__delitem__"
            args.insert(0, target.slice)
        if owner is None or self._special_method(owner, name) is None:
            return None
        func = ast.Attribute(value=target.value, attr=name, ctx=ast.Load())
        call = ast.Call(func=func, args=args, keywords=[])
        ast.fix_missing_locations(ast.copy_location(call, target))
        return self._lower_method_call(call, cur_init)

    def _changed_by_method(self, node: ast.AugAssign, cur_init: set[str]) -> list[ast.stmt] | None:
        """`obj += v`, `obj[i] += v` or `obj.prop += v` spelled out for a class of the module."""
        target, load = node.target, copy.deepcopy(node.target)
        load.ctx = ast.Load()
        if isinstance(target, ast.Name):
            ty = self.var_types.get(target.id)
            if not isinstance(ty, ClassType):
                return None
            symbol = _AUGMENTED.get(type(node.op))
            own = self._special_method(ty, f"__{symbol}__") if symbol else None
            if own is not None:
                if not own.returns_self:
                    raise self._err(node, f"__{symbol}__ must return self in py-rs")
                func = ast.Attribute(value=load, attr=own.name, ctx=ast.Load())
                call = ast.Call(func=func, args=[node.value], keywords=[])
                out: ast.stmt = ast.Expr(value=call)
                return [ast.fix_missing_locations(ast.copy_location(out, node))]
        else:
            owner = self._owner_type(target.value, cur_init)
            name = "__setitem__"
            if isinstance(target, ast.Attribute):
                name = SETTER_PREFIX + target.attr
            if owner is None or self._special_method(owner, name) is None:
                return None
        value = ast.BinOp(left=load, op=node.op, right=node.value)
        out = ast.Assign(targets=[target], value=value)
        return [ast.fix_missing_locations(ast.copy_location(out, node))]

    def _with_block(self, node: ast.With, cur_init: set[str]) -> list[ast.stmt]:
        """`with obj as x:` for a class that defines `__enter__` and `__exit__`."""
        item = node.items[0]
        ty = self._lower_expr(item.context_expr, cur_init).ty
        enter, leave = (self._special_method(ty, n) for n in ("__enter__", "__exit__"))
        if enter is None or leave is None:
            raise self._err(item.context_expr, f"'with' is not supported for '{ty}'")
        self._withs += 1
        target = item.optional_vars
        manager: ast.expr = ast.Name(f"__pyrs_with_{self._withs}", ast.Load())
        begin: list[ast.stmt] = [
            ast.Assign(
                targets=[ast.Name(f"__pyrs_with_{self._withs}", ast.Store())],
                value=item.context_expr,
            )
        ]
        if enter.returns_self and target is not None:
            # Both names are one object, so use only one.
            if not isinstance(target, ast.Name) or any(
                isinstance(n, ast.Name) and n.id == target.id and not isinstance(n.ctx, ast.Load)
                for s in node.body
                for n in ast.walk(s)
            ):
                raise self._err(target, "The target of 'with' must keep its value in py-rs")
            begin = [ast.Assign(targets=[target], value=item.context_expr)]
            manager, target = ast.Name(target.id, ast.Load()), None
        elif isinstance(item.context_expr, ast.Name) and not any(
            isinstance(n, ast.Name)
            and n.id == item.context_expr.id
            and not isinstance(n.ctx, ast.Load)
            for s in node.body
            for n in ast.walk(s)
        ):
            begin, manager = [], item.context_expr

        def call(method: str) -> ast.Call:
            func = ast.Attribute(value=copy.deepcopy(manager), attr=method, ctx=ast.Load())
            return ast.Call(func=func, args=[], keywords=[])

        entered: ast.stmt = ast.Expr(value=call("__enter__"))
        if target is not None:
            entered = ast.Assign(targets=[target], value=call("__enter__"))
        out: list[ast.stmt] = [
            *begin,
            entered,
            ast.Try(body=node.body, handlers=[], orelse=[], finalbody=[ast.Expr(call("__exit__"))]),
        ]
        return [ast.fix_missing_locations(ast.copy_location(s, node)) for s in out]

    def _called_object(self, node: ast.Call, cur_init: set[str]) -> Expr | None:
        """`obj(x)` for an instance whose class defines `__call__`."""
        func = node.func
        if isinstance(func, ast.Name):
            ty = self.var_types.get(func.id)
        elif isinstance(func, (ast.Subscript, ast.Call)):
            ty = self._lower_expr(func, cur_init).ty
        else:
            return None
        if ty is None or self._special_method(ty, "__call__") is None:
            return None
        method = ast.Attribute(value=func, attr="__call__", ctx=ast.Load())
        call = ast.Call(func=method, args=node.args, keywords=node.keywords)
        ast.fix_missing_locations(ast.copy_location(call, node))
        return self._lower_method_call(call, cur_init)

    def _special_method(self, ty: PyrsType, name: str) -> MethodSig | None:
        if not isinstance(ty, ClassType):
            return None
        meta = self.module_classes.get(ty.name)
        return None if meta is None else meta.methods.get(name)

    def _call_special(
        self, receiver: Expr, name: str, args: tuple[tuple[Expr, ast.AST], ...], node: ast.AST
    ) -> Expr:
        """`receiver.__name__(*args)` for an operator applied to an instance."""
        msig = self._special_method(receiver.ty, name)
        if msig is None or len(msig.params) != len(args):
            raise self._err(node, f"'{receiver.ty}' does not define {name}")
        bound = tuple(
            self._coerce_assign(value, ty, raw)
            for (value, raw), (_n, ty) in zip(args, msig.params, strict=True)
        )
        if msig.self_mut:
            raise self._err(node, f"{name} changes 'self', which operators may not do in py-rs")
        return MethodCallExpr(receiver=receiver, method=name, args=bound, ty=msig.return_ty)

    def _class_binop(self, op: BinOpKind, left: Expr, right: Expr, node: ast.BinOp) -> Expr | None:
        """`a + b` where one side is an instance; None if neither is."""
        name = _BINARY.get(op)
        if isinstance(left.ty, ClassType) and name is not None:
            msig = self._special_method(left.ty, f"__{name}__")
            if msig is not None:
                return self._call_special(left, f"__{name}__", ((right, node.right),), node)
        if isinstance(right.ty, ClassType) and name is not None:
            if self._special_method(right.ty, f"__r{name}__") is not None:
                return self._call_special(right, f"__r{name}__", ((left, node.left),), node)
        if isinstance(left.ty, ClassType) or isinstance(right.ty, ClassType):
            raise self._err(
                node, f"Operator '{op.value}' is not defined for '{left.ty}' and '{right.ty}'"
            )
        return None

    def _matmul(self, node: ast.BinOp, cur_init: set[str]) -> Expr:
        left, right = self._lower_expr(node.left, cur_init), self._lower_expr(node.right, cur_init)
        if is_array(left.ty) and is_array(right.ty):
            product = ast.Call(ast.Attribute(node.left, "dot", ast.Load()), [node.right], [])
            return self._np_product(left, right, ast.copy_location(product, node))
        if self._special_method(left.ty, "__matmul__") is not None:
            return self._call_special(left, "__matmul__", ((right, node.right),), node)
        return self._call_special(right, "__rmatmul__", ((left, node.left),), node)

    def _class_compare(
        self, op: CmpOpKind, left: Expr, right: Expr, node: ast.Compare
    ) -> Expr | None:
        """An ordering or membership test that a class defines itself."""
        if op in (CmpOpKind.IN, CmpOpKind.NOT_IN) and isinstance(right.ty, ClassType):
            values = self._generator_method(right.ty, "__iter__")
            if values is not None and self._special_method(right.ty, "__contains__") is None:
                if not isinstance(node.left, (ast.Name, ast.Constant)):
                    raise self._err(node.left, "Store this value in a variable before testing it")
                raise UsesGenerator(node, values)
            found = self._call_special(right, "__contains__", ((left, node.left),), node)
            if op == CmpOpKind.IN:
                return found
            return UnaryOpExpr(op=UnaryOpKind.NOT, operand=found, ty=Type.BOOL)
        if op not in _ORDERING or not isinstance(left.ty, ClassType) or left.ty != right.ty:
            return None
        direct, swapped = _ORDERING[op]
        if self._special_method(left.ty, direct) is not None:
            return self._call_special(left, direct, ((right, node.comparators[0]),), node)
        if self._special_method(right.ty, swapped) is not None:
            return self._call_special(right, swapped, ((left, node.left),), node)
        return None

    def _compares_identity(self, ty: PyrsType) -> str | None:
        """Name of a class inside `ty` whose instances are equal only to themselves."""
        if isinstance(ty, ClassType):
            meta = self.module_classes.get(ty.name)
            return ty.name if meta is not None and meta.identity else None
        inner: tuple[PyrsType, ...] = ()
        if isinstance(ty, (ListType, SetType)):
            inner = (ty.elem,)
        elif isinstance(ty, DictType):
            inner = (ty.key, ty.value)
        elif isinstance(ty, OptionalType):
            inner = (ty.inner,)
        elif isinstance(ty, TupleType):
            inner = ty.elems
        elif isinstance(ty, UnionType):
            inner = ty.variants
        return next((n for t in inner if (n := self._compares_identity(t)) is not None), None)

    def _holds_array(self, ty: PyrsType, seen: frozenset[str] = frozenset()) -> bool:
        for t in walk(ty):
            if isinstance(t, ArrayType):
                return True
            if isinstance(t, ClassType) and t.name in self.module_classes and t.name not in seen:
                meta = self.module_classes[t.name]
                if "__eq__" not in meta.methods and any(
                    self._holds_array(f.ty, seen | {t.name}) for f in meta.fields
                ):
                    return True
        return False

    def _require_equality(self, ty: PyrsType, node: ast.AST) -> None:
        if contains_any(ty):
            raise self._err(
                node,
                f"Comparing '{ty}' may call Python __eq__ on arbitrary objects",
                hint="Use 'is' / 'is not' for identity checks on Any values",
            )
        if self._holds_array(ty):
            raise self._err(
                node,
                f"Comparing '{ty}' compares NumPy arrays, whose result is not one truth value",
                hint="Compare the arrays with np.array_equal()",
            )
        name = self._compares_identity(ty)
        if name is not None:
            raise self._err(
                node,
                f"'{name}' has no __eq__, so CPython compares its instances by identity",
                hint=f"Define __eq__ on '{name}' or compare a field that identifies it",
            )

    def _shown(self, value: Expr, node: ast.AST, *, is_repr: bool = False) -> Expr:
        """`value` prepared for str(): user-defined `__str__` and `__repr__` are called here."""
        for name in ("__repr__",) if is_repr else ("__str__", "__repr__"):
            if self._special_method(value.ty, name) is not None:
                return self._call_special(value, name, (), node)
        chosen = self._dispatch_text(value, node, is_repr=is_repr)
        if chosen is not None:
            return chosen
        self._require_printable(value.ty, node)
        return value
