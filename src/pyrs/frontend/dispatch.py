"""Attributes and methods of a value that can be an instance of several classes.

`shape.area()` with `shape: Circle | Square` calls a function made for the purpose:

    def _call_area(this: Circle | Square) -> float:
        if isinstance(this, Circle):
            return this.area()
        elif isinstance(this, Square):
            return this.area()
"""

from __future__ import annotations

import ast
from collections.abc import Callable
from dataclasses import replace
from typing import TYPE_CHECKING

from pyrs.frontend.narrowing import place_key
from pyrs.frontend.types import ClassMeta, FuncSig, MethodSig, _build_union_type
from pyrs.ir import CallExpr, ClassType, Expr, OptionalType, PyrsType, Type, UnionType

if TYPE_CHECKING:
    from pyrs.frontend.typecheck import _FunctionLowerer

_THIS = "this"
Arm = Callable[[PyrsType], ast.expr]


def _this() -> ast.Name:
    return ast.Name(_THIS, ast.Load())


def _attribute(name: str) -> ast.Attribute:
    return ast.Attribute(_this(), name, ast.Load())


class _DispatchMixin:
    """Choosing between the classes of a union at run time."""

    def _possible_type(self: _FunctionLowerer, value: Expr, node: ast.AST) -> PyrsType:
        """The type of `value`, less the classes that isinstance() ruled out at `node`."""
        key = place_key(node)
        known = None if key is None else self.narrowed.get(key)
        if isinstance(value.ty, UnionType) and isinstance(known, UnionType):
            if set(known.variants) <= set(value.ty.variants):
                return known
        return value.ty

    def _classes_of(self: _FunctionLowerer, ty: PyrsType) -> list[ClassMeta] | None:
        """The classes of a union that consists of nothing else."""
        if not isinstance(ty, UnionType) or not all(isinstance(v, ClassType) for v in ty.variants):
            return None
        found = [self.module_classes.get(str(v)) for v in ty.variants]
        return [m for m in found if m is not None] if all(found) else None

    def _chain(
        self: _FunctionLowerer,
        ty: PyrsType,
        possible: PyrsType,
        arm: Callable[[PyrsType], ast.stmt],
    ) -> list[ast.stmt]:
        """`if isinstance(this, A): ... elif isinstance(this, B): ...`"""
        assert isinstance(ty, UnionType) and isinstance(possible, UnionType)
        chain: list[ast.stmt] = []
        if possible != ty:
            unreachable = ast.Call(ast.Name("TypeError", ast.Load()), [ast.Constant("type")], [])
            chain = [ast.Raise(unreachable, None)]
        for variant in reversed(possible.variants):
            kind = ast.Name(str(variant), ast.Load())
            test = ast.Call(ast.Name("isinstance", ast.Load()), [_this(), kind], [])
            chain = [ast.If(test, [arm(variant)], chain)]
        return chain

    def _dispatcher(
        self: _FunctionLowerer,
        key: tuple[str, str, tuple[PyrsType, ...]],
        body: Callable[[], list[ast.stmt]],
        sig: FuncSig,
        node: ast.AST,
    ) -> str:
        """Name of the function with this body, made on first use."""
        name = self.instances.names.get(key)
        if name is None:
            name = self.instances.reserve(sig.name)
            made = ast.FunctionDef(
                name=name,
                args=ast.arguments([], [ast.arg(p) for p, _ in sig.params], None, [], [], None, []),
                body=body(),
                decorator_list=[],
                returns=None,
                type_params=[],
            )
            for n in ast.walk(made):
                if isinstance(n, (ast.expr, ast.stmt, ast.arg)):
                    ast.copy_location(n, node)
            self._instantiate(key, made, replace(sig, name=name), type_env=self.type_env)
        return name

    def _dispatched(
        self: _FunctionLowerer,
        kind: str,
        receiver: Expr,
        possible: PyrsType,
        arm: Arm,
        returns: PyrsType,
        node: ast.AST,
        like: MethodSig | None = None,
        args: tuple[Expr, ...] = (),
    ) -> CallExpr:
        """Call the function that does `arm` for whichever class `receiver` has."""

        def step(variant: PyrsType) -> ast.stmt:
            value = arm(variant)
            return ast.Expr(value) if returns == Type.VOID else ast.Return(value)

        sig = FuncSig(
            name=f"_{kind.replace(' ', '_')}",
            params=((_THIS, receiver.ty), *(like.params if like else ())),
            return_ty=returns,
            kinds=like.kinds if like else {},
        )
        name = self._dispatcher(
            ("dispatch", kind, (receiver.ty, possible, returns)),
            lambda: self._chain(receiver.ty, possible, step),
            sig,
            node,
        )
        return CallExpr(name, (receiver, *args), returns, is_builtin=False)

    def _common_type(
        self: _FunctionLowerer, types: list[PyrsType], what: str, node: ast.AST
    ) -> PyrsType:
        if all(t == types[0] for t in types):
            return types[0]
        if all(
            isinstance(t, (ClassType, UnionType, OptionalType)) or t == Type.VOID for t in types
        ):
            if any(t != Type.VOID for t in types):
                return _build_union_type(list(types))
        shown = ", ".join(dict.fromkeys(map(str, types)))
        raise self._err(node, f"{what} has different types in different classes: {shown}")

    def _dispatch_method(
        self: _FunctionLowerer, receiver: Expr, method: str, node: ast.Call, cur_init: set[str]
    ) -> Expr | None:
        assert isinstance(node.func, ast.Attribute)
        possible = self._possible_type(receiver, node.func.value)
        metas = self._classes_of(possible)
        if metas is None:
            return None
        sigs: list[MethodSig] = []
        for meta in metas:
            msig = meta.methods.get(method)
            if msig is None or msig.kind != "instance":
                raise self._err(
                    node,
                    f"'{meta.name}' has no method '.{method}()', and this value may be a "
                    f"'{meta.name}'",
                    hint="Check it with isinstance() first, or define the method in the base class",
                )
            if self._generator_method(meta.ty, method) is not None:
                raise self._err(
                    node,
                    f"Generator method '.{method}()' cannot be called on a value that may have "
                    "several classes",
                )
            sigs.append(msig)
        first = sigs[0]
        for msig in sigs[1:]:
            if [t for _, t in msig.params] != [t for _, t in first.params]:
                raise self._err(node, f"'.{method}()' takes different parameters in its classes")
        given = {k.arg for k in node.keywords}
        if any(len({s.params[i][0] for s in sigs}) > 1 for i in range(len(first.params))) and given:
            raise self._err(node, f"Pass the arguments of '.{method}()' by position here")
        if any(s.defaults != first.defaults for s in sigs) and len(node.args) < len(first.params):
            raise self._err(node, f"'.{method}()' has different default values in its classes")
        returns = self._common_type([s.return_ty for s in sigs], f"'.{method}()'", node)
        args = self._bind_method_args(str(receiver.ty), first, node, cur_init)

        def arm(variant: PyrsType) -> ast.expr:
            meta = self.module_classes[str(variant)]
            passed: list[ast.expr] = []
            named: list[ast.keyword] = []
            for (p, _), (own, _) in zip(first.params, meta.methods[method].params, strict=True):
                value = ast.Name(p, ast.Load())
                if first.kinds.get(p) == "vararg":
                    passed.append(ast.Starred(value, ast.Load()))
                elif first.kinds.get(p) == "kwonly":
                    named.append(ast.keyword(own, value))
                else:
                    passed.append(value)
            return ast.Call(_attribute(method), passed, named)

        return self._dispatched(
            f"call {method}", receiver, possible, arm, returns, node, first, args
        )

    def _dispatch_attribute(
        self: _FunctionLowerer, receiver: Expr, name: str, node: ast.Attribute
    ) -> Expr | None:
        possible = self._possible_type(receiver, node.value)
        metas = self._classes_of(possible)
        if metas is None:
            return None
        types: list[PyrsType] = []
        for meta in metas:
            fld, msig = meta.field_by_name(name), meta.methods.get(name)
            if fld is None and (msig is None or msig.kind != "property"):
                raise self._err(
                    node,
                    f"'{meta.name}' has no attribute '{name}', and this value may be a "
                    f"'{meta.name}'",
                    hint="Check it with isinstance() first",
                )
            types.append(fld.ty if fld is not None else msig.return_ty)  # type: ignore[union-attr]
        returns = self._common_type(types, f"'.{name}'", node)
        return self._dispatched(
            f"get {name}", receiver, possible, lambda _: _attribute(name), returns, node
        )

    def _dispatch_store(
        self: _FunctionLowerer,
        receiver: Expr,
        target: ast.Attribute,
        value: ast.expr,
        cur_init: set[str],
    ) -> Expr | None:
        """`shape.name = value`"""
        name = target.attr
        possible = self._possible_type(receiver, target.value)
        metas = self._classes_of(possible)
        if metas is None:
            return None
        types: list[PyrsType] = []
        for meta in metas:
            fld = meta.field_by_name(name)
            if fld is None or meta.frozen:
                raise self._err(target, f"Cannot assign to '{name}' of a '{meta.name}' here")
            types.append(fld.ty)
        if any(t != types[0] for t in types):
            raise self._err(target, f"'.{name}' has different types in different classes")
        given = self._lower_expr(value, cur_init, expected_ty=types[0])
        given = self._coerce_assign(given, types[0], value)

        def store(_: PyrsType) -> ast.stmt:
            place = ast.Attribute(_this(), name, ast.Store())
            return ast.Assign([place], ast.Name("value", ast.Load()))

        function = self._dispatcher(
            ("dispatch", f"set {name}", (receiver.ty, possible)),
            lambda: self._chain(receiver.ty, possible, store),
            FuncSig(f"_set_{name}", ((_THIS, receiver.ty), ("value", types[0])), Type.VOID),
            target,
        )
        return CallExpr(function, (receiver, given), Type.VOID, is_builtin=False)

    def _dispatch_text(
        self: _FunctionLowerer, value: Expr, node: ast.AST, *, is_repr: bool
    ) -> Expr | None:
        """`str(value)` for a union, which depends on the type."""
        ty = value.ty
        if isinstance(ty, OptionalType) and not is_repr:
            return self._optional_text(value, ty.inner, node)
        if not isinstance(ty, UnionType):
            return None
        if not all(isinstance(v, (ClassType, Type)) for v in ty.variants):
            return None
        name = "repr" if is_repr else "str"

        def arm(_: PyrsType) -> ast.expr:
            return ast.Call(ast.Name(name, ast.Load()), [_this()], [])

        return self._dispatched(name, value, ty, arm, Type.STR, node)

    def _optional_text(
        self: _FunctionLowerer, value: Expr, inner: PyrsType, node: ast.AST
    ) -> Expr | None:
        """`str(value)` where str() and repr() of a value that is not None may differ."""
        if inner in (Type.INT, Type.FLOAT, Type.BOOL):
            return None
        missing = ast.Compare(_this(), [ast.Is()], [ast.Constant(None)])
        text = ast.Call(ast.Name("str", ast.Load()), [_this()], [])
        body: list[ast.stmt] = [
            ast.If(missing, [ast.Return(ast.Constant("None"))], []),
            ast.Return(text),
        ]
        name = self._dispatcher(
            ("dispatch", "optional text", (value.ty,)),
            lambda: body,
            FuncSig("_str", ((_THIS, value.ty),), Type.STR),
            node,
        )
        return CallExpr(name, (value,), Type.STR, is_builtin=False)

    def _shown_name(self: _FunctionLowerer, cls: str) -> str:
        meta = self.module_classes.get(cls)
        return cls if meta is None else meta.shown or cls

    def _dispatch_class_name(self: _FunctionLowerer, value: Expr, node: ast.AST) -> Expr | None:
        """`type(shape).__name__`"""
        if self._classes_of(value.ty) is None:
            return None

        def arm(variant: PyrsType) -> ast.expr:
            return ast.Constant(self._shown_name(str(variant)))

        return self._dispatched("class name", value, value.ty, arm, Type.STR, node)

    def _converted_union(
        self: _FunctionLowerer, value: Expr, target: UnionType, node: ast.AST
    ) -> Expr | None:
        """A value of one union as one of another that has all of its possible types."""
        possible = self._possible_type(value, node)
        if not isinstance(possible, UnionType) or value.ty == target:
            return None
        if not all(isinstance(v, (ClassType, Type)) for v in possible.variants):
            return None
        if not set(possible.variants) <= set(target.variants):
            return None
        return self._dispatched("as union", value, possible, lambda _: _this(), target, node)

    def _shared_union(self: _FunctionLowerer, types: list[PyrsType]) -> PyrsType | None:
        """The union for the nearest base class of several classes."""
        names = [str(v) for t in types for v in (t.variants if isinstance(t, UnionType) else (t,))]
        metas = [self.module_classes.get(n) for n in names]
        if not metas or any(m is None for m in metas):
            return None
        shared = set.intersection(*(set(m.families) for m in metas if m is not None))
        unions = [
            [m.ty for m in self.module_classes.values() if base in m.families] for base in shared
        ]
        if not unions:
            return None
        return _build_union_type(list(min(unions, key=lambda u: (len(u), str(u)))))
