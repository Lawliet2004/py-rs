"""Functions passed as arguments, and lambdas kept in variables.

Compiled code has no function values. A function with a `Callable` parameter is a template: each
call compiles a copy of it that calls the given function directly. The copy takes the variables
that a lambda or nested function uses as extra parameters, like every call to a nested function.
"""

from __future__ import annotations

import ast
import copy
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

from pyrs.frontend.types import FuncSig, _generic_name
from pyrs.ir import CallableType, CallExpr, Expr, PyrsType, Type, VarExpr, has_unknown

if TYPE_CHECKING:
    from pyrs.frontend.calls import Nested
    from pyrs.frontend.library import Generic

# Calls that understand a lambda themselves.
_TAKES_LAMBDA = frozenset(
    "sorted min max map filter sort defaultdict nlargest nsmallest groupby any all".split()
)


@dataclass(frozen=True)
class FuncValue:
    """What a `Callable` parameter stands for in one copy of a template."""

    target: str  # the function to call
    sig: FuncSig  # its signature without the captured variables
    captured: tuple[tuple[str, PyrsType], ...]
    result: PyrsType


def callable_aliases(body: list[ast.stmt]) -> frozenset[str]:
    """Module-level names for function types, such as `Step = Callable[[int], int]`."""
    return frozenset(
        t.id
        for n in body
        if isinstance(n, ast.Assign) and _generic_name(n.value) == "Callable"
        for t in n.targets
        if isinstance(t, ast.Name)
    )


def callable_params(node: ast.FunctionDef, aliases: frozenset[str] = frozenset()) -> set[str]:
    args = [*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs]
    return {
        a.arg
        for a in args
        if _generic_name(a.annotation) == "Callable"
        or (isinstance(a.annotation, ast.Name) and a.annotation.id in aliases)
    }


def _own_names(node: ast.AST) -> set[str]:
    """Variables that comprehensions and lambdas around a lambda introduce."""
    if isinstance(node, ast.Lambda):
        return {a.arg for a in ast.walk(node.args) if isinstance(a, ast.arg)}
    if isinstance(node, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
        targets = [n for g in node.generators for n in ast.walk(g.target)]
        return {n.id for n in targets if isinstance(n, ast.Name)}
    return set()


class LambdaHoister(ast.NodeTransformer):
    """Turn lambdas into functions nested in `func`, unless the call they are in expects one."""

    def __init__(self, func: ast.FunctionDef, prefix: str) -> None:
        self.func = func
        self.prefix = prefix
        self.found: list[ast.FunctionDef] = []
        self.hidden: list[set[str]] = []
        self.count = 0

    def run(self) -> None:
        stores: dict[str, int] = dict.fromkeys(_param_names(self.func), 1)
        for n in ast.walk(self.func):
            if isinstance(n, ast.Name) and isinstance(n.ctx, (ast.Store, ast.Del)):
                stores[n.id] = stores.get(n.id, 0) + 1
        body: list[ast.stmt] = []
        for stmt in self.func.body:
            if (
                isinstance(stmt, ast.Assign)
                and isinstance(stmt.value, ast.Lambda)
                and len(stmt.targets) == 1
                and isinstance(stmt.targets[0], ast.Name)
                and stores[stmt.targets[0].id] == 1
            ):
                stmt.value.body = self.visit(stmt.value.body)
                body.append(self._define(stmt.targets[0].id, stmt.value))
            else:
                body.append(self.visit(stmt))
        first = 0
        if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant):
            first = 1
        self.func.body = [*body[:first], *self.found, *body[first:]]

    def _define(self, name: str, node: ast.Lambda) -> ast.FunctionDef:
        made = ast.FunctionDef(
            name=name,
            args=node.args,
            body=[ast.copy_location(ast.Return(node.body), node.body)],
            decorator_list=[],
            returns=None,
            type_params=[],
        )
        made.pyrs_untyped = True  # type: ignore[attr-defined]
        made.pyrs_checked = True  # type: ignore[attr-defined]  # its names, along with `func`
        return ast.copy_location(made, node)

    def visit_FunctionDef(self, node: ast.FunctionDef) -> ast.stmt:
        return node  # done when that function itself is compiled

    def generic_visit(self, node: ast.AST) -> ast.AST:
        names = _own_names(node)
        self.hidden.append(names)
        try:
            return super().generic_visit(node)
        finally:
            self.hidden.pop()

    def visit_Call(self, node: ast.Call) -> ast.AST:
        callee = node.func.attr if isinstance(node.func, ast.Attribute) else None
        if isinstance(node.func, ast.Name):
            callee = node.func.id
        if callee not in _TAKES_LAMBDA:
            node.args = [self._hoist(a) for a in node.args]
            for kw in node.keywords:
                kw.value = self._hoist(kw.value)
        return self.generic_visit(node)

    def _hoist(self, node: ast.expr) -> ast.expr:
        if not isinstance(node, ast.Lambda):
            return node
        used = {n.id for n in ast.walk(node.body) if isinstance(n, ast.Name)} - _own_names(node)
        if any(used & names for names in self.hidden):
            return node
        node.body = self.visit(node.body)
        self.count += 1
        name = f"{self.prefix}lambda_{self.count}"
        self.found.append(self._define(name, node))
        return ast.copy_location(ast.Name(id=name, ctx=ast.Load()), node)


def _param_names(func: ast.FunctionDef) -> set[str]:
    return {a.arg for a in ast.walk(func.args) if isinstance(a, ast.arg)}


class _FunctionValuesMixin:
    """Lowering of `Callable` arguments and of calls through them."""

    def _bind_callables(
        self,
        fn: Generic,
        pattern: FuncSig,
        node: ast.Call,
        given: dict[str, ast.expr],
        env: dict[str, PyrsType],
        cur_init: set[str],
    ) -> dict[str, FuncValue]:
        """Find the function behind every `Callable` argument; learns type parameters in `env`."""
        from pyrs.frontend.library import substitute, unify

        found: dict[str, FuncValue] = {}
        for p, ty in pattern.params:
            if not isinstance(ty, CallableType):
                continue
            if p not in given:
                raise self._err(node, f"Missing function argument '{p}'")
            params = tuple(substitute(t, env) for t in ty.params)
            if any(t is None or has_unknown(t) for t in params):
                raise self._err(given[p], f"Cannot tell the argument types of '{p}' here")
            result = substitute(ty.result, env)
            value = self._function_value(given[p], params, result, cur_init)
            if result is None:
                unify(ty.result, value.result, env)
                value = replace(value, result=substitute(ty.result, env) or value.result)
            found[p] = value
        return found

    def _function_value(
        self,
        node: ast.expr,
        params: tuple[PyrsType, ...],
        result: PyrsType | None,
        cur_init: set[str],
    ) -> FuncValue:
        """The compiled function that `node` stands for when called with `params`."""
        value: FuncValue
        if isinstance(node, ast.Name) and node.id in self.func_values:
            value = self.func_values[node.id]
        elif isinstance(node, ast.Name) and node.id in self.nested:
            value = self._nested_value(node.id, node, params, cur_init)
        elif isinstance(node, ast.Name) and node.id in self.module_sigs:
            sig = self.module_sigs[node.id]
            value = FuncValue(sig.name, sig, (), sig.return_ty)
        elif isinstance(node, (ast.Name, ast.Attribute)) and not (
            isinstance(node, ast.Name) and node.id in self.var_types
        ):
            value = self._wrapped_value(node, params, cur_init)
        else:
            raise self._err(node, "Expected a function or lambda here")
        self._check_function(value.sig, params, node)
        if result is None:
            return value
        if value.result != result:
            probe = VarExpr("", value.result)
            try:
                self._coerce_assign(probe, result, node)
            except Exception:
                raise self._err(
                    node, f"The function given here returns '{value.result}', not '{result}'"
                ) from None
        return replace(value, result=result)

    def _check_function(self, sig: FuncSig, params: tuple[PyrsType, ...], node: ast.expr) -> None:
        positional = [ty for p, ty in sig.params if sig.kinds.get(p) != "kwonly"]
        required = [p for p, _ in sig.params if p not in sig.defaults]
        if not len(required) <= len(params) <= len(positional):
            raise self._err(
                node,
                f"The function given here takes {len(positional)} arguments, not {len(params)}",
            )
        for given, wanted in zip(params, positional, strict=False):
            try:
                self._coerce_assign(VarExpr("", given), wanted, node)
            except Exception:
                raise self._err(
                    node, f"The function given here takes '{wanted}', but gets '{given}'"
                ) from None

    def _wrapped_value(
        self, node: ast.Name | ast.Attribute, params: tuple[PyrsType, ...], cur_init: set[str]
    ) -> FuncValue:
        """A builtin, library function or method, called through a small function of its own."""
        from pyrs.frontend.calls import Nested

        names = [f"a{i}" for i in range(len(params))]
        args: list[ast.expr] = [ast.Name(n, ast.Load()) for n in names]
        body: ast.expr
        shown = ast.unparse(node)
        plain_type = shown.split(".")[0] in ("str", "int", "float", "list", "dict", "set")
        if isinstance(node, ast.Attribute) and plain_type and args:
            method = ast.Attribute(value=args[0], attr=node.attr, ctx=ast.Load())
            body = ast.Call(func=method, args=args[1:], keywords=[])
        else:
            body = ast.Call(func=copy.deepcopy(node), args=args, keywords=[])
        arguments = ast.arguments(
            posonlyargs=[],
            args=[ast.arg(arg=n) for n in names],
            kwonlyargs=[],
            kw_defaults=[],
            defaults=[],
        )
        made = ast.FunctionDef(
            name=shown.replace(".", "_"),
            args=arguments,
            body=[ast.Return(body)],
            decorator_list=[],
            returns=None,
            type_params=[],
        )
        ast.fix_missing_locations(ast.copy_location(made, node))
        used = {n.id for n in ast.walk(node) if isinstance(n, ast.Name)}
        owner = Nested(made, None, self.sig.name, tuple(sorted(used & cur_init)), frozenset())
        return self._untyped_value(owner, shown, node, params, cur_init)

    def _nested_value(
        self, name: str, node: ast.expr, params: tuple[PyrsType, ...], cur_init: set[str]
    ) -> FuncValue:
        fn = self.nested[name]
        if fn.sig is None:
            return self._untyped_value(fn, name, node, params, cur_init)
        lifted, captured = self._lifted_nested(name, node, cur_init)
        return FuncValue(lifted, fn.sig, captured, fn.sig.return_ty)

    def _untyped_value(
        self,
        fn: Nested,
        name: str,
        node: ast.expr,
        params: tuple[PyrsType, ...],
        cur_init: set[str],
    ) -> FuncValue:
        """Compile a lambda for the argument types it is used with."""
        args = fn.node.args
        names = [a.arg for a in [*args.posonlyargs, *args.args]]
        if args.vararg or args.kwarg or args.kwonlyargs or args.defaults:
            raise self._err(node, "Lambdas may only use plain parameters")
        if len(names) != len(params):
            raise self._err(
                node, f"The function given here takes {len(names)} arguments, not {len(params)}"
            )
        captured = self._captured_types(fn, name, node, cur_init)
        types = tuple(ty for _, ty in captured)
        key = (fn.owner, name, (*types, *params))
        lifted = self.instances.names.get(key)
        if lifted is None:
            lifted = self.instances.reserve(fn.lifted_name)
            own = tuple(zip(names, params, strict=True))
            result = Type.UNKNOWN
            if fn.node.returns is not None:
                result = self._parse_annotation(fn.node.returns, allow_none=True)
            sig = FuncSig(name=lifted, params=(*captured, *own), return_ty=result)
            self._instantiate(
                key,
                fn.node,
                sig,
                captured_names=frozenset(n for n, _ in captured),
                func_values=self.func_values,
                type_env=self.type_env,
            )
            result = self.instances.functions[lifted].return_ty
            self.instances.sigs[lifted] = replace(sig, return_ty=result)
        sig = self.instances.sigs[lifted]
        if sig.return_ty == Type.UNKNOWN:
            raise self._err(node, f"Cannot tell what '{name}' returns, because it calls itself")
        plain = replace(sig, name=name, params=sig.params[len(captured) :])
        return FuncValue(lifted, plain, captured, sig.return_ty)

    def _call_function_value(
        self, value: FuncValue, name: str, node: ast.Call, cur_init: set[str]
    ) -> Expr:
        call = self._lower_sibling_call(replace(value.sig, name=name), node, cur_init)
        extra = tuple(VarExpr(var, ty, lineno=node.lineno) for var, ty in value.captured)
        out = CallExpr(value.target, (*extra, *call.args), value.sig.return_ty, is_builtin=False)
        if value.result in (out.ty, Type.VOID):
            return out
        return self._coerce_assign(out, value.result, node)

    def _call_untyped(self, name: str, node: ast.Call, cur_init: set[str]) -> Expr:
        """`f(1, 2)` where `f = lambda a, b: ...`."""
        if node.keywords or any(isinstance(a, ast.Starred) for a in node.args):
            raise self._err(node, f"Call '{name}' with plain positional arguments")
        params = tuple(self._lower_expr(a, cur_init).ty for a in node.args)
        value = self._untyped_value(self.nested[name], name, node, params, cur_init)
        return self._call_function_value(value, name, node, cur_init)
