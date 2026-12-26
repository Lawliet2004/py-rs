"""Lowering of calls that need more than a fixed table: nested, generic and library functions."""

from __future__ import annotations

import ast
from dataclasses import dataclass, replace
from typing import Any

from pyrs.errors import PyrsCompileError
from pyrs.frontend.library import (
    LIBRARY_CONSTANTS,
    Generic,
    TypeVarType,
    load_library,
    unify,
)
from pyrs.frontend.scopes import free_names, nested_functions
from pyrs.frontend.types import FuncSig, _make_compile_error
from pyrs.ir import (
    CallExpr,
    ConstExpr,
    Expr,
    FStringExpr,
    FStringPart,
    FunctionIR,
    PyrsType,
    Type,
    VarExpr,
    has_unknown,
)


@dataclass(frozen=True)
class Nested:
    """A function defined inside another one."""

    node: ast.FunctionDef
    sig: FuncSig  # as written, without captured variables
    owner: str
    captured: tuple[str, ...]
    calls: frozenset[str]  # sibling nested functions it refers to

    @property
    def lifted_name(self) -> str:
        return f"_{self.owner.lstrip('_')}__{self.node.name}"


class Instances:
    """Functions created while lowering others: generic instances and lifted nested functions."""

    def __init__(self) -> None:
        self.functions: dict[str, FunctionIR] = {}
        self.sigs: dict[str, FuncSig] = {}
        self.names: dict[tuple[str, str, tuple[PyrsType, ...]], str] = {}
        self.uses_numpy = False

    def reserve(self, base: str) -> str:
        name, n = base, 1
        while name in self.sigs:
            n += 1
            name = f"{base}_{n}"
        return name

    def discard(self, name: str) -> None:
        self.functions.pop(name, None)
        self.sigs.pop(name, None)
        self.names = {k: v for k, v in self.names.items() if v != name}


class _CallsMixin:
    """Calls to nested functions, generic functions and compiled library modules."""

    # --- nested functions ---

    def _define_nested(self, node: ast.FunctionDef, *, in_branch: bool) -> None:
        if in_branch:
            raise self._err(
                node,
                "Nested functions must be defined directly in the function body",
                hint="Move the definition out of the branch or loop",
            )
        if node.name in self.defined or node.name in self.var_types:
            raise self._err(node, f"'{node.name}' is defined more than once in this function")
        if node.decorator_list:
            raise self._err(node, "Decorated nested functions are not supported")
        sig = self.extract_signature(node)
        siblings = nested_functions(self.func).keys()
        self.nested[node.name] = Nested(
            node=node,
            sig=sig,
            owner=self.sig.name,
            captured=self.captures[node.name],
            calls=frozenset(free_names(node) & siblings),
        )
        self.defined.add(node.name)

    def _lower_nested_call(self, name: str, node: ast.Call, cur_init: set[str]) -> Expr:
        fn = self.nested[name]
        todo, seen = [name], set()
        while todo:
            cur = todo.pop()
            if cur in seen:
                continue
            seen.add(cur)
            known = self.nested.get(cur)
            if known is None or (cur in nested_functions(self.func) and cur not in self.defined):
                raise self._err(node, f"Function '{cur}' is used before it is defined")
            todo += known.calls
        captured: list[tuple[str, PyrsType]] = []
        for var in fn.captured:
            if var not in cur_init or var not in self.var_types:
                raise self._err(
                    node, f"'{name}' uses '{var}', which may not have a value at this call"
                )
            captured.append((var, self.var_types[var]))
        types = tuple(ty for _, ty in captured)
        key = (fn.owner, name, types)
        lifted = self.instances.names.get(key)
        if lifted is None:
            lifted = self.instances.reserve(fn.lifted_name)
            sig = FuncSig(
                name=lifted,
                params=(*captured, *fn.sig.params),
                return_ty=fn.sig.return_ty,
                defaults=fn.sig.defaults,
                kinds=fn.sig.kinds,
            )
            self._instantiate(key, fn.node, sig, captured_names=frozenset(fn.captured))
        call = self._lower_sibling_call(replace(fn.sig, name=name), node, cur_init)
        extra = tuple(VarExpr(var, ty, lineno=node.lineno) for var, ty in captured)
        return CallExpr(lifted, (*extra, *call.args), call.ty, is_builtin=False)

    def _instantiate(
        self,
        key: tuple[str, str, tuple[PyrsType, ...]],
        node: ast.FunctionDef,
        sig: FuncSig,
        **options: Any,
    ) -> None:
        self.instances.names[key] = sig.name
        self.instances.sigs[sig.name] = sig
        try:
            self.instances.functions[sig.name] = self.lower_other(node, sig, **options)
        except BaseException:
            self.instances.discard(sig.name)
            raise

    # --- generic functions ---

    def _lower_generic_call(self, fn: Generic, node: ast.Call, cur_init: set[str]) -> Expr:
        params = fn.type_params
        env_vars: dict[str, Any] = {p: TypeVarType(p) for p in params}
        pattern = self.extract_signature(fn.node, parsed=fn.parsed, type_env=env_vars)
        where = f"{fn.module}.{fn.node.name}" if fn.module else fn.node.name
        if any(isinstance(a, ast.Starred) for a in node.args) or any(
            k.arg is None for k in node.keywords
        ):
            raise self._err(node, "Argument unpacking (*args) is not supported")
        positional = [p for p, _ in pattern.params if pattern.kinds.get(p) != "kwonly"]
        given = dict(zip(positional, node.args, strict=False))
        given.update({k.arg: k.value for k in node.keywords if k.arg})
        env: dict[str, PyrsType] = {}
        for p, ty in pattern.params:
            if p in given and params:
                unify(ty, self._lower_expr(given[p], cur_init).ty, env)
        missing = [p for p in params if p not in env or has_unknown(env[p])]
        if missing:
            raise self._err(
                node,
                f"Cannot tell the element type for {where}() here",
                hint="Annotate the variable passed to it, e.g. 'heap: list[int] = []'",
            )
        types = tuple(env[p] for p in params)
        key = (f"{fn.module}:generic", fn.node.name, types)
        name = self.instances.names.get(key)
        if name is None:
            name = self.instances.reserve(f"_{fn.module or 'generic'}_{fn.node.name.lstrip('_')}")
            sig = self.extract_signature(fn.node, parsed=fn.parsed, type_env=env)
            try:
                self._instantiate(
                    key,
                    fn.node,
                    replace(sig, name=name),
                    parsed=fn.parsed,
                    type_env=env,
                    library=load_library(fn.module) if fn.module else None,
                )
            except PyrsCompileError as exc:
                shown = ", ".join(str(t) for t in types)
                raise self._err(
                    node, f"{where}() does not support '{shown}' here: {exc.message}"
                ) from exc
        sig = self.instances.sigs[name]
        call = self._lower_sibling_call(replace(sig, name=where), node, cur_init)
        return replace(call, func_name=name)

    # --- dispatch ---

    def _library_target(self, func: ast.expr) -> tuple[str, str] | None:
        """(module, name) when `func` refers to a compiled library function."""
        if isinstance(func, ast.Name):
            if func.id in self.var_types or func.id in self.module_sigs:
                return None
            return self.library_names.get(func.id)
        if isinstance(func, ast.Attribute):
            value = func.value
            if (
                isinstance(value, ast.Attribute)
                and isinstance(value.value, ast.Name)
                and f"{value.value.id}.{value.attr}" in self.library_modules
            ):
                return f"{value.value.id}.{value.attr}", func.attr
            if isinstance(value, ast.Name) and value.id not in self.var_types:
                module = self.library_modules.get(value.id)
                if module is not None:
                    return module, func.attr
        return None

    def _lower_special_call(
        self, node: ast.Call, cur_init: set[str], expected_ty: PyrsType | None
    ) -> Expr | None:
        """Lower calls the builtin tables do not cover; None when `node` is an ordinary call."""
        func = node.func
        if isinstance(func, ast.Name) and func.id not in self.var_types:
            if func.id in self.nested:
                return self._lower_nested_call(func.id, node, cur_init)
            if func.id in self.generics:
                return self._lower_generic_call(self.generics[func.id], node, cur_init)
            if func.id == "print" and func.id not in self.module_sigs:
                return self._lower_print(node, cur_init)
        target = self._library_target(func)
        if target is None:
            return None
        module, name = target
        fn = load_library(module).get(name)
        if fn is not None and not name.startswith("_"):
            return self._lower_generic_call(fn, node, cur_init)
        raise self._err(node, f"Unsupported function '{module}.{name}()'")

    def _library_constant(self, node: ast.expr) -> ConstExpr | None:
        target = self._library_target(node)
        if target is None:
            return None
        module, name = target
        value = LIBRARY_CONSTANTS.get(module, {}).get(name)
        if value is None:
            raise self._err(node, f"'{module}.{name}' cannot be used as a value here")
        ty = {int: Type.INT, float: Type.FLOAT, str: Type.STR}[type(value)]
        return ConstExpr(value, ty)

    # --- print ---

    def _lower_print(self, node: ast.Call, cur_init: set[str]) -> CallExpr:
        """`print(...)` formats natively and then writes through Python's `sys.stdout`."""
        options: dict[str, Expr] = {
            "sep": ConstExpr(" ", Type.STR),
            "end": ConstExpr("\n", Type.STR),
            "flush": ConstExpr(False, Type.BOOL),
        }
        for kw in node.keywords:
            if kw.arg not in options:
                raise self._err(kw, f"Unsupported print() argument '{kw.arg}'")
            if isinstance(kw.value, ast.Constant) and kw.value.value is None and kw.arg != "flush":
                continue
            value = self._lower_expr(kw.value, cur_init)
            if value.ty != options[kw.arg].ty:
                raise self._err(kw, f"print({kw.arg}=...) expects '{options[kw.arg].ty}'")
            if not isinstance(value, (ConstExpr, VarExpr)):
                raise self._err(kw, f"print({kw.arg}=...) must be a literal or a variable")
            options[kw.arg] = value

        parts: list[str | FStringPart] = []

        def add(value: Expr) -> None:
            if isinstance(value, ConstExpr) and value.ty == Type.STR:
                if value.value:
                    parts.append(str(value.value))
            else:
                parts.append(FStringPart(expr=value))

        for i, raw in enumerate(node.args):
            if isinstance(raw, ast.Starred):
                if len(node.args) != 1:
                    raise self._err(raw, "print(*values) cannot be mixed with other arguments")
                add(self._joined(raw.value, options["sep"], cur_init))
                continue
            if i:
                add(options["sep"])
            value = self._lower_expr(raw, cur_init)
            if value.ty == Type.VOID and isinstance(value, ConstExpr):
                parts.append("None")
                continue
            self._require_printable(value.ty, raw)
            add(value)
        add(options["end"])
        text = FStringExpr(parts=tuple(parts), ty=Type.STR)
        return CallExpr("__print", (text, options["flush"]), Type.VOID, is_builtin=True)

    def _joined(self, values: ast.expr, sep: Expr, cur_init: set[str]) -> Expr:
        """`sep.join(str(v) for v in values)`."""
        it = self._lower_iterable(values, cur_init)
        self._require_printable(it.ty.elem, values)
        return CallExpr("__join_str", (it, sep), Type.STR, is_builtin=True)


def signature_error(parsed: Any, node: ast.AST, message: str) -> PyrsCompileError:
    return _make_compile_error(parsed, node, message)
