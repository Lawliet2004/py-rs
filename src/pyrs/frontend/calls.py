"""Lowering of calls that need more than a fixed table: nested, generic and library functions."""

from __future__ import annotations

import ast
from dataclasses import dataclass, replace
from typing import Any

from pyrs.errors import PyrsCompileError
from pyrs.frontend.generic_classes import GenericClass, TypeVarType
from pyrs.frontend.library import (
    LIBRARY_CONSTANTS,
    Generic,
    load_library,
    unify,
)
from pyrs.frontend.narrowing import place_key
from pyrs.frontend.regex import validate_pattern
from pyrs.frontend.scopes import free_names, nested_functions
from pyrs.frontend.types import FuncSig, _make_compile_error, _parse_type_annotation
from pyrs.ir import (
    ArrayType,
    ByteArrayType,
    BytesType,
    CallableType,
    CallExpr,
    ClassType,
    ConstExpr,
    DequeType,
    DictType,
    Expr,
    FStringExpr,
    FStringPart,
    FunctionIR,
    ListType,
    OptionalType,
    PyrsType,
    SetType,
    TupleType,
    Type,
    UnionType,
    VarExpr,
    VarTupleType,
    has_unknown,
    is_mutable,
    walk,
)


@dataclass(frozen=True)
class Nested:
    """A function defined inside another one."""

    node: ast.FunctionDef
    sig: FuncSig | None  # as written, without captured variables; None for a lambda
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


# Modules whose functions accept strings, ranges, tuples and so on where a list is declared.
_TAKE_ANY_ITERABLE = frozenset(
    {"collections", "itertools", "functools", "random", "statistics", "_math_more", "_ordering"}
)
_INTERNAL = {"__pyrs_chain2": "_chain2", "__pyrs_check_lengths": "_check_lengths"}
COUNTER_HELPERS = frozenset(
    {"__pyrs_count", "__pyrs_count_items", "__pyrs_count_into", "__pyrs_most_common"}
)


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
        untyped = getattr(node, "pyrs_untyped", False)
        sig = None
        if not untyped:
            sig = self.extract_signature(node, parsed=self.parsed, type_env=self.type_env)
        siblings = nested_functions(self.func).keys()
        self.nested[node.name] = Nested(
            node=node,
            sig=sig,
            owner=self.sig.name,
            captured=self.captures[node.name],
            calls=frozenset(free_names(node) & siblings),
        )
        self.defined.add(node.name)

    def _captured_types(
        self, fn: Nested, name: str, node: ast.AST, cur_init: set[str]
    ) -> tuple[tuple[str, PyrsType], ...]:
        """Variables of this function that `fn` uses, which must have values by now."""
        todo, seen = sorted(fn.calls), {name}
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
        needed: list[str] = []
        for var in fn.captured:
            value = self.func_values.get(var)
            needed += [var] if value is None else [n for n, _ in value.captured]
        for var in dict.fromkeys(needed):
            if var not in cur_init or var not in self.var_types:
                raise self._err(
                    node, f"'{name}' uses '{var}', which may not have a value at this call"
                )
            captured.append((var, self.var_types[var]))
        return tuple(captured)

    def _lifted_nested(
        self, name: str, node: ast.AST, cur_init: set[str]
    ) -> tuple[str, tuple[tuple[str, PyrsType], ...]]:
        """The compiled version of a nested function for the current types of its variables."""
        fn = self.nested[name]
        assert fn.sig is not None
        captured = self._captured_types(fn, name, node, cur_init)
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
            self._instantiate(
                key,
                fn.node,
                sig,
                captured_names=frozenset(n for n, _ in captured),
                func_values=self.func_values,
                type_env=self.type_env,
            )
        return lifted, captured

    def _lower_nested_call(self, name: str, node: ast.Call, cur_init: set[str]) -> Expr:
        fn = self.nested[name]
        if fn.sig is None:
            return self._call_untyped(name, node, cur_init)
        lifted, captured = self._lifted_nested(name, node, cur_init)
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
        options.setdefault("parsed", self.parsed)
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
        env_vars["Callable"] = Type.VOID  # allows such parameters
        pattern = self.extract_signature(fn.node, parsed=fn.parsed, type_env=env_vars)
        where = f"{fn.module}.{fn.node.name}" if fn.module else fn.node.name
        if self.exact_numbers and fn.module and fn.node.name == "prod" and node.args:
            if self._lower_expr_or_none(node.args[0], cur_init) != ListType(Type.INT):
                raise self._err(node, "math.prod() of no floats is an 'int' in Python")
        if any(isinstance(a, ast.Starred) for a in node.args) or any(
            k.arg is None for k in node.keywords
        ):
            raise self._err(node, "Argument unpacking (*args) is not supported")
        positional = [p for p, _ in pattern.params if pattern.kinds.get(p) != "kwonly"]
        if fn.module in _TAKE_ANY_ITERABLE:
            types_of = dict(pattern.params)
            args = [
                self._listed(a, cur_init) if isinstance(types_of[p], ListType) else a
                for p, a in zip(positional, node.args, strict=False)
            ]
            args += node.args[len(args) :]
            node = ast.copy_location(ast.Call(node.func, args, node.keywords), node)
        given = dict(zip(positional, node.args, strict=False))
        given.update({k.arg: k.value for k in node.keywords if k.arg})
        env: dict[str, PyrsType] = {}
        for p, ty in pattern.params:
            if p in given and params and not isinstance(ty, CallableType):
                unify(ty, self._lower_expr(given[p], cur_init).ty, env)
        functions = self._bind_callables(fn, pattern, node, given, env, cur_init)
        missing = [p for p in params if p not in env or has_unknown(env[p])]
        if missing:
            raise self._err(
                node,
                f"Cannot tell the element type for {where}() here",
                hint="Annotate the variable passed to it, e.g. 'heap: list[int] = []'",
            )
        types = tuple(env[p] for p in params)
        # Numbered rather than named, so that a recursive call finds the copy it is in.
        used = tuple(
            (f.target, tuple(ty for _, ty in f.captured), f.result) for f in functions.values()
        )
        key = (f"{fn.module}:generic", fn.node.name, (*types, *used))
        extra = [
            (f"{p}__{i}", VarExpr(var, ty, lineno=node.lineno))
            for p, f in functions.items()
            for i, (var, ty) in enumerate(f.captured)
        ]
        name = self.instances.names.get(key)
        if name is None:
            name = self.instances.reserve(f"_{fn.module or 'generic'}_{fn.node.name.lstrip('_')}")
            sig = self.extract_signature(
                fn.node, parsed=fn.parsed, type_env={**env, "Callable": Type.VOID}
            )
            own = tuple(p for p in sig.params if p[0] not in functions)
            sig = replace(sig, params=(*((n, v.ty) for n, v in extra), *own))
            inside = {
                p: replace(
                    f, captured=tuple((f"{p}__{i}", ty) for i, (_, ty) in enumerate(f.captured))
                )
                for p, f in functions.items()
            }
            try:
                self._instantiate(
                    key,
                    fn.node,
                    replace(sig, name=name),
                    parsed=fn.parsed,
                    type_env=env,
                    func_values=inside,
                    library=load_library(fn.module) if fn.module else None,
                )
            except PyrsCompileError as exc:
                shown = ", ".join(str(t) for t in types)
                what = f"does not support '{shown}' here" if types else "cannot be compiled here"
                raise self._err(node, f"{where}() {what}: {exc.message}") from exc
        sig = self.instances.sigs[name]
        if functions:
            sig = replace(sig, params=sig.params[len(extra) :])
            args = [a for p, a in zip(positional, node.args, strict=False) if p not in functions]
            args += node.args[len(positional) :]
            keywords = [k for k in node.keywords if k.arg not in functions]
            node = ast.copy_location(ast.Call(node.func, args, keywords), node)
        call = self._lower_sibling_call(replace(sig, name=where), node, cur_init)
        return replace(call, func_name=name, args=(*(v for _, v in extra), *call.args))

    def _generic_construction(
        self, node: ast.Call, cur_init: set[str], expected_ty: PyrsType | None
    ) -> ast.Call | None:
        """`Stack(5)` or `Stack.of(5)` as the same call on the copy it means."""
        owner = node.func.value if isinstance(node.func, ast.Attribute) else node.func
        if not isinstance(owner, ast.Name) or owner.id in self.var_types:
            return None
        generic = self.known_class_types.get(owner.id)
        if not isinstance(generic, GenericClass):
            return None
        method = node.func.attr if isinstance(node.func, ast.Attribute) else None
        kinds = expected_ty.inner if isinstance(expected_ty, OptionalType) else expected_ty
        wanted = [] if kinds is None else self._copies_in(generic, kinds)
        label = str(wanted[0]) if len(wanted) == 1 else None
        if label is None:
            env_vars: dict[str, Any] = {p: TypeVarType(p) for p in generic.params}
            params = generic.signature(method)
            given = dict(zip((p for p, _ in params), node.args, strict=False))
            given.update({k.arg: k.value for k in node.keywords if k.arg})
            env: dict[str, PyrsType] = {}
            for p, annotation in params:
                if p in given and annotation is not None:
                    pattern = _parse_type_annotation(
                        annotation,
                        parsed=self.parsed,
                        fallback_node=node,
                        known_classes={**self.known_class_types, **env_vars},
                    )
                    unify(pattern, self._lower_expr(given[p], cur_init).ty, env)
            if all(p in env and not has_unknown(env[p]) for p in generic.params):
                label = str(generic.of(tuple(env[p] for p in generic.params)))
            else:
                label = getattr(node, "pyrs_own_copy", None)
        if label is None:
            shown = f"{owner.id}[{', '.join(generic.params)}]"
            raise self._err(
                node,
                f"Cannot tell the type arguments of '{owner.id}' here",
                hint=f"Write {shown}(...) with the actual types, or annotate the variable",
            )
        func: ast.expr = ast.copy_location(ast.Name(label, ast.Load()), owner)
        if method is not None:
            func = ast.copy_location(ast.Attribute(func, method, ast.Load()), node.func)
        return ast.copy_location(ast.Call(func, node.args, node.keywords), node)

    def _listed(self, node: ast.expr, cur_init: set[str]) -> ast.expr:
        """`node`, or `list(node)` for the strings, sets, ranges and other iterables."""
        ty = self._lower_expr_or_none(node, cur_init)
        if isinstance(ty, ListType) and not isinstance(ty, (DequeType, VarTupleType)):
            return node
        listed = ast.Call(ast.Name("list", ast.Load()), [node], [])
        return ast.fix_missing_locations(ast.copy_location(listed, node))

    # --- dispatch ---

    def _library_target(self, func: ast.expr) -> tuple[str, str] | None:
        """(module, name) when `func` refers to a compiled library function."""
        if isinstance(func, ast.Name):
            if func.id in self.var_types or func.id in self.module_sigs:
                return None
            return self.library_names.get(func.id)
        if isinstance(func, ast.Attribute):
            value = func.value
            if func.attr == "from_iterable":
                outer = self._library_target(value)
                return ("itertools", "chain.from_iterable") if outer else None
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

    def _lower_deque(
        self, node: ast.Call, cur_init: set[str], expected_ty: PyrsType | None
    ) -> Expr:
        if node.keywords or len(node.args) > 1:
            raise self._err(
                node,
                "deque() supports one iterable; maxlen= only works for a local variable or an "
                "attribute that is not passed on, returned or shown",
            )
        if node.args:
            items = self._lower_iterable(node.args[0], cur_init)
            assert isinstance(items.ty, ListType)
            if isinstance(expected_ty, DequeType):
                items = self._coerce_assign(items, ListType(expected_ty.elem), node)
                assert isinstance(items.ty, ListType)
            return CallExpr("deque", (items,), DequeType(items.ty.elem), is_builtin=True)
        ty = expected_ty if isinstance(expected_ty, DequeType) else DequeType(Type.UNKNOWN)
        return CallExpr("deque", (), ty, is_builtin=True)

    def _lower_counter_helper(self, name: str, node: ast.Call, cur_init: set[str]) -> Expr:
        """Counting reads a dict as counts and anything else as items to count."""
        if name in ("__pyrs_count", "__pyrs_count_into", "__pyrs_count_items"):
            given = node.args[-1]
            if isinstance(self._lower_expr_or_none(given, cur_init), DictType):
                if name == "__pyrs_count_items":
                    raise self._err(node, "Comparing Counters made from dicts is not supported")
                if name == "__pyrs_count":
                    func = ast.copy_location(ast.Name("dict", ast.Load()), node)
                    call = ast.copy_location(ast.Call(func, [given], []), node)
                    return self._lower_expr(call, cur_init)
                name = "__pyrs_add_counts"
            elif name == "__pyrs_count_items":
                name = "__pyrs_count"
        return self._lower_generic_call(load_library("collections")[name], node, cur_init)

    def _lower_expr_or_none(self, node: ast.expr, cur_init: set[str]) -> PyrsType | None:
        try:
            return self._lower_expr(node, cur_init).ty
        except PyrsCompileError:
            return None

    def _itertools_call(self, node: ast.Call, name: str) -> tuple[ast.Call, str]:
        """Choose the compiled variant whose tuples have the right length."""

        def call(args: list[ast.expr]) -> ast.Call:
            return ast.copy_location(ast.Call(node.func, args, []), node)

        args = node.args
        if name == "chain.from_iterable" and len(args) == 1:
            return call(args), "_flatten"
        if name == "chain" and len(args) == 1 and isinstance(args[0], ast.Starred):
            return call([args[0].value]), "_flatten"
        if name == "chain" and args:
            joined = args[0]
            for a in args[1:-1]:
                inner = ast.Call(ast.Name("__pyrs_chain2", ast.Load()), [joined, a], [])
                joined = ast.copy_location(inner, node)
            if len(args) > 1:
                return call([joined, args[-1]]), "_chain2"
        if name in ("combinations", "permutations", "combinations_with_replacement"):
            size = args[1].value if len(args) == 2 and isinstance(args[1], ast.Constant) else None
            variant = f"_{name}{size}"
            if variant in load_library("itertools"):
                return call(args[:1]), variant
            raise self._err(node, f"{name}() needs a literal length of 2 or 3")
        if name == "groupby":
            if not getattr(node, "pyrs_direct", False):
                raise self._err(
                    node,
                    "groupby() can only be used as 'for key, group in groupby(...)', reading each "
                    "group once",
                    hint="CPython empties a group as soon as the next one starts",
                )
            keyed = len(args) == 2 or any(k.arg == "key" for k in node.keywords)
            return node, "_groupby_key" if keyed else "groupby"
        if name == "product":
            if len(args) == 1 and [k.arg for k in node.keywords] == ["repeat"]:
                times = node.keywords[0].value
                if isinstance(times, ast.Constant) and times.value in (2, 3):
                    args = args * int(times.value)
            elif node.keywords:
                args = []
            if len(args) in (2, 3):
                return call(args), f"_product{len(args)}"
            raise self._err(node, "product() supports 2 or 3 iterables, or repeat=2 or 3")
        if name in load_library("itertools") and not name.startswith("_"):
            return node, name
        raise self._err(node, f"Unsupported function 'itertools.{name}()'")

    def _lower_special_call(
        self, node: ast.Call, cur_init: set[str], expected_ty: PyrsType | None
    ) -> Expr | None:
        """Lower calls the builtin tables do not cover; None when `node` is an ordinary call."""
        func = node.func
        if isinstance(func, ast.Name) and func.id not in self.var_types:
            if func.id in self.func_values:
                value = self.func_values[func.id]
                return self._call_function_value(value, func.id, node, cur_init)
            if func.id in self.nested:
                return self._lower_nested_call(func.id, node, cur_init)
            if func.id in self.generics:
                return self._lower_generic_call(self.generics[func.id], node, cur_init)
            if func.id == "__pyrs_python":
                args = tuple(self._lower_expr(a, cur_init) for a in node.args)
                return CallExpr("__python", args, self.sig.return_ty, is_builtin=True)
            if func.id == "__pyrs_deepcopy":
                return self._lower_copy("deepcopy", node, cur_init)
            if func.id in COUNTER_HELPERS:
                return self._lower_counter_helper(func.id, node, cur_init)
            if func.id in _INTERNAL or func.id == "__pyrs_zip_strict":
                name = _INTERNAL.get(func.id) or f"_zip_strict{len(node.args)}"
                return self._lower_generic_call(load_library("itertools")[name], node, cur_init)
            if func.id == "print" and func.id not in self.module_sigs:
                return self._lower_print(node, cur_init)
        target = self._library_target(func)
        if target is None:
            return None
        module, name = target
        if module == "itertools":
            node, name = self._itertools_call(node, name)
            return self._lower_generic_call(load_library(module)[name], node, cur_init)
        if (module, name) == ("collections", "deque"):
            return self._lower_deque(node, cur_init, expected_ty)
        if module == "copy" and name in ("copy", "deepcopy"):
            return self._lower_copy(name, node, cur_init)
        if (module, name) == ("json", "dumps"):
            return self._lower_json_dumps(node, cur_init)
        if module == "re":
            return self._lower_re_call(name, node, cur_init)
        if module == "dataclasses" and name in ("asdict", "astuple"):
            return self._lower_as_parts(name, node, cur_init, expected_ty)
        if (module, name) == ("dataclasses", "replace"):
            return self._lower_replace(node, cur_init)
        variant = self._library_variant(module, name, node)
        if variant is not None:
            return self._lower_generic_call(load_library(module)[variant], node, cur_init)
        fn = load_library(module).get(name)
        if fn is not None and not name.startswith("_"):
            return self._lower_generic_call(fn, node, cur_init)
        hint = "Assign it to a variable first" if module == "collections" else None
        raise self._err(node, f"Unsupported use of '{module}.{name}()'", hint=hint)

    @staticmethod
    def _library_variant(module: str, name: str, node: ast.Call) -> str | None:
        """Functions that exist once per number or kind of arguments."""
        if (module, name) == ("functools", "reduce") and len(node.args) == 2:
            return "_reduce"
        if (module, name) == ("random", "randrange") and 1 <= len(node.args) <= 3:
            return f"_randrange{len(node.args)}"
        if module == "heapq" and any(k.arg == "key" for k in node.keywords):
            return f"_{name}_key"
        if (module, name) == ("random", "choices") and len(node.args) == 2:
            return "_choices_weighted"
        if (module, name) == ("random", "choices"):
            if any(k.arg == "weights" for k in node.keywords):
                return "_choices_weighted"
        return None

    def _lower_copy(self, name: str, node: ast.Call, cur_init: set[str]) -> Expr:
        """`copy.copy(x)` and `copy.deepcopy(x)`."""
        if len(node.args) != 1 or node.keywords:
            raise self._err(node, f"{name}() takes exactly one argument here")
        value = self._lower_expr(node.args[0], cur_init)
        for n in walk(value.ty):
            meta = self.module_classes.get(n.name) if isinstance(n, ClassType) else None
            if meta is not None:
                special = {"__copy__", "__deepcopy__", "__reduce__", "__getstate__"} & {
                    *meta.methods
                }
                if special:
                    raise self._err(node, f"'{meta.name}' defines its own {special.pop()}")
        if not is_mutable(value.ty):
            return value
        return CallExpr(f"__{name}", (value,), value.ty, is_builtin=True)

    @staticmethod
    def _is_json_serializable(ty: PyrsType) -> bool:
        if ty in (Type.INT, Type.FLOAT, Type.BOOL, Type.STR, Type.VOID):
            return True
        if isinstance(ty, OptionalType):
            return _CallsMixin._is_json_serializable(ty.inner)
        if isinstance(ty, (BytesType, ByteArrayType, DequeType, SetType)):
            return False
        if isinstance(ty, ListType):
            return _CallsMixin._is_json_serializable(ty.elem)
        if isinstance(ty, TupleType):
            return 1 <= len(ty.elems) <= 8 and all(
                _CallsMixin._is_json_serializable(e) for e in ty.elems
            )
        if isinstance(ty, DictType):
            return ty.key == Type.STR and _CallsMixin._is_json_serializable(ty.value)
        return False

    def _lower_json_dumps(self, node: ast.Call, cur_init: set[str]) -> Expr:
        """`json.dumps(obj, *, ensure_ascii=True, sort_keys=False, separators=(', ', ': '))`."""
        if len(node.args) != 1:
            raise self._err(node, "json.dumps() takes one positional argument here")
        obj = self._lower_expr(node.args[0], cur_init)
        if not self._is_json_serializable(obj.ty):
            raise self._err(
                node.args[0],
                f"json.dumps() cannot serialize values of type '{obj.ty}'",
            )
        ensure_ascii: Expr = ConstExpr(True, Type.BOOL)
        sort_keys: Expr = ConstExpr(False, Type.BOOL)
        item_sep: Expr = ConstExpr(", ", Type.STR)
        key_sep: Expr = ConstExpr(": ", Type.STR)
        for kw in node.keywords:
            if kw.arg == "ensure_ascii":
                ensure_ascii = self._lower_expr(kw.value, cur_init, expected_ty=Type.BOOL)
                if ensure_ascii.ty != Type.BOOL:
                    raise self._err(kw.value, "ensure_ascii must be a bool")
            elif kw.arg == "sort_keys":
                sort_keys = self._lower_expr(kw.value, cur_init, expected_ty=Type.BOOL)
                if sort_keys.ty != Type.BOOL:
                    raise self._err(kw.value, "sort_keys must be a bool")
            elif kw.arg == "separators":
                sep_expr = self._lower_expr(kw.value, cur_init)
                if (
                    not isinstance(kw.value, ast.Tuple)
                    or len(kw.value.elts) != 2
                    or not isinstance(sep_expr.ty, TupleType)
                    or sep_expr.ty.elems != (Type.STR, Type.STR)
                ):
                    raise self._err(
                        kw.value, "separators must be a 2-tuple of strings like (',', ':')"
                    )
                item_sep = self._lower_expr(kw.value.elts[0], cur_init, expected_ty=Type.STR)
                key_sep = self._lower_expr(kw.value.elts[1], cur_init, expected_ty=Type.STR)
            else:
                raise self._err(kw, f"Unsupported json.dumps() keyword argument '{kw.arg}'")
        return CallExpr(
            "__json_dumps",
            (obj, ensure_ascii, sort_keys, item_sep, key_sep),
            Type.STR,
            is_builtin=True,
        )

    def _const_re_flags(self, node: ast.expr) -> int:
        """Evaluate a compile-time constant `re` flags expression (e.g. `re.I | re.M`)."""
        if (
            isinstance(node, ast.Constant)
            and isinstance(node.value, int)
            and not isinstance(node.value, bool)
        ):
            return node.value
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.BitOr):
            return self._const_re_flags(node.left) | self._const_re_flags(node.right)
        target = self._library_target(node)
        if target is not None and target[0] == "re" and target[1] in LIBRARY_CONSTANTS["re"]:
            return int(LIBRARY_CONSTANTS["re"][target[1]])
        raise self._err(node, "re flags must be a compile-time constant (e.g. re.IGNORECASE)")

    def _lower_re_call(self, name: str, node: ast.Call, cur_init: set[str]) -> Expr:
        """Lower `re.search/match/fullmatch/findall/sub/split` with a literal pattern."""
        if not node.args or not (
            isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, str)
        ):
            raise self._err(node, f"re.{name}() requires a literal string pattern in py-rs")
        pattern = node.args[0].value
        kw_map: dict[str, ast.expr] = {}
        for kw in node.keywords:
            if kw.arg is None:
                raise self._err(kw, f"Unsupported **kwargs in re.{name}()")
            kw_map[kw.arg] = kw.value

        flags = 0
        if name in ("search", "match", "fullmatch", "findall"):
            if len(node.args) < 2 or len(node.args) > 3:
                raise self._err(node, f"re.{name}() expects 2 or 3 positional arguments")
            text = self._lower_expr(node.args[1], cur_init, expected_ty=Type.STR)
            if text.ty != Type.STR:
                raise self._err(node.args[1], f"re.{name}() text must be str, got '{text.ty}'")
            if len(node.args) == 3:
                flags = self._const_re_flags(node.args[2])
            if "flags" in kw_map:
                flags = self._const_re_flags(kw_map.pop("flags"))
            if kw_map:
                raise self._err(node, f"Unsupported keyword arguments in re.{name}()")
            try:
                groups = validate_pattern(pattern, flags)
            except ValueError as exc:
                raise self._err(node.args[0], str(exc)) from exc
            pat_expr = ConstExpr(pattern, Type.STR)
            flags_expr = ConstExpr(flags, Type.INT)
            if name in ("search", "match", "fullmatch"):
                return CallExpr(
                    f"re:{name}",
                    (pat_expr, flags_expr, text),
                    OptionalType(Type.RE_MATCH),
                    is_builtin=True,
                )
            if groups <= 1:
                return CallExpr(
                    "re:findall_str",
                    (pat_expr, flags_expr, text),
                    ListType(Type.STR),
                    is_builtin=True,
                )
            if groups > 8:
                raise self._err(node.args[0], "re.findall() supports at most 8 capturing groups")
            return CallExpr(
                f"re:findall_tuple:{groups}",
                (pat_expr, flags_expr, text),
                ListType(TupleType((Type.STR,) * groups)),
                is_builtin=True,
            )

        if name == "sub":
            if len(node.args) < 3 or len(node.args) > 5:
                raise self._err(node, "re.sub() expects 3 to 5 positional arguments")
            repl = self._lower_expr(node.args[1], cur_init, expected_ty=Type.STR)
            text = self._lower_expr(node.args[2], cur_init, expected_ty=Type.STR)
            if repl.ty != Type.STR or text.ty != Type.STR:
                raise self._err(node, "re.sub() replacement and text must be str")
            count: Expr = ConstExpr(0, Type.INT)
            if len(node.args) >= 4:
                count = self._lower_expr(node.args[3], cur_init, expected_ty=Type.INT)
            if len(node.args) == 5:
                flags = self._const_re_flags(node.args[4])
            if "count" in kw_map:
                count = self._lower_expr(kw_map.pop("count"), cur_init, expected_ty=Type.INT)
            if "flags" in kw_map:
                flags = self._const_re_flags(kw_map.pop("flags"))
            if kw_map or count.ty != Type.INT:
                raise self._err(node, "Unsupported arguments in re.sub()")
            try:
                validate_pattern(pattern, flags)
            except ValueError as exc:
                raise self._err(node.args[0], str(exc)) from exc
            return CallExpr(
                "re:sub",
                (ConstExpr(pattern, Type.STR), ConstExpr(flags, Type.INT), repl, text, count),
                Type.STR,
                is_builtin=True,
            )

        if name == "split":
            if len(node.args) < 2 or len(node.args) > 4:
                raise self._err(node, "re.split() expects 2 to 4 positional arguments")
            text = self._lower_expr(node.args[1], cur_init, expected_ty=Type.STR)
            if text.ty != Type.STR:
                raise self._err(node.args[1], f"re.split() text must be str, got '{text.ty}'")
            maxsplit: Expr = ConstExpr(0, Type.INT)
            if len(node.args) >= 3:
                maxsplit = self._lower_expr(node.args[2], cur_init, expected_ty=Type.INT)
            if len(node.args) == 4:
                flags = self._const_re_flags(node.args[3])
            if "maxsplit" in kw_map:
                maxsplit = self._lower_expr(kw_map.pop("maxsplit"), cur_init, expected_ty=Type.INT)
            if "flags" in kw_map:
                flags = self._const_re_flags(kw_map.pop("flags"))
            if kw_map or maxsplit.ty != Type.INT:
                raise self._err(node, "Unsupported arguments in re.split()")
            try:
                groups = validate_pattern(pattern, flags)
            except ValueError as exc:
                raise self._err(node.args[0], str(exc)) from exc
            if groups > 0:
                raise self._err(
                    node.args[0], "re.split() with capturing groups is not supported in py-rs"
                )
            return CallExpr(
                "re:split",
                (ConstExpr(pattern, Type.STR), ConstExpr(flags, Type.INT), text, maxsplit),
                ListType(Type.STR),
                is_builtin=True,
            )

        raise self._err(node, f"Unsupported re.{name}()")

    def _lower_as_parts(
        self, name: str, node: ast.Call, cur_init: set[str], expected_ty: PyrsType | None
    ) -> Expr:
        """`asdict(point)` as `{"x": point.x, "y": point.y}`, `astuple(point)` as a tuple."""
        if len(node.args) != 1 or node.keywords:
            raise self._err(node, f"{name}() takes one object here")
        source = node.args[0]
        if place_key(source) is None:
            raise self._err(source, f"Store the object in a variable before {name}()")
        ty = self._lower_expr(source, cur_init).ty
        meta = self.module_classes.get(ty.name) if isinstance(ty, ClassType) else None
        if meta is None or not meta.shows_fields:
            raise self._err(node, f"{name}() needs a dataclass, got '{ty}'")
        parts: list[ast.expr] = []
        for f in meta.fields:
            value: ast.expr = ast.Attribute(source, f.name, ast.Load())
            if any(isinstance(t, (ClassType, UnionType, ArrayType)) for t in walk(f.ty)):
                raise self._err(node, f"{name}() does not support the field '{f.name}: {f.ty}'")
            if is_mutable(f.ty):
                value = ast.Call(ast.Name("__pyrs_deepcopy", ast.Load()), [value], [])
            parts.append(value)
        keys: list[ast.expr | None] = [ast.Constant(f.name) for f in meta.fields]
        made = ast.Tuple(parts, ast.Load()) if name == "astuple" else ast.Dict(keys, parts)
        ast.fix_missing_locations(ast.copy_location(made, node))
        return self._lower_expr(made, cur_init, expected_ty=expected_ty)

    def _lower_replace(self, node: ast.Call, cur_init: set[str]) -> Expr:
        """`replace(point, x=1)` as `Point(x=1, y=point.y)`."""
        if len(node.args) != 1 or any(k.arg is None for k in node.keywords):
            raise self._err(node, "replace() takes one object and the fields to change")
        source = node.args[0]
        if place_key(source) is None:
            raise self._err(source, "Store the object in a variable before replace()")
        ty = self._lower_expr(source, cur_init).ty
        meta = self.module_classes.get(ty.name) if isinstance(ty, ClassType) else None
        if meta is None or not meta.shows_fields and not meta.frozen:
            raise self._err(node, f"replace() needs a dataclass, got '{ty}'")
        given = {k.arg: k.value for k in node.keywords}
        for name in given:
            if meta.field_by_name(str(name)) is None:
                raise self._err(node, f"'{meta.name}' has no field '{name}'")
        fields = [
            ast.keyword(f.name, given.get(f.name) or ast.Attribute(source, f.name, ast.Load()))
            for f in meta.fields
        ]
        order = [k for k in fields if k.arg in given] + [k for k in fields if k.arg not in given]
        call = ast.Call(ast.Name(meta.name, ast.Load()), [], order)
        return self._lower_expr(ast.fix_missing_locations(ast.copy_location(call, node)), cur_init)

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
            add(self._shown(value, raw))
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
