"""AST validation, static type checking, definite assignment, and IR lowering."""

from __future__ import annotations

import ast
import copy
import re
from collections.abc import Callable
from dataclasses import dataclass, replace
from functools import partial
from typing import Any

from pyrs.errors import PyrsCompileError
from pyrs.frontend.arrays import _ArraysMixin
from pyrs.frontend.builtins import _BuiltinsMixin
from pyrs.frontend.bytes import _BytesMixin
from pyrs.frontend.calls import Instances, Nested, _CallsMixin
from pyrs.frontend.classes import (
    ALLOWED_DUNDERS,
    _parse_dataclass_decorator,
    _parse_field_default,
    _self_mutating_methods,
)
from pyrs.frontend.constants import EXACT_NUMBERS, infer_type, is_immutable, literal, unsafe_use
from pyrs.frontend.decorators import cache_of
from pyrs.frontend.desugar import desugar_function
from pyrs.frontend.dispatch import _DispatchMixin
from pyrs.frontend.exprs import _ExprsMixin
from pyrs.frontend.function_values import FuncValue, _FunctionValuesMixin
from pyrs.frontend.generators import Generators, UsesGenerator
from pyrs.frontend.generic_classes import MAX_COPIES, Copy, GenericClass, MissingCopies
from pyrs.frontend.import_names import imported_names
from pyrs.frontend.library import (
    SPECIAL_NAMES,
    Generic,
    exported_names,
    is_template,
    library_modules,
    load_library,
)
from pyrs.frontend.methods import NotAList, _MethodsMixin
from pyrs.frontend.mirrors import classes_in, mark_mirrors
from pyrs.frontend.more_methods import _MoreMethodsMixin
from pyrs.frontend.moves import analyze_moves_and_borrows
from pyrs.frontend.named_tuples import _NamedTuplesMixin
from pyrs.frontend.narrowing import _NarrowingMixin, assigned_attributes
from pyrs.frontend.objects import _ObjectsMixin
from pyrs.frontend.parser import ParsedSource, source_of
from pyrs.frontend.plain_classes import constructor_name
from pyrs.frontend.prepare import ConstantValue, Prepared, prepare
from pyrs.frontend.scopes import captures, free_names, local_names
from pyrs.frontend.stmts import OuterRetype, Retype, _StmtsMixin
from pyrs.frontend.types import (
    BUILTIN_EXCEPTIONS,
    FORBIDDEN_IDENTS,
    LIST_LIKE,
    MATH_CONSTANTS,
    MATH_FUNCTIONS,
    ClassMeta,
    FuncSig,
    MathImports,
    MethodSig,
    _generic_name,
    _is_docstring_stmt,
    _is_ignored_top_level,
    _make_compile_error,
    _parse_type_annotation,
)
from pyrs.ir import (
    ArrayType,
    ClassIR,
    ClassType,
    ConstDeclIR,
    ConstExpr,
    CustomExceptionIR,
    Expr,
    FieldIR,
    FunctionIR,
    GlobalVarIR,
    ListType,
    MethodIR,
    ModuleIR,
    NoneExpr,
    OptionalType,
    ParamIR,
    PyrsType,
    ReturnStmt,
    TupleType,
    Type,
    UnionType,
    VarTupleType,
    called_functions,
    contains_float,
    has_unknown,
    is_orderable,
    walk,
)


class _FunctionLowerer(
    _NarrowingMixin,
    _DispatchMixin,
    _StmtsMixin,
    _ExprsMixin,
    _ArraysMixin,
    _BuiltinsMixin,
    _BytesMixin,
    _MethodsMixin,
    _MoreMethodsMixin,
    _NamedTuplesMixin,
    _ObjectsMixin,
    _CallsMixin,
    _FunctionValuesMixin,
):
    """Type-checks and lowers a single Python function into FunctionIR."""

    def __init__(
        self,
        func: ast.FunctionDef,
        sig: FuncSig,
        module_sigs: dict[str, FuncSig],
        parsed: ParsedSource,
        checked_overflow: bool,
        math_imports: MathImports,
        module_consts: dict[str, ConstDeclIR] | None = None,
        module_globals: dict[str, PyrsType] | None = None,
        module_exceptions: dict[str, CustomExceptionIR] | None = None,
        module_classes: dict[str, ClassMeta] | None = None,
        numpy_aliases: frozenset[str] = frozenset({"np", "numpy"}),
        allow_self_param: bool = False,
        hints: dict[str, PyrsType] | None = None,
        infer_empty: bool = True,
        exact_numbers: bool = False,
        instances: Instances | None = None,
        generics: dict[str, Generic] | None = None,
        library_names: dict[str, tuple[str, str]] | None = None,
        library_modules: dict[str, str] | None = None,
        type_env: dict[str, PyrsType] | None = None,
        nested: dict[str, Nested] | None = None,
        captured_names: frozenset[str] = frozenset(),
        lower_other: Callable[..., FunctionIR] | None = None,
        extract_signature: Callable[..., FuncSig] | None = None,
        attribute_writes: dict[str, frozenset[str]] | None = None,
        func_values: dict[str, FuncValue] | None = None,
        generators: Generators | None = None,
        generic_classes: dict[str, GenericClass] | None = None,
    ) -> None:
        self.func = func
        self.attribute_writes = attribute_writes or {}
        self.sig = sig
        self.module_sigs = module_sigs
        self.parsed = parsed
        self.checked_overflow = checked_overflow
        self.math_imports = math_imports
        self.module_consts: dict[str, ConstDeclIR] = module_consts or {}
        self.module_globals: dict[str, PyrsType] = module_globals or {}
        self.declared_globals: set[str] = set()
        self.module_exceptions: dict[str, CustomExceptionIR] = module_exceptions or {}
        self.module_classes: dict[str, ClassMeta] = module_classes or {}
        self.numpy_aliases = numpy_aliases
        self.array_parts: set[str] | None = None
        self.row_loops = 0  # numbers the loops over rows of 2-D arrays
        self.uses_numpy = any(isinstance(ty, ArrayType) for _, ty in sig.params) or isinstance(
            sig.return_ty, ArrayType
        )
        self.known_class_types: dict[str, ClassType] = {
            name: cm.ty for name, cm in self.module_classes.items()
        }
        self.known_class_types.update(generic_classes or {})  # type: ignore[arg-type]
        self.known_class_types.update(type_env or {})  # type: ignore[arg-type]
        self.instances = instances or Instances()
        self.generics = generics or {}
        self.library_names = library_names or {}
        self.library_modules = library_modules or {}
        self.nested: dict[str, Nested] = dict(nested or {})
        self.captured_names = captured_names
        self.func_values = func_values or {}
        self.generators = generators
        self.type_env = type_env
        self.captures = captures(func, captured_names)
        self.defined: set[str] = set()  # functions nested here whose `def` has been executed
        self.lower_other = partial(lower_other, nested=self.nested) if lower_other else None
        self.extract_signature = extract_signature
        self.allow_self_param = allow_self_param

        # Function-wide symbol table: name -> PyrsType
        self.var_types: dict[str, PyrsType] = {name: ty for name, ty in sig.params}
        self.param_names: set[str] = {name for name, _ in sig.params}
        self.mutated_vars: set[str] = set()
        # Types learned by earlier attempts at lowering this function (see `_lower_function`).
        self.hints: dict[str, PyrsType] = hints or {}
        self.literal_ints: set[str] = set()
        self.infer_empty = infer_empty
        self.exact_numbers = exact_numbers
        self.hoisted_vars: set[str] = set()
        self.narrowed: dict[str, PyrsType] = {}
        self._loop_depth = 0
        self._withs = 0
        self._except_depth = 0

    def _err(
        self,
        node: ast.AST,
        message: str,
        *,
        hint: str | None = None,
    ) -> PyrsCompileError:
        return _make_compile_error(self.parsed, node, message, hint=hint)

    def _parse_annotation(self, node: ast.expr | None, *, allow_none: bool = False) -> PyrsType:
        return _parse_type_annotation(
            node,
            parsed=self.parsed,
            fallback_node=self.func,
            allow_none=allow_none,
            known_classes=self.known_class_types,
        )

    def _validate_ident(self, name: str, node: ast.AST) -> None:
        if name == "self" and self.allow_self_param:
            return
        if name in FORBIDDEN_IDENTS:
            raise self._err(
                node,
                f"Identifier '{name}' is reserved in Rust and cannot be used",
                hint=f"Rename '{name}' to a different variable name",
            )

    def lower(self) -> FunctionIR:
        body_nodes = list(self.func.body)
        if body_nodes and _is_docstring_stmt(body_nodes[0]):
            body_nodes = body_nodes[1:]

        init_vars = set(self.param_names)
        declared_in_scope = set(self.param_names)

        # Pre-scan `global` declarations and module-level mutable globals read without shadowing.
        local_stores: set[str] = set()
        for n in ast.walk(self.func):
            if isinstance(n, ast.Global):
                for gname in n.names:
                    if gname not in self.module_globals:
                        raise self._err(
                            n,
                            f"Global variable '{gname}' cannot be modified by compiled code",
                            hint="Declare it at module level with an immutable type",
                        )
                    self.declared_globals.add(gname)
            elif isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store):
                local_stores.add(n.id)
        active_globals = {
            g: ty
            for g, ty in self.module_globals.items()
            if g not in self.param_names and (g in self.declared_globals or g not in local_stores)
        }
        for g, ty in active_globals.items():
            self.var_types[g] = ty
            init_vars.add(g)
            declared_in_scope.add(g)

        # Lower body and determine definite returns + variable mutations/hoisting.
        stmts, _post_init, definitely_returns = self._lower_block(
            body_nodes,
            init_vars=init_vars,
            declared_in_scope=declared_in_scope,
            in_nested_branch=False,
        )

        if isinstance(self.sig.return_ty, OptionalType) and not definitely_returns:
            stmts.append(ReturnStmt(NoneExpr(ty=self.sig.return_ty)))  # implicit `return None`
            definitely_returns = True
        if self.sig.return_ty != Type.VOID and not definitely_returns:
            raise self._err(
                self.func,
                f"Function '{self.sig.name}' may exit without returning '{self.sig.return_ty}'",
                hint="Ensure every control-flow path ends with a return statement",
            )

        # Rewrite declaration/mutability flags cleanly now that full mutation info is known.
        final_stmts = self._finalize_stmts(
            stmts, declared_so_far=set(self.param_names) | set(active_globals)
        )

        if any(has_unknown(t) for n, t in self.var_types.items() if n not in self.captured_names):
            raise _UnresolvedEmpty
        params = tuple(
            ParamIR(
                name=name,
                ty=ty,
                is_mut=(name in self.mutated_vars),
                default=self.sig.defaults.get(name),
                kind=self.sig.kinds.get(name, "normal"),
            )
            for name, ty in self.sig.params
        )
        globals_read: list[str] = []
        globals_written: list[str] = []
        if active_globals:
            from pyrs.ir import AssignStmt, AugAssignStmt, VarExpr, walk

            seen_r: set[str] = set()
            seen_w: set[str] = set()
            for ir_node in walk(final_stmts):
                if isinstance(ir_node, VarExpr) and ir_node.name in active_globals:
                    seen_r.add(ir_node.name)
                elif isinstance(ir_node, (AssignStmt, AugAssignStmt)) and (
                    ir_node.target in self.declared_globals
                ):
                    seen_w.add(ir_node.target)
                    if isinstance(ir_node, AugAssignStmt):
                        seen_r.add(ir_node.target)
            globals_read = sorted(seen_r)
            globals_written = sorted(seen_w)
        return FunctionIR(
            name=self.sig.name,
            params=params,
            return_ty=self.sig.return_ty,
            body=final_stmts,
            checked_overflow=self.checked_overflow,
            is_private=self.sig.name.startswith("_"),
            globals_read=tuple(globals_read),
            globals_written=tuple(globals_written),
        )


class _UnresolvedEmpty(Exception):
    """An unannotated `[]`, `{}` or `set()` was never given an element type."""


def _inline_classes(ty: PyrsType) -> set[str]:
    """Classes whose instances are stored directly inside a value of type `ty`."""
    if isinstance(ty, ClassType):
        return {ty.name}
    if isinstance(ty, OptionalType):
        return _inline_classes(ty.inner)
    if isinstance(ty, TupleType):
        return set().union(*(_inline_classes(e) for e in ty.elems))
    if isinstance(ty, UnionType):
        return set().union(*(_inline_classes(v) for v in ty.variants))
    return set()


def _box_recursive_fields(classes: dict[str, ClassMeta]) -> None:
    """Put fields that lead back to their own class behind a pointer, or it would be infinite."""
    holds = {
        name: set().union(*(_inline_classes(f.ty) for f in meta.fields))
        for name, meta in classes.items()
    }

    def reaches(start: set[str], goal: str) -> bool:
        seen: set[str] = set()
        todo = list(start)
        while todo:
            name = todo.pop()
            if name == goal:
                return True
            if name not in seen:
                seen.add(name)
                todo.extend(holds.get(name, ()))
        return False

    for name, meta in classes.items():
        fields = tuple(
            replace(f, is_boxed=reaches(_inline_classes(f.ty), name)) for f in meta.fields
        )
        classes[name] = replace(meta, fields=fields)


def _returns_nothing(func: ast.FunctionDef) -> bool:
    """Whether an unannotated function can only ever return None."""
    todo: list[ast.AST] = list(func.body)
    while todo:
        node = todo.pop()
        if isinstance(node, (ast.Yield, ast.YieldFrom)):
            return False
        if isinstance(node, ast.Return) and node.value is not None:
            if not (isinstance(node.value, ast.Constant) and node.value.value is None):
                return False
        if not isinstance(node, (ast.FunctionDef, ast.Lambda, ast.ClassDef)):
            todo.extend(ast.iter_child_nodes(node))
    return True


def _attribute_writes(
    functions: list[ast.FunctionDef],
    methods: dict[str, list[tuple[ast.FunctionDef, MethodSig]]],
) -> dict[str, frozenset[str]]:
    """Attributes that calling a function, method or class (by name) may assign."""
    found = assigned_attributes(
        [*functions, *(node for nodes in methods.values() for node, _ in nodes)]
    )
    return found | {c: found.get(constructor_name(c), frozenset()) for c in methods}


def _lower_function(func: ast.FunctionDef, sig: FuncSig, **options: Any) -> _LoweredFunction:
    """Desugar and lower one function, retrying as variable types become known."""
    parsed: ParsedSource = options["parsed"]
    captured: frozenset[str] = options.get("captured_names", frozenset())
    core = desugar_function(func, parsed)
    not_lists: frozenset[str] = frozenset()
    hints: dict[str, PyrsType] = {}
    infer_empty = True
    while True:
        lowerer = _FunctionLowerer(
            func=core, sig=sig, hints=hints, infer_empty=infer_empty, **options
        )
        try:
            return _LoweredFunction(lowerer.lower(), lowerer)
        except UsesGenerator as found:
            owner: Generators | None = options["generators"]
            assert owner is not None
            func = owner.resolve(func, found)
            for name, node in owner.definitions.items():
                options["generics"].setdefault(name, Generic(node, source_of(node, parsed), ""))
            core = desugar_function(func, parsed, not_lists=not_lists)
        except NotAList as found:
            not_lists |= {found.place}
            core = desugar_function(func, parsed, not_lists=not_lists)
        except Retype as found:
            if hints.get(found.name) == found.ty:
                raise _make_compile_error(
                    parsed, func, f"Cannot infer one type for variable '{found.name}'"
                ) from None
            hints[found.name] = found.ty
        except OuterRetype as found:
            if found.name in captured or hints.get(found.name) == found.ty:
                raise
            hints[found.name] = found.ty
        except _UnresolvedEmpty:
            # Lower once more without inference to report the literal that needs an annotation.
            if not infer_empty:
                raise _make_compile_error(
                    parsed, func, "Cannot infer the element type of an empty container"
                ) from None
            infer_empty = False


@dataclass(frozen=True)
class _LoweredFunction:
    ir: FunctionIR
    lowerer: _FunctionLowerer


def _extract_signature(
    func: ast.FunctionDef,
    parsed: ParsedSource,
    known_classes: dict[str, ClassType] | None = None,
    module_consts: dict[str, ConstDeclIR] | None = None,
    type_env: dict[str, PyrsType] | None = None,
) -> FuncSig:
    if type_env:
        known_classes = {**(known_classes or {}), **type_env}  # type: ignore[dict-item]

    def err(node: ast.AST, msg: str, hint: str | None = None) -> PyrsCompileError:
        return _make_compile_error(parsed, node, msg, hint=hint)

    if func.name in FORBIDDEN_IDENTS:
        raise err(func, f"Function name '{func.name}' is reserved in Rust")

    args = func.args
    if args.kwarg:
        raise err(
            func,
            f"Function '{func.name}' uses unsupported parameter features (**kwargs)",
            hint="Use explicit typed parameters",
        )
    star = [args.vararg] if args.vararg else []

    positional = [*args.posonlyargs, *args.args]
    raw_defaults: dict[str, ast.expr] = {
        a.arg: d
        for a, d in zip(
            positional[len(positional) - len(args.defaults) :], args.defaults, strict=True
        )
    }
    raw_defaults.update(
        {a.arg: d for a, d in zip(args.kwonlyargs, args.kw_defaults, strict=True) if d is not None}
    )
    kinds = {a.arg: "posonly" for a in args.posonlyargs}
    kinds.update({a.arg: "kwonly" for a in args.kwonlyargs})
    kinds.update({a.arg: "vararg" for a in star})

    params: list[tuple[str, PyrsType]] = []
    defaults: dict[str, Expr] = {}
    iterables: set[str] = set()
    for arg in [*positional, *star, *args.kwonlyargs]:
        if arg.arg in FORBIDDEN_IDENTS:
            raise err(arg, f"Parameter name '{arg.arg}' is reserved in Rust")
        if arg.annotation is None:
            raise err(
                arg,
                f"Parameter '{arg.arg}' in '{func.name}' is missing a type annotation",
                hint=f"Add a type annotation such as '{arg.arg}: int'",
            )
        ty = _parse_type_annotation(
            arg.annotation,
            parsed=parsed,
            fallback_node=arg,
            allow_none=False,
            known_classes=known_classes,
        )
        if arg in star:
            params.append((arg.arg, VarTupleType(ty)))
            continue
        params.append((arg.arg, ty))
        if _generic_name(arg.annotation) in LIST_LIKE:
            iterables.add(arg.arg)
        if arg.arg in raw_defaults:
            raw = raw_defaults[arg.arg]
            if isinstance(raw, ast.Name) and module_consts and raw.id in module_consts:
                known = module_consts[raw.id].value
                if isinstance(known, ConstExpr):
                    raw = ast.copy_location(ast.Constant(known.value), raw)
            default, factory = _parse_field_default(raw, ty, parsed)
            if default is None or factory is not None:
                raise err(raw, "Default values must be immutable literals")
            defaults[arg.arg] = default

    if func.returns is None and _returns_nothing(func):
        func.returns = ast.copy_location(ast.Constant(None), func)
    if func.returns is None:
        raise err(
            func,
            f"Function '{func.name}' is missing a return type annotation",
            hint="Add a return annotation such as '-> int' or '-> None'",
        )
    ret_ty = _parse_type_annotation(
        func.returns,
        parsed=parsed,
        fallback_node=func,
        allow_none=True,
        known_classes=known_classes,
    )
    return FuncSig(
        name=func.name,
        params=tuple(params),
        return_ty=ret_ty,
        defaults=defaults,
        kinds=kinds,
        iterables=frozenset(iterables),
    )


def _implicit_final(module: ast.Module) -> Callable[[ast.stmt], ast.stmt]:
    """Treat `LIMIT = 10` as `LIMIT: Final = 10` when nothing in the module can rebind it."""
    stores: dict[str, int] = {}
    for node in module.body:
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            continue
        for n in ast.walk(node):
            if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store):
                stores[n.id] = stores.get(n.id, 0) + 1
    rebound = {g for n in ast.walk(module) if isinstance(n, ast.Global) for g in n.names}

    def convert(node: ast.stmt) -> ast.stmt:
        if (
            isinstance(node, ast.Assign)
            and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name)
            and not node.targets[0].id.startswith("__")
            and stores.get(node.targets[0].id) == 1
            and node.targets[0].id not in rebound
            and isinstance(node.value, (ast.Constant, ast.UnaryOp))
        ):
            final = ast.Name(id="Final", ctx=ast.Load())
            out = ast.AnnAssign(
                target=node.targets[0], annotation=final, value=node.value, simple=1
            )
            return ast.fix_missing_locations(ast.copy_location(out, node))
        return node

    return convert


_IMPORTS = (ast.Import, ast.ImportFrom)


def _hoist_imports(body: list[ast.stmt]) -> list[ast.stmt]:
    """Treat an import inside a function like one at module level, unless the names clash."""

    def bound(node: ast.stmt) -> dict[str, str]:
        if isinstance(node, ast.ImportFrom):
            return {a.asname or a.name: f"{node.module}.{a.name}" for a in node.names}
        assert isinstance(node, ast.Import)
        return {a.asname or a.name: a.name for a in node.names}

    known: dict[str, str] = {}
    for node in body:
        if isinstance(node, _IMPORTS):
            known.update(bound(node))
        elif isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            known[node.name] = "defined here"
    hoisted: list[ast.stmt] = []
    out: list[ast.stmt] = []
    for node in body:
        local = (
            [s for s in node.body if isinstance(s, _IMPORTS)]
            if isinstance(node, ast.FunctionDef)
            else []
        )
        movable = [
            s
            for s in local
            if all(known.get(n, what) == what for n, what in bound(s).items())
            and (
                getattr(s, "module", None) in library_modules() | {"math", "typing"}
                or isinstance(s, ast.Import)
                and all(a.name in library_modules() | {"math"} for a in s.names)
            )
        ]
        if movable:
            assert isinstance(node, ast.FunctionDef)
            for s in movable:
                known.update(bound(s))
            hoisted += movable
            node = copy.copy(node)
            node.body = [s for s in node.body if s not in movable] or [ast.Pass()]
        out.append(node)
    return [*hoisted, *out]


def _lower_constants(
    constants: dict[str, ConstantValue], users: list[ast.stmt], parsed: ParsedSource
) -> dict[str, ConstDeclIR]:
    """Typed declarations of the constants that compiled code can use."""
    out: dict[str, ConstDeclIR] = {}
    read = {n.id for u in users for n in ast.walk(u) if isinstance(n, ast.Name)}
    for name, const in constants.items():
        try:
            if name in FORBIDDEN_IDENTS:
                raise _make_compile_error(parsed, const.node, f"Constant name '{name}' is reserved")
            out[name] = _lower_constant(name, const, parsed)
        except PyrsCompileError:
            # A constant that no function reads may have any value.
            if name in read:
                raise
            continue

        def hides(node: ast.AST, name: str = name) -> bool:
            return isinstance(node, ast.FunctionDef) and name in local_names(node)

        for user in users:
            bad = None if hides(user) else unsafe_use(user, name, out[name].ty, hides)
            if bad is not None:
                raise _make_compile_error(
                    parsed,
                    bad,
                    f"Module constant '{name}' is a mutable container, and this use could change "
                    "it or keep a reference to it",
                    hint=f"Work on a copy, for example list({name}), or pass it as a parameter",
                )
    return out


def _fits_with_floats(value: object, ty: PyrsType) -> bool:
    """Whether a constant would have its declared type if each `int` could become a `float`."""
    before = EXACT_NUMBERS.set(False)
    try:
        return literal(value, ty) is not None
    finally:
        EXACT_NUMBERS.reset(before)


def _lower_constant(name: str, const: ConstantValue, parsed: ParsedSource) -> ConstDeclIR:
    ann = const.annotation
    if isinstance(ann, ast.Subscript) and isinstance(ann.value, ast.Name):
        if ann.value.id in ("Final", "ClassVar"):
            ann = ann.slice
    if isinstance(ann, ast.Name) and ann.id == "Final":
        ann = None
    if ann is None:
        ty = infer_type(const.value)
        if ty is None:
            raise _make_compile_error(
                parsed,
                const.node,
                f"Cannot infer the type of constant '{name}'",
                hint="Annotate it, for example: TABLE: Final[dict[str, int]] = {}",
            )
    else:
        ty = _parse_type_annotation(ann, parsed=parsed, fallback_node=const.node, allow_none=False)
    value = literal(const.value, ty)
    if value is None:
        found = infer_type(const.value) or type(const.value).__name__
        message = f"Final constant '{name}' declared '{ty}' but got '{found}'"
        if found == ty == Type.INT:
            message = f"Constant '{name}' does not fit in a 64-bit integer"
        hint = None
        if EXACT_NUMBERS.get() and _fits_with_floats(const.value, ty):
            message = f"Constant '{name}' has an 'int' where '{ty}' has a 'float'"
            hint = "Write numbers such as '1.0', or declare the type that the values have"
        raise _make_compile_error(parsed, const.node, message, hint=hint)
    return ConstDeclIR(name=name, ty=ty, value=value)


def _reachable_instances(
    instances: Instances, functions: list[FunctionIR], classes: list[ClassIR]
) -> list[FunctionIR]:
    """Generated functions that are really called; earlier inference attempts may leave others."""
    todo: list[Any] = [*functions, *classes]
    used: dict[str, FunctionIR] = {}
    while todo:
        for name in called_functions(todo.pop()):
            if name in instances.functions and name not in used:
                used[name] = instances.functions[name]
                todo.append(used[name])
    return list(used.values())


def _keep_native_order(classes: dict[str, ClassMeta]) -> None:
    """Clear `order` where a field may hold values that CPython refuses to compare, such as None."""

    def native(ty: PyrsType) -> bool:
        if isinstance(ty, ClassType):
            return ty.name in classes and classes[ty.name].order
        if isinstance(ty, TupleType):
            return all(native(e) for e in ty.elems)
        if isinstance(ty, ListType):
            return native(ty.elem) and not contains_float(ty.elem)
        return is_orderable(ty)

    while wrong := [
        m for m in classes.values() if m.order and not all(native(f.ty) for f in m.fields)
    ]:
        for meta in wrong:
            classes[meta.name] = replace(meta, order=False)


_SORTED_FIELDS = {"int", "str", "bool", "bytes", "tuple"}
_KEY_FIELDS = _SORTED_FIELDS | {"frozenset", "None", "Optional"}


def _has_only_fields_of(node: ast.ClassDef, allowed: set[str]) -> bool:
    """Whether every field has one of these types, and `==` and `hash` are the generated ones."""
    for item in node.body:
        if isinstance(item, ast.FunctionDef) and item.name in ("__eq__", "__hash__"):
            return False
        if isinstance(item, ast.AnnAssign):
            text = ast.unparse(item.annotation)
            if not set(re.findall(r"\w+", text)) <= allowed or "|" in text.replace("| None", ""):
                return False
    return True


def _reachable_classes(functions: list[FunctionIR], classes: list[ClassIR]) -> set[str]:
    """Classes that appear in the signature of an exported function, directly or nested."""
    by_name = {c.name: c for c in classes}
    found: set[str] = set()
    todo: list[object] = [
        ty for f in functions if not f.is_private for ty in (f.return_ty, *(p.ty for p in f.params))
    ]
    while todo:
        for ty in walk(todo.pop()):
            if isinstance(ty, ClassType) and ty.name not in found and ty.name in by_name:
                found.add(ty.name)
                cls = by_name[ty.name]
                todo += [f.ty for f in cls.fields]
                todo += [t for m in cls.methods for t in (m.return_ty, *(p.ty for p in m.params))]
    return found


def _check_cached(
    node: ast.FunctionDef, fn: FunctionIR, fail: Callable[[ast.AST, str, str | None], Exception]
) -> None:
    for p in fn.params:
        if not p.ty.is_hashable and p.ty != Type.FLOAT:
            raise fail(node, f"Parameter '{p.name}' of a cached function is unhashable", None)
    if not is_immutable(fn.return_ty):
        raise fail(
            node,
            f"Cached function returns '{fn.return_ty}', which its callers would share",
            "Return a tuple",
        )


def lower_module(
    parsed: ParsedSource,
    *,
    module_name: str,
    checked_overflow: bool = True,
    exports: frozenset[str] | None = None,
    home: str | None = None,
    exact_numbers: bool = False,
) -> ModuleIR:
    """Validate, type-check, and lower all functions in a parsed Python module.

    `exports` names the functions callable from Python; by default, those without a leading `_`.
    With `exact_numbers`, an `int` never becomes a `float` where a `float` is declared.
    `home` is the Python module whose exceptions are raised, instead of compiled copies of them.
    """
    options: dict[str, Any] = {
        "module_name": module_name,
        "checked_overflow": checked_overflow,
        "exports": exports,
        "home": home,
        "exact_numbers": exact_numbers,
    }
    copies: list[Copy] = []
    every_family = False
    first: PyrsCompileError | None = None
    while True:
        before = EXACT_NUMBERS.set(exact_numbers)
        try:
            return _lower_module(parsed, every_family=every_family, copies=tuple(copies), **options)
        except MissingCopies as missing:
            copies += [c for c in missing.copies if c not in copies]
            if missing.endless or len(copies) > MAX_COPIES:
                raise PyrsCompileError(
                    f"'{missing.endless or copies[-1][0]}' is used with too many different "
                    "type arguments",
                    filename=parsed.filename,
                ) from None
        except _WithFamilies as failed:
            # A concrete class with subclasses means exactly that class if the program allows it.
            first, every_family = failed.error, True
        except PyrsCompileError as exc:
            if first is None or (exc.lineno or 0) > (first.lineno or 0):
                raise
            raise first from None
        finally:
            EXACT_NUMBERS.reset(before)


class _WithFamilies(Exception):
    """Compilation failed, but might not if annotations accepted subclasses."""

    def __init__(self, error: PyrsCompileError) -> None:
        self.error = error


def _lower_module(
    parsed: ParsedSource, *, every_family: bool, copies: tuple[Copy, ...] = (), **options: Any
) -> ModuleIR:
    def fail(node: ast.AST, message: str, hint: str | None) -> Exception:
        return _make_compile_error(parsed, node, message, hint=hint)

    body = _hoist_imports(parsed.module.body)
    prepared = prepare(body, fail, every_family=every_family, copies=copies)
    try:
        return _lower_prepared(parsed, prepared, **options)
    except PyrsCompileError as exc:
        if prepared.more_families:
            raise _WithFamilies(exc) from None
        raise


def _one_import_each(body: list[ast.stmt]) -> list[ast.stmt]:
    """`import a, b` as two statements."""
    out: list[ast.stmt] = []
    for node in body:
        if isinstance(node, ast.Import):
            out += [ast.copy_location(ast.Import([alias]), node) for alias in node.names]
        else:
            out.append(node)
    return out


def _check_foreign(
    func: ast.FunctionDef,
    foreign: dict[str, tuple[str, str | None]],
    fail: Callable[[ast.AST, str, str | None], Exception],
) -> None:
    """Refuse a function that uses something imported from a module compiled code cannot use."""
    if not foreign:
        return
    outside = free_names(func)
    args = func.args
    for a in (*args.posonlyargs, *args.args, *args.kwonlyargs, args.vararg, args.kwarg):
        if a is not None and a.annotation is not None:
            outside |= {n.id for n in ast.walk(a.annotation) if isinstance(n, ast.Name)}
    for n in ast.walk(func):
        if isinstance(n, ast.Name) and n.id in foreign and n.id in outside:
            raise fail(n, *foreign[n.id])


def _lower_prepared(
    parsed: ParsedSource,
    prepared: Prepared,
    *,
    module_name: str,
    checked_overflow: bool,
    exports: frozenset[str] | None,
    home: str | None,
    exact_numbers: bool,
) -> ModuleIR:
    func_nodes: list[ast.FunctionDef] = []
    generics: dict[str, Generic] = {}
    library_names: dict[str, tuple[str, str]] = {}
    library_aliases: dict[str, str] = {}
    dataclass_nodes: list[tuple[ast.ClassDef, bool, bool]] = []
    module_consts: dict[str, ConstDeclIR] = {}
    module_globals: dict[str, PyrsType] = {}
    module_exceptions: dict[str, CustomExceptionIR] = {}
    math_aliases: set[str] = {"math"}
    math_direct: dict[str, str] = {}
    numpy_aliases: set[str] = {"np", "numpy"}

    def fail(node: ast.AST, message: str, hint: str | None) -> Exception:
        return _make_compile_error(parsed, node, message, hint=hint)

    imported = imported_names(parsed.module)
    # Imported names that compiled code cannot use, which only matters where they are used.
    foreign: dict[str, tuple[str, str | None]] = {}
    for node in map(_implicit_final(parsed.module), _one_import_each(prepared.body)):
        if isinstance(node, ast.FunctionDef):
            if is_template(node):
                if cache_of(node, imported, fail) is not None:
                    raise fail(node, "Generic functions cannot be cached", None)
                generics[node.name] = Generic(node, source_of(node, parsed), "")
            else:
                func_nodes.append(node)
        elif isinstance(node, ast.Import) and all(a.name in library_modules() for a in node.names):
            for alias in node.names:
                library_aliases[alias.asname or alias.name] = alias.name
        elif isinstance(node, ast.ImportFrom) and node.module in library_modules():
            for alias in node.names:
                if alias.name == "*":
                    raise fail(node, f"'from {node.module} import *' is not supported", None)
                if alias.name not in exported_names(node.module):
                    foreign[alias.asname or alias.name] = (
                        f"Unsupported import '{alias.name}' from '{node.module}'",
                        "Supported: " + ", ".join(sorted(exported_names(node.module))),
                    )
                else:
                    library_names[alias.asname or alias.name] = (node.module, alias.name)
        elif isinstance(node, ast.Import) and all(
            a.name in ("math", "numpy", "pyrs", "typing", "dataclasses") for a in node.names
        ):
            for alias in node.names:
                if alias.name == "dataclasses":
                    library_aliases[alias.asname or alias.name] = "dataclasses"
                elif alias.name == "numpy":
                    numpy_aliases.add(alias.asname or "numpy")
                elif alias.name == "math":
                    math_aliases.add(alias.asname or "math")
        elif isinstance(node, ast.ClassDef):
            dc_opts = _parse_dataclass_decorator(node, parsed)
            if dc_opts is not None:
                if node.bases:
                    raise _make_compile_error(
                        parsed,
                        node,
                        f"Dataclass '{node.name}' inheritance is not supported in py-rs",
                        hint="Use composition (nested dataclass fields) instead of inheritance",
                    )
                if node.keywords:
                    raise _make_compile_error(
                        parsed, node, f"Metaclasses on '{node.name}' are not supported in py-rs"
                    )
                dataclass_nodes.append((node, dc_opts[0], dc_opts[1]))
            elif not node.decorator_list and len(node.bases) == 1:
                base_node = node.bases[0]
                if isinstance(base_node, ast.Name) and (
                    base_node.id in BUILTIN_EXCEPTIONS or base_node.id in module_exceptions
                ):
                    if not all(isinstance(s, ast.Pass) or _is_docstring_stmt(s) for s in node.body):
                        raise _make_compile_error(
                            parsed,
                            node,
                            f"Custom exception '{node.name}' body may only contain "
                            "'pass' or a docstring",
                        )
                    if node.name in module_exceptions or node.name in BUILTIN_EXCEPTIONS:
                        raise _make_compile_error(
                            parsed, node, f"Duplicate exception definition '{node.name}'"
                        )
                    exc_id = len(module_exceptions) + 1
                    where = getattr(node, "pyrs_module", None) or home
                    base = module_exceptions.get(base_node.id)
                    if base is not None and base.home is not None and where is None:
                        raise fail(node, f"'{base_node.id}' is defined in another file", None)
                    module_exceptions[node.name] = CustomExceptionIR(
                        name=getattr(node, "pyrs_name", node.name),
                        base=base_node.id,
                        exc_id=exc_id,
                        home=where,
                    )
                else:
                    raise _make_compile_error(
                        parsed,
                        node,
                        f"Unsupported class '{node.name}'",
                        hint=(
                            "Use @dataclass for structs or inherit from a built-in exception class"
                        ),
                    )
            else:
                raise _make_compile_error(
                    parsed,
                    node,
                    f"Unsupported class '{node.name}'",
                    hint="Use @dataclass for structs or inherit from a built-in exception class",
                )
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            # Module-level Final constant: `N: Final = 1024` or `N: Final[int] = 1024`,
            # or mutable module global (when `home` is set): `COUNT: int = 0`.
            ann = node.annotation
            is_final = (isinstance(ann, ast.Name) and ann.id == "Final") or (
                isinstance(ann, ast.Subscript)
                and isinstance(ann.value, ast.Name)
                and ann.value.id == "Final"
            )
            if not is_final:
                if home is not None:
                    gname = node.target.id
                    if gname in FORBIDDEN_IDENTS:
                        raise _make_compile_error(
                            parsed, node, f"Global variable name '{gname}' is reserved"
                        )
                    gty = _parse_type_annotation(
                        ann, parsed=parsed, fallback_node=ann, allow_none=False
                    )
                    plain = gty.inner if isinstance(gty, OptionalType) else gty
                    if plain in (Type.INT, Type.FLOAT, Type.BOOL, Type.STR):
                        module_globals[gname] = gty
                        continue
                raise _make_compile_error(
                    parsed,
                    node,
                    "Module-level variables must be annotated with Final and initialized",
                    hint="Example: LIMIT: Final = 1024",
                )
            if node.value is None:
                raise _make_compile_error(
                    parsed,
                    node,
                    "Module-level variables must be annotated with Final and initialized",
                    hint="Example: LIMIT: Final = 1024",
                )
            cname = node.target.id
            if cname in FORBIDDEN_IDENTS:
                raise _make_compile_error(parsed, node, f"Constant name '{cname}' is reserved")
            val_node = node.value
            neg = False
            if isinstance(val_node, ast.UnaryOp) and isinstance(val_node.op, ast.USub):
                neg = True
                val_node = val_node.operand
            if not isinstance(val_node, ast.Constant) or val_node.value is None:
                raise _make_compile_error(
                    parsed, node.value, "Final constant must be a literal (int, float, bool, str)"
                )
            raw_v = val_node.value
            if isinstance(raw_v, bool):
                if neg:
                    raise _make_compile_error(parsed, node.value, "Cannot negate bool constant")
                cty, cval = Type.BOOL, ConstExpr(raw_v, Type.BOOL)
            elif isinstance(raw_v, int):
                iv = -raw_v if neg else raw_v
                cty, cval = Type.INT, ConstExpr(iv, Type.INT)
            elif isinstance(raw_v, float):
                fv = -raw_v if neg else raw_v
                cty, cval = Type.FLOAT, ConstExpr(fv, Type.FLOAT)
            elif isinstance(raw_v, str):
                if neg:
                    raise _make_compile_error(parsed, node.value, "Cannot negate str constant")
                cty, cval = Type.STR, ConstExpr(raw_v, Type.STR)
            else:
                raise _make_compile_error(parsed, node.value, "Unsupported Final constant type")
            if isinstance(ann, ast.Subscript):
                explicit_ty = _parse_type_annotation(
                    ann.slice, parsed=parsed, fallback_node=ann, allow_none=False
                )
                if explicit_ty == Type.FLOAT and cty == Type.INT and not exact_numbers:
                    cty = Type.FLOAT
                    cval = ConstExpr(float(cval.value), Type.FLOAT)  # type: ignore[arg-type]
                elif explicit_ty != cty:
                    raise _make_compile_error(
                        parsed,
                        node,
                        f"Final constant '{cname}' declared '{explicit_ty}' but got '{cty}'",
                    )
            module_consts[cname] = ConstDeclIR(name=cname, ty=cty, value=cval)
        elif (
            home is not None
            and isinstance(node, ast.Assign)
            and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name)
            and isinstance(node.value, (ast.Constant, ast.UnaryOp))
        ):
            gname = node.targets[0].id
            if gname in FORBIDDEN_IDENTS:
                raise _make_compile_error(
                    parsed, node, f"Global variable name '{gname}' is reserved"
                )
            val_node = node.value
            neg = False
            if isinstance(val_node, ast.UnaryOp) and isinstance(val_node.op, ast.USub):
                neg = True
                val_node = val_node.operand
            if isinstance(val_node, ast.Constant) and val_node.value is not None:
                raw_v = val_node.value
                if isinstance(raw_v, bool) and not neg:
                    module_globals[gname] = Type.BOOL
                    continue
                if isinstance(raw_v, int):
                    module_globals[gname] = Type.INT
                    continue
                if isinstance(raw_v, float):
                    module_globals[gname] = Type.FLOAT
                    continue
                if isinstance(raw_v, str) and not neg:
                    module_globals[gname] = Type.STR
                    continue
            raise _make_compile_error(
                parsed,
                node,
                f"Unsupported module-level variable '{gname}'",
                hint="Annotate mutable globals with int, float, bool, str, or Optional",
            )
        elif isinstance(node, ast.ImportFrom) and node.module == "math":
            for alias in node.names:
                known = set(MATH_FUNCTIONS) | MATH_CONSTANTS | load_library("_math_more").keys()
                if alias.name not in known:
                    foreign[alias.asname or alias.name] = (
                        f"Unsupported math import '{alias.name}'",
                        f"Supported math symbols: {', '.join(sorted(known))}",
                    )
                else:
                    math_direct[alias.asname or alias.name] = alias.name
        elif _is_ignored_top_level(node):
            if isinstance(node, ast.ImportFrom) and node.module == "dataclasses":
                for alias in node.names:
                    if alias.name in SPECIAL_NAMES["dataclasses"]:
                        library_names[alias.asname or alias.name] = ("dataclasses", alias.name)
        elif isinstance(node, _IMPORTS) and node.names[0].name != "*":
            for alias in node.names:
                module = "." * getattr(node, "level", 0) + (getattr(node, "module", None) or "")
                name = alias.asname or alias.name.split(".")[0]
                foreign[name] = (
                    f"'{name}' comes from '{module or alias.name}', which compiled code cannot use",
                    None,
                )
        else:
            raise _make_compile_error(
                parsed,
                node,
                f"Unsupported top-level statement '{type(node).__name__}' in py-rs module",
                hint="Define typed functions at module top level",
            )

    for definition in [*func_nodes, *(g.node for g in generics.values())]:
        _check_foreign(definition, foreign, fail)
    for cls_node, *_ in dataclass_nodes:
        for item in cls_node.body:
            if isinstance(item, ast.FunctionDef):
                _check_foreign(item, foreign, fail)

    if not func_nodes and not dataclass_nodes:
        raise _make_compile_error(
            parsed,
            None,
            "No functions or dataclasses found to compile",
            hint="Add at least one typed 'def' function or '@dataclass' class",
        )

    # Pass 1: register @dataclass names so they can be referenced in annotations
    known_classes: dict[str, ClassType] = {}
    for cls_node, frozen, order in dataclass_nodes:
        if cls_node.name in known_classes or cls_node.name in FORBIDDEN_IDENTS:
            raise _make_compile_error(
                parsed, cls_node, f"Invalid or duplicate class name '{cls_node.name}'"
            )
        by_value = getattr(cls_node, "pyrs_flags", {"eq": True})["eq"]
        keys = _KEY_FIELDS | {n for n, t in known_classes.items() if t.hashable}
        sortable = _SORTED_FIELDS | {n for n, t in known_classes.items() if t.ordered}
        known_classes[cls_node.name] = ClassType(
            name=cls_node.name,
            frozen=frozen,
            hashable=frozen and by_value and _has_only_fields_of(cls_node, keys),
            ordered=order and _has_only_fields_of(cls_node, sortable),
        )

    for name, generic in prepared.generics.items():
        known_classes[name] = generic  # type: ignore[assignment]
    for generic in prepared.generics.values():
        for args, label in generic.copies.items():
            meant = prepared.aliases.get(label)
            if label not in known_classes and meant is None:
                continue  # an abstract class without subclasses

            def read(text: ast.expr, at: ast.ClassDef = generic.node) -> PyrsType:
                return _parse_type_annotation(
                    text, parsed=parsed, fallback_node=at, known_classes=known_classes
                )

            generic.types[label] = known_classes.get(label) or read(meant)  # type: ignore[arg-type]
            generic.args[label] = tuple(read(ast.parse(a, mode="eval").body) for a in args)

    defined: list[ast.stmt] = [*func_nodes, *(c for c, _, _ in dataclass_nodes)]
    defined += [g.node for g in generics.values()]
    module_consts.update(_lower_constants(prepared.constants, defined, parsed))

    # Pass 2: parse dataclass fields and method signatures
    module_classes: dict[str, ClassMeta] = {}
    cls_method_nodes: dict[str, list[tuple[ast.FunctionDef, MethodSig]]] = {}
    for cls_node, frozen, order in dataclass_nodes:
        fields_list: list[FieldIR] = []
        methods_map: dict[str, MethodSig] = {}
        method_defs: list[tuple[ast.FunctionDef, MethodSig]] = []
        mutating = _self_mutating_methods(cls_node)
        flags = getattr(cls_node, "pyrs_flags", None) or {"eq": True, "repr": True}
        for item in cls_node.body:
            if _is_docstring_stmt(item) or isinstance(item, ast.Pass):
                continue
            if isinstance(item, ast.AnnAssign) and isinstance(item.target, ast.Name):
                fname = item.target.id
                if fname == "__slots__":
                    raise _make_compile_error(parsed, item, "__slots__ is not supported in py-rs")
                if fname in FORBIDDEN_IDENTS:
                    raise _make_compile_error(parsed, item, f"Field name '{fname}' is reserved")
                fty = _parse_type_annotation(
                    item.annotation,
                    parsed=parsed,
                    fallback_node=item,
                    allow_none=False,
                    known_classes=known_classes,
                )
                default_ir: Expr | None = None
                default_fac: str | None = None
                if item.value is not None:
                    default_ir, default_fac = _parse_field_default(item.value, fty, parsed)
                fields_list.append(
                    FieldIR(
                        name=fname,
                        ty=fty,
                        default=default_ir,
                        default_factory=default_fac,
                    )
                )
            elif isinstance(item, ast.FunctionDef):
                if (
                    item.name.startswith("__")
                    and item.name.endswith("__")
                    and item.name not in ALLOWED_DUNDERS
                ):
                    raise _make_compile_error(
                        parsed,
                        item,
                        f"Dunder method '{item.name}' is not supported on @dataclass",
                        hint=f"Supported dunders: {', '.join(sorted(ALLOWED_DUNDERS))}",
                    )
                kind = "instance"
                for dec in item.decorator_list:
                    if isinstance(dec, ast.Name) and dec.id == "staticmethod":
                        kind = "staticmethod"
                    elif isinstance(dec, ast.Name) and dec.id == "property":
                        kind = "property"
                    else:
                        raise _make_compile_error(
                            parsed, dec, "Unsupported method decorator on @dataclass"
                        )
                extras = item.args
                if extras.posonlyargs or extras.kwarg:
                    raise _make_compile_error(
                        parsed, item, f"Method '{item.name}' may only use plain typed parameters"
                    )
                raw_args = item.args.args
                if kind in ("instance", "property"):
                    if not raw_args or raw_args[0].arg != "self":
                        raise _make_compile_error(
                            parsed, item, f"Method '{item.name}' must take 'self' as first param"
                        )
                    m_params_raw = raw_args[1:]
                else:
                    m_params_raw = raw_args
                star = [extras.vararg] if extras.vararg else []
                m_params_raw = [*m_params_raw, *star, *extras.kwonlyargs]
                m_kinds = {a.arg: "vararg" for a in star}
                m_kinds.update({a.arg: "kwonly" for a in extras.kwonlyargs})
                m_params: list[tuple[str, PyrsType]] = []
                m_defaults: dict[str, Expr] = {}
                first = len(raw_args) - len(extras.defaults)
                raw_defaults = dict(
                    zip((a.arg for a in raw_args[first:]), extras.defaults, strict=True)
                )
                named = zip(extras.kwonlyargs, extras.kw_defaults, strict=True)
                raw_defaults.update({a.arg: d for a, d in named if d is not None})
                for a in m_params_raw:
                    if a.arg in FORBIDDEN_IDENTS:
                        raise _make_compile_error(parsed, a, f"Parameter '{a.arg}' is reserved")
                    pty = _parse_type_annotation(
                        a.annotation,
                        parsed=parsed,
                        fallback_node=a,
                        allow_none=False,
                        known_classes=known_classes,
                    )
                    m_params.append((a.arg, VarTupleType(pty) if a in star else pty))
                    if a.arg in raw_defaults:
                        raw = raw_defaults[a.arg]
                        default_ir, default_fac = _parse_field_default(raw, pty, parsed)
                        if default_ir is None or default_fac is not None:
                            raise _make_compile_error(
                                parsed, raw, "Default values must be immutable literals"
                            )
                        m_defaults[a.arg] = default_ir
                if item.returns is None and _returns_nothing(item):
                    item.returns = ast.copy_location(ast.Constant(None), item)
                if item.returns is None:
                    raise _make_compile_error(
                        parsed, item, f"Method '{item.name}' is missing a return type annotation"
                    )
                ret_ty = _parse_type_annotation(
                    item.returns,
                    parsed=parsed,
                    fallback_node=item,
                    allow_none=True,
                    known_classes=known_classes,
                )
                s_mut = item.name in mutating if kind == "instance" else False
                msig = MethodSig(
                    name=item.name,
                    params=tuple(m_params),
                    return_ty=ret_ty,
                    kind=kind,
                    self_mut=s_mut,
                    defaults=m_defaults,
                    returns_self=getattr(item, "pyrs_returns_self", False),
                    kinds=m_kinds,
                )
                methods_map[item.name] = msig
                method_defs.append((item, msig))
            elif isinstance(item, ast.Assign):
                if any(isinstance(t, ast.Name) and t.id == "__slots__" for t in item.targets):
                    raise _make_compile_error(parsed, item, "__slots__ is not supported in py-rs")
                raise _make_compile_error(
                    parsed, item, "All @dataclass fields must have type annotations"
                )
            else:
                raise _make_compile_error(
                    parsed, item, f"Unsupported statement '{type(item).__name__}' in @dataclass"
                )
        module_classes[cls_node.name] = ClassMeta(
            name=cls_node.name,
            ty=known_classes[cls_node.name],
            fields=tuple(fields_list),
            methods=methods_map,
            frozen=frozen,
            order=order,
            init=getattr(cls_node, "pyrs_init", None),
            generators=getattr(cls_node, "pyrs_generators", {}),
            members=len({m[0] for m in getattr(cls_node, "pyrs_members", {}).values()}),
            identity=not flags["eq"] and "__eq__" not in methods_map,
            shows_fields=flags["repr"],
            like_tuple=getattr(cls_node, "pyrs_like_tuple", False),
            families=getattr(cls_node, "pyrs_families", ()),
            shown=getattr(cls_node, "pyrs_shown", ""),
        )
        cls_method_nodes[cls_node.name] = method_defs

    _keep_native_order(module_classes)
    _box_recursive_fields(module_classes)

    sigs: dict[str, FuncSig] = {}
    for func in func_nodes:
        if func.name in sigs:
            raise _make_compile_error(parsed, func, f"Duplicate function definition '{func.name}'")
        sigs[func.name] = _extract_signature(
            func,
            source_of(func, parsed),
            known_classes=known_classes,
            module_consts=module_consts,
        )

    math_imports = MathImports(
        module_aliases=frozenset(math_aliases),
        direct_symbols=math_direct or None,
    )

    instances = Instances()
    instances.sigs.update(sigs)  # keeps generated names apart from the user's

    def extract(
        node: ast.FunctionDef,
        *,
        parsed: ParsedSource = parsed,
        type_env: dict[str, PyrsType] | None = None,
    ) -> FuncSig:
        return _extract_signature(
            node,
            parsed,
            known_classes=known_classes,
            module_consts=module_consts,
            type_env=type_env,
        )

    def lower_other(
        node: ast.FunctionDef,
        sig: FuncSig,
        *,
        nested: dict[str, Nested],
        parsed: ParsedSource = parsed,
        library: dict[str, Generic] | None = None,
        **options: Any,
    ) -> FunctionIR:
        context = dict(shared)
        if library is not None:
            context.update(module_sigs={}, module_consts={}, generics=library, library_names={})
            context["exact_numbers"] = False
        elif options.get("captured_names") is None:
            nested = {}
        lowered = _lower_function(
            node, sig, **{**context, "parsed": parsed, "nested": nested, **options}
        )
        instances.uses_numpy |= lowered.lowerer.uses_numpy
        return lowered.ir

    shared: dict[str, Any] = dict(
        module_sigs=sigs,
        parsed=parsed,
        checked_overflow=checked_overflow,
        exact_numbers=exact_numbers,
        math_imports=math_imports,
        module_consts=module_consts,
        module_globals=module_globals,
        module_exceptions=module_exceptions,
        module_classes=module_classes,
        numpy_aliases=frozenset(numpy_aliases),
        instances=instances,
        generics=generics,
        library_names=library_names,
        library_modules=library_aliases,
        lower_other=lower_other,
        extract_signature=extract,
        attribute_writes=_attribute_writes(func_nodes, cls_method_nodes),
        generators=prepared.generators,
        generic_classes=prepared.generics,
    )

    # Pass 3: lower dataclass methods
    lowered_classes: list[ClassIR] = []
    for cls_node, frozen, order in dataclass_nodes:
        cmeta = module_classes[cls_node.name]
        lowered_methods: list[MethodIR] = []
        for m_node, msig in cls_method_nodes[cls_node.name]:
            if msig.kind in ("instance", "property"):
                full_sig = FuncSig(
                    name=msig.name,
                    params=(("self", cmeta.ty), *msig.params),
                    return_ty=msig.return_ty,
                    kinds=msig.kinds,
                )
            else:
                full_sig = FuncSig(msig.name, msig.params, msig.return_ty, kinds=msig.kinds)
            lowered = _lower_function(
                m_node,
                full_sig,
                allow_self_param=(msig.kind in ("instance", "property")),
                **{**shared, "parsed": source_of(cls_node, parsed)},
            )
            fn_ir = lowered.ir
            actual_self_mut = "self" in lowered.lowerer.mutated_vars
            if actual_self_mut and frozen:
                raise _make_compile_error(
                    parsed,
                    m_node,
                    f"Method '{msig.name}' cannot mutate 'self' on frozen dataclass '{cmeta.name}'",
                )
            m_params_ir = (
                fn_ir.params[1:] if msig.kind in ("instance", "property") else fn_ir.params
            )
            m_params_ir = tuple(replace(p, default=msig.defaults.get(p.name)) for p in m_params_ir)
            lowered_methods.append(
                MethodIR(
                    name=msig.name,
                    params=m_params_ir,
                    return_ty=msig.return_ty,
                    body=fn_ir.body,
                    kind=msig.kind,
                    self_mut=actual_self_mut,
                    iterator=getattr(m_node, "pyrs_iterator", ""),
                    checked_overflow=checked_overflow,
                )
            )
        lowered_classes.append(
            ClassIR(
                name=cmeta.name,
                fields=cmeta.fields,
                methods=tuple(lowered_methods),
                frozen=frozen,
                order=cmeta.order,
                python_order=order and not cmeta.order,
                init=cmeta.init,
                constants=tuple(getattr(cls_node, "pyrs_constants", {}).items()),
                members=tuple(getattr(cls_node, "pyrs_members", {}).items()),
                hashable=cmeta.ty.hashable,
                ordered=cmeta.ty.ordered,
                like_tuple=getattr(cls_node, "pyrs_like_tuple", False),
                identity=cmeta.identity,
                shows_fields=cmeta.shows_fields,
                own_iterator=getattr(cls_node, "pyrs_own_iterator", False),
                shown=cmeta.shown,
            )
        )

    lowered_func_list: list[FunctionIR] = []
    module_uses_numpy = False
    for func in func_nodes:
        lowered_fn = _lower_function(
            func, sigs[func.name], **{**shared, "parsed": source_of(func, parsed)}
        )
        fn_ir = lowered_fn.ir
        if exports is not None:
            fn_ir = replace(fn_ir, is_private=fn_ir.name not in exports)
        elif source_of(func, parsed) is not parsed:
            fn_ir = replace(fn_ir, is_private=True)
        cache = cache_of(func, imported, fail)
        if cache is not None and cache.limit != 0:
            _check_cached(func, fn_ir, fail)
            fn_ir = replace(fn_ir, cached=True, cache_limit=cache.limit)
        lowered_func_list.append(fn_ir)
        if lowered_fn.lowerer.uses_numpy:
            module_uses_numpy = True
    lowered_func_list += _reachable_instances(instances, lowered_func_list, lowered_classes)
    if module_globals:
        # Propagate global reads/writes along module call edges until fixed point.
        from pyrs.ir import called_functions

        by_name = {f.name: f for f in lowered_func_list}
        reads = {f.name: set(f.globals_read) for f in lowered_func_list}
        writes = {f.name: set(f.globals_written) for f in lowered_func_list}
        edges = {f.name: called_functions(f.body) & by_name.keys() for f in lowered_func_list}
        changed_g = True
        while changed_g:
            changed_g = False
            for name, callees in edges.items():
                for callee in callees:
                    if not reads[callee] <= reads[name]:
                        reads[name] |= reads[callee]
                        changed_g = True
                    if not writes[callee] <= writes[name]:
                        writes[name] |= writes[callee]
                        changed_g = True
        lowered_func_list = [
            replace(
                f,
                globals_read=tuple(sorted(reads[f.name])),
                globals_written=tuple(sorted(writes[f.name])),
            )
            for f in lowered_func_list
        ]
    module_uses_numpy |= instances.uses_numpy
    if exports is not None:
        # Only classes that Python code can get hold of need a Python type.
        visible = _reachable_classes(lowered_func_list, lowered_classes)
        lowered_classes = [replace(c, exported=c.name in visible) for c in lowered_classes]
    # Objects of these classes stay Python's own.
    generic_names = {n for g in prepared.generics.values() for n in g.copies.values()}
    homes: dict[str, tuple[str, str]] = {}
    for c, *_ in dataclass_nodes:
        where = getattr(c, "pyrs_module", None) or (home if exports is not None else None)
        if where is not None and c.name not in generic_names:
            homes[c.name] = (where, getattr(c, "pyrs_name", c.name))
    if exports is None:
        # A compiled class would give away copies of what its fields hold.
        known = {c.name: c for c in lowered_classes}
        for c in lowered_classes:
            if c.name not in homes:
                parts = [f.ty for f in c.fields]
                parts += [t for m in c.methods for t in (m.return_ty, *(p.ty for p in m.params))]
                for name in set().union(*(classes_in(t, known) for t in parts)):
                    homes.pop(name, None)
    lowered_classes = mark_mirrors(lowered_classes, lowered_func_list, homes)
    mirrors = {c.name for c in lowered_classes if c.home is not None}
    linked = {
        c.name: c
        for c, *_ in dataclass_nodes
        if source_of(c, parsed) is not parsed and c.name not in mirrors
    }
    if exports is None and linked:
        for name in sorted(_reachable_classes(lowered_func_list, lowered_classes) & linked.keys()):
            raise fail(
                linked[name],
                f"'{name}' comes from another file, whose objects a compiled copy cannot stand for",
                "Pass plain values between Python and compiled functions",
            )
        lowered_classes = [
            replace(c, exported=c.exported and c.name not in linked) for c in lowered_classes
        ]
    generic_copies = {n for g in prepared.generics.values() for n in g.copies.values()}
    if exports is None and generic_copies:
        for name in sorted(_reachable_classes(lowered_func_list, lowered_classes) & generic_copies):
            node = next(c for c, *_ in dataclass_nodes if c.name == name)
            shown = getattr(node, "pyrs_shown", name)
            raise fail(
                node,
                f"Objects of the generic class '{shown}' cannot be passed from or to Python",
                "Pass plain values, or use it only in functions whose names start with '_'",
            )
        lowered_classes = [
            replace(c, exported=c.exported and c.name not in generic_copies)
            for c in lowered_classes
        ]
    module_ir = ModuleIR(
        name=module_name,
        functions=tuple(lowered_func_list),
        constants=tuple(module_consts.values()),
        globals=tuple(GlobalVarIR(name=n, ty=t) for n, t in module_globals.items()),
        exceptions=tuple(module_exceptions.values()),
        classes=tuple(lowered_classes),
        uses_numpy=module_uses_numpy,
        source_filename=parsed.filename,
        home_module=home,
    )
    return analyze_moves_and_borrows(module_ir, parsed)
