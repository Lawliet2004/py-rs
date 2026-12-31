"""Emit safe Rust 2024 + PyO3 0.30 code from py-rs Typed IR."""

from __future__ import annotations

import re
import sys
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import fields, is_dataclass, replace

from pyrs.codegen.arrays import _ArraysMixin
from pyrs.codegen.builtins import _BuiltinsMixin
from pyrs.codegen.bytes import BYTES_SUPPORT, _BytesMixin
from pyrs.codegen.classes import GENERATOR_CLASS, _ClassesMixin, _opaque_repr
from pyrs.codegen.exprs import _ExprsMixin, _is_char_list
from pyrs.codegen.helpers import (
    _STACK,
    _STEPS,
    ARRAY_HELPER_DEFS,
    ARRAY_VALUE_SUPPORT,
    EXACT_SUPPORT,
    EXC_PARENTS,
    EXC_TO_PYO3,
    EXC_TO_VARIANT,
    FROZEN_SET_SUPPORT,
    IN_PLACE_SUPPORT,
    KEPT_ORDER,
    PYTHON_ERROR,
    SET_IN_PLACE,
    SET_ORDER,
    SET_SUPPORT,
    VAR_TUPLE_SUPPORT,
    _const_ident,
    _deep_ident,
    _function_ident,
    _rust_ident,
    _rust_str,
    _strip_outer_parens,
    exact_container,
)
from pyrs.codegen.methods import _MethodsMixin
from pyrs.codegen.mirrors import (
    LIMIT_REACHED,
    MIRROR_SUPPORT,
    ORIGIN,
    PYVAL_CORE,
    PYVAL_IN_PLACE,
    PYVAL_PY,
    READING_SUPPORT,
    _MirrorsMixin,
)
from pyrs.codegen.ranges import ValueRanges
from pyrs.codegen.row_loops import RowLoop, _RowLoopsMixin
from pyrs.codegen.runtime_source import (
    array_module,
    byte_module,
    inline_runtime,
    json_module,
    regex_module,
)
from pyrs.codegen.stmts import _StmtsMixin
from pyrs.codegen.used_keys import UsedKeys, _UsedKeysMixin
from pyrs.frontend.effects import field_effects, iteration_changes
from pyrs.frontend.in_place import is_rows, returned_param
from pyrs.frontend.mirrors import mirrored
from pyrs.ir import (
    RUNS_PYTHON,
    ArrayType,
    BinOpExpr,
    BinOpKind,
    BoolOpExpr,
    ByteArrayType,
    BytesType,
    CallExpr,
    ClassIR,
    ClassType,
    CmpOpKind,
    CompareExpr,
    ConstDeclIR,
    ConstExpr,
    ConstRefExpr,
    ConstructExpr,
    ContinueStmt,
    DequeType,
    DictCompExpr,
    DictType,
    Expr,
    ExprStmt,
    FieldAccessExpr,
    ForDictItemsStmt,
    ForEachStmt,
    ForEnumerateStmt,
    ForRangeStmt,
    ForZipStmt,
    FrozenSetType,
    FunctionIR,
    GenReduceExpr,
    IfExpExpr,
    IfStmt,
    IndexAssignStmt,
    IndexExpr,
    ListCompExpr,
    ListType,
    MethodCallExpr,
    ModuleIR,
    OptionalType,
    ParamIR,
    ParamMode,
    PositionExpr,
    PyrsType,
    RaiseStmt,
    ReturnStmt,
    SetCompExpr,
    SetType,
    SliceExpr,
    SomeExpr,
    SortedCallExpr,
    StaticMethodCallExpr,
    Stmt,
    TryStmt,
    TupleLitExpr,
    TupleType,
    Type,
    UnaryOpExpr,
    UnionType,
    UnionUnwrapExpr,
    UnionWrapExpr,
    UnwrapOptExpr,
    VarExpr,
    VarTupleType,
    WhileStmt,
    called_functions,
    contains_any,
    contains_float,
    element_types,
    find_mutations,
    is_mutable,
    place_root,
    py_class_ident,
    walk,
)

_VARIANT_TO_PYEXC = {
    "ZeroDivision": "PyZeroDivisionError",
    "Value": "PyValueError",
    "Overflow": "PyOverflowError",
    "Limit": "PyOverflowError",
    "Index": "PyIndexError",
    "Key": "PyKeyError",
    "KeyRepr": "PyKeyError",
    "Type": "PyTypeError",
    "Runtime": "PyRuntimeError",
    "Recursion": "PyRecursionError",
    "Assertion": "PyAssertionError",
    "NotImplemented": "PyNotImplementedError",
    "Exception": "PyException",
    "Lookup": "PyLookupError",
    "Arithmetic": "PyArithmeticError",
    "Attribute": "PyAttributeError",
    "StopIteration": "PyStopIteration",
    "Memory": "PyMemoryError",
    "Interrupt": "PyKeyboardInterrupt",
    "Python": "PyRuntimeError",
}


def _has_var_tuple(ty: PyrsType) -> bool:
    return isinstance(ty, VarTupleType) or any(_has_var_tuple(t) for t in element_types(ty))


def _ends_function(stmt: IfStmt) -> bool:
    return (
        bool(stmt.body) and not stmt.orelse and isinstance(stmt.body[-1], (ReturnStmt, RaiseStmt))
    )


def _is_plain_guard(stmt: Stmt) -> bool:
    """`if n < 2: return n`, without calls or loops."""
    plain = (
        IfStmt,
        ReturnStmt,
        VarExpr,
        ConstExpr,
        ConstRefExpr,
        CompareExpr,
        BoolOpExpr,
        BinOpExpr,
        UnaryOpExpr,
    )
    return (
        isinstance(stmt, IfStmt)
        and _ends_function(stmt)
        and all(isinstance(node, plain) for node in walk(stmt))
    )


def _names_besides_uses(node: object, *, inside: bool = True) -> set[str]:
    """Every string in the tree except for the names of variables that are read and constants. The
    names of all variables that the tree sets are among them."""
    found: set[str] = set()

    def add(value: object) -> None:
        if isinstance(value, str):
            found.add(value)
        elif isinstance(value, tuple):
            for item in value:
                add(item)

    for n in walk(node) if inside else (node,):
        if not isinstance(n, (VarExpr, ConstExpr)):
            for f in fields(n):  # type: ignore[arg-type]
                add(getattr(n, f.name))
    return found


_COMPREHENSIONS = (ListCompExpr, SetCompExpr, DictCompExpr, GenReduceExpr)
_LOOPS = (
    WhileStmt,
    ForRangeStmt,
    ForEachStmt,
    ForEnumerateStmt,
    ForZipStmt,
    ForDictItemsStmt,
    *_COMPREHENSIONS,
)

# What these contain may not run in every step.
_MAY_SKIP = (*_LOOPS, IfStmt, TryStmt, IfExpExpr, BoolOpExpr, SortedCallExpr)


def _has_few_steps(loop: object) -> bool:
    """`for i in range(3)`, as in a loop over neighbours."""
    if not isinstance(loop, ForRangeStmt):
        return False
    start, stop = loop.start, loop.stop
    if not isinstance(start, ConstExpr) or not isinstance(stop, ConstExpr):
        return False
    return abs(int(stop.value) - int(start.value)) <= 64  # type: ignore[arg-type]


# A variable, a field or a literal: evaluating it does nothing.
_PLAIN_CODE = re.compile(r"[&*(]*[\w.]+\)*|\(\)")


def _outside_core(ty: PyrsType) -> str:
    """The Rust type of a parameter as written outside of `core_impl`."""
    if ty == Type.ANY:
        return "core_impl::PyVal"
    if isinstance(ty, ClassType):
        return f"core_impl::{_rust_ident(ty.name)}"
    if type(ty) is ListType:
        return f"Vec<{_outside_core(ty.elem)}>"
    return ty.rust_type().replace("SetTable<", "core_impl::SetTable<")


def _ends_with_container(loop: ForRangeStmt, row: str | None = None) -> bool:
    """Whether each step uses `xs[i]`, so that the loop cannot go on after the last element.

    With `row`, whether each step uses an element in this row of an array.
    """
    if loop.is_mut:
        return False

    def is_name(index: object, name: str) -> bool:
        if isinstance(index, BinOpExpr) and index.op in (BinOpKind.ADD, BinOpKind.SUB):
            return isinstance(index.right, ConstExpr) and is_name(index.left, name)
        return isinstance(index, VarExpr) and index.name == name

    def is_position(index: object) -> bool:
        parts = index.elements if isinstance(index, TupleLitExpr) else (index,)
        names = [loop.target, *([row] if row is not None else [])]
        return all(any(is_name(p, name) for p in parts) for name in names)

    def always_indexes(node: object) -> bool:
        if isinstance(node, tuple):
            return any(map(always_indexes, node))
        if not is_dataclass(node) or isinstance(node, _MAY_SKIP):
            return False
        if isinstance(node, CompareExpr) and len(node.ops) > 1:
            return always_indexes(node.left)  # `a < b < xs[i]` stops early
        if isinstance(node, IndexExpr) and isinstance(node.value.ty, DictType):
            return False
        if isinstance(node, IndexAssignStmt) and isinstance(node.container_ty, DictType):
            return False
        if isinstance(node, (IndexExpr, IndexAssignStmt)) and is_position(node.index):
            return True
        return any(always_indexes(getattr(node, f.name)) for f in fields(node))

    for stmt in loop.body:
        if always_indexes(stmt):
            return True
        if any(isinstance(n, ContinueStmt) for n in walk(stmt)):
            return False
    return False


def _is_borrowed_array(p: ParamIR) -> bool:
    """Whether Python threads could change the argument while compiled code reads it."""
    return isinstance(p.ty, ArrayType) and p.mode != ParamMode.OWNED


class _RustEmitter(
    _ArraysMixin,
    _BytesMixin,
    _ClassesMixin,
    _StmtsMixin,
    _ExprsMixin,
    _RowLoopsMixin,
    _UsedKeysMixin,
    _MethodsMixin,
    _MirrorsMixin,
    _BuiltinsMixin,
):
    """Emit safe Rust 2024 + PyO3 0.30 code from a ModuleIR."""

    def __init__(
        self,
        module: ModuleIR,
        *,
        use_runtime_crate: bool = False,
        source_locations: bool = False,
    ) -> None:
        self.module = module
        self._use_runtime_crate = use_runtime_crate
        self._source_locations = source_locations
        self._func_map: dict[str, FunctionIR] = {fn.name: fn for fn in module.functions}
        self._effects = field_effects(module.functions, self._call_modes)
        self._exc_map = {e.name: e for e in module.exceptions}
        self._class_map: dict[str, ClassIR] = {c.name: c for c in module.classes}
        self._global_map: dict[str, PyrsType] = {g.name: g.ty for g in module.globals}
        self._fn_globals: set[str] = set()
        self._fn_globals_written: set[str] = set()
        self._union_types: dict[str, UnionType] = {}
        self._expr_mutated: set[str] = set()
        # Texts that the current loop does not change, and the `PyText` that indexes each.
        self._texts: dict[str, str] = {}
        self._used_keys: dict[tuple[str, str], UsedKeys] = {}
        self._row_loop: RowLoop | None = None
        self._slow_loops: set[int] = set()  # loops that already have the other form
        # Variables that hold one character and are a `char` in Rust.
        self._chars: frozenset[str] = frozenset()
        self._bindings: dict[str, int] = {}  # how many places set each variable
        self._cur_param_modes: dict[str, ParamMode] = {}
        # An argument whose place is about to get a new value, and the variable it is part of.
        self._given: tuple[Expr, str] | None = None
        self._loop_break_flag: str | None = None
        self._loop_label: str | None = None
        self._break_label: str | None = None  # another one if the loop runs in parts
        self._loop_depth: int = 0
        self._try_label: str | None = None
        self._active_exc_var: str | None = None
        self._finally_stack: list[tuple[tuple[Stmt, ...], int]] = []
        self._in_function = False
        self._cur_function: FunctionIR | None = None
        self._ranges: ValueRanges | None = None
        self._has_stack = False  # whether the function got the `PyStack` of its caller
        self._break_label: str | None = None  # where the loop runs inside of another one
        self._helpers: list[str] = []
        self._helper_set: set[str] = set()
        self._tmp_counter = 0
        self._recursive_fns: set[str] = set()
        self._writes_back = False
        self._reads_exactly = False
        self._reads_strictly = False  # whether a function changes objects of Python's classes
        self._python_sets = False  # the same for a `set`
        self._python_frozen = False  # whether a `frozenset` goes to or comes from Python
        self._python_bytes = False  # whether `bytes` go to or come from Python
        self._var_tuples = False  # whether a `tuple[T, ...]` goes to or comes from Python
        self._inner_arrays = False  # whether arrays go there inside of other values
        self._clones: frozenset[str] = frozenset()
        self._cursors: frozenset[str] = frozenset()
        self._calls_python = any(
            isinstance(n, CallExpr)
            and n.func_name.startswith(
                (*RUNS_PYTHON, "np:call:", "np:solid:", "np:join:", "bytes:decode")
            )
            for n in walk((module.functions, module.classes))
        )
        # CPython 3.12 switched float sum() to compensated summation.
        self._compensated_sum = sys.version_info >= (3, 12)
        # CPython 3.14 stopped naming the value in the error of list.index().
        self._index_error_names_value = sys.version_info < (3, 14)

    def _use_helper(self, name: str) -> str:
        if name.startswith(("py_arr1_", "py_arr2_")):
            self._use_helper("py_arr_at")
        if name not in self._helper_set:
            self._helper_set.add(name)
            self._helpers.append(name)
        return name

    def _prop(self, expr_code: str) -> str:
        """Propagate a Result: `?` outside try, or `break 'try_N Err(e)` inside try."""
        if self._try_label is None:
            return f"{expr_code}?"
        return (
            f"match {expr_code} {{ Ok(__v) => __v, "
            f"Err(__e) => break '{self._try_label} Err(__e.into()) }}"
        )

    def _raise_err_expr(self, err_code: str, *, pad: str, indent: int, checked: bool) -> list[str]:
        if self._try_label is not None:
            return [f"{pad}break '{self._try_label} Err({err_code}.into());"]
        lines: list[str] = []
        if self._finally_stack:
            tmp = self._next_tmp("err")
            lines.append(f"{pad}let {tmp} = {err_code};")
            saved_f = self._finally_stack
            self._finally_stack = []
            try:
                for fb, _depth in reversed(saved_f):
                    for s in fb:
                        lines.extend(self._emit_stmt(s, indent=indent, checked=checked))
            finally:
                self._finally_stack = saved_f
            lines.append(f"{pad}return Err({tmp}.into());")
            return lines
        return [f"{pad}return Err({err_code}.into());"]

    def _exc_ancestors(self, exc_name: str) -> set[str]:
        out = {exc_name, "Exception"}
        cur: str | None = exc_name
        while cur is not None:
            out.add(cur)
            cur = self._exc_map[cur].base if cur in self._exc_map else EXC_PARENTS.get(cur)
        return out

    def _matching_patterns(self, exc_names: tuple[str, ...]) -> str:
        if not exc_names or "Exception" in exc_names:
            return "_"
        pats: list[str] = []
        target_set = set(exc_names)
        for bname, variant in EXC_TO_VARIANT.items():
            if self._exc_ancestors(bname) & target_set:
                pats.append(f"CoreError::{variant}(_)")
                if variant == "Key":
                    pats.append("CoreError::KeyRepr(_)")
                elif variant == "Overflow":
                    pats.append("CoreError::Limit(_)")
        for ce in self.module.exceptions:
            if self._exc_ancestors(ce.name) & target_set:
                pats.append(f"CoreError::Custom({ce.exc_id}_u32, _)")
        return " | ".join(pats)

    def _poll(self, loop: object, *, by: str | None = None) -> str:
        """Code for each step of a loop that looks for signals now and then, such as Ctrl-C."""
        if not self._in_function or not self._may_run_long(loop):
            return ""
        if by is None:
            calls = any(map(self._calls_function, walk(loop)))
            by = "256" if calls else "1"  # the functions may have loops of their own
        due = self._use_helper("py_is_due")
        check = self._prop(f"{self._use_helper('py_check_signals')}()")
        return f"if {due}(&mut {_STEPS}, {by}) {{ {check}; }} "

    def _may_run_long(self, loop: object) -> bool:
        """Whether a loop needs a look at signals: not if it is over a container or a few numbers,
        and only does simple things."""
        simple = not isinstance(loop, WhileStmt)
        if isinstance(loop, ForRangeStmt):
            simple = _has_few_steps(loop) or _ends_with_container(loop)
            inner = next((s for s in loop.body if isinstance(s, ForRangeStmt)), None)
            if not simple and inner is not None and _ends_with_container(inner, loop.target):
                # `a[i, j]`: both loops together end with the array.
                others = replace(loop, body=tuple(s for s in loop.body if s is not inner))
                return self._has_long_parts(others) or self._has_long_parts(inner)
        if isinstance(loop, _COMPREHENSIONS):
            simple = not isinstance(loop.iterable, CallExpr) or loop.iterable.func_name != "__range"
        return not simple or self._has_long_parts(loop)

    def _has_long_parts(self, loop: object) -> bool:
        return any(
            self._calls_function(n) or (isinstance(n, _LOOPS) and not _has_few_steps(n))
            for n in walk(loop)
            if n is not loop
        )

    @staticmethod
    def _calls_function(node: object) -> bool:
        if isinstance(node, CallExpr):
            return not node.is_builtin
        if isinstance(node, StaticMethodCallExpr):
            return True
        return isinstance(node, MethodCallExpr) and isinstance(node.receiver.ty, ClassType)

    def _bail(self, err_code: str) -> str:
        """Diverging Rust expression that raises `err_code` from the current position."""
        if self._try_label is None:
            return f"return Err({err_code}.into())"
        return f"break '{self._try_label} Err({err_code}.into())"

    @contextmanager
    def _shadowing(self, *names: str, borrowed: bool = False, char: bool = False) -> Iterator[None]:
        """Hide outer parameter modes while an inner binding reuses one of `names`."""
        saved = self._cur_param_modes
        self._cur_param_modes = {k: v for k, v in saved.items() if k not in names}
        if borrowed:
            self._cur_param_modes |= dict.fromkeys(names, ParamMode.BORROW)
        chars = self._chars
        self._chars = chars | {*names} if char else chars - {*names}
        try:
            yield
        finally:
            self._cur_param_modes = saved
            self._chars = chars

    def _binds_char(self, name: str, iterable: Expr) -> bool:
        """Whether a loop over a text can give `name` a `char`, which nothing else sets."""
        over_text = iterable.ty == Type.STR or _is_char_list(iterable)
        return over_text and self._bindings.get(name) == 1

    def _texts_to_index(self, stmt: Stmt) -> list[str]:
        """Texts that `stmt` indexes again and again, and whose variables it never sets."""
        if isinstance(stmt, (IfStmt, TryStmt)):
            return []  # the statements inside are looked at one by one
        loops = [n for n in walk(stmt) if isinstance(n, _LOOPS)]
        found: dict[str, None] = {}
        for loop in loops:
            for node in walk(loop):
                text = None
                if isinstance(node, (IndexExpr, SliceExpr)):
                    text = node.value
                elif isinstance(node, CallExpr) and node.is_builtin and node.func_name == "len":
                    text = node.args[0] if isinstance(loop, WhileStmt) else None
                if isinstance(text, VarExpr) and text.ty == Type.STR:
                    found[text.name] = None
        if not found:
            return []
        named = _names_besides_uses(stmt)
        return [name for name in found if name not in self._texts and name not in named]

    def _only_reads(self, name: str, ty: PyrsType, iterable: Expr, body: object) -> bool:
        """Whether a loop over a list only looks at parts of each inner list or dict, so that it can
        borrow them instead of copying each one."""
        if type(ty) not in (ListType, DictType) or type(iterable.ty) is not ListType:
            return False
        root = place_root(iterable)
        if root is None or root == name or name in _names_besides_uses(body):
            return False
        if self._changed_in(body, VarExpr(name, ty)) or self._changed_in(body, iterable):
            return False
        uses = reads = 0
        for node in walk(body):
            if isinstance(node, VarExpr):
                uses += node.name == name
            elif isinstance(node, IndexExpr):
                reads += isinstance(node.value, VarExpr) and node.value.name == name
            elif isinstance(node, CallExpr) and node.is_builtin and node.func_name == "len":
                reads += isinstance(node.args[0], VarExpr) and node.args[0].name == name
            elif isinstance(node, MethodCallExpr) and node.method == "get":
                reads += node.receiver == VarExpr(name, ty)
            elif isinstance(node, CompareExpr) and len(node.ops) == 1:
                is_in = node.ops[0] in (CmpOpKind.IN, CmpOpKind.NOT_IN)
                reads += is_in and node.comparators[0] == VarExpr(name, ty)
        return uses == reads

    @staticmethod
    def _sets_name(body: object, name: str) -> bool:
        return name in _names_besides_uses(body)

    @staticmethod
    def _count_bindings(fn: FunctionIR, changed: set[str]) -> dict[str, int]:
        found = dict.fromkeys(changed | {p.name for p in fn.params}, 2)
        for node in walk(fn.body):
            for name in _names_besides_uses(node, inside=False):
                found[name] = found.get(name, 0) + 1
        return found

    def _stack_ref(self) -> str:
        fn = self._cur_function
        return f"&{_STACK}" if fn is not None and fn.cached else _STACK

    def _call_modes(self, call: CallExpr) -> tuple[ParamMode, ...]:
        fn = self._func_map.get(call.func_name)
        return tuple(p.mode for p in fn.params) if fn is not None else ()

    def _is_self_mut(self, class_name: str, method: str) -> bool:
        cls = self._class_map.get(class_name)
        return cls is not None and any(m.name == method and m.self_mut for m in cls.methods)

    def _changed_in(self, body: object, place: Expr) -> bool:
        """Whether `body` rebinds or mutates the variable that `place` lives in."""
        root = place_root(place)
        return root is not None and any(
            m.root == root
            for m in find_mutations(body, call_modes=self._call_modes, self_mut=self._is_self_mut)
        )

    def _loop_source(
        self, body: object, iterable: Expr, *, pad: str, checked: bool
    ) -> tuple[list[str], str, bool]:
        """(setup lines, reference to the iterated list, whether it changes under the loop).

        CPython evaluates the iterable once and keeps iterating over that same list object.
        """
        change = iteration_changes(
            body,
            iterable,
            call_modes=self._call_modes,
            self_mut=self._is_self_mut,
            effects=self._effects,
        )
        if change.replaced:
            tmp = self._next_tmp("iter")
            ref = self._emit_ref_expr(iterable, checked=checked)
            return [f"{pad}let {tmp} = (*({ref})).clone();"], f"&{tmp}", False
        setup: list[str] = []
        if (
            change.in_place
            and isinstance(iterable, IndexExpr)
            and not isinstance(iterable.index, ConstExpr)
        ):
            tmp = self._next_tmp("at")
            idx = _strip_outer_parens(self._emit_expr(iterable.index, checked=checked))
            setup.append(f"{pad}let {tmp}: {iterable.index.ty.rust_type()} = {idx};")
            iterable = replace(iterable, index=VarExpr(tmp, iterable.index.ty))
        return setup, self._emit_ref_expr(iterable, checked=checked), change.in_place

    def _hoist(self, expr: Expr, *, checked: bool) -> tuple[str, str]:
        """(`let` prefix, value) that evaluates `expr` before the receiver is borrowed."""
        code = self._emit_expr(expr, checked=checked)
        if not isinstance(expr, TupleLitExpr):
            code = _strip_outer_parens(code)
        if isinstance(expr, (VarExpr, ConstExpr, ConstRefExpr)):
            return "", code
        tmp = self._next_tmp("arg")
        return f"let {tmp}: {expr.ty.rust_type()} = {code}; ", tmp

    def _hoist_ref(self, expr: Expr, *, checked: bool) -> tuple[str, str]:
        if isinstance(expr, VarExpr):
            return "", self._emit_ref_expr(expr, checked=checked)
        pre, val = self._hoist(expr, checked=checked)
        return pre, f"&{val}"

    def _emit_place_mut(self, expr: Expr, *, checked: bool) -> str:
        """Rust expression of type `&mut T` for a variable, element or field."""
        if isinstance(expr, VarExpr):
            return self._emit_mut_ref_var(expr.name)
        if isinstance(expr, FieldAccessExpr) and not expr.is_property:
            if isinstance(expr.receiver, VarExpr):
                owner = _rust_ident(expr.receiver.name)  # other fields can be borrowed as well
            else:
                owner = self._emit_place_mut(expr.receiver, checked=checked)
            deref = "*" if expr.is_boxed else ""
            return f"&mut {deref}({owner}).{_rust_ident(expr.field_name)}"
        if isinstance(expr, UnwrapOptExpr):
            owner = self._emit_place_mut(expr.value, checked=checked)
            err = self._none_error(expr)
            return f"({self._prop(f'({owner}).as_mut().ok_or_else(|| {err})')})"
        if isinstance(expr, UnionUnwrapExpr):
            assert isinstance(expr.value.ty, UnionType)
            self._register_type(expr.value.ty)
            owner = self._emit_place_mut(expr.value, checked=checked)
            bail = self._bail('CoreError::Type("unexpected union member".to_string())')
            return (
                f"(match {owner} {{ {expr.value.ty.enum_name}::{expr.variant_name}(__v) => __v, "
                f"_ => {bail} }})"
            )
        if isinstance(expr, IndexExpr) and isinstance(expr.value.ty, ListType):
            owner = self._emit_place_mut(expr.value, checked=checked)
            pre, idx = self._hoist(expr.index, checked=checked)
            kind = "deque" if isinstance(expr.value.ty, DequeType) else "list"
            found = self._prop(f"{self._use_helper(f'py_{kind}_get_mut')}({owner}, {idx})")
            return f"{{ {pre}{found} }}" if pre else f"({found})"
        if isinstance(expr, IndexExpr) and isinstance(expr.index, PositionExpr):
            owner = self._emit_place_mut(expr.value, checked=checked)
            pre, at = self._hoist(expr.index.value, checked=checked)
            found = self._prop(f"{self._use_helper('py_dict_at_mut')}({owner}, {at})")
            return self._block(pre, found)
        if isinstance(expr, IndexExpr) and isinstance(expr.value.ty, DictType):
            owner = self._emit_place_mut(expr.value, checked=checked)
            pre, key = self._hoist(expr.index, checked=checked)
            tmp = self._next_tmp("key")
            with self._shadowing(tmp):
                err = self._key_error(VarExpr(tmp, expr.index.ty), checked=checked)
            found = self._prop(f"({owner}).get_mut(&{tmp}).ok_or_else(|| {err})")
            return f"{{ {pre}let {tmp} = {key}; {found} }}"
        return f"&mut ({self._emit_expr(expr, checked=checked)})"

    def _none_error(self, expr: UnwrapOptExpr) -> str:
        if expr.attr is None:
            return 'CoreError::Type("unexpected None value".to_string())'
        text = f"'NoneType' object has no attribute '{expr.attr}'"
        return f'CoreError::Attribute("{text}".to_string())'

    def _key_error(self, key: Expr, *, checked: bool) -> str:
        """`CoreError` carrying the missing dict/set key."""
        ref = self._emit_ref_expr(key, checked=checked)
        if key.ty == Type.STR:
            return f"CoreError::Key(({ref}).to_string())"
        self._use_helper("PyRepr")
        return f"CoreError::KeyRepr({self._repr_of(key.ty, ref)})"

    def _ordering(self, ty: PyrsType, a: str, b: str) -> str:
        """Rust `Ordering` between references `a` and `b`, matching Python's `<`."""
        if ty == Type.FLOAT:
            return f"{self._use_helper('py_cmp_f64')}({a}, {b})"
        if isinstance(ty, TupleType) and contains_float(ty):
            parts = [
                self._ordering(e, f"&({a}).{i}", f"&({b}).{i}") for i, e in enumerate(ty.elems)
            ]
            return parts[0] + "".join(f".then_with(|| {p})" for p in parts[1:])
        return f"({a}).cmp({b})"

    @staticmethod
    def _known(value: str, *operands: str) -> str:
        """A result that the types already decide. Operands that do something still run."""
        runs = [f"let _ = {c};" for c in operands if not _PLAIN_CODE.fullmatch(c)]
        return f"({{ {' '.join(runs)} {value} }})" if runs else value

    def _truthy(self, ty: PyrsType, ref: str) -> str:
        """Python truth value of the value behind reference `ref`."""
        if ty == Type.BOOL:
            return f"*({ref})"
        if ty == Type.INT:
            return f"*({ref}) != 0_i64"
        if ty == Type.FLOAT:
            return f"*({ref}) != 0.0_f64"
        if isinstance(ty, OptionalType):
            return f"({ref}).as_ref().is_some_and(|__o| {self._truthy(ty.inner, '__o')})"
        if ty == Type.STR or isinstance(ty, (ListType, DictType, SetType)):
            return f"!({ref}).is_empty()"
        # Tuples and dataclass instances are truthy; the frontend rejects those defining __len__.
        return self._known("true", ref)

    def _next_tmp(self, prefix: str = "tmp") -> str:
        idx = self._tmp_counter
        self._tmp_counter += 1
        return f"__pyrs_{prefix}_{idx}"

    def _register_type(self, ty: PyrsType) -> None:
        if isinstance(ty, UnionType):
            if ty.enum_name not in self._union_types:
                self._union_types[ty.enum_name] = ty
            for v in ty.variants:
                self._register_type(v)
        elif isinstance(ty, (ListType, SetType)):
            self._register_type(ty.elem)
        elif isinstance(ty, OptionalType):
            self._register_type(ty.inner)
        elif isinstance(ty, DictType):
            self._register_type(ty.key)
            self._register_type(ty.value)
        elif isinstance(ty, TupleType):
            for e in ty.elems:
                self._register_type(e)

    def _collect_all_unions(self) -> None:
        for cls in self.module.classes:
            for fld in cls.fields:
                self._register_type(fld.ty)
            for m in cls.methods:
                for p in m.params:
                    self._register_type(p.ty)
                self._register_type(m.return_ty)
        for fn in self.module.functions:
            for p in fn.params:
                self._register_type(p.ty)
            self._register_type(fn.return_ty)

    def _emit_core_union(self, uty: UnionType) -> str:
        classes = [n.name for v in uty.variants for n in walk(v) if isinstance(n, ClassType)]
        derives = ["Debug", "Clone"]
        derives += ["Copy"] if uty.is_copy else []
        if all(self._is_comparable(self._class_map[n]) for n in classes):
            derives.append("PartialEq")
        lines = [
            "    #[allow(non_camel_case_types, dead_code)]",
            f"    #[derive({', '.join(derives)})]",
            f"    pub enum {uty.enum_name} {{",
        ]
        for v in uty.variants:
            lines.append(f"        {uty.variant_name(v)}({v.rust_type()}),")
        lines.append("    }")
        self._use_helper("PyRepr")
        lines += [
            "",
            f"    impl PyRepr for {uty.enum_name} {{",
            "        fn py_repr(&self) -> String {",
            "            match self {",
        ]
        for v in uty.variants:
            shown = 'format!("{:?}", __v)' if _opaque_repr(v) else "__v.py_repr()"
            lines.append(f"                Self::{uty.variant_name(v)}(__v) => {shown},")
        lines += ["            }", "        }", "    }"]
        return "\n".join(lines)

    def _emit_py_union(self, uty: UnionType) -> str:
        py_name = f"Py{uty.enum_name}"
        lines = [
            "    #[allow(non_camel_case_types)]",
            "    #[derive(IntoPyObject, Clone)]",
            f"    enum {py_name} {{",
        ]
        for v in uty.variants:
            lines.append(f"        {uty.variant_name(v)}({self._py_rust_type(v)}),")
        lines.append("    }")
        lines += self._emit_union_reader(uty)
        lines.append(f"    impl From<{py_name}> for core_impl::{uty.enum_name} {{")
        lines.append(f"        fn from(val: {py_name}) -> Self {{")
        lines.append("            match val {")
        for v in uty.variants:
            vn = uty.variant_name(v)
            conv = self._py_to_core(v, "__v")
            lines.append(f"                {py_name}::{vn}(__v) => Self::{vn}({conv}),")
        lines.append("            }")
        lines.append("        }")
        lines.append("    }")
        lines.append(f"    impl From<core_impl::{uty.enum_name}> for {py_name} {{")
        lines.append(f"        fn from(val: core_impl::{uty.enum_name}) -> Self {{")
        lines.append("            match val {")
        for v in uty.variants:
            vn = uty.variant_name(v)
            conv = self._core_to_py(v, "__v")
            lines.append(
                f"                core_impl::{uty.enum_name}::{vn}(__v) => Self::{vn}({conv}),"
            )
        lines.append("            }")
        lines.append("        }")
        lines.append("    }")
        return "\n".join(lines)

    def _emit_union_reader(self, uty: UnionType) -> list[str]:
        """Read by exact type first: `1` is the `int` of `float | int`, and `True` the `bool`."""
        name = f"Py{uty.enum_name}"
        kinds = {Type.INT: "Int", Type.FLOAT: "Float", Type.BOOL: "Bool", Type.STR: "String"}
        exact: list[str] = []
        for v in uty.variants:
            if v in kinds:
                exact += [
                    f"            if ob.is_exact_instance_of::<pyo3::types::Py{kinds[v]}>() {{",
                    f"                return Ok(Self::{uty.variant_name(v)}(ob.extract()?));",
                    "            }",
                ]
        tried = [
            f"            if let Ok(v) = ob.extract::<{self._py_rust_type(v)}>() {{ "
            f"return Ok(Self::{uty.variant_name(v)}(v)); }}"
            for v in uty.variants
        ]
        failed = f"            Err(pyo3::exceptions::PyTypeError::new_err(\"expected '{uty}'\"))"
        lines = [
            f"    impl<'a, 'py> FromPyObject<'a, 'py> for {name} {{",
            "        type Error = PyErr;",
            "        fn extract(ob: pyo3::Borrowed<'a, 'py, PyAny>) -> PyResult<Self> {",
            *exact,
            *tried,
            failed,
            "        }",
            "    }",
        ]
        if self.module.exact_arguments and self._has_exact_form(uty):
            self._reads_exactly = True
            read = [
                f"            if let Ok(v) = <{self._py_rust_type(v)} as InPlace>::read(ob) {{ "
                f"return Ok(Self::{uty.variant_name(v)}(v)); }}"
                for v in uty.variants
            ]
            lines += [
                f"    impl InPlace for {name} {{",
                "        fn read(ob: &Bound<'_, PyAny>) -> PyResult<Self> {",
                *read,
                failed,
                "        }",
                "    }",
            ]
        return lines

    def _contains_class(self, ty: PyrsType) -> bool:
        """Whether values look different on the Python side and need converting."""
        if isinstance(ty, ClassType) and self._class_map[ty.name].home is not None:
            return False
        if isinstance(ty, (ClassType, UnionType, VarTupleType, ArrayType, SetType)):
            return True
        if isinstance(ty, ListType):
            return self._contains_class(ty.elem)
        if isinstance(ty, OptionalType):
            return self._contains_class(ty.inner)
        if isinstance(ty, DictType):
            return self._contains_class(ty.key) or self._contains_class(ty.value)
        if isinstance(ty, TupleType):
            return any(self._contains_class(e) for e in ty.elems)
        return False

    def _py_rust_type(self, ty: PyrsType) -> str:
        if ty == Type.ANY:
            return "core_impl::PyVal"
        if isinstance(ty, ClassType):
            if self._class_map[ty.name].home is not None:
                return f"core_impl::{_rust_ident(ty.name)}"
            return py_class_ident(ty.name)
        if isinstance(ty, UnionType):
            return f"Py{ty.enum_name}"
        if isinstance(ty, ArrayType):
            self._inner_arrays = True
            return f"PyArrayValue<{ty.rust_type()}>"
        if isinstance(ty, BytesType):
            self._use_helper("bytes")
            self._python_bytes = True
            return "PyByteList" if isinstance(ty, ByteArrayType) else "PyByteString"
        if isinstance(ty, VarTupleType):
            self._var_tuples = True
            return f"PyVarTuple<{self._py_rust_type(ty.elem)}>"
        if isinstance(ty, ListType):
            return f"Vec<{self._py_rust_type(ty.elem)}>"
        if isinstance(ty, FrozenSetType):
            self._python_frozen = True
            self._use_helper("FrozenSet")
            return f"PyFrozenValue<{self._py_rust_type(ty.elem)}>"
        if isinstance(ty, SetType):
            self._python_sets = True
            return f"PySetValue<{self._py_rust_type(ty.elem)}>"
        if isinstance(ty, DictType):
            return f"PyDictMap<{self._py_rust_type(ty.key)}, {self._py_rust_type(ty.value)}>"
        if isinstance(ty, OptionalType):
            return f"Option<{self._py_rust_type(ty.inner)}>"
        if isinstance(ty, TupleType):
            if len(ty.elems) == 1:
                return f"({self._py_rust_type(ty.elems[0])},)"
            return "(" + ", ".join(self._py_rust_type(e) for e in ty.elems) + ")"
        return ty.rust_type()

    def _set_to_py(self, ty: SetType, expr: str) -> str:
        if not self._contains_class(ty.elem):
            return expr
        inner = self._core_to_py(ty.elem, "__v")
        return f"({expr}).into_iter().map(|__v| {inner}).collect::<core_impl::SetTable<_>>()"

    def _py_to_core(self, ty: PyrsType, expr: str) -> str:
        if not self._contains_class(ty):
            return expr
        if isinstance(ty, ClassType):
            return f"({expr}).inner"
        if isinstance(ty, UnionType):
            return f"({expr}).into()"
        if isinstance(ty, ArrayType):
            return f"({expr}).0"
        if isinstance(ty, BytesType):
            return f"({expr}).0"
        if isinstance(ty, VarTupleType):
            return self._py_to_core(ListType(ty.elem), f"({expr}).0")
        if isinstance(ty, FrozenSetType):
            return f"core_impl::FrozenSet({self._py_to_core(SetType(ty.elem), expr)})"
        if isinstance(ty, SetType):
            if not self._contains_class(ty.elem):
                return f"({expr}).0"
            inner = self._py_to_core(ty.elem, "__v")
            made = "core_impl::SetTable<_>"
            return f"({expr}).0.into_iter().map(|__v| {inner}).collect::<{made}>()"
        if isinstance(ty, ListType):
            inner = self._py_to_core(ty.elem, "__v")
            return f"({expr}).into_iter().map(|__v| {inner}).collect::<Vec<_>>()"
        if isinstance(ty, OptionalType):
            inner = self._py_to_core(ty.inner, "__v")
            return f"({expr}).map(|__v| {inner})"
        if isinstance(ty, DictType):
            kc = self._py_to_core(ty.key, "__k")
            vc = self._py_to_core(ty.value, "__v")
            return (
                f"({expr}).into_iter().map(|(__k, __v)| ({kc}, {vc})).collect::<PyDictMap<_, _>>()"
            )
        if isinstance(ty, TupleType):
            parts = ", ".join(self._py_to_core(e, f"__t.{i}") for i, e in enumerate(ty.elems))
            if len(ty.elems) == 1:
                parts += ","
            return f"{{ let __t = {expr}; ({parts}) }}"
        return expr

    def _core_to_py(self, ty: PyrsType, expr: str) -> str:
        if not self._contains_class(ty):
            return expr
        if isinstance(ty, ClassType):
            return f"{py_class_ident(ty.name)} {{ inner: {expr} }}"
        if isinstance(ty, UnionType):
            return f"Py{ty.enum_name}::from({expr})"
        if isinstance(ty, ArrayType):
            return f"PyArrayValue({expr})"
        if isinstance(ty, BytesType):
            return f"{self._py_rust_type(ty)}({expr})"
        if isinstance(ty, VarTupleType):
            return f"PyVarTuple({self._core_to_py(ListType(ty.elem), expr)})"
        if isinstance(ty, FrozenSetType):
            return f"PyFrozenValue({self._set_to_py(ty, f'({expr}).0')})"
        if isinstance(ty, SetType):
            return f"PySetValue({self._set_to_py(ty, expr)})"
        if isinstance(ty, ListType):
            inner = self._core_to_py(ty.elem, "__v")
            return f"({expr}).into_iter().map(|__v| {inner}).collect::<Vec<_>>()"
        if isinstance(ty, OptionalType):
            inner = self._core_to_py(ty.inner, "__v")
            return f"({expr}).map(|__v| {inner})"
        if isinstance(ty, DictType):
            kc = self._core_to_py(ty.key, "__k")
            vc = self._core_to_py(ty.value, "__v")
            return (
                f"({expr}).into_iter().map(|(__k, __v)| ({kc}, {vc})).collect::<PyDictMap<_, _>>()"
            )
        if isinstance(ty, TupleType):
            parts = ", ".join(self._core_to_py(e, f"__t.{i}") for i, e in enumerate(ty.elems))
            if len(ty.elems) == 1:
                parts += ","
            return f"{{ let __t = {expr}; ({parts}) }}"
        return expr

    def _repr_of(self, ty: PyrsType, ref: str) -> str:
        """`repr()` of the value behind a reference."""
        self._use_helper("PyRepr")
        if not _has_var_tuple(ty):
            return f"PyRepr::py_repr({ref})"
        if any(isinstance(t, BytesType) for t in walk(ty)):
            self._use_helper("bytes")
        if any(isinstance(t, VarTupleType) and not isinstance(t, BytesType) for t in walk(ty)):
            self._use_helper("VarTuple")
        return f"PyRepr::py_repr(&{self._with_tuples(ty, f'(*{ref}).clone()')})"

    def _with_tuples(self, ty: PyrsType, expr: str) -> str:
        """`expr` with its `tuple[T, ...]` parts marked, as they are stored like lists."""
        if not _has_var_tuple(ty):
            return expr
        if isinstance(ty, TupleType):
            parts = ", ".join(self._with_tuples(e, f"__t.{i}") for i, e in enumerate(ty.elems))
            return f"{{ let __t = {expr}; ({parts},) }}"
        if isinstance(ty, OptionalType):
            return f"({expr}).map(|__v| {self._with_tuples(ty.inner, '__v')})"
        if isinstance(ty, DictType):
            key, value = self._with_tuples(ty.key, "__k"), self._with_tuples(ty.value, "__v")
            made = "PyDictMap<_, _>"
            return f"({expr}).into_iter().map(|(__k, __v)| ({key}, {value})).collect::<{made}>()"
        if isinstance(ty, BytesType):
            kind = "ByteList" if isinstance(ty, ByteArrayType) else "ByteString"
            return f"bytes::{kind}({expr})"
        assert isinstance(ty, (ListType, SetType))
        inner = f"({expr}).into_iter().map(|__v| {self._with_tuples(ty.elem, '__v')})"
        if isinstance(ty, VarTupleType):
            return f"VarTuple({inner}.collect::<Vec<_>>())"
        made = ty.rust_type().split("<")[0]
        return f"{inner}.collect::<{made}<_>>()"

    def _map_err_arms(self, variants: tuple[str, ...]) -> list[str]:
        arms: list[str] = []
        for v in variants:
            if v == "Custom":
                continue
            exc = _VARIANT_TO_PYEXC[v]
            if v == "Python" and self._calls_python:
                arms.append(
                    "            CoreError::Python(msg) => core_impl::take_python_error()\n"
                    f"                .unwrap_or_else(|| {exc}::new_err(msg)),"
                )
            elif v == "Memory":
                arms += [  # CPython gives no text
                    f"            CoreError::Memory(msg) if msg.is_empty() => {exc}::new_err(()),",
                    f"            CoreError::Memory(msg) => {exc}::new_err(msg),",
                ]
            elif v == "Interrupt" and "py_check_signals" in self._helper_set:
                arms.append(
                    "            CoreError::Interrupt(msg) => core_impl::take_interrupt()\n"
                    f"                .unwrap_or_else(|| {exc}::new_err(msg)),"
                )
            elif v == "KeyRepr":
                # Rebuild the key so that `exc.args[0]` equals the missing one.
                arms.append(
                    "            CoreError::KeyRepr(msg) => match msg.parse::<i64>() {\n"
                    f"                Ok(key) => {exc}::new_err(key),\n"
                    "                Err(_) => Python::attach(|py| {\n"
                    '                    let ast = py.import("ast");\n'
                    '                    match ast.and_then(|m| m.call_method1("literal_eval", '
                    "(&msg,))) {\n"
                    f"                        Ok(key) => {exc}::new_err((key.unbind(),)),\n"
                    f"                        Err(_) => {exc}::new_err(msg),\n"
                    "                    }\n"
                    "                }),\n"
                    "            },"
                )
            else:
                arms.append(f"            CoreError::{v}(msg) => {exc}::new_err(msg),")
        for ce in self.module.exceptions:
            made = f"super::{_rust_ident(ce.name)}::new_err(msg)"
            if ce.home is not None:
                made = f'python_error("{ce.home}", "{ce.name}", msg)'
            arms.append(f"            CoreError::Custom({ce.exc_id}_u32, msg) => {made},")
        if "Custom" in variants:
            arms.append(
                "            CoreError::Custom(_, msg) => "
                "pyo3::exceptions::PyException::new_err(msg),"
            )
        return arms

    def _emit_constant(self, c: ConstDeclIR) -> str:
        cname = _const_ident(c.name)
        if c.ty == Type.STR:
            assert isinstance(c.value, ConstExpr) and isinstance(c.value.value, str)
            return f"    pub const {cname}: &str = {_rust_str(c.value.value)};"
        lit = self._emit_expr(c.value, checked=False)
        if not isinstance(c.ty, Type):
            lazy = "std::sync::LazyLock"
            return (
                f"    pub static {cname}: {lazy}<{c.ty.rust_type()}> =\n"
                f"        {lazy}::new(|| {lit});"
            )
        return f"    pub const {cname}: {c.ty.rust_type()} = {lit};"

    def emit(self) -> str:
        self._collect_all_unions()
        self._recursive_fns = self._find_recursive_functions()
        class_blocks = [self._emit_core_class(cls) for cls in self.module.classes]
        self._used_keys = self._find_used_keys()
        rows = [self._emit_used_keys(used) for used in self._used_keys.values()]
        func_blocks = [self._emit_core_function(fn) for fn in self.module.functions]
        const_lines = [self._emit_constant(c) for c in self.module.constants]
        exported_constants: list[str] = []
        for c in self.module.constants:
            value = f"core_impl::{_const_ident(c.name)}"
            if not isinstance(c.ty, Type):
                value = f"std::sync::LazyLock::force(&{value}).clone()"
                value = self._core_to_py(c.ty, value)
                self._py_rust_type(c.ty)  # tells what the module needs for such values
            exported_constants.append(f'        m.add("{c.name}", {value})?;')
        exported = [cls for cls in self.module.classes if cls.exported]
        py_blocks = [self._emit_py_class(cls) for cls in exported]
        if any(m.iterator for cls in exported for m in cls.methods):
            py_blocks.insert(0, GENERATOR_CLASS)
        py_blocks += [self._emit_py_wrapper(f) for f in self.module.functions if not f.is_private]
        # Emitting bodies registers any union types they use.
        core_unions = [self._emit_core_union(u) for u in self._union_types.values()]
        internal = {c.name for c in self.module.classes if not c.exported and c.home is None}
        py_unions = [
            self._emit_py_union(u)
            for u in self._union_types.values()
            if not any(isinstance(t, ClassType) and t.name in internal for t in walk(u))
        ]

        array_helpers = [ARRAY_HELPER_DEFS[h] for h in self._helpers if h in ARRAY_HELPER_DEFS]
        if "arrays" in self._helpers:
            array_helpers.append(array_module())
            self._use_helper("py_check_memory")
        if "bytes" in self._helpers:
            array_helpers.append(byte_module())
            self._use_helper("py_check_memory")
        if "json_rt" in self._helpers:
            array_helpers.append(json_module())
            self._use_helper("PyDictMap")
            self._use_helper("py_float_str")
        if "regex_rt" in self._helpers:
            array_helpers.append(regex_module())
        py_blocks += [read for _, read in rows]
        mirrors = self._mirrors()
        tracked = {c.name: self._is_tracked(c, self._reads_strictly) for c in mirrors}
        py_blocks += [self._emit_mirror(c, tracked=tracked[c.name]) for c in mirrors]
        used_keys = [core for core, _ in rows]
        uses_any = contains_any(self.module)
        if uses_any:
            array_helpers.append(PYVAL_CORE)
        if any(c.keeps_origin for c in mirrors):
            array_helpers.append(ORIGIN)
        if any(tracked.values()) or any(f.is_boxed for c in mirrors for f in c.fields):
            self._use_helper("PyStack")
        core_blocks = [
            *array_helpers,
            *used_keys,
            *core_unions,
            *class_blocks,
            *func_blocks,
        ]
        body = "\n".join([*core_blocks, *py_blocks])
        if self._writes_back or self._reads_exactly:
            body += IN_PLACE_SUPPORT
        if mirrors:
            body += "CoreError::Limit(CoreError::Recursion("

        lines: list[str] = [
            "// Generated by py-rs. Do not edit manually.",
            "",
            "mod core_impl {",
            "    #![forbid(unsafe_code)]",
            "",
        ]
        if self._use_runtime_crate:
            variants = (*_VARIANT_TO_PYEXC, "Custom")
            lines += ["    #[allow(unused_imports)]", "    pub use pyrs_rt::*;", *const_lines]
        else:
            runtime_blocks, variants = inline_runtime(self._helpers, body)
            if self.module.exceptions and "Custom" not in variants:
                runtime_blocks, variants = inline_runtime(
                    self._helpers, body + "CoreError::Custom("
                )
            lines += [runtime_blocks[0], *const_lines]
            for block in runtime_blocks[1:]:
                lines += ["", block]
        asks_version = self._use_runtime_crate or any("fn set_python_version" in x for x in lines)
        for block in core_blocks:
            lines += ["", block]
        lines.append("}")

        own_exceptions = [ce for ce in self.module.exceptions if ce.home is None]
        if own_exceptions:
            lines.append("")
            for ce in own_exceptions:
                base_rust = EXC_TO_PYO3.get(ce.base, _rust_ident(ce.base))
                lines.append(
                    f"pyo3::create_exception!({_rust_ident(self.module.name)}, "
                    f"{_rust_ident(ce.name)}, {base_rust});"
                )

        exc_imports = sorted(
            {_VARIANT_TO_PYEXC[v] for v in variants if v != "Custom"}
            | ({"PyTypeError"} if self._writes_back or self._reads_exactly or mirrors else set())
        )
        shared = any(
            _is_borrowed_array(p)
            for f in self.module.functions
            if not f.is_private
            for p in f.params
        )
        # On a Python without a GIL, importing the module switches the GIL on.
        needs_gil = "(gil_used = true)" if shared and not self.module.nogil_arrays else ""
        lines.extend(
            [
                "",
                f"#[pyo3::pymodule{needs_gil}]",
                f"mod {_rust_ident(self.module.name)} {{",
                "    use super::core_impl::{self, CoreError};",
                f"    use pyo3::exceptions::{{{', '.join(exc_imports)}}};",
                "    use pyo3::prelude::*;",
            ]
        )
        outside = len(lines)
        if any(isinstance(f.return_ty, ArrayType) for f in self.module.functions):
            lines.append("    use numpy::IntoPyArray;")
        for ce in own_exceptions:
            lines.append("    #[pymodule_export]")
            lines.append(f"    use super::{_rust_ident(ce.name)};")
        if self.module.constants or asks_version:
            lines += [
                "",
                "    #[pymodule_init]",
                "    fn __pyrs_init(m: &Bound<'_, PyModule>) -> PyResult<()> {",
            ]
            if asks_version:
                lines.append("        core_impl::set_python_version(m.py().version_info().minor);")
            lines += exported_constants
            lines += ["        Ok(())", "    }"]
        lines += [
            "",
            "    fn map_err(err: impl Into<CoreError>) -> PyErr {",
            "        match err.into() {",
            *self._map_err_arms(variants),
            "        }",
            "    }",
        ]
        n_cls = len(exported)
        if len(own_exceptions) < len(self.module.exceptions):
            lines += ["", PYTHON_ERROR]
        if self._writes_back or self._reads_exactly:
            lines += ["", IN_PLACE_SUPPORT]
            if self._python_sets:
                lines += ["", SET_IN_PLACE]
            if self._python_sets or (self._python_frozen and self._reads_exactly):
                lines += ["", KEPT_ORDER]
        if uses_any:
            lines += ["", PYVAL_PY]
            if self._writes_back or self._reads_exactly:
                lines += ["", PYVAL_IN_PLACE]
        if mirrors:
            lines += ["", MIRROR_SUPPORT, *self._emit_forget()]
        if any(tracked.values()):
            lines += ["", READING_SUPPORT]
        if any(f.is_boxed for c in mirrors for f in c.fields):
            lines += ["", LIMIT_REACHED]
        if self._reads_exactly:
            lines += ["", EXACT_SUPPORT]
            for used, name in (
                (self._var_tuples, "PyVarTuple"),
                (self._python_frozen, "PyFrozenValue"),
            ):
                if used:
                    lines += ["", exact_container(name)]
        if self._var_tuples:
            lines += ["", VAR_TUPLE_SUPPORT]
        if self._inner_arrays:
            lines += ["", ARRAY_VALUE_SUPPORT]
        if self._python_sets:
            lines += ["", SET_SUPPORT]
        if self._python_frozen:
            lines += ["", FROZEN_SET_SUPPORT]
        if self._python_sets or self._python_frozen:
            lines += ["", SET_ORDER]
        if self._python_bytes:
            lines += ["", BYTES_SUPPORT]
        for block in [*py_blocks[:n_cls], *py_unions, *py_blocks[n_cls:]]:
            lines += ["", block]
        if any("PyDictMap" in line for line in lines[outside:]):
            lines.insert(outside, "    use super::core_impl::PyDictMap;")
        lines += ["}", ""]
        return "\n".join(lines)

    def _find_recursive_functions(self) -> set[str]:
        """Functions that can reach themselves through the module call graph."""
        graph = {fn.name: called_functions(fn.body) for fn in self.module.functions}
        recursive: set[str] = set()
        for name in graph:
            seen: set[str] = set()
            stack = list(graph[name])
            while stack:
                cur = stack.pop()
                if cur == name:
                    recursive.add(name)
                    break
                if cur not in seen:
                    seen.add(cur)
                    stack.extend(graph.get(cur, ()))
        return recursive

    def _py_signature(
        self,
        params: tuple[ParamIR, ...],
        indent: str = "    ",
        wrap: Callable[[ParamIR], str | None] | None = None,
    ) -> list[str]:
        """`#[pyo3(signature)]` attribute when defaults or parameter kinds need one."""
        if all(p.default is None and p.kind == "normal" for p in params):
            return []
        parts: list[str] = []
        prev = None
        for p in params:
            if prev == "posonly" and p.kind != "posonly":
                parts.append("/")
            if p.kind == "kwonly" and prev not in ("kwonly", "vararg"):
                parts.append("*")
            ident = _rust_ident(p.name)
            if p.kind == "vararg":
                parts.append(f"*{ident}")
            elif p.default is None:
                parts.append(ident)
            else:
                default = self._emit_expr(p.default, checked=False)
                if isinstance(p.default, ConstructExpr):
                    default = f"core_impl::{default}"
                if isinstance(p.default, ConstructExpr) or _has_var_tuple(p.default.ty):
                    default = self._core_to_py(p.ty, default)
                if wrap is not None and wrap(p) is not None:
                    default = f"{wrap(p)}({default})"
                parts.append(f"{ident}={default}")
            prev = p.kind
        if prev == "posonly":
            parts.append("/")
        return [f"{indent}#[pyo3(signature = ({', '.join(parts)}))]"]

    def _or_mismatch(self, py: str) -> str:
        if not self.module.exact_arguments:
            return ""
        self._reads_exactly = True
        return f".map_err(|e| mismatch({py}, e))"

    def _argument_wrapper(self, p: ParamIR, changed: list[ParamIR]) -> str | None:
        """How an argument is read if the Python function can take over, see `EXACT_SUPPORT`."""
        if not self.module.exact_arguments or p in changed:
            return None
        if changed and is_mutable(p.ty) and not isinstance(p.ty, ArrayType):
            return None  # read after a look at the object itself
        return "Exact" if self._has_exact_form(p.ty) else "Fitting"

    def _has_exact_form(self, ty: PyrsType) -> bool:
        if isinstance(ty, BytesType):
            return False
        if isinstance(ty, (ListType, SetType)):
            return self._has_exact_form(ty.elem)
        if isinstance(ty, DictType):
            return self._has_exact_form(ty.key) and self._has_exact_form(ty.value)
        if isinstance(ty, OptionalType):
            return self._has_exact_form(ty.inner)
        if isinstance(ty, UnionType):
            return all(map(self._has_exact_form, ty.variants))
        if isinstance(ty, TupleType):
            return len(ty.elems) <= 6 and all(map(self._has_exact_form, ty.elems))
        if isinstance(ty, ClassType):
            return self._class_map[ty.name].home is not None
        return ty in (Type.INT, Type.FLOAT, Type.BOOL, Type.STR, Type.ANY)

    def _emit_py_wrapper(self, fn: FunctionIR) -> str:
        changed = [
            p
            for p in fn.params
            if p.mode == ParamMode.BORROW_MUT and not isinstance(p.ty, ArrayType)
        ]
        self._writes_back |= bool(changed)
        returned = returned_param(fn) if changed or isinstance(fn.return_ty, ArrayType) else None
        has_array = any(isinstance(p.ty, ArrayType) for p in fn.params) or isinstance(
            fn.return_ty, ArrayType
        )
        has_array = has_array or returned is not None
        lt = "<'py>" if has_array else ""
        py_lt = "'py" if has_array else "'_"
        # Keep the interpreter token from clashing with a user parameter called `py`.
        py = "__py" if any(p.name == "py" for p in fn.params) else "py"
        py_params = [f"{py}: Python<{py_lt}>"]
        pre_lines: list[str] = []
        call_arg_list: list[str] = []
        for p in fn.params:
            ident = _rust_ident(p.name)
            wrapper = self._argument_wrapper(p, changed)
            if wrapper is not None:
                self._reads_exactly = True
                mut = (
                    "mut " if isinstance(p.ty, ArrayType) and p.mode == ParamMode.BORROW_MUT else ""
                )
                pre_lines.append(f"        let {mut}{ident} = {ident}.0;")
            if isinstance(p.ty, ArrayType) and wrapper is not None:
                mutable = p.mode == ParamMode.BORROW_MUT
                py_params.append(f"{ident}: Fitting<{p.ty.py_param_type(mutable=mutable)}>")
                view = "as_array_mut()" if mutable else "as_array()"
                view += "" if p.mode != ParamMode.OWNED else ".to_owned()"
                pre_lines.append(f"        let __v_{p.name} = {ident}.{view};")
                call_arg_list.append(f"__v_{p.name}")
            elif isinstance(p.ty, ArrayType):
                if p.mode == ParamMode.BORROW_MUT:
                    py_params.append(f"mut {ident}: {p.ty.py_param_type(mutable=True)}")
                    c_var = f"__v_{p.name}"
                    pre_lines.append(f"        let {c_var} = {ident}.as_array_mut();")
                    call_arg_list.append(c_var)
                elif p.mode == ParamMode.BORROW:
                    py_params.append(f"{ident}: {p.ty.py_param_type(mutable=False)}")
                    c_var = f"__v_{p.name}"
                    pre_lines.append(f"        let {c_var} = {ident}.as_array();")
                    call_arg_list.append(c_var)
                else:
                    py_params.append(f"{ident}: {p.ty.py_param_type(mutable=False)}")
                    c_var = f"__v_{p.name}"
                    pre_lines.append(f"        let {c_var} = {ident}.as_array().to_owned();")
                    call_arg_list.append(c_var)
            elif p in changed:
                self._py_rust_type(p.ty)  # tells what the module needs for such values
                py_params.append(f"{ident}: Bound<{py_lt}, PyAny>")
                pre_lines.append(
                    f"        let mut __c_{p.name}: {_outside_core(p.ty)} = "
                    f"InPlace::read(&{ident}){self._or_mismatch(py)}?;"
                )
                call_arg_list.append(f"&mut __c_{p.name}")
            else:
                used = self._used_keys.get((fn.name, p.name))
                rust_ty = (
                    used.rust_type("core_impl::") if used is not None else self._py_rust_type(p.ty)
                )
                if changed and is_mutable(p.ty):
                    # Look at the object itself first: it must not be one that changes.
                    py_params.append(f"{ident}: Bound<{py_lt}, PyAny>")
                    pre_lines.append(f"        let {ident}: {rust_ty} = {ident}.extract()?;")
                elif wrapper is not None:
                    if used is not None and used.in_list:
                        rust_ty = f"{used.struct}List"
                        pre_lines.append(f"        let {ident} = {ident}.0;")
                    py_params.append(f"{ident}: {wrapper}<{rust_ty}>")
                else:
                    py_params.append(f"{ident}: {rust_ty}")
                if self._contains_class(p.ty):
                    conv = self._py_to_core(p.ty, ident)
                    c_var = f"__c_{p.name}"
                    pre_lines.append(f"        let {c_var} = {conv};")
                    call_arg_list.append(f"&{c_var}" if p.mode == ParamMode.BORROW else c_var)
                else:
                    call_arg_list.append(f"&{ident}" if p.mode == ParamMode.BORROW else ident)

        g_written = list(fn.globals_written)
        g_read_only = [g for g in fn.globals_read if g not in fn.globals_written]
        g_all = [*g_written, *g_read_only]
        if g_all:
            assert self.module.home_module is not None
            pre_lines.append(
                f"        let __pyrs_mod = {py}.import({_rust_str(self.module.home_module)})?;"
            )
            for g in g_all:
                gty = self._global_map[g]
                g_rust = self._py_rust_type(gty)
                mut_kw = "mut " if g in fn.globals_written else ""
                key = f"pyo3::intern!({py}, {_rust_str(g)})"
                if self.module.exact_arguments and self._has_exact_form(gty):
                    self._reads_exactly = True
                    read = f"<{g_rust} as InPlace>::read(&__pyrs_mod.getattr({key})?)?"
                else:
                    read = f"__pyrs_mod.getattr({key})?.extract::<{g_rust}>()?"
                pre_lines.append(f"        let {mut_kw}__g_{_rust_ident(g)}: {g_rust} = {read};")
                call_arg_list.append(
                    f"&mut __g_{_rust_ident(g)}"
                    if g in fn.globals_written
                    else f"&__g_{_rust_ident(g)}"
                )

        params_sig = ", ".join(py_params)
        call_args = ", ".join(call_arg_list)
        ret_rust = (
            fn.return_ty.py_return_type()
            if isinstance(fn.return_ty, ArrayType)
            else self._py_rust_type(fn.return_ty)
        )
        fname = _function_ident(fn.name)
        call = f"core_impl::{fname}({call_args})"
        if self.module.nogil_arrays or not any(map(_is_borrowed_array, fn.params)):
            call = f"{py}.detach(|| {call})"
        call_expr = f"{call}.map_err(map_err)"
        if changed or g_written:
            others = [p for p in fn.params if p not in changed and is_mutable(p.ty)]
            places = ", ".join(f"&{_rust_ident(p.name)}" for p in changed)
            rest = ", ".join(f"&{_rust_ident(p.name)}" for p in others)
            write = [
                f"            write_rows(__c_{p.name}, &{_rust_ident(p.name)})?;"
                if is_rows(p.ty) or (type(p.ty) is ListType and mirrored(p.ty, self.module))
                else f"            __c_{p.name}.write(&{_rust_ident(p.name)})?;"
                for p in changed
            ]
            for g in g_written:
                key = f"pyo3::intern!({py}, {_rust_str(g)})"
                write.append(f"            __pyrs_mod.setattr({key}, __g_{_rust_ident(g)})?;")
            if any(mirrored(p.ty, self.module) for p in changed):
                self._reads_strictly = True
                pre_lines = [
                    "        let __reading = Reading::strictly();",
                    *pre_lines,
                    "        drop(__reading);",
                ]
            distinct = (
                [f"        check_distinct(&[{places}], &[{rest}]){self._or_mismatch(py)}?;"]
                if changed
                else []
            )
            pre_lines = [
                *distinct,
                *pre_lines,
                f"        let __out = {call_expr.removesuffix('.map_err(map_err)')};",
                "        // After these errors the call may be repeated in Python, which must find",
                "        // the containers as they were.",
                "        let __retry = matches!(",
                "            __out.as_ref().map_err(|e| &**e),",
                "            Err(CoreError::Limit(_)"
                " | CoreError::Overflow(_) | CoreError::Type(_))",
                "        );",
                "        if !__retry {",
                *write,
                "        }",
            ]
            call_expr = "__out.map_err(map_err)"
        if returned is not None:
            ret_rust = "Bound<'py, PyAny>"
            same = _rust_ident(returned)
            if isinstance(fn.return_ty, ArrayType):
                same += ".as_any().clone()"
            body = "\n".join([*pre_lines, f"        {call_expr}?;", f"        Ok({same})"])
        elif isinstance(fn.return_ty, ArrayType):
            body = "\n".join(
                [
                    *pre_lines,
                    f"        let __res = {call_expr}?;",
                    f"        Ok(__res.into_pyarray({py}))",
                ]
            )
        elif self._contains_class(fn.return_ty):
            wrapped = self._core_to_py(fn.return_ty, "__res")
            body = "\n".join(
                [
                    *pre_lines,
                    f"        let __res = {call_expr}?;",
                    f"        Ok({wrapped})",
                ]
            )
        else:
            body = "\n".join([*pre_lines, f"        {call_expr}"])
        signature = self._py_signature(fn.params, wrap=lambda p: self._argument_wrapper(p, changed))
        named = [] if fname == _rust_ident(fn.name) else [f'    #[pyo3(name = "{fn.name}")]']
        attrs = "\n".join(["    #[pyfunction]", *named, *signature])
        return (
            f"{attrs}\n    fn {fname}{lt}({params_sig}) -> PyResult<{ret_rust}> {{\n{body}\n    }}"
        )

    def _emit_core_function(self, fn: FunctionIR) -> str:
        self._cur_param_modes = {p.name: p.mode for p in fn.params}
        self._cur_param_modes |= dict.fromkeys(fn.cursors, ParamMode.BORROW)
        self._clones = fn.clones
        self._cursors = fn.cursors
        self._fn_globals_written = set(fn.globals_written)
        self._fn_globals = set(fn.globals_read) | self._fn_globals_written
        param_parts: list[str] = []
        for p in fn.params:
            ident = _rust_ident(p.name)
            if isinstance(p.ty, ArrayType):
                if p.mode == ParamMode.BORROW:
                    param_parts.append(f"{ident}: {p.ty.rust_view_type(mutable=False)}")
                elif p.mode == ParamMode.BORROW_MUT:
                    param_parts.append(f"mut {ident}: {p.ty.rust_view_type(mutable=True)}")
                else:
                    mut_kw = "mut " if p.is_mut else ""
                    param_parts.append(f"{mut_kw}{ident}: {p.ty.rust_type()}")
            else:
                used = self._used_keys.get((fn.name, p.name))
                rty = used.rust_type() if used is not None else p.ty.rust_type()
                if p.mode == ParamMode.BORROW:
                    param_parts.append(f"{ident}: &{rty}")
                elif p.mode == ParamMode.BORROW_MUT:
                    param_parts.append(f"{ident}: &mut {rty}")
                else:
                    mut_kw = "mut " if p.is_mut else ""
                    param_parts.append(f"{mut_kw}{ident}: {rty}")
        g_written = list(fn.globals_written)
        g_read_only = [g for g in fn.globals_read if g not in fn.globals_written]
        for g in g_written:
            param_parts.append(f"__g_{_rust_ident(g)}: &mut {self._global_map[g].rust_type()}")
        for g in g_read_only:
            param_parts.append(f"__g_{_rust_ident(g)}: &{self._global_map[g].rust_type()}")
        params_sig = ", ".join(param_parts)
        ret_rust = fn.return_ty.rust_type()
        fname = _function_ident(fn.name)
        body_lines: list[str] = []
        for p in fn.params:
            if p.name in fn.cursors:
                body_lines.append(f"        let mut {_rust_ident(p.name)} = {_rust_ident(p.name)};")
        check_at, guards = -1, 0
        if fn.name in self._recursive_fns:
            # Calls that end before they could call anything do not need to look.
            check_at = next((i for i, s in enumerate(fn.body) if not _is_plain_guard(s)), -1)
        self._cur_function = fn
        changes = find_mutations(fn.body, call_modes=self._call_modes, self_mut=self._is_self_mut)
        by_calls = {m.root for m in changes if isinstance(m.node, (CallExpr, MethodCallExpr))}
        self._ranges = ValueRanges(fn, by_calls)
        self._chars = frozenset()
        self._bindings = self._count_bindings(fn, by_calls)
        self._has_stack = fn.name in self._recursive_fns
        self._in_function = True
        for idx, stmt in enumerate(fn.body):
            if idx == check_at:
                look = self._use_helper("py_check_signals")
                guards = len(body_lines) if idx else 0
                if fn.cached:
                    here = f"{self._use_helper('PyStack')}::here()"
                    body_lines.append(f"        let {_STACK} = {here};")
                body_lines.append(f"        if {_STACK}.check()? {{ {look}()?; }}")
            is_tail = idx == len(fn.body) - 1 and isinstance(stmt, ReturnStmt)
            if is_tail:
                assert isinstance(stmt, ReturnStmt)
                body_lines.extend(
                    self._emit_tail_return(stmt, indent=8, checked=fn.checked_overflow)
                )
            else:
                body_lines.extend(self._emit_stmt(stmt, indent=8, checked=fn.checked_overflow))
                if isinstance(stmt, IfStmt) and _ends_function(stmt):
                    self._ranges.rule_out(stmt.test)
        self._in_function = self._has_stack = False
        if any(_STEPS in line for line in body_lines):
            steps = f"        let mut {_STEPS}: u32 = {self._use_helper('PY_STEPS')};"
            body_lines.insert(guards, steps)

        if fn.return_ty == Type.VOID and (not fn.body or not isinstance(fn.body[-1], ReturnStmt)):
            body_lines.append("        Ok(())")

        if fn.cached:
            body_lines = self._cached_body(fn, params_sig, body_lines)
        allow = "" if fname == fname.lower() else "    #[allow(non_snake_case)]\n"
        header = f"{allow}    pub fn {fname}({params_sig}) -> Result<{ret_rust}, Box<CoreError>> {{"
        if not body_lines:
            return f"{header}\n        Ok(())\n    }}"
        if fn.name in self._recursive_fns and not fn.cached:
            stack = self._use_helper("PyStack")
            args = "".join(f"{_rust_ident(p.name)}, " for p in fn.params)
            args += "".join(f"__g_{_rust_ident(g)}, " for g in (*g_written, *g_read_only))
            plain = ", ".join(part.removeprefix("mut ") for part in param_parts)
            result = f"Result<{ret_rust}, Box<CoreError>>"
            deep, deep_sig = _deep_ident(fn.name), ", ".join([*param_parts, f"{_STACK}: &{stack}"])
            many = "    #[allow(clippy::too_many_arguments)]\n" if len(fn.params) > 6 else ""
            header = (
                f"{allow}    pub fn {fname}({plain}) -> {result} {{\n"
                f"        {deep}({args}&{stack}::here())\n    }}\n\n"
            )
            if guards and not fn.cursors:
                # Calls that end at once are worth having in place, and only those.
                rest, body_lines = body_lines[guards:], body_lines[:guards]
                header += (
                    f"{many}{allow}    #[inline(always)]\n"
                    f"    fn {deep}({plain}, {_STACK}: &{stack}) -> {result} {{\n"
                    + "\n".join(body_lines)
                    + f"\n        {deep}_on({args}{_STACK})\n    }}\n\n"
                )
                deep, body_lines = f"{deep}_on", rest
            header += f"{many}{allow}    fn {deep}({deep_sig}) -> {result} {{"
        return f"{header}\n" + "\n".join(body_lines) + "\n    }"

    def _cached_body(self, fn: FunctionIR, params_sig: str, body: list[str]) -> list[str]:
        """Look the arguments up among the kept results before running `body`."""
        ret = fn.return_ty.rust_type()
        types, keys = [], []
        for p in fn.params:
            ident = _rust_ident(p.name)
            if p.ty == Type.FLOAT:
                types.append("u64")
                keys.append(f"({ident} + 0.0).to_bits()")  # -0.0 and 0.0 are equal
            else:
                types.append(p.ty.rust_type())
                deref = "*" if p.mode == ParamMode.BORROW else ""
                keys.append(f"({deref}{ident}).clone()")
        key_type, key = (f"({''.join(x + ', ' for x in part).strip()})" for part in (types, keys))
        cache = self._use_helper("LruCache")
        limit = "None" if fn.cache_limit is None else f"Some({fn.cache_limit})"
        args = ", ".join(_rust_ident(p.name) for p in fn.params)
        return [
            f"        fn __pyrs_uncached({params_sig}) -> Result<{ret}, Box<CoreError>> {{",
            *(f"    {line}" for line in body),
            "        }",
            "        thread_local! {",
            f"            static __PYRS_CACHE: std::cell::RefCell<{cache}<{key_type}, {ret}>> =",
            f"                std::cell::RefCell::new({cache}::new({limit}));",
            "        }",
            f"        let __pyrs_key: {key_type} = {key};",
            "        if let Some(found) = __PYRS_CACHE.with(|c| c.borrow_mut().get(&__pyrs_key)) {",
            "            return Ok(found);",
            "        }",
            f"        let __pyrs_value = __pyrs_uncached({args})?;",
            "        let __pyrs_kept = __pyrs_value.clone();",
            "        __PYRS_CACHE.with(|c| c.borrow_mut().insert(__pyrs_key, __pyrs_kept));",
            "        Ok(__pyrs_value)",
        ]

    def _emit_tail_return(self, stmt: ReturnStmt, *, indent: int, checked: bool) -> list[str]:
        pad = " " * indent
        if stmt.value is None:
            return [f"{pad}Ok(())"]
        val_code = self._emit_expr(stmt.value, checked=checked)
        if not isinstance(stmt.value, TupleLitExpr):
            val_code = _strip_outer_parens(val_code)
        return [f"{pad}Ok({val_code})"]

    def _emit_brief_ref(self, expr: Expr, *, checked: bool) -> str:
        """A reference that is done with before anything else is evaluated."""
        if self._can_borrow(expr, briefly=True) and not expr.ty.is_copy:
            saved, self._expr_mutated = self._expr_mutated, set()
            try:
                return self._emit_ref_expr(expr, checked=checked)
            finally:
                self._expr_mutated = saved
        return self._emit_ref_expr(expr, checked=checked)

    def _emit_ref_expr(self, expr: Expr, *, checked: bool) -> str:
        """Emit a borrowed reference (`&expr`) without unnecessary cloning for VarExpr."""
        if isinstance(expr, VarExpr):
            if expr.name in self._fn_globals:
                return f"(&*__g_{_rust_ident(expr.name)})"
            mode = self._cur_param_modes.get(expr.name)
            ident = _rust_ident(expr.name)
            if expr.name in self._chars:
                return f"&({ident}.to_string())"
            if mode in (ParamMode.BORROW, ParamMode.BORROW_MUT):
                return ident
            return f"&{ident}"
        if isinstance(expr, ConstRefExpr) and not isinstance(expr.ty, Type):
            return f"&*{_const_ident(expr.name)}"
        if not expr.ty.is_copy and self._can_borrow(expr):
            return self._emit_borrow(expr, checked=checked)
        if isinstance(expr, (SomeExpr, UnionWrapExpr)) and expr.ty.is_move_type:
            return f"&({self._emit_copied(expr, checked=checked)})"
        if isinstance(expr, IfExpExpr) and expr.ty.is_move_type:
            if self._is_place(expr.body) and self._is_place(expr.orelse):
                test = _strip_outer_parens(self._emit_expr(expr.test, checked=checked))
                body = self._emit_ref_expr(expr.body, checked=checked)
                orelse = self._emit_ref_expr(expr.orelse, checked=checked)
                return f"(if {test} {{ {body} }} else {{ {orelse} }})"
            return f"&{self._emit_copied(expr, checked=checked)}"
        return f"&({self._emit_expr(expr, checked=checked)})"

    def _is_place(self, expr: Expr) -> bool:
        if isinstance(expr, IfExpExpr):
            return self._is_place(expr.body) and self._is_place(expr.orelse)
        return isinstance(expr, VarExpr) or self._can_borrow(expr)

    def _emit_copied(self, expr: Expr, *, checked: bool) -> str:
        """An owned value that leaves the variables it is read from usable."""
        if isinstance(expr, VarExpr) and expr.ty.is_move_type:
            return f"(*({self._emit_ref_expr(expr, checked=checked)})).clone()"
        if isinstance(expr, SomeExpr):
            return f"Some({self._emit_copied(expr.value, checked=checked)})"
        if isinstance(expr, UnionWrapExpr):
            self._register_type(expr.ty)
            value = self._emit_copied(expr.value, checked=checked)
            return f"{expr.ty.enum_name}::{expr.variant_name}({value})"
        if isinstance(expr, IfExpExpr) and expr.ty.is_move_type:
            test = _strip_outer_parens(self._emit_expr(expr.test, checked=checked))
            body = self._emit_copied(expr.body, checked=checked)
            orelse = self._emit_copied(expr.orelse, checked=checked)
            return f"(if {test} {{ {body} }} else {{ {orelse} }})"
        return self._emit_expr(expr, checked=checked)

    def _can_borrow(self, expr: Expr, *, briefly: bool = False) -> bool:
        """Whether an element can be borrowed in place instead of being cloned.

        `briefly` says that nothing else is evaluated while the reference is in use.
        """
        root = place_root(expr)
        node = expr
        if briefly and root is not None and not self._calls_inside(expr):
            return self._borrowable(expr)
        while isinstance(node, IndexExpr):
            node = node.value
        fixed = isinstance(node, ConstRefExpr) and node is not expr
        if not fixed and (root is None or root in self._expr_mutated):
            return False
        return self._borrowable(expr)

    @staticmethod
    def _calls_inside(expr: Expr) -> bool:
        return any(isinstance(n, (CallExpr, MethodCallExpr)) for n in walk(expr))

    @staticmethod
    def _borrowable(expr: Expr) -> bool:
        node = expr
        while not isinstance(node, (VarExpr, ConstRefExpr)):
            if isinstance(node, IndexExpr):
                node = node.value
                if not isinstance(node.ty, (ListType, DictType, TupleType)):
                    return False
            elif isinstance(node, (UnwrapOptExpr, UnionUnwrapExpr)):
                node = node.value
            else:
                assert isinstance(node, FieldAccessExpr)
                node = node.receiver
        return True

    def _emit_borrow(self, expr: Expr, *, checked: bool) -> str:
        if isinstance(expr, FieldAccessExpr):
            owner = self._emit_ref_expr(expr.receiver, checked=checked)
            deref = "*" if expr.is_boxed else ""
            return f"&{deref}({owner}).{_rust_ident(expr.field_name)}"
        if isinstance(expr, UnwrapOptExpr):
            ref = self._emit_ref_expr(expr.value, checked=checked)
            err = self._none_error(expr)
            return f"({self._prop(f'({ref}).as_ref().ok_or_else(|| {err})')})"
        if isinstance(expr, UnionUnwrapExpr):
            assert isinstance(expr.value.ty, UnionType)
            self._register_type(expr.value.ty)
            ref = self._emit_ref_expr(expr.value, checked=checked)
            bail = self._bail('CoreError::Type("unexpected union member".to_string())')
            return (
                f"(match {ref} {{ {expr.value.ty.enum_name}::{expr.variant_name}(__v) => __v, "
                f"_ => {bail} }})"
            )
        assert isinstance(expr, IndexExpr)
        owner = self._emit_ref_expr(expr.value, checked=checked)
        if isinstance(expr.value.ty, TupleType):
            assert isinstance(expr.index, ConstExpr)
            return f"&({owner}).{expr.index.value}"
        if isinstance(expr.index, PositionExpr):
            at = _strip_outer_parens(self._emit_expr(expr.index.value, checked=checked))
            return self._prop(f"{self._use_helper('py_dict_at')}({owner}, {at})")
        if isinstance(expr.value.ty, DictType):
            return self._emit_dict_lookup(
                f"({owner}).get(__PYRS_KEY__)", expr.index, checked=checked
            )
        idx = self._emit_expr(expr.index, checked=checked)
        helper = (
            "py_tuple_get_ref" if isinstance(expr.value.ty, VarTupleType) else "py_list_get_ref"
        )
        return self._prop(f"{self._use_helper(helper)}({owner}, {idx})")

    def _changed_inside(self, body: object) -> set[str]:
        """Variables that change in the middle of an expression, which rules out borrowing."""
        whole = {id(n.value) for n in walk(body) if isinstance(n, ExprStmt)}
        return {
            m.root
            for m in find_mutations(body, call_modes=self._call_modes, self_mut=self._is_self_mut)
            if isinstance(m.node, (MethodCallExpr, CallExpr))
            and (isinstance(m.node, CallExpr) or id(m.node) not in whole)
        }

    def _emit_mut_ref_var(self, name: str) -> str:
        ident = _rust_ident(name)
        if self._cur_param_modes.get(name) == ParamMode.BORROW_MUT:
            return ident
        return f"&mut {ident}"


def emit_module(
    module: ModuleIR,
    *,
    use_runtime_crate: bool = False,
    source_locations: bool = False,
) -> str:
    """Emit complete safe Rust + PyO3 source code for a typed ModuleIR."""
    return _RustEmitter(
        module,
        use_runtime_crate=use_runtime_crate,
        source_locations=source_locations,
    ).emit()
