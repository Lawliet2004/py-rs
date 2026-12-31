"""Dicts from Python of which a function only asks for keys written in its source.

    def total(rows: list[dict[str, int]]) -> int:
        return sum(row["a"] + row["b"] for row in rows)

Reading every row completely takes longer than the function. Such a dict becomes a struct with one
place for each of these keys. As in CPython, what the others hold does not matter.
"""

from __future__ import annotations

from dataclasses import dataclass

from pyrs.codegen.helpers import _rust_str
from pyrs.ir import (
    CallExpr,
    CmpOpKind,
    CompareExpr,
    ConstExpr,
    DictType,
    Expr,
    ForEachStmt,
    FunctionIR,
    GenReduceExpr,
    IndexExpr,
    ListCompExpr,
    ListType,
    MethodCallExpr,
    ModuleIR,
    ParamMode,
    PyrsType,
    SetCompExpr,
    Type,
    VarExpr,
    called_functions,
    walk,
)

_MOST = 16


@dataclass(frozen=True)
class UsedKeys:
    struct: str
    keys: tuple[str, ...]
    value: PyrsType
    in_list: bool

    def rust_type(self, module: str = "") -> str:
        return f"Vec<{module}{self.struct}>" if self.in_list else f"{module}{self.struct}"


class _UsedKeysMixin:
    def _find_used_keys(self) -> dict[tuple[str, str], UsedKeys]:
        module: ModuleIR = self.module
        called = called_functions((module.functions, module.classes))  # type: ignore[arg-type]
        found: dict[tuple[str, str], UsedKeys] = {}
        for fn in module.functions:
            if fn.is_private or fn.cached or fn.cursors or fn.name in called:
                continue
            for p in fn.params:
                if p.mode != ParamMode.BORROW or p.default is not None or p.kind == "vararg":
                    continue
                row = p.ty.elem if type(p.ty) is ListType else p.ty
                if type(row) is not DictType or row.key != Type.STR or not _is_plain(row.value):
                    continue
                keys = self._keys_of(fn, p.name, in_list=row is not p.ty)
                if keys and len(keys) <= _MOST:
                    name = f"PyRow{len(found)}"
                    found[fn.name, p.name] = UsedKeys(name, tuple(keys), row.value, row is not p.ty)
        return found

    def _keys_of(self, fn: FunctionIR, name: str, *, in_list: bool) -> dict[str, None] | None:
        """The keys that are asked for, or None if anything else happens to the dicts."""
        if self._sets_name(fn.body, name):
            return None
        keys: dict[str, None] = {}
        if not in_list:
            return keys if _asked(fn.body, name, keys) else None
        uses = known = 0
        for node in walk(fn.body):
            if isinstance(node, VarExpr):
                uses += node.name == name
            elif isinstance(node, CallExpr) and node.is_builtin and node.func_name == "len":
                known += _is_var(node.args[0], name)
            elif isinstance(node, (ForEachStmt, ListCompExpr, SetCompExpr, GenReduceExpr)):
                if not _is_var(node.iterable, name):
                    continue
                each = isinstance(node, ForEachStmt)
                body = node.body if each else (node.elt, node.cond)
                if each and node.is_mut:
                    return None
                if not self._only_reads(node.target, node.target_ty, node.iterable, body):
                    return None
                if not _asked(body, node.target, keys):
                    return None
                known += 1
            else:
                key = _key_asked(node)
                if (
                    key is not None
                    and isinstance(key[0], IndexExpr)
                    and _is_var(key[0].value, name)
                ):
                    keys[key[1]] = None
                    known += 1
        return keys if uses == known else None

    def _emit_used_keys(self, used: UsedKeys) -> tuple[str, str]:
        """The struct for `core_impl`, and how the Python module reads it."""
        value = used.value.rust_type()
        arms = [f"{_rust_str(k)} => self.0[{i}].as_ref()," for i, k in enumerate(used.keys)]
        core = "\n".join(
            [
                "    /// What a function needs of a dict.",
                "    #[derive(Clone)]",
                f"    pub struct {used.struct}(pub [Option<{value}>; {len(used.keys)}]);",
                "",
                "    #[allow(dead_code)]",
                f"    impl {used.struct} {{",
                "        #[inline(always)]",
                f"        pub fn get(&self, key: &str) -> Option<&{value}> {{",
                "            match key {",
                *(f"                {arm}" for arm in arms),
                "                _ => None,",
                "            }",
                "        }",
                "",
                "        #[inline(always)]",
                "        pub fn contains_key(&self, key: &str) -> bool {",
                "            self.get(key).is_some()",
                "        }",
                "    }",
            ]
        )
        name = f"core_impl::{used.struct}"

        def fields(kind: str, read: str) -> list[str]:
            return [
                f"            let dict = {kind};",
                f"            Ok({name}([",
                *(
                    f"                dict.get_item(pyo3::intern!(ob.py(), {_rust_str(k)}))?"
                    f".map(|v| {read}).transpose()?,"
                    for k in used.keys
                ),
                "            ]))",
            ]

        read = [
            f"    impl<'a, 'py> FromPyObject<'a, 'py> for {name} {{",
            "        type Error = PyErr;",
            "",
            "        fn extract(ob: pyo3::Borrowed<'a, 'py, PyAny>) -> PyResult<Self> {",
            *fields("ob.cast::<pyo3::types::PyDict>()?", f"v.extract::<{value}>()"),
            "        }",
            "    }",
        ]
        if self.module.exact_arguments:
            exact = 'ob.cast_exact::<pyo3::types::PyDict>().map_err(|_| inexact("dict", ob))?'
            read += [
                "",
                f"    impl InPlace for {name} {{",
                "        fn read(ob: &Bound<'_, PyAny>) -> PyResult<Self> {",
                *fields(exact, f"<{value} as InPlace>::read(&v)"),
                "        }",
                "    }",
            ]
            if used.in_list:
                read += [
                    "",
                    f"    struct {used.struct}List(Vec<{name}>);",
                    "",
                    f"    impl InPlace for {used.struct}List {{",
                    "        fn read(ob: &Bound<'_, PyAny>) -> PyResult<Self> {",
                    "            let list = ob.cast_exact::<pyo3::types::PyList>();",
                    '            let rows = list.map_err(|_| inexact("list", ob))?.iter();',
                    "            let all: PyResult<_> = rows.map(|x| InPlace::read(&x)).collect();",
                    "            all.map(Self)",
                    "        }",
                    "    }",
                ]
        return core, "\n".join(read)


def _is_plain(ty: PyrsType) -> bool:
    if type(ty) is ListType:
        return _is_plain(ty.elem)
    return ty in (Type.INT, Type.FLOAT, Type.BOOL, Type.STR)


def _is_var(expr: object, name: str) -> bool:
    return isinstance(expr, VarExpr) and expr.name == name


def _key_asked(node: object) -> tuple[Expr, str] | None:
    """The dict and the key of `d["a"]`, `d.get("a", x)` and `"a" in d`."""
    if isinstance(node, IndexExpr):
        owner, key = node.value, node.index
    elif isinstance(node, MethodCallExpr) and node.method == "get" and len(node.args) == 2:
        owner, key = node.receiver, node.args[0]
    elif isinstance(node, CompareExpr) and node.ops in (
        (CmpOpKind.IN,),
        (CmpOpKind.NOT_IN,),
    ):
        owner, key = node.comparators[0], node.left
    else:
        return None
    if type(owner.ty) is DictType and isinstance(key, ConstExpr) and isinstance(key.value, str):
        return owner, key.value
    return None


def _asked(body: object, name: str, keys: dict[str, None]) -> bool:
    """Add the keys that `body` asks a dict for; whether that is all it does with it."""
    uses = known = 0
    for node in walk(body):
        uses += _is_var(node, name)
        key = _key_asked(node)
        if key is not None and _is_var(key[0], name):
            keys[key[1]] = None
            known += 1
    return uses == known
