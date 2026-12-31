"""Select runtime helpers from the `pyrs_rt` crate source for self-contained output.

`pyrs emit`, `pyrs eject` and `pyrs wheel` produce one `lib.rs` that does not depend on `pyrs_rt`.
Rather than keeping a second copy of every helper, this module slices the crate source into items
and returns the ones a module needs, together with everything those items depend on.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

RUNTIME_DIR = Path(__file__).resolve().parents[1] / "_runtime"

_NAME_RE = re.compile(
    r"^(?:pub )?(?:fn|struct|enum|trait|const|type) (\w+)|^\s*static (\w+)|^macro_rules! (\w+)",
    re.M,
)
_IMPL_RE = re.compile(r"^impl(?:<.*?>)? (?:([\w:]+)(?:<.*?>)? for )?(?:&'a )?(\w+)", re.M)
_WORD_RE = re.compile(r"\w+")
_VARIANT_RE = re.compile(r"CoreError::(\w+)")

# Variants every generated module declares, used or not.
BASE_VARIANTS = ("ZeroDivision", "Value", "Overflow")


@dataclass(frozen=True)
class _Item:
    name: str
    text: str


def _item_name(text: str) -> str:
    if text.startswith("impl_py_repr_tuple!"):
        return "PyRepr"
    impl = _IMPL_RE.search(text)
    if impl is not None:
        # `impl PyRepr for X` belongs to the trait; `impl Iterator for PyRange` to the type.
        own = impl.group(2) in ("VarTuple", "FrozenSet", "SetTable")
        return "PyRepr" if impl.group(1) == "PyRepr" and not own else impl.group(2)
    match = _NAME_RE.search(text)
    if match is None:
        raise AssertionError(f"Unrecognised runtime item:\n{text}")
    return next(g for g in match.groups() if g)


@lru_cache(maxsize=1)
def _runtime_items() -> tuple[_Item, ...]:
    source = (RUNTIME_DIR / "pyrs_rt" / "src" / "lib.rs").read_text(encoding="utf-8")
    source = source.split("#[cfg(test)]", 1)[0]
    items: list[_Item] = []
    current: list[str] = []
    for line in source.splitlines():
        if not current and (not line.strip() or line.startswith(("//!", "// ", "#![", "// -"))):
            continue
        current.append(line)
        alias = any(ln.startswith("pub type ") for ln in current)
        if line.startswith("}") or (line.endswith(";") and (alias or not line.startswith(" "))):
            text = "\n".join(current)
            code = "\n".join(ln for ln in current if not ln.startswith(("///", "#[")))
            items.append(_Item(_item_name(code), text))
            current = []
    return tuple(items)


def _indent(text: str) -> str:
    return "\n".join(f"    {line}" if line else "" for line in text.splitlines())


@lru_cache(maxsize=1)
def array_module() -> str:
    """The NumPy operations, as a module inside `core_impl`."""
    source = (RUNTIME_DIR / "arrays.rs").read_text(encoding="utf-8")
    return f"    #[allow(dead_code)]\n    mod arrays {{\n{_indent(_indent(source))}\n    }}"


@lru_cache(maxsize=1)
def byte_module() -> str:
    """The operations of `bytes`, as a module inside `core_impl`."""
    source = (RUNTIME_DIR / "bytes.rs").read_text(encoding="utf-8")
    return f"    #[allow(dead_code)]\n    pub mod bytes {{\n{_indent(_indent(source))}\n    }}"


@lru_cache(maxsize=1)
def json_module() -> str:
    """`json.dumps`, as a module inside `core_impl`."""
    source = (RUNTIME_DIR / "json_rt.rs").read_text(encoding="utf-8")
    return f"    #[allow(dead_code)]\n    pub mod json_rt {{\n{_indent(_indent(source))}\n    }}"


@lru_cache(maxsize=1)
def regex_module() -> str:
    """Literal-pattern `re` operations, as a module inside `core_impl`."""
    source = (RUNTIME_DIR / "regex_rt.rs").read_text(encoding="utf-8")
    return f"    #[allow(dead_code)]\n    pub mod regex_rt {{\n{_indent(_indent(source))}\n    }}"


def used_variants(code: str) -> tuple[str, ...]:
    """CoreError variants mentioned in `code`, in declaration order."""
    found = set(_VARIANT_RE.findall(code)) | set(BASE_VARIANTS)
    enum = next(i.text for i in _runtime_items() if "pub enum CoreError" in i.text)
    declared = re.findall(r"^    (\w+)\(", enum, re.M)
    return tuple(v for v in declared if v in found)


def _core_error(variants: tuple[str, ...], *, with_message: bool) -> str:
    lines = ["#[allow(dead_code)]", "#[derive(Debug, Clone, PartialEq, Eq)]"]
    lines.append("pub enum CoreError {")
    lines += [f"    {v}(u32, String)," if v == "Custom" else f"    {v}(String)," for v in variants]
    lines += ["}", "", "impl From<Box<CoreError>> for CoreError {"]
    lines += ["    fn from(err: Box<CoreError>) -> Self {", "        *err", "    }", "}"]
    if with_message:
        lines += ["", "impl CoreError {", "    pub fn message(&self) -> String {"]
        lines.append("        match self {")
        for v in variants:
            if v == "Key":
                lines.append("            CoreError::Key(m) => py_str_repr(m),")
            else:
                pat = "_, m" if v == "Custom" else "m"
                lines.append(f"            CoreError::{v}({pat}) => m.clone(),")
        lines += ["        }", "    }", "}"]
    return "\n".join(lines)


def inline_runtime(helpers: Iterable[str], body: str) -> tuple[list[str], tuple[str, ...]]:
    """Return (indented Rust blocks, CoreError variants) needed by `body` and `helpers`."""
    items = [i for i in _runtime_items() if i.name != "CoreError"]
    names = {i.name for i in items}
    with_message = ".message()" in body
    pending = set(helpers) & names
    pending |= {name for name in ("SetTable", "PyDictMap") if name in body}
    if with_message and "CoreError::Key(" in body:
        pending.add("py_str_repr")
    needed: set[str] = set()
    while pending:
        needed |= pending
        text = "\n".join(i.text for i in items if i.name in pending)
        pending = (set(_WORD_RE.findall(text)) & names) - needed
        if "PYTHON_MINOR" in pending:
            pending.add("set_python_version")
        if with_message and "CoreError::Key(" in text and "py_str_repr" not in needed:
            pending.add("py_str_repr")
    chosen = [i.text for i in items if i.name in needed]
    variants = used_variants("\n".join([body, *chosen]))
    blocks = [_core_error(variants, with_message=with_message), *chosen]
    return [_indent(b) for b in blocks], variants
