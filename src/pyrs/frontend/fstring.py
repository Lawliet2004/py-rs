"""Python format-spec translator for f-strings -> Rust `format!` specs."""

from __future__ import annotations

import re

from pyrs.ir import PyrsType, Type

# Subset of Python Format Specification Mini-Language:
# [[fill]align][sign][0][width][.precision][type]
_FMT_RE = re.compile(
    r"^(?:(?P<fill>[^<>^])?(?P<align>[<>^]))?"
    r"(?P<sign>[+])?"
    r"(?P<zero>0)?"
    r"(?P<width>\d+)?"
    r"(?:\.(?P<prec>\d+))?"
    r"(?P<ty>[dfexXbos])?$"
)


def translate_format_spec(spec: str, expr_ty: PyrsType) -> str | None:
    """Translate a Python format spec into a Rust format spec (without outer braces).

    Returns None if the spec is unsupported so the caller can emit a compile error.
    """
    if not spec:
        return ""
    m = _FMT_RE.match(spec)
    if not m:
        return None

    fill = m.group("fill") or ""
    align = m.group("align") or ""
    sign = m.group("sign") or ""
    zero = m.group("zero") or ""
    width = m.group("width") or ""
    prec = m.group("prec")
    ty = m.group("ty") or ""

    if ty in ("d", "x", "X", "b", "o") and expr_ty != Type.INT:
        return None
    if ty in ("f", "e") and expr_ty not in (Type.INT, Type.FLOAT):
        return None
    if ty == "s" and expr_ty != Type.STR:
        return None

    # Rust align chars match Python: <, >, ^
    rust_parts: list[str] = [":"]
    if align:
        if fill:
            rust_parts.append(fill)
        rust_parts.append(align)
    if sign:
        rust_parts.append(sign)
    if zero:
        rust_parts.append("0")
    if width:
        rust_parts.append(width)
    if prec is not None:
        rust_parts.append(f".{prec}")
    if ty in ("x", "X", "b", "o", "e"):
        rust_parts.append(ty)
    elif ty == "f" and prec is None:
        # Python `{x:f}` defaults to 6 decimal places.
        rust_parts.append(".6")

    return "".join(rust_parts) if len(rust_parts) > 1 else ""
