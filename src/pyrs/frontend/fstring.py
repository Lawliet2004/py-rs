"""Validation of Python format specifications used in f-strings and `format()`."""

from __future__ import annotations

from pyrs.ir import PyrsType, Type

# Any value of the type accepts exactly the specs that `format(sample, spec)` accepts, because
# CPython validates the spec from the type code alone.
_SAMPLES: dict[PyrsType, object] = {
    Type.INT: 1,
    Type.FLOAT: 1.5,
    Type.BOOL: True,
    Type.STR: "x",
}

_MAX_WIDTH = 1_000_000


def format_spec_error(spec: str, expr_ty: PyrsType) -> str | None:
    """Return why `spec` is invalid for `expr_ty`, or None when it is supported."""
    sample = _SAMPLES.get(expr_ty)
    if sample is None:
        return f"f-string formatting of '{expr_ty}' with a format spec is not supported"
    if spec.endswith("n"):
        return "locale-aware 'n' formatting is not supported"
    if spec.endswith("c") and expr_ty in (Type.INT, Type.BOOL):
        return "'c' formatting is not supported; use chr()"
    if any(len(run) > 6 for run in "".join(c if c.isdigit() else " " for c in spec).split()):
        return f"format width or precision exceeds {_MAX_WIDTH}"
    if "z" in spec[:-1]:
        return "the 'z' format option is not supported"
    if expr_ty == Type.BOOL and not spec:
        return None
    try:
        format(sample, spec)
    except ValueError as exc:
        return str(exc)
    return None
