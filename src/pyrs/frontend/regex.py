"""Compile-time validation for literal `re` patterns supported by `_runtime/regex_rt.rs`."""

from __future__ import annotations

import re

SUPPORTED_FLAGS = re.IGNORECASE | re.MULTILINE | re.DOTALL | re.ASCII


def validate_pattern(pattern: str, flags: int) -> int:
    """Validate `pattern` and `flags` against CPython and our Rust PikeVM subset.

    Returns the number of capturing groups in `pattern`, or raises `ValueError` with a
    clear reason why the pattern stays on CPython.
    """
    if flags & ~SUPPORTED_FLAGS:
        raise ValueError(
            "Only re.IGNORECASE, re.MULTILINE, re.DOTALL, and re.ASCII flags are supported"
        )
    try:
        compiled = re.compile(pattern, flags)
    except re.error as exc:
        raise ValueError(f"Invalid regular expression: {exc}") from exc

    _check_supported_syntax(pattern)
    return compiled.groups


def _check_supported_syntax(pattern: str) -> None:
    """Reject regex constructs that `_runtime/regex_rt.rs` does not implement."""
    i = 0
    n = len(pattern)
    in_class = False
    while i < n:
        ch = pattern[i]
        if ch == "\\":
            if i + 1 >= n:
                raise ValueError("Trailing backslash in regex pattern")
            nxt = pattern[i + 1]
            if nxt in "0123456789":
                raise ValueError(
                    "Backreferences and octal escapes are not supported in compiled re"
                )
            if nxt in ("u", "U", "N"):
                raise ValueError(f"Escape '\\{nxt}' is not supported in compiled re")
            i += 2
            continue
        if in_class:
            if ch == "]":
                in_class = False
            i += 1
            continue
        if ch == "[":
            in_class = True
            i += 1
            if i < n and pattern[i] == "^":
                i += 1
            if i < n and pattern[i] == "]":
                i += 1
            continue
        if ch == "(" and i + 1 < n and pattern[i + 1] == "?":
            # Only non-capturing `(?:...)` is supported among `(?...)` extensions.
            if i + 2 >= n or pattern[i + 2] != ":":
                raise ValueError("Regex extension '(?...)' other than '(?:...)' is not supported")
            i += 3
            continue
        if ch in "*+?" and i + 1 < n and pattern[i + 1] == "+":
            raise ValueError("Possessive quantifiers are not supported in compiled re")
        i += 1
