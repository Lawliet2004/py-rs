"""Print the character tables that `pyrs_rt` uses for str.isalpha() and similar predicates.

Rust's `char::is_alphabetic` and `char::is_numeric` follow different Unicode properties than
CPython does, so the runtime carries CPython's own ranges. Run with the oldest supported Python.
"""

import sys
from collections.abc import Callable

TABLES: dict[str, Callable[[str], bool]] = {
    "PY_ALPHA": str.isalpha,
    "PY_DECIMAL": str.isdecimal,
    "PY_DIGIT": str.isdigit,
    "PY_NUMERIC": str.isnumeric,
    "PY_UNPRINTABLE": lambda c: not c.isprintable(),
}


def ranges(test: Callable[[str], bool]) -> list[tuple[int, int]]:
    out: list[tuple[int, int]] = []
    for cp in range(128, sys.maxunicode + 1):
        if test(chr(cp)):
            if out and out[-1][1] == cp - 1:
                out[-1] = (out[-1][0], cp)
            else:
                out.append((cp, cp))
    return out


def show(name: str, item_type: str, items: list[str]) -> None:
    print(f"const {name}: [{item_type}; {len(items)}] = [")
    line = "   "
    for item in items:
        if len(line) + len(item) > 100:
            print(line)
            line = "   "
        line += item
    print(line)
    print("];\n")


for name, test in TABLES.items():
    show(name, "(u32, u32)", [f" ({lo:#x}, {hi:#x})," for lo, hi in ranges(test)])

# Characters whose titlecase form is not their uppercase form.
special = [c for c in map(chr, range(128, sys.maxunicode + 1)) if c.title() != c.upper()]
escaped = ["".join(f"\\u{{{ord(t):x}}}" for t in c.title()) for c in special]
show(
    "PY_TITLE",
    "(u32, &str)",
    [f' ({ord(c):#x}, "{t}"),' for c, t in zip(special, escaped, strict=True)],
)
