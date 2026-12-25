"""Wave 1 differential E2E tests: slicing, builtins, operators, methods, del, chained assign."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from pyrs.builder.loader import load_extension
from pyrs.decorator import build_file

WAVE1_SRC = """\
from typing import List, Dict, Set, Tuple

def slice_step_list(xs: List[int]) -> Tuple[List[int], List[int], List[int]]:
    return (xs[::-1], xs[::2], xs[3:0:-1])

def slice_step_zero(xs: list[int], step: int) -> list[int]:
    return xs[::step]

def slice_step_str(s: str) -> tuple[str, str]:
    return (s[::-1], s[1::2])

def str_methods(s: str) -> tuple[str, str, str, str, bool, bool, bool, bool, int, int]:
    return (
        s.title(),
        s.capitalize(),
        s.swapcase(),
        s.center(10),
        s.isalnum(),
        s.islower(),
        s.isupper(),
        "²3".isdigit(),
        s.rfind("a"),
        s.rindex("a"),
    )

def str_prefix_suffix_split(s: str) -> tuple[str, str, list[str], tuple[str, str, str]]:
    return (
        s.removeprefix("pre_"),
        s.removesuffix("_suf"),
        s.rsplit("_"),
        s.rpartition("_"),
    )

def str_splitlines_unicode(s: str) -> list[str]:
    return s.splitlines()

def int_and_str_builtins(n: int, c: str) -> tuple[int, str, str, str, str, str, int, int]:
    return (
        ord(c),
        chr(ord(c) + 1),
        hex(n),
        oct(n),
        bin(n),
        repr("a'b"),
        n.bit_length(),
        n.bit_count(),
    )

def zero_arg_builtins() -> tuple[int, float, str, bool, list[int], dict[str, int]]:
    xs: list[int] = list()
    d: dict[str, int] = dict()
    return (int(), float(), str(), bool(), xs, d)

def container_ops(a: List[int], b: List[int], s: str) -> tuple[List[int], List[int], str, str]:
    return (a + b, a * 3, s * 2, 2 * s)

def dict_and_set_ops(
    d1: Dict[str, int], d2: Dict[str, int], s1: Set[int], s2: Set[int]
) -> tuple[Dict[str, int], Set[int], bool, bool, bool]:
    merged = d1 | d2
    sym = s1 ^ s2
    return (merged, sym, s1.issubset(s2), s1.issuperset(s2), s1.isdisjoint(s2))

def set_algebra_methods(
    s1: set[int], s2: set[int]
) -> tuple[set[int], set[int], set[int], set[int]]:
    return (
        s1.union(s2),
        s1.intersection(s2),
        s1.difference(s2),
        s1.symmetric_difference(s2),
    )

def list_remove_and_del(xs: list[int], d: dict[str, int]) -> tuple[list[int], dict[str, int]]:
    a = xs.copy()
    m = d.copy()
    a.remove(2)
    del a[0]
    del m["drop"]
    return (a, m)

def chained_assign(n: int) -> int:
    a = b = c = n + 1
    return a + b + c

def str_min_max(a: str, b: str, c: str) -> tuple[str, str]:
    return (min(a, b, c), max(a, b, c))

def float_is_int(x: float) -> bool:
    return x.is_integer()
"""


def _load_py(src: str) -> Any:
    ns: dict[str, Any] = {}
    exec(src, ns)
    return ns


def test_wave1_differential_parity(tmp_path: Path) -> None:
    mod_file = tmp_path / "wave1_mod.py"
    mod_file.write_text(WAVE1_SRC, encoding="utf-8")
    artifact = build_file(mod_file, output_dir=tmp_path)
    rs = load_extension(artifact.module_name, artifact.so_path)
    py = _load_py(WAVE1_SRC)

    assert rs.slice_step_list([0, 1, 2, 3, 4]) == py["slice_step_list"]([0, 1, 2, 3, 4])
    with pytest.raises(ValueError):
        rs.slice_step_zero([1, 2, 3], 0)
    assert rs.slice_step_str("héllo") == py["slice_step_str"]("héllo")
    assert rs.str_methods("abCa") == py["str_methods"]("abCa")
    assert rs.str_prefix_suffix_split("pre_mid_suf") == py["str_prefix_suffix_split"](
        "pre_mid_suf"
    )
    assert rs.str_splitlines_unicode("a\rb\r\nc\x0bd\u2028e") == py["str_splitlines_unicode"](
        "a\rb\r\nc\x0bd\u2028e"
    )
    assert rs.int_and_str_builtins(-37, "é") == py["int_and_str_builtins"](-37, "é")
    assert rs.zero_arg_builtins() == py["zero_arg_builtins"]()
    assert rs.container_ops([1, 2], [3], "hi") == py["container_ops"]([1, 2], [3], "hi")
    assert rs.dict_and_set_ops({"a": 1, "b": 2}, {"b": 9}, {1, 2}, {2, 3}) == py[
        "dict_and_set_ops"
    ]({"a": 1, "b": 2}, {"b": 9}, {1, 2}, {2, 3})
    assert rs.set_algebra_methods({1, 2}, {2, 3}) == py["set_algebra_methods"]({1, 2}, {2, 3})
    assert rs.list_remove_and_del([1, 2, 3, 2], {"keep": 1, "drop": 2}) == py[
        "list_remove_and_del"
    ]([1, 2, 3, 2], {"keep": 1, "drop": 2})
    assert rs.chained_assign(9) == py["chained_assign"](9)
    assert rs.str_min_max("pear", "apple", "mango") == py["str_min_max"]("pear", "apple", "mango")
    assert rs.float_is_int(3.0) is True
    assert rs.float_is_int(3.5) is False
