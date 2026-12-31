"""Fast string indexing for fields (`self.text[i]`) and outside loops (`s[i] == 'a'`)."""

from __future__ import annotations

import pytest

import pyrs

SOURCE = """
from dataclasses import dataclass


@dataclass
class Scanner:
    text: str

    def count_a(self) -> int:
        n = 0
        for i in range(len(self.text)):
            if self.text[i] == "a":
                n += 1
        return n

    def peek_is(self, i: int, target: str) -> bool:
        return self.text[i] == target


def first_is_hash(s: str, i: int) -> bool:
    return s[i] == "#"
"""


def test_emits_py_str_row_and_py_str_char() -> None:
    rust = pyrs.transpile_source(SOURCE)
    assert "py_str_row(" in rust
    assert "py_str_char(" in rust


def test_field_and_outside_loop_str_indexing_runtime(tmp_path) -> None:
    from pyrs.builder.loader import load_extension

    path = tmp_path / "scan_mod.py"
    path.write_text(SOURCE, encoding="utf-8")
    art = pyrs.build_file(path)
    mod = load_extension(art.module_name, art.so_path)

    s_ascii = mod.Scanner("abracadabra")
    assert s_ascii.count_a() == 5
    assert s_ascii.peek_is(0, "a") is True
    assert s_ascii.peek_is(-1, "a") is True
    assert s_ascii.peek_is(1, "a") is False

    s_uni = mod.Scanner("café a naïve a")
    assert s_uni.count_a() == 4
    assert s_uni.peek_is(3, "é") is True

    assert mod.first_is_hash("#hello", 0) is True
    assert mod.first_is_hash("café#", -1) is True
    with pytest.raises(IndexError):
        mod.first_is_hash("abc", 10)
