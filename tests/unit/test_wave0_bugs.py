"""Wave 0 TDD regression tests for all audited v1.1.0 bugs."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

import pyrs
from pyrs.builder.cache import compute_cache_key
from pyrs.builder.cargo import _render_cargo_toml
from pyrs.builder.packaging import eject_crate
from pyrs.codegen.rust import emit_module
from pyrs.errors import PyrsCompileError
from pyrs.frontend.fstring import translate_format_spec
from pyrs.frontend.parser import parse_source
from pyrs.frontend.typecheck import lower_module
from pyrs.ir import OptionalType, Type


def _lower(src: str, name: str = "wave0_mod", checked: bool = True):
    return lower_module(parse_source(src), module_name=name, checked_overflow=checked)


def test_version_synced_to_1_1_0() -> None:
    assert pyrs.__version__ == "1.1.0"


def test_cache_key_includes_runtime_and_mode_flags() -> None:
    mod = ast.parse("def f(x: int) -> int:\n    return x\n")
    base = compute_cache_key(
        mod,
        checked_overflow=True,
        rustc_version="rustc 1.99.0",
        profile="release",
    )
    diff_loc = compute_cache_key(
        mod,
        checked_overflow=True,
        rustc_version="rustc 1.99.0",
        profile="release",
        source_locations=True,
    )
    diff_rt = compute_cache_key(
        mod,
        checked_overflow=True,
        rustc_version="rustc 1.99.0",
        profile="release",
        use_runtime_crate=True,
    )
    diff_mode = compute_cache_key(
        mod,
        checked_overflow=True,
        rustc_version="rustc 1.99.0",
        profile="release",
        compat_mode="full",
    )
    assert len({base, diff_loc, diff_rt, diff_mode}) == 4


def test_cargo_toml_keeps_pyrs_rt_with_numpy(tmp_path: Path) -> None:
    toml = _render_cargo_toml(
        "npmod",
        uses_numpy=True,
        runtime_crate_path=tmp_path / "pyrs_rt",
    )
    assert "pyrs_rt" in toml
    assert "numpy" in toml
    assert "ndarray" in toml


def test_eject_crate_bundles_pyi_and_py_typed(tmp_path: Path) -> None:
    ir = _lower("def add(a: int, b: int) -> int:\n    return a + b\n", name="mymod")
    out = eject_crate(ir, tmp_path / "pkg")
    assert (out / "python" / "mymod" / "__init__.pyi").is_file() or (
        out / "python" / "mymod.pyi"
    ).is_file()
    assert (out / "python" / "py.typed").is_file() or (
        out / "python" / "mymod" / "py.typed"
    ).is_file()
    pyproject = (out / "pyproject.toml").read_text(encoding="utf-8")
    assert "python-source" in pyproject


def test_import_math_and_dataclasses_allowed() -> None:
    ir = _lower(
        "import math, dataclasses\n"
        "def f(x: float) -> float:\n"
        "    return math.sqrt(x)\n"
    )
    assert len(ir.functions) == 1


def test_import_numpy_with_invalid_module_rejected() -> None:
    with pytest.raises(PyrsCompileError):
        _lower(
            "import numpy, definitely_invalid_mod\n"
            "def f(x: int) -> int:\n"
            "    return x\n"
        )


def test_nested_optional_is_flattened() -> None:
    ir = _lower(
        "from typing import Optional\n"
        "def f(x: Optional[Optional[int]]) -> Optional[int]:\n"
        "    return x\n"
    )
    p_ty = ir.functions[0].params[0].ty
    assert isinstance(p_ty, OptionalType)
    assert p_ty.inner == Type.INT


def test_sibling_call_passes_expected_type_for_empty_list() -> None:
    ir = _lower(
        "def _take(xs: list[float]) -> int:\n"
        "    return len(xs)\n"
        "def f() -> int:\n"
        "    return _take([])\n"
    )
    assert len(ir.functions) == 2


def test_list_and_dict_aug_assign_supported() -> None:
    ir = _lower(
        "def f(xs: list[int], d: dict[str, int]) -> int:\n"
        "    a = xs.copy()\n"
        "    m = d.copy()\n"
        "    a[0] += 5\n"
        "    m['k'] += 3\n"
        "    return a[0] + m['k']\n"
    )
    rust = emit_module(ir)
    assert "CoreError" in rust


def test_negative_constant_tuple_index_supported() -> None:
    ir = _lower(
        "def f(t: tuple[int, str]) -> str:\n"
        "    return t[-1]\n"
    )
    assert ir.functions[0].return_ty == Type.STR


def test_final_constant_exported_in_pymodule() -> None:
    ir = _lower(
        "from typing import Final\n"
        "LIMIT: Final = 42\n"
        "def f() -> int:\n"
        "    return LIMIT\n"
    )
    rust = emit_module(ir)
    assert 'm.add("LIMIT"' in rust


def test_finally_runs_on_break_and_continue_and_except_err() -> None:
    ir = _lower(
        "def f(n: int) -> int:\n"
        "    hits = 0\n"
        "    for i in range(n):\n"
        "        try:\n"
        "            if i == 2:\n"
        "                break\n"
        "            if i == 1:\n"
        "                continue\n"
        "        finally:\n"
        "            hits += 1\n"
        "    return hits\n"
    )
    rust = emit_module(ir)
    # Finally increment `hits` must appear on break, continue, and fallthrough paths.
    assert rust.count("hits = ") >= 3 or rust.count("py_checked_add") >= 3


def test_finally_runs_on_set_remove_and_error_in_except() -> None:
    ir = _lower(
        "def f(s: set[int]) -> int:\n"
        "    t = s.copy()\n"
        "    hits = 0\n"
        "    try:\n"
        "        t.remove(99)\n"
        "    except KeyError:\n"
        "        x = 1 // 0\n"
        "    finally:\n"
        "        hits += 1\n"
        "    return hits\n"
    )
    rust = emit_module(ir)
    assert "fin" in rust or rust.count("hits = ") >= 2


def test_sum_and_gen_reduce_use_checked_add() -> None:
    ir = _lower(
        "def f(xs: list[int]) -> int:\n"
        "    return sum(xs) + sum(x for x in xs)\n",
        checked=True,
    )
    rust = emit_module(ir)
    assert "py_checked_add" in rust


def test_array_alloc_checks_negative_shape() -> None:
    ir = _lower(
        "import numpy as np\n"
        "from pyrs.types import Array1\n"
        "def f(n: int) -> Array1[float]:\n"
        "    return np.zeros(n)\n"
    )
    rust = emit_module(ir)
    assert "< 0" in rust


def test_pyrange_next_uses_checked_add() -> None:
    ir = _lower(
        "def f(n: int) -> int:\n"
        "    s = 0\n"
        "    for i in range(0, n, 2):\n"
        "        s += i\n"
        "    return s\n"
    )
    rust = emit_module(ir, use_runtime_crate=False)
    assert "checked_add" in rust


def test_moves_checks_dataclass_methods() -> None:
    with pytest.raises(PyrsCompileError, match="moved|already been moved"):
        _lower(
            "from dataclasses import dataclass\n"
            "def _consume(xs: list[int]) -> int:\n"
            "    return len(xs)\n"
            "@dataclass\n"
            "class Box:\n"
            "    n: int\n"
            "    def bad(self, xs: list[int]) -> int:\n"
            "        a = xs\n"
            "        return len(a) + len(xs)\n"
        )


def test_moves_rejects_simultaneous_mut_borrow() -> None:
    with pytest.raises(PyrsCompileError, match="mutable"):
        _lower(
            "def _mut_both(a: list[int], b: list[int]) -> int:\n"
            "    a.append(1)\n"
            "    b.append(2)\n"
            "    return len(a) + len(b)\n"
            "def f() -> int:\n"
            "    xs = [1, 2]\n"
            "    return _mut_both(xs, xs)\n"
        )


def test_moves_merges_try_body_state() -> None:
    with pytest.raises(PyrsCompileError, match="moved"):
        _lower(
            "def _take(xs: list[int]) -> int:\n"
            "    b = xs\n"
            "    return len(b)\n"
            "def f(xs: list[int]) -> int:\n"
            "    a = xs.copy()\n"
            "    try:\n"
            "        c = a\n"
            "        _ = len(c)\n"
            "    except ValueError:\n"
            "        pass\n"
            "    return len(a)\n"
        )


def test_moves_checks_loop_orelse() -> None:
    with pytest.raises(PyrsCompileError, match="moved"):
        _lower(
            "def f(xs: list[int]) -> int:\n"
            "    a = xs.copy()\n"
            "    for i in range(1):\n"
            "        b = a\n"
            "        _ = len(b)\n"
            "    else:\n"
            "        return len(a)\n"
            "    return 0\n"
        )


def test_dataclass_methods_release_gil() -> None:
    ir = _lower(
        "from dataclasses import dataclass\n"
        "@dataclass\n"
        "class Counter:\n"
        "    n: int\n"
        "    def inc(self, d: int) -> int:\n"
        "        self.n += d\n"
        "        return self.n\n"
    )
    rust = emit_module(ir)
    assert "py.detach" in rust or "allow_threads" in rust


def test_fstring_rejects_invalid_specs() -> None:
    assert translate_format_spec("010.", Type.FLOAT) is None
    assert translate_format_spec("x>5", Type.STR) == ":x>5"
    assert translate_format_spec("<", Type.STR) == ":<"
    assert translate_format_spec("05d", Type.INT) == ":05"
    assert translate_format_spec("{", Type.INT) is None
