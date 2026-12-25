"""End-to-end tests for v1.1 Phase 4: fallback=True, PYRS_NO_BUILD, source_locations, pyrs_rt."""

from __future__ import annotations

from pathlib import Path

import pytest

from pyrs import inspect_rust, rust
from pyrs.errors import PyrsBuildError


def test_no_build_mode_and_fallback(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    empty_cache = tmp_path / "empty_cache"
    monkeypatch.setenv("PYRS_NO_BUILD", "1")

    with pytest.warns(RuntimeWarning, match="falling back to pure Python"):

        @rust(cache_dir=empty_cache, fallback=True)
        def add_fb(a: int, b: int) -> int:
            return a + b

    assert add_fb(2, 3) == 5

    with pytest.raises(PyrsBuildError, match="PYRS_NO_BUILD=1"):

        @rust(cache_dir=empty_cache, fallback=False)
        def add_strict(a: int, b: int) -> int:
            return a + b


def test_source_locations_and_prebuilt_pyrs_rt():
    @rust(source_locations=True)
    def check_val(x: int) -> int:
        assert x >= 0
        if x == 0:
            raise ValueError("cannot be zero")
        return x

    rs_src = inspect_rust(check_val)
    assert "pub use pyrs_rt::*;" in rs_src

    assert check_val(5) == 5
    with pytest.raises(AssertionError, match=r"test_p4_production\.py:\d+"):
        check_val(-1)
    with pytest.raises(ValueError, match=r"cannot be zero \[.*test_p4_production\.py:\d+\]"):
        check_val(0)
