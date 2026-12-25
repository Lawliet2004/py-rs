"""Unit tests for Milestone 5: NumPy array annotations and zero-copy codegen."""

from __future__ import annotations

from pyrs.decorator import transpile_source
from pyrs.frontend.parser import parse_source
from pyrs.frontend.typecheck import lower_module
from pyrs.ir import ParamMode


def test_numpy_param_modes_and_uses_numpy_flag():
    src = """
    import numpy as np
    from numpy.typing import NDArray
    from pyrs.types import Array2

    def scale_inplace(xs: NDArray[np.float64], k: float) -> None:
        for i in range(len(xs)):
            xs[i] *= k

    def mat_sum(m: Array2[float]) -> float:
        rows, cols = m.shape
        total: float = 0.0
        for r in range(rows):
            for c in range(cols):
                total += m[r, c]
        return total
    """
    mod = lower_module(parse_source(src), module_name="m5_unit")
    assert mod.uses_numpy is True
    assert mod.functions[0].params[0].mode == ParamMode.BORROW_MUT
    assert mod.functions[1].params[0].mode == ParamMode.BORROW

    rs = transpile_source(src, module_name="m5_unit")
    assert "PyReadwriteArray1<'py, f64>" in rs
    assert "PyReadonlyArray2<'py, f64>" in rs
    assert "ndarray::ArrayViewMut1<'_, f64>" in rs
    assert "ndarray::ArrayView2<'_, f64>" in rs
