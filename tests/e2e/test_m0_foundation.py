"""End-to-end tests for Milestone 0: move semantics, private &mut helpers, GIL release."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

from pyrs import build_file, rust
from pyrs.builder.loader import load_extension


def test_copy_and_private_borrow_mut_match_cpython(tmp_path):
    src = """
def _append_double(xs: list[int], v: int) -> None:
    xs.append(v * 2)

def run_ops(seed: list[int]) -> tuple[int, list[int]]:
    a: list[int] = seed.copy()
    b: list[int] = a.copy()
    _append_double(b, 5)
    return len(a), b
"""
    mod_file = tmp_path / "m0_mut_mod.py"
    mod_file.write_text(src, encoding="utf-8")
    artifact = build_file(mod_file, output_dir=tmp_path)
    mod = load_extension(artifact.module_name, artifact.so_path)

    ns: dict = {}
    exec(src, ns)
    assert mod.run_ops([1, 2]) == ns["run_ops"]([1, 2]) == (2, [1, 2, 10])
    assert not hasattr(mod, "_append_double")


def test_gil_released_in_multithreaded_calls():
    @rust
    def busy_sum(n: int) -> int:
        total: int = 0
        for i in range(n):
            total += i
        return total

    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(busy_sum, [100_000, 200_000, 300_000, 400_000]))
    assert results == [
        100_000 * 99_999 // 2,
        200_000 * 199_999 // 2,
        300_000 * 299_999 // 2,
        400_000 * 399_999 // 2,
    ]
