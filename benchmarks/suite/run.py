"""Benchmark suite comparing CPython vs py-rs across all workloads."""

from __future__ import annotations

import importlib.util
import statistics
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np

from pyrs import __version__, build_file
from pyrs.builder.loader import load_extension

SUITE_DIR = Path(__file__).resolve().parent
REPO_ROOT = SUITE_DIR.parent.parent


def _load_py_module(path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(f"py_{path.stem}", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod.__name__] = mod
    spec.loader.exec_module(mod)
    return mod


def _bench(fn, *args, rounds: int = 3) -> float:
    fn(*args)  # warmup
    times: list[float] = []
    for _ in range(rounds):
        t0 = time.perf_counter()
        fn(*args)
        times.append((time.perf_counter() - t0) * 1000.0)
    return statistics.median(times)


def main() -> None:
    rows: list[tuple[str, float, float]] = []
    with tempfile.TemporaryDirectory(prefix="pyrs_bench_suite_") as tmp:
        out = Path(tmp)

        # 1. Primes
        p_path = SUITE_DIR / "primes.py"
        py_p = _load_py_module(p_path)
        art = build_file(p_path, output_dir=out)
        rs_p = load_extension(art.module_name, art.so_path)
        assert py_p.count_primes(50_000) == rs_p.count_primes(50_000)
        rows.append(
            (
                "count_primes(100_000)",
                _bench(py_p.count_primes, 100_000),
                _bench(rs_p.count_primes, 100_000),
            )
        )

        # 2. N-body (@dataclass)
        nb_path = REPO_ROOT / "examples" / "nbody.py"
        py_nb = _load_py_module(nb_path)
        art = build_file(nb_path, output_dir=out)
        rs_nb = load_extension(art.module_name, art.so_path)
        assert abs(py_nb.simulate_energy(200, 0.01) - rs_nb.simulate_energy(200, 0.01)) < 1e-9
        rows.append(
            (
                "nbody(@dataclass, 20k)",
                _bench(py_nb.simulate_energy, 20_000, 0.01),
                _bench(rs_nb.simulate_energy, 20_000, 0.01),
            )
        )

        # 3. Word frequency (str + dict)
        wf_path = SUITE_DIR / "wordfreq.py"
        py_wf = _load_py_module(wf_path)
        art = build_file(wf_path, output_dir=out)
        rs_wf = load_extension(art.module_name, art.so_path)
        sample_text = "Rust makes Python fast and safe without writing Rust by hand " * 20
        assert py_wf.word_frequency(sample_text, 10) == rs_wf.word_frequency(sample_text, 10)
        rows.append(
            (
                "word_frequency(dict/str)",
                _bench(py_wf.word_frequency, sample_text, 300),
                _bench(rs_wf.word_frequency, sample_text, 300),
            )
        )

        # 4. Tokenizer (unions + exceptions)
        tk_path = SUITE_DIR / "tokenizer.py"
        py_tk = _load_py_module(tk_path)
        art = build_file(tk_path, output_dir=out)
        rs_tk = load_extension(art.module_name, art.so_path)
        tok_text = "123 alpha 456 beta 789 gamma 42 delta " * 25
        assert py_tk.parse_tokens(tok_text, 10) == rs_tk.parse_tokens(tok_text, 10)
        rows.append(
            (
                "tokenizer(union/exc)",
                _bench(py_tk.parse_tokens, tok_text, 300),
                _bench(rs_tk.parse_tokens, tok_text, 300),
            )
        )

        # 5. Mandelbrot (zero-copy 2D NumPy)
        mb_path = SUITE_DIR / "mandelbrot_np.py"
        py_mb = _load_py_module(mb_path)
        art = build_file(mb_path, output_dir=out)
        rs_mb = load_extension(art.module_name, art.so_path)
        grid_py = np.zeros((160, 160), dtype=np.int32)
        grid_rs = np.zeros((160, 160), dtype=np.int32)
        py_mb.mandelbrot(grid_py, 64)
        rs_mb.mandelbrot(grid_rs, 64)
        assert np.array_equal(grid_py, grid_rs)
        rows.append(
            (
                "mandelbrot(160x160 np)",
                _bench(py_mb.mandelbrot, grid_py, 64),
                _bench(rs_mb.mandelbrot, grid_rs, 64),
            )
        )

        # 6. 2D 3x3 Convolution (zero-copy 2D NumPy vs pure Python AND NumPy vectorized)
        src_mat = np.random.default_rng(0).random((200, 200), dtype=np.float64)
        dst_py = np.zeros_like(src_mat)
        dst_rs = np.zeros_like(src_mat)
        py_mb.conv3x3(src_mat, dst_py)
        rs_mb.conv3x3(src_mat, dst_rs)
        assert np.allclose(dst_py, dst_rs)
        t_conv_py = _bench(py_mb.conv3x3, src_mat, dst_py)
        t_conv_rs = _bench(rs_mb.conv3x3, src_mat, dst_rs)

        def np_vec_conv(s: np.ndarray, d: np.ndarray) -> None:
            d[1:-1, 1:-1] = (
                s[:-2, :-2]
                + s[:-2, 1:-1]
                + s[:-2, 2:]
                + s[1:-1, :-2]
                + s[1:-1, 1:-1]
                + s[1:-1, 2:]
                + s[2:, :-2]
                + s[2:, 1:-1]
                + s[2:, 2:]
            ) / 9.0

        dst_vec = np.zeros_like(src_mat)
        t_conv_vec = _bench(np_vec_conv, src_mat, dst_vec)
        assert np.allclose(dst_vec, dst_rs)
        rows.append(("conv3x3(200x200 vs py)", t_conv_py, t_conv_rs))
        rows.append(("conv3x3(200x200 vs np)", t_conv_vec, t_conv_rs))

    print(f"\n=== py-rs v{__version__} Benchmark Suite ===")
    print(f"{'Benchmark':<26} | {'Baseline (ms)':>13} | {'py-rs (ms)':>10} | {'Speedup':>9}")
    print("-" * 68)
    for name, base_ms, rs_ms in rows:
        speedup = base_ms / rs_ms if rs_ms > 0 else float("inf")
        print(f"{name:<26} | {base_ms:>13.2f} | {rs_ms:>10.2f} | {speedup:>8.1f}x")


if __name__ == "__main__":
    main()
