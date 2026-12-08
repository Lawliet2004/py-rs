"""Reproducible benchmarks comparing CPython vs py-rs runtime, cache, and FFI overhead."""

from __future__ import annotations

import statistics
import tempfile
import time
from pathlib import Path

from pyrs import build_file, default_cache_dir, get_artifact, rust


@rust
def sum_to_n_rs(n: int) -> int:
    total: int = 0
    for i in range(n):
        total += i
    return total


@rust
def count_primes_rs(limit: int) -> int:
    count: int = 0
    for n in range(2, limit):
        if n == 2:
            count += 1
            continue
        if n % 2 == 0:
            continue
        is_p: bool = True
        d: int = 3
        while d * d <= n:
            if n % d == 0:
                is_p = False
                break
            d += 2
        if is_p:
            count += 1
    return count


@rust
def leibniz_pi_rs(terms: int) -> float:
    acc: float = 0.0
    sign: float = 1.0
    for k in range(terms):
        acc += sign / (2 * k + 1)
        sign = -sign
    return 4.0 * acc


@rust
def inc_rs(x: int) -> int:
    return x + 1


@rust
def dot_product_rs(a: list[float], b: list[float]) -> float:
    total: float = 0.0
    for i in range(len(a)):
        total += a[i] * b[i]
    return total


def _time_median_ms(fn, *args, repeats: int = 5) -> float:
    samples: list[float] = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn(*args)
        samples.append((time.perf_counter() - t0) * 1000.0)
    return statistics.median(samples)


def main() -> None:
    sum_py = get_artifact(sum_to_n_rs).py_func
    primes_py = get_artifact(count_primes_rs).py_func
    pi_py = get_artifact(leibniz_pi_rs).py_func
    inc_py = get_artifact(inc_rs).py_func
    dot_py = get_artifact(dot_product_rs).py_func

    vec_a = [float(i % 97) * 0.5 for i in range(500_000)]
    vec_b = [float((i * 3) % 89) * 0.25 for i in range(500_000)]

    # Sanity-check exact parity before timing.
    assert sum_to_n_rs(1_000_000) == sum_py(1_000_000)
    assert count_primes_rs(50_000) == primes_py(50_000)
    assert abs(leibniz_pi_rs(100_000) - pi_py(100_000)) < 1e-12
    assert (
        abs(dot_product_rs(vec_a[:1000], vec_b[:1000]) - dot_py(vec_a[:1000], vec_b[:1000])) < 1e-9
    )

    print("=== Runtime Benchmarks (median of 5 runs) ===")
    cases = [
        ("sum_to_n(10_000_000)", sum_py, sum_to_n_rs, (10_000_000,)),
        ("count_primes(200_000)", primes_py, count_primes_rs, (200_000,)),
        ("leibniz_pi(5_000_000)", pi_py, leibniz_pi_rs, (5_000_000,)),
        ("dot_product(500_000)", dot_py, dot_product_rs, (vec_a, vec_b)),
    ]
    for label, py_fn, rs_fn, args in cases:
        t_py = _time_median_ms(py_fn, *args)
        t_rs = _time_median_ms(rs_fn, *args)
        speedup = t_py / t_rs if t_rs > 0 else float("inf")
        print(f"{label:24s} | Python: {t_py:8.2f} ms | py-rs: {t_rs:7.2f} ms | {speedup:6.1f}x")

    print("\n=== FFI Boundary Benchmark (100,000 calls vs loop in Rust) ===")
    n_calls = 100_000
    t_py_calls = _time_median_ms(lambda: [inc_py(i) for i in range(n_calls)])
    t_rs_calls = _time_median_ms(lambda: [inc_rs(i) for i in range(n_calls)])
    t_rs_loop = _time_median_ms(sum_to_n_rs, n_calls)
    print(f"100k Python->Python calls : {t_py_calls:7.2f} ms")
    print(f"100k Python->Rust calls   : {t_rs_calls:7.2f} ms")
    print(f"100k iterations in Rust   : {t_rs_loop:7.4f} ms")

    print("\n=== Compile vs Disk-Cache Load ===")
    with tempfile.TemporaryDirectory() as tmp:
        src_path = Path(tmp) / "bench_compile_probe.py"
        # Include timestamp in constant to force a fresh warm-target build.
        nonce = int(time.time() * 1000) % 100_000
        src_path.write_text(
            f"def probe(x: int) -> int:\n    return x + {nonce}\n",
            encoding="utf-8",
        )
        art_cold = build_file(
            src_path, output_dir=Path(tmp) / "out1", cache_dir=default_cache_dir()
        )
        art_hit = build_file(src_path, output_dir=Path(tmp) / "out2", cache_dir=default_cache_dir())
        print(f"Warm-target compile (cache miss): {art_cold.build_time_ms:7.1f} ms")
        print(f"Disk cache hit load             : {art_hit.build_time_ms:7.3f} ms")


if __name__ == "__main__":
    main()
