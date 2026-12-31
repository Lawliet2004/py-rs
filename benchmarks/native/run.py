"""Compare py-rs with hand-written Rust and C++ (-O3) and with CPython, on the same kernels.

    python benchmarks/native/run.py [--no-python] [kernel ...]

Times are the best of 7 runs in ms; every version must return the same number.
"""

from __future__ import annotations

import argparse
import importlib.util
import math
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from pyrs import __version__, build_file
from pyrs.builder.loader import load_extension

HERE = Path(__file__).resolve().parent
SIZES = {
    "collatz": 100_000,
    "fib": 30,
    "sieve": 2_000_000,
    "mandelbrot": 200,
    "matmul": 200,
    "int_dict": 1_000_000,
    "word_dict": 200_000,
    "text_scan": 50_000,
    "join_upper": 100_000,
    "sort_ints": 300_000,
    "prefix_sum": 2_000_000,
}


def best_of(fn, n: int, rounds: int) -> tuple[float, float]:
    best, out = math.inf, 0.0
    for _ in range(rounds):
        start = time.perf_counter()
        out = fn(n)
        best = min(best, (time.perf_counter() - start) * 1e3)
    return best, float(out)


def native(command: list[str], exe: Path) -> dict[str, tuple[float, float]]:
    if shutil.which(command[0]) is None:
        return {}
    subprocess.run([*command, "-o", str(exe)], check=True)
    sizes = [f"{k}={n}" for k, n in SIZES.items()]
    text = subprocess.run([str(exe), *sizes], check=True, capture_output=True, text=True).stdout
    return {n: (float(ms), float(out)) for n, ms, out in map(str.split, text.splitlines())}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-python", action="store_true")
    parser.add_argument("kernels", nargs="*", default=list(SIZES))
    args = parser.parse_args()
    spec = importlib.util.spec_from_file_location("kernels_py", HERE / "kernels.py")
    assert spec is not None and spec.loader is not None
    python = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = python
    spec.loader.exec_module(python)
    with tempfile.TemporaryDirectory(prefix="pyrs_native_", ignore_cleanup_errors=True) as tmp:
        rust = native(
            ["rustc", "--edition=2024", "-O", "-Copt-level=3", "-Ccodegen-units=1"]
            + [str(HERE / "kernels.rs")],
            Path(tmp) / "rust.exe",
        )
        cpp = native(["g++", "-O3", str(HERE / "kernels.cpp")], Path(tmp) / "cpp.exe")
        artifact = build_file(HERE / "kernels.py", output_dir=tmp)
        compiled = load_extension(artifact.module_name, artifact.so_path)
        print(f"py-rs {__version__}, {sys.platform}; ms, best of 7")
        print(f"{'':12}{'Python':>9}{'py-rs':>9}{'Rust':>9}{'C++':>9}{'vs best':>9}")
        ratios = []
        for name in args.kernels:
            ours, out = best_of(getattr(compiled, name), SIZES[name], 7)
            others = [r[name] for r in (rust, cpp) if name in r]
            slow = None
            if not args.no_python:
                slow, expected = best_of(getattr(python, name), SIZES[name], 1)
                assert out == expected, name
            for _, other in others:
                assert out == other, name
            ratio = ours / min(ms for ms, _ in others) if others else math.nan
            ratios.append(ratio)
            cells = [slow, ours, *(r[name][0] if name in r else None for r in (rust, cpp))]
            text = "".join(f"{'-':>9}" if c is None else f"{c:9.2f}" for c in cells)
            print(f"{name:12}{text}{ratio:8.2f}x")
        mean = math.exp(sum(map(math.log, ratios)) / len(ratios))
        print(f"geometric mean against the faster of Rust and C++: {mean:.2f}x")


if __name__ == "__main__":
    main()
