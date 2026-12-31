# py-rs

**Rust speed and memory safety from strict typed Python—without writing Rust.**

`py-rs` is a strict, statically typed Python-to-Rust compiler backed by [PyO3](https://pyo3.rs/) 0.30. Decorate hot Python functions with `@rust`, compile entire typed `.py` modules into native `.so`/`.pyd` extensions, export standalone Rust/PyO3 crates with `pyrs eject`, or build distributable `abi3` wheels with `pyrs wheel`.

---

## Why py-rs?

Python is fast to write but slow on CPU-bound loops. Reaching for native speed usually means learning Rust/C++, maintaining hybrid syntax, or living with FFI boilerplate. `py-rs` compiles a strict, statically typed subset of standard Python directly into readable, safe Rust 2024 + PyO3 0.30 (`#![forbid(unsafe_code)]`) with automatic GIL release (functions with NumPy arguments keep the GIL unless you set `nogil_arrays`).

| Tool | Tradeoff | How `py-rs` differs |
| :--- | :--- | :--- |
| **Cython** | Hybrid C/Python syntax, manual memory & GIL footguns | Standard typed Python syntax compiled to memory-safe Rust (zero `unsafe`) |
| **Numba** | Optimized primarily for numerical/NumPy kernels; JIT-only | Supports general control flow, strings, dataclasses, unions, exceptions, zero-copy NumPy, and `abi3` wheels |
| **mypyc** | Compiles against CPython C-API objects | Targets native Rust primitives, structs, and loops with `py.detach` GIL release |
| **Manual PyO3** | Requires Rust expertise and crate boilerplate | Zero Rust required up front, while `pyrs eject` lets teams graduate to a normal PyO3 crate anytime |

---

## Features

- **Types**: `int`, `float`, `bool`, `str`, `bytes`, `list`, `dict`, `set`, `frozenset`, `tuple`, `deque`, `T | None`, unions, enums, and your own classes, with narrowing by `isinstance`, `is None` and `match`.
- **Classes**: dataclasses and plain classes, inheritance, protocols, generic classes, operators, properties, context managers, trees and linked lists.
- **Functions**: defaults, `*args`, closures, lambdas, generators, generic functions, `lru_cache`, and calls into other files of the project.
- **Errors**: `try`/`except`/`else`/`finally`, your own exceptions, and CPython's own messages.
- **NumPy**: whole-array operators, slices, masks, reductions and about 100 functions on 1-D and 2-D arrays, without copying the arguments and with the same bits in the result.
- **Standard library**: `math`, `collections`, `itertools`, `functools`, `heapq`, `bisect`, `operator`, `string`, `copy`, `dataclasses`; `random`, `time` and `statistics` run in Python.
- **No silent differences**: what cannot give CPython's result is a compile error, or stays on CPython with `pyrs.accelerate()`. Even loops over sets of numbers see them in CPython's order. The few known differences are listed in [docs/LANGUAGE.md](docs/LANGUAGE.md).
- **Tooling**: `pyrs check`, `report`, `emit`, `build`, `eject` (a standalone maturin crate with `.pyi` stubs), `wheel` (`abi3`), `clean-cache`.

[docs/LANGUAGE.md](docs/LANGUAGE.md) lists everything that is supported, refused and different.

---

## Benchmarks (v1.2.0)

Measured on Linux x86_64 (Python 3.12, Rust 1.99, `--release`, checked overflow enabled by default) via `python benchmarks/suite/run.py`; each row is the middle one of three runs:

| Benchmark | Baseline (ms) | py-rs (ms) | Speedup |
| :--- | ---: | ---: | ---: |
| `count_primes(100_000)` | 58.25 | 2.10 | **27.8x** |
| `nbody(@dataclass, 20k)` | 66.74 | 0.84 | **79.0x** |
| `word_frequency(dict/str)` | 3.29 | 0.83 | **4.0x** |
| `tokenizer(union/exc)` | 7.12 | 1.49 | **4.8x** |
| `mandelbrot(160x160 np)` | 46.03 | 1.12 | **41.2x** |
| `conv3x3(200x200 vs pure Python)` | 41.56 | 0.04 | **1106x** |
| `conv3x3(200x200 vs NumPy vectorized)` | 0.17 | 0.04 | **4.6x** |

Speedups come from replacing interpreted Python loops. Numeric loops gain the most (25-100x, more for array kernels), dict and string code gains 2-6x, and tiny functions called in a loop get *slower*, because each call into native code costs about 0.1 µs. Lists, dicts and sets are copied on the way in and out (about 10 ns for each number of a list), NumPy arrays are not.

### Against hand-written Rust and C++ (v1.2.2)

`python benchmarks/native/run.py` compares the same small programs, compiled with `rustc -O3` and `g++ -O3`. Milliseconds, best of 7, on Linux x86_64:

| Program | CPython | py-rs | Rust | C++ |
| :--- | ---: | ---: | ---: | ---: |
| `collatz` | 506.9 | 12.8 | 8.0 | 9.7 |
| `fib` (recursion) | 92.3 | 2.4 | 1.6 | 1.1 |
| `sieve` | 116.6 | 4.1 | 3.1 | 2.9 |
| `mandelbrot` | 102.0 | 2.8 | 2.7 | 2.7 |
| `matmul` (lists of lists) | 347.3 | 1.7 | 5.6 | 1.3 |
| `int_dict` | 203.1 | 10.3 | 14.2 | 11.5 |
| `word_dict` | 34.5 | 10.8 | 11.3 | 8.4 |
| `text_scan` (`s[i]`) | 34.6 | 0.4 | 0.3 | 0.4 |
| `join_upper` | 12.4 | 6.5 | 6.3 | 4.9 |
| `sort_ints` | 109.6 | 5.0 | 5.1 | 15.1 |
| `prefix_sum` | 198.1 | 3.7 | 2.2 | 2.8 |

On average that is as fast as this Rust and 1.1x the time of this C++. What remains is the price of behaving like Python: checks for overflow, recursion depth and Ctrl-C, which the other two leave out. Compiling all eleven takes 0.7 s after the first build, against 0.5 s for `rustc` and 0.8 s for `g++`. The table does not include large lists and dicts passed in from Python, which are copied first.

---

## Using it with PyTorch, TensorFlow, Matplotlib and other libraries

These libraries already run compiled C++/CUDA kernels. py-rs does not translate them and cannot make them faster. It speeds up *your* typed Python code around them, such as preprocessing, geometry, simulation, parsing and post-processing, and leaves the library calls on CPython:

```python
import torch
import pyrs


def moving_average(xs: list[float], k: int) -> list[float]:  # compiled to Rust
    return [sum(xs[i : i + k]) / k for i in range(len(xs) - k + 1)]


def train_step(model, batch):  # uses torch: stays in Python
    return model(torch.tensor(moving_average(batch, 5)))


pyrs.accelerate()  # at the end of the module
```

- `pyrs.accelerate()` compiles every function that can be compiled and leaves the rest alone. Inputs that Rust cannot represent, such as integers beyond 64 bits, are run again by the original Python function.
- `pyrs report FILE` lists which functions compile and why the others do not.
- `pyrs.accelerate()` leaves functions that take or return objects of your own classes in Python, because Python creates those objects. `pyrs build FILE` compiles the classes too, together with the functions of the same file.
- `@rust(fallback=True)` gives a single function the same safety net.

---

## Quick Start

### Prerequisites
- Python **3.12+**
- Rust toolchain (`rustc` and `cargo` on `PATH`, Rust 2024 edition)
- Linux (glibc or musl, such as Alpine; also a C linker, for example from the package `gcc`), macOS or Windows

### Installation
```bash
pip install -e ".[dev,numpy]"
```

### Decorator Usage
```python
from pyrs import inspect_rust, rust


@rust
def count_primes(limit: int) -> int:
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


print(count_primes(200_000))
print(inspect_rust(count_primes))
```

### CLI Usage
```bash
# Fast static typecheck + inspect inferred borrow/move modes
pyrs check --explain examples/nbody.py

# Which functions of any Python file can be compiled, and why not the others
pyrs report examples/nbody.py

# Inspect generated Rust + PyO3 without compiling
pyrs emit examples/nbody.py

# Compile a typed Python file into a native .so/.pyd module
pyrs build examples/nbody.py -o ./dist --timings

# Export a standalone maturin/PyO3 Rust crate + .pyi stub
pyrs eject examples/nbody.py -o ./nbody_crate

# Build a distributable abi3 Python wheel
pyrs wheel examples/nbody.py -o ./dist
```

---

## Documentation & Testing

- [docs/LANGUAGE.md](docs/LANGUAGE.md) — Supported Python subset, Rust lowering table, and diagnostics.
- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) — Compiler pipeline, HIR, move checker, and caching architecture.

```bash
ruff check src tests benchmarks
pytest
python benchmarks/suite/run.py
python benchmarks/native/run.py  # against hand-written Rust and C++
```

---

## License

Licensed under either of [Apache License, Version 2.0](LICENSE-APACHE) or [MIT license](LICENSE-MIT), at your option. [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) lists code that comes from CPython.

Unless you explicitly state otherwise, any contribution intentionally submitted for inclusion in py-rs, as defined in the Apache-2.0 license, shall be dual licensed as above, without any additional terms or conditions.
