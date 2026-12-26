# py-rs

**Rust speed and memory safety from strict typed Python—without writing Rust.**

`py-rs` is a strict, statically typed Python-to-Rust compiler backed by [PyO3](https://pyo3.rs/) 0.30. Decorate hot Python functions with `@rust`, compile entire typed `.py` modules into native `.so`/`.pyd` extensions, export standalone Rust/PyO3 crates with `pyrs eject`, or build distributable `abi3` wheels with `pyrs wheel`.

---

## Why py-rs?

Python is fast to write but slow on CPU-bound loops. Reaching for native speed usually means learning Rust/C++, maintaining hybrid syntax, or living with FFI boilerplate. `py-rs` compiles a strict, statically typed subset of standard Python directly into readable, safe Rust 2024 + PyO3 0.30 (`#![forbid(unsafe_code)]`) with automatic GIL release.

| Tool | Tradeoff | How `py-rs` differs |
| :--- | :--- | :--- |
| **Cython** | Hybrid C/Python syntax, manual memory & GIL footguns | Standard typed Python syntax compiled to memory-safe Rust (zero `unsafe`) |
| **Numba** | Optimized primarily for numerical/NumPy kernels; JIT-only | Supports general control flow, strings, dataclasses, unions, exceptions, zero-copy NumPy, and `abi3` wheels |
| **mypyc** | Compiles against CPython C-API objects | Targets native Rust primitives, structs, and loops with `py.detach` GIL release |
| **Manual PyO3** | Requires Rust expertise and crate boilerplate | Zero Rust required up front, while `pyrs eject` lets teams graduate to a normal PyO3 crate anytime |

---

## Features (v1.0.0)

- **Strict Static Type System**: Primitives (`int`, `float`, `bool`, `str`, `None`), containers (`list[T]`, `set[T]`, `dict[K, V]`, `tuple[...]`), `Optional[T]` / `T | None` with flow-sensitive narrowing, and general unions (`int | str`, `Circle | Square`) with `isinstance` narrowing.
- **Move & Borrow Checking**: Flow-sensitive move analysis prevents silent list/dict aliasing divergence, infers `&T`/`&mut T`/owned parameter modes across functions, and gives actionable `.copy()` hints.
- **`@dataclass` -> `#[pyclass]`**: Full support for typed fields, defaults, `field(default_factory=...)`, `frozen=True`, `order=True`, instance methods, `@property`, `@staticmethod`, `__len__`, exact `__repr__`, and self-referential `Option<Box<T>>` fields.
- **Exceptions**: `raise`, bare `raise`, `try`/`except`/`else`/`finally` (lowered via labeled blocks so `return`/`break`/`continue` work natively), and custom exception subclasses (`class MyError(ValueError): pass`).
- **Zero-Copy NumPy**: `NDArray[np.float64]`, `Array1[T]`, and `Array2[T]` lower directly to `PyReadonlyArray` / `PyReadwriteArray` and `ndarray::ArrayView` / `ArrayViewMut` for zero-copy in-place computation.
- **Everyday Python**: List/set/dict comprehensions, f-strings, `enumerate`/`zip`/`reversed`/`sorted(key=...)`, `assert`, `while`/`for ... else`, `Final` constants, `math.*`, and rich `str`/`list`/`dict`/`set` methods.
- **Packaging & Tooling**: `pyrs check [--explain]`, `pyrs emit`, `pyrs build [--timings]`, `pyrs eject` (standalone maturin crate + `.pyi` stubs), `pyrs wheel` (distributable `abi3-py311` wheel), and warm shared Cargo caching.

---

## Benchmarks (v1.1.0)

Measured on Linux x86_64 (Python 3.12, Rust 1.99, `--release`, checked overflow enabled by default) via `python benchmarks/suite/run.py`:

| Benchmark | Baseline (ms) | py-rs (ms) | Speedup |
| :--- | ---: | ---: | ---: |
| `count_primes(100_000)` | 55.09 | 2.09 | **26.3x** |
| `nbody(@dataclass, 20k)` | 66.29 | 0.77 | **85.8x** |
| `word_frequency(dict/str)` | 3.30 | 0.79 | **4.2x** |
| `tokenizer(union/exc)` | 6.79 | 1.79 | **3.8x** |
| `mandelbrot(160x160 np)` | 44.78 | 1.11 | **40.4x** |
| `conv3x3(200x200 vs pure Python)` | 41.13 | 0.08 | **547.5x** |
| `conv3x3(200x200 vs NumPy vectorized)` | 0.16 | 0.08 | **2.1x** |

Speedups come from replacing interpreted Python loops. Numeric loops gain the most (25-100x, more for array kernels), dict and string code gains 2-6x, and tiny functions called in a loop get *slower*, because each call into native code costs about 0.1 µs.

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
- `@rust(fallback=True)` gives a single function the same safety net.

---

## Quick Start

### Prerequisites
- Python **3.12+**
- Rust toolchain (`rustc` and `cargo` on `PATH`, Rust 2024 edition)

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
```
