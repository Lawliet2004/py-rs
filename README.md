# py-rs

**Rust speed and memory safety from strict typed Python—without writing Rust.**

`py-rs` is a strict, statically typed Python-to-Rust transpiler backed by [PyO3](https://pyo3.rs/). Decorate hot Python functions with `@rust` or compile entire typed `.py` modules with the `pyrs` CLI to produce native, memory-safe Rust extensions (`.so`/`.pyd`) with automatic disk caching.

---

## Why py-rs?

Python is fast to write but slow on CPU-bound loops. Reaching for native speed usually means learning Rust/C++, maintaining hybrid syntax, or living with FFI boilerplate. `py-rs` bridges that gap by compiling a strict, statically typed subset of standard Python directly into readable, safe Rust 2024 + PyO3 0.29 code.

| Tool | Tradeoff | How `py-rs` differs |
| :--- | :--- | :--- |
| **Cython** | Hybrid C/Python syntax, manual memory & GIL footguns | Standard typed Python syntax compiled to memory-safe Rust (zero `unsafe`) |
| **Numba** | Optimized primarily for numerical/NumPy kernels; JIT-only | Supports general control flow, strings, and standalone `.so`/`.pyd` builds with inspectable Rust output |
| **mypyc** | Compiles against CPython C-API objects | Targets native Rust primitives and loops with no Python object overhead inside hot paths |
| **Manual PyO3** | Requires Rust expertise and crate boilerplate | Zero Rust required up front, while `pyrs emit` lets teams inspect or eject to a normal PyO3 crate anytime |

### Who Should Use py-rs?
- **Python backend, data, and ML engineers** hitting CPU-bound bottlenecks (simulations, parsing, scoring, feature loops) who want native speed without rewriting modules in Rust by hand.
- **Engineering teams** that want a low-friction path to graduate hot Python modules into maintainable Rust/PyO3 crates.
- **Library authors** building fast, memory-safe native extensions with clean pure-Python fallbacks.

---

## Features (v0.1.0)

- **`@rust` Decorator**: Compile typed Python functions on import with content-addressed disk caching.
- **Module CLI (`pyrs`)**: Build standalone native extension modules (`pyrs build`), inspect generated Rust (`pyrs emit`), or clear cached artifacts (`pyrs clean-cache`).
- **Strict Static Type Checking**: Supports `int` (`i64`), `float` (`f64`), `bool` (`bool`), `str` (`String`), and `None` (`()`), with definite-assignment checking and forbidden dynamic/unsafe calls.
- **Control Flow & Operators**: `if`/`elif`/`else`, `while`, `for ... in range(...)`, `break`/`continue`, chained comparisons, bitwise/arithmetic/boolean ops, ternary expressions, and inter-function calls.
- **Optional Overflow Checking**: Pass `checked_overflow=True` (or `--checked-overflow`) to raise Python `OverflowError` on 64-bit integer overflow.
- **Warm Shared Cargo Target**: Reuses a single `CARGO_TARGET_DIR` and template `Cargo.lock` so PyO3 is compiled once and subsequent module builds stay fast and offline-capable.

---

## Quick Start

### Prerequisites
- Python **3.11+**
- Rust toolchain (`rustc` and `cargo` on `PATH`, Rust 2024 edition)

### Installation
```bash
pip install -e ".[dev]"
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
print(inspect_rust(count_primes))  # View the generated safe Rust + PyO3 code
```

### CLI Usage
```bash
# Inspect generated Rust + PyO3 without compiling
pyrs emit my_module.py

# Compile a typed Python file into a native .so/.pyd module
pyrs build my_module.py -o ./dist

# Build with checked integer overflow (raises OverflowError)
pyrs build my_module.py --checked-overflow

# Clear cached compiled modules (add --all to also clear the warm Cargo target dir)
pyrs clean-cache
```

---

## Testing & Benchmarks

Run the test suite (unit, golden codegen, and end-to-end tests):
```bash
pytest
```

Run the CPython vs. `py-rs` runtime, FFI boundary, and disk-cache benchmarks:
```bash
python benchmarks/bench_core.py
```

---

## Architecture

See [ARCHITECTURE.md](ARCHITECTURE.md) for the full compiler pipeline, HIR design, caching strategy, and repository layout.

---

## Roadmap

- **v0.1 (Current)**: Primitive types (`int`, `float`, `bool`, `str`, `None`), control flow, scalar functions, `@rust` decorator, `pyrs` CLI, shared Cargo cache, unit/golden/e2e test suite.
- **v0.2**: Collections (`list[T]` -> `Vec<T>`, `dict[K, V]` -> `HashMap<K, V>`, tuples) and slicing.
- **v0.3**: `@dataclass` structs lowered to `#[pyclass]` and `raise`/`try` error mapping to `PyResult`.
- **v0.4**: Zero-copy NumPy/buffer protocol support and distributable wheel export.
