# `py-rs` v2.0+ Roadmap State

- **Active Branch**: `feat/v2-full-python`
- **Last Verified Checkpoint**: Wave 1A complete (126/126 pytest, 5/5 cargo test, 0 clippy/ruff warnings)
- **Architecture**: Option 1 — Hybrid Dual-Tier (Tier 1 Native Static Rust + Tier 2 PyO3 `Py<PyAny>` Interop + Feature-Gated Native Rust Stdlib Crates)
- **Compatibility Default**: Preserve `--strict` (v1.1.0 zero-overhead mode) while adding `--compat=full` (shared aliasing, `PyInt` arbitrary precision, gradual/Tier-2 fallback) so all existing tests remain green.

## Wave Status

| Wave | Scope | Status | Commit | Notes |
| :---: | :--- | :---: | :---: | :--- |
| **0** | Baseline commit, bugfixes, modular refactor, `runtime/` Cargo workspace | DONE | `044e9a0` | 125/125 pytest, 3/3 cargo test, 0 clippy/ruff warnings, benchmarks up to 606.6x |
| **1A** | 3-arg slicing, Unicode `str.splitlines`/`repr`/`isdigit`, builtins (`ord`/`chr`/`hex`/`oct`/`bin`/`repr`/0-arg ctors/`min`/`max` str), container ops (`+`/`*`/`\|`/`^`), `list.remove`, `set` algebra, `int.bit_length`/`bit_count`, `float.is_integer`, `del xs[i]`/`d[k]`, chained assign, `typing.List`/`Dict`/`Set`/`Tuple` | DONE | `feat(wave-1a)` | 126/126 pytest, 5/5 cargo test, 0 clippy/ruff warnings |
| **1B** | `PyInt` (`i64`+`BigInt`), `complex`, `bytes`/`bytearray`/`frozenset`, `IndexMap` ordered `dict`, `--compat=full` shared-aliasing containers (`Rc<RefCell>`/`Arc<RwLock>`), walrus `:=`, value-returning `and`/`or`, starred unpacking, slice assignment, full format mini-language, `print`/`format`/`hash`, `self.xs.append()` | PENDING | — | Next milestone (adds `num-bigint`, `num-complex`, `indexmap` workspace deps) |
| **2** | Functions (defaults, posonly/kwonly, `*args`/`**kwargs`), closures, decorators, iterators, `yield` FSM generators | PENDING | — | |
| **3** | Full OOP, inheritance (C3 MRO), generics, `with`, `match`/`case`, rich exceptions & `ExceptionGroup` | PENDING | — | |
| **4** | Multi-module/package compilation, `if __name__ == "__main__"`, standalone binaries (`--bin`/`--standalone`), `pyrs run` | PENDING | — | |
| **5** | Tier-2 dynamic object model (`PyVal`/`Any`), gradual inference, CPython/PyO3 interop bridge | PENDING | — | |
| **6** | Async/await (`tokio`, `pyo3-async-runtimes`), `threading`/`concurrent.futures` GIL-free parallelism | PENDING | — | |
| **7** | Stdlib Tier-A native Rust crates (`pyrs_std`) | PENDING | — | |
| **8** | Stdlib Tier-B system/IO/net/DB + Tier-C CPython fallback | PENDING | — | |
| **9** | Third-party ecosystem accelerators & plugin registry (`pyrs_ext`) | PENDING | — | |
| **10** | Escape/alias optimization, bounds-check hoisting, incremental builds, CPython conformance suite | PENDING | — | |

## Hardening Pass (2026-12-26, uncommitted)

Done from the waves above: ordered `dict`, `:=`, value-returning `and`/`or`, starred unpacking, slice assignment, the format mini-language, `self.xs.append()` (1B); defaults, positional-only and keyword-only parameters (2); `match` subset (3); `if __name__ == "__main__"` ignored (4); per-function CPython fallback (part of 5 and 8).

### Remaining for production, in priority order

1. **Commit, CI and release**: no CI exists. Needs Linux, macOS and Windows on every supported Python version; only Linux x86_64 with Python 3.12 has been tested.
2. **Coverage of real code**: only 84 of 10,788 top-level functions in the standard library and installed packages compile unchanged. About 65% use a module, class, global or function that stays in Python, 12% lack annotations and 11% are decorated. Needs calls from compiled code back into Python, support for classes, and type inference.
3. **Dataclasses in `accelerate()`**: functions using classes stay in Python, because a compiled class is a different type.
4. **Missing language features**: `bytes`, big integers, `print`, nested functions and closures, generators, `*args`/`**kwargs`, `with`, inheritance, async.
5. **NumPy**: arrays beyond 2 dimensions, slicing, broadcasting and reductions such as `.sum()`.
6. **Speed**: boundary copies of large lists, bounds checks in hot loops, one heap string per character in string loops, dict hashing, multi-core loops and SIMD.
7. **Multi-file packages**: each file is compiled on its own.
8. **Assurance**: longer fuzzing, an external security review of the build cache (it loads native code), and use in a real project.

## Test Counts (Cumulative)

| Suite | Count | Status |
| :--- | :---: | :---: |
| `tests/unit` | 85 | PASS |
| `tests/golden` | 3 | PASS |
| `tests/e2e` | 434 | PASS |
| `tests/fuzz` | 7 | PASS |
| `tests/conformance` | 0 | — |
| `_runtime/` `cargo test` | 6 | PASS |
| **Total** | **535** | **PASS** |

## Latest Benchmarks (`benchmarks/suite/run.py`, Wave 0)

| Benchmark | Baseline (ms) | py-rs (ms) | Speedup |
| :--- | ---: | ---: | ---: |
| `count_primes(100_000)` | 59.15 | 2.07 | 28.5x |
| `nbody(@dataclass, 20k)` | 66.00 | 0.76 | 86.6x |
| `word_frequency(dict/str)` | 3.11 | 0.99 | 3.1x |
| `tokenizer(union/exc)` | 6.17 | 2.11 | 2.9x |
| `mandelbrot(160x160 np)` | 45.54 | 1.10 | 41.4x |
| `conv3x3(200x200 vs py)` | 40.24 | 0.07 | 606.6x |
| `conv3x3(200x200 vs np)` | 0.20 | 0.07 | 3.0x |
