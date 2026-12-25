# `py-rs` v2.0+ Roadmap State

- **Active Branch**: `feat/v2-full-python`
- **Last Verified Checkpoint**: Wave 0 complete (see `git log -1` for commit SHA)
- **Architecture**: Option 1 — Hybrid Dual-Tier (Tier 1 Native Static Rust + Tier 2 PyO3 `Py<PyAny>` Interop + Feature-Gated Native Rust Stdlib Crates)
- **Compatibility Default**: Preserve `--strict` (v1.1.0 zero-overhead mode) while introducing `--compat=full` (shared aliasing, `PyInt` arbitrary precision, gradual/Tier-2 fallback) so all existing tests remain green.

## Wave Status

| Wave | Scope | Status | Commit | Notes |
| :---: | :--- | :---: | :---: | :--- |
| **0** | Baseline commit, bugfixes, modular refactor, `runtime/` Cargo workspace | DONE | `feat(wave-0)` | 125/125 pytest, 3/3 cargo test, 0 clippy/ruff warnings, benchmarks up to 606.6x |
| **1** | Primitives, `PyInt` (`i64`+`BigInt`), `IndexMap` dict, containers, expressions, builtins, `str` & f-strings | IN_PROGRESS | — | Starting `pyrs_rt_core` + `pyrs_rt_obj` workspace crates |
| **2** | Functions (defaults, posonly/kwonly, `*args`/`**kwargs`), closures, decorators, iterators, `yield` FSM generators | PENDING | — | |
| **3** | Full OOP, inheritance (C3 MRO), generics, `with`, `match`/`case`, rich exceptions & `ExceptionGroup` | PENDING | — | |
| **4** | Multi-module/package compilation, `if __name__ == "__main__"`, standalone binaries (`--bin`/`--standalone`), `pyrs run` | PENDING | — | |
| **5** | Tier-2 dynamic object model (`PyVal`/`Any`), gradual inference, CPython/PyO3 interop bridge | PENDING | — | |
| **6** | Async/await (`tokio`, `pyo3-async-runtimes`), `threading`/`concurrent.futures` GIL-free parallelism | PENDING | — | |
| **7** | Stdlib Tier-A native Rust crates (`pyrs_std`) | PENDING | — | |
| **8** | Stdlib Tier-B system/IO/net/DB + Tier-C CPython fallback | PENDING | — | |
| **9** | Third-party ecosystem accelerators & plugin registry (`pyrs_ext`) | PENDING | — | |
| **10** | Escape/alias optimization, bounds-check hoisting, incremental builds, CPython conformance suite | PENDING | — | |

## Test Counts (Cumulative)

| Suite | Count | Status |
| :--- | :---: | :---: |
| `tests/unit` | 72 | PASS |
| `tests/golden` | 3 | PASS |
| `tests/e2e` | 43 | PASS |
| `tests/fuzz` | 7 | PASS |
| `tests/conformance` | 0 | — |
| `runtime/` `cargo test` | 3 | PASS |
| **Total** | **128** | **PASS** |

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

## Remaining Deferred Items from Wave 0
- `self.xs.append(...)` / `self.xs[0] = v` field-container mutation (scheduled with Wave 1 container/field lowering).
- `orelse` inside `try ... except ... else` currently executes inside `'try_label` so errors inside `else` could be caught by its own `except`; fix when touching `stmts.py` in Wave 1/3.
