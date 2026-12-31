# py-rs Architecture

`py-rs` is a strict, statically typed Python-to-Rust compiler backed by [PyO3](https://pyo3.rs/) 0.30. It compiles typed Python functions and modules into native `.so`/`.pyd` extension modules and `abi3` wheels using safe Rust 2024 (`#![forbid(unsafe_code)]`), with automatic GIL release and content-addressed disk caching.

---

## 1. End-to-End Compilation Pipeline

```mermaid
flowchart TD
    A["Typed Python Source\n(@rust function or .py file)"] --> B["Frontend Parser\nsrc/pyrs/frontend/parser.py"]
    B --> P["Linking, Classes, Generators, Desugaring\nlinker.py, prepare.py, desugar.py"]
    P --> C["AST Validation, Static Typechecking\n& Definite-Assignment Pass\nsrc/pyrs/frontend/typecheck.py"]
    C --> D["Typed HIR (ModuleIR / FunctionIR)\nsrc/pyrs/ir.py"]
    D --> M["Moves, Borrowing & Sharing\nmoves.py, aliasing.py"]
    M --> E["Safe Rust 2024 + PyO3 0.30 Codegen\nsrc/pyrs/codegen/rust.py"]
    E --> F["Content-Addressed Cache Lookup\nsrc/pyrs/builder/cache.py"]
    F -->|Cache Hit| H["Dynamic Extension Loader\nsrc/pyrs/builder/loader.py"]
    F -->|Cache Miss| G["Cargo Builder (Shared Target Dir)\nsrc/pyrs/builder/cargo.py"]
    G --> H
    H --> I["Native Python Callable / Module\n(.so / .pyd)"]
```

---

## 2. Module Responsibilities

### Public API & CLI
- **`src/pyrs/decorator.py`**: Exposes the `@rust` decorator (with optional `checked_overflow`, `cache_dir`, `release`), `build_file()`, `transpile_source()`, `inspect_rust()`, and `get_artifact()`. Maintains an in-process artifact registry mapping compiled callables back to their generated Rust source, cache key, build timings, and original Python function.
- **`src/pyrs/cli.py`**: Implements the `pyrs` command-line tool with seven subcommands:
  - `pyrs check <file>` — validates and typechecks a typed Python file without invoking Cargo.
  - `pyrs build <file>` — compiles a typed Python file into a native `.so`/`.pyd` extension.
  - `pyrs emit <file>` — prints the generated safe Rust + PyO3 source without invoking Cargo.
  - `pyrs report <file>` — lists which functions compile and why the others stay on CPython.
  - `pyrs eject <file>` and `pyrs wheel <file>` — export a standalone maturin crate, or an `abi3` wheel.
  - `pyrs clean-cache` — clears cached module artifacts (and optionally the shared Cargo target directory with `--all`).
- **`src/pyrs/errors.py`**: Defines structured compiler and build errors (`PyrsError`, `PyrsCompileError`, `PyrsBuildError`) with filename, line/column offsets, Rust-style source-line caret (`^^^`) snippets, hints, and Cargo stdout/stderr diagnostics.

### Frontend (`src/pyrs/frontend/`)
- **`parser.py`**: Extracts Python source from files, strings, or live functions via `inspect.getsourcelines()`, strips decorators from `@rust`-decorated functions, normalizes indentation, and parses into `ast.Module` with accurate line offsets.
- **`desugar.py`**: Rewrites richer syntax (`match`, `:=`, starred unpacking, nested comprehensions, `%` and `.format`, loop variables read after the loop) into a small core before type checking.
- **`linker.py`**: Brings in the definitions that a file uses from other files of the project.
- **`prepare.py`**, **`families.py`**, **`generic_classes.py`**, **`plain_classes.py`**, **`generators.py`**: Turn base classes, generic classes, plain classes and generators into forms that the type checker knows.
- **`function_values.py`**, **`library.py`** and **`stdlib/*.py`**: Functions as arguments, and the parts of the standard library that are written in Python and compiled once for each type they are used with.
- **`arrays.py`**, **`bytes.py`**: Operations on NumPy arrays and on `bytes`. Their Rust side is `_runtime/arrays.rs` and `_runtime/bytes.rs`, included only where it is used.
- **`moves.py`**, **`lift.py`**, **`updating.py`**, **`places.py`**, **`cursors.py`**, **`in_place.py`**, **`effects.py`**: Decide what is borrowed, moved, copied or changed in place, for example for trees and for arguments that Python sees changing.
- **`aliasing.py`**: Flow-sensitive check that rejects programs whose result depends on two names sharing one mutable object.
- **`typecheck.py`**: Performs strict static analysis and lowers validated AST into Typed HIR:
  - **Type System**: Algebraic `PyrsType` supporting primitives (`int` -> `i64`, `float` -> `f64`, `bool` -> `bool`, `str` -> `String`, `None` -> `()`) and generic containers (`list[T]` -> `Vec<T>`, `tuple[...]` -> Rust tuple, `dict[K, V]` -> `PyDictMap<K, V>`, an `IndexMap` with the `foldhash` hasher, with hashable-key validation). All function parameters and return types must be explicitly annotated.
  - **Safety Restrictions**: Rejects dynamic/unsafe calls (`eval`, `exec`, `compile`, `open`, `__import__`, `globals`, `locals`, `getattr`, `setattr`, `delattr`, `input`) and reserved Rust identifiers (`self`, `Self`, `super`, `crate`).
  - **Definite Assignment & Mutability**: Tracks variable initialization across branches, hoists branch-initialized declarations (`DeclLocalStmt`), and infers `is_mut` for locals and parameters (including mutating list/dict operations like `append`, `pop`, and index assignment) so generated Rust compiles cleanly with `-D warnings`.
  - **Semantics**: Validates arithmetic, bitwise, boolean, membership (`in`/`not in`), chained comparisons, ternary (`IfExp`), `if`/`elif`/`else`, `while`, `for ... in range(...)`, `for x in xs`, `for k, v in d.items()`, tuple unpacking, core `math` functions/constants, `str` methods, and inter-function calls within a module.

### Typed Intermediate Representation (`src/pyrs/ir.py`)
Defines immutable (`frozen=True`) dataclasses for the HIR:
- **Module & Functions**: `ModuleIR`, `FunctionIR`, `ParamIR`, `Type`.
- **Statements**: `DeclLocalStmt`, `AssignStmt`, `AugAssignStmt`, `IfStmt`, `WhileStmt`, `ForRangeStmt`, `ReturnStmt`, `BreakStmt`, `ContinueStmt`, `PassStmt`, `ExprStmt`.
- **Expressions**: `ConstExpr`, `VarExpr`, `UnaryOpExpr`, `BinOpExpr`, `BoolOpExpr`, `CompareExpr`, `IfExpExpr`, `CallExpr`.

### Code Generation (`src/pyrs/codegen/rust.py`)
`codegen/runtime_source.py` slices helpers out of `pyrs_rt/src/lib.rs` for self-contained output (`emit`, `eject`, `wheel`), so there is a single definition of every helper.

Lowers `ModuleIR` into self-contained, idiomatic Rust 2024 + PyO3 0.30 code:
- Emits safe Rust without `unsafe` blocks.
- Escapes Rust keywords safely and maps Python semantics (e.g., floor division, Python-style modulo, chained comparisons, negative `range` steps, optional checked integer overflow via `checked_overflow=True` raising `OverflowError`).
- Leaves out checks that cannot fail, and does the others once where possible, without `unsafe`:
  - `ranges.py` works out which values integers can have; `i + 1` of a loop counter needs no check for overflow.
  - `row_loops.py` checks the positions of `xs[i]`, `rows[k][i + 1]` or `text[i]` once before an inner loop. If all exist, a loop without checks runs, which the CPU can often do several steps at a time; otherwise the ordinary loop runs and raises where Python does.
  - Recursive functions look at the stack only in calls that go on to call something.
- Reads only the keys that a function names, if that is all it does with a `dict[str, ...]` or `list[dict[str, ...]]` argument (`used_keys.py`). As in CPython, what the other keys hold does not matter.
- Hashes keys of dicts with `foldhash`, which has a new random seed in each process. Unlike SipHash it does not promise to withstand somebody who picks keys to collide, as in a public web service.
- Wraps exported functions with `#[pyfunction]` and registers them in a `#[pymodule]` entry point.

### Build, Caching & Loading (`src/pyrs/builder/` & `src/pyrs/_runtime/`)
- **`cache.py`**: Computes a deterministic SHA-256 cache key from:
  - Compiler version (`COMPILER_VERSION`)
  - Active `rustc --version`
  - Python ABI tag (`sys.implementation.cache_tag`)
  - OS platform and CPU architecture
  - Build profile (`release` / `debug`)
  - `checked_overflow` flag
  - Normalized Python AST (`ast.dump(module_ast, include_attributes=False)`)
  - Cache location resolves via `PYRS_CACHE_DIR`, `<repo>/.pyrs_cache`, or `~/.cache/pyrs`.
- **`cargo.py` & `_runtime/pyrs_template/`**:
  - Generates a minimal `cdylib` crate (`Cargo.toml` + `src/lib.rs`) inside `.pyrs_cache/modules/<cache_key>/`.
  - Copies and rewrites `_runtime/pyrs_template/Cargo.lock` so Cargo can build offline (`--offline`) when the crate cache is warm, falling back to online resolution only if needed.
  - Shares a single `CARGO_TARGET_DIR` (`.pyrs_cache/target`) across all generated crates so PyO3 and its dependencies are compiled once and reused across subsequent builds.
  - Writes compiled shared libraries atomically (`os.replace`) to prevent partial reads.
- **`loader.py`**: Dynamically loads compiled `.so`/`.pyd` artifacts using `importlib.machinery.ExtensionFileLoader` and caches loaded module objects in memory.

---

## 3. Repository Layout

```text
py-rs/
├── pyproject.toml              # Package metadata, CLI entry point, pytest & ruff config
├── src/pyrs/
│   ├── cli.py, decorator.py    # The `pyrs` command and `@rust`
│   ├── hybrid.py               # `accelerate()`, `report` and the CPython fallback
│   ├── ir.py                   # Typed HIR definitions
│   ├── frontend/               # Parsing, rewriting, type checking, moves and sharing
│   │   └── stdlib/             # Library functions in Python, compiled on use
│   ├── codegen/                # Rust 2024 + PyO3 emitter
│   ├── builder/                # Cache, Cargo builds, loader, crates and wheels
│   └── _runtime/               # `pyrs_rt` crate, array and bytes modules, build template
├── tests/
│   ├── unit/                   # Type checker tests; `refused/` holds programs that must not compile
│   ├── golden/                 # Snapshots of generated Rust
│   ├── e2e/                    # Programs run by CPython and compiled, with equal results
│   └── fuzz/                   # Random programs, compared with CPython
└── benchmarks/                 # CPython and NumPy against py-rs
```

---

## 4. Architecture Highlights

- **Pure Core + Thin Boundary**: `core_impl` uses PyO3 only to call Python (`print`, `random`, some NumPy functions) and enforces `#![forbid(unsafe_code)]`; `#[pymodule]` handles `#[pyclass]` wrappers, `FromPyObject`/`IntoPyObject` unions, zero-copy `rust-numpy` views, `py.detach` GIL release, and `CoreError` -> `PyErr` mapping.
- **Safe Limits**: `py_check_memory` turns allocations that cannot work into `MemoryError`, `py_check_recursion` compares the stack pointer with the real end of the thread's stack (from the `stacker` crate), and long loops call `py_check_signals` every 4096 steps. Loops that end with a container, or index one with their own variable, skip that (`_may_run_long` in `codegen/rust.py`).
- **NumPy Borrows Keep the GIL**: functions that borrow arrays run without `py.detach`, unless `nogil_arrays` is set.
- **Flow-Sensitive Move & Borrow Analysis (`src/pyrs/frontend/moves.py`)**: Infers `BORROW` (`&T`), `BORROW_MUT` (`&mut T`), and `OWNED` (`T`) parameter modes across the module call graph and rejects use-after-move and silent boundary container mutations.
- **Labeled-Block Exception Lowering**: `try`/`except`/`else`/`finally` compiles to labeled Rust blocks with an error-sink stack so `return`/`break`/`continue` work natively without closures.
- **Distribution (`src/pyrs/builder/packaging.py`, `src/pyrs/stubs.py`)**: `pyrs eject` and `pyrs wheel` emit maturin-ready PyO3 crates with `.pyi` typing stubs and `abi3-py311` wheels.
