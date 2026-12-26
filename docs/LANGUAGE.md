# py-rs v1.0 Language Reference

`py-rs` compiles a strict, statically typed subset of standard Python into safe Rust 2024 + PyO3 0.30 (`#![forbid(unsafe_code)]`).

**Core rule: compile error beats silent divergence.** Any construct whose Python semantics cannot be reproduced accurately in Rust is rejected at compile time with a caret diagnostic and hint.

---

## 1. Types & Lowering

| Python Type | Rust Core Type | PyO3 Boundary | Notes |
| :--- | :--- | :--- | :--- |
| `int` | `i64` | `i64` | 64-bit signed; larger results raise `OverflowError` (never swallowed by `except Exception`) |
| `float` | `f64` | `f64` | IEEE 754 double |
| `bool` | `bool` | `bool` | Checked before `int` in union extraction |
| `str` | `String` | `String` | Unicode-accurate indexing, slicing, `len()` |
| `None` | `()` | `()` | Return type only; use `T \| None` for nullable values |
| `list[T]` | `Vec<T>` | `Vec<T>` | Move-tracked; copy explicitly with `.copy()` |
| `set[T]` | `HashSet<T>` | `HashSet<T>` | Element type must be hashable (`int`, `bool`, `str`, hashable tuples) |
| `dict[K, V]` | `IndexMap<K, V>` | `IndexMap<K, V>` | Keeps insertion order; key type must be hashable |
| `tuple[T1, T2, ...]` | `(T1, T2, ...)` | `(T1, T2, ...)` | Fixed-size heterogeneous tuples; constant indexing & unpacking |
| `T \| None`, `Optional[T]` | `Option<T>` | `Option<T>` | Flow-sensitive narrowing via `is None` / `is not None` |
| `A \| B`, `Union[A, B]` | Generated `enum U_A_B` | `FromPyObject` / `IntoPyObject` | Flow-sensitive narrowing via `isinstance(x, T)` |
| `@dataclass class C` | `pub struct C` | `#[pyclass]` | Supports `frozen=True`, `order=True`, defaults, `default_factory`, methods, `@property`, `@staticmethod`, self-referential `Option<Box<C>>` |
| `NDArray[np.float64]`, `Array1[T]`, `Array2[T]` | `ndarray::ArrayView` / `ArrayViewMut` / `Array` | `PyReadonlyArray` / `PyReadwriteArray` / `PyArray` | Zero-copy; dtypes `float64`, `float32`, `int64`, `int32`, `bool`; dims 1 & 2 |

---

## 2. Move & Borrow Semantics

To prevent silent divergence between Python reference aliasing and Rust value ownership:

- Assigning a mutable container or non-frozen dataclass (`b = a`) **moves** `a`. Using `a` afterwards is a compile error with a hint to call `a.copy()`.
- Parameter modes (`&T`, `&mut T`, or owned `T`) are inferred automatically across the module call graph.
- Public functions cannot take `&mut` on Python `list`/`dict`/`set`/mutable dataclass parameters (since PyO3 copies Python containers across FFI). Return the new container, call `.copy()`, use a zero-copy NumPy array (`Array1`/`Array2`), or prefix an internal helper with `_`.

- Binding an element (`row = grid[0]`, a loop variable, `h = grid.copy()`) copies it. The compiler tracks such pairs and rejects code that changes one side in place and then reads the other.
- A `dict` or `set` may not change size while it is being iterated (CPython raises at run time; here it is a compile error).

---

## 3. Control Flow, Exceptions & Builtins

- **Control flow**: `if`/`elif`/`else`, `while ... else`, `for ... in range(...)` / `list` / `set` / `dict` / `d.items()` / `enumerate` / `zip` / `reversed` (all with optional `else:`), `break`, `continue`, `assert cond, msg`.
- **Exceptions**: `raise ValueError(...)`, bare `raise`, `try`/`except`/`else`/`finally`, tuple `except (A, B) as e:`, custom exception subclasses (`class ParseError(ValueError): pass`) exported via `pyo3::create_exception!`.
- **Comprehensions & f-strings**: list/set/dict comprehensions, generator reductions (`any`/`all`/`sum`), f-strings with width/precision/align/type specs and `!r`.
- **Builtins**: `len`, `int` (including string/base parsing), `float` (including string parsing), `str`, `bool`, `abs`, `min`, `max`, `sum`, `any`, `all`, `round` (banker's rounding), `divmod`, `pow` (2- and 3-arg), `sorted(key=lambda ..., reverse=...)`, `set`, `isinstance`.
- **Constants**: module-level `NAME: Final = <literal>` or `NAME: Final[T] = <literal>`.
- **GIL release**: compiled functions release the Python GIL via `py.detach(...)`, enabling parallel multi-threaded execution from Python.

- **Functions**: default values, keyword arguments, positional-only and keyword-only parameters; implicit `return None` for `T | None`.
- **Assignment**: starred and nested unpacking, element swaps, slice assignment and deletion, nested targets (`g[i][j] = v`, `d[k].append(v)`), `:=` where it is always evaluated.
- **`match`**: literals, `|`, captures, guards, `_`, and tuples matched against a tuple literal.
- **Inference**: `[]`, `{}` and `set()` get their element type from first use; `total = 0` becomes a float if floats are added to it.
- **Loop variables** keep their last value after the loop.

---

## 4. Explicitly Rejected Constructs

| Construct | Compile Error |
| :--- | :--- |
| Untyped parameters or returns | `Missing required type annotation` |
| `eval`, `exec`, `open`, `getattr`, `__import__`, etc. | `Call to '...' is forbidden in py-rs` |
| Use after move (`b = a; len(a)`) | `Use of moved value 'a'` (hint: `a.copy()`) |
| Mutating a public `list`/`dict` parameter | `Cannot mutate '...' parameter in public function` |
| Dataclass inheritance, metaclasses, `__slots__` | Rejected with composition hint |
| Un-narrowed union operations | `Operator ... is not supported for 'int \| str'` |
| Invalid f-string specs | `Unsupported f-string format spec` |
| Reading data after it changed through another name | `'g' may share data with 'h', which was changed in place` |

## 5. Known Differences from CPython

| Case | py-rs | CPython |
| :--- | :--- | :--- |
| Integers beyond 64 bits | `OverflowError` (or the Python function, with `fallback=True`) | Arbitrary precision |
| `int` passed or returned where `float` is declared | Converted to `float` | Stays `int` |
| `sum()` of an empty `list[float]` | `0.0` | `0` |
| `set` iteration order | Unspecified | Unspecified, but different |
| Title-casing digraphs such as `ǆ`, final sigma, letter-like numerals (`Ⅷ`) | Rust's Unicode rules | CPython's tables |
| `int()` of non-ASCII digits | `OverflowError` | Parsed |
| Containers passed to compiled code | Copied at the boundary | Shared |
