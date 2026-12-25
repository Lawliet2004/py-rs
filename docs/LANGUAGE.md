# py-rs v1.0 Language Reference

`py-rs` compiles a strict, statically typed subset of standard Python into safe Rust 2024 + PyO3 0.30 (`#![forbid(unsafe_code)]`).

**Core rule: compile error beats silent divergence.** Any construct whose Python semantics cannot be reproduced accurately in Rust is rejected at compile time with a caret diagnostic and hint.

---

## 1. Types & Lowering

| Python Type | Rust Core Type | PyO3 Boundary | Notes |
| :--- | :--- | :--- | :--- |
| `int` | `i64` | `i64` | 64-bit signed; pass `--checked-overflow` for `OverflowError` |
| `float` | `f64` | `f64` | IEEE 754 double |
| `bool` | `bool` | `bool` | Checked before `int` in union extraction |
| `str` | `String` | `String` | Unicode-accurate indexing, slicing, `len()` |
| `None` | `()` | `()` | Return type only; use `T \| None` for nullable values |
| `list[T]` | `Vec<T>` | `Vec<T>` | Move-tracked; copy explicitly with `.copy()` |
| `set[T]` | `HashSet<T>` | `HashSet<T>` | Element type must be hashable (`int`, `bool`, `str`, hashable tuples) |
| `dict[K, V]` | `HashMap<K, V>` | `HashMap<K, V>` | Key type must be hashable |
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

---

## 3. Control Flow, Exceptions & Builtins

- **Control flow**: `if`/`elif`/`else`, `while ... else`, `for ... in range(...)` / `list` / `set` / `dict` / `d.items()` / `enumerate` / `zip` / `reversed` (all with optional `else:`), `break`, `continue`, `assert cond, msg`.
- **Exceptions**: `raise ValueError(...)`, bare `raise`, `try`/`except`/`else`/`finally`, tuple `except (A, B) as e:`, custom exception subclasses (`class ParseError(ValueError): pass`) exported via `pyo3::create_exception!`.
- **Comprehensions & f-strings**: list/set/dict comprehensions, generator reductions (`any`/`all`/`sum`), f-strings with width/precision/align/type specs and `!r`.
- **Builtins**: `len`, `int` (including string/base parsing), `float` (including string parsing), `str`, `bool`, `abs`, `min`, `max`, `sum`, `any`, `all`, `round` (banker's rounding), `divmod`, `pow` (2- and 3-arg), `sorted(key=lambda ..., reverse=...)`, `set`, `isinstance`.
- **Constants**: module-level `NAME: Final = <literal>` or `NAME: Final[T] = <literal>`.
- **GIL release**: compiled functions release the Python GIL via `py.detach(...)`, enabling parallel multi-threaded execution from Python.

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
| Dynamic/unsupported f-string specs | `Unsupported f-string format spec` |
