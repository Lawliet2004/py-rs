# py-rs language reference

`py-rs` compiles statically typed Python into safe Rust 2024 + PyO3 0.30 (`#![forbid(unsafe_code)]`).

**Core rule: a compile error beats a silent difference.** What cannot give CPython's result is
refused while compiling, with the place in the source and usually a hint. `pyrs.accelerate()` and
`@rust(fallback=True)` leave refused functions on CPython, so the program still runs. They also call
the Python function when an argument does not fit exactly: an `int` for a `float`, a `defaultdict`
for a `dict`, a number beyond 64 bits.

`pyrs.accelerate()` leaves your classes as Python classes, while still compiling functions that take,
mutate, or return their instances (including classes imported from other files). Python keeps exact
object identity, and fields modified by compiled code are written back. `pyrs build FILE` compiles
the classes of the file as well.

---

## 1. Types

| Python type | Rust type | Notes |
| :--- | :--- | :--- |
| `int` | `i64` | A result beyond 64 bits raises `OverflowError`, which `except Exception` never hides; with a fallback, Python repeats the call |
| `float`, `bool`, `None` | `f64`, `bool`, `()` | |
| `str` | `String` | Indexes, slices and `len()` count characters |
| `bytes`, `bytearray` | `Vec<i64>` | Indexing, slices, `in`, `hex`, `decode`/`encode` (UTF-8), `find`, `split`, `join`, `replace`, `strip`, `int.from_bytes`, `to_bytes`; a `bytearray` argument cannot be changed in place |
| `list[T]` | `Vec<T>` | |
| `dict[K, V]` | `IndexMap<K, V>` | Keeps insertion order |
| `set[T]`, `frozenset[T]` | `SetTable<T>`, `FrozenSet<T>` | A `frozenset` can be a key |
| `tuple[A, B]`, `tuple[T, ...]` | `(A, B)`, `Vec<T>` | |
| `T \| None`, `A \| B` | `Option<T>`, an `enum` | Narrowed by `is None`, `isinstance`, `match` and truth |
| `Any` | `PyVal` | Opaque Python object passed through with identity (`is` / `is None`), usable in containers and class fields |
| `collections.deque` | `VecDeque<T>` | Only inside of functions and in attributes; `maxlen=` for variables that are not passed on |
| classes, dataclasses, `NamedTuple`, `Enum` | `struct` + `#[pyclass]` | See section 3 |
| `Array1[T]`, `Array2[T]`, `NDArray[np.float64]` | `ndarray` views | Not copied; see section 5. `NDArray[...]` means one dimension |

Parameters and results need annotations. Types of variables follow from what is assigned to them,
also for `[]`, `{}` and `set()`, which take their type from their first use.

## 2. Functions

- Default values, keyword, positional-only and keyword-only parameters, `*args`.
- Nested functions, closures, `nonlocal`, lambdas, and functions as arguments of *private*
  functions (`Callable[[int], int]`). A function cannot be stored, returned or come from Python.
- Generators (`yield`, `yield from`) and generator methods; they can be used in loops and by
  functions that read an iterable, not kept as objects.
- `functools.cache` and `lru_cache`, `@staticmethod`, `@classmethod`, `@property`.
- Generic functions, `def f[T](xs: list[T]) -> T` or with `TypeVar`, one copy for each use.
- Calls to functions of other files of the project, which are compiled along.

## 3. Classes

- Plain classes, `@dataclass` (`frozen`, `order`, defaults, `field(default_factory=...)`,
  `__post_init__`), `NamedTuple`, `Enum`, generic classes.
- `NamedTuple` objects can be unpacked, indexed with a number, compared, `_replace`d and turned into
  a dict with `_asdict`. From Python, `isinstance(p, tuple)` is `False` and `p + (1,)` is an error.
- Inheritance, `super()`, abstract base classes and `Protocol`. A base class can be used as a type:
  `list[Shape]` may hold every subclass that the file knows.
- Operators and protocols: `__add__`, `__eq__`, `__lt__`, `__getitem__`, `__setitem__`, `__iter__`,
  `__contains__`, `__len__`, `__str__`, `__call__`, `__enter__`/`__exit__` and so on.
- Trees and linked lists through fields such as `left: "Node | None"`, with in-place updates.
- `sorted`, `min`, `max` and `sort` use `__lt__`, or the fields with `order=True`. Compiled code
  compares objects only if all fields have an order, so not with `None`, sets, dicts or unions.
- `dataclasses.replace`, `asdict`, `astuple`; `copy.copy`, `copy.deepcopy`.

## 4. Statements and the standard library

`if`, `while`, `for` (with `else`), `with`, `match` (literals, captures, guards, classes, sequences,
`|`), `try`/`except`/`else`/`finally`, `raise ... from`, own exceptions, `assert`, `del`, `:=`,
starred assignment, slice assignment, comprehensions, f-strings, `%` and `.format`, `print`.

| Module | Supported |
| :--- | :--- |
| `math` | All of it except `sumprod`; a few rare functions run in Python |
| `collections` | `deque`, `defaultdict`, `Counter` |
| `itertools` | `accumulate`, `chain`, `count`, `groupby`, `islice`, `pairwise`, `repeat`; `combinations`, `permutations` and `combinations_with_replacement` of 2 or 3; `product` of 2 or 3 |
| `functools`, `operator`, `bisect`, `heapq` | `reduce`, `cache`, `lru_cache`; the usual operators; all functions, `nlargest`/`nsmallest` with `key=` |
| `string`, `sys` | The constants of `string`, `sys.maxsize` |
| `json` | `json.dumps()` (`ensure_ascii`, `sort_keys`, `separators`) |
| `re` | `search`, `match`, `fullmatch`, `findall`, `sub`, `split` with literal patterns and constant flags (`IGNORECASE`, `MULTILINE`, `DOTALL`, `ASCII`), plus `Match.group/start/end/span` |
| `random`, `time`, `statistics` | Run in Python: the same numbers for the same seed, but not faster. `statistics` needs floats for averages |

Other modules can be imported. Only a function that uses them stays on CPython.

## 5. NumPy

For `float64`, `float32`, `int64`, `int32` and `bool` arrays with one or two dimensions, results are
the same as NumPy's to the last bit.

- **Compiled**: arithmetic, comparisons, `&`, `|`, `~`, slices (`a[1:-1]`, `a[i]`, `a[:, j]`), masks,
  index arrays, stores into all of these, `+=` and the like, `.T`, loops over elements and rows,
  `zeros`, `ones`, `empty`, `full`, `array`, `arange`, `zeros_like`, `ones_like`, `where`, `minimum`,
  `maximum`, `abs`, `sqrt`, `floor`, `ceil`, `trunc`, `square`, `sign`, `isnan`, `isinf`, `isfinite`,
  and `sum`, `mean`, `min`, `max`, `argmin`, `argmax`, `any`, `all`, `std`, `var` of a whole array.
- **Computed by NumPy itself**, called from compiled code: `exp`, `log`, the trigonometric and
  hyperbolic functions, `a ** b` of two arrays, `linspace`, `clip`, `prod`, `cumsum`, `cumprod`,
  `diff`, `dot`, `@`, `matmul`, `inner`, `outer`, `cross`, reductions
  along an axis, `sort`, `argsort`, `unique`, `searchsorted`, `median`, `percentile`, `quantile`,
  `bincount`, `convolve`, `interp`, `repeat`, `roll`, `tile`, `tril`, `triu`, `eye`, `concatenate`,
  `stack`, `hstack`, `vstack`, `column_stack`, `allclose`, `array_equal`, and `norm`, `det`, `inv`
  and `solve` of `np.linalg`.

A function that takes arrays holds the GIL while it runs, because another Python thread could change
an array that compiled code is reading. `@rust(nogil_arrays=True)`,
`pyrs.accelerate(nogil_arrays=True)` and `--nogil-arrays` let such functions run in parallel; then no
other thread may touch the arrays meanwhile. All other functions always release the GIL.

Limits: no warnings such as `RuntimeWarning: divide by zero`; a single element is a Python number, so
`a[0] / 0` raises and `a[0] + 1` can overflow; a `float32` array with a number of unknown type is
refused; a part of a 2-D array with more than 8192 elements cannot be summed (a limit error, or
Python with a fallback); a part kept in a variable cannot be changed through that variable, returned
or given to `dot` without `.copy()`.

## 6. Values are copies

Compiled code keeps separate copies where Python shares one object. The compiler follows which
variables, elements and attributes would be the same object, and refuses a program whose result
depends on it:

- `b = a; b.append(1); print(a)` is refused, with the hint to copy or to read `b`.
- A function whose name starts with `_` may change its arguments. A public function may change NumPy
  arrays, a `list`, `dict` or `set` of numbers, text or tuples of them, and the rows of a
  `list[list[...]]`; Python sees the change. Other arguments cannot be changed.
- An object that occurs twice in a returned value comes back as two equal objects.
- Containers given to compiled code are copied; NumPy arrays are not.

## 7. Refused

| Construct | Instead |
| :--- | :--- |
| Missing annotations, `Any`, `**kwargs`, `async`, metaclasses | Leave the function on CPython |
| `open`, `eval`, `exec`, `getattr`, `globals` and other access to the interpreter | |
| `global` variables that change | Pass the value, or keep it in a class |
| `complex`, `Decimal`, `TypedDict`, `re`, `json` | |
| Changing a `dict` or `set` while a loop goes through it | Collect the changes first |

## 8. Known differences

| Case | py-rs | CPython |
| :--- | :--- | :--- |
| Integers beyond 64 bits | `OverflowError`, or the Python function with a fallback | Any size |
| `int` where a `float` is declared or possible: `return 0` in a function `-> float`, `max(x, 0)`, `eps: float = 1` | Becomes a `float`. `accelerate()` and `fallback=True` leave such a function to CPython; `pyrs report` says which number to write as `0.0` | Stays an `int` |
| A negative power of an `int`, `2 ** -1` | `OverflowError`, or the Python function with a fallback | A `float` |
| Sorting numbers with NaN | `OverflowError`, or the Python function with a fallback | An order that depends on its algorithm |
| NaN in `x in xs`, `xs.count(x)`, `xs == ys` | Never equal | Equal if it is the same object |
| Ctrl-C and other exceptions from signal handlers | Leave compiled code within about 0.1 s; `finally` runs, `except` does not see them | `except` can catch them |
| No memory left while a list, dict or text grows step by step | Ends the process. One operation that asks for too much, such as `[0] * n`, raises `MemoryError` | `MemoryError` |
| `sum()` of no floats, `math.prod([])` of floats | `0.0`, `1.0`; the Python function with a fallback | `0`, `1` |
| Order of a `set` of numbers, or of tuples of them | The same, except in rare cases: numbers that share a slot of the table in a literal such as `{1, 9, 17}`, or after Python code removed elements from a set that compiled code then changes | Follows from the values |
| Order of a `set` with text | Different on each run | Different on each run |
| Case of digraphs such as `ǆ`, the final sigma, letters added after Unicode 15 | Rust's tables | CPython's tables |
| `int()` of digits outside ASCII | `OverflowError` | Read |
| `enum_function() is Color.RED`, called from Python | `False`; use `==` | `True` |
| Python's own errors about a compiled object | `unhashable type: 'module.Point'` | `unhashable type: 'Point'` |
| `raise X from error` | Raises `X` without its cause | Keeps the cause |
| `cache_info()`, and functions replaced after `accelerate()` | Own counts; not noticed | |
| A compiled object that Python iterates over | Takes all values when the loop starts | One at a time |
| `__exit__` | Cannot look at or stop an exception | Can do both |
