# Roadmap state

Updated 2026-12-31, version 1.2.2. "Done" means compiled, tested against CPython on Python 3.12 to
3.14, and documented in [LANGUAGE.md](LANGUAGE.md).

| Wave | Scope | State | What is missing |
| :---: | :--- | :--- | :--- |
| 0, 1A | Workspace, bug fixes, containers and text methods | Done | |
| 1B | Values and syntax of everyday Python | Mostly done | Integers beyond 64 bits and `complex`; both stay on CPython. Shared mutable objects are refused instead of supported |
| 2 | Functions, closures, decorators, generators | Mostly done | `**kwargs`; functions and generators as stored values; own decorators only with `accelerate()` |
| 3 | Classes, inheritance, generics, `with`, `match`, exceptions | Mostly done | Metaclasses, `ExceptionGroup`, `__exit__` that stops an exception, `IntEnum`, `TypedDict` |
| 4 | Projects of several files | Partly done | `pyrs run`, standalone programs |
| 5 | Dynamic values (`Any`), inference without annotations | Not started | A function without annotations stays on CPython |
| 6 | `async`, threads | Not started | Compiled functions release the GIL, so Python threads run them in parallel; with NumPy arguments only if `nogil_arrays` is set |
| 7 | Standard library in Rust | Partly done | `re`, `json`, `datetime`, `decimal`, `struct`, `hashlib` and others |
| 8 | Files, network, databases | CPython only | `open()` and similar calls stay on CPython |
| 9 | Third-party libraries | NumPy only | NumPy arrays of more than two dimensions; every other library stays on CPython |
| 10 | Optimisation, incremental builds, conformance suite | Not started | SIMD, several cores, fewer copies at the Python boundary |

## Next, by use in real code

1. Objects of your own classes, and values of any type, at the boundary of a function with
   `accelerate()`, also from other files. Today such functions stay on CPython.
2. `re` with literal patterns and `json.dumps`.
3. Module variables that change (`global`).
4. Cheaper passing of large lists and dicts, which are copied on the way in. Dicts of which a function
   only asks for keys written in its source (`row["a"]`) are read just for these keys; others, such as
   `row[key]`, completely. `s[i]` in a loop is fast for variables, but not yet for fields
   (`self.text[i]`) or outside of a loop.
5. Loading prebuilt modules on machines without `rustc`.
6. An external security review of the build cache, which loads native code.
