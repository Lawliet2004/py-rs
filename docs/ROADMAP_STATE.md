# Roadmap state

Updated 2027-01-01, version 1.2.2. "Done" means compiled, tested against CPython on Python 3.12 to
3.14, and documented in [LANGUAGE.md](LANGUAGE.md).

| Wave | Scope | State | What is missing |
| :---: | :--- | :--- | :--- |
| 0, 1A | Workspace, bug fixes, containers and text methods | Done | |
| 1B | Values and syntax of everyday Python | Mostly done | Integers beyond 64 bits and `complex`; both stay on CPython. Shared mutable objects are refused instead of supported |
| 2 | Functions, closures, decorators, generators | Mostly done | `**kwargs`; functions and generators as stored values; own decorators only with `accelerate()` |
| 3 | Classes, inheritance, generics, `with`, `match`, exceptions | Mostly done | Metaclasses, `ExceptionGroup`, `__exit__` that stops an exception, `IntEnum`, `TypedDict` |
| 4 | Projects of several files | Partly done | `pyrs run`, standalone programs |
| 5 | Dynamic values (`Any`), inference without annotations | Partly done | `Any` values cross function boundaries and containers with identity preserved; unannotated functions stay on CPython |
| 6 | `async`, threads | Not started | Compiled functions release the GIL, so Python threads run them in parallel; with NumPy arguments only if `nogil_arrays` is set |
| 7 | Standard library in Rust | Partly done | `json.dumps` and literal-pattern `re` are compiled; `datetime`, `decimal`, `struct`, `hashlib` and others remain on CPython |
| 8 | Files, network, databases | CPython only | `open()` and similar calls stay on CPython |
| 9 | Third-party libraries | NumPy only | NumPy arrays of more than two dimensions; every other library stays on CPython |
| 10 | Optimisation, incremental builds, conformance suite | Partly done | `used_keys` partial dict reads, fast `s[i]` / `self.text[i]` indexing, prebuilt module loading without `rustc`, and cache integrity/permission hardening are in place; SIMD, multi-core, and zero-copy list/dict passing remain |

## Completed in this sweep

1. Objects of your own classes (same file and imported from other files) and opaque `Any` values at
   the boundary of `accelerate()` and `@rust`, preserving Python object identity and writing back
   mutated fields.
2. `json.dumps` and `re` (`search`, `match`, `fullmatch`, `findall`, `sub`, `split`, `Match`
   methods) with literal patterns and constant flags in pure safe Rust.
3. Mutable module-level variables (`global`) synced with the Python module at the boundary,
   including on user exceptions.
4. Fast `s[i]` indexing outside loops (`py_str_char`, zero `String` allocation) and in loops over
   string fields (`self.text[i]` via `py_str_row`).
5. Toolchain-independent prebuilt module loading (`PYRS_PREBUILT_DIR` / `prebuilt/` cache) on
   machines without `rustc`.
6. Build cache security hardening: `0o700` cache directories, symlink rejection, owner and
   world-writable permission checks, and SHA-256 integrity verification before loading native code.
   (An independent external third-party audit is still recommended before untrusted deployments.)
