"""functools caches keep working, including their attributes, when functions are compiled."""

import functools
from functools import partial

import pyrs


@functools.cache
def fib(n: int) -> int:
    return n if n < 2 else fib(n - 1) + fib(n - 2)


@functools.cache
def shown(n: int) -> int:
    print("shown", n)
    return n


@functools.cache
def cleared(n: int) -> int:
    return n


def use(n: int) -> int:
    return fib(n) + shown(n) + shown(n)


def reset() -> None:
    cleared.cache_clear()


double = partial(pow, 2)
report = pyrs.accelerate()
# compiled: fib shown use
print(fib(50), fib(100), use(3), use(3), shown(3), type(fib).__name__, cleared(4), double(5))
reset()
print(cleared.cache_info())
