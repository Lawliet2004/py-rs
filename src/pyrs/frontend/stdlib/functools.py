"""`functools.reduce`."""

from collections.abc import Callable


def reduce[T, A](function: Callable[[A, T], A], iterable: list[T], initial: A) -> A:
    value = initial
    for element in iterable:
        value = function(value, element)
    return value


def _reduce[T](function: Callable[[T, T], T], iterable: list[T]) -> T:
    if len(iterable) == 0:
        raise TypeError("reduce() of empty iterable with no initial value")
    value = iterable[0]
    for i in range(1, len(iterable)):
        value = function(value, iterable[i])
    return value
