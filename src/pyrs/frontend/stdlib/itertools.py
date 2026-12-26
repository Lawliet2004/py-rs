"""Finite iterators of CPython's `itertools`, built as lists.

A tuple has a fixed length in compiled code, so functions that make tuples exist once per length;
`calls.py` picks the variant from the number of arguments or a literal length.
"""


def accumulate[T](items: list[T]) -> list[T]:
    out: list[T] = []
    for x in items:
        out.append(out[-1] + x if out else x)
    return out


def pairwise[T](items: list[T]) -> list[tuple[T, T]]:
    return [(items[i], items[i + 1]) for i in range(len(items) - 1)]


def repeat[T](item: T, times: int) -> list[T]:
    return [item for _ in range(times)]


def islice[T](items: list[T], stop: int) -> list[T]:
    if stop < 0:
        raise ValueError(
            "Stop argument for islice() must be None or an integer: 0 <= x <= sys.maxsize."
        )
    return items[:stop]


def _chain2[T](a: list[T], b: list[T]) -> list[T]:
    return [x for part in (a, b) for x in part]


def _flatten[T](parts: list[list[T]]) -> list[T]:
    return [x for part in parts for x in part]


def _product2[A, B](a: list[A], b: list[B]) -> list[tuple[A, B]]:
    return [(x, y) for x in a for y in b]


def _product3[A, B, C](a: list[A], b: list[B], c: list[C]) -> list[tuple[A, B, C]]:
    return [(x, y, z) for x in a for y in b for z in c]


def _combinations2[T](items: list[T]) -> list[tuple[T, T]]:
    n = len(items)
    return [(items[i], items[j]) for i in range(n) for j in range(i + 1, n)]


def _combinations3[T](items: list[T]) -> list[tuple[T, T, T]]:
    n = len(items)
    return [
        (items[i], items[j], items[k])
        for i in range(n)
        for j in range(i + 1, n)
        for k in range(j + 1, n)
    ]


def _combinations_with_replacement2[T](items: list[T]) -> list[tuple[T, T]]:
    n = len(items)
    return [(items[i], items[j]) for i in range(n) for j in range(i, n)]


def _permutations2[T](items: list[T]) -> list[tuple[T, T]]:
    n = len(items)
    return [(items[i], items[j]) for i in range(n) for j in range(n) if i != j]


def _permutations3[T](items: list[T]) -> list[tuple[T, T, T]]:
    n = len(items)
    return [
        (items[i], items[j], items[k])
        for i in range(n)
        for j in range(n)
        for k in range(n)
        if i != j and i != k and j != k
    ]


def _transpose[T](rows: list[list[T]]) -> list[tuple[T, ...]]:
    """`zip(*rows)`"""
    size = min((len(row) for row in rows), default=0)
    return [tuple([row[i] for row in rows]) for i in range(size)]
