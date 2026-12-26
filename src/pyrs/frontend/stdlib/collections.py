"""Counting functions behind `collections.Counter`."""


def __pyrs_count[T](items: list[T]) -> dict[T, int]:
    counts: dict[T, int] = {}
    for x in items:
        counts[x] = counts.get(x, 0) + 1
    return counts


def __pyrs_count_into[T](counts: dict[T, int], items: list[T]) -> None:
    for x in items:
        counts[x] = counts.get(x, 0) + 1


def __pyrs_add_counts[T](counts: dict[T, int], more: dict[T, int]) -> None:
    for x, n in more.items():
        counts[x] = counts.get(x, 0) + n


def __pyrs_most_common[T](counts: dict[T, int], n: int | None = None) -> list[tuple[T, int]]:
    ranked = sorted(counts.items(), key=lambda item: item[1], reverse=True)
    if n is None:
        return ranked
    if n < 0:
        return []
    return ranked[:n]
