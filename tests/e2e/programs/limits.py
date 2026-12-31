"""Sizes that do not fit into memory, digits of floats, and long loops with every way out."""

from collections import deque


def repeat_list(n: int) -> int:
    return len([0] * n)


def repeat_rows(n: int) -> int:
    return len([(1.5, "a")] * n)


def repeat_text(s: str, n: int) -> int:
    return len(s * n)


def repeat_bytes(n: int) -> int:
    return len(b"ab" * n)


def zero_bytes(n: int) -> int:
    return len(bytes(n))


def long_range(n: int) -> int:
    return len(list(range(n)))


def padded(s: str, n: int) -> tuple[int, int, int, int, int]:
    return len(s.ljust(n)), len(s.rjust(n)), len(s.center(n)), len(s.zfill(n)), len(s.ljust(n, "é"))


def pad_only(s: str, n: int, how: str) -> int:
    if how == "l":
        return len(s.ljust(n))
    if how == "r":
        return len(s.rjust(n))
    if how == "c":
        return len(s.center(n))
    if how == "z":
        return len(s.zfill(n))
    return len(s.ljust(n, "é"))


def tabs(s: str, n: int) -> str:
    return s.expandtabs(n)


def replaced(s: str, old: str, new: str) -> tuple[str, str, str]:
    return s.replace(old, new), s.replace(old, new, 1), s.replace(old, new, -1)


def caught(n: int) -> str:
    try:
        return str(len([0] * n))
    except MemoryError:
        return "too large"


def caught_broadly(n: int) -> str:
    try:
        return str(len([0] * n))
    except Exception as e:
        return f"<{e}>"


def raised(text: str) -> None:
    raise MemoryError(text)


def show(x: float) -> tuple[str, str]:
    return repr(x), f"{x} {[x]}"


def precise(x: float, digits: int) -> tuple[str, str, str, str, str]:
    return (
        f"{x:.{digits}f}",
        f"{x:.{digits}e}",
        f"{x:.{digits}g}",
        f"{x:#.{digits}g}",
        f"{x:.{digits}%}",
    )


def with_point(x: float) -> tuple[str, str, str, str, str]:
    return f"{x:#}", f"{x:#.0f}", f"{x:#.0e}", f"{x:#.0%}", f"{x:#.3g}"


def count_names(xs: list[int], ys: list[str], x: int, y: str) -> tuple[int, int, int]:
    return xs.count(x), ys.count(y), tuple(xs).count(x)


def count_in_deque(xs: list[float], x: float) -> int:
    return deque(xs).count(x)


def sort_floats(xs: list[float]) -> tuple[list[float], list[float]]:
    return sorted(xs), sorted(xs, reverse=True)


def smallest(xs: list[float]) -> tuple[float, float]:
    return min(xs, key=lambda v: v * 2.0), max(xs, key=lambda v: v * 2.0)


def leave(n: int, stop: int) -> tuple[int, int]:
    total = 0
    for i in range(n):
        if i == stop:
            break
        total += i
    else:
        total = -total
    return total, stop


def skip(start: int, stop: int) -> int:
    total = 0
    for i in range(start, stop):
        if i % 3 == 0:
            continue
        total += i % 7
    return total


def leave_from_try(n: int, stop: int) -> list[int]:
    out: list[int] = []
    for i in range(n):
        try:
            if i == stop:
                break
            if i % 5000 != 1:
                continue
            out.append(100 // (i - 5001))
        except ZeroDivisionError:
            out.append(-1)
        finally:
            if i % 5000 == 1:
                out.append(i)
    else:
        out.append(-2)
    return out


def leave_inner(n: int) -> int:
    found = 0
    for i in range(n):
        for j in range(3):
            if j == 1:
                break
            found += j + i % 2
        else:
            break
    return found


def leave_from_inner_else(n: int) -> int:
    last = -1
    for i in range(n):
        last = i
        for j in range(2):
            if i + j < 9000:
                break
        else:
            break
    return last


def at_the_end(start: int, stop: int) -> int:
    seen = 0
    for i in range(start, stop):
        seen += 1 if i > 0 else 2
    return seen


def index_all(xs: list[int], n: int) -> int:
    total = 0
    for i in range(n):
        total += xs[i]
    return total


def index_some(xs: list[int], n: int) -> int:
    total = 0
    for i in range(n):
        if i >= len(xs):
            continue
        total += xs[i]
    return total


def sums(n: int) -> tuple[int, int, bool, bool, list[int]]:
    return (
        sum(i % 3 for i in range(n)),
        len({i % 10 for i in range(n)}),
        any(i == n - 1 for i in range(n)),
        all(i < n for i in range(n)),
        [i for i in range(n) if i % 4000 == 0],
    )
