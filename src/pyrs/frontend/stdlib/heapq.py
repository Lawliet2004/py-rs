"""Heap queue functions with the same element order as CPython's `heapq`."""

from collections.abc import Iterable


def _siftdown[T](heap: list[T], startpos: int, pos: int) -> None:
    newitem = heap[pos]
    while pos > startpos:
        parentpos = (pos - 1) >> 1
        if newitem < heap[parentpos]:
            heap[pos] = heap[parentpos]
            pos = parentpos
            continue
        break
    heap[pos] = newitem


def _siftup[T](heap: list[T], pos: int) -> None:
    endpos = len(heap)
    startpos = pos
    newitem = heap[pos]
    childpos = 2 * pos + 1
    while childpos < endpos:
        rightpos = childpos + 1
        if rightpos < endpos and not heap[childpos] < heap[rightpos]:
            childpos = rightpos
        heap[pos] = heap[childpos]
        pos = childpos
        childpos = 2 * pos + 1
    heap[pos] = newitem
    _siftdown(heap, startpos, pos)


def heappush[T](heap: list[T], item: T) -> None:
    heap.append(item)
    _siftdown(heap, 0, len(heap) - 1)


def heappop[T](heap: list[T]) -> T:
    if len(heap) == 0:
        raise IndexError("index out of range")
    lastelt = heap.pop()
    if len(heap) > 0:
        returnitem = heap[0]
        heap[0] = lastelt
        _siftup(heap, 0)
        return returnitem
    return lastelt


def heapify[T](x: list[T]) -> None:
    for i in range(len(x) // 2 - 1, -1, -1):
        _siftup(x, i)


def heapreplace[T](heap: list[T], item: T) -> T:
    if len(heap) == 0:
        raise IndexError("index out of range")
    returnitem = heap[0]
    heap[0] = item
    _siftup(heap, 0)
    return returnitem


def heappushpop[T](heap: list[T], item: T) -> T:
    if len(heap) > 0 and heap[0] < item:
        returnitem = heap[0]
        heap[0] = item
        _siftup(heap, 0)
        return returnitem
    return item


def nsmallest[T](n: int, iterable: Iterable[T]) -> list[T]:
    return sorted(iterable)[: max(n, 0)]


def nlargest[T](n: int, iterable: Iterable[T]) -> list[T]:
    return sorted(iterable, reverse=True)[: max(n, 0)]


def _nsmallest_key[T, K](n: int, iterable: Iterable[T], key: Callable[[T], K]) -> list[T]:
    return sorted(iterable, key=lambda x: key(x))[: max(n, 0)]


def _nlargest_key[T, K](n: int, iterable: Iterable[T], key: Callable[[T], K]) -> list[T]:
    return sorted(iterable, key=lambda x: key(x), reverse=True)[: max(n, 0)]
