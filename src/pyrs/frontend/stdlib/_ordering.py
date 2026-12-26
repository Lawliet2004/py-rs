"""`sorted`, `min` and `max` for objects whose class defines `__lt__`, which is all they use."""


def _sorted[T](items: list[T]) -> list[T]:
    done = items[:]
    width = 1
    while width < len(done):
        merged: list[T] = []
        for start in range(0, len(done), 2 * width):
            i = start
            j = min(start + width, len(done))
            middle = j
            end = min(start + 2 * width, len(done))
            while i < middle and j < end:
                if done[j] < done[i]:
                    merged.append(done[j])
                    j += 1
                else:
                    merged.append(done[i])
                    i += 1
            merged.extend(done[i:middle])
            merged.extend(done[j:end])
        done = merged
        width *= 2
    return done


def _sorted_reversed[T](items: list[T]) -> list[T]:
    return _sorted(items[::-1])[::-1]


def _min[T](items: list[T]) -> T:
    if not items:
        raise ValueError("min() iterable argument is empty")
    best = 0
    for i in range(1, len(items)):
        if items[i] < items[best]:
            best = i
    return items[best]


def _max[T](items: list[T]) -> T:
    if not items:
        raise ValueError("max() iterable argument is empty")
    best = 0
    for i in range(1, len(items)):
        if items[i] > items[best]:
            best = i
    return items[best]
