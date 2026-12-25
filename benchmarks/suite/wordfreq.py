"""String & dict word-frequency benchmark."""

from __future__ import annotations


def word_frequency(text: str, repeats: int) -> int:
    counts: dict[str, int] = {}
    words = text.strip().lower().split()
    for _r in range(repeats):
        for w in words:
            counts[w] = counts.get(w, 0) + 1
    total = 0
    for _k, v in counts.items():
        total += v
    return total
