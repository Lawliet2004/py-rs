import math as m

from ..config import LIMITS
from ..models import Size


def _clamp(x: float, low: float, high: float) -> float:
    return max(low, min(high, x))


def discount(count: int, size: Size = Size.SMALL) -> float:
    if size == Size.LARGE and count > LIMITS["large"]:
        return 0.5
    return _clamp(m.log10(max(count, 1)) / 20, 0.0, 0.3)


def tiers(counts: list[int]) -> list[float]:
    return [round(discount(c), 4) for c in counts]
