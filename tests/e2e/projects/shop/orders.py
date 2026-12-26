"""Uses everything around it, under several names."""

from collections import defaultdict

import shop.pricing.discounts as disc

from . import config, models
from .config import REGIONS, TAX
from .errors import ShopError
from .models import Line, round_money as money
from .pricing import best_discount
from .stock import reserve


def _clamp(x: int) -> int:
    return x % 7


def total(prices: list[float], counts: list[int]) -> float:
    lines = [Line(p, c) for p, c in zip(prices, counts)]
    net = sum(line.total() for line in lines)
    off = best_discount(sum(counts))
    return money(net * (1 - off) * (1 + TAX))


def mixed(xs: list[int]) -> list[float]:
    size = models.Size.LARGE
    return [disc.discount(x, size) + _clamp(x) + config.LIMITS["small"] for x in xs]


def by_region(orders: list[tuple[str, int]]) -> dict[str, int]:
    out: defaultdict[str, int] = defaultdict(int)
    for region, n in orders:
        if region in REGIONS:
            out[region] += reserve(n)
    return dict(out)


def shadowed(money: float) -> float:
    return money * 2


def tries() -> int:
    return config.retries


def verbose() -> bool:
    return config.DEBUG


def fail(n: int) -> int:
    if n < 0:
        raise ShopError(f"bad: {n}")
    return n


def first(lines: list[Line]) -> float:
    return lines[0].total()


def circular(n: int) -> int:
    return reserve(n) + 1
