from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class Size(Enum):
    SMALL = "small"
    LARGE = "large"


@dataclass
class Line:
    price: float
    count: int = 1

    def total(self) -> float:
        return round_money(self.price * self.count)


def round_money(x: float) -> float:
    return round(x, 2)
