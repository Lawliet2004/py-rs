"""Functions of other modules that were replaced before accelerate() runs stay replaced."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "projects"))

import pyrs
import shop.config
import shop.models
import shop.orders as orders
import shop.pricing.discounts
import shop.stock

shop.stock.reserve = lambda n: -n
orders.best_discount = lambda count: 0.5
shop.config.LIMITS["small"] = 11
report = pyrs.accelerate(orders)
# compiled: _clamp shadowed fail
print(orders.total([9.99, 5.0], [3, 10]), orders.mixed([1, 50, 5000]), orders.circular(5))
print(orders.by_region([("eu", 5)]))
