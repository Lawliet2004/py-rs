"""A package whose modules import from each other."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "projects"))

import pyrs
import shop.config
import shop.errors
import shop.models
import shop.orders as orders
import shop.stock as stock

reports = [pyrs.accelerate(m) for m in (shop.models, orders, stock, "shop.pricing.discounts")]


class report:
    compiled = [n for r in reports for n in r.compiled]


# compiled: round_money total mixed by_region shadowed circular reserve again tiers _clamp _clamp fail
print(orders.total([9.99, 5.0], [3, 10]), orders.mixed([1, 50, 5000]), stock.again(9))
print(orders.by_region([("eu", 5), ("xx", 7), ("us", 500), ("eu", 1)]), orders.shadowed(2.5))
shop.config.allow_more()
print(orders.tries(), orders.verbose(), orders.first([shop.models.Line(2.345, 2)]))
try:
    orders.fail(-1)
except shop.errors.ShopError as exc:
    print(type(exc).__name__, exc)
print(shop.pricing.tiers([1, 10, 100]), orders.circular(3))
