import os
from typing import Final

TAX: Final = 0.2
LIMITS = {"small": 10, "large": 1000}
REGIONS = ("eu", "us")
DEBUG = bool(os.environ.get("SHOP_DEBUG"))
retries = 1


def allow_more() -> None:
    global retries
    retries += 1
