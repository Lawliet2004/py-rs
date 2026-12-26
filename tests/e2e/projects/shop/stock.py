from . import orders


def reserve(n: int) -> int:
    return min(n, 100)


def again(n: int) -> int:
    return orders._clamp(n) + orders.circular(n)
