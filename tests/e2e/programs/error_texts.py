"""Error texts, which differ between Python versions."""

import math


def ints(a: int, b: int, op: int) -> str:
    try:
        if op == 0:
            return str(a / b)
        if op == 1:
            return str(a // b)
        if op == 2:
            return str(a % b)
        if op == 3:
            return str(divmod(a, b))
        return str(0.0 ** -float(a))
    except ZeroDivisionError as e:
        return str(e)
def floats(a: float, b: float, op: int) -> str:
    try:
        if op == 0:
            return str(a / b)
        if op == 1:
            return str(a // b)
        if op == 2:
            return str(a % b)
        if op == 3:
            return str(divmod(a, b))
        return str(math.log(a, b))
    except (ZeroDivisionError, ValueError) as e:
        return str(e)
def maths(x: float, op: int) -> float:
    if op == 0:
        return math.sqrt(x)
    if op == 1:
        return math.log(x)
    if op == 2:
        return math.log2(x)
    if op == 3:
        return math.log10(x)
    if op == 4:
        return math.log1p(x)
    if op == 5:
        return math.sin(x)
    if op == 6:
        return math.cos(x)
    if op == 7:
        return math.tan(x)
    if op == 8:
        return math.asin(x)
    if op == 9:
        return math.acos(x)
    if op == 10:
        return math.sinh(x)
    if op == 11:
        return math.exp(x)
    if op == 12:
        return math.fmod(x, 0.0)
    return math.pow(x, 0.5)
