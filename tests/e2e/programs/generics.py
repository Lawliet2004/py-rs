def f(k: int) -> int:
    try:
        x = 10 // k
    except ZeroDivisionError:
        raise ValueError("bad")
    return x


def g(k: int) -> str:
    try:
        x = str(10 // k)
    except ZeroDivisionError:
        return "zero"
    x += "!"
    return x
