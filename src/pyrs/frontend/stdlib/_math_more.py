"""Functions of `math` that are not translated to Rust one to one."""


def fsum(seq: list[float]) -> float:
    return __pyrs_python("math.fsum", seq)


def dist(p: list[float], q: list[float]) -> float:
    return __pyrs_python("math.dist", p, q)


def _hypot1(x: float) -> float:
    return __pyrs_python("math.hypot", x)


def _hypot3(x: float, y: float, z: float) -> float:
    return __pyrs_python("math.hypot", x, y, z)


def prod[T](iterable: list[T]) -> T:
    value = iterable[0] if iterable else 1
    for i in range(1, len(iterable)):
        value *= iterable[i]
    return value


def perm(n: int, k: int) -> int:
    return __pyrs_python("math.perm", n, k)


def gamma(x: float) -> float:
    return __pyrs_python("math.gamma", x)


def lgamma(x: float) -> float:
    return __pyrs_python("math.lgamma", x)


def erf(x: float) -> float:
    return __pyrs_python("math.erf", x)


def erfc(x: float) -> float:
    return __pyrs_python("math.erfc", x)


def cbrt(x: float) -> float:
    return __pyrs_python("math.cbrt", x)


def nextafter(x: float, y: float) -> float:
    return __pyrs_python("math.nextafter", x, y)


def ulp(x: float) -> float:
    return __pyrs_python("math.ulp", x)


def remainder(x: float, y: float) -> float:
    return __pyrs_python("math.remainder", x, y)


def ldexp(x: float, i: int) -> float:
    return __pyrs_python("math.ldexp", x, i)


def frexp(x: float) -> tuple[float, int]:
    return __pyrs_python("math.frexp", x)


def modf(x: float) -> tuple[float, float]:
    return __pyrs_python("math.modf", x)


def isclose(a: float, b: float, *, rel_tol: float = 1e-09, abs_tol: float = 0.0) -> bool:
    if rel_tol < 0.0 or abs_tol < 0.0:
        raise ValueError("tolerances must be non-negative")
    if a == b:
        return True
    if abs(a) == float("inf") or abs(b) == float("inf"):
        return False
    diff = abs(b - a)
    return diff <= abs(rel_tol * b) or diff <= abs(rel_tol * a) or diff <= abs_tol


def acosh(x: float) -> float:
    return __pyrs_python("math.acosh", x)


def asinh(x: float) -> float:
    return __pyrs_python("math.asinh", x)


def atanh(x: float) -> float:
    return __pyrs_python("math.atanh", x)
