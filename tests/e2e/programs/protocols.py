"""Classes that define what operators, items, properties and `with` do."""

from __future__ import annotations


class Temperature:
    def __init__(self, celsius: float) -> None:
        self._celsius = celsius
        self.changes = 0

    @property
    def fahrenheit(self) -> float:
        return self._celsius * 1.8 + 32

    @fahrenheit.setter
    def fahrenheit(self, value: float) -> None:
        if value < -459.67:
            raise ValueError(f"below absolute zero: {value}")
        self._celsius = (value - 32) / 1.8
        self.changes += 1

    @staticmethod
    def freezing() -> Temperature:
        return Temperature(0.0)

    @classmethod
    def boiling(cls) -> Temperature:
        return cls(100.0)


def temperature(f: float) -> tuple[float, float, int]:
    t = Temperature.freezing()
    t.fahrenheit = f
    t.fahrenheit += 1.0
    return t.fahrenheit, Temperature.boiling().fahrenheit, t.changes


class Grid:
    def __init__(self, rows: int, cols: int):
        self.rows = rows
        self.cols = cols
        self.cells = [0] * (rows * cols)

    def _at(self, where: tuple[int, int]) -> int:
        r, c = where
        if not (0 <= r < self.rows and 0 <= c < self.cols):
            raise IndexError(f"no cell {where}")
        return r * self.cols + c

    def __getitem__(self, where: tuple[int, int]) -> int:
        return self.cells[self._at(where)]

    def __setitem__(self, where: tuple[int, int], value: int) -> None:
        self.cells[self._at(where)] = value

    def __delitem__(self, where: tuple[int, int]) -> None:
        self[where] = 0

    def __contains__(self, value: int) -> bool:
        return value in self.cells

    def __len__(self) -> int:
        return len(self.cells)

    def fill(self, value: int):
        for r in range(self.rows):
            for c in range(self.cols):
                self[r, c] = value * (r + 1)


def grid(n: int, r: int, c: int) -> tuple[list[int], int, bool, int]:
    g = Grid(n, n)
    g.fill(3)
    g[r, c] = 7
    g[r, c] += 5
    g[0, 0] -= 1
    del g[n - 1, n - 1]
    return g.cells, g[r, c], 12 in g, len(g)


class Vec:
    def __init__(self, x: float, y: float) -> None:
        self.x, self.y = x, y

    def __add__(self, other: Vec) -> Vec:
        return Vec(self.x + other.x, self.y + other.y)

    def __iadd__(self, other: Vec) -> Vec:
        self.x += other.x
        self.y += other.y
        return self

    def __mul__(self, k: float) -> Vec:
        return Vec(self.x * k, self.y * k)

    def __rmul__(self, k: float) -> Vec:
        return self * k

    def __matmul__(self, other: Vec) -> float:
        return self.x * other.x + self.y * other.y

    def __neg__(self) -> Vec:
        return Vec(-self.x, -self.y)

    def __abs__(self) -> float:
        return (self @ self) ** 0.5

    def __bool__(self) -> bool:
        return self.x != 0 or self.y != 0

    def __call__(self, t: float) -> tuple[float, float]:
        return self.x * t, self.y * t


def vectors(x: float, y: float) -> tuple[float, float, float, tuple[float, float], bool]:
    a, b = Vec(x, y), Vec(1.0, 2.0)
    a += b
    a += 2 * b
    c = -a + b * 2
    c *= 1.5
    return c.x, abs(c), a @ b, c(2.0), bool(a) and not Vec(0.0, 0.0)


class Depth:
    def __init__(self) -> None:
        self.now = 0
        self.log: list[str] = []

    def __enter__(self) -> Depth:
        self.now += 1
        self.log.append(f"enter {self.now}")
        return self

    def __exit__(self, kind: object, value: object, trace: object) -> None:
        self.log.append(f"leave {self.now}")
        self.now -= 1


class Doubled:
    def __init__(self, n: int) -> None:
        self.n = n

    def __enter__(self) -> int:
        self.n *= 2
        return self.n

    def __exit__(self, *exc: object) -> bool:
        self.n = 0
        return False


def blocks(n: int) -> tuple[list[str], int]:
    d = Depth()
    total = 0
    with d:
        d.log.append("inside")
    with Depth() as other, Doubled(n) as twice:
        other.log.append("other")
        total += twice + len(other.log)
        if n > 5:
            return other.log.copy(), total
    try:
        with Doubled(3) as six:
            total += six
            if n == 0:
                raise ValueError("zero")
            total += 100
    except ValueError as exc:
        d.log.append(str(exc))
    return d.log, total
