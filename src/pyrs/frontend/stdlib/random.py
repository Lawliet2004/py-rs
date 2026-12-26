"""`random`, drawing from Python's own generator so that seeds give the same numbers."""


def random() -> float:
    return __pyrs_python("random.random")


def seed(a: int | None = None) -> None:
    __pyrs_python("random.seed", a)


def getrandbits(k: int) -> int:
    return __pyrs_python("random.getrandbits", k)


def randint(a: int, b: int) -> int:
    return __pyrs_python("random.randint", a, b)


def _randrange1(stop: int) -> int:
    return __pyrs_python("random.randrange", stop)


def _randrange2(start: int, stop: int) -> int:
    return __pyrs_python("random.randrange", start, stop)


def _randrange3(start: int, stop: int, step: int) -> int:
    return __pyrs_python("random.randrange", start, stop, step)


def uniform(a: float, b: float) -> float:
    return __pyrs_python("random.uniform", a, b)


def gauss(mu: float = 0.0, sigma: float = 1.0) -> float:
    return __pyrs_python("random.gauss", mu, sigma)


def normalvariate(mu: float = 0.0, sigma: float = 1.0) -> float:
    return __pyrs_python("random.normalvariate", mu, sigma)


def lognormvariate(mu: float = 0.0, sigma: float = 1.0) -> float:
    return __pyrs_python("random.lognormvariate", mu, sigma)


def expovariate(lambd: float) -> float:
    return __pyrs_python("random.expovariate", lambd)


def betavariate(alpha: float, beta: float) -> float:
    return __pyrs_python("random.betavariate", alpha, beta)


def gammavariate(alpha: float, beta: float) -> float:
    return __pyrs_python("random.gammavariate", alpha, beta)


def choice[T](seq: list[T]) -> T:
    if len(seq) == 0:
        raise IndexError("Cannot choose from an empty sequence")
    return seq[_randrange1(len(seq))]


def shuffle[T](x: list[T]) -> None:
    for i in range(len(x) - 1, 0, -1):
        j = _randrange1(i + 1)
        x[i], x[j] = x[j], x[i]


def sample[T](population: list[T], k: int) -> list[T]:
    n = len(population)
    if not 0 <= k <= n:
        raise ValueError("Sample larger than population or is negative")
    result: list[T] = []
    setsize = 21
    if k > 5:
        setsize += 4 ** math.ceil(math.log(k * 3, 4))
    if n <= setsize:
        pool = list(range(n))
        for i in range(k):
            j = _randrange1(n - i)
            result.append(population[pool[j]])
            pool[j] = pool[n - i - 1]
    else:
        selected: set[int] = set()
        for _ in range(k):
            j = _randrange1(n)
            while j in selected:
                j = _randrange1(n)
            selected.add(j)
            result.append(population[j])
    return result


def choices[T](population: list[T], *, k: int = 1) -> list[T]:
    n = len(population)
    if n == 0 and k > 0:
        raise IndexError("list index out of range")
    return [population[math.floor(random() * n)] for _ in range(k)]


def _bisect(cumulative: list[float], x: float) -> int:
    lo, hi = 0, len(cumulative) - 1
    while lo < hi:
        mid = (lo + hi) // 2
        if x < cumulative[mid]:
            hi = mid
        else:
            lo = mid + 1
    return lo


def _choices_weighted[T](population: list[T], weights: list[float], *, k: int = 1) -> list[T]:
    n = len(population)
    if len(weights) != n:
        raise ValueError("The number of weights does not match the population")
    cumulative: list[float] = []
    total = 0.0
    for w in weights:
        total = total + w
        cumulative.append(total)
    if total <= 0.0:
        raise ValueError("Total of weights must be greater than zero")
    if not math.isfinite(total):
        raise ValueError("Total of weights must be finite")
    return [population[_bisect(cumulative, random() * total)] for _ in range(k)]
