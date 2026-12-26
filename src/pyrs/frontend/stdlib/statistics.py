"""Averages of floats. Those of ints may be an int or a float, which has no static type."""


def fmean(data: list[float]) -> float:
    return __pyrs_python("statistics.fmean", data)


def mean(data: list[float]) -> float:
    return __pyrs_python("statistics.mean", data)


def median(data: list[float]) -> float:
    return __pyrs_python("statistics.median", data)


def median_low[T](data: list[T]) -> T:
    if len(data) == 0:
        raise ValueError("no median for empty data")
    return sorted(data)[(len(data) - 1) // 2]


def stdev(data: list[float]) -> float:
    return __pyrs_python("statistics.stdev", data)


def pstdev(data: list[float]) -> float:
    return __pyrs_python("statistics.pstdev", data)


def variance(data: list[float]) -> float:
    return __pyrs_python("statistics.variance", data)


def pvariance(data: list[float]) -> float:
    return __pyrs_python("statistics.pvariance", data)
