"""`time`, read through Python so that replaced clocks work."""


def time() -> float:
    return __pyrs_python("time.time")


def time_ns() -> int:
    return __pyrs_python("time.time_ns")


def perf_counter() -> float:
    return __pyrs_python("time.perf_counter")


def perf_counter_ns() -> int:
    return __pyrs_python("time.perf_counter_ns")


def monotonic() -> float:
    return __pyrs_python("time.monotonic")


def monotonic_ns() -> int:
    return __pyrs_python("time.monotonic_ns")


def process_time() -> float:
    return __pyrs_python("time.process_time")


def process_time_ns() -> int:
    return __pyrs_python("time.process_time_ns")


def sleep(seconds: float) -> None:
    __pyrs_python("time.sleep", seconds)
