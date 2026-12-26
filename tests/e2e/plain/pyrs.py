"""Stand-in for pyrs that leaves every function as it is, to see what CPython does."""

from typing import Any


class PyrsCompileError(Exception):
    pass


def rust(fn: Any = None, **options: Any) -> Any:
    return fn if fn is not None else lambda f: f


class accelerate:
    compiled = ()

    def __init__(self, *args: Any, **options: Any) -> None:
        pass
