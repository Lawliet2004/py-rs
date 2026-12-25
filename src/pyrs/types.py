"""Type annotation aliases for zero-copy NumPy arrays in py-rs."""

from __future__ import annotations

from typing import Any


class Array1[T]:
    """Annotation-only alias for a 1D NumPy ndarray (e.g. `Array1[float]`)."""

    def __class_getitem__(cls, item: Any) -> Any:
        return cls


class Array2[T]:
    """Annotation-only alias for a 2D NumPy ndarray (e.g. `Array2[float]`)."""

    def __class_getitem__(cls, item: Any) -> Any:
        return cls


__all__ = ["Array1", "Array2"]
