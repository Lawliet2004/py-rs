"""Operators as functions."""


def add[T](a: T, b: T) -> T:
    return a + b


def sub[T](a: T, b: T) -> T:
    return a - b


def mul[T](a: T, b: T) -> T:
    return a * b


def floordiv[T](a: T, b: T) -> T:
    return a // b


def mod[T](a: T, b: T) -> T:
    return a % b


def truediv[T](a: T, b: T) -> float:
    return a / b


def and_[T](a: T, b: T) -> T:
    return a & b


def or_[T](a: T, b: T) -> T:
    return a | b


def xor[T](a: T, b: T) -> T:
    return a ^ b


def lt[T](a: T, b: T) -> bool:
    return a < b


def le[T](a: T, b: T) -> bool:
    return a <= b


def gt[T](a: T, b: T) -> bool:
    return a > b


def ge[T](a: T, b: T) -> bool:
    return a >= b


def eq[T](a: T, b: T) -> bool:
    return a == b


def ne[T](a: T, b: T) -> bool:
    return a != b


def neg[T](a: T) -> T:
    return -a


def not_[T](a: T) -> bool:
    return not a
