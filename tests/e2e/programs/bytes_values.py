"""Operations of bytes and bytearray, against CPython."""

from __future__ import annotations

from dataclasses import dataclass


def b1(data: bytes) -> tuple[int, int, bytes, list[int], int]:
    total = 0
    for i, b in enumerate(data):
        total += i * b
    return total, len(data), data[1:3] + data[::-1], list(data), data[-1]
def crc32(data: bytes) -> int:
    crc = 0xFFFFFFFF
    for b in data:
        crc ^= b
        for _ in range(8):
            crc = (crc >> 1) ^ (0xEDB88320 if crc & 1 else 0)
    return crc ^ 0xFFFFFFFF
def b2(data: bytes, i: int) -> int:
    return data[i]
def b3(d: dict[bytes, int], k: bytes) -> str:
    d2 = {v: key for key, v in d.items()}
    return f"{d.get(k, -1)} {k} {k!r} {sorted(d)} {d2}"


def m1(xs: list[int], n: int) -> list[bytes]:
    return [bytes(xs), bytes(n), bytes(x ^ 1 for x in xs), bytes(), b"", b"ab" * n, bytes(tuple(xs)), bytes(sorted(xs))]
def m2(s: str) -> tuple[bytes, str, str, int]:
    e = s.encode()
    return e, e.decode("utf-8"), e.hex(), len(e)
def m3(b: bytes) -> str:
    return b.decode()
def m4(b: bytes) -> str:
    try:
        return b.decode()
    except UnicodeDecodeError:
        return "bad"
def m5(b: bytes) -> str:
    try:
        return b.decode()
    except ValueError as e:
        return str(e)
def m6(b: bytes, i: int) -> str:
    try:
        return b.decode() + str([1, 2][i])
    except UnicodeDecodeError:
        return "bad"


def t1(b: bytes, p: bytes) -> tuple[int, int, int, bool, bool, bool, bool]:
    return b.find(p), b.rfind(p), b.count(p), b.startswith(p), b.endswith(p), p in b, 97 in b
def t2(b: bytes) -> tuple[list[bytes], list[bytes], bytes, bytes, bytes, bytes, bytes]:
    return b.split(b","), b.split(), b", ".join(b.split()), b.strip(), b.upper(), b.lower(), b.replace(b"a", b"xy")
def t3(b: bytes, v: int) -> bool:
    return v not in b
def t4(b: bytes, s: bytes) -> tuple[list[bytes], bytes, bytes, bytes]:
    return b.split(s), b.strip(s), b.lstrip(s), b.rstrip(s)
def t5(b: bytes, p: bytes) -> tuple[int, bytes]:
    return b.index(p), b.replace(b"", b"-")
def t6(a: bytes, b: bytes) -> list[bool]:
    return [a == b, a < b, a >= b, a != b, not a, bool(b)]


def n1(b: bytes) -> list[int]:
    return [int.from_bytes(b, "big"), int.from_bytes(b, "little"), int.from_bytes(b, "big", signed=True), int.from_bytes(b, byteorder="little", signed=True)]
def n2(n: int, k: int) -> tuple[bytes, bytes]:
    return n.to_bytes(k, "big"), n.to_bytes(k, "little")
def n3(n: int, k: int) -> tuple[bytes, bytes]:
    return n.to_bytes(k, "big", signed=True), n.to_bytes(length=k, byteorder="little", signed=True)
def n4(n: int, o: str) -> bytes:
    return (n + 1).to_bytes(2, o)


def a1(data: bytes, k: int) -> tuple[bytes, bytearray, int]:
    out = bytearray(data)
    for i in range(len(out)):
        out[i] ^= k
    out.append(7)
    out += b"xy"
    out.extend([1, 2])
    last = out.pop()
    out[0] = out[1] + 1
    return bytes(out), out, last
def a2(v: int) -> bytearray:
    b = bytearray(3)
    b[1] = v
    return b
def a3(i: int) -> int:
    b = bytearray(b"abc")
    b[i] += 1
    return b[i]
def a4() -> int:
    b = bytearray()
    return b.pop()
def a5(s: str) -> str:
    b = bytearray()
    for c in s:
        b.append(ord(c))
    b.reverse()
    return b.decode() + b.hex() + str(b) + repr(b[1:])
def a6(b: bytearray) -> int:
    return sum(b) + len(b)
@dataclass
class Buf:
    data: bytearray
    head: bytes = b"hd"
    def put(self, v: int) -> None:
        self.data.append(v)
        self.data[0] = v
def a7(v: int) -> tuple[bytes, bytes, int]:
    b = Buf(bytearray(b"zz"))
    b.put(v)
    c = bytearray(b.data)
    c.clear()
    return bytes(b.data), b.head, len(c)
def rle(data: bytes) -> bytes:
    out = bytearray()
    i = 0
    while i < len(data):
        j = i
        while j < len(data) and data[j] == data[i] and j - i < 255:
            j += 1
        out.append(j - i)
        out.append(data[i])
        i = j
    return bytes(out)


def s1(b: bytes) -> tuple[bytearray, bytearray]:
    x = bytearray(b)
    y = x.copy()
    x[0] = 1
    y.append(2)
    return x, y
def s2(parts: list[bytes]) -> dict[bytes, int]:
    out: dict[bytes, int] = {}
    for p in parts:
        out[p] = out.get(p, 0) + 1
    return out
def s3(a: bytes, b: bytes) -> bytes:
    return bytes([x ^ y for x, y in zip(a, b)]) + bytes(reversed(a)) + bytes(sorted(set(a)))
def s4(b: bytes | None) -> int:
    if b is None:
        return -1
    return len(b)
def s5(a: bytes) -> tuple[tuple[int, ...], set[int], int, int, list[tuple[int, int]]]:
    return tuple(a), set(a), max(a), min(a), list(enumerate(a))
_TABLE = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/"
def b64(data: bytes) -> bytes:
    out = bytearray()
    for i in range(0, len(data), 3):
        chunk = data[i : i + 3]
        n = int.from_bytes(chunk + bytes(3 - len(chunk)), "big")
        for k in range(4):
            out.append(_TABLE[(n >> (18 - 6 * k)) & 63] if k <= len(chunk) else ord("="))
    return bytes(out)
