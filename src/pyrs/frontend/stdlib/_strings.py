"""`str.maketrans()` and `str.translate()`, once for each kind of table."""


def _maketrans2(x: str, y: str) -> dict[int, int]:
    if len(x) != len(y):
        raise ValueError("the first two maketrans arguments must have equal length")
    return {ord(a): ord(b) for a, b in zip(x, y, strict=True)}


def _maketrans3(x: str, y: str, z: str) -> dict[int, int | None]:
    if len(x) != len(y):
        raise ValueError("the first two maketrans arguments must have equal length")
    table: dict[int, int | None] = {}
    for a, b in zip(x, y, strict=True):
        table[ord(a)] = ord(b)
    for c in z:
        table[ord(c)] = None
    return table


def _maketrans1(d: dict[str, str]) -> dict[int, str]:
    table: dict[int, str] = {}
    for key, value in d.items():
        if len(key) != 1:
            raise ValueError("string keys in translate table must be of length 1")
        table[ord(key)] = value
    return table


def _translate_codes(s: str, table: dict[int, int]) -> str:
    return "".join([chr(table.get(ord(c), ord(c))) for c in s])


def _translate_optional(s: str, table: dict[int, int | None]) -> str:
    out: list[str] = []
    for c in s:
        code = ord(c)
        if code not in table:
            out.append(c)
            continue
        new = table[code]
        if new is not None:
            out.append(chr(new))
    return "".join(out)


def _translate_texts(s: str, table: dict[int, str]) -> str:
    return "".join([table.get(ord(c), c) for c in s])
