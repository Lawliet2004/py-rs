"""Dicts of which only some keys are asked for are not read completely."""


def total(rows: list[dict[str, int]]) -> int:
    t: int = 0
    for row in rows:
        t += row["a"] + row["b"]
    return t


def summed(rows: list[dict[str, int]]) -> int:
    return sum(row["a"] * 2 for row in rows if "b" in row)


def defaults(rows: list[dict[str, float]]) -> list[float]:
    return [row.get("a", -1.0) + row.get('quo"te', 0.5) for row in rows]


def by_index(rows: list[dict[str, str]], i: int) -> str:
    return rows[i]["name"] + str(len(rows))


def one(d: dict[str, list[int]], x: int) -> int:
    d_x: int = d["xs"][x]
    if "ys" not in d:
        return d_x
    return d_x + len(d["ys"])


def nested(rows: list[dict[str, int]], others: list[dict[str, int]]) -> int:
    t: int = 0
    for row in rows:
        for other in others:
            t += row["a"] * other["b"]
        if row["a"] > 100:
            break
    return t


def caught(rows: list[dict[str, int]]) -> list[str]:
    out: list[str] = []
    for row in rows:
        try:
            out.append(str(row["a"]))
        except KeyError as e:
            out.append(f"no {e}")
    return out


def whole(rows: list[dict[str, int]]) -> list[dict[str, int]]:
    return [row for row in rows if row["a"] > 0]


def counted(rows: list[dict[str, int]]) -> int:
    return sum(len(row) + row["a"] for row in rows)


def chosen(rows: list[dict[str, int]], key: str) -> int:
    return sum(row[key] + row["a"] for row in rows)


def items(rows: list[dict[str, int]]) -> str:
    out: str = ""
    for row in rows:
        out += str(row["a"])
        for k, v in row.items():
            out += f"{k}{v}"
    return out


def helper(rows: list[dict[str, int]]) -> int:
    return sum(row["a"] for row in rows)


def calls_helper(rows: list[dict[str, int]]) -> int:
    return helper(rows) + helper([{"a": 1, "b": 2}])


def shadowed(row: dict[str, int], rows: list[dict[str, int]]) -> int:
    t: int = row["b"]
    return t + sum(row["a"] for row in rows)


def looped_twice(rows: list[dict[str, int]]) -> int:
    t: int = 0
    for row in rows:
        t += row["a"]
    for row in rows:
        t *= row["b"]
    return t


def last(rows: list[dict[str, int]]) -> int:
    row: dict[str, int] = {"a": 0}
    for row in rows:
        pass
    return row["a"]
