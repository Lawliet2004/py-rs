"""Which dicts are read only as far as a function needs them."""

from __future__ import annotations

import pytest

from pyrs import transpile_source


@pytest.mark.parametrize(
    "body, keys",
    [
        ('return sum(r["a"] + r["b"] for r in rows)', 2),
        ('return sum(r.get("a", 0) for r in rows if "b" in r)', 2),
        ('return rows[0]["a"] + len(rows)', 1),
        ("return len(rows)", None),
        ('return sum(r["a"] + len(r) for r in rows)', None),
        ("return sum(r[k] for r in rows)", None),
        ('return sum(r["a"] for r in rows) + len(rows[0])', None),
        ('other = rows\n    return other[0]["a"]', None),
        ('t = 0\n    for r in rows:\n        t += r["a"]\n        s = r\n    return t', None),
    ],
)
def test_used_keys(body: str, keys: int | None) -> None:
    source = f"def f(rows: list[dict[str, int]], k: str) -> int:\n    {body}\n"
    code = transpile_source(source)
    assert ("struct PyRow0" in code) is (keys is not None)
    if keys is not None:
        assert f"PyRow0(pub [Option<i64>; {keys}])" in code
