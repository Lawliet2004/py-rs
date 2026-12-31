ROWS = [{"a": 1, "b": 2, "c": 3}, {"b": 5, "a": 4}]
MISSING = [{"a": 1, "b": 2}, {"b": 5}, {}]
ONE = ("total", "summed", "caught", "whole", "counted", "items", "helper", "calls_helper")

CALLS = [
    *((f, (rows,)) for f in (*ONE, "looped_twice", "last") for rows in (ROWS, MISSING, [])),
    ("defaults", ([{"a": 1.5}, {'quo"te': 2.0, "z": 9.0}, {}],)),
    *(("by_index", ([{"name": "é"}, {"x": "y"}], i)) for i in (0, 1, -1, -2, 2)),
    *(("one", (d, i)) for d in ({"xs": [1, 2]}, {"xs": [1], "ys": [3, 4]}, {}) for i in (0, 1)),
    ("nested", (ROWS, ROWS)),
    ("nested", (ROWS, MISSING)),
    ("nested", (ROWS, [])),
    *(("chosen", (ROWS, k)) for k in ("b", "c")),
    ("shadowed", ({"b": 1}, ROWS)),
    ("shadowed", ({"a": 1}, ROWS)),
    # What other keys hold does not matter, as in CPython.
    ("total", ([{"a": 1, "b": 2, "c": "text", 5: None}],)),
    ("one", ({"xs": [1], "other": object}, 0)),
]
