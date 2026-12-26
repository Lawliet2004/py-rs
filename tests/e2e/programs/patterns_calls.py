CALLS = [
    *[("shapes", (x, y, r, "ab")) for x, y, r in [(0, 0, 1.0), (0, 3, 2.0), (4, 4, 11.0), (1, 0, 3.0), (5, 6, 1.5)]],
    *[("pair", (p,)) for p in [(0, 1), (2, 0), (3, 1), (1, 3)]],
    *[("listing", (x,)) for x in [[], [5], [1, 2, 3], [4, 5, 4], [4, 5, 6, 7, 8], [4, 5], [3, 3]]],
    *[("command", (c,)) for c in ["go north", "go up", "take key", "drop a b c", "drop", "", "fly away"]],
    *[("value", (v,)) for v in [None, 3, 11, 5, "abc", 2.5, True, 3.0]],
    *[("table", (d,)) for d in [{"x": 0}, {"x": 1, "y": 2}, {"z": 1}, {}, {"x": 1}]],
    *[("nested", (p,)) for p in [("sum", [(1, 2), (3, 4)]), ("first", [(7, 8), (1, 1), (2, 2)]), ("other", []), ("sum", [(1, 2)])]],
]
