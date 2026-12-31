BIG = 2**63 - 1
ROWS = [[1, 2, 3], [4, 5, 6], [7, 8, 9]]
SHORT = [[1, 2, 3], [4, 5]]
XS = [5, 3, 8, 1, 9, 2]
LONG = list(range(10000))
ENDS = [(0, 6), (1, 5), (1, 6), (0, 5), (-1, 3), (-6, -1), (3, 3), (4, 2), (2, 9), (-9, 2)]

CALLS = [
    ("add_rows", ([[1.5, 2.0], [3.0, 4.0]], [[1.0, -0.0], [float("inf"), 2.0]], 2)),
    ("add_rows", ([[1.5, 2.0], [3.0]], [[1.0, 1.0], [1.0, 2.0]], 2)),
    ("add_rows", ([[1.5]], [[1.0]], 0)),
    ("add_rows", ([[1.5]], [[1.0]], -3)),
    ("product", (ROWS, ROWS)),
    ("product", (ROWS, SHORT)),
    *((f, (XS, lo, hi)) for f in ("window", "running") for lo, hi in ENDS),
    *((f, (LONG, 1, 9999)) for f in ("window", "running")),
    *((f, ([], lo, hi)) for f in ("window", "running") for lo, hi in [(0, 0), (0, 1)]),
    *(
        ("every", (n, lo, hi, step))
        for n, lo, hi in [(7, 0, 7), (7, 2, 7), (7, 0, 8), (7, -3, 4), (7, 6, -1), (0, 0, 0)]
        for step in (1, 2, 3, 100, BIG, -1, -2, 0)
    ),
    ("every", (10, 0, BIG, BIG)),
    ("every", (10, -BIG, BIG, BIG)),
    ("every", (10, BIG - 5, BIG, 2)),
    *(("until_error", ([1, 1, 0, x, 1], hi)) for x in (0, 1) for hi in (0, 4, 5, 6, BIG)),
    ("divided", ([7, -7, 9], [2, 2, 0])),
    ("divided", ([7, -7, 9], [2, -2, 4])),
    ("divided", ([7, -7, 9], [2, 2])),
    *(("first_over", (xs, limit)) for xs in ([], XS, LONG) for limit in (0, 8, 9, 7000, 20000)),
    *(("stops", (xs, limit)) for xs in ([], XS, LONG) for limit in (0, 8, 9, 7000, 20000)),
    *(("stops_far", (20000, at)) for at in (0, 4095, 4096, 4097, 12345, 19999, 20000)),
    ("diagonal", (ROWS,)),
    ("diagonal", (SHORT,)),
    ("diagonal", ([[1, 2], [3]],)),
    ("same_list", (XS, 6)),
    ("same_list", (XS, 7)),
    ("growing", (20,)),
    ("moved_row", (ROWS, 3)),
    ("moved_row", (SHORT, 3)),
    *(("last_row", (ROWS, k, n)) for k in (0, 2, -1, -3, 3, -4) for n in (0, 3, 4)),
    ("swaps_rows", (ROWS, 3)),
    ("swaps_rows", (SHORT, 3)),
    ("flags", (200,)),
]
