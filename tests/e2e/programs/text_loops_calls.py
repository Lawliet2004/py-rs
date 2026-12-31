BIG = 2**63 - 1
TEXTS = [
    "",
    "a",
    "abc",
    "hello 42 world",
    "é",
    "aé",
    "naïve café — 日本語 😀 end",
    "😀" * 20 + "x",
    "a" * 17 + "é",
]
AT = [0, 1, 7, 8, 9, 15, 16, 17, 20, -1, -2, -8, -9]
ENDS = [0, 1, 7, 8, 9, 16, 20, 99, BIG, -1, -7, -99, -BIG - 1]
ROWS = [{"a": 1, "b": 2, "c": 3}, {"b": 5, "a": 4}]

CALLS = [
    *(("pick", (t, [i])) for t in TEXTS for i in [*AT, 99, -99, BIG, -BIG - 1]),
    *(("cut", (t, ENDS, ENDS)) for t in TEXTS),
    *((f, (t,)) for t in TEXTS for f in ("shrink", "changes_inside", "in_comprehension", "total")),
    *((f, (t,)) for t in TEXTS for f in ("ranges", "windows", "keeps")),
    *((f, (t,)) for t in TEXTS for f in ("characters", "rebuilt", "kept_characters")),
    *(
        (f, (t,))
        for t in [*TEXTS, "Aé9 \n'\\x²½Ⅷßǅ"]
        for f in ("used_after", "compared", "rebuilt")
    ),
    ("characters", ("Aé9 \n'\\x²½Ⅷßǅ\x1c\u2003{}",)),
    ("looked_up", ("aéa", {"a": 1, "é": 2})),
    ("looked_up", ("aéx", {"a": 1, "é": 2})),
    *(("counters", (n,)) for n in (0, 1, 7)),
    *(("division", (n,)) for n in (0, 1, -1, 7, -7, 8, -8, 12345, -12345, BIG, -BIG - 1)),
    ("depth", (100,)),
    *(("grows", (t, 30)) for t in TEXTS),
    ("lines", (TEXTS,)),
    ("shadowed", ("éa", ["xy", "éè"])),
    ("scores", ("abé", {"a": 1, "b": 2, "é": 3})),
    ("scores", ("ab'é", {"a": 1, "b": 2})),
    ("finds", ("café", "é")),
    ("finds", ("café", "z")),
    ("row_sum", (ROWS,)),
    ("row_sum", ([*ROWS, {"a": 1}],)),
    ("row_sums", ([[1, 2], [3]],)),
    ("row_sums", ([[1, 2], []],)),
    ("row_parts", ([{"a": [1, 2], "b": []}, {"a": []}],)),
    ("row_parts", ([{"b": [1]}],)),
    ("row_changes", ([[1, 2], [3]],)),
    ("row_kept", ([[1, 2], [3], [2, 2]],)),
    ("list_grows", (6,)),
]
