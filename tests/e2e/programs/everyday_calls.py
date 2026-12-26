CALLS = [
    ("looked_up", ("+*+", 3)),
    ("looked_up", ("+-", 3)),
    ("level", (1,)),
    ("level", (2,)),
    ("level", (3,)),
    *((name, (n,)) for name in ("with_none", "popped", "popped_list") for n in (0, 5)),
    ("grouped", (["a", "b", "a", "a"],)),
    ("grouped", ([],)),
    ("set_text", ([5, 70, 3, 5, 1],)),
]
