import itertools

S = ["", "abcabc", "héllo wörld", "aXbXc", "ab.py", "  a  b c ", "a,b,,c", "x\ty\tz\n1\t2", "日本語日本"]
CALLS = []
for s in S:
    for t in ("", "a", "abc", "本"):
        for a, b in itertools.product((-9, -2, 0, 1, 3, 50), (-3, 0, 2, 50)):
            CALLS.append(("finds", (s, t, a, b)))
        CALLS += [("index_from", (s, t, i)) for i in (-1, 0, 2, 40)]
    CALLS += [("pads", (s, n)) for n in range(-1, 14)]
    CALLS += [("splits", (s, n)) for n in range(-1, 5)] + [("repl", (s, n)) for n in range(-1, 4)]
    CALLS += [("multi", (s,)), ("classes", (s,))]
CALLS += [("set_ops", ({1,2,5}, [2,9])), ("set_ops", (set(), [])), ("set_preds", ({1,2},[1,2,3])), ("set_preds", ({1,2},[]))]
CALLS += [("tup", ((1,2,1), v)) for v in (1,2,3)]
CALLS += [("lst", ([1,2,3,1], v, a, b)) for v in (1,3) for a in (-9,-1,0,1,9) for b in (-1,0,4,9)]
CALLS += [("anyall", ([], [])), ("anyall", ([0,1],["","a"])), ("anyall", ([1],["x"])), ("keyed", ("ab","c")), ("keyed", ("ab","cd"))]
CALLS += [("kinds", (1,[1])), ("boolint", (True,)), ("upd", ({"a":5,"b":1},))]
