CALLS = [("encode", ("abc cab!",)), ("decode", (".- -... zz",)), ("roman", (1994,)), ("misc", (3,)), ("misc", (25,)),
 ("bfs", ("a",)), ("bfs", ("zz",)), ("copies", ()), ("trace", ([[1,2],[3,4]],)), ("use_last", ([1,2],)), ("use_last", ([],)),
 ("spread", ([1,2],{5},{"a":1,"z":0})), ("fmt", (7, 2.345))]
CALLS += [(f, (k,)) for f in ("raising", "catching") for k in range(6)]
