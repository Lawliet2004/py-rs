inf = float("inf")
CALLS = [("ints", (1, 0, k)) for k in range(5)] + [("floats", (1.0, 0.0, k)) for k in range(4)]
CALLS += [("floats", (2.0, 1.0, 4)), ("floats", (-2.0, 3.0, 4)), ("floats", (2.0, -3.5, 4))]
CALLS += [("maths", (x, k)) for k in range(14) for x in (-1.5, 1000.0, inf, -inf, -0.0, -1e300)]
