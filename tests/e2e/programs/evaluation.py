"""Every call runs exactly once and in order, also where its value is known or not used."""

from __future__ import annotations


def _add(out: list[int], x: int) -> None:
    out.append(x)
def _maybe(out: list[int], x: int) -> int | None:
    out.append(x)
    return None if x < 5 else x
def _yes(out: list[int], x: int) -> bool:
    out.append(x)
    return x % 2 == 0
class _Box:
    def __init__(self) -> None:
        self.items: list[int] = []
    def put(self, x: int) -> None:
        self.items.append(x)
    def also(self, x: int) -> None:
        return self.put(x)
def _maybe_int(out: list[int]) -> int:
    out.append(6)
    return 1
def _n(out: list[int], x: int) -> int:
    out.append(x)
    return x
def _g_ret_if(o: list[int], n: int) -> None:
    return _add(o, 1) if n > 0 else _add(o, 2)
def f_ret_if(n: int) -> list[int]:
    o = [n]
    _g_ret_if(o, n)
    return o
def _g_ret_method(o: list[int], n: int) -> None:
    b = _Box()
    b.also(n)
    return o.extend(b.items)
def f_ret_method(n: int) -> list[int]:
    o = [n]
    _g_ret_method(o, n)
    return o
def _g_ret_sort(o: list[int], n: int) -> None:
    o += [3, 1, 2]
    return o.sort()
def f_ret_sort(n: int) -> list[int]:
    o = [n]
    _g_ret_sort(o, n)
    return o
def _g_ret_print(o: list[int], n: int) -> None:
    return print(n)
def f_ret_print(n: int) -> list[int]:
    o = [n]
    _g_ret_print(o, n)
    return o
def _g_ret_try(o: list[int], n: int) -> None:
    try:
        return _add(o, 1 // n)
    except ZeroDivisionError:
        return _add(o, -1)
    finally:
        o.append(9)
def f_ret_try(n: int) -> list[int]:
    o = [n]
    _g_ret_try(o, n)
    return o
def _g_ret_loop(o: list[int], n: int) -> None:
    for i in range(5):
        if i == n:
            return _add(o, i)
    return _add(o, 77)
def f_ret_loop(n: int) -> list[int]:
    o = [n]
    _g_ret_loop(o, n)
    return o
def _g_ret_match(o: list[int], n: int) -> None:
    match n:
        case 0:
            return _add(o, 1)
        case _:
            return _add(o, 2)
def f_ret_match(n: int) -> list[int]:
    o = [n]
    _g_ret_match(o, n)
    return o
def f_ret_lambda(n: int) -> list[int]:
    o = [n]
    h = lambda k: _add(o, k)
    h(n)
    h(4)
    return o
def f_ret_nested(n: int) -> list[int]:
    o = [n]
    def go(k: int) -> None:
        if k == 0:
            return None
        o.append(k)
        return go(k - 1)
    go(n)
    return o
def f_is_none(n: int) -> list[int]:
    o = [n]
    if _add(o, 1) is None:
        o.append(5)
    return o
def f_is_not_none(n: int) -> list[int]:
    o = [n]
    if _maybe(o, n) is not None:
        o.append(5)
    if _maybe(o, n + 5) is not None:
        o.append(6)
    return o
def f_if_stmt(n: int) -> list[int]:
    o = [n]
    _add(o, 1) if n > 0 else _add(o, 2)
    return o
def f_list_stmt(n: int) -> list[int]:
    o = [n]
    [_add(o, i) for i in range(n)]
    return o
def f_list_len(n: int) -> list[int]:
    o = [n]
    k = len([_add(o, i) for i in range(n)])
    o.append(k)
    return o
def f_gen_any(n: int) -> list[int]:
    o = [n]
    o.append(1 if any(_yes(o, i) for i in range(1, 4)) else 0)
    return o
def f_compare_chain(n: int) -> list[int]:
    o = [n]
    o.append(1 if 0 < len(o) + _maybe_int(o) < 9 else 0)
    return o
def f_isinstance(n: int) -> list[int]:
    o = [n]
    if isinstance(_yes(o, 1), bool):
        o.append(4)
    return o
def f_unused(n: int) -> list[int]:
    o = [n]
    _yes(o, 1)
    _maybe(o, 2)
    len(o)
    o[0] if o else None
    return o
def f_mult0(n: int) -> list[int]:
    o = [n]
    o.append(0 * len([_yes(o, i) for i in range(2)]))
    return o
def f_len_tuple(n: int) -> list[int]:
    o = [n]
    o.append(len((_yes(o, 1), _yes(o, 2))))
    return o
def f_walrus(n: int) -> list[int]:
    o = [n]
    if (y := _maybe(o, n + 4)) is None:
        o.append(1)
    else:
        o.append(y)
    return o
def f_assert_msg(n: int) -> list[int]:
    o = [n]
    assert _add(o, 1) is None, 'x'
    return o
def f_dict_val(n: int) -> list[int]:
    o = [n]
    d = {1: _yes(o, 1), 1: _yes(o, 2)}
    o.append(len(d))
    return o
def f_in_tuple(n: int) -> list[int]:
    o = [n]
    o.append(1 if 3 in (_n(o, 3), _n(o, 4)) else 0)
    return o
def f_min_(n: int) -> list[int]:
    o = [n]
    o.append(min(_n(o, 3), _n(o, 4)))
    return o
def f_slice_(n: int) -> list[int]:
    o = [n]
    xs = [1, 2, 3][_n(o, 0):_n(o, 2)]
    o.append(len(xs))
    return o
def f_range_(n: int) -> list[int]:
    o = [n]
    for i in range(_n(o, 1), _n(o, 3), _n(o, 1)):
        o.append(i)
    return o
def f_empty_loop(n: int) -> list[int]:
    o = [n]
    for _ in [_n(o, 1), _n(o, 2)]:
        pass
    return o
def f_while_(n: int) -> list[int]:
    o = [n]
    while _yes(o, len(o)):
        pass
    return o
def f_const_if(n: int) -> list[int]:
    o = [n]
    if True or _yes(o, 1):
        o.append(1)
    if False and _yes(o, 1):
        o.append(1)
    return o
def f_del_(n: int) -> list[int]:
    o = [n]
    d = {1: 2}
    del d[_n(o, 1)]
    o.append(len(d))
    return o
def f_truth_tuple(n: int) -> list[int]:
    o = [n]
    if (_n(o, 1), _n(o, 2)):
        o.append(3)
    return o
def f_bool_tuple(n: int) -> list[int]:
    o = [n]
    o.append(1 if bool((_n(o, 1), 2)) else 0)
    return o
def f_opt_method(n: int) -> list[int]:
    o = [n]
    if _maybe(o, n + 4) is None:
        o.append(5)
    return o
def f_is_none_opt2(n: int) -> list[int]:
    o = [n]
    a = _maybe(o, 5) is not None and _maybe(o, 1) is None
    o.append(1 if a else 2)
    return o
def f_cmp_opt(n: int) -> list[int]:
    o = [n]
    if _maybe(o, 7) == 7:
        o.append(5)
    return o
def f_opt_or(n: int) -> list[int]:
    o = [n]
    o.append(_maybe(o, 7) or 3)
    o.append(_maybe(o, 1) or 3)
    return o
def f_once_index(n: int) -> list[int]:
    o = [n]
    o[_n(o, 0)] += 5
    return o
def f_once_dict(n: int) -> list[int]:
    o = [n]
    d = {1: 1}
    d[_n(o, 1)] += 5
    o.append(d[1])
    return o
def f_once_neg(n: int) -> list[int]:
    o = [n]
    xs = [1, 2, 3]
    o.append(xs[-_n(o, 1)])
    return o
def f_once_cmp(n: int) -> list[int]:
    o = [n]
    o.append(1 if 0 < _n(o, 2) < 5 else 0)
    return o
def f_once_mod(n: int) -> list[int]:
    o = [n]
    o.append(_n(o, 7) % _n(o, 3) + _n(o, 7) // _n(o, 2))
    return o
def f_once_pow(n: int) -> list[int]:
    o = [n]
    o.append(_n(o, 3) ** 2 + abs(_n(o, -3)))
    return o
def f_once_minmax(n: int) -> list[int]:
    o = [n]
    o.append(max(_n(o, 3), 2, _n(o, 9)))
    return o
def f_once_slice(n: int) -> list[int]:
    o = [n]
    o.append(len([1, 2, 3, 4][_n(o, 1):]))
    return o
def f_once_mul(n: int) -> list[int]:
    o = [n]
    xs = [0] * _n(o, 2)
    o.append(len(xs))
    return o
def f_once_fstr(n: int) -> list[int]:
    o = [n]
    s = f'{_n(o, 2):>3}{_n(o, 1)}'
    o.append(len(s))
    return o
def f_once_round(n: int) -> list[int]:
    o = [n]
    o.append(round(_n(o, 2) / 2))
    o.append(int(str(_n(o, 5))))
    return o
def f_once_divmod(n: int) -> list[int]:
    o = [n]
    a, b = divmod(_n(o, 9), _n(o, 4))
    o.append(a * b)
    return o
def f_once_swap(n: int) -> list[int]:
    o = [n]
    a, b = _n(o, 1), _n(o, 2)
    a, b = b, a
    o.append(a - b)
    return o
def f_once_ternary(n: int) -> list[int]:
    o = [n]
    o.append(_n(o, 1) if _yes(o, 2) else _n(o, 3))
    return o
def f_once_in(n: int) -> list[int]:
    o = [n]
    o.append(1 if _n(o, 1) in [_n(o, 1), 2] else 0)
    return o
def f_once_get(n: int) -> list[int]:
    o = [n]
    o.append({1: 2}.get(_n(o, 1), _n(o, 9)))
    return o
def f_once_setdef(n: int) -> list[int]:
    o = [n]
    d: dict[int, list[int]] = {}
    d.setdefault(_n(o, 1), []).append(_n(o, 2))
    o.append(len(d))
    return o
def f_once_insert(n: int) -> list[int]:
    o = [n]
    xs = [1]
    xs.insert(_n(o, 0), _n(o, 5))
    o.append(xs[0])
    return o
def f_once_starred(n: int) -> list[int]:
    o = [n]
    a, *b = [_n(o, 1), _n(o, 2), 3]
    o.append(a + len(b))
    return o
def f_once_chain(n: int) -> list[int]:
    o = [n]
    a = b = _n(o, 1)
    o.append(a + b)
    return o
def f_once_sorted(n: int) -> list[int]:
    o = [n]
    o.append(sorted([3, 1], key=lambda v: _n(o, v))[0])
    return o
def f_attr(n: int) -> list[int]:
    o = [n]
    b = _Box()
    b.also(_n(o, 5))
    o.append(len(b.items))
    return o
def either(n: int) -> list[str]:
    a = _word(n)
    return [a or "none", _word(n) or "none", _word(0) or _word(n) or "none"]
def _word(n: int) -> str | None:
    return str(n) if n else None
def _fill(out: list[int]) -> None:
    out.append(1)
def _via(out: list[int]) -> None:
    return _fill(out)
def via(n: int) -> list[int]:
    out = [n]
    _via(out)
    return out
