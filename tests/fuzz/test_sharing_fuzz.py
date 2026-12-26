"""Random programs in which several names share lists and objects.

Compiled code keeps separate copies where CPython shares one object. The compiler must reject every
program in which that could be noticed, so each program it accepts has to behave like CPython.
"""

from __future__ import annotations

import random
import re
import runpy
from pathlib import Path
from typing import Any

import pytest

from pyrs import PyrsCompileError, build_file
from pyrs.builder.loader import load_extension
from pyrs.frontend.parser import parse_source
from pyrs.frontend.typecheck import lower_module

HELPERS = """
from collections import defaultdict, deque
from itertools import chain, combinations


class P:
    def __init__(self, x: int) -> None:
        self.x = x
        self.tags = [x]
    def bump(self) -> None:
        self.x += 1
    def tag(self, t: int) -> None:
        self.tags.append(t)
    def __repr__(self) -> str:
        return f"P({self.x}, {self.tags})"


class S:
    def __init__(self, p: P) -> None:
        self.ps: list[P] = [p]
        self.n = 0
    def add(self, p: P) -> None:
        self.ps.append(p)
    def count(self) -> None:
        self.n += 1
    def move(self) -> None:
        self.ps[-1].x += 1
    def first(self) -> P:
        return self.ps[0]
    def __repr__(self) -> str:
        return f"S({self.ps}, {self.n})"


def _id(r: list[int]) -> list[int]:
    return r


def _push(r: list[int], v: int) -> None:
    r.append(v)


def _wrap(r: list[int]) -> list[list[int]]:
    return [r]


def _pair(r: list[int], s: list[int]) -> list[list[int]]:
    return [r, s]


def _put(g: list[list[int]], r: list[int]) -> None:
    g.append(r)


def _set(g: list[list[int]], v: int) -> None:
    g[0][0] = v


def _pick(r: list[int], s: list[int], c: bool) -> list[int]:
    return r if c else s


def _queue(r: list[int], w: deque[list[int]]) -> deque[list[int]]:
    w.append(r)
    return w
"""

NAMES = {"row": ["a", "b", "c"], "grid": ["g", "h"], "p": ["p", "q"], "s": ["s", "t"]}
NAMES |= {"queue": ["u", "w"], "table": ["d", "e"]}
TYPES = {"row": "list[int]", "grid": "list[list[int]]", "p": "P", "s": "S"}
TYPES |= {"queue": "deque[list[int]]"}
# {row}, {grid}, {p}, {s}: a variable; {+row}, {+p}: an expression; {n}, {k}: a small number
EXPRESSIONS = {
    "row": """{row}|{row}|[{n}]|{grid}[0]|{row}.copy()|_id({row})|{row} + {row}|{grid}.pop()
        |_pick({row}, {row}, {p}.x > 3)|({row} if {p}.x > 2 else {row})|{p}.tags|max({grid})
        |{row}[:]|{queue}.popleft()|{queue}[0]|{table}[{k}]|{table}[{k}]|{table}.get({k}, {row})""",
    "grid": """{grid}|[{row}]|[{row}, {row}]|{grid}[:]|_wrap({row})|_pair({row}, {row})
        |{grid} + {grid}|[x for x in {grid}]|[{row} for _ in range(2)]|list({grid})
        |sorted({grid})|[x.copy() for x in {grid}]|[[{n}]]|list({queue})|[x for x in {queue}]
        |list({table}.values())|list(chain({grid}, {grid}))
        |[x for x, _ in combinations({grid}, 2)]""",
    "queue": """{queue}|deque({grid})|deque([{row}])|deque([{row}, {row}])|{queue}.copy()
        |deque({queue})|_queue({row}, {queue})""",
    "p": "{p}|P({n})|{s}.first()|{s}.ps[0]|{s}.ps.pop()",
    "s": "{s}|S({p})|S({p})",
}
STATEMENTS = """{row} = {+row}|{row} = {+row}|{row} = {+row}|{grid} = {+grid}|{grid} = {+grid}
    |{p} = {+p}|{s} = {+s}|a, b = b, a|c, a = {+row}, {+row}|{row}.append({n})|{row}[0] = {n}
    |{row} += [{n}]|_push({row}, {n})|{grid}.append({+row})|{grid}[0] = {+row}
    |{grid}[0].append({n})|{grid}[-1][0] = {n}|_put({grid}, {+row})|_set({grid}, {n})
    |{grid}.extend({grid})|_push({grid}[0], {n})|{p}.bump()|{p}.x = {n}|{p}.tag({n})
    |{p}.tags = {+row}|{p}.tags.append({n})|{s}.add({+p})|{s}.count()|{s}.move()
    |{s}.ps.append({+p})|{s}.ps[0].bump()|{s}.ps[0].tags.append({n})|{queue} = {+queue}
    |{queue}.append({+row})|{queue}.appendleft({+row})|{queue}.extend({grid})|{queue}.rotate(1)
    |{queue}[0].append({n})|{queue}[-1] = {+row}|{queue}.extendleft({queue})
    |{table}[{k}].append({n})|{table}[{k}].append({n})|{table}[{k}] = {+row}
    |{table}[{k}] += {row}|{grid}.append({table}[{k}])|{table}[{k}].extend({row})"""
TABLES = [
    "d: defaultdict[int, list[int]] = defaultdict(list)",
    "e: defaultdict[int, list[int]] = defaultdict(list)",
]
SIGNATURE = "a: list[int], b: list[int], g: list[list[int]], p: P, s: S, out: list[str]"


class Generator:
    def __init__(self, seed: int) -> None:
        self.rng = random.Random(seed)

    def fill(self, choices: str) -> str:
        def part(m: re.Match[str]) -> str:
            key = m[1]
            if key == "n":
                return str(self.rng.randint(1, 9))
            if key == "k":
                return str(self.rng.randint(0, 2))
            if key.startswith("+"):
                return self.fill(EXPRESSIONS[key[1:]])
            return self.rng.choice(NAMES[key])

        template = self.rng.choice(choices.split("|")).strip()
        return re.sub(r"\{([+\w]+)\}", part, template)

    def show(self) -> str:
        shown = "{row}|{grid}|{s}|{queue}|sorted({table}.items())"
        return f"out.append(str({self.fill(shown)}))"

    def block(self, depth: int) -> list[str]:
        lines: list[str] = []
        for _ in range(self.rng.randint(1, 3)):
            kind = self.rng.random()
            if depth < 2 and kind < 0.24:
                head = f"for i{depth} in range(2):" if kind < 0.12 else self.fill("if {p}.x > {n}:")
                lines += [head, *("    " + line for line in self.block(depth + 1))]
            else:
                lines.append(self.show() if kind < 0.45 else self.fill(STATEMENTS))
        return lines

    def function(self, head: str, *parts: list[str]) -> str:
        return head + "\n" + "".join(f"    {line}\n" for part in parts for line in part)

    def program(self, i: int) -> str:
        rng = self.rng
        start = [
            rng.choice(["c = a", "c = b", "c = g[0]", "c = a.copy()", "c = p.tags"]),
            rng.choice(["h = g", "h = [a, b]", "h = g[:]", "h = [a.copy()]"]),
            rng.choice(["q = p", "q = P(3)", "q = s.first()"]),
            rng.choice(["t = s", "t = S(p)", "t = S(P(2))"]),
            rng.choice(["u = deque(g)", "u = deque([a, b])", "u = deque([[5], [6]])"]),
            rng.choice(["w = u", "w = u.copy()", "w = deque([a])", "w = deque([[1]])"]),
            *TABLES,
        ]
        kind = rng.choice([*TYPES, "None"])
        end = [] if kind == "None" else [f"return {self.fill(EXPRESSIONS[kind])}"]
        helper = self.function(
            f"def _h{i}({SIGNATURE}) -> {TYPES.get(kind, 'None')}:", start, self.block(1), end
        )
        call = self.fill(f"_h{i}({{row}}, {{row}}, {{grid}}, {{p}}, {{s}}, out)")
        use = call if kind == "None" else f"{rng.choice(NAMES[kind])} = {call}"
        first = {
            "a": rng.choice(["xs", "xs.copy()", "[7]"]),
            "g": rng.choice(["gs", "gs.copy()", "[[7], [8]]"]),
        }
        fresh = {"row": "[{n}]", "grid": "[[{n}], [{n}]]", "p": "P({n})", "s": "S(P({n}))"}
        fresh["queue"] = "deque([[{n}], [{n}]])"
        start = ["out: list[str] = []"] + [
            f"{name}: {TYPES[t]} = {first.get(name) or self.fill(fresh[t])}"
            for t, names in NAMES.items()
            if t in fresh
            for name in names
        ]
        start += TABLES
        main = self.function(
            f"def f{i}(xs: list[int], gs: list[list[int]]) -> list[str]:",
            start,
            self.block(1),
            [use],
            self.block(0),
            [self.show() for _ in range(3)],
            ["return out"],
        )
        return helper + "\n\n" + main


def _run(fn: Any) -> tuple[Any, ...]:
    args = [4, 5], [[1, 2], [3]]
    try:
        return "ok", fn(*args), args
    except Exception as exc:
        return "raises", type(exc).__name__, str(exc), args


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_accepted_programs_match_cpython(seed: int, tmp_path: Path) -> None:
    generator = Generator(seed)
    accepted: dict[str, str] = {}
    for i in range(150):
        program = generator.program(i)
        try:
            lower_module(parse_source(HELPERS + "\n\n" + program), module_name="m")
        except PyrsCompileError:
            continue
        accepted[f"f{i}"] = program
    assert len(accepted) > 15, "nearly everything is rejected, so this tests nothing"
    source = tmp_path / f"sharing_{seed}.py"
    source.write_text("\n\n".join([HELPERS, *accepted.values()]), encoding="utf-8")
    artifact = build_file(source, output_dir=tmp_path / "out")
    compiled = load_extension(artifact.module_name, artifact.so_path)
    original = runpy.run_path(str(source))
    for name, program in accepted.items():
        assert _run(getattr(compiled, name)) == _run(original[name]), program
