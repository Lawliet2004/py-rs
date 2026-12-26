"""Values and objects that cross the Python boundary must look the same from both sides.

`boundary/NAME.py` is compiled; each expression of `CALLS[NAME]` is evaluated with the names of the
compiled module and with those of the original one.
"""

from __future__ import annotations

import runpy
from pathlib import Path

import pytest

from pyrs.builder.loader import load_extension
from pyrs.decorator import build_file

SOURCES = Path(__file__).parent / "boundary"
KEYS = "make_keys((1, 2, 0), frozenset([b'\\xff']))"
HOLDER = "make_holder({Color.BLUE}, {Point(3, 'p')})"
NESTED_TYPES = [
    "version_key(1, (2, 0, 0))",
    f"{KEYS}.version",
    f"{KEYS}.words",
    f"{KEYS}.table",
    f"read_keys({KEYS})",
    f"{KEYS} == {KEYS}",
    f"hash({KEYS}) == hash({KEYS})",
    "make_keys((), frozenset())",
    HOLDER,
    f"same_holder({HOLDER}) == {HOLDER}",
    "same_holder(Holder({Color.RED}, set(), {(Color.RED, 2)}, frozenset([(1,)]), {None}))",
    "same_holder(Holder(set(), {Point(1, 'x')}, set(), frozenset(), {Color.RED})).maybe",
    "by_group({frozenset([b'a']): 1, frozenset(): 2})",
    # CPython compares and hashes objects by the tuple of their fields.
    "Rank(1) < Rank(2), Rank(2) <= Rank(1), Rank(1) >= Rank(1)",
    "Rank(None) < Rank(1)",
    "Rank(None) <= Rank(None)",
    "Rank(1, frozenset(['a'])) > Rank(1, frozenset(['b']))",
    "Rank(1) < 3",
    "same_level(Rank(None), Rank(None))",
    "hash(Rank(1)), hash(Reading(1.5, 2)), hash(Reading(2.0, 7))",
    "Reading(1.0, 2) == Reading(1.0, 2), Reading(1.0, 2) == Reading(1.0, '2')",
    "len({Token('a'), Token('a')})",
    "describe(Reading(1.0, 'x'), Token('t'))",
    "smallest([Entry((2, 'a'), b'x'), Entry((1, 'b'), b'y'), Entry((1, 'b'), b'a')])",
    "Entry((1, 'a'), b'') < Entry((1, 'b'), b'')",
]
NAMED_TUPLES = [
    *("g(3)", "loop(5)", "words('bb a cc ddd')", "misc(P(2))", "swap(P(1), P(2))", "f(P(1))"),
    "table({'a': Word('q', 2), 'b': Word('', 3)})",
    "first([Word('ab', 2), Word('c', 1)])",
    *("tuple(P(1))", "P(1)[0]", "P(1)[-1]", "P(1)[0:1]", "P(1)[5]", "len(P(1))", "1 in P(1)"),
    *("P(1) == (1, 2.0)", "P(1) != P(1)", "P(1) < P(2)", "P(1) >= (1, 3.0)", "P(1) < 3"),
    *("P(1) == 5", "hash(P(1)) == hash((1, 2.0))", "{P(1): 1}[(1, 2.0)]"),
    *("P(1)._asdict()", "P(1)._replace(x=5)", "P._fields", "(lambda x, y: x)(*P(1))"),
]
CALLS = {"nested_types": NESTED_TYPES, "named_tuples": NAMED_TUPLES}


def _value(call: str, names: dict[str, object]) -> str:
    try:
        return repr(eval(call, dict(names)))
    except (TypeError, IndexError) as exc:
        # Python names extension types together with their module.
        text = f"{type(exc).__name__}: {exc}"
        return text.replace("nested_types.", "").replace("named_tuples.", "")


@pytest.mark.parametrize("name", CALLS)
def test_objects_look_the_same(name: str, tmp_path: Path) -> None:
    source = SOURCES / f"{name}.py"
    artifact = build_file(source, output_dir=tmp_path)
    compiled = vars(load_extension(artifact.module_name, artifact.so_path))
    original = runpy.run_path(str(source))
    for call in CALLS[name]:
        assert _value(call, compiled) == _value(call, original), call
