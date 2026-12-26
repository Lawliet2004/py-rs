"""Programs that would behave differently when compiled must be refused, not compiled."""

from __future__ import annotations

from pathlib import Path

import pytest

from pyrs.errors import PyrsCompileError
from pyrs.frontend.parser import parse_source
from pyrs.frontend.typecheck import lower_module

HEAD = """from __future__ import annotations
from collections import deque
from collections.abc import Iterator
from dataclasses import dataclass
"""


def _cases() -> list[tuple[str, str]]:
    found: list[tuple[str, str]] = []
    for path in sorted((Path(__file__).parent / "refused").glob("*.txt")):
        for part in path.read_text(encoding="utf-8").split("# --- ")[1:]:
            name, _, source = part.partition("\n")
            found.append((name, source))
    return found


@pytest.mark.parametrize(("name", "source"), _cases(), ids=[n for n, _ in _cases()])
def test_refused(name: str, source: str) -> None:
    with pytest.raises(PyrsCompileError):
        lower_module(parse_source(HEAD + source), module_name="refused")
