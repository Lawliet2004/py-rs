"""The compiler's two big classes are put together from mixins, which must not hide each other."""

from __future__ import annotations

import pytest

from pyrs.codegen.rust import _RustEmitter
from pyrs.frontend.typecheck import _FunctionLowerer


@pytest.mark.parametrize("cls", [_FunctionLowerer, _RustEmitter])
def test_no_method_is_defined_twice(cls: type) -> None:
    owners: dict[str, list[str]] = {}
    for part in cls.__mro__[:-1]:
        for name in vars(part):
            if not name.startswith("__"):
                owners.setdefault(name, []).append(part.__name__)
    assert {n: o for n, o in owners.items() if len(o) > 1} == {}
