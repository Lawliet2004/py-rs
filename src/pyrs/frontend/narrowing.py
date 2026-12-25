"""Flow-sensitive type narrowing helpers."""

from __future__ import annotations

import ast

from pyrs.frontend.types import (
    TYPE_MAP,
)
from pyrs.ir import (
    OptionalType,
    PyrsType,
    Type,
    UnionType,
)


class _NarrowingMixin:
    """Flow-sensitive type narrowing helpers."""

    def _extract_none_narrowing(self, test: ast.expr) -> tuple[str, bool] | None:
        """Detect `x is not None` -> (x, True) or `x is None` -> (x, False)."""
        if isinstance(test, ast.Compare) and len(test.ops) == 1 and len(test.comparators) == 1:
            op = test.ops[0]
            lhs, rhs = test.left, test.comparators[0]
            if isinstance(op, (ast.Is, ast.IsNot)):
                is_not = isinstance(op, ast.IsNot)
                if (
                    isinstance(lhs, ast.Name)
                    and isinstance(rhs, ast.Constant)
                    and rhs.value is None
                ):
                    if isinstance(self.var_types.get(lhs.id), OptionalType):
                        return (lhs.id, is_not)
                if (
                    isinstance(rhs, ast.Name)
                    and isinstance(lhs, ast.Constant)
                    and lhs.value is None
                ):
                    if isinstance(self.var_types.get(rhs.id), OptionalType):
                        return (rhs.id, is_not)
        if isinstance(test, ast.UnaryOp) and isinstance(test.op, ast.Not):
            inner = self._extract_none_narrowing(test.operand)
            if inner is not None:
                return (inner[0], not inner[1])
        return None

    def _extract_isinstance_narrowing(
        self, test: ast.expr
    ) -> tuple[str, tuple[PyrsType, ...], bool] | None:
        """Detect `isinstance(x, T)` or `isinstance(x, (A, B))` on a Union variable."""
        if (
            isinstance(test, ast.Call)
            and isinstance(test.func, ast.Name)
            and test.func.id == "isinstance"
            and len(test.args) == 2
            and isinstance(test.args[0], ast.Name)
        ):
            vname = test.args[0].id
            cur_ty = self.narrowed.get(vname, self.var_types.get(vname))
            if not isinstance(cur_ty, UnionType):
                return None
            raw_t = test.args[1]
            t_nodes = list(raw_t.elts) if isinstance(raw_t, ast.Tuple) else [raw_t]
            target_tys: list[PyrsType] = []
            for tn in t_nodes:
                if isinstance(tn, ast.Name):
                    if tn.id in TYPE_MAP and TYPE_MAP[tn.id] != Type.VOID:
                        target_tys.append(TYPE_MAP[tn.id])
                    elif tn.id in self.known_class_types:
                        target_tys.append(self.known_class_types[tn.id])
                    else:
                        return None
                else:
                    return None
            return (vname, tuple(target_tys), True)
        if isinstance(test, ast.UnaryOp) and isinstance(test.op, ast.Not):
            inner = self._extract_isinstance_narrowing(test.operand)
            if inner is not None:
                return (inner[0], inner[1], not inner[2])
        return None
