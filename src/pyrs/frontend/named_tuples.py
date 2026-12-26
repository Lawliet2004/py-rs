"""`NamedTuple` objects used as tuples: unpacking, constant indexes, `_replace` and `_asdict`.

The objects are compiled as structs, so every use becomes an access to the named fields.
"""

from __future__ import annotations

import ast
import copy

from pyrs.frontend.narrowing import place_key
from pyrs.frontend.types import ClassMeta
from pyrs.ir import ClassType, Expr, PyrsType


class _NamedTuplesMixin:
    """Part of `_FunctionLowerer`."""

    def _named_tuple(self, ty: PyrsType | None) -> ClassMeta | None:
        meta = self.module_classes.get(ty.name) if isinstance(ty, ClassType) else None
        return meta if meta is not None and meta.like_tuple else None

    def _named_tuple_part(
        self, node: ast.Subscript, owner: Expr, cur_init: set[str]
    ) -> Expr | None:
        """`p[0]` as `p.x`, and `p[:2]` as `(p.x, p.y)`."""
        meta = self._named_tuple(owner.ty)
        if meta is None or "__getitem__" in meta.methods:
            return None
        arity = getattr(node.value, "pyrs_arity", None)
        if arity is not None and arity != len(meta.fields):
            raise self._err(node.value, f"Cannot unpack '{meta.name}' into {arity} variables here")
        fields = [ast.Attribute(node.value, f.name, ast.Load()) for f in meta.fields]
        made: ast.expr
        try:
            if isinstance(node.slice, ast.Slice):
                bounds = (node.slice.lower, node.slice.upper, node.slice.step)
                part = slice(*(None if b is None else ast.literal_eval(b) for b in bounds))
                made = ast.Tuple(list(fields[part]), ast.Load())
                if not made.elts or place_key(node.value) is None:
                    raise self._err(node, f"Name the fields of '{meta.name}' here instead")
            else:
                made = fields[ast.literal_eval(node.slice)]
        except (ValueError, TypeError):
            raise self._err(
                node.slice, f"An index of '{meta.name}' must be a number, not an expression"
            ) from None
        except IndexError:
            raise self._err(node.slice, "tuple index out of range") from None
        ast.fix_missing_locations(ast.copy_location(made, node))
        return self._lower_expr(made, cur_init)

    def _unpacking_steps(self, node: ast.Assign, cur_init: set[str]) -> list[ast.Assign]:
        """`a, b = point` as `a, b = point.x, point.y`; other assignments stay as they are."""
        if not isinstance(node.targets[0], (ast.Tuple, ast.List)) or len(node.targets) != 1:
            return [node]
        if isinstance(node.value, (ast.Tuple, ast.List)):
            return [node]
        meta = self._named_tuple(self._lower_expr_or_none(node.value, cur_init))
        if meta is None or "__iter__" in meta.methods:
            return [node]
        steps: list[ast.Assign] = []
        source = node.value
        if place_key(source) is None:
            self.row_loops += 1
            name = f"__pyrs_item{self.row_loops}"
            steps.append(ast.Assign([ast.Name(name, ast.Store())], source))
            source = ast.Name(name, ast.Load())
        parts: list[ast.expr] = [
            ast.Attribute(copy.deepcopy(source), f.name, ast.Load()) for f in meta.fields
        ]
        steps.append(ast.Assign(node.targets, ast.Tuple(parts, ast.Load())))
        for step in steps:
            ast.fix_missing_locations(ast.copy_location(step, node))
        return steps

    def _named_tuple_method(self, node: ast.Call, cur_init: set[str]) -> Expr | None:
        """`p._replace(x=1)` and `p._asdict()`."""
        assert isinstance(node.func, ast.Attribute)
        if node.func.attr not in ("_replace", "_asdict"):
            return None
        source = node.func.value
        if self._named_tuple(self._lower_expr_or_none(source, cur_init)) is None:
            return None
        call = ast.copy_location(ast.Call(node.func, [source, *node.args], node.keywords), node)
        if node.func.attr == "_replace":
            return self._lower_replace(call, cur_init)
        return self._lower_as_parts("asdict", call, cur_init, None)
