"""`bytes` and `bytearray`: numbers from 0 to 255, with the methods of text."""

from __future__ import annotations

import ast
import copy
from typing import Any

from pyrs.frontend.narrowing import place_key
from pyrs.ir import (
    ByteArrayType,
    BytesType,
    CallExpr,
    ConstExpr,
    Expr,
    ListLitExpr,
    ListType,
    MethodCallExpr,
    PyrsType,
    Type,
)

_LIST = ListType(Type.INT)
# method -> what it returns, None for the type it is called on
_WITH_BYTES: dict[str, PyrsType | None] = {
    "find": Type.INT,
    "rfind": Type.INT,
    "index": Type.INT,
    "count": Type.INT,
    "startswith": Type.BOOL,
    "endswith": Type.BOOL,
}
_CHANGED = frozenset({"strip", "lstrip", "rstrip", "upper", "lower"})


def is_bytes(ty: PyrsType) -> bool:
    return isinstance(ty, BytesType)


def _call(name: str, args: tuple[Expr, ...], ty: PyrsType) -> CallExpr:
    return CallExpr(f"bytes:{name}", args, ty, is_builtin=True)


class _BytesMixin:
    """Lowers operations on `bytes` and `bytearray`."""

    _err: Any
    _lower_expr: Any
    _lower_expr_or_none: Any
    _lower_iterable: Any
    _lower_place: Any
    _lower_bool_condition: Any

    @staticmethod
    def _bytes_constant(value: bytes) -> Expr:
        return ListLitExpr(tuple(ConstExpr(b, Type.INT) for b in value), BytesType(Type.INT))

    def _make_bytes(self, name: str, node: ast.Call, cur_init: set[str]) -> Expr:
        """`bytes(...)` and `bytearray(...)`."""
        ty: PyrsType = (BytesType if name == "bytes" else ByteArrayType)(Type.INT)
        if node.keywords or len(node.args) > 1:
            raise self._err(node, f"{name}() supports one argument here", hint="Use text.encode()")
        if not node.args:
            return ListLitExpr((), ty)
        given = self._lower_expr(node.args[0], cur_init)
        if given.ty == Type.INT:
            return _call("zeros", (given,), ty)
        if given.ty in (Type.STR, Type.FLOAT, Type.BOOL):
            raise self._err(node, f"{name}() needs bytes, a number or a list of numbers")
        if is_bytes(given.ty):
            return CallExpr("list", (given,), ty, is_builtin=True)
        items = self._lower_iterable(node.args[0], cur_init)
        if not isinstance(items.ty, ListType) or items.ty.elem != Type.INT:
            raise self._err(node, f"{name}() needs numbers, got '{given.ty}'")
        kind = "bytes" if name == "bytes" else "byte"
        return _call("from_items", (items, ConstExpr(kind, Type.STR)), ty)

    def _other_bytes(self, node: ast.expr, cur_init: set[str]) -> Expr:
        other: Expr = self._lower_expr(node, cur_init)
        if not is_bytes(other.ty):
            raise self._err(node, f"Expected bytes here, got '{other.ty}'")
        return other

    def _bytes_method(self, value: Expr, node: ast.Call, cur_init: set[str]) -> Expr:
        assert isinstance(node.func, ast.Attribute)
        name = node.func.attr
        shown = str(value.ty)
        args = node.args
        plain = not node.keywords
        if name in _WITH_BYTES and len(args) == 1 and plain:
            result = _WITH_BYTES[name]
            assert result is not None
            other = self._lower_expr(args[0], cur_init)
            if other.ty == Type.INT and name in ("find", "rfind", "index", "count"):
                one = _call("byte", (other,), Type.INT)
                other = ListLitExpr((one,), BytesType(Type.INT))
            if not is_bytes(other.ty):
                raise self._err(args[0], f"{shown}.{name}() needs bytes, got '{other.ty}'")
            return _call(name, (value, other), result)
        if name in _CHANGED and not args and plain:
            return _call(name, (value,), value.ty)
        if name in ("strip", "lstrip", "rstrip") and len(args) == 1 and plain:
            return _call(f"{name}_these", (value, self._other_bytes(args[0], cur_init)), value.ty)
        if name == "hex" and not args and plain:
            return _call("hex", (value,), Type.STR)
        if name == "copy" and not args and plain and isinstance(value.ty, ByteArrayType):
            return CallExpr("list", (value,), value.ty, is_builtin=True)
        if name == "decode" and plain and self._is_utf8(args):
            return _call("decode", (value,), Type.STR)
        if name == "replace" and len(args) == 2 and plain:
            old, new = (self._other_bytes(a, cur_init) for a in args)
            return _call("replace", (value, old, new), value.ty)
        if name == "split" and plain and len(args) < 2:
            parts = ListType(value.ty)
            if not args:
                return _call("words", (value,), parts)
            return _call("split", (value, self._other_bytes(args[0], cur_init)), parts)
        if name == "join" and len(args) == 1 and plain:
            items = self._lower_iterable(args[0], cur_init)
            if isinstance(items.ty, ListType) and is_bytes(items.ty.elem):
                return _call("join", (value, items), value.ty)
            raise self._err(args[0], f"{shown}.join() needs a list of bytes, got '{items.ty}'")
        if isinstance(value.ty, ByteArrayType) and plain:
            changed = self._change_bytes(name, value, node, cur_init)
            if changed is not None:
                return changed
        raise self._err(node, f"Unsupported use of {shown}.{name}()")

    @staticmethod
    def _is_utf8(args: list[ast.expr]) -> bool:
        if not args:
            return True
        name = args[0].value if isinstance(args[0], ast.Constant) else None
        return len(args) == 1 and str(name).lower() in ("utf-8", "utf8")

    def _change_bytes(
        self, name: str, value: Expr, node: ast.Call, cur_init: set[str]
    ) -> Expr | None:
        """The methods that change a `bytearray` in place."""
        assert isinstance(node.func, ast.Attribute)
        count = len(node.args)
        given: tuple[Expr, ...] = ()
        result = Type.VOID
        if name == "append" and count == 1:
            item = self._lower_expr(node.args[0], cur_init)
            if item.ty != Type.INT:
                raise self._err(node, f"bytearray.append() needs an 'int', got '{item.ty}'")
            given = (_call("byte", (item,), Type.INT),)
        elif name == "extend" and count == 1:
            given = (self._bytes_from(node.args[0], cur_init),)
        elif name == "pop" and count == 0:
            result = Type.INT
        elif name not in ("clear", "reverse") or count:
            return None
        self._lower_place(node.func.value, cur_init)
        if name == "pop":
            return MethodCallExpr(value, "pop_byte", (), result)
        return MethodCallExpr(value, name, given, result)

    def _bytes_from(self, node: ast.expr, cur_init: set[str]) -> Expr:
        """The values that are added to a `bytearray`."""
        given: Expr = self._lower_expr(node, cur_init)
        if is_bytes(given.ty):
            return CallExpr("list", (given,), ByteArrayType(Type.INT), is_builtin=True)
        items: Expr = self._lower_iterable(node, cur_init)
        if items.ty != _LIST:
            raise self._err(node, f"A bytearray holds numbers, got '{given.ty}'")
        return _call("from_items", (items, ConstExpr("byte", Type.STR)), ByteArrayType(Type.INT))

    def _store_byte(
        self, target: ast.Subscript, value: ast.expr, cur_init: set[str]
    ) -> MethodCallExpr | None:
        """`data[i] = value` if `data` is a `bytearray`."""
        if isinstance(target.slice, ast.Slice):
            return None
        owner = self._lower_place(target.value, cur_init)
        if not isinstance(owner.ty, ByteArrayType):
            return None
        index = self._lower_expr(target.slice, cur_init)
        item = self._lower_expr(value, cur_init)
        if index.ty != Type.INT or item.ty != Type.INT:
            raise self._err(target, "bytearray items need an 'int' as index and value")
        return MethodCallExpr(owner, "set_byte", (index, item), Type.VOID)

    def _byte_statement(self, node: ast.stmt, cur_init: set[str]) -> Expr | None:
        """Assignments that change a `bytearray`."""
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            target, value = node.targets[0], node.value
        elif isinstance(node, ast.AugAssign):
            target, value = node.target, node.value
        else:
            return None
        inside = isinstance(target, ast.Subscript)
        owner = target.value if isinstance(target, ast.Subscript) else target
        if place_key(owner) is None:
            return None
        read = copy.deepcopy(owner)
        read.ctx = ast.Load()  # type: ignore[attr-defined]
        ty = self._lower_expr_or_none(read, cur_init)
        if not isinstance(ty, ByteArrayType) or isinstance(node, ast.Assign) and not inside:
            return None
        if isinstance(target, ast.Subscript):
            if isinstance(node, ast.AugAssign):
                old = ast.Subscript(read, copy.deepcopy(target.slice), ast.Load())
                value = ast.BinOp(old, node.op, value)
                ast.fix_missing_locations(ast.copy_location(value, node))
            stored = self._store_byte(target, value, cur_init)
            if stored is not None:
                return stored
        elif isinstance(node, ast.AugAssign) and isinstance(node.op, ast.Add):
            if place_key(value) == place_key(owner):
                raise self._err(node, "Python cannot add a bytearray to itself in place")
            added = (self._bytes_from(value, cur_init),)
            return MethodCallExpr(self._lower_place(read, cur_init), "extend", added, Type.VOID)
        raise self._err(node, "This change of a bytearray is not supported")

    def _in_bytes(self, item: Expr, data: Expr, node: ast.AST) -> Expr:
        if item.ty == Type.INT:
            return _call("has", (data, item), Type.BOOL)
        if is_bytes(item.ty):
            return _call("contains", (data, item), Type.BOOL)
        raise self._err(node, f"Cannot look for '{item.ty}' in '{data.ty}'")

    def _int_conversion(self, node: ast.Call, cur_init: set[str]) -> Expr | None:
        """`int.from_bytes(data, "big")` and `n.to_bytes(4, "big")`."""
        func = node.func
        if not isinstance(func, ast.Attribute) or func.attr not in ("from_bytes", "to_bytes"):
            return None
        reads = func.attr == "from_bytes"
        if reads and ast.unparse(func.value) != "int":
            return None
        names = ("bytes", "byteorder") if reads else ("length", "byteorder")
        given = dict(zip(names, node.args, strict=False))
        given.update({k.arg: k.value for k in node.keywords if k.arg})
        if not given.keys() <= {*names, "signed"} or len(node.args) > 2:
            raise self._err(node, f"Unsupported arguments for {func.attr}()")
        order: Expr = ConstExpr("big", Type.STR)
        if "byteorder" in given:
            order = self._lower_expr(given["byteorder"], cur_init)
        signed: Expr = ConstExpr(False, Type.BOOL)
        if "signed" in given:
            signed = self._lower_bool_condition(given["signed"], cur_init)
        if order.ty != Type.STR:
            raise self._err(node, "byteorder must be 'little' or 'big'")
        if reads:
            if "bytes" not in given:
                raise self._err(node, "int.from_bytes() needs the bytes to read")
            data = self._other_bytes(given["bytes"], cur_init)
            return _call("to_int", (data, order, signed), Type.INT)
        number = self._lower_expr(func.value, cur_init)
        if number.ty != Type.INT:
            return None
        length: Expr = ConstExpr(1, Type.INT)
        if "length" in given:
            length = self._lower_expr(given["length"], cur_init)
        if length.ty != Type.INT:
            raise self._err(node, "The length for to_bytes() must be 'int'")
        return _call("of_int", (number, length, order, signed), BytesType(Type.INT))
