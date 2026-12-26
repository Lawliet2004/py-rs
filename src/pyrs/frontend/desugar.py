"""AST-to-AST rewrites that express richer Python syntax through a smaller core.

The pass runs before type checking, so every rewrite must be valid for any operand types. Where a
faithful rewrite is impossible it raises a compile error instead of changing the program's meaning.
Generated names start with `__pyrs_`, which user code cannot use.
"""

from __future__ import annotations

import ast
import copy
import re
import string

from pyrs.errors import PyrsCompileError
from pyrs.frontend.bounded import bound_deques
from pyrs.frontend.decorators import rewrite_nested_caches
from pyrs.frontend.default_dicts import rewrite_default_dicts
from pyrs.frontend.function_values import LambdaHoister
from pyrs.frontend.grouping import mark_groupby, mark_groups_in
from pyrs.frontend.import_names import full_name, imported_names
from pyrs.frontend.parser import ParsedSource
from pyrs.frontend.scopes import Substitute, box_nonlocals, target_names
from pyrs.frontend.types import _make_compile_error

RESERVED_PREFIX = "__pyrs_"

# Builtins that consume a whole iterable, so a generator argument may be materialised first.
_EAGER_CONSUMERS = frozenset(
    "min max sorted list tuple set frozenset dict sum bytes bytearray".split()
)

_PERCENT_RE = re.compile(
    r"%(?:(?P<pct>%)|(?P<flags>[-0+ ]*)(?P<width>\d*)(?P<prec>\.\d+)?(?P<conv>[sdifegEGxXor]))"
)


def _name(ident: str, *, store: bool = False) -> ast.Name:
    return ast.Name(id=ident, ctx=ast.Store() if store else ast.Load())


def _call(func: str, *args: ast.expr) -> ast.Call:
    return ast.Call(func=_name(func), args=list(args), keywords=[])


def _index(value: ast.expr, i: int) -> ast.Subscript:
    return ast.Subscript(value=value, slice=ast.Constant(i), ctx=ast.Load())


def _as_load(target: ast.expr) -> ast.expr:
    """Copy of an assignment target usable as an expression."""
    out = copy.deepcopy(target)
    for n in ast.walk(out):
        if isinstance(n, (ast.Name, ast.Subscript, ast.Attribute, ast.Starred)):
            n.ctx = ast.Load()
    return out


def _has_call(node: ast.AST) -> bool:
    return any(isinstance(n, (ast.Call, ast.NamedExpr)) for n in ast.walk(node))


_PURE_CALLS = frozenset(
    {"int", "float", "str", "bool", "len", "abs", "ord", "chr", "round", "repr", "min", "max"}
    | {
        "sum",
        "sorted",
        "list",
        "tuple",
        "set",
        "dict",
        "range",
        "divmod",
        "pow",
        "hex",
        "bin",
        "oct",
    }
)
_PURE_METHODS = frozenset(
    {"strip", "lstrip", "rstrip", "lower", "upper", "split", "get", "isdigit", "isalpha", "join"}
    | {"startswith", "endswith", "replace", "items", "keys", "values", "copy", "title", "count"}
)


def _is_pure(node: ast.AST) -> bool:
    """Whether evaluating `node` early can only change when an exception is raised."""
    for n in ast.walk(node):
        if isinstance(n, ast.Call):
            f = n.func
            known = isinstance(f, ast.Name) and f.id in _PURE_CALLS
            if not known and not (isinstance(f, ast.Attribute) and f.attr in _PURE_METHODS):
                return False
    return True


def has_own_break(body: list[ast.stmt]) -> bool:
    """Whether `body` contains a `break` that leaves the enclosing loop."""
    for s in body:
        if isinstance(s, ast.Break):
            return True
        if isinstance(s, (ast.For, ast.While)):
            if has_own_break(s.orelse):
                return True
        elif isinstance(s, (ast.If, ast.With)):
            if has_own_break(s.body) or has_own_break(getattr(s, "orelse", [])):
                return True
        elif isinstance(s, ast.Try):
            blocks = [s.body, s.orelse, s.finalbody, *(h.body for h in s.handlers)]
            if any(has_own_break(b) for b in blocks):
                return True
    return False


# Builtin types whose class pattern `int(n)` captures the subject itself.
_SELF_MATCHING = frozenset({"int", "float", "bool", "str", "list", "dict", "set", "tuple"})


class _ExprRewriter(ast.NodeTransformer):
    """Rewrites that stay inside one expression."""

    def __init__(self, owner: Desugarer) -> None:
        self.owner = owner
        self._key_param = ""

    def visit_Lambda(self, node: ast.Lambda) -> ast.expr:
        self.generic_visit(node)
        return node

    # --- comprehensions ---

    def _bind_target(self, gen: ast.comprehension, *uses: ast.AST) -> list[ast.AST]:
        """Give `gen` a plain-name target and rewrite `uses` in terms of it."""
        if isinstance(gen.target, ast.Name):
            return list(uses)
        tmp = self.owner.fresh("u")
        mapping: dict[str, ast.expr] = {}

        def bind(target: ast.expr, path: ast.expr) -> None:
            if isinstance(target, ast.Name):
                mapping[target.id] = path
            elif isinstance(target, (ast.Tuple, ast.List)):
                # The arity travels with the node so that the type checker can verify it.
                path.pyrs_arity = len(target.elts)  # type: ignore[attr-defined]
                for i, elt in enumerate(target.elts):
                    bind(elt, _index(copy.deepcopy(path), i))
            else:
                raise self.owner.err(target, "Unsupported comprehension target")

        bind(gen.target, _name(tmp))
        gen.target = ast.copy_location(_name(tmp, store=True), gen.target)
        sub = Substitute(mapping)
        gen.ifs = [sub.visit(c) for c in gen.ifs]
        return [sub.visit(u) for u in uses]

    def _simplify(self, node: ast.ListComp | ast.SetComp | ast.GeneratorExp) -> ast.expr:
        """Reduce to nested single-generator comprehensions with at most one filter."""
        gens = node.generators
        if any(g.is_async for g in gens):
            raise self.owner.err(node, "Async comprehensions are not supported")
        if len(gens) > 1:
            inner = ast.copy_location(ast.ListComp(elt=node.elt, generators=gens[1:]), node)
            outer = ast.copy_location(ast.ListComp(elt=inner, generators=gens[:1]), node)
            flat: ast.expr = _call("__flatten", self._simplify_nested(outer))
            return _call("set", flat) if isinstance(node, ast.SetComp) else flat
        gen = gens[0]
        self._materialise(gen)
        node.elt = self._bind_target(gen, node.elt)[0]  # type: ignore[assignment]
        if len(gen.ifs) > 1:
            gen.ifs = [ast.copy_location(ast.BoolOp(op=ast.And(), values=gen.ifs), node)]
        return node

    def _simplify_nested(self, node: ast.ListComp) -> ast.expr:
        out = self._simplify(node)
        assert isinstance(out, ast.ListComp)
        if isinstance(out.elt, ast.ListComp):
            out.elt = self._simplify(out.elt)
        return out

    def generic_visit(self, node: ast.AST) -> ast.AST:
        if isinstance(node, ast.ListComp | ast.SetComp | ast.DictComp | ast.GeneratorExp):
            mark_groups_in(node)
        return super().generic_visit(node)

    def visit_ListComp(self, node: ast.ListComp) -> ast.expr:
        self.generic_visit(node)
        return self._simplify(node)

    def visit_SetComp(self, node: ast.SetComp) -> ast.expr:
        self.generic_visit(node)
        return self._simplify(node)

    def visit_GeneratorExp(self, node: ast.GeneratorExp) -> ast.expr:
        self.generic_visit(node)
        if len(node.generators) == 1:
            return self._simplify(node)
        return node  # `visit_Call` handles the remaining shapes

    def _endless(self, gen: ast.comprehension) -> None:
        """Counting from a small number never gets to the end of a range over all numbers."""
        counted = self.owner.counter_args(gen.iter)
        values = [n.value for n in counted or () if isinstance(n, ast.Constant)]
        if len(values) == 2 and all(type(v) is int and abs(v) < 1000 for v in values):
            if values[1] > 0:
                end = ast.Constant(2**63 - 1)
                numbers = _call("range", ast.Constant(values[0]), end, ast.Constant(values[1]))
                gen.iter = ast.fix_missing_locations(ast.copy_location(numbers, gen.iter))

    def _materialise(self, gen: ast.comprehension) -> None:
        """`for x in map(int, words)` inside a comprehension may compute the values up front."""
        lazy = self._lazy_map(gen.iter)
        if isinstance(lazy, ast.GeneratorExp) and _is_pure(lazy):
            gen.iter = self._simplify(self._as_list_comp(lazy))

    def visit_DictComp(self, node: ast.DictComp) -> ast.expr:
        self.generic_visit(node)
        gen = node.generators[0]
        self._materialise(gen)
        if len(node.generators) == 1:
            if len(gen.ifs) > 1:
                gen.ifs = [ast.copy_location(ast.BoolOp(op=ast.And(), values=gen.ifs), node)]
            pairs_of_dict = (
                isinstance(gen.iter, ast.Call)
                and isinstance(gen.iter.func, ast.Attribute)
                and gen.iter.func.attr == "items"
                and isinstance(gen.target, ast.Tuple)
                and len(gen.target.elts) == 2
            )
            if pairs_of_dict:
                # `k, (a, b)` becomes `k, u`, because the type checker handles the pair itself.
                assert isinstance(gen.target, ast.Tuple)
                for i, part in enumerate(gen.target.elts):
                    inner = ast.comprehension(part, gen.iter, gen.ifs, 0)
                    node.key, node.value = self._bind_target(  # type: ignore[assignment]
                        inner, node.key, node.value
                    )
                    gen.target.elts[i], gen.ifs = inner.target, inner.ifs
            else:
                node.key, node.value = self._bind_target(  # type: ignore[assignment]
                    gen, node.key, node.value
                )
            return node
        pair = ast.Tuple(elts=[node.key, node.value], ctx=ast.Load())
        pairs = ast.copy_location(ast.ListComp(elt=pair, generators=node.generators), node)
        return _call("dict", self._simplify(pairs))

    # --- calls ---

    def visit_Call(self, node: ast.Call) -> ast.expr:
        name = node.func.id if isinstance(node.func, ast.Name) else ""
        sorts = name in ("sorted", "min", "max")
        sorts |= isinstance(node.func, ast.Attribute) and node.func.attr == "sort"
        for kw in node.keywords:
            # `key=len` means the same as `key=lambda k: len(k)`.
            if sorts and kw.arg == "key" and isinstance(kw.value, (ast.Name, ast.Attribute)):
                kw.value = ast.copy_location(self._key_lambda(kw.value), kw.value)
        self.generic_visit(node)
        func = node.func
        if isinstance(func, ast.Name) and func.id == "zip" and len(node.args) == 2:
            counted = self.owner.counter_args(node.args[0])
            if counted and ast.unparse(counted[1]) == "1" and not node.keywords:
                numbered = _call("enumerate", node.args[1], counted[0])
                return self.visit_Call(ast.fix_missing_locations(ast.copy_location(numbered, node)))
        node.args = [self._lazy_map(a) for a in node.args]
        if (
            isinstance(func, ast.Name)
            and func.id in ("next", "any")
            and node.args
            and isinstance(node.args[0], ast.GeneratorExp)
        ):
            self._endless(node.args[0].generators[0])
        if isinstance(func, ast.Name) and func.id == "next" and len(node.args) in (1, 2):
            first = node.args[0]
            if (
                isinstance(first, ast.Call)
                and isinstance(first.func, ast.Name)
                and first.func.id == "iter"
                and len(first.args) == 1
            ):
                tmp = self.owner.fresh("n")
                loop = ast.comprehension(_name(tmp, store=True), first.args[0], [], is_async=0)
                values = ast.GeneratorExp(elt=_name(tmp), generators=[loop])
                node.args[0] = ast.fix_missing_locations(ast.copy_location(values, first))
            if isinstance(node.args[0], ast.GeneratorExp):
                self._simplify(node.args[0])
        if isinstance(func, ast.Name) and node.args:
            gen = node.args[0]
            if isinstance(gen, ast.GeneratorExp):
                if func.id in ("any", "all") and len(gen.generators) > 1:
                    # Nesting keeps the short-circuit order of the flat generator.
                    inner = ast.GeneratorExp(elt=gen.elt, generators=gen.generators[1:])
                    nested = self.visit_Call(_call(func.id, ast.copy_location(inner, gen)))
                    gen.generators = gen.generators[:1]
                    gen.elt = nested
                    node.args[0] = self._simplify(gen)
                elif func.id in _EAGER_CONSUMERS and not (
                    func.id == "sum" and len(node.args) == 1 and len(gen.generators) == 1
                ):
                    node.args[0] = self._simplify(self._as_list_comp(gen))
            if func.id in ("enumerate", "zip", "reversed"):
                node.args = [
                    self._simplify(self._as_list_comp(a))
                    if isinstance(a, ast.GeneratorExp) and _is_pure(a)
                    else a
                    for a in node.args
                ]
            if func.id == "enumerate":
                for kw in list(node.keywords):
                    if kw.arg == "start" and len(node.args) == 1:
                        node.args.append(kw.value)
                        node.keywords.remove(kw)
            elif func.id == "zip":
                given = [k.value for k in node.keywords if k.arg == "strict"]
                if given and isinstance(given[0], ast.Constant):
                    node.keywords = [k for k in node.keywords if k.arg != "strict"]
                    if given[0].value is True and len(node.args) in (2, 3):
                        node.func = ast.copy_location(_name("__pyrs_zip_strict"), func)
            elif func.id == "format" and len(node.args) in (1, 2) and not node.keywords:
                spec = node.args[1] if len(node.args) == 2 else None
                value = ast.FormattedValue(node.args[0], -1, None)
                if spec is not None:
                    value.format_spec = ast.JoinedStr([ast.FormattedValue(spec, -1, None)])
                    if isinstance(spec, ast.Constant):
                        value.format_spec = ast.JoinedStr([spec])
                text = ast.copy_location(ast.JoinedStr([value]), node)
                return ast.fix_missing_locations(text)
            elif func.id == "reversed" and len(node.args) == 1:
                return self._reversed(node)
        elif isinstance(func, ast.Attribute):
            for i, a in enumerate(node.args):
                if isinstance(a, ast.GeneratorExp) and func.attr in ("join", "extend", "update"):
                    node.args[i] = self._simplify(self._as_list_comp(a))
            if (
                func.attr == "format"
                and isinstance(func.value, ast.Constant)
                and isinstance(func.value.value, str)
            ):
                return self._format_call(node, func.value.value)
        return node

    def _unpacked(
        self, node: ast.List | ast.Set, whole: str, make: type, op: ast.operator
    ) -> ast.expr:
        """`[*xs, y]` as `list(xs) + [y]`, and `{*a, b}` as `set(a) | {b}`."""
        self.generic_visit(node)
        if not any(isinstance(e, ast.Starred) for e in node.elts):
            return node
        parts: list[ast.expr] = []
        group: list[ast.expr] = []

        def flush() -> None:
            if group:
                parts.append(
                    ast.List(elts=[*group], ctx=ast.Load())
                    if make is ast.List
                    else ast.Set(elts=[*group])
                )
                group.clear()

        for e in node.elts:
            if isinstance(e, ast.Starred):
                flush()
                parts.append(_call(whole, e.value))
            else:
                group.append(e)
        flush()
        out = parts[0]
        for p in parts[1:]:
            out = ast.BinOp(left=out, op=op, right=p)
        return ast.fix_missing_locations(ast.copy_location(out, node))

    def visit_List(self, node: ast.List) -> ast.expr:
        if not isinstance(node.ctx, ast.Load):
            return node
        return self._unpacked(node, "list", ast.List, ast.Add())

    def visit_Set(self, node: ast.Set) -> ast.expr:
        return self._unpacked(node, "set", ast.Set, ast.BitOr())

    def visit_Dict(self, node: ast.Dict) -> ast.expr:
        """`{**a, "k": v}` as `dict(a) | {"k": v}`."""
        self.generic_visit(node)
        if None not in node.keys:
            return node
        parts: list[ast.expr] = []
        for k, v in zip(node.keys, node.values, strict=True):
            if k is None:
                parts.append(_call("dict", v))
            elif parts and isinstance(parts[-1], ast.Dict):
                parts[-1].keys.append(k)
                parts[-1].values.append(v)
            else:
                parts.append(ast.Dict(keys=[k], values=[v]))
        out = parts[0]
        for p in parts[1:]:
            out = ast.BinOp(left=out, op=ast.BitOr(), right=p)
        return ast.fix_missing_locations(ast.copy_location(out, node))

    def _lazy_map(self, node: ast.expr) -> ast.expr:
        """`map(f, xs)` and `filter(f, xs)` as the generator expressions they stand for."""
        if not (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id in ("map", "filter")
            and len(node.args) == 2
            and not node.keywords
        ):
            return node
        func, source = node.args
        var = self.owner.fresh("m")
        value: ast.expr
        if isinstance(func, ast.Lambda) and len(func.args.args) == 1 and not func.args.defaults:
            value = Substitute({func.args.args[0].arg: _name(var)}).visit(copy.deepcopy(func.body))
        elif isinstance(func, ast.Constant) and func.value is None and node.func.id == "filter":
            value = _name(var)
        elif isinstance(func, (ast.Name, ast.Attribute)):
            value = self._key_lambda(func).body
            value = Substitute({self._key_param: _name(var)}).visit(value)
        else:
            return node
        gen = ast.comprehension(target=_name(var, store=True), iter=source, ifs=[], is_async=0)
        elt = value
        if node.func.id == "filter":
            gen.ifs, elt = [value], _name(var)
        out = ast.copy_location(ast.GeneratorExp(elt=elt, generators=[gen]), node)
        for n in ast.walk(out):
            if isinstance(n, (ast.expr, ast.stmt)) and not hasattr(n, "lineno"):
                ast.copy_location(n, node)
        return out

    @staticmethod
    def _as_list_comp(gen: ast.GeneratorExp) -> ast.ListComp:
        return ast.copy_location(ast.ListComp(elt=gen.elt, generators=gen.generators), gen)

    def _key_lambda(self, func: ast.Name | ast.Attribute) -> ast.Lambda:
        param = self._key_param = self.owner.fresh("k")
        body: ast.expr
        if (
            isinstance(func, ast.Attribute)
            and isinstance(func.value, ast.Name)
            and func.value.id in ("str", "int", "float", "list", "dict", "set")
        ):
            method = ast.Attribute(value=_name(param), attr=func.attr, ctx=ast.Load())
            body = ast.Call(func=method, args=[], keywords=[])
        else:
            body = ast.Call(func=func, args=[_name(param)], keywords=[])
        args = ast.arguments(
            posonlyargs=[], args=[ast.arg(arg=param)], kwonlyargs=[], kw_defaults=[], defaults=[]
        )
        return ast.Lambda(args=args, body=body)

    def _reversed(self, node: ast.Call) -> ast.expr:
        """`reversed(range(a, b))` becomes a descending range."""
        rng = node.args[0]
        if not (
            isinstance(rng, ast.Call)
            and isinstance(rng.func, ast.Name)
            and rng.func.id == "range"
            and len(rng.args) in (1, 2)
        ):
            return node
        start: ast.expr = ast.Constant(0) if len(rng.args) == 1 else rng.args[0]
        stop = rng.args[-1]
        one = ast.Constant(1)
        return _call(
            "range",
            ast.BinOp(left=stop, op=ast.Sub(), right=one),
            ast.BinOp(left=start, op=ast.Sub(), right=one),
            ast.UnaryOp(op=ast.USub(), operand=ast.Constant(1)),
        )

    # --- string formatting ---

    def _format_call(self, node: ast.Call, template: str) -> ast.expr:
        """Turn `"...{}...".format(a, b)` into an f-string."""
        if any(isinstance(a, ast.Starred) for a in node.args) or any(
            k.arg is None for k in node.keywords
        ):
            raise self.owner.err(node, "str.format() with * or ** arguments is not supported")
        named: dict[str, ast.expr] = {k.arg: k.value for k in node.keywords if k.arg}
        used: list[ast.expr] = []
        auto = 0

        def fields(text: str) -> list[ast.expr]:
            nonlocal auto
            out: list[ast.expr] = []
            try:
                parsed = list(string.Formatter().parse(text))
            except ValueError as exc:
                raise self.owner.err(node, f"Invalid format string: {exc}") from exc
            for literal, name, spec, conv in parsed:
                if literal:
                    out.append(ast.Constant(literal))
                if name is None:
                    continue
                if name == "":
                    name, auto = str(auto), auto + 1
                arg = (
                    node.args[int(name)]
                    if name.isdecimal() and int(name) < len(node.args)
                    else named.get(name)
                )
                if arg is None:
                    raise self.owner.err(node, f"Unsupported format field '{{{name}}}'")
                if arg in used and _has_call(arg):
                    raise self.owner.err(
                        arg, "A call used by several format fields must be stored first"
                    )
                used.append(arg)
                out.append(
                    ast.FormattedValue(
                        value=copy.deepcopy(arg),
                        conversion=ord(conv) if conv else -1,
                        format_spec=ast.JoinedStr(values=fields(spec)) if spec else None,
                    )
                )
            return out

        return ast.JoinedStr(values=fields(template))

    def visit_BinOp(self, node: ast.BinOp) -> ast.expr:
        self.generic_visit(node)
        if (
            isinstance(node.op, ast.Mod)
            and isinstance(node.left, ast.Constant)
            and isinstance(node.left.value, str)
        ):
            return self._percent(node, node.left.value)
        return node

    def _percent(self, node: ast.BinOp, template: str) -> ast.expr:
        """Turn `"%d items" % n` into an f-string."""
        unsupported = self.owner.err(
            node, "Unsupported '%' formatting", hint="Use an f-string instead"
        )
        args = list(node.right.elts) if isinstance(node.right, ast.Tuple) else [node.right]
        parts: list[ast.expr] = []
        pos = used = 0
        for m in re.finditer("%", template):
            if m.start() < pos:
                continue
            spec = _PERCENT_RE.match(template, m.start())
            if spec is None:
                raise unsupported
            parts.append(ast.Constant(template[pos : m.start()]))
            pos = spec.end()
            if spec["pct"]:
                parts.append(ast.Constant("%"))
                continue
            conv, flags = spec["conv"], spec["flags"]
            if used >= len(args) or (conv in "sr" and isinstance(args[used], ast.Name | ast.Call)):
                # A lone variable could hold a tuple, which '%' would unpack.
                if used >= len(args) or not isinstance(node.right, ast.Tuple):
                    raise unsupported
            align = "<" if "-" in flags else ">"
            sign = "+" if "+" in flags else " " if " " in flags else ""
            zero = "0" if "0" in flags and "-" not in flags else ""
            if conv in "sr":
                width = f"{align}{spec['width']}" if spec["width"] else ""
                text = f"{width}{spec['prec'] or ''}"
            else:
                if conv in "dixXo" and spec["prec"]:
                    raise unsupported
                kind = "d" if conv == "i" else conv
                pad = "" if zero or not spec["width"] else align
                text = f"{pad}{sign}{zero}{spec['width']}{spec['prec'] or ''}{kind}"
            parts.append(
                ast.FormattedValue(
                    value=args[used],
                    conversion=ord(conv) if conv in "sr" else -1,
                    format_spec=ast.JoinedStr(values=[ast.Constant(text)]) if text else None,
                )
            )
            used += 1
        if used != len(args):
            raise unsupported
        parts.append(ast.Constant(template[pos:]))
        return ast.JoinedStr(values=[p for p in parts if getattr(p, "value", None) != ""])


class Desugarer:
    """Rewrites the body of one function."""

    def __init__(self, parsed: ParsedSource, not_lists: frozenset[str]) -> None:
        self.parsed = parsed
        self.not_lists = not_lists  # places known not to support an element swap
        self.counter = 0
        self.imported: dict[str, str] = {}
        self.exprs = _ExprRewriter(self)

    def err(self, node: ast.AST, message: str, *, hint: str | None = None) -> PyrsCompileError:
        return _make_compile_error(self.parsed, node, message, hint=hint)

    def fresh(self, kind: str) -> str:
        self.counter += 1
        return f"{RESERVED_PREFIX}{kind}{self.counter}"

    def function(self, func: ast.FunctionDef) -> ast.FunctionDef:
        func = copy.deepcopy(func)
        func.decorator_list = []  # see decorators.py
        boxed = box_nonlocals(func)
        if isinstance(boxed, str):
            raise self.err(
                func,
                f"'{boxed}' is rebound with 'nonlocal' but has no plain first assignment",
                hint=f"Assign '{boxed}' at the start of '{func.name}', before it is used",
            )
        func = boxed
        # A nested function comes here again with names that this rewriting has added.
        fresh = [] if getattr(func, "pyrs_checked", False) else list(ast.walk(func))
        for n in fresh:
            if isinstance(n, ast.FunctionDef):
                n.pyrs_checked = True  # type: ignore[attr-defined]
            ident = getattr(n, "id", None) or getattr(n, "arg", None)
            if isinstance(ident, str) and ident.startswith(RESERVED_PREFIX):
                raise self.err(n, f"Names starting with '{RESERVED_PREFIX}' are reserved")

        def fail(node: ast.AST, message: str, hint: str | None) -> Exception:
            return self.err(node, message, hint=hint)

        LambdaHoister(func, RESERVED_PREFIX).run()
        imported = self.imported = imported_names(self.parsed.module)
        bound_deques(func, imported)
        rewrite_nested_caches(func, imported, fail)
        rewrite_default_dicts(func, imported, fail)
        self._persist_loop_vars(func)
        func.body = self.block(func.body)
        for n in ast.walk(func):
            for child in ast.iter_child_nodes(n):
                if hasattr(child, "lineno") or not hasattr(n, "lineno"):
                    continue
                ast.copy_location(child, n)
        return ast.fix_missing_locations(func)

    # --- loop variables that outlive their loop ---

    def _persist_loop_vars(self, func: ast.FunctionDef) -> None:
        """Python loop targets keep their last value; Rust ones are scoped to the loop.

        A target that is read outside its loop is assigned from a private loop variable instead.
        """
        loops = [n for n in ast.walk(func) if isinstance(n, ast.For)]
        rebinding: dict[str, list[ast.For]] = {}
        for loop in loops:
            for name in target_names(loop.target):
                rebinding.setdefault(name, []).append(loop)

        # `i += 1` reads `i` although its target is a store.
        aug_reads = {id(n.target) for n in ast.walk(func) if isinstance(n, ast.AugAssign)}

        def read_outside(name: str, loop: ast.For) -> bool:
            inside: set[int] = set()
            for other in rebinding[name]:
                # A sibling loop binds the name itself; an enclosing loop does not shield it.
                if other is loop or not any(n is loop for n in ast.walk(other)):
                    inside.update(id(n) for s in other.body for n in ast.walk(s))
            return any(
                isinstance(n, ast.Name)
                and n.id == name
                and (isinstance(n.ctx, ast.Load) or id(n) in aug_reads)
                and id(n) not in inside
                for n in ast.walk(func)
            )

        for loop in loops:
            assigns: list[ast.stmt] = []
            for n in ast.walk(loop.target):
                if isinstance(n, ast.Name) and read_outside(n.id, loop):
                    tmp = self.fresh("i")
                    assign = ast.Assign(targets=[_name(n.id, store=True)], value=_name(tmp))
                    assigns.append(ast.copy_location(assign, loop))
                    n.id = tmp
            loop.body[:0] = assigns

    # --- statements ---

    def block(self, body: list[ast.stmt]) -> list[ast.stmt]:
        out: list[ast.stmt] = []
        for stmt in body:
            for s in self.stmt(stmt):
                for n in ast.walk(s):
                    if isinstance(n, (ast.expr, ast.stmt)) and not hasattr(n, "lineno"):
                        ast.copy_location(n, stmt)
                out.append(s)
        return out

    def stmt(self, node: ast.stmt) -> list[ast.stmt]:
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            return [node]  # rejected later with a precise message
        if isinstance(node, ast.Match):
            return self._match(node)
        pre = self._hoist_walrus(node)
        self._rewrite_exprs(node)
        if isinstance(node, ast.If):
            node.body, node.orelse = self.block(node.body), self.block(node.orelse)
        elif isinstance(node, ast.While):
            node.body, node.orelse = self.block(node.body), self.block(node.orelse)
        elif isinstance(node, ast.For) and self.counter_args(node.iter) is not None:
            return [*pre, *self._count_loop(node)]
        elif isinstance(node, ast.For):
            mark_groupby(node.target, node.iter, node.body)
            pre += self._strict_zip(node)
            self._for_generator(node)
            self._for_target(node)
            node.body, node.orelse = self.block(node.body), self.block(node.orelse)
        elif isinstance(node, ast.Try):
            node.body, node.orelse = self.block(node.body), self.block(node.orelse)
            node.finalbody = self.block(node.finalbody)
            for h in node.handlers:
                h.body = self.block(h.body)
        elif isinstance(node, ast.With):
            node.body = self.block(node.body)
            for item in reversed(node.items[1:]):
                inner = ast.With(items=[item], body=node.body)
                node.body = [ast.copy_location(inner, node)]
            node.items = node.items[:1]
            node.items[0].context_expr = self.exprs.visit(node.items[0].context_expr)
        elif isinstance(node, ast.Assign):
            return [*pre, *self._assign(node)]
        elif isinstance(node, ast.AugAssign):
            return [*pre, *self._aug_assign(node)]
        elif isinstance(node, ast.Expr):
            return [*pre, self._sort_with_key(node)]
        return [*pre, node]

    def _rewrite_exprs(self, node: ast.stmt) -> None:
        for name, value in ast.iter_fields(node):
            if isinstance(value, ast.expr):
                setattr(node, name, self.exprs.visit(value))
            elif isinstance(value, list) and value and isinstance(value[0], ast.expr):
                setattr(node, name, [self.exprs.visit(v) for v in value])

    def counter_args(self, node: ast.expr) -> tuple[ast.expr, ast.expr] | None:
        """Start and step if `node` is `itertools.count(...)`."""
        if not isinstance(node, ast.Call) or len(node.args) > 2:
            return None
        if full_name(node.func, self.imported) != "itertools.count":
            return None
        given = dict(zip(("start", "step"), node.args, strict=False))
        given.update({k.arg: k.value for k in node.keywords if k.arg})
        if not given.keys() <= {"start", "step"}:
            return None
        return given.get("start", ast.Constant(0)), given.get("step", ast.Constant(1))

    def _count_loop(self, node: ast.For) -> list[ast.stmt]:
        """`for i in count(a, b)` as a `while True` loop that adds `b` each time."""
        found = self.counter_args(node.iter)
        assert found is not None
        start, step = found
        following, by = self.fresh("count"), self.fresh("step")
        advance = ast.BinOp(_name(following), ast.Add(), _name(by))
        body: list[ast.stmt] = [
            ast.Assign([node.target], _name(following)),
            ast.Assign([_name(following, store=True)], advance),
            *node.body,
        ]
        made: list[ast.stmt] = [
            ast.Assign([_name(following, store=True)], start),
            ast.Assign([_name(by, store=True)], step),
            ast.While(ast.Constant(True), body, []),
        ]
        for s in made:
            for n in ast.walk(s):
                if isinstance(n, (ast.expr, ast.stmt)) and not hasattr(n, "lineno"):
                    ast.copy_location(n, node)
        return [r for s in made for r in self.stmt(s)]

    def _sort_with_key(self, node: ast.Expr) -> ast.stmt:
        call = node.value
        if (
            isinstance(call, ast.Call)
            and isinstance(call.func, ast.Attribute)
            and call.func.attr == "sort"
            and not call.args
            and any(k.arg == "key" for k in call.keywords)
        ):
            target = call.func.value
            if not isinstance(target, (ast.Name, ast.Subscript, ast.Attribute)):
                raise self.err(node, "list.sort() must be called on a variable")
            # The list itself changes, which its other names and the caller can see.
            store = ast.Subscript(copy.deepcopy(target), ast.Slice(), ast.Store())
            value = ast.Call(func=_name("sorted"), args=[target], keywords=call.keywords)
            made = ast.Assign(targets=[store], value=value)
            made.pyrs_reorders = True  # type: ignore[attr-defined]
            return made
        return node

    # --- walrus ---

    def _hoist_walrus(self, node: ast.stmt) -> list[ast.stmt]:
        fields = {
            ast.If: "test",
            ast.While: "test",
            ast.Return: "value",
            ast.Assign: "value",
            ast.AugAssign: "value",
            ast.AnnAssign: "value",
            ast.Expr: "value",
            ast.Assert: "test",
            ast.For: "iter",
        }
        attr = fields.get(type(node))
        expr = getattr(node, attr) if attr else None
        if expr is None or not any(isinstance(n, ast.NamedExpr) for n in ast.walk(expr)):
            return []
        assert attr is not None
        assigns: list[ast.stmt] = []
        new_expr = self._extract_walrus(expr, assigns)
        if not isinstance(node, ast.While):
            setattr(node, attr, new_expr)
            return assigns
        if node.orelse:
            raise self.err(node, "':=' in a while condition with an else block is not supported")
        # while (n := f()) > 0: body   ->   while True: n = f(); if not n > 0: break; body
        leave = ast.If(
            test=ast.UnaryOp(op=ast.Not(), operand=new_expr), body=[ast.Break()], orelse=[]
        )
        ast.copy_location(leave, node)
        node.test = ast.Constant(True)
        node.body = [*assigns, leave, *node.body]
        return []

    def _extract_walrus(self, expr: ast.expr, out: list[ast.stmt]) -> ast.expr:
        """Move `:=` out of positions that are always evaluated, in evaluation order."""
        impure = False
        seen_loads: set[str] = set()

        def visit(node: ast.expr, always: bool) -> ast.expr:
            nonlocal impure
            if isinstance(node, ast.NamedExpr):
                if not always:
                    raise self.err(
                        node,
                        "':=' is only supported where it is always evaluated",
                        hint="Assign the variable in a separate statement",
                    )
                assert isinstance(node.target, ast.Name)
                late = impure
                value = visit(node.value, always)
                if late or node.target.id in seen_loads:
                    raise self.err(
                        node,
                        "':=' after a call or an earlier use of the variable is not supported",
                        hint="Assign the variable in a separate statement",
                    )
                assign = ast.Assign(targets=[_name(node.target.id, store=True)], value=value)
                out.append(ast.copy_location(assign, node))
                impure = late
                return ast.copy_location(_name(node.target.id), node)
            if isinstance(node, ast.Name):
                seen_loads.add(node.id)
                return node
            if isinstance(node, ast.BoolOp):
                node.values = [visit(v, always and i == 0) for i, v in enumerate(node.values)]
                return node
            if isinstance(node, ast.Compare):
                node.left = visit(node.left, always)
                node.comparators = [
                    visit(c, always and i == 0) for i, c in enumerate(node.comparators)
                ]
                return node
            if isinstance(node, ast.IfExp):
                node.test = visit(node.test, always)
                node.body, node.orelse = visit(node.body, False), visit(node.orelse, False)
                return node
            conditional = isinstance(
                node, (ast.Lambda, ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)
            )
            for name, value in ast.iter_fields(node):
                if isinstance(value, ast.expr):
                    setattr(node, name, visit(value, always and not conditional))
                elif isinstance(value, list):
                    setattr(
                        node,
                        name,
                        [
                            visit(v, always and not conditional) if isinstance(v, ast.expr) else v
                            for v in value
                        ],
                    )
                elif isinstance(value, ast.AST) and any(
                    isinstance(n, ast.NamedExpr) for n in ast.walk(value)
                ):
                    raise self.err(value, "':=' is not supported here")
            if isinstance(node, ast.Call):
                impure = True
            return node

        return visit(expr, True)

    # --- assignment ---

    def _assign(self, node: ast.Assign) -> list[ast.stmt]:
        if len(node.targets) > 1:
            if all(isinstance(t, ast.Name) for t in node.targets):
                return [node]
            tmp = self.fresh("t")
            out: list[ast.stmt] = [ast.Assign(targets=[_name(tmp, store=True)], value=node.value)]
            for t in node.targets:
                out += self._assign(
                    ast.copy_location(ast.Assign(targets=[t], value=_name(tmp)), node)
                )
            return out
        target = node.targets[0]
        if not isinstance(target, (ast.Tuple, ast.List)):
            return [node]
        lazy = self.exprs._lazy_map(node.value)
        if isinstance(lazy, ast.GeneratorExp):
            node.value = self.exprs._simplify(self.exprs._as_list_comp(lazy))
            node.pyrs_lazy = True  # type: ignore[attr-defined]
        if all(isinstance(e, ast.Name) for e in target.elts):
            return [node]
        return self._swap(target, node.value) or self._unpack(target, node.value, node)

    def _swap(self, target: ast.Tuple | ast.List, value: ast.expr) -> list[ast.stmt] | None:
        """Exchange two elements of a list without copying them: `xs[i], xs[j] = xs[j], xs[i]`."""
        if not isinstance(value, (ast.Tuple, ast.List)):
            return None
        if len(value.elts) != 2 or len(target.elts) != 2:
            return None
        a, b = target.elts
        if (
            not isinstance(a, ast.Subscript)
            or not isinstance(b, ast.Subscript)
            or isinstance(a.slice, ast.Slice)
            or isinstance(b.slice, ast.Slice)
            or _has_call(target)
        ):
            return None
        first, second = ast.dump(_as_load(a)), ast.dump(_as_load(b))
        base = ast.dump(_as_load(a.value))
        if (
            [ast.dump(e) for e in value.elts] != [second, first]
            or base != ast.dump(_as_load(b.value))
            or base in self.not_lists
        ):
            return None
        swap = ast.Attribute(value=_as_load(a.value), attr="__swap", ctx=ast.Load())
        return [ast.Expr(ast.Call(func=swap, args=[a.slice, b.slice], keywords=[]))]

    def _unpack(
        self, target: ast.Tuple | ast.List, value: ast.expr, at: ast.stmt
    ) -> list[ast.stmt]:
        elts = target.elts
        stars = [i for i, e in enumerate(elts) if isinstance(e, ast.Starred)]
        if len(stars) > 1:
            raise self.err(target, "Multiple starred targets in assignment")
        out: list[ast.stmt] = []

        def store(t: ast.expr, v: ast.expr) -> None:
            assign = ast.copy_location(ast.Assign(targets=[t], value=v), at)
            out.extend(self._assign(assign))

        if stars:
            star = stars[0]
            after = len(elts) - star - 1
            seq = self.fresh("t")
            out.append(ast.Assign(targets=[_name(seq, store=True)], value=_call("list", value)))
            need = len(elts) - 1
            size = _call("len", _name(seq))
            message = ast.JoinedStr(
                values=[
                    ast.Constant(f"not enough values to unpack (expected at least {need}, got "),
                    ast.FormattedValue(value=copy.deepcopy(size), conversion=-1),
                    ast.Constant(")"),
                ]
            )
            if need:
                out.append(
                    ast.If(
                        test=ast.Compare(
                            left=copy.deepcopy(size),
                            ops=[ast.Lt()],
                            comparators=[ast.Constant(need)],
                        ),
                        body=[ast.Raise(exc=_call("ValueError", message))],
                        orelse=[],
                    )
                )
            for i, e in enumerate(elts):
                if i < star:
                    store(e, _index(_name(seq), i))
                elif i == star:
                    assert isinstance(e, ast.Starred)
                    upper = ast.BinOp(
                        left=copy.deepcopy(size), op=ast.Sub(), right=ast.Constant(after)
                    )
                    part = ast.Slice(lower=ast.Constant(star), upper=upper)
                    store(e.value, ast.Subscript(value=_name(seq), slice=part, ctx=ast.Load()))
                else:
                    back = ast.UnaryOp(op=ast.USub(), operand=ast.Constant(len(elts) - i))
                    store(e, ast.Subscript(value=_name(seq), slice=back, ctx=ast.Load()))
            return out

        temps = [self.fresh("t") for _ in elts]
        if isinstance(value, (ast.Tuple, ast.List)) and len(value.elts) == len(elts):
            # `xs[i], xs[j] = xs[j], xs[i]`: evaluate the right side fully, then store in order.
            for tmp, v in zip(temps, value.elts, strict=True):
                out.append(ast.Assign(targets=[_name(tmp, store=True)], value=v))
        else:
            names = ast.Tuple(elts=[_name(t, store=True) for t in temps], ctx=ast.Store())
            out.append(ast.Assign(targets=[names], value=value))
        for t, tmp in zip(elts, temps, strict=True):
            store(t, _name(tmp))
        return out

    def _aug_assign(self, node: ast.AugAssign) -> list[ast.stmt]:
        """`g[i][f()] += v`: evaluate each index once, then read, compute and store."""
        target = node.target
        if isinstance(target, ast.Name):
            return [node]
        nested = not isinstance(target.value, ast.Name) and not (
            isinstance(target, ast.Attribute)
            and isinstance(target.value, ast.Subscript)
            and isinstance(target.value.value, ast.Name)
        )
        if not nested and not _has_call(target):
            return [node]
        out: list[ast.stmt] = []

        def pin(place: ast.expr) -> None:
            if isinstance(place, ast.Attribute):
                pin(place.value)
            elif isinstance(place, ast.Subscript):
                pin(place.value)
                if _has_call(place.slice):
                    tmp = self.fresh("t")
                    out.append(ast.Assign(targets=[_name(tmp, store=True)], value=place.slice))
                    place.slice = _name(tmp)
            elif not isinstance(place, ast.Name):
                raise self.err(place, "Augmented assignment target must be based on a variable")

        pin(target)
        if not nested:
            return [*out, node]
        value = ast.BinOp(left=_as_load(target), op=node.op, right=node.value)
        return [*out, ast.Assign(targets=[target], value=value)]

    # --- for loops over generator expressions ---

    def _strict_zip(self, node: ast.For) -> list[ast.stmt]:
        """`for x, y in zip(xs, ys, strict=True)` compares the lengths after the last round."""
        call = node.iter
        if isinstance(call, ast.Call) and ast.unparse(call.func) == "enumerate" and call.args:
            call = call.args[0]
        if not isinstance(call, ast.Call) or ast.unparse(call.func) != "__pyrs_zip_strict":
            return []
        pre: list[ast.stmt] = []
        for i, a in enumerate(call.args):
            if not isinstance(a, ast.Name):
                name = self.fresh("z")
                items = _call("list", a)
                pre.append(ast.Assign([_name(name, store=True)], items))
                call.args[i] = _name(name)
        call.func = _name("zip")
        sizes = ast.List([_call("len", copy.deepcopy(a)) for a in call.args], ast.Load())
        check = ast.Expr(_call("__pyrs_check_lengths", sizes))
        node.orelse = [check, *node.orelse]
        for s in (*pre, check):
            ast.fix_missing_locations(ast.copy_location(s, node))
        ast.fix_missing_locations(node)
        return pre

    def _for_generator(self, node: ast.For) -> None:
        """`for x in (f(y) for y in ys if c): body` computes each `x` as the loop reaches it."""
        gen = self.exprs._lazy_map(node.iter)
        if not isinstance(gen, ast.GeneratorExp) or len(gen.generators) != 1:
            return
        source = gen.generators[0]
        tmp = self.fresh("g")
        mapping: dict[str, ast.expr] = {}
        prefix: list[ast.stmt] = []
        if isinstance(source.target, ast.Name):
            mapping[source.target.id] = _name(tmp)
        else:
            fresh = {n: self.fresh("g") for n in target_names(source.target)}
            target = copy.deepcopy(source.target)
            for n in ast.walk(target):
                if isinstance(n, ast.Name):
                    n.id = fresh[n.id]
            prefix.append(ast.Assign(targets=[target], value=_name(tmp)))
            mapping = {n: _name(f) for n, f in fresh.items()}
        sub = Substitute(mapping)
        for cond in source.ifs:
            test = ast.UnaryOp(op=ast.Not(), operand=sub.visit(cond))
            prefix.append(ast.If(test=test, body=[ast.Continue()], orelse=[]))
        prefix.append(ast.Assign(targets=[node.target], value=sub.visit(gen.elt)))
        for p in prefix:
            for n in ast.walk(p):
                if isinstance(n, (ast.expr, ast.stmt)) and not hasattr(n, "lineno"):
                    ast.copy_location(n, node)
        node.iter = source.iter
        node.target = ast.copy_location(_name(tmp, store=True), node)
        node.body = [*prefix, *node.body]

    # --- for targets ---

    def _for_target(self, node: ast.For) -> None:
        target = node.target
        if isinstance(target, ast.Name):
            return
        if not isinstance(target, (ast.Tuple, ast.List)):
            raise self.err(target, "Loop target must be a variable or a tuple of variables")
        it = node.iter
        prefix: list[ast.stmt] = []
        arity = -1
        if isinstance(it, ast.Call):
            if isinstance(it.func, ast.Name) and it.func.id in ("enumerate", "zip"):
                arity = 2 if it.func.id == "enumerate" else len(it.args)
            elif isinstance(it.func, ast.Attribute) and it.func.attr == "items":
                arity = 2
        if arity == len(target.elts):
            for i, e in enumerate(target.elts):
                if not isinstance(e, ast.Name):
                    tmp = self.fresh("t")
                    prefix.append(ast.Assign(targets=[e], value=_name(tmp)))
                    target.elts[i] = _name(tmp, store=True)
        else:
            tmp = self.fresh("t")
            prefix.append(ast.Assign(targets=[target], value=_name(tmp)))
            node.target = _name(tmp, store=True)
        for p in prefix:
            ast.copy_location(p, node)
        node.body = [*prefix, *node.body]

    # --- match ---

    def _match(self, node: ast.Match) -> list[ast.stmt]:
        out: list[ast.stmt] = self._hoist_walrus(ast.Expr(value=node.subject))
        subjects: list[ast.expr]
        if isinstance(node.subject, ast.Name):
            subject: ast.expr = node.subject
            subjects = []
        elif isinstance(node.subject, ast.Tuple):
            subjects = []
            for e in node.subject.elts:
                tmp = self.fresh("m")
                out.append(ast.Assign(targets=[_name(tmp, store=True)], value=e))
                subjects.append(_name(tmp))
            subject = ast.Tuple(elts=subjects, ctx=ast.Load())
        else:
            tmp = self.fresh("m")
            out.append(ast.Assign(targets=[_name(tmp, store=True)], value=node.subject))
            subject = _name(tmp)
            subjects = []

        root: list[ast.stmt] = []
        tail = root
        for case in node.cases:
            binds: dict[str, ast.expr] = {}
            tests = self._pattern(case.pattern, subject, subjects, binds)
            if case.guard is not None:
                tests.append(Substitute(binds).visit(case.guard))
            body: list[ast.stmt] = [
                ast.Assign(targets=[_name(n, store=True)], value=copy.deepcopy(v))
                for n, v in binds.items()
            ]
            for b in body:
                ast.copy_location(b, case.pattern)
            body += case.body
            if not tests:
                tail += body
                break
            test = tests[0] if len(tests) == 1 else ast.BoolOp(op=ast.And(), values=tests)
            branch = ast.copy_location(ast.If(test=test, body=body, orelse=[]), case.pattern)
            tail.append(branch)
            tail = branch.orelse
        for s in out:
            self._rewrite_exprs(s)
        return [*out, *self.block(root)]

    def _pattern(
        self,
        pat: ast.pattern,
        subject: ast.expr,
        subjects: list[ast.expr],
        binds: dict[str, ast.expr],
    ) -> list[ast.expr]:
        """Conditions under which `pat` matches; an empty list means it always matches."""

        def compare(op: ast.cmpop, value: ast.expr) -> ast.expr:
            node = ast.Compare(left=copy.deepcopy(subject), ops=[op], comparators=[value])
            return ast.copy_location(node, pat)

        if isinstance(pat, ast.MatchValue):
            return [compare(ast.Eq(), pat.value)]
        if isinstance(pat, ast.MatchSingleton):
            op: ast.cmpop = ast.Is() if pat.value is None else ast.Eq()
            return [compare(op, ast.Constant(pat.value))]
        if isinstance(pat, ast.MatchAs):
            tests = (
                self._pattern(pat.pattern, subject, subjects, binds)
                if pat.pattern is not None
                else []
            )
            if pat.name is not None:
                binds[pat.name] = subject
            return tests
        if isinstance(pat, ast.MatchOr):
            options: list[ast.expr] = []
            for p in pat.patterns:
                inner: dict[str, ast.expr] = {}
                tests = self._pattern(p, subject, subjects, inner)
                if inner:
                    raise self.err(p, "Captures inside '|' patterns are not supported")
                if not tests:
                    return []
                options.append(
                    tests[0] if len(tests) == 1 else ast.BoolOp(op=ast.And(), values=tests)
                )
            return [ast.BoolOp(op=ast.Or(), values=options)]
        if isinstance(pat, ast.MatchSequence) and subjects:
            if not any(isinstance(p, ast.MatchStar) for p in pat.patterns):
                if len(pat.patterns) != len(subjects):
                    return [ast.Constant(False)]
                return [
                    t
                    for p, s in zip(pat.patterns, subjects, strict=True)
                    for t in self._pattern(p, s, [], binds)
                ]
        if isinstance(pat, ast.MatchSequence):
            return self._sequence_pattern(pat, subject, binds)
        if isinstance(pat, ast.MatchMapping):
            if pat.rest is not None:
                raise self.err(pat, "'**' in a mapping pattern is not supported")
            tests = [_call("__is_mapping", copy.deepcopy(subject))]
            for key, p in zip(pat.keys, pat.patterns, strict=True):
                tests.append(
                    ast.Compare(left=key, ops=[ast.In()], comparators=[copy.deepcopy(subject)])
                )
                item = ast.Subscript(value=copy.deepcopy(subject), slice=key, ctx=ast.Load())
                tests += self._pattern(p, item, [], binds)
            return tests
        if isinstance(pat, ast.MatchClass):
            tests = [_call("isinstance", copy.deepcopy(subject), pat.cls)]
            plain = isinstance(pat.cls, ast.Name) and pat.cls.id in _SELF_MATCHING
            if plain and pat.patterns:
                return tests + self._pattern(pat.patterns[0], subject, [], binds)
            fields = [f"__match_arg_{i}" for i in range(len(pat.patterns))] + pat.kwd_attrs
            for attr, p in zip(fields, [*pat.patterns, *pat.kwd_patterns], strict=True):
                part = ast.Attribute(value=copy.deepcopy(subject), attr=attr, ctx=ast.Load())
                tests += self._pattern(p, ast.copy_location(part, p), [], binds)
            return tests
        raise self.err(pat, f"Unsupported match pattern '{type(pat).__name__}'")

    def _sequence_pattern(
        self, pat: ast.MatchSequence, subject: ast.expr, binds: dict[str, ast.expr]
    ) -> list[ast.expr]:
        """`[x, y]`, `(0, y)` or `[first, *rest]` against a list or tuple."""

        def seq() -> ast.expr:
            return copy.deepcopy(subject)

        star = next((i for i, p in enumerate(pat.patterns) if isinstance(p, ast.MatchStar)), None)
        fixed = len(pat.patterns) - (star is not None)
        size = _call("__has_length", seq(), ast.Constant(fixed), ast.Constant(star is None))
        tests: list[ast.expr] = [_call("__is_sequence", seq()), size]
        for i, p in enumerate(pat.patterns):
            if isinstance(p, ast.MatchStar):
                if p.name is not None:
                    after = fixed - i
                    stop = (
                        ast.BinOp(left=_call("len", seq()), op=ast.Sub(), right=ast.Constant(after))
                        if after
                        else None
                    )
                    part = ast.Slice(lower=ast.Constant(i), upper=stop, step=None)
                    rest = ast.Subscript(value=seq(), slice=part, ctx=ast.Load())
                    binds[p.name] = _call("list", rest)
                continue
            index = i if star is None or i < star else i - len(pat.patterns)
            item = ast.Subscript(value=seq(), slice=ast.Constant(index), ctx=ast.Load())
            tests += self._pattern(p, item, [], binds)
        return tests


def desugar_function(
    func: ast.FunctionDef, parsed: ParsedSource, *, not_lists: frozenset[str] = frozenset()
) -> ast.FunctionDef:
    """Return a rewritten copy of `func`; the input is left untouched."""
    return _own_placeholders(Desugarer(parsed, not_lists).function(func))


def _own_placeholders(func: ast.FunctionDef) -> ast.FunctionDef:
    """Give each `_` that is never read a name of its own, because each may have its own type."""
    found = [n for n in ast.walk(func) if isinstance(n, ast.Name) and n.id == "_"]
    if all(isinstance(n.ctx, ast.Store) for n in found) and len(found) > 1:
        for i, n in enumerate(found):
            n.id = f"__pyrs_unused_{i}"
    return func
