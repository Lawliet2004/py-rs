"""Generator functions, compiled by turning them inside out.

A generator receives the code that uses its values as a function: `yield x` calls it, and stops
when it returns False. The body of `for x in gen():` becomes such a function, nested in the one
that contains the loop. Values are computed exactly when CPython computes them, and infinite
generators work. What this cannot express is a generator object that is kept: `g = gen()`.
"""

from __future__ import annotations

import ast
import copy
from collections.abc import Callable, Iterator

from pyrs.frontend.scopes import Substitute, local_names, param_names
from pyrs.frontend.types import _generic_name

Fail = Callable[[ast.AST, str, str | None], Exception]

_SINK = "__pyrs_sink"
_VALUE = "__pyrs_value"
_TEST = "__pyrs_test"
_YIELDS = (ast.Yield, ast.YieldFrom)
_SCOPES = (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda, ast.ClassDef)
_LOOPS = (ast.For, ast.While)
# Calls that use up everything they are given.
_CONSUMERS = frozenset(
    "list sum min max sorted set frozenset tuple dict join Counter deque fsum prod extend".split()
)


def _inside(body: list[ast.stmt], stop: tuple[type, ...] = _SCOPES) -> Iterator[ast.AST]:
    """Nodes of `body`, without those inside nested scopes (or other `stop` nodes)."""
    todo: list[ast.AST] = list(reversed(body))
    while todo:
        node = todo.pop()
        yield node
        if not isinstance(node, stop):
            todo += reversed(list(ast.iter_child_nodes(node)))


def is_generator(node: ast.AST) -> bool:
    return isinstance(node, ast.FunctionDef) and any(
        isinstance(n, _YIELDS) for n in _inside(node.body)
    )


def _name(name: str) -> ast.Name:
    return ast.Name(id=name, ctx=ast.Load())


def _store(name: str) -> ast.Name:
    return ast.Name(id=name, ctx=ast.Store())


def _call(func: str, *args: ast.expr) -> ast.Call:
    return ast.Call(func=_name(func), args=list(args), keywords=[])


def _returns(value: bool) -> ast.Return:
    return ast.Return(value=ast.Constant(value))


def _mentions(node: ast.AST | list[ast.stmt], name: str) -> bool:
    nodes = node if isinstance(node, list) else [node]
    return any(
        (isinstance(n, ast.Name) and n.id == name)
        or (isinstance(n, ast.ExceptHandler) and n.name == name)
        for root in nodes
        for n in ast.walk(root)
    )


def _starts_fresh(name: str, body: list[ast.stmt]) -> bool:
    """Whether every run of `body` gives `name` a value before reading it."""
    uses = [s for s in body if _mentions(s, name)]
    if not uses:
        return True
    first = uses[0]
    if isinstance(first, (ast.Assign, ast.AnnAssign)) and first.value is not None:
        targets = first.targets if isinstance(first, ast.Assign) else [first.target]
        plain = [
            n
            for t in targets
            for n in ([t, *t.elts] if isinstance(t, (ast.Tuple, ast.List)) else [t])
        ]
        if any(isinstance(t, ast.Name) and t.id == name for t in plain):
            return not _mentions(first.value, name)
    if isinstance(first, ast.For) and _mentions(first.target, name):
        return not _mentions(first.iter, name) and all(
            isinstance(s, ast.For) and _mentions(s.target, name) and not _mentions(s.iter, name)
            for s in uses
        )
    if len(uses) > 1:
        return False
    if isinstance(first, ast.If):
        return not _mentions(first.test, name) and all(
            _starts_fresh(name, b) for b in (first.body, first.orelse)
        )
    if isinstance(first, ast.For):
        return not _mentions(first.iter, name) and all(
            _starts_fresh(name, b) for b in (first.body, first.orelse)
        )
    return False


class _Yields(ast.NodeTransformer):
    """`yield x` as a call of the function that uses the value."""

    def __init__(self, owner: Generators) -> None:
        self.owner = owner

    def visit_FunctionDef(self, node: ast.FunctionDef) -> ast.stmt:
        return node

    def visit_Return(self, node: ast.Return) -> ast.stmt:
        if node.value is not None and not (
            isinstance(node.value, ast.Constant) and node.value.value is None
        ):
            raise self.owner.fail(node, "A generator cannot return a value in py-rs", None)
        return ast.copy_location(_returns(True), node)

    def visit_Try(self, node: ast.Try) -> ast.stmt:
        if node.handlers and any(isinstance(n, _YIELDS) for n in _inside(node.body)):
            raise self.owner.fail(
                node,
                "'yield' inside try/except is not supported",
                "Only the statements that may fail belong into 'try'",
            )
        self.generic_visit(node)
        return node

    def visit_Expr(self, node: ast.Expr) -> ast.stmt:
        value = node.value
        if isinstance(value, ast.Yield):
            given = value.value or ast.Constant(None)
            test: ast.expr = _call(_SINK, given)
        elif isinstance(value, ast.YieldFrom):
            source = value.value
            if not self.owner.is_generator_call(source):
                body: list[ast.stmt] = [self._stop_unless(_call(_SINK, _name("__pyrs_item")))]
                loop = ast.For(target=_store("__pyrs_item"), iter=source, body=body, orelse=[])
                return ast.fix_missing_locations(ast.copy_location(loop, node))
            assert isinstance(source, ast.Call)
            test = self.owner.with_sink(source, _SINK)
        else:
            return node
        return ast.fix_missing_locations(ast.copy_location(self._stop_unless(test), node))

    @staticmethod
    def _stop_unless(test: ast.expr) -> ast.stmt:
        refused = ast.UnaryOp(op=ast.Not(), operand=test)
        return ast.If(test=refused, body=[_returns(False)], orelse=[])


class _Leave(ast.NodeTransformer):
    """`break`, `continue` and `return` of a loop body that has become a function."""

    def __init__(self, go_on: ast.expr, result: str) -> None:
        self.go_on = go_on
        self.result = result
        self.returns = False
        self.depth = 0

    def visit_FunctionDef(self, node: ast.FunctionDef) -> ast.stmt:
        return node

    def visit_For(self, node: ast.For) -> ast.stmt:
        return self._loop(node)

    def visit_While(self, node: ast.While) -> ast.stmt:
        return self._loop(node)

    def _loop(self, node: ast.For | ast.While) -> ast.stmt:
        self.depth += 1
        node.body = self.statements(node.body)
        self.depth -= 1
        node.orelse = self.statements(node.orelse)
        return node

    def statements(self, body: list[ast.stmt]) -> list[ast.stmt]:
        out: list[ast.stmt] = []
        for s in body:
            new = self.visit(s)
            out += new if isinstance(new, list) else [new]
        return out

    def visit_Break(self, node: ast.Break) -> ast.stmt:
        return node if self.depth else ast.copy_location(_returns(False), node)

    def visit_Continue(self, node: ast.Continue) -> ast.stmt:
        if self.depth:
            return node
        return ast.copy_location(ast.Return(copy.deepcopy(self.go_on)), node)

    def visit_Return(self, node: ast.Return) -> list[ast.stmt]:
        self.returns = True
        value = node.value or ast.Constant(True)
        func = ast.Attribute(value=_name(self.result), attr="append", ctx=ast.Load())
        keep = ast.Expr(ast.Call(func=func, args=[value], keywords=[]))
        return [ast.copy_location(keep, node), ast.copy_location(_returns(False), node)]


class _Renamed(ast.NodeTransformer):
    def __init__(self, old: str, new: str) -> None:
        self.old, self.new = old, new

    def visit_Name(self, node: ast.Name) -> ast.Name:
        if node.id == self.old:
            node.id = self.new
        return node


class UsesGenerator(Exception):
    """An object turned out to be of a class whose method is a generator.

    `node` iterates over the object, or calls the method; `function` takes the object instead.
    """

    def __init__(self, node: ast.expr, function: str, *, method: bool = False) -> None:
        super().__init__(function)
        self.method = method
        self.node = node
        self.function = function


def _position(node: ast.AST) -> tuple[int | None, ...]:
    names = ("lineno", "col_offset", "end_lineno", "end_col_offset")
    return tuple(getattr(node, n, None) for n in names)


class _Resolved(ast.NodeTransformer):
    """Name the generator that a loop or call uses, now that the type is known."""

    def __init__(self, found: UsesGenerator) -> None:
        self.found = found
        self.place = _position(found.node)
        self.method = found.method
        self.done = False

    def visit(self, node: ast.AST) -> ast.AST:
        if self.done or not isinstance(node, ast.expr) or _position(node) != self.place:
            return super().visit(node)
        args, keywords = [node], []
        if self.method:
            if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)):
                return super().visit(node)
            args, keywords = [node.func.value, *node.args], node.keywords
        self.done = True
        if isinstance(node, ast.Compare):
            item = "__pyrs_e"
            values = ast.Call(_name(self.found.function), [node.comparators[0]], [])
            loop = ast.comprehension(target=_store(item), iter=values, ifs=[], is_async=0)
            same = ast.Compare(node.left, [ast.Eq()], [_name(item)])
            test: ast.expr = _call("any", ast.GeneratorExp(elt=same, generators=[loop]))
            if isinstance(node.ops[0], ast.NotIn):
                test = ast.UnaryOp(ast.Not(), test)
            return ast.fix_missing_locations(ast.copy_location(test, node))
        call = ast.Call(_name(self.found.function), args, keywords)
        return ast.fix_missing_locations(ast.copy_location(call, node))


def _bound_again(name: str, body: list[ast.stmt], node: ast.For) -> set[int]:
    """Uses of `name` that read the value given by another loop or comprehension."""
    found: set[int] = set()
    comprehensions = (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)
    for n in _inside(body, stop=()):
        inner: list[ast.AST] = []
        if isinstance(n, ast.For) and n is not node and name in _names(n.target):
            if not any(m is node for m in ast.walk(n)):
                inner = list(n.body)
        elif isinstance(n, comprehensions) and any(name in _names(g.target) for g in n.generators):
            values = [n.key, n.value] if isinstance(n, ast.DictComp) else [n.elt]
            inner = [*values, *(t for g in n.generators for t in g.ifs)]
        found |= {id(m) for i in inner for m in ast.walk(i)}
    return found


def _names(target: ast.expr) -> set[str]:
    return {n.id for n in ast.walk(target) if isinstance(n, ast.Name)}


class Generators:
    """Rewrites the generator functions of a module and everything that uses them."""

    def __init__(self, body: list[ast.stmt], fail: Fail) -> None:
        self.fail = fail
        self.known = {n.name: n for n in body if isinstance(n, ast.FunctionDef) and is_generator(n)}
        self.definitions: dict[str, ast.FunctionDef] = {}  # those made from methods
        self.helpers: dict[str, ast.FunctionDef] = {}
        self.hidden: set[str] = set()  # local variables that share a generator's name
        self.count = 0

    # --- definitions ---

    def item_type(self, node: ast.FunctionDef) -> ast.expr:
        kind = _generic_name(node.returns) if node.returns is not None else None
        if not isinstance(node.returns, ast.Subscript) or kind not in (
            "Iterator",
            "Iterable",
            "Generator",
        ):
            raise self.fail(
                node, f"Generator '{node.name}' must be annotated '-> Iterator[...]'", None
            )
        inner = node.returns.slice
        return inner.elts[0] if kind == "Generator" and isinstance(inner, ast.Tuple) else inner

    def define(self, node: ast.FunctionDef) -> ast.FunctionDef:
        """The generator as an ordinary function that returns False when it was stopped."""
        if not getattr(node, "pyrs_checked", False):
            self.check_names(node)
        if node.args.vararg or node.args.kwarg:
            raise self.fail(node, "Generators with *args or **kwargs are not supported", None)
        item = self.item_type(node)
        node.body = [_Yields(self).visit(s) for s in node.body]
        for n in _inside(node.body):
            if isinstance(n, _YIELDS):
                raise self.fail(n, "The value of a 'yield' expression cannot be used", None)
        node.body.append(ast.copy_location(_returns(True), node.body[-1]))
        sink = ast.Subscript(
            value=_name("Callable"),
            slice=ast.Tuple(
                elts=[ast.List(elts=[copy.deepcopy(item)], ctx=ast.Load()), _name("bool")],
                ctx=ast.Load(),
            ),
            ctx=ast.Load(),
        )
        node.args.kwonlyargs.append(ast.arg(arg=_SINK, annotation=sink))
        node.args.kw_defaults.append(None)
        node.returns = _name("bool")
        return ast.fix_missing_locations(node)

    def lift_methods(self, cls: ast.ClassDef) -> None:
        """Move the generator methods of a class into functions that take the object.

        Python code gets an iterator over all values, computed when it calls the method.
        """
        lifted: dict[str, str] = {}
        own = self.own_iterator(cls)
        if own is not None:
            cls.body = [m for m in cls.body if getattr(m, "name", "") != "__iter__"]
            cls.pyrs_own_iterator = True  # type: ignore[attr-defined]
            self.known[own.name] = own
            lifted["__iter__"] = own.name
        for i, m in enumerate(cls.body):
            if not isinstance(m, ast.FunctionDef):
                continue
            m = _with_yield(m)
            if not is_generator(m):
                continue
            if m.decorator_list or not m.args.args:
                raise self.fail(m, "Decorated generator methods are not supported", None)
            endless = any(
                isinstance(n, ast.While)
                and isinstance(n.test, ast.Constant)
                and not any(isinstance(b, (ast.Break, ast.Return)) for b in _inside(n.body))
                for n in _inside(m.body)
            )
            self.check_names(m)
            name = f"_{cls.name}_{m.name.strip('_')}_items"
            lifted[m.name] = name
            made = copy.deepcopy(m)
            made.name = name
            this = made.args.args[0]
            for s in made.body:
                _Renamed(this.arg, "__pyrs_this").visit(s)
            this.arg, this.annotation = "__pyrs_this", ast.copy_location(_name(cls.name), m)
            self.known[name] = made
            # The method itself, for Python.
            wrapper = copy.deepcopy(m)
            given = [_name(a.arg) for a in m.args.args]
            values = ast.Subscript(_name("list"), self.item_type(m), ast.Load())
            wrapper.args.args.insert(1, ast.arg(arg="__pyrs_out", annotation=values))
            wrapper.returns = ast.Constant(None)
            add = ast.Attribute(_name("__pyrs_out"), "append", ast.Load())
            keep = ast.Expr(ast.Call(add, [_name("__pyrs_x")], []))
            wrapper.body = [
                ast.For(target=_store("__pyrs_x"), iter=_call(name, *given), body=[keep], orelse=[])
            ]
            wrapper.pyrs_checked = True  # type: ignore[attr-defined]
            wrapper.pyrs_iterator = "endless" if endless else "values"  # type: ignore[attr-defined]
            cls.body[i] = ast.fix_missing_locations(wrapper)
        cls.pyrs_generators = lifted  # type: ignore[attr-defined]

    def own_iterator(self, cls: ast.ClassDef) -> ast.FunctionDef | None:
        """A generator over `__next__` for a class whose `__iter__` returns the object itself."""
        methods = {m.name: m for m in cls.body if isinstance(m, ast.FunctionDef)}
        step, start = methods.get("__next__"), methods.get("__iter__")
        if step is None or start is None or ast.unparse(start.body[-1]) != "return self":
            return None
        if any(not isinstance(s, ast.Expr) for s in start.body[:-1]):
            raise self.fail(start, "An __iter__ that returns self can do nothing else", None)
        if step.returns is None or "None" in ast.unparse(step.returns):
            raise self.fail(step, "__next__ must be annotated with a type other than None", None)
        name = f"_{cls.name}_iter_items"
        source = (
            f"def {name}(__pyrs_this: {cls.name}) -> Iterator[int]:\n    while True:\n"
            "        try:\n            __pyrs_x = __pyrs_this.__next__()\n"
            "        except StopIteration:\n            return\n        yield __pyrs_x\n"
        )
        made = ast.parse(source).body[0]
        assert isinstance(made, ast.FunctionDef) and isinstance(made.returns, ast.Subscript)
        made.returns.slice = copy.deepcopy(step.returns)
        for n in ast.walk(made):
            if isinstance(n, (ast.expr, ast.stmt, ast.arg)):
                ast.copy_location(n, step)
        made.pyrs_checked = True  # type: ignore[attr-defined]
        return made

    def resolve(self, func: ast.FunctionDef, found: UsesGenerator) -> ast.FunctionDef:
        """`func` with a use of a generator method replaced by a use of its function."""
        func = copy.deepcopy(func)
        if not getattr(func, "pyrs_checked", False):
            self.check_names(func)
        change = _Resolved(found)
        func.body = [change.visit(s) for s in func.body]  # type: ignore[misc]
        if not change.done:
            raise self.fail(found.node, "This use of a generator method is not supported", None)
        self.rewrite(func, checked=True)
        self.finish_helpers()
        return func

    def finish_helpers(self) -> None:
        while todo := sorted(self.helpers.keys() - self.definitions.keys()):
            for name in todo:
                self.definitions[name] = self.helpers[name]
                self.rewrite(self.helpers[name], checked=True)

    def check_names(self, node: ast.FunctionDef) -> None:
        for n in ast.walk(node):
            ident = getattr(n, "id", None) or getattr(n, "arg", None)
            if isinstance(ident, str) and ident.startswith("__pyrs_"):
                raise self.fail(n, "Names starting with '__pyrs_' are reserved", None)
            if isinstance(n, ast.FunctionDef):
                n.pyrs_checked = True  # type: ignore[attr-defined]

    def is_generator_call(self, node: ast.AST) -> bool:
        return (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id in self.known
            and node.func.id not in self.hidden
            and all(k.arg != _SINK for k in node.keywords)
        )

    @staticmethod
    def with_sink(node: ast.Call, sink: str) -> ast.Call:
        given = ast.keyword(arg=_SINK, value=_name(sink))
        return ast.copy_location(ast.Call(node.func, node.args, [*node.keywords, given]), node)

    # --- uses ---

    def rewrite(self, func: ast.FunctionDef, *, checked: bool = False) -> None:
        """Rewrite the loops and calls in `func` that use generators."""
        if not any(self.is_generator_call(n) for n in ast.walk(func)):
            return
        if not checked:
            self.check_names(func)
        outer = self.hidden
        self.hidden = outer | (local_names(func) & self.known.keys())
        try:
            for n in _inside(func.body):
                if isinstance(n, ast.FunctionDef):
                    self.rewrite(n, checked=True)
            made: list[ast.FunctionDef] = []
            func.body = self.block(func.body, func, made)
            first = isinstance(func.body[0], ast.Expr) and isinstance(
                func.body[0].value, ast.Constant
            )
            func.body[int(first) : int(first)] = made
            for f in made:
                self.rewrite(f, checked=True)
            ast.fix_missing_locations(func)
        finally:
            self.hidden = outer

    def block(
        self, body: list[ast.stmt], func: ast.FunctionDef, made: list[ast.FunctionDef]
    ) -> list[ast.stmt]:
        out: list[ast.stmt] = []
        for s in body:
            if isinstance(s, ast.FunctionDef):
                out.append(s)
                continue
            if isinstance(s, ast.For):
                source = self.loop_source(s)
                if source is not None:
                    new = self.loop(s, *source, func, made)
                    out += [ast.fix_missing_locations(ast.copy_location(n, s)) for n in new]
                    continue
            for name in ("body", "orelse", "finalbody"):
                inner = getattr(s, name, None)
                if inner:
                    setattr(s, name, self.block(inner, func, made))
            for h in getattr(s, "handlers", []) or getattr(s, "cases", []):
                h.body = self.block(h.body, func, made)
            _Values(self).visit(s)
            out.append(s)
        return out

    def loop_source(self, node: ast.For) -> tuple[ast.Call, str, ast.expr | None] | None:
        """(generator call, "" or enumerate or islice, its second argument) of a loop."""
        it = node.iter
        if self.is_generator_call(it):
            assert isinstance(it, ast.Call)
            return it, "", None
        if (
            isinstance(it, ast.Call)
            and it.args
            and len(it.args) <= 2
            and not it.keywords
            and self.is_generator_call(it.args[0])
        ):
            name = it.func.attr if isinstance(it.func, ast.Attribute) else ast.unparse(it.func)
            second = it.args[1] if len(it.args) == 2 else None
            if name == "enumerate" or (name == "islice" and second is not None):
                assert isinstance(it.args[0], ast.Call)
                return it.args[0], name, second
        return None

    def loop(
        self,
        node: ast.For,
        source: ast.Call,
        wrapper: str,
        extra: ast.expr | None,
        func: ast.FunctionDef,
        made: list[ast.FunctionDef],
    ) -> list[ast.stmt]:
        passed_on = self.passed_on(node)
        if passed_on is not None and not wrapper:
            stop = ast.UnaryOp(ast.Not(), self.with_sink(source, passed_on))
            return [ast.If(stop, [_returns(False)], [])]
        self.count += 1
        name, result, item, counter = (
            f"__pyrs_{part}_{self.count}" for part in ("body", "result", "item", "counter")
        )
        for a in [*source.args, *(k.value for k in source.keywords)]:
            _Values(self).visit(a)
        before: list[ast.stmt] = []
        go_on: ast.expr = ast.Constant(True)
        value: ast.expr = _name(item)
        prefix: list[ast.stmt] = []
        shared = self.shared_names(node, func)
        if wrapper:
            start = extra or ast.Constant(0)
            before.append(ast.Assign(targets=[_store(counter)], value=start))
            shared.add(counter)
        if wrapper == "enumerate":
            value = ast.Tuple(
                elts=[ast.BinOp(_name(counter), ast.Sub(), ast.Constant(1)), value], ctx=ast.Load()
            )
            prefix.append(ast.AugAssign(_store(counter), ast.Add(), ast.Constant(1)))
        elif wrapper == "islice":
            go_on = ast.Compare(_name(counter), [ast.Gt()], [ast.Constant(0)])
            prefix.append(ast.AugAssign(_store(counter), ast.Sub(), ast.Constant(1)))
        leave = _Leave(go_on, result)
        body = leave.statements(node.body)
        prefix.append(ast.Assign(targets=[node.target], value=value))
        if shared:
            prefix.insert(0, ast.Nonlocal(names=sorted(shared)))
        handler = ast.FunctionDef(
            name=name,
            args=ast.arguments(
                posonlyargs=[], args=[ast.arg(arg=item)], kwonlyargs=[], kw_defaults=[], defaults=[]
            ),
            body=[*prefix, *body, ast.Return(copy.deepcopy(go_on))],
            decorator_list=[],
            returns=_name("bool"),
            type_params=[],
        )
        handler.pyrs_untyped = True  # type: ignore[attr-defined]
        handler.pyrs_checked = True  # type: ignore[attr-defined]
        made.append(ast.fix_missing_locations(ast.copy_location(handler, node)))

        finished: ast.expr = self.with_sink(source, name)
        if wrapper == "islice":
            enough = ast.Compare(_name(counter), [ast.LtE()], [ast.Constant(0)])
            # Reaching the limit is an ordinary end; a `break` leaves the count above zero.
            if node.orelse:
                raise self.fail(node, "for/else over islice() is not supported", None)
            finished = ast.BoolOp(op=ast.Or(), values=[enough, finished])
        if leave.returns:
            nothing = func.returns is None or (
                isinstance(func.returns, ast.Constant) and func.returns.value is None
            )
            kept = _name("bool") if nothing else copy.deepcopy(func.returns)
            assert kept is not None
            annotation = ast.Subscript(value=_name("list"), slice=kept, ctx=ast.Load())
            empty = ast.List(elts=[], ctx=ast.Load())
            before.append(ast.AnnAssign(_store(result), annotation, empty, simple=1))
            done = f"__pyrs_done_{self.count}"
            pop = ast.Call(ast.Attribute(_name(result), "pop", ast.Load()), [], [])
            out: list[ast.stmt] = [
                *before,
                ast.Assign(targets=[_store(done)], value=finished),
                ast.If(_name(result), [ast.Return(None if nothing else pop)], []),
            ]
            finished = _name(done)
        else:
            out = before
        orelse = self.block(node.orelse, func, made)
        out.append(ast.If(test=finished, body=orelse or [ast.Pass()], orelse=[]))
        return out

    @staticmethod
    def passed_on(node: ast.For) -> str | None:
        """The receiver in `for x in ...: if not receiver(x): return False`, as in yield from."""
        body = node.body[0] if len(node.body) == 1 and not node.orelse else None
        if (
            isinstance(node.target, ast.Name)
            and isinstance(body, ast.If)
            and ast.unparse(body)
            == ast.unparse(_Yields._stop_unless(_call(_SINK, _name(node.target.id))))
        ):
            return _SINK
        return None

    def shared_names(self, node: ast.For, func: ast.FunctionDef) -> set[str]:
        """Variables of `func` that the loop assigns and that matter outside one iteration."""
        body: list[ast.stmt] = [ast.Assign(targets=[node.target], value=ast.Constant(0))]
        body += node.body
        stored = {
            n.id
            for n in _inside(body)
            if isinstance(n, ast.Name) and isinstance(n.ctx, (ast.Store, ast.Del))
        }
        params = param_names(func)
        shared = {n for n in stored if not self.is_private(n, node, body, func, params)}
        inside = {id(n) for n in ast.walk(node)}
        kept = {
            n.id
            for n in _inside(func.body)
            if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store) and id(n) not in inside
        }
        for name in sorted(shared - kept - params):
            raise self.fail(
                node,
                f"'{name}' needs a value before this loop over a generator",
                f"Assign '{name}' at the start of '{func.name}'",
            )
        return shared

    def is_private(
        self,
        name: str,
        node: ast.For,
        body: list[ast.stmt],
        func: ast.FunctionDef,
        params: set[str],
    ) -> bool:
        inside = {id(n) for n in ast.walk(node)}
        others = [
            n
            for n in _inside(func.body, stop=())
            if isinstance(n, ast.Name) and n.id == name and id(n) not in inside
        ]
        if not others and name not in params:
            return True  # reading it too early is reported when the body is compiled
        if not _starts_fresh(name, body):
            return False
        # The `Load()` and `Store()` nodes of a parsed file are shared, so they have no position.
        position = [id(n) for n in _inside(func.body, stop=()) if isinstance(n, ast.Name)]
        end = max((i for i, n in enumerate(position) if n in inside), default=0)
        repeated = any(
            isinstance(n, _LOOPS) and n is not node and any(m is node for m in ast.walk(n))
            for n in _inside(func.body, stop=())
        )
        bound = _bound_again(name, func.body, node)
        loads = [n for n in others if isinstance(n.ctx, ast.Load) and id(n) not in bound]
        if repeated:
            return not loads
        return all(position.index(id(n)) < end for n in loads)

    # --- values ---

    def numbered(self, node: ast.expr) -> ast.expr:
        """`enumerate(gen(...), start)` as a call of a generator that counts."""
        if not (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "enumerate"
            and "enumerate" not in self.hidden
            and len(node.args) in (1, 2)
            and self.is_generator_call(node.args[0])
            and not (node.keywords and (len(node.args) > 1 or node.keywords[0].arg != "start"))
        ):
            return node
        inner = node.args[0]
        assert isinstance(inner, ast.Call) and isinstance(inner.func, ast.Name)
        source = self.known[inner.func.id]
        name = f"_numbered_{source.name.lstrip('_')}"
        if name not in self.known:
            made = copy.deepcopy(source)
            made.name = name
            pair = ast.Tuple([_name("int"), self.item_type(source)], ast.Load())
            item = ast.Subscript(_name("tuple"), pair, ast.Load())
            made.returns = ast.Subscript(_name("Iterator"), item, ast.Load())
            given: list[ast.expr] = [
                _name(a.arg) for a in [*made.args.posonlyargs, *made.args.args]
            ]
            options = [ast.keyword(arg=a.arg, value=_name(a.arg)) for a in made.args.kwonlyargs]
            made.args.kwonlyargs.append(ast.arg(arg="__pyrs_i", annotation=_name("int")))
            made.args.kw_defaults.append(None)
            value = ast.Tuple([_name("__pyrs_i"), _name("__pyrs_x")], ast.Load())
            made.body = [
                ast.For(
                    target=_store("__pyrs_x"),
                    iter=ast.Call(_name(source.name), given, options),
                    body=[
                        ast.Expr(ast.Yield(value)),
                        ast.AugAssign(_store("__pyrs_i"), ast.Add(), ast.Constant(1)),
                    ],
                    orelse=[],
                )
            ]
            made.pyrs_checked = True  # type: ignore[attr-defined]
            ast.fix_missing_locations(ast.copy_location(made, source))
            self.known[name] = made
            self.helpers[name] = self.define(copy.deepcopy(made))
        start = node.args[1] if len(node.args) == 2 else ast.Constant(0)
        if node.keywords:
            start = node.keywords[0].value
        count = ast.keyword(arg="__pyrs_i", value=start)
        call = ast.Call(_name(name), inner.args, [*inner.keywords, count])
        return ast.fix_missing_locations(ast.copy_location(call, node))

    def helper(self, kind: str, node: ast.Call) -> str:
        """A function made from a generator: all its values in a list, only the first, ..."""
        assert isinstance(node.func, ast.Name)
        source = self.known[node.func.id]
        name = f"_{kind}_of_{source.name.lstrip('_')}"
        if name in self.helpers:
            return name
        item = self.item_type(source) if source.returns is not None else None
        assert item is not None
        args = copy.deepcopy(source.args)
        given = [_name(a.arg) for a in [*args.posonlyargs, *args.args]]
        options = [ast.keyword(arg=a.arg, value=_name(a.arg)) for a in args.kwonlyargs]
        call: ast.expr = ast.Call(func=_name(source.name), args=list(given), keywords=options)
        it: ast.expr = _name("__pyrs_x")
        returns: ast.expr = copy.deepcopy(item)
        types = copy.deepcopy(source.type_params)

        def takes(function: str, result: ast.expr) -> ast.expr:
            """Add a parameter for a function of one value; returns a call of it."""
            kinds = ast.Tuple([ast.List([copy.deepcopy(item)], ast.Load()), result], ast.Load())
            annotation = ast.Subscript(_name("Callable"), kinds, ast.Load())
            args.kwonlyargs.append(ast.arg(arg=function, annotation=annotation))
            args.kw_defaults.append(None)
            return _call(function, _name("__pyrs_x"))

        head: list[ast.stmt] = []
        tail: list[ast.stmt] = [ast.Raise(exc=_name("StopIteration"), cause=None)]
        if kind.startswith("map"):
            types.append(ast.TypeVar(name="PyrsValue"))
            returns = _name("PyrsValue")
            it = takes(_VALUE, _name("PyrsValue"))
        body: list[ast.stmt] = [ast.Return(it)]
        if "_or_none" in kind:
            returns = ast.BinOp(returns, ast.BitOr(), ast.Constant(None))
            tail = [ast.Return(ast.Constant(None))]
        elif kind in ("any", "all"):
            returns = _name("bool")
            tail = [_returns(kind == "all")]
            body = [_returns(kind == "any")]
        elif "first" not in kind:
            returns = ast.Subscript(value=_name("list"), slice=returns, ctx=ast.Load())
            empty = ast.List(elts=[], ctx=ast.Load())
            head = [ast.AnnAssign(_store("__pyrs_out"), copy.deepcopy(returns), empty, simple=1)]
            append = ast.Attribute(_name("__pyrs_out"), "append", ast.Load())
            body = [ast.Expr(ast.Call(append, [it], []))]
            tail = [ast.Return(_name("__pyrs_out"))]
            if kind == "take":
                args.kwonlyargs.append(ast.arg(arg="__pyrs_limit", annotation=_name("int")))
                args.kw_defaults.append(None)
                call = _call("islice", call, _name("__pyrs_limit"))
        if kind.endswith("_if") or kind in ("any", "all"):
            test = takes(_TEST, _name("bool"))
            if kind == "all":
                test = ast.UnaryOp(ast.Not(), test)
            body = [ast.If(test, body, [])]
        loop = ast.For(target=_store("__pyrs_x"), iter=call, body=body, orelse=[])
        made = ast.FunctionDef(
            name=name,
            args=args,
            body=[*head, loop, *tail],
            decorator_list=[],
            returns=returns,
            type_params=types,
        )
        ast.fix_missing_locations(ast.copy_location(made, source))
        made.pyrs_checked = True  # type: ignore[attr-defined]
        for attr in ("pyrs_origin", "pyrs_source"):
            if hasattr(source, attr):
                setattr(made, attr, getattr(source, attr))
        self.helpers[name] = made
        return name


class _Values(ast.NodeTransformer):
    """Generators whose values are collected or searched inside an expression."""

    def __init__(self, owner: Generators) -> None:
        self.owner = owner

    def visit_FunctionDef(self, node: ast.FunctionDef) -> ast.stmt:
        return node

    def _collected(self, node: ast.Call) -> ast.Call:
        for i, a in enumerate(node.args):
            node.args[i] = self.visit(a)
        for kw in node.keywords:
            kw.value = self.visit(kw.value)
        name = self.owner.helper("list", node)
        return ast.copy_location(ast.Call(_name(name), node.args, node.keywords), node)

    def visit_comprehension(self, node: ast.comprehension) -> ast.comprehension:
        self.generic_visit(node)
        return node

    def visit_Call(self, node: ast.Call) -> ast.AST:
        node.args = [self.owner.numbered(a) for a in node.args]
        name = node.func.attr if isinstance(node.func, ast.Attribute) else ast.unparse(node.func)
        first = node.args[0] if node.args else None
        if self.owner.is_generator_call(node):
            raise self.owner.fail(
                node,
                "A generator can only be used in a loop or by a call that takes its values",
                "Use list(...) to keep all its values",
            )
        if first is not None and self.owner.is_generator_call(first):
            assert isinstance(first, ast.Call)
            if name in _CONSUMERS:
                node.args[0] = self._collected(first)
                self.generic_visit(node)
                return node
            elif name == "next" and len(node.args) <= 2 and not node.keywords:
                func = _name(self.owner.helper(self._first(node), first))
                return ast.copy_location(ast.Call(func, first.args, first.keywords), node)
            elif name == "islice" and len(node.args) == 2:
                func = _name(self.owner.helper("take", first))
                limit = ast.keyword(arg="__pyrs_limit", value=node.args[1])
                call = ast.Call(func, first.args, [*first.keywords, limit])
                return ast.fix_missing_locations(ast.copy_location(call, node))
        if isinstance(first, ast.GeneratorExp) and self._uses_generator(first):
            if name in _CONSUMERS:
                node.args[0] = self._with_functions("map", first)
            elif name in ("any", "all") and len(node.args) == 1:
                return self._with_functions(name, first)
            elif name == "next" and len(node.args) <= 2:
                return self._with_functions("map_" + self._first(node), first)
        self.generic_visit(node)
        return node

    def _first(self, node: ast.Call) -> str:
        """Which helper computes `next(...)`, with or without `None` as default."""
        if len(node.args) == 1:
            return "first"
        default = node.args[1]
        if not (isinstance(default, ast.Constant) and default.value is None):
            raise self.owner.fail(
                default, "Only None is supported as the default of next() here", None
            )
        return "first_or_none"

    def visit_GeneratorExp(self, node: ast.GeneratorExp) -> ast.AST:
        if self.owner.is_generator_call(node.generators[0].iter):
            raise self.owner.fail(
                node, "This use of a generator may stop early; write it as a loop", None
            )
        self.generic_visit(node)
        return node

    def visit_Starred(self, node: ast.Starred) -> ast.AST:
        if self.owner.is_generator_call(node.value):
            assert isinstance(node.value, ast.Call)
            node.value = self._collected(node.value)
        self.generic_visit(node)
        return node

    def _with_functions(
        self, kind: str, node: ast.ListComp | ast.SetComp | ast.GeneratorExp
    ) -> ast.Call:
        """Pass the element and the condition of a comprehension to a helper as lambdas."""
        gen = node.generators[0]
        source = gen.iter
        assert isinstance(source, ast.Call)
        if len(node.generators) > 1:
            raise self.owner.fail(node, "Write this comprehension as a loop", None)
        item = "__pyrs_v"
        parts: dict[str, ast.expr] = {}
        if isinstance(gen.target, ast.Name):
            parts[gen.target.id] = _name(item)
        elif isinstance(gen.target, ast.Tuple) and all(
            isinstance(e, ast.Name) for e in gen.target.elts
        ):
            for i, e in enumerate(gen.target.elts):
                assert isinstance(e, ast.Name)
                parts[e.id] = ast.Subscript(_name(item), ast.Constant(i), ast.Load())
        else:
            raise self.owner.fail(gen.target, "Write this comprehension as a loop", None)

        def function(value: ast.expr) -> ast.Lambda:
            args = ast.arguments(
                posonlyargs=[], args=[ast.arg(arg=item)], kwonlyargs=[], kw_defaults=[], defaults=[]
            )
            return ast.Lambda(args=args, body=Substitute(parts).visit(copy.deepcopy(value)))

        def truth(tests: list[ast.expr]) -> ast.expr:
            test = tests[0] if len(tests) == 1 else ast.BoolOp(op=ast.And(), values=tests)
            return _call("bool", test)

        functions: list[ast.keyword] = []
        if kind == "any":
            functions = [ast.keyword(_TEST, function(truth([*gen.ifs, node.elt])))]
        elif kind == "all":
            test = truth([node.elt])
            if gen.ifs:
                skipped = ast.UnaryOp(ast.Not(), truth(gen.ifs))
                test = ast.BoolOp(op=ast.Or(), values=[skipped, test])
            functions = [ast.keyword(_TEST, function(test))]
        else:
            functions = [ast.keyword(_VALUE, function(node.elt))]
            if gen.ifs:
                kind += "_if"
                functions.append(ast.keyword(_TEST, function(truth(gen.ifs))))
        for a in [*source.args, *(k.value for k in source.keywords)]:
            self.visit(a)
        name = self.owner.helper(kind, source)
        call = ast.Call(_name(name), source.args, [*source.keywords, *functions])
        return ast.fix_missing_locations(ast.copy_location(call, node))

    def _uses_generator(self, node: ast.AST | None) -> bool:
        kinds = (ast.ListComp, ast.SetComp, ast.GeneratorExp)
        if isinstance(node, kinds):
            node.generators[0].iter = self.owner.numbered(node.generators[0].iter)
        return isinstance(node, kinds) and self.owner.is_generator_call(node.generators[0].iter)

    def visit_ListComp(self, node: ast.ListComp) -> ast.AST:
        if self._uses_generator(node):
            return self._with_functions("map", node)
        self.generic_visit(node)
        return node

    def visit_DictComp(self, node: ast.DictComp) -> ast.AST:
        node.generators[0].iter = self.owner.numbered(node.generators[0].iter)
        if self.owner.is_generator_call(node.generators[0].iter):
            pair = ast.Tuple([node.key, node.value], ast.Load())
            pairs = ast.copy_location(ast.ListComp(pair, node.generators), node)
            made = _call("dict", self._with_functions("map", pairs))
            return ast.fix_missing_locations(ast.copy_location(made, node))
        self.generic_visit(node)
        return node

    def visit_SetComp(self, node: ast.SetComp) -> ast.AST:
        if self._uses_generator(node):
            made = _call("set", self._with_functions("map", node))
            return ast.fix_missing_locations(ast.copy_location(made, node))
        self.generic_visit(node)
        return node


def _with_yield(m: ast.FunctionDef) -> ast.FunctionDef:
    """`return iter(self.items)` in `__iter__` as a generator."""
    last = m.body[-1]
    if (
        m.name == "__iter__"
        and isinstance(last, ast.Return)
        and isinstance(last.value, ast.Call)
        and ast.unparse(last.value.func) == "iter"
        and len(last.value.args) == 1
        and not any(isinstance(n, ast.Return) for s in m.body[:-1] for n in ast.walk(s))
    ):
        m = copy.deepcopy(m)
        source = ast.YieldFrom(last.value.args[0])
        m.body[-1] = ast.fix_missing_locations(ast.copy_location(ast.Expr(source), last))
        ast.copy_location(source, last.value)
    return m


def compile_generators(
    body: list[ast.stmt], fail: Fail
) -> tuple[list[ast.stmt], Generators | None]:
    """Replace the generators of a module by ordinary functions, along with their uses."""
    owner = Generators(body, fail)
    if not owner.known and not any(
        isinstance(m, ast.FunctionDef) and (m.name == "__next__" or is_generator(_with_yield(m)))
        for c in body
        if isinstance(c, ast.ClassDef)
        for m in c.body
    ):
        return body, None
    taken = {n.name for n in body if isinstance(n, (ast.FunctionDef, ast.ClassDef))}
    body = [copy.deepcopy(n) if isinstance(n, (ast.FunctionDef, ast.ClassDef)) else n for n in body]
    owner.known = {n.name: n for n in body if isinstance(n, ast.FunctionDef) and is_generator(n)}
    for node in body:
        if isinstance(node, ast.ClassDef):
            owner.lift_methods(node)
    body += [n for n in owner.known.values() if n not in body]
    originals = {name: copy.deepcopy(n) for name, n in owner.known.items()}
    for node in owner.known.values():
        owner.define(node)
    owner.known = originals
    for node in body:
        functions = node.body if isinstance(node, ast.ClassDef) else [node]
        for func in functions:
            if isinstance(func, ast.FunctionDef):
                checked = func.name in originals or hasattr(func, "pyrs_checked")
                owner.rewrite(func, checked=checked)
    owner.finish_helpers()
    for name in sorted(taken & owner.helpers.keys()):
        raise fail(owner.helpers[name], f"The name '{name}' is needed for this generator", None)
    return [*body, *owner.helpers.values()], owner
