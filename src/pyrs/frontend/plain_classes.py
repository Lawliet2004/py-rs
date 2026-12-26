"""Rewrite ordinary classes into the struct form that the compiler works with.

A class becomes a set of typed fields, methods, and one function that builds an instance. That
function is `__init__` with every `self.x` turned into a local variable until all fields have a
value. Base classes defined in the same module are merged into their subclasses.
"""

from __future__ import annotations

import ast
import copy
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field

from pyrs.frontend.classes import SETTER_PREFIX, returns_self
from pyrs.frontend.constants import NotConstant, evaluate

Fail = Callable[[ast.AST, str, str | None], Exception]

_ROOTS = frozenset({"object", "ABC"})


@dataclass
class _Members:
    """What a class consists of once its base classes are merged in."""

    fields: dict[str, ast.AnnAssign] = field(default_factory=dict)
    methods: dict[str, ast.FunctionDef] = field(default_factory=dict)
    constants: dict[str, ast.expr] = field(default_factory=dict)
    init: ast.FunctionDef | None = None
    abstract: set[str] = field(default_factory=set)


def constructor_name(cls: str) -> str:
    return f"_new_{cls}"


def _name(ident: str, *, store: bool = False) -> ast.Name:
    return ast.Name(id=ident, ctx=ast.Store() if store else ast.Load())


def _at(node: ast.AST, where: ast.AST) -> ast.AST:
    for n in ast.walk(node):
        if isinstance(n, (ast.expr, ast.stmt, ast.arg)) and not hasattr(n, "lineno"):
            ast.copy_location(n, where)
    return node


def _special_base(node: ast.ClassDef) -> str | None:
    """`NamedTuple` or `Enum` if the class is one."""
    for b in node.bases:
        name = b.attr if isinstance(b, ast.Attribute) else b.id if isinstance(b, ast.Name) else ""
        if name in ("NamedTuple", "Enum"):
            return name
    return None


def _is_self(node: ast.AST) -> bool:
    return isinstance(node, ast.Name) and node.id == "self"


def _dataclass_decorator(cls: ast.ClassDef) -> ast.expr | None:
    for dec in cls.decorator_list:
        fn = dec.func if isinstance(dec, ast.Call) else dec
        if (isinstance(fn, ast.Name) and fn.id == "dataclass") or (
            isinstance(fn, ast.Attribute) and fn.attr == "dataclass"
        ):
            return dec
    return None


def _decorators(func: ast.FunctionDef) -> set[str]:
    return {
        d.id if isinstance(d, ast.Name) else d.attr if isinstance(d, ast.Attribute) else "?"
        for d in func.decorator_list
    }


class ClassRewriter:
    """Rewrites the classes of one module."""

    def __init__(self, body: list[ast.stmt], fail: Fail) -> None:
        self.fail = fail
        self.nodes = {n.name: n for n in body if isinstance(n, ast.ClassDef)}
        self.returns = {n.name: n.returns for n in body if isinstance(n, ast.FunctionDef)}
        self.members: dict[str, _Members] = {}
        self.constants: dict[tuple[str, str], ast.expr] = {}
        self.enums: dict[str, list[ast.expr]] = {}

    def handles(self, node: ast.ClassDef) -> bool:
        """Whether `node` is a plain class, or a dataclass using more than plain fields."""
        if node.keywords or node.type_params:
            return False
        if _dataclass_decorator(node) is None and node.decorator_list:
            return False
        if _special_base(node) is not None:
            return len(node.bases) == 1
        for b in node.bases:
            if not isinstance(b, ast.Name):
                return False
            base = self.nodes.get(b.id)
            if b.id not in _ROOTS and (base is None or base is node or not self.handles(base)):
                return False
        return True

    def rewrite(self, node: ast.ClassDef) -> list[ast.stmt]:
        special = _special_base(node)
        if special == "Enum":
            return [self._enum(node)]
        decorator = _dataclass_decorator(node)
        if special == "NamedTuple":
            # A tuple with names is a frozen struct that is compared field by field.
            options = [ast.keyword(k, ast.Constant(True)) for k in ("frozen", "order")]
            decorator = ast.Call(func=_name("dataclass"), args=[], keywords=options)
            node = copy.copy(node)
            node.bases, node.decorator_list = [], [decorator]
        members = self._merge(node)
        if members.abstract:
            return []  # Cannot be instantiated; only its subclasses are compiled.
        if decorator is None and members.init is None:
            members.init = _empty_init(node)
        made: list[ast.stmt] = []
        flags = {"frozen": False, "order": False, "eq": True, "repr": True}
        fields = list(members.fields.values())
        post_init = "__post_init__" in members.methods and decorator is not None
        if decorator is None:
            assert members.init is not None
            flags.update(eq=False, repr=False)
            fields, build = self._constructor(node, members)
            made.append(build)
        elif isinstance(decorator, ast.Call):
            for kw in decorator.keywords:
                value = kw.value.value if isinstance(kw.value, ast.Constant) else None
                if kw.arg in flags and isinstance(value, bool):
                    flags[kw.arg] = value
                elif not (kw.arg == "slots" and isinstance(value, bool)):
                    raise self.fail(kw, f"Unsupported @dataclass option '{kw.arg}'", None)
        if post_init:
            made.append(self._post_init_constructor(node, fields))
        methods = [self._method(node, m, members) for m in members.methods.values()]
        out = ast.ClassDef(
            name=node.name,
            bases=[],
            keywords=[],
            body=[*(copy.deepcopy(f) for f in fields), *methods] or [ast.Pass()],
            decorator_list=[_name("dataclass")],
            type_params=[],
        )
        ast.copy_location(out, node)
        out.pyrs_flags = flags  # type: ignore[attr-defined]
        out.pyrs_init = constructor_name(node.name) if made else None  # type: ignore[attr-defined]
        out.pyrs_like_tuple = special == "NamedTuple"  # type: ignore[attr-defined]
        out.pyrs_constants = {  # type: ignore[attr-defined]
            k: ast.literal_eval(v) for k, v in members.constants.items()
        }
        return [_at(out, node), *(_at(m, node) for m in made)]  # type: ignore[list-item]

    def _enum(self, node: ast.ClassDef) -> ast.ClassDef:
        """An enum member is a frozen struct with a name and a value."""
        values: dict[str, object] = {}
        methods: list[ast.stmt] = []
        for item in node.body:
            if isinstance(item, ast.FunctionDef):
                if item.name.startswith("__") and item.name not in ("__str__", "__repr__"):
                    raise self.fail(item, f"Enum method '{item.name}' is not supported", None)
                methods.append(copy.deepcopy(item))
            elif isinstance(item, ast.Assign) and isinstance(item.targets[0], ast.Name):
                value = item.value
                if isinstance(value, ast.Call) and ast.unparse(value) in ("auto()", "enum.auto()"):
                    last = list(values.values())[-1] if values else 0
                    if type(last) is not int:
                        raise self.fail(item, "auto() needs integer values before it", None)
                    result: object = max(v for v in [0, *values.values()] if type(v) is int) + 1
                else:
                    try:
                        result = evaluate(value, dict(values), {})
                    except NotConstant:
                        result = None
                if len(item.targets) != 1 or type(result) not in (int, str, float):
                    raise self.fail(item, "Enum values must be constant numbers or strings", None)
                values[item.targets[0].id] = result
            elif not (isinstance(item, ast.Expr) and isinstance(item.value, ast.Constant)):
                raise self.fail(item, "Unsupported statement in an Enum", None)
        kinds = {type(v).__name__ for v in values.values()}
        if len(kinds) != 1:
            raise self.fail(node, f"All values of enum '{node.name}' must have one type", None)
        first = {v: k for k, v in reversed(values.items())}  # repeated values are aliases
        members: list[ast.expr] = []
        for name, value in values.items():
            args: list[ast.expr] = [ast.Constant(first[value]), ast.Constant(value)]
            member = ast.Call(func=_name(node.name), args=args, keywords=[])
            self.constants[node.name, name] = member
            if first[value] == name:
                members.append(member)
        self.enums[node.name] = members
        kind = kinds.pop()
        source = (
            f"class {node.name}:\n    name: str\n    value: {kind}\n"
            f"    def __repr__(self) -> str:\n"
            f"        return f'<{node.name}.{{self.name}}: {{self.value!r}}>'\n"
            f"    def __str__(self) -> str:\n        return f'{node.name}.{{self.name}}'\n"
            f"    @staticmethod\n    def _of_value(value: {kind}) -> {node.name}:\n"
            f"        for member in {node.name}:\n"
            f"            if member.value == value:\n                return member\n"
            f"        raise ValueError(f'{{value!r}} is not a valid {node.name}')\n"
        )
        out = ast.parse(source).body[0]
        assert isinstance(out, ast.ClassDef)
        for n in ast.walk(out):
            if isinstance(n, (ast.expr, ast.stmt, ast.arg)):
                ast.copy_location(n, node)
        own = {m.name for m in methods if isinstance(m, ast.FunctionDef)}
        methods = [m for m in out.body if getattr(m, "name", "") not in own] + methods
        out.body = [
            _ClassConstants(self.constants, node.name, self.enums).visit(m) for m in methods
        ]
        out.decorator_list = [_name("dataclass")]
        out.pyrs_flags = {"frozen": True, "order": False, "eq": True, "repr": True}  # type: ignore[attr-defined]
        out.pyrs_members = {n: (first[v], v) for n, v in values.items()}  # type: ignore[attr-defined]
        _at(out, node)
        return out

    # --- merging base classes ---

    def _merge(self, node: ast.ClassDef) -> _Members:
        if node.name in self.members:
            return self.members[node.name]
        out = _Members()
        bases = [b.id for b in node.bases if isinstance(b, ast.Name) and b.id not in _ROOTS]
        if len(bases) > 1:
            raise self.fail(node, f"Class '{node.name}' has more than one base class", None)
        for b in bases:
            parent = self._merge(self.nodes[b])
            if (_dataclass_decorator(self.nodes[b]) is None) != (
                _dataclass_decorator(node) is None
            ) and (parent.fields or parent.init):
                raise self.fail(
                    node, f"'{node.name}' and its base must both be dataclasses, or neither", None
                )
            out.fields.update(parent.fields)
            out.methods.update(parent.methods)
            out.constants.update(parent.constants)
            out.init = parent.init
            out.abstract = set(parent.abstract)
        parent = self._merge(self.nodes[bases[0]]) if bases else _Members()
        is_data = _dataclass_decorator(node) is not None
        for item in node.body:
            if isinstance(item, ast.FunctionDef):
                self._add_method(node, item, parent, out)
            elif isinstance(item, ast.AnnAssign) and isinstance(item.target, ast.Name):
                name = item.target.id
                if _is_class_var(item.annotation) or (not is_data and item.value is not None):
                    self._add_constant(node, name, item.value, item, out)
                else:
                    out.fields[name] = item
            elif isinstance(item, ast.Assign):
                for t in item.targets:
                    if not isinstance(t, ast.Name):
                        raise self.fail(item, "Unsupported assignment in a class body", None)
                    if t.id != "__slots__":
                        if is_data:
                            raise self.fail(
                                item, "All @dataclass fields must have type annotations", None
                            )
                        self._add_constant(node, t.id, item.value, item, out)
            elif not (
                isinstance(item, ast.Pass)
                or isinstance(item, ast.Expr)
                and isinstance(item.value, ast.Constant)
            ):
                raise self.fail(
                    item, f"Unsupported statement '{type(item).__name__}' in a class", None
                )
        self.members[node.name] = out
        return out

    def _add_constant(
        self, cls: ast.ClassDef, name: str, value: ast.expr | None, node: ast.AST, out: _Members
    ) -> None:
        env: dict[str, object] = {}
        try:
            for k, v in out.constants.items():
                env[k] = ast.literal_eval(v)
            result = evaluate(value, env, {}) if value is not None else None
        except (NotConstant, ValueError):
            result = None
        if not isinstance(result, (int, float, str, bool)):
            raise self.fail(
                node,
                f"Class attribute '{cls.name}.{name}' must be a constant number, string or bool",
                "Assign it in __init__ if every instance has its own value",
            )
        out.constants[name] = ast.Constant(result)

    def _add_method(
        self, cls: ast.ClassDef, func: ast.FunctionDef, parent: _Members, out: _Members
    ) -> None:
        func = copy.deepcopy(func)
        func.pyrs_owner = cls.name  # type: ignore[attr-defined]
        marks = _decorators(func)
        out.abstract.discard(func.name)
        if "abstractmethod" in marks:
            out.abstract.add(func.name)
            return
        func.decorator_list = [
            d for d in func.decorator_list if not (isinstance(d, ast.Name) and d.id == "override")
        ]
        for n in ast.walk(func):
            # Names with two leading underscores are private to the class that uses them.
            if isinstance(n, ast.Attribute) and n.attr.startswith("__"):
                if not n.attr.endswith("__"):
                    n.attr = f"_{cls.name.lstrip('_')}{n.attr}"
        if func.name.startswith("__") and not func.name.endswith("__"):
            func.name = f"_{cls.name.lstrip('_')}{func.name}"
        for i, d in enumerate(func.decorator_list):
            if isinstance(d, ast.Attribute) and d.attr == "setter":
                del func.decorator_list[i]
                func.name = SETTER_PREFIX + func.name
                func.returns = ast.copy_location(ast.Constant(None), func)
                break
        if func.name == "__exit__":
            self._plain_exit(func)
        if func.name in ("__enter__", "__iadd__", "__isub__", "__imul__", "__itruediv__"):
            if returns_self(func):
                # `with obj` and `obj += x` go on using `obj`, so the result is not needed.
                func.pyrs_returns_self = True  # type: ignore[attr-defined]
                func.returns = ast.copy_location(ast.Constant(None), func)
                for n in ast.walk(func):
                    if isinstance(n, ast.Return):
                        n.value = None
        if func.name == "__init__":
            func.body = self._inline_super_init(func, parent)
            out.init = func
            return
        for n in ast.walk(func):
            if _is_super_call(n):
                assert isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
                target = parent.methods.get(n.func.attr)
                if target is None:
                    raise self.fail(n, f"super() has no method '{n.func.attr}'", None)
                name = f"_{cls.name}_super_{n.func.attr.strip('_')}"
                if name not in out.methods:
                    kept = copy.deepcopy(target)
                    kept.name = name
                    out.methods[name] = kept
                n.func = ast.copy_location(
                    ast.Attribute(value=_name("self"), attr=name, ctx=ast.Load()), n.func
                )
                _at(n, func)
        if func.name == "__eq__":
            self._typed_equality(cls, func)
        out.methods[func.name] = func

    def _plain_exit(self, func: ast.FunctionDef) -> None:
        """`__exit__` that ignores the exception, which is all that compiled code can offer it."""
        a = func.args
        extra = {p.arg for p in [*a.args[1:], *a.kwonlyargs, a.vararg, a.kwarg] if p is not None}
        for n in ast.walk(ast.Module(body=func.body, type_ignores=[])):
            if isinstance(n, ast.Name) and n.id in extra:
                raise self.fail(n, "__exit__ cannot look at the exception in py-rs", None)
            if isinstance(n, ast.Return):
                if n.value is not None and not (
                    isinstance(n.value, ast.Constant) and not n.value.value
                ):
                    raise self.fail(n, "__exit__ cannot suppress exceptions in py-rs", None)
                n.value = None
        a.args, a.kwonlyargs, a.vararg, a.kwarg = a.args[:1], [], None, None
        a.defaults, a.kw_defaults = [], []
        func.returns = ast.copy_location(ast.Constant(None), func)

    def _typed_equality(self, cls: ast.ClassDef, func: ast.FunctionDef) -> None:
        """Compiled code only ever compares two instances of the same class."""
        args = func.args.args
        if len(args) != 2:
            return
        other, ann = args[1].arg, args[1].annotation
        if ann is None or not isinstance(ann, ast.Name) or ann.id in ("object", "Any"):
            args[1].annotation = _name(cls.name)
        first = func.body[0] if func.body else None
        if isinstance(first, ast.Expr) and len(func.body) > 1:
            first = func.body[1]
        if (
            isinstance(first, ast.If)
            and not first.orelse
            and isinstance(first.test, ast.UnaryOp)
            and isinstance(first.test.operand, ast.Call)
            and ast.unparse(first.test.operand.func) == "isinstance"
            and ast.unparse(first.test.operand.args[0]) == other
            and len(first.body) == 1
            and isinstance(first.body[0], ast.Return)
        ):
            func.body.remove(first)

    def _inline_super_init(self, func: ast.FunctionDef, parent: _Members) -> list[ast.stmt]:
        out: list[ast.stmt] = []
        for stmt in func.body:
            call = stmt.value if isinstance(stmt, ast.Expr) else None
            if call is None or not _is_super_call(call):
                out.append(stmt)
                continue
            assert isinstance(call, ast.Call)
            base = parent.init
            if base is None:
                if call.args or call.keywords:
                    raise self.fail(call, "The base class has no __init__ taking arguments", None)
                continue
            out += self._inlined(base, call)
        return out

    def _inlined(self, base: ast.FunctionDef, call: ast.Call) -> list[ast.stmt]:
        """The body of the base class's `__init__` with its parameters bound as locals."""
        if any(isinstance(n, ast.Return) for n in ast.walk(base)):
            raise self.fail(call, "The base class's __init__ contains 'return'", None)
        params = base.args.args[1:] + base.args.kwonlyargs
        defaults: dict[str, ast.expr] = {}
        tail = base.args.args[len(base.args.args) - len(base.args.defaults) :]
        defaults.update({a.arg: d for a, d in zip(tail, base.args.defaults, strict=True)})
        for a, d in zip(base.args.kwonlyargs, base.args.kw_defaults, strict=True):
            if d is not None:
                defaults[a.arg] = d
        given = {a.arg: v for a, v in zip(params, call.args, strict=False)}
        given.update({k.arg: k.value for k in call.keywords if k.arg is not None})
        names = {n.id for n in ast.walk(base) if isinstance(n, ast.Name)} - {"self"}
        local = {p.arg for p in params} | {
            n.id for n in ast.walk(base) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)
        }
        rename = {n: f"base_{n}" for n in names | local if n in local}
        out: list[ast.stmt] = []
        for p in params:
            value = given.get(p.arg, defaults.get(p.arg))
            if value is None or p.annotation is None:
                raise self.fail(call, f"super().__init__() needs a value for '{p.arg}'", None)
            out.append(
                ast.AnnAssign(
                    target=_name(rename[p.arg], store=True),
                    annotation=copy.deepcopy(p.annotation),
                    value=copy.deepcopy(value),
                    simple=1,
                )
            )
        for stmt in copy.deepcopy(base.body):
            for n in ast.walk(stmt):
                if isinstance(n, ast.Name) and n.id in rename:
                    n.id = rename[n.id]
            out.append(stmt)
        return [_at(s, call) for s in out]  # type: ignore[misc]

    # --- constructors ---

    def _constructor(
        self, cls: ast.ClassDef, members: _Members
    ) -> tuple[list[ast.AnnAssign], ast.FunctionDef]:
        assert members.init is not None
        init = _OwnClass(cls.name, getattr(cls, "pyrs_shown", cls.name)).visit(
            copy.deepcopy(members.init)
        )
        init = self._constants(cls, members).visit(init)
        assert isinstance(init, ast.FunctionDef)
        if not init.args.args or init.args.args[0].arg != "self":
            raise self.fail(init, "__init__ must take 'self' as its first parameter", None)
        if init.args.vararg or init.args.kwarg:
            raise self.fail(init, "__init__ cannot take *args or **kwargs", None)
        types = _FieldTypes(init, self.nodes, self.returns)
        types.known.update(
            {n: f.annotation for n, f in members.fields.items() if f.annotation is not None}
        )
        order: list[str] = []
        split = 0
        for i, stmt in enumerate(init.body):
            for n in ast.walk(stmt):
                if isinstance(n, ast.Attribute) and _is_self(n.value):
                    if isinstance(n.ctx, ast.Store) and n.attr not in order:
                        order.append(n.attr)
                        split = i + 1
            types.learn(stmt)
        fields: list[ast.AnnAssign] = []
        for name in order:
            ann = types.known.get(name) or self._type_from_use(name, members, types)
            if ann is None:
                raise self.fail(
                    init,
                    f"Cannot tell the type of field '{cls.name}.{name}'",
                    f"Annotate it in __init__: self.{name}: list[int] = []",
                )
            target = _name(name, store=True)
            fields.append(
                ast.AnnAssign(target=target, annotation=copy.deepcopy(ann), value=None, simple=1)
            )
        for name in members.fields.keys() - set(order):
            raise self.fail(init, f"Field '{cls.name}.{name}' is never set in __init__", None)

        body = copy.deepcopy(init.body)
        build = _FieldsToLocals(self.fail, set(order))
        body = [*(build.visit(s) for s in body[:split]), *body[split:]]
        raw = ast.Call(func=_name(cls.name), args=[_name(f"self__{n}") for n in order], keywords=[])
        raw.pyrs_raw = True  # type: ignore[attr-defined]
        if len(body) > split:
            body.insert(split, ast.Assign(targets=[_name("self", store=True)], value=raw))
            body.append(ast.Return(_name("self")))
        else:
            body.append(ast.Return(raw))
        body = [_ConstructorReturns().visit(s) for s in body]
        _rename_self(body)
        args = copy.deepcopy(init.args)
        args.args = args.args[1:]
        func = ast.FunctionDef(
            name=constructor_name(cls.name),
            args=args,
            body=body,
            decorator_list=[],
            returns=_name(cls.name),
            type_params=[],
        )
        return fields, func

    def _type_from_use(self, name: str, members: _Members, init: _FieldTypes) -> ast.expr | None:
        """Type of a field that starts as `[]`, `{}` or `set()`, from what methods put in it."""

        def is_field(node: ast.expr) -> bool:
            return isinstance(node, ast.Attribute) and _is_self(node.value) and node.attr == name

        for method in [*members.methods.values(), members.init]:
            assert method is not None
            types = _FieldTypes(method, self.nodes, self.returns)
            types.known = init.known
            for stmt in method.body:
                types.learn(stmt)
            for n in ast.walk(method):
                if (
                    isinstance(n, ast.Call)
                    and isinstance(n.func, ast.Attribute)
                    and is_field(n.func.value)
                    and n.func.attr in ("append", "add")
                    and len(n.args) == 1
                ):
                    elem = types.guess(n.args[0])
                    if elem is not None:
                        base = "list" if n.func.attr == "append" else "set"
                        return ast.Subscript(_name(base), elem, ast.Load())
                if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Subscript):
                    target = n.targets[0]
                    if is_field(target.value) and name in init.empty_dicts:
                        key, value = types.guess(target.slice), types.guess(n.value)
                        if key is not None and value is not None:
                            pair = ast.Tuple([key, value], ast.Load())
                            return ast.Subscript(_name("dict"), pair, ast.Load())
        return None

    def _post_init_constructor(
        self, cls: ast.ClassDef, fields: list[ast.AnnAssign]
    ) -> ast.FunctionDef:
        params: list[ast.arg] = []
        defaults: list[ast.expr] = []
        values: list[ast.expr] = []
        for f in fields:
            assert isinstance(f.target, ast.Name)
            name = f.target.id
            ann, default = copy.deepcopy(f.annotation), copy.deepcopy(f.value)
            value: ast.expr = _name(name)
            if isinstance(default, ast.Call):
                factory = next(
                    (k.value for k in default.keywords if k.arg == "default_factory"), None
                )
                if not isinstance(factory, ast.Name):
                    raise self.fail(f, "field() only supports default_factory here", None)
                missing = ast.Compare(_name(name), [ast.Is()], [ast.Constant(None)])
                empty = ast.Call(func=_name(factory.id), args=[], keywords=[])
                value = ast.IfExp(test=missing, body=empty, orelse=_name(name))
                ann = ast.BinOp(ann, ast.BitOr(), ast.Constant(None))
                default = ast.Constant(None)
            params.append(ast.arg(arg=name, annotation=ann))
            if default is not None:
                defaults.append(default)
            values.append(value)
        raw = ast.Call(func=_name(cls.name), args=values, keywords=[])
        raw.pyrs_raw = True  # type: ignore[attr-defined]
        call = ast.Call(
            func=ast.Attribute(value=_name("self"), attr="__post_init__", ctx=ast.Load()),
            args=[],
            keywords=[],
        )
        body: list[ast.stmt] = [
            ast.Assign(targets=[_name("self", store=True)], value=raw),
            ast.Expr(call),
            ast.Return(_name("self")),
        ]
        _rename_self(body)
        return ast.FunctionDef(
            name=constructor_name(cls.name),
            args=ast.arguments(
                posonlyargs=[], args=params, kwonlyargs=[], kw_defaults=[], defaults=defaults
            ),
            body=body,
            decorator_list=[],
            returns=_name(cls.name),
            type_params=[],
        )

    # --- methods ---

    def _constants(self, cls: ast.ClassDef, members: _Members) -> _ClassConstants:
        for name, value in members.constants.items():
            self.constants[cls.name, name] = value
        return _ClassConstants(self.constants, cls.name, self.enums)

    def _method(
        self, cls: ast.ClassDef, func: ast.FunctionDef, members: _Members
    ) -> ast.FunctionDef:
        func = copy.deepcopy(func)
        marks = _decorators(func)
        if "classmethod" in marks:
            first = func.args.args.pop(0).arg
            for n in ast.walk(func):
                if isinstance(n, ast.Name) and n.id == first:
                    n.id = cls.name
            func.decorator_list = [_name("staticmethod")]
            # An inherited `cls(...)` builds the subclass, whatever the annotation says.
            func.returns = _unquote(func.returns)
            if isinstance(func.returns, ast.Name) and func.returns.id == func.pyrs_owner:  # type: ignore[attr-defined]
                func.returns.id = cls.name
        elif not func.args.args or func.args.args[0].arg != "self":
            if "staticmethod" not in marks and func.args.args:
                raise self.fail(func, f"Method '{func.name}' must take 'self' first", None)
        func = _OwnClass(cls.name, getattr(cls, "pyrs_shown", cls.name)).visit(func)
        for n in ast.walk(func):
            if (isinstance(n, ast.Name) and n.id == "Self") or (
                isinstance(n, ast.Constant) and n.value in ("Self", cls.name)
            ):
                if isinstance(n, ast.Name):
                    n.id = cls.name
        for a in [*func.args.args, *func.args.kwonlyargs]:
            a.annotation = _unquote(a.annotation)
        func.returns = _unquote(func.returns)
        if func.returns is None and func.name in ("__post_init__", "__setitem__"):
            func.returns = ast.Constant(None)
        out = self._constants(cls, members).visit(func)
        assert isinstance(out, ast.FunctionDef)
        return out


def _rename_self(body: list[ast.stmt]) -> None:
    """In a constructor function the new object is an ordinary local variable."""
    for stmt in body:
        for n in ast.walk(stmt):
            if isinstance(n, ast.Name) and n.id == "self":
                n.id = "self_"


def _unquote(node: ast.expr | None) -> ast.expr | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        try:
            return ast.copy_location(ast.parse(node.value, mode="eval").body, node)
        except SyntaxError:
            return node
    return node


def _is_class_var(node: ast.expr) -> bool:
    text = ast.unparse(node)
    return text.split("[")[0].split(".")[-1] == "ClassVar"


def _is_super_call(node: ast.AST) -> bool:
    return (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and isinstance(node.func.value, ast.Call)
        and isinstance(node.func.value.func, ast.Name)
        and node.func.value.func.id == "super"
    )


def _empty_init(node: ast.ClassDef) -> ast.FunctionDef:
    args = ast.arguments(
        posonlyargs=[], args=[ast.arg("self")], kwonlyargs=[], kw_defaults=[], defaults=[]
    )
    func = ast.FunctionDef(
        name="__init__", args=args, body=[], decorator_list=[], returns=None, type_params=[]
    )
    return ast.copy_location(func, node)


class _ConstructorReturns(ast.NodeTransformer):
    """A bare `return` in `__init__` still has to hand over the finished object."""

    def visit_Return(self, node: ast.Return) -> ast.Return:
        if node.value is None or isinstance(node.value, ast.Constant) and node.value.value is None:
            node.value = ast.copy_location(_name("self"), node)
        return node

    def visit_FunctionDef(self, node: ast.FunctionDef) -> ast.FunctionDef:
        return node


class _FieldsToLocals(ast.NodeTransformer):
    """`self.x` as the local variable `self__x`, while the object does not exist yet."""

    def __init__(self, fail: Fail, fields: set[str]) -> None:
        self.fail = fail
        self.fields = fields

    def visit_Attribute(self, node: ast.Attribute) -> ast.expr:
        if _is_self(node.value) and node.attr in self.fields:
            return ast.copy_location(ast.Name(f"self__{node.attr}", node.ctx), node)
        self.generic_visit(node)
        return node

    def visit_AnnAssign(self, node: ast.AnnAssign) -> ast.AnnAssign:
        self.generic_visit(node)
        node.simple = 1
        return node

    def visit_Name(self, node: ast.Name) -> ast.expr:
        if node.id == "self":
            raise self.fail(
                node,
                "'self' is used in __init__ before all fields have a value",
                "Assign every field first, then call methods",
            )
        return node

    def visit_Return(self, node: ast.Return) -> ast.Return:
        raise self.fail(node, "'return' in __init__ before all fields have a value", None)


def is_type_of(node: ast.AST, name: str) -> bool:
    """`type(self)` or `self.__class__`."""
    return ast.unparse(node) in (f"type({name})", f"{name}.__class__")


class _OwnClass(ast.NodeTransformer):
    """The class of `self` is known when a method is compiled, as each class has its own copy."""

    def __init__(self, cls: str, shown: str) -> None:
        self.cls = cls
        self.shown = shown

    def visit_Call(self, node: ast.Call) -> ast.expr:
        if is_type_of(node, "self"):
            return ast.copy_location(_name(self.cls), node)
        self.generic_visit(node)
        return node

    def visit_Attribute(self, node: ast.Attribute) -> ast.expr:
        if is_type_of(node, "self"):
            return ast.copy_location(_name(self.cls), node)
        self.generic_visit(node)
        if (
            node.attr in ("__name__", "__qualname__")
            and isinstance(node.value, ast.Name)
            and node.value.id == self.cls
        ):
            return ast.copy_location(ast.Constant(self.shown), node)
        return node


class _ClassConstants(ast.NodeTransformer):
    """Replace reads of class-level constants by their values."""

    def __init__(
        self,
        table: dict[tuple[str, str], ast.expr],
        cls: str | None,
        enums: dict[str, list[ast.expr]],
    ) -> None:
        self.table = table
        self.cls = cls
        self.enums = enums

    def _is_member(self, node: ast.expr) -> bool:
        return (
            isinstance(node, ast.Attribute)
            and isinstance(node.value, ast.Name)
            and node.value.id in self.enums
            and (node.value.id, node.attr) in self.table
        )

    def visit_Compare(self, node: ast.Compare) -> ast.expr:
        # There is one object per enum member, so identity is the same as equality.
        operands = [node.left, *node.comparators]
        for i, op in enumerate(node.ops):
            if isinstance(op, (ast.Is, ast.IsNot)) and any(
                map(self._is_member, operands[i : i + 2])
            ):
                node.ops[i] = ast.Eq() if isinstance(op, ast.Is) else ast.NotEq()
        self.generic_visit(node)
        return node

    def _members_of(self, node: ast.expr) -> ast.expr:
        if isinstance(node, ast.Name) and node.id in self.enums:
            made = ast.List([copy.deepcopy(m) for m in self.enums[node.id]], ast.Load())
            return _at(made, node)  # type: ignore[return-value]
        return node

    def visit_For(self, node: ast.For) -> ast.stmt:
        node.iter = self._members_of(node.iter)
        self.generic_visit(node)
        return node

    def visit_comprehension(self, node: ast.comprehension) -> ast.comprehension:
        node.iter = self._members_of(node.iter)
        self.generic_visit(node)
        return node

    def visit_Call(self, node: ast.Call) -> ast.expr:
        func = node.func
        if isinstance(func, ast.Name) and func.id in ("list", "len", "enumerate"):
            node.args = [self._members_of(a) for a in node.args]
        self.generic_visit(node)
        if isinstance(func, ast.Name) and func.id in self.enums and len(node.args) == 1:
            if not node.keywords and not isinstance(node.args[0], ast.Starred):
                node.func = ast.copy_location(ast.Attribute(func, "_of_value", ast.Load()), node)
        return node

    def visit_Attribute(self, node: ast.Attribute) -> ast.expr:
        self.generic_visit(node)
        if isinstance(node.value, ast.Name) and isinstance(node.ctx, ast.Load):
            owner = self.cls if node.value.id == "self" else node.value.id
            found = self.table.get((owner or "", node.attr))
            if found is not None:
                made = copy.deepcopy(found)
                for n in ast.walk(made):
                    if isinstance(n, ast.expr):
                        ast.copy_location(n, node)
                return made
        return node


class _FieldTypes:
    """Field types that follow from the shape of the values assigned in `__init__`."""

    def __init__(
        self,
        init: ast.FunctionDef,
        classes: Mapping[str, ast.ClassDef],
        returns: dict[str, ast.expr | None],
    ) -> None:
        self.known: dict[str, ast.expr] = {}
        self.classes = classes
        self.returns = returns
        self.empty_dicts: set[str] = set()
        self.names = {
            a.arg: a.annotation
            for a in [*init.args.args, *init.args.kwonlyargs]
            if a.annotation is not None
        }

    def learn(self, stmt: ast.stmt) -> None:
        for n in ast.walk(stmt):
            if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Tuple):
                if isinstance(n.value, ast.Tuple):
                    for t, v in zip(n.targets[0].elts, n.value.elts, strict=False):
                        self.learn(ast.Assign(targets=[t], value=v))
            elif isinstance(n, ast.AnnAssign):
                if isinstance(n.target, ast.Attribute) and _is_self(n.target.value):
                    self.known[n.target.attr] = n.annotation
                elif isinstance(n.target, ast.Name):
                    self.names[n.target.id] = n.annotation
            elif isinstance(n, ast.Assign):
                ann = self.guess(n.value)
                for t in n.targets:
                    if isinstance(t, ast.Attribute) and ast.unparse(n.value) in ("{}", "dict()"):
                        self.empty_dicts.add(t.attr)
                    if ann is None:
                        continue
                    if isinstance(t, ast.Attribute) and _is_self(t.value):
                        self.known.setdefault(t.attr, ann)
                    elif isinstance(t, ast.Name):
                        self.names.setdefault(t.id, ann)

    def _method_result(self, owner: ast.expr | None, method: str) -> ast.expr | None:
        """The annotated result of a method of a class in this module."""
        cls = self.classes.get(_base_name(owner) or "")
        for m in cls.body if cls is not None else ():
            if isinstance(m, ast.FunctionDef) and m.name == method:
                return _unquote(m.returns)
        return None

    def _elements(self, node: ast.expr) -> ast.expr | None:
        """The type of the values that iterating over `node` gives."""
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.args:
            name = node.func.id
            if name == "range":
                return _name("int")
            if name == "enumerate":
                parts = [_name("int"), self._elements(node.args[0])]
            elif name == "zip":
                parts = [self._elements(a) for a in node.args]
            elif name in ("reversed", "sorted", "list", "set", "tuple"):
                return self._elements(node.args[0])
            else:
                return _iterated(self.guess(node))
            return (
                None
                if None in parts
                else ast.Subscript(
                    _name("tuple"),
                    ast.Tuple([p for p in parts if p is not None], ast.Load()),
                    ast.Load(),
                )
            )
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            owner, attr = self.guess(node.func.value), node.func.attr
            if attr in ("keys", "values", "items") and _base_name(owner) == "dict":
                assert isinstance(owner, ast.Subscript) and isinstance(owner.slice, ast.Tuple)
                key, value = owner.slice.elts
                pair = ast.Subscript(_name("tuple"), owner.slice, ast.Load())
                return {"keys": key, "values": value, "items": pair}[attr]
            found = _iterated(self._method_result(owner, attr))
            if found is not None:
                return found
        ty = self.guess(node)
        if _base_name(ty) == "str":
            return _name("str")
        if isinstance(ty, ast.Subscript):
            if _base_name(ty) in ("list", "set", "deque", "frozenset"):
                return ty.slice
            if _base_name(ty) == "dict" and isinstance(ty.slice, ast.Tuple):
                return ty.slice.elts[0]
            if _base_name(ty) == "tuple" and isinstance(ty.slice, ast.Tuple):
                kinds = {ast.dump(e) for e in ty.slice.elts}
                return ty.slice.elts[0] if len(kinds) == 1 else None
        return _iterated(self._method_result(ty, "__iter__"))

    def _guess_comprehension(
        self, node: ast.ListComp | ast.SetComp | ast.DictComp
    ) -> ast.expr | None:
        saved = dict(self.names)
        try:
            for g in node.generators:
                self._bind_target(g.target, self._elements(g.iter))
            if isinstance(node, ast.DictComp):
                key, value = self.guess(node.key), self.guess(node.value)
                if key is None or value is None:
                    return None
                return ast.Subscript(_name("dict"), ast.Tuple([key, value], ast.Load()), ast.Load())
            elem = self.guess(node.elt)
        finally:
            self.names = saved
        base = "list" if isinstance(node, ast.ListComp) else "set"
        return None if elem is None else ast.Subscript(_name(base), elem, ast.Load())

    def _bind_target(self, target: ast.expr, ty: ast.expr | None) -> None:
        if isinstance(target, ast.Name):
            self.names.pop(target.id, None)
            if ty is not None:
                self.names[target.id] = ty
        elif isinstance(target, ast.Tuple):
            same = ty.slice if isinstance(ty, ast.Subscript) else None
            for i, t in enumerate(target.elts):
                part = None
                if _base_name(ty) == "tuple" and isinstance(same, ast.Tuple):
                    part = same.elts[i] if i < len(same.elts) else None
                elif _base_name(ty) == "list":
                    part = same
                self._bind_target(t, part)

    def guess(self, node: ast.expr) -> ast.expr | None:
        if isinstance(node, ast.Constant) and node.value is not None:
            return _name(type(node.value).__name__)
        if isinstance(node, ast.Name):
            return self.names.get(node.id)
        if isinstance(node, ast.Attribute) and _is_self(node.value):
            return self.known.get(node.attr)
        if isinstance(node, ast.UnaryOp):
            return _name("bool") if isinstance(node.op, ast.Not) else self.guess(node.operand)
        if isinstance(node, (ast.Compare, ast.BoolOp)):
            return _name("bool") if isinstance(node, ast.Compare) else self.guess(node.values[0])
        if isinstance(node, ast.JoinedStr):
            return _name("str")
        if isinstance(node, ast.IfExp):
            return self.guess(node.body) or self.guess(node.orelse)
        if isinstance(node, ast.BinOp):
            left, right = self.guess(node.left), self.guess(node.right)
            for side in (left, right):
                if isinstance(side, ast.Subscript) or (
                    isinstance(side, ast.Name) and side.id == "str"
                ):
                    return side
            if isinstance(left, ast.Name) and isinstance(right, ast.Name):
                if isinstance(node.op, ast.Div) or "float" in (left.id, right.id):
                    return _name("float")
                return left if left.id == right.id else None
            return None
        if isinstance(node, (ast.List, ast.Set)) and node.elts:
            elem = self.guess(node.elts[0])
            base = "list" if isinstance(node, ast.List) else "set"
            return None if elem is None else ast.Subscript(_name(base), elem, ast.Load())
        if isinstance(node, (ast.ListComp, ast.SetComp, ast.DictComp)):
            return self._guess_comprehension(node)
        if isinstance(node, ast.Tuple) and node.elts:
            elems = [self.guess(e) for e in node.elts]
            if None in elems:
                return None
            inner = ast.Tuple([e for e in elems if e is not None], ast.Load())
            return ast.Subscript(_name("tuple"), inner, ast.Load())
        if isinstance(node, ast.Dict) and node.keys and node.keys[0] is not None:
            key, value = self.guess(node.keys[0]), self.guess(node.values[0])
            if key is None or value is None:
                return None
            return ast.Subscript(_name("dict"), ast.Tuple([key, value], ast.Load()), ast.Load())
        if isinstance(node, ast.Subscript):
            source = self.guess(node.value)
            if isinstance(node.slice, ast.Slice):
                return source if _base_name(source) in ("list", "str") else None
            if isinstance(source, ast.Subscript) and _base_name(source) == "list":
                return source.slice
            return _name("str") if _base_name(source) == "str" else None
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            source = self.guess(node.func.value)
            if node.func.attr == "copy" and _base_name(source) in ("list", "dict", "set"):
                return source
            if _base_name(source) == "str" and node.func.attr in _STR_TO_STR:
                return _name("str")
            if _base_name(source) == "str" and node.func.attr in ("split", "splitlines"):
                return ast.Subscript(_name("list"), _name("str"), ast.Load())
            if node.func.attr in ("keys", "values", "items"):
                return self._elements(node)
            returned = self._method_result(source, node.func.attr)
            return None if returned is None or _iterated(returned) is not None else returned
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            name = node.func.id
            if name == "dict" and len(node.args) == 1 and not node.keywords:
                source = self.guess(node.args[0])
                return source if _base_name(source) == "dict" else None
            if name in ("int", "float", "str", "bool") or name in self.classes:
                return _name(name)
            if hasattr(node, "pyrs_own_copy"):
                return _name(node.pyrs_own_copy)
            if name in self.returns:
                return _unquote(self.returns[name])
            if name in ("min", "max", "abs", "sum") and node.args:
                first = self.guess(node.args[0])
                if name in ("abs",) or (len(node.args) > 1 and name != "sum"):
                    return first
                return first.slice if isinstance(first, ast.Subscript) else None
            if name == "round" and len(node.args) == 1:
                return _name("int")
            if name in ("len", "ord"):
                return _name("int")
            if name in ("list", "sorted", "set") and len(node.args) == 1:
                elem = self._elements(node.args[0])
                if elem is not None:
                    base = "set" if name == "set" else "list"
                    return ast.Subscript(_name(base), elem, ast.Load())
                source = self.guess(node.args[0])
                if isinstance(source, ast.Subscript) and isinstance(source.value, ast.Name):
                    base = "set" if name == "set" else "list"
                    if source.value.id in ("list", "set"):
                        return ast.Subscript(_name(base), source.slice, ast.Load())
                if isinstance(node.args[0], ast.Call) and name != "set":
                    if ast.unparse(node.args[0].func) == "range":
                        return ast.Subscript(_name("list"), _name("int"), ast.Load())
        return None


_STR_TO_STR = frozenset(
    "upper lower strip lstrip rstrip title capitalize replace join swapcase casefold".split()
)


def _base_name(ann: ast.expr | None) -> str | None:
    """`list` for the annotation `list[int]`, `str` for `str`."""
    base = ann.value if isinstance(ann, ast.Subscript) else ann
    return base.id if isinstance(base, ast.Name) else None


def _iterated(ann: ast.expr | None) -> ast.expr | None:
    """`T` for the annotation `Iterator[T]`."""
    if isinstance(ann, ast.Subscript):
        name = ann.value.attr if isinstance(ann.value, ast.Attribute) else _base_name(ann)
        if name in ("Iterator", "Iterable"):
            return ann.slice
        if name == "Generator" and isinstance(ann.slice, ast.Tuple):
            return ann.slice.elts[0]
    return None


def replace_class_constants(node: ast.stmt, classes: ClassRewriter) -> ast.stmt:
    out = _ClassConstants(classes.constants, None, classes.enums).visit(node)
    assert isinstance(out, ast.stmt)
    return out
