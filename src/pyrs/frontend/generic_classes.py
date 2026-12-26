"""Generic classes: `class Stack[T]` is compiled once for each of `Stack[int]`, `Stack[str]`, ...

Copies written out in the source are found while preparing it. The others, such as the one for
`Stack(5)`, are found by type inference; compilation then starts over with that copy.
"""

from __future__ import annotations

import ast
import copy
import re
from dataclasses import dataclass, field

from pyrs.ir import (
    ClassType,
    DictType,
    ListType,
    OptionalType,
    PyrsType,
    SetType,
    TupleType,
    UnionType,
)

Copy = tuple[str, tuple[str, ...]]  # name of the class, and its type arguments as source text
MAX_COPIES = 200
MAX_NESTING = 8  # of type arguments; a class that uses `Nest[list[T]]` itself has no end


class MissingCopies(Exception):
    """Compilation has to start over with these copies of generic classes."""

    def __init__(self, copies: list[Copy], node: ast.AST | None = None) -> None:
        self.copies = copies
        self.node = node

    @property
    def endless(self) -> str | None:
        """Name of a class whose type arguments keep growing."""
        deep = [n for n, args in self.copies if any(a.count("[") > MAX_NESTING for a in args)]
        return deep[0] if deep else None


@dataclass(frozen=True)
class TypeVarType:
    """Placeholder for a type parameter while a generic call is being matched."""

    name: str
    is_numeric: bool = False
    is_copy: bool = False
    is_hashable: bool = True
    is_move_type: bool = True

    def rust_type(self) -> str:
        raise AssertionError(f"Type parameter '{self.name}' was not replaced")

    def __str__(self) -> str:
        return self.name


@dataclass
class GenericClass:
    """A class with type parameters, and what its copies are called."""

    node: ast.ClassDef
    params: tuple[str, ...]
    copies: dict[tuple[str, ...], str] = field(default_factory=dict)
    types: dict[str, PyrsType] = field(default_factory=dict)  # copy -> its type
    args: dict[str, tuple[PyrsType, ...]] = field(default_factory=dict)  # copy -> type arguments
    bases: list[tuple[GenericClass, dict[str, ast.expr]]] = field(default_factory=list)

    def of(self, args: tuple[PyrsType, ...]) -> PyrsType:
        """The type `Stack[int]`, or a pattern if `args` still have type parameters."""
        if any(mentions_type_variable(a) for a in args):
            return GenericClassType(self.node.name, args, self)
        key = tuple(str(a) for a in args)
        found = self.types.get(self.copies.get(key, ""))
        if found is None:
            raise MissingCopies([(self.node.name, key)])
        return found

    def signature(self, method: str | None = None) -> list[tuple[str, ast.expr | None]]:
        """Parameters of the constructor, or of another method."""
        wanted = method or "__init__"
        for item in self.node.body:
            if isinstance(item, ast.FunctionDef) and item.name == wanted:
                marks = {ast.unparse(d) for d in item.decorator_list}
                args = [*item.args.posonlyargs, *item.args.args]
                own = args if "staticmethod" in marks else args[1:]
                return [(a.arg, a.annotation) for a in (*own, *item.args.kwonlyargs)]
        fields = [s for s in self.node.body if method is None and isinstance(s, ast.AnnAssign)]
        own = [(s.target.id, s.annotation) for s in fields if isinstance(s.target, ast.Name)]
        for base, meaning in self.bases:
            filled = _TypeArguments("", "", meaning)
            above = [(n, filled.type(copy.deepcopy(a))) for n, a in base.signature(method)]
            own = [p for p in above if p[0] not in dict(own)] + own
        return own


@dataclass(frozen=True)
class GenericClassType:
    """`Stack[T]` while T is being inferred."""

    name: str
    args: tuple[PyrsType, ...]
    generic: GenericClass = field(compare=False, repr=False)
    is_numeric: bool = False
    is_copy: bool = False
    is_hashable: bool = True
    is_move_type: bool = True

    def rust_type(self) -> str:
        raise AssertionError(f"Type parameters of '{self}' were not replaced")

    def __str__(self) -> str:
        return f"{self.name}[{', '.join(map(str, self.args))}]"

    def matched(self, actual: PyrsType) -> tuple[PyrsType, ...] | None:
        """Type arguments of `actual`, if it is a copy of the same class."""
        kinds = actual.variants if isinstance(actual, UnionType) else (actual,)
        found = [
            self.generic.args[k.name]
            for k in kinds
            if isinstance(k, ClassType) and k.name in self.generic.args
        ]
        return found[0] if len(found) == 1 else None


def mentions_type_variable(ty: PyrsType) -> bool:
    if isinstance(ty, (TypeVarType, GenericClassType)):
        return True
    inner: tuple[PyrsType, ...] = ()
    if isinstance(ty, (ListType, SetType)):
        inner = (ty.elem,)
    elif isinstance(ty, OptionalType):
        inner = (ty.inner,)
    elif isinstance(ty, DictType):
        inner = (ty.key, ty.value)
    elif isinstance(ty, TupleType):
        inner = ty.elems
    elif isinstance(ty, UnionType):
        inner = ty.variants
    return any(mentions_type_variable(t) for t in inner)


def _base_name(node: ast.expr) -> str:
    node = node.value if isinstance(node, ast.Subscript) else node
    return node.attr if isinstance(node, ast.Attribute) else getattr(node, "id", "")


def _arguments(node: ast.Subscript) -> list[ast.expr]:
    return list(node.slice.elts) if isinstance(node.slice, ast.Tuple) else [node.slice]


class _Normal(ast.NodeTransformer):
    """Writes types the way `str()` of a PyrsType does."""

    def visit_Attribute(self, node: ast.Attribute) -> ast.expr:
        return ast.Name(node.attr, ast.Load())

    def visit_Name(self, node: ast.Name) -> ast.expr:
        lower = node.id.lower()
        known = node.id in ("List", "Dict", "Set", "Tuple", "Deque")
        return ast.Name(lower, ast.Load()) if known else node

    def visit_Constant(self, node: ast.Constant) -> ast.expr:
        if isinstance(node.value, str):
            return self.visit(ast.parse(node.value, mode="eval").body)  # type: ignore[no-any-return]
        return node

    def visit_Subscript(self, node: ast.Subscript) -> ast.expr:
        name = _base_name(node)
        self.generic_visit(node)
        if name not in ("Optional", "Union"):
            return node
        out, *rest = _arguments(node)
        for part in rest:
            out = ast.BinOp(out, ast.BitOr(), part)
        return ast.BinOp(out, ast.BitOr(), ast.Constant(None)) if name == "Optional" else out


def type_text(node: ast.expr) -> str:
    """Equal for two annotations that are the same type written differently."""
    return ast.unparse(_Normal().visit(copy.deepcopy(node)))


def generic_classes(body: list[ast.stmt], variables: set[str]) -> dict[str, GenericClass]:
    """The classes with type parameters; `variables` are the names of `TypeVar`s."""
    found: dict[str, GenericClass] = {}
    for node in body:
        if not isinstance(node, ast.ClassDef):
            continue
        params = [p.name for p in node.type_params if isinstance(p, ast.TypeVar)]
        declared = [b for b in node.bases if _base_name(b) in ("Generic", "Protocol")]
        for base in [*declared, *node.bases]:
            if isinstance(base, ast.Subscript):
                names = [n.id for n in ast.walk(base.slice) if isinstance(n, ast.Name)]
                params += [n for n in names if n in variables and n not in params]
        if params:
            found[node.name] = GenericClass(node, tuple(params))
    classes = {n.name: n for n in body if isinstance(n, ast.ClassDef)}
    for generic in list(found.values()):
        for b in generic.node.bases:
            above = _base_name(b)
            if above in found and isinstance(b, ast.Subscript):
                meaning = dict(zip(found[above].params, _arguments(b), strict=False))
                generic.bases.append((found[above], meaning))
            elif above in classes and above not in found:
                generic.bases.append((GenericClass(classes[above], ()), {}))
    return found


def add_copies(
    body: list[ast.stmt], generics: dict[str, GenericClass], copies: tuple[Copy, ...]
) -> list[ast.stmt]:
    """Put the copies where the generic classes are."""
    taken = {n.name for n in body if isinstance(n, (ast.ClassDef, ast.FunctionDef))}
    for name, args in copies:
        label = re.sub(r"\W+", "_", "_".join((name, *args))).strip("_")
        while label in taken:
            label += "_"
        taken.add(label)
        generics[name].copies[args] = label
    out: list[ast.stmt] = []
    for node in body:
        generic = generics.get(node.name) if isinstance(node, ast.ClassDef) else None
        if generic is None:
            out.append(node)
            continue
        out += [_copied(generic, args, label) for args, label in generic.copies.items()]
    return out


def _copied(generic: GenericClass, args: tuple[str, ...], label: str) -> ast.ClassDef:
    cls = copy.deepcopy(generic.node)
    own = cls.name
    cls.name = label
    cls.type_params = []
    bases = []
    for b in cls.bases:
        if _base_name(b) == "Protocol" and isinstance(b, ast.Subscript):
            b = b.value
        if _base_name(b) != "Generic":
            bases.append(b)
    cls.bases = bases
    meaning = {
        p: ast.parse(a, mode="eval").body for p, a in zip(generic.params, args, strict=False)
    }
    cls = _TypeArguments(own, label, meaning).visit(cls)
    cls.pyrs_shown = own  # type: ignore[attr-defined]
    return cls


class _TypeArguments(ast.NodeTransformer):
    """Fills in the type parameters inside a class."""

    def __init__(self, own: str, label: str, meaning: dict[str, ast.expr]) -> None:
        self.own = own
        self.label = label
        self.meaning = meaning

    def type(self, node: ast.expr | None) -> ast.expr | None:
        if node is None:
            return None
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            try:
                node = ast.copy_location(ast.parse(node.value, mode="eval").body, node)
            except SyntaxError:
                return node
        return self._filled(node)

    def _filled(self, node: ast.expr) -> ast.expr:
        if isinstance(node, ast.Name):
            found = self.meaning.get(node.id)
            if found is None and node.id == self.own:
                found = ast.Name(self.label, ast.Load())
            return node if found is None else _placed(found, node)
        if isinstance(node, ast.Subscript) and _base_name(node) == self.own:
            node.slice = self._filled(node.slice)
            return node
        for name, value in ast.iter_fields(node):
            if isinstance(value, ast.expr):
                setattr(node, name, self.type(value))
            elif isinstance(value, list):
                value[:] = [self.type(v) if isinstance(v, ast.expr) else v for v in value]
        return node

    def visit_ClassDef(self, node: ast.ClassDef) -> ast.ClassDef:
        node.bases = [self._filled(b) for b in node.bases]
        node.body = [self.visit(s) for s in node.body]
        return node

    def visit_arg(self, node: ast.arg) -> ast.arg:
        node.annotation = self.type(node.annotation)
        return node

    def visit_AnnAssign(self, node: ast.AnnAssign) -> ast.AnnAssign:
        self.generic_visit(node)
        node.annotation = self.type(node.annotation) or node.annotation
        return node

    def visit_FunctionDef(self, node: ast.FunctionDef) -> ast.FunctionDef:
        self.generic_visit(node)
        node.returns = self.type(node.returns)
        return node

    def visit_Call(self, node: ast.Call) -> ast.Call:
        self.generic_visit(node)
        if isinstance(node.func, ast.Subscript) and isinstance(node.func.value, ast.Name):
            node.func.slice = self._filled(node.func.slice)
        elif isinstance(node.func, ast.Name) and node.func.id == self.own:
            node.pyrs_own_copy = self.label  # type: ignore[attr-defined]
        elif isinstance(node.func, ast.Attribute) and _base_name(node.func.value) == self.own:
            if isinstance(node.func.value, ast.Name):
                node.func.value = _placed(ast.Name(self.label, ast.Load()), node.func.value)
        return node


def _placed(new: ast.expr, at: ast.expr) -> ast.expr:
    out = copy.deepcopy(new)
    for n in ast.walk(out):
        if isinstance(n, ast.expr):
            ast.copy_location(n, at)
    return out


def named_copy(
    node: ast.Subscript,
    generics: dict[str, GenericClass],
    variables: set[str],
    missing: list[Copy],
) -> ast.expr:
    """`Stack[int]` as the name of that copy, noting in `missing` if there is none yet."""
    generic = generics.get(node.value.id) if isinstance(node.value, ast.Name) else None
    if generic is None:
        return node
    args = _arguments(node)
    if len(args) != len(generic.params):
        return node
    names = {n.id for a in args for n in ast.walk(a) if isinstance(n, ast.Name)}
    if names & variables:
        return node
    key = tuple(type_text(a) for a in args)
    label = generic.copies.get(key)
    if label is None:
        missing.append((generic.node.name, key))
        return node
    return ast.copy_location(ast.Name(label, ast.Load()), node)
