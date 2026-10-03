"""The failure taxonomy: every `violation.rule` a pool row can emit, mapped to a class (spec D5).

The transform suite's rows (spec D9) are scanned too (`transform_rules`, ruling R71): the rules
only they emit form the class `transcription`; a rule a pool row emits as well keeps its
constraints class.
The lipogram suite's row (spec D10) is scanned in its own right too (`lipogram_rules`), so its
rules stay mapped even if the row ever leaves the constraints pool; so are the chronogram
suite's (spec D11 §2, `chronogram_rules`), the vigilance suite's (§3, `vigilance_rules`), the
turns suite's (§5, `turns_rules`) and the positions suite's (§6, `positions_rules`).

`violation.rule` strings are not a published upstream API: they are whatever each checker
passes as `rule=` to `Violation`. The mapping from rule to class is the bench's own, kept in
`data/failure_classes.toml` with a one-line definition per class, and it has to be re-checked
against every `denckring` release (CLAUDE.md).

The guard that keeps the mapping honest reads the installed checkers' source rather than
trusting a list: `emittable_rules` parses each pool row's procedure module, and every
`denckring` module it imports, for calls of `Violation` (or a name it is imported as) and
reduces each call's `rule` argument (keyword, or first positional) to the strings it can take.
Exactly these constructions are resolved:

- a string literal;
- an f-string whose parts resolve (the cartesian product), and `a if c else b`;
- a name bound in its own function by plain assignment or by `for` over a literal tuple or list
  (tuple targets included), else a module-level assignment;
- a parameter of the enclosing function, at every reachable call site (keyword, position, or
  the parameter's default).

These are refused with `UnresolvedRule`: any other expression; a name also bound another way
(tuple unpacking, `+=`, walrus, `with`); a loop over a non-literal; `*args` or `**kwargs` at a
call site; a helper reached only by reference; a `Violation` call without a rule;
`Violation.model_validate` / `model_construct` / `model_validate_json`; a `model_copy` whose
`update` literal names `rule`; a relative import; a row module with no readable source.

Any other way of building a rule is NOT seen: a `Violation` subclass with a default `rule`,
`functools.partial(Violation, ...)`, `Violation.parse_obj`, `model_copy(update=<variable>)`, a
`.rule` assigned after construction, or a closure reading an enclosing function's local (the
scan resolves the name at module level instead). No pool module does any of these today. Such
a rule is caught only by the cross-checks: the stale-entry guard when an existing rule moves to
one of them, and the golden cases' reports when a golden case emits it.

The static set over-approximates (a procedure module's every rule counts, and shared code is
reached by bare name); the golden cases' reports are the cross-check that it does not
under-approximate.

`failure_class` never raises: a rule the mapping lacks (a result from another `denckring`
release) is counted under `UNMAPPED`, visibly, rather than dropped.
"""

import ast
import hashlib
import tomllib
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass
from functools import cache
from importlib.util import find_spec
from pathlib import Path
from typing import Any

from denckring import Lang, get
from pydantic import BaseModel, ConfigDict

from denckring_bench.chronograms import chronogram_rows
from denckring_bench.levels import ABOVE_WORD_CEILING, BELOW_WORD_FLOOR
from denckring_bench.lipograms import lipogram_rows
from denckring_bench.mint import mintable_pool
from denckring_bench.positions import positions_rows
from denckring_bench.templates import MalformedTemplateFile, data_dir
from denckring_bench.transforms import transform_rows
from denckring_bench.turns import turns_rows
from denckring_bench.vigilance import vigilance_rows

#: The class a rule absent from the mapping is counted under.
UNMAPPED = "unmapped"

#: Checker modules; each one a row's closure reaches is scanned whole.
PROCEDURES = "denckring.procedures"

#: The class a failed scored report with no violations at all is counted under.
UNCLASSIFIED = "unclassified"

#: Rules the bench itself emits, not any checker: the word floor (plan Task C, ruling R46; not
#: `too_short`, which eodermdrome already emits for a text under two letters) and the lipogram
#: length ladder's ceiling (spec D11 §1).
BENCH_RULES: frozenset[str] = frozenset({BELOW_WORD_FLOOR, ABOVE_WORD_CEILING})


class FailureClass(BaseModel):
    model_config = ConfigDict(frozen=True)

    name: str
    #: One line.
    definition: str
    rules: tuple[str, ...]


def parse_classes(text: str, where: str) -> tuple[FailureClass, ...]:
    """The classes in a `failure_classes.toml`, each rule in exactly one class."""
    try:
        table = tomllib.loads(text)
    except tomllib.TOMLDecodeError as error:
        raise MalformedTemplateFile(f"{where}: {error}") from error
    classes = table.get("class")
    if not isinstance(classes, dict) or not classes:
        raise MalformedTemplateFile(f"{where}: expected a non-empty [class.<name>] table")
    out: list[FailureClass] = []
    owner: dict[str, str] = {}
    for name, body in classes.items():
        if not isinstance(body, dict) or set(body) != {"definition", "rules"}:
            raise MalformedTemplateFile(f"{where}: [class.{name}] needs definition and rules")
        definition, rules = body["definition"], body["rules"]
        if not isinstance(definition, str) or not definition.strip() or "\n" in definition:
            raise MalformedTemplateFile(f"{where}: [class.{name}] definition must be one line")
        if not isinstance(rules, list) or not all(isinstance(r, str) and r for r in rules):
            raise MalformedTemplateFile(f"{where}: [class.{name}] rules must be strings")
        if name in (UNMAPPED, UNCLASSIFIED):
            raise MalformedTemplateFile(f"{where}: {name!r} is reserved")
        for rule in rules:
            if rule in owner:
                raise MalformedTemplateFile(
                    f"{where}: {rule!r} is in both {owner[rule]!r} and {name!r}"
                )
            owner[rule] = name
        out.append(FailureClass(name=name, definition=definition, rules=tuple(rules)))
    return tuple(out)


def _classes_file() -> str:
    return data_dir().joinpath("failure_classes.toml").read_text(encoding="utf-8")


@cache
def failure_classes() -> tuple[FailureClass, ...]:
    """The packaged failure classes, in file order."""
    return parse_classes(_classes_file(), "failure_classes.toml")


def version_of(text: str) -> str:
    """A mapping file's version: the first 16 hex digits of its UTF-8 SHA-256."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


@cache
def taxonomy_version() -> str:
    """The packaged mapping's version. Class counts compare only across equal versions."""
    return version_of(_classes_file())


@cache
def _class_of() -> dict[str, str]:
    return {rule: c.name for c in failure_classes() for rule in c.rules}


def failure_class(rule: str) -> str:
    """The class of `rule`; `UNMAPPED` for a rule the mapping lacks."""
    return _class_of().get(rule, UNMAPPED)


def mapped_rules() -> frozenset[str]:
    """Every rule the mapping names."""
    return frozenset(_class_of())


# --- the static scan ------------------------------------------------------------------------


class UnresolvedRule(Exception):
    """A `Violation`'s `rule` argument the scan cannot reduce to string literals."""


_Function = ast.FunctionDef | ast.AsyncFunctionDef


@dataclass(frozen=True)
class _Module:
    name: str
    where: str
    tree: ast.Module
    #: Each node's enclosing function (innermost), for every node inside one.
    scope: dict[ast.AST, _Function]
    #: The names `Violation` goes by here (`from ... import Violation as V` adds `V`).
    violation: frozenset[str]


def _parse(name: str, source: str, where: str) -> _Module:
    tree = ast.parse(source, filename=where)
    scope: dict[ast.AST, _Function] = {}

    def visit(node: ast.AST, fn: _Function | None) -> None:
        for child in ast.iter_child_nodes(node):
            if fn is not None:
                scope[child] = fn
            visit(child, child if isinstance(child, _Function) else fn)

    visit(tree, None)
    aliases = {
        a.asname
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom)
        for a in node.names
        if a.name == "Violation" and a.asname
    }
    return _Module(name, where, tree, scope, frozenset({"Violation", *aliases}))


def _module_path(name: str) -> Path | None:
    try:
        spec = find_spec(name)
    except ModuleNotFoundError:  # `a.b.Name` where `a.b` is a module, not a package
        return None
    if spec is None or spec.origin is None or not spec.origin.endswith(".py"):
        return None
    return Path(spec.origin)


@cache
def _load(name: str) -> _Module | None:
    path = _module_path(name)
    if path is None:
        return None
    return _parse(name, path.read_text(encoding="utf-8"), path.name)


def _imports(module: _Module) -> set[str]:
    """The `denckring` modules `module` imports (a `from x import y` names `x.y` if a module)."""
    out: set[str] = set()
    for node in ast.walk(module.tree):
        names: list[str] = []
        if isinstance(node, ast.ImportFrom):
            if node.level:
                raise UnresolvedRule(f"{_where(module, node)}: relative import")
            if node.module:
                names = [node.module, *(f"{node.module}.{a.name}" for a in node.names)]
        elif isinstance(node, ast.Import):
            names = [a.name for a in node.names]
        out |= {n for n in names if n.split(".")[0] == "denckring" and _module_path(n)}
    return out


def _closure(roots: Iterable[str]) -> list[_Module]:
    seen: dict[str, _Module] = {}
    todo = list(roots)
    while todo:
        name = todo.pop()
        if name in seen or (module := _load(name)) is None:
            continue
        seen[name] = module
        todo.extend(_imports(module))
    return [seen[n] for n in sorted(seen)]


def _call_name(call: ast.Call) -> str | None:
    if isinstance(call.func, ast.Name):
        return call.func.id
    if isinstance(call.func, ast.Attribute):
        return call.func.attr
    return None


def _where(module: _Module, node: ast.AST) -> str:
    return f"{module.where}:{getattr(node, 'lineno', '?')}"


class _Resolver:
    """Reduces a `rule` expression to the strings it can take, or raises `UnresolvedRule`."""

    def __init__(self, modules: list[_Module], reached: set[ast.AST]) -> None:
        self.modules = modules
        self.reached = reached

    def resolve(self, expr: ast.expr, module: _Module, depth: int = 0) -> set[str]:
        if depth > 20:
            raise UnresolvedRule(f"{_where(module, expr)}: resolution too deep")
        if isinstance(expr, ast.Constant) and isinstance(expr.value, str):
            return {expr.value}
        if isinstance(expr, ast.IfExp):
            return self.resolve(expr.body, module, depth + 1) | self.resolve(
                expr.orelse, module, depth + 1
            )
        if isinstance(expr, ast.JoinedStr):
            out = {""}
            for part in expr.values:
                if isinstance(part, ast.FormattedValue) and part.format_spec is None:
                    options = self.resolve(part.value, module, depth + 1)
                elif isinstance(part, ast.Constant) and isinstance(part.value, str):
                    options = {part.value}
                else:
                    raise UnresolvedRule(f"{_where(module, expr)}: {ast.unparse(expr)}")
                out = {a + b for a in out for b in options}
            return out
        if isinstance(expr, ast.Name):
            return self._name(expr, module, depth)
        raise UnresolvedRule(f"{_where(module, expr)}: {ast.unparse(expr)}")

    def _name(self, expr: ast.Name, module: _Module, depth: int) -> set[str]:
        """A local, a parameter or a module constant: every binding in its scope, resolved."""
        fn = module.scope.get(expr)
        found, bound = self._bindings(expr.id, module, fn, depth)
        if fn is not None and expr.id in _params(fn):
            return found | self._call_sites(fn, expr.id, depth)
        if not bound and fn is not None:
            found, bound = self._bindings(expr.id, module, None, depth)  # a module constant
        if not bound:
            raise UnresolvedRule(f"{_where(module, expr)}: {expr.id!r} is never bound")
        return found

    def _bindings(
        self, name: str, module: _Module, fn: _Function | None, depth: int
    ) -> tuple[set[str], bool]:
        """What `name` is assigned or looped over in `fn`'s own scope (the module's if `None`)."""
        body: ast.AST = fn if fn is not None else module.tree
        found: set[str] = set()
        handled: set[ast.AST] = set()
        for node in ast.walk(body):
            if module.scope.get(node) is not fn:
                continue  # a nested function's binding is not this scope's
            if isinstance(node, ast.Assign | ast.AnnAssign) and node.value is not None:
                targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                for target in targets:
                    if isinstance(target, ast.Name) and target.id == name:
                        handled.add(target)
                        found |= self.resolve(node.value, module, depth + 1)
            elif isinstance(node, ast.For):
                for target, option in self._loop(node, name, module):
                    handled.add(target)
                    found |= self.resolve(option, module, depth + 1)
        # Any other binding (tuple unpacking, `+=`, a walrus, `with ... as`) is not understood,
        # and skipping it would shrink the set silently.
        for node in ast.walk(body):
            if (
                isinstance(node, ast.Name)
                and node.id == name
                and isinstance(node.ctx, ast.Store)
                and node not in handled
                and module.scope.get(node) is fn
            ):
                raise UnresolvedRule(f"{_where(module, node)}: {name!r} bound another way")
        return found, bool(handled)

    def _loop(
        self, node: ast.For, name: str, module: _Module
    ) -> Iterator[tuple[ast.Name, ast.expr]]:
        """`name`'s target and each expression it takes in `for ... in <literal>`."""
        target = node.target
        names: list[ast.Name] = []
        if isinstance(target, ast.Name):
            names, index = [target], -1 if target.id == name else None
        elif isinstance(target, ast.Tuple):
            names = [t for t in target.elts if isinstance(t, ast.Name)]
            ids = [t.id if isinstance(t, ast.Name) else None for t in target.elts]
            index = ids.index(name) if name in ids else None
        else:
            index = None
        if index is None:
            return
        bound = names[0] if index == -1 else next(n for n in names if n.id == name)
        if not isinstance(node.iter, ast.Tuple | ast.List):
            raise UnresolvedRule(f"{_where(module, node)}: loop over {ast.unparse(node.iter)}")
        for element in node.iter.elts:
            if index == -1:
                yield bound, element
            elif isinstance(element, ast.Tuple) and len(element.elts) > index:
                yield bound, element.elts[index]
            else:
                raise UnresolvedRule(f"{_where(module, node)}: {ast.unparse(element)}")

    def _call_sites(self, fn: _Function, param: str, depth: int) -> set[str]:
        """What `param` is passed at every reachable call of `fn`, or its default."""
        positional = [a.arg for a in (*fn.args.posonlyargs, *fn.args.args)]
        if positional and positional[0] in ("self", "cls"):
            positional = positional[1:]
        default = _default(fn, param)
        home = next(m for m in self.modules if _defines(m, fn))
        found: set[str] = set()
        calls = 0
        for module in self.modules:
            for call in ast.walk(module.tree):
                if not isinstance(call, ast.Call) or _call_name(call) != fn.name:
                    continue
                if not _is_reached(module, call, self.reached):
                    continue
                calls += 1
                given = {k.arg: k.value for k in call.keywords if k.arg is not None}
                index = positional.index(param) if param in positional else None
                if param in given:
                    found |= self.resolve(given[param], module, depth + 1)
                elif any(isinstance(a, ast.Starred) for a in call.args) or any(
                    k.arg is None for k in call.keywords
                ):
                    raise UnresolvedRule(f"{_where(module, call)}: unpacked arguments")
                elif index is not None and index < len(call.args):
                    found |= self.resolve(call.args[index], module, depth + 1)
                elif default is not None:
                    found |= self.resolve(default, home, depth + 1)
                else:
                    raise UnresolvedRule(f"{_where(module, call)}: no {param!r} passed")
        if not calls:
            # Reached only by reference (passed on, not called by name): its callers are unseen.
            raise UnresolvedRule(f"{_where(home, fn)}: no call of {fn.name} passes {param!r}")
        return found


def _defines(module: _Module, fn: _Function) -> bool:
    return any(node is fn for node in ast.walk(module.tree))


def _default(fn: _Function, param: str) -> ast.expr | None:
    args = fn.args
    positional = [*args.posonlyargs, *args.args]
    offset = len(positional) - len(args.defaults)
    for index, arg in enumerate(positional):
        if arg.arg == param and index >= offset:
            return args.defaults[index - offset]
    for arg, value in zip(args.kwonlyargs, args.kw_defaults, strict=True):
        if arg.arg == param:
            return value
    return None


def _params(fn: _Function) -> set[str]:
    args = fn.args
    return {a.arg for a in (*args.posonlyargs, *args.args, *args.kwonlyargs)}


def _referenced(node: ast.AST) -> set[str]:
    """Every name `node` mentions: called, passed on, or looked up as an attribute."""
    out: set[str] = set()
    for sub in ast.walk(node):
        if isinstance(sub, ast.Name):
            out.add(sub.id)
        elif isinstance(sub, ast.Attribute):
            out.add(sub.attr)
    return out


def _reachable(modules: list[_Module]) -> set[ast.AST]:
    """The code a row can run, by name: every procedure module whole, plus each function (or
    class, with its methods) of a shared module whose name reachable code mentions.

    Matching by bare name over-approximates (two helpers of one name both count), which is the
    safe side: an unreachable rule costs a mapping entry, a missed one costs the guard.
    """
    reached: set[ast.AST] = set()
    names: set[str] = set()
    defs: list[tuple[str, ast.AST]] = []
    for module in modules:
        if module.name.startswith(PROCEDURES + "."):
            reached.add(module.tree)
            names |= _referenced(module.tree)
            continue
        for node in ast.walk(module.tree):
            if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
                defs.append((node.name, node))
    grew = True
    while grew:
        grew = False
        for name, node in defs:
            if node not in reached and name in names:
                # Nested functions and a class's methods come with it.
                reached |= {
                    n
                    for n in ast.walk(node)
                    if isinstance(n, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef)
                }
                names |= _referenced(node)
                grew = True
    return reached


def _is_reached(module: _Module, node: ast.AST, reached: set[ast.AST]) -> bool:
    if module.tree in reached:
        return True
    fn = module.scope.get(node)
    return fn is not None and fn in reached


#: Pydantic constructors that build a `Violation` without a visible `rule=` argument.
_INDIRECT = frozenset({"model_validate", "model_validate_json", "model_construct", "model_copy"})


def _violation_rules(modules: list[_Module]) -> set[str]:
    """Rule strings from every reachable `Violation(...)` call in `modules`."""
    reached = _reachable(modules)
    resolver = _Resolver(modules, reached)
    out: set[str] = set()
    for module in modules:
        for call in ast.walk(module.tree):
            if not isinstance(call, ast.Call) or not _is_reached(module, call, reached):
                continue
            name = _call_name(call)
            if name in _INDIRECT and _builds_violation(call, module):
                raise UnresolvedRule(f"{_where(module, call)}: {ast.unparse(call.func)}")
            if name not in module.violation:
                continue
            given = {k.arg: k.value for k in call.keywords}
            if "rule" in given:
                expr: Any = given["rule"]
            elif call.args and not isinstance(call.args[0], ast.Starred):
                expr = call.args[0]
            else:
                raise UnresolvedRule(f"{_where(module, call)}: Violation without a rule")
            out |= resolver.resolve(expr, module)
    return out


def _builds_violation(call: ast.Call, module: _Module) -> bool:
    """`Violation.model_validate(...)`, or any `model_copy` whose `update` sets a `rule`."""
    func = call.func
    if (
        isinstance(func, ast.Attribute)
        and isinstance(func.value, ast.Name)
        and func.value.id in module.violation
    ):
        return True
    return any(
        isinstance(key, ast.Constant) and key.value == "rule"
        for k in call.keywords
        if isinstance(k.value, ast.Dict)
        for key in k.value.keys
    )


def scan_sources(sources: Mapping[str, str]) -> frozenset[str]:
    """The rules the modules `{name: source}` can emit, as `emittable_rules` scans them: those
    named under `denckring.procedures` are scanned whole, the others by reachability."""
    modules = [_parse(name, text, name) for name, text in sorted(sources.items())]
    return frozenset(_violation_rules(modules))


def emittable_rules(procedure_ids: Iterable[str]) -> dict[str, frozenset[str]]:
    """Per procedure id, every rule string its checker's source can pass to `Violation`.

    Over the row's procedure module and every `denckring` module it imports, transitively.
    """
    out: dict[str, frozenset[str]] = {}
    for pid in procedure_ids:
        root = type(get(pid)).__module__
        if _load(root) is None:
            raise UnresolvedRule(f"{pid}: no readable source for {root}")
        modules = _closure([root])
        out[pid] = frozenset(_violation_rules(modules))
    return out


def pool_rules(lang: Lang = "en") -> frozenset[str]:
    """Every rule a row of the mintable pool in `lang` can emit (see `emittable_rules`)."""
    rows, _ = mintable_pool(lang)
    found = emittable_rules(r.procedure_id for r in rows)
    return frozenset(r for rules in found.values() for r in rules)


def transform_rules(lang: Lang = "en") -> frozenset[str]:
    """Every rule a transform row in `lang` can emit (spec D9, ruling R71)."""
    rows, _ = transform_rows(lang)
    found = emittable_rules(r.procedure_id for r in rows)
    return frozenset(r for rules in found.values() for r in rules)


def lipogram_rules(lang: Lang = "en") -> frozenset[str]:
    """Every rule the lipogram suite's row in `lang` can emit (spec D10), scanned in its own
    right, as R71 scans the transform rows, not only because the row is also in the pool."""
    rows, _ = lipogram_rows(lang)
    found = emittable_rules(r.procedure_id for r in rows)
    return frozenset(r for rules in found.values() for r in rules)


def chronogram_rules(lang: Lang = "en") -> frozenset[str]:
    """Every rule the chronogram suite's row in `lang` can emit (spec D11 §2), scanned in its
    own right, as `lipogram_rules` scans the lipogram row."""
    rows, _ = chronogram_rows(lang)
    found = emittable_rules(r.procedure_id for r in rows)
    return frozenset(r for rules in found.values() for r in rules)


def turns_rules(lang: Lang = "en") -> frozenset[str]:
    """Every rule the turns suite's row in `lang` can emit (spec D11 §5), scanned in its own
    right, as `lipogram_rules` scans the lipogram row."""
    rows, _ = turns_rows(lang)
    found = emittable_rules(r.procedure_id for r in rows)
    return frozenset(r for rules in found.values() for r in rules)


def vigilance_rules(lang: Lang = "en") -> frozenset[str]:
    """Every rule the vigilance suite's rows in `lang` can emit (spec D11 §3), scanned in their
    own right, as `lipogram_rules` scans the lipogram row."""
    rows, _ = vigilance_rows(lang)
    found = emittable_rules(r.procedure_id for r in rows)
    return frozenset(r for rules in found.values() for r in rules)


def positions_rules(lang: Lang = "en") -> frozenset[str]:
    """Every rule the positions suite's rows in `lang` can emit (spec D11 §6), scanned in their
    own right, as `lipogram_rules` scans the lipogram row."""
    rows, _ = positions_rows(lang)
    found = emittable_rules(r.procedure_id for r in rows)
    return frozenset(r for rules in found.values() for r in rules)
