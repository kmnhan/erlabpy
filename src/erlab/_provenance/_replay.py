"""Compile exported Python from recorded operations and user scripts."""

from __future__ import annotations
import __future__

import ast
import builtins
import hashlib
import importlib
import io
import json
import keyword
import pathlib
import re
import sys
import tokenize
import typing
import uuid
from collections import Counter
from collections.abc import Callable, Collection, Mapping, Sequence

from erlab._provenance._code import (
    _REPLAY_ALIASES,
    _REPLAY_FRAMEWORK_IMPORTS,
    _SCRIPT_REPLAY_ALLOWED_BUILTINS,
    _BindingState,
    _code_stores_name,
    _code_uses_name,
    _code_uses_name_any_scope,
    _CodeAnalysis,
    _CodeAnalyzer,
    _CodeBindingEffects,
    _compile_untrusted_script_replay_code,
    _CurrentScopeNames,
    _expression_starts_with_name,
    _incoming_binding_names,
    _replace_code_identifiers,
    _script_codes_output_name,
    _script_replay_import_names,
    _simplify_display_code,
    _statement_load_count,
    _statement_store_count,
    _symbol_table_dependencies,
    _validate_script_replay_code,
)
from erlab._provenance._model import (
    ReplayStep,
    ScriptInput,
    ToolProvenanceSpec,
    _assignment_code,
    _normalize_legacy_script_input,
    _script_input_reference_text,
    operation_context,
    parse_tool_provenance_spec,
)

if typing.TYPE_CHECKING:
    import xarray as xr

    from erlab._provenance import FileVersion
    from erlab._provenance._document import RecordedHistory
    from erlab._provenance._operations import ScriptCodeOperation
    from erlab._provenance._records import WatchedInput


class ReplayGraphError(Exception):
    """Raised when provenance cannot be compiled, emitted, or replayed."""


class InputChoiceRequired(ReplayGraphError):
    """The selected code can be copied after the user chooses an operand."""


def _run_script(
    codes: tuple[str, ...],
    active_name: str,
    inputs: dict[str, xr.DataArray],
    shared_inputs: Mapping[str, str],
    trusted: bool,
) -> xr.DataArray:
    """Execute approved script blocks in one private namespace without Qt."""
    import numpy as np
    import xarray as xr

    import erlab

    compiled_codes = tuple(
        compile(code, "<ImageTool script provenance>", "exec", dont_inherit=True)
        if trusted
        else _compile_untrusted_script_replay_code(code)
        for code in codes
    )
    replay_builtins = vars(builtins) if trusted else _SCRIPT_REPLAY_ALLOWED_BUILTINS
    namespace: dict[str, typing.Any] = {
        "__builtins__": replay_builtins,
        "erlab": erlab,
        "np": np,
        "numpy": np,
        "xr": xr,
        "xarray": xr,
        "__erlab_replay_import_erlab": erlab,
        "__erlab_replay_import_numpy": np,
        "__erlab_replay_import_xarray": xr,
    }
    if not trusted and any(
        "lmfit" in _script_replay_import_names(code) for code in codes
    ):
        namespace["__erlab_replay_import_lmfit"] = importlib.import_module("lmfit")
    for alias, target in _REPLAY_ALIASES.items():
        if not any(_code_uses_name_any_scope(code, alias) for code in codes):
            continue
        value: typing.Any = erlab
        for attr in target.split(".")[1:]:
            value = getattr(value, attr)
        namespace[alias] = value
    for name, value in inputs.items():
        namespace[name] = (
            namespace[shared_inputs[name]]
            if name in shared_inputs
            else value.copy(deep=True)
        )
    for index, compiled in enumerate(compiled_codes, start=1):
        with operation_context(f"Python block {index} for {active_name}"):
            exec(compiled, namespace, namespace)  # noqa: S102
    if active_name not in namespace:
        raise ReplayGraphError(
            f"Script provenance did not create active variable {active_name!r}"
        )
    result = namespace[active_name]
    if not isinstance(result, xr.DataArray):
        raise ReplayGraphError(
            f"Script provenance did not produce an xarray.DataArray for {active_name!r}"
        )
    return result


class ReplayStore(typing.Protocol):
    """Read stored programs and detach the requested graph branches together."""

    def input_producer(self, item: ScriptInput) -> ToolProvenanceSpec | None: ...
    def has_native_producer(self, revision_id: str) -> bool: ...
    def watched_input(self, key: str) -> WatchedInput | None: ...
    def output_name(self, key: str) -> str: ...
    def recorded_history(self, roots: Mapping[str, str]) -> RecordedHistory: ...


_T = typing.TypeVar("_T")
_R = typing.TypeVar("_R")


def _memoized_by_identity(resolver: Callable[[_T], _R]) -> Callable[[_T], _R]:
    cache: dict[int, tuple[_T, _R]] = {}

    def resolve(value: _T) -> _R:
        key = id(value)
        cached = cache.get(key)
        if cached is not None:
            return cached[1]
        result = resolver(value)
        cache[key] = (value, result)
        return result

    return resolve


class _ReplayInputs:
    """Resolve each script once and collect native roots during the name scan."""

    def __init__(
        self,
        store: ReplayStore | None = None,
        *,
        compiled: Mapping[str, str] | None = None,
    ) -> None:
        self.store = store
        self.compiled = compiled
        self.scripts: dict[str, ToolProvenanceSpec | None] = {}
        self.inline = _memoized_by_identity(ScriptInput.parsed_provenance_spec)
        self.roots: dict[str, str] = {}
        self.history: RecordedHistory | None = None
        self.selected: dict[int, dict[str, None]] = {}

    def script(self, item: ScriptInput) -> ToolProvenanceSpec | None:
        key = item.producer_revision_id
        if key is None or self.store is None:
            return self.inline(item)
        if key not in self.scripts:
            if (
                self.store.has_native_producer(key)
                or self.store.watched_input(key) is not None
            ):
                self.roots[key] = self.store.output_name(key)
                self.scripts[key] = None
            else:
                self.scripts[key] = self.store.input_producer(item)
        return self.scripts[key]

    def recorded(self) -> RecordedHistory | None:
        if self.history is None and self.roots and self.store is not None:
            self.history = self.store.recorded_history(self.roots)
        return self.history


class SelectedProvenanceScope(typing.NamedTuple):
    spec: ToolProvenanceSpec
    input_scopes: Mapping[str, int]


class _NotebookBinding(typing.NamedTuple):
    scope: int | None
    name: str
    available: bool = True


class ReplayNode:
    __slots__ = (
        "cacheable",
        "key",
        "kind",
        "parents",
        "payload",
    )

    def __init__(
        self,
        key: str,
        kind: str,
        *,
        parents: Sequence[str] = (),
        cacheable: bool = True,
        payload: Mapping[str, typing.Any] | None = None,
    ) -> None:
        self.key = key
        self.kind = kind
        self.parents = tuple(parents)
        self.cacheable = cacheable
        self.payload = dict(payload or {})


class ReplayInputBoundary(typing.NamedTuple):
    original: ScriptInput
    refreshed: ScriptInput
    provenance_spec: ToolProvenanceSpec | None
    raw_key: str
    sources: tuple[tuple[str, ToolProvenanceSpec], ...]
    capture_raw: bool
    value_role: typing.Literal["raw", "resolved"] = "raw"
    capture_resolved: bool = False

    @property
    def output_key(self) -> str:
        return self.sources[-1][0] if self.sources else self.raw_key


class ReplayGraph:
    __slots__ = (
        "_cacheable_keys",
        "_external_names",
        "_input_producers",
        "_recorded",
        "_reserved_names",
        "aliases",
        "display",
        "input_boundaries",
        "nodes",
        "output_key",
        "source_module_futures",
        "trusted_user_code",
    )

    def __init__(
        self,
        *,
        reserved_names: set[str] | None = None,
        display: bool = False,
        trusted_user_code: bool = False,
    ) -> None:
        self.nodes: list[ReplayNode] = []
        self.input_boundaries: list[ReplayInputBoundary] = []
        self._cacheable_keys: dict[str, str] = {}
        self._external_names: set[str] = set()
        self._reserved_names = set(reserved_names or ())
        self._input_producers: dict[str, str | None] = {}
        self._recorded: dict[int, dict[str, str]] = {}
        self.aliases: list[tuple[str, str]] = []
        self.display = bool(display)
        self.trusted_user_code = bool(trusted_user_code)
        self.output_key: str | None = None
        self.source_module_futures: list[frozenset[str]] = []

    @property
    def reserved_names(self) -> set[str]:
        return set(self._reserved_names)

    @property
    def external_names(self) -> set[str]:
        """Return names that emitted script code receives from its caller."""
        return set(self._external_names)

    def required_input_keys(self, name: str | None = None) -> tuple[str, ...]:
        """Return graph inputs that emitted code must receive from its caller."""
        return tuple(
            node.key
            for node in self.nodes
            if node.kind in {"caller_input", "external_input"}
            and "watch" not in node.payload
            and (name is None or node.payload["name"] == name)
        )

    def add_image(self, key: str) -> str:
        return self.add_node(f"{key}:image", "image", parents=(key,))

    def add_compute(self, key: str) -> str:
        from erlab._provenance._operations import ComputeOperation

        return self.add_node(
            f"{key}:compute",
            "operation",
            parents=(key, key),
            payload={"operation": ComputeOperation(), "input_bindings": ()},
        )

    def add_watch(self, key: str, revision: str, watch: WatchedInput) -> str:
        """Name an external frame and apply its recorded conversion for display."""
        source = self.add_node(
            f"watch:{revision}",
            "external_input",
            payload={"name": watch.variable, "watch": watch, "revision": revision},
        )
        return self.add_node(
            key, "watched_input", parents=(source,), payload={"watch": watch}
        )

    def add_alias(self, public_name: str, key: str) -> None:
        if _is_semantic_replay_name(public_name):
            self.aliases.append((public_name, key))

    def add_node(
        self,
        key: str,
        kind: str,
        *,
        parents: Sequence[str] = (),
        cacheable: bool = True,
        payload: Mapping[str, typing.Any] | None = None,
    ) -> str:
        if cacheable and key in self._cacheable_keys:
            return self._cacheable_keys[key]

        node_key = key if cacheable else f"{key}#{len(self.nodes)}"
        node = ReplayNode(
            node_key,
            kind,
            parents=parents,
            cacheable=cacheable,
            payload=payload,
        )
        self.nodes.append(node)
        if cacheable:
            self._cacheable_keys[key] = node_key
        return node_key


class ResolvedReplayInput(typing.NamedTuple):
    data: xr.DataArray
    script_input: ScriptInput
    data_role: typing.Literal["raw", "resolved"] = "raw"


LiveInputResolver = Callable[[ScriptInput], ResolvedReplayInput | None]
_REPLAY_PROTECTED_NAMES = {
    "__builtins__",
    "lmfit",
    "load_script",
    *_REPLAY_FRAMEWORK_IMPORTS,
    *_SCRIPT_REPLAY_ALLOWED_BUILTINS,
}
_REPLAY_CANONICAL_IMPORT_TARGETS = {
    "erlab": {"module:erlab"},
    "era": {"module:erlab.analysis", "from:erlab:analysis"},
    "eri": {"module:erlab.interactive", "from:erlab:interactive"},
    "eplt": {"module:erlab.plotting", "from:erlab:plotting"},
    "lmfit": {"module:lmfit"},
    "np": {"module:numpy"},
    "numpy": {"module:numpy"},
    "xr": {"module:xarray"},
    "xarray": {"module:xarray"},
}
_REPLAY_RESERVED_PUBLIC_NAMES = {"data", "derived", "tools"}
_REPLAY_TEMP_PREFIX = "_itool_replay_"
_FILE_LOAD_OUTPUT_SENTINEL = "_itool_file_load_output"


def _canonical_key(kind: str, payload: Mapping[str, typing.Any]) -> str:
    canonical_payload = json.dumps(
        {"kind": kind, **dict(payload)},
        sort_keys=True,
        separators=(",", ":"),
    )
    digest = hashlib.sha256(canonical_payload.encode("utf-8")).hexdigest()
    return f"canonical-sha256:{digest}"


def _is_semantic_replay_name(name: str) -> bool:
    return (
        name.isidentifier()
        and not keyword.iskeyword(name)
        and name not in _REPLAY_RESERVED_PUBLIC_NAMES
        and not name.startswith("data_")
        and not name.startswith(_REPLAY_TEMP_PREFIX)
        and not name.startswith("__")
    )


def _reserved_names_from_spec(
    spec: ToolProvenanceSpec | None,
    replay_inputs: _ReplayInputs,
    *,
    external_input_names: Collection[str] = (),
    live_input_resolver: LiveInputResolver | None = None,
) -> set[str]:
    if spec is None:
        return set()
    names: set[str] = set()
    pending = [(spec, frozenset(external_input_names), spec.recorded_inputs)]
    visited: set[tuple[int, frozenset[str]]] = set()
    while pending:
        current, external, history = pending.pop()
        key = (id(current), external)
        if key in visited:
            continue
        visited.add(key)
        if current.active_name is not None:
            names.add(current.active_name)
        if recording := current._recording:
            for labels in recording.input_names.values():
                names.update(labels.values())
            continue
        if current.recorded_inputs is not None:
            history = current.recorded_inputs
            for labels in history.input_names.values():
                names.update(labels.values())
        for script_input in reversed(current.replay_inputs):
            names.add(script_input.name)
            if script_input.name in external or (
                live_input_resolver is not None
                and live_input_resolver(script_input) is not None
            ):
                continue
            if (
                history is not None
                and (revision := script_input.producer_revision_id) is not None
                and revision in history.roots
            ):
                replay_inputs.selected.setdefault(id(history), {})[revision] = None
                continue
            nested = replay_inputs.script(script_input)
            if nested is not None:
                pending.append((nested, frozenset(), history))
    return names


def _statement_scope_names(stmt: ast.stmt) -> _CurrentScopeNames:
    names = _CurrentScopeNames()
    names.visit(stmt)
    return names


def _parse_replay_code(
    code: str, *, kind: str = "Script", analyzer: _CodeAnalyzer | None = None
) -> _CodeAnalysis:
    try:
        return (analyzer or _CodeAnalyzer())(code)
    except SyntaxError as exc:
        raise ReplayGraphError(f"{kind} replay code is not valid Python") from exc


def _script_function_dependencies(
    code: str, *, analysis: _CodeAnalysis | None = None
) -> dict[tuple[str, int], set[str]]:
    table = (analysis or _parse_replay_code(code)).symbols

    output: dict[tuple[str, int], set[str]] = {}
    for child in table.get_children():
        if child.get_type() != "function":
            continue
        output[(child.get_name(), child.get_lineno())] = _symbol_table_dependencies(
            child
        )
    return output


def _validate_script_code_names(
    code: str,
    available_names: set[str],
    function_dependencies: dict[str, set[str]],
    *,
    external_name_candidates: Collection[str] | None = (),
    analysis: _CodeAnalysis | None = None,
) -> set[str]:
    """Validate reads and return permitted names supplied by the caller.

    ``None`` permits every unresolved name. A collection permits only its members.
    Deferred function dependencies are checked when the function is first read.
    """
    analysis = analysis or _parse_replay_code(code)
    external_names: set[str] = set()

    def require_binding(name: str, state: _BindingState) -> _BindingState:
        if name not in state.available:
            if name not in state.deleted and (
                external_name_candidates is None or name in external_name_candidates
            ):
                state = state._replace(available=state.available | {name})
                external_names.add(name)
            else:
                raise ReplayGraphError(
                    f"Script provenance references unresolved name {name!r}"
                )
        return state

    def require(
        name: str, state: _BindingState, visiting: set[str] | None = None
    ) -> _BindingState:
        state = require_binding(name, state)
        deps = state.functions.get(name)
        if not deps:
            return state
        if visiting is None:
            visiting = set()
        if name in visiting:
            return state
        visiting.add(name)
        for dependency in sorted(deps):
            state = require(dependency, state, visiting)
        visiting.remove(name)
        return state

    effects = _CodeBindingEffects(
        read=require,
        require_binding=require_binding,
        functions=_script_function_dependencies(code, analysis=analysis),
    )
    final = effects.block(
        analysis.module.body,
        _BindingState(
            available=frozenset(available_names),
            functions={
                name: frozenset(deps) for name, deps in function_dependencies.items()
            },
        ),
    ).get("normal")
    if final is not None:
        available_names.clear()
        available_names.update(final.available)
        function_dependencies.clear()
        function_dependencies.update(
            (name, set(deps)) for name, deps in final.functions.items()
        )
    return external_names


def _simple_name_assignment(code: str) -> tuple[str, str] | None:
    try:
        module = ast.parse(code, mode="exec")
    except SyntaxError:
        return None
    if len(module.body) != 1:
        return None
    stmt = module.body[0]
    if not isinstance(stmt, ast.Assign) or len(stmt.targets) != 1:
        return None
    target = stmt.targets[0]
    if isinstance(target, ast.Name) and isinstance(stmt.value, ast.Name):
        return target.id, stmt.value.id
    return None


def _name_binding_is_needed(
    codes: Sequence[str], name: str, *, code_analyzer: _CodeAnalyzer | None = None
) -> bool:
    """Return whether later code needs an incoming binding before replacing it."""
    analyzer = code_analyzer or _CodeAnalyzer()
    for code in codes:
        analysis = _parse_replay_code(code, analyzer=analyzer)
        if name in analysis.incoming_reads or name in analysis.incoming_bindings:
            return True
        if name in analysis.definite_writes:
            return False
    return False


def _validate_script_provenance(
    spec: ToolProvenanceSpec,
    *,
    external_input_names: set[str] | None = None,
    allow_external_names: bool = False,
    strict_replay_code: bool = True,
    code_analyzer: _CodeAnalyzer | None = None,
) -> tuple[set[str], set[str]]:
    """Validate a script recipe and return all and seed-only caller names.

    Display seeds can start from caller variables. Later replay steps keep their
    normal strict name checks, except for ``load_script`` because generated extension
    setup owns that import name.
    """
    code_analyzer = code_analyzer or _CodeAnalyzer()
    if spec.kind != "script":
        raise ReplayGraphError("Expected script provenance")
    if spec.active_name is None:
        raise ReplayGraphError(
            "Script provenance cannot be replayed without active_name"
        )
    builtin_names = set(_SCRIPT_REPLAY_ALLOWED_BUILTINS)
    if not strict_replay_code:
        builtin_names.update(vars(builtins))

    implicit_framework_names = {
        "erlab",
        "np",
        "numpy",
        "xr",
        "xarray",
        *_REPLAY_ALIASES,
    }
    available_names = set(builtin_names)
    if not allow_external_names:
        available_names.update(implicit_framework_names)
    if spec.script_inputs:
        available_names.update(script_input.name for script_input in spec.script_inputs)
    elif external_input_names is not None:
        available_names.update(external_input_names)

    function_dependencies: dict[str, set[str]] = {}
    caller_names: set[str] = set()
    seed_caller_names: set[str] = set()
    has_replay_step = False
    active_available = spec.active_name in available_names
    current_name: str | None = spec.primary_input
    if current_name is None and active_available:
        current_name = spec.active_name

    if spec.seed_code:
        has_replay_step = True
        if strict_replay_code:
            try:
                _validate_script_replay_code(spec.seed_code)
            except (TypeError, ValueError) as exc:
                raise ReplayGraphError(str(exc)) from exc
        seed_caller_names = _validate_script_code_names(
            spec.seed_code,
            available_names,
            function_dependencies,
            external_name_candidates=None if allow_external_names else (),
            analysis=_parse_replay_code(spec.seed_code, analyzer=code_analyzer),
        )
        caller_names.update(seed_caller_names)
        if allow_external_names:
            available_names.update(implicit_framework_names)
        active_available = active_available or _code_stores_name(
            spec.seed_code, spec.active_name
        )
        current_name = _script_codes_output_name(
            (spec.seed_code,),
            active_name=spec.active_name,
            current_name=current_name,
        )
    for index, step in enumerate(spec.steps):
        operation = step.operation
        if step.context_names:
            if current_name is None:
                raise ReplayGraphError("Script provenance has no replay code")
            available_names.update(step.context_names)
        if getattr(operation, "op", None) == "script_code":
            script_operation = typing.cast("ScriptCodeOperation", operation)
            if not script_operation.copyable or script_operation.code is None:
                raise ReplayGraphError("Script provenance contains non-replayable code")
            has_replay_step = True
            uses_implicit_imports = script_operation.uses_implicit_framework_imports
            operation_available_names = available_names
            implicit_names_added: set[str] = set()
            if uses_implicit_imports:
                operation_available_names = set(available_names)
                implicit_names_added = implicit_framework_names - available_names
                operation_available_names.update(implicit_framework_names)
            external_name_candidates: Collection[str] | None = ()
            if allow_external_names:
                external_name_candidates = None
            if strict_replay_code:
                try:
                    _validate_script_replay_code(script_operation.code)
                except (TypeError, ValueError) as exc:
                    raise ReplayGraphError(str(exc)) from exc
            caller_names.update(
                _validate_script_code_names(
                    script_operation.code,
                    operation_available_names,
                    function_dependencies,
                    external_name_candidates=external_name_candidates,
                    analysis=_parse_replay_code(
                        script_operation.code, analyzer=code_analyzer
                    ),
                )
            )
            if uses_implicit_imports:
                available_names.update(
                    name
                    for name in operation_available_names
                    if name not in implicit_names_added
                    or _code_stores_name(script_operation.code, name)
                )
            active_available = active_available or _code_stores_name(
                script_operation.code, spec.active_name
            )
            current_name = _script_codes_output_name(
                (script_operation.code,),
                active_name=spec.active_name,
                current_name=current_name,
            )
            continue
        if current_name is None:
            raise ReplayGraphError("Script provenance has no replay code")
        if step.input_bindings:
            missing_names = set(step.input_bindings.values()) - available_names
            if missing_names:
                raise ReplayGraphError(
                    f"Replay step input binding is unavailable: {min(missing_names)!r}"
                )
        elif not operation.live_applicable:
            raise ReplayGraphError(
                "Script provenance contains non-replayable operation"
            )
        has_replay_step = True
        available_names.add(current_name)
        final = index == len(spec.steps) - 1
        preferred_name = operation.replay_step_output_name(final=final)
        if preferred_name is not None:
            current_name = preferred_name
            available_names.add(preferred_name)
            active_available = preferred_name == spec.active_name
        elif final:
            current_name = spec.active_name
            active_available = True
        else:
            active_available = active_available or current_name == spec.active_name
    if not has_replay_step and spec.primary_input is None:
        raise ReplayGraphError("Script provenance has no replay code")
    if not active_available and current_name != spec.active_name:
        raise ReplayGraphError("Script provenance has no replay code")
    return caller_names, seed_caller_names


def _file_seed_code_parts(seed_code: str, active_name: str) -> tuple[str | None, str]:

    def module_code(
        body: Sequence[ast.stmt],
        *,
        strip_standard_imports: bool = False,
    ) -> str | None:
        if not body:
            return None
        if strip_standard_imports:
            filtered_body: list[ast.stmt] = []
            for stmt in body:
                if isinstance(stmt, ast.Import):
                    names = [
                        alias
                        for alias in stmt.names
                        if alias.name != "erlab" or alias.asname not in {None, "erlab"}
                    ]
                    if names:
                        stmt = ast.Import(names=names)
                        filtered_body.append(stmt)
                    continue
                filtered_body.append(stmt)
            body = filtered_body
            if not body:
                return None
        module = ast.Module(body=list(body), type_ignores=[])
        return ast.unparse(ast.fix_missing_locations(module))

    try:
        module = ast.parse(seed_code, mode="exec")
    except SyntaxError as exc:
        raise ReplayGraphError("File replay code is not valid Python") from exc

    output_stmt_idx = next(
        (
            idx
            for idx, stmt in enumerate(module.body)
            if _statement_store_count(stmt, active_name) > 0
        ),
        None,
    )
    if output_stmt_idx is None:
        raise ReplayGraphError("File replay code does not assign its output")

    setup_code = module_code(
        module.body[:output_stmt_idx],
        strip_standard_imports=True,
    )
    load_code = module_code(module.body[output_stmt_idx:])
    if load_code is None:
        raise ReplayGraphError("File replay code does not assign its output")
    return setup_code, load_code


def _single_assignment_output_name(code: str) -> str | None:
    try:
        module = ast.parse(code, mode="exec")
    except SyntaxError:
        return None
    output_name: str | None = None
    for stmt in module.body:
        target: ast.expr | None
        if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1:
            target = stmt.targets[0]
        elif isinstance(stmt, ast.AnnAssign):
            target = stmt.target
        else:
            continue
        if not isinstance(target, ast.Name):
            return None
        if output_name is not None:
            return None
        output_name = target.id
    return output_name


def _canonical_file_load_code(code: str, output_name: str) -> str:
    module = ast.parse(code, mode="exec")

    class FileLoadOutputCanonicalizer(ast.NodeTransformer):
        def visit_Name(self, node: ast.Name) -> ast.Name:
            if node.id == output_name:
                return ast.copy_location(
                    ast.Name(_FILE_LOAD_OUTPUT_SENTINEL, ctx=node.ctx),
                    node,
                )
            return node

    canonical = typing.cast("ast.Module", FileLoadOutputCanonicalizer().visit(module))
    return ast.unparse(ast.fix_missing_locations(canonical))


def _file_load_key_payload(
    load_source: typing.Any,
    *,
    setup_code: str | None,
    load_code: str | None,
    active_name: str,
) -> dict[str, typing.Any]:
    payload = typing.cast(
        "dict[str, typing.Any]",
        load_source.model_dump(mode="json"),
    )
    if _is_extension_loader_source(load_source):
        payload["load_code"] = None
        payload["setup_code"] = None
    else:
        payload["setup_code"] = setup_code
        payload["load_code"] = (
            None
            if load_code is None
            else _canonical_file_load_code(load_code, active_name)
        )
    return payload


def _is_extension_loader_source(load_source: typing.Any) -> bool:
    replay_call = getattr(load_source, "replay_call", None)
    return replay_call is not None and replay_call.kind == "extension_loader"


def _is_extension_loader_node(node: ReplayNode) -> bool:
    return node.kind == "file_load" and _is_extension_loader_source(
        node.payload.get("load_source")
    )


def _add_file_load_node(
    graph: ReplayGraph,
    load_source: typing.Any,
    *,
    setup_code: str | None,
    load_code: str | None,
    active_name: str,
    key: str | None = None,
    backing: FileVersion | None = None,
) -> str:
    if _is_extension_loader_source(load_source):
        setup_code = None
        load_code = None
    setup_key = None
    if setup_code:
        setup_key = graph.add_node(
            _canonical_key("setup", {"code": setup_code}),
            "setup",
            payload={"code": setup_code},
        )
    if key is None:
        key = _canonical_key(
            "file_load",
            _file_load_key_payload(
                load_source,
                setup_code=setup_code,
                load_code=load_code,
                active_name=active_name,
            ),
        )
    return graph.add_node(
        key,
        "file_load",
        parents=() if setup_key is None else (setup_key,),
        payload={
            "active_name": active_name,
            "load_source": load_source,
            "load_code": load_code,
            **({"backing": backing} if backing is not None else {}),
        },
    )


def _compile_replay_steps(
    graph: ReplayGraph,
    current_key: str,
    replay_steps: Sequence[typing.Any],
    *,
    display: bool,
) -> str:
    legacy_context_keys: dict[int, str] = {}
    previous_input_policy: str | None = None
    for step in replay_steps:
        operation = step.operation
        context_key = current_key
        input_policy = step.input_policy
        if step.legacy_context is not None:
            legacy_index = step.legacy_context.index
            if legacy_index not in legacy_context_keys:
                legacy_context_keys[legacy_index] = current_key
                input_policy = step.legacy_context.input_policy
            else:
                input_policy = None
            context_key = legacy_context_keys[legacy_index]
        if input_policy in {"current", "restored"} and (
            step.legacy_context is not None or previous_input_policy != input_policy
        ):
            source_kind = "full_data" if input_policy == "current" else "public_data"
            current_key = graph.add_node(
                _canonical_key(
                    "source_view",
                    {"parent": current_key, "source_kind": source_kind},
                ),
                "source_view",
                parents=(current_key,),
                payload={"source_kind": source_kind},
            )
            if step.legacy_context is None:
                context_key = current_key
        if display:
            entry = operation.derivation_entry()
            if entry.code in {
                "derived = derived.isel()",
                "derived = derived.qsel()",
                "derived = derived.sel()",
            }:
                previous_input_policy = step.input_policy
                continue
        current_key = graph.add_node(
            _canonical_key(
                "operation",
                {
                    "context": context_key,
                    "legacy_parent_context": step.legacy_context is not None,
                    "operation": operation.model_dump(mode="json"),
                    "parent": current_key,
                },
            ),
            "operation",
            parents=(current_key, context_key),
            payload={
                "operation": operation,
                "legacy_parent_context": step.legacy_context is not None,
            },
        )
        previous_input_policy = step.input_policy
    return current_key


def _validate_external_input_name(name: str) -> None:
    if name in _REPLAY_PROTECTED_NAMES:
        raise ReplayGraphError(
            f"External provenance input {name!r} conflicts with a replay global"
        )


def _add_external_input_node(
    graph: ReplayGraph,
    script_input: typing.Any,
) -> str:
    """Add and transform one display-only caller-provided input."""
    _validate_external_input_name(script_input.name)
    input_revision = script_input.revision_id or script_input.node_snapshot_token
    has_stable_identity = input_revision is not None
    identity = (
        (
            script_input.node_uid,
            script_input.data_role,
            input_revision,
        )
        if has_stable_identity
        else uuid.uuid4().hex
    )
    input_key = graph.add_node(
        f"external_input:{identity!r}",
        "external_input",
        cacheable=has_stable_identity,
        payload={"name": script_input.name},
    )
    source_spec = script_input.parsed_source_spec()
    if source_spec is None:
        return input_key
    return _compile_replay_steps(
        graph,
        input_key,
        ReplayStep.from_source_spec(source_spec),
        display=True,
    )


def _script_seed_file_load_parts(
    seed_code: str,
    *,
    active_name: str,
    load_source: typing.Any,
) -> tuple[str | None, str, str] | None:
    if getattr(load_source, "replay_call", None) is None:
        return None
    seed_output_name = _script_codes_output_name(
        (seed_code,),
        active_name=active_name,
        current_name=None,
    )
    if seed_output_name is None:
        return None
    try:
        seed_setup_code, seed_load_code = _file_seed_code_parts(
            seed_code,
            seed_output_name,
        )
    except ReplayGraphError:
        return None

    recorded_load_code = getattr(load_source, "load_code", None)
    if recorded_load_code is None:
        return None
    recorded_output_name = _single_assignment_output_name(recorded_load_code)
    if recorded_output_name is None:
        return None
    try:
        recorded_setup_code, recorded_load_part = _file_seed_code_parts(
            recorded_load_code,
            recorded_output_name,
        )
    except ReplayGraphError:
        return None

    if (recorded_setup_code or None) != (seed_setup_code or None):
        return None
    if _canonical_file_load_code(
        recorded_load_part,
        recorded_output_name,
    ) != _canonical_file_load_code(seed_load_code, seed_output_name):
        return None
    return seed_setup_code, seed_load_code, seed_output_name


def _operation_replay_code(
    operation: typing.Any,
    *,
    active_name: str,
    context_name: str,
    parent_name: str | None = None,
    bound_inputs: Mapping[str, str] | None = None,
    reserved_names: Collection[str] = (),
) -> str:
    input_name = active_name if parent_name is None else parent_name
    kwargs: dict[str, typing.Any] = {
        "output_name": active_name,
        "source_name": context_name,
        "reserved_names": reserved_names,
    }
    if bound_inputs:
        kwargs["bound_inputs"] = bound_inputs
    try:
        code = operation.replay_code(input_name, **kwargs)
    except (AttributeError, NotImplementedError, TypeError, ValueError) as exc:
        raise ReplayGraphError("Operation does not provide replay code") from exc
    if code is None:
        raise ReplayGraphError("Operation does not provide replay code")
    try:
        ast.parse(code, mode="exec")
    except SyntaxError as exc:
        raise ReplayGraphError("Operation replay code is not valid Python") from exc
    if not _code_stores_name(code, active_name) and not (
        input_name == active_name
        and getattr(operation, "statement_mutates_input", False)
    ):
        raise ReplayGraphError("Operation replay code does not assign its output")
    return code


def _script_value_revision(item: ScriptInput) -> str | None:
    """Only a checkpoint of the actual slot value establishes object identity."""
    if item.resolved_revision_id is not None:
        return item.resolved_revision_id
    if item.source_spec is None:
        return item.revision_id
    return None


def _compile_script_input(
    graph: ReplayGraph,
    script_input: ScriptInput,
    *,
    display: bool,
    trusted_user_code: bool,
    structured_file_replay: bool,
    external_inputs: Mapping[str, xr.DataArray] | None,
    live_input_resolver: LiveInputResolver | None,
    allow_unresolved_inputs: bool,
    replay_inputs: _ReplayInputs,
    code_analyzer: _CodeAnalyzer,
    recorded_inputs: RecordedHistory | None = None,
) -> tuple[str, str | None]:
    live_data = None
    refreshed = _normalize_legacy_script_input(script_input)
    key = script_input.producer_revision_id
    history = recorded_inputs
    if key is not None and (history is None or key not in history.roots):
        # Pasting can pair an imported input with a local destination.
        history = replay_inputs.recorded()
    input_spec = None
    live_resolved = False
    value_role: typing.Literal["raw", "resolved"] = "raw"
    capture_resolved = False
    external = external_inputs is not None and script_input.name in external_inputs
    capture_raw = False
    if external:
        live_data = (external_inputs or {})[script_input.name]
    elif (
        live_input_resolver is not None
        and (resolved := live_input_resolver(script_input)) is not None
    ):
        live_resolved = True
        live_data, refreshed, value_role = resolved
    if external or live_resolved:
        raw_key = graph.add_node(
            f"live_input:{uuid.uuid4().hex}",
            "live_input",
            cacheable=False,
            payload={"data": live_data},
        )
    elif history is not None and key is not None and key in history.roots:
        from erlab._provenance._recorded_code import _compile_recorded_history

        raw_key = _compile_recorded_history(
            graph,
            history,
            root=key,
            selected=replay_inputs.selected.get(id(history)),
            store=replay_inputs.store
            if history is replay_inputs.history and display
            else None,
            external_inputs=external_inputs,
            allow_unresolved_inputs=allow_unresolved_inputs,
        )
    elif (
        replay_inputs.compiled is not None
        and key is not None
        and key in replay_inputs.compiled
    ):
        # This script is a checkpoint within the same recorded calculation.
        raw_key = replay_inputs.compiled[key]
    else:
        input_spec = replay_inputs.script(script_input)
        if input_spec is None:
            if allow_unresolved_inputs:
                raw_key = graph.add_node(
                    f"unresolved_input:{script_input.name}",
                    "live_input",
                    cacheable=False,
                    payload={"data": None},
                )
            elif display:
                return _add_external_input_node(
                    graph, script_input
                ), _script_value_revision(script_input)
            else:
                raise ReplayGraphError(
                    f"{_script_input_reference_text(script_input)} does not contain "
                    "recorded source provenance"
                )
        else:
            if input_spec.kind not in {"file", "script"}:
                raise ReplayGraphError(
                    f"{_script_input_reference_text(script_input)} does not contain "
                    "reloadable script or file provenance"
                )
            revision = script_input.producer_revision_id
            if revision is not None and revision in graph._input_producers:
                existing = graph._input_producers[revision]
                if existing is None:
                    raise ReplayGraphError("Cycle in recorded input provenance")
                raw_key = existing
            else:
                if revision is not None:
                    graph._input_producers[revision] = None
                raw_key = _compile_spec(
                    graph,
                    input_spec,
                    display=display,
                    trusted_user_code=trusted_user_code,
                    structured_file_replay=structured_file_replay,
                    external_inputs=None,
                    live_input_resolver=live_input_resolver,
                    allow_unresolved_inputs=allow_unresolved_inputs,
                    replay_inputs=replay_inputs,
                    code_analyzer=code_analyzer,
                    recorded_inputs=recorded_inputs,
                )
                if revision is not None:
                    graph._input_producers[revision] = raw_key
            value_role = refreshed.fallback_role
            capture_raw = value_role == "raw"
            capture_resolved = value_role == "resolved"
            refreshed = refreshed.model_copy(
                update={
                    "node_uid": None,
                    "node_snapshot_token": None,
                    "revision_id": None if capture_raw else refreshed.revision_id,
                    "resolved_revision_id": None,
                }
            )
    source = (
        None if external or value_role == "resolved" else refreshed.parsed_source_spec()
    )
    sources = []
    if source is not None:
        for end in range(len(source.operations) + 1):
            prefix = source.model_copy(
                update={"source_operations": source.operations[:end]}
            )
            key = _compile_replay_steps(
                graph, raw_key, ReplayStep.from_source_spec(prefix), display=display
            )
            sources.append((key, prefix))
    boundary = ReplayInputBoundary(
        script_input,
        refreshed,
        input_spec,
        raw_key,
        tuple(sources),
        capture_raw,
        value_role,
        capture_resolved,
    )
    graph.input_boundaries.append(boundary)
    if display:
        graph.add_alias(script_input.name, boundary.output_key)
    return boundary.output_key, _script_value_revision(
        refreshed if live_resolved else script_input
    )


def _compile_spec(
    graph: ReplayGraph,
    spec: typing.Any,
    *,
    display: bool,
    trusted_user_code: bool,
    structured_file_replay: bool,
    external_inputs: Mapping[str, xr.DataArray] | None,
    live_input_resolver: LiveInputResolver | None,
    allow_unresolved_inputs: bool,
    replay_inputs: _ReplayInputs,
    input_keys: Mapping[str, str] | None = None,
    code_analyzer: _CodeAnalyzer | None = None,
    recorded_inputs: RecordedHistory | None = None,
) -> str:
    code_analyzer = code_analyzer or _CodeAnalyzer()
    parsed = parse_tool_provenance_spec(spec)
    if parsed is None:
        raise ReplayGraphError("Expected provenance spec")
    if recording := parsed._recording:
        from erlab._provenance._recorded_code import _compile_recorded_history

        return _compile_recorded_history(
            graph,
            recording,
            external_inputs=external_inputs,
            allow_unresolved_inputs=allow_unresolved_inputs,
        )
    parsed = parsed.as_bound_script()
    try:
        parsed._check_kind_fields()
    except (TypeError, ValueError) as exc:
        raise ReplayGraphError(str(exc)) from exc

    for step in parsed.steps:
        if getattr(step.operation, "op", None) == "script_code":
            code = getattr(step.operation, "code", None)
            if isinstance(code, str):
                graph.source_module_futures.append(
                    _module_future_imports(code, code_analyzer=code_analyzer)
                )

    if parsed.kind == "file":
        load_source = parsed.file_load_source
        if load_source is None:
            raise ReplayGraphError("File provenance has no load source")
        active_name = typing.cast("str", parsed.active_name)
        structured_replay = load_source.replay_call is not None
        extension_loader = _is_extension_loader_source(load_source)
        if (
            parsed.seed_code
            and not extension_loader
            and not (structured_replay and structured_file_replay)
        ):
            graph.source_module_futures.append(
                _module_future_imports(parsed.seed_code, code_analyzer=code_analyzer)
            )
        setup_code, load_code = (
            (None, None)
            if extension_loader
            or (structured_replay and structured_file_replay)
            or parsed.seed_code is None
            else _file_seed_code_parts(parsed.seed_code, active_name)
        )
        current_key = _add_file_load_node(
            graph,
            load_source,
            setup_code=setup_code,
            load_code=load_code,
            active_name=active_name,
        )
        steps = parsed.steps
        call = load_source.replay_call
        if (
            call is not None
            and call.computed_after is not None
            and call.computed_after <= len(steps)
        ):
            from erlab._provenance._operations import ComputeOperation

            # Preserve the storage seen by later operations without loading
            # unselected planes of a high-dimensional scan.
            index = call.computed_after
            compute = ReplayStep(operation=ComputeOperation(), input_policy="current")
            steps = (*steps[:index], compute, *steps[index:])
        return _compile_replay_steps(graph, current_key, steps, display=display)

    if parsed.kind == "script":
        caller_names, seed_caller_names = _validate_script_provenance(
            parsed,
            external_input_names=set(external_inputs or ()),
            allow_external_names=display
            and not parsed.script_inputs
            and not external_inputs
            and parsed.file_load_source is None,
            strict_replay_code=not display and not trusted_user_code,
            code_analyzer=code_analyzer,
        )
        graph._external_names.update(caller_names)
        bindings: list[tuple[str, str]] = []
        # Resolution may deduplicate a file read for independent named inputs.
        # Only an explicit matching revision can share a mutable script operand.
        revisions: dict[tuple[str, str], tuple[str, int | None]] = {}
        if parsed.script_inputs:
            for script_input in parsed.script_inputs:
                if input_keys is not None and script_input.name in input_keys:
                    input_key = input_keys[script_input.name]
                    revision = _script_value_revision(script_input)
                else:
                    input_key, revision = _compile_script_input(
                        graph,
                        script_input,
                        display=display,
                        trusted_user_code=trusted_user_code,
                        structured_file_replay=structured_file_replay,
                        external_inputs=external_inputs,
                        live_input_resolver=live_input_resolver,
                        allow_unresolved_inputs=allow_unresolved_inputs,
                        replay_inputs=replay_inputs,
                        code_analyzer=code_analyzer,
                        recorded_inputs=parsed.recorded_inputs or recorded_inputs,
                    )
                binding = (script_input.name, input_key)
                bindings.append(binding)
                if revision is not None:
                    # Explicit caller overrides can supply distinct values for
                    # slots that previously referred to one revision.
                    supplied = (
                        None
                        if external_inputs is None
                        else external_inputs.get(script_input.name)
                    )
                    revisions[binding] = (
                        revision,
                        None if supplied is None else id(supplied),
                    )
        elif external_inputs:
            for name, data in external_inputs.items():
                input_key = graph.add_node(
                    f"live_input:{uuid.uuid4().hex}",
                    "live_input",
                    cacheable=False,
                    payload={"data": data},
                )
                bindings.append((name, input_key))
        else:
            for name in sorted(
                caller_names - _REPLAY_FRAMEWORK_IMPORTS.keys() - {"load_script"}
            ):
                input_key = graph.add_node(
                    _canonical_key("caller_input", {"name": name}),
                    "caller_input",
                    cacheable=False,
                    payload={"name": name},
                )
                bindings.append((name, input_key))

        active_name = typing.cast("str", parsed.active_name)
        script_current_key: str | None = None
        current_name: str | None = None
        current_bindings = tuple(bindings)
        pending_codes: list[str] = []
        pending_code_hoist_imports: list[bool] = []
        pending_code_external_names: list[tuple[str, ...]] = []
        pending_code_implicit_imports: list[bool] = []
        # This mirrors pending_codes. None identifies Python synthesized locally
        # from a typed operation instead of source text stored in the document.
        pending_document_codes: list[str | None] = []

        def relay_key(source_key: str) -> str:
            return graph.add_node(
                _canonical_key("relay", {"parent": source_key}),
                "relay",
                parents=(source_key,),
            )

        def binding_key(name: str) -> str | None:
            for binding_name, key in current_bindings:
                if binding_name == name:
                    return key
            return None

        def bind_name(name: str, key: str) -> tuple[tuple[str, str], ...]:
            output: list[tuple[str, str]] = []
            replaced = False
            for binding_name, binding_key_value in current_bindings:
                if binding_name == name:
                    if not replaced:
                        output.append((name, key))
                        replaced = True
                    continue
                output.append((binding_name, binding_key_value))
            if not replaced:
                output.append((name, key))
            return tuple(output)

        def ensure_script_current_key() -> None:
            nonlocal current_name, script_current_key
            flush_script()
            if script_current_key is not None:
                return
            current_names = tuple(
                name for name in (current_name, active_name, "derived") if name
            )
            matching_inputs = list(
                dict.fromkeys(
                    key for name, key in current_bindings if name in current_names
                )
            )
            if len(matching_inputs) != 1:
                raise ReplayGraphError("Script provenance has no replay code")
            script_current_key = relay_key(matching_inputs[0])
            current_name = current_names[0]

        def apply_simple_alias(code: str) -> bool:
            nonlocal current_bindings, current_name, script_current_key
            if pending_codes:
                return False
            assignment = _simple_name_assignment(code)
            if assignment is None:
                return False
            target_name, source_name = assignment
            if target_name not in {active_name, "derived"}:
                return False
            source_key = binding_key(source_name)
            if source_key is None:
                return False
            script_current_key = relay_key(source_key)
            current_name = target_name
            current_bindings = bind_name(target_name, script_current_key)
            return True

        def flush_script() -> None:
            nonlocal current_bindings, current_name, pending_code_hoist_imports
            nonlocal pending_code_external_names, pending_code_implicit_imports
            nonlocal pending_codes, pending_document_codes, script_current_key
            if not pending_codes:
                return
            if len(pending_codes) > 1:
                seed_assignment = _simple_name_assignment(pending_codes[0])
                if seed_assignment is not None:
                    seed_name, _source_name = seed_assignment
                    if not _name_binding_is_needed(
                        pending_codes[1:], seed_name, code_analyzer=code_analyzer
                    ):
                        del pending_codes[0]
                        del pending_code_external_names[0]
                        del pending_code_implicit_imports[0]
                        del pending_code_hoist_imports[0]
                        del pending_document_codes[0]
            output_name = _script_codes_output_name(
                pending_codes,
                active_name=active_name,
                current_name=current_name,
            )
            if output_name is None:  # pragma: no cover - rejected by validation.
                raise ReplayGraphError("Script provenance has no replay code")
            owners: dict[tuple[str, int | None], str] = {}
            shared_inputs: dict[str, str] = {}
            for binding in current_bindings:
                value_revision = revisions.get(binding)
                if value_revision is not None:
                    input_name = binding[0]
                    owner = owners.setdefault(value_revision, input_name)
                    if owner != input_name:
                        shared_inputs[input_name] = owner
            payload: dict[str, typing.Any] = {
                "active_name": output_name,
                "bindings": current_bindings,
                "shared_inputs": shared_inputs,
                "codes": tuple(pending_codes),
                "external_names": tuple(pending_code_external_names),
                "uses_implicit_framework_imports": tuple(pending_code_implicit_imports),
                "document_codes": tuple(pending_document_codes),
                "hoist_imports": tuple(pending_code_hoist_imports),
            }
            key = _canonical_key("script", payload)
            if script_current_key is None and parsed.file_load_source is not None:
                # An older file seed can contain only Python. Reload must still
                # require the recorded file and a structured loader call.
                payload["load_source"] = parsed.file_load_source
            script_current_key = graph.add_node(
                key,
                "script",
                parents=tuple(key for _name, key in current_bindings),
                cacheable=False,
                payload=payload,
            )
            current_name = output_name
            current_bindings = bind_name(output_name, script_current_key)
            if display and _is_semantic_replay_name(output_name):
                graph.add_alias(output_name, script_current_key)
            pending_codes = []
            pending_code_external_names = []
            pending_code_implicit_imports = []
            pending_code_hoist_imports = []
            pending_document_codes = []

        def apply_context_binding(names: Sequence[str]) -> None:
            nonlocal current_bindings, current_name, script_current_key
            ensure_script_current_key()
            current_key = typing.cast("str", script_current_key)
            if display:
                for name in (current_name, active_name):
                    if name is not None:
                        graph.add_alias(name, current_key)
            for name in names:
                current_bindings = bind_name(name, current_key)

        if parsed.file_load_source is not None and _is_extension_loader_source(
            parsed.file_load_source
        ):
            script_current_key = _add_file_load_node(
                graph,
                parsed.file_load_source,
                setup_code=None,
                load_code=None,
                active_name=active_name,
            )
            current_name = active_name
            current_bindings = bind_name(active_name, script_current_key)
        elif parsed.primary_input is not None:
            primary_key = binding_key(parsed.primary_input)
            if primary_key is None:  # pragma: no cover - model validation guard.
                raise ReplayGraphError("Primary replay input is unavailable")
            script_current_key = relay_key(primary_key)
            current_name = parsed.primary_input
            current_bindings = bind_name(current_name, script_current_key)
        elif parsed.seed_code:
            seed_code = parsed.seed_code
            graph.source_module_futures.append(
                _module_future_imports(seed_code, code_analyzer=code_analyzer)
            )
            seed_file_load_parts = None
            if parsed.file_load_source is not None:
                seed_file_load_parts = _script_seed_file_load_parts(
                    seed_code,
                    active_name=active_name,
                    load_source=parsed.file_load_source,
                )
            if seed_file_load_parts is None:
                if not apply_simple_alias(seed_code):
                    pending_codes.append(seed_code)
                    pending_code_external_names.append(tuple(sorted(seed_caller_names)))
                    pending_code_implicit_imports.append(False)
                    pending_code_hoist_imports.append(False)
                    pending_document_codes.append(parsed.seed_code)
            else:
                seed_setup_code, seed_load_code, seed_output_name = seed_file_load_parts
                script_current_key = _add_file_load_node(
                    graph,
                    parsed.file_load_source,
                    setup_code=seed_setup_code,
                    load_code=seed_load_code,
                    active_name=seed_output_name,
                )
                current_name = seed_output_name
                current_bindings = bind_name(seed_output_name, script_current_key)
        operations = tuple(parsed.operations)
        # Later Python can use temporary names from the same namespace. Once
        # the last block has run, keep each remaining calculation in the graph.
        last_script = max(
            (
                i
                for i, op in enumerate(operations)
                if getattr(op, "op", None) == "script_code"
            ),
            default=-1,
        )
        legacy_context_keys: dict[int, str] = {}
        previous_input_policy: str | None = None
        for index, (step, operation) in enumerate(
            zip(parsed.steps, operations, strict=True)
        ):
            if step.context_names:
                apply_context_binding(step.context_names)
            if getattr(operation, "op", None) == "script_code":
                script_operation = typing.cast("ScriptCodeOperation", operation)
                operation_code = typing.cast("str", script_operation.code)
                if display and operation_code in {
                    "derived = derived.isel()",
                    "derived = derived.qsel()",
                    "derived = derived.sel()",
                }:
                    previous_input_policy = step.input_policy
                    continue
                if not apply_simple_alias(operation_code):
                    pending_codes.append(operation_code)
                    accesses, _rebindings = _code_name_accesses(operation_code)
                    external_names = caller_names & accesses
                    if script_operation.uses_implicit_framework_imports:
                        external_names -= _REPLAY_FRAMEWORK_IMPORTS.keys()
                    pending_code_external_names.append(tuple(sorted(external_names)))
                    pending_code_implicit_imports.append(
                        script_operation.uses_implicit_framework_imports
                    )
                    pending_code_hoist_imports.append(
                        bool(getattr(script_operation, "hoist_imports", False))
                    )
                    pending_document_codes.append(operation_code)
                previous_input_policy = None
                continue

            bound_input_keys: tuple[tuple[str, str], ...] = ()
            if step.input_bindings:
                flush_script()
                ensure_script_current_key()
                bound_keys: list[tuple[str, str]] = []
                for slot in operation.input_slots():
                    input_name = step.input_bindings[slot]
                    input_key = binding_key(input_name)
                    if input_key is None:  # pragma: no cover - validation guard.
                        raise ReplayGraphError(
                            f"Bound replay input {input_name!r} is unavailable"
                        )
                    bound_keys.append((slot, input_key))
                bound_input_keys = tuple(bound_keys)
                context_key = typing.cast("str", script_current_key)
            elif step.input_policy is not None or step.legacy_context is not None:
                flush_script()
                ensure_script_current_key()
                current_key = typing.cast("str", script_current_key)
                context_key = current_key
                input_policy = step.input_policy
                if step.legacy_context is not None:
                    legacy_index = step.legacy_context.index
                    if legacy_index not in legacy_context_keys:
                        legacy_context_keys[legacy_index] = current_key
                        input_policy = step.legacy_context.input_policy
                    else:
                        input_policy = None
                    context_key = legacy_context_keys[legacy_index]
                if input_policy in {"current", "restored"} and (
                    step.legacy_context is not None
                    or previous_input_policy != input_policy
                ):
                    source_kind = (
                        "full_data" if input_policy == "current" else "public_data"
                    )
                    current_key = graph.add_node(
                        _canonical_key(
                            "source_view",
                            {"parent": current_key, "source_kind": source_kind},
                        ),
                        "source_view",
                        parents=(current_key,),
                        payload={"source_kind": source_kind},
                    )
                    if step.legacy_context is None:
                        context_key = current_key
                script_current_key = current_key
                current_bindings = bind_name(
                    typing.cast("str", current_name), script_current_key
                )
            else:
                context_key = script_current_key or ""

            if display:
                entry = operation.derivation_entry()
                if entry.code in {
                    "derived = derived.isel()",
                    "derived = derived.qsel()",
                    "derived = derived.sel()",
                }:
                    previous_input_policy = step.input_policy
                    continue
                if getattr(operation, "op", None) == "source_view":
                    # A whole plot can be the only step from a named input to
                    # a different output name. Keep that name when hiding the view.
                    if index == len(operations) - 1:
                        ensure_script_current_key()
                        current_name = active_name
                    previous_input_policy = step.input_policy
                    continue

            preferred_name = operation.replay_step_output_name(
                final=index == len(operations) - 1
            )
            if pending_codes and (
                index > last_script
                or preferred_name is not None
                or getattr(operation, "op", None) == "extension_routine"
            ):
                flush_script()

            if pending_codes:
                pending_output_name = _script_codes_output_name(
                    pending_codes,
                    active_name=active_name,
                    current_name=current_name,
                )
                if pending_output_name is None:  # pragma: no cover - validation guard.
                    raise ReplayGraphError("Script provenance has no replay code")
                if pending_output_name in _REPLAY_FRAMEWORK_IMPORTS:
                    flush_script()
                    ensure_script_current_key()
                    current_key = typing.cast("str", script_current_key)
                    context_key = current_key
                else:
                    pending_codes.append(
                        _operation_replay_code(
                            operation,
                            active_name=pending_output_name,
                            context_name=pending_output_name,
                            parent_name=pending_output_name,
                            reserved_names=graph.reserved_names,
                        )
                    )
                    pending_code_external_names.append(())
                    pending_code_implicit_imports.append(True)
                    pending_code_hoist_imports.append(False)
                    pending_document_codes.append(None)
                    continue

            ensure_script_current_key()
            current_key = typing.cast("str", script_current_key)
            if step.input_policy is None and step.legacy_context is None:
                context_key = current_key
            if preferred_name is not None:
                operation_name = preferred_name
            elif index == len(operations) - 1:
                operation_name = active_name
            else:
                operation_name = current_name or active_name
            operation_parents = (
                current_key,
                context_key,
                *(key for _slot, key in bound_input_keys),
            )
            script_current_key = graph.add_node(
                _canonical_key(
                    "operation",
                    {
                        "input_bindings": bound_input_keys,
                        "context": context_key,
                        "legacy_parent_context": step.legacy_context is not None,
                        "operation": operation.model_dump(mode="json"),
                        "parent": current_key,
                    },
                ),
                "operation",
                parents=operation_parents,
                payload={
                    "input_bindings": bound_input_keys,
                    "operation": operation,
                    "legacy_parent_context": step.legacy_context is not None,
                },
            )
            previous_input_policy = step.input_policy
            current_name = operation_name
            current_bindings = bind_name(operation_name, script_current_key)

        flush_script()
        if script_current_key is None:
            matching_inputs = [
                key for name, key in current_bindings if name == active_name
            ]
            if len(matching_inputs) != 1:
                raise ReplayGraphError("Script provenance has no replay code")
            script_current_key = relay_key(matching_inputs[0])
            current_name = active_name
        if current_name != active_name:
            active_key = binding_key(active_name)
            if active_key is None:  # pragma: no cover - validation guard.
                raise ReplayGraphError("Script provenance has no replay code")
            script_current_key = relay_key(active_key)
            current_name = active_name
        if parsed.image_output:
            script_current_key = graph.add_image(script_current_key)
        if display:
            graph.add_alias(active_name, script_current_key)
        return script_current_key

    raise ReplayGraphError(f"{parsed.kind!r} provenance is not self-contained")


def compile_replay_graph(
    spec: typing.Any,
    *,
    display: bool = False,
    trusted_user_code: bool = False,
    structured_file_replay: bool = False,
    external_inputs: Mapping[str, xr.DataArray] | None = None,
    live_input_resolver: LiveInputResolver | None = None,
    allow_unresolved_inputs: bool = False,
    input_store: ReplayStore | None = None,
) -> ReplayGraph:
    """Compile provenance for code output or structured runtime execution.

    ``structured_file_replay`` makes a recorded replay call authoritative and omits
    copied file-load Python from runtime nodes. Code-output callers keep it false.
    """
    parsed = parse_tool_provenance_spec(spec)
    if parsed is None:
        raise ReplayGraphError("Expected provenance spec")
    replay_inputs = _ReplayInputs(input_store)
    resolve_live = (
        None
        if live_input_resolver is None
        else _memoized_by_identity(live_input_resolver)
    )
    reserved_names = _reserved_names_from_spec(
        parsed,
        replay_inputs,
        external_input_names=set(external_inputs or ()),
        live_input_resolver=resolve_live,
    )
    if external_inputs:
        reserved_names.update(external_inputs)
    graph = ReplayGraph(
        reserved_names=reserved_names,
        display=display,
        trusted_user_code=trusted_user_code,
    )
    graph.output_key = _compile_spec(
        graph,
        parsed,
        display=display,
        trusted_user_code=trusted_user_code,
        structured_file_replay=structured_file_replay,
        external_inputs=external_inputs,
        live_input_resolver=resolve_live,
        allow_unresolved_inputs=allow_unresolved_inputs,
        replay_inputs=replay_inputs,
    )
    return graph


def _emitted_node_key(
    graph: ReplayGraph,
    node_by_key: Mapping[str, ReplayNode],
    key: str,
) -> str:
    """Return the node that owns the emitted value for ``key``."""
    node = node_by_key[key]
    while node.kind in {"relay", "source_view"}:
        key = node.parents[0]
        node = node_by_key[key]
    return key


def _dotted_import_root_bindings(code: str) -> set[str]:
    """Return module-scope roots bound by unaliased dotted imports."""
    try:
        module = ast.parse(code, mode="exec")
    except SyntaxError:
        return set()

    roots: set[str] = set()

    class ImportVisitor(ast.NodeVisitor):
        def visit_Import(self, node: ast.Import) -> None:
            roots.update(
                alias.name.partition(".")[0]
                for alias in node.names
                if alias.asname is None and "." in alias.name
            )

        def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
            return

        def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
            return

        def visit_ClassDef(self, node: ast.ClassDef) -> None:
            return

        def visit_Lambda(self, node: ast.Lambda) -> None:
            return

    ImportVisitor().visit(module)
    return roots


def _node_names(
    graph: ReplayGraph,
    *,
    output_name: str | None = None,
    input_name_overrides: Mapping[str, str] | None = None,
) -> dict[str, str]:
    input_name_overrides = dict(input_name_overrides or {})
    node_by_key = {node.key: node for node in graph.nodes}

    def emitted_key(key: str) -> str:
        return _emitted_node_key(graph, node_by_key, key)

    copied_script_bindings = _copied_script_bindings(graph)
    copied_names_by_key: dict[str, set[str]] = {}
    for _node_key, input_name, input_key in copied_script_bindings:
        copied_names_by_key.setdefault(emitted_key(input_key), set()).add(input_name)
    preferred_names: dict[str, str] = {}
    for node in graph.nodes:
        if node.kind == "caller_input":
            preferred_names[node.key] = input_name_overrides.get(
                node.key, typing.cast("str", node.payload["name"])
            )
    external_names: set[str] = {
        *_REPLAY_PROTECTED_NAMES,
        *(
            preferred_names[node.key]
            for node in graph.nodes
            if node.kind == "caller_input"
        ),
    }
    for node in graph.nodes:
        if node.kind != "external_input":
            continue
        override = input_name_overrides.get(node.key)
        if override is not None:
            preferred_names[node.key] = override
            external_names.add(override)
            continue
        base_name = typing.cast("str", node.payload["name"])
        external_name = base_name
        suffix = 2
        while external_name in external_names:
            external_name = f"{base_name}_{suffix}"
            suffix += 1
        preferred_names[node.key] = external_name
        external_names.add(external_name)
    for public_name, key in graph.aliases:
        emitted_alias_key = emitted_key(key)
        if public_name not in copied_names_by_key.get(emitted_alias_key, set()):
            preferred_names.setdefault(emitted_alias_key, public_name)
    for node in graph.nodes:
        if node.kind != "operation":
            continue
        preferred_output_name = node.payload["operation"].replay_step_output_name(
            final=node.key == graph.output_key
        )
        if preferred_output_name is not None:
            preferred_names[node.key] = preferred_output_name
    if output_name is not None:
        if graph.output_key is None:
            raise ReplayGraphError("Replay graph has no output")
        preferred_names[emitted_key(graph.output_key)] = output_name

    reserved_names = graph.reserved_names
    reserved_names.update(input_name_overrides.values())
    uses_extension_scripts = any(
        _is_extension_loader_node(node)
        or (
            node.kind == "operation"
            and getattr(node.payload.get("operation"), "op", None)
            == "extension_routine"
        )
        for node in graph.nodes
    )
    if uses_extension_scripts:
        reserved_names.add("load_script")
    dotted_import_roots: set[str] = set()
    if graph.display:
        for node in graph.nodes:
            code_fragments = [
                value
                for field in ("code", "load_code")
                if isinstance((value := node.payload.get(field)), str)
                and not (_is_extension_loader_node(node) and field == "load_code")
            ]
            code_fragments.extend(
                code for code in node.payload.get("codes", ()) if isinstance(code, str)
            )
            operation_code = getattr(node.payload.get("operation"), "code", None)
            if isinstance(operation_code, str):
                code_fragments.append(operation_code)
            for code in code_fragments:
                accesses, rebindings = _code_name_accesses(code)
                reserved_names.update(accesses)
                reserved_names.update(rebindings)
                dotted_import_roots.update(_dotted_import_root_bindings(code))
    for node in graph.nodes:
        if node.kind != "operation" or not node.parents:
            continue
        preferred_input_name = node.payload["operation"].preferred_replay_input_name()
        parent_key = emitted_key(node.parents[0])
        if (
            preferred_input_name is not None
            and preferred_input_name not in reserved_names
            and preferred_input_name not in preferred_names.values()
        ):
            preferred_names.setdefault(parent_key, preferred_input_name)

    names: dict[str, str] = {}
    used = reserved_names
    counter = 0

    def next_temp() -> str:
        nonlocal counter
        while True:
            name = f"{_REPLAY_TEMP_PREFIX}{counter}"
            counter += 1
            if name not in used:
                used.add(name)
                return name

    for node in graph.nodes:
        if node.kind == "setup" or node.kind in {"relay", "source_view"}:
            continue
        preferred_name = preferred_names.get(node.key)
        if (
            preferred_name is not None
            and preferred_name not in names.values()
            and preferred_name not in dotted_import_roots
            and preferred_name not in _REPLAY_FRAMEWORK_IMPORTS
            and not (uses_extension_scripts and preferred_name == "load_script")
        ):
            names[node.key] = preferred_name
            used.add(preferred_name)
        else:
            names[node.key] = next_temp()

    for key, requested_name in input_name_overrides.items():
        if names.get(key) != requested_name:
            raise ReplayGraphError(
                f"Replay input cannot use the requested name {requested_name!r}"
            )

    for node in graph.nodes:
        if node.kind in {"relay", "source_view"}:
            names[node.key] = names[emitted_key(node.key)]

    data_consumer_counts: Counter[str] = Counter()
    for node in graph.nodes:
        if not node.parents or node.kind in {"setup", "relay", "source_view"}:
            continue
        data_consumer_counts[emitted_key(node.parents[0])] += 1
        if node.kind == "operation":
            for _, source in node.payload.get("input_bindings", ()):
                data_consumer_counts[emitted_key(source)] += 1
    for node in graph.nodes:
        if node.kind != "operation" or not node.parents:
            continue
        if not getattr(node.payload["operation"], "statement_mutates_input", False):
            continue
        parent_key = emitted_key(node.parents[0])
        if data_consumer_counts[parent_key] == 1:
            names[node.key] = names[parent_key]

    if not graph.display and output_name is not None and graph.output_key is not None:
        current_key = emitted_key(graph.output_key)
        while True:
            current_node = node_by_key[current_key]
            if current_node.kind != "operation" or not current_node.parents:
                break
            parent_key = emitted_key(current_node.parents[0])
            parent_node = node_by_key[parent_key]
            current_mutates = bool(
                getattr(
                    current_node.payload["operation"],
                    "statement_mutates_input",
                    False,
                )
            )
            parent_mutates = parent_node.kind == "operation" and bool(
                getattr(
                    parent_node.payload["operation"],
                    "statement_mutates_input",
                    False,
                )
            )
            if data_consumer_counts[parent_key] != 1 or not (
                current_mutates or parent_mutates
            ):
                break
            names[current_key] = output_name
            names[parent_key] = output_name
            current_key = parent_key
    for node in graph.nodes:
        if node.kind in {"relay", "source_view"}:
            names[node.key] = names[emitted_key(node.key)]
    return names


def _semantic_emitted_step_count(graph: ReplayGraph) -> int:
    """Count user-visible producers before display-code simplification."""
    count = 0
    for node in graph.nodes:
        if node.kind in {"file_load", "operation"}:
            count += 1
        elif node.kind == "script":
            count += len(typing.cast("tuple[str, ...]", node.payload["codes"]))
    return count


def _copied_script_bindings(graph: ReplayGraph) -> set[tuple[str, str, str]]:
    """Return shared bindings that need independent script-owned arrays.

    Independent slots keep their own values even when one file read serves both.
    Names for one recorded value share an isolated copy. Setup nodes have no
    array values. Display code otherwise uses notebook inputs directly.
    """
    node_by_key = {node.key: node for node in graph.nodes}
    direct_input_kinds = {"caller_input"}
    if graph.display:
        direct_input_kinds.add("external_input")
    bindings = [
        (node.key, input_name, input_key)
        for node in graph.nodes
        if node.kind == "script"
        for input_name, input_key in typing.cast(
            "tuple[tuple[str, str], ...]", node.payload["bindings"]
        )
        if node_by_key[_emitted_node_key(graph, node_by_key, input_key)].kind
        not in direct_input_kinds
    ]
    ancestors_by_key: dict[str, frozenset[str]] = {}

    def value_ancestors(key: str) -> frozenset[str]:
        if key not in ancestors_by_key:
            node = node_by_key[key]
            ancestors = set() if node.kind == "setup" else {key}
            for parent_key in node.parents:
                ancestors.update(value_ancestors(parent_key))
            ancestors_by_key[key] = frozenset(ancestors)
        return ancestors_by_key[key]

    binding_counts = Counter(input_key for _node_key, _name, input_key in bindings)
    copied: set[tuple[str, str, str]] = set()
    for binding in bindings:
        _node_key, _input_name, input_key = binding
        if binding_counts[input_key] > 1 or any(
            binding != other_binding
            and not value_ancestors(input_key).isdisjoint(
                value_ancestors(other_binding[2])
            )
            for other_binding in bindings
        ):
            copied.add(binding)
    for node in graph.nodes:
        if shared_inputs := node.payload.get("shared_inputs"):
            names = set(shared_inputs) | set(shared_inputs.values())
            copied.update(
                (node.key, name, key)
                for name, key in node.payload["bindings"]
                if name in names
            )
    return copied


def _inline_adjacent_replay_assignments(
    code: str, *, deletions: frozenset[str], protected_names: set[str] | None = None
) -> str:
    module = ast.parse(code, mode="exec")
    changed = False
    protected_names = set() if protected_names is None else protected_names

    def clone_expr(expr: ast.expr) -> ast.expr:
        return ast.parse(ast.unparse(expr), mode="eval").body

    while True:
        for idx, stmt in enumerate(module.body[:-1]):
            if not isinstance(stmt, ast.Assign) or len(stmt.targets) != 1:
                continue
            target = stmt.targets[0]
            if not isinstance(target, ast.Name):
                continue
            if target.id in protected_names:
                continue
            next_stmt = module.body[idx + 1]
            if not isinstance(
                next_stmt, ast.Assign
            ) or not _expression_starts_with_name(next_stmt.value, target.id):
                continue
            if _statement_load_count(next_stmt, target.id) != 1:
                continue
            if any(
                _statement_load_count(later_stmt, target.id) > 0
                for later_stmt in module.body[idx + 2 :]
            ):
                continue

            # Only a del statement can require a binding without loading it.
            if target.id in deletions and target.id in _incoming_binding_names(
                module.body[idx + 1 :]
            ):
                continue
            inline_target = target.id
            inline_value = clone_expr(stmt.value)

            class ReplayNameInliner(ast.NodeTransformer):
                def __init__(self, target_name: str, value: ast.expr) -> None:
                    self.target_name = target_name
                    self.value = value

                def visit_Name(self, node: ast.Name) -> ast.expr:
                    if node.id == self.target_name and isinstance(node.ctx, ast.Load):
                        return ast.copy_location(clone_expr(self.value), node)
                    return node

            module.body[idx + 1] = ast.fix_missing_locations(
                typing.cast(
                    "ast.stmt",
                    ReplayNameInliner(inline_target, inline_value).visit(next_stmt),
                )
            )
            del module.body[idx]
            changed = True
            break
        else:
            break

    if not changed:
        return code
    return ast.unparse(ast.fix_missing_locations(module))


def _inline_single_use_replay_names(
    code: str, *, protected_names: set[str] | None = None
) -> str:
    """Inline one-use replay temporaries bound to side-effect-free names."""
    module = ast.parse(code, mode="exec")
    changed = False
    protected_names = set() if protected_names is None else protected_names

    class ReplayNameInliner(ast.NodeTransformer):
        def __init__(self, target_name: str, source_name: str) -> None:
            self.target_name = target_name
            self.source_name = source_name

        def visit_Name(self, node: ast.Name) -> ast.Name:
            if node.id == self.target_name and isinstance(node.ctx, ast.Load):
                return ast.copy_location(
                    ast.Name(self.source_name, ctx=ast.Load()),
                    node,
                )
            return node

    while True:
        for idx, statement in enumerate(module.body[:-1]):
            if (
                not isinstance(statement, ast.Assign)
                or len(statement.targets) != 1
                or not isinstance(statement.targets[0], ast.Name)
                or not statement.targets[0].id.startswith(_REPLAY_TEMP_PREFIX)
                or statement.targets[0].id in protected_names
                or not isinstance(statement.value, ast.Name)
            ):
                continue
            target_name = statement.targets[0].id
            source_name = statement.value.id
            if target_name in _incoming_binding_names(module.body[idx + 1 :]):
                continue
            later_loads = [
                later_idx
                for later_idx, later in enumerate(module.body[idx + 1 :], start=idx + 1)
                if _statement_load_count(later, target_name)
            ]
            if len(later_loads) != 1:
                continue
            use_idx = later_loads[0]
            use_statement = module.body[use_idx]
            intervening = module.body[idx + 1 : use_idx]
            if (
                not isinstance(use_statement, ast.Assign)
                or _statement_load_count(use_statement, target_name) != 1
                or any(
                    not isinstance(item, ast.Assign)
                    or len(item.targets) != 1
                    or not isinstance(item.targets[0], ast.Name)
                    or not isinstance(item.value, ast.Name)
                    for item in intervening
                )
                or any(
                    _statement_store_count(item, target_name)
                    or _statement_store_count(item, source_name)
                    for item in intervening
                )
            ):
                continue
            module.body[use_idx] = ast.fix_missing_locations(
                typing.cast(
                    "ast.stmt",
                    ReplayNameInliner(target_name, source_name).visit(use_statement),
                )
            )
            del module.body[idx]
            changed = True
            break
        else:
            break

    if not changed:
        return code
    return ast.unparse(ast.fix_missing_locations(module))


def _remove_noop_assignments(code: str) -> str:
    module = ast.parse(code, mode="exec")
    original_count = len(module.body)
    module.body = [
        stmt
        for stmt in module.body
        if not (
            isinstance(stmt, ast.Assign)
            and len(stmt.targets) == 1
            and isinstance(stmt.targets[0], ast.Name)
            and isinstance(stmt.value, ast.Name)
            and stmt.targets[0].id == stmt.value.id
        )
    ]
    if len(module.body) == original_count:
        return code
    return ast.unparse(ast.fix_missing_locations(module))


def _standalone_statement_span(
    code: str, statement: ast.stmt
) -> tuple[int, int] | None:
    """Return the byte span of a statement that occupies complete source lines."""
    encoded = code.encode()
    line_starts = [0]
    for line in encoded.splitlines(keepends=True):
        line_starts.append(line_starts[-1] + len(line))
    start = line_starts[statement.lineno - 1] + statement.col_offset
    end = line_starts[typing.cast("int", statement.end_lineno) - 1] + typing.cast(
        "int", statement.end_col_offset
    )
    line_start = line_starts[statement.lineno - 1]
    line_end = line_starts[typing.cast("int", statement.end_lineno)]
    if encoded[line_start:start].strip() or encoded[end:line_end].strip():
        return None
    return line_start, line_end


def _replace_statement_load_name(
    code: str,
    statement: ast.stmt,
    *,
    target_name: str,
    source_name: str,
) -> str:
    """Replace identifier loads in one statement without reformatting its source."""
    encoded = code.encode()
    line_starts = [0]
    for line in encoded.splitlines(keepends=True):
        line_starts.append(line_starts[-1] + len(line))
    spans = sorted(
        (
            line_starts[node.lineno - 1] + node.col_offset,
            line_starts[typing.cast("int", node.end_lineno) - 1]
            + typing.cast("int", node.end_col_offset),
        )
        for node in ast.walk(statement)
        if isinstance(node, ast.Name)
        and isinstance(node.ctx, ast.Load)
        and node.id == target_name
    )
    replacement = source_name.encode()
    for start, end in reversed(spans):
        encoded = encoded[:start] + replacement + encoded[end:]
    return encoded.decode()


def _replace_ast_names(
    code: str,
    module: ast.Module,
    replacements: Mapping[str, str],
) -> str:
    """Replace parsed name nodes without changing unrelated source formatting."""
    encoded = code.encode()
    source_lines = code.splitlines(keepends=True)
    line_starts = [0]
    for line in encoded.splitlines(keepends=True):
        line_starts.append(line_starts[-1] + len(line))
    spans = [
        (
            line_starts[node.lineno - 1] + node.col_offset,
            line_starts[typing.cast("int", node.end_lineno) - 1]
            + typing.cast("int", node.end_col_offset),
            replacements[node.id].encode(),
        )
        for node in ast.walk(module)
        if isinstance(node, ast.Name) and node.id in replacements
    ]
    tokens = iter(tokenize.generate_tokens(io.StringIO(code).readline))
    for token in tokens:
        if token.type != tokenize.NAME or token.string not in {"class", "def"}:
            continue
        for name_token in tokens:
            if name_token.type != tokenize.NAME:
                continue
            replacement = replacements.get(name_token.string)
            if replacement is not None:
                line = source_lines[name_token.start[0] - 1]
                name_start = line_starts[name_token.start[0] - 1] + len(
                    line[: name_token.start[1]].encode()
                )
                spans.append(
                    (
                        name_start,
                        name_start + len(name_token.string.encode()),
                        replacement.encode(),
                    )
                )
            break
    for statement in ast.walk(module):
        if not isinstance(statement, ast.Import | ast.ImportFrom):
            continue
        for alias in statement.names:
            if alias.name == "*":
                continue
            bound_name = alias.asname or (
                alias.name.partition(".")[0]
                if isinstance(statement, ast.Import)
                else alias.name
            )
            replacement = replacements.get(bound_name)
            if replacement is None:
                continue
            alias_end = line_starts[
                typing.cast("int", alias.end_lineno) - 1
            ] + typing.cast("int", alias.end_col_offset)
            if alias.asname is not None:
                spans.append(
                    (
                        alias_end - len(alias.asname.encode()),
                        alias_end,
                        replacement.encode(),
                    )
                )
            elif not isinstance(statement, ast.Import) or "." not in alias.name:
                spans.append((alias_end, alias_end, f" as {replacement}".encode()))
    for start, end, replacement in sorted(spans, reverse=True):
        encoded = encoded[:start] + replacement + encoded[end:]
    return encoded.decode()


def _replace_script_output_identifiers(
    codes: Sequence[str],
    *,
    previous_name: str,
    output_name: str,
) -> list[str]:
    """Rename one script output without changing earlier uses of the same name."""
    if previous_name == output_name:
        return list(codes)

    renamed: list[str] = []
    output_bound = False
    for code in codes:
        if output_bound:
            renamed.append(
                _replace_code_identifiers(code, {previous_name: output_name})
            )
            continue

        module = ast.parse(code, mode="exec")

        def is_simple_output_binding(statement: ast.stmt) -> bool:
            return (
                isinstance(statement, ast.Assign)
                and len(statement.targets) == 1
                and isinstance(statement.targets[0], ast.Name)
                and statement.targets[0].id == previous_name
            ) or (
                isinstance(statement, ast.AnnAssign)
                and isinstance(statement.target, ast.Name)
                and statement.target.id == previous_name
            )

        def binds_only_unaliased_dotted_import(statement: ast.stmt) -> bool:
            if not isinstance(statement, ast.Import):
                return False
            matching = [
                alias
                for alias in statement.names
                if alias.asname is None
                and "." in alias.name
                and alias.name.partition(".")[0] == previous_name
            ]
            return (
                bool(matching)
                and previous_name in _statement_scope_names(statement).stores
            )

        simple_binding_index = next(
            (
                index
                for index, statement in enumerate(module.body)
                if is_simple_output_binding(statement)
            ),
            None,
        )
        binding_statement = (
            module.body[simple_binding_index]
            if simple_binding_index is not None
            else None
        )
        if simple_binding_index is not None:
            earlier_binding = next(
                (
                    statement
                    for statement in module.body[:simple_binding_index]
                    if previous_name in _statement_scope_names(statement).stores
                    and not binds_only_unaliased_dotted_import(statement)
                ),
                None,
            )
            if earlier_binding is not None:
                binding_statement = earlier_binding
        if binding_statement is None:
            binding_statement = next(
                (
                    statement
                    for statement in module.body
                    if previous_name in _statement_scope_names(statement).stores
                ),
                None,
            )
        if binding_statement is None:
            renamed.append(code)
            continue

        output_bound = True
        target: ast.Name | None = None
        if (
            isinstance(binding_statement, ast.Assign)
            and len(binding_statement.targets) == 1
            and isinstance(binding_statement.targets[0], ast.Name)
            and binding_statement.targets[0].id == previous_name
        ):
            target = binding_statement.targets[0]
        elif (
            isinstance(binding_statement, ast.AnnAssign)
            and isinstance(binding_statement.target, ast.Name)
            and binding_statement.target.id == previous_name
        ):
            target = binding_statement.target

        statement_span = _standalone_statement_span(code, binding_statement)
        if target is None or statement_span is None:
            statement_start = statement_span[0] if statement_span is not None else 0
            encoded = code.encode()
            renamed.append(
                encoded[:statement_start].decode()
                + _replace_code_identifiers(
                    encoded[statement_start:].decode(),
                    {previous_name: output_name},
                )
            )
            continue

        encoded = code.encode()
        line_starts = [0]
        for line in encoded.splitlines(keepends=True):
            line_starts.append(line_starts[-1] + len(line))
        target_start = line_starts[target.lineno - 1] + target.col_offset
        target_end = line_starts[
            typing.cast("int", target.end_lineno) - 1
        ] + typing.cast("int", target.end_col_offset)
        statement_start, statement_end = statement_span
        statement = encoded[statement_start:statement_end]
        relative_start = target_start - statement_start
        relative_end = target_end - statement_start
        renamed_statement = (
            statement[:relative_start] + output_name.encode() + statement[relative_end:]
        ).decode()
        renamed_tail = _replace_code_identifiers(
            encoded[statement_end:].decode(), {previous_name: output_name}
        )
        renamed.append(
            encoded[:statement_start].decode() + renamed_statement + renamed_tail
        )
    return renamed


def _format_long_call_assignments(code: str, *, line_length: int = 88) -> str:
    """Wrap top-level call assignments made too long by semantic renaming."""
    module = ast.parse(code, mode="exec")
    encoded = code.encode()
    replacements: list[tuple[int, int, bytes]] = []
    for statement in module.body:
        if (
            not isinstance(statement, ast.Assign)
            or len(statement.targets) != 1
            or not isinstance(statement.targets[0], ast.Name)
            or not isinstance(statement.value, ast.Call)
        ):
            continue
        statement_code = typing.cast("str", ast.get_source_segment(code, statement))
        expression_code = typing.cast(
            "str", ast.get_source_segment(code, statement.value)
        )
        span = _standalone_statement_span(code, statement)
        if span is None or max(map(len, statement_code.splitlines())) <= line_length:
            continue
        formatted = _assignment_code(
            statement.targets[0].id,
            expression_code,
            line_length=line_length,
        )
        start, end = span
        suffix = b"\n" if encoded[start:end].endswith(b"\n") else b""
        replacements.append((start, end, formatted.encode() + suffix))
    for start, end, replacement in reversed(replacements):
        encoded = encoded[:start] + replacement + encoded[end:]
    return encoded.decode()


def _inline_standalone_alias(
    code: str,
    alias_statement: ast.stmt,
    use_statement: ast.stmt,
    *,
    target_name: str,
    source_name: str,
) -> str | None:
    """Inline one standalone alias without changing surrounding formatting."""
    alias_span = _standalone_statement_span(code, alias_statement)
    if alias_span is None:
        return None
    code = _replace_statement_load_name(
        code,
        use_statement,
        target_name=target_name,
        source_name=source_name,
    )
    alias_start, alias_end = alias_span
    encoded = code.encode()
    return (encoded[:alias_start] + encoded[alias_end:]).decode().strip("\n")


def _inline_simple_name_aliases(
    code: str, *, protected_names: set[str] | None = None
) -> str:
    module = ast.parse(code, mode="exec")
    if _code_has_scoped_definition(code):
        return code

    protected_names = set() if protected_names is None else protected_names

    class SimpleAliasInliner(ast.NodeTransformer):
        def __init__(self, target_name: str, source_name: str) -> None:
            self.target_name = target_name
            self.source_name = source_name

        def visit_Name(self, node: ast.Name) -> ast.Name:
            if node.id == self.target_name and isinstance(node.ctx, ast.Load):
                return ast.copy_location(
                    ast.Name(self.source_name, ctx=ast.Load()),
                    node,
                )
            return node

    def receiver_root_name(node: ast.AST) -> str | None:
        if isinstance(node, ast.Name):
            return node.id
        if isinstance(node, ast.Call):
            return receiver_root_name(node.func)
        if isinstance(node, ast.Attribute | ast.Subscript):
            return receiver_root_name(node.value)
        return None

    def inline_load_count(stmt: ast.stmt, target_name: str) -> int:
        if not isinstance(stmt, ast.Assign):
            return 0
        load_count = _statement_load_count(stmt, target_name)
        if receiver_root_name(stmt.value) == target_name:
            return load_count
        first_value = stmt.value
        while isinstance(first_value, ast.BinOp | ast.UnaryOp):
            first_value = (
                first_value.left
                if isinstance(first_value, ast.BinOp)
                else first_value.operand
            )
        if (
            load_count == 1
            and isinstance(first_value, ast.Call)
            and isinstance(first_value.func, ast.Attribute)
            and isinstance(first_value.func.value, ast.Name)
            and first_value.func.value.id in _REPLAY_FRAMEWORK_IMPORTS
            and first_value.args
            and isinstance(first_value.args[0], ast.Name)
            and first_value.args[0].id == target_name
        ):
            return load_count
        return 0

    def statement_rebinds_name(stmt: ast.stmt, name: str) -> bool:
        return bool(_statement_store_count(stmt, name)) or (
            name in _statement_scope_names(stmt).stores
        )

    while True:
        for idx, stmt in enumerate(module.body[:-1]):
            if not isinstance(stmt, ast.Assign) or len(stmt.targets) != 1:
                continue
            target = stmt.targets[0]
            if not isinstance(target, ast.Name) or not isinstance(stmt.value, ast.Name):
                continue
            target_name = target.id
            source_name = stmt.value.id
            if target_name == source_name or target_name in protected_names:
                continue

            later_statements = module.body[idx + 1 :]
            if target_name in _incoming_binding_names(later_statements):
                continue
            load_indices = [
                later_idx
                for later_idx, later_stmt in enumerate(
                    later_statements,
                    start=idx + 1,
                )
                if _statement_load_count(later_stmt, target_name)
            ]
            if len(load_indices) == 1:
                use_idx = load_indices[0]
                preceding = module.body[idx + 1 : use_idx]
                use_statement = module.body[use_idx]
                use_has_prior_call = (
                    isinstance(use_statement, ast.Assign)
                    and inline_load_count(use_statement, target_name)
                    != _statement_load_count(use_statement, target_name)
                    and any(
                        isinstance(node, ast.Call)
                        for node in ast.walk(use_statement.value)
                    )
                )
                if (
                    not use_has_prior_call
                    and not statement_rebinds_name(use_statement, target_name)
                    and not any(
                        statement_rebinds_name(item, target_name)
                        or statement_rebinds_name(item, source_name)
                        for item in preceding
                    )
                ):
                    inlined_code = _inline_standalone_alias(
                        code,
                        stmt,
                        use_statement,
                        target_name=target_name,
                        source_name=source_name,
                    )
                    if inlined_code is not None:
                        code = inlined_code
                        module = ast.parse(code, mode="exec")
                    else:
                        inliner = SimpleAliasInliner(target_name, source_name)
                        cloned = ast.parse(
                            ast.unparse(module.body[use_idx]), mode="exec"
                        ).body[0]
                        module.body[use_idx] = ast.fix_missing_locations(
                            typing.cast("ast.stmt", inliner.visit(cloned))
                        )
                        del module.body[idx]
                        code = ast.unparse(ast.fix_missing_locations(module))
                        module = ast.parse(code, mode="exec")
                    break

            next_statement = module.body[idx + 1]
            if (
                statement_rebinds_name(next_statement, source_name)
                or not isinstance(next_statement, ast.Assign)
                or len(next_statement.targets) != 1
                or not isinstance(next_statement.targets[0], ast.Name)
                or next_statement.targets[0].id != target_name
                or not _statement_load_count(next_statement, target_name)
                or _statement_load_count(next_statement, target_name)
                != inline_load_count(next_statement, target_name)
            ):
                continue

            inlined_code = _inline_standalone_alias(
                code,
                stmt,
                next_statement,
                target_name=target_name,
                source_name=source_name,
            )
            if inlined_code is not None:
                code = inlined_code
                module = ast.parse(code, mode="exec")
                break

            inliner = SimpleAliasInliner(target_name, source_name)
            cloned = ast.parse(ast.unparse(next_statement), mode="exec").body[0]
            module.body[idx + 1] = ast.fix_missing_locations(
                typing.cast("ast.stmt", inliner.visit(cloned))
            )
            del module.body[idx]
            code = ast.unparse(ast.fix_missing_locations(module))
            module = ast.parse(code, mode="exec")
            break
        else:
            break

    return code


def _compact_replay_temp_names(code: str) -> str:
    module = ast.parse(code, mode="exec")

    replacements: dict[str, str] = {}
    used_names = {
        node.id
        for node in ast.walk(module)
        if isinstance(node, ast.Name) and not node.id.startswith(_REPLAY_TEMP_PREFIX)
    }

    def compact_name(name: str) -> str:
        if not name.startswith(_REPLAY_TEMP_PREFIX):
            return name
        if name in replacements:
            return replacements[name]
        index = len(replacements)
        while True:
            candidate = f"{_REPLAY_TEMP_PREFIX}{index}"
            index += 1
            if candidate not in used_names and candidate not in replacements.values():
                replacements[name] = candidate
                return candidate

    for node in ast.walk(module):
        if isinstance(node, ast.Name):
            compact_name(node.id)
    if not replacements or all(key == value for key, value in replacements.items()):
        return code

    renamed = _replace_ast_names(code, module, replacements)
    return _format_long_call_assignments(renamed)


def _code_has_scoped_definition(code: str) -> bool:
    module = ast.parse(code, mode="exec")
    return any(
        isinstance(
            node, (ast.AsyncFunctionDef, ast.ClassDef, ast.FunctionDef, ast.Lambda)
        )
        for node in ast.walk(module)
    )


def _is_receiver_assignment_chain(codes: Sequence[str], active_name: str) -> bool:
    """Return whether code chunks are a side-effect-free receiver transform chain."""

    def receiver_root_name(node: ast.AST) -> str | None:
        if isinstance(node, ast.Name):
            return node.id
        if isinstance(node, ast.Call):
            return receiver_root_name(node.func)
        if isinstance(node, ast.Attribute | ast.Subscript):
            return receiver_root_name(node.value)
        return None

    if len(codes) < 2:
        return False
    for index, code in enumerate(codes):
        module = ast.parse(code, mode="exec")
        if len(module.body) != 1 or not isinstance(module.body[0], ast.Assign):
            return False
        statement = module.body[0]
        if (
            len(statement.targets) != 1
            or not isinstance(statement.targets[0], ast.Name)
            or statement.targets[0].id != active_name
        ):
            return False
        if index and (
            receiver_root_name(statement.value) != active_name
            or _statement_load_count(statement, active_name) != 1
        ):
            return False
    return True


def _remove_unused_generated_copies(code: str, names: set[str]) -> str:
    if not names:
        return code
    module = ast.parse(code, mode="exec")
    retained: list[ast.stmt] = []
    changed = False
    for index, statement in enumerate(module.body):
        target_name = (
            statement.targets[0].id
            if isinstance(statement, ast.Assign)
            and len(statement.targets) == 1
            and isinstance(statement.targets[0], ast.Name)
            else None
        )
        if target_name not in names:
            retained.append(statement)
            continue
        later_code = ast.unparse(
            ast.Module(body=module.body[index + 1 :], type_ignores=[])
        )
        if _code_uses_name(later_code, target_name) or target_name in (
            _incoming_binding_names(module.body[index + 1 :])
        ):
            retained.append(statement)
            continue
        changed = True
    if not changed:
        return code
    module.body = retained
    return ast.unparse(ast.fix_missing_locations(module))


def _cleanup_emitted_replay_code(
    code: str,
    *,
    generated_copy_names: set[str],
    protected_names: set[str] | None = None,
    compact_temporaries: bool = True,
    code_analyzer: _CodeAnalyzer | None = None,
) -> str:
    """Simplify replay code while optionally preserving graph-owned temp names.

    Display emission preserves the original temporary identifiers until semantic
    renaming can associate each surviving binding with the graph node that owns it.
    """
    # The emitter has validated every complete chunk before optimization.
    code = _remove_noop_assignments(code)
    analysis = _parse_replay_code(code, analyzer=code_analyzer)
    if analysis.opaque:
        return code
    code = _inline_simple_name_aliases(code, protected_names=protected_names)
    code = _inline_adjacent_replay_assignments(
        code, deletions=analysis.deletions, protected_names=protected_names
    )
    code = _inline_single_use_replay_names(code, protected_names=protected_names)
    code = _inline_adjacent_replay_assignments(
        code, deletions=analysis.deletions, protected_names=protected_names
    )
    code = _remove_noop_assignments(code)
    code = _remove_unused_generated_copies(code, generated_copy_names)
    if compact_temporaries:
        return _compact_replay_temp_names(code)
    return code


def _leading_top_level_imports(code: str) -> tuple[list[tuple[str, str]], str]:
    module = ast.parse(code, mode="exec")

    lines = code.splitlines()
    imports: list[tuple[str, str]] = []
    removed_lines: set[int] = set()
    for statement in module.body:
        if not isinstance(statement, ast.Import | ast.ImportFrom):
            break
        start_index = statement.lineno - 1
        end_index = typing.cast("int", statement.end_lineno) - 1
        if (
            lines[start_index][: statement.col_offset].strip()
            or lines[end_index][typing.cast("int", statement.end_col_offset) :].strip()
        ):
            break
        source = "\n".join(lines[start_index : end_index + 1]).strip()
        imports.append((ast.unparse(statement), source))
        removed_lines.update(range(start_index, end_index + 1))

    if not imports:
        return [], code
    body = "\n".join(
        line for index, line in enumerate(lines) if index not in removed_lines
    ).strip("\n")
    return imports, body


def _split_module_prologue(code: str) -> tuple[str, str]:
    """Split off a leading module docstring and its future imports.

    Generated support definitions must follow both constructs: moving a definition
    ahead of the docstring changes ``__doc__``, while moving it ahead of a future
    import makes otherwise valid replay code fail to compile.
    """
    module = ast.parse(code, mode="exec")
    if not module.body:
        return "", code

    statement_index = 0
    prologue_end: ast.stmt | None = None
    first_statement = module.body[0]
    if (
        isinstance(first_statement, ast.Expr)
        and isinstance(first_statement.value, ast.Constant)
        and isinstance(first_statement.value.value, str)
    ):
        prologue_end = first_statement
        statement_index = 1

    while statement_index < len(module.body):
        statement = module.body[statement_index]
        if not (
            isinstance(statement, ast.ImportFrom) and statement.module == "__future__"
        ):
            break
        prologue_end = statement
        statement_index += 1

    if prologue_end is None:
        return "", code

    encoded = code.encode()
    line_starts = [0]
    for line in encoded.splitlines(keepends=True):
        line_starts.append(line_starts[-1] + len(line))
    split_at = line_starts[
        typing.cast("int", prologue_end.end_lineno) - 1
    ] + typing.cast("int", prologue_end.end_col_offset)

    line_end = line_starts[typing.cast("int", prologue_end.end_lineno)]
    line_suffix = encoded[split_at:line_end]
    if not line_suffix.strip() or line_suffix.lstrip().startswith(b"#"):
        split_at = line_end

    prologue = encoded[:split_at].decode().strip("\n")
    body = encoded[split_at:].decode().lstrip(" \t")
    if body.startswith(";"):
        body = body[1:].lstrip(" \t")
    return prologue, body.strip("\n")


def _partition_module_prologue(code: str) -> tuple[str | None, str, str]:
    """Separate one chunk's docstring, future imports, and executable body.

    Each replay chunk is valid as an independent module. The combined replay module
    can keep only one module docstring, but every future import must precede generated
    extension setup and support definitions.
    """
    prologue, body = _split_module_prologue(code)
    if not prologue:
        return None, "", code

    module = ast.parse(prologue, mode="exec")
    first_statement = module.body[0]
    has_docstring = (
        isinstance(first_statement, ast.Expr)
        and isinstance(first_statement.value, ast.Constant)
        and isinstance(first_statement.value.value, str)
    )
    first_future = next(
        (
            statement
            for statement in module.body
            if isinstance(statement, ast.ImportFrom)
            and statement.module == "__future__"
        ),
        None,
    )
    if first_future is None:
        return (prologue if has_docstring else None), "", body
    if not has_docstring:
        return None, prologue, body

    encoded = prologue.encode()
    line_starts = [0]
    for line in encoded.splitlines(keepends=True):
        line_starts.append(line_starts[-1] + len(line))
    future_start = line_starts[first_future.lineno - 1] + first_future.col_offset
    prefix = encoded[:future_start].decode().rstrip("\n")
    future_imports = encoded[future_start:].decode().strip("\n")
    return prefix, future_imports, body


def _import_binding_targets(code: str) -> dict[str, str] | None:
    """Return names bound by one import and their canonical targets.

    Star imports cannot be reasoned about locally, so callers must leave them in place.
    """
    statement = ast.parse(code, mode="exec").body[0]
    if isinstance(statement, ast.Import):
        targets: dict[str, str] = {}
        for alias in statement.names:
            if alias.asname is None:
                name = alias.name.partition(".")[0]
                target = f"module:{name}"
            else:
                name = alias.asname
                target = f"module:{alias.name}"
            if name in targets and targets[name] != target:
                return None
            targets[name] = target
        return targets
    statement = typing.cast("ast.ImportFrom", statement)
    if statement.module == "__future__":
        return {}
    targets = {}
    module = "." * statement.level + (statement.module or "")
    for alias in statement.names:
        if alias.name == "*":
            return None
        name = alias.asname or alias.name
        target = f"from:{module}:{alias.name}"
        if name in targets and targets[name] != target:
            return None
        targets[name] = target
    return targets


def _emission_chunk_names(code: str) -> _CurrentScopeNames:
    """Return module-scope names with mutation roots treated as stores."""
    module = ast.parse(code, mode="exec")

    class EmissionScopeNames(_CurrentScopeNames):
        def _visit_mutation(self, node: ast.Attribute | ast.Subscript) -> None:
            root = node.value
            while isinstance(root, ast.Attribute | ast.Subscript):
                root = root.value
            if isinstance(node.ctx, ast.Store | ast.Del) and isinstance(root, ast.Name):
                self.stores.add(root.id)
            self.generic_visit(node)

        visit_Attribute = _visit_mutation
        visit_Subscript = _visit_mutation

        def visit_Import(self, node: ast.Import) -> None:
            self._visit_import(node)

        def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
            self._visit_import(node)

        def _visit_import(self, node: ast.Import | ast.ImportFrom) -> None:
            bindings = _import_binding_targets(ast.unparse(node))
            if bindings is None:
                self.stores.add("*")
                return
            for name, target in bindings.items():
                if target not in _REPLAY_CANONICAL_IMPORT_TARGETS.get(name, ()):
                    self.stores.add(name)

    names = EmissionScopeNames()
    names.visit(module)
    for dependencies in _script_function_dependencies(code).values():
        names.loads.update(dependencies)
    return names


def _code_name_accesses(
    code: str, *, analysis: _CodeAnalysis | None = None
) -> tuple[set[str], set[str]]:
    """Return conservatively accessed and rebound names in a code chunk."""
    try:
        module = (
            analysis.module if analysis is not None else ast.parse(code, mode="exec")
        )
    except SyntaxError:
        # Invalid generated code is diagnosed by the normal replay-code path. Treat it
        # as opaque so import grouping cannot make its behavior less predictable.
        return {"*"}, {"*"}

    accessed: set[str] = set()
    rebound: set[str] = set()
    for node in ast.walk(module):
        if isinstance(node, ast.Name):
            accessed.add(node.id)
            if isinstance(node.ctx, ast.Store | ast.Del):
                rebound.add(node.id)
        elif isinstance(node, ast.arg):
            accessed.add(node.arg)
            rebound.add(node.arg)
        elif isinstance(node, ast.AsyncFunctionDef | ast.ClassDef | ast.FunctionDef):
            accessed.add(node.name)
            rebound.add(node.name)
        elif isinstance(node, ast.Import | ast.ImportFrom):
            bindings = _import_binding_targets(ast.unparse(node))
            if bindings is None:
                accessed.add("*")
                rebound.add("*")
            else:
                accessed.update(bindings)
                rebound.update(bindings)
        elif isinstance(node, ast.ExceptHandler | ast.MatchAs | ast.MatchStar):
            if node.name is not None:
                accessed.add(node.name)
                rebound.add(node.name)
        elif isinstance(node, ast.MatchMapping) and node.rest is not None:
            accessed.add(node.rest)
            rebound.add(node.rest)
    return accessed, rebound


def _is_future_import(code: str) -> bool:
    statement = ast.parse(code, mode="exec").body[0]
    return isinstance(statement, ast.ImportFrom) and statement.module == "__future__"


def _group_framework_imports(chunks: Sequence[tuple[str, bool]]) -> str:
    """Group canonical framework imports without changing Python name resolution.

    Framework code producers should use one canonical import target for each alias. If
    independently generated chunks violate that invariant, keep the imports beside the
    code that uses them instead of silently changing the program by hoisting them.
    """
    parsed_chunks: list[tuple[str, bool, list[tuple[str, str]], str]] = []
    targets_by_name: dict[str, set[str]] = {}
    for code, group_imports in chunks:
        observed_imports, observed_body = _leading_top_level_imports(code)
        leading_imports = observed_imports if group_imports else []
        import_body = observed_body if group_imports else code
        parsed_chunks.append((code, group_imports, leading_imports, import_body))
        for canonical, _source in observed_imports:
            bindings = _import_binding_targets(canonical)
            if bindings is None:
                continue
            for name, target in bindings.items():
                targets_by_name.setdefault(name, set()).add(target)
    conflicting_names = {
        name for name, targets in targets_by_name.items() if len(targets) > 1
    }

    future_imports: list[str] = []
    imports: list[str] = []
    import_codes: set[str] = set()
    hoisted_bindings: dict[str, str] = {}
    seen_accesses: set[str] = set()
    seen_rebindings: set[str] = set()
    body: list[str] = []
    for original_code, group_imports, leading_imports, import_body in parsed_chunks:
        code = original_code
        if group_imports and leading_imports:
            regular_imports = [
                item for item in leading_imports if not _is_future_import(item[0])
            ]
            future_items = [
                item for item in leading_imports if _is_future_import(item[0])
            ]
            for canonical, source in future_items:
                if canonical not in import_codes:
                    import_codes.add(canonical)
                    future_imports.append(source)

            regular_bindings: dict[str, str] = {}
            safe_to_hoist = True
            for canonical, _source in regular_imports:
                bindings = _import_binding_targets(canonical)
                if bindings is None:
                    safe_to_hoist = False
                    break
                for name, target in bindings.items():
                    existing_target = hoisted_bindings.get(name)
                    if (
                        name in conflicting_names
                        or "*" in seen_accesses
                        or (existing_target is None and name in seen_accesses)
                        or (
                            existing_target is not None
                            and (existing_target != target or name in seen_rebindings)
                        )
                    ):
                        safe_to_hoist = False
                        break
                    regular_bindings[name] = target
                if not safe_to_hoist:
                    break

            if safe_to_hoist:
                code = import_body
                hoisted_bindings.update(regular_bindings)
                for canonical, source in regular_imports:
                    if canonical in import_codes:
                        continue
                    import_codes.add(canonical)
                    imports.append(source)
            elif future_items:
                # Future imports must remain at the beginning of the combined module;
                # retain every ordinary import next to its original body.
                code = "\n".join(
                    (*[source for _canonical, source in regular_imports], import_body)
                ).strip("\n")
        if code.strip():
            body.append(code)
        accesses, rebindings = _code_name_accesses(code)
        seen_accesses.update(accesses)
        seen_rebindings.update(rebindings)
    return "\n".join((*future_imports, *imports, *body))


def _rename_display_replay_temps(
    graph: ReplayGraph,
    names: Mapping[str, str],
    code: str,
) -> str:
    """Replace surviving graph temporaries with collision-safe semantic names."""
    if not graph.display or _REPLAY_TEMP_PREFIX not in code:
        return code

    module = ast.parse(code, mode="exec")
    surviving_temps = {
        node.id
        for node in ast.walk(module)
        if isinstance(node, ast.Name) and node.id.startswith(_REPLAY_TEMP_PREFIX)
    }
    if not surviving_temps:
        return code

    accessed, rebound = _code_name_accesses(code)
    used_names = {
        name
        for name in graph.reserved_names | accessed | rebound
        if not name.startswith(_REPLAY_TEMP_PREFIX)
    }
    replacements: dict[str, str] = {}
    for node in graph.nodes:
        temporary_name = names.get(node.key)
        if temporary_name not in surviving_temps or temporary_name in replacements:
            continue
        if node.kind == "file_load":
            base_name = "loaded_data"
        elif node.kind == "source_view":
            base_name = "source_data"
        elif node.kind == "operation":
            preferred_output_method = getattr(
                node.payload["operation"],
                "preferred_replay_output_name",
                None,
            )
            preferred_output = (
                preferred_output_method() if callable(preferred_output_method) else None
            )
            base_name = preferred_output or "processed_data"
        else:
            base_name = "script_result"

        candidate = base_name
        suffix = 2
        while candidate in used_names:
            candidate = f"{base_name}_{suffix}"
            suffix += 1
        replacements[temporary_name] = candidate
        used_names.add(candidate)

    renamed = _replace_ast_names(code, module, replacements)
    return _format_long_call_assignments(renamed)


def _extension_script_references(
    graph: ReplayGraph, *, preserve_versions: bool
) -> dict[str, tuple[pathlib.Path, str | None, str | None]]:
    """Resolve script paths, direct function names and required versions.

    A recorded interpreter context uses the public runner. Only direct calls
    need a function binding and a script import in the notebook.
    """
    from erlab._provenance._operations._extension import ExtensionRoutineOperation
    from erlab.extensions import ExtensionNotFoundError
    from erlab.extensions._api import _resolve_registered_script_capability

    references: dict[str, tuple[pathlib.Path, str | None, str | None]] = {}
    for node in graph.nodes:
        capability_kind: typing.Literal["routine", "loader"]
        if _is_extension_loader_node(node):
            replay_call = node.payload["load_source"].replay_call
            script_name = replay_call.target
            capability_kind = "loader"
            capability_id = replay_call.capability_id
            recorded_hash = replay_call.source_hash
            isolated = replay_call.execution is not None
        elif node.kind == "operation" and isinstance(
            node.payload.get("operation"), ExtensionRoutineOperation
        ):
            operation = typing.cast(
                "ExtensionRoutineOperation", node.payload["operation"]
            )
            script_name = operation.script_name
            capability_kind = "routine"
            capability_id = operation.routine_id
            recorded_hash = operation.source_hash
            isolated = operation.execution_options is not None
        else:
            continue
        try:
            reference = _resolve_registered_script_capability(
                script_name,
                capability_kind,
                typing.cast("str", capability_id),
            )
        except ExtensionNotFoundError as exc:
            raise ReplayGraphError(
                "Extension call does not have a registered local script"
            ) from exc
        exact_source = preserve_versions or isolated
        if exact_source and recorded_hash != reference.source_hash:
            raise ReplayGraphError(
                f"Recorded version of extension {script_name!r} is unavailable"
            )
        references[node.key] = (
            pathlib.Path(reference.registered_path).expanduser().resolve(),
            None if isolated else reference.descriptor.function_name,
            recorded_hash if exact_source else None,
        )
    return references


def _binding_assignments_code(assignments: Sequence[tuple[str, str]]) -> str:
    """Publish bindings from one namespace without replacing another input early."""
    source_names = [_code_name_accesses(value)[0] for _target, value in assignments]
    parallel = any(
        target in reads
        for index, (target, _value) in enumerate(assignments)
        for other_index, reads in enumerate(source_names)
        if index != other_index
    )
    if parallel:
        return (
            f"{', '.join(target for target, _value in assignments)} = "
            f"{', '.join(value for _target, value in assignments)}"
        )
    return "\n".join(f"{target} = {value}" for target, value in assignments)


def _module_future_imports(
    code: str, *, code_analyzer: _CodeAnalyzer
) -> frozenset[str]:
    """Record active future features before one source module is split or simplified."""
    module = _parse_replay_code(code, analyzer=code_analyzer).module
    features: set[str] = set()
    for statement in module.body:
        if not (
            isinstance(statement, ast.ImportFrom) and statement.module == "__future__"
        ):
            continue
        for alias in statement.names:
            feature = getattr(__future__, alias.name)
            mandatory = feature.getMandatoryRelease()
            if mandatory is None or mandatory > sys.version_info:
                features.add(alias.name)
    return frozenset(features)


def _validate_module_future_imports(modules: Sequence[frozenset[str]]) -> None:
    """Reject source modules that require different module-wide compiler flags."""
    if not modules:
        return
    first = modules[0]
    differences: set[str] = set().union(*(first ^ features for features in modules[1:]))
    if differences:
        raise ReplayGraphError(
            "Cannot combine Python modules with incompatible future imports: "
            + ", ".join(sorted(differences))
        )


def _partition_emission_prologues(
    chunks: Sequence[tuple[str, bool]],
) -> tuple[str, list[tuple[str, bool]]]:
    """Keep module declarations before the ordered notebook statements."""
    module_docstring: str | None = None
    future_prologues: list[str] = []
    bodies = list(chunks)
    for index, (chunk, group_imports) in enumerate(chunks):
        docstring, chunk_future_imports, body = _partition_module_prologue(chunk)
        if docstring is not None:
            if module_docstring is None:
                module_docstring = docstring
            else:
                body = "\n".join(part for part in (docstring, body) if part)
        if chunk_future_imports:
            future_prologues.append(chunk_future_imports)
        bodies[index] = (body, group_imports)

    future_import_code = _group_framework_imports(
        tuple((future_prologue, True) for future_prologue in future_prologues)
    )
    module_prologue = "\n".join(
        part for part in (module_docstring, future_import_code) if part
    )
    return module_prologue, bodies


def emit_replay_code(
    graph: ReplayGraph,
    *,
    output_name: str | None = None,
    include_all_aliases: bool = False,
    input_name_overrides: Mapping[str, str] | None = None,
    include_framework_imports: bool = False,
    publish_output: bool = False,
    required_public_bindings: Collection[str] = (),
    code_analyzer: _CodeAnalyzer | None = None,
    preserve_extension_versions: bool = False,
) -> str:
    from erlab._provenance._operations._extension import ExtensionRoutineOperation

    code_analyzer = code_analyzer or _CodeAnalyzer()
    _validate_module_future_imports(graph.source_module_futures)
    input_name_overrides = dict(input_name_overrides or {})
    required_input_keys = set(graph.required_input_keys())
    if unknown_keys := input_name_overrides.keys() - required_input_keys:
        raise ReplayGraphError(
            f"Replay input override references unknown key {min(unknown_keys)!r}"
        )
    for input_name in input_name_overrides.values():
        if not input_name.isidentifier() or keyword.iskeyword(input_name):
            raise ReplayGraphError(
                f"Replay input name {input_name!r} is not a valid Python identifier"
            )
    if len(set(input_name_overrides.values())) != len(input_name_overrides):
        raise ReplayGraphError("Replay input overrides must use distinct names")
    names = _node_names(
        graph,
        output_name=output_name,
        input_name_overrides=input_name_overrides,
    )
    node_by_key = {node.key: node for node in graph.nodes}
    extension_references = _extension_script_references(
        graph, preserve_versions=preserve_extension_versions
    )
    protected_graph = any(node.kind == "external_input" for node in graph.nodes)
    copied_script_bindings = _copied_script_bindings(graph)
    aliases = list(graph.aliases) if include_all_aliases else []
    if output_name is not None:
        output_key = typing.cast("str", graph.output_key)
        output_alias = (output_name, output_key)
        output_node = node_by_key[output_key]
        omit_mutating_display_alias = (
            graph.display
            and output_node.kind == "operation"
            and bool(
                getattr(
                    output_node.payload["operation"],
                    "statement_mutates_input",
                    False,
                )
            )
        )
        if (
            publish_output or not omit_mutating_display_alias
        ) and output_alias not in aliases:
            aliases = [*aliases, output_alias]
    remaining_uses: Counter[str] = Counter()
    for replay_node in graph.nodes:
        if replay_node.kind in {"operation", "script", "watched_input"}:
            remaining_uses.update(
                _emitted_node_key(graph, node_by_key, key)
                for key in replay_node.parents
            )
    remaining_uses.update(
        _emitted_node_key(graph, node_by_key, key) for _name, key in aliases
    )
    owned_names = {
        names[node.key]: node.key
        for node in graph.nodes
        if node.kind == "external_input"
    }
    chunks: list[tuple[str, bool]] = []
    chunk_external_names: list[tuple[str, ...]] = []
    chunk_implicit_imports: list[bool] = []
    extension_setup_chunks: list[tuple[str, bool]] = []
    materialized_aliases: dict[str, str] = {}
    generated_copy_names: set[str] = set()
    materialized_binding_names = set(names.values())
    reserved_binding_names: set[str] = set()
    required_public_bindings = set(required_public_bindings)
    for replay_node in graph.nodes:
        node_codes = [
            replay_node.payload.get(field)
            for field in ("code", "load_code")
            if not (_is_extension_loader_node(replay_node) and field == "load_code")
        ]
        node_codes.extend(replay_node.payload.get("codes", ()))
        for code in node_codes:
            if not isinstance(code, str):
                continue
            analysis = _parse_replay_code(
                code,
                kind="Script" if replay_node.kind == "script" else "Generated",
                analyzer=code_analyzer,
            )
            accesses, rebindings = _code_name_accesses(code, analysis=analysis)
            reserved_binding_names.update(accesses | rebindings)
            required_public_bindings.update(analysis.deferred_reads)
    extension_binding_names = {
        *graph.reserved_names,
        *reserved_binding_names,
        *names.values(),
        *_REPLAY_ALIASES,
        "erlab",
        "load_script",
        "np",
        "numpy",
        "pathlib",
        "xr",
        "xarray",
    }
    external_load_script_name: str | None = None
    if "load_script" in graph.external_names and any(
        function is not None for _, function, _ in extension_references.values()
    ):
        external_load_script_name = "input_data"
        suffix = 2
        while external_load_script_name in extension_binding_names:
            external_load_script_name = f"input_data_{suffix}"
            suffix += 1
        extension_binding_names.add(external_load_script_name)
    extension_script_bindings: dict[tuple[pathlib.Path, str | None], str] = {}
    for source_path, function_name, source_hash in extension_references.values():
        if (
            function_name is None
            or (source_path, source_hash) in extension_script_bindings
        ):
            continue
        module_base = re.sub(r"\W", "_", source_path.stem)
        if not module_base.isidentifier() or keyword.iskeyword(module_base):
            module_base = "extension_script"
        module_name = module_base
        suffix = 2
        while module_name in extension_binding_names:
            module_name = f"{module_base}_{suffix}"
            suffix += 1
        extension_binding_names.add(module_name)
        extension_script_bindings[source_path, source_hash] = module_name
    active_setup_key: str | None = None

    def append_code(
        code: str,
        *,
        allowed_accesses: Collection[str] | None = None,
        group_imports: bool = False,
        external_names: tuple[str, ...] = (),
        uses_implicit_framework_imports: bool = True,
    ) -> None:
        if protected_graph:
            try:
                scope_names = _emission_chunk_names(code)
            except SyntaxError as exc:
                raise ReplayGraphError(
                    "Generated replay code is not valid Python"
                ) from exc
            stores = scope_names.stores
            if "*" in stores:
                raise ReplayGraphError(
                    "Generated multi-input code contains an opaque namespace import"
                )
            if collision := sorted(stores & _REPLAY_PROTECTED_NAMES):
                raise ReplayGraphError(
                    "Generated multi-input code would overwrite replay global "
                    f"{collision[0]!r}"
                )
            if allowed_accesses is not None:
                live_names = {
                    name
                    for name, owner_key in owned_names.items()
                    if remaining_uses[owner_key]
                }
                if collision := sorted(
                    scope_names.loads & live_names - set(allowed_accesses)
                ):
                    raise ReplayGraphError(
                        "Generated multi-input code would access unrelated "
                        f"provenance name {collision[0]!r}"
                    )
            for store_name in stores:
                owner_key = owned_names.get(store_name)
                if owner_key is None:
                    continue
                if remaining_uses[owner_key]:
                    raise ReplayGraphError(
                        "Generated multi-input code would overwrite unrelated "
                        f"provenance name {store_name!r}"
                    )
                owned_names.pop(store_name)
        chunks.append((code, graph.display and group_imports))
        chunk_external_names.append(external_names)
        chunk_implicit_imports.append(uses_implicit_framework_imports)

    def consume(keys: Collection[str]) -> None:
        for key in keys:
            remaining_uses[_emitted_node_key(graph, node_by_key, key)] -= 1

    if extension_script_bindings:
        if external_load_script_name is not None:
            extension_setup_chunks.append(
                (f"{external_load_script_name} = load_script", False)
            )
        extension_setup_chunks.append(
            ("from erlab.extensions import load_script", graph.display)
        )
        for (
            source_path,
            source_hash,
        ), module_name in extension_script_bindings.items():
            version_arg = (
                "" if source_hash is None else f", expected_source_hash={source_hash!r}"
            )
            extension_setup_chunks.append(
                (
                    f"{module_name} = load_script({str(source_path)!r}{version_arg})",
                    False,
                )
            )

    def copied_binding_name(input_name: str) -> str:
        if input_name not in materialized_binding_names:
            materialized_binding_names.add(input_name)
            return input_name
        suffix = 2
        while True:
            candidate = f"{input_name}_{suffix}"
            if (
                candidate not in materialized_binding_names
                and candidate not in reserved_binding_names
            ):
                materialized_binding_names.add(candidate)
                return candidate
            suffix += 1

    versioned_files = set()
    for node in graph.nodes:
        if node.kind == "setup":
            continue
        if node.kind == "relay":
            continue
        name = names[node.key]
        if node.kind == "file_load":
            if (backing := node.payload.get("backing")) is not None:
                # A name prompt can run the event loop after compilation.
                try:
                    backing.verify()
                except OSError as exc:
                    raise ReplayGraphError(str(exc)) from exc
                versioned_files.add(name)
            if _is_extension_loader_node(node):
                from erlab._provenance._files import _extension_loader_load_code

                script_path, function_name, source_hash = extension_references[node.key]
                code = _extension_loader_load_code(
                    node.payload["load_source"],
                    assign=name,
                    script_path=script_path,
                    function_name=function_name,
                    module_name=extension_script_bindings.get(
                        (script_path, source_hash)
                    ),
                    backing=node.payload.get("backing"),
                )
                if code is None:
                    raise ReplayGraphError("Cannot copy this file selection")
                append_code(code, group_imports=True)
                continue
            active_name = typing.cast("str", node.payload["active_name"])
            load_code = typing.cast("str", node.payload["load_code"])
            setup_key = node.parents[0] if node.parents else None
            if setup_key is not None and active_setup_key != setup_key:
                setup_node = node_by_key[setup_key]
                append_code(
                    typing.cast("str", setup_node.payload["code"]),
                    allowed_accesses=(),
                    group_imports=True,
                )
                active_setup_key = setup_key
            try:
                code = _replace_code_identifiers(load_code, {active_name: name})
            except SyntaxError as exc:
                raise ReplayGraphError("File replay code is not valid Python") from exc
            if not _code_stores_name(code, name):
                raise ReplayGraphError("File replay code does not assign its output")
            append_code(code, allowed_accesses=(), group_imports=True)
        elif node.kind in {"caller_input", "external_input"}:
            row = node.payload.get("checkpoint")
            if row is not None and node.key not in input_name_overrides:
                raise ReplayGraphError(
                    f"Supply a notebook name for checkpointed revision "
                    f"{row.revision_id!r} (file {row.backing.path!r})."
                )
            continue
        elif node.kind == "image":
            parent = names[node.parents[0]]
            consume(node.parents)
            append_code(
                f"{name} = {parent} if {parent}.dtype == 'float32' else "
                f"{parent}.astype('float64', copy=False)",
                allowed_accesses=(parent,),
            )
        elif node.kind == "watched_input":
            watch = node.payload["watch"]
            if names[node.parents[0]] != watch.variable:
                raise ReplayGraphError(
                    "The watched variable conflicts with another input."
                )
            consume(node.parents)
            append_code(
                f"{name} = {watch.expression()}", allowed_accesses=(watch.variable,)
            )
        elif node.kind == "live_input":
            raise ReplayGraphError("Live inputs cannot be emitted as replay code")
        elif node.kind == "source_view":
            continue
        elif node.kind == "operation":
            parent_name = names[node.parents[0]]
            context_name = names[node.parents[1]]
            operation = node.payload["operation"]
            if isinstance(operation, ExtensionRoutineOperation):
                path, function_name, source_hash = extension_references[node.key]
                if function_name is None:
                    call = operation.invocation(script=str(path))
                    consume(node.parents)
                    append_code(
                        f"{name} = {call.expression({'data': parent_name})}",
                        allowed_accesses=(parent_name,),
                    )
                    continue
                module_name = extension_script_bindings[path, source_hash]
                consume(node.parents)
                append_code(
                    operation._bound_script_statement_code(
                        parent_name,
                        output_name=name,
                        module_name=module_name,
                        function_name=function_name,
                    ),
                    allowed_accesses=(parent_name,),
                )
            else:
                bound_input_names = {
                    slot: names[input_key]
                    for slot, input_key in node.payload.get("input_bindings", ())
                }
                consume(node.parents)
                statement = _operation_replay_code(
                    operation,
                    active_name=name,
                    context_name=context_name,
                    parent_name=parent_name,
                    bound_inputs=bound_input_names,
                    reserved_names=(
                        graph.reserved_names
                        | reserved_binding_names
                        | set(names.values())
                    ),
                )
                append_code(
                    statement,
                    group_imports=True,
                    allowed_accesses=(
                        parent_name,
                        context_name,
                        *bound_input_names.values(),
                    ),
                )
        elif node.kind == "script":
            codes = list(typing.cast("tuple[str, ...]", node.payload["codes"]))
            opaque_namespace = any(
                _parse_replay_code(code, analyzer=code_analyzer).opaque
                for code in codes
            )
            external_names_by_code = list(
                typing.cast(
                    "tuple[tuple[str, ...], ...]",
                    node.payload["external_names"],
                )
            )
            implicit_imports_by_code = list(
                typing.cast(
                    "tuple[bool, ...]",
                    node.payload["uses_implicit_framework_imports"],
                )
            )
            hoist_imports = list(
                typing.cast(
                    "tuple[bool, ...]",
                    node.payload["hoist_imports"],
                )
            )
            active_name = typing.cast("str", node.payload["active_name"])
            input_replacements: dict[str, str] = {}
            inline_input_aliases: dict[str, str] = {}
            input_names: set[str] = set()
            input_assignments: list[tuple[str, str]] = []
            bindings = typing.cast(
                "tuple[tuple[str, str], ...]", node.payload["bindings"]
            )
            shared_inputs = node.payload.get("shared_inputs", {})
            shared_owners = set(shared_inputs.values())
            copies_by_owner: dict[str, str] = {}
            if external_load_script_name is not None and not any(
                input_name == "load_script" for input_name, _input_key in bindings
            ):
                codes = [
                    _replace_code_identifiers(
                        code, {"load_script": external_load_script_name}
                    )
                    for code in codes
                ]
                if active_name == "load_script":
                    active_name = external_load_script_name
            for input_name, input_key in bindings:
                input_names.add(input_name)
                input_value_name = names[input_key]
                binding = (node.key, input_name, input_key)
                if (
                    protected_graph and not graph.display
                ) or binding in copied_script_bindings:
                    generated_input_name = copied_binding_name(input_name)
                    copy_expression = f"{input_value_name}.copy(deep=True)"
                    if input_name in shared_inputs:
                        owner_name = copies_by_owner[shared_inputs[input_name]]
                        input_assignments.append((generated_input_name, owner_name))
                    elif input_name in shared_owners:
                        append_code(f"{generated_input_name} = {copy_expression}")
                        copies_by_owner[input_name] = generated_input_name
                    else:
                        input_assignments.append(
                            (generated_input_name, copy_expression)
                        )
                    generated_copy_names.add(generated_input_name)
                    if generated_input_name != input_name:
                        input_replacements[input_name] = generated_input_name
                    continue
                if input_name == input_value_name:
                    continue
                if (
                    graph.display
                    and not opaque_namespace
                    and input_name not in required_public_bindings
                    and not any(_code_has_scoped_definition(code) for code in codes)
                    and not _name_binding_is_needed(
                        codes, input_name, code_analyzer=code_analyzer
                    )
                ):
                    continue
                if (
                    graph.display
                    and not opaque_namespace
                    and input_name not in required_public_bindings
                    and not any(_code_has_scoped_definition(code) for code in codes)
                    and not any(_code_stores_name(code, input_name) for code in codes)
                    and not any(
                        input_value_name in _code_name_accesses(code)[1]
                        for code in codes
                    )
                ):
                    inline_input_aliases[input_name] = input_value_name
                else:
                    input_assignments.append((input_name, input_value_name))
                    materialized_aliases[input_name] = input_value_name
            while inline_input_aliases:
                assigned_names = {target for target, _value in input_assignments}
                captures = {
                    target: value
                    for target, value in inline_input_aliases.items()
                    if value in assigned_names
                }
                if not captures:
                    break
                input_assignments.extend(captures.items())
                materialized_aliases.update(captures)
                for target in captures:
                    del inline_input_aliases[target]
            input_replacements.update(inline_input_aliases)
            # All bindings refer to the namespace before this script starts. Publish
            # dependent aliases together so a renamed input cannot replace a value
            # still needed by another input, including function globals and defaults.
            consume(node.parents)
            if input_assignments:
                append_code(_binding_assignments_code(input_assignments))
            if input_replacements:
                try:
                    codes = [
                        _replace_code_identifiers(code, input_replacements)
                        for code in codes
                    ]
                except SyntaxError as exc:
                    raise ReplayGraphError(
                        "Script replay code is not valid Python"
                    ) from exc
                active_name = input_replacements.get(active_name, active_name)
            if (
                graph.display
                and active_name != name
                and active_name not in input_names
                and active_name not in input_replacements.values()
            ):
                try:
                    codes = _replace_script_output_identifiers(
                        codes,
                        previous_name=active_name,
                        output_name=name,
                    )
                except SyntaxError as exc:
                    raise ReplayGraphError(
                        "Script replay code is not valid Python"
                    ) from exc
                active_name = name
            if (
                graph.display
                and not any(hoist_imports)
                and len(set(implicit_imports_by_code)) == 1
                and _is_receiver_assignment_chain(codes, active_name)
            ):
                codes = [
                    _simplify_display_code(
                        "\n".join(codes),
                        inline_targets={active_name},
                    )
                ]
                external_names_by_code = [
                    tuple(
                        sorted(
                            {
                                name
                                for names_for_code in external_names_by_code
                                for name in names_for_code
                            }
                        )
                    )
                ]
                implicit_imports_by_code = [implicit_imports_by_code[0]]
                hoist_imports = [False]
            for code, group_imports, external_names, implicit_imports in zip(
                codes,
                hoist_imports,
                external_names_by_code,
                implicit_imports_by_code,
                strict=True,
            ):
                append_code(
                    code,
                    group_imports=group_imports,
                    external_names=external_names,
                    uses_implicit_framework_imports=implicit_imports,
                )
            if active_name != name:
                append_code(f"{name} = {active_name}")
            active_setup_key = None
        else:
            raise ReplayGraphError(f"Unknown replay graph node kind {node.kind!r}")
        owned_names[name] = node.key

    alias_assignments: list[tuple[str, str]] = []
    for public_name, key in aliases:
        planned_name = names[key]
        consume((key,))
        if (
            public_name != planned_name
            and materialized_aliases.get(public_name) != planned_name
        ):
            alias_assignments.append((public_name, planned_name))
    if alias_assignments:
        append_code(_binding_assignments_code(alias_assignments))
    module_prologue, chunks = _partition_emission_prologues(chunks)

    implicit_framework_names: set[str] = set()
    framework_import_targets: dict[str, str] = {}
    for name, import_code in _REPLAY_FRAMEWORK_IMPORTS.items():
        bindings = typing.cast("dict[str, str]", _import_binding_targets(import_code))
        framework_import_targets[name] = bindings[name]

    known_framework_bindings: dict[str, str] = {}
    synthesize_framework_imports = (
        include_framework_imports
        or not graph.display
        or _semantic_emitted_step_count(graph) > 1
    )
    for index, ((chunk, group_imports), implicit_imports) in enumerate(
        zip(chunks, chunk_implicit_imports, strict=True)
    ):
        module = ast.parse(chunk, mode="exec")
        loaded_names = {
            node.id
            for node in ast.walk(module)
            if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load)
        }
        imported_bindings: dict[str, str] = {}
        leading_imports, body = _leading_top_level_imports(chunk)
        for canonical, _source in leading_imports:
            bindings = _import_binding_targets(canonical)
            if bindings is not None:
                imported_bindings.update(bindings)

        bindings_at_body = known_framework_bindings | imported_bindings
        if implicit_imports:
            framework_names = loaded_names & _REPLAY_FRAMEWORK_IMPORTS.keys()
            implicit_framework_names.update(
                framework_names
                | (imported_bindings.keys() & _REPLAY_FRAMEWORK_IMPORTS.keys())
            )
            missing_imports = [
                name
                for name in _REPLAY_FRAMEWORK_IMPORTS
                if name in framework_names
                and (synthesize_framework_imports or name in graph.external_names)
                and bindings_at_body.get(name) != framework_import_targets[name]
            ]
            if missing_imports:
                missing_sources = [
                    _REPLAY_FRAMEWORK_IMPORTS[name] for name in missing_imports
                ]
                chunk = "\n".join(
                    (
                        *(source for _canonical, source in leading_imports),
                        *missing_sources,
                        body,
                    )
                ).strip("\n")
                chunks[index] = (chunk, graph.display or group_imports)
                for name in missing_imports:
                    imported_bindings[name] = framework_import_targets[name]

        known_framework_bindings.update(imported_bindings)
        _accesses, rebound_names = _code_name_accesses(body)
        for name in rebound_names & _REPLAY_FRAMEWORK_IMPORTS.keys():
            known_framework_bindings.pop(name, None)

    external_capture_chunks: list[tuple[str, bool]] = []
    external_name_replacements: dict[str, str] = {}
    for external_name in sorted(
        (graph.external_names & implicit_framework_names) - {"load_script"}
    ):
        replacement = "input_data"
        suffix = 2
        while replacement in extension_binding_names:
            replacement = f"input_data_{suffix}"
            suffix += 1
        extension_binding_names.add(replacement)
        external_name_replacements[external_name] = replacement
        external_capture_chunks.append((f"{replacement} = {external_name}", False))

    for index, ((chunk, group_imports), external_names) in enumerate(
        zip(chunks, chunk_external_names, strict=True)
    ):
        replacements = {
            name: external_name_replacements[name]
            for name in external_names
            if name in external_name_replacements
        }
        if replacements:
            chunk = _replace_code_identifiers(chunk, replacements)
        chunks[index] = (chunk, group_imports)

    code = _group_framework_imports(
        (
            *external_capture_chunks,
            *extension_setup_chunks,
            *chunks,
        )
    )
    cleaned_code = _rename_display_replay_temps(
        graph,
        names,
        _cleanup_emitted_replay_code(
            code,
            generated_copy_names=generated_copy_names,
            protected_names=required_public_bindings
            | set(extension_script_bindings.values())
            | versioned_files,
            compact_temporaries=not graph.display,
            code_analyzer=code_analyzer,
        ),
    )
    if versioned_files:
        cleaned_code = _format_long_call_assignments(cleaned_code)
    return "\n\n".join(part for part in (module_prologue, cleaned_code) if part)


def selected_steps_spec(
    steps: Sequence[ReplayStep],
    *,
    input_name: str,
    output_name: str,
    input_alias: str | None = None,
    image_output: bool = False,
    script_inputs: Sequence[ScriptInput] = (),
) -> ToolProvenanceSpec:
    """Build a selected scope with explicit inputs and its original bindings."""
    if input_alias is not None and input_alias != input_name:
        steps = (
            steps[0].model_copy(
                update={"context_names": (input_alias, *steps[0].context_names)}
            ),
            *steps[1:],
        )
    input_names = dict.fromkeys(
        (input_name, *(name for step in steps for name in step.input_bindings.values()))
    )
    recorded_inputs = {item.name: item for item in script_inputs}
    spec = ToolProvenanceSpec(
        kind="script",
        start_label="Apply selected provenance steps",
        active_name=output_name,
        image_output=image_output,
        primary_input=input_name,
        script_inputs=tuple(
            recorded_inputs.get(name, ScriptInput(name=name)) for name in input_names
        ),
        steps=tuple(steps),
    )
    caller_names, _ = _validate_script_provenance(
        spec, allow_external_names=True, strict_replay_code=False
    )
    caller_names -= _REPLAY_FRAMEWORK_IMPORTS.keys()
    if caller_names:
        spec = spec.model_copy(
            update={
                "script_inputs": (
                    *spec.script_inputs,
                    *(
                        recorded_inputs.get(name, ScriptInput(name=name))
                        for name in sorted(caller_names)
                    ),
                )
            }
        )
    return spec


def selected_provenance_code(
    scopes: Sequence[SelectedProvenanceScope],
    *,
    input_store: ReplayStore | None = None,
) -> str:
    """Emit notebook scopes in order with each public binding visible immediately."""
    code_analyzer = _CodeAnalyzer()
    replay_inputs = _ReplayInputs(input_store)
    notebook_specs = tuple(_selected_notebook_spec(scope.spec) for scope in scopes)
    reserved_names: set[str] = set()
    for scope, spec in zip(scopes, notebook_specs, strict=True):
        reserved_names.update(_reserved_names_from_spec(spec, replay_inputs))
        for item in spec.script_inputs:
            if item.name not in scope.input_scopes:
                _validate_external_input_name(item.name)
        for code in (
            spec.seed_code,
            *(getattr(step.operation, "code", None) for step in spec.steps),
        ):
            if isinstance(code, str):
                accesses, stores = _code_name_accesses(
                    code, analysis=_parse_replay_code(code, analyzer=code_analyzer)
                )
                reserved_names.update(accesses | stores)

    def reserve_name(base: str) -> str:
        candidate = base
        suffix = 2
        while candidate in reserved_names:
            candidate = f"{base}_{suffix}"
            suffix += 1
        reserved_names.add(candidate)
        return candidate

    def compile_scope(
        spec: ToolProvenanceSpec, bindings: Mapping[str, str]
    ) -> ReplayGraph:
        graph = ReplayGraph(reserved_names=reserved_names, display=True)
        input_names = {
            item.name: bindings.get(item.name, item.name) for item in spec.script_inputs
        }
        public_inputs = {
            name: graph.add_node(
                _canonical_key("caller_input", {"name": name}),
                "caller_input",
                payload={"name": name},
            )
            for name in dict.fromkeys(input_names.values())
        }
        graph.output_key = _compile_spec(
            graph,
            spec,
            display=True,
            trusted_user_code=False,
            structured_file_replay=False,
            external_inputs=None,
            live_input_resolver=None,
            allow_unresolved_inputs=False,
            replay_inputs=replay_inputs,
            input_keys={
                name: public_inputs[value] for name, value in input_names.items()
            },
            code_analyzer=code_analyzer,
        )
        return graph

    # Input bindings do not change the number of semantic producers.
    graphs = [compile_scope(spec, {}) for spec in notebook_specs]
    _validate_module_future_imports(
        tuple(features for graph in graphs for features in graph.source_module_futures)
    )
    include_framework_imports = sum(map(_semantic_emitted_step_count, graphs)) > 1
    consumed = {
        previous for scope in scopes for previous in scope.input_scopes.values()
    }
    captures: dict[_NotebookBinding, str] = {}
    caller_names: dict[str, dict[str, str]] = {}
    scope_codes: list[str] = []
    latest_opaque_scope = -1
    deferred_reads: set[str] = set()
    physical_namespace: dict[str, _NotebookBinding] = {}
    logical_namespaces: list[dict[str, _NotebookBinding]] = []
    logical_deferred_reads: list[set[str]] = []

    def current_binding(name: str) -> _NotebookBinding:
        return physical_namespace.get(name, _NotebookBinding(None, name))

    def binding_name(
        binding: _NotebookBinding, *, public_name: str, displaced: Collection[str] = ()
    ) -> str:
        if not binding.available:
            raise ReplayGraphError(
                f"Selected notebook binding {binding.name!r} was deleted"
            )
        if binding.scope is not None and binding.scope <= latest_opaque_scope:
            raise ReplayGraphError(
                "Selected notebook input crosses an opaque namespace import "
                "or dynamic access"
            )
        if (
            current_binding(binding.name) == binding
            and binding.name not in displaced
            and binding.name not in _REPLAY_PROTECTED_NAMES
        ):
            return binding.name
        if binding not in captures:
            captures[binding] = reserve_name(f"{public_name}_input")
        return captures[binding]

    for index, (scope, spec) in enumerate(zip(scopes, notebook_specs, strict=True)):
        if any(not 0 <= previous < index for previous in scope.input_scopes.values()):
            raise ReplayGraphError("Selected notebook scope has no earlier input")
        primary_scope = scope.input_scopes.get(spec.primary_input or "")
        logical_namespace = (
            {} if primary_scope is None else dict(logical_namespaces[primary_scope])
        )
        inherited_reads = (
            set()
            if primary_scope is None
            else set(logical_deferred_reads[primary_scope])
        )
        explicit_bindings: dict[str, _NotebookBinding] = {}
        for input_name, previous in scope.input_scopes.items():
            previous_name = notebook_specs[previous].active_name
            if previous_name is None:
                raise ReplayGraphError("Selected notebook scope has no named output")
            if previous <= latest_opaque_scope:
                raise ReplayGraphError(
                    "Selected notebook input crosses an opaque namespace import "
                    "or dynamic access"
                )
            explicit_bindings[input_name] = logical_namespaces[previous][previous_name]
        for item in scope.spec.replay_inputs:
            if item.name in explicit_bindings:
                continue
            revision = item.resolved_revision_id or item.revision_id
            recorded = (
                item.node_uid is not None
                or revision is not None
                or item.node_snapshot_token is not None
                or item.source_spec is not None
                or item.provenance_spec is not None
            )
            if recorded and latest_opaque_scope >= 0:
                raise ReplayGraphError(
                    "Selected notebook input crosses an opaque namespace import "
                    "or dynamic access"
                )
            # Slot names are local to an operation. Two selected branches
            # can both call their scan "data" and read different revisions.
            caller = item.name
            if revision is not None:
                names = caller_names.setdefault(item.name, {})
                if revision not in names:
                    names[revision] = reserve_name(item.name) if names else item.name
                caller = names[revision]
            explicit_bindings[item.name] = (
                _NotebookBinding(None, caller)
                if recorded
                else logical_namespace.get(item.name, current_binding(item.name))
            )
        logical_namespace.update(explicit_bindings)
        required_names = set(inherited_reads)
        direct_names: set[str] = set()
        possible_writes: set[str] = set()
        replaced_names: set[str] = set()
        opaque_namespace = False
        codes = tuple(
            code
            for code in (
                spec.seed_code,
                *(getattr(step.operation, "code", None) for step in spec.steps),
            )
            if isinstance(code, str)
        )
        for code in codes:
            analysis = _parse_replay_code(code, analyzer=code_analyzer)
            direct_names.update(analysis.loads | analysis.incoming_bindings)
            possible_writes.update(analysis.writes)
            replaced_names.update(analysis.definite_writes)
            required_names.update(analysis.deferred_reads)
            opaque_namespace |= analysis.opaque
        # A conditional write can retain the incoming value even without a direct
        # read. Publish that value from the primary namespace, not an unrelated scope.
        retained_names = {
            name
            for name in possible_writes - replaced_names
            if (binding := logical_namespace.get(name)) is not None
            and binding.available
        }
        required_names.update(retained_names)
        required_names.update(
            name
            for name in direct_names
            if _name_binding_is_needed(codes, name, code_analyzer=code_analyzer)
        )
        restores: list[tuple[str, str]] = []
        for name in sorted(required_names - explicit_bindings.keys()):
            binding = logical_namespace.get(name)
            if binding is None:
                if name in inherited_reads and name in physical_namespace:
                    raise ReplayGraphError(
                        "Selected notebook scope cannot resolve retained global "
                        f"{name!r}"
                    )
                continue
            if not binding.available or current_binding(name) != binding:
                restores.append((name, binding_name(binding, public_name=name)))
        needed_inputs = required_names | {
            name for step in spec.steps for name in step.input_bindings.values()
        }
        if opaque_namespace:
            needed_inputs.update(explicit_bindings)
        if spec.primary_input is not None and any(
            getattr(step.operation, "op", None) != "script_code"
            or bool(set(step.context_names) & required_names)
            for step in spec.steps
        ):
            needed_inputs.add(spec.primary_input)
        bindings = {
            name: (
                binding_name(
                    binding,
                    public_name=name,
                    displaced={target for target, _value in restores},
                )
                if name in needed_inputs
                else name
            )
            for name, binding in explicit_bindings.items()
        }
        restoration_code = _binding_assignments_code(restores) if restores else ""
        if restoration_code:
            for name, _value in restores:
                physical_namespace[name] = logical_namespace[name]
        graph = compile_scope(spec, bindings) if bindings else graphs[index]
        graph._reserved_names.update(reserved_names)
        # Later consumers can add unique captures after a producer without changing
        # its code. Only this final emitted code determines which names it replaces.
        code = emit_replay_code(
            graph,
            output_name=spec.active_name,
            include_framework_imports=include_framework_imports,
            publish_output=index in consumed,
            required_public_bindings=deferred_reads | retained_names,
            code_analyzer=code_analyzer,
        )
        scope_codes.append("\n".join(part for part in (restoration_code, code) if part))
        accesses, stores = _code_name_accesses(code)
        reserved_names.update(accesses | stores)
        effects = _parse_replay_code(code, kind="Generated", analyzer=code_analyzer)
        if effects.opaque:
            latest_opaque_scope = index
        deferred_reads.update(effects.deferred_reads)
        for name in effects.writes:
            previous = logical_namespace.get(name)
            available = name not in effects.deletions and (
                name in effects.definite_bindings
                or previous is None
                or previous.available
            )
            binding = _NotebookBinding(index, name, available)
            logical_namespace[name] = binding
            physical_namespace[name] = binding
        logical_namespaces.append(logical_namespace)
        logical_deferred_reads.append(inherited_reads | effects.deferred_reads)

    chunks: list[tuple[str, bool]] = [
        (f"{alias} = {binding.name}", False)
        for binding, alias in captures.items()
        if binding.scope is None
    ]
    for index, code in enumerate(scope_codes):
        chunks.append((code, True))
        chunks.extend(
            (f"{alias} = {binding.name}", False)
            for binding, alias in captures.items()
            if binding.scope == index
        )
    module_prologue, chunks = _partition_emission_prologues(chunks)
    return "\n".join(
        part for part in (module_prologue, _group_framework_imports(chunks)) if part
    )


def _selected_notebook_spec(spec: ToolProvenanceSpec) -> ToolProvenanceSpec:
    projected = spec.as_bound_script()
    return projected.with_replay_inputs(
        tuple(
            item.model_copy(
                update={
                    "source_spec": None,
                    "provenance_spec": None,
                    "revision_id": None,
                    "resolved_revision_id": None,
                    "node_uid": None,
                    "node_snapshot_token": None,
                    "fallback_role": "raw",
                }
            )
            for item in projected.replay_inputs
        )
    )


def script_inputs_code(
    script_inputs: Sequence[typing.Any],
    *,
    display: bool,
    input_store: ReplayStore | None = None,
) -> str:
    replay_inputs = _ReplayInputs(input_store)
    reserved_names: set[str] = set()
    for script_input in script_inputs:
        reserved_names.add(script_input.name)
        reserved_names.update(
            _reserved_names_from_spec(
                replay_inputs.script(script_input),
                replay_inputs,
            )
        )
    graph = ReplayGraph(reserved_names=reserved_names, display=display)
    for script_input in script_inputs:
        input_key, _revision = _compile_script_input(
            graph,
            script_input,
            display=display,
            trusted_user_code=False,
            structured_file_replay=False,
            external_inputs=None,
            live_input_resolver=None,
            allow_unresolved_inputs=False,
            replay_inputs=replay_inputs,
            code_analyzer=_CodeAnalyzer(),
        )
        graph.add_alias(script_input.name, input_key)
    return emit_replay_code(graph, include_all_aliases=True)
