"""Execution and trust handling for ImageTool provenance replay."""

from __future__ import annotations

import builtins
import contextlib
import importlib
import pathlib
import typing
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
import xarray as xr

import erlab
from erlab._provenance._checkpoint import FileReads
from erlab._provenance._code import (
    _SCRIPT_REPLAY_ALLOWED_BUILTINS,
    _code_uses_name_any_scope,
    _compile_untrusted_script_replay_code,
    _script_replay_import_names,
)
from erlab._provenance._files import (
    _load_file_source_data,
    _registered_local_callable_loader,
)
from erlab._provenance._model import (
    FileLoadSource,
    FileLoadSourceStatus,
    ScriptInput,
    ToolProvenanceSpec,
    compose_full_provenance,
    operation_context,
    parse_tool_provenance_spec,
)
from erlab._provenance._replay import (
    _REPLAY_ALIASES,
    LiveInputResolver,
    ReplayGraph,
    ReplayGraphError,
    ReplayNode,
    ReplayStore,
    _memoized_by_identity,
    _ReplayInputs,
    _reserved_names_from_spec,
    _validate_script_provenance,
    compile_replay_graph,
)
from erlab._provenance._trust import (
    provenance_replay_graph_code_trust_entries,
    provenance_replay_node_code_trust_entries,
)
from erlab.extensions._api import _registered_script_capability_status
from erlab.interactive._code_trust import execution_capability_allows

if typing.TYPE_CHECKING:
    from collections.abc import Mapping

    from erlab._provenance._operations import ExtensionRoutineOperation
    from erlab.extensions._api import _CapabilityStatus

    _CapabilityStatusResolver = Callable[
        [str, str, typing.Literal["routine", "loader"], str], _CapabilityStatus
    ]


ExecutionAuthorizer = Callable[[tuple[typing.Any, ...]], object | None]
_CaptureInput = Callable[[xr.DataArray, ScriptInput, str | None], str]


def _memoized_live_input_resolver(
    resolver: LiveInputResolver | None,
) -> LiveInputResolver | None:
    """Cache one live-input decision for each exact input object."""
    return None if resolver is None else _memoized_by_identity(resolver)


def _shares_array_memory(first: xr.DataArray, second: xr.DataArray) -> bool:
    if not first.variable._in_memory or not second.variable._in_memory:
        return False
    try:
        return bool(np.shares_memory(first.data, second.data))
    except (TypeError, ValueError):
        return False


def execute_replay_graph(
    graph: ReplayGraph,
    *,
    cache: dict[str, xr.DataArray] | None = None,
    extension_executor: Callable[[typing.Any, xr.DataArray], xr.DataArray]
    | None = None,
    extension_loader_executor: Callable[[FileLoadSource], typing.Any] | None = None,
    authorization: object | None = None,
    authorize: ExecutionAuthorizer | None = None,
    files: FileReads | None = None,
    _on_value: Callable[[str, xr.DataArray], None] | None = None,
) -> xr.DataArray:
    # Replay runs from manager actions; avoid optional native reduction accelerators
    # that can crash PySide6/Python 3.14 while Qt threads are alive.
    if authorization is None:
        authorization = _authorize_replay_graph(graph, authorize)
    reads = files if files is not None else FileReads()
    with xr.set_options(use_numbagg=False):
        output = _execute_replay_graph(
            graph,
            cache=cache,
            extension_executor=extension_executor,
            extension_loader_executor=extension_loader_executor,
            authorization=authorization,
            on_value=_on_value,
            files=reads,
        )
    if files is None:
        reads.verify()
    return output


def _execute_replay_graph(
    graph: ReplayGraph,
    *,
    cache: dict[str, xr.DataArray] | None = None,
    extension_executor: Callable[[typing.Any, xr.DataArray], xr.DataArray]
    | None = None,
    extension_loader_executor: Callable[[FileLoadSource], typing.Any] | None = None,
    authorization: object | None = None,
    files: FileReads,
    on_value: Callable[[str, xr.DataArray], None] | None = None,
) -> xr.DataArray:
    values: dict[str, xr.DataArray] = {}
    live_values: list[xr.DataArray] = []
    remaining_uses = Counter(parent for node in graph.nodes for parent in node.parents)

    def record_value(node: ReplayNode, data: xr.DataArray) -> None:
        values[node.key] = data
        if node.kind == "live_input":
            live_values.append(data)
        if on_value is not None:
            on_value(node.key, data)
        for parent in node.parents:
            remaining_uses[parent] -= 1
            if remaining_uses[parent] == 0 and parent != graph.output_key:
                values.pop(parent, None)
        if remaining_uses[node.key] == 0 and node.key != graph.output_key:
            values.pop(node.key, None)

    for node_index, node in enumerate(graph.nodes):
        if cache is not None and node.cacheable and node.key in cache:
            record_value(node, cache[node.key].copy(deep=False))
            continue

        if node.kind == "file_load":
            source = node.payload["load_source"]
            backing = node.payload.get("backing")
            if backing is None:
                files.watch(source.path)
            else:
                files.record(backing)
            with operation_context("Load file"):
                data = _load_file_source_data(
                    source,
                    backing=backing,
                    extension_loader_executor=extension_loader_executor,
                )
        elif node.kind == "setup":
            continue
        elif node.kind == "live_input":
            live = typing.cast("xr.DataArray", node.payload["data"])
            data = live.copy(deep=False)
        elif node.kind == "relay" or node.kind == "source_view":
            data = values[node.parents[0]].copy(deep=False)
        elif node.kind == "operation":
            settings = node.payload.get("execution_settings")
            operation = node.payload["operation"]
            with (
                operation_context(operation),
                settings.scope() if settings is not None else contextlib.nullcontext(),
            ):
                if (
                    extension_executor is not None
                    and operation.op == "extension_routine"
                ):
                    data = extension_executor(operation, values[node.parents[0]])
                else:
                    entries = provenance_replay_node_code_trust_entries(
                        node,
                        location_prefix=f"runtime/nodes/{node_index}",
                    )
                    if not execution_capability_allows(authorization, entries):
                        raise ReplayGraphError(
                            "Recorded provenance contains Python content that is not "
                            "trusted"
                        )
                    input_bindings = node.payload.get("input_bindings", ())
                    if input_bindings:
                        data = operation.apply_with_inputs(
                            values[node.parents[0]],
                            {
                                slot: values[input_key]
                                for slot, input_key in input_bindings
                            },
                            authorization=authorization,
                        )
                    elif node.payload.get("legacy_parent_context", False):
                        data = operation._apply_schema_v2(
                            values[node.parents[0]],
                            parent_data=values[node.parents[1]],
                            authorization=authorization,
                        )
                    elif entries:
                        data = operation.apply(
                            values[node.parents[0]],
                            authorization=authorization,
                        )
                    else:
                        data = operation.apply(values[node.parents[0]])
        elif node.kind == "script":
            entries = provenance_replay_node_code_trust_entries(
                node,
                location_prefix=f"runtime/nodes/{node_index}",
            )
            if not execution_capability_allows(authorization, entries):
                raise ReplayGraphError("Recorded Python code is not trusted")
            codes = typing.cast("tuple[str, ...]", node.payload["codes"])
            compiled_codes = tuple(
                compile(
                    code, "<ImageTool script provenance>", "exec", dont_inherit=True
                )
                if graph.trusted_user_code
                else _compile_untrusted_script_replay_code(code)
                for code in codes
            )
            replay_builtins = (
                vars(builtins)
                if graph.trusted_user_code
                else _SCRIPT_REPLAY_ALLOWED_BUILTINS
            )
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
            if not graph.trusted_user_code and any(
                "lmfit" in _script_replay_import_names(code) for code in codes
            ):
                namespace["__erlab_replay_import_lmfit"] = importlib.import_module(
                    "lmfit"
                )
            for alias, target in _REPLAY_ALIASES.items():
                if not any(_code_uses_name_any_scope(code, alias) for code in codes):
                    continue
                value: typing.Any = erlab
                for attr in target.split(".")[1:]:
                    value = getattr(value, attr)
                namespace[alias] = value
            shared_inputs = node.payload.get("shared_inputs", {})
            for name, key in node.payload["bindings"]:
                if name in shared_inputs:
                    namespace[name] = namespace[shared_inputs[name]]
                else:
                    namespace[name] = values[key].copy(deep=True)
            active_name = typing.cast("str", node.payload["active_name"])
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
                    "Script provenance did not produce an xarray.DataArray for "
                    f"{active_name!r}"
                )
            data = result
            del result, namespace
        else:
            raise ReplayGraphError(f"Unknown replay graph node kind {node.kind!r}")

        if cache is not None and node.cacheable:
            cache[node.key] = data.copy(deep=False)
        record_value(node, data)
        del data

    if graph.output_key is None:
        raise ReplayGraphError("Replay graph has no output")
    output = values[graph.output_key]
    if (cache is not None and graph.output_key in cache) or any(
        _shares_array_memory(output, live) for live in live_values
    ):
        return output.copy(deep=True)
    return output


def _authorize_replay_graph(
    graph: ReplayGraph,
    authorize: ExecutionAuthorizer | None,
) -> object | None:
    """Authorize the exact compiled graph once and return its opaque capability."""
    entries = provenance_replay_graph_code_trust_entries(
        graph,
        location_prefix="runtime",
    )
    if not entries or authorize is None:
        return None
    return authorize(entries)


def replay_file_provenance(
    spec: typing.Any,
    *,
    cache: dict[str, xr.DataArray] | None = None,
    extension_executor: Callable[[typing.Any, xr.DataArray], xr.DataArray]
    | None = None,
    extension_loader_executor: Callable[[FileLoadSource], typing.Any] | None = None,
    files: FileReads | None = None,
    authorize: ExecutionAuthorizer | None = None,
) -> xr.DataArray:
    """Replay structured file provenance without executing generated Python."""
    try:
        graph = compile_replay_graph(
            spec,
            trusted_user_code=True,
            structured_file_replay=True,
        )
    except ReplayGraphError as exc:
        raise TypeError("Expected structured file provenance") from exc
    return execute_replay_graph(
        graph,
        cache=cache,
        extension_executor=extension_executor,
        extension_loader_executor=extension_loader_executor,
        files=files,
        authorize=authorize,
    )


def _file_load_source_status(
    load_source: FileLoadSource | None,
    *,
    extension_status_resolver: _CapabilityStatusResolver | None = None,
) -> FileLoadSourceStatus:
    if load_source is None:
        return "no-file-load-source"
    if not pathlib.Path(load_source.path).exists():
        return "missing-file"
    replay_call = load_source.replay_call
    if replay_call is None:
        return "no-replay-call"
    if (
        replay_call.kind == "erlab_loader"
        and replay_call.target not in erlab.io.loaders
    ):
        return "missing-loader"
    if (
        replay_call.kind == "callable"
        and _registered_local_callable_loader(replay_call.target) is None
    ):
        return "missing-loader"
    if replay_call.kind == "extension_loader":
        capability_status = (
            _registered_script_capability_status
            if extension_status_resolver is None
            else extension_status_resolver
        )(
            replay_call.target,
            typing.cast("str", replay_call.source_hash),
            "loader",
            typing.cast("str", replay_call.capability_id),
        )
        if capability_status == "disabled":
            return "extension-disabled"
        if capability_status == "approval-required":
            return "extension-approval-required"
        if capability_status == "missing-source":
            return "extension-missing-source"
        if capability_status == "missing-capability":
            return "extension-missing-capability"
        if capability_status == "hash-mismatch":
            return "extension-hash-mismatch"
        if capability_status == "unsupported-api":
            return "extension-unsupported-api"
        if capability_status == "validation-failed":
            return "extension-validation-failed"
    return "loadable"


def file_load_source_status(
    value: ToolProvenanceSpec | Mapping[str, typing.Any] | None,
    *,
    extension_status_resolver: _CapabilityStatusResolver | None = None,
) -> FileLoadSourceStatus:
    """Return the current availability of the recorded file-load source.

    A managed ImageTool can supply its own resolver so session-specific extension
    validation failures do not affect other manager instances.
    """
    spec = parse_tool_provenance_spec(value)
    return _file_load_source_status(
        None if spec is None else spec.file_load_source,
        extension_status_resolver=extension_status_resolver,
    )


@dataclass(frozen=True)
class _ScriptReplayValidation:
    strict_replayable: bool = False
    permissive_replayable: bool = False


def _require_file_load_source(load_source: FileLoadSource) -> None:
    status = _file_load_source_status(load_source)
    if status == "loadable":
        return
    if status == "missing-file":
        message = "The recorded source file is not available"
    elif status == "missing-loader":
        message = "The recorded source loader is not available"
    elif status == "no-replay-call":
        message = "Reopen the source file to record its loader and array selection."
    else:
        message = "The recorded extension loader is not available"
    raise ReplayGraphError(message)


def _validate_replay_graph_file_sources(graph: ReplayGraph) -> None:
    """Require every reachable file node to have an available loader."""
    for node in graph.nodes:
        if (load_source := node.payload.get("load_source")) is not None:
            _require_file_load_source(load_source)


def _script_provenance_validates(
    spec: ToolProvenanceSpec,
    *,
    external_input_names: set[str] | None = None,
    strict_replay_code: bool,
) -> bool:
    try:
        _validate_script_provenance(
            spec,
            external_input_names=external_input_names,
            strict_replay_code=strict_replay_code,
        )
    except (ReplayGraphError, TypeError, ValueError):
        return False
    return True


def _analyze_script_replay_validation(
    spec: ToolProvenanceSpec,
    external_input_names: set[str] | None,
    live_input_resolver: LiveInputResolver | None,
    replay_inputs: _ReplayInputs,
) -> _ScriptReplayValidation:
    if spec.kind != "script":
        return _ScriptReplayValidation()
    _reserved_names_from_spec(
        spec,
        replay_inputs,
        external_input_names=external_input_names or (),
        live_input_resolver=live_input_resolver,
    )
    spec = spec.as_bound_script()
    strict_replayable = _script_provenance_validates(
        spec,
        external_input_names=external_input_names,
        strict_replay_code=True,
    )
    permissive_replayable = strict_replayable or _script_provenance_validates(
        spec,
        external_input_names=external_input_names,
        strict_replay_code=False,
    )
    return _ScriptReplayValidation(
        strict_replayable=strict_replayable,
        permissive_replayable=permissive_replayable,
    )


def _script_replay_validation(
    value: typing.Any,
    *,
    external_input_names: set[str] | None = None,
    live_input_resolver: LiveInputResolver | None = None,
    input_store: ReplayStore | None = None,
) -> _ScriptReplayValidation:
    try:
        spec = parse_tool_provenance_spec(value)
        if spec is None:
            return _ScriptReplayValidation()
        return _analyze_script_replay_validation(
            spec,
            external_input_names,
            _memoized_live_input_resolver(live_input_resolver),
            _ReplayInputs(input_store),
        )
    except (ReplayGraphError, TypeError, ValueError):
        return _ScriptReplayValidation()


def _can_reload_provenance(
    value: ToolProvenanceSpec | Mapping[str, typing.Any] | None,
    *,
    allow_code: bool,
    extension_status_resolver: _CapabilityStatusResolver | None = None,
) -> bool:
    """Return whether provenance can replay with the selected extension scope."""
    spec = parse_tool_provenance_spec(value)
    if spec is None or spec.kind not in {"file", "script"}:
        return False
    # Ask the same compiler that executes Reload. This resolves input
    # selections and checks for missing operands, including shared files.
    try:
        graph = compile_replay_graph(
            spec, trusted_user_code=allow_code, structured_file_replay=True
        )
    except (ReplayGraphError, ValueError, TypeError):
        return False
    if not allow_code and provenance_replay_graph_code_trust_entries(
        graph, location_prefix="runtime"
    ):
        return False
    capability_status = (
        _registered_script_capability_status
        if extension_status_resolver is None
        else extension_status_resolver
    )
    for node in graph.nodes:
        if (load_source := node.payload.get("load_source")) is not None:
            status = _file_load_source_status(
                load_source,
                extension_status_resolver=extension_status_resolver,
            )
            if status != "loadable":
                return False
        elif node.kind == "operation":
            operation = node.payload["operation"]
            if getattr(operation, "op", None) != "extension_routine":
                continue
            extension = typing.cast("ExtensionRoutineOperation", operation)
            if (
                capability_status(
                    extension.script_name,
                    extension.source_hash,
                    "routine",
                    extension.routine_id,
                )
                != "ready"
            ):
                return False
    return True


def can_reload_without_trust(
    value: ToolProvenanceSpec | Mapping[str, typing.Any] | None,
    *,
    extension_status_resolver: _CapabilityStatusResolver | None = None,
) -> bool:
    """Return whether recorded provenance can replay without trusted user code."""
    return _can_reload_provenance(
        value,
        allow_code=False,
        extension_status_resolver=extension_status_resolver,
    )


def can_reload_with_trusted_code(
    value: ToolProvenanceSpec | Mapping[str, typing.Any] | None,
    *,
    extension_status_resolver: _CapabilityStatusResolver | None = None,
) -> bool:
    """Return whether trusted recorded provenance can rebuild its data."""
    return _can_reload_provenance(
        value,
        allow_code=True,
        extension_status_resolver=extension_status_resolver,
    )


def script_provenance_replayable(
    spec: typing.Any,
    *,
    external_input_names: set[str] | None = None,
    allow_code: bool = False,
    live_input_resolver: LiveInputResolver | None = None,
) -> bool:
    """Return whether a script can replay with the supplied input namespace."""
    validation = _script_replay_validation(
        spec,
        external_input_names=external_input_names,
        live_input_resolver=live_input_resolver,
    )
    return (
        validation.permissive_replayable if allow_code else validation.strict_replayable
    )


def replay_script_provenance(
    spec: typing.Any,
    inputs: Mapping[str, xr.DataArray],
    *,
    extension_executor: Callable[[typing.Any, xr.DataArray], xr.DataArray]
    | None = None,
    extension_loader_executor: Callable[[FileLoadSource], typing.Any] | None = None,
    files: FileReads | None = None,
    authorize: ExecutionAuthorizer | None = None,
) -> xr.DataArray:
    """Execute script provenance from already resolved input arrays."""
    try:
        graph = compile_replay_graph(
            spec,
            external_inputs=inputs,
            trusted_user_code=True,
            structured_file_replay=True,
        )
        return execute_replay_graph(
            graph,
            extension_executor=extension_executor,
            extension_loader_executor=extension_loader_executor,
            files=files,
            authorize=authorize,
        )
    except ReplayGraphError as exc:
        if "non-replayable" in str(exc):
            raise ValueError(str(exc)) from exc
        raise TypeError(str(exc)) from exc


def _execute_rebuilt_graph(
    graph: ReplayGraph,
    spec: ToolProvenanceSpec,
    *,
    cache: dict[str, xr.DataArray] | None,
    extension_executor: Callable[[typing.Any, xr.DataArray], xr.DataArray] | None,
    extension_loader_executor: Callable[[FileLoadSource], typing.Any] | None,
    authorize: ExecutionAuthorizer | None,
    capture: _CaptureInput | None,
    files: FileReads | None = None,
    collect_resolved: bool,
    input_store: ReplayStore | None,
) -> tuple[xr.DataArray, ToolProvenanceSpec, dict[int, xr.DataArray]]:
    boundaries = {
        id(boundary.original): boundary for boundary in graph.input_boundaries
    }
    refreshed: dict[int, ScriptInput] = {}
    source_producers: dict[int, ToolProvenanceSpec | None] = {}
    resolved_data: dict[int, xr.DataArray] = {}
    events: dict[str, list[tuple[typing.Any, ToolProvenanceSpec | None]]] = {}
    for boundary in graph.input_boundaries:
        events.setdefault(boundary.raw_key, []).append((boundary, None))
        for key, source in boundary.sources:
            events.setdefault(key, []).append((boundary, source))

    def rebuilt(current: ToolProvenanceSpec) -> ToolProvenanceSpec:
        completed: dict[int, ToolProvenanceSpec] = {}
        pending = [(current, False)]
        while pending:
            owner, leaving = pending.pop()
            identity = id(owner)
            if owner._recording is not None:
                completed[identity] = owner
                continue
            if leaving:
                inputs = []
                for item in owner.replay_inputs:
                    replacement = refreshed.get(id(item))
                    boundary = boundaries.get(id(item))
                    if replacement is None and boundary is not None:
                        producer = boundary.provenance_spec
                        nested = None if producer is None else completed[id(producer)]
                        replacement = boundary.refreshed.model_copy(
                            update={
                                "provenance_spec": None
                                if nested is None
                                else nested.model_dump(mode="json")
                            }
                        )
                    inputs.append(item if replacement is None else replacement)
                completed[identity] = owner.with_replay_inputs(inputs)
                continue
            if identity in completed:
                continue
            pending.append((owner, True))
            for item in reversed(owner.replay_inputs):
                boundary = boundaries.get(id(item))
                if (
                    id(item) not in refreshed
                    and boundary is not None
                    and boundary.provenance_spec is not None
                ):
                    pending.append((boundary.provenance_spec, False))
        return completed[id(current)]

    def on_value(key: str, data: xr.DataArray) -> None:
        # Multiple slots can select different regions of this one producer.
        # Share the raw checkpoint, leaving each selection independent.
        captured: dict[tuple[str, str | None], str] = {}
        uses = events.get(key, ())
        for boundary, source in uses:
            identity = id(boundary.original)
            if source is None:
                producer = (
                    None
                    if boundary.provenance_spec is None
                    else rebuilt(boundary.provenance_spec)
                )
                item = boundary.refreshed
                if boundary.capture_raw or boundary.provenance_spec is not None:
                    item = item.model_copy(
                        update={
                            "provenance_spec": None
                            if producer is None
                            else producer.model_dump(mode="json")
                        }
                    )
                if boundary.sources and capture is not None:
                    source_producers[identity] = (
                        item.parsed_provenance_spec()
                        if input_store is None
                        else input_store.input_producer(item)
                    )
                if boundary.value_role == "resolved":
                    if boundary.capture_resolved and capture is not None:
                        selected = item.model_copy(
                            update={
                                "revision_id": item.resolved_revision_id,
                                "source_spec": None,
                                "fallback_role": "raw",
                            }
                        )
                        selected_id = capture(
                            data, selected, boundary.original.resolved_revision_id
                        )
                        item = item.model_copy(
                            update={"resolved_revision_id": selected_id}
                        )
                    refreshed[identity] = item
                    if collect_resolved:
                        resolved_data[identity] = data.copy(deep=True)
                    continue
                item = item.model_copy(update={"resolved_revision_id": None})
                if boundary.capture_raw and capture is not None:
                    previous = boundary.original.revision_id
                    # Inline programs can override the same recorded producer.
                    if previous is None or len(uses) == 1:
                        raw_id = capture(data, item, previous)
                    else:
                        slot = (
                            previous,
                            None if producer is None else producer.model_dump_json(),
                        )
                        if slot not in captured:
                            captured[slot] = capture(data, item, previous)
                        raw_id = captured[slot]
                    item = item.model_copy(update={"revision_id": raw_id})
                    if boundary.original.producer_revision_id is not None:
                        item = item.model_copy(update={"provenance_spec": None})
                if not boundary.sources:
                    item = item.model_copy(
                        update={"resolved_revision_id": item.revision_id}
                    )
                    if collect_resolved:
                        resolved_data[identity] = data.copy(deep=True)
                refreshed[identity] = item
            else:
                item = refreshed[identity]
                previous = item.resolved_revision_id or item.revision_id
                selected_id = None
                if capture is not None:
                    producer = compose_full_provenance(
                        source_producers[identity], source
                    )
                    selected = item.model_copy(
                        update={
                            "revision_id": previous,
                            "resolved_revision_id": None,
                            "source_spec": None,
                            "fallback_role": "raw",
                            "provenance_spec": None
                            if producer is None
                            else producer.model_dump(mode="json"),
                        }
                    )
                    selected_id = capture(
                        data, selected, boundary.original.resolved_revision_id
                    )
                refreshed[identity] = item.model_copy(
                    update={"resolved_revision_id": selected_id}
                )
                if collect_resolved:
                    resolved_data[identity] = data.copy(deep=True)

    output = execute_replay_graph(
        graph,
        cache=cache,
        extension_executor=extension_executor,
        extension_loader_executor=extension_loader_executor,
        authorize=authorize,
        files=files,
        _on_value=on_value,
    )
    return output, rebuilt(spec), resolved_data


def rebuild_script_provenance(
    spec: typing.Any,
    *,
    live_input_resolver: LiveInputResolver | None = None,
    input_store: ReplayStore | None = None,
    cache: dict[str, xr.DataArray] | None = None,
    extension_executor: Callable[[typing.Any, xr.DataArray], xr.DataArray]
    | None = None,
    extension_loader_executor: Callable[[FileLoadSource], typing.Any] | None = None,
    files: FileReads | None = None,
    authorize: ExecutionAuthorizer | None = None,
    _capture_input_revision: _CaptureInput | None = None,
) -> tuple[xr.DataArray, typing.Any]:
    parsed = parse_tool_provenance_spec(spec)
    if parsed is None or parsed.kind != "script":
        raise ReplayGraphError("Selected provenance is not script-derived")
    graph = compile_replay_graph(
        parsed,
        live_input_resolver=live_input_resolver,
        trusted_user_code=True,
        input_store=input_store,
        structured_file_replay=True,
    )
    _validate_replay_graph_file_sources(graph)
    data, rebuilt, _resolved = _execute_rebuilt_graph(
        graph,
        parsed,
        cache=cache,
        extension_executor=extension_executor,
        extension_loader_executor=extension_loader_executor,
        files=files,
        authorize=authorize,
        capture=_capture_input_revision,
        collect_resolved=False,
        input_store=input_store,
    )
    return data, rebuilt


def rebuild_script_inputs(
    script_inputs: Sequence[ScriptInput],
    *,
    live_input_resolver: LiveInputResolver | None = None,
    input_store: ReplayStore | None = None,
    cache: dict[str, xr.DataArray] | None = None,
    allow_recorded: bool = True,
    files: FileReads | None = None,
    extension_executor: Callable[[typing.Any, xr.DataArray], xr.DataArray]
    | None = None,
    extension_loader_executor: Callable[[FileLoadSource], typing.Any] | None = None,
    authorize: ExecutionAuthorizer | None = None,
    _capture_input_revision: _CaptureInput | None = None,
) -> tuple[dict[str, xr.DataArray], tuple[ScriptInput, ...]]:
    """Resolve named inputs in one graph and stage their exact checkpoints."""
    if not script_inputs:
        return {}, ()
    names = tuple(item.name for item in script_inputs)
    if len(set(names)) != len(names):
        raise ReplayGraphError("Duplicate named provenance input")
    resolve_live = _memoized_live_input_resolver(live_input_resolver)
    if not allow_recorded:
        for item in script_inputs:
            if resolve_live is None or resolve_live(item) is None:
                raise ReplayGraphError(f"{item.label} is not available in this Manager")
    spec = ToolProvenanceSpec(
        kind="script",
        start_label="Resolve source inputs",
        active_name=names[0],
        primary_input=names[0],
        script_inputs=tuple(script_inputs),
    )
    graph = compile_replay_graph(
        spec,
        live_input_resolver=resolve_live,
        trusted_user_code=True,
        input_store=input_store,
        structured_file_replay=True,
    )
    _validate_replay_graph_file_sources(graph)
    _data, rebuilt, resolved = _execute_rebuilt_graph(
        graph,
        spec,
        cache=cache,
        extension_executor=extension_executor,
        extension_loader_executor=extension_loader_executor,
        authorize=authorize,
        capture=_capture_input_revision,
        collect_resolved=True,
        files=files,
        input_store=input_store,
    )
    return (
        {item.name: resolved[id(item)] for item in script_inputs},
        rebuilt.script_inputs,
    )
