"""Execution and trust handling for ImageTool provenance replay."""

from __future__ import annotations

import functools
import pathlib
import typing
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import xarray as xr

import erlab
from erlab._code_trust import execution_capability_allows
from erlab._provenance._checkpoint import (
    FileReads,
    FileVersion,
    detach_borrowed,
    editable_data,
)
from erlab._provenance._document import (
    RecordedHistory,
    detached_script,
    script_input_revisions,
)
from erlab._provenance._files import (
    _load_file_source_data,
    _read_file,
    _registered_local_callable_loader,
)
from erlab._provenance._model import (
    FileLoadSource,
    FileLoadSourceStatus,
    FileReplayCall,
    ScriptInput,
    ToolProvenanceSpec,
    compose_full_provenance,
    has_file_load_source,
    operation_context,
    parse_tool_provenance_spec,
)
from erlab._provenance._records import (
    Application,
    EarlierStep,
    FileLoad,
    FileSource,
    Follow,
    Pin,
    Recipe,
    script_input_binding,
    script_input_declarations,
)
from erlab._provenance._replay import (
    LiveInputResolver,
    ReplayGraphError,
    ReplayNode,
    ReplayStore,
    ResolvedReplayInput,
    _memoized_by_identity,
    _ProgramBuilder,
    _read_program,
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

if typing.TYPE_CHECKING:
    from collections.abc import Mapping
    from contextlib import AbstractContextManager, ExitStack

    from erlab._code_trust import CodeTrustEntry
    from erlab._provenance._files import SessionFile
    from erlab._provenance._graph import ProvenanceGraph, _Action, _ReloadScope
    from erlab._provenance._model import ScriptInputDataRole, ToolProvenanceOperation
    from erlab._provenance._operations import ExtensionRoutineOperation
    from erlab._provenance._records import (
        Binding,
        DeclaredInput,
        DisplayFilter,
        RoutineSource,
    )
    from erlab._provenance._replay import ReplayInputBoundary
    from erlab._provenance._revisions import _ProvenanceRevisionStore
    from erlab.extensions._api import _CapabilityStatus

    _CapabilityStatusResolver = Callable[
        [str, str, typing.Literal["routine", "loader"], str], _CapabilityStatus
    ]


ExecutionAuthorizer = Callable[[tuple[typing.Any, ...]], object | None]
_CaptureInput = Callable[[xr.DataArray, ScriptInput, str | None], str]


@dataclass(frozen=True)
class ReplayResult:
    data: xr.DataArray
    provenance_spec: ToolProvenanceSpec
    revisions: _ProvenanceRevisionStore | None = None
    selection: tuple[DeclaredInput, xr.DataArray] | None = None
    seed: xr.DataArray | None = None

    def commit_revisions(self, store: _ProvenanceRevisionStore) -> None:
        if self.revisions is not None:
            store.merge(self.revisions)


class ReplayResources(typing.Protocol):
    """Physical inputs and approval locations for recorded programs."""

    def initial_file(self, uid: str) -> SessionFile | None: ...

    def compute_threshold(self) -> int: ...
    def initial_filter(self, uid: str) -> DisplayFilter | None: ...
    def initial_program(
        self, uid: str, *, displayed: bool = False
    ) -> ToolProvenanceSpec | None: ...
    def extension_problem(
        self,
        script: str,
        digest: str,
        kind: typing.Literal["routine", "loader"],
        name: str,
    ) -> str | None: ...
    def file_problem(self, spec: ToolProvenanceSpec, label: str) -> str | None: ...
    def editor_inputs(self, uid: str) -> tuple[ScriptInput, ...] | None: ...
    def editor_busy(self, uid: str) -> bool: ...
    def window_loaded(self, uid: str) -> bool: ...
    def open_window(self, uid: str) -> bool: ...
    def apply_editor_inputs(
        self,
        uid: str,
        resolved: dict[str, xr.DataArray],
        refreshed: tuple[ScriptInput, ...],
        publish: Callable[[ProvenanceGraph | None], AbstractContextManager[None]],
    ) -> bool: ...
    def prepare_inputs(self) -> AbstractContextManager[ExitStack]: ...
    def choose_destination(
        self, updates: Mapping[str, xr.DataArray], targets: tuple[str, ...]
    ) -> typing.Literal["replace"] | dict[str, str] | None: ...
    def show_reload_problem(self, problem: str) -> None: ...
    def update(
        self,
        uid: str,
        *,
        automatic: bool = False,
        if_needed: bool = False,
        continuations: tuple[str, ...] = (),
    ) -> bool: ...
    def validate_image(self, data: xr.DataArray) -> None: ...
    def capture_source(self, uid: str, undo: ExitStack) -> str: ...
    def input_ndim(self, uid: str) -> int | None: ...
    def replay_seed(self, uid: str) -> xr.DataArray | None: ...
    def initial_data(self, uid: str, role: ScriptInputDataRole) -> xr.DataArray: ...
    def input_label(self, binding: Follow) -> str: ...
    def reader_revision(self, uid: str, role: ScriptInputDataRole) -> str: ...
    def holds_checkpoint(self, uid: str, key: str) -> bool: ...
    def observe_input(self, uid: str, undo: ExitStack) -> None: ...
    def output_operations(
        self, uid: str, output: str
    ) -> tuple[ToolProvenanceOperation, ...] | None: ...
    def read_output(
        self, uid: str
    ) -> tuple[xr.DataArray, ToolProvenanceSpec | None] | None: ...
    def replay_loader(self, source: FileLoadSource) -> typing.Any: ...
    def replay_sources(
        self,
    ) -> AbstractContextManager[
        tuple[Callable[[], None], Callable[[ExitStack], None]]
    ]: ...
    def locate_program(
        self,
        owner: str,
        spec: ToolProvenanceSpec,
        entries: tuple[CodeTrustEntry, ...],
        skip: Callable[[ScriptInput], bool],
        *,
        window: bool = False,
    ) -> tuple[CodeTrustEntry, ...]: ...


def _memoized_live_input_resolver(
    resolver: LiveInputResolver | None,
) -> LiveInputResolver | None:
    """Cache one live-input decision for each exact input object."""
    return None if resolver is None else _memoized_by_identity(resolver)


class _NativeProgram(_ProgramBuilder):
    """Admit saved inputs and statements directly to the native evaluation plan."""

    def __init__(
        self,
        spec: ToolProvenanceSpec,
        *,
        trusted_user_code: bool = True,
        validate: bool = False,
        external_inputs: Mapping[str, xr.DataArray] | None = None,
        live_input_resolver: LiveInputResolver | None = None,
        input_store: ReplayStore | None = None,
        files: FileReads | None = None,
        cache: dict[str, xr.DataArray] | None = None,
        extension_loader_executor: Callable[[FileLoadSource], typing.Any] | None = None,
    ):
        super().__init__(trusted_user_code=trusted_user_code)
        self.steps: list[tuple[tuple[Binding, ...], _Action]] = []
        self.images: set[Binding] = set()
        self.entries: list[CodeTrustEntry] = []
        self.borrowed: list[xr.DataArray] = []
        self.capture: _InputCapture | None = None
        self.files = FileReads() if files is None else files
        self.verify = files is None
        self.validate = validate
        self.cache = cache
        self.destinations: dict[str, dict[str, xr.DataArray]] = {}
        self.loader = extension_loader_executor
        self.position = 0
        _read_program(
            self,
            spec,
            structured_file_replay=True,
            external_inputs=external_inputs,
            live_input_resolver=live_input_resolver,
            input_store=input_store,
        )

    def _emit(self, node: ReplayNode) -> None:
        from erlab._provenance._graph import _LegacyApplication, _PythonStep

        key = node.key
        position = self.position
        if node.kind != "image":
            self.position += 1
        if node.kind == "setup":
            return
        payload = node.payload
        backing = payload.get("backing")
        source = payload.get("load_source")
        cache = self.cache
        if self.validate and source is not None:
            _require_file_load_source(source)
        if backing is not None:
            self.files.record(backing)
        elif source is not None:
            self.files.watch(source.path)
            if node.kind == "file_load" and cache is None:
                cache = self.files.shared_scans.get(source.path)

        action: _Action
        if cache is not None and node.cacheable and key in cache:
            self.borrowed.append(cache[key])
            self.steps.append(((Pin(key),), (key, cache[key].copy(deep=False))))
            return
        if cache is not None and node.cacheable:
            self.destinations[key] = cache
        self.entries.extend(
            provenance_replay_node_code_trust_entries(
                node, location_prefix=f"runtime/nodes/{position}"
            )
        )
        if node.kind == "live_input":
            data = payload["data"]
            self.borrowed.append(data)
            action = key, data.copy(deep=False)
        elif node.kind == "file_load":
            loader = self.loader
            load_source = payload["load_source"]

            def load() -> xr.DataArray:
                with operation_context("Load file"):
                    return _load_file_source_data(
                        load_source, backing=backing, extension_loader_executor=loader
                    )

            action = key, load
        elif node.kind in {"image", "relay", "source_view"}:
            action = Pin(node.parents[0])
            if node.kind == "image":
                self.images.add(Pin(key))
        elif node.kind == "operation":
            action = Application.from_inputs(
                payload["operation"],
                (("data", node.parents[0]), *payload.get("input_bindings", ())),
            )
            if payload.get("legacy_parent_context") and not payload.get(
                "input_bindings"
            ):
                action = _LegacyApplication(
                    action.operation, action.operands, Pin(node.parents[1])
                )
        elif node.kind == "script":
            action = _PythonStep(
                payload["codes"],
                payload["active_name"],
                tuple((name, Pin(parent)) for name, parent in payload["bindings"]),
                payload.get("shared_inputs", {}),
                self.trusted_user_code,
            )
        else:
            raise ReplayGraphError(f"Unsupported input {node.kind!r}")
        self.steps.append(((Pin(key),), action))

    def accept(self, key: str, data: xr.DataArray) -> None:
        if key in self.destinations:
            self.destinations[key][key] = data.copy(deep=False)
            self.borrowed.append(data)
        if self.capture is not None and key in self.capture.keys:
            self.capture.accept(key, data)

    def evaluate(
        self,
        *,
        routine_source: RoutineSource | None,
        authorize: ExecutionAuthorizer | None,
        authorization: object | None = None,
    ) -> xr.DataArray:
        output = self.run(routine_source, authorize, authorization)
        return detach_borrowed(output, self.borrowed)

    def run(
        self,
        routine_source: RoutineSource | None,
        authorize: ExecutionAuthorizer | None,
        authorization: object | None = None,
    ) -> xr.DataArray:
        """Run the program. Only a result that leaves this module needs a copy."""
        from erlab._provenance._graph import ProvenanceGraph, _Plan

        if self.output_key is None:
            raise ReplayGraphError("The program has no output")
        entries = tuple(self.entries)
        if entries and authorization is None and authorize is not None:
            authorization = authorize(entries)
        if entries and not execution_capability_allows(authorization, entries):
            raise ReplayGraphError("Recorded Python code is not trusted")
        graph = ProvenanceGraph(
            authorize=lambda _: authorization, routine_source=routine_source
        )
        plan = _Plan(
            requested=(Pin(self.output_key),),
            mode="displayed",
            steps=tuple(self.steps),
            images=self.images,
            temporary=True,
            program=self,
        )
        result = graph._evaluate(plan, files=self.files)
        if self.verify:
            self.files.verify()
        return result.values[plan.root][1]


def _replay(
    spec: ToolProvenanceSpec,
    *,
    routine_source: RoutineSource | None = None,
    authorize: ExecutionAuthorizer | None = None,
    authorization: object | None = None,
    **inputs: typing.Any,
) -> xr.DataArray:
    return _NativeProgram(spec, **inputs).evaluate(
        routine_source=routine_source, authorize=authorize, authorization=authorization
    )


def replay_file_provenance(
    spec: typing.Any,
    *,
    cache: dict[str, xr.DataArray] | None = None,
    routine_source: RoutineSource | None = None,
    extension_loader_executor: Callable[[FileLoadSource], typing.Any] | None = None,
    files: FileReads | None = None,
    authorize: ExecutionAuthorizer | None = None,
) -> xr.DataArray:
    """Replay structured file provenance without executing generated Python."""
    try:
        program = _NativeProgram(
            spec,
            cache=cache,
            files=files,
            extension_loader_executor=extension_loader_executor,
        )
    except ReplayGraphError as exc:
        raise TypeError("Expected structured file provenance") from exc
    return program.evaluate(routine_source=routine_source, authorize=authorize)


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
    input_store: ReplayStore | None = None,
) -> bool:
    """Return whether a script can replay with the supplied input namespace."""
    try:
        parsed = parse_tool_provenance_spec(spec)
        if parsed is None or parsed.kind != "script":
            return False
        _reserved_names_from_spec(
            parsed,
            _ReplayInputs(input_store),
            external_input_names=external_input_names or (),
            live_input_resolver=_memoized_live_input_resolver(live_input_resolver),
        )
        _validate_script_provenance(
            parsed.as_bound_script(),
            external_input_names=external_input_names,
            strict_replay_code=not allow_code,
        )
    except (ReplayGraphError, TypeError, ValueError):
        return False
    return True


def reload_provenance(
    document: ToolProvenanceSpec,
    threshold_mb: int,
    *,
    authorize: ExecutionAuthorizer | None,
    routine_source: RoutineSource | None = None,
    extension_loader_executor: Callable[[FileLoadSource], typing.Any] | None = None,
    files: FileReads | None = None,
) -> tuple[xr.DataArray, ToolProvenanceSpec | None]:
    """Admit saved file calculations to the graph as fresh frames."""
    from erlab._provenance._files import (
        _capture_loader_file,
        _file_loader,
        _resolve_load_func,
        native_file_call,
        restored_loader,
    )
    from erlab._provenance._graph import (
        CheckpointProgram,
        CheckpointStep,
        ProvenanceGraph,
        _Plan,
        _StoredRevision,
    )

    recorded = document._recording
    if recorded is None and document.kind != "file":
        return replay_script_provenance(
            document,
            {},
            files=files,
            routine_source=routine_source,
            extension_loader_executor=extension_loader_executor,
            authorize=authorize,
        ), None

    source = document.file_load_source
    cache = None
    cache_key = ""

    def read(
        origin: FileSource, call: FileReplayCall
    ) -> xr.DataArray | tuple[xr.DataArray, FileVersion]:
        if recorded is not None:
            return _read_file(origin, call, require_version=True)
        if source is None:
            raise ValueError("A file calculation needs a source.")
        backing = None
        if native_file_call(call) is not None:
            loader, kwargs, _ = _file_loader(call)
            backing = _capture_loader_file(origin.path, loader, kwargs)
        if cache is not None and cache_key in cache:
            value = cache[cache_key]
        else:
            with operation_context("Load file"):
                value = _load_file_source_data(
                    source.model_copy(update={"replay_call": call}),
                    backing=backing,
                    extension_loader_executor=extension_loader_executor,
                )
            if cache is not None:
                cache[cache_key] = value
        return value if backing is None else (value, backing)

    graph = ProvenanceGraph(
        read_file=read, authorize=authorize, routine_source=routine_source
    )
    steps: list[tuple[tuple[Binding, ...], _Action]] = []
    if recorded is not None:
        ((root, name),) = recorded.roots.items()
    else:
        if source is None or source.replay_call is None:
            raise ValueError("Reload needs a structured file loader.")
        call = native_file_call(source.replay_call) or source.replay_call
        if any(saved.legacy_context for saved in document.steps):
            # Schema-v2 operations can read the initial array of the whole stage.
            return replay_file_provenance(
                document,
                files=files,
                routine_source=routine_source,
                extension_loader_executor=extension_loader_executor,
                authorize=authorize,
            ), document
        name = document.active_name or "derived"
        root = "file"
        load = FileLoad(graph.file_source(source.path), call.loader_call())
        if files is not None and call.kind != "extension_loader":
            cache = files.shared_scans.get(source.path)
            if cache is not None:
                cache_key = load._captured.model_dump_json()
        steps.append(((EarlierStep(root),), load))
        for index, saved in enumerate(document.steps):
            recipe = Recipe.bind(saved.operation, EarlierStep(root))
            root = str(index)
            steps.append(((EarlierStep(root),), recipe))
    sources = {}
    images: set[Binding] = set()
    # Every saved revision is an earlier step. Only the graph assigns new
    # revisions, including any image views needed by branches with raw chunks.
    for row in recorded.lineage(root) if recorded is not None else ():
        key = row.revision_id
        binding = EarlierStep(key)
        producer = row.producer
        step: Recipe | FileLoad | CheckpointStep
        if isinstance(producer, Application):
            step = Recipe._from_snapshot(
                producer.operation,
                tuple((arg.slot, EarlierStep(k)) for arg, k in producer.operands),
                origins=producer.recipe_origins(),
                code_owner=producer.code_owner,
            )
            if row.image_cast is not None:
                images.add(binding)
        elif isinstance(producer, FileLoad) and row.backing is not None:
            step = producer
        elif recorded is not None and key in recorded.scripts:
            program = recorded.scripts[key]
            inputs = tuple(
                (k, EarlierStep(k))
                for k in script_input_revisions(program)
                if k in recorded.revisions
            )
            spec = detached_script(program, {k: k for k, _ in inputs})
            sources[key] = _StoredRevision(row, key, None, None, ())
            step = CheckpointStep(
                inputs,
                CheckpointProgram(
                    None, key, key, True, tuple((k, Pin(k), ref) for k, ref in inputs)
                ),
                spec,
            )
        else:
            raise ValueError("Reload needs a file for every recorded input.")
        steps.append(((binding,), step))

    plan = _Plan(
        requested=(EarlierStep(root),),
        mode="reload",
        steps=tuple(steps),
        sources=sources,
        images=images,
        threshold=threshold_mb,
        temporary=True,
        shared_scan=None if cache is None else (cache, "chunk:" + cache_key),
    )
    result = graph._evaluate(plan, files=files)
    if files is None:
        result.files.verify()
    key, data = result.values[plan.root]
    rows = tuple(stored.record for stored in result.revisions.values())
    if recorded is None and source is not None:
        # A released linear document has no file version. Keep its loader
        # and labels, and serialize only the choices the graph accepted.
        first, *rest = rows
        call = first.file_call()
        accepted = []
        for row in rest:
            applied = row.producer
            if isinstance(applied, Application) and not applied.is_source_view:
                original = document.steps[int(result.previous[row.revision_id])]
                accepted.append(
                    original.model_copy(update={"operation": applied.operation})
                )
            if row.computed:
                call = call.model_copy(update={"computed_after": len(accepted)})
        seed, code = document.seed_code, source.load_code
        if source.replay_call != call and call.kind != "extension_loader":
            resolved = _resolve_load_func(
                restored_loader((call.target, call.kwargs, call.selection)),
                previous=call,
            )
            if resolved is not None and call.selection.kind != "parsed_index":
                path = pathlib.Path(source.path)
                seed = resolved.load_code(path, assign=name)
                code = resolved.load_code(path, assign="data")
        return data, document.model_copy(
            update={
                "steps": tuple(accepted),
                "seed_code": seed,
                "file_load_source": source.model_copy(
                    update={"replay_call": call, "load_code": code}
                ),
            }
        )
    history = RecordedHistory.capture(
        rows,
        {key: name},
        input_names={
            new: recorded.input_names[old]
            for new, old in result.previous.items()
            if recorded is not None and old in recorded.input_names
        },
        scripts={k: p.spec for k, p in result.programs.items() if p.spec is not None},
    )
    return data, history.as_spec()


def replay_script_provenance(
    spec: typing.Any,
    inputs: Mapping[str, xr.DataArray],
    *,
    routine_source: RoutineSource | None = None,
    extension_loader_executor: Callable[[FileLoadSource], typing.Any] | None = None,
    files: FileReads | None = None,
    authorize: ExecutionAuthorizer | None = None,
) -> xr.DataArray:
    """Execute script provenance from already resolved input arrays."""
    try:
        return _replay(
            spec,
            external_inputs=inputs,
            routine_source=routine_source,
            extension_loader_executor=extension_loader_executor,
            files=files,
            authorize=authorize,
        )
    except ReplayGraphError as exc:
        if "non-replayable" in str(exc):
            raise ValueError(str(exc)) from exc
        raise TypeError(str(exc)) from exc


class _InputCapture:
    """Accept input checkpoints as their values become available in the graph."""

    def __init__(
        self,
        boundaries: list[ReplayInputBoundary],
        capture: _CaptureInput | None,
        input_store: ReplayStore | None,
        collect_resolved: Sequence[ScriptInput] = (),
    ) -> None:
        self._capture = capture
        self._input_store = input_store
        self._collect_resolved = {id(item) for item in collect_resolved}
        self.resolved: dict[int, xr.DataArray] = {}
        self._inputs: dict[int, ScriptInput] = {}
        self._producers: dict[int, ToolProvenanceSpec | None] = {}
        self._events: dict[
            str, list[tuple[ReplayInputBoundary, ToolProvenanceSpec | None]]
        ] = {}
        for boundary in boundaries:
            self._events.setdefault(boundary.raw_key, []).append((boundary, None))
            for key, source in boundary.sources:
                self._events.setdefault(key, []).append((boundary, source))
        self.keys = self._events.keys()

    def spec(self, spec: ToolProvenanceSpec) -> ToolProvenanceSpec:
        if spec._recording is not None or not spec.replay_inputs:
            return spec
        return spec.with_replay_inputs(
            [self._inputs.get(id(item), item) for item in spec.replay_inputs]
        )

    def accept(self, key: str, data: xr.DataArray) -> None:
        uses = self._events[key]
        # Different selections can share the same raw checkpoint.
        captured: dict[tuple[str, str | None], str] = {}
        for boundary, source in uses:
            identity = id(boundary.original)
            if source is None:
                self._inputs[identity] = self._start(
                    boundary, data, captured if len(uses) > 1 else None
                )
            elif self._capture is not None:
                item = self._inputs[identity]
                producer = compose_full_provenance(self._producers[identity], source)
                selected = item.model_copy(
                    update={
                        "revision_id": item.resolved_revision_id or item.revision_id,
                        "resolved_revision_id": None,
                        "source_spec": None,
                        "fallback_role": "raw",
                        "provenance_spec": None
                        if producer is None
                        else producer.model_dump(mode="json"),
                    }
                )
                selected_id = self._capture(
                    data, selected, boundary.original.resolved_revision_id
                )
                self._inputs[identity] = item.model_copy(
                    update={"resolved_revision_id": selected_id}
                )
            if identity in self._collect_resolved and (
                not boundary.sources or source is boundary.sources[-1][1]
            ):
                self.resolved[identity] = data.copy(deep=True)

    def _start(
        self,
        boundary: ReplayInputBoundary,
        data: xr.DataArray,
        captured: dict[tuple[str, str | None], str] | None,
    ) -> ScriptInput:
        original = boundary.original
        item = boundary.refreshed
        producer = boundary.provenance_spec
        if producer is not None:
            producer = self.spec(producer)
            item = item.model_copy(
                update={"provenance_spec": producer.model_dump(mode="json")}
            )
        elif boundary.capture_raw:
            item = item.model_copy(update={"provenance_spec": None})

        if boundary.value_role == "resolved":
            if not boundary.capture_resolved or self._capture is None:
                return item
            selected = item.model_copy(
                update={
                    "revision_id": item.resolved_revision_id,
                    "source_spec": None,
                    "fallback_role": "raw",
                }
            )
            selected_id = self._capture(data, selected, original.resolved_revision_id)
            return item.model_copy(update={"resolved_revision_id": selected_id})

        if boundary.sources and self._capture is not None:
            self._producers[id(original)] = (
                item.parsed_provenance_spec()
                if self._input_store is None
                else self._input_store.input_producer(item)
            )
        item = item.model_copy(update={"resolved_revision_id": None})
        if boundary.capture_raw and self._capture is not None:
            # Keep file descriptions for checkpoint reuse. The containing input
            # already stores the code of an inline script.
            checkpoint = item
            if (
                original.provenance_spec is not None
                and producer is not None
                and producer.kind == "script"
            ):
                checkpoint = item.model_copy(update={"provenance_spec": None})
            previous = original.revision_id
            if previous is None or captured is None:
                raw_id = self._capture(data, checkpoint, previous)
            else:
                # Inline programs can override the same recorded producer.
                slot = (
                    previous,
                    None if producer is None else producer.model_dump_json(),
                )
                if slot not in captured:
                    captured[slot] = self._capture(data, checkpoint, previous)
                raw_id = captured[slot]
            item = item.model_copy(update={"revision_id": raw_id})
            if original.producer_revision_id is not None:
                item = item.model_copy(update={"provenance_spec": None})
        if boundary.sources:
            return item
        return item.model_copy(update={"resolved_revision_id": item.revision_id})


def replay_with_inputs(
    spec: typing.Any,
    *,
    live_input_resolver: LiveInputResolver | None = None,
    input_store: ReplayStore | None = None,
    cache: dict[str, xr.DataArray] | None = None,
    routine_source: RoutineSource | None = None,
    extension_loader_executor: Callable[[FileLoadSource], typing.Any] | None = None,
    files: FileReads | None = None,
    authorize: ExecutionAuthorizer | None = None,
    _capture_input_revision: _CaptureInput | None = None,
) -> tuple[xr.DataArray, typing.Any]:
    parsed = parse_tool_provenance_spec(spec)
    if parsed is None or parsed.kind != "script":
        raise ReplayGraphError("Selected provenance is not script-derived")
    program = _NativeProgram(
        parsed,
        live_input_resolver=live_input_resolver,
        input_store=input_store,
        cache=cache,
        extension_loader_executor=extension_loader_executor,
        files=files,
        validate=True,
    )
    capture = program.capture = _InputCapture(
        program.input_boundaries, _capture_input_revision, input_store
    )
    data = program.evaluate(routine_source=routine_source, authorize=authorize)
    return data, capture.spec(parsed)


def resolve_script_inputs(
    script_inputs: Sequence[ScriptInput],
    *,
    live_input_resolver: LiveInputResolver | None = None,
    input_store: ReplayStore | None = None,
    cache: dict[str, xr.DataArray] | None = None,
    allow_recorded: bool = True,
    files: FileReads | None = None,
    routine_source: RoutineSource | None = None,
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
    program = _NativeProgram(
        spec,
        live_input_resolver=resolve_live,
        input_store=input_store,
        cache=cache,
        extension_loader_executor=extension_loader_executor,
        files=files,
        validate=True,
    )
    capture = program.capture = _InputCapture(
        program.input_boundaries, _capture_input_revision, input_store, script_inputs
    )
    program.run(routine_source, authorize)
    return (
        {item.name: capture.resolved[id(item)] for item in script_inputs},
        capture.spec(spec).script_inputs,
    )


def recorded_input(
    store: _ProvenanceRevisionStore, script_input: ScriptInput
) -> ResolvedReplayInput | None:
    """Prefer an exact selected value to repeating its selection."""
    resolved_id = script_input.resolved_revision_id
    if resolved_id is not None and store.can_resolve(resolved_id):
        return ResolvedReplayInput(
            store.resolve_data(resolved_id), script_input, "resolved"
        )
    raw_id = script_input.revision_id
    if raw_id is not None and store.can_resolve(raw_id):
        raw = script_input
        if raw.fallback_role == "resolved":
            record = store.get(raw_id)
            producer = None if record is None else record.provenance_spec
            raw = raw.model_copy(
                update={
                    "fallback_role": "raw",
                    "provenance_spec": None
                    if producer is None
                    else producer.model_dump(mode="json"),
                }
            )
        return ResolvedReplayInput(store.resolve_data(raw_id), raw, "raw")
    return None


def reader_resolver(
    store: _ProvenanceRevisionStore,
    *,
    target_node_uid: str | None = None,
    prefer_recorded_revisions: bool = False,
    plan: InputPlan | None = None,
    staged: Mapping[Binding, tuple[str, xr.DataArray]] | None = None,
) -> LiveInputResolver:
    """Resolve an external reader or preview against accepted graph inputs."""
    graph = store.graph

    def resolve(item: ScriptInput) -> ResolvedReplayInput | None:
        if plan is not None:
            if (
                staged
                and (source := script_input_binding(item)) is not None
                and (selected := plan.operands.get(source)) is not None
                and not isinstance(selected, Follow)
            ):
                return program_input(item, selected, staged[selected])
            if (
                item.node_uid not in plan.live_uids
                and item.follow_source
                and store.has_input_producer(item)
            ):
                return None
        if prefer_recorded_revisions or not item.follow_source:
            saved = recorded_input(store, item)
            if saved is not None or not item.follow_source:
                return saved
        uid = item.node_uid
        if (
            graph is not None
            and uid is not None
            and uid != target_node_uid
            and graph.open_input(Follow(uid, item.data_role))
            and graph.input_ready(uid)
        ):
            refreshed = graph.named_input(
                uid,
                name=item.name,
                label=item.label,
                role=item.data_role,
                selection=item.parsed_source_spec(),
            )
            return ResolvedReplayInput(
                store.resolve_data(typing.cast("str", refreshed.revision_id)), refreshed
            )
        if not store.has_input_producer(item):
            return recorded_input(store, item)
        return None

    return _memoized_by_identity(resolve)


def program_input(
    item: ScriptInput, binding: Binding, value: tuple[str, xr.DataArray]
) -> ResolvedReplayInput:
    """Bind the input's selection to the raw revision supplied by this evaluation."""
    key, data = value
    uid = binding.entry_id if isinstance(binding, Follow) else None
    return ResolvedReplayInput(
        editable_data(data),
        item.model_copy(
            update={
                "node_uid": item.node_uid if isinstance(binding, Pin) else uid,
                "node_snapshot_token": None,
                "revision_id": key,
                "resolved_revision_id": None,
                "provenance_spec": None,
                "fallback_role": "raw",
            }
        ),
    )


def program_resolver(
    graph: ProvenanceGraph,
    store: _ProvenanceRevisionStore | None,
    planned: Mapping[Binding, Binding],
    values: Mapping[Binding, tuple[str, xr.DataArray]],
    *,
    reload: bool,
) -> LiveInputResolver:
    """Resolve each occurrence by its binding, including in nested programs."""

    def resolve(item: ScriptInput) -> ResolvedReplayInput | None:
        source: Binding | None = script_input_binding(item)
        if source is None and (key := item.producer_revision_id) is not None:
            source = Pin(key)
        binding = None if source is None else planned.get(source)
        if binding is not None and binding in values:
            return program_input(item, binding, values[binding])
        if isinstance(source, Follow) and graph.has_source(source.entry_id):
            raise ValueError("A named input changed. Try the update again.")
        if store is None:
            return None
        producer = store.input_producer(item)
        # Rebuild nested live programs. A plain scan stays fixed on Update.
        if (
            item.follow_source
            and producer is not None
            and (
                reload
                or (
                    producer.replay_inputs
                    and graph.resolve_inputs(
                        script_input_declarations(
                            producer.replay_inputs,
                            input_provenance_resolver=store.input_producer,
                        )
                    )
                )
            )
        ):
            return None
        saved = recorded_input(store, item)
        if saved is None and not reload and has_file_load_source(producer):
            raise ValueError(
                f"No saved scan for {item.name!r}. "
                "Choose Reload from disk to read the file."
            )
        return saved

    return _memoized_by_identity(resolve)


def replay_program(
    spec: ToolProvenanceSpec,
    store: _ProvenanceRevisionStore | None,
    resolve: LiveInputResolver,
    *,
    uid: str | None,
    routine_source: RoutineSource | None,
    host: ReplayResources | None,
    owner: str | None = None,
    authorize: ExecutionAuthorizer,
    files: FileReads | None,
) -> ReplayResult:
    """Stage the calculation and the exact revisions it read together."""

    def allow(entries: tuple[CodeTrustEntry, ...]) -> object | None:
        location = owner if owner is not None else uid
        if not entries or host is None or location is None:
            return authorize(entries)
        located = host.locate_program(
            location,
            spec,
            entries,
            lambda item: resolve(item) is not None,
            window=owner is None,
        )
        capability = authorize(located)
        if not execution_capability_allows(capability, entries):
            raise ReplayGraphError("Recorded Python code is not trusted")
        return capability

    revisions = store.stage() if store is not None else None
    data, rebuilt_spec = replay_with_inputs(
        spec,
        input_store=store,
        live_input_resolver=resolve,
        routine_source=routine_source,
        extension_loader_executor=None if host is None else host.replay_loader,
        authorize=allow,
        files=files,
        _capture_input_revision=None
        if store is None or revisions is None
        else functools.partial(
            store.capture_rebuilt_input,
            revisions,
            source_owner_uid=uid,
        ),
    )
    return ReplayResult(data, rebuilt_spec, revisions)


class InputPlan(typing.NamedTuple):
    script_inputs: tuple[ScriptInput, ...]
    editors: tuple[tuple[str, bool], ...]
    live_uids: frozenset[str]
    unavailable_reason: str | None
    operands: Mapping[Follow | EarlierStep, Binding]


def plan_inputs(
    graph: ProvenanceGraph,
    store: _ProvenanceRevisionStore,
    script_inputs: Sequence[ScriptInput],
    *,
    target_node_uid: str | None = None,
    allow_recorded: bool = True,
    mode: typing.Literal["replay", "recorded", "refresh", "reload"] = "replay",
    program: ToolProvenanceSpec | None = None,
    scope: _ReloadScope | None = None,
) -> InputPlan:
    """Find live and held inputs at an external boundary without reading arrays.

    The normal evaluation plans every native branch. Only an opaque editor
    can require another action before its output is available.
    """
    retained: dict[Follow | EarlierStep, Pin | EarlierStep] = {}
    editors: dict[str, bool] = {}
    operands: dict[Follow | EarlierStep, Binding] = {}
    nested = 0
    live: set[str] = set()
    visited: set[str] = set()
    visiting = set() if target_node_uid is None else {target_node_uid}

    def check_program(spec: ToolProvenanceSpec, label: str) -> str | None:
        if scope is not None:
            for operation in (
                store.history(spec) if spec._recording else spec.operations
            ):
                scope.check(operation)
            if scope.issue:
                return scope.issue
        if spec._recording is not None:
            return check_files(spec, label)
        if spec.kind == "file" or has_file_load_source(spec):
            if problem := graph.file_problem(spec, label, scope):
                return problem
            if spec.kind == "file":
                return None
        if spec.kind != "script":
            return f"{label} has no replayable recorded provenance."
        for item in spec.replay_inputs:
            if problem := check(item, False):
                return problem

        def resolved(item: ScriptInput) -> ResolvedReplayInput | None:
            if (item.follow_source and item.node_uid in live) or (
                store.has_input_value(item)
                and (
                    mode == "recorded"
                    or not item.follow_source
                    or not store.has_input_producer(item)
                )
            ):
                return ResolvedReplayInput(typing.cast("xr.DataArray", None), item)
            return None

        if not script_provenance_replayable(
            spec, allow_code=True, live_input_resolver=resolved, input_store=store
        ):
            return f"{label} contains code that cannot be replayed."
        return None

    def window(uid: str, reload: bool) -> str | None:
        nonlocal nested
        if uid in visiting:
            return "The named inputs contain a dependency cycle."
        visiting.add(uid)
        try:
            if scope is not None:
                scope.windows[uid] = None
            boundary = graph.reload_target(uid)
            if boundary != uid:
                if problem := window(boundary, reload):
                    return problem
            elif (inputs := graph.editor_inputs(uid)) is not None:
                if not inputs:
                    return "This tool does not have recorded source inputs."
                if not nested:
                    editors[uid] = reload or editors.get(uid, False)
                nested += 1
                for item in inputs:
                    if problem := check(item, reload):
                        return problem
                nested -= 1
            else:
                # Native inputs share one evaluation. Only an editor whose update
                # can outlive that evaluation needs a separate request first.
                for editor in graph.blocking_editors(uid):
                    if editor not in live and (problem := window(editor, False)):
                        return problem
                if reload and (problem := graph.reload_problem(uid, scope=scope)):
                    return problem
            live.add(uid)
        finally:
            visiting.remove(uid)
        return None

    def check_files(key: str | ToolProvenanceSpec, label: str) -> str | None:
        for path in store.file_paths(key):
            if scope is not None:
                scope.files[path] = None
            if not pathlib.Path(path).is_file():
                return f"The source file for {label} is not available:\n{path}"
        return None

    def check(item: ScriptInput, force: bool) -> str | None:
        if scope is not None and (selection := item.parsed_source_spec()):
            for operation in selection.operations:
                scope.check(operation)
            if scope.issue:
                return scope.issue
        binding = script_input_binding(item)
        if (
            binding is not None
            and mode in ("refresh", "reload")
            and (held := graph.retained_input(binding, reload=mode == "reload"))
            is not None
        ):
            retained[binding] = held
            if not nested:
                operands[binding] = held
            return None
        if (mode == "recorded" or not item.follow_source) and store.has_input_value(
            item
        ):
            return None
        if isinstance(binding, Follow):
            uid = binding.entry_id
            if uid in visiting:
                return "The named inputs contain a dependency cycle."
            if graph.open_input(binding):
                if not force and (uid in live or graph.input_ready(uid)):
                    live.add(uid)
                    return None
                if allow_recorded:
                    if (
                        not nested
                        and mode in ("refresh", "reload")
                        and not graph.needs_editor(uid)
                    ):
                        operands[binding] = binding
                    return window(uid, force)
        if not store.has_input_producer(item) and store.has_input_value(item):
            return None
        if not allow_recorded:
            return f"{item.label} is not available in this Manager."
        key = item.producer_revision_id
        if key is not None:
            if key in visited:
                return None
            visited.add(key)
            if store.has_native_producer(key):
                return check_files(key, item.label)
        producer = store.input_producer(item)
        if producer is None:
            return f"{item.label} has no recorded reload source."
        return check_program(producer, item.label)

    if program is not None:
        problem = check_program(program, "This result")
    else:
        problem = None
        for item in script_inputs:
            if problem := check(item, mode == "reload"):
                break
    if (
        problem is None
        and mode == "reload"
        and any(isinstance(item, EarlierStep) for item in retained.values())
    ):
        problem = graph.retained_reload_problem(retained.values(), scope)
    return InputPlan(
        tuple(script_inputs),
        tuple(editors.items()),
        frozenset(live),
        problem,
        operands,
    )
