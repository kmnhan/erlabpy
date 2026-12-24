"""Data records for the ImageTool provenance graph."""

from __future__ import annotations

import copy
import keyword
import typing
from dataclasses import dataclass, field

import xarray as xr

from erlab._provenance._checkpoint import editable_data, readonly_data
from erlab._provenance._settings import ExecutionSettings

if typing.TYPE_CHECKING:
    from collections.abc import Callable, Iterator, Mapping
    from contextlib import AbstractContextManager
    from pathlib import Path

    from erlab._provenance._checkpoint import FileVersion
    from erlab._provenance._model import (
        FileReplayCall,
        ScriptInputDataRole,
        ToolProvenanceOperation,
    )

    RoutineSource: typing.TypeAlias = Callable[
        [str, str, str], AbstractContextManager[tuple[Path, bytes]]
    ]


def check_id(identifier: object) -> None:
    if (
        not isinstance(identifier, str)
        or not identifier.strip()
        or "/" in identifier
        or "\x00" in identifier
        or identifier in {".", ".."}
    ):
        raise ValueError(f"Invalid provenance ID {identifier!r}")


def check_output_id(identifier: str) -> None:
    check_id(identifier)
    if identifier in {"source", "displayed"}:
        raise ValueError("A named tool output must have a distinct display ID")


HistoryStep: typing.TypeAlias = typing.Literal["operation", "file", "internal"]


@dataclass(frozen=True)
class Follow:
    """Follow the source, display or a named result of a tool."""

    entry_id: str
    role: ScriptInputDataRole = "displayed"
    output_id: str | None = None
    # A view of the primary result can have its own editable calculation.
    view_id: str | None = None

    def __post_init__(self) -> None:
        if self.role not in ("source", "displayed"):
            raise ValueError(f"Unknown ImageTool input role {self.role!r}")
        if self.output_id is not None and self.view_id is not None:
            raise ValueError("A view and a named array are distinct tool inputs")
        name = self.tool_output_id
        if name is not None:
            check_output_id(name)
            if self.role != "displayed":
                raise ValueError("A named tool output cannot follow the source role")

    @property
    def tool_output_id(self) -> str | None:
        return self.view_id if self.view_id is not None else self.output_id

    @property
    def selector(self) -> str:
        return self.output_id or self.role


@dataclass(frozen=True)
class Pin:
    """Use this exact data revision."""

    revision_id: str


@dataclass(frozen=True, eq=False)
class PendingRecipe:
    """A producer edit captured by Replace. Each snapshot is a distinct plan input."""

    recipe: Recipe | FileLoad


@dataclass(frozen=True)
class EarlierStep:
    """Consume this revision now. Refresh uses its captured edit, if any."""

    revision_id: str
    pending: PendingRecipe | None = None


Binding: typing.TypeAlias = Follow | Pin | EarlierStep


def _check_slots(operation: ToolProvenanceOperation, names: tuple[str, ...]) -> None:
    from erlab._provenance._model import _operation_is

    if _operation_is(operation, "script_code"):
        raise ValueError("A recorded calculation cannot contain a script")
    slots = ("data", *operation.input_slots())
    if (
        names != slots
        or len(set(slots)) != len(slots)
        or any(not slot.isidentifier() or keyword.iskeyword(slot) for slot in slots)
    ):
        raise ValueError("Bindings must match the ordered operation input slots")


_T = typing.TypeVar("_T")


@dataclass
class _Settings(typing.Generic[_T]):
    """Share a captured value until this owner hands out a writable reference."""

    value: _T
    exposed: bool = field(default=False, compare=False, repr=False)

    def editable(self) -> _T:
        if not self.exposed:
            self.value = copy.deepcopy(self.value)
            self.exposed = True
        return self.value

    def __deepcopy__(self, memo: dict[int, typing.Any]) -> _Settings[_T]:
        return _Settings(
            copy.deepcopy(self.value, memo) if self.exposed else self.value
        )


@dataclass(frozen=True, slots=True)
class InputOrigin:
    """The window and view used for one slot. An omitted slot is a fixed display."""

    slot: str
    role: ScriptInputDataRole
    entry_id: str | None = None

    def __post_init__(self) -> None:
        if self.role not in ("source", "displayed"):
            raise ValueError(f"Unknown ImageTool input role {self.role!r}")
        if self.entry_id is not None:
            check_id(self.entry_id)


def _fixed_origins(origins: tuple[InputOrigin, ...]) -> tuple[InputOrigin, ...]:
    """Keep source choices when a recipe stops following the original windows."""
    return tuple(
        InputOrigin(item.slot, "source") for item in origins if item.role == "source"
    )


def _input_origins(
    inputs: tuple[tuple[str, Binding], ...],
    recorded: tuple[InputOrigin, ...],
) -> tuple[InputOrigin, ...]:
    """Give a new window choice priority over a previously recorded input."""
    if not recorded and len(inputs) == 1 and not isinstance(inputs[0][1], Follow):
        return ()
    previous = {origin.slot: origin for origin in recorded}
    origins = []
    for slot, binding in inputs:
        if isinstance(binding, Follow):
            origins.append(InputOrigin(slot, binding.role, binding.entry_id))
        elif slot in previous:
            origins.append(previous[slot])
    return tuple(origins)


@dataclass(frozen=True)
class _RecipeData:
    execution: ExecutionSettings
    operation: ToolProvenanceOperation
    inputs: tuple[tuple[str, Binding], ...]
    origins: tuple[InputOrigin, ...]


@dataclass(frozen=True, init=False)
class Recipe:
    _settings: _Settings[_RecipeData]

    def __init__(
        self,
        operation: ToolProvenanceOperation,
        inputs: tuple[tuple[str, Binding], ...],
        *,
        execution: ExecutionSettings | None = None,
        origins: tuple[InputOrigin, ...] = (),
    ) -> None:
        self._set_snapshot(
            copy.deepcopy(operation),
            copy.deepcopy(inputs),
            execution or ExecutionSettings.capture(),
            origins,
        )

    def _set_snapshot(
        self,
        operation: ToolProvenanceOperation,
        inputs: tuple[tuple[str, Binding], ...],
        execution: ExecutionSettings,
        origins: tuple[InputOrigin, ...],
    ) -> None:
        from erlab._provenance._operations import ExtensionRoutineOperation

        _check_slots(operation, tuple(slot for slot, _ in inputs))
        if type(operation) is ExtensionRoutineOperation:
            execution = operation.effective_settings(execution)
        object.__setattr__(
            self,
            "_settings",
            _Settings(
                _RecipeData(
                    execution, operation, inputs, _input_origins(inputs, origins)
                )
            ),
        )

    @classmethod
    def _from_snapshot(
        cls,
        operation: ToolProvenanceOperation,
        inputs: tuple[tuple[str, Binding], ...],
        *,
        execution: ExecutionSettings,
        origins: tuple[InputOrigin, ...] = (),
    ) -> Recipe:
        """Bind an operation and operands already owned by the graph."""
        result = cls.__new__(cls)
        result._set_snapshot(operation, inputs, execution, origins)
        return result

    @property
    def _captured(self) -> _RecipeData:
        return self._settings.value

    @property
    def operation(self) -> ToolProvenanceOperation:
        """Return this recipe's editable operation, isolated from other snapshots."""
        return self._settings.editable().operation

    @property
    def inputs(self) -> tuple[tuple[str, Binding], ...]:
        bindings = self._captured.inputs
        if any(
            isinstance(b, EarlierStep) and b.pending is not None for _, b in bindings
        ):
            # Detach nested editable recipes before exposing their settings.
            return self._settings.editable().inputs
        return bindings

    @property
    def data_role(self) -> ScriptInputDataRole:
        """Which data to use when rebinding this step after Replace."""
        return next(
            (item.role for item in self._captured.origins if item.slot == "data"),
            "displayed",
        )

    def _with_inputs(self, inputs: tuple[tuple[str, Binding], ...]) -> Recipe:
        return self._from_snapshot(
            self._captured.operation,
            inputs,
            execution=self._captured.execution,
            origins=_fixed_origins(self._captured.origins),
        )

    @classmethod
    def bind(
        cls,
        operation: ToolProvenanceOperation,
        data: Binding,
        *,
        execution: ExecutionSettings | None = None,
        **inputs: Binding,
    ) -> Recipe:
        slots = operation.input_slots()
        if set(inputs) != set(slots):
            raise ValueError("Bindings must match the operation input slots")
        return cls(
            operation,
            (("data", data), *((slot, inputs[slot]) for slot in slots)),
            execution=execution,
        )


def recorded_operation(
    operation: ToolProvenanceOperation, settings: ExecutionSettings
) -> tuple[ToolProvenanceOperation, ExecutionSettings]:
    """Resolve worker defaults once, including calls inside a tool selection."""
    from erlab._provenance._operations import ExtensionRoutineOperation

    if type(operation) is ExtensionRoutineOperation:
        settings = operation.effective_settings(settings)
        options = settings.as_dict()
        if operation.execution_options != options:
            operation = operation.model_copy(update={"execution_options": options})
    return operation, settings


def _direct_operation(operation: ToolProvenanceOperation) -> bool:
    """Identify concrete calls that can read the input directly without options."""
    from erlab._provenance._operations import (
        ChunkOperation,
        DenoiseOperation,
        ExtensionRoutineOperation,
        IselOperation,
        QSelOperation,
        SelectCoordOperation,
        SelOperation,
    )

    # A registered routine installs its own settings in its interpreter.
    # A point selection must not copy unrelated metadata from the whole
    # scan. A nonzero qsel width also averages points in each interval.
    return type(operation) in (
        ChunkOperation,
        DenoiseOperation,
        ExtensionRoutineOperation,
        IselOperation,
        SelOperation,
        SelectCoordOperation,
    ) or (
        type(operation) is QSelOperation
        and not any(str(key).endswith("_width") for key in operation.kwargs)
    )


def _local_operands(
    operation: ToolProvenanceOperation,
    data: xr.DataArray,
    inputs: Mapping[str, xr.DataArray] | None,
) -> tuple[xr.DataArray, Mapping[str, xr.DataArray] | None]:
    """Give a local call private metadata and one view per distinct operand."""
    from erlab._provenance._calls import AssignmentOperation, CallOperation
    from erlab._provenance._model import _SourceViewOperation

    # External operations can write into an operand. Read-only calls
    # can share numeric buffers with the graph.
    isolate = (
        readonly_data
        if isinstance(
            operation, CallOperation | AssignmentOperation | _SourceViewOperation
        )
        else editable_data
    )
    if not inputs:
        return isolate(data), None

    private = {id(data): isolate(data)}
    for item in inputs.values():
        if id(item) not in private:
            private[id(item)] = isolate(item)
    return private[id(data)], {key: private[id(item)] for key, item in inputs.items()}


def apply_operation(
    operation: ToolProvenanceOperation,
    data: xr.DataArray,
    settings: ExecutionSettings,
    *,
    inputs: Mapping[str, xr.DataArray] | None = None,
    authorization: object | None = None,
    parent_data: xr.DataArray | None = None,
    routine_source: RoutineSource | None = None,
) -> xr.DataArray:
    """Use one execution policy for an operation in a graph, editor or replay."""
    from erlab._provenance._operations import (
        ArithmeticOperation,
        ClipOperation,
        ExtensionRoutineOperation,
        NormalizeOperation,
        UfuncOperation,
    )

    call, settings = recorded_operation(
        operation, settings if settings.options else ExecutionSettings.capture()
    )
    if type(call) is ExtensionRoutineOperation and routine_source is not None:
        from erlab.extensions._routine import run_recorded_routine

        # The catalog owns the approved bytes. Only this call can supply
        # the operand, arguments and result of the recorded operation.
        with routine_source(call.script_name, call.source_hash, call.routine_id) as (
            path,
            source,
        ):
            return run_recorded_routine(
                data,
                source=source,
                path=path,
                source_hash=call.source_hash,
                routine_id=call.routine_id,
                parameters=call.parameters,
                settings=settings,
            )
        raise RuntimeError("The routine source suppressed an execution error")

    if _direct_operation(call):
        return call.apply(data)

    # Another thread can change and restore the options between checks.
    # Keep only operations that bind their settings explicitly in this process.
    if type(call).option_independent:
        # Frozen operations can contain mutable indexers and options.
        # A worker already receives its own copy through serialization.
        call = copy.deepcopy(call)
        data, inputs = _local_operands(call, data, inputs)
        run = settings.run_local
    else:
        run = settings.run_isolated
    if inputs:
        return run(call.apply_with_inputs, data, inputs, authorization=authorization)

    keep = settings.keep_attrs
    if type(call) is ClipOperation:
        if call.keep_attrs is not None or keep is not None:
            if call.keep_attrs is None:
                call = call.model_copy(update={"keep_attrs": keep})
            return settings.run_local(call.apply, data)
    elif (type(call) is NormalizeOperation and call.mode in {"min", "minmax"}) or (
        (type(call) is ArithmeticOperation or type(call) is UfuncOperation)
        and call.scalar_dtype is None
    ):
        # Python scalars and unary operators preserve the grid. NumPy scalars
        # are array operands and can depend on arithmetic_broadcast.
        if keep is True:
            result = settings.run_local(call.apply, data)
            result.attrs = data.attrs
            for name, coord in data.coords.variables.items():
                if coord.attrs:
                    result.coords[name].attrs = coord.attrs
            return result
    else:
        if parent_data is not None:
            apply = call._schema_v2_call(
                parent_data=parent_data, authorization=authorization
            )
            return run(apply, data)
        if authorization is not None:
            trusted_apply = typing.cast("Callable[..., xr.DataArray]", call.apply)
            return run(trusted_apply, data, authorization=authorization)
        return run(call.apply, data)

    # Dropping attributes can affect coordinates, depending on the operator
    # and xarray release. Let xarray decide when there is metadata to lose.
    if data.attrs or any(coord.attrs for coord in data.coords.variables.values()):
        return settings.run_isolated(call.apply, data)
    return settings.run_local(call.apply, data)


@dataclass(frozen=True)
class Application:
    """One calculation. Each ordered slot gives one edge to the result."""

    operation: ToolProvenanceOperation
    inputs: tuple[tuple[str, str], ...]
    execution: ExecutionSettings = field(default_factory=ExecutionSettings.capture)
    origins: tuple[InputOrigin, ...] = ()

    def __post_init__(self) -> None:
        operation, execution = recorded_operation(self.operation, self.execution)
        object.__setattr__(self, "operation", operation)
        object.__setattr__(self, "execution", execution)
        _check_slots(self.operation, tuple(slot for slot, _ in self.inputs))
        for _, node in self.inputs:
            check_id(node)
        if self.origins:
            slots = {item.slot for item in self.origins}
            if len(slots) != len(self.origins) or not slots.issubset(dict(self.inputs)):
                raise ValueError("Recorded origins must refer to distinct input slots")

    def recorded_inputs(self) -> Iterator[tuple[InputOrigin, str]]:
        """Pair each revision with its own window and view in argument order."""
        origins = {item.slot: item for item in self.origins}
        for slot, key in self.inputs:
            yield origins.get(slot) or InputOrigin(slot, "displayed"), key

    def origin(self, slot: str) -> InputOrigin:
        for item in self.origins:
            if item.slot == slot:
                return item
        return InputOrigin(slot, "displayed")

    @property
    def data_role(self) -> ScriptInputDataRole:
        return self.origin("data").role

    @property
    def is_source_view(self) -> bool:
        from erlab._provenance._model import _SourceViewOperation

        return type(self.operation) is _SourceViewOperation

    def pinned_recipe(self) -> Recipe:
        """Start an independent edit with the exact operands of this application."""
        return Recipe._from_snapshot(
            self.operation,
            tuple((name, Pin(key)) for name, key in self.inputs),
            execution=self.execution,
            origins=_fixed_origins(self.origins),
        )

    @property
    def local_execution(self) -> ExecutionSettings:
        """Settings for the call itself. Worker calls carry their own options."""
        return (
            ExecutionSettings() if _direct_operation(self.operation) else self.execution
        )

    def apply(
        self,
        values: Mapping[str, xr.DataArray],
        *,
        routine_source: RoutineSource | None = None,
    ) -> xr.DataArray:
        from erlab._provenance._model import operation_context

        (_, primary), *others = self.inputs
        with operation_context(self.operation):
            result = apply_operation(
                self.operation,
                values[primary],
                self.execution,
                inputs={slot: values[node] for slot, node in others},
                routine_source=routine_source,
            )
            if not isinstance(result, xr.DataArray):
                raise TypeError("An operation must produce a DataArray")
        return result

    def code(self, names: Mapping[str, str], *, output_name: str) -> str:
        """Emit the applied step using names for its exact input revisions."""
        (_, primary), *others = self.inputs
        statement = self.operation.replay_code(
            names[primary],
            output_name=output_name,
            bound_inputs={slot: names[node] for slot, node in others},
            reserved_names=(*names.values(), output_name),
        )
        return self.local_execution.wrap_code(statement)


@dataclass(frozen=True)
class FileSource:
    source_id: str
    path: str

    def __deepcopy__(self, memo: dict[int, typing.Any]) -> FileSource:
        return self


@dataclass(frozen=True, init=False)
class FileLoad:
    """The file is a node. Loader settings and selection belong to the edge."""

    source: FileSource
    _settings: _Settings[FileReplayCall]

    def __init__(self, source: FileSource, call: FileReplayCall) -> None:
        object.__setattr__(self, "source", source)
        object.__setattr__(self, "_settings", _Settings(copy.deepcopy(call)))

    @property
    def _captured(self) -> FileReplayCall:
        return self._settings.value

    @property
    def call(self) -> FileReplayCall:
        """Return this load's editable call, isolated from other snapshots."""
        return self._settings.editable()

    @property
    def inputs(self) -> tuple[tuple[str, str], ...]:
        return (("file", self.source.source_id),)


@dataclass(frozen=True)
class DataRevision:
    revision_id: str
    producer: Application | FileLoad | None
    checkpointed: bool
    backing: FileVersion | None = None

    @property
    def history_output_name(self) -> str | None:
        """Return the default result name for a step or the end of a group."""
        producer = self.producer
        if isinstance(producer, Application):
            marker = producer.operation.group
            if marker is not None and marker.index != marker.size - 1:
                return None
            return (
                producer.operation._recorded_output_name()
                or producer.operation.preferred_replay_output_name()
                or "derived"
            )
        return None


def validate_tool_selection(
    operations: tuple[ToolProvenanceOperation, ...],
) -> tuple[ToolProvenanceOperation, ...]:
    """Reject scripts and multi-input operations before a saved tool can open."""
    if any(not op.live_applicable or op.input_slots() for op in operations):
        raise ValueError("A tool input requires a live selection")
    return operations


@dataclass(frozen=True)
class ToolInput:
    """One calculation operand before selection, including the next binding."""

    name: str
    source: Binding
    revision_id: str
    selection: tuple[ToolProvenanceOperation, ...] = ()
    primary: bool = False
    # Each pair identifies the view and operand that consume this scan.
    views: tuple[tuple[str, str], ...] = ()
    fixed_role: ScriptInputDataRole = "displayed"
    label: str = ""
    source_kind: typing.Literal["full_data", "public_data", "selection"] | None = None
    selection_settings: ExecutionSettings = field(default_factory=ExecutionSettings)

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("An input needs a name")
        check_id(self.revision_id)
        if isinstance(self.source, Follow):
            if self.source.tool_output_id is not None or self.fixed_role != "displayed":
                raise ValueError("A followed tool input needs a single source role")
        elif self.source.revision_id != self.revision_id:
            raise ValueError("A fixed tool input needs its recorded revision")
        if self.fixed_role not in ("source", "displayed"):
            raise ValueError("Unknown tool input role")
        validate_tool_selection(self.selection)
        if self.selection:
            if not self.selection_settings.options:
                object.__setattr__(
                    self, "selection_settings", ExecutionSettings.capture()
                )
            object.__setattr__(
                self,
                "selection",
                tuple(
                    recorded_operation(step, self.selection_settings)[0]
                    for step in self.selection
                ),
            )
        for view, slot in self.views:
            check_output_id(view)
            if not slot.isidentifier() or slot == "data" or keyword.iskeyword(slot):
                raise ValueError("Expected an additional output slot")

    @property
    def target(self) -> bool:
        """A separate target affects only its views, never the reference fit."""
        return not self.primary and bool(self.views)

    @property
    def role(self) -> ScriptInputDataRole:
        return self.source.role if isinstance(self.source, Follow) else self.fixed_role

    @property
    def node_uid(self) -> str | None:
        return self.source.entry_id if isinstance(self.source, Follow) else None

    @property
    def dependency(self) -> Follow | None:
        if isinstance(self.source, Follow) and not self.target:
            return self.source
        return None


@dataclass(frozen=True)
class ImageToolEntry:
    entry_id: str
    revision_id: str
    recipe: Recipe | FileLoad | None
    auto: bool
    # The source recipe regenerates this revision. A display filter consumes it.
    source_revision_id: str
    # Additional arrays accepted with the primary tool result. A mesh can have
    # different dimensions from the scan corrected in the same calculation.
    outputs: tuple[tuple[str, str], ...] = ()
    preview_unavailable: bool = False
    tracked_inputs: tuple[ToolInput, ...] = ()
    # A requested rerun can remain necessary even if every input reverts.
    tool_invalidation: typing.Literal["stale", "unavailable"] | None = None
    report_variables: tuple[str, ...] = ()
    # False permits refreshing the editor's inputs but requires an explicit run.
    recalculate: bool = True
