"""Recorded data dependencies and live input bindings for ImageTool."""

from __future__ import annotations

import copy
import functools
import itertools
import logging
import os
import pathlib
import struct
import tempfile
import threading
import typing
import uuid
import weakref
from collections import ChainMap, Counter
from collections.abc import Callable, Mapping
from concurrent.futures import CancelledError, Future
from contextlib import AbstractContextManager, ExitStack, contextmanager, nullcontext
from dataclasses import dataclass, field, replace
from graphlib import CycleError, TopologicalSorter

import numpy as np
import pydantic
import xarray as xr

from erlab._provenance._calculation import (
    Calculation,
    CalculationResult,
    CompletedCalculation,
)
from erlab._provenance._checkpoint import (
    FileReads,
    FileVersion,
    _copy_checkpoint_metadata,
    checkpoint_data,
    editable_data,
    has_deferred_variables,
    image_data,
    needs_image_cast,
    protected_data,
    readonly_data,
    same_input,
)
from erlab._provenance._model import FileLoadSource, failure_message, operation_context
from erlab._provenance._records import (
    Application,
    Binding,
    DataRevision,
    DeclaredInput,
    DisplayFilter,
    EarlierStep,
    FileLoad,
    FileSource,
    Follow,
    HistoryStep,
    ImageToolEntry,
    InputOrigin,
    PendingRecipe,
    Pin,
    Recipe,
    ToolInput,
    WatchedInput,
    _fixed_origins,
    check_id,
    check_output_id,
    recorded_operation,
)
from erlab._provenance._settings import ExecutionSettings
from erlab._provenance._trust import (
    calculation_code_trust_entries,
    selection_code_trust_entries,
)

if typing.TYPE_CHECKING:
    from collections.abc import Collection, Hashable, Iterable, Iterator, Sequence

    from erlab._code_trust import CodeTrustEntry
    from erlab._provenance._document import SelectedSteps, _ToolOperand
    from erlab._provenance._execution import (
        InputPlan,
        ReplayResources,
        ReplayResult,
        _NativeProgram,
    )
    from erlab._provenance._files import SessionFile, _FileInput, _PreparedInputData
    from erlab._provenance._metadata import (
        AcquisitionContextField,
        ContextResolution,
        MetadataCellEdit,
    )
    from erlab._provenance._model import (
        FileReplayCall,
        ReorderPlan,
        ScriptInput,
        ScriptInputDataRole,
        ToolOutputEdit,
        ToolProvenanceOperation,
        ToolProvenanceSpec,
        _ProvenanceReorderSection,
        _ProvenanceStepRef,
    )
    from erlab._provenance._operations import (
        ExtensionRoutineOperation,
        ImageToolSelectionSourceBinding,
        RenameOperation,
    )
    from erlab._provenance._operations._rows import CompletedFits
    from erlab._provenance._records import RoutineSource
    from erlab._provenance._revisions import (
        _BoundProvenanceRevision,
        _ProvenanceRevisionStore,
    )

    _ConfirmReload = Callable[[Sequence[str], Sequence[str]], bool]


DependencyStatus = typing.Literal["current", "changed", "missing"]


@dataclass(frozen=True, slots=True)
class ToolRequest:
    """The selected input revisions of one run, independent of the editor."""

    entry_id: str
    _inputs: tuple[ToolInput, ...]

    @property
    def inputs(self) -> tuple[ToolInput, ...]:
        # Frozen selection operations can contain dictionaries and arrays.
        return copy.deepcopy(self._inputs)


@dataclass(frozen=True, slots=True)
class _Work:
    """A pause in evaluation, independent of whether an editor is open."""

    request: ToolRequest
    calculation: Calculation | None
    completed: CompletedCalculation | CompletedFits | None = None
    future: Future[CalculationResult] = field(default_factory=Future)


@dataclass(slots=True)
class _ToolRun:
    request: ToolRequest
    pending: _PreparedUpdate
    future: Future[CalculationResult] | None = None
    cancel: threading.Event = field(default_factory=threading.Event)
    finished: Callable[[], None] | None = None


def tool_operands(
    inputs: Sequence[ToolInput], slots: Sequence[str]
) -> dict[str, ToolInput]:
    """Use the declared primary scan and additional operands in declaration order."""
    primary = [item for item in inputs if item.primary]
    rest = [item for item in inputs if not item.primary and not item.target]
    if len(primary) != 1 or len(rest) != len(slots):
        raise ValueError("The requested operands do not match the calculation")
    return dict(zip(("data", *slots), (*primary, *rest), strict=True))


def _tool_operations(
    operations: tuple[ToolProvenanceOperation, ...],
) -> tuple[ToolProvenanceOperation, ...]:
    if len(operations) == 1 and operations[0].group is None:
        return operations
    if not is_unary_group(operations):
        raise ValueError("An output needs one operation or a complete group")
    return operations


@dataclass(frozen=True)
class ToolOutputChange:
    """The effective fields changed in a single view. No arrays or recipes."""

    entry_id: str
    binding: Follow
    setting: Hashable
    before: ToolOutputEdit
    after: ToolOutputEdit


@dataclass(frozen=True, slots=True, weakref_slot=True)
class CheckpointReader:
    """A stored array keeps its lookup key even when its calculation is copied."""

    key: str
    read: Callable[[str], xr.DataArray]

    def __call__(self) -> xr.DataArray:
        return self.read(self.key)


_Payload: typing.TypeAlias = xr.DataArray | Callable[[], xr.DataArray]


@dataclass(frozen=True, slots=True)
class _RenamedCheckpoint:
    """Keep the original reader alive without loading the scan on a label edit."""

    original: _VisibleRevision
    name: str | None

    def __call__(self) -> xr.DataArray:
        return self.original.data.rename(self.name)


class CheckpointLink(typing.NamedTuple):
    """One operand of a stored program. Older files can identify only a snapshot."""

    name: str
    source: Binding
    revision_id: str | None
    snapshot_token: str | None = None


class CheckpointInputs(typing.NamedTuple):
    """Recorded values to retain and the named inputs to follow on Refresh."""

    revisions: Collection[str] = ()
    # None is an array. A program can read its own files with no graph bindings.
    links: tuple[CheckpointLink, ...] | None = None
    has_unbound_inputs: bool = False
    read: Callable[[str], xr.DataArray] | None = None
    program_id: str | None = None

    def earlier_steps(self, available: Collection[str]) -> Iterator[str]:
        """Visit the other programs this checkpoint needs in the same batch."""
        for item in self.links or ():
            source = item.source
            if isinstance(source, EarlierStep) and source.revision_id in available:
                yield source.revision_id

    def bind(
        self, stored: _StoredRevision, revisions: Mapping[str, _StoredRevision]
    ) -> None:
        """Keep track of operands outside the graph when admitting a program."""
        if self.links is None:
            return
        stored.links = tuple(
            item
            for item in self.links
            if isinstance(item.source, Follow)
            or (
                item.source.revision_id in revisions
                and revisions[item.source.revision_id].replayable
            )
        )
        stored.has_unbound_inputs = self.has_unbound_inputs or len(stored.links) != len(
            self.links
        )


class CheckpointProgram(typing.NamedTuple):
    """The recorded script and the exact inputs chosen by the graph."""

    entry_id: str | None
    revision_id: str
    producer_id: str
    reload: bool
    inputs: tuple[tuple[str, Binding, Binding], ...]


@dataclass(frozen=True, slots=True)
class SourceLayout:
    """The original name and any revisions retained for undoing a rename."""

    name: Hashable | None
    displayed: str | None = None
    # A reader can still hold the view from before a replayed rename was folded.
    source: str | None = None

    def changes(self, name: Hashable | None) -> tuple[RenameOperation, ...]:
        """Record a name change before the graph captures the source."""
        from erlab._provenance._operations import RenameOperation

        if name == self.name:
            return ()
        return (RenameOperation(name=typing.cast("str | None", name), as_layout=True),)


@dataclass(eq=False, slots=True, weakref_slot=True)
class _StoredRevision:
    """A record staged in dependency order and sealed at publication."""

    record: DataRevision
    # Re-evaluations of one producing step keep its original identity.
    producer_id: str
    recipe: Recipe | FileLoad | None
    checkpoint: _Payload | None
    # Keep exact inputs and earlier steps for as long as this revision is reachable.
    parents: tuple[_StoredRevision, ...]
    # Only used to restore an exact identity on Undo. The operations themselves
    # describe the layout after replay, Duplicate and workspace reads.
    layout_input: SourceLayout | None = None

    # Reports contain numeric arrays or the opaque bytes of a saved fit.
    # They are never deserialized by the graph.
    report: xr.Dataset | Callable[[], xr.Dataset] | None = None

    parts: tuple[xr.Dataset, ...] = ()
    # The stored program supplies these names and applied revisions on admission.
    # They remain available when Replace removes the program's window.
    links: tuple[CheckpointLink, ...] | None = None
    has_unbound_inputs: bool = False
    # A connection can only attest to a frame within this session.
    watch: WatchedInput | None = None
    session_file: SessionFile | None = None

    def _mark_image(self, cast: bool) -> None:
        if self.record.image_cast is not cast:
            self.record = replace(self.record, image_cast=cast)

    def reuse_image(self, original: _StoredRevision) -> None:
        """Reuse the accepted image conversion, including for external inputs."""
        self._mark_image(bool(original.record.image_cast))

    def prepare_image(self, data: xr.DataArray) -> xr.DataArray:
        """Normalize this staged image before any other calculation reads it."""
        prepared = image_data(data, capture=True)
        self._mark_image(prepared is not data)
        return protected_data(prepared)

    @property
    def replayable(self) -> bool:
        return self.recipe is not None or self.links is not None

    def recorded_input(self) -> Pin | EarlierStep:
        """Keep a recorded calculation replayable when it loses its window."""
        if self.replayable:
            return EarlierStep(self.record.revision_id)
        return Pin(self.record.revision_id)

    @property
    def display_filter(self) -> DisplayFilter | None:
        applied = self.record.producer
        if isinstance(applied, Application) and isinstance(
            applied.operation, DisplayFilter
        ):
            return applied.operation
        return None


@dataclass(frozen=True, eq=False, slots=True, weakref_slot=True)
class FilterPreview:
    """A private filter result kept alive only while its preview is shown."""

    _source: _StoredRevision
    _result: _StoredRevision
    _data: xr.DataArray = field(repr=False)

    @property
    def data(self) -> xr.DataArray:
        return protected_data(self._data)


@typing.final
@dataclass(frozen=True, eq=False, slots=True)
class CapturedInput:
    """Keep the exact revision read by a calculation, even after its window closes."""

    entry_id: str
    role: ScriptInputDataRole
    _visible: _VisibleRevision = field(repr=False)
    _generation: int = field(repr=False)
    presentation: tuple[str, str] | None = None

    @property
    def revision_id(self) -> str:
        return self._visible.stored.record.revision_id

    @property
    def data(self) -> xr.DataArray:
        return protected_data(self._visible.data)

    def current(self, graph: ProvenanceGraph) -> bool:
        return (
            self.entry_id in graph
            and graph._bound_revision(Follow(self.entry_id, self.role))
            == self.revision_id
            and graph._revisions.get(self.revision_id) is self._visible.stored
        )


@dataclass(frozen=True, eq=False, slots=True)
class _ExpressionStep:
    """A step keeps the operand history without retaining intermediate results."""

    operation: ToolProvenanceOperation
    inputs: tuple[CapturedInput | _ExpressionStep, ...]

    def _walk(self) -> Iterator[CapturedInput | _ExpressionStep]:
        """Visit each step and read once, including shared subexpressions."""
        pending: list[CapturedInput | _ExpressionStep] = [self]
        seen: set[CapturedInput | _ExpressionStep] = set()
        while pending:
            item = pending.pop()
            if item not in seen:
                seen.add(item)
                yield item
                if isinstance(item, _ExpressionStep):
                    pending.extend(item.inputs)


def _conversion_group(
    operation: ToolProvenanceOperation,
    source: CapturedInput | _ExpressionStep,
) -> _ExpressionStep:
    """Group a complete conversion without modifying a shared intermediate."""
    from erlab._provenance import _kspace_conversion

    previous = []
    while isinstance(source, _ExpressionStep) and len(source.inputs) == 1:
        if not _kspace_conversion._is_kspace_conversion_operation(source.operation):
            break
        previous.append(source)
        source = source.inputs[0]
    operations = _kspace_conversion.stamp_kspace_conversion_groups(
        [*(step.operation for step in reversed(previous)), operation]
    )
    for stamped in operations[:-1]:
        source = _ExpressionStep(stamped, (source,))
    return _ExpressionStep(operations[-1], (source,))


@typing.final
@dataclass(frozen=True, eq=False, slots=True, init=False, weakref_slot=True)
class CapturedCalculation:
    """An expression and the value computed from its exact input revisions."""

    _step: _ExpressionStep
    _data: xr.DataArray = field(repr=False)

    def __init__(
        self,
        operation: ToolProvenanceOperation,
        inputs: tuple[CapturedInput | CapturedCalculation, ...],
        *,
        routine_source: RoutineSource | None = None,
    ) -> None:
        from erlab._provenance._operations import KspaceConvertOperation

        slots = ("data", *operation.input_slots())
        if len(inputs) != len(slots):
            raise ValueError("Expected one operand per operation input")

        # Match replay: repeated reads of one revision or intermediate
        # expression refer to a single operand, even in different slots.
        names: dict[_StoredRevision | _ExpressionStep, str] = {}
        history: list[CapturedInput | _ExpressionStep] = []
        values = {}
        bindings = []
        origin: _StoredRevision | _ExpressionStep
        for slot, item in zip(slots, inputs, strict=True):
            if type(item) is CapturedInput:
                origin = item._visible.stored
                history.append(item)
            elif type(item) is CapturedCalculation:
                origin = item._step
                history.append(item._step)
            else:
                raise TypeError("Expected a captured input or calculation")
            name = names.setdefault(origin, slot)
            if name == slot:
                values[slot] = item.data
            bindings.append((InputOrigin(slot, "displayed"), name))
        call = Application(
            copy.deepcopy(operation),
            tuple(bindings),
        )
        if isinstance(operation, KspaceConvertOperation):
            (source,) = history
            step = _conversion_group(call.operation, source)
        else:
            step = _ExpressionStep(call.operation, tuple(history))
        result = call.apply(values, routine_source=routine_source)
        object.__setattr__(self, "_step", step)
        object.__setattr__(self, "_data", protected_data(result))

    @property
    def operation(self) -> ToolProvenanceOperation:
        return copy.deepcopy(self._step.operation)

    @property
    def data(self) -> xr.DataArray:
        return protected_data(self._data)


@dataclass(frozen=True, slots=True, weakref_slot=True)
class _VisibleRevision:
    """Keep the recorded revision and its current array together while on screen."""

    stored: _StoredRevision
    payload: _Payload

    @property
    def saved_view(self) -> _VisibleRevision | None:
        if isinstance(self.payload, _RenamedCheckpoint):
            return self.payload.original
        return self if isinstance(self.payload, CheckpointReader) else None

    @property
    def data(self) -> xr.DataArray:
        if callable(self.payload):
            return self.payload()
        return self.payload


_Mode: typing.TypeAlias = typing.Literal["displayed", "reapply", "refresh", "reload"]
_ReloadDestination: typing.TypeAlias = Callable[
    [Mapping[str, xr.DataArray], tuple[str, ...]],
    typing.Literal["replace"] | Mapping[str, str] | None,
]


@dataclass(slots=True, eq=False)
class _Request:
    """Share accepted results across the groups of one user action."""

    done: set[str] = field(default_factory=set)
    approved: _ReloadScope | None = None
    reads: dict[str, FileReads] = field(default_factory=dict)
    pending: set[str] = field(default_factory=set)

    def accept(self, entries: Iterable[str], files: FileReads) -> None:
        self.done.update(entries)
        self.reads.update(dict.fromkeys(entries, files))


@dataclass(frozen=True, slots=True)
class _Update:
    """Keep the requested selection and destination policy across worker pauses."""

    entry_id: str
    mode: typing.Literal["refresh", "reload"]
    is_cancelled: Callable[[], bool] | None = None
    choose_destination: _ReloadDestination | None = None
    request: _Request = field(default_factory=_Request)
    additional: tuple[str, ...] = ()
    also_open: tuple[str, ...] = ()
    automatic: bool = False
    submitted: _ToolStep | CheckpointStep | None = None
    confirm: _ConfirmReload | None = None
    editor: InputPlan | None = None


@dataclass(slots=True)
class _PreparedUpdate:
    """One command owns all staged values and resources until the final commit."""

    command: _Update
    plan: _Plan
    result: _Evaluation
    steps: Iterator[_Work]
    resources: ExitStack
    observations: ExitStack | None = None
    waiting: dict[str, _Update] = field(default_factory=dict)
    reviewed: frozenset[str] | None = None

    def committed(self) -> None:
        """Finish the whole command before notifying any of its views."""
        self.command.request.accept(self.result.entries, self.result.files)
        self.resources.close()

    def close(self) -> None:
        """Release temporary observations only after result delivery ends."""
        try:
            self.resources.close()
        finally:
            if self.observations is not None:
                self.observations.close()

    def inputs_current(self, graph: ProvenanceGraph) -> bool:
        editor = self.command.editor
        return graph._plan_current(self.plan) and (
            editor is None
            or graph.editor_inputs(self.command.entry_id) == editor.script_inputs
        )


@dataclass(frozen=True, slots=True)
class EvaluatedCalculation:
    """The accepted arrays to install in an existing editor at commit."""

    inputs: Mapping[str, xr.DataArray]
    entry: ImageToolEntry
    application: Application | None
    result: CalculationResult | None
    inputs_changed: bool
    steps: tuple[ToolProvenanceOperation, ...] = ()

    def checked_inputs(
        self, supplied: Mapping[str, xr.DataArray]
    ) -> Mapping[str, xr.DataArray]:
        """Reject an editor constructed from different values or coordinates."""
        # A separate correction target belongs to its output. Do not read
        # that target when accepting the reference fit.
        for name, expected in self.inputs.items():
            if name not in supplied or not same_input(expected, supplied[name]):
                raise ValueError(f"Tool input {name!r} differs from the selected data")
        return self.inputs

    @property
    def report(self) -> xr.Dataset | None:
        return None if self.result is None else self.result.report


@dataclass(frozen=True, slots=True)
class CheckpointStep:
    """An accepted external program with this request's ordered input bindings."""

    inputs: tuple[tuple[str | None, Binding], ...]
    program: CheckpointProgram
    spec: ToolProvenanceSpec | None
    selection: DeclaredInput | None = None
    supplied: tuple[xr.DataArray, ToolProvenanceSpec | None] | None = None
    observed: ExitStack | None = None
    session_file: SessionFile | None = None

    @property
    def snapshot(self) -> DeclaredInput | None:
        if self.selection is not None and self.selection.source.output_id is not None:
            return self.selection
        return None

    @property
    def file_path(self) -> str | None:
        if self.spec is not None and self.spec.kind == "file":
            source = self.spec.file_load_source
            if (
                source is not None
                and source.replay_call is not None
                and source.replay_call.kind != "extension_loader"
            ):
                return source.path
        return None


@dataclass(slots=True)
class _ProgramResult:
    """Keep an external result and its reviewed sources in the evaluation."""

    owner: str | None
    spec: ToolProvenanceSpec | None
    staged: _ProvenanceRevisionStore | None
    check: Callable[[], None]
    publish: Callable[[ExitStack], None]
    observed: ExitStack | None = None


@dataclass(frozen=True, slots=True)
class ImportedResult:
    """External values without executable provenance."""

    data: xr.DataArray
    report: xr.Dataset | None = None
    outputs: Mapping[str, xr.DataArray] = field(default_factory=dict)


@dataclass(frozen=True)
class _ToolStep:
    """Replay a recorded preview in this plan or wait for a worker result."""

    inputs: tuple[Binding, ...]
    entry: ImageToolEntry
    # Refresh uses the accepted application. An empty edit clears its preview.
    operations: tuple[ToolProvenanceOperation, ...] | None = None
    imported: ImportedResult | None = None
    completed: CompletedCalculation | CompletedFits | None = None
    recalculate: bool | None = None

    @classmethod
    def edit(
        cls,
        entry: ImageToolEntry,
        steps: tuple[ToolProvenanceOperation, ...],
        imported: ImportedResult | None = None,
    ) -> _ToolStep:
        items = entry.tracked_inputs
        if not items:
            raise ValueError("Submit a calculation with bound inputs")
        if imported is not None and steps:
            raise ValueError("Cannot attribute an imported array to a calculation")
        return cls(
            tuple(Pin(item.revision_id) for item in items if not item.target),
            entry,
            tuple(map(recorded_operation, copy.deepcopy(steps))),
            imported,
        )


@dataclass(frozen=True)
class _LegacyApplication(Application):
    """A schema-v2 step also consumed the input of the complete stage."""

    context: Pin


@dataclass(frozen=True, slots=True)
class _PythonStep:
    """Authored statements that share one private Python namespace."""

    codes: tuple[str | Application, ...]
    name: str
    inputs: tuple[tuple[str, Pin], ...]
    shared: Mapping[str, str]
    trusted: bool

    def apply(self, result: _Evaluation) -> xr.DataArray:
        from erlab._provenance._operations._core import _run_python

        return _run_python(
            self.codes,
            self.name,
            {name: result.values[key][1] for name, key in self.inputs},
            self.shared,
            self.trusted,
        )


_Action: typing.TypeAlias = (
    Application
    | _PythonStep
    | Recipe
    | FileLoad
    | CheckpointStep
    | _ToolStep
    | Binding
    | tuple[str, _Payload]
)


def _step_inputs(step: _Action) -> tuple[Binding, ...]:
    if isinstance(step, Binding):
        return (step,)
    if isinstance(step, _ToolStep):
        return step.inputs
    if isinstance(step, CheckpointStep | _PythonStep):
        return tuple(source for _, source in step.inputs)
    if isinstance(step, Recipe):
        return tuple(source for _, source in step._captured.inputs)
    if isinstance(step, Application):
        parents = tuple(Pin(node) for _, node in step.operands)
        return (
            (*parents, step.context)
            if isinstance(step, _LegacyApplication)
            else parents
        )
    return ()


_NO_RELOAD_FILE = "This item has no source file. Use Update for changed inputs."
_NO_TOOL_RESULT = "The tool has no result. Run the calculation in the tool first"


class _SupersededEvaluation(RuntimeError):
    """An observed entry changed before the result could be published."""


class BatchCalculationError(RuntimeError):
    """Identify the result that failed before a batch could be published."""

    def __init__(self, entry_id: str, error: Exception) -> None:
        self.entry_id = entry_id
        super().__init__(failure_message(error))


def _setting_key(value: typing.Any) -> Hashable:
    """Compare declared settings without computing arrays or invoking user equality."""
    cls = type(value)
    if cls in (str, bytes, int, bool, type(None), ExecutionSettings):
        return cls, value
    if cls is float:
        return cls, struct.pack("!d", value)
    if cls in (list, tuple):
        return cls, tuple(_setting_key(item) for item in value)
    if cls is dict:
        return cls, tuple((_setting_key(k), _setting_key(v)) for k, v in value.items())
    if cls is slice:
        return cls, _setting_key((value.start, value.stop, value.step))
    if isinstance(value, pydantic.BaseModel) and not (
        value.model_extra or value.__pydantic_private__
    ):
        return cls, tuple(
            _setting_key(getattr(value, name)) for name in type(value).model_fields
        )
    # Opaque parameters require the very same snapshot to establish equivalence.
    return cls, id(value)


def _producer_outputs(
    bindings: list[Follow | EarlierStep],
    actions: dict[Binding, _Action],
) -> Iterator[tuple[Binding, ...]]:
    """Group raw outputs without changing the inputs or connecting the readers."""
    if len(bindings) < 2:
        return
    # Copies of an unedited recipe retain the captured settings and bindings.
    snapshots: dict[tuple[int, FileSource | None], list[Follow | EarlierStep]] = {}
    for binding in bindings:
        step = typing.cast("Recipe | FileLoad", actions[binding])
        source = step.source if isinstance(step, FileLoad) else None
        snapshots.setdefault((id(step._captured), source), []).append(binding)

    if len(snapshots) == 1:
        yield tuple(bindings)
        return
    versions: dict[Hashable, list[Follow | EarlierStep]] = {}
    for group in snapshots.values():
        # Compare settings once per distinct snapshot of this producer.
        step = typing.cast("Recipe | FileLoad", actions[group[0]])
        key: Hashable
        if isinstance(step, FileLoad):
            key = (step.source, _setting_key(step._captured.loader_call()))
        else:
            key = (
                step._captured.inputs,
                step._captured.origins,
                step._captured.code_owner,
                _setting_key(step._captured.operation),
            )
        versions.setdefault(key, []).extend(group)
    for group in versions.values():
        if len(group) > 1:
            yield tuple(group)


@dataclass(slots=True)
class _ReloadScope:
    """The windows and files reached by one disk request, in plan order."""

    resources: ReplayResources | None = None
    windows: dict[str, None] = field(default_factory=dict)
    files: dict[str, None] = field(default_factory=dict)
    derived: bool = False
    checked: set[tuple[str, str, str, str]] = field(default_factory=set)
    issue: str | None = None
    reviewed: dict[str, tuple[str | None, bool]] = field(default_factory=dict)
    visiting: set[str] = field(default_factory=set)
    editors: dict[str, None] = field(default_factory=dict)

    def branch(self) -> _ReloadScope:
        """Collect this result's files while sharing checks across the request."""
        return _ReloadScope(
            self.resources,
            checked=self.checked,
            reviewed=self.reviewed,
            visiting=self.visiting,
        )

    def include(self, other: _ReloadScope) -> None:
        self.windows.update(other.windows)
        self.files.update(other.files)
        self.issue = self.issue or other.issue

    def require_covered(self, current: _ReloadScope) -> None:
        """Reject any file or window added after confirmation."""
        if not (
            current.windows.keys() <= self.windows.keys()
            and current.files.keys() <= self.files.keys()
        ):
            raise CancelledError("The inputs changed after Reload confirmation")

    def check(self, step: ToolProvenanceOperation | FileLoad | FileLoadSource) -> None:
        """Look up only the extensions the selected calculation will call."""
        if self.resources is None or self.issue is not None:
            return
        kind: typing.Literal["routine", "loader"]
        if isinstance(step, FileLoad | FileLoadSource):
            call = step._captured if isinstance(step, FileLoad) else step.replay_call
            if call is None or call.kind != "extension_loader":
                return
            script, digest, kind, name = (
                call.target,
                typing.cast("str", call.source_hash),
                "loader",
                typing.cast("str", call.capability_id),
            )
        elif getattr(step, "op", None) == "extension_routine":
            routine = typing.cast("ExtensionRoutineOperation", step)
            script, digest, kind, name = (
                routine.script_name,
                routine.source_hash,
                "routine",
                routine.routine_id,
            )
        else:
            return
        key = script, digest, kind, name
        if key not in self.checked:
            self.checked.add(key)
            self.issue = self.resources.extension_problem(script, digest, kind, name)


@dataclass(frozen=True, slots=True)
class _ReloadGroup:
    """Selected targets that can share one file read and publication."""

    entries: tuple[str, ...]
    prerequisites: frozenset[str]
    also_open: tuple[str, ...]
    plan: _Plan | None


@dataclass(frozen=True)
class UpdatePlan:
    """Planned reads and calculations, and followers affected by their publication."""

    entries: tuple[str, ...]
    earlier_steps: tuple[EarlierStep, ...]
    file_loads: tuple[FileLoad, ...]
    current_inputs: tuple[tuple[str, str], ...]
    pinned_inputs: tuple[str, ...]
    affected_followers: frozenset[str]
    blocked: tuple[str, ...] = ()


class MissingFileSource(FileNotFoundError):
    def __init__(
        self,
        source: FileSource,
        displayed: ImageToolEntry | None,
        cause: FileNotFoundError,
    ) -> None:
        self.source = source
        self.displayed_revision_id = displayed.revision_id if displayed else None
        message = f"Could not read file source {source.path!r}: {cause}"
        if displayed is not None:
            message += (
                f". The displayed revision {displayed.revision_id!r} of "
                f"{displayed.entry_id!r} and its source checkpoints remain available."
            )
        super().__init__(message)


_RequestState = typing.Literal["stale", "unavailable"]


@dataclass(frozen=True, slots=True)
class _Stale:
    """Keep a reader's own request when an upstream change is undone."""

    request: _RequestState | None = None
    blocked: bool = False
    changed: bool = True

    @property
    def unavailable(self) -> bool:
        return self.blocked or self.request == "unavailable"


_CHANGED = _Stale()


@dataclass
class _Plan:
    requested: tuple[Binding, ...]
    mode: _Mode
    steps: tuple[tuple[tuple[Binding, ...], _Action], ...]
    sources: dict[str, _StoredRevision] = field(default_factory=dict)
    observed: dict[str, tuple[ImageToolEntry | None, _Stale | None]] = field(
        default_factory=dict
    )
    producer_ids: dict[Binding, str] = field(default_factory=dict)
    images: set[Binding] = field(default_factory=set)
    recorded_files: dict[Binding, FileVersion] = field(default_factory=dict)
    blocked: tuple[str, ...] = ()
    computed: set[Binding] = field(default_factory=set)
    threshold: int | None = None
    temporary: bool = False
    program: _NativeProgram | None = None
    shared_scan: tuple[dict[str, xr.DataArray], str] | None = None

    def frame_consumers(
        self,
    ) -> tuple[dict[Binding, tuple[EarlierStep, bool]], set[Binding], set[Binding]]:
        """Separate layout and storage choices from readers of completed images."""
        from erlab._provenance._model import _SourceViewOperation
        from erlab._provenance._operations import (
            QSelAggregationOperation,
            SqueezeOperation,
        )
        from erlab._provenance._operations._selection import _SelectionOperation

        layouts: dict[Binding, tuple[EarlierStep, bool]] = {}
        readers = set(self.requested)
        raw: set[Binding] = set()
        for outputs, step in reversed(self.steps):
            if isinstance(step, Recipe):
                operation = step._captured.operation
                source = step._captured.inputs[0][1]
                # A selection can start from a completed image. Otherwise
                # delay computation until after selecting the plane.
                action = operation.frame_action()
                storage = action == "storage" or (
                    (action is not None or isinstance(operation, _SourceViewOperation))
                    and not raw.isdisjoint(outputs)
                )
                if isinstance(source, EarlierStep) and (
                    storage
                    or isinstance(
                        operation,
                        _SelectionOperation
                        | QSelAggregationOperation
                        | SqueezeOperation,
                    )
                ):
                    layouts.update(dict.fromkeys(outputs, (source, storage)))
                    if storage:
                        raw.add(source)
                    continue
            readers.update(_step_inputs(step))
        return layouts, raw, readers

    @property
    def root(self) -> Binding:
        return self.requested[0]

    def stale_checkpoints(self) -> tuple[str, ...]:
        return tuple(
            uid
            for uid, (entry, stale) in self.observed.items()
            if stale and entry is not None and entry.recipe is None
        )

    def all_wait_for_workers(self, selected: tuple[str, ...]) -> bool:
        """Decide from the dependencies, independent of the first worker to start."""
        waiting: set[Binding] = set()
        for outputs, step in self.steps:
            if (
                isinstance(step, _ToolStep)
                or (
                    isinstance(step, Recipe)
                    and Calculation.needs_worker(step._captured.operation)
                )
                or not waiting.isdisjoint(_step_inputs(step))
            ):
                waiting.update(outputs)
        return all(Follow(uid) in waiting for uid in selected)

    def reload_groups(
        self, targets: Collection[str], prerequisites: Mapping[str, set[str]]
    ) -> Iterator[_ReloadGroup]:
        """Partition the resolved work. Reading a pin does not join publications."""
        if len(targets) == 1:
            (uid,) = targets
            yield _ReloadGroup((uid,), frozenset(prerequisites.get(uid, ())), (), self)
            return
        requested = {Follow(uid) for uid in targets}
        links: list[set[int]] = []
        dependent: set[Binding] = set()
        positions: dict[Binding, int] = {}
        for index, (outputs, step) in enumerate(self.steps):
            links.append(set())
            for key in outputs:
                positions[key] = index
            for source in _step_inputs(step):
                parent = positions[source]
                links[index].add(parent)
                if not isinstance(source, Pin):
                    links[parent].add(index)
                if source in requested or source in dependent:
                    dependent.update(outputs)

        # A shared calculation joins one transaction. Only real input edges
        # make a selection a descendant of another selected window.
        for uid in targets:
            if Follow(uid) not in requested:
                continue
            pending = [positions[Follow(uid)]]
            members: set[int] = set()
            while pending:
                index = pending.pop()
                if index not in members:
                    members.add(index)
                    pending.extend(links[index])
            steps = tuple(self.steps[i] for i in sorted(members))
            followers = [
                key
                for outputs, _ in steps
                for key in outputs
                if isinstance(key, Follow)
            ]
            entries = tuple(key.entry_id for key in followers if key in requested)
            requested.difference_update(followers)
            external = frozenset(
                parent for key in entries for parent in prerequisites.get(key, ())
            ).difference(entries)
            observed = {key.entry_id: self.observed[key.entry_id] for key in followers}
            plan = replace(
                self,
                requested=tuple(map(Follow, entries)),
                steps=steps,
                observed=observed,
                blocked=tuple(key for key in self.blocked if key in observed),
            )
            yield _ReloadGroup(
                entries,
                external,
                tuple(
                    item
                    for item in entries[1:]
                    if Follow(item) not in dependent and not prerequisites.get(item)
                ),
                plan,
            )

    def describe(self, graph: ProvenanceGraph) -> UpdatePlan:
        entries: dict[str, None] = {}
        earlier = []
        files = []
        current = []
        pins: dict[str, None] = {}
        stale_checkpoints = set(self.stale_checkpoints())
        for outputs, step in self.steps:
            binding = outputs[0]
            if isinstance(binding, Pin):
                # Reconstructing a pin only uses recorded data.
                continue
            if isinstance(
                step,
                Recipe | FileLoad | CheckpointStep | _ToolStep | Follow | EarlierStep,
            ):
                for output in outputs:
                    if isinstance(output, Follow):
                        if output.role == "displayed" and output.view_id is None:
                            entries[output.entry_id] = None
                    elif isinstance(output, EarlierStep):
                        earlier.append(copy.deepcopy(output))
                if isinstance(step, FileLoad):
                    files.append(copy.deepcopy(step))
                elif isinstance(step, Recipe):
                    for _, source in step._captured.inputs:
                        if isinstance(source, Pin):
                            pins[source.revision_id] = None
            elif isinstance(binding, Follow) and isinstance(step, Pin):
                if binding.entry_id in stale_checkpoints:
                    entries[binding.entry_id] = None
                else:
                    current.append((binding.entry_id, step.revision_id))
            elif isinstance(binding, EarlierStep) and isinstance(step, Pin):
                pins[step.revision_id] = None
        return UpdatePlan(
            entries=tuple(entries),
            blocked=self.blocked,
            earlier_steps=tuple(earlier),
            file_loads=tuple(files),
            current_inputs=tuple(current),
            pinned_inputs=tuple(pins),
            affected_followers=frozenset(graph._descendants(entries)).difference(
                entries
            ),
        )


def _check_cancelled(is_cancelled: Callable[[], bool] | None) -> None:
    if is_cancelled is not None and is_cancelled():
        raise CancelledError("Provenance evaluation was cancelled")


@dataclass
class _Evaluation:
    """Values shared within one request. Nothing is published during evaluation."""

    values: dict[Binding, tuple[str, xr.DataArray]] = field(default_factory=dict)
    programs: dict[str, _ProgramResult] = field(default_factory=dict)
    registration: _Publication | None = None
    sources: Mapping[str, _StoredRevision] = field(default_factory=dict)
    revisions: dict[str, _StoredRevision] = field(default_factory=dict)
    # Keep the correspondence only until the host installs the updated history.
    previous: dict[str, str] = field(default_factory=dict)
    entries: dict[str, _EntryResult] = field(default_factory=dict)
    retained_recipes: dict[str, Recipe | FileLoad | None] = field(default_factory=dict)
    files: FileReads = field(default_factory=FileReads)
    approvals: list[CodeTrustEntry] = field(default_factory=list)

    def entry_recipe(self, uid: str) -> Recipe | FileLoad | None:
        """Give the installer and the graph the same next calculation."""
        result = self.entries[uid]
        if result.selection is not None:
            return None
        return self.retained_recipes.get(uid, self.revisions[result.source[0]].recipe)

    def include(self, other: _Evaluation) -> None:
        """Collect staged changes and their approvals for one publication."""
        self.entries.update(other.entries)
        self.revisions.update(other.revisions)
        self.programs.update(other.programs)
        self.previous.update(other.previous)
        self.retained_recipes.update(other.retained_recipes)
        self.approvals.extend(other.approvals)

    def fork(
        self, destinations: Mapping[str, str], existing: Mapping[str, _StoredRevision]
    ) -> None:
        """Retain shared prerequisites within the independently opened results."""
        self.entries = {
            new: replace(self.entries[old], forked_from=old)
            for old, new in destinations.items()
        }
        for key, stored in self.revisions.items():
            if key in existing:
                # An editor without a preview can still hold its previous input.
                continue
            # Give native calculations independent evaluations. Stored scripts
            # already run per branch and retain their reviewed code owner.
            if stored.links is None:
                stored.producer_id = stored.record.revision_id
            if stored.links:
                if (
                    program := self.programs.get(key)
                ) is not None and program.spec is not None:
                    detached = []
                    for item in program.spec.replay_inputs:
                        if item.follow_source and item.node_uid is not None:
                            chosen = self.values.get(
                                Follow(item.node_uid, item.data_role)
                            )
                            if chosen is not None:
                                item = item.model_copy(
                                    update={
                                        "node_uid": None,
                                        "node_snapshot_token": None,
                                        "revision_id": chosen[0],
                                    }
                                )
                        detached.append(item)
                    program.spec = program.spec.with_replay_inputs(detached)
                links = []
                for name, source, used, _ in stored.links:
                    if used is None or used not in self.revisions:
                        continue
                    owned = self.revisions[used].recorded_input()
                    if isinstance(owned, EarlierStep):
                        if isinstance(source, Follow):
                            self.values[Pin(used)] = self.values[source]
                        links.append(CheckpointLink(name, owned, used))
                stored.has_unbound_inputs |= len(links) != len(stored.links)
                stored.links = tuple(links)
            producer = stored.record.producer
            if not isinstance(producer, Application):
                continue
            # A worker is bound to an editor only on the original branch. The
            # independent branch repeats its recorded call, including selections.
            recipe = stored.recipe or producer.pinned_recipe()
            if not isinstance(recipe, Recipe):
                raise TypeError("A calculation needs an operation recipe")
            inputs = []
            for (slot, binding), (_, used) in zip(
                recipe._captured.inputs, producer.operands, strict=True
            ):
                # Inputs created by this evaluation belong to the new branch.
                # Pre-existing pins and unrelated live inputs keep their meaning.
                if used in self.revisions and used not in existing:
                    binding = self.revisions[used].recorded_input()
                inputs.append((slot, binding))
            stored.recipe = recipe._with_inputs(tuple(inputs))
            stored.record = replace(
                stored.record,
                producer=Application.from_inputs(
                    producer.operation,
                    tuple(producer.revisions_by_slot().items()),
                    stored.recipe._captured.origins,
                    code_owner=producer.code_owner,
                ),
            )


@dataclass(frozen=True)
class _OwnedApplication:
    key: EarlierStep
    applied: Application
    future: Recipe
    earlier: dict[str, EarlierStep]
    pending_group_input: Binding | None


@dataclass(frozen=True)
class _EditedCalculation:
    """Replay recorded inputs now and keep the live bindings for the next Refresh."""

    recorded: Recipe | FileLoad
    next: Recipe | FileLoad
    original_id: str | None = None


@dataclass(frozen=True)
class _RetainedCalculation:
    """Restoring history can reveal an existing input without recalculating it."""

    revision_id: str
    recipe: Recipe | FileLoad | None


@dataclass(frozen=True, slots=True, eq=False)
class PreparedEdit:
    """A graph evaluation held while the user reviews the other selected edits."""

    _target: DeclaredInput
    _store: _ProvenanceRevisionStore
    _result: ReplayResult
    _files: FileReads
    _filter: ToolProvenanceOperation | None = None
    _record: _BoundProvenanceRevision | None = None
    _metadata: tuple[ToolProvenanceOperation, ...] = ()

    @property
    def entry_id(self) -> str:
        return self._target.source.entry_id


@dataclass(frozen=True)
class CapturedCheckpoint:
    """A protected source and the settings for its optional display filter."""

    entry_id: str
    revision_id: str
    data: xr.DataArray | CheckpointReader
    file_load: FileLoad | None = None
    display: ToolProvenanceOperation | None = None
    backing: FileVersion | None = None
    inputs: tuple[DeclaredInput, ...] = ()
    # A restored checkpoint can have exactly the same inputs as a new selection.
    # Only an evaluated selection supplies its operand here.
    selection: DeclaredInput | None = None
    auto: bool = False
    preparation: tuple[ToolProvenanceOperation, ...] | None = None

    session_file: SessionFile | None = None
    image_cast: bool | None = None

    def stored_revision(self) -> _StoredRevision:
        return _StoredRevision(
            DataRevision(
                self.revision_id,
                self.file_load,
                True,
                self.backing,
                image_cast=self.image_cast,
            ),
            self.revision_id,
            self.file_load,
            self.data,
            (),
            session_file=self.session_file,
        )


@dataclass(frozen=True, slots=True)
class _PendingReader:
    """Keep a window's accepted input versions before its first calculation."""

    inputs: tuple[DeclaredInput, ...]
    # Once an image is observed, its entry owns Auto. Availability is derived.
    auto: typing.Annotated[
        bool, pydantic.Field(exclude_if=lambda enabled: not enabled)
    ] = False
    missing: typing.Annotated[bool, pydantic.Field(exclude=True)] = False

    def remap(
        self, window: Callable[[str], str], revision: Callable[[str], str]
    ) -> _PendingReader:
        """Keep the applied version when copying or importing a reader."""
        return replace(
            self,
            inputs=tuple(
                replace(
                    item,
                    source=replace(item.source, entry_id=window(item.source.entry_id)),
                    revision_id=revision(item.revision_id)
                    if item.revision_id
                    else None,
                    selection=copy.deepcopy(item.selection),
                )
                for item in self.inputs
            ),
        )

    @property
    def selection(self) -> DeclaredInput | None:
        # A named operand belongs to a program, even when it is the only one.
        if len(self.inputs) == 1 and self.inputs[0].name is None:
            return self.inputs[0]
        return None

    def sources(self) -> dict[str, set[str]]:
        sources: dict[str, set[str]] = {}
        for item in self.inputs:
            sources.setdefault(item.source.entry_id, set()).add(item.source.selector)
        return sources


@dataclass(frozen=True)
class Installation:
    """One reversible installation, reviewed with the whole proposed graph."""

    review: Callable[[], None] | None = None
    bind: Callable[[], None] | None = None
    after_commit: Callable[[], None] | None = None


@dataclass(frozen=True)
class HistoryChange:
    """An edit to one window, including a batch of assignments to unary steps."""

    entry_id: str
    revision_id: str
    action: typing.Literal["edit", "delete", "revert", "reorder", "amend"]
    operation: ToolProvenanceOperation | None = None
    code_owner: str | None = field(default=None, kw_only=True)
    changed_inputs: dict[str, Follow] = field(default_factory=dict)
    file_load: FileLoad | None = None
    operation_block: tuple[ToolProvenanceOperation, ...] = ()
    order: ReorderPlan = field(default_factory=dict)
    replacements: dict[str, ToolProvenanceOperation | None] = field(
        default_factory=dict
    )
    append: tuple[ToolProvenanceOperation, ...] = ()


def is_unary_group(
    operations: Sequence[ToolProvenanceOperation], *, kind: str | None = None
) -> bool:
    """Check that the complete edit group is one chain of unary operations."""
    from erlab._provenance._model import operation_group_range

    if any(not op.live_applicable or op.input_slots() for op in operations):
        return False
    return operation_group_range(operations, 0, kind=kind) == (0, len(operations))


_Member = typing.TypeVar("_Member")


def _group_members(
    last: _Member,
    operation: Callable[[_Member], ToolProvenanceOperation],
    previous: Callable[[_Member], _Member | None],
) -> tuple[_Member, ...]:
    """Resolve one complete group along its recorded data edges, in execution order.

    Copies can share marker IDs. Follow the actual branch, keeping each member's
    own pending bindings when planning an edit.
    """
    marker = operation(last).group
    if marker is None or marker.index != marker.size - 1:
        return ()
    members = [last]
    while len(members) < marker.size:
        parent = previous(members[-1])
        if parent is None:
            return ()
        members.append(parent)
    members.reverse()
    if not is_unary_group(tuple(map(operation, members))):
        return ()
    return tuple(members)


def checkpoint_history(
    key: str, revisions: Mapping[str, _StoredRevision]
) -> tuple[str, ...]:
    """Find the accepted image and the edits made since that checkpoint."""
    steps: dict[str, None] = {}
    while key not in steps:
        steps[key] = None
        stored = revisions.get(key)
        if stored is None:
            raise ValueError("Missing source checkpoint")
        applied = stored.record.producer
        if not isinstance(applied, Application) or len(applied.operands) != 1:
            return tuple(reversed(steps))
        key = applied.operands[0][1]
    raise ValueError("Cycle in the recorded image history")


def recorded_group(
    result: Application,
    lookup: Callable[[str], DataRevision | None],
) -> tuple[Application, ...]:
    """Read an accepted group along its actual primary operands."""

    def previous(member: Application) -> Application | None:
        # A step that read a different window starts a separate calculation,
        # even if both windows used the same group markers.
        if member.origin("data").entry_id is not None:
            return None
        parent = lookup(member.operands[0][1])
        if parent is None or not isinstance(parent.producer, Application):
            return None
        return parent.producer

    return _group_members(result, lambda member: member.operation, previous)


@dataclass(frozen=True)
class EvaluatedDisplay:
    """An accepted filter evaluated on the pending source revision."""

    revision: DataRevision
    payload: xr.DataArray | None
    filter: DisplayFilter

    @property
    def data(self) -> xr.DataArray:
        if self.payload is None:
            raise ValueError("No display array is required for a deferred rename")
        return self.payload


# Console reads can precede publication. Return the captured window label
# and snapshot token for each (revision ID, slot) only during installation.
_CapturedLabels: typing.TypeAlias = Mapping[tuple[str, str], tuple[str, str]]


@dataclass(frozen=True)
class EvaluatedEntry:
    """One pending display update, available to the host before graph publication."""

    entry_id: str
    revision: DataRevision
    selection: DeclaredInput | None
    payload: xr.DataArray | None
    display: EvaluatedDisplay | None = None
    earlier: tuple[DataRevision, ...] = ()
    source_changed: bool = True
    replayed: bool = False
    session_file: SessionFile | None = None
    previous: Mapping[str, str] = field(default_factory=dict)
    captured: _CapturedLabels = field(default_factory=dict)
    calculation: EvaluatedCalculation | None = None
    forked_from: str | None = None
    rename: RenameOperation | None = None

    @property
    def data(self) -> xr.DataArray:
        if self.payload is None:
            raise ValueError("No source array is required for a deferred rename")
        return self.payload


@dataclass(frozen=True)
class _EntryResult:
    """Both roles in one pending entry update. They coincide without a filter."""

    source: tuple[str, _Payload]
    displayed: tuple[str, _Payload]
    captured: _CapturedLabels = field(default_factory=dict)
    calculation: EvaluatedCalculation | None = None
    forked_from: str | None = None
    rename: RenameOperation | None = None
    # Selections have no named program slots. Keep the exact operands used,
    # even when this checkpoint ran as an intermediate step.
    selection: DeclaredInput | None = None

    def value(self, *, displayed: bool = False) -> tuple[str, xr.DataArray]:
        key, data = self.displayed if displayed else self.source
        return key, data() if callable(data) else data

    def for_host(
        self,
        entry_id: str,
        revisions: dict[str, _StoredRevision],
        published: set[str],
        *,
        source_changed: bool,
        reader: _PendingReader | None,
        previous: Mapping[str, str],
        programs: Mapping[str, _ProgramResult],
    ) -> EvaluatedEntry:
        source_id, source_data = self.source
        shown_id, shown_data = self.displayed
        source = revisions[source_id]
        # Present virtual steps in dependency order. Each recorded calculation
        # is projected once, including when several windows share its result.
        order: TopologicalSorter[str] = TopologicalSorter()
        pending = [source]
        seen = {source_id}
        while pending:
            stored = pending.pop()
            producer = stored.record.producer
            if isinstance(producer, Application):
                parents = (key for _, key in producer.operands)
            elif stored.links is not None:
                parents = (
                    item.revision_id
                    for item in stored.links
                    if item.revision_id is not None
                )
            else:
                continue
            inputs = [
                key for key in parents if key in revisions and key not in published
            ]
            order.add(stored.record.revision_id, *inputs)
            pending.extend(revisions[key] for key in inputs if key not in seen)
            seen.update(inputs)
        published.update(seen)
        earlier = tuple(
            copy.deepcopy(revisions[key].record)
            for key in order.static_order()
            if key != source_id and (revisions[key].replayable or key in previous)
        )
        return EvaluatedEntry(
            entry_id,
            copy.deepcopy(source.record),
            None if reader is None else copy.deepcopy(reader.selection),
            None if callable(source_data) else protected_data(source_data),
            None
            if shown_id == source_id
            else EvaluatedDisplay(
                copy.deepcopy(revisions[shown_id].record),
                None if callable(shown_data) else protected_data(shown_data),
                copy.deepcopy(
                    typing.cast("DisplayFilter", revisions[shown_id].display_filter)
                ),
            ),
            earlier,
            source_changed=source_changed,
            previous={key: previous[key] for key in seen if key in previous},
            replayed=bool(programs) and not programs.keys().isdisjoint(seen),
            session_file=source.session_file,
            captured=self.captured,
            calculation=(
                None
                if self.calculation is None
                else replace(
                    self.calculation, entry=copy.deepcopy(self.calculation.entry)
                )
            ),
            forked_from=self.forked_from,
            rename=self.rename,
        )


def recorded_ancestry(
    roots: Iterable[str],
    read: Callable[[str], DataRevision],
    *,
    primary_only: bool = False,
    checkpoint_inputs: Callable[[str], Iterable[str]] | None = None,
) -> tuple[DataRevision, ...]:
    """Follow each accepted edge once, irrespective of the next update."""
    order: TopologicalSorter[str] = TopologicalSorter()
    pending = list(reversed(tuple(roots)))
    records: dict[str, DataRevision] = {}
    while pending:
        key = pending.pop()
        if key in records:
            continue
        records[key] = record = read(key)
        producer = record.producer
        parents: tuple[str, ...] = ()
        if isinstance(producer, Application):
            parents = tuple(source for _, source in producer.operands)
            if primary_only:
                parents = parents[:1]
        elif producer is None and checkpoint_inputs is not None:
            parents = tuple(checkpoint_inputs(key))
        order.add(key, *parents)
        pending.extend(reversed(parents))
    return tuple(records[key] for key in order.static_order())


def notify_after_commit(
    callback: Callable[..., object], /, *args: typing.Any, **kwargs: typing.Any
) -> None:
    """Report observer failures without rejecting an accepted result."""
    try:
        callback(*args, **kwargs)
    except Exception:
        logging.getLogger(__name__).exception("Could not notify a provenance observer")


class _BatchFilterResult:
    """Keep a lazy result or spill an eager result until all scans are ready."""

    def __init__(self, result: xr.DataArray, path: pathlib.Path) -> None:
        self._data: xr.DataArray | None = None
        self._path: pathlib.Path | None = None
        if result.chunks is not None:
            self._data = result
            return

        self._path = path
        np.save(path, result.data, allow_pickle=False)
        self._dims = result.dims
        self._coords = {name: coord.variable for name, coord in result.coords.items()}
        self._name = result.name
        self._attrs = result.attrs
        self._encoding = result.encoding.copy()

    def load(self) -> xr.DataArray:
        if self._data is not None:
            return self._data
        if self._path is None:
            raise RuntimeError("Missing the staged filter")
        result = xr.DataArray(
            np.load(self._path, allow_pickle=False),
            dims=self._dims,
            coords=self._coords,
            name=self._name,
            attrs=self._attrs,
        )
        result.encoding = self._encoding
        return protected_data(result)


class _Publication:
    """Prepare only the entries, edges and stale transitions touched by an update."""

    def __init__(
        self,
        graph: ProvenanceGraph,
        revisions: dict[str, _StoredRevision] | None = None,
        *,
        restored: ProvenanceGraph | None = None,
    ) -> None:
        self.graph = graph
        self._incoming = graph if restored is None else restored
        self._prepared = False
        self.revisions = {} if revisions is None else revisions
        self.entries: dict[str, ImageToolEntry] = {}
        self.roots: dict[str, tuple[_VisibleRevision | _StoredRevision, ...]] = {}
        self.visible: dict[str, _VisibleRevision] = {}
        self.readers: dict[object, dict[str, _VisibleRevision]] = {}
        self._edges: dict[str, dict[str, set[str] | None]] = {}
        self.declarations: dict[str, _PendingReader | None] = {}
        self.accepted: set[str] = set()
        self.source_changes: set[str] = set()
        self.display_changes: set[str] = set()
        self.stale: set[str] = set()
        self.recheck: set[str] = set()
        self.requests: dict[str, _RequestState | None] = {}
        self.notify: list[str] = []
        self.auto: set[str] = set()
        if restored is not None:
            self.entries = restored._entries
            self.roots = restored._entry_roots

    def _stored(self, key: str) -> _StoredRevision:
        return self.revisions.get(key) or self._incoming._revisions[key]

    def _visible(self, key: str, payload: _Payload) -> _VisibleRevision:
        visible = self.visible.get(key) or self._incoming._displayed.get(key)
        if visible is None:
            visible = self.visible[key] = _VisibleRevision(self._stored(key), payload)
        return visible

    def retain_checkpoint(
        self,
        stored: _StoredRevision,
        reader: _PendingReader | None = None,
        programs: dict[str, CheckpointInputs] | None = None,
    ) -> None:
        """Keep a script's inputs even when the script no longer has a window."""
        store = self._incoming.checkpoints
        if (
            store is None
            or stored.record.producer is not None
            or stored in self.graph._readers
        ):
            return
        records = self.graph._revisions
        keys = ChainMap(self.revisions, records).keys()
        operands = store.checkpoint_inputs(stored.record.revision_id, keys)
        if reader is not None and reader.selection is not None:
            # The script is for export. Its data must remain available, but
            # the selection already owns the live input for Refresh.
            operands = CheckpointInputs(operands.revisions)
        pending = [(stored, operands)]
        while pending:
            current, operands = pending.pop()
            if (
                current.links is None
                and current.record.revision_id not in records
                and programs is not None
                and operands.links is not None
            ):
                programs[current.record.revision_id] = operands
                # An intermediate window can close before its first reader
                # enters the graph. Keep its program without reading its array.
                for _, source, key, _ in operands.links:
                    if (
                        not isinstance(source, Follow)
                        or key is None
                        or key in self.revisions
                        or key in records
                        or self.graph.has_source(source.entry_id)
                    ):
                        continue
                    saved = store.checkpoint_inputs(key, keys)
                    if saved.read is None or saved.links is None:
                        continue
                    payload = CheckpointReader(key, saved.read)
                    earlier = self.revisions[key] = _StoredRevision(
                        DataRevision(key, None, True),
                        saved.program_id or key,
                        None,
                        payload,
                        (),
                    )
                    self._visible(key, payload)
                    pending.append((earlier, saved))
            if inputs := self.graph._reader_inputs(operands.revisions, self):
                self.readers[current] = inputs

    def bind(
        self,
        entry: ImageToolEntry,
        source_data: _Payload,
        displayed_data: _Payload,
    ) -> None:
        if self._prepared:
            raise RuntimeError("The publication is already prepared")
        key = entry.entry_id
        old = self.graph._entries.get(key)
        if old is not None and bool(old.tracked_inputs) != bool(entry.tracked_inputs):
            raise ValueError(
                "A window and a tool calculation cannot replace each other"
            )
        if entry.tracked_inputs:
            if (
                entry.recipe is not None
                or entry.source_revision_id != entry.revision_id
            ):
                raise ValueError(
                    "A tool calculation cannot have a window recipe or display filter"
                )
            if (
                (entry.report_variables or entry.outputs)
                and not self._stored(entry.revision_id).record.checkpointed
                and not entry.preview_unavailable
            ):
                raise ValueError("A tool calculation must retain its complete result")
        elif entry.report_variables or not entry.recalculate:
            raise ValueError("Missing tool inputs for a calculation")
        source = self._visible(entry.source_revision_id, source_data)
        displayed = self._visible(entry.revision_id, displayed_data)
        roots: tuple[_VisibleRevision | _StoredRevision, ...] = (source, displayed)
        if entry.recipe is not None and entry.recipe is not source.stored.recipe:
            # Pending edits can refer to inputs outside the displayed history.
            roots += tuple(
                self._stored(k) for k in self.graph._recipe_revisions(entry.recipe)
            )
        if entry.outputs:
            roots += tuple(self._stored(k) for _, k in entry.outputs)
        if entry.tracked_inputs:
            # Keep the accepted operands, even if the source was a virtual
            # calculation that is subsequently closed or replaced.
            roots += tuple(
                self.visible.get(item.revision_id)
                or self._incoming._displayed.get(item.revision_id)
                or self._stored(item.revision_id)
                for item in entry.tracked_inputs
            )
        self.entries[key] = entry
        self.roots[key] = roots

    def _bind_programs(self) -> None:
        """Bind all earlier calculations before resolving their readers."""
        programs: dict[str, CheckpointInputs] = {}
        for uid in self.roots:
            stored = self._stored(self.entries[uid].source_revision_id)
            declared = self.declarations.get(uid, self._incoming._declared.get(uid))
            self.retain_checkpoint(stored, declared, programs)
        if programs:
            records = ChainMap(self.revisions, self.graph._revisions)
            order = TopologicalSorter(
                {
                    key: inputs.earlier_steps(programs)
                    for key, inputs in programs.items()
                }
            )
            for key in order.static_order():
                programs[key].bind(records[key], records)

    def _parents(self, uid: str, reader: _PendingReader | None) -> dict[str, set[str]]:
        """Transfer live inputs to the calculation on its first admission."""
        entry = self.entries.get(uid)
        if entry is None:
            return {} if reader is None else reader.sources()
        if reader is not None:
            if entry.recipe is None and not entry.tracked_inputs:
                stored = self._stored(entry.source_revision_id)
                sources = reader.sources()
                if not stored.links:
                    return sources
                if self.graph._program_sources(stored, self.revisions) != sources:
                    raise ValueError(
                        "The recorded program would disconnect a live input."
                    )
                self.declarations[uid] = None
                return sources
            self.declarations[uid] = None
        return self._incoming._entry_sources(entry, publication=self)

    def accept(self, uid: str, selection: DeclaredInput | None) -> None:
        """Complete a calculation with the operands selected by its evaluator."""
        if selection is not None:
            self.declare(uid, _PendingReader((selection,)))
        elif uid in self.graph._declared:
            self.declare(uid, None)
        self.accepted.add(uid)
        self.stale.discard(uid)

    def declare(self, uid: str, reader: _PendingReader | None) -> None:
        if self._prepared:
            raise RuntimeError("The publication is already prepared")
        self.declarations[uid] = reader

    @staticmethod
    def include_targets(
        entry: ImageToolEntry | None, sources: dict[str, set[str]]
    ) -> None:
        # A followed correction target keeps its closed window alive. Only a
        # view that actually uses it subscribes to changes in a data role.
        if entry is not None:
            for item in entry.tracked_inputs:
                if item.target and isinstance(item.source, Follow):
                    sources.setdefault(item.source.entry_id, set())

    def prepare(self) -> None:
        """Validate final bindings together before exposing or installing changes."""
        if self._prepared:
            raise RuntimeError("The publication is already prepared")
        if self.roots and self._incoming.checkpoints is not None:
            self._bind_programs()
        self.check_bindings()
        self._prepared = True

    def check_bindings(self) -> None:
        """Derive the edge changes against the current graph."""
        graph = self.graph
        self._edges.clear()
        changed: dict[str, dict[str, set[str]]] = {}
        for uid in itertools.chain(
            self.entries, self.declarations.keys() - self.entries.keys()
        ):
            entry = self.entries.get(uid)
            old = graph._entries.get(uid)
            reader = graph._declared.get(uid)
            parents = self._parents(uid, self.declarations.get(uid, reader))
            before = (
                graph._entry_sources(old)
                if old is not None
                else ({} if reader is None else reader.sources())
            )
            if before.keys() != parents.keys():
                changed[uid] = parents
            self.include_targets(old, before)
            if entry is not None and entry.tracked_inputs:
                parents = parents.copy()
                self.include_targets(entry, parents)
            for source in before.keys() | parents.keys():
                if before.get(source) != parents.get(source):
                    self._edges.setdefault(source, {})[uid] = parents.get(source)
        if len(changed) == 1:
            uid, parents = next(iter(changed.items()))
            graph.check_sources(uid, parents)
        elif changed:
            graph._check_cycles(changed)

    def _invalidate(self) -> None:
        """Walk the followers of the final bindings, including host snapshots."""
        pending = [(uid, False) for uid in self.source_changes]
        pending.extend((uid, True) for uid in self.display_changes)
        while pending:
            source, display = pending.pop()
            # Only a previously recorded revision can match an operand of a
            # stale follower. Do not walk its recipe on every new acquisition.
            entry = self.entries.get(source)
            reverted = (
                entry is not None
                and not entry.preview_unavailable
                and (
                    entry.revision_id in self.graph._revisions
                    or (
                        not display
                        and entry.source_revision_id in self.graph._revisions
                    )
                    or any(key in self.graph._revisions for _, key in entry.outputs)
                )
            )
            # A host can publish a new snapshot before supplying an array.
            # Read each changed role once, even when many windows follow it.
            snapshots: dict[ScriptInputDataRole, str | None] | None = (
                {} if entry is None and source in self.source_changes else None
            )
            followers = self.graph._followers.get(source, {})
            # Overlay only the changed edges of a source we already need to visit.
            for uid, roles in (
                followers | self._edges[source] if source in self._edges else followers
            ).items():
                if (
                    not roles
                    or uid in self.accepted
                    or (display and "displayed" not in roles)
                ):
                    continue
                reason = self.graph._stale.get(uid)
                if snapshots is not None and (
                    (reason is not None and reason.blocked)
                    or not self.graph._snapshot_differs(source, uid, snapshots)
                ):
                    # A returning snapshot can clear this change. It cannot
                    # clear an independent change on another input.
                    self.recheck.add(uid)
                    continue
                if self.graph.auto_enabled(uid):
                    self.auto.add(uid)
                if reason is not None:
                    if (
                        reason.request == "unavailable"
                        and not reverted
                        and (entry is None or not entry.preview_unavailable)
                    ):
                        # A new result allows another attempt. It cannot complete
                        # the outstanding request on behalf of its reader.
                        self.requests[uid] = "stale"
                    elif reverted or reason.blocked:
                        self.recheck.add(uid)
                    elif not reason.changed:
                        self.stale.add(uid)
                elif (
                    entry is not None
                    and (declared := self.graph._declared.get(uid)) is not None
                    and any(
                        item.revision_id is None
                        and item.snapshot_token is not None
                        and item.source.output_id is None
                        for item in declared.inputs
                    )
                ):
                    # A storage layout change can preserve the public snapshot.
                    self.recheck.add(uid)
                elif uid not in self.stale:
                    self.stale.add(uid)
                    self.notify.append(uid)
                    pending.append((uid, False))

    def _reconcile(self) -> None:
        """Compare the affected readers after all bindings have been published."""
        graph = self.graph
        self.recheck.update(self.requests)
        while self.recheck:
            uid = self.recheck.pop()
            previous = graph._stale.get(uid)
            request = self.requests.get(uid, previous.request if previous else None)
            entry = graph._entries.get(uid)
            blocked = False
            if (reader := graph._declared.get(uid)) is not None:
                missing, changed, blocked = graph._input_changes(reader)
                if reader.missing != missing:
                    graph._declared[uid] = replace(reader, missing=missing)
                    self.notify.append(uid)
            else:
                changed = entry is not None and graph._calculation_changed(entry)
            state = _CHANGED if changed else None
            if request or blocked:
                state = _Stale(request, blocked, changed)
            # A changed prerequisite can wake a reader. Checking the reader's
            # own layout, binding or request must never restart a calculation.
            if (
                changed
                and uid not in self.entries
                and uid not in self.requests
                and uid not in self.declarations
                and graph.auto_enabled(uid)
            ):
                self.auto.add(uid)
            if state == previous:
                continue
            if state is None:
                del graph._stale[uid]
                graph._auto_pending.pop(uid, None)
                graph._auto_errors.pop(uid, None)
            else:
                graph._stale[uid] = state
            # A new request needs saving even when the same badge stays visible.
            self.notify.append(uid)
            if (
                state is None
                or previous is None
                or state.unavailable != previous.unavailable
            ):
                self.recheck.update(graph.followers(uid))

    @contextmanager
    def review_history(self) -> Iterator[None]:
        """Let the workspace inspect the proposed history before accepting it.

        A window may supply its first checkpoint here. Keep existing roots
        alive without publishing display payloads, followers or notifications.
        """
        graph = self.graph
        previous = {uid: graph._entries[uid] for uid in self.entries if uid in graph}
        roots = {uid: graph._entry_roots[uid] for uid in previous}
        added = [key for key in self.revisions if key not in graph._revisions]
        graph._reviewing_history = True
        try:
            graph._revisions.update(self.revisions)
            graph._entries.update(self.entries)
            graph._entry_roots.update(self.roots)
            for owner, inputs in self.readers.items():
                graph._readers[owner] = inputs
            yield
        finally:
            for owner in self.readers:
                graph._readers.pop(owner, None)
            for uid in self.entries.keys() - previous.keys():
                del graph._entries[uid]
                del graph._entry_roots[uid]
            graph._entries.update(previous)
            graph._entry_roots.update(roots)
            for key in added:
                graph._revisions.pop(key, None)
            graph._reviewing_history = False

    def publish_inputs(self) -> None:
        """Install the prepared bindings without touching data or notifying windows."""
        if not self._prepared:
            self.prepare()
        graph = self.graph
        for uid, declaration in self.declarations.items():
            if declaration:
                graph._declared[uid] = declaration
            else:
                graph._declared.pop(uid, None)
        for source, changes in self._edges.items():
            followers = graph._followers.setdefault(source, {})
            for uid, roles in changes.items():
                if roles is None:
                    followers.pop(uid, None)
                else:
                    followers[uid] = roles
            # Trim a closed source only after all its new followers are known.
            if not followers:
                del graph._followers[source]
                if graph._closed.pop(source, None) is not None:
                    graph._unfiltered_views.pop(source, None)
            elif source in graph._closed:
                graph._trim_closed_outputs(source)

    def commit(self, *observers: Callable[[], None] | None) -> None:
        """Publish prepared references before running any host callbacks."""
        if not self._prepared:
            self.prepare()
        graph = self.graph
        # A window can start following a scan while a view is being installed.
        if self.source_changes or self.display_changes:
            self._invalidate()
        # Before the first array is supplied, readers can already follow a
        # saved version. A reload can supply a different version on first use.
        if graph._followers:
            for uid in self.entries:
                if uid not in graph._entries and uid in graph._followers:
                    self.recheck.update(graph.followers(uid))
        # New source revisions already visited their followers in invalidate().
        # A reverted recipe or checkpoint can become current without new data.
        for uid in self.accepted:
            if uid in graph._stale and uid not in self.stale:
                current = graph._entries.get(uid)
                if (
                    current is None
                    or self.entries.get(uid, current).source_revision_id
                    == current.source_revision_id
                ):
                    self.recheck.update(graph.followers(uid))
        if self._incoming is not graph:
            # Import registers the new readers and their release callbacks
            # only after the whole document has passed validation.
            graph._unfiltered_views.update(self._incoming._unfiltered_views)
            graph._files.update(self._incoming._files)
            self.readers.update(self._incoming._readers)
            for uid, roles in self._incoming._closed.items():
                if uid in graph._followers or uid in self._edges:
                    graph._closed[uid] = roles
        graph._revisions.update(self.revisions)
        for key, visible in self.visible.items():
            graph._register_visible(key, visible)
        for owner, inputs in self.readers.items():
            graph._set_reader_inputs(owner, inputs)
        graph._entries.update(self.entries)
        graph._entry_roots.update(self.roots)
        self.publish_inputs()
        for uid in self.accepted:
            if (
                graph._stale.pop(uid, None) is not None
                or uid in graph._pending_refreshes
            ):
                self.notify.append(uid)
        for uid in self.stale:
            prior = graph._stale.get(uid)
            if prior is None:
                graph._stale[uid] = _CHANGED
            elif not prior.changed:
                graph._stale[uid] = replace(prior, changed=True)
                self.notify.append(uid)
        # A workspace can bind children before their parents. Reconcile only
        # after all new edges and accepted versions are visible.
        self.recheck.update(uid for uid, reader in self.declarations.items() if reader)
        self._reconcile()
        for uid in self.accepted:
            graph._auto_pending.pop(uid, None)
            graph._auto_errors.pop(uid, None)
        graph._generation += 1

        with graph.deliver():
            for callback in observers:
                if callback is not None:
                    notify_after_commit(callback)
            if graph._source_state_changed is not None:
                for uid in dict.fromkeys(self.notify):
                    notify_after_commit(graph._source_state_changed, uid)
        for uid in self.accepted:
            if uid in graph._pending_refreshes and not graph.needs_editor(uid):
                graph._post(functools.partial(graph._resume_if_fresh, uid))
        if self.auto:
            graph._queue_auto(self.auto)


class ProvenanceGraph:
    """A single-owner, synchronous graph with stable ImageTool entries.

    Recorded edges always refer to existing nodes. Publishing a fresh revision can
    thus only extend the recorded DAG. The separate index of entry followers tracks
    which results can become stale when an entry moves. Entries, recipes, evaluation
    requests and explicit history retention keep their revisions reachable. Other
    revisions and their payloads can be released.

    A window declares its live inputs before reading its arrays. The host
    can supply a snapshot token for a data role. The graph compares it
    with the version used by a reader. A checkpoint repeats its recorded
    program with the inputs selected for the whole command. Its resources
    live through publication and are released on every exit. A preview
    passes no resource stack and must not acquire an input or run code.

    A host can supply ``schedule_update`` to run callbacks on the next event loop
    turn. This coalesces Auto updates and lets editors finish releasing their
    workers before the next command starts. See ``auto_error`` for Auto failures.
    """

    def __init__(
        self,
        *,
        link_id: str | None = None,
        read_file: Callable[
            [FileSource, FileReplayCall],
            xr.DataArray | tuple[xr.DataArray, FileVersion],
        ]
        | None = None,
        schedule_update: Callable[[Callable[[], None]], None] | None = None,
        schedule_tool: Callable[
            [ToolRequest, Callable[[], None]], Callable[[], None] | None
        ]
        | None = None,
        update_failed: Callable[[Exception], None] | None = None,
        authorize: Callable[[tuple[CodeTrustEntry, ...]], object | None] | None = None,
        routine_source: RoutineSource | None = None,
        resources: ReplayResources | None = None,
        snapshot_token: Callable[[str, ScriptInputDataRole], str | None] | None = None,
        refresh_declared: Callable[[str], None] | None = None,
        checkpoints: _ProvenanceRevisionStore | None = None,
        source_state_changed: Callable[[str], None] | None = None,
        install: Callable[
            [tuple[EvaluatedEntry, ...]],
            AbstractContextManager[Installation],
        ]
        | None = None,
    ) -> None:
        # The workspace persists this ID for live clipboard and notebook links.
        self.link_id = link_id or uuid.uuid4().hex
        self._read_file = read_file
        self._install = install
        self._owner = threading.get_ident()
        self._files: weakref.WeakValueDictionary[str, FileSource] = (
            weakref.WeakValueDictionary()
        )
        self._entries: dict[str, ImageToolEntry] = {}
        self._closed: dict[str, dict[str, _StoredRevision]] = {}
        # A released workspace could capture an unfiltered array twice.
        # Keep its signed operands intact. Only freshness compares versions.
        self._unfiltered_views: dict[str, dict[str, str]] = {}
        self._revisions: weakref.WeakValueDictionary[str, _StoredRevision] = (
            weakref.WeakValueDictionary()
        )
        self._entry_roots: dict[
            str, tuple[_VisibleRevision | _StoredRevision, ...]
        ] = {}
        self._displayed: weakref.WeakValueDictionary[str, _VisibleRevision] = (
            weakref.WeakValueDictionary()
        )
        self._filter_previews: weakref.WeakValueDictionary[str, FilterPreview] = (
            weakref.WeakValueDictionary()
        )
        # An owner can be a host window or a checkpoint used by another
        # calculation. Neither should stay alive just because it read a value.
        self._readers: weakref.WeakKeyDictionary[
            object, dict[str, _VisibleRevision]
        ] = weakref.WeakKeyDictionary()
        self._reader_version = 0
        self._followers: dict[str, dict[str, set[str]]] = {}
        self._stale: dict[str, _Stale] = {}
        self._generation = 0
        self._requests: list[Callable[[], object]] | None = None
        self._delivering = False
        self._reviewing_history = False
        self._schedule_tool = schedule_tool
        self._update_failed = update_failed
        self._authorize = authorize
        self._routine_source = routine_source
        self._running: dict[str, _ToolRun] = {}
        self._resources = resources
        self._snapshot_token = snapshot_token
        self._watches: dict[str, WatchedInput] = {}
        self._refresh_declared = refresh_declared
        # Only windows without a calculation need a declaration. All readers
        # share the same reverse edges, including while a workspace is hidden.
        self._declared: dict[str, _PendingReader] = {}
        self._updating_editors: set[str] = set()
        self._pending_refreshes: dict[str, dict[str, _Update]] = {}
        self.checkpoints = checkpoints
        if checkpoints is not None:
            checkpoints.bind_graph(self)
        self._source_state_changed = source_state_changed
        self._schedule_update = schedule_update
        self._auto_pending: dict[str, None] = {}
        self._auto_scheduled = False
        self._posting_auto = False
        self._auto_errors: dict[str, str] = {}

    @property
    def workspace_version(self) -> tuple[int, int, int]:
        """Identify saved calculations and the readers that need their values."""
        # Replacing a reader's inputs does not supersede a running calculation.
        # Weak owner release changes the count without calling retain_inputs.
        return self._generation, self._reader_version, len(self._readers)

    @property
    def entry_ids(self) -> tuple[str, ...]:
        return tuple(self._entries)

    @property
    def revision_ids(self) -> frozenset[str]:
        return frozenset(self._revisions)

    @property
    def workspace_revision_ids(self) -> frozenset[str]:
        """Exclude revisions held only by temporary calculations or readers."""
        pending = [
            root.stored if isinstance(root, _VisibleRevision) else root
            for roots in self._entry_roots.values()
            for root in roots
        ]
        for inputs in self._readers.values():
            pending.extend(reader.stored for reader in inputs.values())
        for roles in self._closed.values():
            pending.extend(roles.values())
        reachable: set[str] = set()
        while pending:
            stored = pending.pop()
            key = stored.record.revision_id
            if key not in reachable:
                reachable.add(key)
                pending.extend(stored.parents)
        return frozenset(reachable)

    @property
    def checkpoint_ids(self) -> frozenset[str]:
        """Return payloads the workspace must store for sources and open windows."""
        return self.checkpoint_ids_for(self.workspace_revision_ids)

    def checkpoint_ids_for(self, revisions: Iterable[str]) -> frozenset[str]:
        """Select the physical checkpoints from an already captured revision set."""
        required = {key for inputs in self._readers.values() for key in inputs}
        for entry in self._entries.values():
            required.update((entry.source_revision_id, entry.revision_id))
            required.update(item.revision_id for item in entry.tracked_inputs)
        return frozenset(
            key
            for key in revisions
            if key in required or self._revisions[key].record.checkpointed
        )

    def _reader_inputs(
        self, keys: Iterable[str], publication: _Publication | None = None
    ) -> dict[str, _VisibleRevision]:
        hold = self._hold_visible if publication is None else publication._visible
        pending = {}
        for key in keys:
            if publication is not None and key in publication.visible:
                pending[key] = publication.visible[key]
                continue
            if key not in self._revisions or key in pending:
                continue
            payload = self._checkpoint_payload(key)
            if payload is None:
                payload = protected_data(self.data(key))
            pending[key] = hold(key, payload)
        return pending

    def retain_inputs(self, owner: object, keys: Iterable[str]) -> None:
        """Replace one reader's operands only after acquiring all the new values."""
        # A reader can pin the current file before the first Reload. Admit
        # that open source once. A closed file belongs to its saved program.
        store, host = self.checkpoints, self._resources
        roots = tuple(keys)
        with ExitStack() as undo:
            if store is not None and host is not None:
                for key in roots:
                    if key in self._revisions or (row := store.get(key)) is None:
                        continue
                    uid = row.source_owner_uid
                    if (
                        uid is not None
                        and uid not in self
                        and host.holds_checkpoint(uid, key)
                        and self.checkpoint_file(row.provenance_spec) is not None
                    ):
                        host.observe_input(uid, undo)
            self._set_reader_inputs(owner, self._reader_inputs(roots))
            undo.pop_all()

    def _set_reader_inputs(
        self, owner: object, pending: dict[str, _VisibleRevision]
    ) -> None:
        if self._readers.get(owner, {}).keys() != pending.keys():
            self._reader_version += 1
        if pending:
            self._readers[owner] = pending
        else:
            self._readers.pop(owner, None)

    def restore_inputs_on_failure(self, owner: object) -> Callable[[], None]:
        """Keep a pending installation's exact inputs available for rollback."""
        previous = self._readers.get(owner, {})

        def restore() -> None:
            self._set_reader_inputs(owner, previous)

        return restore

    def __contains__(self, entry_id: str) -> bool:
        return entry_id in self._entries

    def needs_capture(self, entry_id: str) -> bool:
        """Only an existing result or dependency requires a checkpoint on change."""
        return entry_id in self._entries or entry_id in self._declared

    def has_source(self, entry_id: str) -> bool:
        """Include closed windows whose last inputs the graph still holds."""
        return entry_id in self._entries or entry_id in self._closed

    def has_revision(self, revision_id: str) -> bool:
        return revision_id in self._revisions

    def current_revision(self, entry_id: str) -> str:
        return self._entries[entry_id].revision_id

    def source_revision(self, entry_id: str) -> str:
        return self._entries[entry_id].source_revision_id

    def producer_id(self, revision_id: str) -> str:
        return self._revisions[revision_id].producer_id

    def capture(
        self,
        entry_id: str,
        role: ScriptInputDataRole = "displayed",
        *,
        presentation: tuple[str, str] | None = None,
    ) -> CapturedInput:
        """Capture a live operand without copying its array or retaining the host."""
        if entry_id not in self._entries:
            raise KeyError(entry_id)
        key = self._bound_revision(Follow(entry_id, role))
        visible = self._displayed[key]
        # A queued call must not dereference a workspace reader on a worker.
        if callable(visible.payload):
            visible = _VisibleRevision(visible.stored, visible.data)
        return CapturedInput(entry_id, role, visible, self._generation, presentation)

    def check_program_inputs(self, uid: str, inputs: Sequence[ScriptInput]) -> None:
        """Check the same edges as admission before a host requests approval."""
        self.check_sources(
            uid, tuple(item.source.entry_id for item in self._program_inputs(inputs))
        )

    def declare_program(self, uid: str, *, auto: bool) -> None:
        """Register only external inputs that an approved operation does not own."""
        if self.has_calculation(uid) or self.declared_selection(uid) is not None:
            return
        editor = self.editor_inputs(uid)
        if editor is None:
            spec = self.initial_program(uid)
            inputs = () if spec is None else spec.replay_inputs
        else:
            inputs = editor
        self.declare_inputs(
            uid,
            self._program_inputs(inputs, requires_live=editor is not None),
            auto=auto,
        )

    def _program_inputs(
        self,
        inputs: Sequence[ScriptInput],
        *,
        requires_live: bool = False,
        recorded: bool = False,
    ) -> tuple[DeclaredInput, ...]:
        """Resolve all uses of saved programs by the same rules as registration."""
        from erlab._provenance._records import script_input_declarations

        store = self.checkpoints
        if store is None:
            raise ValueError("No input store for this program")
        return self.resolve_inputs(
            script_input_declarations(
                inputs,
                requires_live=requires_live,
                resolved_input=store.has_input_value if recorded else None,
                input_provenance_resolver=store.input_producer,
            )
        )

    def _history_target_changed(self, target: DeclaredInput) -> bool:
        if target.revision_id is None and self._snapshot_token is not None:
            return any(self._input_version_changes(target))
        uid = target.source.entry_id
        return (
            self.current_revision(uid) if uid in self else None
        ) != target.revision_id

    def review_targets(self, targets: Iterable[str]) -> Callable[[], None]:
        """Guard the original targets while approval can admit another frame."""
        versions = tuple(self.selection_input(Follow(uid)) for uid in targets)

        def require_current() -> None:
            if any(self._history_target_changed(item) for item in versions):
                raise _SupersededEvaluation("A history target changed during the edit")

        return require_current

    def edit_versions(
        self, uid: str, spec: ToolProvenanceSpec | None, scope: str
    ) -> tuple[DeclaredInput, ...]:
        """Identify just the live values an open history dialog depends on."""
        inputs = {Follow(uid): None}
        if scope == "source":
            source = self.image_input(uid)
            if source is None:
                raise RuntimeError("The selection has no parent ImageTool.")
            inputs[source] = None
        if spec is not None and spec.replay_inputs:
            for item in self._program_inputs(spec.replay_inputs, recorded=True):
                inputs[item.source] = None
        return tuple(self.selection_input(source) for source in inputs)

    def resolve_inputs(
        self, inputs: tuple[DeclaredInput | EarlierStep, ...]
    ) -> tuple[DeclaredInput, ...]:
        """Expose the live operands of an earlier step even without its window."""
        resolved: list[DeclaredInput] = []
        for item in inputs:
            if isinstance(item, DeclaredInput):
                resolved.append(item)
            elif (step := self._revisions.get(item.revision_id)) is not None:
                for slot, source, used, token in self._bindings(step):
                    if isinstance(source, Follow):
                        resolved.append(DeclaredInput(source, used, token, name=slot))
        return tuple(resolved)

    def declare_inputs(
        self,
        entry_id: str,
        bindings: tuple[DeclaredInput | EarlierStep, ...],
        *,
        auto: bool = False,
    ) -> None:
        """Register the live operands of a window before its first calculation."""
        if self.has_calculation(entry_id):
            return
        inputs = self.resolve_inputs(bindings)
        if self.declared_inputs(entry_id) == inputs:
            if inputs and self.auto_enabled(entry_id) != auto:
                self.set_auto(entry_id, enabled=auto)
            return
        self._write_generation()
        update = _Publication(self)
        reader = _PendingReader(inputs, auto=auto) if inputs else None
        update.declare(entry_id, reader)
        if (entry := self._entries.get(entry_id)) is not None:
            # A new binding supersedes work on this entry even if the data,
            # Auto setting and stale state are unchanged.
            update.entries[entry_id] = replace(entry, auto=auto)
        elif reader is not None and entry_id not in self._stale:
            missing, changed, blocked = self._input_changes(reader)
            if not missing and not changed and not blocked:
                # Only the index changes. No result or status needs publication.
                update.publish_inputs()
                self._generation += 1
                return
        if reader is None:
            update.recheck.add(entry_id)
        update.commit()

    def source_changed(
        self, entry_id: str, *, capture: Callable[[], None] | None = None
    ) -> None:
        """Capture a changed external source or notify readers of an unread frame."""
        if entry_id in self:
            if capture is not None and not self.has_calculation(entry_id):
                capture()
            return
        if not self.has_followers(entry_id):
            return
        self._write_generation()
        update = _Publication(self)
        update.source_changes.add(entry_id)
        update.commit()

    def _snapshot_differs(
        self,
        source: str,
        uid: str,
        snapshots: dict[ScriptInputDataRole, str | None],
    ) -> bool:
        """Check for a known mismatch without querying the other inputs."""
        reader = self._declared.get(uid)
        if reader is None or reader.missing or self._snapshot_token is None:
            return False
        for item in reader.inputs:
            if item.source.entry_id != source or item.snapshot_token is None:
                continue
            role = item.source.role
            if role not in snapshots:
                snapshots[role] = self._snapshot_token(source, role)
            current = snapshots[role]
            if current is not None and current != item.snapshot_token:
                return True
        return False

    def selection_input(self, source: Follow) -> DeclaredInput:
        """Bind an image selection to the array used to produce it."""
        if self.has_source(source.entry_id) and source.output_id is None:
            return DeclaredInput(source, revision_id=self._bound_revision(source))
        token = (
            self._snapshot_token(source.entry_id, source.role)
            if self._snapshot_token
            else None
        )
        return DeclaredInput(source, snapshot_token=token)

    @contextmanager
    def external_image(
        self,
        entry_id: str,
        source_id: str,
        spec: ToolProvenanceSpec | None,
        *,
        output_id: str | None,
        auto: bool,
        legacy: ImageToolSelectionSourceBinding | None,
        program: ToolProvenanceSpec | None,
        fresh: bool,
    ) -> Iterator[ToolProvenanceSpec | None]:
        """Declare an external selection or callback before reading its source."""
        from erlab._provenance._revisions import requires_legacy_replay_source

        if self.has_calculation(entry_id):
            raise ValueError("This image already has a calculation")
        if spec is None and legacy is None and output_id is None:
            raise ValueError("Supply the selection or the output to follow")
        previous = self._declared.get(entry_id)
        previous_auto = self.auto_enabled(entry_id)
        selected = self.selection_input(Follow(source_id, output_id=output_id))
        selected = selected.with_selection(spec)
        self.declare_inputs(entry_id, (selected,), auto=auto)
        with ExitStack() as undo:
            undo.callback(
                self.declare_inputs,
                entry_id,
                previous.inputs if previous else (),
                auto=previous_auto,
            )
            # A fresh selection has already consumed this frame. Retain it
            # now, before a later replacement or promotion can change the input.
            capture = (
                fresh
                and output_id is None
                and (program is None or requires_legacy_replay_source(program))
            )
            if capture:
                self._observe_inputs((source_id,), undo)
            data = None
            if spec is None and legacy is not None:
                data = self.accepted_data(selected.source)
                spec = legacy.materialize(data)
            if spec is not None:
                current = self.selection_input(selected.source).with_selection(spec)
                if current != selected:
                    self.declare_inputs(entry_id, (current,), auto=auto)
                if capture:
                    if program is None:
                        program = self.selection_program(entry_id, spec, data=data)
                    elif self.checkpoints is not None:
                        program = self.checkpoints.normalize_provenance(
                            program, replay_source_revision_id=current.revision_id
                        )
            yield program
            undo.pop_all()

    def selection_program(
        self, uid: str, spec: ToolProvenanceSpec, *, data: xr.DataArray | None = None
    ) -> ToolProvenanceSpec | None:
        """Describe a selection using the same revision it would read on replay."""
        from erlab._provenance._model import compose_display_provenance

        source = self.image_input(uid)
        if source is None:
            raise ValueError("The selection has no parent input.")
        parent = source.entry_id
        if self.has_source(parent):
            program = self._program_root(self._bound_revision(source))
        elif self._resources is not None:
            program = self._resources.initial_program(parent, displayed=True)
        else:
            raise ValueError("The requested input is not available")
        if data is None and (
            not self.has_source(parent)
            or (self._resources is not None and self._resources.input_ndim(parent) == 1)
        ):
            data = self.accepted_data(source)
        return compose_display_provenance(program, spec, parent_data=data)

    def declared_selection(self, entry_id: str) -> DeclaredInput | None:
        """Return the input of a selection awaiting a native calculation."""
        reader = self._declared.get(entry_id)
        return None if reader is None else reader.selection

    def checkpoint_program(
        self, uid: str, spec: ToolProvenanceSpec | None
    ) -> ToolProvenanceSpec | None:
        """Keep a released selection instead of its unbound display script."""
        if (
            spec is not None
            and spec.seed_code is not None
            and not spec.replay_inputs
            and (binding := self.declared_selection(uid)) is not None
            and binding.source_kind is not None
            and spec.operations == binding.selection
        ):
            return binding.selection_spec()
        return spec

    @contextmanager
    def remap_selections(
        self, transform: Callable[[ToolProvenanceSpec], ToolProvenanceSpec]
    ) -> Iterator[tuple[str, ...]]:
        """Publish registered extension names with the rest of a workspace remap."""
        update = _Publication(self)
        for uid, reader in self._declared.items():
            item = reader.selection
            if item is not None and (spec := item.selection_spec()) is not None:
                changed = transform(spec)
                if changed != spec:
                    update.declare(
                        uid, replace(reader, inputs=(item.with_selection(changed),))
                    )
        if not update.declarations:
            yield ()
            return
        self._write_generation()
        update.prepare()
        yield tuple(update.declarations)
        update.commit()

    def promotion_detaches(self, entry_id: str) -> bool:
        """Detach only a selection or callback owned by an external window."""
        return self.declared_selection(entry_id) is not None

    def promote(self, entry_id: str) -> None:
        """Retain native calculations and freeze an external window's last result."""
        if not self.promotion_detaches(entry_id):
            return
        self._write_generation()
        update = _Publication(self)
        update.accept(entry_id, None)
        if (entry := self._entries.get(entry_id)) is not None:
            update.entries[entry_id] = replace(entry, auto=False)
        update.prepare()
        self._forget_refreshes({entry_id})
        self._auto_pending.pop(entry_id, None)
        self._auto_errors.pop(entry_id, None)
        update.commit()

    def declared_inputs(self, entry_id: str) -> tuple[DeclaredInput, ...]:
        """Read the recorded versions used by a window without a calculation."""
        declaration = self._declared.get(entry_id)
        return () if declaration is None else declaration.inputs

    def followed_entries(self, entry_id: str) -> set[str]:
        return set(self._live_sources(entry_id))

    def has_calculation(self, entry_id: str) -> bool:
        """Check whether the graph can update an accepted operation or program."""
        entry = self._entries.get(entry_id)
        return entry is not None and (
            entry.recipe is not None
            or bool(entry.tracked_inputs)
            or bool(self._revisions[entry.source_revision_id].links)
        )

    def primary_input_name(self, uid: str) -> str | None:
        """Read the primary name without copying the operand selections."""
        return next(
            (item.name for item in self._entries[uid].tracked_inputs if item.primary),
            None,
        )

    def tracked_inputs(
        self, uid: str, *, resolve_targets: bool = False
    ) -> tuple[ToolInput, ...]:
        """Read accepted inputs, optionally resolving live targets for a snapshot."""
        entry = self._entries.get(uid)
        if entry is None:
            return ()
        inputs = entry.tracked_inputs
        if resolve_targets:
            inputs = tuple(
                self._resolved_target(item) if item.target else item for item in inputs
            )
        return copy.deepcopy(inputs)

    def follows(self, entry_id: str, source: str) -> bool:
        """Check for a direct live input without enumerating other readers."""
        return bool(self._followers.get(source, {}).get(entry_id))

    def has_followers(self, entry_id: str) -> bool:
        return any(self._followers.get(entry_id, {}).values())

    def has_recipe(self, entry_id: str) -> bool:
        entry = self._entries.get(entry_id)
        return entry is not None and entry.recipe is not None

    def has_recorded_derivation(self, entry_id: str) -> bool:
        """Check whether the displayed revision has a recorded producer."""
        entry = self._entries.get(entry_id)
        return (
            entry is not None
            and not entry.preview_unavailable
            and self._revisions[entry.revision_id].record.producer is not None
        )

    def entry(self, entry_id: str) -> ImageToolEntry:
        # A frozen typed operation can still contain mutable parameter values.
        return copy.deepcopy(self._entries[entry_id])

    def revision(self, revision_id: str) -> DataRevision:
        return copy.deepcopy(self._revisions[revision_id].record)

    def _history_record(self, revision_id: str) -> DataRevision | None:
        stored = self._revisions.get(revision_id)
        return None if stored is None else stored.record

    def has_producer(self, revision_id: str) -> bool:
        record = self._history_record(revision_id)
        return record is not None and record.producer is not None

    def recorded_load(self, revision_id: str) -> FileLoad | None:
        record = self._history_record(revision_id)
        if record is not None and isinstance(record.producer, FileLoad):
            return FileLoad(record.producer.source, record.file_call())
        return None

    def has_display_filter(self, revision_id: str) -> bool:
        """Check the recorded display, even after a later step consumes it."""
        stored = self._revisions.get(revision_id)
        return stored is not None and stored.display_filter is not None

    def _history_applications(self, revision_id: str) -> tuple[Application, ...]:
        """Share sealed calls with the revision store, including intermediate steps."""
        record = self._history_record(revision_id)
        if record is None:
            return ()
        producer = record.producer
        if not isinstance(producer, Application):
            return ()
        marker = producer.operation.group
        if marker is None or marker.index != marker.size - 1:
            return (producer,)
        return recorded_group(producer, self._history_record)

    def _history_block(
        self, revision_id: str
    ) -> tuple[tuple[Application, ...], str] | None:
        steps = self._history_applications(revision_id)
        if not steps:
            return None
        name = self._revisions[revision_id].record.history_output_name
        return None if name is None else (steps, name)

    def history_block(
        self, revision_id: str
    ) -> tuple[tuple[Application, ...], str] | None:
        """Read one transform, complete group or accepted display calculation."""
        return copy.deepcopy(self._history_block(revision_id))

    def history_output_name(self, revision_id: str) -> str | None:
        """Check for recorded history without copying operations or reading arrays."""
        block = self._history_block(revision_id)
        return block[1] if block is not None else None

    def history_inputs(self, revision_id: str) -> tuple[tuple[InputOrigin, str], ...]:
        """Read immutable input identities without copying the operations."""
        block = self._history_block(revision_id)
        return () if block is None else block[0][0].operands

    def changes_storage_only(self, update: EvaluatedEntry) -> bool:
        """Check if a storage step can keep existing figure references."""
        producer = update.revision.producer
        return (
            isinstance(producer, Application)
            and producer.operation.frame_action() == "storage"
            and update.entry_id in self
            and producer.operands[0][1] == self.source_revision(update.entry_id)
        )

    def source_view_input(self, revision_id: str) -> str | None:
        """Find the accepted array used unchanged by a direct result window."""
        stored = self._revisions.get(revision_id)
        if stored is None:
            return None
        producer = stored.record.producer
        if not isinstance(producer, Application) or not producer.is_source_view:
            return None
        return producer.operands[0][1]

    def on_release(self, revision_id: str, release: Callable[[str], None]) -> None:
        """Release an exported projection when the last graph owner goes away."""
        finalizer = weakref.finalize(self._revisions[revision_id], release, revision_id)
        finalizer.atexit = False

    @contextmanager
    def retain(self, revision_id: str, *, checkpoint: bool = False) -> Iterator[None]:
        """Keep a selected revision and its inputs available across entry updates."""
        saved = (
            self._displayed.get(revision_id) if checkpoint else None
        ) or self._revisions[revision_id]
        try:
            yield
        finally:
            del saved

    def is_virtual(self, revision_id: str) -> bool:
        if revision_id not in self._revisions:
            raise KeyError(revision_id)
        return revision_id not in self._displayed

    def _input_version_changes(self, item: DeclaredInput) -> tuple[bool, bool]:
        """Check availability and version using the identifier the reader took."""
        uid = item.source.entry_id
        if item.revision_id is not None and self.has_source(uid):
            return uid not in self._entries, not self._uses_version(
                item.source, item.revision_id
            )
        if self._snapshot_token is not None:
            # A first read can give the same snapshot a revision ID.
            token = self._snapshot_token(uid, item.source.role)
            return token is None, (
                token is not None
                and item.snapshot_token is not None
                and token != item.snapshot_token
            )
        return uid not in self._entries and uid not in self._declared, False

    def current_input_owner(self, item: ScriptInput) -> str | None:
        """Find a recorded input's live owner only for the exact accepted frame."""
        if not item.follow_source or item.node_uid is None:
            return None
        version = DeclaredInput(
            Follow(item.node_uid, item.data_role),
            item.revision_id,
            item.node_snapshot_token,
        )
        return item.node_uid if self.current_input(version) else None

    def current_input(self, item: DeclaredInput) -> bool:
        """Check whether a window still supplies the exact version a reader used."""
        if item.snapshot_token is None and (
            item.revision_id is None or not self.has_source(item.source.entry_id)
        ):
            return False
        return not any(self._input_version_changes(item))

    def _input_changes(self, reader: _PendingReader) -> tuple[bool, bool, bool]:
        """Check direct operands against their accepted versions and availability."""
        missing = changed = blocked = False
        for item in reader.inputs:
            if (state := self._stale.get(item.source.entry_id)) is not None:
                changed = True
                blocked |= state.unavailable
            absent, different = self._input_version_changes(item)
            # A manual frame did not consume the parent selection.
            changed |= different or (
                item.source_kind is not None
                and item.revision_id is None
                and item.snapshot_token is None
            )
            missing |= absent
            blocked |= absent and item.requires_live
        return missing, changed, blocked

    def _calculation_changed(self, entry: ImageToolEntry) -> bool:
        if entry.tracked_inputs:
            return self._tool_inputs_changed(entry.tracked_inputs)
        stored = self._revisions[entry.source_revision_id]
        recipe = entry.recipe
        if recipe is None:
            return bool(stored.links) and self._retained_inputs_changed(stored)
        if isinstance(recipe, FileLoad):
            return recipe != stored.recipe
        applied = stored.record.producer
        return (
            not isinstance(applied, Application)
            or any(
                uid in self._stale
                or (uid in self._entries and self._entries[uid].preview_unavailable)
                for uid in self._sources(recipe)
            )
            or self._pending_application_changed(recipe, applied)
            or self._retained_inputs_changed(recipe)
        )

    def changed_inputs(self, entry_id: str) -> set[Follow]:
        """Identify the changed operands of the displayed result on demand."""
        if entry_id not in self._stale:
            return set()
        return {
            source
            for _, source, key, token in self._recorded_operands(entry_id)
            if isinstance(source, Follow)
            and (
                source.entry_id in self._stale
                or self._input_version_changes(DeclaredInput(source, key, token))[1]
            )
        }

    def dependency_status(self, entry_id: str) -> DependencyStatus | None:
        """Report live input changes separately from a request to recalculate."""
        if (reader := self._declared.get(entry_id)) is not None:
            if reader.missing:
                return "missing"
        else:
            sources = self.live_sources(entry_id)
            if not sources:
                return None
            if any(source not in self._entries for source in sources):
                return "missing"
        state = self._stale.get(entry_id)
        return "changed" if state is not None and state.changed else "current"

    def is_stale(self, entry_id: str) -> bool:
        if entry_id not in self._entries and entry_id not in self._declared:
            raise KeyError(entry_id)
        return entry_id in self._stale

    def _uses_version(self, source: Follow | Pin, used: str) -> bool:
        current = self._bound_revision(source)
        if current == used:
            return True
        if isinstance(source, Follow) and (
            views := self._unfiltered_views.get(source.entry_id)
        ):
            return views.get(used, used) == views.get(current, current)
        return False

    def _bound_revision(self, binding: Binding) -> str:
        """Resolve the selected role, including its last revision in a closed entry."""
        if not isinstance(binding, Follow):
            return binding.revision_id
        if (entry := self._entries.get(binding.entry_id)) is not None:
            if binding.output_id is not None:
                return dict(entry.outputs)[binding.output_id]
            return (
                entry.source_revision_id
                if binding.role == "source"
                else entry.revision_id
            )
        return self._closed[binding.entry_id][binding.selector].record.revision_id

    def followers(
        self, entry_id: str, *, selector: str | None = None
    ) -> tuple[str, ...]:
        """Return direct readers, optionally restricted to one role or tool output."""
        return tuple(
            uid
            for uid, roles in self._followers.get(entry_id, {}).items()
            if roles and (selector is None or selector in roles)
        )

    def recorded_inputs(
        self, entry_id: str
    ) -> Iterator[tuple[str, Follow | Pin | FileSource]]:
        """List the operands of the accepted result, even after a pending edit."""
        for slot, source, _, _ in self._recorded_operands(entry_id):
            yield slot, source

    def _recorded_operands(
        self, entry_id: str
    ) -> Iterator[tuple[str, Follow | Pin | FileSource, str | None, str | None]]:
        # This walk never consults a recipe. In particular, a layout edit can
        # retain an entirely different pending calculation for the next Update.
        entry = self._entries.get(entry_id)
        if entry is None or entry_id in self._declared:
            for item in self.declared_inputs(entry_id):
                if item.revision_id is not None or item.snapshot_token is not None:
                    yield (
                        item.name or "data",
                        item.source,
                        item.revision_id,
                        item.snapshot_token,
                    )
            return
        if not entry.tracked_inputs:
            yield from self._recorded_step_inputs(entry.source_revision_id)
            return
        for tool in entry.tracked_inputs:
            if tool.target:
                continue
            if isinstance(tool.source, EarlierStep):
                yield from self._recorded_step_inputs(tool.revision_id)
            else:
                yield tool.name, tool.source, tool.revision_id, None

    def _recorded_step_inputs(
        self, revision_id: str
    ) -> Iterator[tuple[str, Follow | Pin | FileSource, str | None, str | None]]:
        for slot, source, used, token in self._bindings(
            self._revisions[revision_id], recorded=True, external=True
        ):
            if not isinstance(source, EarlierStep) and (
                used is not None or token is not None
            ):
                yield slot, source, used, token

    def update_inputs(
        self, entry_id: str
    ) -> Iterator[tuple[str, Follow | Pin | FileSource]]:
        """List the ordered external slots for the next update without reading data."""
        entry = self._entries.get(entry_id)
        if entry is None or entry_id in self._declared:
            for item in self.declared_inputs(entry_id):
                yield item.name or "data", item.source
            return
        if entry.tracked_inputs:
            for tool in entry.tracked_inputs:
                if tool.target:
                    continue
                if isinstance(tool.source, EarlierStep):
                    for slot, binding, _, _ in self._bindings(
                        tool.source, external=True
                    ):
                        if not isinstance(binding, EarlierStep):
                            yield slot, binding
                else:
                    yield tool.name, tool.source
            return
        step = entry.recipe or self._revisions[entry.source_revision_id]
        for slot, binding, _, _ in self._bindings(step, external=True):
            if not isinstance(binding, EarlierStep):
                yield slot, binding

    def input_bindings(
        self, entry_id: str, *, expand: bool = True
    ) -> Iterator[tuple[str, Binding | FileSource, str | None]]:
        """Visit the ordered slots of the next update without reading any arrays.

        An earlier step has to run again. A stale window also has no next
        revision yet. Expand each shared step once, keeping repeated slots.
        """
        entry = self._entries[entry_id]
        for item in entry.tracked_inputs:
            if item.target:
                continue
            binding = item.source
            yield (
                item.name,
                binding,
                None
                if isinstance(binding, Follow) and binding.entry_id in self._stale
                else binding.revision_id
                if isinstance(binding, EarlierStep)
                else self._bound_revision(binding),
            )
        step: Recipe | FileLoad | _StoredRevision | None = entry.recipe
        if step is None and not entry.tracked_inputs:
            step = self._revisions[entry.source_revision_id]
        for slot, binding, used, _ in self._bindings(step, expand=expand):
            if isinstance(binding, EarlierStep):
                yield slot, copy.deepcopy(binding), used
            elif isinstance(binding, FileSource) or (
                isinstance(binding, Follow) and binding.entry_id in self._stale
            ):
                yield slot, binding, None
            elif isinstance(binding, Follow) and not self.has_source(binding.entry_id):
                yield slot, binding, used
            else:
                yield slot, binding, self._bound_revision(binding)

    def _bindings(
        self,
        recipe: Recipe | FileLoad | _StoredRevision | EarlierStep | None,
        *,
        expand: bool = True,
        external: bool = False,
        recorded: bool = False,
        staged: Mapping[str, _StoredRevision] | None = None,
    ) -> Iterator[tuple[str, Binding | FileSource, str | None, str | None]]:
        """Visit each slot in argument order and expand each earlier step once."""
        if recipe is None:
            return
        pending = [self._step_slots(recipe, recorded, external, staged)]
        seen: set[EarlierStep] = set()
        while pending:
            item = next(pending[-1], None)
            if item is None:
                pending.pop()
                continue
            yield item
            _, source, used, _ = item
            if expand and isinstance(source, EarlierStep):
                if recorded:
                    source = EarlierStep(used or source.revision_id)
                if source not in seen:
                    seen.add(source)
                    pending.append(self._step_slots(source, recorded, external, staged))

    def _step_slots(
        self,
        step: Recipe | FileLoad | _StoredRevision | EarlierStep,
        recorded: bool,
        external: bool,
        staged: Mapping[str, _StoredRevision] | None,
    ) -> Iterator[tuple[str, Binding | FileSource, str | None, str | None]]:
        if isinstance(step, EarlierStep):
            if step.pending is not None:
                step = step.pending.recipe
            else:
                key = step.revision_id
                step = (None if staged is None else staged.get(key)) or self._revisions[
                    key
                ]
                if not recorded and not step.replayable:
                    raise ValueError("A source revision has no earlier producing step")
        stored = step if isinstance(step, _StoredRevision) else None
        action = (
            (stored.record.producer if recorded else stored.recipe)
            if stored is not None
            else step
        )
        if isinstance(action, FileLoad):
            yield (
                "file",
                action.source,
                stored.record.revision_id if recorded and stored else None,
                None,
            )
        elif isinstance(action, Application):
            for origin, key in action.operands:
                if isinstance(origin.source, Follow):
                    yield origin.slot, origin.source, key, None
                elif origin.pinned:
                    if action.operation.frame_action() != "layout":
                        yield origin.slot, Pin(key), key, None
                else:
                    yield origin.slot, EarlierStep(key), key, None
        elif isinstance(action, Recipe):
            applied = (
                None
                if stored is None
                else typing.cast("Application", stored.record.producer)
            )
            for index, (slot, binding) in enumerate(action._captured.inputs):
                if (
                    external
                    and isinstance(binding, Pin)
                    and action._captured.operation.frame_action() == "layout"
                ):
                    continue
                used = (
                    applied.operands[index][1]
                    if applied is not None and isinstance(binding, Follow)
                    else None
                )
                yield slot, binding, used, None
        elif stored is not None:
            yield from stored.links or ()

    def next_inputs(
        self, entry_id: str
    ) -> tuple[tuple[str, str | Follow | EarlierStep], ...]:
        """Return node IDs, or bindings whose next revision has yet to be produced."""
        inputs: list[tuple[str, str | Follow | EarlierStep]] = []
        for slot, binding, revision in self.input_bindings(entry_id, expand=False):
            if isinstance(binding, FileSource):
                inputs.append((slot, binding.source_id))
            elif isinstance(binding, Pin):
                inputs.append((slot, binding.revision_id))
            else:
                inputs.append((slot, revision or binding))
        return tuple(inputs)

    def can_resolve(self, revision_id: str) -> bool:
        """Check whether a recorded input has values or a replay plan."""
        if revision_id not in self._revisions:
            return False
        if self._checkpoint_payload(revision_id) is not None:
            return True
        try:
            self._plan(Pin(revision_id))
        except ValueError:
            # Standalone histories can refer to external notebook inputs.
            return False
        return True

    def data(self, revision_id: str) -> xr.DataArray:
        """Read a revision, replaying virtual steps from their recorded inputs."""
        root = Pin(revision_id)
        result = self._evaluate(self._plan(root))
        return editable_data(result.values[root][1])

    def _checkpoint_payload(self, revision_id: str) -> _Payload | None:
        visible = self._displayed.get(revision_id)
        return (
            visible.payload
            if visible is not None
            else self._revisions[revision_id].checkpoint
        )

    def has_independent_checkpoint(self, revision_id: str) -> bool:
        """Check whether a notebook can still read the input after a file change."""
        payload = self._checkpoint_payload(revision_id)
        # A restored reader opens the immutable workspace object. A live
        # deferred array can still depend on the scan, even via a coordinate.
        return callable(payload) or (
            payload is not None and not has_deferred_variables(payload)
        )

    def shares_checkpoint(self, revision_id: str, data: xr.DataArray) -> bool:
        """Verify the variables of a renamed view without evaluating either array."""
        payload = self._checkpoint_payload(revision_id)
        return isinstance(payload, xr.DataArray) and same_input(
            payload, data.rename(payload.name), read=False
        )

    def checkpoint_snapshot(self, revision_id: str) -> xr.DataArray:
        """Share immutable buffers with the writer without replaying virtual steps."""
        payload = self._checkpoint_payload(revision_id)
        if payload is None:
            raise ValueError(f"Revision {revision_id!r} has no data checkpoint")
        return _copy_checkpoint_metadata(payload() if callable(payload) else payload)

    def recorded_lineage(self, revision_id: str) -> tuple[DataRevision, ...]:
        """Return each recorded ancestor once, before the revision that used it."""
        return self.recorded_revisions((revision_id,))

    def recorded_revisions(
        self, roots: Iterable[str], *, primary_only: bool = False
    ) -> tuple[DataRevision, ...]:
        """Read accepted operands only. Future bindings do not belong to the export."""
        return copy.deepcopy(
            recorded_ancestry(
                roots,
                lambda key: self._revisions[key].record,
                primary_only=primary_only,
            )
        )

    def _check_new_entry(self, entry_id: str) -> None:
        check_id(entry_id)
        if self.has_source(entry_id):
            raise ValueError(f"ImageTool entry {entry_id!r} already exists")

    def add_source(
        self,
        entry_id: str,
        data: xr.DataArray,
        *,
        backing: FileVersion | None = None,
        auto: bool = False,
    ) -> str:
        self._check_new_entry(entry_id)
        generation = self._write_generation()
        owned = checkpoint_data(data, backing=backing)
        if self._generation != generation:
            self._check_new_entry(entry_id)
        revision_id = uuid.uuid4().hex
        stored = _StoredRevision(
            DataRevision(revision_id, None, True, backing), revision_id, None, owned, ()
        )
        update = _Publication(self, {revision_id: stored})
        entry = ImageToolEntry(
            entry_id,
            revision_id,
            None,
            auto,
            revision_id,
        )
        update.bind(entry, owned, owned)
        update.commit()
        return revision_id

    def _frame_origin(
        self, prepared: _PreparedInputData, *, image_cast: bool
    ) -> tuple[FileLoad | None, ToolProvenanceSpec | None]:
        from erlab._provenance._files import (
            _load_provenance_from_file_details,
            _resolve_load_func,
        )
        from erlab._provenance._model import ReplayStep

        path = prepared.file_path
        if path is None:
            return None, None
        loader = prepared.load_func
        if all(op.frame_action() == "storage" for op in prepared.operations):
            resolved = _resolve_load_func(
                loader,
                cast_float64=image_cast,
                radian_coords=prepared.radian_coords,
            )
            if resolved is not None:
                load = self.file_origin(
                    str(path),
                    resolved.replay_call(
                        computed_after=0 if prepared.computed else None
                    ),
                )
                if load is not None:
                    return load, None

        # Custom loaders and reductions keep their replay steps on the checkpoint.
        return None, _load_provenance_from_file_details(
            path,
            loader,
            cast_float64=image_cast,
            computed=prepared.computed,
            radian_coords=prepared.radian_coords,
            replay_steps=tuple(
                ReplayStep(operation=op, input_policy="current")
                for op in prepared.operations
            ),
        )

    def capture_frame(
        self,
        uid: str,
        prepared: _PreparedInputData,
        undo: ExitStack,
        *,
        independent: bool,
        threshold_mb: int,
    ) -> CapturedCheckpoint:
        """Admit a scan and its original file or selection before local view steps."""
        from erlab._provenance._files import SessionFile
        from erlab._provenance._operations import (
            AssignAttrsOperation,
            AssignScalarCoordOperation,
        )

        store = self.checkpoints
        if store is None:
            raise ValueError("The workspace has no input store")
        steps = (
            ()
            if independent
            else self._frame_steps(self.frame_input(uid)[1], prepared.data)
        )
        if any(step.frame_action() == "storage" for step in steps):
            threshold_mb = 0
        prepared = prepared.for_image(threshold_mb, capture=True)
        data = prepared.data
        # The incoming values already replace the released selection.
        if not independent and (selected := self.declared_selection(uid)) is not None:
            for step in selected.selection:
                if isinstance(step, AssignAttrsOperation | AssignScalarCoordOperation):
                    data = step.apply(data)
        image_cast = prepared.source_dtype != prepared.data.dtype
        load, spec = self._frame_origin(prepared, image_cast=image_cast)
        if independent and load is not None:
            steps = self._frame_steps(prepared.operations, data)
        key = store.add(
            data,
            spec,
            source_owner_uid=uid,
            graph_owned=True,
            backing=prepared.file_backing,
        )
        undo.callback(store.discard_unpublished, key)
        return CapturedCheckpoint(
            uid,
            key,
            store._captured_data(key),
            file_load=load,
            backing=prepared.file_backing,
            preparation=steps,
            session_file=SessionFile.capture(prepared.file_path, prepared.load_func),
            image_cast=image_cast,
        )

    def receive_watch(self, watch: WatchedInput | None) -> None:
        """Associate a notebook variable with one incoming frame."""
        if watch is not None and watch.can_reference():
            self._watches[watch.entry_id] = watch

    def revoke_watch(self, entry_id: str) -> None:
        """Keep the connection open after its variable has changed."""
        self._watches.pop(entry_id, None)

    def watch(self, entry_id: str) -> WatchedInput | None:
        return self._watches.get(entry_id)

    def watched_input(self, revision: str) -> WatchedInput | None:
        """Name only the exact incoming frame, even if its view has changed."""
        stored = self._revisions.get(revision)
        watch = stored.watch if stored is not None else None
        if watch is not None and self._watches.get(watch.entry_id) is watch:
            return watch
        return None

    def frame_input(self, uid: str) -> tuple[str, tuple[ToolProvenanceOperation, ...]]:
        """Return the frame and the local corrections that apply to the next scan."""
        key = self.source_revision(uid)
        steps = []
        while True:
            applied = self._revisions[key].record.producer
            if (
                not isinstance(applied, Application)
                or not applied.operation.frame_action()
            ):
                break
            if applied.origin("data").entry_id is not None:
                break
            steps.append(copy.deepcopy(applied.operation))
            key = applied.operands[0][1]
        return key, tuple(reversed(steps))

    @staticmethod
    def _frame_steps(
        steps: tuple[ToolProvenanceOperation, ...], data: xr.DataArray
    ) -> tuple[ToolProvenanceOperation, ...]:
        """Keep compatible chunk sizes when a scan gains or loses axes."""
        from erlab._provenance._operations import ChunkOperation

        accepted = []
        for step in steps:
            if (
                isinstance(step, ChunkOperation)
                and step.chunks != "auto"
                and not step.chunks.keys() <= set(data.dims)
            ):
                chunks = {
                    dim: size for dim, size in step.chunks.items() if dim in data.dims
                }
                if not chunks:
                    continue
                step = ChunkOperation(
                    chunks=chunks,
                    chunk_size=step.chunk_size if "auto" in chunks.values() else None,
                )
            accepted.append(step)
        return tuple(accepted)

    def prepare_snapshot(
        self, data: xr.DataArray, layout: tuple[ToolProvenanceOperation, ...]
    ) -> xr.DataArray:
        """Apply compatible view changes to a scan without reading its pixels."""
        for step in self._frame_steps(layout, data):
            data = step.apply(data)
        return data

    def replace_frames(
        self,
        frames: Sequence[CapturedCheckpoint],
        *,
        on_commit: Callable[[], None],
        watch: WatchedInput | None = None,
        mode: typing.Literal["override", "replace", "independent"] = "override",
        snapshots: tuple[str, ...] = (),
        install_peers: AbstractContextManager[Installation] | None = None,
    ) -> None:
        """Install new scans or override a connected result until its next update."""
        generation = self._write_generation()
        result = _Evaluation()
        replacements: set[str] = set()
        for frame in frames:
            uid, key, data = frame.entry_id, frame.revision_id, frame.data
            if uid in result.entries or not isinstance(data, xr.DataArray):
                raise ValueError("Supply one array per window.")
            entry = self._entries.get(uid)
            if (
                (entry is not None and entry.tracked_inputs)
                or key in self._revisions
                or key in result.revisions
            ):
                raise ValueError("Expected a new ImageTool frame.")
            # A plain assignment supplies the complete array. It must not
            # read or inherit corrections from the window it replaces.
            steps = frame.preparation
            if steps is None:
                steps = (
                    ()
                    if mode == "independent"
                    else self._frame_steps(self.frame_input(uid)[1], data)
                )
            if frame.backing is not None:
                result.files.record(frame.backing)
            result.revisions[key] = frame.stored_revision()
            display = frame.display
            if watch is not None and watch.entry_id == uid:
                result.revisions[key].watch = watch
                display = self.display_filter(uid)
            result.entries[uid] = _EntryResult((key, data), (key, data))
            if steps:
                self._apply_unary_steps(result, uid, steps)
            self._restore_history_display(result, uid, display)
            if (
                mode == "override"
                and entry is not None
                and (uid in self._declared or self._live_sources(uid))
            ):
                # The new frame has no recorded inputs. Preserve only the
                # calculation that the next Update should run.
                if (selected := self.declared_selection(uid)) is not None:
                    result.entries[uid] = replace(
                        result.entries[uid],
                        selection=replace(
                            selected, revision_id=None, snapshot_token=None
                        ),
                    )
                elif (
                    entry.recipe is None
                    and self._revisions[entry.source_revision_id].links
                ):
                    result.retained_recipes[uid] = self._program_view(
                        EarlierStep(entry.source_revision_id)
                    )
                else:
                    result.retained_recipes[uid] = entry.recipe
            else:
                # A replacement of a file or detached array starts a new history.
                replacements.add(uid)

        def check_current() -> None:
            if self._generation != generation:
                raise _SupersededEvaluation("An input changed during replacement")

        def commit() -> None:
            for uid in itertools.chain(snapshots, result.entries):
                self.revoke_watch(uid)
            self.receive_watch(watch)
            on_commit()

        self._publish(
            result,
            targets=replacements,
            auto=dict.fromkeys(replacements, False),
            check_current=check_current,
            on_commit=commit,
            snapshots=snapshots,
            install_peers=install_peers,
        )

    def adopt_checkpoint(
        self,
        entry_id: str,
        revision_id: str,
        owned: xr.DataArray | CheckpointReader,
        *,
        file_load: FileLoad | None = None,
        backing: FileVersion | None = None,
        display: ToolProvenanceOperation | None = None,
        rollback: ExitStack | None = None,
        auto: bool = False,
        image_cast: bool | None = None,
    ) -> None:
        """Bind an already protected checkpoint from the host revision store."""
        self._write_generation()
        session_file = None
        if (
            file_load is None
            and self._resources is not None
            and self.checkpoints is not None
            and not self.checkpoints.has_provenance(revision_id)
            and self.declared_selection(entry_id) is None
        ):
            session_file = self._resources.initial_file(entry_id)
        self._bind_checkpoint(
            CapturedCheckpoint(
                entry_id,
                revision_id,
                owned,
                file_load,
                display,
                backing,
                auto=auto,
                session_file=session_file,
                image_cast=image_cast,
            ),
            rollback=rollback,
        )

    def _bind_checkpoint(
        self,
        checkpoint: CapturedCheckpoint,
        publication: _Publication | None = None,
        *,
        rollback: ExitStack | None = None,
    ) -> _EntryResult | None:
        entry_id, revision_id = checkpoint.entry_id, checkpoint.revision_id
        owned, display = checkpoint.data, checkpoint.display
        check_id(entry_id)
        check_id(revision_id)
        if not isinstance(owned, xr.DataArray | CheckpointReader):
            raise TypeError("A checkpoint must be a DataArray or a checkpoint reader")
        current = self._entries.get(entry_id)
        if (
            current is not None
            and current.source_revision_id == revision_id
            and display is None
            and current.revision_id == revision_id
            and publication is None
        ):
            return None
        # An explicit edit replaces the bindings. A first read must preserve them.
        if publication is not None:
            if (selected := checkpoint.selection) is not None:
                if checkpoint.inputs:
                    raise ValueError("A selection supplies its own input")
                if any(self._input_version_changes(selected)):
                    raise _SupersededEvaluation("The selection's input changed")
                publication.accept(entry_id, selected)
            else:
                publication.declare(
                    entry_id,
                    _PendingReader(checkpoint.inputs) if checkpoint.inputs else None,
                )
        return self._publish_adopted(
            entry_id,
            checkpoint.stored_revision(),
            owned,
            display=display,
            auto=checkpoint.auto,
            publication=publication,
            rollback=rollback,
        )

    def admit_source(
        self,
        uid: str,
        key: str,
        *,
        image: bool,
        image_cast: bool | None,
        spec: ToolProvenanceSpec | None,
        original: SourceLayout | None,
        layout_changed: bool,
        file: _FileInput | None,
        preparation: tuple[ToolProvenanceOperation, ...],
        file_data: xr.DataArray | None,
        display: ToolProvenanceOperation | None,
        rollback: ExitStack | None,
    ) -> tuple[str, ...]:
        """Accept external data once. A declared source already owns its bindings."""
        store = self.checkpoints
        if store is None:
            raise ValueError("No input store for this source")
        selected = self.declared_selection(uid) is not None
        if original is not None and not selected:
            load = None
            if file is not None and file.call is not None:
                load = self.file_origin(file.backing.path, file.call)
            elif file_data is not None and spec is not None and spec.kind == "file":
                load = self.legacy_file_origin(spec)
            # The viewer already knows its original name. Inspecting
            # the checkpoint here would read a whole scan when closing it.
            if load is not None or (spec is None and layout_changed):
                self.adopt_view(
                    uid,
                    original,
                    file_load=load,
                    image_cast=image_cast,
                    backing=None if file is None else file.backing,
                    preparation=preparation,
                    file_data=file_data,
                    source=(key, store._captured_data(key)),
                    display=display,
                    rollback=rollback,
                )
                return ()
            if spec is not None and spec._recording is not None:
                extra = spec._recording.admit(self, uid, key, display, rollback)
                if extra is not None:
                    return extra
        with ExitStack() as undo:
            if image and not selected:
                self._observe_inputs(
                    (ref.source.entry_id for ref in self.declared_inputs(uid)), undo
                )
            self.adopt_checkpoint(
                uid,
                key,
                store.graph_checkpoint(key),
                file_load=None if selected else self.checkpoint_file(spec),
                image_cast=image_cast,
                auto=self.auto_enabled(uid),
                display=display,
                rollback=rollback,
            )
            if rollback is None:
                undo.pop_all()
            else:
                rollback.enter_context(undo.pop_all())
        return ()

    def adopt_recorded(
        self,
        entry_id: str,
        data: xr.DataArray,
        lineage: tuple[DataRevision, ...],
        *,
        revision_ids: Mapping[str, str],
        display: ToolProvenanceOperation | None = None,
        rollback: ExitStack | None = None,
    ) -> None:
        """Import detached history without connecting to any live window.

        Only the final result has an array. An earlier calculation can run
        again if every input leads to an identified file.
        """
        self._write_generation()
        check_id(entry_id)
        root = lineage[-1].revision_id
        staged: dict[str, _StoredRevision] = {}
        for row in lineage:
            final = row.revision_id == root
            current = revision_ids[row.revision_id]
            check_id(current)
            producer = row.producer
            recipe: Recipe | FileLoad | None = None
            parents: tuple[_StoredRevision, ...] = ()
            if isinstance(producer, Application):
                producer = Application(
                    copy.deepcopy(producer.operation),
                    tuple(
                        (InputOrigin(origin.slot, origin.role), revision_ids[parent])
                        for origin, parent in producer.operands
                    ),
                )
                parents = tuple(staged[parent] for _, parent in producer.operands)
                if all(parent.recipe is not None for parent in parents):
                    recipe = Recipe._from_snapshot(
                        producer.operation,
                        tuple(
                            (origin.slot, EarlierStep(parent))
                            for origin, parent in producer.operands
                        ),
                        origins=producer.recipe_origins(),
                        code_owner=producer.code_owner,
                    )
            elif isinstance(producer, FileLoad):
                producer = FileLoad(
                    self.file_source(producer.source.path), producer.call
                )
                if row.backing is not None:
                    recipe = producer
            elif not final and self.checkpoints is not None:
                # A saved script can refer to earlier steps without any of
                # their arrays. Retain those records without evaluating them.
                parents = tuple(
                    staged[p]
                    for p in self.checkpoints.checkpoint_inputs(
                        current, staged.keys()
                    ).revisions
                )
            staged[current] = _StoredRevision(
                replace(
                    row, revision_id=current, producer=producer, checkpointed=final
                ),
                current,
                recipe,
                data if final else None,
                parents,
            )
        stored = staged[revision_ids[root]]
        self._publish_adopted(
            entry_id,
            stored,
            data,
            display=display,
            ancestors=tuple(staged.values()),
            rollback=rollback,
        )

    def _record_unary(
        self,
        parent: _StoredRevision,
        revision_id: str,
        operation: ToolProvenanceOperation,
        binding: Binding,
        *,
        data_role: ScriptInputDataRole = "displayed",
        code_owner: str | None = None,
    ) -> _StoredRevision:
        check_id(revision_id)
        recipe = Recipe._from_snapshot(
            copy.deepcopy(operation),
            (("data", binding),),
            code_owner=code_owner,
            origins=(InputOrigin("data", data_role),)
            if data_role != "displayed"
            else (),
        )
        application = recipe._captured.application(
            (("data", parent.record.revision_id),)
        )
        # Future inputs of an edited earlier step can differ from every recorded
        # operand. A later edit can consume this revision after its entry moves.
        parents: tuple[_StoredRevision, ...] = (parent,)
        if isinstance(binding, EarlierStep) and binding.pending is not None:
            parents = (
                parent,
                *(
                    self._revisions[key]
                    for key in self._recipe_revisions(binding.pending.recipe)
                ),
            )
        return _StoredRevision(
            DataRevision(revision_id, application, False),
            revision_id,
            recipe,
            None,
            parents,
        )

    def _stage_raw_input(
        self,
        source_id: str,
        data: xr.DataArray | None,
        staged: dict[str, _StoredRevision],
    ) -> _StoredRevision:
        check_id(source_id)
        stored = self._revisions.get(source_id) or staged.get(source_id)
        if stored is None:
            if data is None:
                raise ValueError("The recorded tool input is missing")
            stored = _StoredRevision(
                DataRevision(source_id, None, True),
                source_id,
                None,
                protected_data(data),
                (),
            )
            staged[source_id] = stored
        return stored

    def _stage_tool_input(
        self,
        item: ToolInput,
        staged: dict[str, _StoredRevision],
        setup: tuple[ToolProvenanceOperation, ...],
    ) -> _StoredRevision:
        source_id = item.revision_id
        stored = self._stage_raw_input(source_id, None, staged)
        binding: Binding = item.source if item.target else Pin(source_id)
        selection = zip(item.selection, item.code_owners, strict=True)
        for step, owner in itertools.chain(selection, ((op, None) for op in setup)):
            target = uuid.uuid4().hex
            stored = self._record_unary(
                stored,
                target,
                step,
                binding,
                code_owner=owner,
                data_role=item.role
                if not isinstance(binding, EarlierStep)
                else "displayed",
            )
            staged[target] = stored
            binding = EarlierStep(target)
        return stored

    def _stage_tool_inputs(
        self,
        slots: Sequence[str],
        inputs: Mapping[str, ToolInput],
        staged: dict[str, _StoredRevision],
        setup: tuple[ToolProvenanceOperation, ...] = (),
    ) -> tuple[tuple[_StoredRevision, ...], tuple[InputOrigin, ...]]:
        """Use the operation's slot order and record each role at its first use."""
        if inputs.keys() != set(slots):
            raise ValueError("Tool inputs must match the operation slots")
        parents = []
        origins = []
        for slot in slots:
            item = inputs[slot]
            steps = setup if slot == "data" else ()
            parents.append(self._stage_tool_input(item, staged, steps))
            if not item.selection and not steps and item.role == "source":
                origins.append(InputOrigin(slot, item.role))
        return tuple(parents), tuple(origins)

    def _stage_preview_application(
        self,
        inputs: Mapping[str, ToolInput],
        operations: tuple[ToolProvenanceOperation, ...],
        staged: dict[str, _StoredRevision],
        code_owner: str | None,
    ) -> tuple[Application, tuple[_StoredRevision, ...]]:
        """Record each selection once, then share its revision across the run."""
        slots = ("data", *operations[-1].input_slots())
        parents, origins = self._stage_tool_inputs(
            slots, inputs, staged, operations[:-1]
        )
        application = Application.from_inputs(
            operations[-1].model_copy(deep=True),
            tuple(
                (name, parent.record.revision_id)
                for name, parent in zip(slots, parents, strict=True)
            ),
            origins=origins,
            code_owner=code_owner,
        )
        return application, parents

    def read_operand(
        self,
        item: ToolInput | _ToolOperand,
        raw: xr.DataArray | None = None,
        *,
        approvals: list[CodeTrustEntry] | None = None,
    ) -> xr.DataArray:
        """Apply the same native selection on admission, restore and refresh."""
        from erlab._provenance._model import apply_live_operations

        if raw is None:
            root = Pin(item.revision_id)
            raw = self._evaluate(self._plan(root)).values[root][1]
        data = protected_data(raw)
        if not item.selection and item.source_kind != "selection":
            return data
        authorization = self._approval(selection_code_trust_entries(item), approvals)
        selected = apply_live_operations(
            data,
            item.selection,
            sort_coords=item.source_kind in (None, "selection"),
            authorization=authorization,
            routine_source=self._routine_source,
        )
        return protected_data(selected)

    @staticmethod
    def _resolved_operand(item: ToolInput, binding: Binding, key: str) -> ToolInput:
        # A reloaded closed source becomes a file step owned by this branch.
        if isinstance(binding, EarlierStep) and binding.revision_id != key:
            return replace(
                item, source=EarlierStep(key), revision_id=key, fixed_role=item.role
            )
        return replace(item, revision_id=key)

    def _tool_setup(
        self, application: Application, inputs: Sequence[ToolInput]
    ) -> tuple[dict[str, ToolInput], tuple[ToolProvenanceOperation, ...]]:
        """Bind the recorded slots and check the steps after the primary selection."""
        operands = tool_operands(inputs, application.operation.input_slots())
        setup: tuple[ToolProvenanceOperation, ...] = ()
        for origin, key in application.operands:
            slot = origin.slot
            item = operands[slot]
            role = origin.role
            steps = []
            while key != item.revision_id:
                previous = self._revisions[key].record.producer
                if not isinstance(previous, Application) or len(previous.operands) != 1:
                    raise ValueError("The recorded tool input is unavailable")
                steps.append(previous)
                role = previous.data_role
                key = previous.operands[0][1]
            if item.role != role:
                raise ValueError("The tool input changed roles")
            steps.reverse()
            count = len(item.selection)
            if len(steps) < count or any(
                step.code_owner != owner
                or _setting_key(step.operation) != _setting_key(operation)
                for step, operation, owner in zip(
                    steps[:count], item.selection, item.code_owners, strict=True
                )
            ):
                raise ValueError(
                    "The selected input does not match the recorded tool input"
                )
            if slot == "data":
                setup = tuple(step.operation for step in steps[count:])
            elif len(steps) != count:
                raise ValueError("Unexpected preprocessing of an additional tool input")
        return operands, setup

    def _check_tool_target(self, entry_id: str, request: ToolRequest) -> None:
        if request.entry_id != entry_id or not self.request_current(request):
            raise _SupersededEvaluation("The inputs changed during the calculation")

    def _stage_tool_result(
        self,
        staged: dict[str, _StoredRevision],
        request: ToolRequest,
        work: Calculation,
        result: CalculationResult,
    ) -> tuple[ImageToolEntry, xr.DataArray]:
        """Stage the numerical outputs under the original submitted operations."""
        entry_id, tracked_inputs = request.entry_id, request.inputs
        entry = self._entries.get(entry_id) or self._empty_tool_entry(
            entry_id, tracked_inputs
        )
        key, data, report = uuid.uuid4().hex, result.data, result.report
        if report is not None and not report.data_vars:
            raise ValueError("Expected a nonempty calculation report")
        variables = () if report is None else tuple(map(str, report.data_vars))
        if self._running[entry_id].pending.command.submitted is None and set(
            variables
        ) != set(entry.report_variables):
            raise ValueError(
                "Refreshed report variables differ from the accepted calculation"
            )
        applied, parents = self._stage_preview_application(
            tool_operands(tracked_inputs, work.operations[-1].input_slots()),
            work.operations,
            staged,
            work.code_owner,
        )
        retain = (
            result.processed is None or report is not None or bool(result.secondary)
        )
        if applied.is_source_view and any(
            item.primary and item.revision_id == parents[0].record.revision_id
            for item in tracked_inputs
        ):
            # An identity view has no independent result. Use the graph's
            # operand, including its file guard and calculation chunks.
            parent = parents[0]
            raw = parent.checkpoint
            if raw is None:
                raw = self._checkpoint_payload(parent.record.revision_id)
            if raw is None:
                raise ValueError("Missing source view input")
            data = protected_data(raw() if callable(raw) else raw)
        else:
            # A worker may reuse its buffers as soon as this call returns.
            data = checkpoint_data(data)
        staged[key] = _StoredRevision(
            DataRevision(key, applied, retain),
            key,
            None,
            data if retain else None,
            parents,
            report=None if report is None else self._capture_report(report),
            parts=result.parts,
        )
        additional = []
        for (name, step), array in zip(
            work.secondary_steps, result.secondary, strict=True
        ):
            check_output_id(name)
            output_key = uuid.uuid4().hex
            staged[output_key] = _StoredRevision(
                DataRevision(output_key, replace(applied, operation=step), True),
                output_key,
                None,
                checkpoint_data(array),
                parents,
            )
            additional.append((name, output_key))
        accepted = ImageToolEntry(
            entry_id,
            key,
            None,
            entry.auto,
            key,
            outputs=tuple(additional),
            tracked_inputs=tracked_inputs,
            report_variables=variables,
            recalculate=entry.recalculate,
        )
        return accepted, data

    def _bind_tool_views(self, update: _Publication, entry_id: str) -> None:
        """Bind current followers at publication. Other workers may have paused."""
        entry = update.entries[entry_id]
        tracked_inputs = entry.tracked_inputs
        applied = update._stored(entry.revision_id).record.producer
        # Independent targets already have their own Follow or Pin.
        bindings = {
            Follow(entry_id, view_id=view)
            for item in tracked_inputs
            if item.primary
            for view, _ in item.views
        }
        if bindings:
            pinned: dict[Follow, Recipe] = {}

            def bind_targets(
                binding: Follow, steps: tuple[Recipe, ...]
            ) -> tuple[tuple[ToolProvenanceOperation, ...], Recipe]:
                operations = tuple(item._captured.operation for item in steps)
                if binding not in pinned:
                    pinned[binding] = self._tool_recipe(
                        binding, operations, tracked_inputs, applied, update.revisions
                    )
                return operations, pinned[binding]

            for uid in self._recipe_followers(entry_id):
                self._stage_tool_output(update, uid, bindings, bind_targets)

    def bind_tool_inputs(
        self,
        uid: str,
        arrays: Mapping[str, xr.DataArray],
        inputs: Sequence[ScriptInput],
        *,
        primary: str | None,
        outputs: Mapping[str, Mapping[str, str]],
        targets: Mapping[str, str] | None,
        observe: Callable[[str], str | None],
        rollback: ExitStack,
    ) -> tuple[ToolInput, ...]:
        """Bind selected windows, released operands and fixed constructor arguments."""
        store = self.checkpoints
        if store is None:
            raise ValueError("A tool needs a checkpoint store")
        views: dict[str, list[tuple[str, str]]] = {}
        for view, bindings in outputs.items():
            for slot, name in bindings.items():
                views.setdefault(name, []).append((view, slot))
        declared = {item.name: item for item in inputs}
        if not declared.keys() <= arrays.keys() or not views.keys() <= arrays.keys():
            raise ValueError("Missing calculation input")
        tracked = []
        for name, value in arrays.items():
            source: Binding
            item = declared.get(name)
            label = name if item is None else item.label
            transform = None if item is None else item.parsed_source_spec()
            if item is not None and targets is not None:
                parent = targets[name]
                label = observe(parent) or label
                live = Follow(parent, item.data_role)
                key = self._bound_revision(live)
                source = live if item.follow_source else Pin(key)
            elif (
                item is not None
                and (key := item.revision_id) is not None
                and (self.has_revision(key) or store.has_data(key))
            ):
                # A released operand may have lost its window. Only a recorded
                # file with a known selection can then supply a newer scan.
                source = Pin(key)
                if item.follow_source and item.node_uid is not None:
                    observe(item.node_uid)
                    if self.has_source(item.node_uid):
                        source = Follow(item.node_uid, item.data_role)
                    elif (
                        (record := store.get(key)) is not None
                        and (spec := record.provenance_spec) is not None
                        and spec.kind == "file"
                        and not spec.steps
                        and (load := self.legacy_file_origin(spec)) is not None
                    ):
                        source = EarlierStep(key, PendingRecipe(load))
            else:
                key = store.add(value, source_owner_uid=uid, graph_owned=True)
                rollback.callback(store.discard_unpublished, key)
                source = Pin(key)
                # The constructor already holds the selected values.
                transform = None
            kind = None if transform is None else transform.kind
            if kind == "script" or kind == "file":
                raise ValueError("A tool input requires a live selection")
            tracked.append(
                ToolInput(
                    name,
                    source,
                    key,
                    () if transform is None else transform.operations,
                    primary=name == primary,
                    views=tuple(views.get(name, ())),
                    fixed_role=item.data_role
                    if item is not None and not isinstance(source, Follow)
                    else "displayed",
                    label=label,
                    source_kind=kind,
                )
            )
        return tuple(tracked)

    def register_tool(
        self,
        entry_id: str,
        tracked_inputs: tuple[ToolInput, ...],
        captured_inputs: Mapping[str, xr.DataArray],
        *steps: ToolProvenanceOperation,
        source: ImportedResult | CompletedCalculation | CompletedFits | None = None,
        recalculate: bool = True,
        auto: bool = False,
        request: _RequestState | None = None,
    ) -> None:
        """Admit an editor with either a raw array or instructions."""
        self._write_generation()
        self._check_new_entry(entry_id)
        if steps and Calculation.needs_worker(steps[-1]):
            raise ValueError("Attach the tool before starting a background calculation")
        registration = _Publication(self)
        if request is None:
            request = self._stale.get(entry_id, _CHANGED).request
        if request:
            registration.requests[entry_id] = request
        for key, raw in captured_inputs.items():
            self._stage_raw_input(key, raw, registration.revisions)
        entry = replace(
            self._empty_tool_entry(entry_id, copy.deepcopy(tracked_inputs)),
            recalculate=recalculate,
            auto=auto,
        )
        registration.entries[entry_id] = entry
        if source is None or isinstance(source, ImportedResult):
            edit = _ToolStep.edit(entry, steps, source)
        else:
            from erlab._provenance._operations._rows import CompletedFits

            if type(source) not in (CompletedCalculation, CompletedFits):
                raise TypeError("Expected a completed native calculation")
            if steps:
                raise ValueError("A completed calculation already has an operation")
            edit = _ToolStep.edit(entry, (source.operation,))
            edit = replace(edit, completed=source)
        self._run(
            _Update(entry_id, "refresh", submitted=edit),
            registration=registration,
        )

    def _empty_tool_entry(
        self, entry_id: str, tracked_inputs: tuple[ToolInput, ...]
    ) -> ImageToolEntry:
        current = self._entries.get(entry_id)
        if current is not None and self.has_followers(entry_id):
            # Existing views retain their last accepted result until the next run.
            return replace(
                current,
                preview_unavailable=True,
                report_variables=(),
                tracked_inputs=tracked_inputs,
            )
        raw = next((item.revision_id for item in tracked_inputs if item.primary), None)
        if raw is None:
            raise ValueError("Expected one primary tool input")
        return ImageToolEntry(
            entry_id,
            raw,
            None,
            current is not None and current.auto,
            raw,
            recalculate=current is None or current.recalculate,
            preview_unavailable=True,
            tracked_inputs=tracked_inputs,
        )

    def adopt_view(
        self,
        entry_id: str,
        original: SourceLayout,
        *,
        file_load: FileLoad | None = None,
        image_cast: bool | None = None,
        backing: FileVersion | None = None,
        file_data: xr.DataArray | None = None,
        preparation: tuple[ToolProvenanceOperation, ...] = (),
        source: tuple[str, xr.DataArray],
        display: ToolProvenanceOperation | None,
        rollback: ExitStack | None = None,
    ) -> None:
        """Admit a source and its preparation and rename steps on first use."""
        source_key, source_data = source
        steps = preparation + original.changes(source_data.name)
        if not steps:
            self.adopt_checkpoint(
                entry_id,
                *source,
                file_load=file_load,
                image_cast=image_cast,
                backing=backing,
                display=display,
                rollback=rollback,
            )
            return
        self._write_generation()
        check_id(entry_id)
        check_id(source_key)
        # If the source has already been captured, its record is authoritative.
        # Otherwise stage the whole chain before exposing any of its revision IDs.
        staged: list[_StoredRevision] = []
        stored = self._revisions.get(source_key)
        if stored is None:
            raw_key = uuid.uuid4().hex
            # The accepted signal already has the file selection's display
            # dtype. Acquisition settings change only coordinates and attrs.
            # Reuse the signal so an edit cannot resurrect the integer buffer
            # or read a lazy file twice.
            raw = source_data.rename(original.name)
            if file_data is not None:
                raw = file_data.copy(deep=False, data=raw.data)
                if file_load is not None and file_load.call.radian_coords:
                    from erlab._provenance._files import _convert_angles

                    raw = _convert_angles(raw, file_load.call.radian_coords)
            owned = (
                checkpoint_data(raw, backing=backing) if file_load is not None else raw
            )
            stored = _StoredRevision(
                DataRevision(raw_key, file_load, True, backing, image_cast=image_cast),
                raw_key,
                file_load,
                owned,
                (),
            )
            for index, operation in enumerate(steps):
                staged.append(stored)
                key = source_key if index + 1 == len(steps) else uuid.uuid4().hex
                stored = self._record_unary(
                    stored, key, operation, stored.recorded_input()
                )
                if index >= len(preparation):
                    stored.layout_input = original
        self._publish_adopted(
            entry_id,
            stored,
            source_data,
            display=display,
            ancestors=staged,
            rollback=rollback,
        )

    def _publish_adopted(
        self,
        entry_id: str,
        stored: _StoredRevision,
        owned: xr.DataArray | CheckpointReader,
        *,
        display: ToolProvenanceOperation | None = None,
        auto: bool = False,
        ancestors: Sequence[_StoredRevision] = (),
        publication: _Publication | None = None,
        rollback: ExitStack | None = None,
    ) -> _EntryResult | None:
        if publication is None and self.has_calculation(entry_id):
            raise ValueError("A checkpoint cannot replace an accepted calculation.")
        source_id = stored.record.revision_id
        # A batch can restore the same saved input in several windows. Their
        # roots and the weak revision index must refer to the same record.
        update = publication or _Publication(self)
        stored = update.revisions.get(source_id) or self._revisions.get(
            source_id, stored
        )
        shown, values = stored, owned
        if display is not None:
            if isinstance(owned, CheckpointReader):
                owned = owned()
            shown = self._record_display(
                stored,
                Pin(source_id) if stored.recipe is None else EarlierStep(source_id),
                uuid.uuid4().hex,
                display,
                owned.dims,
            )
            values = self._apply_display(shown, owned)
        revision_id = shown.record.revision_id
        if entry_id not in self._entries:
            self._check_new_entry(entry_id)
            if publication is None and entry_id in self._watches:
                raw = ancestors[0] if ancestors else stored
                raw.watch = self._watches[entry_id]
        if entry_id in self._declared:
            auto = self.auto_enabled(entry_id)
        entry = ImageToolEntry(entry_id, revision_id, stored.recipe, auto, source_id)
        for item in (*ancestors, stored, shown):
            update.revisions.setdefault(item.record.revision_id, item)
        update.bind(entry, owned, values)
        # A read can replace the storage for a result without completing it.
        # Check the program against its live sources after all rows are bound.
        update.recheck.add(entry_id)
        if publication is not None:
            return _EntryResult((source_id, owned), (revision_id, values))
        if entry_id in self._entries:
            update.source_changes.add(entry_id)
        if rollback is not None:
            update.prepare()
            # A retained traceback can hold the proposed readers alive.
            # Remove only IDs first exposed by this observation.
            for owner in update.readers:
                rollback.callback(self.restore_inputs_on_failure(owner))
            for key in update.revisions:
                if key not in self._revisions:
                    rollback.callback(self._revisions.pop, key, None)
            for key in update.visible:
                if key not in self._displayed:
                    rollback.callback(self._displayed.pop, key, None)
        update.commit()
        return None

    def _register_visible(self, key: str, visible: _VisibleRevision) -> None:
        self._displayed[key] = visible
        if self.checkpoints is None or visible.stored.record.checkpointed:
            return
        # A copy can still read the original checkpoint after the source
        # closes. Release the array with its last reader.
        owner: _VisibleRevision | CheckpointReader = visible
        if isinstance(visible.payload, CheckpointReader):
            if visible.payload.key != key:
                return
            owner = visible.payload
        weakref.finalize(owner, self.checkpoints.release_checkpoint, key).atexit = False

    def _hold_visible(self, key: str, data: _Payload) -> _VisibleRevision:
        visible = self._displayed.get(key)
        if visible is None:
            visible = _VisibleRevision(self._revisions[key], data)
            self._register_visible(key, visible)
        return visible

    @staticmethod
    def _program_view(source: EarlierStep) -> Recipe:
        """Keep a saved program on its own revision across a manual override."""
        from erlab._provenance._model import _SourceViewOperation

        return Recipe.bind(_SourceViewOperation(source_kind="full_data"), source)

    def _previous_step(
        self, revision_id: str, recipe: Recipe | FileLoad | None
    ) -> Pin | EarlierStep:
        stored = self._revisions[revision_id]
        if recipe is stored.recipe:
            return stored.recorded_input()
        if recipe is None:
            return Pin(revision_id)
        return EarlierStep(revision_id, PendingRecipe(recipe))

    def _replacement_selection(self, uid: str) -> DeclaredInput | None:
        """Keep callbacks and selections requiring approval with their owner."""
        from erlab._provenance._operations import ExtensionRoutineOperation
        from erlab._provenance._trust import provenance_operation_requires_code_trust

        selected = self.declared_selection(uid)
        if (
            selected is None
            or selected.source_kind is None
            or any(
                isinstance(step, ExtensionRoutineOperation)
                or provenance_operation_requires_code_trust(step)
                for step in selected.selection
            )
        ):
            return None
        return selected

    def _replacement_sources(self, uid: str) -> tuple[str, ...]:
        """List the images needed to keep the old value in a replacement."""
        selected = self._replacement_selection(uid)
        return (uid,) if selected is None else (uid, selected.source.entry_id)

    def _previous_input(
        self,
        entry: ImageToolEntry,
        role: ScriptInputDataRole,
        held: list[_VisibleRevision],
    ) -> Binding:
        """Keep the previous value and its calculation when replacing a result."""
        uid = entry.entry_id
        if (selected := self._replacement_selection(uid)) is not None:
            if self.source_state(uid) != "fresh":
                raise ValueError("Update this ImageTool before replacing its data.")
            # The selected scan is already available. Record the steps without
            # executing them again, including any filter the command read.
            binding: Binding = selected.source
            base = self._revisions[self._bound_revision(binding)]
            steps = [*selected.selection, *self.checkpoint_steps(uid)]
            key = entry.source_revision_id
            if role == "displayed":
                key = entry.revision_id
                if view := self.display_filter(uid):
                    steps.append(view)
            for step in steps:
                base = self._record_unary(base, uuid.uuid4().hex, step, binding)
                self._revisions[base.record.revision_id] = base
                binding = EarlierStep(base.record.revision_id)
            if isinstance(binding, EarlierStep):
                visible = self._displayed[key]
                base.reuse_image(visible.stored)
                held.append(
                    self._hold_visible(binding.revision_id, lambda: visible.data)
                )
            return binding
        source = self._previous_step(entry.source_revision_id, entry.recipe)
        if entry.recipe is None and (
            uid in self._declared
            or not all(map(self.has_source, self.followed_entries(uid)))
        ):
            raise ValueError(
                "Replace would disconnect this source. Open the result in a new window."
            )
        if role == "displayed" and entry.revision_id != entry.source_revision_id:
            view = typing.cast("Recipe", self._revisions[entry.revision_id].recipe)
            inputs = (("data", source),)
            if view._captured.inputs != inputs:
                view = view._with_inputs(inputs)
            return self._previous_step(entry.revision_id, view)
        return source

    def _record_display(
        self,
        base: _StoredRevision,
        binding: Pin | EarlierStep,
        key: str,
        operation: ToolProvenanceOperation,
        dims: tuple[Hashable, ...],
    ) -> _StoredRevision:
        view = DisplayFilter.bind(operation, dims)
        return self._record_unary(base, key, view, binding)

    def _apply(
        self,
        result: _Evaluation,
        application: Application,
        values: Mapping[str, xr.DataArray],
        *,
        parent_data: xr.DataArray | None = None,
    ) -> xr.DataArray:
        entries = calculation_code_trust_entries(
            application.operation, application.code_owner
        )
        return application.apply(
            values,
            authorization=self._approval(entries, result.approvals),
            routine_source=self._routine_source,
            parent_data=parent_data,
        )

    def _apply_display(
        self, stored: _StoredRevision, data: xr.DataArray
    ) -> xr.DataArray:
        application = typing.cast("Application", stored.record.producer)
        return stored.prepare_image(
            application.apply(
                {application.operands[0][1]: data}, routine_source=self._routine_source
            )
        )

    def _prepare_filter(
        self, entry: ImageToolEntry, operation: ToolProvenanceOperation
    ) -> tuple[_StoredRevision, xr.DataArray]:
        base_id = entry.source_revision_id
        raw = self._displayed[base_id].data
        filtered = self._record_display(
            self._revisions[base_id],
            self._previous_step(base_id, entry.recipe),
            uuid.uuid4().hex,
            operation,
            raw.dims,
        )
        return filtered, raw

    def preview_filter(self, entry_id: str, view: DisplayFilter) -> FilterPreview:
        """Calculate a preview without publishing it or invalidating readers."""
        entry = self._entries[entry_id]
        filtered, raw = self._prepare_filter(entry, view)
        result = FilterPreview(
            self._revisions[entry.source_revision_id],
            filtered,
            self._apply_display(filtered, raw),
        )
        self._filter_previews[entry_id] = result
        return result

    def _calculate_filter(
        self, entry: ImageToolEntry, filtered: _StoredRevision, raw: xr.DataArray
    ) -> xr.DataArray:
        preview = self._filter_previews.pop(entry.entry_id, None)
        if (
            preview is not None
            and preview._source is self._revisions[entry.source_revision_id]
            and preview._result.display_filter == filtered.display_filter
        ):
            filtered.reuse_image(preview._result)
            return preview._data
        return self._apply_display(filtered, raw)

    def set_display_operation(
        self, entry_id: str, operation: ToolProvenanceOperation | None
    ) -> str:
        """Publish a filter or restore the source."""
        return self.set_display_operations({entry_id: operation})[entry_id]

    def set_display_operations(
        self,
        changes: Mapping[str, ToolProvenanceOperation | None],
        *,
        stage: Callable[[str, str, DisplayFilter | None, xr.DataArray | None], None]
        | None = None,
    ) -> dict[str, str]:
        """Run each accepted filter once from its graph source."""
        generation = self._write_generation()
        entries = {uid: self._entries[uid] for uid in changes}
        keys: dict[str, str] = {}
        revisions: dict[str, _StoredRevision] = {}
        pending: dict[str, tuple[_StoredRevision, xr.DataArray]] = {}
        updates: dict[str, tuple[xr.DataArray, xr.DataArray]] = {}
        for uid, operation in changes.items():
            entry = entries[uid]
            base_id = entry.source_revision_id
            if operation is None:
                keys[uid] = base_id
                if entry.revision_id != base_id:
                    raw = self._displayed[base_id].data
                    updates[uid] = (raw, raw)
                continue
            staged, raw = self._prepare_filter(entry, operation)
            key = staged.record.revision_id
            if key in self._revisions or key in revisions:
                raise ValueError("An accepted filter needs its own revision ID")
            revisions[key] = staged
            keys[uid] = key
            pending[uid] = (staged, raw)

        if not pending and not updates:
            return keys

        # Large selections keep one eager working array until every scan
        # succeeds. A lazy filter only needs its task graph.
        spill = stage is not None and len(pending) > 1
        with (
            tempfile.TemporaryDirectory(prefix="erlab-filter-")
            if spill
            else nullcontext()
        ) as directory:
            batch = {}
            try:
                for index, (uid, (filtered, raw)) in enumerate(pending.items()):
                    if directory is None:
                        updates[uid] = (
                            raw,
                            self._calculate_filter(entries[uid], filtered, raw),
                        )
                    else:
                        batch[uid] = _BatchFilterResult(
                            self._calculate_filter(entries[uid], filtered, raw),
                            pathlib.Path(directory) / f"{index}.npy",
                        )
                for uid, item in batch.items():
                    updates[uid] = (pending[uid][1], item.load())
            except Exception as exc:
                if len(entries) > 1:
                    raise BatchCalculationError(uid, exc) from exc
                raise

        def check_current() -> None:
            if self._generation != generation and (
                any(
                    self._entries.get(uid) is not entry
                    for uid, entry in entries.items()
                )
                or not revisions.keys().isdisjoint(self._revisions)
            ):
                raise _SupersededEvaluation(
                    "The filter source changed during evaluation"
                )

        check_current()
        update = _Publication(self, revisions)
        for uid, (raw, displayed) in updates.items():
            update.bind(replace(entries[uid], revision_id=keys[uid]), raw, displayed)
        # A selected child still uses the old display of its selected parent.
        update.display_changes.update(updates)
        if stage is not None:
            update.prepare()
            for uid, (_, displayed) in updates.items():
                try:
                    stage(
                        uid,
                        keys[uid],
                        copy.deepcopy(revisions[keys[uid]].display_filter)
                        if uid in pending
                        else None,
                        protected_data(displayed) if uid in pending else None,
                    )
                except Exception as exc:
                    if len(entries) > 1:
                        raise BatchCalculationError(uid, exc) from exc
                    raise
                check_current()
        update.commit()
        return keys

    def clear_entries(self) -> None:
        """Release a document without updating followers that are also closing."""
        self._write_generation()
        self._generation += 1
        self._auto_pending.clear()
        for uid in tuple(self._running):
            self._drop_job(uid)
        self.link_id = uuid.uuid4().hex
        self._auto_errors.clear()
        self._stale.clear()
        self._followers.clear()
        self._watches.clear()
        self._declared.clear()
        self._pending_refreshes.clear()
        self._entries.clear()
        self._closed.clear()
        self._unfiltered_views.clear()
        self._entry_roots.clear()

    def release_unused_array(self, entry_id: str) -> bool:
        """Stop observing a plain array when it loses its last reader."""
        entry = self._entries.get(entry_id)
        if (
            entry is None
            or self.has_followers(entry_id)
            or entry.recipe is not None
            or entry_id in self._declared
        ):
            return False
        displayed = self._revisions[entry.revision_id]
        # An open calculation still owns its result, even when its program
        # has no named inputs or has no native operation.
        if displayed.record.producer is not None or displayed.links is not None:
            return False
        self._drop_entry(entry_id, closing=True)
        return True

    def remove_entry(self, entry_id: str) -> None:
        """Close a window and keep its last revisions for live input bindings."""
        self._write_generation()
        self.revoke_watch(entry_id)
        if self._pending_refreshes:
            self.pop_source_refreshes(entry_id)
            self._forget_refreshes({entry_id})
        if entry_id not in self._entries:
            self._auto_pending.pop(entry_id, None)
            self._auto_errors.pop(entry_id, None)
            update = _Publication(self)
            update.declare(entry_id, None)
            self._stale.pop(entry_id, None)
            update.recheck.update(self.followers(entry_id))
            update.commit()
            return
        self._drop_entry(entry_id, closing=True)

    def prepare_observation_rollback(self, entry_id: str) -> Callable[[], bool]:
        """Restore the pending reader unless another calculation now uses it."""
        reader = self._declared.get(entry_id)

        def rollback() -> bool:
            self._write_generation()
            if entry_id in self._entries:
                if any(self.has_calculation(uid) for uid in self.followers(entry_id)):
                    return False
                self._drop_entry(entry_id, closing=False, restore=reader)
            return True

        return rollback

    def _drop_entry(
        self,
        entry_id: str,
        *,
        closing: bool,
        restore: _PendingReader | None = None,
    ) -> None:
        entry = self._entries[entry_id]
        update = _Publication(self)
        update.declare(entry_id, restore)
        update.prepare()
        followers = self._followers.get(entry_id, {})
        if closing or entry_id in self._stale:
            update.recheck.update(self.followers(entry_id))
        if followers and closing:
            self._closed[entry_id] = {
                "source": self._revisions[entry.source_revision_id],
                "displayed": self._revisions[entry.revision_id],
                **{name: self._revisions[key] for name, key in entry.outputs},
            }
            if entry.outputs:
                self._trim_closed_outputs(entry_id)
        if closing and not followers:
            self._unfiltered_views.pop(entry_id, None)
        self._drop_job(entry_id)
        for key, run in tuple(self._running.items()):
            if entry_id in run.pending.plan.observed:
                self._drop_job(key)
            else:
                run.pending.waiting.pop(entry_id, None)
        del self._entries[entry_id], self._entry_roots[entry_id]
        if closing:
            self._stale.pop(entry_id, None)
        self._auto_pending.pop(entry_id, None)
        self._auto_errors.pop(entry_id, None)
        update.commit()

    def checkpoint_file(self, spec: ToolProvenanceSpec | None) -> FileLoad | None:
        if spec is None or spec.kind != "file" or spec.steps:
            return None
        return self.legacy_file_origin(spec)

    def legacy_file_origin(self, spec: ToolProvenanceSpec) -> FileLoad | None:
        """Recover a structured load from a released file record."""
        source = spec.file_load_source
        if source is None or not source.path or source.replay_call is None:
            return None
        return self.file_origin(source.path, source.replay_call)

    def file_origin(self, path: str, call: FileReplayCall) -> FileLoad | None:
        from erlab._provenance._files import native_file_call

        native = native_file_call(call)
        return None if native is None else FileLoad(self.file_source(path), native)

    def file_source(self, path: str) -> FileSource:
        self._write_generation()
        if not path:
            raise ValueError("A file source needs a path")
        # Use the same path as FileVersion before a relative loader is retained.
        path = os.path.abspath(path)
        source = self._files.get(path)
        if source is None:
            source = FileSource(uuid.uuid4().hex, path)
            self._files[path] = source
        return source

    def derive(
        self,
        entry_id: str,
        recipe: Recipe | FileLoad,
        *,
        auto: bool = False,
        is_cancelled: Callable[[], bool] | None = None,
    ) -> str:
        self.submit(
            {entry_id: recipe},
            auto={entry_id: auto},
            is_cancelled=is_cancelled,
        )
        return self.current_revision(entry_id)

    def replace(
        self,
        entry_id: str,
        recipe: Recipe | FileLoad,
        *,
        is_cancelled: Callable[[], bool] | None = None,
    ) -> str:
        self.submit(
            {entry_id: recipe}, replace_existing=True, is_cancelled=is_cancelled
        )
        return self.current_revision(entry_id)

    def _replacement_recipe(
        self, entry_id: str, recipe: Recipe | FileLoad, held: list[_VisibleRevision]
    ) -> Recipe | FileLoad:
        current = self._entries[entry_id]
        if not isinstance(recipe, Recipe):
            return recipe
        # Capture each use of the target before replacing it. Other windows
        # stay live even when they are also targets of this command.
        previous: dict[Binding, Binding] = {
            binding: (
                Pin(self._bound_revision(binding))
                if binding.output_id is not None
                else self._previous_input(current, binding.role, held)
            )
            for binding in dict.fromkeys(b for _, b in recipe._captured.inputs)
            if isinstance(binding, Follow) and binding.entry_id == entry_id
        }
        return recipe._with_inputs(
            tuple(
                (slot, previous.get(binding, binding))
                for slot, binding in recipe._captured.inputs
            )
        )

    def _replacement_bindings(
        self, entry_id: str, sources: Iterable[Follow], held: list[_VisibleRevision]
    ) -> dict[Binding, Binding]:
        """Own just the paths from a captured descendant back to the target.

        For example, if B follows A, assigning B to A must replay B on the
        previous A. Other operands of both steps can still follow live windows.
        """
        descendants = self._descendants([entry_id])
        order: TopologicalSorter[Binding] = TopologicalSorter()
        pending: list[Binding] = list(sources)
        seen: set[Binding] = set()
        owned: dict[Binding, Binding] = {}
        while pending:
            binding = pending.pop()
            if binding in seen:
                continue
            seen.add(binding)
            if isinstance(binding, Follow):
                if binding.entry_id != entry_id and binding.entry_id not in descendants:
                    continue
                prior = (
                    self._previous_input(
                        self._entries[binding.entry_id], binding.role, held
                    )
                    if binding.output_id is None
                    else Pin(self._bound_revision(binding))
                )
                owned[binding] = prior
                if binding.entry_id != entry_id and not isinstance(prior, Pin):
                    order.add(binding, prior)
                    pending.append(prior)
            elif isinstance(binding, EarlierStep):
                recipe = self._earlier_recipe(binding)
                if isinstance(recipe, Recipe):
                    inputs = [item for _, item in recipe._captured.inputs]
                    order.add(binding, *inputs)
                    pending.extend(inputs)

        for step in order.static_order():
            if isinstance(step, Follow) and step in owned:
                owned[step] = owned.get(owned[step], owned[step])
            elif isinstance(step, EarlierStep):
                recipe = self._earlier_recipe(step)
                if isinstance(recipe, Recipe):
                    rebound = tuple(
                        (slot, owned.get(item, item))
                        for slot, item in recipe._captured.inputs
                    )
                    if rebound != recipe._captured.inputs:
                        owned[step] = self._previous_step(
                            step.revision_id, recipe._with_inputs(rebound)
                        )
        return owned

    def _calculation_inputs(
        self,
        entry_id: str,
        calculation: _ExpressionStep,
        held: list[_VisibleRevision],
        replace_existing: bool,
        undo: ExitStack,
    ) -> tuple[
        tuple[_ExpressionStep, ...],
        dict[CapturedInput | _ExpressionStep, tuple[str, Binding]],
        bool,
    ]:
        """Resolve all reads together so distinct revisions stay distinct on refresh."""
        order: TopologicalSorter[_ExpressionStep] = TopologicalSorter()
        reads: dict[Follow, list[CapturedInput]] = {}
        for item in calculation._walk():
            if isinstance(item, _ExpressionStep):
                order.add(
                    item,
                    *(
                        operand
                        for operand in item.inputs
                        if isinstance(operand, _ExpressionStep)
                    ),
                )
            else:
                if self._revisions.get(item.revision_id) is not item._visible.stored:
                    raise ValueError("The calculation belongs to another graph")
                source = Follow(item.entry_id, item.role)
                reads.setdefault(source, []).append(item)

        # A variable can outlive the last published follower of a window.
        # Restore observation once for the exact reads collected above.
        sources = dict.fromkeys(source.entry_id for source in reads)
        if replace_existing:
            if entry_id in sources:
                sources.update(dict.fromkeys(self._replacement_sources(entry_id)))
            sources[entry_id] = None
        self._observe_inputs(sources, undo)
        if replace_existing:
            if entry_id not in self:
                raise KeyError(entry_id)
            owned = self._replacement_bindings(entry_id, reads, held)
        else:
            self._check_new_entry(entry_id)
            owned = {}
        historical = False
        resolved: dict[CapturedInput | _ExpressionStep, tuple[str, Binding]] = {}
        for source, operands in reads.items():
            current = self._bound_revision(source) if source.entry_id in self else None
            # If the window has moved on, only the last read can keep following
            # it. Otherwise a comparison of two versions would collapse on refresh.
            followed = current
            if not any(item.revision_id == current for item in operands):
                followed = max(operands, key=lambda read: read._generation).revision_id
            for operand in operands:
                key = operand.revision_id
                binding: Binding = Pin(key)
                if source in owned and key == current:
                    binding = owned[source]
                    key = self._bound_revision(binding)
                elif current is not None and source not in owned and key == followed:
                    binding = source
                    historical |= key != current
                resolved[operand] = key, binding
        return tuple(order.static_order()), resolved, historical

    def publish_calculation(
        self,
        entry_id: str,
        calculation: CapturedCalculation,
        *,
        replace_existing: bool = False,
        display: DisplayFilter | None = None,
        is_cancelled: Callable[[], bool] | None = None,
    ) -> str:
        """Publish an evaluated expression without executing any of its steps again."""
        self._write_generation()
        _check_cancelled(is_cancelled)
        if type(calculation) is not CapturedCalculation:
            raise TypeError("Expected an evaluated calculation")
        held: list[_VisibleRevision] = []
        with ExitStack() as undo:
            steps, resolved, historical = self._calculation_inputs(
                entry_id, calculation._step, held, replace_existing, undo
            )
            generation = self._generation
            result = _Evaluation(sources=self._revisions)
            captured = {}
            for step in steps:
                slots = ("data", *step.operation.input_slots())
                operands = tuple(resolved[item] for item in step.inputs)
                used = tuple(
                    (slot, key) for slot, (key, _) in zip(slots, operands, strict=True)
                )
                bindings = tuple(
                    (slot, binding)
                    for slot, (_, binding) in zip(slots, operands, strict=True)
                )
                recipe = Recipe._from_snapshot(
                    step.operation,
                    bindings,
                    origins=tuple(
                        InputOrigin(slot, "source")
                        for slot, item in zip(slots, step.inputs, strict=True)
                        if isinstance(item, CapturedInput) and item.role == "source"
                    ),
                )
                producer = recipe._captured.application(used)
                key = self._stage_revision(result, recipe, producer)
                for slot, item in zip(slots, step.inputs, strict=True):
                    if (
                        isinstance(item, CapturedInput)
                        and item.presentation is not None
                    ):
                        captured[key, slot] = item.presentation
                resolved[step] = key, EarlierStep(key)

            revision_id, _ = resolved[calculation._step]
            root = result.revisions[revision_id].recipe
            self._check_recipe(entry_id, root, staged=result.revisions)
            raw = (
                revision_id,
                result.revisions[revision_id].prepare_image(calculation.data),
            )
            result.entries[entry_id] = _EntryResult(raw, raw, captured)
            self._restore_history_display(result, entry_id, display)

            def check_current() -> None:
                _check_cancelled(is_cancelled)
                if generation != self._generation:
                    raise _SupersededEvaluation("Provenance changed during publication")

            self._publish(
                result,
                targets=(entry_id,),
                historical={entry_id} if historical else set(),
                check_current=check_current,
            )
            undo.pop_all()
        return revision_id

    def _program_root(self, key: str) -> ToolProvenanceSpec:
        """Use an exact revision at the boundary of an external program."""
        from erlab._provenance._model import ScriptInput, script

        name = (
            "data"
            if self.checkpoints is None
            else self.checkpoints.output_name(key, default="data")
        )
        return script(
            start_label="Start from parent data",
            active_name="derived" if name == "data" else name,
            root_input=ScriptInput(
                name=name,
                follow_source=False,
                revision_id=key,
                resolved_revision_id=key,
            ),
        )

    def paste(
        self,
        targets: Sequence[str],
        selection: SelectedSteps,
        *,
        source_graph_id: str | None,
        undo: ExitStack,
        bind_code: Callable[[str, tuple[CodeTrustEntry, ...]], None],
    ) -> dict[str, Exception]:
        """Read one set of operands and publish the successful destinations together."""
        self._write_generation()
        if not targets:
            raise ValueError("Select at least one Paste destination.")
        selection = selection.model_copy(deep=True)
        held: list[_VisibleRevision] = []
        plans = {}
        sources = {}
        approvals = {}
        failures = {}
        checkpoints = undo.enter_context(ExitStack())
        observations = {uid: undo.enter_context(ExitStack()) for uid in targets}
        for uid, rollback in observations.items():
            try:
                plans[uid], sources[uid], approvals[uid] = self._plan_paste(
                    uid,
                    selection,
                    local=source_graph_id == self.link_id,
                    held=held,
                    checkpoints=checkpoints,
                    undo=rollback,
                )
            except (CancelledError, _SupersededEvaluation):
                raise
            except Exception as exc:
                failures[uid] = exc

        def check_current() -> None:
            for plan in plans.values():
                self._check_current(plan)

        # Approval can run the event loop. Capture even the last destination
        # before the first dialog and reject the whole request if an input moves.
        while len(sources) > 1:
            try:
                self._check_cycles(sources)
                break
            except ValueError as exc:
                # Reject every participant together, regardless of row order.
                # Other destinations can still read their original values.
                cyclic = [
                    uid
                    for uid, parents in sources.items()
                    if uid in self.source_chain(parents, replacements=sources)
                ]
                if not cyclic:
                    raise
                for uid in cyclic:
                    failures[uid] = exc
                    del sources[uid], plans[uid], approvals[uid]
        for uid, entries in approvals.items():
            if entries:
                bind_code(uid, entries)
        check_current()
        result = _Evaluation()
        for uid, plan in plans.items():
            try:
                evaluated = self._evaluate(plan)
                if self._resources is not None:
                    self._resources.validate_image(
                        evaluated.entries[uid].value(displayed=True)[1]
                    )
            except (CancelledError, _SupersededEvaluation):
                raise
            except Exception as exc:
                failures[uid] = exc
                continue
            result.files.include(evaluated.files)
            result.include(evaluated)
        check_current()
        if not result.entries:
            raise next(iter(failures.values()))
        # Publication validates the final bindings, including the unchanged
        # inputs of a destination whose calculation failed.
        self._publish(result, targets=result.entries, check_current=check_current)
        checkpoints.pop_all()
        for uid in result.entries:
            observations[uid].pop_all()
        return failures

    def _plan_paste(
        self,
        entry_id: str,
        selection: SelectedSteps,
        *,
        local: bool,
        held: list[_VisibleRevision],
        checkpoints: ExitStack,
        undo: ExitStack,
    ) -> tuple[_Plan, Collection[str], tuple[CodeTrustEntry, ...]]:
        """Replace the selected primary operand and bind all other slots by origin."""
        from erlab._provenance._document import detached_script, script_input_revisions
        from erlab._provenance._model import restamp_operation_groups
        from erlab._provenance._trust import (
            program_location,
            provenance_code_trust_entries,
        )

        self._observe_inputs(self._replacement_sources(entry_id), undo)
        previous: dict[Follow, Binding] = {}

        def bind(origin: InputOrigin, primary: bool) -> Binding | None:
            follow = Follow(entry_id, origin.role) if primary else origin.source
            if not isinstance(follow, Follow) or (not primary and not local):
                return None
            if follow.entry_id == entry_id:
                if follow not in previous:
                    previous[follow] = self._previous_input(
                        self._entries[entry_id], follow.role, held
                    )
                return previous[follow]
            self._observe_inputs((follow.entry_id,), undo)
            return follow if self.has_source(follow.entry_id) else None

        selected, arguments = selection.cut(bind)
        history = selection.history
        steps = {
            row.revision_id: row.producer
            for row in selected
            if isinstance(row.producer, Application)
        }
        operations = dict(
            zip(
                steps,
                restamp_operation_groups(
                    tuple(app.operation for app in steps.values())
                ),
                strict=True,
            )
        )
        code: list[CodeTrustEntry] = []
        # Each branch enters the existing evaluation plan once. Temporary
        # revision IDs are replaced with the actual IDs during evaluation.
        planned: dict[str, EarlierStep | Pin] = {}
        intermediates: dict[EarlierStep | Pin, Recipe | FileLoad | CheckpointStep] = {}
        images: set[Binding] = set()
        files: dict[Binding, FileVersion] = {}
        computed: set[Binding] = set()

        def resolve(origin: InputOrigin | None, key: str) -> Binding:
            if origin is not None and key in arguments:
                value = arguments[key]
                if not isinstance(value, str):
                    return value
                key = value
            if key in planned:
                return planned[key]
            if local and key in self._revisions:
                if origin is None or origin.pinned:
                    return Pin(key)
                return self._revisions[key].recorded_input()
            raise ValueError(
                "The copied input is unavailable. Open the original scan "
                "and copy the steps again."
            )

        # Only missing inputs need their portable ancestry. Releasing the
        # old result must never change a live reference into a file read.
        def read(key: str) -> DataRevision:
            if local:
                if key in self._revisions:
                    return DataRevision(key, None, False)
                # A released program can retain a checkpoint after its
                # original window and the live graph reader have closed.
                if self.checkpoints is not None and self.checkpoints.has_data(key):
                    data = self.checkpoints.graph_checkpoint(key)
                    stored = CapturedCheckpoint(entry_id, key, data).stored_revision()
                    # A successful peer can retain this input even when
                    # the first destination that needed it failed.
                    self._revisions[key] = stored
                    held.append(_VisibleRevision(stored, data))
                    checkpoints.callback(self._revisions.pop, key, None)
                    return stored.record
            return history.revision(key)

        missing = (key for key in arguments.values() if isinstance(key, str))

        def script_parents(key: str) -> Iterator[str]:
            if (local and key in self._revisions) or key not in history.scripts:
                return
            for source in script_input_revisions(history.scripts[key]):
                if source in history.revisions:
                    yield source

        earlier = recorded_ancestry(missing, read, checkpoint_inputs=script_parents)
        for row in itertools.chain(earlier, selected):
            key = row.revision_id
            producer = row.producer
            chosen = key in steps
            if producer is None:
                if (local and key in self._revisions) or key not in history.scripts:
                    continue
                # A portable program owns its input revisions. It must not
                # inherit a live window or code approval from the sender.
                sources_by_id = {source: source for source in script_parents(key)}
                spec = detached_script(history.scripts[key], sources_by_id)
                bindings = tuple(
                    (source, resolve(None, source)) for source in sources_by_id
                )
                new = uuid.uuid4().hex
                pin = planned[key] = Pin(new)
                program = CheckpointProgram(
                    entry_id,
                    new,
                    new,
                    False,
                    tuple((source, Pin(source), ref) for source, ref in bindings),
                )
                intermediates[pin] = CheckpointStep(bindings, program, spec)
                code.extend(
                    provenance_code_trust_entries(
                        spec, location_prefix=program_location(new)
                    )
                )
                continue
            recipe: Recipe | FileLoad
            if isinstance(producer, FileLoad):
                if row.backing is None:
                    raise ValueError("The copied input has no recorded file version.")
                recipe = FileLoad(self.file_source(producer.source.path), producer.call)
            else:
                bindings = tuple(
                    (origin.slot, resolve(origin if chosen else None, source))
                    for origin, source in producer.operands
                )
                recipe = Recipe._from_snapshot(
                    operations.get(key, producer.operation),
                    bindings,
                    origins=_fixed_origins(producer.recipe_origins()),
                )
                code.extend(
                    calculation_code_trust_entries(
                        recipe._captured.operation, recipe._captured.code_owner
                    )
                )
            ref = planned[key] = EarlierStep(uuid.uuid4().hex, PendingRecipe(recipe))
            intermediates[ref] = recipe
            if row.computed:
                computed.add(ref)
            if isinstance(producer, FileLoad) and row.backing is not None:
                files[ref] = row.backing
            elif row.image_cast is not None:
                images.add(ref)
        output = planned[selected[-1].revision_id]
        root = typing.cast("Recipe", intermediates.pop(output))
        dependencies = self._sources(root, intermediates=intermediates)
        self.check_sources(entry_id, dependencies)
        plan = self._plan(Follow(entry_id), recipe=root, intermediates=intermediates)
        plan.recorded_files.update(files)
        images.discard(output)
        plan.images.update(images)
        plan.computed.update(computed)
        return plan, dependencies, tuple(code)

    @staticmethod
    def dialog_inputs(
        operation: ToolProvenanceOperation, **entries: str
    ) -> dict[str, Follow]:
        """Bind selected entries using the operation's input role."""
        return {
            name: Follow(uid, operation.dialog_input_role)
            for name, uid in entries.items()
        }

    def submit_operations(
        self,
        requests: Mapping[
            str, tuple[Sequence[ToolProvenanceOperation], Mapping[str, Follow | Pin]]
        ],
        *,
        undo: ExitStack,
        replace_existing: bool,
        bind_code: Callable[[str, tuple[CodeTrustEntry, ...]], None] | None,
    ) -> Iterable[str]:
        """Admit the batch's sources and return them for release after publication."""
        recipes = {}
        following = {}
        sources: dict[str, None] = {}
        for uid, (operations, inputs) in requests.items():
            first, *steps = operations
            recipes[uid] = Recipe.bind(first, **inputs)
            if steps:
                following[uid] = steps
            if replace_existing:
                sources[uid] = None
            for ref in inputs.values():
                if isinstance(ref, Follow):
                    sources[ref.entry_id] = None
                    if replace_existing and ref.entry_id == uid:
                        sources.update(dict.fromkeys(self._replacement_sources(uid)))
        self._observe_inputs(sources, undo)
        self.submit(
            recipes,
            then=following,
            bind_code=bind_code,
            replace_existing=replace_existing,
        )
        return sources.keys()

    def submit(
        self,
        requests: Mapping[str, Recipe | FileLoad],
        *,
        then: Mapping[str, Sequence[ToolProvenanceOperation]] | None = None,
        bind_code: Callable[[str, tuple[CodeTrustEntry, ...]], None] | None = None,
        replace_existing: bool = False,
        preserve_display: bool = False,
        auto: Mapping[str, bool] | None = None,
        is_cancelled: Callable[[], bool] | None = None,
    ) -> None:
        """Bind all inputs and publish the final result of each sequence together."""
        generation = self._write_generation()
        # The later steps introduce no new inputs. Capture them before the
        # first calculation, even if a callback changes the caller's settings.
        following = {
            uid: tuple(map(recorded_operation, steps))
            for uid, steps in copy.deepcopy(dict(then or {})).items()
        }
        if not following.keys() <= requests.keys():
            raise ValueError("Later steps require a matching result.")
        if any(op.input_slots() for steps in following.values() for op in steps):
            raise ValueError("Only the first step can bind additional inputs.")
        if preserve_display and not replace_existing:
            raise ValueError("Only an existing window has a display to preserve.")
        recipes: dict[str, Recipe | FileLoad | None] = {}
        held: list[_VisibleRevision] = []
        for uid, request in requests.items():
            if not isinstance(request, Recipe | FileLoad):
                raise TypeError("Expected an operation recipe or a file load")
            recipe = copy.deepcopy(request)
            if bind_code is not None and isinstance(recipe, Recipe):
                step = recipe._captured
                bind_code(
                    uid, calculation_code_trust_entries(step.operation, step.code_owner)
                )
            if replace_existing:
                recipe = self._replacement_recipe(uid, recipe, held)
            else:
                self._check_new_entry(uid)
            recipes[uid] = recipe
        self._check_recipes(recipes)
        plans = {
            uid: self._plan(Follow(uid), recipe=recipe)
            for uid, recipe in recipes.items()
        }

        def check_current() -> None:
            _check_cancelled(is_cancelled)
            if self._generation != generation:
                for uid, plan in plans.items():
                    self._check_current(plan)
                    if not replace_existing:
                        self._check_new_entry(uid)
                self._check_recipes(recipes)

        result = _Evaluation()
        for uid, plan in plans.items():
            try:
                if uid in following:
                    plan.images.discard(plan.root)
                evaluated = self._evaluate(
                    plan, is_cancelled=is_cancelled, files=result.files
                )
                if steps := following.get(uid):
                    self._apply_unary_steps(
                        evaluated,
                        uid,
                        steps,
                        is_cancelled=is_cancelled,
                        bind_code=bind_code,
                    )
                if preserve_display:
                    shown = self.current_revision(uid)
                    self._restore_history_display(
                        evaluated, uid, self._revisions[shown].display_filter
                    )
            except (CancelledError, _SupersededEvaluation):
                raise
            except Exception as exc:
                check_current()
                if len(plans) > 1:
                    raise BatchCalculationError(uid, exc) from exc
                raise
            result.include(evaluated)
            check_current()
        self._publish(
            result,
            targets=plans.keys(),
            check_current=check_current,
            auto=auto,
        )

    def checkpoint_steps(self, uid: str) -> tuple[ToolProvenanceOperation, ...]:
        """Return the operations that follow a selection or saved tool result."""
        if uid not in self._declared or uid not in self._entries:
            return ()
        return tuple(
            typing.cast("Application", self.revision(key).producer).operation
            for key in self.reorderable_steps(uid)
        )

    def _rename_base(
        self, entry: ImageToolEntry
    ) -> tuple[_StoredRevision, Recipe | FileLoad | None]:
        """Unwrap matching renames on the accepted and next calculations."""
        stored = self._revisions[entry.source_revision_id]
        recipe = entry.recipe
        while (
            isinstance(applied := stored.record.producer, Application)
            and applied.operation.frame_action() == "layout"
            and applied.origin("data").entry_id is None
        ):
            parent = applied.operands[0][1]
            if entry.entry_id not in self._declared:
                # A manual frame and the calculation it temporarily replaces
                # can have the same name on different input arrays.
                if (
                    not isinstance(recipe, Recipe)
                    or recipe._captured.operation != applied.operation
                ):
                    break
                binding = recipe._captured.inputs[0][1]
                if isinstance(binding, EarlierStep):
                    recipe = self._earlier_recipe(binding)
                    if recipe is None and binding.revision_id != parent:
                        recipe = self._program_view(binding)
                elif isinstance(binding, Pin) and binding.revision_id == parent:
                    recipe = None
                else:
                    break
            stored = self._revisions[parent]
        return stored, recipe

    def rename(
        self,
        uid: str,
        operation: RenameOperation,
        *,
        read_layout: Callable[[str], tuple[Hashable | None, tuple[Hashable, ...]]]
        | None = None,
        install_snapshot: AbstractContextManager[Installation] | None = None,
    ) -> None:
        """Rename the accepted arrays without completing a pending calculation."""
        from erlab._provenance._operations import RenameOperation

        generation = self._write_generation()
        result = _Evaluation()

        def check_current() -> None:
            if self._generation != generation:
                raise _SupersededEvaluation("An input changed during the rename")

        if install_snapshot is not None:
            self._publish(
                result,
                check_current=check_current,
                install_peers=install_snapshot,
                snapshots=(uid,),
            )
            return

        entry = self._entries[uid]
        previous = entry.source_revision_id
        source = self._displayed[previous]
        stored, recipe = self._rename_base(entry)
        renamed = stored.record.revision_id != previous
        # A later input edit invalidates an Undo identity. Its pending
        # calculation can still have the same name.
        unchanged = entry.recipe is source.stored.recipe or uid in self._declared
        base = source.stored.layout_input if unchanged and renamed else None
        if read_layout is not None and (saved := source.saved_view) is not None:
            changed: _Payload = _RenamedCheckpoint(saved, operation.name)
            reader = typing.cast("CheckpointReader", saved.payload)
            old_name = base.name if base is not None else read_layout(reader.key)[0]
        else:
            data = source.data
            old_name = data.name
            changed = protected_data(operation.apply(data))
        if base is None:
            base = SourceLayout(
                old_name,
                displayed=entry.revision_id if entry.revision_id != previous else None,
                source=previous if renamed else None,
            )
        # The input before a replayed rename can be unavailable. In that
        # case retain the explicit name without reading the original array.
        undo = operation.name == base.name
        if undo and base.source is not None:
            original = self._revisions.get(base.source)
            if unchanged and original is not None:
                stored, recipe = original, original.recipe
            else:
                undo = False
        key = stored.record.revision_id
        binding = self._previous_step(key, recipe)
        if not undo:
            key = uuid.uuid4().hex
            step = RenameOperation(name=operation.name, as_layout=True)
            stored = self._record_unary(stored, key, step, binding, data_role="source")
            recipe = stored.recipe
            if not isinstance(recipe, Recipe) or recipe._captured.inputs != (
                ("data", binding),
            ):
                raise ValueError("A rename cannot select another input.")
            if base.source is None or unchanged:
                stored.layout_input = base
            binding = EarlierStep(key)
        result.revisions[key] = stored
        raw = shown = key, changed
        if view := self.display_filter(uid):
            # Keep the accepted pixels. A changed filter has its own identity.
            display = self._displayed[entry.revision_id]
            filtered: _Payload = (
                _RenamedCheckpoint(saved, operation.name)
                if (saved := display.saved_view) is not None
                else protected_data(operation.apply(display.data))
            )
            if (
                undo
                and base.displayed is not None
                and (original := self._revisions.get(base.displayed)) is not None
                and original.display_filter == view
                and isinstance(original.record.producer, Application)
                and original.record.producer.operands[0][1] == key
            ):
                result.revisions[base.displayed] = original
                shown = base.displayed, filtered
            else:
                target = uuid.uuid4().hex
                stage = self._record_unary(stored, target, view, binding)
                stage.reuse_image(display.stored)
                result.revisions[target] = stage
                shown = target, filtered
        result.entries[uid] = _EntryResult(raw, shown, rename=operation)
        result.retained_recipes[uid] = None if uid in self._declared else recipe
        self._publish(result, check_current=check_current)

    def _apply_unary_steps(
        self,
        result: _Evaluation,
        entry_id: str,
        steps: Sequence[ToolProvenanceOperation],
        *,
        accepted: tuple[str, xr.DataArray] | None = None,
        is_cancelled: Callable[[], bool] | None = None,
        bind_code: Callable[[str, tuple[CodeTrustEntry, ...]], None] | None = None,
    ) -> None:
        """Record each step. Only a retained selection already has a final value."""
        previous, data = (
            result.entries[entry_id].value() if accepted is None else accepted
        )
        binding = (
            self._previous_step(previous, result.retained_recipes.pop(entry_id))
            if entry_id in result.retained_recipes
            else result.revisions[previous].recorded_input()
        )
        for operation in steps:
            _check_cancelled(is_cancelled)
            key = uuid.uuid4().hex
            stored = self._record_unary(
                result.revisions[previous],
                key,
                operation,
                binding,
            )
            application = typing.cast("Application", stored.record.producer)
            if bind_code is not None:
                bind_code(
                    entry_id,
                    calculation_code_trust_entries(
                        application.operation, application.code_owner
                    ),
                )
            if accepted is None:
                data = self._apply(result, application, {previous: data})
            result.revisions[key] = stored
            previous = key
            binding = EarlierStep(key)
        raw = previous, result.revisions[previous].prepare_image(data)
        result.entries[entry_id] = _EntryResult(raw, raw)

    def display_filter_for_edit(
        self, entry_id: str, revision_id: str
    ) -> DisplayFilter | None:
        """Only the current display uses the live viewer for preview and undo."""
        if revision_id != self.filtered_checkpoint_id(entry_id):
            return None
        return self.display_filter(entry_id)

    def filtered_checkpoint_id(self, entry_id: str) -> str | None:
        """Find the separate checkpoint for the current filtered display."""
        entry = self._entries.get(entry_id)
        if entry is None or entry.revision_id == entry.source_revision_id:
            return None
        return entry.revision_id

    def display_filter(self, entry_id: str) -> DisplayFilter | None:
        if entry_id not in self and self._resources is not None:
            return self._resources.initial_filter(entry_id)
        key = self.filtered_checkpoint_id(entry_id)
        return (
            None if key is None else copy.deepcopy(self._revisions[key].display_filter)
        )

    @staticmethod
    def _pending_group_input(applied: Application, future: Recipe) -> Binding | None:
        """Find the external input when a tool has staged a different group."""
        marker = getattr(applied.operation, "group", None)
        if marker is None or marker.index != marker.size - 1:
            return None
        replacement = future._captured.operation.group
        if (
            replacement is None
            or replacement.kind != marker.kind
            or replacement == marker
        ):
            return None

        def previous(recipe: Recipe) -> Recipe | None:
            source = recipe._captured.inputs[0][1]
            if not isinstance(source, EarlierStep) or source.pending is None:
                return None
            parent = source.pending.recipe
            return parent if isinstance(parent, Recipe) else None

        pending = _group_members(
            future, lambda step: step._captured.operation, previous
        )
        if not pending:
            return None
        source = pending[0]._captured.inputs[0][1]
        return source if isinstance(source, (Follow, Pin)) else None

    def _editable_steps(self, entry_id: str) -> Iterator[_OwnedApplication]:
        """Walk this entry's recorded applications in dependency order."""
        entry = self._entries[entry_id]
        root = EarlierStep(entry.source_revision_id)
        pending = [(root, entry.recipe)]
        steps: dict[EarlierStep, _OwnedApplication] = {}
        order: TopologicalSorter[EarlierStep] = TopologicalSorter()
        snapshots: dict[tuple[str, int], EarlierStep] = {}
        while pending:
            key, future = pending.pop()
            if key in steps or not isinstance(future, Recipe):
                continue
            stored = self._revisions[key.revision_id]
            applied = stored.record.producer
            if not isinstance(applied, Application):
                continue
            # Pending tool steps have no results yet and may differ in number.
            # Walk the recorded group and keep its next input on the final row.
            staged = None
            walk = future
            if isinstance(stored.recipe, Recipe) and future is not stored.recipe:
                staged = self._pending_group_input(applied, future)
                if staged is not None:
                    walk = stored.recipe
            used = applied.revisions_by_slot()
            earlier = {}
            for slot, binding in walk._captured.inputs:
                if slot not in used:
                    continue
                if isinstance(binding, Follow):
                    # An edit belongs to this window and starts with the exact
                    # operands accepted by the editor, even if it has moved on.
                    preview = self.source_view_input(key.revision_id)
                    if preview is not None:
                        source = self._revisions[preview]
                        producer = source.record.producer
                        if (
                            not source.record.checkpointed
                            or source.recipe is not None
                            or not isinstance(producer, Application)
                        ):
                            continue
                        child = EarlierStep(preview)
                        earlier[slot] = child
                        pending.append((child, producer.pinned_recipe()))
                    continue
                if not isinstance(binding, EarlierStep):
                    continue
                parent = self._earlier_recipe(binding)
                if parent is None:
                    # A stored program is one indivisible input to a native edit.
                    continue
                revision = used[slot]
                child = EarlierStep(revision)
                if parent is not self._revisions[revision].recipe:
                    # The same recorded operand can have two pending sets of
                    # inputs. Only share this edit when the snapshots agree.
                    child = snapshots.setdefault(
                        (revision, id(parent._captured)),
                        EarlierStep(revision, PendingRecipe(parent)),
                    )
                earlier[slot] = child
                pending.append((child, parent))
            steps[key] = _OwnedApplication(key, applied, future, earlier, staged)
            order.add(key, *earlier.values())
        for key in order.static_order():
            if key in steps:
                yield steps[key]

    def primary_history_input(self, entry_id: str) -> _RetainedCalculation | None:
        """Find the recorded program or file that starts this entry's own steps."""
        entry = self._entries.get(entry_id)
        if entry is None:
            return None
        revision_id = entry.source_revision_id
        recipe = entry.recipe
        while isinstance(recipe, Recipe):
            primary = recipe._captured.inputs[0][1]
            applied = self._revisions[revision_id].record.producer
            if not isinstance(primary, EarlierStep) or not isinstance(
                applied, Application
            ):
                return None
            revision_id = applied.operands[0][1]
            recipe = self._earlier_recipe(primary)
        stored = self._revisions[revision_id]
        if stored.links is not None or (
            isinstance(recipe, FileLoad)
            and isinstance(stored.record.producer, FileLoad)
        ):
            return _RetainedCalculation(revision_id, recipe)
        return None

    def _owned_file_load_ids(
        self, entry_id: str, steps: Iterable[_OwnedApplication]
    ) -> tuple[str, ...]:
        ids = dict.fromkeys([self.source_revision(entry_id)])
        for step in steps:
            ids.update(dict.fromkeys(key.revision_id for key in step.earlier.values()))
        return tuple(
            key
            for key in ids
            if isinstance(self._revisions[key].record.producer, FileLoad)
        )

    def owned_file_loads(self, entry_id: str) -> tuple[DataRevision, ...]:
        """Return the recorded file loads owned by an entry across all its inputs."""
        if entry_id not in self._entries:
            return ()
        return tuple(
            self.revision(key)
            for key in self._owned_file_load_ids(
                entry_id, self._editable_steps(entry_id)
            )
        )

    def recorded_file_owners(self, entry_id: str) -> Iterator[tuple[str, DataRevision]]:
        """Find the owners of the files in the accepted result before any rebind."""
        pending = [(entry_id, self.source_revision(entry_id))]
        seen = set()
        files: dict[str, set[str]] = {}
        while pending:
            owner, key = pending.pop()
            if (owner, key) in seen:
                continue
            seen.add((owner, key))
            for _, source, used, _ in self._recorded_step_inputs(key):
                if isinstance(source, Follow) and used is not None:
                    pending.append((source.entry_id, used))
                elif isinstance(source, FileSource) and used is not None:
                    files.setdefault(owner, set()).add(used)

        # A closed or replaced owner can no longer edit the recorded load.
        for owner, keys in files.items():
            for revision in self.owned_file_loads(owner):
                if revision.revision_id in keys:
                    yield owner, revision

    def editable_history(self, entry_id: str) -> dict[str, HistoryStep]:
        """Locate the recorded calculations behind this entry's history rows."""
        steps = tuple(self._editable_steps(entry_id))
        history: dict[str, HistoryStep] = {
            step.key.revision_id: "operation" for step in steps
        }
        for key in self._owned_file_load_ids(entry_id, steps):
            history[key] = "file"
        if (key := self.filtered_checkpoint_id(entry_id)) is not None:
            history[key] = "operation"
        return history

    def _operation_groups(
        self, revision_id: str, steps: Iterable[_OwnedApplication]
    ) -> Iterator[tuple[_OwnedApplication, ...]]:
        stored = self._revisions.get(revision_id)
        if stored is None or not isinstance(stored.record.producer, Application):
            return
        marker = getattr(stored.record.producer.operation, "group", None)
        if marker is None:
            return
        owned: dict[EarlierStep, _OwnedApplication] = {}

        def previous(item: _OwnedApplication) -> _OwnedApplication | None:
            parent = item.earlier.get("data")
            return owned.get(parent) if parent is not None else None

        for step in steps:
            owned[step.key] = step
            end = getattr(step.applied.operation, "group", None)
            if end is None or end.id != marker.id or end.size != marker.size:
                continue
            chain = _group_members(step, lambda item: item.applied.operation, previous)
            if chain and chain[marker.index].key.revision_id == revision_id:
                yield chain

    def operation_group(self, entry_id: str, revision_id: str) -> tuple[str, ...]:
        """Find all recorded revision IDs of a complete edit group, in order."""
        groups = self._operation_groups(revision_id, self._editable_steps(entry_id))
        return tuple(step.key.revision_id for step in next(groups, ()))

    def editable_applications(
        self, entry_id: str, revision_id: str
    ) -> tuple[Application, ...]:
        """Read the whole calculation selected by any of its editable members."""
        producer = self._revisions[revision_id].record.producer
        if not isinstance(producer, Application):
            raise TypeError("Expected a recorded application.")
        if producer.operation.group is None:
            return (copy.deepcopy(producer),)
        groups = self._operation_groups(revision_id, self._editable_steps(entry_id))
        group = next(groups, ())
        if not group:
            raise ValueError("The operation group changed. Reopen the editor.")
        return copy.deepcopy(tuple(step.applied for step in group))

    def editor_input(
        self,
        uid: str,
        spec: ToolProvenanceSpec,
        start: int,
        stop: int,
        *,
        application_id: str | None,
        nested: bool,
    ) -> tuple[tuple[ToolProvenanceOperation, ...], xr.DataArray | ToolProvenanceSpec]:
        """Return the original operand or the exact prefix that must be replayed."""
        from erlab._provenance._model import _ProvenanceStepRef

        if application_id is not None:
            applications = self.editable_applications(uid, application_id)
            return (
                tuple(step.operation for step in applications),
                self.data(applications[0].operands[0][1]),
            )
        operations = spec.operations[start:stop]
        if not operations:
            raise ValueError("No provenance operations were provided for editing")
        if not nested and stop == len(spec.operations):
            from erlab._provenance._metadata import editor_coordinates

            data = editor_coordinates(
                operations, lambda: self.accepted_data(Follow(uid, "source"))
            )
            if data is not None:
                return operations, data
        return operations, spec._prefix_before_ref(
            _ProvenanceStepRef("operation", operation_index=start)
        )

    def operation_change(
        self,
        entry_id: str,
        revision_id: str,
        replacements: Sequence[ToolProvenanceOperation],
    ) -> HistoryChange:
        """Keep the recorded and live bindings when an edit changes the step count."""
        # A refresh can replace the selected revision while the dialog is open.
        # Keep its original edit type. change_history checks current ownership.
        stored = self._revisions.get(revision_id)
        if stored is None or not isinstance(stored.record.producer, Application):
            raise ValueError("The displayed revision changed. Reopen the editor.")
        if stored.record.producer.operation.group is None and len(replacements) == 1:
            return HistoryChange(entry_id, revision_id, "edit", replacements[0])
        return HistoryChange(
            entry_id, revision_id, "edit", operation_block=tuple(replacements)
        )

    @staticmethod
    def _block_edits(
        group: tuple[_OwnedApplication, ...],
        replacements: tuple[ToolProvenanceOperation, ...],
        future: Binding,
    ) -> dict[EarlierStep, _EditedCalculation]:
        first, last = group[0], group[-1]
        marker = first.applied.operation.group
        if marker is None:
            # A single selection can expand to isel, sel and qsel. These remain
            # independent steps, each taking only the preceding array as input.
            if len(first.applied.operands) != 1 or any(
                op.group is not None or op.input_slots() or not op.live_applicable
                for op in replacements
            ):
                raise ValueError("Only a unary step can expand into a sequence.")
        elif not is_unary_group(replacements, kind=marker.kind):
            raise ValueError(
                "Replace the complete operation group with one of the same kind."
            )
        # The edited setup can have a different length. Give each intermediate
        # a distinct planning key until evaluation supplies its new revision ID.
        edits = {}
        used: Binding = Pin(first.applied.operands[0][1])
        for index, replacement in enumerate(replacements):
            operation = copy.deepcopy(replacement)
            recorded = Recipe._from_snapshot(
                operation,
                (("data", used),),
                origins=first.applied.recipe_origins() if index == 0 else (),
            )
            pending = Recipe._from_snapshot(
                operation,
                (("data", future),),
                origins=first.future._captured.origins if index == 0 else (),
                code_owner=recorded._captured.code_owner,
            )
            key = (
                last.key
                if index == len(replacements) - 1
                else EarlierStep(last.key.revision_id, PendingRecipe(pending))
            )
            edits[key] = _EditedCalculation(recorded, pending)
            used = future = key
        return edits

    def saved_operand(self, uid: str, item: ScriptInput) -> xr.DataArray:
        """Read the value bound to a named input without following its live window."""
        from erlab._provenance._model import script

        return self.replay_program(
            script(
                start_label="Use saved input", active_name=item.name, root_input=item
            ),
            target_node_uid=uid,
            prefer_recorded_revisions=True,
        ).data

    def operation_input(self, revision: str, slot: str) -> xr.DataArray:
        """Read the exact operand used by a recorded application."""
        step = self.revision(revision).producer
        if not isinstance(step, Application):
            raise TypeError("The recorded step is not available")
        return self.data(step.revisions_by_slot()[slot])

    def _named_program(
        self,
        uid: str,
        scope: typing.Literal["display", "source"],
        spec: ToolProvenanceSpec,
        undo: ExitStack,
    ) -> ToolProvenanceSpec:
        """Give a released calculation a named root when the user adds an input."""
        from erlab._provenance._model import ScriptInput, _ProvenanceStepRef, script
        from erlab._provenance._trust import script_replay_source_input_names

        store = self.checkpoints
        if store is None:
            raise ValueError("No input store for this program")
        replay = spec.to_replay_spec()
        first = _ProvenanceStepRef("operation", operation_index=0)
        seed = spec._prefix_before_ref(first)
        result = self.replay_edit(uid, scope, seed)
        program = seed.to_replay_spec()
        names = script_replay_source_input_names(program)
        if names:
            if result.selection is not None:
                owner = result.selection[0].source
                inputs = tuple(
                    self._dialog_operand(owner, name, undo) for name in names
                )
            else:
                if result.seed is None:
                    raise RuntimeError("The recorded input source is unavailable")
                key = store.add(result.seed)
                undo.callback(store.discard_unpublished, key)
                inputs = tuple(
                    ScriptInput(
                        name=name,
                        revision_id=key,
                        follow_source=False,
                        data_role="source",
                    )
                    for name in names
                )
            program = program.with_replay_inputs((*program.replay_inputs, *inputs))
        key = store.add(result.data, program)
        undo.callback(store.discard_unpublished, key)
        return script(
            start_label=replay.start_label or "Use saved input",
            active_name=replay.active_name or "derived",
            root_input=ScriptInput(
                name=replay.available_input_name(
                    "data", {item.name for item in replay.replay_inputs}
                ),
                revision_id=key,
                provenance_spec=program.model_dump(mode="json"),
            ),
            script_inputs=replay.script_inputs,
            steps=replay.steps,
        )

    def _dialog_operand(
        self, source: Follow, name: str, undo: ExitStack
    ) -> ScriptInput:
        host = self._resources
        if host is None:
            raise RuntimeError("No active workspace")
        if source.entry_id not in self:
            host.observe_input(source.entry_id, undo)
        return self.named_input(
            source.entry_id, name=name, role=source.role, label=host.input_label(source)
        )

    def change_operands(
        self,
        uid: str,
        revision: str | None,
        scope: typing.Literal["display", "source"],
        spec: ToolProvenanceSpec,
        ref: _ProvenanceStepRef,
        operation: ToolProvenanceOperation,
        selected: Mapping[str, str],
        undo: ExitStack,
    ) -> HistoryChange | ToolProvenanceSpec:
        """Change selected operands only. Preserve all other uses of a shared input."""
        changes = self.dialog_inputs(operation, **selected)
        for source in changes.values():
            if source.entry_id == uid or self.depends_on(source.entry_id, uid):
                raise ValueError("The selected input would create a dependency cycle")
        if revision is not None:
            self._observe_inputs((source.entry_id for source in changes.values()), undo)
            return HistoryChange(
                uid, revision, "edit", operation, changed_inputs=changes
            )
        if changes and spec.replay_primary_input is None:
            spec = self._named_program(uid, scope, spec, undo)
        return spec.replace_operands(
            ref,
            operation,
            {
                slot: self._dialog_operand(source, slot, undo)
                for slot, source in changes.items()
            },
        )

    def edit_application(
        self,
        entry_id: str,
        revision_id: str,
        operation: ToolProvenanceOperation,
        *,
        changed_inputs: dict[str, Follow] | None = None,
    ) -> str:
        """Edit a recorded application in this entry and replay its later steps."""
        self.change_history(
            (
                HistoryChange(
                    entry_id, revision_id, "edit", operation, changed_inputs or {}
                ),
            )
        )
        return self.current_revision(entry_id)

    def file_load_change(
        self, entry_id: str, revision_id: str, path: str, call: FileReplayCall
    ) -> HistoryChange | None:
        """Prepare an edit to the file load owned by this result."""
        from erlab._provenance._files import native_file_call

        if (native := native_file_call(call)) is None:
            raise ValueError("The selected loader cannot replay this file selection.")
        call = native
        if revision_id not in self._owned_file_load_ids(
            entry_id, self._editable_steps(entry_id)
        ):
            raise ValueError("The recorded file load changed. Reopen the editor.")
        recorded = self._revisions[revision_id].record.producer
        if not isinstance(recorded, FileLoad):
            raise TypeError("The recorded step is not a file load.")
        if not path:
            raise ValueError("A file source needs a path")
        same_path = os.path.abspath(path) == recorded.source.path
        if same_path and _setting_key(call.loader_call()) == _setting_key(
            recorded._captured.loader_call()
        ):
            return None
        source = recorded.source if same_path else self.file_source(path)
        return HistoryChange(
            entry_id, revision_id, "edit", file_load=FileLoad(source, call)
        )

    def reorderable_steps(self, entry_id: str) -> tuple[str, ...]:
        """Return the window's unary steps, stopping at a separate input or edit."""
        entry = self._entries[entry_id]
        key = entry.source_revision_id
        if entry_id in self._declared:
            return checkpoint_history(key, self._revisions)[1:]
        steps = []
        recipe = entry.recipe
        while isinstance(recipe, Recipe):
            stored = self._revisions[key]
            applied = stored.record.producer
            if (
                recipe is not stored.recipe
                or not isinstance(applied, Application)
                or len(applied.operands) != 1
                or applied.is_source_view
            ):
                break
            steps.append(key)
            source = recipe._captured.inputs[0][1]
            if not isinstance(source, EarlierStep) or source.pending is not None:
                break
            key = source.revision_id
            recipe = self._revisions[key].recipe
        return tuple(reversed(steps))

    def _step_operations(
        self, steps: Sequence[str]
    ) -> tuple[ToolProvenanceOperation, ...]:
        return tuple(
            typing.cast("Application", self._revisions[key].record.producer).operation
            for key in steps
        )

    def reorder_sections(
        self, uid: str, program: ToolProvenanceSpec | None = None
    ) -> tuple[_ProvenanceReorderSection, ...]:
        """Show only moves that the current graph or program can accept."""
        from erlab._provenance._model import reorder_sections

        if program is not None:
            return reorder_sections(
                program.operations, fixed_ref=self.active_filter_ref(uid, program)
            )
        return reorder_sections(self._step_operations(self.reorderable_steps(uid)))

    def _unary_edits(
        self, change: HistoryChange
    ) -> dict[EarlierStep, _EditedCalculation] | _RetainedCalculation:
        """Rebuild from the first edit and retain the original input bindings."""
        entry = self._entries[change.entry_id]
        if change.revision_id != entry.source_revision_id:
            raise ValueError("The calculation changed. Reopen the editor.")
        if change.action == "amend" and not change.replacements:
            return _RetainedCalculation(entry.source_revision_id, entry.recipe)
        steps = self.reorderable_steps(change.entry_id)
        if change.action == "reorder":
            from erlab._provenance._model import reorder_indices

            indices = reorder_indices(self._step_operations(steps), change.order)
            order = tuple(steps[index] for index in indices)
            positions = steps
        else:
            if not change.replacements.keys() <= set(steps):
                raise ValueError("The calculation changed. Reopen the editor.")
            start = next(i for i, key in enumerate(steps) if key in change.replacements)
            steps = steps[start:]
            order = tuple(
                key
                for key in steps
                if key not in change.replacements
                or change.replacements[key] is not None
            )
            # The graph binds the last surviving operation to the window.
            positions = (*order[:-1], change.revision_id)

        # The first position keeps both the recorded input and the live
        # binding.
        first = self._revisions[steps[0]]
        original = typing.cast("Application", first.record.producer)
        following = typing.cast("Recipe", first.recipe)._captured
        used: Binding = Pin(original.operands[0][1])
        future = following.inputs[0][1]
        if not order:
            return _RetainedCalculation(
                original.operands[0][1],
                self._earlier_recipe(future)
                if isinstance(future, EarlierStep)
                else None,
            )
        if order[0] != steps[0] and isinstance(future, Follow):
            # A different first step must not inherit the editor's settings.
            future = replace(future, view_id=None)
        edits: dict[EarlierStep, _EditedCalculation] = {}
        for position, key in zip(positions, order, strict=True):
            applied = typing.cast("Application", self._revisions[key].record.producer)
            operation = applied.operation
            if key in change.replacements:
                replacement = change.replacements[key]
                if (
                    replacement is None
                    or replacement.input_slots()
                    or not replacement.live_applicable
                ):
                    raise ValueError(
                        "An amended calculation requires a unary operation."
                    )
                operation = replacement.model_copy(deep=True)
            target = EarlierStep(position)
            recorded = Recipe._from_snapshot(
                operation,
                (("data", used),),
                origins=original.recipe_origins() if not edits else (),
                code_owner=applied.code_owner,
            )
            edits[target] = _EditedCalculation(
                recorded,
                Recipe._from_snapshot(
                    operation,
                    (("data", future),),
                    origins=following.origins if not edits else (),
                    code_owner=recorded._captured.code_owner,
                ),
                original_id=key,
            )
            used = future = target
        return edits

    def _history_edits(
        self, change: HistoryChange
    ) -> dict[EarlierStep, _EditedCalculation] | _RetainedCalculation:
        """Map each affected application to its recorded and future inputs."""
        if change.action in {"reorder", "amend"}:
            return self._unary_edits(change)
        if change.action == "revert":
            start = self.primary_history_input(change.entry_id)
            if start is not None and start.revision_id == change.revision_id:
                return start
        edits: dict[EarlierStep, _EditedCalculation] = {}
        removed: dict[EarlierStep, tuple[_OwnedApplication, Binding]] = {}
        source = EarlierStep(self.source_revision(change.entry_id))
        edited_file = None
        if change.file_load is not None:
            record = self._revisions.get(change.revision_id)
            if (
                change.action != "edit"
                or record is None
                or not isinstance(record.record.producer, FileLoad)
            ):
                raise ValueError("The recorded file load changed. Reopen the editor.")
            edited_file = _EditedCalculation(change.file_load, change.file_load)
            if source.revision_id == change.revision_id:
                return {source: edited_file}
        steps = tuple(self._editable_steps(change.entry_id))
        groups = {
            group[-1].key: group
            for group in self._operation_groups(change.revision_id, steps)
        }
        if change.operation_block and change.action != "edit":
            raise ValueError("The operation group changed. Reopen the editor.")
        if change.action == "revert" and any(
            key.revision_id != change.revision_id for key in groups
        ):
            raise ValueError("Revert is available only on the final row of the group.")
        for step in steps:
            if edited_file is not None:
                for key in step.earlier.values():
                    if key.revision_id == change.revision_id:
                        edits.setdefault(key, edited_file)
            future, applied = step.future, step.applied
            used = applied.revisions_by_slot()
            previous = dict(future._captured.inputs)
            if groups and change.action != "revert":
                if group := groups.get(step.key):
                    next_input = (
                        step.pending_group_input
                        or group[0].future._captured.inputs[0][1]
                    )
                    if change.action == "delete":
                        removed[step.key] = group[0], next_input
                    else:
                        edits.update(
                            self._block_edits(group, change.operation_block, next_input)
                        )
                    continue
            elif step.key.revision_id == change.revision_id:
                if not groups and getattr(applied.operation, "group", None) is not None:
                    raise ValueError("The operation group changed. Reopen the editor.")
                if change.action == "delete":
                    removed[step.key] = step, previous["data"]
                    continue
                if change.action == "revert":
                    # Keep the selected operation and discard its successors.
                    return _RetainedCalculation(step.key.revision_id, future)
                if change.operation_block:
                    edits.update(
                        self._block_edits(
                            (step,), change.operation_block, previous["data"]
                        )
                    )
                    continue
                operation = change.operation
                if operation is None:
                    raise ValueError("Editing a history step requires an operation")
                if isinstance(applied.operation, DisplayFilter):
                    operation = applied.operation.with_operation(operation)
                changed = change.changed_inputs
                slots = ("data", *operation.input_slots())
                recorded = Recipe._from_snapshot(
                    copy.deepcopy(operation),
                    tuple(
                        (slot, changed[slot] if slot in changed else Pin(used[slot]))
                        for slot in slots
                    ),
                    origins=applied.recipe_origins(),
                    code_owner=change.code_owner
                    or (
                        applied.code_owner
                        if type(operation) is type(applied.operation)
                        else None
                    ),
                )
                pending = Recipe._from_snapshot(
                    recorded._captured.operation,
                    tuple(
                        (slot, changed[slot] if slot in changed else previous[slot])
                        for slot in slots
                    ),
                    origins=future._captured.origins,
                    code_owner=recorded._captured.code_owner,
                )
                edits[step.key] = _EditedCalculation(recorded, pending)
                continue

            # Recalculate every slot that consumed the selected earlier step.
            # Other slots retain the exact operands used by this application.
            affected = {
                slot: key
                for slot, key in step.earlier.items()
                if key in edits or key in removed
            }
            if affected:
                if (
                    applied.is_source_view
                    and isinstance(previous["data"], Follow)
                    and affected["data"] in edits
                ):
                    # The edited calculation replaces the live view. Keep
                    # other outputs attached to the accepted preview.
                    edits[step.key] = edits.pop(affected["data"])
                    continue
                recorded_inputs: dict[str, Binding] = {
                    origin.slot: Pin(key) for origin, key in applied.operands
                }
                origins = {item.slot: item for item in applied.recipe_origins()}
                next_inputs = dict(future._captured.inputs)
                next_origins = {item.slot: item for item in future._captured.origins}
                for slot, key in affected.items():
                    if key in removed:
                        # Bypass the removed step. Its primary input can now
                        # supply a named argument, with a different view on Refresh.
                        skipped, binding = removed[key]
                        # The data edge survives deletion. The setting belonged
                        # to the removed operation, not its successor.
                        next_inputs[slot] = (
                            replace(binding, view_id=None)
                            if isinstance(binding, Follow)
                            else binding
                        )
                        recorded_inputs[slot] = Pin(skipped.applied.operands[0][1])
                        origins[slot] = replace(
                            skipped.applied.origin("data"), slot=slot
                        )
                        next_origins[slot] = InputOrigin(slot, skipped.future.data_role)
                    else:
                        recorded_inputs[slot] = key
                        next_inputs[slot] = EarlierStep(
                            key.revision_id, PendingRecipe(edits[key].next)
                        )
                recorded = Recipe._from_snapshot(
                    applied.operation,
                    tuple(recorded_inputs.items()),
                    origins=tuple(origins.values()),
                    code_owner=applied.code_owner,
                )
                pending = Recipe._from_snapshot(
                    future._captured.operation,
                    tuple(next_inputs.items()),
                    origins=tuple(next_origins.values()),
                    code_owner=future._captured.code_owner,
                )
                edits[step.key] = _EditedCalculation(recorded, pending)
        if source in removed:
            # Deleting the last step restores the preceding calculation.
            skipped, binding = removed[source]
            return _RetainedCalculation(
                skipped.applied.operands[0][1],
                self._earlier_recipe(binding)
                if isinstance(binding, EarlierStep)
                else None,
            )
        if source not in edits:
            if source.revision_id == change.revision_id:
                raise TypeError("The entry has no editable operation.")
            raise ValueError("The displayed revision changed. Reopen the editor.")
        return edits

    def _pending_application_changed(
        self, recipe: Recipe, applied: Application
    ) -> bool:
        future = recipe._captured
        if _setting_key(future.operation) != _setting_key(
            applied.operation
        ) or _fixed_origins(future.origins) != _fixed_origins(applied.recipe_origins()):
            return True
        return len(applied.operands) != len(future.inputs) or any(
            origin.slot != slot
            or (
                binding.revision_id != used
                if isinstance(binding, EarlierStep)
                else not self._uses_version(binding, used)
            )
            for (origin, used), (slot, binding) in zip(
                applied.operands, future.inputs, strict=True
            )
        )

    def _copy_recipe(self, key: str) -> Recipe | FileLoad | None:
        """Keep available sources live and recover lost links from accepted inputs."""
        stored = self._revisions[key]
        if stored.recipe is None and isinstance(stored.record.producer, Application):
            return stored.record.producer.pinned_recipe()
        if not any(
            isinstance(binding, Follow) and not self.has_source(binding.entry_id)
            for _, binding, _, _ in self._bindings(stored)
        ):
            return stored.recipe

        # Closing the last reader can release an entire chain of windows.
        # Only the new entry owns these bindings. Other readers keep theirs.
        copies: dict[str, Pin | EarlierStep] = {}
        for record in recorded_ancestry((key,), lambda k: self._revisions[k].record):
            uid = record.revision_id
            recipe = self._revisions[uid].recipe
            if isinstance(recipe, Recipe) and isinstance(record.producer, Application):
                inputs = tuple(
                    (
                        slot,
                        copies[used]
                        if isinstance(binding, EarlierStep)
                        or (
                            isinstance(binding, Follow)
                            and not self.has_source(binding.entry_id)
                        )
                        else binding,
                    )
                    for (slot, binding), (_, used) in zip(
                        recipe._captured.inputs, record.producer.operands, strict=True
                    )
                )
                if inputs != recipe._captured.inputs:
                    recipe = recipe._with_inputs(inputs)
            if uid == key:
                return recipe
            copies[uid] = self._previous_step(uid, recipe)
        raise KeyError(key)

    def open_recorded(self, entry_id: str, source: str | ScriptInput) -> bool:
        """Open a native result with its selection. Return False for external data."""
        selection = None
        if isinstance(source, str):
            revision_id = source
        elif (key := source.resolved_revision_id) is not None and self.has_producer(
            key
        ):
            revision_id = key
        elif (key := source.producer_revision_id) is not None and self.has_producer(
            key
        ):
            revision_id = key
            selection = source
        else:
            return False
        self._write_generation()
        self._check_new_entry(entry_id)
        host = self._resources
        with host.prepare_inputs() if host is not None else ExitStack() as undo:
            refs = self.resolve_inputs((EarlierStep(revision_id),))
            self._observe_inputs((ref.source.entry_id for ref in refs), undo)
            recipe = self._copy_recipe(revision_id)
            plan, result, stale = self._retain_history(
                entry_id, _RetainedCalculation(revision_id, recipe), selection=selection
            )

            def check_current() -> None:
                self._check_current(plan)
                self._check_new_entry(entry_id)
                if recipe is not None:
                    self._check_recipe(entry_id, recipe)

            self._publish(
                result,
                targets=(entry_id,),
                historical={entry_id} if stale else set(),
                check_current=check_current,
            )
            undo.pop_all()
        return True

    def _retain_history(
        self,
        uid: str,
        target: _RetainedCalculation,
        *,
        selection: ScriptInput | None = None,
    ) -> tuple[_Plan, _Evaluation, bool]:
        """Restore the exact selected revision and its pending input bindings."""
        stored = self._revisions[target.revision_id]
        plan = self._plan(Pin(target.revision_id))
        plan.observed[uid] = self._entries.get(uid), self._stale.get(uid)
        spec = selection.parsed_source_spec() if selection is not None else None
        selected = None if selection is None else selection.resolved_revision_id
        if (
            spec is not None
            and spec.operations
            and selected is not None
            and self.checkpoints is not None
            and self.checkpoints.has_data(selected)
        ):
            # The program already captured the selected value. Preserve the
            # native history without reading or evaluating its parent again.
            result = _Evaluation(sources=plan.sources)
            accepted = (target.revision_id, self.checkpoints._captured_data(selected))
        else:
            result = self._evaluate(plan)
            raw = result.values[plan.root]
            result.entries[uid] = _EntryResult(raw, raw)
            accepted = None
        result.revisions[target.revision_id] = stored
        result.retained_recipes[uid] = target.recipe
        if spec is not None and spec.operations:
            self._apply_unary_steps(result, uid, spec.operations, accepted=accepted)
        elif isinstance(stored.record.producer, Application) and needs_image_cast(
            result.entries[uid].value()[1].dtype
        ):
            # The same intermediate may still supply a Boolean or integer
            # operand elsewhere. Only this new view is an image.
            from erlab._provenance._model import _SourceViewOperation

            self._apply_unary_steps(
                result, uid, (_SourceViewOperation(source_kind="public_data"),)
            )
        producer = stored.record.producer
        if isinstance(target.recipe, Recipe) and isinstance(producer, Application):
            stale = self._pending_application_changed(target.recipe, producer)
        else:
            stale = self._retained_inputs_changed(stored)
        return plan, result, stale

    def _restore_history_display(
        self,
        result: _Evaluation,
        uid: str,
        view: ToolProvenanceOperation | None,
    ) -> None:
        """Apply the accepted filter in the dimension order it originally used."""
        if view is None:
            return
        raw = result.entries[uid].value()
        stored = result.revisions[raw[0]]
        binding = (
            self._previous_step(raw[0], result.retained_recipes[uid])
            if uid in result.retained_recipes
            else stored.recorded_input()
        )
        key = uuid.uuid4().hex
        filtered = result.revisions[key] = self._record_display(
            stored, binding, key, view, raw[1].dims
        )
        shown = key, self._apply_display(filtered, raw[1])
        result.entries[uid] = replace(result.entries[uid], source=raw, displayed=shown)

    def _check_recipes(self, recipes: Mapping[str, Recipe | FileLoad | None]) -> None:
        """Validate dependencies after the whole selection changes."""
        if len(recipes) == 1:
            uid, recipe = next(iter(recipes.items()))
            if recipe is not None:
                self._check_recipe(uid, recipe)
            return
        self._check_cycles(
            {uid: self._sources(recipe) for uid, recipe in recipes.items()}
        )

    def _check_cycles(self, sources: Mapping[str, Collection[str]]) -> None:
        order: TopologicalSorter[str] = TopologicalSorter(sources)
        pending = [parent for parents in sources.values() for parent in parents]
        visited = set(sources)
        while pending:
            uid = pending.pop()
            if uid not in visited:
                visited.add(uid)
                parents = self._live_sources(uid)
                order.add(uid, *parents)
                pending.extend(parents)
        try:
            order.prepare()
        except CycleError as exc:
            raise ValueError("Updating these inputs would create a cycle") from exc

    def prepare_restore(
        self, uid: str, record: _BoundProvenanceRevision
    ) -> PreparedEdit:
        """Restore a saved result without executing its program."""
        from erlab._provenance._execution import ReplayResult

        store = self.checkpoints
        if store is None:
            raise ValueError("No input store for this program")
        target = self.selection_input(Follow(uid))
        bound = store.bind(record.revision_id, record.provenance_spec)
        if record.pinned_input is not None:
            bound = replace(bound, pinned_input=record.pinned_input)
        data = store._captured_data(bound.revision_id)
        if self._resources is not None:
            self._resources.validate_image(data)
        replay = ReplayResult(data, bound.restore_program)
        return PreparedEdit(target, store, replay, FileReads(), _record=bound)

    def prepare_acquisition(
        self,
        data: xr.DataArray,
        fields: Sequence[AcquisitionContextField],
    ) -> ContextResolution:
        """Apply acquisition fields in order before the first display."""
        from erlab._provenance._metadata import prepare_acquisition

        return prepare_acquisition(
            data,
            fields,
            None if self._resources is None else self._resources.validate_image,
        )

    def prepare_metadata(
        self, uid: str, edits: Sequence[MetadataCellEdit], undo: ExitStack
    ) -> HistoryChange | PreparedEdit | None:
        """Use the accepted values for both assignment lookup and publication."""
        from erlab._provenance._execution import ReplayResult
        from erlab._provenance._metadata import plan_assignments
        from erlab._provenance._revisions import requires_legacy_replay_source

        if uid not in self and self._resources is not None:
            self._resources.observe_input(uid, undo)
        current = self.checkpoint_snapshot(self.current_revision(uid))
        plan = plan_assignments(self, uid, current, edits)
        if plan is None or isinstance(plan, HistoryChange):
            return plan
        scope, candidate, patch = plan
        view = self.display_filter(uid)
        if patch and view is None and not requires_legacy_replay_source(candidate):
            if self.checkpoints is None:
                raise ValueError("No input store for this program")
            return PreparedEdit(
                self.selection_input(Follow(uid)),
                self.checkpoints,
                ReplayResult(current, candidate),
                FileReads(),
                _metadata=patch,
            )
        return self.prepare_edit(
            uid, scope, candidate, display=None if view is None else view.operation
        )

    def selection_history(self, uid: str) -> ToolProvenanceSpec | None:
        """Expose exactly the accepted steps after the source selection."""
        selected = self.declared_selection(uid)
        spec = None if selected is None else selected.selection_spec()
        if spec is not None:
            if steps := self.checkpoint_steps(uid):
                spec = spec.append_operations(*steps)
            if view := self.display_filter(uid):
                spec = spec.append_display_operation(view)
        return spec

    def active_filter_ref(
        self,
        uid: str,
        spec: ToolProvenanceSpec,
    ) -> _ProvenanceStepRef | None:
        """Locate the accepted display filter within a proposed history."""
        from erlab._provenance._model import _ProvenanceStepRef

        view = self.display_filter(uid)
        if view is not None:
            for index, operation in reversed(list(enumerate(spec.operations))):
                if operation == view:
                    return _ProvenanceStepRef("operation", operation_index=index)
        return None

    def _split_active_filter(
        self,
        uid: str,
        spec: ToolProvenanceSpec,
        *,
        active_filter_ref: _ProvenanceStepRef | None = None,
    ) -> tuple[
        ToolProvenanceSpec,
        ToolProvenanceOperation | None,
    ]:
        active_ref = active_filter_ref or self.active_filter_ref(uid, spec)
        if active_ref is None:
            return spec, None
        active_operation = spec._operation_for_ref(active_ref)
        if active_operation is None:
            return spec, None
        index = typing.cast("int", active_ref.operation_index)
        base_spec = spec._replace_operation_range_ref(active_ref, index, index + 1, ())
        return base_spec, active_operation

    def prepare_edit(
        self,
        uid: str,
        scope: typing.Literal["source", "display"],
        spec: ToolProvenanceSpec,
        *,
        authorization: object | None = None,
        display: ToolProvenanceOperation | None = None,
        retain_filter: bool = False,
        active_filter_ref: _ProvenanceStepRef | None = None,
    ) -> PreparedEdit:
        """Read one proposal. Keep the target version from before the first read."""
        store = self.checkpoints
        if store is None:
            raise ValueError("No input store for this program")
        target = self.selection_input(Follow(uid))
        if retain_filter and display is None:
            spec, display = self._split_active_filter(
                uid, spec, active_filter_ref=active_filter_ref
            )
        files = FileReads()
        if (
            display is not None
            and self._resources is not None
            and not self._resources.open_window(uid)
        ):
            raise RuntimeError("Could not read this ImageTool from the workspace.")
        replay = self.replay_edit(
            uid, scope, spec, authorization=authorization, files=files
        )
        if self._resources is not None:
            with operation_context("validating the replayed ImageTool data"):
                self._resources.validate_image(replay.data)
        return PreparedEdit(target, store, replay, files, display)

    def _stage_edit(self, edit: PreparedEdit, undo: ExitStack) -> CapturedCheckpoint:
        """Bind a validated program and its operands before installing any windows."""
        from erlab._provenance._model import (
            compose_display_provenance,
            full_data,
            mark_promoted_1d_source,
        )
        from erlab._provenance._operations import ChunkOperation
        from erlab._provenance._revisions import _same_bound_provenance

        store = self.checkpoints
        host = self._resources
        uid = edit.entry_id
        if (
            store is None
            or store is not edit._store
            or self._history_target_changed(edit._target)
        ):
            raise _SupersededEvaluation("The history target changed during the edit")
        if host is not None and not host.open_window(uid):
            raise RuntimeError("Could not read this ImageTool from the workspace.")
        record = edit._record
        result = edit._result
        spec: ToolProvenanceSpec | None = result.provenance_spec
        image_cast = None
        selected = None
        if record is not None and _same_bound_provenance(
            spec, record.provenance_spec or full_data()
        ):
            key = record.revision_id
            if (stored := self._history_record(key)) is not None:
                image_cast = stored.image_cast
            spec = record.provenance_spec
            if spec is not None and spec != record.revision.provenance_spec:
                key = store.checkpoint_for_owner(key, owner=uid, provenance_spec=spec)
                undo.callback(store.discard_unpublished, key)
        else:
            if result.revisions is not None:
                result.commit_revisions(store)
                for key in result.revisions.revision_ids:
                    undo.callback(store.discard_unpublished, key)
            previous = self.source_revision(uid) if uid in self else None
            if previous is None and host is not None:
                previous = host.capture_source(uid, undo)
            seed = None
            if result.selection is not None:
                selected, parent = result.selection
                if any(self._input_version_changes(selected)):
                    raise _SupersededEvaluation("The selection's input changed")
                source = selected.source
                root = self._reader_key(source.entry_id, source.role)
                spec = compose_display_provenance(
                    self._program_root(root), spec, parent_data=parent
                )
            elif result.seed is not None:
                seed = store.add(result.seed)
                undo.callback(store.discard_unpublished, seed)
            spec = store.normalize_provenance(spec, replay_source_revision_id=seed)
            if edit._metadata and previous is not None:
                key = store.add_metadata_edit(
                    previous, result.data, edit._metadata, spec, source_owner_uid=uid
                )
            else:
                data = image_data(result.data, capture=True)
                image_cast = data is not result.data
                if host is not None and host.input_ndim(uid) == 1:
                    data = mark_promoted_1d_source(data)
                if data.chunks is not None and not ChunkOperation.is_final_step(spec):
                    data = data.compute()
                key = store.add(
                    data,
                    spec,
                    primary_revision_id=previous if uid not in self else None,
                    primary_checkpoint_required=selected is None,
                    source_owner_uid=uid,
                )
            undo.callback(store.discard_unpublished, key)

        data = store._captured_data(key)
        inputs = ()
        load = None
        if selected is None and spec is not None:
            load = self.checkpoint_file(spec)
            inputs = self._program_inputs(spec.replay_inputs)
            self._observe_inputs((ref.source.entry_id for ref in inputs), undo)
        view = None
        if edit._filter is not None:
            current = self.display_filter(uid)
            view = DisplayFilter.bind(
                edit._filter, current.input_dims if current is not None else data.dims
            )
        return CapturedCheckpoint(
            uid,
            key,
            data,
            file_load=load,
            image_cast=image_cast,
            display=view,
            selection=selected,
            auto=selected is not None and self.auto_enabled(uid),
            inputs=inputs,
        )

    def change_history(
        self,
        changes: Sequence[HistoryChange],
        *,
        files: FileReads | None = None,
        programs: Sequence[PreparedEdit] = (),
        install_peers: AbstractContextManager[Installation] | None = None,
    ) -> None:
        """Evaluate the whole selection, then install all of its results together."""
        generation = self._write_generation()
        previous = {
            item.entry_id: self._entries.get(item.entry_id) for item in programs
        }
        result = _Evaluation(files=files if files is not None else FileReads())
        for program in programs:
            result.files.include(program._files)
        plans = []
        targets: set[str] = set()
        historical = set()
        for change in changes:
            uid = change.entry_id
            if uid in targets:
                raise ValueError("Select one history step per ImageTool.")
            entry = self._entries[uid]
            view = self.display_filter(uid)
            if change.revision_id == self.filtered_checkpoint_id(uid):
                if change.action == "revert":
                    raise ValueError("Already at this provenance step.")
                edits = _RetainedCalculation(entry.source_revision_id, entry.recipe)
                if change.action == "delete":
                    view = None
                elif view is not None and change.operation is not None:
                    view = view.with_operation(change.operation)
                else:
                    raise ValueError("Editing a display filter requires an operation")
            else:
                edits = self._history_edits(change)
            source = EarlierStep(entry.source_revision_id)
            if isinstance(edits, _RetainedCalculation):
                plan, evaluated, stale = self._retain_history(uid, edits)
                if edits.revision_id == entry.source_revision_id:
                    stale |= self.is_stale(uid)
            else:
                plan = self._plan(
                    Follow(uid), recipe=edits[source].recorded, edits=edits
                )
                evaluated = self._evaluate(plan, files=result.files)
                stale = self._restore_edit_bindings(uid, evaluated, edits)
            if change.append:
                self._apply_unary_steps(
                    evaluated,
                    uid,
                    change.append,
                )
            if change.action != "revert":
                self._restore_history_display(evaluated, uid, view)
            if uid in self._declared:
                # An amendment edits the saved result without consuming a new input.
                evaluated.retained_recipes[uid] = None
                stale = False
            if stale:
                historical.add(uid)
            result.include(evaluated)
            targets.add(uid)
            plans.append(plan)

        def check_current() -> None:
            if self._generation != generation:
                for plan in plans:
                    self._check_current(plan)
                if any(
                    self._entries.get(uid) is not old for uid, old in previous.items()
                ):
                    raise _SupersededEvaluation(
                        "A history target changed during the edit"
                    )

        with ExitStack() as undo:
            checkpoints = tuple(self._stage_edit(item, undo) for item in programs)
            for item in programs:
                # A live input can capture another target for the first time.
                # Only accept that first read if it kept the original snapshot.
                uid = item.entry_id
                if previous[uid] is None and self.current_input(item._target):
                    previous[uid] = self._entries.get(uid)
            self._publish(
                result,
                targets=targets,
                historical=historical,
                check_current=check_current,
                checkpoints=checkpoints,
                install_peers=install_peers,
            )
            undo.pop_all()

    def source_state(
        self, entry_id: str
    ) -> typing.Literal["fresh", "stale", "unavailable"]:
        """Read the state of a calculation without opening its editor."""
        stale = self._stale.get(entry_id)
        if entry_id in self._auto_errors or (stale is not None and stale.unavailable):
            return "unavailable"
        return "stale" if stale else "fresh"

    def auto_enabled(self, entry_id: str) -> bool:
        if (entry := self._entries.get(entry_id)) is not None:
            return entry.auto
        pending = self._declared.get(entry_id)
        return pending is not None and pending.auto

    def set_checkpoint_stale(
        self, entry_id: str, *, stale: bool, unavailable: bool = False
    ) -> None:
        """Record a host invalidation independently of a change to a live input."""
        self._write_generation()
        request: _RequestState | None = (
            ("unavailable" if unavailable else "stale") if stale else None
        )
        if self._stale.get(entry_id, _CHANGED).request == request:
            return
        update = _Publication(self)
        update.requests[entry_id] = request
        update.commit()

    def recalculate_on_update(self, entry_id: str) -> bool:
        return self._entries[entry_id].recalculate

    def set_recalculate(self, entry_id: str, *, enabled: bool) -> None:
        """Choose whether an input update can supply a new result."""
        self._write_generation()
        entry = self._entries[entry_id]
        if not entry.tracked_inputs:
            raise ValueError("Only a tool can require an explicit run")
        if entry.recalculate != enabled:
            self._entries[entry_id] = replace(entry, recalculate=enabled)
            self._generation += 1

    def set_auto(self, entry_id: str, *, enabled: bool) -> None:
        self._write_generation()
        if (entry := self._entries.get(entry_id)) is not None:
            if entry.auto != enabled:
                self._entries[entry_id] = replace(entry, auto=enabled)
                self._generation += 1
        else:
            pending = self._declared[entry_id]
            if pending.auto != enabled:
                self._declared[entry_id] = replace(pending, auto=enabled)
                self._generation += 1
        self._set_auto_error(entry_id, None)
        if enabled and entry_id in self._stale:
            self._queue_auto([entry_id])
        else:
            self._auto_pending.pop(entry_id, None)

    def image_input(self, entry_id: str) -> Follow | None:
        """Return the live image, selection or tool output used as primary data."""
        if (reader := self._declared.get(entry_id)) is not None:
            selected = reader.selection
            return None if selected is None else selected.source
        entry = self._entries.get(entry_id)
        if entry is not None and entry.tracked_inputs:
            return next(
                (item.dependency for item in entry.tracked_inputs if item.primary), None
            )
        recipe = entry.recipe if entry is not None else None
        while isinstance(recipe, Recipe):
            source = recipe._captured.inputs[0][1]
            if isinstance(source, Follow):
                return source
            if not isinstance(source, EarlierStep):
                break
            recipe = self._earlier_recipe(source)
        return None

    @staticmethod
    def _capture_report(report: xr.Dataset) -> xr.Dataset:
        return xr.Dataset(
            {key: protected_data(value) for key, value in report.data_vars.items()}
        )

    def rebind_tool_report(
        self, uid: str, source: xr.Dataset | Callable[[], xr.Dataset]
    ) -> None:
        """Move a deferred report with its workspace payload or cache its arrays."""
        entry = self._entries.get(uid)
        if entry is None or not entry.report_variables:
            return
        stored = self._revisions[entry.revision_id]
        if callable(stored.report):
            stored.report = (
                source
                if callable(source)
                else self._capture_report(source[list(entry.report_variables)])
            )

    def reencode_tool_report(
        self, uid: str, variable: str, previous: bytes, encoded: xr.DataArray
    ) -> None:
        """Keep an approved change of encoding on the same accepted fit."""
        report = self.tool_report(uid)
        if report is None or variable not in report:
            raise ValueError("No matching report for the restored fit")
        old = report[variable]
        if old.values.tobytes() != previous or old.dims != encoded.dims:
            raise ValueError("The report changed while restoring the fit")
        updated = report.drop_vars(variable)
        updated[variable] = protected_data(encoded)
        self._revisions[self._entries[uid].revision_id].report = updated

    def tool_application(self, uid: str) -> Application | None:
        """Read the accepted operation when opening a deferred editor."""
        entry = self._entries.get(uid)
        if entry is None or not entry.tracked_inputs or entry.preview_unavailable:
            return None
        producer = self.revision(entry.revision_id).producer
        return producer if isinstance(producer, Application) else None

    def tool_steps(self, uid: str) -> tuple[ToolProvenanceOperation, ...]:
        """Read the accepted steps after the editor's input selection."""
        application = self.tool_application(uid)
        if application is None:
            return ()
        _, steps = self._tool_setup(application, self._entries[uid].tracked_inputs)
        return copy.deepcopy((*steps, application.operation))

    def tool_report(self, uid: str) -> xr.Dataset | None:
        """Read the accepted report without consulting the editor or executing code."""
        entry = self._entries.get(uid)
        if entry is None or not entry.report_variables:
            return None
        stored = self._revisions[entry.revision_id]
        report = stored.report
        if callable(report):
            report = self._capture_report(report())
            stored.report = report
        if report is None or set(report.data_vars) != set(entry.report_variables):
            raise ValueError("The accepted calculation is missing its fit report")
        return self._capture_report(report)

    def tool_result_revisions(self, editor_id: str) -> dict[str | None, str]:
        """Return accepted arrays by output ID. None denotes the primary result."""
        entry = self._entries.get(editor_id)
        if entry is None or entry.preview_unavailable:
            return {}
        return {None: entry.revision_id, **dict(entry.outputs)}

    def tool_output(self, editor_id: str, output_id: str) -> Follow:
        """Bind a view of the primary result or a separately retained array."""
        if output_id in dict(self._entries[editor_id].outputs):
            return Follow(editor_id, output_id=output_id)
        return Follow(editor_id, view_id=output_id)

    def tool_inputs(self, entry_id: str) -> tuple[Follow, ...]:
        """Find the tool results used by this recipe, including earlier steps."""
        return tuple(
            dict.fromkeys(
                binding
                for _, binding, _, _ in self._bindings(self._entries[entry_id].recipe)
                if isinstance(binding, Follow) and binding.tool_output_id is not None
            )
        )

    def _recipe_followers(self, entry_id: str) -> Iterator[str]:
        # Callback outputs follow their editor but have no operations to edit.
        return (uid for uid in self.followers(entry_id) if self.has_recipe(uid))

    def tool_views(self, editor_id: str) -> tuple[str, ...]:
        """Return each requested view once, even for copied windows."""
        return tuple(
            dict.fromkeys(
                binding.view_id
                for uid in self._recipe_followers(editor_id)
                for binding in self.tool_inputs(uid)
                if binding.entry_id == editor_id and binding.view_id is not None
            )
        )

    def _tool_steps(self, recipe: Recipe) -> tuple[Recipe, ...]:
        """Resolve the edited operation or group, without consuming later steps."""
        if getattr(recipe._captured.operation, "group", None) is None:
            return (recipe,)

        def previous(step: Recipe) -> Recipe | None:
            source = step._captured.inputs[0][1]
            if not isinstance(source, EarlierStep):
                return None
            parent = self._earlier_recipe(source)
            return parent if isinstance(parent, Recipe) else None

        return _group_members(recipe, lambda step: step._captured.operation, previous)

    def _tool_recipe(
        self,
        binding: Follow,
        operations: tuple[ToolProvenanceOperation, ...],
        operands: tuple[ToolInput, ...],
        producer: Application | FileLoad | None,
        staged: dict[str, _StoredRevision],
    ) -> Recipe:
        """Bind additional view slots only from the calculation's declaration."""
        targets = {}
        for item in operands:
            for view, slot in item.views:
                if view != binding.view_id:
                    continue
                if item.primary and isinstance(producer, Application):
                    # Share the exact selection already used for the reference.
                    key = producer.operands[0][1]
                    targets[slot] = ToolInput(
                        item.name, Pin(key), key, fixed_role=producer.data_role
                    )
                elif item.target:
                    targets[slot] = self._resolved_target(item)
                else:
                    targets[slot] = item
        operation = _tool_operations(operations)[0]
        slots = operation.input_slots()
        values, origins = self._stage_tool_inputs(slots, targets, staged)
        inputs: list[tuple[str, Binding]] = [("data", binding)]
        for slot, operand in zip(slots, values, strict=True):
            target = targets[slot]
            key = operand.record.revision_id
            if not target.target or not isinstance(target.source, Follow):
                inputs.append((slot, Pin(key)))
            elif target.selection:
                inputs.append((slot, EarlierStep(key)))
            else:
                inputs.append((slot, target.source))
        return Recipe(operation, tuple(inputs), origins=origins)

    def plan_tool_output(
        self,
        uid: str,
        binding: Follow,
        operations: tuple[ToolProvenanceOperation, ...],
        resources: ExitStack,
    ) -> Recipe:
        """Plan a released output's first calculation without changing its history."""
        staged: dict[str, _StoredRevision] = {}
        editor = self._entries[binding.entry_id]
        recipe = self._tool_recipe(
            binding,
            operations,
            editor.tracked_inputs,
            self._revisions[editor.revision_id].record.producer,
            staged,
        )
        if staged:
            self._revisions.update(staged)
            resources.callback(staged.clear)
        for step in (*operations[1:], *self.checkpoint_steps(uid)):
            recipe = Recipe.bind(
                step, data=EarlierStep(self.source_revision(uid), PendingRecipe(recipe))
            )
        self._check_recipe(uid, recipe)
        return recipe

    def request_tool_output(
        self, uid: str, parent: str, output: str, *, existing: bool
    ) -> None:
        """Reopen an accepted calculation or declare the requested result once."""
        host = self._resources
        editor = self._entries.get(parent)
        if host is None or editor is None or editor.preview_unavailable:
            raise ValueError(
                "Run the calculation in the tool before opening its result."
            )
        binding = self.tool_output(parent, output)
        if existing and self.has_recipe(uid) and self.image_input(uid) == binding:
            self.reapply(uid)
            return
        with host.prepare_inputs() as undo:
            if existing:
                # A released output can still have its original callback binding.
                self._callback_input(uid, parent, output)
                host.observe_input(uid, undo)
            steps = host.output_operations(parent, output)
            if not steps:
                raise ValueError("The tool has no calculation for this output.")
            if self._entries.get(parent) is not editor:
                raise _SupersededEvaluation(
                    "The tool changed while opening its output."
                )
            self.submit_tool_output(
                uid,
                binding,
                steps,
                replace_existing=existing,
                auto=self.auto_enabled(uid),
            )
            undo.pop_all()

    def submit_tool_output(
        self,
        entry_id: str,
        binding: Follow,
        operations: tuple[ToolProvenanceOperation, ...],
        *,
        replace_existing: bool = False,
        auto: bool = False,
    ) -> None:
        """Bind the accepted result and any fixed operands in one publication."""
        self._write_generation()
        if self.has_calculation(entry_id):
            raise ValueError("A tool cannot replace an existing calculation")
        if replace_existing:
            if binding.tool_output_id is None:
                raise ValueError("Supply the tool output to replace")
            self._callback_input(entry_id, binding.entry_id, binding.tool_output_id)
        key = self.current_revision(binding.entry_id)
        staged: dict[str, _StoredRevision] = {}
        recipe = self._tool_recipe(
            binding,
            operations,
            self._entries[binding.entry_id].tracked_inputs,
            self._revisions[key].record.producer,
            staged,
        )
        # Keep new pins alive until the publication takes ownership.
        self._revisions.update(staged)
        self.submit(
            {entry_id: recipe},
            then={entry_id: (*operations[1:], *self.checkpoint_steps(entry_id))},
            replace_existing=replace_existing,
            preserve_display=replace_existing,
            auto={entry_id: auto},
        )

    def update_tool_output(
        self,
        binding: Follow | str,
        edit: ToolOutputEdit,
        *,
        remember: Callable[[tuple[ToolOutputChange, ...]], None] | None = None,
    ) -> tuple[ToolOutputChange, ...]:
        """Apply an explicit edit to each linked view's own pending calculation."""
        if isinstance(binding, Follow) and binding.view_id is None:
            raise ValueError("An editable tool output needs a view binding")

        changes = []

        def apply_edit(
            link: Follow, steps: tuple[Recipe, ...]
        ) -> tuple[tuple[ToolProvenanceOperation, ...], Recipe]:
            # The recorded operation decides which settings a tool can change.
            if type(edit) is not steps[-1]._captured.operation.tool_edit_type():
                raise TypeError("Unsupported edit for the recorded operation")
            before = tuple(item.operation for item in steps)
            after = _tool_operations(edit.apply(before))
            changes.extend(
                ToolOutputChange(uid, link, setting, old, new)
                for setting, old, new in edit.history(before, after)
            )
            return after, steps[0]

        generation = self._write_generation()
        update = _Publication(self)
        owner = binding if isinstance(binding, str) else binding.entry_id
        for uid in self._recipe_followers(owner):
            self._stage_tool_output(
                update,
                uid,
                binding if isinstance(binding, str) else (binding,),
                apply_edit,
            )
        if self._generation != generation:
            raise _SupersededEvaluation("The calculation changed during the edit")
        effective = tuple(
            change for change in changes if change.entry_id in update.entries
        )
        if isinstance(binding, Follow) and binding.tool_output_id is not None:
            for uid in self.followers(owner, selector=binding.tool_output_id):
                if uid in self._declared:
                    update.requests[uid] = "stale"
                    update.auto.add(uid)
        if effective or update.requests:
            callback = (lambda: remember(effective)) if remember and effective else None
            update.commit(callback)
        return effective

    def revert_tool_edits(
        self, changes: Sequence[ToolOutputChange]
    ) -> tuple[ToolOutputChange, ...]:
        """Undo one action and return only the changes that Redo can reverse."""
        from erlab._provenance._model import strip_operation_groups

        generation = self._write_generation()
        applied: list[ToolOutputChange] = []
        pending: dict[str, dict[Follow, list[ToolOutputChange]]] = {}
        for item in reversed(changes):
            if item.entry_id in self._entries:
                pending.setdefault(item.entry_id, {}).setdefault(
                    item.binding, []
                ).append(item)

        def restore(
            link: Follow, steps: tuple[Recipe, ...]
        ) -> tuple[tuple[ToolProvenanceOperation, ...], Recipe]:
            operations = tuple(item.operation for item in steps)
            superseded = set()
            for change in edits[link]:
                if (
                    change.setting in superseded
                    or type(change.after) is not operations[-1].tool_edit_type()
                ):
                    continue
                # A later edit can match an intermediate value of a spin box.
                # Skip the entire earlier sequence for that setting.
                if _setting_key(
                    strip_operation_groups(change.after.apply(operations))
                ) != _setting_key(strip_operation_groups(operations)):
                    superseded.add(change.setting)
                    continue
                operations = _tool_operations(change.before.apply(operations))
                applied.append(
                    replace(change, before=change.after, after=change.before)
                )
            return operations, steps[0]

        update = _Publication(self)
        for uid, edits in pending.items():
            self._stage_tool_output(update, uid, edits, restore)
        if self._generation != generation:
            raise _SupersededEvaluation("The calculation changed during the edit")
        if update.entries:
            update.commit()
        return tuple(item for item in applied if item.entry_id in update.entries)

    def _stage_tool_output(
        self,
        update: _Publication,
        entry_id: str,
        bindings: Collection[Follow] | str,
        change: Callable[
            [Follow, tuple[Recipe, ...]],
            tuple[tuple[ToolProvenanceOperation, ...], Recipe],
        ],
    ) -> None:
        from erlab._provenance._model import strip_operation_groups

        def matches(
            steps: tuple[Recipe, ...], first: Recipe, requested: Hashable
        ) -> bool:
            # New group IDs do not change the calculation.
            return (
                bool(steps)
                and steps[0]._captured.inputs == first._captured.inputs
                and steps[0]._captured.origins == first._captured.origins
                and _setting_key(
                    strip_operation_groups(
                        tuple(step._captured.operation for step in steps)
                    )
                )
                == requested
            )

        changed: dict[EarlierStep, Recipe] = {}
        for step in self._editable_steps(entry_id):
            future = step.future
            steps = self._tool_steps(future)
            binding = steps[0]._captured.inputs[0][1] if steps else None
            if isinstance(binding, Follow) and (
                binding.entry_id == bindings and binding.view_id is not None
                if isinstance(bindings, str)
                else binding in bindings
            ):
                operations, source = change(binding, steps)
                requested = _setting_key(strip_operation_groups(operations))
                if matches(steps, source, requested):
                    continue
                stored = self._revisions[step.key.revision_id].recipe
                if isinstance(stored, Recipe) and matches(
                    self._tool_steps(stored), source, requested
                ):
                    changed[step.key] = stored
                    continue
                first, *rest = operations
                pending = Recipe(
                    first,
                    source._captured.inputs,
                    origins=source._captured.origins,
                )
                for operation in rest:
                    pending = Recipe.bind(
                        operation,
                        data=EarlierStep(step.key.revision_id, PendingRecipe(pending)),
                    )
                changed[step.key] = pending
            elif any(parent in changed for parent in step.earlier.values()):
                updated = dict(future._captured.inputs)
                for slot, parent in step.earlier.items():
                    if parent in changed:
                        updated[slot] = self._previous_step(
                            parent.revision_id, changed[parent]
                        )
                changed[step.key] = future._with_inputs(tuple(updated.items()))

        entry = self._entries[entry_id]
        recipe = changed.get(EarlierStep(entry.source_revision_id))
        if recipe is None:
            return
        self._stage_recipe(update, entry_id, recipe)

    def set_recipe(self, entry_id: str, recipe: Recipe | FileLoad) -> None:
        """Change the next calculation without changing the displayed revision."""
        self._write_generation()
        update = _Publication(self)
        self._stage_recipe(update, entry_id, recipe)
        update.commit()

    def _stage_recipe(
        self,
        update: _Publication,
        entry_id: str,
        recipe: Recipe | FileLoad,
    ) -> None:
        current = self._entries[entry_id]
        if not isinstance(recipe, Recipe | FileLoad):
            raise TypeError("Expected an operation recipe or a file load")
        recipe = copy.deepcopy(recipe)
        update.bind(
            replace(current, recipe=recipe),
            self._displayed[current.source_revision_id].payload,
            self._displayed[current.revision_id].payload,
        )
        update.recheck.add(entry_id)
        if isinstance(recipe, FileLoad):
            # Selecting even the same file is an explicit request to reread it.
            update.requests[entry_id] = "stale"
        update.auto.add(entry_id)

    def _source_dependencies(
        self, targets: Collection[str], *, missing_only: bool = False
    ) -> dict[str, tuple[str, ...]]:
        sources: dict[str, tuple[str, ...]] = {}
        pending = list(targets)
        while pending:
            uid = pending.pop()
            if uid not in sources:
                parents = self.live_sources(uid)
                if missing_only:
                    parents = tuple(key for key in parents if not self.has_source(key))
                sources[uid] = parents
                pending.extend(sources[uid])
        return sources

    def _observe_inputs(self, inputs: Iterable[str], undo: ExitStack) -> None:
        """Admit missing inputs before their first reader, in dependency order."""
        if self._resources is None:
            return
        pending = [uid for uid in inputs if not self.has_source(uid)]
        if pending:
            sources = self._source_dependencies(pending, missing_only=True)
            for uid in TopologicalSorter(sources).static_order():
                if self.open_input(Follow(uid)):
                    self._resources.observe_input(uid, undo)

    def accepted_data(self, source: Follow) -> xr.DataArray:
        """Use the same accepted operand in an editor and a calculation."""
        if source.entry_id in self and source.output_id is None:
            return self.capture(source.entry_id, source.role).data
        if self.has_source(source.entry_id):
            return self.data(self._bound_revision(source))
        if self._resources is None or source.tool_output_id is not None:
            raise ValueError("The requested input is not available")
        return self._resources.initial_data(source.entry_id, source.role)

    def _reader_key(self, uid: str, role: ScriptInputDataRole) -> str:
        if uid in self:
            return self._bound_revision(Follow(uid, role))
        if self._resources is None:
            raise KeyError(uid)
        return self._resources.reader_revision(uid, role)

    def named_input(
        self,
        uid: str,
        *,
        name: str,
        label: str,
        role: ScriptInputDataRole,
        selection: ToolProvenanceSpec | None = None,
        detached: bool = False,
        fallback: dict[str, typing.Any] | None = None,
    ) -> ScriptInput:
        """Describe an accepted input or capture an external value on first use."""
        from erlab._provenance._model import ScriptInput, to_replay_provenance_spec

        key = self._reader_key(uid, role)
        payload = None
        if self.checkpoints is not None and not self.has_producer(key):
            producer = to_replay_provenance_spec(self.checkpoints.copy_provenance(key))
            payload = fallback if producer is None else producer.model_dump(mode="json")
        return ScriptInput(
            name=name,
            label=label,
            node_uid=None if detached else uid,
            node_snapshot_token=None
            if detached or self._snapshot_token is None
            else self._snapshot_token(uid, role),
            follow_source=not detached,
            revision_id=key,
            resolved_revision_id=key if selection is None else None,
            data_role=role,
            source_spec=None
            if selection is None
            else selection.model_dump(mode="json"),
            provenance_spec=payload,
        )

    def open_input(self, source: Follow) -> bool:
        """Check whether the named input is still open, without reading it."""
        uid = source.entry_id
        return uid in self or (
            self._snapshot_token is not None
            and self._snapshot_token(uid, source.role) is not None
        )

    def input_ready(self, uid: str) -> bool:
        return self.source_state(uid) == "fresh" and (
            self.has_recipe(uid)
            or self.dependency_status(uid) not in {"missing", "changed"}
        )

    def editor_inputs(self, uid: str) -> tuple[ScriptInput, ...] | None:
        if self.has_calculation(uid) or self._resources is None:
            return None
        return self._resources.editor_inputs(uid)

    def initial_program(self, uid: str) -> ToolProvenanceSpec | None:
        """Request a program from its window only before the first graph read."""
        if uid in self:
            key = self.source_revision(uid)
            if self.checkpoints is None or self.has_producer(key):
                return None
            return self.checkpoints.copy_provenance(key)
        if self._resources is None:
            return None
        return self._resources.initial_program(uid)

    def program_problem(
        self,
        uid: str,
        spec: ToolProvenanceSpec,
        *,
        scope: typing.Literal["display", "source"] = "display",
    ) -> str | None:
        """Check the same operands as replay_edit without reading array data."""
        from erlab._provenance._execution import script_provenance_replayable
        from erlab._provenance._replay import ResolvedReplayInput
        from erlab._provenance._trust import script_replay_source_input_names

        extensions = _ReloadScope(self._resources)
        for operation in spec.operations:
            extensions.check(operation)
        if extensions.issue is not None:
            return extensions.issue
        if spec.kind == "file" or spec.file_load_source is not None:
            reason = self.file_problem(spec, "this step")
            if reason or spec.kind == "file":
                return reason
        if spec.kind != "script":
            if not spec.is_live_source:
                return (
                    "These steps need a saved input. Open the original data and run "
                    "the steps again."
                )
            if scope == "source":
                if self.image_input(uid) is None:
                    return "The parent ImageTool source is no longer available."
            elif self.replay_seed(uid) is None:
                return "This live provenance no longer has its parent source data."
            return None

        store = self.checkpoints
        external_input_names = set(script_replay_source_input_names(spec))
        if external_input_names and self.replay_seed(uid) is None:
            return "The original replay source is no longer available."

        def resolve_recorded(script_input: ScriptInput) -> ResolvedReplayInput | None:
            if (
                script_input.revision_id is not None
                and store is not None
                and store.can_resolve(script_input.revision_id)
            ):
                return ResolvedReplayInput(
                    typing.cast("xr.DataArray", None), script_input
                )
            return None

        if not script_provenance_replayable(
            spec,
            external_input_names=external_input_names or None,
            allow_code=True,
            live_input_resolver=resolve_recorded,
        ):
            return "This provenance contains recorded code that cannot be replayed."
        return self.plan_inputs(
            spec.replay_inputs,
            target_node_uid=uid,
            mode="recorded",
        ).unavailable_reason

    def program_code(
        self,
        spec: ToolProvenanceSpec | None,
        *,
        location: str,
        target: str | None = None,
    ) -> tuple[CodeTrustEntry, ...]:
        """Locate code in a description or in the steps an edit would run."""
        from erlab._provenance._execution import reader_resolver
        from erlab._provenance._trust import provenance_code_trust_entries

        store = self.checkpoints
        return provenance_code_trust_entries(
            spec,
            location_prefix=location,
            live_input_resolver=None
            if target is None or store is None
            else reader_resolver(
                store,
                target_node_uid=target,
                prefer_recorded_revisions=True,
            ),
        )

    def replay_program(
        self,
        spec: ToolProvenanceSpec,
        *,
        target_node_uid: str | None = None,
        authorization: object | None = None,
        prefer_recorded_revisions: bool = False,
        files: FileReads | None = None,
    ) -> ReplayResult:
        """Stage an authored program with the inputs used for this evaluation."""
        from erlab._provenance._execution import reader_resolver, replay_program

        store = self.checkpoints
        host = self._resources
        if store is None:
            raise ValueError("No input store for this program")
        resolve = reader_resolver(
            store,
            target_node_uid=target_node_uid,
            prefer_recorded_revisions=prefer_recorded_revisions,
        )

        def allow(entries: tuple[CodeTrustEntry, ...]) -> object | None:
            return self._approval(entries) if authorization is None else authorization

        return replay_program(
            spec,
            store,
            resolve,
            uid=target_node_uid,
            routine_source=self._routine_source,
            host=host,
            authorize=allow,
            files=files,
        )

    def resolve_recorded_input(self, item: ScriptInput) -> xr.DataArray | None:
        """Read the value used by a step, including a recorded input selection."""
        from erlab._provenance._execution import recorded_input

        if self.checkpoints is None:
            return None
        resolved = recorded_input(self.checkpoints, item)
        if resolved is None:
            return None
        data = resolved.data
        if (
            resolved.data_role == "raw"
            and (source := item.parsed_source_spec()) is not None
        ):
            return self.apply_selection(source, data)
        return data

    def reference_data(
        self,
        uid: str,
        role: ScriptInputDataRole,
        selection: ToolProvenanceSpec | None = None,
        *,
        authorization: object | None = None,
    ) -> xr.DataArray:
        """Read the same accepted operand in a tool, dialog or workspace reference."""
        data = self.accepted_data(Follow(uid, role))
        return (
            data
            if selection is None
            else self.apply_selection(selection, data, authorization=authorization)
        )

    def apply_selection(
        self,
        spec: ToolProvenanceSpec,
        data: xr.DataArray,
        *,
        authorization: object | None = None,
        location: str = "workspace/provenance",
        approvals: list[CodeTrustEntry] | None = None,
    ) -> xr.DataArray:
        """Apply a declared selection under the same approval as a replay."""
        from erlab._provenance._trust import provenance_code_trust_entries

        if authorization is None:
            authorization = self._approval(
                provenance_code_trust_entries(spec, location_prefix=location), approvals
            )
        return spec.apply(
            data,
            routine_source=self._routine_source,
            authorization=authorization,
        )

    def replay_seed(self, uid: str) -> xr.DataArray | None:
        """Only an explicit saved seed can supply a released program's original data."""
        return None if self._resources is None else self._resources.replay_seed(uid)

    def replay_edit(
        self,
        uid: str,
        scope: typing.Literal["display", "source"],
        spec: ToolProvenanceSpec,
        *,
        authorization: object | None = None,
        files: FileReads | None = None,
    ) -> ReplayResult:
        """Preview an edited external program against its exact recorded operands."""
        from erlab._provenance._execution import (
            ReplayResult,
            replay_file_provenance,
            replay_script_provenance,
        )
        from erlab._provenance._trust import script_replay_source_input_names

        host = self._resources
        loader = None if host is None else host.replay_loader

        def allow(entries: tuple[CodeTrustEntry, ...]) -> object | None:
            return self._approval(entries) if authorization is None else authorization

        if spec.kind == "file":
            data = replay_file_provenance(
                spec,
                files=files,
                routine_source=self._routine_source,
                extension_loader_executor=loader,
                authorize=allow,
            )
            return ReplayResult(data, spec)
        if spec.is_live_source:
            selection = None
            if scope == "source":
                source = self.image_input(uid)
                if source is None:
                    raise ValueError("The selection has no parent input.")
                binding = self.selection_input(source).with_selection(spec)
                parent_data = self.accepted_data(source)
                selection = (binding, parent_data)
            else:
                parent_data = self.replay_seed(uid)
            if parent_data is None:
                raise RuntimeError("Live provenance needs a parent source to replay")
            return ReplayResult(
                self.apply_selection(
                    spec,
                    parent_data,
                    authorization=authorization,
                    location=f"nodes/{uid}/source/provenance",
                ),
                spec,
                selection=selection,
                seed=parent_data if selection is None else None,
            )
        if spec.kind != "script":
            raise RuntimeError("Unsupported provenance kind")
        if names := script_replay_source_input_names(spec):
            seed = self.replay_seed(uid)
            if seed is None:
                raise RuntimeError("Script provenance needs its replay source")
            data = replay_script_provenance(
                spec,
                dict.fromkeys(names, seed),
                files=files,
                routine_source=self._routine_source,
                extension_loader_executor=loader,
                authorize=allow,
            )
            return ReplayResult(data, spec, seed=seed)
        return self.replay_program(
            spec,
            target_node_uid=uid,
            authorization=authorization,
            prefer_recorded_revisions=True,
            files=files,
        )

    def plan_inputs(
        self,
        script_inputs: Sequence[ScriptInput],
        *,
        target_node_uid: str | None = None,
        allow_recorded: bool = True,
        mode: typing.Literal["replay", "recorded", "refresh", "reload"] = "replay",
        program: ToolProvenanceSpec | None = None,
        scope: _ReloadScope | None = None,
    ) -> InputPlan:
        from erlab._provenance._execution import plan_inputs

        if self.checkpoints is None:
            raise ValueError("No input store for this program")
        if mode == "reload" and scope is None:
            scope = _ReloadScope(self._resources)
        return plan_inputs(
            self,
            self.checkpoints,
            script_inputs,
            target_node_uid=target_node_uid,
            allow_recorded=allow_recorded,
            mode=mode,
            program=program,
            scope=scope,
        )

    def file_problem(
        self, spec: ToolProvenanceSpec, label: str, scope: _ReloadScope | None = None
    ) -> str | None:
        source = spec.file_load_source
        if scope is not None and source is not None:
            scope.files[source.path] = None
            if (
                source.replay_call is not None
                and source.replay_call.kind == "extension_loader"
                and pathlib.Path(source.path).is_file()
            ):
                scope.check(source)
                return scope.issue
        if self._resources is not None:
            return self._resources.file_problem(spec, label)
        if source is None or not pathlib.Path(source.path).is_file():
            return f"The source file for {label} is not available."
        return None

    def needs_editor(self, uid: str) -> bool:
        """Only a tool without a graph calculation can own an opaque result."""
        return not self.has_calculation(uid) and (
            uid not in self
            if self._resources is None
            else self._resources.editor_inputs(uid) is not None
        )

    def deferred_editor(self, uid: str) -> str | None:
        """Return the callback that still owes this update a result."""
        host = self._resources
        if host is not None:
            if host.editor_busy(uid):
                return uid
            owner = self.reload_target(uid)
            if owner != uid and host.editor_busy(owner):
                return owner
        return None

    def blocking_editors(self, roots: Iterable[str], *, reload: bool) -> Iterator[str]:
        """Reload follows all inputs. Update only waits for stale sources."""
        if not self._declared:
            # Every reader already has a native calculation.
            return
        pending = list(roots)
        visited = set(pending)
        parents = self._live_sources if reload else self.auto_blockers
        while pending:
            for parent in parents(pending.pop()):
                if parent in visited:
                    continue
                visited.add(parent)
                if self.needs_editor(parent):
                    yield parent
                else:
                    pending.append(parent)

    def request_update(
        self,
        uid: str,
        *,
        reload: bool,
        automatic: bool,
        if_needed: bool,
        continuations: tuple[str, ...],
        reloaded_uids: set[str] | None,
    ) -> bool:
        """Use the accepted calculation or the entry's initial declaration."""
        host = self._resources
        if host is None:
            raise RuntimeError("An interactive update requires an active workspace")
        if reload:
            request = _Request(reloaded_uids) if reloaded_uids is not None else None
            success, _ = self.request_reloads((uid,), request=request)
            return success
        if not self.has_calculation(uid):
            if if_needed and self.source_state(uid) == "fresh":
                return True
            # A selection can read a callback's data or one of its outputs.
            source = self.image_input(uid)
            if source is not None:
                parent = source.entry_id
                if self.needs_editor(parent):
                    if (
                        source.output_id is not None
                        and automatic
                        and not host.window_loaded(uid)
                    ):
                        return False
                    if not host.open_window(parent):
                        self.set_checkpoint_stale(uid, stale=True, unavailable=True)
                        return False
                    if parent in self.auto_blockers(uid) and not host.update(
                        parent, continuations=(uid,)
                    ):
                        return False
                if parent in self and self.entry(parent).preview_unavailable:
                    self.set_checkpoint_stale(uid, stale=True, unavailable=True)
                    return False
            if not host.open_window(uid):
                if not automatic and not self.auto_blockers(uid):
                    self.set_checkpoint_stale(uid, stale=True, unavailable=True)
                return False
            if self.needs_editor(uid):
                if automatic and host.editor_busy(uid):
                    self.queue_source_refresh(uid, uid, automatic=True)
                    return False
                return bool(
                    self._refresh_editor(
                        _Update(
                            uid,
                            "refresh",
                            automatic=automatic,
                            additional=continuations,
                        )
                    )
                )

        with host.prepare_inputs() as observations:
            if uid not in self:
                host.observe_input(uid, observations)
            return self.refresh(uid, automatic=automatic) is not None

    def _refresh_editor(self, command: _Update) -> bool | None:
        """Run only opaque prerequisites separately. Native operands share one plan."""
        host = self._resources
        uid, request = command.entry_id, command.request
        done, approved = request.done, request.approved
        if uid in done:
            return True
        if uid in request.pending:
            # This request already supplied the inputs. Only its readers wait.
            return None
        if host is None or uid in self._updating_editors or not host.open_window(uid):
            return False
        if host.editor_busy(uid):
            if command.mode == "reload":
                self.queue_source_refresh(uid, uid, command=command)
            else:
                for child in command.additional:
                    self.queue_source_refresh(uid, child)
            return None

        self._updating_editors.add(uid)
        try:
            inputs = self.editor_inputs(uid)
            if not inputs or (
                command.editor is not None and inputs != command.editor.script_inputs
            ):
                self.discard_source_refreshes((uid,), failed=True)
                return False
            scope = _ReloadScope(host) if approved is not None else None
            batch = self.plan_inputs(
                inputs,
                target_node_uid=uid,
                allow_recorded=not command.automatic,
                mode=command.mode,
                scope=scope,
            )
            if batch.unavailable_reason:
                self.discard_source_refreshes((uid,), failed=True)
                return False
            if approved is not None and scope is not None:
                update = self._include_reload_input(uid, scope)
                approved.require_covered(scope)
                if not update:
                    return True
            command = replace(command, editor=batch)
            for parent in batch.editors:
                if parent in done:
                    continue
                accepted = self._refresh_editor(
                    replace(command, entry_id=parent, editor=None, additional=())
                )
                if accepted is None:
                    self.queue_source_refresh(parent, uid, command=command)
                    for child in command.additional:
                        self.queue_source_refresh(uid, child)
                    return None
                if not accepted:
                    self.discard_source_refreshes((uid,), failed=True)
                    return False
            with host.prepare_inputs() as resources:
                self._observe_inputs(
                    (
                        operand.entry_id
                        for operand in batch.operands.values()
                        if isinstance(operand, Follow)
                    ),
                    resources,
                )
                plan, selected = self._operand_plan(
                    batch.operands.values(),
                    done if command.mode == "reload" else None,
                    resources,
                )
                if approved is not None:
                    actual = _ReloadScope()
                    self._collect_reload(plan, actual)
                    approved.require_covered(actual)
                batch = batch._replace(
                    operands={
                        source: selected[operand]
                        for source, operand in batch.operands.items()
                    }
                )
                command = replace(
                    command,
                    editor=batch,
                    choose_destination=host.choose_destination
                    if command.mode == "reload"
                    else None,
                )
                result = self._run(command, planned=plan, observations=resources)
                return True if result is not None else None
        except CancelledError:
            self.discard_source_refreshes((uid,), failed=True)
            return False
        except Exception as exc:
            from erlab._provenance._replay import ReplayGraphError

            if not isinstance(exc, ReplayGraphError):
                logging.getLogger(__name__).exception("Could not update tool inputs")
            self.set_checkpoint_stale(uid, stale=True, unavailable=True)
            self.discard_source_refreshes((uid,), failed=True)
            return False
        finally:
            self._updating_editors.discard(uid)

    def request_reloads(
        self,
        targets: Sequence[str],
        *,
        request: _Request | None = None,
        confirm: _ConfirmReload | None = None,
    ) -> tuple[bool, bool]:
        """Report success and whether any dependents had to wait."""
        host = self._resources
        if host is None:
            raise RuntimeError("An interactive reload requires an active workspace")
        # A selected slice joins its source's transaction. Outputs from an
        # editor have to wait for its callback before they can be refreshed.
        selected: dict[str, dict[str, bool]] = {}
        for uid in targets:
            root, stage = self._reload_route(uid)
            children = selected.setdefault(root, {})
            if uid != root:
                children[uid] = stage

        request = request or _Request()
        done = request.done
        unchanged: set[str] = set()
        success, skipped = True, False
        try:
            with host.prepare_inputs() as resources:
                native = [uid for uid in selected if not self.needs_editor(uid)]
                blockers = tuple(self.blocking_editors(native, reload=True))
                if request.approved is None and (
                    blockers or len(native) != len(selected)
                ):
                    # An editor accepts its inputs between native batches. Review
                    # the entire selection before even the first batch can run.
                    scope = _ReloadScope(self._resources)
                    for uid, children in selected.items():
                        # Each requested result must reach a file of its own.
                        result = scope.branch()
                        issue = self.reload_problem(uid, scope=result)
                        if issue:
                            host.show_reload_problem(issue)
                            return False, False
                        scope.windows.update(dict.fromkeys(children))
                        scope.include(result)
                    if self._running:
                        pending = _Update(
                            targets[0],
                            "reload",
                            confirm=confirm,
                            request=request,
                            additional=tuple(targets[1:]),
                        )
                        if self._wait_for_worker(pending, scope.windows):
                            return False, False
                    if confirm is not None:
                        version = self.workspace_version
                        if (
                            not confirm(tuple(scope.windows), tuple(scope.files))
                            or version != self.workspace_version
                        ):
                            return False, False
                    request.approved = scope
                # A native calculation can follow a callback without selecting
                # its window. Finish the callback before reading its output.
                for parent in blockers:
                    if parent in done:
                        continue
                    accepted = self._refresh_editor(
                        _Update(parent, "reload", request=request)
                    )
                    if accepted is None:
                        waiting = _Update(
                            targets[0],
                            "reload",
                            request=request,
                            additional=tuple(targets[1:]),
                        )
                        self.queue_source_refresh(parent, native[0], command=waiting)
                    if not accepted:
                        return False, False
                for group in self.plan_reloads(
                    selected,
                    request=request,
                    children=selected,
                    resources=resources,
                    confirm=confirm,
                ):
                    if not unchanged.isdisjoint(group.prerequisites):
                        unchanged.update(group.entries)
                        skipped = True
                        continue
                    uid = group.entries[0]
                    waiting = tuple(
                        child for key in group.entries for child in selected[key]
                    )
                    if uid not in done:
                        command = _Update(
                            uid,
                            "reload",
                            request=request,
                            additional=waiting,
                        )
                        if group.plan is None:
                            accepted = self._refresh_editor(command)
                        else:
                            command = replace(
                                command,
                                choose_destination=host.choose_destination,
                                additional=(
                                    *group.entries[1:],
                                    *(
                                        child
                                        for child in waiting
                                        if child in group.plan.observed
                                    ),
                                ),
                                also_open=group.also_open,
                            )
                            accepted = self._run_request(command, group.plan)
                        success &= bool(accepted)
                        if accepted is None:
                            # The next group can join this worker or callback.
                            # Only a refusal or a fork leaves its sources unchanged.
                            continue
                    if uid not in done:
                        # A new window leaves the original sources unchanged.
                        unchanged.update(group.entries)
                        skipped |= bool(waiting)
                        continue
                    if group.plan is None:
                        continue
                    for child in waiting:
                        if child not in done:
                            success &= host.update(child, if_needed=True)
        except CancelledError:
            return False, False
        except CycleError:
            raise
        except Exception as exc:
            self._report_failure(_Update(next(iter(selected)), "reload"), exc)
            return False, False
        return success and not skipped, skipped

    def _reload_stages(
        self, targets: Collection[str]
    ) -> Iterator[tuple[tuple[str, ...], dict[str, set[str]]]]:
        """Finish an editor callback before planning its readers."""
        editors = {uid for uid in targets if self.needs_editor(uid)}
        if not editors:
            yield tuple(targets), {}
            return
        selected = set(targets)
        sources = self._source_dependencies(targets)
        inputs: dict[str, set[str]] = {}
        stages: dict[str, int] = {}
        # Only order calls into the host. The plan groups shared calculations.
        for uid in TopologicalSorter(sources).static_order():
            parents: set[str] = set()
            for key in sources[uid]:
                if key in selected:
                    parents.add(key)
                else:
                    parents.update(inputs[key])
            inputs[uid] = parents
            if uid in selected:
                stages[uid] = max(
                    (
                        stages[key] + (key not in editors and uid in editors)
                        for key in parents
                    ),
                    default=0,
                )
        batch: list[str] = []
        for uid in sorted(stages, key=lambda item: (stages[item], item not in editors)):
            if uid in editors:
                if batch:
                    yield tuple(batch), inputs
                    batch.clear()
                yield (uid,), inputs
            else:
                batch.append(uid)
        if batch:
            yield tuple(batch), inputs

    def plan_reloads(
        self,
        targets: Collection[str],
        *,
        request: _Request | None = None,
        children: Mapping[str, Mapping[str, bool]] | None = None,
        resources: ExitStack | None = None,
        confirm: _ConfirmReload | None = None,
    ) -> Iterator[_ReloadGroup]:
        """Resolve a selection once, including hidden and closed inputs."""
        request = request or _Request()
        approved = request.approved
        for batch, prerequisites in self._reload_stages(targets):
            uid = batch[0]
            if self.needs_editor(uid):
                yield _ReloadGroup(batch, frozenset(prerequisites[uid]), (), None)
                continue
            waiting = {
                child: stage
                for item in batch
                for child, stage in (children or {}).get(item, {}).items()
            }
            additional = tuple(child for child, stage in waiting.items() if stage)
            if resources is not None and self._resources is not None:
                for target in (*batch, *additional):
                    if target not in self:
                        self._resources.observe_input(target, resources)
            plan = self._plan(
                Follow(uid),
                additional=tuple(
                    Follow(key) for key in reversed((*batch[1:], *additional))
                ),
                mode="reload",
                reloaded_uids=request.done,
                resources=resources,
            )
            scope = _ReloadScope(self._resources)
            paths = self._collect_reload(plan, scope, targets=batch)
            if approved is None and confirm is not None and self._running:
                # One disk dialog covers this batch. A running editor can still
                # change its scope. Queue the request, never its approval.
                pending = _Update(
                    uid,
                    "reload",
                    confirm=confirm,
                    request=request,
                    additional=(*batch[1:], *waiting),
                )
                if self._wait_for_worker(pending, plan.observed):
                    raise CancelledError
            if self._resources is not None:
                # A prior approved stage may already have read the file.
                requested = batch if approved is None else ()
                if issue := self._reload_problem(requested, paths, scope):
                    self._resources.show_reload_problem(issue)
                    raise CancelledError
                if approved is not None:
                    approved.require_covered(scope)
                elif confirm is not None and (
                    scope.derived or len(scope.windows) != len(batch)
                ):
                    if not confirm(tuple(scope.windows), tuple(scope.files)):
                        raise CancelledError
                    self._check_current(plan)
            yield from plan.reload_groups(batch, prerequisites)

    def _session_file(self, uid: str) -> SessionFile | None:
        if uid in self:
            return self._revisions[self.source_revision(uid)].session_file
        if self._resources is None:
            return None
        return self._resources.initial_file(uid)

    def _step_files(self, step: _Action, scope: _ReloadScope) -> Iterator[str]:
        if isinstance(step, FileLoad):
            scope.check(step)
            yield step.source.path
        elif isinstance(step, CheckpointStep):
            if step.session_file is not None:
                yield str(step.session_file.path)
                return
            if self.checkpoints is None or step.spec is None:
                return
            # Only an external program can own additional file reads.
            # Bound inputs already have their own steps in this plan.
            bound = {name for name, _ in step.inputs}
            used = {id(item) for item in step.spec.replay_inputs if item.name in bound}

            def resolved(item: ScriptInput, used: set[int] = used) -> bool:
                return not item.follow_source or id(item) in used

            for item in self.checkpoints.history(step.spec, skip_producer=resolved):
                scope.check(item)
                if isinstance(item, FileLoad):
                    yield item.source.path
                elif isinstance(item, FileLoadSource):
                    yield item.path

    def _collect_reload(
        self, plan: _Plan, scope: _ReloadScope, *, targets: Collection[str] = ()
    ) -> dict[Binding, str]:
        """Find each result's first file and keep unchanged inputs in this plan."""
        paths: dict[Binding, str] = {}
        retained: dict[Binding, tuple[str, _Payload]] = {}
        requested = set(targets)
        changing: set[Binding] = set()
        for outputs, step in plan.steps:
            binding = outputs[0]
            if isinstance(binding, Pin):
                # Most pins already have a value. A standalone result can
                # instead require reconstruction of an omitted operand.
                if isinstance(step, Application):
                    scope.check(step.operation)
                elif isinstance(step, tuple) and callable(step[1]):
                    producer = plan.sources[binding.revision_id].record.producer
                    if isinstance(producer, FileLoad):
                        scope.check(producer)
                continue
            if isinstance(step, Pin):
                if (
                    isinstance(binding, Follow)
                    and (inputs := self.editor_inputs(binding.entry_id)) is not None
                ):
                    path = self._editor_reload_path(binding.entry_id, inputs, scope)
                    if path is not None:
                        paths.update(dict.fromkeys(outputs, path))
                    elif binding.entry_id in scope.windows:
                        changing.update(outputs)
                continue
            parents = _step_inputs(step)
            first = None
            for source in parents:
                if (first := paths.get(source)) is not None:
                    break
            for path in self._step_files(step, scope):
                scope.files[path] = None
                first = first or path
            # An explicit update or a stale input can change a fileless branch.
            # Carry this through intermediate steps without inventing a file.
            upstream = first is not None or not changing.isdisjoint(parents)
            shared = set(outputs) if len(outputs) > 1 else None
            for key in outputs:
                if first is not None:
                    paths[key] = first
                if isinstance(key, Follow):
                    uid = key.entry_id
                    if not self._include_reload_input(
                        uid, scope, changing=upstream or uid in requested
                    ):
                        revision = self._bound_revision(key)
                        if (payload := self._checkpoint_payload(revision)) is not None:
                            retained[key] = revision, payload
                            # A shared producer can also supply the same revision
                            # as an earlier step. Keep both reads on one value.
                            if shared and (earlier := EarlierStep(revision)) in shared:
                                retained[earlier] = retained[key]
                            continue
                        scope.windows[uid] = None
                if first is None and (upstream or isinstance(key, Follow)):
                    changing.add(key)
            if binding in retained and all(key in retained for key in outputs):
                continue
            if isinstance(step, Recipe):
                scope.check(step._captured.operation)
                scope.derived |= step._captured.operation.frame_action() not in (
                    "layout",
                    "storage",
                )
            elif isinstance(step, _ToolStep):
                scope.derived = True
                for operand in step.entry.tracked_inputs:
                    if not operand.target:
                        for operation in operand.selection:
                            scope.check(operation)
                applied = self.tool_application(step.entry.entry_id)
                for operation in self._tool_calculation_steps(step, applied) or ():
                    scope.check(operation)
            elif isinstance(step, CheckpointStep) and step.spec is not None:
                scope.derived |= step.spec.kind != "file" or any(
                    item.operation.frame_action() not in ("layout", "storage")
                    for item in step.spec.steps
                )
        if retained:
            self._retain_reload_inputs(plan, retained)
        return paths

    def _retain_reload_inputs(
        self, plan: _Plan, retained: Mapping[Binding, tuple[str, _Payload]]
    ) -> None:
        """Read each accepted revision once. Skip its unused prerequisites."""
        needed = set(plan.requested)
        steps: list[tuple[tuple[Binding, ...], _Action]] = []
        reads: dict[Pin, tuple[str, _Payload]] = {}
        for outputs, step in reversed(plan.steps):
            if needed.isdisjoint(outputs):
                continue
            if not retained.keys().isdisjoint(outputs):
                for key in outputs:
                    if key in needed and (value := retained.get(key)) is not None:
                        pin = Pin(value[0])
                        steps.append(((key,), pin))
                        reads[pin] = value
                outputs = tuple(key for key in outputs if key not in retained)
                if needed.isdisjoint(outputs):
                    continue
            steps.append((outputs, step))
            needed.update(_step_inputs(step))

        # A recipe can also pin the same input explicitly.
        for pin, value in reads.items():
            if pin not in needed:
                plan.sources[pin.revision_id] = self._revisions[pin.revision_id]
                steps.append(((pin,), value))
        plan.steps = tuple(reversed(steps))
        plan.observed = {
            key.entry_id: plan.observed[key.entry_id]
            for key in needed
            if isinstance(key, Follow)
        }
        plan.blocked = tuple(
            uid
            for uid in plan.blocked
            if Follow(uid) in needed and Follow(uid) not in retained
        )

    def _include_reload_input(
        self, uid: str, scope: _ReloadScope, *, changing: bool | None = None
    ) -> bool:
        """Fresh memory inputs need neither confirmation nor an update."""
        if changing is None:
            changing = bool(scope.files or scope.windows)
        if not changing and self.input_ready(uid):
            return False
        scope.windows[uid] = None
        return True

    def _editor_reload_path(
        self, uid: str, inputs: tuple[ScriptInput, ...], scope: _ReloadScope
    ) -> str | None:
        """Review a callback once across all input roles, including fileless ones."""
        if uid in scope.visiting:
            scope.issue = "The named inputs contain a dependency cycle."
            return None
        # Only the immediate caller schedules this editor. A nested callback
        # handles its own prerequisites before accepting the new inputs.
        scope.editors[uid] = None
        if uid not in scope.reviewed:
            branch = scope.branch()
            scope.visiting.add(uid)
            try:
                self._review_editor(uid, inputs, branch)
            finally:
                scope.visiting.remove(uid)
            scope.include(branch)
            scope.reviewed[uid] = next(iter(branch.files), None), uid in branch.windows
        path, changing = scope.reviewed[uid]
        if changing:
            scope.windows[uid] = None
        if path is not None:
            # The first occurrence already contributed every file to the request.
            scope.files[path] = None
        return path

    def _review_editor(
        self, uid: str, inputs: tuple[ScriptInput, ...], scope: _ReloadScope
    ) -> None:
        if not inputs:
            scope.issue = "This tool does not have recorded source inputs."
            return
        scope.issue = self.plan_inputs(
            inputs, target_node_uid=uid, mode="reload", scope=scope
        ).unavailable_reason
        self._include_reload_input(uid, scope)

    def reload_problem(
        self, uid: str, *, scope: _ReloadScope | None = None
    ) -> str | None:
        """Include declared callback operands as well as accepted calculations."""
        if scope is None:
            scope = _ReloadScope(self._resources)
        uid = self.reload_target(uid)
        scope.windows[uid] = None
        if (inputs := self.editor_inputs(uid)) is not None:
            self._editor_reload_path(uid, inputs, scope)
            return scope.issue or (None if scope.files else _NO_RELOAD_FILE)
        if uid not in self:
            issue = self._initial_reload_problem(uid, scope)
            return issue or (None if scope.files else _NO_RELOAD_FILE)
        paths = self._collect_reload(self._plan(Follow(uid), mode="reload"), scope)
        return self._reload_problem((uid,), paths, scope)

    def reload_paths(self, uid: str) -> Iterator[str]:
        """Preview file names without materializing an unopened window."""
        uid = self.reload_target(uid)
        scope = _ReloadScope()
        if uid not in self or self.needs_editor(uid):
            self.reload_problem(uid, scope=scope)
        else:
            self._collect_reload(self._plan(Follow(uid), mode="reload"), scope)
        yield from scope.files

    def reload_preview(self, targets: Sequence[str]) -> tuple[str | None, ...]:
        """Find a first file per selected result in one topological pass."""
        roots = tuple(map(self.reload_target, targets))
        paths: dict[Binding, str | None] = {}
        selected = []
        scope = _ReloadScope()
        for uid in dict.fromkeys(roots):
            if uid in self and not self.needs_editor(uid):
                selected.append(Follow(uid))
            else:
                branch = scope.branch()
                self.reload_problem(uid, scope=branch)
                paths[Follow(uid)] = next(iter(branch.files), None)
        if selected:
            plan = self._plan(selected[0], additional=selected[1:], mode="reload")
            paths.update(self._collect_reload(plan, scope))
        return tuple(paths.get(Follow(uid)) for uid in roots)

    def has_reload_file(self, uid: str) -> bool:
        return next(self.reload_paths(uid), None) is not None

    def _reload_problem(
        self, targets: Sequence[str], paths: Mapping[Binding, str], scope: _ReloadScope
    ) -> str | None:
        if scope.issue:
            return scope.issue
        for path in scope.files:
            if not pathlib.Path(path).is_file():
                return f"Restore the missing file {path!r}, then reload."
        if any(Follow(uid) not in paths for uid in targets):
            return _NO_RELOAD_FILE
        return None

    def _initial_reload_problem(self, uid: str, scope: _ReloadScope) -> str | None:
        if (selection := self.declared_selection(uid)) is not None:
            return self.operand_reload_problem((selection.source,), scope)
        spec = self.initial_program(uid)
        if spec is None:
            if (local := self._session_file(uid)) is not None:
                scope.files[str(local.path)] = None
                return (
                    None
                    if local.path.exists()
                    else f"Restore the missing file {local.path!s}, then reload."
                )
            # A memory value can supply an operand without a file of its own.
            return None
        if (
            spec.kind == "script"
            and not spec.replay_inputs
            and spec._recording is None
            and spec.file_load_source is None
        ):
            return "This result has no recorded inputs."
        return self.plan_inputs(
            (), target_node_uid=uid, program=spec, scope=scope, mode="reload"
        ).unavailable_reason

    def _reload_route(self, entry_id: str) -> tuple[str, bool]:
        """Return the source and whether a selection can run in the same plan."""
        stage = True
        while not self.has_calculation(entry_id):
            operand = self.declared_selection(entry_id)
            if operand is None:
                break
            stage &= operand.source.output_id is None
            entry_id = operand.source.entry_id
        return entry_id, stage

    def reload_target(self, entry_id: str) -> str:
        """Find the window that can reload a not-yet-evaluated selection."""
        return self._reload_route(entry_id)[0]

    def plan_update(
        self, entry_id: str, *, command: typing.Literal["refresh", "reload"]
    ) -> UpdatePlan:
        """Preview the same request that Refresh or Reload would execute."""
        if command not in {"refresh", "reload"}:
            raise ValueError("Expected refresh or reload")
        entry = self._entries[entry_id]
        plan = self._plan(Follow(entry_id), recipe=entry.recipe, mode=command)
        if command == "reload":
            self._collect_reload(plan, _ReloadScope(), targets=(entry_id,))
        return plan.describe(self)

    def reapply(self, entry_id: str) -> str:
        """Run this entry's steps on the currently accepted inputs.

        Opening an existing result in an editor must keep later steps without
        asking a stale source to recalculate. The source can still need Refresh.
        """
        self._write_generation()
        entry = self._entries[entry_id]
        if not isinstance(entry.recipe, Recipe):
            raise TypeError("A result needs a calculation to reapply")
        if entry_id not in self._stale:
            return entry.revision_id
        plan = self._plan(Follow(entry_id), recipe=entry.recipe, mode="reapply")
        self._publish(
            self._evaluate(plan),
            targets=(entry_id,),
            check_current=lambda: self._check_current(plan),
        )
        return self.current_revision(entry_id)

    def refresh(
        self,
        entry_id: str,
        *,
        is_cancelled: Callable[[], bool] | None = None,
        automatic: bool = False,
    ) -> str | None:
        """Update stale prerequisites. Return None while a worker is running."""
        return self._run(
            _Update(entry_id, "refresh", is_cancelled, automatic=automatic)
        )

    def reload(
        self,
        entry_id: str,
        *,
        is_cancelled: Callable[[], bool] | None = None,
        choose_destination: _ReloadDestination | None = None,
        reloaded_uids: set[str] | None = None,
        additional: Sequence[str] = (),
        also_open: Sequence[str] | None = None,
    ) -> str | None:
        """Reload the selection and publish all results together.

        The host reviews changed views and supplies one destination for each
        independent result, "replace" for all updates or None to cancel.
        Before a worker runs, it can instead keep just the new scan.
        """
        return self._run(
            _Update(
                entry_id,
                "reload",
                is_cancelled,
                choose_destination,
                _Request(set() if reloaded_uids is None else reloaded_uids),
                tuple(additional),
                tuple(additional if also_open is None else also_open),
            )
        )

    def _sources(
        self,
        recipe: Recipe | FileLoad | None,
        *,
        staged: Mapping[str, _StoredRevision] | None = None,
        entries: Mapping[str, ImageToolEntry] | None = None,
        intermediates: Collection[EarlierStep | Pin] = (),
    ) -> dict[str, set[str]]:
        """Find entries followed directly or through an earlier producing step."""
        sources: dict[str, set[str]] = {}
        for _, binding, _, _ in self._bindings(recipe, staged=staged):
            if isinstance(binding, FileSource):
                if self._files.get(binding.path) != binding:
                    raise ValueError("Unknown file source")
            elif isinstance(binding, Follow):
                self._check_follow(binding, entries)
                sources.setdefault(binding.entry_id, set()).add(binding.selector)
            elif isinstance(binding, Pin):
                key = binding.revision_id
                if (
                    key not in self._revisions
                    and (staged is None or key not in staged)
                    and binding not in intermediates
                ):
                    raise KeyError(key)
            elif not isinstance(binding, EarlierStep):
                raise TypeError(f"Invalid refresh binding {binding!r}")
        return sources

    def _check_follow(
        self, binding: Follow, entries: Mapping[str, ImageToolEntry] | None
    ) -> None:
        uid = binding.entry_id
        if entries is not None and uid in entries:
            if binding.output_id is not None:
                dict(entries[uid].outputs)[binding.output_id]
        elif uid not in self._entries or binding.output_id is not None:
            self._bound_revision(binding)

    def _entry_sources(
        self, entry: ImageToolEntry, *, publication: _Publication | None = None
    ) -> dict[str, set[str]]:
        staged = None if publication is None else publication.revisions
        entries = None if publication is None else publication.entries
        if entry.tracked_inputs:
            return self._tool_sources(
                entry.tracked_inputs, staged=staged, entries=entries
            )
        if entry.recipe is not None:
            return self._sources(entry.recipe, staged=staged, entries=entries)
        if (
            publication is None
            and (reader := self._declared.get(entry.entry_id)) is not None
        ):
            return reader.sources()
        key = entry.source_revision_id
        stored = (
            self._revisions[key] if staged is None or key not in staged else staged[key]
        )
        return self._program_sources(stored, staged) if stored.links else {}

    def _program_sources(
        self,
        stored: _StoredRevision,
        staged: Mapping[str, _StoredRevision] | None = None,
    ) -> dict[str, set[str]]:
        sources: dict[str, set[str]] = {}
        for _, source, _, _ in self._bindings(stored, staged=staged):
            if isinstance(source, Follow):
                sources.setdefault(source.entry_id, set()).add(source.selector)
        return sources

    def _tool_sources(
        self,
        inputs: tuple[ToolInput, ...],
        *,
        staged: Mapping[str, _StoredRevision] | None = None,
        entries: Mapping[str, ImageToolEntry] | None = None,
    ) -> dict[str, set[str]]:
        sources: dict[str, set[str]] = {}
        if len({item.name for item in inputs}) != len(inputs):
            raise ValueError("Duplicate tool input")
        if inputs and sum(item.primary for item in inputs) != 1:
            raise ValueError("Expected one primary tool input")
        views = [pair for item in inputs for pair in item.views]
        if len(views) != len(set(views)):
            raise ValueError("Duplicate tool output slot")
        for item in inputs:
            source = item.source
            if isinstance(source, Follow):
                self._check_follow(source, entries)
                if not item.target:
                    sources.setdefault(source.entry_id, set()).add(source.selector)
            elif isinstance(source, EarlierStep) and any(
                isinstance(binding, Follow)
                for _, binding, _, _ in self._bindings(source, staged=staged)
            ):
                # A tool can own a closed file branch. A live operand needs its
                # own role and accepted revision for invalidation and refresh.
                raise ValueError("A tool input must refer directly to its live source")
        return sources

    def _resolved_target(self, item: ToolInput) -> ToolInput:
        source = item.source
        if isinstance(source, Follow):
            return replace(item, revision_id=self._bound_revision(source))
        return replace(item, source=Pin(item.revision_id), fixed_role=item.role)

    def tool_target(self, uid: str, name: str) -> ToolInput | None:
        """Resolve a separate output operand without updating the reference fit."""
        for item in self._entries[uid].tracked_inputs:
            if item.target and item.name == name:
                return copy.deepcopy(self._resolved_target(item))
        return None

    def request_current(self, request: ToolRequest) -> bool:
        job = self._running.get(request.entry_id)
        if job is None or job.request is not request:
            return False
        cancelled = job.pending.command.is_cancelled
        return (cancelled is None or not cancelled()) and job.pending.inputs_current(
            self
        )

    def _cancel_update(self, pending: _PreparedUpdate, *, retry: bool = False) -> None:
        pending.close()
        if pending.command.editor is not None:
            self.discard_source_refreshes((pending.command.entry_id,), failed=True)
        later = {
            uid: other
            for uid, other in pending.waiting.items()
            if retry and other.request is not pending.command.request
        }
        self.discard_source_refreshes(
            pending.waiting.keys() - later.keys(), failed=True
        )
        self._post_waiting(later)

    def _drop_job(self, uid: str) -> None:
        if (job := self._running.get(uid)) is not None:
            self._cancel_update(job.pending)

    def _release_worker(self, job: _ToolRun) -> None:
        if self._running.get(job.request.entry_id) is not job:
            return
        del self._running[job.request.entry_id]
        job.cancel.set()
        if job.finished is not None:
            job.finished()

    def abort_tool(self, request: ToolRequest, *, resume_pending: bool = True) -> None:
        """Discard the command and release its inputs, even midway through a group."""
        uid = request.entry_id
        job = self._running.get(uid)
        if job is None or job.request is not request:
            return
        superseded = not self.request_current(request)
        self._cancel_update(job.pending, retry=resume_pending and superseded)
        if not resume_pending:
            self._auto_pending.pop(uid, None)
            return
        # A new request may already be waiting for a superseded worker to
        # release the old inputs. Cancelling a current update stops the group.
        if superseded and uid not in job.pending.waiting and uid in self._stale:
            self._queue_auto((uid,))

    def _tool_input_changed(self, source: Follow, used: str) -> bool:
        return (
            source.entry_id in self._stale
            or not self._uses_version(source, used)
            or (
                source.entry_id in self._entries
                and self._entries[source.entry_id].preview_unavailable
            )
        )

    def _tool_inputs_changed(self, inputs: tuple[ToolInput, ...]) -> bool:
        return any(
            self._tool_input_changed(source, item.revision_id)
            for item in inputs
            if (source := item.dependency) is not None
        )

    @staticmethod
    def _recipe_revisions(recipe: Recipe | FileLoad) -> set[str]:
        nodes: set[str] = set()
        pending = [recipe]
        edits: set[PendingRecipe] = set()
        while pending:
            step = pending.pop()
            if isinstance(step, Recipe):
                for _, binding in step._captured.inputs:
                    if isinstance(binding, Pin | EarlierStep):
                        nodes.add(binding.revision_id)
                    if (
                        isinstance(binding, EarlierStep)
                        and binding.pending is not None
                        and binding.pending not in edits
                    ):
                        edits.add(binding.pending)
                        pending.append(binding.pending.recipe)
        return nodes

    def _earlier_recipe(
        self,
        binding: EarlierStep,
        *,
        staged: Mapping[str, _StoredRevision] | None = None,
    ) -> Recipe | FileLoad | None:
        stored = None if staged is None else staged.get(binding.revision_id)
        if stored is None:
            stored = self._revisions[binding.revision_id]
        if binding.pending is not None:
            return binding.pending.recipe
        if not stored.replayable:
            raise ValueError("A source revision has no earlier producing step")
        return stored.recipe

    def _retained_inputs_changed(self, step: Recipe | _StoredRevision) -> bool:
        """Compare each retained calculation with the revisions it used."""
        if isinstance(step, _StoredRevision):
            pending = [EarlierStep(step.record.revision_id)]
        else:
            pending = [
                source
                for _, source in step._captured.inputs
                if isinstance(source, EarlierStep)
            ]
        visited: set[EarlierStep] = set()
        while pending:
            binding = pending.pop()
            if binding in visited:
                continue
            visited.add(binding)
            stored = self._revisions[binding.revision_id]
            if stored.links is not None:
                for _, source, used, token in stored.links:
                    if isinstance(source, EarlierStep):
                        pending.append(source)
                    elif isinstance(source, Follow) and (
                        source.entry_id in self._stale
                        or self._input_version_changes(
                            DeclaredInput(source, used, token)
                        )[1]
                    ):
                        return True
                continue
            recipe = stored.recipe
            if binding.pending is not None:
                # Replacing an entry with its descendant can change only the
                # bindings. If they read the same values, the result is current.
                recipe = binding.pending.recipe
                applied = stored.record.producer
                if (
                    not isinstance(recipe, Recipe)
                    or not isinstance(applied, Application)
                    or self._pending_application_changed(recipe, applied)
                ):
                    return True
            if not isinstance(recipe, Recipe):
                continue
            applied = typing.cast("Application", stored.record.producer)
            for (_, source), (_, used) in zip(
                recipe._captured.inputs, applied.operands, strict=True
            ):
                if isinstance(source, EarlierStep):
                    if source.revision_id != used:
                        return True
                    pending.append(source)
                elif not self._uses_version(source, used):
                    return True
        return False

    def _descendants(self, entry_ids: Iterable[str]) -> set[str]:
        pending = list(entry_ids)
        visited = set(pending)
        descendants: set[str] = set()
        while pending:
            for child in self.followers(pending.pop()):
                descendants.add(child)
                if child not in visited:
                    visited.add(child)
                    pending.append(child)
        return descendants

    @property
    def has_pending_refreshes(self) -> bool:
        return bool(self._pending_refreshes)

    def queue_source_refresh(
        self,
        blocker_uid: str,
        target_uid: str,
        *,
        automatic: bool = False,
        command: _Update | None = None,
    ) -> None:
        """Keep the manual request and its reviewed inputs when Auto joins it."""
        waiting = self._pending_refreshes.setdefault(blocker_uid, {})
        if command is None:
            command = _Update(target_uid, "refresh", automatic=automatic)
        old = waiting.get(target_uid)
        if old is None or old.automatic or command.mode == "reload":
            waiting[target_uid] = command

    def pop_source_refreshes(self, blocker_uid: str) -> dict[str, _Update]:
        return self._pending_refreshes.pop(blocker_uid, {})

    def editor_changed(self, uid: str, publish: Callable[[], None]) -> None:
        """Publish only the latest accepted callback before releasing its readers."""
        if self.source_refresh_queued(uid, uid):
            # A later gesture superseded this callback. Wait for its cleanup
            # before starting the rerun. Keep the result if the rerun fails.
            def rerun() -> None:
                if self.needs_capture(uid) and not self.resume_source_refreshes(uid):
                    publish()

            self._post(rerun)
            return
        publish()
        if uid in self._pending_refreshes:
            self._post(functools.partial(self._resume_if_fresh, uid))

    def _resume_if_fresh(self, uid: str) -> None:
        if uid in self._pending_refreshes and self.source_state(uid) == "fresh":
            self.resume_source_refreshes(uid)

    def resume_source_refreshes(
        self, uid: str, *, require_self_refresh: bool = False
    ) -> bool:
        """Resume the manual requests and any Auto requests that are still needed."""
        if self._resources is None:
            return False
        request = self._resources.update
        pending = self._pending_refreshes.get(uid, {})
        rerun = pending.pop(uid, None)
        if not pending:
            self._pending_refreshes.pop(uid, None)
        if (
            rerun
            and rerun.automatic
            and self.has_calculation(uid)
            and not self.is_stale(uid)
        ):
            rerun = None  # Undo restored the accepted inputs.
        if rerun is None and require_self_refresh:
            self.discard_source_refreshes((uid,))
            return False
        if rerun is not None:
            if (
                rerun.automatic
                and all(c.automatic for c in pending.values())
                and not self.auto_enabled(uid)
            ):
                self.discard_source_refreshes((uid,))
                if not self.has_calculation(uid):
                    self.set_checkpoint_stale(uid, stale=True)
                return False
            accepted = (
                self._refresh_editor(rerun) if rerun.mode == "reload" else request(uid)
            )
            # Its own publication releases all readers, including the ones
            # already waiting when the second request arrived.
            if accepted or accepted is None or self.deferred_editor(uid) is not None:
                return True
            self.discard_source_refreshes((uid,))
            return False
        for target, command in self.pop_source_refreshes(uid).items():
            if (
                command.mode != "reload"
                and self.needs_editor(target)
                and self.input_ready(target)
            ):
                continue
            if command.editor is not None:
                self._refresh_editor(command)
            elif command.mode == "reload":
                self.request_reloads(
                    (command.entry_id, *command.additional), request=command.request
                )
            else:
                request(target)
        return False

    def source_refresh_queued(self, blocker_uid: str, target_uid: str) -> bool:
        return target_uid in self._pending_refreshes.get(blocker_uid, ())

    def _forget_refreshes(self, targets: set[str]) -> None:
        for uid, waiting in tuple(self._pending_refreshes.items()):
            for target in waiting.keys() & targets:
                del waiting[target]
            if not waiting:
                del self._pending_refreshes[uid]

    def discard_source_refreshes(
        self, blockers: Iterable[str], *, failed: bool = False
    ) -> None:
        """Cancel requests downstream of a blocker, including cycles and joins."""
        pending = list(blockers)
        cancelled: set[str] = set()
        while pending:
            uid = pending.pop()
            if uid not in cancelled:
                cancelled.add(uid)
                pending.extend(self.pop_source_refreshes(uid))
        if failed:
            # Another input must not restart a failed result or its descendants.
            self._forget_refreshes(cancelled)

    def _set_auto_error(self, entry_id: str, error: str | None) -> None:
        """Notify the same observers as an input change when Auto fails or recovers."""
        if error is None and entry_id not in self._auto_errors:
            return
        before = self.source_state(entry_id)
        if error is None:
            self._auto_errors.pop(entry_id, None)
        else:
            self._auto_errors[entry_id] = error
        if self._source_state_changed is not None and before != self.source_state(
            entry_id
        ):
            with self.deliver():
                notify_after_commit(self._source_state_changed, entry_id)

    def auto_error(self, entry_id: str) -> str | None:
        """Return the last automatic refresh error for this entry."""
        if entry_id not in self._entries and entry_id not in self._declared:
            raise KeyError(entry_id)
        return self._auto_errors.get(entry_id)

    def auto_blockers(self, entry_id: str) -> frozenset[str]:
        """Return stale sources that Auto must wait for before refreshing this entry."""
        return frozenset(self.followed_entries(entry_id) & self._stale.keys())

    def _queue_auto(self, candidates: Iterable[str]) -> None:
        for entry_id in candidates:
            if entry_id in self._stale and self.auto_enabled(entry_id):
                self._auto_pending.setdefault(entry_id, None)
        self._schedule_pending_auto()

    def _post(self, callback: Callable[[], None]) -> None:
        if self._schedule_update is None:
            self.dispatch(callback)
        else:
            self._schedule_update(lambda: self.dispatch(callback))

    def _schedule_pending_auto(self) -> None:
        if self._auto_scheduled or self._posting_auto or not self._auto_pending:
            return
        # An inline scheduler finishes the pass before returning. Post its
        # continuation iteratively; an event-loop scheduler posts one callback.
        self._posting_auto = True
        try:
            while self._auto_pending and not self._auto_scheduled:
                self._auto_scheduled = True
                try:
                    self._post(self._run_auto)
                except Exception as exc:
                    pending, self._auto_pending = self._auto_pending, {}
                    self._auto_scheduled = False
                    for entry_id in pending:
                        self._set_auto_error(
                            entry_id, f"Could not schedule Auto: {exc}"
                        )
        finally:
            self._posting_auto = False

    def _run_auto(self) -> None:
        self._write_generation()
        attempted: set[str] = set()
        next_pass: dict[str, None] = {}
        try:
            while self._auto_pending:
                entry_id, _ = self._auto_pending.popitem()
                if (
                    entry_id not in self._stale
                    or not self.auto_enabled(entry_id)
                    or self._stale[entry_id].unavailable
                    or self.auto_blockers(entry_id)
                ):
                    continue
                if entry_id in attempted:
                    next_pass[entry_id] = None
                    continue
                attempted.add(entry_id)
                try:
                    if (
                        entry_id in self._declared
                        and self._refresh_declared is not None
                    ):
                        self._refresh_declared(entry_id)
                    else:
                        self.refresh(entry_id, automatic=True)
                except _SupersededEvaluation:
                    if entry_id in self._stale and self.auto_enabled(entry_id):
                        next_pass[entry_id] = None
                except Exception as exc:
                    # This failure belongs to the current inputs. A later input
                    # change or an explicit retry will queue the entry again.
                    self._auto_pending.pop(entry_id, None)
                    if entry_id in self._stale and self.auto_enabled(entry_id):
                        self._set_auto_error(entry_id, failure_message(exc))
        finally:
            self._auto_scheduled = False
        self._queue_auto(next_pass)

    def live_sources(self, entry_id: str) -> tuple[str, ...]:
        """List the inputs for the next update, including unopened windows."""
        return tuple(self._live_sources(entry_id))

    def _live_sources(self, entry_id: str) -> Iterable[str]:
        if (entry := self._entries.get(entry_id)) is not None:
            return self._entry_sources(entry)
        if (reader := self._declared.get(entry_id)) is not None:
            return reader.sources()
        return ()

    def _check_recipe(
        self,
        entry_id: str,
        recipe: object,
        *,
        staged: Mapping[str, _StoredRevision] | None = None,
    ) -> None:
        if not isinstance(recipe, Recipe | FileLoad):
            raise TypeError("Expected an operation recipe or a file load")
        self.check_sources(entry_id, self._sources(recipe, staged=staged))

    def check_sources(self, entry_id: str, sources: Collection[str]) -> None:
        """Reject a circular input before a window or calculation can accept it."""
        if entry_id in sources or (
            sources
            and entry_id in self._followers
            and not self._descendants([entry_id]).isdisjoint(sources)
        ):
            raise ValueError("The selected inputs would create a dependency cycle.")

    def depends_on(self, entry_id: str, source: str) -> bool:
        """Test a proposed input against the current direct and indirect bindings."""
        return source in self.source_chain(self._live_sources(entry_id))

    def source_chain(
        self,
        sources: Iterable[str],
        *,
        replacements: Mapping[str, Collection[str]] | None = None,
    ) -> Iterator[str]:
        """Visit each live input once, optionally following proposed replacements."""
        pending = list(sources)
        seen: set[str] = set()
        while pending:
            source = pending.pop()
            if source not in seen:
                seen.add(source)
                yield source
                pending.extend(
                    replacements[source]
                    if replacements is not None and source in replacements
                    else self._live_sources(source)
                )

    def _trim_closed_outputs(self, source: str) -> None:
        # A mesh window need not retain the full corrected scan. Keep the
        # source and display together for a window with a display filter.
        roles = self._followers[source].values()
        needed = set().union(*roles)
        if not all(roles) or needed.intersection({"source", "displayed"}):
            needed.update(("source", "displayed"))
        closed = self._closed[source]
        for name in closed.keys() - needed:
            del closed[name]

    def _plan_current(self, plan: _Plan) -> bool:
        return all(
            self._entries.get(target) is observed and self._stale.get(target) == stale
            for target, (observed, stale) in plan.observed.items()
        )

    def _check_current(self, plan: _Plan) -> None:
        if not self._plan_current(plan):
            raise _SupersededEvaluation("Provenance changed during evaluation")

    @contextmanager
    def _ordered_commands(self) -> Iterator[None]:
        """Drain nested requests when the outer command has finished its history."""
        if self._requests is not None:
            yield
            return
        requests: list[Callable[[], object]] = []
        self._requests = requests
        try:
            yield
            # A callback can append another request during iteration.
            for request in requests:
                notify_after_commit(request)
        finally:
            self._requests = None

    def dispatch(self, request: Callable[[], _Member]) -> _Member | None:
        """Run a user command after earlier commands and their observers."""
        self._check_owner()
        if self._requests is not None:
            self._requests.append(request)
            return None
        with self._ordered_commands():
            return request()

    @contextmanager
    def deliver(self) -> Iterator[None]:
        """Defer commands until all observers have seen the same publication."""
        with self._ordered_commands():
            previous = self._delivering
            self._delivering = True
            try:
                yield
            finally:
                self._delivering = previous

    def _check_owner(self) -> None:
        if threading.get_ident() != self._owner:
            raise RuntimeError("Only the graph's owner thread can publish changes")
        if self._reviewing_history:
            raise RuntimeError("Cannot change provenance during workspace review")

    def _write_generation(self) -> int:
        self._check_owner()
        if self._delivering:
            raise RuntimeError("Cannot change provenance during result delivery")
        return self._generation

    def apply_tool(
        self,
        uid: str,
        operation: ToolProvenanceOperation,
        *more: ToolProvenanceOperation,
    ) -> str | None:
        """Apply the requested operations to the accepted inputs."""
        self._check_owner()
        edit = _ToolStep.edit(self._entries[uid], (operation, *more))
        return self.dispatch(lambda: self._apply_edit(edit))

    def clear_tool(self, uid: str, *, recalculate: bool | None = None) -> None:
        """Discard a result in the current command, retaining its accepted inputs."""
        self._write_generation()
        edit = _ToolStep.edit(self._entries[uid], ())
        self._apply_edit(replace(edit, recalculate=recalculate))

    def import_tool_result(self, uid: str, result: ImportedResult) -> None:
        """Replace the checkpoints of an external tool with no native producer."""
        self._write_generation()
        if self.tool_application(uid) is not None or uid in self._running:
            raise ValueError("A native calculation owns this result")
        self._apply_edit(_ToolStep.edit(self._entries[uid], (), result))

    def _apply_edit(self, edit: _ToolStep) -> str | None:
        self._write_generation()
        uid = edit.entry.entry_id
        if (job := self._running.get(uid)) is not None:
            if job.pending.command.submitted is None:
                raise ValueError("Wait for the current refresh to finish")
            self.abort_tool(job.request)
        return self._run(_Update(uid, "refresh", submitted=edit))

    def _wait_for_worker(
        self, command: _Update, observed: Iterable[str], *, registering: bool = False
    ) -> bool:
        """Retain the request when one of its inputs has an unfinished edit."""
        uid = command.entry_id
        for target in observed:
            job = self._running.get(target)
            if job is None:
                continue
            if registering:
                raise ValueError("Cannot attach a tool while its source is running")
            if (
                job.pending.command.request is command.request
                and uid == job.pending.command.entry_id
            ):
                return True
            if command.submitted is not None and target != uid:
                # Pinned operands do not depend on a parent's pending job.
                # A change to the parent still invalidates our read set.
                continue
            # Wait for the editor to release its run before refreshing
            # the same calculation. An edit can change the operation.
            # Preserve manual requests when Auto joins the same work.
            if command.automatic:
                job.pending.waiting.setdefault(uid, command)
            else:
                job.pending.waiting[uid] = command
            return True
        return False

    def _run(
        self,
        command: _Update,
        *,
        registration: _Publication | None = None,
        planned: _Plan | None = None,
        observations: ExitStack | None = None,
    ) -> str | None:
        """Plan once, retaining every shared read until the command finishes."""
        uid = command.entry_id
        generation = self._write_generation()
        recipe = (
            self._entries[uid].recipe
            if registration is None and planned is None
            else None
        )
        if (
            planned is None
            and command.submitted is None
            and command.mode == "refresh"
            and recipe is None
            and uid not in self._stale
        ):
            _check_cancelled(command.is_cancelled)
            return self.current_revision(uid)
        with ExitStack() as cleanup:
            # The plan can register more releases after an asynchronous step.
            # Transfer the stack itself, including callbacks registered later.
            resources = cleanup.enter_context(ExitStack())
            if planned is None:
                plan = self._plan(
                    Follow(uid),
                    recipe=None if uid in command.request.done else recipe,
                    mode=command.mode,
                    reloaded_uids=command.request.done,
                    additional=tuple(map(Follow, command.additional)),
                    submitted=command.submitted,
                    registration=registration,
                    resources=resources,
                )
                if command.mode == "reload":
                    actual = _ReloadScope()
                    self._collect_reload(
                        plan, actual, targets=(uid, *command.additional)
                    )
                    if command.request.approved is not None:
                        command.request.approved.require_covered(actual)
                if self._generation != generation:
                    self._check_current(plan)
            else:
                # A confirmation dialog or an earlier independent group can
                # change an input. Never substitute an unreviewed calculation.
                self._check_current(planned)
                plan = planned
                plan.steps = tuple(
                    (
                        key,
                        replace(
                            step,
                            observed=resources.enter_context(step.observed.pop_all()),
                        ),
                    )
                    if isinstance(step, CheckpointStep) and step.observed is not None
                    else (key, step)
                    for key, step in plan.steps
                )
            if plan.blocked:
                if any(self._entries[key].preview_unavailable for key in plan.blocked):
                    raise ValueError(_NO_TOOL_RESULT)
                raise ValueError("Enable refitting or run the calculation in the tool")
            if self._wait_for_worker(
                command, plan.observed, registering=registration is not None
            ):
                return None
            result = _Evaluation(sources=plan.sources, registration=registration)
            if reads := command.request.reads:
                used = set(plan.observed)
                if command.editor is not None:
                    used.update(command.editor.live_uids)
                for previous in {reads[key] for key in used if key in reads}:
                    result.files.include(previous)
                result.files.verify()
            if registration is not None:
                result.revisions = registration.revisions
            return self._advance(
                _PreparedUpdate(
                    command,
                    plan,
                    result,
                    self._evaluate_steps(plan, result, command.is_cancelled),
                    cleanup.pop_all(),
                    observations.pop_all() if observations is not None else None,
                )
            )

    def _advance(self, pending: _PreparedUpdate) -> str | None:
        """Resume the ordered evaluation. Only a complete group can be installed."""
        command, plan, result = pending.command, pending.plan, pending.result
        uid = command.entry_id
        destination = uid
        forks: tuple[str, ...] = ()
        paused = False

        def check_current() -> None:
            _check_cancelled(command.is_cancelled)
            if not pending.inputs_current(self):
                raise _SupersededEvaluation("The inputs changed during the update.")
            for target in forks:
                self._check_new_entry(target)

        try:
            check_current()
            for work in pending.steps:
                if command.choose_destination is not None and pending.reviewed is None:
                    # Offer the changed scan before a group of long refits.
                    # Mixed selections need one decision for all of their results.
                    pending.reviewed = frozenset()
                    if plan.all_wait_for_workers((uid, *command.also_open)):
                        targets = self._reload_targets(
                            command, result, pending.reviewed
                        )
                        if targets:
                            check_current()
                            break
                        pending.reviewed = frozenset(result.entries)
                check_current()
                if not self._start_tool(work, pending):
                    paused = True
                    return None
            else:
                # Resampling can change a result grid even on a compatible scan.
                targets = self._reload_targets(
                    command, result, pending.reviewed or frozenset()
                )
                check_current()
            if targets:
                result.fork(targets, self._revisions)
                forks = tuple(result.entries)
                destination = targets.get(uid, forks[0])

            if result.entries or (command.editor is not None and result.revisions):
                self._publish(
                    result,
                    targets=forks,
                    reader=uid if command.editor is not None and not forks else None,
                    historical={uid}
                    if command.submitted is not None
                    and (accepted := result.entries[uid].calculation) is not None
                    and self._tool_inputs_changed(accepted.entry.tracked_inputs)
                    else set(),
                    check_current=check_current,
                    on_commit=pending.committed,
                )
        except Exception:
            self._check_current(plan)
            raise
        finally:
            if not paused:
                pending.close()

        if command.editor is not None:
            if forks:
                raise CancelledError
            applied = self._apply_editor(pending)
            self._resume_waiting(pending.waiting)
            return uid if applied else None
        self._resume_waiting(pending.waiting)
        return self.current_revision(destination)

    def _post_waiting(self, waiting: Mapping[str, _Update]) -> None:
        if not waiting:
            return
        self._post(lambda: self._resume_waiting(waiting))

    def _resume_waiting(self, waiting: Mapping[str, _Update]) -> None:
        for target, command in waiting.items():
            if target in command.request.done:
                continue
            if command.editor is not None:
                self._refresh_editor(command)
                continue
            if command.confirm is not None:
                if self.needs_capture(target):
                    self.request_reloads(
                        (target, *command.additional),
                        request=command.request,
                        confirm=command.confirm,
                    )
                continue
            if target not in self._entries or (
                command.automatic and not self._entries[target].auto
            ):
                continue
            if target in self._stale or command.mode == "reload":
                self._run_request(command)

    def _run_request(self, command: _Update, plan: _Plan | None = None) -> bool | None:
        try:
            return True if self._run(command, planned=plan) is not None else None
        except CancelledError:
            return False
        except Exception as exc:
            self._report_failure(command, exc)
            return False

    def _report_failure(
        self, command: _Update, exc: Exception, waiting: Iterable[_Update] = ()
    ) -> None:
        if isinstance(exc, (CancelledError, _SupersededEvaluation)):
            return
        if command.automatic:
            self._set_auto_error(command.entry_id, failure_message(exc))
            if all(
                other.automatic
                or (other.is_cancelled is not None and other.is_cancelled())
                for other in waiting
            ):
                return
        if self._update_failed is not None:
            self._update_failed(exc)
        else:
            raise exc

    @staticmethod
    def _reload_targets(
        command: _Update, result: _Evaluation, reviewed: frozenset[str]
    ) -> Mapping[str, str]:
        choose = command.choose_destination
        if choose is None:
            return {}
        available = {
            uid: value.value(displayed=True)[1]
            for uid, value in result.entries.items()
            if value.calculation is None
        }
        views = {
            key: readonly_data(data)
            for key, data in available.items()
            if key not in reviewed
        }
        if not views:
            return {}
        requested = tuple(
            uid for uid in (command.entry_id, *command.also_open) if uid in available
        ) or tuple(views)
        targets = choose(views, requested)
        if targets is None:
            raise CancelledError("The reloaded data was not published")
        if targets == "replace":
            return {}
        if targets.keys() != set(requested) or len(set(targets.values())) != len(
            requested
        ):
            raise ValueError("Each requested result needs its own destination")
        return targets

    def _approval(
        self,
        entries: tuple[CodeTrustEntry, ...],
        approvals: list[CodeTrustEntry] | None = None,
    ) -> object | None:
        if not entries:
            return None
        from erlab._code_trust import execution_capability_allows

        if self._authorize is None:
            raise PermissionError("The calculation requires approval")
        capability = self._authorize(entries)
        if not execution_capability_allows(capability, entries):
            raise CancelledError("The calculation requires approval")
        if approvals is not None:
            approvals.extend(entries)
        return capability

    def _tool_calculation_steps(
        self, step: _ToolStep, applied: Application | None
    ) -> tuple[ToolProvenanceOperation, ...] | None:
        entry = step.entry
        operations = step.operations
        if (
            step.operations is None
            and applied is not None
            and entry.recalculate
            and not entry.preview_unavailable
        ):
            _, setup = self._tool_setup(applied, entry.tracked_inputs)
            operations = (*setup, applied.operation)
        return operations

    def _evaluate_tool(
        self, uid: str, step: _ToolStep, evaluation: _Evaluation
    ) -> Iterator[_Work]:
        """Resolve the recorded operands and stage the completed result."""
        entry = step.entry
        applied = self.tool_application(uid)
        sources = iter(step.inputs)
        inputs = []
        data = {}
        for item in entry.tracked_inputs:
            if not item.target:
                binding = next(sources)
                key, raw = evaluation.values[binding]
                # The calculation may use a selection. Keep its exact raw operand
                # until we know which editors will receive the new result.
                evaluation.values[Pin(key)] = key, raw
                item = self._resolved_operand(item, binding, key)
                data[item.name] = self.read_operand(
                    item, raw, approvals=evaluation.approvals
                )
            inputs.append(item)
        operations = self._tool_calculation_steps(step, applied)
        calculation = None
        if operations:
            operands = tool_operands(inputs, operations[-1].input_slots())
            data = {slot: data[item.name] for slot, item in operands.items()}
            setup = operations[-1].preview_setup(data["data"], operations[:-1])
            calculation = Calculation(
                data,
                (*setup, operations[-1]),
                code_owner=None if applied is None else applied.code_owner,
            )
            if step.operations is not None and applied is not None:
                calculation = calculation.edited(
                    applied,
                    self._revisions[entry.revision_id].parts,
                    lambda: self.tool_report(uid),
                )
        request = ToolRequest(uid, tuple(inputs))
        work = _Work(request, calculation, step.completed)
        yield work
        self._accept_step(work, evaluation, data, step)

    def _start_tool(self, task: _Work, pending: _PreparedUpdate) -> bool:
        """Dispatch one graph calculation. The host only controls scheduling."""
        request = task.request
        uid = request.entry_id
        previous = self._running.get(uid)
        if previous is not None:
            if previous.pending is not pending or previous.request._inputs:
                raise _SupersededEvaluation(
                    "A newer calculation started during the update"
                )
            # Consecutive steps without an editor use the same requesting window.
            self._release_worker(previous)
        job = self._running[uid] = _ToolRun(request, pending)
        # A fit already staged for this group still owns its editor. Release all
        # of them together after the last worker, even when a later step fails.
        pending.resources.callback(self._release_worker, job)
        try:
            if task.calculation is None:
                return True
            # An operation can contain mutable options. Callers cannot modify
            # the instructions the graph will record, even through a worker.
            work = replace(
                task.calculation, operations=copy.deepcopy(task.calculation.operations)
            )
            capability = self._approval(work.code_entries, pending.result.approvals)
            self._check_tool_target(uid, request)
            if isinstance(task.completed, CompletedCalculation):
                task.future.set_result(task.completed.accept(work))
                return True
            if task.completed is not None:
                work = task.completed.bind(work)
            calculate = functools.partial(
                work.run, authorization=capability, routine_source=self._routine_source
            )
            if (
                self._schedule_tool is None
                or work.synchronous
                or uid not in self._entries
            ):
                task.future.set_result(
                    calculate(pending.command.is_cancelled or job.cancel.is_set)
                )
                return True
            # The scheduler can run the computation and signal completion. It
            # has no interface for supplying a different result or operation.
            future = job.future = task.future
            cancelled = job.cancel.is_set
            # The scheduler can accidentally dispatch a callback twice.
            # Transfer ownership to the first invocation, even on failure.
            once = threading.Lock()

            def run() -> None:
                if not once.acquire(blocking=False) or cancelled():
                    return
                try:
                    future.set_result(calculate(cancelled))
                except Exception as exc:
                    future.set_exception(exc)

            job.finished = self._schedule_tool(request, run)
        except Exception:
            self.abort_tool(request)
            raise
        return False

    def pending_request(self, uid: str) -> ToolRequest | None:
        """Return the update that owns this calculation, if any."""
        job = self._running.get(uid)
        return job.request if job is not None else None

    def _accept_step(
        self,
        task: _Work,
        evaluation: _Evaluation,
        inputs: Mapping[str, xr.DataArray],
        step: _ToolStep,
    ) -> None:
        imported = step.imported
        request = task.request
        uid = request.entry_id
        self._check_tool_target(uid, request)
        staged = evaluation.revisions
        work = task.calculation
        result = None
        if imported is not None:
            key = uuid.uuid4().hex
            data = checkpoint_data(imported.data)
            source = self._stage_raw_input(key, data, staged)
            if imported.report is not None:
                source.report = self._capture_report(imported.report)
            outputs = []
            for name, array in imported.outputs.items():
                check_output_id(name)
                other = uuid.uuid4().hex
                self._stage_raw_input(other, checkpoint_data(array), staged)
                outputs.append((name, other))
            entry = replace(
                self._empty_tool_entry(uid, request.inputs),
                revision_id=key,
                source_revision_id=key,
                preview_unavailable=False,
                outputs=tuple(outputs),
                report_variables=()
                if imported.report is None
                else tuple(map(str, imported.report.data_vars)),
            )
            result = CalculationResult(
                data,
                secondary=tuple(
                    protected_data(typing.cast("xr.DataArray", staged[k].checkpoint))
                    for _, k in outputs
                ),
            )
        elif work is None:
            entry = self._empty_tool_entry(uid, request.inputs)
            key = entry.revision_id
            if key not in staged:
                staged[key] = self._revisions[key]
            if key in self._displayed:
                data = self._displayed[key].data
            else:
                data = evaluation.values[Pin(key)][1]
        else:
            result = task.future.result()
            entry, data = self._stage_tool_result(staged, request, work, result)
        entry = replace(entry, auto=step.entry.auto, recalculate=step.entry.recalculate)
        if result is not None:
            for name, key in entry.outputs:
                evaluation.values[Follow(uid, output_id=name)] = (
                    key,
                    typing.cast("xr.DataArray", staged[key].checkpoint),
                )
        key = entry.revision_id
        value = key, data
        stored = staged[key]
        evaluation.values[Follow(uid)] = value
        producer = stored.record.producer
        application = (
            producer
            if result is not None and isinstance(producer, Application)
            else None
        )
        report = stored.report if result is not None else None
        if callable(report):
            raise TypeError("A worker must return its complete report")
        evaluation.entries[uid] = _EntryResult(
            value,
            value,
            calculation=EvaluatedCalculation(
                {k: protected_data(v) for k, v in inputs.items()},
                copy.deepcopy(entry),
                copy.deepcopy(application),
                None
                if result is None
                else replace(
                    result,
                    data=protected_data(value[1]),
                    report=None if report is None else self._capture_report(report),
                    parts=(),
                ),
                inputs_changed=any(
                    old.revision_id != new.revision_id
                    for old, new in zip(
                        step.entry.tracked_inputs, request.inputs, strict=True
                    )
                ),
                steps=copy.deepcopy(work.operations) if work else (),
            ),
        )
        if application is not None:
            # A correction can use its own reference as a second input.
            primary = next(item for item in entry.tracked_inputs if item.primary)
            if primary.views:
                source = application.operands[0][1]
                evaluation.values[Pin(source)] = source, inputs["data"]

    def finish_worker(self, request: ToolRequest) -> None:
        """Continue the original command on its owner thread, once per request."""
        self.dispatch(lambda: self._finish_worker(request))

    def _finish_worker(self, request: ToolRequest) -> None:
        self._write_generation()
        job = self._running.get(request.entry_id)
        if job is None or job.request is not request or job.future is None:
            return
        if not self.request_current(request):
            self.abort_tool(request)
            return
        if not job.future.done():
            raise RuntimeError("The calculation has not finished")
        try:
            job.future = None
            self._advance(job.pending)
        except Exception as exc:
            self._cancel_update(job.pending)
            self._report_failure(job.pending.command, exc, job.pending.waiting.values())

    def _stage_programs(
        self,
        result: _Evaluation,
        undo: ExitStack,
        views: ExitStack,
    ) -> None:
        store = self.checkpoints
        for key, program in result.programs.items():
            program.publish(views)
            if store is None:
                continue
            if program.staged is not None:
                store.merge(program.staged)
                for revision in program.staged.revision_ids:
                    undo.callback(store.discard_unpublished, revision)
            stored = result.revisions[key]
            data = stored.checkpoint
            if data is None or callable(data):
                raise ValueError("Missing staged program result")
            store.add(
                spec=program.spec,
                revision_id=key,
                graph_owned=True,
                source_owner_uid=program.owner,
                program_id=(
                    stored.producer_id
                    if program.spec is not None and program.spec.kind == "script"
                    else None
                ),
            )
            undo.callback(store.discard_unpublished, key)
            store.attach_checkpoint(key, data)

    def _publish(
        self,
        result: _Evaluation,
        *,
        check_current: Callable[[], None],
        targets: Collection[str] = (),
        reader: str | None = None,
        historical: Collection[str] = (),
        checkpoints: Sequence[CapturedCheckpoint] = (),
        install_peers: AbstractContextManager[Installation] | None = None,
        snapshots: tuple[str, ...] = (),
        auto: Mapping[str, bool] | None = None,
        on_commit: Callable[[], None] | None = None,
    ) -> None:
        def validate() -> None:
            for program in result.programs.values():
                program.check()
            if result.approvals:
                self._approval(tuple(result.approvals))
            check_current()
            result.files.verify()

        validate()
        update = result.registration or _Publication(self, result.revisions)
        for target, value in result.entries.items():
            old = self._entries.get(target)
            # Registration exposes an existing tool and its saved result. Its
            # readers already have an identity, even before the first array.
            if result.registration is not None and (
                target in self._declared or self.has_followers(target)
            ):
                continue
            if (
                value.calculation is not None
                or old is None
                or old.source_revision_id != value.source[0]
            ):
                update.source_changes.add(target)
            elif old.revision_id != value.displayed[0]:
                update.display_changes.add(target)

        with ExitStack() as views:
            undo = (
                views.enter_context(ExitStack()) if result.programs or reader else None
            )
            published: set[str] = set()
            installed = []
            for target, value in result.entries.items():
                if value.calculation is not None:
                    for item in value.calculation.entry.tracked_inputs:
                        key = item.revision_id
                        if not item.target and key in result.revisions:
                            update._visible(key, result.values[Pin(key)][1])
                    update.bind(
                        value.calculation.entry, value.source[1], value.source[1]
                    )
                    if value.calculation.application is not None:
                        self._bind_tool_views(update, target)
            for uid, evaluated in result.entries.items():
                if uid in historical:
                    continue
                if result.registration is not None or uid in result.retained_recipes:
                    update.recheck.add(uid)
                else:
                    update.accept(uid, evaluated.selection)
            for target, value in result.entries.items():
                if value.calculation is not None:
                    continue
                revision_id, data = value.displayed
                source_id, source_data = value.source
                old = self._entries.get(target)
                effective = result.entry_recipe(target)
                enabled = old.auto if old is not None else False
                if auto is not None:
                    enabled = auto.get(target, enabled)
                if old is None:
                    entry = ImageToolEntry(
                        target,
                        revision_id,
                        effective,
                        enabled,
                        source_id,
                    )
                else:
                    entry = replace(
                        old,
                        revision_id=revision_id,
                        tracked_inputs=old.tracked_inputs if effective is None else (),
                        source_revision_id=source_id,
                        recipe=effective,
                        auto=enabled,
                    )
                update.bind(entry, source_data, data)

            for checkpoint in checkpoints:
                uid = checkpoint.entry_id
                if uid in update.entries:
                    raise ValueError("Each installed checkpoint needs a distinct entry")
                if (value := self._bind_checkpoint(checkpoint, update)) is not None:
                    result.entries[uid] = value
                    update.source_changes.add(uid)
            update.source_changes.update(snapshots)
            generation = self._generation
            update.prepare()
            # Two selected rows can read different roles of the same parent.
            # Compare their actual operands once all proposed entries are bound.
            update.stale.update(historical)
            for uid in targets:
                if uid not in historical:
                    update.recheck.add(uid)
                if not update.entries[uid].preview_unavailable:
                    update.auto.add(uid)
            # Filters and checkpoint reads can run application code. Check the
            # complete proposal before handing any window to the installer.
            check_current()
            if install_peers is not None:
                installed.append(views.enter_context(install_peers))
                check_current()
            if undo is not None:
                self._stage_programs(result, undo, views)
            if self._install is not None and result.entries:
                published = {
                    key
                    for value in result.entries.values()
                    for key in (value.source[0], value.displayed[0])
                }
                updates = tuple(
                    value.for_host(
                        target,
                        result.revisions,
                        published,
                        source_changed=target in update.source_changes,
                        reader=update.declarations.get(
                            target, self._declared.get(target)
                        ),
                        previous=result.previous,
                        programs=result.programs,
                    )
                    for target, value in result.entries.items()
                )
                installed.insert(0, views.enter_context(self._install(updates)))
                check_current()

            # A held branch can finish without a window to install its metadata.
            # Open windows and their intermediate steps already own theirs.
            if reader is not None and undo is not None and self.checkpoints is not None:
                store = self.checkpoints
                for key, old_key in result.previous.items():
                    if key not in published and key not in result.programs:
                        store.add(
                            revision_id=key,
                            source_owner_uid=store.owner(old_key) or reader,
                            graph_owned=True,
                            output_alias=store.output_name(old_key),
                            input_labels=store.input_labels(old_key),
                        )
                        undo.callback(store.discard_unpublished, key)
            # An earlier script can read a new value from this same publication.
            # Bind the visible windows first so the script retains that value.
            for key in result.previous:
                if (
                    stored := result.revisions.get(key)
                ) is not None and stored.links is not None:
                    for _, source, used, _ in stored.links:
                        if isinstance(source, EarlierStep) and used in result.revisions:
                            update._visible(used, result.values[Pin(used)][1])
                    update.retain_checkpoint(stored)
            reviews = [view.review for view in installed if view.review is not None]
            if reviews:
                validate()
                with update.review_history():
                    for review in reviews:
                        review()
            # Review can revoke approval or cancel the request. Check against
            # the original graph while all host changes are still reversible.
            validate()
            if self._generation != generation:
                # A new reader can complete a cycle through a proposed input.
                update.check_bindings()
            if undo is not None:
                for program in result.programs.values():
                    if program.observed is not None:
                        program.observed.pop_all()
                undo.pop_all()
        update.commit(
            on_commit,
            *(view.bind for view in installed),
            *(view.after_commit for view in installed),
        )
        if self.checkpoints is not None:
            for key in result.programs:
                self.on_release(key, self.checkpoints.release_graph_result)
            if reader is not None:
                for key in result.previous.keys() - published - result.programs.keys():
                    self.on_release(key, self.checkpoints.release_graph_result)

    def _restore_edit_bindings(
        self,
        entry_id: str,
        result: _Evaluation,
        edits: dict[EarlierStep, _EditedCalculation],
    ) -> bool:
        """Bind each rebuilt step to the inputs it should use on the next Refresh."""
        historical = False
        rebuilt: set[str] = set()
        for edited, edit in edits.items():
            key = (
                result.entries[entry_id].source[0]
                if edited == EarlierStep(self.source_revision(entry_id))
                else result.values[edited][0]
            )
            stored = result.revisions[key]
            original = edit.original_id or edited.revision_id
            result.previous[key] = original
            rebuilt.add(key)
            if isinstance(edit.next, FileLoad):
                stored.recipe = edit.next
                continue
            applied = typing.cast("Application", stored.record.producer)
            used = applied.revisions_by_slot()
            inputs = tuple(
                (
                    slot,
                    EarlierStep(used[slot]) if used.get(slot) in rebuilt else binding,
                )
                for slot, binding in edit.next._captured.inputs
            )
            stored.recipe = edit.next._with_inputs(inputs)
            parents = set(used.values()) | self._recipe_revisions(stored.recipe)
            stored.parents = tuple(
                result.revisions.get(parent) or self._revisions[parent]
                for parent in parents
            )
            historical |= self._pending_application_changed(stored.recipe, applied)
        return historical

    def _closed_file_branch(
        self, root: str, known: Collection[str] = ()
    ) -> dict[str, tuple[str, ...]] | None:
        """Find the recorded steps of a branch that leads only to closed files."""
        branch: dict[str, tuple[str, ...]] = {}
        pending = [root]
        while pending:
            key = pending.pop()
            if key in branch or key in known:
                continue
            stored = self._revisions.get(key)
            if stored is None:
                return None
            producer = stored.record.producer
            if isinstance(producer, FileLoad):
                branch[key] = ()
                continue
            recipe = stored.recipe
            if isinstance(producer, Application) and isinstance(recipe, Recipe):
                bindings = tuple(source for _, source in recipe._captured.inputs)
                parents = tuple(node for _, node in producer.operands)
            elif stored.links is not None and not stored.has_unbound_inputs:
                bindings = tuple(link.source for link in stored.links)
                parents = tuple(
                    link.revision_id
                    for link in stored.links
                    if link.revision_id is not None
                )
                if len(parents) != len(bindings):
                    return None
            else:
                return None
            if any(
                isinstance(source, Pin)
                or (isinstance(source, Follow) and source.entry_id in self._entries)
                for source in bindings
            ):
                return None
            # Closing the last follower can release the window IDs of its inputs.
            # Both kinds of calculation retain the revisions they actually used.
            branch[key] = parents
            pending.extend(parents)
        return branch

    def retained_input(
        self, source: Follow | EarlierStep, *, reload: bool
    ) -> Pin | EarlierStep | None:
        """Use a closed window's last value or run an earlier calculation."""
        if isinstance(source, Follow):
            if source.entry_id not in self._closed:
                return None
            key = self._bound_revision(source)
            if not reload or self._closed_file_branch(key) is None:
                return Pin(key)
            return EarlierStep(key)
        key = source.revision_id
        stored = self._revisions.get(key)
        if stored is None or not stored.replayable:
            return None
        if not reload and self._closed_file_branch(key) is not None:
            return Pin(key)
        return source

    def _apply_editor(self, pending: _PreparedUpdate) -> bool:
        """Supply one evaluated set of values, even after a native worker pause."""
        from erlab._provenance._execution import reader_resolver, resolve_script_inputs

        command, result = pending.command, pending.result
        uid, batch = command.entry_id, command.editor
        store, host = self.checkpoints, self._resources
        if store is None or host is None or batch is None or self.has_calculation(uid):
            raise ValueError("Expected a callback with declared inputs")
        if self.editor_inputs(uid) != batch.script_inputs:
            raise _SupersededEvaluation("The tool inputs changed during the update.")
        files = result.files
        revisions = store.stage()
        values, refreshed = resolve_script_inputs(
            batch.script_inputs,
            input_store=store,
            live_input_resolver=reader_resolver(
                store, target_node_uid=uid, plan=batch, staged=result.values
            ),
            files=files,
            routine_source=self._routine_source,
            extension_loader_executor=host.replay_loader,
            authorize=self._approval,
            allow_recorded=not command.automatic,
            _capture_input_revision=functools.partial(
                store.capture_rebuilt_input, revisions, source_owner_uid=uid
            ),
        )

        request = command.request

        @contextmanager
        def publish(current: ProvenanceGraph | None) -> Iterator[None]:
            if current is None or current.checkpoints is None:
                raise CancelledError("The workspace changed during the update.")
            try:
                files.verify()
            except OSError as exc:
                self._report_failure(command, exc)
                raise CancelledError from exc
            current.checkpoints.merge(revisions)
            # A signal handler can run a modal dialog. Queue nested commands
            # until every reader can observe the accepted revision and token.
            with current._ordered_commands():
                yield
                request.pending.discard(uid)
                if not current.source_refresh_queued(uid, uid):
                    request.accept((uid,), files)
                    for waiting in current._pending_refreshes.get(uid, {}).values():
                        if (prior := waiting.request) is not request:
                            # A later gesture replaced this parent and any shared
                            # inputs it reread. Keep receipts for independent inputs.
                            prior.done.add(uid)
                            for key in prior.done.intersection(request.reads):
                                prior.reads[key] = request.reads[key]

        files.verify()
        # The callback now has these inputs. Only a later change needs Auto.
        self._auto_pending.pop(uid, None)
        request.pending.add(uid)
        for child in command.additional:
            self.queue_source_refresh(uid, child)
        if host.apply_editor_inputs(uid, values, refreshed, publish):
            return uid in request.done
        if host.editor_busy(uid):
            return False
        self.discard_source_refreshes((uid,), failed=True)
        raise CancelledError

    def _operand_plan(
        self,
        operands: Collection[Binding],
        reloaded_uids: set[str] | None,
        resources: ExitStack | None = None,
    ) -> tuple[_Plan, dict[Binding, Binding]]:
        """Resolve selected native operands for preview or execution."""
        reload = reloaded_uids is not None
        if not operands:
            return _Plan((), "reload" if reload else "refresh", ()), {}
        closed: dict[str, Binding] = {}
        selected: dict[Binding, Binding] = {}
        for source in operands:
            selected[source] = source
            if reload and isinstance(source, EarlierStep):
                key = source.revision_id
                if (branch := self._closed_file_branch(key, closed)) is not None:
                    self._recorded_branch(branch, closed)
                    selected[source] = closed[key]
        root, *others = selected.values()
        plan = self._plan(
            root,
            mode="reload" if reload else "refresh",
            reloaded_uids=reloaded_uids or (),
            additional=others,
            resources=resources,
            closed=closed,
        )
        return plan, selected

    def operand_reload_problem(
        self, operands: Collection[Binding], scope: _ReloadScope | None
    ) -> str | None:
        """Review the calculation's file reads while keeping valid memory inputs."""
        if scope is None:
            scope = _ReloadScope(self._resources)
        admitted = []
        for operand in operands:
            if (
                isinstance(operand, Follow)
                and (inputs := self.editor_inputs(operand.entry_id)) is not None
            ):
                self._editor_reload_path(operand.entry_id, inputs, scope)
                if scope.issue:
                    return scope.issue
            elif isinstance(operand, Follow) and operand.entry_id not in self:
                # Inspect unopened windows without materializing their arrays.
                uid = operand.entry_id
                branch = scope.branch()
                issue = self._initial_reload_problem(uid, branch)
                self._include_reload_input(uid, branch)
                scope.include(branch)
                scope.editors.update(branch.editors)
                if issue:
                    return issue
            else:
                admitted.append(operand)
        plan, _ = self._operand_plan(admitted, set())
        return self._reload_problem((), self._collect_reload(plan, scope), scope)

    def can_reload_closed(self, binding: Follow) -> bool:
        """Check whether Reload can rebuild this closed input from files."""
        return (
            binding.entry_id in self._closed
            and self._closed_file_branch(self._bound_revision(binding)) is not None
        )

    def _reload_binding(
        self,
        binding: Binding,
        closed: dict[str, Binding],
        applied_revision: str | None = None,
    ) -> Binding:
        if not isinstance(binding, Follow) or binding.entry_id in self._entries:
            return binding
        # A window can close before its first follower enters the graph.
        # In that case the program still identifies the scan it actually used.
        root = (
            self._bound_revision(binding)
            if binding.entry_id in self._closed
            else applied_revision
        )
        if root is None:
            return binding
        branch = self._closed_file_branch(root, closed)
        if branch is None:
            # Without a closed entry, use the exact value held by the reader.
            # Keep the Follow link for a later Reload after other inputs close.
            if binding.entry_id not in self._closed and root in self._revisions:
                return Pin(root)
            return binding

        self._recorded_branch(branch, closed)
        return closed[root]

    def _recorded_branch(
        self, branch: dict[str, tuple[str, ...]], closed: dict[str, Binding]
    ) -> None:
        # A duplicate can own the same revision and still follow a changed
        # input. Keep the closed calculation separate from that live recipe.
        for key in TopologicalSorter(branch).static_order():
            if key in closed:
                continue
            applied = self._revisions[key].record.producer
            if not isinstance(applied, Application):
                closed[key] = EarlierStep(key)
                continue
            inputs = tuple(
                (origin.slot, closed[node]) for origin, node in applied.operands
            )
            recorded = Recipe._from_snapshot(
                applied.operation,
                inputs,
                origins=_fixed_origins(applied.recipe_origins()),
                code_owner=applied.code_owner,
            )
            closed[key] = EarlierStep(key, PendingRecipe(recorded))

    def _checkpoint_step(
        self,
        binding: Follow | EarlierStep,
        mode: _Mode,
        resources: ExitStack | None,
        closed: dict[str, Binding],
    ) -> CheckpointStep | Recipe | None:
        """Resolve a script's inputs the same way before and after Replace."""
        if isinstance(binding, Follow):
            uid: str | None = binding.entry_id
            key = self.source_revision(binding.entry_id)
        else:
            uid, key = None, binding.revision_id
        stored = self._revisions[key]
        reload = mode == "reload"

        def select(source: Binding, used: str | None) -> Binding:
            if not reload:
                return source
            if uid is None and key in closed and used is not None:
                return closed[used]
            return self._reload_binding(source, closed, used)

        program = CheckpointProgram(
            uid,
            key,
            stored.producer_id,
            reload,
            tuple(
                (name, source, select(source, used))
                for name, source, used, _ in stored.links or ()
            ),
        )
        if reload and stored.session_file is not None:
            return CheckpointStep((), program, None, session_file=stored.session_file)
        return self._plan_checkpoint(program, resources)

    def _plan_checkpoint(
        self, program: CheckpointProgram, resources: ExitStack | None
    ) -> CheckpointStep | Recipe | None:
        """Only an admitted program or a declared selection can be repeated."""
        uid = program.entry_id
        selection = None if uid is None else self.declared_selection(uid)
        host = self._resources
        if uid is not None and selection is not None:
            source = selection.source
            if source.output_id is not None:
                if resources is None or host is None:
                    return None
                operations = host.output_operations(source.entry_id, source.output_id)
                if operations is not None:
                    return self.plan_tool_output(
                        uid,
                        self.tool_output(source.entry_id, source.output_id),
                        operations,
                        resources,
                    )
                return CheckpointStep((), program, None, self.selection_input(source))
            spec = selection.selection_spec()
            inputs: tuple[tuple[str | None, Binding], ...] = ((None, source),)
        else:
            if self.checkpoints is None:
                return None
            recorded = self.checkpoints.get(program.revision_id)
            spec = None if recorded is None else recorded.provenance_spec
            if spec is None or not (
                (spec.kind == "script" and spec.replay_inputs)
                or (
                    program.reload
                    and (
                        spec.file_load_source is not None or spec._recording is not None
                    )
                )
            ):
                return None
            inputs = tuple(
                (name, selected)
                for name, _, selected in program.inputs
                if not isinstance(selected, Follow)
                or self.has_source(selected.entry_id)
                or (
                    self._snapshot_token is not None
                    and self._snapshot_token(selected.entry_id, selected.role)
                    is not None
                )
            )
        observed = None
        for _, binding in inputs:
            if isinstance(binding, Follow) and not self.has_source(binding.entry_id):
                if resources is None or host is None:
                    return None
                if observed is None:
                    observed = resources.enter_context(ExitStack())
                host.observe_input(binding.entry_id, observed)
        return CheckpointStep(inputs, program, spec, selection, observed=observed)

    def _callback_input(self, uid: str, parent: str, output: str) -> Follow:
        selected = self.declared_selection(uid)
        if (
            selected is None
            or selected.source.entry_id != parent
            or selected.source.output_id != output
            or self.has_recipe(uid)
        ):
            raise ValueError(
                "This window no longer follows the selected callback output."
            )
        return selected.source

    def publish_callback(
        self,
        uid: str,
        parent: str,
        output: str,
        data: xr.DataArray,
        spec: ToolProvenanceSpec | None,
    ) -> None:
        """Accept a result supplied by an extension for its declared output."""
        source = self._callback_input(uid, parent, output)
        key = self.source_revision(uid)
        program = CheckpointProgram(uid, key, self.producer_id(key), False, ())
        step = CheckpointStep(
            (), program, None, self.selection_input(source), (data, spec)
        )
        self._run(_Update(uid, "refresh", submitted=step))

    def _plan_input(
        self,
        binding: Binding,
        *,
        mode: _Mode,
        reloaded_uids: Collection[str],
        resources: ExitStack | None,
        closed: dict[str, Binding],
    ) -> _Action:
        if isinstance(binding, Follow):
            if binding.view_id is not None:
                # All views observe the same accepted result during one update.
                return Follow(binding.entry_id)
            entry = self._entries.get(binding.entry_id)
            if (
                entry is not None
                and entry.recipe is not None
                and mode in ("refresh", "reload")
                and (mode == "reload" or isinstance(entry.recipe, Recipe))
                and (
                    binding.entry_id in self._stale
                    or (mode == "reload" and binding.entry_id not in reloaded_uids)
                )
            ):
                if mode == "reload" and binding.entry_id not in self._stale:
                    # Only the acquisition can replace a corrected memory frame.
                    raw, corrections = self.frame_input(binding.entry_id)
                    if corrections and not self._revisions[raw].replayable:
                        return Pin(self._bound_revision(binding))
                # Refresh the window once, even if other slots use its display.
                if binding.role == "source":
                    return Follow(binding.entry_id)
                return entry.recipe
            return Pin(self._bound_revision(binding))
        if isinstance(binding, EarlierStep):
            if mode != "displayed":
                earlier = self._earlier_recipe(binding)
                if earlier is not None:
                    return earlier
                # Refresh uses the last scan. Only Reload needs to run a
                # program that reads its inputs entirely from files.
                if mode != "reload" and not self._revisions[binding.revision_id].links:
                    return Pin(binding.revision_id)
                step = self._checkpoint_step(binding, mode, resources, closed)
                if step is not None:
                    return step
                raise ValueError("The recorded calculation is no longer available.")
            return Pin(binding.revision_id)

        data = self._checkpoint_payload(binding.revision_id)
        if data is not None:
            return binding.revision_id, data
        record = self._revisions[binding.revision_id].record
        producer = record.producer
        if isinstance(producer, FileLoad) and record.backing is not None:
            # A standalone file contains its result, not copies of all scans.
            def recorded_scan() -> xr.DataArray:
                return self._read_scan(producer, record.backing, accepted=record)[0]

            return binding.revision_id, recorded_scan
        if isinstance(producer, Application):
            return producer
        raise ValueError(
            f"The standalone result did not include input {binding.revision_id!r}."
        )

    def _plan(
        self,
        root: Binding,
        *,
        recipe: Recipe | FileLoad | None = None,
        intermediates: Mapping[EarlierStep | Pin, Recipe | FileLoad | CheckpointStep]
        | None = None,
        mode: _Mode = "displayed",
        edits: dict[EarlierStep, _EditedCalculation] | None = None,
        reloaded_uids: Collection[str] = (),
        resources: ExitStack | None = None,
        additional: Sequence[Binding] = (),
        submitted: _ToolStep | CheckpointStep | None = None,
        registration: _Publication | None = None,
        closed: dict[str, Binding] | None = None,
    ) -> _Plan:
        plan: dict[Binding, _Action] = {}
        producers: dict[
            tuple[str, bool, FileVersion | None], list[Follow | EarlierStep]
        ] = {}
        producer_ids: dict[Binding, str] = {}
        dependencies: dict[Binding, tuple[Binding, ...]] = {}
        sources: dict[str, _StoredRevision] = {}
        observed: dict[str, tuple[ImageToolEntry | None, _Stale | None]] = {}
        temporary = (
            {ref.revision_id for ref in intermediates} if intermediates else set()
        )
        if recipe is not None:
            # Pending edits can pin inputs that Replace does not evaluate.
            sources.update(
                (node, self._revisions[node])
                for node in self._recipe_revisions(recipe)
                if node not in temporary
            )
        images: set[Binding] = set()
        recorded_files: dict[Binding, FileVersion] = {}
        computed: set[Binding] = set()
        requested: dict[Binding, _Action] = {root: recipe} if recipe is not None else {}
        if intermediates:
            requested.update(intermediates.items())
        if isinstance(submitted, CheckpointStep):
            requested[root] = submitted
        elif submitted is not None:
            if not isinstance(root, Follow):
                raise TypeError("Only a live calculation accepts edits")
            entry = (self._entries if registration is None else registration.entries)[
                root.entry_id
            ]
            items = entry.tracked_inputs
            if registration is not None:
                for key, stored in registration.revisions.items():
                    if stored.checkpoint is None:
                        raise ValueError("Missing initial tool input")
                    sources[key] = stored
                    requested[Pin(key)] = key, stored.checkpoint
            # A user may intentionally work on a stale selection. Observe its
            # live sources to reject intervening writes, but do not read them.
            for item in items:
                if source := item.dependency:
                    key = source.entry_id
                    observed[key] = self._entries.get(key), self._stale.get(key)
            if tuple(item.revision_id for item in items) != tuple(
                item.revision_id for item in submitted.entry.tracked_inputs
            ):
                raise _SupersededEvaluation(
                    "The selected inputs changed while an edit was waiting"
                )
            if submitted.recalculate is not None:
                entry = replace(entry, recalculate=submitted.recalculate)
            requested[root] = replace(submitted, entry=entry)
        if closed is None:
            closed = {}
        checkpoints: dict[str, CheckpointStep | Recipe | _ToolStep | None] = {}
        if edits:
            requested.update((key, edit.recorded) for key, edit in edits.items())
        pending: list[Binding] = [*additional, root]
        while pending:
            binding = pending.pop()
            if binding in plan:
                continue
            if isinstance(binding, Follow):
                observed[binding.entry_id] = (
                    self._entries.get(binding.entry_id),
                    self._stale.get(binding.entry_id),
                )
            elif (
                binding.revision_id not in sources
                and binding.revision_id not in temporary
            ):
                sources[binding.revision_id] = self._revisions[binding.revision_id]
            step = (
                requested[binding]
                if binding in requested
                else self._plan_input(
                    binding,
                    mode=mode,
                    reloaded_uids=reloaded_uids,
                    resources=resources,
                    closed=closed,
                )
            )
            if (
                mode in ("refresh", "reload")
                and isinstance(binding, Follow)
                and binding.view_id is None
                and binding not in requested
                and (owner := self._entries.get(binding.entry_id)) is not None
                and owner.recipe is None
                and (
                    binding.entry_id in self._stale
                    or (mode == "reload" and binding.entry_id not in reloaded_uids)
                )
            ):
                uid = binding.entry_id
                if uid not in checkpoints:
                    if owner.tracked_inputs:
                        operands = [
                            item for item in owner.tracked_inputs if not item.target
                        ]
                        checkpoints[uid] = _ToolStep(
                            tuple(
                                self._reload_binding(item.source, closed)
                                if mode == "reload"
                                else item.source
                                for item in operands
                            ),
                            owner,
                        )
                    else:
                        checkpoints[uid] = self._checkpoint_step(
                            binding, mode, resources, closed
                        )
                checkpoint = checkpoints[uid]
                if checkpoint is not None:
                    step = (
                        Follow(uid)
                        if binding.role == "source" or binding.output_id is not None
                        else checkpoint
                    )
                elif resources is not None and uid in self._stale:
                    error = ValueError("Update the source of this result first.")
                    error.add_note(f"Stale input entry {uid!r}")
                    raise error
            if mode == "reload" and self._closed and isinstance(step, Recipe):
                inputs_for_reload = tuple(
                    (slot, self._reload_binding(source, closed))
                    for slot, source in step._captured.inputs
                )
                if inputs_for_reload != step._captured.inputs:
                    step = step._with_inputs(inputs_for_reload)
            if mode in ("refresh", "reapply") and isinstance(step, FileLoad):
                # Refresh can evaluate derived steps at the file version already loaded.
                revision = (
                    binding.revision_id
                    if isinstance(binding, EarlierStep)
                    else self._bound_revision(binding)
                )
                step = Pin(revision)
            if edits and isinstance(step, FileLoad):
                revision_id = (
                    self.source_revision(binding.entry_id)
                    if isinstance(binding, Follow)
                    else binding.revision_id
                )
                record = self._revisions[revision_id].record
                if (
                    isinstance(record.producer, FileLoad)
                    and step.source.path == record.producer.source.path
                ):
                    if record.backing is None:
                        raise ValueError(
                            "Reload the source to record its version before editing."
                        )
                    recorded_files[binding] = record.backing
            if isinstance(step, Recipe) and (
                isinstance(binding, Follow)
                or (
                    isinstance(binding, EarlierStep)
                    and binding.revision_id in sources
                    and sources[binding.revision_id].record.image_cast is not None
                )
            ):
                images.add(binding)
            if (
                mode != "displayed"
                and not isinstance(binding, Pin)
                and isinstance(step, Recipe | FileLoad)
            ):
                revision_id = (
                    self._entries[binding.entry_id].source_revision_id
                    if isinstance(binding, Follow)
                    else binding.revision_id
                )
                previous = self._revisions[revision_id]
                # Only a fresh file read can change an accepted storage choice.
                if mode != "reload" and previous.record.computed:
                    computed.add(binding)
                producer_id = previous.producer_id
                producer_ids[binding] = producer_id
                identity = producer_id, binding in images, recorded_files.get(binding)
                producers.setdefault(identity, []).append(binding)
            plan[binding] = step
            inputs = _step_inputs(step)
            dependencies[binding] = inputs
            pending.extend(inputs)

        shared: dict[Binding, tuple[Binding, ...]] = {}
        for bindings in producers.values():
            for outputs in _producer_outputs(bindings, plan):
                for key in outputs:
                    shared[key] = outputs
        # A direct input update may leave the tool without a result. A consumer
        # needs a completed run. Check the entire selection before starting work.
        blocked: dict[str, None] = {}
        if mode in ("refresh", "reload"):
            for inputs in dependencies.values():
                for source in inputs:
                    if not isinstance(source, Follow):
                        continue
                    owner = self._entries.get(source.entry_id)
                    if owner is None or not owner.tracked_inputs:
                        continue
                    action = plan[source]
                    if owner.preview_unavailable or (
                        isinstance(action, _ToolStep) and not owner.recalculate
                    ):
                        blocked[source.entry_id] = None
        steps = []
        for key in TopologicalSorter(dependencies).static_order():
            outputs = shared.get(key, (key,))
            if outputs:
                steps.append((outputs, plan[key]))
                if len(outputs) > 1:
                    for sibling in outputs:
                        shared[sibling] = ()
        return _Plan(
            (root, *additional),
            mode,
            tuple(steps),
            sources,
            observed,
            producer_ids,
            images,
            recorded_files,
            tuple(blocked),
            computed,
        )

    def _evaluate(
        self,
        plan: _Plan,
        *,
        is_cancelled: Callable[[], bool] | None = None,
        files: FileReads | None = None,
    ) -> _Evaluation:
        result = _Evaluation(
            sources=plan.sources, files=files if files is not None else FileReads()
        )
        for _ in self._evaluate_steps(plan, result, is_cancelled):
            raise ValueError("This operation needs a worker calculation")
        return result

    def _evaluate_steps(
        self,
        plan: _Plan,
        result: _Evaluation,
        is_cancelled: Callable[[], bool] | None,
    ) -> Iterator[_Work]:
        """Pause before a worker, then continue with its staged result."""
        layouts: dict[Binding, tuple[EarlierStep, bool]] = {}
        threshold = 0
        raw: set[Binding] = set()
        ready: set[Binding] = set()
        frames: set[Binding] = set()
        raw_frames: dict[Binding, EarlierStep] = {}
        eager: dict[str, tuple[str, xr.DataArray]] = {}
        if plan.mode == "reload":
            if plan.threshold is not None:
                threshold = plan.threshold
            elif self._resources is not None:
                threshold = self._resources.compute_threshold()
            if threshold:
                layouts, raw, ready = plan.frame_consumers()
            # Closed file selections can share a scan even when their recipes
            # are separate programs. Keep single-use scans out of the cache.
            paths = Counter(
                step.file_path
                for _, step in plan.steps
                if isinstance(step, CheckpointStep) and step.file_path is not None
            )
            for path, count in paths.items():
                if count > 1:
                    result.files.shared_scans.setdefault(path, {})
        program = plan.program
        shared_scan = plan.shared_scan
        selections: Mapping[Binding, int] = (
            Counter(source for source, _ in layouts.values()) if layouts else {}
        )
        remaining: Counter[Binding] = Counter()
        if plan.temporary:
            remaining.update(plan.requested)
            for _, action in plan.steps:
                remaining.update(_step_inputs(action))
        generation = self._generation
        for outputs, step in plan.steps:
            binding = outputs[0]
            # A layout can read a separate raw view of the same operand.
            inputs = _step_inputs(step) if plan.temporary else ()
            _check_cancelled(is_cancelled)
            if self._generation != generation:
                self._check_current(plan)
                generation = self._generation
            if isinstance(step, tuple):
                key, payload = step
                data = payload() if callable(payload) else payload
                backing = (
                    None if program is not None else plan.sources[key].record.backing
                )
                if (
                    backing is not None
                    and not isinstance(payload, CheckpointReader)
                    and has_deferred_variables(data)
                ):
                    result.files.record(backing)
                result.values[binding] = key, data
                del data
            elif isinstance(step, _PythonStep):
                result.values[binding] = (
                    typing.cast("Pin", binding).revision_id,
                    step.apply(result),
                )
            elif isinstance(step, Binding):
                if (
                    isinstance(binding, Follow)
                    and binding.output_id is not None
                    and isinstance(step, Follow)
                ):
                    # Named arrays are returned together by the primary calculation.
                    if binding not in result.values:
                        raise ValueError("Missing named calculation result")
                    continue
                if (
                    isinstance(binding, Follow)
                    and (entry := self._entries.get(binding.entry_id)) is not None
                    and entry.preview_unavailable
                ):
                    raise ValueError(_NO_TOOL_RESULT)
                if (
                    isinstance(binding, Follow)
                    and isinstance(step, Follow)
                    and step.entry_id in result.entries
                ):
                    result.values[binding] = result.entries[step.entry_id].value()
                else:
                    result.values[binding] = result.values[step]
                if program is not None:
                    value = result.values[binding][1]
                    result.values[binding] = (
                        typing.cast("Pin", binding).revision_id,
                        image_data(value)
                        if binding in plan.images
                        else value.copy(deep=False),
                    )
                    del value
            elif isinstance(step, _ToolStep):
                uid = typing.cast("Follow", binding).entry_id
                yield from self._evaluate_tool(uid, step, result)
                continue
            elif isinstance(step, CheckpointStep):
                if threshold and step.session_file is not None:
                    frames.update(outputs)
                self._evaluate_checkpoint(
                    result,
                    binding,
                    step,
                    threshold
                    if binding in frames and binding in ready and binding not in raw
                    else 0,
                )
                if not plan.temporary and (binding not in raw or binding not in ready):
                    continue
            elif isinstance(step, Application):
                revision_id = typing.cast("Pin", binding).revision_id
                values = {
                    node: result.values[Pin(node)][1] for _, node in step.operands
                }
                value = self._apply(
                    result,
                    step,
                    values,
                    parent_data=result.values[step.context][1]
                    if isinstance(step, _LegacyApplication)
                    else None,
                )
                if program is None:
                    value = plan.sources[revision_id].record.restore_image(value)
                result.values[binding] = revision_id, value
                del values, value
            else:
                primary, storage = layouts.get(binding, (None, False))
                if (
                    storage
                    and primary is not None
                    and primary in raw_frames
                    and isinstance(step, Recipe)
                ):
                    step = step._with_inputs((("data", raw_frames[primary]),))
                try:
                    yield from self._evaluate_step(
                        result,
                        outputs,
                        step,
                        plan.producer_ids.get(binding),
                        plan.mode,
                        owner=plan.root,
                        image=binding in plan.images,
                        compute=plan.computed,
                        recorded_file=plan.recorded_files.get(binding),
                    )
                except FileNotFoundError as exc:
                    if not isinstance(step, FileLoad):
                        raise
                    displayed = (
                        self._entries.get(plan.root.entry_id)
                        if isinstance(plan.root, Follow)
                        else None
                    )
                    raise MissingFileSource(step.source, displayed, exc) from exc
                if threshold:
                    if isinstance(step, FileLoad):
                        frames.update(outputs)
                    elif primary is not None and primary in frames:
                        accepted_call = result.revisions[
                            result.values[binding][0]
                        ].record.producer
                        if (
                            isinstance(accepted_call, Application)
                            and accepted_call.operation.frame_action() != "storage"
                        ):
                            frames.update(outputs)
            if binding in frames and not ready.isdisjoint(outputs):
                self._finish_frame(
                    result, outputs, raw, ready, raw_frames, threshold, eager
                )
            elif (
                binding in frames
                and binding not in raw
                and (shared_scan is not None or selections.get(binding, 0) > 1)
            ):
                import dask.array

                from erlab._provenance._files import _should_auto_compute
                from erlab._provenance._operations import QSelAggregationOperation

                # A single reduction block serves all selections. A direct file
                # slice can read less than a block, even for a contiguous array.
                key, value = result.values[binding]
                if (
                    isinstance(step, Recipe)
                    and isinstance(step._captured.operation, QSelAggregationOperation)
                    and _should_auto_compute(value, threshold)
                    and isinstance(signal := value.data, dask.array.Array)
                    and signal.npartitions == 1
                ):
                    saved = shared_scan[0].get(shared_scan[1]) if shared_scan else None
                    if saved is None:
                        value = value.copy(deep=False, data=signal.persist())
                        if shared_scan is not None:
                            cache, name = shared_scan
                            cache[name] = value
                    elif saved.data.name == signal.name:
                        value = value.copy(deep=False, data=saved.data)
                    result.values[binding] = key, value
                    shared_scan = None
            if plan.temporary:
                # A detached document retains its records, not every intermediate
                # scan. Accept named checkpoints before releasing their operands.
                if program is not None:
                    key, value = result.values[binding]
                    program.accept(key, value)
                    del value
                for parent in inputs:
                    remaining[parent] -= 1
                for ref in (*inputs, *outputs):
                    if remaining[ref]:
                        continue
                    raw_ref = raw_frames.pop(ref, None)
                    if raw_ref is not None:
                        result.values.pop(raw_ref, None)
                        result.revisions[raw_ref.revision_id].checkpoint = None
                        eager.pop(raw_ref.revision_id, None)
                    if ref in result.values:
                        released = result.values.pop(ref)[0]
                        eager.pop(released, None)
                        if released in result.revisions:
                            result.revisions[released].checkpoint = None
                continue
            for binding in outputs:
                if (
                    isinstance(binding, Follow)
                    and binding.role == "displayed"
                    and binding.tool_output_id is None
                    and not isinstance(step, Pin)
                ):
                    # Share the source calculation, then apply this window's own
                    # filter to the new axes before any displayed reader runs.
                    uid = binding.entry_id
                    accepted = result.values[binding]
                    result.entries[uid] = _EntryResult(accepted, accepted)
                    if plan.mode != "displayed" and self.source_revision(
                        uid
                    ) != self.current_revision(uid):
                        view = self.display_filter(uid)
                        if view is not None:
                            self._restore_history_display(result, uid, view)
                            result.values[binding] = result.entries[uid].value(
                                displayed=True
                            )

    def _finish_frame(
        self,
        result: _Evaluation,
        outputs: tuple[Binding, ...],
        raw: set[Binding],
        ready: set[Binding],
        raw_frames: dict[Binding, EarlierStep],
        threshold: int,
        eager: dict[str, tuple[str, xr.DataArray]],
    ) -> None:
        from erlab._provenance._files import _should_auto_compute

        # All outputs of a shared load refer to one read. Keep the raw
        # revision if a layout or an explicit chunk choice still needs it.
        split = not raw.isdisjoint(outputs)
        for target in outputs:
            key, value = result.values[target]
            if target in raw and target not in ready:
                continue
            if not _should_auto_compute(value, threshold):
                continue
            # An automatic view (including a dropped layout) still reads
            # the same pixels as its parent. Compute that scan only once.
            call = result.revisions[key].record.producer
            scan = (
                call.operands[0][1]
                if isinstance(call, Application) and call.is_source_view
                else key
            )
            if scan not in eager:
                data = protected_data(value.compute())
                if split:
                    source = EarlierStep(key)
                    view = self._program_view(source)
                    computed = self._stage_revision(
                        result,
                        view,
                        view._captured.application((("data", key),)),
                        computed=True,
                    )
                    if key in result.previous:
                        result.previous[computed] = result.previous[key]
                else:
                    stored = result.revisions[key]
                    stored.record = replace(stored.record, computed=True)
                    if stored.checkpoint is not None:
                        stored.checkpoint = data
                    computed = key
                eager[scan] = computed, data
            if target in raw:
                source = raw_frames[target] = EarlierStep(key)
                result.values[source] = key, value
            result.values[target] = eager[scan]

    def _read_scan(
        self,
        step: FileLoad,
        recorded_file: FileVersion | None,
        *,
        accepted: DataRevision | None = None,
    ) -> tuple[xr.DataArray, FileVersion | None, bool]:
        if self._read_file is None:
            raise ValueError(f"No file reader for {step.source.path!r}")
        if recorded_file is not None:
            recorded_file.verify()
        call = copy.deepcopy(step._captured.loader_call())
        loaded = self._read_file(step.source, call)
        array, backing = loaded if isinstance(loaded, tuple) else (loaded, None)
        if recorded_file is not None:
            if backing is not None and backing != recorded_file:
                array.close()
                raise OSError(
                    f"Recorded input {recorded_file.path!r} changed during edit."
                )
            backing = recorded_file
        prepared = (
            image_data(array, capture=True)
            if accepted is None
            else accepted.restore_image(array)
        )
        return (
            checkpoint_data(prepared, backing=backing),
            backing,
            prepared is not array,
        )

    def _read_program(
        self,
        result: _Evaluation,
        key: str,
        step: CheckpointStep,
        inputs: Mapping[Binding, tuple[str, xr.DataArray]],
    ) -> xr.DataArray:
        """Evaluate one external boundary against the same revisions as its peers."""
        from erlab._provenance._execution import (
            program_resolver,
            reload_provenance,
            replay_file_provenance,
            replay_program,
        )
        from erlab._provenance._model import compose_display_provenance

        host = self._resources
        store = self.checkpoints
        program = step.program
        uid = program.entry_id
        owner = (
            uid
            if uid is not None or store is None
            else store.owner(program.revision_id)
        )
        spec = step.spec
        authorize = functools.partial(self._approval, approvals=result.approvals)
        staged = None

        def unchanged() -> None:
            if step.snapshot is not None and uid is not None:
                source = step.snapshot.source
                if (
                    self.image_input(uid) != source
                    or self.selection_input(source) != step.snapshot
                ):
                    raise ValueError(
                        "The tool changed while reading its output. Try again."
                    )

        unchanged()
        with host.replay_sources() if host is not None else nullcontext() as capture:
            if step.session_file is not None:
                result.files.watch(str(step.session_file.path))
                data = step.session_file.read()
            elif step.snapshot is not None:
                supplied = step.supplied
                if supplied is None and host is not None and uid is not None:
                    supplied = host.read_output(uid)
                if supplied is None:
                    raise ValueError(
                        "Run the calculation in the tool before opening its result."
                    )
                data, spec = supplied
            elif spec is None:
                raise ValueError("The recorded calculation is no longer available.")
            elif step.selection is not None:
                parent, raw = inputs[step.selection.source]
                data = self.apply_selection(
                    spec,
                    editable_data(raw),
                    location=f"nodes/{uid}/source/provenance",
                    approvals=result.approvals,
                )
                spec = compose_display_provenance(
                    self._program_root(parent), spec, parent_data=raw
                )
            elif program.reload and (
                spec.kind == "file" or spec._recording is not None
            ):
                data, spec = reload_provenance(
                    spec,
                    0 if host is None else host.compute_threshold(),
                    files=result.files,
                    routine_source=self._routine_source,
                    extension_loader_executor=None
                    if host is None
                    else host.replay_loader,
                    authorize=authorize,
                )
            elif spec.kind == "file":
                data = replay_file_provenance(
                    spec,
                    files=result.files,
                    routine_source=self._routine_source,
                    extension_loader_executor=None
                    if host is None
                    else host.replay_loader,
                    authorize=authorize,
                )
            else:
                resolve = program_resolver(
                    self,
                    store,
                    {source: selected for _, source, selected in program.inputs},
                    inputs,
                    reload=program.reload,
                )

                replayed = replay_program(
                    spec,
                    store,
                    resolve,
                    uid=owner,
                    routine_source=self._routine_source,
                    host=host,
                    owner=program.producer_id,
                    authorize=authorize,
                    files=result.files,
                )
                data, spec, staged = (
                    replayed.data,
                    replayed.provenance_spec,
                    replayed.revisions,
                )
            data = checkpoint_data(data)

        def check() -> None:
            unchanged()
            if capture is not None:
                capture[0]()

        result.programs[key] = _ProgramResult(
            owner,
            spec,
            staged,
            check,
            capture[1] if capture is not None else lambda _: None,
            step.observed,
        )
        return data

    def _evaluate_checkpoint(
        self,
        result: _Evaluation,
        binding: Binding,
        step: CheckpointStep,
        threshold: int,
    ) -> None:
        """Stage the same program against the graph's selected input revisions."""
        key = binding.revision_id if isinstance(binding, Pin) else uuid.uuid4().hex
        inputs = {}
        for _, source in step.inputs:
            revision, value = result.values[source]
            inputs[source] = revision, readonly_data(value)
        raw = self._read_program(result, key, step, inputs)
        accepted = image_data(raw, capture=True)
        from erlab._provenance._files import _should_auto_compute

        computed = _should_auto_compute(accepted, threshold)
        revision_record = DataRevision(
            key, None, True, image_cast=accepted is not raw, computed=computed
        )
        data = protected_data(accepted.compute() if computed else accepted)
        if isinstance(binding, Pin):
            # Paste evaluates this detached input once, in the same plan as
            # its consumer. No previous window or revision exists to replace.
            parents = tuple(
                result.revisions.get(k) or result.sources[k] for k, _ in inputs.values()
            )
            result.revisions[key] = _StoredRevision(
                revision_record, key, None, data, parents
            )
            result.values[binding] = key, data
            return
        if isinstance(binding, Follow):
            previous = self._revisions[self.source_revision(binding.entry_id)]
        else:
            previous = result.sources[binding.revision_id]
        stored = result.revisions[key] = _StoredRevision(
            revision_record,
            previous.producer_id,
            None,
            data,
            (),
            session_file=step.session_file,
        )
        result.previous[key] = previous.record.revision_id
        if previous.links is not None:
            stored.has_unbound_inputs = previous.has_unbound_inputs
            # Keep an absent window's fallback unless this reload has
            # replaced it with the new revision of its recorded file.
            reloaded = {
                source.revision_id
                for _, source in step.inputs
                if isinstance(source, EarlierStep)
            }
            links = [
                link
                for link in previous.links
                if isinstance(link.source, Follow)
                and not self.has_source(link.source.entry_id)
                and link.revision_id not in reloaded
            ]
            for name, source in step.inputs:
                if name is None or isinstance(source, Pin):
                    continue
                used, value = inputs[source]
                if isinstance(source, EarlierStep):
                    # The program now owns the newly loaded file branch.
                    source = EarlierStep(used)
                    result.values[Pin(used)] = used, value
                links.append(CheckpointLink(name, source, used))
            stored.links = tuple(links)
        if isinstance(binding, EarlierStep):
            result.values[binding] = key, data
            return

        uid = binding.entry_id
        raw = key, data
        result.entries[uid] = _EntryResult(raw, raw)
        selection = step.snapshot
        for name, source in step.inputs:
            if name is None and isinstance(source, Follow):
                selected = self.declared_selection(uid)
                selection = replace(
                    selected
                    if selected is not None and selected.source == source
                    else DeclaredInput(source),
                    revision_id=inputs[source][0],
                    snapshot_token=None,
                )
        if selection is not None and (steps := self.checkpoint_steps(uid)):
            self._apply_unary_steps(result, uid, steps)
        view = self.display_filter(uid)
        self._restore_history_display(result, uid, view)
        evaluated = result.entries[uid]
        result.entries[uid] = replace(evaluated, selection=selection)
        result.values[binding] = evaluated.value(displayed=True)

    def _evaluate_step(
        self,
        result: _Evaluation,
        outputs: tuple[Binding, ...],
        step: Recipe | FileLoad,
        producer_id: str | None,
        mode: _Mode,
        *,
        owner: Binding,
        image: bool,
        compute: set[Binding],
        recorded_file: FileVersion | None = None,
    ) -> Iterator[_Work]:
        producer: Application | FileLoad
        backing = None
        image_cast = None
        if isinstance(step, FileLoad):
            result.files.watch(step.source.path)
            data, backing, image_cast = self._read_scan(step, recorded_file)
            if step._captured.computed or step._captured.cast_float64:
                step = FileLoad(step.source, step._captured.loader_call())
            producer = step
            if backing is not None:
                result.files.record(backing)
        else:
            primary = step._captured.inputs[0][1]
            operation = step._captured.operation
            if mode != "displayed" and operation.frame_action() == "storage":
                original, array = result.values[primary]
                compatible = self._frame_steps((operation,), array)
                if (
                    not compatible
                    and original in result.revisions
                    and isinstance(primary, EarlierStep)
                ):
                    # A sibling can still need the raw chunks. The dropped
                    # branch owns its own storage choice on this new image.
                    step = self._program_view(primary)
                elif compatible and compatible[0] is not operation:
                    step = Recipe._from_snapshot(
                        compatible[0],
                        step._captured.inputs,
                        origins=step._captured.origins,
                    )
            if (
                isinstance(primary, Follow)
                and primary.view_id is not None
                and (editor := result.entries.get(primary.entry_id)) is not None
                and editor.calculation is not None
            ):
                # A primary view follows its fit's *new* selected input. Separate
                # correction targets keep their own Follow or Pin unchanged.
                record = result.revisions[editor.source[0]].record
                if isinstance(record.producer, Application):
                    selected = Pin(record.producer.operands[0][1])
                    slots = {
                        slot
                        for item in editor.calculation.entry.tracked_inputs
                        if item.primary
                        for view, slot in item.views
                        if primary.view_id == view
                    }
                    if slots:
                        step = step._with_inputs(
                            tuple(
                                (slot, selected if slot in slots else source)
                                for slot, source in step._captured.inputs
                            )
                        )
            inputs = tuple(
                (slot, result.values[source][0])
                for slot, source in step._captured.inputs
            )
            producer = step._captured.application(inputs)
            if (
                mode in ("refresh", "reload")
                and isinstance(owner, Follow)
                and Calculation.needs_worker(producer.operation)
            ):
                # The editor may have closed. Only the recorded call and its
                # precise operands are needed to repeat an independent result.
                calculation = Calculation(
                    {
                        slot: result.values[source][1]
                        for slot, source in step._captured.inputs
                    },
                    (producer.operation,),
                    code_owner=producer.code_owner,
                )
                work = _Work(ToolRequest(owner.entry_id, ()), calculation)
                yield work
                data = work.future.result().data
            else:
                values = dict(
                    result.values[source] for _, source in step._captured.inputs
                )
                data = self._apply(result, producer, values)
            # The accepted earlier step supersedes its old revision. A pin
            # still names an explicit checkpoint and a Follow stays live.
            rebound = tuple(
                (
                    slot,
                    EarlierStep(used)
                    if isinstance(source, EarlierStep) and source.revision_id != used
                    else source,
                )
                for (slot, source), (_, used) in zip(
                    step._captured.inputs, inputs, strict=True
                )
            )
            if rebound != step._captured.inputs:
                step = step._with_inputs(rebound)
            if image:
                prepared = image_data(data, capture=True)
                image_cast = prepared is not data
                data = prepared
            data = protected_data(data)

        # The array is common. Revisions with different histories keep their
        # own correspondence to the previous step, including its input names.
        computed = None
        if not compute.isdisjoint(outputs):
            computed = protected_data(data.compute())
        staged: dict[tuple[str, bool], str] = {}
        for binding in outputs:
            if computed is not None and binding in compute:
                value, automatic = computed, True
            else:
                value, automatic = data, False
            previous = None
            if mode != "displayed":
                previous = (
                    self.source_revision(binding.entry_id)
                    if isinstance(binding, Follow)
                    else binding.revision_id
                )
                # Shared file readers have the same producer even if one
                # window previously computed its image and the other did not.
                identity = (
                    producer_id
                    if isinstance(step, FileLoad) and producer_id
                    else previous
                )
                if (identity, automatic) in staged:
                    result.values[binding] = staged[identity, automatic], value
                    continue
            revision_id = self._stage_revision(
                result,
                step,
                producer,
                producer_id=producer_id,
                computed=automatic,
                checkpoint=value if isinstance(step, FileLoad) else None,
                backing=backing,
                image_cast=image_cast,
            )
            if previous is not None:
                result.previous[revision_id] = previous
                staged[identity, automatic] = revision_id
            result.values[binding] = revision_id, value

    def _stage_revision(
        self,
        result: _Evaluation,
        step: Recipe | FileLoad,
        producer: Application | FileLoad,
        *,
        producer_id: str | None = None,
        checkpoint: xr.DataArray | None = None,
        backing: FileVersion | None = None,
        image_cast: bool | None = None,
        computed: bool = False,
    ) -> str:
        """Record one completed calculation and retain its exact and future inputs."""
        revision_id = uuid.uuid4().hex
        parent_ids = self._recipe_revisions(step)
        if isinstance(producer, Application):
            parent_ids.update(node for _, node in producer.operands)
        result.revisions[revision_id] = _StoredRevision(
            DataRevision(
                revision_id,
                producer,
                isinstance(step, FileLoad),
                backing,
                image_cast=image_cast,
                computed=computed,
            ),
            revision_id if producer_id is None else producer_id,
            step,
            checkpoint,
            tuple(
                result.revisions.get(node) or result.sources[node]
                for node in parent_ids
            ),
        )
        return revision_id
