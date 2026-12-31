"""Data records for the ImageTool provenance graph."""

from __future__ import annotations

import copy
import keyword
import typing
from dataclasses import dataclass, field, replace

import pydantic
import xarray as xr

from erlab._provenance._checkpoint import editable_data, image_data, readonly_data
from erlab._provenance._model import (
    DerivationEntry,
    ProvenanceHashableTuple,
    ScriptInputDataRole,
    ToolProvenanceOperation,
    parse_tool_provenance_operation,
)
from erlab._provenance._settings import ExecutionSettings
from erlab._provenance._trust import can_store_code, code_owner_id

if typing.TYPE_CHECKING:
    from collections.abc import Callable, Collection, Iterator, Mapping, Sequence
    from contextlib import AbstractContextManager
    from pathlib import Path

    from erlab._provenance._checkpoint import FileVersion
    from erlab._provenance._model import FileReplayCall, ScriptInput, ToolProvenanceSpec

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


_OptionalText: typing.TypeAlias = typing.Annotated[
    str | None, pydantic.Field(exclude_if=lambda text: text is None)
]


@dataclass(frozen=True, slots=True)
class Follow:
    """Follow the source, display or a named result of a tool."""

    entry_id: str
    role: typing.Annotated[
        ScriptInputDataRole, pydantic.Field(exclude_if=lambda role: role == "displayed")
    ] = "displayed"
    output_id: _OptionalText = None
    # A view of the primary result can have its own editable calculation.
    view_id: _OptionalText = None

    def __post_init__(self) -> None:
        check_id(self.entry_id)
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


@dataclass(frozen=True, slots=True)
class DeclaredInput:
    """A live input before the graph has a calculation for its reader."""

    source: Follow
    revision_id: _OptionalText = None
    snapshot_token: _OptionalText = None
    name: _OptionalText = None
    requires_live: typing.Annotated[
        bool, pydantic.Field(exclude_if=lambda required: not required)
    ] = False
    # A released ImageTool can supply the calculation before either array
    # is read. Keep the same operation types as a tool's selected input.
    selection: typing.Annotated[
        tuple[
            typing.Annotated[
                pydantic.SerializeAsAny[ToolProvenanceOperation],
                pydantic.BeforeValidator(parse_tool_provenance_operation),
            ],
            ...,
        ],
        pydantic.Field(exclude_if=lambda steps: not steps),
    ] = field(default=(), hash=False)
    source_kind: typing.Annotated[
        typing.Literal["full_data", "public_data", "selection"] | None,
        pydantic.Field(exclude_if=lambda kind: kind is None),
    ] = None

    def __post_init__(self) -> None:
        if self.selection or self.source_kind is not None:
            if (
                self.name is not None
                or self.source.tool_output_id is not None
                or self.source_kind is None
            ):
                raise ValueError("A selection needs one image input")
            validate_tool_selection(self.selection)
        if self.revision_id is not None:
            check_id(self.revision_id)

    def with_selection(self, spec: ToolProvenanceSpec | None) -> DeclaredInput:
        if spec is None:
            return self
        if spec.kind not in ("full_data", "public_data", "selection"):
            raise ValueError("A live image selection needs a single parent")
        return replace(
            self, selection=copy.deepcopy(spec.operations), source_kind=spec.kind
        )

    def selection_spec(self) -> ToolProvenanceSpec | None:
        """Describe this selection for the editor and code review."""
        from erlab._provenance._model import ToolProvenanceSpec

        if self.source_kind is None:
            return None
        return ToolProvenanceSpec(
            kind=self.source_kind, source_operations=copy.deepcopy(self.selection)
        )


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


def script_input_binding(item: ScriptInput) -> Follow | EarlierStep | None:
    """Identify the graph operand before resolving a nested program."""
    if item.follow_source:
        if item.node_uid:
            return Follow(item.node_uid, item.data_role)
        if item.producer_revision_id is not None:
            return EarlierStep(item.producer_revision_id)
    return None


def iter_script_input_bindings(
    script_inputs: Sequence[ScriptInput],
    *,
    resolved_input: Callable[[ScriptInput], bool] | None = None,
    input_provenance_resolver: Callable[[ScriptInput], ToolProvenanceSpec | None]
    | None = None,
) -> Iterator[tuple[ScriptInput, Follow | EarlierStep | None]]:
    """Follow nested scripts to their live, fixed or external operands.

    A script that opens its own file needs no external operand.
    """
    visited: set[str] = set()
    pending = list(reversed(script_inputs))
    while pending:
        item = pending.pop()
        if not item.follow_source:
            yield item, None
            continue
        if resolved_input is not None and resolved_input(item):
            continue
        binding = script_input_binding(item)
        if isinstance(binding, Follow):
            yield item, binding
            continue
        revision = item.producer_revision_id
        if revision is not None and revision in visited:
            continue
        producer = (
            item.parsed_provenance_spec()
            if input_provenance_resolver is None
            else input_provenance_resolver(item)
        )
        if producer is None or producer._recording is not None:
            yield item, binding
        elif producer.replay_inputs:
            if revision is not None:
                visited.add(revision)
            pending.extend(reversed(producer.replay_inputs))
        elif producer.file_load_source is None:
            yield item, binding


def script_input_declarations(
    script_inputs: Sequence[ScriptInput],
    *,
    requires_live: bool = False,
    resolved_input: Callable[[ScriptInput], bool] | None = None,
    input_provenance_resolver: Callable[[ScriptInput], ToolProvenanceSpec | None]
    | None = None,
) -> tuple[DeclaredInput | EarlierStep, ...]:
    """Keep the live sources and earlier calculations of a named program."""
    if not script_inputs:
        return ()
    return tuple(
        source
        if isinstance(source, EarlierStep)
        else DeclaredInput(
            source,
            revision_id=item.revision_id,
            snapshot_token=item.node_snapshot_token,
            name=item.name,
            requires_live=requires_live and item.node_snapshot_token is not None,
        )
        for item, source in iter_script_input_bindings(
            script_inputs,
            resolved_input=resolved_input,
            input_provenance_resolver=input_provenance_resolver,
        )
        if source is not None
    )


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
    """The exact window selector or local data role of an accepted operand."""

    slot: str
    source: Follow | ScriptInputDataRole
    pinned: bool = False

    def __post_init__(self) -> None:
        if isinstance(self.source, Follow):
            check_id(self.source.entry_id)
            if self.pinned:
                raise ValueError("A fixed input cannot follow a window")
        elif self.source not in ("source", "displayed"):
            raise ValueError(f"Unknown ImageTool input role {self.source!r}")

    @property
    def role(self) -> ScriptInputDataRole:
        return self.source.role if isinstance(self.source, Follow) else self.source

    @property
    def entry_id(self) -> str | None:
        return self.source.entry_id if isinstance(self.source, Follow) else None

    def remap(self, window: Callable[[str], str]) -> InputOrigin:
        if not isinstance(self.source, Follow):
            return self
        return replace(
            self, source=replace(self.source, entry_id=window(self.source.entry_id))
        )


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
    if not recorded and len(inputs) == 1 and isinstance(inputs[0][1], EarlierStep):
        return ()
    previous = {origin.slot: origin for origin in recorded}
    origins = []
    for slot, binding in inputs:
        if isinstance(binding, Follow):
            origins.append(InputOrigin(slot, binding))
        elif slot in previous and previous[slot].entry_id is not None:
            # Editing an accepted calculation pins the value it read, without
            # changing the origin of that value to the next update's window.
            origins.append(previous[slot])
        elif isinstance(binding, Pin):
            role = previous[slot].role if slot in previous else "displayed"
            origins.append(InputOrigin(slot, role, pinned=True))
        elif slot in previous:
            origins.append(previous[slot])
    return tuple(origins)


@dataclass(frozen=True)
class _RecipeData:
    operation: ToolProvenanceOperation
    inputs: tuple[tuple[str, Binding], ...]
    origins: tuple[InputOrigin, ...]
    code_owner: str | None = field(compare=False)

    def application(self, inputs: tuple[tuple[str, str], ...]) -> Application:
        """Keep the same operation and owner when the input revisions change."""
        return Application.from_inputs(
            self.operation,
            inputs,
            self.origins,
            code_owner=self.code_owner,
        )


@dataclass(frozen=True, init=False)
class Recipe:
    _settings: _Settings[_RecipeData]

    def __init__(
        self,
        operation: ToolProvenanceOperation,
        inputs: tuple[tuple[str, Binding], ...],
        *,
        origins: tuple[InputOrigin, ...] = (),
    ) -> None:
        self._set_snapshot(
            copy.deepcopy(operation),
            copy.deepcopy(inputs),
            origins,
        )

    def _set_snapshot(
        self,
        operation: ToolProvenanceOperation,
        inputs: tuple[tuple[str, Binding], ...],
        origins: tuple[InputOrigin, ...],
        code_owner: str | None = None,
    ) -> None:
        _check_slots(operation, tuple(slot for slot, _ in inputs))
        object.__setattr__(
            self,
            "_settings",
            _Settings(
                _RecipeData(
                    recorded_operation(operation),
                    inputs,
                    _input_origins(inputs, origins),
                    code_owner_id(operation, code_owner),
                )
            ),
        )

    @classmethod
    def _from_snapshot(
        cls,
        operation: ToolProvenanceOperation,
        inputs: tuple[tuple[str, Binding], ...],
        *,
        origins: tuple[InputOrigin, ...] = (),
        code_owner: str | None = None,
    ) -> Recipe:
        """Bind an operation and operands already owned by the graph."""
        result = cls.__new__(cls)
        result._set_snapshot(operation, inputs, origins, code_owner)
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
            origins=_fixed_origins(self._captured.origins),
            code_owner=self._captured.code_owner,
        )

    @classmethod
    def bind(
        cls,
        operation: ToolProvenanceOperation,
        data: Binding,
        **inputs: Binding,
    ) -> Recipe:
        slots = operation.input_slots()
        if set(inputs) != set(slots):
            raise ValueError("Bindings must match the operation input slots")
        return cls(
            operation,
            (("data", data), *((slot, inputs[slot]) for slot in slots)),
        )


def recorded_operation(operation: ToolProvenanceOperation) -> ToolProvenanceOperation:
    """Bind the execution context only for user code."""
    from erlab._provenance._operations import ExtensionRoutineOperation

    if type(operation) is ExtensionRoutineOperation:
        options = operation.effective_settings(ExecutionSettings.capture()).as_dict()
        if operation.execution_options != options:
            return operation.model_copy(update={"execution_options": options})
    return operation


class DisplayFilter(ToolProvenanceOperation):
    """Apply a filter in its original dimension order when the axes still match."""

    history_output_name: typing.ClassVar[str] = "derived"
    op: typing.Literal["display_filter"] = "display_filter"
    operation: pydantic.SerializeAsAny[ToolProvenanceOperation]
    input_dims: ProvenanceHashableTuple

    @pydantic.field_validator("operation", mode="before")
    @classmethod
    def _filter(cls, value: typing.Any) -> ToolProvenanceOperation:
        from erlab._provenance._trust import provenance_operation_requires_code_trust

        operation = parse_tool_provenance_operation(value)
        if isinstance(operation, cls) or operation.input_slots():
            raise ValueError("A display filter requires one operation on the image.")
        if provenance_operation_requires_code_trust(operation):
            raise TypeError(
                "Operations that can execute stored Python cannot be used as "
                "display filters"
            )
        return recorded_operation(operation)

    @classmethod
    def bind(
        cls, operation: ToolProvenanceOperation, dims: ProvenanceHashableTuple
    ) -> DisplayFilter:
        """Set the axis order only for a new filter."""
        return (
            operation
            if isinstance(operation, cls)
            else cls(operation=operation, input_dims=dims)
        )

    @classmethod
    def from_workspace(
        cls, payload: object, input_dims: object
    ) -> DisplayFilter | None:
        """Read a saved filter without opening an image."""
        if payload is None:
            return None
        return cls.model_validate(
            {
                "operation": payload,
                "input_dims": () if input_dims is None else input_dims,
            }
        )

    @classmethod
    def restore_image(
        cls, data: xr.DataArray, payload: object, input_dims: object
    ) -> xr.DataArray:
        """Prepare a saved image for a reader before its window opens."""
        data = image_data(data)
        saved = cls.from_workspace(payload, input_dims)
        return data if saved is None else image_data(saved.apply(data))

    @staticmethod
    def validate_result(source: xr.DataArray, result: xr.DataArray) -> None:
        """Keep the dimensions and sizes of a filtered image."""
        if source.sizes != result.sizes:
            if source.ndim != result.ndim or set(source.dims) != set(result.dims):
                raise ValueError("DataArray dimensions do not match")
            raise ValueError("DataArray shape does not match")

    def with_operation(self, operation: ToolProvenanceOperation) -> DisplayFilter:
        return DisplayFilter.bind(operation, self.input_dims)

    def apply(
        self, data: xr.DataArray, *, routine_source: RoutineSource | None = None
    ) -> xr.DataArray:
        from erlab._provenance._model import operation_context

        source = data
        if data.dims != self.input_dims and set(data.dims) == set(self.input_dims):
            data = data.transpose(*self.input_dims)
        with operation_context(self.operation):
            result = apply_operation(
                self.operation, data, routine_source=routine_source
            )
            self.validate_result(source, result)
        return result if result.dims == source.dims else result.transpose(*source.dims)

    def derivation_entry(self) -> DerivationEntry:
        return self.operation.derivation_entry()

    def derivation_label(self) -> str:
        return self.operation.derivation_label()

    def statement_code(
        self,
        input_name: str,
        *,
        output_name: str,
        source_name: str | None = None,
        reserved_names: Collection[str] = (),
    ) -> str:
        from erlab._provenance._code import _provenance_value_code
        from erlab._provenance._model import ToolProvenanceSpec

        ordered = ToolProvenanceSpec.available_input_name(
            "filter_input", {input_name, output_name, *reserved_names}
        )
        dims = _provenance_value_code(self.input_dims)
        code = self.operation.replay_code(
            ordered,
            output_name=ordered,
            source_name=source_name,
            reserved_names=reserved_names,
        )
        return (
            f"{ordered} = {input_name}.transpose(*{dims}) "
            f"if set({input_name}.dims) == set({dims}) else {input_name}\n"
            f"{code}\n"
            f"{output_name} = {ordered}.transpose(*{input_name}.dims)"
        )

    _statement_replay_code = statement_code


def _local_operands(
    operation: ToolProvenanceOperation,
    data: xr.DataArray,
    inputs: Mapping[str, xr.DataArray] | None,
) -> tuple[xr.DataArray, Mapping[str, xr.DataArray] | None]:
    """Give a local call private metadata and one view per distinct operand."""
    from erlab._provenance._calls import AssignmentOperation, CallOperation
    from erlab._provenance._model import _SourceViewOperation
    from erlab._provenance._operations import (
        IselOperation,
        QSelOperation,
        SelectCoordOperation,
        SelOperation,
    )

    # A selection can discard noncopyable metadata on the full scan.
    if type(operation) in (
        IselOperation,
        QSelOperation,
        SelectCoordOperation,
        SelOperation,
    ):
        return data, inputs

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
    *,
    inputs: Mapping[str, xr.DataArray] | None = None,
    authorization: object | None = None,
    parent_data: xr.DataArray | None = None,
    routine_source: RoutineSource | None = None,
) -> xr.DataArray:
    """Run the operation on private operands. User routines own their interpreter."""
    from erlab._provenance._operations import ExtensionRoutineOperation

    if isinstance(operation, DisplayFilter):
        return operation.apply(data, routine_source=routine_source)
    call = copy.deepcopy(operation)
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
                settings=call.effective_settings(ExecutionSettings.capture()),
            )
        raise RuntimeError("The routine source suppressed an execution error")

    data, inputs = _local_operands(call, data, inputs)
    if inputs:
        return call.apply_with_inputs(data, inputs, authorization=authorization)
    if parent_data is not None:
        return call._schema_v2_call(
            parent_data=parent_data, authorization=authorization
        )(data)
    if authorization is not None:
        trusted_apply = typing.cast("Callable[..., xr.DataArray]", call.apply)
        return trusted_apply(data, authorization=authorization)
    return call.apply(data)


@dataclass(frozen=True)
class Application:
    """One calculation. Each ordered slot gives one edge to the result."""

    operation: ToolProvenanceOperation
    operands: tuple[tuple[InputOrigin, str], ...]
    code_owner: str | None = field(default=None, compare=False, kw_only=True)

    def __post_init__(self) -> None:
        object.__setattr__(self, "operation", recorded_operation(self.operation))
        object.__setattr__(
            self, "code_owner", code_owner_id(self.operation, self.code_owner)
        )
        _check_slots(self.operation, tuple(origin.slot for origin, _ in self.operands))
        for _, node in self.operands:
            check_id(node)

    @classmethod
    def from_inputs(
        cls,
        operation: ToolProvenanceOperation,
        inputs: tuple[tuple[str, str], ...],
        origins: tuple[InputOrigin, ...] = (),
        *,
        code_owner: str | None = None,
    ) -> Application:
        """Join a recipe or saved document's sparse origins to its input revisions."""
        by_slot = {item.slot: item for item in origins}
        unique = len(by_slot) == len(origins)
        operands = tuple(
            (
                by_slot.pop(slot)
                if slot in by_slot
                else InputOrigin(slot, "displayed"),
                key,
            )
            for slot, key in inputs
        )
        if by_slot or not unique:
            raise ValueError("Recorded origins must refer to distinct input slots")
        return cls(operation, operands, code_owner=code_owner)

    def revisions_by_slot(self) -> dict[str, str]:
        return {origin.slot: key for origin, key in self.operands}

    def recipe_origins(self) -> tuple[InputOrigin, ...]:
        """Keep the explicit role, pin or window for the next calculation."""
        return tuple(
            item
            for item, _ in self.operands
            if item.pinned or item.source != "displayed"
        )

    def origin(self, slot: str) -> InputOrigin:
        for item, _ in self.operands:
            if item.slot == slot:
                return item
        raise KeyError(slot)

    @property
    def data_role(self) -> ScriptInputDataRole:
        return self.operands[0][0].role

    @property
    def is_source_view(self) -> bool:
        from erlab._provenance._model import _SourceViewOperation

        return type(self.operation) is _SourceViewOperation

    def pinned_recipe(self) -> Recipe:
        """Start an independent edit with the exact operands of this application."""
        return Recipe._from_snapshot(
            self.operation,
            tuple((origin.slot, Pin(key)) for origin, key in self.operands),
            origins=_fixed_origins(self.recipe_origins()),
            code_owner=self.code_owner,
        )

    def apply(
        self,
        values: Mapping[str, xr.DataArray],
        *,
        authorization: object | None = None,
        parent_data: xr.DataArray | None = None,
        routine_source: RoutineSource | None = None,
    ) -> xr.DataArray:
        from erlab._provenance._model import operation_context

        (_, primary), *others = self.operands
        with operation_context(self.operation):
            result = apply_operation(
                self.operation,
                values[primary],
                inputs={origin.slot: values[node] for origin, node in others},
                authorization=authorization,
                parent_data=parent_data,
                routine_source=routine_source,
            )
            if not isinstance(result, xr.DataArray):
                raise TypeError("An operation must produce a DataArray")
        return result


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
class WatchedInput:
    """The live variable that supplied one notebook frame."""

    entry_id: str
    variable: str
    uid: str
    name: str | None

    def can_reference(self) -> bool:
        """Unsafe variable names still supply frames but require a name on export."""
        from erlab._provenance._recorded_code import _notebook_name
        from erlab._provenance._replay import ReplayGraphError

        try:
            return (
                self.variable != "derived"
                and _notebook_name(self.variable) == self.variable
            )
        except (ValueError, ReplayGraphError):
            return False

    def expression(self) -> str:
        return f"{self.variable}.rename({self.name!r})"


@dataclass(frozen=True)
class DataRevision:
    revision_id: str
    producer: Application | FileLoad | None
    checkpointed: bool
    backing: FileVersion | None = None
    # None is an intermediate. An image records conversion even if it was a no-op.
    image_cast: bool | None = field(default=None, kw_only=True)

    computed: bool = field(default=False, kw_only=True)

    def __post_init__(self) -> None:
        # Standalone file metadata includes the accepted image conversions.
        # Only a revision owns these facts inside the graph.
        if isinstance(load := self.producer, FileLoad):
            call = load._captured
            if call.cast_float64 and self.image_cast is None:
                object.__setattr__(self, "image_cast", True)
            if call.computed:
                object.__setattr__(self, "computed", True)
            if call.cast_float64 or call.computed:
                object.__setattr__(
                    self, "producer", FileLoad(load.source, call.loader_call())
                )

    def file_call(self) -> FileReplayCall:
        """Include the accepted conversion when exporting a standalone loader."""
        if not isinstance(self.producer, FileLoad):
            raise TypeError("This revision is not a file load")
        return self.producer.call.model_copy(
            update={
                "cast_float64": bool(self.image_cast),
                "computed_after": 0 if self.computed else None,
            }
        )

    def restore_image(self, data: xr.DataArray) -> xr.DataArray:
        """Restore the accepted image after repeating the recorded calculation."""
        if self.image_cast:
            data = data.astype("float64")
        return data.compute() if self.computed else data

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
) -> None:
    """Reject scripts and multi-input operations before a saved tool can open."""
    if any(not op.live_applicable or op.input_slots() for op in operations):
        raise ValueError("A tool input requires a live selection")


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
    code_owners: tuple[str | None, ...] = field(default=(), compare=False, kw_only=True)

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
            object.__setattr__(
                self, "selection", tuple(map(recorded_operation, self.selection))
            )
        if self.code_owners:
            for step, owner in zip(self.selection, self.code_owners, strict=True):
                if can_store_code(step) != (owner is not None):
                    raise ValueError("Invalid selection code owner")
                if owner is not None:
                    check_id(owner)
        elif self.selection:
            object.__setattr__(
                self, "code_owners", tuple(map(code_owner_id, self.selection))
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
    report_variables: tuple[str, ...] = ()
    # False permits refreshing the editor's inputs but requires an explicit run.
    recalculate: bool = True
