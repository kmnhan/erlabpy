"""Durable calculation records and refresh bindings for an ImageTool document."""

from __future__ import annotations

import copy
import typing
import uuid
from collections import defaultdict
from contextlib import ExitStack
from dataclasses import dataclass, replace
from graphlib import TopologicalSorter

import pydantic

from erlab._provenance._checkpoint import FileVersion  # noqa: TC001 - Pydantic field
from erlab._provenance._graph import (
    CheckpointReader,
    ProvenanceGraph,
    _PendingReader,
    _Publication,
    _StoredRevision,
    checkpoint_history,
    recorded_ancestry,
)
from erlab._provenance._model import (
    FileReplayCall,
    ReplayStep,
    ScriptInput,
    ScriptInputDataRole,
    ToolProvenanceOperation,
    ToolProvenanceSpec,
    _normalize_legacy_script_input,
    parse_script_inputs,
    parse_tool_provenance_operation,
    parse_tool_provenance_spec,
    strip_partial_operation_groups,
)
from erlab._provenance._records import (
    Application,
    Binding,
    DataRevision,
    DisplayFilter,
    EarlierStep,
    FileLoad,
    FileSource,
    Follow,
    ImageToolEntry,
    InputOrigin,
    PendingRecipe,
    Pin,
    Recipe,
    ToolInput,
    check_id,
    check_output_id,
    validate_tool_selection,
)
from erlab._provenance._replay import _ProgramBuilder
from erlab._provenance._trust import can_store_code

if typing.TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Iterator, Mapping

    import xarray as xr

    from erlab._provenance._replay import (
        ReplayNode,
        ReplayStore,
        SelectedProvenanceScope,
    )


class _Record(pydantic.BaseModel):
    model_config = pydantic.ConfigDict(extra="forbid", frozen=True)


def _valid_id(value: str) -> str:
    check_id(value)
    return value


_Id = typing.Annotated[str, pydantic.AfterValidator(_valid_id)]
_Operation = typing.Annotated[
    pydantic.SerializeAsAny[ToolProvenanceOperation],
    pydantic.BeforeValidator(parse_tool_provenance_operation),
]
_Named = tuple[typing.Literal["output", "view"], _Id, _Id]
_Origin = tuple[
    str, ScriptInputDataRole, _Id | _Named | tuple[typing.Literal["pin"]] | None
]
_Bound = (
    tuple[typing.Literal["follow"], _Id, ScriptInputDataRole]
    | _Named
    | tuple[typing.Literal["pin"], _Id]
    | tuple[typing.Literal["earlier"], _Id, pydantic.NonNegativeInt | None]
)


def _named(source: Follow) -> _Named | None:
    if source.view_id is not None:
        return ("view", source.entry_id, source.view_id)
    if source.output_id is not None:
        return ("output", source.entry_id, source.output_id)
    return None


def _save_origin(origin: InputOrigin) -> _Origin:
    if isinstance(origin.source, Follow):
        return origin.slot, origin.role, _named(origin.source) or origin.entry_id
    return origin.slot, origin.role, ("pin",) if origin.pinned else None


def _load_origin(value: _Origin) -> InputOrigin:
    slot, role, source = value
    if isinstance(source, str):
        return InputOrigin(slot, Follow(source, role))
    if source is None or source[0] == "pin":
        return InputOrigin(slot, role, pinned=source is not None)
    if source[0] == "view":
        return InputOrigin(slot, Follow(source[1], role, view_id=source[2]))
    return InputOrigin(slot, Follow(source[1], role, output_id=source[2]))


class _Call(_Record):
    operation: _Operation
    code_owner: _Id | None = pydantic.Field(
        default=None, exclude_if=lambda owner: owner is None
    )

    @pydantic.model_validator(mode="after")
    def _check_owner(self) -> typing.Self:
        if can_store_code(self.operation) != (self.code_owner is not None):
            raise ValueError("Invalid calculation code owner")
        return self


class _Load(_Record):
    source: FileSource
    call: FileReplayCall


class _Recipe(_Record):
    calculation: pydantic.NonNegativeInt
    inputs: tuple[tuple[str, _Bound], ...]
    source_slots: tuple[str, ...] = pydantic.Field(
        default=(), exclude_if=lambda slots: not slots
    )


class _RecordedRevision(_Record):
    """One accepted result. A repeat of an operand is a distinct input slot."""

    calculation: pydantic.NonNegativeInt | None
    operands: tuple[tuple[str, _Id], ...]
    origins: tuple[_Origin, ...] = pydantic.Field(
        default=(), exclude_if=lambda items: not items
    )
    backing: FileVersion | None = None
    image_cast: bool | None = pydantic.Field(
        default=None, exclude_if=lambda value: value is None
    )
    computed: bool = pydantic.Field(default=False, exclude_if=lambda value: not value)

    @classmethod
    def capture(
        cls, record: DataRevision, calls: _Calculations, **fields: typing.Any
    ) -> typing.Self:
        producer = record.producer
        return cls(
            calculation=None if producer is None else calls.index(producer),
            operands=tuple((origin.slot, key) for origin, key in producer.operands)
            if isinstance(producer, Application)
            else (),
            origins=tuple(map(_save_origin, producer.recipe_origins()))
            if isinstance(producer, Application)
            else (),
            backing=record.backing,
            image_cast=record.image_cast,
            computed=record.computed,
            **fields,
        )

    def facts(self, calls: list[_Call | _Load]) -> tuple[object, ...]:
        """Compare the accepted calculation independently of the table index."""
        result = (
            None
            if self.calculation is None
            else calls[self.calculation].model_dump_json()
        )
        return (
            self.operands,
            self.origins,
            self.backing,
            self.image_cast,
            self.computed,
            result,
        )

    def application(self, call: _Call) -> Application:
        return Application.from_inputs(
            call.operation,
            self.operands,
            origins=tuple(map(_load_origin, self.origins)),
            code_owner=call.code_owner,
        )


class _Revision(_RecordedRevision):
    producer_id: _Id
    recipe: pydantic.NonNegativeInt | None
    # An imported standalone result has values, but its inputs can be
    # historical references without arrays in this workspace.
    checkpointed: bool


class _Calculations:
    """Share captured settings between results and future recipes."""

    def __init__(self) -> None:
        # A document can be edited after capture. Copy a shared setting once.
        self.memo: dict[int, typing.Any] = {}
        self.values: list[_Call | _Load] = []
        self.indices: dict[tuple[int, FileSource | str | None], int] = {}

    def index(self, step: Application | Recipe | FileLoad) -> int:
        key: tuple[int, FileSource | str | None]
        if isinstance(step, FileLoad):
            key = (id(step._captured), step.source)
            if key not in self.indices:
                self.indices[key] = len(self.values)
                self.values.append(
                    _Load(
                        source=step.source,
                        call=copy.deepcopy(step._captured, self.memo),
                    )
                )
        else:
            applied = step._captured if isinstance(step, Recipe) else step
            key = (id(applied.operation), applied.code_owner)
            if key not in self.indices:
                self.indices[key] = len(self.values)
                self.values.append(
                    _Call(
                        operation=copy.deepcopy(applied.operation, self.memo),
                        code_owner=applied.code_owner,
                    )
                )
        return self.indices[key]


def _script_sources(
    spec: ToolProvenanceSpec, *, primary_only: bool = False
) -> Iterator[str | None]:
    """Visit raw inputs through nested programs. None marks a notebook input."""
    pending = [spec]
    while pending:
        current = pending.pop()
        if current._recording is not None or not current.replay_inputs:
            yield None
            continue
        inputs = current.replay_inputs
        for item in inputs:
            if (
                primary_only
                and len(inputs) > 1
                and item.name != current.replay_primary_input
            ):
                continue
            if key := item.producer_revision_id:
                if (
                    current.recorded_inputs is None
                    or key not in current.recorded_inputs.roots
                ):
                    yield key
            elif nested := item.parsed_provenance_spec():
                pending.append(nested)
            else:
                yield None


def script_input_revisions(
    spec: ToolProvenanceSpec, *, primary_only: bool = False
) -> Iterator[str]:
    """Find raw revision references not supplied by an inline producer."""
    for key in _script_sources(spec, primary_only=primary_only):
        if key is not None:
            yield key


def detached_script(
    spec: ToolProvenanceSpec, revisions: Mapping[str, str] | None
) -> ToolProvenanceSpec:
    """Bind a saved program to the input revisions in its new document."""
    if spec._recording is not None:
        return spec
    if spec.recorded_inputs is not None:
        revisions = {key: key for key in spec.recorded_inputs.roots}
    return spec.with_replay_inputs(
        tuple(detached_script_input(item, revisions) for item in spec.replay_inputs)
    )


def detached_script_input(
    item: ScriptInput, revisions: Mapping[str, str] | None
) -> ScriptInput:
    """Keep the selection and release references to the original windows."""
    key = item.producer_revision_id
    if revisions is not None and key is not None and key in revisions:
        revision = revisions[key]
        return item.model_copy(
            update={
                "follow_source": False,
                "node_uid": None,
                "node_snapshot_token": None,
                "revision_id": revision,
                "resolved_revision_id": revision if item.source_spec is None else None,
            }
        )
    fallback = item.parsed_provenance_spec()
    if fallback is None or fallback.kind not in {"file", "script"}:
        raise ValueError(f"{item.label} has no portable recorded provenance")
    fallback = detached_script(fallback, revisions)
    return item.model_copy(
        update={
            "node_uid": None,
            "node_snapshot_token": None,
            "revision_id": None,
            "resolved_revision_id": None,
            "provenance_spec": fallback.model_dump(mode="json"),
        }
    )


class RecordedHistory(_Record):
    """Portable ancestry with no live entries, array owners or future recipes."""

    kind: typing.Literal["recorded"] = "recorded"
    roots: dict[_Id, str]
    calculations: list[_Call | _Load]
    revisions: dict[_Id, _RecordedRevision]
    # A checkpoint at the start of a native branch can itself be a Python result.
    scripts: dict[_Id, pydantic.SerializeAsAny[ToolProvenanceSpec]] = pydantic.Field(
        default_factory=dict, exclude_if=lambda value: not value
    )
    # Presentation only. The ordered edges above supply all input identities.
    input_names: dict[_Id, dict[str, str]] = pydantic.Field(default_factory=dict)

    @classmethod
    def from_graph(
        cls,
        graph: ProvenanceGraph,
        roots: Mapping[str, str],
        *,
        script: Callable[[str], ToolProvenanceSpec | None] | None = None,
    ) -> typing.Self:
        """Copy settings once per calculation without copying intermediate arrays."""
        scripts: dict[str, ToolProvenanceSpec] = {}

        def inputs(key: str) -> Iterator[str]:
            if script is not None and (owner := script(key)) is not None:
                scripts[key] = owner
                for parent in script_input_revisions(owner):
                    if graph.has_producer(parent):
                        yield parent

        records = recorded_ancestry(
            roots, lambda key: graph._revisions[key].record, checkpoint_inputs=inputs
        )
        return cls.capture(records, roots, scripts=scripts)

    @classmethod
    def capture(
        cls,
        records: tuple[DataRevision, ...],
        roots: Mapping[str, str],
        *,
        input_names: Mapping[str, dict[str, str]] | None = None,
        scripts: Mapping[str, ToolProvenanceSpec] | None = None,
        imported: Iterable[tuple[RecordedHistory, Iterable[str]]] = (),
    ) -> typing.Self:
        calls = _Calculations()
        revisions = {
            item.revision_id: _RecordedRevision.capture(item, calls) for item in records
        }
        labels = {
            key: names for key, names in (input_names or {}).items() if key in revisions
        }
        programs = {}
        sources = list(imported)
        for key, program in (scripts or {}).items():
            if key not in revisions:
                continue
            if previous := program.recorded_inputs:
                # A pasted step can use both a local scan and a foreign file.
                program = program.model_copy(update={"recorded_inputs": None})
                references = set(script_input_revisions(program))
                sources.append(
                    (previous, [k for k in previous.roots if k in references])
                )
            programs[key] = program

        for table, selected in sources:
            for row in table.lineage(selected):
                key = row.revision_id
                if key in revisions:
                    if revisions[key].facts(calls.values) != table.revisions[key].facts(
                        table.calculations
                    ) or programs.get(key) != table.scripts.get(key):
                        raise ValueError("Conflicting recorded revision ID")
                    continue
                revisions[key] = _RecordedRevision.capture(row, calls)
                if key in table.scripts:
                    programs[key] = table.scripts[key]
                if key in table.input_names:
                    labels[key] = table.input_names[key]
        return cls(
            roots=dict(roots),
            calculations=calls.values,
            revisions=revisions,
            scripts=copy.deepcopy(programs, calls.memo),
            input_names=labels,
        )

    def revision(self, key: str) -> DataRevision:
        saved = self.revisions.get(key)
        if saved is None:
            raise ValueError(f"Missing recorded revision {key!r}")
        index = saved.calculation
        if index is not None and key in self.scripts:
            raise ValueError("A revision cannot have both a calculation and a script")
        if index is not None and index >= len(self.calculations):
            raise ValueError("Missing recorded calculation")
        step = None if index is None else self.calculations[index]
        producer: Application | FileLoad | None
        if isinstance(step, _Call):
            producer = saved.application(step)
        else:
            if saved.operands or saved.origins:
                raise ValueError("A recorded source cannot have operands")
            if isinstance(step, _Load):
                if saved.backing is not None and saved.backing.path != step.source.path:
                    raise ValueError("File version refers to a different path")
                producer = FileLoad(step.source, step.call)
            else:
                producer = None
        return DataRevision(
            key,
            producer,
            False,
            saved.backing,
            image_cast=saved.image_cast,
            computed=saved.computed,
        )

    def admit(
        self,
        graph: ProvenanceGraph,
        uid: str,
        source_key: str,
        display: ToolProvenanceOperation | None,
        observation: ExitStack | None,
    ) -> tuple[str, ...] | None:
        """Bind a portable calculation to fresh IDs or keep its external program."""
        from erlab._provenance._files import native_file_call
        from erlab._provenance._operations import ExtensionRoutineOperation
        from erlab._provenance._revisions import _InputLabel
        from erlab._provenance._trust import provenance_operation_requires_code_trust

        store = graph.checkpoints
        if store is None:
            raise ValueError("A portable history requires an input store")
        (root,) = self.roots
        if root in self.scripts:
            return None
        lineage = self.lineage(root)
        for row in lineage:
            producer = row.producer
            if isinstance(producer, FileLoad):
                if native_file_call(producer.call) is None:
                    return None
            elif isinstance(producer, Application) and (
                isinstance(producer.operation, ExtensionRoutineOperation)
                or provenance_operation_requires_code_trust(producer.operation)
            ):
                return None
        keys = {
            row.revision_id: source_key if row.revision_id == root else uuid.uuid4().hex
            for row in lineage
        }
        with ExitStack() as rollback:
            for old, program in self.scripts.items():
                if old not in keys:
                    continue
                try:
                    rebound = detached_script(program, keys)
                except ValueError:
                    # Keep the saved checkpoint if an input has no recorded source.
                    return None
                store.add(
                    spec=rebound,
                    revision_id=keys[old],
                    source_owner_uid=uid,
                    graph_owned=True,
                )
                rollback.callback(store.discard_unpublished, keys[old])
            graph.adopt_recorded(
                uid,
                store._captured_data(source_key),
                lineage,
                revision_ids=keys,
                display=display,
                rollback=observation,
            )
            if observation is None:
                rollback.pop_all()
            else:
                observation.enter_context(rollback.pop_all())
        for old, labels in self.input_names.items():
            if labels and old in keys:
                key = keys[old]
                store.set_input_labels(
                    key,
                    tuple(
                        (slot, _InputLabel(name, name, None))
                        for slot, name in labels.items()
                    ),
                    owner=uid,
                )
        return tuple(
            keys[old]
            for old in (self.input_names.keys() | self.scripts.keys()) - {root}
            if old in keys and keys[old] in store
        )

    def lineage(
        self,
        roots: str | Iterable[str] | None = None,
        *,
        primary_only: bool = False,
    ) -> tuple[DataRevision, ...]:
        def inputs(key: str) -> Iterator[str]:
            if owner := self.scripts.get(key):
                for parent in script_input_revisions(owner, primary_only=primary_only):
                    if parent in self.revisions:
                        yield parent

        if isinstance(roots, str):
            roots = (roots,)
        return recorded_ancestry(
            self.roots if roots is None else roots,
            self.revision,
            primary_only=primary_only,
            checkpoint_inputs=inputs,
        )

    def has_recorded_script_inputs(self, key: str) -> bool:
        """Check that every input of a script comes from this history."""
        program = self.scripts.get(key)
        if program is None:
            return False
        if program.seed_code is not None and not program.replay_inputs:
            # The seed names its own notebook inputs. Never substitute the
            # result of the program for the raw variable it reads.
            return True
        return all(source in self.revisions for source in _script_sources(program))

    def source_names(
        self, lineage: tuple[DataRevision, ...], *, selected_only: bool = False
    ) -> dict[str, str]:
        """Allocate one notebook name per distinct external input."""
        names: dict[str, str] = {}
        preferred: dict[str, str] = {}
        for row in reversed(lineage):
            if isinstance(row.producer, Application):
                for origin, parent in row.producer.operands:
                    slot = origin.slot
                    name = self.input_names.get(row.revision_id, {}).get(slot)
                    if name is not None and name != slot:
                        preferred[parent] = name
                    elif slot == "data" and row.revision_id in preferred:
                        preferred.setdefault(parent, preferred[row.revision_id])
        external = {
            row.revision_id
            for row in lineage
            if (
                row.producer is None
                and (selected_only or row.revision_id not in self.scripts)
            )
            or (isinstance(row.producer, FileLoad) and row.backing is None)
        }
        for row in lineage:
            if not isinstance(row.producer, Application):
                continue
            for origin, key in row.producer.operands:
                slot = origin.slot
                if key not in external or key in names:
                    continue
                name = self.input_names.get(key, {}).get(
                    "data", preferred.get(key, slot)
                )
                candidate = name
                n = 2
                while candidate in names.values():
                    candidate = f"{name}_{n}"
                    n += 1
                names[key] = candidate
        for key in self.roots:
            if key in external and key not in names:
                names[key] = self.input_names.get(key, {}).get("data", self.roots[key])
        return names

    def bind_inputs(self, spec: ToolProvenanceSpec) -> ToolProvenanceSpec:
        """Keep one table for all the recorded roots used by a composed script."""
        previous = spec.recorded_inputs
        if previous is None or previous is self:
            return spec.model_copy(update={"recorded_inputs": self})

        unbound = spec.model_copy(update={"recorded_inputs": None})
        used = set(script_input_revisions(unbound))
        roots = {key: name for key, name in previous.roots.items() if key in used}
        if not roots:
            return unbound.model_copy(update={"recorded_inputs": self})

        history = RecordedHistory.capture(
            self.lineage(),
            {**roots, **self.roots},
            input_names=self.input_names,
            scripts=self.scripts,
            imported=((previous, roots),),
        )
        return unbound.model_copy(update={"recorded_inputs": history})

    def without_final_rename(self) -> ToolProvenanceSpec:
        """Keep the accepted input of a Rename and release the old name."""
        ((key, name),) = self.roots.items()
        ((_, previous),) = self.revisions[key].operands
        rows = self.lineage(previous)
        labels = self.input_names
        if rows[-1].producer is None:
            labels = {previous: {"data": labels.get(key, {}).get("data", "data")}}
        return RecordedHistory.capture(
            rows, {previous: name}, input_names=labels, scripts=self.scripts
        ).as_spec()

    def append(
        self,
        operations: tuple[ToolProvenanceOperation, ...],
        name: str,
    ) -> ToolProvenanceSpec:
        """Continue a detached result without changing its recorded inputs."""
        (key,) = self.roots
        rows = list(self.lineage(key))
        for operation in operations:
            applied = Application.from_inputs(operation, (("data", key),))
            key = uuid.uuid4().hex
            rows.append(DataRevision(key, applied, False))
        return RecordedHistory.capture(
            tuple(rows), {key: name}, input_names=self.input_names, scripts=self.scripts
        ).as_spec()

    def as_spec(self) -> ToolProvenanceSpec:
        """Expose the final operation through the public tool interface."""
        if len(self.roots) != 1:
            raise ValueError("An ImageTool needs one recorded result")
        ((key, name),) = self.roots.items()
        lineage = self.lineage(key)
        result = lineage[-1].producer
        if not isinstance(result, Application):
            return RecordedSpec(
                kind="script",
                recording=self,
                start_label="Load data from file"
                if result is not None
                else "Input data",
                active_name=name,
            )
        labels = self.input_names.get(key, {})
        inputs = []
        bindings = {}
        for origin, parent in result.operands:
            slot = origin.slot
            label = labels.get(slot, slot)
            inputs.append(
                ScriptInput(
                    name=label,
                    revision_id=parent,
                    resolved_revision_id=parent,
                    follow_source=False,
                    data_role=origin.role,
                )
            )
            if slot != "data":
                bindings[slot] = label
        return RecordedSpec(
            kind="script",
            recording=self,
            start_label=result.operation.derivation_label(),
            active_name=name,
            steps=(
                ReplayStep(
                    operation=result.operation,
                    input_bindings=bindings,
                ),
            ),
            script_inputs=tuple(inputs),
            primary_input=inputs[0].name,
        )


class RecordedSpec(ToolProvenanceSpec):
    """A detached public view. Only the recorded document goes to disk."""

    recording: RecordedHistory = pydantic.Field(exclude=True)

    @property
    def _recording(self) -> RecordedHistory:
        return self.recording

    @pydantic.model_serializer
    def _serialize(self, info: pydantic.SerializationInfo) -> typing.Any:
        return self.recording.model_dump(mode=info.mode)

    def display_code(
        self,
        *,
        parent_data: xr.DataArray | None = None,
        input_store: ReplayStore | None = None,
    ) -> str | None:
        from erlab._provenance._recorded_code import _emit_recorded_lineage
        from erlab._provenance._replay import ReplayGraphError

        ((key, name),) = self.recording.roots.items()
        lineage = self.recording.lineage(key)
        try:
            return _emit_recorded_lineage(
                lineage,
                output_name=name,
                source_names=self.recording.source_names(lineage),
                scripts=self.recording.scripts,
            )
        except ReplayGraphError:
            return None


class _SelectedInput(_Record):
    """A source selection in a released program. The fallback may be preselected."""

    argument: _Id
    revision: _Id
    selector: ToolProvenanceSpec
    raw_revision: _Id | None
    resolved: bool


class SelectedSteps(_Record):
    """An ordered cut through a recording. Other rows supply portable inputs."""

    history: RecordedHistory
    selected: tuple[_Id | _SelectedInput, ...]
    primary: _Id

    @staticmethod
    def capture(
        graph: ProvenanceGraph,
        blocks: Iterable[tuple[str, int, tuple[int, ...]]],
        *,
        output_name: Callable[[str], str],
        input_names: Callable[[str], dict[str, str]],
        portable: Callable[[Mapping[str, str]], RecordedHistory] | None = None,
        prefixes: Iterable[
            tuple[
                Iterable[tuple[tuple[int, ...], str]],
                tuple[SelectedProvenanceScope, ...],
            ]
        ] = (),
    ) -> SelectedSteps:
        """Copy the selected uses in input order, including intervening layouts."""
        # A revision can appear in several branches. A selection identifies
        # a use by its input path. Only uses with the same selected operands
        # can share a calculation in the copy.
        selection = _Selection()
        selected = {}
        for uses, scopes in prefixes:
            selected.update(dict.fromkeys(uses, selection.add_program(scopes)))
        shared: dict[tuple[str, tuple[tuple[InputOrigin, str], ...]], str] = {}
        calls = selection.calls

        def include(
            key: str, step: Application, inputs: tuple[tuple[InputOrigin, str], ...]
        ) -> str:
            if (key, inputs) in shared:
                return shared[key, inputs]
            # A portable operand can still refer to the original calculation.
            # Never give a changed calculation the ID of that original.
            copy_id = shared[key, inputs] = uuid.uuid4().hex
            calls[copy_id] = replace(step, operands=inputs)
            return copy_id

        def operand(path: tuple[int, ...], index: int, parent: str) -> str:
            if index == 0 and (path, parent) in selected:
                return selected[path, parent]  # Previous member of the same group.
            path = (*path, index)
            layouts = []
            key = parent
            while (path, key) not in selected:
                row = graph.revision(key)
                if key == parent:
                    selection.images[parent] = row.image_cast
                previous = row.producer
                if not isinstance(previous, Application) or not (
                    previous.is_source_view
                    or previous.operation.frame_action() in ("layout", "storage")
                ):
                    return parent
                layouts.append((key, previous))
                key = previous.operands[0][1]
                path = (*path, 0)
            bound = selected[path, key]
            for key, previous in reversed(layouts):
                bound = include(key, previous, ((previous.operands[0][0], bound),))
            return bound

        # Order the selected inputs before each consumer, irrespective of
        # the order of the rows in the view. Members of a group share a path.
        for key, index, path in sorted(
            blocks, key=lambda block: (*block[2], float("inf"), block[1])
        ):
            block = graph.history_block(key)
            if block is None:
                raise ValueError("The selected operation is no longer available.")
            steps, _ = block
            ids = (*(step.operands[0][1] for step in steps[1:]), key)
            if not 0 <= index < len(ids):
                raise ValueError("The selected step has changed. Select it again.")
            member = ids[index]
            step = steps[index]
            inputs = tuple(
                (slot, operand(path, n, parent))
                for n, (slot, parent) in enumerate(step.operands)
            )
            result = selected[path, member] = include(member, step, inputs)
            if index == 0:
                selection.names[result] = input_names(key)
        if not shared:
            raise ValueError("Select a calculation to copy.")
        consumed = {parent for call in calls.values() for _, parent in call.operands}
        if calls.keys() - consumed != {result}:
            raise ValueError("Select connected steps that produce one result.")
        operations = strip_partial_operation_groups(
            tuple(calls[key].operation for key in shared.values())
        )
        for ((original, _), copy_id), op in zip(
            shared.items(), operations, strict=True
        ):
            calls[copy_id] = replace(calls[copy_id], operation=op)
            selection.images[copy_id] = graph.revision(original).image_cast
        return selection.finish(
            result,
            output_name(member),
            output_name=output_name,
            portable=portable,
        )

    @classmethod
    def from_program(cls, spec: ToolProvenanceSpec) -> SelectedSteps:
        """Admit a released clipboard. Nested primary inputs are selected steps."""
        from erlab._provenance._replay import SelectedProvenanceScope

        chain = []
        current: ToolProvenanceSpec | None = spec
        while current is not None:
            if current.kind != "script" or current.seed_code is not None:
                raise ValueError("Select calculation steps without their input loader.")
            # Only the original primary could link selected scopes. A
            # recovered console operand may have its own, unselected history.
            receiver = current._released_primary_input()
            if receiver != current.replay_primary_input:
                chain.append(current.model_copy(update={"primary_input": receiver}))
                break
            chain.append(current)
            current = next(
                (
                    item.parsed_provenance_spec()
                    for item in current.replay_inputs
                    if item.name == receiver and item.node_uid is None
                ),
                None,
            )
        return cls.from_scopes(
            tuple(
                SelectedProvenanceScope(
                    block,
                    {block.replay_primary_input: i - 1}
                    if i and block.replay_primary_input
                    else {},
                )
                for i, block in enumerate(reversed(chain))
            )
        )

    @staticmethod
    def from_scopes(
        scopes: tuple[SelectedProvenanceScope, ...],
    ) -> SelectedSteps:
        selection = _Selection()
        result = selection.add_program(scopes)
        return selection.finish(
            result,
            scopes[-1].spec.active_name or "derived",
        )

    @property
    def output_name(self) -> str:
        return next(iter(self.history.roots.values()))

    @property
    def input_names(self) -> dict[str, str] | None:
        return self.history.input_names.get(next(iter(self.history.roots)))

    def lineage(self) -> tuple[DataRevision, ...]:
        return self.cut()[0]

    def cut(
        self, bind: Callable[[InputOrigin, bool], Binding | None] | None = None
    ) -> tuple[tuple[DataRevision, ...], dict[str, Binding | str]]:
        """Supply a raw operand or take its saved fallback, including its role."""
        keys = [key for key in self.selected if isinstance(key, str)]
        if (
            not keys
            or len(set(keys)) != len(keys)
            or set(self.history.roots) != {keys[-1]}
        ):
            raise ValueError("Select steps that produce one result.")
        selected = set(keys)
        selectors = {
            item.argument: item
            for item in self.selected
            if isinstance(item, _SelectedInput)
        }
        views: dict[str, DataRevision] = {}
        arguments: dict[str, Binding | str] = {}
        inputs: dict[str, DataRevision] = {}
        uses: dict[tuple[str, Follow | ScriptInputDataRole, bool], str] = {}

        def argument(origin: InputOrigin, key: str) -> str:
            if key in selected:
                return key
            item = selectors.get(key)
            # A notebook names the original scan. Paste can supply a live
            # window, its retained raw value, or the exact saved fallback.
            if bind is None:
                value = origin.source if isinstance(origin.source, Follow) else None
            else:
                value = bind(origin, key == self.primary)
            revision = key
            if item is not None:
                revision = (
                    item.raw_revision if value is not None else None
                ) or item.revision
            use = revision, origin.source, origin.pinned
            if use not in uses:
                name = (
                    revision
                    if revision not in arguments and revision not in selectors
                    else uuid.uuid4().hex
                )
                arguments[name] = value if value is not None else revision
                # The placeholder can have a new ID when two roles use one scan.
                record = self.history.revisions.get(revision)
                inputs[name] = DataRevision(
                    name,
                    None,
                    False,
                    image_cast=record.image_cast if record is not None else None,
                )
                uses[use] = name
            name = uses[use]
            if item is None or (value is None and item.resolved):
                return name
            if key not in views:
                source = replace(origin, slot="data")
                steps = ReplayStep.from_source_spec(item.selector)
                if not steps:
                    return name
                for i, transform in enumerate(steps):
                    step = Application(transform.operation, ((source, name),))
                    name = key if i == len(steps) - 1 else uuid.uuid4().hex
                    views[name] = DataRevision(name, step, False)
                    source = InputOrigin("data", "displayed")
            return key

        def read(key: str) -> DataRevision:
            if key in views:
                return views[key]
            if key not in selected:
                return inputs[key]
            row = self.history.revision(key)
            step = row.producer
            if not isinstance(step, Application):
                return row
            edges = []
            for origin, parent in step.operands:
                bound = argument(origin, parent)
                if bound in views:
                    origin = InputOrigin(origin.slot, "displayed")
                edges.append((origin, bound))
            return replace(row, producer=replace(step, operands=tuple(edges)))

        rows = recorded_ancestry(self.history.roots, read)
        if {
            row.revision_id for row in rows if isinstance(row.producer, Application)
        } != selected | views.keys():
            raise ValueError("A selection must contain connected calculations.")
        if self.primary not in arguments:
            raise ValueError("Select an input for these steps.")
        return rows, arguments

    def code(self) -> str:
        from erlab._provenance._recorded_code import _emit_recorded_lineage

        rows = self.lineage()
        return _emit_recorded_lineage(
            rows,
            output_name=self.output_name,
            source_names=self.history.source_names(rows, selected_only=True),
            selected=True,
        )


class _Selection:
    """Connect selected calculations before choosing the input for Paste."""

    def __init__(self) -> None:
        self.calls: dict[str, Application] = {}
        self.images: dict[str, bool | None] = {}
        self.names: dict[str, dict[str, str]] = {}
        self.external: dict[str, tuple[ToolProvenanceSpec, ScriptInput]] = {}

    def add_program(self, scopes: tuple[SelectedProvenanceScope, ...]) -> str:
        from erlab._provenance._replay import (
            ReplayGraphError,
            _compile_spec,
            _ReplayInputs,
            selected_steps_spec,
        )

        if not scopes:
            raise ValueError("Select a calculation to copy.")
        outputs: list[str] = []
        try:
            for i, scope in enumerate(scopes):
                program = scope.spec
                receiver = program.replay_primary_input
                if receiver is None and program.replay_inputs:
                    raise ValueError("Select which input to replace before pasting.")
                if i and receiver not in scope.input_scopes:
                    raise ValueError("Select connected steps to paste.")
                if not program.steps or any(
                    step.legacy_context is not None for step in program.steps
                ):
                    raise ValueError("Select a complete calculation.")
                if receiver is None:
                    # Released lists of steps had an implicit receiver.
                    program = selected_steps_spec(
                        program.steps,
                        input_name="data",
                        input_alias="derived",
                        output_name=program.active_name or "derived",
                        image_output=program.image_output,
                    )
                arguments = {}
                for item in program.replay_inputs:
                    follow = (
                        Follow(item.node_uid, item.data_role)
                        if item.node_uid and item.follow_source
                        else None
                    )
                    origin = InputOrigin(
                        "data", follow or item.data_role, pinned=not item.follow_source
                    )
                    if item.name in scope.input_scopes:
                        source = outputs[scope.input_scopes[item.name]]
                    else:
                        source = uuid.uuid4().hex
                        self.external[source] = (
                            program,
                            _normalize_legacy_script_input(item),
                        )
                    arguments[item.name] = source, origin
                reader = _SelectedProgram(self, arguments)
                key = _compile_spec(
                    reader,
                    program,
                    display=False,
                    trusted_user_code=True,
                    structured_file_replay=True,
                    external_inputs=None,
                    live_input_resolver=None,
                    allow_unresolved_inputs=False,
                    replay_inputs=_ReplayInputs(),
                    caller_bindings=scope.input_scopes,
                )
                current, _ = reader.values[key]
                if current not in self.calls:
                    raise ValueError("Select a calculation to copy.")
                outputs.append(current)
        except ReplayGraphError as exc:
            raise ValueError(str(exc)) from exc
        return outputs[-1]

    def _source(self, key: str) -> str:
        if key not in self.external:
            return key
        _, item = self.external[key]
        if item.fallback_role == "resolved":
            return item.resolved_revision_id or key
        return item.resolved_revision_id or item.revision_id or key

    def finish(
        self,
        result: str,
        name: str,
        *,
        output_name: Callable[[str], str] | None = None,
        portable: Callable[[Mapping[str, str]], RecordedHistory] | None = None,
    ) -> SelectedSteps:
        # The primary path can cross from a native operation into a released
        # program. Only uses of the same recorded operand take the new input.
        first = result
        while (key := self.calls[first].operands[0][1]) in self.calls:
            first = key
        step = self.calls[first]
        primary = step.origin("data")
        argument = uuid.uuid4().hex
        records = [DataRevision(argument, None, False, image_cast=self.images.get(key))]
        if key in self.external:
            self.names[argument] = {"data": self.external[key][1].name}
        source = self._source(key)
        auxiliary: dict[str, str] = {}
        for copy_id, call in self.calls.items():
            edges = []
            for origin, use in call.operands:
                parent = self._source(use)
                receiver = True
                if use in self.external:
                    program, item = self.external[use]
                    receiver = item.name == program.replay_primary_input
                if (
                    receiver
                    and parent == source
                    and origin.source == primary.source
                    and origin.pinned == primary.pinned
                ):
                    parent = argument
                elif parent not in self.calls:
                    if (
                        use in self.external
                        and self.external[use][1].source_spec is not None
                    ):
                        parent = use
                    auxiliary[parent] = use
                edges.append((origin, parent))
            records.append(
                DataRevision(
                    copy_id,
                    replace(call, operands=tuple(edges)),
                    False,
                    image_cast=self.images.get(copy_id),
                )
            )
        imported: list[tuple[RecordedHistory, Iterable[str]]] = []
        scripts = {}
        selectors = []
        for source, use in tuple(auxiliary.items()):
            if use not in self.external:
                continue
            del auxiliary[source]
            source = self._source(use)
            program, item = self.external[use]
            if (selector := item.parsed_source_spec()) is not None:
                resolved = (
                    item.fallback_role == "resolved"
                    or item.resolved_revision_id is not None
                )
                selectors.append(
                    _SelectedInput(
                        argument=use,
                        revision=source,
                        selector=selector,
                        raw_revision=item.revision_id,
                        resolved=resolved,
                    )
                )
                self.names.setdefault(item.revision_id or source, {"data": item.name})
                if not resolved:
                    item = item.model_copy(update={"source_spec": None})
            if program.recorded_inputs and source in program.recorded_inputs.roots:
                imported.append((program.recorded_inputs, (source,)))
            else:
                records.append(DataRevision(source, None, False))
                if (fallback := item.resolved_provenance_spec()) is not None:
                    scripts[source] = fallback
        if auxiliary and portable is not None and output_name is not None:
            imported.append(
                (portable({k: output_name(k) for k in auxiliary}), auxiliary)
            )
        else:
            records.extend(
                DataRevision(k, None, False, image_cast=self.images.get(k))
                for k in auxiliary
            )
        return SelectedSteps(
            history=RecordedHistory.capture(
                tuple(records),
                {result: name},
                input_names=self.names,
                scripts=scripts,
                imported=imported,
            ),
            selected=(*selectors, *self.calls),
            primary=argument,
        )


@dataclass(frozen=True)
class CopiedSteps:
    """A selected calculation and its document of origin."""

    version: typing.ClassVar[int] = 4
    spec: SelectedSteps
    source_graph_id: str | None = None

    @property
    def operations(self) -> tuple[ToolProvenanceOperation, ...]:
        return tuple(
            row.producer.operation
            for row in self.spec.lineage()
            if isinstance(row.producer, Application) and not row.producer.is_source_view
        )

    @classmethod
    def from_payload(cls, payload: dict[str, typing.Any]) -> CopiedSteps | None:
        """Read applications directly. Normalize released step lists on admission."""
        version = payload.get("version")
        if type(version) is not int or version not in {1, 2, 3, cls.version}:
            return None
        # A released Manager ID cannot identify a particular open document.
        current = version == cls.version
        source = payload.get("source_graph_id" if current else "source_manager_id")
        if source is not None and not isinstance(source, str):
            return None
        graph_id = source if current else None
        if current:
            selection = SelectedSteps.model_validate(payload.get("selection"))
            selection.lineage()
            return cls(selection, graph_id)
        if version == 3:
            spec = parse_tool_provenance_spec(payload.get("provenance_spec"))
            if spec is None or spec.kind != "script" or not spec.steps:
                return None
            return cls(SelectedSteps.from_program(spec))
        if version == 1:
            operations_payload = payload.get("operations")
            if not isinstance(operations_payload, list):
                return None
            raw_steps = [{"operation": operation} for operation in operations_payload]
            primary_input = None
            script_inputs = ()
        else:
            raw_steps = payload.get("steps")
            raw_inputs = payload.get("script_inputs", [])
            if not isinstance(raw_steps, list) or not isinstance(raw_inputs, list):
                return None
            primary_input = payload.get("primary_input")
            if primary_input is not None and not isinstance(primary_input, str):
                return None
            script_inputs = parse_script_inputs(raw_inputs)
            names = {item.name for item in script_inputs}
            if len(names) != len(script_inputs) or primary_input in names:
                return None
        active_name = payload.get("active_name")
        if not isinstance(active_name, str) or not active_name:
            active_name = "derived"
        spec = parse_tool_provenance_spec(
            {
                "kind": "script",
                "start_label": "Apply selected provenance steps",
                "active_name": active_name,
                "primary_input": primary_input,
                "script_inputs": (
                    *(
                        (ScriptInput(name=primary_input),)
                        if primary_input is not None
                        else ()
                    ),
                    *script_inputs,
                ),
                "steps": raw_steps,
            }
        )
        if spec is None or not spec.steps:
            return None
        if version == 1:
            operations = strip_partial_operation_groups(spec.operations)
            spec = spec.model_copy(
                update={
                    "steps": tuple(
                        ReplayStep(operation=operation) for operation in operations
                    )
                }
            )
        return cls(SelectedSteps.from_program(spec))


class _SelectedProgram(_ProgramBuilder):
    """Record selected applications as the compiler resolves their operands."""

    def __init__(
        self, selection: _Selection, arguments: dict[str, tuple[str, InputOrigin]]
    ) -> None:
        super().__init__()
        self.selection = selection
        self.arguments = arguments
        self.values: dict[str, tuple[str, InputOrigin]] = {}

    def _emit(self, node: ReplayNode) -> None:
        payload = node.payload
        if node.kind == "caller_input":
            self.values[node.key] = self.arguments[payload["name"]]
            return
        if node.kind in {"relay", "source_view", "image"}:
            self.values[node.key] = self.values[node.parents[0]]
            if node.kind == "image":
                self.selection.images[self.values[node.key][0]] = False
            return
        if node.kind not in {"operation", "script"}:
            raise ValueError("Select a calculation to copy.")
        receiver = payload["receiver"]
        if node.kind == "operation":
            op = payload["operation"]
            labels = payload["input_names"]
            operands = (("data", node.parents[0]), *payload["input_bindings"])
        else:
            bindings = dict(payload["bindings"])
            for name, owner in payload["shared_inputs"].items():
                bindings[name] = bindings[owner]
            op, labels = _python_step(
                payload["codes"], bindings, receiver, payload["active_name"]
            )
            operands = (
                ("data", bindings[receiver]),
                *((slot, bindings[name]) for slot, name in labels.items()),
            )
        edges = []
        for slot, parent in operands:
            source, origin = self.values[parent]
            edges.append((replace(origin, slot=slot), source))
        key = uuid.uuid4().hex
        self.selection.names[key] = {"data": receiver, **labels}
        self.selection.calls[key] = Application(op, tuple(edges))
        self.values[node.key] = key, InputOrigin("data", "displayed")


def _python_step(
    codes: tuple[str | Application, ...],
    bindings: dict[str, str],
    receiver: str,
    output: str,
) -> tuple[ToolProvenanceOperation, dict[str, str]]:
    """Keep the compiled Python scope and its native transforms editable."""
    from erlab._provenance._code import _CodeAnalyzer
    from erlab._provenance._operations import PythonOperation
    from erlab._provenance._replay import _binding_assignments_code

    analyzer = _CodeAnalyzer()
    names: set[str] = set()
    for code in reversed(codes):
        if isinstance(code, str):
            analysis = analyzer(code)
            if analysis.opaque:
                names.update(bindings)
                break
            names.difference_update(analysis.definite_writes)
            names.update(
                analysis.incoming_reads,
                analysis.incoming_bindings,
                analysis.deferred_reads,
            )
    aliases = {receiver: "data"}
    owners = {bindings[receiver]: "data"}
    slots = {}
    for name, key in bindings.items():
        if name not in names or name == receiver:
            continue
        if key in owners:
            aliases[name] = owners[key]
            continue
        slot = name
        if name in ("data", "result"):
            slot = ToolProvenanceSpec.available_input_name(name, {*names, *bindings})
            aliases[name] = slot
        owners[key] = slot
        slots[slot] = name
    assignments = [(name, slot) for name, slot in aliases.items() if name != slot]
    first = [_binding_assignments_code(assignments)] if assignments else []
    lines = first
    transforms: list[tuple[str, ReplayStep, list[str]]] = []
    for code in codes:
        if isinstance(code, str):
            lines.append(code)
        else:
            lines = []
            transforms.append(
                (code.operands[0][1], ReplayStep(operation=code.operation), lines)
            )
    if output != "result":
        lines.append(f"result = {output}")
    operation = PythonOperation(
        code="\n".join(first),
        slots=tuple(slots),
        continuation=tuple(
            (name, step, "\n".join(lines)) for name, step, lines in transforms
        ),
    )
    return operation, slots


class _ToolOperand(_Record):
    name: str
    binding: _Bound
    revision_id: _Id
    steps: tuple[_Call, ...] = pydantic.Field(
        default=(), exclude_if=lambda steps: not steps
    )
    primary: bool = False
    views: tuple[tuple[_Id, str], ...] = ()
    fixed_role: ScriptInputDataRole = "displayed"
    label: str = ""
    source_kind: typing.Literal["full_data", "public_data", "selection"] | None = None

    @property
    def selection(self) -> tuple[ToolProvenanceOperation, ...]:
        return tuple(step.operation for step in self.steps)

    @property
    def code_owners(self) -> tuple[str | None, ...]:
        return tuple(step.code_owner for step in self.steps)

    @pydantic.model_validator(mode="after")
    def _check_selection(self) -> typing.Self:
        validate_tool_selection(self.selection)
        return self

    @classmethod
    def capture(cls, item: ToolInput, binding: _Bound) -> typing.Self:
        return cls(
            name=item.name,
            binding=binding,
            revision_id=item.revision_id,
            steps=tuple(
                _Call(operation=copy.deepcopy(step), code_owner=owner)
                for step, owner in zip(item.selection, item.code_owners, strict=True)
            ),
            primary=item.primary,
            views=item.views,
            fixed_role=item.fixed_role,
            label=item.label,
            source_kind=item.source_kind,
        )


def tool_input_descriptions(
    operands: Iterable[ToolInput],
) -> tuple[tuple[ScriptInput, ...], str | None]:
    """Describe the saved graph slots for the standalone ToolWindow interface."""
    inputs = []
    primary = None
    for item in operands:
        if item.primary:
            if primary is not None:
                raise ValueError("Multiple primary tool inputs")
            primary = item.name
        selection = (
            ToolProvenanceSpec(
                kind=item.source_kind or "selection", source_operations=item.selection
            )
            if item.selection or item.source_kind is not None
            else None
        )
        inputs.append(
            ScriptInput(
                name=item.name,
                label=item.label or item.name,
                revision_id=item.revision_id,
                data_role=item.role,
                node_uid=item.node_uid,
                follow_source=item.node_uid is not None,
                source_spec=None
                if selection is None
                else selection.model_dump(mode="json"),
            )
        )
    return tuple(inputs), primary


class _Entry(_Record):
    source: _Id
    displayed: _Id
    recipe: pydantic.NonNegativeInt | None
    auto: bool
    stale: bool
    outputs: dict[_Id, _Id] = pydantic.Field(
        default_factory=dict, exclude_if=lambda value: not value
    )
    preview_unavailable: bool = pydantic.Field(
        default=False, exclude_if=lambda value: not value
    )
    recalculate: bool = pydantic.Field(default=True, exclude_if=bool)
    report_variables: tuple[_Id, ...] = pydantic.Field(
        default=(), exclude_if=lambda value: not value
    )
    tracked_inputs: tuple[_ToolOperand, ...] = pydantic.Field(
        default=(), exclude_if=lambda value: not value
    )


class GraphDocument(_Record):
    version: typing.Literal[1] = 1
    calculations: list[_Call | _Load]
    recipes: list[_Recipe]
    revisions: dict[_Id, _Revision]
    entries: dict[_Id, _Entry]
    closed: dict[_Id, dict[_Id, _Id]]
    declarations: dict[_Id, _PendingReader] = pydantic.Field(
        default_factory=dict, exclude_if=lambda value: not value
    )
    unfiltered_views: dict[_Id, dict[_Id, _Id]] = pydantic.Field(
        default_factory=dict, exclude_if=lambda value: not value
    )
    pending_updates: dict[_Id, typing.Literal["stale", "unavailable"]] = pydantic.Field(
        default_factory=dict, exclude_if=lambda value: not value
    )

    def window_ids(self) -> set[str]:
        """Include windows kept only by a recorded input after a rebind."""
        referenced = {
            uid
            for record in self.revisions.values()
            for item in record.origins
            if (uid := _load_origin(item).entry_id) is not None
        }
        referenced.update(
            item.source.entry_id
            for reader in self.declarations.values()
            for item in reader.inputs
        )
        return (
            referenced
            | self.entries.keys()
            | self.closed.keys()
            | self.declarations.keys()
        )

    def check_shared_revisions(self, graph: ProvenanceGraph) -> None:
        """Share incoming IDs only for identical recorded calculations."""
        for key, saved in self.revisions.items():
            if not graph.has_revision(key):
                continue
            # Compare immutable recorded facts before remapping window IDs.
            # A new recipe, different placement or pending edit is independent.
            calls = _Calculations()
            local = _RecordedRevision.capture(graph._revisions[key].record, calls)
            if local.facts(calls.values) != saved.facts(self.calculations):
                raise ValueError("Conflicting workspace provenance revision ID")

    def file_calls(self) -> Iterator[FileReplayCall]:
        for calculation in self.calculations:
            if isinstance(calculation, _Load):
                yield calculation.call

    def code_operations(self) -> Iterator[tuple[str, ToolProvenanceOperation]]:
        """Inventory recorded and pending fits independently of the table order."""
        for call in self.calculations:
            if isinstance(call, _Call) and call.code_owner is not None:
                yield call.code_owner, call.operation
        for entry in self.entries.values():
            for item in entry.tracked_inputs:
                for step in item.steps:
                    if step.code_owner is not None:
                        yield step.code_owner, step.operation

    def filtered_checkpoint_id(self, uid: str) -> str | None:
        """Locate the displayed values that differ from the saved window source."""
        entry = self.entries.get(uid)
        if entry is None or entry.displayed == entry.source:
            return None
        return entry.displayed

    def tool_application(self, uid: str) -> Application | None:
        """Read the accepted operation before the graph is installed."""
        entry = self.entries.get(uid)
        if entry is None or not entry.tracked_inputs or entry.preview_unavailable:
            return None
        row = self.revisions[entry.source]
        if row.calculation is None:
            return None
        call = self.calculations[row.calculation]
        return row.application(call) if isinstance(call, _Call) else None

    def display_filter(self, uid: str) -> DisplayFilter | None:
        """Read the accepted display while the Manager is still opening windows."""
        displayed = self.filtered_checkpoint_id(uid)
        if displayed is None:
            return None

        row = self.revisions[displayed]
        if row.calculation is not None and row.recipe is not None:
            call = self.calculations[row.calculation]
            if (
                isinstance(call, _Call)
                and isinstance(call.operation, DisplayFilter)
                and self.recipes[row.recipe].calculation == row.calculation
                and row.operands == (("data", self.entries[uid].source),)
            ):
                return call.operation
        raise ValueError("Invalid workspace display filter")

    @classmethod
    def capture(cls, graph: ProvenanceGraph) -> typing.Self:
        """Describe the graph without opening or copying a scientific array."""
        calls = _Calculations()
        recipes: list[_Recipe] = []
        recipe_ids: dict[int, int] = {}

        def binding(value: Binding) -> _Bound:
            if isinstance(value, Follow):
                return _named(value) or ("follow", value.entry_id, value.role)
            if isinstance(value, Pin):
                return ("pin", value.revision_id)
            pending = None if value.pending is None else recipe(value.pending.recipe)
            return ("earlier", value.revision_id, pending)

        def recipe(step: Recipe | FileLoad | None) -> int | None:
            if step is None:
                return None
            key = id(step._captured)
            if key not in recipe_ids:
                inputs = (
                    tuple((name, binding(b)) for name, b in step._captured.inputs)
                    if isinstance(step, Recipe)
                    else ()
                )
                recipe_ids[key] = len(recipes)
                # A live binding already records its role. Replace can turn
                # it into an earlier step or pin with no window to consult.
                recipes.append(
                    _Recipe(
                        calculation=calls.index(step),
                        inputs=inputs,
                        source_slots=tuple(
                            item.slot
                            for item in step._captured.origins
                            if item.entry_id is None and item.role == "source"
                        )
                        if isinstance(step, Recipe)
                        else (),
                    )
                )
            return recipe_ids[key]

        revisions = {}
        for key in sorted(graph.workspace_revision_ids):
            stored = graph._revisions[key]
            revisions[key] = _Revision.capture(
                stored.record,
                calls,
                producer_id=stored.producer_id,
                recipe=recipe(stored.recipe),
                checkpointed=stored.record.checkpointed,
            )
        return cls(
            calculations=calls.values,
            recipes=recipes,
            revisions=revisions,
            entries={
                uid: _Entry(
                    source=row.source_revision_id,
                    displayed=row.revision_id,
                    recipe=recipe(row.recipe),
                    auto=row.auto,
                    stale=graph.is_stale(uid),
                    outputs=dict(row.outputs),
                    preview_unavailable=row.preview_unavailable,
                    recalculate=row.recalculate,
                    report_variables=row.report_variables,
                    tracked_inputs=tuple(
                        _ToolOperand.capture(item, binding(item.source))
                        for item in row.tracked_inputs
                    ),
                )
                for uid, row in graph._entries.items()
            },
            closed={
                uid: {role: ref.record.revision_id for role, ref in roles.items()}
                for uid, roles in graph._closed.items()
            },
            unfiltered_views=graph._unfiltered_views,
            declarations={
                uid: replace(
                    reader,
                    # Only selection operations contain mutable parameters.
                    inputs=tuple(
                        copy.deepcopy(item, calls.memo) if item.selection else item
                        for item in reader.inputs
                    ),
                    auto=uid not in graph._entries and reader.auto,
                )
                for uid, reader in graph._declared.items()
            },
            pending_updates={
                uid: state.request
                for uid, state in graph._stale.items()
                if state.request
            },
        )

    def restore(
        self,
        graph: ProvenanceGraph,
        *,
        open_entries: Mapping[str, str],
        entry_ids: Mapping[str, str],
        revision_ids: Mapping[str, str],
        checkpoint_ids: frozenset[str],
        checkpoint: Callable[[str], xr.DataArray],
        independent: bool = False,
        reports: Mapping[str, xr.Dataset | Callable[[], xr.Dataset]] | None = None,
        readers: Mapping[object, Iterable[str]] | None = None,
    ) -> None:
        """Validate and attach entries without reading data or running a step."""
        graph._write_generation()
        staged = ProvenanceGraph()
        uid_map = {
            key: (open_entries.get(key) or entry_ids.get(key) or uuid.uuid4().hex)
            for key in (*self.entries, *self.closed)
        }
        if len(set(uid_map.values())) != len(uid_map) or any(
            uid in graph._entries or uid in graph._closed for uid in uid_map.values()
        ):
            raise ValueError("Conflicting workspace graph entry IDs")

        def revision(key: str) -> str:
            return revision_ids.get(key, key)

        # A producer can outlive its first revision. Import must separate its
        # approval from the open document even when no revision IDs collide.
        new_owners: dict[str, str] = defaultdict(lambda: uuid.uuid4().hex)

        def owner_id(key: str) -> str:
            if not independent or key in revision_ids:
                return revision(key)
            return new_owners[key]

        memo: dict[int, typing.Any] = {}
        calculations: list[FileLoad | _Call] = []
        for saved in self.calculations:
            if isinstance(saved, _Load):
                source = (
                    graph._files.get(saved.source.path)
                    or staged._files.get(saved.source.path)
                    or saved.source
                )
                staged._files[source.path] = source
                calculations.append(FileLoad(source, saved.call))
            else:
                copied = copy.deepcopy(saved, memo)
                if independent and saved.code_owner is not None:
                    copied = copied.model_copy(
                        update={"code_owner": owner_id(saved.code_owner)}
                    )
                calculations.append(copied)
        recipes: list[Recipe | FileLoad] = []

        def window(uid: str) -> str:
            # Earlier calculations can refer to a window with no live followers.
            if uid not in uid_map:
                uid_map[uid] = (
                    open_entries.get(uid) or entry_ids.get(uid) or uuid.uuid4().hex
                )
            return uid_map[uid]

        def binding(value: _Bound) -> Binding:
            if value[0] == "pin":
                return Pin(revision(value[1]))
            if value[0] == "view":
                return Follow(window(value[1]), view_id=value[2])
            if value[0] == "follow" or value[0] == "output":
                uid = window(value[1])
                if value[0] == "output":
                    return Follow(uid, output_id=value[2])
                return Follow(uid, value[2])
            pending = value[2]
            return EarlierStep(
                revision(value[1]),
                None if pending is None else PendingRecipe(recipes[pending]),
            )

        for saved_recipe in self.recipes:
            index = saved_recipe.calculation
            step = calculations[index]
            if isinstance(step, FileLoad):
                if saved_recipe.inputs:
                    raise ValueError("A workspace file recipe has extra operands")
                recipes.append(step)
            else:
                inputs = tuple(
                    (slot, binding(value)) for slot, value in saved_recipe.inputs
                )
                origins = tuple(
                    InputOrigin(slot, "source") for slot in saved_recipe.source_slots
                )
                recipe = Recipe._from_snapshot(
                    step.operation,
                    inputs,
                    origins=origins,
                    code_owner=step.code_owner,
                )
                recipes.append(recipe)

        records: dict[str, _StoredRevision] = {}
        dependencies: dict[str, set[str]] = {}
        for old, saved_revision in self.revisions.items():
            key = revision(old)
            index = saved_revision.calculation
            call = None if index is None else calculations[index]
            stored_recipe = (
                None
                if saved_revision.recipe is None
                else recipes[saved_revision.recipe]
            )
            producer: Application | FileLoad | None
            if isinstance(call, _Call):
                producer = Application.from_inputs(
                    call.operation,
                    tuple(
                        (slot, revision(value))
                        for slot, value in saved_revision.operands
                    ),
                    code_owner=call.code_owner,
                    origins=tuple(
                        _load_origin(item).remap(window)
                        for item in saved_revision.origins
                    ),
                )
            else:
                producer = call
                if saved_revision.operands or saved_revision.origins:
                    raise ValueError("A workspace checkpoint has extra operands")
            backing = saved_revision.backing
            if (
                isinstance(producer, FileLoad)
                and backing is not None
                and backing.path != producer.source.path
            ):
                raise ValueError("Workspace file version refers to a different path")
            checkpointed = saved_revision.checkpointed
            records[key] = _StoredRevision(
                DataRevision(
                    key,
                    producer,
                    checkpointed,
                    backing,
                    image_cast=saved_revision.image_cast,
                    computed=saved_revision.computed,
                ),
                owner_id(saved_revision.producer_id),
                stored_recipe,
                CheckpointReader(key, checkpoint) if checkpointed else None,
                (),
            )
            parents = {revision(v) for _, v in saved_revision.operands}
            if stored_recipe is not None:
                parents.update(graph._recipe_revisions(stored_recipe))
            dependencies[key] = parents
        owners = dict(readers or {})
        programs = {}
        if graph.checkpoints is not None:
            # A tool's export script can refer to the original scan. Only the
            # saved selection can decide which editor supplies the next result.
            selections = {
                checkpoint_history(revision(self.entries[uid].source), records)[0]
                for uid, declaration in self.declarations.items()
                if declaration.selection is not None and uid in self.entries
            }
            for key, record in records.items():
                if record.record.producer is None:
                    operands = graph.checkpoints.checkpoint_inputs(key, records.keys())
                    # A detached program can read the result of another one.
                    # Resolve both in dependency order, regardless of save order.
                    if operands.links is not None and key not in selections:
                        programs[key] = operands
                        dependencies[key].update(operands.earlier_steps(records))
                    inputs = operands.revisions
                    if record.record.checkpointed:
                        owners[record] = inputs
                    else:
                        # An imported script can refer to earlier calculations
                        # even when only the final array was saved.
                        dependencies[key].update(inputs)
                        if not dependencies[key] <= records.keys():
                            raise ValueError("Missing recorded script input")
        for key in TopologicalSorter(dependencies).static_order():
            records[key].parents = tuple(records[p] for p in dependencies[key])
            if key in programs:
                programs[key].bind(records[key], records)
        staged._revisions.update(records)
        attach = _Publication(graph, records, restored=staged)
        for owner, inputs in owners.items():
            pending = {
                key: attach._visible(key, CheckpointReader(key, checkpoint))
                for key in inputs
                if key in records
            }
            if pending:
                staged._readers[owner] = pending
        for old, roles in self.closed.items():
            if not roles or ("source" in roles) != ("displayed" in roles):
                raise ValueError("Missing workspace data role for a closed window")
            staged._closed[uid_map[old]] = {
                role: records[revision(key)] for role, key in roles.items()
            }
        for old, saved_entry in self.entries.items():
            self.display_filter(old)
            uid = uid_map[old]
            source, shown = (
                revision(saved_entry.source),
                revision(saved_entry.displayed),
            )
            outputs = tuple(
                (name, revision(key)) for name, key in saved_entry.outputs.items()
            )
            for name, key in outputs:
                check_output_id(name)
                if not records[key].record.checkpointed:
                    raise ValueError("Missing retained tool output")
            if old not in open_entries:
                staged._closed[uid] = {
                    "source": records[source],
                    "displayed": records[shown],
                    **{name: records[key] for name, key in outputs},
                }
                continue
            future_recipe = (
                None if saved_entry.recipe is None else recipes[saved_entry.recipe]
            )
            if saved_entry.report_variables:
                if (
                    saved_entry.preview_unavailable
                    or reports is None
                    or old not in reports
                ):
                    raise ValueError("Missing report for an accepted calculation")
                payload = reports[old]
                records[shown].report = (
                    payload if callable(payload) else graph._capture_report(payload)
                )
            entry = ImageToolEntry(
                uid,
                shown,
                future_recipe,
                saved_entry.auto,
                source,
                outputs=outputs,
                preview_unavailable=saved_entry.preview_unavailable,
                recalculate=saved_entry.recalculate,
                report_variables=saved_entry.report_variables,
                tracked_inputs=tuple(
                    ToolInput(
                        item.name,
                        binding(item.binding),
                        revision(item.revision_id),
                        copy.deepcopy(item.selection),
                        item.primary,
                        item.views,
                        item.fixed_role,
                        item.label,
                        item.source_kind,
                        code_owners=tuple(
                            None if owner is None else owner_id(owner)
                            for owner in item.code_owners
                        ),
                    )
                    for item in saved_entry.tracked_inputs
                ),
            )
            # A virtual input may no longer be displayed by any open window.
            # Keep the exact value used by the calculation across the next save.
            for item in entry.tracked_inputs:
                attach._visible(
                    item.revision_id, CheckpointReader(item.revision_id, checkpoint)
                )
            attach.bind(
                entry,
                CheckpointReader(source, checkpoint),
                CheckpointReader(shown, checkpoint),
            )
            if saved_entry.stale:
                attach.stale.add(uid)
        # Use the writer's rules for open windows, saved inputs and readers.
        if missing := staged.checkpoint_ids_for(records) - checkpoint_ids:
            raise ValueError(
                f"Workspace is missing graph checkpoints: {sorted(missing)}"
            )
        for old, views in self.unfiltered_views.items():
            if old in open_entries or old in self.closed:
                staged._unfiltered_views[open_entries.get(old) or window(old)] = {
                    revision(view): revision(source) for view, source in views.items()
                }
        # The same import can supply both an earlier calculation and the
        # window that uses it. Resolve these references before pruning closed data.
        for old, declaration in self.declarations.items():
            if old not in open_entries:
                continue
            uid = open_entries[old]
            if staged.has_calculation(uid) or not declaration.inputs:
                raise ValueError("A saved reader must supply its own live inputs.")
            attach.declare(uid, declaration.remap(window, revision))
        for uid, row in staged._entries.items():
            if row.tracked_inputs and not row.preview_unavailable:
                accepted = records[row.revision_id].record.producer
                if isinstance(accepted, Application):
                    staged._tool_setup(accepted, row.tracked_inputs)
            if (
                row.tracked_inputs
                and uid not in attach.stale
                and staged._tool_inputs_changed(row.tracked_inputs)
            ):
                raise ValueError("Tool claims to use the current inputs")
        # A released workspace can already have declared readers. Use the same
        # edge replacement as a live edit, including when a recipe takes over.
        for old, request in self.pending_updates.items():
            if old in open_entries:
                attach.requests[open_entries[old]] = request
        for uid in graph._declared.keys() & staged._entries.keys():
            if staged.has_calculation(uid):
                attach.declare(uid, None)
                attach.recheck.add(uid)
        attach.commit()
