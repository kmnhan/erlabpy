"""Durable calculation records and refresh bindings for an ImageTool document."""

from __future__ import annotations

import typing
import uuid
from graphlib import TopologicalSorter

import pydantic

from erlab._provenance._checkpoint import FileVersion  # noqa: TC001 - Pydantic field
from erlab._provenance._graph import (
    DisplayFilter,
    ProvenanceGraph,
    _Publication,
    _StoredRevision,
    recorded_ancestry,
)
from erlab._provenance._model import (
    FileReplayCall,
    ProvenanceHashable,
    ReplayStep,
    ScriptInput,
    ScriptInputDataRole,
    ToolProvenanceOperation,
    ToolProvenanceSpec,
    _operation_is,
    parse_tool_provenance_operation,
)
from erlab._provenance._records import (
    Application,
    Binding,
    DataRevision,
    EarlierStep,
    FileLoad,
    FileSource,
    Follow,
    ImageToolEntry,
    InputOrigin,
    PendingRecipe,
    Pin,
    Recipe,
    check_id,
    check_output_id,
)
from erlab._provenance._settings import ExecutionSettings

if typing.TYPE_CHECKING:
    from collections.abc import Callable, Iterator, Mapping

    import xarray as xr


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
_Bound = (
    tuple[typing.Literal["follow"], _Id, ScriptInputDataRole]
    | tuple[typing.Literal["output"], _Id, _Id]
    | tuple[typing.Literal["pin"], _Id]
    | tuple[typing.Literal["earlier"], _Id, pydantic.NonNegativeInt | None]
)


class _Call(_Record):
    operation: _Operation
    options: dict[str, bool | str]


class _Load(_Record):
    source: FileSource
    call: FileReplayCall


class _Recipe(_Record):
    calculation: pydantic.NonNegativeInt
    inputs: tuple[tuple[str, _Bound], ...]
    source_slots: tuple[str, ...] = pydantic.Field(
        default=(), exclude_if=lambda slots: not slots
    )


class _Filter(_Record):
    operation: _Operation
    dims: tuple[ProvenanceHashable, ...]


class _RecordedRevision(_Record):
    """One accepted result. A repeat of an operand is a distinct input slot."""

    calculation: pydantic.NonNegativeInt | None
    operands: tuple[tuple[str, _Id], ...]
    origins: tuple[tuple[str, ScriptInputDataRole, _Id | None], ...] = pydantic.Field(
        default=(), exclude_if=lambda items: not items
    )
    backing: FileVersion | None = None

    @classmethod
    def capture(
        cls, record: DataRevision, calls: _Calculations, **fields: typing.Any
    ) -> typing.Self:
        producer = record.producer
        return cls(
            calculation=None if producer is None else calls.index(producer),
            operands=producer.inputs if isinstance(producer, Application) else (),
            origins=tuple(
                (item.slot, item.role, item.entry_id) for item in producer.origins
            )
            if isinstance(producer, Application)
            else (),
            backing=record.backing,
            **fields,
        )

    def application(self, call: _Call) -> Application:
        return Application(
            call.operation,
            self.operands,
            ExecutionSettings.from_options(call.options),
            origins=tuple(InputOrigin(*origin) for origin in self.origins),
        )


class _Revision(_RecordedRevision):
    producer_id: _Id
    recipe: pydantic.NonNegativeInt | None
    view: _Filter | None = None
    retain_result: bool = pydantic.Field(
        default=False, exclude_if=lambda value: not value
    )


class _Calculations:
    """Share captured settings between results and future recipes."""

    def __init__(self) -> None:
        self.values: list[_Call | _Load] = []
        self.indices: dict[tuple[int, ExecutionSettings | FileSource], int] = {}

    def index(self, step: Application | Recipe | FileLoad) -> int:
        key: tuple[int, ExecutionSettings | FileSource]
        if isinstance(step, FileLoad):
            key = (id(step._captured), step.source)
            if key not in self.indices:
                self.indices[key] = len(self.values)
                self.values.append(_Load(source=step.source, call=step._captured))
        else:
            applied = step._captured if isinstance(step, Recipe) else step
            key = (id(applied.operation), applied.execution)
            if key not in self.indices:
                self.indices[key] = len(self.values)
                self.values.append(
                    _Call(
                        operation=applied.operation, options=applied.execution.as_dict()
                    )
                )
        return self.indices[key]


class RecordedHistory(_Record):
    """Portable ancestry with no live entries, array owners or future recipes."""

    kind: typing.Literal["recorded"] = "recorded"
    roots: dict[_Id, str]
    calculations: list[_Call | _Load]
    revisions: dict[_Id, _RecordedRevision]
    # Presentation only. The ordered edges above supply all input identities.
    input_names: dict[_Id, dict[str, str]] = pydantic.Field(default_factory=dict)

    @classmethod
    def capture(
        cls,
        records: tuple[DataRevision, ...],
        roots: Mapping[str, str],
        *,
        input_names: Mapping[str, dict[str, str]] | None = None,
    ) -> typing.Self:
        calls = _Calculations()
        revisions = {
            item.revision_id: _RecordedRevision.capture(item, calls) for item in records
        }
        return cls(
            roots=dict(roots),
            calculations=calls.values,
            revisions=revisions,
            input_names={
                key: labels
                for key, labels in (input_names or {}).items()
                if key in revisions
            },
        )

    def revision(self, key: str) -> DataRevision:
        saved = self.revisions.get(key)
        if saved is None:
            raise ValueError(f"Missing recorded revision {key!r}")
        index = saved.calculation
        if index is not None and index >= len(self.calculations):
            raise ValueError("Missing recorded calculation")
        step = None if index is None else self.calculations[index]
        producer: Application | FileLoad | None
        if isinstance(step, _Call):
            if _operation_is(step.operation, "script_code"):
                raise ValueError("A recorded calculation cannot contain a script")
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
        return DataRevision(key, producer, False, saved.backing)

    def lineage(self, root: str) -> tuple[DataRevision, ...]:
        return recorded_ancestry((root,), self.revision)

    def source_names(self, lineage: tuple[DataRevision, ...]) -> dict[str, str]:
        """Allocate one notebook name per distinct external input."""
        names: dict[str, str] = {}
        preferred: dict[str, str] = {}
        for row in reversed(lineage):
            if isinstance(row.producer, Application):
                for slot, parent in row.producer.inputs:
                    name = self.input_names.get(row.revision_id, {}).get(slot)
                    if name is not None and name != slot:
                        preferred[parent] = name
                    elif slot == "data" and row.revision_id in preferred:
                        preferred.setdefault(parent, preferred[row.revision_id])
        external = {
            row.revision_id
            for row in lineage
            if row.producer is None
            or (isinstance(row.producer, FileLoad) and row.backing is None)
        }
        for row in lineage:
            if not isinstance(row.producer, Application):
                continue
            for slot, key in row.producer.inputs:
                if key not in external or key in names:
                    continue
                name = preferred.get(key, slot)
                candidate = name
                n = 2
                while candidate in names.values():
                    candidate = f"{name}_{n}"
                    n += 1
                names[key] = candidate
        for key in external - names.keys():
            names[key] = self.input_names.get(key, {}).get("data", self.roots[key])
        return names

    def bind_inputs(self, spec: ToolProvenanceSpec) -> ToolProvenanceSpec:
        """Attach the shared portable table to the selected workflow's inputs."""
        recorded_ancestry(self.roots, self.revision)
        payload = self.model_dump(mode="json")

        def attach(current: ToolProvenanceSpec) -> ToolProvenanceSpec:
            inputs = []
            for item in current.replay_inputs:
                key = item.producer_revision_id
                if key is not None and key in self.roots:
                    previous = {**payload, "roots": {key: self.roots[key]}}
                    item = item.model_copy(
                        update={
                            "provenance_spec": previous,
                        }
                    )
                elif (
                    item.provenance_spec
                    and item.provenance_spec.get("kind") != "recorded"
                ):
                    nested = item.parsed_provenance_spec()
                    if nested is not None:
                        item = item.model_copy(
                            update={
                                "provenance_spec": attach(nested).model_dump(
                                    mode="json"
                                )
                            }
                        )
                inputs.append(item)
            return current.with_replay_inputs(inputs)

        return attach(spec)

    def without_final_rename(self) -> ToolProvenanceSpec:
        """Keep the accepted input of a Rename and release the old name."""
        ((key, name),) = self.roots.items()
        ((_, previous),) = self.revisions[key].operands
        rows = self.lineage(previous)
        labels = self.input_names
        if rows[-1].producer is None:
            labels = {previous: {"data": labels.get(key, {}).get("data", "data")}}
        return RecordedHistory.capture(
            rows, {previous: name}, input_names=labels
        ).as_spec()

    def append(
        self,
        operations: tuple[ToolProvenanceOperation, ...],
        name: str,
        *,
        execution: ExecutionSettings | None = None,
    ) -> ToolProvenanceSpec:
        """Continue a detached result without changing its recorded inputs."""
        (key,) = self.roots
        rows = list(self.lineage(key))
        settings = execution or ExecutionSettings.capture()
        for operation in operations:
            applied = Application(
                operation.model_copy(deep=True), (("data", key),), settings
            )
            key = uuid.uuid4().hex
            rows.append(DataRevision(key, applied, False))
        return RecordedHistory.capture(
            tuple(rows), {key: name}, input_names=self.input_names
        ).as_spec()

    def for_reload(self) -> ToolProvenanceSpec:
        """Bind a new set of revisions to the files selected by an explicit Reload."""
        from erlab._provenance._files import _capture_loader_file, _file_loader

        (root,) = self.roots
        keys: dict[str, str] = {}
        revisions = {}
        files: dict[str, FileVersion] = {}
        for row in self.lineage(root):
            old = row.revision_id
            saved = self.revisions[old]
            key = keys[old] = uuid.uuid4().hex
            if isinstance(row.producer, FileLoad) and row.backing is not None:
                path = row.producer.source.path
                loader, kwargs, _ = _file_loader(row.producer.call)
                if path not in files:
                    version = _capture_loader_file(path, loader, kwargs)
                    if version is None:
                        raise ValueError(f"Cannot verify the new input file {path!r}.")
                    files[path] = version
                revisions[key] = saved.model_copy(update={"backing": files[path]})
            elif isinstance(row.producer, Application):
                inputs = tuple((slot, keys[parent]) for slot, parent in saved.operands)
                revisions[key] = saved.model_copy(update={"operands": inputs})
            else:
                raise ValueError("Reload needs a file for every recorded input.")
        return RecordedHistory(
            roots={keys[root]: self.roots[root]},
            calculations=self.calculations,
            revisions=revisions,
            input_names={keys[k]: v for k, v in self.input_names.items() if k in keys},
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
        by_id = {row.revision_id: row for row in lineage}
        payload = None
        inputs = []
        bindings = {}
        for slot, parent in result.inputs:
            label = labels.get(slot, slot)
            previous = None
            if by_id[parent].producer is not None:
                # The public input API can ask for a producer independently.
                # All immediate inputs share this table without expanding it.
                if payload is None:
                    payload = self.model_dump(mode="json")
                previous = {
                    **payload,
                    "roots": {parent: by_id[parent].history_output_name or label},
                }
            inputs.append(
                ScriptInput(
                    name=label,
                    revision_id=parent,
                    resolved_revision_id=parent,
                    follow_source=False,
                    data_role=result.origin(slot).role,
                    provenance_spec=previous,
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
                    execution=result.local_execution,
                ),
            ),
            script_inputs=tuple(inputs),
            primary_input=inputs[0].name,
        )


class RecordedSpec(ToolProvenanceSpec):
    """A detached public view. Only the recorded document goes to disk."""

    recording: RecordedHistory | None = pydantic.Field(exclude=True)

    @property
    def _recording(self) -> RecordedHistory | None:
        return self.recording

    @pydantic.model_serializer(mode="wrap")
    def _serialize(
        self,
        handler: pydantic.SerializerFunctionWrapHandler,
        info: pydantic.SerializationInfo,
    ) -> typing.Any:
        if self.recording is None:
            return handler(self)
        return self.recording.model_dump(mode=info.mode)

    def model_copy(
        self,
        *,
        update: Mapping[str, typing.Any] | None = None,
        deep: bool = False,
    ) -> typing.Self:
        # A caller that edits this public description is authoring a new spec.
        return super().model_copy(
            update={"recording": None, **update} if update else None, deep=deep
        )

    def display_code(self, *, parent_data: xr.DataArray | None = None) -> str | None:
        if self.recording is None:
            return super().display_code(parent_data=parent_data)
        from erlab.interactive.imagetool._provenance._graph import ReplayGraphError
        from erlab.interactive.imagetool._provenance._recorded_code import (
            _emit_recorded_lineage,
        )

        ((key, name),) = self.recording.roots.items()
        lineage = self.recording.lineage(key)
        try:
            return _emit_recorded_lineage(
                lineage,
                output_name=name,
                source_names=self.recording.source_names(lineage),
                verify_file=lambda row: row.backing is not None,
            )
        except ReplayGraphError:
            return None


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


class GraphDocument(_Record):
    version: typing.Literal[1] = 1
    calculations: list[_Call | _Load]
    recipes: list[_Recipe]
    revisions: dict[_Id, _Revision]
    entries: dict[_Id, _Entry]
    closed: dict[_Id, dict[_Id, _Id]]

    def check_shared_revisions(self, graph: ProvenanceGraph) -> None:
        """Share incoming IDs only for identical recorded calculations."""
        for key, saved in self.revisions.items():
            if not graph.has_revision(key):
                continue
            # Compare immutable recorded facts before remapping window IDs.
            # A new recipe, different placement or pending edit is independent.
            calls = _Calculations()
            local = _RecordedRevision.capture(graph._revisions[key].record, calls)
            previous = None if local.calculation is None else calls.values[0]
            incoming = (
                None
                if saved.calculation is None
                else self.calculations[saved.calculation]
            )
            if (
                local.operands != saved.operands
                or local.origins != saved.origins
                or local.backing != saved.backing
                or (previous is None) != (incoming is None)
                or (
                    previous is not None
                    and incoming is not None
                    and previous.model_dump_json() != incoming.model_dump_json()
                )
            ):
                raise ValueError("Conflicting workspace provenance revision ID")

    def file_calls(self) -> Iterator[FileReplayCall]:
        for calculation in self.calculations:
            if isinstance(calculation, _Load):
                yield calculation.call

    def operations(self) -> Iterator[tuple[str, ToolProvenanceOperation]]:
        """Visit each operation that can run from this document."""
        for index, calculation in enumerate(self.calculations):
            if isinstance(calculation, _Call):
                yield f"calculations/{index}", calculation.operation
        for key, revision in self.revisions.items():
            if revision.view is not None:
                yield f"revisions/{key}/filter", revision.view.operation

    @classmethod
    def capture(cls, graph: ProvenanceGraph) -> typing.Self:
        """Describe the graph without opening or copying a scientific array."""
        calls = _Calculations()
        recipes: list[_Recipe] = []
        recipe_ids: dict[int, int] = {}

        def binding(value: Binding) -> _Bound:
            if isinstance(value, Follow):
                if value.output_id is not None:
                    return ("output", value.entry_id, value.output_id)
                return ("follow", value.entry_id, value.role)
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
            producer = stored.record.producer
            view = stored.display_filter
            revisions[key] = _Revision.capture(
                stored.record,
                calls,
                producer_id=stored.producer_id,
                recipe=recipe(stored.recipe),
                retain_result=isinstance(producer, Application)
                and stored.record.checkpointed,
                view=None
                if view is None
                else _Filter(operation=view.operation, dims=view.input_dims),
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
                )
                for uid, row in graph._entries.items()
            },
            closed={
                uid: {role: ref.record.revision_id for role, ref in roles.items()}
                for uid, roles in graph._closed.items()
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
        reader_ids: frozenset[str] = frozenset(),
    ) -> None:
        """Validate and attach entries without reading data or running a step."""
        graph._write_generation()
        staged = ProvenanceGraph(release_checkpoint=graph._release_checkpoint)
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

        calculations: list[FileLoad | _Call] = []
        for saved in self.calculations:
            if isinstance(saved, _Load):
                existing = graph._files.get(saved.source.path)
                source = existing or saved.source
                staged._files[source.path] = source
                calculations.append(FileLoad(source, saved.call))
            else:
                calculations.append(saved)
        recipes: list[Recipe | FileLoad] = []

        def window(uid: str) -> str:
            # Earlier calculations can refer to a window with no live followers.
            if uid not in uid_map:
                uid_map[uid] = entry_ids.get(uid) or uuid.uuid4().hex
            return uid_map[uid]

        def binding(value: _Bound) -> Binding:
            if value[0] == "pin":
                return Pin(revision(value[1]))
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

        captured_calls: dict[int, Recipe] = {}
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
                if index in captured_calls:
                    captured_step = captured_calls[index]._captured
                    recipe = Recipe._from_snapshot(
                        captured_step.operation,
                        inputs,
                        execution=captured_step.execution,
                        origins=origins,
                    )
                else:
                    recipe = Recipe(
                        step.operation,
                        inputs,
                        execution=ExecutionSettings.from_options(step.options),
                        origins=origins,
                    )
                    captured_calls[index] = recipe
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
                captured = captured_calls.get(index) if index is not None else None
                producer = Application(
                    call.operation
                    if captured is None
                    else captured._captured.operation,
                    tuple(
                        (slot, revision(value))
                        for slot, value in saved_revision.operands
                    ),
                    ExecutionSettings.from_options(call.options),
                    origins=tuple(
                        InputOrigin(
                            slot, role, window(uid) if uid is not None else None
                        )
                        for slot, role, uid in saved_revision.origins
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
            checkpointed = (
                not isinstance(producer, Application) or saved_revision.retain_result
            )
            view = saved_revision.view
            if view is not None and not isinstance(producer, Application):
                raise ValueError(
                    "A workspace display filter needs a recorded calculation"
                )
            records[key] = _StoredRevision(
                DataRevision(key, producer, checkpointed, backing),
                revision(saved_revision.producer_id),
                stored_recipe,
                checkpoint if checkpointed else None,
                (),
                None
                if view is None
                else DisplayFilter(
                    view.operation,
                    view.dims,
                    typing.cast("Application", producer).execution,
                ),
            )
            parents = {revision(v) for _, v in saved_revision.operands}
            if stored_recipe is not None:
                parents.update(graph._recipe_revisions(stored_recipe))
            dependencies[key] = parents
        for key in TopologicalSorter(dependencies).static_order():
            records[key].parents = tuple(records[p] for p in dependencies[key])
        staged._revisions.update(records)

        required = {
            key for key, record in records.items() if record.record.checkpointed
        }
        for old in self.entries.keys() & open_entries.keys():
            required.update(
                revision(key)
                for key in (self.entries[old].source, self.entries[old].displayed)
            )
        for key in records.keys() & reader_ids:
            required.add(key)
            staged._readers[key] = staged._hold_visible(key, checkpoint)
        if missing := required - checkpoint_ids:
            raise ValueError(
                f"Workspace is missing graph checkpoints: {sorted(missing)}"
            )
        for old, roles in self.closed.items():
            if not roles or ("source" in roles) != ("displayed" in roles):
                raise ValueError("Missing workspace data role for a closed window")
            staged._closed[uid_map[old]] = {
                role: records[revision(key)] for role, key in roles.items()
            }
        update = _Publication(staged)
        for old, saved_entry in self.entries.items():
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
            entry = ImageToolEntry(
                uid,
                shown,
                future_recipe,
                saved_entry.auto,
                source,
                outputs=outputs,
                preview_unavailable=saved_entry.preview_unavailable,
            )
            update.bind(entry, checkpoint, checkpoint)
            if saved_entry.stale:
                update.stale.add(uid)
        update.commit()
        for entry in staged._entries.values():
            key = entry.revision_id
            while key != entry.source_revision_id:
                display = records[key]
                producer = display.record.producer
                if (
                    not isinstance(producer, Application)
                    or len(producer.inputs) != 1
                    or not isinstance(display.recipe, Recipe)
                ):
                    raise ValueError("Invalid workspace display filter revisions")
                key = producer.inputs[0][1]
        # Resolve every selector before pruning the outputs of a closed tool.
        sources = staged._check_recipes(
            {uid: entry.recipe for uid, entry in staged._entries.items()}
        )
        for uid, parents in sources.items():
            for source, roles in parents.items():
                staged._followers.setdefault(source, {})[uid] = roles
        for uid in staged._closed.keys() & staged._followers.keys():
            staged._trim_closed_outputs(uid)
        graph._files.update(staged._files)
        graph._revisions.update(staged._revisions)
        graph._displayed.update(staged._displayed)
        graph._readers.update(staged._readers)
        graph._entries.update(staged._entries)
        graph._entry_roots.update(staged._entry_roots)
        graph._closed.update(
            {
                uid: roles
                for uid, roles in staged._closed.items()
                if uid in staged._followers
            }
        )
        graph._followers.update(staged._followers)
        graph._stale.update(staged._stale)
        graph._generation += 1
