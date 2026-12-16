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
    _group_members,
    _StoredRevision,
    recorded_display,
)
from erlab._provenance._model import (
    FileReplayCall,
    ProvenanceHashable,
    ScriptInputDataRole,
    ToolProvenanceOperation,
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


class _Revision(_Record):
    producer_id: _Id
    calculation: pydantic.NonNegativeInt | None
    operands: tuple[tuple[str, _Id], ...]
    recipe: pydantic.NonNegativeInt | None
    # A pending edit can change the recipe without changing the recorded input.
    origins: tuple[tuple[str, ScriptInputDataRole, _Id | None], ...] = pydantic.Field(
        default=(), exclude_if=lambda items: not items
    )
    backing: FileVersion | None = None
    view: _Filter | None = None
    retain_result: bool = pydantic.Field(
        default=False, exclude_if=lambda value: not value
    )


class _Entry(_Record):
    source: _Id
    displayed: _Id
    recipe: pydantic.NonNegativeInt | None
    auto: bool
    stale: bool
    parent: _Id | None
    order: int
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

    def _application(self, key: str) -> Application | None:
        """Read the recorded call before the importer assigns new IDs."""
        saved = self.revisions.get(key)
        if saved is None or saved.calculation is None or saved.recipe is None:
            return None
        call = self.calculations[saved.calculation]
        if not isinstance(call, _Call):
            return None
        return Application(
            call.operation,
            saved.operands,
            ExecutionSettings.from_options(call.options),
            origins=tuple(InputOrigin(*origin) for origin in saved.origins),
        )

    def history_applications(self, key: str) -> tuple[Application, ...]:
        """Read a saved step, edit group or display without a checkpoint or window."""
        result = self._application(key)
        if result is None:
            return ()
        view = self.revisions[key].view
        if view is not None:
            return recorded_display(
                result,
                DisplayFilter(view.operation, view.dims, result.execution),
                self._application,
            )
        # Only the final member describes the complete group. Earlier
        # revisions carry their own single step for a direct reference.
        marker = result.operation.group
        if marker is None or marker.index != marker.size - 1:
            return (result,)

        # This read precedes validation of the complete graph on import.
        seen = {key}

        def previous(member: tuple[str, Application]) -> tuple[str, Application] | None:
            current, applied = member
            recipe = self.revisions[current].recipe
            inputs = () if recipe is None else self.recipes[recipe].inputs
            if not inputs or inputs[0][1][0] != "earlier":
                return None
            parent = applied.inputs[0][1]
            if parent in seen:
                raise ValueError("Cycle in recorded operation group")
            seen.add(parent)
            step = self._application(parent)
            return None if step is None else (parent, step)

        return tuple(
            step
            for _, step in _group_members(
                (key, result), lambda item: item[1].operation, previous
            )
        )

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
        calculations: list[_Call | _Load] = []
        calls: dict[tuple[int, ExecutionSettings | FileSource], int] = {}
        recipes: list[_Recipe] = []
        recipe_ids: dict[int, int] = {}

        def calculation(step: Application | Recipe | FileLoad) -> int:
            key: tuple[int, ExecutionSettings | FileSource]
            if isinstance(step, FileLoad):
                key = (id(step._captured), step.source)
                if key not in calls:
                    calls[key] = len(calculations)
                    calculations.append(_Load(source=step.source, call=step._captured))
            else:
                applied = step._captured if isinstance(step, Recipe) else step
                key = (id(applied.operation), applied.execution)
                if key not in calls:
                    calls[key] = len(calculations)
                    calculations.append(
                        _Call(
                            operation=applied.operation,
                            options=applied.execution.as_dict(),
                        )
                    )
            return calls[key]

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
                        calculation=calculation(step),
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
            revisions[key] = _Revision(
                producer_id=stored.producer_id,
                calculation=None if producer is None else calculation(producer),
                operands=producer.inputs if isinstance(producer, Application) else (),
                recipe=recipe(stored.recipe),
                origins=tuple(
                    (item.slot, item.role, item.entry_id) for item in producer.origins
                )
                if isinstance(producer, Application)
                else (),
                backing=stored.record.backing,
                retain_result=isinstance(producer, Application)
                and stored.record.checkpointed,
                view=None
                if view is None
                else _Filter(operation=view.operation, dims=view.input_dims),
            )
        return cls(
            calculations=calculations,
            recipes=recipes,
            revisions=revisions,
            entries={
                uid: _Entry(
                    source=row.source_revision_id,
                    displayed=row.revision_id,
                    recipe=recipe(row.recipe),
                    auto=row.auto,
                    stale=graph.is_stale(uid),
                    parent=row.parent_id,
                    order=row.order,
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
    ) -> None:
        """Validate and attach entries without reading data or running a step."""
        graph._write_generation()
        staged = ProvenanceGraph(release_display=graph._release_display)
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
        next_order = (
            max((entry.order for entry in graph._entries.values()), default=-1) + 1
        )
        for old, saved_entry in sorted(
            self.entries.items(), key=lambda item: item[1].order
        ):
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
                open_entries.get(saved_entry.parent)
                if saved_entry.parent is not None
                else None,
                next_order + saved_entry.order,
                source,
                outputs=outputs,
                preview_unavailable=saved_entry.preview_unavailable,
            )
            staged._bind_entry(entry, checkpoint, checkpoint)
            if saved_entry.stale:
                staged._stale.add(uid)
        for uid, entry in staged._entries.items():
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
            if entry.recipe is not None:
                staged._index_sources(
                    uid, None, staged._check_recipe(uid, entry.recipe)
                )
        # The host owns any skipped windows. Keep a closed input only while
        # one of the imported entries still follows it.
        for uid in staged._closed.keys() & staged._followers.keys():
            staged._trim_closed_outputs(uid)
        graph._files.update(staged._files)
        graph._revisions.update(staged._revisions)
        graph._displayed.update(staged._displayed)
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
