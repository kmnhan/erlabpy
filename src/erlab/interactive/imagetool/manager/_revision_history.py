"""Read compatibility descriptions from accepted calculations without their arrays."""

from __future__ import annotations

import typing
from dataclasses import dataclass

from erlab._provenance._model import (
    ReplayStep,
    ScriptInput,
    ToolProvenanceSpec,
    compose_full_provenance,
    full_data,
    recipe,
)
from erlab.interactive.imagetool._provenance._trust import (
    provenance_operation_requires_code_trust,
    provenance_requires_code_trust,
)

if typing.TYPE_CHECKING:
    from collections.abc import Callable, Container, Mapping

    from erlab._provenance import Application
    from erlab.interactive.imagetool.manager._revisions import _ProvenanceRevision


class _InputLabel(typing.NamedTuple):
    """Presentation of a recorded input. The graph owns its identity and role."""

    name: str
    label: str
    snapshot: str | None


_InputLabels: typing.TypeAlias = tuple[tuple[str, _InputLabel], ...]


def describe_applications(
    applications: tuple[Application, ...],
    name: str,
    labels: Mapping[str, _InputLabel],
    has_provenance: Callable[[str], bool],
    *,
    selections: Mapping[str, ScriptInput] | None = None,
) -> ToolProvenanceSpec:
    """Describe a calculation from its recorded inputs in the live or saved graph."""
    application = applications[0]
    inputs = []
    bindings = {}
    for origin, parent in application.recorded_inputs():
        slot = origin.slot
        label = labels.get(slot) or _InputLabel(slot, slot, None)
        # The graph consumes the selected checkpoint. Standalone Python needs
        # the raw input and its selection for as long as that edge stays fixed.
        saved = selections.get(slot) if selections else None
        if saved is not None:
            item = saved.model_copy(deep=True)
        else:
            item = ScriptInput(
                name=label.name,
                label=label.label,
                node_uid=origin.entry_id,
                node_snapshot_token=label.snapshot,
                revision_id=parent,
                resolved_revision_id=parent,
                follow_source=origin.entry_id is not None,
                data_role=origin.role,
                provenance_from_revision=has_provenance(parent),
            )
        inputs.append(item)
        if slot != "data":
            bindings[slot] = item.name
    return recipe(
        ReplayStep(
            operation=application.operation,
            input_bindings=bindings,
            execution=application.local_execution,
        ),
        *(
            ReplayStep(operation=member.operation, execution=member.local_execution)
            for member in applications[1:]
        ),
        start_label=applications[-1].operation.derivation_label(),
        active_name=name,
        script_inputs=inputs,
        primary_input=inputs[0].name,
    )


@dataclass(frozen=True, slots=True)
class _RecordedRecipe:
    """Share only sealed applications. The graph may release their checkpoints."""

    steps: tuple[Application, ...]
    name: str
    labels: _InputLabels
    # An input may gain a description later, after a merge or a partial import.
    producers: frozenset[str]


@dataclass(frozen=True, slots=True)
class _RecordedDisplay:
    """The old display format appends filter operations to its source history."""

    steps: tuple[Application, ...]
    source: _RevisionHistory


_RevisionHistory: typing.TypeAlias = (
    _RecordedRecipe | _RecordedDisplay | ToolProvenanceSpec | None
)


def description(history: _RevisionHistory) -> ToolProvenanceSpec | None:
    """Recreate the recorded description without consulting current window bindings."""
    if history is None or isinstance(history, ToolProvenanceSpec):
        return history
    filters = []
    while isinstance(history, _RecordedDisplay):
        filters.append(history.steps)
        history = history.source
    if isinstance(history, _RecordedRecipe):
        spec = describe_applications(
            history.steps,
            history.name,
            dict(history.labels),
            history.producers.__contains__,
        )
    else:
        spec = history
    for steps in reversed(filters):
        spec = compose_full_provenance(
            spec, full_data(*(step.operation for step in steps))
        )
    return spec


def project_history(
    steps: tuple[Application, ...],
    record: _ProvenanceRevision,
    records: Mapping[str, _ProvenanceRevision],
    *,
    display: bool,
    omitted: Container[str] = (),
) -> _RecordedRecipe | _RecordedDisplay | None:
    """Use the same rules for live revisions, workspace saves and early import."""
    if not steps:
        return None
    history: _RecordedRecipe | _RecordedDisplay
    if display:
        source = records.get(steps[0].inputs[0][1])
        history = _RecordedDisplay(steps, None if source is None else source._history)
    else:
        name = record.output_alias or steps[-1].operation._recorded_output_name()
        if name is None or any(
            provenance_operation_requires_code_trust(step.operation) for step in steps
        ):
            return None
        # Import can see a result before its inputs. An omitted description
        # still supplies a producer, whereas an explicit null does not.
        producers = frozenset(
            parent
            for _, parent in steps[0].inputs
            if parent in omitted
            or (parent in records and records[parent]._history is not None)
        )
        history = _RecordedRecipe(steps, name, record.input_labels, producers)
        # An ordinary save borrows the very same operation settings. Compare
        # their edges and names without constructing either full description.
        previous = record._history
        if (
            isinstance(previous, _RecordedRecipe)
            and len(previous.steps) == len(steps)
            and all(
                a.operation is b.operation
                for a, b in zip(previous.steps, steps, strict=True)
            )
            and history == previous
        ):
            return previous
        if previous is None:
            return history
    spec = description(history)
    # A display can include its source script. Never remove or introduce a
    # signed location when reconstructing it from the graph.
    if spec is None or (display and provenance_requires_code_trust(spec)):
        return None
    # On import the missing field requests a description. Otherwise keep the
    # original unless the persisted values (including NaNs) agree exactly.
    original = description(record._history)
    if original is not None and original.model_dump_json() != spec.model_dump_json():
        return None
    return history
