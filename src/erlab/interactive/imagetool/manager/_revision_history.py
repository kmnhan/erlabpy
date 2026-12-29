"""Expose a recorded step or group through the public tool interface."""

from __future__ import annotations

import functools
import typing
from dataclasses import replace

from erlab._provenance._model import (
    DerivationEntry,
    ReplayStep,
    ScriptInput,
    ToolProvenanceSpec,
    _ProvenanceDisplayRow,
    _ProvenanceStepRef,
    recipe,
)
from erlab._provenance._operations import (
    ChunkOperation,
    ComputeOperation,
    RenameOperation,
    TransposeOperation,
)

if typing.TYPE_CHECKING:
    from collections.abc import Callable

    from erlab._provenance import Application
    from erlab.interactive.imagetool.manager._operation_graph import _ManagedOperations


class _InputLabel(typing.NamedTuple):
    """Presentation of a recorded input. The graph owns its identity and role."""

    name: str
    label: str
    snapshot: str | None


_InputLabels: typing.TypeAlias = tuple[tuple[str, _InputLabel], ...]


def _inputs(application: Application, labels: _InputLabels) -> tuple[ScriptInput, ...]:
    """Name the ordered operands of this application."""
    names = dict(labels)
    inputs = []
    for origin, parent in application.recorded_inputs():
        slot = origin.slot
        label = names.get(slot) or _InputLabel(slot, slot, None)
        item = ScriptInput(
            name=label.name,
            label=label.label,
            node_uid=origin.entry_id,
            node_snapshot_token=label.snapshot,
            revision_id=parent,
            resolved_revision_id=parent,
            follow_source=origin.entry_id is not None,
            data_role=origin.role,
        )
        inputs.append(item)
    return tuple(inputs)


def describe_applications(
    applications: tuple[Application, ...],
    name: str,
    labels: _InputLabels,
) -> ToolProvenanceSpec:
    """Adapt one recorded block for a public script reader."""
    application = applications[0]
    inputs = _inputs(application, labels)
    bindings = {
        slot: item.name
        for (slot, _), item in zip(application.inputs[1:], inputs[1:], strict=True)
    }
    return recipe(
        ReplayStep(
            operation=application.operation,
            input_bindings=bindings,
        ),
        *(ReplayStep(operation=member.operation) for member in applications[1:]),
        start_label=applications[-1].operation.derivation_label(),
        active_name=name,
        script_inputs=inputs,
        primary_input=inputs[0].name,
    )


def history_rows(
    operations: _ManagedOperations,
    uid: str,
    key: str | None,
    source_label: Callable[[ScriptInput], str],
) -> list[_ProvenanceDisplayRow]:
    """Walk local calculations. Read the input history only on expansion."""
    graph = operations.graph
    store = operations.revisions
    owned = graph.editable_history(uid) if key is not None else {}

    def owner_for(item: ScriptInput, parent: str | None) -> str | None:
        if (
            owned
            and item.revision_id not in owned
            and item.follow_source
            and item.node_uid
        ):
            return item.node_uid
        return parent

    def input_row(
        item: ScriptInput,
        index: int,
        path: tuple[int, ...],
        block: str,
        primary: bool,
        owner: str | None,
    ) -> _ProvenanceDisplayRow:
        label = source_label(item)
        children = None
        parent = item.revision_id
        if parent is not None and (parent in owned or store.has_input_producer(item)):
            children = functools.partial(
                branch, parent, (*path, index), False, owner_for(item, owner)
            )
        return _ProvenanceDisplayRow(
            DerivationEntry(
                "Missing" if label == "Missing" else f"Use {item.name} from {label}",
                None,
                False,
            ),
            replay_ref=_ProvenanceStepRef("script_input", script_input_index=index),
            script_input_path=path,
            on_primary_chain=primary,
            revision_id=parent,
            recorded_input=item,
            block_revision=block,
            edit_owner_uid=owner,
            _children_factory=children,
        )

    def branch(
        current: str,
        path: tuple[int, ...],
        primary: bool,
        owner: str | None,
    ) -> tuple[_ProvenanceDisplayRow, ...]:
        rows: list[_ProvenanceDisplayRow] = []
        groups: list[tuple[str, list[_ProvenanceDisplayRow]]] = []
        source = None
        while (block := graph.history_block(current)) is not None:
            steps, _ = block
            operands = _inputs(steps[0], store.input_labels(current))
            # Every subsequent member consumes the previous member's result.
            ids = (*(step.inputs[0][1] for step in steps[1:]), current)
            filtered = graph.has_display_filter(current)
            if filtered:
                middle = len(steps) // 2
                visible = ((middle, steps[middle].operation),)
            else:
                visible = ToolProvenanceSpec._streamlined_operation_refs(
                    tuple(step.operation for step in steps)
                )
            group = []
            for index, operation in visible:
                layout = isinstance(operation, ComputeOperation | ChunkOperation) or (
                    isinstance(operation, TransposeOperation | RenameOperation)
                    and operands[0].data_role == "source"
                )
                ref = _ProvenanceStepRef("operation", operation_index=index)
                revision = ids[index]
                editable = owner is None and owned.get(revision) == "operation"
                group.append(
                    _ProvenanceDisplayRow(
                        operation.derivation_entry(),
                        operation=operation,
                        edit_ref=ref,
                        replay_ref=ref,
                        application_id=revision if editable else None,
                        block_revision=current,
                        edit_owner_uid=owner,
                        is_display_filter=filtered,
                        is_layout=layout,
                        script_input_path=path,
                        on_primary_chain=primary,
                        children=tuple(
                            input_row(item, i, path, current, False, owner)
                            for i, item in enumerate(operands[1:], 1)
                        )
                        if index == 0
                        else (),
                    )
                )
            groups.append((current, group))
            source = operands[0]
            if source.follow_source and source.revision_id not in owned:
                rows.append(input_row(source, 0, path, current, primary, owner))
                break
            path = (*path, 0)
            current = steps[0].inputs[0][1]

        file = owned.get(current) == "file" and owner is None
        spec = None if rows else store.copy_provenance(current)
        if spec is not None:
            rows = spec.display_rows(
                source_label_resolver=source_label,
                _lazy_script_inputs=True,
                _input_history=store.input_history,
                _script_input_path=path,
                _on_primary_chain=primary,
                _edit_owner_uid=owner,
            )
            if rows and file:
                rows[0] = replace(
                    rows[0], application_id=current, block_revision=current
                )
            if rows and path:
                rows[-1] = replace(rows[-1], revision_id=current)
        elif source is not None and not rows:
            rows.append(input_row(source, 0, path[:-1], groups[-1][0], primary, owner))
        for result, group in reversed(groups):
            rows.extend(group)
            if group and (result != key or not primary):
                rows[-1] = replace(rows[-1], revision_id=result)
        return tuple(rows)

    if key is not None:
        return list(branch(key, (), True, None))
    # A selection awaiting its first update has a source link. Expand only
    # the accepted input if the graph can still supply its history.
    used = graph.declared_selection(uid)
    if used is None or used.revision_id is None:
        return []
    item = ScriptInput(
        name="data",
        node_uid=used.source.entry_id,
        revision_id=used.revision_id,
        data_role=used.source.role,
    )
    if not store.has_input_producer(item):
        return []
    return [input_row(item, 0, (), used.revision_id, False, used.source.entry_id)]
