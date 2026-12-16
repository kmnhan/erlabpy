"""Recover native calculations from older Manager workspaces."""

from __future__ import annotations

import contextlib
import typing
from graphlib import CycleError, TopologicalSorter

from erlab._provenance._calls import AssignmentOperation, CallOperation
from erlab._provenance._migration import LegacyGraph, LegacyInput
from erlab._provenance._model import ReplayStep, _SourceViewOperation
from erlab._provenance._operations import ExtensionRoutineOperation
from erlab.interactive.imagetool._provenance._trust import (
    provenance_operation_requires_code_trust,
)
from erlab.interactive.imagetool.manager._workspace import _revisions
from erlab.interactive.imagetool.manager._workspace._pending import (
    _PendingWorkspacePayloads,
)

if typing.TYPE_CHECKING:
    from collections.abc import Iterable, Iterator, Mapping

    from erlab._provenance._model import (
        ScriptInput,
        ToolProvenanceOperation,
        ToolProvenanceSpec,
    )
    from erlab.interactive.imagetool.manager._operation_graph import _ManagedOperations
    from erlab.interactive.imagetool.manager._revisions import _ProvenanceRevisionStore
    from erlab.interactive.imagetool.manager._wrapper import _ManagedWindowNode


def _supported(operation: ToolProvenanceOperation) -> bool:
    # Keep signed locations and legacy execution contexts on their original path.
    return (
        isinstance(
            operation, (CallOperation, AssignmentOperation, _SourceViewOperation)
        )
        and not isinstance(operation, ExtensionRoutineOperation)
        and "data" not in operation.input_slots()
        and not provenance_operation_requires_code_trust(operation)
    )


def _file_input(
    store: _ProvenanceRevisionStore, key: str, spec: ToolProvenanceSpec
) -> str | None:
    """Walk only recorded edits. A previous refresh is not an input."""
    while spec.steps:
        current = store.get(key)
        if (
            current is None
            or not current.primary_checkpoint_required
            or current.primary_revision_id is None
        ):
            return None
        key = current.primary_revision_id
        record = store.get(key)
        previous = None if record is None else record.provenance_spec
        if (
            previous is None
            or previous.kind != "file"
            or previous.file_load_source != spec.file_load_source
            or len(previous.steps) >= len(spec.steps)
            or any(
                a.model_dump_json() != b.model_dump_json()
                for a, b in zip(previous.steps, spec.steps, strict=False)
            )
        ):
            return None
        spec = previous
    return key if store.has_data(key) else None


def _named_input(
    item: ScriptInput,
    nodes: Mapping[str, _ManagedWindowNode],
    store: _ProvenanceRevisionStore,
) -> LegacyInput | None:
    follow = item.node_uid if item.follow_source else None
    if item.follow_source and (
        (follow is not None and follow not in nodes)
        or (follow is None and item.has_recorded_producer)
    ):
        # A missing or unsupported live input must never become a fixed value.
        return None
    resolved = item.resolved_revision_id
    if not item.follow_source and resolved is not None and store.has_data(resolved):
        # A fixed input already includes the saved selection and its settings.
        return LegacyInput(resolved, role=item.data_role)
    source = item.parsed_source_spec()
    if source is not None and not all(map(_supported, source.operations)):
        return None
    key = item.revision_id
    if key is None or not store.has_data(key):
        # A resolved checkpoint already includes the saved selection.
        key = resolved
        if key is None or not store.has_data(key) or (source is not None and follow):
            return None
        source = None
    return LegacyInput(key, follow, item.data_role, source)


def _ordered_nodes(
    nodes: Mapping[str, _ManagedWindowNode],
) -> Iterator[tuple[str, set[str]]]:
    """Consider live parents first, including parents with a legacy recipe."""
    sources: dict[str, set[str]] = {}
    for uid, node in nodes.items():
        spec = node.provenance_spec
        if (
            node.source_spec is not None
            and node.parent_uid is not None
            and node.parent_uid in nodes
        ):
            sources[uid] = {node.parent_uid}
        elif spec is not None:
            sources[uid] = {
                item.node_uid
                for item in spec.replay_inputs
                if item.follow_source
                and item.node_uid is not None
                and item.node_uid in nodes
            }
    dependencies = TopologicalSorter(sources)
    # A cycle in old live links leaves unrelated branches available.
    with contextlib.suppress(CycleError):
        dependencies.prepare()
    while dependencies.is_active():
        for uid in dependencies.get_ready():
            yield uid, sources.get(uid, set())
            dependencies.done(uid)


def _known_revisions(
    nodes: Mapping[str, _ManagedWindowNode],
    store: _ProvenanceRevisionStore,
) -> dict[str, str]:
    keys: dict[str, str] = {}

    # Older documents may keep the only reference to a shared revision on
    # its consumers. A window can have moved since they read that value.
    for node in nodes.values():
        if node.current_revision_id is not None and store.has_data(
            node.current_revision_id
        ):
            keys[node.uid] = node.current_revision_id
        spec = node.provenance_spec
        if spec is None:
            continue
        for item in spec.replay_inputs:
            if (
                item.node_uid is not None
                and item.node_uid in nodes
                and item.revision_id is not None
                and store.has_data(item.revision_id)
                and item.node_snapshot_token
                == nodes[item.node_uid].snapshot_token_for_role(item.data_role)
            ):
                keys.setdefault(item.node_uid, item.revision_id)

    return keys


def _eligible_window(node: _ManagedWindowNode) -> bool:
    if not node.is_imagetool or node.output_id is not None:
        return False
    # A stored program keeps its original owner and approval path. A child
    # may also have generated Python describing a separate parent selection.
    spec = node.provenance_spec
    if (
        node.source_spec is None
        and spec is not None
        and spec.kind == "script"
        and spec.seed_code is not None
    ):
        return False
    if node.pending_workspace_memory_payload is None:
        return node.recorded_display_filter is None
    attrs = node.pending_workspace_payload_attrs
    # Do not open unrelated hidden arrays or decode their filter operations.
    return (
        attrs is not None
        and _PendingWorkspacePayloads._saved_display_filter(attrs.get("itool_state"))[0]
        is None
    )


def recover_legacy_graph(
    operations: _ManagedOperations, incoming: Iterable[_ManagedWindowNode]
) -> None:
    """Recover only calculations whose original inputs can be identified."""
    nodes = {node.uid: node for node in incoming if _eligible_window(node)}
    store = operations.revisions
    graph = LegacyGraph()
    keys = _known_revisions(nodes, store)

    def checkpoint(uid: str) -> str:
        if uid not in keys:
            keys[uid] = _revisions.capture_legacy_source(nodes[uid])
        return keys[uid]

    stale: set[str] = set()
    participants: set[str] = set()
    for uid, parents in _ordered_nodes(nodes):
        node = nodes[uid]
        spec = node.provenance_spec
        if (
            node.source_state != "fresh"
            or parents & stale
            or (
                spec is not None
                and spec.replay_inputs
                and operations.manager.dependency_status_for_uid(uid) == "changed"
            )
        ):
            stale.add(uid)
        if spec is None or node.source_binding is not None:
            continue
        if any(
            step.context_names
            or step.legacy_context is not None
            or not _supported(step.operation)
            for step in spec.steps
        ):
            continue
        if node.source_spec is not None:
            parent = node.parent_uid
            if (
                parent is None
                or parent not in nodes
                or node.source_state != "fresh"
                or not all(map(_supported, node.source_spec.operations))
            ):
                continue
            inputs = {"data": LegacyInput(checkpoint(parent), parent)}
            primary = "data"
            steps = ReplayStep.from_source_spec(node.source_spec)
        elif spec.kind == "file" and not spec.replay_inputs:
            if spec.steps and uid not in keys:
                continue
            load = operations.legacy_file_origin(spec)
            if (
                load is None
                or (raw := _file_input(store, checkpoint(uid), spec)) is None
            ):
                continue
            graph.checkpoint(raw, load)
            participants.add(uid)
            if not spec.steps:
                continue
            inputs = {"data": LegacyInput(raw, earlier=True)}
            primary = "data"
            steps = spec.steps
        elif (
            spec.kind == "script"
            and spec.seed_code is None
            and spec.replay_primary_input is not None
        ):
            primary = spec.replay_primary_input
            steps = spec.steps
            inputs = {
                item.name: operand
                for item in spec.replay_inputs
                if (operand := _named_input(item, nodes, store)) is not None
            }
            required = {
                primary,
                *(name for step in steps for name in step.input_bindings.values()),
            }
            if required != inputs.keys() or len(inputs) != len(spec.replay_inputs):
                continue
        else:
            continue
        key = checkpoint(uid)
        if any(key == operand.revision for operand in inputs.values()):
            continue
        for operand in inputs.values():
            if operand.follow is not None:
                participants.add(operand.follow)
                if checkpoint(operand.follow) != operand.revision:
                    stale.add(uid)
        graph.calculation(key, steps, primary, inputs)
        participants.add(uid)
    if not participants:
        return
    for uid, node in nodes.items():
        if uid not in participants:
            continue
        key = checkpoint(uid)
        graph.checkpoint(key)
        graph.entry(
            uid,
            key,
            parent=node.parent_uid,
            auto=node.source_auto_update,
            stale=uid in stale,
        )
    operations.restore_document(graph.document, nodes, {}, {})
