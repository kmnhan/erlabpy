"""Recover native calculations from older Manager workspaces."""

from __future__ import annotations

import contextlib
import json
import typing
from collections import Counter
from graphlib import CycleError, TopologicalSorter

from erlab._provenance._calls import AssignmentOperation, CallOperation
from erlab._provenance._graph import is_unary_group
from erlab._provenance._migration import LegacyGraph, LegacyInput
from erlab._provenance._model import ReplayStep, _SourceViewOperation
from erlab._provenance._operations import ExtensionRoutineOperation
from erlab._provenance._trust import (
    provenance_operation_requires_code_trust,
    provenance_requires_code_trust,
)
from erlab.interactive.imagetool.manager._revisions import _imported_input_labels
from erlab.interactive.imagetool.manager._workspace import _format, _revisions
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


def _bind_consumer_revisions(
    nodes: Mapping[str, _ManagedWindowNode],
    store: _ProvenanceRevisionStore,
) -> None:
    """Recover a released input ID only for the same window, role and snapshot."""
    for node in nodes.values():
        if node.is_imagetool:
            spec = node.provenance_spec
            inputs = () if spec is None else spec.replay_inputs
        else:
            inputs = node.tool_script_inputs
        for item in inputs:
            parent = nodes.get(item.node_uid or "")
            if (
                parent is None
                or not parent.is_imagetool
                or parent.current_revision_id is not None
                or not item.follow_source
                or item.revision_id is None
                or not store.has_data(item.revision_id)
                or item.node_snapshot_token != parent.source_snapshot_token
            ):
                continue
            # A released display filter can share the source token and
            # still have its own signed script. Observe that filter below.
            if item.data_role == "displayed" and (
                parent.snapshot_token != parent.source_snapshot_token
                or parent.recorded_display_filter is not None
            ):
                continue
            parent.restore_current_revision_id(item.revision_id)


def _eligible_window(node: _ManagedWindowNode) -> bool:
    if node.output_id is not None:
        return False
    # A stored program keeps its original owner and approval path. A child
    # may also have generated Python describing a separate parent selection.
    spec = node.provenance_spec
    return not (
        node.source_spec is None
        and spec is not None
        and spec.kind == "script"
        and spec.seed_code is not None
    )


class _WindowRevisions:
    """Match old window bindings to the checkpoints used by the imported graph."""

    def __init__(
        self,
        nodes: Mapping[str, _ManagedWindowNode],
        store: _ProvenanceRevisionStore,
        payloads: Mapping[str, _revisions.LegacyPayload],
    ) -> None:
        self._nodes = nodes
        self._store = store
        self._payloads = payloads
        self._keys = {
            uid: key
            for uid, node in nodes.items()
            if (key := node.current_revision_id) is not None and store.has_data(key)
        }
        self._copies: dict[str, str] = {}
        counts = Counter(self._keys.values())
        self._shared = {key for key, count in counts.items() if count > 1}

    def checkpoint(self, uid: str) -> str:
        if uid in self._copies:
            return self._copies[uid]
        if uid not in self._keys:
            self._keys[uid] = _revisions.capture_legacy_source(
                self._nodes[uid], self._payloads.get(uid)
            )
        return self._keys[uid]

    def result(self, uid: str) -> str:
        # Duplicate used to share the child checkpoint across both trees.
        # Each child needs its own recorded operands and live parent.
        key = self.checkpoint(uid)
        if key in self._shared:
            key = self._store.checkpoint_for_owner(key, owner=uid)
            self._copies[uid] = key
        return key

    def file_input(self, uid: str, spec: ToolProvenanceSpec) -> str | None:
        # Only an unedited file can use the window itself as its raw input.
        if spec.steps and uid not in self._keys:
            return None
        return _file_input(self._store, self.checkpoint(uid), spec)

    def script_inputs(
        self, spec: ToolProvenanceSpec, primary: str
    ) -> dict[str, LegacyInput] | None:
        """Recover a complete set of named inputs or leave the script unchanged."""
        # Approval applies to the complete input description at its original
        # location. Splitting a signed input would change that location.
        if provenance_requires_code_trust(spec):
            return None
        inputs = {}
        for item in spec.replay_inputs:
            operand = self._named_input(item)
            if operand is None or item.name in inputs:
                return None
            inputs[item.name] = operand
        required = {primary}
        for step in spec.steps:
            required.update(step.input_bindings.values())
        return inputs if inputs.keys() == required else None

    def _named_input(self, item: ScriptInput) -> LegacyInput | None:
        follow = item.node_uid if item.follow_source else None
        if item.follow_source and (
            (follow is not None and follow not in self._nodes)
            or (follow is None and self._store.has_input_producer(item))
        ):
            # A missing or unsupported live input must never become a fixed value.
            return None
        resolved = item.resolved_revision_id
        source = item.parsed_source_spec()
        key = item.revision_id
        if (
            not item.follow_source
            and resolved is not None
            and self._store.has_data(resolved)
        ):
            if (
                source is not None
                and source.operations
                and all(map(_supported, source.operations))
                and key is not None
                and key != resolved
                and self._store.has_data(key)
            ):
                return LegacyInput(
                    key, role=item.data_role, source=source, selected=resolved
                )
            return LegacyInput(resolved, role=item.data_role)
        if source is not None and not all(map(_supported, source.operations)):
            return None
        if key is None or not self._store.has_data(key):
            # A resolved checkpoint already includes the saved selection.
            key = resolved
            if (
                key is None
                or not self._store.has_data(key)
                or (source is not None and follow)
            ):
                return None
            source = None
        if follow is not None and key == self._keys.get(follow):
            # Move only reads of this copy. A previous revision stays as recorded.
            key = self.checkpoint(follow)
        return LegacyInput(key, follow, item.data_role, source)


def recover_legacy_graph(
    operations: _ManagedOperations,
    incoming: Iterable[_ManagedWindowNode],
    payloads: Mapping[str, _revisions.LegacyPayload],
) -> None:
    """Recover only calculations whose original inputs can be identified."""
    rows = {node.uid: node for node in incoming}
    _bind_consumer_revisions(rows, operations.revisions)
    nodes = {}
    for node in rows.values():
        if not node.is_imagetool:
            continue
        if node.pending_workspace_memory_payload is not None:
            pending = _PendingWorkspacePayloads._pending_workspace_state(node)
            if pending is None:
                continue
            attrs, state = pending
            if state.get("filter_operation") is not None:
                # Capture both arrays before discarding the released settings.
                operations.observe(node)
                for key in _format._FILTER_FIELDS:
                    state.pop(key, None)
                attrs["itool_state"] = json.dumps(state)
                node.update_pending_workspace_payload_attrs(attrs)
                continue
        elif node.recorded_display_filter is not None:
            operations.observe(node)
            continue
        if _eligible_window(node):
            nodes[node.uid] = node
    graph = LegacyGraph()
    revisions = _WindowRevisions(nodes, operations.revisions, payloads)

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
            inputs = {"data": LegacyInput(revisions.checkpoint(parent), parent)}
            primary = "data"
            steps = ReplayStep.from_source_spec(node.source_spec)
        elif spec.kind == "file" and not spec.replay_inputs:
            load = operations.legacy_file_origin(spec)
            if load is None or (raw := revisions.file_input(uid, spec)) is None:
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
            named = revisions.script_inputs(spec, primary)
            if named is None:
                continue
            inputs = named
        else:
            continue
        key = revisions.checkpoint(uid)
        if any(key == operand.revision for operand in inputs.values()):
            continue
        for operand in inputs.values():
            if operand.follow is not None:
                participants.add(operand.follow)
                if revisions.checkpoint(operand.follow) != operand.revision:
                    stale.add(uid)
        result = revisions.result(uid)
        first = graph.calculation(result, steps, primary, inputs)
        if (
            first != result
            and spec.replay_inputs
            and not is_unary_group(spec.operations)
        ):
            labels = _imported_input_labels(
                spec.model_copy(update={"steps": steps[:1]})
            )
            operations.revisions.set_input_labels(first, labels, owner=uid)
        participants.add(uid)
    if not participants:
        return
    for uid, node in nodes.items():
        if uid not in participants:
            continue
        key = revisions.checkpoint(uid)
        graph.checkpoint(key)
        graph.entry(
            uid,
            key,
            auto=node.source_auto_update,
            stale=uid in stale,
        )
    operations.restore_document(
        graph.document,
        nodes,
        {},
        {},
        checkpoint_ids=(
            key
            for key in graph.document.revisions
            if operations.revisions.has_data(key)
        ),
    )
