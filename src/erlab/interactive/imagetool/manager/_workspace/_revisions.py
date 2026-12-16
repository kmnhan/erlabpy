"""Workspace metadata and immutable objects for provenance revisions."""

from __future__ import annotations

import json
import typing
from collections.abc import Mapping
from dataclasses import replace
from graphlib import CycleError, TopologicalSorter

from erlab._provenance._code import _validate_active_name
from erlab._provenance._document import GraphDocument
from erlab._provenance._migration import parse_legacy_history
from erlab._provenance._model import parse_tool_provenance_spec
from erlab.interactive import _persistence_constants
from erlab.interactive.imagetool import _serialization
from erlab.interactive.imagetool._provenance._trust import (
    provenance_requires_code_trust,
)
from erlab.interactive.imagetool.manager._revision_history import (
    _InputLabel,
    _InputLabels,
    description,
    project_history,
)
from erlab.interactive.imagetool.manager._revisions import (
    _imported_input_labels,
    _ProvenanceRevision,
    _ProvenanceRevisionStore,
    _RevisionCheckpoint,
    _RevisionCheckpointSource,
    _script_input_revision_ids,
    _spec_revision_ids,
    _transform_output_alias,
)
from erlab.interactive.imagetool.manager._workspace import _arrays as workspace_arrays
from erlab.interactive.imagetool.manager._workspace import _format as workspace_format
from erlab.interactive.imagetool.manager._workspace._pending import (
    _PendingWorkspacePayloads,
)
from erlab.interactive.imagetool.manager._workspace._storage import (
    _WorkspaceObjectWrite,
)
from erlab.interactive.imagetool.manager._workspace._store import WorkspaceStore
from erlab.interactive.imagetool.manager._wrapper import _ImageToolWrapper

if typing.TYPE_CHECKING:
    import os
    from collections.abc import Callable, Collection, Iterable

    import xarray as xr

    from erlab._provenance._graph import ProvenanceGraph
    from erlab._provenance._model import ToolProvenanceSpec
    from erlab.interactive.imagetool.manager._mainwindow import ImageToolManager
    from erlab.interactive.imagetool.manager._wrapper import _ManagedWindowNode


def capture_legacy_source(node: _ManagedWindowNode) -> str:
    """Capture a source revision without opening a hidden ImageTool."""
    pending = node.pending_workspace_memory_payload
    store = node.manager._provenance_revisions
    spec = node.provenance_for_role("source")
    # Keep executable metadata at the location reviewed by the user. The
    # row still owns its history, including any inline producer descriptions.
    if spec is not None and provenance_requires_code_trust(spec):
        spec = None
    if pending is None:
        return store.add(
            node.data_for_role("source"),
            spec,
            source_owner_uid=node.uid,
            graph_owned=True,
        )

    path, group = pending
    attrs = node.pending_workspace_payload_attrs
    name = node.name or None
    source_input_ndim = (
        node.source_input_ndim if isinstance(node, _ImageToolWrapper) else None
    )

    def read_source(file_path: str, group_path: str) -> xr.DataArray:
        opened = workspace_arrays.open_workspace_dataset(
            file_path, group_path, chunks={}
        )
        return _PendingWorkspacePayloads._workspace_imagetool_source_data_from_payload(
            opened,
            attrs=attrs,
            name=name,
            source_input_ndim=source_input_ndim,
            data_role="source",
        )

    return store.add(
        spec=spec,
        source_owner_uid=node.uid,
        graph_owned=True,
        source=_RevisionCheckpointSource(
            str(path),
            group,
            read_source,
            node.manager._workspace_controller._workspace_document_access(path),
            is_revision_group=False,
        ),
    )


def retained_revision_ids(
    manager: ImageToolManager,
    *,
    include_retained_roots: bool = True,
    legacy_only: bool = False,
) -> frozenset[str]:
    ids = (
        set(manager._provenance_revisions.retained_roots)
        if include_retained_roots
        else set()
    )
    graph = manager._operations.graph if legacy_only else None
    for node in manager._tool_graph.nodes.values():
        if node._legacy_source_history_id is not None:
            ids.add(node._legacy_source_history_id)
        ids.update(_spec_revision_ids(node.source_spec))
        ids.update(_script_input_revision_ids(node.active_tool_script_inputs))
        # A native result's compatibility description repeats the graph inputs.
        # Only a separate legacy owner needs those inputs as saved arrays.
        if graph is not None and node.is_imagetool and node.uid in graph:
            if graph.has_recipe(node.uid):
                continue
            ids.add(graph.source_revision(node.uid))
        else:
            ids.update(node.active_revision_ids())
        key = (
            manager._operations.displayed_recipe_revision(node)
            if node.imagetool is not None
            else None
        )
        if key is None:
            ids.update(_spec_revision_ids(node.passive_displayed_provenance_spec))
        else:
            ids.update(manager._provenance_revisions.input_ids(key))
    return frozenset(ids)


def workspace_records(
    manager: ImageToolManager, graph_ids: Collection[str]
) -> tuple[_ProvenanceRevision, ...]:
    """Include each checkpoint needed by either a native or a legacy reader."""
    graph = manager._operations.graph
    existing = {
        record.revision_id: record
        for record in manager._provenance_revisions.reachable(
            retained_revision_ids(manager).union(graph_ids)
        )
    }
    for key in sorted(graph._checkpoint_ids_for(graph_ids)):
        record = existing.get(key)
        if record is None:
            existing[key] = _ProvenanceRevision(
                key, None, checkpoint=_RevisionCheckpoint()
            )
            continue
        if record.checkpoint is None:
            existing[key] = replace(record, checkpoint=_RevisionCheckpoint())
    return tuple(existing.values())


def _read_input_labels(
    value: object, operands: tuple[tuple[str, str], ...]
) -> _InputLabels:
    """Validate slot names and notebook variables before exposing saved history."""
    if not isinstance(value, dict):
        raise TypeError("Workspace input labels must be an object")
    slots = {slot for slot, _ in operands}
    if slots and not value.keys() <= slots:
        raise ValueError("Unknown workspace input label slot")
    # Inputs without a saved alias use their slot as the Python variable name.
    names = slots.difference(value)
    labels = []
    for slot, fields in value.items():
        if (
            _validate_active_name(slot) is None
            or not isinstance(fields, list)
            or len(fields) != 3
        ):
            raise ValueError("Invalid workspace input label")
        name, label, token = fields
        if (
            _validate_active_name(name) is None
            or name in names
            or not isinstance(label, str)
            or not label.strip()
            or (token is not None and (not isinstance(token, str) or not token))
        ):
            raise ValueError("Invalid workspace input label")
        names.add(name)
        labels.append((slot, _InputLabel(name, label, token)))
    return tuple(labels)


def revision_manifest_entry(
    record: _ProvenanceRevision, *, from_graph: bool = False
) -> dict[str, typing.Any]:
    entry: dict[str, typing.Any] = {
        "revision_id": record.revision_id,
        "checkpoint_object_id": (
            record.checkpoint_object_id if record.checkpoint is not None else None
        ),
        "primary_revision_id": record.primary_revision_id,
        "source_owner_uid": record.source_owner_uid,
    }
    # An explicit null is a checkpoint without a description. An absent
    # field delegates the description to the saved calculation.
    if not from_graph:
        spec = record.provenance_spec
        entry["provenance_spec"] = (
            None if spec is None else spec.model_dump(mode="json")
        )
    if not record.primary_checkpoint_required:
        entry["primary_checkpoint_required"] = False
    if record.output_alias is not None:
        entry["output_alias"] = record.output_alias
    if record.input_labels:
        entry["input_labels"] = {
            slot: list(label) for slot, label in record.input_labels
        }
    return entry


def revision_manifest_entries(
    records: tuple[_ProvenanceRevision, ...], document: GraphDocument | None
) -> list[dict[str, typing.Any]]:
    """Omit only descriptions that the workspace reader reproduces exactly."""
    if document is None:
        return [revision_manifest_entry(record) for record in records]
    by_id = {row.revision_id: row for row in records}
    entries = []
    for record in records:
        from_graph = False
        if record._history is not None and record.revision_id in document.revisions:
            key = record.revision_id
            projected = project_history(
                document.history_applications(key),
                record,
                by_id,
                display=document.revisions[key].view is not None,
            )
            from_graph = projected is not None
        entries.append(revision_manifest_entry(record, from_graph=from_graph))
    return entries


def matches_source_history(
    spec: ToolProvenanceSpec | None, source: _ProvenanceRevision
) -> bool:
    """Compare saved settings without copying the sealed calculation or its data."""
    if spec is None:
        return False
    history = description(source._history)
    return history is not None and history.model_dump_json() == spec.model_dump_json()


def _restore_graph_descriptions(
    records: dict[str, _ProvenanceRevision],
    omitted: set[str],
    document: GraphDocument,
) -> None:
    """Resolve original IDs before conflict checks, partial imports and rebinding."""

    def restore(key: str) -> None:
        record = records[key]
        projected = project_history(
            document.history_applications(key),
            record,
            records,
            display=document.revisions[key].view is not None,
            omitted=omitted,
        )
        if projected is None:
            raise ValueError(
                "Cannot restore workspace history from the recorded calculation"
            )
        # Import compares complete descriptions and remaps IDs before it
        # attaches the selected calculations to the live graph.
        records[key] = replace(record, _history=description(projected))

    # Direct recipes need only input IDs. A display also needs the complete
    # source description, including any previously accepted filter.
    displays: TopologicalSorter[str] = TopologicalSorter()
    for key in omitted:
        if document.revisions[key].view is None:
            restore(key)
            continue
        displays.add(key)
        steps = document.history_applications(key)
        if steps:
            parent = steps[0].inputs[0][1]
            if parent in omitted and document.revisions[parent].view is not None:
                displays.add(key, parent)
    for key in displays.static_order():
        restore(key)


def revision_object_writes(
    store: _ProvenanceRevisionStore,
    records: Iterable[_ProvenanceRevision],
    *,
    graph: ProvenanceGraph | None = None,
) -> tuple[_WorkspaceObjectWrite, ...]:
    writes = []
    for record in records:
        checkpoint = record.checkpoint
        if checkpoint is None:
            continue
        if checkpoint.source is not None and checkpoint.source.is_revision_group:
            writes.append(
                _WorkspaceObjectWrite(
                    record.checkpoint_object_id,
                    source_file=checkpoint.source.file_path,
                    source_path=checkpoint.source.group_path,
                )
            )
            continue
        data = (
            graph._checkpoint_data_for_save(record.revision_id)
            if graph is not None and not store.has_data(record.revision_id)
            else store._checkpoint_data_for_save(record.revision_id)
        )
        dataset = data.to_dataset(name=_persistence_constants.ITOOL_DATA_NAME)
        dataset.attrs["revision_data_name"] = json.dumps(
            _serialization.encode_attr_value(data.name)
        )
        dataset.attrs["revision_chunks"] = _serialization.calculation_chunks(dataset)
        dataset.attrs["revision_coordinate_names"] = json.dumps(
            [_serialization.encode_attr_key(name) for name in data.coords]
        )
        # The save snapshot already owns the variable metadata.
        dataset = workspace_format._sanitize_workspace_attr_names(
            _serialization.encode_private_coords(dataset), copy=False
        )
        # A new direct view uses the exact accepted array, even when the
        # editor has since published another result. The original checkpoint
        # may already be on disk and absent from this save's sharing index.
        original = (
            graph.retained_view_input(record.revision_id) if graph is not None else None
        )
        writes.append(
            _WorkspaceObjectWrite(
                record.checkpoint_object_id,
                dataset=dataset,
                variables_from=None if original is None else f"revision-{original}",
            )
        )
    return tuple(writes)


def _read_revision_checkpoint(path: str, group: str) -> xr.DataArray:
    dataset = workspace_arrays.open_workspace_dataset(path, group, chunks={})
    dataset = workspace_format._restore_workspace_dataset_attrs(dataset)
    if "revision_chunks" in dataset.attrs:
        dataset = _serialization.restore_calculation_chunks(
            dataset, dataset.attrs["revision_chunks"]
        )
    data = dataset[_persistence_constants.ITOOL_DATA_NAME]
    coordinate_names = {
        _serialization.decode_attr_key(name)
        for name in json.loads(dataset.attrs["revision_coordinate_names"])
    }
    data = data.drop_vars(
        [name for name in data.coords if name not in coordinate_names]
    )
    data.name = _serialization.decode_attr_value(
        json.loads(dataset.attrs["revision_data_name"])
    )
    return data


def bind_saved_revision_sources(
    store: _ProvenanceRevisionStore,
    manifest: Mapping[str, typing.Any],
    path: str | os.PathLike[str],
    *,
    source_access: Callable[[str | os.PathLike[str]], object] | None = None,
) -> None:
    for entry in manifest.get("provenance_revisions", ()):
        revision_id = entry["revision_id"]
        checkpoint_id = entry.get("checkpoint_object_id")
        if checkpoint_id is not None and store.has_data(revision_id):
            source_path = WorkspaceStore.object_path(checkpoint_id)
            store.bind_checkpoint_source(
                revision_id,
                _RevisionCheckpointSource(
                    str(path),
                    source_path,
                    _read_revision_checkpoint,
                    None if source_access is None else source_access(path),
                ),
            )


def _validate_producer_references(
    staged: _ProvenanceRevisionStore, existing: _ProvenanceRevisionStore
) -> None:
    """Check new producer edges, including those completed by this import."""
    graph: TopologicalSorter[str] = TopologicalSorter()
    pending = list(staged.revision_ids)
    visited: set[str] = set()
    while pending:
        revision = pending.pop()
        if revision in visited:
            continue
        visited.add(revision)
        record = staged.get(revision) or existing.get(revision)
        if record is None or record.provenance_spec is None:
            continue
        inputs = list(record.provenance_spec.replay_inputs)
        while inputs:
            item = inputs.pop()
            if (parent := item.producer_revision_id) is not None:
                graph.add(revision, parent)
                pending.append(parent)
            elif (inline := item.parsed_provenance_spec()) is not None:
                inputs.extend(inline.replay_inputs)
    try:
        graph.prepare()
    except CycleError as exc:
        raise ValueError("Cycle in workspace provenance revision producers") from exc


_WINDOW_HISTORY_KEYS = frozenset(
    (
        "manager_node_uid",
        _persistence_constants.ITOOL_PROVENANCE_SPEC_ATTR,
        _persistence_constants.MANAGER_PROVENANCE_SPEC_ATTR,
    )
)


def _validate_window_histories(
    manifest: Mapping[str, typing.Any],
    document: GraphDocument | None,
    omitted: set[str],
) -> None:
    """Require one unambiguous, unsigned source in the incoming workspace."""
    for node in workspace_format._iter_workspace_manifest_node_entries(manifest):
        if "history_from_source" not in node:
            continue
        uid = node.get("uid")
        saved = document.entries.get(uid) if document and isinstance(uid, str) else None
        if (
            node["history_from_source"] is not True
            or node.get("kind") != "imagetool"
            or "current_revision_id" in node
            or saved is None
            or saved.source not in omitted
        ):
            raise ValueError("Cannot restore ImageTool history from the saved source")
        # Partial imports must not unpack unrelated window state here.
        attrs = workspace_format._restore_workspace_manifest_attrs(
            node.get("payload_attrs"), keys=_WINDOW_HISTORY_KEYS
        )
        if attrs != {"manager_node_uid": uid}:
            raise ValueError("Conflicting ImageTool history in workspace")


def _read_revision_records(
    store: _ProvenanceRevisionStore,
    manifest: Mapping[str, typing.Any],
    path: str | os.PathLike[str],
    *,
    document: GraphDocument | None = None,
    source_access: Callable[[str | os.PathLike[str]], object] | None = None,
) -> dict[str, _ProvenanceRevision]:
    entries = manifest.get("provenance_revisions", [])
    if not isinstance(entries, list):
        raise TypeError("Workspace provenance revisions must be a list")
    graph = manifest.get("operation_graph")
    legacy = graph is None
    if document is None and graph is not None:
        document = GraphDocument.model_validate(graph)
    parse_history = parse_legacy_history if legacy else parse_tool_provenance_spec
    records: dict[str, _ProvenanceRevision] = {}
    omitted: set[str] = set()
    for entry in entries:
        if not isinstance(entry, Mapping):
            raise TypeError("Workspace provenance revision must be an object")
        revision_id = entry.get("revision_id")
        if not isinstance(revision_id, str) or not revision_id:
            raise ValueError("Workspace provenance revision has no ID")
        checkpoint_id = entry.get("checkpoint_object_id")
        source = None
        if checkpoint_id is not None:
            if checkpoint_id != f"revision-{revision_id}":
                raise ValueError("Workspace revision checkpoint ID is not canonical")
            source = _RevisionCheckpointSource(
                str(path),
                WorkspaceStore.object_path(checkpoint_id),
                _read_revision_checkpoint,
                None if source_access is None else source_access(path),
            )
        primary = entry.get("primary_revision_id")
        if primary is not None and not isinstance(primary, str):
            raise TypeError(
                "Workspace revision primary reference must be a revision ID"
            )
        primary_checkpoint_required = entry.get("primary_checkpoint_required", True)
        if not isinstance(primary_checkpoint_required, bool):
            raise TypeError("Workspace revision checkpoint retention must be a boolean")
        source_owner_uid = entry.get("source_owner_uid")
        if source_owner_uid is not None and not isinstance(source_owner_uid, str):
            raise TypeError("Workspace revision source owner must be a node UID")
        spec = store.normalize_provenance(parse_history(entry.get("provenance_spec")))
        output_alias = _validate_active_name(entry.get("output_alias"))
        if legacy and output_alias is None:
            output_alias = _transform_output_alias(spec)
        labels: _InputLabels = ()
        if "input_labels" in entry:
            revision = document.revisions.get(revision_id) if document else None
            labels = _read_input_labels(
                entry["input_labels"], revision.operands if revision else ()
            )
        elif legacy:
            labels = _imported_input_labels(spec)
        if (
            document is not None
            and revision_id in document.revisions
            and "provenance_spec" not in entry
        ):
            omitted.add(revision_id)
        if revision_id in records:
            raise ValueError("Conflicting workspace provenance revision ID")
        records[revision_id] = _ProvenanceRevision(
            revision_id,
            spec,
            primary_revision_id=primary,
            source_owner_uid=source_owner_uid,
            checkpoint=None if source is None else _RevisionCheckpoint(source),
            primary_checkpoint_required=primary_checkpoint_required,
            output_alias=output_alias,
            input_labels=labels,
        )
    if omitted and document is not None:
        _restore_graph_descriptions(records, omitted, document)
    _validate_window_histories(manifest, document, omitted)
    return records


def restore_revision_store(
    store: _ProvenanceRevisionStore,
    manifest: Mapping[str, typing.Any],
    path: str | os.PathLike[str],
    *,
    document: GraphDocument | None = None,
    source_access: Callable[[str | os.PathLike[str]], object] | None = None,
) -> None:
    """Validate and merge the incoming revision table as a single transaction."""
    records = _read_revision_records(
        store, manifest, path, document=document, source_access=source_access
    )
    staged = store.stage()
    checkpoint_upgrades: dict[str, _RevisionCheckpointSource] = {}
    # Drop each parsed record as soon as the store owns its settings.
    while records:
        revision_id, record = records.popitem()
        source = None if record.checkpoint is None else record.checkpoint.source
        existing = store.get(revision_id)
        if existing is not None:
            existing_metadata = revision_manifest_entry(existing)
            loaded_metadata = revision_manifest_entry(record)
            checkpoint_id = loaded_metadata["checkpoint_object_id"]
            # A saved refresh may keep only metadata for a revision that another
            # workspace still uses as an exact input. Import can restore that data,
            # but must never discard an existing checkpoint or change its recipe.
            if existing.checkpoint is None or checkpoint_id is None:
                existing_metadata["checkpoint_object_id"] = checkpoint_id
            # Serialized NaN operation values compare equal across JSON decoding.
            if json.dumps(existing_metadata, sort_keys=True) != json.dumps(
                loaded_metadata, sort_keys=True
            ):
                raise ValueError("Conflicting workspace provenance revision ID")
            if existing.checkpoint is None and source is not None:
                checkpoint_upgrades[revision_id] = source
            continue
        staged.add(
            spec=record.provenance_spec,
            revision_id=revision_id,
            primary_revision_id=record.primary_revision_id,
            source_owner_uid=record.source_owner_uid,
            source=source,
            primary_checkpoint_required=record.primary_checkpoint_required,
            output_alias=record.output_alias,
            input_labels=record.input_labels,
        )
    _validate_producer_references(staged, store)
    store.merge(staged)
    for revision_id, checkpoint_source in checkpoint_upgrades.items():
        store.bind_checkpoint_source(revision_id, checkpoint_source, restore=True)
