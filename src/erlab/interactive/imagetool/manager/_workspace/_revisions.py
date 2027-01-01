"""Workspace metadata and immutable objects for provenance revisions."""

from __future__ import annotations

import json
import typing
from collections.abc import Mapping
from dataclasses import dataclass, replace
from graphlib import CycleError, TopologicalSorter

from erlab._provenance._checkpoint import _immutable_values
from erlab._provenance._code import _validate_active_name
from erlab._provenance._migration import LegacyGraph, parse_legacy_history
from erlab._provenance._model import parse_tool_provenance_spec
from erlab._provenance._revisions import (
    _imported_input_labels,
    _InputLabel,
    _InputLabels,
    _ProvenanceRevision,
    _ProvenanceRevisionStore,
    _RevisionCheckpoint,
    _RevisionCheckpointSource,
    _transform_output_alias,
)
from erlab._provenance._trust import provenance_requires_code_trust
from erlab.interactive import _persistence_constants
from erlab.interactive.imagetool import _serialization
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
from erlab.utils import _netcdf

if typing.TYPE_CHECKING:
    import os
    from collections.abc import Callable, Collection, Hashable, Iterable

    import xarray as xr

    from erlab._provenance._document import GraphDocument
    from erlab._provenance._graph import ProvenanceGraph
    from erlab.interactive.imagetool.manager._mainwindow import ImageToolManager
    from erlab.interactive.imagetool.manager._operation_graph import _ManagedOperations
    from erlab.interactive.imagetool.manager._wrapper import _ManagedWindowNode


@dataclass(frozen=True)
class LegacyPayload:
    """An immutable ImageTool object as read, before restoring the window."""

    file_path: str
    group_path: str
    dataset: xr.Dataset

    @classmethod
    def prepare(
        cls, file_path: str, group_path: str, ds: xr.Dataset
    ) -> LegacyPayload | None:
        name = _persistence_constants.ITOOL_DATA_NAME
        if name not in ds or any(
            v.dtype.kind not in "biufcSU" for v in ds.variables.values()
        ):
            return None
        if ds[name].variable._in_memory:
            # Give the window its private buffer up front. The checkpoint can
            # verify the same view without scanning or retaining a second copy.
            ds = ds.copy(deep=False)
            ds[name].data = _immutable_values(ds[name].values)
        return cls(file_path, group_path, ds)

    def variables_for(self, data: xr.DataArray) -> tuple[str, str] | None:
        restored = data.to_dataset(name=_persistence_constants.ITOOL_DATA_NAME)
        if workspace_arrays._WorkspaceDatasetSharing._equal(self.dataset, restored):
            return self.file_path, self.group_path
        return None


def capture_legacy_source(
    node: _ManagedWindowNode, payload: LegacyPayload | None = None
) -> str:
    """Capture a source revision without opening a hidden ImageTool."""
    pending = node.pending_workspace_memory_payload
    store = node.manager._provenance_revisions
    spec = node.provenance_for_role("source")
    # Keep executable metadata at the location reviewed by the user. The
    # row still owns its history, including any inline producer descriptions.
    if spec is not None and provenance_requires_code_trust(spec):
        spec = None
    if pending is None:
        data = node.data_for_role("source")
        return store.add(
            data,
            spec,
            source_owner_uid=node.uid,
            graph_owned=True,
            matching_payload=None if payload is None else payload.variables_for(data),
        )

    path, group = pending
    attrs = node.pending_workspace_payload_attrs
    name = node.name or None
    source_input_ndim = (
        node.source_input_ndim if isinstance(node, _ImageToolWrapper) else None
    )

    def restore(ds: xr.Dataset) -> xr.DataArray:
        return _PendingWorkspacePayloads._restored_imagetool_source_data(
            ds,
            attrs=attrs,
            name=name,
            source_input_ndim=source_input_ndim,
            data_role="source",
        )

    # Loading already opened the lazy arrays. Keep only the captured source
    # and never reopen its file on the GUI thread to prepare a save.
    captured = None if payload is None else restore(payload.dataset)

    def read_source(file_path: str, group_path: str, _load_data: bool) -> xr.DataArray:
        if captured is not None:
            return captured
        opened = workspace_arrays.open_workspace_dataset(
            file_path, group_path, chunks={}
        )
        return restore(workspace_format._restore_workspace_dataset_attrs(opened))

    return store.add(
        spec=spec,
        source_owner_uid=node.uid,
        graph_owned=True,
        matching_payload=(
            payload.variables_for(captured)
            if payload is not None and captured is not None
            else None
        ),
        source=_RevisionCheckpointSource(
            str(path),
            group,
            read_source,
            node.manager._workspace_controller._workspace_document_access(path),
            is_revision_group=False,
            in_memory=True,
        ),
    )


def recover_legacy_graph(
    operations: _ManagedOperations,
    incoming: Iterable[_ManagedWindowNode],
    payloads: Mapping[str, LegacyPayload],
) -> None:
    """Supply the saved ImageTool payloads without opening hidden windows."""
    rows = {node.uid: node for node in incoming}
    migration = LegacyGraph(operations.graph)
    images = {
        uid: node.current_revision_id for uid, node in rows.items() if node.is_imagetool
    }
    filtered = set()
    pending_filters = {}
    for uid in tuple(images):
        node = rows[uid]
        if node.pending_workspace_memory_payload is not None:
            pending = _PendingWorkspacePayloads._pending_workspace_state(node)
            if pending is None:
                del images[uid]
                continue
            if pending[1].get("filter_operation") is not None:
                pending_filters[uid] = pending
                filtered.add(uid)
        elif node.recorded_display_filter is not None:
            filtered.add(uid)

    for uid, key in migration.recover_inputs(rows, images, filtered).items():
        rows[uid].restore_current_revision_id(key, history=False)
        images[uid] = key
    # Capture both arrays before discarding the released display settings.
    for uid in filtered:
        del images[uid]
        operations.observe(rows[uid])
        if uid in pending_filters:
            attrs, state = pending_filters[uid]
            for field in workspace_format._FILTER_FIELDS:
                state.pop(field, None)
            attrs["itool_state"] = json.dumps(state)
            rows[uid].update_pending_workspace_payload_attrs(attrs)

    document = migration.recover(
        images, capture=lambda uid: capture_legacy_source(rows[uid], payloads.get(uid))
    )
    if document is not None:
        operations.restore_document(
            document,
            rows,
            {},
            {},
            checkpoint_ids=(
                key for key in document.revisions if operations.revisions.has_data(key)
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
        ids.update(node.input_revision_ids())
        # An independent reader can require an array that the graph can replay.
        if graph is not None and node.is_imagetool and node.uid in graph:
            source = graph.source_revision(node.uid)
            if not graph.has_producer(source):
                ids.add(source)
            continue
        ids.update(node.active_revision_ids())
        key = manager._operations.current_history(node) if node.is_imagetool else None
        if key is not None:
            ids.update(manager._provenance_revisions.input_ids(key))
    return frozenset(ids)


def workspace_records(
    manager: ImageToolManager, graph_ids: Collection[str]
) -> tuple[_ProvenanceRevision, ...]:
    """Include each checkpoint needed by either a native or a legacy reader."""
    graph = manager._operations.graph
    roots = retained_revision_ids(
        manager, include_retained_roots=False, legacy_only=True
    )
    existing = manager._provenance_revisions._reachable_records(roots.union(graph_ids))
    required = graph.checkpoint_ids_for(graph_ids)
    for key in sorted(graph_ids):
        record = existing.get(key)
        if key in required:
            if record is None:
                existing[key] = _ProvenanceRevision(
                    key, None, checkpoint=_RevisionCheckpoint()
                )
            elif record.checkpoint is None:
                existing[key] = replace(record, checkpoint=_RevisionCheckpoint())
        elif record is not None and record.checkpoint is not None:
            # A temporary reader can hold a value across a save.
            existing[key] = replace(record, checkpoint=None)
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


def revision_manifest_entry(record: _ProvenanceRevision) -> dict[str, typing.Any]:
    entry = _revision_identity(record)
    entry["checkpoint_object_id"] = (
        record.checkpoint_object_id if record.checkpoint is not None else None
    )
    if (
        record.checkpoint is not None
        and record.checkpoint.source is not None
        and record.checkpoint.source.legacy_layout
    ):
        entry["legacy_layout"] = True
    return entry


def _revision_identity(record: _ProvenanceRevision) -> dict[str, typing.Any]:
    """Only the recorded calculation must agree when importing the same revision."""
    entry: dict[str, typing.Any] = {
        "revision_id": record.revision_id,
        "source_owner_uid": record.source_owner_uid,
    }
    if record.primary_revision_id is not None:
        entry["primary_revision_id"] = record.primary_revision_id
    if record.provenance_spec is not None:
        entry["provenance_spec"] = record.provenance_spec.model_dump(mode="json")
    if record.program_id is not None:
        entry["program_id"] = record.program_id
    if not record.primary_checkpoint_required:
        entry["primary_checkpoint_required"] = False
    if record.output_alias is not None:
        entry["output_alias"] = record.output_alias
    if record.input_labels:
        entry["input_labels"] = {
            slot: list(label) for slot, label in record.input_labels
        }
    return entry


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
            graph.checkpoint_snapshot(record.revision_id)
            if graph is not None and not store.has_data(record.revision_id)
            else store._checkpoint_data_for_save(record.revision_id)
        )
        dataset = data.to_dataset(name=_persistence_constants.ITOOL_DATA_NAME)
        dataset.attrs["revision_data_name"] = json.dumps(
            _serialization.encode_attr_value(data.name)
        )
        dataset.attrs["revision_chunks"] = _serialization.calculation_chunks(
            dataset,
            in_memory=checkpoint.source is not None and checkpoint.source.in_memory,
        )
        dataset.attrs[_persistence_constants.WORKSPACE_REVISION_COORDINATES_ATTR] = (
            json.dumps([_serialization.encode_attr_key(name) for name in data.coords])
        )
        # The save snapshot already owns the variable metadata.
        dataset = workspace_format._sanitize_workspace_attr_names(
            _netcdf.encode_private_coords(
                dataset, _persistence_constants.ITOOL_DATA_NAME
            ),
            copy=False,
        )
        # A new direct view uses the exact accepted array, even when the
        # editor has since published another result. The original checkpoint
        # may already be on disk and absent from this save's sharing index.
        original = (
            graph.source_view_input(record.revision_id) if graph is not None else None
        )
        writes.append(
            _WorkspaceObjectWrite(
                record.checkpoint_object_id,
                dataset=dataset,
                variables_from=None if original is None else f"revision-{original}",
            )
        )
    return tuple(writes)


def link_chunked_source(
    node: _ManagedWindowNode,
    revision_id: str,
    object_id: str,
    writes: dict[str, _WorkspaceObjectWrite],
    saved_sources: dict[str, str],
) -> None:
    """Share the unfiltered source only if its tasks and layout still match."""
    if node.imagetool is None or not node.slicer_area.data_chunked:
        return  # The writer can compare eager arrays.
    checkpoint = writes.get(f"revision-{revision_id}")
    payload = writes.get(object_id)
    if checkpoint is None or payload is None:
        return
    if payload.dataset is not None:
        data = payload.dataset[_persistence_constants.ITOOL_DATA_NAME]
        if node.graph.shares_checkpoint(revision_id, data):
            writes[object_id] = replace(payload, variables_from=checkpoint.object_id)
    elif (
        checkpoint.dataset is not None
        and checkpoint.variables_from is None
        and node.graph.shares_checkpoint(
            revision_id, node.slicer_area._persistence_data()
        )
    ):
        # The window was saved before it became an input to the graph.
        saved_sources[checkpoint.object_id] = object_id


def link_checkpoint_payloads(
    records: Iterable[_ProvenanceRevision],
    writes: dict[str, _WorkspaceObjectWrite],
    saved_sources: dict[str, str],
) -> dict[str, _WorkspaceObjectWrite]:
    """Install verified source payloads before the checkpoints that share them."""
    migrated = {
        record.checkpoint_object_id: record.checkpoint.matching_payload
        for record in records
        if record.checkpoint is not None
        and record.checkpoint.matching_payload is not None
    }
    if migrated:
        # Imported windows can have new object IDs. Replaced arrays can keep the
        # same window ID. Match both the file and group of the planned group copy.
        copies = {
            (item.source_file, item.source_path.strip("/")): item.object_id
            for item in writes.values()
            if item.source_file is not None and item.source_path is not None
        }
        for key, (file_path, group_path) in migrated.items():
            payload = copies.get((file_path, group_path.strip("/")))
            if payload is not None:
                saved_sources[key] = payload
    if not saved_sources:
        return writes
    for key, source in saved_sources.items():
        writes[key] = replace(writes[key], variables_from=source)
    return {source: writes[source] for source in saved_sources.values()} | writes


def revision_layout(
    path: str, group: str
) -> tuple[Hashable | None, tuple[Hashable, ...]]:
    """Read the saved name and axes without touching any intensity values."""
    with workspace_arrays.open_workspace_dataset(path, group, chunks={}) as ds:
        dataset = workspace_format._restore_workspace_dataset_attrs(ds)
        name, _ = workspace_format._revision_metadata(
            dataset.attrs["revision_data_name"],
            dataset.attrs[_persistence_constants.WORKSPACE_REVISION_COORDINATES_ATTR],
        )
        return name, dataset[_persistence_constants.ITOOL_DATA_NAME].dims


def _read_revision_checkpoint(
    path: str, group: str, load_data: bool = False
) -> xr.DataArray:
    # A comparison needs the full scan. Avoid a lazy reader and a Dask graph
    # per input when the workspace can supply these values directly.
    if load_data:
        dataset = workspace_arrays.load_workspace_dataset(
            path, group, data_name=_persistence_constants.ITOOL_DATA_NAME
        )
    else:
        dataset = workspace_arrays.open_workspace_dataset(path, group, chunks={})
        dataset = workspace_format._restore_workspace_dataset_attrs(dataset)
    return revision_checkpoint_data(dataset)


def revision_checkpoint_data(dataset: xr.Dataset) -> xr.DataArray:
    """Read the recorded array from a checkpoint with restored attributes."""
    if "revision_chunks" in dataset.attrs:
        dataset = _serialization.restore_calculation_chunks(
            dataset, dataset.attrs["revision_chunks"]
        )
    data = dataset[_persistence_constants.ITOOL_DATA_NAME]
    name, coordinate_names = workspace_format._revision_metadata(
        dataset.attrs["revision_data_name"],
        dataset.attrs[_persistence_constants.WORKSPACE_REVISION_COORDINATES_ATTR],
    )
    if not coordinate_names.issubset(data.coords):
        raise ValueError("Workspace revision is missing recorded coordinates")
    data = data.drop_vars(
        [name for name in data.coords if name not in coordinate_names]
    )
    data.name = name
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
                    legacy_layout=entry.get("legacy_layout", False),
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


_WINDOW_RECIPE_KEYS = _WINDOW_HISTORY_KEYS.union(
    workspace_format._IMAGETOOL_UPDATE_ATTRS
)


def _validate_window_histories(
    manifest: Mapping[str, typing.Any],
    document: GraphDocument,
    records: Mapping[str, _ProvenanceRevision],
) -> None:
    """Reject competing bindings before any imported records enter the store."""
    for node in workspace_format._iter_workspace_manifest_node_entries(manifest):
        uid = node.get("uid")
        if uid not in document.entries:
            continue
        saved = document.entries[uid]
        if node.get("kind") == "tool":
            if not saved.tracked_inputs:
                continue
            key = _persistence_constants.TOOL_DATA_REFERENCES_ATTR
            attrs = workspace_format._restore_workspace_manifest_attrs(
                node.get("payload_attrs"),
                keys=workspace_format._TOOL_BINDING_ATTRS | {key},
            )
            if workspace_format._TOOL_BINDING_ATTRS.intersection(attrs):
                raise ValueError("Conflicting tool inputs in workspace")
            references = _serialization.decode_tool_data_references(attrs.get(key))
            inputs = _serialization.tool_input_slots(saved.tracked_inputs)
            if inputs.keys() != {
                name for name, ref in references.items() if ref["kind"] == "graph_input"
            }:
                raise ValueError("Conflicting saved tool input reference")
            for item in inputs.values():
                revision = item.revision_id
                if revision not in records or records[revision].checkpoint is None:
                    raise ValueError("Missing tool input checkpoint")
            continue
        if node.get("kind") != "imagetool":
            continue
        if "current_revision_id" in node:
            raise ValueError("Conflicting ImageTool source revision")
        for key in {saved.source, saved.displayed}:
            if key not in records or records[key].checkpoint is None:
                raise ValueError("Missing ImageTool history checkpoint")
        if document.revisions[saved.source].calculation is None:
            continue
        # Partial imports must not unpack unrelated window state here.
        keys = _WINDOW_HISTORY_KEYS
        if saved.recipe is not None and node.get("parent_uid") is not None:
            keys = _WINDOW_RECIPE_KEYS
        attrs = workspace_format._restore_workspace_manifest_attrs(
            node.get("payload_attrs"), keys=keys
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
    legacy = document is None
    if document is not None and store.graph is not None:
        document.check_shared_revisions(store.graph)
    # The window and its current source are two references to the same array.
    # Earlier revisions retain their own recorded layouts.
    memory_sources = {
        document.entries[uid].source
        for item in manifest.get("nodes", ())
        if document is not None
        and isinstance(item, Mapping)
        and item.get("data_backing") == "memory"
        and isinstance((uid := item.get("uid")), str)
        and uid in document.entries
    }
    parse_history = parse_legacy_history if legacy else parse_tool_provenance_spec
    records: dict[str, _ProvenanceRevision] = {}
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
                legacy_layout=legacy or entry.get("legacy_layout", False),
                in_memory=revision_id in memory_sources,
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
        program_id = entry.get("program_id")
        if program_id is not None and (
            not isinstance(program_id, str)
            or not program_id
            or "/" in program_id
            or spec is None
            or spec.kind != "script"
        ):
            raise ValueError("Invalid workspace script owner")
        output_alias = _validate_active_name(entry.get("output_alias"))
        if legacy and output_alias is None:
            output_alias = _transform_output_alias(spec)
        revision = document.revisions.get(revision_id) if document else None
        if (
            revision is not None
            and revision.calculation is not None
            and (
                spec is not None
                or primary is not None
                or not primary_checkpoint_required
            )
        ):
            raise ValueError("Conflicting ImageTool history for a recorded calculation")
        labels: _InputLabels = ()
        if "input_labels" in entry:
            labels = _read_input_labels(
                entry["input_labels"], revision.operands if revision else ()
            )
        elif legacy:
            labels = _imported_input_labels(spec)
        if revision_id in records:
            raise ValueError("Conflicting workspace provenance revision ID")
        records[revision_id] = _ProvenanceRevision(
            revision_id,
            spec,
            primary_revision_id=primary,
            source_owner_uid=source_owner_uid,
            program_id=program_id,
            checkpoint=None if source is None else _RevisionCheckpoint(source),
            primary_checkpoint_required=primary_checkpoint_required,
            output_alias=output_alias,
            input_labels=labels,
        )
    if document is not None:
        _validate_window_histories(manifest, document, records)
    return records


def restore_revision_store(
    store: _ProvenanceRevisionStore,
    manifest: Mapping[str, typing.Any],
    path: str | os.PathLike[str],
    *,
    document: GraphDocument | None = None,
    source_access: Callable[[str | os.PathLike[str]], object] | None = None,
) -> dict[str, _ProvenanceRevision]:
    """Merge the table and return released histories to copy under new IDs."""
    if document is None:
        document = workspace_format._workspace_operation_graph(manifest)
    records = _read_revision_records(
        store, manifest, path, document=document, source_access=source_access
    )
    staged = store.stage()
    migrated: dict[str, _ProvenanceRevision] = {}
    checkpoint_upgrades: dict[str, _RevisionCheckpointSource] = {}
    # Drop each parsed record as soon as the store owns its settings.
    while records:
        revision_id, record = records.popitem()
        source = None if record.checkpoint is None else record.checkpoint.source
        existing = store._records.get(revision_id)
        if existing is not None:
            if (
                document is None
                and store.graph is not None
                and store.graph.has_producer(revision_id)
                and record.checkpoint is not None
                and existing.checkpoint is not None
            ):
                # A previous import moved this calculation into the graph.
                # Only the immutable checkpoint is shared. The import forks
                # its ID and recovers the calculation from the incoming window.
                migrated[revision_id] = record
                record = record.without_history()
            # A saved refresh may keep only metadata for a revision that another
            # workspace still uses as an exact input. Import can restore that data,
            # but must never discard an existing checkpoint or change its recipe.
            # Serialized NaN operation values compare equal across JSON decoding.
            if json.dumps(_revision_identity(existing), sort_keys=True) != json.dumps(
                _revision_identity(record), sort_keys=True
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
            program_id=record.program_id,
            source=source,
            primary_checkpoint_required=record.primary_checkpoint_required,
            output_alias=record.output_alias,
            input_labels=record.input_labels,
        )
    _validate_producer_references(staged, store)
    store.merge(staged)
    for revision_id, checkpoint_source in checkpoint_upgrades.items():
        store.bind_checkpoint_source(revision_id, checkpoint_source, restore=True)
    return migrated
