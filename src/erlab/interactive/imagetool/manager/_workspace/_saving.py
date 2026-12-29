"""Transactional persistence and save workers for manager workspaces."""

from __future__ import annotations

import contextlib
import copy
import functools
import json
import logging
import os
import pathlib
import time
import traceback
import typing
import uuid
from dataclasses import dataclass, field, replace

import xarray as xr
from qtpy import QtCore

import erlab
import erlab.interactive._figurecomposer._source_storage as figure_source_storage
import erlab.interactive.imagetool.manager._workspace._arrays as workspace_arrays
import erlab.interactive.imagetool.manager._workspace._figure_repair as figure_repair
import erlab.interactive.imagetool.manager._workspace._format as workspace_format
import erlab.interactive.imagetool.manager._workspace._revisions as workspace_revisions
import erlab.interactive.imagetool.manager._workspace._storage as workspace_storage
import erlab.interactive.imagetool.manager._workspace._store as workspace_store
from erlab._provenance._document import GraphDocument
from erlab._provenance._files import _serialize_loader_kwargs
from erlab.interactive import _persistence_constants, _qt_state
from erlab.interactive._code_trust import document_trust_has_trusted_lineage
from erlab.interactive.imagetool.manager._widgets import (
    _strip_workspace_modified_placeholder,
)
from erlab.interactive.imagetool.manager._wrapper import (
    _ImageToolWrapper,
    _ManagedWindowNode,
)

if typing.TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Iterator, Mapping

    from erlab.interactive._options.schema import WorkspaceCompressionMode
    from erlab.interactive.imagetool.manager._extensions._models import (
        _WorkspaceScriptRequirement,
    )
    from erlab.interactive.imagetool.manager._mainwindow import ImageToolManager
    from erlab.interactive.imagetool.manager._revisions import _ProvenanceRevision
    from erlab.interactive.imagetool.manager._widgets import _WorkspaceDocumentAccess
    from erlab.interactive.imagetool.manager._workspace._controller import (
        _WorkspaceController,
    )
    from erlab.interactive.imagetool.manager._workspace._state import (
        _WorkspaceScriptState,
    )
from erlab.interactive.imagetool.manager._workspace._format import (
    _require_itws_workspace_path,
)

logger = logging.getLogger(__name__)
_WORKSPACE_SAVE_SUFFIX_ERROR = "ImageTool workspace documents must be saved as .itws"


@dataclass(frozen=True)
class _WorkspaceFigureRepairRequest:
    uid: str
    attrs: dict[str, typing.Any]
    sources: dict[str, figure_repair._WorkspaceFigureSource]
    payload: tuple[pathlib.Path, str] | None = None
    dataset: xr.Dataset | None = None
    cached: tuple[bytes, tuple[figure_repair._WorkspaceFigureMismatch, ...]] | None = (
        None
    )


@dataclass
class _WorkspaceSaveSnapshot:
    """One immutable generation and the local state to adopt after publication."""

    generation: int
    generation_plan: workspace_storage._WorkspaceGenerationPlan
    compression_mode: WorkspaceCompressionMode
    trusted_lineage: bool
    graph_version: tuple[int, int, int] | None = None
    committed: workspace_store._WorkspaceGeneration | None = field(
        default=None, init=False
    )
    repair_embedded_figure_data: bool = False
    serialized_tool_data_references: tuple[
        tuple[str, str, dict[str, dict[str, typing.Any]]], ...
    ] = ()
    embedded_script_sources: tuple[tuple[str, str, bytes], ...] = ()
    dataset_source_paths: frozenset[pathlib.Path] = frozenset()
    figure_repairs: tuple[_WorkspaceFigureRepairRequest, ...] = ()
    figure_repair_cache_updates: dict[
        str, tuple[bytes, tuple[figure_repair._WorkspaceFigureMismatch, ...]] | None
    ] = field(default_factory=dict)
    _source_ownership: contextlib.ExitStack = field(
        default_factory=contextlib.ExitStack, repr=False
    )
    _figure_source_ownership: contextlib.ExitStack = field(
        default_factory=contextlib.ExitStack, repr=False
    )
    _data_closed: bool = field(default=False, init=False, repr=False)

    @property
    def source_paths(self) -> frozenset[pathlib.Path]:
        return (
            self.dataset_source_paths
            | frozenset(
                pathlib.Path(item.source_file)
                for item in self.generation_plan.objects
                if item.source_file is not None
            )
            | frozenset(
                pathlib.Path(item.source_file)
                for item in self.generation_plan.preserved_groups
            )
        )

    def close_data(self) -> None:
        if self._data_closed:
            return
        self._data_closed = True
        closed: set[int] = set()
        try:
            with contextlib.ExitStack() as datasets:
                pending = [item.dataset for item in self.generation_plan.objects]
                pending.extend(item.dataset for item in self.figure_repairs)
                for dataset in pending:
                    if dataset is None or id(dataset) in closed:
                        continue
                    closed.add(id(dataset))
                    datasets.callback(dataset.close)
        finally:
            # Lazy graphs retain reader leases after their file handles close.
            self.generation_plan = replace(
                self.generation_plan,
                objects=tuple(
                    replace(item, dataset=None) if item.dataset is not None else item
                    for item in self.generation_plan.objects
                ),
            )
            self.figure_repairs = ()

    def close(self) -> None:
        try:
            self.close_data()
        finally:
            try:
                self._figure_source_ownership.close()
            finally:
                self._source_ownership.close()


@dataclass
class _DisplayBase:
    """UI indexes that are valid only for one saved body and its live owners."""

    saved: workspace_store._WorkspaceGeneration
    owners: tuple[object, ...]
    positions: dict[str, int]
    readers: set[str]


@dataclass
class _DisplaySave:
    """A display capture owns no datasets, scripts or lazy readers."""

    generation: int
    base: workspace_store._WorkspaceGeneration
    windows: dict[str, str]
    layout: dict[str, typing.Any]
    committed: workspace_store._WorkspaceGeneration | None = field(
        default=None, init=False
    )

    def close(self) -> None:
        """No resources to release after this save."""


_SaveRequest = _WorkspaceSaveSnapshot | _DisplaySave


def _prepare_workspace_figure_repairs(snapshot: _WorkspaceSaveSnapshot) -> None:
    """Finish figure comparisons before writing, without accessing Qt objects."""
    for request in snapshot.figure_repairs:
        cache = {} if request.cached is None else {request.uid: request.cached}
        repair = figure_repair._WorkspaceFigureRepair(
            request.sources,
            cache,
            _WorkspaceSaver._workspace_figure_arrays_identical,
        )
        if request.payload is not None:
            dataset = repair._repair_saved_workspace_figure_dataset(
                request.uid, request.payload, request.attrs
            )
            snapshot.figure_repair_cache_updates[request.uid] = cache.get(request.uid)
        elif request.dataset is not None:
            dataset = repair._repair_workspace_figure_dataset(
                request.uid, request.dataset
            ).dataset
        else:
            continue
        if dataset is None:
            continue
        manifest = copy.deepcopy(snapshot.generation_plan.manifest)
        entries = [
            dict(entry)
            for entry in workspace_format._iter_workspace_manifest_node_entries(
                manifest
            )
        ]
        manifest["nodes"] = entries
        entry = next(entry for entry in entries if entry.get("uid") == request.uid)
        objects = {item.object_id: item for item in snapshot.generation_plan.objects}
        original_id = str(entry["payload_object_id"])
        original = objects[original_id]
        object_id = (
            original_id if original.dataset is not None else f"node-{uuid.uuid4().hex}"
        )
        objects[object_id] = workspace_storage._WorkspaceObjectWrite(
            object_id, dataset=dataset
        )
        entry["payload_variables"] = workspace_storage._tool_payload_variables(
            objects[object_id]
        )
        entry["payload_object_id"] = object_id
        entry["payload_path"] = workspace_store.WorkspaceStore.object_path(object_id)
        entry["payload_attrs"] = workspace_format._workspace_manifest_attrs(
            dataset.attrs
        )
        snapshot.generation_plan = replace(
            snapshot.generation_plan, manifest=manifest, objects=tuple(objects.values())
        )
        snapshot.repair_embedded_figure_data = True
        references = {
            uid: (uid, token, data_refs)
            for uid, token, data_refs in snapshot.serialized_tool_data_references
        }
        for item in _WorkspaceSaver._serialized_tool_data_references((dataset,)):
            references[item[0]] = item
        snapshot.serialized_tool_data_references = tuple(references.values())


@dataclass(frozen=True)
class _WorkspaceSaveError:
    traceback_text: str
    missing_source_path: str | None = None
    publication_conflict_path: str | None = None
    access_denied_path: str | None = None


class _WorkspaceSaveWorkerSignals(QtCore.QObject):
    waiting = QtCore.Signal()
    finished = QtCore.Signal(float, object)


class _WorkspaceSaveResultReceiver(QtCore.QObject):
    def __init__(
        self,
        *,
        callback: Callable[[float, _WorkspaceSaveError | None], None] | None = None,
        waiting_callback: Callable[[], None] | None = None,
        parent: QtCore.QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self._callback = callback
        self._waiting_callback = waiting_callback

    @QtCore.Slot()
    def wait(self) -> None:
        if self._waiting_callback is not None:
            self._waiting_callback()

    @QtCore.Slot(float, object)
    def finish(
        self,
        elapsed: float,
        error: _WorkspaceSaveError | None,
    ) -> None:
        if self._callback is not None:
            self._callback(elapsed, error)


class _WorkspaceSaveWorker(QtCore.QRunnable):
    def __init__(
        self,
        fname: str | os.PathLike[str],
        snapshot: _SaveRequest,
        *,
        store: workspace_store.WorkspaceStore | None = None,
        reader_closers: tuple[Callable[[], None], ...] = (),
    ) -> None:
        super().__init__()
        self.signals = _WorkspaceSaveWorkerSignals()
        self._fname = fname
        self._snapshot = snapshot
        self._store = store
        self._reader_closers = reader_closers
        self._waiting_reported = False

    def _handle_contention(self) -> None:
        for closer in self._reader_closers:
            closer()
        if not self._waiting_reported:
            self._waiting_reported = True
            self.signals.waiting.emit()

    def _write(self, snapshot: _SaveRequest) -> None:
        if isinstance(snapshot, _DisplaySave):
            if self._store is None:
                raise workspace_store.WorkspaceStoreConflictError(
                    "The workspace store changed"
                )
            snapshot.committed = self._store.publish_display(
                snapshot.base,
                windows=snapshot.windows,
                layout=snapshot.layout,
                on_contention=self._handle_contention,
            )
            return
        _prepare_workspace_figure_repairs(snapshot)
        owned_store = False
        target_store = self._store
        if target_store is None:
            target_store = workspace_store.WorkspaceStore.active(self._fname)
        if target_store is None:
            workspace_storage._seed_workspace_save_as(
                self._fname,
                snapshot.generation_plan,
                on_contention=self._handle_contention,
            )
            target_store = workspace_store.WorkspaceStore(
                self._fname,
                create=not pathlib.Path(self._fname).exists(),
            )
            owned_store = True
        try:
            committed = workspace_storage._write_workspace_generation(
                target_store,
                snapshot.generation_plan,
                compression_mode=snapshot.compression_mode,
                on_contention=self._handle_contention,
            )
            snapshot.committed = committed
            # The store read and verified a private copy of the published
            # metadata. Use it for adoption and the saved code signature.
            snapshot.generation_plan = replace(
                snapshot.generation_plan, manifest=committed.manifest
            )
            snapshot._figure_source_ownership.close()
            if snapshot.repair_embedded_figure_data:
                snapshot.close_data()
                workspace_storage._compact_workspace_store(target_store)
        finally:
            if owned_store:
                target_store.close()

    def run(self) -> None:
        start_time = time.perf_counter()
        error: _WorkspaceSaveError | None = None
        try:
            self._write(self._snapshot)
        except workspace_storage._WorkspaceBackingFileNotFoundError as exc:
            error = _WorkspaceSaveError(
                traceback_text=traceback.format_exc(),
                missing_source_path=exc.source_path,
            )
        except workspace_storage._WorkspacePublicationConflictError as exc:
            error = _WorkspaceSaveError(
                traceback_text=traceback.format_exc(),
                publication_conflict_path=exc.path,
            )
        except workspace_store.WorkspaceStoreConflictError:
            error = _WorkspaceSaveError(
                traceback_text=traceback.format_exc(),
                publication_conflict_path=os.fsdecode(self._fname),
            )
        except PermissionError as exc:
            error = _WorkspaceSaveError(
                traceback_text=traceback.format_exc(),
                access_denied_path=os.fsdecode(exc.filename or self._fname),
            )
        except Exception:
            error = _WorkspaceSaveError(traceback_text=traceback.format_exc())
        finally:
            # Source ownership ends when the GUI handles completion.
            if isinstance(self._snapshot, _WorkspaceSaveSnapshot):
                with contextlib.suppress(Exception):
                    self._snapshot.close_data()
        self.signals.finished.emit(time.perf_counter() - start_time, error)


class _WorkspaceGcWorkerSignals(QtCore.QObject):
    finished = QtCore.Signal(bool, object)


class _WorkspaceGcResultReceiver(QtCore.QObject):
    def __init__(
        self,
        callback: Callable[[bool, str | None], None],
        *,
        parent: QtCore.QObject,
    ) -> None:
        super().__init__(parent)
        self._callback = callback

    @QtCore.Slot(bool, object)
    def finish(self, more: bool, error: str | None) -> None:
        self._callback(more, error)


class _WorkspaceGcDeferred(Exception):
    """Stop optional cleanup until a later save can retry it."""


class _WorkspaceGcWorker(QtCore.QRunnable):
    """Release the writer between batches so a queued save can run."""

    def __init__(
        self,
        store: workspace_store.WorkspaceStore,
        *,
        reader_closers: tuple[Callable[[], None], ...] = (),
    ) -> None:
        super().__init__()
        self.signals = _WorkspaceGcWorkerSignals()
        self._store = store
        self._reader_closers = reader_closers

    def _handle_contention(self) -> None:
        for closer in self._reader_closers:
            closer()
        raise _WorkspaceGcDeferred

    def run(self) -> None:
        more = False
        error: str | None = None
        try:
            if self._store.write_lock.acquire(blocking=False):
                try:
                    more = self._store.collect_garbage(
                        max_objects=64,
                        on_contention=self._handle_contention,
                    )
                finally:
                    self._store.write_lock.release()
        except _WorkspaceGcDeferred:
            # A later save schedules cleanup again. Do not immediately retry a
            # cloud provider or another process that still holds the file.
            pass
        except Exception:
            error = traceback.format_exc()
        self.signals.finished.emit(more, error)


class _WorkspaceSaver:
    """Serialize and snapshot workspace state for one manager."""

    def __init__(
        self, manager: ImageToolManager, controller: _WorkspaceController
    ) -> None:
        self._manager = manager
        self._controller = controller
        self._display_base: _DisplayBase | None = None
        self._figure_repair_cache: dict[
            str, tuple[bytes, tuple[figure_repair._WorkspaceFigureMismatch, ...]]
        ] = {}

    def _dataset_source_paths(
        self, dataset: xr.Dataset, node: _ManagedWindowNode
    ) -> frozenset[pathlib.Path]:
        lazy_variables = [
            variable
            for variable in dataset.variables.values()
            if not variable._in_memory
        ]
        if not lazy_variables:
            return frozenset()
        paths = set(node._workspace_sources)
        for variable in lazy_variables:
            source = workspace_arrays._xarray_source_path(
                variable.encoding.get("source")
            )
            if source is not None:
                paths.add(pathlib.Path(source))
        return frozenset(paths)

    def _own_snapshot_sources(self, snapshot: _WorkspaceSaveSnapshot) -> None:
        ownership = snapshot._source_ownership
        try:
            for path in snapshot.source_paths:
                if path not in self._controller._workspace_sources:
                    path = path.resolve()
                if path in self._controller._workspace_sources:
                    access = self._controller._workspace_document_access(path)
                    ownership.callback(access.release)
            sources = {
                (item.source_file, item.source_path)
                for item in snapshot.generation_plan.objects
                if item.source_file is not None and item.source_path is not None
            }
            figure_payloads = {
                (str(item.payload[0]), item.payload[1].strip("/"))
                for item in snapshot.figure_repairs
                if item.payload is not None
            }
            sources.update(
                (str(source.pending[0]), source.pending[1])
                for item in snapshot.figure_repairs
                for source in item.sources.values()
                if source.pending is not None
            )
            for source_file, source_path in sources:
                current_store = self._controller._workspace_store
                store = (
                    current_store
                    if current_store is not None
                    and not current_store.closed
                    and pathlib.Path(source_file) == current_store.path
                    else workspace_store.WorkspaceStore.active(source_file)
                )
                parts = source_path.strip("/").split("/")
                if (
                    store is not None
                    and len(parts) >= 2
                    and parts[0] == _persistence_constants.WORKSPACE_OBJECTS_GROUP
                ):
                    store.acquire_object(parts[1])
                    object_ownership = (
                        snapshot._figure_source_ownership
                        if (source_file, source_path.strip("/")) in figure_payloads
                        else ownership
                    )
                    object_ownership.callback(store.release_object, parts[1])
            figure_source_paths = {
                path
                for item in snapshot.figure_repairs
                for source in item.sources.values()
                for path in source.source_paths
            }
            for path in figure_source_paths:
                store = workspace_store.WorkspaceStore.active(path)
                if store is not None:
                    for object_id in store.leased_object_ids:
                        store.acquire_object(object_id)
                        snapshot._figure_source_ownership.callback(
                            store.release_object, object_id
                        )
        except Exception:
            snapshot.close()
            raise

    @staticmethod
    def _workspace_reader_closer(
        node: _ManagedWindowNode, target: str | None
    ) -> Callable[[], None] | None:
        """Check the source only when the reader has not been identified yet."""
        if node.imagetool is None:
            return None
        closer = node.slicer_area._data_resource_close_callback()
        if (
            closer is not None
            and target is not None
            and target
            not in workspace_arrays.dataarray_source_paths(node.slicer_area._data)
        ):
            return None
        return closer

    def _workspace_reader_closers(
        self, fname: str | os.PathLike[str], *, display: bool = False
    ) -> tuple[Callable[[], None], ...]:
        """Return reusable closers for displayed data from one workspace."""
        nodes = self._manager._tool_graph.nodes
        base = self._display_base if display else None
        if base is None:
            target = workspace_arrays._normalized_file_path(fname)
            if target is None:
                return ()
            readers = nodes.keys()
        else:
            target = None
            readers = base.readers
        closers = {}
        for uid in readers:
            closer = self._workspace_reader_closer(nodes[uid], target)
            if closer is not None:
                closers[id(closer)] = closer
        return tuple(closers.values())

    def _close_workspace_idle_readers(self, fname: str | os.PathLike[str]) -> None:
        for closer in self._workspace_reader_closers(fname):
            closer()

    @staticmethod
    def _serialized_tool_data_references(
        datasets: Iterable[xr.Dataset],
    ) -> tuple[tuple[str, str, dict[str, dict[str, typing.Any]]], ...]:
        references_by_uid: dict[str, tuple[str, dict[str, dict[str, typing.Any]]]] = {}
        for ds in datasets:
            if ds.attrs.get("manager_node_kind") != "tool":
                continue
            uid = ds.attrs.get("manager_node_uid")
            snapshot_token = ds.attrs.get("manager_node_snapshot_token")
            if (
                not isinstance(uid, str)
                or not uid
                or not isinstance(snapshot_token, str)
                or not snapshot_token
            ):
                continue
            references_by_uid[uid] = (
                snapshot_token,
                erlab.interactive.utils.ToolWindow._saved_tool_data_references(ds),
            )
        return tuple(
            (uid, snapshot_token, references)
            for uid, (snapshot_token, references) in sorted(references_by_uid.items())
        )

    def _annotate_workspace_dataset(
        self,
        ds: xr.Dataset,
        node: _ImageToolWrapper | _ManagedWindowNode,
        *,
        kind: typing.Literal["imagetool", "tool"],
    ) -> xr.Dataset:
        ds.attrs["manager_node_uid"] = node.uid
        ds.attrs["manager_node_kind"] = kind
        # HDF5 dimension scales can add integer labels to an unlabeled axis.
        # A tool that shares this input must see the original coordinates.
        data_name = (
            _persistence_constants.ITOOL_DATA_NAME
            if kind == "imagetool"
            else _persistence_constants.SAVED_TOOL_DATA_NAME
        )
        if data_name in ds and ds[data_name].size:
            unlabeled = [dim for dim in ds[data_name].dims if dim not in ds.coords]
            if unlabeled:
                ds.attrs["manager_node_unlabeled_dims"] = json.dumps(unlabeled)
        ds.attrs["manager_node_snapshot_token"] = node.snapshot_token
        ds.attrs["manager_node_source_snapshot_token"] = node.source_snapshot_token
        ds.attrs["manager_node_added_at"] = node.added_time_iso
        if node.note:
            ds.attrs["manager_node_note"] = node.note
        else:
            ds.attrs.pop("manager_node_note", None)
        if kind == "imagetool":
            workspace_format._set_imagetool_provenance_attrs(
                ds.attrs, node.persistence_provenance_spec
            )
        else:
            ds.attrs.pop(_persistence_constants.MANAGER_PROVENANCE_SPEC_ATTR, None)
        if isinstance(node, _ImageToolWrapper) and node.source_input_ndim is not None:
            ds.attrs["manager_node_source_input_ndim"] = int(node.source_input_ndim)
        if isinstance(node, _ImageToolWrapper) and node.watched:
            watched_metadata = node.watched_metadata()
            ds.attrs["manager_node_watched_varname"] = typing.cast(
                "str", watched_metadata["varname"]
            )
            ds.attrs["manager_node_watched_uid"] = typing.cast(
                "str", watched_metadata["uid"]
            )
            workspace_link_id = watched_metadata.get("workspace_link_id")
            if workspace_link_id is not None:
                ds.attrs["manager_node_watched_workspace_link_id"] = str(
                    workspace_link_id
                )
            source_label = watched_metadata.get("source_label")
            if source_label is not None:
                ds.attrs["manager_node_watched_source_label"] = str(source_label)
            source_uid = watched_metadata.get("source_uid")
            if source_uid is not None:
                ds.attrs["manager_node_watched_source_uid"] = str(source_uid)
            ds.attrs["manager_node_watched_connected"] = bool(
                watched_metadata.get("connected", False)
            )
        output_id = node.output_id if node.parent_uid is not None else None
        if kind == "imagetool" and output_id is not None:
            ds.attrs["manager_node_output_id"] = output_id
        source_spec = node.source_spec
        if kind == "imagetool" and source_spec is not None:
            ds.attrs[_persistence_constants.MANAGER_LIVE_SOURCE_SPEC_ATTR] = json.dumps(
                source_spec.model_dump(mode="json")
            )
        if kind == "imagetool" and (source_spec is not None or output_id is not None):
            ds.attrs["manager_node_source_auto_update"] = bool(node.source_auto_update)
        return ds

    def pending_calculation_dataset(
        self, node: _ManagedWindowNode
    ) -> xr.Dataset | None:
        """Use the current graph report and references for an unopened tool."""
        if (
            node.pending_workspace_payload is None
            or node.uid not in self._manager._workspace_state.dirty_data
        ):
            return None
        graph = self._manager._operations.graph
        if not graph.has_calculation(node.uid):
            return None
        attrs = self._pending_workspace_tool_attrs(node)
        tool = erlab.interactive.utils.ToolWindow
        references = tool._saved_tool_data_references_from_metadata(attrs)
        if not references or any(
            ref["kind"] not in {"graph_input", "graph_result"}
            for ref in references.values()
        ):
            return None
        ds = xr.Dataset(
            {
                name: erlab.interactive.utils._tool_data_placeholder()
                for name in references
            },
            attrs=attrs,
        )
        report = graph.tool_report(node.uid)
        return ds if report is None else ds.assign(report.data_vars)

    def _materialize_saved_tool(self, node: _ManagedWindowNode) -> None:
        if (
            node.pending_workspace_payload is not None
            and not node.materialize_pending_workspace_payload()
        ):
            message = "Could not read this saved tool from the workspace"
            if node.display_text:
                message += f": {node.display_text!r}"
            message += f" ({node.uid})"
            _, unavailable_uids = self._pending_workspace_tool_reference_status(node)
            if unavailable_uids:
                message += ". Unavailable manager-node references: " + ", ".join(
                    unavailable_uids
                )
            raise ValueError(f"{message}.")

    def _serialize_workspace_node(
        self,
        constructor: dict[str, xr.Dataset],
        node: _ImageToolWrapper | _ManagedWindowNode,
        path: str,
        *,
        include_children: bool,
        include_filter: bool = True,
        graph_results: frozenset[str] | None = None,
        capture_pending_image: Callable[[_ManagedWindowNode, str], xr.Dataset | None]
        | None = None,
    ) -> None:
        pending_ds = (
            None if capture_pending_image is None else capture_pending_image(node, path)
        )
        if pending_ds is not None:
            constructor[f"{path}/imagetool"] = pending_ds
        elif node.is_imagetool:
            target: int | str = (
                node.index if isinstance(node, _ImageToolWrapper) else node.uid
            )
            tool = self._manager.get_imagetool(target)
            ds = tool._state_dataset(None, include_filter=include_filter)
            ds.attrs["itool_title"] = node.name
            constructor[f"{path}/imagetool"] = self._annotate_workspace_dataset(
                ds,
                node,
                kind="imagetool",
            )
            if graph_results is None and node.has_source_binding:
                # A standalone export has no graph document.
                ds.attrs["manager_node_source_state"] = node.source_state
        elif (pending_ds := self.pending_calculation_dataset(node)) is not None:
            constructor[f"{path}/tool"] = pending_ds
        else:
            self._materialize_saved_tool(node)
            tool = typing.cast("erlab.interactive.utils.ToolWindow", node.tool_window)
            if not tool.can_save_and_load():
                return
            with tool._save_tool_data_reference_context(
                self._manager._tool_graph.nodes,
                graph_results=graph_results,
                reference_validator=(
                    functools.partial(
                        self._controller._tool_data_reference_matches_current_data,
                        owner_node=node,
                    )
                ),
            ):
                ds = tool.to_dataset()
                if graph_results is not None:
                    ds.attrs.pop(_persistence_constants.TOOL_SOURCE_STATE_ATTR, None)
            ds.attrs.pop(
                _persistence_constants.TOOL_INPUT_PROVENANCE_SPEC_ATTR,
                None,
            )
            ds.attrs["tool_title"] = _strip_workspace_modified_placeholder(
                ds.attrs.get("tool_title", "")
            )
            constructor[f"{path}/tool"] = self._annotate_workspace_dataset(
                ds, node, kind="tool"
            )

        if not include_children:
            return
        for child_uid in node._childtool_indices:
            child = self._manager._child_node(child_uid)
            self._serialize_workspace_node(
                constructor,
                child,
                f"{path}/childtools/{child_uid}",
                include_children=include_children,
                include_filter=include_filter,
                capture_pending_image=capture_pending_image,
            )

    def _to_datatree(
        self,
        *,
        capture_pending_image: Callable[[_ManagedWindowNode, str], xr.Dataset | None]
        | None = None,
    ) -> xr.DataTree:
        """Capture all windows for rollback if workspace replacement fails."""
        constructor: dict[str, xr.Dataset] = {}
        for index in self._workspace_root_indices():
            self._serialize_workspace_node(
                constructor,
                self._manager._tool_graph.root_wrappers[index],
                str(index),
                include_children=True,
                capture_pending_image=capture_pending_image,
            )
        for uid in self._manager._tool_graph.figure_uids:
            node = self._manager._tool_graph.nodes.get(uid)
            if not isinstance(node, _ManagedWindowNode):
                continue
            self._serialize_workspace_node(
                constructor,
                node,
                f"figures/{uid}",
                include_children=False,
            )
        tree = xr.DataTree.from_dict(constructor)
        workspace_format._set_legacy_workspace_schema(tree.attrs)
        return tree

    def _workspace_node_path(self, uid: str) -> str:
        return self._workspace_node_path_for_node(self._manager._tool_graph.nodes[uid])

    def _workspace_node_path_for_node(
        self, node: _ImageToolWrapper | _ManagedWindowNode
    ) -> str:
        """Return the path for a node before or after graph registration."""
        if isinstance(node, _ImageToolWrapper):
            return str(node.index)
        if (
            self._manager._tool_graph.nodes.get(node.uid) is node
            and self._manager._is_figure_node(node)
        ) or (
            node.tool_window is not None
            and node.tool_window.manager_collection == "figures"
        ):
            return f"figures/{node.uid}"
        if node.parent_uid is None:
            raise KeyError(f"Node {node.uid!r} has no parent")
        return f"{self._workspace_node_path(node.parent_uid)}/childtools/{node.uid}"

    def _workspace_payload_path(self, uid: str) -> str:
        node = self._manager._tool_graph.nodes[uid]
        payload_name = "imagetool" if node.is_imagetool else "tool"
        return f"{self._workspace_node_path(uid)}/{payload_name}"

    def _workspace_root_indices(self) -> tuple[int, ...]:
        return self._manager._tool_graph.root_indices_for_workspace()

    def _workspace_link_metadata_by_uid(self) -> dict[str, tuple[int, bool]]:
        metadata: dict[str, tuple[int, bool]] = {}
        group_index = 0
        structural_groups: dict[str, tuple[list[str], bool]] = {}
        for uid, node in self._manager._tool_graph.nodes.items():
            link_key = node.workspace_link_key
            if link_key is None:
                continue
            group_nodes, _link_colors = structural_groups.setdefault(
                link_key, ([], node.workspace_link_colors)
            )
            group_nodes.append(uid)
        for group_nodes, link_colors in structural_groups.values():
            if len(group_nodes) <= 1:
                continue
            for uid in group_nodes:
                metadata[uid] = (group_index, link_colors)
            group_index += 1
        for linker in self._manager._link_registry.linkers:
            linked_nodes: list[_ImageToolWrapper | _ManagedWindowNode] = []
            for slicer_area in linker.children:
                node = self._manager.node_from_slicer_area(slicer_area)
                if (
                    node is None
                    or not node.is_imagetool
                    or node.imagetool is None
                    or node.slicer_area._linking_proxy is not linker
                ):
                    continue
                linked_nodes.append(node)
            if len(linked_nodes) <= 1:
                continue
            for node in linked_nodes:
                if node.uid in metadata:
                    continue
                metadata[node.uid] = (group_index, bool(linker.link_colors))
            group_index += 1
        return metadata

    def _workspace_node_uids(self) -> Iterator[str]:
        """Visit nodes in the order used to sign workspace code."""
        graph = self._manager._tool_graph

        def subtree(uid: str) -> Iterator[str]:
            yield uid
            for child_uid in graph.nodes[uid]._childtool_indices:
                if child_uid in graph.nodes:
                    yield from subtree(child_uid)

        for index in self._workspace_root_indices():
            yield from subtree(graph.root_wrappers[index].uid)
        for uid in graph.figure_uids:
            if uid in graph.nodes:
                yield from subtree(uid)

    def _workspace_node_manifest_entries(self) -> list[dict[str, typing.Any]]:
        entries: list[dict[str, typing.Any]] = []
        link_metadata = self._workspace_link_metadata_by_uid()

        for uid in self._workspace_node_uids():
            node = self._manager._tool_graph.nodes[uid]
            entry: dict[str, typing.Any] = {
                "uid": uid,
                # Payload group path relative to the workspace root HDF5 group.
                "path": self._workspace_node_path(uid),
                # Restores graph node type without probing payload attrs first.
                "kind": "imagetool" if node.is_imagetool else "tool",
                "parent_uid": node.parent_uid,
                "display_name": node.display_text,
            }
            graph = self._manager._operations.graph
            if node.is_imagetool and uid in graph:
                if node.current_revision_id not in (None, graph.source_revision(uid)):
                    raise ValueError("Conflicting ImageTool source revision")
            elif node.current_revision_id is not None:
                entry["current_revision_id"] = node.current_revision_id
                if not node.tracks_source_history:
                    entry["snapshot_only"] = True
            if node.is_imagetool:
                # Distinguishes embedded data from lazy file-backed/dask payloads.
                entry["data_backing"] = node.persistence_data_backing()[0]
                link_info = link_metadata.get(uid)
                if link_info is not None:
                    # link_group is an ordinal within this manifest, not a stable id.
                    entry["link_group"], entry["link_colors"] = link_info
            entries.append(entry)
        return entries

    def _workspace_script_snapshot(
        self,
    ) -> tuple[
        tuple[_WorkspaceScriptRequirement, ...],
        _WorkspaceScriptState,
        frozenset[tuple[str, str]],
    ]:
        """Capture requirements and exact embedded bytes from one manager state."""
        requirements = tuple(self._manager._extensions.collect_workspace_requirements())
        scripts = self._manager._workspace_state.extension_scripts.copy()
        source_keys: set[tuple[str, str]] = set()
        for (
            script_name,
            source_hash,
            source,
        ) in self._manager._extensions.collect_workspace_embedded_sources(requirements):
            scripts.remember_verified_source(script_name, source_hash, source)
            source_keys.add((script_name, source_hash))
        return requirements, scripts, frozenset(source_keys)

    def _workspace_manifest(
        self,
        *,
        script_snapshot: tuple[
            tuple[_WorkspaceScriptRequirement, ...],
            _WorkspaceScriptState,
            frozenset[tuple[str, str]],
        ]
        | None = None,
    ) -> tuple[dict[str, typing.Any], tuple[_ProvenanceRevision, ...], GraphDocument]:
        if script_snapshot is None:
            script_snapshot = self._workspace_script_snapshot()
        requirements, scripts, source_keys = script_snapshot
        document = GraphDocument.capture(self._manager._operations.graph)
        manifest = workspace_format._workspace_manifest_payload(
            document=document,
            root_order=self._workspace_root_indices(),
            nodes=self._workspace_node_manifest_entries(),
            erlab_version=str(erlab.__version__),
            workspace_link_id=self._manager._workspace_state.link_id,
        )
        manifest.update(self._workspace_metadata_snapshot())
        manifest["extension_requirements"] = scripts.requirement_manifest_value(
            requirements
        )
        manifest["embedded_extension_sources"] = scripts.source_manifest_value(
            source_keys
        )
        revision_records = workspace_revisions.workspace_records(
            self._manager, document.revisions
        )
        manifest["provenance_revisions"] = [
            workspace_revisions.revision_manifest_entry(row) for row in revision_records
        ]
        return manifest, revision_records, document

    def _workspace_metadata_snapshot(self) -> dict[str, typing.Any]:
        """Capture the document settings restored by a full workspace load."""
        return {
            "manager_layout": self._workspace_layout_snapshot(),
            "loader_state": self._workspace_loader_state_snapshot(),
            "standalone_apps": self._workspace_standalone_apps_snapshot(),
            "interactive_option_overrides": self._workspace_option_overrides_snapshot(),
            "acquisition_context": self._manager._acquisition_context.state_payload(),
        }

    def _workspace_compression_mode(self) -> WorkspaceCompressionMode:
        return self._manager.effective_interactive_options.io.workspace.compression

    def _workspace_layout_snapshot(self) -> dict[str, typing.Any]:
        return {
            "window_state": _qt_state.qt_window_state_payload(self._manager),
            # QSplitter state preserves pane sizes and collapsed/expanded handles.
            "main_splitter": erlab.interactive.utils._qt_bytearray_to_base64(
                self._manager.main_splitter.saveState()
            ),
            "right_splitter": erlab.interactive.utils._qt_bytearray_to_base64(
                self._manager.right_splitter.saveState()
            ),
            "metadata_editor": self._manager._metadata_editor.layout_payload(),
        }

    def _workspace_option_overrides_snapshot(self) -> dict[str, typing.Any]:
        return workspace_format.WorkspaceOptionOverridesState(
            overrides=erlab.interactive._options.core.normalize_workspace_option_overrides(
                self._manager._workspace_state.option_overrides
            )
        ).model_dump(mode="json")

    def _workspace_loader_state_snapshot(self) -> dict[str, typing.Any]:
        manager_loader_kwargs = self._manager._recent_loader_kwargs_by_filter
        manager_loader_extensions = self._manager._recent_loader_extensions_by_filter
        explorer_kwargs = self._controller._loader_state.explorer_loader_kwargs_by_name
        explorer_extensions = (
            self._controller._loader_state.explorer_loader_extensions_by_name
        )
        explorer = self._manager._standalone_app_windows.get("explorer")
        if explorer is not None and erlab.interactive.utils.qt_is_valid(explorer):
            kwargs_getter = getattr(explorer, "loader_kwargs_by_name", None)
            if callable(kwargs_getter):
                explorer_kwargs = kwargs_getter()
            extensions_getter = getattr(explorer, "loader_extensions_by_name", None)
            if callable(extensions_getter):
                explorer_extensions = extensions_getter()
        self._manager._sync_shared_loader_state(
            explorer_kwargs,
            explorer_extensions,
            apply_explorer=False,
        )
        runtime_state = workspace_format.WorkspaceLoaderState(
            recent_directory=self._manager._recent_directory,
            recent_name_filter=self._manager._recent_name_filter,
            manager_loader_kwargs_by_filter={
                str(name): dict(kwargs)
                for name, kwargs in manager_loader_kwargs.items()
            },
            manager_loader_extensions_by_filter={
                str(name): dict(extensions)
                for name, extensions in manager_loader_extensions.items()
            },
            explorer_loader_kwargs_by_name={
                str(name): dict(kwargs) for name, kwargs in explorer_kwargs.items()
            },
            explorer_loader_extensions_by_name={
                str(name): dict(extensions)
                for name, extensions in explorer_extensions.items()
            },
        )
        self._controller._loader_state = runtime_state
        serialized_state = runtime_state.model_copy(
            update={
                "manager_loader_kwargs_by_filter": {
                    name: _serialize_loader_kwargs(kwargs)
                    for name, kwargs in (
                        runtime_state.manager_loader_kwargs_by_filter.items()
                    )
                },
                "explorer_loader_kwargs_by_name": {
                    name: _serialize_loader_kwargs(kwargs)
                    for name, kwargs in (
                        runtime_state.explorer_loader_kwargs_by_name.items()
                    )
                },
            }
        )
        return serialized_state.model_dump(mode="json", exclude_none=True)

    def _workspace_standalone_apps_snapshot(self) -> dict[str, typing.Any]:
        app_states: dict[str, dict[str, typing.Any]] = {}
        for key in self._manager._standalone_app_specs:
            widget = self._manager._standalone_app_windows.get(key)
            state: dict[str, typing.Any] | None = None
            if widget is not None and erlab.interactive.utils.qt_is_valid(widget):
                state_getter = getattr(widget, "workspace_state_payload", None)
                if callable(state_getter):
                    state = typing.cast("dict[str, typing.Any]", state_getter())
            elif key in self._manager._standalone_app_pending_states:
                state = self._manager._standalone_app_pending_states[key]
            if state is None:
                continue
            validated = self._controller._validated_standalone_app_state(key, state)
            if validated is not None:
                app_states[key] = validated
        return workspace_format.StandaloneAppsState(apps=app_states).model_dump(
            mode="json", exclude_none=True
        )

    def _workspace_stale_reference_rewrite_uids(
        self, available_uids: frozenset[str]
    ) -> list[str]:
        rewrite_uids: list[str] = []
        for uid, node in self._manager._tool_graph.nodes.items():
            if node.is_imagetool:
                continue
            if node.pending_workspace_tool_payload is not None:
                if not self._pending_workspace_tool_reference_status(node)[0]:
                    rewrite_uids.append(uid)
                continue
            tool = typing.cast("erlab.interactive.utils.ToolWindow", node.tool_window)
            if tool is None:
                continue
            if not tool.can_save_and_load():
                continue
            if tool._persistence_reference_node_uids() - available_uids:
                rewrite_uids.append(uid)
                continue
            references = node._workspace_tool_data_references
            if not references:
                continue
            if not all(
                self._controller._tool_data_reference_matches_current_snapshot(
                    reference
                )
                for reference in references.values()
            ):
                rewrite_uids.append(uid)
        return sorted(rewrite_uids, key=self._workspace_node_path)

    @staticmethod
    def _workspace_figure_arrays_identical(
        stored: xr.DataArray,
        current: xr.DataArray,
        *,
        on_mismatch: Callable[[tuple[int, ...], typing.Any], None] | None = None,
        on_metadata_mismatch: Callable[[], None] | None = None,
    ) -> bool:
        """Compare captured data in bounded blocks, including its metadata."""
        if (
            stored.name != current.name
            or stored.dims != current.dims
            or stored.shape != current.shape
            or stored.dtype != current.dtype
            or stored.coords.keys() != current.coords.keys()
        ):
            if on_metadata_mismatch is not None:
                on_metadata_mismatch()
            return False
        pairs = [(stored.variable, current.variable)]
        pairs.extend(
            (coord.variable, current.coords[name].variable)
            for name, coord in stored.coords.items()
        )
        for index, (left, right) in enumerate(pairs):
            if left.dims != right.dims or not xr.Dataset(attrs=left.attrs).identical(
                xr.Dataset(attrs=right.attrs)
            ):
                if on_metadata_mismatch is not None:
                    on_metadata_mismatch()
                return False
            if not workspace_storage._workspace_dataset_values_equal(
                left, right, on_mismatch=on_mismatch if index == 0 else None
            ):
                if index != 0 and on_metadata_mismatch is not None:
                    on_metadata_mismatch()
                return False
        return True

    def _capture_figure_repair_sources(
        self, attrs: Mapping[str, typing.Any], *, capture_data: bool = True
    ) -> dict[str, figure_repair._WorkspaceFigureSource]:
        sources = {}
        graph = self._manager._operations.graph
        for variable_name, source in figure_source_storage.embedded_workspace_sources(
            attrs
        ).items():
            node = self._manager._tool_graph.nodes.get(
                typing.cast("str", source.node_uid)
            )
            if node is None or not node.is_imagetool:
                continue
            pending = node.pending_workspace_memory_payload
            try:
                data = None
                if capture_data and (
                    pending is None
                    or (
                        source.data_role == "displayed"
                        and graph.filtered_checkpoint_id(node.uid) is not None
                    )
                ):
                    data = node.data_for_role(source.data_role)
            except (KeyError, OSError, RuntimeError, TypeError, ValueError):
                continue
            source_paths = set(node._workspace_sources)
            if data is not None:
                for variable in (
                    data.variable,
                    *(coordinate.variable for coordinate in data.coords.values()),
                ):
                    source_path = variable.encoding.get("source")
                    if not variable._in_memory and isinstance(
                        source_path, (str, bytes, os.PathLike)
                    ):
                        source_paths.add(pathlib.Path(os.fsdecode(source_path)))
            sources[variable_name] = figure_repair._WorkspaceFigureSource(
                node_uid=node.uid,
                snapshot_token=node.snapshot_token_for_role(source.data_role),
                data_role=source.data_role,
                data=None if data is None else data.copy(deep=False),
                pending=pending,
                attrs=copy.deepcopy(node.pending_workspace_payload_attrs),
                name=None if node.name == "" else node.name,
                source_input_ndim=getattr(node, "source_input_ndim", None),
                source_paths=frozenset(source_paths),
            )
        return sources

    def _figure_repair_context(
        self, attrs: Mapping[str, typing.Any]
    ) -> figure_repair._WorkspaceFigureRepair:
        return figure_repair._WorkspaceFigureRepair(
            self._capture_figure_repair_sources(attrs),
            self._figure_repair_cache,
            self._workspace_figure_arrays_identical,
        )

    def _adopt_figure_repair_cache(self, snapshot: _WorkspaceSaveSnapshot) -> None:
        for uid, cached in snapshot.figure_repair_cache_updates.items():
            self._figure_repair_cache.pop(uid, None)
            if cached is not None:
                self._figure_repair_cache[uid] = cached
        while len(self._figure_repair_cache) > 64:
            self._figure_repair_cache.pop(next(iter(self._figure_repair_cache)))

    def _repair_workspace_figure_dataset(
        self, node: _ImageToolWrapper | _ManagedWindowNode, ds: xr.Dataset
    ) -> figure_repair._WorkspaceFigureRepairResult:
        return self._figure_repair_context(ds.attrs)._repair_workspace_figure_dataset(
            node.uid, ds
        )

    def _workspace_figure_repair_cache_state(
        self,
        payload: tuple[str | os.PathLike[str], str],
        attrs: Mapping[str, typing.Any],
        *,
        cached: tuple[bytes, tuple[figure_repair._WorkspaceFigureMismatch, ...]]
        | None = None,
    ) -> tuple[bytes, bool] | None:
        return self._figure_repair_context(attrs)._workspace_figure_repair_cache_state(
            payload, attrs, cached=cached
        )

    def _repair_saved_workspace_figure_dataset(
        self,
        node: _ImageToolWrapper | _ManagedWindowNode,
        payload: tuple[str | os.PathLike[str], str],
        attrs: Mapping[str, typing.Any],
    ) -> xr.Dataset | None:
        return self._figure_repair_context(
            attrs
        )._repair_saved_workspace_figure_dataset(node.uid, payload, attrs)

    def _save_workspace_document(
        self,
        fname: str | os.PathLike[str],
        *,
        document_access: _WorkspaceDocumentAccess | None = None,
        mark_clean: bool = True,
        legacy_source_path: str | os.PathLike[str] | None = None,
    ) -> None:
        if document_access is None:
            _require_itws_workspace_path(fname, _WORKSPACE_SAVE_SUFFIX_ERROR)
            with self._controller._workspace_save_context():
                self._controller._drain_workspace_deferred_events()
            with self._controller._workspace_document_access_context(fname) as access:
                self._save_workspace_document(
                    access.path,
                    document_access=access,
                    mark_clean=mark_clean,
                    legacy_source_path=legacy_source_path,
                )
            return

        fname = document_access.path
        _require_itws_workspace_path(fname, _WORKSPACE_SAVE_SUFFIX_ERROR)
        self._controller._discard_unreachable_provenance_revisions()
        self._manager._workspace_state.saving_depth += 1
        snapshot: _WorkspaceSaveSnapshot | None = None
        target_store: workspace_store.WorkspaceStore | None = None
        owned_store = False
        try:
            with self._controller._workspace_save_context():
                snapshot = self._workspace_generation_save_snapshot(
                    self._manager._workspace_state.dirty_generation,
                    fname=fname,
                    legacy_source_path=legacy_source_path,
                )
                self._close_workspace_idle_readers(fname)
            target_store = workspace_store.WorkspaceStore.active(fname)
            if target_store is None:
                target_store = workspace_store.WorkspaceStore(
                    fname,
                    create=not pathlib.Path(fname).exists(),
                )
                owned_store = True
            committed_generation = workspace_storage._write_workspace_generation(
                target_store,
                snapshot.generation_plan,
                compression_mode=snapshot.compression_mode,
            )
            if snapshot.repair_embedded_figure_data:
                snapshot.close_data()
                workspace_storage._compact_workspace_store(target_store)
            self._controller._adopt_committed_workspace_generation(
                fname,
                snapshot,
                manifest=committed_generation.manifest,
            )
            self._controller._record_saved_workspace_code_trust(
                committed_generation.manifest,
                trusted_lineage=snapshot.trusted_lineage,
            )
            self._bind_display_base(
                None if snapshot.repair_embedded_figure_data else committed_generation,
                graph_version=snapshot.graph_version,
            )
        finally:
            if snapshot is not None:
                snapshot.close()
            if owned_store and target_store is not None:
                target_store.close()
            self._manager._workspace_state.saving_depth -= 1
        if mark_clean:
            self._controller._mark_workspace_clean()

    @staticmethod
    def _pending_workspace_node_attrs(
        node: _ImageToolWrapper | _ManagedWindowNode,
        attrs: Mapping[str, typing.Any] | None,
        *,
        kind: typing.Literal["imagetool", "tool"],
    ) -> dict[str, typing.Any]:
        if attrs is None:
            attrs = {}
        attrs = dict(attrs)
        attrs["manager_node_uid"] = node.uid
        attrs["manager_node_kind"] = kind
        attrs["manager_node_snapshot_token"] = node.snapshot_token
        attrs["manager_node_source_snapshot_token"] = node.source_snapshot_token
        attrs["manager_node_added_at"] = node.added_time_iso
        if node.note:
            attrs["manager_node_note"] = node.note
        else:
            attrs.pop("manager_node_note", None)
        return attrs

    def _pending_workspace_imagetool_attrs(
        self,
        node: _ImageToolWrapper | _ManagedWindowNode,
        *,
        stored_attrs: Mapping[str, typing.Any] | None = None,
    ) -> dict[str, typing.Any]:
        attrs = node.pending_workspace_payload_attrs
        attrs = self._pending_workspace_node_attrs(
            node, stored_attrs if attrs is None else attrs, kind="imagetool"
        )
        attrs["itool_name"] = node.name
        attrs["itool_title"] = node.name

        workspace_format._set_imagetool_provenance_attrs(
            attrs, node.persistence_provenance_spec
        )

        if isinstance(node, _ImageToolWrapper):
            if node.source_input_ndim is None:
                attrs.pop("manager_node_source_input_ndim", None)
            else:
                attrs["manager_node_source_input_ndim"] = int(node.source_input_ndim)
            if node.watched:
                watched_metadata = node.watched_metadata()
                attrs["manager_node_watched_varname"] = watched_metadata["varname"]
                attrs["manager_node_watched_uid"] = watched_metadata["uid"]
                workspace_link_id = watched_metadata.get("workspace_link_id")
                if workspace_link_id is None:
                    attrs.pop("manager_node_watched_workspace_link_id", None)
                else:
                    attrs["manager_node_watched_workspace_link_id"] = str(
                        workspace_link_id
                    )
                source_label = watched_metadata.get("source_label")
                if source_label is None:
                    attrs.pop("manager_node_watched_source_label", None)
                else:
                    attrs["manager_node_watched_source_label"] = str(source_label)
                source_uid = watched_metadata.get("source_uid")
                if source_uid is None:
                    attrs.pop("manager_node_watched_source_uid", None)
                else:
                    attrs["manager_node_watched_source_uid"] = str(source_uid)
                attrs["manager_node_watched_connected"] = bool(
                    watched_metadata.get("connected", False)
                )
            else:
                for key in (
                    "manager_node_watched_varname",
                    "manager_node_watched_uid",
                    "manager_node_watched_workspace_link_id",
                    "manager_node_watched_source_label",
                    "manager_node_watched_source_uid",
                    "manager_node_watched_connected",
                ):
                    attrs.pop(key, None)

        output_id = node.output_id if node.parent_uid is not None else None
        if output_id is None:
            attrs.pop("manager_node_output_id", None)
        else:
            attrs["manager_node_output_id"] = output_id

        source_spec = node.source_spec
        if source_spec is None:
            attrs.pop(_persistence_constants.MANAGER_LIVE_SOURCE_SPEC_ATTR, None)
        else:
            attrs[_persistence_constants.MANAGER_LIVE_SOURCE_SPEC_ATTR] = json.dumps(
                source_spec.model_dump(mode="json")
            )
        attrs.pop("manager_node_source_state", None)
        if source_spec is None and output_id is None:
            attrs.pop("manager_node_source_auto_update", None)
        else:
            if stored_attrs is not None:
                attrs["manager_node_source_state"] = node.source_state
            attrs["manager_node_source_auto_update"] = bool(node.source_auto_update)
        return attrs

    def _pending_workspace_tool_attrs(
        self, node: _ImageToolWrapper | _ManagedWindowNode
    ) -> dict[str, typing.Any]:
        attrs = self._pending_workspace_node_attrs(
            node, node.pending_workspace_payload_attrs, kind="tool"
        )
        old_display_name = workspace_format._decode_workspace_attr_text(
            attrs.get("tool_display_name")
        )
        old_title = workspace_format._decode_workspace_attr_text(
            attrs.get("tool_title")
        )
        attrs["tool_display_name"] = node.name
        if old_title and old_display_name and old_title.endswith(old_display_name):
            attrs["tool_title"] = old_title[: -len(old_display_name)] + node.name
        else:
            attrs["tool_title"] = node.name

        references = self._pending_workspace_tool_references(attrs) or {}
        if any(
            isinstance(reference, dict) and reference.get("kind") == "graph_input"
            for reference in references.values()
        ):
            for key in workspace_format._TOOL_BINDING_ATTRS:
                attrs.pop(key, None)
            return attrs
        script_inputs = node.tool_script_inputs
        has_legacy_parent_reference = any(
            isinstance(reference, dict) and reference.get("kind") == "parent_source"
            for reference in references.values()
        )
        if script_inputs:
            primary_input = node.tool_primary_input
            attrs.update(
                erlab.interactive.utils.ToolWindow._saved_script_input_attrs(
                    script_inputs, primary_input
                )
            )
            if not has_legacy_parent_reference:
                attrs.pop(_persistence_constants.TOOL_SOURCE_SPEC_ATTR, None)
            if not any(
                item.name == primary_input and item.source_spec is None
                for item in script_inputs
            ):
                attrs.pop(_persistence_constants.TOOL_SOURCE_BINDING_ATTR, None)
        elif _persistence_constants.TOOL_SCRIPT_INPUTS_ATTR not in attrs:
            attrs.pop(_persistence_constants.TOOL_PRIMARY_INPUT_ATTR, None)
        has_saved_inputs = bool(script_inputs) or any(
            key in attrs
            for key in (
                _persistence_constants.TOOL_SCRIPT_INPUTS_ATTR,
                _persistence_constants.TOOL_SOURCE_SPEC_ATTR,
                _persistence_constants.TOOL_SOURCE_BINDING_ATTR,
            )
        )
        attrs.pop(_persistence_constants.TOOL_SOURCE_STATE_ATTR, None)
        if has_saved_inputs:
            attrs[_persistence_constants.TOOL_SOURCE_AUTO_UPDATE_ATTR] = bool(
                node.source_auto_update
            )
        else:
            attrs.pop(_persistence_constants.TOOL_SOURCE_AUTO_UPDATE_ATTR, None)
        attrs.pop(_persistence_constants.TOOL_INPUT_PROVENANCE_SPEC_ATTR, None)
        attrs.pop(_persistence_constants.MANAGER_PROVENANCE_SPEC_ATTR, None)
        return attrs

    @staticmethod
    def _tool_payload_has_saved_input_provenance(
        node: _ImageToolWrapper | _ManagedWindowNode,
        previous: Mapping[str, typing.Any] | None,
    ) -> bool:
        """Return whether a reusable tool payload has legacy input provenance."""
        attr_name = _persistence_constants.TOOL_INPUT_PROVENANCE_SPEC_ATTR
        pending_attrs = node.pending_workspace_payload_attrs
        if pending_attrs is not None and attr_name in pending_attrs:
            return True
        if previous is None:
            return False
        payload_attrs = previous.get("payload_attrs")
        if payload_attrs is None:
            return False
        try:
            attrs = workspace_format._restore_workspace_manifest_attrs(payload_attrs)
        except Exception:
            return True
        return attr_name in attrs

    def _pending_workspace_payload_attrs_for_save(
        self, node: _ImageToolWrapper | _ManagedWindowNode
    ) -> dict[str, typing.Any] | None:
        match node.pending_workspace_payload_kind:
            case "imagetool":
                return self._pending_workspace_imagetool_attrs(node)
            case "tool":
                return self._pending_workspace_tool_attrs(node)
            case _:
                return None

    @staticmethod
    def _pending_workspace_tool_references(
        attrs: Mapping[str, typing.Any] | None,
    ) -> dict[str, typing.Any] | None:
        """Inspect each link even when another reference is malformed."""
        if attrs is None:
            return {}
        payload = workspace_format._decode_workspace_attr_text(
            attrs.get(_persistence_constants.TOOL_DATA_REFERENCES_ATTR)
        )
        if payload is None:
            return (
                {}
                if _persistence_constants.TOOL_DATA_REFERENCES_ATTR not in attrs
                else None
            )
        try:
            references = json.loads(payload)
        except (TypeError, ValueError):
            return None
        return references if isinstance(references, dict) else None

    def _pending_workspace_tool_reference_status(
        self, node: _ImageToolWrapper | _ManagedWindowNode
    ) -> tuple[bool, tuple[str, ...]]:
        """Return reference availability and unavailable node UIDs."""
        references = self._pending_workspace_tool_references(
            node.pending_workspace_payload_attrs
        )
        if references is None:
            return False, ()

        available = True
        unavailable_uids: set[str] = set()
        for reference in references.values():
            if not isinstance(reference, dict):
                available = False
                continue
            kind = reference.get("kind")
            if kind == "parent_source":
                parent_uid = node.parent_uid
                if (
                    parent_uid is None
                    or parent_uid not in self._manager._tool_graph.nodes
                ):
                    available = False
                    if isinstance(parent_uid, str):
                        unavailable_uids.add(parent_uid)
                continue
            if kind in {"graph_input", "graph_result"}:
                if node.uid not in self._manager._operations.graph:
                    available = False
                continue
            if kind != "manager_node":
                available = False
                continue
            node_uid = reference.get("node_uid")
            if not isinstance(node_uid, str) or not node_uid:
                available = False
                continue
            if not self._controller._tool_data_reference_matches_current_snapshot(
                reference
            ):
                available = False
                unavailable_uids.add(node_uid)
        return available, tuple(sorted(unavailable_uids))

    def _owner_versions(self) -> tuple[object, ...]:
        """Identify the live owners whose contents are in the saved body."""
        state = self._manager._workspace_state
        graph = self._manager._operations.graph
        revisions = self._manager._provenance_revisions
        return (
            state.document_id,
            self._controller._workspace_store,
            state.code_trust,
            self._manager._tool_graph.structure_generation,
            graph,
            graph.workspace_version,
            revisions,
            revisions.generation,
            state.binding_generation,
        )

    def _bind_display_base(
        self,
        saved: workspace_store._WorkspaceGeneration | None,
        *,
        graph_version: tuple[int, int, int] | None = None,
    ) -> None:
        """Bind the exact saved manifest once, after all full save or load work."""
        self._display_base = None
        state = self._manager._workspace_state
        store = self._controller._workspace_store
        if (
            saved is None
            or saved.root_checksum is None
            or (
                graph_version is not None
                and graph_version != self._manager._operations.graph.workspace_version
            )
            or store is None
            or store.workspace_id is None
            or state.save_as_only
            or state.saved_manifest is not saved.manifest
            or state.schema_version
            != workspace_format._current_workspace_schema_version()
            or saved.manifest.get("erlab_version") != str(erlab.__version__)
            or saved.manifest.get("extension_requirements")
            or saved.manifest.get("embedded_extension_sources")
        ):
            return
        nodes = self._manager._tool_graph.nodes
        entries = saved.manifest["nodes"]
        if len(entries) != len(nodes):
            return
        positions = {}
        readers = set()
        for i, entry in enumerate(entries):
            uid = entry.get("uid")
            if not isinstance(uid, str) or uid not in nodes or uid in positions:
                return
            positions[uid] = i
            node = nodes[uid]
            if node.is_imagetool:
                # Keep IDs only. A callback can keep an old dataset alive.
                if self._workspace_reader_closer(node, str(store.path)) is not None:
                    readers.add(uid)
                continue
            payload = entry.get("payload_attrs")
            if not isinstance(payload, list):
                return
            attrs = workspace_format._restore_workspace_manifest_attrs(
                payload,
                keys=frozenset(
                    {
                        "tool_cls_qualname",
                        "tool_state",
                        _persistence_constants.TOOL_INPUT_PROVENANCE_SPEC_ATTR,
                        _persistence_constants.TOOL_DATA_REFERENCES_ATTR,
                    }
                ),
            )
            tool_attrs = typing.cast("Mapping[str, typing.Any]", attrs)
            if (
                _persistence_constants.TOOL_INPUT_PROVENANCE_SPEC_ATTR in tool_attrs
                # On open, the first full save must check for duplicate figure
                # data. It leaves historical arrays embedded. A display edit
                # cannot change those arrays or their saved sources.
                or (
                    graph_version is None
                    and figure_source_storage.embedded_workspace_sources(tool_attrs)
                )
            ):
                return
            tool = node.tool_window
            if tool is not None and (definitions := tool._result_definitions()):
                # A released editor can still have embedded arrays to migrate.
                # Verify the saved references once, without loading any result.
                references = self._pending_workspace_tool_references(tool_attrs)
                graph = self._manager._operations.graph
                if references is None or uid not in graph:
                    return
                accepted = graph.entry(uid)
                outputs = dict(accepted.outputs)
                if accepted.preview_unavailable or any(
                    references.get(key) != {"kind": "graph_result"}
                    or (name is not None and name not in outputs)
                    for key, (name, _) in definitions.items()
                ):
                    return
        self._display_base = _DisplayBase(
            saved, self._owner_versions(), positions, readers
        )

    def _adopt_display_save(self, snapshot: _DisplaySave) -> None:
        if snapshot.committed is None:
            raise RuntimeError("Display save did not return a verified generation")
        self._manager._workspace_state.saved_manifest = snapshot.committed.manifest
        base = self._display_base
        if base is not None and base.saved is snapshot.base:
            base.saved = snapshot.committed

    def _display_save(self, fname: str | os.PathLike[str]) -> _DisplaySave | None:
        state = self._manager._workspace_state
        base = self._display_base
        store = self._controller._workspace_store
        if (
            base is None
            or base.saved.manifest is not state.saved_manifest
            or not state.display_only
            or state.extension_scripts.has_content
            or store is None
            or store.closed
            or store.path != state.path
            or pathlib.Path(fname) != state.path
            or base.owners != self._owner_versions()
        ):
            return None
        metadata = self._workspace_metadata_snapshot()
        layout = metadata["manager_layout"]
        display_layout = {
            key: layout[key] for key in workspace_format._MANAGER_DISPLAY_FIELDS
        }
        saved_layout = base.saved.manifest.get("manager_layout", {})
        if not display_layout.keys() <= saved_layout.keys():
            return None
        metadata["manager_layout"] = {
            **layout,
            **{key: saved_layout[key] for key in display_layout},
        }
        if any(
            value != base.saved.manifest.get(key) for key, value in metadata.items()
        ):
            return None
        windows = {}
        for uid in state.dirty_state:
            node = self._manager._tool_graph.nodes.get(uid)
            position = base.positions.get(uid)
            if node is None or node.imagetool is None or position is None:
                return None
            entry = base.saved.manifest["nodes"][position]
            if workspace_format._window_slot(entry) is None:
                return None
            attrs = workspace_format._restore_workspace_manifest_attrs(
                entry["payload_attrs"],
                keys=frozenset(
                    {"itool_state", "erlab_version", "itool_title", "manager_node_note"}
                ),
            )
            # First show can normalize cursor positions and older writer fields.
            if (
                attrs.get("erlab_version") != str(erlab.__version__)
                or attrs.get("itool_state")
                != json.dumps(node.slicer_area._slicer_state(include_filter=False))
                or attrs.get("itool_title") != node.name
                or attrs.get("manager_node_note", "") != node.note
            ):
                return None
            # First show can open a deferred reader. Replacing the data or its
            # backing already requires a full save.
            if (
                uid not in base.readers
                and self._workspace_reader_closer(node, str(store.path)) is not None
            ):
                base.readers.add(uid)
            windows[uid] = _qt_state.qt_window_state_json(node.imagetool)
        return _DisplaySave(state.dirty_generation, base.saved, windows, display_layout)

    def _workspace_save_snapshot(self, fname: str | os.PathLike[str]) -> _SaveRequest:
        self._controller._drain_workspace_deferred_events()
        if (display := self._display_save(fname)) is not None:
            return display
        self._controller._discard_unreachable_provenance_revisions()
        generation = self._manager._workspace_state.dirty_generation
        self._manager._workspace_state.saving_depth += 1
        try:
            return self._workspace_generation_save_snapshot(
                generation, fname=fname, defer_figure_repairs=True
            )
        finally:
            self._manager._workspace_state.saving_depth -= 1

    def _prepare_tool_payloads(
        self, previous: Mapping[str, Mapping[str, typing.Any]]
    ) -> tuple[dict[str, frozenset[str]], set[str]]:
        """Reuse a tool payload only if its references match the graph."""
        result_keys = {}
        rewrite = set(
            self._workspace_stale_reference_rewrite_uids(
                frozenset(self._manager._tool_graph.nodes)
            )
        )
        graph = self._manager._operations.graph
        for uid, node in self._manager._tool_graph.nodes.items():
            if node.is_imagetool:
                self._manager._operations.observe_source(node, capture_delayed=True)
                continue
            # Serializing an old tool can transfer its inputs to the graph.
            # Complete the transfer before taking the graph snapshot.
            if (
                node.pending_workspace_tool_payload is not None
                and uid not in graph
                and (
                    uid in rewrite
                    or uid in self._manager._workspace_state.dirty_data
                    or self._tool_payload_has_saved_input_provenance(
                        node, previous.get(uid)
                    )
                )
            ):
                self._materialize_saved_tool(node)
            tool = node.tool_window
            if tool is None or not graph.has_calculation(uid):
                continue
            references = node._workspace_tool_data_references
            # Released tools used an embedded scan or a Manager reference.
            # Every native tool now has a primary operand, even before a fit.
            if references.get(_persistence_constants.SAVED_TOOL_DATA_NAME) != {
                "kind": "graph_input"
            }:
                rewrite.add(uid)
            definitions = tool._result_definitions()
            if not definitions or not (outputs := graph.tool_result_revisions(uid)):
                continue
            if any(name not in outputs for name, _ in definitions.values()):
                raise ValueError("The workspace is missing a named tool result")
            result_keys[uid] = frozenset(definitions)
            if any(
                references.get(name) != {"kind": "graph_result"} for name in definitions
            ):
                rewrite.add(uid)
        return result_keys, rewrite

    def _workspace_generation_save_snapshot(
        self,
        generation: int,
        *,
        fname: str | os.PathLike[str],
        legacy_source_path: str | os.PathLike[str] | None = None,
        defer_figure_repairs: bool = False,
    ) -> _WorkspaceSaveSnapshot:
        """Capture one immutable generation without copying unchanged payloads."""
        source_store = self._controller._workspace_store
        explicit_legacy_source_path = (
            None
            if legacy_source_path is None
            else pathlib.Path(legacy_source_path).resolve()
        )
        current_manifest: dict[str, typing.Any] | None = None
        legacy_manifest: dict[str, typing.Any] | None = None
        legacy_schema_version: int | None = None
        state = self._manager._workspace_state
        if state.save_as_only and pathlib.Path(fname).resolve() == state.path:
            raise ValueError("Save the recovered workspace to a different file")
        metadata_path = explicit_legacy_source_path or state.path
        cached_metadata = (
            state.saved_manifest is not None
            and metadata_path == state.path
            and (
                source_store is None
                or (not source_store.closed and source_store.path == state.path)
            )
        )
        if cached_metadata:
            if workspace_format._workspace_schema_uses_immutable_generations(
                state.schema_version
            ):
                current_manifest = state.saved_manifest
            else:
                legacy_manifest = state.saved_manifest
                legacy_schema_version = state.schema_version
        elif source_store is not None and not source_store.closed:
            with contextlib.suppress(Exception):
                current_manifest = source_store.current_generation().manifest
        if (
            not cached_metadata
            and current_manifest is None
            and metadata_path is not None
        ):
            with contextlib.suppress(Exception):
                schema_version, manifest = workspace_arrays._read_workspace_metadata(
                    metadata_path
                )
                if workspace_format._workspace_schema_uses_immutable_generations(
                    schema_version
                ):
                    current_manifest = manifest
                else:
                    legacy_manifest = manifest
                    legacy_schema_version = schema_version

        previous_entries: dict[str, Mapping[str, typing.Any]] = {}
        if current_manifest is not None:
            for entry in workspace_format._iter_workspace_manifest_node_entries(
                current_manifest
            ):
                uid = entry.get("uid")
                if isinstance(uid, str):
                    previous_entries[uid] = entry
        legacy_payload_paths = {
            entry["uid"]: f"/{payload_path.strip('/')}"
            for entry, payload_path in (
                workspace_format._workspace_manifest_payload_entries(legacy_manifest)
            )
        }

        result_keys, stale_reference_uids = self._prepare_tool_payloads(
            previous_entries
        )
        script_snapshot = self._workspace_script_snapshot()
        graph = self._manager._operations.graph
        graph_version = graph.workspace_version
        manifest, revision_records, document = self._workspace_manifest(
            script_snapshot=script_snapshot
        )
        # Capture the same revisions before a pending window can open during
        # serialization. Write checkpoints before direct views so they can share
        # the saved arrays, then append window payloads.
        revisions = workspace_revisions.revision_object_writes(
            self._manager._provenance_revisions,
            revision_records,
            graph=graph,
        )
        saved_sources: dict[str, str] = {}
        object_writes = {
            item.object_id: item
            for item in sorted(
                revisions, key=lambda item: item.variables_from is not None
            )
        }
        _requirements, scripts, source_keys = script_snapshot
        base_entries = [
            dict(entry)
            for entry in workspace_format._iter_workspace_manifest_node_entries(
                manifest
            )
        ]
        dirty_data = (
            self._manager._workspace_state.dirty_data
            | self._manager._workspace_state.dirty_added
            | stale_reference_uids
        )
        legacy_link_blocked_uids = (
            self._manager._workspace_state.dirty_data | stale_reference_uids
        )
        if explicit_legacy_source_path is None:
            legacy_link_blocked_uids |= self._manager._workspace_state.dirty_added
        dirty_state = self._manager._workspace_state.dirty_state
        source_workspace_path = self._manager._workspace_state.path

        final_entries: list[dict[str, typing.Any]] = []
        serialized_datasets: list[xr.Dataset] = []
        serialized_dataset_ids: set[int] = set()
        dataset_source_paths: set[pathlib.Path] = set()
        legacy_payload_rewrite_uids: set[str] = set()
        extension_object_ids = set(
            workspace_store.WorkspaceStore.manifest_extension_object_ids(manifest)
        )
        repair_embedded_figure_data = False
        figure_repairs: dict[str, _WorkspaceFigureRepairRequest] = {}

        def _defer_figure_repair(
            uid: str,
            attrs: Mapping[str, typing.Any],
            *,
            payload: tuple[str | os.PathLike[str], str] | None = None,
            dataset: xr.Dataset | None = None,
        ) -> None:
            figure_repairs[uid] = _WorkspaceFigureRepairRequest(
                uid=uid,
                attrs=copy.deepcopy(dict(attrs)),
                sources=self._capture_figure_repair_sources(attrs, capture_data=False),
                payload=(
                    None if payload is None else (pathlib.Path(payload[0]), payload[1])
                ),
                dataset=dataset,
                cached=self._figure_repair_cache.get(uid),
            )

        def _serialize(uid: str) -> xr.Dataset | None:
            nonlocal repair_embedded_figure_data
            node = self._manager._tool_graph.nodes.get(uid)
            if node is None:
                return None
            constructor: dict[str, xr.Dataset] = {}
            self._serialize_workspace_node(
                constructor,
                node,
                self._workspace_node_path(uid),
                include_children=False,
                include_filter=False,
                graph_results=result_keys.get(uid, frozenset()),
            )
            dataset = constructor.get(self._workspace_payload_path(uid))
            if dataset is not None and not node.is_imagetool:
                if defer_figure_repairs:
                    if figure_source_storage.embedded_workspace_sources(dataset.attrs):
                        _defer_figure_repair(uid, dataset.attrs, dataset=dataset)
                else:
                    repaired = self._repair_workspace_figure_dataset(
                        node, dataset
                    ).dataset
                    if repaired is not None:
                        repair_embedded_figure_data = True
                        dataset = repaired
            return dataset

        for entry in base_entries:
            uid = str(entry["uid"])
            node = self._manager._tool_graph.nodes.get(uid)
            if node is None:
                continue
            kind = typing.cast("typing.Literal['imagetool', 'tool']", entry["kind"])
            saved = document.entries.get(uid)
            # Only graph-free exports need the editor callbacks.
            graph_updates = (
                kind == "imagetool" and saved is not None and saved.recipe is not None
            )
            previous = previous_entries.get(uid)
            previous_object_id = (
                previous.get("payload_object_id") if previous is not None else None
            )
            has_saved_input_provenance = kind == "tool" and (
                self._tool_payload_has_saved_input_provenance(node, previous)
            )
            if has_saved_input_provenance:
                legacy_payload_rewrite_uids.add(uid)
            can_reuse_object = (
                isinstance(previous_object_id, str)
                and bool(previous_object_id)
                and previous_object_id not in extension_object_ids
                and uid not in dirty_data
                and not has_saved_input_provenance
            )

            dataset: xr.Dataset | None = None
            # Only reused node attributes can cross into the new generation.
            # Its graph and revision records come from the current owners.
            attrs_payload = (
                copy.deepcopy(previous.get("payload_attrs"))
                if previous is not None
                else None
            )
            if (
                kind == "tool"
                and uid not in dirty_data
                and (
                    node.pending_workspace_tool_payload is not None
                    or uid not in dirty_state
                )
                and not has_saved_input_provenance
            ):
                saved_attrs = node.pending_workspace_payload_attrs
                if saved_attrs is not None and uid in dirty_state:
                    saved_attrs = self._pending_workspace_tool_attrs(node)
                if saved_attrs is None and attrs_payload is not None:
                    saved_attrs = workspace_format._restore_workspace_manifest_attrs(
                        attrs_payload
                    )
                pending = node.pending_workspace_tool_payload
                if (
                    pending is None
                    and previous is not None
                    and source_workspace_path is not None
                ):
                    pending = (source_workspace_path, str(previous["payload_path"]))
                if (
                    pending is not None
                    and saved_attrs is not None
                    and figure_source_storage.embedded_workspace_sources(
                        typing.cast("Mapping[str, typing.Any]", saved_attrs)
                    )
                ):
                    if defer_figure_repairs:
                        _defer_figure_repair(
                            uid,
                            typing.cast("Mapping[str, typing.Any]", saved_attrs),
                            payload=pending,
                        )
                    else:
                        dataset = self._repair_saved_workspace_figure_dataset(
                            node,
                            pending,
                            typing.cast("Mapping[str, typing.Any]", saved_attrs),
                        )
                    if dataset is not None:
                        repair_embedded_figure_data = True
                        dirty_data.add(uid)
                        can_reuse_object = False
                        serialized_datasets.append(dataset)
                        serialized_dataset_ids.add(id(dataset))
                        attrs_payload = workspace_format._workspace_manifest_attrs(
                            dataset.attrs
                        )
            needs_current_attrs = (
                attrs_payload is None
                or uid in dirty_state
                or uid in dirty_data
                or has_saved_input_provenance
                or (
                    current_manifest is not None
                    and current_manifest["schema_version"] < 8
                    and document.filtered_checkpoint_id(uid) is not None
                )
            )
            if needs_current_attrs and dataset is None:
                pending_attrs = (
                    self._pending_workspace_payload_attrs_for_save(node)
                    if uid not in self._manager._workspace_state.dirty_data
                    else None
                )
                if pending_attrs is not None:
                    attrs_payload = workspace_format._workspace_node_manifest_attrs(
                        pending_attrs,
                        graph_updates=graph_updates,
                    )
                else:
                    dataset = _serialize(uid)
                    if dataset is None:
                        if not can_reuse_object:
                            continue
                    else:
                        attrs_payload = workspace_format._workspace_node_manifest_attrs(
                            dataset.attrs,
                            graph_updates=graph_updates,
                        )
                        serialized_datasets.append(dataset)
                        serialized_dataset_ids.add(id(dataset))
            if attrs_payload is not None:
                if kind == "imagetool" and not needs_current_attrs:
                    attrs_payload = workspace_format._reused_imagetool_manifest_attrs(
                        attrs_payload,
                        node.persistence_provenance_spec,
                        graph_updates=graph_updates,
                    )
                entry["payload_attrs"] = attrs_payload

            if can_reuse_object and dataset is not None and kind == "tool":
                # An editor can switch between an embedded array and
                # a reference without changing the array values.
                tool_cls = erlab.interactive.utils.ToolWindow
                references = tool_cls._saved_tool_data_references(dataset)
                if references.keys() != node._workspace_tool_data_references.keys() or (
                    previous is not None
                    and "payload_variables" in previous
                    and set(previous["payload_variables"]) != dataset.data_vars.keys()
                ):
                    dirty_data.add(uid)
                    can_reuse_object = False
            if can_reuse_object:
                object_id = typing.cast("str", previous_object_id)
                previous_entry = typing.cast("Mapping[str, typing.Any]", previous)
                source_path = previous_entry.get("payload_path")
                if not isinstance(source_path, str):
                    source_path = workspace_store.WorkspaceStore.object_path(object_id)
                if source_workspace_path is not None and object_id not in object_writes:
                    object_writes[object_id] = workspace_storage._WorkspaceObjectWrite(
                        object_id,
                        source_file=str(source_workspace_path),
                        source_path=source_path,
                    )
                if dataset is not None:
                    request = figure_repairs.get(uid)
                    if request is None or request.dataset is not dataset:
                        dataset.close()
            else:
                object_id = f"node-{uuid.uuid4().hex}"
                pending_payload = node.pending_workspace_payload
                pending_kind = node.pending_workspace_payload_kind
                use_pending = (
                    dataset is None
                    and pending_payload is not None
                    and pending_kind == kind
                    and uid not in self._manager._workspace_state.dirty_data
                    and (
                        kind != "tool"
                        or (
                            not has_saved_input_provenance
                            and self._pending_workspace_tool_reference_status(node)[0]
                        )
                    )
                )
                if use_pending:
                    pending_file, pending_path = typing.cast(
                        "tuple[str | os.PathLike[str], str]", pending_payload
                    )
                    object_writes[object_id] = workspace_storage._WorkspaceObjectWrite(
                        object_id,
                        source_file=os.fsdecode(pending_file),
                        source_path=pending_path,
                    )
                else:
                    if dataset is None:
                        dataset = _serialize(uid)
                        if dataset is None:
                            continue
                        entry["payload_attrs"] = (
                            workspace_format._workspace_node_manifest_attrs(
                                dataset.attrs,
                                graph_updates=graph_updates,
                            )
                        )
                    if id(dataset) not in serialized_dataset_ids:
                        serialized_datasets.append(dataset)
                        serialized_dataset_ids.add(id(dataset))
                    if kind == "imagetool":
                        # Only the display table owns window state.
                        dataset.attrs.pop("itool_window_state", None)
                    object_writes[object_id] = workspace_storage._WorkspaceObjectWrite(
                        object_id,
                        dataset=dataset,
                    )
                    dataset_source_paths.update(
                        self._dataset_source_paths(dataset, node)
                    )

            if kind == "imagetool" and saved is not None:
                workspace_revisions.link_chunked_source(
                    node, saved.source, object_id, object_writes, saved_sources
                )

            entry["payload_object_id"] = object_id
            if kind == "tool":
                entry["payload_variables"] = (
                    previous["payload_variables"]
                    if can_reuse_object
                    and previous is not None
                    and "payload_variables" in previous
                    else workspace_storage._tool_payload_variables(
                        object_writes[object_id]
                    )
                )
            entry["payload_path"] = workspace_store.WorkspaceStore.object_path(
                object_id
            )
            final_entries.append(entry)

        manifest["nodes"] = final_entries
        object_writes = workspace_revisions.link_checkpoint_payloads(
            revision_records, object_writes, saved_sources
        )
        node_object_ids = {
            str(entry["payload_object_id"])
            for entry in final_entries
            if entry.get("payload_object_id")
        }
        saved_source_ids: frozenset[str] = frozenset()
        if current_manifest is not None and source_workspace_path is not None:
            if cached_metadata:
                saved_source_ids = state.saved_extension_object_ids
            else:
                with contextlib.suppress(OSError, KeyError):
                    saved_source_ids = workspace_storage._existing_workspace_object_ids(
                        source_workspace_path,
                        workspace_store.WorkspaceStore.manifest_extension_object_ids(
                            current_manifest
                        ),
                    )
        included_keys = source_keys | scripts.explicit_sources
        embedded_script_sources: list[tuple[str, str, bytes]] = []
        for key, (entry, source) in scripts.verified_sources.items():
            if key not in included_keys or entry.object_id not in extension_object_ids:
                continue
            # Verified extension IDs use a prefix that valid node IDs cannot use.
            if entry.object_id in node_object_ids:  # pragma: no cover
                logger.warning(
                    "Ignoring an extension object ID that conflicts with node data",
                    extra={"suppress_ui_alert": True},
                )
                continue
            object_writes.setdefault(
                entry.object_id,
                workspace_storage._WorkspaceObjectWrite(
                    entry.object_id,
                    blob=source,
                    blob_kind="extension-python-source-v1",
                ),
            )
            embedded_script_sources.append(
                (entry.script_name, entry.source_hash, source)
            )

        for object_id in extension_object_ids - object_writes.keys():
            if source_workspace_path is not None and object_id in saved_source_ids:
                object_writes.setdefault(
                    object_id,
                    workspace_storage._WorkspaceObjectWrite(
                        object_id,
                        source_file=str(source_workspace_path),
                        source_path=workspace_store.WorkspaceStore.object_path(
                            object_id
                        ),
                    ),
                )
        manifest["storage_model"] = "immutable-generations-v1"
        manifest.pop("transaction_protocol", None)
        preserved_groups: tuple[workspace_storage._WorkspaceGroupCopy, ...] = ()
        legacy_object_links: tuple[tuple[str, str], ...] = ()
        legacy_reader_rebindings: tuple[tuple[str, str], ...] = ()
        leased_legacy_group_paths: frozenset[str] = frozenset()
        target_path = pathlib.Path(fname)
        if target_path != state.path:
            target_path = target_path.resolve()
        source_store_path = (
            source_store.path
            if source_store is not None and not source_store.closed
            else None
        )
        target_is_source = (
            source_store_path is not None and target_path == source_store_path
        )
        in_place_legacy_source: pathlib.Path | None = None
        if target_is_source:
            in_place_legacy_source = source_store_path
        elif explicit_legacy_source_path == target_path:
            in_place_legacy_source = explicit_legacy_source_path
        legacy_link_candidates: list[tuple[str, str]] = []
        if source_store is not None and not source_store.closed:
            leased_legacy_group_paths = source_store.leased_legacy_group_paths
        safe_rebindings: list[tuple[str, str]] = []
        for entry in final_entries:
            uid = entry.get("uid")
            object_id = entry.get("payload_object_id")
            if not isinstance(uid, str) or not isinstance(object_id, str):
                continue
            legacy_path = legacy_payload_paths.get(uid)
            if legacy_path is None:
                node_path = entry.get("path")
                kind = entry.get("kind")
                if (
                    legacy_schema_version == 2
                    and kind == "tool"
                    and isinstance(node_path, str)
                ):
                    legacy_path = f"/{node_path.strip('/')}"
                else:
                    legacy_path = f"/{self._workspace_payload_path(uid).strip('/')}"
            if (
                current_manifest is None
                and in_place_legacy_source is not None
                and object_id in object_writes
                and uid not in legacy_link_blocked_uids
                and uid not in legacy_payload_rewrite_uids
            ):
                legacy_link_candidates.append((legacy_path, object_id))
            if uid not in dirty_data and legacy_path in leased_legacy_group_paths:
                safe_rebindings.append((legacy_path, object_id))
        legacy_reader_rebindings = tuple(sorted(safe_rebindings))
        # The writer checks candidate paths while it owns the file. Snapshot
        # capture must not open a cloud-backed document on the GUI thread.
        legacy_object_links = tuple(sorted(legacy_link_candidates))
        if source_store is not None and target_path != source_store.path:
            source_path = str(source_store.path)
            for object_id in source_store.leased_object_ids:
                object_writes.setdefault(
                    object_id,
                    workspace_storage._WorkspaceObjectWrite(
                        object_id,
                        source_file=source_path,
                        source_path=source_store.object_path(object_id),
                    ),
                )
            preserved_groups = tuple(
                workspace_storage._WorkspaceGroupCopy(
                    source_file=source_path,
                    source_path=group_path,
                    target_path=group_path,
                )
                for group_path in sorted(leased_legacy_group_paths)
            )
        retained_figure_repairs: list[_WorkspaceFigureRepairRequest] = []
        entries_by_uid = {str(entry["uid"]): entry for entry in final_entries}
        for uid, request in figure_repairs.items():
            if uid not in entries_by_uid:
                continue
            if request.payload is not None:
                dataset_source_paths.add(request.payload[0])
            planned_sources: dict[str, figure_repair._WorkspaceFigureSource] = {}
            for variable_name, source in request.sources.items():
                entry = entries_by_uid.get(source.node_uid)
                if entry is None:
                    continue
                # The window payload contains raw values. Compare a filtered
                # display against the exact checkpoint in this save.
                filtered = (
                    document.filtered_checkpoint_id(source.node_uid)
                    if source.data_role == "displayed"
                    else None
                )
                object_id = (
                    f"revision-{filtered}"
                    if filtered is not None
                    else str(entry.get("payload_object_id"))
                )
                item = object_writes.get(object_id)
                if item is None:
                    continue
                attrs = workspace_format._restore_workspace_manifest_attrs(
                    entry.get("payload_attrs", [])
                )
                token_key = (
                    "manager_node_source_snapshot_token"
                    if source.data_role == "source"
                    else "manager_node_snapshot_token"
                )
                source_paths = set(source.source_paths)
                pending = None
                if item.dataset is None:
                    if item.source_file is None or item.source_path is None:
                        continue
                    pending = (pathlib.Path(item.source_file), item.source_path)
                    source_paths.add(pending[0])
                planned_sources[variable_name] = replace(
                    source,
                    snapshot_token=str(attrs.get(token_key, source.snapshot_token)),
                    data=None,
                    dataset=item.dataset,
                    pending=pending,
                    is_checkpoint=filtered is not None,
                    attrs=attrs,
                    source_paths=frozenset(source_paths),
                )
            retained_figure_repairs.append(replace(request, sources=planned_sources))
            for source in planned_sources.values():
                dataset_source_paths.update(source.source_paths)
                if source.pending is not None:
                    dataset_source_paths.add(source.pending[0])
        snapshot = _WorkspaceSaveSnapshot(
            generation=generation,
            graph_version=graph_version,
            generation_plan=workspace_storage._WorkspaceGenerationPlan(
                manifest=manifest,
                objects=tuple(object_writes.values()),
                preserved_groups=preserved_groups,
                legacy_object_links=legacy_object_links,
                legacy_reader_rebindings=legacy_reader_rebindings,
            ),
            compression_mode=self._workspace_compression_mode(),
            repair_embedded_figure_data=repair_embedded_figure_data,
            trusted_lineage=(
                document_trust_has_trusted_lineage(
                    self._manager._workspace_state.code_trust
                )
            ),
            serialized_tool_data_references=(
                self._serialized_tool_data_references(serialized_datasets)
            ),
            embedded_script_sources=tuple(embedded_script_sources),
            dataset_source_paths=frozenset(dataset_source_paths),
            figure_repairs=tuple(retained_figure_repairs),
        )
        self._own_snapshot_sources(snapshot)
        return snapshot
