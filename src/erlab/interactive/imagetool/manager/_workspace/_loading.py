"""Load and restore ImageTool Manager workspace documents."""

from __future__ import annotations

import contextlib
import copy
import functools
import hashlib
import json
import logging
import os
import pathlib
import time
import traceback
import typing
import uuid

import xarray as xr
from qtpy import QtCore, QtWidgets

import erlab
import erlab.interactive._options.core
import erlab.interactive.imagetool.manager._workspace._arrays as workspace_arrays
import erlab.interactive.imagetool.manager._workspace._format as workspace_format
import erlab.interactive.imagetool.manager._workspace._pending as workspace_pending
import erlab.interactive.imagetool.manager._workspace._revisions as workspace_revisions
import erlab.interactive.imagetool.manager._workspace._storage as workspace_storage
import erlab.interactive.imagetool.manager._workspace._store as workspace_store
import erlab.interactive.imagetool.slicer
import erlab.interactive.imagetool.viewer_linking
from erlab._provenance._files import _deserialize_loader_kwargs, _file_path_stem
from erlab._provenance._migration import parse_legacy_history
from erlab._provenance._model import (
    ScriptInputDataRole,
    ToolProvenanceSpec,
    parse_tool_provenance_spec,
    require_live_source_spec,
)
from erlab._provenance._operations import ImageToolSelectionSourceBinding
from erlab.extensions._models import _script_name_key
from erlab.interactive import _persistence_constants, _qt_state
from erlab.interactive._code_trust import untrusted_document_trust
from erlab.interactive.imagetool import _serialization
from erlab.interactive.imagetool._mainwindow import ImageTool
from erlab.interactive.imagetool.manager._dialogs import (
    _ChooseFromDataTreeDialog,
    _ChooseFromWorkspaceManifestDialog,
)
from erlab.interactive.imagetool.manager._extensions._models import (
    _WorkspaceScriptRequirement,
)
from erlab.interactive.imagetool.manager._revisions import requires_legacy_replay_source
from erlab.interactive.imagetool.manager._widgets import (
    _WORKSPACE_REBIND_KEEP_CHUNKS,
    _strip_workspace_modified_placeholder,
)
from erlab.interactive.imagetool.manager._workspace._format import (
    _require_itws_workspace_path,
)
from erlab.interactive.imagetool.manager._workspace._migration import (
    recover_legacy_graph,
)
from erlab.interactive.imagetool.manager._workspace._state import _WorkspaceScriptState

if typing.TYPE_CHECKING:
    from collections.abc import (
        Callable,
        Collection,
        Hashable,
        Iterable,
        Iterator,
        Mapping,
    )

    import h5py

    from erlab._provenance._checkpoint import FileVersion
    from erlab._provenance._document import GraphDocument
    from erlab.interactive.imagetool.manager._mainwindow import ImageToolManager
    from erlab.interactive.imagetool.manager._revisions import _ProvenanceRevision
    from erlab.interactive.imagetool.manager._widgets import _WorkspaceDocumentAccess
    from erlab.interactive.imagetool.manager._workspace._controller import (
        _WorkspaceController,
    )
    from erlab.interactive.imagetool.manager._workspace._state import (
        _WorkspaceStateSnapshot,
    )
    from erlab.interactive.imagetool.manager._wrapper import (
        _ImageToolWrapper,
        _ManagedWindowNode,
    )
else:
    import lazy_loader as _lazy

    h5py = _lazy.load("h5py")

logger = logging.getLogger(__name__)
_WORKSPACE_LOAD_TIMING_ENV = "ERLAB_WORKSPACE_LOAD_TIMING"
_WORKSPACE_LOAD_SUFFIX_ERROR = "ImageTool workspace files must use the .itws extension"


def _deserialize_workspace_loader_kwargs(
    values: Mapping[str, Mapping[str, typing.Any]],
    *,
    scope: str,
) -> dict[str, dict[str, typing.Any]]:
    """Restore valid loader arguments while isolating malformed saved entries."""
    restored: dict[str, dict[str, typing.Any]] = {}
    for name, kwargs in values.items():
        try:
            restored[str(name)] = _deserialize_loader_kwargs(kwargs)
        except Exception:
            logger.warning(
                "Ignoring invalid saved %s loader arguments for %r",
                scope,
                name,
                exc_info=True,
            )
    return restored


class _WorkspaceLoadProfiler:
    def __init__(self, path: str | os.PathLike[str] | None) -> None:
        self._path = None if path is None else os.fspath(path)
        self._start = time.perf_counter()
        self._durations: dict[str, float] = {}

    @contextlib.contextmanager
    def stage(self, name: str) -> Iterator[None]:
        start = time.perf_counter()
        try:
            yield
        finally:
            self._durations[name] = self._durations.get(name, 0.0) + (
                time.perf_counter() - start
            )

    def log_summary(self) -> None:
        detailed = os.environ.get(_WORKSPACE_LOAD_TIMING_ENV) == "1"
        if not detailed and not logger.isEnabledFor(logging.DEBUG):
            return
        total = time.perf_counter() - self._start
        summary = ", ".join(
            f"{name}={duration:.3f}s"
            for name, duration in sorted(
                self._durations.items(), key=lambda item: item[1], reverse=True
            )
        )
        logger.debug(
            "Loaded workspace %s in %.3fs%s%s",
            self._path or "<memory>",
            total,
            ": " if summary else "",
            summary,
        )
        if detailed:
            for name, duration in self._durations.items():
                logger.debug("Workspace load stage %s: %.3fs", name, duration)


@contextlib.contextmanager
def _workspace_load_stage(
    profiler: _WorkspaceLoadProfiler | None, name: str
) -> Iterator[None]:
    if profiler is None:
        yield
    else:
        with profiler.stage(name):
            yield


class _WorkspaceReplaceBackup:
    __slots__ = (
        "backing_versions",
        "file_path",
        "metadata",
        "pending_images",
        "snapshot",
        "sources",
        "tree",
    )

    def __init__(
        self,
        snapshot: _WorkspaceStateSnapshot,
        *,
        sources: tuple[_WorkspaceDocumentAccess, ...],
        metadata: dict[str, typing.Any],
        file_path: pathlib.Path | None = None,
    ) -> None:
        self.snapshot = snapshot
        self.sources = sources
        self.metadata = metadata
        self.tree: xr.DataTree | None = None
        self.file_path = file_path
        self.pending_images: dict[str, tuple[pathlib.Path, str]] = {}
        self.backing_versions: dict[tuple[pathlib.Path, str], FileVersion] = {}

    def close(self) -> None:
        try:
            if self.tree is not None:
                self.tree.close()
        finally:
            for source in self.sources:
                source.release()


def _workspace_dataset_window_visible(
    ds: xr.Dataset, prefix: str, *, default: bool = True
) -> bool:
    state = _qt_state.parse_qt_window_state(ds.attrs.get(f"{prefix}_window_state"))
    if state is not None:
        return state.visible
    return bool(ds.attrs.get(f"{prefix}_visible", default))


def _workspace_payload_window_visible_h5py(
    fname: str | os.PathLike[str],
    payload_path: str,
    prefix: str,
    *,
    default: bool = True,
) -> bool | None:
    with workspace_arrays._open_workspace_h5_file_for_read(fname) as h5_file:
        obj = h5_file.get(payload_path.strip("/"))
        if not isinstance(obj, h5py.Group):
            return None
        state = _qt_state.parse_qt_window_state(obj.attrs.get(f"{prefix}_window_state"))
        if state is not None:
            return state.visible
        return bool(obj.attrs.get(f"{prefix}_visible", default))


def _workspace_payload_attrs_h5py(
    fname: str | os.PathLike[str],
    payload_path: str,
) -> dict[typing.Hashable, typing.Any] | None:
    with workspace_arrays._open_workspace_h5_file_for_read(fname) as h5_file:
        obj = h5_file.get(payload_path.strip("/"))
        if not isinstance(obj, h5py.Group):
            return None
        return workspace_arrays._h5py_attrs_to_dict(obj.attrs)


def _workspace_imagetool_history(
    attrs: Mapping[typing.Any, typing.Any], *, has_graph: bool
) -> ToolProvenanceSpec | None:
    manager_key = _persistence_constants.MANAGER_PROVENANCE_SPEC_ATTR
    image_key = _persistence_constants.ITOOL_PROVENANCE_SPEC_ATTR
    if has_graph:
        if manager_key in attrs:
            raise ValueError("Conflicting ImageTool history in workspace")
        raw = attrs.get(image_key)
        return None if raw is None else parse_tool_provenance_spec(json.loads(raw))

    # Released files can have two different histories. The Manager copy
    # takes precedence. Approval inspects both in the original manifest.
    for key in (manager_key, image_key):
        raw = attrs.get(key)
        if raw is None:
            continue
        try:
            spec = parse_legacy_history(json.loads(raw))
        except Exception:
            logger.warning(
                "Ignoring invalid %s for node %s",
                key,
                attrs.get("manager_node_uid"),
                exc_info=True,
            )
            continue
        if spec is not None:
            return spec
    return None


def _workspace_provenance_file_stems(
    spec: ToolProvenanceSpec | None,
) -> tuple[str, ...]:
    stems: list[str] = []

    def collect(
        current: ToolProvenanceSpec | None,
    ) -> None:
        if current is None:
            return
        if current.file_load_source is not None:
            stem = _file_path_stem(current.file_load_source.path)
            if stem not in stems:
                stems.append(stem)
        for script_input in current.replay_inputs:
            collect(script_input.parsed_provenance_spec())

    collect(spec)
    return tuple(stems)


def _workspace_compact_file_suffix(stems: tuple[str, ...]) -> str:
    if not stems:
        return ""
    if len(stems) <= 2:
        return f" ({', '.join(stems)})"
    return f" ({', '.join(stems[:2])}, +{len(stems) - 2})"


def _legacy_saved_title_data_name(
    ds: xr.Dataset,
    provenance_spec: ToolProvenanceSpec | None,
) -> str | None:
    title = _strip_workspace_modified_placeholder(str(ds.attrs.get("itool_title", "")))
    if ": " in title:
        prefix, rest = title.split(": ", maxsplit=1)
        if prefix.isdigit():
            title = rest
    saved_name = str(ds.attrs.get("itool_name", ""))
    stems = _workspace_provenance_file_stems(provenance_spec)
    if not saved_name and not stems:
        return None
    compact_suffix = _workspace_compact_file_suffix(stems)
    if compact_suffix and title.endswith(compact_suffix):
        title = title[: -len(compact_suffix)]
    if not title or title == saved_name:
        return None

    for stem in stems:
        if (saved_name and title == f"{saved_name} ({stem})") or (
            not saved_name and title == stem
        ):
            return None
        if saved_name and saved_name == stem and title == f"{stem} ({stem})":
            return None
    return title


class _WorkspaceLoader:
    """Load and materialize workspace payloads for one manager."""

    def __init__(
        self, manager: ImageToolManager, controller: _WorkspaceController
    ) -> None:
        self._manager = manager
        self._controller = controller
        self.pending = workspace_pending._PendingWorkspacePayloads(self, controller)
        self._missing_workspace_colormaps: list[tuple[str, str]] = []
        self._skipped_workspace_nodes: list[tuple[str, str, str, Exception]] = []
        self._revision_load_roots: set[str] | None = None
        self._incoming_graph: GraphDocument | None = None
        self._incoming_reports: dict[str, xr.Dataset | Callable[[], xr.Dataset]] = {}
        self._incoming_histories: dict[str, _ProvenanceRevision] = {}

    def _record_missing_workspace_colormap(
        self, cmap: str, node_path: str | None
    ) -> None:
        node_label = node_path if node_path is not None else "unknown workspace node"
        record = (node_label, cmap)
        if record not in self._missing_workspace_colormaps:
            self._missing_workspace_colormaps.append(record)

    def _prepare_workspace_imagetool_state(
        self, ds: xr.Dataset, node_path: str | None
    ) -> xr.Dataset:
        state_payload = ds.attrs.get("itool_state")
        if not isinstance(state_payload, (str, bytes)):
            return ds
        try:
            state = json.loads(state_payload)
        except ValueError:
            return ds
        if not isinstance(state, dict):
            return ds
        if (
            self._incoming_graph is not None
            and workspace_format._FILTER_FIELDS.intersection(state)
        ):
            raise ValueError("Conflicting ImageTool filter settings in workspace")
        color_state = state.get("color")
        if not isinstance(color_state, dict):
            return ds
        cmap = color_state.get("cmap")
        if not isinstance(cmap, str):
            return ds
        try:
            erlab.interactive.colors.pg_colormap_from_name(cmap)
        except RuntimeError:
            color_state = dict(color_state)
            color_state.pop("cmap", None)
            state = dict(state)
            state["color"] = color_state
            ds = ds.copy(deep=False)
            ds.attrs["itool_state"] = json.dumps(state)
            self._record_missing_workspace_colormap(cmap, node_path)
        return ds

    @classmethod
    def _read_workspace_imagetool_payload_dataset(
        cls,
        workspace_path: str | os.PathLike[str],
        payload_path: str,
        *,
        load_data: bool,
        image_backup: workspace_arrays._WorkspaceImageBackupCache | None = None,
    ) -> xr.Dataset:
        if not load_data:
            opened = workspace_arrays.open_workspace_dataset(
                workspace_path, payload_path, chunks={}
            )
            try:
                return workspace_format._restore_workspace_dataset_attrs(
                    opened.copy(deep=False)
                )
            finally:
                opened.close()

        return workspace_arrays.load_workspace_dataset(
            workspace_path,
            payload_path,
            data_name=_persistence_constants.ITOOL_DATA_NAME,
            image_backup=image_backup,
        )

    @staticmethod
    def _read_workspace_tool_payload_dataset(
        workspace_path: str | os.PathLike[str],
        payload_path: str,
    ) -> xr.Dataset:
        return workspace_arrays.load_workspace_dataset(
            workspace_path,
            payload_path,
            data_name=_persistence_constants.SAVED_TOOL_DATA_NAME,
        )

    @staticmethod
    def _close_workspace_reference_datasets(
        datasets: Mapping[tuple[pathlib.Path, str], xr.Dataset],
    ) -> None:
        for dataset in tuple(datasets.values()):
            with contextlib.suppress(Exception):
                dataset.close()

    def _workspace_imagetool_reference_dataset(
        self,
        node: _ImageToolWrapper | _ManagedWindowNode,
        *,
        owner_node: _ImageToolWrapper | _ManagedWindowNode | None = None,
        reference_datasets: dict[tuple[pathlib.Path, str], xr.Dataset] | None = None,
    ) -> xr.Dataset:
        pending = node.pending_workspace_memory_payload
        if pending is None:
            raise ValueError("Node has no pending ImageTool workspace payload")
        workspace_path, payload_path = pending
        return self._workspace_imagetool_reference_dataset_at(
            workspace_path,
            payload_path,
            owner_node=owner_node,
            reference_datasets=reference_datasets,
        )

    def _workspace_imagetool_reference_dataset_at(
        self,
        workspace_path: str | os.PathLike[str],
        payload_path: str,
        *,
        owner_node: _ImageToolWrapper | _ManagedWindowNode | None = None,
        reference_datasets: dict[tuple[pathlib.Path, str], xr.Dataset] | None = None,
    ) -> xr.Dataset:
        normalized = workspace_arrays._normalized_file_path(workspace_path)
        key = (
            pathlib.Path(
                os.fsdecode(workspace_path) if normalized is None else normalized
            ),
            payload_path.strip("/"),
        )

        def _open() -> xr.Dataset:
            return workspace_arrays.open_workspace_dataset(
                workspace_path, payload_path, chunks={}
            )

        if reference_datasets is not None:
            try:
                return reference_datasets[key]
            except KeyError:
                dataset = _open()
                reference_datasets[key] = dataset
                return dataset
        if owner_node is not None:
            return owner_node._workspace_reference_dataset(key, _open)
        raise RuntimeError("Pending workspace reference data requires an owner")

    def _saved_workspace_reference_source_data_for_uid(
        self,
        node_uid: str,
        *,
        snapshot_token: str | None,
        data_role: ScriptInputDataRole,
        owner_node: _ImageToolWrapper | _ManagedWindowNode | None,
        reference_datasets: dict[tuple[pathlib.Path, str], xr.Dataset] | None,
        workspace_path: str | os.PathLike[str],
    ) -> xr.DataArray | None:
        """Read the referenced snapshot in the file that owns the saved tool."""
        manifest = self._workspace_manifest_for_path(workspace_path)
        payload = workspace_format._find_workspace_payload(manifest, node_uid)
        if payload is None:
            return None
        entry, payload_path = payload
        if entry["kind"] != "imagetool":
            return None

        def dataset(path: str) -> xr.Dataset:
            return self._workspace_imagetool_reference_dataset_at(
                workspace_path,
                path,
                owner_node=owner_node,
                reference_datasets=reference_datasets,
            )

        # A later save can keep the immutable array but change its metadata.
        attrs = (
            workspace_format._restore_workspace_manifest_attrs(entry["payload_attrs"])
            if "payload_attrs" in entry
            else workspace_format._restore_workspace_serialized_attrs(
                dataset(payload_path).attrs
            )
        )
        saved_uid = workspace_format._decode_workspace_attr_text(
            attrs.get("manager_node_uid")
        )
        saved_kind = workspace_format._decode_workspace_attr_text(
            attrs.get("manager_node_kind")
        )
        if saved_uid != node_uid or saved_kind != "imagetool":
            return None
        saved_token = workspace_format._decode_workspace_attr_text(
            attrs.get("manager_node_snapshot_token")
            if data_role == "displayed"
            else attrs.get("manager_node_source_snapshot_token")
        )
        if snapshot_token is not None and saved_token != snapshot_token:
            return None
        if data_role == "displayed" and manifest is not None:
            document = workspace_format._workspace_operation_graph(manifest)
            if (
                document is not None
                and (key := document.filtered_checkpoint_id(node_uid)) is not None
            ):
                checkpoint = dataset(
                    workspace_store.WorkspaceStore.object_path(f"revision-{key}")
                )
                return workspace_revisions.revision_checkpoint_data(
                    workspace_format._restore_workspace_dataset_attrs(checkpoint)
                )
        saved_name = workspace_format._decode_workspace_attr_text(
            attrs.get("itool_name")
        )
        return self.pending._workspace_imagetool_source_data_from_payload(
            dataset(payload_path),
            attrs=attrs,
            data_role=data_role,
            name=saved_name or None,
            source_input_ndim=typing.cast(
                "int | None", attrs.get("manager_node_source_input_ndim")
            ),
        )

    def _workspace_tool_reference_source_data(
        self,
        target: int | str,
        *,
        data_role: ScriptInputDataRole = "displayed",
        owner_node: _ImageToolWrapper | _ManagedWindowNode | None = None,
        reference_datasets: dict[tuple[pathlib.Path, str], xr.Dataset] | None = None,
    ) -> xr.DataArray:
        node = self._manager._node_for_target(target)
        if node.pending_workspace_memory_payload is not None:
            if data_role == "displayed":
                graph = self._manager._operations.graph
                key = graph.filtered_checkpoint_id(node.uid)
                if key is not None:
                    return node._finalize_script_input_data(graph.data(key))
            return self.pending._pending_workspace_lazy_source_data(
                node,
                data_role=data_role,
                owner_node=owner_node,
                reference_datasets=reference_datasets,
            )
        return node.data_for_role(data_role)

    def _workspace_tool_array(
        self,
        ds: xr.Dataset,
        owner: _ImageToolWrapper | _ManagedWindowNode | None,
        *,
        output_id: str | None = None,
        slot: str | None = None,
    ) -> xr.DataArray | None:
        """Read the editor's accepted operand or result without following a window."""
        # A visible editor can open before the incoming graph is installed.
        # A pending editor uses the IDs of the already imported branch.
        graph = self._manager._operations.graph
        uid = self._workspace_saved_uid_from_dataset(ds) if owner is None else owner.uid
        if uid is None:
            return None
        incoming = None
        if owner is None:
            if self._incoming_graph is None:
                return None
            incoming = self._incoming_graph.entries.get(uid)
            if incoming is None:
                return None

        operand = None
        if slot is not None:
            inputs = (
                graph.tracked_inputs(uid)
                if incoming is None
                else incoming.tracked_inputs
            )
            operand = _serialization.tool_input_slots(inputs).get(slot)
            if operand is None:
                return None
            if incoming is None:
                return graph.read_operand(operand)
            key = operand.revision_id
        elif incoming is None:
            current = graph.tool_result_revisions(uid).get(output_id)
            return graph.data(current) if current is not None else None
        elif incoming.preview_unavailable:
            return None
        elif output_id is None:
            key = incoming.displayed
        else:
            if output_id not in incoming.outputs:
                return None
            key = incoming.outputs[output_id]

        store = self._manager._provenance_revisions
        if (
            self._revision_load_roots is None
            or key not in self._revision_load_roots
            or not store.has_data(key)
        ):
            return None
        if operand is not None:
            return graph.read_operand(operand, store._captured_data(key))
        return store.resolve_data(key)

    def _workspace_tool_restore_references(
        self,
        ds: xr.Dataset,
        *,
        parent_target: int | str | None,
        saved_parent_uid: str | None = None,
        loaded_targets_by_uid: Mapping[str, int | str] | None = None,
        owner_node: _ImageToolWrapper | _ManagedWindowNode | None = None,
        reference_datasets: dict[tuple[pathlib.Path, str], xr.Dataset] | None = None,
        resolver_error_types: tuple[type[Exception], ...] = (KeyError, ValueError),
        log_resolver_errors: bool = False,
    ) -> tuple[
        xr.DataArray | None,
        Callable[[Mapping[str, typing.Any]], xr.DataArray | None],
    ]:
        reference_cache: dict[tuple[int | str, ScriptInputDataRole], xr.DataArray] = {}

        def _source_data_for_target(
            target: int | str,
            data_role: ScriptInputDataRole = "displayed",
            saved_uid: str | None = None,
        ) -> xr.DataArray:
            cache_key = (target, data_role)
            if cache_key in reference_cache:
                return reference_cache[cache_key]
            # A visible tool can open before its hidden parent is bound.
            if (
                self._incoming_graph is not None
                and data_role == "displayed"
                and saved_uid is not None
                and (key := self._incoming_graph.filtered_checkpoint_id(saved_uid))
                is not None
            ):
                data = self._manager._provenance_revisions.resolve_data(key)
            else:
                data = self._workspace_tool_reference_source_data(
                    target,
                    data_role=data_role,
                    owner_node=owner_node,
                    reference_datasets=reference_datasets,
                )
            reference_cache[cache_key] = data
            return data

        tool_cls = erlab.interactive.utils.ToolWindow
        tool_data_references = tool_cls._saved_tool_data_references(ds)
        source_parent_data: xr.DataArray | None = None
        if parent_target is not None and (
            any(
                reference.get("kind") == "parent_source"
                for reference in tool_data_references.values()
            )
            or _persistence_constants.TOOL_SOURCE_BINDING_ATTR in ds.attrs
        ):
            if self._incoming_graph is not None and (
                saved_parent_uid is None
                or loaded_targets_by_uid is None
                or loaded_targets_by_uid.get(saved_parent_uid) != parent_target
            ):
                raise ValueError("Workspace tool has an inconsistent parent")
            source_parent_data = _source_data_for_target(
                parent_target, saved_uid=saved_parent_uid
            )

        def _tool_data_reference_resolver(
            payload: Mapping[str, typing.Any],
        ) -> xr.DataArray | None:
            if payload.get("kind") == "graph_result":
                return self._workspace_tool_array(
                    ds, owner_node, output_id=payload["output_id"]
                )
            if payload.get("kind") == "graph_input":
                return self._workspace_tool_array(ds, owner_node, slot=payload["slot"])
            node_uid = payload.get("node_uid")
            if not isinstance(node_uid, str) or not node_uid:
                return None
            data_role = payload.get("data_role", "displayed")
            if data_role not in {"source", "displayed"}:
                return None
            role = typing.cast("ScriptInputDataRole", data_role)
            token = payload.get("node_snapshot_token")
            if token is not None and (not isinstance(token, str) or not token):
                return None
            try:
                target: int | str = node_uid
                if loaded_targets_by_uid is None:
                    source = self._manager._tool_graph.nodes.get(node_uid)
                else:
                    # A window already in the Manager can have the same ID.
                    if node_uid not in loaded_targets_by_uid:
                        return None
                    target = loaded_targets_by_uid[node_uid]
                    source = self._manager._node_for_target(target)
                if source is not None and (
                    token is None or token == source.snapshot_token_for_role(role)
                ):
                    return _source_data_for_target(target, role, node_uid)

                # Never substitute an edited scan for the recorded spectrum.
                if owner_node is None:
                    return None
                pending = owner_node.pending_workspace_tool_payload
                if pending is not None:
                    workspace_path = pending[0]
                    if saved_uids := owner_node.pending_workspace_source_uids:
                        node_uid = saved_uids.get(node_uid, node_uid)
                else:
                    associated = self._manager._workspace_state.path
                    if source is None or associated is None:
                        return None
                    workspace_path = associated
                return self._saved_workspace_reference_source_data_for_uid(
                    node_uid,
                    snapshot_token=token,
                    data_role=role,
                    owner_node=owner_node,
                    reference_datasets=reference_datasets,
                    workspace_path=workspace_path,
                )
            except resolver_error_types:
                if log_resolver_errors:
                    logger.debug(
                        "Could not resolve saved ToolWindow reference %s",
                        node_uid,
                        exc_info=True,
                    )
                return None

        return source_parent_data, _tool_data_reference_resolver

    @classmethod
    def _workspace_tool_display_name_from_attrs(
        cls, attrs: Mapping[str, typing.Any]
    ) -> str:
        for key in ("tool_display_name", "tool_title"):
            value = workspace_format._decode_workspace_attr_text(attrs.get(key))
            if value:
                value = _strip_workspace_modified_placeholder(value).strip()
                if value:
                    return value
        qualname = workspace_format._decode_workspace_attr_text(
            attrs.get("tool_cls_qualname")
        )
        if qualname:
            qualname = qualname.rsplit(":", maxsplit=1)[-1]
            return qualname.rsplit(".", maxsplit=1)[-1]
        return "ToolWindow"

    @classmethod
    def _workspace_tool_source_state_from_attrs(
        cls, attrs: Mapping[str, typing.Any]
    ) -> _ManagedWindowNode._source_state_type:
        source_state = workspace_format._decode_workspace_attr_text(
            attrs.get(_persistence_constants.TOOL_SOURCE_STATE_ATTR)
        )
        return erlab.interactive.utils._normalize_tool_source_state(source_state)

    def _workspace_tool_dataset_with_canonical_inputs(
        self,
        ds: xr.Dataset,
        *,
        parent_target: int | str | None,
    ) -> xr.Dataset:
        """Normalize saved ToolWindow inputs with the loaded revision store."""
        inputs_attr = _persistence_constants.TOOL_SCRIPT_INPUTS_ATTR
        tool_cls = erlab.interactive.utils.ToolWindow
        if inputs_attr in ds.attrs:
            script_inputs, primary_input = tool_cls._saved_script_input_metadata(
                ds.attrs
            )
            normalized = tuple(
                self._manager._provenance_revisions.normalize_input(item)
                for item in script_inputs
            )
            if normalized == script_inputs:
                return ds
            migrated = ds.copy(deep=False)
            migrated.attrs = dict(ds.attrs)
            migrated.attrs.update(
                tool_cls._saved_script_input_attrs(normalized, primary_input)
            )
            return migrated
        if parent_target is None:
            return ds

        legacy_attrs = (
            _persistence_constants.TOOL_SOURCE_SPEC_ATTR,
            _persistence_constants.TOOL_SOURCE_BINDING_ATTR,
            _persistence_constants.TOOL_INPUT_PROVENANCE_SPEC_ATTR,
        )
        if not any(key in ds.attrs for key in legacy_attrs):
            return ds

        try:
            script_inputs, primary_input = tool_cls._saved_script_input_metadata(
                ds.attrs
            )
            primary_index = tuple(item.name for item in script_inputs).index(
                primary_input
            )
            primary_script_input = script_inputs[primary_index]
            source_spec = primary_script_input.parsed_source_spec()
        except Exception:
            logger.warning("Ignoring invalid saved ToolWindow input", exc_info=True)
            return ds

        parent_node = self._manager._node_for_target(parent_target)
        bound_input = self._manager._lineage_controller._script_input_for_node(
            parent_node,
            name=primary_input,
            source_spec=source_spec,
            fallback_provenance_spec=primary_script_input.provenance_spec,
            data_role="displayed",
        )
        updated_inputs = list(script_inputs)
        updated_inputs[primary_index] = bound_input
        migrated = ds.copy(deep=False)
        migrated.attrs = dict(ds.attrs)
        migrated.attrs.update(
            tool_cls._saved_script_input_attrs(updated_inputs, primary_input)
        )
        if source_spec is not None:
            migrated.attrs.pop(_persistence_constants.TOOL_SOURCE_BINDING_ATTR, None)
        return migrated

    def _root_workspace_imagetool_kwargs(
        self, ds: xr.Dataset, kwargs: dict[str, typing.Any]
    ) -> dict[str, typing.Any]:
        root_kwargs = dict(kwargs)
        root_kwargs.pop("output_id", None)
        root_kwargs["source_input_ndim"] = typing.cast(
            "int | None",
            ds.attrs.get("manager_node_source_input_ndim"),
        )
        watched_varname = ds.attrs.get("manager_node_watched_varname")
        watched_uid = ds.attrs.get("manager_node_watched_uid")
        if watched_varname is not None and watched_uid is not None:
            root_kwargs["watched_var"] = (str(watched_varname), str(watched_uid))
            root_kwargs["watched_workspace_link_id"] = (
                None
                if ds.attrs.get("manager_node_watched_workspace_link_id") is None
                else str(ds.attrs["manager_node_watched_workspace_link_id"])
            )
            root_kwargs["watched_source_label"] = (
                None
                if ds.attrs.get("manager_node_watched_source_label") is None
                else str(ds.attrs["manager_node_watched_source_label"])
            )
            root_kwargs["watched_source_uid"] = (
                None
                if ds.attrs.get("manager_node_watched_source_uid") is None
                else str(ds.attrs["manager_node_watched_source_uid"])
            )
            # Loaded watched rows stay watched, but are disconnected until
            # a notebook explicitly reconnects them.
            root_kwargs["watched_connected"] = False
        return root_kwargs

    def _show_missing_workspace_colormap_warning(self) -> None:
        if not self._missing_workspace_colormaps:
            return
        affected = "\n".join(
            f"- {node_label}: {cmap}"
            for node_label, cmap in self._missing_workspace_colormaps
        )
        dialog = erlab.interactive.utils.MessageDialog(
            self._manager,
            title="Unavailable Colormap",
            text="Some saved colormaps are unavailable.",
            informative_text=(
                "ImageTool Manager used the default colormap for these windows:\n"
                f"{affected}"
            ),
            buttons=QtWidgets.QDialogButtonBox.StandardButton.Ok,
            icon_pixmap=QtWidgets.QStyle.StandardPixmap.SP_MessageBoxWarning,
        )
        dialog.exec()

    def _record_skipped_workspace_node(
        self, node_path: str | None, exc: Exception
    ) -> None:
        node_label = node_path if node_path is not None else "unknown workspace node"
        exc_summary = f"{type(exc).__name__}: {exc}"
        exc_text = "".join(
            traceback.format_exception(type(exc), exc, exc.__traceback__)
        )
        logger.warning(
            "Skipping workspace node %s during workspace load",
            node_label,
            exc_info=(type(exc), exc, exc.__traceback__),
            extra={"suppress_ui_alert": True},
        )
        self._skipped_workspace_nodes.append((node_label, exc_summary, exc_text, exc))

    def _raise_no_workspace_windows_loaded(self) -> typing.NoReturn:
        skipped_nodes = self._skipped_workspace_nodes
        details = "\n".join(
            f"- {node_label}: {exc_summary}"
            for node_label, exc_summary, _exc_text, _exc in skipped_nodes
        )
        exc = ValueError(f"No workspace windows could be loaded:\n{details}")
        if skipped_nodes:
            raise exc from skipped_nodes[0][3]
        raise exc

    def _show_skipped_workspace_node_warning(self) -> None:
        if not self._skipped_workspace_nodes:
            return
        skipped_nodes = self._skipped_workspace_nodes
        affected = "\n".join(
            f"- {node_label}: {exc_summary}"
            for node_label, exc_summary, _exc_text, _exc in skipped_nodes
        )
        tracebacks = "\n\n".join(
            f"Workspace node {node_label}\n{exc_text}"
            for node_label, _exc_summary, exc_text, _exc in skipped_nodes
        )
        dialog = erlab.interactive.utils.MessageDialog(
            self._manager,
            title="Workspace Partially Loaded",
            text="Some workspace windows could not be loaded.",
            informative_text=(
                f"The rest of the workspace was loaded. Skipped nodes:\n{affected}"
            ),
            detailed_text=erlab.interactive.utils._format_traceback(tracebacks),
            buttons=QtWidgets.QDialogButtonBox.StandardButton.Ok,
            icon_pixmap=QtWidgets.QStyle.StandardPixmap.SP_MessageBoxWarning,
        )
        dialog.exec()

    def _finish_workspace_file_load(self, loaded: bool) -> bool:
        if loaded:
            self._controller._prepare_workspace_provenance()
            self._show_missing_workspace_colormap_warning()
            self._show_skipped_workspace_node_warning()
        return loaded

    def _workspace_file_can_restore_replace_backup(self, path: pathlib.Path) -> bool:
        try:
            _, generation = workspace_arrays._read_workspace_header(path)
        except Exception:
            logger.debug(
                "Cannot use workspace file rollback backup for %s",
                path,
                exc_info=True,
            )
            return False
        return generation is not None

    def _workspace_replace_backup_for_load(
        self,
        incoming_path: str | os.PathLike[str] | None,
    ) -> _WorkspaceReplaceBackup:
        snapshot = self._controller._workspace_state_snapshot()
        metadata = self._controller.saving._workspace_metadata_snapshot()
        current_path = self._manager._workspace_state.path
        sources = tuple(
            self._controller._workspace_document_access(path)
            for path in tuple(self._controller._workspace_sources)
        )
        incoming_resolved = (
            None if incoming_path is None else pathlib.Path(incoming_path).resolve()
        )
        if (
            current_path is not None
            and incoming_resolved is not None
            and current_path != incoming_resolved
            and not self._manager.is_workspace_modified
            and current_path.exists()
            and self._workspace_file_can_restore_replace_backup(current_path)
        ):
            return _WorkspaceReplaceBackup(
                snapshot,
                sources=sources,
                metadata=metadata,
                file_path=current_path,
            )
        backup = _WorkspaceReplaceBackup(snapshot, sources=sources, metadata=metadata)
        saving = self._controller.saving
        datasets: dict[tuple[pathlib.Path, str], xr.Dataset] = {}
        image_backup = workspace_arrays._WorkspaceImageBackupCache()

        def capture_pending_image(
            node: _ManagedWindowNode, node_path: str
        ) -> xr.Dataset | None:
            payload = node.pending_workspace_memory_payload
            if payload is None or node.imagetool is not None:
                return None
            if payload not in datasets:
                # Keep an independent fallback if the original document disappears.
                datasets[payload] = self._read_workspace_imagetool_payload_dataset(
                    *payload, load_data=True, image_backup=image_backup
                )
            ds = datasets[payload].copy(deep=False)
            ds.attrs = saving._pending_workspace_imagetool_attrs(
                node, stored_attrs=ds.attrs
            )
            backup.pending_images[node_path] = payload
            return ds

        try:
            backup.tree = saving._to_datatree(
                capture_pending_image=capture_pending_image
            )
            backup.backing_versions = image_backup.backing_versions
        except Exception:
            backup.close()
            raise
        return backup

    @contextlib.contextmanager
    def _workspace_node_load(
        self,
        *,
        replace: bool,
        workspace_path: str | os.PathLike[str] | None,
        manifest: Mapping[str, typing.Any] | None,
        profiler: _WorkspaceLoadProfiler,
        incoming_extension_state: _WorkspaceScriptState | None = None,
        selected_paths: Collection[str] | None = None,
    ) -> Iterator[dict[str, str]]:
        """Commit workspace nodes and their checkpoint sources together."""
        incoming_graph = (
            None
            if manifest is None
            else workspace_format._workspace_operation_graph(manifest)
        )
        previous_graph = self._incoming_graph
        previous_reports = self._incoming_reports
        previous_operations = self._manager._operations
        revisions = previous_operations.revisions
        previous_revision_ids = frozenset() if replace else revisions.revision_ids
        incoming_revisions = revisions.stage() if replace else revisions
        previous_histories = self._incoming_histories
        histories = {}
        if manifest is not None and workspace_path is not None:
            histories = workspace_revisions.restore_revision_store(
                incoming_revisions,
                manifest,
                workspace_path,
                document=incoming_graph,
                source_access=self._controller._workspace_document_access,
            )
        backup = None
        if replace:
            with profiler.stage("rollback backup"):
                backup = self._workspace_replace_backup_for_load(workspace_path)
        graph = self._manager._tool_graph
        previous_bindings = (
            {
                uid: node.snapshot_revision_bindings()
                for uid, node in graph.nodes.items()
            }
            if replace
            else {}
        )
        existing_uids = set() if replace else set(graph.nodes)
        previous_scripts = self._manager._workspace_state.extension_scripts.copy()
        previous_roots = self._revision_load_roots
        incoming_ids = (
            ()
            if manifest is None
            else (
                entry["revision_id"]
                for entry in manifest.get("provenance_revisions", ())
            )
        )
        transaction = (
            previous_operations.replace_workspace(incoming_revisions)
            if replace
            else contextlib.nullcontext()
        )
        try:
            with transaction:
                try:
                    with incoming_revisions.retain(incoming_ids) as roots:
                        self._incoming_graph = incoming_graph
                        self._incoming_reports = {}
                        self._incoming_histories = histories
                        self._revision_load_roots = roots
                        if replace:
                            with (
                                self._controller._workspace_load_context(),
                                profiler.stage("ui catch-up"),
                            ):
                                self._manager._workspace_state.advance_document_identity()
                                self._manager.remove_all_tools()
                                self._controller._drain_workspace_restore_events()
                            manifest_link_id = (
                                None
                                if manifest is None
                                else manifest.get("workspace_link_id")
                            )
                            self._manager._workspace_state.link_id = (
                                str(manifest_link_id)
                                if manifest_link_id
                                else uuid.uuid4().hex
                            )
                        reserved = self._reserve_workspace_uids(
                            manifest,
                            incoming_extension_state,
                            selected_paths=selected_paths,
                        )
                        if incoming_graph is None:
                            yield reserved
                        else:
                            with self._manager._operations.importing_entries(
                                incoming_graph, reserved
                            ):
                                yield reserved
                except BaseException:
                    with self._controller._workspace_load_context():
                        imported_roots = [
                            index
                            for index, node in graph.root_wrappers.items()
                            if node.uid not in existing_uids
                        ]
                        imported_figures = [
                            uid for uid in graph.figure_uids if uid not in existing_uids
                        ]
                        self._manager._remove_imagetools(
                            imported_roots, child_uids=imported_figures
                        )
                        self._controller._drain_workspace_restore_events()
                        if backup is not None:
                            # A backup can reuse the rejected file's window IDs.
                            # Restore its own settings and checkpoints.
                            self._incoming_graph = previous_graph
                            self._incoming_reports = previous_reports
                            self._incoming_histories = previous_histories
                            self._manager._operations.discard_workspace()
                            try:
                                self._restore_replaced_workspace_backup(backup)
                            except Exception:
                                logger.exception("Failed to restore previous workspace")
                        else:
                            self._manager._workspace_state.extension_scripts.replace(
                                previous_scripts
                            )
                        if replace:
                            for uid, bindings in previous_bindings.items():
                                node = graph.nodes.get(uid)
                                if node is not None:
                                    node.restore_revision_bindings(bindings)
                    raise
        finally:
            self._incoming_graph = previous_graph
            self._incoming_reports = previous_reports
            self._incoming_histories = previous_histories
            self._revision_load_roots = previous_roots
            if backup is not None:
                backup.close()
            if self._manager._provenance_revisions is incoming_revisions:
                self._controller._discard_unreachable_provenance_revisions(
                    previous_revision_ids
                )

    def _restore_workspace_state_snapshot(
        self, snapshot: _WorkspaceStateSnapshot
    ) -> None:
        self._manager._tool_graph.restore_uid_counter(snapshot["node_uid_counter"])
        dirty_uids = self._manager._workspace_state.restore(snapshot)
        self._manager._acquisition_context.refresh_ui()
        if self._manager._workspace_state.path is not None:
            self._manager._recent_directory = str(
                self._manager._workspace_state.path.parent
            )
        for uid in tuple(self._manager._tool_graph.nodes):
            self._controller._set_node_window_modified(uid, uid in dirty_uids)
        self._controller._update_workspace_window_title()
        self._controller._refresh_manager_record()
        self._controller._refresh_code_trust_ui()

    def _load_workspace_imagetool_dataset(
        self,
        ds: xr.Dataset,
        *,
        parent_target: int | str | None,
        node_path: str | None,
        loaded_targets_by_uid: dict[str, int | str] | None = None,
        profiler: _WorkspaceLoadProfiler | None = None,
        pending_workspace_memory_payload: tuple[str | os.PathLike[str], str]
        | None = None,
        reserved_uids: Mapping[str, str] | None = None,
    ) -> int | str:
        with _workspace_load_stage(profiler, "imagetool metadata restore"):
            uid = ds.attrs.get("manager_node_uid")
            saved_uid = self._workspace_saved_uid_from_dataset(ds)
            legacy = ds.attrs if self._incoming_graph is None else {}
            live_source_spec = legacy.get(
                _persistence_constants.MANAGER_LIVE_SOURCE_SPEC_ATTR
            )
            live_source_binding = legacy.get("manager_node_live_source_binding")
            parsed_provenance_spec = _workspace_imagetool_history(
                ds.attrs, has_graph=self._incoming_graph is not None
            )
            parsed_source_spec = None
            if live_source_spec is not None:
                try:
                    source_payload = typing.cast(
                        "Mapping[str, typing.Any]",
                        json.loads(live_source_spec),
                    )
                    parsed_source_spec = require_live_source_spec(
                        parse_tool_provenance_spec(source_payload)
                    )
                except Exception:
                    logger.warning(
                        "Ignoring invalid saved manager source provenance for node %s",
                        uid,
                        exc_info=True,
                    )
            parsed_source_binding = None
            if parsed_source_spec is None and live_source_binding is not None:
                try:
                    binding_payload = typing.cast(
                        "Mapping[str, typing.Any]",
                        json.loads(live_source_binding),
                    )
                    binding_type = ImageToolSelectionSourceBinding
                    parsed_source_binding = binding_type.model_validate(binding_payload)
                except Exception:
                    logger.warning(
                        "Ignoring invalid saved manager source binding for node %s",
                        uid,
                        exc_info=True,
                    )
            seed_id = None
            if (
                _persistence_constants.WORKSPACE_REPLAY_SOURCE_BLOB_NAME in ds
                and requires_legacy_replay_source(parsed_provenance_spec)
            ):
                source_data = self._workspace_replay_source_data(ds, uid=uid)
                if source_data is not None:
                    seed_id = self._manager._provenance_revisions.add(source_data)
                    if self._revision_load_roots is not None:
                        self._revision_load_roots.add(seed_id)
            parsed_provenance_spec = (
                self._manager._provenance_revisions.normalize_provenance(
                    parsed_provenance_spec, replay_source_revision_id=seed_id
                )
            )
            if parsed_provenance_spec is not None:
                ds = ds.copy(deep=False)
                workspace_format._set_imagetool_provenance_attrs(
                    ds.attrs, parsed_provenance_spec
                )
            kwargs: dict[str, typing.Any] = {
                "uid": (
                    saved_uid
                    if saved_uid is None or reserved_uids is None
                    else reserved_uids.get(saved_uid, saved_uid)
                ),
                "snapshot_token": ds.attrs.get("manager_node_snapshot_token"),
                "source_snapshot_token": ds.attrs.get(
                    "manager_node_source_snapshot_token"
                ),
                "created_time": ds.attrs.get("manager_node_added_at"),
                "note": ds.attrs.get("manager_node_note"),
                "provenance_spec": parsed_provenance_spec,
                "source_spec": parsed_source_spec,
                "source_binding": (
                    parsed_source_binding if parsed_source_spec is None else None
                ),
                "output_id": legacy.get("manager_node_output_id"),
                "source_auto_update": bool(
                    legacy.get("manager_node_source_auto_update", False)
                ),
                "source_state": legacy.get("manager_node_source_state", "fresh"),
            }
            window_visible = _workspace_dataset_window_visible(ds, "itool")
            tool_kwargs: dict[str, typing.Any] = {
                "_in_manager": True,
                "_defer_state_refresh": True,
                "_defer_secondary_plots": not window_visible,
            }
            if profiler is not None:
                tool_kwargs["_workspace_load_profiler"] = profiler
            if (
                _persistence_constants.ITOOL_DATA_NAME in ds
                and ds[_persistence_constants.ITOOL_DATA_NAME].chunks is not None
            ):
                tool_kwargs["auto_compute"] = False
            legacy_name = _legacy_saved_title_data_name(ds, parsed_provenance_spec)
            if legacy_name is not None:
                ds = ds.copy(deep=False)
                ds.attrs["itool_name"] = legacy_name
            elif "itool_name" not in ds.attrs:
                ds = ds.copy(deep=False)
                ds.attrs["itool_name"] = ""
            ds = self._prepare_workspace_imagetool_state(ds, node_path)
            if pending_workspace_memory_payload is not None:
                pending_ds = self._workspace_dataset_with_reserved_uid(
                    ds, reserved_uids
                )
                target = self.pending._register_pending_workspace_imagetool(
                    pending_ds,
                    parent_target=parent_target,
                    node_path=node_path,
                    kwargs=kwargs,
                    pending_workspace_memory_payload=pending_workspace_memory_payload,
                    loaded_targets_by_uid=loaded_targets_by_uid,
                )
                self._record_reserved_workspace_target(
                    saved_uid,
                    target,
                    loaded_targets_by_uid,
                    reserved_uids,
                )
                return target

        with _workspace_load_stage(profiler, "imagetool widget restore"):
            if self._incoming_graph is not None and saved_uid is not None:
                tool_kwargs["_filter_checkpoint"] = (
                    self._manager._operations.filter_checkpoint(
                        saved_uid, self._incoming_graph
                    )
                )
            tool = ImageTool.from_dataset(ds, **tool_kwargs)

        with _workspace_load_stage(profiler, "imagetool manager registration"):
            if parent_target is not None:
                target = self._manager.add_imagetool_child(
                    tool,
                    parent_target,
                    show=window_visible,
                    **kwargs,
                )
                if pending_workspace_memory_payload is not None:
                    self._manager._child_node(
                        target
                    ).set_pending_workspace_memory_payload(
                        *pending_workspace_memory_payload
                    )
                self._record_workspace_loaded_node_target(
                    ds, target, loaded_targets_by_uid
                )
                return target

            kwargs = self._root_workspace_imagetool_kwargs(ds, kwargs)
            preferred_index: int | None = None
            if node_path is not None and "/" not in node_path:
                with contextlib.suppress(ValueError):
                    preferred_index = int(node_path)
                if preferred_index is not None and preferred_index < 0:
                    preferred_index = None
            target = self._manager.add_imagetool(
                tool,
                show=window_visible,
                index=preferred_index,
                **kwargs,
            )
            if pending_workspace_memory_payload is not None:
                self._manager._tool_graph.root_wrappers[
                    target
                ].set_pending_workspace_memory_payload(
                    *pending_workspace_memory_payload
                )
        self._record_workspace_loaded_node_target(ds, target, loaded_targets_by_uid)
        return target

    @staticmethod
    def _workspace_replay_source_data(
        ds: xr.Dataset,
        *,
        uid: object,
    ) -> xr.DataArray | None:
        blob_name = _persistence_constants.WORKSPACE_REPLAY_SOURCE_BLOB_NAME
        if blob_name not in ds:
            return None
        try:
            return erlab.interactive.utils._tool_data_from_blob(ds[blob_name])
        except Exception:
            logger.warning(
                "Ignoring invalid saved replay source for node %s",
                uid,
                exc_info=True,
            )
            return None

    def _load_workspace_tool_dataset(
        self,
        ds: xr.Dataset,
        *,
        parent_target: int | str | None,
        saved_parent_uid: str | None = None,
        loaded_targets_by_uid: dict[str, int | str] | None = None,
        profiler: _WorkspaceLoadProfiler | None = None,
        pending_workspace_tool_payload: tuple[str | os.PathLike[str], str]
        | None = None,
        reserved_uids: Mapping[str, str] | None = None,
    ) -> int | str:
        saved_uid = self._workspace_saved_uid_from_dataset(ds)
        entry = (
            self._incoming_graph.entries.get(saved_uid)
            if self._incoming_graph is not None and saved_uid is not None
            else None
        )
        if entry is not None and saved_uid is not None and entry.report_variables:
            variables = entry.report_variables
            self._incoming_reports[saved_uid] = (
                ds[list(variables)].load()
                if pending_workspace_tool_payload is None
                else functools.partial(
                    self._load_report, pending_workspace_tool_payload, variables
                )
            )
        graph_inputs = entry is not None and bool(entry.tracked_inputs)
        if not graph_inputs:
            ds = self._workspace_tool_dataset_with_canonical_inputs(
                ds, parent_target=parent_target
            )
        if pending_workspace_tool_payload is not None:
            self.pending._validate_pending_workspace_tool_dataset(
                ds, parent_target=parent_target, graph_inputs=graph_inputs
            )
            pending_ds = self._workspace_dataset_with_reserved_uid(ds, reserved_uids)
            target = self.pending._register_pending_workspace_tool(
                pending_ds,
                parent_target=parent_target,
                pending_workspace_tool_payload=pending_workspace_tool_payload,
                loaded_targets_by_uid=loaded_targets_by_uid,
            )
            self._record_reserved_workspace_target(
                saved_uid,
                target,
                loaded_targets_by_uid,
                reserved_uids,
            )
            return target

        uid = self._manager._next_node_uid(saved_uid)
        entry_locator = functools.partial(
            self._controller._locate_tool_code_trust_entries,
            uid=uid,
        )

        reference_datasets: dict[tuple[pathlib.Path, str], xr.Dataset] = {}
        try:
            if not graph_inputs:
                ds = self._tool_dataset_without_saved_input_provenance(ds)
            with _workspace_load_stage(profiler, "tool reference restore"):
                source_parent_data, tool_data_reference_resolver = (
                    self._workspace_tool_restore_references(
                        ds,
                        parent_target=parent_target,
                        saved_parent_uid=saved_parent_uid,
                        loaded_targets_by_uid=loaded_targets_by_uid,
                        reference_datasets=reference_datasets,
                    )
                )

            with _workspace_load_stage(profiler, "tool widget restore"):
                routine_source = self._manager._extensions.execution.routine_source
                tool: erlab.interactive.utils.ToolWindow = (
                    erlab.interactive.utils.ToolWindow.from_dataset(
                        ds,
                        _graph_inputs=graph_inputs,
                        _graph_calculation=(
                            self._incoming_graph.tool_application(saved_uid)
                            if self._incoming_graph is not None
                            and saved_uid is not None
                            else None
                        ),
                        _source_parent_data=source_parent_data,
                        _tool_data_reference_resolver=tool_data_reference_resolver,
                        _routine_source=routine_source,
                        _materialize_tool_data_references=True,
                        _defer_restore_work=True,
                        _code_trust=self._manager._workspace_state.code_trust,
                        _code_trust_entry_locator=entry_locator,
                    )
                )
            with _workspace_load_stage(profiler, "tool manager registration"):
                reserved_uid = (
                    saved_uid
                    if saved_uid is None or reserved_uids is None
                    else reserved_uids.get(saved_uid, saved_uid)
                )
                if parent_target is None:
                    target = self._manager.add_figuretool(
                        tool,
                        show=_workspace_dataset_window_visible(ds, "tool"),
                        uid=reserved_uid,
                        snapshot_token=ds.attrs.get("manager_node_snapshot_token"),
                        source_snapshot_token=ds.attrs.get(
                            "manager_node_source_snapshot_token"
                        ),
                        created_time=ds.attrs.get("manager_node_added_at"),
                        note=ds.attrs.get("manager_node_note"),
                    )
                else:
                    target = self._manager._actions_controller._register_childtool(
                        tool,
                        parent_target,
                        input_nodes=None,
                        show=_workspace_dataset_window_visible(ds, "tool"),
                        uid=reserved_uid,
                        snapshot_token=ds.attrs.get("manager_node_snapshot_token"),
                        source_snapshot_token=ds.attrs.get(
                            "manager_node_source_snapshot_token"
                        ),
                        created_time=ds.attrs.get("manager_node_added_at"),
                        note=ds.attrs.get("manager_node_note"),
                    )
                registered_node = self._manager._node_for_target(target)
                registered_node._set_workspace_tool_data_references(
                    type(tool)._saved_tool_data_references(ds)
                )
                registered_node._adopt_workspace_reference_datasets(reference_datasets)
                reference_datasets = {}
        except Exception:
            self._close_workspace_reference_datasets(reference_datasets)
            raise
        self._record_workspace_loaded_node_target(ds, target, loaded_targets_by_uid)
        return target

    @staticmethod
    def _tool_dataset_without_saved_input_provenance(ds: xr.Dataset) -> xr.Dataset:
        """Remove the legacy duplicate input-provenance snapshot before restore."""
        attr_name = _persistence_constants.TOOL_INPUT_PROVENANCE_SPEC_ATTR
        if attr_name not in ds.attrs:
            return ds
        restored = ds.copy(deep=False)
        restored.attrs = dict(ds.attrs)
        restored.attrs.pop(attr_name, None)
        return restored

    @staticmethod
    def _workspace_saved_uid_from_dataset(ds: xr.Dataset) -> str | None:
        uid = ds.attrs.get("manager_node_uid")
        if isinstance(uid, bytes):
            with contextlib.suppress(UnicodeDecodeError):
                uid = uid.decode()
        if isinstance(uid, str) and uid:
            return uid
        return None

    @classmethod
    def _workspace_dataset_with_reserved_uid(
        cls,
        ds: xr.Dataset,
        reserved_uids: Mapping[str, str] | None,
    ) -> xr.Dataset:
        """Return a metadata view with the preallocated incoming node UID."""
        saved_uid = cls._workspace_saved_uid_from_dataset(ds)
        if saved_uid is None or reserved_uids is None:
            return ds
        reserved_uid = reserved_uids.get(saved_uid, saved_uid)
        if reserved_uid == saved_uid:
            return ds
        reserved = ds.copy(deep=False)
        reserved.attrs = dict(ds.attrs)
        reserved.attrs["manager_node_uid"] = reserved_uid
        return reserved

    @staticmethod
    def _record_reserved_workspace_target(
        saved_uid: str | None,
        target: int | str,
        loaded_targets_by_uid: dict[str, int | str] | None,
        reserved_uids: Mapping[str, str] | None,
    ) -> None:
        """Keep the saved-to-target map authoritative after metadata rebasing."""
        if saved_uid is None or loaded_targets_by_uid is None:
            return
        if reserved_uids is not None:
            reserved_uid = reserved_uids.get(saved_uid, saved_uid)
            if reserved_uid != saved_uid:
                loaded_targets_by_uid.pop(reserved_uid, None)
        loaded_targets_by_uid[saved_uid] = target

    def _reserve_workspace_uids(
        self,
        manifest: Mapping[str, typing.Any] | None,
        incoming_scripts: _WorkspaceScriptState | None = None,
        *,
        selected_paths: Collection[str] | None = None,
    ) -> dict[str, str]:
        """Allocate every incoming node identity before any node is restored.

        Failed nodes still need distinct identities because their unresolved script
        requirements remain in the document after a degraded load.
        """
        incoming_uids: list[str] = []
        manifest_uids: set[str] = set()
        for entry in workspace_format._iter_workspace_manifest_node_entries(manifest):
            if selected_paths is not None and entry.get("path") not in selected_paths:
                continue
            uid = entry.get("uid")
            if not isinstance(uid, str) or not uid:
                continue
            if uid in manifest_uids:
                raise ValueError(
                    f"Workspace manifest contains duplicate node UID {uid!r}"
                )
            manifest_uids.add(uid)
            incoming_uids.append(uid)
        if incoming_scripts is not None:
            for requirement in incoming_scripts.requirements:
                for uid in requirement.referencing_nodes:
                    if uid not in manifest_uids:
                        manifest_uids.add(uid)
                        incoming_uids.append(uid)

        nodes = self._manager._tool_graph.nodes
        used = set(nodes)
        # Imported windows must not become live inputs of the open document.
        used.update(
            self._manager._lineage_controller._provenance_source_uids(nodes.values())
        )
        reserved: dict[str, str] = {}
        for saved_uid in incoming_uids:
            candidate = saved_uid
            while candidate in used:
                candidate = uuid.uuid4().hex
            reserved[saved_uid] = candidate
            used.add(candidate)
        return reserved

    def _record_workspace_loaded_node_target(
        self,
        ds: xr.Dataset,
        target: int | str,
        loaded_targets_by_uid: dict[str, int | str] | None,
    ) -> None:
        if loaded_targets_by_uid is None:
            return
        saved_uid = self._workspace_saved_uid_from_dataset(ds)
        if saved_uid is not None:
            loaded_targets_by_uid[saved_uid] = target

    @staticmethod
    def _workspace_manifest_indexes(
        manifest: Mapping[str, typing.Any] | None,
    ) -> tuple[
        dict[str, Mapping[str, typing.Any]],
        dict[str, tuple[str, ...]],
    ]:
        entries_by_path: dict[str, Mapping[str, typing.Any]] = {}
        for entry in workspace_format._iter_workspace_manifest_node_entries(manifest):
            path = entry.get("path")
            if not isinstance(path, str) or entry.get("kind") not in {
                "imagetool",
                "tool",
            }:
                continue
            if path in entries_by_path:
                raise ValueError(
                    f"Workspace manifest contains duplicate node path {path!r}"
                )
            entries_by_path[path] = entry
        direct_children: dict[str, list[str]] = {}
        for path in entries_by_path:
            parent, separator, child = path.rpartition("/")
            if separator and child:
                direct_children.setdefault(parent, []).append(child)
        return entries_by_path, {
            parent: tuple(children) for parent, children in direct_children.items()
        }

    @classmethod
    def _workspace_manifest_node_entry(
        cls,
        manifest: Mapping[str, typing.Any] | None,
        node_path: str | None,
        kind: typing.Literal["imagetool", "tool"],
        *,
        entries_by_path: Mapping[str, Mapping[str, typing.Any]] | None = None,
    ) -> Mapping[str, typing.Any] | None:
        if node_path is None:
            return None
        if entries_by_path is not None:
            entry = entries_by_path.get(node_path)
            if entry is not None and entry.get("kind") == kind:
                return entry
            return None
        for entry in workspace_format._iter_workspace_manifest_node_entries(manifest):
            if entry.get("path") == node_path and entry.get("kind") == kind:
                return entry
        return None

    @classmethod
    def _workspace_manifest_direct_child_keys(
        cls,
        manifest: Mapping[str, typing.Any] | None,
        prefix: str,
        *,
        direct_children: Mapping[str, tuple[str, ...]] | None = None,
    ) -> list[str]:
        if direct_children is not None:
            return list(direct_children.get(prefix.rstrip("/"), ()))
        child_keys: list[str] = []
        for entry in workspace_format._iter_workspace_manifest_node_entries(manifest):
            path = entry.get("path")
            if not isinstance(path, str) or not path.startswith(prefix):
                continue
            child_key = path.removeprefix(prefix)
            if "/" not in child_key and child_key not in child_keys:
                child_keys.append(child_key)
        return child_keys

    def _restore_workspace_link_groups(
        self,
        manifest: Mapping[str, typing.Any] | None,
        loaded_targets_by_uid: Mapping[str, int | str],
    ) -> None:
        group_nodes: dict[int, list[_ImageToolWrapper | _ManagedWindowNode]] = {}
        group_colors: dict[int, bool] = {}
        invalid_groups: set[int] = set()
        for entry in workspace_format._iter_workspace_manifest_node_entries(manifest):
            if "link_group" not in entry:
                continue
            uid = entry.get("uid")
            link_group = entry.get("link_group")
            link_colors = entry.get("link_colors")
            if (
                not isinstance(uid, str)
                or type(link_group) is not int
                or not isinstance(link_colors, bool)
            ):
                continue
            target = loaded_targets_by_uid.get(uid)
            if target is None:
                continue
            try:
                node = self._manager._node_for_target(target)
            except KeyError:
                continue
            if not node.is_imagetool:
                continue
            current_group_colors = group_colors.get(link_group)
            if current_group_colors is None:
                group_colors[link_group] = link_colors
            elif current_group_colors != link_colors:
                invalid_groups.add(link_group)
                continue
            nodes_for_group = group_nodes.setdefault(link_group, [])
            if all(existing.uid != node.uid for existing in nodes_for_group):
                nodes_for_group.append(node)

        for link_group in sorted(group_nodes):
            if link_group in invalid_groups:
                continue
            link_key = f"workspace:{link_group}"
            for node in group_nodes[link_group]:
                node.set_workspace_link_state(
                    link_key, link_colors=group_colors.get(link_group, True)
                )
            slicers = [
                node.slicer_area
                for node in group_nodes[link_group]
                if node.imagetool is not None and not node.slicer_area.is_linked
            ]
            if len(slicers) <= 1:
                continue
            linker = erlab.interactive.imagetool.viewer_linking.SlicerLinkProxy(
                *slicers,
                link_colors=group_colors.get(link_group, True),
                align_splitters=False,
            )
            self._manager._link_registry.append(linker)
            self._manager._sigReloadLinkers.emit()

    def _sync_materialized_workspace_link_group(
        self, node: _ImageToolWrapper | _ManagedWindowNode
    ) -> None:
        link_key = node.workspace_link_key
        if link_key is None or node.imagetool is None:
            return
        linked_nodes = [
            candidate
            for candidate in self._manager._tool_graph.nodes.values()
            if (
                candidate.workspace_link_key == link_key
                and candidate.imagetool is not None
            )
        ]
        if len(linked_nodes) <= 1:
            return
        for linked_node in linked_nodes:
            if linked_node.slicer_area.is_linked:
                linked_node.slicer_area.unlink()
        linker = erlab.interactive.imagetool.viewer_linking.SlicerLinkProxy(
            *(linked_node.slicer_area for linked_node in linked_nodes),
            link_colors=node.workspace_link_colors,
            align_splitters=False,
        )
        self._manager._link_registry.append(linker)
        self._manager._sigReloadLinkers.emit()

    def _load_workspace_node(
        self,
        node_tree: xr.DataTree,
        *,
        parent_target: int | str | None = None,
        selection_item: QtWidgets.QTreeWidgetItem | None = None,
        manifest: dict[str, typing.Any] | None = None,
        node_path: str | None = None,
        workspace_file_path: str | os.PathLike[str] | None = None,
        loaded_targets_by_uid: dict[str, int | str] | None = None,
        reserved_uids: Mapping[str, str] | None = None,
        manifest_entries_by_path: (
            Mapping[str, Mapping[str, typing.Any]] | None
        ) = None,
        manifest_direct_children: Mapping[str, tuple[str, ...]] | None = None,
        pending_images: Mapping[str, tuple[pathlib.Path, str] | None] | None = None,
    ) -> int | str:
        if "imagetool" in node_tree:
            ds = None
            pending_imagetool_payload: tuple[str | os.PathLike[str], str] | None = None
            entry = self._workspace_manifest_node_entry(
                manifest,
                node_path,
                "imagetool",
                entries_by_path=manifest_entries_by_path,
            )
            if entry is not None and workspace_file_path is not None:
                payload_path = f"{node_path}/imagetool"
                if entry.get("data_backing") == "dask":
                    opened = workspace_arrays.open_workspace_dataset(
                        workspace_file_path,
                        payload_path,
                        chunks={},
                    )
                    try:
                        opened_ds = opened.copy(deep=False)
                        ds = workspace_format._restore_workspace_dataset_attrs(
                            opened_ds
                        )
                    finally:
                        opened.close()
                elif entry.get(
                    "data_backing"
                ) == "memory" and not _workspace_payload_window_visible_h5py(
                    workspace_file_path, payload_path, "itool"
                ):
                    try:
                        pending_ds = self._read_workspace_imagetool_payload_dataset(
                            workspace_file_path, payload_path, load_data=False
                        )
                    except Exception:
                        logger.debug(
                            "Failed metadata-only workspace payload read for %s",
                            payload_path,
                            exc_info=True,
                        )
                    else:
                        if not _workspace_dataset_window_visible(pending_ds, "itool"):
                            ds = pending_ds
                            pending_imagetool_payload = (
                                workspace_file_path,
                                payload_path,
                            )
            if ds is None:
                ds = workspace_format._restore_workspace_dataset_attrs(
                    typing.cast("xr.DataTree", node_tree["imagetool"])
                    .to_dataset(inherit=False)
                    .load()
                )
            if (
                pending_images is not None
                and node_path is not None
                and node_path in pending_images
            ):
                pending_imagetool_payload = pending_images[node_path]
                if pending_imagetool_payload is None:
                    # Each recovered window must own its mutable in-memory data.
                    ds = ds.copy(deep=True)
            target = self._load_workspace_imagetool_dataset(
                ds,
                parent_target=parent_target,
                node_path=node_path,
                loaded_targets_by_uid=loaded_targets_by_uid,
                pending_workspace_memory_payload=pending_imagetool_payload,
                reserved_uids=reserved_uids,
            )
        elif "tool" in node_tree:
            ds = None
            pending_tool_payload: tuple[str | os.PathLike[str], str] | None = None
            entry = self._workspace_manifest_node_entry(
                manifest,
                node_path,
                "tool",
                entries_by_path=manifest_entries_by_path,
            )
            if entry is not None and workspace_file_path is not None:
                payload_path = f"{node_path}/tool"
                if not _workspace_payload_window_visible_h5py(
                    workspace_file_path, payload_path, "tool"
                ):
                    try:
                        attrs = _workspace_payload_attrs_h5py(
                            workspace_file_path, payload_path
                        )
                    except Exception:
                        logger.debug(
                            "Failed workspace tool attr read for %s",
                            payload_path,
                            exc_info=True,
                        )
                    else:
                        if attrs is not None:
                            ds = xr.Dataset(attrs=attrs)
                            pending_tool_payload = (
                                workspace_file_path,
                                payload_path,
                            )
            if ds is None:
                ds = workspace_format._restore_workspace_dataset_attrs(
                    typing.cast("xr.DataTree", node_tree["tool"])
                    .to_dataset(inherit=False)
                    .load()
                )
            target = self._load_workspace_tool_dataset(
                ds,
                parent_target=parent_target,
                saved_parent_uid=None if entry is None else entry.get("parent_uid"),
                loaded_targets_by_uid=loaded_targets_by_uid,
                pending_workspace_tool_payload=pending_tool_payload,
                reserved_uids=reserved_uids,
            )
        else:
            raise ValueError("Workspace node has no supported window payload")

        if "childtools" in node_tree:
            childtools = typing.cast("xr.DataTree", node_tree["childtools"])
            child_keys: list[str] = []
            if manifest is not None and node_path is not None:
                child_keys = self._workspace_manifest_direct_child_keys(
                    manifest,
                    f"{node_path}/childtools/",
                    direct_children=manifest_direct_children,
                )
            child_key_set = set(child_keys)
            for item in childtools:
                child_key = str(item)
                if child_key not in child_key_set:
                    child_keys.append(child_key)
                    child_key_set.add(child_key)

            for child_key in child_keys:
                if child_key not in childtools:
                    continue
                child_node = typing.cast("xr.DataTree", childtools[child_key])
                child_item = self._tree_item_child_by_key(selection_item, child_key)
                if (
                    child_item is not None
                    and child_item.checkState(0) == QtCore.Qt.CheckState.Unchecked
                ):
                    continue
                self._load_workspace_node_or_warn(
                    child_node,
                    parent_target=target,
                    selection_item=child_item,
                    manifest=manifest,
                    workspace_file_path=workspace_file_path,
                    node_path=(
                        None
                        if node_path is None
                        else f"{node_path}/childtools/{child_key}"
                    ),
                    loaded_targets_by_uid=loaded_targets_by_uid,
                    reserved_uids=reserved_uids,
                    manifest_entries_by_path=manifest_entries_by_path,
                    manifest_direct_children=manifest_direct_children,
                    pending_images=pending_images,
                )
        return target

    def _load_workspace_node_or_warn(
        self,
        node_tree: xr.DataTree,
        *,
        parent_target: int | str | None = None,
        selection_item: QtWidgets.QTreeWidgetItem | None = None,
        manifest: dict[str, typing.Any] | None = None,
        node_path: str | None = None,
        workspace_file_path: str | os.PathLike[str] | None = None,
        loaded_targets_by_uid: dict[str, int | str] | None = None,
        reserved_uids: Mapping[str, str] | None = None,
        manifest_entries_by_path: (
            Mapping[str, Mapping[str, typing.Any]] | None
        ) = None,
        manifest_direct_children: Mapping[str, tuple[str, ...]] | None = None,
        pending_images: Mapping[str, tuple[pathlib.Path, str] | None] | None = None,
    ) -> int | str | None:
        try:
            return self._load_workspace_node(
                node_tree,
                parent_target=parent_target,
                selection_item=selection_item,
                manifest=manifest,
                node_path=node_path,
                workspace_file_path=workspace_file_path,
                loaded_targets_by_uid=loaded_targets_by_uid,
                reserved_uids=reserved_uids,
                manifest_entries_by_path=manifest_entries_by_path,
                manifest_direct_children=manifest_direct_children,
                pending_images=pending_images,
            )
        except Exception as exc:
            self._record_skipped_workspace_node(node_path, exc)
            return None

    def _load_workspace_roots(
        self,
        tree: xr.DataTree,
        root_keys: Iterable[str],
        *,
        root_item: QtWidgets.QTreeWidgetItem | None = None,
        manifest: dict[str, typing.Any] | None = None,
        workspace_file_path: str | os.PathLike[str] | None = None,
        loaded_targets_by_uid: dict[str, int | str] | None = None,
        reserved_uids: Mapping[str, str] | None = None,
        manifest_entries_by_path: (
            Mapping[str, Mapping[str, typing.Any]] | None
        ) = None,
        manifest_direct_children: Mapping[str, tuple[str, ...]] | None = None,
        pending_images: Mapping[str, tuple[pathlib.Path, str] | None] | None = None,
    ) -> int:
        loaded_count = 0
        for key in root_keys:
            if key not in tree:
                continue
            node = typing.cast("xr.DataTree", tree[key])
            item = self._tree_item_child_by_key(root_item, key)
            if item is None or item.checkState(0) != QtCore.Qt.CheckState.Unchecked:
                target = self._load_workspace_node_or_warn(
                    node,
                    selection_item=item,
                    manifest=manifest,
                    workspace_file_path=workspace_file_path,
                    node_path=key,
                    loaded_targets_by_uid=loaded_targets_by_uid,
                    reserved_uids=reserved_uids,
                    manifest_entries_by_path=manifest_entries_by_path,
                    manifest_direct_children=manifest_direct_children,
                    pending_images=pending_images,
                )
                if target is not None:
                    loaded_count += 1
        return loaded_count

    def _load_workspace_figures(
        self,
        tree: xr.DataTree,
        *,
        root_item: QtWidgets.QTreeWidgetItem | None = None,
        manifest: dict[str, typing.Any] | None = None,
        workspace_file_path: str | os.PathLike[str] | None = None,
        loaded_targets_by_uid: dict[str, int | str] | None = None,
        reserved_uids: Mapping[str, str] | None = None,
        manifest_entries_by_path: (
            Mapping[str, Mapping[str, typing.Any]] | None
        ) = None,
        manifest_direct_children: Mapping[str, tuple[str, ...]] | None = None,
    ) -> int:
        if "figures" not in tree:
            return 0
        figures = typing.cast("xr.DataTree", tree["figures"])
        figure_keys = self._workspace_manifest_direct_child_keys(
            manifest,
            "figures/",
            direct_children=manifest_direct_children,
        )
        figure_key_set = set(figure_keys)
        for item in figures:
            figure_key = str(item)
            if figure_key not in figure_key_set:
                figure_keys.append(figure_key)
                figure_key_set.add(figure_key)

        loaded_count = 0
        for figure_key in figure_keys:
            if figure_key not in figures:
                continue
            figure_path = f"figures/{figure_key}"
            item = self._tree_item_child_by_key(root_item, figure_path)
            if (
                item is not None
                and item.checkState(0) == QtCore.Qt.CheckState.Unchecked
            ):
                continue
            target = self._load_workspace_node_or_warn(
                typing.cast("xr.DataTree", figures[figure_key]),
                parent_target=None,
                selection_item=item,
                manifest=manifest,
                workspace_file_path=workspace_file_path,
                node_path=figure_path,
                loaded_targets_by_uid=loaded_targets_by_uid,
                reserved_uids=reserved_uids,
                manifest_entries_by_path=manifest_entries_by_path,
                manifest_direct_children=manifest_direct_children,
            )
            if target is not None:
                loaded_count += 1
        return loaded_count

    @staticmethod
    def _load_report(
        payload: tuple[str | os.PathLike[str], str], variables: tuple[str, ...]
    ) -> xr.Dataset:
        with workspace_arrays.open_workspace_dataset(*payload, chunks=None) as ds:
            return ds[list(variables)].load()

    def _restore_workspace_dependencies(
        self,
        targets: Mapping[str, int | str],
        manifest: Mapping[str, typing.Any] | None,
        *,
        replace: bool,
        legacy_payloads: Mapping[str, workspace_revisions.LegacyPayload] | None = None,
    ) -> None:
        operations = self._manager._operations
        lineage = self._manager._lineage_controller
        document = self._incoming_graph
        incoming = (
            self._revision_load_roots or set()
            if document is None
            else document.revisions.keys()
        )
        # An imported graph owns its calculations. Historical checkpoints
        # outside the graph can still share the original recorded arrays.
        copies = (
            incoming
            if document is not None and not replace
            else incoming & operations.graph.revision_ids
        )
        uid_map, revision_map = lineage._rebase_loaded_workspace_dependency_refs(
            targets,
            replace=replace,
            fork_revisions=operations.revisions.fork_sources(copies)
            | self._incoming_histories,
            document=document,
        )
        nodes = {
            uid: self._manager._node_for_target(target)
            for uid, target in targets.items()
        }
        if document is None:
            for node in nodes.values():
                operations.register_inputs(node, restoring=True)
                if not node.is_imagetool and node.tool_window is None:
                    attrs = node.pending_workspace_payload_attrs or {}
                    if attrs.get(
                        _persistence_constants.TOOL_SOURCE_AUTO_UPDATE_ATTR
                    ) and operations.graph.declared_inputs(node.uid):
                        operations.graph.set_auto(node.uid, enabled=True)
            recover_legacy_graph(operations, nodes.values(), legacy_payloads or {})
            for node in nodes.values():
                operations.attach_tool(node)
            return
        # Some virtual graph revisions have no legacy metadata to rebase.
        ids = {key: revision_map.get(key) or uuid.uuid4().hex for key in copies}
        ids.update(revision_map)
        if manifest is None:
            raise ValueError("Missing workspace manifest")
        # Import can reuse an existing ID. Only the incoming manifest can
        # establish which data are available when the file opens on its own.
        operations.restore_document(
            document,
            nodes,
            uid_map,
            ids,
            independent=not replace,
            reports=self._incoming_reports,
            checkpoint_ids=(
                row["revision_id"]
                for row in manifest.get("provenance_revisions", ())
                if row.get("checkpoint_object_id") is not None
            ),
        )

    def _from_h5py_workspace_file(
        self,
        fname: str | os.PathLike[str],
        manifest: Mapping[str, typing.Any],
        *,
        replace: bool,
        mark_dirty: bool,
        selected_paths: set[str] | None = None,
        profiler: _WorkspaceLoadProfiler | None = None,
        incoming_extension_state: _WorkspaceScriptState | None = None,
    ) -> bool:
        if profiler is None:
            profiler = _WorkspaceLoadProfiler(fname)
        self._skipped_workspace_nodes = []
        nodes = manifest.get("nodes", ())
        root_order = manifest.get("root_order", ())
        if not isinstance(nodes, list) or not isinstance(root_order, list):
            raise TypeError("Workspace manifest is missing node ordering")
        entries_by_path, _manifest_direct_children = self._workspace_manifest_indexes(
            manifest
        )
        if nodes and not entries_by_path:
            raise ValueError("Workspace manifest has no loadable nodes")

        root_paths: list[str] = []
        root_path_set: set[str] = set()
        for root in root_order:
            path = str(root)
            if (
                path in entries_by_path
                and "/" not in path
                and path not in root_path_set
            ):
                root_paths.append(path)
                root_path_set.add(path)
        root_paths.extend(
            path
            for path in entries_by_path
            if "/" not in path and path not in root_path_set
        )
        figure_paths = [
            path
            for path in entries_by_path
            if path.startswith("figures/") and path.count("/") == 1
        ]
        if entries_by_path and not root_paths and not figure_paths:
            raise ValueError("Workspace manifest has no loadable root nodes")

        loaded_targets_by_uid: dict[str, int | str] = {}
        legacy_payloads: dict[str, workspace_revisions.LegacyPayload] = {}
        child_paths: dict[str, list[str]] = {path: [] for path in entries_by_path}
        for path in entries_by_path:
            if "/childtools/" not in path:
                continue
            parent_path, child_key = path.rsplit("/childtools/", maxsplit=1)
            if "/" not in child_key and parent_path in entries_by_path:
                child_paths[parent_path].append(path)

        if selected_paths is not None:
            root_paths = [path for path in root_paths if path in selected_paths]
            figure_paths = [path for path in figure_paths if path in selected_paths]
            child_paths = {
                parent_path: [
                    child_path for child_path in paths if child_path in selected_paths
                ]
                for parent_path, paths in child_paths.items()
            }

        def _load_xarray_dataset(
            payload_path: str, *, chunks: typing.Any, load: bool
        ) -> xr.Dataset:
            opened = workspace_arrays.open_workspace_dataset(
                fname, payload_path, chunks=chunks
            )
            try:
                if load:
                    return workspace_format._restore_workspace_dataset_attrs(
                        opened.load()
                    )
                return workspace_format._restore_workspace_dataset_attrs(
                    opened.copy(deep=False)
                )
            finally:
                opened.close()

        def _load_dataset(
            payload_path: str,
            *,
            entry: Mapping[str, typing.Any],
            imagetool: bool,
            current_attrs: dict[typing.Hashable, typing.Any] | None,
        ) -> tuple[xr.Dataset, tuple[str | os.PathLike[str], str] | None]:
            prefix = "itool" if imagetool else "tool"
            if current_attrs is None:
                window_visible = _workspace_payload_window_visible_h5py(
                    fname, payload_path, prefix
                )
            else:
                window_visible = _workspace_dataset_window_visible(
                    xr.Dataset(attrs=current_attrs), prefix
                )
            if imagetool and entry.get("data_backing") == "dask":
                return _load_xarray_dataset(payload_path, chunks={}, load=False), None
            if (
                imagetool
                and entry.get("data_backing") == "memory"
                and not window_visible
            ):
                try:
                    ds = self._read_workspace_imagetool_payload_dataset(
                        fname, payload_path, load_data=False
                    )
                except Exception:
                    logger.debug(
                        "Failed metadata-only workspace payload read for %s",
                        payload_path,
                        exc_info=True,
                    )
                else:
                    return ds, (fname, payload_path)
            if not imagetool and not window_visible:
                try:
                    attrs = _workspace_payload_attrs_h5py(fname, payload_path)
                except Exception:
                    logger.debug(
                        "Failed metadata-only workspace tool read for %s",
                        payload_path,
                        exc_info=True,
                    )
                else:
                    if attrs is not None:
                        return xr.Dataset(attrs=attrs), (fname, payload_path)
            preferred_data_name = (
                _persistence_constants.ITOOL_DATA_NAME
                if imagetool
                else _persistence_constants.SAVED_TOOL_DATA_NAME
            )
            try:
                ds = workspace_arrays._read_workspace_dataset_group_h5py(
                    fname,
                    payload_path,
                    preferred_data_name=preferred_data_name,
                )
            except Exception:
                logger.debug(
                    "Failed h5py workspace payload read for %s",
                    payload_path,
                    exc_info=True,
                )
            else:
                if ds is not None:
                    return ds, None

            return _load_xarray_dataset(payload_path, chunks=None, load=True), None

        def _load_path(path: str, parent_target: int | str | None = None) -> int | str:
            entry = entries_by_path[path]
            kind = typing.cast("str", entry["kind"])
            is_imagetool = kind == "imagetool"
            payload_path = entry.get("payload_path")
            if not isinstance(payload_path, str):
                payload_path = f"{path}/{'imagetool' if is_imagetool else 'tool'}"
            with profiler.stage("payload read"):
                manifest_attrs = entry.get("payload_attrs")
                current_attrs = (
                    workspace_format._restore_workspace_manifest_attrs(manifest_attrs)
                    if manifest_attrs is not None
                    else None
                )
                ds, pending_payload = _load_dataset(
                    payload_path,
                    entry=entry,
                    imagetool=is_imagetool,
                    current_attrs=current_attrs,
                )
            if current_attrs is not None:
                ds = ds.copy(deep=False)
                ds.attrs = current_attrs
            if is_imagetool:
                payload = None
                if self._incoming_graph is None and entry.get("payload_object_id"):
                    payload = workspace_revisions.LegacyPayload.prepare(
                        os.fsdecode(fname), payload_path, ds
                    )
                    if payload is not None:
                        ds = payload.dataset
                target = self._load_workspace_imagetool_dataset(
                    ds,
                    parent_target=parent_target,
                    node_path=path,
                    loaded_targets_by_uid=loaded_targets_by_uid,
                    profiler=profiler,
                    pending_workspace_memory_payload=pending_payload,
                    reserved_uids=reserved_uids,
                )
                if payload is not None:
                    node = self._manager._node_for_target(target)
                    legacy_payloads[node.uid] = payload
            else:
                target = self._load_workspace_tool_dataset(
                    ds,
                    parent_target=parent_target,
                    saved_parent_uid=entry.get("parent_uid"),
                    loaded_targets_by_uid=loaded_targets_by_uid,
                    profiler=profiler,
                    pending_workspace_tool_payload=pending_payload,
                    reserved_uids=reserved_uids,
                )
            revision_id = entry.get("current_revision_id")
            snapshot_only = entry.get("snapshot_only", False)
            if not isinstance(snapshot_only, bool):
                raise TypeError("Workspace snapshot flag must be a boolean")
            if snapshot_only and revision_id is None:
                raise ValueError("Workspace snapshot needs a current revision")
            if revision_id is not None:
                if not isinstance(revision_id, str):
                    raise TypeError("Workspace current revision ID must be a string")
                if revision_id not in self._manager._provenance_revisions:
                    raise ValueError("Workspace current provenance revision is missing")
                self._manager._node_for_target(target).restore_current_revision_id(
                    revision_id, history=not snapshot_only
                )
            for child_path in child_paths[path]:
                _load_path_or_warn(child_path, target)
            return target

        def _load_path_count(path: str) -> int:
            return 1 + sum(
                _load_path_count(child_path) for child_path in child_paths[path]
            )

        load_total = sum(_load_path_count(path) for path in root_paths) + len(
            figure_paths
        )
        load_progress = 0
        load_dialog_ref: typing.Any | None = None

        def _update_load_progress() -> None:
            nonlocal load_progress
            load_progress += 1
            if load_dialog_ref is None or load_total <= 1:
                return
            load_dialog_ref.set_message(
                f"Loading workspace... ({load_progress}/{load_total})"
            )

        def _load_path_or_warn(
            path: str, parent_target: int | str | None = None
        ) -> int | str | None:
            try:
                return _load_path(path, parent_target)
            except erlab.interactive.utils._ConflictingToolState:
                # Skipping this editor would leave its graph results in the import.
                raise
            except Exception as exc:
                self._record_skipped_workspace_node(path, exc)
                return None
            finally:
                _update_load_progress()

        maybe_guard = (
            self._controller._workspace_load_context()
            if not mark_dirty
            else contextlib.nullcontext()
        )
        extension_scripts_changed = False
        with (
            erlab.interactive.utils.wait_dialog(
                self._manager, "Loading workspace..."
            ) as workspace_load_dialog,
            self._workspace_node_load(
                replace=replace,
                workspace_path=fname,
                manifest=manifest,
                profiler=profiler,
                incoming_extension_state=incoming_extension_state,
                selected_paths=selected_paths,
            ) as reserved_uids,
            maybe_guard,
        ):
            load_dialog_ref = workspace_load_dialog
            if incoming_extension_state is not None:
                incoming_extension_state = incoming_extension_state.copy()
                incoming_extension_state.rebase_nodes(reserved_uids)
                extension_scripts_changed = self._install_extension_scripts(
                    incoming_extension_state,
                    replace=replace,
                )
            loaded_count = 0
            for root_path in root_paths:
                if _load_path_or_warn(root_path) is not None:
                    loaded_count += 1
            for figure_path in figure_paths:
                if _load_path_or_warn(figure_path) is not None:
                    loaded_count += 1
            if loaded_count == 0 and self._skipped_workspace_nodes:
                self._raise_no_workspace_windows_loaded()
            with profiler.stage("link/layout restore"):
                self._restore_workspace_dependencies(
                    loaded_targets_by_uid,
                    manifest,
                    replace=replace,
                    legacy_payloads=legacy_payloads,
                )
                legacy_payloads.clear()
                self._restore_workspace_link_groups(manifest, loaded_targets_by_uid)
            if replace:
                with profiler.stage("link/layout restore"):
                    self._restore_workspace_metadata(manifest)
            if mark_dirty and not replace and extension_scripts_changed:
                self._controller._mark_workspace_structure_dirty(
                    "Imported extension scripts"
                )
            if not mark_dirty:
                with profiler.stage("ui catch-up"):
                    self._controller._drain_workspace_restore_events()
        profiler.log_summary()
        return True

    def _restore_replaced_workspace(
        self,
        backup_tree: xr.DataTree,
        pending_images: Mapping[str, tuple[pathlib.Path, str] | None],
    ) -> None:
        self._manager.remove_all_tools()
        self._controller._drain_workspace_restore_events()
        self._load_workspace_roots(
            backup_tree,
            [str(key) for key in backup_tree],
            pending_images=pending_images,
        )
        self._load_workspace_figures(backup_tree)
        self._controller._drain_workspace_restore_events()

    def _restore_replaced_workspace_file(self, path: pathlib.Path) -> None:
        self._manager.remove_all_tools()
        self._controller._drain_workspace_restore_events()
        _, generation = workspace_arrays._read_workspace_header(path)
        if generation is not None:
            self._from_h5py_workspace_file(
                path,
                generation.manifest,
                replace=False,
                mark_dirty=False,
            )
        else:
            tree = workspace_arrays.open_workspace_datatree(path, chunks=None)
            self._from_datatree(
                tree,
                replace=False,
                mark_dirty=False,
                select=False,
                workspace_file_path=path,
            )
        self._controller._drain_workspace_restore_events()

    def _recoverable_pending_images(
        self,
        backup: _WorkspaceReplaceBackup,
        tree: xr.DataTree,
        *,
        compare_contents: bool,
    ) -> dict[str, tuple[pathlib.Path, str] | None]:
        verified: set[FileVersion] = set()
        for version in set(backup.backing_versions.values()):
            with contextlib.suppress(OSError):
                version.verify()
                verified.add(version)
        result: dict[str, tuple[pathlib.Path, str] | None] = {}
        checked: dict[tuple[pathlib.Path, str], bool] = {}
        cache = workspace_arrays._WorkspaceImageBackupCache()
        for key, payload in backup.pending_images.items():
            usable = backup.backing_versions.get(payload) in verified
            if usable and compare_contents:
                # Windows file change time can report creation time. Compare
                # the captured variables before reconnecting an old window.
                if payload not in checked:
                    checked[payload] = False
                    try:
                        current = self._read_workspace_imagetool_payload_dataset(
                            *payload, load_data=True, image_backup=cache
                        )
                        expected = typing.cast(
                            "xr.DataTree", tree[f"{key}/imagetool"]
                        ).to_dataset(inherit=False)
                        checked[payload] = (
                            workspace_arrays._WorkspaceDatasetSharing._equal(
                                current, expected
                            )
                        )
                    except Exception:
                        logger.debug(
                            "Cannot verify pending ImageTool %s", key, exc_info=True
                        )
                usable = checked[payload]
            result[key] = payload if usable else None
        return result

    def _restore_replaced_workspace_backup(
        self, backup: _WorkspaceReplaceBackup
    ) -> None:
        with self._controller._workspace_load_context():
            if backup.tree is not None:
                self._restore_replaced_workspace(
                    backup.tree,
                    self._recoverable_pending_images(
                        backup, backup.tree, compare_contents=os.name == "nt"
                    ),
                )
            elif backup.file_path is not None:
                self._restore_replaced_workspace_file(backup.file_path)
            self._restore_workspace_state_snapshot(backup.snapshot)
            self._restore_workspace_metadata(backup.metadata)
            self._controller._drain_workspace_restore_events()

    def _restore_workspace_metadata(
        self, manifest: Mapping[str, typing.Any] | None
    ) -> None:
        self._restore_workspace_layout(manifest)
        self._restore_workspace_option_overrides(manifest)
        self._restore_workspace_loader_state(manifest)
        self._restore_acquisition_context(manifest)
        self._restore_standalone_apps_state(manifest)

    def _from_datatree(
        self,
        tree: xr.DataTree,
        *,
        replace: bool = False,
        mark_dirty: bool = True,
        select: bool = True,
        workspace_file_path: str | os.PathLike[str] | None = None,
        profiler: _WorkspaceLoadProfiler | None = None,
    ) -> bool:
        """Restore the state of the manager from a DataTree object."""
        if profiler is None:
            profiler = _WorkspaceLoadProfiler(workspace_file_path)
        self._skipped_workspace_nodes = []
        opened_tree = tree
        try:
            if not workspace_format._has_workspace_marker(tree.attrs):
                raise ValueError("Not a valid workspace file")

            schema_version, manifest = (
                workspace_format._workspace_file_metadata_from_attrs(tree.attrs)
            )
            match schema_version:
                case 1:
                    tree = self._parse_datatree_compat_v1(tree)
                case 2:
                    tree = self._parse_datatree_compat_v2(tree)
                case 3:
                    pass
                case 4:
                    pass
                case _:
                    raise ValueError(
                        f"Unsupported workspace schema version {schema_version}, "
                        "file may be from a newer version of erlab"
                    )
            manifest_entries_by_path, manifest_direct_children = (
                self._workspace_manifest_indexes(manifest)
            )
            root_keys = workspace_format._workspace_root_keys(tree, manifest)

            dialog: _ChooseFromDataTreeDialog | None = None
            if select:
                with profiler.stage("selection dialog setup"):
                    dialog = _ChooseFromDataTreeDialog(
                        self._manager,
                        tree,
                        root_keys=root_keys,
                    )
                if dialog.exec() != QtWidgets.QDialog.DialogCode.Accepted:
                    return False

            maybe_guard = (
                self._controller._workspace_load_context()
                if not mark_dirty
                else contextlib.nullcontext()
            )
            loaded_targets_by_uid: dict[str, int | str] = {}
            with (
                erlab.interactive.utils.wait_dialog(
                    self._manager, "Loading workspace..."
                ),
                self._workspace_node_load(
                    replace=replace,
                    workspace_path=workspace_file_path,
                    manifest=manifest,
                    profiler=profiler,
                ) as reserved_uids,
                maybe_guard,
            ):
                if replace:
                    self._manager._workspace_state.extension_scripts.clear()
                root_item = (
                    None if dialog is None else dialog._tree_widget.invisibleRootItem()
                )
                with profiler.stage("payload read"):
                    loaded_count = self._load_workspace_roots(
                        tree,
                        root_keys,
                        root_item=root_item,
                        manifest=manifest,
                        workspace_file_path=workspace_file_path,
                        loaded_targets_by_uid=loaded_targets_by_uid,
                        reserved_uids=reserved_uids,
                        manifest_entries_by_path=manifest_entries_by_path,
                        manifest_direct_children=manifest_direct_children,
                    )
                    loaded_count += self._load_workspace_figures(
                        tree,
                        root_item=root_item,
                        manifest=manifest,
                        workspace_file_path=workspace_file_path,
                        loaded_targets_by_uid=loaded_targets_by_uid,
                        reserved_uids=reserved_uids,
                        manifest_entries_by_path=manifest_entries_by_path,
                        manifest_direct_children=manifest_direct_children,
                    )
                if loaded_count == 0 and self._skipped_workspace_nodes:
                    self._raise_no_workspace_windows_loaded()
                with profiler.stage("link/layout restore"):
                    self._restore_workspace_dependencies(
                        loaded_targets_by_uid, manifest, replace=replace
                    )
                    self._restore_workspace_link_groups(manifest, loaded_targets_by_uid)
                if replace:
                    with profiler.stage("link/layout restore"):
                        self._restore_workspace_metadata(manifest)
                if not mark_dirty:
                    with profiler.stage("ui catch-up"):
                        self._controller._drain_workspace_restore_events()
            return True
        finally:
            tree.close()
            if tree is not opened_tree:
                opened_tree.close()
            profiler.log_summary()

    def _parse_datatree_compat_v1(self, tree: xr.DataTree) -> xr.DataTree:
        """Restore the state of the manager from a DataTree object.

        This is for the legacy format where only imagetools are stored at the root level
        (saved from erlab v3.14.1 and earlier).
        """
        return xr.DataTree.from_dict(
            {f"{i}/imagetool": node.dataset for i, node in tree.items()}
        )

    def _parse_datatree_compat_v2(self, tree: xr.DataTree) -> xr.DataTree:
        constructor: dict[str, xr.Dataset] = {}
        for key, node in tree.items():
            constructor[f"{key}/imagetool"] = typing.cast(
                "xr.DataTree", node["imagetool"]
            ).to_dataset(inherit=False)
            if "childtools" in node:
                for child_key, child_node in typing.cast(
                    "xr.DataTree", node["childtools"]
                ).items():
                    constructor[f"{key}/childtools/{child_key}/tool"] = typing.cast(
                        "xr.DataTree", child_node
                    ).to_dataset(inherit=False)
        converted = xr.DataTree.from_dict(constructor)
        converted.attrs["imagetool_workspace_schema_version"] = 3
        return converted

    @staticmethod
    def _tree_item_child_by_key(
        item: QtWidgets.QTreeWidgetItem | None, key: str
    ) -> QtWidgets.QTreeWidgetItem | None:
        if item is None:
            return None
        for i in range(item.childCount()):
            child = item.child(i)
            if (
                child is not None
                and child.data(0, QtCore.Qt.ItemDataRole.UserRole) == key
            ):
                return child
        return None

    def _restore_workspace_layout(
        self, manifest: Mapping[str, typing.Any] | None
    ) -> None:
        layout = None if manifest is None else manifest.get("manager_layout")
        self._manager._metadata_editor.restore_layout_payload(
            layout.get("metadata_editor") if isinstance(layout, dict) else None
        )
        if not isinstance(layout, dict):
            return

        _qt_state.restore_qt_window_state(self._manager, layout.get("window_state"))

        main_splitter = erlab.interactive.utils._qt_bytearray_from_base64(
            layout.get("main_splitter")
        )
        if main_splitter is not None:
            self._manager.main_splitter.restoreState(main_splitter)

        right_splitter = erlab.interactive.utils._qt_bytearray_from_base64(
            layout.get("right_splitter")
        )
        if right_splitter is not None:
            self._manager.right_splitter.restoreState(right_splitter)

    def _restore_workspace_option_overrides(
        self, manifest: Mapping[str, typing.Any] | None
    ) -> None:
        if manifest is None:
            return
        payload = manifest.get("interactive_option_overrides")
        if not isinstance(payload, dict):
            self._manager._set_workspace_option_overrides({}, mark_dirty=False)
            return
        try:
            state = workspace_format.WorkspaceOptionOverridesState.model_validate(
                payload
            )
        except Exception:
            logger.warning(
                "Ignoring invalid workspace interactive option overrides",
                exc_info=True,
            )
            self._manager._set_workspace_option_overrides({}, mark_dirty=False)
            return
        self._manager._set_workspace_option_overrides(state.overrides, mark_dirty=False)

    def _explorer_loader_state(
        self,
    ) -> tuple[dict[str, dict[str, typing.Any]], dict[str, dict[str, typing.Any]]]:
        loader_kwargs = self._controller._loader_state.explorer_loader_kwargs_by_name
        loader_extensions = (
            self._controller._loader_state.explorer_loader_extensions_by_name
        )
        return (
            {str(name): dict(kwargs) for name, kwargs in loader_kwargs.items()},
            {
                str(name): dict(extensions)
                for name, extensions in loader_extensions.items()
            },
        )

    def _restore_acquisition_context(
        self, manifest: Mapping[str, typing.Any] | None
    ) -> None:
        payload = None if manifest is None else manifest.get("acquisition_context")
        self._manager._acquisition_context.restore_state_payload(payload)

    def _restore_workspace_loader_state(
        self,
        manifest: Mapping[str, typing.Any] | None,
        *,
        apply_explorer: bool = True,
    ) -> None:
        if manifest is None:
            return
        payload = manifest.get("loader_state")
        if not isinstance(payload, dict):
            return
        try:
            state = workspace_format.WorkspaceLoaderState.model_validate(payload)
        except Exception:
            logger.warning("Ignoring invalid workspace loader state", exc_info=True)
            return

        manager_loader_kwargs = _deserialize_workspace_loader_kwargs(
            state.manager_loader_kwargs_by_filter,
            scope="manager",
        )
        manager_loader_extensions = {
            str(name): dict(extensions)
            for name, extensions in state.manager_loader_extensions_by_filter.items()
        }
        explorer_kwargs = _deserialize_workspace_loader_kwargs(
            state.explorer_loader_kwargs_by_name,
            scope="Data Explorer",
        )
        explorer_extensions = {
            str(name): dict(extensions)
            for name, extensions in state.explorer_loader_extensions_by_name.items()
        }
        runtime_state = workspace_format.WorkspaceLoaderState(
            recent_directory=state.recent_directory,
            recent_name_filter=state.recent_name_filter,
            manager_loader_kwargs_by_filter=manager_loader_kwargs,
            manager_loader_extensions_by_filter=manager_loader_extensions,
            explorer_loader_kwargs_by_name=explorer_kwargs,
            explorer_loader_extensions_by_name=explorer_extensions,
        )

        self._manager._recent_directory = state.recent_directory
        self._manager._recent_name_filter = state.recent_name_filter
        self._manager._recent_loader_kwargs_by_filter = manager_loader_kwargs
        self._manager._recent_loader_extensions_by_filter = manager_loader_extensions
        self._controller._loader_state = runtime_state
        self._manager._sync_shared_loader_state(
            explorer_kwargs,
            explorer_extensions,
            apply_explorer=apply_explorer,
        )

    def _restore_standalone_apps_state(
        self, manifest: Mapping[str, typing.Any] | None
    ) -> None:
        payload = {} if manifest is None else manifest.get("standalone_apps", {})
        if not isinstance(payload, dict):
            return
        try:
            state = workspace_format.StandaloneAppsState.model_validate(payload)
        except Exception:
            logger.warning("Ignoring invalid standalone app state", exc_info=True)
            return

        restored_states: dict[str, dict[str, typing.Any]] = {}
        for key, app_state in state.apps.items():
            if key not in self._manager._standalone_app_specs:
                continue
            validated = self._controller._validated_standalone_app_state(key, app_state)
            if validated is not None:
                restored_states[key] = validated

        for key in set(self._manager._standalone_app_specs) - set(restored_states):
            self._manager._close_standalone_app(key)
            self._manager._standalone_app_pending_states.pop(key, None)

        for key, app_state in restored_states.items():
            self._manager._standalone_app_pending_states[key] = app_state
            window_state = _qt_state.parse_qt_window_state(
                app_state.get("window_state")
            )
            if window_state is not None and window_state.visible:
                widget = self._manager._ensure_standalone_app(key)
                self._manager._apply_standalone_app_state(key, widget, app_state)
            else:
                widget = self._manager._standalone_app_windows.get(key)
                if widget is not None and erlab.interactive.utils.qt_is_valid(widget):
                    self._manager._apply_standalone_app_state(key, widget, app_state)

    def _workspace_rebind_data_for_uid(
        self,
        fname: str | os.PathLike[str],
        uid: str,
        *,
        chunks: typing.Any,
        payload_path: str | None = None,
    ) -> xr.DataArray:
        ds = workspace_arrays.open_workspace_dataset(
            fname,
            payload_path or self._workspace_payload_path_for_uid(fname, uid),
            chunks=chunks,
        )
        try:
            ds = workspace_format._restore_workspace_dataset_attrs(ds)
            data_name: Hashable
            if _persistence_constants.ITOOL_DATA_NAME in ds.data_vars:
                data_name = _persistence_constants.ITOOL_DATA_NAME
            else:
                data_name = next(iter(ds.data_vars))
            name = ds.attrs.get("itool_name", "")
            name = None if name == "" else name
            return ds[data_name].rename(name).copy(deep=False)
        finally:
            ds.close()

    def _workspace_manifest_for_path(
        self,
        fname: str | os.PathLike[str],
    ) -> Mapping[str, typing.Any] | None:
        state = self._manager._workspace_state
        if state.saved_manifest is not None and pathlib.Path(fname) == state.path:
            return state.saved_manifest
        manifest = None
        store = self._controller._workspace_store
        if (
            store is not None
            and not store.closed
            and store.path == pathlib.Path(fname).resolve()
        ):
            with contextlib.suppress(Exception):
                manifest = store.current_generation().manifest
        if manifest is None:
            with contextlib.suppress(Exception):
                _, manifest = workspace_arrays._read_workspace_metadata(fname)
        return manifest

    def _workspace_payload_path_for_uid(
        self,
        fname: str | os.PathLike[str],
        uid: str,
    ) -> str:
        manifest = self._workspace_manifest_for_path(fname)
        if (
            payload := workspace_format._find_workspace_payload(manifest, uid)
        ) is not None:
            return payload[1]
        return self._controller.saving._workspace_payload_path(uid)

    def _workspace_data_backing_snapshot(
        self,
    ) -> dict[str, tuple[str, tuple[str, ...]]]:
        snapshot: dict[str, tuple[str, tuple[str, ...]]] = {}
        for node in self._manager._tool_graph.nodes.values():
            if not node.is_imagetool:
                continue
            kind, source_paths = node.persistence_data_backing()
            if kind is not None:
                snapshot[node.uid] = (kind, source_paths)
        return snapshot

    def _rebind_workspace_backed_imagetools(
        self,
        fname: str | os.PathLike[str],
        *,
        targets: Iterable[int | str] | None = None,
        chunks: typing.Any = _WORKSPACE_REBIND_KEEP_CHUNKS,
        backing_snapshot: Mapping[str, tuple[str, tuple[str, ...]]] | None = None,
        old_workspace_path: str | os.PathLike[str] | None = None,
        exclude_uids: Collection[str] = frozenset(),
    ) -> None:
        pending: list[
            tuple[
                _ManagedWindowNode,
                typing.Any,
                str,
                typing.Any,
            ]
        ] = []
        if targets is None:
            nodes = [
                node
                for node in self._manager._tool_graph.nodes.values()
                if node.is_imagetool and node.imagetool is not None
            ]
        else:
            nodes = []
            for target in targets:
                node = self._manager._node_for_target(target)
                if node.is_imagetool and node.imagetool is not None:
                    nodes.append(node)
        for node in sorted(
            nodes,
            key=lambda node: self._controller.saving._workspace_node_path(node.uid),
        ):
            tool = node.imagetool
            if tool is None:
                continue
            if node.uid in exclude_uids:
                continue
            if node.pending_workspace_memory_payload is not None:
                continue
            rebind_chunks: typing.Any
            if backing_snapshot is not None:
                backing = backing_snapshot.get(node.uid)
                if backing is None:
                    continue
                kind, source_paths = backing
                if kind == "memory":
                    continue
                if kind == "file_lazy":
                    old_path = workspace_arrays._normalized_file_path(
                        old_workspace_path
                    )
                    if old_path is None or old_path not in source_paths:
                        continue
                rebind_chunks = {} if kind == "dask" else None
            else:
                rebind_chunks = chunks
                if rebind_chunks is _WORKSPACE_REBIND_KEEP_CHUNKS:
                    rebind_chunks = {} if tool.slicer_area.data_chunked else None
            pending.append(
                (
                    node,
                    copy.deepcopy(tool.slicer_area._slicer_state(include_filter=False)),
                    node.name,
                    rebind_chunks,
                )
            )
        if not pending:
            return
        manifest = self._workspace_manifest_for_path(fname)
        payload_paths = workspace_format._workspace_manifest_payload_paths(manifest)
        with self._controller._workspace_load_context():
            for node, state, name, chunks in pending:
                tool = node.imagetool
                if tool is None:
                    continue
                slicer_area = tool.slicer_area
                data = self._workspace_rebind_data_for_uid(
                    fname,
                    node.uid,
                    chunks=chunks,
                    payload_path=payload_paths.get(node.uid)
                    or self._controller.saving._workspace_payload_path(node.uid),
                )
                slicer_area._install_data(data, auto_compute=False)
                slicer_area._set_state(
                    state,
                    filter_checkpoint=self._manager._operations.filter_checkpoint(
                        node.uid
                    ),
                )
                node._set_name(name, manual=False)
                self._controller._sync_node_workspace_sources(node)

    def _salvage_workspace_images(
        self,
        access: _WorkspaceDocumentAccess,
        profiler: _WorkspaceLoadProfiler,
        images: list[dict[str, typing.Any]],
    ) -> bool:
        """Open only independent source arrays from a damaged document."""
        answer = QtWidgets.QMessageBox.question(
            self._manager,
            "Recover ImageTool data?",
            "No complete save was found. Open the available ImageTool data "
            "without calculation history, display filters or attached tools? "
            "Use Save As to keep the recovered data in a separate file.",
            QtWidgets.QMessageBox.StandardButton.Yes
            | QtWidgets.QMessageBox.StandardButton.Cancel,
            QtWidgets.QMessageBox.StandardButton.Cancel,
        )
        if answer != QtWidgets.QMessageBox.StandardButton.Yes:
            return False

        def load() -> bool:
            read_image = self.pending._workspace_imagetool_source_data_from_payload
            with (
                self._controller._workspace_load_context(),
                self._workspace_node_load(
                    replace=True,
                    workspace_path=access.path,
                    manifest=None,
                    profiler=profiler,
                ),
            ):
                self._install_extension_scripts(_WorkspaceScriptState(), replace=True)
                for entry in images:
                    try:
                        with workspace_arrays.open_workspace_dataset(
                            access.path, entry["payload_path"], chunks={}
                        ) as ds:
                            attrs = (
                                workspace_format._restore_workspace_manifest_attrs(
                                    entry["payload_attrs"]
                                )
                                if "payload_attrs" in entry
                                else ds.attrs
                            )
                            data = read_image(
                                ds,
                                attrs=attrs,
                                data_role="source",
                                name=workspace_format._decode_workspace_attr_text(
                                    attrs.get("itool_name")
                                ),
                                source_input_ndim=attrs.get(
                                    "manager_node_source_input_ndim"
                                ),
                            )
                            self._manager.add_imagetool(
                                ImageTool(data, _in_manager=True, auto_compute=False),
                                show=False,
                            )
                    except Exception as exc:
                        self._record_skipped_workspace_node(entry["path"], exc)
                if not self._manager.ntools:
                    self._raise_no_workspace_windows_loaded()
                self._restore_workspace_metadata(None)
            return True

        self._controller._load_with_code_trust(
            untrusted_document_trust(), replace=True, load=load
        )
        state = self._manager._workspace_state
        state.save_as_only = True
        state.degraded_reasons = ("Recovered ImageTool source arrays",)
        self._controller._associate_loaded_workspace_file(
            access.path,
            workspace_format._current_workspace_schema_version(),
            workspace_access=access,
            rebind_data=False,
        )
        return self._finish_workspace_file_load(True)

    def _load_workspace_file(
        self,
        fname: str | os.PathLike[str],
        *,
        replace: bool,
        associate: bool,
        mark_dirty: bool,
        select: bool,
        native: bool = True,
    ) -> bool:
        _require_itws_workspace_path(fname, _WORKSPACE_LOAD_SUFFIX_ERROR)
        if replace and self._manager._workspace_state.save_in_progress:
            self._manager._status_bar.showMessage(
                "Workspace save in progress; open after it finishes", 3000
            )
            return False
        previous_missing_colormaps = self._missing_workspace_colormaps
        previous_skipped_nodes = self._skipped_workspace_nodes
        self._missing_workspace_colormaps = []
        self._skipped_workspace_nodes = []
        profiler = _WorkspaceLoadProfiler(fname)
        nodes_before_load = frozenset(self._manager._tool_graph.nodes)

        def _remember_associated_metadata(
            path: pathlib.Path, manifest: dict[str, typing.Any] | None
        ) -> None:
            state = self._manager._workspace_state
            if state.path is None:
                return
            if state.path != path or state.schema_version != schema_version:
                # Legacy association can publish a converted document at another
                # path. Cache that committed manifest, not the original one.
                store = self._controller._workspace_store
                if store is None:
                    return
                manifest = store.current_generation().manifest
            state.saved_manifest = manifest
            state.saved_extension_object_ids = (
                frozenset()
                if manifest is None
                else workspace_storage._existing_workspace_object_ids(
                    state.path,
                    workspace_store.WorkspaceStore.manifest_extension_object_ids(
                        manifest
                    ),
                )
            )

        try:
            with self._controller._workspace_document_access_context(fname) as access:
                with profiler.stage("metadata read"):
                    workspace_storage._recover_workspace_transactions(access.path)
                    before_read = access.path.stat()
                    try:
                        attrs, generation = workspace_arrays._read_workspace_header(
                            access.path
                        )
                    except workspace_store.NoValidGenerationError:
                        if not replace or not associate or select:
                            raise
                        with workspace_arrays._open_workspace_h5_file_for_read(
                            access.path
                        ) as file:
                            images = workspace_store.WorkspaceStore.recoverable_images(
                                file
                            )
                        if not images:
                            raise
                        return self._salvage_workspace_images(access, profiler, images)
                    # Recovery can select a released save after a failed migration.
                    schema_version = (
                        workspace_format._workspace_schema_version_from_attrs(attrs)
                        if generation is None
                        else generation.manifest["schema_version"]
                    )

                owned_store = None
                if (
                    associate
                    and schema_version
                    >= _persistence_constants.WORKSPACE_LEGACY_SCHEMA_VERSION
                    and workspace_store.WorkspaceStore.active(access.path) is None
                ):
                    owned_store = workspace_store.WorkspaceStore(access.path)
                    if generation is not None:
                        owned_store.remember_objects(generation, before_read)
                manifest: dict[str, typing.Any] | None
                try:
                    if generation is not None:
                        # Restore can remap IDs. Keep the verified copy private.
                        current_manifest = copy.deepcopy(generation.manifest)
                        selected_paths: set[str] | None = None
                        if select:
                            with profiler.stage("selection dialog setup"):
                                dialog = _ChooseFromWorkspaceManifestDialog(
                                    self._manager, current_manifest
                                )
                            if dialog.exec() != QtWidgets.QDialog.DialogCode.Accepted:
                                return self._finish_workspace_file_load(False)
                            selected_paths = dialog.selected_paths()
                        incoming_extension_state = self._prepare_extension_scripts(
                            access.path,
                            current_manifest,
                            selected_paths=selected_paths,
                        )
                        incoming_trust = self._controller._loaded_workspace_code_trust(
                            access.path,
                            current_manifest,
                            selected_paths=selected_paths,
                        )
                        loaded = self._controller._load_with_code_trust(
                            incoming_trust,
                            replace=replace,
                            load=lambda: self._from_h5py_workspace_file(
                                access.path,
                                current_manifest,
                                replace=replace,
                                mark_dirty=mark_dirty,
                                selected_paths=selected_paths,
                                profiler=profiler,
                                incoming_extension_state=incoming_extension_state,
                            ),
                        )
                        manifest = current_manifest
                    else:
                        with profiler.stage("metadata read"):
                            tree = workspace_arrays.open_workspace_datatree(
                                access.path, chunks=None
                            )
                            schema_version, manifest = (
                                workspace_format._workspace_file_metadata_from_attrs(
                                    tree.attrs
                                )
                            )
                        incoming_trust = self._controller._legacy_workspace_code_trust(
                            access.path
                        )
                        loaded = self._controller._load_with_code_trust(
                            incoming_trust,
                            replace=replace,
                            load=lambda: self._from_datatree(
                                tree,
                                replace=replace,
                                mark_dirty=mark_dirty,
                                select=select,
                                workspace_file_path=access.path,
                                profiler=profiler,
                            ),
                        )
                        if replace:
                            self._manager._workspace_state.save_as_only = False
                            self._manager._workspace_state.degraded_reasons = ()
                    if loaded and associate:
                        if self._skipped_workspace_nodes:
                            # A reader failure can leave useful data in a window
                            # that this installation could not restore.
                            state = self._manager._workspace_state
                            state.save_as_only = True
                            state.degraded_reasons += (
                                "Some windows could not be loaded",
                            )
                        self._controller._associate_loaded_workspace_file(
                            access.path,
                            schema_version,
                            native=native,
                            workspace_access=access,
                            rebind_data=generation is None,
                        )
                        _remember_associated_metadata(
                            access.path,
                            generation.manifest if generation is not None else manifest,
                        )
                        if replace:
                            self._restore_workspace_option_overrides(manifest)
                            self._restore_workspace_loader_state(
                                manifest, apply_explorer=False
                            )
                    if loaded and generation is not None:
                        self._manager._extensions.notify_unavailable_workspace_requirements()
                    if not self._finish_workspace_file_load(loaded):
                        return False
                    nodes = self._manager._tool_graph.nodes
                    for uid, node in nodes.items():
                        if replace or uid not in nodes_before_load:
                            self._controller._sync_node_workspace_sources(node)
                    if associate and replace and not select:
                        self._controller.saving._bind_display_base(generation)
                    return True
                finally:
                    if (
                        owned_store is not None
                        and self._controller._workspace_store is not owned_store
                    ):
                        owned_store.close()
        finally:
            self._missing_workspace_colormaps = previous_missing_colormaps
            self._skipped_workspace_nodes = previous_skipped_nodes

    def _prepare_extension_scripts(
        self,
        workspace_path: pathlib.Path,
        manifest: Mapping[str, typing.Any],
        *,
        selected_paths: set[str] | None,
    ) -> _WorkspaceScriptState:
        """Read document-owned script metadata and bytes without importing code."""
        selected_uids: set[str] | None = None
        manifest_paths = {
            str(path)
            for entry in workspace_format._iter_workspace_manifest_node_entries(
                manifest
            )
            if isinstance((path := entry.get("path")), str)
        }
        if selected_paths is not None and not manifest_paths.issubset(selected_paths):
            selected_uids = {
                str(uid)
                for entry in workspace_format._iter_workspace_manifest_node_entries(
                    manifest
                )
                if entry.get("path") in selected_paths
                and isinstance((uid := entry.get("uid")), str)
            }

        validated_script_names: dict[str, str] = {}

        def reserve_script_name(script_name: str) -> None:
            key = _script_name_key(script_name)
            previous = validated_script_names.setdefault(key, script_name)
            if previous != script_name:
                raise ValueError(
                    "workspace scripts have ambiguous filenames: "
                    f"{previous!r} and {script_name!r}"
                )

        def read_embedded_object(
            object_id: str,
        ) -> tuple[bytes, str | None]:
            try:
                workspace_store.WorkspaceStore.object_path(object_id)
                return workspace_storage._read_workspace_blob(workspace_path, object_id)
            except Exception as exc:
                raise ValueError(
                    f"Could not read embedded extension source {object_id!r}"
                ) from exc

        raw_requirements = manifest.get("extension_requirements", [])
        if not isinstance(raw_requirements, list):
            raise TypeError("Workspace extension requirements must be a list")
        all_requirements = tuple(
            _WorkspaceScriptRequirement.model_validate(raw) for raw in raw_requirements
        )

        raw_sources = manifest.get("embedded_extension_sources", [])
        if not isinstance(raw_sources, list):
            raise TypeError("Workspace embedded extension sources must be a list")
        all_sources = tuple(
            workspace_format._WorkspaceEmbeddedScriptEntry.model_validate(raw)
            for raw in raw_sources
        )

        for script_name in (
            *(item.script_name for item in all_requirements),
            *(item.script_name for item in all_sources),
        ):
            reserve_script_name(script_name)

        requirements: list[_WorkspaceScriptRequirement] = []
        referenced_sources: set[tuple[str, str]] = set()
        for requirement in all_requirements:
            if selected_uids is not None:
                selected_references = tuple(
                    uid for uid in requirement.referencing_nodes if uid in selected_uids
                )
                if not selected_references:
                    continue
                requirement = requirement.model_copy(
                    update={"referencing_nodes": selected_references}
                )
            requirements.append(requirement)
            referenced_sources.add((requirement.script_name, requirement.source_hash))

        verified_sources: dict[
            tuple[str, str],
            tuple[workspace_format._WorkspaceEmbeddedScriptEntry, bytes],
        ] = {}
        explicit_sources: set[tuple[str, str]] = set()
        for entry in all_sources:
            key = (entry.script_name, entry.source_hash)
            if selected_uids is not None and key not in referenced_sources:
                continue
            if key in verified_sources:
                raise ValueError(f"Duplicate embedded extension source for {key!r}")
            source, kind = read_embedded_object(entry.object_id)
            if kind != "extension-python-source-v1":
                raise ValueError(
                    f"Embedded extension source {entry.object_id!r} has an "
                    f"unsupported object kind {kind!r}"
                )
            if hashlib.sha256(source).hexdigest() != entry.source_hash:
                raise ValueError(
                    f"Embedded extension source {entry.object_id!r} does not match "
                    "its hash"
                )
            verified_sources[key] = (entry, source)
            if key not in referenced_sources:
                explicit_sources.add(key)

        return _WorkspaceScriptState(
            requirements,
            verified_sources=verified_sources,
            explicit_sources=explicit_sources,
        )

    def _install_extension_scripts(
        self,
        incoming_state: _WorkspaceScriptState,
        *,
        replace: bool,
    ) -> bool:
        """Install one parsed script state after outgoing nodes are removed."""
        scripts = self._manager._workspace_state.extension_scripts
        previous = scripts.copy()
        if replace:
            scripts.replace(incoming_state)
        else:
            scripts.merge(incoming_state)
        self._manager._extensions._reconcile_persisted_workspace_requirements()

        unavailable = [
            item
            for item in self._manager._extensions.resolved_workspace_requirements(
                include_current=False
            )
            if item.state != "ready"
        ]
        if not replace:
            return scripts != previous
        self._manager._workspace_state.save_as_only = bool(unavailable)
        reasons = [
            f"{item.requirement.script_name}: {item.state}" for item in unavailable
        ]
        self._manager._workspace_state.degraded_reasons = tuple(reasons)
        return scripts != previous
