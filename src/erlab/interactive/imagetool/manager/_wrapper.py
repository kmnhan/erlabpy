"""Managed window nodes shown in ImageToolManager."""

from __future__ import annotations

from erlab._provenance._code import _replace_code_identifiers
from erlab._provenance._model import (
    ScriptInput,
    ScriptInputDataRole,
    ToolProvenanceSpec,
    _ProvenanceDisplayRow,
    compose_display_provenance,
    mark_promoted_1d_source,
    parse_tool_provenance_spec,
    require_live_source_spec,
    script,
)
from erlab._provenance._operations import (
    ChunkOperation,
    ImageToolSelectionSourceBinding,
)
from erlab._provenance._trust import remap_script_input_provenance
from erlab.interactive import _persistence_constants

__all__ = ["_ImageToolWrapper", "_ManagedWindowNode"]

import contextlib
import datetime
import functools
import json
import keyword
import logging
import math
import pathlib
import typing
import uuid
import weakref
from dataclasses import dataclass

import numpy as np
import xarray as xr
from qtpy import QtCore, QtGui, QtWidgets

import erlab
import erlab.interactive.imagetool.manager._workspace._arrays as workspace_arrays
from erlab._provenance._checkpoint import checkpoint_data, has_deferred_variables
from erlab._provenance._files import (
    _default_load_source_name,
    _deserialize_loader_kwargs,
    _file_path_stem,
    _load_source_details_from_file,
    _load_source_details_from_provenance,
    _LoadFunc,
    _LoadSourceDetails,
    _parse_serialized_file_data_selection,
    _registered_local_callable_loader,
)
from erlab.interactive.imagetool._mainwindow import ImageTool
from erlab.interactive.imagetool.manager._node_change import _ManagedNodeChange
from erlab.interactive.imagetool.manager._revision_history import history_rows
from erlab.interactive.imagetool.manager._revisions import (
    _script_input_revision_ids,
    _spec_revision_ids,
    requires_legacy_replay_source,
)
from erlab.interactive.imagetool.manager._source_labels import script_input_source_label
from erlab.interactive.imagetool.manager._widgets import _curve_preview_data

if typing.TYPE_CHECKING:
    import os
    from collections.abc import Callable, Iterator, Mapping, Sequence

    from erlab._provenance._graph import DisplayFilter, ToolRequest
    from erlab._provenance._model import ToolOutputEdit, ToolProvenanceOperation
    from erlab._provenance._replay import ReplayGraph
    from erlab.interactive.imagetool.manager._mainwindow import ImageToolManager
    from erlab.interactive.imagetool.manager._widgets import _WorkspaceDocumentAccess
    from erlab.interactive.imagetool.slicer import ArraySlicer
    from erlab.interactive.imagetool.viewer import ImageSlicerArea
    from erlab.interactive.utils import ToolWindow, _ToolInputState


logger = logging.getLogger(__name__)


class _ManagedWindowCloseRejected(RuntimeError):
    """A managed window rejected a requested close."""


def _current_added_time() -> datetime.datetime:
    return datetime.datetime.now().astimezone().replace(microsecond=0)


def _coerce_added_time(
    value: datetime.datetime | str | bytes | None, *, node_uid: str | None = None
) -> datetime.datetime:
    if value is None:
        return _current_added_time()
    if isinstance(value, bytes):
        try:
            value = value.decode()
        except UnicodeDecodeError:
            logger.warning(
                "Ignoring invalid saved manager added timestamp for node %s",
                node_uid,
                exc_info=True,
            )
            return _current_added_time()
    if isinstance(value, str):
        try:
            value = datetime.datetime.fromisoformat(value)
        except ValueError:
            logger.warning(
                "Ignoring invalid saved manager added timestamp for node %s",
                node_uid,
                exc_info=True,
            )
            return _current_added_time()
    if not isinstance(value, datetime.datetime):
        logger.warning(
            "Ignoring invalid saved manager added timestamp for node %s",
            node_uid,
        )
        return _current_added_time()
    if value.tzinfo is None or value.utcoffset() is None:
        logger.warning(
            "Ignoring invalid saved manager added timestamp for node %s",
            node_uid,
        )
        return _current_added_time()
    return value.replace(microsecond=0)


def _format_added_time(value: datetime.datetime) -> str:
    return value.astimezone().strftime("%Y-%m-%d %H:%M:%S %Z (%z)")


def _coerce_note(value: str | bytes | None) -> str:
    if value is None:
        return ""
    if isinstance(value, bytes):
        try:
            return value.decode()
        except UnicodeDecodeError:
            logger.warning("Ignoring invalid saved manager note", exc_info=True)
            return ""
    if isinstance(value, str):
        return value
    logger.warning(
        "Ignoring invalid saved manager note of type %s", type(value).__name__
    )
    return ""


def _preview_from_imagetool(
    imagetool: ImageTool | None,
    fallback_ratio: float,
    fallback_pixmap: QtGui.QPixmap,
) -> tuple[float, QtGui.QPixmap]:
    if imagetool is None:
        return fallback_ratio, fallback_pixmap

    slicer_area = imagetool.slicer_area
    slicer_area._update_if_delayed()
    try:
        main_image = slicer_area.main_image
    except RuntimeError:
        return fallback_ratio, fallback_pixmap

    if not erlab.interactive.utils.qt_is_valid(main_image):
        return fallback_ratio, fallback_pixmap

    view_box = main_image.getViewBox()
    if not erlab.interactive.utils.qt_is_valid(view_box):
        return fallback_ratio, fallback_pixmap

    vb_rect = view_box.rect()
    width = vb_rect.width()
    height = vb_rect.height()
    if width <= 0 or height <= 0:
        return fallback_ratio, fallback_pixmap

    cursor = slicer_area.current_cursor
    if not 0 <= cursor < len(main_image.slicer_data_items):
        return fallback_ratio, fallback_pixmap

    image_item = main_image.slicer_data_items[cursor]
    if not erlab.interactive.utils.qt_is_valid(image_item):
        return fallback_ratio, fallback_pixmap

    try:
        pixmap = image_item.getPixmap()
    except RuntimeError:
        return fallback_ratio, fallback_pixmap

    if pixmap is None or pixmap.isNull():
        return fallback_ratio, fallback_pixmap

    return height / width, pixmap.transformed(QtGui.QTransform().scale(1.0, -1.0))


def _preview_curve_from_imagetool(
    imagetool: ImageTool | None,
) -> tuple[np.ndarray, np.ndarray] | None:
    if imagetool is None:
        return None
    slicer_area = imagetool.slicer_area
    slicer_area._update_if_delayed()
    try:
        main_image = slicer_area.main_image
    except RuntimeError:
        return None

    if not erlab.interactive.utils.qt_is_valid(main_image):
        return None
    cursor = slicer_area.current_cursor
    if not 0 <= cursor < len(main_image.slicer_data_items):
        return None

    data_item = main_image.slicer_data_items[cursor]
    if not erlab.interactive.utils.qt_is_valid(data_item):
        return None

    if main_image.is_image:
        image = getattr(data_item, "image", None)
        if image is None:
            return None
        image_values = np.asarray(image)
        if image_values.ndim != 2 or image_values.size == 0:
            return None
        non_singleton_axes = tuple(
            axis for axis, size in enumerate(image_values.shape) if size != 1
        )
        if len(non_singleton_axes) != 1:
            return None
        y_values = image_values.reshape(-1)
        image_axis = non_singleton_axes[0]
        axis_dims = (
            tuple(reversed(main_image.axis_dims))
            if 0 in main_image.display_axis
            else main_image.axis_dims
        )
        if image_axis >= len(axis_dims):
            return _curve_preview_data(
                np.arange(y_values.size, dtype=np.float64), y_values
            )
        dim = axis_dims[image_axis]
        x_values = None
        if dim is not None:
            with contextlib.suppress(TypeError, ValueError, RuntimeError):
                coord_values = slicer_area.array_slicer.values_of_dim(dim)
                if len(coord_values) == y_values.size:
                    x_values = coord_values
        if x_values is None:
            x_values = np.arange(y_values.size, dtype=np.float64)
        return _curve_preview_data(x_values, y_values)

    try:
        x_values, y_values = data_item.getData()
    except (AttributeError, RuntimeError, TypeError, ValueError):
        return None
    if x_values is None or y_values is None:
        return None
    return _curve_preview_data(x_values, y_values)


@dataclass(frozen=True)
class _MetadataField:
    label: str
    value: str
    monospace: bool = False
    wrap: bool = False
    details: _LoadSourceDetails | None = None


@dataclass(frozen=True)
class _NodeProvenanceOwnerSnapshot:
    """Exact provenance state owned by one managed node.

    A ToolWindow owns its live and pending named inputs. Pending ToolWindow payloads
    own the serialized input copy. The managed node owns all other source and
    displayed provenance. Keeping these values in one snapshot makes a script
    identity change atomic across those owners.
    """

    imagetool: ImageTool | None
    tool_window: ToolWindow | None
    pending_payload: tuple[pathlib.Path, str] | None
    pending_payload_kind: typing.Literal["imagetool", "tool"] | None
    node_source_spec: ToolProvenanceSpec | None
    node_provenance_spec: ToolProvenanceSpec | None
    tool_input_state: _ToolInputState | None
    pending_payload_attrs: dict[str, typing.Any] | None
    workspace_tool_data_references: dict[str, dict[str, typing.Any]]
    node_legacy_source_history_id: str | None
    node_revision_ids_by_role: dict[ScriptInputDataRole, tuple[str, str]]


def _format_chunk_summary(data: xr.DataArray) -> str:
    chunks = data.chunks
    if chunks is None:
        return "In memory"

    parts: list[str] = []
    for dim, dim_chunks in zip(data.dims, chunks, strict=True):
        if all(chunk == dim_chunks[0] for chunk in dim_chunks):
            chunk_text = str(dim_chunks[0])
        else:
            chunk_text = ", ".join(str(chunk) for chunk in dim_chunks)
        parts.append(f"{dim}={chunk_text}")
    return "; ".join(parts)


def _dataarray_name(data: xr.DataArray | None) -> str:
    if data is None or data.name is None:
        return ""
    name = str(data.name)
    return "" if name.strip() == "" else name


def _normalize_dataarray_name(name: str) -> str | None:
    return None if name.strip() == "" else name


def _append_unique_path(paths: list[pathlib.Path], path: str | pathlib.Path) -> None:
    normalized = pathlib.Path(path).expanduser()
    with contextlib.suppress(OSError, RuntimeError):
        normalized = normalized.resolve(strict=False)
    if normalized not in paths:
        paths.append(normalized)


def _compact_file_suffix(paths: Sequence[pathlib.Path]) -> str:
    if not paths:
        return ""
    stems = tuple(dict.fromkeys(_file_path_stem(path) for path in paths))
    if len(stems) <= 2:
        return f" ({', '.join(stems)})"
    return f" ({', '.join(stems[:2])}, +{len(stems) - 2})"


class _ManagedWindowNode(QtCore.QObject):
    """A recursively managed window node in ImageToolManager."""

    _source_state_type = typing.Literal["fresh", "stale", "unavailable"]

    def __init__(
        self,
        manager: ImageToolManager,
        uid: str,
        parent_uid: str | None,
        window: QtWidgets.QWidget | None,
        *,
        window_kind: typing.Literal["imagetool", "tool"] | None = None,
        name: str | None = None,
        provenance_spec: ToolProvenanceSpec | None = None,
        source_spec: ToolProvenanceSpec | None = None,
        source_binding: ImageToolSelectionSourceBinding | None = None,
        source_auto_update: bool = False,
        source_state: _source_state_type = "fresh",
        output_id: str | None = None,
        replay_source_data: xr.DataArray | None = None,
        snapshot_token: str | None = None,
        source_snapshot_token: str | None = None,
        created_time: datetime.datetime | str | bytes | None = None,
        note: str | bytes | None = None,
    ) -> None:
        super().__init__(manager)
        self._manager = weakref.ref(manager)
        self.uid = uid
        self.parent_uid = parent_uid
        self._recent_geometry: QtCore.QByteArray | None = None
        self._has_been_shown = False
        self._created_time = _coerce_added_time(created_time, node_uid=uid)

        self._childtools: dict[str, QtWidgets.QWidget] = {}
        self._childtool_indices: list[str] = []

        self._imagetool: ImageTool | None = None
        self._tool_window: erlab.interactive.utils.ToolWindow | None = None
        self._tool_window_destroyed_callback: Callable[..., None] | None = None
        if window_kind is None:
            if window is None:
                raise TypeError("window_kind is required when window is None")
            window_kind = "imagetool" if isinstance(window, ImageTool) else "tool"
        self._window_kind = window_kind
        self._name = (
            name
            if name is not None
            else ("" if window is None else window.windowTitle())
        )

        self._source_spec: ToolProvenanceSpec | None = None
        self._source_binding: ImageToolSelectionSourceBinding | None = None
        self._provenance_spec: ToolProvenanceSpec | None = None
        self._replay_source_data = (
            None if replay_source_data is None else replay_source_data.copy(deep=False)
        )
        self._workspace_sources: dict[pathlib.Path, _WorkspaceDocumentAccess] = {}
        self._workspace_reference_datasets: dict[
            tuple[pathlib.Path, str], xr.Dataset
        ] = {}
        self._workspace_tool_data_references: dict[str, dict[str, typing.Any]] = {}
        self._source_state: _ManagedWindowNode._source_state_type = "fresh"
        self._source_auto_update: bool = False
        self._output_id: str | None = None
        self._derivation_display_rows_cache: (
            tuple[
                tuple[int, ...],
                tuple[_ProvenanceDisplayRow, ...],
            ]
            | None
        ) = None
        self._provenance_revision = 0
        self._derivation_display_rows_generation = 0
        self._tool_provenance_revision_key: (
            tuple[ToolWindow[typing.Any], int] | None
        ) = None
        self._tool_provenance_spec_cache: dict[
            bool,
            tuple[ToolWindow[typing.Any], int, ToolProvenanceSpec | None],
        ] = {}
        self._info_text_cache: str | None = None
        self._preview_image_cache: tuple[str, tuple[float, QtGui.QPixmap]] | None = None
        self._suspend_descendant_signal_propagation: bool = False
        self._pending_workspace_payload: tuple[pathlib.Path, str] | None = None
        self._pending_workspace_payload_kind: (
            typing.Literal["imagetool", "tool"] | None
        ) = None
        self._pending_workspace_payload_attrs: dict[str, typing.Any] | None = None
        # For remapped sources, map each live UID to the one in the pending file.
        self.pending_workspace_source_uids: dict[str, str] | None = None
        self._pending_workspace_metadata_cache: (
            tuple[
                tuple[typing.Literal["imagetool", "tool"], tuple[pathlib.Path, str]],
                str,
                int | None,
            ]
            | None
        ) = None
        self._pending_workspace_preview_cache: (
            tuple[
                tuple[typing.Literal["imagetool", "tool"], tuple[pathlib.Path, str]],
                tuple[float, QtGui.QPixmap] | None,
            ]
            | None
        ) = None
        self._pending_workspace_curve_cache: (
            tuple[
                tuple[typing.Literal["imagetool"], tuple[pathlib.Path, str]],
                tuple[np.ndarray, np.ndarray] | None,
            ]
            | None
        ) = None
        self._pending_workspace_link_slicer_cache: (
            tuple[tuple[pathlib.Path, str], str, ArraySlicer] | None
        ) = None
        self._workspace_link_key: str | None = None
        self._workspace_link_colors: bool = True
        self._snapshot_token = (
            str(snapshot_token) if snapshot_token else uuid.uuid4().hex
        )
        self._source_snapshot_token = (
            str(source_snapshot_token)
            if source_snapshot_token
            else self._snapshot_token
        )
        self._legacy_source_history_id: str | None = None
        self._revision_ids_by_role: dict[ScriptInputDataRole, tuple[str, str]] = {}
        self._note = _coerce_note(note)
        self._suspend_snapshot_token_updates = True

        self.window = window
        try:
            if source_spec is not None or source_binding is not None:
                self.set_source_binding(
                    source_spec,
                    source_binding=source_binding,
                    provenance_spec=provenance_spec,
                    auto_update=source_auto_update,
                    state=source_state,
                )
            elif output_id is not None:
                self.set_output_binding(
                    output_id,
                    provenance_spec=provenance_spec,
                    auto_update=source_auto_update,
                    state=source_state,
                )
            elif provenance_spec is not None:
                self.set_detached_provenance(
                    provenance_spec,
                    replay_source_data=replay_source_data,
                )
            elif isinstance(window, ImageTool) and window._provenance_spec is not None:
                # Once the window is attached, its public history can already
                # refer to this graph entry, for example during promotion.
                self.set_detached_provenance(
                    window._provenance_spec,
                    replay_source_data=replay_source_data,
                )
        finally:
            self._suspend_snapshot_token_updates = False

    @property
    def manager(self) -> ImageToolManager:
        manager = self._manager()
        if manager:
            return manager
        raise LookupError("Parent was destroyed")

    @property
    def is_imagetool(self) -> bool:
        return self._window_kind == "imagetool"

    def _close_window_for_detach(self, window: QtWidgets.QWidget) -> bool:
        """Request a close without changing the managed node on rejection."""
        delete_on_close = window.testAttribute(
            QtCore.Qt.WidgetAttribute.WA_DeleteOnClose
        )
        destroyed_callback = (
            self._tool_window_destroyed_callback
            if self._tool_window is window
            else None
        )
        destroyed_callback_disconnected = False
        if destroyed_callback is not None:
            try:
                window.destroyed.disconnect(destroyed_callback)
            except (TypeError, RuntimeError):
                pass
            else:
                self._tool_window_destroyed_callback = None
                destroyed_callback_disconnected = True
        manager = self._manager()
        if manager is not None:
            manager._retain_window_until_destroyed(window)
        try:
            window.setAttribute(QtCore.Qt.WidgetAttribute.WA_DeleteOnClose)
            accepted = window.close()
        except Exception:
            if not erlab.interactive.utils.qt_is_valid(window):
                if manager is not None:
                    manager._release_retired_window(window)
                return True
            window.setAttribute(
                QtCore.Qt.WidgetAttribute.WA_DeleteOnClose,
                delete_on_close,
            )
            if manager is not None:
                manager._release_retired_window(window)
            if destroyed_callback_disconnected and destroyed_callback is not None:
                window.destroyed.connect(destroyed_callback)
                self._tool_window_destroyed_callback = destroyed_callback
            raise
        window_valid = erlab.interactive.utils.qt_is_valid(window)
        if accepted or not window_valid:
            if not window_valid and manager is not None:
                manager._release_retired_window(window)
            return True
        window.setAttribute(
            QtCore.Qt.WidgetAttribute.WA_DeleteOnClose,
            delete_on_close,
        )
        if manager is not None:
            manager._release_retired_window(window)
        if destroyed_callback_disconnected and destroyed_callback is not None:
            window.destroyed.connect(destroyed_callback)
            self._tool_window_destroyed_callback = destroyed_callback
        return False

    def _detach_tool_window(
        self,
        window: erlab.interactive.utils.ToolWindow | None = None,
    ) -> erlab.interactive.utils.ToolWindow | None:
        old = self.tool_window if window is None else window
        if old is None:
            return None
        destroyed_callback = self._tool_window_destroyed_callback
        self._tool_window = None
        self._tool_window_destroyed_callback = None
        self._tool_provenance_revision_key = None
        self._close_workspace_reference_datasets()
        manager = self._manager()
        if manager is not None:
            with contextlib.suppress(Exception):
                manager._unregister_interaction_window(old)
        if not erlab.interactive.utils.qt_is_valid(old):
            return old
        with contextlib.suppress(Exception):
            old.sigInfoChanged.disconnect(self._handle_tool_info_changed)
        with contextlib.suppress(Exception):
            old.sigStateChanged.disconnect(self._handle_tool_state_changed)
        if old._uses_graph():
            old._managed_calculation = None
        else:
            with contextlib.suppress(Exception):
                old.sigDataChanged.disconnect(self._handle_tool_data_changed)
        old._managed_output_edit = None
        with contextlib.suppress(Exception):
            old.sigProvenanceChanged.disconnect(self._handle_tool_provenance_changed)
        with contextlib.suppress(Exception):
            old._sigInputStateChanged.disconnect(self._set_source_state)
        with contextlib.suppress(Exception):
            old._sigSourceRefreshAborted.disconnect(
                self._handle_tool_source_refresh_aborted
            )
        if destroyed_callback is not None:
            with contextlib.suppress(Exception):
                old.destroyed.disconnect(destroyed_callback)
        with contextlib.suppress(Exception):
            old.removeEventFilter(self)
        with contextlib.suppress(Exception):
            old._set_managed_source_update_dialog(None)
        with contextlib.suppress(Exception):
            old._set_managed_source_reload(None)
        with contextlib.suppress(Exception):
            old._set_managed_secondary_window_callback(None)
        with contextlib.suppress(Exception):
            old._set_managed_reveal_callback(None)
        with contextlib.suppress(Exception):
            old._set_input_resolver(None)
        return old

    @property
    def window(self) -> QtWidgets.QWidget | None:
        if self.is_imagetool:
            return self.imagetool
        return self.tool_window

    @window.setter
    def window(self, value: QtWidgets.QWidget | None) -> None:
        previous_type_badge = self.type_badge_text
        if value is not None:
            value_is_imagetool = isinstance(value, ImageTool)
            if value_is_imagetool != self.is_imagetool:
                raise TypeError(
                    f"Managed node {self.uid!r} cannot change its window type"
                )
            manager = self._manager()
            if manager is not None and manager._tool_graph.nodes.get(self.uid) is self:
                value_is_figure = (
                    not value_is_imagetool
                    and typing.cast(
                        "erlab.interactive.utils.ToolWindow", value
                    ).manager_collection
                    == "figures"
                )
                if value_is_figure != manager._tool_graph.is_figure_uid(self.uid):
                    raise TypeError(
                        f"Managed node {self.uid!r} cannot change its collection"
                    )
        old_window = self.window
        if old_window is value:
            return
        if old_window is not None:
            try:
                close_accepted = self._close_window_for_detach(old_window)
            except Exception as error:
                logger.exception("Managed window %r failed to close", self.uid)
                raise _ManagedWindowCloseRejected(
                    f"Managed window {self.uid!r} failed to close"
                ) from error
            if not close_accepted:
                raise _ManagedWindowCloseRejected(
                    f"Managed window {self.uid!r} rejected close"
                )
        self._invalidate_tool_provenance_spec_cache()
        self._invalidate_info_text_cache()
        self._invalidate_preview_image_cache()
        if isinstance(old_window, ImageTool):
            self._detach_imagetool(close=False, window=old_window)
            self._close_workspace_reference_datasets()
        elif old_window is not None:
            self._detach_tool_window(
                typing.cast("erlab.interactive.utils.ToolWindow", old_window)
            )

        if value is None:
            self._sync_manager_window_reference()
            self._notify_info_and_type_badge_change(previous_type_badge)
            return

        if value.isVisible():
            self._has_been_shown = True
            self._recent_geometry = value.saveGeometry()

        if isinstance(value, ImageTool):
            value.slicer_area._take_manager_ownership()
            self._window_kind = "imagetool"
            self._imagetool = value
            value._managed_node = weakref.ref(self)
            self._tool_window = None
            self.manager._workspace_controller._configure_imagetool_code_trust(
                value,
                node_getter=lambda: self,
            )
            self.manager._install_workspace_save_shortcut(value)
            self.manager._register_interaction_window(value)
            if self._provenance_spec is not None or self._source_spec is not None:
                value.set_provenance_spec(self._provenance_spec or self._source_spec)
            value.installEventFilter(self)
            value.sigTitleChanged.connect(self.update_title)
            value.slicer_area.sigHistoryChanged.connect(
                self._handle_imagetool_state_changed
            )
            value.slicer_area.sigDisplayedLayoutChanged.connect(
                self._handle_imagetool_displayed_layout_changed
            )
            value.slicer_area.sigDataEdited.connect(self._handle_imagetool_data_edited)
            value.slicer_area.sigSourceDataChanged.connect(
                self._handle_imagetool_source_data_changed
            )
            value.slicer_area.sigDataBackingChanged.connect(
                self._handle_imagetool_backing_changed
            )
            value.slicer_area.sigSourceDataReplaced.connect(
                self._handle_source_data_replaced
            )
            value.slicer_area.sigDisplayedProvenanceChanged.connect(
                self._handle_imagetool_provenance_changed
            )
            value.remove_act.setVisible(True)
            value._set_managed_reveal_callback(self.reveal_in_manager)
            for plot in value.slicer_area._materialized_axes():
                plot.ensure_manager_figure_actions()
            self._sync_manager_window_reference()
            self._notify_info_and_type_badge_change(previous_type_badge)
            return

        tool = typing.cast("erlab.interactive.utils.ToolWindow", value)
        self._window_kind = "tool"
        self._tool_window = tool
        # This tool can now finish deferred work at save time.
        self.manager._workspace_state.binding_generation += 1
        self._tool_provenance_revision_key = (tool, tool.provenance_revision)
        self._imagetool = None
        # Approval may restore and normalize an accepted report immediately.
        self.bind_managed_calculation()
        self.manager._workspace_controller._configure_tool_code_trust(
            tool,
            location_getter=lambda: (
                self.manager._workspace_controller.saving._workspace_node_path_for_node(
                    self,
                )
            ),
        )
        self.manager._install_workspace_save_shortcut(tool)
        self.manager._register_interaction_window(tool)
        tool.installEventFilter(self)
        tool.sigInfoChanged.connect(self._handle_tool_info_changed)
        tool.sigStateChanged.connect(self._handle_tool_state_changed)
        if not tool._uses_graph():
            tool.sigDataChanged.connect(self._handle_tool_data_changed)
        tool._managed_output_edit = self._handle_output_settings_changed
        tool.sigProvenanceChanged.connect(self._handle_tool_provenance_changed)
        tool._sigSourceRefreshAborted.connect(self._handle_tool_source_refresh_aborted)
        tool._sigInputStateChanged.connect(self._set_source_state)
        self._tool_window_destroyed_callback = functools.partial(
            self._handle_tool_window_destroyed,
            tool,
        )
        tool.destroyed.connect(self._tool_window_destroyed_callback)
        tool._set_managed_source_update_dialog(self.show_source_update_dialog)
        tool._set_managed_source_reload(
            self.reload_source_data,
            self.can_reload_source_data,
            self.reload_unavailable_reason,
        )
        tool._set_managed_secondary_window_callback(
            self._configure_tool_secondary_window
        )
        tool._set_managed_reveal_callback(self.reveal_in_manager)
        for secondary_window, _title in tool._managed_secondary_windows():
            self._configure_tool_secondary_window(secondary_window)
        self._sync_manager_window_reference()
        self._notify_info_and_type_badge_change(previous_type_badge)

    def _sync_manager_window_reference(self) -> None:
        manager = self._manager()
        if manager is None or manager._tool_graph.nodes.get(self.uid) is not self:
            return
        manager._tool_graph.update_node_window_reference(self)

    def bind_managed_calculation(self) -> None:
        """Attach the editor to the active graph, including after a failed Open."""
        tool = self.tool_window
        if tool is not None and tool._uses_graph():
            operations = self.manager._operations
            tool._managed_calculation = erlab.interactive.utils._ManagedCalculation(
                self.uid,
                operations.graph,
                operations.revisions,
                self._handle_tool_data_changed,
            )

    def _notify_change(self, change: _ManagedNodeChange) -> None:
        manager = self._manager()
        if manager is None or not erlab.interactive.utils.qt_is_valid(manager):
            return
        manager._tool_graph.notify_node_change(self.uid, change)

    def _notify_info_and_type_badge_change(
        self,
        previous_type_badge: str | None,
    ) -> None:
        change = _ManagedNodeChange.INFO
        if self.type_badge_text != previous_type_badge:
            change |= _ManagedNodeChange.PRESENTATION | _ManagedNodeChange.DEPENDENTS
        self._notify_change(change)

    def _workspace_reference_dataset(
        self,
        key: tuple[pathlib.Path, str],
        opener: Callable[[], xr.Dataset],
    ) -> xr.Dataset:
        try:
            return self._workspace_reference_datasets[key]
        except KeyError:
            dataset = opener()
            self._workspace_reference_datasets[key] = dataset
            return dataset

    def _adopt_workspace_reference_datasets(
        self, datasets: Mapping[tuple[pathlib.Path, str], xr.Dataset]
    ) -> None:
        for key, dataset in datasets.items():
            previous = self._workspace_reference_datasets.get(key)
            if previous is not None and previous is not dataset:
                with contextlib.suppress(Exception):
                    previous.close()
            self._workspace_reference_datasets[key] = dataset

        self.manager._workspace_controller._sync_node_workspace_sources(self)

    def _set_workspace_tool_data_references(
        self, references: Mapping[str, Mapping[str, typing.Any]]
    ) -> None:
        self.manager._workspace_state.binding_generation += 1
        self._workspace_tool_data_references = {
            variable_name: dict(reference)
            for variable_name, reference in references.items()
        }

    def _replace_workspace_reference_datasets(
        self, datasets: Mapping[tuple[pathlib.Path, str], xr.Dataset]
    ) -> None:
        previous = self._workspace_reference_datasets
        self._workspace_reference_datasets = dict(datasets)
        retained = {
            id(dataset) for dataset in self._workspace_reference_datasets.values()
        }
        for dataset in previous.values():
            if id(dataset) not in retained:
                with contextlib.suppress(Exception):
                    dataset.close()

        self.manager._workspace_controller._sync_node_workspace_sources(self)

    def _close_workspace_reference_datasets(self) -> None:
        datasets = tuple(self._workspace_reference_datasets.values())
        self._workspace_reference_datasets.clear()
        self._workspace_tool_data_references.clear()
        for dataset in datasets:
            with contextlib.suppress(Exception):
                dataset.close()

    def _configure_tool_secondary_window(self, window: QtWidgets.QWidget) -> None:
        manager = self._manager()
        if manager is None or not erlab.interactive.utils.qt_is_valid(manager):
            return
        manager._install_workspace_save_shortcut(window)
        manager._register_interaction_window(window)
        if manager._tool_graph.nodes.get(self.uid) is self:
            manager._set_node_window_modified(
                self.uid,
                self.uid
                in (
                    manager._workspace_state.dirty_added
                    | manager._workspace_state.dirty_data
                    | manager._workspace_state.dirty_state
                ),
            )

    def reveal_in_manager(self) -> bool:
        """Reveal this node in its manager window."""
        manager = self._manager()
        if manager is None or not erlab.interactive.utils.qt_is_valid(manager):
            return False
        if manager._tool_graph.nodes.get(self.uid) is not self:
            return False
        return manager.reveal_nodes((self.uid,))

    def _handle_tool_window_destroyed(
        self,
        expected: erlab.interactive.utils.ToolWindow,
        _obj: QtCore.QObject | None = None,
    ) -> None:
        if self._tool_window is not expected:
            return
        self._tool_window = None
        self._tool_provenance_revision_key = None
        self._tool_provenance_spec_cache.clear()
        self._tool_window_destroyed_callback = None
        self._close_workspace_reference_datasets()
        manager = self._manager()
        if manager is None or not erlab.interactive.utils.qt_is_valid(manager):
            return
        manager._unregister_interaction_window(expected)
        if manager._tool_graph.nodes.get(self.uid) is not self:
            return
        manager._remove_childtool(self.uid)

    def _detach_imagetool(
        self,
        *,
        close: bool = True,
        unlink: bool = True,
        window: ImageTool | None = None,
    ) -> ImageTool | None:
        old = self.imagetool if window is None else window
        if old is None:
            return None
        if close and not self._close_window_for_detach(old):
            return None
        self._imagetool = None
        old._managed_node = None
        manager = self._manager()
        if manager is not None:
            with contextlib.suppress(Exception):
                manager._unregister_interaction_window(old)
        if not erlab.interactive.utils.qt_is_valid(old):
            return old
        if unlink:
            with contextlib.suppress(Exception):
                old.slicer_area.unlink()
        with contextlib.suppress(Exception):
            old.removeEventFilter(self)
        with contextlib.suppress(Exception):
            old.sigTitleChanged.disconnect(self.update_title)
        with contextlib.suppress(Exception):
            old.slicer_area.sigHistoryChanged.disconnect(
                self._handle_imagetool_state_changed
            )
        with contextlib.suppress(Exception):
            old.slicer_area.sigDisplayedLayoutChanged.disconnect(
                self._handle_imagetool_displayed_layout_changed
            )
        with contextlib.suppress(Exception):
            old.slicer_area.sigDataEdited.disconnect(self._handle_imagetool_data_edited)
        with contextlib.suppress(Exception):
            old.slicer_area.sigSourceDataChanged.disconnect(
                self._handle_imagetool_source_data_changed
            )
        with contextlib.suppress(Exception):
            old.slicer_area.sigDataBackingChanged.disconnect(
                self._handle_imagetool_backing_changed
            )
        with contextlib.suppress(Exception):
            old.slicer_area.sigSourceDataReplaced.disconnect(
                self._handle_source_data_replaced
            )
        with contextlib.suppress(Exception):
            old.slicer_area.sigDisplayedProvenanceChanged.disconnect(
                self._handle_imagetool_provenance_changed
            )
        with contextlib.suppress(Exception):
            old.slicer_area._set_stored_code_authorizer(None)
        with contextlib.suppress(Exception):
            old.slicer_area._in_manager = False
        with contextlib.suppress(Exception):
            old._set_managed_reveal_callback(None)
        return old

    def take_window(self) -> QtWidgets.QWidget | None:
        """Detach the current ImageTool window without closing it."""
        if self.tool_window is not None:
            raise TypeError("Window transfer is only supported for ImageTool nodes")
        return self._detach_imagetool(close=False, unlink=False)

    @property
    def imagetool(self) -> ImageTool | None:
        if self._imagetool is not None and not erlab.interactive.utils.qt_is_valid(
            self._imagetool
        ):
            self._imagetool = None
        return self._imagetool

    @property
    def tool_window(self) -> erlab.interactive.utils.ToolWindow | None:
        if self._tool_window is not None and not erlab.interactive.utils.qt_is_valid(
            self._tool_window
        ):
            self._tool_window = None
            self._tool_provenance_revision_key = None
            self._tool_provenance_spec_cache.clear()
        return self._tool_window

    @property
    def slicer_area(self) -> ImageSlicerArea:
        if self.imagetool is None:
            raise ValueError("ImageTool is not available")
        return self.imagetool.slicer_area

    @property
    def pending_workspace_memory_payload(self) -> tuple[pathlib.Path, str] | None:
        if self._pending_workspace_payload_kind != "imagetool":
            return None
        return self._pending_workspace_payload

    @property
    def pending_workspace_tool_payload(self) -> tuple[pathlib.Path, str] | None:
        if self._pending_workspace_payload_kind != "tool":
            return None
        return self._pending_workspace_payload

    @property
    def pending_workspace_payload_kind(
        self,
    ) -> typing.Literal["imagetool", "tool"] | None:
        return self._pending_workspace_payload_kind

    @property
    def pending_workspace_payload(self) -> tuple[pathlib.Path, str] | None:
        return self._pending_workspace_payload

    @property
    def pending_workspace_payload_attrs(self) -> dict[str, typing.Any] | None:
        if self._pending_workspace_payload_attrs is None:
            return None
        return dict(self._pending_workspace_payload_attrs)

    def _tool_input_metadata(self) -> tuple[tuple[ScriptInput, ...], str | None]:
        """Return live or deferred canonical ToolWindow input metadata."""
        if not self.is_imagetool and (
            inputs := self.manager._operations.graph.tracked_inputs(self.uid)
        ):
            from erlab._provenance._document import tool_input_descriptions

            return tool_input_descriptions(inputs)
        if self.tool_window is not None:
            return self.tool_window.script_inputs, self.tool_window.primary_input
        if (
            self._pending_workspace_payload_kind != "tool"
            or self._pending_workspace_payload_attrs is None
        ):
            return (), None
        return erlab.interactive.utils.ToolWindow._saved_script_input_metadata(
            self._pending_workspace_payload_attrs
        )

    @property
    def tool_script_inputs(self) -> tuple[ScriptInput, ...]:
        """Return live or deferred canonical inputs for a ToolWindow node."""
        return self._tool_input_metadata()[0]

    @property
    def dependency_inputs(self) -> tuple[ScriptInput, ...]:
        """Return the input bindings that the native graph does not supply."""
        if not self.is_imagetool and self.manager._operations.graph.owns_inputs(
            self.uid
        ):
            return ()
        if self.is_imagetool:
            spec = self.persistence_provenance_spec
            return () if spec is None else spec.replay_inputs
        if not self.manager._tool_graph.is_figure_uid(self.uid):
            return self.tool_script_inputs

        # Figures select sources through enabled plotting operations. Read the
        # recipe even when the figure window has not yet been opened.
        if (tool := self.tool_window) is not None:
            from erlab.interactive._figurecomposer import FigureComposerTool

            if not isinstance(tool, FigureComposerTool):
                return self.tool_script_inputs
            document = tool._document
        else:
            from erlab.interactive._figurecomposer._model._document import (
                FigureDocument,
            )
            from erlab.interactive._figurecomposer._source_storage import (
                workspace_figure_recipe,
            )

            recipe = workspace_figure_recipe(self.pending_workspace_payload_attrs or {})
            if recipe is None:
                return self.tool_script_inputs
            document = FigureDocument(recipe)
        used = document.direct_sources_used_by_recipe(
            enabled_only=True, executable_only=True
        )
        required = set(document.source_dependency_names(used))
        return tuple(
            item
            for source in document.recipe.sources
            if source.name in required
            and (item := source.to_script_input()) is not None
        )

    @property
    def active_tool_script_inputs(self) -> tuple[ScriptInput, ...]:
        """Return ToolWindow inputs retained by accepted or pending work."""
        tool = self.tool_window
        return self.tool_script_inputs if tool is None else tool.active_script_inputs

    @property
    def tool_primary_input(self) -> str | None:
        """Return the primary input for a live or deferred ToolWindow node."""
        return self._tool_input_metadata()[1]

    def update_pending_workspace_payload_attrs(
        self, attrs: Mapping[str, typing.Any]
    ) -> None:
        if self._pending_workspace_payload is None:
            return
        previous_type_badge = self.type_badge_text
        self._pending_workspace_payload_attrs = dict(attrs)
        self._invalidate_info_text_cache()
        self._pending_workspace_metadata_cache = None
        self._pending_workspace_preview_cache = None
        self._pending_workspace_curve_cache = None
        self._notify_info_and_type_badge_change(previous_type_badge)
        self._notify_change(_ManagedNodeChange.DEPENDENCY_INDEX)

    def set_pending_workspace_payload(
        self,
        kind: typing.Literal["imagetool", "tool"],
        workspace_path: str | os.PathLike[str],
        payload_path: str,
        payload_attrs: Mapping[str, typing.Any] | None = None,
    ) -> None:
        previous_type_badge = self.type_badge_text
        self._clear_pending_workspace_link_slicer_cache()
        self._invalidate_info_text_cache()
        self._invalidate_preview_image_cache()
        self._pending_workspace_payload_kind = kind
        self._pending_workspace_payload = (
            pathlib.Path(workspace_path),
            payload_path.strip("/"),
        )
        self._pending_workspace_payload_attrs = (
            None if payload_attrs is None else dict(payload_attrs)
        )
        if kind == "tool":
            graph = self.manager._operations.graph
            if self.uid in graph and (
                variables := graph.entry(self.uid).report_variables
            ):
                graph.rebind_tool_report(
                    self.uid,
                    functools.partial(
                        self.manager._workspace_controller.loading._load_report,
                        self._pending_workspace_payload,
                        variables,
                    ),
                )
        self.pending_workspace_source_uids = None
        self._pending_workspace_metadata_cache = None
        self._pending_workspace_preview_cache = None
        self._pending_workspace_curve_cache = None
        self.manager._workspace_controller._sync_node_workspace_sources(self)
        self._notify_info_and_type_badge_change(previous_type_badge)
        self._notify_change(_ManagedNodeChange.DEPENDENCY_INDEX)

    def set_pending_workspace_memory_payload(
        self,
        workspace_path: str | os.PathLike[str],
        payload_path: str,
        payload_attrs: Mapping[str, typing.Any] | None = None,
    ) -> None:
        self.set_pending_workspace_payload(
            "imagetool",
            workspace_path,
            payload_path,
            payload_attrs=payload_attrs,
        )

    def _clear_pending_workspace_link_slicer_cache(self) -> None:
        cache = self._pending_workspace_link_slicer_cache
        self._pending_workspace_link_slicer_cache = None
        if cache is not None and erlab.interactive.utils.qt_is_valid(cache[2]):
            cache[2].deleteLater()

    def clear_pending_workspace_payload(self) -> None:
        previous_type_badge = self.type_badge_text
        self._clear_pending_workspace_link_slicer_cache()
        self._invalidate_info_text_cache()
        self._invalidate_preview_image_cache()
        self._pending_workspace_payload = None
        self._pending_workspace_payload_kind = None
        self._pending_workspace_payload_attrs = None
        self.pending_workspace_source_uids = None
        self._pending_workspace_metadata_cache = None
        self._pending_workspace_preview_cache = None
        self._pending_workspace_curve_cache = None
        self.manager._workspace_controller._sync_node_workspace_sources(self)
        self._notify_info_and_type_badge_change(previous_type_badge)

    def materialize_pending_workspace_payload(self) -> bool:
        if self._pending_workspace_payload is None:
            return True
        return self.manager._materialize_pending_workspace_payload(self)

    def _pending_workspace_preview_for_kind(
        self,
        kind: typing.Literal["imagetool", "tool"],
        renderer: Callable[[_ManagedWindowNode], tuple[float, QtGui.QPixmap] | None]
        | None = None,
    ) -> tuple[float, QtGui.QPixmap] | None:
        pending = (
            self.pending_workspace_memory_payload
            if kind == "imagetool"
            else self.pending_workspace_tool_payload
        )
        if pending is None:
            return None
        cache_key = (kind, pending)
        if (
            self._pending_workspace_preview_cache is not None
            and self._pending_workspace_preview_cache[0] == cache_key
        ):
            return self._pending_workspace_preview_cache[1]
        if renderer is None:
            return None
        preview = renderer(self)
        self._pending_workspace_preview_cache = (cache_key, preview)
        return preview

    def pending_workspace_preview_image(self) -> tuple[float, QtGui.QPixmap] | None:
        return self._pending_workspace_preview_for_kind(
            "imagetool", self.manager._pending_workspace_imagetool_preview_image
        )

    def cached_pending_workspace_preview_image(
        self,
    ) -> tuple[float, QtGui.QPixmap] | None:
        return self._pending_workspace_preview_for_kind("imagetool")

    def pending_workspace_preview_curve(self) -> tuple[np.ndarray, np.ndarray] | None:
        pending = self.pending_workspace_memory_payload
        if pending is None:
            return None
        cache_key: tuple[typing.Literal["imagetool"], tuple[pathlib.Path, str]] = (
            "imagetool",
            pending,
        )
        if (
            self._pending_workspace_curve_cache is not None
            and self._pending_workspace_curve_cache[0] == cache_key
        ):
            return self._pending_workspace_curve_cache[1]
        preview = self.manager._pending_workspace_imagetool_preview_curve(self)
        self._pending_workspace_curve_cache = (cache_key, preview)
        return preview

    def pending_workspace_tool_preview_image(
        self,
    ) -> tuple[float, QtGui.QPixmap] | None:
        return self._pending_workspace_preview_for_kind(
            "tool", self.manager._pending_workspace_tool_preview_image
        )

    def cached_pending_workspace_tool_preview_image(
        self,
    ) -> tuple[float, QtGui.QPixmap] | None:
        return self._pending_workspace_preview_for_kind("tool")

    @property
    def workspace_link_key(self) -> str | None:
        return self._workspace_link_key

    @property
    def workspace_link_colors(self) -> bool:
        return self._workspace_link_colors

    @property
    def workspace_linked(self) -> bool:
        if self.imagetool is not None and self.slicer_area.is_linked:
            return True
        return self._workspace_link_key is not None

    def set_workspace_link_state(self, key: str, *, link_colors: bool) -> None:
        if self._workspace_link_key != key:
            self.manager._invalidate_workspace_link_color_cache()
        if (
            self._workspace_link_key != key
            or self._workspace_link_colors != link_colors
        ):
            self.manager._workspace_state.binding_generation += 1
        self._workspace_link_key = key
        self._workspace_link_colors = bool(link_colors)

    def clear_workspace_link_state(self) -> None:
        if self._workspace_link_key is not None:
            self.manager._workspace_state.binding_generation += 1
            self.manager._invalidate_workspace_link_color_cache()
        self._workspace_link_key = None
        self._workspace_link_colors = True

    @property
    def name(self) -> str:
        if self.imagetool is not None:
            return _dataarray_name(self.slicer_area._data)
        if self.tool_window is not None:
            return self.tool_window._tool_display_name or self.tool_window.windowTitle()
        return self._name

    @name.setter
    def name(self, name: str) -> None:
        self._set_name(name, manual=True)

    def _set_name(self, name: str, *, manual: bool) -> None:
        name_changed = name != self.name
        if self.tool_window is not None:
            self.tool_window._tool_display_name = name
            if name_changed:
                self._notify_change(
                    _ManagedNodeChange.PRESENTATION | _ManagedNodeChange.DEPENDENTS
                )
            self.manager._mark_node_state_dirty(self.uid)
            return
        if self.imagetool is not None:
            if name_changed and self.uid in self.manager._operations.graph:
                from erlab._provenance._operations import RenameOperation

                operation = RenameOperation(name=_normalize_dataarray_name(name))
                with self.manager._operations.authored_edit(
                    self, operation, input_role="source"
                ):
                    self._rename_imagetool_data(name, record_provenance=manual)
            else:
                self._rename_imagetool_data(name, record_provenance=manual)
            return
        self._name = name
        self._invalidate_info_text_cache()
        self._pending_workspace_metadata_cache = None
        self._pending_workspace_preview_cache = None
        self._pending_workspace_curve_cache = None
        if name_changed:
            self._notify_change(
                _ManagedNodeChange.PRESENTATION | _ManagedNodeChange.DEPENDENTS
            )
        self.manager._mark_node_state_dirty(self.uid)

    def _rename_imagetool_data(self, name: str, *, record_provenance: bool) -> None:
        if self.imagetool is None:
            return
        slicer_area = self.slicer_area
        data_name = _normalize_dataarray_name(name)
        if data_name == slicer_area._data.name or (
            data_name is not None and name == self.name
        ):
            self.imagetool.setWindowTitle(self.label_text)
            return
        slicer_area._data = slicer_area._data.rename(data_name)
        slicer_area.array_slicer.set_array(
            slicer_area.array_slicer._obj.rename(data_name), validate=False
        )
        if slicer_area._accepted_filter_data is not None:
            slicer_area._accepted_filter_data = (
                slicer_area._accepted_filter_data.rename(data_name)
            )
        if record_provenance:
            self._record_data_rename_provenance(data_name)
        displayed_matches_source = self.snapshot_token == self.source_snapshot_token
        self._advance_snapshot_token(defer_refresh=True)
        if not displayed_matches_source:
            self._advance_displayed_snapshot_token(defer_refresh=True)
        self._invalidate_info_text_cache()
        self.imagetool.setWindowTitle(self.label_text)
        self._notify_change(
            _ManagedNodeChange.PRESENTATION | _ManagedNodeChange.DEPENDENTS
        )
        self.manager._mark_node_state_dirty(self.uid)

    def _record_data_rename_provenance(self, name: str | None) -> None:
        spec = self.provenance_spec
        if spec is not None:
            self._provenance_spec = spec.append_final_rename(name)
            if self.imagetool is not None:
                self.imagetool.set_provenance_spec(self._provenance_spec)
        if self._source_spec is not None:
            self._source_spec = require_live_source_spec(
                self._source_spec.append_final_rename(name)
            )
        self._mark_provenance_changed()

    def _file_label_paths(self) -> tuple[pathlib.Path, ...]:
        paths: list[pathlib.Path] = []
        if self.imagetool is not None and self.slicer_area._file_path is not None:
            _append_unique_path(paths, self.slicer_area._file_path)
        key = self.manager._operations.current_history(self)
        for path in self.manager._provenance_revisions.file_paths(
            key or self.provenance_spec
        ):
            _append_unique_path(paths, path)
        return tuple(paths)

    @property
    def file_suffix_text(self) -> str:
        return _compact_file_suffix(self._file_label_paths())

    @property
    def base_label_text(self) -> str:
        return self.name

    @property
    def label_text(self) -> str:
        return self.base_label_text

    @property
    def display_text(self) -> str:
        return self.label_text if self.is_imagetool else self.name

    @property
    def type_badge_text(self) -> str | None:
        if self.tool_window is not None:
            return self.tool_window.tool_name
        if self.pending_workspace_tool_payload is not None:
            attrs = self.pending_workspace_payload_attrs or {}
            tool_name = attrs.get("tool_name")
            if isinstance(tool_name, bytes):
                with contextlib.suppress(UnicodeDecodeError):
                    tool_name = tool_name.decode()
            if isinstance(tool_name, str) and tool_name:
                return tool_name
            qualname = attrs.get("tool_cls_qualname")
            if isinstance(qualname, bytes):
                with contextlib.suppress(UnicodeDecodeError):
                    qualname = qualname.decode()
            if isinstance(qualname, str) and qualname:
                return qualname.rsplit(":", maxsplit=1)[-1].rsplit(".", maxsplit=1)[-1]
        return None

    @property
    def info_text(self) -> str:
        if self.tool_window is not None:
            if self._info_text_cache is None:
                self._info_text_cache = self.tool_window.info_text
            return erlab.interactive.utils._apply_qt_accent_color(self._info_text_cache)
        pending_info, _ = self._pending_workspace_info()
        if pending_info is not None:
            return pending_info
        if self._info_text_cache is None:
            data = self._metadata_data()
            if data is None:
                return ""
            data = erlab.utils.array.sort_coord_order(data)
            self._info_text_cache = erlab.utils.formatting.format_darr_html(
                data,
                show_size=False,
            )
        return erlab.interactive.utils._apply_qt_accent_color(self._info_text_cache)

    def _invalidate_info_text_cache(self) -> None:
        self._info_text_cache = None

    def _pending_workspace_info(self) -> tuple[str | None, int | None]:
        pending = self._pending_workspace_payload
        kind = self._pending_workspace_payload_kind
        if pending is None or kind is None:
            return None, None
        cache_key = (kind, pending)
        if (
            self._pending_workspace_metadata_cache is not None
            and self._pending_workspace_metadata_cache[0] == cache_key
        ):
            return (
                self._pending_workspace_metadata_cache[1],
                self._pending_workspace_metadata_cache[2],
            )
        text, data_size = self.manager._pending_workspace_info(self)
        if text is not None:
            self._pending_workspace_metadata_cache = (cache_key, text, data_size)
        return text, data_size

    @property
    def created_time(self) -> datetime.datetime:
        return self._created_time

    @property
    def note(self) -> str:
        return self._note

    @note.setter
    def note(self, value: str) -> None:
        if not isinstance(value, str):
            raise TypeError("note must be a string")
        if value == self._note:
            return
        self._note = value
        self._notify_change(_ManagedNodeChange.ROW)

    @property
    def has_note(self) -> bool:
        return bool(self._note.strip())

    @property
    def added_time_iso(self) -> str:
        return self._created_time.isoformat(timespec="seconds")

    @property
    def added_time_display(self) -> str:
        return _format_added_time(self._created_time)

    def _metadata_data(self) -> xr.DataArray | None:
        if self.imagetool is not None:
            if self.pending_workspace_memory_payload is not None:
                return None
            return self.slicer_area.displayed_data
        if self.tool_window is not None:
            with contextlib.suppress(NotImplementedError, RuntimeError):
                return self.tool_window.tool_data
        return None

    def _load_source_details(
        self,
        *,
        flush_deferred_restore: bool = True,
    ) -> _LoadSourceDetails | None:
        if self.imagetool is not None:
            file_path = self.slicer_area._file_path
            if file_path is not None:
                return _load_source_details_from_file(
                    file_path,
                    self.slicer_area._load_func,
                    source_input_dtype=self._load_source_input_dtype(),
                )
        provenance_spec = self.manager._operations.history_spec(
            self, passive=not flush_deferred_restore
        )
        if provenance_spec is not None and provenance_spec.file_load_source is not None:
            return _load_source_details_from_provenance(
                provenance_spec.file_load_source
            )
        return self._pending_workspace_load_source_details()

    def _pending_workspace_load_source_details(self) -> _LoadSourceDetails | None:
        attrs = self._pending_workspace_payload_attrs
        if attrs is None:
            return None
        raw_state = attrs.get("itool_state")
        if isinstance(raw_state, bytes):
            with contextlib.suppress(UnicodeDecodeError):
                raw_state = raw_state.decode()
        if not isinstance(raw_state, str):
            return None
        try:
            state = typing.cast("dict[str, typing.Any]", json.loads(raw_state))
        except Exception:
            return None
        file_path = state.get("file_path")
        if not isinstance(file_path, str):
            return None
        load_func = state.get("load_func")
        return _load_source_details_from_file(
            pathlib.Path(file_path),
            self._load_func_from_serialized_state(load_func),
            source_input_dtype=self._load_source_input_dtype(),
        )

    @staticmethod
    def _load_func_from_serialized_state(
        load_func: typing.Any,
    ) -> _LoadFunc | None:
        if not isinstance(load_func, list | tuple) or len(load_func) != 3:
            return None
        fn, kwargs, selection = load_func
        if not isinstance(fn, str) or not isinstance(kwargs, dict):
            return None
        try:
            selection = _parse_serialized_file_data_selection(selection)
            restored_kwargs = _deserialize_loader_kwargs(kwargs)
        except Exception:
            return None
        if fn in erlab.io.loaders:
            return fn, restored_kwargs, selection
        if func_obj := _registered_local_callable_loader(fn):
            return func_obj, restored_kwargs, selection
        return None

    def load_source_code(self, *, assign: str = "data") -> str | None:
        details = self._load_source_details()
        if details is None or details.load_code is None:
            return None
        if not erlab.utils.misc._is_valid_identifier(assign):
            raise ValueError("assign must be a valid Python identifier")
        if assign == "data":
            return details.load_code
        try:
            return _replace_code_identifiers(
                details.load_code,
                {"data": assign},
            )
        except SyntaxError:
            return None

    def default_load_source_name(self) -> str | None:
        details = self._load_source_details()
        if details is None:
            return None
        return _default_load_source_name(details.path)

    def _load_source_input_dtype(self) -> np.dtype[typing.Any] | None:
        return None

    @property
    def reloadable(self) -> bool:
        """Return whether this live ImageTool node can reload its displayed data."""
        return self.imagetool is not None and self.slicer_area.reloadable

    @property
    def metadata_fields(self) -> list[_MetadataField]:
        tool_window = self.tool_window
        kind_value = "ImageTool"
        if not self.is_imagetool:
            if tool_window is None:
                if self.pending_workspace_tool_payload is None:
                    raise RuntimeError(
                        "Managed non-ImageTool node is missing its tool."
                    )
                kind_value = self.type_badge_text or "ToolWindow"
            else:
                kind_value = tool_window.tool_name

        fields = [
            _MetadataField(
                "Kind",
                kind_value,
            ),
        ]

        data = self._metadata_data()
        data_size = data.nbytes if data is not None else None
        if data_size is None and self.pending_workspace_memory_payload is not None:
            _, data_size = self._pending_workspace_info()
        if data_size is not None:
            fields.append(
                _MetadataField(
                    "Size",
                    erlab.utils.formatting.format_nbytes(data_size),
                )
            )
        fields.append(
            _MetadataField(
                "Added",
                self.added_time_display,
                monospace=True,
            )
        )

        load_source_details = self._load_source_details(flush_deferred_restore=False)
        if load_source_details is not None:
            fields.append(
                _MetadataField(
                    "File",
                    str(load_source_details.path),
                    monospace=True,
                    details=load_source_details,
                )
            )
        dependency_inputs = self.manager.dependency_input_summary_for_uid(self.uid)
        if dependency_inputs is not None:
            fields.append(_MetadataField("Inputs", dependency_inputs, wrap=True))
        if data is not None and data.chunks is not None:
            fields.append(
                _MetadataField(
                    "Chunks",
                    _format_chunk_summary(data),
                    monospace=True,
                )
            )
        return fields

    @property
    def _preview_image(self) -> tuple[float, QtGui.QPixmap]:
        if self.pending_workspace_memory_payload is not None:
            preview = self.cached_pending_workspace_preview_image()
            if preview is not None:
                return preview
            return float("NaN"), QtGui.QPixmap()
        if (
            self._preview_image_cache is not None
            and self._preview_image_cache[0] == self.snapshot_token
        ):
            return self._preview_image_cache[1]
        preview = _preview_from_imagetool(self.imagetool, float("NaN"), QtGui.QPixmap())
        if not preview[1].isNull() and math.isfinite(preview[0]) and preview[0] > 0:
            self._preview_image_cache = (self.snapshot_token, preview)
        return preview

    def _invalidate_preview_image_cache(self) -> None:
        self._preview_image_cache = None

    def _provenance_owner_snapshot(self) -> _NodeProvenanceOwnerSnapshot:
        """Capture every authoritative provenance value for this node."""
        tool = self.tool_window
        return _NodeProvenanceOwnerSnapshot(
            imagetool=self.imagetool,
            tool_window=tool,
            pending_payload=self._pending_workspace_payload,
            pending_payload_kind=self._pending_workspace_payload_kind,
            node_source_spec=self._source_spec,
            node_provenance_spec=self._provenance_spec,
            tool_input_state=None
            if tool is None or self.manager._operations.graph.owns_inputs(self.uid)
            else tool._input_state(),
            pending_payload_attrs=(
                None
                if self._pending_workspace_payload_attrs is None
                else dict(self._pending_workspace_payload_attrs)
            ),
            workspace_tool_data_references={
                name: dict(reference)
                for name, reference in self._workspace_tool_data_references.items()
            },
            node_legacy_source_history_id=self._legacy_source_history_id,
            node_revision_ids_by_role=self._revision_ids_by_role.copy(),
        )

    @staticmethod
    def _remap_provenance_value(
        provenance_spec: ToolProvenanceSpec | None,
        remap: Callable[[ToolProvenanceSpec], ToolProvenanceSpec],
    ) -> ToolProvenanceSpec | None:
        if provenance_spec is None:
            return None
        return remap(provenance_spec)

    @staticmethod
    def _remap_tool_data_references(
        references: Mapping[str, Mapping[str, typing.Any]],
        remap: Callable[[ToolProvenanceSpec], ToolProvenanceSpec],
    ) -> dict[str, dict[str, typing.Any]]:
        remapped = {}
        for name, reference in references.items():
            replacement = dict(reference)
            source_spec = parse_tool_provenance_spec(reference.get("source_spec"))
            if source_spec is not None:
                remapped_source = remap(source_spec)
                if remapped_source != source_spec:
                    replacement["source_spec"] = remapped_source.model_dump(mode="json")
            remapped[name] = replacement
        return remapped

    def _apply_provenance_owner_snapshot(
        self, snapshot: _NodeProvenanceOwnerSnapshot
    ) -> None:
        """Apply one provenance snapshot without marking the workspace dirty."""
        if (
            self.imagetool is not snapshot.imagetool
            or self.tool_window is not snapshot.tool_window
            or self._pending_workspace_payload != snapshot.pending_payload
            or self._pending_workspace_payload_kind != snapshot.pending_payload_kind
        ):
            raise RuntimeError("Managed provenance ownership changed during remap")

        node_provenance_changed = (
            self._source_spec != snapshot.node_source_spec
            or self._provenance_spec != snapshot.node_provenance_spec
        )
        provenance_attr_keys = (
            _persistence_constants.MANAGER_PROVENANCE_SPEC_ATTR,
            _persistence_constants.ITOOL_PROVENANCE_SPEC_ATTR,
            _persistence_constants.MANAGER_LIVE_SOURCE_SPEC_ATTR,
            _persistence_constants.TOOL_SOURCE_SPEC_ATTR,
            _persistence_constants.TOOL_INPUT_PROVENANCE_SPEC_ATTR,
            _persistence_constants.TOOL_SCRIPT_INPUTS_ATTR,
            _persistence_constants.TOOL_PRIMARY_INPUT_ATTR,
            _persistence_constants.TOOL_DATA_REFERENCES_ATTR,
        )
        current_attrs = self._pending_workspace_payload_attrs or {}
        replacement_attrs = snapshot.pending_payload_attrs or {}
        pending_attrs_changed = any(
            current_attrs.get(key) != replacement_attrs.get(key)
            for key in provenance_attr_keys
        )
        self._source_spec = snapshot.node_source_spec
        self._provenance_spec = snapshot.node_provenance_spec
        revision_bindings_changed = (
            self._legacy_source_history_id != snapshot.node_legacy_source_history_id
            or self._revision_ids_by_role != snapshot.node_revision_ids_by_role
        )
        self._legacy_source_history_id = snapshot.node_legacy_source_history_id
        self._revision_ids_by_role = snapshot.node_revision_ids_by_role.copy()
        references_changed = (
            self._workspace_tool_data_references
            != snapshot.workspace_tool_data_references
        )
        self._set_workspace_tool_data_references(
            snapshot.workspace_tool_data_references
        )
        if snapshot.pending_payload_attrs is None:
            self._pending_workspace_payload_attrs = None
        elif self._pending_workspace_payload is not None:
            self.update_pending_workspace_payload_attrs(snapshot.pending_payload_attrs)

        tool = snapshot.tool_window
        if tool is not None and snapshot.tool_input_state is not None:
            tool._restore_input_state(snapshot.tool_input_state)

        if snapshot.imagetool is not None and node_provenance_changed:
            snapshot.imagetool.set_provenance_spec(self.provenance_spec)
        if (
            node_provenance_changed
            or pending_attrs_changed
            or references_changed
            or revision_bindings_changed
        ):
            self._sync_input_readers()
            self._mark_provenance_changed(refresh_display=True)

    def remap_provenance_owners(
        self,
        remap: Callable[[ToolProvenanceSpec], ToolProvenanceSpec],
        *,
        revision_ids: Mapping[str, str] | None = None,
    ) -> tuple[_NodeProvenanceOwnerSnapshot, bool]:
        """Atomically remap all provenance values owned by this node.

        The returned snapshot is suitable for :meth:`restore_provenance_owners`.
        This method does not mark the workspace dirty. The caller must first commit
        all related nodes and document state, and then call
        :meth:`commit_provenance_owner_remap` for each changed node.
        """
        before = self._provenance_owner_snapshot()
        revision_ids = {} if revision_ids is None else revision_ids
        node_legacy_source_history_id = (
            None
            if before.node_legacy_source_history_id is None
            else revision_ids.get(
                before.node_legacy_source_history_id,
                before.node_legacy_source_history_id,
            )
        )
        node_revision_ids_by_role = {
            role: (token, revision_ids.get(revision_id, revision_id))
            for role, (token, revision_id) in before.node_revision_ids_by_role.items()
        }
        node_source_spec = self._remap_provenance_value(before.node_source_spec, remap)
        node_provenance_spec = self._remap_provenance_value(
            before.node_provenance_spec, remap
        )
        tool_input_state = (
            None
            if before.tool_input_state is None
            else before.tool_input_state.map_inputs(
                lambda script_input: remap_script_input_provenance(
                    script_input, remap, revision_ids=revision_ids
                )
            )
        )
        workspace_tool_data_references = self._remap_tool_data_references(
            before.workspace_tool_data_references, remap
        )

        attrs = (
            None
            if before.pending_payload_attrs is None
            else dict(before.pending_payload_attrs)
        )
        pending_attrs_changed = False
        if attrs is not None:
            for key in (
                _persistence_constants.MANAGER_PROVENANCE_SPEC_ATTR,
                _persistence_constants.ITOOL_PROVENANCE_SPEC_ATTR,
                _persistence_constants.MANAGER_LIVE_SOURCE_SPEC_ATTR,
                _persistence_constants.TOOL_SOURCE_SPEC_ATTR,
                _persistence_constants.TOOL_INPUT_PROVENANCE_SPEC_ATTR,
            ):
                if key not in attrs:
                    continue
                spec = parse_tool_provenance_spec(json.loads(attrs[key]))
                if spec is not None:
                    replacement = remap(spec)
                    if replacement != spec:
                        attrs[key] = json.dumps(replacement.model_dump(mode="json"))
                        pending_attrs_changed = True
        if attrs is not None and before.pending_payload_kind == "tool":
            tool_cls = erlab.interactive.utils.ToolWindow
            references = tool_cls._saved_tool_data_references_from_metadata(attrs)
            remapped_references = self._remap_tool_data_references(references, remap)
            if remapped_references != references:
                attrs[_persistence_constants.TOOL_DATA_REFERENCES_ATTR] = json.dumps(
                    remapped_references
                )
                pending_attrs_changed = True
            pending_inputs, pending_primary_input = (
                tool_cls._saved_script_input_metadata(attrs)
            )
            remapped_pending_inputs = tuple(
                remap_script_input_provenance(
                    script_input, remap, revision_ids=revision_ids
                )
                for script_input in pending_inputs
            )
            if remapped_pending_inputs != pending_inputs:
                attrs.update(
                    tool_cls._saved_script_input_attrs(
                        remapped_pending_inputs, pending_primary_input
                    )
                )
                attrs.pop(_persistence_constants.TOOL_SOURCE_SPEC_ATTR, None)
                attrs.pop(_persistence_constants.TOOL_INPUT_PROVENANCE_SPEC_ATTR, None)
                pending_attrs_changed = True

        changed = (
            node_source_spec != before.node_source_spec
            or node_provenance_spec != before.node_provenance_spec
            or tool_input_state != before.tool_input_state
            or workspace_tool_data_references != before.workspace_tool_data_references
            or node_legacy_source_history_id != before.node_legacy_source_history_id
            or node_revision_ids_by_role != before.node_revision_ids_by_role
            or pending_attrs_changed
        )
        if not changed:
            return before, False

        after = _NodeProvenanceOwnerSnapshot(
            imagetool=before.imagetool,
            tool_window=before.tool_window,
            pending_payload=before.pending_payload,
            pending_payload_kind=before.pending_payload_kind,
            node_source_spec=node_source_spec,
            node_provenance_spec=node_provenance_spec,
            tool_input_state=tool_input_state,
            pending_payload_attrs=attrs,
            workspace_tool_data_references=workspace_tool_data_references,
            node_legacy_source_history_id=node_legacy_source_history_id,
            node_revision_ids_by_role=node_revision_ids_by_role,
        )
        try:
            self._apply_provenance_owner_snapshot(after)
        except Exception:
            with contextlib.suppress(Exception):
                self._apply_provenance_owner_snapshot(before)
            raise
        return before, True

    def restore_provenance_owners(self, snapshot: _NodeProvenanceOwnerSnapshot) -> None:
        """Restore a snapshot returned by :meth:`remap_provenance_owners`."""
        self._apply_provenance_owner_snapshot(snapshot)

    def commit_provenance_owner_remap(self) -> None:
        """Mark a successfully committed provenance remap for persistence."""
        manager = self._manager()
        if manager is None or manager._tool_graph.nodes.get(self.uid) is not self:
            return
        manager._mark_node_state_dirty(self.uid)

    @property
    def source_spec(
        self,
    ) -> ToolProvenanceSpec | None:
        return self._source_spec

    @property
    def displayed_source_spec(
        self,
    ) -> ToolProvenanceSpec | None:
        source_spec = self.source_spec
        if self.imagetool is not None:
            return self.slicer_area.displayed_live_source_spec(source_spec)
        return source_spec

    @property
    def source_binding(
        self,
    ) -> ImageToolSelectionSourceBinding | None:
        return self._source_binding

    @property
    def provenance_spec(
        self,
    ) -> ToolProvenanceSpec | None:
        if self.tool_window is not None:
            return self._tool_provenance_spec(flush_deferred_restore=True)
        operations = self.manager._operations
        if operations.current_history(self) is not None:
            key = operations.graph.source_revision(self.uid)
            if (spec := operations.revisions.recorded_spec(key)) is not None:
                return spec
        if self._provenance_spec is not None:
            return self._provenance_spec
        return self._source_spec

    def _tool_provenance_spec(
        self,
        *,
        flush_deferred_restore: bool,
        refresh: bool = False,
    ) -> ToolProvenanceSpec | None:
        tool = self.tool_window
        if tool is None:
            return None
        self._sync_tool_provenance_revision()
        cache_key = (tool, tool.provenance_revision)
        cached = self._tool_provenance_spec_cache.get(flush_deferred_restore)
        if (
            not refresh
            and cached is not None
            and cached[0] is cache_key[0]
            and cached[1] == cache_key[1]
        ):
            return cached[2]

        passive_entry = self._tool_provenance_spec_cache.get(False)
        if (
            passive_entry is not None
            and passive_entry[0] is cache_key[0]
            and passive_entry[1] == cache_key[1]
        ):
            had_passive_spec = True
            passive_spec = passive_entry[2]
        else:
            had_passive_spec = False
            passive_spec = None
        provenance_spec = tool.current_provenance_spec(
            flush_deferred_restore=flush_deferred_restore
        )
        if self.tool_window is not tool:
            return self._tool_provenance_spec(
                flush_deferred_restore=flush_deferred_restore,
                refresh=refresh,
            )
        self._sync_tool_provenance_revision()
        cache_key = (tool, tool.provenance_revision)
        cache_entry = (*cache_key, provenance_spec)
        self._tool_provenance_spec_cache[flush_deferred_restore] = cache_entry
        if flush_deferred_restore:
            self._tool_provenance_spec_cache[False] = cache_entry
            if had_passive_spec and passive_spec != provenance_spec:
                self._handle_tool_provenance_spec_promotion()
        return provenance_spec

    def _handle_tool_provenance_spec_promotion(self) -> None:
        self._invalidate_provenance_caches(
            refresh_display=True,
            invalidate_derivation=self.parent_uid is None or self.source_spec is None,
        )

    def _invalidate_tool_provenance_spec_cache(
        self, *, refresh_dependency: bool = False
    ) -> None:
        tool = self.tool_window
        self._tool_provenance_revision_key = (
            None if tool is None else (tool, tool.provenance_revision)
        )
        self._tool_provenance_spec_cache.clear()
        self._invalidate_provenance_caches(
            refresh_display=refresh_dependency,
            invalidate_derivation=self.parent_uid is None or self.source_spec is None,
        )

    def _mark_tool_provenance_changed(
        self, *, refresh_dependency: bool = False
    ) -> None:
        self.manager._workspace_state.binding_generation += 1
        self._provenance_revision += 1
        self._invalidate_tool_provenance_spec_cache(
            refresh_dependency=refresh_dependency
        )

    def _sync_tool_provenance_revision(
        self, *, refresh_dependency: bool = False
    ) -> bool:
        """Invalidate derived state when the tool revision changed."""
        tool = self.tool_window
        observed = self._tool_provenance_revision_key
        if tool is None:
            revision_matches = observed is None
        else:
            revision_matches = (
                observed is not None
                and observed[0] is tool
                and observed[1] == tool.provenance_revision
            )
        if revision_matches:
            return False
        self._mark_tool_provenance_changed(refresh_dependency=refresh_dependency)
        return True

    def _invalidate_provenance_caches(
        self,
        *,
        refresh_display: bool = False,
        invalidate_derivation: bool = True,
    ) -> None:
        change = (
            _ManagedNodeChange.PROVENANCE
            if refresh_display
            else _ManagedNodeChange.DEPENDENCY_INDEX
        )
        if invalidate_derivation:
            self._derivation_display_rows_cache = None
            self._derivation_display_rows_generation += 1
            change |= _ManagedNodeChange.DERIVATION
        self._notify_change(change)

    def _mark_provenance_changed(
        self,
        *,
        refresh_display: bool = False,
        invalidate_derivation: bool = True,
    ) -> None:
        self.manager._workspace_state.binding_generation += 1
        self._provenance_revision += 1
        self._invalidate_provenance_caches(
            refresh_display=refresh_display,
            invalidate_derivation=invalidate_derivation,
        )

    @property
    def displayed_provenance_spec(
        self,
    ) -> ToolProvenanceSpec | None:
        if self.is_imagetool:
            operations = self.manager._operations
            if (key := operations.current_history(self)) is not None:
                return operations.revisions.recorded_spec(key)
            if self.imagetool is not None:
                return self.slicer_area.displayed_provenance_spec(self.provenance_spec)
        return self.provenance_spec

    def derive_provenance(
        self, source: ToolProvenanceSpec, parent_data: xr.DataArray
    ) -> ToolProvenanceSpec | None:
        """Bind a child selection to the exact display it read."""
        operations = self.manager._operations
        key = operations.current_history(self)
        if key is None:
            parent = self.displayed_provenance_spec
        else:
            # The child owns the selection. Its live binding controls refresh.
            name = operations.output_name(self.uid)
            parent = script(
                start_label="Start from parent data",
                active_name=name,
                root_input=ScriptInput(
                    name=name,
                    follow_source=False,
                    revision_id=key,
                    resolved_revision_id=key,
                ),
            )
        return compose_display_provenance(parent, source, parent_data=parent_data)

    @property
    def passive_displayed_provenance_spec(
        self,
    ) -> ToolProvenanceSpec | None:
        """Return displayed provenance without materializing deferred tool work."""
        if self.tool_window is not None:
            return self._tool_provenance_spec(flush_deferred_restore=False)
        return self.displayed_provenance_spec

    @property
    def persistence_provenance_spec(self) -> ToolProvenanceSpec | None:
        """Return only history that the workspace graph does not supply."""
        if self.is_imagetool:
            graph = self.manager._operations.graph
            if self.uid in graph and graph.has_producer(
                graph.source_revision(self.uid)
            ):
                return None
        if (
            isinstance(self, _ImageToolWrapper)
            and self.watched
            and self._provenance_spec is None
        ):
            # The watched binding reconstructs this seed from the main data payload.
            return None
        if self.tool_window is not None:
            return self._tool_provenance_spec(flush_deferred_restore=False)
        return self.provenance_spec

    def persistence_data_backing(
        self,
    ) -> tuple[typing.Literal["dask", "file_lazy", "memory"] | None, tuple[str, ...]]:
        """Return lightweight data backing metadata without capturing UI state."""
        if self.pending_workspace_memory_payload is not None:
            return "memory", ()
        if self.imagetool is None:
            return None, ()

        slicer_area = self.slicer_area
        data = slicer_area._data
        if slicer_area.data_chunked:
            data_backing: typing.Literal["dask", "file_lazy", "memory"] = "dask"
        elif slicer_area.data_file_backed:
            data_backing = "file_lazy"
        else:
            data_backing = "memory"
        return data_backing, workspace_arrays.dataarray_source_paths(data)

    @property
    def snapshot_token(self) -> str:
        """Return the revision token for the displayed node data."""
        return self._snapshot_token

    @property
    def source_snapshot_token(self) -> str:
        """Return the revision token for the durable source data."""
        return self._source_snapshot_token

    def snapshot_token_for_role(self, data_role: ScriptInputDataRole) -> str:
        if data_role == "source":
            return self.source_snapshot_token
        return self.snapshot_token

    @property
    def current_revision_id(self) -> str | None:
        """Return the retained revision of the current source data, if captured."""
        cached = self._revision_ids_by_role.get("source")
        if cached is None or cached[0] != self.source_snapshot_token:
            return None
        return cached[1]

    @current_revision_id.setter
    def current_revision_id(self, revision_id: str | None) -> None:
        self.restore_current_revision_id(revision_id)

    def restore_current_revision_id(self, revision_id: str | None) -> None:
        """Bind a saved checkpoint without reading its data or running its recipe."""
        installing = self.manager._operations.installing(self.uid)
        self._revision_ids_by_role.clear()
        self._legacy_source_history_id = None if installing else revision_id
        if not installing:
            self._sync_input_readers()
        if revision_id is None:
            return
        self._revision_ids_by_role["source"] = (self.source_snapshot_token, revision_id)

    def bind_graph_source(self, revision_id: str) -> None:
        """Expose the graph's current source without starting a legacy history."""
        graph = self.manager._operations.graph
        if graph.has_producer(revision_id):
            # The graph supplies the accepted history and any update bindings.
            self._provenance_spec = None
            self._source_spec = None
            if (attrs := self.pending_workspace_payload_attrs) is not None:
                # A hidden migrated window no longer needs generated script
                # text or live selection metadata from its original payload.
                for name in (
                    _persistence_constants.MANAGER_PROVENANCE_SPEC_ATTR,
                    _persistence_constants.ITOOL_PROVENANCE_SPEC_ATTR,
                    _persistence_constants.MANAGER_LIVE_SOURCE_SPEC_ATTR,
                    "manager_node_live_source_binding",
                ):
                    attrs.pop(name, None)
                self.update_pending_workspace_payload_attrs(attrs)
            if self.imagetool is not None:
                self.imagetool.set_provenance_spec(None)
            self._mark_provenance_changed()
        self._legacy_source_history_id = None
        self._revision_ids_by_role["source"] = (self.source_snapshot_token, revision_id)
        self._sync_input_readers()

    def stage_displayed_revision(
        self, revision_id: str, rollback: contextlib.ExitStack
    ) -> None:
        """Bind a rendered filter while the whole selection can still roll back."""
        previous = self.snapshot_revision_bindings()
        token = self._snapshot_token

        def restore() -> None:
            self._snapshot_token = token
            self.restore_revision_bindings(previous)

        rollback.callback(restore)
        self._stage_displayed_snapshot_token()
        self.bind_displayed_revision(revision_id)

    def bind_displayed_revision(self, revision_id: str) -> None:
        self._revision_ids_by_role["displayed"] = (self.snapshot_token, revision_id)

    def active_revision_ids(self) -> Iterator[str]:
        for role, (token, revision_id) in self._revision_ids_by_role.items():
            if token == self.snapshot_token_for_role(role):
                yield revision_id

    def release_inactive_graph_bindings(self) -> None:
        """Retire checkpoints still displayed when this input lost its last follower."""
        operations = self.manager._operations
        stale = {
            role: key
            for role, (token, key) in self._revision_ids_by_role.items()
            if token != self.snapshot_token_for_role(role)
            and operations.revisions.is_graph_owned(key)
        }
        if not stale:
            return
        for role in stale:
            del self._revision_ids_by_role[role]
        for key in set(stale.values()).difference(self.active_revision_ids()):
            if not operations.graph.has_revision(key):
                operations.revisions.release_graph_result(key)

    def snapshot_revision_bindings(
        self,
    ) -> tuple[str | None, dict[ScriptInputDataRole, tuple[str, str]]]:
        return self._legacy_source_history_id, self._revision_ids_by_role.copy()

    def restore_revision_bindings(
        self,
        previous: tuple[str | None, dict[ScriptInputDataRole, tuple[str, str]]],
    ) -> None:
        self._legacy_source_history_id, self._revision_ids_by_role = previous

    @property
    def recorded_display_filter(self) -> DisplayFilter | ToolProvenanceOperation | None:
        if self.imagetool is not None:
            return self.slicer_area._recorded_filter
        if self.pending_workspace_memory_payload is not None:
            pending = self.manager._workspace_controller.loading.pending
            return pending.recorded_display_filter(self)
        return None

    def revision_id_for_role(
        self,
        data_role: ScriptInputDataRole,
        *,
        primary_checkpoint_required: bool = True,
        graph_owned: bool = False,
        output_alias: str | None = None,
        displayed_data: xr.DataArray | None = None,
        rollback: contextlib.ExitStack | None = None,
    ) -> str:
        """Capture an exact input independently of this window's lifetime."""
        if not graph_owned and self.is_imagetool:
            self.manager._operations.observe_source(self, capture_delayed=True)
        token = self.snapshot_token_for_role(data_role)
        cached = self._revision_ids_by_role.get(data_role)
        if cached is not None and cached[0] == token:
            return cached[1]
        view = self.recorded_display_filter if data_role == "displayed" else None
        if (
            data_role == "displayed"
            and token == self.source_snapshot_token
            and view is None
        ):
            source = self._revision_ids_by_role.get("source")
            if source is not None and source[0] == token:
                self._revision_ids_by_role[data_role] = source
                return source[1]
        with self.manager._workspace_controller.local_provenance_change():
            base_spec = self.provenance_spec
            watched_source = (
                isinstance(self, _ImageToolWrapper)
                and self.watched
                and self._provenance_spec is None
            )
            # A selected child already has an explicit parent. Resolving
            # that parent again here would create an unrelated raw checkpoint.
            if (
                requires_legacy_replay_source(base_spec)
                and not watched_source
                and not (graph_owned and self.source_spec is not None)
            ):
                normalized = self._normalize_provenance(
                    base_spec, self.resolved_replay_source_data(), rollback=rollback
                )
                if normalized != base_spec:
                    self.set_displayed_provenance(normalized, advance_snapshot=False)
            # The graph will bind this display directly to its source.
            spec = (
                None
                if graph_owned and view is not None
                else self.provenance_for_role(data_role)
            )
            area = self.slicer_area if self.imagetool is not None else None
            backing = None
            if (
                area is not None
                and area._file_input is not None
                and (data_role == "source" or not area.has_active_filter)
            ):
                backing = area._file_input.backing
            delayed = area is not None and area._has_delayed_acquisition
            if delayed and view is not None and self.current_revision_id is None:
                # A filter may already be active when the window first enters
                # a calculation. Resolve its source before taking the display.
                self.revision_id_for_role(
                    "source", graph_owned=graph_owned, rollback=rollback
                )
                displayed_data = None
            data = (
                self._finalize_script_input_data(displayed_data)
                if displayed_data is not None and data_role == "displayed"
                else self.data_for_role(data_role)
            )
            revision_id = self.manager._provenance_revisions.add(
                data,
                spec,
                backing=backing,
                graph_owned=graph_owned,
                output_alias=output_alias,
                source_owner_uid=self.uid,
                primary_revision_id=(
                    self._legacy_source_history_id
                    if data_role == "source" and not graph_owned
                    else None
                ),
                primary_checkpoint_required=primary_checkpoint_required,
            )
            if rollback is not None:
                rollback.callback(
                    self.manager._provenance_revisions.discard_unpublished, revision_id
                )
            # The first capture of an unversioned delayed scan has already
            # evaluated the acquisition. Keep the same frame in the window.
            if delayed and area is not None and view is None:
                area._adopt_source_checkpoint(
                    self.manager._provenance_revisions._captured_data(revision_id)
                )
            self._revision_ids_by_role[data_role] = (token, revision_id)
            if data_role == "source":
                self._legacy_source_history_id = None if graph_owned else revision_id
        return revision_id

    def provenance_for_role(
        self, data_role: ScriptInputDataRole
    ) -> ToolProvenanceSpec | None:
        if data_role == "source":
            return self.provenance_spec
        return self.displayed_provenance_spec

    def data_for_role(
        self,
        data_role: ScriptInputDataRole,
        *,
        owner_node: _ManagedWindowNode | None = None,
    ) -> xr.DataArray:
        """Return the live array represented by a script-input data role."""
        if self.pending_workspace_memory_payload is not None:
            loader = self.manager._workspace_controller.loading
            return loader._workspace_tool_reference_source_data(
                self.uid,
                data_role=data_role,
                owner_node=self if owner_node is None else owner_node,
            )
        if (
            self.pending_workspace_payload is not None
            and not self.materialize_pending_workspace_payload()
        ):
            raise ValueError(
                "Could not read this node's saved data from the workspace file."
            )
        if self.imagetool is None:
            return self.current_source_data()
        if data_role == "source":
            data = self.slicer_area._persistence_data()
        else:
            data = self.slicer_area.displayed_data
        return self._finalize_script_input_data(data)

    def _finalize_script_input_data(self, data: xr.DataArray) -> xr.DataArray:
        """Apply node-specific metadata required by script-input consumers."""
        return data.copy(deep=False)

    @property
    def replay_source_data(self) -> xr.DataArray | None:
        """Original array used to replay detached, non-self-contained provenance."""
        return self._replay_source_data

    @property
    def has_replay_source(self) -> bool:
        """Whether replay source data is materialized or saved for deferred loading."""
        return self._replay_source_data is not None or (
            isinstance(self, _ImageToolWrapper)
            and self.watched
            and self._provenance_spec is None
            and (
                self.imagetool is not None or self.pending_workspace_payload is not None
            )
        )

    def resolved_replay_source_data(self) -> xr.DataArray | None:
        """Return the original seed available for replay or detached output."""
        if self._replay_source_data is not None:
            return self._replay_source_data
        if self.parent_uid is not None and self.source_spec is not None:
            return self.manager._parent_node(self).resolved_replay_source_data()
        if (
            isinstance(self, _ImageToolWrapper)
            and self.watched
            and self._provenance_spec is None
        ):
            if not self.materialize_pending_workspace_payload():
                return None
            if self.imagetool is None:
                return None
            data = self.slicer_area._persistence_data()
            return self._finalize_script_input_data(data)
        if self.displayed_provenance_spec is None:
            return self.current_public_data()
        if self.provenance_spec is None and self.imagetool is not None:
            # An accepted display filter contributes transient displayed provenance,
            # but persistence still retains the unfiltered source needed for replay.
            data = self.slicer_area._persistence_data()
            return self._finalize_script_input_data(data)
        return None

    def _advance_snapshot_token(self, *, defer_refresh: bool = False) -> None:
        if self._suspend_snapshot_token_updates:
            return
        self._stage_snapshot_token()
        self._publish_snapshot_token(defer_refresh=defer_refresh)

    def _stage_snapshot_token(self) -> None:
        self._stage_displayed_snapshot_token()
        self._source_snapshot_token = self._snapshot_token

    def _stage_displayed_snapshot_token(self) -> None:
        self._invalidate_info_text_cache()
        self._invalidate_preview_image_cache()
        self._snapshot_token = uuid.uuid4().hex

    def _publish_snapshot_token(self, *, defer_refresh: bool) -> None:
        self.manager._operations.changed(self)
        self._schedule_snapshot_token_refresh(defer_refresh=defer_refresh)

    def _advance_displayed_snapshot_token(
        self, *, defer_refresh: bool = False, displayed_data: xr.DataArray | None = None
    ) -> None:
        if self._suspend_snapshot_token_updates:
            return
        self._stage_displayed_snapshot_token()
        self.manager._operations.changed(self, displayed_data=displayed_data)
        self._schedule_snapshot_token_refresh(defer_refresh=defer_refresh)

    def _advance_source_snapshot_token(self, *, defer_refresh: bool = False) -> None:
        if self._suspend_snapshot_token_updates:
            return
        self._source_snapshot_token = uuid.uuid4().hex
        self._schedule_snapshot_token_refresh(defer_refresh=defer_refresh)

    def _schedule_snapshot_token_refresh(self, *, defer_refresh: bool) -> None:
        if defer_refresh:
            self.manager._queue_idle_work(
                ("snapshot-token-refresh", self.uid),
                functools.partial(self._flush_snapshot_token_refresh, self.uid),
            )
            return
        self._flush_snapshot_token_refresh(self.uid)

    def _flush_snapshot_token_refresh(self, uid: str) -> None:
        if uid != self.uid:
            return
        manager = self._manager()
        if manager is None or not erlab.interactive.utils.qt_is_valid(manager):
            return
        if manager._tool_graph.nodes.get(self.uid) is not self:
            return
        self._notify_change(
            _ManagedNodeChange.ROW
            | _ManagedNodeChange.INFO
            | _ManagedNodeChange.DEPENDENTS
        )
        manager._mark_node_state_dirty(self.uid)

    @property
    def source_state(self) -> _source_state_type:
        graph = self.manager._operations.graph
        if graph.owns_inputs(self.uid):
            return graph.source_state(self.uid)
        if self.tool_window is not None:
            return self.tool_window.source_state
        return self._source_state

    @property
    def source_auto_update(self) -> bool:
        graph = self.manager._operations.graph
        if graph.owns_inputs(self.uid):
            return graph.auto_enabled(self.uid)
        if self.tool_window is not None:
            return self.tool_window.source_auto_update
        return self._source_auto_update

    @property
    def has_source_binding(self) -> bool:
        if not self.is_imagetool:
            return self.manager._operations.graph.owns_inputs(self.uid) or bool(
                self.tool_script_inputs
            )
        return (
            self._source_spec is not None
            or self._source_binding is not None
            or self.output_id is not None
        )

    @property
    def output_binding(self) -> tuple[str, str] | None:
        """Return the editor and result, independent of the window's location."""
        graph = self.manager._operations.graph
        if graph.has_recipe(self.uid):
            binding = graph.primary_tool_input(self.uid)
            if binding is not None and binding.tool_output_id is not None:
                return binding.entry_id, binding.tool_output_id
        elif self.parent_uid is not None and self._output_id is not None:
            return self.parent_uid, self._output_id
        return None

    @property
    def output_id(self) -> str | None:
        binding = self.output_binding
        return None if binding is None else binding[1]

    @property
    def legacy_output_id(self) -> str | None:
        """Only host-managed outputs need a separate window binding."""
        return self._output_id

    def open_callback_output(
        self,
        output_id: str,
        existing: str | None,
        data: xr.DataArray,
        spec: ToolProvenanceSpec | None,
    ) -> str:
        """Install an extension result when the tool only supplies a callback."""
        tool = self.tool_window
        if tool is None or tool._uses_graph():
            raise ValueError("This tool does not accept output data from a callback.")
        state = tool.source_state if tool.script_inputs else "fresh"
        if existing is not None:
            node = self.manager._node_for_target(existing)
            node.require_callback_output(self.uid, output_id)
            node._replace_imagetool_data(
                data, spec, state=state, propagate_descendants=True
            )
            return existing
        window = erlab.interactive.itool(data, manager=False, execute=False)
        if not isinstance(window, ImageTool):
            raise TypeError("Could not create the ImageTool output.")
        return self.manager.add_imagetool_child(
            window,
            self.uid,
            show=True,
            activate=True,
            provenance_spec=spec,
            source_state=state,
            output_id=output_id,
        )

    def require_callback_output(self, parent_uid: str, output_id: str) -> None:
        """Recheck an output binding after a modal prompt has processed events."""
        if (
            self.parent_uid != parent_uid
            or self._output_id != output_id
            or self.manager._operations.graph.has_recipe(self.uid)
        ):
            raise ValueError("The selected window no longer follows this output.")

    def input_revision_ids(self) -> set[str]:
        """Return the inputs owned by this window, including a pending tool update."""
        ids = set(_spec_revision_ids(self._source_spec))
        if self.is_imagetool:
            ids.update(_spec_revision_ids(self._provenance_spec))
        elif not self.manager._operations.graph.owns_inputs(self.uid) and (
            self.tool_window is None or self.tool_window._input_owner is None
        ):
            # While replacing a workspace the retiring editor still belongs
            # to the previous graph. Its inputs never enter the new store.
            ids.update(_script_input_revision_ids(self.active_tool_script_inputs))
        if self._legacy_source_history_id is not None:
            ids.add(self._legacy_source_history_id)
        return ids

    def _sync_input_readers(self) -> None:
        self.manager._provenance_revisions.retain_inputs(
            self, self.input_revision_ids()
        )

    def set_displayed_provenance(
        self,
        provenance_spec: ToolProvenanceSpec | None,
        *,
        advance_snapshot: bool = True,
        replay_source_data: xr.DataArray | None = None,
    ) -> None:
        with self.manager._workspace_controller.local_provenance_change():
            previous = self._provenance_spec
            self._provenance_spec = self._normalize_provenance(
                parse_tool_provenance_spec(provenance_spec), replay_source_data
            )
            try:
                if not self.manager._operations.installing(self.uid):
                    self._sync_input_readers()
            except Exception:
                self._provenance_spec = previous
                raise
            self._replay_source_data = None
            self._mark_provenance_changed()
            self.manager._mark_node_state_dirty(self.uid)
            if self.imagetool is not None:
                self.imagetool.set_provenance_spec(self.provenance_spec)
            if advance_snapshot:
                self._advance_snapshot_token()

    @property
    def derivation_display_rows(
        self,
    ) -> tuple[_ProvenanceDisplayRow, ...]:
        cache_key = self.derivation_display_rows_cache_key
        if (
            self._derivation_display_rows_cache is not None
            and self._derivation_display_rows_cache[0] == cache_key
        ):
            return self._derivation_display_rows_cache[1]

        source_spec = self.source_spec
        operations = self.manager._operations
        input_history = operations.revisions.input_history
        source_label_resolver = functools.partial(
            script_input_source_label,
            self.manager,
            retained_input_resolver=functools.partial(
                self.manager._lineage_controller._has_recorded_script_input,
            ),
        )
        key = operations.current_history(self)
        if key is not None and (
            not self.is_imagetool
            or operations.graph.history_output_name(key) is not None
            or operations.graph.has_recipe(self.uid)
        ):
            rows = history_rows(operations, self.uid, key, source_label_resolver)
        elif self.parent_uid is not None and source_spec is not None:
            rows = []
            parent = self.manager._parent_node(self)
            parent_provenance = operations.history_spec(parent)
            if parent_provenance is not None:
                rows.extend(
                    parent_provenance.display_rows(
                        _lazy_script_inputs=True,
                        _input_history=self.manager._provenance_revisions.input_history,
                        source_label_resolver=source_label_resolver,
                    )
                )
            source_spec = self.displayed_source_spec
            if source_spec is not None:
                rows.extend(
                    source_spec.display_rows(
                        scope="source",
                        _lazy_script_inputs=True,
                        _input_history=input_history,
                        source_label_resolver=source_label_resolver,
                    )
                )
        else:
            provenance_spec = operations.history_spec(self)
            rows = (
                []
                if provenance_spec is None
                else provenance_spec.display_rows(
                    _lazy_script_inputs=True,
                    _input_history=input_history,
                    source_label_resolver=source_label_resolver,
                )
            )
        cached_rows = tuple(rows)
        self._derivation_display_rows_cache = (cache_key, cached_rows)
        return cached_rows

    @property
    def derivation_display_rows_cache_key(
        self,
    ) -> tuple[int, ...]:
        return self._derivation_display_rows_lineage_generation

    @property
    def provenance_revision(self) -> int:
        """Return the revision of this node's logical provenance content."""
        return self._provenance_revision

    @property
    def _derivation_display_rows_lineage_generation(self) -> tuple[int, ...]:
        filter_revision = (
            self.slicer_area.accepted_filter_revision
            if self.imagetool is not None
            else 0
        )
        generation = (
            self._derivation_display_rows_generation,
            filter_revision,
            self.manager._tool_graph.structure_generation,
        )
        if self.parent_uid is None or self.source_spec is None:
            return generation

        generations: list[tuple[int, ...]] = [generation]
        seen_uids = {self.uid}
        node = self.manager._parent_node(self)
        while True:
            if node.uid in seen_uids:
                raise RuntimeError(
                    f"Managed derivation lineage for {self.uid!r} contains a cycle"
                )
            seen_uids.add(node.uid)
            node_filter_revision = (
                node.slicer_area.accepted_filter_revision
                if node.imagetool is not None
                else 0
            )
            generations.append(
                (node._derivation_display_rows_generation, node_filter_revision)
            )
            if node.parent_uid is None or node.source_spec is None:
                break
            node = node.manager._parent_node(node)
        return tuple(
            value for generation in reversed(generations) for value in generation
        )

    def _derivation_replay_graph(self) -> tuple[ReplayGraph, str] | None:
        """Compile a custom tool export or a calculation supplied as a script."""
        if self.tool_window is None:
            provenance_spec = self.displayed_provenance_spec
        else:
            provenance_spec = self._tool_provenance_spec(
                flush_deferred_restore=True, refresh=True
            )
        if provenance_spec is None:
            return None
        if self.manager._is_figure_uid(self.uid) and provenance_spec.replay_inputs:
            from erlab._provenance._replay import ReplayGraphError, compile_replay_graph

            try:
                compile_replay_graph(
                    provenance_spec,
                    trusted_user_code=True,
                    input_store=self.manager._provenance_revisions,
                )
            except ReplayGraphError:
                return None
        return provenance_spec._generated_replay_graph(
            input_store=self.manager._provenance_revisions
        )

    def add_child_reference(self, uid: str, window: QtWidgets.QWidget | None) -> None:
        if uid not in self._childtool_indices:
            self._childtool_indices.append(uid)
        if window is not None:
            self._childtools[uid] = window

    def remove_child_reference(self, uid: str) -> None:
        self._childtools.pop(uid, None)
        with contextlib.suppress(ValueError):
            self._childtool_indices.remove(uid)

    def set_source_binding(
        self,
        source_spec: ToolProvenanceSpec | None,
        *,
        source_binding: ImageToolSelectionSourceBinding | None = None,
        provenance_spec: ToolProvenanceSpec | None = None,
        auto_update: bool = False,
        state: _source_state_type = "fresh",
    ) -> None:
        """Bind this node to data selected from its parent ImageTool.

        Parameters
        ----------
        source_spec
            Current source spec used for derivation display and refresh. When provided,
            refresh applies this spec as stored.
        source_binding
            Legacy selection state from an ImageTool plot. Used only to materialize a
            missing ``source_spec`` once; explicit ``source_spec`` values take priority.
        provenance_spec
            Displayed provenance to show immediately. If omitted and the source is
            fresh, provenance is rebuilt from the parent and current source spec.
        auto_update
            Whether compatible parent changes should refresh this node automatically.
        state
            Current refresh state for manager status UI.
        """
        if not self.is_imagetool:
            raise TypeError("Source bindings are only valid for ImageTool nodes")
        if source_spec is not None and not isinstance(
            source_spec,
            ToolProvenanceSpec,
        ):
            raise TypeError(
                "source_spec must be a ToolProvenanceSpec or None. Use "
                "parse_tool_provenance_spec() when deserializing saved payloads."
            )
        if source_binding is not None and not isinstance(
            source_binding,
            ImageToolSelectionSourceBinding,
        ):
            raise TypeError("source_binding must be an ImageToolSelectionSourceBinding")
        if source_spec is None and source_binding is not None and self.parent_uid:
            source_spec = source_binding.materialize(
                self.manager._parent_node(self).current_source_data()
            )
        self._replay_source_data = None
        self._source_spec = require_live_source_spec(source_spec)
        self._mark_provenance_changed()
        self._source_binding = None if self._source_spec is not None else source_binding
        if provenance_spec is not None and not isinstance(
            provenance_spec,
            ToolProvenanceSpec,
        ):
            raise TypeError(
                "provenance_spec must be a ToolProvenanceSpec or None. Use "
                "parse_tool_provenance_spec() when deserializing saved payloads."
            )
        self._source_auto_update = bool(auto_update)
        self._output_id = None
        if provenance_spec is not None:
            self.set_displayed_provenance(provenance_spec)
        elif self.has_source_binding and state == "fresh" and self.parent_uid:
            parent = self.manager._parent_node(self)
            parent_data = parent.current_source_data()
            source_spec = self._materialized_source_spec(parent_data)
            self.set_displayed_provenance(
                parent.derive_provenance(source_spec, parent_data)
            )
        self._set_source_state(state if self.has_source_binding else "fresh")
        self.manager._mark_node_state_dirty(self.uid)

    def set_output_binding(
        self,
        output_id: str,
        *,
        provenance_spec: ToolProvenanceSpec | None = None,
        auto_update: bool = False,
        state: _source_state_type = "fresh",
    ) -> None:
        if not self.is_imagetool:
            raise TypeError("Output bindings are only valid for ImageTool nodes")
        if output_id is None:
            raise ValueError("output_id must not be None")
        if not isinstance(output_id, str):
            raise TypeError("output_id must be a string")
        if not output_id:
            raise ValueError("output_id must not be empty")
        if provenance_spec is not None and not isinstance(
            provenance_spec,
            ToolProvenanceSpec,
        ):
            raise TypeError(
                "provenance_spec must be a ToolProvenanceSpec or None. Use "
                "parse_tool_provenance_spec() when deserializing saved payloads."
            )
        self._source_spec = None
        self._mark_provenance_changed()
        self._source_binding = None
        self._replay_source_data = None
        self._source_auto_update = bool(auto_update)
        self._output_id = output_id
        if provenance_spec is not None:
            self.set_displayed_provenance(provenance_spec)
        self._set_source_state(state)
        self.manager._mark_node_state_dirty(self.uid)

    def set_detached_provenance(
        self,
        provenance_spec: ToolProvenanceSpec | None,
        *,
        replay_source_data: xr.DataArray | None,
    ) -> None:
        if not self.is_imagetool:
            raise TypeError("Detached provenance is only valid for ImageTool nodes")
        if provenance_spec is not None and not isinstance(
            provenance_spec,
            ToolProvenanceSpec,
        ):
            raise TypeError(
                "provenance_spec must be a ToolProvenanceSpec or None. Use "
                "parse_tool_provenance_spec() when deserializing saved payloads."
            )
        self._source_spec = None
        self._source_binding = None
        self._source_auto_update = False
        self._output_id = None
        self.set_displayed_provenance(
            provenance_spec, replay_source_data=replay_source_data
        )
        self._set_source_state("fresh")

    def _normalize_provenance(
        self,
        provenance_spec: ToolProvenanceSpec | None,
        replay_source_data: xr.DataArray | None,
        *,
        rollback: contextlib.ExitStack | None = None,
    ) -> ToolProvenanceSpec | None:
        store = self.manager._provenance_revisions
        seed_id = None
        if requires_legacy_replay_source(provenance_spec):
            if replay_source_data is not None:
                seed_id = store.add(replay_source_data)
            elif self._replay_source_data is not None:
                seed_id = store.add(self._replay_source_data)
            if seed_id is not None and rollback is not None:
                rollback.callback(store.discard_unpublished, seed_id)
        return store.normalize_provenance(
            provenance_spec, replay_source_revision_id=seed_id
        )

    def normalize_detached_transform_provenance(
        self, provenance_spec: ToolProvenanceSpec
    ) -> ToolProvenanceSpec:
        """Reuse an exact raw-source checkpoint for a detached transform."""
        if (
            self.provenance_spec is not None
            or self.has_source_binding
            or not requires_legacy_replay_source(provenance_spec)
        ):
            return provenance_spec
        return typing.cast(
            "ToolProvenanceSpec",
            self.manager._provenance_revisions.normalize_provenance(
                provenance_spec,
                replay_source_revision_id=self.revision_id_for_role("source"),
            ),
        )

    def _materialized_source_spec(
        self, parent_data: xr.DataArray
    ) -> ToolProvenanceSpec:
        """Return the source spec to apply to ``parent_data``."""
        if self._source_spec is not None:
            return self._source_spec
        if self._source_binding is not None:
            self._source_spec = self._source_binding.materialize(parent_data)
            self._invalidate_provenance_caches()
            self._source_binding = None
            return self._source_spec
        raise RuntimeError("Node is not bound to an ImageTool source.")

    def _resolved_output_payload(
        self,
    ) -> (
        tuple[
            xr.DataArray,
            ToolProvenanceSpec | None,
        ]
        | None
    ):
        if self._output_id is None:
            return None
        parent = self.manager._parent_node(self)
        tool_window = parent.tool_window
        if tool_window is None:
            return None
        data = tool_window.output_imagetool_data(self._output_id)
        if data is None:
            return None
        return data, tool_window.output_imagetool_provenance(self._output_id, data)

    @contextlib.contextmanager
    def _suspend_descendant_propagation(self) -> Iterator[None]:
        previous = self._suspend_descendant_signal_propagation
        self._suspend_descendant_signal_propagation = True
        try:
            yield
        finally:
            self._suspend_descendant_signal_propagation = previous

    @contextlib.contextmanager
    def _suspend_snapshot_updates(self) -> Iterator[None]:
        previous = self._suspend_snapshot_token_updates
        self._suspend_snapshot_token_updates = True
        try:
            yield
        finally:
            self._suspend_snapshot_token_updates = previous

    def _undo_data_installation(self) -> Callable[[], None]:
        """Retain the references needed to undo a pending graph installation."""
        source, state = self.slicer_area.persistence_data_and_state()
        owners = self._provenance_owner_snapshot()
        restore_inputs = self.manager._operations.graph.restore_inputs_on_failure(self)
        file_input = self.slicer_area._file_input
        snapshot = self._snapshot_token
        source_token = self._source_snapshot_token
        binding = self._source_binding
        auto = self._source_auto_update
        previous_state = self._source_state
        output = self._output_id
        replay_data = self._replay_source_data

        def restore() -> None:
            with (
                self._suspend_descendant_propagation(),
                self._suspend_snapshot_updates(),
            ):
                self.slicer_area.replace_source_data(source, auto_compute=False)
                self.slicer_area._restore_state(state)
                self.slicer_area._file_input = file_input
                self._source_binding, self._source_auto_update = binding, auto
                self._source_state, self._output_id = previous_state, output
                self._snapshot_token, self._source_snapshot_token = (
                    snapshot,
                    source_token,
                )
                self._replay_source_data = replay_data
                self.restore_provenance_owners(owners)
                restore_inputs()
            self.manager.tree_view.refresh(self.uid)

        return restore

    def _replace_imagetool_data(
        self,
        data: xr.DataArray,
        provenance_spec: ToolProvenanceSpec | None,
        *,
        state: _source_state_type = "fresh",
        propagate_descendants: bool,
        preserve_filter: bool = False,
        detach_source_binding: bool = False,
        primary_checkpoint_required: bool = True,
        on_commit: Callable[[], None] | None = None,
        metadata_operations: Sequence[ToolProvenanceOperation] = (),
        restored_revision_id: str | None = None,
        materialize: bool = True,
        installation: contextlib.ExitStack | None = None,
    ) -> None:
        # Refresh of an older parent binding still goes through this installer.
        # Honor an explicit chunk layout even for a small result.
        if data.chunks is not None and ChunkOperation.is_final_step(provenance_spec):
            materialize = False
        if materialize:
            data = data.compute()
        previous_revision_id = self.revision_id_for_role(
            "source", rollback=installation
        )
        view = None
        filtered = None
        if preserve_filter and self.imagetool is not None:
            accepted_filter_operation = (
                self.slicer_area._accepted_filter_provenance_operation
            )
            if accepted_filter_operation is not None:
                view = self.slicer_area._replacement_filter(
                    accepted_filter_operation, data
                )
                filtered = self.slicer_area._filter_operation_result_for_replacement(
                    data,
                    accepted_filter_operation,
                )
        with self._suspend_descendant_propagation(), self._suspend_snapshot_updates():
            if restored_revision_id is None:
                self.slicer_area.replace_source_data(data, auto_compute=materialize)
            else:
                self.slicer_area._replace_recorded_source(data)
            if view is not None:
                self.slicer_area._apply_filter_result(
                    typing.cast("xr.DataArray", filtered),
                    view.apply,
                    view=view,
                    accept=True,
                )
        if on_commit is not None:
            on_commit()
        if detach_source_binding:
            self._source_spec = None
            self._source_binding = None
            self._source_auto_update = False
            self._output_id = None
        self.set_displayed_provenance(provenance_spec, advance_snapshot=False)
        self._replay_source_data = None
        bind_revision_before_refresh = restored_revision_id is not None or bool(
            metadata_operations
        )
        # Publish only after the source revision is bound. Otherwise the graph
        # can capture a second checkpoint for the same restored values.
        if not self._suspend_snapshot_token_updates:
            self._stage_snapshot_token()
        if restored_revision_id is not None:
            self.restore_current_revision_id(restored_revision_id)
        elif metadata_operations:
            revision_id = self.manager._provenance_revisions.add_metadata_edit(
                previous_revision_id,
                self.data_for_role("source"),
                metadata_operations,
                self.provenance_for_role("source"),
                source_owner_uid=self.uid,
            )
            if installation is not None:
                installation.callback(
                    self.manager._provenance_revisions.discard_unpublished, revision_id
                )
            self.restore_current_revision_id(revision_id)
        else:
            self.revision_id_for_role(
                "source",
                primary_checkpoint_required=primary_checkpoint_required,
                rollback=installation,
            )
        if installation is not None:
            # The batch publishes this token and source state after all peers succeed.
            return
        if not self._suspend_snapshot_token_updates:
            self._publish_snapshot_token(
                defer_refresh=not propagate_descendants or bind_revision_before_refresh
            )
        self._set_source_state(state)
        self.manager._mark_node_data_dirty(self.uid)
        if propagate_descendants:
            if bind_revision_before_refresh:
                self.manager._flush_idle_work(
                    key_prefix=("snapshot-token-refresh", self.uid), force=True
                )
            if state == "fresh":
                self.manager._lineage_controller._propagate_source_change_from_uid(
                    self.uid
                )
            else:
                self.manager._lineage_controller._propagate_source_state_from_uid(
                    self.uid, state
                )

    def replace_external_data(
        self,
        data: xr.DataArray,
        provenance: ToolProvenanceSpec | None,
        *,
        replay_source: xr.DataArray | None,
        source_ndim: int,
        source_dtype: np.dtype[typing.Any],
        detach: bool = False,
    ) -> None:
        """Install an incoming scan before notifying its dependents."""

        def commit_input() -> None:
            if isinstance(self, _ImageToolWrapper):
                self.set_source_input_ndim(source_ndim)
                self.set_source_input_dtype(source_dtype)
            if detach or not self.has_source_binding:
                # Keep the old bindings until the new tokens release unused inputs.
                self._legacy_source_history_id = None

        if detach or (provenance is not None and not self.has_source_binding):
            self.replace_with_detached_data(
                checkpoint_data(data) if detach else data,
                provenance,
                replay_source_data=replay_source,
                on_commit=commit_input,
                materialize=False,
            )
            return

        # A tracked input already needs a checkpoint. Read delayed values
        # before plotting so the viewer cannot fetch a different frame.
        area = self.manager.get_imagetool(self.uid).slicer_area
        capture = self.uid in self.manager._operations.graph and has_deferred_variables(
            data
        )
        area.set_data(checkpoint_data(data) if capture else data)
        commit_input()
        if not self.has_source_binding and self._provenance_spec is not None:
            self.set_displayed_provenance(None, advance_snapshot=False)
        if not capture:
            area._notify_source_replaced()
            return

        # Share the protected public layout after ImageTool has applied casts
        # and axis changes. A second checkpoint would copy all the chunks.
        key = uuid.uuid4().hex
        self.manager._provenance_revisions.adopt_result(
            key, self.data_for_role("displayed"), self.provenance_spec, self.uid
        )
        self._stage_snapshot_token()
        self.bind_graph_source(key)
        self._publish_snapshot_token(defer_refresh=True)
        with self._suspend_snapshot_updates():
            area._notify_source_replaced()

    def replace_with_detached_data(
        self,
        data: xr.DataArray,
        provenance_spec: ToolProvenanceSpec | None,
        *,
        propagate_descendants: bool = True,
        preserve_filter: bool = False,
        replay_source_data: xr.DataArray | None,
        primary_checkpoint_required: bool = True,
        on_commit: Callable[[], None] | None = None,
        metadata_operations: Sequence[ToolProvenanceOperation] = (),
        restored_revision_id: str | None = None,
        materialize: bool = True,
        installation: contextlib.ExitStack | None = None,
    ) -> None:
        """Replace displayed ImageTool data with detached provenance."""
        # Validation or the accepted filter can reject a new source before
        # installation. Release any temporary replay checkpoint in that case.
        with contextlib.ExitStack() as rollback:
            if (
                metadata_operations
                and provenance_spec is not None
                and self._provenance_spec is None
                and not self.has_source_binding
                and requires_legacy_replay_source(provenance_spec)
            ):
                provenance_spec = (
                    self.manager._provenance_revisions.normalize_provenance(
                        provenance_spec,
                        replay_source_revision_id=self.revision_id_for_role(
                            "source", rollback=rollback
                        ),
                    )
                )
            provenance_spec = self._normalize_provenance(
                provenance_spec, replay_source_data, rollback=rollback
            )
            self.manager._lineage_controller._validate_detached_replacement(
                self,
                provenance_spec,
            )

            def commit() -> None:
                if on_commit is not None:
                    on_commit()
                saved = rollback.pop_all()
                if installation is not None:
                    installation.callback(saved.close)

            self._replace_imagetool_data(
                data,
                provenance_spec,
                state="fresh",
                propagate_descendants=propagate_descendants,
                preserve_filter=preserve_filter,
                detach_source_binding=True,
                primary_checkpoint_required=primary_checkpoint_required,
                on_commit=commit,
                metadata_operations=metadata_operations,
                restored_revision_id=restored_revision_id,
                materialize=materialize,
                installation=installation,
            )

    def _handle_output_settings_changed(
        self, output_id: str, edit: ToolOutputEdit
    ) -> None:
        if self._suspend_descendant_signal_propagation:
            return
        graph = self.manager._operations.graph
        if self.uid in graph and (tool := self.tool_window) is not None:
            graph.update_tool_output(
                graph.tool_output(self.uid, output_id),
                edit,
                remember=tool._remember_output_changes,
            )
        # Only a released output still bound to this callback needs host work.
        nodes = self.manager._tool_graph.nodes
        if any(
            nodes[uid].legacy_output_id == output_id for uid in self._childtool_indices
        ):
            self.manager._queue_idle_work(
                ("tool-output-refresh", self.uid, output_id),
                functools.partial(self._flush_tool_data_changed, self.uid, output_id),
            )

    def _handle_tool_data_changed(
        self,
        preview: erlab.interactive.utils._ToolPreview | None = None,
        request: ToolRequest | None = None,
    ) -> None:
        manager = self.manager
        if (
            not self._suspend_descendant_signal_propagation
            and not manager._operations.graph.owns_inputs(self.uid)
            and manager._dependency_tracker.source_refresh_queued(self.uid, self.uid)
        ):
            # Callback tools can only check the next request after this one.
            # Native tools already checked the operands before acceptance.
            manager._queue_idle_work(
                ("tool-source-rerun", self.uid),
                functools.partial(self._resume_tool_source_refresh, self.uid, preview),
            )
            return
        tool = self.tool_window

        def committed() -> None:
            if request is not None and request.refresh and tool is not None:
                tool._discard_input_transaction(accepted=True)
            self._sync_tool_provenance_revision()
            manager._mark_node_data_dirty(self.uid)
            if not self._suspend_snapshot_token_updates:
                self._stage_snapshot_token()
                self._schedule_snapshot_token_refresh(defer_refresh=True)
            if not self._suspend_descendant_signal_propagation:
                self._queue_tool_data_refresh()

        if tool is not None and tool._uses_graph():
            if not self._suspend_snapshot_token_updates:
                manager._operations.accept_tool_result(
                    self, preview, request, on_commit=committed
                )
        else:
            self._sync_tool_provenance_revision()
            manager._mark_node_data_dirty(self.uid)
            self._advance_snapshot_token(defer_refresh=True)
            if not self._suspend_descendant_signal_propagation:
                self._queue_tool_data_refresh()

    def _queue_tool_data_refresh(self) -> None:
        self.manager._queue_idle_work(
            ("tool-data-refresh", self.uid),
            functools.partial(self._flush_tool_data_changed, self.uid),
        )

    def _resume_tool_source_refresh(
        self, uid: str, preview: erlab.interactive.utils._ToolPreview | None
    ) -> None:
        """Resume a queued self-refresh after its prior callback has returned."""
        if uid != self.uid:
            return
        manager = self._manager()
        if manager is None or not erlab.interactive.utils.qt_is_valid(manager):
            return
        if manager._tool_graph.nodes.get(self.uid) is not self:
            return
        if manager._lineage_controller._resume_pending_source_refreshes(self.uid):
            return
        self._handle_tool_data_changed(preview)

    def _flush_tool_data_changed(self, uid: str, output_id: str | None = None) -> None:
        if uid != self.uid:
            return
        manager = self._manager()
        if manager is None or not erlab.interactive.utils.qt_is_valid(manager):
            return
        if manager._tool_graph.nodes.get(self.uid) is not self:
            return
        tool_window = self.tool_window
        if tool_window is None:
            return
        if output_id is not None:
            if tool_window.source_state == "fresh":
                manager._lineage_controller._propagate_source_change_from_uid(
                    self.uid, output_id=output_id
                )
            return
        if tool_window.source_state == "fresh":
            manager._lineage_controller._propagate_source_change_from_uid(self.uid)
        else:
            manager._lineage_controller._propagate_source_state_from_uid(
                self.uid,
                tool_window.source_state,
            )
        if tool_window.source_state == "fresh":
            manager._lineage_controller._resume_pending_source_refreshes(self.uid)

    @QtCore.Slot(bool)
    def _handle_tool_source_refresh_aborted(self, resume_pending: bool) -> None:
        manager = self._manager()
        if manager is None or not erlab.interactive.utils.qt_is_valid(manager):
            return
        if manager._tool_graph.nodes.get(self.uid) is not self:
            return
        tool_window = self.tool_window
        if tool_window is None:
            return
        self._sync_input_readers()
        if manager._operations.graph.owns_inputs(self.uid):
            return
        if not resume_pending:
            manager._dependency_tracker.discard_source_refresh_chain(self.uid)
            return
        if self._suspend_descendant_signal_propagation:
            return
        manager._lineage_controller._propagate_source_state_from_uid(
            self.uid,
            tool_window.source_state,
        )
        manager._lineage_controller._resume_pending_source_refreshes(
            self.uid,
            require_self_refresh=True,
        )

    def _set_source_auto_update(self, value: bool) -> None:
        graph = self.manager._operations.graph
        if self.tool_window is not None:
            self.tool_window._set_source_auto_update(value)
        elif graph.owns_inputs(self.uid):
            graph.set_auto(self.uid, enabled=value)
        else:
            self._source_auto_update = bool(value)
        self._notify_change(_ManagedNodeChange.ROW)
        self.manager._mark_node_state_dirty(self.uid)

    def _set_source_state(self, state: _source_state_type) -> None:
        operations = self.manager._operations
        if not operations.graph.has_recipe(self.uid):
            tool = self.tool_window
            if operations.graph.owns_inputs(self.uid):
                if tool is not None:
                    if (
                        not operations.graph.is_stale(self.uid)
                        and not tool._pending_inputs_current()
                    ):
                        # Undo restored the accepted input while a refit was running.
                        tool.abort_source_refresh()
                    tool._refresh_source_status_widget()
            else:
                if self._source_state == state and (
                    tool is None or tool.source_state == state
                ):
                    return
                self._source_state = state
                if tool is not None and tool.source_state != state:
                    tool._set_source_state(state)
            # Reflecting a graph notification is not a new tool invalidation.
            if not operations.installing(self.uid) and not operations.graph.owns_inputs(
                self.uid
            ):
                operations.graph.set_checkpoint_stale(self.uid, stale=state != "fresh")
        self._notify_change(_ManagedNodeChange.ROW)
        self.manager._mark_node_state_dirty(self.uid)

    def current_source_data(self) -> xr.DataArray:
        if (
            self.pending_workspace_payload is not None
            and not self.materialize_pending_workspace_payload()
        ):
            raise ValueError(
                "Could not read this node's saved data from the workspace file."
            )
        if self.imagetool is not None:
            return self.slicer_area._tool_source_parent_data()
        if self.tool_window is not None:
            return self.tool_window.tool_data.copy(deep=False)
        raise ValueError("Managed node is not available")

    def current_public_data(self) -> xr.DataArray:
        """Return current public data in canonical source dimension order."""
        if (
            self.pending_workspace_payload is not None
            and not self.materialize_pending_workspace_payload()
        ):
            raise ValueError(
                "Could not read this node's saved data from the workspace file."
            )
        if self.imagetool is not None:
            data = self.slicer_area.displayed_data
            source_dims = tuple(self.slicer_area._data.dims)
            if data.dims != source_dims:
                data = data.transpose(*source_dims, transpose_coords=True)
            return data.copy(deep=False)
        if self.tool_window is not None:
            return self.tool_window.tool_data.copy(deep=False)
        raise ValueError("Managed node is not available")

    def parent_source_data(self) -> xr.DataArray:
        return self.manager._lineage_controller._parent_source_data_for_uid(self.uid)

    def eventFilter(
        self, obj: QtCore.QObject | None = None, event: QtCore.QEvent | None = None
    ) -> bool:
        event_type = None if event is None else event.type()
        tracked_event_types = (
            QtCore.QEvent.Type.Show,
            QtCore.QEvent.Type.Hide,
            QtCore.QEvent.Type.Move,
            QtCore.QEvent.Type.Resize,
            QtCore.QEvent.Type.WindowStateChange,
        )
        if obj == self.window and event_type in tracked_event_types:
            if event_type == QtCore.QEvent.Type.Show:
                self._has_been_shown = True
            if self.imagetool is not None and event_type == QtCore.QEvent.Type.Show:
                erlab.interactive.utils.single_shot(
                    self.slicer_area, 0, self.slicer_area._ensure_secondary_plots
                )
                erlab.interactive.utils.single_shot(
                    self.slicer_area, 0, self.slicer_area._update_if_delayed
                )

            mark_dirty = (
                self.manager._workspace_state.loading_depth == 0
                and self.manager._workspace_state.saving_depth == 0
                and not self.manager._workspace_state.closing_document
            )

            def _mark_visibility_changed() -> None:
                self.visibility_changed(mark_dirty=mark_dirty)

            erlab.interactive.utils.single_shot(
                self,
                0,
                _mark_visibility_changed,
            )
        return super().eventFilter(obj, event)

    @QtCore.Slot()
    @QtCore.Slot(str)
    def update_title(self, title: str | None = None) -> None:
        del title
        if self.imagetool is not None:
            self.imagetool.setWindowTitle(self.label_text)
            self._notify_change(_ManagedNodeChange.ROW)

    @QtCore.Slot()
    def visibility_changed(self, *, mark_dirty: bool = True) -> None:
        window = self.window
        if isinstance(window, QtWidgets.QWidget) and self._has_been_shown:
            self._recent_geometry = window.saveGeometry()
            if mark_dirty:
                self.manager._workspace_controller._mark_workspace_dirty(
                    uid=self.uid, state=True, display=self.imagetool is not None
                )

    @QtCore.Slot()
    def show(self) -> None:
        if not self.materialize_pending_workspace_payload():
            return
        window = self.window
        if window is None:
            return
        first_show = not self._has_been_shown and self._recent_geometry is None
        if not window.isVisible() and not first_show:
            recent_geometry = self._recent_geometry
            if recent_geometry is not None:
                window.restoreGeometry(recent_geometry)

        erlab.interactive.utils.activate_window(window)

    @QtCore.Slot()
    def hide(self) -> None:
        window = self.window
        if window is not None:
            window.hide()

    @QtCore.Slot()
    def dispose(self) -> bool:
        try:
            self.window = None
        except _ManagedWindowCloseRejected:
            return False
        self._clear_pending_workspace_link_slicer_cache()
        self._workspace_sources.clear()
        return True

    @QtCore.Slot()
    def reload(self) -> None:
        if self.imagetool is not None:
            self.slicer_area.reload()

    def reload_source_data(self) -> bool:
        """Reload this node through its one applicable framework path."""
        if self.manager._operations.graph.owns_inputs(self.uid):
            return self.manager._operations.update(self.uid, reload=True)
        if self.tool_window is None:
            if not self.is_imagetool:
                return False
            try:
                tool = self.manager.get_imagetool(self.uid)
            except (KeyError, ValueError):
                return False
            return tool.slicer_area._reload()
        return self.manager._lineage_controller._refresh_tool_inputs(
            self.uid,
            allow_recorded=True,
            force_live_reload=True,
        )

    def can_reload_source_data(self) -> bool:
        if self.tool_window is not None:
            return self.reload_unavailable_reason() is None
        return False

    def reload_unavailable_reason(self) -> str | None:
        if self.manager._operations.graph.owns_inputs(self.uid):
            return self.manager._operations.reload_problem(self.uid)
        tool = self.tool_window
        if tool is None:
            return "The selected tool is no longer available. Select an open item."
        return self.manager._lineage_controller._input_resolution_plan(
            tool.script_inputs,
            target_node_uid=self.uid,
            force_live_reload=True,
        ).unavailable_reason

    @QtCore.Slot()
    def _handle_tool_info_changed(self) -> None:
        manager = self._manager()
        if manager is None or not erlab.interactive.utils.qt_is_valid(manager):
            return
        if manager._tool_graph.nodes.get(self.uid) is not self:
            return
        self._invalidate_info_text_cache()
        manager._mark_tool_info_dirty(self.uid)
        self._notify_change(_ManagedNodeChange.INFO)

    @QtCore.Slot()
    def _handle_tool_state_changed(self) -> None:
        manager = self._manager()
        if manager is None or not erlab.interactive.utils.qt_is_valid(manager):
            return
        if manager._tool_graph.nodes.get(self.uid) is not self:
            return
        self._sync_tool_provenance_revision()
        manager._mark_node_state_dirty(self.uid)

    @QtCore.Slot()
    def _handle_tool_provenance_changed(self) -> None:
        self._sync_input_readers()
        self._sync_tool_provenance_revision(refresh_dependency=True)

    @QtCore.Slot()
    def _handle_imagetool_state_changed(self) -> None:
        if self.manager._workspace_state.closing_document:
            return
        self._invalidate_preview_image_cache()
        self.manager._mark_node_state_dirty(self.uid)

    @QtCore.Slot()
    def _handle_imagetool_displayed_layout_changed(self) -> None:
        operations = self.manager._operations
        if (
            self._suspend_snapshot_token_updates
            or operations.installing(self.uid)
            or (self.uid not in operations.graph and self._source_spec is None)
        ):
            self._advance_displayed_snapshot_token(defer_refresh=True)
            return
        from erlab._provenance._operations import TransposeOperation

        operation = TransposeOperation(
            dims=self.slicer_area._public_source_dims_for_current_layout()
        )
        with operations.authored_edit(self, operation, input_role="source"):
            if self._source_spec is not None:
                self._source_spec = self._source_spec.append_operations(operation)
            if (spec := self.provenance_spec) is not None:
                self.set_displayed_provenance(
                    spec.append_operations(operation), advance_snapshot=False
                )
            self._advance_snapshot_token(defer_refresh=True)
            if self.slicer_area._accepted_filter_provenance_operation is not None:
                self._advance_displayed_snapshot_token(defer_refresh=True)

    @QtCore.Slot()
    def _handle_imagetool_provenance_changed(self) -> None:
        self._mark_provenance_changed(refresh_display=True)

    @QtCore.Slot()
    def _handle_imagetool_data_edited(self) -> None:
        self._invalidate_info_text_cache()
        self._invalidate_preview_image_cache()
        self.manager._mark_node_data_dirty(self.uid)
        self._notify_change(_ManagedNodeChange.INFO)

    @QtCore.Slot()
    def _handle_imagetool_source_data_changed(self) -> None:
        if self._output_id is not None and not self._suspend_snapshot_token_updates:
            # An external replacement is independent of the old callback.
            # A managed Refresh installs its data with these updates suspended.
            with self._suspend_snapshot_updates():
                self.set_detached_provenance(None, replay_source_data=None)
        self._advance_source_snapshot_token(defer_refresh=True)
        if (
            not self._suspend_snapshot_token_updates
            and self._legacy_source_history_id is not None
            and self.uid not in self.manager._operations.graph
        ):
            # A managed entry publishes the next input on the displayed-data
            # signal, even if another window retains the previous input.
            self.revision_id_for_role(
                "source",
                primary_checkpoint_required=(
                    not self.slicer_area._source_reload_in_progress
                ),
            )

    @QtCore.Slot()
    def _handle_imagetool_backing_changed(self) -> None:
        self._invalidate_info_text_cache()
        self.manager._mark_node_data_dirty(self.uid)
        self._notify_change(_ManagedNodeChange.ROW | _ManagedNodeChange.INFO)

    def _update_from_parent_source(self) -> bool:
        if self.manager._operations.graph.owns_inputs(self.uid):
            return self.manager._operations.update(self.uid)
        if not self.materialize_pending_workspace_payload():
            return False
        if self.tool_window is not None:
            return self.manager._lineage_controller._refresh_tool_inputs(
                self.uid,
                allow_recorded=True,
            )

        with self.manager._extensions.execution.capture_replay_sources() as publication:
            try:
                if self._output_id is not None:
                    parent_tool = self.manager._parent_node(self).tool_window
                    if parent_tool is not None and parent_tool.source_state != "fresh":
                        self.manager._lineage_controller._propagate_source_state_from_uid(
                            self.uid, parent_tool.source_state
                        )
                        return False
                    payload = self._resolved_output_payload()
                    if payload is None:
                        self._set_source_state("unavailable")
                        return False
                    resolved, provenance_spec = payload
                else:
                    if not self.has_source_binding:
                        return False
                    parent_data = self.parent_source_data()
                    source_spec = self._materialized_source_spec(parent_data)
                    resolved = self.manager._apply_provenance(
                        source_spec,
                        parent_data,
                        reason="refresh this ImageTool from its parent",
                    )
                    provenance_spec = self.manager._parent_node(self).derive_provenance(
                        source_spec, parent_data
                    )
                publication.require_current_for_publication()
                self._replace_imagetool_data(
                    resolved,
                    provenance_spec,
                    propagate_descendants=True,
                    preserve_filter=True,
                    primary_checkpoint_required=False,
                )
            except Exception:
                self.manager._lineage_controller._propagate_source_state_from_uid(
                    self.uid, "unavailable"
                )
                return False
            publication.publish()

        return True

    def handle_parent_source_replaced(self, parent_data: xr.DataArray | None) -> bool:
        if self.manager._operations.graph.has_recipe(self.uid):
            # The graph already followed the accepted tool preview.
            return False
        if self.tool_window is not None:
            # The dependency tracker owns every ToolWindow input edge. The tree
            # parent controls placement only.
            return False

        if self._output_id is not None and (
            not self._source_auto_update or self.imagetool is None
        ):
            # Output-bound child ImageTools may be expensive or currently deferred.
            # Defer recomputation until the user explicitly refreshes or opens them
            # instead of resolving payloads through a missing/hidden slicer.
            if self.source_state != "stale":
                self._set_source_state("stale")
            return False

        if self.imagetool is None and self.has_source_binding:
            self._set_source_state("stale")
            return False

        with self.manager._extensions.execution.capture_replay_sources() as publication:
            try:
                if self._output_id is not None:
                    payload = self._resolved_output_payload()
                    if payload is None:
                        self._set_source_state("unavailable")
                        return False
                    resolved, provenance_spec = payload
                else:
                    if not self.has_source_binding:
                        return False
                    if parent_data is None:
                        self._set_source_state("unavailable")
                        return False
                    source_spec = self._materialized_source_spec(parent_data)
                    resolved = self.manager._apply_provenance(
                        source_spec,
                        parent_data,
                        reason="refresh this ImageTool from its parent",
                    )
                    provenance_spec = self.manager._parent_node(self).derive_provenance(
                        source_spec, parent_data
                    )
            except Exception:
                self._set_source_state("unavailable")
                return False

            if self._source_auto_update:
                try:
                    publication.require_current_for_publication()
                    self._replace_imagetool_data(
                        resolved,
                        provenance_spec,
                        propagate_descendants=False,
                        preserve_filter=True,
                        primary_checkpoint_required=False,
                    )
                except Exception:
                    self._set_source_state("unavailable")
                    return False
                publication.publish()
                return True
            self._set_source_state("stale")
            return False

    def _source_update_dialog_state(
        self,
    ) -> _source_state_type | typing.Literal["missing_result"]:
        """Explain a missing tool result without changing the saved source state."""
        state = self.source_state
        if (
            state == "fresh"
            or self._output_id is None
            or self.parent_uid is None
            or self.manager._operations.graph.has_recipe(self.uid)
            or self.pending_workspace_payload is not None
        ):
            return state
        parent = self.manager._tool_graph.nodes.get(self.parent_uid)
        if parent is None or parent.pending_workspace_payload is not None:
            return state
        tool = parent.tool_window
        if (
            tool is not None
            and parent.source_state == "fresh"
            and tool._output_needs_calculation(self._output_id)
        ):
            return "missing_result"
        return state

    def show_source_update_dialog(
        self, *, parent: QtWidgets.QWidget | None = None
    ) -> int:
        if not self.has_source_binding:
            return int(QtWidgets.QDialog.DialogCode.Rejected)

        dialog = erlab.interactive.utils._ToolSourceUpdateDialog(
            parent if parent is not None else self.manager,
            state=self._source_update_dialog_state(),
            auto_update=self.source_auto_update,
        )
        result = dialog.exec()
        if result == int(QtWidgets.QDialog.DialogCode.Accepted):
            if self.tool_window is not None:
                self.tool_window._set_source_auto_update(
                    dialog.auto_update_check.isChecked()
                )
            else:
                self._set_source_auto_update(dialog.auto_update_check.isChecked())
            if dialog.update_requested and self.source_state == "stale":
                self.manager._lineage_controller._refresh_source_chain_to_uid(self.uid)
        return result

    @QtCore.Slot(object)
    def _handle_source_data_replaced(self, parent_data: object) -> None:
        if self.pending_workspace_memory_payload is not None:
            if self.manager._workspace_state.loading_depth > 0:
                return
            self.clear_pending_workspace_payload()
        self.manager._mark_node_data_dirty(self.uid)
        # ImageSlicerArea has already restored the public layout for this signal.
        self._advance_displayed_snapshot_token(
            defer_refresh=True,
            displayed_data=(
                parent_data
                if isinstance(parent_data, xr.DataArray)
                and self.pending_workspace_payload is None
                else None
            ),
        )
        if self._suspend_descendant_signal_propagation:
            return
        if (
            not isinstance(parent_data, xr.DataArray)
            and self.window is None
            and self.pending_workspace_payload is None
        ):
            # A detached node has no source. A deferred window still has one.
            self.manager._lineage_controller._propagate_source_state_from_uid(
                self.uid, "unavailable"
            )
            return
        self.manager._lineage_controller._propagate_source_change_from_uid(
            self.uid, parent_data if isinstance(parent_data, xr.DataArray) else None
        )


class _ImageToolWrapper(_ManagedWindowNode):
    """Root ImageTool node wrapper used by ImageToolManager."""

    def __init__(
        self,
        manager: ImageToolManager,
        index: int,
        uid: str,
        tool: ImageTool | None,
        watched_var: tuple[str, str] | None = None,
        watched_workspace_link_id: str | None = None,
        watched_source_label: str | None = None,
        watched_source_uid: str | None = None,
        watched_connected: bool = True,
        source_input_ndim: int | None = None,
        source_input_dtype: np.dtype[typing.Any] | str | None = None,
        *,
        provenance_spec: ToolProvenanceSpec | None = None,
        source_spec: ToolProvenanceSpec | None = None,
        source_binding: ImageToolSelectionSourceBinding | None = None,
        source_auto_update: bool = False,
        source_state: _ManagedWindowNode._source_state_type = "fresh",
        replay_source_data: xr.DataArray | None = None,
        snapshot_token: str | None = None,
        source_snapshot_token: str | None = None,
        created_time: datetime.datetime | str | bytes | None = None,
        note: str | bytes | None = None,
        name: str | None = None,
    ) -> None:
        self._index = index
        self._watched_varname: str | None = None
        self._watched_uid: str | None = None
        self._watched_workspace_link_id: str | None = None
        self._watched_source_label: str | None = None
        self._watched_source_uid: str | None = None
        self._watched_connected: bool = False
        self._source_input_ndim = source_input_ndim
        self._source_input_dtype: np.dtype[typing.Any] | None = (
            np.dtype(source_input_dtype) if source_input_dtype is not None else None
        )
        if watched_var is not None:
            self._watched_varname, self._watched_uid = watched_var
            self._watched_workspace_link_id = watched_workspace_link_id
            self._watched_source_label = watched_source_label
            self._watched_source_uid = watched_source_uid
            self._watched_connected = watched_connected

        super().__init__(
            manager,
            uid,
            None,
            tool,
            window_kind="imagetool",
            name=name,
            provenance_spec=provenance_spec,
            source_spec=source_spec,
            source_binding=source_binding,
            source_auto_update=source_auto_update,
            source_state=source_state,
            replay_source_data=replay_source_data,
            snapshot_token=snapshot_token,
            source_snapshot_token=source_snapshot_token,
            created_time=created_time,
            note=note,
        )

    @property
    def index(self) -> int:
        return self._index

    @property
    def watched(self) -> bool:
        return self._watched_varname is not None and self._watched_uid is not None

    def set_watched_binding(
        self,
        varname: str,
        uid: str,
        *,
        workspace_link_id: str | None = None,
        source_label: str | None = None,
        source_uid: str | None = None,
        connected: bool = True,
    ) -> None:
        """Bind this root ImageTool to a watched variable."""
        provenance_changed = varname != self._watched_varname
        self._watched_varname = varname
        self._watched_uid = uid
        self._watched_workspace_link_id = workspace_link_id
        self._watched_source_label = source_label
        self._watched_source_uid = source_uid
        self._watched_connected = connected
        if provenance_changed:
            self._mark_provenance_changed()

    def watched_metadata(self) -> dict[str, typing.Any]:
        """Return JSON-serializable watched binding metadata."""
        if not self.watched:
            return {}
        return {
            "varname": self._watched_varname,
            "uid": self._watched_uid,
            "workspace_link_id": self._watched_workspace_link_id,
            "source_label": self._watched_source_label,
            "source_uid": self._watched_source_uid,
            "connected": self._watched_connected,
        }

    def set_source_input_ndim(self, ndim: int | None) -> None:
        """Track the latest dimensionality of the root source before UI promotion."""
        if self._source_input_ndim == ndim:
            return
        self._source_input_ndim = ndim
        self.manager._mark_node_state_dirty(self.uid)

    def set_source_input_dtype(self, dtype: np.dtype[typing.Any] | str | None) -> None:
        """Track the latest dtype of the root source before UI promotion."""
        dtype = np.dtype(dtype) if dtype is not None else None
        if dtype == self._source_input_dtype:
            return
        self._source_input_dtype = dtype
        if self.watched:
            self._mark_provenance_changed()
        self.manager._mark_node_state_dirty(self.uid)

    @property
    def source_input_ndim(self) -> int | None:
        return self._source_input_ndim

    def _load_source_input_dtype(self) -> np.dtype[typing.Any] | None:
        return self._source_input_dtype

    def _watched_input_provenance_spec(
        self,
        *,
        source_input_dtype: np.dtype[typing.Any] | str | None = None,
    ) -> ToolProvenanceSpec | None:
        varname = self._watched_varname
        if (
            not self.watched
            or varname is None
            or not varname.isidentifier()
            or keyword.iskeyword(varname)
        ):
            return None
        seed_source = varname
        input_dtype = (
            self._source_input_dtype
            if source_input_dtype is None
            else np.dtype(source_input_dtype)
        )
        if input_dtype not in (
            None,
            np.dtype(np.float32),
            np.dtype(np.float64),
        ):
            seed_source = f"{seed_source}.astype(np.float64)"
        spec = script(
            start_label=f"Start from watched variable {varname!r}",
            seed_code=f"derived = {seed_source}",
            active_name="derived",
        )
        return spec.append_final_rename(_normalize_dataarray_name(self.name))

    def _watched_root_provenance_spec(self) -> ToolProvenanceSpec | None:
        if self._provenance_spec is not None or self._source_spec is not None:
            return None
        return self._watched_input_provenance_spec()

    @property
    def provenance_spec(
        self,
    ) -> ToolProvenanceSpec | None:
        base_provenance = super().provenance_spec
        if base_provenance is not None:
            return base_provenance
        return self._watched_root_provenance_spec()

    @property
    def label_text(self) -> str:
        title = f"{self.index}"
        base_label = self.base_label_text
        if base_label:
            title += f": {base_label}"
        title += self.file_suffix_text
        return title

    def current_source_data(self) -> xr.DataArray:
        return self._finalize_script_input_data(super().current_source_data())

    def _finalize_script_input_data(self, data: xr.DataArray) -> xr.DataArray:
        data = super()._finalize_script_input_data(data)
        if self._source_input_ndim == 1:
            return mark_promoted_1d_source(data)
        return data

    @QtCore.Slot()
    def unwatch(self) -> None:
        if self.watched:
            self.manager._sigWatchedDataEdited.emit(
                self._watched_varname, self._watched_uid, "removed"
            )
            self._watched_varname = None
            self._watched_uid = None
            self._watched_workspace_link_id = None
            self._watched_source_label = None
            self._watched_source_uid = None
            self._watched_connected = False
            self._mark_provenance_changed()
            self._notify_change(
                _ManagedNodeChange.PRESENTATION | _ManagedNodeChange.DEPENDENTS
            )
            self.manager._mark_node_state_dirty(self.uid)

    @QtCore.Slot()
    def _trigger_watched_update(self) -> None:
        if self.watched:
            self.manager._sigWatchedDataEdited.emit(
                self._watched_varname, self._watched_uid, "updated"
            )

    @property
    def display_text(self) -> str:
        return self.label_text

    @property
    def window(self) -> QtWidgets.QWidget | None:
        return super().window

    @window.setter
    def window(self, value: QtWidgets.QWidget | None) -> None:
        old_imagetool = self.imagetool
        base_window: typing.Any = _ManagedWindowNode.window
        base_window.fset(self, value)
        if old_imagetool is not None:
            with contextlib.suppress(TypeError, RuntimeError):
                old_imagetool.slicer_area.sigDataEdited.disconnect(
                    self._trigger_watched_update
                )
        if isinstance(value, ImageTool):
            value.slicer_area.sigDataEdited.connect(self._trigger_watched_update)

    def take_window(self) -> QtWidgets.QWidget | None:
        old_imagetool = self.imagetool
        window = super().take_window()
        if old_imagetool is not None:
            with contextlib.suppress(TypeError, RuntimeError):
                old_imagetool.slicer_area.sigDataEdited.disconnect(
                    self._trigger_watched_update
                )
        return window
