from __future__ import annotations

import contextlib
import functools
import html
import logging
import pathlib
import tempfile
import traceback
import typing
import uuid

import numpy as np
import xarray as xr
from qtpy import QtCore, QtGui, QtWidgets

import erlab
import erlab.interactive.imagetool.manager._workspace._saving as workspace_saving
import erlab.interactive.imagetool.slicer
from erlab._provenance import Follow
from erlab._provenance._graph import DisplayFilter
from erlab._provenance._model import (
    ScriptInput,
    ToolProvenanceOperation,
    ToolProvenanceSpec,
    compose_display_provenance,
    compose_full_provenance,
    public_data,
)
from erlab._provenance._operations import (
    AssignCoord1DOperation,
    AssignScalarCoordOperation,
    ImageToolSelectionSourceBinding,
)
from erlab._provenance._settings import ExecutionSettings
from erlab.interactive._file_loaders import builtin_file_loader_for_id
from erlab.interactive.imagetool import _kspace_conversion
from erlab.interactive.imagetool._mainwindow import ImageTool
from erlab.interactive.imagetool._provenance._trust import provenance_code_trust_entries
from erlab.interactive.imagetool.manager._dependency import _combine_source_states
from erlab.interactive.imagetool.manager._dialogs import (
    _BatchOperationDialog,
    _ConcatDialog,
    _LinkSettingsDialog,
    _RenameDialog,
    _StoreDialog,
    _WeightedFtoolDialog,
)
from erlab.interactive.imagetool.manager._operation_graph import (
    OperationTarget,
    batch_target,
)
from erlab.interactive.imagetool.manager._widgets import _WATCHED_VAR_COLORS
from erlab.interactive.imagetool.manager._window_layout import (
    _WindowLayoutDialog,
    frame_margins,
    frame_rects_fit_windows,
    window_layout_rects,
)
from erlab.interactive.imagetool.manager._wrapper import (
    _ImageToolWrapper,
    _ManagedWindowNode,
    _normalize_dataarray_name,
)

if typing.TYPE_CHECKING:
    import datetime
    from collections.abc import Iterable, Iterator, Mapping

    from erlab.interactive.imagetool.manager._mainwindow import ImageToolManager
    from erlab.interactive.imagetool.viewer import ImageSlicerArea

logger = logging.getLogger(__name__)


class _DuplicateMaterializationError(RuntimeError):
    """A workspace payload already reported its materialization failure."""


class _ActionsController:
    def __init__(self, manager: ImageToolManager) -> None:
        self._manager = manager
        self.__rename_dialog: _RenameDialog | None = None
        self.__concat_dialog: _ConcatDialog | None = None
        self.__batch_dialog: _BatchOperationDialog | None = None
        self.__window_layout_dialog: _WindowLayoutDialog | None = None
        self._window_layout_target_uids: tuple[str, ...] = ()

    @property
    def _rename_dialog(self) -> _RenameDialog:
        if self.__rename_dialog is None:
            self.__rename_dialog = _RenameDialog(self._manager)
        return self.__rename_dialog

    def rename_selected(self) -> None:
        """Rename selected ImageTool windows."""
        selected_images = self._manager._selected_imagetool_targets()
        selected_tools = self._manager._selected_tool_uids()
        if len(selected_images) + len(selected_tools) == 1:
            target = selected_images[0] if selected_images else selected_tools[0]
            if isinstance(target, str) and self._manager._is_figure_uid(target):
                pane = self._manager._figure_collection.pane
                if pane is None:
                    return
                item = self._manager._figure_collection.item_for_uid(target)
                if item is not None:
                    pane.list_widget.editItem(item)
                return
            self._manager.tree_view.edit(
                self._manager.tree_view._model._row_index(target)
            )
            return

        if selected_tools:
            return

        selected_nodes = [
            self._manager._node_for_target(target) for target in selected_images
        ]
        dlg = self._rename_dialog
        dlg.set_names(
            [node.uid for node in selected_nodes],
            [node.name for node in selected_nodes],
        )
        dlg.open()

    @property
    def _window_layout_dialog(self) -> _WindowLayoutDialog:
        if self.__window_layout_dialog is None:
            self.__window_layout_dialog = _WindowLayoutDialog(self._manager)
            self.__window_layout_dialog.accepted.connect(self._apply_window_layout)
        return self.__window_layout_dialog

    def arrange_selected_windows(self) -> None:
        """Open layout controls for the selected managed windows."""
        target_uids = tuple(self._manager._selected_layout_uids())
        if len(target_uids) < 2:
            return
        self._window_layout_target_uids = target_uids
        dialog = self._window_layout_dialog
        dialog.set_window_count(len(target_uids))
        dialog.open()

    @staticmethod
    def _restore_window_layout_snapshots(
        snapshots: list[
            tuple[
                QtWidgets.QWidget,
                bool,
                QtCore.Qt.WindowState,
                QtCore.QRect,
            ]
        ],
    ) -> None:
        for window, visible, state, geometry in snapshots:
            window.showNormal()
            window.setGeometry(geometry)
            window.setWindowState(state)
            window.setVisible(visible)

    def _apply_window_layout(self) -> None:
        dialog = self.__window_layout_dialog
        if dialog is None:
            return
        windows: list[QtWidgets.QWidget] = []
        for uid in self._window_layout_target_uids:
            node = self._manager._tool_graph.nodes.get(uid)
            if node is None or not node.materialize_pending_workspace_payload():
                return
            window = node.window
            if window is None or not erlab.interactive.utils.qt_is_valid(window):
                return
            windows.append(window)

        screen = self._manager.screen() or QtGui.QGuiApplication.primaryScreen()
        if screen is None:  # pragma: no cover
            return
        try:
            frame_rects = window_layout_rects(
                screen.availableGeometry(),
                len(windows),
                dialog.layout_mode,
                dialog.primary_count,
                dialog.spacing,
                dialog.reverse_order,
            )
        except ValueError as error:
            QtWidgets.QMessageBox.warning(
                self._manager,
                "Unable to Arrange Windows",
                str(error),
            )
            return
        snapshots: list[
            tuple[
                QtWidgets.QWidget,
                bool,
                QtCore.Qt.WindowState,
                QtCore.QRect,
            ]
        ] = []
        for window in windows:
            state = window.windowState()
            geometry = window.normalGeometry()
            if not (
                state
                & (
                    QtCore.Qt.WindowState.WindowMaximized
                    | QtCore.Qt.WindowState.WindowFullScreen
                )
                and geometry.isValid()
            ):
                geometry = window.geometry()
            snapshots.append((window, window.isVisible(), state, geometry))
        try:
            with self._manager._workspace_load_context():
                for window in windows:
                    window.showNormal()
                    window.ensurePolished()
                layout_fits = frame_rects_fit_windows(windows, frame_rects)
                if not layout_fits:
                    self._restore_window_layout_snapshots(snapshots)
            if not layout_fits:
                QtWidgets.QMessageBox.warning(
                    self._manager,
                    "Unable to Arrange Windows",
                    "The selected layout does not leave enough room for the "
                    "minimum size of every window. Reduce the spacing or use fewer "
                    "rows or columns.",
                )
                return
            for window, frame_rect in zip(windows, frame_rects, strict=True):
                window.setGeometry(frame_rect.marginsRemoved(frame_margins(window)))
                window.show()
                window.raise_()
        except (RuntimeError, TypeError, ValueError):
            with self._manager._workspace_load_context():
                self._restore_window_layout_snapshots(snapshots)
            logger.exception(
                "Error while arranging selected windows",
                extra={"suppress_ui_alert": True},
            )
            erlab.interactive.utils.MessageDialog.critical(
                self._manager,
                "Error",
                "An error occurred while arranging the selected windows.",
                detailed_text=erlab.interactive.utils._format_traceback(
                    traceback.format_exc()
                ),
            )

    def duplicate_selected(self) -> None:
        """Duplicate selected windows."""
        indices = list(self._manager._selected_imagetool_targets())
        child_uids = list(self._manager._selected_tool_uids())
        self._manager.tree_view.deselect_all()

        selection_model = typing.cast(
            "QtCore.QItemSelectionModel", self._manager.tree_view.selectionModel()
        )
        try:
            for index in indices:
                new_index = self._manager.duplicate_imagetool(index)

                qmodelindex = self._manager.tree_view._model._row_index(new_index)

                selection_model.select(
                    QtCore.QItemSelection(qmodelindex, qmodelindex),
                    QtCore.QItemSelectionModel.SelectionFlag.Select,
                )

            for uid in child_uids:
                new_uid = self._manager.duplicate_childtool(uid)

                if self._manager._is_figure_uid(new_uid):
                    self._manager._figure_collection.select_uid(new_uid)
                    continue

                qmodelindex = self._manager.tree_view._model._row_index(new_uid)

                selection_model.select(
                    QtCore.QItemSelection(qmodelindex, qmodelindex),
                    QtCore.QItemSelectionModel.SelectionFlag.Select,
                )
        except _DuplicateMaterializationError:
            return
        except Exception:
            self._manager._show_operation_error(
                "Error while duplicating selected windows",
                "An error occurred while duplicating the selected window.",
            )

    def promote_selected(self) -> None:
        """Promote the selected nested ImageTool to a top-level window."""
        uid = self._manager._selected_promotable_child_imagetool_uid()
        if uid is None:
            return

        msg_box = QtWidgets.QMessageBox(self._manager)
        msg_box.setIcon(QtWidgets.QMessageBox.Icon.Warning)
        msg_box.setText("Promote selected ImageTool to a top-level window?")
        if self._manager._operations.graph.has_recipe(uid):
            msg_box.setInformativeText(
                "The ImageTool will keep its inputs and automatic update setting."
            )
        else:
            msg_box.setInformativeText(
                "This will detach the ImageTool from its parent. Live update linkage "
                "and automatic updates from the parent will be removed, but existing "
                "provenance and derivation metadata will be retained as detached "
                "history."
            )
        msg_box.setStandardButtons(
            QtWidgets.QMessageBox.StandardButton.Yes
            | QtWidgets.QMessageBox.StandardButton.Cancel
        )
        msg_box.setDefaultButton(QtWidgets.QMessageBox.StandardButton.Cancel)

        if msg_box.exec() != QtWidgets.QMessageBox.StandardButton.Yes:
            return

        self._manager.promote_child_imagetool(uid)

    def promote_child_imagetool(self, uid: str) -> int:
        """Promote the nested ImageTool identified by ``uid`` to a top-level row."""
        self._manager._commit_note_editor()
        node = self._manager._child_node(uid)
        if not node.is_imagetool:
            raise KeyError(f"Target {uid!r} is not an ImageTool")
        if not node.materialize_pending_workspace_payload():
            raise RuntimeError(
                "Could not read this ImageTool's saved data from the workspace file."
            )
        replay_source_expected = (
            node.parent_uid is not None
            and node.source_spec is not None
            and self._manager._parent_node(node).has_replay_source
        )
        replay_source_data = node.resolved_replay_source_data()
        if replay_source_expected and replay_source_data is None:
            raise RuntimeError(
                "Could not read this ImageTool's saved replay source from the "
                "workspace file."
            )

        row_index = self._manager.tree_view._model._row_index(uid)
        was_expanded = row_index.isValid() and self._manager.tree_view.isExpanded(
            row_index
        )

        promoted_window = node.take_window()
        if not isinstance(promoted_window, ImageTool):
            raise TypeError(f"Unable to detach ImageTool window for {uid!r}")

        childtool_indices = list(node._childtool_indices)
        childtools = dict(node._childtools)
        created_time = node.created_time
        recent_geometry = node._recent_geometry
        persistence = node.persistence_view()
        provenance_spec = persistence.provenance_spec
        snapshot_token = node.snapshot_token
        source_snapshot_token = node.source_snapshot_token
        current_revision_id = node.current_revision_id
        workspace_sources = node._workspace_sources
        note = node.note

        with self._manager._workspace_load_context():
            self._manager.tree_view.childtool_removed(uid)
            self._manager._unregister_node_view(uid)
            new_index = self._manager.add_imagetool(
                promoted_window,
                show=False,
                uid=uid,
                provenance_spec=provenance_spec,
                replay_source_data=replay_source_data,
                snapshot_token=snapshot_token,
                source_snapshot_token=source_snapshot_token,
                created_time=created_time,
                note=note,
            )
        wrapper = self._manager._tool_graph.root_wrappers[new_index]
        wrapper._workspace_sources = workspace_sources
        node._workspace_sources = {}
        operations = self._manager._operations
        if uid in operations.graph:
            operations.promote(wrapper)
        else:
            wrapper.restore_current_revision_id(current_revision_id)
        wrapper._recent_geometry = recent_geometry
        self._manager._tool_graph.replace_child_references(
            wrapper.uid, childtool_indices, childtools
        )
        if wrapper.imagetool is not None:
            wrapper.imagetool.setWindowTitle(wrapper.label_text)
        node.deleteLater()

        promoted_index = self._manager.tree_view._model._row_index(new_index)
        if was_expanded:
            self._manager.tree_view.expand(promoted_index)
        self._manager.tree_view.deselect_all()
        selection_model = typing.cast(
            "QtCore.QItemSelectionModel", self._manager.tree_view.selectionModel()
        )
        selection_model.select(
            QtCore.QItemSelection(promoted_index, promoted_index),
            QtCore.QItemSelectionModel.SelectionFlag.Select,
        )
        self._manager.tree_view.setCurrentIndex(promoted_index)
        self._manager.tree_view.scrollTo(promoted_index)
        self._manager.tree_view.refresh(new_index)
        self._manager._refresh_dependency_dependents(uid)
        self._manager._update_actions()
        self._manager._mark_workspace_structure_dirty("Promoted child ImageTool")
        return new_index

    def link_selected(self, link_colors: bool = True, deselect: bool = True) -> None:
        """Link selected ImageTool windows."""
        targets = self._manager._selected_imagetool_targets()
        current = self._manager.tree_view.currentIndex().internalPointer()
        if isinstance(current, _ImageToolWrapper):
            current_target: int | str | None = current.index
        elif isinstance(current, str) and self._manager._is_imagetool_target(current):
            current_target = current
        else:
            current_target = None
        if current_target in targets:
            targets.remove(current_target)
            targets.insert(0, current_target)
        self._manager.unlink_selected(deselect=False)
        self._manager.link_imagetools(*targets, link_colors=link_colors)
        if deselect:
            self._manager.tree_view.deselect_all()

    @staticmethod
    def _link_colors_for_node(node: _ImageToolWrapper | _ManagedWindowNode) -> bool:
        if node.workspace_link_key is not None:
            return node.workspace_link_colors
        proxy = None if node.imagetool is None else node.slicer_area._linking_proxy
        return proxy is not None and proxy.link_colors

    def _set_link_colors_for_node(
        self, node: _ImageToolWrapper | _ManagedWindowNode, enabled: bool
    ) -> None:
        """Set color linking for the whole group without loading pending windows."""
        proxy = None if node.imagetool is None else node.slicer_area._linking_proxy
        link_keys: set[str] = set()
        if node.workspace_link_key is not None:
            link_keys.add(node.workspace_link_key)
        if proxy is not None:
            for slicer in proxy.children:
                member = self._manager.node_from_slicer_area(slicer)
                if member is not None and member.workspace_link_key is not None:
                    link_keys.add(member.workspace_link_key)

        members = [
            member
            for member in self._manager._tool_graph.nodes.values()
            if member.is_imagetool
            and (
                member.workspace_link_key in link_keys
                or (
                    proxy is not None
                    and member.imagetool is not None
                    and member.slicer_area._linking_proxy is proxy
                )
            )
        ]
        for member in members:
            member_proxy = (
                None if member.imagetool is None else member.slicer_area._linking_proxy
            )
            if member_proxy is not None:
                member_proxy.link_colors = enabled
            if member.workspace_link_key is not None:
                member.set_workspace_link_state(
                    member.workspace_link_key, link_colors=enabled
                )
            self._manager._mark_node_state_dirty(member.uid)
        self._manager._sigReloadLinkers.emit()

    def show_link_settings(self, node: _ImageToolWrapper | _ManagedWindowNode) -> None:
        link_colors = self._link_colors_for_node(node)
        dialog = _LinkSettingsDialog(link_colors, self._manager)
        result = dialog.exec()
        unlink_requested = dialog.unlink_requested
        enabled = dialog.link_colors_check.isChecked()
        dialog.deleteLater()
        if result != QtWidgets.QDialog.DialogCode.Accepted:
            return
        if unlink_requested:
            self.unlink_imagetool_nodes((node,))
        elif enabled != link_colors:
            self._set_link_colors_for_node(node, enabled)

    def _prune_workspace_link_groups(
        self, link_keys: Iterable[str], dirty_uids: set[str]
    ) -> None:
        dirty_uids.update(
            self._manager._clear_singleton_workspace_link_groups(link_keys)
        )

    def unlink_imagetool_nodes(
        self, nodes: Iterable[_ImageToolWrapper | _ManagedWindowNode]
    ) -> None:
        """Unlink ImageTool nodes without materializing pending payloads."""
        dirty_uids: set[str] = set()
        touched_link_keys: list[str] = []
        for node in nodes:
            if not node.is_imagetool:
                raise KeyError(f"Node {node.uid!r} is not an ImageTool")
            link_key = node.workspace_link_key
            if link_key is not None:
                touched_link_keys.append(link_key)
            if node.workspace_linked:
                dirty_uids.add(node.uid)
            if node.imagetool is not None:
                node.slicer_area.unlink()
            node.clear_workspace_link_state()

        self._prune_workspace_link_groups(touched_link_keys, dirty_uids)
        for uid in sorted(dirty_uids):
            self._manager._mark_node_state_dirty(uid)
        self._manager._sigReloadLinkers.emit()

    def unlink_selected(self, deselect: bool = True) -> None:
        """Unlink selected ImageTool windows."""
        nodes: list[_ImageToolWrapper | _ManagedWindowNode] = []
        for index in self._manager._selected_imagetool_targets():
            node = self._manager._node_for_target(index)
            if not node.is_imagetool:
                raise KeyError(f"Target {index!r} is not an ImageTool")
            nodes.append(node)
        self.unlink_imagetool_nodes(nodes)
        if deselect:
            self._manager.tree_view.deselect_all()

    def offload_selected_to_workspace(self) -> None:
        """Replace selected in-memory data with dask-backed workspace data.

        .. versionadded:: 3.23.0
        """
        self._manager.offload_to_workspace(self._manager._selected_imagetool_targets())

    @property
    def _concat_dialog(self) -> _ConcatDialog:
        if self.__concat_dialog is None:
            self.__concat_dialog = _ConcatDialog(self._manager)
        return self.__concat_dialog

    def concat_selected(self) -> None:
        """Concatenate the selected data using :func:`xarray.concat`."""
        dlg = self._concat_dialog
        dlg.open()

    def show_weighted_ftool_dialog(self) -> None:
        """Assign two selected ImageTools as data and uncertainty inputs."""
        targets = self._manager._selected_imagetool_targets()
        if len(targets) != 2 or self._manager._selected_tool_uids():
            return
        dialog = _WeightedFtoolDialog(
            self._manager,
            [(target, self._target_display_text(target)) for target in targets],
        )
        if dialog.exec() != int(QtWidgets.QDialog.DialogCode.Accepted):
            return
        self.open_weighted_ftool(dialog.data_target, dialog.uncertainty_target)

    def open_weighted_ftool(
        self,
        data_target: int | str,
        uncertainty_target: int | str,
    ) -> str | None:
        """Open a managed ftool with separate data and uncertainty inputs."""
        if data_target == uncertainty_target:
            raise ValueError("Data and uncertainty must use different ImageTools.")
        data_node = self._manager._node_for_target(data_target)
        uncertainty_node = self._manager._node_for_target(uncertainty_target)
        if not data_node.is_imagetool or not uncertainty_node.is_imagetool:
            raise TypeError("Weighted ftool inputs must be ImageTools.")

        try:
            tool = erlab.interactive.ftool(
                data_node.data_for_role("displayed"),
                uncertainty=uncertainty_node.data_for_role("displayed"),
                data_name="data",
                uncertainty_name="uncertainty",
                execute=False,
            )
        except Exception:
            self._show_operation_error(
                "Could not open weighted ftool",
                "Could not open ftool with the selected data and standard uncertainty.",
            )
            return None

        tool.set_script_inputs(
            (ScriptInput(name="data"), ScriptInput(name="uncertainty")),
            primary_input="data",
        )
        return self.add_childtool(
            tool,
            script_inputs={
                "data": data_target,
                "uncertainty": uncertainty_target,
            },
            parent=data_target,
        )

    @property
    def _batch_dialog(self) -> _BatchOperationDialog:
        if self.__batch_dialog is None:
            self.__batch_dialog = _BatchOperationDialog(self._manager)
        return self.__batch_dialog

    def batch_target_count(self) -> int:
        return self._manager._tool_graph.nimagetools

    def show_batch_operations(self) -> None:
        if self._manager.batch_target_count() < 2:
            return
        dialog = self._batch_dialog
        dialog.open()
        erlab.interactive.utils.activate_window(dialog, show=False)

    def _selected_batch_targets(self) -> list[int | str]:
        targets = list(self._manager._selected_imagetool_targets())
        if len(targets) < 2:
            raise ValueError("Select at least two ImageTool targets.")
        for target in targets:
            if not self._manager._is_imagetool_target(target):
                raise TypeError(f"Target {target!r} is not an ImageTool.")
        return targets

    def _target_display_text(self, target: int | str) -> str:
        return self._manager._node_for_target(target).display_text

    def _validate_batch_operations(
        self,
        dialog: typing.Any,
        operations: Iterable[ToolProvenanceOperation],
    ) -> None:
        declared_types = dialog.batch_operation_types
        if declared_types is None:
            declared_types = dialog.operation_types
        declared_types = tuple(declared_types)
        for operation in operations:
            if declared_types and not isinstance(operation, declared_types):
                raise TypeError(
                    f"{type(dialog).__name__} produced unsupported batch operation "
                    f"{type(operation).__name__}."
                )
            if not type(operation).batch_available:
                raise TypeError(
                    f"{type(operation).__name__} is not available for batch use."
                )

    def _validate_batch_target_operations(
        self,
        dialog: typing.Any,
        operations: Iterable[ToolProvenanceOperation],
        data: xr.DataArray,
    ) -> None:
        replacement_types = tuple(dialog.batch_coordinate_replacement_types)
        for operation in operations:
            if not isinstance(
                operation,
                (
                    AssignScalarCoordOperation,
                    AssignCoord1DOperation,
                ),
            ):
                continue
            if replacement_types and isinstance(operation, replacement_types):
                continue
            if operation.coord_name in data.dims or operation.coord_name in data.coords:
                raise ValueError(
                    f"Coordinate or dimension {operation.coord_name!r} already exists."
                )

    def _show_batch_error(
        self,
        text: str,
        *,
        target: int | str | None = None,
        error: BaseException | None = None,
    ) -> None:
        if isinstance(error, _kspace_conversion.KspaceConversionMemoryError):
            details = _kspace_conversion.kspace_conversion_memory_dialog_details(
                error.estimate
            )
            if target is not None:
                details = (
                    f"Target: {html.escape(self._target_display_text(target))}<br>"
                    f"{details}"
                )
            erlab.interactive.utils.MessageDialog.critical(
                self._manager,
                _kspace_conversion.kspace_conversion_memory_dialog_title(),
                _kspace_conversion.kspace_conversion_memory_dialog_text(),
                informative_text=(
                    _kspace_conversion.kspace_conversion_memory_dialog_info(
                        error.estimate
                    )
                ),
                detailed_text=details,
                buttons=QtWidgets.QDialogButtonBox.StandardButton.Ok,
            )
            return

        details = ""
        if target is not None:
            details = f"Target: {self._target_display_text(target)}"
        if error is not None:
            details = "\n".join(part for part in (details, str(error)) if part)
        traceback_text = traceback.format_exc()
        detailed_text = (
            ""
            if traceback_text == "NoneType: None\n"
            else erlab.interactive.utils._format_traceback(traceback_text)
        )
        erlab.interactive.utils.MessageDialog.critical(
            self._manager,
            "Error",
            text,
            informative_text=details,
            detailed_text=detailed_text,
        )

    def apply_batch_transform_dialog(
        self,
        dialog: typing.Any,
        launch_mode: typing.Literal["replace", "detach", "nest"],
    ) -> bool:
        try:
            targets = self._selected_batch_targets()
            operations = dialog.source_operations()
        except Exception as exc:
            self._show_batch_error("Batch operation could not be started.", error=exc)
            return False
        if not operations:
            self._show_batch_error(
                "Batch operation could not be started.",
                error=ValueError("The dialog did not produce an operation."),
            )
            return False
        try:
            self._validate_batch_operations(dialog, operations)
            # The graph uses one set of dialog settings for every selected input.
            shared_spec = (
                public_data(*operations)
                if dialog._graph_output_name is not None
                else None
            )
        except Exception as exc:
            self._show_batch_error("Batch operation could not be started.", error=exc)
            return False

        preflight_plan: list[tuple[typing.Any, ...]] = []
        for target in targets:
            try:
                node = self._manager._node_for_target(target)
                slicer_area = self._manager.get_imagetool(target).slicer_area
                source_data = slicer_area.displayed_data
                input_name = source_data.name
                source_spec = shared_spec
                if source_spec is None:
                    source_spec = dialog.source_spec_for_data(source_data)
                    self._validate_batch_operations(dialog, source_spec.operations)
                self._validate_batch_target_operations(
                    dialog,
                    source_spec.operations,
                    source_data,
                )
                if hasattr(dialog, "preflight_data"):
                    dialog.preflight_data(source_data)
                preflight_plan.append(
                    (
                        target,
                        node,
                        slicer_area,
                        input_name,
                        source_data,
                        source_spec,
                    )
                )
            except Exception as exc:
                self._show_batch_error(
                    "Batch operation failed before changing data.",
                    target=target,
                    error=exc,
                )
                return False

        if shared_spec is not None:
            try:
                (operation,) = operations
                with (
                    self._manager._workspace_controller.local_provenance_change(),
                    self._manager._workspace_ui_refresh_context(),
                ):
                    self._submit_batch_transform(
                        dialog, launch_mode, operation, preflight_plan
                    )
            except Exception as exc:
                self._show_batch_error(
                    "Could not apply the transform. Check the inputs and settings.",
                    error=exc,
                )
                return False
            return True

        plan: list[tuple[typing.Any, ...]] = []
        for (
            target,
            node,
            slicer_area,
            input_name,
            source_data,
            source_spec,
        ) in preflight_plan:
            try:
                processed = self._manager._apply_provenance(
                    source_spec,
                    source_data,
                    reason="apply this batch operation",
                ).rename(input_name)
                erlab.interactive.imagetool.slicer.ArraySlicer.preflight_array(
                    processed
                )

                parent_provenance = node.displayed_provenance_spec
                if parent_provenance is None:
                    parent_provenance = slicer_area.displayed_provenance_spec()
                nested_provenance = compose_full_provenance(
                    parent_provenance,
                    source_spec,
                )
                detached_provenance = dialog._detached_provenance_spec(
                    parent_provenance,
                    source_spec,
                )

                replace_kind = ""
                replace_provenance = None
                replay_source_data = node.resolved_replay_source_data()
                if launch_mode == "replace":
                    displayed_source = node.displayed_source_spec
                    if displayed_source is not None:
                        replace_kind = "source"
                        replace_provenance = dialog._compose_transform_provenance(
                            displayed_source,
                            source_spec,
                        )
                    elif node.displayed_provenance_spec is not None:
                        replace_kind = "detached"
                        replace_provenance = dialog._compose_transform_provenance(
                            node.displayed_provenance_spec,
                            source_spec,
                        )
                    else:
                        replace_kind = "detached"
                        replace_provenance = detached_provenance
                plan.append(
                    (
                        target,
                        node,
                        slicer_area,
                        processed,
                        source_spec,
                        nested_provenance,
                        detached_provenance,
                        replace_kind,
                        replace_provenance,
                        replay_source_data,
                    )
                )
            except Exception as exc:
                self._show_batch_error(
                    "Batch operation failed before changing data.",
                    target=target,
                    error=exc,
                )
                return False

        try:
            for (
                target,
                node,
                slicer_area,
                processed,
                source_spec,
                nested_provenance,
                detached_provenance,
                replace_kind,
                replace_provenance,
                replay_source_data,
            ) in plan:
                if launch_mode == "replace":
                    node.revision_id_for_role("source")
                    if replace_provenance is not None:
                        if replace_kind == "source":
                            node.set_source_binding(
                                replace_provenance,
                                auto_update=node.source_auto_update,
                                state=node.source_state,
                            )
                        else:
                            node.set_detached_provenance(
                                node.normalize_detached_transform_provenance(
                                    replace_provenance
                                ),
                                replay_source_data=replay_source_data,
                            )
                    slicer_area.replace_source_data(processed, emit_edited=True)
                    node.revision_id_for_role("source")
                    continue

                itool_kw = dialog._itool_kwargs(processed, slicer_area)
                tool = typing.cast(
                    "ImageTool | None",
                    erlab.interactive.itool(manager=False, **itool_kw),
                )
                if tool is None:
                    self._show_batch_error(
                        "An error occurred while applying batch data.",
                        error=RuntimeError("Could not create the ImageTool window."),
                    )
                    return False

                if launch_mode == "nest":
                    tool.set_provenance_spec(nested_provenance)
                    self._manager.add_imagetool_child(
                        tool,
                        target,
                        source_spec=source_spec,
                    )
                else:
                    detached_provenance = node.normalize_detached_transform_provenance(
                        detached_provenance
                    )
                    tool.set_provenance_spec(detached_provenance)
                    self._manager.add_imagetool(
                        tool,
                        activate=True,
                        provenance_spec=detached_provenance,
                        replay_source_data=replay_source_data,
                    )
            if launch_mode == "replace":
                self._manager._sigDataReplaced.emit()
        except Exception as exc:
            self._show_batch_error(
                "An error occurred while applying batch data.",
                error=exc,
            )
            return False
        return True

    def _submit_batch_transform(
        self,
        dialog: typing.Any,
        launch_mode: typing.Literal["replace", "detach", "nest"],
        operation: ToolProvenanceOperation,
        preflight_plan: list[tuple[typing.Any, ...]],
    ) -> None:
        targets = []
        legacy = []
        tokens = {node.uid: node.snapshot_token for _, node, *_ in preflight_plan}
        for _, node, area, _, data, spec in preflight_plan:
            if launch_mode == "replace" and node.has_source_binding:
                # This child's live recipe still belongs to its parent. Capture
                # its display before a selected parent can be replaced.
                with batch_target(node.display_text):
                    processed = operation.apply(data)
                    erlab.interactive.imagetool.slicer.ArraySlicer.preflight_array(
                        processed
                    )
                legacy.append(
                    (
                        node,
                        processed,
                        dialog._compose_transform_provenance(
                            node.displayed_source_spec, spec
                        ),
                        dialog._compose_transform_provenance(
                            node.displayed_provenance_spec, spec
                        ),
                    )
                )
                continue
            targets.append(
                OperationTarget(
                    {"data": Follow(node.uid, "displayed")},
                    None if launch_mode == "detach" else node.uid,
                    functools.partial(dialog._make_transform_window, slicer_area=area),
                )
            )

        def check_input(node: _ManagedWindowNode) -> None:
            if node.snapshot_token != tokens[node.uid]:
                raise RuntimeError(
                    f"{node.display_text} changed. Try the transform again."
                )

        @contextlib.contextmanager
        def install_legacy() -> Iterator[None]:
            with contextlib.ExitStack() as rollback:
                for node, data, source, displayed in legacy:
                    check_input(node)
                    with batch_target(node.display_text):
                        node._stage_parent_transform(data, source, displayed, rollback)
                        tokens[node.uid] = node.snapshot_token
                yield
                rollback.pop_all()

        if legacy:
            # A legacy calculation ran before the graph could observe its inputs.
            for _, node, *_ in preflight_plan:
                check_input(node)
        self._manager._operations.submit_many(
            operation,
            targets,
            placement=launch_mode,
            output_name=dialog._graph_output_name,
            install_peers=install_legacy() if legacy else None,
        )
        # Notify descendants only after both installers have committed. A
        # selected parent may already have refreshed this child through Auto.
        lineage = self._manager._lineage_controller
        for node, *_ in legacy:
            if node.snapshot_token != tokens[node.uid]:
                continue
            node._publish_snapshot_token(defer_refresh=True)
            if node.source_state == "fresh":
                lineage._propagate_source_change_from_uid(node.uid)
            else:
                lineage._propagate_source_state_from_uid(node.uid, node.source_state)
        if launch_mode == "replace":
            for _, _, area, *_ in preflight_plan:
                area.sigDataEdited.emit()
            self._manager._sigDataReplaced.emit()

    def apply_batch_filter_dialog(self, dialog: typing.Any) -> bool:
        try:
            targets = self._selected_batch_targets()
            operation = dialog.filter_operation()
            if operation is not None:
                self._validate_batch_operations(dialog, (operation,))
        except Exception as exc:
            self._show_batch_error("Batch filter could not be started.", error=exc)
            return False

        error_text = "Batch filter failed before changing data."
        target: int | str | None = None
        try:
            execution = ExecutionSettings.capture()
            with tempfile.TemporaryDirectory(prefix="erlab-filter-") as directory:
                plan: list[
                    tuple[
                        int | str,
                        xr.DataArray | None,
                        pathlib.Path | None,
                        dict[str, typing.Any],
                        str,
                    ]
                ] = []
                for index, target in enumerate(targets):
                    slicer_area = self._manager.get_imagetool(target).slicer_area
                    source_token = self._manager._node_for_target(
                        target
                    ).source_snapshot_token
                    if operation is None:
                        plan.append((target, None, None, {}, source_token))
                        continue
                    filtered = slicer_area._filter_operation_result_for_data(
                        slicer_area._data,
                        DisplayFilter(operation, slicer_area._data.dims, execution),
                        tuple(slicer_area.data.dims),
                    )
                    if filtered.chunks is not None:
                        plan.append((target, filtered, None, {}, source_token))
                        del filtered
                        continue

                    path = pathlib.Path(directory) / f"{index}.npy"
                    np.save(path, filtered.data, allow_pickle=False)
                    metadata: dict[str, typing.Any] = {
                        "dims": filtered.dims,
                        "coords": {
                            name: coord.variable
                            for name, coord in filtered.coords.items()
                        },
                        "name": filtered.name,
                        "attrs": filtered.attrs,
                        "encoding": dict(filtered.encoding),
                    }
                    plan.append((target, None, path, metadata, source_token))
                    del filtered
                    # Validate the staged header and file size without reading all
                    # values. Close the mapping before cleanup, including on Windows.
                    staged_values = np.load(path, mmap_mode="r", allow_pickle=False)
                    staged_values._mmap.close()
                    del staged_values

                error_text = "An error occurred while applying batch filter."
                for target, filtered, path, metadata, source_token in plan:
                    slicer_area = self._manager.get_imagetool(target).slicer_area
                    if (
                        operation is not None
                        and self._manager._node_for_target(target).source_snapshot_token
                        != source_token
                    ):
                        # An earlier parent publication can refresh a selected
                        # child. Its staged result belongs to a different source.
                        filtered = slicer_area._filter_operation_result_for_data(
                            slicer_area._data,
                            DisplayFilter(operation, slicer_area._data.dims, execution),
                            tuple(slicer_area.data.dims),
                        )
                    elif path is not None:
                        filtered = xr.DataArray(
                            np.load(path, allow_pickle=False),
                            dims=metadata["dims"],
                            coords=metadata["coords"],
                            name=metadata["name"],
                            attrs=metadata["attrs"],
                        )
                        filtered.encoding = metadata["encoding"]
                    emit_edited = (
                        operation is not None
                        or slicer_area._accepted_filter_provenance_operation is not None
                        or slicer_area._applied_func is not None
                        or slicer_area.has_active_filter
                    )

                    def _apply_filter(
                        *,
                        area: ImageSlicerArea = slicer_area,
                        op: ToolProvenanceOperation | None = operation,
                        result: xr.DataArray | None = filtered,
                        edited: bool = emit_edited,
                    ) -> None:
                        if op is None:
                            area.apply_filter_operation(None, emit_edited=edited)
                            return
                        view = DisplayFilter(op, area._data.dims, execution)
                        area._apply_filter_result(
                            typing.cast("xr.DataArray", result),
                            view.apply,
                            view=view,
                            accept=True,
                            emit_edited=edited,
                        )

                    slicer_area.record_history_mutation(None, _apply_filter)
        except Exception as exc:
            self._show_batch_error(
                error_text,
                target=target,
                error=exc,
            )
            return False
        return True

    def store_selected(self) -> None:
        targets = self._manager._selected_imagetool_targets()
        if not targets:
            return
        self._manager.ensure_console_initialized()
        dialog = _StoreDialog(self._manager, targets)
        dialog.exec()

    def unwatch_selected(self) -> None:
        """Unwatch selected ImageTool windows."""
        for index in self._manager.tree_view.selected_imagetool_indices:
            self._manager._tool_graph.root_wrappers[index].unwatch()

    def rename_imagetool(self, index: int, new_name: str) -> None:
        """Rename the ImageTool window corresponding to the given index."""
        self._manager._tool_graph.root_wrappers[index].name = str(new_name)

    def _materialize_duplicate_subtree(self, target: int | str) -> None:
        node = self._manager._node_for_target(target)
        if not node.materialize_pending_workspace_payload():
            raise _DuplicateMaterializationError(
                f"Could not materialize {node.display_text!r} for duplication"
            )
        for child_uid in tuple(node._childtool_indices):
            self._materialize_duplicate_subtree(child_uid)

    def _discard_duplicated_subtree(self, target: int | str) -> None:
        if isinstance(target, int):
            self._manager.remove_imagetool(target)
        else:
            self._manager._remove_childtool(target)

    def _finish_duplicated_subtree(self, target: int | str) -> None:
        node = self._manager._node_for_target(target)
        duplicated_uids = self._manager._tool_graph.subtree_uids(node.uid)
        if self._manager._is_figure_node(node):
            self._manager._figure_collection.select_uid(node.uid)
        for uid in duplicated_uids:
            self._manager._tool_graph.nodes[uid].show()
        for uid in duplicated_uids:
            self._manager._mark_node_added(uid)

    def _duplicate_target(self, target: int | str) -> int | str:
        self._materialize_duplicate_subtree(target)
        workspace_state_snapshot = self._manager._workspace_state.snapshot(
            node_uid_counter=self._manager._tool_graph.uid_counter
        )
        duplicated: int | str | None = None
        uid_map: dict[str, str] = {}
        with self._manager._workspace_controller.local_provenance_change(
            source_owners=lambda: {new: (old,) for old, new in uid_map.items()}
        ):
            try:
                with self._manager._workspace_load_context():
                    duplicated = self._duplicate_subtree(
                        target,
                        uid_map=uid_map,
                    )
                    self._manager._operations.duplicate_branch(uid_map)
                self._finish_duplicated_subtree(duplicated)
            except Exception:
                try:
                    if duplicated is not None:
                        with self._manager._workspace_load_context():
                            self._discard_duplicated_subtree(duplicated)
                finally:
                    self._manager._workspace_state.restore(workspace_state_snapshot)
                    self._manager._update_workspace_window_title()
                raise
        return duplicated

    def _duplicate_subtree(
        self,
        target: int | str,
        *,
        parent_override: int | str | None = None,
        uid_map: dict[str, str],
    ) -> int | str:
        node = self._manager._node_for_target(target)
        new_target: int | str | None = None
        try:
            if node.is_imagetool:
                persistence = node.persistence_view()
                duplicated_window = self._manager.get_imagetool(target).duplicate(
                    _in_manager=True,
                    auto_compute=node.uid not in self._manager._operations.graph,
                )
                if isinstance(node, _ImageToolWrapper):
                    new_target = self._manager.add_imagetool(
                        duplicated_window,
                        show=False,
                        source_input_ndim=node.source_input_ndim,
                        provenance_spec=node.provenance_spec,
                        source_spec=persistence.source_spec,
                        source_binding=persistence.source_binding,
                        source_auto_update=persistence.source_auto_update,
                        source_state=persistence.source_state,
                        replay_source_data=node.resolved_replay_source_data(),
                        snapshot_token=node.snapshot_token,
                        source_snapshot_token=node.source_snapshot_token,
                        note=node.note,
                    )
                else:
                    parent_target = (
                        parent_override
                        if parent_override is not None
                        else (self._manager._parent_node(node).uid)
                    )
                    new_target = self._manager.add_imagetool_child(
                        duplicated_window,
                        parent_target,
                        show=False,
                        provenance_spec=persistence.provenance_spec,
                        source_spec=persistence.source_spec,
                        source_binding=persistence.source_binding,
                        source_auto_update=persistence.source_auto_update,
                        source_state=persistence.source_state,
                        output_id=persistence.output_id,
                        replay_source_data=persistence.replay_source_data,
                        snapshot_token=node.snapshot_token,
                        source_snapshot_token=node.source_snapshot_token,
                        note=node.note,
                    )
            else:
                tool = self._manager.get_childtool(node.uid)
                if node.parent_uid is None and self._manager._is_figure_node(node):
                    duplicated_tool = tool.duplicate()
                    duplicated_tool._tool_display_name = (
                        self._manager._figure_collection.duplicated_display_name(
                            node.display_text
                        )
                    )
                    new_target = self._manager.add_figuretool(
                        duplicated_tool,
                        show=False,
                        snapshot_token=node.snapshot_token,
                        source_snapshot_token=node.source_snapshot_token,
                        note=node.note,
                    )
                else:
                    parent_target = (
                        parent_override
                        if parent_override is not None
                        else self._manager._parent_node(node).uid
                    )
                    new_target = self._register_childtool(
                        tool.duplicate(),
                        parent_target,
                        show=False,
                        snapshot_token=node.snapshot_token,
                        source_snapshot_token=node.source_snapshot_token,
                        note=node.note,
                    )

            duplicated_node = self._manager._node_for_target(new_target)
            duplicated_node._workspace_sources = {
                path: access.retain()
                for path, access in node._workspace_sources.items()
            }
            self._manager._workspace_controller._sync_node_workspace_sources(
                duplicated_node
            )
            duplicated_node.restore_current_revision_id(node.current_revision_id)
            uid_map[node.uid] = duplicated_node.uid
            for child_uid in tuple(node._childtool_indices):
                self._duplicate_subtree(
                    child_uid,
                    parent_override=new_target,
                    uid_map=uid_map,
                )
        except Exception:
            if new_target is not None:
                self._discard_duplicated_subtree(new_target)
            raise
        else:
            return new_target

    def duplicate_imagetool(self, index: int | str) -> int | str:
        """Duplicate the ImageTool window corresponding to the given index.

        Parameters
        ----------
        index
            Index of the ImageTool window to duplicate.

        Returns
        -------
        int
            Index of the newly created ImageTool window.
        """
        self._manager._commit_note_editor()
        return self._duplicate_target(index)

    def duplicate_childtool(self, uid: str) -> str:
        """Duplicate the child tool corresponding to the given UID.

        Parameters
        ----------
        uid
            UID of the child tool to duplicate.

        Returns
        -------
        str
            UID of the newly created child tool.
        """
        self._manager._commit_note_editor()
        duplicated = self._duplicate_target(uid)
        if isinstance(duplicated, str):
            return duplicated
        raise TypeError("Expected duplicated child target to remain nested")

    def link_imagetools(self, *indices: int | str, link_colors: bool = True) -> None:
        """Link the ImageTool windows corresponding to the given indices."""
        if len(indices) <= 1:
            return
        nodes: list[_ImageToolWrapper | _ManagedWindowNode] = []
        slicers: list[ImageSlicerArea] = []
        for index in indices:
            node = self._manager._node_for_target(index)
            if not node.is_imagetool:
                raise KeyError(f"Target {index!r} is not an ImageTool")
            nodes.append(node)
            if node.imagetool is not None:
                slicers.append(node.slicer_area)
        pending_payloads = self._manager._workspace_controller.loading.pending
        source_node = nodes[0]
        source_layout = (
            (
                source_node.slicer_area.splitter_sizes,
                source_node.slicer_area.data.ndim,
            )
            if source_node.imagetool is not None
            else pending_payloads._pending_workspace_splitter_layout(source_node)
        )
        if source_layout is None and slicers:
            source_layout = (slicers[0].splitter_sizes, slicers[0].data.ndim)
        if len(slicers) > 1:
            linker = erlab.interactive.imagetool.viewer_linking.SlicerLinkProxy(
                *slicers,
                link_colors=link_colors,
                align_splitters=False,
            )
            self._manager._link_registry.append(linker)
        link_key = uuid.uuid4().hex
        for node in nodes:
            node.set_workspace_link_state(link_key, link_colors=link_colors)
            self._manager._mark_node_state_dirty(node.uid)
        if source_layout is not None:
            sizes, source_ndim = source_layout
            erlab.interactive.imagetool.viewer_linking.apply_splitter_layout(
                slicers,
                sizes,
                source_ndim,
            )
            for node in nodes:
                pending_payloads._set_pending_workspace_splitter_layout(
                    node,
                    sizes,
                    source_ndim,
                )
        self._manager._sigReloadLinkers.emit()

    def name_of_imagetool(self, index: int) -> str:
        """Get the name of the ImageTool window corresponding to the given index."""
        return self._manager._tool_graph.root_wrappers[index].name

    def label_of_imagetool(self, index: int) -> str:
        """Get the label of the ImageTool window corresponding to the given index."""
        return self._manager._tool_graph.root_wrappers[index].label_text

    def _data_load(
        self, paths: list[str], loader_name: str, kwargs: dict[str, typing.Any]
    ) -> None:
        """Load data from the given files using the specified loader."""
        if loader_name == "ask":
            self._manager._handle_dropped_files([pathlib.Path(p) for p in paths])
            return

        builtin_loader = builtin_file_loader_for_id(loader_name)
        if builtin_loader is not None:
            self._manager._data_ingress.add_from_multiple_files(
                [],
                [pathlib.Path(p) for p in paths],
                [],
                func=builtin_loader.load_func,
                kwargs=dict(builtin_loader.default_kwargs) | kwargs,
                retry_callback=lambda _: self._manager._data_load(
                    paths, loader_name, kwargs
                ),
            )
            return

        extension_loader = self._manager._extensions.loader_by_name(loader_name)
        if extension_loader is not None:
            func, defaults = extension_loader
            self._manager._data_ingress.add_from_multiple_files(
                [],
                [pathlib.Path(p) for p in paths],
                [],
                func=func,
                kwargs=defaults | kwargs,
                retry_callback=lambda _: self._manager._data_load(
                    paths, loader_name, kwargs
                ),
            )
            return

        try:
            loader = erlab.io.loaders[loader_name]
        except erlab.io.dataloader.LoaderNotFoundError:
            erlab.interactive.utils.MessageDialog.critical(
                self._manager,
                "Loader Unavailable",
                "The requested loader is not available in this manager.",
            )
            return
        self._manager._data_ingress.add_from_multiple_files(
            [],
            [pathlib.Path(p) for p in paths],
            [],
            func=loader.load,
            kwargs=kwargs,
            retry_callback=lambda _: self._manager._data_load(
                paths, loader_name, kwargs
            ),
        )

    def _data_replace(
        self, data_list: list[xr.DataArray], indices: list[int | str]
    ) -> None:
        """Replace data in the ImageTool windows with the given data."""
        prepared_data = erlab.interactive.imagetool.viewer_state._prepare_input_data(
            data_list,
            self._manager,
        )
        if prepared_data is None:
            return

        plans: list[
            tuple[
                bool,
                int | str,
                xr.DataArray,
                tuple[xr.DataArray, ToolProvenanceSpec | None] | None,
            ]
        ] = []
        planned_next_idx = self._manager.next_idx
        for prepared, idx in zip(prepared_data, indices, strict=True):
            darr = prepared.data
            if isinstance(idx, int) and idx < 0:
                # Negative index counts from the end
                idx = sorted(self._manager._tool_graph.root_wrappers.keys())[idx]
            add_new = isinstance(idx, int) and idx == planned_next_idx
            if add_new:
                erlab.interactive.imagetool.slicer.ArraySlicer.preflight_array(darr)
                plans.append((True, idx, darr, None))
                planned_next_idx += 1
                continue
            replacement = self._manager._metadata_editor.prepare_replacement(
                idx, darr, source_input_dtype=prepared.source_dtype
            )
            if replacement is None:
                erlab.interactive.imagetool.slicer.ArraySlicer.preflight_array(darr)
            plans.append((False, idx, darr, replacement))

        data_changed = False
        for add_new, idx, darr, replacement in plans:
            if add_new:
                # If not yet created, add new tool.
                if idx != self._manager.next_idx:
                    break
                if self._manager._data_ingress.receive_data([darr], {}) != [True]:
                    break
            elif replacement is None:
                self._manager.get_imagetool(idx).slicer_area.replace_source_data(darr)
            else:
                processed, provenance = replacement
                self._manager._metadata_editor.commit_replacement(
                    idx, darr, processed, provenance
                )
            data_changed = True
        if data_changed:
            self._manager._sigDataReplaced.emit()

    def _find_watched_idx(self, uid: str) -> int | None:
        """Find the index of the watched ImageTool corresponding to the given UID."""
        for k, v in self._manager._tool_graph.root_wrappers.items():
            if v._watched_uid == uid:
                return k
        return None

    def _watched_source_color_key(self, wrapper: _ImageToolWrapper) -> str:
        if wrapper._watched_source_uid:
            return f"source-uid:{wrapper._watched_source_uid}"
        if wrapper._watched_source_label:
            return f"source-label:{wrapper._watched_source_label}"
        watched_uid = typing.cast("str", wrapper._watched_uid)
        watched_varname = typing.cast("str", wrapper._watched_varname)
        return f"legacy:{watched_uid.removeprefix(f'{watched_varname} ')}"

    def color_for_watched_var_source(self, wrapper: _ImageToolWrapper) -> QtGui.QColor:
        """Return a different color for different watched-variable sources."""
        source_key = self._manager._watched_source_color_key(wrapper)
        all_source_keys = tuple(
            dict.fromkeys(
                self._manager._watched_source_color_key(v)
                for v in self._manager._tool_graph.root_wrappers.values()
                if v.watched
            )
        )
        idx = all_source_keys.index(source_key)
        return QtGui.QColor(*_WATCHED_VAR_COLORS[idx % len(_WATCHED_VAR_COLORS)])

    def _remove_watched(self, uid: str) -> None:
        """Remove the ImageTool corresponding to the given watched variable UID."""
        idx = self._manager._find_watched_idx(uid)
        if idx is not None:  # pragma: no branch
            self._manager.remove_imagetool(idx)
            return
        if uid in self._manager._tool_graph.nodes:
            if isinstance(self._manager._tool_graph.nodes[uid], _ImageToolWrapper):
                self._manager.remove_imagetool(
                    typing.cast(
                        "_ImageToolWrapper", self._manager._tool_graph.nodes[uid]
                    ).index
                )
            else:
                self._manager._remove_childtool(uid)

    def _show_watched(self, uid: str) -> None:
        """Show the ImageTool corresponding to the given watched variable UID."""
        idx = self._manager._find_watched_idx(uid)
        if idx is not None:
            self._manager.show_imagetool(idx)
            return
        if uid in self._manager._tool_graph.nodes:
            self._manager._node_for_target(uid).show()

    def _data_watched_update(
        self,
        varname: str,
        uid: str,
        darr: xr.DataArray,
        watched_metadata: Mapping[str, typing.Any] | None = None,
    ) -> None:
        """Update ImageTool window corresponding to the given watched variable."""
        watched_metadata = dict(watched_metadata or {})
        idx = self._manager._find_watched_idx(uid)
        if idx is None:
            # If the tool does not exist, create a new one
            self._manager._data_ingress.receive_data(
                [darr],
                {},
                watched_var=(varname, uid),
                watched_metadata={
                    **dict(watched_metadata),
                    "connected": True,
                },
            )
        else:
            # Update data in the existing tool
            wrapper = self._manager._tool_graph.root_wrappers[idx]
            current_name = wrapper.name
            wrapper.set_watched_binding(
                varname,
                uid,
                workspace_link_id=typing.cast(
                    "str | None",
                    watched_metadata.get("workspace_link_id")
                    or wrapper._watched_workspace_link_id,
                ),
                source_label=typing.cast(
                    "str | None",
                    watched_metadata.get("source_label")
                    or wrapper._watched_source_label,
                ),
                source_uid=typing.cast(
                    "str | None",
                    watched_metadata.get("source_uid") or wrapper._watched_source_uid,
                ),
                connected=True,
            )
            try:
                prepared_data = (
                    erlab.interactive.imagetool.viewer_state._prepare_input_data(
                        darr,
                        self._manager,
                        allow_dialog=False,
                    )
                )
            except ValueError:
                logger.exception(
                    "Could not open watched variable update in ImageTool",
                    extra={"suppress_ui_alert": True},
                )
                erlab.interactive.utils.MessageDialog.critical(
                    self._manager,
                    "Watched Data Update Failed",
                    f"Could not open watched variable {varname!r} in ImageTool.",
                    "The previous data remains visible.",
                )
                return
            if prepared_data is None:  # pragma: no cover - no dialog is shown here
                return
            prepared = prepared_data[0]
            replacement_name = _normalize_dataarray_name(current_name)
            replacement_data = prepared.data.rename(replacement_name)
            try:
                replacement = self._manager._metadata_editor.prepare_replacement(
                    idx,
                    replacement_data,
                    source_input_dtype=prepared.source_dtype,
                )
            except Exception as exc:
                logger.exception(
                    "Could not preserve metadata assignments on watched variable "
                    "update",
                    extra={"suppress_ui_alert": True},
                )
                erlab.interactive.utils.MessageDialog.critical(
                    self._manager,
                    "Watched Data Update Failed",
                    f"Could not update watched variable {varname!r} in ImageTool.",
                    str(exc),
                )
                return
            wrapper.set_source_input_ndim(prepared.source_ndim)
            wrapper.set_source_input_dtype(prepared.source_dtype)
            if replacement is None:
                # A notebook-side update replaces the watched variable itself, so
                # prior ImageTool operations no longer describe the displayed array.
                wrapper.replace_with_detached_data(
                    replacement_data,
                    None,
                    replay_source_data=None,
                )
            else:
                # Rebuild provenance from the updated watched source and only the
                # metadata assignments that still apply to it.
                processed, provenance = replacement
                self._manager._metadata_editor.commit_replacement(
                    idx, replacement_data, processed, provenance
                )

    def _data_unwatch(self, uid: str) -> None:
        idx = self._manager._find_watched_idx(uid)
        if idx is not None:
            # Convert the tool to a normal one
            self._manager._tool_graph.root_wrappers[idx].unwatch()

    def _get_imagetool_data(self, index_or_uid: int | str) -> xr.DataArray | None:
        """Request data from the ImageTool window corresponding to the given index."""
        if isinstance(index_or_uid, str):
            if (
                index_or_uid in self._manager._tool_graph.nodes
                and self._manager._is_imagetool_target(index_or_uid)
            ):
                index: int | str | None = index_or_uid
            else:
                index = self._manager._find_watched_idx(index_or_uid)
        else:
            index = index_or_uid

        if index is None:
            return None
        with contextlib.suppress(KeyError):
            return self._manager.get_imagetool(index).slicer_area.displayed_data
        return None

    def _send_imagetool_data(self, index_or_uid: int | str) -> None:
        """Send data of the ImageTool window corresponding to the given index."""
        self._manager._sigReplyData.emit(
            self._manager._get_imagetool_data(index_or_uid)
        )

    def _watch_info(self) -> dict[str, typing.Any]:
        """Return watched-variable metadata used by notebook reconnect workflows."""
        return {
            "workspace_link_id": self._manager._workspace_state.link_id,
            "watched": [
                wrapper.watched_metadata()
                for wrapper in self._manager._tool_graph.root_wrappers.values()
                if wrapper.watched
            ],
        }

    def _send_watch_info(self) -> None:
        """Send watched-variable metadata to the manager server."""
        self._manager._sigReplyData.emit(self._manager._watch_info())

    def ensure_console_initialized(self) -> None:
        """Ensure that the console window is initialized."""
        if not hasattr(self._manager, "console"):
            from erlab.interactive.imagetool.manager._console import (
                _ImageToolManagerJupyterConsole,
            )

            self._manager.console = _ImageToolManagerJupyterConsole(self._manager)

    def toggle_console(self) -> None:
        """Toggle the console window."""
        self._manager.ensure_console_initialized()
        if self._manager.console.isVisible():
            self._manager.console.hide()
        else:
            erlab.interactive.utils.activate_window(self._manager.console)
            self._manager.console._console_widget._control.setFocus()
            self._manager.console._initialize_visible_console()

    @property
    def _recent_loader_name(self) -> str | None:
        """Name of the most recently used loader."""
        return self._manager._loader_name_for_name_filter(
            self._manager._recent_name_filter
        )

    def ensure_explorer_initialized(self) -> None:
        """Ensure that the data explorer window is initialized."""
        self._manager._ensure_standalone_app("explorer")

    def show_explorer(self) -> None:
        """Show data explorer window."""
        self._manager._show_standalone_app("explorer")

    def show_angle_calculator(self) -> None:
        """Show the Angle calculator window."""
        self._manager._show_standalone_app("angle_calculator")

    def show_ptable(self) -> None:
        """Show the periodic-table explorer window."""
        self._manager._show_standalone_app("ptable")

    def dragEnterEvent(self, event: QtGui.QDragEnterEvent | None) -> None:
        """Handle drag-and-drop operations entering the window."""
        if event:
            mime_data: QtCore.QMimeData | None = event.mimeData()
            if mime_data and mime_data.hasUrls():
                event.acceptProposedAction()
            else:
                event.ignore()

    def dropEvent(self, event: QtGui.QDropEvent | None) -> None:
        """Handle drag-and-drop operations dropping files into the window."""
        if event:
            mime_data: QtCore.QMimeData | None = event.mimeData()
            if mime_data and mime_data.hasUrls():
                urls = mime_data.urls()
                self._manager._handle_dropped_files(
                    [pathlib.Path(url.toLocalFile()) for url in urls]
                )

    def _handle_dropped_files(self, file_paths: list[pathlib.Path]) -> None:
        """Handle files dropped into the window."""
        if file_paths:  # pragma: no branch
            extensions: set[str] = {
                file_path.suffix.lower() for file_path in file_paths
            }
            self._manager._data_ingress.open_multiple_files(
                file_paths,
                try_workspace=extensions == {".itws"},
            )

    def _show_operation_error(self, log_message: str, text: str) -> None:
        logger.error(log_message, extra={"suppress_ui_alert": True})
        erlab.interactive.utils.MessageDialog.critical(
            self._manager,
            "Error",
            text,
            detailed_text=erlab.interactive.utils._format_traceback(
                traceback.format_exc()
            ),
        )

    def _show_workspace_save_worker_error(
        self, error: workspace_saving._WorkspaceSaveError
    ) -> None:
        source_path = error.missing_source_path
        conflict_path = error.publication_conflict_path
        access_denied_path = error.access_denied_path
        if source_path is not None:
            title = "Workspace Backing File Missing"
            text = (
                "ImageTool Manager could not save this workspace because it still "
                "needs data from a workspace file that was moved or deleted:\n\n"
                f"{source_path}\n\n"
                "Restore the file to this location and try again. This may be a source "
                "workspace containing deferred items rather than the workspace you "
                "were trying to save.\n\n"
                "If the file was permanently deleted, items that were not loaded into "
                "memory cannot be recovered. Items already loaded may remain available "
                "in the current session."
            )
            log_message = f"Workspace backing file is missing: {source_path}"
        elif conflict_path is not None:
            title = "Workspace Changed on Disk"
            text = (
                "ImageTool Manager did not overwrite the workspace because the file "
                "changed while the save was in progress:\n\n"
                f"{conflict_path}\n\n"
                "Your changes remain open in ImageTool Manager. Reopen the file to use "
                "the version on disk, or use Save As to keep your open changes."
            )
            log_message = f"Workspace changed during save: {conflict_path}"
        elif access_denied_path is not None:
            title = "Workspace File Cannot Be Updated"
            text = (
                "ImageTool Manager could not update this workspace file:\n\n"
                f"{access_denied_path}\n\n"
                "Another program may have the file open, or the folder may not permit "
                "changes. Close file previews and other programs that use the file. "
                "Also verify that you can write to the folder, and then try again.\n\n"
                "Your changes remain open in ImageTool Manager."
            )
            log_message = f"Access was denied while saving: {access_denied_path}"
        else:
            title = "Error"
            text = "An error occurred while saving the workspace file."
            log_message = "Error while saving workspace"
        logger.error(
            "%s\n%s",
            log_message,
            error.traceback_text,
            extra={"suppress_ui_alert": True},
        )
        erlab.interactive.utils.MessageDialog.critical(
            self._manager,
            title,
            text,
            detailed_text=erlab.interactive.utils._format_traceback(
                error.traceback_text
            ),
        )

    def add_widget(self, widget: QtWidgets.QWidget) -> None:
        """Save a reference to an additional window widget.

        This is mainly used for handling tool windows such as goldtool and dtool opened
        from child ImageTool windows. This way, they can stay open even when the
        ImageTool that opened them is removed.

        All additional windows are closed when the manager is closed.

        Only pass widgets that are not associated with a parent widget.

        Parameters
        ----------
        widget
            The widget to add.
        """
        uid = str(uuid.uuid4())
        widget.setAttribute(QtCore.Qt.WidgetAttribute.WA_DeleteOnClose)
        self._manager._additional_windows[uid] = widget  # Store reference to prevent gc
        widget.destroyed.connect(
            lambda: self._manager._additional_windows.pop(uid, None)
        )
        widget.show()

    def add_childtool(
        self,
        tool: erlab.interactive.utils.ToolWindow,
        *,
        script_inputs: Mapping[str, int | str],
        parent: int | str | None = None,
        show: bool = True,
        uid: str | None = None,
        snapshot_token: str | None = None,
        source_snapshot_token: str | None = None,
        created_time: datetime.datetime | str | bytes | None = None,
        note: str | bytes | None = None,
    ) -> str:
        """Register a child tool window.

        This is mainly used for handling tool windows such as goldtool and dtool opened
        from child ImageTool windows.

        Parameters
        ----------
        tool
            The tool window to add.
        script_inputs
            Named Manager targets consumed by the tool.
        parent
            Optional named input target used to place the tool in the tree. The
            primary input target is used when omitted.
        show
            Whether to show the tool window after adding it, by default `True`.
        """
        if tool.manager_collection == "figures":
            raise ValueError("Figure tools must be registered with add_figuretool()")

        input_targets = dict(script_inputs)
        if not input_targets:
            raise ValueError("script_inputs must not be empty")

        tool_inputs = tool.script_inputs
        declared_inputs = {item.name: item for item in tool_inputs}
        if not declared_inputs or set(declared_inputs) != set(input_targets):
            raise ValueError(
                "script_inputs must match the ToolWindow input declarations"
            )
        primary_input = tool.primary_input
        if primary_input is None:
            raise ValueError("Child ToolWindows must define a primary input")
        input_names = tuple(item.name for item in tool_inputs)
        input_nodes = {
            name: self._manager._node_for_target(input_targets[name])
            for name in input_names
        }
        parent_target = input_targets[primary_input] if parent is None else parent
        parent_node = self._manager._node_for_target(parent_target)
        if all(parent_node is not input_node for input_node in input_nodes.values()):
            raise ValueError("parent must select one of the named input targets")
        bound_inputs: list[ScriptInput] = []
        for name in input_names:
            declaration = declared_inputs[name]
            bound_input = self._manager._lineage_controller._script_input_for_node(
                input_nodes[name],
                name=name,
                source_spec=declaration.parsed_source_spec(),
                data_role=declaration.data_role,
            )
            bound_inputs.append(bound_input)
        source_state = _combine_source_states(
            (
                tool.source_state,
                *(node.source_state for node in input_nodes.values()),
            )
        )
        tool.set_script_inputs(
            tuple(bound_inputs),
            primary_input=primary_input,
            auto_update=tool.source_auto_update,
            state=source_state,
        )
        return self._register_childtool(
            tool,
            parent_target,
            show=show,
            uid=uid,
            snapshot_token=snapshot_token,
            source_snapshot_token=source_snapshot_token,
            created_time=created_time,
            note=note,
        )

    def _register_childtool(
        self,
        tool: erlab.interactive.utils.ToolWindow,
        parent: int | str,
        *,
        show: bool,
        uid: str | None = None,
        snapshot_token: str | None = None,
        source_snapshot_token: str | None = None,
        created_time: datetime.datetime | str | bytes | None = None,
        note: str | bytes | None = None,
    ) -> str:
        """Register a ToolWindow whose canonical inputs are already bound."""
        if not tool.script_inputs or tool.primary_input is None:
            raise ValueError("Child ToolWindows must define script inputs")
        parent_node = self._manager._node_for_target(parent)
        node = _ManagedWindowNode(
            self._manager,
            self._manager._next_node_uid(uid),
            parent_node.uid,
            tool,
            snapshot_token=snapshot_token,
            source_snapshot_token=source_snapshot_token,
            created_time=created_time,
            note=note,
        )
        if not tool._tool_display_name:
            tool._tool_display_name = parent_node.name
        self._manager._register_child_node(node)
        self._manager.tree_view.childtool_added(node.uid, parent)
        self._manager._mark_node_added(node.uid)
        if self._manager._is_figure_node(node):
            self._manager._figure_collection.sync(select_uid=node.uid if show else None)
        if show:
            node.show()
        return node.uid

    def add_imagetool_child(
        self,
        tool: ImageTool,
        parent: int | str,
        *,
        show: bool = True,
        activate: bool = False,
        uid: str | None = None,
        provenance_spec: ToolProvenanceSpec | None = None,
        source_spec: ToolProvenanceSpec | None = None,
        source_binding: ImageToolSelectionSourceBinding | None = None,
        source_auto_update: bool = False,
        source_state: _ManagedWindowNode._source_state_type = "fresh",
        output_id: str | None = None,
        replay_source_data: xr.DataArray | None = None,
        snapshot_token: str | None = None,
        source_snapshot_token: str | None = None,
        created_time: datetime.datetime | str | bytes | None = None,
        note: str | bytes | None = None,
    ) -> str:
        imported = (
            provenance_spec is None
            and source_spec is None
            and source_binding is None
            and output_id is None
            and tool.provenance_spec is not None
        )
        if imported:
            self._manager._workspace_controller.adopt_external_code(
                provenance_code_trust_entries(
                    tool.provenance_spec,
                    location_prefix="imported-imagetool/provenance",
                )
            )
        parent_node = self._manager._node_for_target(parent)
        with self._manager._workspace_controller.local_provenance_change(
            source_owners=lambda: {} if imported else {node.uid: (parent_node.uid,)}
        ):
            if source_spec is None and source_binding is not None:
                source_spec = source_binding.materialize(
                    parent_node.current_source_data()
                )
                source_binding = None
            elif source_spec is not None:
                source_binding = None
            if provenance_spec is None and source_spec is not None:
                provenance_spec = compose_display_provenance(
                    parent_node.displayed_provenance_spec,
                    source_spec,
                    parent_data=parent_node.current_source_data(),
                )
            if provenance_spec is not None:
                tool.set_provenance_spec(provenance_spec)
            node = _ManagedWindowNode(
                self._manager,
                self._manager._next_node_uid(uid),
                parent_node.uid,
                tool,
                provenance_spec=provenance_spec,
                source_spec=source_spec,
                source_binding=source_binding,
                source_auto_update=source_auto_update,
                source_state=source_state,
                output_id=output_id,
                replay_source_data=replay_source_data,
                snapshot_token=snapshot_token,
                source_snapshot_token=source_snapshot_token,
                created_time=created_time,
                note=note,
            )
            self._manager._register_child_node(node)
            if output_id is not None and parent_node.tool_window is not None:
                parent_node.tool_window._register_output_imagetool_target(
                    output_id, node.uid
                )
            self._manager.tree_view.childtool_added(node.uid, parent)
            self._manager._mark_node_added(node.uid)
            self._manager._update_actions()
            if show:
                node.show()
            if activate and node.window is not None:
                erlab.interactive.utils.activate_window(node.window, show=False)
        return node.uid

    def index_from_slicer_area(
        self, slicer_area: erlab.interactive.imagetool.viewer.ImageSlicerArea
    ) -> int | None:
        """Get the index corresponding to the given slicer area."""
        root_wrappers = self._manager._tool_graph.root_wrappers
        for index, wrapper in root_wrappers.items():  # pragma: no branch
            if (wrapper.imagetool is not None) and (wrapper.slicer_area is slicer_area):
                return index
        return None

    def wrapper_from_slicer_area(
        self, slicer_area: erlab.interactive.imagetool.viewer.ImageSlicerArea
    ) -> _ImageToolWrapper | None:
        """Get the ImageTool wrapper corresponding to the given slicer area."""
        index = self._manager.index_from_slicer_area(slicer_area)
        if index is not None:
            return self._manager._tool_graph.root_wrappers[index]
        return None

    def node_from_slicer_area(
        self, slicer_area: erlab.interactive.imagetool.viewer.ImageSlicerArea
    ) -> _ImageToolWrapper | _ManagedWindowNode | None:
        for node in self._manager._tool_graph.nodes.values():
            if node.imagetool is not None and node.slicer_area is slicer_area:
                return node
        return None

    def target_from_slicer_area(
        self, slicer_area: erlab.interactive.imagetool.viewer.ImageSlicerArea
    ) -> int | str | None:
        node = self._manager.node_from_slicer_area(slicer_area)
        if node is None:
            return None
        if isinstance(node, _ImageToolWrapper):
            return node.index
        return node.uid

    def _add_childtool_from_slicerarea(
        self,
        tool: QtWidgets.QWidget,
        parent_slicer_area: erlab.interactive.imagetool.viewer.ImageSlicerArea,
    ) -> None:
        target = self._manager.target_from_slicer_area(parent_slicer_area)
        if target is not None:
            if isinstance(tool, erlab.interactive.utils.ToolWindow):
                if len(tool.script_inputs) != 1 or tool.primary_input is None:
                    raise ValueError(
                        "ToolWindows opened from ImageTool must declare one input"
                    )
                self._manager.add_childtool(
                    tool,
                    script_inputs={tool.script_inputs[0].name: target},
                    parent=target,
                )
                return
            if isinstance(tool, ImageTool):
                self._manager.add_imagetool_child(tool, target)
                return

        # The parent slicer area is not owned by this manager; just keep track of it
        self._manager.add_widget(tool)

    def _get_childtool_and_parent(
        self, uid: str
    ) -> tuple[erlab.interactive.utils.ToolWindow, int]:
        """Get the child tool window and parent index corresponding to the given UID.

        Parameters
        ----------
        uid
            The unique ID of the child tool to get.

        Returns
        -------
        ToolWindow
            The child tool window corresponding to the given UID.
        int
            The index of the parent ImageTool window.
        """
        node = self._manager._child_node(uid)
        if (
            node.pending_workspace_tool_payload is not None
            and not node.materialize_pending_workspace_payload()
        ):
            raise KeyError(f"No child tool with UID {uid} found")
        tool = node.tool_window
        if tool is None or not erlab.interactive.utils.qt_is_valid(tool):
            self._manager._remove_childtool(uid)
            raise KeyError(f"No child tool with UID {uid} found")
        if node.parent_uid is None:
            return tool, -1
        return tool, self._manager._root_wrapper_for_uid(uid).index

    def get_childtool(self, uid: str) -> erlab.interactive.utils.ToolWindow:
        """Get the child tool window corresponding to the given UID.

        Parameters
        ----------
        uid
            The unique ID of the child tool to get.

        Returns
        -------
        ToolWindow
            The child tool window corresponding to the given UID.
        """
        return self._manager._get_childtool_and_parent(uid)[0]

    def show_childtool(self, uid: str) -> None:
        """Show the child tool window corresponding to the given UID."""
        self._manager._child_node(uid).show()

    def _remove_childtool(
        self,
        uid: str,
        *,
        update_view: bool = True,
        preflight: bool = True,
    ) -> None:
        """Unregister a child tool window.

        Parameters
        ----------
        uid
            The unique ID of the child tool to remove.
        """
        if uid not in self._manager._tool_graph.nodes:
            return
        subtree_uids = self._manager._tool_graph.subtree_uids(uid)
        figure_uids = {
            node_uid
            for node_uid in subtree_uids
            if self._manager._is_figure_uid(node_uid)
        }
        link_keys_by_uid = {
            node_uid: node.workspace_link_key
            for node_uid in subtree_uids
            if (node := self._manager._tool_graph.nodes.get(node_uid)) is not None
            and node.workspace_link_key is not None
        }
        closing_document = self._manager._workspace_state.closing_document
        removed_uids = self._manager._remove_uid_target(
            uid,
            update_view=update_view,
            preflight=preflight,
        )
        if not removed_uids or closing_document:
            return
        self._manager._mark_singleton_workspace_link_groups_dirty(
            {
                link_keys_by_uid[node_uid]
                for node_uid in removed_uids
                if node_uid in link_keys_by_uid
            }
        )
        if removed_uids & figure_uids:
            self._manager._figure_collection.sync()
        self._manager._update_actions()

    def eventFilter(
        self, obj: QtCore.QObject | None = None, event: QtCore.QEvent | None = None
    ) -> bool:
        """Event filter that intercepts select all and copy shortcuts.

        For some operating systems, shortcuts are often intercepted by actions in the
        menu bar. This filter ensures that the shortcuts work as expected when the
        target widget has focus.
        """
        if (
            event is not None
            and event.type() == QtCore.QEvent.Type.ShortcutOverride
            and isinstance(obj, QtWidgets.QWidget)
            and obj.hasFocus()
        ):
            event = typing.cast("QtGui.QKeyEvent", event)
            if event.matches(QtGui.QKeySequence.StandardKey.SelectAll) or event.matches(
                QtGui.QKeySequence.StandardKey.Copy
            ):
                event.accept()
                return True
        return QtWidgets.QMainWindow.eventFilter(self._manager, obj, event)
