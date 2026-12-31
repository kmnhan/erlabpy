"""Complete ImageTool window with menubar and keyboard shortcuts.

This module implements :class:`BaseImageTool` and :class:`ImageTool` that contains all
functionality of the ImageTool window, including GUI controls and keyboard shortcuts.

"""

from __future__ import annotations

from erlab._provenance._model import (
    FileDataSelection,
    ReplayStep,
    ToolProvenanceSpec,
    parse_tool_provenance_spec,
)
from erlab.interactive import _persistence_constants
from erlab.utils import _netcdf

__all__ = ["BaseImageTool", "ImageTool"]

import json
import os
import typing

import numpy as np
import numpy.typing as npt
import xarray as xr
from qtpy import QtCore, QtGui, QtWidgets

import erlab
from erlab._provenance._checkpoint import _read_versioned_file, checkpoint_data
from erlab._provenance._document import RecordedHistory
from erlab._provenance._files import (
    _capture_loader_file,
    _legacy_dataarray_selection,
    _load_provenance_from_file_details,
    _with_migrated_file_source,
)
from erlab.interactive import _qt_state, _shortcut_sequences
from erlab.interactive._code_trust import (
    create_manifest,
    execution_capability_allows,
    external_document_trust,
    issue_execution_capability,
    new_document_trust,
    untrusted_document_trust,
)
from erlab.interactive.imagetool import _serialization
from erlab.interactive.imagetool._controls_bar import _ControlsBar
from erlab.interactive.imagetool.viewer_state import _select_input_dataarrays

if typing.TYPE_CHECKING:
    from collections.abc import Callable, Mapping
    from weakref import ReferenceType

    from erlab._code_trust import CodeTrustManifest
    from erlab._provenance._graph import DisplayFilter
    from erlab.interactive._code_trust._api import _DocumentTrust
    from erlab.interactive.imagetool.manager._wrapper import _ManagedWindowNode
    from erlab.interactive.imagetool.slicer import ArraySlicer


class BaseImageTool(QtWidgets.QMainWindow):
    """Base class for an ImageTool window.

    This class combines the :class:`ImageSlicerArea
    <erlab.interactive.imagetool.viewer.ImageSlicerArea>` and the controls into a single
    window.

    Use this class only if you want to extend ImageTool without the menubar or keyboard
    shortcuts. Otherwise, use :class:`ImageTool
    <erlab.interactive.imagetool.ImageTool>`.

    Parameters
    ----------
    data
        The data to be displayed.
    parent
        The parent widget.
    **kwargs
        Additional keyword arguments to the underlying :class:`ImageSlicerArea
        <erlab.interactive.imagetool.viewer.ImageSlicerArea>`.

    """

    def __init__(
        self,
        data=None,
        parent: QtWidgets.QWidget | None = None,
        *,
        _saved_window_state: object = None,
        _legacy_window_rect: object = None,
        _filter_checkpoint: tuple[DisplayFilter, xr.DataArray] | None = None,
        **kwargs,
    ) -> None:
        super().__init__(parent=parent)
        state = kwargs.pop("state", None)
        transpose = bool(kwargs.pop("transpose", False))
        self._provenance_spec: ToolProvenanceSpec | None = None
        self._managed_node: ReferenceType[_ManagedWindowNode] | None = None
        self._provenance_code_trust = new_document_trust()
        self._slicer_area = erlab.interactive.imagetool.viewer.ImageSlicerArea(
            self, data, **kwargs
        )
        self.cursor_controls = (
            erlab.interactive.imagetool.controls.ItoolCrosshairControls(
                self.slicer_area, orientation=QtCore.Qt.Orientation.Vertical
            )
        )
        self.colormap_controls = (
            erlab.interactive.imagetool.controls.ItoolColormapControls(self.slicer_area)
        )
        self.binning_controls = (
            erlab.interactive.imagetool.controls.ItoolBinningControls(self.slicer_area)
        )

        self.controls_bar = _ControlsBar(self)
        self.controls_bar.add_group(self.cursor_controls, "Cursor controls")
        self.controls_bar.add_group(self.colormap_controls, "Color controls")
        self.controls_bar.add_group(self.binning_controls, "Binning controls")

        central_widget = QtWidgets.QWidget(self)
        central_layout = QtWidgets.QVBoxLayout(central_widget)
        central_layout.setContentsMargins(0, 0, 0, 0)
        central_layout.setSpacing(0)
        central_layout.addWidget(self.controls_bar)
        central_layout.addWidget(self.slicer_area, 1)
        self.setCentralWidget(central_widget)

        # Restore geometry before applying the slicer state. Some state updates create
        # the native window and queue its initial resize on the window system backend.
        restored_window_state = (
            _saved_window_state is not None
            and _qt_state.restore_qt_window_state(self, _saved_window_state)
        )
        if not restored_window_state and _legacy_window_rect is not None:
            _qt_state.restore_qt_window_state(self, {"rect": _legacy_window_rect})

        try:
            if state is not None:
                self.slicer_area._set_state(state, filter_checkpoint=_filter_checkpoint)
            if transpose:
                self.slicer_area.transpose_main_image()
        finally:
            self.slicer_area._workspace_load_profiler = None
        self._sync_file_load_provenance()

        # Allow writing history after initialization
        self.slicer_area._write_history = True

    def sizeHint(self) -> QtCore.QSize:
        return QtCore.QSize(720, 720)

    @property
    def slicer_area(self) -> erlab.interactive.imagetool.viewer.ImageSlicerArea:
        """
        The underlying :class:`ImageSlicerArea
        <erlab.interactive.imagetool.viewer.ImageSlicerArea>`.
        """  # noqa: D205
        return self._slicer_area

    @property
    def array_slicer(self) -> ArraySlicer:
        """
        The underlying :class:`ArraySlicer
        <erlab.interactive.imagetool.slicer.ArraySlicer>`.
        """  # noqa: D205
        return self.slicer_area.array_slicer

    @property
    def controls_visible(self) -> bool:
        """Whether the ImageTool controls are shown."""
        return not self.controls_bar.isHidden()

    @controls_visible.setter
    def controls_visible(self, visible: bool) -> None:
        self._set_controls_visible(visible)

    def _set_controls_visible(self, visible: bool) -> None:
        visible = bool(visible)
        self.controls_bar.setVisible(visible)

        menu_bar = self.menuBar()
        action = getattr(menu_bar, "action_dict", {}).get("toggleControlsAct")
        if isinstance(action, QtGui.QAction):
            with QtCore.QSignalBlocker(action):
                action.setChecked(visible)

    @QtCore.Slot(bool)
    def _set_controls_visible_recorded(self, visible: bool) -> None:
        visible = bool(visible)
        if visible == self.controls_visible:
            self._set_controls_visible(visible)
            return

        self.slicer_area.record_history_mutation(
            None, lambda: self._set_controls_visible(visible)
        )

    @property
    def provenance_spec(
        self,
    ) -> ToolProvenanceSpec | None:
        """Return the recorded calculation for the current ImageTool data."""
        if (
            self._managed_node is not None
            and (node := self._managed_node()) is not None
            and node.manager._operations.current_history(node) is not None
        ):
            return node.provenance_spec
        return self._provenance_spec

    def set_provenance_spec(
        self,
        provenance_spec: ToolProvenanceSpec | Mapping[str, typing.Any] | None,
        *,
        _code_trust: _DocumentTrust | None = None,
    ) -> None:
        """Set a standalone description or the fallback for a managed window."""
        self._provenance_spec = parse_tool_provenance_spec(provenance_spec)
        if _code_trust is not None:
            self._provenance_code_trust = _code_trust

    def _portable_provenance(
        self, spec: ToolProvenanceSpec | None
    ) -> ToolProvenanceSpec | RecordedHistory | None:
        if (
            self._managed_node is not None
            and (node := self._managed_node()) is not None
        ):
            manager = node.manager
            history = manager._operations.portable_history(node)
            if history is not None:
                return history
            if spec is not None:
                return manager._provenance_revisions.portable_spec(spec)
        return spec

    def _provenance_code_trust_manifest(self) -> CodeTrustManifest:
        from erlab._provenance._trust import provenance_code_trust_entries

        manager = (
            self.slicer_area._manager_instance if self.slicer_area._in_manager else None
        )
        return create_manifest(
            "erlab.imagetool-provenance",
            1,
            provenance_code_trust_entries(
                self.slicer_area.displayed_provenance_spec(),
                location_prefix="runtime",
                input_store=None if manager is None else manager._provenance_revisions,
            ),
        )

    def _provenance_code_authorization(self) -> tuple[CodeTrustManifest, object | None]:
        """Transfer only the current source recipe's approved executable content."""
        manifest = self._provenance_code_trust_manifest()
        authorize = self.slicer_area._stored_code_authorizer
        if authorize is not None:
            capability = authorize(manifest.entries)
        else:
            _trust, capability = issue_execution_capability(
                self._provenance_code_trust, manifest.entries
            )
        return manifest, capability

    def _provenance_code_trust_for_copy(self) -> _DocumentTrust:
        manifest, capability = self._provenance_code_authorization()
        return (
            new_document_trust()
            if execution_capability_allows(capability, manifest.entries)
            else external_document_trust(manifest)
        )

    def _sync_file_load_provenance(self) -> None:
        """Use file-load details as replay provenance when the current data has them."""
        file_path = self.slicer_area._file_path
        if file_path is None:
            return
        replay_steps: tuple[ReplayStep, ...] = ()
        if self.slicer_area._load_preparation_operations:
            replay_steps = tuple(
                ReplayStep(operation=operation, input_policy="current")
                for operation in self.slicer_area._load_preparation_operations
            )
        origin = self.slicer_area._file_input
        provenance_spec = _load_provenance_from_file_details(
            file_path,
            self.slicer_area._load_func,
            previous=origin.call if origin is not None else None,
            cast_float64=bool(self.slicer_area._source_image_cast),
            computed=self.slicer_area._source_computed,
            radian_coords=self.slicer_area._radian_coords,
            replay_steps=replay_steps,
        )
        self.set_provenance_spec(provenance_spec)

    def _migrate_legacy_file_load_selection(self) -> FileDataSelection | None:
        """Return the old selection only if its array is known without a read."""
        load_func = self.slicer_area._load_func
        if self.slicer_area._file_path is None or load_func is None:
            return None
        loader, kwargs, previous = load_func
        selection = _legacy_dataarray_selection(loader, previous)
        if selection is None:
            return None
        self.slicer_area._load_func = (loader, kwargs, selection)
        self._sync_file_load_provenance()
        return previous

    def to_dataset(self) -> xr.Dataset:
        return self._state_dataset(self._portable_provenance(self.provenance_spec))

    def _state_dataset(
        self,
        spec: ToolProvenanceSpec | RecordedHistory | None,
        *,
        include_filter: bool = True,
    ) -> xr.Dataset:
        data = self.slicer_area._persistence_data()
        state = self.slicer_area._slicer_state(include_filter=include_filter)
        name = data.name
        if name is None:
            name = ""
        ds = data.to_dataset(
            name=_persistence_constants.ITOOL_DATA_NAME, promote_attrs=False
        )
        attrs = {
            "itool_state": json.dumps(state),
            "itool_title": self.windowTitle(),
            "itool_name": str(name),
            "itool_window_state": _qt_state.qt_window_state_json(self),
            "erlab_version": erlab.__version__,
        }
        if data.chunks is not None or self.slicer_area._recorded_filter is not None:
            attrs["itool_chunks"] = _serialization.calculation_chunks(ds)
        if spec is not None:
            attrs[_persistence_constants.ITOOL_PROVENANCE_SPEC_ATTR] = json.dumps(
                spec.model_dump(mode="json")
            )
        return ds.assign_attrs(attrs)

    def to_file(self, filename: str | os.PathLike) -> None:
        """Save the data, state, title, and geometry of the tool to a file.

        The saved netcdf dataset can be used to recreate the ImageTool with the class
        method :meth:`from_file`.

        Parameters
        ----------
        filename
            The name of the target netcdf file.

        """
        _netcdf.encode_private_coords(
            self.to_dataset(), _persistence_constants.ITOOL_DATA_NAME
        ).to_netcdf(filename, engine="h5netcdf", invalid_netcdf=True)

    @classmethod
    def from_dataset(cls, ds: xr.Dataset, **kwargs) -> typing.Self:
        """Restore a window from a dataset saved using :meth:`to_dataset`.

        Parameters
        ----------
        ds
            The dataset.
        **kwargs
            Additional keyword arguments passed to the constructor.

        """
        ds = _netcdf.restore_private_coords(ds, _persistence_constants.ITOOL_DATA_NAME)
        saved_version = ds.attrs.get("erlab_version", "0.0.0")
        if erlab.utils.misc.is_newer_version(saved_version):  # pragma: no cover
            erlab.utils.misc.emit_user_level_warning(
                f"This ImageTool was saved with a newer version of erlab "
                f"({saved_version}) than the current version "
                f"({erlab.__version__}). Some features may not be supported.",
            )
        if (layout := ds.attrs.get("itool_chunks")) is not None:
            ds = _serialization.restore_calculation_chunks(ds, layout)
            kwargs.setdefault("auto_compute", False)
        name = ds.attrs["itool_name"]
        name = None if name == "" else name
        tool = cls(
            _serialization.restore_legacy_nonuniform_data(
                ds[_persistence_constants.ITOOL_DATA_NAME].rename(name), saved_version
            ),
            state=json.loads(ds.attrs["itool_state"]),
            _accepted_image=kwargs.get("_in_manager", False),
            _saved_window_state=ds.attrs.get("itool_window_state"),
            _legacy_window_rect=ds.attrs.get("itool_rect"),
            **kwargs,
        )
        previous_selection = tool._migrate_legacy_file_load_selection()
        migrated = tool.provenance_spec

        provenance_spec = ds.attrs.get(
            _persistence_constants.ITOOL_PROVENANCE_SPEC_ATTR
        )
        if provenance_spec is not None:
            try:
                saved_provenance = parse_tool_provenance_spec(
                    typing.cast("Mapping[str, typing.Any]", json.loads(provenance_spec))
                )
                if (
                    previous_selection is not None
                    and saved_provenance is not None
                    and migrated is not None
                ):
                    saved_provenance = _with_migrated_file_source(
                        saved_provenance, migrated, previous_selection
                    )
                tool.set_provenance_spec(saved_provenance)
            except Exception:
                erlab.utils.misc.emit_user_level_warning(
                    "Ignoring invalid saved ImageTool provenance metadata.",
                )
        tool.setWindowTitle(ds.attrs["itool_title"])
        # Standalone files carry no authorization. A Manager supplies its own
        # authorizer when the window is attached to the workspace.
        tool._provenance_code_trust = untrusted_document_trust()
        return tool

    @classmethod
    def from_file(cls, filename: str | os.PathLike, **kwargs) -> typing.Self:
        """Restore a window from a file saved using :meth:`to_file`.

        Parameters
        ----------
        filename
            The name of the file.
        **kwargs
            Additional keyword arguments passed to the constructor.
        """
        return cls.from_dataset(xr.load_dataset(filename, engine="h5netcdf"), **kwargs)

    def duplicate(self, **kwargs) -> typing.Self:
        """Create a duplicate of the current ImageTool window.

        This method creates a new instance of the ImageTool with the same data and state
        as the current one.

        Parameters
        ----------
        kwargs
            Additional keyword arguments passed to the constructor of the new ImageTool.

        Returns
        -------
        tool
            The duplicated ImageTool window.

        """
        managed = kwargs.get("_in_manager", False)
        data = self.slicer_area._persistence_data()
        if kwargs.pop("_detach_workspace", False):
            data = checkpoint_data(data)
            for variable in (data.variable, *data.coords.variables.values()):
                variable.encoding.pop("source", None)
        kwargs["state"] = self.slicer_area._slicer_state(include_filter=not managed)
        new_tool = self.__class__(data.copy(deep=False), **kwargs)
        if not managed:
            portable = self._portable_provenance(self.provenance_spec)
            spec = (
                portable.as_spec()
                if isinstance(portable, RecordedHistory)
                else portable
            )
            new_tool.set_provenance_spec(
                spec, _code_trust=self._provenance_code_trust_for_copy()
            )
        new_tool.setGeometry(self.geometry())
        return new_tool

    @QtCore.Slot()
    def move_to_manager(self) -> None:
        from erlab.interactive.imagetool.manager import show_in_manager

        show_in_manager(self.to_dataset())
        self.close()

    def eventFilter(
        self, obj: QtCore.QObject | None = None, event: QtCore.QEvent | None = None
    ) -> bool:
        # For some reason, the select all and copy shortcuts don't work in vbox menu
        # widgets. The events start at the ItoolGraphicsLayoutWidget and is never passed
        # to menu widgets so we need to intercept them at a higher level.
        if event is not None and event.type() == QtCore.QEvent.Type.ShortcutOverride:
            event = typing.cast("QtGui.QKeyEvent", event)
            focused = QtWidgets.QApplication.focusWidget()
            if isinstance(
                focused, QtWidgets.QAbstractSpinBox | QtWidgets.QLineEdit
            ) and (
                event.matches(QtGui.QKeySequence.StandardKey.SelectAll)
                or event.matches(QtGui.QKeySequence.StandardKey.Copy)
            ):
                QtWidgets.QApplication.sendEvent(focused, event)
                return True

        return super().eventFilter(obj, event)

    def closeEvent(self, evt: QtGui.QCloseEvent | None) -> None:
        self.slicer_area._discard_pending_history_entry()
        self.slicer_area._close_data_resource_cache()
        self.slicer_area.close_associated_windows()
        super().closeEvent(evt)


class ImageTool(BaseImageTool):
    """The ImageTool window class.

    This class adds the menubar with keyboard shortcuts to :class:`BaseImageTool
    <erlab.interactive.imagetool.BaseImageTool>`. Use this class to create an ImageTool
    window.

    Instead of instantiating this class directly, users should use the convenience
    function :func:`itool <erlab.interactive.imagetool.itool>`.

    Parameters
    ----------
    data
        The data to be displayed.
    **kwargs
        Additional keyword arguments to :class:`BaseImageTool
        <erlab.interactive.imagetool.BaseImageTool>`.

    Signals
    -------
    sigTitleChanged(str)
        Emitted when the title of the window is changed by setting a new data or file.
        It is *not* emitted when the title is changed by other means such as
        :meth:`setWindowTitle`.

    """

    sigTitleChanged = QtCore.Signal(str)  #: :meta private:

    def __init__(self, data=None, **kwargs) -> None:
        super().__init__(data, **kwargs)
        self.__recent_name_filter: str | None = None
        self.__recent_directory: str | None = None
        self._managed_reveal_callback: Callable[[], bool] | None = None

        self._dask_menu = erlab.interactive._dask.DaskMenu(self, "Dask")
        self._history_menu = erlab.interactive.imagetool._history.HistoryMenu(
            self.slicer_area, "History"
        )
        self.initialize_actions()
        self.setMenuBar(ItoolMenuBar(self))

        self.slicer_area.sigDataChanged.connect(self._update_title)
        self._update_title()
        self.slicer_area.installEventFilter(self)

    @property
    def _recent_name_filter(self) -> str | None:
        if self.slicer_area._manager_instance is not None:
            return self.slicer_area._manager_instance._recent_name_filter
        return self.__recent_name_filter

    @_recent_name_filter.setter
    def _recent_name_filter(self, value: str | None) -> None:
        if self.slicer_area._manager_instance is not None:
            self.slicer_area._manager_instance._recent_name_filter = value
        self.__recent_name_filter = value

    @property
    def _recent_directory(self) -> str | None:
        manager = self.slicer_area._manager_instance
        if manager is not None:
            return manager._recent_or_default_directory()
        return self.__recent_directory

    @_recent_directory.setter
    def _recent_directory(self, value: str | None) -> None:
        if self.slicer_area._manager_instance is not None:
            self.slicer_area._manager_instance._recent_directory = value
        self.__recent_directory = value

    def initialize_actions(self) -> None:
        self.open_act = QtWidgets.QAction("&Open…", self)
        self.open_act.setShortcut(_shortcut_sequences.IMAGETOOL_OPEN)
        self.open_act.triggered.connect(self._open_file)
        self.open_act.setIcon(QtGui.QIcon.fromTheme("document-open"))

        self.save_act = QtWidgets.QAction("&Save As…", self)
        self.save_act.setShortcut(_shortcut_sequences.IMAGETOOL_SAVE_AS)
        self.save_act.triggered.connect(self._export_file)
        self.save_act.setIcon(QtGui.QIcon.fromTheme("document-save-as"))

        self.close_act = QtWidgets.QAction("&Close", self)
        self.close_act.setShortcut(_shortcut_sequences.IMAGETOOL_CLOSE)
        self.close_act.triggered.connect(self._hide_or_close)
        self.close_act.setIcon(QtGui.QIcon.fromTheme("window-close"))

        self.remove_act = QtWidgets.QAction("Remove from Manager", self)
        self.remove_act.setShortcut(_shortcut_sequences.IMAGETOOL_REMOVE)
        self.remove_act.setShortcutContext(
            QtCore.Qt.ShortcutContext.WidgetWithChildrenShortcut
        )
        self.remove_act.triggered.connect(self.slicer_area.remove_from_manager)
        self.remove_act.setVisible(self.slicer_area._in_manager)

        self.reveal_in_manager_act = QtWidgets.QAction(
            "Reveal in ImageTool Manager", self
        )
        self.reveal_in_manager_act.setObjectName("itool_reveal_in_manager_action")
        self.reveal_in_manager_act.setIcon(QtGui.QIcon.fromTheme("go-jump"))
        self.reveal_in_manager_act.setShortcut(
            _shortcut_sequences.IMAGETOOL_REVEAL_MANAGER
        )
        self.reveal_in_manager_act.setShortcutContext(
            QtCore.Qt.ShortcutContext.WidgetWithChildrenShortcut
        )
        self.reveal_in_manager_act.setVisible(False)
        self.reveal_in_manager_act.triggered.connect(self._reveal_in_manager)

        self.toggle_controls_act = QtWidgets.QAction("Show Controls", self)
        self.toggle_controls_act.setCheckable(True)
        self.toggle_controls_act.setChecked(self.controls_visible)
        self.toggle_controls_act.triggered.connect(self._set_controls_visible_recorded)

        self._dask_menu.addSeparator()
        self._dask_menu.addAction(self.slicer_area.compute_act)
        self._dask_menu.addAction(self.slicer_area.chunk_auto_act)
        self._dask_menu.addAction(self.slicer_area.chunk_act)

    @QtCore.Slot()
    def _hide_or_close(self) -> None:
        if self.slicer_area._in_manager:
            self.hide()
        else:
            self.close()

    def _set_managed_reveal_callback(self, callback: Callable[[], bool] | None) -> None:
        """Set the manager-owned callback that reveals this window's row."""
        self._managed_reveal_callback = callback
        if not erlab.interactive.utils.qt_is_valid(self):  # pragma: no cover
            # Deleted Qt wrappers are binding-dependent during manager teardown.
            return
        available = callback is not None
        if erlab.interactive.utils.qt_is_valid(
            self.reveal_in_manager_act
        ):  # pragma: no branch
            self.reveal_in_manager_act.setVisible(available)
        menu = getattr(self.menuBar(), "menu_dict", {}).get("windowMenu")
        if isinstance(menu, QtWidgets.QMenu) and erlab.interactive.utils.qt_is_valid(
            menu
        ):  # pragma: no branch
            menu_action = menu.menuAction()
            if menu_action is not None and erlab.interactive.utils.qt_is_valid(
                menu_action
            ):  # pragma: no branch
                menu_action.setVisible(available)

    @QtCore.Slot()
    def _reveal_in_manager(self) -> None:
        callback = self._managed_reveal_callback
        if callback is not None:
            callback()

    @property
    def mnb(self) -> ItoolMenuBar:
        return typing.cast("ItoolMenuBar", self.menuBar())

    def _update_title(self) -> None:
        if self.slicer_area._data is not None:
            title = self.slicer_area.display_name
            self.setWindowTitle(title)
            self.sigTitleChanged.emit(title)

    @QtCore.Slot()
    def _open_file(self, *, native: bool = True) -> None:
        dialog = QtWidgets.QFileDialog(self)
        dialog.setAcceptMode(QtWidgets.QFileDialog.AcceptMode.AcceptOpen)
        dialog.setFileMode(QtWidgets.QFileDialog.FileMode.ExistingFile)
        valid_loaders: dict[str, tuple[Callable, dict]] = (
            erlab.interactive.utils.file_loaders()
        )
        dialog.setNameFilters(valid_loaders.keys())
        if not native:
            dialog.setOption(QtWidgets.QFileDialog.Option.DontUseNativeDialog)

        if self._recent_name_filter is not None:
            dialog.selectNameFilter(self._recent_name_filter)

        if self._recent_directory is not None:
            dialog.setDirectory(self._recent_directory)

        if dialog.exec():
            fname = dialog.selectedFiles()[0]

            # This also sets the recent name filter & dir for the manager through the
            # setter method
            self._recent_name_filter = dialog.selectedNameFilter()
            self._recent_directory = os.path.dirname(fname)

            fn, kargs = valid_loaders[self._recent_name_filter]

            try:
                with erlab.interactive.utils.wait_dialog(self, "Loading..."):
                    backing = _capture_loader_file(fname, fn, kargs)
                    loaded_data = _read_versioned_file(fn, fname, kargs, backing)
                selected_data = _select_input_dataarrays(loaded_data, self)
                if selected_data is None:
                    return
                first = selected_data[0]
                self.slicer_area.replace_source_data(
                    first.data,
                    _file_backing=backing,
                    file_path=fname,
                    load_func=(fn, kargs, first.selection),
                    preparation_operations=first.operations,
                )
                for prepared in selected_data[1:]:
                    tool = ImageTool(
                        prepared.data,
                        _file_backing=backing,
                        file_path=fname,
                        load_func=(fn, kargs, prepared.selection),
                        preparation_operations=prepared.operations,
                    )
                    self.slicer_area.add_tool_window(
                        tool, update_title=False, transfer_to_manager=False
                    )
            except Exception:
                erlab.interactive.utils.MessageDialog.critical(
                    self,
                    "Error",
                    "An error occurred while loading the file.",
                    "Try again with a different loader.",
                )
                self._open_file()
            else:
                self.slicer_area.view_all()

    @QtCore.Slot()
    def _export_file(self, *, native: bool = True) -> None:
        data = self.slicer_area.displayed_data
        if data is None:
            raise ValueError("Data is Empty!")
        dialog = QtWidgets.QFileDialog(self)
        dialog.setAcceptMode(QtWidgets.QFileDialog.AcceptMode.AcceptSave)
        dialog.setFileMode(QtWidgets.QFileDialog.FileMode.AnyFile)
        if not native:
            dialog.setOption(QtWidgets.QFileDialog.Option.DontUseNativeDialog)

        # Keep format-specific saver logic local to the export action.
        def _add_igor_scaling(darr: xr.DataArray) -> xr.DataArray:
            scaling = [[1, 0]]
            for i in range(darr.ndim):
                coord: npt.NDArray = np.asarray(darr[darr.dims[i]].values)
                delta = coord[1] - coord[0]
                scaling.append([delta, coord[0]])
            if darr.ndim == 4:
                scaling[0] = scaling.pop(-1)
            darr.attrs["IGORWaveScaling"] = scaling
            return darr

        def _to_netcdf(darr: xr.DataArray, file: str, **kwargs) -> None:
            darr.to_netcdf(file, **kwargs)

        def _to_hdf5(darr: xr.DataArray, file: str, **kwargs) -> None:
            _to_netcdf(_add_igor_scaling(darr), file, **kwargs)

        def _to_igor_wave(darr: xr.DataArray, file: str) -> None:
            implicit_coords = {
                dim: np.arange(darr.sizes[dim], dtype=np.float64)
                for dim in darr.dims
                if dim not in darr.coords
            }
            if implicit_coords:
                darr = darr.assign_coords(implicit_coords)
            erlab.io.igor.save_wave(darr, file)

        valid_savers: dict[str, tuple[Callable, dict[str, typing.Any]]] = {
            "xarray HDF5 Files (*.h5)": (
                _to_hdf5,
                {"engine": "h5netcdf", "invalid_netcdf": True},
            ),
            "NetCDF Files (*.nc *.nc4 *.cdf)": (_to_netcdf, {}),
            "Igor Binary Waves (*.ibw)": (_to_igor_wave, {}),
        }

        dialog.setNameFilters(valid_savers.keys())
        dialog.setDirectory(f"{data.name}.h5")
        # dialog.setOption(QtWidgets.QFileDialog.Option.DontUseNativeDialog)
        if dialog.exec():
            files = dialog.selectedFiles()
            fn, kargs = valid_savers[dialog.selectedNameFilter()]
            with erlab.interactive.utils.wait_dialog(self, "Saving..."):
                fn(data, files[0], **kargs)


class ItoolMenuBar(erlab.interactive.utils.DictMenuBar):
    def __init__(self, tool: ImageTool) -> None:
        super().__init__(tool)
        self.createMenus()

    @property
    def image_tool(self) -> ImageTool:
        return typing.cast("ImageTool", self.parent())

    @property
    def slicer_area(self) -> erlab.interactive.imagetool.viewer.ImageSlicerArea:
        return self.image_tool.slicer_area

    @property
    def array_slicer(self) -> ArraySlicer:
        return self.slicer_area.array_slicer

    def _generate_menu_kwargs(self) -> dict:
        guideline_actions = self.slicer_area.main_image._guideline_actions
        guideline_follow_action = self.slicer_area.main_image._guideline_follow_action
        release_notes_action, open_docs_action, report_issue_action = (
            erlab.interactive.utils.make_help_actions(self.image_tool)
        )
        menu_kwargs: dict[str, typing.Any] = {
            "fileMenu": {
                "title": "&File",
                "actions": {
                    "openAct": self.image_tool.open_act,
                    "saveAsAct": self.image_tool.save_act,
                    "reloadAct": self.slicer_area.reload_act,
                    "sep0": {"separator": True},
                    "closeAct": self.image_tool.close_act,
                    "removeAct": self.image_tool.remove_act,
                    "sep1": {"separator": True},
                    "moveToManagerAct": {
                        "text": "Move to Manager",
                        "triggered": self.image_tool.move_to_manager,
                        "shortcut": _shortcut_sequences.IMAGETOOL_REVEAL_MANAGER,
                    },
                    "SettingsAct": {
                        "text": "Settings",
                        "triggered": self._settings,
                        "shortcut": _shortcut_sequences.IMAGETOOL_SETTINGS,
                        "sep_after": True,
                    },
                },
            },
            "editMenu": {
                "title": "&Edit",
                "actions": {
                    "undoAct": self.slicer_area.undo_act,
                    "redoAct": self.slicer_area.redo_act,
                    "historyMenu": {"menu": self.image_tool._history_menu},
                    "sep": {"separator": True},
                    "&Copy Cursor Values": {
                        "shortcut": _shortcut_sequences.IMAGETOOL_COPY_CURSOR_VALUES,
                        "triggered": self._copy_cursor_val,
                    },
                    "&Copy Cursor Indices": {
                        "shortcut": _shortcut_sequences.IMAGETOOL_COPY_CURSOR_INDICES,
                        "triggered": self._copy_cursor_idx,
                        "sep_after": True,
                    },
                    "Edit Coordinates": {
                        "triggered": self._assign_coords,
                    },
                    "Edit Attributes": {
                        "triggered": self._assign_attrs,
                    },
                    "renameAct": {
                        "text": "Rename…",
                        "triggered": self._rename_dims_coords,
                    },
                    "Swap Dimensions": {
                        "triggered": self._swap_dims,
                        "sep_after": True,
                    },
                    "Rotate": {"triggered": self._rotate},
                    "kspaceConversionAct": {
                        "text": "Convert to kspace…",
                        "triggered": self._convert_to_kspace,
                        "sep_after": True,
                    },
                    "Crop": {"triggered": self._crop},
                    "Crop to View": {
                        "triggered": self._crop_to_view,
                        "tooltip": "Crop to the current axes view range",
                    },
                    "selectDataAct": {
                        "text": "Select Data…",
                        "triggered": self._select_data,
                    },
                    "aggregateAct": {
                        "text": "Aggregate…",
                        "triggered": self._aggregate,
                    },
                    "interpolateAct": {
                        "text": "Interpolate…",
                        "triggered": self._interpolate,
                    },
                    "uniformInterpolateAct": {
                        "text": "Interpolate Uniform Grid…",
                        "triggered": self._interpolate_uniform,
                    },
                    "sortByAct": {
                        "text": "Sort By…",
                        "triggered": self._sort_by,
                    },
                    "leadingEdgeAct": {
                        "text": "Leading Edge…",
                        "triggered": self._leading_edge,
                    },
                    "divideByCoordinateAct": {
                        "text": "Divide by Coordinate…",
                        "triggered": self._divide_by_coord,
                    },
                    "Coarsen": {"triggered": self._coarsen},
                    "Thin": {"triggered": self._thin},
                    "squeezeAct": {
                        "text": "Squeeze…",
                        "triggered": self._squeeze,
                    },
                    "Symmetrize": {
                        "actions": {
                            "mirrorAct": {
                                "text": "Mirror…",
                                "triggered": self._symmetrize,
                            },
                            "rotationalAct": {
                                "text": "Rotational…",
                                "triggered": self._symmetrize_nfold,
                            },
                        }
                    },
                    "shiftAct": {
                        "text": "Shift…",
                        "triggered": self._shift,
                    },
                    "correctWithEdgeAct": {
                        "text": "Correct With Edge…",
                        "triggered": self._correct_with_edge,
                        "sep_after": True,
                    },
                    "imageDerivativeAct": {
                        "text": "Image Derivative…",
                        "triggered": self._image_derivative,
                    },
                    "denoiseAct": {
                        "text": "Denoise…",
                        "triggered": self._denoise,
                    },
                    "removeMeshAct": {
                        "text": "Remove Mesh…",
                        "triggered": self._remove_mesh,
                    },
                },
            },
            "viewMenu": {
                "title": "&View",
                "actions": {
                    "viewAllAct": self.slicer_area.view_all_act,
                    "transposeAct": self.slicer_area.transpose_act,
                    "invertAxisMenu": {"title": "Invert Axis", "actions": {}},
                    "toggleControlsAct": self.image_tool.toggle_controls_act,
                    "sep0": {"separator": True},
                    "associatedAct": self.slicer_area.associated_coords_act,
                    "sep1": {"separator": True},
                    "snapCursorAct": self.array_slicer.snap_act,
                    "addCursorAct": self.slicer_area.add_cursor_act,
                    "remCursorAct": self.slicer_area.rem_cursor_act,
                    "toggleCursorAct": self.slicer_area.toggle_cursor_act,
                    "cursorMoveMenu": {"title": "Cursor Control", "actions": {}},
                    "cursorColorAct": self.slicer_area.cursor_color_act,
                    "cursorColorCoordAct": self.slicer_area.cursor_colors_by_coord_act,
                    "Rotation Guidelines": {
                        "actions": {
                            **{
                                f"guide{i}": act
                                for i, act in enumerate(guideline_actions)
                            },
                            "sep": {"separator": True},
                            "followGuidelinesAct": guideline_follow_action,
                        },
                    },
                    "sep2": {"separator": True},
                    "colorInvertAct": self.slicer_area.reverse_act,
                    "highContrastAct": self.slicer_area.high_contrast_act,
                    "zeroCenterAct": self.slicer_area.zero_centered_act,
                    "lockLevelsAct": self.slicer_area.lock_levels_act,
                    "robustLevelsAct": self.slicer_area.robust_levels_act,
                    "sep3": {"separator": True},
                    "ktoolAct": self.slicer_area.ktool_act,
                    "meshtoolAct": self.slicer_area.meshtool_act,
                    "sep4": {"separator": True},
                    "Gaussian Filter": {
                        "text": "Gaussian Filter…",
                        "triggered": self._gaussian_filter,
                    },
                    "boxcarFilterAct": {
                        "text": "Boxcar Filter…",
                        "triggered": self._boxcar_filter,
                    },
                    "Normalize": {"text": "Normalize…", "triggered": self._normalize},
                    "resetAct": {
                        "text": "Reset",
                        "triggered": self._reset_filters,
                        "sep_after": True,
                    },
                },
            },
            "windowMenu": {
                "title": "&Window",
                "actions": {
                    "revealInManagerAct": self.image_tool.reveal_in_manager_act,
                },
            },
            "daskMenu": {"menu": self.image_tool._dask_menu},
            "helpMenu": {
                "title": "&Help",
                "actions": {
                    "releaseNotesAct": release_notes_action,
                    "help_sep": {"separator": True},
                    "openDocsAct": open_docs_action,
                    "reportIssueAct": report_issue_action,
                },
            },
        }

        menu_kwargs["viewMenu"]["actions"]["cursorMoveMenu"]["actions"][
            "centerCursorAct"
        ] = self.slicer_area.center_act
        main_display_axis = self.slicer_area.main_image.display_axis
        for i, (text, sequence, axis, amount) in enumerate(
            zip(
                (
                    "Shift Current Cursor Up",
                    "Shift Current Cursor Down",
                    "Shift Current Cursor Right",
                    "Shift Current Cursor Left",
                    "Shift Current Cursor Up × 10",
                    "Shift Current Cursor Down × 10",
                    "Shift Current Cursor Right × 10",
                    "Shift Current Cursor Left × 10",
                ),
                _shortcut_sequences.IMAGETOOL_MOVE_CURSOR,
                (1, 1, 0, 0) * 2,
                (1, -1, 1, -1, 10, -10, 10, -10),
                strict=True,
            )
        ):
            menu_kwargs["viewMenu"]["actions"]["cursorMoveMenu"]["actions"][
                f"ShiftCursorAct{i}"
            ] = {
                "text": text,
                "shortcut": sequence,
                "triggered": lambda *, ax=main_display_axis[axis], d=amount: (
                    self.slicer_area.step_index(ax, d)
                ),
            }
        menu_kwargs["viewMenu"]["actions"]["cursorMoveMenu"]["actions"][
            "centerAllCursorsAct"
        ] = self.slicer_area.center_all_act
        for i, (text, sequence, axis, amount) in enumerate(
            zip(
                (
                    "Shift Cursors Up",
                    "Shift Cursors Down",
                    "Shift Cursors Right",
                    "Shift Cursors Left",
                    "Shift Cursors Up × 10",
                    "Shift Cursors Down × 10",
                    "Shift Cursors Right × 10",
                    "Shift Cursors Left × 10",
                ),
                _shortcut_sequences.IMAGETOOL_MOVE_ALL_CURSORS,
                (1, 1, 0, 0) * 2,
                (1, -1, 1, -1, 10, -10, 10, -10),
                strict=True,
            )
        ):
            menu_kwargs["viewMenu"]["actions"]["cursorMoveMenu"]["actions"][
                f"ShiftAllCursorAct{i}"
            ] = {
                "text": text,
                "shortcut": sequence,
                "triggered": lambda *, ax=main_display_axis[axis], d=amount: (
                    self.slicer_area.step_index_all(ax, d)
                ),
            }
        return menu_kwargs

    def createMenus(self) -> None:
        menu_kwargs = self._generate_menu_kwargs()
        self.add_items(**menu_kwargs)
        self.menu_dict["fileMenu"].setObjectName("itoolFileMenu")
        self.menu_dict["editMenu"].setObjectName("itoolEditMenu")
        self.menu_dict["viewMenu"].setObjectName("itoolViewMenu")
        self.menu_dict["windowMenu"].setObjectName("itoolWindowMenu")
        self.menu_dict["Rotation Guidelines"].setObjectName(
            "itoolRotationGuidelinesMenu"
        )
        self.action_dict["Edit Coordinates"].setObjectName("itoolEditCoordinatesAction")
        typing.cast(
            "QtGui.QAction", self.menu_dict["windowMenu"].menuAction()
        ).setVisible(False)

        # Disable/Enable menus based on context
        self.menu_dict["fileMenu"].aboutToShow.connect(self._file_menu_visibility)
        self.menu_dict["editMenu"].aboutToShow.connect(self._edit_menu_visibility)
        self.menu_dict["viewMenu"].aboutToShow.connect(self._view_menu_visibility)
        self.menu_dict["invertAxisMenu"].setObjectName("itool_invert_axis_menu")
        self.menu_dict["invertAxisMenu"].aboutToShow.connect(
            self._populate_invert_axis_menu
        )
        self._populate_invert_axis_menu()

    @QtCore.Slot()
    def _file_menu_visibility(self) -> None:
        action = self.slicer_area.reload_act
        if managed := self.slicer_area._managed_reload_target():
            manager, target = managed
            has_file = manager._operations.graph.has_reload_file(
                manager._node_for_target(target).uid
            )
            action.setText("&Reload from disk…")
            action.setVisible(has_file)
            action.setEnabled(has_file)
            action.setToolTip("Reread the source files and update this result")
        else:
            action.setText("&Reload Data")
            action.setVisible(True)
            action.setEnabled(True)
            action.setToolTip(
                self.slicer_area._reload_unavailable_reason()
                or "Reload the source data"
            )

        if self.slicer_area._in_manager:
            visible: bool = False
        else:
            from erlab.interactive.imagetool.manager import is_running

            visible = is_running()

        self.slicer_area.compute_act.setEnabled(self.slicer_area.data_loadable)
        self.action_dict["moveToManagerAct"].setVisible(visible)

    @QtCore.Slot()
    def _edit_menu_visibility(self) -> None:
        self.action_dict["kspaceConversionAct"].setEnabled(
            self.slicer_area.displayed_data.kspace._interactive_compatible
        )

    @QtCore.Slot()
    def _view_menu_visibility(self) -> None:
        self.slicer_area.refresh_actions_enabled()
        self.action_dict["resetAct"].setEnabled(self.slicer_area.has_active_filter)
        self._populate_invert_axis_menu()

    @QtCore.Slot()
    def _populate_invert_axis_menu(self) -> None:
        menu = self.menu_dict["invertAxisMenu"]
        menu.clear()
        for i, dim in enumerate(self.slicer_area.data.dims):
            dim_name = str(dim)
            action = QtGui.QAction(dim_name, menu)
            action.setObjectName(f"itool_invert_axis_{i}_action")
            action.setData(dim_name)
            action.setCheckable(True)
            action.setChecked(bool(self.slicer_area.axis_inversions.get(dim_name)))
            action.toggled.connect(
                lambda checked, *, name=dim_name: self.slicer_area.set_axis_inverted(
                    name, checked
                )
            )
            menu.addAction(action)

    def execute_dialog(self, dialog_cls: type[QtWidgets.QDialog]) -> None:
        dialog = dialog_cls(self.slicer_area)
        dialog.setModal(True)
        self.slicer_area.add_tool_window(
            dialog, update_title=False, transfer_to_manager=False
        )

    @QtCore.Slot()
    def _settings(self) -> None:
        self.execute_dialog(erlab.interactive._options.OptionDialog)

    @QtCore.Slot()
    def _rotate(self) -> None:
        self.execute_dialog(erlab.interactive.imagetool.dialogs.RotationDialog)

    @QtCore.Slot()
    def _convert_to_kspace(self) -> None:
        self.execute_dialog(erlab.interactive.imagetool.dialogs.KspaceConversionDialog)

    @QtCore.Slot()
    def _crop(self) -> None:
        self.execute_dialog(erlab.interactive.imagetool.dialogs.CropDialog)

    @QtCore.Slot()
    def _aggregate(self) -> None:
        self.execute_dialog(erlab.interactive.imagetool.dialogs.AggregateDialog)

    @QtCore.Slot()
    def _interpolate(self) -> None:
        self.execute_dialog(erlab.interactive.imagetool.dialogs.InterpolationDialog)

    @QtCore.Slot()
    def _interpolate_uniform(self) -> None:
        self.execute_dialog(
            erlab.interactive.imagetool.dialogs._UniformInterpolationDialog
        )

    @QtCore.Slot()
    def _sort_by(self) -> None:
        self.execute_dialog(erlab.interactive.imagetool.dialogs.SortByDialog)

    @QtCore.Slot()
    def _leading_edge(self) -> None:
        self.execute_dialog(erlab.interactive.imagetool.dialogs.LeadingEdgeDialog)

    @QtCore.Slot()
    def _divide_by_coord(self) -> None:
        self.execute_dialog(erlab.interactive.imagetool.dialogs.DivideByCoordDialog)

    @QtCore.Slot()
    def _coarsen(self) -> None:
        self.execute_dialog(erlab.interactive.imagetool.dialogs.CoarsenDialog)

    @QtCore.Slot()
    def _thin(self) -> None:
        self.execute_dialog(erlab.interactive.imagetool.dialogs.ThinDialog)

    @QtCore.Slot()
    def _squeeze(self) -> None:
        self.execute_dialog(erlab.interactive.imagetool.dialogs.SqueezeDialog)

    @QtCore.Slot()
    def _symmetrize(self) -> None:
        self.execute_dialog(erlab.interactive.imagetool.dialogs.SymmetrizeDialog)

    @QtCore.Slot()
    def _symmetrize_nfold(self) -> None:
        self.execute_dialog(erlab.interactive.imagetool.dialogs.SymmetrizeNfoldDialog)

    @QtCore.Slot()
    def _shift(self) -> None:
        self.execute_dialog(erlab.interactive.imagetool.dialogs.ShiftDialog)

    @QtCore.Slot()
    def _correct_with_edge(self) -> None:
        self.execute_dialog(erlab.interactive.imagetool.dialogs.EdgeCorrectionDialog)

    @QtCore.Slot()
    def _image_derivative(self) -> None:
        self.execute_dialog(erlab.interactive.imagetool.dialogs._ImageDerivativeDialog)

    @QtCore.Slot()
    def _denoise(self) -> None:
        self.execute_dialog(erlab.interactive.imagetool.dialogs._DenoiseDialog)

    @QtCore.Slot()
    def _remove_mesh(self) -> None:
        self.execute_dialog(erlab.interactive.imagetool.dialogs._RemoveMeshDialog)

    @QtCore.Slot()
    def _crop_to_view(self) -> None:
        self.execute_dialog(erlab.interactive.imagetool.dialogs.CropToViewDialog)

    @QtCore.Slot()
    def _select_data(self) -> None:
        self.execute_dialog(erlab.interactive.imagetool.dialogs.SelectionDialog)

    @QtCore.Slot()
    def _gaussian_filter(self) -> None:
        self.execute_dialog(erlab.interactive.imagetool.dialogs.GaussianFilterDialog)

    @QtCore.Slot()
    def _boxcar_filter(self) -> None:
        self.execute_dialog(erlab.interactive.imagetool.dialogs._BoxcarFilterDialog)

    @QtCore.Slot()
    def _normalize(self) -> None:
        self.execute_dialog(erlab.interactive.imagetool.dialogs.NormalizeDialog)

    @QtCore.Slot()
    def _assign_coords(self) -> None:
        self.execute_dialog(erlab.interactive.imagetool.dialogs.AssignCoordsDialog)

    @QtCore.Slot()
    def _assign_attrs(self) -> None:
        self.execute_dialog(erlab.interactive.imagetool.dialogs.AssignAttrsDialog)

    @QtCore.Slot()
    def _rename_dims_coords(self) -> None:
        self.execute_dialog(erlab.interactive.imagetool.dialogs.RenameDimsCoordsDialog)

    @QtCore.Slot()
    def _swap_dims(self) -> None:
        self.execute_dialog(erlab.interactive.imagetool.dialogs.SwapDimsDialog)

    @QtCore.Slot()
    def _reset_filters(self) -> None:
        self.slicer_area._accept_display_filter(None)

    @QtCore.Slot()
    def _copy_cursor_val(self) -> None:
        erlab.interactive.utils.copy_to_clipboard(
            str(
                erlab.utils.misc._convert_to_native(
                    self.slicer_area.array_slicer._values
                )
            )
        )

    @QtCore.Slot()
    def _copy_cursor_idx(self) -> None:
        erlab.interactive.utils.copy_to_clipboard(
            str(
                erlab.utils.misc._convert_to_native(
                    self.slicer_area.array_slicer._indices
                )
            )
        )
