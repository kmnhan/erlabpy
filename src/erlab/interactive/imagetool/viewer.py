"""Provides core functionality of ImageTool.

This module contains :class:`ImageSlicerArea` which handles the core functionality of
ImageTool, including the slicing and plotting of data.

"""

from __future__ import annotations

import collections
import contextlib
import copy
import functools
import logging
import os
import pathlib
import threading
import time
import typing
import uuid
import weakref
from dataclasses import dataclass, replace

import numpy as np
import numpy.typing as npt
import pyqtgraph as pg
import xarray as xr
from qtpy import QtCore, QtGui, QtWidgets

import erlab
from erlab._provenance._checkpoint import (
    FileVersion,
    _guard_file_variables,
    _immutable_values,
    _needs_file_guard,
    _read_versioned_file,
    has_deferred_variables,
    protected_data,
)
from erlab._provenance._files import (
    _capture_loader_file,
    _convert_angles,
    _deserialize_loader_kwargs,
    _extension_loader_identity,
    _LoadFunc,
    _parse_serialized_file_data_selection,
    _register_local_callable_loader,
    _registered_local_callable_loader,
    _resolve_load_func,
    _select_loaded_file_data,
    _serialize_loader_kwargs,
)
from erlab._provenance._graph import (
    DisplayFilter,
    FilterPreview,
    SourceLayout,
    notify_after_commit,
)
from erlab._provenance._model import (
    FileDataSelection,
    FileReplayCall,
    ScriptInput,
    ToolProvenanceOperation,
    ToolProvenanceSpec,
    compose_full_provenance,
    full_data,
    has_file_load_source,
    parse_tool_provenance_operation,
    require_live_source_spec,
)
from erlab._provenance._operations import (
    ChunkOperation,
    ComputeOperation,
    TransposeOperation,
)
from erlab._provenance._trust import provenance_requires_code_trust
from erlab.extensions._api import _registered_script_capability_status
from erlab.interactive import _shortcut_sequences
from erlab.interactive._options.runtime import (
    effective_cursor_colors,
    initialize_plot_defaults,
)
from erlab.interactive.imagetool import _history, _kspace_ui
from erlab.interactive.imagetool._colorlevels import image_display_dtype
from erlab.interactive.imagetool._provenance._execution import (
    can_reload_with_trusted_code,
    can_reload_without_trust,
    file_load_source_status,
    replay_file_provenance,
    replay_script_provenance,
)
from erlab.interactive.imagetool._viewer_dialogs import (
    _AssociatedCoordsDialog,
    _CursorColorCoordDialog,
)

if typing.TYPE_CHECKING:
    import datetime
    from collections.abc import (
        Callable,
        Hashable,
        Iterable,
        Iterator,
        Mapping,
        Sequence,
    )

    import qtawesome

    from erlab._provenance._checkpoint import _BufferMemo
    from erlab.extensions._api import _CapabilityStatus
    from erlab.interactive._options.schema import AppOptions
    from erlab.interactive.imagetool.plot_items import (
        ItoolGraphicsLayoutWidget,
        ItoolImageItem,
        ItoolPlotItem,
    )
else:
    import lazy_loader as _lazy

    qtawesome = _lazy.load("qtawesome")

from erlab.interactive.imagetool.viewer_linking import (
    LinkSyncResult,
    SlicerLinkProxy,
    _sync_splitters,
    link_slicer,
    record_history,
    suppress_history,
)
from erlab.interactive.imagetool.viewer_state import (
    ColorMapState,
    ImageSlicerState,
    PlotItemState,
    _ColorMapSettings,
    _prepare_input_data,
    _PreparedInputData,
    _processed_ndim,
)

logger = logging.getLogger(__name__)


def _workspace_write_in_progress(value: xr.DataArray | xr.Dataset) -> bool:
    """Return whether a source workspace is waiting to write or is writing."""
    from erlab.interactive.imagetool.manager._workspace import _arrays

    return _arrays.workspace_write_in_progress(value)


def _repeatable_xarray_resource_closer(
    value: xr.DataArray | xr.Dataset | xr.DataTree,
) -> typing.Callable[[], None] | None:
    """Return the backend closer without xarray's one-shot wrapper."""
    closer = getattr(value, "_close", None)
    seen_owners: set[int] = set()
    while callable(closer):
        owner = getattr(closer, "__self__", None)
        if not isinstance(owner, xr.DataArray | xr.Dataset | xr.DataTree):
            break
        if id(owner) in seen_owners:
            return None
        seen_owners.add(id(owner))
        owner_closer = getattr(owner, "_close", None)
        if not callable(owner_closer):
            break
        closer = owner_closer
    return closer if callable(closer) else None


@dataclass(frozen=True)
class _FileInput:
    """Identity of the source data received from a versioned loader."""

    backing: FileVersion
    call: FileReplayCall | None


@dataclass
class _PendingDisplay:
    signals: dict[typing.Any, tuple[object, ...]]
    clear_plots: bool = False
    keep_history: bool = False


def _single_input(data, parent: QtWidgets.QWidget) -> _PreparedInputData:
    prepared = _prepare_input_data(data, parent)
    if prepared is None:
        raise ValueError("Opening high-dimensional data was canceled.")
    if len(prepared) != 1:
        raise ValueError(
            "This object cannot be opened in a single window. Use the manager instead."
        )
    return prepared[0]


def _input_loader(load_func: _LoadFunc | None) -> _LoadFunc | None:
    """Keep a loader name or a local callable with the selected array."""
    if load_func is None:
        return None
    func, kwargs, selection = load_func
    if not isinstance(selection, FileDataSelection):
        raise TypeError("load_func selection must be a FileDataSelection")
    owner = getattr(func, "__self__", None)
    if isinstance(owner, erlab.io.dataloader.LoaderBase) and not all(
        isinstance(value, str) and value
        for value in _extension_loader_identity(func)[:3]
    ):
        func = owner.name
    elif callable(func):
        _register_local_callable_loader(func)
    return func, kwargs, selection


def _angle_coords(data: xr.DataArray, rad2deg: bool | Iterable[str]) -> tuple[str, ...]:
    """Resolve the requested angle conversion against the selected scan once."""
    if not rad2deg:
        return ()
    if isinstance(rad2deg, str):
        return (rad2deg,)
    if isinstance(rad2deg, collections.abc.Iterable):
        return tuple(rad2deg)
    return tuple(
        d for d in ("phi", "theta", "beta", "alpha", "chi", "xi") if d in data.dims
    )


def _display_source(
    data: xr.DataArray, *, auto_compute: bool, radian_coords: tuple[str, ...] = ()
) -> xr.DataArray:
    dtype = image_display_dtype(data.dtype)
    if data.dtype != dtype:
        data = data.astype(dtype)
    data = _convert_angles(data, radian_coords)
    if (
        auto_compute
        and data.chunks is not None
        and data.nbytes * 1e-6
        < erlab.interactive.options.model.io.dask.compute_threshold
    ):
        return data.compute()
    return data


def _manager_command(command):
    """Run a viewer command after delivery of the previous graph change."""

    @functools.wraps(command)
    def request(self, *args, **kwargs):
        manager = self._manager_instance if self._in_manager else None
        if manager is None:
            return command(self, *args, **kwargs)
        current = manager._operations

        def run():
            if (
                manager._operations is not current
                or not erlab.interactive.utils.qt_is_valid(self)
            ):
                raise RuntimeError("The destination closed before the edit")
            return command(self, *args, **kwargs)

        return current.graph.dispatch(run)

    return request


class ImageSlicerArea(QtWidgets.QWidget):
    """An interactive tool based on :mod:`pyqtgraph` for exploring 3D data.

    Parameters
    ----------
    parent
        Parent widget.
    data : DataArray or array-like
        Data to display. The data must have 2 to 4 dimensions.
    cmap
        Default colormap of the data.
    gamma : float, optional
        Default power law normalization of the colormap.
    high_contrast
        If `True`, the colormap is displayed in high contrast mode. This changes the
        behavior of the exponent scaling of the colormap. See
        :mod:`erlab.plotting.colors` for a detailed explanation of the difference.
    zero_centered
        If `True`, the normalization is applied symmetrically from the midpoint of the
        colormap.
    vmin
        Minimum value of the colormap.
    vmax
        Maximum value of the colormap.
    rad2deg
        If `True` and `data` is not `None`, converts some known angle coordinates to
        degrees. If an iterable of strings is given, only the coordinates that
        correspond to the given strings are converted.
    levels_robust
        Use the 2nd and 98th percentiles for automatic color limits while levels are
        unlocked.

        .. versionadded:: 3.30.0

    transpose
        If `True`, the main image is transposed before being displayed.
    bench
        Prints the fps on Ctrl + drag for debugging purposes.
    state
        Initial state containing the settings and cursor position.
    file_path
        Path to the file from which the data was loaded. If given, the file path is used
        to set the window title and when reloading the data. To successfully reload the
        data, ``load_func`` must also be provided.
    load_func
        3-tuple containing the function, a dictionary of keyword arguments, and the
        selection of the data variable used when loading the data. The function is
        called when reloading the data. If using a data loader plugin, the function may
        be given as a string representing the loader name.

    Signals
    -------
    sigDataChanged()

    sigCurrentCursorChanged(index)

    sigViewOptionChanged()

    sigHistoryChanged()

    sigWriteHistory()

    sigCursorColorsChanged()

    sigDataEdited()
        Signal to track when the data has been modified by user actions.
    sigSourceDataReplaced()
        Signal emitted when the underlying source data is replaced or otherwise
        changed at the source level, such as file open, reload, manager-driven
        replacement, accepted filters, or in-place console edits.
    sigPointValueChanged(value)
        Signal emitted when the point value at the current cursor has been computed.
        Only emitted for dask-backed data.
    sigCursorCountChanged(n_cursors)
        Inherited from :class:`erlab.interactive.slicer.ArraySlicer`.
    sigIndexChanged(cursor, axes)
        Inherited from :class:`erlab.interactive.slicer.ArraySlicer`.
    sigBinChanged(cursor, axes)
        Inherited from :class:`erlab.interactive.slicer.ArraySlicer`.
    sigShapeChanged()
        Inherited from :class:`erlab.interactive.slicer.ArraySlicer`.
    sigTwinChanged()
        Inherited from :class:`erlab.interactive.slicer.ArraySlicer`.

    """

    _HISTORY_GROUP_IDLE_TIMEOUT_MS = 300

    @property
    def provenance_spec(
        self,
    ) -> ToolProvenanceSpec | None:
        """Canonical replay provenance for the current ImageTool data."""
        return typing.cast(
            "ToolProvenanceSpec | None",
            getattr(self.window(), "provenance_spec", None),
        )

    @property
    def COLORS(self) -> tuple[QtGui.QColor, ...]:
        r""":class:`PySide6.QtGui.QColor`\ s for multiple cursors."""
        return tuple(
            QtGui.QColor(c)
            for c in effective_cursor_colors(self._options_model.colors.cursors)
        )

    TWIN_COLORS: tuple[QtGui.QColor, ...] = (
        pg.mkColor("#ffa500"),
        pg.mkColor("#008080"),
        pg.mkColor("#8a2be2"),
        pg.mkColor("#ff69b4"),
        pg.mkColor("#bfff00"),
    )  #: :class:`PySide6.QtGui.QColor`\ s for twin plots.

    HORIZ_PAD: int = 45  #: Reserved space for the x axes in each plot.
    VERT_PAD: int = 30  #: Reserved space for the y axes in each plot.
    TICK_FONT_SIZE: float = 11.0  #: Font size of axis ticks in points.

    sigDataChanged = QtCore.Signal()  #: :meta private:
    sigCurrentCursorChanged = QtCore.Signal(int)  #: :meta private:
    sigViewOptionChanged = QtCore.Signal()  #: :meta private:
    sigHistoryChanged = QtCore.Signal()  #: :meta private:
    sigWriteHistory = QtCore.Signal()  #: :meta private:
    sigCursorColorsChanged = QtCore.Signal()  #: :meta private:
    sigDataEdited = QtCore.Signal()  #: :meta private:
    sigDataBackingChanged = QtCore.Signal()  #: :meta private:
    sigSourceDataChanged = QtCore.Signal()  #: :meta private:
    _file_input: _FileInput | None

    sigSourceDataReplaced = QtCore.Signal(object)  #: :meta private:
    sigDisplayedLayoutChanged = QtCore.Signal()  #: :meta private:
    sigDisplayedProvenanceChanged = QtCore.Signal()  #: :meta private:
    sigPointValueChanged = QtCore.Signal(float)  #: :meta private:

    @property
    def sigCursorCountChanged(self) -> QtCore.SignalInstance:
        """:meta private:"""  # noqa: D400
        return self.array_slicer.sigCursorCountChanged

    @property
    def sigIndexChanged(self) -> QtCore.SignalInstance:
        """:meta private:"""  # noqa: D400
        return self.array_slicer.sigIndexChanged

    @property
    def sigBinChanged(self) -> QtCore.SignalInstance:
        """:meta private:"""  # noqa: D400
        return self.array_slicer.sigBinChanged

    @property
    def sigShapeChanged(self) -> QtCore.SignalInstance:
        """:meta private:"""  # noqa: D400
        return self.array_slicer.sigShapeChanged

    @property
    def sigTwinChanged(self) -> QtCore.SignalInstance:
        """:meta private:"""  # noqa: D400
        return self.array_slicer.sigTwinChanged

    def __init__(
        self,
        parent: QtWidgets.QWidget,
        data: xr.DataArray | npt.NDArray,
        cmap: str | pg.ColorMap | None = None,
        gamma: float | None = None,
        high_contrast: bool = False,
        zero_centered: bool = False,
        vmin: float | None = None,
        vmax: float | None = None,
        rad2deg: bool | Iterable[str] = False,
        *,
        levels_robust: bool = False,
        transpose: bool = False,
        bench: bool = False,
        state: ImageSlicerState | None = None,
        file_path: str | os.PathLike | None = None,
        load_func: _LoadFunc | None = None,
        preparation_operations: collections.abc.Sequence[ToolProvenanceOperation] = (),
        auto_compute: bool = True,
        image_cls=None,
        plotdata_cls=None,
        options_model: AppOptions | None = None,
        _in_manager: bool = False,
        _defer_initial_update: bool = True,
        _defer_state_refresh: bool = False,
        _defer_secondary_plots: bool = False,
        _workspace_load_profiler: typing.Any = None,
        _file_backing: FileVersion | None = None,
        _file_call: FileReplayCall | None = None,
    ) -> None:
        super().__init__(parent)
        initialize_plot_defaults()
        self._options_model = options_model or erlab.interactive.options.model
        self.qapp = typing.cast(
            "QtWidgets.QApplication", QtWidgets.QApplication.instance()
        )
        from erlab.interactive.imagetool.plot_items import ItoolColorBar

        # Handle default values
        opts = self._options_model
        if cmap is None:
            cmap = opts.colors.cmap.name
            if opts.colors.cmap.reverse:
                cmap = f"{cmap}_r"
        if gamma is None:
            gamma = opts.colors.cmap.gamma

        self.initialize_actions()

        self._in_manager: bool = _in_manager  #: Internal flag for tools inside manager
        # Visible results can render before the controls connect. Hidden windows
        # defer this work until the Manager needs a preview or shows the window.
        self._update_delayed = _in_manager and _defer_initial_update
        self._defer_dask_point_value_readout: bool = False
        self._workspace_dask_refresh_scheduled = False
        self._workspace_pending_dask_refresh: (
            tuple[int | tuple[int, ...], tuple[int, ...] | None] | None
        ) = None
        self._data_resource_closer: typing.Callable[[], None] | None = None
        self._defer_state_refresh = _defer_state_refresh
        self._defer_secondary_plots = _defer_secondary_plots
        self._secondary_plots_materialized = False
        self._secondary_plot_materialization_duration = 0.0
        self._plot_widgets_constructed = 0
        self._pending_plotitem_states: list[PlotItemState] | None = None
        self._pending_splitter_sizes: list[list[int]] | None = None
        self._pending_splitter_restore_queued = False
        # Requested relative weights, independent of Qt's constrained pixel sizes.
        self._splitter_layout: list[list[int]] | None = None
        self._splitter_handles: dict[QtWidgets.QSplitterHandle, int] = {}
        self._splitter_move_active = False
        self._splitter_move_indices: tuple[int, ...] = ()
        self._splitter_move_start_sizes: list[list[int]] | None = None
        self._splitter_move_generation = 0
        self._deferred_show_restore_queued = False
        self._axes_signals_connected = False
        self._axes_signal_connected_indices: set[int] = set()
        self._workspace_load_profiler = _workspace_load_profiler
        self._stored_code_authorizer: (
            Callable[[tuple[typing.Any, ...]], object | None] | None
        ) = None

        self._linking_proxy: SlicerLinkProxy | None = None

        self.bench: bool = bench

        # Stores ktool, dtool, goldtool, etc.
        self._associated_tools: dict[str, QtWidgets.QWidget] = {}
        self._assoc_tools_lock = threading.RLock()

        # Current plot filter. Accepted filters are represented by the operation below.
        self._applied_func: Callable[[xr.DataArray], xr.DataArray] | None = None
        self._applied_filter: DisplayFilter | None = None
        self._applied_filter_data: xr.DataArray | None = None
        self._filter_preview: FilterPreview | None = None
        self._recorded_filter: DisplayFilter | None = None
        self._accepted_filter_data: xr.DataArray | None = None
        self._accepted_filter_revision = 0
        self._source_reload_in_progress = False
        # `_data` is the public/source array, while `ArraySlicer._obj` is the internal
        # validated view used for slicing. The two share values by default and detach
        # only when a write needs isolation.

        # If the following flag is True, `self._data` shares memory with
        # `self._rendered_data`. It turns False when user actions such as a call to
        # `self.apply_func` cause the data to detach.
        self._obj_shares_data_values: bool = False

        self._pending_display: _PendingDisplay | None = None

        # Queues to handle undo and redo
        self._prev_states: collections.deque[_history.HistoryEntry] = collections.deque(
            maxlen=1000
        )
        self._next_states: collections.deque[_history.HistoryEntry] = collections.deque(
            maxlen=1000
        )
        self._pending_history_entry: _history.HistoryEntry | None = None
        self._pending_history_committed = False
        self._link_sync_suppressed = 0
        self._history_group_active = False
        self._history_group_timer = QtCore.QTimer(self)
        self._history_group_timer.setSingleShot(True)
        self._history_group_timer.timeout.connect(self.end_history_group)

        # Flag to prevent writing history when restoring state, must be set to True
        # after initialization is complete
        self._write_history = False

        layout = QtWidgets.QHBoxLayout()
        self.setLayout(layout)

        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        self._splitters: tuple[QtWidgets.QSplitter, ...] = (
            QtWidgets.QSplitter(QtCore.Qt.Orientation.Vertical),
            QtWidgets.QSplitter(QtCore.Qt.Orientation.Horizontal),
            QtWidgets.QSplitter(QtCore.Qt.Orientation.Vertical),
            QtWidgets.QSplitter(QtCore.Qt.Orientation.Vertical),
            QtWidgets.QSplitter(QtCore.Qt.Orientation.Horizontal),
            QtWidgets.QSplitter(QtCore.Qt.Orientation.Vertical),
            QtWidgets.QSplitter(QtCore.Qt.Orientation.Horizontal),
        )
        plot_background = pg.getConfigOption("background")
        splitter_color = (
            "transparent"
            if plot_background is None
            else pg.mkColor(plot_background).name(QtGui.QColor.NameFormat.HexArgb)
        )
        for s in self._splitters:
            s.setHandleWidth(4)
            s.setStyleSheet(f"QSplitter::handle{{background: {splitter_color};}}")

        layout.addWidget(self._splitters[0])
        for i, j in ((0, 1), (1, 2), (1, 3), (0, 4), (4, 5), (4, 6)):
            self._splitters[i].addWidget(self._splitters[j])
        _sync_splitters(self._splitters[1], self._splitters[4])

        self.cursor_colors: list[QtGui.QColor] = [self.COLORS[0]]

        self._colorbar = ItoolColorBar(self)
        self._colorbar.setVisible(False)
        layout.addWidget(self._colorbar)

        cmap_reversed: bool = False
        if isinstance(cmap, str):  # pragma: no branch
            cmap = cmap.strip().strip("'").strip('"')
            if cmap.endswith("_r"):
                cmap = cmap.removesuffix("_r")
                cmap_reversed = True
            if cmap.startswith("cet_CET"):
                cmap = cmap.removeprefix("cet_")
        self._color_settings = _ColorMapSettings(
            cmap=cmap,
            gamma=gamma,
            reverse=cmap_reversed,
            high_contrast=high_contrast,
            zero_centered=zero_centered,
        )
        self._colorbar.cb._span.sigRegionChanged.connect(
            self._sync_color_settings_levels
        )
        self.levels_robust = levels_robust

        self.manual_limits: dict[str, list[float]] = {}
        # Dictionary of current axes limits for each data dimension to ensure all plots
        # show the same range for a given dimension. The keys are the dimension names.
        self.axis_inversions: dict[str, bool] = {}
        # Dictionary of inverted view state for each plotted data dimension.

        self._plot_item_kw = {"image_cls": image_cls, "plotdata_cls": plotdata_cls}
        self._plots: list[ItoolGraphicsLayoutWidget | None] = [None] * 8
        self._build_axes_widget(0)
        if not self._defer_secondary_plots:
            self._ensure_secondary_plots()

        self._file_path: pathlib.Path | None = None
        self._load_func: _LoadFunc | None = None
        self._load_preparation_operations: tuple[ToolProvenanceOperation, ...] = ()
        self._source_input_dtype: np.dtype[typing.Any] | None = None
        self.current_cursor: int = 0
        self._data: xr.DataArray
        self._array_slicer: erlab.interactive.imagetool.slicer.ArraySlicer

        self._install_data(
            data,
            rad2deg=rad2deg,
            _file_backing=_file_backing,
            _file_call=_file_call,
            file_path=file_path,
            load_func=load_func,
            preparation_operations=preparation_operations,
            auto_compute=auto_compute,
        )
        self.sigShapeChanged.connect(self.sigDisplayedLayoutChanged.emit)

        if self.bench:
            print("\n")

        self.high_contrast_act.setChecked(high_contrast)
        self.reverse_act.setChecked(cmap_reversed)
        self.zero_centered_act.setChecked(zero_centered)

        if vmin is not None or vmax is not None:
            if vmin is None:
                vmin = self.array_slicer.nanmin
            if vmax is None:
                vmax = self.array_slicer.nanmax
            self.set_colormap(levels_locked=True, levels=(vmin, vmax))

        try:
            if state is not None:
                self.state = state

            if transpose:
                self.transpose_main_image()
        finally:
            if state is not None:
                self._workspace_load_profiler = None

    @property
    def _associated_tools_list(self) -> list[QtWidgets.QWidget]:
        with self._assoc_tools_lock:
            return list(self._associated_tools.values())

    @staticmethod
    def _axes_widget_kwargs(index: int) -> dict[str, typing.Any]:
        specs: tuple[dict[str, typing.Any], ...] = (
            {
                "display_axis": (0, 1),
                "axis_enabled": (1, 0, 0, 1),
                "image": True,
            },
            {"display_axis": (0,), "axis_enabled": (1, 1, 0, 0)},
            {
                "display_axis": (1,),
                "axis_enabled": (0, 0, 1, 1),
                "is_vertical": True,
            },
            {"display_axis": (2,), "axis_enabled": (0, 1, 1, 0)},
            {
                "image": True,
                "display_axis": (0, 2),
                "axis_enabled": (1, 0, 0, 0),
            },
            {
                "display_axis": (2, 1),
                "axis_enabled": (0, 0, 0, 1),
                "image": True,
            },
            {"display_axis": (3,), "axis_enabled": (0, 1, 1, 0)},
            {
                "display_axis": (3, 2),
                "axis_enabled": (0, 1, 1, 0),
                "image": True,
            },
        )
        return specs[index].copy()

    def _slice_axes_indices(self) -> tuple[int, ...]:
        match self._rendered_data.ndim:
            case 2:
                return ()
            case 3:
                return (4, 5)
            case 4:
                return (4, 5, 7)
            case _:
                raise ValueError("Data must have 2 to 4 dimensions")

    def _profile_axes_indices(self) -> tuple[int, ...]:
        match self._rendered_data.ndim:
            case 2:
                return (1, 2)
            case 3:
                return (1, 2, 3)
            case 4:
                return (1, 2, 3, 6)
            case _:
                raise ValueError("Data must have 2 to 4 dimensions")

    def _image_axes_indices(self) -> tuple[int, ...]:
        return (0, *self._slice_axes_indices())

    def _axes_indices(self) -> tuple[int, ...]:
        return (*self._image_axes_indices(), *self._profile_axes_indices())

    @staticmethod
    def _secondary_plot_construction_order() -> tuple[int, ...]:
        return (1, 4, 6, 3, 7, 5, 2)

    def _axes_index_valid(self, index: int) -> bool:
        return not hasattr(self, "_data") or index in self._axes_indices()

    def _add_axes_widget_to_splitter(
        self, index: int, widget: ItoolGraphicsLayoutWidget
    ) -> None:
        if index in (1, 4):
            self._splitters[2].addWidget(widget)
        elif index in (6, 3, 7):
            self._splitters[3].addWidget(widget)
        elif index == 0:
            self._splitters[5].addWidget(widget)
        elif index in (5, 2):
            self._splitters[6].addWidget(widget)
        else:
            raise IndexError(f"Invalid ImageTool axes index {index}")

    def _pending_plotitem_state(self, index: int) -> PlotItemState | None:
        if self._pending_plotitem_states is None:
            return None
        try:
            state_index = self._axes_indices().index(index)
        except ValueError:
            return None
        if state_index >= len(self._pending_plotitem_states):
            return None
        return self._pending_plotitem_states[state_index]

    def _apply_pending_plotitem_state(self, index: int, plot: ItoolPlotItem) -> None:
        plotitem_state = self._pending_plotitem_state(index)
        if plotitem_state is not None:
            plot._serializable_state = plotitem_state

    def _apply_pending_plotitem_states_to_materialized_axes(self) -> None:
        for index, ax in zip(
            self._axes_indices(), self._materialized_axes(), strict=False
        ):
            self._apply_pending_plotitem_state(index, ax)
        if self._secondary_plots_materialized:
            self._pending_plotitem_states = None

    def _sync_materialized_plot(self, index: int, plot: ItoolPlotItem) -> None:
        if not hasattr(self, "_array_slicer") or not self._axes_index_valid(index):
            return
        while len(plot.slicer_data_items) < self.n_cursors:
            plot.add_cursor(update=False)
        while len(plot.slicer_data_items) > self.n_cursors:
            plot.remove_cursor(len(plot.slicer_data_items) - 1)
        self._apply_pending_plotitem_state(index, plot)
        plot.set_cursor_colors(self.cursor_colors)
        plot.set_active_cursor(self.current_cursor)
        plot.set_cursor_visible(self.toggle_cursor_act.isChecked())
        plot.refresh_labels()
        plot.update_manual_range()
        plot.update_axis_inversions()

    def _connect_plot_signals(self, index: int, plot: ItoolPlotItem) -> None:
        if index in self._axes_signal_connected_indices:
            return
        plot.connect_signals()
        self._axes_signal_connected_indices.add(index)

    def _build_axes_widget(self, index: int) -> ItoolGraphicsLayoutWidget:
        plot = self._plots[index]
        if plot is None:
            from erlab.interactive.imagetool.plot_items import ItoolGraphicsLayoutWidget

            plot_kwargs = self._axes_widget_kwargs(index)
            plot_kwargs.update(self._plot_item_kw)
            plot = ItoolGraphicsLayoutWidget(self, **plot_kwargs)
            self._plots[index] = plot
            self._plot_widgets_constructed += 1
            self._add_axes_widget_to_splitter(index, plot)
        valid_index = self._axes_index_valid(index)
        self._sync_materialized_plot(index, plot.plotItem)
        if self._axes_signals_connected and valid_index:
            self._connect_plot_signals(index, plot.plotItem)
        if not valid_index:
            plot.setVisible(False)
            plot.plotItem.setVisible(False)
        if self._in_manager:
            plot.plotItem.ensure_manager_figure_actions()
        return plot

    def _ensure_secondary_plots(self) -> None:
        if self._secondary_plots_materialized:
            return
        start = time.perf_counter()
        self._secondary_plots_materialized = True
        try:
            with (
                self.history_suppressed(),
                self.link_sync_suppressed(),
                self._workspace_load_stage("imagetool secondary plot materialize"),
            ):
                # Restore the historical splitter topology; adjust_layout hides
                # inactive axes after their placeholder widgets exist.
                for index in self._secondary_plot_construction_order():
                    self._build_axes_widget(index)
                self._install_splitter_handle_event_filters()
                if hasattr(self, "_array_slicer"):
                    cached_cursor_colors = [
                        QtGui.QColor(color) for color in self.cursor_colors
                    ]
                    cached_levels: tuple[float, float] | None = None
                    if self.levels_locked:
                        cached_levels = copy.deepcopy(self.levels)
                    self.adjust_layout()
                    self._apply_pending_plotitem_states_to_materialized_axes()
                    if self._pending_splitter_sizes is not None:
                        self._queue_pending_splitter_restore()
                    self.refresh_all(only_plots=True)
                    self.set_colormap(**self.colormap_properties, update=False)
                    self.lock_levels(self.levels_locked)
                    if cached_levels is not None:
                        self.levels = cached_levels
                    self.cursor_colors = cached_cursor_colors
                    for ax in self._materialized_axes():
                        ax.set_cursor_colors(self.cursor_colors)
                    self.sigCursorColorsChanged.emit()
        except Exception:
            self._secondary_plots_materialized = False
            raise
        finally:
            self._secondary_plot_materialization_duration += time.perf_counter() - start

    def _plot_widget_for_index(self, index: int) -> ItoolGraphicsLayoutWidget:
        if not 0 <= index < len(self._plots):
            raise IndexError(f"Invalid ImageTool axes index {index}")
        if index != 0:
            self._ensure_secondary_plots()
        plot = self._plots[index]
        if plot is None:
            plot = self._build_axes_widget(index)
        return plot

    def _materialized_axes_for_indices(
        self, indices: tuple[int, ...]
    ) -> tuple[ItoolPlotItem, ...]:
        return tuple(
            plot.plotItem
            for index in indices
            if (plot := self._plots[index]) is not None
        )

    def _materialized_slices(self) -> tuple[ItoolPlotItem, ...]:
        return self._materialized_axes_for_indices(self._slice_axes_indices())

    def _materialized_profiles(self) -> tuple[ItoolPlotItem, ...]:
        return self._materialized_axes_for_indices(self._profile_axes_indices())

    def _materialized_images(self) -> tuple[ItoolPlotItem, ...]:
        return self._materialized_axes_for_indices(self._image_axes_indices())

    def _materialized_axes(self) -> tuple[ItoolPlotItem, ...]:
        return self._materialized_axes_for_indices(self._axes_indices())

    def _materialized_imageitems(self) -> tuple[ItoolImageItem, ...]:
        return tuple(
            im for ax in self._materialized_images() for im in ax.slicer_data_items
        )

    @property
    def parent_title(self) -> str:
        window = self.window()
        if isinstance(window, QtWidgets.QWidget):  # pragma: no branch
            return window.windowTitle()
        return ""

    @property
    def display_name(self) -> str:
        """Generate a display name for the slicer.

        Depending on the source of the data and the 'name' attribute of the underlying
        DataArray, the display name is generated differently.

        If nothing can be inferred, an empty string is returned.
        """
        name: str | None = typing.cast("str | None", self._data.name)
        info: str | None = None
        if self._file_path is not None:
            info = self._file_path.stem
        if self.watched_data_name is not None:
            info = self.watched_data_name

        if name is not None and name.strip() == "":
            # Name contains only whitespace
            name = None

        if name is None:
            disp_name = "" if info is None else info
        elif info is None or name == info:
            disp_name = f"{name}"
        else:
            disp_name = f"{name} ({info})"

        return disp_name

    @property
    def colormap_properties(self) -> ColorMapState:
        if self.levels_locked:
            self._sync_color_settings_levels()
        return self._color_settings.to_state(include_levels=self.levels_locked)

    @QtCore.Slot()
    def _sync_color_settings_levels(self) -> None:
        self._color_settings = self._color_settings.updated({"levels": self.levels})

    @property
    def controls_visible(self) -> bool:
        window = self.window()
        if hasattr(window, "controls_visible"):
            return bool(typing.cast("typing.Any", window).controls_visible)
        return True

    @property
    def state(self) -> ImageSlicerState:
        return self._slicer_state(include_filter=True)

    @state.setter
    def state(self, state: ImageSlicerState) -> None:
        self._set_state(state)

    def _slicer_state(self, *, include_filter: bool) -> ImageSlicerState:
        load_func = self._load_func
        if load_func is not None:
            fn = load_func[0]
            func_name = _register_local_callable_loader(fn) if callable(fn) else fn
            if func_name is None:
                load_func = None
            else:
                selection = load_func[2].model_dump(mode="json")
                load_func = (
                    func_name,
                    _serialize_loader_kwargs(load_func[1]),
                    selection,
                )
        state: ImageSlicerState = {
            "color": self.colormap_properties,
            "slice": self.array_slicer.state,
            "current_cursor": int(self.current_cursor),
            "manual_limits": copy.deepcopy(self.manual_limits),
            "axis_inversions": copy.deepcopy(self.axis_inversions),
            "splitter_sizes": self.splitter_sizes,
            "file_path": str(self._file_path) if self._file_path is not None else None,
            "load_func": load_func,
            "cursor_colors": [c.name() for c in self.cursor_colors],
            "controls_visible": self.controls_visible,
            "plotitem_states": [p._serializable_state for p in self.axes],
        }
        if include_filter and (view := self._recorded_filter) is not None:
            state["filter_operation"] = view.operation.model_dump(mode="json")
            state["filter_input_dims"] = TransposeOperation(
                dims=view.input_dims
            ).model_dump(mode="json")["dims"]
        return state

    def _set_state(
        self,
        state: ImageSlicerState,
        *,
        filter_checkpoint: tuple[DisplayFilter, xr.DataArray] | None = None,
    ) -> None:
        with self.history_suppressed(), self.link_sync_suppressed():
            self._restore_state(state, filter_checkpoint=filter_checkpoint)

    @contextlib.contextmanager
    def _workspace_load_stage(self, name: str) -> Iterator[None]:
        stage = getattr(self._workspace_load_profiler, "stage", None)
        if callable(stage):
            with stage(name):
                yield
        else:
            yield

    def _state_refresh_deferred(self) -> bool:
        return self._defer_state_refresh and self._update_delayed

    def _restore_state(
        self,
        state: ImageSlicerState,
        *,
        emit_filter_edited: bool = False,
        filter_checkpoint: tuple[DisplayFilter, xr.DataArray] | None = None,
    ) -> None:
        previous_dims = self._rendered_data.dims
        logger.debug("Restoring state...")
        with self._workspace_load_stage("imagetool state restore: layout"):
            window = self.window()
            if hasattr(window, "_set_controls_visible"):
                typing.cast("typing.Any", window)._set_controls_visible(
                    bool(state.get("controls_visible", True))
                )

            if "splitter_sizes" in state:
                self.splitter_sizes = state["splitter_sizes"]

            plotitem_states = state.get("plotitem_states", None)
            if plotitem_states is not None:  # pragma: no branch
                if len(plotitem_states) != len(self._axes_indices()):
                    raise ValueError(
                        "Saved ImageTool plot state does not match current layout"
                    )
                self._pending_plotitem_states = list(plotitem_states)
                self._apply_pending_plotitem_states_to_materialized_axes()
            logger.debug("Restored plotitem states")

        with self._workspace_load_stage("imagetool state restore: cursors"):
            # During rollback the accepted curves and images are still on screen.
            if self._pending_display is None or self.n_cursors != len(
                state["cursor_colors"]
            ):
                self.make_cursors(state["cursor_colors"], update=False)
            self.sigCursorCountChanged.emit(self.n_cursors)
            self.sigCursorColorsChanged.emit()
            logger.debug("Restored cursor number and colors")

            self.set_current_cursor(state["current_cursor"], update=False)
            logger.debug("Restored current cursor")

            self.array_slicer.state = state["slice"]
            self.sigBinChanged.emit(
                self.current_cursor, tuple(range(self._rendered_data.ndim))
            )
            for ax in self._materialized_axes():
                if ax.is_image:
                    ax.sync_guidelines_to_active_cursor()
            logger.debug("Restored array slicer state")

        with self._workspace_load_stage("imagetool state restore: axes"):
            self.set_manual_limits(state.get("manual_limits", {}))
            logger.debug("Restored manual limits")

            axis_inversions = state.get("axis_inversions", None)
            if axis_inversions is None:
                self._ensure_secondary_plots()
                axis_inversions = self._axis_inversions_from_plotitem_states(
                    plotitem_states
                )
            self.axis_inversions = self._normalized_axis_inversions(axis_inversions)
            self.apply_axis_inversions()
            logger.debug("Restored axis inversions")

        with self._workspace_load_stage("imagetool state restore: source"):
            file_path = state.get("file_path", None)
            if file_path is not None:
                self._file_path = pathlib.Path(file_path)

            self._restore_serialized_load_func(state.get("load_func"))

            if file_path is not None and not self._state_refresh_deferred():
                self._emit_change(self.sigDataChanged)
            logger.debug("Restored file path")

        with self._workspace_load_stage("imagetool state restore: filter"):
            if filter_checkpoint is not None:
                view, data = filter_checkpoint
                self._apply_filter_result(
                    self._normalize_filter_result_for_dims(
                        data, tuple(self._rendered_data.dims)
                    ),
                    view.apply,
                    update=False,
                    view=view,
                    accept=True,
                )
            else:
                self._restore_filter_operation_from_state(
                    state.get("filter_operation"),
                    input_dims=state.get("filter_input_dims"),
                    emit_edited=emit_filter_edited,
                )
            logger.debug("Restored filter operation")

        with self._workspace_load_stage("imagetool state restore: color"):
            try:
                self.set_colormap(
                    **{"levels_robust": False, **state.get("color", {})}, update=False
                )
            except Exception:
                erlab.utils.misc.emit_user_level_warning(
                    "Failed to restore colormap settings, skipping"
                )
            logger.debug("Restored colormap settings")

        if self._state_refresh_deferred():
            logger.debug("Deferred refresh after state restoration")
        else:
            with self._workspace_load_stage("imagetool state refresh"):
                self.refresh_all()
            logger.debug("Refreshed after state restoration")

        with self._workspace_load_stage("imagetool state restore: cursor colors"):
            self.cursor_colors = [pg.mkColor(c) for c in state["cursor_colors"]]
            for ax in self._materialized_axes():
                ax.set_cursor_colors(self.cursor_colors)
            self.sigCursorColorsChanged.emit()
            logger.debug("Reapplied saved cursor colors")

        if self._rendered_data.dims != previous_dims:
            # State restoration preserves ROIs and guidelines from the history entry.
            # Publish the layout without triggering the plot reset in sigShapeChanged.
            self._emit_change(self.sigDisplayedLayoutChanged)

    def _restore_serialized_load_func(
        self,
        load_func: typing.Any,
    ) -> bool:
        """Restore one saved loader reference."""
        self._load_func = None
        if not isinstance(load_func, list | tuple) or len(load_func) != 3:
            return False
        target, serialized_kwargs, selection_payload = load_func
        try:
            selection = _parse_serialized_file_data_selection(selection_payload)
            restored_kwargs = _deserialize_loader_kwargs(serialized_kwargs)
        except Exception:
            return False

        if isinstance(target, str) and target in erlab.io.loaders:
            self._load_func = (target, restored_kwargs, selection)
            return True
        if isinstance(target, str):
            func = _registered_local_callable_loader(target)
            if func is not None:
                self._load_func = (func, restored_kwargs, selection)
                return True
        return False

    @property
    def splitter_sizes(self) -> list[list[int]]:
        if self._pending_splitter_sizes is not None:
            return copy.deepcopy(self._pending_splitter_sizes)
        if self._splitter_layout is not None:
            return copy.deepcopy(self._splitter_layout)
        return [s.sizes() for s in self._splitters]

    @splitter_sizes.setter
    def splitter_sizes(self, sizes: list[list[int]]) -> None:
        if self._secondary_plots_materialized:
            sizes = self._normalize_splitter_sizes(sizes)
            self._splitter_layout = copy.deepcopy(sizes)
            self._apply_splitter_sizes(sizes)
            self._pending_splitter_sizes = None
            self._pending_splitter_restore_queued = False
        else:
            self._splitter_layout = copy.deepcopy(sizes)
            self._pending_splitter_sizes = copy.deepcopy(sizes)

    @link_slicer
    @record_history
    def _set_linked_splitter_sizes(
        self, sizes: list[list[int]], source_ndim: int
    ) -> None:
        if self._rendered_data.ndim != source_ndim:
            return
        self.splitter_sizes = sizes

    def _install_splitter_handle_event_filters(self) -> None:
        for splitter_index, splitter in enumerate(self._splitters):
            for handle_index in range(1, splitter.count()):
                handle = splitter.handle(handle_index)
                if handle is not None and handle not in self._splitter_handles:
                    handle.installEventFilter(self)
                    self._splitter_handles[handle] = splitter_index

    def _begin_splitter_move(self, splitter_index: int) -> None:
        self.end_history_group()
        self._splitter_move_generation += 1
        self._splitter_move_active = True
        coupled_index = {1: 4, 4: 1}.get(splitter_index)
        self._splitter_move_indices = (
            (splitter_index,)
            if coupled_index is None
            else (splitter_index, coupled_index)
        )
        self._splitter_move_start_sizes = [
            self._splitters[index].sizes() for index in self._splitter_move_indices
        ]
        self.begin_history_group(None)
        transaction_id = (
            self.next_linked_history_transaction_id()
            if self.is_linked or self._managed_link_sync_enabled(color=False)
            else None
        )
        self.begin_history_entry(transaction_id)

    def _finish_splitter_move(self, generation: int | None = None) -> None:
        stale_generation = (
            generation is not None and generation != self._splitter_move_generation
        )
        if not self._splitter_move_active or stale_generation:
            return
        history_group_active = self._history_group_active
        try:
            current_sizes = [
                self._splitters[index].sizes() for index in self._splitter_move_indices
            ]
            if current_sizes != self._splitter_move_start_sizes:
                if history_group_active:
                    # Non-opaque QSplitters commit their final sizes only after the
                    # handle's release handler runs. Commit the rendered result once,
                    # at the gesture boundary.
                    self._set_linked_splitter_sizes(
                        self._capture_splitter_layout(self._splitter_move_indices),
                        self._rendered_data.ndim,
                    )
                elif self._splitter_layout is not None:
                    # Closing the tool can discard the history group before the
                    # queued release handler runs. Restore the last committed layout
                    # instead of leaving the uncommitted drag visible on reopen.
                    self._apply_splitter_sizes(self._splitter_layout)
        finally:
            self._splitter_move_active = False
            self._splitter_move_indices = ()
            self._splitter_move_start_sizes = None
            if history_group_active:
                self.end_history_group()

    def _capture_splitter_layout(
        self, splitter_indices: tuple[int, ...]
    ) -> list[list[int]]:
        if self._splitter_layout is None:
            self._splitter_layout = [splitter.sizes() for splitter in self._splitters]
        else:
            self._splitter_layout = self._normalize_splitter_sizes(
                self._splitter_layout
            )
            for index in splitter_indices:
                self._splitter_layout[index] = self._splitters[index].sizes()
        return copy.deepcopy(self._splitter_layout)

    def _apply_splitter_sizes(self, sizes: list[list[int]]) -> None:
        for s, size in zip(self._splitters, sizes, strict=True):
            s.setSizes(size)

    def _normalize_splitter_sizes(self, sizes: list[list[int]]) -> list[list[int]]:
        fallback = [s.sizes() for s in self._splitters]
        if len(sizes) != len(self._splitters):
            return fallback
        return [
            [int(value) for value in size]
            if len(size) == splitter.count()
            else fallback
            for splitter, size, fallback in zip(
                self._splitters, sizes, fallback, strict=True
            )
        ]

    def _queue_pending_splitter_restore(self) -> None:
        if (
            self._pending_splitter_sizes is None
            or self._pending_splitter_restore_queued
            or not self.isVisible()
        ):
            return
        self._pending_splitter_restore_queued = True
        QtCore.QMetaObject.invokeMethod(
            self,
            "_apply_pending_splitter_restore",
            QtCore.Qt.ConnectionType.QueuedConnection,
        )

    @QtCore.Slot()
    def _apply_pending_splitter_restore(self) -> None:
        sizes = self._pending_splitter_sizes
        if sizes is None:
            self._pending_splitter_restore_queued = False
            return
        sizes = self._normalize_splitter_sizes(sizes)
        self._pending_splitter_sizes = copy.deepcopy(sizes)
        self._splitter_layout = copy.deepcopy(sizes)
        self._apply_splitter_sizes(sizes)
        # QSplitter may not report the restored sizes until the next layout pass.
        # Keep the serialized sizes pending for state reads until then.
        QtCore.QMetaObject.invokeMethod(
            self,
            "_finish_pending_splitter_restore",
            QtCore.Qt.ConnectionType.QueuedConnection,
        )

    @QtCore.Slot()
    def _finish_pending_splitter_restore(self) -> None:
        self._pending_splitter_sizes = None
        self._pending_splitter_restore_queued = False
        self.refresh_all(only_plots=True)

    @QtCore.Slot()
    def _flush_deferred_show_restore(self) -> None:
        self._deferred_show_restore_queued = False
        if not self.isVisible():
            return
        self._ensure_secondary_plots()
        self._queue_pending_splitter_restore()

    @property
    def is_linked(self) -> bool:
        return self._linking_proxy is not None

    @property
    def linked_slicers(self) -> weakref.WeakSet[ImageSlicerArea]:
        if self._linking_proxy is not None:  # pragma: no branch
            return self._linking_proxy.children - {self}

        return weakref.WeakSet()

    @property
    def colormap(self) -> str | pg.ColorMap:
        return self.colormap_properties["cmap"]

    @property
    def levels_locked(self) -> bool:
        return self._color_settings.levels_locked

    @levels_locked.setter
    def levels_locked(self, value: bool) -> None:
        self._color_settings = self._color_settings.updated({"levels_locked": value})
        if not erlab.interactive.utils.qt_is_valid(self.lock_levels_act):
            return
        self.lock_levels_act.setChecked(value)

    @property
    def levels_robust(self) -> bool:
        return self._color_settings.levels_robust

    @levels_robust.setter
    def levels_robust(self, value: bool) -> None:
        self._color_settings = self._color_settings.updated({"levels_robust": value})
        if erlab.interactive.utils.qt_is_valid(self.robust_levels_act):
            with QtCore.QSignalBlocker(self.robust_levels_act):
                self.robust_levels_act.setChecked(value)

    @property
    def levels(self) -> tuple[float, float]:
        return self._colorbar.cb.spanRegion()

    @levels.setter
    def levels(self, levels: tuple[float, float]) -> None:
        requested_levels = (float(levels[0]), float(levels[1]))
        data_limits = (self.array_slicer.nanmin, self.array_slicer.nanmax)
        if np.isfinite(data_limits).all():
            self._colorbar.cb.setLimits(
                (
                    min(requested_levels[0], float(data_limits[0])),
                    max(requested_levels[1], float(data_limits[1])),
                )
            )
        else:
            self._colorbar.cb.setLimits(requested_levels)
        self._colorbar.cb.setSpanRegion(requested_levels)
        self._sync_color_settings_levels()
        if self.levels_locked:
            for im in self._materialized_imageitems():
                im.setLevels(requested_levels, update=False)
                im.updateImage()

    @property
    def slices(self) -> tuple[ItoolPlotItem, ...]:
        self._ensure_secondary_plots()
        return tuple(self.get_axes(ax) for ax in self._slice_axes_indices())

    @property
    def profiles(self) -> tuple[ItoolPlotItem, ...]:
        self._ensure_secondary_plots()
        return tuple(self.get_axes(ax) for ax in self._profile_axes_indices())

    @property
    def main_image(self) -> ItoolPlotItem:
        """Return the main PlotItem."""
        return self.get_axes(0)

    @property
    def images(self) -> tuple[ItoolPlotItem, ...]:
        self._ensure_secondary_plots()
        return tuple(self.get_axes(ax) for ax in self._image_axes_indices())

    @property
    def axes(self) -> tuple[ItoolPlotItem, ...]:
        """Currently valid subset of self._plots."""
        self._ensure_secondary_plots()
        return tuple(self.get_axes(ax) for ax in self._axes_indices())

    @property
    def _imageitems(self) -> tuple[ItoolImageItem, ...]:
        return tuple(im for ax in self.images for im in ax.slicer_data_items)

    @property
    def array_slicer(self) -> erlab.interactive.imagetool.slicer.ArraySlicer:
        return self._array_slicer

    @property
    def n_cursors(self) -> int:
        return self.array_slicer.n_cursors

    @property
    def current_indices(self) -> list[int]:
        return self.array_slicer.get_indices(self.current_cursor)

    @property
    def current_values(self) -> list[float]:
        return self.array_slicer.get_values(self.current_cursor, uniform=False)

    @property
    def current_values_uniform(self) -> list[float]:
        return self.array_slicer.get_values(self.current_cursor, uniform=True)

    @property
    def _rendered_data(self) -> xr.DataArray:
        return self.array_slicer._obj

    def _public_data(self, data: xr.DataArray) -> xr.DataArray:
        return protected_data(data) if self._in_manager else data

    @property
    def data(self) -> xr.DataArray:
        """Return the data in the current slicer layout.

        In a managed ImageTool, eager numerical values and coordinates are
        read-only. Make an editable copy with ``data.copy(deep=True)``. Assign
        through the Manager to publish a change and retain the earlier revision.
        """
        return self._public_data(self._rendered_data)

    def _take_manager_ownership(self) -> None:
        """Adopt a live window with its current preview and accepted filter."""
        if self._in_manager:
            return
        self._in_manager = True
        if self.array_slicer._protect_values:
            return
        self.array_slicer._protect_values = True
        memo: _BufferMemo = {}
        self._data = protected_data(self._data, memo=memo)
        if self._applied_filter_data is not None:
            self._applied_filter_data = protected_data(
                self._applied_filter_data, memo=memo
            )
        if self._accepted_filter_data is not None:
            self._accepted_filter_data = protected_data(
                self._accepted_filter_data, memo=memo
            )
        if self._obj_shares_data_values:
            self._restore_obj_from_source(update=False)
        else:
            self._clear_plot_data()
            current = protected_data(self._rendered_data, memo=memo)
            self.array_slicer.set_array(current, validate=False, reset=False)
        self.refresh_all(only_plots=True)

    @property
    def displayed_data(self) -> xr.DataArray:
        """Return the public data values committed for derived outputs."""
        accepted = self._accepted_data_for_dims(tuple(self._rendered_data.dims))
        return self._public_data(self._restore_public_source_layout(accepted))

    def _public_source_dims_for_current_layout(
        self, order: Sequence[Hashable] | None = None
    ) -> tuple[Hashable, ...]:
        """Merge the saved slicer order with source-only singleton dimensions."""
        layout_dims = tuple(
            dim
            for dim in (self.array_slicer.physical_dims if order is None else order)
            if dim != "stack_dim" or dim in self._data.dims
        )
        if any(dim not in self._data.dims for dim in layout_dims):
            raise ValueError(
                "Slicer layout contains a dimension absent from source data"
            )
        layout_dim_set = set(layout_dims)
        ordered_layout_dims = iter(layout_dims)
        return tuple(
            next(ordered_layout_dims) if dim in layout_dim_set else dim
            for dim in self._data.dims
        )

    def _uncaptured_layout(self) -> tuple[ToolProvenanceOperation, ...]:
        """Report the view of a scan before the graph has captured its first frame."""
        return self._source_input_layout.changes(
            self._data.name, self._public_source_dims_for_current_layout()
        )

    def _restore_public_source_layout(self, data: xr.DataArray) -> xr.DataArray:
        """Undo slicer-only dimension normalization for a public data result."""
        public = self.array_slicer._to_physical_data(data)
        public = erlab.interactive.imagetool.slicer._drop_unmatched_stack_dim(
            public, self._data
        )
        target_dims = self._public_source_dims_for_current_layout()
        missing_dims = tuple(dim for dim in target_dims if dim not in public.dims)
        if any(self._data.sizes[dim] != 1 for dim in missing_dims):
            raise ValueError(
                "Public data result is missing a non-singleton source dimension"
            )
        if missing_dims:
            public = public.expand_dims(missing_dims)
            source_coords = {
                name: coord
                for name, coord in self._data.coords.items()
                if any(dim in missing_dims for dim in coord.dims)
            }
            if source_coords:
                public = public.assign_coords(source_coords)
        if public.dims != target_dims:
            public = public.transpose(*target_dims, transpose_coords=True)
        return public.copy(deep=False)

    def _tool_source_parent_data(self) -> xr.DataArray:
        """Return physical data for source-bound analysis tools."""
        return self.displayed_data

    def _tool_source_singleton_indexers(self) -> dict[Hashable, int]:
        """Select source dimensions omitted from the displayed axes."""
        return {
            dim: 0
            for dim, size in self._data.sizes.items()
            if size == 1 and dim not in self.array_slicer.physical_dims
        }

    @property
    def has_active_filter(self) -> bool:
        return (
            self._applied_func is not None
            or self._accepted_filter_provenance_operation is not None
        )

    @property
    def accepted_filter_revision(self) -> int:
        """Return the revision of accepted filter provenance."""
        return self._accepted_filter_revision

    @property
    def _accepted_filter_provenance_operation(self) -> ToolProvenanceOperation | None:
        view = self._recorded_filter
        return None if view is None else view.operation

    def _display_filter_steps(self) -> tuple[ToolProvenanceOperation, ...]:
        view = self._recorded_filter
        return (
            ()
            if view is None
            else view.steps(self._public_source_dims_for_current_layout())
        )

    def _set_accepted_filter(
        self, view: DisplayFilter | None, data: xr.DataArray | None
    ) -> None:
        provenance_changed = self._recorded_filter != view
        self._recorded_filter = view
        self._accepted_filter_data = data
        if provenance_changed:
            self._accepted_filter_revision += 1
            self._emit_change(self.sigDisplayedProvenanceChanged)

    def _persistence_data(self) -> xr.DataArray:
        source = self._data_aligned_to_dims(self._data, tuple(self._rendered_data.dims))
        return self._public_data(self._restore_public_source_layout(source))

    def persistence_data_and_state(self) -> tuple[xr.DataArray, ImageSlicerState]:
        """Return public source data in the saved slicer layout and its state."""
        return self._persistence_data(), self.state

    def displayed_live_source_spec(
        self,
        base_spec: ToolProvenanceSpec | None,
    ) -> ToolProvenanceSpec | None:
        """Return live source provenance including the accepted display filter."""
        source_spec = require_live_source_spec(base_spec)
        if source_spec is None:
            return None
        for operation in self._display_filter_steps():
            source_spec = source_spec.append_display_operation(operation)
        return source_spec

    def _accepted_data_for_dims(self, dims: tuple[Hashable, ...]) -> xr.DataArray:
        operation = self._accepted_filter_provenance_operation
        if operation is None:
            return self._data_aligned_to_dims(self._data, dims)
        accepted = self._accepted_filter_data
        if accepted is None:
            raise RuntimeError("Accepted filter data is missing")
        return self._data_aligned_to_dims(accepted, dims)

    def _normalize_filter_result_for_source_dims(
        self,
        source_data: xr.DataArray,
        filtered: xr.DataArray,
        dims: tuple[Hashable, ...],
    ) -> xr.DataArray:
        """Validate a filter result and align it with the requested data layout."""
        if source_data.ndim != filtered.ndim:
            raise ValueError("DataArray dimensions do not match")
        if set(source_data.dims) != set(filtered.dims):
            raise ValueError("DataArray dimensions do not match")

        expected_source_shape = tuple(source_data.sizes[dim] for dim in filtered.dims)
        if filtered.shape != expected_source_shape:
            raise ValueError("DataArray shape does not match")

        filtered = self._data_aligned_to_dims(filtered, dims)
        expected_shape = self._expected_layout_shape(source_data, dims)
        if filtered.shape != expected_shape:
            raise ValueError("DataArray shape does not match")
        return filtered

    def _normalize_filter_result_for_dims(
        self, filtered: xr.DataArray, dims: tuple[Hashable, ...]
    ) -> xr.DataArray:
        return self._normalize_filter_result_for_source_dims(self._data, filtered, dims)

    def _expected_layout_shape(
        self, source_data: xr.DataArray, dims: tuple[Hashable, ...]
    ) -> tuple[int, ...]:
        aligned = self._data_aligned_to_dims(source_data, dims)
        return tuple(aligned.sizes[dim] for dim in dims)

    @staticmethod
    def _data_aligned_to_dims(
        data: xr.DataArray, dims: tuple[Hashable, ...]
    ) -> xr.DataArray:
        missing_dims = tuple(dim for dim in dims if dim not in data.dims)
        if missing_dims and any(str(dim).endswith("_idx") for dim in missing_dims):
            data = erlab.utils.array._make_dims_uniform(data)
        extra_dims = tuple(dim for dim in data.dims if dim not in dims)
        if extra_dims and all(data.sizes[dim] == 1 for dim in extra_dims):
            data = data.squeeze(extra_dims)
        missing_dims = tuple(dim for dim in dims if dim not in data.dims)
        if missing_dims == ("stack_dim",):
            data = data.expand_dims("stack_dim", axis=dims.index("stack_dim"))
        if data.dims != dims:
            return data.transpose(*dims)
        return data

    def _filtered_data_for_dims(
        self, func: Callable[[xr.DataArray], xr.DataArray], dims: tuple[Hashable, ...]
    ) -> xr.DataArray:
        return self._normalize_filter_result_for_dims(
            func(self._public_data(self._data)), dims
        )

    def _filtered_data_for_display(
        self, func: Callable[[xr.DataArray], xr.DataArray]
    ) -> xr.DataArray:
        return self._filtered_data_for_dims(func, tuple(self._rendered_data.dims))

    def _filter_operation_result_for_data(
        self,
        data: xr.DataArray,
        view: DisplayFilter,
        dims: tuple[Hashable, ...],
    ) -> xr.DataArray:
        manager = self._manager_instance if self._in_manager else None
        routine_source = (
            None if manager is None else manager._extensions.execution.routine_source
        )
        return self._normalize_filter_result_for_source_dims(
            data,
            view.apply(data, routine_source=routine_source),
            dims,
        )

    def _replacement_display_dims(self, data: xr.DataArray) -> tuple[Hashable, ...]:
        validated = erlab.interactive.imagetool.slicer.ArraySlicer.validate_array(
            data,
            copy_values=False,
        )
        if erlab.interactive.imagetool.slicer.check_cursors_compatible(
            self.displayed_data,
            data,
        ):
            return tuple(self._rendered_data.dims)
        return tuple(validated.dims)

    def _replacement_filter(
        self, operation: ToolProvenanceOperation, data: xr.DataArray
    ) -> DisplayFilter:
        current = self._recorded_filter
        dims = (
            current.input_dims
            if current is not None and set(current.input_dims) == set(data.dims)
            else data.dims
        )
        return DisplayFilter(operation, dims)

    def _filter_operation_result_for_replacement(
        self,
        data: xr.DataArray,
        operation: ToolProvenanceOperation,
    ) -> xr.DataArray:
        view = self._replacement_filter(operation, data)
        return self._filter_operation_result_for_data(
            data,
            view,
            self._replacement_display_dims(data),
        )

    def _parse_filter_operation_state(
        self,
        payload: dict[str, typing.Any] | None,
    ) -> ToolProvenanceOperation | None:
        if payload is None:
            return None
        return parse_tool_provenance_operation(payload)

    def _restore_filter_operation_from_state(
        self,
        payload: dict[str, typing.Any] | None,
        *,
        input_dims: dict[str, typing.Any] | None = None,
        emit_edited: bool = False,
    ) -> None:
        operation = self._parse_filter_operation_state(payload)
        dims = (
            TransposeOperation.model_validate({"dims": input_dims}).dims
            if input_dims is not None
            else self._data.dims
        )
        view = (
            None
            if operation is None
            else DisplayFilter(
                operation,
                dims or self._data.dims,
            )
        )
        if view == self._recorded_filter and (
            (operation is None and self._accepted_filter_data is None)
            or (operation is not None and self._accepted_filter_data is not None)
        ):
            return
        # Undo and Redo already run as ordered commands with history suppressed.
        manager = self._manager_instance if self._in_manager else None
        if (
            emit_edited
            and manager is not None
            and (node := manager.node_from_slicer_area(self)) is not None
        ):
            manager._operations.apply_filters(
                {node.uid: view}, update=False, emit_edited=True
            )
        elif view is None:
            self._apply_filter_func(
                None, update=False, accept=True, emit_edited=emit_edited
            )
        else:
            self._apply_recorded_filter(
                view, update=False, emit_edited=emit_edited, preview=False
            )

    @staticmethod
    def _replace_data_values(darr: xr.DataArray, values: typing.Any) -> None:
        """Swap a DataArray onto a new values buffer without changing coords/dims."""
        darr._variable = darr.variable.copy(deep=False, data=values)

    def _clear_plot_data(self) -> None:
        if self._pending_display is not None:
            self._pending_display.clear_plots = True
            return
        # Hidden plots and inactive cursors do not refresh. Their old slices can
        # keep an entire previous values buffer alive through a NumPy view.
        for plot in self._plots:
            if plot is not None:
                for item in (
                    *plot.plotItem.slicer_data_items,
                    *plot.plotItem.other_data_items,
                ):
                    item.clear()

    @property
    def _has_delayed_acquisition(self) -> bool:
        """Identify a live task that can produce another frame on each read."""
        return (
            self._file_input is None
            and has_deferred_variables(self._data)
            and not self.data_file_backed
        )

    def _adopt_source_checkpoint(
        self, data: xr.DataArray, *, displayed: xr.DataArray | None = None
    ) -> None:
        """Keep plotting the captured frame in the source's original axis order."""
        if data.dims != self._data.dims:
            data = data.transpose(*self._data.dims, transpose_coords=True)
        dims = tuple(self._rendered_data.dims)
        accepted, applied = self._recorded_filter, self._applied_filter
        if accepted is not None:
            self._accepted_filter_data = protected_data(
                self._filter_operation_result_for_data(data, accepted, dims)
                if displayed is None
                else self._normalize_filter_result_for_source_dims(
                    data, displayed, dims
                )
            )
        if applied is not None:
            # A dialog may accept its preview after this capture. Rebuild
            # it from the same frame without changing the accepted filter.
            filtered = self._accepted_filter_data
            if applied != accepted or filtered is None:
                filtered = self._filter_operation_result_for_data(data, applied, dims)
            self._apply_filter_result(
                filtered, applied.apply, view=applied, update=not self._update_delayed
            )
        self._data = protected_data(data)
        if self._obj_shares_data_values:
            self._restore_obj_from_source(update=not self._update_delayed)

    def _restore_obj_from_source(self, update: bool = True) -> None:
        """Rebuild the internal slicer array so it shares the current source values."""
        preserve_dims = (
            tuple(self._rendered_data.dims) if hasattr(self, "_array_slicer") else None
        )
        self._clear_plot_data()
        self._applied_filter_data = None
        self._filter_preview = None
        self.array_slicer.set_array(
            self._data,
            reset=False,
            copy_values=False,
            preserve_dims=preserve_dims,
        )
        self._obj_shares_data_values = True
        if update:
            self.refresh_all(only_plots=True)
            self.lock_levels(self.levels_locked)

    @property
    def undoable(self) -> bool:
        return len(self._prev_states) > 0

    @property
    def redoable(self) -> bool:
        return len(self._next_states) > 0

    @contextlib.contextmanager
    def history_suppressed(self):
        original = bool(self._write_history)
        self._write_history = False
        try:
            yield
        finally:
            self._write_history = original

    @contextlib.contextmanager
    def history_neutral(self):
        """Exclude a state mutation from any open history entry."""
        pending_entry = self._pending_history_entry
        before_state = (
            self._history_state_snapshot() if pending_entry is not None else None
        )
        try:
            with self.history_suppressed():
                yield
        finally:
            if (
                pending_entry is not None
                and before_state is not None
                and self._pending_history_entry is pending_entry
                and erlab.interactive.utils.qt_is_valid(self)
            ):
                after_state = self._history_state_snapshot()
                neutral_paths = _history.changed_paths(before_state, after_state)
                if neutral_paths:
                    pending_entry.before_state = typing.cast(
                        "dict[str, typing.Any]",
                        _history.patch_state(
                            pending_entry.before_state,
                            after_state,
                            neutral_paths,
                        ),
                    )
                    pending_entry.after_state = typing.cast(
                        "dict[str, typing.Any]",
                        _history.patch_state(
                            pending_entry.after_state,
                            after_state,
                            neutral_paths,
                        ),
                    )

    @contextlib.contextmanager
    def link_sync_suppressed(self):
        self._link_sync_suppressed += 1
        try:
            yield
        finally:
            self._link_sync_suppressed -= 1

    @contextlib.contextmanager
    def history_group(self, timeout_ms: int = _HISTORY_GROUP_IDLE_TIMEOUT_MS):
        self.begin_history_group(timeout_ms)
        try:
            yield
        finally:
            self.end_history_group()

    @QtCore.Slot()
    def begin_history_group(
        self, timeout_ms: int | None = _HISTORY_GROUP_IDLE_TIMEOUT_MS
    ) -> None:
        self._history_group_active = True
        if timeout_ms is None:
            self._history_group_timer.stop()
        else:
            self._history_group_timer.start(timeout_ms)

    @QtCore.Slot()
    def end_history_group(self) -> None:
        transaction_id = (
            self._pending_history_entry.transaction_id
            if self._pending_history_entry is not None
            else None
        )
        self.finalize_history_entry()
        if erlab.interactive.utils.qt_is_valid(self._history_group_timer):
            self._history_group_timer.stop()
        self._history_group_active = False
        if transaction_id is not None and self._linking_proxy is not None:
            for target in tuple(self.linked_slicers):
                target._finalize_linked_history_transaction(transaction_id)

    def _finalize_linked_history_transaction(self, transaction_id: str) -> None:
        entry = self._pending_history_entry
        if entry is not None and entry.transaction_id == transaction_id:
            self.finalize_history_entry()

    def _discard_pending_history_entry(self) -> None:
        self._pending_history_entry = None
        self._pending_history_committed = False
        self._history_group_active = False
        if erlab.interactive.utils.qt_is_valid(self._history_group_timer):
            self._history_group_timer.stop()

    def _history_state_snapshot(self) -> ImageSlicerState:
        return copy.deepcopy(self.state)

    def next_linked_history_transaction_id(self) -> str:
        if (
            self._history_group_active
            and self._pending_history_entry is not None
            and self._pending_history_entry.transaction_id is not None
        ):
            return self._pending_history_entry.transaction_id
        return uuid.uuid4().hex

    def begin_history_entry(self, transaction_id: str | None) -> None:
        if not self._write_history:
            return
        if self._pending_history_entry is not None:
            if self._pending_history_entry.transaction_id == transaction_id:
                return
            self.finalize_history_entry()

        before_state = self._history_state_snapshot()
        entry = _history.HistoryEntry(
            before_state=typing.cast("dict[str, typing.Any]", before_state),
            after_state=typing.cast(
                "dict[str, typing.Any]", copy.deepcopy(before_state)
            ),
            changed_paths=frozenset(),
            transaction_id=transaction_id,
        )
        self._pending_history_entry = entry
        self._pending_history_committed = False

    def finalize_history_entry(self, *, keep_pending: bool = False) -> None:
        entry = self._pending_history_entry
        if entry is None:
            return
        if not erlab.interactive.utils.qt_is_valid(self):
            self._discard_pending_history_entry()
            return
        try:
            lock_levels_act = self.lock_levels_act
        except RuntimeError as exc:
            if erlab.interactive.utils._is_deleted_qt_wrapper_error(exc):
                self._discard_pending_history_entry()
                return
            raise
        if not erlab.interactive.utils.qt_is_valid(lock_levels_act):
            self._discard_pending_history_entry()
            return

        after_state = self._history_state_snapshot()
        entry.after_state = typing.cast("dict[str, typing.Any]", after_state)
        entry.changed_paths = _history.changed_paths(entry.before_state, after_state)
        if not entry.changed_paths and not keep_pending:
            if self._pending_history_committed:
                self._prev_states.remove(entry)
            self._pending_history_entry = None
            self._pending_history_committed = False
            if not erlab.interactive.utils.qt_is_valid(self):
                return
            self._emit_change(self.sigHistoryChanged)
            return

        if entry.changed_paths and not self._pending_history_committed:
            self._prev_states.append(entry)
            self._next_states.clear()
            self._pending_history_committed = True

        if not keep_pending:
            self._pending_history_entry = None
            self._pending_history_committed = False
        if not erlab.interactive.utils.qt_is_valid(self):
            return
        self._emit_change(self.sigHistoryChanged)

    def record_history_mutation(
        self,
        transaction_id: str | None,
        mutation: Callable[[], typing.Any],
        *,
        keep_pending: bool = False,
    ) -> typing.Any:
        recording = self._write_history
        self.begin_history_entry(transaction_id)
        try:
            with self.history_suppressed():
                return mutation()
        finally:
            if recording:
                self.finalize_history_entry(keep_pending=keep_pending)

    def _apply_history_entry(self, entry: _history.HistoryEntry, *, undo: bool) -> None:
        source = entry.before_state if undo else entry.after_state
        patched = _history.patch_state(self.state, source, entry.changed_paths)
        emit_filter_edited = any(
            bool(path) and path[0] in {"filter_operation", "filter_input_dims"}
            for path in entry.changed_paths
        )
        with self.history_suppressed(), self.link_sync_suppressed():
            self._restore_state(
                typing.cast("ImageSlicerState", patched),
                emit_filter_edited=emit_filter_edited,
            )

    @staticmethod
    def _is_splitter_history_entry(entry: _history.HistoryEntry) -> bool:
        return bool(entry.changed_paths) and all(
            bool(path) and path[0] == "splitter_sizes" for path in entry.changed_paths
        )

    @staticmethod
    def _mapped_splitter_history_entry(
        source_entry: _history.HistoryEntry,
        current: ImageSlicerState,
        *,
        undo: bool,
    ) -> _history.HistoryEntry:
        source_state = source_entry.before_state if undo else source_entry.after_state
        destination = _history.patch_state(
            current,
            source_state,
            source_entry.changed_paths,
        )
        if undo:
            before_state, after_state = destination, copy.deepcopy(current)
        else:
            before_state, after_state = copy.deepcopy(current), destination
        return _history.HistoryEntry(
            before_state=typing.cast("dict[str, typing.Any]", before_state),
            after_state=typing.cast("dict[str, typing.Any]", after_state),
            changed_paths=source_entry.changed_paths,
            transaction_id=source_entry.transaction_id,
            created_at=source_entry.created_at,
        )

    def _linked_history_entry(
        self, source_entry: _history.HistoryEntry, *, undo: bool
    ) -> _history.HistoryEntry | None:
        self.end_history_group()
        stack = self._prev_states if undo else self._next_states
        entry = next(
            (
                candidate
                for candidate in reversed(stack)
                if candidate.transaction_id == source_entry.transaction_id
            ),
            None,
        )
        if entry is not None and _history.entry_matches_current(
            entry, self.state, undo=undo
        ):
            return entry
        return None

    def _apply_matching_linked_history_entry(
        self,
        source_entry: _history.HistoryEntry,
        source_ndim: int,
        *,
        undo: bool,
    ) -> None:
        entry = self._linked_history_entry(source_entry, undo=undo)
        linked = entry is not None
        if entry is None:
            current = self._history_state_snapshot()
            if (
                self._rendered_data.ndim != source_ndim
                or not self._is_splitter_history_entry(source_entry)
                or not _history.entry_matches_current(source_entry, current, undo=undo)
            ):
                return
            entry = self._mapped_splitter_history_entry(
                source_entry,
                current,
                undo=undo,
            )
        self._apply_history_entry(entry, undo=undo)
        if linked:
            stack = self._prev_states if undo else self._next_states
            stack.remove(entry)
        if undo:
            self._next_states.append(entry)
        else:
            self._prev_states.append(entry)
        self._emit_change(self.sigHistoryChanged)

    def _propagate_history_entry(
        self, entry: _history.HistoryEntry, *, undo: bool
    ) -> None:
        if entry.transaction_id is None:
            return
        if self._linking_proxy is not None:
            for target in tuple(self.linked_slicers):
                target._apply_matching_linked_history_entry(
                    entry,
                    self._rendered_data.ndim,
                    undo=undo,
                )
        if any(path and path[0] == "splitter_sizes" for path in entry.changed_paths):
            self._sync_managed_workspace_link(
                "_set_linked_splitter_sizes",
                {
                    "sizes": self.splitter_sizes,
                    "source_ndim": self._rendered_data.ndim,
                },
                tuple(self._rendered_data.dims),
                False,
                False,
                False,
                entry.transaction_id,
                False,
            )

    @QtCore.Slot()
    def write_state(self) -> None:
        if not self._write_history:
            return

        if self._history_group_active:
            self.begin_history_entry(None)
            self._history_group_timer.start()
            return

        self.begin_history_entry(None)
        erlab.interactive.utils.single_shot(
            self, 0, self.finalize_history_entry, self.lock_levels_act
        )

    @QtCore.Slot()
    @suppress_history
    def flush_history(self) -> None:
        """Clear the undo and redo history."""
        self.end_history_group()
        self._prev_states.clear()
        self._next_states.clear()
        self._emit_change(self.sigHistoryChanged)

    @contextlib.contextmanager
    def _stage_axis_change(
        self,
        order: Sequence[Hashable],
        entry: _history.HistoryEntry | None,
        *,
        undo: bool | None = None,
        keep_pending: bool = False,
    ) -> Iterator[None]:
        """Move the cursors, annotations and history before publishing a transpose."""
        if undo is None and entry is not None:
            self.begin_history_entry(entry.transaction_id)
        with self.history_suppressed():
            for plot in self._materialized_images():
                plot.remove_guidelines()
                plot.clear_rois()
            slicer = self.array_slicer
            with QtCore.QSignalBlocker(slicer):
                for axis, dim in enumerate(order):
                    old = slicer.physical_dims.index(dim)
                    if axis != old:
                        slicer.swap_axes(axis, old)
            self._emit_change(self.sigDisplayedLayoutChanged)
            yield
        if entry is None:
            return
        if undo is None:
            self.finalize_history_entry(keep_pending=keep_pending)
            return
        source, destination = (
            (self._prev_states, self._next_states)
            if undo
            else (self._next_states, self._prev_states)
        )
        source.remove(entry)
        destination.append(entry)
        if not _history.entry_matches_current(entry, self.state, undo=not undo):
            self._apply_history_entry(entry, undo=undo)
        self._emit_change(self.sigHistoryChanged)

    def _can_keep_axis_history(self, data: xr.DataArray) -> bool:
        """Keep linked Undo and Redo when the same grid receives a new result."""
        return (
            self._data.sizes == data.sizes
            and tuple(self._persistence_data().dims) == data.dims
            and any(
                entry.transaction_id is not None
                and ("slice", "dims") in entry.changed_paths
                for stack in (self._prev_states, self._next_states)
                for entry in stack
            )
        )

    def _restore_layout(self, entry: _history.HistoryEntry, *, undo: bool) -> bool:
        """Apply the inverse of a managed axis change to its original peers."""
        from erlab._provenance._operations import TransposeOperation

        manager = self._manager_instance if self._in_manager else None
        if (
            manager is None
            or manager.node_from_slicer_area(self) is None
            or entry.before_state["slice"]["dims"] == entry.after_state["slice"]["dims"]
            or (
                "stack_dim" not in self._data.dims
                and "stack_dim" in self.array_slicer.physical_dims
            )
        ):
            return False
        targets = []
        peers = tuple(self.linked_slicers) if entry.transaction_id is not None else ()
        for area in (self, *peers):
            node = manager.node_from_slicer_area(area)
            if node is None:
                continue
            previous = (
                entry if area is self else area._linked_history_entry(entry, undo=undo)
            )
            if previous is None:
                continue
            state = previous.before_state if undo else previous.after_state
            physical = dict(
                zip(
                    area.array_slicer._obj.dims,
                    area.array_slicer.physical_dims,
                    strict=True,
                )
            )
            order = [physical[k] for k in state["slice"]["dims"]]
            dims = area._public_source_dims_for_current_layout(order)
            change = area._stage_axis_change(order, previous, undo=undo)
            targets.append((node, TransposeOperation(dims=dims), change))
        manager._operations.apply_layout(targets)
        return True

    @QtCore.Slot()
    @_manager_command
    @suppress_history
    def undo(self) -> None:
        """Undo the most recent action."""
        self.end_history_group()
        if self.undoable:  # pragma: no branch
            if self._restore_layout(self._prev_states[-1], undo=True):
                return
            entry = self._prev_states[-1]
            self._apply_history_entry(entry, undo=True)
            self._next_states.append(self._prev_states.pop())
            self._propagate_history_entry(entry, undo=True)
            self._emit_change(self.sigHistoryChanged)

    @QtCore.Slot()
    @_manager_command
    @suppress_history
    def redo(self) -> None:
        """Redo the most recently undone action."""
        self.end_history_group()
        if self.redoable:  # pragma: no branch
            if self._restore_layout(self._next_states[-1], undo=False):
                return
            entry = self._next_states[-1]
            self._apply_history_entry(entry, undo=False)
            self._prev_states.append(self._next_states.pop())
            self._propagate_history_entry(entry, undo=False)
            self._emit_change(self.sigHistoryChanged)

    def history_states(
        self, *, finalize_pending: bool = True
    ) -> tuple[list[ImageSlicerState], int]:
        if finalize_pending:
            self.finalize_history_entry()
        states = [
            typing.cast("ImageSlicerState", entry.before_state)
            for entry in self._prev_states
        ]
        current_state = self._history_state_snapshot()
        if not states or states[-1] != current_state:
            states.append(current_state)
        current_index = len(states) - 1

        if self._next_states:
            states.extend(
                typing.cast("ImageSlicerState", entry.after_state)
                for entry in reversed(self._next_states)
            )

        return states, current_index

    def history_entry_changes(
        self, *, finalize_pending: bool = True
    ) -> list[
        tuple[
            int,
            int,
            ImageSlicerState,
            ImageSlicerState,
            bool,
            datetime.datetime | None,
        ]
    ]:
        if finalize_pending:
            self.finalize_history_entry()
        entries: list[
            tuple[
                int,
                int,
                ImageSlicerState,
                ImageSlicerState,
                bool,
                datetime.datetime | None,
            ]
        ] = []
        current_index = len(self._prev_states)
        if current_index == 0 and self._next_states:
            current_state = self._history_state_snapshot()
            entries.append((0, 0, current_state, current_state, True, None))
        for i, entry in enumerate(self._prev_states, start=1):
            entries.append(
                (
                    i,
                    i - current_index,
                    typing.cast("ImageSlicerState", entry.before_state),
                    typing.cast("ImageSlicerState", entry.after_state),
                    i == current_index,
                    entry.created_at,
                )
            )
        for i, entry in enumerate(reversed(self._next_states), start=1):
            entries.append(
                (
                    current_index + i,
                    i,
                    typing.cast("ImageSlicerState", entry.before_state),
                    typing.cast("ImageSlicerState", entry.after_state),
                    False,
                    entry.created_at,
                )
            )
        return entries

    def go_to_history_index(self, index: int) -> None:
        """Go to a specific index in the history.

        Parameters
        ----------
        index
            Index in the history to go to. 0 corresponds to the current state. Positive
            indices point to the future, while negative indices point to the past.
        """
        self.end_history_group()
        if index == 0:
            return
        if index < 0:
            for _ in range(-index):
                self.undo_act.trigger()
        else:
            for _ in range(index):
                self.redo_act.trigger()

    def initialize_actions(self) -> None:
        """Initialize :class:`QtWidgets.QAction` instances."""
        self.reload_act = QtWidgets.QAction("&Reload Data", self)
        self.reload_act.setObjectName("itool_reload_data_action")
        self.reload_act.setShortcut(_shortcut_sequences.IMAGETOOL_RELOAD)
        self.reload_act.triggered.connect(self._request_disk_reload)
        self.reload_act.setToolTip(
            "Reload data from its saved files, parent, or inputs"
        )
        self.reload_act.setIcon(QtGui.QIcon.fromTheme("view-refresh"))

        self.view_all_act = QtWidgets.QAction("View &All", self)
        self.view_all_act.setShortcut(_shortcut_sequences.IMAGETOOL_VIEW_ALL)
        self.view_all_act.triggered.connect(self.view_all)
        self.view_all_act.setToolTip("Reset view limits for all axes")
        self.view_all_act.setIcon(QtGui.QIcon.fromTheme("zoom-fit-best"))

        self.transpose_act = QtWidgets.QAction("&Transpose Main Image", self)
        self.transpose_act.setObjectName("itoolTransposeMainImageAction")
        self.transpose_act.setShortcut(_shortcut_sequences.IMAGETOOL_TRANSPOSE)
        self.transpose_act.triggered.connect(self.transpose_main_image)
        self.transpose_act.setToolTip("Transpose the main image")

        self.add_cursor_act = QtWidgets.QAction("&Add Cursor", self)
        self.add_cursor_act.setObjectName("itoolAddCursorAction")
        self.add_cursor_act.setShortcut(_shortcut_sequences.IMAGETOOL_ADD_CURSOR)
        self.add_cursor_act.triggered.connect(self.add_cursor)
        self.add_cursor_act.setToolTip("Add a new cursor")
        self.add_cursor_act.setIcon(QtGui.QIcon.fromTheme("list-add"))

        self.rem_cursor_act = QtWidgets.QAction("&Remove Cursor", self)
        self.rem_cursor_act.setObjectName("itoolRemoveCursorAction")
        self.rem_cursor_act.setShortcut(_shortcut_sequences.IMAGETOOL_REMOVE_CURSOR)
        self.rem_cursor_act.setDisabled(True)
        self.rem_cursor_act.triggered.connect(self.remove_current_cursor)
        self.rem_cursor_act.setToolTip("Remove the current cursor")
        self.rem_cursor_act.setIcon(QtGui.QIcon.fromTheme("list-remove"))

        self.toggle_cursor_act = QtWidgets.QAction("Cursor Visibility", self)
        self.toggle_cursor_act.setShortcut(_shortcut_sequences.IMAGETOOL_TOGGLE_CURSORS)
        self.toggle_cursor_act.setCheckable(True)
        self.toggle_cursor_act.setChecked(True)
        self.toggle_cursor_act.setToolTip("Toggle visibility of all cursors")
        self.toggle_cursor_act.toggled.connect(self.toggle_cursor_visibility)

        self.cursor_color_act = QtWidgets.QAction("Edit Cursor Colors…", self)
        self.cursor_color_act.triggered.connect(self.edit_cursor_colors)

        self.cursor_colors_by_coord_act = QtWidgets.QAction(
            "Set Cursor Colors by Coordinate…", self
        )
        self.cursor_colors_by_coord_act.triggered.connect(
            self._set_cursor_colors_by_coord
        )
        self.cursor_colors_by_coord_act.setToolTip(
            "Set cursor colors based on a coordinate value"
        )

        self.undo_act = QtWidgets.QAction("&Undo", self)
        self.undo_act.setShortcut(_shortcut_sequences.IMAGETOOL_UNDO)
        self.undo_act.setDisabled(True)
        self.undo_act.triggered.connect(self.undo)
        self.undo_act.setToolTip("Undo the last action")
        self.undo_act.setIcon(QtGui.QIcon.fromTheme("edit-undo"))

        self.redo_act = QtWidgets.QAction("&Redo", self)
        self.redo_act.setShortcut(_shortcut_sequences.IMAGETOOL_REDO)
        self.redo_act.setDisabled(True)
        self.redo_act.triggered.connect(self.redo)
        self.redo_act.setToolTip("Redo the last undone action")
        self.redo_act.setIcon(QtGui.QIcon.fromTheme("edit-redo"))

        self.center_act = QtWidgets.QAction("&Center Current Cursor", self)
        self.center_act.setShortcut(_shortcut_sequences.IMAGETOOL_CENTER_CURSOR)
        self.center_act.triggered.connect(self.center_cursor)
        self.center_act.setToolTip("Center the current cursor")

        self.center_all_act = QtWidgets.QAction("&Center All Cursors", self)
        self.center_all_act.setShortcut(
            _shortcut_sequences.IMAGETOOL_CENTER_ALL_CURSORS
        )
        self.center_all_act.triggered.connect(self.center_all_cursors)
        self.center_all_act.setToolTip("Center all cursors")

        self.reverse_act = QtWidgets.QAction("&Reverse Colormap", self)
        self.reverse_act.setShortcut(_shortcut_sequences.IMAGETOOL_REVERSE_COLORMAP)
        self.reverse_act.setCheckable(True)
        self.reverse_act.setToolTip("Reverse the colormap")
        self.reverse_act.toggled.connect(self.refresh_colormap)

        self.high_contrast_act = QtWidgets.QAction("High Contrast", self)
        self.high_contrast_act.setCheckable(True)
        self.high_contrast_act.setToolTip("Change gamma scaling mode")
        self.high_contrast_act.toggled.connect(self.refresh_colormap)

        self.zero_centered_act = QtWidgets.QAction("Centered Scaling", self)
        self.zero_centered_act.setCheckable(True)
        self.zero_centered_act.setToolTip("Apply symmetric scaling from the center")
        self.zero_centered_act.toggled.connect(self.refresh_colormap)

        self.lock_levels_act = QtWidgets.QAction("Lock Levels", self)
        self.lock_levels_act.setCheckable(True)
        self.lock_levels_act.setToolTip("Lock the colormap levels and show a colorbar")
        self.lock_levels_act.toggled.connect(self.lock_levels)

        self.robust_levels_act = QtWidgets.QAction("Robust Levels", self)
        self.robust_levels_act.setObjectName("itoolRobustLevelsAction")
        self.robust_levels_act.setCheckable(True)
        self.robust_levels_act.setToolTip(
            "Use the 2nd and 98th percentiles for each image "
            "while levels are unlocked. "
            "Turn off Lock Levels to change automatic scaling."
        )
        self.robust_levels_act.toggled.connect(self.refresh_colormap)

        self.ktool_act = QtWidgets.QAction("Open ktool", self)
        self.ktool_act.setObjectName("itoolOpenKtoolAction")
        self.ktool_act.triggered.connect(self.open_in_ktool)
        self.ktool_act.setToolTip(
            "Open data in the interactive momentum conversion tool"
        )

        self.meshtool_act = QtWidgets.QAction("Open meshtool", self)
        self.meshtool_act.triggered.connect(self.open_in_meshtool)
        self.meshtool_act.setToolTip("Open data in the interactive mesh removal tool")

        self.associated_coords_act = QtWidgets.QAction(
            "Plot Associated Coordinates", self
        )
        self.associated_coords_act.triggered.connect(self._choose_associated_coords)
        self.associated_coords_act.setToolTip("Plot associated coordinates")

        self.compute_act = QtWidgets.QAction("Load Into Memory", self)
        self.compute_act.triggered.connect(self._compute_chunked)
        self.compute_act.setToolTip("Load the entire data into memory")

        self.chunk_auto_act = QtWidgets.QAction("Auto Chunk", self)
        self.chunk_auto_act.triggered.connect(self._auto_chunk)
        self.chunk_auto_act.setToolTip(
            "Automatically set the chunk size for dask-backed data"
        )

        self.chunk_act = QtWidgets.QAction("Chunk…", self)
        self.chunk_act.triggered.connect(self._edit_chunks)
        self.chunk_act.setToolTip("Set the chunk size for dask-backed data")

    @QtCore.Slot()
    def edit_cursor_colors(self) -> None:
        """Open a dialog to edit cursor colors."""
        dialog = erlab.interactive.colors.ColorCycleDialog(
            self.cursor_colors,
            parent=self,
            preview_cursors=True,
            default_colors=tuple(
                self.COLORS[i % len(self.COLORS)] for i in range(self.n_cursors)
            ),
        )
        dialog.setWindowTitle("Edit Cursor Colors")
        dialog.setModal(True)
        dialog.sigAccepted.connect(self.set_cursor_colors)
        self.add_tool_window(dialog, update_title=False, transfer_to_manager=False)

    @QtCore.Slot()
    def _choose_associated_coords(self) -> None:
        dialog = _AssociatedCoordsDialog(self)
        dialog.exec()

    @QtCore.Slot()
    def _set_cursor_colors_by_coord(self) -> None:
        dialog = _CursorColorCoordDialog(self)
        dialog.exec()

    @QtCore.Slot()
    def _history_changed(self) -> None:
        """Enable undo and redo actions based on the current history.

        This slot is triggered when the history changes.
        """
        self.undo_act.setEnabled(self.undoable)
        self.redo_act.setEnabled(self.redoable)

    @QtCore.Slot()
    def _cursor_count_changed(self) -> None:
        """Enable or disable the remove cursor action based on the number of cursors.

        This slot is triggered when the number of cursors changes.
        """
        self.rem_cursor_act.setDisabled(self.n_cursors == 1)
        self.refresh_colormap()

    @QtCore.Slot()
    def refresh_actions_enabled(self) -> None:
        """Refresh the enabled state of miscellaneous actions.

        This slot is triggered from the parent widget when the menubar containing the
        actions is about to be shown.
        """
        self.ktool_act.setEnabled(self.displayed_data.kspace._interactive_compatible)
        self.meshtool_act.setEnabled(
            all(dim in self.displayed_data.dims for dim in {"alpha", "eV"})
        )

    def connect_axes_signals(self) -> None:
        self._axes_signals_connected = True
        for index in self._axes_indices():
            plot = self._plots[index]
            if plot is not None:
                self._connect_plot_signals(index, plot.plotItem)

    def disconnect_axes_signals(self) -> None:
        for index in tuple(self._axes_signal_connected_indices):
            plot = self._plots[index]
            if plot is not None:
                plot.plotItem.disconnect_signals()
        self._axes_signal_connected_indices.clear()
        self._axes_signals_connected = False

    def connect_signals(self) -> None:
        self.connect_axes_signals()
        self.sigHistoryChanged.connect(self._history_changed)
        self.sigCursorCountChanged.connect(self._cursor_count_changed)
        self.sigDataChanged.connect(self.refresh_all)
        self.sigShapeChanged.connect(self.refresh_all)
        self.sigWriteHistory.connect(self.write_state)

        self.sigIndexChanged.connect(self._handle_refresh_dask)
        self.sigIndexChanged.connect(self._refresh_cursor_colors)
        self.sigBinChanged.connect(self._handle_refresh_dask)

        logger.debug("Connected signals")

    @contextlib.contextmanager
    def _defer_dask_point_value_updates(self, defer: bool) -> Iterator[None]:
        previous = self._defer_dask_point_value_readout
        self._defer_dask_point_value_readout = previous or defer
        try:
            yield
        finally:
            self._defer_dask_point_value_readout = previous

    @QtCore.Slot(int, object)
    @QtCore.Slot(object, object)
    def _refresh_cursor_colors(
        self, cursor: int | tuple[int, ...], axes: tuple[int, ...] | None
    ) -> None:
        cursor_color_params = self.array_slicer._cursor_color_params
        if cursor_color_params is not None:
            coord_dims, coord_name, cmap, reverse, vmin, vmax = cursor_color_params
            if isinstance(cursor, int):
                cursor = (cursor,)

            coord_info = self.array_slicer.cursor_color_coord(
                cursor[0], coord_dims, coord_name
            )
            if coord_info is None:
                self.array_slicer._cursor_color_params = None
                return
            coord_dims, target_coord, _ = coord_info
            if axes is not None and not any(
                self.array_slicer._dim_indices.get(dim) in axes for dim in coord_dims
            ):
                return

            mn, mx = np.min(target_coord), np.max(target_coord)
            scale_factor = (vmax - vmin) / (mx - mn)
            cmap = erlab.interactive.colors.pg_colormap_from_name(cmap)

            for cursor_idx in cursor:
                coord_info = typing.cast(
                    "tuple[tuple[Hashable, ...], npt.NDArray[np.float64], float]",
                    self.array_slicer.cursor_color_coord(
                        cursor_idx, coord_dims, coord_name
                    ),
                )
                coord_value = coord_info[2]
                value = (coord_value - mn) * scale_factor + vmin
                if reverse:
                    value = 1 - value
                color = cmap.map(value, mode=cmap.QCOLOR)
                for ax in self._materialized_axes():
                    self.cursor_colors[cursor_idx] = color
                    ax.set_cursor_color(cursor_idx, color)
            self.sigCursorColorsChanged.emit()

    @QtCore.Slot(int, object)
    @QtCore.Slot(object, object)
    def _handle_refresh_dask(
        self, cursor: int | tuple[int, ...], axes: tuple[int, ...] | None
    ) -> None:
        """Handle refresh for dask-backed data.

        This method is called when the data is dask-backed and a refresh is requested.
        It computes the necessary chunks and updates the plots accordingly.

        For non-dask data, this method does nothing. The updates are calculated by each
        PlotItem individually.

        This method exists to compute multiple slicing operations across different
        PlotItems in a single dask.compute() call.

        The implementation essentially loops over multiple PlotItems and executes what
        :meth:`ItoolPlotItem.refresh_items_data` should do. The lazy dask arrays are
        returned by :meth:`ItoolPlotItem.collect_dask_objects`.

        Parameters
        ----------
        cursor
            Index of the cursor to refresh.
        axes
            Tuple of axis indices to refresh. If `None`, all axes are refreshed.

        """
        if self._rendered_data.chunks is None:
            return
        if self._state_refresh_deferred():
            # The delayed initial update will compute all plots from the final state.
            return
        if _workspace_write_in_progress(self._data):
            self._workspace_pending_dask_refresh = (cursor, axes)
            if not self._workspace_dask_refresh_scheduled:
                self._workspace_dask_refresh_scheduled = True
                erlab.interactive.utils.single_shot(
                    self, 100, self._retry_workspace_dask_refresh
                )
            return
        self._workspace_pending_dask_refresh = None

        import dask

        if isinstance(cursor, int):
            cursor = (cursor,)

        obj_list = []
        axes_list = []
        coord_or_rect_list = []
        arrays_list_flat = []

        for ax in self._materialized_axes():
            objs, coord_or_rects, arrays = ax.collect_dask_objects(cursor, axes)
            if objs:
                obj_list.append(objs)
                axes_list.append(ax)
                coord_or_rect_list.append(coord_or_rects)
                arrays_list_flat.extend(arrays)

        compute_point_value = not self._defer_dask_point_value_readout
        if compute_point_value:
            # Also get the point value at the current cursor.
            arrays_list_flat.append(
                self.array_slicer.point_value(self.current_cursor, binned=True)
            )

        if arrays_list_flat:
            arrays_list_flat = dask.compute(*arrays_list_flat)

        arrays_it = iter(arrays_list_flat)

        for ax in self._materialized_axes():
            for c in cursor:
                ax.refresh_cursor(c)

        for objs, ax, coord_or_rects in zip(
            obj_list, axes_list, coord_or_rect_list, strict=True
        ):
            if len(cursor) == 1:
                ax.set_active_cursor(cursor[0])
            ax.vb.blockSignals(True)
            for obj, coord_or_rect in zip(objs, coord_or_rects, strict=True):
                obj.update_data(coord_or_rect, next(arrays_it))
            ax.vb.blockSignals(False)

        if compute_point_value:
            self.sigPointValueChanged.emit(
                self.array_slicer.display_safe_float(next(arrays_it))
            )

    @QtCore.Slot()
    def _retry_workspace_dask_refresh(self) -> None:
        self._workspace_dask_refresh_scheduled = False
        pending = self._workspace_pending_dask_refresh
        if pending is not None:
            self._handle_refresh_dask(*pending)

    def link(self, proxy: SlicerLinkProxy) -> None:
        proxy.add(self)

    def unlink(self) -> None:
        if self.is_linked:
            typing.cast("SlicerLinkProxy", self._linking_proxy).remove(self)

    def get_current_index(self, axis: int) -> int:
        return self.array_slicer.get_index(self.current_cursor, axis)

    def get_current_value(self, axis: int, uniform: bool = False) -> float:
        return self.array_slicer.get_value(self.current_cursor, axis, uniform=uniform)

    def get_axes_widget(self, index: int) -> ItoolGraphicsLayoutWidget:
        return self._plot_widget_for_index(index)

    def get_axes(self, index: int) -> ItoolPlotItem:
        return self._plot_widget_for_index(index).plotItem

    @QtCore.Slot()
    def close_associated_windows(self) -> None:
        with self._assoc_tools_lock:
            for tool in dict(self._associated_tools).values():
                tool.close()

    @QtCore.Slot()
    @QtCore.Slot(tuple)
    @QtCore.Slot(tuple, bool)
    def refresh_all(
        self, axes: tuple[int, ...] | None = None, only_plots: bool = False
    ) -> None:
        self._emit_change(self.sigIndexChanged, tuple(range(self.n_cursors)), axes)
        if not only_plots:
            for ax in self._materialized_axes():
                ax.refresh_labels()
                ax.update_manual_range()  # Handle axis limits (in case of transpose)
                ax.update_axis_inversions()

    @QtCore.Slot(tuple)
    @link_slicer
    def refresh_current(self, axes: tuple[int, ...] | None = None) -> None:
        self.sigIndexChanged.emit(self.current_cursor, axes)

    @QtCore.Slot(object, object)
    @link_slicer
    def refresh(
        self, cursor: int | tuple[int, ...], axes: tuple[int, ...] | None = None
    ) -> None:
        self.sigIndexChanged.emit(cursor, axes)

    @QtCore.Slot()
    @link_slicer
    def view_all(self) -> None:
        self.manual_limits = {}
        for ax in self.axes:
            ax.enableAutoRange()

    @QtCore.Slot()
    @link_slicer
    @record_history
    def center_all_cursors(self) -> None:
        for i in range(self.n_cursors):
            self.array_slicer.center_cursor(i)

    @QtCore.Slot()
    @link_slicer
    @record_history
    def center_cursor(self) -> None:
        self.array_slicer.center_cursor(self.current_cursor)

    @link_slicer
    @record_history
    def set_current_cursor(self, cursor: int, update: bool = True) -> None:
        cursor = cursor % self.n_cursors
        if cursor > self.n_cursors - 1:
            raise IndexError("Cursor index out of range")
        self.current_cursor = cursor
        if update:
            self.refresh_current()
        self.sigCurrentCursorChanged.emit(cursor)

    def _close_data_resource_cache(self) -> None:
        """Close the current backend cache while keeping it reusable."""
        if self._data_resource_closer is not None:
            self._data_resource_closer()

    def _data_resource_close_callback(self) -> typing.Callable[[], None] | None:
        """Return the repeatable backend closer for manager coordination."""
        return self._data_resource_closer

    def set_data(
        self,
        data: xr.DataArray | npt.NDArray,
        rad2deg: bool | Iterable[str] = False,
        file_path: str | os.PathLike | None = None,
        load_func: _LoadFunc | None = None,
        preparation_operations: collections.abc.Sequence[ToolProvenanceOperation] = (),
        auto_compute: bool = True,
        *,
        source_replaced: bool = False,
        _file_backing: FileVersion | None = None,
    ) -> None:
        """Set the data to be displayed.

        Parameters
        ----------
        data
            The data to be displayed. If a `xarray.DataArray` is given, the dimensions
            and coordinates are used to determine the axes of the plots. If a
            :class:`xarray.Dataset` is given, the first data variable is used. If a
            :class:`numpy.ndarray` is given, it is converted to a `xarray.DataArray`
            with default dimensions.
        rad2deg
            If `True`, converts coords along dimensions that have angle-like names to
            degrees. If an iterable of strings is given, coordinates for dimensions that
            correspond to the given strings are converted.
        file_path
            Path to the file from which the data was loaded. If given, the file path is
            used to set the window title and when reloading the data. To successfully
            reload the data, ``load_func`` must also be provided.
        load_func
            3-tuple containing the function, a dictionary of keyword arguments, and the
            selection of the data variable used when loading the data. The function is
            called when reloading the data. If using a data loader plugin, the function
            may be given as a string representing the loader name.
        auto_compute
            If `True` and the data is dask-backed, automatically compute the data if its
            size is below the threshold defined in options.
        source_replaced
            Notify tools that use this image as input. In the Manager, replacing
            the data always updates the status of dependent results.

        """
        install = (
            self.replace_source_data
            if source_replaced or self._in_manager
            else self._install_data
        )
        install(
            data,
            rad2deg=rad2deg,
            file_path=file_path,
            load_func=load_func,
            preparation_operations=preparation_operations,
            auto_compute=auto_compute,
            _file_backing=_file_backing,
        )

    def _install_data(
        self,
        data: xr.DataArray | npt.NDArray,
        rad2deg: bool | Iterable[str] = False,
        file_path: str | os.PathLike | None = None,
        load_func: _LoadFunc | None = None,
        preparation_operations: collections.abc.Sequence[ToolProvenanceOperation] = (),
        auto_compute: bool = True,
        *,
        source_replaced: bool = False,
        _file_backing: FileVersion | None = None,
        _file_call: FileReplayCall | None = None,
        _restore_file_checkpoint: bool = False,
        _keep_layout: bool = True,
    ) -> None:
        """Install a standalone array or a view staged by the graph or workspace."""
        input_resource_closer = (
            _repeatable_xarray_resource_closer(data)
            if isinstance(data, xr.DataArray)
            else None
        )
        if _file_backing is not None and isinstance(data, xr.DataArray):
            # Captured values can outlive their original file version.
            if not _restore_file_checkpoint or any(
                _needs_file_guard(variable)
                for variable in (data.variable, *data.coords.variables.values())
            ):
                _file_backing.verify()
            data = _guard_file_variables(data, _file_backing)
        prepared = _single_input(data, self)
        if not preparation_operations:
            preparation_operations = prepared.operations
        data_resource_closer = (
            _repeatable_xarray_resource_closer(prepared.data) or input_resource_closer
        )

        self._file_path = pathlib.Path(file_path) if file_path is not None else None

        self._load_func = _input_loader(load_func)
        self._load_preparation_operations = tuple(preparation_operations)

        if hasattr(self, "_array_slicer") and hasattr(self, "_data"):
            n_cursors_old = self.n_cursors
            self._close_data_resource_cache()
            self._data_resource_closer = None
            del self._data
            self.disconnect_axes_signals()
            self._clear_plot_data()
        else:
            n_cursors_old = 1

        data = prepared.data
        self._source_input_dtype = prepared.source_dtype
        self._source_input_layout = SourceLayout(data.name, data.dims)
        # Graph results and reloaded arrays already have the recorded units.
        radian_coords = _angle_coords(data, rad2deg)
        call = _file_call
        self._radian_coords = radian_coords if call is None else call.radian_coords
        if call is None and _file_backing is not None and not preparation_operations:
            resolved = _resolve_load_func(
                self._load_func,
                source_input_dtype=self._source_input_dtype,
                radian_coords=self._radian_coords,
            )
            if resolved is not None:
                call = resolved.replay_call()
        self._file_input = (
            None if _file_backing is None else _FileInput(_file_backing, call)
        )
        source = _display_source(
            data.copy(deep=False),
            radian_coords=radian_coords,
            auto_compute=auto_compute,
        )
        if data.chunks is not None and source.chunks is None:
            if self._file_path is not None:
                self._load_preparation_operations += (ComputeOperation(),)
            if data_resource_closer is not None:
                data_resource_closer()
                data_resource_closer = None

        self._data = (
            protected_data(source) if self._in_manager else source.copy(deep=False)
        )
        self._data_resource_closer = data_resource_closer
        self._obj_shares_data_values = True
        self._applied_func = None
        self._applied_filter = None
        self._applied_filter_data = None
        self._filter_preview = None
        self._set_accepted_filter(None, None)

        # Save color limits so we may restore them later
        cached_levels: tuple[float, float] | None = None
        if self.levels_locked:
            cached_levels = copy.deepcopy(self.levels)

        ndim_changed: bool = True
        cursors_reset: bool = True
        had_array_slicer = hasattr(self, "_array_slicer")
        secondary_plots_were_materialized = self._secondary_plots_materialized
        try:
            if had_array_slicer:
                if self._array_slicer._obj.ndim == _processed_ndim(self._data):
                    ndim_changed = False
                cursors_reset = self._array_slicer.set_array(
                    self._data, reset=True, copy_values=False, keep_layout=_keep_layout
                )

            else:
                self._array_slicer = erlab.interactive.imagetool.slicer.ArraySlicer(
                    self._data,
                    self,
                    protect_values=self._in_manager,
                    display_value_abs_limit=(
                        self._options_model.colors.max_rendered_abs_value
                    ),
                )
                logger.debug("Initialized ArraySlicer")
        except Exception:
            if self._in_manager:
                # Let the manager handle the exception
                raise
            erlab.interactive.utils.MessageDialog.critical(
                self, "Error", "An error occurred while setting data"
            )
            self._install_data(xr.DataArray(np.zeros((2, 2))))
            return

        while self.n_cursors != n_cursors_old:
            self.array_slicer.add_cursor(update=False)

        if had_array_slicer:
            # Only the plot connections were removed. The slicer survives Reload.
            self.connect_axes_signals()
        else:
            self.connect_signals()
        self.axis_inversions = self._normalized_axis_inversions(self.axis_inversions)
        if had_array_slicer and ndim_changed:
            self._secondary_plots_materialized = False
            if not secondary_plots_were_materialized:
                self._pending_plotitem_states = None
                self._pending_splitter_sizes = None

        if ndim_changed:
            if secondary_plots_were_materialized:
                materialized = self._secondary_plots_materialized
                self._ensure_secondary_plots()
                if materialized:
                    self.adjust_layout()
            else:
                self.adjust_layout()

        if self.current_cursor > self.n_cursors - 1:
            self.set_current_cursor(self.n_cursors - 1, update=False)
        if not self._update_delayed:
            self._emit_change(self.sigDataChanged)
            logger.debug("Data refresh triggered")

        # self.refresh_current()
        if not self._update_delayed:
            self.refresh_colormap()

        # Refresh colorbar and color limits
        self._colorbar.cb.setImageItem()
        self.lock_levels(self.levels_locked)
        if self.levels_locked and (cached_levels is not None) and (not cursors_reset):
            # If the levels were cached, restore them
            # This is needed if the data was reloaded and the levels were locked
            self.levels = cached_levels

        if self._pending_display is None or not self._pending_display.keep_history:
            self.flush_history()
        window = self.window()
        if (
            self._pending_display is None
            and self._file_path is not None
            and hasattr(window, "_sync_file_load_provenance")
            and hasattr(window, "_slicer_area")
        ):
            typing.cast("typing.Any", window)._sync_file_load_provenance()
        if source_replaced:
            self._notify_source_replaced()

    def _emit_change(self, signal: typing.Any, *args: object) -> None:
        if self._pending_display is None:
            signal.emit(*args)
        elif not self.signalsBlocked():
            # Reapplying a filter can replace the displayed source a second time.
            self._pending_display.signals[signal] = args

    def _data_restore_callback(self) -> Callable[[], None]:
        """Retain the original input order and accepted filter for rollback."""
        source, state = self._data, self.state
        view, filtered = self._recorded_filter, self._accepted_filter_data
        origin, loader = self._file_input, self._load_func
        radian_coords = self._radian_coords
        layout = self._source_input_layout
        steps, dtype = self._load_preparation_operations, self._source_input_dtype

        def restore() -> None:
            # The controls still show the accepted state.
            with QtCore.QSignalBlocker(self), QtCore.QSignalBlocker(self.array_slicer):
                self._install_data(source, auto_compute=False, source_replaced=True)
                if view is not None and filtered is not None:
                    self._apply_filter_result(
                        filtered, view.apply, update=False, view=view, accept=True
                    )
                self._set_state(state)
                self._file_input, self._load_func = origin, loader
                self._radian_coords = radian_coords
                self._source_input_layout = layout
                self._load_preparation_operations, self._source_input_dtype = (
                    steps,
                    dtype,
                )

        return restore

    @contextlib.contextmanager
    def _stage_data_change(
        self, *, keep_history: bool = False
    ) -> Iterator[Callable[[], None]]:
        """Keep changes private until the entire installation has succeeded."""
        if self._pending_display is not None:
            raise RuntimeError("This ImageTool is already receiving data.")
        pending = _PendingDisplay({}, keep_history=keep_history)

        def publish() -> None:
            if not erlab.interactive.utils.qt_is_valid(self):
                return
            if pending.clear_plots:
                self._clear_plot_data()
            # A source refresh already draws the accepted filter for every cursor.
            if self.sigDataChanged in pending.signals:
                pending.signals.pop(self.sigIndexChanged, None)
            for signal, args in pending.signals.items():
                if not erlab.interactive.utils.qt_is_valid(self):
                    break
                notify_after_commit(signal.emit, *args)

        self._pending_display = pending
        try:
            if not keep_history:
                self.end_history_group()
            undo, redo = self._prev_states.copy(), self._next_states.copy()
            revision = self._accepted_filter_revision
            try:
                yield publish
            except BaseException:
                self._discard_pending_history_entry()
                self._prev_states, self._next_states = undo, redo
                self._accepted_filter_revision = revision
                raise
        finally:
            self._pending_display = None

    def _notify_source_replaced(self) -> None:
        """Publish the source before its displayed values reach dependent windows."""
        self._emit_change(self.sigSourceDataChanged)
        self._emit_change(self.sigSourceDataReplaced, self._tool_source_parent_data())

    @_manager_command
    def replace_source_data(
        self,
        data: xr.DataArray | npt.NDArray,
        rad2deg: bool | Iterable[str] = False,
        file_path: str | os.PathLike | None = None,
        load_func: _LoadFunc | None = None,
        preparation_operations: collections.abc.Sequence[ToolProvenanceOperation] = (),
        auto_compute: bool = True,
        *,
        emit_edited: bool = False,
        _file_backing: FileVersion | None = None,
    ) -> None:
        """Replace the underlying source data and notify bound child tools.

        Parameters are the same as :meth:`set_data`, with the addition of
        ``emit_edited`` to indicate that the replacement should also be treated as a
        user edit for watcher propagation.
        """
        manager = self._manager_instance if self._in_manager else None
        if manager is not None:
            node = manager.node_from_slicer_area(self)
            if node is None:
                raise RuntimeError("The window closed before replacement")
            if _file_backing is not None:
                _file_backing.verify()
            prepared = _single_input(data, self)
            radian_coords = _angle_coords(prepared.data, rad2deg)
            source = _display_source(
                prepared.data, radian_coords=radian_coords, auto_compute=auto_compute
            )
            steps = tuple(preparation_operations) or prepared.operations
            if (
                file_path is not None
                and prepared.data.chunks is not None
                and source.chunks is None
            ):
                steps += (ComputeOperation(),)
            frame = replace(
                prepared,
                data=source,
                operations=steps,
                file_path=None if file_path is None else pathlib.Path(file_path),
                load_func=_input_loader(load_func),
                file_backing=_file_backing,
                radian_coords=radian_coords,
            )
            manager._operations.replace_frames(
                {node: frame},
                mode="independent" if file_path is not None else "replace",
            )
        else:
            self._install_data(
                data,
                rad2deg=rad2deg,
                _file_backing=_file_backing,
                file_path=file_path,
                load_func=load_func,
                preparation_operations=preparation_operations,
                auto_compute=auto_compute,
                source_replaced=True,
            )
        if emit_edited:
            self._emit_change(self.sigDataEdited)

    def _update_if_delayed(self) -> None:
        if self._update_delayed:
            self._update_delayed = False
            with self.history_suppressed(), self.link_sync_suppressed():
                for ax in self._materialized_axes():
                    ax.set_active_cursor(self.current_cursor)
                self._emit_change(self.sigDataChanged)
                logger.debug("Data refresh triggered (delayed)")

                self.refresh_colormap()

    def _set_stored_code_authorizer(
        self,
        authorize: Callable[[tuple[typing.Any, ...]], object | None] | None,
    ) -> None:
        """Set the document host callback for stored provenance execution."""
        self._stored_code_authorizer = authorize

    @property
    def reloadable(self) -> bool:
        """Check if the displayed data can be reloaded.

        Managed child ImageTools reload through the manager when they can refresh
        from a reloadable ancestor. Direct file-backed windows reload from their
        stored loader. Standalone ImageTools replay only provenance that does not
        contain stored code. Managed ImageTools can ask their document host to
        authorize stored code.

        Returns
        -------
        bool
            `True` if the data can be reloaded, `False` otherwise.
        """
        return self._reload_unavailable_reason() is None

    def _managed_reload_target(
        self,
    ) -> tuple[erlab.interactive.imagetool.manager.ImageToolManager, int | str] | None:
        manager = self._manager_instance if self._in_manager else None
        if manager is None or (target := manager.target_from_slicer_area(self)) is None:
            return None
        return manager, target

    @QtCore.Slot()
    def _request_disk_reload(self) -> None:
        if managed := self._managed_reload_target():
            manager, target = managed
            manager._lineage_controller.reload_selected(disk_targets=(target,))
        else:
            self.reload()

    def _direct_reloadable(self) -> bool:
        """Return whether direct file metadata can reload the current source."""
        if (
            self._file_path is None
            or not self._file_path.exists()
            or self._load_func is None
            or (
                not callable(self._load_func[0])
                and self._load_func[0] not in erlab.io.loaders
            )
        ):
            return False
        extension_status = self._direct_extension_loader_status()
        return extension_status is None or extension_status == "ready"

    def _direct_extension_loader_status(self) -> _CapabilityStatus | None:
        """Return the current state of the pinned direct loader, if applicable.

        A callable extension loader is not sufficient evidence that reload is safe.
        Its identified source must still be available and enabled. Managed windows
        use their manager's resolver so session-only approvals do not leak between
        manager instances.
        """
        if self._load_func is None:
            return None
        script_name, source_hash, loader_id = _extension_loader_identity(
            self._load_func[0]
        )
        if not (
            isinstance(script_name, str)
            and script_name
            and isinstance(source_hash, str)
            and source_hash
            and isinstance(loader_id, str)
            and loader_id
        ):
            return None
        manager = self._manager_instance if self._in_manager else None
        resolver = (
            _registered_script_capability_status
            if manager is None
            else manager._extensions.capability_status
        )
        return resolver(
            script_name,
            source_hash,
            "loader",
            loader_id,
        )

    def _provenance_reloadable(self) -> bool:
        """Return whether replay provenance can rebuild the displayed data from file."""
        manager = self._manager_instance if self._in_manager else None
        extension_status_resolver = (
            None if manager is None else manager._extensions.capability_status
        )
        return can_reload_without_trust(
            self.provenance_spec,
            extension_status_resolver=extension_status_resolver,
        ) or (
            self._stored_code_authorizer is not None
            and can_reload_with_trusted_code(
                self.provenance_spec,
                extension_status_resolver=extension_status_resolver,
            )
        )

    def _direct_reload_unavailable_reason(self) -> str | None:
        """Return why direct file metadata cannot reload, if it is relevant."""
        if self._file_path is None and self._load_func is None:
            return None
        if self._file_path is None:
            return (
                "This data has loader information but no recorded source file. "
                "Reopen the data from its file to enable reload."
            )
        if not self._file_path.exists():
            return (
                "The source file is not available:\n"
                f"{self._file_path}\n\n"
                "Reconnect the drive or restore the file, then try again."
            )
        if self._load_func is None:
            return (
                "This data has a recorded source file, but the loader information "
                "needed to read it is missing. Reopen the data from its file to "
                "enable reload."
            )
        loader = self._load_func[0]
        if not callable(loader) and loader not in erlab.io.loaders:
            return (
                f"The saved loader {loader!r} is not available in this ImageTool "
                "session. Reopen the data from its file with an available loader."
            )
        extension_status = self._direct_extension_loader_status()
        if extension_status is not None and extension_status != "ready":
            script_name = _extension_loader_identity(loader)[0]
            return (
                f"The loader from registered script {script_name!r} cannot run "
                f"because its status is {extension_status!r}. Review the script in "
                "ImageTool Manager, then try again."
            )
        return None

    def _provenance_reload_unavailable_reason(self) -> str | None:
        """Return why file provenance cannot reload, if it is relevant."""
        provenance_spec = self.provenance_spec
        if provenance_spec is None:
            return None
        manager = self._manager_instance if self._in_manager else None
        extension_status_resolver = (
            None if manager is None else manager._extensions.capability_status
        )
        source_status = file_load_source_status(
            provenance_spec,
            extension_status_resolver=extension_status_resolver,
        )
        if provenance_spec.kind == "file" or has_file_load_source(provenance_spec):
            load_source = provenance_spec.file_load_source
            if source_status == "no-file-load-source" or load_source is None:
                return (
                    "This data has file provenance, but it does not include the "
                    "source file needed for reload. Reopen the data from its file "
                    "to enable reload."
                )
            file_path = pathlib.Path(load_source.path)
            if source_status == "missing-file":
                return (
                    "The source file is not available:\n"
                    f"{file_path}\n\n"
                    "Reconnect the drive or restore the file, then try again."
                )
            replay_call = load_source.replay_call
            if source_status == "no-replay-call" or replay_call is None:
                return (
                    "This data has file provenance, but the loader information "
                    "needed to read it is missing. Reopen the data from its file "
                    "to enable reload."
                )
            if source_status == "missing-loader":
                return (
                    f"The saved loader {replay_call.target!r} is not available "
                    "in this ImageTool session. Reopen the data from its file "
                    "with an available loader."
                )
            if source_status == "extension-disabled":
                return (
                    f"The registered script {replay_call.target!r} is disabled. "
                    "Enable it in ImageTool Manager, then try again."
                )
            if source_status == "extension-approval-required":
                return (
                    f"The registered script {replay_call.target!r} is not approved. "
                    "Review it in ImageTool Manager, then try again."
                )
            if source_status == "extension-missing-source":
                return (
                    f"The registered script {replay_call.target!r} is not available. "
                    "Register or locate it in ImageTool Manager, then try again."
                )
            if source_status == "extension-missing-capability":
                return (
                    f"The registered script {replay_call.target!r} does not provide "
                    "loader "
                    f"{replay_call.capability_id!r}."
                )
            if source_status == "extension-hash-mismatch":
                return (
                    f"The registered script {replay_call.target!r} changed after "
                    "this provenance was recorded. Restore matching contents in "
                    "ImageTool Manager, then try again."
                )
            if source_status == "extension-unsupported-api":
                return (
                    f"The loader from registered script {replay_call.target!r} uses "
                    "an unsupported extension API version."
                )
            if source_status == "extension-validation-failed":
                return (
                    f"The loader from registered script {replay_call.target!r} could "
                    "not be validated. Open Manage Extensions in ImageTool Manager "
                    "for details."
                )
            if provenance_spec.kind == "file":
                return None
        if can_reload_without_trust(
            provenance_spec,
            extension_status_resolver=extension_status_resolver,
        ):
            return None
        if provenance_requires_code_trust(provenance_spec):
            if (
                self._stored_code_authorizer is not None
                and can_reload_with_trusted_code(
                    provenance_spec,
                    extension_status_resolver=extension_status_resolver,
                )
            ):
                return None
            if can_reload_with_trusted_code(
                provenance_spec,
                extension_status_resolver=extension_status_resolver,
            ):
                return (
                    "This data includes recorded code that standalone ImageTool "
                    "does not execute. Open it in ImageTool Manager to review the "
                    "code and reload the data."
                )
            return (
                "This data was created from recorded script steps that cannot "
                "be reloaded automatically from the saved provenance. Reopen "
                "or recreate it from reloadable inputs to enable reload."
            )
        if provenance_spec.kind == "script":
            return (
                "This data was created from recorded script steps that cannot be "
                "reloaded automatically from the saved provenance. Reopen or "
                "recreate it from reloadable inputs to enable reload."
            )
        return None

    def _local_reload_unavailable_reason(self) -> str | None:
        """Return why this slicer area cannot reload without manager routing."""
        provenance_spec = self.provenance_spec
        if (
            provenance_spec is not None
            and provenance_requires_code_trust(provenance_spec)
            and self._stored_code_authorizer is None
        ):
            return self._provenance_reload_unavailable_reason()
        if self._direct_reloadable() or self._provenance_reloadable():
            return None
        reason = self._direct_reload_unavailable_reason()
        if reason is not None:
            return reason
        reason = self._provenance_reload_unavailable_reason()
        if reason is not None:
            return reason
        return (
            "This data was not opened from a reloadable file or recorded input. "
            "Reopen it from a file, or recreate it from reloadable ImageTool "
            "inputs, to enable reload."
        )

    def _reload_unavailable_reason(self) -> str | None:
        """Return why Reload Data cannot run, or `None` when reload is available."""
        if managed := self._managed_reload_target():
            manager, target = managed
            return manager._reload_unavailable_reason_for_target(target)
        return self._local_reload_unavailable_reason()

    def _fetch_for_reload(
        self, backing: FileVersion | None = None, *, call: FileReplayCall | None = None
    ) -> xr.DataArray:
        file_path = self._file_path
        load_func = self._load_func
        if file_path is None or load_func is None:
            raise RuntimeError("Data cannot be reloaded")

        func = (
            load_func[0]
            if callable(load_func[0])
            else erlab.io.loaders[load_func[0]].load
        )
        reloaded = typing.cast(
            "xr.DataArray | xr.Dataset | xr.DataTree",
            _read_versioned_file(func, file_path, load_func[1], backing),
        )
        data, selection = _select_loaded_file_data(
            reloaded,
            call or load_func[2],
            backing=backing,
        )
        if selection != load_func[2]:
            self._load_func = (load_func[0], load_func[1], selection)
        return data

    def _fetch_for_provenance_reload(
        self,
        provenance_spec: ToolProvenanceSpec | None = None,
        *,
        authorize: Callable[[tuple[typing.Any, ...]], object | None] | None = None,
    ) -> xr.DataArray:
        """Replay file-rooted provenance and return the active displayed data."""
        if provenance_spec is None:
            provenance_spec = self.provenance_spec
        if provenance_spec is None:
            raise RuntimeError("Data cannot be reloaded from provenance")
        load_source = provenance_spec.file_load_source
        manager = self._manager_instance if self._in_manager else None
        extension_status_resolver = (
            None if manager is None else manager._extensions.capability_status
        )
        source_status = file_load_source_status(
            provenance_spec,
            extension_status_resolver=extension_status_resolver,
        )
        if load_source is not None and source_status == "missing-file":
            raise FileNotFoundError(pathlib.Path(load_source.path))
        reloadable = (
            can_reload_without_trust(
                provenance_spec,
                extension_status_resolver=extension_status_resolver,
            )
            if authorize is None
            else can_reload_with_trusted_code(
                provenance_spec,
                extension_status_resolver=extension_status_resolver,
            )
        )
        if not reloadable:
            raise RuntimeError("Data cannot be reloaded from provenance")
        routine_source = (
            None if manager is None else manager._extensions.execution.routine_source
        )
        extension_loader_executor = (
            None if manager is None else manager._extensions.replay_loader
        )
        if provenance_spec.kind == "file":
            return replay_file_provenance(
                provenance_spec,
                routine_source=routine_source,
                extension_loader_executor=extension_loader_executor,
                authorize=authorize,
            )
        if provenance_spec.kind == "script":
            return replay_script_provenance(
                provenance_spec,
                {},
                routine_source=routine_source,
                extension_loader_executor=extension_loader_executor,
                authorize=authorize,
            )
        raise RuntimeError("Data cannot be reloaded from provenance")

    def _fetch_reload_data(
        self,
        *,
        authorize: Callable[[tuple[typing.Any, ...]], object | None] | None = None,
    ) -> tuple[xr.DataArray, dict[str, typing.Any], ToolProvenanceSpec | None]:
        """Prepare data, file metadata and any new history before publication."""
        spec = self.provenance_spec
        if spec is not None:
            needs_approval = provenance_requires_code_trust(spec)
            if needs_approval and authorize is None:
                raise RuntimeError(
                    "Recorded code requires authorization from ImageTool Manager"
                )
            if (
                needs_approval
                or spec.kind == "script"
                or spec.steps
                or not self._direct_reloadable()
            ) and self._provenance_reloadable():
                history = (
                    spec._recording.for_reload()
                    if spec._recording is not None
                    else None
                )
                data = self._fetch_for_provenance_reload(
                    history or spec, authorize=authorize
                )
                return data, {}, history
        if self._direct_reloadable():
            kwargs: dict[str, typing.Any] = {"file_path": self._file_path}
            version = None
            if self._file_path is not None and self._load_func is not None:
                version = _capture_loader_file(
                    self._file_path, self._load_func[0], self._load_func[1]
                )
                if version is not None:
                    kwargs["_file_backing"] = version
            source = spec.file_load_source if spec is not None else None
            call = source.replay_call if source is not None else None
            data = self._fetch_for_reload(version, call=call)
            # Fetching resolves a saved positional selection against the opened file.
            kwargs["load_func"] = self._load_func
            if call is not None and call.selection.kind != "parsed_index":
                kwargs["_file_call"] = call
            return data, kwargs, None
        raise RuntimeError("Data cannot be reloaded")

    def _reload(self) -> bool:
        """Reload the displayed data and return whether the reload succeeded."""
        if managed := self._managed_reload_target():
            manager, target = managed
            return manager._reload_source_chain_for_child(
                manager._node_for_target(target).uid
            )
        return self._reload_local()

    def _reload_local(self) -> bool:
        """Read this window's own file or a standalone saved calculation."""
        manager = self._manager_instance if self._in_manager else None
        direct_reloadable = self._direct_reloadable()
        provenance_spec = self.provenance_spec
        if (
            provenance_spec is not None
            and provenance_requires_code_trust(provenance_spec)
            and self._stored_code_authorizer is None
        ):
            return False
        authorization_blocked = False

        def authorize(entries: tuple[typing.Any, ...]) -> object | None:
            nonlocal authorization_blocked
            if self._stored_code_authorizer is None:
                authorization_blocked = True
                return None
            capability = self._stored_code_authorizer(entries)
            authorization_blocked = capability is None
            return capability

        execution_authorizer = (
            authorize
            if provenance_spec is not None
            and provenance_requires_code_trust(provenance_spec)
            and self._stored_code_authorizer is not None
            else None
        )
        if direct_reloadable or self._provenance_reloadable():
            try:
                replay_capture = (
                    contextlib.nullcontext(None)
                    if manager is None
                    else manager._extensions.execution.capture_replay_sources()
                )
                with replay_capture as publication:
                    data, kwargs, history = self._fetch_reload_data(
                        authorize=execution_authorizer
                    )
                    if publication is not None:
                        publication.require_current_for_publication()
                    window = typing.cast(
                        "erlab.interactive.imagetool.ImageTool", self.window()
                    )
                    self._source_reload_in_progress = True
                    try:
                        if history is not None:
                            window.set_provenance_spec(history)
                        self._replace_reload_data(data, kwargs)
                    except BaseException:
                        if history is not None:
                            window.set_provenance_spec(provenance_spec)
                        raise
                    finally:
                        self._source_reload_in_progress = False
                    if publication is not None:
                        publication.publish()
            except Exception:
                if authorization_blocked:
                    return False
                erlab.interactive.utils.MessageDialog.critical(
                    self, "Error", "An error occurred while reloading data."
                )
                return False
            return True
        return False

    def _replace_reload_data(
        self,
        data: xr.DataArray,
        kwargs: dict[str, typing.Any],
    ) -> None:
        """Replace source data during reload and reapply the accepted filter."""
        if data.chunks is not None and ChunkOperation.is_final_step(
            self.provenance_spec
        ):
            kwargs = {**kwargs, "auto_compute": False}
        accepted_filter_operation = self._accepted_filter_provenance_operation
        if accepted_filter_operation is None:
            self._install_data(data, source_replaced=True, **kwargs)
            return

        view = self._replacement_filter(accepted_filter_operation, data)
        filtered = self._filter_operation_result_for_replacement(
            data,
            accepted_filter_operation,
        )
        self._install_data(data, **kwargs)
        self._emit_change(self.sigSourceDataChanged)
        self._apply_filter_result(
            filtered,
            view.apply,
            view=view,
            accept=True,
            emit_edited=True,
        )

    @QtCore.Slot()
    def reload(self) -> None:
        """Reload the displayed data from recorded source information.

        Shows an explanation if the data cannot be reloaded. If an error occurs
        while reloading the data, a message is shown to the user.

        .. versionchanged:: 3.24.0

           User-triggered reload now explains why reload is unavailable instead
           of silently doing nothing.

        See Also
        --------
        :attr:`reloadable`
        """
        reason = self._reload_unavailable_reason()
        if reason is not None:
            erlab.interactive.utils._show_reload_unavailable_dialog(self, reason)
            return
        self._reload()

    def update_values(
        self, values: npt.NDArray | xr.DataArray, update: bool = True
    ) -> None:
        """Update only the values of the data.

        The coords and shape of the data array are not changed.

        Parameters
        ----------
        values
            The new values to be set. If a `xarray.DataArray` is given, the dimensions
            must match the current data array. If a `numpy.ndarray` is given, the shape
            must match the current data array. Note that if the user has transposed the
            current data array, passing a `numpy.ndarray` with the original shape will
            fail.
        update
            If `True`, the plots are updated after setting the new values.

        Note
        ----
        This method only checks for matching dimension name and shape, and does not
        check for equal coordinate values.

        """
        if isinstance(values, xr.DataArray):
            if self._rendered_data.ndim != values.ndim:
                raise ValueError("DataArray dimensions do not match")
            if set(self._rendered_data.dims) != set(values.dims):
                raise ValueError("DataArray dimensions do not match")

            if self._rendered_data.dims != values.dims:
                values = values.transpose(*self._rendered_data.dims)
            if self._rendered_data.shape != values.shape:
                raise ValueError("DataArray shape does not match")

            values = values.values
        elif self._rendered_data.shape != values.shape:
            raise ValueError(
                "Data shape does not match. Array is "
                f"{self._rendered_data.shape} but {values.shape} given"
            )
        accepted = self._accepted_filter_data
        shares_accepted = (
            accepted is not None
            and accepted.chunks is None
            and self._rendered_data.chunks is None
            and np.may_share_memory(self._rendered_data.data, accepted.data)
        )
        self._applied_filter_data = None
        self._filter_preview = None
        if (
            not self._obj_shares_data_values
            and self._rendered_data.chunks is None
            and not shares_accepted
            and self._rendered_data.data.flags.writeable
        ):
            self._rendered_data[:] = values
        else:
            # Copy replacement values once when the old renderer shares source or
            # committed filter data. Do not copy old values only to overwrite them.
            replacement = (
                _immutable_values(np.asarray(values, dtype=self._rendered_data.dtype))
                if self._in_manager
                else np.array(values, dtype=self._rendered_data.dtype, copy=True)
            )
            self._clear_plot_data()
            self._replace_data_values(self._rendered_data, replacement)
        self._obj_shares_data_values = False
        self.array_slicer.clear_val_cache()

        if update:  # pragma: no branch
            self.array_slicer.clear_val_cache()
            self.refresh_all(only_plots=True)

            # This will update colorbar limits if visible
            self.lock_levels(self.levels_locked)

    def displayed_provenance_spec(
        self,
        base_spec: ToolProvenanceSpec | None = None,
    ) -> ToolProvenanceSpec | None:
        """Return provenance for the currently displayed data values."""
        if base_spec is None:
            base_spec = self.provenance_spec
        view = self._recorded_filter
        if view is None:
            return base_spec
        steps = view.steps(self._public_source_dims_for_current_layout())
        if base_spec is not None and (history := base_spec._recording):
            return history.append(steps, "derived")
        return compose_full_provenance(base_spec, full_data(*steps))

    def apply_func(
        self,
        func: Callable[[xr.DataArray], xr.DataArray] | None,
        update: bool = True,
        *,
        operation: (ToolProvenanceOperation | None) = None,
        emit_edited: bool = False,
        preview: bool = True,
    ) -> None:
        """Apply a function to the data.

        The function must accept the data as the first argument and return a new
        DataArray. The returned DataArray must have the same dimensions and coordinates
        as the original data.

        This preview-only action is not recorded in the history, and the source data
        remains unchanged. Accepted filters must use :meth:`apply_filter_operation`.
        Only one preview function can be applied at a time.

        Parameters
        ----------
        func
            The function to apply to the data. if None, the data is restored.
        update
            If `True`, the plots are updated after setting the new values.
        operation
            Deprecated. Accepted filters must use :meth:`apply_filter_operation`.
        emit_edited
            If `True`, emit edit and source-change signals after updating the preview.
        preview
            Must be `True`. The argument is kept for existing internal callers.

        """
        if operation is not None:
            raise ValueError(
                "Use apply_filter_operation() for operation-backed filters"
            )
        if not preview:
            raise ValueError("apply_func() is preview-only")
        self._apply_filter_func(
            func,
            update=update,
            accept=False,
            emit_edited=emit_edited,
        )

    def _apply_filter_func(
        self,
        func: Callable[[xr.DataArray], xr.DataArray] | None,
        update: bool = True,
        *,
        accept: bool = False,
        emit_edited: bool = False,
    ) -> None:
        if func is None:
            self._applied_func = None
            self._applied_filter = None
            self._restore_obj_from_source(update=update)
            had_filter = self._accepted_filter_data is not None
            if accept:
                self._set_accepted_filter(None, None)
            self._notify_filter_change(
                accepted=accept and had_filter, edited=emit_edited
            )
            return

        filtered = self._filtered_data_for_display(func)
        self._apply_filter_result(
            filtered,
            func,
            update=update,
            accept=accept,
            emit_edited=emit_edited,
        )

    def _apply_filter_result(
        self,
        filtered: xr.DataArray,
        func: Callable[[xr.DataArray], xr.DataArray],
        update: bool = True,
        *,
        view: DisplayFilter | None = None,
        accept: bool = False,
        emit_edited: bool = False,
    ) -> None:
        if filtered is not self._applied_filter_data:
            if self._in_manager:
                filtered = protected_data(filtered)
            elif (
                filtered.chunks is None
                and self._data.chunks is None
                and np.may_share_memory(filtered.data, self._data.data)
            ):
                filtered = filtered.copy(deep=False, data=filtered.data.copy())
            display_data = filtered
            if filtered.chunks is None and filtered.dtype != self._rendered_data.dtype:
                display_data = filtered.astype(self._rendered_data.dtype)
            self._clear_plot_data()
            self.array_slicer.set_array(
                self._restore_public_source_layout(display_data),
                reset=False,
                copy_values=False,
                preserve_dims=tuple(filtered.dims),
            )
            self._obj_shares_data_values = False
            if update:
                self.array_slicer.clear_val_cache()
                self.refresh_all(only_plots=True)
                self.lock_levels(self.levels_locked)
        self._applied_func = func
        self._applied_filter = view
        self._applied_filter_data = filtered.copy(deep=False)
        self._filter_preview = None
        if accept:
            self._set_accepted_filter(view, filtered.copy(deep=False))
        self._notify_filter_change(accepted=accept, edited=emit_edited)

    def _notify_filter_change(self, *, accepted: bool, edited: bool) -> None:
        if edited or (accepted and self._in_manager):
            self._emit_change(
                self.sigSourceDataReplaced, self._tool_source_parent_data()
            )
        if edited:
            self._emit_change(self.sigDataEdited)

    def _accept_display_filter(
        self,
        operation: ToolProvenanceOperation | DisplayFilter | None,
        *,
        reuse_preview: bool = False,
        update: bool = True,
        emit_edited: bool = True,
    ) -> None:
        """Accept a filter or reset the view in a single undo step."""
        view = None
        if operation is not None:
            view = (
                operation
                if isinstance(operation, DisplayFilter)
                else DisplayFilter(operation, self._data.dims)
            )
        elif self._recorded_filter is None:
            # Deselecting all axes after a preview leaves the source current.
            if self._applied_func is not None:
                self._apply_filter_func(None, update=update)
            return

        manager = self._manager_instance if self._in_manager else None
        if (
            manager is not None
            and (node := manager.node_from_slicer_area(self)) is not None
        ):
            manager._operations.submit_filters(
                {node.uid: view}, update=update, emit_edited=emit_edited
            )
            return
        result = None
        if view is not None:
            if reuse_preview and self._applied_filter == view:
                result = self._applied_filter_data
            if result is None:
                result = self._filter_operation_result_for_data(
                    self._data, view, tuple(self._rendered_data.dims)
                )
        with self._stage_display_filter(view, result, update=update) as publish:
            pass
        publish()
        self._notify_filter_change(accepted=True, edited=emit_edited)

    @contextlib.contextmanager
    def _stage_display_filter(
        self,
        view: DisplayFilter | None,
        result: xr.DataArray | None,
        *,
        update: bool = True,
    ) -> Iterator[Callable[[], None]]:
        """Stage the rendered filter and undo entry without notifying other windows."""
        if (view is None) != (result is None):
            raise ValueError("A filter and its result must be staged together")
        previous = self._applied_filter_data
        func, previous_view = self._applied_func, self._applied_filter
        accepted = self._recorded_filter, self._accepted_filter_data
        with self._stage_data_change() as publish:
            try:
                if view is None:
                    self._apply_filter_func(None, update=update)
                elif result is not None:
                    self._apply_filter_result(
                        result, view.apply, view=view, update=update
                    )
                self.record_history_mutation(
                    None,
                    lambda: self._set_accepted_filter(view, self._applied_filter_data),
                )
                yield publish
            except BaseException:
                self._recorded_filter, self._accepted_filter_data = accepted
                if previous is None or func is None:
                    self._apply_filter_func(None)
                else:
                    self._apply_filter_result(previous, func, view=previous_view)
                raise

    def apply_filter_operation(
        self,
        operation: (ToolProvenanceOperation | None),
        update: bool = True,
        *,
        emit_edited: bool = False,
        preview: bool = False,
    ) -> None:
        """Apply an operation-backed reversible display filter."""
        # Frozen operations can contain caller-owned mappings. The rendered
        # values and the accepted calculation must use the same arguments.
        operation = copy.deepcopy(operation)
        if not preview and self._in_manager:
            self._accept_display_filter(
                operation, update=update, emit_edited=emit_edited
            )
            return
        if operation is None:
            self._apply_filter_func(
                None,
                update=update,
                accept=not preview,
                emit_edited=emit_edited,
            )
            return
        self._apply_recorded_filter(
            DisplayFilter(operation, self._data.dims),
            update=update,
            emit_edited=emit_edited,
            preview=preview,
        )

    def _apply_recorded_filter(
        self, view: DisplayFilter, *, update: bool, emit_edited: bool, preview: bool
    ) -> None:
        candidate = None
        if (
            preview
            and self._in_manager
            and (manager := self._manager_instance) is not None
            and (node := manager.node_from_slicer_area(self)) is not None
        ):
            candidate = manager._operations.preview_filter(node, view)
        dims = tuple(self._rendered_data.dims)
        filtered = (
            self._normalize_filter_result_for_dims(candidate.data, dims)
            if candidate is not None
            else self._filter_operation_result_for_data(self._data, view, dims)
        )
        self._apply_filter_result(
            filtered,
            view.apply,
            update=update,
            view=view,
            accept=not preview,
            emit_edited=emit_edited,
        )
        self._filter_preview = candidate

    def set_manual_limits(self, manual_limits: dict[str, list[float]]) -> None:
        """Set manual limits for the axes.

        Replaces the current manual limits with the given limits dictionary and updates
        all child axes accordingly.
        """
        valid_dims = set(self._rendered_data.dims)
        self.manual_limits = {
            dim: copy.deepcopy(limits)
            for dim, limits in manual_limits.items()
            if dim in valid_dims
        }
        for ax in self._materialized_axes():
            ax.update_manual_range()

    def _normalized_axis_inversions(
        self, axis_inversions: Mapping[str, bool] | None
    ) -> dict[str, bool]:
        if axis_inversions is None:
            return {}
        valid_dims = {str(dim) for dim in self._rendered_data.dims}
        return {
            str(dim): True
            for dim, inverted in axis_inversions.items()
            if bool(inverted) and str(dim) in valid_dims
        }

    def _axis_inversions_from_plotitem_states(
        self, plotitem_states: list[PlotItemState] | None
    ) -> dict[str, bool]:
        if plotitem_states is None:
            return {}
        axis_inversions: dict[str, bool] = {}
        for ax, plotitem_state in zip(self.axes, plotitem_states, strict=False):
            for dim, key in zip(
                ax.axis_dims_uniform, ("vb_x_inverted", "vb_y_inverted"), strict=True
            ):
                if dim is not None and bool(plotitem_state.get(key, False)):
                    axis_inversions[dim] = True
        return axis_inversions

    def apply_axis_inversions(self) -> None:
        for ax in self._materialized_axes():
            ax.update_axis_inversions()

    @link_slicer
    @record_history
    def set_axis_inverted(self, dim: str, inverted: bool) -> None:
        valid_dims = {str(dim_name) for dim_name in self._rendered_data.dims}
        if dim not in valid_dims:
            return
        if bool(self.axis_inversions.get(dim, False)) == inverted:
            return

        if inverted:
            self.axis_inversions[dim] = True
        else:
            self.axis_inversions.pop(dim, None)
        self.apply_axis_inversions()

    def propagate_limit_change(self, axes: ItoolPlotItem) -> None:
        """Propagate manual limits changes to all linked slicers.

        Called when the limits of a child axes are changed by the user.

        This method first propagates the limits to all linked slicers (if any), and then
        triggers the update of the manual limits for all other axes. This ensures that
        all plots share the same limits for a given dimension.
        """
        # Apply current manual limits to all linked slicers
        if self._linking_proxy is not None:
            for target in self._linking_proxy.children.difference({self}):
                target.set_manual_limits(self.manual_limits)

        # Set manual limits for all other axes
        for ax in self._materialized_axes():
            if ax is not axes:
                ax.update_manual_range()
        self._sync_managed_workspace_manual_limits()

    def make_slice_dict(self) -> dict[Hashable, slice]:
        """Create a dictionary of slices for current manual limits.

        Returns
        -------
        dict
            A dictionary mapping dimension names to slices.
        """
        slice_dict: dict[Hashable, slice] = {}
        for k, v in self.manual_limits.items():
            if k not in self._rendered_data.dims:
                continue
            ax_idx = self._rendered_data.dims.index(k)
            start, end = min(v), max(v)
            if self.array_slicer.incs_uniform[ax_idx] < 0:
                start, end = end, start
            slice_dict[k] = slice(start, end)
        return slice_dict

    @property
    def watched_data_name(self) -> str | None:
        """Get the name of the watched data variable.

        Only applicable if in an ImageTool Manager and the data is linked to a watched
        variable in a notebook. Returns None if otherwise.
        """
        if self._in_manager:
            manager = self._manager_instance
            if manager:  # pragma: no branch
                wrapper = manager.wrapper_from_slicer_area(self)
                if wrapper:  # pragma: no branch
                    return wrapper._watched_varname
        return None

    @property
    def data_chunked(self) -> bool:
        """Check if the data is chunked (backed by dask).

        Returns
        -------
        bool
            `True` if the data is chunked, `False` otherwise.
        """
        return self._data.chunks is not None

    @property
    def data_file_backed(self) -> bool:
        """Check if non-dask data is still lazily backed by a file."""
        sources = [self._data.encoding.get("source")]
        sources.extend(
            coord.encoding.get("source") for coord in self._data.coords.values()
        )
        return (
            self._data.chunks is None
            and not isinstance(self._data.variable._data, (np.ndarray, np.generic))
            and any(isinstance(value, (str, bytes, os.PathLike)) for value in sources)
        )

    @property
    def data_loadable(self) -> bool:
        """Check if the data can be explicitly loaded into memory."""
        return self.data_chunked or self.data_file_backed

    @QtCore.Slot()
    def _compute_chunked(self) -> None:
        """Load lazy data into memory.

        This method computes or loads the entire data array when it is dask-backed or
        lazily backed by a file.
        """
        if self.data_loadable:
            try:
                with erlab.interactive.utils.wait_dialog(self, "Computing…"):
                    self._change_calculation_layout(ComputeOperation())
            except Exception as exc:
                erlab.interactive.utils.MessageDialog.critical(
                    self,
                    "Cannot Load Data Into Memory",
                    str(exc),
                    "Check that the source is available and the array fits in memory.",
                )

    @QtCore.Slot()
    def _edit_chunks(self) -> None:
        """Open a dialog to set chunk sizes."""
        dlg = erlab.interactive.utils.ChunkEditDialog(self._data, parent=self)
        if dlg.exec() == QtWidgets.QDialog.DialogCode.Accepted:
            self._set_chunks(dlg.result_chunks)

    @QtCore.Slot()
    def _auto_chunk(self) -> None:
        """Call ``.chunk("auto")`` on the underlying DataArray."""
        self._set_chunks("auto")

    def _set_chunks(self, chunks) -> None:
        """Set the chunk size of the underlying data.

        Parameters
        ----------
        chunks
            Chunk size to set. Passed to :meth:`xarray.DataArray.chunk`.
        """
        try:
            with erlab.interactive.utils.wait_dialog(self, "Setting Chunks…"):
                self._change_calculation_layout(ChunkOperation.capture(chunks))
        except Exception as exc:
            erlab.interactive.utils.MessageDialog.critical(
                self,
                "Cannot Set Chunks",
                str(exc),
                "Check the source and make sure the chunks cover each dimension.",
            )

    def _change_calculation_layout(
        self, operation: ComputeOperation | ChunkOperation
    ) -> None:
        manager = self._manager_instance if self._in_manager else None
        node = None if manager is None else manager.node_from_slicer_area(self)
        if manager is not None and node is not None:
            manager._operations.change_calculation_layout(node, operation)
        else:
            spec = self.provenance_spec or full_data()
            self._install_calculation_layout(operation.apply(self._data))
            window = self.window()
            if isinstance(window, erlab.interactive.imagetool.ImageTool):
                window.set_provenance_spec(spec.append_operations(operation))
        self._emit_change(self.sigDataBackingChanged)

    def _install_calculation_layout(
        self, data: xr.DataArray, *, restore_filter: bool = True
    ) -> None:
        state = self.state
        if not restore_filter:
            # The graph has already evaluated the filter on the new layout.
            state.pop("filter_operation", None)
        if data.dims != self._data.dims:
            data = data.transpose(*self._data.dims, transpose_coords=True)
        self._install_data(data, auto_compute=False)
        self.state = state

    @QtCore.Slot(int, int)
    @_manager_command
    @link_slicer
    @record_history
    def swap_axes(self, ax1: int, ax2: int) -> LinkSyncResult | None:
        manager = self._manager_instance if self._in_manager else None
        if (
            manager is None
            or manager.node_from_slicer_area(self) is None
            or any(
                self.array_slicer.physical_dims[i] not in self._data.dims
                for i in (ax1, ax2)
            )
        ):
            self.array_slicer.swap_axes(ax1, ax2)
            return None

        from erlab._provenance._operations import TransposeOperation

        source_axes = tuple(self.data.dims)
        pending = self._pending_history_entry
        linked = not self._link_sync_suppressed and (
            pending is None or pending.transaction_id is not None
        )
        if linked and self._managed_link_sync_enabled(color=False):
            manager._workspace_controller.loading.pending._materialize_linked_windows(
                self
            )
        peers = tuple(self.linked_slicers) if linked else ()
        targets = []
        for area in (self, *peers):
            peer = manager.node_from_slicer_area(area)
            if peer is None:
                continue
            first = SlicerLinkProxy.convert_axis(source_axes, area, ax1)
            second = SlicerLinkProxy.convert_axis(source_axes, area, ax2)
            if first is None or second is None:
                continue
            order = list(area.array_slicer.physical_dims)
            order[first], order[second] = order[second], order[first]
            dims = area._public_source_dims_for_current_layout(order)
            change = area._stage_axis_change(
                order, pending, keep_pending=self._history_group_active
            )
            targets.append((peer, TransposeOperation(dims=dims), change))
        manager._operations.apply_layout(targets)
        return LinkSyncResult(sync=False)

    @QtCore.Slot()
    def transpose_main_image(self) -> None:
        self.swap_axes(0, 1)

    @QtCore.Slot(int, int, bool)
    @link_slicer(indices=True)
    @record_history
    def set_index(
        self, axis: int, value: int, update: bool = True, cursor: int | None = None
    ) -> None:
        if cursor is None:
            cursor = self.current_cursor
        self.array_slicer.set_index(cursor, axis, value, update)

    @QtCore.Slot(int, int, bool)
    @link_slicer(indices=True, steps=True)
    @record_history
    def step_index(
        self, axis: int, value: int, update: bool = True, cursor: int | None = None
    ) -> None:
        if cursor is None:  # pragma: no branch
            cursor = self.current_cursor
        self.array_slicer.step_index(cursor, axis, value, update)

    @QtCore.Slot(int, int, bool)
    @link_slicer(indices=True, steps=True)
    @record_history
    def step_index_all(self, axis: int, value: int, update: bool = True) -> None:
        for i in range(self.n_cursors):
            self.array_slicer.step_index(i, axis, value, update)

    @QtCore.Slot(int, float, bool, bool)
    @link_slicer
    @record_history
    def set_value(
        self,
        axis: int,
        value: float,
        update: bool = True,
        uniform: bool = False,
        cursor: int | None = None,
    ) -> list[int | None]:
        if cursor is None:  # pragma: no branch
            cursor = self.current_cursor
        axes = self.array_slicer.set_value(
            cursor, axis, value, update=False, uniform=uniform
        )
        if axes and update:
            self.sigIndexChanged.emit(cursor, tuple(axes))
        sync_arguments = None
        if axes:
            sync_arguments = {
                "value": self.array_slicer.get_value(cursor, axis, uniform=uniform)
            }
        return LinkSyncResult(axes, sync=bool(axes), arguments=sync_arguments)

    @QtCore.Slot(int, int, bool)
    @link_slicer(indices=True, steps=True)
    @record_history
    def set_bin(
        self, axis: int, value: int, update: bool = True, cursor: int | None = None
    ) -> None:
        if cursor is None:  # pragma: no branch
            cursor = self.current_cursor
        new_bins: list[int | None] = [None] * self._rendered_data.ndim
        new_bins[axis] = value
        self.array_slicer.set_bins(cursor, new_bins, update)

    @QtCore.Slot(int, int, bool)
    @link_slicer(indices=True, steps=True)
    @record_history
    def set_bin_all(self, axis: int, value: int, update: bool = True) -> None:
        new_bins: list[int | None] = [None] * self._rendered_data.ndim
        new_bins[axis] = value
        for c in range(self.n_cursors):
            self.array_slicer.set_bins(c, new_bins, update)

    def make_cursors(
        self, colors: Iterable[QtGui.QColor | str], *, update: bool = True
    ) -> None:
        """Create cursors with the specified colors.

        Used when restoring the state of the slicer. All existing cursors are removed.
        """
        colors = list(colors)
        if len(colors) == 1 and self.n_cursors == 1:
            # Fast path for state restore. Avoid recreating the only cursor because it
            # is expensive and can be flaky on some Qt backends.
            color = pg.mkColor(colors[0])
            self.cursor_colors[0] = color
            for ax in self._materialized_axes():
                ax.set_cursor_colors(self.cursor_colors)
            if update:
                self.refresh_all()
            return

        while self.n_cursors > 1:
            self.remove_cursor(0, update=False)

        for clr in colors:
            self.add_cursor(color=clr, update=False)

        self.remove_cursor(0, update=False)
        if update:
            self.refresh_all()

    @QtCore.Slot()
    @QtCore.Slot(object)
    @link_slicer
    @record_history
    def add_cursor(
        self, color: QtGui.QColor | str | None = None, *, update: bool = True
    ) -> None:
        self.array_slicer.add_cursor(self.current_cursor, update=False)
        if color is None:
            self.cursor_colors.append(self.color_for_cursor(self.n_cursors - 1))
        else:
            self.cursor_colors.append(QtGui.QColor(color))

        self.current_cursor = self.n_cursors - 1
        for ax in self._materialized_axes():
            ax.add_cursor(update=False)
        if update:
            self._colorbar.cb.level_change()  # <- why is this required?
            self.refresh_current()
            self.sigCursorCountChanged.emit(self.n_cursors)
            self.sigCurrentCursorChanged.emit(self.current_cursor)

    @QtCore.Slot(int)
    @link_slicer
    @record_history
    def remove_cursor(self, index: int, *, update: bool = True) -> None:
        index = index % self.n_cursors
        if self.n_cursors == 1:
            return
        self.array_slicer.remove_cursor(index, update=False)
        self.cursor_colors.pop(index)
        if self.current_cursor == index:
            if index == 0:
                self.current_cursor = 1
            self.current_cursor -= 1
        elif self.current_cursor > index:  # pragma: no branch
            self.current_cursor -= 1

        for ax in self._materialized_axes():
            ax.remove_cursor(index)
        if update:
            self.refresh_current()
            self.sigCursorCountChanged.emit(self.n_cursors)
            self.sigCurrentCursorChanged.emit(self.current_cursor)

    @QtCore.Slot()
    def remove_current_cursor(self) -> None:
        self.remove_cursor(self.current_cursor)

    @QtCore.Slot()
    def toggle_cursor_visibility(self) -> None:
        """Toggle the visibility of the cursor lines."""
        for ax in self._materialized_axes():
            ax.set_cursor_visible(self.toggle_cursor_act.isChecked())

    def color_for_cursor(self, index: int) -> QtGui.QColor:
        """Pick a cursor color based on the index."""
        n_color: int = len(self.COLORS)
        color = self.COLORS[index % n_color]
        while color in self.cursor_colors:
            # Try to find a unique color
            color = self.COLORS[index % n_color]
            if self.n_cursors > n_color:
                break
            index += 1
        return color

    @QtCore.Slot(tuple)
    def set_cursor_colors(self, colors: Iterable[QtGui.QColor]) -> None:
        """Set the colors of the cursors.

        Parameters
        ----------
        colors
            An iterable of colors to set for the cursors.
        """
        self.array_slicer._cursor_color_params = None
        self.cursor_colors = [pg.mkColor(c) for c in colors]
        for ax in self._materialized_axes():
            ax.set_cursor_colors(self.cursor_colors)
        self.sigCursorColorsChanged.emit()

    @link_slicer(color=True)
    @record_history
    def set_colormap(
        self,
        cmap: str | pg.ColorMap | None = None,
        gamma: float | None = None,
        reverse: bool | None = None,
        high_contrast: bool | None = None,
        zero_centered: bool | None = None,
        levels_locked: bool | None = None,
        levels: tuple[float, float] | None = None,
        update: bool = True,
        *,
        levels_robust: bool | None = None,
    ) -> None:
        previous_levels_robust = self.levels_robust
        action_values = (
            gamma is None
            and levels_locked is None
            and levels is None
            and levels_robust is None
        )
        changes = locals()
        changes["reverse"] = (
            self.reverse_act.isChecked()
            if reverse is None and action_values
            else reverse
        )
        changes["high_contrast"] = (
            self.high_contrast_act.isChecked()
            if high_contrast is None and action_values
            else high_contrast
        )
        changes["zero_centered"] = (
            self.zero_centered_act.isChecked()
            if zero_centered is None and action_values
            else zero_centered
        )
        next_settings = self._color_settings.updated(changes)

        pg_colormap = erlab.interactive.colors._pg_colormap_powernorm_lut(
            next_settings.cmap,
            next_settings.gamma,
            next_settings.reverse,
            high_contrast=next_settings.high_contrast,
            zero_centered=next_settings.zero_centered,
        )

        self._color_settings = next_settings
        reverse_blocker = QtCore.QSignalBlocker(self.reverse_act)
        high_contrast_blocker = QtCore.QSignalBlocker(self.high_contrast_act)
        zero_centered_blocker = QtCore.QSignalBlocker(self.zero_centered_act)
        try:
            self.reverse_act.setChecked(next_settings.reverse)
            self.high_contrast_act.setChecked(next_settings.high_contrast)
            self.zero_centered_act.setChecked(next_settings.zero_centered)
        finally:
            del reverse_blocker
            del high_contrast_blocker
            del zero_centered_blocker

        if levels_robust is not None:
            self.levels_robust = levels_robust
        if levels_locked is not None:
            self.levels_locked = levels_locked
        if levels is not None:
            self.levels = levels

        for im in self._materialized_imageitems():
            im.set_pg_colormap(pg_colormap, update=update)
            if update and self.levels_robust != previous_levels_robust:
                im.updateImage()
        self._emit_change(self.sigViewOptionChanged)

    @QtCore.Slot()
    def refresh_colormap(self) -> None:
        self.set_colormap(
            reverse=self.reverse_act.isChecked(),
            high_contrast=self.high_contrast_act.isChecked(),
            zero_centered=self.zero_centered_act.isChecked(),
            levels_robust=self.robust_levels_act.isChecked(),
            update=True,
        )
        logger.debug("Colormap refreshed")

    @QtCore.Slot(bool)
    def lock_levels(self, lock: bool) -> None:
        if lock != self.levels_locked:
            self.sigWriteHistory.emit()
            self.levels_locked = lock

        self.robust_levels_act.setEnabled(not self.levels_locked)
        if self.levels_locked:
            levels = self.array_slicer.limits
            self._colorbar.cb.setLimits(levels)
        for im in self._materialized_imageitems():
            if self.levels_locked:
                im.setLevels(levels, update=False)
            else:
                im.levels = None
            im.updateImage()

        self._colorbar.setVisible(self.levels_locked)
        self._emit_change(self.sigViewOptionChanged)

    @property
    def _manager_instance(
        self,
    ) -> erlab.interactive.imagetool.manager.ImageToolManager | None:
        return erlab.interactive.imagetool.manager._manager_instance

    def _managed_link_sync_enabled(self, color: bool) -> bool:
        manager = self._manager_instance if self._in_manager else None
        return manager is not None and manager._has_pending_workspace_linked_slicers(
            self, color=color
        )

    def _sync_managed_workspace_link(
        self,
        funcname: str,
        arguments: dict[str, typing.Any],
        source_dims: tuple[Hashable, ...],
        indices: bool,
        steps: bool,
        color: bool,
        transaction_id: str | None,
        keep_pending: bool,
    ) -> None:
        manager = self._manager_instance if self._in_manager else None
        if manager is not None:
            manager._sync_pending_workspace_linked_slicers(
                self,
                funcname,
                arguments,
                source_dims,
                indices,
                steps,
                color,
                transaction_id,
                keep_pending,
            )

    def _sync_managed_workspace_manual_limits(self) -> None:
        manager = self._manager_instance if self._in_manager else None
        if manager is not None and self._link_sync_suppressed == 0:
            manager._sync_pending_workspace_linked_manual_limits(
                self, self.manual_limits
            )

    def remove_from_manager(self) -> None:
        """Remove this ImageTool from the manager, if it is in one."""
        if self._in_manager:
            manager = self._manager_instance
            if manager:  # pragma: no branch
                target = manager.target_from_slicer_area(self)
                if target is not None:  # pragma: no branch
                    msg_box = QtWidgets.QMessageBox(self)
                    msg_box.setIcon(QtWidgets.QMessageBox.Icon.Warning)
                    msg_box.setText("Remove window?")
                    if isinstance(target, int):
                        informative_text = (
                            f"The ImageTool window at index {target} will be removed. "
                            "This cannot be undone."
                        )
                    else:
                        informative_text = (
                            "The current ImageTool window will be removed. "
                            "This cannot be undone."
                        )
                    msg_box.setInformativeText(informative_text)
                    msg_box.setStandardButtons(
                        QtWidgets.QMessageBox.StandardButton.Yes
                        | QtWidgets.QMessageBox.StandardButton.Cancel
                    )
                    msg_box.setDefaultButton(QtWidgets.QMessageBox.StandardButton.Yes)

                    if msg_box.exec() == QtWidgets.QMessageBox.StandardButton.Yes:
                        if isinstance(target, int):
                            erlab.interactive.utils.single_shot(
                                manager, 0, lambda: manager.remove_imagetool(target)
                            )
                        else:
                            erlab.interactive.utils.single_shot(
                                manager, 0, lambda: manager._remove_childtool(target)
                            )

    def add_tool_window(
        self,
        widget: QtWidgets.QWidget,
        update_title: bool = True,
        transfer_to_manager: bool = True,
    ) -> None:
        """Save a reference to an additional window widget.

        This is mainly used for handling tool windows such as goldtool and dtool.

        The tool window is cleared from memory immediately when it is closed. Closing
        the main window will close all associated tool windows.

        Only pass widgets that are not associated with a parent widget.

        If the parent ImageTool is in the manager, the widget is transferred to the
        manager instead

        Parameters
        ----------
        widget
            The widget to add.
        update_title
            If `True`, the window title is updated to include the parent title. If
            `False`, the window title is not changed.
        transfer_to_manager
            If `True`, the ownership of the widget is transferred to the manager if the
            parent ImageTool is in the manager. Use `False` for dialog windows that
            should not be managed by the manager.
        """
        manager = (
            self._manager_instance if transfer_to_manager and self._in_manager else None
        )
        if isinstance(widget, erlab.interactive.utils.ToolWindow) and (
            widget._managed_node is not None
            or (manager is None and widget._detach_from_imagetool is not None)
        ):
            raise ValueError("This tool already has an owner")

        if update_title:
            old_title = widget.windowTitle().strip()
            new_title = self.parent_title.strip()
            if new_title != "" and old_title != "":
                new_title += f" - {old_title}"
            widget.setWindowTitle(new_title)

        if manager is not None:
            if isinstance(
                widget,
                (
                    erlab.interactive.utils.ToolWindow,
                    erlab.interactive.imagetool.ImageTool,
                ),
            ):
                manager._add_childtool_from_slicerarea(widget, self)
            else:
                manager.add_widget(widget)
            return

        on_replaced = None
        if (
            isinstance(widget, erlab.interactive.utils.ToolWindow)
            and widget.script_inputs
        ):
            if len(widget.script_inputs) != 1 or widget.primary_input is None:
                raise ValueError(
                    "ToolWindows opened from ImageTool must declare one input"
                )
            parent = typing.cast("erlab.interactive.imagetool.ImageTool", self.window())

            def _resolve_inputs() -> tuple[
                dict[str, xr.DataArray], tuple[ScriptInput, ...]
            ]:
                script_input = widget.script_inputs[0]
                if script_input.data_role == "source":
                    parent_data = self._persistence_data()
                    parent_provenance = self.provenance_spec
                else:
                    parent_data = self.displayed_data
                    parent_provenance = self.displayed_provenance_spec()
                source_spec = script_input.parsed_source_spec()
                resolved = (
                    parent_data
                    if source_spec is None
                    else source_spec.apply(parent_data)
                )
                refreshed = script_input.model_copy(
                    update={
                        "input_version": 2,
                        "fallback_role": "raw",
                        "node_uid": None,
                        "node_snapshot_token": None,
                        "revision_id": None,
                        "resolved_revision_id": None,
                        "provenance_spec": (
                            None
                            if parent_provenance is None
                            else parent_provenance.model_dump(mode="json")
                        ),
                    }
                )
                return {script_input.name: resolved}, (refreshed,)

            @contextlib.contextmanager
            def _source_provenance_context(
                remap: Callable[[ToolProvenanceSpec], ToolProvenanceSpec],
            ) -> Iterator[None]:
                previous = parent.provenance_spec
                if previous is not None:
                    parent.set_provenance_spec(remap(previous))
                try:
                    yield
                except Exception:
                    parent.set_provenance_spec(previous)
                    raise

            _, refreshed_inputs = _resolve_inputs()
            with widget._input_provenance_change(
                refreshed_inputs,
                authorization=parent._provenance_code_authorization()[1],
            ):
                widget.set_script_inputs(
                    refreshed_inputs,
                    primary_input=widget.primary_input,
                    auto_update=widget.source_auto_update,
                    state=widget.source_state,
                )
            widget._set_input_resolver(
                _resolve_inputs, provenance_context=_source_provenance_context
            )
            on_replaced = widget.handle_input_sources_replaced
            self.sigSourceDataReplaced.connect(on_replaced)

        uid: str = str(uuid.uuid4())
        with self._assoc_tools_lock:
            self._associated_tools[uid] = widget  # Store reference to prevent gc

        old_close_event = widget.closeEvent

        def detach() -> None:
            # A successful Manager attachment also ends this window's ownership.
            with self._assoc_tools_lock:
                self._associated_tools.pop(uid, None)
            widget.closeEvent = old_close_event  # type: ignore[method-assign]
            if isinstance(widget, erlab.interactive.utils.ToolWindow):
                widget._detach_from_imagetool = None
                if on_replaced is not None:
                    self.sigSourceDataReplaced.disconnect(on_replaced)
                    widget._set_input_resolver(None)

        if isinstance(widget, erlab.interactive.utils.ToolWindow):
            widget._detach_from_imagetool = detach

        def new_close_event(event: QtGui.QCloseEvent) -> None:
            old_close_event(event)
            if event.isAccepted():
                detach()
                widget.deleteLater()

        widget.closeEvent = new_close_event  # type: ignore[assignment]
        erlab.interactive.utils.activate_window(widget)

    @staticmethod
    def _declare_full_data_tool_input(widget: QtWidgets.QWidget) -> None:
        if not isinstance(widget, erlab.interactive.utils.ToolWindow):
            return
        widget.set_script_inputs(
            (
                ScriptInput(
                    name="data",
                    source_spec=full_data().model_dump(mode="json"),
                ),
            ),
            primary_input="data",
        )

    @QtCore.Slot()
    def open_in_ktool(self) -> None:
        """Open the interactive momentum conversion tool."""
        cmap_info = self.colormap_properties
        if isinstance(cmap_info["cmap"], str):
            cmap = cmap_info["cmap"]
            if cmap_info["reverse"]:
                cmap = cmap + "_r"
            gamma = cmap_info["gamma"]
        else:
            cmap = None
            gamma = 0.5

        initial_normal_emission, initial_delta = (
            _kspace_ui.initial_normal_emission_from_slicer_area(self)
        )
        manager = self._manager_instance if self._in_manager else None

        with contextlib.ExitStack() as opening:
            capture = None
            if (
                manager is not None
                and (node := manager.node_from_slicer_area(self)) is not None
            ):
                capture = functools.partial(
                    opening.enter_context,
                    manager._operations.displayed_operand(node, node.snapshot_token),
                )
            tool = erlab.interactive.ktool(
                self.displayed_data,
                cmap=cmap,
                gamma=gamma,
                # There is no caller variable to infer from a menu action.
                data_name=self.watched_data_name or "data",
                initial_normal_emission=initial_normal_emission,
                initial_delta=initial_delta,
                _initial_delta_from_guideline=initial_delta is not None,
                _managed_input=capture,
                options_model=(
                    manager.effective_interactive_options
                    if manager is not None
                    else self._options_model
                ),
                execute=False,
            )
            if tool is None:
                return
            try:
                self._declare_full_data_tool_input(tool)
                self.add_tool_window(tool)
            except Exception:
                if capture is not None and not tool._is_in_manager():
                    tool.deleteLater()
                raise

    @QtCore.Slot()
    def open_in_meshtool(self) -> None:
        """Open the interactive mesh removal tool."""
        tool = erlab.interactive.meshtool(
            self.displayed_data, data_name=self.watched_data_name, execute=False
        )
        self._declare_full_data_tool_input(tool)
        self.add_tool_window(tool)

    def adjust_layout(
        self,
        r: tuple[float, float, float, float] = (1.2, 1.5, 3.0, 1.0),
    ) -> None:
        """Determine the padding and aspect ratios.

        Parameters
        ----------
        horiz_pad, vert_pad
            Reserved space for the x and y axes.
        font_size
            Font size of axis ticks in points.
        r
            4 numbers that determine the aspect ratio of the layout. See notes.

        Notes
        -----
        Axes indices and layout parameters.

        .. code-block:: text

                 ┌───────────┬───────────┐
            r[0] │     1     │     6     │
                 │           ├───────────┤
                 ├───────────┤     3     │
            r[1] │     4     ├───────────┤
                 │           │     7     │
                 │───────────┼───────┬───┤
                 │           │       │   │
            r[2] │     0     │   5   │ 2 │
                 │           │       │   │
                 └───────────┴───────┴───┘
                  r[3] * r[2]

        """
        invalid: list[int] = []  # axes to hide.
        r0, r1, r2, r3 = r

        # TODO: automate this based on ItoolPlotItem.display_axis
        if self._rendered_data.ndim == 2:
            invalid = [4, 5, 6, 7]
            r1 = r0 / 6
        elif self._rendered_data.ndim == 3:
            invalid = [6, 7]

        r01 = r0 / r1
        scale = 100
        d = self._splitters[0].handleWidth() / scale  # padding due to splitters
        sizes: list[tuple[float, ...]] = [
            (r0 + r1, r2),
            (r3 * r2, r3 * (r0 + r1)),
            ((r0 + r1 - d) * r01, (r0 + r1 - d) / r01),
            ((r0 + r1 - d) / 2, (r0 + r1 - d) / 2, 0),
            (r3 * r2, r3 * (r0 + r1)),
            (r2,),
            ((r3 * (r0 + r1) - d) / r01, (r3 * (r0 + r1) - d) * r01),
        ]
        if self._rendered_data.ndim == 4:
            full = r0 + r1 - d
            sizes[3] = (full / 4, full / 4, full / 2)
        splitter_sizes = [[round(size * scale) for size in row] for row in sizes]
        if self._pending_splitter_sizes is None:
            self._splitter_layout = copy.deepcopy(splitter_sizes)
        self._apply_splitter_sizes(splitter_sizes)

        for i in range(8):
            visible: bool = i not in invalid
            plot = self._plots[i]
            if plot is not None:
                plot.setVisible(visible)
                plot.plotItem.setVisible(visible)

        # reserve space, only hide plotItem
        if self._plots[3] is not None:
            self.get_axes(3).setVisible(self._rendered_data.ndim != 2)

        self._colorbar.set_dimensions(
            width=self.HORIZ_PAD + 30,
            horiz_pad=None,
            vert_pad=self.VERT_PAD,
            font_size=self.TICK_FONT_SIZE,
        )

        # Remove all ROI since they may not be valid anymore
        for ax in self._materialized_axes():
            ax.clear_rois()

    def _cursor_name(self, i: int) -> str:
        return f" Cursor {int(i)}"

    def _cursor_icon(self, i: int) -> QtGui.QIcon:
        img = QtGui.QImage(32, 32, QtGui.QImage.Format.Format_RGBA64)
        img.fill(QtCore.Qt.GlobalColor.transparent)

        painter = QtGui.QPainter(img)
        painter.setRenderHints(QtGui.QPainter.RenderHint.Antialiasing, True)
        painter.setBrush(pg.mkColor(self.cursor_colors[i]))
        painter.drawEllipse(img.rect())
        painter.end()
        return QtGui.QIcon(QtGui.QPixmap.fromImage(img))

    @link_slicer
    @record_history
    def toggle_snap(self, value: bool | None = None) -> None:
        if value is None:
            value = not self.array_slicer.snap_to_data
        elif value == self.array_slicer.snap_to_data:
            return
        self.array_slicer.snap_to_data = value

    def eventFilter(
        self, watched: QtCore.QObject | None, event: QtCore.QEvent | None
    ) -> bool:
        if watched in self._splitter_handles and event is not None:
            event_type = event.type()
            if event_type == QtCore.QEvent.Type.MouseButtonPress:
                mouse_event = typing.cast("QtGui.QMouseEvent", event)
                if mouse_event.button() == QtCore.Qt.MouseButton.LeftButton:
                    self._begin_splitter_move(self._splitter_handles[watched])
            elif self._splitter_move_active and (
                event_type == QtCore.QEvent.Type.UngrabMouse
                or (
                    event_type == QtCore.QEvent.Type.MouseButtonRelease
                    and typing.cast("QtGui.QMouseEvent", event).button()
                    == QtCore.Qt.MouseButton.LeftButton
                )
            ):
                generation = self._splitter_move_generation
                erlab.interactive.utils.single_shot(
                    self,
                    0,
                    lambda: self._finish_splitter_move(generation),
                )
        return super().eventFilter(watched, event)

    def changeEvent(self, evt: QtCore.QEvent | None) -> None:
        if evt is not None and evt.type() == QtCore.QEvent.Type.PaletteChange:
            style = self.qapp.style()
            if style is not None:
                self.qapp.setStyle(style.name())
        super().changeEvent(evt)

    def showEvent(self, event: QtGui.QShowEvent | None) -> None:
        super().showEvent(event)
        has_deferred_show_work = (
            not self._secondary_plots_materialized
            or self._pending_splitter_sizes is not None
        )
        if has_deferred_show_work and not self._deferred_show_restore_queued:
            self._deferred_show_restore_queued = True
            QtCore.QMetaObject.invokeMethod(
                self,
                "_flush_deferred_show_restore",
                QtCore.Qt.ConnectionType.QueuedConnection,
            )
