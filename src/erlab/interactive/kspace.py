"""Interactive momentum conversion tool.

.. image:: ../images/ktool_1_light.png
    :align: center
    :alt: Momentum conversion tool screenshot
    :class: only-light

.. only:: format_html

    .. image:: ../images/ktool_1_dark.png
        :align: center
        :alt: Momentum conversion tool screenshot
        :class: only-dark
"""

from __future__ import annotations

__all__ = ["ktool"]

import dataclasses
import enum
import functools
import hashlib
import importlib.resources
import typing
from concurrent.futures import CancelledError

import numpy as np
import numpy.typing as npt
import pydantic
import pyqtgraph as pg
from qtpy import QtCore, QtGui, QtWidgets

import erlab
from erlab._provenance import _kspace_conversion, _kspace_memory
from erlab._provenance._checkpoint import protected_data
from erlab.constants import AxesConfiguration
from erlab.interactive._momentum_overlays._editor import MomentumOverlayEditor
from erlab.interactive._momentum_overlays._state import (
    MomentumOverlayState,
    PocketState,
)
from erlab.interactive.imagetool import _kspace_ui
from erlab.interactive.imagetool._dialog_widgets import (
    KspaceInputCoordinatesControl,
    prompt_kspace_input_coordinates,
)

if typing.TYPE_CHECKING:
    from collections.abc import Iterable, Mapping
    from contextlib import ExitStack

    import matplotlib
    import varname
    import xarray as xr

    from erlab._provenance._graph import EvaluatedPreview
    from erlab._provenance._model import ToolProvenanceOperation
    from erlab._provenance._operations import KspaceConvertOperation
    from erlab.interactive._options.schema import AppOptions
else:
    import lazy_loader as _lazy

    matplotlib = _lazy.load("matplotlib")
    varname = _lazy.load("varname")


class _KspaceTabScrollArea(QtWidgets.QScrollArea):
    """Scroll controls vertically without clipping them horizontally."""

    def __init__(self) -> None:
        super().__init__()
        self.setWidgetResizable(True)
        self.setFrameShape(QtWidgets.QFrame.Shape.NoFrame)
        self.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setVerticalScrollBarPolicy(QtCore.Qt.ScrollBarPolicy.ScrollBarAsNeeded)

    def minimumSizeHint(self) -> QtCore.QSize:
        hint = super().minimumSizeHint()
        content = self.widget()
        if content is None:
            return hint

        scrollbar = typing.cast("QtWidgets.QScrollBar", self.verticalScrollBar())
        width = (
            content.minimumSizeHint().width()
            + 2 * self.frameWidth()
            + scrollbar.sizeHint().width()
        )
        return QtCore.QSize(max(hint.width(), width), hint.height())


class KspaceToolGUI(erlab.interactive.utils.ToolWindow):
    _PREVIEW_SYMMETRY_ABS_TOL = 0.05
    _PREVIEW_SYMMETRY_REL_TOL = 0.02
    _PREVIEW_SYMMETRY_ANGLE_TOL = 5.0
    _show_angle_scale_controls: bool

    def __init__(
        self,
        avec: npt.NDArray | None = None,
        rotate_bz: float | None = None,
        centering: typing.Literal["P", "A", "B", "C", "F", "I", "R"] | None = None,
        cmap: str | None = None,
        gamma: float | None = None,
        options_model: AppOptions | None = None,
    ) -> None:
        # Initialize UI
        super().__init__()
        erlab.interactive.utils.load_ui(
            str(importlib.resources.files(erlab.interactive).joinpath("ktool.ui")), self
        )
        self.setCentralWidget(self.centralwidget)
        self.setObjectName("ktoolWindow")
        self.setWindowTitle("Momentum Conversion")
        self.tab.setObjectName("ktoolParametersPage")
        self.tab_2.setObjectName("ktoolVisualizationPage")
        self.open_btn.setObjectName("ktoolOpenInImageToolButton")
        self.label_5.setObjectName("ktoolEnergyCenterLabel")
        self.label_6.setObjectName("ktoolEnergyBinsLabel")
        self.jacobian_check.setToolTip(_kspace_ui.JACOBIAN_CORRECTION_TOOLTIP)

        self._parameters_scroll = _KspaceTabScrollArea()
        self._visualization_scroll = _KspaceTabScrollArea()
        for page, scroll, buttons in (
            (self.tab, self._parameters_scroll, (self.open_btn, self.copy_btn)),
            (self.tab_2, self._visualization_scroll, ()),
        ):
            content_layout = typing.cast("QtWidgets.QVBoxLayout", page.layout())
            content = QtWidgets.QWidget()
            content.setLayout(content_layout)
            content.setSizePolicy(
                QtWidgets.QSizePolicy.Policy.Expanding,
                QtWidgets.QSizePolicy.Policy.Preferred,
            )
            scroll.setWidget(content)
            page_layout = QtWidgets.QVBoxLayout(page)
            page_layout.setContentsMargins(0, 0, 0, 0)
            page_layout.setSpacing(0)
            page_layout.addWidget(scroll, 1)
            if buttons:
                footer = QtWidgets.QWidget(page)
                footer_layout = QtWidgets.QVBoxLayout(footer)
                margins = content_layout.contentsMargins()
                footer_layout.setContentsMargins(
                    margins.left(), 0, margins.right(), margins.bottom()
                )
                for button in buttons:
                    content_layout.removeWidget(button)
                    footer_layout.addWidget(button)
                page_layout.addWidget(footer)

        self.plotitems: tuple[pg.PlotItem, pg.PlotItem] = (pg.PlotItem(), pg.PlotItem())
        self.images: tuple[
            erlab.interactive.utils.xImageItem, erlab.interactive.utils.xImageItem
        ] = (
            erlab.interactive.utils.xImageItem(axisOrder="row-major"),
            erlab.interactive.utils.xImageItem(axisOrder="row-major"),
        )

        for i, plot in enumerate(self.plotitems):
            self.graphics_layout.addItem(plot, i, 0)
            plot.addItem(self.images[i])
            plot.showGrid(x=True, y=True, alpha=0.5)

        opts = options_model or erlab.interactive.options.model
        self._show_angle_scale_controls = opts.ktool.show_angle_scale_controls

        if cmap is None:
            cmap = opts.colors.cmap.name
            if opts.colors.cmap.reverse:
                cmap = f"{cmap}_r"

        if gamma is None:
            gamma = opts.colors.cmap.gamma

        if cmap.endswith("_r"):
            cmap = cmap.removesuffix("_r")
            self.invert_check.setChecked(True)

        # Set up colormap controls
        self.cmap_combo.setDefaultCmap(cmap)
        self.cmap_combo.textActivated.connect(self.update_cmap)
        self.cmap_combo._populate()
        self.gamma_widget.setValue(gamma)
        self.gamma_widget.valueChanged.connect(self.update_cmap)
        self.invert_check.stateChanged.connect(self.update_cmap)
        self.contrast_check.stateChanged.connect(self.update_cmap)
        self.update_cmap()

        self._bz_items: list[pg.PlotDataItem] = []

        # Set up BZ controls
        self.bz_group.toggled.connect(self.update_bz)
        self.a_spin.valueChanged.connect(self.update_bz)
        self.b_spin.valueChanged.connect(self.update_bz)
        self.c_spin.valueChanged.connect(self.update_bz)
        self.alpha_spin.valueChanged.connect(self.update_bz)
        self.beta_spin.valueChanged.connect(self.update_bz)
        self.gamma_spin.valueChanged.connect(self.update_bz)
        self.rot_spin.valueChanged.connect(self.update_bz)
        self.kz_spin.valueChanged.connect(self.update_bz)
        self.centering_combo.currentIndexChanged.connect(self.update_bz)
        self.points_check.stateChanged.connect(self.update_bz)

        self.plotitems[0].setVisible(False)
        self.angle_plot_check.stateChanged.connect(
            lambda: self.plotitems[0].setVisible(self.angle_plot_check.isChecked())
        )
        self.angle_plot_check.stateChanged.connect(self._write_state_if_ready)

        self.overlays = MomentumOverlayEditor(
            self.plotitems[1], self, projected_plot=self.plotitems[0], image_z=1
        )
        self.overlays.setToolTip("Overlays are available on kx and ky previews.")
        self.overlays.set_available(False)
        self.overlays.sigStateChanged.connect(self._write_state_if_ready)
        self.overlays.sigDragStarted.connect(self._flush_pending_history_changes)
        self.overlays.sigDragFinished.connect(self._finish_overlay_drag)
        self.angle_plot_check.stateChanged.connect(self.overlays.redraw)
        self.overlay_tab = _KspaceTabScrollArea()
        self.overlay_tab.setObjectName("ktoolOverlaysPage")
        overlay_container = QtWidgets.QWidget()
        overlay_layout = QtWidgets.QVBoxLayout(overlay_container)
        overlay_layout.setContentsMargins(0, 0, 0, 0)
        overlay_layout.addWidget(self.overlays)
        overlay_layout.addStretch(1)
        self.overlay_tab.setWidget(overlay_container)
        self.tabWidget.addTab(self.overlay_tab, "Overlays")
        self._register_history_spinboxes(self.overlays.inputs.values())
        self.preview_symmetry_group.setEnabled(False)

        if rotate_bz is None:
            rotate_bz = opts.ktool.bz.default_rot

        with QtCore.QSignalBlocker(self.rot_spin):
            self.rot_spin.setValue(rotate_bz)

        if centering is None:
            centering = opts.ktool.bz.default_centering

        with QtCore.QSignalBlocker(self.centering_combo):
            self.centering_combo.setCurrentText(centering)

        if avec is None:
            avec = erlab.lattice.abc2avec(
                opts.ktool.bz.default_a,
                opts.ktool.bz.default_b,
                opts.ktool.bz.default_c,
                opts.ktool.bz.default_alpha,
                opts.ktool.bz.default_beta,
                opts.ktool.bz.default_gamma,
            )
        self._avec = avec
        with QtCore.QSignalBlocker(self.preview_symmetry_fold_spin):
            self.preview_symmetry_fold_spin.setValue(
                self._default_preview_symmetry_fold()
            )

    @property
    def _avec(self) -> npt.NDArray:
        return erlab.lattice.abc2avec(
            self.a_spin.value(),
            self.b_spin.value(),
            self.c_spin.value(),
            self.alpha_spin.value(),
            self.beta_spin.value(),
            self.gamma_spin.value(),
        )

    @_avec.setter
    def _avec(self, avec: npt.NDArray) -> None:
        if avec.shape == (2, 2):
            avec = np.pad(avec, ((0, 1), (0, 1)))
            avec[2, 2] = 1.0e-15
        a, b, c, alpha, beta, gamma = erlab.lattice.avec2abc(avec)
        with (
            QtCore.QSignalBlocker(self.a_spin),
            QtCore.QSignalBlocker(self.b_spin),
            QtCore.QSignalBlocker(self.c_spin),
            QtCore.QSignalBlocker(self.alpha_spin),
            QtCore.QSignalBlocker(self.beta_spin),
            QtCore.QSignalBlocker(self.gamma_spin),
        ):
            self.a_spin.setValue(a)
            self.b_spin.setValue(b)
            self.c_spin.setValue(c)
            self.alpha_spin.setValue(alpha)
            self.beta_spin.setValue(beta)
            self.gamma_spin.setValue(gamma)

    def _default_preview_symmetry_fold(self) -> int:
        a, b, _, _, _, gamma = erlab.lattice.avec2abc(self._avec)
        same_in_plane = np.isclose(
            a,
            b,
            rtol=self._PREVIEW_SYMMETRY_REL_TOL,
            atol=self._PREVIEW_SYMMETRY_ABS_TOL,
        )
        if same_in_plane and np.isclose(
            gamma, 120.0, atol=self._PREVIEW_SYMMETRY_ANGLE_TOL
        ):
            return 6
        if same_in_plane and np.isclose(
            gamma, 90.0, atol=self._PREVIEW_SYMMETRY_ANGLE_TOL
        ):
            return 4
        return 2

    def showEvent(self, event: QtGui.QShowEvent | None) -> None:
        super().showEvent(event)
        self.overlays.set_active(True)

    def closeEvent(self, event: QtGui.QCloseEvent | None) -> None:
        super().closeEvent(event)
        self.overlays.set_active(False)

    def update_cmap(self) -> None:
        name = self.cmap_combo.currentText()
        for im in self.images:
            im.set_colormap(
                name,
                self.gamma_widget.value(),
                reverse=self.invert_check.isChecked(),
                high_contrast=self.contrast_check.isChecked(),
                update=True,
            )
        self._write_state_if_ready()

    def get_bz_lines(self):
        raise NotImplementedError

    def update_bz(self) -> None:
        for item in self._bz_items:
            self.plotitems[1].removeItem(item)
        self._bz_items.clear()
        if self.bz_group.isChecked():
            lines, vertices, midpoints = self.get_bz_lines()
            for line in lines:
                self._bz_items.append(
                    self.plotitems[1].plot(
                        line[:, 0], line[:, 1], pen=pg.mkPen("m", width=2)
                    )
                )
            if self.points_check.isChecked():
                for points, symbol, size in ((vertices, "o", 6), (midpoints, "x", 8)):
                    self._bz_items.append(
                        self.plotitems[1].plot(
                            points[:, 0],
                            points[:, 1],
                            symbol=symbol,
                            pen=None,
                            symbolPen=None,
                            symbolBrush=pg.mkColor("m"),
                            symbolSize=size,
                        )
                    )
            for item in self._bz_items:
                item.setZValue(2)
        self._write_state_if_ready()

    def _write_state_if_ready(self, *_args: typing.Any) -> None:
        if hasattr(self, "_data"):
            self._write_state()

    def _record_state_change(self) -> None:
        overlays = getattr(self, "overlays", None)
        if overlays is not None and overlays.dragging:
            self.undo_action.setEnabled(True)
            self.redo_action.setEnabled(False)
        else:
            super()._record_state_change()

    def _finish_overlay_drag(self) -> None:
        self._write_state()
        self._flush_pending_history_write()
        self._update_history_actions()

    def _flush_pending_history_changes(self) -> None:
        overlays = getattr(self, "overlays", None)
        if overlays is not None:
            overlays.finish_drag()
        super()._flush_pending_history_changes()


class KspaceTool(KspaceToolGUI):
    tool_name = "ktool"
    COPY_PROVENANCE: typing.ClassVar = (
        erlab.interactive.utils.ToolScriptProvenanceDefinition(
            start_label="Start from current ktool input data",
            operations_method="_copy_operations",
            active_name_method="_copy_assign_target",
            seed_code_method="_copy_seed_code",
        )
    )

    class Output(enum.StrEnum):
        CONVERTED = "ktool.converted_output"

    IMAGE_TOOL_OUTPUTS: typing.ClassVar = {
        Output.CONVERTED: erlab.interactive.utils.ToolImageOutputDefinition(
            data_method="_converted_output",
            provenance=COPY_PROVENANCE,
        )
    }
    _sigTriggerUpdate = QtCore.Signal()
    _UPDATE_LIMIT_HZ = 10.0
    _OUTPUT_MEMORY_ESTIMATE_DELAY_MS = 250
    _data: xr.DataArray
    _source_input_data: xr.DataArray
    _input_coordinates_widget: KspaceInputCoordinatesControl
    _source_configuration: int
    _source_configuration_missing: bool
    _offset_spins: dict[str, QtWidgets.QDoubleSpinBox]
    _normal_emission_offset_values: dict[str, float]
    _normal_emission_offset_labels: dict[str, QtWidgets.QLabel]
    _angle_scale_spins: dict[str, QtWidgets.QDoubleSpinBox]
    _angle_scale_summary: QtWidgets.QLabel
    _normal_emission_spins: dict[str, QtWidgets.QDoubleSpinBox]
    _bound_spins: dict[str, QtWidgets.QDoubleSpinBox]
    _resolution_spins: dict[str, QtWidgets.QDoubleSpinBox]
    _bz_cache_key: typing.Any
    _bz_cache_value: typing.Any
    _preview_memory_estimate_key_value: tuple[typing.Any, ...] | None
    _preview_memory_estimate: _kspace_memory.KspaceConversionEstimate | None
    _output_memory_estimate_key_value: tuple[typing.Any, ...] | None
    _output_memory_estimate: _kspace_memory.KspaceConversionEstimate | None
    _pending_output_memory_preview_unavailable: bool

    @property
    def preview_imageitem(self) -> pg.ImageItem:
        return self.images[1]

    class StateModel(erlab.interactive.utils._OutputEditState):
        data_name: str
        center: float
        width: int
        offsets: dict[str, float]
        input_coordinates: dict[str, float] = pydantic.Field(default_factory=dict)
        input_coordinate_edited_names: tuple[str, ...] = ()
        source_configuration: int | None = None
        source_configuration_missing: bool = False
        source_input_coordinates: dict[str, float | None] = pydantic.Field(
            default_factory=dict
        )
        source_analyzer_work_function: float | None = pydantic.Field(
            default=None,
            validation_alias=pydantic.AliasChoices(
                "source_analyzer_work_function", "source_work_function"
            ),
        )
        source_inner_potential: float | None = None
        source_angle_scales: dict[str, float | None] = pydantic.Field(
            default_factory=dict
        )
        angle_scales: dict[str, float] = pydantic.Field(default_factory=dict)
        bounds_enabled: bool
        bounds: dict[str, float]
        resolution_enabled: bool
        resolution: dict[str, float]
        jacobian: bool = False
        bz_enabled: bool
        lattice_params: tuple[float, float, float, float, float, float]
        rot: float
        kz: float
        centering: typing.Literal["P", "A", "B", "C", "F", "I", "R"]
        points: bool
        # Read old circle state only. New saves use the shared overlay state.
        circle_rois: list[tuple[float, float, float]] = pydantic.Field(
            default_factory=list, exclude=True
        )
        overlays: MomentumOverlayState = pydantic.Field(
            default_factory=MomentumOverlayState
        )
        cmap_name: str
        cmap_gamma: float
        cmap_invert: bool
        cmap_highcontrast: bool
        preview_symmetry_enabled: bool = False
        preview_symmetry_fold: int | None = None
        show_angle_plot: bool
        configuration: int | None = None

    @property
    def info_text(self) -> str:
        from erlab.utils.formatting import (
            format_darr_shape_html,
            format_html_accent,
            format_html_table,
        )

        status = self.tool_status
        info: str = f"<b>{self.tool_name}</b>" + format_darr_shape_html(
            self.tool_data.T
        )
        info += (
            "<b>" + self._configuration_text(self.current_configuration) + "</b><br>"
        )
        info += "<br><b>Angle Offsets:</b>"

        offsets = self.offset_dict.copy()
        offsets["φ"] = self._work_function
        if self._data.kspace._has_hv:
            offsets["V₀"] = self._inner_potential

        info += format_html_table(
            [
                [
                    format_html_accent(self._OFFSET_LABELS[k], em_space=True),
                    f"{v}{self._OFFSET_UNITS[k]}",
                ]
                for k, v in status.offsets.items()
            ]
        )
        angstrom: str = " Å<sup>−1</sup>"

        bounds = self.bounds
        if bounds:
            info += "<br><b>Bounds:</b>"
            info += format_html_table(
                [
                    [
                        format_html_accent(k, em_space=True),
                        f"{mn}{angstrom}&emsp;",
                        "to&emsp;",
                        f"{mx}{angstrom}",
                    ]
                    for k, (mn, mx) in bounds.items()
                ]
            )

        resolution = self.resolution
        if resolution:
            info += "<br><b>Resolution:</b>"
            info += format_html_table(
                [
                    [format_html_accent(k, em_space=True), f"{v}{angstrom}"]
                    for k, v in resolution.items()
                ]
            )
        return info

    @staticmethod
    def _configuration_text(configuration: AxesConfiguration | int) -> str:
        return _kspace_ui.configuration_text(configuration)

    @property
    def current_configuration(self) -> AxesConfiguration:
        if not hasattr(self, "configuration_combo"):
            return self._data.kspace.configuration
        value = self.configuration_combo.currentData()
        if value is None:
            return self._data.kspace.configuration
        return AxesConfiguration(int(value))

    def _populate_configuration_combo(self) -> None:
        self.configuration_combo.clear()
        for configuration in AxesConfiguration:
            self.configuration_combo.addItem(
                self._configuration_text(configuration),
                int(configuration),
            )
        self._set_configuration_combo(self._data.kspace.configuration)
        self.configuration_combo.currentIndexChanged.connect(
            self._handle_configuration_changed
        )

    def _set_configuration_combo(self, configuration: AxesConfiguration | int) -> None:
        index = self.configuration_combo.findData(int(configuration))
        if index < 0:
            raise ValueError(f"Invalid kspace configuration: {configuration!r}")
        with QtCore.QSignalBlocker(self.configuration_combo):
            self.configuration_combo.setCurrentIndex(index)

    def _sync_aspect_lock(self) -> None:
        lock_aspect = self._data.kspace._has_beta and not self._data.kspace._has_hv
        for plot_item in self.plotitems:
            plot_item.vb.setAspectLocked(lock=lock_aspect, ratio=1)

    @QtCore.Slot(int)
    def _handle_configuration_changed(self, _index: int = -1) -> None:
        configuration = self.current_configuration
        if int(configuration) == int(self._data.kspace.configuration):
            return
        previous = self._copy_operations()
        previous_data = self._data
        previous_values = self._input_coordinates_widget.values
        previous_edited_names = self._input_coordinates_widget.edited_names
        change = _kspace_ui.remap_input_coordinates(
            self.configuration_combo,
            previous_data,
            self._source_data_for_current_configuration(),
            previous_edited_names,
        )
        if change is None:
            return
        self._data, input_coordinates, edited_names = change
        if not self._rebuild_input_coordinates(
            values=input_coordinates,
            edited_names=edited_names,
        ):
            self._data = previous_data
            self._set_configuration_combo(previous_data.kspace.configuration)
            self._input_coordinates_widget.set_data(
                self._source_data_for_current_configuration(),
                values=previous_values,
                edited_names=previous_edited_names,
            )
            return
        self._bz_cache_key = None
        self._bz_cache_value = None
        self._invalidate_preview_memory_estimate()
        with self._history_suppressed():
            self._rebuild_kspace_controls()
            self._sync_aspect_lock()
        self._commit_conversion(previous=previous)
        self.update()

    @property
    def tool_status(self) -> StateModel:
        return self.StateModel(
            data_name=self._argnames["data"],
            center=self.center_spin.value(),
            width=self.width_spin.value(),
            offsets={
                **self.offset_dict,
                **{
                    k: round(spin.value(), spin.decimals())
                    for k, spin in self._offset_spins.items()
                    if k not in self._data.kspace._valid_offset_keys
                },
            },
            input_coordinates=self.input_coordinates,
            input_coordinate_edited_names=tuple(
                sorted(self._input_coordinates_widget.edited_names)
            ),
            source_configuration=self._source_configuration,
            source_configuration_missing=self._source_configuration_missing,
            source_input_coordinates=(
                _kspace_conversion.kspace_input_coordinate_values(
                    self._source_input_data,
                    configuration=self._source_configuration,
                )
            ),
            source_analyzer_work_function=self._source_input_data.attrs.get(
                "analyzer_work_function",
                self._source_input_data.attrs.get("sample_workfunction"),
            ),
            source_inner_potential=self._source_input_data.attrs.get("inner_potential"),
            source_angle_scales={
                key: self._source_input_data.attrs.get(key)
                for key in ("alpha_scale", "beta_scale")
            },
            angle_scales={
                k: round(spin.value(), spin.decimals())
                for k, spin in self._angle_scale_spins.items()
            },
            bounds_enabled=self.bounds_supergroup.isChecked(),
            bounds={k: spin.value() for k, spin in self._bound_spins.items()},
            resolution_enabled=self.resolution_supergroup.isChecked(),
            resolution={k: spin.value() for k, spin in self._resolution_spins.items()},
            jacobian=self.jacobian_check.isChecked(),
            bz_enabled=self.bz_group.isChecked(),
            lattice_params=erlab.lattice.avec2abc(self._avec),
            rot=self.rot_spin.value(),
            kz=self.kz_spin.value(),
            centering=self.centering_combo.currentText(),
            points=self.points_check.isChecked(),
            overlays=self.overlays.state.model_copy(deep=True),
            cmap_name=self.cmap_combo.currentText(),
            cmap_gamma=self.gamma_widget.value(),
            cmap_invert=self.invert_check.isChecked(),
            cmap_highcontrast=self.contrast_check.isChecked(),
            preview_symmetry_enabled=self.preview_symmetry_group.isChecked(),
            preview_symmetry_fold=self.preview_symmetry_fold_spin.value(),
            show_angle_plot=self.angle_plot_check.isChecked(),
            configuration=int(self.current_configuration),
        )

    @tool_status.setter
    def tool_status(self, status: StateModel) -> None:
        self.overlays.finish_drag(notify=False)
        self._argnames["data"] = status.data_name
        self._restore_source_input_state(status)
        configuration = int(
            self._data.kspace.configuration
            if status.configuration is None
            else status.configuration
        )
        if int(self._data.kspace.configuration) != configuration:
            self._data = self._data.kspace.as_configuration(configuration)
            self._set_configuration_combo(configuration)
            self._rebuild_input_coordinates(
                values=status.input_coordinates,
                edited_names=status.input_coordinate_edited_names,
            )
            self._rebuild_kspace_controls()
        else:
            self._set_configuration_combo(configuration)
            self._rebuild_input_coordinates(
                values=status.input_coordinates,
                edited_names=status.input_coordinate_edited_names,
            )

        self.center_spin.blockSignals(True)
        self.center_spin.setValue(status.center)
        self.center_spin.blockSignals(False)

        self.width_spin.blockSignals(True)
        self.width_spin.setValue(status.width)
        self.width_spin.blockSignals(False)

        normal_emission_offsets: dict[str, float] = {}
        for key, value in status.offsets.items():
            if key in self._offset_spins:
                with QtCore.QSignalBlocker(self._offset_spins[key]):
                    self._offset_spins[key].setValue(value)
            elif key in self._normal_emission_offset_values:
                normal_emission_offsets[key] = value
        self._set_normal_emission_offsets(normal_emission_offsets)

        for k, v in status.angle_scales.items():
            if k not in self._angle_scale_spins:
                continue
            self._angle_scale_spins[k].blockSignals(True)
            self._angle_scale_spins[k].setValue(v)
            self._angle_scale_spins[k].blockSignals(False)
        self._sync_angle_scales()
        self._sync_normal_emission_spins()

        self.bounds_supergroup.blockSignals(True)
        self.bounds_supergroup.setChecked(status.bounds_enabled)
        self.bounds_supergroup.blockSignals(False)
        for k, v in status.bounds.items():
            if k not in self._bound_spins:
                continue
            self._bound_spins[k].blockSignals(True)
            self._bound_spins[k].setValue(v)
            self._bound_spins[k].blockSignals(False)

        self.resolution_supergroup.blockSignals(True)
        self.resolution_supergroup.setChecked(status.resolution_enabled)
        self.resolution_supergroup.blockSignals(False)
        with QtCore.QSignalBlocker(self.jacobian_check):
            self.jacobian_check.setChecked(status.jacobian)
        for k, v in status.resolution.items():
            if k not in self._resolution_spins:
                continue
            self._resolution_spins[k].blockSignals(True)
            self._resolution_spins[k].setValue(v)
            self._resolution_spins[k].blockSignals(False)

        # Restore BZ parameters
        with (
            QtCore.QSignalBlocker(self.bz_group),
            QtCore.QSignalBlocker(self.a_spin),
            QtCore.QSignalBlocker(self.b_spin),
            QtCore.QSignalBlocker(self.c_spin),
            QtCore.QSignalBlocker(self.alpha_spin),
            QtCore.QSignalBlocker(self.beta_spin),
            QtCore.QSignalBlocker(self.gamma_spin),
            QtCore.QSignalBlocker(self.rot_spin),
            QtCore.QSignalBlocker(self.kz_spin),
            QtCore.QSignalBlocker(self.centering_combo),
            QtCore.QSignalBlocker(self.points_check),
        ):
            self.bz_group.setChecked(status.bz_enabled)
            self._avec = erlab.lattice.abc2avec(*status.lattice_params)
            self.rot_spin.setValue(status.rot)
            self.kz_spin.setValue(status.kz)
            self.centering_combo.setCurrentText(status.centering)
            self.points_check.setChecked(status.points)

        overlay_state = status.overlays.model_copy(deep=True)
        if set(self._preview_angle_data().dims) == {"alpha", "beta"}:
            skipped_circles = 0
            for x, y, radius in status.circle_rois:
                try:
                    pocket = PocketState(
                        center=(x, y),
                        radii=(radius, radius),
                        symmetry=False,
                        color="#ff00ff",
                    )
                except pydantic.ValidationError:
                    # Old circle controls had no bounds. One unsupported overlay
                    # must not prevent restoration of the remaining tool state.
                    skipped_circles += 1
                else:
                    overlay_state.pockets.append(pocket)
            if skipped_circles:
                erlab.utils.misc.emit_user_level_warning(
                    f"Skipped {skipped_circles} legacy circle overlays with "
                    "unsupported coordinates or radii while restoring ktool."
                )
        with QtCore.QSignalBlocker(self.overlays):
            self.overlays.restore_state(overlay_state)

        # Restore colormap
        with (
            QtCore.QSignalBlocker(self.cmap_combo),
            QtCore.QSignalBlocker(self.gamma_widget),
            QtCore.QSignalBlocker(self.invert_check),
            QtCore.QSignalBlocker(self.contrast_check),
        ):
            self.cmap_combo.setCurrentText(status.cmap_name)
            self.gamma_widget.setValue(status.cmap_gamma)
            self.invert_check.setChecked(status.cmap_invert)
            self.contrast_check.setChecked(status.cmap_highcontrast)

        with (
            QtCore.QSignalBlocker(self.preview_symmetry_group),
            QtCore.QSignalBlocker(self.preview_symmetry_fold_spin),
        ):
            if status.preview_symmetry_fold is not None:
                self.preview_symmetry_fold_spin.setValue(status.preview_symmetry_fold)
            self.preview_symmetry_group.setChecked(status.preview_symmetry_enabled)

        self.update()
        self.update_bz()
        self.update_cmap()

        self.angle_plot_check.setChecked(status.show_angle_plot)

    @property
    def tool_data(self) -> xr.DataArray:
        # A standalone viewer previews the live angle scan before conversion.
        return self._data if self._input_owner is None else self._data_view(self._data)

    data = tool_data

    def _restore_source_input_state(self, status: StateModel) -> None:
        if status.source_configuration is None:
            return

        source_data = self._data.copy(deep=False)
        if int(source_data.kspace.configuration) != status.source_configuration:
            source_data = source_data.kspace.as_configuration(
                status.source_configuration
            )
        for name, value in status.source_input_coordinates.items():
            if value is None:
                if name in source_data.coords and name not in source_data.dims:
                    source_data = source_data.drop_vars(name)
            else:
                source_data = source_data.assign_coords({name: value})

        source_data = source_data.copy(deep=False)
        source_data.attrs = dict(source_data.attrs)
        if status.source_analyzer_work_function is not None:
            # Preserve the original source key so copied code includes its migration.
            if (
                "analyzer_work_function" not in source_data.attrs
                and "sample_workfunction" in source_data.attrs
            ):
                source_data.attrs["sample_workfunction"] = (
                    status.source_analyzer_work_function
                )
            else:
                source_data.kspace.analyzer_work_function = (
                    status.source_analyzer_work_function
                )
        if status.source_inner_potential is not None:
            source_data.attrs["inner_potential"] = status.source_inner_potential

        for key, value in status.source_angle_scales.items():
            if value is None:
                source_data.attrs.pop(key, None)
            else:
                source_data.attrs[key] = value

        if status.source_configuration_missing:
            source_data.attrs.pop("configuration", None)

        self._source_configuration = status.source_configuration
        self._source_configuration_missing = status.source_configuration_missing
        self._source_input_data = source_data

    @staticmethod
    def _prepare_restored_tool_data_for_constructor(
        data: xr.DataArray, status: StateModel
    ) -> xr.DataArray:
        """Restore constructor inputs that a saved data reference can omit."""
        configuration = _kspace_conversion.kspace_configuration(data)
        if configuration is not None:
            input_coordinate_values = _kspace_conversion.kspace_input_coordinate_values(
                data
            )
            if all(value is not None for value in input_coordinate_values.values()):
                return data

        if configuration is None:
            configuration = status.source_configuration
            if configuration is None:
                return data
            data = _kspace_conversion.assign_kspace_configuration(data, configuration)

        if (
            status.configuration is not None
            and int(configuration) != status.configuration
        ):
            data = data.kspace.as_configuration(status.configuration)

        coordinate_names = _kspace_conversion.kspace_input_coordinate_names(data)
        input_coordinates = {
            name: status.input_coordinates[name]
            for name in coordinate_names
            if name in status.input_coordinates
        }
        if not input_coordinates:
            return data
        return _kspace_conversion.assign_kspace_input_coordinates(
            data,
            input_coordinates,
        )

    _OFFSET_LABELS: typing.ClassVar[dict[str, str]] = {
        "delta": "𝛿",
        "chi": "𝜒₀",
        "xi": "𝜉₀",
        "beta": "𝛽₀",
        "V0": "V₀",
        "wf": "𝜙",
    }

    _OFFSET_UNITS: typing.ClassVar[dict[str, str]] = {
        "delta": "°",
        "chi": "°",
        "xi": "°",
        "beta": "°",
        "V0": " eV",
        "wf": " eV",
    }
    _NORMAL_EMISSION_LABELS: typing.ClassVar[dict[str, str]] = {
        "alpha": "𝛼",
        "beta": "𝛽",
    }

    def __init__(
        self,
        data: xr.DataArray,
        avec: npt.NDArray | None = None,
        rotate_bz: float | None = None,
        centering: typing.Literal["P", "A", "B", "C", "F", "I", "R"] | None = None,
        *,
        cmap: str | None = None,
        gamma: float | None = None,
        data_name: str | None = None,
        initial_normal_emission: tuple[float, float] | None = None,
        initial_delta: float | None = None,
        options_model: AppOptions | None = None,
        _input_coordinates: Mapping[str, float] | None = None,
        _input_coordinate_edited_names: Iterable[str] = (),
        _configuration: AxesConfiguration | int | None = None,
    ) -> None:
        super().__init__(
            avec=avec,
            rotate_bz=rotate_bz,
            centering=centering,
            cmap=cmap,
            gamma=gamma,
            options_model=options_model,
        )

        self._argnames: dict[str, str] = {}

        self._itool: QtWidgets.QWidget | None = None
        self._bz_cache_key = None
        self._bz_cache_value = None
        self._preview_memory_estimate_key_value = None
        self._preview_memory_estimate = None
        self._output_memory_estimate_key_value = None
        self._output_memory_estimate = None
        self._pending_output_memory_preview_unavailable = False

        self._argnames["data"] = erlab.interactive.utils._tool_window_argname(
            data_name, "data", func=KspaceTool.__init__, fallback="data"
        )

        # Own the values once. Only the preview's metadata follows the controls.
        data = data.copy(deep=True)
        source_configuration = _kspace_conversion.kspace_configuration(data)
        self._source_configuration_missing = source_configuration is None
        if source_configuration is None:
            if _configuration is None:
                raise ValueError(
                    "Missing momentum-conversion configuration. "
                    "Open the tool with erlab.interactive.ktool()."
                )
            source_configuration = AxesConfiguration(int(_configuration))
            configured_data = _kspace_conversion.assign_kspace_configuration(
                data,
                source_configuration,
            )
        else:
            configured_data = data
        self._source_configuration = int(source_configuration)
        self._source_input_data = data
        if _input_coordinates is None:
            input_coordinates = _kspace_conversion.kspace_input_coordinate_values(
                configured_data
            )
            if any(value is None for value in input_coordinates.values()):
                raise ValueError(
                    "Missing scalar momentum-conversion input coordinates. "
                    "Open the tool with erlab.interactive.ktool()."
                )
            _input_coordinates = typing.cast(
                "dict[str, float]",
                input_coordinates,
            )
        self._data = _kspace_conversion.assign_kspace_input_coordinates(
            configured_data,
            _input_coordinates,
        )
        self._input_coordinates_widget = KspaceInputCoordinatesControl(
            configured_data,
            object_name_prefix="ktoolInput",
            button_text="Edit coordinates…",
        )
        self._input_coordinates_widget.set_data(
            configured_data,
            values=_input_coordinates,
            edited_names=_input_coordinate_edited_names,
        )
        self.input_coordinates_layout.addWidget(self._input_coordinates_widget)
        self._input_coordinates_widget.valuesChanged.connect(
            self._input_coordinates_changed
        )
        self._populate_configuration_combo()
        self._update_proxy = pg.SignalProxy(
            self._sigTriggerUpdate,
            delay=1 / self._UPDATE_LIMIT_HZ,
            rateLimit=self._UPDATE_LIMIT_HZ,
            slot=self._flush_debounced_update,
        )
        self._output_memory_estimate_timer = QtCore.QTimer(self)
        self._output_memory_estimate_timer.setSingleShot(True)
        self._output_memory_estimate_timer.setInterval(
            self._OUTPUT_MEMORY_ESTIMATE_DELAY_MS
        )
        self._output_memory_estimate_timer.timeout.connect(
            self._flush_output_memory_estimate
        )
        self._energy_controls_connected: bool = False

        if (
            self._data.kspace._has_eV
            and self._data.eV.size > 1
            and not self._shows_full_energy_cut()
        ):
            self._update_energy_controls()
            self.width_spin.setRange(1, len(self._data.eV))
            self._ensure_energy_control_connections()
        else:
            if "eV" in self._data.coords and self._data["eV"].size == 1:
                fixed_energy = float(self._data.eV)
                # Although spinbox will be disabled, setting range and value for
                # displaying the fixed energy value.
                self.center_spin.setRange(fixed_energy - 0.1, fixed_energy + 0.1)
                self.center_spin.setValue(fixed_energy)

            self.energy_group.setDisabled(True)

        self.bounds_supergroup.toggled.connect(
            functools.partial(self._conversion_changed, "bounds")
        )
        self.resolution_supergroup.toggled.connect(
            functools.partial(self._conversion_changed, "resolution")
        )
        self.jacobian_check.toggled.connect(
            functools.partial(self._conversion_changed, "jacobian")
        )
        self.preview_symmetry_group.toggled.connect(self.queue_update)
        self.preview_symmetry_fold_spin.valueChanged.connect(self.queue_update)

        self._rebuild_kspace_controls(
            initial_normal_emission=initial_normal_emission,
            initial_delta=initial_delta,
        )

        self.bounds_btn.clicked.connect(self.calculate_bounds)
        self.res_btn.clicked.connect(self.calculate_resolution)
        self.res_npts_check.toggled.connect(self.calculate_resolution)

        self._sync_aspect_lock()
        self.open_btn.clicked.connect(self.show_converted)
        self.copy_btn.clicked.connect(self.copy_code)
        self.update()

        if avec is not None and self.bz_group.isEnabled():
            self.bz_group.setChecked(True)
        self._reset_history_stack()

    def _ensure_energy_control_connections(self) -> None:
        if self._energy_controls_connected:
            return
        self.center_spin.valueChanged.connect(self.queue_update)
        self.width_spin.valueChanged.connect(self.queue_update)
        self._energy_controls_connected = True

    @property
    def input_coordinates(self) -> dict[str, float]:
        """Return scalar angle coordinates used by this conversion."""
        return self._input_coordinates_widget.resolved_values

    def _source_data_for_current_configuration(self) -> xr.DataArray:
        source_data = self._source_input_data
        if _kspace_conversion.kspace_configuration(source_data) is None:
            source_data = _kspace_conversion.assign_kspace_configuration(
                source_data,
                self._source_configuration,
            )
        if int(source_data.kspace.configuration) == int(
            self._data.kspace.configuration
        ):
            return source_data
        return source_data.kspace.as_configuration(self._data.kspace.configuration)

    def _rebuild_input_coordinates(
        self,
        *,
        values: Mapping[str, float | None] | None = None,
        edited_names: Iterable[str] = (),
    ) -> bool:
        self._input_coordinates_widget.set_data(
            self._source_data_for_current_configuration(),
            values=values,
            edited_names=edited_names,
        )
        if not self._input_coordinates_widget.is_complete:
            with QtCore.QSignalBlocker(self._input_coordinates_widget):
                if not self._input_coordinates_widget.edit_coordinates():
                    return False
        self._data = _kspace_conversion.assign_kspace_input_coordinates(
            self._data,
            self.input_coordinates,
        )
        return True

    @QtCore.Slot()
    def _input_coordinates_changed(self) -> None:
        old = _kspace_conversion.kspace_input_coordinate_values(self._data)
        changed = {
            f"coord:{key}"
            for key, value in self.input_coordinates.items()
            if old.get(key) != value
        }
        self._data = _kspace_conversion.assign_kspace_input_coordinates(
            self._data,
            self.input_coordinates,
        )
        self._invalidate_preview_memory_estimate()
        if hasattr(self, "_normal_emission_spins"):
            self._sync_normal_emission_offsets()
        self._commit_conversion(*changed)
        self.queue_update()

    @staticmethod
    def _clear_layout(layout: QtWidgets.QLayout) -> None:
        while layout.count():
            item = layout.takeAt(0)
            if item is None:
                continue
            widget = item.widget()
            if widget is not None:
                widget.deleteLater()

    def _rebuild_kspace_controls(
        self,
        *,
        initial_normal_emission: tuple[float, float] | None = None,
        initial_delta: float | None = None,
    ) -> None:
        self._clear_layout(self.offsets_group.layout())
        self._clear_layout(self.normal_emission_group.layout())
        self._clear_layout(self.bounds_group.layout())
        self._clear_layout(self.resolution_group.layout())

        self._offset_spins = {}
        self._normal_emission_offset_values = {}
        self._normal_emission_offset_labels = {}
        for k in self._data.kspace._valid_offset_keys:
            value = self._data.kspace.offsets[k]
            if (
                k != "delta"
                and k in self._data.coords
                and f"{k}_offset" not in self._data.attrs
            ):
                value = float(self._data[k].mean())

            if k == "delta":
                spin = QtWidgets.QDoubleSpinBox()
                spin.setObjectName("ktoolDeltaOffset")
                spin.setRange(-360, 360)
                spin.setSingleStep(0.05)
                spin.setDecimals(3)
                spin.setValue(value)
                spin.valueChanged.connect(
                    functools.partial(self._conversion_changed, "delta")
                )
                spin.setSuffix(self._OFFSET_UNITS[k])
                self._offset_spins[k] = spin
                self.offsets_group.layout().addRow(self._OFFSET_LABELS[k], spin)
            else:
                value_label = QtWidgets.QLabel()
                value_label.setObjectName(f"ktool{k.title()}OffsetValue")
                value_label.setTextFormat(QtCore.Qt.TextFormat.PlainText)
                value_label.setTextInteractionFlags(
                    QtCore.Qt.TextInteractionFlag.TextSelectableByMouse
                )
                value_label.setAlignment(
                    QtCore.Qt.AlignmentFlag.AlignRight
                    | QtCore.Qt.AlignmentFlag.AlignVCenter
                )
                value_label.setToolTip("Changes with Normal Emission.")
                value_label.setAccessibleDescription("Changes with Normal Emission.")
                self._normal_emission_offset_values[k] = 0.0
                self._normal_emission_offset_labels[k] = value_label
                self.offsets_group.layout().addRow(self._OFFSET_LABELS[k], value_label)
                self._set_normal_emission_offsets({k: value})

        if self._data.kspace._has_hv:
            self._offset_spins["V0"] = QtWidgets.QDoubleSpinBox()
            self._offset_spins["V0"].setRange(0, 100)
            self._offset_spins["V0"].setSingleStep(1)
            self._offset_spins["V0"].setDecimals(1)
            self._offset_spins["V0"].setSuffix(self._OFFSET_UNITS["V0"])
            self._offset_spins["V0"].setToolTip("Inner potential of the sample.")
            self._offset_spins["V0"].setValue(
                _kspace_conversion.kspace_inner_potential(self._data)
            )
            self._offset_spins["V0"].valueChanged.connect(
                functools.partial(self._conversion_changed, "kspace_inner_potential")
            )
            self.offsets_group.layout().addRow(
                self._OFFSET_LABELS["V0"], self._offset_spins["V0"]
            )
            self.bz_form.setRowVisible(7, False)
        else:
            self.bz_form.setRowVisible(7, True)

        self._offset_spins["wf"] = QtWidgets.QDoubleSpinBox()
        self._offset_spins["wf"].setRange(0.0, 9.999)
        self._offset_spins["wf"].setSingleStep(0.01)
        self._offset_spins["wf"].setDecimals(4)
        self._offset_spins["wf"].setSuffix(self._OFFSET_UNITS["wf"])
        self._offset_spins["wf"].setToolTip("Analyzer work function in eV.")
        self._offset_spins["wf"].setValue(
            _kspace_conversion.kspace_work_function(self._data)
        )
        self._offset_spins["wf"].valueChanged.connect(self._update_energy_controls)
        self._offset_spins["wf"].valueChanged.connect(
            functools.partial(self._conversion_changed, "kspace_work_function")
        )
        self.offsets_group.layout().addRow(
            self._OFFSET_LABELS["wf"], self._offset_spins["wf"]
        )

        self._angle_scale_spins = {}
        for axis in ("alpha", "beta"):
            if axis not in self._data.coords:  # pragma: no cover
                # Kept defensive for externally supplied tool data; supported ktool
                # inputs currently require both angle coordinates during conversion.
                continue
            spin = QtWidgets.QDoubleSpinBox()
            spin.setObjectName(f"ktool{axis.title()}Scale")
            spin.setRange(0.01, 10.0)
            spin.setSingleStep(0.01)
            spin.setDecimals(3)
            spin.setValue(self._data.kspace.angle_scales[axis])
            spin.valueChanged.connect(
                functools.partial(self._handle_angle_scale_changed, axis)
            )
            self._angle_scale_spins[axis] = spin
            axis_label = self._NORMAL_EMISSION_LABELS.get(axis, axis)
            self.offsets_group.layout().addRow(f"{axis_label} scale", spin)

        self._angle_scale_summary = QtWidgets.QLabel()
        self._angle_scale_summary.setObjectName("ktoolAngleScaleSummary")
        self._angle_scale_summary.setTextFormat(QtCore.Qt.TextFormat.PlainText)
        self._angle_scale_summary.setTextInteractionFlags(
            QtCore.Qt.TextInteractionFlag.TextSelectableByMouse
        )
        self._angle_scale_summary.setToolTip(
            "Enable angle scale controls in Preferences to change these values."
        )
        self._angle_scale_summary.setAccessibleDescription(
            self._angle_scale_summary.toolTip()
        )
        self.offsets_group.layout().addRow("Angle scales", self._angle_scale_summary)
        self._sync_angle_scale_visibility()

        self._normal_emission_spins = {}
        for axis, label in self._NORMAL_EMISSION_LABELS.items():
            spin = QtWidgets.QDoubleSpinBox()
            spin.setObjectName(f"ktoolNormalEmission{axis.title()}Spin")
            spin.setRange(-360, 360)
            spin.setSingleStep(0.01)
            spin.setDecimals(3)
            spin.setSuffix("°")
            spin.setKeyboardTracking(False)
            spin.setToolTip("Angle corresponding to sample normal emission.")
            spin.valueChanged.connect(
                functools.partial(self._update_offsets_from_normal_emission, axis)
            )
            self._normal_emission_spins[axis] = spin
            self.normal_emission_group.layout().addRow(label, spin)

        self._sync_normal_emission_spins()
        if initial_normal_emission is not None:
            self._data.kspace.set_normal(
                initial_normal_emission[0],
                initial_normal_emission[1],
                delta=initial_delta,
            )
            with QtCore.QSignalBlocker(self._offset_spins["delta"]):
                self._offset_spins["delta"].setValue(self._data.kspace.offsets["delta"])
            self._set_normal_emission_offsets(self._data.kspace.offsets)
            self._sync_normal_emission_spins()

        self._bound_spins = {}
        self._resolution_spins = {}
        for k in self._data.kspace.momentum_axes:
            for j in range(2):
                name = f"{k}{j}"
                self._bound_spins[name] = QtWidgets.QDoubleSpinBox()
                if k == "kz":
                    self._bound_spins[name].setRange(0, 100)
                else:
                    self._bound_spins[name].setRange(-10, 10)
                self._bound_spins[name].setSingleStep(0.01)
                self._bound_spins[name].setDecimals(4)
                self._bound_spins[name].valueChanged.connect(
                    functools.partial(
                        self._conversion_changed, "bounds", axis=k, limit=j
                    )
                )
                self._bound_spins[name].setSuffix(" Å⁻¹")
                self.bounds_group.layout().addRow(name, self._bound_spins[name])

            self._resolution_spins[k] = QtWidgets.QDoubleSpinBox()
            self._resolution_spins[k].setRange(0.0001, 10)
            self._resolution_spins[k].setSingleStep(0.001)
            self._resolution_spins[k].setDecimals(5)
            self._resolution_spins[k].valueChanged.connect(
                functools.partial(self._conversion_changed, "resolution", axis=k)
            )
            self._resolution_spins[k].setSuffix(" Å⁻¹")
            self.resolution_group.layout().addRow(k, self._resolution_spins[k])

        self._memory_estimate_label = QtWidgets.QLabel()
        self._memory_estimate_label.setObjectName("ktoolMemoryEstimate")
        self._memory_estimate_label.setMinimumWidth(0)
        self._memory_estimate_label.setSizePolicy(
            QtWidgets.QSizePolicy.Policy.Expanding,
            QtWidgets.QSizePolicy.Policy.Minimum,
        )
        self._memory_estimate_label.setAlignment(
            QtCore.Qt.AlignmentFlag.AlignLeft | QtCore.Qt.AlignmentFlag.AlignTop
        )
        self._memory_estimate_label.setTextFormat(QtCore.Qt.TextFormat.PlainText)
        self._memory_estimate_label.setWordWrap(True)
        self._memory_estimate_label.setTextInteractionFlags(
            QtCore.Qt.TextInteractionFlag.TextSelectableByMouse
        )
        self.resolution_group.layout().addRow(self._memory_estimate_label)
        if not self._should_defer_restore_work:
            self.calculate_bounds(commit=False)
            self.calculate_resolution(commit=False)

    def _install_graph_preview(
        self,
        preview: EvaluatedPreview,
        undo: ExitStack,
    ) -> None:
        if not self._replace_scan(preview.input_data, undo=undo):
            raise CancelledError("Momentum conversion was cancelled")

    def _bind_calculation_inputs(self, inputs: Mapping[str, xr.DataArray]) -> None:
        self._source_input_data = inputs["data"]
        # Keep edited calibration values and detach the caller's coordinate metadata.
        self._data = protected_data(
            self._data.copy(deep=False, data=self._source_input_data.data)
        )

    def _update_inputs(self, inputs: Mapping[str, xr.DataArray]) -> bool:
        if not self._replace_scan(inputs["data"]):
            return False
        self._notify_data_changed()
        return True

    def _replace_scan(
        self,
        parsed_new_data: xr.DataArray,
        *,
        undo: ExitStack | None = None,
    ) -> bool:
        status = self.tool_status
        if not parsed_new_data.kspace._interactive_compatible:
            raise ValueError(
                "Updated data is not compatible with the interactive tool."
            )
        source_configuration = _kspace_conversion.kspace_configuration(parsed_new_data)
        source_configuration_missing = source_configuration is None
        source_edited_names: frozenset[str] = frozenset()
        if source_configuration is None:
            source_result = prompt_kspace_input_coordinates(
                parsed_new_data,
                object_name_prefix="ktoolInput",
                parent=self,
            )
            if source_result is None:
                return False
            source_configuration, source_values, source_edited_names = source_result
            control_data = _kspace_conversion.assign_kspace_input_coordinates(
                _kspace_conversion.assign_kspace_configuration(
                    parsed_new_data,
                    source_configuration,
                ),
                source_values,
            )
        else:
            control_data = parsed_new_data
        if source_configuration != int(self.current_configuration):
            try:
                control_data = control_data.kspace.as_configuration(
                    self.current_configuration
                )
            except Exception as exc:
                raise ValueError(
                    "Updated data has an incompatible configuration."
                ) from exc
        resolved_input_coordinates = prompt_kspace_input_coordinates(
            control_data,
            object_name_prefix="ktoolInput",
            parent=self,
        )
        if resolved_input_coordinates is None:
            return False
        _, input_coordinates, edited_names = resolved_input_coordinates
        edited_names = frozenset((*source_edited_names, *edited_names)) & set(
            input_coordinates
        )
        status = status.model_copy(
            update={
                "input_coordinates": input_coordinates,
                "input_coordinate_edited_names": tuple(sorted(edited_names)),
                "source_configuration": int(source_configuration),
                "source_configuration_missing": source_configuration_missing,
                "source_input_coordinates": (
                    _kspace_conversion.kspace_input_coordinate_values(
                        parsed_new_data,
                        configuration=source_configuration,
                    )
                ),
                "source_analyzer_work_function": parsed_new_data.attrs.get(
                    "analyzer_work_function",
                    parsed_new_data.attrs.get("sample_workfunction"),
                ),
                "source_inner_potential": parsed_new_data.attrs.get("inner_potential"),
                "source_angle_scales": {
                    key: parsed_new_data.attrs.get(key)
                    for key in ("alpha_scale", "beta_scale")
                },
            },
        )
        new_data = self._validate_data_input(
            _kspace_conversion.assign_kspace_input_coordinates(
                control_data,
                input_coordinates,
            )
        )

        if undo is not None:
            previous = self._data, self._source_input_data, self.tool_status
            history = self._prev_states.copy(), self._next_states.copy()

            def restore() -> None:
                self._install_scan(*previous)
                self._prev_states, self._next_states = history
                self._update_history_actions()

            undo.callback(restore)
        self._install_scan(
            new_data.copy(deep=self._input_owner is None), parsed_new_data, status
        )
        return True

    def _install_scan(
        self, data: xr.DataArray, source: xr.DataArray, status: StateModel
    ) -> None:
        self._data = data
        self._source_input_data = source.copy(deep=False, data=self._data.data)
        self._source_configuration = typing.cast("int", status.source_configuration)
        self._source_configuration_missing = status.source_configuration_missing
        self._bz_cache_key = None
        self._bz_cache_value = None
        self._invalidate_preview_memory_estimate()
        self._set_configuration_combo(self._data.kspace.configuration)
        self._rebuild_input_coordinates(
            values=status.input_coordinates,
            edited_names=frozenset(status.input_coordinate_edited_names),
        )
        with self._history_suppressed():
            self._rebuild_kspace_controls()

        if (
            self._data.kspace._has_eV
            and self._data.eV.size > 1
            and not self._shows_full_energy_cut()
        ):
            self.energy_group.setDisabled(False)
            self._update_energy_controls()
            self.width_spin.setRange(1, len(self._data.eV))
            self._ensure_energy_control_connections()
        else:
            if "eV" in self._data.coords and self._data["eV"].size == 1:
                fixed_energy = float(self._data.eV)
                self.center_spin.setRange(fixed_energy - 0.1, fixed_energy + 0.1)
                self.center_spin.setValue(fixed_energy)
            self.energy_group.setDisabled(True)

        with self._history_suppressed():
            self.tool_status = status
        self._reset_history_stack()

    def validate_update_inputs(
        self, inputs: Mapping[str, xr.DataArray]
    ) -> Mapping[str, xr.DataArray]:
        return {"data": self._validate_data_input(inputs["data"])}

    def _validate_data_input(self, new_data: xr.DataArray) -> xr.DataArray:
        data = erlab.interactive.utils.parse_data(new_data)
        current_offset_keys = tuple(self._data.kspace._valid_offset_keys)
        current_momentum_axes = tuple(self._data.kspace.momentum_axes)
        current_has_hv = self._data.kspace._has_hv

        if not data.kspace._interactive_compatible:
            raise ValueError(
                "Updated data is not compatible with the interactive tool."
            )
        if int(data.kspace.configuration) != int(self.current_configuration):
            try:
                data = data.kspace.as_configuration(self.current_configuration)
            except Exception as exc:
                raise ValueError(
                    "Updated data has an incompatible configuration."
                ) from exc
        if tuple(data.kspace._valid_offset_keys) != current_offset_keys:
            raise ValueError("Updated data has incompatible offset coordinates.")
        if tuple(data.kspace.momentum_axes) != current_momentum_axes:
            raise ValueError("Updated data has incompatible momentum axes.")
        if data.kspace._has_hv != current_has_hv:
            raise ValueError("Updated data has incompatible photon-energy dimensions.")
        return data

    def _binding_energy(self) -> npt.NDArray[np.floating]:
        if hasattr(self, "_offset_spins") and "wf" in self._offset_spins:
            work_function = self._work_function
        else:
            work_function = _kspace_conversion.kspace_work_function(self._data)

        if self._data.kspace._is_energy_kinetic:
            if self._data.kspace._has_hv:
                raise ValueError(
                    "Energy axis of photon energy dependent data must be in "
                    "binding energy."
                )
            return np.asarray(
                self._data.eV.values - float(self._data.hv.values) + work_function
            )
        return np.asarray(self._data.eV.values)

    @QtCore.Slot()
    def _update_energy_controls(self) -> None:
        if not self._data.kspace._has_eV or self._data.eV.size <= 1:
            return

        energy_axis = self._binding_energy()
        e_min = float(np.nanmin(energy_axis))
        e_max = float(np.nanmax(energy_axis))
        e_step = float(np.nanmedian(np.abs(np.diff(energy_axis))))

        self.center_spin.blockSignals(True)
        self.center_spin.setRange(e_min, e_max)
        self.center_spin.setDecimals(erlab.utils.array.effective_decimals(e_step))
        self.center_spin.setSingleStep(e_step)
        self.center_spin.blockSignals(False)

    @QtCore.Slot()
    def calculate_bounds(self, *, commit: bool = True) -> None:
        data = self._assign_params(self._data.copy(deep=False))
        self._validate_kinetic_energy(
            data, context="estimating momentum bounds in ktool"
        )
        bounds = data.kspace.estimate_bounds()
        for k in data.kspace.momentum_axes:
            for j in range(2):
                name = f"{k}{j}"
                self._bound_spins[name].blockSignals(True)
                self._bound_spins[name].setValue(bounds[k][j])
                self._bound_spins[name].blockSignals(False)
        if commit:
            if self.bounds_supergroup.isChecked():
                self._commit_conversion("bounds")
            self.update()

    @QtCore.Slot()
    def calculate_resolution(self, *, commit: bool = True) -> None:
        data = self._assign_params(self._data.copy(deep=False))
        self._validate_kinetic_energy(
            data, context="estimating momentum resolution in ktool"
        )
        for k, spin in self._resolution_spins.items():
            with QtCore.QSignalBlocker(spin):
                spin.setValue(
                    data.kspace.estimate_resolution(
                        k, from_numpoints=self.res_npts_check.isChecked()
                    )
                )
        if commit:
            if self.resolution_supergroup.isChecked():
                self._commit_conversion("resolution")
            self.update()

    @QtCore.Slot()
    def queue_update(self) -> None:
        self._sigTriggerUpdate.emit()
        self._write_state()

    @QtCore.Slot(object)
    def _flush_debounced_update(self, _args: object) -> None:
        self.update()

    def _conversion_changed(
        self,
        field: str,
        _value: float | bool,
        *,
        axis: str | None = None,
        limit: int | None = None,
    ) -> None:
        if (
            axis is None
            or (
                self.bounds_supergroup
                if field == "bounds"
                else self.resolution_supergroup
            ).isChecked()
        ):
            self._commit_conversion(field, axis=axis, limit=limit)
        self.queue_update()

    def _commit_conversion(
        self,
        *fields: str,
        previous: tuple[ToolProvenanceOperation, ...] = (),
        axis: str | None = None,
        limit: int | None = None,
    ) -> None:
        edit = _kspace_conversion.KspaceConversionEdit.capture(
            self._copy_operations(),
            fields=fields,
            previous=previous,
            axis=axis,
            limit=limit,
        )
        if edit.changes:
            self._notify_output_settings_changed(self.Output.CONVERTED, edit)

    @property
    def _work_function(self) -> float:
        return float(
            np.round(
                self._offset_spins["wf"].value(), self._offset_spins["wf"].decimals()
            )
        )

    @property
    def _inner_potential(self) -> float:
        return float(
            np.round(
                self._offset_spins["V0"].value(), self._offset_spins["V0"].decimals()
            )
        )

    def _invalidate_preview_memory_estimate(self) -> None:
        self._preview_memory_estimate_key_value = None
        self._preview_memory_estimate = None
        self._output_memory_estimate_key_value = None
        self._output_memory_estimate = None

    @staticmethod
    def _mapping_token(
        mapping: dict[str, float] | dict[str, tuple[float, float]] | None,
        axes: tuple[str, ...],
    ) -> tuple[typing.Any, ...] | None:
        if mapping is None:
            return None
        return tuple((axis, mapping[axis]) for axis in axes if axis in mapping)

    def _preview_slice_token(self) -> tuple[typing.Any, ...] | None:
        if not self._data.kspace._has_eV:
            return None
        if self._shows_full_energy_cut():
            return ("full",)
        return (
            "slice",
            float(np.round(self.center_spin.value(), self.center_spin.decimals())),
            int(self.width_spin.value()),
        )

    def _preview_memory_estimate_key(
        self,
        data: xr.DataArray,
        bounds: dict[str, tuple[float, float]] | None,
        resolution: dict[str, float] | None,
    ) -> tuple[typing.Any, ...]:
        momentum_axes = tuple(self._data.kspace.momentum_axes)
        return (
            id(self._data),
            id(self._data.data),
            tuple(str(dim) for dim in self._data.dims),
            tuple(int(self._data.sizes[dim]) for dim in self._data.dims),
            self._preview_slice_token(),
            tuple(
                (axis, round(spin.value(), spin.decimals()))
                for axis, spin in self._angle_scale_spins.items()
            ),
            tuple(str(dim) for dim in data.dims),
            tuple(int(data.sizes[dim]) for dim in data.dims),
            int(self.current_configuration),
            tuple((key, self.offset_dict[key]) for key in sorted(self.offset_dict)),
            self._work_function,
            self._inner_potential if self._data.kspace._has_hv else None,
            self.bounds_supergroup.isChecked(),
            self._mapping_token(bounds, momentum_axes),
            self.resolution_supergroup.isChecked(),
            self._mapping_token(resolution, momentum_axes),
            self.jacobian_check.isChecked(),
        )

    def _output_memory_estimate_key(
        self,
        bounds: dict[str, tuple[float, float]] | None,
        resolution: dict[str, float] | None,
    ) -> tuple[typing.Any, ...]:
        momentum_axes = tuple(self._data.kspace.momentum_axes)
        return (
            id(self._data),
            id(self._data.data),
            tuple(str(dim) for dim in self._data.dims),
            tuple(int(self._data.sizes[dim]) for dim in self._data.dims),
            tuple(
                (axis, round(spin.value(), spin.decimals()))
                for axis, spin in self._angle_scale_spins.items()
            ),
            int(self.current_configuration),
            tuple((key, self.offset_dict[key]) for key in sorted(self.offset_dict)),
            self._work_function,
            self._inner_potential if self._data.kspace._has_hv else None,
            self.bounds_supergroup.isChecked(),
            self._mapping_token(bounds, momentum_axes),
            self.resolution_supergroup.isChecked(),
            self._mapping_token(resolution, momentum_axes),
            self.jacobian_check.isChecked(),
        )

    def _preview_conversion_estimate(
        self,
        data: xr.DataArray,
    ) -> _kspace_memory.KspaceConversionEstimate:
        bounds = self.bounds
        resolution = self.resolution
        key = self._preview_memory_estimate_key(data, bounds, resolution)
        if key == self._preview_memory_estimate_key_value:
            estimate = self._preview_memory_estimate
            if estimate is not None:
                estimate = dataclasses.replace(
                    estimate,
                    memory=_kspace_memory.system_memory_budget(),
                )
                self._preview_memory_estimate = estimate
                return estimate

        estimate = _kspace_memory.estimate_kspace_conversion(
            data,
            bounds=bounds,
            resolution=resolution,
            jacobian=self.jacobian_check.isChecked(),
        )
        self._preview_memory_estimate_key_value = key
        self._preview_memory_estimate = estimate
        return estimate

    def _output_conversion_estimate(
        self,
    ) -> _kspace_memory.KspaceConversionEstimate:
        bounds = self.bounds
        resolution = self.resolution
        key = self._output_memory_estimate_key(bounds, resolution)
        if key == self._output_memory_estimate_key_value:
            estimate = self._output_memory_estimate
            if estimate is not None:
                estimate = dataclasses.replace(
                    estimate,
                    memory=_kspace_memory.system_memory_budget(),
                )
                self._output_memory_estimate = estimate
                return estimate

        data, conversion = self._prepare_output_conversion()
        estimate = _kspace_memory.estimate_kspace_conversion(
            data,
            bounds=conversion.bounds,
            resolution=conversion.resolution,
            jacobian=conversion.jacobian,
        )
        self._output_memory_estimate_key_value = key
        self._output_memory_estimate = estimate
        return estimate

    def _set_memory_estimate(
        self,
        estimate: _kspace_memory.KspaceConversionEstimate,
        *,
        preview: bool = False,
    ) -> None:
        if not hasattr(self, "_memory_estimate_label"):
            return
        self._memory_estimate_label.setText(
            _kspace_ui.kspace_conversion_estimate_text(
                estimate,
                preview=preview,
            )
        )
        self._memory_estimate_label.updateGeometry()
        self._memory_estimate_label.setProperty(
            "kspaceMemoryUnsafe",
            preview or not estimate.is_safe,
        )
        style = self._memory_estimate_label.style()
        if style is not None:
            style.unpolish(self._memory_estimate_label)
            style.polish(self._memory_estimate_label)

    def _set_memory_estimate_error(self, message: str) -> None:
        if not hasattr(self, "_memory_estimate_label"):
            return
        self._memory_estimate_label.setText(message)
        self._memory_estimate_label.updateGeometry()
        self._memory_estimate_label.setProperty("kspaceMemoryUnsafe", True)
        style = self._memory_estimate_label.style()
        if style is not None:
            style.unpolish(self._memory_estimate_label)
            style.polish(self._memory_estimate_label)

    def _update_output_memory_estimate(
        self,
        *,
        preview_unavailable: bool = False,
    ) -> None:
        try:
            estimate = self._output_conversion_estimate()
        except Exception as exc:
            self._set_memory_estimate_error(str(exc))
            return
        self._set_memory_estimate(estimate, preview=preview_unavailable)

    def _queue_output_memory_estimate(
        self,
        *,
        preview_unavailable: bool = False,
    ) -> None:
        self._pending_output_memory_preview_unavailable = preview_unavailable
        self._output_memory_estimate_timer.start()

    @QtCore.Slot()
    def _flush_output_memory_estimate(self) -> None:
        preview_unavailable = self._pending_output_memory_preview_unavailable
        self._pending_output_memory_preview_unavailable = False
        self._update_output_memory_estimate(
            preview_unavailable=preview_unavailable,
        )

    def _show_output_error(self, error: Exception) -> None:
        if not isinstance(error, _kspace_memory.KspaceConversionMemoryError):
            super()._show_output_error(error)
            return
        estimate = error.estimate
        erlab.interactive.utils.MessageDialog.critical(
            self,
            _kspace_ui.kspace_conversion_memory_dialog_title(),
            _kspace_ui.kspace_conversion_memory_dialog_text(),
            informative_text=_kspace_ui.kspace_conversion_memory_dialog_info(estimate),
            detailed_text=_kspace_ui.kspace_conversion_memory_dialog_details(estimate),
            buttons=QtWidgets.QDialogButtonBox.StandardButton.Ok,
        )

    def _calculation_inputs(self) -> Mapping[str, xr.DataArray]:
        return {"data": self._source_input_data}

    def _graph_preview(self) -> erlab.interactive.utils._ToolPreview:
        from erlab._provenance._model import _SourceViewOperation

        # The editor accepts an angle scan. Each output applies its own
        # calibration and momentum conversion to that original scan.
        return erlab.interactive.utils._ToolPreview(
            data=self._source_input_data,
            settings=self._accepted_result_settings(),
            operations=(_SourceViewOperation(source_kind="full_data"),),
        )

    def _graph_output_name(self, output_id: str) -> str:
        self._image_output_definition(output_id)
        return self._copy_assign_target(self.primary_input)

    def _graph_output_operations(
        self, output_id: str
    ) -> tuple[ToolProvenanceOperation, ...]:
        self._image_output_definition(output_id)
        return self._copy_operations()

    def _prepare_output_conversion(self) -> tuple[xr.DataArray, KspaceConvertOperation]:
        data = self._source_input_data
        *setup, conversion = self._copy_operations()
        for operation in setup:
            data = operation.apply(data)
        self._validate_kinetic_energy(data, context="opening converted data from ktool")
        return data, typing.cast("KspaceConvertOperation", conversion)

    def _converted_output(self) -> xr.DataArray:
        data, conversion = self._prepare_output_conversion()
        return conversion.apply(data)

    @QtCore.Slot()
    def show_converted(self) -> None:
        try:
            with erlab.interactive.utils.wait_dialog(self, "Converting..."):
                tool = self._launch_output_imagetool(output_id=self.Output.CONVERTED)
        except _kspace_memory.KspaceConversionMemoryError as exc:
            self._show_output_error(exc)
            return
        if tool is not None:
            self._itool = tool

    def _copy_input_reference(self, input_name: str | None = None) -> str:
        if input_name is None:
            # Detected input name must be single identifier.
            # Otherwise the generated code will not apply offsets correctly.
            input_name = str(self._argnames["data"])
            if not erlab.utils.misc._is_valid_identifier(input_name):
                input_name = "data"
        return input_name

    def _copy_seed_code(
        self,
        *,
        primary_input: str | None = None,
        data: xr.DataArray | None = None,
    ) -> str:
        input_reference = self._copy_input_reference(primary_input)
        return f"{self._copy_assign_target(primary_input)} = {input_reference}"

    def _copy_operations(
        self,
        *,
        primary_input: str | None = None,
        data: xr.DataArray | None = None,
    ) -> tuple[ToolProvenanceOperation, ...]:
        alpha_normal, beta_normal = self._current_normal_emission_angles()
        return _kspace_conversion.kspace_conversion_operations(
            self._source_input_data,
            target_configuration=self._data.kspace.configuration,
            source_configuration=self._source_configuration,
            work_function=self._work_function,
            inner_potential=self._inner_potential
            if self._data.kspace._has_hv
            else None,
            normal_emission=(alpha_normal, beta_normal),
            delta=self.offset_dict["delta"],
            alpha_scale=self._data.kspace.alpha_scale,
            beta_scale=self._data.kspace.beta_scale,
            bounds=self.bounds,
            resolution=self.resolution,
            force_scalars=False,
            input_coordinates=self.input_coordinates,
            jacobian=self.jacobian_check.isChecked(),
        )

    def _copy_assign_target(
        self,
        primary_input: str | None = None,
        *,
        data: xr.DataArray | None = None,
    ) -> str:
        input_ref = self._copy_input_reference(primary_input)
        input_data_name = (
            input_ref
            if erlab.utils.misc._is_valid_identifier(input_ref)
            else "input_data"
        )
        return f"{input_data_name}_kconv"

    @property
    def bounds(self) -> dict[str, tuple[float, float]] | None:
        if self.bounds_supergroup.isChecked():
            return {
                k: (
                    float(np.round(self._bound_spins[f"{k}0"].value(), 5)),
                    float(np.round(self._bound_spins[f"{k}1"].value(), 5)),
                )
                for k in self._data.kspace.momentum_axes
            }
        return None

    @property
    def resolution(self) -> dict[str, float] | None:
        if self.resolution_supergroup.isChecked():
            return {
                k: float(np.round(self._resolution_spins[k].value(), 5))
                for k in self._data.kspace.momentum_axes
            }
        return None

    @property
    def offset_dict(self) -> dict[str, float]:
        offsets = dict(self._normal_emission_offset_values)
        offsets["delta"] = float(np.round(self._offset_spins["delta"].value(), 5))
        return {k: offsets[k] for k in self._data.kspace._valid_offset_keys}

    @property
    def angle_scale_dict(self) -> dict[str, float]:
        return {
            k: float(np.round(spin.value(), spin.decimals()))
            for k, spin in self._angle_scale_spins.items()
        }

    def _current_normal_emission_angles(self) -> tuple[float, float]:
        return _kspace_conversion.normal_emission_angles(
            self._data,
            self.offset_dict,
        )

    def _sync_angle_scales(self) -> None:
        for axis, scale in self.angle_scale_dict.items():
            attr_key = f"{axis}_scale"
            if scale == 1.0:
                self._data.attrs.pop(attr_key, None)
            else:
                self._data.kspace.angle_scales[axis] = scale
        self._sync_angle_scale_visibility()

    def _sync_angle_scale_visibility(self) -> None:
        layout = typing.cast("QtWidgets.QFormLayout", self.offsets_group.layout())
        for spin in self._angle_scale_spins.values():
            layout.setRowVisible(spin, self._show_angle_scale_controls)

        scales = self.angle_scale_dict
        self._angle_scale_summary.setText(
            ", ".join(
                f"{self._NORMAL_EMISSION_LABELS[axis]} {scale:.3f}"
                for axis, scale in scales.items()
            )
        )
        layout.setRowVisible(
            self._angle_scale_summary,
            not self._show_angle_scale_controls
            and any(scale != 1.0 for scale in scales.values()),
        )

    def _set_normal_emission_offsets(self, offsets: Mapping[str, float]) -> None:
        for key, value in offsets.items():
            if key not in self._normal_emission_offset_values:
                continue
            rounded = float(np.round(value, 3))
            if rounded == 0.0:
                rounded = 0.0
            self._normal_emission_offset_values[key] = rounded
            self._normal_emission_offset_labels[key].setText(
                f"{rounded:.3f}{self._OFFSET_UNITS[key]}"
            )

    def _handle_angle_scale_changed(self, axis: str, _value: float) -> None:
        self._sync_angle_scales()
        self._sync_normal_emission_spins()
        self._invalidate_preview_memory_estimate()
        self._commit_conversion(f"{axis}_scale")
        self.queue_update()

    @QtCore.Slot()
    def _sync_normal_emission_spins(self) -> None:
        alpha_normal, beta_normal = self._current_normal_emission_angles()

        for axis, value in {"alpha": alpha_normal, "beta": beta_normal}.items():
            spin = self._normal_emission_spins[axis]
            spin.blockSignals(True)
            spin.setValue(value)
            spin.blockSignals(False)

    def _update_offsets_from_normal_emission(self, axis: str, _value: float) -> None:
        self._sync_normal_emission_offsets()
        self._commit_conversion(axis)
        self.queue_update()

    def _sync_normal_emission_offsets(self) -> None:
        data = self._assign_params(self._data.copy(deep=False))
        data.kspace.set_normal(
            self._normal_emission_spins["alpha"].value(),
            self._normal_emission_spins["beta"].value(),
        )

        self._set_normal_emission_offsets(data.kspace.offsets)

        self._sync_normal_emission_spins()

    def _shows_full_energy_cut(self) -> bool:
        return self._data.ndim == 2 and set(self._data.dims) == {"alpha", "eV"}

    def _angle_data(self) -> xr.DataArray:
        if self._data.kspace._has_eV:
            binding_energy = self._binding_energy()
            data_binding = self._data.copy(deep=False).assign_coords(eV=binding_energy)
            if self._shows_full_energy_cut():
                return data_binding

            center, width = self.center_spin.value(), self.width_spin.value()
            arr = binding_energy
            idx = int(np.argmin(np.abs(arr - center)))
            if width == 1:
                return data_binding.isel(eV=idx)

            start = max(0, idx - width // 2)
            stop = min(arr.size, idx + (width - 1) // 2 + 1)
            if start >= stop:
                start = int(np.clip(idx, 0, arr.size - 1))
                stop = int(np.clip(idx + 1, 1, arr.size))
            return (
                data_binding.isel(eV=slice(start, stop))
                .mean("eV", skipna=True, keep_attrs=True)
                .assign_coords(eV=center)
            )
        return self._data.copy(deep=False)

    def _assign_params(self, data: xr.DataArray) -> xr.DataArray:
        return _kspace_conversion.apply_kspace_parameters(
            data,
            source_data=self._data,
            work_function=self._work_function,
            inner_potential=self._inner_potential
            if self._data.kspace._has_hv
            else None,
            offsets=self.offset_dict,
        )

    def _validate_kinetic_energy(self, data: xr.DataArray, *, context: str) -> None:
        data.kspace._check_kinetic_energy(context=context)

    @staticmethod
    def _preview_supports_symmetry(preview_data: xr.DataArray) -> bool:
        return preview_data.ndim == 2 and set(preview_data.dims) == {"kx", "ky"}

    def _preview_supports_bz(self, preview_data: xr.DataArray) -> bool:
        if preview_data.ndim != 2:
            return False
        if self._data.kspace._has_hv:
            return "kz" in preview_data.dims and (
                "kx" in preview_data.dims or "ky" in preview_data.dims
            )
        return set(preview_data.dims) == {"kx", "ky"}

    def _set_preview_symmetry_available(self, available: bool) -> None:
        if not available:
            with QtCore.QSignalBlocker(self.preview_symmetry_group):
                self.preview_symmetry_group.setChecked(False)
        self.preview_symmetry_group.setEnabled(available)

    def _set_bz_available(self, available: bool) -> None:
        if not available:
            with QtCore.QSignalBlocker(self.bz_group):
                self.bz_group.setChecked(False)
        self.bz_group.setEnabled(available)

    def _symmetrized_preview(self, preview_data: xr.DataArray) -> xr.DataArray:
        preview_data = preview_data.transpose("ky", "kx")
        return erlab.analysis.transform.symmetrize_nfold(
            preview_data,
            self.preview_symmetry_fold_spin.value(),
            axes=("ky", "kx"),
            center={"ky": 0.0, "kx": 0.0},
            reshape=False,
            order=1,
            mode="constant",
            cval=np.nan,
            prefilter=False,
        )

    def _preview_angle_data(self) -> xr.DataArray:
        # Set angle offsets
        data_ang = self._assign_params(self._angle_data())
        self._validate_kinetic_energy(data_ang, context="updating ktool preview")
        return data_ang

    def _preview_kspace_data(self, data_ang: xr.DataArray) -> xr.DataArray:
        estimate = self._preview_conversion_estimate(data_ang)
        if not estimate.is_safe:
            raise _kspace_memory.KspaceConversionMemoryError(estimate)
        return data_ang.kspace.convert(
            bounds=self.bounds,
            resolution=self.resolution,
            silent=True,
            jacobian=self.jacobian_check.isChecked(),
        )

    def get_data(self) -> tuple[xr.DataArray, xr.DataArray]:
        data_ang = self._preview_angle_data()
        data_k = self._preview_kspace_data(data_ang)
        return data_ang, data_k

    def _clear_kspace_preview_for_memory_refusal(
        self,
        angle_data: xr.DataArray | None = None,
    ) -> None:
        if angle_data is None:
            angle_data = self._preview_angle_data()
        self.images[0].setDataArray(angle_data.T)
        self.images[1].clear()
        self.images[1].data_array = None
        self._set_preview_symmetry_available(False)
        self._set_bz_available(False)
        self.overlays.set_available(False)
        self.update_bz()
        self.sigInfoChanged.emit()

    @QtCore.Slot()
    def update(self) -> None:
        self._run_or_defer_restore_work(
            self._update_now,
            run_on_show=True,
        )

    def _update_now(self) -> None:
        try:
            ang, k = self.get_data()
        except _kspace_memory.KspaceConversionMemoryError:
            ang = self._preview_angle_data()
            self._clear_kspace_preview_for_memory_refusal(ang)
            self._queue_output_memory_estimate(preview_unavailable=True)
            self._write_state()
            return
        k_preview = k.T
        preview_symmetry_available = self._preview_supports_symmetry(k_preview)
        self._set_preview_symmetry_available(preview_symmetry_available)
        if preview_symmetry_available:
            k_preview = k_preview.transpose("ky", "kx")
        if preview_symmetry_available and self.preview_symmetry_group.isChecked():
            k_preview = self._symmetrized_preview(k_preview)
        bz_available = self._preview_supports_bz(k_preview)
        self._set_bz_available(bz_available)
        self.images[0].setDataArray(ang.T)
        self.images[1].setDataArray(k_preview)
        self._update_overlays(ang, available=preview_symmetry_available)
        self.sigInfoChanged.emit()
        self._queue_output_memory_estimate()
        self.update_bz()
        self._write_state()

    def _update_overlays(self, angle_data: xr.DataArray, *, available: bool) -> None:
        self.overlays.set_available(available)
        if not available:
            return
        accessor = angle_data.kspace
        energy = float(np.asarray(accessor._kinetic_energy).item())
        params = accessor.angle_params
        scales = (accessor.alpha_scale, accessor.beta_scale)
        axes = tuple(angle_data.dims)
        forward = erlab.analysis.kspace.get_kconv_forward(accessor.configuration)
        inverse = erlab.analysis.kspace.get_kconv_inverse(accessor.configuration)

        def display_to_momentum(x, y):
            alpha, beta = (x, y) if axes == ("alpha", "beta") else (y, x)
            return forward(alpha * scales[0], beta * scales[1], energy, **params)

        def momentum_to_display(kx, ky):
            with np.errstate(invalid="ignore", divide="ignore"):
                alpha, beta = inverse(kx, ky, None, energy, **params)
                actual_x, actual_y = forward(alpha, beta, energy, **params)
                valid = np.isclose(actual_x, kx, atol=1e-8, rtol=1e-7) & np.isclose(
                    actual_y, ky, atol=1e-8, rtol=1e-7
                )
                alpha = np.where(valid, alpha / scales[0], np.nan)
                beta = np.where(valid, beta / scales[1], np.nan)
            return (alpha, beta) if axes == ("alpha", "beta") else (beta, alpha)

        display_scales = scales if axes == ("alpha", "beta") else scales[::-1]
        self.overlays.set_projection(
            momentum_to_display,
            display_to_momentum,
            token=(
                int(accessor.configuration),
                energy,
                tuple(params.items()),
                scales,
                axes,
            ),
            max_step=(90 / abs(display_scales[0]), 90 / abs(display_scales[1])),
        )
        self.overlays.redraw()

    @staticmethod
    def _bz_digest_array(values: npt.ArrayLike) -> bytes:
        """Return a compact digest for cached BZ geometry inputs."""
        arr = np.ascontiguousarray(np.asarray(values, dtype=float))
        digest = hashlib.blake2b(digest_size=16)
        digest.update(np.asarray(arr.shape, dtype=np.int64).tobytes())
        digest.update(arr.tobytes())
        return digest.digest()

    def _bz_cache_token(self, converted_slice: xr.DataArray) -> tuple[typing.Any, ...]:
        """Build a cache key for the currently displayed BZ overlay geometry."""
        lattice_token = tuple(np.round(self._avec.ravel(), 8))
        base_token: tuple[typing.Any, ...] = (
            lattice_token,
            self.centering_combo.currentText(),
            round(self.rot_spin.value(), 6),
            tuple(converted_slice.dims),
        )

        if self._data.kspace._has_hv:
            kp_dim = next(d for d in converted_slice.dims if d != "kz")
            other = "kx" if kp_dim == "ky" else "ky"
            return (
                *base_token,
                kp_dim,
                self._bz_digest_array(converted_slice[kp_dim].values),
                self._bz_digest_array(converted_slice["kz"].values),
                self._bz_digest_array(converted_slice[other].values),
            )

        return (
            *base_token,
            round(self.kz_spin.value(), 6),
            self._bz_digest_array(converted_slice["kx"].values),
            self._bz_digest_array(converted_slice["ky"].values),
        )

    def _exact_hv_bz_surface(
        self, converted_slice: xr.DataArray
    ) -> tuple[
        str,
        npt.NDArray[np.floating],
        npt.NDArray[np.floating],
        npt.NDArray[np.floating],
    ]:
        """Build the sampled 3D momentum surface used for exact ``hv`` BZ overlays."""
        kp_dim = next(d for d in converted_slice.dims if d != "kz")
        plot_dims = ("kz", kp_dim)
        kx_vals = np.asarray(
            converted_slice["kx"]
            .broadcast_like(converted_slice)
            .reset_coords(drop=True)
            .transpose(*plot_dims),
            dtype=float,
        )
        ky_vals = np.asarray(
            converted_slice["ky"]
            .broadcast_like(converted_slice)
            .reset_coords(drop=True)
            .transpose(*plot_dims),
            dtype=float,
        )
        kz_vals = np.asarray(
            converted_slice["kz"]
            .broadcast_like(converted_slice)
            .reset_coords(drop=True)
            .transpose(*plot_dims),
            dtype=float,
        )
        surface = np.stack([kx_vals, ky_vals, kz_vals], axis=-1)
        return (
            typing.cast("str", kp_dim),
            np.asarray(converted_slice[kp_dim].values, dtype=float),
            np.asarray(converted_slice["kz"].values, dtype=float),
            surface,
        )

    def get_bz_lines(
        self,
    ) -> tuple[
        list[npt.NDArray[np.floating]],
        npt.NDArray[np.floating],
        npt.NDArray[np.floating],
    ]:
        avec_primitive = erlab.lattice.to_primitive(
            self._avec, centering_type=self.centering_combo.currentText()
        )
        bvec = erlab.lattice.to_reciprocal(avec_primitive)
        converted_slice: xr.DataArray | None = self.images[1].data_array
        if converted_slice is None or not self._preview_supports_bz(converted_slice):
            return [], np.zeros((0, 2)), np.zeros((0, 2))

        cache_token = self._bz_cache_token(converted_slice)
        if cache_token == self._bz_cache_key and self._bz_cache_value is not None:
            return self._bz_cache_value

        rot: float = self.rot_spin.value()

        if self._data.kspace._has_hv:
            bvec = erlab.lattice._rotate_bvec_about_kz(bvec, rot)
            kp_dim = next(d for d in converted_slice.dims if d != "kz")
            other = "kx" if kp_dim == "ky" else "ky"
            other_values = np.asarray(converted_slice[other].values, dtype=float)
            if other_values.size == 1:
                kp_vals = np.asarray(converted_slice[kp_dim].values, dtype=float)
                kz_vals = np.asarray(converted_slice["kz"].values, dtype=float)
                fixed = other_values.item()
                # The horizontal axis follows the slit and the vertical axis is +kz.
                if kp_dim == "kx":
                    plane_point = np.array([0.0, fixed, 0.0])
                    plane_x = (1.0, 0.0, 0.0)
                else:
                    plane_point = np.array([fixed, 0.0, 0.0])
                    plane_x = (0.0, 1.0, 0.0)
                section = erlab.lattice.get_bz_slice(
                    bvec,
                    plane_point=plane_point,
                    plane_normal=np.cross(plane_x, (0.0, 0.0, 1.0)),
                    plane_x=plane_x,
                    plane_bounds=(
                        float(np.nanmin(kp_vals)),
                        float(np.nanmax(kp_vals)),
                        float(np.nanmin(kz_vals)),
                        float(np.nanmax(kz_vals)),
                    ),
                    return_midpoints=True,
                )
                segments, vertices, midpoints = typing.cast(
                    "tuple[npt.NDArray, npt.NDArray, npt.NDArray]", section
                )
                lines = list(segments)
            else:
                _, plot_x, plot_y, surface = self._exact_hv_bz_surface(converted_slice)
                lines, vertices, midpoints = typing.cast(
                    "tuple[list[npt.NDArray[np.floating]],"
                    " npt.NDArray[np.floating], npt.NDArray[np.floating]]",
                    erlab.lattice.get_surface_bz(
                        bvec,
                        plot_x,
                        plot_y,
                        surface,
                        return_midpoints=True,
                    ),
                )
        else:
            kx_vals = converted_slice["kx"].values
            ky_vals = converted_slice["ky"].values
            segments, vertices, midpoints = erlab.lattice.get_in_plane_bz(
                bvec,
                kz=self.kz_spin.value() * np.pi / self.c_spin.value(),
                angle=rot,
                bounds=(kx_vals.min(), kx_vals.max(), ky_vals.min(), ky_vals.max()),
                return_midpoints=True,
            )
            lines = list(segments)

        self._bz_cache_key = cache_token
        self._bz_cache_value = (lines, vertices, midpoints)
        return self._bz_cache_value


def ktool(
    data: xr.DataArray,
    avec: npt.NDArray | None = None,
    rotate_bz: float | None = None,
    centering: typing.Literal["P", "A", "B", "C", "F", "I", "R"] | None = None,
    *,
    cmap: str | None = None,
    gamma: float | None = None,
    data_name: str | None = None,
    initial_normal_emission: tuple[float, float] | None = None,
    initial_delta: float | None = None,
    options_model: AppOptions | None = None,
    execute: bool | None = None,
    _initial_delta_from_guideline: bool = False,
) -> KspaceTool | None:
    """Interactive momentum conversion tool.

    This tool can also be accessed with :meth:`DataArray.kspace.interactive`, or from
    the ``View`` menu of an ImageTool window.

    Parameters
    ----------
    data
        Data to convert. Currently supports constant energy slices (2D data with alpha
        and beta dimensions), 2D angle-energy cuts with alpha and eV dimensions and a
        fixed or assigned beta coordinate, and all 3D data that has eV and alpha
        dimensions, including maps and photon energy dependent data.
    avec : array-like, optional
        Real-space lattice vectors as a 2x2 or 3x3 numpy array. If provided, the
        Brillouin zone boundary overlay will be calculated based on these vectors. If
        given as a 2x2 array, the third row and column will be assumed to be all 0. You
        can use utilities from :mod:`erlab.lattice` to construct these vectors.
    rotate_bz
        Rotation of the reciprocal lattice about kz in degrees, from positive kx
        toward positive ky. The axes of the momentum preview stay fixed.

        .. versionchanged:: 3.31.0
            Corrected the 90 degree offset in constant-kz overlays. Photon energy
            scans now use the displayed momentum axes for both fixed and varying
            transverse momentum.
    centering
        Optional centering type to convert the conventional unit cell into a primitive
        one. Must be one of ``"P"`` (primitive), ``"A"``, ``"B"``, ``"C"``, ``"I"``
        (body-centered), ``"F"`` (face-centered), and ``"R"`` (rhombohedral).
    cmap : str, optional
        Name of the colormap to use.
    gamma
        Initial gamma value for the colormap.
    data_name
        Name of the data variable in the generated code. If not provided, the name is
        automatically determined.
    initial_normal_emission
        Optional pair of ``(alpha, beta)`` values used once during initialization to
        seed the normal emission controls and derived angle offsets.
    initial_delta
        Optional delta value to apply alongside ``initial_normal_emission``.
    """
    if data_name is None:
        try:
            data_name = str(varname.argname("data", func=ktool, vars_only=False))
        except varname.VarnameRetrievingError:
            data_name = "data"

    with erlab.interactive.utils.setup_qapp(execute):
        resolved_input_coordinates = prompt_kspace_input_coordinates(
            data,
            object_name_prefix="ktoolInput",
        )
        if resolved_input_coordinates is None:
            return None
        configuration, input_coordinates, edited_names = resolved_input_coordinates
        if (
            _initial_delta_from_guideline
            and initial_delta is not None
            and _kspace_conversion.kspace_configuration(data) is None
            and configuration == AxesConfiguration.Type2
        ):
            initial_delta *= -1
        win = KspaceTool(
            data,
            avec=avec,
            rotate_bz=rotate_bz,
            centering=centering,
            cmap=cmap,
            gamma=gamma,
            data_name=data_name,
            initial_normal_emission=initial_normal_emission,
            initial_delta=initial_delta,
            options_model=options_model,
            _input_coordinates=input_coordinates,
            _input_coordinate_edited_names=edited_names,
            _configuration=configuration,
        )
        win.show()
        win.raise_()
        win.activateWindow()

    return win
