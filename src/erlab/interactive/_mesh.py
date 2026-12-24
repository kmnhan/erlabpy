__all__ = ["meshtool"]

import contextlib
import dataclasses
import enum
import importlib.resources
import json
import os
import typing
from collections.abc import Mapping

import numpy as np
import numpy.typing as npt
import pydantic
import pyqtgraph as pg
import scipy.fft
import varname
import xarray as xr
from qtpy import QtCore, QtWidgets

import erlab
from erlab._provenance._calculation import CompletedCalculation
from erlab._provenance._checkpoint import checkpoint_data
from erlab._provenance._model import ToolProvenanceSpec, script
from erlab._provenance._operations import RemoveMeshOperation, TransposeOperation
from erlab._provenance._settings import ExecutionSettings

if typing.TYPE_CHECKING:
    from erlab._provenance._calculation import CalculationResult
    from erlab._provenance._records import Application


@dataclasses.dataclass(frozen=True)
class _MeshResult:
    """One accepted calculation and the plots produced with it."""

    operation: RemoveMeshOperation
    settings: ExecutionSettings
    corrected: xr.DataArray
    mesh: xr.DataArray
    shift: xr.DataArray | None
    log_magnitude_corr: npt.NDArray
    mask: npt.NDArray

    @classmethod
    def from_calculation(
        cls,
        operation: RemoveMeshOperation,
        settings: ExecutionSettings,
        result: "CalculationResult",
    ) -> typing.Self:
        shift, _, corrected_fft, mask = result.auxiliary
        return cls(
            operation,
            settings,
            result.data,
            result.secondary[0],
            shift,
            corrected_fft,
            mask,
        )


class MeshTool(erlab.interactive.utils.ToolWindow):
    tool_name = "meshtool"
    _COPY_GRAPH_PREVIEW: typing.ClassVar[bool] = True
    COPY_PROVENANCE: typing.ClassVar = (
        erlab.interactive.utils.ToolScriptProvenanceDefinition(
            start_label="Start from current meshtool input data",
            operations_method="_corrected_provenance",
            active_name="corrected",
            seed_code_method="_provenance_seed_code",
        )
    )

    class Output(enum.StrEnum):
        CORRECTED = "meshtool.corrected_output"
        MESH = RemoveMeshOperation.secondary_id

    IMAGE_TOOL_OUTPUTS: typing.ClassVar = {
        Output.CORRECTED: erlab.interactive.utils.ToolImageOutputDefinition(
            data_method="_corrected_output",
            provenance=COPY_PROVENANCE,
            result_key="corrected",
        ),
        Output.MESH: erlab.interactive.utils.ToolImageOutputDefinition(
            data_method="_mesh_output",
            result_key="mesh",
            additional_result=True,
            provenance=erlab.interactive.utils.ToolScriptProvenanceDefinition(
                start_label="Start from current meshtool input data",
                operations_method="_mesh_provenance",
                active_name="mesh",
                seed_code_method="_provenance_seed_code",
            ),
        ),
    }

    @property
    def preview_imageitem(self) -> pg.ImageItem:
        return self.main_image

    def _emit_info_changed(self, *_args: typing.Any) -> None:
        self.sigInfoChanged.emit()
        self._write_state()

    class StateModel(pydantic.BaseModel):
        data_name: str = "data"
        first_order_peaks: list[list[int]]
        order: int
        n_pad: int
        roi_hw: int
        k: float
        feather: float
        undo_edge_correction: bool
        method: str

    @property
    def tool_status(self) -> StateModel:
        return self.StateModel(
            data_name=self.data_name,
            first_order_peaks=[
                [self._data.alpha.size // 2, self._data.eV.size // 2],
                [self.p0_spin0.value(), self.p0_spin1.value()],
                [self.p1_spin0.value(), self.p1_spin1.value()],
            ],
            order=self.order_spin.value(),
            n_pad=self.n_pad_spin.value(),
            roi_hw=self.roi_hw_spin.value(),
            k=self.k_spin.value(),
            feather=self.feather_spin.value(),
            undo_edge_correction=self.undo_edge_correction_check.isChecked(),
            method=self.method_combo.currentText(),
        )

    @tool_status.setter
    def tool_status(self, status: StateModel) -> None:
        self.data_name = status.data_name
        with contextlib.ExitStack() as stack:
            if self._dataset_restore_in_progress:
                for widget in (
                    self.p0_spin0,
                    self.p0_spin1,
                    self.p1_spin0,
                    self.p1_spin1,
                    self.order_spin,
                    self.n_pad_spin,
                    self.roi_hw_spin,
                    self.k_spin,
                    self.feather_spin,
                    self.undo_edge_correction_check,
                    self.method_combo,
                ):
                    stack.enter_context(QtCore.QSignalBlocker(widget))
            self.p0_spin0.setValue(int(status.first_order_peaks[1][0]))
            self.p0_spin1.setValue(int(status.first_order_peaks[1][1]))
            self.p1_spin0.setValue(int(status.first_order_peaks[2][0]))
            self.p1_spin1.setValue(int(status.first_order_peaks[2][1]))

            self.order_spin.setValue(status.order)
            self.n_pad_spin.setValue(status.n_pad)
            self.roi_hw_spin.setValue(status.roi_hw)
            self.k_spin.setValue(status.k)
            self.feather_spin.setValue(status.feather)
            self.undo_edge_correction_check.setChecked(status.undo_edge_correction)
            self.method_combo.setCurrentText(status.method)
        if self._dataset_restore_in_progress:
            self._update_target_pos()

    @property
    def tool_data(self) -> xr.DataArray:
        return self._data_view(self._data)

    @property
    def info_text(self) -> str:
        from erlab.utils.formatting import (
            format_darr_shape_html,
            format_html_accent,
            format_html_table,
        )

        status = self.tool_status
        rows = [
            ("Method", status.method),
            (
                "Peak 1",
                f"({status.first_order_peaks[1][0]}, {status.first_order_peaks[1][1]})",
            ),
            (
                "Peak 2",
                f"({status.first_order_peaks[2][0]}, {status.first_order_peaks[2][1]})",
            ),
            ("Order", str(status.order)),
            ("Padding", str(status.n_pad)),
            ("ROI half-width", str(status.roi_hw)),
            ("k", str(status.k)),
            ("Feather", str(status.feather)),
            (
                "Undo edge correction",
                "On" if status.undo_edge_correction else "Off",
            ),
            (
                "Corrected output",
                "Available" if self._corrected is not None else "Unavailable",
            ),
            ("Mesh output", "Available" if self._mesh is not None else "Unavailable"),
        ]
        return (
            f"<b>{self.tool_name}</b>"
            + format_darr_shape_html(self.tool_data)
            + "<br><b>Setup</b>"
            + format_html_table(
                [[format_html_accent(key), value] for key, value in rows]
            )
        )

    def __init__(self, data: xr.DataArray, *, data_name: str | None = None) -> None:
        self.data_name = erlab.interactive.utils._tool_window_argname(
            data_name, "data", func=MeshTool.__init__, fallback="data"
        )

        # Initialize UI
        super().__init__()
        erlab.interactive.utils.load_ui(
            str(importlib.resources.files(erlab.interactive).joinpath("meshtool.ui")),
            self,
        )

        self._data = checkpoint_data(data)
        self._result: _MeshResult | None = None
        self._update_output_controls()
        self._itool_corr: QtWidgets.QWidget | None = None
        self._itool_mesh: QtWidgets.QWidget | None = None

        graphics_layout = typing.cast("pg.GraphicsLayoutWidget", self.graphics_layout)
        # Saving a hidden tool can leave plot resizes pending. Dispose of the
        # plots while their view is still alive, before Qt deletes child widgets.
        self.destroyed.connect(graphics_layout.scene().clear)
        graphics_layout.setContentsMargins(0, 0, 0, 0)
        graphics_layout.ci.setSpacing(0)

        col0 = graphics_layout.addLayout(0, 0, 6, 1)
        col0.layout.setVerticalSpacing(0)

        col1 = graphics_layout.addLayout(0, 1, 6, 1)
        col1.layout.setVerticalSpacing(0)

        self.image_plots: list[pg.PlotItem] = [
            col0.addPlot(0, 0),
            col0.addPlot(1, 0),
            col0.addPlot(2, 0),
        ]
        self.add_label(self.image_plots[0], "Original Data")
        self.add_label(self.image_plots[1], "Mesh Removed Data")
        self.add_label(self.image_plots[2], "Extracted Mesh")

        self.fft_plots: list[pg.PlotItem] = [
            col1.addPlot(0, 0),
            col1.addPlot(1, 0),
            col1.addPlot(2, 0),
        ]
        self.add_label(self.fft_plots[0], "FFT of Original Data")
        self.add_label(self.fft_plots[1], "FFT of Mesh Removed Data")
        self.add_label(self.fft_plots[2], "FFT Mask")

        self.main_image = erlab.interactive.utils.xImageItem(axisOrder="row-major")
        self.corr_image = erlab.interactive.utils.xImageItem(axisOrder="row-major")
        self.mesh_image = erlab.interactive.utils.xImageItem(axisOrder="row-major")
        self.image_plots[0].addItem(self.main_image)
        self.image_plots[1].addItem(self.corr_image)
        self.image_plots[2].addItem(self.mesh_image)

        self.main_fft_image = erlab.interactive.utils.xImageItem(axisOrder="row-major")
        self.corr_fft_image = erlab.interactive.utils.xImageItem(axisOrder="row-major")
        self.mask_fft_image = erlab.interactive.utils.xImageItem(axisOrder="row-major")
        self.fft_plots[0].addItem(self.main_fft_image)
        self.fft_plots[1].addItem(self.corr_fft_image)
        self.fft_plots[2].addItem(self.mask_fft_image)

        self.p0_target = pg.TargetItem(pen=(255, 255, 0, 200), brush=(0, 0, 0, 0))
        self.p1_target = pg.TargetItem(pen=(255, 255, 0, 200), brush=(0, 0, 0, 0))
        self.fft_plots[0].addItem(self.p0_target)
        self.fft_plots[0].addItem(self.p1_target)

        self.higher_order_targets: list[pg.TargetItem] = []

        self._run_or_defer_restore_work(
            self._restore_initial_preview,
            run_on_show=True,
        )

        opts = erlab.interactive.options.model
        for img in (self.main_image, self.corr_image):
            img.set_colormap(
                opts.colors.cmap.name, gamma=0.5, reverse=opts.colors.cmap.reverse
            )
        self.mesh_image.set_colormap("bwr", gamma=1.0, reverse=False)

        for img in (self.main_fft_image, self.corr_fft_image):
            img.set_colormap(opts.colors.cmap.name, gamma=0.5, reverse=False)

        self.mask_fft_image.set_colormap("gray", gamma=1.0, reverse=True)

        self.cbar_data = erlab.interactive.colors.BetterColorBarItem(
            image=(self.main_image, self.corr_image)
        )
        col0.addItem(self.cbar_data, 0, 1, 2, 1)

        self.cbar_mesh = erlab.interactive.colors.BetterColorBarItem(
            image=self.mesh_image
        )
        self.cbar_mesh.setSpanRegion((0.5, 1.5))
        col0.addItem(self.cbar_mesh, 2, 1)

        self.cbar_fft = erlab.interactive.colors.BetterColorBarItem(
            image=(self.main_fft_image, self.corr_fft_image)
        )
        col1.addItem(self.cbar_fft, 0, 1, 2, 1)

        self.cbar_mask = erlab.interactive.colors.BetterColorBarItem(
            image=self.mask_fft_image
        )
        col1.addItem(self.cbar_mask, 2, 1)

        for cbar in (self.cbar_data, self.cbar_mesh, self.cbar_fft, self.cbar_mask):
            cbar.set_dimensions(horiz_pad=30, vert_pad=30)
            cbar.setPreferredWidth(60)
        self._register_plot_appearance("data", self.cbar_data)
        self._register_plot_appearance("mesh", self.cbar_mesh)
        self._register_plot_appearance("fft", self.cbar_fft)
        self._register_plot_appearance("mask", self.cbar_mask)

        for i in range(1, len(self.image_plots)):
            self.image_plots[i].setXLink(self.image_plots[0])
            self.image_plots[i].setYLink(self.image_plots[0])

        for i in range(1, len(self.fft_plots)):
            self.fft_plots[i].setXLink(self.fft_plots[0])
            self.fft_plots[i].setYLink(self.fft_plots[0])

        self.p0_spin0.setMaximum(self._data.alpha.size - 1)
        self.p0_spin1.setMaximum(self._data.eV.size - 1)
        self.p1_spin0.setMaximum(self._data.alpha.size - 1)
        self.p1_spin1.setMaximum(self._data.eV.size - 1)

        # Set plot visibility
        for plot in self.image_plots:
            plot.vb.setDefaultPadding(0)
            if plot != self.image_plots[-1]:
                plot.hideAxis("bottom")
            plot.vb.autoRange()

        for plot in self.fft_plots:
            plot.vb.setDefaultPadding(0)
            if plot != self.fft_plots[-1]:
                plot.hideAxis("bottom")
            plot.vb.autoRange()
        self._connect_signals()
        self._reset_history_stack()

    def _connect_signals(self) -> None:
        self.auto_btn.clicked.connect(self.auto_find_peaks)
        self.go_btn.clicked.connect(self.update)

        self.order_spin.valueChanged.connect(self._update_higher_order_targets)
        self.order_spin.valueChanged.connect(self._emit_info_changed)

        self.p0_spin0.valueChanged.connect(self._update_target_pos)
        self.p0_spin1.valueChanged.connect(self._update_target_pos)
        self.p1_spin0.valueChanged.connect(self._update_target_pos)
        self.p1_spin1.valueChanged.connect(self._update_target_pos)
        self.p0_spin0.valueChanged.connect(self._emit_info_changed)
        self.p0_spin1.valueChanged.connect(self._emit_info_changed)
        self.p1_spin0.valueChanged.connect(self._emit_info_changed)
        self.p1_spin1.valueChanged.connect(self._emit_info_changed)

        self.p0_target.sigPositionChanged.connect(self._target_moved)
        self.p1_target.sigPositionChanged.connect(self._target_moved)

        self.undo_edge_correction_check.toggled.connect(self.set_data_beforecalc)
        self.undo_edge_correction_check.toggled.connect(self._emit_info_changed)
        self.n_pad_spin.setKeyboardTracking(False)
        self.n_pad_spin.valueChanged.connect(self._update_input_fft)
        self.n_pad_spin.valueChanged.connect(self._emit_info_changed)
        self.roi_hw_spin.valueChanged.connect(self._emit_info_changed)
        self.k_spin.valueChanged.connect(self._emit_info_changed)
        self.feather_spin.valueChanged.connect(self._emit_info_changed)
        self.method_combo.currentTextChanged.connect(self._emit_info_changed)

        self.itool_corr_btn.clicked.connect(self._corr_itool)
        self.itool_mesh_btn.clicked.connect(self._mesh_itool)

        self.save_mesh_btn.clicked.connect(self.save_mesh)
        self.copy_btn.clicked.connect(self.copy_code)

    @staticmethod
    def add_label(plot: pg.PlotItem, text: str) -> None:
        label = pg.LabelItem(text, size="11pt")
        label.setParentItem(plot.getViewBox())
        label.anchor((0, 0), (0, 0), offset=(5, 0))

    def get_reduced(self) -> tuple[xr.DataArray, npt.NDArray]:
        if not hasattr(self, "_data_averaged"):
            self._data_averaged = self.reduce_to_cut(self._data).compute()
        reduced = self._data_averaged
        if self.undo_edge_correction_check.isChecked():
            _, reduced = erlab.analysis.mesh.auto_correct_curvature(reduced)

        return reduced, self._padded_fft(reduced, self.n_pad_spin.value())

    @staticmethod
    def _padded_fft(reduced: xr.DataArray, n_pad: int) -> npt.NDArray:
        image = erlab.analysis.mesh.pad_and_taper(reduced.fillna(0).values, n_pad)
        return np.log(np.abs(scipy.fft.fftshift(scipy.fft.fft2(image))).clip(min=1e-15))

    @QtCore.Slot(int)
    def _update_input_fft(self, n_pad: int) -> None:
        # Reuse the displayed cut, including any curvature correction. A
        # deferred window will compute its first FFT when shown.
        if (cut := self.main_image.data_array) is not None:
            self.main_fft_image.setImage(
                erlab.analysis.mesh.unpad(self._padded_fft(cut.T, n_pad), n_pad)
            )

    # Keep initial keyword-only so toggled(bool) cannot reset the result images.
    @QtCore.Slot()
    def set_data_beforecalc(self, *, initial: bool = False) -> None:
        self._discard_restore_work(self._restore_initial_preview)
        reduced, log_magnitude = self.get_reduced()
        n_pad: int = self.tool_status.n_pad

        log_magnitude_unpadded = erlab.analysis.mesh.unpad(log_magnitude, n_pad)

        self.main_image.setDataArray(reduced.T, update_labels=initial)
        self.main_fft_image.setImage(log_magnitude_unpadded)
        if initial:
            self.corr_image.setDataArray(reduced.T)

            placeholder = xr.ones_like(reduced.T)
            placeholder = placeholder + np.cos(np.deg2rad(placeholder.alpha * 24))
            self.mesh_image.setDataArray(placeholder)
            self.corr_fft_image.setImage(log_magnitude_unpadded)
            self.mask_fft_image.setImage(placeholder.values.T)

    def _restore_initial_preview(self) -> None:
        self.set_data_beforecalc(initial=True)
        if self._result is not None:
            self._show_result(self._result)
        self._update_target_pos()

    @QtCore.Slot()
    def _update_target_pos(self) -> None:
        with (
            QtCore.QSignalBlocker(self.p0_target),
            QtCore.QSignalBlocker(self.p1_target),
        ):
            self.p0_target.setPos(self.p0_spin1.value(), self.p0_spin0.value())
            self.p1_target.setPos(self.p1_spin1.value(), self.p1_spin0.value())
        self._update_higher_order_targets()

    @QtCore.Slot()
    def _target_moved(self) -> None:
        with (
            QtCore.QSignalBlocker(self.p0_spin0),
            QtCore.QSignalBlocker(self.p0_spin1),
            QtCore.QSignalBlocker(self.p1_spin0),
            QtCore.QSignalBlocker(self.p1_spin1),
        ):
            p0_pos = self.p0_target.pos()
            p1_pos = self.p1_target.pos()
            self.p0_spin0.setValue(int(p0_pos.y()))
            self.p0_spin1.setValue(int(p0_pos.x()))
            self.p1_spin0.setValue(int(p1_pos.y()))
            self.p1_spin1.setValue(int(p1_pos.x()))
        self._update_higher_order_targets()
        self._emit_info_changed()

    @QtCore.Slot()
    def _update_higher_order_targets(self) -> None:
        image = self.main_fft_image.image
        if image is None:
            return

        status = self.tool_status
        order: int = status.order
        first_order: list[list[int]] = status.first_order_peaks

        higher_order = erlab.analysis.mesh.higher_order_peaks(
            first_order,
            order=order,
            shape=image.shape,
            include_center=False,
            only_upper=False,
        )[2:]

        while len(self.higher_order_targets) < len(higher_order):
            target = pg.TargetItem(
                movable=False, symbol="o", pen="cyan", brush=(0, 0, 0, 0)
            )
            self.fft_plots[0].addItem(target)
            self.higher_order_targets.append(target)

        while len(self.higher_order_targets) > len(higher_order):
            target = self.higher_order_targets.pop()
            self.fft_plots[0].removeItem(target)
            target.deleteLater()

        for i, target in enumerate(self.higher_order_targets):
            pos = higher_order[i]
            target.setPos(pos[1], pos[0])

    def get_params_dict(self) -> dict[str, typing.Any]:
        return self.tool_status.model_dump(exclude={"data_name"})

    @staticmethod
    def reduce_to_cut(darr: xr.DataArray) -> xr.DataArray:
        core_dims = ("alpha", "eV")
        other_dims = tuple(dim for dim in darr.dims if dim not in core_dims)
        if other_dims:
            darr = darr.mean(other_dims)
        return darr.transpose(*core_dims)

    @QtCore.Slot()
    def auto_find_peaks(self) -> None:
        reduced, log_magnitude = self.get_reduced()
        peaks = (
            erlab.analysis.mesh.find_peaks(
                log_magnitude,
                bins=self.bins_spin.value(),
                n_peaks=2,
                plot=False,
            )
            - self.tool_status.n_pad
        )
        try:
            erlab.analysis.mesh._validate_first_order_peaks(
                peaks, typing.cast("tuple[int, int]", reduced.shape)
            )
        except ValueError as exc:
            if self._show_warning_if_not_in_manager("Peak detection failed", str(exc)):
                return
            raise

        with self._history_suppressed():
            self.p0_spin0.setValue(int(peaks[1, 0]))
            self.p0_spin1.setValue(int(peaks[1, 1]))
            self.p1_spin0.setValue(int(peaks[2, 0]))
            self.p1_spin1.setValue(int(peaks[2, 1]))
        self._write_state()

    @property
    def _corrected(self) -> xr.DataArray | None:
        return None if self._result is None else self._result.corrected

    @property
    def _mesh(self) -> xr.DataArray | None:
        return None if self._result is None else self._result.mesh

    def _update_output_controls(self) -> None:
        ready = self._result is not None
        tip = (
            "Uses the last result. Select Go! to apply changed settings."
            if ready
            else "Select Go! to remove the mesh first."
        )
        for button in (self.itool_corr_btn, self.itool_mesh_btn, self.save_mesh_btn):
            button.setEnabled(ready)
            button.setToolTip(tip)
        self.copy_btn.setToolTip(
            tip if ready else "Copy code for the current settings."
        )

    @QtCore.Slot()
    def update(self) -> None:
        self._flush_restore_work(self._restore_initial_preview)
        with erlab.interactive.utils.wait_dialog(self, "Removing mesh..."):
            operation = RemoveMeshOperation(**self.get_params_dict())
            if (owner := self._calculation_node) is not None:
                owner.graph.apply_tool(owner.uid, operation)
                return
            settings = ExecutionSettings.capture()
            completed = CompletedCalculation(self._data, operation, settings)
            view = completed.view()
            result = _MeshResult.from_calculation(operation, settings, view)
            with self._standalone_calculation():
                self._show_result(result)
                self.main_fft_image.setImage(view.auxiliary[1])
                self._result = result
                self._completed_calculation = completed
                self._update_output_controls()

    def _show_result(self, result: _MeshResult) -> None:
        corrected = self.reduce_to_cut(result.corrected).compute()
        mesh = result.mesh
        if result.shift is not None:
            # The previews follow the shifted FFT grid. The outputs keep the
            # original coordinates, even if the controls change before opening.
            corrected = erlab.analysis.transform.shift(
                corrected, result.shift, "eV", shift_coords=False, order=1, cval=0.0
            )
            mesh = erlab.analysis.transform.shift(
                mesh, result.shift, "eV", shift_coords=False, order=1, cval=0.0
            )
        self.corr_image.setDataArray(corrected.T, update_labels=False)
        self.mesh_image.setDataArray(mesh.T, update_labels=False)
        self.corr_fft_image.setImage(result.log_magnitude_corr)
        self.mask_fft_image.setImage(result.mask)

    def _persistence_data_items(self) -> Mapping[str, xr.DataArray]:
        items = dict(super()._persistence_data_items())
        if (result := self._result) is not None:
            items.update(
                corrected_fft=xr.DataArray(result.log_magnitude_corr),
                mask=xr.DataArray(result.mask),
            )
            if result.shift is not None:
                items["shift"] = result.shift
        return items

    def _append_persistence_payload(self, ds: xr.Dataset) -> xr.Dataset:
        if not self._saving_graph_inputs and (result := self._result) is not None:
            ds.attrs["mesh_operation"] = result.operation.model_dump_json()
            ds.attrs["mesh_execution"] = json.dumps(result.settings.as_dict())
        return ds

    def _restore_persistence_data_items(
        self, data_items: Mapping[str, xr.DataArray], ds: xr.Dataset
    ) -> None:
        if "mesh_operation" in ds.attrs:
            if self._result is not None:
                raise ValueError("Duplicate mesh settings in workspace")
            self._restore_result(
                RemoveMeshOperation.model_validate_json(ds.attrs["mesh_operation"]),
                ExecutionSettings.from_options(json.loads(ds.attrs["mesh_execution"])),
                data_items,
            )

    def _restore_graph_calculation(
        self, application: "Application", data_items: Mapping[str, xr.DataArray]
    ) -> None:
        if not isinstance(application.operation, RemoveMeshOperation):
            raise TypeError("Missing recorded mesh operation")
        self._restore_result(application.operation, application.execution, data_items)

    def _restore_result(
        self,
        operation: RemoveMeshOperation,
        settings: ExecutionSettings,
        data_items: Mapping[str, xr.DataArray],
    ) -> None:
        self._completed_calculation = None
        self._result = _MeshResult(
            operation,
            settings,
            data_items["corrected"],
            data_items["mesh"],
            data_items.get("shift"),
            data_items["corrected_fft"].values,
            data_items["mask"].values,
        )
        self._update_output_controls()
        self._run_or_defer_restore_work(self._restore_initial_preview, run_on_show=True)

    def _can_recalculate(self) -> bool:
        # Mesh removal starts only when the user runs it with confirmed settings.
        return False

    def _initial_calculation(self):
        if self._result is None:
            return ()
        if self._completed_calculation is not None:
            return self._completed_calculation
        self._result.settings.check_current()
        return (self._result.operation,)

    def _bind_calculation_inputs(self, inputs: Mapping[str, xr.DataArray]) -> None:
        self._data = inputs["data"]
        self.__dict__.pop("_data_averaged", None)

    def _prepare_graph_view(self, calculation):
        status = self.tool_status
        result = calculation.result
        prepared = None
        if result is not None:
            prepared = _MeshResult.from_calculation(
                calculation.application.operation,
                calculation.application.execution,
                result,
            )

        def draw():
            if prepared is None:
                self._install_scan(calculation.inputs["data"], status, None)
                self._reset_history_stack()
            else:
                self._result = prepared
                self._update_output_controls()
                self._show_result(prepared)
                self.main_fft_image.setImage(result.auxiliary[1])

        return draw

    def _update_inputs(self, inputs: Mapping[str, xr.DataArray]) -> None:
        status = self.tool_status
        if self._source_refreshing:
            previous, result = self._data, self._result

            def restore() -> None:
                self._install_scan(previous, status, result)

            self._retain_before_input_change(status, restore)
        self._install_scan(inputs["data"], status, None)
        self._notify_data_changed()
        self._reset_history_stack()

    def _install_scan(
        self, data: xr.DataArray, status: StateModel, result: _MeshResult | None
    ) -> None:
        self._data = data
        self._completed_calculation = None
        self._result = result
        self._update_output_controls()
        self.__dict__.pop("_data_averaged", None)

        max_alpha = self._data.alpha.size - 1
        max_ev = self._data.eV.size - 1
        for spin, maximum in (
            (self.p0_spin0, max_alpha),
            (self.p1_spin0, max_alpha),
            (self.p0_spin1, max_ev),
            (self.p1_spin1, max_ev),
        ):
            spin.setMaximum(maximum)

        with self._history_suppressed():
            self.tool_status = status
            self._restore_initial_preview()

    def validate_update_inputs(
        self, inputs: Mapping[str, xr.DataArray]
    ) -> Mapping[str, xr.DataArray]:
        data = erlab.interactive.utils.parse_data(inputs["data"])
        if not all(dim in data.dims for dim in {"alpha", "eV"}):
            raise ValueError("Input DataArray must have 'alpha' and 'eV' dimensions.")
        return {"data": data}

    @QtCore.Slot()
    def _corr_itool(self) -> None:
        if self._corrected is not None:  # pragma: no branch
            tool = self._launch_output_imagetool(output_id=self.Output.CORRECTED)
            if tool is not None:
                self._itool_corr = tool

    @QtCore.Slot()
    def _mesh_itool(self) -> None:
        if self._mesh is not None:  # pragma: no branch
            tool = self._launch_output_imagetool(output_id=self.Output.MESH)
            if tool is not None:
                self._itool_mesh = tool

    def detached_output_imagetool_provenance(
        self, data: xr.DataArray, *, source: QtCore.QObject | None = None
    ) -> ToolProvenanceSpec | None:
        # The plot menu opens the displayed cut. Keep a snapshot for FFTs,
        # placeholders, shifted images and averages.
        if source is self.main_image:
            if self._data.ndim != 2 or self.undo_edge_correction_check.isChecked():
                return None
            return script(
                TransposeOperation(dims=data.dims),
                start_label="Start from current meshtool input data",
                seed_code=self._provenance_seed_code(primary_input=self.primary_input),
                active_name="original",
                script_inputs=self.script_inputs,
            )
        if self._result is None or self._result.shift is not None:
            return None
        if source is self.mesh_image:
            return self.output_imagetool_provenance(self.Output.MESH, data)
        if source is self.corr_image and self._result.corrected.ndim == 2:
            spec = self.current_provenance_spec()
            if spec is not None and data.dims != self._result.corrected.dims:
                return spec.append_operations(TransposeOperation(dims=data.dims))
            return spec
        return None

    def _mesh_provenance_operation(
        self,
        *,
        output: typing.Literal["corrected", "mesh"],
    ) -> RemoveMeshOperation:
        if self._result is not None:
            return self._result.operation.model_copy(update={"output": output})
        return RemoveMeshOperation(**self.get_params_dict(), output=output)

    def _provenance_seed_code(
        self,
        *,
        primary_input: str | None = None,
        data: xr.DataArray | None = None,
    ) -> str:
        del data
        return f"derived = {primary_input or self.data_name}"

    def _corrected_provenance(
        self,
        *,
        primary_input: str | None = None,
        data: xr.DataArray | None = None,
    ) -> RemoveMeshOperation:
        del primary_input, data
        return self._mesh_provenance_operation(output="corrected")

    def _mesh_provenance(
        self,
        *,
        primary_input: str | None = None,
        data: xr.DataArray | None = None,
    ) -> RemoveMeshOperation:
        del primary_input, data
        return self._mesh_provenance_operation(output="mesh")

    def _corrected_output(self) -> xr.DataArray | None:
        return self._corrected

    def _mesh_output(self) -> xr.DataArray | None:
        return self._mesh

    @QtCore.Slot()
    def save_mesh(self) -> None:
        if self._mesh is None:
            QtWidgets.QMessageBox.warning(
                self,
                "No mesh data",
                "No mesh data to save. Please run the mesh removal first.",
            )
            return

        dialog = QtWidgets.QFileDialog()
        dialog.setFileMode(QtWidgets.QFileDialog.FileMode.AnyFile)
        dialog.setAcceptMode(QtWidgets.QFileDialog.AcceptMode.AcceptSave)
        dialog.setNameFilters(["xarray HDF5 Files (*.h5)", "All files (*)"])

        last_dir = pg.PlotItem.lastFileDir
        if not last_dir:
            last_dir = erlab.interactive.imagetool.manager._get_recent_directory()
        if not last_dir:
            last_dir = os.getcwd()

        dialog.setDirectory(os.path.join(last_dir, "mesh.h5"))

        if dialog.exec():
            filename = dialog.selectedFiles()[0]
            self._mesh.to_netcdf(filename, engine="h5netcdf", invalid_netcdf=True)
            pg.PlotItem.lastFileDir = os.path.dirname(filename)


def meshtool(
    data: xr.DataArray, data_name: str | None = None, *, execute: bool | None = None
) -> MeshTool:
    """Interactive tool for mesh removal.

    This tool can also be accessed from the menu in ImageTool.

    Parameters
    ----------
    data
        Data to extract the mesh from. The data dimensions must include 'alpha' and
        'eV'. All other dimensions are averaged over to extract the mesh pattern.
    data_name
        Name of the data variable in the generated code. If not provided, the name is
        automatically determined.
    """
    if data_name is None:
        try:
            data_name = str(varname.argname("data", func=meshtool, vars_only=False))
        except varname.VarnameRetrievingError:
            data_name = "data"

    if not all(dim in data.dims for dim in {"alpha", "eV"}):
        raise ValueError("Input DataArray must have 'alpha' and 'eV' dimensions.")

    with erlab.interactive.utils.setup_qapp(execute):
        win = MeshTool(data, data_name=data_name)
        win.show()
        win.raise_()
        win.activateWindow()

    return win
