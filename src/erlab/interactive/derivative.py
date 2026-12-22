"""Interactive tool for visualizing dispersive data.

.. image:: ../images/dtool_light.png
    :align: center
    :alt: Derivative tool screenshot
    :class: only-light

.. only:: format_html

    .. image:: ../images/dtool_dark.png
        :align: center
        :alt: Derivative tool screenshot
        :class: only-dark
"""

from erlab._provenance._model import ToolProvenanceOperation, ToolProvenanceSpec
from erlab._provenance._operations import (
    BoxcarFilterOperation,
    FillNaOperation,
    GaussianFilterOperation,
    ImageDerivativeOperation,
    TransposeOperation,
    UniformInterpolationOperation,
)
from erlab._provenance._settings import ExecutionSettings

__all__ = ["dtool"]

import contextlib
import enum
import importlib.resources
import typing
from collections.abc import Callable, Hashable, Mapping
from dataclasses import dataclass

import numpy as np
import pydantic
import pyqtgraph as pg
import xarray as xr
from qtpy import QtCore, QtWidgets

import erlab
from erlab._provenance._checkpoint import checkpoint_data, protected_data

if typing.TYPE_CHECKING:
    import varname

    from erlab._provenance._graph import EvaluatedPreview
    from erlab._provenance._records import Application
else:
    import lazy_loader as _lazy

    varname = _lazy.load("varname")


@dataclass(frozen=True)
class _DerivativePreview:
    data: xr.DataArray
    has_nan: bool
    processed: xr.DataArray
    result: xr.DataArray
    settings: ExecutionSettings
    operations: tuple[ToolProvenanceOperation, ...]


class DerivativeTool(erlab.interactive.utils.ToolWindow):
    tool_name = "dtool"
    _OUTPUT_TRANSPOSE: typing.ClassVar = TransposeOperation()
    COPY_PROVENANCE: typing.ClassVar = (
        erlab.interactive.utils.ToolScriptProvenanceDefinition(
            start_label="Start from current dtool input data",
            operations_method="_copy_provenance",
            active_name="result",
            seed_code_method="_provenance_seed_code",
        )
    )

    class Output(enum.StrEnum):
        RESULT = "dtool.result"

    IMAGE_TOOL_OUTPUTS: typing.ClassVar = {
        Output.RESULT: erlab.interactive.utils.ToolImageOutputDefinition(
            data_method="_result_output_data",
            provenance=erlab.interactive.utils.ToolScriptProvenanceDefinition(
                start_label="Start from current dtool input data",
                operations_method="_output_provenance",
                active_name="result",
                seed_code_method="_provenance_seed_code",
            ),
        )
    }

    @property
    def preview_imageitem(self) -> pg.ImageItem:
        return self.images[1]

    class StateModel(pydantic.BaseModel):
        data_name: str
        data_has_nan: bool = False
        execution_options: dict[str, bool | str] = pydantic.Field(default_factory=dict)
        interp: bool
        nx_value: int
        ny_value: int
        cutoffs: tuple[float, float]
        smooth: bool
        smooth_mode: typing.Literal[0, 1]
        sx_value: float
        sy_value: float
        sn_value: int
        process_mode: typing.Literal[0, 1, 2, 3, 4]
        mode_kwargs: dict[str, typing.Any]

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
        info += "<b>Preprocessing</b><br>"
        if self.interp_group.isChecked():
            info += f"Interpolate to ({status.nx_value}, {status.ny_value})<br>"
        else:
            info += "No interpolation<br>"

        if status.smooth:
            info += (
                f"Smoothing: {self.smooth_combo.currentText()} "
                f"({status.sx_value}, {status.sy_value}), "
                f"{status.sn_value} times<br>"
            )
        else:
            info += "No smoothing<br>"

        info += "<br>"
        info += "<b>Method</b><br>"

        method_strings = (
            "Second derivative",
            "Scaled Laplace",
            "1D Curvature",
            "2D Curvature",
            "Minimum Gradient",
        )
        info += method_strings[status.process_mode]

        info += "<br>Parameters:"

        info += format_html_table(
            [
                [format_html_accent(k, em_space=True), v]
                for k, v in status.mode_kwargs.items()
            ]
        )

        return info

    @property
    def tool_status(self) -> StateModel:
        return self.StateModel(
            data_name=self.data_name,
            data_has_nan=self.data_has_nan,
            execution_options=self._result_settings.as_dict(),
            interp=self.interp_group.isChecked(),
            nx_value=self.nx_spin.value(),
            ny_value=self.ny_spin.value(),
            cutoffs=(self.lo_spin.value(), self.hi_spin.value()),
            smooth=self.smooth_group.isChecked(),
            smooth_mode=self.smooth_combo.currentIndex(),
            sx_value=self.sx_spin.value(),
            sy_value=self.sy_spin.value(),
            sn_value=self.sn_spin.value(),
            process_mode=self.tab_widget.currentIndex(),
            mode_kwargs=self.process_kwargs,
        )

    @tool_status.setter
    def tool_status(self, status: StateModel) -> None:
        self._pause_update = True

        self.data_name: str = status.data_name
        self.data_has_nan = status.data_has_nan
        if status.execution_options:
            self._result_settings = ExecutionSettings.from_options(
                status.execution_options
            )
        self.interp_group.setChecked(status.interp)
        self.nx_spin.setValue(status.nx_value)
        self.ny_spin.setValue(status.ny_value)
        self.lo_spin.setValue(status.cutoffs[0])
        self.hi_spin.setValue(status.cutoffs[1])
        self.smooth_group.setChecked(status.smooth)
        self.smooth_combo.setCurrentIndex(status.smooth_mode)
        self.sx_spin.setValue(status.sx_value)
        self.sy_spin.setValue(status.sy_value)
        self.sn_spin.setValue(status.sn_value)
        self.tab_widget.setCurrentIndex(status.process_mode)
        self._restore_derivative_axis(status.mode_kwargs)
        match self.tab_widget.currentIndex():
            case 1:
                self.lapl_factor_spin.setValue(status.mode_kwargs["factor"])
            case 2:
                self.curv1d_a0_spin.setValue(status.mode_kwargs["a0"])
            case 3:
                self.curv_a0_spin.setValue(status.mode_kwargs["a0"])
                self.curv_factor_spin.setValue(status.mode_kwargs["factor"])

        self._pause_update = False
        self.update_preprocess()

    def _restore_derivative_axis(self, kwargs: Mapping[typing.Any, typing.Any]) -> None:
        if "coord" in kwargs:
            button = self.x_radio if kwargs["coord"] == self.xdim else self.y_radio
            button.setChecked(True)
        elif "along" in kwargs:
            button = (
                self.x_radio_curv1d
                if kwargs["along"] == self.xdim
                else self.y_radio_curv1d
            )
            button.setChecked(True)

    @property
    def tool_data(self) -> xr.DataArray:
        return self._data_view(self._data)

    data = tool_data

    def __init__(self, data: xr.DataArray, *, data_name: str | None = None) -> None:
        self.data_name = erlab.interactive.utils._tool_window_argname(
            data_name, "data", func=DerivativeTool.__init__, fallback="data"
        )

        # Initialize UI
        super().__init__()
        erlab.interactive.utils.load_ui(
            str(importlib.resources.files(erlab.interactive).joinpath("dtool.ui")), self
        )

        self.setWindowTitle("")

        self._pause_update = False  # To temporarily pause updates during state changes

        self._data = checkpoint_data(
            self.validate_update_inputs({"data": data})["data"]
        )
        self.data_has_nan = bool(self._data.isnull().any())
        if self.data_has_nan and not self._dataset_restore_in_progress:
            self.show()
            QtWidgets.QMessageBox.warning(
                self,
                "Warning",
                "Input DataArray contains NaN values. These will be filled with zeros.",
            )
        self._result: xr.DataArray = self._data
        self._processed_data: xr.DataArray = self._data
        self._result_settings = ExecutionSettings.capture()
        self._result_operations: tuple[ToolProvenanceOperation, ...] = ()

        self.xdim: Hashable = self._data.dims[1]
        self.ydim: Hashable = self._data.dims[0]

        self.reset_smooth()
        self.reset_interp()

        self.interp_group.setChecked(False)

        self.images: tuple[
            erlab.interactive.utils.xImageItem, erlab.interactive.utils.xImageItem
        ] = (
            erlab.interactive.utils.xImageItem(axisOrder="row-major"),
            erlab.interactive.utils.xImageItem(axisOrder="row-major"),
        )
        self.hists: tuple[pg.HistogramLUTItem, pg.HistogramLUTItem] = (
            pg.HistogramLUTItem(),
            pg.HistogramLUTItem(),
        )
        self.plots: list[pg.PlotItem] = []

        for i in range(2):
            plot = self.graphics_layout.addPlot(i, 0, 1, 1)
            self.plots.append(plot)
            self.graphics_layout.addItem(self.hists[i], i, 1)
            plot.addItem(self.images[i])
            self.hists[i].setImageItem(self.images[i])
            self._register_plot_appearance(("input", "result")[i], self.hists[i])
            # plot.showGrid(x=True, y=True, alpha=0.5)

        self.plots[0].setXLink(self.plots[1])
        self.plots[0].setYLink(self.plots[1])

        self.interp_rst_btn.clicked.connect(self.reset_interp)
        self.smooth_rst_btn.clicked.connect(self.reset_smooth)
        self.smooth_combo.currentIndexChanged.connect(self.refresh_smooth_mode)

        self.interp_group.toggled.connect(self.update_preprocess)
        self.smooth_group.toggled.connect(self.update_preprocess)
        self.nx_spin.valueChanged.connect(self.update_preprocess)
        self.ny_spin.valueChanged.connect(self.update_preprocess)
        self.sx_spin.valueChanged.connect(self.update_preprocess)
        self.sy_spin.valueChanged.connect(self.update_preprocess)
        self.sn_spin.valueChanged.connect(self.update_preprocess)

        self.hi_spin.valueChanged.connect(self.update_color_limits)
        self.lo_spin.valueChanged.connect(self.update_color_limits)

        self.tab_widget.currentChanged.connect(self.update_result)
        self.x_radio.clicked.connect(self.update_result)
        self.y_radio.clicked.connect(self.update_result)
        self.lapl_factor_spin.valueChanged.connect(self.update_result)
        self.curv1d_a0_spin.valueChanged.connect(self.update_result)
        self.x_radio_curv1d.clicked.connect(self.update_result)
        self.y_radio_curv1d.clicked.connect(self.update_result)
        self.curv_a0_spin.valueChanged.connect(self.update_result)
        self.curv_factor_spin.valueChanged.connect(self.update_result)

        self._itool: QtWidgets.QWidget | None = None

        self.open_btn.clicked.connect(self.open_itool)
        self.copy_btn.clicked.connect(self.copy_code)

        self.update_preprocess()
        self._write_state()

    @QtCore.Slot()
    def reset_smooth(self) -> None:
        self.sx_spin.blockSignals(True)
        self.sy_spin.blockSignals(True)
        self.sx_spin.setValue(1.0)
        self.sy_spin.setValue(1.0)
        self.sx_spin.blockSignals(False)
        self.sy_spin.blockSignals(False)
        self.sn_spin.setValue(1)

    @QtCore.Slot()
    def reset_interp(self) -> None:
        self.nx_spin.setValue(self._data.sizes[self.xdim])
        self.ny_spin.setValue(self._data.sizes[self.ydim])

    @QtCore.Slot()
    def refresh_smooth_mode(self) -> None:
        match self.smooth_combo.currentIndex():
            case 0:
                self.sx_spin.setDecimals(4)
                self.sy_spin.setDecimals(4)
            case 1:
                self.sx_spin.setDecimals(0)
                self.sy_spin.setDecimals(0)
        self.update_preprocess()

    @property
    def smooth_args(self) -> dict[Hashable, float]:
        return self._smooth_args(self._data)

    def _smooth_args(self, data: xr.DataArray) -> dict[Hashable, float]:
        ydim, xdim = data.dims
        sx_value = round(self.sx_spin.value(), self.sx_spin.decimals())
        sy_value = round(self.sy_spin.value(), self.sy_spin.decimals())
        match self.smooth_combo.currentIndex():
            case 0:
                xcoords, ycoords = data[xdim].values, data[ydim].values
                xinc = np.abs(xcoords[1] - xcoords[0]) if xcoords.size > 1 else 1.0
                yinc = np.abs(ycoords[1] - ycoords[0]) if ycoords.size > 1 else 1.0

                sx_value, sy_value = (
                    round(sx_value * xinc, erlab.utils.array.effective_decimals(xinc)),
                    round(sy_value * yinc, erlab.utils.array.effective_decimals(yinc)),
                )
            case _:
                sx_value, sy_value = int(sx_value), int(sy_value)

        out = {}
        if sx_value > 0:
            out[xdim] = sx_value
        if sy_value > 0:
            out[ydim] = sy_value
        return out

    @property
    def result(self) -> xr.DataArray:
        self._flush_restore_work(self._update_result_now)
        return self._data_view(self._result)

    @result.setter
    def result(self, value: xr.DataArray) -> None:
        self._require_standalone()
        self._result_operations = ()
        self._preprocess_changed = True
        self._result = value
        self.update_image()

    @property
    def processed_data(self) -> xr.DataArray:
        self._flush_restore_work(self._update_result_now)
        return self._data_view(self._processed_data)

    @QtCore.Slot()
    def update_color_limits(self) -> None:
        if not self._pause_update:
            self._clear_manual_plot_levels("result")
            self.update_image()

    @QtCore.Slot()
    def update_image(self) -> None:
        if not self._pause_update:
            self.images[1].setDataArray(
                self._result,
                levels=self.get_levels(self._result.values),
            )
            self._write_state()

    def get_levels(self, data) -> tuple[float, float]:
        cutoff = (self.lo_spin.value(), self.hi_spin.value())
        pu, pl = np.percentile(data, [100 - cutoff[1], cutoff[0]])
        return max(pl, data.min()), min(pu, data.max())

    @QtCore.Slot()
    def update_preprocess(self) -> None:
        if not self._pause_update:
            self._preprocess_changed = True
            self.update_result()

    @property
    def process_func(self) -> Callable:
        match self.tab_widget.currentIndex():
            case 0:
                return erlab.analysis.image.diffn
            case 1:
                return erlab.analysis.image.scaled_laplace
            case 2:
                return erlab.analysis.image.curvature1d
            case 3:
                return erlab.analysis.image.curvature
            case _:
                return erlab.analysis.image.minimum_gradient

    @property
    def process_kwargs(self) -> dict[str, typing.Any]:
        match self.tab_widget.currentIndex():
            case 0:
                return {
                    "coord": self.xdim if self.x_radio.isChecked() else self.ydim,
                    "order": 2,
                }
            case 1:
                return {
                    "factor": np.round(
                        self.lapl_factor_spin.value(), self.lapl_factor_spin.decimals()
                    )
                }
            case 2:
                return {
                    "along": self.xdim
                    if self.x_radio_curv1d.isChecked()
                    else self.ydim,
                    "a0": np.round(
                        self.curv1d_a0_spin.value(), self.curv1d_a0_spin.decimals()
                    ),
                }
            case 3:
                return {
                    "a0": np.round(
                        self.curv_a0_spin.value(), self.curv_a0_spin.decimals()
                    ),
                    "factor": np.round(
                        self.curv_factor_spin.value(), self.curv_factor_spin.decimals()
                    ),
                }
            case _:
                return {}

    @QtCore.Slot()
    def update_result(self) -> None:
        if not self._pause_update:
            self._run_or_defer_restore_work(
                self._update_result_now,
                run_on_show=True,
            )

    def _update_result_now(self) -> None:
        restoring = self._dataset_restore_in_progress or self._flushing_restore_work
        request = None if restoring else self._calculation_request()
        settings = self._result_settings if restoring else ExecutionSettings.capture()
        with (
            settings.scope(),
            self._coalesce_provenance_changes(),
            self._install_calculation(request) as undo,
        ):
            preview = self._calculate_preview(
                self._data, self.data_has_nan, preprocess=self._preprocess_changed
            )
            if request is not None:
                undo.callback(self._undo_preview_installation())
            self._show_preview(preview, preprocess=self._preprocess_changed)

    def _calculate_preview(
        self,
        data: xr.DataArray,
        has_nan: bool | None = None,
        *,
        preprocess: bool = True,
    ) -> _DerivativePreview:
        if has_nan is None:
            has_nan = bool(data.isnull().any())
        derivative = self._derivative_operation()
        settings = ExecutionSettings.capture()
        if preprocess:
            operations = self._preprocess_operations(data, has_nan)
            processed = data
            for operation in operations:
                processed = operation.apply(processed)
        else:
            operations = self._result_operations[:-1]
            processed = self._processed_data
        return _DerivativePreview(
            data,
            has_nan,
            processed,
            derivative.apply(processed),
            settings,
            (*operations, derivative),
        )

    def _show_preview(self, preview: _DerivativePreview, *, preprocess: bool) -> None:
        first_preview = not self._result_operations
        self._result_settings = preview.settings
        self._result_operations = preview.operations
        if preprocess:
            self._data = preview.data
            self.data_has_nan = preview.has_nan
            self.ydim, self.xdim = self._data.dims
            derivative = typing.cast("ImageDerivativeOperation", preview.operations[-1])
            self._restore_derivative_axis(derivative.kwargs)
            self._processed_data = protected_data(preview.processed)
            self._preprocess_changed = False
            self.images[0].setDataArray(self._processed_data)
            if first_preview:
                self.plots[0].autoRange()
        self._result = protected_data(preview.result)
        self.update_image()

    @QtCore.Slot()
    def open_itool(self) -> None:
        tool = self._launch_output_imagetool(output_id=self.Output.RESULT)
        if tool is not None:
            self._itool = tool

    def _bind_calculation_inputs(self, inputs: Mapping[str, xr.DataArray]) -> None:
        self._data = inputs["data"]
        if len(self._result_operations) <= 1:
            self._processed_data = self._data

    def _update_inputs(self, inputs: Mapping[str, xr.DataArray]) -> None:
        self._replace_preview(self._calculate_preview(inputs["data"]))
        self._notify_data_changed()

    def _replace_preview(self, preview: _DerivativePreview) -> None:
        with self._history_suppressed():
            # A listener can read the result as soon as the preview is shown.
            self._discard_restore_work(self._update_result_now)
            self._show_preview(preview, preprocess=True)
        self._reset_history_stack()

    def _install_graph_preview(
        self,
        preview: "EvaluatedPreview",
        undo: contextlib.ExitStack,
    ) -> None:
        undo.callback(self._undo_preview_installation())
        self._replace_preview(
            _DerivativePreview(
                preview.input_data,
                isinstance(preview.operations[0], FillNaOperation),
                preview.processed,
                preview.data,
                preview.execution,
                preview.operations,
            )
        )

    def _undo_preview_installation(self) -> Callable[[], None]:
        # Reading the public properties would compute a deferred preview.
        previous = _DerivativePreview(
            self._data,
            self.data_has_nan,
            self._processed_data,
            self._result,
            self._result_settings,
            self._result_operations,
        )
        axis = self.process_kwargs
        changed = self._preprocess_changed
        deferred = self._deferred_restore_work.copy()
        images = [
            (
                image.data_array,
                image.getLevels(),
                plot.viewRect(),
                plot.getViewBox().autoRangeEnabled(),
            )
            for image, plot in zip(self.images, self.plots, strict=True)
        ]
        history = self._prev_states.copy(), self._next_states.copy()
        pending = self._history_write_pending

        def restore() -> None:
            self._data = previous.data
            self.data_has_nan = previous.has_nan
            self.ydim, self.xdim = self._data.dims
            self._restore_derivative_axis(axis)
            self._processed_data = previous.processed
            self._result = previous.result
            self._result_settings = previous.settings
            self._result_operations = previous.operations
            self._preprocess_changed = changed
            self._deferred_restore_work = deferred
            self._prev_states, self._next_states = history
            self._history_write_pending = pending
            if pending:
                self._history_write_timer.start()
            self._update_history_actions()
            for index, (array, levels, rect, auto) in enumerate(images):
                image = self.images[index]
                if array is None:
                    # The first preview also sets the axis labels and ranges.
                    image.clear()
                    image.data_array = None
                    self.hists[index].plot.clear()
                    self.hists[index].setLevels(*levels)
                    plot = self.plots[index]
                    plot.setLabels(left="", bottom="")
                    plot.setRange(rect, padding=0)
                    plot.enableAutoRange(x=auto[0], y=auto[1])
                else:
                    image.setDataArray(array, levels=levels)

        return restore

    def validate_update_inputs(
        self, inputs: Mapping[str, xr.DataArray]
    ) -> Mapping[str, xr.DataArray]:
        data = erlab.interactive.utils.parse_data(inputs["data"])
        if data.ndim != 2:
            raise ValueError("Input DataArray must be 2D")
        return {"data": data}

    def _preprocess_operations(
        self, data: xr.DataArray, has_nan: bool
    ) -> tuple[ToolProvenanceOperation, ...]:
        operations: list[ToolProvenanceOperation] = []
        if has_nan:
            operations.append(FillNaOperation(value=0.0))
        if self.interp_group.isChecked():
            operations.append(
                UniformInterpolationOperation(
                    sizes={
                        data.dims[1]: self.nx_spin.value(),
                        data.dims[0]: self.ny_spin.value(),
                    }
                )
            )
        if self.smooth_group.isChecked():
            smooth_args = self._smooth_args(data)
            if self.smooth_combo.currentIndex() == 0:
                operations.extend(
                    GaussianFilterOperation(sigma=smooth_args)
                    for _ in range(self.sn_spin.value())
                    if smooth_args
                )
            else:
                boxcar_sizes = {
                    dim: int(size) for dim, size in smooth_args.items() if size > 1
                }
                operations.extend(
                    BoxcarFilterOperation(size=boxcar_sizes)
                    for _ in range(self.sn_spin.value())
                    if boxcar_sizes
                )
        return tuple(operations)

    def _derivative_operation(self) -> ImageDerivativeOperation:
        return ImageDerivativeOperation(
            method=typing.cast(
                "typing.Literal['diffn', 'scaled_laplace', 'curvature1d', "
                "'curvature', 'minimum_gradient']",
                self.process_func.__name__,
            ),
            kwargs=typing.cast("dict[Hashable, typing.Any]", self.process_kwargs),
        )

    def _provenance_seed_code(
        self,
        *,
        primary_input: str | None = None,
        data: xr.DataArray | None = None,
    ) -> str:
        del data
        return f"derived = {primary_input or self.data_name}"

    def _copy_provenance(
        self,
        *,
        primary_input: str | None = None,
        data: xr.DataArray | None = None,
    ) -> tuple[ToolProvenanceOperation, ...]:
        del primary_input, data
        # The Manager can inspect metadata before the first preview is restored.
        return self._result_operations or (
            *self._preprocess_operations(self._data, self.data_has_nan),
            self._derivative_operation(),
        )

    _GRAPH_STATE_FIELDS: typing.ClassVar[tuple[str, ...]] = ("execution_options",)

    def _restore_graph_calculation(
        self, application: "Application", data_items: "Mapping[str, xr.DataArray]"
    ) -> None:
        self._result_settings = application.execution

    _COPY_GRAPH_PREVIEW: typing.ClassVar[bool] = True

    def _graph_preview(self) -> erlab.interactive.utils._ToolPreview:
        self._flush_restore_work(self._update_result_now)
        if not self._result_operations:
            raise ValueError(
                "Recalculate the derivative before adding it to the Manager"
            )
        return erlab.interactive.utils._ToolPreview(
            data=self._result,
            settings=self._result_settings,
            operations=self._result_operations,
        )

    def _graph_output_step(self, output_id: str) -> ToolProvenanceOperation:
        self._image_output_definition(output_id)
        return self._OUTPUT_TRANSPOSE

    def _copy_provenance_code(self, spec: ToolProvenanceSpec | None) -> str:
        from erlab._provenance._replay import ReplayGraphError, emit_replay_code

        # Minimum Gradient uses xarray arithmetic. Keep its attribute policy
        # local to that step, including when the input is a recorded selection.
        if (
            spec is None
            or not isinstance(step := spec.operations[-1], ImageDerivativeOperation)
            or step.method != "minimum_gradient"
        ):
            return super()._copy_provenance_code(spec)
        compiled = spec._generated_replay_graph(input_store=self._replay_store)
        if compiled is None:
            return ""
        graph, output_name = compiled
        output = next(node for node in graph.nodes if node.key == graph.output_key)
        output.payload["execution_settings"] = ExecutionSettings.from_options(
            {"keep_attrs": self._result_settings.as_dict()["keep_attrs"]}
        )
        try:
            code = emit_replay_code(
                graph, output_name=output_name, include_framework_imports=True
            )
        except ReplayGraphError:
            return ""
        return erlab.interactive.utils.copy_to_clipboard(code)

    def _output_provenance(
        self,
        *,
        primary_input: str | None = None,
        data: xr.DataArray | None = None,
    ) -> tuple[ToolProvenanceOperation, ...]:
        del primary_input, data
        return (*self._copy_provenance(), self._graph_output_step(self.Output.RESULT))

    def _result_output_data(self) -> xr.DataArray:
        return self._OUTPUT_TRANSPOSE.apply(self.result)


def dtool(
    data: xr.DataArray, data_name: str | None = None, *, execute: bool | None = None
) -> DerivativeTool:
    """Interactive tool for visualizing dispersive data.

    This tool can also be accessed from the right-click context menu of an image plot in
    an ImageTool window.

    Parameters
    ----------
    data
        A 2D DataArray. The tool replaces missing values with zero before
        interpolation, smoothing and differentiation. The input stays unchanged.
    data_name
        Name of the data variable in the generated code. If not provided, the name is
        automatically determined.
    """
    if data_name is None:
        try:
            data_name = str(varname.argname("data", func=dtool, vars_only=False))
        except varname.VarnameRetrievingError:
            data_name = "data"

    with erlab.interactive.utils.setup_qapp(execute):
        win = DerivativeTool(data, data_name=data_name)
        win.show()
        win.raise_()
        win.activateWindow()

    return win
