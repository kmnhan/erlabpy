"""Interactive tool for fitting 1D curves to images."""

from __future__ import annotations

import contextlib
import dataclasses
import dis
import enum
import functools
import json
import logging
import os
import time
import traceback
import types
import typing
import urllib.parse

import numpy as np
import pyqtgraph as pg
import xarray as xr
from qtpy import QtCore, QtGui, QtWidgets
from xarray_lmfit._io import _patch_encode4js
from xarray_lmfit.modelfit import (
    _materialize_broadcast_params,
    _ParametersWrapper,
    _parse_params,
)

import erlab.interactive.utils
from erlab._provenance._checkpoint import protected_data
from erlab._provenance._model import (
    ReplayStep,
    ToolProvenanceOperation,
    ToolProvenanceSpec,
    recipe,
    script,
)
from erlab._provenance._operations import (
    AssignCoord1DOperation,
    FitParameterSelectionOperation,
    IselOperation,
    ModelFitOperation,
    ScriptCodeOperation,
    SelOperation,
    _model_fit_parameters_code,
    _ModelFitParameterSpec,
)
from erlab._provenance._settings import ExecutionSettings
from erlab.analysis.fit import _serialization as fit_serialization
from erlab.analysis.fit._parameter import _broadcast_uncertainty
from erlab.interactive._fit1d import (
    Fit1DTool,
    _capture_weighting,
    _FitJob,
    _FitRestoreState,
    _FitSetup,
    _load_lmfit_for_ftool_restore,
    _SnapCursorLine,
    _State2D,
    _uncertainty_from_weights,
    _validate_weights_input,
)

if typing.TYPE_CHECKING:
    from collections.abc import Callable, Hashable, Iterable, Mapping

    import lmfit
    import varname

    from erlab._provenance._graph import ToolRequest
    from erlab.interactive._figurecomposer._fit_sources import (
        FigureFitParameterSourceSnapshot,
        FigureFitSourceSnapshot,
    )

else:
    import lazy_loader as _lazy

    varname = _lazy.load("varname")
    lmfit = _lazy.load("lmfit")

logger = logging.getLogger(__name__)

_P = typing.ParamSpec("_P")
_FIT2D_SEQUENCE_LIVE_REFRESH_INTERVAL_S = 0.10
_R = typing.TypeVar("_R")


def _fit_dataset_settings(
    fit_ds: xr.Dataset,
) -> tuple[bool | None, bool | None]:
    """Return common covariance-scaling and weighted-fit settings."""
    if "modelfit_results" not in fit_ds:
        return None, None
    try:
        result_ds = _load_lmfit_for_ftool_restore(
            lambda: fit_ds[["modelfit_results"]].compute()
        )
        results = result_ds["modelfit_results"].values
    except Exception:
        return None, None
    scale_covar_values: set[bool] = set()
    weighted_values: set[bool] = set()
    scale_covar_known = True
    weighted_known = True
    for result in results.flat:
        value = getattr(result, "scale_covar", None)
        if not isinstance(value, (bool, np.bool_)):
            scale_covar_known = False
        else:
            scale_covar_values.add(bool(value))
        if not hasattr(result, "weights"):
            weighted_known = False
        else:
            weighted_values.add(result.weights is not None)

    scale_covar = (
        scale_covar_values.pop()
        if scale_covar_known and len(scale_covar_values) == 1
        else None
    )
    weighted = (
        weighted_values.pop() if weighted_known and len(weighted_values) == 1 else None
    )
    return scale_covar, weighted


def _rebuild_ui(
    *,
    mark_fresh: bool = True,
    restore_fit_result: bool = False,
) -> Callable[
    [Callable[typing.Concatenate[Fit2DTool, _P], _R]],
    Callable[typing.Concatenate[Fit2DTool, _P], _R],
]:
    """Decorate a method to rebuild the UI after changing the data/model."""

    def decorator(
        func: Callable[typing.Concatenate[Fit2DTool, _P], _R],
    ) -> Callable[typing.Concatenate[Fit2DTool, _P], _R]:
        @functools.wraps(func)
        def wrapper(self: Fit2DTool, *args: _P.args, **kwargs: _P.kwargs) -> _R:
            old_geom = self.saveGeometry() if hasattr(self, "saveGeometry") else None
            self._cancel_fit_for_state_change()
            # A rebuild either produces a new result payload or owns no result
            # payload. Do not carry an old serialized result through a destructive
            # transpose or a replacement restore.
            self._invalidate_fit_result_payload()

            # Remove the existing UI to avoid duplicate widgets/signals.
            if hasattr(self, "centralWidget"):
                old_cw = self.centralWidget()
                if old_cw is not None:
                    old_cw.setParent(None)
                    old_cw.deleteLater()

            try:
                return func(self, *args, **kwargs)
            finally:
                rebuilt_fit_result_blob = getattr(
                    self, "_serialized_fit_result_blob", None
                )
                fit_restore_configuration = self._figure_fit_restore_configuration
                fit_restored_indices = self._figure_fit_restored_indices
                # Reset current slice + fit state.
                self._reset_fit_state(
                    self._data_full.isel({self._y_dim_name: self._current_idx}),
                    self._model,
                    None,
                    uncertainty=(
                        self._current_uncertainty()
                        if self._direct_weights_full is None
                        else None
                    ),
                    direct_weights=self._current_direct_weights(),
                    data_name=self._data_name,
                    model_name=self._model_name,
                )
                self._serialized_fit_result_blob = rebuilt_fit_result_blob
                if restore_fit_result:
                    self._figure_fit_restore_configuration = fit_restore_configuration
                    self._figure_fit_restored_indices = fit_restored_indices

                # Rebuild UI and refresh views.
                self._build_ui()
                if restore_fit_result:
                    self._figure_fit_restore_configuration = (
                        self._figure_fit_configuration()
                    )
                self.param_model.sigParamsChanged.connect(self._update_params_full)
                self._update_fit_curve()
                self._write_history = True
                self._write_state()
                self._refresh_contents_from_index(mark_fit_stale=not mark_fresh)

                if old_geom is not None and hasattr(self, "restoreGeometry"):
                    self.restoreGeometry(old_geom)

        return wrapper

    return decorator


class _Fit2DParameterPlotItem(pg.PlotItem):
    """Parameter plot item with context menu actions for exporting data."""

    def __init__(self, tool: Fit2DTool) -> None:
        super().__init__()
        self._tool = tool
        self._setup_actions()

    def _setup_actions(self) -> None:
        self.vb.menu.addSeparator()

        save_values_action = self.vb.menu.addAction("Save parameter values as HDF5…")
        save_values_action.triggered.connect(self._save_parameter_values)

        show_values_action = self.vb.menu.addAction(
            "Show parameter values in ImageTool"
        )
        show_values_action.triggered.connect(self._show_parameter_values)

        self.vb.menu.addSeparator()

        save_stderr_action = self.vb.menu.addAction(
            "Save parameter standard error as HDF5"
        )
        save_stderr_action.triggered.connect(self._save_parameter_stderr)

        show_stderr_action = self.vb.menu.addAction(
            "Show parameter standard error in ImageTool"
        )
        show_stderr_action.triggered.connect(self._show_parameter_stderr)

        open_parameter_values_action = self.vb.menu.addAction(
            "Open parameter values in ftool"
        )
        open_parameter_values_action.setObjectName("fit2dParamPlotOpenInFtoolAction")
        open_parameter_values_action.triggered.connect(
            self._open_parameter_values_in_ftool
        )

        self.vb.menu.addSeparator()

        add_to_figure_action = self.vb.menu.addAction("Add parameter plot to Figure…")
        add_to_figure_action.setObjectName("fit2dParamPlotAddToFigureAction")
        add_to_figure_action.triggered.connect(self._add_parameter_plot_to_figure)

    def _current_param_name(self) -> str | None:
        param_name = self._tool.param_plot_combo.currentText().strip()
        if not param_name:
            self._tool._show_warning(
                "No parameter selected",
                "Select a parameter in the parameter plot first.",
            )
            return None
        return param_name

    def _current_param_dataarray(
        self, *, stderr: bool
    ) -> tuple[str, xr.DataArray] | None:
        param_name = self._current_param_name()
        if param_name is None:
            return None

        da = self._tool._param_plot_dataarray(param_name, stderr=stderr)
        if da.size == 0:
            kind = "standard errors" if stderr else "parameter values"
            self._tool._show_warning(
                "No data available",
                f"No {kind} are available for the selected parameter in the "
                "current y-range.",
            )
            return None
        return param_name, da

    def _current_param_dataarrays(
        self, *, for_weighted_fit: bool = False
    ) -> tuple[str, xr.DataArray, xr.DataArray] | None:
        param_name = self._current_param_name()
        if param_name is None:
            return None
        if for_weighted_fit:
            values, stderr = self._tool._param_plot_dataarrays_for_weighted_fit(
                param_name
            )
        else:
            values, stderr = self._tool._param_plot_dataarrays(param_name)
        if values.size == 0 or stderr.size == 0:
            self._tool._show_warning(
                "No data available",
                "No parameter values or standard errors are available for the "
                "selected parameter in the current y-range.",
            )
            return None
        if for_weighted_fit and not np.isfinite(values.values).any():
            self._tool._show_warning(
                "No valid parameter data",
                "The selected parameter does not have any finite values with finite, "
                "positive standard errors in the current y-range.",
            )
            return None
        return param_name, values, stderr

    def _save_dataarray_as_hdf5(self, data: xr.DataArray) -> None:
        if isinstance(data.name, str):
            default_name = data.name or "data"
        elif data.name is None:
            default_name = "data"
        else:
            default_name = str(data.name)

        dialog = QtWidgets.QFileDialog(self._tool)
        dialog.setAcceptMode(QtWidgets.QFileDialog.AcceptMode.AcceptSave)
        dialog.setFileMode(QtWidgets.QFileDialog.FileMode.AnyFile)
        dialog.setNameFilters(["xarray HDF5 Files (*.h5)", "All files (*)"])
        dialog.setDefaultSuffix("h5")

        last_dir = pg.PlotItem.lastFileDir
        if not last_dir:
            last_dir = erlab.interactive.imagetool.manager._get_recent_directory()
        if not last_dir:
            last_dir = os.getcwd()
        dialog.setDirectory(last_dir)
        dialog.selectFile(f"{default_name}.h5")

        if dialog.exec():
            filename = dialog.selectedFiles()[0]
            try:
                data.to_netcdf(filename, engine="h5netcdf", invalid_netcdf=True)
            except Exception:
                logger.exception(
                    "Error while saving Fit2D parameter data",
                    extra={"suppress_ui_alert": True},
                )
                erlab.interactive.utils.MessageDialog.critical(
                    self._tool,
                    "Error",
                    "An error occurred while saving the parameter data.",
                )
                return
            pg.PlotItem.lastFileDir = os.path.dirname(filename)

    @QtCore.Slot()
    def _save_parameter_values(self) -> None:
        current = self._current_param_dataarray(stderr=False)
        if current is not None:
            _, da = current
            self._save_dataarray_as_hdf5(da)

    @QtCore.Slot()
    def _show_parameter_values(self) -> None:
        current = self._current_param_dataarray(stderr=False)
        if current is not None:
            param_name, da = current
            self._tool._show_dataarray_in_itool(
                da,
                output_id=self._tool._parameter_output_id(
                    Fit2DTool.Output.PARAMETER_VALUES, param_name
                ),
            )

    @QtCore.Slot()
    def _save_parameter_stderr(self) -> None:
        current = self._current_param_dataarray(stderr=True)
        if current is not None:
            _, da = current
            self._save_dataarray_as_hdf5(da)

    @QtCore.Slot()
    def _show_parameter_stderr(self) -> None:
        current = self._current_param_dataarray(stderr=True)
        if current is not None:
            param_name, da = current
            self._tool._show_dataarray_in_itool(
                da,
                output_id=self._tool._parameter_output_id(
                    Fit2DTool.Output.PARAMETER_STDERR, param_name
                ),
            )

    @QtCore.Slot()
    def _open_parameter_values_in_ftool(self) -> None:
        self._tool._open_parameter_values_in_ftool()

    @QtCore.Slot()
    def _add_parameter_plot_to_figure(self) -> None:
        self._tool._add_parameter_plot_to_figure()


@dataclasses.dataclass
class _RowFit:
    """A multi-row fit in progress. Keep completed runs available to readers."""

    rows: list[xr.Dataset | None]
    params: list[lmfit.Parameters | None]
    coords: list[dict[str, str]]
    restored: set[int]
    status: Fit1DTool.StateModel
    current: bool
    blob: np.ndarray | None
    request: ToolRequest | None


class Fit2DTool(Fit1DTool):
    """Interactive tool for fitting 1D curves to images."""

    tool_name = "ftool_2d"
    _CODE_TRUST_DOMAIN = "erlab.fit2d-file"
    COPY_PROVENANCE: typing.ClassVar = (
        erlab.interactive.utils.ToolScriptProvenanceDefinition(
            start_label="Start from current ftool input data",
            label="Fit current 2D data with the current model",
            prelude_method="_checked_full_copy_prelude",
            expression_method="_full_fit_expression",
            assign="result",
        )
    )
    _DETACHED_COPY_PROVENANCE: typing.ClassVar = (
        erlab.interactive.utils.ToolScriptProvenanceDefinition(
            start_label="Start from current ftool input data",
            label="Fit current 2D data with the current model",
            prelude_method="_detached_full_copy_prelude",
            expression_method="_full_fit_expression",
            assign="result",
        )
    )
    _PERSISTED_FIT_RESULT_VAR: typing.ClassVar[str] = "__ftool_fit_results__"
    _PERSISTED_FIT_RESULT_DIM: typing.ClassVar[str] = "__ftool_fit_results_bytes__"
    _PERSISTED_FIT_INDEX_DIM: typing.ClassVar[str] = "__ftool_fit_result_index__"
    _PERSISTED_FIT_CURRENT_ATTR: typing.ClassVar[str] = "__ftool_fit_is_current__"
    _FIT_RANGE_MIN_COORD: typing.ClassVar[str] = "__ftool_fit_range_min__"
    _FIT_RANGE_MAX_COORD: typing.ClassVar[str] = "__ftool_fit_range_max__"
    _FIT_PARAMETER_AXES_VAR: typing.ClassVar[str] = "__ftool_fit_parameter_axes__"
    _PARAMETER_OUTPUT_SEPARATOR: typing.ClassVar[str] = ":"
    _direct_weights_full: xr.DataArray | None

    class Output(enum.StrEnum):
        PARAMETER_VALUES = "fit2d.param_plot.values"
        PARAMETER_VALUES_FOR_WEIGHTED_FIT = "fit2d.param_plot.values_for_weighted_fit"
        PARAMETER_STDERR = "fit2d.param_plot.stderr"

    IMAGE_TOOL_OUTPUTS: typing.ClassVar = {
        Output.PARAMETER_VALUES: erlab.interactive.utils.ToolImageOutputDefinition(
            data_method="_parameter_values_output_data",
        ),
        Output.PARAMETER_VALUES_FOR_WEIGHTED_FIT: (
            erlab.interactive.utils.ToolImageOutputDefinition(
                data_method="_parameter_values_for_weighted_fit_output_data",
            )
        ),
        Output.PARAMETER_STDERR: erlab.interactive.utils.ToolImageOutputDefinition(
            data_method="_parameter_stderr_output_data",
        ),
    }

    @classmethod
    def _parameter_output_id(cls, output: Output, param_name: str) -> str:
        if output not in tuple(cls.Output):
            raise ValueError("output must be a Fit2DTool parameter output")
        return (
            f"{output.value}{cls._PARAMETER_OUTPUT_SEPARATOR}"
            f"{urllib.parse.quote(param_name, safe='')}"
        )

    @classmethod
    def _parameter_output_parts(
        cls, output_id: str | enum.Enum
    ) -> tuple[Output, str | None] | None:
        normalized = erlab.interactive.utils._normalize_tool_output_id(output_id)
        for output in cls.Output:
            if normalized == output.value:
                return output, None
            prefix = f"{output.value}{cls._PARAMETER_OUTPUT_SEPARATOR}"
            if normalized.startswith(prefix):
                return output, urllib.parse.unquote(normalized.removeprefix(prefix))
        return None

    def _image_output_definition(
        self, output_id: str | enum.Enum
    ) -> tuple[str, erlab.interactive.utils.ToolImageOutputDefinition]:
        normalized = erlab.interactive.utils._normalize_tool_output_id(output_id)
        parts = self._parameter_output_parts(normalized)
        if parts is None:
            return super()._image_output_definition(normalized)
        output, _ = parts
        _, definition = super()._image_output_definition(output)
        return normalized, definition

    @property
    def tool_data(self) -> xr.DataArray:
        return self._data_view(self._data_full)

    @property
    def uncertainty(self) -> xr.DataArray | None:
        """Absolute standard uncertainty used for weighted fitting."""
        return (
            None
            if self._uncertainty_full is None
            else self._data_view(self._uncertainty_full)
        )

    def _set_uncertainty(self, uncertainty: xr.DataArray | None) -> None:
        self._direct_weights_full, self._uncertainty_full = _capture_weighting(
            self._data_full, uncertainty=uncertainty
        )
        self._direct_weights = None
        self._uncertainty = self._current_uncertainty()
        self._fit_configuration_changed()

    def _set_direct_weights(
        self, weights: xr.DataArray | None, *, weights_name: str | None = None
    ) -> None:
        self._direct_weights_full, self._uncertainty_full = _capture_weighting(
            self._data_full, weights=weights
        )
        self._direct_weights = self._current_direct_weights()
        self._uncertainty = self._current_uncertainty()
        if weights_name is not None:
            self._direct_weights_name = weights_name
            self._uncertainty_name = f"1 / ({weights_name})"
        self._fit_configuration_changed()
        self._refresh_weighting_ui()

    def _direct_weights_for_persistence(self) -> xr.DataArray | None:
        return self._direct_weights_full

    def _current_direct_weights(self) -> xr.DataArray | None:
        if self._direct_weights_full is None:
            return None
        if self._y_dim_name not in self._direct_weights_full.dims:
            return self._direct_weights_full
        return self._direct_weights_full.isel({self._y_dim_name: self._current_idx})

    def _current_uncertainty(self) -> xr.DataArray | None:
        if self._uncertainty_full is None:
            return None
        return _broadcast_uncertainty(self._data_full, self._uncertainty_full).isel(
            {self._y_dim_name: self._current_idx}
        )

    @property
    def preview_imageitem(self) -> pg.ImageItem:
        return self.image

    def __init__(
        self,
        data: xr.DataArray,
        model: lmfit.Model | None = None,
        params: lmfit.Parameters | Mapping[str, typing.Any] | None = None,
        *,
        uncertainty: xr.DataArray | None = None,
        data_name: str | None = None,
        model_name: str | None = None,
        uncertainty_name: str | None = None,
        scale_covar: bool | None = None,
    ) -> None:
        if data.ndim != 2:
            raise ValueError("`data` must be a 2D DataArray")

        if data_name is None:
            data_name = "data"
        self._init_full_data_state(data, uncertainty=uncertainty, data_name=data_name)

        if params is not None:
            parameter_inputs = _parse_params(params)
            if parameter_inputs.plan.mode == "static":
                if parameter_inputs.plan.template is None:  # pragma: no cover
                    # Guaranteed by xarray-lmfit for static parameter inputs.
                    raise RuntimeError("Static parameter template was not initialized.")
                params = parameter_inputs.plan.template.params
            elif parameter_inputs.plan.mode == "broadcast":
                template = lmfit.create_params(
                    **{
                        name: dict(specs)
                        for name, specs in parameter_inputs.plan.template_specs
                    }
                )
                parameter_plan = dataclasses.replace(
                    parameter_inputs.plan,
                    template=_ParametersWrapper(template),
                )
                parameter_sets = xr.apply_ufunc(
                    lambda *values: (
                        _materialize_broadcast_params(
                            parameter_plan, values, guess=False
                        ).params
                    ),
                    *(array.compute() for array in parameter_inputs.arrays),
                    vectorize=True,
                    output_dtypes=[object],
                )
                if parameter_sets.dims[0] != self._y_dim_name:
                    raise ValueError(
                        f"Some parameters are dependent on dimension "
                        f"`{parameter_sets.dims[0]}`, which does not match the "
                        f"independent dimension of the data (`{self._y_dim_name}`)."
                    )
                if (
                    parameter_sets.sizes[self._y_dim_name]
                    != data.sizes[self._y_dim_name]
                ):
                    raise ValueError(
                        "The number of parameter sets does not match the size of "
                        "the independent dimension of the data."
                    )
                self._params_full: list[lmfit.Parameters | None] = (
                    parameter_sets.values.tolist()
                )
                self._initial_params_full: list[lmfit.Parameters] | None = [
                    p.copy() for p in parameter_sets.values
                ]
                params = self._params_full[0]
            else:  # pragma: no cover - _parse_params only returns these two modes
                raise RuntimeError(
                    f"Unsupported parameter input mode: {parameter_inputs.plan.mode}"
                )

        super().__init__(
            self._data_full.isel({self._y_dim_name: self._current_idx}),
            model,
            params,
            uncertainty=self._current_uncertainty(),
            model_name=model_name,
            uncertainty_name=uncertainty_name,
            scale_covar=scale_covar,
        )

        self.param_model.sigParamsChanged.connect(self._update_params_full)
        self._refresh_contents_from_index()
        self._reset_history_stack()

    def sizeHint(self) -> QtCore.QSize:
        return QtCore.QSize(1024, 610)

    def _summary_2d_rows(self) -> list[tuple[str, str]]:
        y_values = self._y_values()
        min_idx = self.y_min_spin.value()
        max_idx = self.y_max_spin.value()
        total_slices = max_idx - min_idx + 1
        fitted_slices = sum(
            ds is not None for ds in self._result_ds_full[self._y_range_slice()]
        )
        param_name = self.param_plot_combo.currentText().strip()

        return [
            (
                "Current slice",
                f"Index {self._current_idx} at {y_values[self._current_idx]}",
            ),
            ("Fit range", f"Indices {min_idx} to {max_idx}"),
            ("Y range", f"{y_values[min_idx]} to {y_values[max_idx]}"),
            ("Coverage", f"{fitted_slices} / {total_slices} slices fit"),
            ("Parameter plot", param_name or "None"),
        ]

    @property
    def info_text(self) -> str:
        from erlab.utils.formatting import format_darr_shape_html

        info = f"<b>{self.tool_name}</b>" + format_darr_shape_html(self.tool_data)
        info += self._summary_section("Setup", self._summary_setup_rows())
        info += self._summary_section("2D Context", self._summary_2d_rows())
        info += self._summary_section("Current Slice Fit", self._summary_fit_rows())
        info += self._summary_section("Current Slice Stats", self._fit_stats_rows())
        return info

    def _init_full_data_state(
        self,
        data: xr.DataArray,
        *,
        uncertainty: xr.DataArray | None = None,
        direct_weights: xr.DataArray | None = None,
        data_name: str,
    ) -> None:
        data = self._without_fit_range_coords(data)
        self._data_full = protected_data(data)
        self._direct_weights_full, self._uncertainty_full = _capture_weighting(
            data, uncertainty=uncertainty, weights=direct_weights
        )
        self._y_dim_name: Hashable = data.dims[0]
        self._y_values_cache: np.ndarray | None = None
        self._data_fit_range_cache: tuple[float, float] | None = None
        self._current_fit_range_cache: tuple[int, tuple[float, float]] | None = None
        y_size = int(self._data_full.sizes[self._y_dim_name])
        self._current_idx: int = y_size // 2
        self._params_full = [None] * y_size
        self._initial_params_full = None
        self._initial_params_template: lmfit.Parameters | None = None
        self._initial_params_from_coord_template: dict[str, str] = {}
        self._lazy_params_index_pending = False
        self._params_from_coord_full: list[dict[str, str]] = [{} for _ in range(y_size)]
        self._result_ds_full: list[xr.Dataset | None] = [None] * y_size
        self._data_name_full: str = data_name
        self._fit_2d_indices: list[int] = []
        self._row_fit: _RowFit | None = None
        self._fit_2d_total: int = 0
        self._fit_2d_direction: typing.Literal["down", "up"] | None = None
        self._fit_2d_start_idx: int = 0
        self._fit_2d_initial_range: tuple[int, int] | None = None
        self._fit_2d_last_live_refresh: float = 0.0
        self._fit_2d_live_refresh_pending: bool = False
        self._fit_2d_param_plot_refresh_pending: bool = False
        self._pending_param_plot_selection: str = ""
        self._fit_2d_last_completed_idx: int | None = None
        self._fit_2d_last_completed_elapsed: float | None = None
        self._fit_2d_sequence_write_history: bool | None = None
        self._fit_2d_revision: int | None = None
        self._fit_2d_generation: int | None = None

    def _without_fit_range_coords(self, data: xr.DataArray) -> xr.DataArray:
        """Remove private result metadata from a numerical fit input."""
        range_coords = [
            name
            for name in (self._FIT_RANGE_MIN_COORD, self._FIT_RANGE_MAX_COORD)
            if name in data.coords
        ]
        if range_coords:
            return data.drop_vars(range_coords)
        return data

    @staticmethod
    def _data_with_saved_dims(
        data: xr.DataArray, state2d: _State2D | None
    ) -> xr.DataArray:
        if state2d is None or state2d.data_dims_full is None:
            return data
        saved_dims = tuple(state2d.data_dims_full)
        if data.dims == saved_dims:
            return data
        if len(saved_dims) == data.ndim and set(saved_dims) == set(data.dims):
            return data.transpose(*saved_dims)
        return data

    def _rebuild_ui_for_full_data(
        self,
        data: xr.DataArray,
        params: lmfit.Parameters | None,
        *,
        uncertainty: xr.DataArray | None,
        direct_weights: xr.DataArray | None,
    ) -> None:
        if self._fit_running():
            self._cancel_fit_for_state_change()
        self._invalidate_fit_result_payload()
        old_cw = self.centralWidget()
        if old_cw is not None:
            old_cw.setParent(None)
            old_cw.deleteLater()

        self._init_full_data_state(
            data,
            uncertainty=uncertainty if direct_weights is None else None,
            direct_weights=direct_weights,
            data_name=self._data_name_full,
        )
        self._reset_fit_state(
            self._data_full.isel({self._y_dim_name: self._current_idx}),
            self._model,
            params,
            uncertainty=(
                self._current_uncertainty()
                if self._direct_weights_full is None
                else None
            ),
            direct_weights=self._current_direct_weights(),
            data_name=self._data_name,
            model_name=self._model_name,
        )
        self._build_ui()
        self.param_model.sigParamsChanged.connect(self._update_params_full)

    def _update_params_full(self) -> None:
        previous = self._params_full[self._current_idx]
        previous_expressions = (
            ()
            if previous is None
            else tuple(self._live_parameter_expressions(previous))
        )
        current_expressions = tuple(self._live_parameter_expressions(self._params))
        self._params_full[self._current_idx] = self._params
        self._params_from_coord_full[self._current_idx] = self._params_from_coord
        if previous_expressions != current_expressions:
            self._refresh_fit_code_entries()
        if self._fit_2d_sequence_active():
            self._fit_2d_param_plot_refresh_pending = True
            return
        self._update_param_plot()

    def _data_fit_range(self, data: xr.DataArray) -> tuple[float, float]:
        if data is self._data_full and self._data_fit_range_cache is not None:
            return self._data_fit_range_cache
        if self._coord_name in data.coords:
            values = np.asarray(data.coords[self._coord_name].values, dtype=float)
        elif self._coord_name in data.dims:
            values = np.arange(data.sizes[self._coord_name], dtype=float)
        else:
            raise ValueError(
                f"Fit coordinate {self._coord_name!r} was not found in the fit data."
            )
        finite = values[np.isfinite(values)]
        if finite.size == 0:
            raise ValueError("Fit coordinate does not contain any finite values.")
        fit_range = float(np.min(finite)), float(np.max(finite))
        if data is self._data_full:
            self._data_fit_range_cache = fit_range
        return fit_range

    def _current_fit_range(self) -> tuple[float, float]:
        revision = getattr(self, "_fit_config_revision", -1)
        if (
            self._current_fit_range_cache is not None
            and self._current_fit_range_cache[0] == revision
        ):
            return self._current_fit_range_cache[1]
        fit_domain = self._fit_domain()
        if fit_domain is None:
            fit_range = self._data_fit_range(self._data_full)
        else:
            fit_range = self._canonical_fit_range(fit_domain)
        self._current_fit_range_cache = revision, fit_range
        return fit_range

    def _fit_weights(self) -> xr.DataArray | None:
        weights = super()._fit_weights()
        if weights is None:
            return None
        return self._without_fit_range_coords(weights)

    def _fit_result_range(self, result_ds: xr.Dataset) -> tuple[float, float]:
        if (
            self._FIT_RANGE_MIN_COORD in result_ds.coords
            and self._FIT_RANGE_MAX_COORD in result_ds.coords
        ):
            fit_range = (
                float(result_ds.coords[self._FIT_RANGE_MIN_COORD].item()),
                float(result_ds.coords[self._FIT_RANGE_MAX_COORD].item()),
            )
            if all(np.isfinite(fit_range)):
                return fit_range

        if "modelfit_data" in result_ds:
            fit_data = result_ds["modelfit_data"]
            if self._coord_name in fit_data.coords:
                coord = np.asarray(
                    fit_data.coords[self._coord_name].values, dtype=float
                )
                finite = coord[np.isfinite(coord)]
                if finite.size:
                    return float(np.min(finite)), float(np.max(finite))

        return self._data_fit_range(self._data_full)

    def _fit_result_with_range(
        self,
        result_ds: xr.Dataset,
        fit_range: tuple[float, float] | None = None,
    ) -> xr.Dataset:
        if fit_range is None:
            fit_range = self._fit_result_range(result_ds)
        if fit_range == self._data_fit_range(self._data_full):
            range_coords = [
                name
                for name in (self._FIT_RANGE_MIN_COORD, self._FIT_RANGE_MAX_COORD)
                if name in result_ds.coords
            ]
            if range_coords:
                return result_ds.drop_vars(range_coords)
            return result_ds
        return self._fit_result_with_explicit_range(result_ds, fit_range)

    def _fit_result_with_explicit_range(
        self, result_ds: xr.Dataset, fit_range: tuple[float, float]
    ) -> xr.Dataset:
        """Attach finite range coordinates, including for a full-range result."""
        fit_min, fit_max = fit_range
        return result_ds.assign_coords(
            {
                self._FIT_RANGE_MIN_COORD: fit_min,
                self._FIT_RANGE_MAX_COORD: fit_max,
            }
        )

    def _trim_fit_result_to_range(self, result_ds: xr.Dataset) -> xr.Dataset:
        if self._coord_name not in result_ds.dims:
            return result_ds
        fit_min, fit_max = self._fit_result_range(result_ds)
        if self._coord_name in result_ds.coords:
            coord = np.asarray(result_ds.coords[self._coord_name].values, dtype=float)
        else:
            coord = np.arange(result_ds.sizes[self._coord_name], dtype=float)
        keep = np.isfinite(coord) & (coord >= fit_min) & (coord <= fit_max)
        if not keep.any() or keep.all():
            return result_ds
        return result_ds.isel({self._coord_name: np.flatnonzero(keep)})

    def _restore_fit_coord_order(self, result_ds: xr.Dataset) -> xr.Dataset:
        if self._coord_name not in result_ds.dims:
            return result_ds
        if self._coord_name in self._data_full.coords:
            source_coord = np.asarray(self._data_full.coords[self._coord_name].values)
        else:
            source_coord = np.arange(self._data_full.sizes[self._coord_name])
        result_coord = np.asarray(result_ds.get_index(self._coord_name).values)
        ordered = source_coord[np.isin(source_coord, result_coord)]
        if ordered.size != result_coord.size:
            return result_ds
        return result_ds.reindex({self._coord_name: ordered})

    def _restore_fit_parameter_axes(self, result_ds: xr.Dataset) -> xr.Dataset:
        """Remove alignment padding and recover each slice's parameter order."""
        result_ds = self._unpack_figure_fit_metadata(result_ds)
        if self._FIT_PARAMETER_AXES_VAR in result_ds:
            axes = json.loads(result_ds[self._FIT_PARAMETER_AXES_VAR].item())
            result_ds = result_ds.drop_vars(self._FIT_PARAMETER_AXES_VAR)
        else:
            if not any(name in result_ds.dims for name in ("param", "cov_i", "cov_j")):
                return result_ds
            # Older payloads do not record the pre-alignment order. Recover the
            # native parameter order, including parameters with missing errors.
            names = list(self._extract_fit_result(result_ds).params)
            axes = {
                name: [param for param in names if param in result_ds.get_index(name)]
                for name in ("param", "cov_i", "cov_j")
                if name in result_ds.dims
                and any(param not in names for param in result_ds.get_index(name))
            }
        return result_ds.sel(axes)

    def _concat_fit_results(
        self,
        results: list[xr.Dataset],
        *,
        dim: Hashable,
        fit_ranges: list[tuple[float, float]] | None = None,
    ) -> xr.Dataset:
        """Align different result indexes and retain the identical-index fast path."""
        if any(
            any(str(name).startswith("__figure_fit_") for name in result.attrs)
            for result in results
        ):
            prepared = []
            for result in results:
                metadata = {
                    name: value
                    for name, value in result.attrs.items()
                    if str(name).startswith("__figure_fit_")
                }
                prepared_result = result.assign(
                    __figure_fit_metadata__=xr.DataArray(json.dumps(metadata))
                )
                prepared_result.attrs = {
                    name: value
                    for name, value in result.attrs.items()
                    if name not in metadata
                }
                prepared.append(prepared_result)
            results = prepared
        if fit_ranges is None:
            range_coord_names = (
                self._FIT_RANGE_MIN_COORD,
                self._FIT_RANGE_MAX_COORD,
            )
            # Canonical live results omit both coordinates only for the full range.
            if all(
                all(name not in result.coords for name in range_coord_names)
                for result in results
            ):
                fit_ranges = [self._data_fit_range(self._data_full)] * len(results)
            else:
                fit_ranges = [self._fit_result_range(result) for result in results]
        mixed_ranges = any(fit_range != fit_ranges[0] for fit_range in fit_ranges[1:])
        if mixed_ranges:
            results = [
                self._fit_result_with_explicit_range(result, fit_range)
                for result, fit_range in zip(results, fit_ranges, strict=True)
            ]
        elif fit_ranges[0] == self._data_fit_range(self._data_full):
            if any(
                self._FIT_RANGE_MIN_COORD in result.coords
                or self._FIT_RANGE_MAX_COORD in result.coords
                for result in results
            ):
                results = [
                    self._fit_result_with_range(result, fit_ranges[0])
                    for result in results
                ]
        elif any(
            self._FIT_RANGE_MIN_COORD not in result.coords
            or self._FIT_RANGE_MAX_COORD not in result.coords
            for result in results
        ):
            results = [
                self._fit_result_with_explicit_range(result, fit_ranges[0])
                for result in results
            ]
        indexes = [
            {name: index for name, index in result.xindexes.items() if name != dim}
            for result in results
        ]
        identical_indexes = all(
            other.keys() == indexes[0].keys()
            and all(index.equals(other[name]) for name, index in indexes[0].items())
            for other in indexes[1:]
        )
        mixed_parameter_axes = any(
            (name in indexes[0]) != (name in other)
            or (
                name in indexes[0]
                and name in other
                and not indexes[0][name].equals(other[name])
            )
            for other in indexes[1:]
            for name in ("param", "cov_i", "cov_j")
        )
        if mixed_parameter_axes:
            # Parameter output axes can be reordered or restricted independently
            # of ModelResult.params. Record their exact labels before alignment.
            results = [
                result.assign(
                    {
                        self._FIT_PARAMETER_AXES_VAR: xr.DataArray(
                            json.dumps(
                                {
                                    name: result.get_index(name).tolist()
                                    for name in ("param", "cov_i", "cov_j")
                                    if name in result.dims
                                }
                            )
                        )
                    }
                )
                for result in results
            ]
        align_results = mixed_ranges or not identical_indexes
        combined = xr.concat(
            results,
            dim=dim,
            data_vars="all",
            coords="all" if align_results else "minimal",
            compat="override",
            join="outer" if align_results else "override",
            combine_attrs="override",
        )
        if align_results:
            return self._restore_fit_coord_order(combined)
        return combined

    def _selected_fit_ranges(self) -> list[tuple[float, float]] | None:
        results = self._result_ds_full[self._y_range_slice()]
        if not results or any(result_ds is None for result_ds in results):
            return None
        return [
            self._fit_result_range(typing.cast("xr.Dataset", result_ds))
            for result_ds in results
        ]

    @staticmethod
    def _common_fit_range(
        fit_ranges: list[tuple[float, float]],
    ) -> tuple[float, float] | None:
        if not fit_ranges:
            return None
        first = fit_ranges[0]
        if all(np.allclose(fit_range, first) for fit_range in fit_ranges[1:]):
            return first
        return None

    @staticmethod
    def _canonical_fit_range(
        fit_range: tuple[float, float],
    ) -> tuple[float, float]:
        first, second = fit_range
        return min(first, second), max(first, second)

    def _fit_range_is_full(self, fit_range: tuple[float, float]) -> bool:
        return bool(np.allclose(fit_range, self._data_fit_range(self._data_full)))

    def _fit_range_slice(self, fit_range: tuple[float, float]) -> slice:
        fit_min, fit_max = fit_range
        x_values = self._x_values()
        if x_values[-1] < x_values[0]:
            return slice(fit_max, fit_min)
        return slice(fit_min, fit_max)

    @property
    def _plot_rows(self) -> list[xr.Dataset | None]:
        """The live plot may show progress before the run is accepted."""
        return self._result_ds_full if self._row_fit is None else self._row_fit.rows

    def _saved_tool_status(self) -> Fit1DTool.StateModel:
        if self._row_fit is not None:
            return self._row_fit.status
        return super()._saved_tool_status()

    def _sync_fit_result_state(self, *, notify: bool = True) -> None:
        previous = self._params_full[self._current_idx]
        expressions_changed = (
            () if previous is None else self._live_parameter_expressions(previous)
        ) != self._live_parameter_expressions(self._params)
        self._params_full[self._current_idx] = self._params
        self._params_from_coord_full[self._current_idx] = self._params_from_coord
        self._plot_rows[self._current_idx] = self._last_result_ds
        if expressions_changed:
            self._refresh_fit_code_entries()
        if self._fit_2d_sequence_active():
            self._fit_2d_param_plot_refresh_pending = True
            return
        self._update_param_plot_options()
        self._update_param_plot()
        if notify:
            self._notify_data_changed()

    def _sync_active_multi_fit_result_state(self) -> None:
        """Sync the newest Fit ×20 result at an explicit persistence boundary."""
        if (
            self._fit_multi_sequence_active()
            and self._last_result_ds is not None
            and self._result_ds_full[self._current_idx] is not self._last_result_ds
        ):
            self._sync_fit_result_state(notify=False)

    def _flush_restore_work_for_save(self) -> None:
        super()._flush_restore_work_for_save()
        self._sync_active_multi_fit_result_state()

    def _fit_2d_sequence_active(self) -> bool:
        return self._fit_2d_total > 0

    def _fit_2d_live_refresh_due(self) -> bool:
        now = time.monotonic()
        if (
            self._fit_2d_last_live_refresh <= 0.0
            or now - self._fit_2d_last_live_refresh
            >= _FIT2D_SEQUENCE_LIVE_REFRESH_INTERVAL_S
        ):
            self._fit_2d_last_live_refresh = now
            return True
        return False

    def _begin_fit_2d_sequence_history(self) -> None:
        if self._fit_2d_sequence_write_history is not None:
            return
        self._fit_2d_sequence_write_history = self._write_history
        self._write_history = False

    def _finish_fit_2d_sequence_history(self) -> None:
        write_history = self._fit_2d_sequence_write_history
        self._fit_2d_sequence_write_history = None
        if write_history is None:
            return
        self._write_history = write_history
        if write_history:
            self._replace_last_state()

    def _sync_fit_2d_sequence_view(
        self, index: int, *, mark_fit_stale: bool = True, full: bool = True
    ) -> None:
        y_vals = self._y_values()
        curr_val = y_vals[index]
        self._current_idx = int(index)
        with QtCore.QSignalBlocker(self.y_index_spin):
            self.y_index_spin.setValue(self._current_idx)
        self.index_line.setPos(curr_val)
        self.param_plot_index_line.setPos(curr_val)
        self.y_value_spin.setValue(curr_val)
        elapsed = (
            self._fit_2d_last_completed_elapsed
            if index == self._fit_2d_last_completed_idx
            else None
        )
        if not full:
            if not self._fit_2d_live_refresh_pending:
                return
            self._fit_2d_live_refresh_pending = False
            self._refresh_contents_from_index(
                mark_fit_stale=mark_fit_stale,
                elapsed=elapsed,
                emit_info=False,
                emit_param_changed=False,
            )
            self._flush_fit_2d_sequence_param_plot(notify=False)
            return

        self._fit_2d_live_refresh_pending = False
        self._refresh_contents_from_index(
            mark_fit_stale=mark_fit_stale,
            elapsed=elapsed,
        )

    def _flush_fit_2d_sequence_param_plot(
        self, *, force: bool = False, notify: bool = True
    ) -> None:
        if not (force or self._fit_2d_param_plot_refresh_pending):
            return
        self._fit_2d_param_plot_refresh_pending = False
        self._update_param_plot_options()
        self._update_param_plot()
        if notify:
            self._notify_data_changed()

    def _defer_next_fit_step(self, callback: Callable[[], None]) -> None:
        if not self._fit_2d_sequence_active():
            super()._defer_next_fit_step(callback)
            return
        if self._fit_2d_live_refresh_due():
            if self._fit_2d_last_completed_idx is not None:
                self._sync_fit_2d_sequence_view(
                    self._fit_2d_last_completed_idx,
                    mark_fit_stale=False,
                    full=False,
                )
            self._request_fit_step_paint()
        erlab.interactive.utils.single_shot(self, 0, callback)

    def _build_ui(self) -> None:
        super()._build_ui()
        y_vals = self._y_values()

        if not hasattr(self, "_param_plot_overlay_states"):
            self._param_plot_overlay_states: dict[str, bool] = {}
        self._param_plot_overlay_items: dict[
            str, tuple[pg.ErrorBarItem, pg.ScatterPlotItem]
        ] = {}

        self.transpose_button = QtWidgets.QPushButton("Transpose")
        self.transpose_button.setToolTip("Transpose the 2D data (swap axes)")
        self.transpose_button.clicked.connect(self._transpose)
        self._setup_tab_layout.insertWidget(0, self.transpose_button)

        self.image_plot = self.plot_widget.addPlot(row=0, col=1, rowspan=2)
        self.image_plot.setDefaultPadding(0)
        font = QtGui.QFont()
        font.setPointSizeF(11.0)
        for ax in ("left", "top", "right", "bottom"):
            axis = self.image_plot.getAxis(ax)
            axis.setTickFont(font)
            axis.setStyle(autoExpandTextSpace=True, autoReduceTextSpace=True)
            axis.autoSIPrefix = False

        self.image = erlab.interactive.utils.xImageItem(axisOrder="row-major")
        self.image_plot.addItem(self.image)
        self._refresh_main_image()
        opts = erlab.interactive.options.model
        self.image.set_colormap(
            opts.colors.cmap.name, gamma=0.5, reverse=opts.colors.cmap.reverse
        )

        self.cbar = erlab.interactive.colors.BetterColorBarItem(image=self.image)
        self.cbar.set_dimensions(vert_pad=40)
        self.cbar.setPreferredWidth(60)
        self.plot_widget.addItem(self.cbar, 0, 2, 2, 1)
        self._register_plot_appearance("data", self.cbar)
        self.image_plot_legend: pg.LegendItem = self.image_plot.addLegend(offset=(5, 5))
        self.image_plot_legend.setVisible(False)
        if hasattr(self.image_plot_legend, "sigSampleClicked"):  # pragma: no branch
            self.image_plot_legend.sigSampleClicked.connect(
                self._on_image_legend_sample_clicked
            )

        self.param_plot_container = QtWidgets.QWidget()
        param_plot_layout = QtWidgets.QVBoxLayout(self.param_plot_container)
        param_plot_layout.setContentsMargins(0, 0, 0, 0)

        param_plot_controls = QtWidgets.QHBoxLayout()
        param_plot_controls.addWidget(QtWidgets.QLabel("Parameter"))
        self.param_plot_combo = QtWidgets.QComboBox()
        self.param_plot_combo.currentIndexChanged.connect(self._update_param_plot)
        self.param_plot_combo.currentTextChanged.connect(self._emit_info_changed)
        param_plot_controls.addWidget(self.param_plot_combo)

        self.param_plot_widget = pg.GraphicsLayoutWidget()
        self.param_plot_overlay_check = QtWidgets.QCheckBox("Overlay")
        self.param_plot_overlay_check.setToolTip(
            "Overlay the current parameter plot on the image plot."
        )
        self.param_plot_overlay_check.toggled.connect(self._toggle_param_plot_overlay)
        param_plot_controls.addWidget(self.param_plot_overlay_check)
        param_plot_controls.addStretch()
        param_plot_layout.addLayout(param_plot_controls)
        param_plot_layout.addWidget(self.param_plot_widget)
        self.param_plot = _Fit2DParameterPlotItem(self)
        self.param_plot_widget.addItem(self.param_plot, row=0, col=0)
        self.param_plot.setDefaultPadding(0)
        self.param_plot.showGrid(x=True, y=True)
        self.param_plot.setLabel("left", self._y_dim_name)
        self.param_plot_errbar = pg.ErrorBarItem(pen=pg.mkPen(color="red"))
        self.param_plot_scatter = pg.ScatterPlotItem(
            size=3,
            pen=pg.mkPen(None),
            brush=pg.mkBrush(255, 0, 0, 200),
            pxMode=True,
        )
        self.param_plot_index_line = _SnapCursorLine(
            pos=y_vals[self._current_idx], angle=0, movable=True
        )
        self.param_plot_index_line.sigDragged.connect(self._on_index_line_dragged)
        self.param_plot.addItem(self.param_plot_index_line)
        self.param_plot.addItem(self.param_plot_errbar)
        self.param_plot.addItem(self.param_plot_scatter)
        font = QtGui.QFont()
        font.setPointSizeF(11.0)
        for ax in ("left", "top", "right", "bottom"):
            axis = self.param_plot.getAxis(ax)
            axis.setTickFont(font)
            axis.setStyle(autoExpandTextSpace=True, autoReduceTextSpace=True)
            axis.autoSIPrefix = False
        self.table_splitter.addWidget(self.param_plot_container)
        self.table_splitter.setStretchFactor(0, 3)
        self.table_splitter.setStretchFactor(1, 1)

        self.index_group = QtWidgets.QGroupBox()
        index_layout = QtWidgets.QVBoxLayout(self.index_group)

        y_min_max_layout = QtWidgets.QHBoxLayout()
        index_layout.addLayout(y_min_max_layout)

        max_idx = self._data_full.sizes[self._y_dim_name] - 1
        y_decimals = erlab.utils.array.effective_decimals(y_vals)

        self.y_range_label = QtWidgets.QLabel("Y range")
        self.y_min_spin = QtWidgets.QSpinBox()
        self.y_max_spin = QtWidgets.QSpinBox()
        self.y_min_spin.setMinimum(0)
        self.y_max_spin.setMinimum(0)
        self.y_min_spin.setMaximum(max_idx)
        self.y_max_spin.setMaximum(max_idx)
        self.y_min_spin.setValue(0)
        self.y_max_spin.setValue(max_idx)
        self.y_min_spin.setKeyboardTracking(False)
        self.y_max_spin.setKeyboardTracking(False)
        y_min_max_layout.addWidget(self.y_range_label)
        y_min_max_layout.addWidget(self.y_min_spin)
        y_min_max_layout.addWidget(self.y_max_spin)

        index_layout_line = QtWidgets.QHBoxLayout()
        index_layout.addLayout(index_layout_line)

        self.y_next_button = erlab.interactive.utils.IconButton("mdi6.triangle")
        self.y_prev_button = erlab.interactive.utils.IconButton("mdi6.triangle-down")
        self.y_index_spin = QtWidgets.QSpinBox()
        self.y_index_spin.setMinimum(0)
        self.y_index_spin.setMaximum(max_idx)
        self.y_index_spin.setValue(self._current_idx)
        self.y_value_spin = QtWidgets.QDoubleSpinBox()
        self.y_value_spin.setDecimals(y_decimals)
        self.y_value_spin.setRange(float(y_vals[0]), float(y_vals[-1]))
        self.y_value_spin.setReadOnly(True)
        self.y_value_spin.setButtonSymbols(
            QtWidgets.QAbstractSpinBox.ButtonSymbols.NoButtons
        )
        self.y_value_spin.setValue(y_vals[self._current_idx])
        self.y_next_button.clicked.connect(self._next_index)
        self.y_prev_button.clicked.connect(self._prev_index)
        self.y_index_spin.valueChanged.connect(self._y_index_changed)
        self.y_min_spin.valueChanged.connect(self._y_range_edited)
        self.y_max_spin.valueChanged.connect(self._y_range_edited)
        index_layout_line.addWidget(QtWidgets.QLabel("Index"))
        index_layout_line.addWidget(self.y_index_spin)
        index_layout_line.addWidget(self.y_value_spin)

        index_button_line = QtWidgets.QHBoxLayout()
        index_layout.addLayout(index_button_line)
        index_button_line.addWidget(QtWidgets.QLabel("Navigate"))
        index_button_line.addWidget(self.y_prev_button)
        index_button_line.addWidget(self.y_next_button)

        self.fill_from_prev_button = erlab.interactive.utils.IconButton(
            "mdi6.arrow-left-top"
        )
        self.fill_from_prev_button.setToolTip("Fill parameters from previous index")
        self.fill_from_next_button = erlab.interactive.utils.IconButton(
            "mdi6.arrow-left-bottom"
        )
        self.fill_from_next_button.setToolTip("Fill parameters from next index")
        self.fill_from_prev_button.clicked.connect(self._fill_params_from_prev)
        self.fill_from_next_button.clicked.connect(self._fill_params_from_next)

        self.fill_from_idx_button = erlab.interactive.utils.IconButton("mdi6.numeric")
        self.fill_from_idx_button.setToolTip("Fill parameters from specified index")
        self.fill_from_idx_button.clicked.connect(self._fill_params_from_index)
        self.fill_params_layout = QtWidgets.QHBoxLayout()
        self.fill_params_layout.addWidget(QtWidgets.QLabel("Fill params"))
        self.fill_params_layout.addWidget(self.fill_from_prev_button)
        self.fill_params_layout.addWidget(self.fill_from_next_button)
        self.fill_params_layout.addWidget(self.fill_from_idx_button)
        self.parameters_layout.addLayout(self.fill_params_layout)
        self.reset_all_button = QtWidgets.QPushButton("Reset All")
        self.reset_all_button.setSizePolicy(
            QtWidgets.QSizePolicy.Policy.Ignored,
            QtWidgets.QSizePolicy.Policy.Fixed,
        )
        self.reset_button.setSizePolicy(
            QtWidgets.QSizePolicy.Policy.Ignored,
            QtWidgets.QSizePolicy.Policy.Fixed,
        )
        self.guess_button.setSizePolicy(
            QtWidgets.QSizePolicy.Policy.Ignored,
            QtWidgets.QSizePolicy.Policy.Fixed,
        )
        self.reset_all_button.clicked.connect(self._reset_params_all)
        self.parameters_button_layout.addWidget(self.reset_all_button)

        fill_mode_layout = QtWidgets.QHBoxLayout()
        self.fill_mode_label = QtWidgets.QLabel("Fill mode")
        self.fill_mode_combo = QtWidgets.QComboBox()
        self.fill_mode_combo.addItems(["Previous", "Extrapolate", "None"])
        self.fill_mode_combo.setToolTip(
            "Select how to fill parameters when filling from adjacent indices:\n\n"
            "Previous: fill from previous index.\n"
            "Extrapolate: linearly extrapolate from previous two indices.\n"
            "None: do not fill parameters.\n\n"
            "These are used when:\n"
            "1) filling parameters using the fill from previous/next buttons, and\n"
            "2) when fitting to the upper/lower Y bounds using the fit up/down buttons."
        )
        self.fill_mode_combo.currentTextChanged.connect(self._fit_configuration_changed)
        fill_mode_layout.addWidget(self.fill_mode_label)
        fill_mode_layout.addWidget(self.fill_mode_combo)
        self.parameters_layout.addLayout(fill_mode_layout)

        self._right_layout.insertWidget(0, self.index_group)

        self.x_min_line = _SnapCursorLine(
            pos=self.domain_min_line.x(),
            angle=90,
            movable=True,
            bounds=self.domain_min_line.bounds(),
            pen=pg.mkPen(self.BOUNDS_COLOR, width=2, style=QtCore.Qt.PenStyle.DashLine),
        )
        self.x_min_line.sigDragged.connect(self._domain_min_line_dragged)
        self.x_max_line = _SnapCursorLine(
            pos=self.domain_max_line.x(),
            angle=90,
            movable=True,
            bounds=self.domain_max_line.bounds(),
            pen=pg.mkPen(self.BOUNDS_COLOR, width=2, style=QtCore.Qt.PenStyle.DashLine),
        )
        self.x_max_line.sigDragged.connect(self._domain_max_line_dragged)

        self.index_line = _SnapCursorLine(
            pos=y_vals[self._current_idx], angle=0, movable=True
        )
        self.index_line.sigDragged.connect(self._on_index_line_dragged)
        self.y_min_line = _SnapCursorLine(
            pos=y_vals[0],
            angle=0,
            movable=True,
            pen=pg.mkPen(self.BOUNDS_COLOR, width=2, style=QtCore.Qt.PenStyle.DashLine),
        )
        self.y_min_line.sigDragged.connect(self._on_min_line_dragged)
        self.y_max_line = _SnapCursorLine(
            pos=y_vals[max_idx],
            angle=0,
            movable=True,
            pen=pg.mkPen(self.BOUNDS_COLOR, width=2, style=QtCore.Qt.PenStyle.DashLine),
        )
        self.y_max_line.sigDragged.connect(self._on_max_line_dragged)
        self.image_plot.addItem(self.x_min_line)
        self.image_plot.addItem(self.x_max_line)
        self.image_plot.addItem(self.y_min_line)
        self.image_plot.addItem(self.y_max_line)
        self.image_plot.addItem(self.index_line)

        self.fit_down_button = QtWidgets.QPushButton("Fit ⤓")
        self.fit_down_button.setToolTip(
            "Fit to the lower bound of the Y range, filling in parameters "
            "from previous indices."
        )
        self.fit_up_button = QtWidgets.QPushButton("Fit ⤒")
        self.fit_up_button.setToolTip(
            "Fit to the upper bound of the Y range, filling in parameters "
            "from previous indices."
        )
        self.fit_down_button.clicked.connect(lambda: self._run_fit_2d(direction="down"))
        self.fit_up_button.clicked.connect(lambda: self._run_fit_2d(direction="up"))
        self.fit_buttons.addWidget(self.fit_down_button, 1, 0)
        self.fit_buttons.addWidget(self.fit_up_button, 1, 1)

        self.copy_button.setText("Copy 1D code")
        self.save_button.setText("Save 1D fit")
        with contextlib.suppress(TypeError):
            self.copy_button.clicked.disconnect(self.copy_code)
        self.copy_button.clicked.connect(self.copy_code_1d)

        self.copy_full_button = QtWidgets.QPushButton("Copy code")
        self.copy_full_button.clicked.connect(self.copy_code)
        self.save_full_button = QtWidgets.QPushButton("Save fit")
        self.save_full_button.clicked.connect(self._save_fit_full)

        self.copy_layout.addWidget(self.copy_full_button, 1, 0)
        self.copy_layout.addWidget(self.save_full_button, 1, 1)

        self.main_splitter.setStretchFactor(0, 3)
        self.main_splitter.setStretchFactor(1, 2)

        self._update_param_plot_options()
        self._update_param_plot_overlays()

    def _fit_parameter_groups(
        self,
    ) -> tuple[tuple[str, lmfit.Parameters | None], ...]:
        """Return current, per-slice, and initial parameter groups."""
        return (
            *super()._fit_parameter_groups(),
            *(
                (f"parameters-full/{index}", params)
                for index, params in enumerate(self._params_full)
            ),
            *(
                (f"initial-parameters-full/{index}", params)
                for index, params in enumerate(self._initial_params_full or ())
            ),
            ("initial-parameters-template", self._initial_params_template),
        )

    def _parameter_expression_edit_locations(self) -> frozenset[str]:
        """Return live groups changed by the current-slice expression editor."""
        return frozenset(
            {
                *super()._parameter_expression_edit_locations(),
                f"parameters-full/{self._current_idx}",
            }
        )

    def _fit_code_entries_with_params_full(
        self, params_full: list[lmfit.Parameters | None]
    ) -> tuple[typing.Any, ...]:
        """Return the executable inventory for proposed per-slice parameters."""
        current_params = params_full[self._current_idx]
        if current_params is None:
            current_params = (
                self._initial_params_full[self._current_idx]
                if self._initial_params_full is not None
                else self._initial_params
            )
        overrides = {
            "parameters": current_params,
            **{
                f"parameters-full/{index}": params
                for index, params in enumerate(params_full)
            },
        }
        return self._build_fit_code_entries(parameter_group_overrides=overrides)

    @property
    def tool_status(self) -> Fit1DTool.StateModel:
        state_dict = super().tool_status.model_dump()
        param_plot_names = {
            self.param_plot_combo.itemText(index)
            for index in range(self.param_plot_combo.count())
        }
        state_dict["state2d"] = _State2D(
            current_idx=int(self._current_idx),
            data_name_full=str(self._data_name_full),
            data_dims_full=tuple(self._data_full.dims),
            params_full=[
                self._serialize_params(params) if params is not None else None
                for params in self._params_full
            ],
            initial_params_full=(
                [self._serialize_params(params) for params in self._initial_params_full]
                if self._initial_params_full is not None
                else None
            ),
            initial_params_template=(
                None
                if self._initial_params_template is None
                else self._serialize_params(self._initial_params_template)
            ),
            initial_params_from_coord=self._initial_params_from_coord_template.copy(),
            params_from_coord_full=self._params_from_coord_full.copy(),
            fill_mode=typing.cast(
                'typing.Literal["previous", "extrapolate", "none"]',
                self.fill_mode_combo.currentText().lower(),
            ),
            y_limits=(self.y_min_spin.value(), self.y_max_spin.value()),
            param_plot_selection=(
                self._pending_param_plot_selection
                or self.param_plot_combo.currentText()
            ),
            param_plot_overlay_states={
                name: checked
                for name, checked in self._param_plot_overlay_states.items()
                if name in param_plot_names
            },
        )
        return self.StateModel(**state_dict)

    @tool_status.setter
    def tool_status(self, status: Fit1DTool.StateModel) -> None:
        self._restore_tool_status(status)

    def _fit_setup_code_entries(self, setup: _FitSetup) -> tuple[typing.Any, ...]:
        safe_expressions = self._safe_model_parameter_expressions(setup.model_state)
        expressions = tuple((state[0], state[3]) for state in setup.params)
        return (
            *super()._fit_setup_code_entries(setup),
            *self._parameter_code_trust_entries(
                expressions,
                location_prefix=f"parameters-full/{self._current_idx}",
                safe_expressions=safe_expressions,
            ),
            *self._parameter_code_trust_entries(
                expressions,
                location_prefix="initial-parameters-template",
                safe_expressions=safe_expressions,
            ),
        )

    def _apply_imported_fit_setup(
        self,
        setup: _FitSetup,
        model: lmfit.Model,
        params: lmfit.Parameters,
        initial_params: lmfit.Parameters,
    ) -> None:
        super()._apply_imported_fit_setup(setup, model, params, initial_params)
        size = int(self._data_full.sizes[self._y_dim_name])
        self._params_full = [None] * size
        self._params_full[self._current_idx] = self._params
        self._initial_params_full = None
        self._initial_params_template = self._initial_params
        self._initial_params_from_coord_template = setup.params_from_coord.copy()
        self._params_from_coord_full = [
            setup.params_from_coord.copy() for _ in range(size)
        ]
        self._params_from_coord_full[self._current_idx] = self._params_from_coord
        self._lazy_params_index_pending = False

    def _code_trust_changed(self) -> None:
        self._fit_execution_capability = None
        if (
            self._lazy_params_index_pending
            and self._pending_fit_status is None
            and self._initial_params_template is not None
            and self._current_fit_execution_allowed()
        ):
            self._refresh_contents_from_index(
                emit_param_changed=False,
                emit_info=False,
                refresh_fit=False,
            )
        super()._code_trust_changed()

    def _apply_fit_tool_status(
        self,
        status: Fit1DTool.StateModel,
        entries: tuple[typing.Any, ...],
        capability: object | None,
        *,
        local_edit: bool,
    ) -> None:
        """Apply base and per-slice state under one execution capability."""
        state2d = status.state2d
        self._pending_param_plot_selection = (
            state2d.param_plot_selection if state2d is not None else ""
        )
        restored_data = self._data_with_saved_dims(self._data_full, state2d)
        if restored_data.dims != self._data_full.dims:
            with self._history_suppressed():
                self._rebuild_ui_for_full_data(
                    restored_data,
                    self._params.copy(),
                    uncertainty=self._uncertainty_full,
                    direct_weights=self._direct_weights_full,
                )

        if state2d is not None:  # pragma: no branch
            y_size = int(self._data_full.sizes[self._y_dim_name])
            self._data_name_full = state2d.data_name_full
            if not local_edit:
                self._params_from_coord_full = [{} for _ in range(y_size)]
                for i, mapping in enumerate(state2d.params_from_coord_full[:y_size]):
                    self._params_from_coord_full[i] = mapping.copy()

            self.fill_mode_combo.setCurrentText(state2d.fill_mode.capitalize())
            self._apply_param_plot_overlay_states(state2d.param_plot_overlay_states)
            if state2d.y_limits is not None:  # pragma: no branch
                max_idx = y_size - 1
                y_min = min(max(state2d.y_limits[0], 0), max_idx)
                y_max = min(max(state2d.y_limits[1], 0), max_idx)
                with (
                    QtCore.QSignalBlocker(self.y_min_spin),
                    QtCore.QSignalBlocker(self.y_max_spin),
                ):
                    self.y_min_spin.setValue(min(y_min, y_max))
                    self.y_max_spin.setValue(max(y_min, y_max))
                self._y_minmax_changed()
            self._current_idx = min(max(state2d.current_idx, 0), y_size - 1)

        self.y_index_spin.setValue(self._current_idx)
        self._update_param_plot_options()
        self._update_param_plot()

        def restore_parameter_groups(repaired_bounds: list[str]) -> None:
            self._update_param_plot_options()
            self._initial_params_template = None
            self._initial_params_from_coord_template = {}
            self._lazy_params_index_pending = False
            if state2d is not None:  # pragma: no branch
                y_size = int(self._data_full.sizes[self._y_dim_name])
                self._params_from_coord_full = [{} for _ in range(y_size)]
                for i, mapping in enumerate(state2d.params_from_coord_full[:y_size]):
                    self._params_from_coord_full[i] = mapping.copy()
                restored_params_full = [
                    self._deserialize_params(params, repaired_bounds=repaired_bounds)
                    for params in state2d.params_full
                ]
                self._params_full = [None] * y_size
                for i, params in enumerate(restored_params_full[:y_size]):
                    self._params_full[i] = params

                self._initial_params_full = None
                if state2d.initial_params_full is not None:
                    self._initial_params_full = [
                        self._initial_params.copy() for _ in range(y_size)
                    ]
                    for i, params in enumerate(state2d.initial_params_full[:y_size]):
                        restored = self._deserialize_params(
                            params, repaired_bounds=repaired_bounds
                        )
                        if restored is not None:
                            self._initial_params_full[i] = restored
                if state2d.initial_params_template is not None:
                    self._initial_params_template = self._deserialize_params(
                        state2d.initial_params_template,
                        repaired_bounds=repaired_bounds,
                    )
                    self._initial_params_from_coord_template = (
                        state2d.initial_params_from_coord.copy()
                    )
                    self._initial_params = self._initial_params_for_index(
                        self._current_idx
                    )

        repaired_bounds: list[str] = []
        previous_repaired_bounds = self._param_bounds_repair_names
        self._param_bounds_repair_names = repaired_bounds
        try:
            super()._apply_fit1d_tool_status(
                status,
                entries,
                capability,
                local_edit=local_edit,
                restore_parameter_groups=restore_parameter_groups,
            )
            if self._pending_fit_status is not None:
                return
        finally:
            self._param_bounds_repair_names = previous_repaired_bounds
        self._show_repaired_parameter_bounds_warning(repaired_bounds)
        self._update_param_plot_options()
        self._update_param_plot()

    @QtCore.Slot()
    def _transpose(self) -> None:
        """Wrap around _do_transpose with a confirmation dialog."""
        msg_box = QtWidgets.QMessageBox(self)
        msg_box.setIcon(QtWidgets.QMessageBox.Icon.Warning)
        msg_box.setText("Transpose Data?")
        msg_box.setInformativeText("All fit results and parameters will be lost.")
        msg_box.setStandardButtons(
            QtWidgets.QMessageBox.StandardButton.Yes
            | QtWidgets.QMessageBox.StandardButton.Cancel
        )
        msg_box.setDefaultButton(QtWidgets.QMessageBox.StandardButton.Yes)

        if (
            msg_box.exec() != QtWidgets.QMessageBox.StandardButton.Yes
        ):  # pragma: no cover
            return

        self._do_transpose()

    def _do_transpose(self) -> None:
        """Transpose the full 2D data (swap axes)."""
        self._transpose_full_data()
        self._notify_data_changed(request=self._calculation_request())

    @_rebuild_ui(mark_fresh=False)
    def _transpose_full_data(self) -> None:
        self._init_full_data_state(
            self._data_full.transpose(),
            uncertainty=(
                None
                if self._uncertainty_full is None
                or self._direct_weights_full is not None
                else self._uncertainty_full.transpose()
            ),
            direct_weights=(
                None
                if self._direct_weights_full is None
                else self._direct_weights_full.transpose()
            ),
            data_name=self._data_name_full,
        )

    @QtCore.Slot()
    def _domain_changed(self) -> None:
        super()._domain_changed()
        self.x_min_line.setPos(self.domain_min_line.x())
        self.x_max_line.setPos(self.domain_max_line.x())

    @QtCore.Slot(object)
    def _on_index_line_dragged(self, line: _SnapCursorLine) -> None:
        pos = line.temp_value
        idx = self._nearest_y_index(pos)
        self._set_current_index(idx)
        self._current_idx = self.y_index_spin.value()

    @QtCore.Slot(object)
    def _on_min_line_dragged(self, line: _SnapCursorLine) -> None:
        pos = line.temp_value
        idx = self._nearest_y_index(pos)
        idx = min(int(idx), self.y_max_spin.value())
        self.y_min_spin.setValue(idx)

    @QtCore.Slot(object)
    def _on_max_line_dragged(self, line: _SnapCursorLine) -> None:
        pos = line.temp_value
        idx = self._nearest_y_index(pos)
        idx = max(int(idx), self.y_min_spin.value())
        self.y_max_spin.setValue(idx)

    def _nearest_y_index(self, value: float) -> int:
        y_vals = self._y_values()
        return int(np.abs(y_vals - value).argmin())

    @QtCore.Slot()
    def _y_index_changed(self) -> None:
        self._fit_configuration_changed()
        self._current_idx = self.y_index_spin.value()
        y_vals = self._y_values()
        curr_val = y_vals[self._current_idx]
        self.index_line.setPos(curr_val)
        self.param_plot_index_line.setPos(curr_val)
        self.y_value_spin.setValue(curr_val)
        self._refresh_contents_from_index()

    @QtCore.Slot()
    def _update_param_plot_options(self) -> None:
        with QtCore.QSignalBlocker(self.param_plot_combo):
            prev_param = (
                self._pending_param_plot_selection
                or self.param_plot_combo.currentText()
            )
            self.param_plot_combo.clear()
            updated_names = self._param_plot_names()
            if updated_names:
                self._pending_param_plot_selection = ""
            self.param_plot_combo.addItems(updated_names)
            for name in updated_names:
                self._param_plot_overlay_states.setdefault(name, False)
            self._remove_unavailable_param_plot_overlay_items(updated_names)
            if prev_param in updated_names:
                self.param_plot_combo.setCurrentText(prev_param)
            self.param_plot_combo.setEnabled(bool(updated_names))
        self._sync_param_plot_overlay_check()
        self._update_param_plot_overlays()

    def _apply_param_plot_overlay_states(self, states: dict[str, bool]) -> None:
        """Apply saved overlay states and refresh overlay UI."""
        self._param_plot_overlay_states = dict(states)
        for name in self._param_plot_names():
            self._param_plot_overlay_states.setdefault(name, False)
        self._sync_param_plot_overlay_check()
        self._update_param_plot_overlays()

    def _remove_unavailable_param_plot_overlay_items(
        self, param_names: list[str]
    ) -> None:
        """Remove visible overlays for parameters without fit-result data."""
        available = set(param_names)
        for name in list(self._param_plot_overlay_items):
            if name in available:
                continue
            errbar, scatter = self._param_plot_overlay_items.pop(name)
            self.image_plot.removeItem(errbar)
            self.image_plot.removeItem(scatter)
            if self.image_plot_legend is not None:
                self.image_plot_legend.removeItem(name)

    def _toggle_param_plot_overlay(self, checked: bool) -> None:
        """Toggle overlay visibility for the currently selected parameter."""
        param_name = self.param_plot_combo.currentText()
        if not param_name:  # pragma: no cover
            return
        self._param_plot_overlay_states[param_name] = checked
        self._update_param_plot_overlays()
        self._write_state()

    def _image_legend_has_name(self, name: str) -> bool:
        if self.image_plot_legend is None:  # pragma: no cover
            return False
        return any(item[1].text == name for item in self.image_plot_legend.items)

    def _apply_model(
        self,
        model: lmfit.Model,
        *,
        model_state: tuple[str, str] | None = None,
        model_load_path: str | None = None,
        merge_params: bool = False,
        reset_params_from_coord: bool = False,
        refresh_views: bool = True,
    ) -> None:
        self._initial_params_template = None
        self._initial_params_from_coord_template = {}
        self._lazy_params_index_pending = False
        old_model = self._model
        params_full = list(self._params_full)
        params_from_coord_full = [
            mapping.copy() for mapping in self._params_from_coord_full
        ]
        initial_params_full = (
            None
            if self._initial_params_full is None
            else list(self._initial_params_full)
        )
        for i in range(self._data_full.sizes[self._y_dim_name]):
            if i == self._current_idx:
                continue

            prev_params: lmfit.Parameters | None = self._params_full[i]
            new_params: lmfit.Parameters | None = None
            if prev_params is not None:
                prev_params = prev_params.copy()
                new_params = model.make_params()
                if merge_params and old_model is not None:
                    self._merge_params(prev_params, new_params, old_model, model)
                params_full[i] = new_params

            if reset_params_from_coord:
                params_from_coord_full[i] = {}

            for k in list(params_from_coord_full[i].keys()):
                if new_params is not None and k not in new_params:
                    params_from_coord_full[i].pop(k)

            if initial_params_full is not None and new_params is not None:
                initial_params_full[i] = new_params.copy()

        super()._apply_model(
            model,
            model_state=model_state,
            model_load_path=model_load_path,
            merge_params=merge_params,
            reset_params_from_coord=reset_params_from_coord,
            refresh_views=False,
        )
        self._params_full = params_full
        self._params_from_coord_full = params_from_coord_full
        self._initial_params_full = initial_params_full
        if refresh_views:
            self._finish_model_change()
        else:
            self._update_params_full()

    def _finish_model_change(self, *, refresh_fit: bool = True) -> None:
        """Refresh the fit preview and Fit2D parameter plots."""
        self._update_params_full()
        super()._finish_model_change(refresh_fit=refresh_fit)
        self._update_param_plot_options()
        self._update_param_plot()

    @QtCore.Slot()
    def _update_param_plot(self) -> None:
        param_name = self.param_plot_combo.currentText()
        self.param_plot.setLabel("bottom", param_name)
        plot_y, param_values, param_errors = self._param_plot_data(param_name)
        self.param_plot_errbar.setData(x=param_values, y=plot_y, width=param_errors)
        self.param_plot_scatter.setData(x=param_values, y=plot_y)
        self._sync_param_plot_overlay_check()
        self._update_param_plot_overlays()

    def _on_image_legend_sample_clicked(self, sample, event=None) -> None:
        """Mirror legend-driven visibility changes to error bars and state."""
        item = getattr(sample, "item", None)
        if item is None:
            return
        for name, (errbar, scatter) in self._param_plot_overlay_items.items():
            if scatter is not item:
                continue
            erlab.interactive.utils.single_shot(
                self,
                0,
                functools.partial(self._sync_overlay_visibility, name, scatter, errbar),
                scatter,
                errbar,
            )
            break

    def _sync_overlay_visibility(
        self,
        name: str,
        scatter: pg.ScatterPlotItem,
        errbar: pg.ErrorBarItem,
    ) -> None:
        """Sync overlay visibility/state after legend toggles."""
        visible = scatter.isVisible()
        errbar.setVisible(visible)
        self._param_plot_overlay_states[name] = visible
        if self.param_plot_combo.currentText() == name:
            self._sync_param_plot_overlay_check(checked=visible)
        self._write_state()

    def _sync_param_plot_overlay_check(self, *, checked: bool | None = None) -> None:
        """Update the overlay checkbox for the current parameter."""
        param_name = self.param_plot_combo.currentText()
        if not param_name:  # pragma: no cover
            with QtCore.QSignalBlocker(self.param_plot_overlay_check):
                self.param_plot_overlay_check.setChecked(False)
                self.param_plot_overlay_check.setEnabled(False)
            return
        if checked is None:  # pragma: no branch
            checked = self._param_plot_overlay_states.get(param_name, False)
        with QtCore.QSignalBlocker(self.param_plot_overlay_check):
            self.param_plot_overlay_check.setChecked(checked)
            self.param_plot_overlay_check.setEnabled(True)

    def _clear_image_plot_legend(self) -> None:
        """Remove all entries from the image plot legend."""
        if self.image_plot_legend is None:  # pragma: no cover
            return
        for item in list(self.image_plot_legend.items):  # pragma: no branch
            self.image_plot_legend.removeItem(item[1].text)
        self.image_plot_legend.setVisible(False)

    def _param_plot_data(
        self,
        param_name: str,
        *,
        y_vals: np.ndarray | None = None,
        params_list: list[lmfit.Parameters | None] | None = None,
        include_missing: bool = False,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if not param_name:  # pragma: no cover
            return np.array([]), np.array([]), np.array([])
        if y_vals is None or params_list is None:
            y_range_slice = self._y_range_slice()
            y_vals = self._y_values()[y_range_slice]
            params_list = self._fit_result_params_list(self._plot_rows[y_range_slice])

        plot_y = []
        param_values = []
        param_errors = []
        for y, params in zip(y_vals, params_list, strict=True):
            if (params is None) or (param_name not in params):
                if include_missing:
                    plot_y.append(y)
                    param_values.append(np.nan)
                    param_errors.append(np.nan)
                continue
            param = params[param_name]
            plot_y.append(y)
            param_values.append(self._parameter_value(param))
            stderr = param.stderr
            param_errors.append(
                stderr
                if stderr is not None and np.isfinite(stderr) and stderr > 0
                else np.nan
            )

        return np.array(plot_y), np.array(param_values), np.array(param_errors)

    @staticmethod
    def _fit_result_params(result_ds: xr.Dataset | None) -> lmfit.Parameters | None:
        if result_ds is None or "modelfit_results" not in result_ds.data_vars:
            return None
        try:
            result = result_ds.modelfit_results.compute().item()
        except Exception:
            logger.warning(
                "Ignoring invalid Fit2D result dataset for parameter plot",
                exc_info=True,
                extra={"suppress_ui_alert": True},
            )
            return None
        params = getattr(result, "params", None)
        if not isinstance(result, lmfit.model.ModelResult) or params is None:
            logger.warning(
                "Ignoring non-ModelResult Fit2D result dataset for parameter plot",
                extra={"suppress_ui_alert": True},
            )
            return None
        try:
            nfev = int(getattr(result, "nfev", 0) or 0)
        except (TypeError, ValueError, OverflowError):
            nfev = 0
        if nfev <= 0:
            logger.debug(
                "Ignoring unfitted Fit2D result dataset for parameter plot",
                extra={"suppress_ui_alert": True},
            )
            return None
        return params

    @classmethod
    def _fit_result_params_list(
        cls, result_datasets: list[xr.Dataset | None]
    ) -> list[lmfit.Parameters | None]:
        return [cls._fit_result_params(result_ds) for result_ds in result_datasets]

    def _param_plot_names(self) -> list[str]:
        names: list[str] = []
        seen: set[str] = set()
        for params in self._fit_result_params_list(
            self._plot_rows[self._y_range_slice()]
        ):
            if params is None:
                continue
            for name in params:
                if name in seen:
                    continue
                seen.add(name)
                names.append(name)
        return names

    def _parameter_axis(self, y: np.ndarray) -> xr.Variable:
        return xr.Variable(
            (self._y_dim_name,), y, attrs=self._data_full[self._y_dim_name].attrs
        )

    def _param_plot_dataarrays(
        self, param_name: str, *, include_missing: bool = False
    ) -> tuple[xr.DataArray, xr.DataArray]:
        plot_y, param_values, param_errors = self._param_plot_data(
            param_name, include_missing=include_missing
        )
        coords = {self._y_dim_name: self._parameter_axis(plot_y)}
        dims = (self._y_dim_name,)
        return (
            xr.DataArray(
                param_values,
                coords=coords,
                dims=dims,
                name=f"{param_name}_values",
            ),
            xr.DataArray(
                param_errors,
                coords=coords,
                dims=dims,
                name=f"{param_name}_stderr",
            ),
        )

    def _param_plot_dataarrays_for_weighted_fit(
        self, param_name: str, *, include_missing: bool = False
    ) -> tuple[xr.DataArray, xr.DataArray]:
        values, stderr = self._param_plot_dataarrays(
            param_name, include_missing=include_missing
        )
        valid = np.isfinite(values) & np.isfinite(stderr) & (stderr > 0)
        return values.where(valid), stderr.where(valid)

    def _param_plot_dataarray(
        self, param_name: str, *, stderr: bool = False
    ) -> xr.DataArray:
        values, errors = self._param_plot_dataarrays(param_name)
        return errors if stderr else values

    def _uses_parameter_graph(self) -> bool:
        # Keep the existing script export for older fits and custom models.
        return (
            self._direct_weights_full is None
            and self._infer_model_choice(self._model)
            in ModelFitOperation.supported_models
            and any(
                ds is not None and "__figure_fit_execution__" in ds.attrs
                for ds in self._result_ds_full[self._y_range_slice()]
            )
        )

    def _graph_output_step(self, output_id: str) -> FitParameterSelectionOperation:
        parts = self._parameter_output_parts(output_id)
        if parts is None or not parts[1]:
            raise ValueError("Select a fit parameter to open in ImageTool.")
        output = parts[0]
        return FitParameterSelectionOperation(
            parameter=parts[1],
            output="stderr"
            if output == self.Output.PARAMETER_STDERR
            else "value_valid_stderr"
            if output == self.Output.PARAMETER_VALUES_FOR_WEIGHTED_FIT
            else "value",
        )

    def _graph_preview(self) -> erlab.interactive.utils._ToolPreview | None:
        from erlab.analysis.fit._parameter import _parameter_table

        self._flush_restore_work()
        selected = self._y_range_slice()
        results = self._result_ds_full[selected]
        rows = self._fit_result_params_list(results)
        # Columns belong to the fits. Unapplied model changes affect only
        # the controls, even when the selected slice has no fitted rows.
        columns = rows
        if all(row is None for row in rows):
            columns = self._fit_result_params_list(self._result_ds_full)
        names = list(
            dict.fromkeys(
                name for params in columns if params is not None for name in params
            )
        )
        if not names:
            return None
        y = self._y_values()[selected]
        values = np.full((len(y), len(names)), np.nan)
        errors = np.full_like(values, np.nan)
        for i, params in enumerate(rows):
            if params is None:
                continue
            for j, name in enumerate(names):
                if name in params:
                    values[i, j] = self._parameter_value(params[name])
                    errors[i, j] = params[name].stderr
        param = "param_" if self._y_dim_name == "param" else "param"
        dims = (self._y_dim_name, param)
        coords = {self._y_dim_name: self._parameter_axis(y), param: names}
        table = _parameter_table(
            xr.DataArray(values, dims=dims, coords=coords),
            xr.DataArray(errors, dims=dims, coords=coords),
        )
        operations: tuple[ToolProvenanceOperation, ...] = ()
        settings = ExecutionSettings()
        if all(row is not None for row in rows):
            settings, operations = self._accepted_fit_operations(results)
        # An output can outlive the editor. Keep the small table so that a
        # later Refresh never needs to run a numerical fit to read a column.
        return erlab.interactive.utils._ToolPreview(
            data=table,
            settings=settings,
            operations=operations,
            report=self._calculation_report(),
            retain=True,
        )

    @staticmethod
    def _row_settings(row: xr.Dataset | None) -> ExecutionSettings | None:
        if row is not None:
            with contextlib.suppress(KeyError, ValueError, TypeError):
                options = json.loads(row.attrs["__figure_fit_execution__"])
                if isinstance(options, dict):
                    return ExecutionSettings.from_options(options)
        return None

    def _accepted_fit_operations(
        self,
        results: list[xr.Dataset | None],
        *,
        param_name: str | None = None,
        stderr: bool = False,
        for_weighted_fit: bool = False,
    ) -> tuple[ExecutionSettings, tuple[ToolProvenanceOperation, ...]]:
        """Use the submitted inputs, initial parameters and settings of all rows."""
        snapshot = (ExecutionSettings(), ())
        if not results or results[0] is None:
            return snapshot
        attrs = results[0].attrs
        config = attrs.get("__figure_fit_configuration__")
        options = attrs.get("__figure_fit_execution__")
        settings = self._row_settings(results[0])
        if not config or settings is None:
            return snapshot
        initial = []
        for ds in results:
            if (
                ds is None
                or ds.attrs.get("__figure_fit_configuration__") != config
                or ds.attrs.get("__figure_fit_execution__") != options
            ):
                return snapshot
            params = self._extract_fit_result(ds).init_params
            if params is None:
                return snapshot
            initial.append(params)
        # Older or incomplete fit metadata cannot establish an executable recipe.
        try:
            submitted = json.loads(config)
            current = json.loads(self._figure_fit_configuration())
            if any(
                submitted[key] != current[key]
                for key in ("coordinate", "weighting", "weighting_values")
            ):
                return snapshot
            operation = self._parameter_model_fit_operation(
                param_name,
                stderr=stderr,
                for_weighted_fit=for_weighted_fit,
                model=self._extract_fit_result(results[0]).model,
                initial=initial,
                submitted=submitted,
            )
        except (KeyError, TypeError, ValueError):
            return snapshot
        if operation is None:
            return snapshot
        return settings, self._model_fit_operations(operation)

    def _show_dataarray_in_itool(
        self,
        data: xr.DataArray,
        *,
        output_id: str | enum.Enum | None = None,
    ) -> None:
        if output_id is None:
            tool = self._launch_detached_output_imagetool(
                data,
                provenance_spec=self.detached_output_imagetool_provenance(data),
            )
        else:
            tool = self._launch_output_imagetool(output_id=output_id)
        if tool is not None:
            self._itool = tool

    def _parameter_output_target(
        self,
        param_name: str,
        output: Output,
    ) -> str | None:
        output_id = self._parameter_output_id(output, param_name)
        tool = self._launch_output_imagetool(output_id=output_id, prompt_on_reuse=False)
        if tool is None:
            return None
        target = self._output_imagetool_target(output_id)
        return target if isinstance(target, str) else None

    def _open_parameter_values_in_ftool(self) -> None:
        manager, parent_uid = self._managed_output_imagetool_parent()
        if manager is None or parent_uid is None:
            self._show_warning(
                "ImageTool Manager required",
                "Open ftool in ImageTool Manager to fit parameter values.",
            )
            return

        current = self.param_plot._current_param_dataarrays(for_weighted_fit=True)
        if current is None:
            return

        param_name, _, _ = current
        targets = []
        created = []
        for output in (
            self.Output.PARAMETER_VALUES_FOR_WEIGHTED_FIT,
            self.Output.PARAMETER_STDERR,
        ):
            existing = self._output_imagetool_target(
                self._parameter_output_id(output, param_name)
            )
            target = self._parameter_output_target(param_name, output)
            if target is None:
                self._show_warning(
                    "Could not open parameter data",
                    "Could not open the selected parameter values and standard errors "
                    "in ImageTool Manager.",
                )
                break
            targets.append(target)
            if existing is None:
                created.append(target)
        else:
            if manager.open_weighted_ftool(*targets) is not None:
                return
        for target in created:
            manager._remove_childtool(target)

    def _add_parameter_plot_to_figure(self) -> None:
        current = self.param_plot._current_param_dataarrays()
        if current is None:
            return

        manager, parent_uid = self._managed_output_imagetool_parent()
        if manager is None or parent_uid is None:
            self._show_warning(
                "ImageTool Manager required",
                "Open ftool in ImageTool Manager to add parameter plots to Figure "
                "Composer.",
            )
            return

        param_name, _values, _stderr = current
        manager._figure_workflows.add_fit_parameters_to_figure(
            self, parameter=param_name
        )

    def _update_param_plot_overlays(self) -> None:
        """Update overlay items and legend for active parameters."""
        if not any(self._param_plot_overlay_states.values()):
            if self._param_plot_overlay_items:
                for errbar, scatter in self._param_plot_overlay_items.values():
                    self.image_plot.removeItem(errbar)
                    self.image_plot.removeItem(scatter)
                self._param_plot_overlay_items = {}
            self._clear_image_plot_legend()
            return

        y_range_slice = self._y_range_slice()
        y_vals = self._y_values()[y_range_slice]
        params_list = self._fit_result_params_list(self._plot_rows[y_range_slice])
        available_names = set(self._param_plot_names())
        enabled = []
        for name, checked in self._param_plot_overlay_states.items():
            if not checked or name not in available_names:
                items = self._param_plot_overlay_items.pop(name, None)
                if items is not None:
                    errbar, scatter = items
                    self.image_plot.removeItem(errbar)
                    self.image_plot.removeItem(scatter)
                continue
            enabled.append(name)
            self._update_param_plot_overlay_data(
                name, y_vals=y_vals, params_list=params_list
            )

        if self.image_plot_legend is None:
            return
        if not enabled:
            self._clear_image_plot_legend()
            return
        for name in enabled:
            if not self._image_legend_has_name(name):
                scatter = self._param_plot_overlay_items.get(name, (None, None))[1]
                if scatter is not None:
                    self.image_plot_legend.addItem(scatter, name)
        for item in list(self.image_plot_legend.items):
            if item[1].text not in enabled:
                self.image_plot_legend.removeItem(item[1].text)
        self.image_plot_legend.setVisible(True)

    def _update_param_plot_overlay_data(
        self,
        param_name: str,
        *,
        y_vals: np.ndarray | None = None,
        params_list: list[lmfit.Parameters | None] | None = None,
    ) -> None:
        """Create/update overlay items for a single parameter."""
        items = self._param_plot_overlay_items.get(param_name)
        if items is None:
            names = list(self._model.param_names)
            idx = names.index(param_name) if param_name in names else 0
            color = pg.intColor(idx, hues=max(len(names), 1), sat=128)
            errbar = pg.ErrorBarItem(pen=pg.mkPen(color=color, width=1))
            scatter = pg.ScatterPlotItem(
                size=2,
                pen=pg.mkPen(color=color),
                brush=pg.mkBrush(color),
                pxMode=True,
            )
            items = (errbar, scatter)
            self._param_plot_overlay_items[param_name] = items
            self.image_plot.addItem(errbar)
            self.image_plot.addItem(scatter)
        plot_y, param_values, param_errors = self._param_plot_data(
            param_name, y_vals=y_vals, params_list=params_list
        )
        errbar, scatter = items
        errbar.setData(x=param_values, y=plot_y, width=param_errors)
        scatter.setData(x=param_values, y=plot_y)

    def _initial_params_for_index(self, index: int) -> lmfit.Parameters:
        if self._initial_params_full is not None:
            return self._initial_params_full[index]
        if self._initial_params_template is None:
            return self._initial_params
        params = self._initial_params_template.copy()
        data = self._data_full.isel({self._y_dim_name: index})
        for name, coord_name in self._initial_params_from_coord_template.items():
            params[name].value = float(data.coords[coord_name].item())
        return params

    def _load_row_inputs(self) -> None:
        self._data = self._data_full.isel({self._y_dim_name: self._current_idx})
        self._direct_weights = self._current_direct_weights()
        self._uncertainty = self._current_uncertainty()

    def _load_contents_from_index(self) -> bool:
        self._load_row_inputs()
        params = self._params_full[self._current_idx]
        params_from_coord = self._params_from_coord_full[self._current_idx]
        last_ds = self._plot_rows[self._current_idx]
        self._last_result_ds = last_ds
        if self._initial_params_template is not None:
            if not self._current_fit_execution_allowed():
                self._params_from_coord = params_from_coord
                self._lazy_params_index_pending = True
                return False
            self._initial_params = self._initial_params_for_index(self._current_idx)
        elif self._initial_params_full is not None:
            self._initial_params = self._initial_params_full[self._current_idx]
        if params is None:
            params = self._initial_params.copy()
        for param_name, param_coord in dict(params_from_coord).items():
            if param_name in params:
                if param_coord in self._data.coords:
                    params[param_name].value = float(self._data[param_coord].values)
            else:
                del params_from_coord[param_name]

        self._params = params
        self._params_from_coord = params_from_coord
        self._lazy_params_index_pending = False
        return True

    def _refresh_contents_from_index(
        self,
        *,
        mark_fit_stale: bool = True,
        update_widgets: bool = True,
        elapsed: float | None = None,
        emit_info: bool = True,
        emit_param_changed: bool = True,
        refresh_fit: bool = True,
    ) -> None:
        if not self._load_contents_from_index():
            return
        if not update_widgets:
            return

        self.param_model.set_params(
            self._params,
            self._params_from_coord,
            emit_changed=emit_param_changed,
        )
        if not emit_param_changed:
            if refresh_fit:
                self._update_fit_curve()
            self._refresh_slider_from_model()
        self._populate_data_curve()

        self._data_name = (
            self._data_name_full
            + ".isel("
            + erlab.interactive.utils.format_kwargs(
                {self._y_dim_name: self._current_idx}
            )
            + ")"
        )

        if self._last_result_ds is not None:
            result = self._last_result_ds.modelfit_results.compute().item()
            self._set_fit_stats(result, elapsed=elapsed, emit_info=emit_info)
            if mark_fit_stale:
                self._mark_fit_stale(emit_info=emit_info)
            else:
                self._mark_fit_fresh(emit_info=emit_info)
        else:
            self._set_fit_stats(None, emit_info=emit_info)
            self._mark_fit_stale(emit_info=emit_info)
        if emit_info:
            self._emit_info_changed()

    @_rebuild_ui(mark_fresh=True, restore_fit_result=True)
    def _restore_from_fit_dataset(
        self, fit_ds: xr.Dataset, *, model: lmfit.Model | None = None
    ) -> None:
        fit_data = self._extract_fit_data(fit_ds)
        if fit_data.ndim != 2:
            raise ValueError("Fit dataset does not contain 2D data.")

        if "modelfit_results" not in fit_ds.data_vars:
            raise ValueError(
                "Fit dataset is missing the 'modelfit_results' variable containing "
                "the serialized fit results."
            )

        y_dim = fit_data.dims[0]
        results_da = fit_ds["modelfit_results"]
        if results_da.ndim != 1 or results_da.dims[0] != y_dim:
            raise ValueError(
                "Fit dataset result dimensions do not match the data slices."
            )
        if results_da.sizes[y_dim] != fit_data.sizes[y_dim]:
            raise ValueError(
                "Fit dataset contains a different number of fit results than data "
                "slices."
            )

        slice_states: list[tuple[_FitRestoreState, xr.Dataset]] = []
        for idx in range(results_da.sizes[y_dim]):
            slice_ds = fit_ds.isel({y_dim: idx}).copy()
            slice_ds = self._restore_fit_parameter_axes(slice_ds)
            slice_ds = self._trim_fit_result_to_range(slice_ds)
            restore = self._parse_fit_dataset_for_restore(slice_ds, model=model)
            if restore.data.ndim != 1:
                raise ValueError(
                    "Fit dataset slice does not contain a 1D DataArray for fitting."
                )
            slice_states.append((restore, slice_ds))

        base_model = slice_states[0][0].model
        if not self._models_match(
            base_model,
            (restore.result.model or restore.model for restore, _ in slice_states),
        ):
            raise ValueError(
                "Fit dataset contains mixed model definitions across slices."
            )

        self._model = base_model
        self._serialized_model_state = self._serialize_model_state(base_model)
        self._init_full_data_state(
            fit_data,
            uncertainty=self._uncertainty_full,
            data_name=self._data_name_full,
        )
        self._current_idx = min(
            self._current_idx, self._data_full.sizes[self._y_dim_name] - 1
        )
        y_size = fit_data.sizes[y_dim]
        self._params_full = [restore.params.copy() for restore, _ in slice_states]
        self._initial_params_full = [
            restore.params.copy() for restore, _ in slice_states
        ]
        self._params_from_coord_full = [{} for _ in range(y_size)]
        self._result_ds_full = [
            self._fit_result_with_range(slice_ds) for _, slice_ds in slice_states
        ]
        self._figure_fit_restore_configuration = self._figure_fit_configuration()
        self._figure_fit_restored_indices = set(range(len(self._result_ds_full)))
        self._fit_is_current = True
        self._refresh_fit_code_entries()
        self._cache_fit_result_payload()
        self._update_param_plot_options()
        self._update_param_plot()

    def _fit_result_dataset_for_persistence(self) -> xr.Dataset | None:
        """Return all current slice results before opaque serialization."""
        saved_results = [
            result_ds.expand_dims({self._PERSISTED_FIT_INDEX_DIM: [idx]})
            for idx, result_ds in enumerate(self._result_ds_full)
            if result_ds is not None
        ]
        if not saved_results:
            return None
        return self._concat_fit_results(
            saved_results,
            dim=self._PERSISTED_FIT_INDEX_DIM,
        )

    def _apply_restored_fit_result(
        self, sparse: xr.Dataset, *, fit_is_current: bool
    ) -> None:
        """Attach one authorized decoded sparse result payload."""
        y_size = int(self._data_full.sizes[self._y_dim_name])
        self._result_ds_full = [None] * y_size
        for i, index in enumerate(sparse[self._PERSISTED_FIT_INDEX_DIM].values):
            idx = int(index)
            if 0 <= idx < y_size:
                result_ds = sparse.isel({self._PERSISTED_FIT_INDEX_DIM: i}).drop_vars(
                    self._PERSISTED_FIT_INDEX_DIM
                )
                if self._y_dim_name in self._data_full.coords:
                    result_ds = result_ds.assign_coords(
                        {
                            self._y_dim_name: self._data_full.coords[
                                self._y_dim_name
                            ].isel({self._y_dim_name: idx})
                        }
                    )
                result_ds = self._trim_fit_result_to_range(result_ds)
                result_ds = self._restore_fit_parameter_axes(result_ds)
                self._result_ds_full[idx] = self._fit_result_with_range(result_ds)
        self._refresh_contents_from_index(mark_fit_stale=not fit_is_current)
        self._update_param_plot_options()
        self._update_param_plot()

    def _publish_selected_rows(self) -> None:
        # Selecting existing rows reuses the fit's execution settings.
        rows = self._result_ds_full[self._y_range_slice()]
        settings = self._row_settings(rows[0]) if rows else None
        self._notify_data_changed(request=self._calculation_request(execution=settings))

    @QtCore.Slot()
    def _y_range_edited(self) -> None:
        self._publish_selected_rows()
        self._y_minmax_changed()

    def _restore_history_state(self, state: Fit1DTool.StateModel) -> None:
        previous = self._y_range_slice()
        dims = self._data_full.dims
        self.tool_status = state
        if self._data_full.dims != dims or self._y_range_slice() != previous:
            self._publish_selected_rows()

    def _y_minmax_changed(self) -> None:
        y_vals = self._y_values()
        min_idx = self.y_min_spin.value()
        max_idx = self.y_max_spin.value()
        self.y_min_spin.setMaximum(max_idx)
        self.y_max_spin.setMinimum(min_idx)
        self.y_index_spin.setRange(min_idx, max_idx)
        min_val, max_val = y_vals[min_idx], y_vals[max_idx]
        y_min, y_max = float(np.min(y_vals)), float(np.max(y_vals))
        self.y_min_line.setBounds((y_min, y_max))
        self.y_max_line.setBounds((y_min, y_max))
        low, high = sorted((min_val, max_val))
        self.index_line.setBounds((low, high))
        self.y_min_line.setPos(min_val)
        self.y_max_line.setPos(max_val)
        self._update_full_fit_saveable()
        self._update_param_plot_options()
        self._update_param_plot()
        self._fit_configuration_changed()
        self._write_state()
        self._emit_info_changed()

    def _y_range_slice(self) -> slice:
        return slice(self.y_min_spin.value(), self.y_max_spin.value() + 1)

    @QtCore.Slot()
    def _next_index(self) -> None:
        if self._current_idx < self.y_max_spin.value():
            self._set_current_index(self._current_idx + 1)

    @QtCore.Slot()
    def _prev_index(self) -> None:
        if self._current_idx > self.y_min_spin.value():
            self._set_current_index(self._current_idx - 1)

    def _set_current_index(self, index: int) -> None:
        self.y_index_spin.setValue(int(index))

    def _fill_params_from(
        self, target_index: int, mode=None, *, update_widgets: bool = True
    ) -> None:
        if (
            target_index < self.y_min_spin.value()
            or target_index > self.y_max_spin.value()
        ):
            self._show_warning(
                "Invalid Index",
                "Cannot fill parameters because the given index is out of bounds.",
            )
            return
        if mode is None:
            mode = self.fill_mode_combo.currentText().lower()

        if mode == "none":
            self._params_from_coord_full[self._current_idx] = (
                self._params_from_coord_full[target_index].copy()
            )
            return
        candidate_params_full = self._params_full.copy()
        extrapolation_params: tuple[lmfit.Parameters, lmfit.Parameters] | None = None
        initialize_target = False
        if mode == "extrapolate":
            i2 = target_index
            i1 = i2 + (target_index - self._current_idx)
            if i1 < self.y_min_spin.value() or i1 > self.y_max_spin.value():
                mode = "previous"
            else:
                params1 = self._params_full[i1]
                params2 = self._params_full[i2]
                if params1 is None or params2 is None:
                    mode = "previous"
                else:
                    params = params2
                    extrapolation_params = (params1, params2)

        if mode == "previous":
            params = candidate_params_full[target_index]
            if params is None:
                params = self._initial_params
                candidate_params_full[target_index] = params
                initialize_target = True
        elif mode != "extrapolate":
            raise ValueError(f"Unsupported parameter fill mode: {mode!r}")

        candidate_params_full[self._current_idx] = params
        candidate_entries = self._fit_code_entries_with_params_full(
            candidate_params_full
        )
        safe_expressions = self._safe_model_parameter_expressions(
            self._serialized_model_state
        )
        evaluation_entries = (
            *(
                entry
                for entry in candidate_entries
                if entry.feature == self._MODEL_CODE_TRUST_FEATURE
            ),
            *self._parameter_code_trust_entries(
                self._live_parameter_expressions(params),
                location_prefix="evaluation",
                safe_expressions=safe_expressions,
            ),
        )
        code_changed = candidate_entries != self._fit_code_entries
        candidate_sources = self._params_from_coord_full.copy()
        candidate_sources[self._current_idx] = self._params_from_coord_full[
            target_index
        ].copy()

        def apply_change() -> None:
            if extrapolation_params is None:
                current_params = params.copy()
            else:
                params1, params2 = extrapolation_params
                current_params = params2.copy()
                for name in current_params:
                    if (
                        name in params1
                        and params1[name].expr is None
                        and params2[name].expr is None
                    ):
                        current_params[name].set(
                            value=(
                                2 * self._parameter_value(params2[name])
                                - self._parameter_value(params1[name])
                            )
                        )
            if initialize_target:
                candidate_params_full[target_index] = params.copy()
            candidate_params_full[self._current_idx] = current_params
            self._params_full = candidate_params_full
            self._params_from_coord_full = candidate_sources
            self._load_contents_from_index()
            if code_changed:
                self._refresh_fit_code_entries()
            self._refresh_contents_from_index(update_widgets=update_widgets)

        self._apply_local_code_inventory_change(
            self._fit_code_entries,
            candidate_entries,
            evaluation_entries,
            apply_change,
            focus_on_block=True,
        )

    def _fill_params_from_prev(self) -> None:
        self._fill_params_from(self._current_idx - 1)

    def _fill_params_from_next(self) -> None:
        self._fill_params_from(self._current_idx + 1)

    def _fill_params_from_index(self) -> None:
        idx, ok = QtWidgets.QInputDialog.getInt(
            self,
            "Fill Parameters From Index",
            f"Enter index ({self.y_min_spin.value()} - {self.y_max_spin.value()}):",
            value=self._current_idx,
            min=self.y_min_spin.value(),
            max=self.y_max_spin.value(),
        )
        if ok:
            self._fill_params_from(idx)

    def _reset_params_all(self) -> None:
        match QtWidgets.QMessageBox.question(
            self,
            "Reset All",
            "All parameters for every index will be reset to their default values. "
            "Continue?",
            QtWidgets.QMessageBox.StandardButton.Yes
            | QtWidgets.QMessageBox.StandardButton.No,
            QtWidgets.QMessageBox.StandardButton.No,
        ):
            case QtWidgets.QMessageBox.StandardButton.No:
                return
            case _:
                pass

        source_params_full: list[lmfit.Parameters | None]
        if self._initial_params_template is not None:
            if not self._current_fit_execution_allowed(focus_on_block=True):
                return
            source_params_full = [None] * len(self._params_full)
            source_params_full[self._current_idx] = self._initial_params_for_index(
                self._current_idx
            )
        else:
            source_params_full = (
                list(self._initial_params_full)
                if self._initial_params_full is not None
                else [self._initial_params] * len(self._params_full)
            )
        candidate_entries = self._fit_code_entries_with_params_full(source_params_full)
        safe_expressions = self._safe_model_parameter_expressions(
            self._serialized_model_state
        )
        evaluation_entries = (
            *(
                entry
                for entry in candidate_entries
                if entry.feature == self._MODEL_CODE_TRUST_FEATURE
            ),
            *(
                entry
                for index, params in enumerate(source_params_full)
                if params is not None
                for entry in self._parameter_code_trust_entries(
                    self._live_parameter_expressions(params),
                    location_prefix=f"evaluation/{index}",
                    safe_expressions=safe_expressions,
                )
            ),
        )
        code_changed = candidate_entries != self._fit_code_entries
        self._invalidate_fit_result_payload()

        def apply_change() -> None:
            params_full = [
                None if params is None else params.copy()
                for params in source_params_full
            ]
            self._params_full = params_full
            self._params_from_coord_full = [{} for _ in range(len(params_full))]
            self._result_ds_full = [None] * len(params_full)
            self._load_contents_from_index()
            if code_changed:
                self._refresh_fit_code_entries()
            self._refresh_contents_from_index()
            self._update_param_plot_options()
            self._update_param_plot()
            self._notify_data_changed(request=self._calculation_request())
            self._mark_fit_stale()

        self._apply_local_code_inventory_change(
            self._fit_code_entries,
            candidate_entries,
            evaluation_entries,
            apply_change,
            focus_on_block=True,
        )

    def _set_fit_running(
        self,
        running: bool,
        *,
        multi: bool,
        step: int = 0,
        total: int = 0,
        emit_info: bool = True,
    ) -> None:
        super()._set_fit_running(
            running,
            multi=multi,
            step=step,
            total=total,
            emit_info=emit_info,
        )
        self.fit_down_button.setDisabled(running)
        self.fit_up_button.setDisabled(running)
        self.index_group.setDisabled(running)
        for line in (
            self.x_min_line,
            self.x_max_line,
            self.index_line,
            self.y_min_line,
            self.y_max_line,
            self.param_plot_index_line,
        ):
            line.setMovable(not running)

    def _capture_figure_fit_metadata(self, result_ds: xr.Dataset) -> None:
        if not result_ds.attrs.get("__figure_fit_captured__"):
            result_ds.attrs["__figure_fit_execution__"] = json.dumps(
                ExecutionSettings.capture().as_dict()
            )
        super()._capture_figure_fit_metadata(result_ds)

    def _fit_job(self) -> _FitJob:
        """Identify the Fit2D slice submitted to a new worker."""
        job = (
            super()._fit_job()
            if self._row_fit is None
            else _FitJob(self._fit_config_revision, None, request=self._row_fit.request)
        )
        return dataclasses.replace(
            job,
            target_index=int(self._current_idx),
            fit_range=self._current_fit_range(),
        )

    def _fit_result_for_job(self, result_ds: xr.Dataset, job: _FitJob) -> xr.Dataset:
        """Attach the submitted Fit2D range after xarray-lmfit completes."""
        if job.fit_range is None:  # pragma: no cover - Fit2D always records a range.
            raise RuntimeError("Fit2D job does not contain a fit range.")
        result_ds = super()._fit_result_for_job(result_ds, job)
        if job.fit_range == self._data_fit_range(self._data_full):
            return result_ds
        return self._fit_result_with_explicit_range(result_ds, job.fit_range)

    def _fit_job_is_current(self, job: _FitJob) -> bool:
        """Reject an outcome if its configuration or target slice changed."""
        return (
            super()._fit_job_is_current(job) and job.target_index == self._current_idx
        )

    def _fit_step_paint_widgets(self) -> tuple[QtWidgets.QWidget, ...]:
        widgets = list(super()._fit_step_paint_widgets())
        for widget in (
            self.param_plot_widget.viewport(),
            self.y_index_spin,
            self.y_value_spin,
            self.fit_down_button,
            self.fit_up_button,
        ):
            if (
                isinstance(widget, QtWidgets.QWidget)
                and erlab.interactive.utils.qt_is_valid(widget)
                and not any(widget is existing for existing in widgets)
            ):
                widgets.append(widget)
        return tuple(widgets)

    def _fit_cancelled(self) -> None:
        if self._fit_2d_total > 0 or self._fit_2d_indices:
            self._finish_fit_2d_sequence()
        else:
            super()._fit_cancelled()

    def _run_fit_2d(self, direction: typing.Literal["down", "up"]) -> None:
        if self._fit_running():
            self._show_warning("Fit running", "A fit is already running.")
            return

        start_idx = int(self._current_idx)
        if direction == "up":
            end_idx = self.y_max_spin.value()
        else:
            end_idx = self.y_min_spin.value()
        self._fit_2d_initial_range = (
            self.y_min_spin.value(),
            self.y_max_spin.value(),
        )

        indices = (
            range(start_idx, end_idx - 1, -1)
            if end_idx < start_idx
            else range(start_idx, end_idx + 1, 1)
        )
        if self._managed_calculation is not None:
            self._row_fit = _RowFit(
                self._result_ds_full.copy(),
                self._params_full.copy(),
                self._params_from_coord_full.copy(),
                self._figure_fit_restored_indices.copy(),
                self._saved_tool_status(),
                self._fit_is_current,
                self._serialized_fit_result_blob,
                self._calculation_request(),
            )
        self._fit_2d_indices = list(indices)
        self._fit_2d_total = len(self._fit_2d_indices)
        self._fit_2d_direction = direction
        self._fit_2d_start_idx = start_idx
        self._fit_2d_last_live_refresh = time.monotonic()
        self._fit_2d_live_refresh_pending = False
        self._fit_2d_param_plot_refresh_pending = False
        self._fit_2d_last_completed_idx = None
        self._fit_2d_revision = self._fit_config_revision
        self._fit_sequence_generation += 1
        generation = self._fit_sequence_generation
        self._fit_2d_generation = generation
        self._begin_fit_2d_sequence_history()
        if self._fit_2d_indices:
            self._start_next_fit_2d(generation)

    def _prepare_fit_2d_sequence_index(self, idx: int) -> None:
        self._current_idx = int(idx)
        self._refresh_contents_from_index(update_widgets=False)
        if idx != self._fit_2d_start_idx:
            direction = self._fit_2d_direction or "up"
            self._fill_params_from(
                idx - 1 if direction == "up" else idx + 1,
                update_widgets=False,
            )

    def _store_fit_2d_sequence_result(
        self, idx: int, result_ds: xr.Dataset, t0: float
    ) -> lmfit.model.ModelResult:
        self._last_result_ds = result_ds.copy()
        self._figure_fit_restored_indices.discard(idx)
        result = self._last_result_ds.modelfit_results.compute().item()
        self._replace_current_params(result.params.copy())
        self._capture_figure_fit_metadata(self._last_result_ds)
        previous = self._params_full[idx]
        full_expressions_changed = (
            () if previous is None else self._live_parameter_expressions(previous)
        ) != self._live_parameter_expressions(self._params)
        self._plot_rows[idx] = self._last_result_ds
        self._params_full[idx] = self._params.copy()
        self._invalidate_fit_result_payload()
        if full_expressions_changed:
            self._refresh_fit_code_entries()
        self._fit_is_current = True
        self._fit_2d_last_completed_idx = idx
        self._fit_2d_last_completed_elapsed = time.perf_counter() - t0
        self._fit_2d_live_refresh_pending = True
        self._fit_2d_param_plot_refresh_pending = True
        if self._row_fit is None:
            self.sigFitFinished.emit(self._params.copy())
        return result

    def _start_next_fit_2d(self, generation: int) -> None:
        if generation != self._fit_2d_generation:
            return
        if self._fit_2d_revision != self._fit_config_revision or (
            self._row_fit is not None
            and not self._request_current(self._row_fit.request)
        ):
            self._finish_fit_2d_sequence()
            return
        if self._fit_cancel_requested:
            self._finish_fit_2d_sequence()
            return
        if not self._fit_2d_indices:
            self._finish_fit_2d_sequence(completed=True)
            return
        if self._fit_2d_initial_range is not None:
            current_range = (
                self.y_min_spin.value(),
                self.y_max_spin.value(),
            )
            if (
                current_range[0] < self._fit_2d_initial_range[0]
                or current_range[1] > self._fit_2d_initial_range[1]
            ):
                self._finish_fit_2d_sequence()
                return

        idx = self._fit_2d_indices.pop(0)
        if idx < self.y_min_spin.value() or idx > self.y_max_spin.value():
            self._finish_fit_2d_sequence()
            return
        self._prepare_fit_2d_sequence_index(idx)

        step = self._fit_2d_total - len(self._fit_2d_indices)

        def _on_success(result_ds: xr.Dataset) -> None:
            if self._fit_start_time is None:
                return
            result = self._store_fit_2d_sequence_result(
                idx, result_ds, self._fit_start_time
            )
            max_nfev = self.nfev_spin.value()
            if max_nfev > 0 and result.nfev >= max_nfev:
                self._show_warning(
                    "Fit Stopped",
                    f"Fit stopped at index {idx} because the maximum number of "
                    "function evaluations was reached.",
                )
                self._finish_fit_2d_sequence()
                return
            self._defer_next_fit_step(
                functools.partial(self._start_next_fit_2d, generation)
            )

        def _on_timeout() -> None:
            if self._fit_start_time is None:
                return
            self._fit_timed_out(self._fit_start_time)
            self._finish_fit_2d_sequence()

        def _on_error(message) -> None:
            self._fit_errored(message)
            self._finish_fit_2d_sequence()

        try:
            fit_data = self._fit_data()
            weights = self._fit_weights()
        except Exception:
            self._fit_start_errored(multi=True)
            self._finish_fit_2d_sequence()
            return

        if weights is None:
            started = self._start_fit_worker(
                fit_data,
                self._params,
                multi=True,
                step=step,
                total=self._fit_2d_total,
                on_success=_on_success,
                on_timeout=_on_timeout,
                on_error=_on_error,
            )
        else:
            started = self._start_fit_worker(
                fit_data,
                self._params,
                weights=weights,
                multi=True,
                step=step,
                total=self._fit_2d_total,
                on_success=_on_success,
                on_timeout=_on_timeout,
                on_error=_on_error,
            )
        if not started:
            self._finish_fit_2d_sequence()

    def _finish_fit_2d_sequence(self, *, completed: bool = False) -> None:
        batch, self._row_fit = self._row_fit, None
        accepted = self._result_ds_full
        final_idx = self._fit_2d_last_completed_idx
        start = self._fit_2d_start_idx

        def restore(previous: _RowFit) -> None:
            self._result_ds_full = accepted
            self._params_full = previous.params
            self._params_from_coord_full = previous.coords
            self._figure_fit_restored_indices = previous.restored
            self._serialized_fit_result_blob = previous.blob
            self._refresh_fit_code_entries()
            if start is not None:
                self._sync_fit_2d_sequence_view(
                    start, mark_fit_stale=not previous.current
                )
            self._flush_fit_2d_sequence_param_plot(force=True, notify=False)

        try:
            if batch is not None and not completed:
                restore(batch)
                return
            if batch is not None:
                self._result_ds_full = batch.rows
            if final_idx is None and self._data_full.sizes[self._y_dim_name] > 0:
                final_idx = self._current_idx
            with (
                QtCore.QSignalBlocker(self)
                if batch is not None
                else contextlib.nullcontext()
            ):
                if final_idx is not None:
                    self._sync_fit_2d_sequence_view(
                        final_idx,
                        mark_fit_stale=self._result_ds_full[final_idx] is None,
                    )
                if self._serialized_fit_result_blob is None:
                    self._cache_fit_result_payload()
                self._flush_fit_2d_sequence_param_plot(force=True, notify=False)
            self._fit_2d_total = 0
            self._notify_data_changed(request=None if batch is None else batch.request)
            if batch is not None:
                self.sigFitFinished.emit(self._params.copy())
        except Exception:
            if batch is not None:
                restore(batch)
            self._fit_errored(
                erlab.interactive.utils._format_traceback(traceback.format_exc())
            )
        finally:
            if batch is not None:
                self._abort_calculation(batch.request)
            self._fit_running_multi = False
            self._fit_2d_indices = []
            self._fit_2d_total = 0
            self._fit_2d_direction = None
            self._fit_2d_initial_range = None
            self._fit_2d_last_completed_idx = None
            self._fit_2d_last_completed_elapsed = None
            self._fit_2d_revision = None
            self._fit_2d_generation = None
            self._fit_2d_live_refresh_pending = False
            self._set_fit_running(False, multi=True)
            self._update_full_fit_saveable()
            self._finish_fit_2d_sequence_history()

    def _y_values(self) -> np.ndarray:
        if self._y_values_cache is not None:
            return self._y_values_cache
        if self._y_dim_name in self._data_full.coords:
            coords = self._data_full.coords[self._y_dim_name]
            self._y_values_cache = np.asarray(coords.values)
        else:
            self._y_values_cache = np.arange(
                self._data_full.sizes[self._y_dim_name], dtype=float
            )
        return self._y_values_cache

    def _refresh_main_image(self) -> None:
        self.image.setDataArray(self._data_full)

    def _mark_fit_stale(self, *, emit_info: bool = True) -> None:
        super()._mark_fit_stale(emit_info=emit_info)
        self.save_full_button.setDisabled(True)
        self.copy_full_button.setDisabled(True)

    def _mark_fit_fresh(self, *, emit_info: bool = True) -> None:
        super()._mark_fit_fresh(emit_info=emit_info)
        self._update_full_fit_saveable()

    def _validate_initial_params_coordinates(self, data: xr.DataArray) -> None:
        template = self._initial_params_template
        if template is None or not self._initial_params_from_coord_template:
            return
        if set(data.dims) == set(self._data_full.dims):
            data = data.transpose(*self._data_full.dims)
        setup = self._fit_setup().model_copy(
            update={
                "params": self._serialize_params(template),
                "params_from_coord": self._initial_params_from_coord_template,
            }
        )
        reason = self._fit_setup_import_error(setup, data=data)
        if reason is not None:
            raise ValueError(reason)

    def validate_update_inputs(
        self, inputs: Mapping[str, xr.DataArray]
    ) -> Mapping[str, xr.DataArray]:
        data = erlab.interactive.utils.parse_data(inputs["data"])
        if data.ndim != 2:
            raise ValueError("`data` must be a 2D DataArray")
        self._validate_initial_params_coordinates(data)
        return self._validate_weighting(data, inputs)

    def _bind_calculation_inputs(self, inputs: Mapping[str, xr.DataArray]) -> None:
        if self._fit_running() or self._fit_running_multi:
            raise ValueError("Cannot register the tool while a fit is running")
        self._data_full = inputs["data"]
        if "weights" in inputs:
            self._direct_weights_full = inputs["weights"]
            self._uncertainty_full = _uncertainty_from_weights(
                self._direct_weights_full
            )
        elif "uncertainty" in inputs:
            self._uncertainty_full = inputs["uncertainty"]
        self._load_row_inputs()

    def _update_inputs(self, inputs: Mapping[str, xr.DataArray]) -> bool:
        self._validate_initial_params_coordinates(inputs["data"])
        had_fit = any(ds is not None for ds in self._result_ds_full)
        status = self._saved_tool_status()
        old_geom = self.saveGeometry()
        data = self._data_with_saved_dims(inputs["data"], status.state2d)
        direct_weights = (
            None
            if "uncertainty" in inputs
            else inputs.get("weights", self._direct_weights_full)
        )
        params = self._params

        def install(
            scan: xr.DataArray,
            uncertainty: xr.DataArray | None,
            weights: xr.DataArray | None,
        ) -> None:
            self._rebuild_ui_for_full_data(
                scan, params.copy(), uncertainty=uncertainty, direct_weights=weights
            )
            with self._history_suppressed():
                self.tool_status = status
            self._refresh_main_image()
            self._write_history = True
            self._reset_history_stack()
            self.restoreGeometry(old_geom)

        if self._source_refreshing:
            prior = self._data_full, self._uncertainty_full, self._direct_weights_full
            rows = self._result_ds_full
            if had_fit and self._serialized_fit_result_blob is None:
                self._cache_fit_result_payload()
            blob, fresh = self._serialized_fit_result_blob, self._fit_is_current

            def restore() -> None:
                install(*prior)
                self._result_ds_full = rows
                self._serialized_fit_result_blob = blob
                self._refresh_contents_from_index(mark_fit_stale=not fresh)
                self._update_param_plot_options()
                self._update_param_plot()

            self._retain_before_input_change(status, restore, current=fresh)
        install(data, inputs.get("uncertainty", self._uncertainty_full), direct_weights)
        self._refresh_contents_from_index()
        self._update_param_plot()
        self._mark_fit_stale()
        self._notify_data_changed()

        if had_fit and self._can_recalculate():
            if not self._run_fit():
                return not self._source_refreshing
            if self._source_refreshing:
                self._defer_source_refresh()
            return False
        return True

    def _update_full_fit_saveable(self) -> None:
        y_slice = self._y_range_slice()
        datasets = self._result_ds_full[y_slice]
        can_save = self._fit_is_current and all(ds is not None for ds in datasets)
        if can_save:
            results = [
                self._extract_fit_result(ds) for ds in datasets if ds is not None
            ]
            can_save = self._models_match(
                self._model, (result.model for result in results)
            ) and all(
                params is not None
                and {state[0]: state[1:7] for state in self._serialize_params(params)}
                == {
                    state[0]: state[1:7]
                    for state in self._serialize_params(result.params)
                }
                for params, result in zip(
                    self._params_full[y_slice], results, strict=True
                )
            )
        self.save_full_button.setEnabled(can_save)
        self.copy_full_button.setEnabled(can_save)

    def _direct_weights_for_full_fit_results(
        self, fit_ranges: list[tuple[float, float]]
    ) -> xr.DataArray | None:
        """Return direct weights in the form used by the selected full fit."""
        if self._direct_weights_full is None:
            return None

        weights = self._direct_weights_full
        y_slice = self._y_range_slice()
        if self._y_dim_name in weights.dims:
            weights = weights.isel({self._y_dim_name: y_slice})

        common_fit_range = self._common_fit_range(fit_ranges)
        if (
            self._coord_name in weights.dims
            and common_fit_range is not None
            and not self._fit_range_is_full(common_fit_range)
        ):
            weights = weights.sel(
                {self._coord_name: self._fit_range_slice(common_fit_range)}
            )

        if self.normalize_check.isChecked():
            normalization_factors: list[float] = []
            selected_indices = range(
                *y_slice.indices(self._data_full.sizes[self._y_dim_name])
            )
            for index, fit_range in zip(selected_indices, fit_ranges, strict=True):
                fit_data = self._data_full.isel({self._y_dim_name: index})
                if not self._fit_range_is_full(fit_range):
                    fit_data = fit_data.sel(
                        {self._coord_name: self._fit_range_slice(fit_range)}
                    )
                mean_value = float(np.nanmean(fit_data.values))
                normalization_factors.append(
                    abs(mean_value)
                    if np.isfinite(mean_value) and not np.isclose(mean_value, 0.0)
                    else 1.0
                )

            factor_coords: dict[Hashable, typing.Any] = {}
            if self._y_dim_name in self._data_full.coords:
                factor_coords[self._y_dim_name] = self._data_full.coords[
                    self._y_dim_name
                ].isel({self._y_dim_name: y_slice})
            weights = weights * xr.DataArray(
                normalization_factors,
                dims=(self._y_dim_name,),
                coords=factor_coords,
            )

        return weights.rename("modelfit_weights")

    @QtCore.Slot()
    def _save_fit_full(self) -> None:
        self._flush_restore_work()
        self._sync_active_multi_fit_result_state()
        results = []
        for i, ds in enumerate(self._result_ds_full[self._y_range_slice()]):
            if ds is None:
                real_index = i + self.y_min_spin.value()
                self._show_warning(
                    "Missing Fit",
                    f"No fit result for index {real_index}. Please fit all indices "
                    "in the range before saving the full fit.",
                )
                return
            results.append(ds)
        fit_ranges = [self._fit_result_range(result) for result in results]
        with erlab.interactive.utils.wait_dialog(self, "Combining fit results..."):
            full_ds = self._concat_fit_results(
                results, dim=self._y_dim_name, fit_ranges=fit_ranges
            )
            direct_weights = self._direct_weights_for_full_fit_results(fit_ranges)
            if direct_weights is not None:
                full_ds["modelfit_weights"] = direct_weights
        erlab.interactive.utils.save_fit_ui(full_ds, parent=self)

    def _full_fit_parameter_specs(
        self,
        model: lmfit.Model,
        *,
        warn: bool,
        initial: list[lmfit.Parameters] | None = None,
    ) -> dict[str, _ModelFitParameterSpec] | None:
        """Collect one consistent parameter mapping across the selected fit range."""

        def _warn_user(title: str, text: str) -> None:
            if warn:
                self._show_warning(title, text)

        if not self._models_match(
            model,
            (
                self._extract_fit_result(result).model
                for result in self._result_ds_full[self._y_range_slice()]
                if result is not None
            ),
        ):
            _warn_user(
                "Inconsistent Models",
                "Stored fits use different model definitions. Refit the selected "
                "slices with the current model before generating combined fit code.",
            )
            return None

        param_names: list[str] = []
        param_names_all: list[str] = []
        params_expr: dict[str, str] = {}
        template = self._params if initial is None else initial[0]
        for k, param in template.items():
            if param.expr is not None:
                if self._param_expr_is_from_hint(str(param.name), model):
                    continue
                params_expr[k] = param.expr
            else:
                param_names.append(k)
            param_names_all.append(k)

        params_value: dict[str, list[float]] = {name: [] for name in param_names}
        params_min: dict[str, list[float]] = {name: [] for name in param_names}
        params_max: dict[str, list[float]] = {name: [] for name in param_names}
        params_vary: dict[str, bool] = {}

        y_range_slice = self._y_range_slice()

        for i, (params, ds) in enumerate(
            zip(
                self._params_full[y_range_slice] if initial is None else initial,
                self._result_ds_full[y_range_slice],
                strict=True,
            )
        ):
            real_index = i + self.y_min_spin.value()
            if ds is None or params is None:
                _warn_user(
                    "Missing Fit",
                    f"No fit result for index {real_index}. Please fit all indices "
                    "in the range before saving the full fit.",
                )
                return None
            for expr_param in params_expr:
                if expr_param in params:
                    this_expr = params[expr_param].expr
                    if this_expr != params_expr[expr_param]:
                        _warn_user(
                            "Inconsistent Parameters",
                            f"Parameter {expr_param!r} has differing expressions "
                            "between fits. Cannot generate combined fit code.",
                        )
                        return None
                    continue
                _warn_user(
                    "Inconsistent Parameters",
                    f"Parameter {expr_param!r} not found in fit at index "
                    f"{real_index}. Cannot generate combined fit code.",
                )
                return None

            valid_params = [k for k in params if params[k].expr is None]
            if valid_params != param_names:
                _warn_user(
                    "Inconsistent Parameters",
                    "Parameter names or counts differ between fits. "
                    "Cannot generate combined fit code.",
                )
                return None
            for name in param_names:
                param = params[name]
                params_value[name].append(self._parameter_value(param))
                params_min[name].append(param.min if param.min is not None else -np.inf)
                params_max[name].append(param.max if param.max is not None else np.inf)
                if name not in params_vary:
                    params_vary[name] = param.vary
                else:
                    if params_vary[name] != param.vary:
                        _warn_user(
                            "Inconsistent Parameters",
                            "Parameter vary flags differ between fits. "
                            "Cannot generate combined fit code.",
                        )
                        return None

        parameter_specs: dict[str, _ModelFitParameterSpec] = {}
        for name in param_names_all:
            if name in params_expr:
                parameter_specs[name] = _ModelFitParameterSpec(expr=params_expr[name])
                continue
            values = params_value[name]
            mins = params_min[name]
            maxs = params_max[name]
            vary: bool = params_vary[name]

            # Even small differences can affect a propagated initial value.
            single_value = all(value == values[0] for value in values)
            single_min = all(value == mins[0] for value in mins)
            single_max = all(value == maxs[0] for value in maxs)

            minimum: float | tuple[float, ...] | None
            maximum: float | tuple[float, ...] | None
            if single_min:
                minimum = mins[0] if np.isfinite(mins[0]) else None
            else:
                minimum = tuple(mins)
            if single_max:
                maximum = maxs[0] if np.isfinite(maxs[0]) else None
            else:
                maximum = tuple(maxs)
            parameter_specs[name] = _ModelFitParameterSpec(
                value=values[0] if single_value else tuple(values),
                minimum=minimum,
                maximum=maximum,
                vary=vary,
            )
        return parameter_specs

    @classmethod
    def _models_match(
        cls, model: lmfit.Model, candidates: Iterable[lmfit.Model | None]
    ) -> bool:
        """Check fit definitions, including functions, options, and expressions."""
        checked = {model}
        model_state: dict[str, typing.Any] | None = None
        with _patch_encode4js():
            for candidate in candidates:
                if candidate in checked:
                    continue
                if candidate is None:
                    return False
                if model_state is None:
                    model_state = cls._model_definition(model)
                if not cls._model_state_equal(
                    model_state, cls._model_definition(candidate), {}
                ):
                    return False
                checked.add(candidate)
        return True

    @classmethod
    def _model_definition(cls, model: lmfit.Model) -> dict[str, typing.Any]:
        """Describe a model without serializing its callable definition."""
        if isinstance(model, lmfit.model.CompositeModel):
            # lmfit persists the operands and operator. Composite-level hints
            # are not restored; per-slice Parameters retain their constraints.
            return {
                "left": cls._model_definition(model.left),
                "right": cls._model_definition(model.right),
                "op": model.op,
            }
        state, _, _ = model._get_state()
        func = model.func
        if isinstance(func, erlab.analysis.fit.functions.dynamic.DynamicFunction):
            state["funcdef"] = {
                "class": type(func),
                "state": {
                    name: value
                    for name, value in vars(func).items()
                    if not isinstance(
                        getattr(type(func), name, None), functools.cached_property
                    )
                },
            }
        return state

    @staticmethod
    def _model_function_state(func: types.FunctionType) -> tuple[typing.Any, ...]:
        """Keep values read by a function, including globals in nested code."""
        names: set[str] = set()
        codes = [func.__code__]
        while codes:
            code = codes.pop()
            names.update(
                instruction.argval
                for instruction in dis.get_instructions(code)
                if instruction.opname in {"LOAD_GLOBAL", "LOAD_NAME"}
            )
            codes.extend(
                const for const in code.co_consts if isinstance(const, types.CodeType)
            )
        builtin_namespace: dict[str, typing.Any] = typing.cast(
            "typing.Any", func
        ).__builtins__
        namespace = {
            name: func.__globals__[name]
            if name in func.__globals__
            else builtin_namespace[name]
            for name in names
            if name in func.__globals__ or name in builtin_namespace
        }
        closure = {}
        for name, cell in zip(
            func.__code__.co_freevars, func.__closure__ or (), strict=True
        ):
            with contextlib.suppress(ValueError):  # An empty cell has no bound value.
                closure[name] = cell.cell_contents
        return func.__defaults__, func.__kwdefaults__, closure, namespace, vars(func)

    @classmethod
    def _model_state_equal(
        cls,
        left: typing.Any,
        right: typing.Any,
        seen: dict[tuple[int, int], tuple[typing.Any, typing.Any]],
    ) -> bool:
        """Compare model state without pickle identity for Python functions."""
        if left is right:
            return True
        same_type = type(left) is type(right)
        pair = (id(left), id(right))
        if pair in seen:
            return True
        # Keep temporary function-state objects alive to prevent ID reuse.
        seen[pair] = (left, right)
        if same_type and isinstance(left, types.FunctionType):
            # Code equality survives dill round trips. Pickle bytes do not: memo
            # references and globals dictionaries can change during restoration.
            return left.__code__ == right.__code__ and cls._model_state_equal(
                cls._model_function_state(left), cls._model_function_state(right), seen
            )
        if same_type and isinstance(left, types.MethodType):
            return cls._model_state_equal(
                (left.__func__, left.__self__),
                (right.__func__, right.__self__),
                seen,
            )
        if same_type and type(left) is functools.partial:
            return cls._model_state_equal(
                (left.func, left.args, left.keywords, vars(left)),
                (right.func, right.args, right.keywords, vars(right)),
                seen,
            )
        if same_type and type(left) in {staticmethod, classmethod}:
            return cls._model_state_equal(left.__func__, right.__func__, seen)
        if same_type and type(left) is property:
            return cls._model_state_equal(
                (left.fget, left.fset, left.fdel),
                (right.fget, right.fset, right.fdel),
                seen,
            )
        if same_type and type(left) is dict:
            return left.keys() == right.keys() and all(
                cls._model_state_equal(value, right[key], seen)
                for key, value in left.items()
            )
        if same_type and type(left) in {list, tuple}:
            return len(left) == len(right) and all(
                cls._model_state_equal(a, b, seen)
                for a, b in zip(left, right, strict=True)
            )
        if same_type and type(left) in {set, frozenset}:
            remaining = list(right)
            for value in left:
                for index, candidate in enumerate(remaining):
                    candidate_seen = seen.copy()
                    if cls._model_state_equal(value, candidate, candidate_seen):
                        seen.update(candidate_seen)
                        remaining.pop(index)
                        break
                else:
                    return False
            return not remaining
        if type(left) is np.ndarray and type(right) is np.ndarray:
            if left.dtype != right.dtype or left.shape != right.shape:
                return False
            if left.dtype.names is not None:
                return all(
                    cls._model_state_equal(left[name], right[name], seen)
                    for name in left.dtype.names
                )
            if left.dtype.hasobject:
                return cls._model_state_equal(left.tolist(), right.tolist(), seen)
            if left.dtype.kind == "c":
                return cls._model_state_equal(left.real, right.real, seen) and (
                    cls._model_state_equal(left.imag, right.imag, seen)
                )
            return bool(
                np.array_equal(left, right, equal_nan=left.dtype.kind in "fmM")
                and (
                    left.dtype.kind != "f"
                    or np.array_equal(
                        np.signbit(left[left == 0]), np.signbit(right[right == 0])
                    )
                )
            )
        if same_type and type(left) in {bytes, bytearray}:
            return left == right
        if isinstance(left, type) and isinstance(right, type):
            # dill can reconstruct locally defined classes. Compare their
            # definitions as well as instance state, including __call__ methods.
            return (
                left.__module__ == right.__module__
                and left.__qualname__ == right.__qualname__
                and cls._model_state_equal(type(left), type(right), seen)
                and cls._model_state_equal(left.__bases__, right.__bases__, seen)
                and cls._model_state_equal(
                    {
                        key: value
                        for key, value in vars(left).items()
                        if key not in {"__slotnames__", "__firstlineno__"}
                        and not (
                            key in {"__dict__", "__weakref__"}
                            and isinstance(value, types.GetSetDescriptorType)
                        )
                    },
                    {
                        key: value
                        for key, value in vars(right).items()
                        if key not in {"__slotnames__", "__firstlineno__"}
                        and not (
                            key in {"__dict__", "__weakref__"}
                            and isinstance(value, types.GetSetDescriptorType)
                        )
                    },
                    seen,
                )
            )
        if (
            not callable(left)
            and not callable(right)
            and not isinstance(left, (dict, list, tuple, np.ndarray))
            and not isinstance(right, (dict, list, tuple, np.ndarray))
        ):
            try:
                return json.dumps(
                    lmfit.jsonutils.encode4js(left), sort_keys=True
                ) == json.dumps(lmfit.jsonutils.encode4js(right), sort_keys=True)
            except (TypeError, ValueError):
                pass
        # An opaque object has identity but no state that establishes equivalence.
        if type(left) is object or type(right) is object:
            return False
        try:
            left_state = cls._model_object_state(left)
            right_state = cls._model_object_state(right)
        except (AttributeError, TypeError, ValueError):
            # Unsupported state cannot establish equivalence for combined code.
            return False
        return cls._model_state_equal(left_state, right_state, seen)

    @staticmethod
    def _model_object_state(value: typing.Any) -> tuple[typing.Any, ...]:
        """Read pickle reconstruction state without executing its constructor."""
        reduced = value.__reduce_ex__(4)
        if isinstance(reduced, str):
            return type(value), value.__module__, reduced
        fields = list(reduced)
        # Reducers can provide iterators for sequence and mapping contents.
        # Materialize those contents once, while retaining cyclic references.
        if len(fields) > 3 and fields[3] is not None:
            fields[3] = list(fields[3])
        if len(fields) > 4 and fields[4] is not None:
            fields[4] = dict(fields[4])
        return type(value), tuple(fields)

    def _build_full_copy_prelude(
        self, *, warn: bool = True, input_name: str | None = None
    ) -> str:
        data_name, model_name, lines = self._make_model_code(
            input_name or self._data_name_full
        )
        parameters = self._full_fit_parameter_specs(self._model, warn=warn)
        if parameters is None:
            return ""

        isel_kw = erlab.interactive.utils.format_kwargs(
            {self._y_dim_name: self._y_range_slice()}
        )
        input_data_name = data_name
        data_name = self._full_copy_fit_data_name(
            input_data_name,
            isel_kw=isel_kw,
            lines=lines,
        )
        self._full_copy_fit_weights_name(
            input_data_name,
            model_name,
            isel_kw=isel_kw,
            lines=lines,
        )
        parameters_code = _model_fit_parameters_code(
            parameters,
            input_name=data_name,
            broadcast_dim=self._y_dim_name,
        )
        lines.append(f"params = {parameters_code}")
        return "\n".join(lines)

    def _full_copy_fit_data_name(
        self,
        data_name: str,
        *,
        isel_kw: str | None = None,
        lines: list[str] | None = None,
        normalize: bool | None = None,
    ) -> str:
        if isel_kw is None:
            isel_kw = erlab.interactive.utils.format_kwargs(
                {self._y_dim_name: self._y_range_slice()}
            )

        fit_ranges = self._selected_fit_ranges()
        common_fit_range = (
            self._common_fit_range(fit_ranges) if fit_ranges is not None else None
        )

        if fit_ranges is not None and common_fit_range is None:
            crop_name = f"{data_name}_crop"
            range_name = f"{data_name}_fit_range"
            fit_name = f"{data_name}_fit"
            bound_dim = "bound"
            if bound_dim in self._data_full.dims:
                bound_dim = "fit_range_bound"
                suffix = 2
                while bound_dim in self._data_full.dims:
                    bound_dim = f"fit_range_bound_{suffix}"
                    suffix += 1
            if lines is not None:
                lines.append(f"{crop_name} = {data_name}.isel({isel_kw})")
                lines.extend((f"{range_name} = xr.DataArray(", "    ["))
                for fit_min, fit_max in fit_ranges:
                    lines.append(f"        [{fit_min!r}, {fit_max!r}],")
                lines.extend(
                    (
                        "    ],",
                        "    coords={",
                        f"        {self._y_dim_name!r}: "
                        f"{crop_name}[{self._y_dim_name!r}],",
                        f'        {bound_dim!r}: ["min", "max"],',
                        "    },",
                        f"    dims=({self._y_dim_name!r}, {bound_dim!r}),",
                        ")",
                        f"{fit_name} = {crop_name}.where(",
                        f"    ({crop_name}[{self._coord_name!r}] >= "
                        f'{range_name}.sel({bound_dim}="min"))',
                        f"    & ({crop_name}[{self._coord_name!r}] <= "
                        f'{range_name}.sel({bound_dim}="max"))',
                        ")",
                    )
                )
            data_name = fit_name
        else:
            if common_fit_range is None:
                fit_domain = self._fit_domain()
                common_fit_range = (
                    self._data_fit_range(self._data_full)
                    if fit_domain is None
                    else self._canonical_fit_range(fit_domain)
                )

            if self._fit_range_is_full(common_fit_range):
                if lines is not None:
                    lines.append(f"{data_name}_crop = {data_name}.isel({isel_kw})")
            else:
                fit_slice = self._fit_range_slice(common_fit_range)
                sel_kw = erlab.interactive.utils.format_kwargs(
                    {self._coord_name: fit_slice}
                )
                if lines is not None:
                    lines.append(
                        f"{data_name}_crop = {data_name}.sel({sel_kw}).isel({isel_kw})"
                    )
            data_name = f"{data_name}_crop"

        if normalize is None:
            normalize = self.normalize_check.isChecked()
        if normalize:
            if lines is not None:
                mean_name = f"{data_name}_mean"
                factor_name = f"{data_name}_norm_factor"
                lines.extend(
                    (
                        "import numpy as np",
                        f'{mean_name} = {data_name}.mean("{self._coord_name}")',
                        f"{factor_name} = {mean_name}.where(",
                        f"    np.isfinite({mean_name}) "
                        f"& ~np.isclose({mean_name}, 0.0), 1.0",
                        ")",
                        f"{data_name}_norm = {data_name} / {factor_name}",
                    )
                )
            data_name = f"{data_name}_norm"

        return data_name

    def _full_copy_fit_uncertainty_name(
        self,
        data_name: str,
        model_name: str,
        *,
        isel_kw: str | None = None,
        lines: list[str] | None = None,
    ) -> str | None:
        if self._uncertainty_full is None or self._direct_weights_full is not None:
            return None
        uncertainty_name = self._copy_weighting_name(data_name, model_name)
        if lines is not None:
            lines.append(
                f"{uncertainty_name} = "
                f"({self._weighting_input_name}).broadcast_like({data_name})"
            )
        uncertainty_name = self._full_copy_fit_data_name(
            uncertainty_name,
            isel_kw=isel_kw,
            lines=lines,
            normalize=False,
        )
        if self.normalize_check.isChecked():
            raw_data_name = self._full_copy_fit_data_name(
                data_name,
                isel_kw=isel_kw,
                normalize=False,
            )
            if lines is not None:
                lines.append(
                    f"{uncertainty_name}_norm = {uncertainty_name} / "
                    f"abs({raw_data_name}_norm_factor)"
                )
            uncertainty_name = f"{uncertainty_name}_norm"
        return uncertainty_name

    def _full_copy_fit_direct_weights_name(
        self,
        data_name: str,
        model_name: str,
        *,
        isel_kw: str | None = None,
        lines: list[str] | None = None,
    ) -> str | None:
        if self._direct_weights_full is None:
            return None
        weights_name = self._copy_weighting_name(data_name, model_name)
        if lines is not None:
            lines.append(f"{weights_name} = {self._weighting_input_name}")

        fit_ranges = self._selected_fit_ranges()
        common_fit_range = (
            self._common_fit_range(fit_ranges) if fit_ranges is not None else None
        )
        if fit_ranges is None:
            fit_domain = self._fit_domain()
            common_fit_range = (
                self._data_fit_range(self._data_full)
                if fit_domain is None
                else self._canonical_fit_range(fit_domain)
            )

        if (
            self._coord_name in self._direct_weights_full.dims
            and common_fit_range is not None
            and not self._fit_range_is_full(common_fit_range)
        ):
            fit_slice = self._fit_range_slice(common_fit_range)
            sel_kw = erlab.interactive.utils.format_kwargs(
                {self._coord_name: fit_slice}
            )
            if lines is not None:
                lines.append(f"{weights_name}_crop = {weights_name}.sel({sel_kw})")
            weights_name = f"{weights_name}_crop"

        if self._y_dim_name in self._direct_weights_full.dims:
            if isel_kw is None:
                isel_kw = erlab.interactive.utils.format_kwargs(
                    {self._y_dim_name: self._y_range_slice()}
                )
            if lines is not None:
                lines.append(f"{weights_name}_slices = {weights_name}.isel({isel_kw})")
            weights_name = f"{weights_name}_slices"

        if self.normalize_check.isChecked():
            raw_data_name = self._full_copy_fit_data_name(
                data_name,
                isel_kw=isel_kw,
                normalize=False,
            )
            if lines is not None:
                lines.append(
                    f"{weights_name}_norm = {weights_name} * "
                    f"abs({raw_data_name}_norm_factor)"
                )
            weights_name = f"{weights_name}_norm"
        return weights_name

    def _full_copy_fit_weights_name(
        self,
        data_name: str,
        model_name: str,
        *,
        isel_kw: str | None = None,
        lines: list[str] | None = None,
    ) -> str | None:
        direct_weights_name = self._full_copy_fit_direct_weights_name(
            data_name,
            model_name,
            isel_kw=isel_kw,
            lines=lines,
        )
        if direct_weights_name is not None:
            return direct_weights_name
        uncertainty_name = self._full_copy_fit_uncertainty_name(
            data_name,
            model_name,
            isel_kw=isel_kw,
            lines=lines,
        )
        return None if uncertainty_name is None else f"1 / {uncertainty_name}"

    def _recorded_common_fit_range(self) -> tuple[float, float] | None:
        fit_ranges = self._selected_fit_ranges()
        if fit_ranges is None:
            return self._current_fit_range()
        return self._common_fit_range(fit_ranges)

    def _full_fit_expression(
        self,
        *,
        primary_input: str | None = None,
        data: xr.DataArray | None = None,
    ) -> str:
        data_name, model_name, _ = self._make_model_code(
            primary_input or self._data_name_full
        )
        input_data_name = data_name
        data_name = self._full_copy_fit_data_name(input_data_name)
        weights_name = self._full_copy_fit_weights_name(
            input_data_name,
            model_name,
        )
        fit_kwargs: dict[str, typing.Any] = {
            "model": f"|{model_name}|",
            "params": "|params|",
            "method": self.method_combo.currentText(),
            "scale_covar": self.scale_covar_check.isChecked(),
        }
        if self.nfev_spin.value() > 0:
            fit_kwargs["max_nfev"] = self.nfev_spin.value()
        if weights_name is not None:
            fit_kwargs["weights"] = f"|{weights_name}|"
        return erlab.interactive.utils.generate_code(
            self._data_full.xlm.modelfit,
            args=[self._coord_name],
            kwargs=fit_kwargs,
            name="modelfit",
            module=f"{data_name}.xlm",
        )

    def _checked_full_copy_prelude(
        self,
        *,
        primary_input: str | None = None,
        data: xr.DataArray | None = None,
    ) -> str | None:
        prelude = self._build_full_copy_prelude(input_name=primary_input, warn=True)
        return prelude or None

    def _detached_full_copy_prelude(
        self,
        *,
        primary_input: str | None = None,
        data: xr.DataArray | None = None,
    ) -> str | None:
        prelude = self._build_full_copy_prelude(input_name=primary_input, warn=False)
        return prelude or None

    def _figure_fit_provenance(self) -> ToolProvenanceSpec | None:
        from erlab._provenance._operations import ScriptCodeOperation

        selection = erlab.interactive.utils.format_kwargs(
            {self._y_dim_name: self._current_idx}
        )
        primary = f"{self.primary_input or self._data_name_full}.isel({selection})"
        provenance = self._build_script_provenance(
            Fit1DTool.COPY_PROVENANCE,
            data=None,
            primary_input=primary,
        )
        if provenance is None:
            return None
        operation = provenance.operations[-1]
        if not isinstance(operation, ScriptCodeOperation):
            return provenance
        code = typing.cast("str", operation.code)
        if self._uncertainty_full is not None and self._direct_weights_full is None:
            # Broadcast before selecting so scalar and one-dimensional errors work.
            code = code.replace(
                f"({self._weighting_input_name}).broadcast_like(input_data)",
                f"({self._weighting_input_name}).broadcast_like("
                f"{self.primary_input or self._data_name_full}).isel({selection})",
            )
        if (
            self._direct_weights_full is not None
            and self._y_dim_name in self._direct_weights_full.dims
        ):
            code = code.replace(
                f"= {self._weighting_input_name}\n",
                f"= ({self._weighting_input_name}).isel({selection})\n",
            )
        return provenance.model_copy(
            update={
                "steps": (
                    *provenance.steps[:-1],
                    provenance.steps[-1].model_copy(
                        update={
                            "operation": operation.model_copy(update={"code": code})
                        }
                    ),
                )
            }
        )

    def figure_fit_selection(self) -> dict[str, typing.Any]:
        coordinate = self._y_values()[self._current_idx]
        return {
            "dimension": str(self._y_dim_name),
            "index": int(self._current_idx),
            "coordinate": coordinate.item()
            if isinstance(coordinate, np.generic)
            else coordinate,
        }

    def figure_parameter_source_name(self) -> str:
        from erlab.interactive._figurecomposer._model._sources import (
            _source_alias_candidate,
        )

        name = _source_alias_candidate(
            self._data_full.rename(self.primary_input or self._data_name_full)
        )
        return f"{name or 'spectra'}_parameters"

    def has_figure_parameter_source(self) -> bool:
        return (
            not self._fit_running()
            and not self._fit_multi_sequence_active()
            and not self._fit_2d_sequence_active()
            and any(
                self._fit_result_params(result) is not None
                for result in self._result_ds_full[self._y_range_slice()]
            )
        )

    def figure_parameter_source_snapshot(self) -> FigureFitParameterSourceSnapshot:
        from erlab.interactive._figurecomposer._fit_sources import (
            FigureFitParameterSourceSnapshot,
        )

        self._flush_restore_work()
        if not self.has_figure_parameter_source():
            raise ValueError("Completed fits are required to plot fit parameters")
        manager, uid = self._managed_output_imagetool_parent()
        if manager is not None and uid is not None:
            table, spec = manager._operations.preview_snapshot(manager._child_node(uid))
            use_graph = True
        else:
            use_graph = self._uses_parameter_graph()
            preview = typing.cast(
                "erlab.interactive.utils._ToolPreview", self._graph_preview()
            )
            table = preview.data
            spec = (
                self._model_fit_provenance(preview.operations)
                if use_graph and preview.operations
                else None
            )

        # The graph also keeps empty columns for open ImageTools. Offer only
        # parameters that occur in at least one accepted row in this figure.
        table = table.sel({table.dims[-2]: self._param_plot_names()})
        data = erlab.analysis.fit.parameter_dataset(table)
        if use_graph:
            return FigureFitParameterSourceSnapshot(
                data,
                None
                if spec is None
                else erlab.interactive.utils._model_dump_json(spec),
            )

        # Older fits, custom models and direct weights replay a full fit dataset.
        indices = range(len(self._result_ds_full))[self._y_range_slice()]
        provenance = None
        if self._fit_is_current and all(
            (result := self._result_ds_full[index]) is not None
            and (
                params := self._params
                if index == self._current_idx
                else self._params_full[index]
            )
            is not None
            and self._figure_fit_params_match(
                result,
                params,
                check_configuration=True,
                use_restore_configuration=index in self._figure_fit_restored_indices,
            )
            for index in indices
        ):
            spec = self.current_provenance_spec(flush_deferred_restore=False)
            if spec is not None:
                provenance = json.loads(erlab.interactive.utils._model_dump_json(spec))
        return FigureFitParameterSourceSnapshot.from_dataset(
            data, provenance_spec=provenance
        )

    def figure_fit_source_name(self) -> str:
        from erlab.interactive._figurecomposer._model._sources import (
            _source_alias_candidate,
        )

        name = _source_alias_candidate(
            self._data.rename(self.primary_input or self._data_name_full)
        )
        return f"{name or 'spectrum'}_fit_{self._current_idx}"

    def _figure_fit_weighting_data(self) -> xr.DataArray | None:
        return (
            self._direct_weights_full
            if self._direct_weights_full is not None
            else self._uncertainty_full
        )

    def _figure_fit_index(self, selection: dict[str, typing.Any] | None) -> int | None:
        if selection is None:
            return self._current_idx
        if selection.get("dimension") != str(self._y_dim_name):
            return None
        index = selection.get("index")
        if not isinstance(index, int) or not 0 <= index < len(self._result_ds_full):
            return None
        if self._y_values()[index] != selection.get("coordinate"):
            return None
        return index

    def has_figure_fit_source(
        self, selection: dict[str, typing.Any] | None = None
    ) -> bool:
        index = self._figure_fit_index(selection)
        if (
            index is None
            or self._fit_running()
            or self._fit_multi_sequence_active()
            or self._fit_2d_sequence_active()
        ):
            return False
        result_ds = (
            self._last_result_ds
            if index == self._current_idx
            else self._result_ds_full[index]
        )
        params = (
            self._params if index == self._current_idx else self._params_full[index]
        )
        return (
            result_ds is not None
            and params is not None
            and self._figure_fit_params_match(
                result_ds,
                params,
                check_configuration=selection is None,
                use_restore_configuration=index in self._figure_fit_restored_indices,
            )
        )

    def figure_fit_source_snapshot(
        self, selection: dict[str, typing.Any] | None = None
    ) -> FigureFitSourceSnapshot:
        self._flush_restore_work()
        if not self.has_figure_fit_source(selection):
            raise ValueError(
                "The selected slice has no completed fit with a finite curve "
                "and unchanged parameters"
            )
        index = self._figure_fit_index(selection)
        result_ds = (
            self._last_result_ds
            if index == self._current_idx
            else self._result_ds_full[typing.cast("int", index)]
        )
        return self._figure_fit_snapshot_from_dataset(
            typing.cast("xr.Dataset", result_ds)
        )

    def current_provenance_spec(
        self, *, flush_deferred_restore: bool = True
    ) -> ToolProvenanceSpec | None:
        if (
            self._uncertainty_full is not None
            and not self._uncertainty_is_script_input()
        ):
            return None
        # Manager metadata and other passive provenance consumers should not trigger
        # interactive warnings for incomplete fit ranges.
        return self._resolve_script_provenance(
            self._DETACHED_COPY_PROVENANCE,
            flush_deferred_restore=flush_deferred_restore,
        )

    @QtCore.Slot()
    def copy_code(self) -> str:
        return self._copy_provenance_code(
            self._resolve_script_provenance(self.COPY_PROVENANCE)
        )

    @QtCore.Slot()
    def copy_code_1d(self) -> str:
        return self._copy_provenance_code(
            self._resolve_script_provenance(Fit1DTool.COPY_PROVENANCE)
        )

    def detached_output_imagetool_provenance(
        self,
        data: xr.DataArray,
        *,
        source: QtCore.QObject | None = None,
    ) -> ToolProvenanceSpec | None:
        if source is None:
            return self.current_provenance_spec()
        return super().detached_output_imagetool_provenance(
            data,
            source=source,
        )

    def _current_param_output(
        self, *, stderr: bool, for_weighted_fit: bool = False
    ) -> tuple[str, xr.DataArray] | None:
        param_name = self.param_plot_combo.currentText().strip()
        if not param_name or param_name not in self._param_plot_names():
            return None
        if for_weighted_fit:
            values, _ = self._param_plot_dataarrays_for_weighted_fit(param_name)
            return param_name, values
        return param_name, self._param_plot_dataarray(param_name, stderr=stderr)

    def _resolve_parameter_output(
        self, output: Output, param_name: str
    ) -> tuple[str, bool, bool] | None:
        stderr = output == self.Output.PARAMETER_STDERR
        for_weighted_fit = output == self.Output.PARAMETER_VALUES_FOR_WEIGHTED_FIT
        if not param_name or not (
            param_name in self._params
            or param_name in self._param_plot_names()
            or any(
                params is not None and param_name in params
                for params in self._params_full[self._y_range_slice()]
            )
        ):
            return None
        return param_name, stderr, for_weighted_fit

    def output_imagetool_data(self, output_id: str | enum.Enum) -> xr.DataArray | None:
        self._flush_restore_work()
        parts = self._parameter_output_parts(output_id)
        if parts is None:
            return super().output_imagetool_data(output_id)
        output, param_name = parts
        if param_name is None:
            return super().output_imagetool_data(output)

        request = self._resolve_parameter_output(output, param_name)
        if request is None:
            return None
        param_name, stderr, for_weighted_fit = request
        if for_weighted_fit:
            values, _ = self._param_plot_dataarrays_for_weighted_fit(
                param_name, include_missing=True
            )
            return values
        values, errors = self._param_plot_dataarrays(param_name, include_missing=True)
        return errors if stderr else values

    def output_imagetool_provenance(
        self, output_id: str | enum.Enum, data: xr.DataArray
    ) -> ToolProvenanceSpec | None:
        self._flush_restore_work()
        parts = self._parameter_output_parts(output_id)
        if parts is None:
            return super().output_imagetool_provenance(output_id, data)
        if not self._fit_is_current:
            return None
        output, param_name = parts
        if param_name is None:
            current = self._current_param_output(
                stderr=output == self.Output.PARAMETER_STDERR,
                for_weighted_fit=(
                    output == self.Output.PARAMETER_VALUES_FOR_WEIGHTED_FIT
                ),
            )
            if current is None:
                return None
            param_name = current[0]

        request = self._resolve_parameter_output(output, param_name)
        if request is None:
            return None
        if (
            self._uncertainty_full is not None
            and not self._uncertainty_is_script_input()
        ):
            return None
        param_name, stderr, for_weighted_fit = request
        return self._parameter_output_provenance(
            param_name,
            stderr=stderr,
            for_weighted_fit=for_weighted_fit,
            data=data,
        )

    def _parameter_model_fit_operation(
        self,
        param_name: str | None,
        *,
        stderr: bool,
        for_weighted_fit: bool = False,
        model: lmfit.Model,
        initial: list[lmfit.Parameters] | None = None,
        submitted: Mapping[str, typing.Any] | None = None,
    ) -> ModelFitOperation | None:
        if self._direct_weights_full is not None:
            return None
        weighting: typing.Literal["none", "uncertainty"] = "none"
        if self._uncertainty_full is not None:
            if not self._uncertainty_is_script_input():
                return None
            weighting = "uncertainty"
        model_choice = self._infer_model_choice(model)
        if model_choice not in ModelFitOperation.supported_models:
            return None
        parameters = self._full_fit_parameter_specs(model, warn=False, initial=initial)
        if parameters is None:
            return None
        fit_ranges = self._selected_fit_ranges()
        if fit_ranges is not None and self._common_fit_range(fit_ranges) is None:
            return None
        model_kwargs = fit_serialization.builtin_model_kwargs(model_choice, model.func)
        fit_range = self._recorded_common_fit_range()
        uncertainty_dims = (
            self._uncertainty_full.dims
            if weighting == "uncertainty" and self._uncertainty_full is not None
            else ()
        )
        uncertainty_sel: dict[Hashable, typing.Any] = {}
        if (
            self._coord_name in uncertainty_dims
            and fit_range is not None
            and not self._fit_range_is_full(fit_range)
        ):
            uncertainty_sel[self._coord_name] = self._fit_range_slice(fit_range)
        output: typing.Literal["value", "stderr", "value_valid_stderr"] = (
            "value_valid_stderr"
            if for_weighted_fit
            else "stderr"
            if stderr
            else "value"
        )
        if submitted is None:
            submitted = {
                "method": self.method_combo.currentText(),
                "max_nfev": self.nfev_spin.value(),
                "normalize_mean": self.normalize_check.isChecked(),
                "scale_covar": self.scale_covar_check.isChecked(),
            }
        return ModelFitOperation(
            fit_dim=self._coord_name,
            model=model_choice,
            model_kwargs=typing.cast("dict[Hashable, typing.Any]", model_kwargs),
            parameters=parameters,
            method=submitted["method"],
            max_nfev=submitted["max_nfev"] or None,
            parameter=param_name,
            output=output,
            broadcast_dim=self._y_dim_name,
            normalize=submitted["normalize_mean"],
            weighting=weighting,
            scale_covar=submitted["scale_covar"],
            uncertainty_sel=uncertainty_sel,
            uncertainty_isel=(
                {self._y_dim_name: self._y_range_slice()}
                if self._y_dim_name in uncertainty_dims
                else {}
            ),
        )

    def _parameter_output_script_operation(
        self,
        param_name: str,
        *,
        stderr: bool,
        for_weighted_fit: bool,
        input_name: str | None,
    ) -> ScriptCodeOperation | None:
        """Build public replay code for models outside the structured catalog."""
        prelude = self._build_full_copy_prelude(
            warn=False,
            input_name=input_name,
        )
        fit_expression = self._full_fit_expression(primary_input=input_name)
        if not prelude or not fit_expression:
            return None
        if "lmfit." in prelude:
            prelude = f"import lmfit\n\n{prelude}"

        assign = "parameter_stderr" if stderr else "parameter_values"
        result_variable = "modelfit_stderr" if stderr else "modelfit_coefficients"
        output_name = f"{param_name}_{'stderr' if stderr else 'values'}"
        output_expression = (
            f"({fit_expression}).{result_variable}.sel(param={param_name!r}, drop=True)"
        )
        if for_weighted_fit:
            code = (
                f"{prelude}\nparameter_fit = {fit_expression}\n"
                "fit_parameter_values = parameter_fit.modelfit_coefficients.sel(\n"
                f"    param={param_name!r},\n"
                "    drop=True,\n"
                ")\n"
                "fit_parameter_stderr = parameter_fit.modelfit_stderr.sel(\n"
                f"    param={param_name!r},\n"
                "    drop=True,\n"
                ")\n"
                "parameter_values = fit_parameter_values.where(\n"
                "    fit_parameter_values.notnull()\n"
                '    & (abs(fit_parameter_values) < float("inf"))\n'
                "    & fit_parameter_stderr.notnull()\n"
                "    & (fit_parameter_stderr > 0)\n"
                '    & (fit_parameter_stderr < float("inf"))\n'
                f").rename({output_name!r})"
            )
        elif stderr:
            code = (
                f"{prelude}\nfit_parameter_stderr = {output_expression}\n"
                "parameter_stderr = fit_parameter_stderr.where(\n"
                "    fit_parameter_stderr.notnull()\n"
                "    & (fit_parameter_stderr > 0)\n"
                '    & (fit_parameter_stderr < float("inf"))\n'
                f").rename({output_name!r})"
            )
        else:
            code = f"{prelude}\n{assign} = {output_expression}.rename({output_name!r})"
        output_label = "standard errors" if stderr else "values"
        return ScriptCodeOperation(
            label=f"Fit model and extract {param_name!r} parameter {output_label}",
            code=code,
        )

    def _parameter_output_provenance(
        self,
        param_name: str,
        *,
        stderr: bool,
        for_weighted_fit: bool,
        data: xr.DataArray,
    ) -> ToolProvenanceSpec | None:
        del data
        if self._uses_parameter_graph():
            _, operations = self._accepted_fit_operations(
                self._result_ds_full[self._y_range_slice()],
                param_name=param_name,
                stderr=stderr,
                for_weighted_fit=for_weighted_fit,
            )
            return self._model_fit_provenance(operations) if operations else None
        input_name = self.primary_input or self._data_name_full
        seed_code = f"derived = {input_name}"
        model_fit = self._parameter_model_fit_operation(
            param_name,
            model=self._model,
            stderr=stderr,
            for_weighted_fit=for_weighted_fit,
        )
        assign = "parameter_stderr" if stderr else "parameter_values"
        if model_fit is not None:
            return self._model_fit_provenance(self._model_fit_operations(model_fit))
        fallback = self._parameter_output_script_operation(
            param_name,
            stderr=stderr,
            for_weighted_fit=for_weighted_fit,
            input_name=input_name,
        )
        if fallback is None:
            return None
        return script(
            fallback,
            start_label="Start from current fit-tool input data",
            seed_code=seed_code,
            active_name=assign,
            script_inputs=self.script_inputs,
        )

    def _model_fit_operations(
        self, model_fit: ModelFitOperation
    ) -> tuple[ToolProvenanceOperation, ...]:
        operations: list[ToolProvenanceOperation] = []
        fit_range = self._recorded_common_fit_range()
        if fit_range is not None and not self._fit_range_is_full(fit_range):
            operations.append(
                SelOperation(
                    kwargs={self._coord_name: self._fit_range_slice(fit_range)}
                )
            )
        operations.append(
            IselOperation(kwargs={self._y_dim_name: self._y_range_slice()})
        )
        if self._y_dim_name not in self._data_full.coords:
            # Fit2D plots the original row numbers even after cropping.
            operations.append(
                AssignCoord1DOperation(
                    coord_name=self._y_dim_name,
                    dim=self._y_dim_name,
                    values=self._y_values()[self._y_range_slice()],
                )
            )
        return (*operations, model_fit)

    def _model_fit_provenance(
        self, operations: tuple[ToolProvenanceOperation, ...]
    ) -> ToolProvenanceSpec:
        input_name = self.primary_input or self._data_name_full
        seed_code = f"derived = {input_name}"
        model_fit = typing.cast("ModelFitOperation", operations[-1])
        assign = model_fit.preferred_replay_output_name()
        if not model_fit.input_slots():
            return script(
                *operations,
                start_label="Start from current fit-tool input data",
                seed_code=seed_code,
                active_name=assign,
                script_inputs=self.script_inputs,
            )
        return recipe(
            *(ReplayStep(operation=operation) for operation in operations[:-1]),
            ReplayStep(
                operation=model_fit,
                input_bindings={"uncertainty": self._weighting_input_name},
            ),
            start_label="Start from current fit-tool input data",
            active_name=assign,
            script_inputs=self.script_inputs,
            primary_input=input_name,
        )

    def _parameter_values_output_data(self) -> xr.DataArray | None:
        current = self._current_param_output(stderr=False)
        if current is None:
            return None
        return current[1]

    def _parameter_values_for_weighted_fit_output_data(self) -> xr.DataArray | None:
        current = self._current_param_output(stderr=False, for_weighted_fit=True)
        if current is None:
            return None
        return current[1]

    def _parameter_stderr_output_data(self) -> xr.DataArray | None:
        current = self._current_param_output(stderr=True)
        if current is None:
            return None
        return current[1]


def ftool(
    data: xr.DataArray | xr.Dataset,
    model: lmfit.Model | None = None,
    params: lmfit.Parameters | dict[str, typing.Any] | None = None,
    *,
    uncertainty: xr.DataArray | None = None,
    data_name: str | None = None,
    model_name: str | None = None,
    uncertainty_name: str | None = None,
    scale_covar: bool | None = None,
    execute: bool | None = None,
) -> Fit1DTool | Fit2DTool:
    """Launch an interactive fitting tool.

    The tool provides an interactive GUI for fitting 1D models to 1D or 2D data.

    See the :ref:`ftool reference <guide-ftool>` for more information about the tool.

    Parameters
    ----------
    data
        The 1D or 2D data to fit. Also accepted is a fit result :class:`xarray.Dataset`,
        from which the data to fit will be extracted. In this case, the tool will
        attempt to restore the fit state from the dataset.
    model
        The model to fit to the data. If `None`, :class:`MultiPeakModel
        <erlab.analysis.fit.models.MultiPeakModel>` will be used.
    params
        Initial parameters for the fit. If `None`, parameters will be initialized from
        the model. If `data` is 2D, `params` can be a dictionary that is interpreted
        like the ``params`` argument of :meth:`xarray.DataArray.xlm.modelfit`.
    uncertainty
        Absolute standard uncertainty of `data`. It must align with and broadcast to
        `data`. Values must be finite and strictly positive wherever `data` is finite.
        The fit uses its reciprocal as the lmfit weights.
    data_name : str, optional
        The name of the data variable, used in code generation. If `None`, an attempt
        will be made to infer the name from the calling context.
    model_name : str, optional
        The name of the model variable, used in code generation. If `None`, an attempt
        will be made to infer the name from the calling context.
    uncertainty_name : str, optional
        The name of the uncertainty variable, used in code generation. If `None`, an
        attempt will be made to infer the name from the calling context.
    scale_covar
        Whether lmfit scales the parameter covariance by reduced chi-square. If `None`,
        the default is `True` without `uncertainty` and `False` with `uncertainty`.
        A restored fit result keeps its saved setting when all results agree and the
        saved weighting is available.
    """
    fit_ds: xr.Dataset | None = None
    fit_ds_scale_covar: bool | None = None
    fit_ds_weighted: bool | None = None
    fit_ds_weights: xr.DataArray | None = None
    fit_ds_weights_name: str | None = None
    saved_weighting_reproducible = False
    if isinstance(data, xr.Dataset):
        fit_ds = data
        fit_ds_scale_covar, fit_ds_weighted = _fit_dataset_settings(fit_ds)
        data = Fit1DTool._extract_fit_data(fit_ds)
        if data_name is None:
            try:
                fit_ds_name = str(varname.argname("data", func=ftool, vars_only=False))
            except Exception:
                fit_ds_name = "fit_result"
        else:
            fit_ds_name = data_name
        data_name = f"({fit_ds_name})['modelfit_data']"
        if (
            uncertainty is None
            and fit_ds_weighted is True
            and "modelfit_weights" in fit_ds
        ):
            with contextlib.suppress(TypeError, ValueError):
                fit_ds_weights = _validate_weights_input(
                    data, fit_ds["modelfit_weights"]
                )
                fit_ds_weights_name = f"({fit_ds_name})['modelfit_weights']"
        saved_weighting_reproducible = (
            fit_ds_weighted is False and "modelfit_weights" not in fit_ds
        ) or (fit_ds_weighted is True and fit_ds_weights is not None)
        if scale_covar is None and uncertainty is None and saved_weighting_reproducible:
            scale_covar = fit_ds_scale_covar
        params = None
    elif data_name is None:
        try:
            data_name = str(varname.argname("data", func=ftool, vars_only=False))
        except Exception:
            data_name = "data"
    if model_name is None:
        try:
            model_name = str(varname.argname("model", func=ftool, vars_only=False))
        except Exception:
            model_name = "model"
    if uncertainty is not None and uncertainty_name is None:
        try:
            uncertainty_name = str(
                varname.argname("uncertainty", func=ftool, vars_only=False)
            )
        except Exception:
            uncertainty_name = "uncertainty"
    match data.ndim:
        case 1:
            tool_cls = Fit1DTool
        case 2:
            tool_cls = Fit2DTool
        case _:
            raise ValueError("`data` must be a 1D or 2D DataArray")
    with _patch_encode4js(), erlab.interactive.utils.setup_qapp(execute):
        win = tool_cls(
            data,
            model,
            params,
            uncertainty=uncertainty,
            data_name=data_name,
            model_name=model_name,
            uncertainty_name=uncertainty_name,
            scale_covar=scale_covar,
        )
        if fit_ds is not None:
            try:
                win._restore_from_fit_dataset(fit_ds, model=model)
            except Exception:
                win.close()
                raise
            if fit_ds_weights is not None:
                win._set_direct_weights(
                    fit_ds_weights, weights_name=fit_ds_weights_name
                )
                win._figure_fit_restore_configuration = win._figure_fit_configuration()
            if (
                uncertainty is not None
                or not saved_weighting_reproducible
                or fit_ds_scale_covar is None
                or win.scale_covar_check.isChecked() != fit_ds_scale_covar
            ):
                win._mark_fit_stale()
        win.show()
        win.raise_()
        win.activateWindow()
    return win
