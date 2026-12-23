__all__ = ["goldtool", "restool"]

import contextlib
import copy
import dataclasses
import enum
import importlib.resources
import json
import logging
import os
import threading
import time
import traceback
import typing
from collections.abc import Callable, Iterable, Mapping
from concurrent.futures import CancelledError

import numpy as np
import pydantic
import pyqtgraph as pg
import xarray as xr
from qtpy import QtCore, QtGui, QtWidgets

import erlab
from erlab._provenance._calculation import (
    ResolutionFit,
    edge_report,
    fit_resolution_curve,
    resolution_report,
)
from erlab._provenance._checkpoint import checkpoint_data
from erlab._provenance._model import ScriptInput
from erlab._provenance._operations import (
    GoldCorrectionOperation,
    GoldEdgeOperation,
    GoldFitOperation,
)
from erlab._provenance._operations._analysis import GoldShiftEdit
from erlab._provenance._settings import ExecutionSettings
from erlab.interactive._options.runtime import initialize_plot_defaults

if typing.TYPE_CHECKING:
    import joblib
    import lmfit
    import scipy.interpolate
    import varname

    from erlab._provenance._graph import ToolRequest
    from erlab._provenance._records import Application
else:
    import lazy_loader as _lazy

    joblib = _lazy.load("joblib")
    varname = _lazy.load("varname")


LMFIT_METHODS = [
    "leastsq",
    "least_squares",
    "differential_evolution",
    # "brute",
    # "basinhopping",
    # "ampgo",
    # "nelder",
    # "lbfgsb",
    # "powell",
    "cg",
    # "newton",
    # "cobyla",
    # "bfgs",
    # "tnc",
    # "trust-ncg",
    # "trust-exact",
    # "trust-krylov",
    # "trust-constr",
    # "dogleg",
    # "slsqp",
    "emcee",
    # "shgo",
    # "dual_annealing",
]

logger = logging.getLogger(__name__)

_GOLDTOOL_STATE_SCHEMA_VERSION = 3


class EdgeFitSignals(QtCore.QObject):
    sigIterated = QtCore.Signal(int)
    sigFinished = QtCore.Signal(object, object)
    sigFailed = QtCore.Signal(str)


class EdgeFitTask(QtCore.QRunnable):
    def __init__(
        self,
        data: xr.DataArray,
        operation: GoldFitOperation,
        num_cpu: int,
        *,
        inputs: tuple[ScriptInput, ...] = (),
        request: "ToolRequest | None" = None,
    ) -> None:
        super().__init__()
        self.source = data
        self.data = data.copy()
        self.inputs = inputs
        self.request = request
        self.settings = (
            request.execution if request is not None else ExecutionSettings.capture()
        )
        self.operation = operation
        self.num_cpu = num_cpu
        self.parallel_obj: joblib.Parallel | None = None
        self.signals = EdgeFitSignals()
        self._mutex = QtCore.QMutex()
        self._aborted = threading.Event()

    @QtCore.Slot()
    def abort_fit(self) -> None:
        self._aborted.set()
        self._mutex.lock()
        try:
            if self.parallel_obj is None:
                return
            self.parallel_obj._aborting = True
            self.parallel_obj._exception = True
        finally:
            self._mutex.unlock()

    def run(self) -> None:
        if self._aborted.is_set():
            return
        try:
            # https://github.com/joblib/joblib/issues/1002
            backend = (
                "threading"
                if erlab.utils.misc._IS_PACKAGED
                else joblib.parallel.DEFAULT_BACKEND
            )
            parallel_obj = joblib.Parallel(
                n_jobs=self.num_cpu,
                max_nbytes=None,
                return_as="generator",
                pre_dispatch="n_jobs",
                backend=backend,
            )
            self._mutex.lock()
            try:
                self.parallel_obj = parallel_obj
                if self._aborted.is_set():
                    self.parallel_obj._aborting = True
                    self.parallel_obj._exception = True
                    return
            finally:
                self._mutex.unlock()
            # Race-only guard: abort can arrive just after the mutex is released.
            if self._aborted.is_set():  # pragma: no cover
                return
            self.signals.sigIterated.emit(0)
            if self._aborted.is_set():
                return
            with erlab.utils.parallel.joblib_progress_qt(self.signals.sigIterated):
                # A live joblib pool and Qt callbacks belong to this interpreter.
                if self.settings.matches_current():
                    edge_center, edge_stderr = self.operation.fit_edge(
                        self.data, parallel_obj=self.parallel_obj
                    )
                else:
                    edge_center, edge_stderr = self.settings.run(
                        self.operation.fit_edge, self.data
                    )
            if self._aborted.is_set():
                return
            self.signals.sigFinished.emit(edge_center, edge_stderr)
        except Exception:  # pragma: no cover - defensive for worker thread
            if self._aborted.is_set():
                return
            self.signals.sigFailed.emit(traceback.format_exc())


@dataclasses.dataclass(slots=True)
class _GoldUpdateRequest:
    data: xr.DataArray
    had_fit: bool
    roi_limits: tuple[float, float, float, float]
    tab_index: int
    edge_values: "_GoldEdgeState"
    poly_values: "_GoldPolyState"
    spline_values: "_GoldSplineState"
    refit: bool


class _GoldFitSnapshot(pydantic.BaseModel):
    along_coords: list[float]
    edge_center: list[float]
    edge_stderr: list[float]


class _GoldStateBase(pydantic.BaseModel):
    model_config = pydantic.ConfigDict(
        extra="ignore",
        populate_by_name=True,
        serialize_by_alias=True,
    )


class _GoldEdgeState(_GoldStateBase):
    temperature: float = pydantic.Field(default=30.0, alias="T (K)")
    fix_temperature: bool = pydantic.Field(default=True, alias="Fix T")
    bin_x: int = pydantic.Field(default=1, alias="Bin x")
    bin_y: int = pydantic.Field(default=1, alias="Bin y")
    resolution: float = pydantic.Field(default=0.02, alias="Resolution")
    use_step_edge: bool = pydantic.Field(
        default=False,
        validation_alias=pydantic.AliasChoices("Step edge", "Fast"),
        serialization_alias="Step edge",
    )
    adaptive: bool = pydantic.Field(default=False, alias="Adaptive")
    linear: bool = pydantic.Field(default=True, alias="Linear")
    method: str = pydantic.Field(default="least_squares", alias="Method")
    scale_cov: bool = pydantic.Field(default=True, alias="Scale cov")
    num_cpu: int = pydantic.Field(default=1, alias="# CPU")

    @pydantic.field_validator("bin_x", "bin_y", "num_cpu", mode="before")
    @classmethod
    def _positive_int(cls, value: typing.Any) -> int:
        with contextlib.suppress(TypeError, ValueError):
            return max(1, int(value))
        return 1

    @pydantic.field_validator("method", mode="before")
    @classmethod
    def _supported_method(cls, value: typing.Any) -> str:
        method = str(value)
        if method in LMFIT_METHODS:
            return method
        logger.warning(
            "Unknown saved lmfit method %r for goldtool; using least_squares",
            value,
        )
        return "least_squares"

    def operation(
        self, along: str, limits: tuple[float, float, float, float]
    ) -> GoldFitOperation:
        x0, y0, x1, y1 = limits
        return GoldFitOperation(
            mode="poly",
            along=along,
            angle_range=(x0, x1),
            eV_range=(y0, y1),
            bin_size=(self.bin_x, self.bin_y),
            temp=self.temperature,
            vary_temp=not self.fix_temperature,
            bkg_slope=self.linear,
            resolution=self.resolution,
            use_step_edge=self.use_step_edge,
            adaptive=self.adaptive,
            method=self.method,
            scale_covar_edge=self.scale_cov,
        )


class _GoldPolyState(_GoldStateBase):
    degree: int = pydantic.Field(default=4, alias="Degree")
    scale_cov: bool = pydantic.Field(default=True, alias="Scale cov")
    residuals: bool = pydantic.Field(default=False, alias="Residuals")
    corrected: bool = pydantic.Field(default=False, alias="Corrected")
    shift_coords: bool = pydantic.Field(default=True, alias="Shift coords")


class _GoldSplineState(_GoldStateBase):
    auto: bool = pydantic.Field(default=True, alias="Auto")
    lambda_value: float = pydantic.Field(default=0.0, alias="lambda")
    residuals: bool = pydantic.Field(default=False, alias="Residuals")
    corrected: bool = pydantic.Field(default=False, alias="Corrected")
    shift_coords: bool = pydantic.Field(default=True, alias="Shift coords")


class _GoldToolState(erlab.interactive.utils._OutputEditState):
    model_config = pydantic.ConfigDict(extra="ignore")

    schema_version: int = _GOLDTOOL_STATE_SCHEMA_VERSION
    data_name: str
    roi_limits: tuple[float, float, float, float]
    edge_values: _GoldEdgeState
    poly_values: _GoldPolyState
    spline_values: _GoldSplineState
    tab_index: typing.Literal[0, 1]
    refit_on_source_update: bool = False
    fit_snapshot: _GoldFitSnapshot | None = None
    fit_operation: GoldFitOperation | None = None
    fit_options: dict[str, bool | str] = pydantic.Field(default_factory=dict)

    @pydantic.field_validator("schema_version", mode="before")
    @classmethod
    def _coerce_schema_version(cls, value: typing.Any) -> int:
        with contextlib.suppress(TypeError, ValueError):
            return int(value)
        return _GOLDTOOL_STATE_SCHEMA_VERSION

    @pydantic.field_validator("tab_index", mode="before")
    @classmethod
    def _coerce_tab_index(cls, value: typing.Any) -> typing.Literal[0, 1]:
        with contextlib.suppress(TypeError, ValueError):
            return 1 if int(value) == 1 else 0
        return 0


class GoldTool(erlab.interactive.utils.AnalysisWindow):
    """Interactive gold edge fitting.

    Parameters
    ----------
    data
        The data to perform Fermi edge fitting on.
    data_corr
        The data to correct with the edge. Defaults to `data`.
    data_name
        Name of the data used in generating the code snipped copied to the clipboard.
        Overrides automatic detection.
    execute
        Whether to execute the tool immediately.
    **kwargs
        Arguments passed onto `erlab.interactive.utils.AnalysisWindow`.

    Signals
    -------
    sigProgressUpdated(int)
        Signal used to update the progress bar.
    sigAbortFitting()
        Signal used to abort the fitting, emitted when the cancel button is clicked.
    sigUpdated()
        Signal emitted when all fitting steps are finished and plots are updated.
    """

    tool_name = "goldtool"
    _PERSISTED_FIT_SNAPSHOT_KEY: typing.ClassVar[str] = "__goldtool_fit_snapshot__"
    _PERSISTED_FIT_POINT_DIM: typing.ClassVar[str] = "__goldtool_fit_point__"
    _PERSISTED_FIT_ALONG_VAR: typing.ClassVar[str] = "__goldtool_fit_along__"
    _PERSISTED_EDGE_CENTER_VAR: typing.ClassVar[str] = "__goldtool_edge_center__"
    _PERSISTED_EDGE_STDERR_VAR: typing.ClassVar[str] = "__goldtool_edge_stderr__"
    COPY_PROVENANCE: typing.ClassVar = (
        erlab.interactive.utils.ToolScriptProvenanceDefinition(
            start_label="Start from current goldtool input data",
            label_method="_current_mode_copy_label",
            expression_method="_current_mode_copy_expression",
            assign_method="_current_mode_copy_assign",
            prelude_method="_current_mode_copy_prelude",
        )
    )

    class Output(enum.StrEnum):
        CORRECTED = "goldtool.corrected"
        EDGE = "goldtool.edge"

    IMAGE_TOOL_OUTPUTS: typing.ClassVar = {
        Output.CORRECTED: erlab.interactive.utils.ToolImageOutputDefinition(
            data_method="_corrected_output",
            provenance=erlab.interactive.utils.ToolScriptProvenanceDefinition(
                start_label="Start from current goldtool input data",
                label_method="_current_mode_corrected_label",
                prelude_method="_current_mode_corrected_prelude",
                expression_method="_current_mode_corrected_expression",
                assign="corrected",
            ),
        ),
        Output.EDGE: erlab.interactive.utils.ToolImageOutputDefinition(
            data_method="_edge_output",
            provenance=erlab.interactive.utils.ToolScriptProvenanceDefinition(
                start_label="Start from current goldtool input data",
                label_method="_current_mode_edge_label",
                expression_method="_current_mode_edge_expression",
                assign="edge",
            ),
        ),
    }

    class StateModel(_GoldToolState):
        pass

    sigProgressUpdated = QtCore.Signal(int)  #: :meta private:
    sigAbortFitting = QtCore.Signal()  #: :meta private:
    sigUpdated = QtCore.Signal()  #: :meta private:

    def __init__(
        self,
        data: xr.DataArray,
        data_corr: xr.DataArray | None = None,
        *,
        data_name: str | None = None,
        **kwargs,
    ) -> None:
        if data.ndim != 2 or "eV" not in data.dims:
            raise ValueError("`data` must be a 2D DataArray with an `eV` dimension")
        # The display needs energy on the vertical axis. The output keeps the
        # input order, including when Manager supplies the original spectrum.
        self._input_dims = data.dims
        data = checkpoint_data(data).transpose("eV", ...)

        self._along_dim: str = str(data.dims[1])

        super().__init__(
            data,
            link="x",
            layout="horizontal",
            orientation="vertical",
            num_ax=3,
            **kwargs,
        )

        self._argnames = {}
        self._argnames["data"] = erlab.interactive.utils._tool_window_argname(
            data_name, "data", func=GoldTool.__init__, fallback="gold"
        )

        if data_corr is not None:
            self._argnames["data_corr"] = erlab.interactive.utils._tool_window_argname(
                None, "data_corr", func=GoldTool.__init__, fallback="data_corr"
            )

        self._data_corr = data_corr
        self.hists: pg.HistogramLUTItem
        self.axes: list[pg.PlotItem]
        self.images: list[erlab.interactive.utils.xImageItem]

        self.axes[1].setVisible(False)
        self.hists[1].setVisible(False)
        self.axes[2].setVisible(False)
        self.hists[2].setVisible(False)

        temp = self._data.qinfo.get_value("sample_temp")
        if temp is None:
            temp = 30.0
        temp = float(temp)

        x_decimals = erlab.utils.array.effective_decimals(
            self._data[self._along_dim].values
        )
        y_decimals = erlab.utils.array.effective_decimals(self._data.eV.values)

        self.params_roi = erlab.interactive.utils.ROIControls(
            self.aw.add_roi(0),
            x_decimals=x_decimals,
            y_decimals=y_decimals,
        )
        cpu_count = os.cpu_count() or 1
        self.params_edge = erlab.interactive.utils.ParameterGroup(
            {
                "T (K)": {"qwtype": "dblspin", "value": temp, "range": (0.0, 400.0)},
                "Fix T": {"qwtype": "chkbox", "checked": True},
                "Bin x": {"qwtype": "spin", "value": 1, "minimum": 1},
                "Bin y": {"qwtype": "spin", "value": 1, "minimum": 1},
                "Resolution": {
                    "qwtype": "dblspin",
                    "value": 0.02,
                    "range": (0.0, 99.9),
                    "singleStep": 0.001,
                    "decimals": 5,
                },
                "Step edge": {
                    "qwtype": "chkbox",
                    "checked": False,
                    "toolTip": "If checked, fit with a broadened step function "
                    "instead of Fermi-Dirac",
                },
                "Adaptive": {
                    "qwtype": "chkbox",
                    "checked": False,
                    "toolTip": "Estimate a separate energy range for each EDC.",
                },
                "Linear": {
                    "qwtype": "chkbox",
                    "checked": True,
                    "toolTip": "If unchecked, fixes the slope of the background "
                    "above the Fermi level to zero.",
                },
                "Method": {"qwtype": "combobox", "items": LMFIT_METHODS},
                "Scale cov": {"qwtype": "chkbox", "checked": True},
                "# CPU": {
                    "qwtype": "spin",
                    "value": cpu_count,
                    "minimum": 1,
                    "maximum": cpu_count,
                },
                "go": {
                    "qwtype": "pushbtn",
                    "showlabel": False,
                    "text": "Go",
                    "clicked": self.perform_edge_fit,
                },
            }
        )

        typing.cast(
            "QtWidgets.QComboBox", self.params_edge.widgets["Method"]
        ).setCurrentIndex(1)

        typing.cast(
            "QtWidgets.QCheckBox", self.params_edge.widgets["Step edge"]
        ).stateChanged.connect(self._toggle_step_edge)

        self.params_poly = erlab.interactive.utils.ParameterGroup(
            {
                "Degree": {"qwtype": "spin", "value": 4, "range": (0, 20)},
                "Scale cov": {"qwtype": "chkbox", "checked": True},
                "Residuals": {"qwtype": "chkbox", "checked": False},
                "Corrected": {"qwtype": "chkbox", "checked": False},
                "Shift coords": {"qwtype": "chkbox", "checked": True},
                "itool": {
                    "qwtype": "pushbtn",
                    "notrack": True,
                    "showlabel": False,
                    "text": "Open corrected in ImageTool",
                    "clicked": self.open_itool,
                },
                "edge_itool": {
                    "qwtype": "pushbtn",
                    "notrack": True,
                    "showlabel": False,
                    "text": "Open edge in ImageTool",
                    "clicked": self.open_edge_itool,
                },
                "copy": {
                    "qwtype": "pushbtn",
                    "notrack": True,
                    "showlabel": False,
                    "text": "Copy code to clipboard",
                    "clicked": self.copy_code,
                },
                "save": {
                    "qwtype": "pushbtn",
                    "notrack": True,
                    "showlabel": False,
                    "text": "Save polynomial fit to file",
                    "clicked": self._save_poly_fit,
                },
            }
        )

        self.params_spl = erlab.interactive.utils.ParameterGroup(
            {
                "Auto": {"qwtype": "chkbox", "checked": True},
                "lambda": {
                    "widget": pg.SpinBox(
                        bounds=(0, None),
                        dec=True,
                        step=0.1,
                        minStep=0.001,
                        decimals=5,
                        compactHeight=False,
                    )
                },
                "Residuals": {"qwtype": "chkbox", "checked": False},
                "Corrected": {"qwtype": "chkbox", "checked": False},
                "Shift coords": {"qwtype": "chkbox", "checked": True},
                "itool": {
                    "qwtype": "pushbtn",
                    "notrack": True,
                    "showlabel": False,
                    "text": "Open corrected in ImageTool",
                    "clicked": self.open_itool,
                },
                "edge_itool": {
                    "qwtype": "pushbtn",
                    "notrack": True,
                    "showlabel": False,
                    "text": "Open edge in ImageTool",
                    "clicked": self.open_edge_itool,
                },
                "copy": {
                    "qwtype": "pushbtn",
                    "notrack": True,
                    "showlabel": False,
                    "text": "Copy code to clipboard",
                    "clicked": self.copy_code,
                },
            }
        )
        auto_check = typing.cast("QtWidgets.QCheckBox", self.params_spl.widgets["Auto"])
        self._sync_spline_lambda_enabled()
        auto_check.toggled.connect(lambda _: self._sync_spline_lambda_enabled())

        self.controls.addWidget(self.params_roi)
        self.controls.addWidget(self.params_edge)
        self.refit_on_source_update_check = self._make_refit_control()
        self.refit_on_source_update_check.setToolTip(
            "If checked, rerun the edge fit after this tool updates from ImageTool."
        )
        self.controls.addWidget(self.refit_on_source_update_check)

        self.params_tab = QtWidgets.QTabWidget()
        self.params_tab.addTab(self.params_poly, "Polynomial")
        self.params_tab.addTab(self.params_spl, "Spline")
        self.params_tab.currentChanged.connect(self.perform_fit)
        self.controls.addWidget(self.params_tab)

        self.params_poly.setDisabled(True)
        self.params_spl.setDisabled(True)
        self.params_tab.setDisabled(True)

        self.controlgroup.setSizePolicy(
            QtWidgets.QSizePolicy.Policy.Maximum, QtWidgets.QSizePolicy.Policy.Preferred
        )

        self.scatterplots = [
            pg.ScatterPlotItem(
                size=3,
                pen=pg.mkPen(None),
                brush=pg.mkBrush(255, 0, 0, 200),
                pxMode=True,
            )
            for _ in range(2)
        ]

        self.errorbars = [pg.ErrorBarItem(pen=pg.mkPen(color="red")) for _ in range(2)]
        self.polycurves = [pg.PlotDataItem() for _ in range(2)]
        if initialize_plot_defaults():
            for curve in self.polycurves:
                curve.setPen(pg.getConfigOption("foreground"))
        for i in range(2):
            self.axes[i].addItem(self.scatterplots[i])
            self.axes[i].addItem(self.errorbars[i])
            self.axes[i].addItem(self.polycurves[i])
        self.axes[0].disableAutoRange()

        # Setup time calculation
        self.start_time: float
        self.step_times: list[float]

        # Setup progress bar
        self.progress: QtWidgets.QProgressDialog = QtWidgets.QProgressDialog(self)
        self.pbar: QtWidgets.QProgressBar = QtWidgets.QProgressBar()

        self.progress.setLabelText("Fitting...")
        self.progress.setCancelButtonText("Abort!")
        self.progress.setRange(0, 100)
        self.progress.setMinimumDuration(0)
        self.progress.setBar(self.pbar)
        self.progress.setWindowModality(QtCore.Qt.WindowModality.WindowModal)
        self.progress.setFixedSize(self.progress.size())
        self.progress.canceled.disconnect(self.progress.cancel)  # don't auto close
        self.progress.canceled.connect(self.abort_fit)
        self.progress.setAutoReset(False)
        self.progress.cancel()

        # Setup fitter worker
        # This allows the GUI to remain responsive during fitting so it can be aborted
        self._threadpool = QtCore.QThreadPool(self)
        self._threadpool.setStackSize(
            erlab.interactive.utils._python_thread_stack_size()
        )
        self._fit_task: EdgeFitTask | None = None
        self._fit_closing = False
        self.sigAbortFitting.connect(self._abort_fit_task)

        # Resize roi to data bounds
        eV_span = self._data.eV.values[-1] - self._data.eV.values[0]
        ang_span = (
            self._data[self._along_dim].values[-1]
            - self._data[self._along_dim].values[0]
        )
        x1 = self._data[self._along_dim].values.mean() + ang_span * 0.45
        x0 = self._data[self._along_dim].values.mean() - ang_span * 0.45
        y1 = self._data.eV.values[-1] - eV_span * 0.015
        y0 = y1 - eV_span * 0.3
        self.params_roi.modify_roi(x0, y0, x1, y1)

        # Initialize imagetool variable
        self._itool: QtWidgets.QWidget | None = None

        # Initialize fit result
        self._result: scipy.interpolate.BSpline | xr.Dataset | None = None
        self._accepted_fit: GoldFitOperation | None = None
        self._fit_settings = ExecutionSettings()
        self._model_data: xr.DataArray | None = None
        self._last_shift_coords: bool | None = None
        self._pending_persisted_fit_snapshot: _GoldFitSnapshot | None = None
        self.params_poly.sigParameterChanged.connect(self._model_controls_changed)
        self.params_spl.sigParameterChanged.connect(self._model_controls_changed)
        self.params_roi.sigParameterChanged.connect(self._emit_info_changed)
        self.params_roi.roi.sigRegionChanged.connect(self._emit_info_changed)
        self.params_edge.sigParameterChanged.connect(self._emit_info_changed)
        self.params_poly.sigParameterChanged.connect(self._emit_info_changed)
        self.params_spl.sigParameterChanged.connect(self._emit_info_changed)
        self.params_tab.currentChanged.connect(self._emit_info_changed)
        self.refit_on_source_update_check.toggled.connect(self._emit_info_changed)

        self._reset_history_stack()

    @property
    def data_name(self) -> str:
        return self._argnames["data"]

    @data_name.setter
    def data_name(self, value: str) -> None:
        self._argnames["data"] = value

    def _fit_snapshot(self) -> _GoldFitSnapshot | None:
        if not (hasattr(self, "_edge_center") and hasattr(self, "_edge_stderr")):
            return getattr(self, "_pending_persisted_fit_snapshot", None)
        return _GoldFitSnapshot(
            along_coords=np.asarray(
                self._edge_center[self._along_dim].values, dtype=float
            ).tolist(),
            edge_center=np.asarray(self._edge_center.values, dtype=float).tolist(),
            edge_stderr=np.asarray(self._edge_stderr.values, dtype=float).tolist(),
        )

    def _edge_state_from_widgets(self) -> _GoldEdgeState:
        return _GoldEdgeState.model_validate(dict(self.params_edge.values))

    def _poly_state_from_widgets(self) -> _GoldPolyState:
        return _GoldPolyState.model_validate(dict(self.params_poly.values))

    def _spline_state_from_widgets(self) -> _GoldSplineState:
        return _GoldSplineState.model_validate(dict(self.params_spl.values))

    @property
    def tool_status(self) -> StateModel:
        return self.StateModel(
            schema_version=_GOLDTOOL_STATE_SCHEMA_VERSION,
            data_name=self.data_name,
            roi_limits=self.params_roi.roi_limits,
            edge_values=self._edge_state_from_widgets(),
            poly_values=self._poly_state_from_widgets(),
            spline_values=self._spline_state_from_widgets(),
            tab_index=typing.cast(
                "typing.Literal[0, 1]", self.params_tab.currentIndex()
            ),
            refit_on_source_update=self._can_recalculate(),
            fit_snapshot=self._fit_snapshot(),
            fit_operation=self._accepted_fit,
            fit_options=self._fit_settings.as_dict(),
        )

    @tool_status.setter
    def tool_status(self, status: StateModel) -> None:
        if self._input_owner is not None and (
            status.fit_operation != self._accepted_fit
            or status.fit_snapshot != self._fit_snapshot()
            or status.fit_options != self._fit_settings.as_dict()
        ):
            raise RuntimeError("Cannot replace a managed fit through window settings")
        self._apply_status(status)

    def _apply_status(self, status: StateModel) -> None:
        self.data_name = status.data_name
        same_fit = (
            self._model_data is not None
            and status.fit_operation == self._accepted_fit
            and status.fit_snapshot == self._fit_snapshot()
        )
        if not same_fit:
            self._clear_edge_fit_results()

        with (
            QtCore.QSignalBlocker(self.params_edge),
            QtCore.QSignalBlocker(self.params_poly),
            QtCore.QSignalBlocker(self.params_spl),
            QtCore.QSignalBlocker(self.params_tab),
            QtCore.QSignalBlocker(self.refit_on_source_update_check),
        ):
            self._restore_parameter_group_values(
                self.params_edge, status.edge_values.model_dump(by_alias=True)
            )
            self._restore_parameter_group_values(
                self.params_poly, status.poly_values.model_dump(by_alias=True)
            )
            self._restore_parameter_group_values(
                self.params_spl, status.spline_values.model_dump(by_alias=True)
            )
            self.params_tab.setCurrentIndex(status.tab_index)
            self._set_refit_on_update(status.refit_on_source_update)

        self.params_roi.modify_roi(*self._clamp_roi_limits_to_bounds(status.roi_limits))
        self.params_roi.update_pos()
        self._toggle_step_edge()
        self._sync_spline_lambda_enabled()

        self._accepted_fit = status.fit_operation
        self._fit_settings = ExecutionSettings.from_options(status.fit_options)
        if same_fit:
            self._draw_fit(refit=False, publish=False)
        elif status.fit_snapshot is not None:
            self._restore_or_defer_fit_snapshot(
                status.fit_snapshot, key=self._PERSISTED_FIT_SNAPSHOT_KEY
            )

    def _restore_history_state(self, state: StateModel) -> None:
        model = self._model_data
        self._apply_status(state)
        if self._model_data is not model:
            self._notify_data_changed(
                request=self._calculation_request(execution=self._fit_settings)
            )

    @property
    def tool_data(self) -> xr.DataArray:
        data = self.data
        if data.dims == self._input_dims:
            return data
        return data.transpose(*self._input_dims)

    @property
    def data_corr(self) -> xr.DataArray | None:
        if self._data_corr is None:
            return None
        if (owner := self._input_owner) is None:
            return self._data_corr
        operand = owner.graph.tool_target(owner.uid, "data_corr")
        if operand is None:
            raise ValueError("Missing correction target for the gold fit")
        return owner.graph.read_operand(operand)

    @property
    def preview_imageitem(self) -> pg.ImageItem:
        return self.images[0]

    def _emit_info_changed(self, *_args: typing.Any) -> None:
        self.sigInfoChanged.emit()
        self._write_state()

    @staticmethod
    def _bool_text(value: bool) -> str:
        return "On" if value else "Off"

    @staticmethod
    def _summary_section(title: str, rows: Iterable[tuple[str, str]]) -> str:
        from erlab.utils.formatting import format_html_accent, format_html_table

        normalized_rows = list(rows)
        if not normalized_rows:
            return ""
        return f"<br><b>{title}</b>" + format_html_table(
            [[format_html_accent(key), value] for key, value in normalized_rows]
        )

    def _edge_fit_status_text(self, status: StateModel) -> str:
        if self._fit_task is not None:
            return "Fit running"
        if status.fit_snapshot is None:
            return "Not fit yet"
        if getattr(self, "result", None) is None:
            return "Edge fit available"
        return "Fit available"

    @property
    def info_text(self) -> str:
        from erlab.utils.formatting import format_darr_shape_html

        status = self.tool_status
        edge = status.edge_values.model_dump(by_alias=True)
        mode = "Polynomial" if status.tab_index == 0 else "Spline"
        mode_params = (
            status.poly_values if status.tab_index == 0 else status.spline_values
        ).model_dump(by_alias=True)

        roi_rows = [
            ("Along range", f"{status.roi_limits[0]} to {status.roi_limits[2]}"),
            ("eV range", f"{status.roi_limits[1]} to {status.roi_limits[3]}"),
        ]
        edge_rows = [
            ("Status", self._edge_fit_status_text(status)),
            (
                "T",
                f"{edge['T (K)']} K ({'fixed' if edge['Fix T'] else 'varied'})",
            ),
            ("Bin x / y", f"{edge['Bin x']} / {edge['Bin y']}"),
            ("Resolution", f"{edge['Resolution']} eV"),
            ("Step edge", self._bool_text(bool(edge["Step edge"]))),
            ("Adaptive", self._bool_text(bool(edge["Adaptive"]))),
            (
                "Background above EF",
                "Linear" if bool(edge["Linear"]) else "Constant",
            ),
            ("Method", str(edge["Method"])),
            (
                "Refit after update",
                self._bool_text(status.refit_on_source_update),
            ),
            (
                "Current mode result",
                "Available"
                if getattr(self, "result", None) is not None
                else "Unavailable",
            ),
        ]
        mode_rows: list[tuple[str, str]] = [("Mode", mode)]
        if status.tab_index == 0:
            mode_rows.extend(
                [
                    ("Degree", str(mode_params["Degree"])),
                    ("Scale cov", self._bool_text(bool(mode_params["Scale cov"]))),
                    ("Residuals", self._bool_text(bool(mode_params["Residuals"]))),
                    (
                        "Corrected output",
                        self._bool_text(bool(mode_params["Corrected"])),
                    ),
                    (
                        "Shift coords",
                        self._bool_text(bool(mode_params["Shift coords"])),
                    ),
                ]
            )
        else:
            mode_rows.extend(
                [
                    (
                        "Lambda",
                        "Auto"
                        if bool(mode_params["Auto"])
                        else str(mode_params["lambda"]),
                    ),
                    ("Residuals", self._bool_text(bool(mode_params["Residuals"]))),
                    (
                        "Corrected output",
                        self._bool_text(bool(mode_params["Corrected"])),
                    ),
                    (
                        "Shift coords",
                        self._bool_text(bool(mode_params["Shift coords"])),
                    ),
                ]
            )

        info = f"<b>{self.tool_name}</b>" + format_darr_shape_html(self.tool_data)
        info += self._summary_section("ROI", roi_rows)
        info += self._summary_section("Edge Fit", edge_rows)
        info += self._summary_section("Active Mode", mode_rows)
        return info

    def _clear_edge_fit_results(self) -> None:
        self._pending_persisted_fit_snapshot = None
        self._discard_restore_work(key=self._PERSISTED_FIT_SNAPSHOT_KEY)
        if self._fit_task is not None:
            self._abort_fit_task()
        self._result = self._model_data = None
        self._accepted_fit = None
        self._fit_settings = ExecutionSettings()
        self._last_shift_coords = None
        self.progress.reset()
        self.params_poly.setDisabled(True)
        self.params_spl.setDisabled(True)
        self.params_tab.setDisabled(True)
        self.aw.axes[1].setVisible(False)
        self.aw.hists[1].setVisible(False)
        self.aw.axes[2].setVisible(False)
        self.aw.hists[2].setVisible(False)
        for scatter, errorbar, curve in zip(
            self.scatterplots, self.errorbars, self.polycurves, strict=True
        ):
            scatter.setData(x=np.array([]), y=np.array([]))
            errorbar.setData(
                x=np.array([]), y=np.array([]), height=np.array([], dtype=float)
            )
            curve.setData(x=np.array([]), y=np.array([]))
        with contextlib.suppress(AttributeError):
            del self._edge_center
        with contextlib.suppress(AttributeError):
            del self._edge_stderr
        self._emit_info_changed()

    def _sync_spline_lambda_enabled(self) -> None:
        auto_check = typing.cast("QtWidgets.QCheckBox", self.params_spl.widgets["Auto"])
        self.params_spl.widgets["lambda"].setDisabled(
            auto_check.checkState() == QtCore.Qt.CheckState.Checked
        )

    @staticmethod
    def _restore_parameter_group_values(
        group: erlab.interactive.utils.ParameterGroup,
        values: Mapping[str, typing.Any],
    ) -> None:
        for name, value in values.items():
            if name not in group.widgets:
                logger.debug("Ignoring unknown saved goldtool parameter %r", name)
                continue
            widget = group.widgets[name]
            widget.blockSignals(True)
            try:
                if hasattr(widget, "setValue"):
                    widget.setValue(value)
                elif isinstance(widget, QtWidgets.QAbstractButton):
                    if widget.isCheckable():
                        widget.setChecked(bool(value))
                elif isinstance(widget, QtWidgets.QComboBox):
                    index = widget.findText(str(value))
                    if index < 0:
                        logger.warning(
                            "Ignoring unknown saved goldtool value %r for %r",
                            value,
                            name,
                        )
                        continue
                    widget.setCurrentIndex(index)
            finally:
                widget.blockSignals(False)

    @staticmethod
    def _validate_fit_snapshot(snapshot: _GoldFitSnapshot) -> None:
        if not (
            len(snapshot.along_coords)
            == len(snapshot.edge_center)
            == len(snapshot.edge_stderr)
        ):
            raise ValueError("Saved goldtool fit snapshot has mismatched array lengths")

    def _restore_or_defer_fit_snapshot(
        self, snapshot: _GoldFitSnapshot, *, key: str
    ) -> None:
        self._validate_fit_snapshot(snapshot)
        self._pending_persisted_fit_snapshot = snapshot

        def restore_snapshot() -> None:
            self._restore_fit_snapshot(snapshot)

        self._run_or_defer_restore_work(
            restore_snapshot,
            key=key,
            run_on_show=True,
        )

    def _restore_fit_snapshot(
        self, snapshot: _GoldFitSnapshot, *, model: xr.DataArray | None = None
    ) -> None:
        self._validate_fit_snapshot(snapshot)
        coords = {self._along_dim: np.asarray(snapshot.along_coords, dtype=float)}
        self._install_edge_fit(
            xr.DataArray(
                np.asarray(snapshot.edge_center, dtype=float),
                coords=coords,
                dims=(self._along_dim,),
            ),
            xr.DataArray(
                np.asarray(snapshot.edge_stderr, dtype=float),
                coords=coords,
                dims=(self._along_dim,),
            ),
            restoring=True,
            model=model,
        )

    _GRAPH_STATE_FIELDS: typing.ClassVar[tuple[str, ...]] = (
        "fit_operation",
        "fit_snapshot",
        "fit_options",
        "refit_on_source_update",
    )

    def _restore_graph_calculation(
        self, application: "Application", data_items: "Mapping[str, xr.DataArray]"
    ) -> None:
        if not isinstance(application.operation, GoldFitOperation):
            raise TypeError("Missing recorded gold fit")
        self._accepted_fit = application.operation
        self._fit_settings = application.execution

    @staticmethod
    def _tool_state_json(status: pydantic.BaseModel, exclude: set[str]) -> str:
        return erlab.interactive.utils._model_dump_json(
            status, exclude=exclude | {"fit_snapshot"}
        )

    def _calculation_report(self) -> xr.Dataset | None:
        snapshot = self._fit_snapshot()
        if snapshot is None:
            return None
        return edge_report(
            snapshot.along_coords, snapshot.edge_center, snapshot.edge_stderr
        )

    def _restore_persistence_payload(self, ds: xr.Dataset) -> None:
        required_vars = (
            self._PERSISTED_FIT_ALONG_VAR,
            self._PERSISTED_EDGE_CENTER_VAR,
            self._PERSISTED_EDGE_STDERR_VAR,
        )
        if not all(name in ds for name in required_vars):
            return

        self._restore_or_defer_fit_snapshot(
            _GoldFitSnapshot(
                along_coords=np.asarray(
                    ds[self._PERSISTED_FIT_ALONG_VAR].values, dtype=float
                ).tolist(),
                edge_center=np.asarray(
                    ds[self._PERSISTED_EDGE_CENTER_VAR].values, dtype=float
                ).tolist(),
                edge_stderr=np.asarray(
                    ds[self._PERSISTED_EDGE_STDERR_VAR].values, dtype=float
                ).tolist(),
            ),
            key=self._PERSISTED_FIT_SNAPSHOT_KEY,
        )

    def _flush_restore_work_for_save(self) -> None:
        if self._pending_persisted_fit_snapshot is None:
            super()._flush_restore_work_for_save()
            return
        self._flush_restore_work(skip=(self._PERSISTED_FIT_SNAPSHOT_KEY,))

    def _calculation_inputs(self) -> Mapping[str, xr.DataArray]:
        if self._data_corr is None:
            return {"data": self.tool_data}
        return {"data": self.tool_data, "data_corr": self._data_corr}

    def _persistence_data_items(self) -> Mapping[str, xr.DataArray]:
        items = super()._persistence_data_items()
        if self._data_corr is None:
            return items
        return {**items, "data_corr": self._data_corr}

    def _restore_persistence_data_items(
        self, data_items: Mapping[str, xr.DataArray], ds: xr.Dataset
    ) -> None:
        del ds
        if "data_corr" in data_items:
            self._data_corr = self.validate_update_inputs(
                {"data": self.tool_data, "data_corr": data_items["data_corr"]}
            )["data_corr"]
            self._argnames["data_corr"] = "data_corr"

    def _ensure_serializable_state(self) -> None:
        if (
            self._data_corr is not None
            and "data_corr" not in self._persistence_input_item_keys()
        ):
            raise ValueError(
                "goldtool save/load/duplication is unsupported when `data_corr` "
                "is provided separately"
            )

    @staticmethod
    def _clamp_roi_interval(
        start: float, stop: float, lower: float, upper: float
    ) -> tuple[float, float]:
        lower, upper = min(lower, upper), max(lower, upper)
        available = upper - lower
        lo, hi = min(start, stop), max(start, stop)
        width = hi - lo

        if available <= 0:
            return lower, upper
        if width <= 0 or width >= available:
            return lower, upper

        lo = min(max(lo, lower), upper - width)
        return lo, lo + width

    def _clamp_roi_limits_to_bounds(
        self, roi_limits: tuple[float, float, float, float]
    ) -> tuple[float, float, float, float]:
        x0, x1 = self._clamp_roi_interval(
            roi_limits[0], roi_limits[2], *self.params_roi.max_bounds[::2]
        )
        y0, y1 = self._clamp_roi_interval(
            roi_limits[1], roi_limits[3], *self.params_roi.max_bounds[1::2]
        )
        return x0, y0, x1, y1

    def _make_update_request(self, data: xr.DataArray) -> _GoldUpdateRequest:
        return _GoldUpdateRequest(
            data=data,
            had_fit=self._fit_snapshot() is not None,
            roi_limits=self.params_roi.roi_limits,
            tab_index=self.params_tab.currentIndex(),
            edge_values=self._edge_state_from_widgets(),
            poly_values=self._poly_state_from_widgets(),
            spline_values=self._spline_state_from_widgets(),
            refit=self._can_recalculate(),
        )

    def _apply_update_request(self, request: _GoldUpdateRequest) -> bool:
        with self._history_suppressed():
            self._clear_edge_fit_results()
            self._input_dims = request.data.dims
            self._data = request.data.transpose("eV", ...)
            self._along_dim = str(self._data.dims[1])
            self.aw.set_input(self._data)
            self.aw.axes[0].autoRange()

            roi_rect = self.aw.axes[0].getViewBox().itemBoundingRect(self.aw.images[0])
            self.params_roi.roi.maxBounds = roi_rect
            self.params_roi._x_decimals = erlab.utils.array.effective_decimals(
                self._data[self._along_dim].values
            )
            self.params_roi._y_decimals = erlab.utils.array.effective_decimals(
                self._data.eV.values
            )
            xm, ym, xM, yM = self.params_roi.max_bounds
            for name in ("x0", "x1"):
                spin = typing.cast(
                    "QtWidgets.QDoubleSpinBox", self.params_roi.widgets[name]
                )
                spin.setRange(xm, xM)
                spin.setDecimals(self.params_roi._x_decimals)
            for name in ("y0", "y1"):
                spin = typing.cast(
                    "QtWidgets.QDoubleSpinBox", self.params_roi.widgets[name]
                )
                spin.setRange(ym, yM)
                spin.setDecimals(self.params_roi._y_decimals)
            self.params_roi.modify_roi(
                *self._clamp_roi_limits_to_bounds(request.roi_limits)
            )
            self.params_roi.update_pos()

            with (
                QtCore.QSignalBlocker(self.params_edge),
                QtCore.QSignalBlocker(self.params_poly),
                QtCore.QSignalBlocker(self.params_spl),
                QtCore.QSignalBlocker(self.params_tab),
            ):
                self._restore_parameter_group_values(
                    self.params_edge, request.edge_values.model_dump(by_alias=True)
                )
                self._restore_parameter_group_values(
                    self.params_poly, request.poly_values.model_dump(by_alias=True)
                )
                self._restore_parameter_group_values(
                    self.params_spl, request.spline_values.model_dump(by_alias=True)
                )
                self.params_tab.setCurrentIndex(request.tab_index)
            self._toggle_step_edge()
            self._sync_spline_lambda_enabled()
        self._reset_history_stack()

        if request.had_fit and request.refit:
            self.perform_edge_fit()
            if self._fit_task is None:
                return not self._source_refreshing
            if self._source_refreshing:
                self._defer_source_refresh()
            return False
        return True

    def _bind_calculation_inputs(self, inputs: Mapping[str, xr.DataArray]) -> None:
        if self._fit_task is not None:
            raise ValueError("Cannot register the tool while a fit is running")
        self._data = inputs["data"].transpose("eV", self._along_dim)
        if "data_corr" in inputs:
            self._data_corr = inputs["data_corr"]

    def _show_graph_progress(self, active: bool) -> None:
        self.params_edge.widgets["go"].setDisabled(active)
        self.params_tab.setEnabled(not active and self._model_data is not None)
        if active:
            self.progress.setRange(0, 0)
            if self.isVisible():
                self.progress.show()
        else:
            self.progress.reset()

    def _install_graph_calculation(self, calculation, data, undo) -> None:
        # Preserve drafts for the next explicit fit. They do not participate in
        # the accepted model, even while installing its graph-owned plot.
        previous = dataclasses.replace(
            self._make_update_request(self.tool_data), refit=False
        )
        snapshot = self._fit_snapshot()
        operation, settings, model, result = (
            self._accepted_fit,
            self._fit_settings,
            self._model_data,
            self._result,
        )

        def restore() -> None:
            self._apply_update_request(previous)
            self._accepted_fit, self._fit_settings = operation, settings
            if snapshot is not None:
                self._restore_fit_snapshot(snapshot, model=model)
                self._result = result

        undo.callback(restore)
        self._apply_update_request(
            dataclasses.replace(previous, data=calculation.inputs["data"])
        )
        if calculation.report is not None:
            self._restore_graph_calculation(calculation.application, {})
            report = calculation.report
            coords = {self._along_dim: report[self._PERSISTED_FIT_ALONG_VAR].values}
            self._install_edge_fit(
                xr.DataArray(
                    report[self._PERSISTED_EDGE_CENTER_VAR].values, coords=coords
                ),
                xr.DataArray(
                    report[self._PERSISTED_EDGE_STDERR_VAR].values, coords=coords
                ),
                restoring=True,
                model=data,
            )

    def _update_inputs(self, inputs: Mapping[str, xr.DataArray]) -> bool:
        request = self._make_update_request(inputs["data"])
        if self._source_refreshing:
            previous = dataclasses.replace(request, data=self.tool_data, refit=False)
            target, status = self._data_corr, self.tool_status

            def restore() -> None:
                self._data_corr = target
                self._apply_update_request(previous)
                self._apply_status(status)

            self._retain_before_input_change(status, restore)
        if "data_corr" in inputs:
            self._data_corr = inputs["data_corr"]
            self._argnames["data_corr"] = "data_corr"
        return self._apply_update_request(request)

    def validate_update_inputs(
        self, inputs: Mapping[str, xr.DataArray]
    ) -> Mapping[str, xr.DataArray]:
        data = erlab.interactive.utils.parse_data(inputs["data"])
        if data.ndim != 2 or "eV" not in data.dims:
            raise ValueError("`data` must be a 2D DataArray with an `eV` dimension")
        if "data_corr" in inputs:
            target = erlab.interactive.utils.parse_data(inputs["data_corr"])
            if not set(data.dims).issubset(target.dims):
                raise ValueError(
                    "The correction target must contain both gold dimensions"
                )
            return {"data": data, "data_corr": target}
        return {"data": data}

    def _toggle_step_edge(self) -> None:
        self.params_edge.widgets["Fix T"].setDisabled(
            bool(self.params_edge.values["Step edge"])
        )

    def iterated(self, n: int, *, task: EdgeFitTask | None = None) -> None:
        if task is not None and not self._accept_fit_task_result(task):
            return
        if n == 0:
            self.progress.setLabelText("")
        elif n == 2:
            self.start_time = time.perf_counter()
        elif n > 2:
            step_time_avg = (time.perf_counter() - self.start_time) / (n - 2)
            n_left = self.progress.maximum() - n
            time_left = n_left * step_time_avg
            self.progress.setLabelText(f"{round(time_left)} seconds left...")

        self.progress.setValue(n)
        self.pbar.setFormat(f"{n}/{self.progress.maximum()} finished")

    @property
    def roi_limits_ordered(self) -> tuple[float, float, float, float]:
        """Returns the ordered ROI limits respecting data coordinate directions."""
        x0, y0, x1, y1 = self.params_roi.roi_limits
        if self._data[self._along_dim][-1] < self._data[self._along_dim][0]:
            x0, x1 = x1, x0
        if self._data.eV[-1] < self._data.eV[0]:
            y0, y1 = y1, y0
        return x0, y0, x1, y1

    @QtCore.Slot()
    def perform_edge_fit(self) -> None:
        if self._fit_closing or not erlab.interactive.utils.qt_is_valid(self):
            return
        self.progress.setVisible(True)
        self.params_roi.draw_button.setChecked(False)
        x0, y0, x1, y1 = self.roi_limits_ordered
        params = self.params_edge.values
        selected_along = (
            self._data[self._along_dim]
            .coarsen({self._along_dim: int(params["Bin x"])}, boundary="trim")
            .mean()
            .sel({self._along_dim: slice(x0, x1)})
        )
        selected_eV = (
            self._data.eV.coarsen(eV=int(params["Bin y"]), boundary="trim")
            .mean()
            .sel(eV=slice(y0, y1))
        )
        n_total = len(selected_along)
        if n_total == 0 or selected_eV.size == 0:
            self.progress.reset()
            self._show_empty_fit_selection_warning()
            self._emit_info_changed()
            return
        self.progress.setMaximum(n_total)
        self._abort_fit_task()
        task = self._edge_fit_task()
        self._fit_task = task
        task.signals.sigIterated.connect(self._fit_progress)
        task.signals.sigFinished.connect(self._fit_completed)
        task.signals.sigFailed.connect(self._fit_failed)
        try:
            self._threadpool.start(task)
        except Exception:
            self._handle_fit_failed(traceback.format_exc(), task=task)
            return
        self._emit_info_changed()

    def _edge_fit_task(self) -> EdgeFitTask:
        controls = self._edge_state_from_widgets()
        edge = controls.operation(self._along_dim, self.roi_limits_ordered)
        operation = self._fit_operation(self._current_fit_mode(), edge=edge)
        request = self._calculation_request()
        return EdgeFitTask(
            self._data,
            operation,
            controls.num_cpu,
            inputs=self.active_script_inputs if request is None else (),
            request=request,
        )

    def _show_empty_fit_selection_warning(self) -> None:
        QtWidgets.QMessageBox.warning(
            self,
            "Empty fit selection",
            "The selected goldtool ROI does not contain enough points to fit.",
        )

    @QtCore.Slot()
    def abort_fit(self) -> None:
        if self._input_owner is not None and self._source_refresh_deferred:
            self.abort_source_refresh()
        else:
            self.sigAbortFitting.emit()

    def _accept_fit_task_result(self, task: EdgeFitTask) -> bool:
        if (
            task is not self._fit_task
            or self._fit_closing
            or not erlab.interactive.utils.qt_is_valid(self)
        ):
            return False
        if (
            task.source is not self._data
            or (task.request is None and task.inputs != self.active_script_inputs)
            or not self._request_current(task.request)
        ):
            self._abort_fit_task()
            return False
        return True

    @QtCore.Slot(int)
    def _fit_progress(self, count: int) -> None:
        if (task := self._fit_task) is not None and task.signals is self.sender():
            self.iterated(count, task=task)

    @QtCore.Slot(object, object)
    def _fit_completed(self, center: xr.DataArray, stderr: xr.DataArray) -> None:
        task = self._fit_task
        if task is None or task.signals is not self.sender():
            return
        previous = self.tool_status if task.request is not None else None
        try:
            self.post_fit(center, stderr, task=task)
        except Exception:
            self._abort_calculation(task.request)
            if previous is not None:
                with self._history_suppressed(), QtCore.QSignalBlocker(self):
                    self._apply_status(previous)
            self._handle_fit_failed(traceback.format_exc())

    @QtCore.Slot(str)
    def _fit_failed(self, message: str) -> None:
        if (task := self._fit_task) is not None and task.signals is self.sender():
            self._handle_fit_failed(message, task=task)

    def post_fit(
        self,
        edge_center: xr.DataArray,
        edge_stderr: xr.DataArray,
        *,
        task: EdgeFitTask | None = None,
    ) -> None:
        if task is not None and not self._accept_fit_task_result(task):
            return
        if task is None and (
            self._fit_closing or not erlab.interactive.utils.qt_is_valid(self)
        ):
            return
        if task is not None:
            self._accepted_fit = task.operation
            self._fit_settings = task.settings
        else:
            self._require_standalone()
            # Supplied centers need not come from fitting this reference scan.
            self._accepted_fit = None
            self._fit_settings = ExecutionSettings.capture()
        self._install_edge_fit(
            edge_center, edge_stderr, request=None if task is None else task.request
        )

    def _install_edge_fit(
        self,
        edge_center: xr.DataArray,
        edge_stderr: xr.DataArray,
        *,
        request: "ToolRequest | None" = None,
        restoring: bool = False,
        model: xr.DataArray | None = None,
    ) -> None:
        self._pending_persisted_fit_snapshot = None
        self._discard_restore_work(key=self._PERSISTED_FIT_SNAPSHOT_KEY)
        self.progress.reset()
        self._result = None
        self._model_data = model
        if (
            model is None
            and restoring
            and (self._flushing_restore_work or self._restoring_from_dataset)
        ):
            self._model_data = self._recorded_preview_data()
        self._edge_center = checkpoint_data(edge_center)
        self._edge_stderr = checkpoint_data(edge_stderr)
        self._fit_task = None

        xval = self._edge_center[self._along_dim].values
        yval = self._edge_center.values
        for i in range(2):
            self.scatterplots[i].setData(x=xval, y=yval)
            self.errorbars[i].setData(x=xval, y=yval, height=self._edge_stderr.values)

        self.params_poly.setDisabled(False)
        self.params_spl.setDisabled(False)
        self.params_tab.setDisabled(False)
        if self._model_data is not None:
            self._draw_fit(refit=True, publish=False)
        else:
            self.perform_fit(
                publish=not restoring, request=request, operation=self._accepted_fit
            )
        self._replace_last_state()

    @QtCore.Slot()
    def _abort_fit_task(self) -> None:
        task = self._fit_task
        if task is None:
            if self._source_refresh_deferred:
                self.abort_source_refresh()
            return
        self._fit_task = None
        self._abort_calculation(task.request)
        task.abort_fit()
        self.progress.reset()
        self._emit_info_changed()
        if self._source_refresh_deferred:
            self.abort_source_refresh()

    def _handle_fit_failed(
        self, message: str, *, task: EdgeFitTask | None = None
    ) -> None:
        if task is not None and not self._accept_fit_task_result(task):
            return
        if task is None and (
            self._fit_closing or not erlab.interactive.utils.qt_is_valid(self)
        ):
            return
        self.progress.reset()
        self._fit_task = None
        if task is not None:
            self._abort_calculation(task.request)
        self._emit_info_changed()
        erlab.interactive.utils.MessageDialog.critical(
            self,
            "Fermi Edge Fitting Failed",
            "An error occurred during fitting. See details below.",
            detailed_text=erlab.interactive.utils._format_traceback(message),
        )
        if self._source_refresh_deferred:
            self.abort_source_refresh()

    @property
    def edge_center(self) -> xr.DataArray:
        return self._data_view(self._edge_center)

    @edge_center.setter
    def edge_center(self, value: xr.DataArray) -> None:
        self._require_standalone()
        self._accepted_fit = self._result = self._model_data = None
        self._edge_center = checkpoint_data(value)

    @property
    def edge_stderr(self) -> xr.DataArray:
        return self._data_view(self._edge_stderr)

    @edge_stderr.setter
    def edge_stderr(self, value: xr.DataArray) -> None:
        self._require_standalone()
        self._accepted_fit = self._result = self._model_data = None
        self._edge_stderr = checkpoint_data(value)

    @property
    def result(self) -> "scipy.interpolate.BSpline | xr.Dataset | None":
        """Return the full fit report, rebuilding it on request after a restore."""
        model = self._model_data
        if self._result is None and model is not None:
            if model.attrs["gold_edge_model"] == "spline":
                self._result = erlab.analysis.gold._spline_from_model(model)
            elif self._accepted_fit is not None:
                self._result = self._fit_model(self._accepted_fit)
            elif "gold_edge_method" in model.attrs:
                self._result = self._fit_polynomial(
                    model.sizes["param"] - 1,
                    model.attrs["gold_edge_method"],
                    bool(model.attrs["gold_edge_scale_covar"]),
                )
        if self._input_owner is not None:
            return copy.deepcopy(self._result)
        return self._result

    @result.setter
    def result(self, value: "scipy.interpolate.BSpline | xr.Dataset | None") -> None:
        self._require_standalone()
        self._accepted_fit = self._model_data = None
        self._result = value

    @property
    def edge_func(self) -> Callable:
        """Return the fitted edge as a function of angle."""
        model = self._accepted_model()
        if model.attrs["gold_edge_model"] == "spline":
            # BSpline retains the buffers supplied for its coefficients and knots.
            return erlab.analysis.gold._spline_from_model(model.copy(deep=True))
        return np.polynomial.Polynomial(model.values)

    @property
    def edge_params(self) -> dict[str, typing.Any]:
        """Returns the edge parameters."""
        if self.params_tab.currentIndex() == 0:
            return self.params_poly.values
        return self.params_spl.values

    def _fit_operation(
        self,
        mode: typing.Literal["poly", "spl"],
        *,
        edge: GoldFitOperation | None = None,
    ) -> GoldFitOperation:
        # Edge centers belong to the ROI and EDC controls submitted with Go.
        # Only the polynomial or spline controls change their fitted model.
        base = (
            edge
            or self._accepted_fit
            or self._edge_state_from_widgets().operation(
                self._along_dim, self.roi_limits_ordered
            )
        )
        if mode == "poly":
            poly = self._poly_state_from_widgets()
            return base.model_copy(
                update={
                    "mode": mode,
                    "degree": poly.degree,
                    "scale_covar": poly.scale_cov,
                    "lam": None,
                }
            )
        spline = self._spline_state_from_widgets()
        return base.model_copy(
            update={
                "mode": mode,
                "degree": 4,
                "scale_covar": True,
                "lam": None if spline.auto else spline.lambda_value,
            }
        )

    def _fit_polynomial(
        self, degree: int, method: str, scale_covar: bool
    ) -> xr.Dataset:
        return self._fit_settings.run(
            erlab.analysis.gold.poly_from_edge,
            center=self._edge_center,
            weights=1 / self._edge_stderr,
            degree=degree,
            method=method,
            scale_covar=scale_covar,
            along=self._along_dim,
        )

    def _fit_model(
        self, operation: GoldFitOperation
    ) -> "scipy.interpolate.BSpline | xr.Dataset":
        return self._fit_settings.run(
            operation.fit_model, self._edge_center, self._edge_stderr
        )

    def _model_controls_changed(self, changes: Mapping[str, typing.Any]) -> None:
        if changes.keys() <= {"Corrected", "Residuals", "Shift coords"}:
            if self._model_data is not None:
                self._draw_fit(refit=False, publish=True)
            return
        self.perform_fit()

    def perform_fit(
        self,
        *,
        publish: bool = True,
        request: "ToolRequest | None" = None,
        operation: GoldFitOperation | None = None,
    ) -> None:
        if not hasattr(self, "_edge_center"):
            return
        operation = operation or self._fit_operation(self._current_fit_mode())
        refit = self._model_data is None or (
            publish and operation != self._accepted_fit
        )
        if not refit:
            self._draw_fit(refit=False, publish=publish)
            return
        if publish and request is None:
            request = self._calculation_request(execution=self._fit_settings)
        previous = self._accepted_fit, self._model_data, self._result
        try:
            result = self._fit_model(operation)
            self._model_data = erlab.analysis.gold.edge_model_data(result)
            self._result = result
            if self._accepted_fit is not None:
                self._accepted_fit = operation
            elif operation.mode == "poly":
                # A checkpoint has no scan fit operation. Keep only what is
                # needed to rebuild its report from the supplied centers.
                self._model_data.attrs.update(
                    gold_edge_method=operation.method,
                    gold_edge_scale_covar=int(operation.scale_covar),
                )
            self._draw_fit(refit=True, publish=publish, request=request)
        except Exception:
            self._abort_calculation(request)
            if request is not None:
                self._accepted_fit, self._model_data, self._result = previous
                if self._model_data is not None:
                    self._draw_fit(refit=True, publish=False)
            raise

    def _draw_fit(
        self, *, refit: bool, publish: bool, request: "ToolRequest | None" = None
    ) -> None:
        edgefunc = self.edge_func
        params = self.edge_params
        shift_changed = self._last_shift_coords not in (None, params["Shift coords"])
        self._last_shift_coords = params["Shift coords"]

        for i in range(2):
            xval = self._data[self._along_dim].values
            if i == 1 and params["Residuals"]:
                yval = np.zeros_like(xval)
            else:
                yval = edgefunc(xval)
            self.polycurves[i].setData(x=xval, y=yval)

        xval = self._edge_center[self._along_dim].values
        if params["Residuals"]:
            yval = edgefunc(xval) - self._edge_center.values
        else:
            yval = self._edge_center.values
        self.errorbars[1].setData(x=xval, y=yval)
        self.scatterplots[1].setData(x=xval, y=yval, height=self._edge_stderr)

        self.aw.axes[1].setVisible(True)

        if params["Corrected"] and (
            refit or shift_changed or not self.aw.axes[2].isVisible()
        ):
            corrected = self.corrected
            if corrected.ndim > 2:
                corrected = corrected.mean(
                    [dim for dim in corrected.dims if dim not in self._data.dims]
                )
            self.aw.images[-1].setDataArray(corrected.transpose(*self._data.dims))
        self.aw.axes[2].setVisible(params["Corrected"])
        self.aw.hists[2].setVisible(params["Corrected"])
        # Restoring saved centers only rebuilds the plot of the accepted fit.
        if publish:
            if self._source_refresh_deferred:
                self.finalize_source_refresh()
            elif refit:
                self._notify_data_changed(request=request)
            if shift_changed:
                self._notify_output_settings_changed(
                    self.Output.CORRECTED, GoldShiftEdit(params["Shift coords"])
                )
        self.sigUpdated.emit()

    def _accepted_model(self) -> xr.DataArray:
        self._flush_restore_work(key=self._PERSISTED_FIT_SNAPSHOT_KEY)
        if self._model_data is None:
            if self._result is None:
                raise ValueError("Perform an edge fit first.")
            self._model_data = erlab.analysis.gold.edge_model_data(self._result)
        return self._model_data

    def _graph_preview(self) -> erlab.interactive.utils._ToolPreview | None:
        self._flush_restore_work(key=self._PERSISTED_FIT_SNAPSHOT_KEY)
        if self._model_data is None and self._result is None:
            return None
        # A released snapshot may contain only the fitted centers.
        return erlab.interactive.utils._ToolPreview(
            data=self._accepted_model(),
            settings=self._fit_settings,
            operations=() if self._accepted_fit is None else (self._accepted_fit,),
            report=self._calculation_report(),
        )

    def _graph_output_operations(
        self, output_id: str
    ) -> tuple[GoldEdgeOperation | GoldCorrectionOperation]:
        self._image_output_definition(output_id)
        if output_id == self.Output.EDGE:
            return (GoldEdgeOperation(along=self._along_dim),)
        return (
            GoldCorrectionOperation(
                along=self._along_dim, shift_coords=self.edge_params["Shift coords"]
            ),
        )

    def _graph_output_inputs(self, output_id: str) -> Mapping[str, str]:
        self._image_output_definition(output_id)
        if output_id == self.Output.CORRECTED and self._data_corr is not None:
            return {"target": "data_corr"}
        return {"target": self.primary_input or "data"}

    @property
    def corrected(self) -> xr.DataArray:
        target = self.data_corr
        return self._graph_output_operations(self.Output.CORRECTED)[0].evaluate(
            {
                "data": self._accepted_model(),
                "target": self.tool_data if target is None else target,
            }
        )

    @property
    def edge(self) -> xr.DataArray:
        return self._graph_output_operations(self.Output.EDGE)[0].evaluate(
            {"data": self._accepted_model(), "target": self.tool_data}
        )

    @QtCore.Slot()
    def _save_poly_fit(self) -> None:
        """Save the polynomial fit to a file."""
        result = self.result
        if result is None:
            raise ValueError("No fit result available. Please perform a fit first.")

        erlab.interactive.utils.save_fit_ui(result, parent=self)

    @QtCore.Slot()
    def open_itool(self) -> None:
        tool = self._launch_output_imagetool(output_id=self.Output.CORRECTED)
        if tool is not None:
            self._itool = tool

    @QtCore.Slot()
    def open_edge_itool(self) -> None:
        tool = self._launch_output_imagetool(output_id=self.Output.EDGE)
        if tool is not None:
            self._edge_itool = tool

    def _current_fit_mode(self) -> typing.Literal["poly", "spl"]:
        return "poly" if self.params_tab.currentIndex() == 0 else "spl"

    def _fit_expression(
        self,
        mode: typing.Literal["poly", "spl"] | None = None,
        *,
        input_name: str | None = None,
        return_edge: bool = False,
    ) -> str:
        if mode is None:
            mode = self._current_fit_mode()
        operation = self._fit_operation(mode)
        func = (
            erlab.analysis.gold.poly if mode == "poly" else erlab.analysis.gold.spline
        )
        arg_dict = operation.fit_kwargs()
        if return_edge:
            arg_dict["return_edge"] = True

        source_name = input_name or str(self._argnames["data"])
        return erlab.interactive.utils.generate_code(
            func,
            [f"|{source_name}|"],
            arg_dict,
            module="era.gold",
        )

    def _corrected_expression(
        self,
        mode: typing.Literal["poly", "spl"] | None = None,
        *,
        input_name: str | None = None,
    ) -> str:
        if mode is None:
            mode = self._current_fit_mode()
        match mode:
            case "poly":
                p1 = self.params_poly.values
            case "spl":
                p1 = self.params_spl.values
        corrected_target = (
            (
                "data_corr"
                if "data_corr" in self._persistence_input_item_keys()
                else self._argnames["data_corr"]
            )
            if self._data_corr is not None
            else input_name or self._argnames["data"]
        )
        return erlab.interactive.utils.generate_code(
            erlab.analysis.gold.correct_with_edge,
            args=[f"|{corrected_target}|", "|model_result|"],
            kwargs={"along": self._along_dim, "shift_coords": p1["Shift coords"]},
            module="era.gold",
        )

    def _copy_label(
        self,
        mode: typing.Literal["poly", "spl"],
        *,
        include_corrected: bool | None = None,
    ) -> str:
        return (
            "Fit and correct current data with the polynomial edge model"
            if mode == "poly" and include_corrected
            else "Fit current data with the polynomial edge model"
            if mode == "poly"
            else "Fit and correct current data with the spline edge model"
            if include_corrected
            else "Fit current data with the spline edge model"
        )

    def _current_mode_copy_label(
        self,
        *,
        primary_input: str | None = None,
        data: xr.DataArray | None = None,
    ) -> str:
        del primary_input, data
        return self._copy_label(
            self._current_fit_mode(), include_corrected=self._data_corr is not None
        )

    def _current_mode_copy_assign(
        self,
        *,
        primary_input: str | None = None,
        data: xr.DataArray | None = None,
    ) -> str:
        del primary_input, data
        return "corrected" if self._data_corr is not None else "model_result"

    def _current_mode_corrected_label(
        self,
        *,
        primary_input: str | None = None,
        data: xr.DataArray | None = None,
    ) -> str:
        del primary_input, data
        return self._copy_label(self._current_fit_mode(), include_corrected=True)

    def _current_mode_edge_label(
        self,
        *,
        primary_input: str | None = None,
        data: xr.DataArray | None = None,
    ) -> str:
        del primary_input, data
        model_name = "polynomial" if self._current_fit_mode() == "poly" else "spline"
        return f"Evaluate the current {model_name} edge model"

    def _current_mode_copy_expression(
        self,
        *,
        primary_input: str | None = None,
        data: xr.DataArray | None = None,
    ) -> str:
        del data
        if self._data_corr is not None:
            return self._corrected_expression(
                self._current_fit_mode(),
                input_name=primary_input,
            )
        return self._fit_expression(
            self._current_fit_mode(),
            input_name=primary_input,
        )

    def _current_mode_copy_prelude(
        self,
        *,
        primary_input: str | None = None,
        data: xr.DataArray | None = None,
    ) -> str:
        del data
        if self._data_corr is None:
            return ""
        return "model_result = " + self._fit_expression(
            self._current_fit_mode(),
            input_name=primary_input,
        )

    def _current_mode_corrected_prelude(
        self,
        *,
        primary_input: str | None = None,
        data: xr.DataArray | None = None,
    ) -> str:
        del data
        return "model_result = " + self._fit_expression(
            self._current_fit_mode(),
            input_name=primary_input,
        )

    def _current_mode_corrected_expression(
        self,
        *,
        primary_input: str | None = None,
        data: xr.DataArray | None = None,
    ) -> str:
        del data
        return self._corrected_expression(
            self._current_fit_mode(),
            input_name=primary_input,
        )

    def _current_mode_edge_expression(
        self,
        *,
        primary_input: str | None = None,
        data: xr.DataArray | None = None,
    ) -> str:
        del data
        return self._fit_expression(
            self._current_fit_mode(),
            input_name=primary_input,
            return_edge=True,
        )

    def _corrected_output(self) -> xr.DataArray:
        return self.corrected

    def _edge_output(self) -> xr.DataArray:
        return self.edge

    def to_dataset(self) -> xr.Dataset:
        self._ensure_serializable_state()
        return super().to_dataset()

    def duplicate(self, **kwargs) -> typing.Self:
        self._ensure_serializable_state()
        return super().duplicate(**kwargs)

    def _stop_server(self, *, timeout_ms: int | None = None) -> bool:
        """Stop the fitter thread properly."""
        self._abort_fit_task()
        if timeout_ms is None:
            timeout_ms = self.BACKGROUND_TASK_TIMEOUT_MS
        return self._wait_for_threadpool(
            self._threadpool,
            timeout_ms=timeout_ms,
        )

    def _cancel_background_work(self, *, timeout_ms: int) -> bool:
        return self._stop_server(timeout_ms=timeout_ms)

    def _prepare_close(self, *, timeout_ms: int) -> bool:
        return self._stop_server(timeout_ms=timeout_ms)

    def closeEvent(self, event: QtGui.QCloseEvent | None) -> None:
        """Overridden close event to ensure proper cleanup."""
        self._fit_closing = True
        if not self._prepare_close(timeout_ms=self.BACKGROUND_TASK_TIMEOUT_MS):
            self._fit_closing = False
            logger.warning(
                "Gold fit worker did not stop within timeout; aborting window close"
            )
            if event is not None:
                event.ignore()
            return
        super().closeEvent(event)


class ResolutionFitThread(QtCore.QThread):
    sigFinished = QtCore.Signal(object, float)
    sigTimedOut = QtCore.Signal(float)
    sigErrored = QtCore.Signal(str)
    sigCancelled = QtCore.Signal()

    def __init__(
        self,
        fit_data: xr.DataArray,
        fit_params: dict[str, typing.Any],
        *,
        timeout: float,
        request: "ToolRequest | None" = None,
    ) -> None:
        super().__init__()
        self.request = request
        self.setStackSize(erlab.interactive.utils._python_thread_stack_size())
        self._fit_data = fit_data.copy()
        self._fit_params = dict(fit_params)
        self._execution = (
            request.execution if request is not None else ExecutionSettings.capture()
        )
        self._timeout = timeout
        self._cancel = threading.Event()

    def cancel(self) -> None:
        self._cancel.set()

    def _cancelled(self) -> bool:
        try:
            return self._cancel.is_set() or self.isInterruptionRequested()
        except RuntimeError:
            # The thread wrapper was deleted during shutdown.
            return True

    @QtCore.Slot()
    def run(self) -> None:
        start = time.perf_counter()
        try:
            result = self._execution.run(
                fit_resolution_curve,
                self._fit_data,
                self._fit_params,
                start=start,
                timeout=self._timeout,
                cancelled=self._cancelled,
            )
        except CancelledError:
            self.sigCancelled.emit()
        except TimeoutError:
            self.sigTimedOut.emit(time.perf_counter() - start)
        except Exception:
            self.sigErrored.emit(traceback.format_exc())
        else:
            self.sigFinished.emit(result, time.perf_counter() - start)


class ResolutionTool(erlab.interactive.utils.ToolWindow):
    tool_name = "restool"
    _NO_FIT = ("No fit results", "—", "—", "—", "—")
    _GRAPH_STATE_FIELDS: typing.ClassVar[tuple[str, ...]] = ("refit_on_source_update",)
    COPY_PROVENANCE: typing.ClassVar = (
        erlab.interactive.utils.ToolScriptProvenanceDefinition(
            start_label="Start from current restool input data",
            label="Fit the current averaged edge distribution",
            expression_method="_copy_expression",
            assign="result",
        )
    )

    class StateModel(pydantic.BaseModel):
        data_name: str
        x0: float
        x1: float
        y0: float
        y1: float
        live_fit: bool
        refit_on_source_update: bool = False
        temp: float
        fix_temp: bool
        center: float
        fix_center: bool
        resolution: float
        fix_resolution: bool
        bkg_slope: bool
        method: str
        timeout: float
        max_nfev: int
        use_mev: bool
        results: tuple[str, str, str, str, str]

    def _emit_info_changed(self, *_args: typing.Any) -> None:
        self.sigInfoChanged.emit()

    @property
    def preview_imageitem(self) -> pg.ImageItem:
        return self.image

    @property
    def info_text(self) -> str:
        from erlab.utils.formatting import (
            format_darr_shape_html,
            format_html_accent,
            format_html_table,
        )

        status = self.tool_status
        info: str = f"<b>{self.tool_name}</b>" + format_darr_shape_html(self.tool_data)

        info += "<b>Initial Parameters</b>"

        param_dict: dict[str, str] = {
            "eV range": f"{status.x0} to {status.x1}",
            f"{self.y_dim} range": f"{status.y0} to {status.y1}",
            "<i>T</i>": f"{status.temp} K"
            + f" ({'fixed' if status.fix_temp else 'varied'})",
            "<i>E</i><sub>F</sub>": f"{status.center} eV"
            + f" ({'fixed' if status.fix_center else 'varied'})",
            "Δ<i>E</i>": f"{status.resolution} eV"
            + f" ({'fixed' if status.fix_resolution else 'varied'})",
            "Background above <i>E</i><sub>F</sub>": "linear"
            if status.bkg_slope
            else "constant",
            "Fitting method": status.method,
        }

        info += format_html_table(
            [[format_html_accent(k), v] for k, v in param_dict.items()]
        )

        info += "<br><b>Fit Result</b>"
        info += f"<br>{status.results[0]}"
        result_dict: dict[str, str] = {
            "Temperature": status.results[1],
            "Edge center": status.results[2],
            "Resolution": status.results[3],
            "Reduced chi-squared": status.results[4],
        }
        info += format_html_table(
            [[format_html_accent(k), v] for k, v in result_dict.items()]
        )
        return info

    @property
    def tool_status(self) -> StateModel:
        return self.StateModel(
            data_name=self.data_name,
            x0=self.x0_spin.value(),
            x1=self.x1_spin.value(),
            y0=self.y0_spin.value(),
            y1=self.y1_spin.value(),
            live_fit=self.live_check.isChecked(),
            refit_on_source_update=self._can_recalculate(),
            temp=self.temp_spin.value(),
            fix_temp=self.fix_temp_check.isChecked(),
            center=self.center_spin.value(),
            fix_center=self.fix_center_check.isChecked(),
            resolution=self.res_spin.value(),
            fix_resolution=self.fix_res_check.isChecked(),
            bkg_slope=self.slope_check.isChecked(),
            method=self.method_combo.currentText(),
            timeout=self.timeout_spin.value(),
            max_nfev=self.nfev_spin.value(),
            use_mev=self.mev_check.isChecked(),
            results=(
                self.overview_label.text(),
                self.temp_val.text(),
                self.center_val.text(),
                self.res_val.text(),
                self.redchi_val.text(),
            ),
        )

    @tool_status.setter
    def tool_status(self, status: StateModel) -> None:
        self.data_name: str = status.data_name
        self.live_check.setChecked(False)

        self.x0_spin.setValue(status.x0)
        self.x1_spin.setValue(status.x1)
        self.y0_spin.setValue(status.y0)
        self.y1_spin.setValue(status.y1)
        self.live_check.setChecked(status.live_fit)
        self._set_refit_on_update(status.refit_on_source_update)

        self.temp_spin.setValue(status.temp)
        self.fix_temp_check.setChecked(status.fix_temp)
        self.center_spin.setValue(status.center)
        self.fix_center_check.setChecked(status.fix_center)
        self.res_spin.setValue(status.resolution)
        self.fix_res_check.setChecked(status.fix_resolution)
        self.slope_check.setChecked(status.bkg_slope)
        method_index = LMFIT_METHODS.index(status.method)
        self.method_combo.setCurrentIndex(method_index)
        self.timeout_spin.setValue(status.timeout)
        self.nfev_spin.setValue(status.max_nfev)
        self.mev_check.setChecked(status.use_mev)

        self._show_fit_values(status.results)

    def _show_fit_values(self, results: tuple[str, str, str, str, str]) -> None:
        self.overview_label.setText(results[0])
        self.temp_val.setText(results[1])
        self.center_val.setText(results[2])
        self.res_val.setText(results[3])
        self.redchi_val.setText(results[4])

    @property
    def tool_data(self) -> xr.DataArray:
        return self._data_view(self._data)

    data = tool_data

    _sigTriggerFit = QtCore.Signal()

    def __init__(self, data: xr.DataArray, *, data_name: str | None = None) -> None:
        if (data.ndim != 2) or ("eV" not in data.dims):
            raise ValueError("Data must be 2D and have an 'eV' dimension.")
        super().__init__()
        erlab.interactive.utils.load_ui(
            str(importlib.resources.files(erlab.interactive).joinpath("restool.ui")),
            self,
        )
        self.setWindowTitle("")

        self.refit_on_source_update_check = self._make_refit_control(self.groupBox_2)
        self.refit_on_source_update_check.setToolTip(
            "If checked, rerun the resolution fit after this tool updates from "
            "ImageTool."
        )
        typing.cast("QtWidgets.QGridLayout", self.groupBox_2.layout()).addWidget(
            self.refit_on_source_update_check, 10, 0, 1, 4
        )

        if data.dims.index("eV") != 1:
            data = data.T
        self._data = checkpoint_data(data)

        self.y_dim: str = str(data.dims[0])

        x_coords = data["eV"].values
        y_coords = data[self.y_dim].values

        self._x_range = x_coords.min(), x_coords.max()
        self._y_range = y_coords.min(), y_coords.max()

        self._x_decimals = erlab.utils.array.effective_decimals(x_coords)
        self._y_decimals = erlab.utils.array.effective_decimals(y_coords)

        self.x0_spin.setRange(*self._x_range)
        self.x1_spin.setRange(*self._x_range)
        self.y0_spin.setRange(*self._y_range)
        self.y1_spin.setRange(*self._y_range)
        self.x0_spin.setDecimals(self._x_decimals)
        self.x1_spin.setDecimals(self._x_decimals)
        self.y0_spin.setDecimals(self._y_decimals)
        self.y1_spin.setDecimals(self._y_decimals)
        self.x0_spin.setSingleStep(10 ** -(self._x_decimals - 1))
        self.x1_spin.setSingleStep(10 ** -(self._x_decimals - 1))
        self.y0_spin.setSingleStep(10 ** -(self._y_decimals - 1))
        self.y1_spin.setSingleStep(10 ** -(self._y_decimals - 1))

        self.res_spin.setDecimals(self._x_decimals + 1)
        self.res_spin.setSingleStep(10 ** -(self._x_decimals - 1))
        self.res_spin.setValue(0.002)
        self.center_spin.setRange(*self._x_range)
        self.center_spin.setDecimals(self._x_decimals + 1)
        self.center_spin.setSingleStep(10 ** -(self._x_decimals - 1))

        self.data_name = erlab.interactive.utils._tool_window_argname(
            data_name, "data", func=ResolutionTool.__init__, fallback="data"
        )

        self.plot0 = self.graphics_layout.addPlot(row=0, col=0)
        self.plot1 = self.graphics_layout.addPlot(row=1, col=0)
        self.plot1.setXLink(self.plot0)

        self.image = erlab.interactive.utils.xImageItem(axisOrder="row-major")
        self.image.setDataArray(self._data)
        self.plot0.addItem(self.image)

        edc_color = pg.mkColor(
            pg.getConfigOption("foreground") if initialize_plot_defaults() else "w"
        )
        edc_color.setAlpha(200)
        self.edc_curve = pg.ScatterPlotItem(
            size=3,
            pen=pg.mkPen(None),
            brush=pg.mkBrush(edc_color),
            pxMode=True,
        )
        self.plot1.addItem(self.edc_curve)

        self.edc_fit = pg.PlotDataItem(pen=pg.mkPen("r"))
        self.plot1.addItem(self.edc_fit)

        y_offset = np.mean(self._y_range)
        initial_y_range = (self._y_range - y_offset) * 0.75 + y_offset
        self.y_region = pg.LinearRegionItem(
            values=initial_y_range,
            orientation="horizontal",
            swapMode="block",
            bounds=self._y_range,
        )
        self.y_region.sigRegionChanged.connect(self._y_region_changed)
        self.plot0.addItem(self.y_region)

        x_width = self._x_range[-1] - self._x_range[0]
        initial_x_range = (np.mean(self._x_range), self._x_range[-1] - x_width * 0.04)
        self.x_region = pg.LinearRegionItem(
            values=initial_x_range,
            orientation="vertical",
            swapMode="block",
            bounds=self._x_range,
        )
        self.x_region.sigRegionChanged.connect(self._x_region_changed)
        self.plot1.addItem(self.x_region)

        self.connect_signals()
        self.graphics_layout.setFocus()

        self._result_ds: xr.Dataset | None = None
        self._result_settings: str | None = None
        self._fit_thread: ResolutionFitThread | None = None
        self._fit_closing = False
        self._fit_cancel_requested: bool = False
        self._fit_queued: bool = False
        self._pending_fit_action: Callable[[], None] | None = None
        self._fit_signature_current: tuple[typing.Any, ...] | None = None
        self._fit_signature_displayed: tuple[typing.Any, ...] | None = None
        self._reset_history_stack()

    def sizeHint(self) -> QtCore.QSize:
        return QtCore.QSize(800, 600)

    def _configure_data(self, data: xr.DataArray) -> None:
        if (data.ndim != 2) or ("eV" not in data.dims):
            raise ValueError("Data must be 2D and have an 'eV' dimension.")
        if data.dims.index("eV") != 1:
            data = data.T

        self._data = data
        self.y_dim = str(data.dims[0])

        x_coords = data["eV"].values
        y_coords = data[self.y_dim].values

        self._x_range = x_coords.min(), x_coords.max()
        self._y_range = y_coords.min(), y_coords.max()

        self._x_decimals = erlab.utils.array.effective_decimals(x_coords)
        self._y_decimals = erlab.utils.array.effective_decimals(y_coords)

        self.x0_spin.setRange(*self._x_range)
        self.x1_spin.setRange(*self._x_range)
        self.y0_spin.setRange(*self._y_range)
        self.y1_spin.setRange(*self._y_range)
        self.x0_spin.setDecimals(self._x_decimals)
        self.x1_spin.setDecimals(self._x_decimals)
        self.y0_spin.setDecimals(self._y_decimals)
        self.y1_spin.setDecimals(self._y_decimals)
        self.x0_spin.setSingleStep(10 ** -(self._x_decimals - 1))
        self.x1_spin.setSingleStep(10 ** -(self._x_decimals - 1))
        self.y0_spin.setSingleStep(10 ** -(self._y_decimals - 1))
        self.y1_spin.setSingleStep(10 ** -(self._y_decimals - 1))

        self.res_spin.setDecimals(self._x_decimals + 1)
        self.res_spin.setSingleStep(10 ** -(self._x_decimals - 1))
        self.center_spin.setRange(*self._x_range)
        self.center_spin.setDecimals(self._x_decimals + 1)
        self.center_spin.setSingleStep(10 ** -(self._x_decimals - 1))

        self.image.setDataArray(self._data, update_labels=True)
        self.plot0.autoRange()
        self.x_region.setBounds(self._x_range)
        self.y_region.setBounds(self._y_range)

    def _clear_fit_outputs(self) -> None:
        self._result_ds = None
        self._fit_signature_current = None
        self._fit_signature_displayed = None
        self.edc_fit.setData(x=[], y=[])
        self._show_fit_values(self._NO_FIT)
        self._emit_info_changed()

    @property
    def _x_range_ui(self) -> tuple[float, float]:
        x0 = round(self.x0_spin.value(), self._x_decimals)
        x1 = round(self.x1_spin.value(), self._x_decimals)
        return x0, x1

    @property
    def _y_range_ui(self) -> tuple[float, float]:
        y0 = round(self.y0_spin.value(), self._y_decimals)
        y1 = round(self.y1_spin.value(), self._y_decimals)
        return y0, y1

    @property
    def x_range(self) -> tuple[float, float]:
        """Currently selected x range (eV) for the fit."""
        x0, x1 = self._x_range_ui
        if self._data.eV[-1] < self._data.eV[0]:
            x0, x1 = x1, x0
        return x0, x1

    @property
    def y_range(self) -> tuple[float, float]:
        """Currently selected y range to average EDCs."""
        y0, y1 = self._y_range_ui
        if self._data[self.y_dim][-1] < self._data[self.y_dim][0]:
            y0, y1 = y1, y0
        return y0, y1

    def _fit_running(self) -> bool:
        # A non-None fit thread is considered in-flight, even if Qt has not yet
        # flipped `isRunning()` to True. This avoids replacing/deallocating a
        # just-starting thread.
        return self._fit_thread is not None

    def _cancel_fit(self, *, wait: bool = False, timeout_ms: int | None = 5000) -> bool:
        if self._input_owner is not None and self._source_refresh_deferred:
            self.abort_source_refresh()
            return True
        thread = self._fit_thread
        if thread is not None:
            thread.cancel()
            thread.requestInterruption()
        self._fit_cancel_requested = True
        self._fit_queued = False
        self._pending_fit_action = None
        if wait and thread is not None:
            finished = thread.wait() if timeout_ms is None else thread.wait(timeout_ms)
            if finished:
                self._finalize_fit_thread(thread)
            return finished
        return True

    def closeEvent(self, event: QtGui.QCloseEvent | None) -> None:
        self._fit_closing = True
        if not self._prepare_close(timeout_ms=self.BACKGROUND_TASK_TIMEOUT_MS):
            self._fit_closing = False
            logger.warning(
                "Resolution fit worker did not stop within timeout; "
                "aborting window close"
            )
            if event is not None:
                event.ignore()
            return
        super().closeEvent(event)

    def _cancel_background_work(self, *, timeout_ms: int) -> bool:
        return self._cancel_fit(wait=True, timeout_ms=timeout_ms)

    def _prepare_close(self, *, timeout_ms: int) -> bool:
        return self._cancel_fit(wait=True, timeout_ms=timeout_ms)

    def _graph_preview(self) -> erlab.interactive.utils._ToolPreview | None:
        return self._fit_curve_preview(self._result_ds)

    def _calculation_report(self) -> xr.Dataset | None:
        if self._result_ds is None:
            return None
        return resolution_report(self._result_ds, self._result_settings)

    def _restore_persistence_payload(self, ds: xr.Dataset) -> None:
        prefix = "__resolution_"
        if prefix + "modelfit_best_fit" not in ds:
            return
        report = ds[[name for name in ds if str(name).startswith(prefix)]]
        self._result_ds = report.rename(
            {
                name: str(name).removeprefix(prefix)
                for name in (*report.data_vars, *report.dims)
            }
        )
        self._result_settings = self._result_ds.modelfit_best_fit.attrs.pop(
            "fit_settings"
        )
        self._restore_fit_curve()

    def _restore_fit_curve(self) -> None:
        if self._result_ds is None:
            return
        curve = self._result_ds.modelfit_best_fit
        signature = self._current_fit_signature()
        if self._result_settings == json.dumps(signature):
            self._fit_signature_displayed = signature
            self.edc_fit.setData(x=curve["eV"].values, y=curve.values)

    def _bind_calculation_inputs(self, inputs: Mapping[str, xr.DataArray]) -> None:
        if self._fit_running():
            raise ValueError("Cannot register the tool while a fit is running")
        self._data = inputs["data"]

    def _show_graph_progress(self, active: bool) -> None:
        self.go_btn.setDisabled(active)

    def _install_scan(
        self,
        scan: xr.DataArray,
        state: "ResolutionTool.StateModel",
        result: xr.Dataset | None = None,
        settings: str | None = None,
    ) -> None:
        with self._history_suppressed(), QtCore.QSignalBlocker(self):
            self._configure_data(scan)
            self._clear_fit_outputs()
            self.tool_status = state
            self._update_edc()
            self._result_ds = result
            self._result_settings = settings
            self._restore_fit_curve()
        self._reset_history_stack()

    @classmethod
    def _refitted_status(cls, status, result):
        values = (
            cls._NO_FIT
            if result is None
            else cls._fit_values(result.fit, status.use_mev)
        )
        return status.model_copy(update={"results": values})

    @classmethod
    def _updated_calculation_attrs(cls, attrs, calculation) -> None:
        super()._updated_calculation_attrs(attrs, calculation)
        status = cls.StateModel.model_validate_json(attrs["tool_state"])
        attrs["tool_state"] = cls._tool_state_json(
            cls._refitted_status(status, calculation.result),
            set(cls._GRAPH_STATE_FIELDS),
        )

    def _install_graph_calculation(self, calculation, data, undo) -> None:
        del data
        status = self.tool_status
        undo.callback(
            self._install_scan,
            self._data,
            status,
            self._result_ds,
            self._result_settings,
        )
        result = calculation.result
        self._install_scan(
            calculation.inputs["data"],
            self._refitted_status(status, result),
            None if result is None else result.fit,
            None
            if result is None
            else calculation.report["__resolution_modelfit_best_fit"].attrs[
                "fit_settings"
            ],
        )

    def _update_inputs(self, inputs: Mapping[str, xr.DataArray]) -> bool:
        status = self.tool_status
        refit = self._result_ds is not None and status.refit_on_source_update
        if self._source_refreshing:
            data, result, settings = self._data, self._result_ds, self._result_settings
            self._retain_before_input_change(
                status, lambda: self._install_scan(data, status, result, settings)
            )
        self._install_scan(
            inputs["data"],
            status.model_copy(update={"results": self._NO_FIT}),
        )
        self._notify_data_changed()
        if refit:
            if not self.do_fit():
                return not self._source_refreshing
            if self._source_refreshing:
                self._defer_source_refresh()
            return False
        return True

    def validate_update_inputs(
        self, inputs: Mapping[str, xr.DataArray]
    ) -> Mapping[str, xr.DataArray]:
        data = erlab.interactive.utils.parse_data(inputs["data"])
        if (data.ndim != 2) or ("eV" not in data.dims):
            raise ValueError("Data must be 2D and have an 'eV' dimension.")
        if data.dims.index("eV") != 1:
            data = data.T
        return {"data": data}

    def _update_edc(self) -> None:
        """Calculate averaged EDC and update the plot."""
        self.averaged_edc = self._data.sel({self.y_dim: slice(*self.y_range)}).mean(
            self.y_dim, keep_attrs=True
        )
        self.edc_curve.setData(
            x=self.averaged_edc["eV"].values, y=self.averaged_edc.values
        )
        self._clear_fit_preview()

    def _clear_fit_preview(self) -> None:
        # Keep the previous fit line visible during live refits to avoid flicker.
        if self.live_check.isChecked():
            return
        self._fit_signature_displayed = None
        self.edc_fit.setData(x=[], y=[])

    @property
    def _guessed_params(self) -> "lmfit.Parameters":
        target = self.averaged_edc.sel(eV=slice(*self.x_range))
        return erlab.analysis.fit.models.FermiEdgeModel().guess(
            target, target.eV.values
        )

    @QtCore.Slot()
    def _guess_temp(self) -> None:
        self.temp_spin.setValue(self._guessed_params["temp"].value)

    @QtCore.Slot()
    def _guess_center(self) -> None:
        self.center_spin.setValue(self._guessed_params["center"].value)

    @property
    def fit_params(self) -> dict[str, typing.Any]:
        """Current arguments for :func:`erlab.analysis.gold.quick_fit`."""
        return {
            "eV_range": self.x_range,
            "method": self.method_combo.currentText(),
            "temp": self.temp_spin.value(),
            "resolution": self.res_spin.value(),
            "center": self.center_spin.value(),
            "fix_temp": self.fix_temp_check.isChecked(),
            "fix_center": self.fix_center_check.isChecked(),
            "fix_resolution": self.fix_res_check.isChecked(),
            "bkg_slope": self.slope_check.isChecked(),
        }

    def _fit_failed(self, info_text: str) -> None:
        self.overview_label.setText(
            f'<span style="font-weight:600; color:#ff5555;">{info_text}</span>'
        )
        self._emit_info_changed()

    def _current_fit_signature(self) -> ResolutionFit:
        return ResolutionFit(
            self.y_range,
            **self.fit_params,
            max_nfev=self.nfev_spin.value(),
            timeout=self.timeout_spin.value(),
            options=ExecutionSettings.capture().as_dict(),
        )

    def _invalidate_displayed_fit_if_stale(self) -> tuple[typing.Any, ...]:
        signature = self._current_fit_signature()
        self._fit_signature_current = signature
        if (
            self._fit_signature_displayed is not None
            and self._fit_signature_displayed != signature
        ):
            self._fit_signature_displayed = None
            self.edc_fit.setData(x=[], y=[])
        return signature

    def _queue_fit_action(
        self,
        thread: ResolutionFitThread,
        action: Callable[[], None],
        *,
        allow_when_cancelled: bool = False,
    ) -> None:
        if self._fit_thread is not thread:
            return
        if self._fit_closing or not erlab.interactive.utils.qt_is_valid(self):
            return
        if self._fit_cancel_requested and not allow_when_cancelled:
            return
        self._pending_fit_action = action
        if self._fit_thread is None:
            self._pending_fit_action = None
            action()

    def _finalize_fit_thread(self, thread: ResolutionFitThread) -> None:
        if self._fit_thread is not thread:
            return
        action = self._pending_fit_action
        self._pending_fit_action = None
        self._fit_thread = None
        was_cancelled = self._fit_cancel_requested
        self._fit_cancel_requested = False
        closing = self._fit_closing or not erlab.interactive.utils.qt_is_valid(self)
        restart_started = False
        try:
            if action is not None and not closing:
                action()
            restart_requested = self._fit_queued and not was_cancelled and not closing
            self._fit_queued = False
            if restart_requested:
                restart_started = self._start_fit_worker()
        except Exception:
            self._fit_queued = False
            self._handle_fit_error(traceback.format_exc(), self._fit_signature_current)
        finally:
            if not restart_started:
                if self._source_refresh_deferred:
                    self.abort_source_refresh(resume_pending=not closing)
                else:
                    self._abort_calculation(thread.request)
            thread.deleteLater()

    def _start_fit_worker(self) -> bool:
        if (
            self._fit_thread is not None
            or self._fit_closing
            or not erlab.interactive.utils.qt_is_valid(self)
        ):
            return False

        fit_signature = self._fit_signature_current
        if fit_signature is None:
            fit_signature = self._current_fit_signature()

        thread = ResolutionFitThread(
            self.averaged_edc,
            self.fit_params | {"max_nfev": self.nfev_spin.value()},
            timeout=self.timeout_spin.value(),
            request=self._calculation_request(),
        )
        if hasattr(thread, "setServiceLevel"):
            thread.setServiceLevel(QtCore.QThread.QualityOfService.High)
        thread.finished.connect(lambda thread=thread: self._finalize_fit_thread(thread))

        thread.sigFinished.connect(
            lambda result_ds, fit_time, thread=thread: self._queue_fit_action(
                thread,
                lambda: self._handle_fit_success(
                    result_ds, fit_time, fit_signature, thread.request
                ),
            )
        )
        thread.sigTimedOut.connect(
            lambda elapsed, thread=thread: self._queue_fit_action(
                thread, lambda: self._handle_fit_timeout(elapsed, fit_signature)
            )
        )
        thread.sigErrored.connect(
            lambda message, thread=thread: self._queue_fit_action(
                thread, lambda: self._handle_fit_error(message, fit_signature)
            )
        )
        thread.sigCancelled.connect(
            lambda thread=thread: self._queue_fit_action(
                thread, self._handle_fit_cancelled, allow_when_cancelled=True
            )
        )

        self._fit_thread = thread
        self._fit_cancel_requested = False
        try:
            thread.start()
        except Exception:
            self._fit_thread = None
            with contextlib.suppress(Exception):
                thread.deleteLater()
            self._abort_calculation(thread.request)
            logger.exception("Failed to start resolution fit worker")
            self._fit_failed("Fit failed to start")
            return False
        return True

    def _handle_fit_cancelled(self) -> None:
        return

    def _handle_fit_timeout(
        self, elapsed: float, fit_signature: tuple[typing.Any, ...]
    ) -> None:
        if fit_signature != self._fit_signature_current:
            return
        self._report_failed_fit(f"Fit timed out in {elapsed:.2f} seconds")

    def _handle_fit_error(
        self, message: str, fit_signature: tuple[typing.Any, ...] | None
    ) -> None:
        if fit_signature != self._fit_signature_current:
            return
        self._report_failed_fit("Fit failed")
        logger.error("Error while fitting resolution tool data:\n%s", message)

    def _report_failed_fit(self, text: str) -> None:
        with self._history_suppressed():
            self.live_check.setChecked(False)
            if self._calculation_node is None:
                self._result_ds = None
                self._fit_signature_displayed = None
                self.edc_fit.setData(x=[], y=[])
            self._fit_failed(text)
        self._replace_last_state()

    def _handle_fit_success(
        self,
        result_ds: xr.Dataset,
        fit_time: float,
        fit_signature: tuple[typing.Any, ...],
        request: "ToolRequest | None" = None,
    ) -> None:
        if (
            fit_signature != self._fit_signature_current
            or self._fit_queued
            or not self._request_current(request)
        ):
            return
        with self._history_suppressed(), self._install_calculation(request) as undo:
            if request is not None:
                previous = self._result_ds, self._result_settings
                values = self.tool_status.results

                def restore() -> None:
                    self._result_ds, self._result_settings = previous
                    self._fit_signature_displayed = None
                    self.edc_fit.setData(x=[], y=[])
                    self._show_fit_values(values)
                    self._restore_fit_curve()

                undo.callback(restore)
            self._result_settings = json.dumps(fit_signature)
            self._result_ds = result_ds
            self._fit_signature_displayed = fit_signature
            self.edc_fit.setData(
                x=result_ds["eV"].values, y=result_ds.modelfit_best_fit.values
            )
            self._show_fit_values(
                self._fit_values(result_ds, self.mev_check.isChecked(), fit_time)
            )
        self._replace_last_state()

    @staticmethod
    def _fit_values(
        result_ds: xr.Dataset,
        use_mev: bool,
        fit_time: float = 0.0,
    ) -> tuple[str, str, str, str, str]:
        model = result_ds.modelfit_results.item()
        if model.success:
            overview = (
                '<span style="font-weight:600; color:#32cd32;">'
                f"Fit converged (nfev = {model.nfev})</span>"
            )
        else:
            overview = (
                '<span style="font-weight:600; color:#ff5555;">'
                f"Fit failed in {fit_time:.2f} s (nfev = {model.nfev})</span>"
            )

        def parameter(name: str) -> str:
            factor = 1e3 if name != "temp" and use_mev else 1
            unit = "K" if name == "temp" else ("meV" if use_mev else "eV")
            if getattr(model, "uvars", None) is not None:
                return f"{model.uvars[name] * factor:P} {unit}"
            return f"{model.params[name].value * factor:.4f} {unit}"

        return (
            overview,
            parameter("temp"),
            parameter("center"),
            parameter("resolution"),
            f"{model.redchi:.4f}" if model.redchi is not None else "—",
        )

    @QtCore.Slot()
    def do_fit(self) -> bool:
        """Perform a fit on the averaged EDC and update results."""
        if self._input_owner is not None and self._source_refresh_deferred:
            return False
        self._invalidate_displayed_fit_if_stale()
        if self._fit_running():
            self._fit_queued = True
            return False
        self._fit_queued = False
        try:
            return self._start_fit_worker()
        except Exception:
            logger.exception("Failed to prepare resolution fit worker")
            self._fit_failed("Fit failed to start")
            return False

    def connect_signals(self) -> None:
        self.x0_spin.valueChanged.connect(self._update_region)
        self.x1_spin.valueChanged.connect(self._update_region)
        self.y0_spin.valueChanged.connect(self._update_region)
        self.y1_spin.valueChanged.connect(self._update_region)
        self._x_region_changed()
        self._y_region_changed()  # Set spinbox initial values

        self.go_btn.clicked.connect(self.do_fit)
        self._sigTriggerFit.connect(self.do_fit)
        self.guess_temp_btn.clicked.connect(self._guess_temp)
        self.guess_center_btn.clicked.connect(self._guess_center)
        self.copy_btn.clicked.connect(self.copy_code)

        self.x_region.sigRegionChanged.connect(self._emit_info_changed)
        self.y_region.sigRegionChanged.connect(self._emit_info_changed)
        self.live_check.toggled.connect(self._emit_info_changed)
        self.refit_on_source_update_check.toggled.connect(self._emit_info_changed)
        self.temp_spin.valueChanged.connect(self._emit_info_changed)
        self.fix_temp_check.toggled.connect(self._emit_info_changed)
        self.center_spin.valueChanged.connect(self._emit_info_changed)
        self.fix_center_check.toggled.connect(self._emit_info_changed)
        self.res_spin.valueChanged.connect(self._emit_info_changed)
        self.fix_res_check.toggled.connect(self._emit_info_changed)
        self.slope_check.toggled.connect(self._emit_info_changed)
        self.method_combo.currentTextChanged.connect(self._emit_info_changed)
        self.timeout_spin.valueChanged.connect(self._emit_info_changed)
        self.nfev_spin.valueChanged.connect(self._emit_info_changed)
        self.mev_check.toggled.connect(self._emit_info_changed)
        for signal in (
            self.x_region.sigRegionChanged,
            self.y_region.sigRegionChanged,
            self.live_check.toggled,
            self.refit_on_source_update_check.toggled,
            self.temp_spin.valueChanged,
            self.fix_temp_check.toggled,
            self.center_spin.valueChanged,
            self.fix_center_check.toggled,
            self.res_spin.valueChanged,
            self.fix_res_check.toggled,
            self.slope_check.toggled,
            self.method_combo.currentTextChanged,
            self.timeout_spin.valueChanged,
            self.nfev_spin.valueChanged,
            self.mev_check.toggled,
        ):
            signal.connect(self._write_state)

    def _copy_expression(
        self,
        *,
        primary_input: str | None = None,
        data: xr.DataArray | None = None,
    ) -> str:
        data_name = erlab.interactive.utils.generate_code(
            xr.DataArray.sel,
            args=[],
            kwargs={self.y_dim: slice(*self.y_range)},
            module=primary_input or self.data_name,
        )

        # Check if any parameters are the same as the automatically guessed ones
        params = dict(self.fit_params)
        params_guessed = self._guessed_params
        for k in ("temp", "center", "resolution"):
            if params[k] == params_guessed[k].value:
                del params[k]

        params["plot"] = True

        return erlab.interactive.utils.generate_code(
            erlab.analysis.gold.quick_fit,
            args=[f"|{data_name}|"],
            kwargs=params,
            module="era.gold",
            copy=False,
        )

    @QtCore.Slot()
    def _update_region(self) -> None:
        """Update the region items when the spinboxes are changed."""
        if self._x_range_ui != self.x_region.getRegion():
            self.x_region.setRegion(self._x_range_ui)
        if self._y_range_ui != self.y_region.getRegion():
            self.y_region.setRegion(self._y_range_ui)

    @QtCore.Slot()
    def _x_region_changed(self) -> None:
        """Update the x0 and x1 spinboxes when the region is changed.

        If live fitting is enabled, trigger a fit.
        """
        self.x0_spin.blockSignals(True)
        self.x1_spin.blockSignals(True)

        x0, x1 = self.x_region.getRegion()
        self.x0_spin.setValue(x0)
        self.x1_spin.setValue(x1)

        self.x0_spin.blockSignals(False)
        self.x1_spin.blockSignals(False)

        self.x0_spin.setMaximum(self.x1_spin.value())
        self.x1_spin.setMinimum(self.x0_spin.value())

        self._clear_fit_preview()
        if self.live_check.isChecked() and not self._dataset_restore_in_progress:
            self._sigTriggerFit.emit()

    @QtCore.Slot()
    def _y_region_changed(self) -> None:
        """Update the y0 and y1 spinboxes when the region is changed.

        Also updates the averaged EDC plot.
        If live fitting is enabled, trigger a fit.
        """
        self.y0_spin.blockSignals(True)
        self.y1_spin.blockSignals(True)

        y0, y1 = self.y_region.getRegion()
        self.y0_spin.setValue(y0)
        self.y1_spin.setValue(y1)

        self.y0_spin.blockSignals(False)
        self.y1_spin.blockSignals(False)

        self.y0_spin.setMaximum(self.y1_spin.value())
        self.y1_spin.setMinimum(self.y0_spin.value())

        self._update_edc()
        if self.live_check.isChecked() and not self._dataset_restore_in_progress:
            self._sigTriggerFit.emit()


def goldtool(
    data: xr.DataArray,
    data_corr: xr.DataArray | None = None,
    *,
    data_name: str | None = None,
    execute: bool | None = None,
    **kwargs,
) -> GoldTool:
    """Interactive tool for correcting curved Fermi edges.

    This tool can also be accessed from the right-click context menu of an image plot in
    an ImageTool window.

    Parameters
    ----------
    data
        The data to perform Fermi edge fitting on. Must be a 2D DataArray with an 'eV'
        dimension.
    data_corr
        The data to correct with the edge. Defaults to ``data``.
    data_name
        Name of the data used in generating the code snipped copied to the clipboard.
        Overrides automatic detection.
    **kwargs
        Arguments passed onto `erlab.interactive.utils.AnalysisWindow`.

    """
    if data_name is None:
        try:
            data_name = str(varname.argname("data", func=goldtool, vars_only=False))
        except varname.VarnameRetrievingError:
            data_name = "data"

    with erlab.interactive.utils.setup_qapp(execute):
        win = GoldTool(data, data_corr, data_name=data_name, **kwargs)
        win.show()
        win.raise_()
        win.activateWindow()

    return win


def restool(
    data: xr.DataArray, *, data_name: str | None = None, execute: bool | None = None
) -> ResolutionTool:
    """Interactive tool for precise resolution fitting of EDCs.

    This tool can also be accessed from the right-click context menu of an image plot in
    an ImageTool window.

    Parameters
    ----------
    data
        Data to visualize. Must be a 2D DataArray with an 'eV' dimension.
    data_name
        Name of the data variable in the generated code. If not provided, the name is
        automatically determined.
    """
    if data_name is None:
        try:
            data_name = str(varname.argname("data", func=restool, vars_only=False))
        except varname.VarnameRetrievingError:
            data_name = "data"

    with erlab.interactive.utils.setup_qapp(execute):
        win = ResolutionTool(data, data_name=data_name)
        win.show()
        win.raise_()
        win.activateWindow()

    return win
