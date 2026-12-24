"""Execute one accepted scientific calculation without a window or a Manager."""

from __future__ import annotations

import copy
import time
import typing
from concurrent.futures import CancelledError
from dataclasses import dataclass, replace
from functools import cached_property

import numpy as np
import xarray as xr

import erlab
from erlab._code_trust import execution_capability_allows

if typing.TYPE_CHECKING:
    from collections.abc import Callable, Mapping

    import lmfit

    from erlab._code_trust import CodeTrustEntry
    from erlab._provenance._model import ToolProvenanceOperation
    from erlab._provenance._records import Application, RoutineSource
    from erlab._provenance._settings import ExecutionSettings


def edge_report(along, centers, errors) -> xr.Dataset:
    """Store the measured edge and uncertainties without a fitted callable."""
    dim = "__goldtool_fit_point__"
    return xr.Dataset(
        {
            "__goldtool_fit_along__": (dim, np.asarray(along, dtype=float)),
            "__goldtool_edge_center__": (dim, np.asarray(centers, dtype=float)),
            "__goldtool_edge_stderr__": (dim, np.asarray(errors, dtype=float)),
        }
    )


def fit_resolution_curve(
    curve: xr.DataArray,
    params: Mapping[str, typing.Any],
    *,
    start: float,
    timeout: float,
    cancelled: Callable[[], bool],
) -> xr.Dataset:
    """Fit the averaged EDC and materialize the result on the worker."""
    from erlab._provenance._fit import fit_callback

    with fit_callback(start, timeout, cancelled) as stop:
        return erlab.analysis.gold.quick_fit(curve, **params, iter_cb=stop).load()


class ResolutionFit(typing.NamedTuple):
    """Arguments of the accepted average and energy resolution fit."""

    along: str
    y_range: tuple[float, float]
    eV_range: tuple[float, float]
    method: str
    temp: float
    resolution: float
    center: float
    fix_temp: bool
    fix_center: bool
    fix_resolution: bool
    bkg_slope: bool
    max_nfev: int
    timeout: float
    options: dict[str, bool | str]

    def fit_arguments(self) -> dict[str, typing.Any]:
        params = self._asdict()
        for key in ("along", "y_range", "timeout", "options"):
            del params[key]
        if not self.max_nfev:
            del params["max_nfev"]
        return params

    def run(self, data: xr.DataArray, cancelled: Callable[[], bool]) -> xr.Dataset:
        from erlab._provenance._settings import ExecutionSettings

        if data.ndim != 2 or set(data.dims) != {"eV", self.along}:
            raise ValueError(f"Resolution fitting requires {self.along!r} and 'eV'")
        settings = ExecutionSettings.from_options(self.options)
        curve = settings.run_isolated(
            data.sel({self.along: slice(*self.y_range)}).mean,
            [self.along],
            keep_attrs=True,
        )
        ds = settings.run_local(
            fit_resolution_curve,
            curve,
            self.fit_arguments(),
            start=time.perf_counter(),
            timeout=self.timeout,
            cancelled=cancelled,
        )
        if not ds.modelfit_results.item().success:
            raise ValueError("The energy resolution fit did not converge")
        return ds


def resolution_report(result: xr.Dataset, settings: str | None) -> xr.Dataset:
    """Retain the numerical fit and its settings without a serialized model."""
    report = result.drop_vars("modelfit_results", errors="ignore").copy(deep=False)
    report.modelfit_best_fit.attrs["fit_settings"] = settings
    return report.rename(
        {name: f"__resolution_{name}" for name in (*report.data_vars, *report.dims)}
    )


@dataclass(frozen=True, slots=True)
class CalculationResult:
    """Numerical output only. The graph already owns the operation and operands."""

    data: xr.DataArray
    report: xr.Dataset | None = None
    fit: xr.Dataset | None = None
    # Only a new fit can advance its controls. A reused row has no changes.
    previous_params: tuple[lmfit.Parameters | None, ...] = ()
    processed: xr.DataArray | None = None
    parts: tuple[xr.Dataset, ...] = ()
    secondary: tuple[xr.DataArray, ...] = ()
    auxiliary: tuple[typing.Any, ...] = ()


@dataclass(frozen=True)
class Calculation:
    """An isolated worker input with no reference to any live graph or widget."""

    inputs: Mapping[str, xr.DataArray]
    operations: tuple[ToolProvenanceOperation, ...]
    execution: ExecutionSettings
    # Optional, private numerical results for the *same* revision of each input.
    # Dropping them can change latency only. They never carry a recipe.
    previous: tuple[ToolProvenanceOperation, tuple[xr.Dataset, ...]] | None = None

    def __post_init__(self) -> None:
        if not self.operations:
            raise ValueError("This run has no native operation")
        if len(self.operations) > 1:
            from erlab._provenance._operations import (
                BoxcarFilterOperation,
                FillNaOperation,
                GaussianFilterOperation,
                ImageDerivativeOperation,
                UniformInterpolationOperation,
            )

            allowed = (
                BoxcarFilterOperation,
                FillNaOperation,
                GaussianFilterOperation,
                UniformInterpolationOperation,
            )
            if type(self.operations[-1]) is not ImageDerivativeOperation or not all(
                type(step) in allowed for step in self.operations[:-1]
            ):
                raise ValueError("Invalid derivative preprocessing")

    def processed_input(self) -> xr.DataArray:
        """Recreate the display input without rerunning a selection or derivative."""
        from erlab._provenance._model import operation_context
        from erlab._provenance._records import apply_operation

        data = self.inputs["data"]
        if data.chunks is not None:
            data = data.compute()
        for step in self.operations[:-1]:
            with operation_context(step):
                data = apply_operation(step, data, self.execution)
        return data

    def edited(
        self,
        accepted: Application,
        parts: tuple[xr.Dataset, ...],
        read_report: Callable[[], xr.Dataset | None],
    ) -> Calculation:
        """Reuse numerical work only for an edit on exactly the accepted inputs."""
        from erlab._provenance._operations import FitRowsOperation, GoldFitOperation

        old, current = accepted.operation, self.operations[-1]
        if (
            type(old) is FitRowsOperation
            and type(current) is FitRowsOperation
            and parts
        ):
            return replace(self, previous=(old, parts))
        if (
            type(old) is GoldFitOperation
            and type(current) is GoldFitOperation
            and old != current
            and old.edge_kwargs() == current.edge_kwargs()
        ):
            # The edge centers and uncertainties are numerical operands.
            # All fit instructions still come from the two operations.
            report = read_report()
            if report is not None:
                return replace(
                    self, execution=accepted.execution, previous=(old, (report,))
                )
        return self

    @cached_property
    def secondary_steps(self) -> tuple[tuple[str, ToolProvenanceOperation], ...]:
        """Identify the other arrays from this run before interpreting any result."""
        from erlab._provenance._operations import RemoveMeshOperation

        op = self.operations[-1]
        # The full MeshTool calculation also publishes the extracted mesh.
        # A request for the mesh alone is an ordinary single output call.
        if type(op) is RemoveMeshOperation and op.selected_output == "corrected":
            return ((op.secondary_id, op.model_copy(update={"output": "mesh"})),)
        return ()

    @property
    def synchronous(self) -> bool:
        from erlab._provenance._operations import GoldFitOperation

        operation = self.operations[-1]
        if type(operation) is GoldFitOperation and self.previous is not None:
            # Only the model through the fitted edge positions has changed.
            return True
        return not self.needs_worker(operation)

    @staticmethod
    def needs_worker(operation: ToolProvenanceOperation) -> bool:
        """Keep costly recorded steps off the GUI thread after the editor closes."""
        from erlab._provenance._operations import (
            DenoiseOperation,
            FitRowsOperation,
            GoldFitOperation,
            ModelFitOperation,
            ResolutionOperation,
        )

        return type(operation) in (
            DenoiseOperation,
            GoldFitOperation,
            ModelFitOperation,
            FitRowsOperation,
            ResolutionOperation,
        )

    @cached_property
    def code_entries(self) -> tuple[CodeTrustEntry, ...]:
        from erlab._provenance._trust import selection_code_trust_entries

        return selection_code_trust_entries(
            self.operations, location_prefix="workspace/provenance"
        )

    def run(
        self,
        cancelled: Callable[[], bool],
        *,
        authorization: object | None = None,
        routine_source: RoutineSource | None = None,
        parallel_obj: typing.Any = None,
        n_jobs: int = 1,
    ) -> CalculationResult:
        from erlab._provenance._calls import CallOperation
        from erlab._provenance._model import _SourceViewOperation, operation_context
        from erlab._provenance._operations import (
            FitRowsOperation,
            GoldFitOperation,
            ImageDerivativeOperation,
            RemoveMeshOperation,
            ResolutionOperation,
        )
        from erlab._provenance._records import apply_operation

        if cancelled():
            raise CancelledError
        if not execution_capability_allows(authorization, self.code_entries):
            raise PermissionError("The recorded fit requires approval")
        operation = self.operations[-1]
        if type(operation) is RemoveMeshOperation and self.secondary_steps:
            with operation_context(operation):
                corrected, mesh, shift, original_fft, corrected_fft, _, mask = (
                    self.execution.run_isolated(
                        operation.invocation(full_output=True).evaluate, self.inputs
                    )
                )
                return CalculationResult(
                    corrected,
                    secondary=(mesh,),
                    auxiliary=(shift, original_fft, corrected_fft, mask),
                )
        if type(operation) is _SourceViewOperation:
            return CalculationResult(operation.apply(self.inputs["data"]))
        if type(operation) is ResolutionOperation:
            with operation_context("Fit resolution"):
                return operation.calculate(self.inputs, cancelled)
        if type(operation) is FitRowsOperation:
            with operation_context("Fit rows"):
                return operation.calculate(
                    self.inputs, cancelled, self.previous, authorization=authorization
                )
        if type(operation) is ImageDerivativeOperation:
            data = self.processed_input()
            with operation_context(operation):
                return CalculationResult(
                    apply_operation(operation, data, self.execution), processed=data
                )
        if type(operation) is GoldFitOperation:
            with operation_context(operation):
                if self.previous is not None:
                    (edge,) = self.previous[1]
                    axis = {operation.along: edge["__goldtool_fit_along__"].values}
                    centers = xr.DataArray(
                        edge["__goldtool_edge_center__"].values, coords=axis
                    )
                    errors = xr.DataArray(
                        edge["__goldtool_edge_stderr__"].values, coords=axis
                    )
                else:
                    data = self.inputs["data"]
                    if operation.bin_size != (1, 1):
                        # Only binning needs xarray's numerical backend. The
                        # host keeps the fit pool for progress and cancellation.
                        data, temp = self.execution.run_isolated(
                            erlab.analysis.gold._prepare_edge,
                            data,
                            operation.along,
                            operation.bin_size,
                            operation.temp,
                            operation.use_step_edge,
                        )
                        operation = operation.model_copy(
                            update={"temp": temp, "bin_size": (1, 1)}
                        )
                    centers, errors = self.execution.run_local(
                        operation.fit_edge,
                        data,
                        cancelled=cancelled,
                        parallel_obj=parallel_obj,
                        n_jobs=n_jobs if parallel_obj is None else None,
                    )
                model = self.execution.run_local(operation.fit_model, centers, errors)
                return CalculationResult(
                    erlab.analysis.gold.edge_model_data(model),
                    edge_report(centers[operation.along], centers, errors),
                    auxiliary=(centers, errors, model),
                )
        if len(self.operations) == 1 and isinstance(operation, CallOperation):
            with operation_context(operation):
                data = apply_operation(
                    operation,
                    self.inputs["data"],
                    self.execution,
                    inputs={k: v for k, v in self.inputs.items() if k != "data"},
                    authorization=authorization if self.code_entries else None,
                    routine_source=routine_source,
                ).compute()
                if cancelled():
                    raise CancelledError
                return CalculationResult(data)
        raise ValueError("This checkpoint needs an explicit calculation in the tool")


@typing.final
class CompletedCalculation:
    """A standalone native calculation that can be attached without a second run.

    An external result can be imported as data. Only a calculation that ran here
    can contribute a producer. The editor never supplies the accepted values.
    """

    def __init__(
        self,
        data: xr.DataArray,
        operation: ToolProvenanceOperation,
        execution: ExecutionSettings,
        *,
        cancelled: Callable[[], bool] = lambda: False,
        parallel_obj: typing.Any = None,
        n_jobs: int = 1,
        previous: CompletedCalculation | None = None,
    ) -> None:
        from erlab._provenance._checkpoint import protected_data
        from erlab._provenance._operations import (
            DenoiseOperation,
            GoldFitOperation,
            RemoveMeshOperation,
            ResolutionOperation,
        )

        if type(operation) not in (
            DenoiseOperation,
            GoldFitOperation,
            RemoveMeshOperation,
            ResolutionOperation,
        ):
            raise TypeError("Expected a standalone native calculation")
        self._operation = copy.deepcopy(operation)
        self._data = protected_data(data)
        self._execution = execution
        work = Calculation({"data": self._data}, (self._operation,), execution)
        if previous is not None:
            from erlab._provenance._records import Application

            previous._check_input(self._data)
            accepted = Application(
                previous._operation, (("data", "data"),), previous._execution
            )
            work = work.edited(accepted, (), lambda: previous._result.report)
            self._execution = work.execution
        self._result = work.run(cancelled, parallel_obj=parallel_obj, n_jobs=n_jobs)

    @property
    def operation(self) -> ToolProvenanceOperation:
        return copy.deepcopy(self._operation)

    @property
    def execution(self) -> ExecutionSettings:
        return self._execution

    def _check_input(self, data: xr.DataArray) -> None:
        from erlab._provenance._checkpoint import same_input
        from erlab._provenance._operations import GoldFitOperation, ResolutionOperation

        if isinstance(self._operation, GoldFitOperation | ResolutionOperation):
            # These two operations identify their axes by name. Their editors
            # display the energy axis in a fixed orientation.
            data = data.transpose(*self._data.dims)
        if not same_input(data, self._data):
            raise ValueError("The calculation belongs to a different input")

    def view(self) -> CalculationResult:
        from erlab._provenance._checkpoint import protected_data

        result = self._result
        return replace(
            result,
            data=protected_data(result.data),
            report=None if result.report is None else result.report.copy(deep=True),
            fit=None if result.fit is None else result.fit.copy(deep=True),
            secondary=tuple(protected_data(data) for data in result.secondary),
            auxiliary=copy.deepcopy(result.auxiliary),
        )

    def accept(self, work: Calculation) -> CalculationResult:
        if work.operations != (self._operation,) or work.execution != self._execution:
            raise ValueError("The calculation settings have changed")
        self._check_input(work.inputs["data"])
        return self.view()
