"""Execute one accepted scientific calculation without a window or a Manager."""

from __future__ import annotations

import json
import time
import typing
from concurrent.futures import CancelledError
from dataclasses import dataclass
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

    def run(self, data: xr.DataArray, cancelled: Callable[[], bool]) -> xr.Dataset:
        from erlab._provenance._settings import ExecutionSettings

        (along,) = [dim for dim in data.dims if dim != "eV"]
        params = self._asdict()
        for key in ("y_range", "timeout", "options"):
            del params[key]
        settings = ExecutionSettings.from_options(self.options)
        curve = settings.run(
            data.sel({along: slice(*self.y_range)}).mean, [along], keep_attrs=True
        )
        ds = settings.run(
            fit_resolution_curve,
            curve,
            params,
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
    # Let the editor distinguish an unchanged fitted value from a draft.
    previous_params: tuple[lmfit.Parameters, ...] = ()


@dataclass(frozen=True)
class Calculation:
    """An isolated worker input with no reference to any live graph or widget."""

    inputs: Mapping[str, xr.DataArray]
    operations: tuple[ToolProvenanceOperation, ...]
    execution: ExecutionSettings
    report: xr.Dataset | None

    def __post_init__(self) -> None:
        if not self.operations and self.report is None:
            raise ValueError(
                "This checkpoint needs an explicit calculation in the tool"
            )

    @staticmethod
    def needs_worker(operation: ToolProvenanceOperation) -> bool:
        """Keep costly recorded steps off the GUI thread after the editor closes."""
        from erlab._provenance._operations import (
            DenoiseOperation,
            GoldFitOperation,
            ModelFitOperation,
        )

        return isinstance(
            operation, DenoiseOperation | GoldFitOperation | ModelFitOperation
        )

    @cached_property
    def _fit_payload(self) -> xr.DataArray | None:
        """Select the same saved result for code review and refitting."""
        if self.report is None:
            return None
        from erlab._provenance._fit import FIT_CURVE, FIT_ROWS

        keys = self.report.data_vars.keys() & {FIT_CURVE, FIT_ROWS}
        if len(keys) > 1:
            raise ValueError("Cannot refit an ambiguous fit report")
        return self.report[keys.pop()].compute() if keys else None

    @cached_property
    def code_entries(self) -> tuple[CodeTrustEntry, ...]:
        from erlab._provenance._trust import selection_code_trust_entries

        entries = selection_code_trust_entries(
            self.operations, location_prefix="workspace/provenance"
        )
        if self._fit_payload is not None:
            from erlab._provenance._fit import fit_code_entry

            if (entry := fit_code_entry(self._fit_payload.values)) is not None:
                return (*entries, entry)
        return entries

    def run(
        self, cancelled: Callable[[], bool], *, authorization: object | None = None
    ) -> CalculationResult:
        from erlab._provenance._calls import CallOperation
        from erlab._provenance._model import operation_context
        from erlab._provenance._operations import GoldFitOperation, ModelFitOperation
        from erlab._provenance._records import operation_call

        if cancelled():
            raise CancelledError
        if not execution_capability_allows(authorization, self.code_entries):
            raise PermissionError("The recorded fit requires approval")
        operation = self.operations[-1] if self.operations else None
        if (
            self.report is None
            and len(self.operations) == 1
            and isinstance(operation, CallOperation)
        ):
            with operation_context(operation):
                call, settings = operation_call(operation, self.execution)
                if isinstance(call, ModelFitOperation):
                    invocation = call.invocation(authorization=authorization)
                    run = settings.run_isolated if self.code_entries else settings.run
                    data = run(invocation.evaluate, self.inputs)
                else:
                    data = settings.run(
                        typing.cast("CallOperation", call).evaluate, self.inputs
                    )
                data = data.compute()
                if cancelled():
                    raise CancelledError
                return CalculationResult(data)
        if self.report is not None and isinstance(operation, GoldFitOperation):
            with operation_context(operation):
                centers, errors = self.execution.run(
                    operation.fit_edge, self.inputs["data"], cancelled=cancelled
                )
                model = self.execution.run(operation.fit_model, centers, errors)
                return CalculationResult(
                    erlab.analysis.gold.edge_model_data(model),
                    edge_report(centers[operation.along], centers, errors),
                )
        if self.report is not None:
            if operation is None and "__resolution_modelfit_best_fit" in self.report:
                signature = self.report["__resolution_modelfit_best_fit"].attrs[
                    "fit_settings"
                ]
                settings = ResolutionFit(*json.loads(signature))
                with operation_context("Energy resolution"):
                    result = settings.run(self.inputs["data"], cancelled)
                return CalculationResult(
                    result.modelfit_best_fit,
                    resolution_report(result, signature),
                    result,
                )
            if self._fit_payload is not None and (
                operation is None or isinstance(operation, ModelFitOperation)
            ):
                from erlab._provenance._fit import refit

                with operation_context(operation or "Fit"):
                    # Deserialize custom fits in the same private interpreter as
                    # the fit itself. The caller retains the approval and cancellation.
                    run = (
                        self.execution.run_isolated
                        if self.code_entries
                        else self.execution.run
                    )
                    return CalculationResult(
                        *run(
                            refit,
                            self.inputs,
                            self._fit_payload,
                            operation,
                            cancelled=cancelled,
                        )
                    )
        raise ValueError("This checkpoint needs an explicit calculation in the tool")
