"""Sparse fit instructions. A report is never an operand."""

from __future__ import annotations

import graphlib
import json
import textwrap
import typing
from concurrent.futures import CancelledError
from dataclasses import replace

import pydantic
import xarray as xr

from erlab._provenance._calculation import ResolutionFit  # noqa: TC001
from erlab._provenance._model import (
    DerivationEntry,
    ProvenanceHashable,
    ProvenanceMapping,
    ToolProvenanceOperation,
)
from erlab._provenance._operations._core import (
    ModelFitOperation,
    _ModelFitParameterSpec,
)
from erlab._provenance._settings import ExecutionSettings

if typing.TYPE_CHECKING:
    from collections.abc import Callable, Collection, Mapping

    import lmfit

    from erlab._code_trust import CodeTrustEntry
    from erlab._provenance._calculation import Calculation, CalculationResult
    from erlab._provenance._calls import Call


class FitRow(pydantic.BaseModel):
    """The settings submitted for a single curve."""

    model_config = pydantic.ConfigDict(frozen=True, extra="forbid")
    index: int = pydantic.Field(ge=0)
    domain: tuple[float, float] | None
    timeout: float = pydantic.Field(ge=0)
    iterations: int = pydantic.Field(default=1, ge=1)
    fit_dim: ProvenanceHashable
    model: str | tuple[str, str]
    model_kwargs: ProvenanceMapping = pydantic.Field(default_factory=dict)
    parameters: dict[str, _ModelFitParameterSpec] = pydantic.Field(min_length=1)
    method: str = pydantic.Field(min_length=1)
    max_nfev: int | None = pydantic.Field(default=None, gt=0)
    normalize: bool = False
    scale_covar: bool = True
    execution_options: dict[str, bool | str] | None = pydantic.Field(
        default=None, exclude_if=lambda value: value is None
    )
    # Empty for explicit settings, one index for Previous, two for Extrapolate.
    seeds: tuple[int, ...] = pydantic.Field(default=(), max_length=2)

    def starting_values(
        self, values: Mapping[str, typing.Any]
    ) -> dict[str, typing.Any]:
        params = {name: spec.argument() for name, spec in self.parameters.items()}
        if values:
            for name, spec in self.parameters.items():
                if spec.expr is None:
                    value = values[name]
                    original = params[name]
                    params[name] = (
                        dict(original, value=value)
                        if isinstance(original, dict)
                        else value
                    )
        return params

    def statement(
        self, fits: str, curve: str, weight: str | None, seeds: tuple[int, ...]
    ) -> str:
        """Build one fit using only recorded settings and earlier fits."""
        from erlab._provenance._calls import Call, InputRef

        refs = {"data": curve}
        values = {}
        for key, spec in self.parameters.items() if seeds else ():
            if spec.expr is not None:
                continue
            value = InputRef(f"start_{key}")
            prior = [
                f"{fits}[{i}].modelfit_results.item().params[{key!r}].value"
                for i in seeds
            ]
            refs[value.slot] = (
                prior[0] if len(prior) == 1 else f"2 * {prior[0]} - {prior[1]}"
            )
            values[key] = value
        kwargs = {
            "model": self._model_call(),
            "method": self.method,
            "scale_covar": self.scale_covar,
            "params": self.starting_values(values),
        }
        if self.max_nfev is not None:
            kwargs["max_nfev"] = self.max_nfev
        if weight is not None:
            refs["weights"] = weight
            kwargs["weights"] = InputRef("weights")
        call = Call.method("xlm.modelfit", args=(self.fit_dim,), kwargs=kwargs)
        return (
            f"{fits}[{self.index}] = {call.expression(refs, multiline=True)}.compute()"
        )

    def code_entries(self, base: str) -> tuple[CodeTrustEntry, ...]:
        from erlab._provenance._fit_code_trust import (
            lmfit_model_code_entry,
            lmfit_parameter_expression_entries,
        )

        entries = []
        if isinstance(self.model, tuple):
            reference, serialized = self.model
            model = lmfit_model_code_entry(
                serialized,
                feature="erlab.fit.serialized-model",
                location=f"{base}/model",
                model_reference=reference,
            )
            if model is not None:
                entries.append(model)
        entries.extend(
            lmfit_parameter_expression_entries(
                (
                    (name, spec.expr)
                    for name, spec in self.parameters.items()
                    if spec.expr
                ),
                feature="erlab.fit.parameter-expression",
                location_prefix=f"{base}/parameters",
            )
        )
        return tuple(entries)

    def evaluate(
        self,
        operands: Mapping[str, xr.DataArray],
        weighting: str | None,
        values: Mapping[str, float],
        cancelled: Callable[[], bool],
        authorization: object | None,
        *,
        token: tuple[str, tuple[int, ...], str] | None = None,
    ) -> tuple[xr.Dataset, lmfit.Parameters]:
        from erlab._code_trust import execution_capability_allows
        from erlab._provenance import _fit
        from erlab.analysis.fit import _serialization as serialization

        entries = self.code_entries("operation")
        if not execution_capability_allows(authorization, entries):
            raise PermissionError("The recorded fit requires approval")
        coord = self.fit_dim
        if isinstance(self.model, str):
            model = self._model_call().evaluate({})
            serialized = serialization.dumps_model(model)
            state = (
                serialization.inspect_model_reference(json.loads(serialized)),
                serialized,
            )
        else:
            model = None
            state = self.model
        config = {
            "model": state,
            "coordinate": str(coord),
            "domain": self.domain,
            "weighting": weighting,
            "weighting_values": token,
            "method": self.method,
            "max_nfev": self.max_nfev or 0,
            "timeout": self.timeout,
            "normalize_mean": self.normalize,
            "scale_covar": self.scale_covar,
        }
        initial_params = self.starting_values(values)
        for iteration in range(self.iterations):
            if cancelled():
                raise CancelledError
            args = (operands["data"], coord, model, initial_params, config, operands)
            if entries:
                from erlab.extensions._routine import run_stored_python

                # Cancellation stops the process. The fit checks its timeout.
                ds = run_stored_python(
                    ExecutionSettings.from_options(self.execution_options or {}),
                    _fit._fit_again,
                    *args,
                    cancelled=cancelled,
                )
            else:
                ds = _fit._fit_again(*args, cancelled=cancelled)
            numerical = ds.modelfit_results.item()
            if not iteration:
                # A seeded curve starts at the preceding result, while the
                # editor can still display the requested starting values.
                before = numerical.init_params.copy()
                if self.seeds:
                    for name, spec in self.parameters.items():
                        if spec.expr is None:
                            before[name].value = spec.value
            initial_params = numerical.params.copy()
        ds.attrs.update(
            __figure_fit_captured__=1,
            __figure_fit_configuration__=json.dumps(config),
        )
        return ds, before

    def _model_call(self) -> Call:
        from erlab._provenance._calls import Call
        from erlab.analysis.fit import models

        if not isinstance(self.model, str):
            raise TypeError("A custom model needs its Python definition")
        return Call.function(
            getattr(models, self.model),
            kwargs=typing.cast("dict[str, typing.Any]", self.model_kwargs),
        )

    @pydantic.model_validator(mode="after")
    def _validate_row(self) -> typing.Self:
        if isinstance(self.model, str):
            if self.model not in ModelFitOperation.supported_models:
                raise ValueError("Unknown fit model")
        elif self.model_kwargs:
            raise ValueError("A serialized model already contains its settings")
        if any(not isinstance(key, str) for key in self.model_kwargs):
            raise ValueError("Model keyword arguments must have string keys")
        if any(p.has_array_value for p in self.parameters.values()):
            raise ValueError("A single curve requires scalar parameters")
        for name, spec in self.parameters.items():
            if (
                isinstance(spec.minimum, float)
                and isinstance(spec.maximum, float)
                and spec.minimum >= spec.maximum
            ):
                raise ValueError(
                    f"The upper bound for {name!r} must exceed its lower bound"
                )
        if self.execution_options is not None:
            if not self.code_entries("operation"):
                raise ValueError("Only fits with user code can record xarray options")
            ExecutionSettings.from_options(self.execution_options)
        return self


class FitRowsOperation(ToolProvenanceOperation):
    """Fit an explicit set of curves. The plot range can exclude fitted rows."""

    op: typing.Literal["fit_rows"] = "fit_rows"
    row_dim: ProvenanceHashable | None = None
    rows: tuple[FitRow, ...]
    weighting: typing.Literal["weights", "uncertainty"] | None = None

    @pydantic.model_validator(mode="after")
    def _validate_rows(self) -> typing.Self:
        indices = [r.index for r in self.rows]
        if self.row_dim is None and indices != [0]:
            raise ValueError("A single curve requires one set of parameters")
        known = set(indices)
        if not indices or indices != sorted(known):
            raise ValueError("Specify each fitted row once, in index order")
        if len({r.fit_dim for r in self.rows}) != 1:
            raise ValueError("All rows must use the same axes and inputs")
        if any(index not in known for row in self.rows for index in row.seeds):
            raise ValueError("Missing a starting curve")
        self.ordered()
        return self

    def ordered(self) -> tuple[FitRow, ...]:
        rows = {row.index: row for row in self.rows}
        order = graphlib.TopologicalSorter({i: row.seeds for i, row in rows.items()})
        return tuple(rows[i] for i in order.static_order())

    def input_slots(self) -> tuple[str, ...]:
        return () if self.weighting is None else (self.weighting,)

    def derivation_entry(self) -> DerivationEntry:
        if any(not isinstance(row.model, str) for row in self.rows):
            return DerivationEntry(self.derivation_label(), None)
        return super().derivation_entry()

    def derivation_label(self) -> str:
        return "Fit a curve" if len(self.rows) == 1 else f"Fit {len(self.rows)} curves"

    def statement_code(
        self, input_name: str, *, output_name: str, source_name: str | None = None
    ) -> str:
        return self._render(input_name, {}, output_name)

    def _render(
        self,
        source: str,
        inputs: Mapping[str, str],
        output: str,
        reserved: Collection[str] = (),
        *,
        figure: int | None = None,
    ) -> str:
        """Render native rows for a table, a single fitted curve or a figure."""
        taken = {source, output, *inputs.values(), *reserved}

        def name(stem: str) -> str:
            while stem in taken:
                stem += "_"
            taken.add(stem)
            return stem

        axis = self.row_dim
        fits, curve, scale = map(name, ("fitted_rows", "curve", "scale"))
        rows = self.ordered()
        if figure is not None:
            needed = {figure}
            for row in reversed(rows):
                if row.index in needed:
                    needed.update(row.seeds)
            rows = tuple(r for r in rows if r.index in needed)
            if len(rows) != len(needed):
                raise ValueError("This row was not fitted")
        lines = [f"{fits} = {{}}"]
        for row in rows:
            selected = "" if axis is None else f".isel({{{axis!r}: {row.index}}})"
            if row.domain is not None:
                start, stop = row.domain
                selected += f".sel({{{row.fit_dim!r}: slice({start!r}, {stop!r})}})"
            block = [f"{curve} = {source}{selected}.compute()"]
            weight = None
            if row.normalize:
                block.extend(
                    (
                        f"{scale} = float(np.nanmean({curve}.values))",
                        f"if not np.isfinite({scale}) or np.isclose({scale}, 0.0):",
                        f"    {scale} = 1.0",
                        f"{curve} = {curve} / {scale}",
                    )
                )
            if self.weighting is not None:
                name_weight = inputs[self.weighting]
                weight = f"{name_weight}.broadcast_like({source}){selected}.compute()"
                if self.weighting == "uncertainty":
                    if row.normalize:
                        weight = f"({weight} / abs({scale}))"
                    weight = f"1.0 / {weight}"
                elif row.normalize:
                    weight += f" * abs({scale})"
            block.append(row.statement(fits, curve, weight, row.seeds))
            if row.iterations > 1:
                block.append(f"for _ in range({row.iterations - 1}):")
                repeat = row.statement(fits, curve, weight, (row.index,))
                block.append(textwrap.indent(repeat, "    "))
            statement = "\n".join(block)
            if row.execution_options:
                statement = ExecutionSettings.from_options(
                    row.execution_options
                ).wrap_code(statement)
            lines.append(statement)
        if figure is not None:
            lines.append(f"{output} = {fits}[{figure}]")
        elif axis is None:
            lines.append(f"{output} = {fits}[0].modelfit_best_fit")
        else:
            statistic = "statistic_" if axis == "statistic" else "statistic"
            result = "r.rename({'param': 'param_'})" if axis == "param" else "r"
            dim = f"xr.IndexVariable({axis!r}, list({fits}))"
            lines.append(
                f"{output} = (\n"
                f"    xr.concat([\n"
                f"        xr.concat([\n"
                f"            {result}.modelfit_coefficients.reset_coords(drop=True),\n"
                f"            {result}.modelfit_stderr.reset_coords(drop=True),\n"
                f"        ], dim=xr.IndexVariable({statistic!r}, "
                "['value', 'stderr']))\n"
                f"        for r in {fits}.values()\n"
                f"    ], dim={dim}, join='outer')\n"
                f"    .transpose(..., {statistic!r})\n"
                f"    .reindex({{{axis!r}: range({source}.sizes[{axis!r}])}})\n"
                f"    .assign_coords({{{axis!r}: {source}[{axis!r}].variable}})\n"
                f"    .rename('fit_parameters')\n)"
            )
        return "\n".join(lines)

    def _statement_replay_code_with_inputs(
        self,
        input_name: str,
        inputs: Mapping[str, str],
        *,
        output_name: str,
        source_name: str | None = None,
        reserved_names: Collection[str] = (),
    ) -> str:
        return self._render(input_name, inputs, output_name, reserved_names)

    def figure_curve(self, dataset: xr.Dataset, index: int) -> xr.Dataset:
        """Select a saved row by its recorded index, domain and parameter axes."""
        from erlab._provenance import _fit

        if self.row_dim is None:
            return dataset
        row = next(r for r in self.rows if r.index == index)
        curve = dataset.sel({_fit.ROW_INDEX: index}).drop_vars(_fit.ROW_INDEX)
        if row.domain is not None:
            curve = curve.sel({row.fit_dim: slice(*row.domain)})
        if _fit.PARAMETER_AXES in curve:
            axes = json.loads(curve[_fit.PARAMETER_AXES].item())
            curve = curve.drop_vars(_fit.PARAMETER_AXES).sel(axes)
        return curve.drop_vars([_fit.RANGE_MIN, _fit.RANGE_MAX], errors="ignore")

    def figure_code(self, index: int, inputs: Mapping[str, str]) -> str:
        return self._render(inputs["data"], inputs, "result", figure=index)

    def apply(self, data: xr.DataArray) -> xr.DataArray:
        return self.apply_with_inputs(data, {})

    def apply_with_inputs(
        self,
        data: xr.DataArray,
        inputs: Mapping[str, xr.DataArray],
        *,
        authorization: object | None = None,
    ) -> xr.DataArray:
        return self.calculate(
            {**inputs, "data": data}, lambda: False, authorization=authorization
        ).data

    def curve_inputs(
        self, inputs: Mapping[str, xr.DataArray], index: int
    ) -> dict[str, xr.DataArray]:
        axis = self.row_dim
        return {
            name: value.isel({axis: index}) if axis in value.dims else value
            for name, value in inputs.items()
        }

    def calculate(
        self,
        inputs: Mapping[str, xr.DataArray],
        cancelled: Callable[[], bool],
        previous: tuple[ToolProvenanceOperation, tuple[xr.Dataset, ...]] | None = None,
        *,
        authorization: object | None = None,
    ) -> CalculationResult:
        from erlab._code_trust import execution_capability_allows
        from erlab._provenance import _fit
        from erlab._provenance._calculation import CalculationResult
        from erlab._provenance._trust import provenance_operation_code_trust_entries
        from erlab.analysis.fit import _serialization as serialization

        entries = provenance_operation_code_trust_entries(
            self, location_prefix="operation"
        )
        if not execution_capability_allows(authorization, entries):
            raise PermissionError("The recorded fit requires approval")
        data = inputs["data"]
        coord = self.rows[0].fit_dim
        axis = self.row_dim
        expected = {coord} if axis is None else {coord, axis}
        if set(data.dims) != expected or coord == axis:
            raise ValueError("The scan must have the submitted fit axes")
        size = 1 if axis is None else data.sizes[axis]
        if self.rows[-1].index >= size:
            raise ValueError("The scan no longer contains all fitted rows")
        if set(inputs) != {"data", *self.input_slots()}:
            raise ValueError("The fit operands have changed")
        weights = inputs.get("weights")
        if weights is not None:
            _fit._validate_weights_input(data, weights)
        else:
            weights = _fit._validate_uncertainty_input(data, inputs.get("uncertainty"))
        token = _fit.weighting_token(weights)
        reused: dict[int, tuple[FitRow, xr.Dataset]] = {}
        if (
            previous is not None
            and isinstance(previous[0], FitRowsOperation)
            and previous[0].row_dim == self.row_dim
            and previous[0].weighting == self.weighting
        ):
            reused = {
                row.index: (row, ds)
                for row, ds in zip(previous[0].ordered(), previous[1], strict=True)
            }
        params: list[typing.Any] = [None] * size
        results, ranges, initial = [], [], []
        calculated: set[int] = set()
        for row in self.ordered():
            if cancelled():
                raise CancelledError
            index = row.index
            if (
                not calculated.intersection(row.seeds)
                and index in reused
                and row == reused[index][0]
            ):
                ds = reused[index][1]
                fitted = ds.modelfit_results.item()
                # The cached model and its Parameters stay private, including
                # when the new calculation fails during view installation.
                initial.append(None)
                if axis is None:
                    break
                params[index] = fitted.params
                ranges.append(None if row.domain is None else tuple(sorted(row.domain)))
                results.append(ds)
                continue
            calculated.add(index)
            values = {}
            if row.seeds:
                values = params[row.seeds[0]].valuesdict()
                if len(row.seeds) == 2:
                    earlier = params[row.seeds[1]].valuesdict()
                    values = {
                        key: 2 * value - earlier[key] for key, value in values.items()
                    }
            operands = self.curve_inputs(inputs, index)
            ds, before = row.evaluate(
                operands, self.weighting, values, cancelled, authorization, token=token
            )
            initial.append(before)
            numerical = ds.modelfit_results.item()
            if axis is None:
                break
            params[index] = numerical.params
            ranges.append(None if row.domain is None else tuple(sorted(row.domain)))
            results.append(ds.expand_dims({_fit.ROW_INDEX: [index]}))
        if axis is None:
            blob = serialization.serialize_dataset(ds)
            report = xr.Dataset({_fit.FIT_CURVE: ("__ftool_fit_result_bytes__", blob)})
            return CalculationResult(ds.modelfit_best_fit, report, ds, tuple(initial))
        table, combined = _fit.row_output(data, coord, axis, params, results, ranges)
        if axis in data.coords and axis not in combined.dims:
            indices = combined[_fit.ROW_INDEX].values
            combined = combined.assign_coords(
                {axis: (_fit.ROW_INDEX, data[axis].values[indices])}
            )
        blob = serialization.serialize_dataset(combined)
        report = xr.Dataset(
            {
                _fit.FIT_ROWS: (
                    "__ftool_fit_results_bytes__",
                    blob,
                )
            }
        )
        # lmfit result objects are writable. Only a detached result reaches a widget.
        return CalculationResult(
            table,
            report,
            _copy_fit_view(combined, self),
            tuple(initial),
            parts=tuple(results),
        )


def _copy_fit_view(result: xr.Dataset, operation: FitRowsOperation) -> xr.Dataset:
    """Detach the live model and its evaluator from the private numerical cache."""
    if any(isinstance(row.model, tuple) for row in operation.rows):
        # User models may close over the evaluator and its output stream.
        # Use the same transport as the worker, only for its in-memory result.
        import cloudpickle

        return cloudpickle.loads(cloudpickle.dumps(result))
    return result.copy(deep=True)


@typing.final
class FittedCurve:
    """Execute one standalone curve and keep its exact inputs for later admission."""

    def __init__(
        self,
        operation: FitRowsOperation,
        inputs: Mapping[str, xr.DataArray],
        cancelled: Callable[[], bool],
        authorization: object | None,
    ) -> None:
        from erlab._provenance._checkpoint import protected_data

        self._operation = operation.model_copy(deep=True)
        (row,) = self._operation.rows
        if row.seeds:
            raise ValueError("A standalone curve requires explicit starting values")
        self._inputs = {key: protected_data(data) for key, data in inputs.items()}
        self._fit, _ = row.evaluate(
            self._inputs, self._operation.weighting, {}, cancelled, authorization
        )
        self._view = _copy_fit_view(self._fit, self._operation)

    @property
    def view(self) -> xr.Dataset:
        return self._view

    def matches(self, ds: xr.Dataset) -> bool:
        return ds.modelfit_results.item() is self._view.modelfit_results.item()


@typing.final
class CompletedFits:
    """Reuse native numerical fits after verifying the selected curves."""

    def __init__(self, curves: tuple[FittedCurve, ...]) -> None:
        if not curves or any(type(curve) is not FittedCurve for curve in curves):
            raise ValueError("Expected completed native fits")
        self._curves = curves
        first = curves[0]._operation
        if any(
            curve._operation.row_dim != first.row_dim
            or curve._operation.weighting != first.weighting
            for curve in curves
        ):
            raise ValueError("The completed fits have different inputs")
        self._operation = FitRowsOperation(
            rows=tuple(
                curve._operation.rows[0].model_copy(deep=True) for curve in curves
            ),
            row_dim=first.row_dim,
            weighting=first.weighting,
        )

    @property
    def operation(self) -> FitRowsOperation:
        return self._operation.model_copy(deep=True)

    def bind(self, work: Calculation) -> Calculation:
        """Reuse the private curves only for this exact operation and scan."""
        from erlab._provenance import _fit
        from erlab._provenance._checkpoint import same_input

        if work.operations != (self._operation,):
            raise ValueError("The fit settings have changed")
        results = []
        for curve, row in zip(self._curves, self._operation.rows, strict=True):
            expected = self._operation.curve_inputs(work.inputs, row.index)
            if expected.keys() != curve._inputs.keys() or any(
                not same_input(data, curve._inputs[key])
                for key, data in expected.items()
            ):
                raise ValueError("The fitted curve belongs to different input data")
            ds = _copy_fit_view(curve._fit, curve._operation)
            if self._operation.row_dim is not None:
                ds = ds.expand_dims({_fit.ROW_INDEX: [row.index]})
            results.append(ds)
        return replace(
            work, previous=(self._operation.model_copy(deep=True), tuple(results))
        )


class ResolutionOperation(ToolProvenanceOperation):
    """Average the selected EDCs and fit the energy resolution."""

    op: typing.Literal["fit_resolution"] = "fit_resolution"
    signature: ResolutionFit

    def derivation_label(self) -> str:
        return "Fit energy resolution"

    def statement_code(
        self, input_name: str, *, output_name: str, source_name: str | None = None
    ) -> str:
        import erlab
        from erlab._provenance._calls import Call

        fit = self.signature
        selection = Call.indexed_method("sel", {fit.along: slice(*fit.y_range)})
        call = Call.function(
            erlab.analysis.gold.quick_fit, args=(selection,), kwargs=fit.fit_arguments()
        )
        expression = call.expression({"data": input_name}, multiline=True)
        return f"{output_name} = {expression}.modelfit_best_fit"

    def calculate(
        self, inputs: Mapping[str, xr.DataArray], cancelled: Callable[[], bool]
    ) -> CalculationResult:
        from erlab._provenance._calculation import CalculationResult, resolution_report

        result = self.signature.run(inputs["data"], cancelled)
        report = resolution_report(result, json.dumps(self.signature))
        return CalculationResult(result.modelfit_best_fit, report, result)

    def apply(self, data: xr.DataArray) -> xr.DataArray:
        return self.calculate({"data": data}, lambda: False).data
