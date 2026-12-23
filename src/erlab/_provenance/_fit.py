"""Numerical fit inputs, parameter tables and the accepted sparse fit report."""

from __future__ import annotations

import contextlib
import hashlib
import json
import time
import typing
from concurrent.futures import CancelledError

import numpy as np
import xarray as xr

from erlab._provenance._settings import ExecutionSettings
from erlab.analysis.fit import _serialization as fit_serialization
from erlab.analysis.fit._parameter import (
    _broadcast_uncertainty,
    _fit_along,
    _parameter_table,
)

if typing.TYPE_CHECKING:
    from collections.abc import Callable, Hashable, Iterator, Mapping, Sequence

    import lmfit

    from erlab._provenance._operations import ModelFitOperation

FIT_CURVE = "__ftool_fit_result__"
FIT_ROWS = "__ftool_fit_results__"
ROW_INDEX = "__ftool_fit_result_index__"
PARAMETER_AXES = "__ftool_fit_parameter_axes__"
RANGE_MIN = "__ftool_fit_range_min__"
RANGE_MAX = "__ftool_fit_range_max__"


def _validate_uncertainty_input(
    data: xr.DataArray, uncertainty: xr.DataArray | None
) -> xr.DataArray | None:
    """Validate an absolute standard-uncertainty input against fit data."""
    if uncertainty is None:
        return None
    _validate_uncertainty_values(data, _broadcast_uncertainty(data, uncertainty))
    return uncertainty


def _validate_uncertainty_values(
    data: xr.DataArray, uncertainty: xr.DataArray
) -> np.ndarray:
    """Validate uncertainty values that correspond to finite fit data."""
    data_values = np.asarray(data.values)
    uncertainty_values = np.asarray(uncertainty.values)
    invalid = ~np.isfinite(uncertainty_values) | (uncertainty_values <= 0)
    if np.any(invalid & np.isfinite(data_values)):
        raise ValueError(
            "`uncertainty` must be finite and strictly positive wherever `data` "
            "is finite"
        )
    return uncertainty_values


def _validate_weights_input(
    data: xr.DataArray, weights: xr.DataArray | None
) -> xr.DataArray | None:
    """Validate direct fit weights against fit data."""
    if weights is None:
        return None
    if not isinstance(weights, xr.DataArray):
        raise TypeError("`weights` must be an xarray.DataArray")
    if not np.issubdtype(weights.dtype, np.number) or np.issubdtype(
        weights.dtype, np.complexfloating
    ):
        raise TypeError("`weights` must contain real numeric values")
    extra_dims = set(weights.dims).difference(data.dims)
    if extra_dims:
        raise ValueError(
            "`weights` dimensions must be a subset of the data dimensions; "
            f"unexpected dimensions: {sorted(map(str, extra_dims))}"
        )
    try:
        aligned_data, aligned_weights = xr.align(
            data, weights, join="exact", copy=False
        )
        broadcast_weights = aligned_weights.broadcast_like(aligned_data).transpose(
            *aligned_data.dims
        )
    except (ValueError, TypeError) as exc:
        raise ValueError(
            "`weights` must align exactly and broadcast to the shape of `data`"
        ) from exc
    _validate_weights_values(aligned_data, broadcast_weights)
    return weights


def _validate_weights_values(data: xr.DataArray, weights: xr.DataArray) -> np.ndarray:
    """Validate weights that correspond to finite fit data."""
    data_values = np.asarray(data.values)
    weight_values = np.asarray(weights.values)
    invalid = ~np.isfinite(weight_values) | (weight_values < 0)
    if np.any(invalid & np.isfinite(data_values)):
        raise ValueError(
            "`weights` must be finite and nonnegative wherever `data` is finite"
        )
    return weight_values


def _broadcast_weights(data: xr.DataArray, weights: xr.DataArray) -> xr.DataArray:
    """Return weights aligned and broadcast in data dimension order."""
    _, aligned = xr.align(data, weights, join="exact", copy=False)
    return aligned.broadcast_like(data).transpose(*data.dims)


def _restore_fit_coord_order(
    data: xr.DataArray, coordinate: Hashable, result_ds: xr.Dataset
) -> xr.Dataset:
    if coordinate not in result_ds.dims:
        return result_ds
    if coordinate in data.coords:
        source_coord = np.asarray(data.coords[coordinate].values)
    else:
        source_coord = np.arange(data.sizes[coordinate])
    result_coord = np.asarray(result_ds.get_index(coordinate).values)
    ordered = source_coord[np.isin(source_coord, result_coord)]
    if ordered.size != result_coord.size:
        return result_ds
    return result_ds.reindex({coordinate: ordered})


def concat_results(
    data: xr.DataArray,
    coordinate: Hashable,
    results: list[xr.Dataset],
    dim: Hashable,
    *,
    mixed_ranges: bool,
) -> xr.Dataset:
    """Align sparse rows without losing per-row settings or parameter order."""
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
                    PARAMETER_AXES: xr.DataArray(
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
        return _restore_fit_coord_order(data, coordinate, combined)
    return combined


def parameter_table(
    data: xr.DataArray,
    row_dim: Hashable,
    selected: slice,
    parameters: Sequence[lmfit.Parameters | None],
) -> xr.DataArray | None:
    """Build a view without changing which rows belong to the fit."""
    rows = parameters[selected]
    columns = rows if any(row is not None for row in rows) else parameters
    names = list(
        dict.fromkeys(name for row in columns if row is not None for name in row)
    )
    if not names:
        return None
    values = np.full((len(rows), len(names)), np.nan)
    errors = np.full_like(values, np.nan)
    for i, params in enumerate(rows):
        if params is None:
            continue
        for j, name in enumerate(names):
            if name in params:
                # Reading the stored value must not evaluate an expression.
                values[i, j] = params[name]._val
                errors[i, j] = params[name].stderr
    param = "param_" if row_dim == "param" else "param"
    dims = (row_dim, param)
    axis = (
        data[row_dim].variable[selected]
        if row_dim in data.coords
        else xr.Variable(
            (row_dim,), np.arange(data.sizes[row_dim], dtype=float)[selected]
        )
    )
    coords = {row_dim: axis, param: names}
    return _parameter_table(
        xr.DataArray(values, dims=dims, coords=coords),
        xr.DataArray(errors, dims=dims, coords=coords),
    )


def weighting_token(
    weighting: xr.DataArray | None,
) -> tuple[str, tuple[int, ...], str] | None:
    if weighting is None:
        return None
    values = np.asarray(weighting.values)
    return str(values.dtype), values.shape, hashlib.sha256(values.tobytes()).hexdigest()


@contextlib.contextmanager
def fit_callback(
    start: float, timeout: float, cancelled: Callable[[], bool]
) -> Iterator[Callable[..., bool]]:
    """Stop the optimizer at its deadline. Allow a finished result to load."""
    timed_out = False

    def stop(*args, **kwargs) -> bool:
        nonlocal timed_out
        if cancelled():
            return True
        timed_out = timeout > 0 and time.perf_counter() - start >= timeout
        return timed_out

    def check() -> None:
        if cancelled():
            raise CancelledError
        if timed_out:
            raise TimeoutError("The fit timed out")

    # Some lmfit methods return a partial result after an interrupt. Others raise.
    try:
        yield stop
    except Exception:
        check()
        raise
    check()


def fit_curve(
    data: xr.DataArray,
    coordinate: Hashable,
    model: lmfit.Model,
    params: lmfit.Parameters | dict[str, typing.Any],
    *,
    weights: xr.DataArray | None,
    scale_covar: bool,
    max_nfev: int,
    method: str,
    timeout: float,
    cancelled: Callable[[], bool],
) -> xr.Dataset:
    """Finish all lazy work before the lifetime of the cancellation callback ends."""
    with fit_callback(time.perf_counter(), timeout, cancelled) as stop:
        return _fit_along(
            data,
            coordinate,
            model=model,
            params=params,
            weights=weights,
            scale_covar=scale_covar,
            max_nfev=max_nfev if max_nfev > 0 else None,
            method=method,
            iter_cb=stop,
        ).load()


def fit_code_entry(blob: np.ndarray):
    from erlab._provenance._fit_code_trust import lmfit_result_code_entry

    return lmfit_result_code_entry(
        np.asarray(blob, dtype=np.uint8).tobytes(),
        feature="erlab.fit.serialized-result",
        location="fit-result",
    )


def _fit_again(
    data: xr.DataArray,
    coord: Hashable,
    model: lmfit.Model,
    params: lmfit.Parameters | dict[str, typing.Any],
    config: dict[str, typing.Any],
    inputs: Mapping[str, xr.DataArray],
    cancelled: Callable[[], bool],
) -> xr.Dataset:
    if config["domain"] is not None:
        data = data.sel({coord: slice(*config["domain"])})
    if not data.sizes[coord]:
        raise ValueError("The recorded fit range contains no samples")
    weights = None
    if (key := config["weighting"]) is not None:
        weights = inputs[key]
        if coord in weights.dims:
            weights = weights.sel({coord: data[coord]})
        if key == "uncertainty":
            weights = 1.0 / _broadcast_uncertainty(data, weights)
    if config["normalize_mean"]:
        mean = float(np.nanmean(data.values))
        if np.isfinite(mean) and not np.isclose(mean, 0.0):
            data = data / mean
            if weights is not None:
                weights = weights * abs(mean)

    ds = fit_curve(
        data,
        coord,
        model,
        params,
        weights=weights,
        scale_covar=config["scale_covar"],
        max_nfev=config["max_nfev"],
        method=config["method"],
        timeout=config["timeout"],
        cancelled=cancelled,
    )
    if not ds.modelfit_results.item().success:
        raise ValueError("The fit did not converge")
    return ds


def refit(
    inputs: Mapping[str, xr.DataArray],
    blob: xr.DataArray,
    operation: ModelFitOperation | None,
    cancelled: Callable[[], bool],
) -> tuple[xr.DataArray, xr.Dataset, xr.Dataset, tuple[lmfit.Parameters, ...]]:
    """Refit exactly the submitted curves, including those outside the current plot.

    Only the graph calls this after authorization. The sparse report records
    individual runs, including the starts of propagated fits. A native batch
    operation specifies the model and parameters for its entire output range.
    """
    data = inputs["data"]
    rows = blob.name == FIT_ROWS
    old = fit_serialization.deserialize_dataset(blob.values)
    if data.ndim != (2 if rows else 1):
        raise ValueError("The fit input changed dimensions")
    if rows:
        if "row_range" not in blob.attrs or "__figure_fit_metadata__" not in old:
            raise ValueError("Run a fit to record the fit settings and selected rows")
        indices = [int(i) for i in old[ROW_INDEX].values]
        first, last = map(int, blob.attrs["row_range"])
        metadata = [
            json.loads(value) for value in old["__figure_fit_metadata__"].values
        ]
    else:
        indices, metadata = [0], [dict(old.attrs)]
        first, last = 0, 1
    if not indices or len(indices) != len(set(indices)):
        raise ValueError("Invalid fitted row indices")
    if not all(
        "__figure_fit_configuration__" in m and "__figure_fit_execution__" in m
        for m in metadata
    ):
        raise ValueError("Run a fit to record the fit settings")
    configurations = [json.loads(m["__figure_fit_configuration__"]) for m in metadata]
    (coord,) = (d for d in data.dims if str(d) == configurations[0]["coordinate"])
    row = next((d for d in data.dims if d != coord), None)
    size = data.sizes[row] if rows else 1
    if min(indices) < 0 or max(indices) >= size or not 0 <= first < last <= size:
        raise ValueError("The scan no longer contains all fitted rows")
    if operation is not None and (
        operation.fit_dim != coord
        or operation.broadcast_dim != row
        or not set(range(first, last)).issubset(indices)
    ):
        raise ValueError("The recorded batch does not cover the requested rows")
    uncertainty = _validate_uncertainty_input(data, inputs.get("uncertainty"))
    weights = _validate_weights_input(data, inputs.get("weights"))
    weighting = (
        "weights"
        if weights is not None
        else "uncertainty"
        if uncertainty is not None
        else None
    )
    token = weighting_token(inputs.get(weighting) if weighting else None)
    params: list[lmfit.Parameters | None] = [None] * size
    results, ranges = [], []
    for i, (index, settings, config) in enumerate(
        zip(indices, metadata, configurations, strict=True)
    ):
        if cancelled():
            raise CancelledError
        if config["coordinate"] != str(coord) or config["weighting"] != weighting:
            raise ValueError("The fit operands do not match the submitted settings")
        previous = old.modelfit_results.values.flat[i]
        execution = ExecutionSettings.from_options(
            json.loads(settings["__figure_fit_execution__"])
        )
        model, initial = previous.model, previous.init_params
        if operation is not None and first <= index < last:
            model = operation._model()
            initial = operation.row_parameters(index - first, last - first)
            config.update(
                method=operation.method,
                normalize_mean=operation.normalize,
                scale_covar=operation.scale_covar,
                max_nfev=operation.max_nfev or 0,
            )
        if initial is None:
            raise ValueError("The fit has no recorded initial parameters")
        operands = {
            name: value.isel({row: index}) if rows and row in value.dims else value
            for name, value in inputs.items()
        }
        ds = execution.run(
            _fit_again,
            operands["data"],
            coord,
            model,
            initial,
            config,
            operands,
            cancelled=cancelled,
        )
        config["weighting_values"] = token
        # Keep the submitted figure recipe for export. Its replay inputs are
        # rebound to the current graph branch only when a figure is copied.
        if "__figure_fit_provenance__" in settings:
            ds.attrs["__figure_fit_provenance__"] = settings[
                "__figure_fit_provenance__"
            ]
        ds.attrs.update(
            __figure_fit_captured__=1,
            __figure_fit_configuration__=json.dumps(config),
            __figure_fit_execution__=settings["__figure_fit_execution__"],
        )
        params[index] = ds.modelfit_results.item().params
        if rows:
            ds = ds.expand_dims({ROW_INDEX: [index]})
            domain = config["domain"]
            ranges.append(None if domain is None else tuple(sorted(domain)))
        results.append(ds)
    if rows:
        mixed = len(set(ranges)) > 1
        if mixed or ranges[0] is not None:
            full = (float(data[coord].min()), float(data[coord].max()))
            results = [
                ds.assign_coords(
                    {
                        RANGE_MIN: (ROW_INDEX, [(domain or full)[0]]),
                        RANGE_MAX: (ROW_INDEX, [(domain or full)[1]]),
                    }
                )
                for ds, domain in zip(results, ranges, strict=True)
            ]
        combined = concat_results(data, coord, results, ROW_INDEX, mixed_ranges=mixed)
        preview = parameter_table(data, row, slice(first, last), params)
        if preview is None:
            raise ValueError("The fit did not return any parameters")
    else:
        combined = results[0]
        preview = combined.modelfit_best_fit
    encoded = fit_serialization.serialize_dataset(combined)
    updated = xr.Dataset({blob.name: (blob.dims, encoded, blob.attrs)})
    return (
        preview,
        updated,
        combined,
        tuple(result.params for result in old.modelfit_results.values.flat),
    )
