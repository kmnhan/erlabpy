"""Fit a series of curves and select model parameters."""

import typing
from collections.abc import Hashable, Mapping

import lmfit
import numpy as np
import xarray as xr

from erlab.utils.array import _with_core_chunks


def _fit_along(data: xr.DataArray, dim: Hashable, **kwargs: typing.Any) -> xr.Dataset:
    """Supply one complete curve per fit to xarray-lmfit, including its weights."""
    weights = kwargs.get("weights")
    if isinstance(weights, xr.DataArray):
        kwargs["weights"] = _with_core_chunks(weights, (dim,))
    return _with_core_chunks(data, (dim,)).xlm.modelfit(dim, **kwargs)


def _broadcast_uncertainty(
    data: xr.DataArray, uncertainty: xr.DataArray
) -> xr.DataArray:
    """Align uncertainty to the data axes without loading the values."""
    if not isinstance(uncertainty, xr.DataArray):
        raise TypeError("`uncertainty` must be an xarray.DataArray")
    if not np.issubdtype(uncertainty.dtype, np.number) or np.issubdtype(
        uncertainty.dtype, np.complexfloating
    ):
        raise TypeError("`uncertainty` must contain real numeric values")
    extra_dims = set(uncertainty.dims).difference(data.dims)
    if extra_dims:
        raise ValueError(
            "`uncertainty` dimensions must be a subset of the data dimensions. "
            f"The data has no dimensions named {sorted(map(str, extra_dims))}."
        )
    try:
        aligned_data, aligned_uncertainty = xr.align(
            data, uncertainty, join="exact", copy=False
        )
        return aligned_uncertainty.broadcast_like(aligned_data).transpose(
            *aligned_data.dims
        )
    except (ValueError, TypeError) as exc:
        raise ValueError(
            "`uncertainty` must align exactly and broadcast to the shape of `data`"
        ) from exc


def _parameter_inputs(
    params: Mapping[str, typing.Any],
    data: xr.DataArray,
    broadcast_dim: Hashable | None,
) -> Mapping[str, typing.Any]:
    """Label per-curve initial values and bounds with the data index."""
    if isinstance(params, lmfit.Parameters):
        return params

    def labeled(value: typing.Any) -> typing.Any:
        if not isinstance(value, list | tuple):
            return value
        if broadcast_dim is None:
            raise ValueError("array-valued parameters require a broadcast dimension")
        if broadcast_dim not in data.dims:
            raise ValueError(
                f"Model-fit broadcast dimension {broadcast_dim!r} was not found in data"
            )
        if len(value) != data.sizes[broadcast_dim]:
            raise ValueError(
                f"Model-fit parameter array length {len(value)} does not match "
                f"dimension {broadcast_dim!r} size {data.sizes[broadcast_dim]}"
            )
        return xr.DataArray(
            list(value),
            coords={broadcast_dim: data.get_index(broadcast_dim)},
            dims=(broadcast_dim,),
        )

    return {
        name: {
            key: labeled(item) if key in {"value", "min", "max"} else item
            for key, item in value.items()
        }
        if isinstance(value, Mapping)
        else labeled(value)
        for name, value in params.items()
    }


def _parameter_table(values: xr.DataArray, stderr: xr.DataArray) -> xr.DataArray:
    """Combine raw parameters and errors, keeping only dimension coordinates."""
    statistic = "statistic"
    while statistic in values.dims:
        statistic += "_"
    table = xr.concat(
        [values.reset_coords(drop=True), stderr.reset_coords(drop=True)],
        dim=xr.IndexVariable(statistic, ["value", "stderr"]),
        join="exact",
    )
    return table.transpose(..., statistic).rename("fit_parameters")


def _valid_stderr(stderr: xr.DataArray) -> xr.DataArray:
    return (stderr > 0) & np.isfinite(stderr)


def _parameter_arrays(table: xr.DataArray) -> tuple[xr.DataArray, xr.DataArray]:
    if table.ndim < 2:
        raise ValueError("A fit table requires parameter and statistic dimensions")
    statistic = table.dims[-1]
    return table.sel({statistic: "value"}, drop=True), table.sel(
        {statistic: "stderr"}, drop=True
    )


def parameter_dataset(table: xr.DataArray) -> xr.Dataset:
    """Get fitted values and standard errors for all parameters in a fit table.

    .. versionadded:: 3.31.0

    Parameters
    ----------
    table
        Table returned by :func:`fit_parameter` with ``parameter=None``.

    Returns
    -------
    xarray.Dataset
        ``modelfit_coefficients`` contains the fitted values. ``modelfit_stderr``
        contains the standard errors, with NaN for nonpositive or nonfinite
        errors. The last dimension indexes the parameters.
    """
    values, stderr = _parameter_arrays(table)
    return xr.Dataset(
        {
            "modelfit_coefficients": values,
            "modelfit_stderr": stderr.where(_valid_stderr(stderr)),
        }
    )


def _parameter_output(
    values: xr.DataArray,
    stderr: xr.DataArray,
    parameter: str,
    output: typing.Literal["value", "stderr", "value_valid_stderr"],
) -> xr.DataArray:
    """Select a parameter without constructing a table for a single output."""
    indexer = {values.dims[-1]: parameter}
    values = values.sel(indexer, drop=True)
    if output == "value":
        return values.rename(f"{parameter}_values")
    stderr = stderr.sel(indexer, drop=True)
    valid = _valid_stderr(stderr)
    if output == "stderr":
        return stderr.where(valid).rename(f"{parameter}_stderr")
    return values.where(np.isfinite(values) & valid).rename(f"{parameter}_values")


def select_parameter(
    table: xr.DataArray,
    parameter: str,
    *,
    output: typing.Literal["value", "stderr", "value_valid_stderr"] = "value",
) -> xr.DataArray:
    """Select a parameter from a fit table without fitting the data again.

    .. versionadded:: 3.31.0

    Parameters
    ----------
    table
        Table returned by :func:`fit_parameter` with ``parameter=None``.
    parameter
        Name of the fitted parameter.
    output
        ``"value"`` returns the fitted values. ``"stderr"`` returns only positive,
        finite standard errors. ``"value_valid_stderr"`` keeps only finite
        values with positive, finite standard errors for a weighted fit.

    Returns
    -------
    xarray.DataArray
        One value or standard error per curve. Masked entries are NaN.
    """
    if output not in ("value", "stderr", "value_valid_stderr"):
        raise ValueError(f"Unknown fit parameter output {output!r}")
    values, stderr = _parameter_arrays(table)
    if parameter not in values.get_index(values.dims[-1]):
        raise ValueError(
            f"The fit has no parameter {parameter!r}. "
            "Select a parameter in the fitted model or fit a model with that parameter."
        )
    return _parameter_output(values, stderr, parameter, output)


def fit_parameter(
    data: xr.DataArray,
    dim: Hashable,
    *,
    model: lmfit.Model,
    params: Mapping[str, typing.Any],
    parameter: str | None = None,
    output: typing.Literal["value", "stderr", "value_valid_stderr"] = "value",
    broadcast_dim: Hashable | None = None,
    normalize: bool = False,
    uncertainty: xr.DataArray | None = None,
    method: str = "leastsq",
    scale_covar: bool = True,
    max_nfev: int | None = None,
) -> xr.DataArray:
    """Fit each curve along one dimension and return one or all model parameters.

    .. versionadded:: 3.31.0

    Parameters
    ----------
    data
        Curves to fit with :meth:`xarray.DataArray.xlm.modelfit`.
    dim
        Dimension along which to fit each curve.
    model
        Model to fit.
    params
        Initial values and constraints for the model parameters. For example,
        ``{"c0": 0.0, "c1": {"value": 1.0, "min": 0.0}}`` keeps the slope
        of a linear polynomial nonnegative.
    parameter
        Name of the parameter to return. Omit this argument to return a table
        of all fitted values and standard errors for :func:`select_parameter`.
    output
        ``"value"`` returns the fitted values. ``"stderr"`` returns the standard
        errors and masks nonpositive or nonfinite errors. Use
        ``"value_valid_stderr"`` for a subsequent weighted fit. It keeps only
        finite values with finite, positive standard errors. For a table,
        leave `output` at its default.
    broadcast_dim
        Dimension that labels lists or tuples of initial values or bounds in
        `params`. Supply one entry per coordinate in the same order as `data`.
        For example, use ``broadcast_dim="angle"`` and ``params={"c0": [1, 2]}``
        to start two curves at different offsets.
    normalize
        Divide each curve by its mean before fitting. Skip a mean that is
        nonfinite or close to zero. The result refers to the normalized curve.
    uncertainty
        Standard uncertainties for the fit. Use a scalar array or a subset
        of the dimensions of `data`. Shared indexes must match exactly.
        Each residual is weighted by the reciprocal uncertainty. Normalization
        also divides the uncertainties by the absolute value of the mean.
    method
        Minimization method for lmfit.
    scale_covar
        Scale the covariance matrix by the reduced chi-square.
    max_nfev
        Maximum number of function evaluations per fit. By default, lmfit
        sets the limit.

    Returns
    -------
    xarray.DataArray
        One value or standard error per curve, with `dim` removed. If `parameter`
        is omitted, the last two dimensions of the result are ``param`` and
        ``statistic``. The latter contains ``"value"`` and ``"stderr"`` without
        masking. A trailing underscore distinguishes each new dimension from
        an existing dimension with the same name.
    """
    if dim not in data.dims:
        raise ValueError(f"Model-fit dimension {dim!r} was not found in data")
    if dim == broadcast_dim:
        raise ValueError("model-fit and broadcast dimensions must differ")
    if output not in ("value", "stderr", "value_valid_stderr"):
        raise ValueError(f"Unknown fit parameter output {output!r}")
    if parameter is None and output != "value":
        raise ValueError("A fit table requires output='value'")
    if max_nfev is not None and max_nfev <= 0:
        raise ValueError("max_nfev must be positive")

    if uncertainty is not None:
        uncertainty = _broadcast_uncertainty(data, uncertainty)
    # xarray-lmfit reserves "param" for its coefficient dimension.
    curve_dim = None
    if "param" in data.dims and dim != "param":
        curve_dim = "param_"
        while (
            curve_dim in data.dims
            or curve_dim in data.coords
            or (uncertainty is not None and curve_dim in uncertainty.coords)
        ):
            curve_dim += "_"
        data = data.rename({"param": curve_dim})
        if uncertainty is not None:
            uncertainty = uncertainty.rename({"param": curve_dim})
        if broadcast_dim == "param":
            broadcast_dim = curve_dim
    params = _parameter_inputs(params, data, broadcast_dim)
    if not isinstance(dim, str) or dim == "param":
        # xarray sorts the fit dimension together with lmfit's string dimensions.
        # The fit consumes this axis, so only its temporary name needs to change.
        names = set(data.dims) | set(data.coords)
        if uncertainty is not None:
            names.update(uncertainty.dims)
            names.update(uncertainty.coords)
        fit_dim = "fit_dim"
        while fit_dim in names:
            fit_dim += "_"
        data = data.rename({dim: fit_dim})
        if uncertainty is not None:
            uncertainty = uncertainty.rename({dim: fit_dim})
        dim = fit_dim
    if normalize:
        mean = data.mean(dim)
        factor = mean.where(np.isfinite(mean) & ~np.isclose(mean, 0.0), 1.0)
        data = data / factor
        if uncertainty is not None:
            uncertainty = uncertainty / abs(factor)

    fit = _fit_along(
        data,
        dim,
        model=model,
        params=params,
        method=method,
        weights=None if uncertainty is None else 1 / uncertainty,
        scale_covar=scale_covar,
        **({} if max_nfev is None else {"max_nfev": max_nfev}),
    )
    if parameter is None:
        table = _parameter_table(fit.modelfit_coefficients, fit.modelfit_stderr)
        if curve_dim is not None:
            table = table.rename({curve_dim: "param", "param": curve_dim})
        return table
    result = _parameter_output(
        fit.modelfit_coefficients, fit.modelfit_stderr, parameter, output
    )
    if curve_dim is not None:
        result = result.rename({curve_dim: "param"})
    return result
