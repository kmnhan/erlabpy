"""Fit a series of curves and select a model parameter."""

import typing
from collections.abc import Hashable, Mapping

import lmfit
import numpy as np
import xarray as xr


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


def fit_parameter(
    data: xr.DataArray,
    dim: Hashable,
    *,
    model: lmfit.Model,
    params: Mapping[str, typing.Any],
    parameter: str,
    output: typing.Literal["value", "stderr", "value_valid_stderr"] = "value",
    broadcast_dim: Hashable | None = None,
    normalize: bool = False,
    uncertainty: xr.DataArray | None = None,
    method: str = "leastsq",
    scale_covar: bool = True,
    max_nfev: int | None = None,
) -> xr.DataArray:
    """Fit each curve along one dimension and return a parameter or its standard error.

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
        Name of the parameter to return.
    output
        ``"value"`` returns the fitted values. ``"stderr"`` returns the standard
        errors and masks nonpositive or nonfinite errors. Use
        ``"value_valid_stderr"`` for a subsequent weighted fit. It keeps only
        finite values with finite, positive standard errors.
    broadcast_dim
        Dimension that labels lists or tuples of initial values or bounds in
        `params`. Supply one entry per coordinate in the same order as `data`.
        For example, use ``broadcast_dim="angle"`` and ``params={"c0": [1, 2]}``
        to start two curves at different offsets.
    normalize
        Divide each curve by its mean before fitting. Skip a mean that is
        nonfinite or close to zero. The result refers to the normalized curve.
    uncertainty
        Standard uncertainties that broadcast to `data`. Each residual is
        weighted by the reciprocal uncertainty. Normalization also divides
        the uncertainties by the absolute value of the mean.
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
        One value or standard error per curve, with `dim` removed.
    """
    if dim not in data.dims:
        raise ValueError(f"Model-fit dimension {dim!r} was not found in data")
    if dim == broadcast_dim:
        raise ValueError("model-fit and broadcast dimensions must differ")
    if output not in ("value", "stderr", "value_valid_stderr"):
        raise ValueError(f"Unknown fit parameter output {output!r}")
    if max_nfev is not None and max_nfev <= 0:
        raise ValueError("max_nfev must be positive")

    params = _parameter_inputs(params, data, broadcast_dim)
    if uncertainty is not None:
        uncertainty = uncertainty.broadcast_like(data)
    if not isinstance(dim, str):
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

    fit = data.xlm.modelfit(
        dim,
        model=model,
        params=params,
        method=method,
        weights=None if uncertainty is None else 1 / uncertainty,
        scale_covar=scale_covar,
        **({} if max_nfev is None else {"max_nfev": max_nfev}),
    )
    values = fit.modelfit_coefficients.sel(param=parameter, drop=True)
    if output == "value":
        return values.rename(f"{parameter}_values")
    stderr = fit.modelfit_stderr.sel(param=parameter, drop=True)
    valid = np.isfinite(stderr) & (stderr > 0)
    if output == "stderr":
        return stderr.where(valid).rename(f"{parameter}_stderr")
    return values.where(np.isfinite(values) & valid).rename(f"{parameter}_values")
