"""Utilities for interpolation."""

__all__ = [
    "FastInterpolator",
    "interp",
    "interp_like",
    "interp_uniform",
    "interpn",
    "leading_edge",
    "slice_along_path",
    "slice_along_vector",
]

import itertools
import threading
import typing
from collections.abc import Callable, Collection, Hashable, Iterable, Mapping, Sequence
from numbers import Integral

import numba
import numpy as np
import numpy.typing as npt
import scipy.interpolate
import scipy.optimize
import xarray as xr
import xarray.core.missing
from pandas.errors import InvalidIndexError

import erlab
from erlab.accessors.utils import either_dict_or_kwargs


def _prepare_interpolation_source(
    data: xr.DataArray, dimensions: Collection[Hashable]
) -> xr.DataArray:
    indexers: dict[Hashable, slice | np.ndarray] = {}
    for dim in dimensions:
        values = np.asarray(data[dim].values)
        if values.ndim != 1:
            raise ValueError("Input DataArray is not 1-D.")
        if np.all(values[1:] > values[:-1]):
            continue
        if np.all(values[1:] < values[:-1]):
            indexers[dim] = slice(None, None, -1)
        else:
            indexers[dim] = np.argsort(values, kind="stable")
    return data.isel(indexers) if indexers else data


def _target_dimensions(
    data: xr.DataArray, target: xr.DataArray, dimensions: tuple[Hashable, ...] | None
) -> tuple[Hashable, ...]:
    if dimensions is not None:
        return dimensions
    return tuple(
        dim
        for dim in data.dims
        if len(target.xindexes.get_all_coords(dim, errors="ignore")) == 1
    )


def _validate_interpolation_coordinate(
    values: np.ndarray, dim: Hashable, label: str
) -> None:
    if values.ndim != 1:
        raise ValueError(f"The {label} coordinate {dim!r} must be one-dimensional.")
    if values.dtype.kind not in "iuf":
        raise TypeError(f"The {label} coordinate {dim!r} must contain real numbers.")
    if values.size == 0 or not np.all(np.isfinite(values)):
        raise ValueError(f"The {label} coordinate {dim!r} must be nonempty and finite.")


def _validate_interpolation_source(
    data: xr.DataArray, dimensions: Collection[Hashable]
) -> None:
    if not dimensions:
        raise ValueError("Select at least one coordinate for interpolation.")
    for dim in dimensions:
        if dim not in data.dims:
            raise ValueError(f"The source dimension {dim!r} is not available.")
        coord = data[dim]
        if coord.dims != (dim,):
            raise ValueError(f"The source coordinate {dim!r} must be one-dimensional.")
        values = np.asarray(coord.values)
        _validate_interpolation_coordinate(values, dim, "source")
        if not coord.to_index().is_unique:
            raise InvalidIndexError(
                f"The source coordinate {dim!r} values must be unique."
            )


def _validate_interp_like(
    data: xr.DataArray, target: xr.DataArray, dimensions: tuple[Hashable, ...]
) -> None:
    if not dimensions:
        raise ValueError("The target has no matching dimension coordinates.")
    try:
        _validate_interpolation_source(data, dimensions)
    except InvalidIndexError as exc:
        # interp_like reports invalid inputs as ValueError to the target chooser.
        raise ValueError(str(exc)) from exc
    for dim in dimensions:
        if dim not in target.dims or dim not in target.coords:
            raise ValueError(
                f"The target dimension coordinate {dim!r} is not available."
            )
        coord = target.coords[dim]
        if coord.dims != (dim,):
            raise ValueError(f"The target coordinate {dim!r} must be one-dimensional.")
        _validate_interpolation_coordinate(np.asarray(coord.values), dim, "target")


def interp(
    data: xr.DataArray,
    coords: Mapping[Hashable, npt.ArrayLike],
    *,
    method: typing.Literal["linear", "nearest"] = "linear",
) -> xr.DataArray:
    """Interpolate an array at fixed coordinates along one or more dimensions.

    Supply a mapping from each dimension to a sequence of target values.
    Source coordinates must be real, finite and unique. The target values
    retain their order. Points outside the source range give missing values.
    Labeled indexers that share a dimension select pairs of points, as in
    :meth:`xarray.DataArray.interp`.

    A descending source uses a reversed view. Only unordered coordinates
    require a permutation of the samples.
    """
    _validate_interpolation_source(data, coords)
    indexers = {}
    for dim, values in coords.items():
        array = np.asarray(values)
        _validate_interpolation_coordinate(array, dim, "target")
        indexers[dim] = values if isinstance(values, xr.DataArray) else array
    return _prepare_interpolation_source(data, coords).interp(
        indexers, method=method, assume_sorted=True
    )


def interp_uniform(
    data: xr.DataArray,
    sizes: Mapping[Hashable, int],
    *,
    method: typing.Literal["linear", "nearest"] = "linear",
) -> xr.DataArray:
    """Interpolate each selected dimension at equally spaced coordinates.

    Supply the number of points for each dimension in ``sizes``. Each grid
    runs from the first coordinate to the last in the original array.
    A descending axis stays descending. A count of one selects the first
    coordinate. Source coordinates must be real, finite and unique.

    Use :func:`interp` to apply the same fixed coordinates to several scans.
    """
    _validate_interpolation_source(data, sizes)
    coords: dict[Hashable, np.ndarray] = {}
    for dim, size in sizes.items():
        if isinstance(size, bool) or not isinstance(size, Integral) or size < 1:
            raise ValueError(f"The point count for {dim!r} must be a positive integer.")
        values = data[dim].values
        coords[dim] = np.linspace(float(values[0]), float(values[-1]), size)
    return _prepare_interpolation_source(data, sizes).interp(
        coords, method=method, assume_sorted=True
    )


def interp_like(
    data: xr.DataArray,
    target: xr.DataArray,
    *,
    dimensions: tuple[Hashable, ...] | None = None,
    method: typing.Literal["linear", "nearest"] = "linear",
) -> xr.DataArray:
    """Interpolate along the real dimension coordinates of another array.

    With no dimension selection, use all matching coordinates as in
    :meth:`xarray.DataArray.interp_like`. With a selection, use the target's
    labeled coordinate arrays as indexers. A sorted source keeps its data order.
    Descending and unordered source coordinates are sorted before interpolation.
    """
    dims = _target_dimensions(data, target, dimensions)
    _validate_interp_like(data, target, dims)
    source = _prepare_interpolation_source(data, dims)
    if dimensions is None:
        return source.interp_like(target, method=method, assume_sorted=True)
    return source.interp(
        {dim: target.coords[dim] for dim in dims}, method=method, assume_sorted=True
    )


class FastInterpolator(scipy.interpolate.RegularGridInterpolator):
    """Fast linear multidimensional interpolation on evenly spaced coordinates.

    This is an extension from `scipy.interpolate.RegularGridInterpolator` with vast
    performance improvements and integration with `xarray`.

    The input arguments are identical to `scipy.interpolate.RegularGridInterpolator`
    except `bounds_error`, which is set to `False` by default.

    Performance improvements are enabled for 1D, 2D and 3D linear interpolation on
    uniformly spaced coordinates with extrapolation disabled. Otherwise,
    `scipy.interpolate.RegularGridInterpolator` is called. See below for more
    information.

    Note
    ----
    Compiled acceleration is only applied when all of the following are true.

    * `method` is ``"linear"``.
    * Coordinates along all dimensions are evenly spaced.
    * Points are 1D, 2D or 3D.
    * Extrapolation is disabled, i.e., `fill_value` is not `None`.

    Calls from worker threads use serial kernels. Pass ``serial=True`` when calling
    the interpolator if another scheduler controls parallel execution.

    .. versionchanged:: 3.29.0
       Added serial execution control and automatic serial execution in worker threads.

    See Also
    --------
    interpn : a convenience function that wraps `FastInterpolator`

    """

    def __init__(
        self,
        points,
        values,
        method="linear",
        bounds_error=False,
        fill_value=np.nan,
        *,
        solver=None,
        solver_args=None,
    ) -> None:
        super().__init__(
            points,
            values,
            method=method,
            bounds_error=bounds_error,
            fill_value=fill_value,
            solver=solver,
            solver_args=solver_args,
        )

        self.uneven_dims = tuple(
            i for i, g in enumerate(self.grid) if not _check_even(g)
        )

    @classmethod
    def from_xarray(
        cls,
        data: xr.DataArray,
        method="linear",
        bounds_error: bool = False,
        fill_value: float | None = np.nan,
    ):
        """Construct an interpolator from a `xarray.DataArray`.

        Parameters
        ----------
        data
            The source `xarray.DataArray`.
        method
            The method of interpolation to perform.
        fill_value
            The value to use for points outside of the interpolation domain.

        """
        return cls(
            tuple(data[dim].values for dim in data.dims),
            data.values,
            method=method,
            bounds_error=bounds_error,
            fill_value=fill_value,
        )

    @property
    def _fast_linear_grid(self) -> bool:
        """Whether this grid supports the compiled linear interpolation kernels."""
        return not self.uneven_dims and 1 <= len(self.grid) <= 3

    def __call__(self, xi, method: str | None = None, *, serial: bool = False):
        ndim: int = len(self.grid)
        is_linear: bool = method == "linear" or self.method == "linear"
        if is_linear and self._fast_linear_grid and self.fill_value is not None:
            if isinstance(xi, np.ndarray):
                if xi.ndim == 1:
                    xi_tuple = (xi,)
                else:
                    xi_tuple = tuple(xi.take(i, axis=-1) for i in range(xi.shape[-1]))
            else:
                xi_tuple = tuple(xi)

            xi_shapes = [x.shape for x in xi_tuple]
            if not all(s == xi_shapes[0] for s in xi_shapes):
                erlab.utils.misc.emit_user_level_warning(
                    "Not all coordinate arrays have the same shape, "
                    "falling back to scipy.",
                    RuntimeWarning,
                )

            elif ndim == len(xi_tuple):
                interp_func = _get_interp_func(ndim, serial=serial)
                return interp_func(
                    *self.grid, self.values, *xi_tuple, fill_value=self.fill_value
                )

        if (len(self.uneven_dims) != 0) and is_linear:
            erlab.utils.misc.emit_user_level_warning(
                f"Dimension(s) {self.uneven_dims} are not uniform, "
                "falling back to scipy.",
                RuntimeWarning,
            )
        return super().__call__(xi, method)


def interpn(
    points: Sequence[np.ndarray],
    values: np.ndarray,
    xi: Sequence[np.ndarray] | np.ndarray,
    method: str = "linear",
    bounds_error: bool = False,
    fill_value: float | None = np.nan,
    *,
    serial: bool = False,
):
    """Multidimensional interpolation on evenly spaced coordinates.

    This can be used as a drop-in replacement for `scipy.interpolate.interpn`.
    Performance optimization is applied in some special cases, documented in
    `FastInterpolator`.

    Parameters
    ----------
    points
        The points defining the regular grid in `n` dimensions. The points in
        each dimension (i.e. every element of the points tuple) must be strictly
        ascending.
    values
        The data on the regular grid in `n` dimensions.
    xi
        The coordinates to sample the gridded data at. In addition to the
        scipy-compatible syntax, a tuple of coordinates is also acceptable.
    method
        The method of interpolation to perform.
    fill_value
        The value to use for points outside of the interpolation domain.
    serial
        Use a serial compiled kernel. Set this to `True` inside Dask tasks to let Dask
        control parallel execution. Worker threads always use serial kernels.

    Returns
    -------
    values_x : numpy.ndarray
        Interpolated values at input coordinates.

    Note
    ----
    This optimized version of linear interpolation can be used with the `xarray`
    interpolation methods `xarray.Dataset.interp` and `xarray.DataArray.interp` by
    supplying ``method="linearfast"``. Note that the fallback to `scipy` will be silent
    except when a non-uniform dimension is found, when a warning will be issued.

    .. versionchanged:: 3.29.0
       Added `serial` and automatic serial execution in worker threads.

    """
    interp = FastInterpolator(
        points, values, method=method, bounds_error=bounds_error, fill_value=fill_value
    )
    return interp(xi, serial=serial)


@numba.njit(nogil=True, cache=True)
def _do_interp1(x, v0, v1):
    return v0 * (1 - x) + v1 * x


@numba.njit(nogil=True, cache=True)
def _do_interp2(x, y, v0, v1, v2, v3):
    return _do_interp1(y, _do_interp1(x, v0, v1), _do_interp1(x, v2, v3))


@numba.njit(nogil=True, cache=True)
def _do_interp3(x, y, z, v0, v1, v2, v3, v4, v5, v6, v7):
    return _do_interp1(
        z, _do_interp2(x, y, v0, v1, v2, v3), _do_interp2(x, y, v4, v5, v6, v7)
    )


@numba.njit(inline="always")
def _interval(val, coord):
    """Return the two contributing indices and linear weight on a uniform grid."""
    if not coord[0] <= val <= coord[-1]:
        return -1, -1, np.nan
    # Estimate from the full span, but use the measured interval for the weight.
    scale = (coord.size - 1) / (coord[-1] - coord[0])
    i = max(0, min(int((val - coord[0]) * scale), coord.size - 2))
    lo, hi = coord[i], coord[i + 1]
    if lo < val < hi:
        return i, i + 1, (val - lo) / (hi - lo)

    # An exact sample has no second contributor. Avoid zero times NaN.
    if val == lo:
        return i, i, 0.0
    j = i + 1 if val == hi else np.searchsorted(coord, val)
    if val == coord[j]:
        return j, j, 0.0
    return j - 1, j, (val - coord[j - 1]) / (coord[j] - coord[j - 1])


@numba.extending.register_jitable(inline="always")
def _interp1_impl(x, values, xc, fill_value=np.nan):
    out_shape = xc.shape + values.shape[1:]
    xc_flat = xc.ravel()
    n = len(xc_flat)

    arr_new = np.empty((n, *values.shape[1:]), values.dtype)

    for m in numba.prange(n):
        i0, j0, w0 = _interval(xc_flat[m], x)

        if i0 < 0:
            arr_new[m] = fill_value
        else:
            arr_new[m] = _do_interp1(w0, values[i0], values[j0])

    return arr_new.reshape(out_shape)


@numba.njit(nogil=True, parallel=True, cache=True)
def _interp1(x, values, xc, fill_value=np.nan):
    return _interp1_impl(x, values, xc, fill_value)


@numba.njit(nogil=True, cache=True)
def _interp1_serial(x, values, xc, fill_value=np.nan):
    return _interp1_impl(x, values, xc, fill_value)


@numba.extending.register_jitable(inline="always")
def _interp2_impl(x, y, values, xc, yc, fill_value=np.nan):
    out_shape = xc.shape + values.shape[2:]
    xc_flat, yc_flat = xc.ravel(), yc.ravel()
    n = len(xc_flat)

    arr_new = np.empty((n, *values.shape[2:]), values.dtype)

    for m in numba.prange(n):
        i0, j0, w0 = _interval(xc_flat[m], x)
        i1, j1, w1 = _interval(yc_flat[m], y)

        if i0 < 0 or i1 < 0:
            arr_new[m] = fill_value
        else:
            arr_new[m] = _do_interp2(
                w0, w1, values[i0, i1], values[j0, i1], values[i0, j1], values[j0, j1]
            )

    return arr_new.reshape(out_shape)


@numba.njit(nogil=True, parallel=True, cache=True)
def _interp2(x, y, values, xc, yc, fill_value=np.nan):
    return _interp2_impl(x, y, values, xc, yc, fill_value)


@numba.njit(nogil=True, cache=True)
def _interp2_serial(x, y, values, xc, yc, fill_value=np.nan):
    return _interp2_impl(x, y, values, xc, yc, fill_value)


@numba.extending.register_jitable(inline="always")
def _interp3_impl(x, y, z, values, xc, yc, zc, fill_value=np.nan):
    out_shape = xc.shape + values.shape[3:]
    xc_flat, yc_flat, zc_flat = xc.ravel(), yc.ravel(), zc.ravel()
    n = len(xc_flat)

    arr_new = np.empty((n, *values.shape[3:]), values.dtype)

    for m in numba.prange(n):
        i0, j0, w0 = _interval(xc_flat[m], x)
        i1, j1, w1 = _interval(yc_flat[m], y)
        i2, j2, w2 = _interval(zc_flat[m], z)

        if i0 < 0 or i1 < 0 or i2 < 0:
            arr_new[m] = fill_value
        else:
            arr_new[m] = _do_interp3(
                w0,
                w1,
                w2,
                values[i0, i1, i2],
                values[j0, i1, i2],
                values[i0, j1, i2],
                values[j0, j1, i2],
                values[i0, i1, j2],
                values[j0, i1, j2],
                values[i0, j1, j2],
                values[j0, j1, j2],
            )

    return arr_new.reshape(out_shape)


@numba.njit(nogil=True, parallel=True, cache=True)
def _interp3(x, y, z, values, xc, yc, zc, fill_value=np.nan):
    return _interp3_impl(x, y, z, values, xc, yc, zc, fill_value)


@numba.njit(nogil=True, cache=True)
def _interp3_serial(x, y, z, values, xc, yc, zc, fill_value=np.nan):
    return _interp3_impl(x, y, z, values, xc, yc, zc, fill_value)


def _get_interp_func(ndim: int, *, serial: bool = False) -> Callable:
    serial = serial or threading.current_thread() is not threading.main_thread()
    match ndim:
        case 3:
            return _interp3_serial if serial else _interp3
        case 2:
            return _interp2_serial if serial else _interp2
        case 1:
            return _interp1_serial if serial else _interp1
        case _:
            raise ValueError("Fast interpolation only supported for 2D or 3D")


def _check_even(arr) -> bool:
    dif = np.diff(arr)
    if dif.size == 0:
        return False
    return np.allclose(dif, dif[0])


def _path_segment_counts(points: npt.NDArray, step_size: float) -> list[int]:
    """Count the samples on each segment, excluding the final endpoint."""
    return [
        round(np.linalg.norm(p2 - p1) / step_size) - 1
        for p1, p2 in itertools.pairwise(points)
    ]


def slice_along_path(
    darr: xr.DataArray,
    vertices: Mapping[Hashable, Sequence[float]],
    step_size: float | None = None,
    dim_name: str = "path",
    interp_kwargs: dict | None = None,
    **vertices_kwargs,
) -> xr.DataArray:
    """Interpolate a DataArray along a path defined by a sequence of vertices.

    Parameters
    ----------
    darr
        The data array to interpolate.
    vertices
        Dictionary specifying the vertices of the path along which to interpolate the
        DataArray. The keys of the dictionary should correspond to the dimensions of the
        DataArray along which to interpolate.
    step_size
        Approximate sampling interval along the path, in the same units as the selected
        coordinates. This determines the number of interpolation points. If `None`, the
        smallest coordinate step among uniformly spaced selected dimensions is used.
        Each selected dimension must then contain at least two coordinate values. If
        none of those coordinates is uniformly spaced, `step_size` is required.
    dim_name
        The name of the new dimension that corresponds to the distance along the
        interpolated path. Default is "path".
    interp_kwargs
        Additional keyword arguments passed to `xarray.DataArray.interp`.
    **vertices_kwargs
        The keyword arguments form of `vertices`. One of `vertices` or `vertices_kwargs`
        must be provided.

    Returns
    -------
    interpolated : DataArray
        A new interpolated array. The dimensions named in `vertices` are replaced by
        `dim_name`; other dimensions are retained. The new dimension coordinate starts
        at zero and contains cumulative distance along the path. The original selected
        coordinates become one-dimensional auxiliary coordinates along that dimension.
        The data name and attributes are retained, and the input is not modified.

    Examples
    --------
    >>> import numpy as np
    >>> import xarray as xr
    >>> from erlab.analysis.interpolate import slice_along_path
    >>> x = np.linspace(0, 10, 11)
    >>> y = np.linspace(0, 10, 11)
    >>> z = np.linspace(0, 10, 11)
    >>> data = np.random.rand(11, 11, 11)
    >>> darr = xr.DataArray(data, coords={"x": x, "y": y, "z": z}, dims=["x", "y", "z"])
    >>> vertices = {"x": [0, 5, 10], "y": [0, 5, 10], "z": [0, 5, 10]}
    >>> interp = slice_along_path(darr, vertices)

    See Also
    --------
    xarray.DataArray.interp
        The method used to perform the interpolation.
    :func:`erlab.analysis.interpolate.slice_along_vector`
        Slice along a vector defined by a center point, direction vector, and lengths.

    """
    interp_kwargs = interp_kwargs or {}
    vertices = dict(
        either_dict_or_kwargs(vertices, vertices_kwargs, "slice_along_path")
    )
    vertex_arrays: dict[Hashable, npt.NDArray[np.floating]] = {}

    for dim, vert in vertices.items():
        if dim not in darr.dims:
            raise ValueError(f"Dimension {dim} not found in data array")

        # Convert to numpy array
        vert_arr = np.asarray(vert, dtype=float)
        if vert_arr.ndim != 1:
            raise ValueError("Each vertex must be 1-dimensional")
        vertex_arrays[dim] = vert_arr

    if not all(
        len(p) == len(next(iter(vertex_arrays.values())))
        for p in vertex_arrays.values()
    ):
        raise ValueError("Vertices must have the same length along all dimensions")

    if step_size is None:
        step_size = np.inf
        for dim in vertex_arrays:
            dif = np.diff(darr[dim].values)
            if np.allclose(dif, dif[0], equal_nan=True):
                step_size = min(step_size, np.abs(dif[0]))

        if not np.isfinite(typing.cast("float", step_size)):
            raise ValueError("Could not determine step size automatically")
    else:
        if not np.isfinite(step_size):
            raise ValueError("Step size must be finite")
        if step_size <= 0:
            raise ValueError("Step size must be positive")

    points: npt.NDArray[np.floating] = np.array(list(vertex_arrays.values())).T

    num_points = _path_segment_counts(points, step_size)
    # Generate points for each segment
    segments = [
        np.linspace(points[i], points[i + 1], num, axis=-1, endpoint=False)
        for i, num in enumerate(num_points[:-1])
    ]
    segments.append(
        np.linspace(points[-2], points[-1], num_points[-1] + 1, axis=-1, endpoint=True)
    )

    # Concatenate the points
    points_arr = np.concatenate(segments, axis=-1)
    points_arr = np.atleast_2d(points_arr)  # Ensure 2D for 1D paths

    # Distance between each pair of consecutive points
    distances = np.linalg.norm(np.diff(points_arr, axis=-1), axis=0)

    # Cumulative sum of the distances
    path_coord = np.concatenate(([0], np.cumsum(distances)))

    interp_coords = [
        xr.DataArray(p, dims=dim_name, coords={dim_name: path_coord})
        for p in points_arr
    ]
    interp_kwargs.setdefault("method", "linearfast")

    return darr.interp(
        dict(zip(vertex_arrays.keys(), interp_coords, strict=False)), **interp_kwargs
    )


def slice_along_vector(
    data: xr.DataArray,
    center: dict[str, float],
    direction: dict[str, float],
    stretch: float | tuple[float, float],
    **kwargs,
):
    """Slice along a vector defined by the center point, direction vector, and lengths.

    Parameters
    ----------
    data
        The data to be sliced.
    center
        The center point of the vector given as a dictionary. The keys should correspond
        to dimensions in `data`.
    direction
        The direction vector given as a dictionary with the same keys as `center`. The
        direction is normalized before slicing.
    stretch
        Distance from `center` in the coordinate units used by ``direction``. A single
        value gives the same distance in both directions. A tuple gives separate
        distances in the negative and positive directions.
    **kwargs
        Additional keyword arguments to be passed to `slice_along_path`.

    Returns
    -------
    interpolated : DataArray
        A new interpolated array with the selected dimensions replaced by the path
        dimension. See :func:`slice_along_path`.

    Examples
    --------
    ::

        import erlab.analysis as era
        import numpy as np
        from erlab.io.exampledata import generate_data

        # Generate some example data: a 3D kx-ky-eV ARPES map.
        data = generate_data()

        # Slice along a vector centered at (kx, ky) = (-0.5, -0.3).
        # The direction of the vector is defined by (kx, ky) = (sqrt(3), 1.0).
        # The slice starts from -0.1 inverse Å and ends at 0.2 inverse Å.

        era.interpolate.slice_along_vector(
            data,
            center=dict(kx=-0.5, ky=-0.3),
            direction=dict(kx=np.sqrt(3), ky=1.0),
            stretch=(0.1, 0.3),
        )

    See Also
    --------
    :func:`erlab.analysis.interpolate.slice_along_path`

    """
    direction_norm = np.linalg.norm(list(direction.values()))
    unit_direction: dict[str, float] = {
        k: float(v / direction_norm) for k, v in direction.items()
    }
    if isinstance(stretch, Iterable):
        lm, lp = stretch
    else:
        lm = lp = stretch

    vert: Mapping[Hashable, Sequence[float]] = {
        k: (center[k] - lm * unit_direction[k], center[k] + lp * unit_direction[k])
        for k in center
    }
    return slice_along_path(data, vertices=vert, **kwargs)


def _minimize_func(
    edc_values: npt.NDArray,
    coord: npt.NDArray,
    fraction: float,
    direction: typing.Literal["positive", "negative"],
    on_failure: typing.Literal["nan", "raise"],
) -> float:
    finite = np.isfinite(coord) & np.isfinite(edc_values)
    coord = coord[finite]
    edc_values = edc_values[finite]

    if coord.size < 2:
        if on_failure == "nan":
            return np.nan
        raise ValueError(
            "at least two finite coordinate and intensity value pairs are required"
        )

    order = np.argsort(coord)
    coord = coord[order]
    edc_values = edc_values[order]
    edc_values = edc_values - np.max(edc_values) * fraction

    try:
        spl = scipy.interpolate.make_interp_spline(
            coord, edc_values, k=min(3, coord.size - 1)
        )
    except ValueError:
        if on_failure == "nan":
            return np.nan
        raise

    peak_coord = coord[np.argmax(edc_values)]
    endpoint = coord.max() if direction == "positive" else coord.min()
    f_peak = float(spl(peak_coord))
    f_endpoint = float(spl(endpoint))
    if f_peak == 0 and f_endpoint == 0:
        if on_failure == "nan":
            return np.nan
        raise ValueError("root bracket endpoints must define a single crossing")
    if f_peak == 0:
        return float(peak_coord)
    if f_endpoint == 0:
        return float(endpoint)
    if np.signbit(f_peak) == np.signbit(f_endpoint):
        if on_failure == "nan":
            return np.nan
        raise ValueError("root bracket endpoints must have different signs")

    try:
        rs = scipy.optimize.root_scalar(
            spl,
            bracket=sorted([peak_coord, endpoint]),
        )
    except ValueError:
        if on_failure == "nan":
            return np.nan
        raise
    return rs.root


def leading_edge(
    darr: xr.DataArray,
    fraction: float = 0.5,
    *,
    dim: Hashable = "eV",
    direction: typing.Literal["positive", "negative"] = "positive",
    on_failure: typing.Literal["nan", "raise"] = "nan",
) -> xr.DataArray:
    """Calculate leading edges in a DataArray with subpixel precision.

    The leading edge is defined as the coordinate where the intensity reaches a given
    fraction of the maximum intensity along `dim`, by default 50%.

    It is calculated by interpolating each curve with a spline and finding the root of
    the function defined as the difference between the curve and the target intensity.

    .. versionchanged:: 3.26.0
        Non-finite samples are ignored when fitting each curve. The spline degree is
        reduced when fewer than four finite samples remain.

    Parameters
    ----------
    darr : xr.DataArray
        The input DataArray containing curves along `dim`.
    fraction : float, optional
        The fraction of the maximum intensity to define the leading edge, by default
        0.5.
    dim : Hashable, optional
        The dimension along which to solve for the leading edge, by default ``"eV"``.
    direction : {"positive", "negative"}, optional
        Direction from the curve maximum in which to solve. ``"positive"`` solves
        toward larger coordinate values, while ``"negative"`` solves toward smaller
        coordinate values.
    on_failure : {"nan", "raise"}, optional
        How to handle curves where the requested edge cannot be estimated.
        ``"nan"`` returns ``NaN`` for those curves, while ``"raise"`` propagates
        the failure as a ``ValueError``.

    Returns
    -------
    leading_edge : xr.DataArray
        A DataArray containing the leading edge coordinate for each curve in the input
        DataArray. The shape will be the same as the input DataArray, but without
        `dim`.
    """
    if dim not in darr.dims:
        raise ValueError(f"Dimension {dim!r} not found in input DataArray")
    if direction not in {"positive", "negative"}:
        raise ValueError("direction must be 'positive' or 'negative'")
    if on_failure not in {"nan", "raise"}:
        raise ValueError("on_failure must be 'nan' or 'raise'")

    return xr.apply_ufunc(
        _minimize_func,
        darr,
        input_core_dims=[[dim]],
        dask="parallelized",
        output_dtypes=[float],
        vectorize=True,
        kwargs={
            "coord": darr[dim].values,
            "fraction": fraction,
            "direction": direction,
            "on_failure": on_failure,
        },
    )


# Monkey patch xarray to make fast interpolator available

_get_interpolator_nd_original = xarray.core.missing._get_interpolator_nd
_get_interpolator_original = xarray.core.missing._get_interpolator


def _get_interpolator_fast(method, **kwargs):
    if method == "linearfast":
        method = "linear"
        # For 1D interpolation, always fall back to scipy
    return _get_interpolator_original(method, **kwargs)


def _get_interpolator_nd_fast(method, **kwargs):
    if method == "linearfast":
        # For ND interpolation, return the fast interpolator
        return interpn, kwargs
    return _get_interpolator_nd_original(method, **kwargs)


xarray.core.missing._get_interpolator = _get_interpolator_fast  # type: ignore[assignment]
xarray.core.missing._get_interpolator_nd = _get_interpolator_nd_fast
