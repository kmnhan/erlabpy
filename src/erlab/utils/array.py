"""Utility functions for working with numpy and xarray."""

__all__ = [
    "apply_dataarray_func",
    "broadcast_args",
    "check_arg_2d_darr",
    "check_arg_has_no_nans",
    "check_arg_uniform_dims",
    "effective_decimals",
    "ensure_same_coord_names",
    "is_dims_uniform",
    "is_monotonic",
    "is_uniform_spaced",
    "minmax_darr",
    "sort_coord_order",
    "to_native_endian",
    "trim_na",
    "uniform_dims",
    "unique_decimals",
]

import functools
import typing
from collections.abc import Callable, Collection, Hashable, Iterable, Mapping, Sequence

import numpy as np
import numpy.typing as npt
import xarray as xr


def _match_coordinate_chunks(data: xr.DataArray) -> xr.DataArray:
    """Align lazy coordinates without chunking eager ones or creating indexes."""
    if data.chunks is not None:
        chunks = data.variable.chunksizes
        coords = {
            name: var.chunk(chunks)
            for name, var in data.coords.variables.items()
            if var.chunks is not None
        }
        if coords:
            return data.assign_coords(xr.Coordinates(coords, indexes={}))
    return data


def _with_core_chunks(arg: typing.Any, dims: Sequence[Hashable]) -> typing.Any:
    """Join only split axes required by one kernel. Keep independent scans lazy."""
    if (
        not dims
        or not isinstance(arg, (xr.DataArray, xr.Variable))
        or arg.chunks is None
    ):
        return arg
    chunks = {
        dim: -1
        for dim in dims
        if dim in arg.dims and len(arg.chunks[arg.get_axis_num(dim)]) > 1
    }
    if not chunks:
        return arg
    if isinstance(arg, xr.Variable):
        return arg.chunk(chunks)
    data = arg.variable.chunk(chunks).data
    return _match_coordinate_chunks(arg.copy(deep=False, data=data))


def _apply_parallel_ufunc(
    func: Callable[..., typing.Any],
    *args: typing.Any,
    input_core_dims: Sequence[Sequence[Hashable]],
    **kwargs: typing.Any,
) -> typing.Any:
    """Use the kernel's declared dimensions for both chunking and evaluation."""
    inputs = [
        _with_core_chunks(arg, dims)
        for arg, dims in zip(args, input_core_dims, strict=True)
    ]
    return xr.apply_ufunc(
        func, *inputs, input_core_dims=input_core_dims, dask="parallelized", **kwargs
    )


def _coord_inc(darr: xr.DataArray, dim: Hashable) -> float:
    """Return coordinate increment for a dimension.

    If a dimension has only one coordinate value, return 1.0.

    This function assumes that the coordinate along the given dimension is uniformly
    spaced.

    Parameters
    ----------
    darr
        Input DataArray.
    dim
        Dimension name to compute the increment for.

    Returns
    -------
    float
        Absolute difference between the first two coordinate values, or ``1.0`` if the
        coordinate has only one value.
    """
    values = darr[dim].values
    if values.size > 1:
        inc = abs(values[1] - values[0])
        if inc == 0:
            raise ValueError(f"Coordinate `{dim}` has constant spacing of 0.")
        return inc
    return 1.0


def _broadcast_args_wrap_result(
    result: typing.Any, broadcast_ref: xr.DataArray
) -> typing.Any:
    """Wrap broadcast-shaped NumPy outputs back into DataArray objects.

    Parameters
    ----------
    result
        Result returned by the decorated function.
    broadcast_ref
        Broadcasted reference array providing the output coordinates, dimensions, and
        attributes.

    Returns
    -------
    typing.Any
        The original result, with broadcast-shaped NumPy arrays converted to
        :class:`xarray.DataArray` objects.
    """
    if isinstance(result, np.ndarray) and result.shape == broadcast_ref.shape:
        return xr.DataArray(
            result,
            coords=broadcast_ref.coords,
            dims=broadcast_ref.dims,
            attrs=broadcast_ref.attrs,
        )

    if isinstance(result, tuple):  # pragma: no branch
        new_result = []
        for value in result:
            if isinstance(value, np.ndarray) and value.shape == broadcast_ref.shape:
                value = xr.DataArray(
                    value,
                    coords=broadcast_ref.coords,
                    dims=broadcast_ref.dims,
                    attrs=broadcast_ref.attrs,
                )
            new_result.append(value)
        return tuple(new_result)

    return result


def _broadcast_args_make_sample_args(
    args: tuple[typing.Any, ...],
    kwargs: dict[str, typing.Any],
    broadcast_params: dict[int | str, xr.DataArray],
    sample_shape: tuple[int, ...],
) -> tuple[list[typing.Any], dict[str, typing.Any]]:
    """Build sample NumPy arguments for output-shape and dtype inference.

    Parameters
    ----------
    args
        Positional arguments originally passed to the decorated function.
    kwargs
        Keyword arguments originally passed to the decorated function.
    broadcast_params
        Mapping of argument positions or names to broadcasted DataArray inputs.
    sample_shape
        Shape to use for synthetic NumPy arrays that replace DataArray inputs.

    Returns
    -------
    tuple of list and dict
        Positional and keyword arguments with broadcasted DataArray inputs replaced by
        zero-filled NumPy arrays of the requested shape.
    """
    sample_args, sample_kwargs = list(args), dict(kwargs)
    for key, value in broadcast_params.items():
        sample_value = np.zeros(sample_shape, dtype=value.dtype)
        if isinstance(key, int):
            sample_args[key] = sample_value
        else:
            sample_kwargs[key] = sample_value
    return sample_args, sample_kwargs


def _broadcast_args_infer_output_metadata(
    sample_result: typing.Any, broadcast_ref: xr.DataArray
) -> tuple[list[tuple[()]], list[np.dtype]]:
    """Infer gufunc output metadata for a broadcasted decorated function.

    Parameters
    ----------
    sample_result
        Result of calling the decorated function on synthetic NumPy inputs.
    broadcast_ref
        Broadcasted reference array used to validate output shapes.

    Returns
    -------
    output_core_dims
        Output core-dimension signatures for :func:`xarray.apply_ufunc`.
    output_dtypes
        Output dtypes for :func:`xarray.apply_ufunc`.

    Raises
    ------
    TypeError
        If the decorated function returns outputs that do not match the broadcasted
        input shape, or returns a non-array result when DataArray inputs are present.
    """
    expected_shape = tuple(1 for _ in broadcast_ref.shape)

    if isinstance(sample_result, np.ndarray):
        if sample_result.shape != expected_shape:
            raise TypeError(
                "broadcast_args only supports array outputs with the same "
                "broadcasted shape when DataArray inputs are provided."
            )
        return [()], [sample_result.dtype]

    if isinstance(sample_result, tuple):
        output_dtypes: list[np.dtype] = []
        for value in sample_result:
            if not isinstance(value, np.ndarray) or value.shape != expected_shape:
                raise TypeError(
                    "broadcast_args only supports tuple outputs whose arrays "
                    "match the broadcasted input shape when DataArray inputs are "
                    "provided."
                )
            output_dtypes.append(value.dtype)
        return [()] * len(sample_result), output_dtypes

    raise TypeError(
        "broadcast_args only supports NumPy array outputs when DataArray inputs "
        "are provided."
    )


def broadcast_args(func: Callable) -> Callable:
    """Decorate a function to broadcast all DataArray arguments.

    This decorator automatically broadcasts all DataArray args and kwargs to the same
    shape, and only passes pure NumPy arrays to the decorated function.

    If the decorated function returns a NumPy array with the same shape as the
    broadcasted DataArray arguments, a new unnamed DataArray will be created. Its
    dimensions and dimension coordinates come from all DataArray arguments. Other
    coordinates and attributes come from the first broadcasted DataArray. Positional
    arguments precede keyword arguments when selecting this reference array. The same
    rules apply to each array in a tuple result.

    .. versionchanged:: 3.28.0
        Dask outputs use the same coordinates and attributes as eager outputs.

    This is useful when working with functions that only accept pure NumPy arrays, or
    always returns a NumPy array, such as numba jit-compiled functions.

    Note
    ----
    - When used on numba functions in nopython mode, the decorated function will no
      longer be able to be called from another function compiled in nopython mode.
    - The decorated function will not be able to accept DataArray arguments.
    - Dask-backed DataArray arguments are applied lazily so that the decorated function
      still receives NumPy arrays.
    """

    @functools.wraps(func)
    def _wrapper(*args, **kwargs) -> typing.Any:
        # Find all DataArray arguments
        broadcast_params: dict[int | str, xr.DataArray] = {
            **{i: arg for i, arg in enumerate(args) if isinstance(arg, xr.DataArray)},
            **{k: v for k, v in kwargs.items() if isinstance(v, xr.DataArray)},
        }

        if len(broadcast_params) == 0:
            return func(*args, **kwargs)

        # Broadcast all DataArray arguments
        broadcast_params = dict(
            zip(
                broadcast_params.keys(),
                xr.broadcast(*broadcast_params.values()),
                strict=False,
            )
        )

        # Reference DataArray to use for creating the output DataArray
        broadcast_ref: xr.DataArray = next(iter(broadcast_params.values()))

        if all(v.chunks is None for v in broadcast_params.values()):
            npy_args, npy_kwargs = list(args), dict(kwargs)
            for k, v in broadcast_params.items():
                if isinstance(k, int):
                    npy_args[k] = v.data
                else:
                    npy_kwargs[k] = v.data

            return _broadcast_args_wrap_result(
                func(*npy_args, **npy_kwargs), broadcast_ref
            )

        sample_args, sample_kwargs = _broadcast_args_make_sample_args(
            args,
            kwargs,
            broadcast_params,
            tuple(1 for _ in broadcast_ref.shape),
        )
        output_core_dims, output_dtypes = _broadcast_args_infer_output_metadata(
            func(*sample_args, **sample_kwargs), broadcast_ref
        )
        ordered_keys = tuple(broadcast_params)

        def _apply_ufunc(*values):
            block_args, block_kwargs = list(args), dict(kwargs)
            for key, value in zip(ordered_keys, values, strict=False):
                if isinstance(key, int):
                    block_args[key] = value
                else:
                    block_kwargs[key] = value
            return func(*block_args, **block_kwargs)

        result = xr.apply_ufunc(
            _apply_ufunc,
            *(value.variable for value in broadcast_params.values()),
            dask="parallelized",
            output_core_dims=output_core_dims,
            output_dtypes=output_dtypes,
        )

        outputs = tuple(
            xr.DataArray(
                value.data,
                coords=broadcast_ref.coords,
                dims=broadcast_ref.dims,
                attrs=broadcast_ref.attrs,
            ).rename(None)
            for value in (result if isinstance(result, tuple) else (result,))
        )
        return outputs if isinstance(result, tuple) else outputs[0]

    return _wrapper


def minmax_darr(darr: xr.DataArray, *, skipna: bool = True) -> tuple[float, float]:
    """Return (min, max) for DataArrays, with efficient handling for dask.

    Parameters
    ----------
    darr
        The input DataArray.
    skipna
        Whether to skip NaN values.

    Returns
    -------
    mn
        The minimum value of the DataArray as a float.
    mx
        The maximum value of the DataArray as a float.
    """
    if darr.chunks is not None:
        import dask

        mn, mx = darr.min(skipna=skipna), darr.max(skipna=skipna)
        mn, mx = dask.compute(mn.data, mx.data)

    else:
        vals = darr.values
        if skipna:
            mn, mx = np.nanmin(vals), np.nanmax(vals)
        else:
            mn, mx = np.min(vals), np.max(vals)

    return float(mn), float(mx)


def is_uniform_spaced(arr: npt.NDArray, rtol=1.0e-5, atol=1.0e-8) -> bool:
    """Check if the given array is uniformly spaced.

    Constant arrays are also considered as uniformly spaced.

    Parameters
    ----------
    arr : array-like
        The input array.
    rtol : float, optional
        Relative tolerance passed to :func:`numpy.isclose`.
    atol : float, optional
        Absolute tolerance passed to :func:`numpy.isclose`.

    Returns
    -------
    bool
        `True` if the array is uniformly spaced and one-dimensional, `False` otherwise.

    Examples
    --------
    >>> is_uniform_spaced([1, 2, 3, 4])
    True
    >>> is_uniform_spaced([1, 2, 3, 5])
    False
    """
    arr = np.atleast_1d(np.array(arr, dtype=np.float64))

    if arr.ndim > 1:
        return False

    from erlab.utils._array_jit import _check_uniform

    return _check_uniform(np.ascontiguousarray(arr), rtol, atol)


def is_monotonic(arr: npt.NDArray, strict: bool = False) -> np.bool_:
    """Check if an array is monotonic.

    Parameters
    ----------
    arr : array-like
        The input array.
    strict : bool, optional
        If `True`, the array must be strictly monotonic, i.e., either strictly
        increasing or strictly decreasing. If `False`, the array can be non-decreasing
        or non-increasing.

    Returns
    -------
    bool
        `True` if the array is monotonic, `False` otherwise.
    """
    arr = np.atleast_1d(np.array(arr, dtype=float))
    dif = np.diff(arr)
    if strict:
        return np.all(dif > 0) or np.all(dif < 0)
    return np.all(dif >= 0) or np.all(dif <= 0)


def uniform_dims(darr: xr.DataArray, **kwargs) -> set[Hashable]:
    """Return the set of dimensions that are uniformly spaced.

    Parameters
    ----------
    darr
        The input xarray DataArray.
    **kwargs
        Additional keyword arguments passed to `is_uniform_spaced`.

    Returns
    -------
    dims
        A set of dimensions that are uniformly spaced.
    """
    return {d for d in darr.dims if is_uniform_spaced(darr[d].values, **kwargs)}


def is_dims_uniform(
    darr: xr.DataArray, dims: Iterable[Hashable] | None = None, **kwargs
) -> bool:
    """
    Check if the given dimensions of a DataArray have uniform spacing.

    Parameters
    ----------
    darr
        The DataArray to check.
    dims
        The dimensions to check. If `None`, all dimensions of the DataArray will be
        checked.
    **kwargs
        Additional keyword arguments to be passed to `is_uniform_spaced`.

    Returns
    -------
    bool
        `True` if all dimensions have uniform spacing, `False` otherwise.
    """
    if dims is None:
        dims = darr.dims

    return all(is_uniform_spaced(darr[dim].values, **kwargs) for dim in dims)


def _is_uniform_for_image_tool(values: npt.NDArray[np.float64]) -> bool:
    if values.size == 1:
        return True
    differences = np.diff(values)
    if differences[0] == 0.0:
        return False
    return np.allclose(
        differences,
        differences[0],
        rtol=3e-5,
        atol=3e-5,
        equal_nan=True,
    )


def _nonuniform_dim_name(darr: xr.DataArray, dim: Hashable) -> str | None:
    if not str(dim).endswith("_idx"):
        return None
    restored_name = str(dim).removesuffix("_idx")
    coordinate = darr.coords.get(restored_name)
    if coordinate is None:
        return None
    if (
        coordinate.ndim != 1
        or coordinate.dims != (dim,)
        or coordinate.size != darr.sizes[dim]
    ):
        return None
    try:
        values = coordinate.values.astype(np.float64)
    except (TypeError, ValueError):
        return None
    if _is_uniform_for_image_tool(values):
        return None
    return restored_name


def _make_dims_uniform(darr: xr.DataArray) -> xr.DataArray:
    """Replace nonuniform dimensions with index dimensions for image rendering."""
    nonuniform_dims = [
        str(dim)
        for dim in darr.dims
        if not _is_uniform_for_image_tool(
            np.asarray(darr[dim].values, dtype=np.float64)
        )
    ]
    for dim in nonuniform_dims:
        darr = darr.assign_coords(
            {f"{dim}_idx": (dim, np.arange(len(darr[dim]), dtype=np.float32))}
        ).swap_dims({dim: f"{dim}_idx"})
    return darr


def _nonuniform_dim_mapping(darr: xr.DataArray) -> dict[Hashable, Hashable]:
    """Return index-dimension replacements created for ImageTool rendering."""
    mapping: dict[Hashable, Hashable] = {}
    for dim in darr.dims:
        restored_name = _nonuniform_dim_name(darr, dim)
        if restored_name is not None:
            mapping[dim] = restored_name
    return mapping


def _applicable_nonuniform_dim_mapping(
    darr: xr.DataArray,
    dimension_mapping: Mapping[Hashable, Hashable],
) -> dict[Hashable, Hashable]:
    """Return recorded dimension replacements still represented by *darr*."""
    mapping: dict[Hashable, Hashable] = {}
    for index_dim, restored_dim in dimension_mapping.items():
        if index_dim not in darr.dims:
            continue
        coordinate = darr.coords.get(restored_dim)
        if coordinate is None:
            continue
        if (
            coordinate.ndim == 1
            and coordinate.dims == (index_dim,)
            and coordinate.size == darr.sizes[index_dim]
        ):
            mapping[index_dim] = restored_dim
    return mapping


def _restore_nonuniform_dims(
    darr: xr.DataArray,
    dimension_mapping: Mapping[Hashable, Hashable] | None = None,
) -> xr.DataArray:
    """Restore dimensions previously replaced by :func:`_make_dims_uniform`."""
    mapping = (
        _nonuniform_dim_mapping(darr)
        if dimension_mapping is None
        else _applicable_nonuniform_dim_mapping(darr, dimension_mapping)
    )
    if not mapping:
        return darr
    return darr.swap_dims(mapping).drop_vars(tuple(mapping), errors="ignore")


def check_arg_2d_darr(func: Callable) -> Callable:
    """Decorate a function to check if the first argument is a 2D DataArray."""

    @functools.wraps(func)
    def _wrapper(*args, **kwargs):
        if not isinstance(args[0], xr.DataArray) or args[0].ndim != 2:
            raise ValueError("Input must be a 2-dimensional xarray.DataArray")
        return func(*args, **kwargs)

    return _wrapper


def check_arg_uniform_dims(func: Callable) -> Callable:
    """Decorate a function to check if all dims in the first argument are uniform."""

    @functools.wraps(func)
    def _wrapper(*args, **kwargs):
        if not isinstance(args[0], xr.DataArray) or not is_dims_uniform(args[0]):
            raise ValueError("Coordinates for all dimensions must be uniformly spaced")
        return func(*args, **kwargs)

    return _wrapper


def check_arg_has_no_nans(func: Callable) -> Callable:
    """Decorate a function to check if the first argument has no NaNs."""

    @functools.wraps(func)
    def _wrapper(*args, **kwargs):
        if np.isnan(args[0]).any():
            raise ValueError("Input must not contain any NaN values")
        return func(*args, **kwargs)

    return _wrapper


def check_arg_has(
    dims: Collection[Hashable] | None = None, coords: Collection[Hashable] | None = None
) -> Callable:
    """Decorate a function to check its first argument.

    The first argument must be a DataArray that contains the given dimensions or
    coordinates.
    """
    if dims is None:
        dims = set()
    if coords is None:
        coords = set()

    def _decorator(func: Callable) -> Callable:
        @functools.wraps(func)
        def _wrapper(*args, **kwargs) -> typing.Any:
            if not isinstance(args[0], xr.DataArray):
                raise TypeError("Input must be a xarray.DataArray")

            if not set(dims).issubset(args[0].dims):
                raise ValueError(
                    "Input must have the following dimensions: "
                    f"{', '.join(str(s) for s in dims)}"
                )

            if not set(coords).issubset(args[0].coords.keys()):
                raise ValueError(
                    "Input must have the following coordinates: "
                    f"{', '.join(str(s) for s in coords)}"
                )

            return func(*args, **kwargs)

        return _wrapper

    return _decorator


def trim_na(darr: xr.DataArray, dims: Iterable[Hashable] | None = None) -> xr.DataArray:
    """Drop all-NaN coordinates from the edges of a DataArray.

    Parameters
    ----------
    darr
        The DataArray to trim.
    dims
        The dimensions along which to trim. If not provided, the data will be trimmed
        along all dimensions.

    Returns
    -------
    darr
        The trimmed DataArray.
    """
    if dims is None:
        dims = darr.dims
    for dim in dims:
        darr = _trim_na_edges(darr, dim)
    return darr


def _trim_na_edges(darr: xr.DataArray, dim: Hashable) -> xr.DataArray:
    # dims other than the one we're trimming
    other_dims: list[Hashable] = [d for d in darr.dims if d != dim]

    # Get 1D mask along 'dim' where all other dims are NaN
    mask_1d = darr.isnull().all(dim=other_dims).values

    if mask_1d.all():
        # If everything is NaN, just return an empty slice of that dim
        return darr.isel({dim: slice(0, 0)})

    # First index where line is NOT all-NaN
    start = int(np.argmax(~mask_1d))

    # Last index: work from the end
    end = int(len(mask_1d) - np.argmax(~mask_1d[::-1]))

    return darr.isel({dim: slice(start, end)})


def effective_decimals(step_or_coord: float | np.floating | npt.NDArray) -> int:
    """Calculate the effective number of decimal places for a given step size.

    This function determines the number of decimal places required to approximately
    represent a value in a linearly spaced array, given its step size. We assume that
    rounding to a decimal an order of magnitude smaller than the step size to be a good
    approximation.

    Parameters
    ----------
    step
        The step size for which to calculate the effective number of decimal places, or
        a coordinate array in which case the step size is calculated as the difference
        of the first two elements.

    Returns
    -------
    int
        The effective number of decimal places, calculated as the order of magnitude of
        ``step`` plus one.

        If the step size is zero, a default value of 3 is returned.
    """
    if isinstance(step_or_coord, np.ndarray):
        step = step_or_coord[1] - step_or_coord[0]
    else:
        step = step_or_coord

    if step == 0.0:
        return 3
    return int(np.clip(np.ceil(-np.log10(np.abs(step)) + 1), a_min=0, a_max=None))


def _calc_unique_dec(num: float) -> int:
    s = np.format_float_positional(num, unique=True, trim=".")
    _, sep, tail = s.partition(".")
    dec = len(tail) if sep else 0
    return min(dec, 15)


def unique_decimals(arr: npt.NDArray) -> int:
    """Compute digits needed to represent floating point values uniquely.

    This function determines the minimum number of decimal places required to uniquely
    represent floating point values in the given array.

    Parameters
    ----------
    arr
        The input array.

    Returns
    -------
    int
        The maximum number of decimal places.
    """
    arr = np.asarray(arr).ravel()
    if arr.size != 0:  # pragma: no branch
        return max(_calc_unique_dec(num) for num in arr)
    return 0


def sort_coord_order(
    darr: xr.DataArray,
    keys: Iterable[Hashable] | None = None,
    *,
    dims_first: bool = True,
) -> xr.DataArray:
    """Sort the coordinates of a DataArray in the given order.

    By default, DataArray represents the coordinates in the order they are given in the
    constructor. The order may become mixed up after performing operations; This
    function sorts them so that they are more easily readable.

    This has been raised as an `issue <https://github.com/pydata/xarray/issues/712>`_ in
    xarray, but it seems like it will not be implemented in the near future.

    Parameters
    ----------
    darr
        The DataArray to sort.
    keys
        The order in which to sort the coordinates. If not provided, the coordinates
        will retain their original order. If ``keys`` is not provided and ``dims_first``
        is False, this function will return the DataArray as is.
    dims_first
        If `True`, the dimensions will come first in the sorted DataArray. The order of
        the dimensions will not respect the order given in ``keys``, but will be sorted
        in the order they appear in the DataArray. If `False`, everything will be sorted
        in the order given in ``keys``.

    Returns
    -------
    darr
        The sorted DataArray.
    """
    if keys is None:
        if not dims_first:
            return darr
        keys = []

    ordered_coords: dict[Hashable, typing.Any] = {}
    coord_dict: dict[Hashable, typing.Any] = darr._coords.copy()

    if dims_first:
        for d in darr.dims:
            if d in coord_dict:
                # Move dimension coords to the front
                ordered_coords[d] = coord_dict.pop(d)

    for coord_name in keys:
        if coord_name in coord_dict:
            ordered_coords[coord_name] = coord_dict.pop(coord_name)

    # Reorder coordinate mapping without deep-copying attrs/data.
    out = darr.copy(deep=False)
    out._coords = ordered_coords | coord_dict
    return out


def to_native_endian(arr: npt.NDArray) -> npt.NDArray:
    """Convert an array to native endianness.

    Some Igor Pro files may contain data in big-endian format, which may be incompatible
    with numba functions. This function converts the array to native endianness.

    Parameters
    ----------
    arr : array-like
        The input array.

    Returns
    -------
    array
        The array in native endianness.
    """
    if arr.dtype.byteorder not in ("=", "|"):
        # Convert to native endianness
        arr = arr.astype(arr.dtype.newbyteorder("="))

    return arr


@typing.overload
def apply_dataarray_func(
    data: xr.DataArray,
    func: Callable[..., xr.DataArray],
    **kwargs,
) -> xr.DataArray: ...


@typing.overload
def apply_dataarray_func(
    data: xr.Dataset,
    func: Callable[..., xr.DataArray],
    **kwargs,
) -> xr.Dataset: ...


@typing.overload
def apply_dataarray_func(
    data: xr.DataTree,
    func: Callable[..., xr.DataArray],
    **kwargs,
) -> xr.DataTree: ...


def apply_dataarray_func(
    data: xr.DataArray | xr.Dataset | xr.DataTree,
    func: Callable[..., xr.DataArray],
    **kwargs,
) -> xr.DataArray | xr.Dataset | xr.DataTree:
    """Apply a function to a DataArray, Dataset, or DataTree.

    Parameters
    ----------
    data
        The input data.
    func
        The function to apply to each DataArray. The first positional argument must be a
        DataArray, and it must return a DataArray.
    **kwargs
        Additional keyword arguments to pass to ``func``.

    Returns
    -------
    DataArray or Dataset or DataTree
        The post-processed data with the same type as the input.
    """
    if isinstance(data, xr.DataArray):
        return func(data, **kwargs)

    if isinstance(data, xr.Dataset):
        return xr.Dataset(
            {k: func(v, **kwargs) for k, v in data.data_vars.items()},
            attrs=data.attrs,
        )

    if isinstance(data, xr.DataTree):
        return data.map_over_datasets(
            apply_dataarray_func, kwargs={"func": func, **kwargs}
        )

    raise TypeError(
        f"data must be a DataArray, Dataset, or DataTree, but got {type(data).__name__}"
    )


def ensure_same_coord_names(
    data_list: list[xr.DataArray] | list[xr.Dataset] | list[xr.DataTree],
) -> None:
    """Ensure all data has the same set of coordinate names.

    This function modifies the provided list in place by adding missing coordinates with
    NaN values to each DataArray, Dataset, or DataTree in the list.

    All inputs must be of the same type: either all DataArrays, all Datasets, or all
    DataTrees.

    This function is used by the data loading utilities to ensure that all files in a
    single load operation have the same set of coordinate names. This is required
    because some endstations produce files with missing header entries, possibly due to
    a bug in the data acquisition software.
    """
    if isinstance(data_list[0], xr.DataTree):
        all_coord_name_dict: dict[str, set[Hashable]] = {}
        for path, nodes in xr.group_subtrees(*data_list):
            all_coord_name_dict[path] = set().union(
                *(d.dataset.coords.keys() for d in nodes)
            )

        results: list[dict[str, xr.Dataset]] = [{} for _ in range(len(data_list))]
        for path, nodes in xr.group_subtrees(*data_list):
            for i, node in enumerate(nodes):
                missing = all_coord_name_dict[path] - set(node.dataset.coords.keys())
                results[i][path] = (
                    node.dataset.assign_coords(dict.fromkeys(missing, np.nan))
                    if missing
                    else node.dataset
                )
        for i, result in enumerate(results):
            data_list[i] = xr.DataTree.from_dict(result)
    elif isinstance(data_list[0], xr.DataArray):
        all_array_coord_names: set[Hashable] = set().union(
            *(d.coords.keys() for d in data_list)
        )
        for i, data in enumerate(data_list):
            missing = all_array_coord_names - set(data.coords.keys())
            if missing:
                data_list[i] = data.assign_coords(dict.fromkeys(missing, np.nan))
    else:
        all_dataset_coord_names: set[Hashable] = set().union(
            *(d.coords.keys() for d in data_list)
        )
        for i, data in enumerate(data_list):
            missing = all_dataset_coord_names - set(data.coords.keys())
            if missing:
                data_list[i] = data.assign_coords(dict.fromkeys(missing, np.nan))
