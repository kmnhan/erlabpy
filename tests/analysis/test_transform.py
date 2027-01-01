import concurrent.futures

import dask.callbacks
import numpy as np
import pandas as pd
import pytest
import scipy.ndimage
import xarray as xr
import xarray.testing

import erlab.analysis.transform
from erlab.analysis.transform import (
    _validate_shift_inputs,
    affine_coord,
    assign_coord,
    divide_by_coord,
    drop_scalar_coords,
    replace_coord,
    rotate,
    select_coord,
    shift,
    symmetrize,
    symmetrize_nfold,
)


def _symmetrize_nfold_reference(
    darr: xr.DataArray,
    fold: int,
    *,
    order: int,
    monkeypatch: pytest.MonkeyPatch,
    center: tuple[float, float] = (0.0, 0.0),
    mode: str = "constant",
) -> xr.DataArray:
    if not (
        np.issubdtype(darr.dtype, np.floating)
        or np.issubdtype(darr.dtype, np.complexfloating)
    ):
        darr = darr.astype(np.result_type(darr.dtype, float))
    with monkeypatch.context() as scipy_path:
        scipy_path.setattr(
            erlab.analysis.transform, "_NUMBA_AFFINE_DTYPES", frozenset()
        )
        return xr.concat(
            [
                rotate(
                    darr,
                    360.0 * idx / fold,
                    axes=("y", "x"),
                    center=center,
                    reshape=False,
                    order=order,
                    mode=mode,
                    cval=np.nan,
                    prefilter=order > 1,
                )
                for idx in range(fold)
            ],
            dim="rotation",
        ).mean("rotation", skipna=True)


def test_coordinate_edits_keep_lazy_spectra_and_associated_coordinates() -> None:
    data = xr.DataArray(
        np.arange(12.0).reshape(3, 4),
        dims=("scan", "pixel"),
        coords={"angle": ("scan", [1.0, 2.0, 3.0], {"units": "deg"})},
    ).chunk({"scan": 1})
    tasks = []
    with dask.callbacks.Callback(pretask=lambda key, *_: tasks.append(key)):
        calibrated = affine_coord(data, "angle", scale=2.0, offset=0.5)
        result = replace_coord(calibrated, "pixel", [0.0, 0.1, 0.3, 0.6])
        result = assign_coord(result, "label", ["a", "b", "c"], dim="scan")
        result = assign_coord(result, "hv", 21.25, add_only=True)
        result = drop_scalar_coords(result, "hv")
    assert not tasks
    assert result.chunks == data.chunks
    assert result.angle.chunks == data.angle.chunks
    assert tuple(result.coords) == ("angle", "pixel", "label")
    expected = data.compute().assign_coords(
        angle=("scan", [2.5, 4.5, 6.5], {"units": "deg"}),
        pixel=[0.0, 0.1, 0.3, 0.6],
        label=("scan", ["a", "b", "c"]),
    )
    xr.testing.assert_identical(result.compute(), expected)
    assert tuple(data.coords) == ("angle",)


def test_assign_coord_requires_one_value_per_point() -> None:
    data = xr.DataArray(np.ones(3), dims="scan")
    with pytest.raises(ValueError, match="dimension"):
        assign_coord(data, "temperature", [1, 2, 3])
    with pytest.raises(ValueError, match="one-dimensional"):
        assign_coord(data, "temperature", [[1, 2, 3]], dim="scan")
    with pytest.raises(ValueError, match="already exists"):
        assign_coord(data, "scan", [1, 2, 3], dim="scan", add_only=True)


@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.int16])
def test_select_coord_preserves_labels_and_uses_plot_precision(dtype) -> None:
    scan = xr.DataArray(
        np.ones(4),
        dims="x",
        coords={"temp": ("x", np.arange(4, dtype=dtype), {"units": "K"})},
    ).chunk(x=2)
    with dask.callbacks.Callback(pretask=lambda *_: pytest.fail("Loaded an array")):
        raw = select_coord(scan, "temp")
        profile = select_coord(scan, "temp", plot_dims=("x",))
    assert raw.dtype == dtype
    assert profile.dtype == (np.float32 if dtype is np.float32 else np.float64)
    assert profile.chunks == raw.chunks
    xr.testing.assert_identical(profile, scan.temp.astype(profile.dtype))
    with pytest.raises(ValueError, match="temp"):
        select_coord(scan, "temp", plot_dims=("x", "x"))


def test_divide_by_coord_keeps_lazy_spectra_and_broadcasts_by_name() -> None:
    spectra = xr.DataArray(
        [[2.0, 4.0, 6.0], [4.0, 12.0, 20.0]],
        dims=("scan", "energy"),
        coords={"current": ("scan", [2.0, 4.0])},
        name="intensity",
    ).chunk({"scan": 1, "energy": 2})
    result = divide_by_coord(spectra, "current")
    assert result.chunks == spectra.chunks
    expected = spectra.compute().copy(data=np.array([[1.0, 2.0, 3.0], [1.0, 3.0, 5.0]]))
    xr.testing.assert_identical(result.compute(), expected)


@pytest.mark.parametrize(
    ("value", "message"),
    [(0.0, "zero"), (1j, "real numbers"), (np.timedelta64(1, "s"), "real numbers")],
)
def test_divide_by_coord_rejects_invalid_divisors(value, message) -> None:
    data = xr.DataArray([1.0, 2.0], dims="x", coords={"current": value})
    with pytest.raises(ValueError, match=message):
        divide_by_coord(data, "current")


@pytest.mark.parametrize("use_dask", [False, True], ids=["no_dask", "dask"])
def test_rotate(use_dask) -> None:
    input_arr = xr.DataArray(
        np.arange(12).reshape((3, 4)).astype(float),
        dims=("y", "x"),
        coords={"y": [0.0, 1.0, 2.0], "x": [0.0, 1.0, 2.0, 3.0]},
    )
    if use_dask:
        input_arr = input_arr.chunk()
    expected_output = xr.DataArray(
        np.array([[3, 7, 11], [2, 6, 10], [1, 5, 9], [0, 4, 8]], dtype=float),
        dims=("y", "x"),
        coords={"y": [-3.0, -2.0, -1.0, 0.0], "x": [0.0, 1.0, 2.0]},
    )

    xarray.testing.assert_allclose(
        rotate(input_arr, 90, reshape=True, order=1), expected_output
    )
    xarray.testing.assert_allclose(
        rotate(
            input_arr,
            90,
            axes=("y", "x"),
            center={"x": 0, "y": 0},
            reshape=True,
            order=1,
        ),
        expected_output,
    )
    xarray.testing.assert_allclose(
        rotate(input_arr, 90, center={"x": 3, "y": 2}, reshape=True, order=1),
        xr.DataArray(
            np.array([[3, 7, 11], [2, 6, 10], [1, 5, 9], [0, 4, 8]], dtype=float),
            dims=("y", "x"),
            coords={"y": [2.0, 3.0, 4.0, 5.0], "x": [1.0, 2.0, 3.0]},
        ),
    )

    xarray.testing.assert_allclose(
        rotate(input_arr, 90, reshape=False, order=1),
        xr.DataArray(
            np.array(
                [
                    [0, 4, 8, np.nan],
                    [np.nan, np.nan, np.nan, np.nan],
                    [np.nan, np.nan, np.nan, np.nan],
                ],
                dtype=float,
            ),
            dims=("y", "x"),
            coords={"y": [0.0, 1.0, 2.0], "x": [0.0, 1.0, 2.0, 3.0]},
        ),
    )

    # Higher dimensional array
    input_arr = xr.DataArray(
        np.arange(24).reshape((3, 4, 2)).astype(float),
        dims=("y", "x", "z"),
        coords={"y": [0.0, 1.0, 2.0], "x": [0.0, 1.0, 2.0, 3.0], "z": [0.0, 1.0]},
    )
    if use_dask:
        input_arr = input_arr.chunk()
    xarray.testing.assert_allclose(
        rotate(input_arr, 90, reshape=True, order=1),
        xr.DataArray(
            np.array(
                [
                    [[6, 7], [14, 15], [22, 23]],
                    [[4, 5], [12, 13], [20, 21]],
                    [[2, 3], [10, 11], [18, 19]],
                    [[0, 1], [8, 9], [16, 17]],
                ],
                dtype=float,
            ),
            dims=("y", "x", "z"),
            coords={
                "y": [-3.0, -2.0, -1.0, 0.0],
                "x": [0.0, 1.0, 2.0],
                "z": [0.0, 1.0],
            },
        ),
    )

    # Test with associated coordinates
    input_arr = xr.DataArray(
        np.arange(12).reshape((3, 4)).astype(float),
        dims=("y", "x"),
        coords={
            "y": [0.0, 1.0, 2.0],
            "x": [0.0, 1.0, 2.0, 3.0],
            "yy": ("y", [0.0, 1.0, 2.0]),
        },
    )
    if use_dask:
        input_arr = input_arr.chunk()
    expected_output = xr.DataArray(
        np.array([[3, 7, 11], [2, 6, 10], [1, 5, 9], [0, 4, 8]], dtype=float),
        dims=("y", "x"),
        coords={"y": [-3.0, -2.0, -1.0, 0.0], "x": [0.0, 1.0, 2.0]},
    )

    with pytest.raises(
        ValueError, match="center must have keys matching the two rotation axes"
    ):
        rotate(input_arr, 90, center={"x": 0, "z": 0})

    with pytest.raises(
        ValueError, match="all coordinates along axes must be evenly spaced"
    ):
        rotate(
            xr.DataArray(
                np.arange(12).reshape((3, 4)).astype(float),
                dims=("y", "x"),
                coords={"y": [0.0, 1.0, 3.0], "x": [0.0, 1.0, 2.0, 3.0]},
            ),
            90,
        )


@pytest.mark.parametrize(
    ("dtype", "array_order", "read_only"),
    [
        pytest.param(np.float32, "C", False, id="float32-c-writeable"),
        pytest.param(np.float64, "F", True, id="float64-f-read-only"),
        pytest.param(np.complex64, "C", True, id="complex64-c-read-only"),
        pytest.param(np.complex128, "F", False, id="complex128-f-writeable"),
    ],
)
def test_rotate_linear_numba_dtype(dtype, array_order, read_only, monkeypatch) -> None:
    values = np.array(np.arange(63).reshape(7, 9), dtype=dtype, order=array_order)
    if np.issubdtype(dtype, np.complexfloating):
        values *= 1.0 + 0.5j
    values[2, 5] = np.nan
    values.setflags(write=not read_only)
    original = values.copy()
    darr = xr.DataArray(
        values,
        dims=("y", "x"),
        coords={"y": np.linspace(-1.2, 1.2, 7), "x": np.linspace(-2.0, 2.0, 9)},
    )
    kwargs = {
        "angle": 33.0,
        "axes": ("y", "x"),
        "center": (0.15, -0.2),
        "reshape": False,
        "order": 1,
        "mode": "constant",
        "cval": 0.25,
        "prefilter": False,
    }

    with monkeypatch.context() as scipy_path:
        scipy_path.setattr(
            erlab.analysis.transform, "_NUMBA_AFFINE_DTYPES", frozenset()
        )
        expected = rotate(darr, **kwargs)
    actual = rotate(darr, **kwargs)

    assert actual.dtype == np.dtype(dtype)
    xr.testing.assert_allclose(actual, expected)
    np.testing.assert_array_equal(values, original)
    assert values.flags.writeable == (not read_only)


@pytest.mark.parametrize(
    "missing_value",
    [
        pytest.param(complex(np.nan, 7.0), id="real-nan"),
        pytest.param(complex(7.0, np.nan), id="imaginary-nan"),
    ],
)
@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
def test_rotate_linear_numba_complex_nan_components(
    dtype, missing_value, monkeypatch
) -> None:
    values = np.arange(15, dtype=dtype).reshape(3, 5) + 1j * np.arange(
        100, 115, dtype=dtype
    ).reshape(3, 5)
    values[1, 2] = missing_value
    darr = xr.DataArray(
        values,
        dims=("y", "x"),
        coords={"y": np.arange(-1.0, 2.0), "x": np.arange(-2.0, 3.0)},
    )
    kwargs = {
        "angle": 0.0,
        "axes": ("y", "x"),
        "reshape": False,
        "order": 1,
        "mode": "constant",
        "cval": np.nan,
        "prefilter": False,
    }

    with monkeypatch.context() as scipy_path:
        scipy_path.setattr(
            erlab.analysis.transform, "_NUMBA_AFFINE_DTYPES", frozenset()
        )
        expected = rotate(darr, **kwargs)
    actual = rotate(darr, **kwargs)

    xr.testing.assert_allclose(actual.real, expected.real)
    xr.testing.assert_allclose(actual.imag, expected.imag)


@pytest.mark.parametrize(
    ("order", "mode", "dtype"),
    [
        pytest.param(1, "constant", np.int16, id="integer"),
        pytest.param(0, "constant", np.float64, id="nearest-order"),
        pytest.param(3, "constant", np.float64, id="spline-order"),
        pytest.param(1, "nearest", np.float64, id="boundary-mode"),
    ],
)
def test_rotate_scipy_fallback(order, mode, dtype, monkeypatch) -> None:
    def _fail_fast_path(*args, **kwargs) -> None:
        raise AssertionError("Numba fast path was used")

    monkeypatch.setattr(
        erlab.analysis.transform, "_apply_affine_linear", _fail_fast_path
    )
    darr = xr.DataArray(
        np.arange(63).reshape(7, 9).astype(dtype),
        dims=("y", "x"),
        coords={"y": np.linspace(-1.2, 1.2, 7), "x": np.linspace(-2.0, 2.0, 9)},
    )

    actual = rotate(
        darr,
        33.0,
        axes=("y", "x"),
        center=(0.15, -0.2),
        reshape=False,
        order=order,
        mode=mode,
        cval=0.0,
        prefilter=order > 1,
    )

    assert actual.shape == darr.shape
    assert actual.dtype == np.dtype(dtype)


@pytest.mark.parametrize(
    ("shape", "angle", "reshape", "nan_index"),
    [
        pytest.param((3, 5), 0.0, False, (2, 1), id="identity-stencil"),
        pytest.param((7, 9), 90.0, True, (4, 1), id="right-angle-reshape"),
    ],
)
def test_rotate_linear_numba_scipy_boundary_rounding(
    shape, angle, reshape, nan_index, monkeypatch
) -> None:
    values = np.arange(np.prod(shape), dtype=float).reshape(shape)
    values[nan_index] = np.nan
    darr = xr.DataArray(
        values,
        dims=("y", "x"),
        coords={
            "y": (np.arange(shape[0]) - (shape[0] - 1) / 2) * 0.4,
            "x": (np.arange(shape[1]) - (shape[1] - 1) / 2) * 0.4,
        },
    )
    kwargs = {
        "angle": angle,
        "axes": ("y", "x"),
        "center": (0.0, 0.0),
        "reshape": reshape,
        "order": 1,
        "mode": "constant",
        "cval": np.nan,
        "prefilter": False,
    }

    with monkeypatch.context() as scipy_path:
        scipy_path.setattr(
            erlab.analysis.transform, "_NUMBA_AFFINE_DTYPES", frozenset()
        )
        expected = rotate(darr, **kwargs)
    actual = rotate(darr, **kwargs)

    np.testing.assert_array_equal(np.isnan(actual), np.isnan(expected))
    xr.testing.assert_allclose(actual, expected)
    if angle == 90.0:
        expected_nan = np.zeros((9, 7), dtype=bool)
        expected_nan[7:, 3:5] = True
        np.testing.assert_array_equal(np.isnan(actual), expected_nan)


def test_rotate_linear_numba_dask_matches_eager(monkeypatch) -> None:
    values = np.arange(126, dtype=float).reshape(2, 7, 9)
    values[0, 2, 5] = np.nan
    darr = xr.DataArray(
        values,
        dims=("eV", "y", "x"),
        coords={
            "eV": [-0.1, 0.0],
            "y": np.linspace(-1.2, 1.2, 7),
            "x": np.linspace(-2.0, 2.0, 9),
        },
    )
    kwargs = {
        "angle": 33.0,
        "axes": ("y", "x"),
        "center": (0.15, -0.2),
        "reshape": False,
        "order": 1,
        "mode": "constant",
        "cval": np.nan,
        "prefilter": False,
    }
    expected = rotate(darr, **kwargs)

    def _fail_parallel_kernel(*args, **kwargs) -> None:
        raise AssertionError("Parallel Numba kernel was used inside a Dask task")

    monkeypatch.setattr(
        erlab.analysis.transform, "_apply_affine_linear_numba", _fail_parallel_kernel
    )
    construction_tasks = []

    with dask.callbacks.Callback(
        pretask=lambda key, *args: construction_tasks.append(key)
    ):
        actual = rotate(darr.chunk({"eV": 1, "y": 3, "x": 4}), **kwargs)

    assert construction_tasks == []
    assert actual.chunks is not None
    compute_tasks = []
    with dask.callbacks.Callback(pretask=lambda key, *args: compute_tasks.append(key)):
        computed = actual.compute(scheduler="threads")
    kernel_tasks = [
        key
        for key in compute_tasks
        if "apply_affine_linear" in str(key[0] if isinstance(key, tuple) else key)
    ]
    assert len(kernel_tasks) == 2
    xr.testing.assert_allclose(computed, expected)


def test_affine_linear_numba_worker_threads_use_serial(monkeypatch) -> None:
    darr = xr.DataArray(
        np.arange(63, dtype=float).reshape(7, 9),
        dims=("y", "x"),
        coords={"y": np.linspace(-1.2, 1.2, 7), "x": np.linspace(-2.0, 2.0, 9)},
    )
    rotate_kwargs = {
        "angle": 33.0,
        "axes": ("y", "x"),
        "center": (0.15, -0.2),
        "reshape": False,
    }
    symmetrize_kwargs = {
        "fold": 3,
        "axes": ("y", "x"),
        "center": (0.15, -0.2),
        "reshape": False,
    }
    expected_rotate = rotate(darr, **rotate_kwargs)
    expected_symmetrized = symmetrize_nfold(darr, **symmetrize_kwargs)

    def _fail_parallel_kernel(*args, **kwargs) -> None:
        raise AssertionError("Parallel Numba kernel was used inside a worker thread")

    monkeypatch.setattr(
        erlab.analysis.transform, "_apply_affine_linear_numba", _fail_parallel_kernel
    )
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as executor:
        rotate_future = executor.submit(rotate, darr, **rotate_kwargs)
        symmetrize_future = executor.submit(symmetrize_nfold, darr, **symmetrize_kwargs)
        actual_rotate = rotate_future.result()
        actual_symmetrized = symmetrize_future.result()

    xr.testing.assert_allclose(actual_rotate, expected_rotate)
    xr.testing.assert_allclose(actual_symmetrized, expected_symmetrized)


def test_rotate_reshape_dask_is_lazy_and_geometry_based() -> None:
    values = np.full((2, 3, 5), np.nan)
    darr = xr.DataArray(
        values,
        dims=("eV", "y", "x"),
        coords={
            "eV": [-0.1, 0.0],
            "y": np.arange(-1.0, 2.0),
            "x": np.arange(-2.0, 3.0),
        },
    )
    lazy = darr.chunk({"eV": 1, "y": 2, "x": 3})
    construction_tasks = []

    with dask.callbacks.Callback(
        pretask=lambda key, *args: construction_tasks.append(key)
    ):
        actual = rotate(
            lazy,
            30.0,
            axes=("y", "x"),
            center=(0.0, 0.0),
            reshape=True,
            order=1,
            mode="constant",
            cval=np.nan,
            prefilter=False,
        )

    assert construction_tasks == []
    assert actual.chunks is not None
    assert actual.sizes == {"eV": 2, "y": 5, "x": 6}
    np.testing.assert_allclose(actual.y, np.arange(-2.0, 3.0), atol=1e-14)
    np.testing.assert_allclose(actual.x, np.arange(-2.5, 3.0), atol=1e-14)

    expected = rotate(
        darr,
        30.0,
        axes=("y", "x"),
        center=(0.0, 0.0),
        reshape=True,
        order=1,
        mode="constant",
        cval=np.nan,
        prefilter=False,
    )
    computed = actual.compute(scheduler="threads")
    xr.testing.assert_allclose(computed, expected)


@pytest.mark.parametrize("use_dask", [False, True], ids=["no_dask", "dask"])
def test_shift(use_dask) -> None:
    # Create a test input DataArray
    darr = xr.DataArray(
        np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9]]).astype(float), dims=["x", "y"]
    )
    if use_dask:
        darr = darr.chunk(y=2)

    # Create a test shift DataArray
    shift_arr = xr.DataArray([1, 0, 2], dims=["x"])

    # Perform the shift operation
    shifted = shift(darr, shift_arr, along="y")

    # Define the expected result
    expected = xr.DataArray(
        np.array([[np.nan, 1.0, 2.0], [4.0, 5.0, 6.0], [np.nan, np.nan, 7.0]]),
        dims=["x", "y"],
    )

    # Check if the shifted array matches the expected result
    assert np.allclose(shifted, expected, equal_nan=True)


@pytest.mark.parametrize("order", ["ascending", "descending", "unsorted"])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_shift_skips_unnecessary_input_copy(order, dtype, monkeypatch) -> None:
    data = xr.DataArray(
        np.arange(24, dtype=dtype).reshape(2, 3, 4),
        dims=("x", "y", "z"),
        coords={"y": [0.0, 1.0, 2.0]},
        name="intensity",
        attrs={"units": "counts"},
    )
    data.values[0, 0, 0] = np.nan
    expected = shift(data, 0.5, along="y", assume_sorted=True)
    if order == "descending":
        data = data.isel(y=slice(None, None, -1))
    elif order == "unsorted":
        data = data.isel(y=[1, 0, 2])
    before = data.copy(deep=True)
    original_apply = xr.apply_ufunc
    inputs: list[xr.DataArray] = []

    def _check_apply(func, array, *args, **kwargs):
        inputs.append(array)
        if order != "unsorted":
            assert np.shares_memory(array.data, data.data)
        return original_apply(func, array, *args, **kwargs)

    def _unexpected_sort(*args, **kwargs):
        pytest.fail("Shift must not use the copying xarray sort path")

    monkeypatch.setattr(xr, "apply_ufunc", _check_apply)
    monkeypatch.setattr(xr.DataArray, "sortby", _unexpected_sort)

    actual = shift(data, 0.5, along="y")

    assert len(inputs) == 1
    xr.testing.assert_identical(actual, expected)
    xr.testing.assert_identical(data, before)


def test_shift_coords_ignores_nan_shifts_for_rigid_coordinate_shift() -> None:
    data = xr.DataArray(
        np.arange(6, dtype=float).reshape(2, 3),
        dims=("x", "y"),
        coords={"y": [10.0, 11.0, 12.0]},
    )
    shifts = xr.DataArray([2.0, np.nan], dims="x")

    shifted = shift(data, shifts, along="y", shift_coords=True)

    np.testing.assert_allclose(shifted.y, [12.0, 13.0, 14.0])


@pytest.mark.parametrize("use_dask", [False, True], ids=["no_dask", "dask"])
def test_shift_coords_preserves_integer_samples_next_to_nans(use_dask) -> None:
    data = xr.DataArray(
        np.tile([1.0, 2.0, np.nan, 4.0, 5.0], (3, 1)).T,
        dims=("eV", "alpha"),
        coords={"eV": np.arange(5.0), "channel": ("eV", np.arange(10.0, 15.0))},
    ).isel(eV=slice(None, None, -1))
    if use_dask:
        data = data.chunk({"eV": 2, "alpha": 1})
    offsets = xr.DataArray([-1.0, 0.0, 1.0], dims="alpha")

    actual = shift(data, offsets, along="eV", shift_coords=True)

    if use_dask:
        assert actual.chunksizes["eV"] == (7,)
    expected = xr.DataArray(
        [
            [1.0, 2.0, np.nan, 4.0, 5.0, np.nan, np.nan],
            [np.nan, 1.0, 2.0, np.nan, 4.0, 5.0, np.nan],
            [np.nan, np.nan, 1.0, 2.0, np.nan, 4.0, 5.0],
        ],
        dims=("alpha", "eV"),
        coords={
            "eV": np.arange(-1.0, 6.0),
            "channel": ("eV", [np.nan, 10.0, 11.0, 12.0, 13.0, 14.0, np.nan]),
        },
    )
    xr.testing.assert_identical(actual.compute(), expected.T)


@pytest.mark.parametrize("shift_coords", [False, True])
@pytest.mark.parametrize(
    "labels",
    [pd.Categorical(["a", "a", "b", "b"]), pd.array([1, None, 2, 3], dtype="Int64")],
    ids=["categorical", "nullable_integer"],
)
def test_shift_preserves_eager_auxiliary_coordinates(shift_coords, labels) -> None:
    data = xr.DataArray(np.arange(20.0).reshape(4, 5), dims=("channel", "time"))
    data = data.chunk({"channel": 2, "time": 2}).assign_coords(
        label=("channel", labels)
    )

    actual = shift(data, 0.5, "time", shift_coords=shift_coords)

    assert actual.chunksizes["channel"] == (2, 2)
    assert actual.label.chunks is None
    xr.testing.assert_identical(actual.label, data.label)


@pytest.mark.parametrize("shift_coords", [False, True])
def test_shift_preserves_lazy_unindexed_coordinate(shift_coords) -> None:
    data = (
        xr.DataArray(
            np.arange(15.0).reshape(3, 5),
            dims=("channel", "time"),
            coords={"channel": [10, 30, 20]},
        )
        .drop_indexes("channel")
        .chunk({"channel": 1})
    )
    tasks = []

    with dask.callbacks.Callback(pretask=lambda key, *args: tasks.append(key)):
        actual = shift(data, 0.25, "time", shift_coords=shift_coords)

    assert tasks == []
    assert "channel" not in actual.indexes
    assert actual.channel.chunks == ((1, 1, 1),)
    xr.testing.assert_identical(actual.channel, data.channel)


@pytest.mark.parametrize("lazy_offsets", [False, True])
def test_shift_coords_matches_auxiliary_chunks_to_data(lazy_offsets) -> None:
    data = xr.DataArray(
        np.arange(20.0).reshape(4, 5),
        dims=("channel", "time"),
        coords={"channel": np.arange(4), "tick": ("time", np.arange(5))},
    )
    # Add a NumPy coordinate after chunking the data and the time coordinate.
    data = data.chunk({"channel": 2, "time": 2}).assign_coords(
        gain=("channel", np.arange(4.0))
    )
    offsets = xr.DataArray([-1.0, 0.0, 0.0, 1.0], dims="channel")
    expected = shift(data.compute(), offsets, "time", shift_coords=True)
    if lazy_offsets:
        offsets = offsets.chunk({"channel": 1})

    actual = shift(data, offsets, "time", shift_coords=True)

    assert actual.chunksizes["time"] == (7,)
    assert actual.chunksizes["channel"] == ((1, 1, 1, 1) if lazy_offsets else (2, 2))
    xr.testing.assert_identical(actual.compute(), expected)


def test_shift_coords_lazy_offsets_allow_another_shift() -> None:
    # Only the auxiliary coordinate and offsets are Dask-backed.
    data = xr.DataArray(
        np.arange(10.0).reshape(2, 5),
        dims=("channel", "time"),
        coords={"tick": xr.DataArray(np.arange(5), dims="time").chunk()},
    )
    offsets = xr.DataArray([-1.0, 1.0], dims="channel").chunk({"channel": 1})

    expanded = shift(data, offsets, "time", shift_coords=True)

    assert expanded.chunksizes["time"] == (7,)
    actual = shift(expanded, 0.5, "time")
    xr.testing.assert_identical(
        actual.compute(), shift(expanded.compute(), 0.5, "time")
    )


@pytest.mark.parametrize("use_dask", [False, True], ids=["no_dask", "dask"])
def test_shift_coords_empty_batch(use_dask) -> None:
    data = xr.DataArray(
        np.empty((0, 2, 5)),
        dims=("batch", "channel", "time"),
        coords={"time": np.arange(5.0)},
    )
    if use_dask:
        data = data.chunk({"channel": 1, "time": 2})
    offsets = xr.DataArray([-1.0, 1.0], dims="channel")

    actual = shift(data, offsets, "time", shift_coords=True)

    if use_dask:
        assert actual.chunksizes["time"] == (7,)
    expected = xr.DataArray(
        np.empty((0, 2, 7)), dims=data.dims, coords={"time": np.arange(-1.0, 6.0)}
    )
    xr.testing.assert_identical(actual.compute(), expected)


@pytest.mark.parametrize(
    ("order", "mode", "prefilter"),
    [(1, "constant", False), (1, "reflect", False), (3, "constant", True)],
)
def test_shift_coords_interpolates_on_original_domain(order, mode, prefilter) -> None:
    data = xr.DataArray(
        np.arange(1.0, 11.0).reshape(2, 5),
        dims=("alpha", "eV"),
        coords={"eV": np.arange(5.0)},
    )
    offsets = xr.DataArray([-1.25, 1.25], dims="alpha")
    kwargs = {"order": order, "mode": mode, "prefilter": prefilter, "cval": 0.0}

    actual = shift(data, offsets, along="eV", shift_coords=True, **kwargs)

    grid = np.arange(-1.0, 6.0)
    np.testing.assert_array_equal(actual.eV, grid)
    for i, offset in enumerate(offsets.values):
        expected = scipy.ndimage.map_coordinates(
            data.values[i], [grid - offset], **kwargs
        )
        np.testing.assert_allclose(actual.values[i], expected)


def test_shift_keeps_fractional_offsets_and_fills_nonoverlapping_rows() -> None:
    data = xr.DataArray(np.tile([1.0, 2.0, 3.0], (3, 1)), dims=("alpha", "eV"))
    offsets = xr.DataArray([-4.0, 1.000001, 4.0], dims="alpha")

    actual = shift(data, offsets, along="eV", cval=0.0)

    np.testing.assert_allclose(actual, [[0, 0, 0], [0, 0, 1.999999], [0, 0, 0]])


@pytest.mark.parametrize("shift_coords", [False, True])
def test_shift_keeps_fraction_next_to_integer(shift_coords) -> None:
    data = xr.DataArray(np.arange(3.0), dims="time")
    offset = np.nextafter(1.0, 2.0)

    actual = shift(data, offset, "time", shift_coords=shift_coords)

    # Even the smallest increase beyond one sample moves the endpoint out of bounds.
    expected = np.array([np.nan, 2 - offset, 3 - offset])
    if not shift_coords:
        expected = np.array([np.nan, np.nan, 2 - offset])
    np.testing.assert_array_equal(actual, expected)


def test_shift_large_origin_preserves_fractional_displacement() -> None:
    data = xr.DataArray(
        np.arange(11.0), dims="time", coords={"time": np.linspace(1e7, 1e7 + 1, 11)}
    )

    actual = shift(data, -1e7 + 0.0125, "time", shift_coords=True)

    np.testing.assert_allclose(actual.time, np.linspace(0.0, 1.0, 11))
    np.testing.assert_allclose(actual, np.r_[np.nan, np.arange(1, 11) - 0.125])


def test_shift_float32_displacement_keeps_fraction() -> None:
    data = xr.DataArray(
        np.arange(1.0, 6.0),
        dims="position",
        coords={"position": np.linspace(0.0, 0.4, 5)},
    )
    offset = np.float32(0.3)

    actual = shift(data, offset, "position")

    np.testing.assert_array_equal(
        actual, [np.nan, np.nan, np.nan, np.nan, 5.0 - float(offset) / 0.1]
    )


@pytest.mark.parametrize(
    "time",
    [np.arange(8, dtype=np.float32) * 0.1, np.linspace(0, 1, 11, dtype=np.float32)],
)
def test_shift_coords_preserves_float32_labels(time) -> None:
    data = xr.DataArray(np.arange(time.size, dtype=float), coords={"time": time})

    actual = shift(data, 0.0, "time", shift_coords=True)

    np.testing.assert_array_equal(actual.time.values, time, strict=True)


def test_shift_uses_full_span_of_float32_coordinate() -> None:
    data = xr.DataArray(
        np.arange(1.0, 12.0),
        dims="position",
        coords={"position": np.linspace(0, 1, 11, dtype=np.float32)},
    )

    actual = shift(data, 0.8125, "position")

    # The span gives a spacing of 0.1 and a shift of 8.125 samples.
    np.testing.assert_array_equal(actual, [np.nan] * 9 + [1.875, 2.875])


def test_shift_integer_nearest_mode_preserves_samples_next_to_nans() -> None:
    data = xr.DataArray([1.0, np.nan, 3.0], dims="eV")

    actual = shift(data, 1.0, along="eV", mode="nearest")

    np.testing.assert_array_equal(actual, [1.0, 1.0, np.nan])


def test_shift_integer_data_respects_fill_value() -> None:
    data = xr.DataArray(np.arange(6).reshape(2, 3), dims=("alpha", "eV"))
    offsets = xr.DataArray([-1.0, 1.0], dims="alpha")

    actual = shift(data, offsets, "eV", shift_coords=True)
    np.testing.assert_array_equal(
        actual, [[0, 1, 2, np.nan, np.nan], [np.nan, np.nan, 3, 4, 5]]
    )

    finite = shift(data, offsets, "eV", shift_coords=True, cval=-1)
    assert finite.dtype == data.dtype
    np.testing.assert_array_equal(finite, [[0, 1, 2, -1, -1], [-1, -1, 3, 4, 5]])


@pytest.mark.parametrize("offset", [0.0, 0.5, 1.0])
def test_shift_unsigned_data_with_negative_fill(offset) -> None:
    data = xr.DataArray(np.arange(5, dtype=np.uint8), dims="x")

    actual = shift(data, offset, "x", cval=-1)

    np.testing.assert_array_equal(
        actual, shift(data.astype(float), offset, "x", cval=-1)
    )


@pytest.mark.parametrize("shift_coords", [False, True])
def test_shift_aligns_reversed_shift_index(shift_coords) -> None:
    data = xr.DataArray(
        np.arange(12, dtype=float).reshape(3, 4),
        dims=("x", "y"),
        coords={"x": ["a", "b", "c"], "y": [0.0, 1.0, 2.0, 3.0]},
    )
    ordered = xr.DataArray([0.0, 1.0, -1.0], dims="x", coords={"x": data.x})
    reversed_order = ordered.isel(x=slice(None, None, -1))

    expected = shift(data, ordered, along="y", shift_coords=shift_coords)
    actual = shift(data, reversed_order, along="y", shift_coords=shift_coords)

    xarray.testing.assert_identical(actual, expected)


@pytest.mark.parametrize("shift_coords", [False, True])
@pytest.mark.parametrize("use_dask", [False, True], ids=["no_dask", "dask"])
@pytest.mark.parametrize("scalar_shift", [False, True], ids=["vector", "scalar"])
def test_shift_ignores_auxiliary_correction_coordinates(
    shift_coords: bool, use_dask: bool, scalar_shift: bool
) -> None:
    data = xr.DataArray(
        np.arange(12.0).reshape(3, 4),
        dims=("x", "y"),
        coords={
            "x": ["a", "b", "c"],
            "y": [0.0, 1.0, 2.0, 3.0],
            "sample_temp": 10.0,
            "sample_position": ("x", [1.0, 2.0, 3.0]),
            "detector_position": ("y", [1.0, 2.0, 3.0, 4.0]),
        },
        name="intensity",
        attrs={"sample": "test"},
    )
    clean_shift = (
        xr.DataArray(1.0)
        if scalar_shift
        else xr.DataArray([0.0, 1.0, -1.0], dims="x", coords={"x": data.x})
    )
    correction = clean_shift.assign_coords(
        sample_temp=20.0, detector_position=-1.0, fit_source="reference"
    )
    if not scalar_shift:
        correction = correction.assign_coords(
            sample_position=("x", [4.0, 5.0, 6.0]),
            fit_position=("x", [7.0, 8.0, 9.0]),
            y=("x", [10.0, 11.0, 12.0]),
        ).isel(x=slice(None, None, -1))
        correction = correction.set_xindex("y")
    if use_dask:
        data = data.chunk({"x": 1, "y": -1})

    expected = shift(data, clean_shift, along="y", shift_coords=shift_coords)
    actual = shift(data, correction, along="y", shift_coords=shift_coords)

    xarray.testing.assert_identical(actual, expected)


@pytest.mark.parametrize("shift_coords", [False, True])
def test_shift_accepts_positional_dimensions(shift_coords) -> None:
    data = xr.DataArray(
        np.arange(12, dtype=float).reshape(3, 4),
        dims=("x", "y"),
        coords={"y": [0.0, 1.0, 2.0, 3.0]},
    )
    shifts = xr.DataArray([0.0, 1.0, -1.0], dims="x")

    actual = shift(data, shifts, along="y", shift_coords=shift_coords)
    expected = shift(
        data.assign_coords(x=[0, 1, 2]),
        shifts.assign_coords(x=[0, 1, 2]),
        along="y",
        shift_coords=shift_coords,
    ).drop_vars("x")

    xarray.testing.assert_identical(actual, expected)


@pytest.mark.parametrize(
    ("data_x", "shift_x"),
    [(["a", "b", "c"], None), (None, ["a", "b", "c"])],
    ids=["data-index-only", "shift-index-only"],
)
def test_shift_reconciles_one_sided_dimension_indexes(data_x, shift_x) -> None:
    data = xr.DataArray(
        np.arange(12, dtype=float).reshape(3, 4),
        dims=("x", "y"),
        coords={
            name: values
            for name, values in (("x", data_x), ("y", [0.0, 1.0, 2.0, 3.0]))
            if values is not None
        },
    )
    shifts = xr.DataArray(
        [0.0, 1.0, -1.0],
        dims="x",
        coords={} if shift_x is None else {"x": shift_x},
    )

    actual = shift(data, shifts, along="y")

    expected = xr.DataArray(
        [[0.0, 1.0, 2.0, 3.0], [np.nan, 4.0, 5.0, 6.0], [9.0, 10.0, 11.0, np.nan]],
        dims=("x", "y"),
        coords={
            name: values
            for name, values in (("x", data_x), ("y", [0.0, 1.0, 2.0, 3.0]))
            if values is not None
        },
    )

    xarray.testing.assert_identical(actual, expected)


@pytest.mark.parametrize("shift_coords", [False, True])
def test_shift_accepts_scalar_nan(shift_coords) -> None:
    data = xr.DataArray(
        np.arange(6, dtype=float).reshape(2, 3),
        dims=("x", "y"),
        coords={"y": [0.0, 1.0, 2.0]},
    )

    actual = shift(data, np.nan, along="y", shift_coords=shift_coords)

    xarray.testing.assert_identical(actual, data)


@pytest.mark.parametrize(
    ("coord", "message"),
    [
        ([0.0], "at least 2 points"),
        ([0.0, 0.0], "nonzero step"),
        ([0.0, 1.0, 3.0], "uniformly spaced"),
        ([0.0, np.nan, 2.0], "only finite values"),
        (["a", "b"], "numeric dtype"),
        (np.arange(3, dtype="timedelta64[ns]"), "numeric dtype"),
        ([0.0 + 0.0j, 1.0 + 0.0j], "real values"),
    ],
)
def test_validate_shift_inputs_rejects_invalid_along_coordinate(coord, message) -> None:
    data = xr.DataArray(np.zeros(len(coord)), dims="y", coords={"y": coord})

    with pytest.raises(ValueError, match=message):
        _validate_shift_inputs(data, 0.0, "y")


@pytest.mark.parametrize(
    ("shifts", "message"),
    [
        (xr.DataArray([0.0, 1.0], dims="z"), "not found"),
        (xr.DataArray([0.0, 1.0], dims="y"), "cannot be in"),
        (xr.DataArray([0.0, 1.0], dims="x"), "different size"),
        (xr.DataArray(["a", "b", "c"], dims="x"), "numeric dtype"),
        (xr.DataArray(np.timedelta64(1, "ms")), "numeric dtype"),
        (xr.DataArray([0.0j, 1.0j, 2.0j], dims="x"), "must be real"),
    ],
)
def test_validate_shift_inputs_rejects_invalid_shift(shifts, message) -> None:
    data = xr.DataArray(
        np.zeros((3, 4)),
        dims=("x", "y"),
        coords={"y": [0.0, 1.0, 2.0, 3.0]},
    )

    with pytest.raises(ValueError, match=message):
        _validate_shift_inputs(data, shifts, "y")


def test_validate_shift_inputs_rejects_mismatched_index() -> None:
    data = xr.DataArray(
        np.zeros((3, 4)),
        dims=("x", "y"),
        coords={"x": ["a", "b", "c"], "y": [0.0, 1.0, 2.0, 3.0]},
    )
    shifts = xr.DataArray([0.0, 1.0, 2.0], dims="x", coords={"x": ["a", "b", "d"]})

    with pytest.raises(ValueError, match="do not align exactly"):
        _validate_shift_inputs(data, shifts, "y")


def test_validate_shift_inputs_rejects_missing_along_dimension() -> None:
    data = xr.DataArray(np.zeros(3), dims="x")

    with pytest.raises(ValueError, match="Dimension y not found"):
        _validate_shift_inputs(data, 0.0, "y")


def test_shift_order1_optimized() -> None:
    arr = xr.DataArray(
        np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]),
        dims=["x", "y"],
        coords={"x": [0, 1], "y": [0, 1, 2]},
    )

    shifted = shift(
        arr,
        shift=1.0,
        along="y",
        shift_coords=False,
        order=1,
        mode="constant",
        prefilter=False,
    )

    expected = np.array([[np.nan, 1.0, 2.0], [np.nan, 4.0, 5.0]])
    np.testing.assert_allclose(shifted.values, expected, equal_nan=True)


@pytest.mark.parametrize("use_dask", [False, True], ids=["no_dask", "dask"])
def test_symmetrize_nfold(use_dask) -> None:
    coords = np.arange(-2.0, 3.0, dtype=float)
    darr = xr.DataArray(
        np.zeros((5, 5), dtype=int),
        dims=("ky", "kx"),
        coords={"ky": coords, "kx": coords},
    )
    darr.loc[{"ky": 0.0, "kx": 1.0}] = 1

    if use_dask:
        darr = darr.chunk(ky=2, kx=3)

    expected = xr.DataArray(
        np.zeros((5, 5), dtype=float),
        dims=("ky", "kx"),
        coords={"ky": coords, "kx": coords},
    )
    for ky, kx in ((0.0, 1.0), (1.0, 0.0), (0.0, -1.0), (-1.0, 0.0)):
        expected.loc[{"ky": ky, "kx": kx}] = 0.25

    sym = symmetrize_nfold(
        darr,
        4,
        axes=("ky", "kx"),
        center={"ky": 0.0, "kx": 0.0},
        reshape=False,
        order=1,
        mode="constant",
        cval=np.nan,
        prefilter=False,
    )

    assert np.issubdtype(sym.dtype, np.floating)
    xr.testing.assert_allclose(sym, expected)


@pytest.mark.parametrize(
    "dtype", [np.int16, np.float32, np.float64, np.complex64, np.complex128]
)
@pytest.mark.parametrize("array_order", ["C", "F"], ids=["c_order", "f_order"])
@pytest.mark.parametrize("read_only", [False, True], ids=["writeable", "read_only"])
def test_symmetrize_nfold_linear_numba_dtype(
    dtype, array_order, read_only, monkeypatch
) -> None:
    values = np.array(np.arange(63).reshape(7, 9), dtype=dtype, order=array_order)
    if np.issubdtype(dtype, np.complexfloating):
        values *= 1.0 + 0.5j
    values[2, 5] = np.nan if not np.issubdtype(dtype, np.integer) else 0
    values.setflags(write=not read_only)
    original = values.copy()
    darr = xr.DataArray(
        values,
        dims=("y", "x"),
        coords={"y": np.linspace(-1.2, 1.2, 7), "x": np.linspace(-2.0, 2.0, 9)},
    )
    center = (0.15, -0.2)

    expected = _symmetrize_nfold_reference(
        darr, 3, order=1, monkeypatch=monkeypatch, center=center
    )
    actual = symmetrize_nfold(
        darr,
        3,
        axes=("y", "x"),
        center=center,
        reshape=False,
        order=1,
        mode="constant",
        cval=np.nan,
        prefilter=False,
    )

    expected_dtype = (
        np.dtype(np.float64) if np.issubdtype(dtype, np.integer) else np.dtype(dtype)
    )
    assert actual.dtype == expected_dtype
    xr.testing.assert_allclose(actual, expected)
    np.testing.assert_array_equal(values, original)
    assert values.flags.writeable == (not read_only)


@pytest.mark.parametrize(
    ("order", "mode"),
    [(0, "constant"), (1, "constant"), (3, "constant"), (1, "nearest")],
)
def test_symmetrize_nfold_interpolation_orders(order, mode, monkeypatch) -> None:
    darr = xr.DataArray(
        np.arange(63, dtype=float).reshape(7, 9),
        dims=("y", "x"),
        coords={"y": np.linspace(-1.2, 1.2, 7), "x": np.linspace(-2.0, 2.0, 9)},
    )
    center = (0.15, -0.2)

    expected = _symmetrize_nfold_reference(
        darr,
        3,
        order=order,
        monkeypatch=monkeypatch,
        center=center,
        mode=mode,
    )
    actual = symmetrize_nfold(
        darr,
        3,
        axes=("y", "x"),
        center=center,
        reshape=False,
        order=order,
        mode=mode,
        cval=np.nan,
        prefilter=order > 1,
    )

    xr.testing.assert_allclose(actual, expected)


def test_symmetrize_nfold_linear_numba_nan_stencil(monkeypatch) -> None:
    values = np.arange(15, dtype=float).reshape(3, 5)
    values[1, 2] = np.nan
    darr = xr.DataArray(
        values,
        dims=("y", "x"),
        coords={"y": np.arange(-1.0, 2.0), "x": np.arange(-2.0, 3.0)},
    )

    expected = _symmetrize_nfold_reference(darr, 2, order=1, monkeypatch=monkeypatch)
    actual = symmetrize_nfold(
        darr,
        2,
        axes=("y", "x"),
        center=(0.0, 0.0),
        reshape=False,
        order=1,
        mode="constant",
        cval=np.nan,
        prefilter=False,
    )

    xr.testing.assert_allclose(actual, expected)


def test_symmetrize_nfold_reshape_dask_is_lazy_and_geometry_based() -> None:
    values = np.full((2, 3, 5), np.nan)
    darr = xr.DataArray(
        values,
        dims=("eV", "y", "x"),
        coords={
            "eV": [-0.1, 0.0],
            "y": np.arange(-1.0, 2.0),
            "x": np.arange(-2.0, 3.0),
        },
    )
    lazy = darr.chunk({"eV": 1, "y": 2, "x": 3})
    executed_tasks = []

    with dask.callbacks.Callback(pretask=lambda key, *args: executed_tasks.append(key)):
        actual = symmetrize_nfold(
            lazy,
            4,
            axes=("y", "x"),
            center=(0.0, 0.0),
            reshape=True,
            order=1,
            mode="constant",
            cval=np.nan,
            prefilter=False,
        )

    assert executed_tasks == []
    assert actual.chunks is not None
    assert actual.sizes == {"eV": 2, "y": 5, "x": 5}
    expected = symmetrize_nfold(
        darr,
        4,
        axes=("y", "x"),
        center=(0.0, 0.0),
        reshape=True,
        order=1,
        mode="constant",
        cval=np.nan,
        prefilter=False,
    )
    compute_tasks = []
    with dask.callbacks.Callback(pretask=lambda key, *args: compute_tasks.append(key)):
        computed = actual.compute(scheduler="threads")
    kernel_tasks = [
        key
        for key in compute_tasks
        if "apply_affine_linear" in str(key[0] if isinstance(key, tuple) else key)
    ]
    assert len(kernel_tasks) == 2
    xr.testing.assert_allclose(computed, expected)


def test_symmetrize_nfold_reshape_numba_matches_scipy(monkeypatch) -> None:
    darr = xr.DataArray(
        np.arange(15, dtype=float).reshape(3, 5),
        dims=("y", "x"),
        coords={
            "y": (np.arange(3) - 1) * 0.4,
            "x": (np.arange(5) - 2) * 0.4,
        },
    )
    kwargs = {
        "fold": 3,
        "axes": ("y", "x"),
        "center": (0.0, 0.0),
        "reshape": True,
        "order": 1,
        "mode": "constant",
        "cval": np.nan,
        "prefilter": False,
    }

    with monkeypatch.context() as scipy_path:
        scipy_path.setattr(
            erlab.analysis.transform, "_NUMBA_AFFINE_DTYPES", frozenset()
        )
        expected = symmetrize_nfold(darr, **kwargs)
    actual = symmetrize_nfold(darr, **kwargs)

    np.testing.assert_array_equal(np.isnan(actual), np.isnan(expected))
    xr.testing.assert_allclose(actual, expected)


def test_symmetrize_nfold_reshape_geometry_matches_scipy_support() -> None:
    darr = xr.DataArray(
        np.ones((11, 11)),
        dims=("y", "x"),
        coords={
            "y": (np.arange(11) - 5) * -0.4,
            "x": (np.arange(11) - 5) * 0.7,
        },
    )

    actual = symmetrize_nfold(darr, 3, axes=("y", "x"), reshape=True)

    assert actual.sizes == {"y": 21, "x": 11}
    np.testing.assert_allclose(actual.y, np.linspace(4.0, -4.0, 21), atol=1e-14)
    np.testing.assert_allclose(actual.x, np.linspace(-3.5, 3.5, 11), atol=1e-14)


def test_rotation_geometry_bounds_no_intersection() -> None:
    matrices = np.array([[[1.0, 0.0, 100.0], [0.0, 1.0, 100.0], [0.0, 0.0, 1.0]]])

    bounds = erlab.analysis.transform._rotation_geometry_bounds(
        matrices, (3, 3), (4, 5)
    )

    assert bounds == (0, 0, 0, 0)


@pytest.mark.parametrize(
    ("mode", "cval"),
    [pytest.param("constant", 0.25, id="finite-cval"), pytest.param("nearest", np.nan)],
)
def test_symmetrize_nfold_reshape_keeps_finite_padding(mode, cval) -> None:
    darr = xr.DataArray(
        np.ones((3, 5)),
        dims=("y", "x"),
        coords={"y": np.arange(-1.0, 2.0), "x": np.arange(-2.0, 3.0)},
    )

    actual = symmetrize_nfold(
        darr, 3, axes=("y", "x"), reshape=True, mode=mode, cval=cval
    )

    assert actual.sizes == {"y": 7, "x": 7}


def test_symmetrize_nfold_broadcasts_over_remaining_dims() -> None:
    coords = np.arange(-2.0, 3.0, dtype=float)
    darr = xr.DataArray(
        np.zeros((2, 5, 5), dtype=float),
        dims=("eV", "ky", "kx"),
        coords={"eV": [-0.1, 0.0], "ky": coords, "kx": coords},
    )
    darr.loc[{"eV": -0.1, "ky": 0.0, "kx": 1.0}] = 1.0
    darr.loc[{"eV": 0.0, "ky": 0.0, "kx": 2.0}] = 2.0

    expected = xr.DataArray(
        np.zeros((2, 5, 5), dtype=float),
        dims=("eV", "ky", "kx"),
        coords={"eV": [-0.1, 0.0], "ky": coords, "kx": coords},
    )
    for ky, kx in ((0.0, 1.0), (1.0, 0.0), (0.0, -1.0), (-1.0, 0.0)):
        expected.loc[{"eV": -0.1, "ky": ky, "kx": kx}] = 0.25
    for ky, kx in ((0.0, 2.0), (2.0, 0.0), (0.0, -2.0), (-2.0, 0.0)):
        expected.loc[{"eV": 0.0, "ky": ky, "kx": kx}] = 0.5

    sym = symmetrize_nfold(
        darr,
        4,
        axes=("ky", "kx"),
        center={"ky": 0.0, "kx": 0.0},
        reshape=False,
        order=1,
        mode="constant",
        cval=np.nan,
        prefilter=False,
    )

    xr.testing.assert_allclose(sym, expected)


def test_symmetrize_nfold_prefilter_matches_rotate_default() -> None:
    coords = np.arange(-4.0, 5.0, dtype=float)
    darr = xr.DataArray(
        np.zeros((9, 9), dtype=float),
        dims=("y", "x"),
        coords={"y": coords, "x": coords},
    )
    darr.loc[{"y": 0.0, "x": 1.0}] = 1.0

    expected = xr.concat(
        [
            rotate(
                darr,
                90.0 * idx,
                axes=("y", "x"),
                center={"y": 0.0, "x": 0.0},
                reshape=False,
                order=3,
                mode="constant",
                cval=np.nan,
            )
            for idx in range(4)
        ],
        dim="_preview_symmetry",
    ).mean("_preview_symmetry", skipna=True, keep_attrs=True)

    sym = symmetrize_nfold(
        darr,
        4,
        axes=("y", "x"),
        center={"y": 0.0, "x": 0.0},
        reshape=False,
        order=3,
        mode="constant",
        cval=np.nan,
    )

    xr.testing.assert_allclose(sym, expected)
    assert sym.sel(y=0.0, x=1.0).item() == pytest.approx(0.25)


def test_symmetrize_nfold_invalid_fold() -> None:
    darr = xr.DataArray(
        np.zeros((5, 5), dtype=float),
        dims=("y", "x"),
        coords={"y": np.arange(-2.0, 3.0), "x": np.arange(-2.0, 3.0)},
    )

    with pytest.raises(ValueError, match="fold must be at least 2"):
        symmetrize_nfold(darr, 1)


def test_symmetrize_nfold_non_uniform() -> None:
    darr = xr.DataArray(
        np.zeros((4, 4), dtype=float),
        dims=("y", "x"),
        coords={"y": [0.0, 1.0, 3.0, 6.0], "x": [0.0, 1.0, 2.0, 3.0]},
    )

    with pytest.raises(
        ValueError, match="all coordinates along axes must be evenly spaced"
    ):
        symmetrize_nfold(darr, 4)


def test_symmetrize_nfold_invalid_center() -> None:
    darr = xr.DataArray(
        np.zeros((5, 5), dtype=float),
        dims=("y", "x"),
        coords={"y": np.arange(-2.0, 3.0), "x": np.arange(-2.0, 3.0)},
    )

    with pytest.raises(
        ValueError, match="center must have keys matching the two rotation axes"
    ):
        symmetrize_nfold(darr, 4, center={"x": 0.0, "z": 0.0})


def test_symmetrize_nfold_preserves_attrs_and_drops_rotated_axis_coords() -> None:
    darr = xr.DataArray(
        np.zeros((5, 5), dtype=float),
        dims=("y", "x"),
        coords={
            "y": np.arange(5.0),
            "x": np.arange(5.0),
            "yy": ("y", np.arange(5.0)),
            "label": "sample",
        },
        attrs={"test_attr": 1},
    )
    darr.loc[{"y": 2.0, "x": 3.0}] = 1.0

    sym = symmetrize_nfold(darr, 4, center={"y": 2.0, "x": 2.0})

    assert "yy" not in sym.coords
    assert sym.coords["label"].item() == "sample"
    assert sym.attrs == {"test_attr": 1}


@pytest.mark.parametrize("use_dask", [False, True], ids=["no_dask", "dask"])
def test_symmetrize_nfold_defaults_to_reshape(use_dask) -> None:
    darr = xr.DataArray(
        np.zeros((3, 5), dtype=float),
        dims=("y", "x"),
        coords={"y": np.arange(-1.0, 2.0), "x": np.arange(-2.0, 3.0)},
    )
    darr.loc[{"y": 0.0, "x": 2.0}] = 1.0

    if use_dask:
        darr = darr.chunk()

    sym = symmetrize_nfold(
        darr,
        4,
        axes=("y", "x"),
        center={"y": 0.0, "x": 0.0},
        order=1,
        mode="constant",
        cval=np.nan,
        prefilter=False,
    )

    expected = xr.DataArray(
        np.array(
            [
                [np.nan, 0.0, 0.5, 0.0, np.nan],
                [0.0, 0.0, 0.0, 0.0, 0.0],
                [0.5, 0.0, 0.0, 0.0, 0.5],
                [0.0, 0.0, 0.0, 0.0, 0.0],
                [np.nan, 0.0, 0.5, 0.0, np.nan],
            ],
            dtype=float,
        ),
        dims=("y", "x"),
        coords={"y": np.arange(-2.0, 3.0), "x": np.arange(-2.0, 3.0)},
    )

    assert sym.sizes["y"] > darr.sizes["y"]
    xr.testing.assert_allclose(sym, expected)


@pytest.mark.parametrize(
    ("mode", "part", "expected"),
    [
        ("valid", "both", [3.0, 5.0, 7.0, 9.0, 10.0, 10.0, 9.0, 7.0, 5.0, 3.0]),
        ("valid", "below", [3.0, 5.0, 7.0, 9.0, 10.0]),
        ("valid", "above", [10.0, 9.0, 7.0, 5.0, 3.0]),
        (
            "full",
            "both",
            [1.5, 3.0, 5.0, 7.0, 9.0, 10.0, 10.0, 9.0, 7.0, 5.0, 3.0, 1.5],
        ),
        ("full", "below", [1.5, 3.0, 5.0, 7.0, 9.0, 10.0]),
        ("full", "above", [10.0, 9.0, 7.0, 5.0, 3.0, 1.5]),
    ],
)
def test_symmetrize(mode, part, expected):
    da = xr.DataArray(
        np.array([1, 2, 3, 4, 5, 6, 5, 4, 3, 2, 1, 0], dtype=float),
        dims="x",
        coords={"x": np.linspace(-6, 5, 12)},
    )
    da.attrs["sample"] = "Au"
    da.x.attrs["units"] = "eV"
    with xr.set_options(keep_attrs=False):
        sym_da = symmetrize(da, "x", center=0.0, mode=mode, part=part)
    assert sym_da.attrs == da.attrs
    assert sym_da.x.attrs == da.x.attrs
    expected = np.array(expected, dtype=float)
    np.testing.assert_allclose(sym_da.values, expected, rtol=1e-5)


@pytest.mark.parametrize(
    ("mode", "part", "expected"),
    [
        ("valid", "both", [3.0, 5.0, 7.0, 9.0, 10.0, 10.0, 9.0, 7.0, 5.0, 3.0]),
        ("valid", "below", [10.0, 9.0, 7.0, 5.0, 3.0]),
        ("valid", "above", [3.0, 5.0, 7.0, 9.0, 10.0]),
        (
            "full",
            "both",
            [1.5, 3.0, 5.0, 7.0, 9.0, 10.0, 10.0, 9.0, 7.0, 5.0, 3.0, 1.5],
        ),
        ("full", "below", [10.0, 9.0, 7.0, 5.0, 3.0, 1.5]),
        ("full", "above", [1.5, 3.0, 5.0, 7.0, 9.0, 10.0]),
    ],
)
def test_symmetrize_inverted(mode, part, expected):
    da = xr.DataArray(
        np.array([0, 1, 2, 3, 4, 5, 6, 5, 4, 3, 2, 1], dtype=float),
        dims="x",
        coords={"x": np.linspace(5, -6, 12)},
    )
    sym_da = symmetrize(da, "x", center=0.0, mode=mode, part=part)
    expected = np.array(expected, dtype=float)
    np.testing.assert_allclose(sym_da.values, expected, rtol=1e-5)


@pytest.mark.parametrize(
    ("mode", "part", "expected"),
    [
        (
            "valid",
            "both",
            [np.nan, np.nan, 7.0, 9.0, 10.0, 10.0, 9.0, 7.0, np.nan, np.nan],
        ),
        ("valid", "below", [np.nan, np.nan, 7.0, 9.0, 10.0]),
        ("valid", "above", [10.0, 9.0, 7.0, np.nan, np.nan]),
        (
            "full",
            "both",
            [1.5, 2.5, 3.5, 7.0, 9.0, 10.0, 10.0, 9.0, 7.0, 3.5, 2.5, 1.5],
        ),
        ("full", "below", [1.5, 2.5, 3.5, 7.0, 9.0, 10.0]),
        ("full", "above", [10.0, 9.0, 7.0, 3.5, 2.5, 1.5]),
    ],
)
def test_symmetrize_na(mode, part, expected):
    da = xr.DataArray(
        np.array([1, 2, 3, 4, 5, 6, 5, 4, 3, 2, np.nan, np.nan], dtype=float),
        dims="x",
        coords={"x": np.linspace(-6, 5, 12)},
    )
    sym_da = symmetrize(da, "x", center=0.0, mode=mode, part=part)
    expected = np.array(expected, dtype=float)
    np.testing.assert_allclose(sym_da.values, expected, rtol=1e-5)


def test_symmetrize_subtract():
    da = xr.DataArray(
        np.array([1, 2, 3, 4, 5, 6, 5, 4, 3, 2, 1, 0], dtype=float),
        dims="x",
        coords={"x": np.linspace(-6, 5, 12)},
    )
    sym_da = symmetrize(da, "x", center=0.0, subtract=True)
    expected = np.array(
        [1.5, 2.0, 2.0, 2.0, 2.0, 1.0, -1.0, -2.0, -2.0, -2.0, -2.0, -1.5], dtype=float
    )
    np.testing.assert_allclose(sym_da.values, expected, rtol=1e-5)


@pytest.mark.parametrize("use_dask", [False, True], ids=["numpy", "dask"])
def test_symmetrize_average_multidimensional_singleton_halves(
    use_dask: bool,
) -> None:
    da = xr.DataArray(
        [[1.0, 4.0], [2.0, 6.0]],
        dims=("batch", "x"),
        coords={"batch": ["a", "b"], "x": [1.1, 1.2]},
        name="intensity",
        attrs={"units": "counts"},
    )
    if use_dask:
        da = da.chunk()
    expected_sum = da.copy(data=[[5.0, 5.0], [8.0, 8.0]])
    expected_average = da.copy(data=[[2.5, 2.5], [4.0, 4.0]])

    summed = symmetrize(da, "x", center=1.15)
    averaged = symmetrize(da, "x", center=1.15, average=True)

    xr.testing.assert_allclose(summed, expected_sum)
    xr.testing.assert_allclose(averaged, expected_average)
    assert averaged.name == da.name
    assert averaged.attrs == da.attrs


@pytest.mark.parametrize(
    ("mode", "subtract", "expected"),
    [
        (
            "full",
            False,
            [1.5, 1.5, 2.5, 3.5, 4.5, 5.0, 5.0, 4.5, 3.5, 2.5, 1.5, 1.5],
        ),
        (
            "full",
            True,
            [1.5, 1.0, 1.0, 1.0, 1.0, 0.5, -0.5, -1.0, -1.0, -1.0, -1.0, -1.5],
        ),
        (
            "valid",
            False,
            [1.5, 2.5, 3.5, 4.5, 5.0, 5.0, 4.5, 3.5, 2.5, 1.5],
        ),
    ],
)
def test_symmetrize_average(mode, subtract, expected):
    da = xr.DataArray(
        np.array([1, 2, 3, 4, 5, 6, 5, 4, 3, 2, 1, 0], dtype=float),
        dims="x",
        coords={"x": np.linspace(-6, 5, 12)},
        name="intensity",
    )
    sym_da = symmetrize(
        da,
        "x",
        center=0.0,
        subtract=subtract,
        average=True,
        mode=mode,
    )
    np.testing.assert_allclose(sym_da.values, expected, rtol=1e-5)
    assert sym_da.name == da.name


@pytest.mark.parametrize("descending", [False, True])
def test_symmetrize_reuses_input_and_reflected_views(descending, monkeypatch) -> None:
    values = np.array([1, 2, 3, 4, 5, 6, 5, 4, 3, 2, 1, 0], dtype=float)
    data = xr.DataArray(
        np.broadcast_to(values[None, :, None], (2, 12, 3)).copy(),
        dims=("batch", "x", "z"),
        coords={"x": np.arange(-6.0, 6.0)},
        name="intensity",
        attrs={"units": "counts"},
    )
    if descending:
        data = data.isel(x=slice(None, None, -1))
    before = data.copy(deep=True)
    original_interp = xr.DataArray.interp
    original_where = xr.DataArray.where
    interpolated_inputs: list[xr.DataArray] = []

    def _check_interp(array, *args, **kwargs):
        interpolated_inputs.append(array)
        assert np.shares_memory(array.data, data.data)
        return original_interp(array, *args, **kwargs)

    def _unexpected_copy(*args, **kwargs):
        pytest.fail("Symmetrization must use slices instead of sorting or masking")

    def _check_where(array, *args, **kwargs):
        assert array.ndim != data.ndim
        return original_where(array, *args, **kwargs)

    monkeypatch.setattr(xr.DataArray, "interp", _check_interp)
    monkeypatch.setattr(xr.DataArray, "sortby", _unexpected_copy)
    monkeypatch.setattr(xr.DataArray, "where", _check_where)

    result = symmetrize(data, "x", mode="valid")

    expected = np.broadcast_to(
        np.array([3, 5, 7, 9, 10, 10, 9, 7, 5, 3])[None, :, None], (2, 10, 3)
    )
    assert len(interpolated_inputs) == 1
    np.testing.assert_array_equal(result.values, expected)
    np.testing.assert_array_equal(
        result.x, np.arange(-4.5, 5.0)[::-1] if descending else np.arange(-4.5, 5.0)
    )
    assert result.attrs == data.attrs
    xr.testing.assert_identical(data, before)


def test_symmetrize_non_uniform() -> None:
    # Test that symmetrize raises an error when the coordinate is non-uniform.
    da = xr.DataArray(
        np.array([1, 2, 3, 4], dtype=float),
        dims="x",
        coords={"x": np.array([0.0, 1.0, 3.0, 6.0])},  # non-evenly spaced
    )
    with pytest.raises(
        ValueError, match="Coordinate along dimension x must be uniformly spaced"
    ):
        symmetrize(da, "x", center=0.0)


def test_symmetrize_singleton_coord() -> None:
    da = xr.DataArray(
        np.array([1.0], dtype=float),
        dims="x",
        coords={"x": np.array([0.0])},
    )
    with pytest.raises(
        ValueError,
        match="Coordinate along dimension x must contain at least two values",
    ):
        symmetrize(da, "x", center=0.0)


@pytest.mark.parametrize("chunked", [False, True])
@pytest.mark.parametrize(
    ("mode", "expected"),
    [
        ("minmax", [[0, 0.5, 1], [0, 2 / 3, 1]]),
        ("min", [[0, 30000, 60000], [0, 40000, 60000]]),
        ("min_area", [[np.nan, np.nan, np.nan], [0, 12, 18]]),
    ],
)
def test_normalize_signed_range(chunked, mode, expected):
    scan = xr.DataArray(
        np.array([[-30000, 0, 30000], [-30000, 10000, 30000]], dtype=np.int16),
        dims=("scan", "energy"),
    )
    if chunked:
        scan = scan.chunk({"scan": 1})
    result = erlab.analysis.transform.normalize(scan, ("energy",), mode=mode)
    assert (result.chunks is not None) == chunked
    xr.testing.assert_allclose(result, xr.DataArray(expected, dims=scan.dims))


@pytest.mark.parametrize("chunked", [False, True])
def test_normalize_min_full_int64_range(chunked):
    scan = xr.DataArray(
        np.array([[-(2**63), 2**63 - 1], [2**62, 2**62 + 1]], dtype=np.int64),
        dims=("scan", "energy"),
    )
    if chunked:
        scan = scan.chunk({"scan": 1})
    result = erlab.analysis.transform.normalize(scan, ("energy",), mode="min")
    np.testing.assert_array_equal(
        result, np.array([[0, 2**64 - 1], [0, 1]], dtype=np.uint64)
    )


@pytest.mark.parametrize("mode", ["area", "min", "minmax", "min_area"])
def test_normalize_preserves_lazy_axes_and_name(mode):
    scan = xr.DataArray(
        np.arange(1.0, 25.0).reshape(2, 3, 4),
        coords={"x": [2, 4], "eV": [0.0, 1.0, 2.0], "z": np.arange(4)},
        name="intensity",
        attrs={"units": "counts"},
    )
    scan.eV.attrs["units"] = "eV"
    dims = ("x", "z")
    with xr.set_options(keep_attrs=True):
        shifted = scan if mode == "area" else scan - scan.min(dims)
        if mode in {"area", "min_area"}:
            expected = shifted / scan.mean(dims)
        elif mode == "minmax":
            expected = shifted / shifted.max(dims)
        else:
            expected = shifted
        source = scan.chunk({"x": 1, "eV": 2, "z": 2})
        tasks = []
        with (
            xr.set_options(arithmetic_broadcast=False),
            dask.callbacks.Callback(pretask=lambda key, *args: tasks.append(key)),
        ):
            actual = erlab.analysis.transform.normalize(source, dims, mode=mode)
        assert not tasks
        assert actual.chunks == source.chunks
        xr.testing.assert_identical(actual.compute(), expected)
