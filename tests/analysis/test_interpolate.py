import concurrent.futures

import numpy as np
import pytest
import scipy.interpolate
import xarray as xr
from pandas.errors import InvalidIndexError

import erlab
from erlab.analysis.interpolate import (
    interp,
    interp_uniform,
    interpn,
    leading_edge,
    slice_along_path,
    slice_along_vector,
)


@pytest.mark.parametrize("method", ["linear", "nearest"])
@pytest.mark.parametrize("chunked", [False, True])
def test_interp_grids_use_original_endpoints(method, chunked) -> None:
    source = xr.DataArray(
        np.arange(15.0).reshape(5, 3) ** 2,
        dims=("x", "y"),
        coords={"x": np.array([3.1, 4.5, 1.5, -1.0, 0.2], dtype=np.float32)},
        attrs={"units": "counts"},
    )
    if chunked:
        source = source.chunk({"x": 3, "y": 2})
    coords = {"x": (0.3, 2.0, 4.0, 8.0), "y": (0.5, 1.5)}
    fixed = interp(source, coords, method=method)
    uniform = interp_uniform(source, {"x": 7, "y": 1}, method=method)
    endpoints = source.x.values[[0, -1]].astype(float)
    for result, target in (
        (fixed, {dim: np.asarray(values) for dim, values in coords.items()}),
        (uniform, {"x": np.linspace(*endpoints, 7), "y": [0.0]}),
    ):
        assert (result.chunks is not None) == chunked
        xr.testing.assert_identical(result, source.interp(target, method=method))
    assert uniform.x.dtype == np.float64


@pytest.mark.parametrize("indexed", [True, False])
def test_interp_rejects_duplicate_coordinate_even_without_an_index(indexed) -> None:
    data = xr.DataArray([1.0, 2.0, 3.0], dims="x", coords={"x": [0, 1, 1]})
    if not indexed:
        data = data.drop_indexes("x")
    with pytest.raises(InvalidIndexError, match="unique"):
        interp(data, {"x": [0.5]})
    with pytest.raises(InvalidIndexError, match="unique"):
        interp_uniform(data, {"x": 5})


@pytest.mark.parametrize("count", [0, -2, True, 3.5])
def test_interp_uniform_rejects_invalid_count(count) -> None:
    with pytest.raises(ValueError, match="positive integer"):
        interp_uniform(xr.DataArray([1.0, 2.0], dims="x"), {"x": count})


def value_func_1d(x):
    return 2 * x**2 + 1


def value_func_2d(x, y):
    return 2 * x + 3 * y


def value_func_3d(x, y, z):
    return 2 * x + 3 * y - z


def value_func_4d(x, y, z, w):
    return 2 * x + 3 * y - z + w


x = np.linspace(0, 4, 5)
y = np.linspace(0, 5, 6)
z = np.linspace(0, 6, 7)
w = np.linspace(0, 7, 8)

values_1d = value_func_1d(*np.meshgrid(x, indexing="ij"))
values_2d = value_func_2d(*np.meshgrid(x, y, indexing="ij"))
values_3d = value_func_3d(*np.meshgrid(x, y, z, indexing="ij"))
values_4d = value_func_4d(*np.meshgrid(x, y, z, w, indexing="ij"))


@pytest.mark.parametrize("values", [values_1d, values_2d, values_3d, values_4d])
@pytest.mark.parametrize("point", [np.array([2.21, 2.67]), np.array([[2.21], [2.67]])])
@pytest.mark.parametrize("serial", [False, True])
def test_interpn_1d(values, point, serial) -> None:
    points = (x,)
    assert np.allclose(
        interpn(points, values, point, serial=serial),
        scipy.interpolate.interpn(
            points, values, point, method="linear", bounds_error=False
        ),
    )


@pytest.mark.parametrize("values", [values_2d, values_3d, values_4d])
@pytest.mark.parametrize(
    "point", [np.array([2.21, 3.12]), np.array([[2.21, 3.12], [2.67, 3.54]])]
)
@pytest.mark.parametrize("serial", [False, True])
def test_interpn_2d(values, point, serial) -> None:
    points = (x, y)
    assert np.allclose(
        interpn(points, values, point, serial=serial),
        scipy.interpolate.interpn(
            points, values, point, method="linear", bounds_error=False
        ),
    )


@pytest.mark.parametrize("values", [values_3d, values_4d])
@pytest.mark.parametrize("point", [np.array([[2.21, 3.12, 1.15], [2.67, 3.54, 1.03]])])
@pytest.mark.parametrize("serial", [False, True])
def test_interpn_3d(values, point, serial) -> None:
    points = (x, y, z)
    assert np.allclose(
        interpn(points, values, point, serial=serial),
        scipy.interpolate.interpn(
            points, values, point, method="linear", bounds_error=False
        ),
    )


@pytest.mark.parametrize("ndim", [1, 2, 3])
@pytest.mark.parametrize("serial", [False, True])
def test_interpn_uses_only_contributing_neighbors(ndim, serial):
    # The first axis has a non-binary step. Dividing by the estimated step
    # can put all three queries on the same side of the measured position.
    grid = np.linspace(-15.0, 15.0, 601)
    point = grid[299]
    queries = np.array(
        [np.nextafter(point, -np.inf), point, np.nextafter(point, np.inf)]
    )
    axes = (grid,) + (np.arange(2.0),) * (ndim - 1)
    targets = (queries,) + (np.full(3, 0.25),) * (ndim - 1)
    # Keep a trailing channel dimension to check vector-valued interpolation.
    values = np.full((*map(len, axes), 2), np.nan)
    values[299] = [7.0, 11.0]
    for step in (1, -1):
        result = interpn(
            (grid[::step], *axes[1:]), values[::step], targets, serial=serial
        )
        np.testing.assert_array_equal(result[1], [7.0, 11.0])
        assert np.isnan(result[[0, 2]]).all()


@pytest.mark.parametrize("ndim", [1, 2, 3])
@pytest.mark.parametrize("serial", [False, True])
def test_interpn_uses_measured_intervals_on_nearly_uniform_grid(ndim, serial):
    # Rounding can put a query on the opposite side of the estimated interval.
    # Use a nonlinear field so that either wrong interval changes the result.
    grid = np.arange(7.0)
    grid[2] += 1e-6
    grid[4] -= 1e-6
    axes = (grid,) * ndim
    values = sum(x**2 for x in np.meshgrid(*axes, indexing="ij"))
    queries = np.array([0.0, 2.0, grid[2], grid[4], 4.0, 6.0, 6.01])
    targets = tuple(np.roll(queries, i) for i in range(ndim))
    expected = scipy.interpolate.interpn(
        axes, values, np.stack(targets, axis=-1), bounds_error=False
    )
    interp = erlab.analysis.interpolate.FastInterpolator(axes, values)
    assert not interp.uneven_dims
    np.testing.assert_allclose(interp(targets, serial=serial), expected, rtol=1e-14)


@pytest.mark.parametrize("ndim", [1, 2, 3])
@pytest.mark.parametrize("execution", ["serial", "worker"])
def test_interpn_serial_dispatch(ndim, execution, monkeypatch) -> None:
    points = (x, y, z)[:ndim]
    values = (values_1d, values_2d, values_3d)[ndim - 1]
    targets = tuple(np.array([grid[0], grid[-1], -0.1, 0.37]) for grid in points)
    expected = scipy.interpolate.interpn(
        points, values, np.stack(targets, axis=-1), bounds_error=False
    )

    def fail_parallel_kernel(*args, **kwargs):
        raise AssertionError("Parallel interpolation was used in serial execution")

    monkeypatch.setattr(
        erlab.analysis.interpolate, f"_interp{ndim}", fail_parallel_kernel
    )
    if execution == "worker":
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as executor:
            futures = [
                executor.submit(interpn, points, values, targets) for _ in range(2)
            ]
            for future in futures:
                np.testing.assert_allclose(future.result(), expected)
    else:
        actual = interpn(points, values, targets, serial=True)
        np.testing.assert_allclose(actual, expected)


def test_slice_along_path() -> None:
    x = np.linspace(0, 10, 11)
    y = np.linspace(0, 10, 11)
    z = np.linspace(0, 10, 11)
    data = np.random.default_rng(1).random((11, 11, 11))
    darr = xr.DataArray(data, coords={"x": x, "y": y, "z": z}, dims=["x", "y", "z"])
    vertices = {"x": [0, 5, 10], "y": [0, 5, 10], "z": [0, 5, 10]}
    interp = slice_along_path(darr, vertices, step_size=1.0)

    np.testing.assert_allclose(
        interp.values,
        np.array(
            [
                0.51182162,
                0.71780756,
                0.59044693,
                0.2016458,
                0.40237743,
                0.44487846,
                0.65585751,
                0.52695829,
                0.77584909,
                0.73380143,
                0.65321432,
                0.80464538,
                0.68497213,
                0.583326,
                0.58202596,
                0.60825019,
                0.21265952,
            ]
        ),
    )

    np.testing.assert_allclose(interp.x.values, interp.y.values)
    np.testing.assert_allclose(interp.x.values, interp.z.values)

    np.testing.assert_allclose(
        interp.x.values,
        np.array(
            [
                0.0,
                0.625,
                1.25,
                1.875,
                2.5,
                3.125,
                3.75,
                4.375,
                5.0,
                5.625,
                6.25,
                6.875,
                7.5,
                8.125,
                8.75,
                9.375,
                10.0,
            ]
        ),
    )


def test_slice_along_vector() -> None:
    x = np.linspace(0, 1, 5)
    y = np.linspace(0, 1, 5)
    z = np.linspace(0, 1, 5)

    darr = xr.DataArray(
        np.random.default_rng(1).random((5, 5, 5)),
        coords={"x": x, "y": y, "z": z},
        dims=["x", "y", "z"],
    )

    # Test with tuple stretch
    interp = slice_along_vector(
        darr,
        center={"x": 0.5, "y": 0.3},
        direction={"x": np.sqrt(3), "y": 1.0},
        stretch=(0.1, 0.3),
    )

    np.testing.assert_allclose(
        interp.values,
        np.array(
            [
                [0.23207336, 0.59910469, 0.77890933, 0.84194666, 0.52078597],
                [0.18583922, 0.68822936, 0.28374755, 0.36078411, 0.42699386],
            ]
        ),
    )
    np.testing.assert_allclose(interp.x.values, np.array([0.41339746, 0.75980762]))
    np.testing.assert_allclose(interp.y.values, np.array([0.25, 0.45]))
    np.testing.assert_allclose(interp.z.values, z)
    np.testing.assert_allclose(interp.path.values, np.array([0.0, 0.4]))

    # Test with scalar stretch

    interp = slice_along_vector(
        darr,
        center={"x": 0.5, "y": 0.3},
        direction={"x": np.sqrt(3), "y": 1.0},
        stretch=0.2,
    )
    np.testing.assert_allclose(
        interp.values,
        np.array(
            [
                [0.4484835, 0.39773655, 0.60736742, 0.71743957, 0.60188075],
                [0.26960418, 0.5175887, 0.50620098, 0.45499338, 0.57402158],
            ]
        ),
    )
    np.testing.assert_allclose(interp.x.values, np.array([0.32679492, 0.67320508]))
    np.testing.assert_allclose(interp.y.values, np.array([0.2, 0.4]))
    np.testing.assert_allclose(interp.z.values, z)
    np.testing.assert_allclose(interp.path.values, np.array([0.0, 0.4]))

    # Test with 3D input
    interp = slice_along_vector(
        darr,
        center={"x": 0.5, "y": 0.3, "z": 0.5},
        direction={"x": np.sqrt(3), "y": 1.0, "z": 1.0},
        stretch=0.2,
    )
    np.testing.assert_allclose(interp.values, np.array([0.56640928, 0.52730286]))
    np.testing.assert_allclose(interp.x.values, np.array([0.34508067, 0.65491933]))
    np.testing.assert_allclose(interp.y.values, np.array([0.21055728, 0.38944272]))
    np.testing.assert_allclose(interp.path.values, np.array([0.0, 0.4]))


def test_fast_interpolator_from_xarray_matches_scipy() -> None:
    data = xr.DataArray(
        [[0.0, 1.0], [2.0, 3.0]],
        dims=("x", "y"),
        coords={"x": [0.0, 1.0], "y": [0.0, 1.0]},
    )
    interp = erlab.analysis.interpolate.FastInterpolator.from_xarray(data)

    points = np.array([[0.5, 0.5]])

    expected = scipy.interpolate.RegularGridInterpolator(
        (data.x.values, data.y.values),
        data.values,
        bounds_error=False,
        fill_value=np.nan,
    )(points)

    np.testing.assert_allclose(interp(points), expected)


@pytest.mark.parametrize("serial", [False, True])
def test_fast_interpolator_warns_for_uneven_coords(serial) -> None:
    x = np.array([0.0, 1.0, 3.0])
    y = np.array([0.0, 1.0, 2.0])
    values = value_func_2d(*np.meshgrid(x, y, indexing="ij"))
    interp = erlab.analysis.interpolate.FastInterpolator(
        (x, y), values, fill_value=np.nan
    )
    points = np.array([[0.5, 0.5]])

    with pytest.warns(RuntimeWarning, match="falling back to scipy"):
        res = interp(points, serial=serial)

    scipy_interp = scipy.interpolate.RegularGridInterpolator(
        (x, y), values, bounds_error=False, fill_value=np.nan
    )(points)

    np.testing.assert_allclose(res, scipy_interp)


def test_leading_edge_simple_step() -> None:
    eV = np.linspace(-1.0, 1.0, 401)
    edge = 0.2
    width = 0.03

    values = 1.0 / (1.0 + np.exp((eV - edge) / width))
    darr = xr.DataArray(values, dims=("eV",), coords={"eV": eV}, name="edc")

    out = leading_edge(darr, fraction=0.5)
    assert out.dims == ()
    assert float(out) == pytest.approx(edge, abs=1e-3)


def test_leading_edge_vectorized_over_other_dims() -> None:
    eV = np.linspace(-1.0, 1.0, 501)
    edges = np.array([-0.25, 0.35])
    width = 0.02

    ee, ev = np.meshgrid(edges, eV, indexing="ij")
    values = 1.0 / (1.0 + np.exp((ev - ee) / width))
    darr = xr.DataArray(values, dims=("idx", "eV"), coords={"idx": [0, 1], "eV": eV})

    out = leading_edge(darr, fraction=0.5)
    assert out.dims == ("idx",)
    np.testing.assert_allclose(out.values, edges, atol=1e-3)


def test_leading_edge_along_custom_dim() -> None:
    kx = np.linspace(-1.0, 1.0, 501)
    edges = np.array([-0.25, 0.35])
    width = 0.02

    ee, kk = np.meshgrid(edges, kx, indexing="ij")
    values = 1.0 / (1.0 + np.exp((kk - ee) / width))
    darr = xr.DataArray(values, dims=("idx", "kx"), coords={"idx": [0, 1], "kx": kx})

    out = leading_edge(darr, fraction=0.5, dim="kx")
    assert out.dims == ("idx",)
    np.testing.assert_allclose(out.values, edges, atol=1e-3)


def test_leading_edge_direction() -> None:
    eV = np.linspace(-1.0, 1.0, 801)
    width = 0.2
    values = np.exp(-((eV / width) ** 2))
    darr = xr.DataArray(values, dims=("eV",), coords={"eV": eV}, name="edc")
    expected_offset = width * np.sqrt(np.log(2.0))

    out_positive = leading_edge(darr, fraction=0.5, direction="positive")
    out_negative = leading_edge(darr, fraction=0.5, direction="negative")

    assert float(out_positive) == pytest.approx(expected_offset, abs=1e-3)
    assert float(out_negative) == pytest.approx(-expected_offset, abs=1e-3)


def test_leading_edge_unbracketed_curve_returns_nan() -> None:
    eV = np.linspace(-1.0, 1.0, 801)
    values = np.exp(-((eV / 0.2) ** 2))
    values[-1] = 0.75
    darr = xr.DataArray(values, dims=("eV",), coords={"eV": eV})

    out = leading_edge(darr)

    assert np.isnan(float(out))


def test_leading_edge_unbracketed_curve_can_raise() -> None:
    eV = np.linspace(-1.0, 1.0, 801)
    values = np.exp(-((eV / 0.2) ** 2))
    values[-1] = 0.75
    darr = xr.DataArray(values, dims=("eV",), coords={"eV": eV})

    with pytest.raises(ValueError, match="root bracket"):
        leading_edge(darr, on_failure="raise")


def test_leading_edge_vectorized_mixes_valid_and_nan_edges() -> None:
    eV = np.linspace(-1.0, 1.0, 801)
    width = 0.2
    good = np.exp(-((eV / width) ** 2))
    bad = good.copy()
    bad[-1] = 0.75
    darr = xr.DataArray(
        np.stack([good, bad]),
        dims=("idx", "eV"),
        coords={"idx": [0, 1], "eV": eV},
    )

    out = leading_edge(darr)

    assert out.dims == ("idx",)
    assert out.sel(idx=0).item() == pytest.approx(width * np.sqrt(np.log(2.0)))
    assert np.isnan(out.sel(idx=1).item())


def test_leading_edge_ignores_nan_samples() -> None:
    eV = np.linspace(-1.0, 1.0, 401)
    edge = 0.2
    values = 1.0 / (1.0 + np.exp((eV - edge) / 0.03))
    values[[0, 37, 240, 400]] = np.nan
    darr = xr.DataArray(
        np.stack([values, np.full_like(values, np.nan)]),
        dims=("idx", "eV"),
        coords={"eV": eV},
    )

    out = leading_edge(darr)

    assert out.sel(idx=0).item() == pytest.approx(edge, abs=1e-3)
    assert np.isnan(out.sel(idx=1).item())


def test_leading_edge_ignores_infinite_intensity_in_maximum() -> None:
    eV = np.linspace(-1.0, 1.0, 401)
    edge = 0.2
    values = 1.0 / (1.0 + np.exp((eV - edge) / 0.03))
    values[-1] = np.inf
    darr = xr.DataArray(values, dims=("eV",), coords={"eV": eV})

    out = leading_edge(darr)

    assert float(out) == pytest.approx(edge, abs=1e-3)


def test_leading_edge_ignores_intensity_at_nonfinite_coordinate() -> None:
    eV = np.linspace(-1.0, 1.0, 401)
    edge = 0.2
    values = 1.0 / (1.0 + np.exp((eV - edge) / 0.03))
    eV[0] = np.nan
    darr = xr.DataArray(values, dims=("eV",), coords={"eV": eV})

    out = leading_edge(darr)

    assert float(out) == pytest.approx(edge, abs=1e-3)


def test_leading_edge_reduces_spline_degree_for_sparse_curve() -> None:
    eV = np.array([0.0, 1.0, 2.0, 3.0])
    values = np.array([1.0, np.nan, np.nan, 0.0])
    darr = xr.DataArray(values, dims=("eV",), coords={"eV": eV})

    out = leading_edge(darr)

    assert float(out) == pytest.approx(1.5)


@pytest.mark.parametrize("on_failure", ["nan", "raise"])
def test_leading_edge_insufficient_finite_values_handle_failure(on_failure) -> None:
    coord = np.array([0.0, 1.0, 2.0, 3.0])
    values = np.array([np.nan, np.nan, 1.0, np.nan])

    if on_failure == "nan":
        out = erlab.analysis.interpolate._minimize_func(
            values, coord, 0.0, "positive", on_failure
        )
        assert np.isnan(out)
    else:
        with pytest.raises(ValueError, match="at least two finite"):
            erlab.analysis.interpolate._minimize_func(
                values, coord, 0.0, "positive", on_failure
            )


@pytest.mark.parametrize("on_failure", ["nan", "raise"])
def test_leading_edge_spline_errors_handle_failure(on_failure) -> None:
    coord = np.array([0.0, 0.0, 1.0, 2.0])
    values = np.array([1.0, 0.5, -1.0, -2.0])

    if on_failure == "nan":
        out = erlab.analysis.interpolate._minimize_func(
            values, coord, 0.0, "positive", on_failure
        )
        assert np.isnan(out)
    else:
        with pytest.raises(ValueError, match="duplicates"):
            erlab.analysis.interpolate._minimize_func(
                values, coord, 0.0, "positive", on_failure
            )


def test_leading_edge_zero_peak_returns_peak_coord() -> None:
    coord = np.array([0.0, 1.0, 2.0, 3.0])
    values = np.array([0.0, -1.0, -1.0, -1.0])

    out = erlab.analysis.interpolate._minimize_func(
        values, coord, 0.0, "positive", "raise"
    )

    assert out == 0.0


def test_leading_edge_zero_endpoint_returns_endpoint() -> None:
    coord = np.array([0.0, 1.0, 2.0, 3.0])
    values = np.array([1.0, 0.5, 0.2, 0.0])

    out = erlab.analysis.interpolate._minimize_func(
        values, coord, 0.0, "positive", "raise"
    )

    assert out == 3.0


@pytest.mark.parametrize("on_failure", ["nan", "raise"])
def test_leading_edge_zero_peak_and_endpoint_handle_failure(on_failure) -> None:
    coord = np.array([0.0, 1.0, 2.0, 3.0])
    values = np.array([0.0, -1.0, -1.0, 0.0])

    if on_failure == "nan":
        out = erlab.analysis.interpolate._minimize_func(
            values, coord, 0.0, "positive", on_failure
        )
        assert np.isnan(out)
    else:
        with pytest.raises(ValueError, match="single crossing"):
            erlab.analysis.interpolate._minimize_func(
                values, coord, 0.0, "positive", on_failure
            )


@pytest.mark.parametrize("on_failure", ["nan", "raise"])
def test_leading_edge_root_solver_errors_handle_failure(
    monkeypatch, on_failure
) -> None:
    def raise_value_error(*args, **kwargs):
        raise ValueError("solver failed")

    monkeypatch.setattr(scipy.optimize, "root_scalar", raise_value_error)
    coord = np.array([0.0, 1.0, 2.0, 3.0])
    values = np.array([1.0, 0.5, -0.5, -1.0])

    if on_failure == "nan":
        out = erlab.analysis.interpolate._minimize_func(
            values, coord, 0.0, "positive", on_failure
        )
        assert np.isnan(out)
    else:
        with pytest.raises(ValueError, match="solver failed"):
            erlab.analysis.interpolate._minimize_func(
                values, coord, 0.0, "positive", on_failure
            )


def test_leading_edge_invalid_direction_raises() -> None:
    darr = xr.DataArray(np.zeros(3), dims=("eV",), coords={"eV": [-1.0, 0.0, 1.0]})

    with pytest.raises(ValueError, match="direction"):
        leading_edge(darr, direction="left")


def test_leading_edge_invalid_dim_raises() -> None:
    darr = xr.DataArray(np.zeros(3), dims=("eV",), coords={"eV": [-1.0, 0.0, 1.0]})

    with pytest.raises(ValueError, match="Dimension"):
        leading_edge(darr, dim="kx")


def test_leading_edge_invalid_on_failure_raises() -> None:
    darr = xr.DataArray(np.zeros(3), dims=("eV",), coords={"eV": [-1.0, 0.0, 1.0]})

    with pytest.raises(ValueError, match="on_failure"):
        leading_edge(darr, on_failure="ignore")


def test_leading_edge_dask_parallelized() -> None:
    pytest.importorskip("dask.array")

    eV = np.linspace(-1.0, 1.0, 801)
    edges = np.array([-0.1, 0.0, 0.4])
    width = 0.02

    ee, ev = np.meshgrid(edges, eV, indexing="ij")
    values = 1.0 / (1.0 + np.exp((ev - ee) / width))
    values[:, ::37] = np.nan

    darr = xr.DataArray(
        values,
        dims=("idx", "eV"),
        coords={"idx": np.arange(edges.size), "eV": eV},
    ).chunk(eV=300, idx=2)

    out = leading_edge(darr, fraction=0.5)
    assert out.chunksizes["idx"] == (2, 1)
    np.testing.assert_allclose(out.compute().values, edges, atol=1e-3)


def test_slice_along_path_validations() -> None:
    darr = xr.DataArray(
        np.zeros((2, 2)), dims=("x", "y"), coords={"x": [0.0, 1.0], "y": [0.0, 1.0]}
    )

    with pytest.raises(ValueError, match="Dimension z"):
        slice_along_path(darr, {"z": [0, 1]})

    with pytest.raises(ValueError, match="same length"):
        slice_along_path(darr, {"x": [0, 1], "y": [0, 1, 2]})

    with pytest.raises(ValueError, match="finite"):
        slice_along_path(darr, {"x": [0, 1], "y": [0, 1]}, step_size=np.inf)

    with pytest.raises(ValueError, match="positive"):
        slice_along_path(darr, {"x": [0, 1], "y": [0, 1]}, step_size=-1.0)


def test_get_interp_func_invalid_dim_raises() -> None:
    with pytest.raises(ValueError, match="only supported for 2D or 3D"):
        erlab.analysis.interpolate._get_interp_func(4)
