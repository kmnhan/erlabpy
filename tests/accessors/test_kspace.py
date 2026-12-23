import re
import warnings

import dask.array
import numpy as np
import pytest
import scipy.optimize
import xarray
import xarray.testing

import erlab.accessors.kspace
import erlab.analysis.kspace
from erlab.accessors.kspace import IncompleteDataError
from erlab.constants import AxesConfiguration
from erlab.io.exampledata import generate_hvdep_cuts


@pytest.fixture
def density_map():
    return xarray.DataArray(
        np.ones((31, 25, 2)),
        dims=("alpha", "beta", "eV"),
        coords={
            "alpha": np.linspace(-60, 60, 31),
            "beta": np.linspace(-40, 40, 25),
            "eV": [-1.0, 0.0],
            "hv": 24.3,
            "xi": 0.0,
            "chi": 0.0,
        },
        attrs={"configuration": 1, "sample_workfunction": 4.3},
        name="density",
    )


def _record_output_blocks(monkeypatch):
    block_sizes = []
    interpolator = erlab.analysis.interpolate.FastInterpolator
    evaluate = interpolator.__call__

    def record_block(self, xi, *args, **kwargs):
        block_sizes.append(xi[0].size)
        return evaluate(self, xi, *args, **kwargs)

    monkeypatch.setattr(interpolator, "__call__", record_block)
    return block_sizes


@pytest.mark.parametrize("configuration", list(AxesConfiguration))
@pytest.mark.parametrize("hv_scan", [False, True])
@pytest.mark.parametrize("use_dask", [False, True])
@pytest.mark.filterwarnings(
    "ignore:The energy axis seems to be in terms of kinetic energy"
)
def test_convert_map_blocks_match_single_block(
    density_map, configuration, hv_scan, use_dask, monkeypatch
):
    data = density_map.astype(np.float32)
    data.data[:] = np.random.default_rng(42).normal(size=data.shape)
    data.data[15, 12, -1] = np.nan
    data.attrs["configuration"] = configuration.value
    data.kspace.angle_scales = {"alpha": 1.1, "beta": 0.9}
    data.kspace.offsets["delta"] = 5.0
    data = data.assign_coords(xi=4.0, chi=-2.0, monitor=("eV", [3, 7]))
    targets = {"kx": [0.1, -0.2, 0.0, 4.0], "ky": np.linspace(-0.3, 0.2, 7)}
    if hv_scan:
        data = data.drop_vars("hv").expand_dims(hv=[28.0, 25.0, 22.0])
        data.kspace.inner_potential = 10.0
        targets["kz"] = [2.7, 2.8, 2.9]
    else:
        data = data.assign_coords(eV=data.eV + 20.0)
    data.eV.attrs["units"] = "eV"
    data = data.expand_dims(repeat=[0, 1]).transpose()
    expected = data.kspace.convert(**targets)
    source = data.chunk({"repeat": 1}) if use_dask else data
    # Split the kinetic energy axis too when the photon energy is fixed.
    block_sizes = _record_output_blocks(monkeypatch)
    monkeypatch.setattr(
        erlab.accessors.kspace, "_MAP_BLOCK_BYTES", 512 if hv_scan else 64
    )
    actual = source.kspace.convert(**targets)
    if use_dask:
        assert not block_sizes
        assert actual.chunksizes["repeat"] == (1, 1)
        actual = actual.compute()
    assert max(block_sizes) < actual.isel(repeat=0, kx=0).size
    if not hv_scan:
        assert max(block_sizes) == 1
    assert sum(block_sizes) == actual.size
    assert actual.notnull().any()
    assert actual.sel(kx=4.0).isnull().all()
    xarray.testing.assert_identical(actual, expected)


@pytest.mark.parametrize("configuration", [1, 3])
@pytest.mark.parametrize("hv_scan", [False, True])
@pytest.mark.parametrize("use_dask", [False, True])
def test_convert_cut_blocks_match_single_block(
    density_map, configuration, hv_scan, use_dask, monkeypatch
):
    data = density_map.isel(beta=13)
    data.attrs.update(configuration=configuration, inner_potential=10.0)
    targets = {"kx": np.linspace(-0.3, 0.3, 7)}
    if hv_scan:
        data = data.drop_vars("hv").expand_dims(hv=[22.0, 26.0, 30.0])
        data = data.assign_coords(beta=("hv", [5.0, 4.8, 4.5]))
        targets["kz"] = np.linspace(2.8, 2.9, 4)
    data = data.copy(data=np.random.default_rng(42).normal(size=data.shape))
    expected = data.kspace.convert(**targets)
    block_sizes = _record_output_blocks(monkeypatch)
    monkeypatch.setattr(erlab.accessors.kspace, "_MAP_BLOCK_BYTES", 256)
    source = data.chunk(-1) if use_dask else data
    actual = source.kspace.convert(**targets).compute()
    assert max(block_sizes) <= 4
    assert sum(block_sizes) == actual.size
    assert actual.notnull().any()
    xarray.testing.assert_identical(actual, expected)


@pytest.mark.parametrize("energy_axis", [False, True])
@pytest.mark.parametrize("angular_map", [False, True])
@pytest.mark.parametrize("kinetic", [False, True])
@pytest.mark.parametrize("use_dask", [False, True])
@pytest.mark.filterwarnings(
    "ignore:The energy axis seems to be in terms of kinetic energy"
)
def test_convert_per_run_energy(
    density_map, energy_axis, angular_map, kinetic, use_dask
):
    data = density_map.expand_dims(run=[0, 1])
    if not energy_axis:
        data = data.isel(eV=0)
    if not angular_map:
        data = data.isel(beta=13)
    data = data.assign_coords(hv=24.0, eV=data.eV - 0.5 * data.run)
    data.kspace.analyzer_work_function = 4.5
    data = data.copy(data=np.random.default_rng(42).normal(size=data.shape))
    targets = {axis: [-0.1, 0.1] for axis in data.kspace.momentum_axes}
    source = data.assign_coords(eV=data.eV + 19.5) if kinetic else data
    if use_dask:
        source = source.chunk({"run": 1})
    actual = source.kspace.convert(**targets).compute()
    assert "eV" not in actual.xindexes
    for run in data.run.values:
        expected = data.sel(run=run).kspace.convert(**targets)
        xarray.testing.assert_identical(actual.sel(run=run), expected)


@pytest.mark.parametrize("angle", ["alpha", "beta"])
def test_convert_map_rejects_detector_dependent_energy(density_map, angle):
    # A matching target length cannot turn detector pixels into energy channels.
    data = density_map.isel(alpha=slice(13, 18), beta=slice(10, 15), eV=0)
    data = data.assign_coords(eV=(angle, [0.0, -1.0, -2.0, -1.0, 0.0]))
    with pytest.raises(ValueError, match=angle):
        data.kspace.convert(kx=[0.0, 0.1], ky=np.linspace(-0.2, 0.2, 5))


@pytest.mark.parametrize("use_dask", [False, True])
def test_convert_map_reuses_axes_without_reference_metadata(density_map, use_dask):
    data = density_map.isel(eV=-1)
    grid = {"kx": [-0.2, 0.0, 0.2], "ky": [0.1, 0.0, -0.1]}
    reference = data.assign_coords(hv=90.0, chi=23.0).kspace.convert(**grid)
    reference.kx.attrs["units"] = "Å⁻¹"

    source = data.chunk(-1) if use_dask else data
    actual = source.kspace.convert(kx=reference.kx, ky=reference.ky).compute()
    expected = data.kspace.convert(**grid)
    expected.kx.attrs["units"] = "Å⁻¹"
    xarray.testing.assert_identical(actual, expected)
    xarray.testing.assert_identical(actual.sel(ky=0.0), expected.isel(ky=1))


@pytest.mark.parametrize("configuration", list(AxesConfiguration))
@pytest.mark.parametrize("use_dask", [False, True])
def test_convert_cut_replaces_scalar_slit_coordinate(
    density_map, configuration, use_dask
):
    data = density_map.isel(beta=14)
    data.attrs.update(configuration=configuration.value, delta_offset=8.0)
    slit = data.kspace.slit_axis
    target = xarray.DataArray([-0.1, 0.1], dims=slit, attrs={"units": "Å⁻¹"})
    expected = data.kspace.convert(**{slit: target})
    source = data.assign_coords({slit: 0.2})
    if use_dask:
        source = source.chunk(-1)
    actual = source.kspace.convert(**{slit: target}).compute()
    xarray.testing.assert_identical(actual, expected)
    assert source[slit].item() == 0.2


@pytest.mark.parametrize("configuration", [1, 3])
@pytest.mark.parametrize("use_dask", [False, True])
def test_convert_singleton_beta_preserves_beta_dependent_binding_energy(
    density_map, configuration, use_dask
):
    data = density_map.assign_coords(
        eV=density_map.eV - 0.001 * density_map.beta,
        channel=("eV", ["low", "high"]),
    ).set_xindex("channel")
    data.attrs.update(configuration=configuration, delta_offset=8.0)
    data.eV.attrs["units"] = "eV"
    data.beta.attrs["units"] = "deg"
    data = data.copy(data=(data.alpha + data.beta + data.eV).values)
    targets = {data.kspace.slit_axis: [-0.1, 0.1]}
    expected = data.isel(beta=14).kspace.convert(**targets)
    source = data.isel(beta=[14])
    if use_dask:
        source = source.chunk(-1)
    actual = source.kspace.convert(**targets).compute()
    assert actual.notnull().all()
    xarray.testing.assert_identical(actual, expected)
    assert set(actual.xindexes) == set(expected.xindexes)


@pytest.mark.parametrize("angular_map", [False, True])
@pytest.mark.parametrize("hv_scan", [False, True])
@pytest.mark.parametrize("use_dask", [False, True])
@pytest.mark.parametrize("keep_attrs", ["default", False])
def test_convert_preserves_coordinate_metadata(
    density_map, angular_map, hv_scan, use_dask, keep_attrs
):
    data = density_map.assign_coords(
        temperature=17.0,
        channel=("eV", ["low", "high"]),
        monitor=("eV", [2.0, 3.0]),
        pixel=("alpha", np.arange(density_map.sizes["alpha"])),
    ).set_xindex("channel")
    if not angular_map:
        data = data.isel(beta=14)
    if hv_scan:
        data = data.drop_vars("hv").expand_dims(hv=[22.0, 26.0, 30.0])
        data.kspace.inner_potential = 10.0
    data.attrs["units"] = "counts"
    data.eV.attrs["units"] = "eV"
    data.temperature.attrs["units"] = "K"
    data.monitor.attrs["units"] = "mA"
    data.beta.attrs.update(units="deg", long_name="Deflection")
    targets = {
        axis: xarray.DataArray(
            [2.8, 2.9] if axis == "kz" else [0.0, 0.1],
            dims=axis,
            coords={"temperature": 99.0, "alpha": 12.0, "hv": 90.0, "reference": 1},
            attrs={"units": "Å⁻¹", "long_name": axis},
        )
        for axis in data.kspace.momentum_axes
    }
    source = data.chunk(-1) if use_dask else data.copy(deep=True)
    with xarray.set_options(keep_attrs=keep_attrs):
        result = source.kspace.convert(**targets).compute()

    xarray.testing.assert_identical(source, data)
    assert result.name == data.name
    assert result.attrs == data.attrs
    for axis, target in targets.items():
        assert result[axis].variable.identical(target.variable)
    for name, coord in data.coords.items():
        if set(coord.dims).issubset(result.dims):
            assert result[name].variable.identical(coord.variable)
        else:
            assert name not in result.coords
    assert "reference" not in result.coords
    if not angular_map:
        # A computed coordinate must not inherit the slit or deflection labels.
        assert not result[data.kspace.other_axis].attrs
    assert set(result.xindexes) == {"eV", "channel", *targets}


@pytest.mark.parametrize("kinetic", [False, True])
@pytest.mark.parametrize("angular_map", [False, True])
@pytest.mark.filterwarnings(
    "ignore:The energy axis seems to be in terms of kinetic energy"
)
def test_convert_unindexed_energy(density_map, angular_map, kinetic):
    data = density_map.assign_coords(eV=[19.0, 20.0]) if kinetic else density_map
    data = data.drop_indexes("eV")
    if not angular_map:
        data = data.isel(beta=13)
    grid = {axis: [-0.1, 0.1] for axis in data.kspace.momentum_axes}
    result = data.kspace.convert(**grid)
    assert "eV" not in result.xindexes
    np.testing.assert_allclose(result.eV, [-1.0, 0.0], atol=1e-12)


@pytest.mark.parametrize("angular_map", [False, True])
@pytest.mark.parametrize("use_dask", [False, True])
def test_convert_float32_kinetic_energy_endpoint(density_map, angular_map, use_dask):
    data = density_map.assign_coords(hv=np.float32(24.2), eV=np.float32([19.0, 20.0]))
    data.kspace.analyzer_work_function = 4.2
    edge, _ = erlab.analysis.kspace.get_kconv_forward(1)(-60.0, 0.0, 20.0)
    targets = {"kx": [edge]}
    if angular_map:
        targets["ky"] = [0.0]
    else:
        data = data.sel(beta=0.0)
    if use_dask:
        data = data.chunk(-1)
    with pytest.warns(UserWarning, match="kinetic energy"):
        result = data.kspace.convert(**targets).compute()
    assert result.isel(eV=-1).item() == pytest.approx(1.0)
    expected = data.eV.values.astype(float) - (float(data.hv) - 4.2)
    np.testing.assert_allclose(result.eV, expected, rtol=0.0, atol=1e-13)


@pytest.mark.parametrize("angular_map", [False, True])
@pytest.mark.parametrize("use_dask", [False, True])
def test_convert_kinetic_energy_metadata(density_map, angular_map, use_dask):
    data = density_map.assign_coords(eV=[19.0, 20.0])
    data.eV.attrs.update(units="eV", long_name="Kinetic energy", reference="Au")
    if not angular_map:
        data = data.isel(beta=14)
    source = data.chunk(-1) if use_dask else data
    targets = {axis: [0.0, 0.1] for axis in source.kspace.momentum_axes}
    with pytest.warns(UserWarning, match="kinetic energy") as caught:
        result = source.kspace.convert(**targets).compute()
    assert len(caught) == 1
    np.testing.assert_allclose(result.eV, [-1.0, 0.0], atol=1e-12)
    assert result.eV.attrs["units"] == "eV"
    assert result.eV.attrs["reference"] == "Au"
    assert result.eV.attrs["long_name"].lower() == "binding energy"
    assert source.eV.attrs["long_name"] == "Kinetic energy"


@pytest.mark.parametrize("angular_map", [False, True])
def test_convert_reads_lazy_grid_once(density_map, angular_map):
    data = density_map.expand_dims(hv=[22.0, 26.0, 30.0])
    data.kspace.inner_potential = 10.0
    if not angular_map:
        data = data.isel(beta=13)
    grid = {
        axis: xarray.DataArray(
            [2.8, 2.9] if axis == "kz" else [-0.1, 0.1],
            dims=axis,
            attrs={"units": "Å⁻¹"},
        )
        for axis in data.kspace.momentum_axes
    }
    expected = data.kspace.convert(**grid)
    reads = []

    @dask.delayed
    def read(axis):
        reads.append(axis)
        return grid[axis].values

    targets = {}
    for axis, coord in grid.items():
        values = dask.array.from_delayed(
            read(axis), shape=coord.shape, dtype=coord.dtype
        )
        targets[axis] = coord.copy(data=values)
        targets[axis].encoding["source"] = "reference.h5"

    with dask.config.set(scheduler="synchronous"):
        result = data.chunk(-1).kspace.convert(**targets)
        assert result.chunks is not None
        xarray.testing.assert_identical(result.compute(), expected)
    assert sorted(reads) == sorted(grid)
    assert all("source" not in result[axis].encoding for axis in grid)


@pytest.mark.parametrize("angular_map", [False, True])
@pytest.mark.parametrize("method", ["convert", "convert_coords"])
def test_conversion_reads_lazy_energy_once(density_map, angular_map, method):
    reads = []

    def delayed(name, values):
        @dask.delayed
        def read():
            reads.append(name)
            return values

        return dask.array.from_delayed(read(), shape=values.shape, dtype=values.dtype)

    data = density_map if angular_map else density_map.isel(beta=13)
    data.kspace.angle_resolution = 3.0
    data = data.drop_indexes("eV").assign_coords(monitor=("eV", [2.0, 3.0]))
    expected = getattr(data.kspace, method)(jacobian=True)
    energies = delayed("energy", np.array([24.3, -1.0, 0.0]))
    source = data.copy(data=delayed("intensity", data.values))
    source.hv.data = energies[0]
    source.eV.data = energies[1:].rechunk(1)
    source.monitor.data = delayed("monitor", data.monitor.values)
    original = source.eV.data

    with dask.config.set(scheduler="synchronous"):
        result = getattr(source.kspace, method)(jacobian=True)
        assert reads == ["energy"]
        assert result.chunks is not None
        assert source.eV.data is original
        xarray.testing.assert_identical(result.compute(), expected)
    assert sorted(reads) == ["energy", "intensity", "monitor"]
    assert set(result.xindexes) == set(expected.xindexes)


@pytest.mark.parametrize("configuration", [1, 3])
@pytest.mark.parametrize("method", ["convert", "convert_coords"])
def test_conversion_reads_lazy_angles_once(density_map, configuration, method):
    data = density_map.isel(beta=13).expand_dims(hv=[50.0, 60.0, 70.0])
    data.attrs.update(
        configuration=configuration, inner_potential=10.0, angle_resolution=3.0
    )
    data.xi.attrs["units"] = "deg"
    reads = []

    @dask.delayed
    def read(name):
        reads.append(name)
        return data[name].values

    source = data.copy()
    for name in ("beta", "xi", "chi"):
        source[name].data = dask.array.from_delayed(read(name), shape=(), dtype=float)
    original = source.xi.data

    def convert(scan):
        return getattr(scan.kspace, method)(jacobian=method == "convert_coords")

    expected = convert(data)
    with dask.config.set(scheduler="synchronous"):
        result = convert(source)
        assert result.xi.chunks is not None
        if configuration == 1:
            assert "chi" not in reads
        xarray.testing.assert_identical(result.compute(), expected)
    assert sorted(reads) == ["beta", "chi", "xi"]
    assert source.xi.data is original


@pytest.mark.parametrize("angular_map", [False, True])
def test_convert_kinetic_energy_is_local_to_one_conversion(density_map, angular_map):
    data = density_map.assign_coords(eV=[19.0, 20.0], monitor=("eV", [1.0, 2.0]))
    if not angular_map:
        data = data.isel(beta=14)
    data.kspace.angle_resolution = 3.0
    for work in (4.3, 4.8):
        data.kspace.analyzer_work_function = work
        with pytest.warns(UserWarning, match="kinetic energy") as caught:
            result = data.kspace.convert(jacobian=True)
        assert len(caught) == 1
        expected = data.eV.values - (data.hv.item() - work)
        np.testing.assert_allclose(result.eV, expected, atol=1e-12)
        assert result.monitor.variable.identical(data.monitor.variable)
        assert result.notnull().any()
    np.testing.assert_array_equal(data.eV, [19.0, 20.0])


@pytest.mark.parametrize("configuration", [1, 4])
@pytest.mark.parametrize("use_dask", [False, True])
def test_convert_kinetic_energy_with_beta_per_channel(
    density_map, configuration, use_dask
):
    data = density_map.isel(beta=13).assign_coords(
        hv=60.0, eV=[-0.5, 0.0], beta=("eV", [1.0, 3.0]), monitor=("eV", [0.6, 0.9])
    )
    data.attrs.update(configuration=configuration, analyzer_work_function=4.5)
    data.beta.attrs["units"] = "deg"
    data = data.copy(data=(data.alpha + data.beta).values)
    grid = {data.kspace.slit_axis: [-0.1, 0.1]}
    expected = data.kspace.convert(**grid)
    kinetic = data.assign_coords(eV=[55.0, 55.5])
    if use_dask:
        kinetic = kinetic.chunk(-1)
    with pytest.warns(UserWarning, match="kinetic energy"):
        actual = kinetic.kspace.convert(**grid).compute()
    assert actual.notnull().all()
    assert actual[data.kspace.other_axis].dims == actual.dims
    xarray.testing.assert_identical(actual, expected)


@pytest.mark.parametrize("use_dask", [False, True])
def test_convert_map_rejects_mismatched_axis_dimensions(density_map, use_dask):
    data = density_map.chunk(-1) if use_dask else density_map
    kx = xarray.DataArray([-0.2, 0.0, 0.2], dims="kx")
    ky = xarray.DataArray([0.1, 0.0, -0.1], dims="ky")
    # Equal lengths can hide a swapped dimension when assigning both axes at once.
    with pytest.raises(ValueError, match="kx"):
        data.kspace.convert(kx=ky, ky=kx)
    for wrong_axis in (kx, kx.variable, kx.to_index()):
        with pytest.raises(ValueError, match="ky"):
            data.kspace.convert(kx=kx, ky=wrong_axis)


@pytest.mark.parametrize("configuration", list(AxesConfiguration))
@pytest.mark.parametrize("use_dask", [False, True])
def test_convert_map_detector_edges(density_map, configuration, use_dask):
    limit = (
        24.0
        if configuration in (AxesConfiguration.Type1, AxesConfiguration.Type2)
        else 17.0
    )
    angles = np.array([-limit, 0.0, limit], dtype=np.float32)
    data = density_map.isel(alpha=slice(3), beta=slice(3), eV=-1).assign_coords(
        alpha=angles, beta=angles[::-1], hv=60.0
    )
    data.attrs["configuration"] = configuration.value
    data.kspace.analyzer_work_function = 4.5
    if use_dask:
        data = data.chunk(-1)
    measured = data.kspace.convert_coords()
    targets = {}
    for axis in ("kx", "ky"):
        edge = float(measured[axis].max())
        targets[axis] = [-edge - 1e-9, -edge, 0.0, edge, edge + 1e-9]
    result = data.kspace.convert(**targets).compute()
    expected = [np.nan, 1.0, 1.0, 1.0, np.nan]
    np.testing.assert_allclose(result.sel(kx=0.0), expected)
    np.testing.assert_allclose(result.sel(ky=0.0), expected)


@pytest.mark.parametrize("hv_scan", [False, True])
def test_convert_map_ignores_only_zero_weight_neighbors(density_map, hv_scan):
    # The requested kx lies between detector pixels. At ky = 0 only the
    # central beta row contributes. Negative ky needs the missing row too.
    data = density_map.where(density_map.beta <= 0.0)
    data.kspace.analyzer_work_function = 4.5
    grid = {"kx": [0.1], "ky": [0.0, -0.01]}
    if hv_scan:
        data = data.drop_vars("hv").expand_dims(hv=[22.0, 26.0, 30.0])
        data.kspace.inner_potential = 10.0
        grid["kz"] = [2.8]
    for scan in (data, data.isel(beta=slice(None, None, -1)).chunk(-1)):
        result = scan.kspace.convert(**grid).compute()
        np.testing.assert_allclose(result.sel(ky=0.0), 1.0)
        assert result.sel(ky=-0.01).isnull().all()


@pytest.mark.parametrize(
    ("configuration", "dim"), [(1, "alpha"), (4, "beta"), (3, "hv")]
)
def test_convert_map_recovers_measured_position(density_map, configuration, dim):
    data = density_map.isel(beta=slice(17), eV=-1).assign_coords(
        alpha=np.arange(-15.0, 16.0),
        beta=np.arange(-8.0, 9.0),
        hv=60.0,
        xi=2.0,
        chi=-2.0,
    )
    data.attrs.update(
        configuration=configuration,
        analyzer_work_function=4.5,
        inner_potential=10.0,
        delta_offset=8.0,
    )
    point = {"alpha": -1.0 if dim == "alpha" else 0.0, "beta": 0.0}
    if dim == "hv":
        data = data.drop_vars("hv").expand_dims(hv=np.arange(54.0, 67.0, 2.0))
        point["hv"] = 60.0

    # Round-trip an actual pixel, then move toward and away from a missing row.
    center = point.pop(dim)
    source = data.where(data[dim] != center - (2.0 if dim == "hv" else 1.0))
    positions = center + np.array([0.0, -1e-6, 1e-6])
    points = data.isel({dim: slice(3)}).assign_coords({dim: positions})
    measured = points.kspace.convert_coords().sel(point)
    grid = {k: measured[k].values for k in data.kspace.momentum_axes}
    for scan in (source, source[::-1, ::-1, ...].chunk(-1)):
        result = scan.kspace.convert(**grid).compute()
        diagonal = result.values[(np.arange(3),) * result.ndim]
        np.testing.assert_allclose(diagonal, [1.0, np.nan, 1.0])


def test_convert_map_roundoff_respects_sample_spacing(density_map):
    # The angular roundoff estimate exceeds a full step on this fine grid.
    data = density_map.isel(alpha=slice(3), eV=-1).assign_coords(
        alpha=[1e-13, 0.0, -1e-13]
    )
    data.values[:] = np.array([[1.0], [0.0], [-1.0]])
    edge = data.kspace.convert_coords().kx.sel(alpha=1e-13, beta=0.0).item()
    targets = edge * np.array([-2.0, -0.75, 0.75, 2.0])
    result = data.kspace.convert(kx=targets, ky=[0.0])
    np.testing.assert_allclose(result[:, 0], [np.nan, -0.75, 0.75, np.nan])


@pytest.mark.parametrize("dtype", [np.float16, np.float32])
@pytest.mark.parametrize("use_dask", [False, True])
@pytest.mark.filterwarnings("ignore:.*pandas.Index.*float16:FutureWarning")
def test_convert_map_low_precision_targets(density_map, dtype, use_dask):
    # Exactly representable target values lie on the first measured photon energy.
    low = erlab.analysis.kspace.hv_func(0.0, 0.0, 3.0, 10.0, 4.5, 0.0)
    data = (
        density_map.isel(eV=-1)
        .drop_vars("hv")
        .assign_coords(eV=dtype(0.0))
        .expand_dims(hv=low + np.arange(3))
    )
    data.kspace.inner_potential = 10.0
    data.kspace.analyzer_work_function = 4.5
    if use_dask:
        data = data.chunk(-1)
    targets = {
        axis: xarray.DataArray([dtype(value)], dims=axis, attrs={"units": "Å⁻¹"})
        for axis, value in (("kx", 0.0), ("ky", 0.0), ("kz", 3.0))
    }
    result = data.kspace.convert(method="nearest", **targets).compute()
    assert result.item() == 1.0
    for axis, target in targets.items():
        assert result[axis].dtype == dtype
        assert result[axis].variable.identical(target.variable)


@pytest.mark.parametrize("angular_map", [False, True])
@pytest.mark.filterwarnings("ignore:.*pandas.Index.*float16:FutureWarning")
def test_convert_low_precision_binding_energy(density_map, angular_map):
    data = density_map.assign_coords(eV=np.float16([-1.0, 0.0]))
    if not angular_map:
        data = data.sel(beta=0.0)
    targets = {axis: np.float16([0.1]) for axis in data.kspace.momentum_axes}
    actual = data.kspace.convert(**targets)
    assert actual.eV.dtype == data.eV.dtype
    np.testing.assert_array_equal(actual.eV, data.eV)
    np.testing.assert_allclose(actual, 1.0)


@pytest.mark.parametrize("work", [4.5, 4.3])
@pytest.mark.parametrize("use_dask", [False, True])
def test_convert_map_photon_energy_edges(density_map, work, use_dask):
    angles = np.linspace(-10.0, 10.0, 5, dtype=np.float32)
    data = (
        density_map.isel(alpha=slice(5), beta=slice(5), eV=-1)
        .drop_vars("hv")
        .assign_coords(alpha=angles, beta=angles)
        .expand_dims(hv=np.linspace(70.0, 50.0, 6, dtype=np.float32))
    )
    data.kspace.inner_potential = 10.0
    data.kspace.analyzer_work_function = work
    if use_dask:
        data = data.chunk(-1)
    measured = data.kspace.convert_coords().sel(alpha=5.0, beta=0.0, hv=[50.0, 70.0])
    low, high = measured.kz.values
    result = data.kspace.convert(
        kx=measured.kx.values,
        ky=[0.0],
        kz=[low - 1e-9, low, high, high + 1e-9],
        method="nearest",
    ).compute()
    np.testing.assert_allclose(result[0, 0, :2], [np.nan, 1.0])
    np.testing.assert_allclose(result[1, 0, 2:], [1.0, np.nan])


@pytest.mark.parametrize(
    ("method", "axis", "irregular", "largest_block"),
    [
        ("linear", "eV", False, 32),
        ("linear", "hv", False, 20),
        ("linear", "eV", True, 8),
        ("nearest", "eV", False, 12),
        ("cubic", "eV", False, 20),
        ("pchip", "eV", False, 1),
    ],
)
@pytest.mark.filterwarnings("ignore:Dimension.*not uniform:RuntimeWarning")
def test_map_block_budget(
    density_map, method, axis, irregular, largest_block, monkeypatch
):
    data = density_map.isel(eV=-1)
    targets = {"kx": [-0.2, 0.0, 0.4], "ky": np.linspace(-0.15, 0.15, 8)}
    if axis == "hv":
        data = data.drop_vars("hv").expand_dims(hv=np.linspace(23.0, 26.0, 4))
        data.kspace.inner_potential = 10.0
        targets["kz"] = np.linspace(2.77, 2.85, 4)
    else:
        data = data.drop_vars("eV").expand_dims(eV=np.linspace(-1.0, 0.0, 4))
    if irregular:
        data = data.assign_coords(alpha=data.alpha + 0.001 * data.alpha**2)
    data = data.copy(data=np.random.default_rng(42).random(data.shape))
    expected = data.kspace.convert(method=method, **targets)

    # Each row has four points. A single PCHIP query already needs more
    # than this budget for the 31 × 25 source plane.
    block_sizes = _record_output_blocks(monkeypatch)
    monkeypatch.setattr(erlab.accessors.kspace, "_MAP_BLOCK_BYTES", 2048)
    actual = data.kspace.convert(method=method, **targets)
    assert max(block_sizes) == largest_block
    assert sum(block_sizes) == actual.size
    xarray.testing.assert_identical(actual, expected)


@pytest.mark.parametrize("beta_axis", [None, "hv", "eV"])
def test_estimate_bounds_matches_full_geometry(density_map, beta_axis):
    data = (
        density_map.isel(eV=0, drop=True)
        .drop_vars("hv")
        .expand_dims(hv=[25.0, 22.0, 26.0, 24.0], eV=[-1.0, 0.0, -2.0, -0.5])
    )
    data.kspace.inner_potential = 10.0
    if beta_axis is not None:
        data = data.sel(beta=0.0).assign_coords(beta=(beta_axis, [30.0, 0.0, 0.0, 0.0]))
    full = data.kspace.convert_coords()
    for axis, limits in data.kspace.estimate_bounds().items():
        np.testing.assert_allclose(limits, [full[axis].min(), full[axis].max()])


def test_convert_explicit_grid_skips_estimates(density_map, monkeypatch):
    def unexpected(*args, **kwargs):
        pytest.fail("The supplied coordinates and limits define the complete grid")

    monkeypatch.setattr(density_map.kspace, "_estimate_bounds", unexpected)
    monkeypatch.setattr(density_map.kspace, "_best_kp_resolution", unexpected)
    result = density_map.kspace.convert(
        kx=[0.1, -0.2], bounds={"ky": (-0.5, 0.5)}, resolution={"ky": 0.25}
    )
    np.testing.assert_array_equal(result.kx, [0.1, -0.2])
    np.testing.assert_array_equal(result.ky, np.linspace(-0.5, 0.5, 5))


@pytest.mark.parametrize("configuration", list(AxesConfiguration))
@pytest.mark.parametrize("hv_scan", [False, True])
def test_convert_cut_requires_one_beta_per_frame(density_map, configuration, hv_scan):
    data = density_map.isel(beta=14)
    data.attrs["configuration"] = configuration.value
    if hv_scan:
        data = data.drop_vars("hv").expand_dims(hv=[22.0, 26.0, 30.0])
        data.kspace.inner_potential = 10.0
    grid = {data.kspace.slit_axis: [0.0, 0.1]}
    if hv_scan:
        grid["kz"] = [2.8]
    varying = data.assign_coords(beta=data.alpha * 0.1)
    with pytest.raises(ValueError, match=r"beta.*alpha"):
        varying.kspace.convert(**grid)

    repeated = data.assign_coords(beta=data.beta.broadcast_like(data.alpha))
    expected = data.kspace.convert(**grid)
    actual = repeated.kspace.convert(**grid)
    assert actual.dims == expected.dims
    np.testing.assert_allclose(actual, expected)
    other = data.kspace.other_axis
    np.testing.assert_allclose(actual[other], expected[other])


@pytest.mark.parametrize("configuration", list(AxesConfiguration))
@pytest.mark.parametrize("hv_scan", [False, True])
def test_convert_cut_scaled_float32_endpoints(density_map, configuration, hv_scan):
    data = density_map.isel(beta=14).copy(deep=True)
    data.data[:] = data.alpha.values[:, None]
    if hv_scan:
        data = data.drop_vars("hv").expand_dims(hv=[30.77, 26.52, 22.27])
        data.kspace.inner_potential = 10.0
    data = data.assign_coords({k: v.astype(np.float32) for k, v in data.coords.items()})
    data.attrs["configuration"] = configuration.value
    data.kspace.angle_scales = {"alpha": 1.1234, "beta": 0.91}
    data.kspace.offsets["delta"] = 5.0
    measured = data.kspace.convert_coords()
    for endpoint in (0, -1):
        point = measured.isel(alpha=endpoint, eV=0)
        if hv_scan:
            point = point.isel(hv=endpoint)
        targets = {axis: [point[axis].item()] for axis in data.kspace.momentum_axes}
        recovered = data.kspace.convert(**targets).isel(eV=0)
        assert recovered.item() == pytest.approx(point.item(), abs=1e-10)


@pytest.mark.parametrize("configuration", list(AxesConfiguration))
def test_convert_hv_cut_keeps_source_labels_on_mixed_scans(
    density_map, configuration, monkeypatch
):
    data = (
        density_map.sel(beta=0.0)
        .drop_vars("hv")
        .expand_dims(scan=[2, 1], hv=[22.0, 26.0, 30.0])
        .assign_coords(
            beta=(("scan", "hv"), [[3.0, 3.0, 3.0], [2.0, 2.5, 3.0]]),
            monitor=(("eV", "scan"), [[2.0, 3.0], [4.0, 5.0]]),
        )
    )
    data.attrs["configuration"] = configuration.value
    data.kspace.inner_potential = 10.0
    data.monitor.attrs["units"] = "mA"
    data.beta.attrs.update(units="deg", long_name="Deflection")
    slit, other = data.kspace.slit_axis, data.kspace.other_axis
    grid = {slit: [0.0, 0.1], "kz": [2.8, 2.9]}

    def unexpected(*args, **kwargs):
        pytest.fail("Interpolation queries do not need public result coordinates")

    monkeypatch.setattr(erlab.analysis.kspace, "_cut_results", unexpected)
    result = data.chunk({"scan": 1}).kspace.convert(**grid).compute()
    assert result.dims == ("scan", slit, "kz", "eV")
    assert result[other].dims == (slit, "kz", "eV", "scan")
    assert result.monitor.variable.identical(data.monitor.variable)
    assert result.scan.variable.identical(data.scan.variable)
    parts = [data.sel(scan=scan).kspace.convert(**grid) for scan in data.scan.values]
    # An absent coordinate lets concat silently reuse the fixed angle on both scans.
    joined = xarray.concat(parts, "scan", coords="different", compat="equals")
    recorded = xarray.Variable("scan", [3.0, np.nan], attrs=data.beta.attrs)
    assert joined.beta.variable.identical(recorded)
    assert result.beta.variable.identical(recorded)
    for scan, expected in zip(data.scan.values, parts, strict=True):
        xarray.testing.assert_identical(result.sel(scan=scan), expected)


@pytest.mark.parametrize("configuration", list(AxesConfiguration))
@pytest.mark.parametrize("method", ["linear", "nearest"])
def test_convert_hv_cut_does_not_bridge_missing_beta(
    density_map, configuration, method
):
    data = (
        density_map.sel(beta=0.0, eV=0.0)
        .drop_vars("hv")
        .expand_dims(hv=np.arange(56.0, 65.0, 2.0))
        .assign_coords(beta=("hv", [0.0, 0.0, np.nan, 0.0, 0.0]))
        .copy(deep=True)
    )
    data.attrs.update(
        configuration=configuration.value,
        analyzer_work_function=4.5,
        inner_potential=10.0,
    )
    data.loc[{"hv": 60.0}] = 7000.0
    z = data.kspace.convert_coords().kz.sel(alpha=0.0).values
    # Only 56-58 eV and 62-64 eV have adjacent frames with known geometry.
    targets = np.r_[(z[0] + z[1]) / 2, np.linspace(z[1], z[3], 5), (z[3] + z[4]) / 2]
    grid = {data.kspace.slit_axis: [0.0], "kz": targets}
    for scan in (data, data[::-1].chunk(-1)):
        result = scan.kspace.convert(method=method, **grid).compute()
        np.testing.assert_allclose(
            result.values[0], [1, 1, np.nan, np.nan, np.nan, 1, 1]
        )


@pytest.mark.parametrize("missing_beta", [False, True])
def test_convert_varying_beta_recovers_frame_between_angles(density_map, missing_beta):
    data = (
        density_map.isel(beta=0, eV=-1)
        .drop_vars("hv")
        .expand_dims(hv=np.arange(52.0, 69.0, 2.0))
        .assign_coords(alpha=np.arange(-15.0, 16.0), xi=2.0)
    )
    data.attrs.update(
        analyzer_work_function=4.5, inner_potential=10.0, delta_offset=8.0
    )
    beta = 3.0 + 0.05 * (data.hv - 60.0)
    data = data.assign_coords(
        beta=beta.where(data.hv != 60.0) if missing_beta else beta
    )
    data = data.where(data.hv != 60.0)
    # At 62 eV the two detector pixels bracketing 12.91° both have intensity 1.
    # Reconstructing the angle can move kz by a rounding error.
    kx, ky = erlab.analysis.kspace.get_kconv_forward(1)(
        12.91, 3.1, 57.5, **data.kspace.angle_params
    )
    z = erlab.analysis.kspace.kz_func(57.5, 10.0, kx, ky)
    targets = [z - 1e-8, np.nextafter(z, -np.inf), z, np.nextafter(z, np.inf)]
    for scan in (data, data[::-1].chunk(-1)):
        result = scan.kspace.convert(kx=[kx], kz=targets).compute()
        np.testing.assert_allclose(result.values[0], [np.nan, 1.0, 1.0, 1.0])


@pytest.mark.parametrize(
    ("configuration", "scan_type", "angle"),
    [(4, "single", 1.0), (3, "fixed", -11.0), (3, "varying", -11.0)],
)
@pytest.mark.parametrize("direction", [1, -1])
def test_convert_cut_recovers_interior_angle(
    density_map, configuration, scan_type, angle, direction
):
    data = density_map.isel(beta=0, eV=-1).assign_coords(
        alpha=np.arange(-15.0, 16.0)[::direction], beta=3.0, xi=2.0, chi=-2.0, hv=60.0
    )
    data.attrs.update(configuration=configuration, analyzer_work_function=4.5)
    hv_scan = scan_type != "single"
    if hv_scan:
        data = data.drop_vars("hv").expand_dims(hv=[58.0, 60.0, 62.0])
        if scan_type == "varying":
            data = data.assign_coords(beta=3.0 + 0.07 * (data.hv - 60.0))
        data.kspace.inner_potential = 10.0
    source = data.where(abs(data.alpha - angle) != 1.0)
    # The first target is a measured sample. The second really does use the
    # missing lower neighbor and must not be snapped to the measured sample.
    points = data.isel(alpha=slice(2)).assign_coords(alpha=[angle, angle - 1e-6])
    measured = points.kspace.convert_coords()
    if hv_scan:
        measured = measured.sel(hv=60.0)
    grid = {axis: measured[axis].values for axis in data.kspace.momentum_axes}
    for scan in (source, source.chunk(-1)):
        result = scan.kspace.convert(**grid).compute()
        values = np.diag(result) if hv_scan else result.values
        np.testing.assert_array_equal(values, [1.0, np.nan])


@pytest.mark.parametrize("configuration", list(AxesConfiguration))
@pytest.mark.parametrize("irregular", [False, True])
@pytest.mark.filterwarnings("ignore:Dimension.*not uniform.*:RuntimeWarning")
def test_convert_cut_ignores_only_zero_weight_neighbors(
    density_map, configuration, irregular
):
    data = (
        density_map.isel(beta=0, eV=-1)
        .assign_coords(alpha=np.arange(-15.0, 16.0), beta=3.0, xi=2.0, chi=-2.0)
        .drop_vars("hv")
        .expand_dims(hv=[58.0, 60.0, 62.0, 65.0 if irregular else 64.0])
    )
    data.attrs.update(
        configuration=configuration.value,
        analyzer_work_function=4.5,
        inner_potential=10.0,
    )
    data.kspace.offsets = {"delta": 8.0}
    data = data.copy(data=(data.hv + 2 * data.alpha).values)
    # The first query uses only the 0 degree row. The last uses only 60 eV.
    # The middle query needs both neighbors.
    angles, photons = np.array([0.0, 0.1, 0.25]), np.array([61.0, 61.0, 60.0])
    xy = erlab.analysis.kspace.get_kconv_forward(configuration)(
        angles, 3.0, photons - 4.5, **data.kspace.angle_params
    )
    grid = {
        data.kspace.slit_axis: xy[(configuration.value - 1) % 2],
        "kz": erlab.analysis.kspace.kz_func(photons - 4.5, 10.0, *xy),
    }
    for scan in (data, data[::-1, ::-1].chunk(-1)):
        for source, expected in (
            (scan.where(scan.alpha != 1.0), [61.0, np.nan, np.nan]),
            (scan.where(scan.hv != 62.0), [np.nan, np.nan, 60.5]),
        ):
            result = source.kspace.convert(**grid).compute()
            np.testing.assert_allclose(np.diag(result), expected, rtol=0, atol=1e-11)


@pytest.mark.parametrize("hv_scan", [False, True])
@pytest.mark.parametrize("configuration", list(AxesConfiguration))
def test_convert_cut_grazing_interior_sample(configuration, hv_scan):
    sample_rotation = 74.9
    data = xarray.DataArray(
        np.full(601, 7.0),
        dims="alpha",
        coords={
            "alpha": np.linspace(-15.0, 15.0, 601),
            "beta": 0.0,
            "xi": 0.0 if configuration == 4 else sample_rotation,
            "chi": sample_rotation if configuration == 4 else 0.0,
            "eV": 0.0,
            "hv": 60.0,
        },
        attrs={
            "configuration": configuration.value,
            "analyzer_work_function": 4.5,
            "inner_potential": 10.0,
        },
    )
    if hv_scan:
        data = data.drop_vars("hv").expand_dims(hv=[58.0, 60.0, 62.0])
    angle = data.alpha[1].item()
    points = data.isel(alpha=slice(2)).assign_coords(alpha=[angle, angle - 1e-6])
    measured = points.kspace.convert_coords()
    if hv_scan:
        measured = measured.sel(hv=60.0)
    grid = {axis: measured[axis].values for axis in data.kspace.momentum_axes}
    source = data.where(data.alpha != -15.0)
    for scan in (source, source.isel(alpha=slice(None, None, -1)).chunk(-1)):
        result = scan.kspace.convert(**grid).compute()
        values = np.diag(result) if hv_scan else result.values
        np.testing.assert_array_equal(values, [7.0, np.nan])


@pytest.mark.parametrize("irregular", [False, True])
@pytest.mark.filterwarnings("ignore:Dimension.*not uniform.*:RuntimeWarning")
def test_convert_cut_keeps_isolated_samples(irregular):
    # A decimal step can move a measured coordinate just below its integer
    # index. Even at an exact integer, a zero weight times NaN gives NaN.
    alpha = np.linspace(-15.0, 15.0, 101)
    if irregular:
        alpha += 0.03 * np.sin(alpha)
    data = xarray.DataArray(
        np.where(np.arange(alpha.size) % 2, alpha, np.nan),
        dims="alpha",
        coords={
            "alpha": alpha,
            "beta": 3.0,
            "xi": 2.0,
            "chi": -2.0,
            "eV": 0.0,
            "hv": 60.0,
        },
        attrs={"configuration": 4, "analyzer_work_function": 4.5},
    )
    grid = data.kspace.convert_coords().ky.values
    for scan in (data, data[::-1].chunk(-1)):
        out = scan.kspace.convert(ky=grid).compute()
        np.testing.assert_array_equal(out.values, data.values)


@pytest.mark.parametrize(
    ("configuration", "beta", "xi", "chi"),
    [
        (1, 1.0, 74.9, 0.0),
        (2, -3.0, 74.9, 0.0),
        (3, 7.0, 74.0, 0.0),
        (4, -15.0, 73.0, 12.0),
    ],
)
def test_convert_hv_cut_grazing_endpoint(density_map, configuration, beta, xi, chi):
    data = (
        density_map.isel(beta=0, eV=-1)
        .assign_coords(alpha=np.arange(-15.0, 16.0), beta=beta, xi=xi, chi=chi)
        .drop_vars("hv")
        .expand_dims(hv=np.arange(50.0, 71.0, 2.0))
    )
    data.attrs.update(
        configuration=configuration, analyzer_work_function=4.5, inner_potential=10.0
    )
    # Test both sides of the detector edge at the same photon energy.
    points = data.isel(alpha=slice(3)).assign_coords(
        alpha=-15.0 + np.array([-1e-6, 0.0, 1e-6])
    )
    measured = points.kspace.convert_coords().sel(hv=60.0)
    grid = {axis: measured[axis].values for axis in data.kspace.momentum_axes}
    for scan in (data, data.isel(alpha=slice(None, None, -1)).chunk(-1)):
        result = scan.kspace.convert(**grid).compute()
        np.testing.assert_allclose(np.diag(result), [np.nan, 1.0, 1.0])


@pytest.mark.parametrize("configuration", list(AxesConfiguration))
@pytest.mark.parametrize("direction", [1, -1])
def test_convert_hv_cut_recovers_interior_frame(density_map, configuration, direction):
    data = (
        density_map.sel(beta=0.0, eV=0.0)
        .drop_vars("hv")
        .expand_dims(hv=[58.0, 60.0, 62.0][::direction])
    )
    data.attrs["configuration"] = configuration.value
    data.kspace.analyzer_work_function = 4.5
    data.kspace.inner_potential = 10.0
    points = data.isel(hv=slice(2)).assign_coords(hv=[60.0, 60.0 - 1e-6])
    measured = points.kspace.convert_coords().sel(alpha=0.0)
    grid = {data.kspace.slit_axis: [0.0], "kz": measured.kz.values}
    # Only the exact frame can be recovered. The second query gives the
    # missing lower frame a positive weight even though alpha is exact.
    source = data.where(data.hv == 60.0)
    for scan in (source, source.chunk(-1)):
        result = scan.kspace.convert(**grid).compute()
        np.testing.assert_array_equal(result.values.ravel(), [1.0, np.nan])


@pytest.mark.parametrize(
    "configuration", [AxesConfiguration.Type1, AxesConfiguration.Type2]
)
def test_hv_to_kz_beyond_measured_angles(density_map, configuration):
    data = (
        density_map.isel(beta=14, eV=0)
        .drop_vars("hv")
        .expand_dims(hv=[23.0, 25.0, 27.0])
    )
    data.attrs["configuration"] = configuration.value
    data.kspace.inner_potential = 10.0
    slit, other = data.kspace.slit_axis, data.kspace.other_axis
    point = data.kspace.convert_coords().sel(alpha=20.0, hv=25.0)
    narrow = data.sel(alpha=slice(-8.0, 8.0))
    kz = point.kz.item() + np.array([-0.01, 0.0, 0.01])
    result = narrow.kspace.convert(**{slit: [point[slit].item()], "kz": kz})
    assert result.isnull().all()
    assert result[other].isel(kz=1).item() == pytest.approx(point[other].item())
    assert result.kspace.hv_to_kz(25.0).item() == pytest.approx(point.kz.item())


@pytest.mark.parametrize("configuration", list(AxesConfiguration))
@pytest.mark.parametrize("scaled", [False, True])
def test_convert_jacobian_density_and_raw_angle_scales(
    density_map, configuration, scaled
):
    data = density_map
    data.attrs["configuration"] = configuration.value
    if scaled:
        data.kspace.angle_scales = {"alpha": 1.2, "beta": 0.8}
    x, y = [-0.4, 0.0, 0.3], [-0.2, 0.0, 0.25]
    original = data.copy(deep=True)
    result = data.kspace.convert_coords(jacobian=True)
    a, b = np.deg2rad(data.kspace._alpha), np.deg2rad(data.kspace._beta)
    radius = erlab.constants.rel_kconv * np.sqrt(
        data.hv - data.kspace.work_function + data.eV
    )
    if configuration == AxesConfiguration.Type1:
        forward = radius**2 * np.cos(a) ** 2 * np.cos(b)
    elif configuration == AxesConfiguration.Type2:
        forward = radius**2 * np.cos(b) * np.cos(a) ** 2
    else:
        r = np.hypot(a, b)
        forward = radius**2 * np.cos(r) * xarray.apply_ufunc(np.sinc, r / np.pi)
    expected = 1 / (
        forward * (np.pi / 180) ** 2 * data.kspace.alpha_scale * data.kspace.beta_scale
    )
    np.testing.assert_allclose(result, expected.transpose(*result.dims), rtol=2e-7)
    assert result.name == data.name
    assert result.attrs == data.attrs
    xarray.testing.assert_identical(data, original)
    xarray.testing.assert_identical(
        data.kspace.convert(kx=x, ky=y, jacobian=True),
        result.kspace.convert(kx=x, ky=y),
    )


@pytest.mark.parametrize("jacobian", [False, True])
def test_convert_jacobian_grid_independence_and_singletons(density_map, jacobian):
    common = [-0.2, 0.0, 0.2]
    coarse = density_map.kspace.convert(kx=common, ky=common, jacobian=jacobian)
    fine = density_map.kspace.convert(
        kx=[-0.8, -0.2, -0.17, 0.0, 0.05, 0.2, 0.7],
        ky=common[::-1],
        jacobian=jacobian,
    )
    xarray.testing.assert_identical(fine.sel(kx=common, ky=common), coarse)
    single = density_map.kspace.convert(kx=[0.0], ky=[0.0], jacobian=jacobian)
    xarray.testing.assert_identical(single, coarse.sel(kx=[0.0], ky=[0.0]))


@pytest.mark.parametrize("configuration", list(AxesConfiguration))
@pytest.mark.parametrize("energy_axis", [False, True])
def test_convert_jacobian_cut_density(density_map, configuration, energy_axis):
    data = density_map.sel(beta=0)
    if not energy_axis:
        data = data.isel(eV=0)
    data.attrs["configuration"] = configuration.value
    data.kspace.alpha_scale = 1.3
    momentum = np.array([-0.4, 0.0, 0.3])
    result = data.kspace.convert_coords(jacobian=True)
    radius = erlab.constants.rel_kconv * np.sqrt(
        data.hv - data.kspace.work_function + data.eV
    )
    expected = 1 / (radius * np.cos(np.deg2rad(data.alpha * 1.3)) * np.pi / 180 * 1.3)
    np.testing.assert_allclose(result, expected.transpose(*result.dims), rtol=2e-7)
    xarray.testing.assert_identical(
        data.kspace.convert(**{data.kspace.slit_axis: momentum}, jacobian=True),
        result.kspace.convert(**{data.kspace.slit_axis: momentum}),
    )


@pytest.mark.parametrize("configuration", list(AxesConfiguration))
def test_convert_jacobian_composition_keeps_curved_cut_coordinates(
    density_map, configuration
):
    data = density_map.isel(beta=-3, eV=0).copy(deep=True)
    data.attrs["configuration"] = configuration.value
    data.kspace.offsets["delta"] = 17
    data = data.assign_coords(xi=9.0)
    coords = {data.kspace.slit_axis: [-0.1, 0.0, 0.1]}
    result = data.kspace.convert(**coords, jacobian=True)
    measured = data.kspace.convert_coords(jacobian=True)
    xarray.testing.assert_identical(result, measured.kspace.convert(**coords))
    assert result[data.kspace.other_axis].dims == result.dims
    assert np.ptp(result[data.kspace.other_axis].values) > 0


def test_convert_jacobian_lazy_extra_dimensions(density_map):
    data = density_map.expand_dims(repeat=[0, 1, 2]).transpose(
        "eV", "repeat", "beta", "alpha"
    )
    kwargs = {"kx": [-0.2, 0.0, 0.2], "ky": [-0.1, 0.0, 0.1], "jacobian": True}
    data = data.assign_coords(monitor=("alpha", np.arange(data.sizes["alpha"])))
    expected = data.kspace.convert(**kwargs)
    chunked = data.chunk({"repeat": 2, "alpha": 2, "eV": 1})
    chunked = chunked.assign_coords(monitor=chunked.monitor.chunk(alpha=5))
    lazy = chunked.kspace.convert(**kwargs)
    assert lazy.chunksizes["repeat"] == (2, 1)
    xarray.testing.assert_identical(lazy.compute(), expected)


@pytest.mark.parametrize("configuration", list(AxesConfiguration))
@pytest.mark.parametrize("energy_axis", [False, True])
def test_convert_jacobian_hv_density_and_grid_independence(
    density_map, configuration, energy_axis
):
    data = (
        density_map.sel(beta=0)
        .drop_vars("hv")
        .reindex(eV=[-10.0, -5.0, 0.0], fill_value=1.0)
        .expand_dims(hv=np.linspace(22, 28, 101))
    )
    if not energy_axis:
        data = data.sel(eV=0.0)
    data.attrs["configuration"] = configuration.value
    data.kspace.inner_potential = 10.0
    data.kspace.alpha_scale = 1.2
    slit = data.kspace.slit_axis
    coords = {slit: [-0.2, 0.0, 0.2], "kz": [2.81, 2.87, 2.91]}
    corrected = data.kspace.convert_coords(jacobian=True)
    radius = erlab.constants.rel_kconv * np.sqrt(
        data.hv - data.kspace.work_function + data.eV
    )
    expected = 1 / (radius * np.cos(np.deg2rad(data.alpha * 1.2)) * np.pi / 180 * 1.2)
    np.testing.assert_allclose(
        corrected, expected.transpose(*corrected.dims), rtol=2e-7
    )
    result = data.kspace.convert(**coords, jacobian=True)
    xarray.testing.assert_identical(result, corrected.kspace.convert(**coords))
    expanded = data.kspace.convert(
        **{slit: [-0.3, -0.2, 0.0, 0.2, 0.4], "kz": [2.8, 2.81, 2.87, 2.91, 2.95]},
        jacobian=True,
    )
    xarray.testing.assert_identical(expanded.sel(coords), result)

    changed_potential = data.copy(deep=True)
    changed_potential.kspace.inner_potential = 20.0
    changed = changed_potential.kspace.convert_coords(jacobian=True)
    np.testing.assert_array_equal(changed.values, corrected.values)
    assert not np.allclose(changed.kz, corrected.kz)


@pytest.mark.parametrize("configuration", list(AxesConfiguration))
def test_convert_coords_jacobian_hv_binding_energy_dependence(configuration):
    data = xarray.DataArray(
        np.ones((3, 3, 2)),
        dims=("alpha", "hv", "eV"),
        coords={
            "alpha": [-20.0, 0.0, 20.0],
            "hv": [6.0, 6.5, 8.0],
            "eV": [-1.0, 0.0],
            "beta": 0.0,
            "xi": 0.0,
            "chi": 0.0,
        },
        attrs={
            "configuration": configuration.value,
            "sample_workfunction": 4.3,
            "inner_potential": 10.0,
        },
    )
    corrected = data.kspace.convert_coords(jacobian=True)
    expected_ratio = np.sqrt((data.hv - 4.3) / (data.hv - 4.3 - 1.0))
    np.testing.assert_allclose(
        corrected.sel(alpha=0.0, eV=-1.0) / corrected.sel(alpha=0.0, eV=0.0),
        expected_ratio,
        rtol=2e-7,
    )
    lazy = data.chunk({"hv": 1}).kspace.convert_coords(jacobian=True)
    assert lazy.chunks is not None
    xarray.testing.assert_identical(lazy.compute(), corrected)


@pytest.mark.parametrize("configuration", list(AxesConfiguration))
@pytest.mark.parametrize("energy_axis", [False, True])
def test_convert_coords_jacobian_hv_maps_match_energy_slices(
    density_map, configuration, energy_axis
):
    data = density_map.drop_vars("hv").expand_dims(hv=[22.0, 24.0, 26.0])
    if not energy_axis:
        data = data.sel(eV=0.0)
    data.attrs["configuration"] = configuration.value
    data.kspace.inner_potential = 10.0
    data.kspace.angle_scales = {"alpha": 1.1, "beta": 0.9}
    data.kspace.offsets["delta"] = 17.0
    data = data.assign_coords(xi=5.0, chi=-3.0)
    original = data.copy(deep=True)
    corrected = data.kspace.convert_coords(jacobian=True)
    for photon_energy in data.hv.values:
        fixed = data.sel(hv=photon_energy).kspace.convert_coords(jacobian=True)
        xarray.testing.assert_allclose(
            corrected.sel(hv=photon_energy).drop_vars("kz"), fixed
        )
    lazy = data.chunk({"hv": 1}).kspace.convert_coords(jacobian=True)
    xarray.testing.assert_identical(lazy.compute(), corrected)
    xarray.testing.assert_allclose(
        data.isel(hv=[2, 0]).kspace.convert_coords(jacobian=True),
        corrected.isel(hv=[2, 0]),
    )
    xarray.testing.assert_identical(data, original)


@pytest.mark.parametrize("configuration", list(AxesConfiguration))
@pytest.mark.parametrize("energy_axis", [False, True])
@pytest.mark.parametrize("jacobian", [False, True])
def test_convert_hv_maps_recovers_measured_points(
    density_map, configuration, energy_axis, jacobian
):
    data = density_map.drop_vars("hv").expand_dims(hv=[22.0, 24.0, 26.0])
    data = data.copy(
        data=(2 + 0.01 * data.alpha + 0.02 * data.beta + 0.05 * data.hv + data.eV)
        .broadcast_like(data)
        .values
    )
    if not energy_axis:
        data = data.sel(eV=0.0)
    data.attrs["configuration"] = configuration.value
    data.kspace.inner_potential = 10.0
    data.kspace.angle_scales = {"alpha": 1.1, "beta": 0.9}
    data.kspace.offsets["delta"] = 17.0
    data = data.assign_coords(xi=5.0, chi=-3.0)
    measured = data.kspace.convert_coords(jacobian=jacobian)
    point = measured.isel(alpha=12, beta=15).sel(hv=24.0)
    if energy_axis:
        point = point.sel(eV=0.0)
    targets = {axis: [point[axis].item()] for axis in ("kx", "ky", "kz")}
    result = data.kspace.convert(**targets, jacobian=jacobian)
    assert data.kspace.momentum_axes == ("kx", "ky", "kz")
    assert dict(result.sizes) == {
        "kx": 1,
        "ky": 1,
        "kz": 1,
        **({"eV": 2} if energy_axis else {}),
    }
    recovered = result.sel(eV=0.0) if energy_axis else result
    assert recovered.item() == pytest.approx(point.item(), rel=2e-7)
    assert result.name == data.name
    assert result.attrs == data.attrs
    xarray.testing.assert_identical(result, measured.kspace.convert(**targets))
    reordered = data.isel(alpha=slice(None, None, -1), hv=slice(None, None, -1))
    xarray.testing.assert_allclose(
        reordered.transpose(*reversed(data.dims)).kspace.convert(
            **targets, jacobian=jacobian
        ),
        result,
    )
    expected_kz = erlab.analysis.kspace.kz_func(
        24.0 - data.kspace.analyzer_work_function + result.eV,
        data.kspace.inner_potential,
        result.kx,
        result.ky,
    )
    kz_values = result.kspace.hv_to_kz([24.0, 26.0]).sel(hv=24.0)
    np.testing.assert_allclose(
        kz_values, expected_kz.transpose(*kz_values.dims), rtol=2e-7
    )


@pytest.mark.parametrize(
    ("kz", "xi", "kx", "photon_energies"),
    [
        ([-2.8, 2.8], 0.0, 0.0, [22.0, 24.0, 26.0]),
        ([1.0, 1.8], 80.0, 2.0, [12.0, 14.0, 16.0]),
        ([np.nan, 2.8], 0.0, 0.0, [22.0, 24.0, 26.0]),
        ([np.inf, 2.8], 0.0, 0.0, [22.0, 24.0, 26.0]),
    ],
)
def test_convert_hv_maps_rejects_nonphysical_kz(
    density_map, kz, xi, kx, photon_energies
):
    data = (
        density_map.sel(eV=0.0)
        .drop_vars("hv")
        .expand_dims(hv=photon_energies)
        .assign_coords(xi=xi)
    )
    data.kspace.inner_potential = 10.0
    with pytest.raises(ValueError, match="Target kz values"):
        data.kspace.convert(kx=[kx], ky=[0.0], kz=kz)


def test_convert_hv_maps_accepts_kz_boundary_roundoff(density_map):
    data = (
        density_map.sel(eV=0.0)
        .drop_vars("hv")
        .expand_dims(hv=[12.0, 14.0, 16.0])
        .assign_coords(xi=80.0)
    )
    data.kspace.inner_potential = 10.0
    minimum = np.sqrt(10.0 / erlab.constants.rel_kzconv)
    kz = [np.nextafter(minimum, 0.0), minimum, np.nextafter(minimum, np.inf)]
    result = data.kspace.convert(kx=[1.5], ky=[0.0], kz=kz)
    np.testing.assert_allclose(result, 1.0)
    np.testing.assert_array_equal(result.kz, kz)


def test_convert_hv_maps_lazy_batch_dimensions(density_map):
    data = density_map.drop_vars("hv").expand_dims(
        hv=[22.0, 24.0, 26.0], repeat=["first", "second"]
    )
    data.kspace.inner_potential = 10.0
    targets = {"kx": [-0.2, 0.0, 0.2], "ky": [-0.1, 0.0], "kz": [2.7, 2.8, 2.9]}
    expected = data.kspace.convert(**targets, jacobian=True)
    assert expected.notnull().any()
    chunked = data.chunk({"repeat": 1, "hv": 1, "eV": 1})
    lazy = chunked.kspace.convert(**targets, jacobian=True)
    assert lazy.chunksizes["repeat"] == (1, 1)
    xarray.testing.assert_identical(lazy.compute(), expected)
    expanded = data.kspace.convert(
        kx=[-0.3, -0.2, 0.0, 0.1, 0.2],
        ky=targets["ky"],
        kz=[2.7, 2.75, 2.8, 2.9],
        jacobian=True,
    )
    xarray.testing.assert_identical(expanded.sel(targets), expected)


@pytest.mark.parametrize("configuration", list(AxesConfiguration))
@pytest.mark.parametrize("angular_map", [False, True])
@pytest.mark.parametrize("kinetic", [False, True])
@pytest.mark.filterwarnings(
    "ignore:The energy axis seems to be in terms of kinetic energy"
)
def test_convert_single_photon_energy_dimension(
    density_map, configuration, angular_map, kinetic
):
    data = density_map.drop_vars("hv").expand_dims(hv=[24.0])
    if not angular_map:
        data = data.sel(beta=0.0)
    data.attrs["configuration"] = configuration.value
    data.kspace.inner_potential = 10.0
    if kinetic:
        data = data.assign_coords(
            eV=data.eV + 24.0 - data.kspace.analyzer_work_function
        )
    targets = {axis: [-0.1, 0.0, 0.1] for axis in data.kspace.momentum_axes}
    with pytest.warns(RuntimeWarning, match="not uniform"):
        result = data.kspace.convert(**targets, jacobian=True)
    expected = data.sel(hv=24.0).kspace.convert(**targets, jacobian=True)
    assert result.sizes["hv"] == 1
    xarray.testing.assert_allclose(result.sel(hv=24.0), expected)


def test_convert_jacobian_masks_unreachable_points(density_map):
    result = density_map.kspace.convert(kx=[0.0, 5.0], ky=[0.0, 5.0], jacobian=True)
    assert np.isfinite(result.sel(kx=0.0, ky=0.0)).all()
    assert np.isnan(result.sel(kx=5.0)).all()
    assert np.isnan(result.sel(ky=5.0)).all()


def test_convert_jacobian_integrated_density(density_map):
    data = density_map.sel(beta=0, eV=0)
    radius = erlab.constants.rel_kconv * np.sqrt(data.hv - data.kspace.work_function)
    limit = float(radius * np.sin(np.deg2rad(60)))
    errors = []
    for count in (31, 301):
        source = data.interp(alpha=np.linspace(-60, 60, count))
        # Refine the source samples; output refinement alone has an error floor.
        edges = np.linspace(-limit, limit, 4001)
        centers = 0.5 * (edges[1:] + edges[:-1])
        density = source.kspace.convert(kx=centers, jacobian=True)
        integral = float((density * np.diff(edges)).sum())
        errors.append(abs(integral / 120 - 1))
    assert errors[1] < errors[0] / 10
    assert errors[1] < 1e-5


def test_convert_without_jacobian_skips_derivatives(density_map, monkeypatch):
    def unexpected(*args, **kwargs):
        pytest.fail("Jacobian evaluation must be opt-in")

    monkeypatch.setattr(
        erlab.analysis.kspace, "_forward_jacobian_determinant", unexpected
    )
    xarray.testing.assert_identical(
        density_map.kspace.convert_coords(),
        density_map.kspace.convert_coords(jacobian=False),
    )
    kwargs = {"kx": [-0.2, 0.0, 0.2], "ky": [-0.1, 0.0, 0.1]}
    xarray.testing.assert_identical(
        density_map.kspace.convert(**kwargs),
        density_map.kspace.convert(**kwargs, jacobian=False),
    )


@pytest.mark.parametrize("jacobian", [False, True])
def test_convert_preserves_auxiliary_dimension_order(density_map, jacobian):
    data = density_map.expand_dims(run=[1, 2, 3]).assign_coords(
        readout=(("eV", "run"), np.arange(6).reshape(2, 3), {"units": "counts"})
    )
    data.alpha.attrs["units"] = "deg"
    data.beta.attrs["units"] = "deg"
    data.hv.attrs["units"] = "eV"
    with xarray.set_options(keep_attrs=True):
        measured = data.kspace.convert_coords(jacobian=jacobian)
        converted = data.kspace.convert(kx=[0.0], ky=[0.0], jacobian=jacobian)
    for result in (measured, converted):
        assert result.readout.variable.identical(data.readout.variable)
        assert not result.kx.attrs
        assert not result.ky.attrs


@pytest.mark.parametrize("dtype", [np.float32, np.int64])
def test_convert_coords_jacobian_precision_lazy_and_kinetic_labels(density_map, dtype):
    data = (
        density_map.astype(dtype)
        .expand_dims(repeat=["a", "b"])
        .transpose("eV", "repeat", "beta", "alpha")
    )
    original = data.copy(deep=True)
    expected = data.kspace.convert_coords(jacobian=True)
    assert expected.dtype == np.float64
    lazy = data.chunk({"repeat": 1}).kspace.convert_coords(jacobian=True)
    assert lazy.chunks is not None
    xarray.testing.assert_identical(lazy.compute(), expected)
    xarray.testing.assert_identical(data, original)
    kinetic = data.assign_coords(eV=data.eV + data.hv - data.kspace.work_function)
    with pytest.warns(UserWarning, match="kinetic energy") as caught:
        result = kinetic.kspace.convert_coords(jacobian=True)
    assert len(caught) == 1
    xarray.testing.assert_identical(result.eV, kinetic.eV)
    xarray.testing.assert_allclose(result.assign_coords(eV=data.eV), expected)


@pytest.mark.parametrize("configuration", list(AxesConfiguration))
def test_convert_coords_jacobian_hv_matches_fixed_energy_slices(
    density_map, configuration
):
    data = (
        density_map.sel(beta=0)
        .drop_vars(["hv", "beta"])
        .expand_dims(hv=np.linspace(22, 28, 7), repeat=["first", "second"])
    )
    data = data.assign_coords(
        beta=12
        + 1.3 * (data.hv - 24)
        + 0.7 * data.eV
        + xarray.DataArray([0.0, 0.5], dims="repeat")
    )
    data.kspace.inner_potential = 10
    data.kspace.angle_scales = {"alpha": 1.1, "beta": 0.9}
    data.kspace.offsets["delta"] = 17.0
    data.attrs["configuration"] = configuration.value
    result = data.kspace.convert_coords(jacobian=True)
    if configuration == AxesConfiguration.Type1:
        a, b = np.deg2rad(data.alpha * 1.1), np.deg2rad(data.beta * 0.9)
        delta = np.deg2rad(17.0)
        radius = erlab.constants.rel_kconv * np.sqrt(data.hv - 4.3 + data.eV)
        derivative = (
            radius
            * (np.cos(delta) * np.cos(a) + np.sin(delta) * np.sin(b) * np.sin(a))
            * np.pi
            / 180
            * 1.1
        )
        np.testing.assert_allclose(
            result, (1 / abs(derivative)).transpose(*result.dims), rtol=2e-7
        )
    for photon_energy in data.hv.values:
        fixed = data.sel(hv=photon_energy).kspace.convert_coords(jacobian=True)
        xarray.testing.assert_allclose(
            result.sel(hv=photon_energy).drop_vars("kz"), fixed
        )
    reversed_data = data.isel(hv=slice(None, None, -1))
    xarray.testing.assert_allclose(
        reversed_data.kspace.convert_coords(jacobian=True),
        result.isel(hv=slice(None, None, -1)),
    )
    sparse = data.isel(hv=[0, 2, 3, 6])
    xarray.testing.assert_allclose(
        sparse.kspace.convert_coords(jacobian=True), result.sel(hv=sparse.hv)
    )
    changed_neighbors = data.assign_coords(
        beta=data.beta + 3 * (data.hv - 24)
    ).kspace.convert_coords(jacobian=True)
    xarray.testing.assert_allclose(changed_neighbors.sel(hv=24), result.sel(hv=24))


def test_convert_coords_jacobian_uses_complete_forward_map(density_map, monkeypatch):
    original_factory = erlab.analysis.kspace.get_kconv_forward
    original = density_map.kspace.convert_coords(jacobian=True)

    def corrected_factory(configuration):
        forward = original_factory(configuration)

        def corrected(*args, **kwargs):
            x, y = forward(*args, **kwargs)
            factor = 1 + 0.2 * (x * x + y * y)
            return factor * x, factor * y

        return corrected

    monkeypatch.setattr(erlab.analysis.kspace, "get_kconv_forward", corrected_factory)
    result = density_map.kspace.convert_coords(jacobian=True)
    r2 = original.kx**2 + original.ky**2
    np.testing.assert_allclose(result.kx, original.kx * (1 + 0.2 * r2), rtol=2e-12)
    np.testing.assert_allclose(result.ky, original.ky * (1 + 0.2 * r2), rtol=2e-12)
    expected = original / ((1 + 0.2 * r2) * (1 + 0.6 * r2))
    np.testing.assert_allclose(result, expected.transpose(*result.dims), rtol=2e-7)


def test_convert_coords_jacobian_masks_singular_source_points(density_map):
    data = density_map.sel(beta=0).interp(
        alpha=[-90, -20, 0, 20, 90], kwargs={"fill_value": "extrapolate"}
    )
    result = data.kspace.convert_coords(jacobian=True)
    assert np.isnan(result.sel(alpha=[-90, 90])).all()
    assert np.isfinite(result.sel(alpha=[-20, 0, 20])).all()


@pytest.fixture(scope="module")
def hvdep():
    data = generate_hvdep_cuts((24, 120, 140), seed=1)
    data.kspace.inner_potential = 10.0
    return data


@pytest.fixture(scope="module")
def config_1_kmap(anglemap):
    data = anglemap.copy(deep=True)
    data.attrs["configuration"] = 1
    return data.kspace.convert(silent=True)


@pytest.fixture(scope="module")
def config_2_kmap(anglemap):
    data = anglemap.copy(deep=True)
    data.attrs["configuration"] = 2
    return data.kspace.convert(silent=True)


@pytest.fixture(scope="module")
def config_3_kmap(anglemap):
    data = anglemap.copy(deep=True)
    data.attrs["configuration"] = 3
    return data.assign_coords(chi=0.0).kspace.convert(silent=True)


@pytest.fixture(scope="module")
def config_4_kmap(anglemap):
    data = anglemap.copy(deep=True)
    data.attrs["configuration"] = 4
    return data.assign_coords(chi=0.0).kspace.convert(silent=True)


@pytest.fixture(scope="module")
def config_1_cut(cut):
    data = cut.copy(deep=True)
    data.attrs["configuration"] = 1
    return data.kspace.convert(silent=True)


@pytest.fixture(scope="module")
def config_2_cut(cut):
    data = cut.copy(deep=True)
    data.attrs["configuration"] = 2
    return data.kspace.convert(silent=True)


@pytest.fixture(scope="module")
def config_3_cut(cut):
    data = cut.copy(deep=True)
    data.attrs["configuration"] = 3
    return data.assign_coords(chi=0.0).kspace.convert(silent=True)


@pytest.fixture(scope="module")
def config_4_cut(cut):
    data = cut.copy(deep=True)
    data.attrs["configuration"] = 4
    return data.assign_coords(chi=0.0).kspace.convert(silent=True)


@pytest.fixture(scope="module")
def config_1_hvdep(hvdep):
    data = hvdep.copy(deep=True)
    data.attrs["configuration"] = 1
    return data.kspace.convert(silent=True)


@pytest.fixture(scope="module")
def config_2_hvdep(hvdep):
    data = hvdep.copy(deep=True)
    data.attrs["configuration"] = 2
    return data.kspace.convert(silent=True)


@pytest.fixture(scope="module")
def config_3_hvdep(hvdep):
    data = hvdep.copy(deep=True)
    data.attrs["configuration"] = 3
    return data.assign_coords(chi=0.0).kspace.convert(silent=True)


@pytest.fixture(scope="module")
def config_4_hvdep(hvdep):
    data = hvdep.copy(deep=True)
    data.attrs["configuration"] = 4
    return data.assign_coords(chi=0.0).kspace.convert(silent=True)


_NORMAL_EMISSION_CASES = [
    pytest.param(
        AxesConfiguration.Type1,
        {"xi": 7.25},
        {"delta": 12.5, "xi": 2.5, "beta": -3.75},
        [4.75, -3.75],
        id="Type1",
    ),
    pytest.param(
        AxesConfiguration.Type2,
        {"xi": -6.5},
        {"delta": -8.0, "xi": -1.75, "beta": 2.25},
        [-4.75, 2.25],
        id="Type2",
    ),
    pytest.param(
        AxesConfiguration.Type1DA,
        {"xi": 5.25, "chi": 6.5},
        {"delta": 9.0, "chi": 2.0, "xi": 1.75},
        [3.5, -4.5],
        id="Type1DA",
    ),
    pytest.param(
        AxesConfiguration.Type2DA,
        {"xi": 6.75, "chi": -4.0},
        {"delta": -7.5, "chi": 1.25, "xi": 2.5},
        [-5.25, 4.25],
        id="Type2DA",
    ),
]


def _make_normal_emission_data(
    anglemap,
    configuration: AxesConfiguration,
    coords: dict[str, float],
) -> xarray.DataArray:
    data = anglemap.isel(alpha=slice(0, 3), beta=slice(0, 3), eV=slice(0, 3)).copy(
        deep=True
    )
    data.attrs["configuration"] = int(configuration)
    return data.assign_coords(**coords)


def _solve_normal_emission_angles(
    configuration: AxesConfiguration,
    coords: dict[str, float],
    offsets: dict[str, float],
    initial_guess: list[float],
) -> tuple[float, float]:
    forward = erlab.analysis.kspace.get_kconv_forward(configuration)

    if configuration in (AxesConfiguration.Type1, AxesConfiguration.Type2):
        angle_params = {
            "delta": offsets["delta"],
            "xi": coords["xi"],
            "xi0": offsets["xi"],
            "beta0": offsets["beta"],
        }
    else:
        angle_params = {
            "delta": offsets["delta"],
            "chi": coords["chi"],
            "chi0": offsets["chi"],
            "xi": coords["xi"],
            "xi0": offsets["xi"],
        }

    result = scipy.optimize.root(
        lambda angles: np.array(
            [float(v) for v in forward(angles[0], angles[1], 1.0, **angle_params)]
        ),
        x0=np.asarray(initial_guess, dtype=float),
    )

    assert result.success, result.message
    return float(result.x[0]), float(result.x[1])


def _make_alpha_field_cut(
    cut: xarray.DataArray,
    configuration: AxesConfiguration,
    *,
    xi: float,
    offsets: dict[str, float],
    beta: float | None = None,
    chi: float | None = None,
) -> xarray.DataArray:
    data = cut.copy(deep=True)
    data.attrs["configuration"] = int(configuration)
    data = data.assign_coords(xi=xi)
    if chi is not None:
        data = data.assign_coords(chi=chi)
    if beta is not None:
        data = data.assign_coords(beta=beta)

    alpha_grid = xarray.broadcast(data.eV, data.alpha)[1].transpose(*data.dims)
    data = data.copy(data=alpha_grid.values.astype(float))
    data.kspace.offsets = offsets
    return data


def _exact_cut_target_alpha(
    data: xarray.DataArray, slit_momentum: np.ndarray
) -> xarray.DataArray:
    slit_axis = data.kspace.slit_axis
    slit_value = xarray.DataArray(
        slit_momentum, dims=slit_axis, coords={slit_axis: slit_momentum}
    )
    return erlab.analysis.kspace.exact_cut_alpha(
        slit_value,
        data.beta,
        data.kspace._kinetic_energy,
        data.alpha,
        data.kspace.configuration,
        **data.kspace.angle_params,
    )


def _legacy_cut_target_alpha(
    data: xarray.DataArray, slit_momentum: np.ndarray
) -> xarray.DataArray:
    slit_axis = data.kspace.slit_axis
    other_axis = data.kspace.other_axis
    other_lims = data.kspace.estimate_bounds()[other_axis]
    other_mean = np.array([(other_lims[0] + other_lims[1]) / 2.0])

    slit_value = xarray.DataArray(
        slit_momentum, dims=slit_axis, coords={slit_axis: slit_momentum}
    )
    other_value = xarray.DataArray(
        other_mean, dims=other_axis, coords={other_axis: other_mean}
    )

    kx, ky = (
        (slit_value, other_value) if slit_axis == "kx" else (other_value, slit_value)
    )
    alpha, _ = erlab.analysis.kspace.get_kconv_inverse(data.kspace.configuration)(
        kx, ky, None, data.kspace._kinetic_energy, **data.kspace.angle_params
    )
    return alpha.squeeze(other_axis, drop=True)


def _mask_alpha_domain(
    data: xarray.DataArray, target_alpha: xarray.DataArray
) -> xarray.DataArray:
    alpha_min = float(data.alpha.min())
    alpha_max = float(data.alpha.max())
    tol = 1e-9
    valid = (target_alpha >= alpha_min - tol) & (target_alpha <= alpha_max + tol)
    return target_alpha.where(valid)


def _make_field_hvdep_cut(
    hvdep: xarray.DataArray,
    configuration: AxesConfiguration,
    *,
    field: str,
    xi: float,
    offsets: dict[str, float],
    chi: float | None = None,
) -> xarray.DataArray:
    data = hvdep.copy(deep=True)
    data.attrs["configuration"] = int(configuration)
    data = data.assign_coords(xi=xi)
    if chi is not None:
        data = data.assign_coords(chi=chi)

    alpha_grid, _, hv_grid = xarray.broadcast(data.alpha, data.eV, data.hv)
    match field:
        case "alpha":
            values = alpha_grid
        case "hv":
            values = hv_grid
        case _:
            raise ValueError(f"Unsupported field '{field}'")

    data = data.copy(data=values.transpose(*data.dims).values.astype(float))
    data.kspace.offsets = offsets
    data.kspace.inner_potential = 10.0
    return data


def _exact_hvdep_targets(
    data: xarray.DataArray, slit_momentum: np.ndarray, kz: np.ndarray
) -> tuple[xarray.DataArray, xarray.DataArray]:
    slit_axis = data.kspace.slit_axis
    slit_value = xarray.DataArray(
        slit_momentum, dims=slit_axis, coords={slit_axis: slit_momentum}
    )
    kz_value = xarray.DataArray(kz, dims="kz", coords={"kz": kz})
    alpha, hv, _ = erlab.analysis.kspace.exact_hv_cut_coords(
        slit_value,
        kz_value,
        data.beta,
        data.hv,
        data.kspace._kinetic_energy,
        data.alpha,
        data.kspace.configuration,
        data.kspace.inner_potential,
        **data.kspace.angle_params,
    )
    return alpha, hv


def _exact_cut_other_coord(
    data: xarray.DataArray,
    alpha_target: xarray.DataArray,
    *,
    hv_target: xarray.DataArray | None = None,
) -> xarray.DataArray:
    if hv_target is None:
        beta_target = data.beta
        kinetic_target = data.kspace._kinetic_energy
    else:
        hv_dim = str(data.hv.dims[0])
        if hv_dim in data.beta.dims:
            beta_target = data.beta.interp({hv_dim: hv_target})
        else:
            beta_target = data.beta.broadcast_like(hv_target)
        kinetic_target = (
            hv_target - data.kspace.work_function + data.kspace._binding_energy
        )

    return erlab.analysis.kspace._exact_other_axis_momentum(
        alpha_target,
        beta_target,
        kinetic_target,
        data.kspace.configuration,
        **data.kspace.angle_params,
    )


def _exact_hvdep_other_coord(
    data: xarray.DataArray, slit_momentum: np.ndarray, kz: np.ndarray
) -> xarray.DataArray:
    slit_axis = data.kspace.slit_axis
    slit_value = xarray.DataArray(
        slit_momentum, dims=slit_axis, coords={slit_axis: slit_momentum}
    )
    kz_value = xarray.DataArray(kz, dims="kz", coords={"kz": kz})
    return erlab.analysis.kspace.exact_hv_cut_coords(
        slit_value,
        kz_value,
        data.beta,
        data.hv,
        data.kspace._kinetic_energy,
        data.alpha,
        data.kspace.configuration,
        data.kspace.inner_potential,
        **data.kspace.angle_params,
    )[2]


def _hv_to_kz_subset(data: xarray.DataArray) -> xarray.DataArray:
    slit_axis = data.kspace.slit_axis
    slit_idx = np.unique(np.linspace(0, data.sizes[slit_axis] - 1, 4, dtype=int))
    eV_idx = np.unique(np.linspace(0, data.sizes["eV"] - 1, 3, dtype=int))
    return data.isel({slit_axis: slit_idx, "eV": eV_idx})


def _legacy_hv_to_kz(data: xarray.DataArray, hv_values) -> xarray.DataArray:
    hv = xarray.DataArray(np.asarray(hv_values), dims="hv", coords={"hv": hv_values})
    kinetic = hv - data.kspace.work_function + data.eV
    ang2k, k2ang = erlab.analysis.kspace.get_kconv_func(
        kinetic, data.kspace.configuration, data.kspace.angle_params
    )
    kx, ky = ang2k(*k2ang(data.kx, data.ky))
    return erlab.analysis.kspace.kz_func(kinetic, data.kspace.inner_potential, kx, ky)


def _self_consistent_hv_to_kz(data: xarray.DataArray, hv_values) -> xarray.DataArray:
    hv = xarray.DataArray(np.asarray(hv_values), dims="hv", coords={"hv": hv_values})
    kinetic = hv - data.kspace.work_function + data.eV
    target_order = ("hv", "eV", data.kspace.slit_axis)
    predicted = erlab.analysis.kspace.kz_func(
        kinetic, data.kspace.inner_potential, data.kx, data.ky
    )
    if "kz" not in predicted.dims:
        return predicted.transpose(*target_order)

    def crossing(z, residual):
        # These reference scans have at most one root on each contiguous segment.
        finite = np.flatnonzero(np.isfinite(residual))
        if not finite.size:
            return np.nan
        assert np.all(np.diff(finite) == 1)
        assert np.all(np.diff(residual[finite]) > 0.0)
        return np.interp(0.0, residual[finite], z[finite], left=np.nan, right=np.nan)

    root = xarray.apply_ufunc(
        crossing,
        data.kz,
        data.kz - predicted,
        input_core_dims=[("kz",), ("kz",)],
        vectorize=True,
        output_dtypes=[np.float64],
    )
    return root.transpose(*target_order)


def _legacy_hvdep_targets(
    data: xarray.DataArray, slit_momentum: np.ndarray, kz: np.ndarray
) -> tuple[xarray.DataArray, xarray.DataArray]:
    slit_axis = data.kspace.slit_axis
    other_axis = data.kspace.other_axis
    other_lims = data.kspace.estimate_bounds()[other_axis]
    other_mean = np.array([(other_lims[0] + other_lims[1]) / 2.0])

    slit_value = xarray.DataArray(
        slit_momentum, dims=slit_axis, coords={slit_axis: slit_momentum}
    )
    other_value = xarray.DataArray(
        other_mean, dims=other_axis, coords={other_axis: other_mean}
    )
    kz_value = xarray.DataArray(kz, dims="kz", coords={"kz": kz})
    kperp = erlab.analysis.kspace.kperp_from_kz(kz_value, data.kspace.inner_potential)

    kx, ky = (
        (slit_value, other_value) if slit_axis == "kx" else (other_value, slit_value)
    )
    alpha, _ = erlab.analysis.kspace.get_kconv_inverse(data.kspace.configuration)(
        kx, ky, kperp, data.kspace._kinetic_energy, **data.kspace.angle_params
    )
    hv = erlab.analysis.kspace.hv_func(
        kx,
        ky,
        kz_value,
        data.kspace.inner_potential,
        data.kspace.work_function,
        data.kspace._binding_energy,
    )

    hv = hv.squeeze(other_axis, drop=True)
    alpha = alpha.squeeze(other_axis, drop=True).broadcast_like(hv)
    return alpha, hv


@pytest.mark.parametrize("data_type", ["anglemap", "cut", "hvdep"])
def test_offsets(data_type, request) -> None:
    data = request.getfixturevalue(data_type).copy(deep=True)
    data.kspace.offsets.reset()
    data.kspace.offsets = {"xi": 10.0}
    answer = dict.fromkeys(data.kspace._valid_offset_keys, 0.0)
    answer["xi"] = 10.0
    assert dict(data.kspace.offsets) == answer

    with pytest.raises(
        KeyError,
        match=re.escape(
            "Invalid offset key 'invalid' for experimental configuration "
            f"{data.kspace.configuration}. Valid keys are: "
            f"{data.kspace._valid_offset_keys}."
        ),
    ):
        data.kspace.offsets["invalid"] = 10.0


def test_angle_scales_round_trip_and_do_not_extend_offsets(anglemap) -> None:
    data = anglemap.copy(deep=True)

    assert dict(data.kspace.angle_scales) == {"alpha": 1.0, "beta": 1.0}

    data.kspace.alpha_scale = 1.25
    data.kspace.beta_scale = 0.75

    assert data.attrs["alpha_scale"] == pytest.approx(1.25)
    assert data.attrs["beta_scale"] == pytest.approx(0.75)
    assert dict(data.kspace.angle_scales) == {"alpha": 1.25, "beta": 0.75}
    assert "alpha_scale" not in dict(data.kspace.offsets)
    assert "beta_scale" not in dict(data.kspace.offsets)

    data.kspace.angle_scales.reset()
    assert "alpha_scale" not in data.attrs
    assert "beta_scale" not in data.attrs
    assert dict(data.kspace.angle_scales) == {"alpha": 1.0, "beta": 1.0}


def test_angle_scales_mapping_helpers_and_setter(anglemap) -> None:
    data = anglemap.copy(deep=True)

    data.kspace.angle_scales.update([("alpha", 1.25)], beta=0.75)

    assert data.kspace.angle_scales == {"alpha": 1.25, "beta": 0.75}
    assert data.kspace.angle_scales != object()
    assert repr(data.kspace.angle_scales) == repr({"alpha": 1.25, "beta": 0.75})
    assert list(data.kspace.angle_scales.items()) == [("alpha", 1.25), ("beta", 0.75)]
    assert isinstance(data.kspace.angle_scales._repr_html_(), str)

    data.kspace.angle_scales.update(alpha=1.1)
    assert data.kspace.alpha_scale == pytest.approx(1.1)

    data.kspace.angle_scales = {"alpha": 1.25, "beta": 0.75}
    assert dict(data.kspace.angle_scales) == {"alpha": 1.25, "beta": 0.75}

    fresh = anglemap.copy(deep=True)
    fresh.kspace.angle_scales = {"beta": 1.5}

    assert dict(fresh.kspace.angle_scales) == {"alpha": 1.0, "beta": 1.5}


@pytest.mark.parametrize("value", [0.0, -1.0, np.nan, np.inf, np.array([1.0])])
def test_angle_scales_validate_positive_finite_values(anglemap, value: object) -> None:
    data = anglemap.copy(deep=True)

    with pytest.raises(ValueError, match="finite positive scalar"):
        data.kspace.alpha_scale = value

    with pytest.raises(ValueError, match="finite positive scalar"):
        data.kspace.angle_scales["beta"] = value

    with pytest.raises(KeyError, match="Invalid angle scale key"):
        data.kspace.angle_scales["gamma"] = 1.0

    with pytest.raises(KeyError, match="Invalid angle scale key"):
        _ = data.kspace.angle_scales["gamma"]


def test_angle_scales_match_manual_scaled_coordinates(anglemap) -> None:
    data = anglemap.isel(alpha=slice(0, 4), beta=slice(0, 4), eV=slice(0, 4)).copy(
        deep=True
    )
    manual = data.assign_coords(alpha=data.alpha * 1.2, beta=data.beta * 0.8)

    data.kspace.alpha_scale = 1.2
    data.kspace.beta_scale = 0.8

    scaled_bounds = data.kspace.estimate_bounds()
    expected_bounds = manual.kspace.estimate_bounds()
    for axis, bounds in expected_bounds.items():
        assert scaled_bounds[axis] == pytest.approx(bounds)

    bounds = {"kx": (-0.1, 0.1), "ky": (-0.1, 0.1)}
    resolution = {"kx": 0.1, "ky": 0.1}
    scaled = data.kspace.convert(bounds=bounds, resolution=resolution, silent=True)
    expected = manual.kspace.convert(bounds=bounds, resolution=resolution, silent=True)
    xarray.testing.assert_allclose(scaled, expected)
    xarray.testing.assert_allclose(data.alpha, anglemap.isel(alpha=slice(0, 4)).alpha)
    xarray.testing.assert_allclose(data.beta, anglemap.isel(beta=slice(0, 4)).beta)


@pytest.mark.parametrize(
    ("configuration", "coords", "true_offsets", "initial_guess"),
    _NORMAL_EMISSION_CASES,
)
def test_offsets_repr_shows_normal_emission(
    anglemap,
    configuration: AxesConfiguration,
    coords: dict[str, float],
    true_offsets: dict[str, float],
    initial_guess: list[float],
) -> None:
    data = _make_normal_emission_data(anglemap, configuration, coords)
    data.kspace.offsets = true_offsets
    alpha_normal, beta_normal = _solve_normal_emission_angles(
        configuration, coords, true_offsets, initial_guess
    )

    repr_str = repr(data.kspace.offsets)
    repr_match = re.search(r"normal emission: alpha=([^,]+), beta=([^\n]+)", repr_str)
    assert repr_match is not None
    assert float(repr_match.group(1)) == pytest.approx(alpha_normal, abs=1e-10)
    assert float(repr_match.group(2)) == pytest.approx(beta_normal, abs=1e-10)

    html = data.kspace.offsets._repr_html_()
    assert "normal alpha" in html
    assert "normal beta" in html

    html_alpha = re.search(r"<th>normal alpha</th><td>([^<]+)</td>", html)
    html_beta = re.search(r"<th>normal beta</th><td>([^<]+)</td>", html)
    assert html_alpha is not None
    assert html_beta is not None
    assert float(html_alpha.group(1)) == pytest.approx(alpha_normal, abs=1e-10)
    assert float(html_beta.group(1)) == pytest.approx(beta_normal, abs=1e-10)


def test_offsets_repr_omits_normal_emission_without_required_coords(anglemap) -> None:
    data = _make_normal_emission_data(anglemap, AxesConfiguration.Type1, {})
    data = data.reset_coords("xi", drop=True)

    assert repr(data.kspace.offsets) == "{'delta': 0.0, 'xi': 0.0, 'beta': 0.0}"

    html = data.kspace.offsets._repr_html_()
    assert "normal alpha" not in html
    assert "normal beta" not in html


def test_offsets_repr_normalizes_zero_normal_emission(anglemap) -> None:
    data = _make_normal_emission_data(
        anglemap, AxesConfiguration.Type2DA, {"xi": 0.0, "chi": 0.0}
    )
    data.kspace.offsets = {"delta": 0.0, "chi": 0.0, "xi": 0.0}

    assert "normal emission: alpha=0.0, beta=0.0" in repr(data.kspace.offsets)

    html = data.kspace.offsets._repr_html_()
    assert "<th>normal alpha</th><td>0.0</td>" in html
    assert "<th>normal beta</th><td>0.0</td>" in html


@pytest.mark.parametrize(
    ("configuration", "coords", "true_offsets", "initial_guess"),
    _NORMAL_EMISSION_CASES,
)
def test_set_normal(
    anglemap,
    configuration: AxesConfiguration,
    coords: dict[str, float],
    true_offsets: dict[str, float],
    initial_guess: list[float],
) -> None:
    data = _make_normal_emission_data(anglemap, configuration, coords)
    alpha_normal, beta_normal = _solve_normal_emission_angles(
        configuration, coords, true_offsets, initial_guess
    )

    data.kspace.set_normal(alpha_normal, beta_normal, delta=true_offsets["delta"])

    for key, expected in true_offsets.items():
        assert data.kspace.offsets[key] == pytest.approx(expected)

    kx, ky = erlab.analysis.kspace.get_kconv_forward(configuration)(
        alpha_normal, beta_normal, 1.0, **data.kspace.angle_params
    )

    assert float(kx) == pytest.approx(0.0, abs=1e-10)
    assert float(ky) == pytest.approx(0.0, abs=1e-10)


@pytest.mark.parametrize(
    ("configuration", "coords", "true_offsets", "initial_guess"),
    _NORMAL_EMISSION_CASES,
)
def test_set_normal_accepts_angle_scales_in_raw_data_coordinates(
    anglemap,
    configuration: AxesConfiguration,
    coords: dict[str, float],
    true_offsets: dict[str, float],
    initial_guess: list[float],
) -> None:
    data = _make_normal_emission_data(anglemap, configuration, coords)
    alpha_physical, beta_physical = _solve_normal_emission_angles(
        configuration, coords, true_offsets, initial_guess
    )
    alpha_scale = 1.25
    beta_scale = 0.75
    alpha_raw = alpha_physical / alpha_scale
    beta_raw = beta_physical / beta_scale

    data.kspace.set_normal(
        alpha_raw,
        beta_raw,
        delta=true_offsets["delta"],
        alpha_scale=alpha_scale,
        beta_scale=beta_scale,
    )

    assert data.kspace.alpha_scale == pytest.approx(alpha_scale)
    assert data.kspace.beta_scale == pytest.approx(beta_scale)
    for key, expected in true_offsets.items():
        assert data.kspace.offsets[key] == pytest.approx(expected)

    assert data.kspace._normal_emission_angles() == pytest.approx(
        (alpha_raw, beta_raw), abs=1e-10
    )
    kx, ky = erlab.analysis.kspace.get_kconv_forward(configuration)(
        alpha_raw * alpha_scale,
        beta_raw * beta_scale,
        1.0,
        **data.kspace.angle_params,
    )

    assert float(kx) == pytest.approx(0.0, abs=1e-10)
    assert float(ky) == pytest.approx(0.0, abs=1e-10)


def test_set_normal_preserves_delta_when_omitted(
    anglemap,
) -> None:
    configuration = AxesConfiguration.Type2
    coords = {"xi": 6.5}
    reference_offsets = {"delta": 3.0, "xi": 1.25, "beta": -2.75}
    alpha_normal, beta_normal = _solve_normal_emission_angles(
        configuration,
        coords,
        reference_offsets,
        [coords["xi"] - reference_offsets["xi"], reference_offsets["beta"]],
    )

    data = _make_normal_emission_data(anglemap, configuration, coords)
    data.kspace.offsets = {"delta": -17.5, "xi": 0.0, "beta": 0.0}

    data.kspace.set_normal(alpha_normal, beta_normal)

    assert data.kspace.offsets["delta"] == pytest.approx(-17.5)
    assert data.kspace.offsets["xi"] == pytest.approx(reference_offsets["xi"])
    assert data.kspace.offsets["beta"] == pytest.approx(reference_offsets["beta"])


def test_set_normal_overwrites_delta(anglemap) -> None:
    configuration = AxesConfiguration.Type2DA
    coords = {"xi": 4.5, "chi": -3.0}
    reference_offsets = {"delta": -5.0, "chi": 1.25, "xi": 0.75}
    alpha_normal, beta_normal = _solve_normal_emission_angles(
        configuration,
        coords,
        reference_offsets,
        [
            coords["chi"] - reference_offsets["chi"],
            coords["xi"] - reference_offsets["xi"],
        ],
    )

    data = _make_normal_emission_data(anglemap, configuration, coords)
    data.kspace.offsets = {"delta": 11.0, "chi": 0.0, "xi": 0.0}

    data.kspace.set_normal(alpha_normal, beta_normal, delta=8.5)

    assert data.kspace.offsets["delta"] == pytest.approx(8.5)
    assert data.kspace.offsets["chi"] == pytest.approx(reference_offsets["chi"])
    assert data.kspace.offsets["xi"] == pytest.approx(reference_offsets["xi"])


@pytest.mark.parametrize(
    ("target_configuration", "target_coords"),
    [
        pytest.param(
            AxesConfiguration.Type1,
            {"xi": 7.25},
            id="Type1",
        ),
        pytest.param(
            AxesConfiguration.Type2,
            {"xi": -6.5},
            id="Type2",
        ),
        pytest.param(
            AxesConfiguration.Type1DA,
            {"xi": 5.25, "chi": 6.5},
            id="Type1DA",
        ),
        pytest.param(
            AxesConfiguration.Type2DA,
            {"xi": 6.75, "chi": -4.0},
            id="Type2DA",
        ),
    ],
)
def test_set_normal_like(
    anglemap,
    target_configuration: AxesConfiguration,
    target_coords: dict[str, float],
) -> None:
    source_configuration = AxesConfiguration.Type1DA
    source_coords = {"xi": 5.25, "chi": 6.5}
    source_offsets = {"delta": 9.0, "chi": 2.0, "xi": 1.75}

    source = _make_normal_emission_data(anglemap, source_configuration, source_coords)
    source.kspace.offsets = source_offsets
    source.kspace.alpha_scale = 1.25
    source.kspace.beta_scale = 0.75
    alpha_normal, beta_normal = _solve_normal_emission_angles(
        source_configuration, source_coords, source_offsets, [3.5, -4.5]
    )

    target = _make_normal_emission_data(anglemap, target_configuration, target_coords)
    target.kspace.set_normal_like(source)

    assert target.kspace.alpha_scale == pytest.approx(source.kspace.alpha_scale)
    assert target.kspace.beta_scale == pytest.approx(source.kspace.beta_scale)
    assert target.kspace._normal_emission_angles() == pytest.approx(
        (
            alpha_normal / source.kspace.alpha_scale,
            beta_normal / source.kspace.beta_scale,
        )
    )

    expected_offsets = erlab.analysis.kspace._offsets_from_normal_emission(
        target_configuration,
        alpha_normal,
        beta_normal,
        xi=target_coords["xi"],
        chi=target_coords.get("chi"),
    )
    expected_offsets["delta"] = source_offsets["delta"]

    for key, expected in expected_offsets.items():
        assert target.kspace.offsets[key] == pytest.approx(expected)

    kx, ky = erlab.analysis.kspace.get_kconv_forward(target_configuration)(
        alpha_normal, beta_normal, 1.0, **target.kspace.angle_params
    )

    assert float(kx) == pytest.approx(0.0, abs=1e-10)
    assert float(ky) == pytest.approx(0.0, abs=1e-10)


def test_set_normal_like_rejects_non_dataarray(anglemap) -> None:
    with pytest.raises(TypeError, match=r"`other` must be an xarray\.DataArray\."):
        anglemap.kspace.set_normal_like(object())  # type: ignore[arg-type]


@pytest.mark.parametrize(("alpha", "beta"), [(np.nan, 0.0), (0.0, np.inf)])
def test_set_normal_rejects_nonfinite_input(
    anglemap, alpha: float, beta: float
) -> None:
    data = _make_normal_emission_data(
        anglemap, AxesConfiguration.Type1, {"xi": float(anglemap.xi.values)}
    )

    with pytest.raises(ValueError, match=r"must be a finite scalar"):
        data.kspace.set_normal(alpha, beta)


def test_set_normal_missing_chi(anglemap) -> None:
    data = _make_normal_emission_data(
        anglemap, AxesConfiguration.Type2DA, {"xi": float(anglemap.xi.values)}
    )

    with pytest.raises(
        IncompleteDataError,
        match=IncompleteDataError._make_message("coord", "chi"),
    ):
        data.kspace.set_normal(0.0, 0.0)


def _assert_kconv_case(
    request: pytest.FixtureRequest,
    *,
    use_dask: bool,
    energy_axis: str,
    data_type: str,
    configuration: AxesConfiguration,
    extra_dims: int,
    expect_error: bool = False,
) -> None:
    data = request.getfixturevalue(data_type).copy(deep=True)

    if energy_axis == "kinetic":
        data = data.assign_coords(eV=data.hv - data.kspace.work_function + data.eV)

    if extra_dims > 0:
        data = data.expand_dims({f"extra{i}": 2 for i in range(extra_dims)})

    if use_dask:
        data = data.chunk()

    data.attrs["configuration"] = configuration.value

    for c in AxesConfiguration:
        data_ = data.kspace.as_configuration(c)
        if c == configuration:
            xarray.testing.assert_identical(data_, data)
        else:
            assert data_.attrs["configuration"] == c.value

    del data_

    match configuration:
        case AxesConfiguration.Type1DA | AxesConfiguration.Type2DA:
            data = data.assign_coords(chi=0.0)

    if data_type == "hvdep":
        data.kspace.inner_potential = 10.0

    if expect_error:
        with pytest.raises(
            ValueError,
            match=r"Energy axis of photon energy dependent data must be in "
            r"binding energy.",
        ):
            data.kspace.convert(silent=False)
        return

    expected = request.getfixturevalue(
        f"config_{configuration.value}_{data_type.replace('angle', 'k')}"
    )

    if energy_axis == "kinetic":
        with pytest.warns(
            UserWarning,
            match="The energy axis seems to be in terms of kinetic energy, "
            "attempting conversion to binding energy.",
        ):
            kconv = data.kspace.convert(silent=False)
    else:
        kconv = data.kspace.convert(silent=False)

    if use_dask:
        kconv = kconv.compute()

    if extra_dims > 0:
        for j in range(1, extra_dims):
            xarray.testing.assert_allclose(
                expected, kconv.isel({f"extra{i}": j for i in range(extra_dims)})
            )
    else:
        xarray.testing.assert_allclose(expected, kconv)

    if data_type == "anglemap":
        assert len(kconv.shape) == 3 + extra_dims
        if extra_dims == 0:
            assert set(kconv.shape) == {10, 310}
        else:
            assert set(kconv.shape) == {10, 310, 2}

    elif data_type == "cut":
        assert len(kconv.shape) == 2 + extra_dims
        if extra_dims == 0:
            assert set(kconv.shape) == {310, 500}
        else:
            assert set(kconv.shape) == {310, 500, 2}

    elif data_type == "hvdep":
        assert len(kconv.shape) == 3 + extra_dims
        if extra_dims == 0:
            assert set(kconv.shape) == set(expected.shape)
        else:
            assert set(kconv.shape) == {*expected.shape, 2}

    assert isinstance(kconv, xarray.DataArray)
    assert not kconv.isnull().all()


@pytest.mark.parametrize("use_dask", [True, False], ids=["dask", "no-dask"])
@pytest.mark.parametrize("energy_axis", ["kinetic", "binding"])
@pytest.mark.parametrize("data_type", ["anglemap", "cut"])
@pytest.mark.parametrize(
    "configuration", AxesConfiguration, ids=[c.name for c in AxesConfiguration]
)
@pytest.mark.parametrize("extra_dims", [0, 1, 2], ids=["extra0", "extra1", "extra2"])
def test_kconv(
    use_dask: bool,
    energy_axis: str,
    data_type: str,
    configuration: AxesConfiguration,
    extra_dims: int,
    request: pytest.FixtureRequest,
) -> None:
    _assert_kconv_case(
        request,
        use_dask=use_dask,
        energy_axis=energy_axis,
        data_type=data_type,
        configuration=configuration,
        extra_dims=extra_dims,
    )


@pytest.mark.parametrize(
    ("configuration", "use_dask", "extra_dims"),
    [
        pytest.param(
            AxesConfiguration.Type1,
            False,
            0,
            id="Type1-binding-no-dask-extra0",
        ),
        pytest.param(
            AxesConfiguration.Type2DA,
            True,
            1,
            id="Type2DA-binding-dask-extra1",
        ),
    ],
)
def test_kconv_hvdep_binding_smoke(
    configuration: AxesConfiguration,
    use_dask: bool,
    extra_dims: int,
    request: pytest.FixtureRequest,
) -> None:
    _assert_kconv_case(
        request,
        use_dask=use_dask,
        energy_axis="binding",
        data_type="hvdep",
        configuration=configuration,
        extra_dims=extra_dims,
    )


@pytest.mark.parametrize(
    ("configuration", "use_dask"),
    [
        pytest.param(
            AxesConfiguration.Type1,
            False,
            id="Type1-kinetic-no-dask",
        ),
        pytest.param(
            AxesConfiguration.Type2DA,
            True,
            id="Type2DA-kinetic-dask",
        ),
    ],
)
def test_kconv_hvdep_kinetic_rejects(
    configuration: AxesConfiguration,
    use_dask: bool,
    request: pytest.FixtureRequest,
) -> None:
    _assert_kconv_case(
        request,
        use_dask=use_dask,
        energy_axis="kinetic",
        data_type="hvdep",
        configuration=configuration,
        extra_dims=0,
        expect_error=True,
    )


@pytest.mark.parametrize("missing_coord", ["alpha", "beta", "chi", "xi", "eV", "hv"])
def test_kconv_missing_coord(missing_coord, anglemap):
    data = anglemap.copy().assign_coords(chi=0.0)
    data.attrs["configuration"] = 4

    data = data.drop_vars(missing_coord)

    with pytest.raises(
        IncompleteDataError,
        match=IncompleteDataError._make_message("coord", missing_coord),
    ):
        data.kspace.convert(silent=True)


@pytest.mark.parametrize("missing_attr", ["configuration"])
def test_kconv_missing_attr(missing_attr, anglemap):
    data = anglemap.copy().assign_coords(chi=0.0)
    data.attrs["configuration"] = 4
    data.attrs.pop(missing_attr)

    with pytest.raises(
        IncompleteDataError,
        match=IncompleteDataError._make_message("attr", missing_attr),
    ):
        data.kspace.convert(silent=True)


def test_missing_kspace_parameter_accessors_warn(anglemap) -> None:
    data = anglemap.copy(deep=True)
    data.attrs.pop("sample_workfunction", None)
    data.attrs.pop("analyzer_work_function", None)
    data.attrs.pop("inner_potential", None)

    with pytest.warns(
        UserWarning,
        match=r"Analyzer work function not found in data attributes, assuming 4\.5 eV",
    ):
        assert data.kspace.work_function == pytest.approx(4.5)

    with pytest.warns(
        UserWarning,
        match=r"Inner potential not found in data attributes, assuming 10 eV",
    ):
        assert data.kspace.inner_potential == pytest.approx(10.0)


@pytest.mark.parametrize("property_name", ["analyzer_work_function", "work_function"])
@pytest.mark.parametrize(
    ("attrs", "expected"),
    [
        ({"sample_workfunction": "4.1"}, 4.1),
        ({"analyzer_work_function": "4.7", "sample_work_function": 4.9}, 4.7),
        ({"analyzer_work_function": 4.7, "sample_workfunction": 3.2}, 4.7),
    ],
)
def test_analyzer_work_function_reads_are_compatible_and_nonmutating(
    property_name, attrs, expected
):
    data = xarray.DataArray([1.0], attrs=attrs.copy())
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        assert getattr(data.kspace, property_name) == expected
    assert not caught
    assert data.attrs == attrs


@pytest.mark.parametrize("property_name", ["analyzer_work_function", "work_function"])
def test_analyzer_work_function_default_does_not_use_sample_value(property_name):
    data = xarray.DataArray([1.0], attrs={"sample_work_function": 5.2})
    with pytest.warns(UserWarning, match="Analyzer work function not found"):
        assert getattr(data.kspace, property_name) == 4.5
    assert data.attrs == {"sample_work_function": 5.2}


@pytest.mark.parametrize("property_name", ["analyzer_work_function", "work_function"])
def test_work_function_setters_keep_analyzer_and_sample_independent(property_name):
    data = xarray.DataArray([1.0])
    data.kspace.sample_work_function = np.float64(4.9)
    setattr(data.kspace, property_name, np.float64(4.2))
    assert data.attrs == {"sample_work_function": 4.9, "analyzer_work_function": 4.2}
    assert data.kspace.sample_work_function == 4.9
    assert data.kspace.analyzer_work_function == data.kspace.work_function == 4.2
    assert all(type(value) is float for value in data.attrs.values())


@pytest.mark.parametrize(
    "attrs", [{}, {"sample_workfunction": 4.1}, {"analyzer_work_function": 4.7}]
)
def test_missing_sample_work_function_has_no_fallback(attrs):
    data = xarray.DataArray([1.0], attrs=attrs.copy())
    with pytest.raises(IncompleteDataError, match="sample_work_function"):
        _ = data.kspace.sample_work_function
    assert data.attrs == attrs


@pytest.mark.parametrize("method", ["convert", "convert_coords"])
@pytest.mark.parametrize("jacobian", [False, True])
def test_work_function_migration_preserves_conversion(density_map, method, jacobian):
    legacy = density_map.copy(deep=True)
    canonical = density_map.copy(deep=True)
    canonical.kspace.analyzer_work_function = legacy.kspace.work_function
    canonical.attrs["sample_workfunction"] = 12.0  # The canonical value takes priority.
    canonical.kspace.sample_work_function = 100.0  # Unused by current conversion.
    original = canonical.copy(deep=True)
    expected = getattr(legacy.kspace, method)(jacobian=jacobian)
    result = getattr(canonical.kspace, method)(jacobian=jacobian)
    xarray.testing.assert_equal(result, expected)
    xarray.testing.assert_identical(canonical, original)
    assert result.kspace.sample_work_function == 100.0


def test_kspace_set_existing_configuration(anglemap):
    data = anglemap.copy().assign_coords(chi=0.0)

    with pytest.raises(
        AttributeError,
        match=r"Configuration is already set. To modify the experimental "
        r"configuration, use `DataArray.kspace.as_configuration`.",
    ):
        data.kspace.configuration = 4


def test_resolution_raises_nonpositive_kinetic_energy(anglemap) -> None:
    data = anglemap.copy(deep=True)
    data.kspace.work_function = 49.7

    with pytest.raises(
        ValueError,
        match=r"Nonphysical kinetic energy detected while estimating in-plane "
        r"momentum resolution: min\(E_k\)=",
    ):
        _ = data.kspace.best_kp_resolution

    with pytest.raises(
        ValueError,
        match=r"Nonphysical kinetic energy detected while estimating out-of-plane "
        r"momentum resolution: min\(E_k\)=",
    ):
        _ = data.kspace.best_kz_resolution

    with pytest.raises(
        ValueError,
        match=r"Nonphysical kinetic energy detected while converting to momentum "
        r"space: min\(E_k\)=",
    ):
        _ = data.kspace.convert(silent=True)


def test_best_kp_resolution_handles_other_axis_and_rejects_invalid_axis(
    anglemap,
) -> None:
    data = anglemap.copy(deep=True)
    data.kspace.beta_scale = 0.75

    assert np.isfinite(data.kspace._best_kp_resolution(data.kspace.other_axis))

    with pytest.raises(ValueError, match="not a valid in-plane momentum axis"):
        data.kspace._best_kp_resolution("bad")  # type: ignore[arg-type]


def test_estimate_resolution_from_numpoints_kz_uses_adjacent_spacing(hvdep) -> None:
    data = hvdep.copy(deep=True)
    lims = data.kspace.estimate_bounds()["kz"]

    out = data.kspace.estimate_resolution("kz", lims=lims, from_numpoints=True)
    expected = float((lims[1] - lims[0]) / (data.hv.size - 1))

    assert out == pytest.approx(expected)


def test_estimate_resolution_from_numpoints_single_point_returns_inf(anglemap) -> None:
    data = anglemap.isel(alpha=slice(0, 1)).copy(deep=True)
    axis = data.kspace.slit_axis

    out = data.kspace.estimate_resolution(axis, lims=(0.0, 1.0), from_numpoints=True)

    assert np.isinf(out)


def test_finite_minmax_all_nonfinite(anglemap) -> None:
    data = anglemap.copy(deep=True)
    mn, mx = data.kspace._finite_minmax(np.array([np.nan, np.inf, -np.inf]))
    assert np.isnan(mn)
    assert np.isnan(mx)


def test_check_kinetic_energy_warns_without_raising_for_nonfinite(anglemap) -> None:
    data = anglemap.copy(deep=True)
    kinetic = np.array([np.nan, np.inf, -np.inf])
    with pytest.warns(
        UserWarning,
        match=r"Cannot proceed while test context: kinetic energy contains no finite "
        r"values.",
    ):
        result = data.kspace._check_kinetic_energy(
            context="test context",
            kinetic_energy=kinetic,
            raise_on_violation=False,
        )
    assert result is kinetic


def test_check_kinetic_energy_raises_for_nonfinite(anglemap) -> None:
    data = anglemap.copy(deep=True)
    with pytest.raises(
        ValueError,
        match=r"Cannot proceed while test context: kinetic energy contains no finite "
        r"values.",
    ):
        _ = data.kspace._check_kinetic_energy(
            context="test context",
            kinetic_energy=np.array([np.nan, np.inf, -np.inf]),
        )


def test_check_kinetic_energy_warns_without_raising_for_nonphysical(anglemap) -> None:
    data = anglemap.copy(deep=True)
    data.kspace.work_function = 49.7
    with pytest.warns(
        UserWarning,
        match=r"Nonphysical kinetic energy detected while test context: min\(E_k\)=",
    ):
        result = data.kspace._check_kinetic_energy(
            context="test context",
            raise_on_violation=False,
        )
    xarray.testing.assert_identical(result, data.kspace._kinetic_energy)


def test_convert_coords_assigns_momentum_coords(anglemap) -> None:
    data = anglemap.copy(deep=True)
    out = data.kspace.convert_coords()

    assert "kx" in out.coords
    assert "ky" in out.coords
    assert set(out.kx.dims) == set(data.dims)
    assert set(out.ky.dims) == set(data.dims)
    assert np.isfinite(out.kx.values).all()
    assert np.isfinite(out.ky.values).all()


@pytest.mark.parametrize(
    ("configuration", "xi", "offsets"),
    [
        pytest.param(
            AxesConfiguration.Type1,
            7.25,
            {"delta": 12.5, "xi": 2.5, "beta": -3.75},
            id="type1",
        ),
        pytest.param(
            AxesConfiguration.Type2,
            -6.5,
            {"delta": -8.0, "xi": -1.75, "beta": 2.25},
            id="type2",
        ),
    ],
)
def test_convert_cut_uses_exact_slit_inverse_for_alpha_field(
    cut,
    configuration: AxesConfiguration,
    xi: float,
    offsets: dict[str, float],
) -> None:
    data = _make_alpha_field_cut(cut, configuration, xi=xi, offsets=offsets)

    converted = data.kspace.convert(silent=True)
    slit_axis = data.kspace.slit_axis

    expected_alpha = _exact_cut_target_alpha(data, converted[slit_axis].values)
    expected = _mask_alpha_domain(data, expected_alpha).transpose(*converted.dims)
    legacy = _mask_alpha_domain(
        data, _legacy_cut_target_alpha(data, converted[slit_axis].values)
    ).transpose(*converted.dims)

    finite = np.isfinite(converted.values)
    assert finite.any()
    assert np.allclose(converted.values[finite], expected.values[finite])
    assert not np.allclose(
        converted.values[finite],
        legacy.values[finite],
        equal_nan=True,
    )
    xarray.testing.assert_allclose(
        converted.coords[data.kspace.other_axis].reset_coords(drop=True),
        _exact_cut_other_coord(data, expected_alpha)
        .transpose(*converted.coords[data.kspace.other_axis].dims)
        .reset_coords(drop=True),
    )


def test_convert_cut_exact_slit_inverse_raises_when_multivalued(cut) -> None:
    data = _make_alpha_field_cut(
        cut,
        AxesConfiguration.Type1,
        xi=90.0,
        offsets={"delta": 0.0, "xi": 0.0, "beta": 0.0},
        beta=0.0,
    )

    with pytest.raises(ValueError, match="non-physical angle value or offset"):
        data.kspace.convert(silent=True)


def test_convert_cut_exact_slit_inverse_returns_nan_out_of_domain(cut) -> None:
    data = _make_alpha_field_cut(
        cut,
        AxesConfiguration.Type1,
        xi=7.25,
        offsets={"delta": 12.5, "xi": 2.5, "beta": -3.75},
    )

    lims = data.kspace.estimate_bounds()["kx"]
    out = data.kspace.convert(
        silent=True, kx=np.linspace(lims[0] - 0.1, lims[1] + 0.1, 64)
    )

    assert out.isel(kx=0).isnull().all()
    assert out.isel(kx=-1).isnull().all()
    assert not out.isel(kx=slice(1, -1)).isnull().all()


@pytest.mark.parametrize("hv_scan", [False, True])
def test_convert_cut_with_singleton_beta_dim_uses_exact_path(cut, hv_scan) -> None:
    data = _make_alpha_field_cut(
        cut,
        AxesConfiguration.Type1,
        xi=7.25,
        offsets={"delta": 12.5, "xi": 2.5, "beta": -3.75},
    )
    if hv_scan:
        data = data.drop_vars("hv").expand_dims(hv=[23.0, 25.0, 27.0])
        data.kspace.inner_potential = 10.0
    with_beta_dim = data.expand_dims(beta=[float(data.beta)])

    converted = with_beta_dim.kspace.convert(silent=True)
    reference = data.kspace.convert(silent=True)

    assert "beta" not in converted.dims
    xarray.testing.assert_allclose(converted, reference)


def test_convert_cut_with_zero_other_axis_collapses_coord_to_scalar(cut) -> None:
    data = _make_alpha_field_cut(
        cut,
        AxesConfiguration.Type1,
        xi=0.0,
        offsets={"delta": 0.0, "xi": 0.0, "beta": 0.0},
        beta=0.0,
    )

    converted = data.kspace.convert(silent=True)
    other_coord = converted.coords[data.kspace.other_axis]

    assert other_coord.ndim == 0
    assert np.isclose(float(other_coord), 0.0)


@pytest.mark.parametrize(
    ("configuration", "xi", "chi", "offsets"),
    [
        pytest.param(
            AxesConfiguration.Type1DA,
            5.25,
            6.5,
            {"delta": 9.0, "chi": 2.0, "xi": 1.75},
            id="type1da",
        ),
        pytest.param(
            AxesConfiguration.Type2DA,
            6.75,
            -4.0,
            {"delta": -5.0, "chi": 1.25, "xi": 0.75},
            id="type2da",
        ),
    ],
)
def test_convert_cut_uses_exact_da_inverse_for_alpha_field(
    cut,
    configuration: AxesConfiguration,
    xi: float,
    chi: float,
    offsets: dict[str, float],
) -> None:
    data = _make_alpha_field_cut(cut, configuration, xi=xi, chi=chi, offsets=offsets)

    converted = data.kspace.convert(silent=True)
    slit_axis = data.kspace.slit_axis

    expected_alpha = _mask_alpha_domain(
        data, _exact_cut_target_alpha(data, converted[slit_axis].values)
    ).transpose(*converted.dims)

    finite = np.isfinite(converted.values)
    assert finite.any()
    assert np.allclose(converted.values[finite], expected_alpha.values[finite])
    xarray.testing.assert_allclose(
        converted.coords[data.kspace.other_axis].reset_coords(drop=True),
        _exact_cut_other_coord(data, expected_alpha).reset_coords(drop=True),
    )


def test_convert_cut_exact_da_inverse_raises_when_noninvertible(cut) -> None:
    # At this tilt the slit momentum turns around at alpha = 0.
    data = _make_alpha_field_cut(
        cut,
        AxesConfiguration.Type1DA,
        xi=90.0,
        chi=0.0,
        beta=3.0,
        offsets={"delta": 0.0, "chi": 0.0, "xi": 0.0},
    )

    with pytest.raises(ValueError, match="not invertible"):
        data.kspace.convert(kx=[0.1])


@pytest.mark.parametrize(
    ("configuration", "xi", "offsets"),
    [
        pytest.param(
            AxesConfiguration.Type1,
            0.0,
            {"delta": 0.0, "xi": 0.0, "beta": 0.0},
            id="type1",
        ),
        pytest.param(
            AxesConfiguration.Type2,
            0.0,
            {"delta": 0.0, "xi": 0.0, "beta": 0.0},
            id="type2",
        ),
    ],
)
def test_convert_hv_cut_uses_exact_slit_inverse_for_alpha_field(
    hvdep,
    configuration: AxesConfiguration,
    xi: float,
    offsets: dict[str, float],
) -> None:
    data = _make_field_hvdep_cut(
        hvdep, configuration, field="alpha", xi=xi, offsets=offsets
    )

    converted = data.kspace.convert(silent=True)
    slit_axis = data.kspace.slit_axis

    expected_alpha, legacy_alpha = (
        _exact_hvdep_targets(data, converted[slit_axis].values, converted.kz.values)[0],
        _legacy_hvdep_targets(data, converted[slit_axis].values, converted.kz.values)[
            0
        ],
    )

    expected = expected_alpha.transpose(*converted.dims)
    legacy = legacy_alpha.transpose(*converted.dims)

    finite = np.isfinite(converted.values)
    assert finite.any()
    assert np.allclose(converted.values[finite], expected.values[finite])
    assert not np.allclose(
        converted.values[finite],
        legacy.values[finite],
        equal_nan=True,
    )
    xarray.testing.assert_allclose(
        converted.coords[data.kspace.other_axis].reset_coords(drop=True),
        _exact_hvdep_other_coord(
            data, converted[slit_axis].values, converted.kz.values
        ).reset_coords(drop=True),
    )


@pytest.mark.parametrize(
    ("configuration", "xi", "offsets"),
    [
        pytest.param(
            AxesConfiguration.Type1,
            0.0,
            {"delta": 0.0, "xi": 0.0, "beta": 0.0},
            id="type1",
        ),
        pytest.param(
            AxesConfiguration.Type2,
            0.0,
            {"delta": 0.0, "xi": 0.0, "beta": 0.0},
            id="type2",
        ),
    ],
)
def test_convert_hv_cut_uses_exact_slit_inverse_for_hv_field(
    hvdep,
    configuration: AxesConfiguration,
    xi: float,
    offsets: dict[str, float],
) -> None:
    data = _make_field_hvdep_cut(
        hvdep, configuration, field="hv", xi=xi, offsets=offsets
    )

    converted = data.kspace.convert(silent=True)
    slit_axis = data.kspace.slit_axis

    expected_hv, legacy_hv = (
        _exact_hvdep_targets(data, converted[slit_axis].values, converted.kz.values)[1],
        _legacy_hvdep_targets(data, converted[slit_axis].values, converted.kz.values)[
            1
        ],
    )

    expected = expected_hv.transpose(*converted.dims)
    legacy = legacy_hv.transpose(*converted.dims)

    finite = np.isfinite(converted.values)
    assert finite.any()
    assert np.allclose(converted.values[finite], expected.values[finite])
    assert not np.allclose(
        converted.values[finite],
        legacy.values[finite],
        equal_nan=True,
    )


@pytest.mark.parametrize("configuration", list(AxesConfiguration))
def test_convert_hv_cut_rejects_noninvertible_scan(density_map, configuration):
    # At zero slit momentum, the large middle deflection makes kz turn around.
    data = (
        density_map.sel(beta=0.0)
        .drop_vars("hv")
        .expand_dims(hv=[22.0, 26.0, 30.0])
        .assign_coords(beta=("hv", [0.0, 45.0, 0.0]))
    )
    data.attrs["configuration"] = configuration.value
    data.kspace.inner_potential = 10.0
    with pytest.raises(ValueError, match="not invertible"):
        data.kspace.convert(**{data.kspace.slit_axis: [0.0], "kz": [2.8]})


def test_convert_hv_cut_exact_slit_inverse_returns_nan_out_of_domain(hvdep) -> None:
    data = _make_field_hvdep_cut(
        hvdep,
        AxesConfiguration.Type1,
        field="hv",
        xi=0.0,
        offsets={"delta": 0.0, "xi": 0.0, "beta": 0.0},
    )

    lims = data.kspace.estimate_bounds()["kz"]
    out = data.kspace.convert(
        silent=True, kz=np.linspace(lims[0] - 0.2, lims[1] + 0.2, 64)
    )

    assert out.isel(kz=0).isnull().all()
    assert out.isel(kz=-1).isnull().all()
    assert not out.isel(kz=slice(1, -1)).isnull().all()


@pytest.mark.parametrize(
    ("configuration", "xi", "chi", "offsets"),
    [
        pytest.param(
            AxesConfiguration.Type1DA,
            5.25,
            6.5,
            {"delta": 9.0, "chi": 2.0, "xi": 1.75},
            id="type1da",
        ),
        pytest.param(
            AxesConfiguration.Type2DA,
            6.75,
            -4.0,
            {"delta": -5.0, "chi": 1.25, "xi": 0.75},
            id="type2da",
        ),
    ],
)
def test_convert_hv_cut_uses_exact_da_inverse_for_alpha_field(
    hvdep,
    configuration: AxesConfiguration,
    xi: float,
    chi: float,
    offsets: dict[str, float],
) -> None:
    data = _make_field_hvdep_cut(
        hvdep, configuration, field="alpha", xi=xi, chi=chi, offsets=offsets
    )

    converted = data.kspace.convert(silent=True)
    slit_axis = data.kspace.slit_axis
    expected_alpha, _ = _exact_hvdep_targets(
        data, converted[slit_axis].values, converted.kz.values
    )
    expected = expected_alpha.transpose(*converted.dims)

    finite = np.isfinite(converted.values)
    assert finite.any()
    assert np.allclose(converted.values[finite], expected.values[finite])
    xarray.testing.assert_allclose(
        converted.coords[data.kspace.other_axis].reset_coords(drop=True),
        _exact_hvdep_other_coord(
            data, converted[slit_axis].values, converted.kz.values
        ).reset_coords(drop=True),
    )


@pytest.mark.parametrize(
    ("configuration", "xi", "chi", "offsets"),
    [
        pytest.param(
            AxesConfiguration.Type1DA,
            5.25,
            6.5,
            {"delta": 9.0, "chi": 2.0, "xi": 1.75},
            id="type1da",
        ),
        pytest.param(
            AxesConfiguration.Type2DA,
            6.75,
            -4.0,
            {"delta": -5.0, "chi": 1.25, "xi": 0.75},
            id="type2da",
        ),
    ],
)
def test_convert_hv_cut_uses_exact_da_inverse_for_hv_field(
    hvdep,
    configuration: AxesConfiguration,
    xi: float,
    chi: float,
    offsets: dict[str, float],
) -> None:
    data = _make_field_hvdep_cut(
        hvdep, configuration, field="hv", xi=xi, chi=chi, offsets=offsets
    )

    converted = data.kspace.convert(silent=True)
    slit_axis = data.kspace.slit_axis
    expected_hv = _exact_hvdep_targets(
        data, converted[slit_axis].values, converted.kz.values
    )[1].transpose(*converted.dims)

    finite = np.isfinite(converted.values)
    assert finite.any()
    assert np.allclose(converted.values[finite], expected_hv.values[finite])


@pytest.mark.parametrize(
    ("configuration", "xi", "chi", "offsets"),
    [
        pytest.param(
            AxesConfiguration.Type1,
            0.0,
            None,
            {"delta": 0.0, "xi": 0.0, "beta": 0.0},
            id="type1",
        ),
        pytest.param(
            AxesConfiguration.Type2DA,
            6.75,
            -4.0,
            {"delta": -5.0, "chi": 1.25, "xi": 0.75},
            id="type2da",
        ),
    ],
)
def test_hv_to_kz_solves_for_kz_on_off_center_cuts(
    hvdep,
    configuration: AxesConfiguration,
    xi: float,
    chi: float | None,
    offsets: dict[str, float],
) -> None:
    data = _make_field_hvdep_cut(
        hvdep, configuration, field="alpha", xi=xi, chi=chi, offsets=offsets
    )
    converted = _hv_to_kz_subset(data.kspace.convert(silent=True))
    hv_values = [30.0, 45.0, 60.0]

    assert "kz" in converted.coords[converted.kspace.other_axis].dims

    out = converted.kspace.hv_to_kz(hv_values)
    expected = _self_consistent_hv_to_kz(converted, hv_values)

    assert "kz" not in out.dims
    xarray.testing.assert_allclose(out, expected)


def test_hv_to_kz_direct_formula_for_scalar_other_axis(cut) -> None:
    data = _make_alpha_field_cut(
        cut,
        AxesConfiguration.Type1,
        xi=0.0,
        offsets={"delta": 0.0, "xi": 0.0, "beta": 0.0},
        beta=0.0,
    )
    data.kspace.inner_potential = 10.0
    converted = data.kspace.convert(silent=True)
    hv_values = [25.0, 35.0, 45.0]

    out = converted.kspace.hv_to_kz(hv_values)
    expected = _self_consistent_hv_to_kz(converted, hv_values)

    assert "kz" not in out.dims
    assert converted.coords[data.kspace.other_axis].ndim == 0
    xarray.testing.assert_allclose(out, expected)


@pytest.mark.parametrize("hv_scan", [False, True])
@pytest.mark.parametrize("photon", [25.0, [25.0, 26.0]])
def test_hv_to_kz_preserves_independent_scans(density_map, hv_scan, photon):
    data = density_map.isel(beta=13).expand_dims(run=["a", "b"])
    data = data.assign_coords(
        temperature=("run", [20.0, 80.0]), beta=("run", [2.0, 7.0])
    )
    data.temperature.attrs["units"] = "K"
    data.kspace.inner_potential = 10.0
    grid = {"kx": [-0.1, 0.0, 0.1]}
    if hv_scan:
        data = data.drop_vars("hv").expand_dims(hv=[22.0, 26.0, 30.0])
        grid["kz"] = np.linspace(2.6, 3.0, 21)
    converted = data.kspace.convert(**grid)
    kz_values = converted.kspace.hv_to_kz(photon)
    assert kz_values.notnull().all()
    assert kz_values.temperature.variable.identical(data.temperature.variable)
    for run in data.run.values:
        expected = converted.sel(run=run).kspace.hv_to_kz(photon)
        xarray.testing.assert_allclose(kz_values.sel(run=run), expected)


@pytest.mark.parametrize("hv_scan", [False, True])
@pytest.mark.parametrize("configuration", [1, 3])
@pytest.mark.parametrize(("setting", "units"), [("beta", "deg"), ("eV", "eV")])
def test_hv_to_kz_zero_transverse_keeps_missing_run(
    density_map, configuration, hv_scan, setting, units
):
    data = density_map.sel(beta=0.0, eV=0.0).expand_dims(run=["a", "b"])
    data = data.assign_coords({setting: ("run", [0.0, np.nan], {"units": units})})
    data.attrs.update(
        configuration=configuration, analyzer_work_function=4.5, inner_potential=10.0
    )
    grid = {"kx": [0.0]}
    if hv_scan:
        data = data.drop_vars("hv").expand_dims(hv=[22.0, 26.0, 30.0])
        # For a centered run, we can calculate kz directly from photon energy.
        grid["kz"] = [2.8]
    result = data.chunk(run=1).kspace.convert(**grid).compute()
    assert result[setting].variable.identical(data[setting].variable)
    assert result.ky.dims == ("run",)
    assert result.ky.sel(run="b").isnull().all()
    kz_values = result.kspace.hv_to_kz(26.0)
    assert kz_values.sel(run="b").isnull().all()
    expected = erlab.analysis.kspace.kz_func(21.5, 10.0, 0.0, 0.0)
    assert kz_values.sel(run="a").item() == pytest.approx(expected)
    for run in ("b", ["b"]):
        missing = result.sel(run=run)
        xarray.testing.assert_identical(
            missing.kspace.hv_to_kz(26.0), kz_values.sel(run=run)
        )
        with pytest.raises(ValueError, match="no finite values"):
            missing.kspace.hv_to_kz(np.nan)


@pytest.mark.parametrize("beta", [0.0, 3.0])
@pytest.mark.parametrize("vary_binding_energy", [False, True])
def test_hv_to_kz_does_not_bridge_missing_beta(density_map, beta, vary_binding_energy):
    data = (
        density_map.isel(beta=0, eV=-1)
        .drop_vars("hv")
        .expand_dims(hv=np.arange(56.0, 65.0, 2.0))
        .assign_coords(beta=beta)
    )
    data.attrs.update(analyzer_work_function=4.5, inner_potential=10.0)
    if vary_binding_energy:
        data = data.assign_coords(eV=-0.3 + 0.01 * (data.hv - 60.0))
    z = data.kspace.convert_coords().kz.sel(alpha=0.0).values
    data = data.assign_coords(beta=("hv", [beta, beta, np.nan, beta, beta]))
    for grid in (z, z[::-1]):
        converted = data.kspace.convert(kx=[0.0], kz=grid)
        kz_values = converted.kspace.hv_to_kz([58.0, 60.0, 62.0])
        np.testing.assert_allclose(kz_values.values.ravel(), [z[1], np.nan, z[3]])
        # Coverage must not depend on which other planes were requested.
        for gap in (
            converted.isel(kz=[2]),
            data.kspace.convert(kx=[0.0], kz=[z[2]]),
        ):
            assert gap.kspace.hv_to_kz(60.0).isnull().all()
            assert gap.kspace.hv_to_kz([58.0, 60.0, 62.0]).isnull().all()
            with pytest.raises(ValueError, match="no finite values"):
                gap.kspace.hv_to_kz(np.nan)


def test_hv_to_kz_propagates_binding_energy_read_errors():
    reads = 0

    @dask.delayed
    def read():
        nonlocal reads
        reads += 1
        raise ValueError("unreadable binding energy")

    binding = dask.array.from_delayed(read(), shape=(2,), dtype=float)
    data = xarray.DataArray(
        [1.0, 2.0],
        dims="kx",
        coords={"kx": [0.1, 0.2], "ky": 0.0, "eV": ("kx", binding)},
        attrs={
            "configuration": 1,
            "analyzer_work_function": 4.5,
            "inner_potential": 10.0,
        },
    )
    with (
        dask.config.set(scheduler="synchronous"),
        pytest.raises(ValueError, match="unreadable binding energy"),
    ):
        data.kspace.hv_to_kz(60.0)
    assert reads == 1


def test_hv_to_kz_falls_back_to_legacy_when_stored_coord_path_is_unavailable(
    hvdep, monkeypatch
) -> None:
    data = _make_field_hvdep_cut(
        hvdep,
        AxesConfiguration.Type1,
        field="alpha",
        xi=0.0,
        offsets={"delta": 0.0, "xi": 0.0, "beta": 0.0},
    )
    converted = _hv_to_kz_subset(data.kspace.convert(silent=True))
    hv_values = [30.0, 45.0, 60.0]

    monkeypatch.setattr(
        erlab.accessors.kspace.MomentumAccessor,
        "_hv_to_kz_from_stored_coords",
        lambda self, kinetic: None,
    )

    out = converted.kspace.hv_to_kz(hv_values)
    expected = _legacy_hv_to_kz(converted, hv_values)

    xarray.testing.assert_allclose(out, expected)


@pytest.mark.parametrize("configuration", list(AxesConfiguration))
@pytest.mark.parametrize("descending", [False, True])
def test_hv_to_kz_measured_point_has_one_root(configuration, descending):
    # The residual at the measured point can be one floating-point step from zero.
    deflector = configuration in (AxesConfiguration.Type1DA, AxesConfiguration.Type2DA)
    data = xarray.DataArray(
        np.full((31, 5), 7.0),
        dims=("alpha", "hv"),
        coords={
            "alpha": np.arange(-15.0, 16.0),
            "hv": np.arange(50.0, 71.0, 5.0),
            "eV": 0.0,
            "xi": 0.0,
            "chi": 0.0,
            "beta": 15.0,
        },
        attrs={
            "configuration": configuration.value,
            "analyzer_work_function": 4.5,
            "delta_offset": 0.0 if deflector else 9.0,
            "inner_potential": 10.0,
        },
    )
    slit = data.kspace.slit_axis
    measured = data.kspace.convert_coords().sel(alpha=10.0 if deflector else 0.0)
    point = measured.sel(hv=60.0)
    grid = measured.kz.values
    if descending:
        grid = grid[::-1]
    result = data.kspace.convert(**{slit: [point[slit].item()], "kz": grid})
    assert result.isel(kz=2).item() == pytest.approx(7.0)
    assert result.kspace.hv_to_kz(60.0).item() == pytest.approx(
        point.kz.item(), abs=1e-12
    )


@pytest.mark.parametrize("configuration", list(AxesConfiguration))
@pytest.mark.parametrize("use_dask", [False, True])
def test_hv_to_kz_mixed_centering_is_local_to_run(density_map, configuration, use_dask):
    data = (
        density_map.sel(beta=0.0, eV=0.0)
        .drop_vars("hv")
        .expand_dims(run=["on", "off"], hv=np.arange(50.0, 71.0, 5.0))
        .assign_coords(
            beta=("run", [0.0, 10.0], {"units": "deg"}),
            temperature=("run", [10.0, 20.0], {"units": "K"}),
        )
    )
    data.attrs.update(
        configuration=configuration.value,
        analyzer_work_function=4.5,
        inner_potential=10.0,
    )
    slit, other = data.kspace.slit_axis, data.kspace.other_axis
    source = data.chunk(run=1) if use_dask else data
    # The first grid reaches both runs. The second only reaches the centered one.
    for planes in ([4.1], [4.44, 4.42]):
        grid = {slit: [0.0], "kz": planes}
        result = source.kspace.convert(**grid)
        assert result.beta.variable.identical(data.beta.variable)
        assert result.kspace_centered.dims == ("run",)
        np.testing.assert_array_equal(result.kspace_centered, [True, False])
        kz_values = result.kspace.hv_to_kz([60.0, 69.0]).compute()
        assert kz_values.temperature.variable.identical(data.temperature.variable)
        for run in data.run.values:
            single = data.sel(run=run).kspace.convert(**grid)
            assert single.kspace_centered.item() == (run == "on")
            actual = result.sel(run=run).compute()
            np.testing.assert_allclose(actual, single)
            np.testing.assert_allclose(actual[other], single[other])
            np.testing.assert_allclose(
                kz_values.sel(run=run), single.kspace.hv_to_kz([60.0, 69.0])
            )


@pytest.mark.parametrize("use_dask", [False, True])
@pytest.mark.parametrize(
    "middle",
    [None, [10.0, 10.1, 10.2], [10.0, np.nan, 10.0]],
    ids=["fixed", "varying", "gap"],
)
def test_hv_to_kz_concatenated_scans(density_map, use_dask, middle):
    data = (
        density_map.sel(beta=0.0, eV=0.0)
        .drop_vars("hv")
        .expand_dims(run=["on", "off", "third"], hv=[55.0, 60.0, 65.0])
        .assign_coords(
            beta=("run", [0.0, 10.0, 5.0], {"units": "deg"}),
            temperature=("run", [10.0, 20.0, 30.0], {"units": "K"}),
        )
    )
    data.attrs.update(analyzer_work_function=4.5, inner_potential=10.0)
    if middle is not None:
        data = data.assign_coords(
            beta=(("run", "hv"), [[0.0] * 3, middle, [5.0] * 3], data.beta.attrs)
        )
    if use_dask:
        data = data.chunk(run=1)

    def convert(source):
        return source.kspace.convert(kx=[0.0], kz=[4.1])

    together = convert(data)
    assert not together.kspace_centered.attrs
    xarray.testing.assert_identical(
        convert(data.sel(run=["off"])).compute(), together.sel(run=["off"]).compute()
    )
    expected = together.kspace.hv_to_kz(60.0).compute()
    assert expected.sel(run="on").notnull().all()
    for parts in (
        [data.isel(run=i) for i in range(3)],
        [data.isel(run=slice(1)), data.isel(run=slice(1, None))],
        [data.isel(run=slice(2)), data.isel(run=slice(2, None))],
    ):
        joined = xarray.concat(
            [convert(part) for part in parts],
            "run",
            coords="different",
            compat="equals",
        )
        assert joined.beta.variable.identical(together.beta.variable)
        xarray.testing.assert_identical(
            joined.kspace.hv_to_kz(60.0).compute(), expected
        )


@pytest.mark.parametrize("configuration", list(AxesConfiguration))
def test_hv_to_kz_centered_cut_uses_updated_binding_energy(density_map, configuration):
    data = (
        density_map.sel(beta=0.0, eV=0.0)
        .drop_vars("hv")
        .expand_dims(run=["on", "off"], hv=[55.0, 60.0, 65.0])
        .assign_coords(beta=("run", [0.0, 10.0]))
    )
    data.attrs.update(
        configuration=configuration.value,
        analyzer_work_function=4.5,
        inner_potential=10.0,
    )
    slit = data.kspace.slit_axis
    plane = erlab.analysis.kspace.kz_func(60.0 - 4.5 - 0.3, 10.0, 0.0, 0.0)
    result = data.kspace.convert(
        **{slit: [0.0, 0.1], "kz": plane + np.array([-0.002, 0.0, 0.002])}
    )
    # At zero slit momentum, binding energy varies with kz. At 0.1 Å⁻¹ it is
    # constant, so the calculated kz can lie outside the sampled range.
    fixed = erlab.analysis.kspace.kz_func(60.0 - 4.5 - 0.1, 10.0, 0.1, 0.0)
    result = result.assign_coords(
        eV=xarray.where(result[slit] == 0.0, -0.3 + 0.5 * (result.kz - plane), -0.1)
    )
    for order in (1, -1):
        kz_values = result.isel(kz=slice(None, None, order)).kspace.hv_to_kz(60.0)
        np.testing.assert_allclose(
            kz_values.sel(run="on"), [plane, fixed], atol=1e-12, rtol=0.0
        )


@pytest.mark.parametrize("configuration", list(AxesConfiguration))
@pytest.mark.parametrize("photon", [False, True])
@pytest.mark.parametrize("use_dask", [False, True])
def test_convert_cut_preserves_detector_binding_energy(
    density_map, configuration, photon, use_dask
):
    data = density_map.isel(beta=13, eV=0).assign_coords(hv=60.0)
    data.attrs.update(
        configuration=configuration.value,
        analyzer_work_function=4.5,
        inner_potential=10.0,
        delta_offset=8.0,
    )
    data = data.assign_coords(eV=-0.3 + 0.001 * data.alpha)
    data.eV.attrs.update(units="eV", reference="Au")
    if photon:
        data = data.drop_vars("hv").expand_dims(hv=[55.0, 60.0, 65.0])
    slit = data.kspace.slit_axis
    measured = data.kspace.convert_coords().sel(alpha=-4.0)
    if photon:
        measured = measured.sel(hv=60.0)
    grid = {slit: [measured[slit].item()]}
    if photon:
        grid["kz"] = measured.kz.item() + np.array([0.01, 0.0, -0.01])
    source = data.chunk(-1) if use_dask else data
    result = source.kspace.convert(**grid)
    assert result.eV.dims == result.dims
    assert result.eV.attrs == data.eV.attrs
    point = result.isel(kz=1) if photon else result
    assert point.compute().item() == pytest.approx(1.0)
    assert point.eV.compute().item() == pytest.approx(measured.eV.item(), abs=1e-12)
    expected = erlab.analysis.kspace.kz_func(
        60.0 - 4.5 + measured.eV.item(), 10.0, measured.kx.item(), measured.ky.item()
    )
    assert result.kspace.hv_to_kz(60.0).compute().item() == pytest.approx(
        expected, abs=1e-12
    )


@pytest.mark.parametrize("configuration", [1, 3])
@pytest.mark.parametrize("photon", [False, True])
def test_convert_reuses_beta_aligned_with_energy_channels(
    density_map, configuration, photon, monkeypatch
):
    reads = []

    @dask.delayed
    def read_beta():
        reads.append("beta")
        return np.array([1.0, 3.0])

    data = density_map.isel(beta=13)
    data.attrs.update(configuration=configuration, inner_potential=10.0)
    grid = {"kx": [-0.1, 0.1]}
    if photon:
        data = data.drop_vars("hv").expand_dims(hv=[22.0, 26.0, 30.0])
        grid["kz"] = [2.8, 2.9]
    data = data.assign_coords(beta=("eV", [1.0, 3.0], {"units": "deg"}))
    expected = data.kspace.convert(**grid)
    source = data.chunk(-1)
    source.beta.data = dask.array.from_delayed(read_beta(), shape=(2,), dtype=float)

    def unexpected(*args, **kwargs):
        pytest.fail("The coordinates of a single scan already share the same indexes")

    monkeypatch.setattr(erlab.analysis.kspace, "_align_cut_arrays", unexpected)
    result = source.kspace.convert(**grid)
    assert result.chunks is not None
    xarray.testing.assert_identical(result.compute(), expected)
    assert reads == ["beta"]


@pytest.mark.parametrize("photon", [False, True])
@pytest.mark.parametrize("configuration", [1, 3])
def test_convert_samples_binding_energy_and_intensity_at_the_same_positions(
    density_map, photon, configuration
):
    data = density_map.isel(beta=13).assign_coords(hv=60.0)
    data.attrs.update(
        configuration=configuration,
        analyzer_work_function=4.5,
        inner_potential=10.0,
        delta_offset=8.0,
    )
    data = (
        data.expand_dims(run=["a", "b"])
        .assign_coords(beta=("run", [1.0, 3.0]), channel=("eV", ["low", "high"]))
        .set_xindex("channel")
    )
    grid = {"kx": [-0.1, 0.0, 0.15]}
    if photon:
        data = data.drop_vars("hv").expand_dims(hv=[55.0, 60.0, 65.0])
        grid["kz"] = [4.0, 4.12, 4.2]
    binding_energy = data.eV - 0.1 + 0.003 * data.alpha - 0.002 * (data.hv - 60.0)
    data = data.assign_coords(eV=binding_energy)
    data.eV.attrs.update(units="eV", reference="Au")
    # Use binding energy as the intensity so both interpolated values must agree.
    data = data.copy(data=binding_energy.broadcast_like(data).values)
    source = data.chunk(run=1)
    result = source.kspace.convert(**grid)
    assert result.chunks is not None
    assert "channel" in result.xindexes
    assert result.eV.dims == ("eV", "run", *grid)
    assert result.eV.attrs == data.eV.attrs
    assert result.channel.variable.identical(data.channel.variable)
    kz_values = result.kspace.hv_to_kz([58.0, 60.0]).compute()
    result = result.compute()
    assert result.notnull().all()
    np.testing.assert_allclose(result, result.eV.transpose(*result.dims))
    for run in data.run.values:
        for channel in data.channel.values:
            sel = {"run": run, "channel": channel}
            single = data.sel(**sel).kspace.convert(**grid)
            np.testing.assert_allclose(result.sel(**sel).eV, single.eV)
            np.testing.assert_allclose(
                kz_values.sel(**sel), single.kspace.hv_to_kz([58.0, 60.0])
            )


@pytest.mark.parametrize("configuration", [1, 3])
def test_hv_to_kz_uses_requested_energy(density_map, configuration):
    data = density_map.isel(beta=13, eV=0).assign_coords(hv=60.0, eV=np.float32(-0.13))
    data.attrs.update(
        configuration=configuration, analyzer_work_function=4.5, inner_potential=10.0
    )
    scan = data.expand_dims(hv=[50.0, 60.0, 70.0])
    plane = scan.kspace.convert_coords().kz.sel(hv=60.0, alpha=0.0).item()
    converted = scan.kspace.convert(kx=[0.0], kz=[plane])
    with pytest.raises(ValueError, match="Nonphysical kinetic energy"):
        converted.kspace.hv_to_kz(4.0)
    with pytest.raises(ValueError, match="no finite values"):
        converted.assign_coords(eV=np.nan).kspace.hv_to_kz(60.0)
    for photon in (60.0, [60.0]):
        assert converted.kspace.hv_to_kz(photon).item() == pytest.approx(
            plane, abs=1e-12
        )

    requested = [53.0, 57.0]
    expected = data.kspace.convert(kx=[0.0]).kspace.hv_to_kz(requested)
    with pytest.warns(RuntimeWarning, match="not uniform"):
        single = scan.sel(hv=[60.0]).kspace.convert(kx=[0.0])
    xarray.testing.assert_identical(single.kspace.hv_to_kz(requested), expected)


@pytest.mark.parametrize("angular_map", [False, True])
@pytest.mark.parametrize("singleton", [False, True])
@pytest.mark.filterwarnings("ignore:Dimension.*not uniform")
def test_hv_to_kz_labels_scalar_request(density_map, angular_map, singleton):
    data = density_map.drop_vars("hv").expand_dims(hv=[60.0])
    data = data.assign_coords(monitor=("hv", [1.2], {"units": "mA"}))
    data.hv.attrs["units"] = "eV"
    data.attrs.update(analyzer_work_function=4.5, inner_potential=10.0)
    if not singleton:
        data = data.isel(hv=0)
    if not angular_map:
        data = data.isel(beta=13)
    converted = data.kspace.convert(
        **{axis: [0.0] for axis in data.kspace.momentum_axes}
    )
    scalar = converted.kspace.hv_to_kz(55.0)
    vector = converted.kspace.hv_to_kz([55.0]).isel(hv=0)
    xarray.testing.assert_allclose(scalar, vector)
    xarray.testing.assert_allclose(
        scalar, converted.kspace.hv_to_kz((55.0,)).isel(hv=0)
    )
    assert scalar.hv.item() == 55.0
    assert scalar.hv.attrs == data.hv.attrs
    assert scalar.monitor.variable.identical(data.monitor.variable.squeeze())
    assert converted.hv.item() == 60.0


@pytest.mark.parametrize("dim", ["alpha", "hv"])
def test_convert_cut_requires_one_dimensional_measured_axes(density_map, dim):
    data = density_map.isel(beta=12).drop_vars("hv").expand_dims(hv=[50.0, 60.0, 70.0])
    data.attrs.update(analyzer_work_function=4.5, inner_potential=10.0)
    bad_axis = data[dim] + 0.1 * data.eV
    data = data.assign_coords({dim: bad_axis})
    with pytest.raises(ValueError, match=dim):
        data.kspace.convert(kx=[0.0], kz=[4.1])


@pytest.mark.parametrize("configuration", list(AxesConfiguration))
def test_hv_to_kz_single_plane_next_to_gap(density_map, configuration):
    data = (
        density_map.sel(beta=0.0, eV=0.0)
        .drop_vars("hv")
        .expand_dims(hv=[55.0, 60.0, 65.0])
    )
    data.attrs.update(
        configuration=configuration.value,
        analyzer_work_function=4.5,
        inner_potential=10.0,
    )
    slit = data.kspace.slit_axis
    plane = data.kspace.convert_coords().kz.sel(hv=60.0, alpha=0.0).item()
    data = data.expand_dims(run=["full", "gap"]).assign_coords(
        beta=(("run", "hv"), [[0.0, 0.0, 0.0], [0.0, 0.0, np.nan]])
    )
    grid = {slit: [0.0], "kz": [plane]}
    result = data.chunk(run=1).kspace.convert(**grid)
    # Both measured points are exact zeros. Only one run is fully centered.
    np.testing.assert_allclose(result[data.kspace.other_axis], 0.0)
    kz_values = result.kspace.hv_to_kz([60.0, 65.0]).compute()
    assert kz_values.sel(hv=60.0).notnull().all()
    assert kz_values.sel(run="full", hv=65.0).notnull().all()
    assert kz_values.sel(run="gap", hv=65.0).isnull().all()
    # Selecting the plane as a scalar keeps the same constraint and its label.
    result.kz.attrs["units"] = "Å⁻¹"
    selected = result.isel(kz=0)
    scalar = selected.kspace.hv_to_kz([60.0, 65.0]).compute()
    xarray.testing.assert_identical(scalar.variable, kz_values.variable)
    for name in selected.coords:
        xarray.testing.assert_identical(scalar[name].variable, selected[name].variable)

    # Reindexing promotes the centering flag to allow a missing run. The
    # original flag and the selected plane must survive the calculation.
    expanded = selected.reindex(run=["full", "missing", "gap"])
    xarray.testing.assert_identical(
        expanded.kspace.hv_to_kz([60.0, 65.0]).compute(),
        scalar.reindex(run=expanded.run),
    )
    # An unknown flag cannot establish that an isolated zero is centered.
    unknown = result.assign_coords(
        kspace_centered=result.kspace_centered.where(result.run == "full")
    )
    assert unknown.kspace.hv_to_kz(65.0).sel(run="gap").isnull().all()

    # Both centered runs give the same kz values at each photon energy.
    centered = data.assign_coords(beta=xarray.zeros_like(data.beta)).kspace.convert(
        **grid
    )
    xarray.testing.assert_identical(
        centered.isel(kz=0).kspace.hv_to_kz(65.0),
        centered.kspace.hv_to_kz(65.0).assign_coords(kz=centered.kz[0].variable),
    )
    for run in data.run.values:
        single = data.sel(run=run).kspace.convert(**grid)
        np.testing.assert_allclose(
            kz_values.sel(run=run), single.kspace.hv_to_kz([60.0, 65.0])
        )


@pytest.mark.parametrize("axis", ["alpha", "hv"])
@pytest.mark.parametrize("off_center", [False, True])
def test_hv_to_kz_keeps_fixed_and_varying_binding_energies_separate(
    density_map, axis, off_center
):
    data = (
        density_map.sel(beta=0.0, eV=0.0)
        .drop_vars("hv")
        .expand_dims(hv=[55.0, 60.0, 65.0])
    )
    data.attrs.update(analyzer_work_function=4.5, inner_potential=10.0)
    data = data.expand_dims(run=["fixed", "varying"])
    slope = xarray.DataArray([0.0, 0.001], dims="run")
    data = data.assign_coords(
        beta=("run", [0.0, 3.0 if off_center else 0.0]),
        eV=-0.3 + slope * (data[axis] - data[axis].mean()),
    )
    data.eV.attrs = {"units": "eV", "reference": "Au"}
    for z in (4.12, 5.0):
        grid = {"kx": [0.0, 0.1], "kz": [z]}
        result = data.chunk(run=1).kspace.convert(**grid)
        fixed = result.sel(run="fixed")
        single = data.sel(run="fixed").kspace.convert(**grid)
        assert fixed.eV.attrs == single.eV.attrs
        np.testing.assert_array_equal(fixed.eV, single.eV.item())
        kz_values = result.kspace.hv_to_kz([60.0, 64.0]).compute()
        np.testing.assert_allclose(
            kz_values.sel(run="fixed"), single.kspace.hv_to_kz([60.0, 64.0])
        )
        assert kz_values.sel(run="varying").isnull().all()


def test_hv_to_kz_single_plane_with_hv_dependent_binding_energy(density_map):
    data = (
        density_map.sel(beta=0.0, eV=0.0)
        .drop_vars("hv")
        .expand_dims(hv=[50.0, 60.0, 70.0])
    )
    data.attrs.update(analyzer_work_function=4.5, inner_potential=10.0)
    data = data.assign_coords(eV=("hv", [-0.2, -0.1, 0.0], {"units": "eV"}))
    plane = data.kspace.convert_coords().kz.sel(hv=60.0, alpha=0.0).item()
    result = data.kspace.convert(kx=[0.0], kz=[plane])
    # With varying binding energy, one kz plane fixes kz only at its own hv.
    for view in (result, result.sel(kz=plane)):
        np.testing.assert_allclose(
            view.kspace.hv_to_kz([60.0, 65.0]).values.ravel(), [plane, np.nan]
        )
    assert result.eV.attrs == data.eV.attrs
    assert result.eV.item() == pytest.approx(-0.1)


def test_convert_estimates_kz_grid_with_missing_binding_energy(density_map):
    data = (
        density_map.sel(beta=0.0, eV=0.0)
        .drop_vars("hv")
        .expand_dims(hv=[50.0, 60.0, 70.0])
    )
    data.attrs.update(analyzer_work_function=4.5, inner_potential=10.0)
    data = data.expand_dims(run=["a", "b"]).assign_coords(eV=("run", [-0.1, np.nan]))
    result = data.kspace.convert(kx=[0.0])
    assert result.sel(run="b").isnull().all()
    expected = data.sel(run="a").kspace.convert(kx=[0.0])
    xarray.testing.assert_allclose(result.sel(run="a"), expected)


@pytest.mark.parametrize("kinetic", [False, True])
def test_convert_interpolates_binding_energy_linearly_with_nearest_intensity(
    density_map, kinetic, monkeypatch
):
    source = density_map.isel(beta=13, eV=0).assign_coords(hv=60.0)
    source.attrs.update(analyzer_work_function=4.5, inner_potential=10.0)
    energy = -0.3 + 0.001 * source.alpha
    if kinetic:
        energy = energy + 55.5
    source = source.assign_coords(eV=energy.astype(np.float32)).copy(
        data=source.alpha.values
    )
    source.eV.attrs.update(
        units="eV",
        long_name="Kinetic energy" if kinetic else "Binding energy",
        reference="Au",
    )
    original = source.copy(deep=True)
    block_sizes = _record_output_blocks(monkeypatch)
    interpolate_cut = erlab.analysis.kspace._interpolate_cut

    def record_fields(*args, **kwargs):
        fields = interpolate_cut(*args, **kwargs)
        block_sizes.extend(field.size for field in fields)
        return fields

    monkeypatch.setattr(erlab.analysis.kspace, "_interpolate_cut", record_fields)
    with warnings.catch_warnings():
        if kinetic:
            warnings.filterwarnings(
                "ignore", message="The energy axis seems to be in terms of kinetic"
            )
        measured = source.kspace.convert_coords().sel(alpha=[0.0, 4.0])
        target = float(0.75 * measured.kx[0] + 0.25 * measured.kx[1])
        with xarray.set_options(keep_attrs=False):
            result = (
                source.chunk(-1).kspace.convert(kx=[target], method="nearest").compute()
            )
    expected = 0.75 * float(source.eV.sel(alpha=0.0)) + 0.25 * float(
        source.eV.sel(alpha=4.0)
    )
    if kinetic:
        expected -= 55.5
    assert result.item() == 0.0
    # Interpolate angle, transverse momentum, binding energy and intensity once.
    assert sum(block_sizes) == 4 * result.size
    assert result.eV.item() == pytest.approx(expected, abs=1e-12)
    assert result.eV.attrs == {**source.eV.attrs, "long_name": "Binding energy"}
    xarray.testing.assert_identical(source, original)


def test_convert_preserves_small_binding_energy_changes_along_alpha(density_map):
    data = density_map.sel(beta=0.0, eV=0.0).assign_coords(hv=60.0)
    data.attrs.update(analyzer_work_function=4.5, inner_potential=10.0)
    data = data.expand_dims(run=["fixed", "varying"])
    # These differences are smaller than a floating-point step at 55.5 eV.
    slope = xarray.DataArray([0.0, 1e-17], dims="run")
    data = data.assign_coords(eV=-1e-13 + slope * data.alpha)
    data = data.copy(data=data.alpha.broadcast_like(data).values)
    data.eV.attrs.update(units="eV", reference="Au")
    measured = data.kspace.convert_coords().sel(alpha=4.0)
    target = measured.kx.sel(run="varying").item()
    # The kinetic energy is constant. Between pixels both runs must use
    # the continuous inverse, even when the binding energies differ.
    middle, _ = erlab.analysis.kspace.get_kconv_forward(1)(42.0, 0.0, 55.5 - 1e-13)
    result = data.chunk(run=1).kspace.convert(kx=[target, middle, 8.0]).compute()
    np.testing.assert_array_equal(result.eV.isel(kx=0), measured.eV)
    np.testing.assert_allclose(result.isel(kx=1), 42.0, atol=1e-12, rtol=0.0)
    np.testing.assert_allclose(
        result.eV.isel(kx=1), -1e-13 + 42.0 * slope, atol=0.0, rtol=1e-14
    )
    assert result.eV.attrs == data.eV.attrs
    assert result.eV.sel(run="fixed").isel(kx=2).item() == -1e-13
    assert result.eV.sel(run="varying").isel(kx=2).isnull()


def test_hv_to_kz_accepts_iterable_hv(config_1_hvdep) -> None:
    converted = _hv_to_kz_subset(config_1_hvdep)
    out = converted.kspace.hv_to_kz([30.0, 45.0, 60.0])
    expected = _self_consistent_hv_to_kz(converted, [30.0, 45.0, 60.0])

    assert out.dims == ("hv", "eV", converted.kspace.slit_axis)
    assert out.hv.size == 3
    xarray.testing.assert_allclose(out, expected)


def test_hv_to_kz_root_candidates_preserve_gaps_and_distinct_roots():
    # Group adjacent exact samples, count a root with a tiny residual once,
    # and never use the samples on either side of a gap as a bracket.
    residual = np.array([0.0, 0.0, 0.5, 1e-15, -0.5, np.nan, 0.5, -0.5])
    original = residual.copy()
    roots = erlab.accessors.kspace._hv_to_kz_root_candidates_1d(
        np.arange(residual.size, dtype=float), residual
    )
    np.testing.assert_array_equal(roots, [0.5, 3.0, 6.5])
    np.testing.assert_array_equal(residual, original)


@pytest.mark.parametrize(
    ("residual", "expected"),
    [
        # Neither row supplies a unique seed for the two separate branches.
        ([[1, -1, 1, 1], [1, 1, -1, 1]], [np.nan, np.nan]),
        # Follow the branch closest to the unique root at the second slit point.
        (
            [[1, -1, -1, 1], [1, 0, -1, -1], [1, -1, 0.5, 1], [1, 1, 1, 1]],
            [3.5, 4.0, 3.5, np.nan],
        ),
    ],
)
def test_solve_hv_to_kz_roots_2d_selects_continuous_branch(residual, expected):
    grid = np.arange(3.0, 7.0)
    slit = np.arange(len(residual), dtype=float)
    other = np.ones_like(residual, dtype=float)
    # Choose kinetic energies that give the prescribed residuals on each row.
    kinetic = (
        erlab.constants.rel_kzconv
        * ((grid + residual) ** 2 + slit[:, None] ** 2 + other**2)
        - 10.0
    )
    out = erlab.accessors.kspace._solve_hv_to_kz_roots_2d(
        grid,
        other,
        kinetic,
        slit,
        inner_potential=10.0,
        slit_axis="kx",
        direct=False,
    )
    np.testing.assert_allclose(out, expected, atol=1e-12)


def test_solve_hv_to_kz_roots_2d_rejects_nonfinite_inputs():
    out = erlab.accessors.kspace._solve_hv_to_kz_roots_2d(
        np.array([0.0, 4.0, np.inf]),
        np.array([[1.0, 1.0, 1.0], [1.0, 1.0, 1.0], [np.inf, 1.0, 1.0]]),
        np.array([[30.0] * 3, [np.nan] * 3, [30.0] * 3]),
        np.array([np.inf, 0.0, 0.0]),
        inner_potential=10.0,
        slit_axis="kx",
        direct=False,
    )
    assert np.isnan(out).all()


def test_convert_cut_without_energy_axis_keeps_scalar_energy(density_map) -> None:
    data = density_map.isel(beta=13, eV=0)
    out = data.kspace.convert(kx=[-0.1, 0.1])
    assert out.dims == ("kx",)
    assert out.notnull().all()
    assert out.eV.variable.identical(data.eV.variable)


def test_hv_to_kz_from_stored_coords_returns_none_without_other_axis(
    config_1_hvdep,
) -> None:
    converted = _hv_to_kz_subset(config_1_hvdep)
    converted = converted.drop_vars(converted.kspace.other_axis)
    kinetic = (
        xarray.DataArray([30.0], dims=("hv",), coords={"hv": [30.0]})
        - converted.kspace.work_function
        + converted.eV
    )

    out = converted.kspace._hv_to_kz_from_stored_coords(kinetic)

    assert out is None


def test_hv_to_kz_raises_without_stored_coord_or_legacy_metadata(
    config_1_hvdep, monkeypatch
) -> None:
    converted = _hv_to_kz_subset(config_1_hvdep)
    converted = converted.drop_vars(converted.kspace.other_axis)

    def _raise(self, kinetic):
        raise KeyError("missing-coordinate")

    monkeypatch.setattr(
        erlab.accessors.kspace.MomentumAccessor,
        "_hv_to_kz_legacy",
        _raise,
    )

    with pytest.raises(
        ValueError,
        match="requires the orthogonal in-plane momentum coordinate or enough metadata",
    ):
        converted.kspace.hv_to_kz([30.0])


def test_convert_retains_repeated_binding_energy(density_map):
    data = density_map.isel(beta=13, eV=0)
    data.kspace.inner_potential = 10.0
    data.eV.attrs["units"] = "eV"
    grid = {data.kspace.slit_axis: [0.0, 0.1]}
    expected = data.kspace.convert(**grid)
    repeated = data.assign_coords(eV=data.eV.broadcast_like(data.alpha))
    actual = repeated.kspace.convert(**grid)
    xarray.testing.assert_identical(actual, expected)
    xarray.testing.assert_allclose(
        actual.kspace.hv_to_kz(25.0), expected.kspace.hv_to_kz(25.0)
    )


@pytest.mark.parametrize("configuration", [1, 3])
@pytest.mark.parametrize("hv_scan", [False, True])
def test_convert_preserves_recorded_beta(density_map, configuration, hv_scan):
    data = density_map.isel(beta=13).assign_coords(beta=np.float32(3.0))
    data.attrs.update(configuration=configuration, beta_scale=1.11)
    data.beta.attrs.update(units="deg", long_name="Deflection")
    grid = {"kx": [-0.1, 0.1]}
    if hv_scan:
        data = data.drop_vars("hv").expand_dims(hv=[22.0, 26.0, 30.0])
        data.kspace.inner_potential = 10.0
        grid["kz"] = [2.8, 2.9]

    expected = data.kspace.convert(**grid)
    assert expected.beta.variable.identical(data.beta.variable)
    equivalents = [
        data.expand_dims("beta"),
        data.assign_coords(beta=data.beta.broadcast_like(data.alpha)),
    ]
    if hv_scan:
        equivalents.append(data.assign_coords(beta=data.beta.broadcast_like(data.hv)))
    for repeated in equivalents:
        actual = repeated.kspace.convert(**grid)
        xarray.testing.assert_identical(actual, expected)


@pytest.mark.parametrize("configuration", list(AxesConfiguration))
@pytest.mark.parametrize("hv_scan", [False, True])
def test_convert_missing_beta_is_local_to_run(density_map, configuration, hv_scan):
    data = density_map.isel(beta=13, eV=-1).expand_dims(run=["a", "b", "c"])
    data = data.assign_coords(beta=("run", [3.0, np.nan, 4.0], {"units": "deg"}))
    data.attrs.update(
        configuration=configuration.value,
        analyzer_work_function=4.5,
        inner_potential=10.0,
        delta_offset=8.0,
    )
    if hv_scan:
        data = data.drop_vars("hv").expand_dims(hv=[22.0, 26.0, 30.0])
    valid = ["a", "c"]
    expected = data.sel(run=valid).kspace.convert()
    actual = data.kspace.convert()
    xarray.testing.assert_identical(actual.sel(run=valid), expected)
    assert actual.sel(run="b").isnull().all()
    assert actual.beta.variable.identical(data.beta.variable)

    # The missing run has no bounds of its own. Use the same grid for each selection.
    grid = {k: actual[k].values for k in data.kspace.momentum_axes}
    for run in ("b", ["b"]):
        selected = data.sel(run=run).kspace.convert(**grid)
        xarray.testing.assert_identical(selected, actual.sel(run=run))

    for dim in ("alpha", "hv") if hv_scan else ("alpha",):
        repeated = data.assign_coords(beta=data.beta.broadcast_like(data[dim]))
        converted = repeated.chunk(run=1).kspace.convert().compute()
        xarray.testing.assert_identical(converted, actual)


def test_convert_no_finite_bounds(density_map):
    data = density_map.isel(beta=13).assign_coords(beta=np.nan)
    with pytest.raises(ValueError, match=r"finite.*kx"):
        data.kspace.convert()


@pytest.mark.parametrize("configuration", [1, 3])
@pytest.mark.parametrize("scan", ["cut", "fixed", "varying", "mixed"])
@pytest.mark.parametrize("use_dask", [False, True])
def test_convert_per_run_beta(density_map, configuration, scan, use_dask):
    data = density_map.isel(beta=13).expand_dims(run=["c", "a", "d", "b"])
    data = data.assign_coords(
        temperature=("run", [20.0, 50.0, 100.0, 150.0]),
        beta=("run", [2.0, 5.0, 7.0, 4.0]),
    )
    data.attrs.update(configuration=configuration, delta_offset=9.0, beta_scale=1.11)
    grid = {"kx": [-0.1, 0.1]}
    if scan != "cut":
        data = data.drop_vars("hv").expand_dims(hv=[22.0, 26.0, 30.0])
        data.kspace.inner_potential = 10.0
        grid["kz"] = [2.8, 2.9]
    if scan in ("varying", "mixed"):
        # Interleave fixed and varying scans across chunk boundaries.
        slopes = [0.1, 0.0, -0.1, 0.0] if scan == "mixed" else [0.1, -0.05, -0.1, 0.05]
        slope = xarray.DataArray(slopes, dims="run")
        data = data.assign_coords(beta=data.beta + slope * (data.hv - 22.0))

    data = data.copy(
        data=(data.alpha + data.hv + data.eV + data.temperature)
        .transpose(*data.dims)
        .values
    )
    data.temperature.attrs["units"] = "K"
    source = data.chunk({"run": 3}) if use_dask else data
    actual = source.kspace.convert(**grid)
    if use_dask:
        assert actual.chunksizes["run"] == (3, 1)
    actual = actual.compute()
    assert actual.run.variable.identical(data.run.variable)
    assert actual.temperature.variable.identical(data.temperature.variable)
    if scan in ("cut", "fixed"):
        assert actual.beta.variable.identical(data.beta.variable)
    else:
        recorded = [np.nan, 5.0, np.nan, 4.0] if scan == "mixed" else [np.nan] * 4
        np.testing.assert_array_equal(actual.beta, recorded)
    for run in data.run.values:
        expected = data.sel(run=run).kspace.convert(**grid)
        result = actual.sel(run=run)
        assert result.notnull().all()
        np.testing.assert_allclose(result, expected)
        np.testing.assert_allclose(result.ky, expected.ky)
