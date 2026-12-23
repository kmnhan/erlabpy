from collections.abc import Callable
from unittest.mock import patch

import dask.array
import dask.callbacks
import numpy as np
import pytest
import xarray as xr

import erlab.analysis
import erlab.constants
from erlab.constants import AxesConfiguration

kinetic = np.array([1.0, 2.0, 3.0])


@pytest.mark.parametrize("configuration", list(AxesConfiguration))
def test_change_configuration_shares_intensity(configuration) -> None:
    data = xr.DataArray(
        np.arange(24.0).reshape(3, 4, 2),
        dims=("alpha", "beta", "eV"),
        coords={"alpha": [-1.0, 0.0, 1.0], "beta": [-2.0, -1.0, 0.0, 1.0], "xi": 0.0},
        attrs={"configuration": 1, "sample": "original"},
        name="intensity",
    )
    before = data.copy(deep=True)

    result = erlab.analysis.kspace.change_configuration(data, configuration)

    assert np.shares_memory(result.data, data.data)
    np.testing.assert_array_equal(result.values, data.values)
    assert result.attrs["configuration"] == int(configuration)
    assert result.name == data.name
    result.attrs["sample"] = "changed"
    xr.testing.assert_identical(data, before)


@pytest.mark.parametrize("configuration", list(AxesConfiguration))
@pytest.mark.parametrize("energy", [1.0, 20.0, 120.0])
def test_forward_jacobian_matches_analytic_map(configuration, energy):
    params = {"delta": 23.0, "xi": 17.0, "xi0": 2.0}
    if configuration in (AxesConfiguration.Type1, AxesConfiguration.Type2):
        params["beta0"] = -3.0
    else:
        params.update(chi=11.0, chi0=-2.0)
    forward = erlab.analysis.kspace.get_kconv_forward(configuration)
    radius = erlab.constants.rel_kconv * np.sqrt(energy)
    alpha, beta = np.meshgrid(np.linspace(-40, 40, 7), [-10.0, 0.0, 20.0])
    a, b, tilt = (
        np.deg2rad(alpha),
        np.deg2rad(beta - params.get("beta0", 0)),
        np.deg2rad(15),
    )
    if configuration == AxesConfiguration.Type1:
        determinant = (
            radius**2
            * np.cos(a)
            * (np.cos(tilt) * np.cos(b) * np.cos(a) + np.sin(tilt) * np.sin(a))
        )
    elif configuration == AxesConfiguration.Type2:
        determinant = radius**2 * np.cos(b) * np.cos(a - tilt) ** 2
    else:
        perpendicular = forward(alpha, beta, energy, return_kperp=True, **params)[2]
        determinant = radius * perpendicular * np.sinc(np.hypot(alpha, beta) / 180)
    expected = np.abs(determinant * (np.pi / 180) ** 2)
    result = erlab.analysis.kspace._forward_jacobian_determinant(
        lambda a, b: np.array(forward(a, b, energy, **params)),
        (alpha, beta),
        initial_step=(0.1, 0.1),
    )
    np.testing.assert_allclose(result, expected, rtol=2e-7)


def test_forward_jacobian_boundaries_invalid_and_grid_independence():
    def forward(x):
        return np.array([np.where((x >= 0) & (x <= 1), np.exp(x), np.nan)])

    common = np.array([0.0, 0.13, 0.9, 1.0])

    def evaluate(points):
        return erlab.analysis.kspace._forward_jacobian_determinant(
            forward, (points,), initial_step=(0.1,)
        )

    coarse = evaluate(common)
    np.testing.assert_allclose(coarse, np.exp(common), rtol=2e-7)
    for points in (common[::-1], np.sort(np.r_[common, np.linspace(-0.5, 1.5, 37)])):
        result = evaluate(points)
        for point, value in zip(common, coarse, strict=True):
            np.testing.assert_array_equal(result[points == point], value)
        assert np.isnan(result[(points < 0) | (points > 1)]).all()
    # Check scalar and vector evaluations to floating-point precision.
    np.testing.assert_allclose(evaluate([0.13]), coarse[1:2], rtol=5e-13)


def test_forward_jacobian_composed_map_parameters_and_sample_order():
    def forward(x, y, energy):
        radial = 1 + 0.2 * (x * x + y * y)
        return energy * np.array([radial * x, radial * y])

    x = np.linspace(-0.4, 0.4, 17001)
    y = x[::-1] * 0.5
    energy = np.linspace(1, 20, x.size)

    def evaluate(x, y, energy):
        return erlab.analysis.kspace._forward_jacobian_determinant(
            forward, (x, y), parameters=(energy,), initial_step=(0.1, 0.1)
        )

    result = evaluate(x, y, energy)
    r2 = x * x + y * y
    np.testing.assert_allclose(
        result, energy**2 * (1 + 0.2 * r2) * (1 + 0.6 * r2), rtol=2e-7
    )
    np.testing.assert_array_equal(
        evaluate(x[::-1], y[::-1], energy[::-1]), result[::-1]
    )
    np.testing.assert_array_equal(evaluate(x[-1:], y[-1:], energy[-1:]), result[-1:])


@pytest.mark.parametrize("slope", [0.0, 1e-12])
def test_forward_jacobian_rejects_singular_maps(slope):
    def forward(x, y):
        return np.array([x + y, x + (1 + slope) * y])

    result = erlab.analysis.kspace._forward_jacobian_determinant(
        forward, (np.array([0.2, 0.4]), np.array([0.3, 0.5])), initial_step=(0.1, 0.1)
    )
    assert np.isnan(result).all()


def test_forward_jacobian_rejects_non_square_map():
    with pytest.raises(ValueError, match="must be square"):
        erlab.analysis.kspace._forward_jacobian_determinant(
            lambda x: np.array([x, x]), ([0.0, 1.0],), initial_step=(0.1,)
        )


def test_forward_jacobian_rejects_unconverged_derivative():
    result = erlab.analysis.kspace._forward_jacobian_determinant(
        lambda x: np.array([np.cbrt(x)]), ([0.0],), initial_step=(0.1,)
    )
    assert np.isnan(result).all()


def _manual_monotonic_interp(
    source_coord: np.ndarray, source_values: np.ndarray, target_coord: np.ndarray
) -> np.ndarray:
    finite = np.isfinite(source_coord) & np.isfinite(source_values)
    source_coord = np.asarray(source_coord[finite], dtype=float)
    source_values = np.asarray(source_values[finite], dtype=float)
    target_coord = np.asarray(target_coord, dtype=float)

    out = np.full(target_coord.shape, np.nan, dtype=float)
    if source_coord.size < 2:
        return out

    if source_coord[0] > source_coord[-1]:
        source_coord = source_coord[::-1]
        source_values = source_values[::-1]

    return np.interp(
        target_coord,
        source_coord,
        source_values,
        left=np.nan,
        right=np.nan,
    )


def _generate_funclist() -> list[tuple[Callable, Callable]]:
    funcs = []

    for delta, xi, xi0, beta0 in zip(
        [0, 90.0, -90.0],
        [0, 30.0, -30.0],
        [0.0, 10.0, -10.0],
        [0.0, 10.0, -10.0],
        strict=True,
    ):
        for config in (1, 2):
            funcs.append(  # noqa: PERF401
                erlab.analysis.kspace.get_kconv_func(
                    kinetic,
                    config,
                    {"delta": delta, "xi": xi, "xi0": xi0, "beta0": beta0},
                )
            )
    for delta, chi, chi0, xi, xi0 in zip(
        [0, 90.0, -90.0],
        [0, 10.0, -30.0],
        [0.0, 10.0, -10.0],
        [0.0, 10.0, -10.0],
        [0.0, 10.0, -10.0],
        strict=True,
    ):
        for config in (3, 4):
            funcs.append(  # noqa: PERF401
                erlab.analysis.kspace.get_kconv_func(
                    kinetic,
                    config,
                    {"delta": delta, "chi": chi, "chi0": chi0, "xi": xi, "xi0": xi0},
                )
            )

    return funcs


def test_transform() -> None:
    for forward_func, inverse_func in _generate_funclist():
        alpha, beta = inverse_func(*forward_func(10.0, 20.0))
        assert alpha.size == beta.size == kinetic.size
        assert np.allclose(alpha, 10.0)
        assert np.allclose(beta, 20.0)

        kx, ky = forward_func(*inverse_func(0.1, 0.2))
        assert kx.size == ky.size == kinetic.size
        assert np.allclose(kx, 0.1)
        assert np.allclose(ky, 0.2)


@pytest.mark.parametrize("configuration", list(AxesConfiguration))
@pytest.mark.parametrize("lazy", [False, True])
def test_forward_signed_normal_component(configuration, lazy):
    alpha = xr.DataArray([-30.0, -5.0, 0.0, 10.0, 25.0], dims="alpha")
    beta = xr.DataArray([-20.0, -5.0, 10.0, 30.0], dims="beta")
    energy = xr.DataArray([6.0, 40.0, 90.0], dims="energy")
    if lazy:
        alpha, beta, energy = (arr.chunk() for arr in (alpha, beta, energy))
    params = {"delta": 17.0, "xi": 13.0, "xi0": -2.0}
    if configuration in (AxesConfiguration.Type1, AxesConfiguration.Type2):
        params["beta0"] = 7.0
    else:
        params.update(chi=25.0, chi0=-10.0)
    forward = erlab.analysis.kspace.get_kconv_forward(configuration)
    components = forward(alpha, beta, energy, return_kperp=True, **params)
    assert len(components) == 3
    for original, component in zip(
        forward(alpha, beta, energy, **params), components[:2], strict=True
    ):
        xr.testing.assert_identical(component, original)
    assert all((component.chunks is not None) == lazy for component in components)
    expected = xr.broadcast(erlab.constants.rel_kconv**2 * energy, alpha, beta)[0]
    xr.testing.assert_allclose(
        sum(component**2 for component in components),
        expected.transpose(*components[0].dims),
    )


@pytest.mark.parametrize("configuration", list(AxesConfiguration))
@pytest.mark.parametrize("xi", [0.0, 180.0])
def test_forward_normal_component_keeps_hemisphere_sign(configuration, xi):
    kx, ky, kperp = erlab.analysis.kspace.get_kconv_forward(configuration)(
        0.0, 0.0, 40.0, xi=xi, return_kperp=True
    )
    np.testing.assert_allclose([kx, ky], [0.0, 0.0], atol=1e-14)
    expected = erlab.constants.rel_kconv * np.sqrt(40.0)
    assert kperp == pytest.approx(expected if xi == 0.0 else -expected)


def test_invalid_configuration_error_for_invalid_value() -> None:
    with pytest.raises(
        erlab.analysis.kspace.InvalidConfigurationError,
        match="get_kconv_forward received invalid configuration 999",
    ):
        erlab.analysis.kspace.get_kconv_forward(999)


@pytest.mark.parametrize(
    ("configuration", "context", "expected"),
    [
        pytest.param(
            999, None, "Invalid configuration 999.", id="invalid-without-context"
        ),
        pytest.param(
            AxesConfiguration.Type1,
            None,
            "Unexpected configuration Type1.",
            id="unexpected-without-context",
        ),
        pytest.param(
            AxesConfiguration.Type1,
            "exact cut conversion",
            "exact cut conversion received unexpected configuration Type1.",
            id="unexpected-with-context",
        ),
    ],
)
def test_invalid_configuration_error_message_variants(
    configuration, context: str | None, expected: str
) -> None:
    err = erlab.analysis.kspace.InvalidConfigurationError(
        configuration, context=context
    )

    assert str(err).startswith(expected)


def test_inverse_type1_beta_uses_quadrant_from_arctan2() -> None:
    kx, ky = 3.0, -1.0
    k_sq, k = 25.0, 5.0
    cx, sx = -1.0, 0.0
    cd, sd = 1.0, 0.0
    beta0 = 0.0

    _, beta = erlab.analysis.kspace._calc_inverse_type1(
        kx, ky, k_sq, k, cx, sx, cd, sd, beta0
    )

    kperp = np.sqrt(k_sq - kx**2 - ky**2)
    num = sd * kx - cd * ky
    den = sx * (cd * kx + sd * ky) + cx * kperp
    expected = np.rad2deg(np.arctan2(num, den)) + beta0

    assert np.isclose(beta, expected)
    # This case previously landed in the wrong branch near -14.5°.
    assert beta > 90.0


@pytest.mark.parametrize(
    ("configuration", "angle_params", "beta"),
    [
        pytest.param(
            AxesConfiguration.Type1,
            {"delta": 12.5, "xi": 7.25, "xi0": 2.5, "beta0": -3.75},
            4.5,
            id="type1",
        ),
        pytest.param(
            AxesConfiguration.Type2,
            {"delta": -8.0, "xi": -6.5, "xi0": -1.75, "beta0": 2.25},
            -3.0,
            id="type2",
        ),
    ],
)
def test_fixed_beta_slit_coefficients_reduce_forward_equation(
    configuration: AxesConfiguration,
    angle_params: dict[str, float],
    beta: float,
) -> None:
    alpha = np.linspace(-15.0, 15.0, 51)
    kx, ky = erlab.analysis.kspace.get_kconv_forward(configuration)(
        alpha, beta, 1.0, **angle_params
    )
    slit_axis = "kx" if configuration == AxesConfiguration.Type1 else "ky"
    slit_values = kx if slit_axis == "kx" else ky

    A, B = erlab.analysis.kspace._fixed_beta_slit_coefficients(
        configuration, beta, **angle_params
    )
    k_tot = erlab.constants.rel_kconv
    expected = k_tot * (A * np.cos(np.deg2rad(alpha)) + B * np.sin(np.deg2rad(alpha)))

    assert np.allclose(slit_values, expected)


@pytest.mark.parametrize(
    ("configuration", "angle_params", "beta"),
    [
        pytest.param(
            AxesConfiguration.Type1,
            {"delta": 12.5, "xi": 7.25, "xi0": 2.5, "beta0": -3.75},
            4.5,
            id="type1",
        ),
        pytest.param(
            AxesConfiguration.Type2,
            {"delta": -8.0, "xi": -6.5, "xi0": -1.75, "beta0": 2.25},
            -3.0,
            id="type2",
        ),
    ],
)
def test_fixed_beta_other_axis_coefficients_reduce_forward_equation(
    configuration: AxesConfiguration,
    angle_params: dict[str, float],
    beta: float,
) -> None:
    alpha = np.linspace(-15.0, 15.0, 51)
    kx, ky = erlab.analysis.kspace.get_kconv_forward(configuration)(
        alpha, beta, 1.0, **angle_params
    )
    other_values = ky if configuration == AxesConfiguration.Type1 else kx

    C, D = erlab.analysis.kspace._fixed_beta_other_axis_coefficients(
        configuration, beta, **angle_params
    )
    k_tot = erlab.constants.rel_kconv
    expected = k_tot * (C * np.cos(np.deg2rad(alpha)) + D * np.sin(np.deg2rad(alpha)))

    assert np.allclose(other_values, expected)


@pytest.mark.parametrize("descending", [False, True], ids=["ascending", "descending"])
@pytest.mark.parametrize(
    ("configuration", "angle_params", "beta"),
    [
        pytest.param(
            AxesConfiguration.Type1,
            {"delta": 12.5, "xi": 7.25, "xi0": 2.5, "beta0": -3.75},
            4.5,
            id="type1",
        ),
        pytest.param(
            AxesConfiguration.Type2,
            {"delta": -8.0, "xi": -6.5, "xi0": -1.75, "beta0": 2.25},
            -3.0,
            id="type2",
        ),
    ],
)
def test_exact_slit_cut_alpha_roundtrips_reference_cut(
    configuration: AxesConfiguration,
    angle_params: dict[str, float],
    beta: float,
    descending: bool,
) -> None:
    alpha = np.linspace(-15.0, 15.0, 61)
    if descending:
        alpha = alpha[::-1]

    kx, ky = erlab.analysis.kspace.get_kconv_forward(configuration)(
        alpha, beta, 1.0, **angle_params
    )
    slit_values = kx if configuration == AxesConfiguration.Type1 else ky

    recovered = erlab.analysis.kspace.exact_cut_alpha(
        slit_values,
        beta,
        1.0,
        alpha,
        configuration,
        **angle_params,
    )

    assert np.allclose(recovered, alpha)


def test_exact_slit_cut_alpha_returns_nan_out_of_domain() -> None:
    recovered = erlab.analysis.kspace.exact_cut_alpha(
        np.array([0.0, 10.0]),
        4.5,
        1.0,
        np.linspace(-10.0, 10.0, 21),
        AxesConfiguration.Type1,
        delta=12.5,
        xi=7.25,
        xi0=2.5,
        beta0=-3.75,
    )

    assert np.isfinite(recovered[0])
    assert np.isnan(recovered[1])


def test_exact_slit_cut_alpha_rejects_multivalued_reference_cut() -> None:
    alpha = np.linspace(-15.0, 15.0, 61)
    kx, _ = erlab.analysis.kspace.get_kconv_forward(AxesConfiguration.Type1)(
        alpha,
        0.0,
        1.0,
        delta=0.0,
        xi=90.0,
        xi0=0.0,
        beta0=0.0,
    )

    with pytest.raises(ValueError, match="non-physical angle value or offset"):
        erlab.analysis.kspace.exact_cut_alpha(
            kx,
            0.0,
            1.0,
            alpha,
            AxesConfiguration.Type1,
            delta=0.0,
            xi=90.0,
            xi0=0.0,
            beta0=0.0,
        )


@pytest.mark.parametrize(
    ("configuration", "angle_params", "descending"),
    [
        pytest.param(
            AxesConfiguration.Type1,
            {"delta": 12.5, "xi": 7.25, "xi0": 2.5, "beta0": -3.75},
            False,
            id="type1-ascending",
        ),
        pytest.param(
            AxesConfiguration.Type2,
            {"delta": -80.0, "xi": -80.0, "xi0": 0.0, "beta0": 0.0},
            True,
            id="type2-descending",
        ),
    ],
)
def test_exact_slit_cut_alpha_broadcasts_over_beta_and_kinetic_energy(
    configuration: AxesConfiguration,
    angle_params: dict[str, float],
    descending: bool,
) -> None:
    alpha_reference = xr.DataArray(np.linspace(-15.0, 15.0, 61), dims=("alpha",))
    if descending:
        alpha_reference = alpha_reference[::-1]

    beta = xr.DataArray(
        np.array([-20.0, -5.0, 10.0]),
        dims=("hv",),
        coords={"hv": [20, 30, 40]},
    )
    kinetic_energy = xr.DataArray(
        np.array([[22.0, 22.5, 23.0], [24.0, 24.5, 25.0], [26.0, 26.5, 27.0]]),
        dims=("hv", "eV"),
        coords={"hv": beta.hv, "eV": [-0.1, 0.0, 0.1]},
    )

    kx, ky = erlab.analysis.kspace.get_kconv_forward(configuration)(
        alpha_reference,
        beta,
        kinetic_energy,
        **angle_params,
    )
    slit_values = kx if configuration == AxesConfiguration.Type1 else ky

    recovered = erlab.analysis.kspace.exact_cut_alpha(
        slit_values,
        beta,
        kinetic_energy,
        alpha_reference,
        configuration,
        **angle_params,
    )
    expected = xr.broadcast(kinetic_energy, alpha_reference)[1]

    xr.testing.assert_allclose(
        recovered.transpose("hv", "eV", "alpha"),
        expected.transpose("hv", "eV", "alpha"),
    )


def test_exact_slit_cut_alpha_rejects_multivalued_broadcast_slice() -> None:
    alpha_reference = xr.DataArray(np.linspace(-15.0, 15.0, 61), dims=("alpha",))
    beta = xr.DataArray(np.array([-5.0, 0.0]), dims=("hv",), coords={"hv": [20, 30]})
    kinetic_energy = xr.DataArray(
        np.array([[22.0, 22.5], [24.0, 24.5]]),
        dims=("hv", "eV"),
        coords={"hv": beta.hv, "eV": [-0.05, 0.05]},
    )

    kx, _ = erlab.analysis.kspace.get_kconv_forward(AxesConfiguration.Type1)(
        alpha_reference,
        beta,
        kinetic_energy,
        delta=-85.0,
        xi=-85.0,
        xi0=0.0,
        beta0=0.0,
    )

    with pytest.raises(ValueError, match="non-physical angle value or offset"):
        erlab.analysis.kspace.exact_cut_alpha(
            kx,
            beta,
            kinetic_energy,
            alpha_reference,
            AxesConfiguration.Type1,
            delta=-85.0,
            xi=-85.0,
            xi0=0.0,
            beta0=0.0,
        )


@pytest.mark.parametrize(
    ("configuration", "angle_params"),
    [
        pytest.param(
            AxesConfiguration.Type1DA,
            {"delta": 9.0, "chi": 6.5, "chi0": 2.0, "xi": 5.25, "xi0": 1.75},
            id="type1da",
        ),
        pytest.param(
            AxesConfiguration.Type2DA,
            {"delta": -5.0, "chi": -4.0, "chi0": 1.25, "xi": 6.75, "xi0": 0.75},
            id="type2da",
        ),
    ],
)
def test_da_forward_inverse_roundtrips_principal_branch(
    configuration: AxesConfiguration,
    angle_params: dict[str, float],
) -> None:
    alpha = np.array([-12.0, -5.0, 0.0, 6.0, 11.0])
    beta = np.array([-6.0, -2.0, 0.0, 3.0, 7.0])
    kinetic_energy = np.linspace(21.0, 25.0, alpha.size)

    kx, ky = erlab.analysis.kspace.get_kconv_forward(configuration)(
        alpha, beta, kinetic_energy, **angle_params
    )
    recovered_alpha, recovered_beta = erlab.analysis.kspace.get_kconv_inverse(
        configuration
    )(kx, ky, None, kinetic_energy, **angle_params)

    assert np.allclose(recovered_alpha, alpha)
    assert np.allclose(recovered_beta, beta)


@pytest.mark.parametrize("descending", [False, True], ids=["ascending", "descending"])
@pytest.mark.parametrize(
    ("configuration", "angle_params", "beta"),
    [
        pytest.param(
            AxesConfiguration.Type1DA,
            {"delta": 9.0, "chi": 6.5, "chi0": 2.0, "xi": 5.25, "xi0": 1.75},
            4.5,
            id="type1da",
        ),
        pytest.param(
            AxesConfiguration.Type2DA,
            {"delta": -5.0, "chi": -4.0, "chi0": 1.25, "xi": 6.75, "xi0": 0.75},
            -3.0,
            id="type2da",
        ),
    ],
)
def test_exact_da_cut_alpha_roundtrips_reference_cut(
    configuration: AxesConfiguration,
    angle_params: dict[str, float],
    beta: float,
    descending: bool,
) -> None:
    alpha = np.linspace(-15.0, 15.0, 61)
    if descending:
        alpha = alpha[::-1]

    kx, ky = erlab.analysis.kspace.get_kconv_forward(configuration)(
        alpha, beta, 24.0, **angle_params
    )
    slit_values = kx if configuration == AxesConfiguration.Type1DA else ky

    recovered = erlab.analysis.kspace.exact_cut_alpha(
        slit_values,
        beta,
        24.0,
        alpha,
        configuration,
        **angle_params,
    )

    assert np.allclose(recovered, alpha)


@pytest.mark.parametrize("configuration", [3, 4])
@pytest.mark.parametrize("vary_energy", [True, False])
def test_da_cut_detector_dependent_geometry(configuration, vary_energy) -> None:
    alpha = xr.DataArray([-15.0, 0.0, 15.0], dims="alpha")
    energy = 50.0 + 0.5 * alpha if vary_energy else 50.0
    delta = 0.0 if vary_energy else 0.2 * alpha
    kx, ky = erlab.analysis.kspace.get_kconv_forward(configuration)(
        alpha, 1.0, energy, delta=delta
    )
    axis, slit = ("kx", kx) if configuration == 3 else ("ky", ky)
    target = xr.DataArray(slit.values, dims=axis, coords={axis: slit.values})
    actual = erlab.analysis.kspace.exact_cut_alpha(
        target, 1.0, energy, alpha, configuration, delta=delta
    )
    assert actual.dims == (axis,)
    xr.testing.assert_identical(actual[axis], target[axis])
    np.testing.assert_allclose(actual, alpha, atol=1e-12)


def test_exact_da_cut_alpha_returns_nan_out_of_domain() -> None:
    alpha_reference = np.linspace(-12.0, 12.0, 49)
    kx, _ = erlab.analysis.kspace.get_kconv_forward(AxesConfiguration.Type1DA)(
        alpha_reference,
        4.5,
        24.0,
        delta=9.0,
        chi=6.5,
        chi0=2.0,
        xi=5.25,
        xi0=1.75,
    )
    recovered = erlab.analysis.kspace.exact_cut_alpha(
        np.array([0.5 * float(kx.min() + kx.max()), float(kx.max()) + 0.1]),
        4.5,
        24.0,
        alpha_reference,
        AxesConfiguration.Type1DA,
        delta=9.0,
        chi=6.5,
        chi0=2.0,
        xi=5.25,
        xi0=1.75,
    )

    assert np.isfinite(recovered[0])
    assert np.isnan(recovered[1])


@pytest.mark.parametrize(
    ("configuration", "angle_params", "beta"),
    [
        pytest.param(
            AxesConfiguration.Type1DA,
            {"delta": 9.0, "chi": 6.5, "chi0": 2.0, "xi": 5.25, "xi0": 1.75},
            4.5,
            id="type1da",
        ),
        pytest.param(
            AxesConfiguration.Type2DA,
            {"delta": -5.0, "chi": -4.0, "chi0": 1.25, "xi": 6.75, "xi0": 0.75},
            -3.0,
            id="type2da",
        ),
    ],
)
def test_exact_da_cut_alpha_accepts_scalar_and_ndarray_targets(
    configuration: AxesConfiguration,
    angle_params: dict[str, float],
    beta: float,
) -> None:
    alpha_reference = np.linspace(-15.0, 15.0, 61)
    kx, ky = erlab.analysis.kspace.get_kconv_forward(configuration)(
        alpha_reference, beta, 24.0, **angle_params
    )
    slit_values = kx if configuration == AxesConfiguration.Type1DA else ky

    scalar_index = 17
    scalar_recovered = erlab.analysis.kspace.exact_cut_alpha(
        float(slit_values[scalar_index]),
        beta,
        24.0,
        alpha_reference,
        configuration,
        **angle_params,
    )

    assert np.asarray(scalar_recovered).shape == ()
    assert np.isclose(
        float(np.asarray(scalar_recovered)), alpha_reference[scalar_index]
    )

    grid_index = np.array([[5, 11], [19, 27]])
    grid_targets = np.asarray(slit_values[grid_index], dtype=float)
    grid_recovered = erlab.analysis.kspace.exact_cut_alpha(
        grid_targets,
        beta,
        24.0,
        alpha_reference,
        configuration,
        **angle_params,
    )

    assert grid_recovered.shape == grid_targets.shape
    assert np.allclose(grid_recovered, alpha_reference[grid_index])


@pytest.mark.parametrize(
    ("configuration", "angle_params", "descending"),
    [
        pytest.param(
            AxesConfiguration.Type1DA,
            {"delta": 9.0, "chi": 6.5, "chi0": 2.0, "xi": 5.25, "xi0": 1.75},
            False,
            id="type1da-ascending",
        ),
        pytest.param(
            AxesConfiguration.Type2DA,
            {"delta": -5.0, "chi": -4.0, "chi0": 1.25, "xi": 6.75, "xi0": 0.75},
            True,
            id="type2da-descending",
        ),
    ],
)
def test_exact_da_cut_alpha_broadcasts_over_beta_and_kinetic_energy(
    configuration: AxesConfiguration,
    angle_params: dict[str, float],
    descending: bool,
) -> None:
    alpha_reference = xr.DataArray(np.linspace(-15.0, 15.0, 61), dims=("alpha",))
    if descending:
        alpha_reference = alpha_reference[::-1]

    beta = xr.DataArray(
        np.array([-6.0, -1.0, 4.0]),
        dims=("hv",),
        coords={"hv": [20.0, 30.0, 40.0]},
    )
    kinetic_energy = xr.DataArray(
        np.array([[22.0, 22.5], [24.0, 24.5], [26.0, 26.5]]),
        dims=("hv", "eV"),
        coords={"hv": beta.hv, "eV": [-0.05, 0.05]},
    )

    kx, ky = erlab.analysis.kspace.get_kconv_forward(configuration)(
        alpha_reference,
        beta,
        kinetic_energy,
        **angle_params,
    )
    slit_axis = "kx" if configuration == AxesConfiguration.Type1DA else "ky"
    slit_values = (kx if configuration == AxesConfiguration.Type1DA else ky).rename(
        {"alpha": slit_axis}
    )

    recovered = erlab.analysis.kspace.exact_cut_alpha(
        slit_values,
        beta,
        kinetic_energy,
        alpha_reference,
        configuration,
        **angle_params,
    )
    expected = xr.broadcast(
        kinetic_energy, alpha_reference.rename({"alpha": slit_axis})
    )[1]

    xr.testing.assert_allclose(
        recovered.transpose("hv", "eV", slit_axis),
        expected.transpose("hv", "eV", slit_axis),
    )


@pytest.mark.parametrize("beta", [0.0, 3.0])
def test_exact_da_cut_alpha_rejects_multivalued_reference_cut(beta) -> None:
    # With this tilt, the slit momentum is proportional to cos(hypot(alpha, beta)).
    # The turning point is between the two measured angles.
    with pytest.raises(ValueError, match="non-physical angle value or offset"):
        erlab.analysis.kspace.exact_cut_alpha(
            np.array([0.1]), beta, 24.0, [-5.0, 4.0], AxesConfiguration.Type1DA, xi=90.0
        )


def test_cut_inverse_rejects_interior_turns() -> None:
    with pytest.raises(ValueError, match="turns around"):
        erlab.analysis.kspace.exact_cut_alpha(0.0, 0.0, 40.0, [-5.0, 4.0], 1, xi=90.0)
    with pytest.raises(ValueError, match="turns around"):
        erlab.analysis.kspace.exact_cut_alpha(
            xr.DataArray([0.0], dims="kx"),
            0.0,
            40.0,
            [-5.0, 4.0],
            1,
            xi=xr.DataArray([0.0, 90.0], dims="run").chunk(run=1),
        ).compute()
    # A nearly perpendicular slit produces two closely spaced extrema near
    # 30.35 degrees. Checking only the endpoints misses both extrema.
    with pytest.raises(ValueError, match="not invertible"):
        erlab.analysis.kspace.exact_cut_alpha(
            0.0,
            6.0,
            40.0,
            [-35.0, 35.0],
            3,
            delta=89.96186530522718,
            chi=-2.104207811499865,
        )


@pytest.mark.parametrize("configuration", list(AxesConfiguration))
def test_hv_cut_changing_orientation(configuration) -> None:
    hv = xr.DataArray([50.0, 61.0, 72.0], dims="hv")
    xi = xr.DataArray([1.0, 2.0, -3.0], dims="hv")
    beta = xr.DataArray([1.0, 1.5, 2.0], dims="hv")
    forward = erlab.analysis.kspace.get_kconv_forward(configuration)
    kx, ky = forward(3.0, beta, hv - 4.5, xi=xi)
    slit = (
        kx
        if configuration in (AxesConfiguration.Type1, AxesConfiguration.Type1DA)
        else ky
    )
    z = erlab.analysis.kspace.kz_func(hv - 4.5, 10.0, kx, ky)

    def invert(h, b, xi):
        return erlab.analysis.kspace.exact_hv_cut_coords(
            slit[1].item(),
            [z[1].item()],
            b,
            h,
            h - 4.5,
            [-10.0, 10.0],
            configuration,
            10.0,
            xi=xi,
        )

    targets = invert(hv, beta, xi)
    np.testing.assert_allclose(targets[0], [3.0], atol=1e-11)
    np.testing.assert_allclose(targets[1], [61.0], atol=1e-11)
    for result, expected in zip(
        invert(hv.chunk(hv=1), beta.chunk(hv=1), xi), targets, strict=True
    ):
        xr.testing.assert_allclose(result.compute(), expected)
    # A fixed beta alone does not imply a fixed sample orientation.
    np.testing.assert_allclose(invert(hv, 1.5, xi)[0], [3.0], atol=1e-11)


def test_hv_cut_aligns_beta_by_photon_energy() -> None:
    hv = xr.DataArray([50.0, 60.0, 70.0], dims="hv", coords={"hv": [50, 60, 70]})
    beta = 0.1 * hv + xr.DataArray([2.0, 5.0], dims="run", coords={"run": [1, 2]})

    def invert(b):
        return erlab.analysis.kspace.exact_hv_cut_coords(
            [0.1, 0.2],
            [3.9, 4.0],
            b,
            hv,
            hv - 4.5,
            [-15.0, 15.0],
            1,
            10.0,
            delta=0.1 * hv,
        )

    for actual, expected in zip(invert(beta[::-1]), invert(beta), strict=True):
        assert expected.notnull().all()
        xr.testing.assert_identical(actual, expected)
    with pytest.raises(ValueError, match="hv"):
        invert(beta.assign_coords(hv=hv + 1.0))


@pytest.mark.parametrize("configuration", [1, 3])
@pytest.mark.parametrize(
    "varying_runs", [(), (2,), (1, 2)], ids=["fixed", "mixed", "varying"]
)
def test_hv_cut_shared_run_dimension(configuration, varying_runs) -> None:
    hv = xr.DataArray([50.0, 60.0, 70.0], dims="hv")
    beta = xr.DataArray(
        [2.0, 5.0],
        dims="run",
        coords={"run": [1, 2], "temperature": ("run", [20.0, 50.0], {"units": "K"})},
    )
    if varying_runs:
        beta = beta + beta.run.isin(varying_runs) * (hv - 50.0) * 0.05

    def invert(b, energy):
        return erlab.analysis.kspace.exact_hv_cut_coords(
            [0.1, 0.2],
            [3.9, 4.0],
            b,
            hv,
            energy,
            [-15.0, 15.0],
            configuration,
            10.0,
            delta=9.0,
        )

    batch = invert(beta, (hv - 4.5).expand_dims(run=beta.run))
    for run in beta.run.values:
        single = invert(beta.sel(run=run, drop=True), hv - 4.5)
        for actual, expected in zip(batch, single, strict=True):
            xr.testing.assert_identical(actual.temperature, beta.temperature)
            assert expected.notnull().all()
            xr.testing.assert_allclose(actual.sel(run=run, drop=True), expected)


@pytest.mark.parametrize("configuration", [1, 3])
def test_hv_cut_rejects_singular_geometry(configuration) -> None:
    with pytest.raises(ValueError, match="singular projection"):
        erlab.analysis.kspace.exact_hv_cut_coords(
            [0.0],
            [3.9],
            0.0,
            [50.0, 55.0],
            [45.5, 50.5],
            [-10.0, 10.0],
            configuration,
            10.0,
            delta=90.0,
        )


@pytest.mark.parametrize("configuration", list(AxesConfiguration))
@pytest.mark.parametrize("beta", [0.0, 4.5])
def test_continuous_cut_inverses(configuration, beta) -> None:
    # The interior points are deliberately far from the measured angles and
    # photon energies. A sampled inverse cannot recover them to this precision.
    params = {"delta": 19.0, "xi": 12.0, "xi0": 2.0}
    if configuration in (AxesConfiguration.Type1, AxesConfiguration.Type2):
        params["beta0"] = -1.5
    else:
        params.update(chi=6.0, chi0=0.5)
    forward = erlab.analysis.kspace.get_kconv_forward(configuration)
    alpha = np.array([-12.0, -3.51, 0.0, 7.35, 12.0])
    reference = [12.0, 2.0, -12.0]
    slit = (
        "kx"
        if configuration in (AxesConfiguration.Type1, AxesConfiguration.Type1DA)
        else "ky"
    )
    kx, ky = forward(alpha, beta, 48.0, **params)
    result = erlab.analysis.kspace.exact_cut_alpha(
        kx if slit == "kx" else ky, beta, 48.0, reference, configuration, **params
    )
    np.testing.assert_allclose(result, alpha, rtol=0, atol=1e-11)
    np.testing.assert_array_equal(result[[0, -1]], alpha[[0, -1]])

    hv = xr.DataArray([80.0, 63.0, 50.0], dims="hv")
    binding = xr.DataArray([0.0, -0.35], dims="eV")
    expected_hv = np.array([50.0, 59.35, 63.2, 70.1, 80.0])
    kinetic = expected_hv - 4.5
    kx, ky = forward(alpha, beta, kinetic, **params)
    kz = erlab.analysis.kspace.kz_func(kinetic, 10.0, kx, ky)
    recovered = erlab.analysis.kspace.exact_hv_cut_coords(
        kx if slit == "kx" else ky,
        kz,
        xr.full_like(hv, beta),
        hv,
        hv - 4.5 + binding,
        reference,
        configuration,
        10.0,
        **params,
    )
    for field, expected in zip(
        recovered, (alpha, expected_hv, ky if slit == "kx" else kx), strict=True
    ):
        assert field.dims == (slit, "kz", "eV")
        np.testing.assert_allclose(np.diag(field[..., 0]), expected, rtol=0, atol=1e-11)
        assert np.isnan(field[-1, -1, 1])
    np.testing.assert_array_equal(
        np.diag(recovered[0][..., 0])[[0, -1]], alpha[[0, -1]]
    )
    np.testing.assert_allclose(
        np.diag(recovered[1][..., 1])[:-1], expected_hv[:-1] + 0.35, rtol=0, atol=1e-11
    )


@pytest.mark.parametrize("configuration", list(AxesConfiguration))
@pytest.mark.parametrize("lazy", [False, True])
def test_float32_cut_geometry_recovers_detector_corners(configuration, lazy) -> None:
    # Pair both detector edges with the ends of the photon energy scan.
    alpha = xr.DataArray(np.array([-15.0, 0.0, 15.0], dtype=np.float32), dims="hv")
    hv = xr.DataArray(np.array([50.0, 60.0, 70.0], dtype=np.float32), dims="hv")
    if lazy:
        alpha, hv = alpha.chunk(), hv.chunk()
    beta = np.float32(3.2)
    potential = np.float32(12.0)
    energy = hv - 4.5
    params = {"delta": np.float32(17.0), "xi": np.float32(4.1), "xi0": np.float32(-3.4)}
    if configuration in (AxesConfiguration.Type1DA, AxesConfiguration.Type2DA):
        params.update(chi=np.float32(3.0), chi0=np.float32(-5.5))
    else:
        params["beta0"] = np.float32(-1.5)

    forward = erlab.analysis.kspace.get_kconv_forward(configuration)
    kx, ky = forward(alpha, beta, energy, **params)
    kz = erlab.analysis.kspace.kz_func(energy, potential, kx, ky)
    slit, other = (
        (kx, ky)
        if configuration in (AxesConfiguration.Type1, AxesConfiguration.Type1DA)
        else (ky, kx)
    )
    recovered = erlab.analysis.kspace.exact_cut_alpha(
        slit, beta, energy, alpha.values, configuration, **params
    )
    assert (recovered.chunks is not None) == lazy
    np.testing.assert_allclose(recovered, alpha, rtol=0, atol=1e-11)

    targets = erlab.analysis.kspace.exact_hv_cut_coords(
        slit.values,
        kz.values,
        beta,
        hv,
        energy,
        alpha.values,
        configuration,
        potential,
        **params,
    )
    for target, expected in zip(targets, (alpha, hv, other), strict=True):
        np.testing.assert_allclose(np.diag(target), expected, rtol=0, atol=1e-11)


@pytest.mark.parametrize("configuration", [3, 4])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("beta", [0.0, 3.0])
def test_deflector_cut_angular_boundaries(configuration, dtype, beta) -> None:
    alpha = xr.DataArray(np.array([-15.0, 0.0, 15.0], dtype=dtype), dims="alpha")
    forward = erlab.analysis.kspace.get_kconv_forward(configuration)
    slit = 0 if configuration == 3 else 1
    hv = np.array([50.0, 60.0, 70.0])
    # Test points closer to the edge than one float32 step on either side.
    for shift in (0.0, -1e-7, 1e-7):
        angles = alpha if shift == 0 else np.array([-15.0 - shift, 15.0 + shift])
        xy = forward(angles, beta, 55.5)
        s = np.asarray(xy[slit])
        z = erlab.analysis.kspace.kz_func(55.5, 10.0, *xy)
        single = erlab.analysis.kspace.exact_cut_alpha(
            s, beta, 55.5, alpha, configuration
        )
        fields = erlab.analysis.kspace.exact_hv_cut_coords(
            s, np.asarray(z), beta, hv, hv - 4.5, alpha, configuration, 10.0
        )
        if shift > 0:
            assert np.isnan(single).all()
            assert all(np.isnan(np.diag(field)).all() for field in fields)
        else:
            np.testing.assert_allclose(single, angles, rtol=0, atol=1e-11)
            np.testing.assert_allclose(np.diag(fields[0]), angles, rtol=0, atol=1e-11)
            np.testing.assert_allclose(np.diag(fields[1]), 60.0, rtol=0, atol=1e-11)


def test_normal_momentum_keeps_lazy_coordinates_and_drops_energy_units() -> None:
    energy = xr.DataArray(
        [50.0, 55.0],
        dims="hv",
        coords={"hv": ("hv", [55.0, 60.0], {"units": "eV"})},
        attrs={"units": "eV", "long_name": "kinetic energy"},
    ).chunk({"hv": 1})
    with xr.set_options(keep_attrs=True):
        kz = erlab.analysis.kspace.kz_func(energy, 10.0, 0.1, 0.2)
        kperp = erlab.analysis.kspace.kperp_from_kz(
            kz.assign_attrs(long_name="inside sample"), 10.0
        )
    for result in (kz, kperp):
        assert result.chunks == energy.chunks
        assert result.attrs == {}
        xr.testing.assert_identical(result.hv, energy.hv)
    assert energy.attrs["units"] == "eV"


@pytest.mark.parametrize("configuration", list(AxesConfiguration))
def test_hv_cut_domain_and_lazy_coordinates(configuration) -> None:
    hv = np.array([50.0, 54.0])
    kz = [-3.8, 0.1, 3.82, 9.0]
    beta = np.full_like(hv, 6.0)

    def convert(b, h, energy):
        return erlab.analysis.kspace.exact_hv_cut_coords(
            [-0.6], kz, b, h, energy, [-15.0, 15.0], configuration, 10.0
        )

    eager = convert(beta, hv, hv - 4.5)
    h = xr.DataArray(hv, dims="hv").chunk({"hv": 1})
    lazy = convert(xr.full_like(h, 6.0), h, h - 4.5)
    for a, b in zip(eager, lazy, strict=True):
        np.testing.assert_array_equal(np.isfinite(a), [[False, False, True, False]])
        xr.testing.assert_allclose(a, b.compute())


@pytest.mark.parametrize("configuration", [1, 3])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_hv_cut_recovers_scan_endpoints(configuration, dtype) -> None:
    hv = xr.DataArray(np.array([50.0, 63.0, 80.0], dtype=dtype), dims="hv")
    energy = hv - 4.5
    kx, ky = erlab.analysis.kspace.get_kconv_forward(configuration)(0.0, 0.0, energy)
    z = erlab.analysis.kspace.kz_func(energy, 10.0, kx, ky).values
    # Include points just outside the scan at the precision of the source.
    step = 1e-5 if dtype == np.float32 else 1e-10
    targets = np.r_[z[0] - step, z, z[-1] + step]
    for direction in (1, -1):
        fields = erlab.analysis.kspace.exact_hv_cut_coords(
            [0.0],
            targets,
            0.0,
            hv[::direction],
            energy[::direction],
            [-10.0, 10.0],
            configuration,
            10.0,
        )
        for field in fields:
            np.testing.assert_array_equal(
                np.isfinite(field), [[False, True, True, True, False]]
            )
        np.testing.assert_array_equal(fields[1].values[0, [1, 3]], [50.0, 80.0])


@pytest.mark.parametrize("scan", [[50.0, 60.0, 70.0], [50.0, 50.00001, 50.00002]])
def test_hv_cut_rounded_offset_is_independent_of_scan_direction(scan) -> None:
    hv = np.array(scan)
    energy = (hv - 4.7).astype(np.float32)
    z = erlab.analysis.kspace.kz_func(energy.astype(float), 10.0, 0.0, 0.0)

    def invert(h, e):
        return erlab.analysis.kspace.exact_hv_cut_coords(
            [0.0], z, 0.0, h, e, [-12.0, 12.0], 1, 10.0
        )[1]

    recovered = invert(hv, energy)
    xr.testing.assert_identical(recovered, invert(hv[::-1], energy[::-1]))
    assert np.all(np.diff(recovered.values[0]) > 0)
    np.testing.assert_allclose(recovered.values[0], hv, rtol=0, atol=1e-5)


@pytest.mark.parametrize("configuration", list(AxesConfiguration))
def test_cut_rejects_beta_varying_along_alpha(configuration) -> None:
    alpha = xr.DataArray([-10.0, 0.0, 10.0], dims="detector")
    beta = xr.DataArray([1.0, 2.0, 3.0], dims="detector")
    with pytest.raises(ValueError, match=r"beta.*alpha"):
        erlab.analysis.kspace.exact_cut_alpha(
            [0.1, 0.1, 0.1], beta, 45.0, alpha, configuration
        )
    hv = np.array([50.0, 60.0, 70.0, 80.0])
    with pytest.raises(ValueError, match=r"beta.*alpha"):
        erlab.analysis.kspace.exact_hv_cut_coords(
            [0.1], [4.0], beta, hv, hv - 4.5, alpha, configuration, 10.0
        )


@pytest.mark.parametrize("configuration", list(AxesConfiguration))
@pytest.mark.parametrize("target", [0.1, [-0.1, 0.0, 0.1]])
def test_cut_broadcasts_beta_independently_of_detector(configuration, target) -> None:
    beta = np.array([1.0, 2.0, 3.0])

    def invert(slit, b, n):
        return erlab.analysis.kspace.exact_cut_alpha(
            slit, b, 45.0, np.linspace(-15.0, 15.0, n), configuration, delta=12.0
        )

    expected = [invert(k, b, 3) for k, b in np.broadcast(target, beta)]
    for size in (3, 5):
        np.testing.assert_allclose(invert(target, beta, size), expected, atol=1e-12)


@pytest.mark.parametrize("configuration", [1, 3])
def test_cut_broadcast_preserves_target_labels(configuration) -> None:
    alpha = xr.DataArray([-10.0, 0.0, 10.0], dims="point")
    target = xr.DataArray([0.1, 0.2], dims="point", coords={"point": [10, 20]})

    def invert(beta):
        return erlab.analysis.kspace.exact_cut_alpha(
            target, beta, 45.0, alpha, configuration, delta=12.0
        )

    beta = np.array([2.0, 5.0])
    paired = invert(beta)
    batch = invert(beta[:, None])
    xr.testing.assert_identical(paired.point, target.point)
    xr.testing.assert_identical(batch.point, target.point)
    np.testing.assert_allclose(batch, [invert(b) for b in beta])
    np.testing.assert_allclose(paired, np.diag(batch))


@pytest.mark.parametrize("configuration", list(AxesConfiguration))
def test_cut_pairs_positional_beta_before_alignment(configuration):
    target = xr.DataArray([0.1, 0.2], dims="run", coords={"run": ["a", "b"]})
    energy = xr.DataArray([40.0, 60.0], dims="run", coords={"run": ["a", "b"]})
    beta = np.array([1.0, 7.0])

    def invert(slit, b, e):
        return erlab.analysis.kspace.exact_cut_alpha(
            slit, b, e, [-15.0, 0.0, 15.0], configuration, delta=25.0
        )

    expected = invert(target, xr.DataArray(beta, dims="run"), energy)
    xr.testing.assert_identical(invert(target, beta, energy[::-1]), expected)

    axis = "kx" if configuration in (1, 3) else "ky"
    slit = xr.DataArray([0.1], dims=axis, coords={axis: [0.1], "index": (axis, [1])})
    slit[axis].attrs["units"] = "Å⁻¹"
    xr.testing.assert_identical(
        invert(slit, beta, 45.0), invert(slit.isel({axis: [0, 0]}), beta, 45.0)
    )


@pytest.mark.parametrize("configuration", list(AxesConfiguration))
def test_cut_pairs_numpy_energy_with_source_runs(configuration):
    beta = xr.DataArray(
        [3.0, 5.0],
        dims="run",
        coords={
            "run": ("run", ["b", "a"], {"long_name": "Run"}),
            "temperature": ("run", [10, 20], {"units": "K"}),
        },
    )
    energy = np.array([30.0, 70.0])
    axis = "kx" if configuration in (1, 3) else "ky"
    target = xr.DataArray([0.12, 0.36, 0.2], dims=axis)
    target[axis] = target
    target[axis].attrs["units"] = "Å⁻¹"

    def invert(slit, b, e, delta=10.0):
        return erlab.analysis.kspace.exact_cut_alpha(
            slit, b, e, [-16.0, 0.0, 16.0], configuration, delta=delta, xi=1.5
        )

    labelled = xr.DataArray(energy, dims="run", coords=beta.coords)
    # Equal lengths must not silently pair kinetic energy with momentum.
    for slit in (target[:2], target):
        actual = invert(slit, beta, energy)
        xr.testing.assert_identical(actual.temperature, beta.temperature)
        xr.testing.assert_identical(actual[axis], slit[axis])
        for i in range(2):
            expected = invert(slit, beta[i].item(), energy[i])
            np.testing.assert_allclose(actual.isel(run=i), expected, atol=1e-12)

        # Singleton padding must not pair a run energy with a momentum column.
        grid = slit.expand_dims(run=beta.run[::-1])
        for query, values in ((grid, energy[None, :]), (grid.T, energy[:, None])):
            xr.testing.assert_identical(
                invert(query, beta, values), invert(query, beta, labelled)
            )

    # A singleton within the scan shape still broadcasts along that scan axis.
    settings = beta.expand_dims(scan=[1, 2]).transpose("run", "scan")
    xr.testing.assert_identical(
        invert(target, settings, energy[:, None]), invert(target, settings, labelled)
    )

    # Pair the values before reordering the source to match the target labels.
    paired = xr.DataArray([0.12, 0.36], dims="run", coords={"run": ["a", "b"]})
    xr.testing.assert_identical(
        invert(paired, beta.chunk(run=1), energy).compute(),
        invert(paired, beta, labelled),
    )

    # The first labelled setting supplies the run order and index attributes.
    xr.testing.assert_identical(
        invert(target, beta[::-1], energy, delta=xr.full_like(beta, 10.0)),
        invert(target, beta, energy),
    )

    # The detector response varies with alpha, so it cannot label a whole run.
    # The run temperature still applies when we remove the detector axis.
    repeated = beta.expand_dims(alpha=[-16.0, 0.0, 16.0]).assign_coords(
        response=(("alpha", "run"), np.arange(6).reshape(3, 2))
    )
    xr.testing.assert_identical(
        invert(target, repeated, energy), invert(target, beta, energy)
    )

    # A vector matching only the three queries still follows the target.
    per_target = np.array([30.0, 50.0, 70.0])
    xr.testing.assert_identical(
        invert(target, beta, per_target),
        invert(target, beta, xr.DataArray(per_target, dims=axis)),
    )


@pytest.mark.parametrize("configuration", list(AxesConfiguration))
@pytest.mark.parametrize("photon", [False, True])
def test_cut_pairs_unindexed_source_before_reordering_targets(configuration, photon):
    axis = "kx" if configuration in (1, 3) else "ky"
    beta = xr.DataArray([3.0, 5.0], dims="run", coords={"run": ["b", "a"]})
    target = xr.DataArray([0.2, 0.3], dims="run", coords=beta.coords).expand_dims(axis)
    hv = xr.DataArray([50.0, 60.0, 70.0], dims="hv")
    energy = xr.DataArray([30.0, 70.0], dims="run", coords=beta.coords)
    if photon:
        # The order of the queries must not change which run uses each inverse.
        energy = (
            hv
            - 4.5
            + xr.DataArray(
                [[0.0, 0.0, 0.0], [-1.0, -1.2, -1.0]],
                dims=("run", "hv"),
                coords=beta.coords,
            )
        )
    energy = energy.assign_coords(temperature=("run", [10.0, 20.0], {"units": "K"}))

    def invert(slit, b, e):
        ref = [-15.0, 0.0, 15.0]
        if photon:
            return erlab.analysis.kspace.exact_hv_cut_coords(
                slit, [4.0], b, hv, e, ref, configuration, 10.0, delta=10.0, xi=1.5
            )
        return (
            erlab.analysis.kspace.exact_cut_alpha(
                slit, b, e, ref, configuration, delta=10.0, xi=1.5
            ),
        )

    expected = invert(target, beta, energy)
    # The temperature index describes the same runs. Reordering the energy
    # must also reorder that index, even if the run index was removed.
    for source in (energy, energy.drop_indexes("run")):
        indexed = source.isel(run=[1, 0]).set_xindex("temperature")
        actual = invert(target, beta, indexed)
        for field, reference in zip(actual, expected, strict=True):
            assert "temperature" in field.xindexes
            xr.testing.assert_identical(field.drop_indexes("temperature"), reference)

    for source in (
        energy.drop_indexes("run"),
        energy.isel(run=[1, 0]).drop_indexes("run"),
        energy.drop_vars("run").chunk(run=1),
    ):
        actual = invert(target.isel(run=[1, 0]), beta, source)
        for field, reference in zip(actual, expected, strict=True):
            xr.testing.assert_identical(field.compute().sel(run=beta.run), reference)
            xr.testing.assert_identical(reference.temperature, energy.temperature)

    other = energy.assign_coords(run=["b", "c"]).drop_indexes("run")
    for source in (other, other.set_xindex("temperature")):
        with pytest.raises(ValueError, match="different labels"):
            invert(target, beta, source)

    # Reorder by the visible run labels even when all indexes were removed.
    reversed_target = target.isel(run=[1, 0]).drop_indexes("run")
    actual = invert(
        reversed_target, beta.drop_indexes("run"), energy.drop_indexes("run")
    )
    for field, reference in zip(actual, expected, strict=True):
        assert "run" not in field.xindexes
        xr.testing.assert_identical(
            field, reference.isel(run=[1, 0]).drop_indexes("run")
        )


@pytest.mark.parametrize("configuration", list(AxesConfiguration))
def test_cut_positional_energy_follows_first_setting_across_indexes(configuration):
    # Delta sets the measured order. Only beta connects temperatures to run labels.
    delta = xr.DataArray(
        [11.0, 12.0],
        dims="run",
        coords={"temperature": ("run", [20.0, 10.0], {"units": "K"})},
    ).set_xindex("temperature")
    beta = delta[::-1].copy(data=[2.0, 4.0]).assign_coords(run=["a", "b"])
    target = xr.DataArray([0.1, 0.2], dims="run", coords={"run": beta.run.variable})
    energy = delta.copy(data=[40.0, 60.0])

    def invert(slit, b, e, d, xi=0.0):
        return erlab.analysis.kspace.exact_cut_alpha(
            slit, b, e, [-15.0, 0.0, 15.0], configuration, delta=d, xi=xi
        )

    expected = invert(target, beta, energy, delta)
    for i in range(2):
        single = invert(
            target[i].item(), beta[i].item(), energy[1 - i].item(), delta[1 - i].item()
        )
        np.testing.assert_allclose(expected[i], single, atol=1e-12)
    for angle in (delta, delta.assign_coords(run=["b", "a"])):
        actual = invert(target, beta, energy.values, angle)
        xr.testing.assert_identical(actual, expected)
        xr.testing.assert_identical(actual.temperature, beta.temperature)
        assert "temperature" in actual.xindexes

    # An independent index also follows the measured order and moves with xi.
    xi = delta.copy(data=[1.0, 2.0])
    expected = invert(target, beta, energy, delta, xi)
    actual = invert(
        target, beta, energy.values, delta, xi.rename(temperature="setpoint")
    )
    xr.testing.assert_identical(actual.drop_vars("setpoint"), expected)
    xr.testing.assert_identical(actual.setpoint.variable, xi.temperature[::-1].variable)


def test_cut_aligns_on_shared_auxiliary_index():
    beta = xr.DataArray(
        [3.0, 5.0], dims="run", coords={"temperature": ("run", [10.0, 20.0])}
    ).set_xindex("temperature")
    target = beta.copy(data=[0.2, 0.3])
    energy = beta.copy(data=[30.0, 70.0])

    def invert(slit, angle, kinetic):
        return erlab.analysis.kspace.exact_cut_alpha(
            slit, angle, kinetic, [-15.0, 15.0], 1, delta=10.0
        )

    expected = invert(target, beta, energy)
    xr.testing.assert_identical(invert(target, beta, energy[::-1]), expected)
    xr.testing.assert_identical(
        invert(target[::-1], beta, energy.values), expected[::-1]
    )

    # Temperature identifies the runs even when only some inputs have run labels.
    runs = ["b", "a"]
    labelled = beta.assign_coords(run=runs)
    expected = expected.assign_coords(run=runs)
    xr.testing.assert_identical(invert(target[::-1], labelled, energy), expected[::-1])
    xr.testing.assert_identical(
        invert(target.assign_coords(run=runs), labelled, energy[::-1]), expected
    )
    # Only beta links the target run labels to the temperature index on energy.
    by_run = target.drop_vars("temperature").assign_coords(run=runs)
    xr.testing.assert_identical(invert(by_run, labelled, energy[::-1]), expected)
    xr.testing.assert_identical(
        invert(by_run[::-1], labelled.drop_vars("temperature"), energy), expected[::-1]
    )

    # The temperature index must not conceal conflicting run labels.
    conflict = energy.assign_coords(run=["a", "b"]).drop_indexes("run")
    with pytest.raises(ValueError, match="different labels"):
        invert(target, labelled, conflict)


@pytest.mark.parametrize("configuration", list(AxesConfiguration))
@pytest.mark.parametrize("scan", ["cut", "mixed", "photon"])
def test_cut_missing_orientation_is_local_to_run(configuration, scan):
    run_xi = xr.DataArray(
        [1.0, np.nan, 1.1], dims="run", coords={"run": ["a", "b", "c"]}
    )
    hv = xr.DataArray([50.0, 60.0, 70.0], dims="hv")
    target = xr.DataArray([0.1, 0.2], dims="kx" if configuration in (1, 3) else "ky")

    def invert(xi):
        ref = xr.DataArray([-15.0, 0.0, 15.0], dims="alpha")
        if scan == "photon":
            return erlab.analysis.kspace.exact_hv_cut_coords(
                target, [4.0], 3.0, hv, hv - 4.5, ref, configuration, 10.0, xi=xi
            )
        # In the mixed batch, only the run with missing xi has constant
        # kinetic energy across the detector.
        energy = 55.5 + 0.01 * ref * np.isfinite(xi) if scan == "mixed" else 55.5
        return (
            erlab.analysis.kspace.exact_cut_alpha(
                target, 3.0, energy, ref, configuration, xi=xi
            ),
        )

    for source in (run_xi, run_xi.chunk(run=1)):
        batch = tuple(field.compute() for field in invert(source))
        for field in batch:
            assert field.sel(run="b").isnull().all()
        for run in ("a", "c"):
            single = invert(run_xi.sel(run=run).item())
            for actual, expected in zip(batch, single, strict=True):
                assert expected.notnull().all()
                xr.testing.assert_allclose(actual.sel(run=run, drop=True), expected)


@pytest.mark.parametrize("configuration", [1, 3])
def test_cut_roundoff_respects_irregular_sample_spacing(configuration):
    # Unproject a measured point on an uneven detector. Then place two very
    # close samples around the recovered angle and keep their midpoint distinct.
    forward = erlab.analysis.kspace.get_kconv_forward(configuration)
    kx, _ = forward(1.0, 3.0, 55.5, delta=11.0)

    def recover(axis):
        return erlab.analysis.kspace.exact_cut_alpha(
            kx, 3.0, 55.5, axis, configuration, delta=11.0
        ).item()

    assert recover([15.0, 14.0, 13.0, 1.0, -15.0]) == 1.0
    center = recover([-15.0, 15.0])
    step = 4 * np.spacing(center)
    assert recover([-15.0, center - step, center + step, 15.0]) == center


@pytest.mark.parametrize("varying", [False, True])
def test_hv_cut_aligns_shared_kz_labels(varying):
    hv = xr.DataArray([50.0, 60.0, 70.0], dims="hv")
    beta = xr.DataArray([1.0, 7.0], dims="run", coords={"run": ["a", "b"]})
    if varying:
        beta = beta + 0.1 * (hv - 50.0)
    kz = xr.DataArray([4.1, 3.9], dims="run", coords={"run": ["a", "b"]})

    def invert(z):
        return erlab.analysis.kspace.exact_hv_cut_coords(
            [0.1], z, beta, hv, hv - 4.5, [-15.0, 0.0, 15.0], 1, 10.0, delta=12.0
        )

    for actual, expected in zip(invert(kz[::-1]), invert(kz), strict=True):
        assert actual.notnull().all()
        xr.testing.assert_identical(actual.sel(run=kz.run), expected)
    with pytest.raises(ValueError, match="run"):
        invert(kz.assign_coords(run=["a", "c"]))


@pytest.mark.parametrize("configuration", list(AxesConfiguration))
@pytest.mark.parametrize("photon", [False, True])
def test_cut_order_with_two_independent_settings(configuration, photon):
    slit = "kx" if configuration in (1, 3) else "ky"
    x = xr.DataArray([0.1, 0.2], dims=slit)
    beta = xr.DataArray([3.0, 4.0], dims="run", coords={"run": [2, 1]})
    delta = xr.DataArray([0.1, 0.2, 0.3], dims="temperature")
    energy = xr.DataArray([0.0, -0.2], dims="eV")
    hv = xr.DataArray([50.0, 60.0, 70.0], dims="hv")
    alpha = xr.DataArray([-15.0, 0.0, 15.0], dims="alpha")
    axis = hv if photon else alpha

    def invert(d):
        if photon:
            return erlab.analysis.kspace.exact_hv_cut_coords(
                x,
                [3.9, 4.1],
                beta,
                hv,
                hv - 4.5 + energy,
                alpha,
                configuration,
                10.0,
                delta=d,
            )
        return (
            erlab.analysis.kspace.exact_cut_alpha(
                x, beta, 45.0 + energy, alpha, configuration, delta=d
            ),
        )

    fixed = invert(delta)
    varying = invert(delta + 0.03 * axis)
    # Delta enters the projection first. Its labels determine the run order
    # even when beta uses a different order and the runs use different inverses.
    shifted = delta + (beta[::-1] == 4.0) * 0.03 * axis
    mixed = invert(shifted)
    for reference, sampled, batch in zip(fixed, varying, mixed, strict=True):
        assert reference.dims == sampled.dims == batch.dims
        assert batch.dims.index("temperature") < batch.dims.index("run")
        xr.testing.assert_identical(batch.run, shifted.run)
        xr.testing.assert_allclose(batch.sel(run=2), reference.sel(run=2))
        xr.testing.assert_allclose(batch.sel(run=1), sampled.sel(run=1))


@pytest.mark.parametrize("configuration", [1, 2])
@pytest.mark.parametrize("per_run", [False, True])
def test_slit_cut_reads_lazy_angles_once(configuration, per_run):
    reads = 0
    settings = xr.DataArray(
        [[2.0, 55.5], [4.0, 45.5]], dims=("run", "field"), coords={"run": ["a", "b"]}
    )
    if not per_run:
        settings = settings.isel(run=0)
    target = xr.DataArray([0.1, 0.2], dims="kx" if configuration == 1 else "ky")

    @dask.delayed
    def read():
        nonlocal reads
        reads += 1
        return settings.values

    def invert(values):
        # Each row supplies beta and kinetic energy for one run.
        return erlab.analysis.kspace.exact_cut_alpha(
            target,
            values[..., 0],
            values[..., 1],
            [-15.0, 15.0],
            configuration,
            delta=5.0,
        )

    lazy = settings.copy(
        data=dask.array.from_delayed(read(), settings.shape, dtype=float)
    )
    actual = invert(lazy)
    assert actual.chunks is not None
    assert reads == 0
    xr.testing.assert_identical(actual.compute(), invert(settings))
    assert reads == 1


@pytest.mark.parametrize("delayed", ["beta", "slit", "hv", "shared", "run"])
def test_hv_cut_reads_shared_coordinates_once(delayed):
    reads = 0

    @dask.delayed
    def load(values):
        nonlocal reads
        reads += 1
        return values

    def lazy(coord):
        return coord.copy(
            data=dask.array.from_delayed(
                load(coord.values), shape=coord.shape, dtype=float
            )
        )

    hv = xr.DataArray([50.0, 60.0, 70.0], dims="hv")
    energy = hv - 4.5
    beta = xr.DataArray([[3.0, 3.0, 3.0], [3.0, 3.0, 4.0]], dims=("run", "hv"))
    slit = xr.DataArray([0.0, 0.1], dims="kx")
    if delayed == "slit":
        slit = lazy(slit * hv / 60)
        beta = 3.0
    elif delayed == "run":
        # Each scan has its own fixed beta and binding energy.
        beta = lazy(xr.DataArray([3.0, 4.0], dims="run"))
        energy = energy + xr.DataArray([0.0, -0.2], dims="run")
    elif delayed == "beta":
        beta = lazy(beta)
    else:
        hv = lazy(hv)
        if delayed == "shared":
            energy = hv - 4.5
    fields = erlab.analysis.kspace.exact_hv_cut_coords(
        slit, [4.0], beta, hv, energy, [-15.0, 15.0], 1, 10.0
    )
    assert all(field.chunks is not None for field in fields)
    assert all(field.notnull().all() for field in dask.compute(*fields))
    assert reads == 1


@pytest.mark.parametrize("configuration", [1, 3])
def test_hv_cut_per_run_target_stays_lazy(configuration):
    reads = 0
    slit = xr.DataArray(
        [[0.1, 0.2], [0.11, 0.21]], dims=("run", "kx"), coords={"run": ["a", "b"]}
    )

    @dask.delayed
    def load():
        nonlocal reads
        reads += 1
        return slit.values

    hv = xr.DataArray([55.0, 60.0, 65.0], dims="hv")
    energy = hv - 4.5 + xr.DataArray([0.0, -0.2], dims="run")

    def invert(target):
        return erlab.analysis.kspace.exact_hv_cut_coords(
            target, [4.0, 4.1], 3.0, hv, energy, [-15.0, 15.0], configuration, 10.0
        )

    lazy = slit.copy(data=dask.array.from_delayed(load(), slit.shape, dtype=float))
    fields = invert(lazy)
    assert reads == 0
    actual = dask.compute(*fields)
    assert reads == 1
    for field, expected in zip(actual, invert(slit), strict=True):
        xr.testing.assert_identical(field, expected)


@pytest.mark.parametrize("configuration", [1, 3])
@pytest.mark.parametrize("lazy", [False, True])
def test_cut_preserves_axis_order_when_azimuth_varies_with_alpha(configuration, lazy):
    slit = xr.DataArray([0.2, 0.3, 0.4, 0.5], dims="kx")
    energy = xr.DataArray([41.0, 42.0], dims="eV")
    delta = xr.DataArray([[0.0, 0.0, 0.0], [0.0, 1.0, 2.0]], dims=("run", "alpha"))
    if lazy:
        delta = delta.chunk(run=1)

    def invert(x, d):
        return erlab.analysis.kspace.exact_cut_alpha(
            x, 3.0, energy, [-15.0, 0.0, 15.0], configuration, delta=d
        )

    batch = invert(slit, delta)
    assert batch.dims == (
        ("kx", "eV", "run") if configuration == 1 else ("eV", "run", "kx")
    )
    np.testing.assert_allclose(invert(slit.values, delta), batch)
    for i in range(2):
        xr.testing.assert_allclose(batch.isel(run=i), invert(slit, delta[i]))


@pytest.mark.parametrize("configuration", [1, 3])
@pytest.mark.parametrize("lazy", [False, True])
def test_hv_cut_kinetic_energy_changes_are_local_to_each_frame(configuration, lazy):
    hv = xr.DataArray([50.0, 60.0, 70.0], dims="hv")
    beta = xr.DataArray([3.0, 3.5, 4.0], dims="hv")
    alpha = xr.DataArray(np.linspace(-15.0, 15.0, 61), dims="alpha")
    forward = erlab.analysis.kspace.get_kconv_forward(configuration)
    xy = forward(5.1, 3.0, 45.5, delta=15.0)
    z = erlab.analysis.kspace.kz_func(45.5, 10.0, *xy)

    def invert(energy):
        if lazy:
            energy = energy.chunk(hv=1)
        return erlab.analysis.kspace.exact_hv_cut_coords(
            [xy[0]], [z, 3.91], beta, hv, energy, alpha, configuration, 10.0, delta=15.0
        )

    # Both targets are in the first interval. Only the last frame changes.
    expected = invert(hv - 4.5)
    actual = invert(hv - 4.5 + (hv == 70.0) * 0.005 * alpha)
    for observed, reference in zip(actual, expected, strict=True):
        assert reference.notnull().all()
        xr.testing.assert_allclose(observed, reference)


@pytest.mark.parametrize("varying", [False, True])
def test_kz_target_can_reuse_detector_dimension(varying):
    alpha = xr.DataArray(
        np.linspace(-15, 15, 11), dims="point", coords={"point": np.arange(11)}
    )
    kz = xr.DataArray([3.9, 4.1], dims="point", coords={"point": [100, 101]})
    hv = xr.DataArray([50.0, 61.0, 72.0], dims="hv")
    beta = 0.05 * hv if varying else 3.0

    def invert(z):
        return erlab.analysis.kspace.exact_hv_cut_coords(
            [0.1, 0.2], z, beta, hv, hv - 4.5, alpha, 3, 10.0
        )

    for actual, expected in zip(invert(kz), invert(kz.rename(point="kz")), strict=True):
        xr.testing.assert_identical(actual, expected.rename(kz="point"))


def test_hv_cut_requires_labelled_orientation():
    hv = xr.DataArray([50.0, 61.0, 72.0], dims="hv")
    xi = xr.DataArray([1.0, 2.0, -3.0], dims="hv")
    xy = erlab.analysis.kspace.get_kconv_forward(3)(3.0, 1.5, 56.5, xi=2.0)
    z = erlab.analysis.kspace.kz_func(56.5, 10.0, *xy)

    def invert(tilt):
        return erlab.analysis.kspace.exact_hv_cut_coords(
            [xy[0]], [z], 1.5, hv, hv - 4.5, [-10.0, 10.0], 3, 10.0, xi=tilt
        )

    alpha, photon, _ = invert(xi)
    assert alpha.item() == pytest.approx(3.0)
    assert photon.item() == pytest.approx(61.0)
    with pytest.raises(ValueError, match="xi"):
        invert(xi.values)


@pytest.mark.parametrize("configuration", list(AxesConfiguration))
def test_cut_inverse_uses_corrected_angles(configuration):
    # The same physical orientation can be recorded with different angle zeros.
    # Use an off-grid point to distinguish the two inverses.
    module = erlab.analysis.kspace
    alpha = xr.DataArray([-15.0, 0.0, 15.0], dims="alpha")
    hv = xr.DataArray([50.0, 60.0, 70.0], dims="hv")
    hv["hv"] = hv
    # Subtracting the offsets from 2.1, 3.1 and 4.1 leaves a rounding error.
    xi = 2.1
    xy = module.get_kconv_forward(configuration)(5.0, 3.0, 50.5, xi=xi, delta=8.0)
    axis = "kx" if configuration in (1, 3) else "ky"
    slit = xr.DataArray([xy[0 if axis == "kx" else 1]], dims=axis)
    slit[axis] = slit
    slit[axis].attrs["units"] = "Å⁻¹"
    z = module.kz_func(50.5, 10.0, *xy)

    shift = 1.0 + alpha / 15.0
    angle = module.exact_cut_alpha(
        slit, 3.0, 50.5, alpha, configuration, xi=xi + shift, xi0=shift, delta=8.0
    )
    np.testing.assert_allclose(angle, 5.0, rtol=0, atol=1e-12)

    def invert(beta=3.0, **params):
        return module.exact_hv_cut_coords(
            slit,
            [z],
            beta,
            hv,
            hv - 4.5,
            alpha,
            configuration,
            10.0,
            delta=8.0,
            **params,
        )

    reference = invert(xi=xi)
    np.testing.assert_allclose(reference[1], 55.0, rtol=0, atol=1e-12)
    shift = ((hv - 50.0) / 10.0).chunk(hv=1)
    # Match labels before subtracting the offset.
    shifted_xi = invert(xi=xi + shift, xi0=shift[::-1])
    if configuration in (1, 2):
        other_rotation = invert(xi=xi, beta=3.0 + shift, beta0=shift[::-1])
    else:
        other_rotation = invert(xi=xi, chi=shift, chi0=shift[::-1])
    for result in (shifted_xi, other_rotation):
        for actual, expected in zip(result, reference, strict=True):
            xr.testing.assert_identical(actual.compute(), expected)
            xr.testing.assert_identical(actual[axis], slit[axis])


def test_hv_cut_resolves_small_changes_in_corrected_tilt():
    hv = xr.DataArray([50.0, 60.0], dims="hv")
    shift = xr.DataArray([1.0, 2.0], dims="hv")
    tilt = xr.DataArray([2.1, 2.1 + 1e-8], dims="hv")
    # At zero in-plane momentum the emission angle equals the corrected tilt.
    # A midpoint on the sampled kz curve lies halfway between the two frames.
    kz = erlab.analysis.kspace.kz_func(hv - 4.5, 10.0, 0.0, 0.0)
    angle, photon, _ = erlab.analysis.kspace.exact_hv_cut_coords(
        0.0,
        [kz.mean().item()],
        0.0,
        hv,
        hv - 4.5,
        [-15.0, 15.0],
        1,
        10.0,
        xi=tilt + shift,
        xi0=shift,
    )
    np.testing.assert_allclose(photon, 55.0, rtol=0, atol=1e-12)
    np.testing.assert_allclose(angle, tilt.mean(), rtol=0, atol=1e-12)


@pytest.mark.parametrize("varying", [False, True])
def test_hv_cut_broadcast_grid_solves_together(monkeypatch, varying):
    hv = xr.DataArray([50.0, 60.0, 70.0], dims="hv")
    slit = xr.DataArray(np.linspace(-0.4, 0.4, 8), dims="kx")
    energy = hv - 4.5 + xr.DataArray([-0.2, -0.1, 0.0], dims="eV")
    beta = 0.05 * hv if varying else xr.full_like(hv, 3.0)
    module = erlab.analysis.kspace

    def invert(s, b):
        return module.exact_hv_cut_coords(
            s, [3.9, 4.1], b, hv, energy, [-15.0, 0.0, 15.0], 3, 10.0
        )

    expected = invert(slit, beta)
    # Count numerical calls instead of relying on machine-specific timings.
    kernel = "deflector_cut" if varying else "hv_cut"
    original = getattr(module._kspace_inverse, kernel)
    calls = 0

    def counted(*args, **kwargs):
        nonlocal calls
        calls += 1
        if not varying:
            # Broadcasting the same targets over binding energies must not
            # repeat the angular solve for each energy.
            assert np.broadcast(*args[:2]).size == slit.size * 2
        return original(*args, **kwargs)

    monkeypatch.setattr(module._kspace_inverse, kernel, counted)
    repeated = beta.broadcast_like(energy)
    settings = [repeated]
    targets = slit.broadcast_like(hv if varying else energy)
    if not varying:
        settings.append(repeated.chunk(eV=1))
    for setting in settings:
        calls = 0
        actual = dask.compute(*invert(targets, setting))
        assert calls == 1
        for value, reference in zip(actual, expected, strict=True):
            xr.testing.assert_identical(value, reference)


@pytest.mark.parametrize("lazy", [False, True])
def test_hv_cut_groups_interleaved_settings(lazy):
    # The choice of inverse varies across both dimensions. No complete
    # row or column uses just one inverse.
    module = erlab.analysis.kspace
    hv = xr.DataArray([50.0, 60.0, 70.0], dims="hv")
    mask = xr.DataArray(
        [[0, 1, 1], [1, 0, 1], [1, 0, 0], [0, 1, 0]],
        dims=("run", "eV"),
        coords={"run": ["c", "a", "d", "b"], "eV": [-0.2, -0.1, 0.0]},
    )
    beta = 3.0 + mask.eV + mask * (hv - 50.0) * 0.05
    beta = beta.assign_coords(
        setting=(mask.dims, np.arange(12).reshape(mask.shape), {"units": "deg"})
    )
    if lazy:
        beta = beta.chunk(run=3, eV=2)
    slit = xr.DataArray([-0.1, 0.2], dims="kx", coords={"kx": [-0.1, 0.2]})

    def invert(b, energy):
        return module.exact_hv_cut_coords(
            slit,
            [3.9, 4.1],
            b,
            hv,
            hv - 4.5 + energy,
            [-15.0, 15.0],
            3,
            10.0,
        )

    with (
        patch.object(module, "_fixed_hv_cut", wraps=module._fixed_hv_cut) as fixed,
        patch.object(
            module, "_sampled_hv_cut", wraps=module._sampled_hv_cut
        ) as sampled,
    ):
        actual = invert(beta, mask.eV)
        assert fixed.call_count == sampled.call_count == 1

    for field in actual:
        assert field.dims == ("kx", "kz", "eV", "run")
        xr.testing.assert_identical(field.setting, beta.setting.transpose("eV", "run"))
        if lazy:
            for dim in mask.dims:
                assert field.chunksizes[dim] == beta.chunksizes[dim]
    actual = dask.compute(*actual)
    for i, j in np.ndindex(mask.shape):
        index = {"run": i, "eV": j}
        expected = invert(beta.isel(index, drop=True).compute(), mask.eV.values[j])
        for full, single in zip(actual, expected, strict=True):
            xr.testing.assert_allclose(full.isel(index, drop=True), single)


def test_hv_cut_groups_moving_slit_columns():
    module = erlab.analysis.kspace
    hv = xr.DataArray([50.0, 60.0, 70.0], dims="hv")
    angles = xr.DataArray([-3.0, 0.0, 5.0, 0.0, 2.0], dims="kx")
    slit = module.get_kconv_forward(1)(angles, 3.0, hv - 4.5)[0]

    def invert(s):
        return module.exact_hv_cut_coords(
            s, [3.96], 3.0, hv, hv - 4.5, [-15.0, 15.0], 1, 10.0
        )

    expected = [invert(slit.isel(kx=[i])) for i in range(angles.size)]
    with patch.object(
        module, "_sampled_hv_cut", wraps=module._sampled_hv_cut
    ) as sampled:
        actual = invert(slit)
        assert sampled.call_count == 1
    for full, pieces in zip(actual, zip(*expected, strict=True), strict=True):
        xr.testing.assert_allclose(full, xr.concat(pieces, dim="kx"))


@pytest.mark.parametrize("configuration", [1, 3])
@pytest.mark.parametrize("lazy", [False, True])
def test_cut_selects_inverse_independently_for_each_run(configuration, lazy):
    energy = xr.DataArray(
        [[45.0, 45.0, 45.0], [40.0, 40.5, 41.0]], dims=("run", "alpha")
    )
    hv = xr.DataArray([50.0, 60.0, 70.0], dims="hv")
    target = xr.DataArray([[0.4, 0.4, 0.4], [0.1, 0.2, 0.3]], dims=("run", "hv"))
    if lazy:
        energy = energy.chunk(run=1)
        target = target.chunk(run=1)

    def cut(e):
        return erlab.analysis.kspace.exact_cut_alpha(
            xr.DataArray([0.4], dims="kx"),
            3.0,
            e,
            [-15.0, 0.0, 15.0],
            configuration,
            delta=8.0,
        )

    def scan(t):
        return erlab.analysis.kspace.exact_hv_cut_coords(
            t.expand_dims("kx"),
            [3.9, 4.1],
            3.0,
            hv,
            hv - 4.5,
            [-15.0, 0.0, 15.0],
            configuration,
            10.0,
            delta=8.0,
        )

    batch = cut(energy), *scan(target)
    for run in range(2):
        single = cut(energy[run]), *scan(target[run])
        for actual, expected in zip(batch, single, strict=True):
            assert expected.notnull().all()
            xr.testing.assert_allclose(actual.isel(run=run), expected)


@pytest.mark.parametrize("lazy", [False, True])
def test_hv_cut_mixed_energy_offsets_with_reused_axis(lazy):
    hv = xr.DataArray([50.0, 60.0, 70.0], dims="step", coords={"step": [1, 2, 3]})
    kz = xr.DataArray([3.9, 4.1], dims="step", coords={"step": [10, 11]})
    energy = (
        hv
        - 4.5
        + xr.DataArray(
            [[0.0, 0.0, 0.0], [0.0, 0.1, 0.0]],
            dims=("run", "step"),
            coords={"run": ["fixed", "varying"]},
        )
    )
    if lazy:
        energy = energy.chunk(run=1)

    def invert(e):
        return erlab.analysis.kspace.exact_hv_cut_coords(
            [0.4], kz, 3.0, hv, e, [-15.0, 15.0], 3, 10.0
        )

    batch = invert(energy)
    for run in energy.run.values:
        single = invert(energy.sel(run=run, drop=True))
        for actual, expected in zip(batch, single, strict=True):
            assert expected.notnull().all()
            xr.testing.assert_identical(actual.step, kz.step)
            xr.testing.assert_allclose(actual.sel(run=run, drop=True), expected)


@pytest.mark.parametrize("configuration", [1, 3])
def test_cut_distinguishes_detector_and_photon_energy_axes(configuration) -> None:
    alpha = xr.DataArray([-10.0, 0.0, 10.0], dims="alpha")
    hv = xr.DataArray([50.0, 60.0, 70.0], dims="photon")
    beta = xr.DataArray([1.0, 2.0, 3.0], dims="photon")

    def invert(b):
        return erlab.analysis.kspace.exact_hv_cut_coords(
            [0.1], [4.0], b, hv, hv - 4.5, alpha, configuration, 10.0
        )

    for equivalent in (beta.values, beta.broadcast_like(alpha)):
        for actual, expected in zip(invert(equivalent), invert(beta), strict=True):
            assert actual.dims == ("kx", "kz")
            assert np.isfinite(actual).all()
            xr.testing.assert_identical(actual, expected)

    with pytest.raises(ValueError, match="photon"):
        invert(beta.values[:-1])


@pytest.mark.parametrize("configuration", [1, 3])
@pytest.mark.parametrize("varying_coord", ["kinetic_energy", "xi"])
def test_hv_cut_repeated_inner_potential_with_varying_energy_or_tilt(
    configuration, varying_coord
):
    alpha = xr.DataArray([-15.0, 0.0, 15.0], dims="alpha")
    hv = xr.DataArray([50.0, 60.0, 70.0], dims="hv")
    offsets = xr.DataArray([0.0, 0.01, 0.0, 0.02], dims="run") * alpha

    def invert(offset, potential):
        return erlab.analysis.kspace.exact_hv_cut_coords(
            [0.1, 0.2],
            [3.9],
            3.0 + 0.02 * hv,
            hv,
            hv - 4.5 + (offset if varying_coord == "kinetic_energy" else 0.0),
            alpha,
            configuration,
            potential,
            xi=offset if varying_coord == "xi" else 0.0,
        )

    batch = invert(offsets, xr.full_like(alpha, 10.0))
    for run, offset in enumerate(offsets):
        single = invert(offset, 10.0)
        for actual, expected in zip(batch, single, strict=True):
            assert actual.dims == ("kx", "kz", "run")
            assert expected.notnull().all()
            xr.testing.assert_allclose(actual.isel(run=run), expected)


@pytest.mark.parametrize("configuration", list(AxesConfiguration))
def test_hv_cut_slit_momentum_on_source_frames(configuration) -> None:
    hv = xr.DataArray([50.0, 60.0, 70.0], dims="photon")
    energy = hv - 4.5
    slit = "kx" if configuration in (1, 3) else "ky"
    forward = erlab.analysis.kspace.get_kconv_forward(configuration)
    xy = forward(xr.DataArray([5.0], dims=slit), 3.0, energy)
    slit_values, other = xy if slit == "kx" else xy[::-1]
    z = erlab.analysis.kspace.kz_func(energy, 10.0, *xy)
    fields = erlab.analysis.kspace.exact_hv_cut_coords(
        slit_values,
        z.values.ravel(),
        3.0,
        hv,
        energy,
        [-15.0, 0.0, 5.0, 15.0],
        configuration,
        10.0,
    )
    for field, expected in zip(fields, (5.0, hv, other.values.ravel()), strict=True):
        assert field.dims == (slit, "kz")
        np.testing.assert_allclose(field[0], expected, rtol=0, atol=1e-11)


@pytest.mark.parametrize("configuration", list(AxesConfiguration))
@pytest.mark.parametrize("target", [0.1, [0.1, 0.2]])
def test_cut_singleton_parameters(configuration, target) -> None:
    def invert(energy, **params):
        return erlab.analysis.kspace.exact_cut_alpha(
            target, 3.0, energy, [-15.0, 0.0, 15.0], configuration, **params
        )

    params = {
        "delta": 7.0,
        "xi": 2.0,
        "xi0": 0.1,
        "chi": 3.0,
        "chi0": 1.0,
        "beta0": 0.3,
    }
    expected = invert(45.0, **params)
    np.testing.assert_array_equal(invert(np.array([45.0]), **params), expected)
    np.testing.assert_array_equal(
        invert(45.0, **{key: np.array([value]) for key, value in params.items()}),
        expected,
    )
    labelled = invert(xr.DataArray([45.0], dims="energy"), **params)
    assert labelled.ndim == expected.ndim + 1
    np.testing.assert_array_equal(labelled.squeeze(), expected)


@pytest.mark.parametrize("configuration", [3, 4])
def test_da_cut_slit_dimension_is_last(configuration) -> None:
    slit = "kx" if configuration == 3 else "ky"
    target = xr.DataArray(np.linspace(-0.3, 0.3, 6).reshape(2, 3), dims=(slit, "delay"))

    def invert(s, delta):
        return erlab.analysis.kspace.exact_cut_alpha(
            s, 3.0, 45.0, [-15.0, 15.0], configuration, delta=delta
        )

    expected = invert(target, xr.DataArray(np.zeros(3), dims="delay"))
    assert expected.dims == ("delay", slit)
    xr.testing.assert_identical(invert(target, 0.0), expected)
    lazy = invert(target.chunk({slit: 1}), 0.0)
    assert lazy.chunksizes[slit] == (1, 1)
    xr.testing.assert_identical(lazy.compute(), expected)


@pytest.mark.parametrize("configuration", [1, 3])
def test_cut_preserves_scalar_source_coordinates(configuration) -> None:
    alpha = xr.DataArray(
        [-15.0, 0.0, 15.0],
        dims="alpha",
        coords={"temperature": 17.0, "pixel": ("alpha", [1, 2, 3])},
    )
    beta = xr.DataArray(3.0, coords={"beta": 3.0})
    hv = xr.DataArray([50.0, 60.0, 70.0], dims="hv", coords={"sample": "Au"})
    potential = xr.DataArray(10.0, coords={"material": "gold"})
    delta = xr.DataArray(0.0, coords={"azimuth": 0.0})
    slit = xr.DataArray([0.1, 0.2], dims="kx", coords={"kx": [0.1, 0.2]})
    cut = erlab.analysis.kspace.exact_cut_alpha(slit, beta, 45.0, alpha, configuration)
    fields = erlab.analysis.kspace.exact_hv_cut_coords(
        slit,
        [4.0, 4.1],
        beta,
        hv,
        hv.values - 4.5,
        alpha,
        configuration,
        potential,
        delta=delta,
    )
    for field in (cut, *fields):
        xr.testing.assert_identical(field.kx.variable, slit.kx.variable)
        assert field.temperature.item() == 17.0
        assert field.beta.item() == 3.0
        assert "pixel" not in field.coords
    for field in fields:
        assert field["sample"].item() == "Au"
        assert field.material.item() == "gold"
        assert field.azimuth.item() == 0.0

    conflict = erlab.analysis.kspace.exact_cut_alpha(
        slit.assign_coords(temperature=18.0), beta, 45.0, alpha, configuration
    )
    # Keep the same treatment of conflicting coordinates as the original inverses.
    if configuration == 1:
        assert conflict.temperature.item() == 18.0
    else:
        assert "temperature" not in conflict.coords


@pytest.mark.parametrize("configuration", list(AxesConfiguration))
@pytest.mark.parametrize("keep_attrs", ["default", False])
def test_cut_result_metadata(configuration, keep_attrs) -> None:
    axis = "kx" if configuration in (1, 3) else "ky"
    slit = xr.DataArray(
        [0.1, 0.2],
        dims=axis,
        name=axis,
        attrs={"units": "Å⁻¹", "long_name": "slit momentum"},
        coords={
            axis: (axis, [0.1, 0.2], {"units": "Å⁻¹"}),
            "alpha": 12.0,
            "detector": 12.0,
            "hv": 90.0,
            "photon": 90.0,
        },
    )
    alpha = xr.DataArray([-15.0, 0.0, 15.0], dims="detector")
    hv = xr.DataArray([50.0, 60.0, 70.0], dims="photon")
    kz = xr.DataArray(
        [4.0, 4.1], dims="kz", coords={"kz": ("kz", [4.0, 4.1], {"units": "Å⁻¹"})}
    )
    with xr.set_options(keep_attrs=keep_attrs):
        cut = erlab.analysis.kspace.exact_cut_alpha(
            slit, 3.0, 45.0, alpha, configuration
        )
        fields = erlab.analysis.kspace.exact_hv_cut_coords(
            slit, kz, 3.0, hv, hv - 4.5, alpha, configuration, 10.0
        )
    for field in (cut, *fields):
        assert field.name is None
        assert field.attrs == {}
        xr.testing.assert_identical(field[axis].variable, slit[axis].variable)
        assert {"alpha", "detector"}.isdisjoint(field.coords)
    for field in fields:
        xr.testing.assert_identical(field.kz.variable, kz.kz.variable)
        assert {"hv", "photon"}.isdisjoint(field.coords)
    assert slit.name == axis
    assert slit.attrs["units"] == "Å⁻¹"


@pytest.mark.parametrize("configuration", [1, 3])
def test_cut_ignores_scalar_labels_on_target_dimensions(configuration) -> None:
    # A detector coordinate reused from a different cut can carry scalar momenta.
    alpha = xr.DataArray(
        [-15.0, 0.0, 15.0], dims="alpha", coords={"kx": 0.9, "kz": 4.2}
    )
    slit = xr.DataArray([0.1, 0.2], dims="kx")
    hv = np.array([50.0, 60.0, 70.0])
    cut = erlab.analysis.kspace.exact_cut_alpha(slit, 3.0, 45.0, alpha, configuration)
    fields = erlab.analysis.kspace.exact_hv_cut_coords(
        slit, [4.0], 3.0, hv, hv - 4.5, alpha, configuration, 10.0
    )
    assert "kx" not in cut.coords
    for field in fields:
        assert {"kx", "kz"}.isdisjoint(field.coords)


@pytest.mark.parametrize("configuration", [1, 3])
@pytest.mark.parametrize("varying", [False, True])
def test_inverse_target_can_reuse_source_dimension_name(configuration, varying) -> None:
    alpha = xr.DataArray(
        [-15.0, 0.0, 15.0],
        dims="point",
        coords={"point": [1, 2, 3], "pixel": ("point", [4, 5, 6])},
    )
    target = xr.DataArray([0.1, 0.2], dims="point", coords={"point": [10, 20]})
    cut = erlab.analysis.kspace.exact_cut_alpha(target, 3.0, 45.0, alpha, configuration)
    xr.testing.assert_identical(cut.point, target.point)
    assert "pixel" not in cut.coords

    hv = xr.DataArray(
        [50.0, 60.0, 70.0],
        dims="step",
        coords={"step": [1, 2, 3], "flux": ("step", [2.1, 1.8, 2.0])},
    )
    kz = xr.DataArray([4.0, 4.1], dims="step", coords={"step": [10, 20]})
    beta = 3.0 + 0.05 * (hv - 50.0) if varying else 3.0
    fields = erlab.analysis.kspace.exact_hv_cut_coords(
        [0.1], kz, beta, hv, hv - 4.5, alpha, configuration, 10.0
    )
    for field in fields:
        xr.testing.assert_identical(field.step, kz.step)
        assert "flux" not in field.coords


@pytest.mark.parametrize("dtype", [np.float16, np.dtype("f8").newbyteorder("S")])
def test_varying_hv_cut_promotes_target_values(dtype) -> None:
    hv = xr.DataArray([50.0, 60.0, 70.0], dims="hv")
    kz = xr.DataArray(np.array([4.0, 4.125], dtype=dtype), dims="kz")

    def invert(target):
        return erlab.analysis.kspace.exact_hv_cut_coords(
            [0.1], target, hv * 0.05, hv, hv - 4.5, [-15.0, 15.0], 1, 10.0
        )

    for actual, expected in zip(invert(kz), invert(kz.astype(float)), strict=True):
        assert expected.notnull().all()
        xr.testing.assert_identical(actual, expected)


@pytest.mark.parametrize("configuration", list(AxesConfiguration))
@pytest.mark.parametrize("varying", [False, True])
def test_hv_cut_preserves_independent_scan_coordinates(configuration, varying) -> None:
    hv = xr.DataArray([50.0, 60.0, 70.0], dims="hv")
    beta = xr.DataArray(
        [3.0, 3.0],
        dims="run",
        coords={"run": [1, 2], "temperature": ("run", [20.0, 100.0], {"units": "K"})},
    )
    if varying:
        beta = beta + (hv - 50.0) * 0.05
    axis = "kx" if configuration in (1, 3) else "ky"
    shifts = xr.DataArray([0.01, 0.02, 0.03], dims="scan", coords={"scan": [3, 1, 2]})
    target = (xr.DataArray([0.1, 0.2], dims=axis) + shifts).chunk({axis: 1})
    tasks = []
    with (
        xr.set_options(keep_attrs=False),
        dask.callbacks.Callback(pretask=lambda key, *args: tasks.append(key)),
    ):
        fields = erlab.analysis.kspace.exact_hv_cut_coords(
            target, [4.0], beta, hv, hv - 4.5, [-15.0, 15.0], configuration, 10.0
        )
    assert not tasks
    # The original normal projection broadcasts kx before ky.
    extra = ("scan", "run") if axis == "kx" else ("run", "scan")
    for field in fields:
        assert field.dims == (axis, "kz", *extra)
        assert field.chunks is not None
        assert field.name is None
        xr.testing.assert_identical(field.scan, shifts.scan)
        xr.testing.assert_identical(field.temperature, beta.temperature)
        assert field.compute().notnull().all()


@pytest.mark.parametrize("configuration", list(AxesConfiguration))
def test_cut_singleton_beta(configuration) -> None:
    def invert(beta):
        return erlab.analysis.kspace.exact_cut_alpha(
            0.1, beta, 45.0, [-12.0, 12.0], configuration
        )

    np.testing.assert_array_equal(invert(np.array([3.0])), invert(3.0), strict=True)


@pytest.mark.parametrize("configuration", list(AxesConfiguration))
@pytest.mark.parametrize(
    ("beta", "potential"), [(np.array([3.0]), 10.0), (3.0, xr.DataArray(10.0))]
)
def test_hv_cut_scalar_inputs(configuration, beta, potential) -> None:
    hv = xr.DataArray([50.0, 60.0, 70.0], dims="hv")

    def invert(b, v):
        return erlab.analysis.kspace.exact_hv_cut_coords(
            [0.0, 0.1], [4.0, 4.1], b, hv, hv - 4.5, [-12.0, 12.0], configuration, v
        )

    for actual, expected in zip(
        invert(beta, potential), invert(3.0, 10.0), strict=True
    ):
        xr.testing.assert_identical(actual, expected)


def test_hv_cut_interpolates_when_hv_minus_kinetic_energy_varies() -> None:
    # The offset changes from 5.0 to 4.7 eV across the photon energy scan.
    h = np.array([80.0, 68.0, 65.0, 55.0])
    energy = np.array([75.0, 63.1, 60.2, 50.3])
    z = erlab.analysis.kspace.kz_func(energy, 10.0, 0.0, 0.0)
    target = np.array([z[0], z[3], (z[2] + z[1]) / 2, z[0], z[2]])
    a, photon, other = erlab.analysis.kspace.exact_hv_cut_coords(
        0.0, target, 0.0, h, energy, [-10.0, 10.0], AxesConfiguration.Type1, 10.0
    )
    np.testing.assert_allclose(photon, [80.0, 55.0, 66.5, 80.0, 65.0])
    np.testing.assert_allclose(a, 0.0, atol=1e-12)
    np.testing.assert_allclose(other, 0.0, atol=1e-12)


@pytest.mark.parametrize("descending", [False, True], ids=["ascending", "descending"])
def test_interp_monotonic_1d_handles_orientation_and_domain(
    descending: bool,
) -> None:
    source_coord = np.array([0.0, 1.0, 2.0])
    source_values = np.array([10.0, 20.0, 30.0])
    if descending:
        source_coord = source_coord[::-1]
        source_values = source_values[::-1]

    target = np.array([-1.0, 0.5, 1.5, 3.0, np.nan, np.inf, -np.inf])

    out = erlab.analysis.kspace._interp_monotonic_1d(
        source_coord, source_values, target
    )

    np.testing.assert_array_equal(
        out, [np.nan, 15.0, 25.0, np.nan, np.nan, np.nan, np.nan]
    )


@pytest.mark.parametrize("direction", [1, -1])
def test_interp_monotonic_preserves_gaps_and_isolated_samples(direction):
    source = np.array([0.0, np.nan, 2.0, 3.0, 4.0, 5.0, 6.0])[::direction]
    values = np.array([0.0, 1.0, 2.0, 3.0, np.nan, np.nan, 6.0])[::direction]
    target = np.array([6.0, 5.0, 3.0, 2.5, 2.0, 1.0, 0.0])
    interp = erlab.analysis.kspace._interp_monotonic_1d
    np.testing.assert_array_equal(
        interp(source, values, target), [6.0, np.nan, 3.0, 2.5, 2.0, np.nan, 0.0]
    )
    isolated = np.where(source == 2, values, np.nan)
    np.testing.assert_array_equal(
        interp(source, isolated, target), np.where(target == 2, 2.0, np.nan)
    )


@pytest.mark.parametrize("direction", [1, -1])
def test_sampled_cut_restores_knots_before_interpolation(direction):
    source = np.array([3.1, 3.2, 3.3, np.nan, 3.5, 3.6])[::direction]
    values = np.arange(6.0)[::direction]
    knots = np.array([3.2, 3.3, 3.5])
    targets = np.r_[
        np.nextafter(knots, -np.inf),
        np.nextafter(knots, np.inf),
        3.3 + 1e-9,
        3.5 - 1e-9,
    ]
    original = targets.copy()
    interp = erlab.analysis.kspace._interp_monotonic_1d
    np.testing.assert_array_equal(
        interp(source, values, targets), [1, 2, 4, 1, 2, 4, np.nan, np.nan]
    )
    # A backward jump can land exactly on the first measured point.
    np.testing.assert_array_equal(
        interp(source, values, np.array([3.6, 3.1, 3.6])), [5, 0, 5]
    )
    isolated = np.where(source == 3.3, values, np.nan)
    np.testing.assert_array_equal(
        interp(source, isolated, targets),
        [np.nan, 2, np.nan, np.nan, 2, np.nan, np.nan, np.nan],
    )
    np.testing.assert_array_equal(targets, original)


def test_hv_cut_rejects_non_monotonic_scan_in_batch() -> None:
    hv = xr.DataArray([50.0, 51.0, 52.0], dims="hv")
    # At 12 degrees the second run reaches a lower kz than at either endpoint.
    beta = xr.DataArray([[3.0, 4.0, 5.0], [3.0, 12.0, 5.0]], dims=("run", "hv"))
    with pytest.raises(ValueError, match="non-physical angle value or offset"):
        erlab.analysis.kspace.exact_hv_cut_coords(
            [0.0], [3.84], beta, hv, hv - 4.5, [-15.0, 15.0], 1, 10.0
        )


def test_interp_monotonic_1d_rejects_constant_curve() -> None:
    with pytest.raises(ValueError, match="effectively constant"):
        erlab.analysis.kspace._interp_monotonic_1d(
            np.array([1.0, 1.0, 1.0]),
            np.array([1.0, 2.0, 3.0]),
            np.array([1.0]),
        )


def test_interp_monotonic_1d_rejects_repeated_monotonic_curve() -> None:
    with pytest.raises(ValueError, match="not strictly monotonic"):
        erlab.analysis.kspace._interp_monotonic_1d(
            np.array([0.0, 1.0, 1.0, 2.0]),
            np.array([0.0, 1.0, 2.0, 3.0]),
            np.array([1.5]),
        )


def test_exact_cut_alpha_rejects_degenerate_dataarray_geometry(monkeypatch) -> None:
    alpha_reference = xr.DataArray(np.linspace(-5.0, 5.0, 5), dims=("alpha",))
    slit_target = xr.DataArray([0.0], dims=("kx",), coords={"kx": [0.0]})
    beta = xr.DataArray([0.0, 1.0], dims=("hv",), coords={"hv": [24.0, 32.0]})
    kinetic_energy = xr.DataArray([20.0, 24.0], dims=("hv",), coords={"hv": beta.hv})
    zeros = xr.zeros_like(beta)

    monkeypatch.setattr(
        erlab.analysis.kspace,
        "_fixed_beta_slit_coefficients",
        lambda *args, **kwargs: (zeros, zeros),
    )

    with pytest.raises(ValueError, match="slit-axis momentum does not vary with alpha"):
        erlab.analysis.kspace.exact_cut_alpha(
            slit_target,
            beta,
            kinetic_energy,
            alpha_reference,
            AxesConfiguration.Type1,
        )


@pytest.mark.parametrize(
    ("angles", "xi"),
    [
        ([0.0], 0.0),
        ([0.0, 1.0, 0.5], 0.0),
        ([0.0, np.nan], 0.0),
        ([0.0, 1e-13], 0.0),
        ([-10.0, 10.0], np.nan),
    ],
)
def test_slit_inverse_rejects_invalid_branch(angles, xi):
    with pytest.raises(ValueError, match=r"interval|projection"):
        erlab.analysis.kspace.exact_cut_alpha([0.1], 3.0, 45.0, angles, 1, xi=xi)


@pytest.mark.parametrize("center", [-360.0, -180.0, 0.0, 180.0, 360.0])
@pytest.mark.parametrize("configuration", [1, 2])
def test_slit_inverse_selects_measured_period(center, configuration):
    angles = center + np.array([-13.0, 0.0, 11.0])
    forward = erlab.analysis.kspace.get_kconv_forward(configuration)
    slit = forward(angles, 3.0, 45.0, delta=7.0)[configuration - 1]
    actual = erlab.analysis.kspace.exact_cut_alpha(
        slit, 3.0, 45.0, angles[::-1], configuration, delta=7.0
    )
    np.testing.assert_allclose(actual, angles, atol=1e-12)


@pytest.mark.parametrize(
    "values",
    [
        pytest.param(
            xr.DataArray(np.zeros((2, 2)), dims=("alpha", "hv")), id="dataarray"
        ),
        pytest.param(np.zeros((2, 2)), id="ndarray"),
    ],
)
def test_exact_1d_coord_requires_one_dimensional_inputs(values) -> None:
    with pytest.raises(ValueError, match="one-dimensional"):
        erlab.analysis.kspace._exact_1d_coord(
            values,
            name="alpha_reference",
            default_dim="alpha",
            context="exact cut conversion",
        )


def test_da_slit_target_with_alternate_dimension() -> None:
    def invert(target):
        return erlab.analysis.kspace.exact_cut_alpha(
            target, 3.0, 45.0, [-15.0, 15.0], 3
        )

    target = xr.DataArray([0.1, 0.2], dims="momentum")
    xr.testing.assert_identical(
        invert(target), invert(target.rename(momentum="kx")).rename(kx="momentum")
    )
    with pytest.raises(ValueError, match="one-dimensional or contain the slit-axis"):
        invert(xr.DataArray(np.zeros((2, 2)), dims=("row", "col")))


@pytest.mark.parametrize("configuration", list(AxesConfiguration))
@pytest.mark.parametrize("rows", [2, 3])
def test_cut_preserves_numpy_broadcast_order(configuration, rows):
    target = np.linspace(-0.3, 0.3, rows * 3).reshape(rows, 3)
    beta = np.array([2.0, 5.0, 1.0])

    def invert(slit, b):
        return erlab.analysis.kspace.exact_cut_alpha(
            slit, b, 45.0, [-15.0, 15.0], configuration, delta=17.0
        )

    expected = np.stack([invert(row, beta) for row in target])
    np.testing.assert_allclose(invert(target, beta), expected, atol=1e-12)


@pytest.mark.parametrize(
    ("configuration", "angle_params", "beta_range"),
    [
        pytest.param(
            AxesConfiguration.Type1,
            {"delta": 12.5, "xi": 7.25, "xi0": 2.5, "beta0": -3.75},
            (-10.0, -4.0),
            id="type1",
        ),
        pytest.param(
            AxesConfiguration.Type2,
            {"delta": -8.0, "xi": -6.5, "xi0": -1.75, "beta0": 2.25},
            (-8.0, -2.0),
            id="type2",
        ),
    ],
)
def test_exact_hv_slit_cut_coords_matches_manual_inversion(
    configuration: AxesConfiguration,
    angle_params: dict[str, float],
    beta_range: tuple[float, float],
) -> None:
    alpha_reference = xr.DataArray(np.linspace(-15.0, 15.0, 61), dims=("alpha",))
    hv = xr.DataArray(
        np.linspace(24.0, 60.0, 9),
        dims=("hv",),
        coords={"hv": np.linspace(24.0, 60.0, 9)},
    )
    eV = xr.DataArray(
        np.linspace(-0.2, 0.1, 4),
        dims=("eV",),
        coords={"eV": np.linspace(-0.2, 0.1, 4)},
    )
    beta = xr.DataArray(
        np.linspace(*beta_range, hv.size),
        dims=("hv",),
        coords={"hv": hv.values},
    )
    kinetic_energy = hv - 4.5 + eV

    slit_axis = "kx" if configuration == AxesConfiguration.Type1 else "ky"
    trial_alpha = erlab.analysis.kspace.get_kconv_forward(configuration)(
        alpha_reference, beta, kinetic_energy, **angle_params
    )[0 if slit_axis == "kx" else 1]
    slit_min = float(trial_alpha.min())
    slit_max = float(trial_alpha.max())
    slit_value = xr.DataArray(
        np.linspace(slit_min * 0.6, slit_max * 0.6, 4),
        dims=(slit_axis,),
        coords={slit_axis: np.linspace(slit_min * 0.6, slit_max * 0.6, 4)},
    )

    alpha_source = erlab.analysis.kspace.exact_cut_alpha(
        slit_value,
        beta,
        kinetic_energy,
        alpha_reference,
        configuration,
        **angle_params,
    )
    other_momentum = erlab.analysis.kspace._fixed_beta_other_axis_momentum(
        alpha_source,
        beta,
        kinetic_energy,
        configuration,
        **angle_params,
    )

    if configuration == AxesConfiguration.Type1:
        kx_source = slit_value
        ky_source = other_momentum
    else:
        kx_source = other_momentum
        ky_source = slit_value

    kz_source = erlab.analysis.kspace.kz_func(
        kinetic_energy, 10.0, kx_source, ky_source
    )
    kz_min = float(kz_source.min())
    kz_max = float(kz_source.max())
    kz_value = xr.DataArray(
        np.linspace(
            kz_min + 0.1 * (kz_max - kz_min), kz_max - 0.1 * (kz_max - kz_min), 7
        ),
        dims=("kz",),
        coords={
            "kz": np.linspace(
                kz_min + 0.1 * (kz_max - kz_min), kz_max - 0.1 * (kz_max - kz_min), 7
            )
        },
    )

    alpha_target, hv_target, _ = erlab.analysis.kspace.exact_hv_cut_coords(
        slit_value,
        kz_value,
        beta,
        hv,
        kinetic_energy,
        alpha_reference,
        configuration,
        10.0,
        **angle_params,
    )

    expected_alpha = np.empty((slit_value.size, kz_value.size, eV.size), dtype=float)
    expected_hv = np.empty_like(expected_alpha)
    kz_by_slice = kz_source.transpose(slit_axis, "eV", "hv").values
    alpha_by_slice = alpha_source.transpose(slit_axis, "eV", "hv").values

    for i in range(slit_value.size):
        for j in range(eV.size):
            expected_alpha[i, :, j] = _manual_monotonic_interp(
                kz_by_slice[i, j], alpha_by_slice[i, j], kz_value.values
            )
            expected_hv[i, :, j] = _manual_monotonic_interp(
                kz_by_slice[i, j], hv.values, kz_value.values
            )

    expected_alpha_da = xr.DataArray(
        expected_alpha,
        dims=(slit_axis, "kz", "eV"),
        coords={slit_axis: slit_value.values, "kz": kz_value.values, "eV": eV.values},
    )
    expected_hv_da = xr.DataArray(
        expected_hv,
        dims=(slit_axis, "kz", "eV"),
        coords={slit_axis: slit_value.values, "kz": kz_value.values, "eV": eV.values},
    )

    xr.testing.assert_allclose(alpha_target, expected_alpha_da)
    xr.testing.assert_allclose(hv_target, expected_hv_da)


def test_exact_hv_slit_cut_coords_accepts_scalar_slit_target() -> None:
    alpha_reference = xr.DataArray(np.linspace(-15.0, 15.0, 61), dims=("alpha",))
    hv = xr.DataArray(
        np.linspace(24.0, 60.0, 9),
        dims=("hv",),
        coords={"hv": np.linspace(24.0, 60.0, 9)},
    )
    eV = xr.DataArray(
        np.linspace(-0.2, 0.1, 4),
        dims=("eV",),
        coords={"eV": np.linspace(-0.2, 0.1, 4)},
    )
    beta = xr.DataArray(
        np.linspace(-10.0, -4.0, hv.size),
        dims=("hv",),
        coords={"hv": hv.values},
    )
    kinetic_energy = hv - 4.5 + eV
    angle_params = {"delta": 12.5, "xi": 7.25, "xi0": 2.5, "beta0": -3.75}

    slit_values = erlab.analysis.kspace.get_kconv_forward(AxesConfiguration.Type1)(
        alpha_reference, beta, kinetic_energy, **angle_params
    )[0]
    slit_target = float(
        np.linspace(float(slit_values.min()) * 0.6, float(slit_values.max()) * 0.6, 4)[
            2
        ]
    )

    alpha_source = erlab.analysis.kspace.exact_cut_alpha(
        xr.DataArray([slit_target], dims=("kx",), coords={"kx": [slit_target]}),
        beta,
        kinetic_energy,
        alpha_reference,
        AxesConfiguration.Type1,
        **angle_params,
    )
    other_momentum = erlab.analysis.kspace._fixed_beta_other_axis_momentum(
        alpha_source,
        beta,
        kinetic_energy,
        AxesConfiguration.Type1,
        **angle_params,
    )
    kz_source = erlab.analysis.kspace.kz_func(
        kinetic_energy, 10.0, slit_target, other_momentum
    )
    kz_value = xr.DataArray(
        np.linspace(
            float(kz_source.min()) + 0.1 * float(kz_source.max() - kz_source.min()),
            float(kz_source.max()) - 0.1 * float(kz_source.max() - kz_source.min()),
            7,
        ),
        dims=("kz",),
        coords={
            "kz": np.linspace(
                float(kz_source.min()) + 0.1 * float(kz_source.max() - kz_source.min()),
                float(kz_source.max()) - 0.1 * float(kz_source.max() - kz_source.min()),
                7,
            )
        },
    )

    alpha_scalar, hv_scalar, other_scalar = erlab.analysis.kspace.exact_hv_cut_coords(
        slit_target,
        kz_value,
        beta,
        hv,
        kinetic_energy,
        alpha_reference,
        AxesConfiguration.Type1,
        10.0,
        **angle_params,
    )
    alpha_vector, hv_vector, other_vector = erlab.analysis.kspace.exact_hv_cut_coords(
        xr.DataArray([slit_target], dims=("kx",), coords={"kx": [slit_target]}),
        kz_value,
        beta,
        hv,
        kinetic_energy,
        alpha_reference,
        AxesConfiguration.Type1,
        10.0,
        **angle_params,
    )

    xr.testing.assert_allclose(alpha_scalar, alpha_vector.squeeze("kx", drop=True))
    xr.testing.assert_allclose(hv_scalar, hv_vector.squeeze("kx", drop=True))
    xr.testing.assert_allclose(other_scalar, other_vector.squeeze("kx", drop=True))


@pytest.mark.parametrize(
    ("configuration", "angle_params", "beta_range"),
    [
        pytest.param(
            AxesConfiguration.Type1DA,
            {"delta": 9.0, "chi": 6.5, "chi0": 2.0, "xi": 5.25, "xi0": 1.75},
            (-6.0, 2.0),
            id="type1da",
        ),
        pytest.param(
            AxesConfiguration.Type2DA,
            {"delta": -5.0, "chi": -4.0, "chi0": 1.25, "xi": 6.75, "xi0": 0.75},
            (-4.0, 4.0),
            id="type2da",
        ),
    ],
)
def test_exact_hv_da_cut_coords_matches_manual_inversion(
    configuration: AxesConfiguration,
    angle_params: dict[str, float],
    beta_range: tuple[float, float],
) -> None:
    alpha_reference = xr.DataArray(np.linspace(-15.0, 15.0, 61), dims=("alpha",))
    hv = xr.DataArray(
        np.linspace(24.0, 54.0, 7),
        dims=("hv",),
        coords={"hv": np.linspace(24.0, 54.0, 7)},
    )
    eV = xr.DataArray(
        np.linspace(-0.15, 0.1, 3),
        dims=("eV",),
        coords={"eV": np.linspace(-0.15, 0.1, 3)},
    )
    beta = xr.DataArray(
        np.linspace(*beta_range, hv.size),
        dims=("hv",),
        coords={"hv": hv.values},
    )
    kinetic_energy = hv - 4.5 + eV

    slit_axis = "kx" if configuration == AxesConfiguration.Type1DA else "ky"
    trial_slit = erlab.analysis.kspace.get_kconv_forward(configuration)(
        alpha_reference, beta, kinetic_energy, **angle_params
    )[0 if slit_axis == "kx" else 1]
    slit_value = xr.DataArray(
        np.linspace(float(trial_slit.min()) * 0.6, float(trial_slit.max()) * 0.6, 4),
        dims=(slit_axis,),
        coords={
            slit_axis: np.linspace(
                float(trial_slit.min()) * 0.6, float(trial_slit.max()) * 0.6, 4
            )
        },
    )

    alpha_source = erlab.analysis.kspace.exact_cut_alpha(
        slit_value,
        beta,
        kinetic_energy,
        alpha_reference,
        configuration,
        **angle_params,
    )
    other_momentum = erlab.analysis.kspace._exact_other_axis_momentum(
        alpha_source,
        beta,
        kinetic_energy,
        configuration,
        **angle_params,
    )

    if configuration == AxesConfiguration.Type1DA:
        kx_source = slit_value
        ky_source = other_momentum
    else:
        kx_source = other_momentum
        ky_source = slit_value

    kz_source = erlab.analysis.kspace.kz_func(
        kinetic_energy, 10.0, kx_source, ky_source
    )
    kz_value = xr.DataArray(
        np.linspace(float(kz_source.min()) + 0.05, float(kz_source.max()) - 0.05, 7),
        dims=("kz",),
        coords={
            "kz": np.linspace(
                float(kz_source.min()) + 0.05, float(kz_source.max()) - 0.05, 7
            )
        },
    )

    alpha_target, hv_target, _ = erlab.analysis.kspace.exact_hv_cut_coords(
        slit_value,
        kz_value,
        beta,
        hv,
        kinetic_energy,
        alpha_reference,
        configuration,
        10.0,
        **angle_params,
    )

    expected_alpha = np.empty((slit_value.size, kz_value.size, eV.size), dtype=float)
    expected_hv = np.empty_like(expected_alpha)
    kz_by_slice = kz_source.transpose(slit_axis, "eV", "hv").values
    alpha_by_slice = alpha_source.transpose(slit_axis, "eV", "hv").values

    for i in range(slit_value.size):
        for j in range(eV.size):
            expected_alpha[i, :, j] = _manual_monotonic_interp(
                kz_by_slice[i, j], alpha_by_slice[i, j], kz_value.values
            )
            expected_hv[i, :, j] = _manual_monotonic_interp(
                kz_by_slice[i, j], hv.values, kz_value.values
            )

    expected_alpha_da = xr.DataArray(
        expected_alpha,
        dims=(slit_axis, "kz", "eV"),
        coords={slit_axis: slit_value.values, "kz": kz_value.values, "eV": eV.values},
    )
    expected_hv_da = xr.DataArray(
        expected_hv,
        dims=(slit_axis, "kz", "eV"),
        coords={slit_axis: slit_value.values, "kz": kz_value.values, "eV": eV.values},
    )

    xr.testing.assert_allclose(alpha_target, expected_alpha_da)
    xr.testing.assert_allclose(hv_target, expected_hv_da)


@pytest.mark.parametrize("configuration", [3, 4])
@pytest.mark.parametrize("angles", [(0.0, 0.0), (1e-10, -2e-10)])
@pytest.mark.parametrize("params", [{}, {"delta": 27.0, "chi": 13.0, "xi": -8.0}])
def test_deflector_inverse_near_analyzer_axis(configuration, angles, params):
    forward, inverse = erlab.analysis.kspace.get_kconv_func(
        np.array([1.0, 20.0, 100.0]), configuration, params
    )
    alpha, beta = inverse(*forward(*angles))
    np.testing.assert_allclose(alpha, angles[0], rtol=1e-5, atol=1e-13)
    np.testing.assert_allclose(beta, angles[1], rtol=1e-5, atol=1e-13)


@pytest.mark.parametrize(
    ("configuration", "alpha", "frame"), [(3, 12.0, -1), (4, 4.5, 0)]
)
@pytest.mark.parametrize("direction", [1, -1])
def test_varying_beta_hv_cut_recovers_scan_edges(
    configuration, alpha, frame, direction
) -> None:
    hv = xr.DataArray(np.arange(50.0, 91.0, 10.0), dims="hv")
    beta = 3.0 + (hv - 50.0) / 20.0
    params = {"delta": 17.0, "xi": 12.0, "xi0": -1.0, "chi": 7.0, "chi0": -4.0}
    energy = hv - 4.5
    forward = erlab.analysis.kspace.get_kconv_forward(configuration)
    kx, ky = forward(alpha, beta, energy, **params)
    slit, other = (kx, ky) if configuration == 3 else (ky, kx)
    edge = erlab.analysis.kspace.kz_func(energy, 10.0, kx, ky)[frame].item()
    # Move from slightly outside to slightly inside the measured interval.
    kz = edge + np.array([-1e-9, 0.0, 1e-9]) * (1 if frame == 0 else -1)
    result = erlab.analysis.kspace.exact_hv_cut_coords(
        [slit[frame].item()],
        kz,
        beta[::direction],
        hv[::direction],
        energy[::direction],
        [-15.0, 0.0, 15.0],
        configuration,
        10.0,
        **params,
    )
    for field, expected in zip(result, (alpha, hv[frame], other[frame]), strict=True):
        np.testing.assert_array_equal(np.isfinite(field), [[False, True, True]])
        np.testing.assert_allclose(field[0, 1], expected, rtol=0.0, atol=1e-11)


@pytest.mark.parametrize("direction", [1, -1])
def test_hv_curve_roundoff_keeps_nearby_samples(direction) -> None:
    step = np.spacing(3.0)
    kz = xr.DataArray([3.0, 3.0 + 8 * step, 4.0, 4.5, 5.0], dims="hv")
    alpha = xr.DataArray(np.arange(kz.size, dtype=float), dims="hv")
    # Each field has its own last measured point.
    other = alpha.copy()
    other[-1] = np.nan
    targets = [
        3.0 - 5 * step,
        3.0 - step,
        3.0 + 4 * step,
        kz[1].item(),
        4.5,
        np.nextafter(5.0, np.inf),
        5.0 + 1e-9,
    ]
    a, o = erlab.analysis.kspace._interpolate_cut(
        kz[::direction],
        (alpha[::direction], other[::direction]),
        xr.DataArray(targets, dims="kz"),
        "hv",
    )
    np.testing.assert_array_equal(a, [np.nan, 0.0, 0.5, 1.0, 3.0, 4.0, np.nan])
    np.testing.assert_array_equal(o, [np.nan, 0.0, 0.5, 1.0, 3.0, np.nan, np.nan])


@pytest.mark.parametrize("configuration", [1, 3])
def test_cut_constant_kinetic_energy_across_alpha_uses_continuous_inverse(
    configuration,
):
    alpha = xr.DataArray([-15.0, 0.0, 15.0], dims="alpha")
    hv = xr.DataArray([50.0, 60.0, 70.0], dims="hv")

    def invert(repeat):
        single = erlab.analysis.kspace.exact_cut_alpha(
            [0.11], 3.0, 50.0 + repeat, alpha, configuration
        )
        fields = erlab.analysis.kspace.exact_hv_cut_coords(
            [0.11], [4.0], 3.0, hv, hv - 4.5 + repeat, alpha, configuration, 10.0
        )
        return single, *fields

    for actual, expected in zip(invert(0 * alpha), invert(0.0), strict=True):
        np.testing.assert_array_equal(actual, expected)


def test_hv_cut_mixed_scans_check_only_the_applicable_inverse():
    # At this azimuth the fixed scan has a unique joint inverse, even though
    # the slit projection alone turns around inside the detector interval.
    hv = xr.DataArray([50.0, 60.0, 70.0], dims="hv")
    beta = xr.DataArray([[10.0, 10.0, 10.0], [3.0, 3.1, 3.2]], dims=("run", "hv"))

    def invert(b):
        return erlab.analysis.kspace.exact_hv_cut_coords(
            [0.19, 0.65],
            [4.0, 4.1],
            b,
            hv,
            hv - 4.5,
            [-15.0, 0.0, 15.0],
            1,
            10.0,
            delta=88.0,
        )

    batch = invert(beta)
    for run in range(2):
        for actual, expected in zip(batch, invert(beta[run]), strict=True):
            assert expected.notnull().any()
            xr.testing.assert_allclose(actual.isel(run=run), expected)


def test_da_cut_target_paired_with_orientation():
    hv = xr.DataArray([50.0, 60.0, 70.0], dims="hv")
    energy = hv - 4.5
    delta = 0.1 * hv
    slit, _ = erlab.analysis.kspace.get_kconv_forward(3)(4.0, 3.0, energy, delta=delta)
    alpha = erlab.analysis.kspace.exact_cut_alpha(
        slit, 3.0, energy, [-15.0, 15.0], 3, delta=delta
    )
    assert alpha.dims == ("hv",)
    np.testing.assert_allclose(alpha, 4.0)


@pytest.mark.parametrize("dtype", [np.float16, np.float32])
@pytest.mark.parametrize(("configuration", "beta", "delta"), [(1, 0, 0), (3, 3, 90)])
def test_hv_cut_keeps_resolved_points_near_scan_edges(
    dtype, configuration, beta, delta
):
    # The measured offset is exact even though the stored coordinates use
    # lower precision than the requested momenta. This also holds when the
    # angular projection has zero slope at the detector edge.
    hv = np.array([50.0, 60.0, 70.0], dtype=dtype)
    photons = np.array([49.99999, 50.00001, 69.99999, 70.00001])
    forward = erlab.analysis.kspace.get_kconv_forward(configuration)
    xy = forward(0.0, beta, photons - 4.5, delta=delta)
    kz = erlab.analysis.kspace.kz_func(photons - 4.5, 10.0, *xy)
    fields = erlab.analysis.kspace.exact_hv_cut_coords(
        xy[0], kz, beta, hv, hv - 4.5, [0.0, 15.0], configuration, 10.0, delta=delta
    )
    for field in fields:
        np.testing.assert_array_equal(
            np.isfinite(np.diag(field)), [False, True, True, False]
        )
    np.testing.assert_allclose(
        np.diag(fields[1])[1:3], photons[1:3], rtol=0, atol=1e-12
    )


@pytest.mark.parametrize(
    ("configuration", "beta", "delta", "xi", "alpha", "photon"),
    [
        (1, 1.0, 90.0, 0.25, -12.0, 70.0),
        (1, 10.0, 90.0, 0.5, -15.0, 50.0),
        (2, 15.0, 89.9, 0.0, -1.0, 60.0),
        (2, 20.0, 89.9, 0.0, -13.0, 50.0),
        (4, -0.1, 90.0, 10.0, -14.0, 50.0),
    ],
)
def test_hv_cut_nearly_perpendicular_slit_edges(
    configuration, beta, delta, xi, alpha, photon
):
    # The projected slit and normal directions are nearly parallel.
    hv = np.arange(50.0, 71.0, 2.0)
    forward = erlab.analysis.kspace.get_kconv_forward(configuration)
    xy = forward(alpha, beta, photon - 4.5, delta=delta, xi=xi)
    kz = erlab.analysis.kspace.kz_func(photon - 4.5, 10.0, *xy)
    angle, recovered_hv, _ = erlab.analysis.kspace.exact_hv_cut_coords(
        [xy[(configuration - 1) % 2]],
        [kz],
        beta,
        hv,
        hv - 4.5,
        [-15.0, -1.0],
        configuration,
        10.0,
        delta=delta,
        xi=xi,
    )
    assert -15.0 <= angle.item() <= -1.0
    assert 50.0 <= recovered_hv.item() <= 70.0
    assert angle.item() == pytest.approx(alpha, rel=0, abs=1e-10)
    assert recovered_hv.item() == pytest.approx(photon, rel=0, abs=1e-10)


@pytest.mark.parametrize(
    ("configuration", "beta", "alpha", "geometry"),
    [
        (1, 0.0, -15.0, {"xi": 75.0}),  # Grazing emission, p = 0.
        (1, -10.0, -15.0, {"xi": 70.0, "delta": 80.0}),
        (2, 15.0, -15.0, {"xi": 65.0, "delta": 89.0}),
        (3, -10.0, -9.0, {"xi": 60.0, "delta": 65.0, "chi": -5.0}),
        (4, -10.0, -8.0, {"xi": 65.0, "delta": 30.0, "chi": 5.0}),
    ],
)
def test_hv_cut_steep_projection_limits(configuration, beta, alpha, geometry):
    hv = np.array([50.0, 60.0, 70.0])
    # Test both sides of the limits at the same angle as the measured points.
    photons = np.array([50 - 1e-8, 50, 50 + 1e-8, 70 - 1e-8, 70, 70 + 1e-8])
    forward = erlab.analysis.kspace.get_kconv_forward(configuration)
    xy = forward(alpha, beta, photons - 4.5, **geometry)
    kz = erlab.analysis.kspace.kz_func(photons - 4.5, 10.0, *xy)
    slit = xy[0] if configuration in (1, 3) else xy[1]
    fields = erlab.analysis.kspace.exact_hv_cut_coords(
        slit, kz, beta, hv, hv - 4.5, [-15.0, 15.0], configuration, 10.0, **geometry
    )
    for field in fields:
        np.testing.assert_array_equal(
            np.isfinite(np.diag(field)), [False, True, True, True, True, False]
        )
    recovered = np.diag(fields[1])
    np.testing.assert_array_equal(recovered[[1, 4]], hv[[0, -1]])
    np.testing.assert_allclose(recovered[2:4], photons[2:4], rtol=0, atol=1e-10)


def test_hv_cut_keeps_midpoint_between_close_frames():
    kz = erlab.analysis.kspace.kz_func(55.5, 10.0, 0.0, 0.0)

    def recover(hv):
        _, photon, _ = erlab.analysis.kspace.exact_hv_cut_coords(
            0.0, [kz], 0.0, hv, hv - 4.5, [-15.0, 15.0], 1, 10.0
        )
        return photon.item()

    # Center the two frames on the recovered value to avoid assuming that
    # the round trip through kz gives exactly 60 eV on every platform.
    center = recover(np.array([50.0, 70.0]))
    step = 4 * np.spacing(center)
    assert recover(np.array([50.0, center - step, center + step, 70.0])) == center


@pytest.mark.parametrize("configuration", [1, 3])
def test_hv_cut_one_target_per_run(configuration):
    hv = xr.DataArray([50.0, 60.0, 70.0], dims="hv")
    beta = xr.DataArray([3.0, 4.0], dims="run", coords={"run": ["a", "b"]})
    photons = xr.DataArray([50.0, 70.0], dims="run", coords=beta.coords)
    xy = erlab.analysis.kspace.get_kconv_forward(configuration)(
        2.0, beta, photons - 4.5
    )
    kz = erlab.analysis.kspace.kz_func(photons - 4.5, 10.0, *xy)
    _, recovered, _ = erlab.analysis.kspace.exact_hv_cut_coords(
        xy[0],
        kz,
        beta.broadcast_like(hv),
        hv,
        hv - 4.5,
        [-15.0, 15.0],
        configuration,
        10.0,
    )
    xr.testing.assert_identical(recovered, photons)


@pytest.mark.parametrize("dtype", [np.float16, np.float32])
def test_hv_cut_resolves_small_changes_in_stored_kinetic_energy(dtype):
    hv = np.array([50.0, 60.0, 70.0])
    energy = (hv - 4.5).astype(dtype)
    # Shifting the middle kinetic energy by two floating-point steps breaks
    # the constant difference between photon energy and kinetic energy.
    energy[1] += 2 * np.spacing(energy[1])
    kz = erlab.analysis.kspace.kz_func(energy.astype(float), 10.0, 0.0, 0.0)
    _, recovered, _ = erlab.analysis.kspace.exact_hv_cut_coords(
        0.0, kz, 0.0, hv, energy, [-15.0, 15.0], 1, 10.0
    )
    np.testing.assert_array_equal(recovered, hv)


@pytest.mark.parametrize(("dtype", "shift"), [(np.float16, 0.01), (np.float32, 1e-6)])
def test_hv_cut_preserves_photon_energy_shift_after_dtype_promotion(dtype, shift):
    # The photon energy shift is smaller than half the spacing between
    # representable kinetic energies. It must survive the inverse.
    hv = np.array([50.0, 60.0 + shift, 70.0])
    energy = (hv - 4.5).astype(dtype)
    kz = erlab.analysis.kspace.kz_func(energy, 10.0, 0.0, 0.0)
    for stored in (energy, energy.astype(float)):
        _, recovered, _ = erlab.analysis.kspace.exact_hv_cut_coords(
            0.0, kz, 0.0, hv, stored, [-15.0, 15.0], 1, 10.0
        )
        np.testing.assert_array_equal(recovered, hv)


@pytest.mark.parametrize("dtype", [np.float16, np.float32])
def test_hv_cut_rejects_repeated_kinetic_energy(dtype):
    step = np.spacing(dtype(45.5))
    hv = 50.0 + step * np.array([0.0, 0.5, 1.0])
    energy = dtype(45.5) + step * np.array([0, 1, 1], dtype=dtype)
    with pytest.raises(ValueError, match="not strictly monotonic"):
        erlab.analysis.kspace.exact_hv_cut_coords(
            0.0, [3.82], 0.0, hv, energy, [-15.0, 15.0], 1, 10.0
        )


@pytest.mark.parametrize("configuration", list(AxesConfiguration))
def test_varying_beta_hv_cut_float32_slit_endpoint(configuration):
    hv = np.array([50.0, 60.0, 70.0])
    axis = "kx" if configuration in (1, 3) else "ky"
    slit = xr.DataArray([np.float32(0.3)], dims=axis)
    # At zero beta the transverse momentum vanishes for all configurations.
    kz = erlab.analysis.kspace.kz_func(45.5, 10.0, slit.item(), 0.0)
    _, photon, _ = erlab.analysis.kspace.exact_hv_cut_coords(
        slit, [kz], [0.0, 1.0, 2.0], hv, hv - 4.5, [-15.0, 15.0], configuration, 10.0
    )
    assert photon.item() == 50.0
