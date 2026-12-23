"""Momentum conversion functions.

Typically, the user will not have to call this module directly, but will instead use the
accessor method :meth:`xarray.DataArray.kspace.convert`.

For more front-end utilities related to momentum conversion, see the documentation of
the :attr:`xarray.DataArray.kspace` accessor.

Angle conventions and function forms are based on Ref. :cite:`ishida2018kconv`.

"""

__all__ = [
    "InvalidConfigurationError",
    "change_configuration",
    "exact_cut_alpha",
    "exact_hv_cut_coords",
    "get_kconv_forward",
    "get_kconv_func",
    "get_kconv_inverse",
    "hv_func",
    "kperp_from_kz",
    "kz_func",
]

from collections.abc import Callable

import lazy_loader as _lazy
import numba
import numexpr as ne
import numpy as np
import numpy.typing as npt
import xarray

import erlab
import erlab.constants
from erlab.analysis import _kspace_inverse
from erlab.constants import AxesConfiguration
from erlab.utils.array import broadcast_args

dask = _lazy.load("dask")

_DEGREES_PER_RADIAN = np.rad2deg(1.0)

_EXACT_CUT_METADATA_HINT = (
    " For normal ARPES data this usually indicates a non-physical angle value or "
    "offset in the metadata; check the angular coordinates and offsets."
)


@numba.njit(cache=True)
def _validated_jacobian_determinant(
    matrix: npt.NDArray[np.float64],
    errors: npt.NDArray[np.float64],
    valid: npt.NDArray[np.bool_],
) -> npt.NDArray[np.float64]:
    """Return reliable determinants from columns with shape (angles, momenta, ...)."""
    sample_shape = valid.shape
    ndim = matrix.shape[0]
    matrix = matrix.reshape(ndim, ndim, valid.size)
    errors = errors.reshape(ndim, ndim, valid.size)
    valid = valid.ravel()
    result = np.full(valid.size, np.nan)
    for point in range(valid.size):
        if not valid[point]:
            continue
        if ndim == 1:
            determinant = abs(matrix[0, 0, point])
            error = errors[0, 0, point]
        else:
            a, c = matrix[0, 0, point], matrix[0, 1, point]
            b, d = matrix[1, 0, point], matrix[1, 1, point]
            ea, ec = errors[0, 0, point], errors[0, 1, point]
            eb, ed = errors[1, 0, point], errors[1, 1, point]
            determinant = abs(a * d - b * c)
            # Bound the error in each product of det(J) = ad - bc.
            error = (
                abs(d) * ea
                + abs(a) * ed
                + ea * ed
                + abs(c) * eb
                + abs(b) * ec
                + eb * ec
            )
        if np.isfinite(determinant) and determinant > 0 and error <= 1e-5 * determinant:
            result[point] = determinant
    return result.reshape(sample_shape)


@numba.njit(cache=True)
def _accumulate_central_difference(
    positive: npt.NDArray[np.float64],
    negative: npt.NDArray[np.float64],
    spacing: float,
    level: int,
    derivative: npt.NDArray[np.float64],
    error: npt.NDArray[np.float64],
    roundoff: npt.NDArray[np.float64],
) -> None:
    """Accumulate one of three central differences into a Jacobian column.

    Arrays have shape (momentum components, ...). For central differences
    D0, D1, D2 at h, h/2, h/4, Richardson extrapolation gives
    (D0 - 20 D1 + 64 D2) / 45. The error estimate uses (D0 - 5 D1 + 4 D2) / 45.
    """
    positive, negative = positive.ravel(), negative.ravel()
    derivative, error, roundoff = derivative.ravel(), error.ravel(), roundoff.ravel()
    derivative_weight = (1.0, -20.0, 64.0)[level] / 45
    error_weight = (1.0, -5.0, 4.0)[level] / 45
    for index in range(positive.size):
        plus, minus = positive[index], negative[index]
        central = (plus - minus) / (2 * spacing)
        derivative[index] += derivative_weight * central
        error[index] += error_weight * central
        # Allow rounding in both the differences and their weighted sum.
        roundoff[index] += (
            2 * np.finfo(np.float64).eps * (abs(plus) + abs(minus)) / spacing
        )
        if level == 2:
            error[index] = abs(error[index]) + roundoff[index]


def _one_sided_jacobian_column(
    forward: Callable[..., npt.NDArray[np.float64]],
    values: tuple[npt.NDArray[np.float64], ...],
    base: npt.NDArray[np.float64],
    axis: int,
    step: npt.NDArray[np.float64],
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Use fourth-order one-sided differences when a central probe is invalid."""
    estimates = []
    roundoff = np.zeros_like(base)
    for spacing in (step / 4, step / 8):
        numerator = -25 * base
        magnitude = 25 * np.abs(base)
        for offset, weight in enumerate((48, -36, 16, -3), start=1):
            shifted = list(values)
            shifted[axis] = values[axis] + offset * spacing
            sample = forward(*shifted)
            numerator += weight * sample
            magnitude += abs(weight) * np.abs(sample)
        estimates.append(numerator / (12 * spacing))
        roundoff += np.finfo(float).eps * magnitude / (12 * np.abs(spacing))
    coarse, fine = estimates
    return (16 * fine - coarse) / 15, np.abs(fine - coarse) / 15 + roundoff


def _forward_jacobian_determinant(
    forward: Callable[..., npt.NDArray[np.float64]],
    coordinates: tuple[npt.ArrayLike, ...],
    *,
    parameters: tuple[npt.ArrayLike, ...] = (),
    initial_step: tuple[float, ...],
) -> npt.NDArray[np.float64]:
    """Differentiate one or two angles with fixed finite differences.

    ``forward(*coordinates, *parameters)`` returns momentum components on its first
    axis. All other axes broadcast pointwise. Only ``coordinates`` are differentiated;
    ``parameters`` stay fixed. Steps use source coordinate units, independent of grid
    sampling. Three central differences at steps h, h/2, and h/4 give a sixth-order
    Richardson estimate. Invalid or unresolved determinants are returned as NaN.
    """
    ndim = len(coordinates)
    if ndim not in (1, 2) or len(initial_step) != ndim:
        raise ValueError("Supply one initial step for each of one or two angles.")
    values = np.broadcast_arrays(
        *(np.asarray(value, dtype=np.float64) for value in (*coordinates, *parameters))
    )
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        base = np.asarray(forward(*values), dtype=np.float64)
        if base.shape != (ndim, *values[0].shape):
            raise ValueError("The forward coordinate Jacobian must be square.")

        valid = np.asarray(np.isfinite(base).all(axis=0))
        # Store columns first, followed by momentum components and source dimensions.
        matrix = np.zeros((ndim, *base.shape))
        errors = np.zeros_like(matrix)
        for axis, step in enumerate(initial_step):
            derivative, error = matrix[axis], errors[axis]
            roundoff = np.zeros(base.shape)
            for level, spacing in enumerate((step, step / 2, step / 4)):
                plus, minus = list(values), list(values)
                plus[axis], minus[axis] = (
                    values[axis] + spacing,
                    values[axis] - spacing,
                )
                fplus, fminus = forward(*plus), forward(*minus)
                if level == 0:
                    plus_valid = np.asarray(np.isfinite(fplus).all(axis=0))
                    minus_valid = np.asarray(np.isfinite(fminus).all(axis=0))
                _accumulate_central_difference(
                    fplus, fminus, spacing, level, derivative, error, roundoff
                )

            boundary = valid & ~(plus_valid & minus_valid)
            if np.any(boundary):
                derivative[:, boundary], error[:, boundary] = (
                    _one_sided_jacobian_column(
                        forward,
                        tuple(value[boundary] for value in values),
                        base[:, boundary],
                        axis,
                        np.where(plus_valid[boundary], step, -step),
                    )
                )

        return _validated_jacobian_determinant(matrix, errors, valid)


class InvalidConfigurationError(ValueError):
    """Raised when a momentum-conversion routine receives an invalid configuration."""

    def __init__(
        self,
        configuration,
        *,
        context: str | None = None,
    ) -> None:
        supported_str = ", ".join(cfg.name for cfg in AxesConfiguration)

        try:
            normalized = AxesConfiguration(configuration)
        except ValueError:
            if context is None:
                message = (
                    f"Invalid configuration {configuration!r}. Valid configurations "
                    f"are: {supported_str}."
                )
            else:
                message = (
                    f"{context} received invalid configuration {configuration!r}. "
                    f"Valid configurations are: {supported_str}."
                )
        else:
            if context is None:
                message = f"Unexpected configuration {normalized.name}."
            else:
                message = (
                    f"{context} received unexpected configuration {normalized.name}."
                )

        super().__init__(message)
        self.configuration = configuration
        self.context = context


def _normalize_configuration(
    configuration: AxesConfiguration | int,
    *,
    context: str | None = None,
) -> AxesConfiguration:
    try:
        normalized = AxesConfiguration(configuration)
    except ValueError as exc:
        raise InvalidConfigurationError(configuration, context=context) from exc

    return normalized


def _slit_axis_name(configuration: AxesConfiguration) -> str:
    return (
        "kx"
        if configuration in (AxesConfiguration.Type1, AxesConfiguration.Type1DA)
        else "ky"
    )


@numba.vectorize
def _sinc(x):
    return np.sinc(x / np.pi)


def change_configuration(
    darr: xarray.DataArray, configuration: AxesConfiguration | int
) -> xarray.DataArray:
    """Apply a new axis configuration to the ARPES data.

    Returns a new array with the coordinates renamed to match the given
    configuration. The original data is not modified.

    .. versionchanged:: 3.31.0
        Intensity values share storage with the input. Use ``result.copy(deep=True)``
        before changing those values independently.

    This function is useful for setups that can acquire data in more than one physical
    configuration. It translates the standard coordinate names by their physical
    roles. It does not infer the acquisition geometry or repair arbitrary coordinate
    names from an incorrect loader implementation.

    Parameters
    ----------
    darr
        The DataArray containing the ARPES data in angle space to modify.
    configuration
        The new configuration to apply.

    Returns
    -------
    xarray.DataArray
        A new array with unchanged data values, shape, dimension order, name, and dtype.
        The standard coordinates for the polar, tilt, and deflector axes are renamed by
        their physical roles. A dimension is also renamed when it uses one of those
        coordinates. Other coordinates and attributes are retained, and the
        ``configuration`` attribute is set to the new value.

    """
    current: AxesConfiguration = darr.kspace.configuration
    new: AxesConfiguration = _normalize_configuration(
        configuration,
        context="change_configuration",
    )

    if current == new:
        return darr.copy(deep=False)

    # Coord names for each configuration in order of (polar, tilt, deflector)
    coord_order = {
        AxesConfiguration.Type1: ("beta", "xi", "beta_deflector"),
        AxesConfiguration.Type2: ("xi", "beta", "beta_deflector"),
        AxesConfiguration.Type1DA: ("chi", "xi", "beta"),
        AxesConfiguration.Type2DA: ("chi", "xi", "beta"),
    }

    coord_mapping = dict(zip(coord_order[current], coord_order[new], strict=True))

    return (
        darr.copy(deep=False)
        .rename({k: v for k, v in coord_mapping.items() if k in darr.coords})
        .assign_attrs(configuration=int(new))
    )


def _geometry_value(value):
    """Promote coordinates before arithmetic, keeping labels and lazy arrays."""
    # A rounded forward projection can fall outside the inverse's detector
    # interval. Cast the inputs first. Dask can apply a ufunc's dtype only
    # after evaluating it at the input precision.
    if isinstance(value, (list, tuple)):
        return np.asarray(value, dtype=np.float64)
    if hasattr(value, "dtype") and value.dtype.itemsize < 8:
        return value.astype(np.float64)
    return value


def _momentum_magnitude(kinetic_energy):
    return erlab.constants.rel_kconv * np.sqrt(_geometry_value(kinetic_energy))


def _cos_sin(angle, offset=None):
    """Return the cosine and sine of a corrected angle in degrees."""
    angle = _geometry_value(angle)
    if offset is not None:
        angle = angle - _geometry_value(offset)
    radians = np.deg2rad(angle)
    return np.cos(radians), np.sin(radians)


def _normal_momentum(squared):
    """Keep the calculation lazy and leave source units on their coordinates."""
    result = np.sqrt(np.maximum(squared, 0))
    if isinstance(result, xarray.DataArray):
        result.attrs = {}
    return result


def kz_func(kinetic_energy, inner_potential, kx, ky):
    r"""Calculate the out-of-plane momentum inside the sample :math:`k_z`.

    :math:`k_z` is computed from the given kinetic energy :math:`E_k`, inner potential
    :math:`V_0`, and in-plane momenta :math:`k_x`, and :math:`k_y` by

    .. math::

        k_z = \sqrt{k^2 - k_x^2 - k_y^2 + \frac{2 m_e V_0}{\hbar^2}}

    where :math:`k =\sqrt{2 m_e E_k}/\hbar`.
    """
    k_tot = _momentum_magnitude(kinetic_energy)
    k_perp_sq = k_tot**2 - _geometry_value(kx) ** 2 - _geometry_value(ky) ** 2
    k_z_sq = k_perp_sq + _geometry_value(inner_potential) / erlab.constants.rel_kzconv
    return _normal_momentum(k_z_sq)


def kperp_from_kz(kz, inner_potential):
    r"""Calculate the out-of-plane momentum outside the sample :math:`k_\perp`.

    :math:`k_\perp` is computed from the out-of-plane momentum :math:`k_z` and inner
    potential :math:`V_0` by

    .. math::

        k_\perp = \sqrt{k_z^2 - \frac{2 m_e V_0}{\hbar^2}}

    """
    k_perp_sq = kz**2 - _geometry_value(inner_potential) / erlab.constants.rel_kzconv
    return _normal_momentum(k_perp_sq)


def hv_func(kx, ky, kz, inner_potential, work_function, binding_energy):
    r"""Calculate the photon energy :math:`hν`.

    The kinetic energy :math:`E_k` is computed from the given out-of-plane momentum
    :math:`k_z`, inner potential :math:`V_0`, and in-plane momenta :math:`k_x`, and
    :math:`k_y` by

    .. math::

        E_k = \frac{\hbar^2}{2 m_e} \left(k_x^2 + k_y^2 + k_z^2\right) - V_0

    Then, the kinetic energy is converted to the photon energy :math:`hν` by

    .. math::

        hν = E_k + \Phi - E_b

    where :math:`\Phi` is the analyzer work function and :math:`E_b` is the binding
    energy (negative for occupied states).

    """
    return (
        erlab.constants.rel_kzconv * (kx**2 + ky**2 + kz**2)
        - inner_potential
        + work_function
        - binding_energy
    )


def get_kconv_func(
    kinetic_energy: float | npt.NDArray | xarray.DataArray,
    configuration: AxesConfiguration | int,
    angle_params: dict[str, float],
) -> tuple[Callable, Callable]:
    r"""Return appropriate momentum conversion functions.

    The appropriate function is chosen based on the configuration and kinetic energy.

    Parameters
    ----------
    kinetic_energy
        The kinetic energy of the photoelectrons in eV.
    configuration
        Experimental configuration.
    angle_params
        Angle parameters to override. Each parameter is in degrees, and omitted values
        default to zero. If the configuration has a deflector, the available parameters
        are `delta`, `chi`, `chi0`, `xi`, and `xi0`. Otherwise, they are `delta`, `xi`,
        `xi0`, and `beta0`, following the notation in Ref. :cite:`ishida2018kconv`.

    Returns
    -------
    forward_func : Callable
        Forward function that takes :math:`(α, β)` and returns :math:`(k_x, k_y)`.
    inverse_func : Callable
        Inverse function that takes :math:`(k_x, k_y)` or :math:`(k_x, k_y, k_\perp)`
        and returns :math:`(α, β)`. If :math:`k_\perp` is given, it will return the
        angles broadcasted to :math:`k_\perp` instead of the provided kinetic energy.

    Raises
    ------
    ValueError
        If the given configuration is not valid.

    Note
    ----
    - The only requirement for the input parameters of the returned functions is that
      the shape of the input angles must be broadcastable with each other, and with the
      shape of the kinetic energy array. This means that the shape of the output array
      can be controlled By adjusting the shape of the input arrays. For instance, if the
      kinetic energy is given as a (L, 1, 1) array, :math:`k_x` as a (1, M, 1) array,
      and :math:`k_y` as a (1, 1, N) array, the output angle arrays :math:`α` and
      :math:`β` will each be broadcasted to a (L, M, N) array which can be directly used
      for interpolation.
    - However, the user will not have to worry about the shape of the input arrays,
      because using `xarray.DataArray` objects as the input will most likely broadcast
      the arrays automatically!

    See Also
    --------
    `NumPy Broadcasting Documentation
    <https://numpy.org/doc/stable/user/basics.broadcasting.html>`_

    :func:`erlab.analysis.kspace.get_kconv_forward`
        Get only the forward function.

    :func:`erlab.analysis.kspace.get_kconv_inverse`
        Get only the inverse function.

    """

    def forward_func(alpha, beta):
        return get_kconv_forward(configuration)(
            alpha, beta, kinetic_energy, **angle_params
        )

    def inverse_func(kx, ky, kperp=None):
        return get_kconv_inverse(configuration)(
            kx, ky, kperp, kinetic_energy, **angle_params
        )

    return forward_func, inverse_func


def get_kconv_forward(configuration: AxesConfiguration | int) -> Callable:
    """Return the appropriate forward momentum conversion function.

    The returned function takes :math:`(α, β, E_k)` as mandatory arguments and returns
    :math:`(k_x, k_y)`. Angles are in degrees and kinetic energy is in eV. The angle
    parameters can be passed as optional arguments with defaults of zero.

    Parameters
    ----------
    configuration
        Experimental configuration.

    Returns
    -------
    forward: Callable
        The forward conversion function with the following signature:

        .. code-block:: python

            def forward(
                alpha, beta, kinetic_energy, *, return_kperp=False, **angle_params
            ) -> (kx, ky)

        ...

        ``**angle_params`` are the optional angle parameters. For geometry without DA,
        they are ``delta, xi, xi0, beta0``. For geometry with DA, they are ``delta, chi,
        chi0, xi, xi0``. All angle parameters have default values of zero.

        If ``return_kperp`` is true, the output is ``(kx, ky, kperp)``.

    """
    configuration = _normalize_configuration(
        configuration,
        context="get_kconv_forward",
    )
    match configuration:  # pragma: no branch
        case AxesConfiguration.Type1:
            return _kconv_forward_type1
        case AxesConfiguration.Type2:
            return _kconv_forward_type2
        case AxesConfiguration.Type1DA:
            return _kconv_forward_type1_da
        case AxesConfiguration.Type2DA:
            return _kconv_forward_type2_da
        case _:
            raise InvalidConfigurationError(  # pragma: no cover
                configuration, context="get_kconv_forward"
            )


def get_kconv_inverse(configuration: AxesConfiguration | int) -> Callable:
    r"""Return the appropriate inverse momentum conversion function.

    The returned function takes :math:`(k_x, k_y, k_\perp, E_k)` as mandatory arguments
    and returns :math:`(α, β)`. The angle parameters can be passed as optional arguments
    with default values of zero.

    If :math:`k_\perp` is `None`, it will be computed from the kinetic energy
    :math:`E_k`. Otherwise, the angles will be computed at the given :math:`k_\perp`.

    Parameters
    ----------
    configuration
        Experimental configuration.

    Returns
    -------
    inverse: Callable
        The inverse conversion function with the following signature:

        .. code-block:: python

            def inverse(kx, ky, kperp, kinetic_energy, **angle_params) -> (alpha, beta)
            ...

        ``**angle_params`` are the optional angle parameters. For geometry without DA,
        they are ``delta, xi, xi0, beta0``. For geometry with DA, they are ``delta, chi,
        chi0, xi, xi0``. All angle parameters have default values of zero.

        If ``kperp`` is `None`, it will be computed from ``kinetic_energy``.
    """
    configuration = _normalize_configuration(
        configuration,
        context="get_kconv_inverse",
    )
    match configuration:  # pragma: no branch
        case AxesConfiguration.Type1:
            return _kconv_inverse_type1
        case AxesConfiguration.Type2:
            return _kconv_inverse_type2
        case AxesConfiguration.Type1DA:
            return _kconv_inverse_type1_da
        case AxesConfiguration.Type2DA:
            return _kconv_inverse_type2_da
        case _:
            raise InvalidConfigurationError(  # pragma: no cover
                configuration, context="get_kconv_inverse"
            )


def exact_cut_alpha(
    slit_momentum,
    beta,
    kinetic_energy,
    alpha_reference,
    configuration: AxesConfiguration | int,
    *,
    delta=0.0,
    chi=0.0,
    chi0=0.0,
    xi=0.0,
    xi0=0.0,
    beta0=0.0,
):
    r"""Return the inverse :math:`\alpha(k_{\mathrm{slit}}, E_k)` for 2D cuts.

    :meth:`xarray.DataArray.kspace.convert` uses this inverse for cuts at a
    single mapping angle :math:`\beta` per frame.

    For ``Type1`` and ``Type2``, Appendix A of Ref. :cite:`ishida2018kconv`
    reduces the slit-axis momentum to

    .. math::

        k_{\mathrm{slit}} = k (A \cos \alpha + B \sin \alpha),

    where

    .. math::

        k = \frac{\sqrt{2 m_e E_k}}{\hbar},

    and the coefficients depend only on the geometry and fixed :math:`\bar{\beta} =
    \beta - \beta_0`, :math:`\bar{\xi} = \xi - \xi_0`. The implemented coefficients are

    .. math::

        \text{Type1}: \qquad A = \sin\delta \sin\bar{\beta} + \cos\delta \sin\bar{\xi}
        \cos\bar{\beta}, \qquad B = -\cos\delta \cos\bar{\xi},

    .. math::

        \text{Type2}: \qquad A = -\cos\delta \sin\bar{\xi} + \sin\delta \sin\bar{\beta}
        \cos\bar{\xi}, \qquad B = \cos\delta \cos\bar{\xi} + \sin\delta \sin\bar{\beta}
        \sin\bar{\xi}.

    Writing

    .. math::

        A \cos \alpha + B \sin \alpha = R \cos(\alpha - \psi),

    with :math:`R = \sqrt{A^2 + B^2}` and :math:`\psi = \operatorname{atan}(B, A)`,
    gives the explicit inverse

    .. math::

        \alpha = \psi \pm \cos^{-1}\left(\frac{k_{\mathrm{slit}}}{k R}\right).

    A turning point inside the measured interval gives a multivalued inverse and
    the function raises. Otherwise, the sign of :math:`\sin(\alpha-\psi)` at the
    midpoint identifies the branch for the entire interval.

    For ``Type1DA`` and ``Type2DA``, let :math:`(P_1, P_2, P_3)` denote the momentum
    components in the deflector frame. The inverse uses the identities

    .. math::

        P_1 = -k \beta \operatorname{sinc}\eta, \qquad P_2 =  k \alpha
        \operatorname{sinc}\eta, \qquad P_3 =  k \cos\eta,

    with :math:`\eta = \sqrt{\alpha^2 + \beta^2}` where :math:`0 \le \eta < \pi` due to
    the photoemission horizon. For fixed :math:`\beta`, the slit-axis component has the
    form

    .. math::

        k_{\mathrm{slit}} = k \left[A \cos\eta + \left(B \alpha + C
        \beta\right)\operatorname{sinc}\eta\right].

    At zero deflection this reduces to the sinusoidal slit relation. At nonzero
    deflection a bracketed Newton iteration solves the continuous equation on the
    measured angle interval.

    Parameters
    ----------
    slit_momentum
        Target slit-axis momentum values in Å⁻¹. For ``Type1`` and ``Type1DA`` this is
        :math:`k_x`; for ``Type2`` and ``Type2DA`` it is :math:`k_y`.
    beta
        Mapping angle :math:`\beta` in degrees. This is the polar angle for ``Type1``,
        the tilt angle for ``Type2`` and the deflection angle for ``Type1DA`` and
        ``Type2DA``. It must be constant across the detector in each frame.
        Unlabelled arrays broadcast with ``slit_momentum``. Use an
        :class:`xarray.DataArray` to specify independent scan dimensions.
    kinetic_energy
        Kinetic energy :math:`E_k` in eV as a scalar or an array. An unlabelled array
        broadcasts first with the scan dimensions of the labelled angle settings.
        If there are no such dimensions or the array does not fit them, it broadcasts
        with ``slit_momentum``. Use an :class:`xarray.DataArray` to specify the
        dimensions explicitly.
    alpha_reference
        Measured analyzer angles :math:`\alpha` in degrees. They define the
        interval for the inverse.
    configuration
        Experimental configuration, one of :class:`erlab.constants.AxesConfiguration`.
    delta
        Sample azimuth :math:`\delta` in degrees.
    chi
        Sample polar angle :math:`\chi` in degrees. Used only for ``Type1DA`` and
        ``Type2DA``.
    chi0
        Offset :math:`\chi_0` in degrees. Used only for ``Type1DA`` and ``Type2DA``.
    xi
        Sample rotation :math:`\xi` in degrees. This is the polar angle for
        ``Type2`` and the tilt angle for the other configurations.
    xi0
        Offset :math:`\xi_0` in degrees.
    beta0
        Offset :math:`\beta_0` in degrees. Used only for ``Type1`` and ``Type2``.

    Returns
    -------
    xarray.DataArray or numpy.ndarray
        Recovered :math:`\alpha` values in degrees on the target slit-momentum grid. For
        a DataArray target, the result is an unnamed DataArray that retains compatible
        coordinates and their attributes. Other inputs return a NumPy array.

    Raises
    ------
    ValueError
        If ``beta`` varies along the detector or the source relation is not invertible
        on the measured interval. Physically unreachable targets give NaN.

    """
    configuration = _normalize_configuration(configuration)
    fields, dims, labels = _cut_coords(
        slit_momentum,
        configuration,
        reference=alpha_reference,
        energy=kinetic_energy,
        **_cut_angles(configuration, beta, delta, chi, chi0, xi, xi0, beta0),
    )
    if not isinstance(slit_momentum, xarray.DataArray):
        return fields[0].transpose(*dims).values
    return _cut_results(fields, dims, labels)[0]


def _cut_angles(configuration, beta, delta, chi, chi0, xi, xi0, beta0):
    """Keep the angle parameters in the projection order used by _cut_dims."""
    xi_params = {"xi": xi, "xi0": xi0}
    if configuration == AxesConfiguration.Type1:
        return {"delta": delta, "beta": beta, "beta0": beta0, **xi_params}
    if configuration == AxesConfiguration.Type2:
        return {"delta": delta, **xi_params, "beta": beta, "beta0": beta0}
    return {"delta": delta, **xi_params, "chi": chi, "chi0": chi0, "beta": beta}


def _broadcast_cut_targets(slit, positional):
    """Pair unlabelled parameters with the query grid in its original order."""
    shape = np.broadcast_shapes(slit.shape, *(v.shape for v in positional.values()))
    extra = len(shape) - slit.ndim
    if extra:
        slit = slit.expand_dims({f"_beta_dim_{i}": shape[i] for i in range(extra)})
    # Repeat the labels of a singleton as well as its value.
    for dim, size in zip(slit.dims, shape, strict=True):
        if slit.sizes[dim] != size:
            slit = slit.isel({dim: np.zeros(size, dtype=int)})
    return {
        "slit": slit,
        **{
            k: xarray.DataArray(v, dims=slit.dims[-v.ndim :]).squeeze()
            for k, v in positional.items()
        },
    }


def _cut_axis_order(dim, inputs, targets):
    """Find one permutation per input. All labels must agree on the same order."""
    pending = inputs.copy()
    order = {}
    measured = {}
    while pending:
        # Follow shared labels first. An input with both a run and a temperature
        # index, for example, can pair inputs with either one.
        linked = (
            k for k, labels in pending.items() if not labels.keys().isdisjoint(order)
        )
        key = next(linked, next(iter(pending)))
        labels = {n: coord.to_index() for n, coord in pending.pop(key).items()}

        # Without shared labels, use the first measured setting in input order.
        # Following shared indexes can put a later setting first in 'measured'.
        positions = None
        if key not in targets and labels.keys().isdisjoint(order):
            positions = next((measured[k] for k in inputs if k in measured), None)
        for name, source in labels.items():
            target = order.get(name)
            if target is None or source.equals(target) or not source.is_unique:
                continue
            positions = source.get_indexer(target)
            if (positions < 0).any() or not target.is_unique:
                raise ValueError(f"Cut coordinates have different labels on {dim!r}.")
            break
        for name, coord in labels.items():
            aligned = coord if positions is None else coord[positions]
            if not order.setdefault(name, aligned).equals(aligned):
                raise ValueError(f"Cut coordinates have different labels on {dim!r}.")
        if key not in targets and labels:
            measured[key] = positions
        if positions is not None:
            yield key, positions


def _align_cut_arrays(labelled, targets):
    """Align shared axes and move each array with its auxiliary coordinates."""
    axes = {}
    for key, value in labelled.items():
        for dim in value.dims:
            axes.setdefault(dim, {})[key] = {}
        for name, coord in value.coords.variables.items():
            if coord.ndim != 1:
                continue
            # A dimension coordinate still identifies samples without an index.
            dim = coord.dims[0]
            if name == dim or name in value.xindexes:
                axes[dim][key][name] = coord

    indexers = {key: {} for key in labelled}
    for dim, groups in axes.items():
        if len(groups) == 1:
            continue
        if len({labelled[k].sizes[dim] for k in groups}) != 1:
            raise ValueError(f"Cut coordinates have different lengths on {dim!r}.")
        for key, positions in _cut_axis_order(dim, groups, targets):
            indexers[key][dim] = positions

    for key, value in labelled.items():
        yield key, value.isel(indexers[key]) if indexers[key] else value


def _cut_inputs(slit, *, reference, hv=None, kz=None, **params):
    """Align labelled inputs and keep their metadata outside the solver."""
    detector = reference.dims[0]
    targets = {"slit": slit}
    axes = {"reference": reference}
    if hv is not None:
        targets["kz"] = kz
        axes["hv"] = hv

    positional = {}
    for key, value in params.items():
        if isinstance(value, xarray.DataArray) or not np.ndim(value):
            continue
        value = np.asarray(value)
        if value.shape == (1,):
            params[key] = value.item()
        elif hv is None:
            positional[key] = value
        elif key in ("energy", "beta") and value.ndim == 1:
            params[key] = xarray.DataArray(value, dims=hv.dims)
        else:
            raise ValueError(f"Use a DataArray to specify the dimensions of `{key}`.")

    # Give a positional energy the dimensions of the measured settings when
    # it broadcasts over them. Otherwise it belongs to the query grid.
    if "energy" in positional:
        scans = [v for v in params.values() if isinstance(v, xarray.DataArray)]
        sizes = {d: n for v in scans for d, n in v.sizes.items() if d != detector}
        if sizes:
            shape = tuple(sizes.values())
            energy = positional["energy"]
            # Ignore extra singleton axes only when the scan axes match in order.
            if energy.ndim > len(shape) and energy.squeeze().shape == tuple(
                n for n in shape if n != 1
            ):
                energy = energy.reshape(shape)
            try:
                energy = np.broadcast_to(energy, shape)
            except ValueError:
                # An energy array shaped only for the target still pairs with it.
                pass
            else:
                params["energy"] = xarray.DataArray(energy, dims=tuple(sizes))
                del positional["energy"]

    # The target grid replaces the detector axis. If the target slit momentum
    # depends on photon energy, keep that axis until interpolation onto kz.
    rename = {}
    if any(detector in target.dims for target in targets.values()):
        rename[detector] = "_source_alpha"
    if hv is not None and hv.dims == kz.dims:
        rename[hv.dims[0]] = "_source_hv"
        if hv.dims[0] in slit.dims:
            targets["slit"] = slit.rename({hv.dims[0]: "_source_hv"})

    arrays = {**axes, **targets, **params}
    if rename:
        for key in arrays.keys() - targets.keys():
            value = arrays[key]
            if dims := rename.keys() & set(getattr(value, "dims", ())):
                arrays[key] = value.rename({d: rename[d] for d in dims})
    if positional:
        arrays.update(_broadcast_cut_targets(slit, positional))

    labelled = {k: v for k, v in arrays.items() if isinstance(v, xarray.DataArray)}
    labels = []
    for key, value in _align_cut_arrays(labelled, targets.keys() | positional.keys()):
        if value.coords:
            labels.append(value.coords)
            value = xarray.DataArray(value.variable)
        arrays[key] = value

    # Read the coordinates used to select and evaluate the inverse together.
    # For photon energy scans, we also check which channels share a geometry.
    # Keep independent target grids lazy.
    measured = {arrays[k].dims[0] for k in axes}
    shared = measured.copy()
    if hv is not None:
        shared.update(getattr(arrays["energy"], "dims", ()))
    shared_inputs = {
        k: arrays[k]
        for k in labelled
        if arrays[k].chunks
        and (measured if k in targets else shared).intersection(arrays[k].dims)
    }
    if shared_inputs:
        arrays.update(
            zip(shared_inputs, dask.persist(*shared_inputs.values()), strict=True)
        )

    consumed = {"alpha", *reference.dims}
    if hv is not None:
        consumed.update(("hv", *hv.dims))
    return arrays, (labels, consumed)


def _cut_coords(slit_momentum, configuration, *, reference, **params):
    """Solve a cut and keep the target dimension order separate from its labels."""
    photon = "kz" in params
    context = "exact hv-cut conversion" if photon else "exact cut conversion"
    slit = _slit_target(slit_momentum, configuration, photon=photon)
    reference = _exact_1d_coord(
        reference, name="alpha_reference", default_dim="alpha", context=context
    )
    if photon:
        for name in ("hv", "kz"):
            params[name] = _exact_1d_coord(
                params[name], name=name, default_dim=name, context=context
            )
    elif configuration in (AxesConfiguration.Type1, AxesConfiguration.Type2):
        # The analytic slit inverse gives target labels precedence.
        shared = (reference.coords.keys() & slit.coords.keys()) - set(reference.dims)
        if shared:
            reference = reference.drop_vars(shared)

    inputs, labels = _cut_inputs(slit, reference=reference, **params)
    fields, dims = _solve_cut(
        configuration,
        positional=not isinstance(slit_momentum, xarray.DataArray),
        **inputs,
    )
    return fields, dims, labels


def _solve_cut(configuration, *, positional=False, output="alpha", **arrays):
    """Validate and invert aligned cut variables without carrying scan metadata."""
    # Collapse repeated beta and inner potential values along the detector
    # even when the kinetic energy or sample orientation varies with alpha.
    detector = arrays["reference"].dims[0]
    for key in ("beta", "potential"):
        value = arrays.get(key)
        if detector not in getattr(value, "dims", ()):
            continue
        first = value.isel({detector: 0}, drop=True)
        if value.variable.broadcast_equals(first.variable):
            arrays[key] = first
        elif key == "beta":
            raise ValueError("`beta` cannot vary along `alpha_reference`.")

    # Align the measured settings and validate the recorded beta first. Only
    # the corrected angles determine whether the geometry changes between frames.
    for angle in ("xi", "chi", "beta"):
        offset = arrays.pop(angle + "0", None)
        if offset is not None:
            arrays[angle] = _geometry_value(arrays[angle]) - _geometry_value(offset)

    if "kz" in arrays:
        fields = _photon_inverse(configuration, arrays)
    else:
        fields = _angular_inverse(configuration, arrays, output=output)
    dims = _cut_dims(fields[0], configuration, arrays, positional=positional)
    return fields, dims


def _cut_results(fields, dims, labels, *, transpose_coords=False):
    """Attach compatible input coordinates to the public inverse results."""
    groups, consumed = labels
    coords = []
    for group in groups:
        drop = {
            name
            for name, coord in group.variables.items()
            if not set(coord.dims).issubset(dims)
            or (name in dims and name not in coord.dims)
            or (name in consumed and name not in dims)
        }
        if len(drop) < len(group):
            coords.append(group.to_dataset().drop_vars(drop))
    merged = xarray.merge(coords, compat="minimal", join="exact").coords
    return tuple(
        xarray.DataArray(
            xarray.Variable(field.dims, field.data), coords=merged
        ).transpose(*dims, transpose_coords=transpose_coords)
        for field in fields
    )


def _cut_dims(result, configuration, inputs, *, positional=False):
    """Preserve the broadcast order of the public functions across inverses."""
    axis = _slit_axis_name(configuration)
    slit = inputs["slit"]
    # Angle parameters already follow the order of the analyzer projection.
    # The normal projection combines energy, kx, ky and potential in that order.
    angles = [
        v
        for k, v in inputs.items()
        if k not in ("reference", "hv", "kz", "energy", "slit", "potential")
    ]
    in_plane = (slit, *angles) if "kz" in inputs and axis == "kx" else (*angles, slit)
    arrays = (inputs["energy"], *in_plane, inputs.get("potential"))
    dims = [d for a in arrays for d in getattr(a, "dims", ())]
    if "kz" in inputs:
        dims = [axis, *inputs["kz"].dims, *dims]
    elif configuration in (AxesConfiguration.Type1, AxesConfiguration.Type2):
        dims = [*slit.dims, *dims]
    else:
        # Keep NumPy target grids in broadcast order. On labelled grids
        # only the slit dimension moves behind the scan dimensions.
        last = slit.dims if positional or slit.ndim == 1 else (axis,)
        dims = [d for d in dims if d not in last] + list(last)
    return tuple(dict.fromkeys(d for d in dims if d in result.dims))


def _constant_over(values, dim):
    """Return the first frame and a mask of settings constant along dim."""
    first = values.copy()
    fixed = np.bool_(True)
    for key, value in values.items():
        if dim in getattr(value, "dims", ()):
            first[key] = value.isel({dim: 0}, drop=True)
            if key in ("xi", "chi", "beta"):
                # Offset subtraction can lose one floating-point step at the
                # scale of a full turn. The angles here are in degrees.
                same = np.abs(value - first[key]) <= np.spacing(360.0)
            else:
                same = value == first[key]
            fixed = fixed & (same | (value.isnull() & first[key].isnull())).all(dim)
    return first, fixed


def _solve_groups(fixed, continuous, sampled, constants, inputs, **kwargs):
    """Select once. Gather and restore only when both inverses occur."""
    chunks = fixed.chunksizes if getattr(fixed, "chunks", None) is not None else None
    mask = fixed.compute() if chunks is not None else fixed
    if mask.all():
        return continuous(**constants, **kwargs)
    if not mask.any():
        return sampled(**inputs, **kwargs)
    for dim in fixed.dims:
        first = mask.isel({dim: 0})
        if (mask == first).all():
            mask = first

    batch = "_cut_batch"
    while any(batch in getattr(v, "dims", ()) for v in inputs.values()):
        batch += "_"
    groups = [np.flatnonzero(mask.values), np.flatnonzero(~mask.values)]
    results = []
    for positions, solve, values in zip(
        groups, (continuous, sampled), (constants, inputs), strict=True
    ):
        # Paired indexers gather only the requested combinations, even
        # when the mask depends on more than one scan dimension.
        indexers = {
            dim: xarray.Variable(batch, indices)
            for dim, indices in zip(
                mask.dims, np.unravel_index(positions, mask.shape), strict=True
            )
        }
        part = {
            k: v.isel(indexers, missing_dims="ignore")
            if isinstance(v, xarray.DataArray)
            else v
            for k, v in values.items()
        }
        fields = solve(**part, **kwargs)
        results.append(
            tuple(
                v if batch in v.dims else v.expand_dims({batch: positions.size})
                for v in fields
            )
        )

    def restore(group):
        field = xarray.concat(group, dim=batch, positions=groups)
        result = xarray.DataArray(field.variable.unstack({batch: mask.sizes}))
        if chunks:
            result = result.chunk({d: chunks[d] for d in mask.dims})
        return result

    return tuple(restore(group) for group in zip(*results, strict=True))


def _angular_inverse(configuration, inputs, *, output):
    """Use the continuous inverse for fixed geometry and kinetic energy across alpha.

    The public angle inverse needs only alpha. Cut conversion also needs the
    transverse momentum. Photon energy scans need kinetic energy to calculate kz.
    """
    settings = {k: v for k, v in inputs.items() if k not in ("reference", "slit")}
    constants, fixed = _constant_over(settings, inputs["reference"].dims[0])
    return _solve_groups(
        fixed,
        _fixed_cut,
        _sampled_cut,
        inputs | constants,
        inputs,
        configuration=configuration,
        output=output,
    )


def _fixed_cut(slit, beta, energy, reference, configuration, output, **params):
    invert = (
        _slit_cut
        if configuration in (AxesConfiguration.Type1, AxesConfiguration.Type2)
        else _da_cut
    )
    angle = invert(slit, beta, energy, reference, configuration, **params)
    if output == "alpha":
        return (angle,)
    other = _exact_other_axis_momentum(angle, beta, energy, configuration, **params)
    if output == "hv":
        return angle, xarray.DataArray(energy), other
    return angle, other


def _sampled_cut(slit, beta, energy, reference, configuration, output, **params):
    dim = reference.dims[0]
    x, y = get_kconv_forward(configuration)(reference, beta, energy, **params)
    source, other = (x, y) if _slit_axis_name(configuration) == "kx" else (y, x)
    fields = (reference,)
    if output == "cut":
        fields = (reference, other)
    elif output == "hv":
        kinetic = xarray.broadcast(reference, xarray.DataArray(energy))[1]
        fields = (reference, kinetic, other)
    return _interpolate_cut(source, fields, slit, dim)


def _photon_inverse(configuration, inputs):
    """Use the joint inverse for fixed geometry and constant ``hv - kinetic_energy``."""
    axes = {k: inputs[k] for k in ("reference", "hv", "kz")}
    detector = axes["reference"].dims[0]
    photon = axes["hv"].dims[0]
    settings = {k: v for k, v in inputs.items() if k not in axes}
    first, fixed = _constant_over(settings, detector)
    if photon in getattr(fixed, "dims", ()):
        fixed = fixed.all(photon)
    energy = first.pop("energy")
    constants, stable = _constant_over(first, photon)
    fixed = fixed & stable
    offset_check = (
        _fixed_hv_offset(inputs["hv"], energy)
        if getattr(fixed, "chunks", None) is not None or fixed.any()
        else None
    )
    if offset_check is None:
        return _sampled_hv_cut(configuration=configuration, **inputs)
    offset, has_fixed_offset = offset_check
    return _solve_groups(
        fixed & has_fixed_offset,
        _fixed_hv_cut,
        _sampled_hv_cut,
        dict(constants, offset=offset, **axes),
        inputs,
        configuration=configuration,
    )


def _da_cut(slit, beta, energy, reference, configuration, *, delta, xi, chi):
    # One rotation serves all points with the same sample orientation.
    axis = _slit_axis_name(configuration)
    if axis not in slit.dims and slit.ndim == 1:
        axis = slit.dims[0]
    angles = (delta, xi, chi)
    varying = any(np.ndim(angle) for angle in angles)
    shared = any(axis in getattr(v, "dims", ()) for v in (energy, beta, *angles))
    core = [axis] if varying and axis in slit.dims and not shared else []
    return xarray.apply_ufunc(
        _deflector_cut,
        _momentum_magnitude(energy),
        _geometry_value(beta),
        slit,
        *angles,
        input_core_dims=[[], [], core] + [[]] * len(angles),
        output_core_dims=[core],
        vectorize=varying,
        kwargs={
            "axis": _cut_axis(reference),
            "configuration": configuration,
        },
        dask="parallelized",
        dask_gufunc_kwargs={"allow_rechunk": True},
        output_dtypes=[np.float64],
    )


def _slit_cut(slit, beta, energy, reference, configuration, **params):
    """Invert the sinusoidal projection on the measured branch."""
    a, b = _fixed_beta_slit_coefficients(configuration, beta, **params)
    radius = np.hypot(a, b)
    psi = np.arctan2(b, a)
    scalar = np.ndim(psi) == 0

    axis = _cut_axis(reference)
    low, high = np.deg2rad([axis[0], axis[-1]])
    center = (low + high) / 2
    tol = 1e-12

    def solve(s, k, radius, psi, beta):
        # Validate the same blocks that we invert so lazy angles are read once.
        if np.any(np.isclose(radius, 0.0)):
            raise ValueError(
                "Exact slit-cut conversion is ill-defined because the slit-axis "
                "momentum does not vary with alpha for the current geometry."
                + _EXACT_CUT_METADATA_HINT
            )
        # The extrema of cos(alpha - psi) are psi + n*pi. Once an interior
        # extremum is excluded, the midpoint selects the branch for every target.
        turn = psi + np.ceil((low + tol - psi) / np.pi) * np.pi
        if np.any(turn < high - tol):
            raise ValueError(
                "The slit-axis momentum turns around inside the detector interval."
                + _EXACT_CUT_METADATA_HINT
            )
        # A missing beta masks the run even after selection makes it a scalar.
        invalid = scalar and not np.isfinite(psi) and not np.isnan(beta)
        if invalid or np.any(np.abs(np.cos(high - psi) - np.cos(low - psi)) <= tol):
            raise ValueError(
                "The slit projection is nonfinite or effectively constant."
                + _EXACT_CUT_METADATA_HINT
            )

        sign = np.sign(np.sin(center - psi))
        u = s / (k * radius)
        alpha = psi + sign * np.arccos(np.clip(u, -1.0, 1.0))
        alpha = alpha + 2 * np.pi * np.rint((center - alpha) / (2 * np.pi))
        alpha = np.where(np.abs(u) <= 1.0 + tol, alpha, np.nan)
        slope = radius * np.sqrt(np.maximum(0.0, 1.0 - u * u))
        return _kspace_inverse.cut_degrees(alpha, slope, axis=axis)

    return xarray.apply_ufunc(
        solve,
        slit,
        _momentum_magnitude(energy),
        radius,
        psi,
        beta,
        dask="parallelized",
        dask_gufunc_kwargs={"allow_rechunk": True},
        output_dtypes=[np.float64],
    )


def _interpolate_cut(source, fields, target, dim):
    """Interpolate each field along the same sampled coordinate."""
    # A scalar or a target paired with the source frames has no free axis.
    target_dim = next(
        (d for d in target.dims if d == dim or d not in source.dims), None
    )
    scalar = target_dim is None
    if scalar:
        target = target.expand_dims({dim: 1})
        target_dim = dim

    # Promote before calling Numba, including for non-native byte order.
    source = source.astype(float, copy=False)
    target = target.astype(float, copy=False)

    def interpolate(field):
        result = xarray.apply_ufunc(
            _interp_monotonic,
            source,
            field.astype(float, copy=False),
            target,
            input_core_dims=[[dim], [dim], [target_dim]],
            output_core_dims=[[target_dim]],
            exclude_dims={dim},
            dask="parallelized",
            dask_gufunc_kwargs={
                "allow_rechunk": True,
                "output_sizes": {target_dim: target.sizes[target_dim]},
            },
            output_dtypes=[np.float64],
        )
        return result.squeeze(target_dim, drop=True) if scalar else result

    return tuple(interpolate(field) for field in fields)


def _deflector_cut(k, beta, slit, delta, xi, chi, *, axis, configuration):
    basis = _cut_basis(configuration, 0.0, delta=delta, chi=chi, xi=xi)
    return _kspace_inverse.deflector_cut(k, beta, slit, axis=axis, basis=basis)


def _cut_axis(alpha_reference):
    values = np.asarray(alpha_reference, dtype=float)
    diff = np.diff(values)
    if (
        values.ndim != 1
        or values.size < 2
        or not np.isfinite(values).all()
        or not (np.all(diff > 0) or np.all(diff < 0))
    ):
        raise ValueError(
            "Cut conversion requires a finite, strictly monotonic angle interval "
            "with at least two points."
        )
    return values if values[0] < values[-1] else values[::-1]


def _cut_basis(configuration, beta, **params):
    """Evaluate the unit momentum basis using the same rotations as the forward map."""
    forward = get_kconv_forward(configuration)
    # For Type1 and Type2 the columns multiply cos(alpha) and sin(alpha).
    # With a deflector they multiply cos(eta), alpha sinc(eta) and beta sinc(eta).
    if configuration in (AxesConfiguration.Type1, AxesConfiguration.Type2):
        angles = np.array([0.0, 90.0])
    else:
        angles = np.array([0.0, 90.0, 0.0])
        beta = np.array([0.0, 0.0, 90.0])
    x, y, p = forward(
        angles,
        beta,
        1 / erlab.constants.rel_kconv**2,
        return_kperp=True,
        **params,
    )
    return np.array((x, y, p) if _slit_axis_name(configuration) == "kx" else (y, x, p))


def _centered_cut(configuration, beta, **params):
    """Test whether the transverse projection vanishes for every detector angle."""
    if configuration in (AxesConfiguration.Type1, AxesConfiguration.Type2):
        a, b = _fixed_beta_other_axis_coefficients(configuration, beta, **params)
    else:
        # The transverse direction is a cos(eta) + (b alpha + c beta) sinc(eta).
        a, b, c = _cut_basis(configuration, 0.0, **params)[1]
        b = np.maximum(abs(b), np.abs(c * np.deg2rad(beta)))
    return np.maximum(np.abs(a), np.abs(b)) <= 64 * np.finfo(float).eps


def _fixed_hv_offset(hv, kinetic_energy):
    """Check where ``hv - kinetic_energy`` stays constant across the scan."""
    dim = hv.dims[0]
    if dim not in getattr(kinetic_energy, "dims", ()):
        return None
    h = np.asarray(hv, dtype=float)
    if (
        h.size < 2
        or not np.isfinite(h).all()
        or not (np.all(np.diff(h) > 0) or np.all(np.diff(h) < 0))
    ):
        return None
    # Use the measured curve for every resolved departure from a constant offset.
    kinetic = kinetic_energy.astype(float)
    offset = hv.astype(float) - kinetic
    first = offset.isel({dim: 0 if h[0] < h[-1] else -1}, drop=True)
    tol = 16 * np.finfo(float).eps * max(1.0, abs(h[0]), abs(h[-1]))
    ordered = (kinetic.diff(dim) * np.sign(h[-1] - h[0]) > 0).all(dim)
    return first, ordered & (np.abs(offset - first) <= tol).all(dim)


def _expand_hv_targets(alpha, kinetic, other, error, offset, *, axis):
    photon = np.asarray(kinetic + offset)
    tol = error * max(1.0, abs(axis[0]), abs(axis[-1]))
    _kspace_inverse.restore_samples(photon, tol, axis, mask_outside=True)
    valid = np.isfinite(photon)
    return np.where(valid, alpha, np.nan), photon, np.where(valid, other, np.nan)


def exact_hv_cut_coords(
    slit_momentum,
    kz,
    beta,
    hv,
    kinetic_energy,
    alpha_reference,
    configuration: AxesConfiguration | int,
    inner_potential,
    *,
    delta=0.0,
    chi=0.0,
    chi0=0.0,
    xi=0.0,
    xi0=0.0,
    beta0=0.0,
):
    r"""Return source angles, photon energies and transverse momentum for a cut.

    For fixed geometry, the slit-parallel momentum and the surface-normal momentum
    outside the sample determine the emission direction and kinetic energy. Let
    :math:`C = \hbar^2/(2m_e)` and :math:`p = \sqrt{k_z^2 - V_0/C}`. For ``Type1``,
    ``Type2``, and deflector analyzers at zero deflection, the inverse solves the
    linear projection of :math:`(k\cos\alpha, k\sin\alpha)` onto
    :math:`(k_\mathrm{slit}, p)`. At nonzero deflection, it solves
    :math:`p u_\mathrm{slit}(\alpha) - k_\mathrm{slit} u_\perp(\alpha) = 0` using the
    direction cosines of the emitted electron.

    At fixed binding energy :math:`E_b` and analyzer work function :math:`\Phi_A`,
    the difference :math:`h\nu - E_k = \Phi_A - E_b` stays constant throughout
    the scan. ERLabPy uses negative :math:`E_b` for occupied states. Channels
    with the same geometry, inner potential and target momentum share the
    solution for the analyzer angle and kinetic energy :math:`E_k = C k^2`.

    ERLabPy applies the angular offsets before checking the geometry. If the
    geometry, inner potential, target slit momentum or :math:`h\nu - E_k` varies
    with photon energy, ERLabPy uses the inverse in :func:`exact_cut_alpha` for
    each measured frame. It then interpolates the angle, photon energy and
    transverse momentum along the resulting monotonic :math:`k_z(h\nu)` curve.
    Interpolation requires adjacent frames with valid geometry.

    Each independent scan uses its own geometry. Shared indexes must contain the
    same labels, which may be in a different order. Use a DataArray for a varying
    sample orientation or inner potential. Unlabelled vectors of ``beta`` and
    ``kinetic_energy`` follow the measured photon energies.

    Parameters
    ----------
    slit_momentum
        Target slit-axis momentum values in Å⁻¹. For ``Type1`` and ``Type1DA`` this is
        :math:`k_x`; for ``Type2`` and ``Type2DA`` it is :math:`k_y`.
    kz
        Target :math:`k_z` values in Å⁻¹.
    beta
        Mapping angle :math:`\beta` in degrees. This is the polar angle for ``Type1``,
        the tilt angle for ``Type2`` and the deflection angle for ``Type1DA`` and
        ``Type2DA``. It must be constant across the detector in each frame.
        Supply a scalar, an array-like object or an :class:`xarray.DataArray`.
        An unlabelled vector supplies one value per photon energy.
    hv
        Measured photon-energy coordinate in eV. Its endpoints set the scan limits.
    kinetic_energy
        Kinetic energy :math:`E_k` in eV on the source grid.
    alpha_reference
        Measured analyzer angles :math:`\alpha` in degrees.
    configuration
        Experimental configuration, one of :class:`erlab.constants.AxesConfiguration`.
    inner_potential
        Inner potential :math:`V_0` in eV.
    delta
        Sample azimuth :math:`\delta` in degrees.
    chi
        Sample polar angle :math:`\chi` in degrees. Used only for ``Type1DA`` and
        ``Type2DA``.
    chi0
        Offset :math:`\chi_0` in degrees. Used only for ``Type1DA`` and ``Type2DA``.
    xi
        Sample rotation :math:`\xi` in degrees. This is the polar angle for
        ``Type2`` and the tilt angle for the other configurations.
    xi0
        Offset :math:`\xi_0` in degrees.
    beta0
        Offset :math:`\beta_0` in degrees. Used only for ``Type1`` and ``Type2``.

    Returns
    -------
    tuple of xarray.DataArray
        ``(alpha_target, hv_target, other_target)`` where ``other_target`` is the
        carried in-plane momentum perpendicular to the slit. The units are degrees,
        eV and Å⁻¹, respectively. The arrays are unnamed and retain compatible
        coordinates on the target grid and independent scan dimensions.

    Raises
    ------
    ValueError
        If ``beta`` varies along the detector or the source relation is not invertible
        on the measured interval.

    """
    configuration = _normalize_configuration(configuration)

    fields, dims, labels = _cut_coords(
        slit_momentum,
        configuration,
        kz=kz,
        hv=hv,
        reference=alpha_reference,
        energy=kinetic_energy,
        **_cut_angles(configuration, beta, delta, chi, chi0, xi, xi0, beta0),
        potential=inner_potential,
    )
    return _cut_results(fields, dims, labels, transpose_coords=True)


def _sampled_hv_cut(configuration, *, kz, hv, potential, **inputs):
    """Interpolate on the measured normal momentum curve."""
    slit = inputs["slit"]
    alpha, kinetic, other = _angular_inverse(configuration, inputs, output="hv")
    kx, ky = (slit, other) if _slit_axis_name(configuration) == "kx" else (other, slit)
    source = kz_func(kinetic, potential, kx, ky)
    return _interpolate_cut(source, (alpha, hv, other), kz, hv.dims[0])


def _fixed_hv_cut(configuration, offset, *, slit, kz, hv, reference, **params):
    """Solve for the emission direction once per distinct scan geometry."""
    # Check for repeated target columns only if they are already in memory.
    # Reading a lazy grid here would load it again during the numerical solve.
    if slit.chunks is None:
        params["slit"] = slit
    for dim in offset.dims:
        reduced, same = _constant_over(params, dim)
        if same.all():
            params = reduced
    slit = params.pop("slit", slit)
    beta = params.pop("beta")
    potential = params.pop("potential")
    axis = _cut_axis(reference)
    scale = erlab.constants.rel_kzconv

    def solve(s, z, beta, potential, *angles):
        basis = _cut_basis(
            configuration, beta, **dict(zip(params, angles, strict=True))
        )
        return _kspace_inverse.hv_cut(
            s,
            z,
            axis=axis,
            basis=basis,
            deflection=np.deg2rad(float(beta)) if basis.shape[1] == 3 else 0.0,
            potential=float(potential) / scale,
            energy_scale=scale,
        )

    # Keep independent momentum axes in the numerical solver. Only iterate
    # over settings that change between scans, never over pixels or energies.
    constants = (beta, potential, *params.values())
    dims = {d for v in constants for d in getattr(v, "dims", ())}
    core = []
    if dims:
        slit, kz = xarray.broadcast(slit, kz)
        core = [d for d in slit.dims if d not in dims]
    solution = xarray.apply_ufunc(
        solve,
        slit,
        kz,
        *constants,
        input_core_dims=[core, core] + [[]] * len(constants),
        output_core_dims=[core] * 4,
        vectorize=bool(dims),
        dask="parallelized",
        dask_gufunc_kwargs={"allow_rechunk": True},
        output_dtypes=[np.float64] * 4,
    )
    return xarray.apply_ufunc(
        _expand_hv_targets,
        *solution,
        offset,
        kwargs={"axis": np.sort(np.asarray(hv, dtype=float))},
        output_core_dims=[[], [], []],
        dask="parallelized",
        output_dtypes=[np.float64] * 3,
    )


def _offsets_from_normal_emission(
    configuration: AxesConfiguration | int,
    alpha: float,
    beta: float,
    *,
    xi: float,
    chi: float | None = None,
) -> dict[str, float]:
    configuration = _normalize_configuration(configuration)

    match configuration:  # pragma: no branch
        case AxesConfiguration.Type1 | AxesConfiguration.Type2:
            return {"xi": xi - alpha, "beta": beta}
        case AxesConfiguration.Type1DA | AxesConfiguration.Type2DA:
            if chi is None:
                raise ValueError("`chi` is required for deflector configurations.")

            if configuration == AxesConfiguration.Type1DA:
                alpha, beta = -beta, alpha

            alpha_rad = np.deg2rad(alpha)
            beta_rad = np.deg2rad(beta)
            radius = np.hypot(alpha_rad, beta_rad)
            sinc_radius = _sinc(radius)

            x = -beta_rad * sinc_radius
            y = alpha_rad * sinc_radius
            z = np.cos(radius)

            xi_delta = np.rad2deg(np.arcsin(np.clip(-x, -1.0, 1.0)))
            chi_delta = np.rad2deg(np.arctan2(y, z))

            return {"xi": xi - xi_delta, "chi": chi - chi_delta}
        case _:  # pragma: no cover - all enum values are handled above
            raise InvalidConfigurationError(  # pragma: no cover
                configuration
            )


def _normal_emission_from_angle_params(
    configuration: AxesConfiguration | int,
    angle_params: dict[str, float],
) -> tuple[float, float]:
    configuration = _normalize_configuration(configuration)

    match configuration:  # pragma: no branch
        case AxesConfiguration.Type1 | AxesConfiguration.Type2:
            return angle_params["xi"] - angle_params["xi0"], angle_params["beta0"]
        case AxesConfiguration.Type1DA | AxesConfiguration.Type2DA:
            xi_delta = np.deg2rad(angle_params["xi"] - angle_params["xi0"])
            chi_delta = np.deg2rad(angle_params["chi"] - angle_params["chi0"])

            x = -np.sin(xi_delta)
            yz_norm = np.cos(xi_delta)
            y = yz_norm * np.sin(chi_delta)
            z = yz_norm * np.cos(chi_delta)

            radius = np.arccos(np.clip(z, -1.0, 1.0))
            if abs(radius) < 1e-12:
                alpha = beta = 0.0
            else:
                sinc_radius = _sinc(radius)
                alpha = np.rad2deg(y / sinc_radius)
                beta = np.rad2deg(-x / sinc_radius)

            if configuration == AxesConfiguration.Type1DA:
                return beta, -alpha
            return alpha, beta
        case _:  # pragma: no cover - all enum values are handled above
            raise InvalidConfigurationError(  # pragma: no cover
                configuration
            )


# To use both numexpr and xarray broadcasting, we use the decorator to broadcast all
# arguments before passing them to the function.

# Note that we compute the trigonometric functions before broadcasting to avoid
# redundant calculations on large broadcasted arrays.


@broadcast_args
def _calc_forward_type1(k_tot, cd, sd, cx, sx, ca, sa, cb, sb, *, return_kperp=False):
    kx = ne.evaluate("k_tot * ((sd * sb + cd * sx * cb) * ca - cd * cx * sa)")
    ky = ne.evaluate("k_tot * ((-cd * sb + sd * sx * cb) * ca - sd * cx * sa)")
    if return_kperp:
        return kx, ky, ne.evaluate("k_tot * (cx * cb * ca + sx * sa)")
    return kx, ky


def _kconv_forward_type1(
    alpha,
    beta,
    kinetic_energy,
    delta=0.0,
    xi=0.0,
    xi0=0.0,
    beta0=0.0,
    *,
    return_kperp=False,
):
    k_tot = _momentum_magnitude(kinetic_energy)
    cd, sd = _cos_sin(delta)
    cx, sx = _cos_sin(xi, xi0)
    ca, sa = _cos_sin(alpha)
    cb, sb = _cos_sin(beta, beta0)
    return _calc_forward_type1(
        k_tot, cd, sd, cx, sx, ca, sa, cb, sb, return_kperp=return_kperp
    )


@broadcast_args
def _calc_inverse_type1(kx, ky, k_sq, k, cx, sx, cd, sd, beta0):
    kperp_expr = "sqrt(k_sq - kx**2 - ky**2)"
    alpha = ne.evaluate(
        "_DEGREES_PER_RADIAN * "
        f"arcsin((sx * ({kperp_expr}) - cx * (cd * kx + sd * ky)) / k)"
    )
    beta = ne.evaluate(
        "beta0 + _DEGREES_PER_RADIAN * "
        f"arctan2(sd * kx - cd * ky, sx * (cd * kx + sd * ky) + cx * ({kperp_expr}))"
    )
    return alpha[()], beta[()]


def _kconv_inverse_type1(
    kx, ky, kperp, kinetic_energy, delta=0.0, xi=0.0, xi0=0.0, beta0=0.0
):
    k_tot = _momentum_magnitude(kinetic_energy)
    cd, sd = _cos_sin(delta)
    cx, sx = _cos_sin(xi, xi0)
    if kperp is None:
        k_sq = k_tot**2
        k = k_tot
    else:
        k_sq = kx**2 + ky**2 + kperp**2
        k = np.sqrt(k_sq)  # total momentum inside sample

    return _calc_inverse_type1(kx, ky, k_sq, k, cx, sx, cd, sd, beta0)


@broadcast_args
def _calc_forward_type2(k_tot, cd, sd, cx, sx, ca, sa, cb, sb, *, return_kperp=False):
    kx = ne.evaluate(
        "k_tot * ((sd * sx + cd * sb * cx) * ca - (sd * cx - cd * sb * sx) * sa)"
    )
    ky = ne.evaluate(
        "k_tot * ((-cd * sx + sd * sb * cx) * ca + (cd * cx + sd * sb * sx) * sa)"
    )
    if return_kperp:
        return kx, ky, ne.evaluate("k_tot * cb * (cx * ca + sx * sa)")
    return kx, ky


def _kconv_forward_type2(
    alpha,
    beta,
    kinetic_energy,
    delta=0.0,
    xi=0.0,
    xi0=0.0,
    beta0=0.0,
    *,
    return_kperp=False,
):
    k_tot = _momentum_magnitude(kinetic_energy)
    cd, sd = _cos_sin(delta)
    cx, sx = _cos_sin(xi, xi0)
    ca, sa = _cos_sin(alpha)
    cb, sb = _cos_sin(beta, beta0)
    return _calc_forward_type2(
        k_tot, cd, sd, cx, sx, ca, sa, cb, sb, return_kperp=return_kperp
    )


@broadcast_args
def _calc_inverse_type2(kx, ky, k_sq, k, cx, sx, cd, sd, beta0):
    kperp_expr = "sqrt(k_sq - kx**2 - ky**2)"
    kproj_expr = "sqrt(k_sq - (sd * kx - cd * ky) ** 2)"
    alpha = ne.evaluate(
        "_DEGREES_PER_RADIAN * "
        f"arcsin((sx * ({kproj_expr}) - cx * (sd * kx - cd * ky)) / k)"
    )
    beta = ne.evaluate(
        f"beta0 + _DEGREES_PER_RADIAN * arctan2(cd * kx + sd * ky, {kperp_expr})"
    )
    return alpha[()], beta[()]


def _kconv_inverse_type2(
    kx, ky, kperp, kinetic_energy, delta=0.0, xi=0.0, xi0=0.0, beta0=0.0
):
    k_tot = _momentum_magnitude(kinetic_energy)
    cd, sd = _cos_sin(delta)
    cx, sx = _cos_sin(xi, xi0)
    if kperp is None:
        k_sq = k_tot**2
        k = k_tot
    else:
        k_sq = kx**2 + ky**2 + kperp**2
        k = np.sqrt(k_sq)  # total momentum inside sample

    return _calc_inverse_type2(kx, ky, k_sq, k, cx, sx, cd, sd, beta0)


@broadcast_args
def _calc_forward_type2_da(
    k_tot, cd, sd, cx, sx, cc, sc, ar, br, scab, cab, *, return_kperp=False
):
    kx = ne.evaluate(
        "k_tot * ((-br * cd * cx - ar * sd * cc + ar * cd * sx * sc) * scab"
        " + (sd * sc + cd * sx * cc) * cab)"
    )
    ky = ne.evaluate(
        "k_tot * ((-br * sd * cx + ar * cd * cc + ar * sd * sx * sc) * scab"
        " - (cd * sc - sd * sx * cc) * cab)"
    )
    if return_kperp:
        return (
            kx,
            ky,
            ne.evaluate("k_tot * ((br * sx + ar * cx * sc) * scab + cx * cc * cab)"),
        )
    return kx, ky


def _kconv_forward_type2_da(
    alpha,
    beta,
    kinetic_energy,
    delta=0.0,
    chi=0.0,
    chi0=0.0,
    xi=0.0,
    xi0=0.0,
    *,
    return_kperp=False,
):
    k_tot = _momentum_magnitude(kinetic_energy)
    cd, sd = _cos_sin(delta)
    cx, sx = _cos_sin(xi, xi0)
    cc, sc = _cos_sin(chi, chi0)
    ar = np.deg2rad(_geometry_value(alpha))
    br = np.deg2rad(_geometry_value(beta))
    absq = np.sqrt(ar**2 + br**2)
    scab, cab = _sinc(absq), np.cos(absq)

    return _calc_forward_type2_da(
        k_tot,
        cd,
        sd,
        cx,
        sx,
        cc,
        sc,
        ar,
        br,
        scab,
        cab,
        return_kperp=return_kperp,
    )


@broadcast_args
def _calc_inverse_type2_da(kx, ky, k_sq, k, cd, sd, cx, sx, cc, sc):
    kperp_expr = "sqrt(k_sq - kx**2 - ky**2)"
    t11_expr, t12_expr, t13_expr = "cx * cd", "cx * sd", "-sx"
    t21_expr, t22_expr, t23_expr = (
        "sc * sx * cd - cc * sd",
        "sc * sx * sd + cc * cd",
        "sc * cx",
    )
    t31_expr, t32_expr, t33_expr = (
        "cc * sx * cd + sc * sd",
        "cc * sx * sd - sc * cd",
        "cc * cx",
    )
    proj1_expr = (
        f"({t11_expr}) * kx + ({t12_expr}) * ky + ({t13_expr}) * ({kperp_expr})"
    )
    proj2_expr = (
        f"({t21_expr}) * kx + ({t22_expr}) * ky + ({t23_expr}) * ({kperp_expr})"
    )
    proj3_expr = (
        f"({t31_expr}) * kx + ({t32_expr}) * ky + ({t33_expr}) * ({kperp_expr})"
    )
    proj1 = ne.evaluate(proj1_expr)
    proj2 = ne.evaluate(proj2_expr)
    proj3 = ne.evaluate(proj3_expr)
    transverse = np.hypot(proj1, proj2)
    # atan2 retains small deflections that arccos loses near the analyzer axis.
    # The ratio tends to 1 / k on the forward axis; the backward axis is singular.
    with np.errstate(invalid="ignore", divide="ignore"):
        scale = np.divide(
            np.arctan2(transverse, proj3),
            transverse,
            out=np.where(proj3 > 0.0, 1.0 / k, np.nan),
            where=transverse != 0.0,
        )
    return np.rad2deg(scale * proj2), np.rad2deg(-scale * proj1)


def _kconv_inverse_type2_da(
    kx, ky, kperp, kinetic_energy, delta=0.0, chi=0.0, chi0=0.0, xi=0.0, xi0=0.0
):
    k_tot = _momentum_magnitude(kinetic_energy)
    cd, sd = _cos_sin(delta)
    cx, sx = _cos_sin(xi, xi0)
    cc, sc = _cos_sin(chi, chi0)

    if kperp is None:
        k_sq = k_tot**2
        k = k_tot
    else:
        k_sq = kx**2 + ky**2 + kperp**2
        k = np.sqrt(k_sq)

    return _calc_inverse_type2_da(kx, ky, k_sq, k, cd, sd, cx, sx, cc, sc)


def _kconv_forward_type1_da(
    alpha,
    beta,
    kinetic_energy,
    delta=0.0,
    chi=0.0,
    chi0=0.0,
    xi=0.0,
    xi0=0.0,
    *,
    return_kperp=False,
):
    return _kconv_forward_type2_da(
        -_geometry_value(beta),
        alpha,
        kinetic_energy,
        delta,
        chi,
        chi0,
        xi,
        xi0,
        return_kperp=return_kperp,
    )


def _kconv_inverse_type1_da(
    kx, ky, kperp, kinetic_energy, delta=0.0, chi=0.0, chi0=0.0, xi=0.0, xi0=0.0
):
    alpha, beta = _kconv_inverse_type2_da(
        kx, ky, kperp, kinetic_energy, delta, chi, chi0, xi, xi0
    )
    return beta, -alpha


def _fixed_beta_slit_coefficients(
    configuration: AxesConfiguration | int,
    beta,
    *,
    delta=0.0,
    xi=0.0,
    xi0=0.0,
    beta0=0.0,
):
    r"""Return the slit-axis coefficients for fixed-:math:`\beta` cuts.

    Parameters
    ----------
    configuration
        Experimental configuration. Only ``Type1`` and ``Type2`` are supported.
    beta
        Fixed mapping angle :math:`\beta` in degrees. This is the polar angle for
        ``Type1`` and the tilt angle for ``Type2``.
    delta
        Sample azimuth :math:`\delta` in degrees.
    xi
        Sample rotation :math:`\xi` in degrees. This is the tilt angle for
        ``Type1`` and the polar angle for ``Type2``.
    xi0
        Offset :math:`\xi_0` in degrees.
    beta0
        Offset :math:`\beta_0` in degrees.

    Returns
    -------
    tuple
        The coefficients :math:`A` and :math:`B` such that the slit-axis momentum is
        :math:`k_{\mathrm{slit}} = k (A \cos \alpha + B \sin \alpha)`. If any input is
        an :class:`xarray.DataArray`, the returned coefficients preserve its labeled
        broadcast dimensions.

    """
    configuration = AxesConfiguration(configuration)

    cd, sd = _cos_sin(delta)
    cb, sb = _cos_sin(beta, beta0)
    cx, sx = _cos_sin(xi, xi0)

    match configuration:  # pragma: no branch
        case AxesConfiguration.Type1:
            return sd * sb + cd * sx * cb, -cd * cx
        case AxesConfiguration.Type2:
            return -cd * sx + sd * sb * cx, cd * cx + sd * sb * sx
        case _:  # pragma: no cover - all normalized enum values are handled above
            raise InvalidConfigurationError(  # pragma: no cover
                configuration
            )


def _fixed_beta_other_axis_coefficients(
    configuration: AxesConfiguration | int,
    beta,
    *,
    delta=0.0,
    xi=0.0,
    xi0=0.0,
    beta0=0.0,
):
    r"""Return coefficients for the in-plane momentum perpendicular to the slit.

    The returned coefficients :math:`C` and :math:`D` satisfy

    .. math::

        k_{\mathrm{other}} = k (C \cos\alpha + D \sin\alpha)

    for fixed :math:`\beta`.
    """
    configuration = AxesConfiguration(configuration)

    cd, sd = _cos_sin(delta)
    cb, sb = _cos_sin(beta, beta0)
    cx, sx = _cos_sin(xi, xi0)

    match configuration:  # pragma: no branch
        case AxesConfiguration.Type1:
            return -cd * sb + sd * sx * cb, -sd * cx
        case AxesConfiguration.Type2:
            return sd * sx + cd * sb * cx, -sd * cx + cd * sb * sx
        case _:
            raise InvalidConfigurationError(  # pragma: no cover
                configuration
            )


@numba.extending.register_jitable(inline="always")
def _edge_tolerance(endpoint, neighbor, scale=1.0):
    """Bound roundoff at a measured endpoint by half the nearest interval."""
    tol = 64 * np.finfo(np.float64).eps * max(scale, abs(endpoint))
    return min(tol, 0.5 * abs(neighbor - endpoint))


def _restore_map_samples(values, axis, *, scale=1.0):
    """Correct roundoff in the inverse coordinates of one output block."""
    axis = np.asarray(axis, dtype=float)
    if axis.ndim != 1 or axis.size < 2:
        return values
    if axis[0] > axis[-1]:
        axis = axis[::-1]
    # The inverse owns these arrays. Restore samples before broadcasting them
    # over the remaining axes of the block.
    values = np.asarray(values, dtype=float, order="C")
    tol = 64 * np.finfo(float).eps * max(scale, abs(axis[0]), abs(axis[-1]))
    _kspace_inverse.restore_samples(values, tol, axis, mask_outside=False)
    return values


@numba.njit(cache=True, nogil=True)
def _interp_monotonic(source, values, target):
    """Broadcast independent curves and interpolate along the last axis."""
    shape = np.broadcast_shapes(source.shape[:-1], values.shape[:-1], target.shape[:-1])
    source = np.broadcast_to(source, shape + source.shape[-1:])
    values = np.broadcast_to(values, shape + values.shape[-1:])
    target = np.broadcast_to(target, shape + target.shape[-1:])
    out = np.empty(target.shape)
    for index in np.ndindex(shape):
        out[index] = _interp_monotonic_1d(source[index], values[index], target[index])
    return out


@numba.njit(cache=True, fastmath={"contract"})
def _interp_monotonic_1d(source_coord, source_values, target_coord) -> np.ndarray:
    """Invert a strictly monotonic curve without interpolating across gaps."""
    positions = np.flatnonzero(np.isfinite(source_coord) & np.isfinite(source_values))
    if positions.size == 0:
        return np.full(target_coord.shape, np.nan)
    source_coord = source_coord[positions]
    source_values = source_values[positions]
    scale = max(1.0, abs(source_coord[0]), abs(source_coord[-1]))
    roundoff = 64 * np.finfo(np.float64).eps * scale
    if positions.size == 1:
        return np.where(
            np.abs(target_coord - source_coord[0]) <= roundoff, source_values[0], np.nan
        )

    dif = np.diff(source_coord)
    tol = 1e-12
    if not (np.all(dif > 0) or np.all(dif < 0)):
        if np.all(np.abs(dif) <= tol):
            raise ValueError(
                "Exact cut conversion is ill-defined because the exact sampled "
                "source curve is effectively constant over the measured interval."
                + _EXACT_CUT_METADATA_HINT
            )
        if not (np.all(dif >= -tol) or np.all(dif <= tol)):
            raise ValueError(
                "Exact cut conversion is not invertible because the exact sampled "
                "source curve turns around over the measured interval."
                + _EXACT_CUT_METADATA_HINT
            )
        raise ValueError(
            "Exact cut conversion is ill-defined because the exact sampled source "
            "curve is not strictly monotonic over the measured interval."
            + _EXACT_CUT_METADATA_HINT
        )

    if source_coord[0] > source_coord[-1]:
        positions = positions[::-1]
        source_coord = source_coord[::-1]
        source_values = source_values[::-1]

    low, high = source_coord[0], source_coord[-1]
    low_tol = _edge_tolerance(low, source_coord[1])
    high_tol = _edge_tolerance(high, source_coord[-2])
    result = np.full(target_coord.shape, np.nan)
    j = 1
    for i, x in enumerate(target_coord):
        if not low < x < high:
            if 0 <= low - x <= low_tol:
                result[i] = source_values[0]
            elif 0 <= x - high <= high_tol:
                result[i] = source_values[-1]
            continue

        # Consecutive targets usually fall in the same or an adjacent interval.
        if x > source_coord[j]:
            j += 1
        elif x < source_coord[j - 1]:
            j -= 1
        if not source_coord[j - 1] <= x <= source_coord[j]:
            j = np.searchsorted(source_coord, x)

        # Recover measured samples before testing for a gap. An interpolated
        # value requires two consecutive frames with valid geometry.
        left, right = source_coord[j - 1], source_coord[j]
        nearest = j - 1 if x - left < right - x else j
        distance = abs(x - source_coord[nearest])
        if distance == 0.0 or distance <= roundoff < 0.5 * (right - left):
            result[i] = source_values[nearest]
        elif abs(positions[j] - positions[j - 1]) == 1:
            slope = (source_values[j] - source_values[j - 1]) / (right - left)
            result[i] = source_values[j - 1] + slope * (x - left)
    return result


def _exact_1d_coord(
    values,
    *,
    name: str,
    default_dim: str,
    context: str,
) -> xarray.DataArray:
    if not isinstance(values, xarray.DataArray):
        values = np.asarray(values, dtype=float)
    if values.ndim != 1:
        raise ValueError(f"`{name}` must be one-dimensional for {context}.")
    if isinstance(values, xarray.DataArray):
        return values
    return xarray.DataArray(values, dims=default_dim)


def _slit_target(values, configuration, *, photon=False) -> xarray.DataArray:
    """Keep labelled targets intact and name the axes of positional grids."""
    axis = _slit_axis_name(configuration)
    analytic = not photon and configuration in (
        AxesConfiguration.Type1,
        AxesConfiguration.Type2,
    )
    if isinstance(values, xarray.DataArray):
        if not analytic and values.ndim > 1 and axis not in values.dims:
            raise ValueError(
                "`slit_momentum` must be one-dimensional or contain the slit-axis "
                f"target dimension {axis!r}."
            )
        return values

    values = np.asarray(values, dtype=float)
    name = "slit_momentum" if analytic else f"{axis}_target"
    dims = (
        (axis,)
        if values.ndim == 1
        else tuple(f"_{name}_dim_{i}" for i in range(values.ndim))
    )
    return xarray.DataArray(values, dims=dims)


def _fixed_beta_other_axis_momentum(
    alpha,
    beta,
    kinetic_energy,
    configuration: AxesConfiguration | int,
    *,
    delta=0.0,
    xi=0.0,
    xi0=0.0,
    beta0=0.0,
):
    r"""Return the in-plane momentum perpendicular to the slit for fixed-:math:`\beta`.

    This evaluates

    .. math::

        k_{\mathrm{other}} = k (C \cos\alpha + D \sin\alpha)

    using the exact type-I/type-II coefficients for fixed-:math:`\beta` slit cuts.
    Inputs may be NumPy arrays or :class:`xarray.DataArray` objects; labeled
    broadcasting is preserved when available.
    """
    C, D = _fixed_beta_other_axis_coefficients(
        configuration, beta, delta=delta, xi=xi, xi0=xi0, beta0=beta0
    )
    k_tot = _momentum_magnitude(kinetic_energy)
    ca, sa = _cos_sin(alpha)
    return k_tot * (C * ca + D * sa)


def _exact_other_axis_momentum(
    alpha,
    beta,
    kinetic_energy,
    configuration: AxesConfiguration | int,
    *,
    delta=0.0,
    chi=0.0,
    chi0=0.0,
    xi=0.0,
    xi0=0.0,
    beta0=0.0,
):
    """Return the carried in-plane momentum perpendicular to the slit for exact cuts."""
    configuration = _normalize_configuration(configuration)
    match configuration:  # pragma: no branch
        case AxesConfiguration.Type1 | AxesConfiguration.Type2:
            return _fixed_beta_other_axis_momentum(
                alpha,
                beta,
                kinetic_energy,
                configuration,
                delta=delta,
                xi=xi,
                xi0=xi0,
                beta0=beta0,
            )
        case AxesConfiguration.Type1DA | AxesConfiguration.Type2DA:
            kx, ky = get_kconv_forward(configuration)(
                alpha,
                beta,
                kinetic_energy,
                delta=delta,
                chi=chi,
                chi0=chi0,
                xi=xi,
                xi0=xi0,
            )
            return ky if configuration == AxesConfiguration.Type1DA else kx
        case _:
            raise InvalidConfigurationError(  # pragma: no cover
                configuration
            )
