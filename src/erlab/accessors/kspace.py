"""Defines an accessor for momentum conversion related utilities."""

__all__ = ["AngleScaleView", "IncompleteDataError", "MomentumAccessor", "OffsetView"]

import functools
import itertools
import math
import time
import typing
from collections.abc import ItemsView, Iterable, Iterator, Mapping

import lazy_loader as _lazy
import numpy as np
import numpy.typing as npt
import xarray as xr

import erlab
from erlab.accessors.utils import ERLabDataArrayAccessor
from erlab.constants import AxesConfiguration

dask = _lazy.load("dask")

_ANGLE_SCALE_KEYS = ("alpha", "beta")
_Coordinate = typing.TypeVar("_Coordinate", xr.DataArray, np.ndarray)
# Soft budget for the inverse coordinates and interpolation temporaries.
_MAP_BLOCK_BYTES = 32 * 1024**2
_KZ_ROOT_ATOL = 1e-12


def _bytes_per_point(
    interp: "erlab.analysis.interpolate.FastInterpolator", *, has_hv: bool
) -> int:
    """Estimate peak block storage, excluding the source and final output."""
    ndim = len(interp.grid)
    if interp.method == "linear":
        if interp._fast_linear_grid:
            # The compiled kernel uses scalar weights. The angular inverse
            # peaks at eight float64 arrays, plus momentum and energy for hv.
            return 96 if has_hv else 64
        # Allow six 8-byte arrays per axis for coordinates, indices, distances
        # and shifted values, plus 48 bytes for masks and corner products.
        return 48 * ndim + 48
    if interp.method == "nearest":
        # SciPy selects one index per axis without computing corner products.
        return 40 * ndim + 16
    if interp.method == "pchip":
        # SciPy evaluates the last axis for every query before reducing the
        # other source axes. The intermediate holds one float64 per remaining cell.
        return 96 + 8 * math.prod(len(axis) for axis in interp.grid[:-1])
    if interp.method in ("slinear", "cubic", "quintic"):
        # Coefficients are fitted once, before processing the blocks.
        return 96
    # Retain the previous block sizes for legacy methods.
    return 256 if ndim == 4 else 64


def _output_blocks(
    shape: tuple[int, ...], bytes_per_point: int
) -> Iterator[tuple[slice, ...]]:
    """Split the target grid, keeping trailing dimensions contiguous when possible."""
    remaining = _MAP_BLOCK_BYTES // bytes_per_point
    steps = [1] * len(shape)
    for i in reversed(range(len(shape))):
        steps[i] = max(1, min(shape[i], remaining))
        remaining //= steps[i]
    starts = (range(0, n, step) for n, step in zip(shape, steps, strict=True))
    for first in itertools.product(*starts):
        yield tuple(
            slice(start, start + step) for start, step in zip(first, steps, strict=True)
        )


def _restore_linear_samples(interp, samples, result) -> None:
    """Recover missing SciPy results using only corners with nonzero weight."""
    missing = np.isnan(result)
    if not missing.any():
        return
    # Most missing points are outside the measured grid.
    for axis, query in zip(interp.grid, samples, strict=True):
        missing &= (query >= axis[0]) & (query <= axis[-1])
        if not missing.any():
            return

    # At a measured coordinate both ends of the interval are the same sample.
    # This avoids 0 * NaN even when other axes need interpolation.
    intervals = []
    for axis, query in zip(interp.grid, samples, strict=True):
        x = query[missing]
        hi = np.searchsorted(axis, x)
        lo = hi - (axis[hi] != x)
        weight = (x - axis[lo]) / np.where(lo == hi, 1.0, axis[hi] - axis[lo])
        intervals.append(((lo, 1.0 - weight), (hi, weight)))
    total = np.zeros(np.count_nonzero(missing), dtype=result.dtype)
    for corner in itertools.product(*intervals):
        indices, weights = zip(*corner, strict=True)
        total += interp.values[indices] * math.prod(weights)
    result[missing] = total


class _Energies(typing.NamedTuple):
    """Binding and kinetic energies on the original measurement grid."""

    binding: xr.DataArray
    kinetic: xr.DataArray
    kinetic_input: bool


def _persist_coords(data: xr.DataArray, *, detector_angles: bool) -> xr.DataArray:
    """Read shared angle and energy coordinates once without loading intensity."""
    names = ["hv", "eV", "xi"]
    if "chi" in data.kspace._valid_offset_keys:
        names.append("chi")
    if detector_angles:
        names.extend(("alpha", "beta"))
    coords = data.coords.variables
    lazy = {
        name: coords[name].data
        for name in names
        if name in coords and coords[name].chunks is not None
    }
    if lazy:
        # Keep the chunks local to this conversion and preserve unindexed coordinates.
        data = data.copy(deep=False)
        for name, values in zip(lazy, dask.persist(*lazy.values()), strict=True):
            data.coords[name].data = values
    return data


def _scan_setting(
    value: xr.Variable, output: xr.DataArray
) -> tuple[xr.Variable, xr.Variable]:
    """Get the first value and the scans where it describes every measured point."""
    replaced = [d for d in value.dims if d not in output.dims]
    first = value.isel(dict.fromkeys(replaced, 0))
    equal = (value == first) | (value.isnull() & first.isnull())
    return first, equal.all(replaced)


class IncompleteDataError(ValueError):
    """Raised when the data is not in the expected format for momentum conversion.

    See :ref:`conventions <data-conventions>` for required data attributes and
    coordinates.
    """

    def __init__(
        self,
        kind: typing.Literal["attr", "coord"],
        name: str,
        *,
        context: str = "momentum conversion",
    ) -> None:
        super().__init__(self._make_message(kind, name, context=context))

    @staticmethod
    def _make_message(
        kind: typing.Literal["attr", "coord"],
        name: str,
        *,
        context: str = "momentum conversion",
    ) -> str:
        kind_str = "Attribute" if kind == "attr" else "Coordinate"
        return f"{kind_str} '{name}' is required for {context}."


def _validate_angle_scale(value: float, name: str) -> float:
    scale = np.asarray(value, dtype=float)
    if scale.ndim != 0 or not np.isfinite(scale) or scale <= 0:
        raise ValueError(f"`{name}` must be a finite positive scalar.")
    return float(scale)


def _kxy_components(
    slit_axis: typing.Literal["kx", "ky"],
    slit_momentum,
    other_momentum,
) -> tuple[float | np.ndarray, float | np.ndarray]:
    return (
        (slit_momentum, other_momentum)
        if slit_axis == "kx"
        else (other_momentum, slit_momentum)
    )


def _hv_to_kz_root_candidates_1d(
    kz_grid: np.ndarray, residual: np.ndarray
) -> np.ndarray:
    """Find distinct roots along an ordered curve, keeping gaps between samples."""
    exact = np.abs(residual) <= _KZ_ROOT_ATOL
    candidates: list[float] = []

    exact_idx = np.flatnonzero(exact)
    if exact_idx.size:
        # Count a measured root only once, even if its residual has a sign.
        residual = np.where(exact, 0.0, residual)
        split_idx = np.flatnonzero(np.diff(exact_idx) != 1) + 1
        candidates.extend(
            float(np.mean(kz_grid[group])) for group in np.split(exact_idx, split_idx)
        )

    brackets = np.flatnonzero(
        ((residual[:-1] < 0.0) & (residual[1:] > 0.0))
        | ((residual[:-1] > 0.0) & (residual[1:] < 0.0))
    )
    for i0 in brackets:
        kz0, kz1 = kz_grid[int(i0)], kz_grid[int(i0) + 1]
        f0, f1 = residual[int(i0)], residual[int(i0) + 1]
        candidates.append(float(kz0 - f0 * (kz1 - kz0) / (f1 - f0)))
    return np.asarray(candidates, dtype=float)


def _solve_hv_to_kz_roots_2d(
    kz_grid: np.ndarray,
    other_momentum: np.ndarray,
    kinetic_energy,
    slit_momentum: np.ndarray,
    direct: bool,
    *,
    inner_potential: float,
    slit_axis: typing.Literal["kx", "ky"],
) -> np.ndarray:
    kz_grid = np.asarray(kz_grid, dtype=float)
    other_momentum = np.asarray(other_momentum, dtype=float)
    slit_momentum = np.asarray(slit_momentum, dtype=float)

    kx, ky = _kxy_components(slit_axis, slit_momentum[:, None], other_momentum)
    predicted = erlab.analysis.kspace.kz_func(kinetic_energy, inner_potential, kx, ky)
    valid = (
        np.isfinite(other_momentum)
        & np.isfinite(kinetic_energy)
        & np.isfinite(slit_momentum[:, None])
    )
    predicted[~valid] = np.nan
    fixed = None
    if direct and kz_grid.size:
        fixed = np.all(other_momentum == 0.0, axis=1) & np.all(
            kinetic_energy == kinetic_energy[:, :1], axis=1
        )
        if fixed.all():
            return predicted[:, 0]
        fixed &= np.isfinite(predicted[:, 0])

    # Keep gaps in momentum order. Only adjacent samples can bracket a root.
    order = np.argsort(kz_grid)
    residual = predicted - kz_grid
    residual[:, ~np.isfinite(kz_grid)] = np.nan
    grid = kz_grid[order]
    candidates = [
        predicted[i, :1]
        if fixed is not None and fixed[i]
        else _hv_to_kz_root_candidates_1d(grid, row)
        for i, row in enumerate(residual[:, order])
    ]
    roots = np.full(slit_momentum.shape, np.nan, dtype=float)
    unique_indices = [i for i, values in enumerate(candidates) if values.size == 1]
    if not unique_indices:
        return roots

    center = (slit_momentum.size - 1) / 2.0
    seed = min(unique_indices, key=lambda i: abs(i - center))
    roots[seed] = candidates[seed][0]

    def _propagate(indices: range) -> None:
        ref = roots[seed]
        for i in indices:
            values = candidates[i]
            if values.size == 0:
                continue
            if values.size == 1 or not np.isfinite(ref):
                roots[i] = values[0]
            else:
                roots[i] = values[np.argmin(np.abs(values - ref))]
            ref = roots[i]

    _propagate(range(seed + 1, slit_momentum.size))
    _propagate(range(seed - 1, -1, -1))

    return roots


def _only_angles(method):
    """Decorate methods that require data to be in angle space.

    Ensures the data is in angle space before executing the decorated method.

    If the data is not in angle space (i.e., if "kx" or "ky" dimensions are present), a
    `ValueError` is raised.
    """

    def wrapper(method):
        @functools.wraps(method)
        def _impl(self, *args, **kwargs):
            if "kx" in self._obj.dims or "ky" in self._obj.dims:
                raise ValueError(
                    f"`{method.__name__}` cannot be called for data in momentum space."
                )
            return method(self, *args, **kwargs)

        return _impl

    return wrapper(method)


def _only_momentum(method):
    """Decorate methods that require data to be in momentum space.

    Ensure the data is in momentum space before executing the decorated method.

    If the data is not in momentum space (i.e., if "kx" nor "ky" dimensions are
    present), a `ValueError` is raised.
    """

    def wrapper(method):
        @functools.wraps(method)
        def _impl(self, *args, **kwargs):
            if not ("kx" in self._obj.dims or "ky" in self._obj.dims):
                raise ValueError(
                    f"`{method.__name__}` cannot be called for data in angle space."
                )
            return method(self, *args, **kwargs)

        return _impl

    return wrapper(method)


class OffsetView:
    r"""A class representing an offset view for an `xarray.DataArray`.

    This class provides a convenient way to access and manipulate angle offsets
    associated with the given data.

    Parameters
    ----------
    xarray_obj
        The `xarray.DataArray` for which the offset view is created.

    Methods
    -------
    __len__() -> int:
        Returns the number of valid offset keys.

    __iter__() -> Iterator[str, float]:
        Returns an iterator over the valid offset keys and their corresponding values.

    __getitem__(key: str) -> float:
        Returns the offset value associated with the given key.

    __setitem__(key: str, value: float) -> None:
        Sets the offset value for the given key.

    __eq__(other: object) -> bool:
        Compares the offset view with another object for equality. `True` if the
        dictionary representation is equal, `False` otherwise.

    __repr__() -> str:
        Returns a string representation of the offset view.

    _repr_html_() -> str:
        Returns an HTML representation of the offset view.
    """

    def __init__(self, xarray_obj: xr.DataArray) -> None:
        self._obj = xarray_obj

    def __iter__(self) -> Iterator[tuple[str, float]]:
        for key in self._obj.kspace._valid_offset_keys:
            yield key, self.__getitem__(key)

    def __getitem__(self, key: str) -> float:
        if key in self._obj.kspace._valid_offset_keys:
            offset_key: str = key + "_offset"
            if offset_key in self._obj.attrs:
                return float(self._obj.attrs[offset_key])

            # If the offset key is not found, return the default value (0.0) This is to
            # ensure that the offset view always has a value for the key even if it
            # hasn't been set yet.
            return 0.0

        raise KeyError(
            f"Invalid offset key `{key}` for experimental configuration "
            f"{self._obj.kspace.configuration}"
        )

    def __setitem__(self, key: str, value: float) -> None:
        if key in self._obj.kspace._valid_offset_keys:
            self._obj.attrs[key + "_offset"] = float(value)
        else:
            raise KeyError(
                f"Invalid offset key '{key}' for experimental configuration "
                f"{self._obj.kspace.configuration}. Valid keys are: "
                f"{self._obj.kspace._valid_offset_keys}."
            )

    def __eq__(self, other: object) -> bool:
        if isinstance(other, Mapping):
            return dict(self) == dict(other)
        return False

    def _normal_emission_angles(self) -> tuple[float, float] | None:
        try:
            alpha, beta = self._obj.kspace._normal_emission_angles()
        except (IncompleteDataError, TypeError, ValueError):
            return None
        if np.isclose(alpha, 0):
            alpha = 0.0
        if np.isclose(beta, 0):
            beta = 0.0
        return alpha, beta

    def __repr__(self) -> str:
        offsets_repr = dict(self).__repr__()
        normal = self._normal_emission_angles()
        if normal is None:
            return offsets_repr
        alpha, beta = normal
        return f"{offsets_repr}\nnormal emission: alpha={alpha}, beta={beta}"

    def _repr_html_(self) -> str:
        rows: list[tuple[str, str]] = [(k, str(v)) for k, v in self.items()]
        normal = self._normal_emission_angles()
        if normal is not None:
            rows.extend(
                [
                    ("normal alpha", str(normal[0])),
                    ("normal beta", str(normal[1])),
                ]
            )
        return erlab.utils.formatting.format_html_table(rows, header_cols=1)

    def update(
        self,
        other: Mapping[str, float] | Iterable[tuple[str, float]] | None = None,
        **kwargs,
    ) -> typing.Self:
        """Update the offset view with the provided key-value pairs."""
        if other is not None:
            for k, v in other.items() if isinstance(other, Mapping) else other:
                self[str(k)] = v
        for k, v in kwargs.items():
            self[k] = v
        return self

    def items(self) -> ItemsView[str, float]:
        """Return a view of the offset view as a list of (key, value) pairs."""
        return dict(self).items()

    def reset(self) -> typing.Self:
        """Reset all angle offsets."""
        for k in self._obj.kspace._valid_offset_keys:
            offset_key: str = k + "_offset"
            if offset_key in self._obj.attrs:
                del self._obj.attrs[offset_key]
        return self


class AngleScaleView:
    r"""A view of angle-scale compensation factors for momentum conversion.

    The scale factors compensate extrinsic warping in the stored angle coordinates.
    Missing scale attributes default to ``1.0``. Momentum conversion uses ``raw angle *
    scale`` for each axis.
    """

    def __init__(self, xarray_obj: xr.DataArray) -> None:
        self._obj = xarray_obj

    def __iter__(self) -> Iterator[tuple[str, float]]:
        for key in _ANGLE_SCALE_KEYS:
            yield key, self.__getitem__(key)

    def __getitem__(self, key: str) -> float:
        if key not in _ANGLE_SCALE_KEYS:
            raise KeyError(
                f"Invalid angle scale key `{key}`. Valid keys are: {_ANGLE_SCALE_KEYS}."
            )
        attr_key = f"{key}_scale"
        if attr_key not in self._obj.attrs:
            return 1.0
        return _validate_angle_scale(self._obj.attrs[attr_key], attr_key)

    def __setitem__(self, key: str, value: float) -> None:
        if key not in _ANGLE_SCALE_KEYS:
            raise KeyError(
                f"Invalid angle scale key '{key}'. Valid keys are: {_ANGLE_SCALE_KEYS}."
            )
        self._obj.attrs[f"{key}_scale"] = _validate_angle_scale(value, f"{key}_scale")

    def __eq__(self, other: object) -> bool:
        if isinstance(other, Mapping):
            return dict(self) == dict(other)
        return False

    def __repr__(self) -> str:
        return dict(self).__repr__()

    def _repr_html_(self) -> str:
        return erlab.utils.formatting.format_html_table(
            [(k, str(v)) for k, v in self.items()], header_cols=1
        )

    def update(
        self,
        other: Mapping[str, float] | Iterable[tuple[str, float]] | None = None,
        **kwargs,
    ) -> typing.Self:
        """Update angle-scale compensation factors."""
        if other is not None:
            for k, v in other.items() if isinstance(other, Mapping) else other:
                self[str(k)] = v
        for k, v in kwargs.items():
            self[k] = v
        return self

    def items(self) -> ItemsView[str, float]:
        """Return a view of angle-scale factors as key-value pairs."""
        return dict(self).items()

    def reset(self) -> typing.Self:
        """Reset all angle-scale compensation factors."""
        for key in _ANGLE_SCALE_KEYS:
            attr_key = f"{key}_scale"
            if attr_key in self._obj.attrs:
                del self._obj.attrs[attr_key]
        return self


@xr.register_dataarray_accessor("kspace")
class MomentumAccessor(ERLabDataArrayAccessor):
    """`xarray.DataArray.kspace` accessor for momentum conversion related utilities.

    This class provides convenient access to various momentum-related properties of a
    data object. It allows getting and setting properties such as configuration, inner
    potential, work function, angle resolution, slit axis, momentum axes, angle
    parameters, and offsets.

    """

    @property
    def configuration(self) -> AxesConfiguration:
        """Experimental configuration.

        For data loaded with a properly implemented data loader plugin, the
        configuration attribute is automatically set upon loading. If the configuration
        is missing, the attributes of the data may have been lost since loading due to
        averaging or other operations. In such cases, try to reload the data after
        setting ``xr.set_options(keep_attrs='True')``.

        See :class:`erlab.constants.AxesConfiguration` for possible configurations.

        Data from some ARPES setups may have a dynamic configuration that changes per
        data. In such cases, the configuration should be converted with
        :meth:`xarray.DataArray.kspace.as_configuration`.
        """
        if "configuration" not in self._obj.attrs:
            raise IncompleteDataError("attr", "configuration")

        return AxesConfiguration(int(self._obj.attrs["configuration"]))

    @configuration.setter
    def configuration(self, value: AxesConfiguration | int) -> None:
        if "configuration" in self._obj.attrs:
            raise AttributeError(
                "Configuration is already set. To modify the experimental "
                "configuration, use `DataArray.kspace.as_configuration`."
            )
        self._obj.attrs["configuration"] = int(value)

    @property
    def inner_potential(self) -> float:
        """Inner potential of the sample in eV.

        The inner potential is stored in the ``inner_potential`` attribute of the data.
        If the inner potential is not set, a warning is issued and a default value of
        10.0 eV is assumed.

        Note
        ----
        This property provides a setter method that takes a float value and sets the
        data attribute accordingly.

        Example
        -------
        >>> data.kspace.inner_potential = 13.0
        >>> data.kspace.inner_potential
        13.0
        """
        if "inner_potential" in self._obj.attrs:
            return float(self._obj.attrs["inner_potential"])
        erlab.utils.misc.emit_user_level_warning(
            "Inner potential not found in data attributes, assuming 10 eV"
        )
        return 10.0

    @inner_potential.setter
    def inner_potential(self, value: float) -> None:
        self._obj.attrs["inner_potential"] = float(value)

    @property
    def analyzer_work_function(self) -> float:
        """Analyzer work function in eV, used for kinetic-to-binding-energy conversion.

        Reads the ``analyzer_work_function`` data attribute. If it is absent, reads the
        legacy ``sample_workfunction`` attribute as the analyzer work function. If
        neither attribute is present, issues a warning and assumes 4.5 eV.

        Setting this property writes the ``analyzer_work_function`` attribute.

        Example
        -------
        >>> data.kspace.analyzer_work_function = 4.5
        >>> data.kspace.analyzer_work_function
        4.5
        """
        if "analyzer_work_function" in self._obj.attrs:
            return float(self._obj.attrs["analyzer_work_function"])
        if "sample_workfunction" in self._obj.attrs:
            return float(self._obj.attrs["sample_workfunction"])
        erlab.utils.misc.emit_user_level_warning(
            "Analyzer work function not found in data attributes, assuming 4.5 eV"
        )
        return 4.5

    @analyzer_work_function.setter
    def analyzer_work_function(self, value: float) -> None:
        self._obj.attrs["analyzer_work_function"] = float(value)

    @property
    def sample_work_function(self) -> float:
        """Sample surface work function in eV.

        Read or set the ``sample_work_function`` data attribute, which is optional
        metadata that is unused. This value is independent of
        :attr:`analyzer_work_function`. In the future, this value may be used in
        momentum conversion that assumes an effective bias voltage between the sample
        and analyzer due to the work function difference.

        Example
        -------
        >>> data.kspace.sample_work_function = 4.8
        >>> data.kspace.sample_work_function
        4.8
        """
        if "sample_work_function" not in self._obj.attrs:
            raise IncompleteDataError(
                "attr",
                "sample_work_function",
                context="reading the sample work function",
            )
        return float(self._obj.attrs["sample_work_function"])

    @sample_work_function.setter
    def sample_work_function(self, value: float) -> None:
        self._obj.attrs["sample_work_function"] = float(value)

    @property
    def work_function(self) -> float:
        """Shorthand for :attr:`analyzer_work_function`."""
        return self.analyzer_work_function

    @work_function.setter
    def work_function(self, value: float) -> None:
        self.analyzer_work_function = value

    @property
    def angle_resolution(self) -> float:
        """Retrieve the angular resolution of the data in degrees.

        Checks for the ``angle_resolution`` attribute of the data. If not found, a
        default value of 0.1° is silently assumed.

        This property is used in `best_kp_resolution` upon estimating momentum step
        sizes through `estimate_resolution`.

        Note
        ----
        This property provides a setter method that takes a float value and sets the
        data attribute accordingly.

        Example
        -------
        >>> data.kspace.angle_resolution = 0.05
        >>> data.kspace.angle_resolution
        0.05

        """
        try:
            return float(self._obj.attrs["angle_resolution"])
        except KeyError:
            # erlab.utils.misc.emit_user_level_warning(
            #     "Angle resolution not found in data attributes, assuming 0.1 degrees"
            # )
            return 0.1

    @angle_resolution.setter
    def angle_resolution(self, value: float) -> None:
        self._obj.attrs["angle_resolution"] = float(value)

    @property
    def angle_scales(self) -> AngleScaleView:
        """Angle-scale compensation factors used in momentum conversion.

        The mapping has ``"alpha"`` and ``"beta"`` keys. Values are stored in the
        DataArray attributes ``alpha_scale`` and ``beta_scale`` and must be finite
        positive scalars. Use these factors sparingly to compensate known extrinsic
        angle-coordinate warping.
        """
        if not hasattr(self, "_anglescaleview"):
            self._anglescaleview = AngleScaleView(self._obj)
        return self._anglescaleview

    @angle_scales.setter
    def angle_scales(self, scales: Mapping[str, float]) -> None:
        if not hasattr(self, "_anglescaleview"):
            self._anglescaleview = AngleScaleView(self._obj)

        self._anglescaleview.reset()
        self._anglescaleview.update(scales)

    @property
    def alpha_scale(self) -> float:
        """Alpha-axis scale compensation factor.

        .. versionadded:: 3.24.0
        """
        return self.angle_scales["alpha"]

    @alpha_scale.setter
    def alpha_scale(self, value: float) -> None:
        self.angle_scales["alpha"] = value

    @property
    def beta_scale(self) -> float:
        """Beta-axis scale compensation factor.

        .. versionadded:: 3.24.0
        """
        return self.angle_scales["beta"]

    @beta_scale.setter
    def beta_scale(self, value: float) -> None:
        self.angle_scales["beta"] = value

    @property
    def slit_axis(self) -> typing.Literal["kx", "ky"]:
        """Momentum axis parallel to the analyzer slit.

        Returns
        -------
        str
            Returns ``'kx'`` for type 1 configurations, ``'ky'`` otherwise.
        """
        match self.configuration:
            case AxesConfiguration.Type1 | AxesConfiguration.Type1DA:
                return "kx"
            case _:
                return "ky"

    @property
    def other_axis(self) -> typing.Literal["kx", "ky"]:
        """Momentum axis perpendicular to the analyzer slit.

        Returns
        -------
        str
            Returns ``'ky'`` for type 1 configurations, ``'kx'`` otherwise.
        """
        match self.configuration:
            case AxesConfiguration.Type1 | AxesConfiguration.Type1DA:
                return "ky"
            case _:
                return "kx"

    @property
    @_only_angles
    def momentum_axes(self) -> tuple[typing.Literal["kx", "ky", "kz"], ...]:
        """Momentum axes of the data after conversion.

        Returns
        -------
        tuple
            For angular maps, returns ``'kx'`` and ``'ky'``, with ``'kz'`` added for
            photon-energy-dependent maps. For cuts, returns the slit axis, with
            ``'kz'`` added for photon-energy-dependent cuts.

        """
        axes: tuple[typing.Literal["kx", "ky", "kz"], ...] = (
            ("kx", "ky") if self._has_beta_axis else (self.slit_axis,)
        )
        return (*axes, "kz") if self._has_hv else axes

    @property
    def angle_params(self) -> dict[str, float]:
        """Parameters passed to :func:`erlab.analysis.kspace.get_kconv_func`."""
        if "xi" not in self._obj.coords:
            raise IncompleteDataError("coord", "xi")

        params = {
            "delta": self.offsets["delta"],
            "xi": float(self._obj["xi"].values),
            "xi0": self.offsets["xi"],
        }
        match self.configuration:
            case AxesConfiguration.Type1 | AxesConfiguration.Type2:
                params["beta0"] = self.offsets["beta"]
            case _:
                if "chi" not in self._obj.coords:
                    raise IncompleteDataError("coord", "chi")
                params["chi"] = float(self._obj["chi"].values)
                params["chi0"] = self.offsets["chi"]

        return params

    @property
    @_only_angles
    def _raw_alpha(self) -> xr.DataArray:
        if "alpha" not in self._obj.coords:
            raise IncompleteDataError("coord", "alpha")
        return self._obj.alpha

    @property
    @_only_angles
    def _raw_beta(self) -> xr.DataArray:
        if "beta" not in self._obj.coords:
            raise IncompleteDataError("coord", "beta")
        return self._obj.beta

    def _scaled_angle_coord(
        self,
        axis: typing.Literal["alpha", "beta"],
        coord: _Coordinate,
    ) -> _Coordinate:
        coord = erlab.analysis.kspace._geometry_value(coord)
        scale = self.angle_scales[axis]
        if np.isclose(scale, 1.0):
            return coord
        return coord * scale

    @property
    @_only_angles
    def _alpha(self) -> xr.DataArray:
        return self._scaled_angle_coord("alpha", self._raw_alpha)

    @property
    @_only_angles
    def _beta(self) -> xr.DataArray:
        return self._scaled_angle_coord("beta", self._raw_beta)

    @property
    def _hv(self) -> xr.DataArray:
        if "hv" not in self._obj.coords:
            raise IncompleteDataError("coord", "hv")
        return self._obj.hv

    @property
    def _is_energy_kinetic(self) -> bool:
        """Check if the measured energy axis is in kinetic energy."""
        # If scalar, may be a constant energy contour above EF
        values = np.asarray(self._obj.eV.values, dtype=float)
        finite = values[np.isfinite(values)]
        return values.size > 1 and finite.size > 0 and np.min(finite) > 0.0

    def _energies(self, *, context: str | None = None) -> _Energies:
        """Calculate both energy scales before relabelling the intensity."""
        if "eV" not in self._obj.coords:
            raise IncompleteDataError("coord", "eV")
        offset = (
            erlab.analysis.kspace._geometry_value(self._hv)
            - self.analyzer_work_function
        )
        binding = self._obj.eV
        kinetic_input = self._is_energy_kinetic
        if kinetic_input:
            if self._has_hv:
                raise ValueError(
                    "Energy axis of photon energy dependent data must be in "
                    "binding energy."
                )
            binding = erlab.analysis.kspace._geometry_value(binding) - offset.squeeze(
                drop=True
            )
            erlab.utils.misc.emit_user_level_warning(
                "The energy axis seems to be in terms of kinetic energy, "
                "attempting conversion to binding energy."
            )
            binding.attrs = self._obj.eV.attrs
            if "long_name" in binding.attrs:
                binding.attrs["long_name"] = "Binding energy"
        kinetic = offset + binding
        if context is not None:
            self._check_kinetic_energy(context=context, kinetic_energy=kinetic)
        return _Energies(binding, kinetic, kinetic_input)

    @property
    def _binding_energy(self) -> xr.DataArray:
        return self._energies().binding

    @property
    def _kinetic_energy(self) -> xr.DataArray:
        return self._energies().kinetic

    @staticmethod
    def _finite_minmax(values: np.ndarray) -> tuple[float, float]:
        finite_mask = np.isfinite(values)
        if not np.any(finite_mask):
            return float("nan"), float("nan")
        return (
            float(np.min(values, where=finite_mask, initial=np.inf)),
            float(np.max(values, where=finite_mask, initial=-np.inf)),
        )

    @staticmethod
    def _require_finite_scalar(value: float, name: str) -> float:
        scalar = np.asarray(value, dtype=float)
        if scalar.ndim != 0 or not np.isfinite(scalar):
            raise ValueError(f"`{name}` must be a finite scalar.")
        return float(scalar)

    def _check_kinetic_energy(
        self,
        *,
        context: str,
        kinetic_energy: xr.DataArray | np.ndarray | float | None = None,
        photon_energy: xr.DataArray | np.ndarray | float | None = None,
        raise_on_violation: bool = True,
    ) -> xr.DataArray | np.ndarray | float:
        if kinetic_energy is None:
            kinetic_energy = self._kinetic_energy

        kinetic = np.asarray(kinetic_energy, dtype=float)
        finite_mask = np.isfinite(kinetic)

        if not np.any(finite_mask):
            msg = (
                "Cannot proceed while "
                f"{context}: kinetic energy contains no finite values."
            )
            if raise_on_violation:
                raise ValueError(msg)
            erlab.utils.misc.emit_user_level_warning(msg)
            return kinetic_energy

        min_kinetic = float(np.min(kinetic, where=finite_mask, initial=np.inf))
        if min_kinetic > 0:
            return kinetic_energy

        if photon_energy is None:
            photon_energy, binding = self._hv, self._binding_energy
        else:
            binding = self._obj.eV
        hv_min, hv_max = self._finite_minmax(np.asarray(photon_energy, dtype=float))
        e_min, e_max = self._finite_minmax(np.asarray(binding, dtype=float))

        msg = (
            f"Nonphysical kinetic energy detected while {context}: "
            f"min(E_k)={min_kinetic:.3f} eV <= 0. "
            f"E_k = hv - analyzer_work_function + eV (binding). "
            f"Current ranges: hv=[{hv_min:.3f}, {hv_max:.3f}] eV, "
            f"eV=[{e_min:.3f}, {e_max:.3f}] eV, "
            f"analyzer_work_function={self.analyzer_work_function:.3f} eV."
        )
        if raise_on_violation:
            raise ValueError(msg)
        erlab.utils.misc.emit_user_level_warning(msg)
        return kinetic_energy

    @property
    def _has_eV(self) -> bool:
        """Return `True` if object has an energy axis."""
        return "eV" in self._obj.dims

    @property
    @_only_angles
    def _has_hv(self) -> bool:
        """Return `True` for photon energy dependent data."""
        return self._hv.size > 1

    @property
    @_only_angles
    def _has_beta(self) -> bool:
        """Check if the coordinate array for :math:`β` has more than one element.

        Returns
        -------
        bool
            Returns `True` if the size of the coordinate array for :math:`β` is greater
            than 1, `False` otherwise.

        Note
        ----
        This may be `True` for data that are not maps. For instance,
        :math:`hν`-dependent cuts with an in-plane momentum offset may have a
        :math:`hν`-dependent :math:`β` offset.

        """
        return self._raw_beta.size > 1

    @property
    def _has_beta_axis(self) -> bool:
        """Distinguish angular maps from cuts with auxiliary beta coordinates."""
        return "beta" in self._obj.dims and self._has_beta

    @property
    def _valid_offset_keys(self) -> tuple[str, str, str]:
        """
        Get valid offset angles based on the experimental configuration.

        Returns
        -------
        tuple
            A tuple containing the valid offset keys. For configurations with a
            deflector, returns ``("delta", "chi", "xi")``. Otherwise, returns
            ``("delta", "xi", "beta")``.
        """
        match self.configuration:
            case AxesConfiguration.Type1 | AxesConfiguration.Type2:
                return ("delta", "xi", "beta")
            case _:
                return ("delta", "chi", "xi")

    @property
    def offsets(self) -> OffsetView:
        """Angle offsets used in momentum conversion.

        Returns
        -------
        OffsetView
            A mapping between valid offset keys and their corresponding offsets.

        Examples
        --------
        - View all offsets

          >>> data.kspace.offsets
          {'delta': 0.0, 'xi': 0.0, 'beta': 0.0}

        - Offsets to dictionary

          >>> dict(data.kspace.offsets)
          {'delta': 0.0, 'xi': 0.0, 'beta': 0.0}

        - View single offset

          >>> data.kspace.offsets["beta"]
          0.0

        - Set single offset

          >>> data.kspace.offsets["beta"] = 3.0
          >>> data.kspace.offsets
          {'delta': 0.0, 'xi': 0.0, 'beta': 3.0}

        - Overwrite offsets with dictionary

          >>> data.kspace.offsets = dict(delta=1.5, xi=2.7)
          >>> data.kspace.offsets
          {'delta': 1.5, 'xi': 2.7, 'beta': 0.0}

        - Update offsets

          >>> data.kspace.offsets.update(beta=0.1, xi=0.0)
          {'delta': 1.5, 'xi': 0.0, 'beta': 0.1}

        - Reset all offsets

          >>> data.kspace.offsets.reset()
          {'delta': 0.0, 'xi': 0.0, 'beta': 0.0}

        See Also
        --------
        :meth:`set_normal <xarray.DataArray.kspace.set_normal>`
            Method to set angle offsets from normal emission angles.
        """
        if not hasattr(self, "_offsetview"):
            self._offsetview = OffsetView(self._obj)

        return self._offsetview

    @offsets.setter
    def offsets(self, offset_dict: Mapping[str, float]) -> None:
        if not hasattr(self, "_offsetview"):
            self._offsetview = OffsetView(self._obj)

        self._offsetview.reset()
        self._offsetview.update(offset_dict)

    @_only_angles
    def set_normal(
        self,
        alpha: float,
        beta: float,
        *,
        delta: float | None = None,
        alpha_scale: float | None = None,
        beta_scale: float | None = None,
    ) -> None:
        r"""Set offsets from normal emission angles.

        This method sets the angle offsets so that the provided normal emission angles
        :math:`(\alpha, \beta)` in the raw data map to :math:`(k_x, k_y) = (0, 0)` in
        momentum space after angle-scale compensation is applied.

        Parameters
        ----------
        alpha
            Angle :math:`\alpha` in degrees corresponding to sample normal emission.
        beta
            Angle :math:`\beta` in degrees corresponding to sample normal emission.
        delta
            Optional azimuthal offset :math:`\delta` in degrees. If omitted, the
            existing ``delta`` offset is preserved.
        alpha_scale, beta_scale
            Optional angle-scale compensation factors. If provided, the factors are
            stored before solving the offsets. Omitted factors use the currently stored
            scale values.

        Examples
        --------
        >>> data.kspace.set_normal(alpha=1.2, beta=-0.4)
        >>> dict(data.kspace.offsets)
        {'delta': 0.0, 'xi': -1.2, 'beta': -0.4}

        .. versionchanged:: 3.24.0
            Added ``alpha_scale`` and ``beta_scale`` compensation factors. The
            provided normal-emission angles are interpreted in raw data coordinates.

        See Also
        --------
        :attr:`offsets <xarray.DataArray.kspace.offsets>`
            Attribute used to manipulate angle offsets directly.
        """
        if alpha_scale is not None:
            self.alpha_scale = alpha_scale
        if beta_scale is not None:
            self.beta_scale = beta_scale

        alpha_normal = self._require_finite_scalar(alpha, "alpha") * self.alpha_scale
        beta_normal = self._require_finite_scalar(beta, "beta") * self.beta_scale

        if delta is not None:
            self.offsets["delta"] = self._require_finite_scalar(delta, "delta")

        if "xi" not in self._obj.coords:
            raise IncompleteDataError("coord", "xi")
        xi = float(self._obj["xi"].values)

        chi: float | None = None
        if self.configuration in (
            AxesConfiguration.Type1DA,
            AxesConfiguration.Type2DA,
        ):
            if "chi" not in self._obj.coords:
                raise IncompleteDataError("coord", "chi")
            chi = float(self._obj["chi"].values)

        self.offsets.update(
            erlab.analysis.kspace._offsets_from_normal_emission(
                self.configuration,
                alpha_normal,
                beta_normal,
                xi=xi,
                chi=chi,
            )
        )

    @_only_angles
    def set_normal_like(self, other: xr.DataArray) -> None:
        r"""Set offsets like another DataArray.

        This method reads the normal emission angles implied by another DataArray's
        current offsets and applies the same normal emission angles to the current data.

        The azimuthal offset :math:`\delta` and angle-scale compensation factors
        are copied as well.

        Parameters
        ----------
        other
            Another DataArray in angle space whose current offsets define the reference
            normal emission position.

        See Also
        --------
        :meth:`set_normal <xarray.DataArray.kspace.set_normal>`
            Method used to set angle offsets from explicitly provided normal emission
            angles.
        """
        if not isinstance(other, xr.DataArray):
            raise TypeError("`other` must be an xarray.DataArray.")

        self.set_normal(
            *other.kspace._normal_emission_angles(),
            delta=other.kspace.offsets["delta"],
            alpha_scale=other.kspace.alpha_scale,
            beta_scale=other.kspace.beta_scale,
        )

    @_only_angles
    def _normal_emission_angles(self) -> tuple[float, float]:
        """Calculate the normal emission angles based on the current offsets."""
        alpha, beta = erlab.analysis.kspace._normal_emission_from_angle_params(
            self.configuration, self.angle_params
        )
        return alpha / self.alpha_scale, beta / self.beta_scale

    @property
    @_only_angles
    def best_kp_resolution(self) -> float:
        r"""Estimated minimum in-plane momentum resolution.

        The resolution is estimated with the kinetic energy and angular resolution:

        .. math::

            \Delta k_{\parallel} \sim \sqrt{2 m_e E_k/\hbar^2} \cos(\alpha) \Delta\alpha

        """
        return self._best_kp_resolution(self.slit_axis)

    def _best_kp_resolution(
        self,
        axis: typing.Literal["kx", "ky"],
        kinetic_energy: xr.DataArray | None = None,
    ) -> float:
        if kinetic_energy is None:
            kinetic_energy = self._energies(
                context="estimating in-plane momentum resolution"
            ).kinetic
        kinetic = np.asarray(kinetic_energy, dtype=float)
        min_Ek = np.amin(kinetic[np.isfinite(kinetic)])
        if axis == self.slit_axis:
            angle_coord = self._alpha
            angle_scale = self.alpha_scale
        elif axis == self.other_axis:
            angle_coord = self._beta
            angle_scale = self.beta_scale
        else:
            raise ValueError(f"`{axis}` is not a valid in-plane momentum axis.")

        max_angle = max(np.abs(angle_coord.values))
        return float(
            erlab.constants.rel_kconv
            * np.sqrt(min_Ek)
            * np.cos(np.deg2rad(max_angle))
            * np.deg2rad(self.angle_resolution * angle_scale)
        )

    @property
    @_only_angles
    def best_kz_resolution(self) -> float:
        r"""Estimated minimum out-of-plane momentum resolution.

        The resolution is estimated based on the mean free path :cite:`seah1979imfp`
        and the kinetic energy. Note that this is a rough estimate based on the
        universal curve of mean free path.

        .. math:: \Delta k_z \sim 1/\lambda

        """
        energies = self._energies(context="estimating out-of-plane momentum resolution")
        return self._best_kz_resolution(energies.kinetic)

    @staticmethod
    def _best_kz_resolution(kinetic_energy: xr.DataArray) -> float:
        kin = kinetic_energy.values
        kin = kin[np.isfinite(kin)]
        c1, c2 = 641.0, 0.096
        imfp = (c1 / (kin**2) + c2 * np.sqrt(kin)) * 10
        return float(np.amin(1 / imfp))

    @property
    def _interactive_compatible(self) -> bool:
        """Check if the data is compatible with the interactive tool."""
        if "configuration" in self._obj.attrs:
            try:
                _ = self.configuration
            except ValueError:
                return False

        required_dimension_coords = {"alpha"} | {
            name for name in ("beta", "eV", "hv") if name in self._obj.dims
        }
        if not required_dimension_coords.issubset(self._obj.coords):
            return False

        if self._obj.ndim == 2:
            # alpha-beta 2D scan or alpha-energy cut with a fixed beta coordinate
            if set(self._obj.dims) == {"alpha", "beta"}:
                return True
            beta = self._obj.coords.get("beta")
            return set(self._obj.dims) == {"alpha", "eV"} and (
                beta is None or beta.size == 1
            )

        if self._obj.ndim == 3:
            # any 3D scan that has alpha & eV
            return "alpha" in self._obj.dims and "eV" in self._obj.dims

        return False

    def _forward_coords(
        self,
        alpha: _Coordinate,
        beta: _Coordinate,
        kinetic_energy: _Coordinate,
    ) -> dict[typing.Literal["kx", "ky", "kz"], _Coordinate]:
        """Evaluate the complete forward map from original measured coordinates."""
        kx, ky = erlab.analysis.kspace.get_kconv_forward(self.configuration)(
            self._scaled_angle_coord("alpha", alpha),
            self._scaled_angle_coord("beta", beta),
            kinetic_energy,
            **self.angle_params,
        )
        if "hv" in self._obj.dims:
            kz = erlab.analysis.kspace.kz_func(
                kinetic_energy, self.inner_potential, kx, ky
            )
            return {"kx": kx, "ky": ky, "kz": kz}
        return {"kx": kx, "ky": ky}

    def estimate_bounds(
        self,
    ) -> dict[typing.Literal["kx", "ky", "kz"], tuple[float, float]]:
        """Estimate the bounds of the data in momentum space.

        Returns
        -------
        bounds : dict of str to tuple of float
            A dictionary containing the estimated bounds for each parameter. The keys of
            the dictionary are 'kx', 'ky', and 'kz' (for :math:`hν`-dependent data). The
            values are tuples representing the minimum and maximum values.

        """
        return self._estimate_bounds(
            self._energies(context="estimating momentum bounds")
        )

    def _estimate_bounds(
        self, energies: _Energies
    ) -> dict[typing.Literal["kx", "ky", "kz"], tuple[float, float]]:
        alpha, beta = self._raw_alpha, self._raw_beta
        hv, binding, kinetic = self._hv, energies.binding, energies.kinetic
        # Each component is monotonic in kinetic energy at fixed angles.
        # Only reduce axes independent of the angles and of each other.
        shared = set(alpha.dims) | set(beta.dims) | (set(hv.dims) & set(binding.dims))
        for coord in (hv, binding):
            if coord.ndim == 1 and coord.size > 2 and shared.isdisjoint(coord.dims):
                values = coord.values
                if np.isfinite(values).all():
                    kinetic = kinetic.isel(
                        {coord.dims[0]: [values.argmin(), values.argmax()]}
                    )
        return {
            k: self._finite_minmax(v.values)
            for k, v in self._forward_coords(alpha, beta, kinetic).items()
        }

    @_only_angles
    def estimate_resolution(
        self,
        axis: typing.Literal["kx", "ky", "kz"],
        lims: tuple[float, float] | None = None,
        from_numpoints: bool = False,
    ) -> float:
        """Estimate target grid spacing for a momentum axis.

        The returned value controls interpolation sampling. It is not an estimate of the
        instrumental momentum resolution.

        Parameters
        ----------
        axis
            Momentum axis for which to estimate the spacing.
        lims
            Lower and upper axis bounds in Å⁻¹, used when `from_numpoints` is `True`. If
            omitted, :meth:`estimate_bounds` supplies the bounds.
        from_numpoints
            If `True`, estimate the spacing from the number of points in the relevant
            measured axis. If `False`, estimate it from the angular resolution or, for
            ``kz``, the photoelectron inelastic mean free path. Default is `False`.

        Returns
        -------
        float
            Estimated target grid spacing in Å⁻¹.

        Raises
        ------
        ValueError
            If no photon energy axis is found in data for axis ``'kz'``.

        """
        if from_numpoints and (lims is None):
            lims = self.estimate_bounds()[axis]

        if axis == self.slit_axis:
            dim = "alpha"
        elif axis == self.other_axis:
            dim = "beta"
        elif axis == "kz":
            dim = "hv"
            if not self._has_hv:
                raise ValueError("No photon energy axis found.")
        else:
            raise ValueError(f"`{axis}` is not a valid momentum axis.")

        if from_numpoints and (lims is not None):
            n_points = len(self._obj[dim])
            if n_points < 2:
                return float("inf")
            return float((lims[1] - lims[0]) / (n_points - 1))

        if axis == "kz":
            return self.best_kz_resolution

        return self._best_kp_resolution(axis)

    def _validate_map_kz(self, kz: npt.ArrayLike) -> None:
        kz_values = np.asarray(kz, dtype=float)
        minimum = np.sqrt(max(self.inner_potential / erlab.constants.rel_kzconv, 0.0))
        # Allow roundoff at grazing emission (kperp = 0) without changing the axis.
        tolerance = 8 * np.finfo(float).eps * max(1.0, minimum)
        if (
            not np.isfinite(kz_values).all()
            or np.any(kz_values < 0.0)
            or np.any(kz_values < minimum - tolerance)
        ):
            raise ValueError(
                "Target kz values must be finite, nonnegative, and at least "
                f"{minimum:.6g} Å⁻¹ for the current inner potential."
            )

    def _map_inverse(self, grid: Mapping[str, xr.Variable]):
        """Prepare the inverse for arbitrary blocks of the output momentum grid."""
        inverse = erlab.analysis.kspace.get_kconv_inverse(self.configuration)
        params = self.angle_params
        if "kz" in grid:
            work = self.analyzer_work_function
            potential = self.inner_potential
        momentum = {d: np.asarray(axis, dtype=float) for d, axis in grid.items()}

        def targets(axes, block):
            # Open grids keep the angular inverse independent of binding energy
            # when the perpendicular momentum is specified.
            coords = axes | momentum
            sparse = np.meshgrid(
                *(coords[d][s] for d, s in block.items()),
                indexing="ij",
                sparse=True,
                copy=False,
            )
            target = dict(zip(block, sparse, strict=True))
            kx, ky = target["kx"], target["ky"]
            if "kz" in target:
                kz = target["kz"]
                energy = target.get("eV", axes["eV"])
                kperp = erlab.analysis.kspace.kperp_from_kz(kz, potential)
                target["hv"] = erlab.analysis.kspace.hv_func(
                    kx, ky, kz, potential, work, energy
                )
                target["hv"] = erlab.analysis.kspace._restore_map_samples(
                    target["hv"], axes["hv"]
                )
                alpha, beta = inverse(kx, ky, kperp, 0.0, **params)
            else:
                # The measured energy dimensions follow kx and ky on the grid.
                index = tuple(block[d] for d in ("hv", "eV") if d in block)
                alpha, beta = inverse(kx, ky, None, axes["kinetic"][index], **params)
            target["alpha"] = erlab.analysis.kspace._restore_map_samples(
                alpha, axes["alpha"], scale=90.0
            )
            target["beta"] = erlab.analysis.kspace._restore_map_samples(
                beta, axes["beta"], scale=90.0
            )
            return target

        return targets

    def _cut_targets(
        self,
        points: Mapping[str, xr.DataArray],
        grid: Mapping[str, xr.Variable],
    ) -> tuple[xr.Variable, ...]:
        """Return alpha, optional photon energy and transverse momentum in one order."""
        params = {}
        if "kz" in grid:
            params = {
                "kz": xr.DataArray(grid["kz"]),
                "hv": xr.DataArray(points["hv"].variable),
                "potential": self.inner_potential,
            }
        # All measured variables share the source indexes. Independent inputs
        # need label alignment only at the public low-level entry points.
        fields, dims = erlab.analysis.kspace._solve_cut(
            self.configuration,
            slit=xr.DataArray(grid[self.slit_axis]),
            reference=xr.DataArray(points["alpha"].variable),
            energy=xr.DataArray(points["kinetic"].variable),
            beta=xr.DataArray(points["beta"].variable),
            output="cut",
            **self.angle_params,
            **params,
        )
        return tuple(xr.Variable(v.dims, v.data).transpose(*dims) for v in fields)

    def _cut_coordinates(
        self,
        other: xr.Variable,
        points: Mapping[str, xr.DataArray],
        output: xr.DataArray,
        fixed_energy: xr.Variable,
    ) -> dict[str, xr.Variable]:
        """Retain the recorded beta angle and transverse momentum of each cut."""
        coords: dict[str, xr.Variable] = {self.other_axis: other}
        if "beta" not in output.coords:
            setting, fixed = _scan_setting(self._raw_beta.variable, output)
            # Keep the coordinate on every cut so concatenation cannot assign
            # a neighboring run's fixed angle to a varying scan.
            coords["beta"] = setting if fixed.all() else setting.where(fixed)

        beta = points["beta"]
        centered = xr.Variable(
            beta.dims,
            erlab.analysis.kspace._centered_cut(
                self.configuration, beta.values, **self.angle_params
            ),
        )
        valid = xr.Variable((), True)
        if centered.any():
            for coord in (beta, points["kinetic"]):
                finite = np.isfinite(coord.variable)
                if not finite.all():
                    valid = valid & finite

        # Keep independent scan dimensions even when no run is centered.
        complete = centered & valid
        replaced = [d for d in complete.dims if d not in output.dims]
        complete = complete.all(replaced)
        # For complete centered scans, transverse momentum is zero at every angle.
        if complete.all():
            coords[self.other_axis] = xr.Variable((), 0.0)
        elif complete.any():
            if (complete | ~valid).all():
                coords[self.other_axis] = xr.where(complete, 0.0, np.nan)
            else:
                coords[self.other_axis] = other.where(~complete, 0.0)

        # Concatenating cuts broadcasts a scalar zero over kz. A single plane
        # then looks identical to an isolated zero next to a gap.
        if "kz" in output.dims:
            # The validity masks can carry angle or energy units.
            flag = complete & fixed_energy
            coords["kspace_centered"] = xr.Variable(flag.dims, flag.data)
        return coords

    def _interpolate(
        self,
        source: xr.DataArray,
        points: Mapping[str, xr.DataArray],
        grid: Mapping[str, xr.Variable],
        *,
        method: str,
        silent: bool,
    ) -> xr.DataArray:
        """Interpolate blocks of the output grid using the complete measured axes."""
        angles = {self.slit_axis: "alpha", self.other_axis: "beta", "kz": "hv"}
        measured = {d: angles[d] for d in grid}
        for dim in measured.values():
            if points[dim].dims != (dim,):
                raise ValueError(f"`{dim}` must be a one-dimensional measurement axis.")
        has_hv = "kz" in grid
        queries: dict[str, xr.Variable] = {}
        if self._has_beta_axis:
            map_targets = self._map_inverse(grid)
            other = None
            sizes = {d: axis.size for d, axis in grid.items()}
        else:
            map_targets = None
            *targets, other = self._cut_targets(points, grid)
            queries = dict(zip(measured.values(), targets, strict=True))
            sizes = dict(other.sizes)

        # A regular grid needs a common energy axis. If binding energy varies
        # with alpha or hv, interpolate each energy channel separately.
        replaced = set(measured.values())
        for d in ("hv", "eV"):
            if d in source.dims and replaced.isdisjoint(points[d].dims):
                measured[d] = d
                sizes[d] = source.sizes[d]
                if map_targets is None:
                    queries[d] = points[d].variable
        output_dims = tuple(d for d in sizes if d in measured)
        input_dims = tuple(measured[d] for d in output_dims)
        shape = tuple(sizes[d] for d in output_dims)
        # Pass each map's energy coordinates separately so Dask can evaluate
        # them per scan. Within a map they can depend only on hv and eV.
        axes: dict[str, tuple[str, ...]] = {d: (d,) for d in input_dims}
        if map_targets is not None:
            if has_hv:
                axes.setdefault("eV", ())
            else:
                axes["kinetic"] = tuple(d for d in ("hv", "eV") if d in input_dims)

        def remap(values, *args, method):
            coords = dict(zip(axes, args[: len(axes)], strict=True))
            interp = erlab.analysis.interpolate.FastInterpolator(
                tuple(coords[d] for d in input_dims),
                values,
                method=method,
                bounds_error=False,
            )

            def interpolate_block(block):
                if map_targets is not None:
                    target = map_targets(
                        coords, dict(zip(output_dims, block, strict=True))
                    )
                    samples = np.broadcast_arrays(*(target[d] for d in input_dims))
                else:
                    samples = tuple(q[block] for q in args[len(axes) :])
                # SciPy assembles the columns itself for 4D interpolation.
                if len(input_dims) < 4:
                    samples = tuple(np.ascontiguousarray(q) for q in samples)
                result = interp(tuple(samples))
                if method == "linear" and not interp._fast_linear_grid:
                    _restore_linear_samples(interp, samples, result)
                return result

            out = np.empty(shape, dtype=np.float64)
            for block in _output_blocks(shape, _bytes_per_point(interp, has_hv=has_hv)):
                out[block] = interpolate_block(block)
            return out

        if not silent:
            print(f"Converting {input_dims}  ->  {output_dims}")
            t_start = time.perf_counter()

        def apply(data, interpolation):
            args = [
                data,
                *(points[d].variable for d in axes),
                *(queries[d].set_dims(sizes) for d in input_dims if d in queries),
            ]
            core_dims = [input_dims, *axes.values(), *([output_dims] * len(queries))]
            # Each interpolation needs complete measured axes. Automatic
            # rechunking can split unrelated batches of scans as well.
            for i, (arg, dims) in enumerate(zip(args, core_dims, strict=True)):
                if arg.chunks is not None and any(
                    len(arg.chunks[arg.get_axis_num(d)]) > 1 for d in dims
                ):
                    args[i] = arg.chunk(dict.fromkeys(dims, -1))
            return xr.apply_ufunc(
                remap,
                *args,
                kwargs={"method": interpolation},
                vectorize=source.ndim > len(input_dims),
                dask="parallelized",
                input_core_dims=core_dims,
                output_core_dims=[output_dims],
                dask_gufunc_kwargs={
                    "output_sizes": dict(zip(output_dims, shape, strict=True))
                },
                keep_attrs=True,
                output_dtypes=[np.float64],
            )

        out = apply(source, method)
        if other is not None:
            fixed_energy = xr.Variable((), True)
            if "eV" not in out.coords:
                # Evaluate binding energy once at the measured positions used
                # for intensity, independently of the intensity interpolation.
                binding, fixed_energy = _scan_setting(source.eV.variable, out)
                if not fixed_energy.all():
                    values = points["eV"].variable
                    if has_hv:
                        shape_in = {d: source.sizes[d] for d in input_dims}
                        values = values.set_dims({**values.sizes, **shape_in})
                        sampled = apply(xr.DataArray(values), "linear").variable
                    else:
                        # Interpolate all channels on the same detector axis.
                        # The first target dimension replaces alpha.
                        (sampled,) = erlab.analysis.kspace._interpolate_cut(
                            points["alpha"].variable,
                            (values,),
                            queries["alpha"].transpose(self.slit_axis, ...),
                            "alpha",
                        )
                        sampled = sampled.transpose(..., *output_dims)
                    binding = sampled.where(~fixed_energy, binding)
                    binding.attrs = source.eV.attrs
                out = out.assign_coords(eV=binding)
            grid = {**grid, **self._cut_coordinates(other, points, out, fixed_energy)}
        if not silent:
            print(f"Interpolated in {time.perf_counter() - t_start:.3f} s")
        return out.assign_coords(grid)

    def _source_jacobian_determinant(self, kinetic: xr.DataArray) -> xr.DataArray:
        """Differentiate measured angles at fixed kinetic energy."""
        axes: tuple[typing.Literal["kx", "ky"], ...]
        axes = ("kx", "ky") if self._has_beta_axis else (self.slit_axis,)

        def forward(
            alpha: np.ndarray, beta: np.ndarray, kinetic: np.ndarray
        ) -> np.ndarray:
            momentum = self._forward_coords(alpha, beta, kinetic)
            return np.stack(np.broadcast_arrays(*(momentum[axis] for axis in axes)))

        # A cut differentiates only alpha. Its auxiliary beta stays fixed.
        inputs = (self._raw_alpha, self._raw_beta, kinetic)
        broadcasted = xr.broadcast(*(value.reset_coords(drop=True) for value in inputs))
        n_source = len(axes)
        determinant = erlab.analysis.kspace._forward_jacobian_determinant(
            forward,
            tuple(value.values for value in broadcasted[:n_source]),
            parameters=tuple(value.values for value in broadcasted[n_source:]),
            initial_step=(0.1,) * n_source,
        )
        return xr.DataArray(
            determinant, dims=broadcasted[0].dims, coords=broadcasted[0].coords
        )

    def _jacobian_corrected_data(self, kinetic: xr.DataArray) -> xr.DataArray:
        """Divide measured intensity by the forward determinant before interpolation."""
        return xr.apply_ufunc(
            np.divide,
            self._obj,
            self._source_jacobian_determinant(kinetic),
            dask="allowed",
            keep_attrs=True,
        )

    @_only_angles
    def convert_coords(self, *, jacobian: bool = False) -> xr.DataArray:
        """Convert coordinates to momentum space.

        Assign exact momentum coordinates without interpolating the intensity.

        Parameters
        ----------
        jacobian
            If ``True``, applies Jacobian correction to the intensity.

        Returns
        -------
        xarray.DataArray
            A new array with the same dimensions, coordinate sampling, name, and
            attributes as the input. The applicable ``kx`` and ``ky`` coordinates
            are added. For photon-energy-dependent data, ``kz`` is also added.
            All units for momentum are in Å⁻¹. The momentum coordinates can depend
            on more than one measured dimension. The input is not modified.
        """
        data = _persist_coords(self._obj, detector_angles=jacobian)
        scan = data.kspace
        kinetic = scan._energies(
            context="converting coordinates to momentum space"
        ).kinetic
        if jacobian:
            data = scan._jacobian_corrected_data(kinetic)
        momentum = scan._forward_coords(scan._raw_alpha, scan._raw_beta, kinetic)
        return data.assign_coords(
            {k: xr.Variable(v.dims, v.data) for k, v in momentum.items()}
        )

    def _momentum_grid(
        self,
        energies: _Energies,
        bounds: Mapping[str, tuple[float, float]] | None,
        resolution: Mapping[str, float] | None,
        coords: Mapping[str, npt.ArrayLike],
        *,
        silent: bool,
    ) -> dict[str, xr.Variable]:
        """Build the destination axes without importing metadata from another scan."""
        if bounds is None:
            bounds = {}

        if resolution is None:
            resolution = {}

        if not silent:
            print("Estimating bounds and resolution")

        axes = self.momentum_axes
        momentum_coords: dict[str, xr.Variable] = {}
        if any(k not in coords and k not in bounds for k in axes) or (
            not silent and not self._has_beta_axis
        ):
            inferred = self._estimate_bounds(energies)
            if not silent:
                for k, (low, high) in inferred.items():
                    if k not in axes and high - low > 0.001:
                        print(f"Data spans {high - low:.3f} Å⁻¹ of {k}")
        else:
            inferred = {}

        for k in axes:
            if k in coords:
                # Validate each axis separately so equal lengths cannot hide a swap.
                axis = xr.DataArray(coords[k], dims=k, coords={k: coords[k]})
                # Reuse the values xarray loaded for the index. Keep the axis
                # attributes and leave the reference scan's file encoding behind.
                momentum_coords[k] = xr.Variable(
                    k, axis.coords[k].data, attrs=axis.attrs
                )
                continue
            lims = bounds[k] if k in bounds else inferred[k]
            if not np.isfinite(lims).all():
                raise ValueError(
                    f"No finite bounds for {k}. Check the scan coordinates."
                )
            if k in resolution:
                res = resolution[k]
            elif k == "kz":
                res = min(
                    self._best_kz_resolution(energies.kinetic),
                    self.estimate_resolution(k, lims, from_numpoints=True),
                )
            else:
                res = self._best_kp_resolution(k, energies.kinetic)
            momentum_coords[k] = xr.Variable(
                k, np.linspace(*lims, round((lims[1] - lims[0]) / res + 1))
            )

        for k in coords:
            if k not in axes:
                erlab.utils.misc.emit_user_level_warning(
                    f"Skipping unknown momentum axis '{k}', valid axes are {axes}"
                )

        return momentum_coords

    @_only_angles
    def convert(
        self,
        bounds: dict[str, tuple[float, float]] | None = None,
        resolution: dict[str, float] | None = None,
        *,
        method: str = "linear",
        silent: bool = True,
        jacobian: bool = False,
        **coords,
    ) -> xr.DataArray:
        """Convert to momentum space.

        This method interpolates the measured intensity onto a momentum grid
        and returns a new DataArray with updated coordinates and dimensions.
        You can let ERLabPy estimate the grid, set ``bounds`` and ``resolution``,
        or supply momentum coordinates directly.

        Parameters
        ----------
        bounds
            Lower and upper bounds for each target momentum axis, in Å⁻¹. Keys can be
            ``"kx"``, ``"ky"``, or ``"kz"`` when that axis applies to the input. Any
            omitted bound is estimated from the measured angular range.
        resolution
            Target grid spacing for each momentum axis, in Å⁻¹. This is interpolation
            sampling, not instrumental momentum resolution. The final spacing can differ
            slightly because the requested bounds contain an integer number of
            intervals. If omitted, the target spacing is estimated from the input. For
            in-plane momentum, the estimate uses the angular resolution and kinetic
            energy. For ``kz``, the smaller estimate from the photon-energy sampling and
            the photoelectron inelastic mean free path is used.
        method
            Method for :class:`erlab.analysis.interpolate.FastInterpolator`.
            Methods other than ``'linear'`` are slower.
        silent
            If ``False``, print progress messages during the conversion.
        jacobian
            If ``True``, applies Jacobian correction to the intensity following the
            change of coordinate measure described in Refs.
            :cite:`Gauthier2021,Miao2026`. Derivatives are calculated numerically
            using fixed finite differences with Richardson extrapolation at the
            original measured coordinates, independent of source and target grid
            spacing.
        **coords
            Explicit one-dimensional target coordinates, in Å⁻¹, supplied as ``kx``,
            ``ky``, or ``kz``. An explicit coordinate overrides ``bounds`` and
            ``resolution`` for that axis.

        Returns
        -------
        xarray.DataArray
            Interpolated intensity as floating-point values. For cuts, the
            momentum axis parallel to the analyzer slit replaces ``alpha``.
            For angular maps, ``kx`` and ``ky`` replace ``alpha`` and ``beta``.
            In photon energy scans, ``kz`` also replaces ``hv``. The ``eV``
            dimension is retained and gives binding energy.

            The result preserves the data name and attributes. Unchanged
            dimensions retain their names, coordinate labels and attributes.
            Points outside the measured angular coverage have missing values.
            The input is unchanged.

        Notes
        -----
        Automatically generated momentum axes are regularly spaced. ERLabPy
        uses explicit coordinates as supplied. Linear interpolation ignores
        missing samples with zero weight.

        At fixed photon energy, ERLabPy converts an all-positive, nonscalar
        ``eV`` coordinate from kinetic energy to binding energy. For photon
        energy scans, ``eV`` must already contain binding energies.

        If a channel's binding energy varies with ``alpha`` or ``hv`` in a cut,
        the output retains it as an ``eV`` coordinate on the momentum grid.
        ERLabPy interpolates binding energy linearly at the same positions
        used for intensity, regardless of ``method``.

        For cuts, ``beta`` can vary with photon energy or between runs. ERLabPy
        converts each run independently on the same grid. Interpolation stops
        at gaps in ``beta``. The output ``beta`` coordinate retains the recorded
        value before scaling if it is constant throughout the run. Otherwise,
        this coordinate is ``NaN``.

        For photon energy cuts, ``kspace_centered`` marks complete scans with
        fixed binding energy and zero transverse momentum at every angle.

        Examples
        --------
        Set parameters and convert with automatic bounds and resolution:

        .. code-block:: python

            data.kspace.offsets = {"delta": 0.1, "xi": 0.0, "beta": 0.3}

            data.kspace.analyzer_work_function = 4.3

            data.kspace.inner_potential = 12.0

            converted_data = data.kspace.convert()


        Convert with specified bounds and resolution:

        .. code-block:: python

            bounds = {"kx": (0.0, 1.0), "ky": (-1.0, 1.0)}

            resolution = {"kx": 0.01, "ky": 0.01}

            converted_data = data.kspace.convert(bounds, resolution)

        """
        # Slice all coordinates that depend on beta, including the energy axis.
        data = self._obj
        if data.sizes.get("beta") == 1:
            data = data.isel(beta=0)
        data = _persist_coords(data, detector_angles=True)
        scan = data.kspace
        energies = scan._energies(context="converting to momentum space")
        grid = scan._momentum_grid(energies, bounds, resolution, coords, silent=silent)
        if not silent:
            print("Calculating destination coordinates")

        if scan._has_beta_axis and "kz" in grid:
            scan._validate_map_kz(grid["kz"])

        # Calculate the geometry on the original measured labels. Relabel only
        # the output intensity so all energy-dependent coordinates stay aligned.
        binding = energies.binding
        source = scan._jacobian_corrected_data(energies.kinetic) if jacobian else data
        if energies.kinetic_input:
            source = source.assign_coords(eV=binding.variable)
            if "eV" in source.xindexes and "eV" not in data.xindexes:
                source = source.drop_indexes("eV")
        points = {
            "alpha": scan._alpha,
            "beta": scan._beta,
            "hv": erlab.analysis.kspace._geometry_value(scan._hv),
            "eV": erlab.analysis.kspace._geometry_value(binding),
            "kinetic": energies.kinetic,
        }
        return scan._interpolate(source, points, grid, method=method, silent=silent)

    def interactive(self, **kwargs):
        """Open the interactive momentum space conversion tool.

        The interactive tool currently supports the following kinds of data:

        - 2D data with `alpha` and `beta` dimensions (constant energy surfaces)

        - 2D data with `alpha` and `eV` dimensions, and a fixed or assigned `beta`
          coordinate (angle-energy cuts)

        - 3D data with dimensions including `alpha` and `eV` (including maps and
          hv-dependent cuts)
        """
        if not self._interactive_compatible:
            raise ValueError("Data is not compatible with the interactive tool.")
        return erlab.interactive.ktool(self._obj, **kwargs)

    @_only_angles
    def as_configuration(self, configuration: AxesConfiguration | int) -> xr.DataArray:
        """Return a new DataArray with modified experimental configuration.

        Use this method for an endstation that can acquire data in more than one
        physical configuration. The coordinates of the new DataArray are renamed by
        their physical roles to match the given configuration. The original data is not
        modified.

        This method does not infer the acquisition geometry or repair arbitrary
        coordinate names from an incorrect loader implementation. The input must use the
        standard coordinate names for its current configuration.

        Parameters
        ----------
        configuration
            The new configuration to apply.

        Returns
        -------
        xarray.DataArray
            A new array with unchanged data values, shape, dimension order, name, and
            dtype. Standard angle coordinates are renamed by their physical roles. A
            dimension is also renamed when it uses one of those coordinates. Other
            coordinates and attributes are retained, and the ``configuration`` attribute
            is updated.

        Note
        ----
        This method assumes a conversion between 4 typical setups listed in the table in
        :ref:`Nomenclature <nomenclature>`. Any non-standard setups should be handled by
        the user.

        """
        return erlab.analysis.kspace.change_configuration(self._obj, configuration)

    def _hv_to_kz_legacy(self, kinetic: xr.DataArray) -> xr.DataArray:
        ang2k, k2ang = erlab.analysis.kspace.get_kconv_func(
            kinetic, self.configuration, self.angle_params
        )
        kx, ky = ang2k(*k2ang(self._obj.kx, self._obj.ky))
        return erlab.analysis.kspace.kz_func(kinetic, self.inner_potential, kx, ky)

    def _hv_to_kz_from_stored_coords(
        self, kinetic: xr.DataArray
    ) -> xr.DataArray | None:
        if self.other_axis not in self._obj.coords:
            return None

        target_order = ("hv", "eV", self.slit_axis, self.other_axis, ...)
        slit_coord = self._obj[self.slit_axis]
        other_coord = self._obj[self.other_axis]
        centered = self._obj.coords.get("kspace_centered")
        # Reindexing can turn a boolean flag into 0, 1 or NaN. Only an
        # explicit true value permits extrapolation beyond a sampled plane.
        if centered is not None and centered.dtype != bool:
            centered = centered == 1

        if "kz" not in other_coord.dims and "kz" not in kinetic.dims:
            kx, ky = _kxy_components(self.slit_axis, slit_coord, other_coord)
            out = erlab.analysis.kspace.kz_func(kinetic, self.inner_potential, kx, ky)
            # A sampled field keeps the slit dimension after selecting one
            # plane. Its only possible root is a match at the selected kz.
            if (
                "kz" in out.coords
                and centered is not None
                and (
                    self.slit_axis in other_coord.dims or self.slit_axis in kinetic.dims
                )
            ):
                direct = centered & (other_coord == 0.0)
                out = out.where(
                    direct, out.kz.where(abs(out - out.kz) <= _KZ_ROOT_ATOL)
                )
            return out.transpose(*target_order, missing_dims="ignore")

        kz_coord = self._obj["kz"]
        plane = (self.slit_axis, "kz")

        def on_plane(value):
            return value.expand_dims(
                {d: self._obj.sizes[d] for d in plane if d not in value.dims}
            )

        kz_root = xr.apply_ufunc(
            functools.partial(
                _solve_hv_to_kz_roots_2d,
                inner_potential=self.inner_potential,
                slit_axis=self.slit_axis,
            ),
            kz_coord,
            on_plane(other_coord),
            on_plane(kinetic),
            slit_coord,
            centered if centered is not None else False,
            input_core_dims=[("kz",), plane, plane, (self.slit_axis,), ()],
            output_core_dims=[(self.slit_axis,)],
            vectorize=True,
            dask="parallelized",
            dask_gufunc_kwargs={"output_sizes": {self.slit_axis: slit_coord.size}},
            output_dtypes=[np.float64],
        )
        return kz_root.transpose(*target_order, missing_dims="ignore")

    @_only_momentum
    def hv_to_kz(self, hv: float | Iterable[float]) -> xr.DataArray:
        r"""Return :math:`k_z` for a given photon energy.

        At fixed binding energy, these values trace a constant-photon-energy
        curve on a :math:`k_\parallel`-:math:`k_z` map.

        Parameters
        ----------
        hv
            Photon energy in eV.

        Returns
        -------
        xarray.DataArray
            Calculated ``kz`` values in Å⁻¹ along the applicable ``eV``, in-plane
            momentum and independent scan dimensions. A scalar photon energy
            replaces the recorded scalar ``hv`` coordinate, if present. An array
            of photon energies adds an ``hv`` dimension with the supplied values.
            The converted intensity is unchanged.

        Notes
        -----
        The calculation uses the requested photon energies, binding energy and
        stored in-plane momentum coordinates. For a cut, transverse momentum is
        the in-plane component perpendicular to the slit. Missing binding energy
        or transverse momentum leaves a gap in the calculated ``kz`` values.

        If both binding energy and transverse momentum are independent of the
        converted ``kz`` axis, :math:`k_z` is evaluated directly from

        .. math::

            k_z = \sqrt{\frac{2 m_e}{\hbar^2}(E_k + V_0) - k_x^2 - k_y^2}.

        For a complete centered cut at fixed binding energy, this formula
        also gives :math:`k_z` outside the stored range.

        If either coordinate depends on ``kz``, the method solves the sampled
        fixed-point relation

        .. math::

            k_z = \sqrt{\frac{2 m_e}{\hbar^2}(E_k(k_z) + V_0) - k_{\mathrm{slit}}^2 -
            k_{\mathrm{other}}(k_z)^2}

        on the stored ``kz`` grid. Only adjacent valid samples can bracket a root.
        If several roots are present, a continuous branch is selected along the slit.
        Slices with no sampled solution return ``NaN``. The legacy angle-roundtrip
        path is only used when the orthogonal in-plane momentum is unavailable.

        """
        if isinstance(hv, Iterable) and not isinstance(hv, xr.DataArray):
            values = hv if isinstance(hv, np.ndarray) else np.asarray(tuple(hv))
            hv = xr.DataArray(values, coords={"hv": values})

        # The requested photon energies replace a singleton acquisition axis.
        data = self._obj
        if data.sizes.get("hv") == 1:
            data = data.isel(hv=0)
        if "hv" in data.coords and data.hv.ndim == 0 and np.ndim(hv) == 0:
            data = data.assign_coords(hv=xr.Variable((), hv, attrs=data.hv.attrs))
        # Promote float32 binding energies before computing the kinetic energy.
        geometry = erlab.analysis.kspace._geometry_value
        kinetic = geometry(hv) - self.analyzer_work_function + geometry(data.eV)

        # A gap in the converted scan must still give NaN for kz when selected
        # on its own. A missing run can reduce both coordinates to scalars.
        kinetic_values = np.asarray(kinetic, dtype=float)
        gap = False
        if not np.isfinite(kinetic_values).any() and data.eV.isnull().all():
            other = data.coords.get(data.kspace.other_axis)
            sampled = not {"kx", "ky", "kz"}.isdisjoint(data.eV.dims)
            if sampled or (other is not None and other.isnull().all()):
                hv_min, _ = self._finite_minmax(np.asarray(hv, dtype=float))
                gap = hv_min > 0
        if not gap:
            data.kspace._check_kinetic_energy(
                context="calculating kz from photon energy",
                kinetic_energy=kinetic_values,
                photon_energy=hv,
            )

        direct = data.kspace._hv_to_kz_from_stored_coords(kinetic)
        if direct is not None:
            return direct
        try:
            return data.kspace._hv_to_kz_legacy(kinetic)
        except (AttributeError, KeyError) as exc:
            raise ValueError(
                "`hv_to_kz` requires the orthogonal in-plane momentum coordinate or "
                "enough metadata to reconstruct it."
            ) from exc
