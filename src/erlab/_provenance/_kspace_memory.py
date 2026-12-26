"""Momentum grid estimates for interactive conversion and recorded execution."""

from __future__ import annotations

import dataclasses
import math
import typing

import numpy as np
import psutil

if typing.TYPE_CHECKING:
    import xarray as xr


_GIB = 1024**3


@dataclasses.dataclass(frozen=True)
class KspaceMemoryBudget:
    """Current physical-memory budget used by interactive conversion guards."""

    total_bytes: int
    available_bytes: int
    reserve_bytes: int
    safe_budget_bytes: int


@dataclasses.dataclass(frozen=True)
class KspaceConversionEstimate:
    """Estimated destination size and memory use for one momentum conversion."""

    input_dims: tuple[str, ...]
    output_dims: tuple[str, ...]
    axis_sizes: dict[str, int]
    output_sizes: dict[str, int]
    bounds: dict[str, tuple[float, float]]
    resolution: dict[str, float]
    total_points: int
    final_bytes: int
    peak_bytes: int
    memory: KspaceMemoryBudget

    @property
    def is_safe(self) -> bool:
        return self.final_bytes <= self.memory.available_bytes


class KspaceConversionMemoryError(MemoryError):
    """Raised when an interactive momentum conversion exceeds the memory budget."""

    def __init__(self, estimate: KspaceConversionEstimate) -> None:
        self.estimate = estimate
        super().__init__(
            "The requested momentum grid is too large for currently available memory."
        )


def system_memory_budget() -> KspaceMemoryBudget:
    """Return the adaptive physical-memory budget for interactive conversions."""
    memory = psutil.virtual_memory()
    total = int(memory.total)
    available = int(memory.available)
    reserve = min(max(2 * _GIB, int(0.2 * total)), int(0.5 * available))
    return KspaceMemoryBudget(
        total_bytes=total,
        available_bytes=available,
        reserve_bytes=reserve,
        safe_budget_bytes=max(0, available - reserve),
    )


def _validated_bounds(
    axis: str,
    lims: tuple[float, float],
) -> tuple[float, float]:
    lower, upper = float(lims[0]), float(lims[1])
    if not np.isfinite(lower) or not np.isfinite(upper):
        raise ValueError(f"Momentum bounds for {axis!r} must be finite.")
    if upper < lower:
        raise ValueError(f"Momentum bounds for {axis!r} must be increasing.")
    return lower, upper


def _validated_resolution(axis: str, resolution: float) -> float:
    resolution = float(resolution)
    if not np.isfinite(resolution) or resolution <= 0:
        raise ValueError(f"Momentum resolution for {axis!r} must be positive.")
    return resolution


def _momentum_axis_size(lims: tuple[float, float], resolution: float) -> int:
    return max(1, round((lims[1] - lims[0]) / resolution + 1))


def _conversion_dimension_mapping(
    data: xr.DataArray,
) -> tuple[
    tuple[str, ...],
    tuple[str, ...],
]:
    output_dims = list(data.kspace.momentum_axes)

    input_dims: list[str] = []
    for dim in tuple(output_dims):
        if dim == data.kspace.slit_axis and "alpha" in data.dims:
            input_dims.append("alpha")
        elif dim == data.kspace.other_axis and "beta" in data.dims:
            input_dims.append("beta")
        elif dim == "kz" and "hv" in data.dims:
            input_dims.append("hv")

    if data.kspace._has_eV and "eV" in data.dims:
        input_dims.append("eV")
        output_dims.append("eV")
    if "hv" in data.dims and not data.kspace._has_hv:
        input_dims.append("hv")
        output_dims.append("hv")

    return tuple(input_dims), tuple(output_dims)


def estimate_kspace_conversion(
    data: xr.DataArray,
    *,
    bounds: dict[str, tuple[float, float]] | None = None,
    resolution: dict[str, float] | None = None,
    jacobian: bool = False,
    memory: KspaceMemoryBudget | None = None,
) -> KspaceConversionEstimate:
    """Estimate interactive momentum-conversion allocation size without converting."""
    if bounds is None:
        bounds = {}
    if resolution is None:
        resolution = {}
    if memory is None:
        memory = system_memory_budget()

    effective_bounds: dict[str, tuple[float, float]] = {}
    effective_resolution: dict[str, float] = {}
    axis_sizes: dict[str, int] = {}
    momentum_axes = tuple(data.kspace.momentum_axes)
    estimated_bounds: dict[str, tuple[float, float]] = {}
    if any(axis not in bounds for axis in momentum_axes):
        estimated_bounds = data.kspace.estimate_bounds()

    for axis in momentum_axes:
        if axis in bounds:
            lims = _validated_bounds(axis, bounds[axis])
        elif axis in estimated_bounds:
            lims = _validated_bounds(axis, estimated_bounds[axis])
        else:
            continue

        if axis in resolution:
            res = _validated_resolution(axis, resolution[axis])
        else:
            res = data.kspace.estimate_resolution(axis, lims, from_numpoints=False)
            if axis == "kz":
                res_n = data.kspace.estimate_resolution(axis, lims, from_numpoints=True)
                res = min(res, res_n)
            res = _validated_resolution(axis, res)

        effective_bounds[axis] = lims
        effective_resolution[axis] = res
        axis_sizes[axis] = _momentum_axis_size(lims, res)

    input_dims, output_dims = _conversion_dimension_mapping(data)
    output_sizes: dict[str, int] = {}
    for dim in data.dims:
        if str(dim) not in input_dims:
            output_sizes[str(dim)] = int(data.sizes[dim])
    for dim in output_dims:
        if dim in axis_sizes:
            output_sizes[dim] = axis_sizes[dim]
        elif dim in data.sizes:
            output_sizes[dim] = int(data.sizes[dim])

    total_points = math.prod(output_sizes.values()) if output_sizes else 1
    final_bytes = int(total_points * np.dtype(np.float64).itemsize)
    peak_bytes = int(final_bytes * (len(input_dims) + 3))
    if jacobian:
        n_axes = sum(axis != "kz" for axis in momentum_axes)
        source_bytes = int(data.size * np.dtype(np.float64).itemsize)
        # Include source casts, weighting, derivative/error matrices, and the
        # roundoff accumulators and forward-map temporaries kept at one time.
        peak_bytes += (data.ndim + 4) * source_bytes + source_bytes * (
            4 * n_axes**2 + 12 * n_axes + 8
        )
    return KspaceConversionEstimate(
        input_dims=input_dims,
        output_dims=output_dims,
        axis_sizes=axis_sizes,
        output_sizes=output_sizes,
        bounds=effective_bounds,
        resolution=effective_resolution,
        total_points=total_points,
        final_bytes=final_bytes,
        peak_bytes=peak_bytes,
        memory=memory,
    )


def validate_kspace_conversion_memory(
    data: xr.DataArray,
    *,
    bounds: dict[str, tuple[float, float]] | None,
    resolution: dict[str, float] | None,
    jacobian: bool = False,
) -> KspaceConversionEstimate:
    """Return an estimate or raise if the interactive conversion is unsafe."""
    estimate = estimate_kspace_conversion(
        data,
        bounds=bounds,
        resolution=resolution,
        jacobian=jacobian,
    )
    if not estimate.is_safe:
        raise KspaceConversionMemoryError(estimate)
    return estimate
