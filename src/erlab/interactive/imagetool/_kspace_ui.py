"""Controls and messages for momentum conversion."""

from __future__ import annotations

import html
import typing

import numpy as np
from qtpy import QtCore, QtWidgets

import erlab
from erlab._provenance._kspace_conversion import (
    _is_kspace_conversion_operation,
    kspace_configuration,
    kspace_input_coordinate_values,
)
from erlab.constants import AxesConfiguration

if typing.TYPE_CHECKING:
    from collections.abc import Mapping

    import xarray as xr

    from erlab._provenance._kspace_memory import KspaceConversionEstimate
    from erlab._provenance._model import ToolProvenanceOperation
    from erlab.interactive.imagetool.viewer import ImageSlicerArea

JACOBIAN_CORRECTION_TOOLTIP = (
    "Convert intensity per recorded angle to intensity per momentum interval. "
    "For photon-energy scans, apply the angular correction at each photon energy. "
    "This assumes density values and does not correct detector acceptance or flux."
)


def configuration_text(configuration: AxesConfiguration | int) -> str:
    configuration = AxesConfiguration(int(configuration))
    return f"Configuration {int(configuration)} ({configuration.name})"


def remap_input_coordinates(
    combo: QtWidgets.QComboBox,
    data: xr.DataArray,
    source: xr.DataArray,
    edited: frozenset[str],
) -> tuple[xr.DataArray, dict[str, float | None], set[str]] | None:
    """Check the new angle assignments before changing either editor."""
    configuration = combo.currentData()
    if configuration is None:
        return None
    try:
        mapped = data.kspace.as_configuration(configuration)
        values = kspace_input_coordinate_values(mapped)
        original = kspace_input_coordinate_values(
            source.kspace.as_configuration(configuration)
        )
    except ValueError as exc:
        # A scanned polar angle can become xi, which must be a scalar.
        with QtCore.QSignalBlocker(combo):
            combo.setCurrentIndex(combo.findData(int(data.kspace.configuration)))
        QtWidgets.QMessageBox.warning(combo, "Cannot change configuration", str(exc))
        return None
    changes = {
        name
        for name, value in values.items()
        if name in edited
        or (
            value is not None
            and ((base := original[name]) is None or not np.isclose(value, base))
        )
    }
    return mapped, values, changes


def initial_normal_emission_from_slicer_area(
    slicer_area: ImageSlicerArea,
    *,
    configuration: AxesConfiguration | int | None = None,
) -> tuple[tuple[float, float] | None, float | None]:
    """Return ktool-compatible normal-emission seed values from an ImageTool."""
    data = slicer_area.displayed_data
    dim_values = {
        str(dim): float(value)
        for dim, value in zip(
            slicer_area.array_slicer.physical_dims,
            slicer_area.current_values,
            strict=True,
        )
    }
    beta_value = dim_values.get("beta")
    if beta_value is None and "beta" in data.coords:
        beta_coord = data["beta"]
        if beta_coord.size == 1:
            beta_value = float(beta_coord.values)
    if "alpha" not in dim_values or beta_value is None:
        return None, None

    initial_normal_emission: tuple[float, float] = (dim_values["alpha"], beta_value)
    initial_delta: float | None = None
    guideline_dims = tuple(
        str(slicer_area.array_slicer.physical_dims[axis])
        for axis in slicer_area.main_image.display_axis
    )
    if slicer_area.main_image.is_guidelines_visible and set(guideline_dims) == {
        "alpha",
        "beta",
    }:
        guideline_values: dict[str, float] = {}
        for axis, value in zip(
            slicer_area.main_image.display_axis,
            slicer_area.main_image._guideline_offset,
            strict=True,
        ):
            dim = str(slicer_area.array_slicer.physical_dims[axis])
            if axis in slicer_area.array_slicer._nonuniform_axes_set:
                uniform_value = float(value)
                uniform_coord = np.asarray(
                    slicer_area.array_slicer.coords_uniform[axis], dtype=float
                )
                physical_coord = np.asarray(
                    slicer_area.array_slicer.coords[axis], dtype=float
                )
                value = float(
                    np.interp(
                        uniform_value,
                        uniform_coord,
                        physical_coord,
                    )
                )
            guideline_values[dim] = float(value)
        initial_normal_emission = (
            guideline_values["alpha"],
            guideline_values["beta"],
        )
        if configuration is None:
            configuration = kspace_configuration(data)
        elif not isinstance(configuration, AxesConfiguration):
            configuration = AxesConfiguration(int(configuration))
        delta_sign = -1.0
        if configuration == AxesConfiguration.Type2:
            delta_sign *= -1
        if guideline_dims == ("beta", "alpha"):
            delta_sign *= -1
        initial_delta = delta_sign * slicer_area.main_image._guideline_angle

    return initial_normal_emission, initial_delta


def rounded_spin_value(spin: QtWidgets.QDoubleSpinBox) -> float:
    return float(np.round(spin.value(), spin.decimals()))


def _format_bytes(value: int) -> str:
    return erlab.utils.formatting.format_nbytes(value)


def _format_sizes(sizes: Mapping[str, int]) -> str:
    if not sizes:
        return "scalar"
    return " × ".join(f"{axis}={size}" for axis, size in sizes.items())


def _format_numeric_mapping(
    mapping: Mapping[str, float | tuple[float, float]],
) -> str:
    parts: list[str] = []
    for axis, value in mapping.items():
        if isinstance(value, tuple):
            parts.append(f"{axis}=({value[0]:.6g}, {value[1]:.6g})")
        else:
            parts.append(f"{axis}={value:.6g}")
    return ", ".join(parts) if parts else "automatic"


def kspace_conversion_estimate_text(
    estimate: KspaceConversionEstimate,
    *,
    preview: bool = False,
) -> str:
    """Return concise inline feedback for a conversion estimate."""
    estimate_summary = (
        f"Output: {_format_sizes(estimate.output_sizes)}\n"
        f"Final array: {_format_bytes(estimate.final_bytes)}"
    )
    if estimate.is_safe:
        return estimate_summary
    if preview:
        return (
            "Preview unavailable.\n"
            f"{estimate_summary}\n"
            "Increase resolution or reduce bounds."
        )
    return (
        "Open in ImageTool unavailable.\n"
        f"{estimate_summary}\n"
        "Increase resolution or reduce bounds."
    )


def kspace_conversion_memory_dialog_title() -> str:
    return "Momentum Conversion Is Too Large"


def kspace_conversion_memory_dialog_text() -> str:
    return "The full converted volume would not fit in available memory."


def kspace_conversion_memory_dialog_info(
    estimate: KspaceConversionEstimate,
) -> str:
    return (
        f"Final array estimate: {_format_bytes(estimate.final_bytes)}. "
        "Increase the resolution value, reduce the bounds, or convert a smaller "
        "source volume."
    )


def kspace_conversion_memory_dialog_details(
    estimate: KspaceConversionEstimate,
) -> str:
    lines = [
        f"Output grid: {_format_sizes(estimate.output_sizes)}",
        f"Bounds: {_format_numeric_mapping(estimate.bounds)}",
        f"Resolution: {_format_numeric_mapping(estimate.resolution)}",
    ]
    return "<br>".join(html.escape(line) for line in lines)


def incomplete_kspace_conversion_edit_reason(
    operation: ToolProvenanceOperation,
) -> str | None:
    """Return the edit tooltip/message for standalone primitive kspace rows."""
    if not _is_kspace_conversion_operation(operation):
        return None
    return (
        "This kspace step is structured and replayable, but it is not part of a "
        "complete editable momentum-conversion group. To edit it in the conversion "
        "dialog, include the full operation set: `Set normal emission` and "
        "`Convert to momentum`. Configuration, work-function, and inner-potential "
        "steps and scalar input-coordinate assignments are optional setup rows."
    )
