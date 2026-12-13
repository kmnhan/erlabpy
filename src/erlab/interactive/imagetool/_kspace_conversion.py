"""Shared momentum-conversion helpers for ImageTool and ktool."""

from __future__ import annotations

import contextlib
import html
import typing
import warnings

import numpy as np

import erlab
from erlab._provenance._model import (
    ToolProvenanceOperation,
    operation_group_range,
    stamp_operation_group,
)
from erlab._provenance._operations import (
    AssignAttrsOperation,
    AssignScalarCoordOperation,
    KspaceConfigurationOperation,
    KspaceConvertOperation,
    KspaceInnerPotentialOperation,
    KspaceSetNormalOperation,
    KspaceWorkFunctionOperation,
)
from erlab.accessors.kspace import IncompleteDataError
from erlab.constants import AxesConfiguration

if typing.TYPE_CHECKING:
    from collections.abc import Collection, Iterator, Mapping, Sequence

    import xarray as xr
    from qtpy import QtWidgets

    from erlab._provenance._kspace_memory import KspaceConversionEstimate
    from erlab.interactive.imagetool.viewer import ImageSlicerArea

_MISSING_WORK_FUNCTION_WARNING_RE = (
    r"^Analyzer work function not found in data attributes, assuming 4\.5 eV$"
)
JACOBIAN_CORRECTION_TOOLTIP = (
    "Convert intensity per recorded angle to intensity per momentum interval. "
    "For photon-energy scans, apply the angular correction at each photon energy. "
    "This assumes density values and does not correct detector acceptance or flux."
)
_MISSING_INNER_POTENTIAL_WARNING_RE = (
    r"^Inner potential not found in data attributes, assuming 10 eV$"
)
KSPACE_CONVERSION_GROUP_KIND = "kspace_conversion"
_FOCUS_INPUT_COORDINATES = "input_coordinates"
_FOCUS_CONFIGURATION = "configuration"
_FOCUS_WORK_FUNCTION = "work_function"
_FOCUS_INNER_POTENTIAL = "inner_potential"
_FOCUS_NORMAL = "normal_emission"
_FOCUS_CONVERT = "bounds_resolution"
_KSPACE_INPUT_COORDINATE_NAMES = ("hv", "eV", "beta", "xi", "chi")

_KSPACE_SETUP_TYPES = (
    AssignAttrsOperation,
    KspaceConfigurationOperation,
    AssignScalarCoordOperation,
    KspaceWorkFunctionOperation,
    KspaceInnerPotentialOperation,
    KspaceSetNormalOperation,
)
_KSPACE_CONVERSION_TYPES = (
    *_KSPACE_SETUP_TYPES,
    KspaceConvertOperation,
)


def _is_kspace_configuration_assignment(
    operation: ToolProvenanceOperation,
) -> bool:
    if not isinstance(operation, AssignAttrsOperation) or set(operation.attrs) != {
        "configuration"
    }:
        return False
    try:
        AxesConfiguration(int(operation.attrs["configuration"]))
    except (TypeError, ValueError):
        return False
    return True


def _is_kspace_conversion_operation(
    operation: ToolProvenanceOperation,
) -> bool:
    if isinstance(operation, AssignAttrsOperation):
        return _is_kspace_configuration_assignment(operation)
    if isinstance(operation, AssignScalarCoordOperation):
        return operation.coord_name in _KSPACE_INPUT_COORDINATE_NAMES
    return isinstance(
        operation,
        (
            KspaceConfigurationOperation,
            KspaceWorkFunctionOperation,
            KspaceInnerPotentialOperation,
            KspaceSetNormalOperation,
            KspaceConvertOperation,
        ),
    )


@contextlib.contextmanager
def ignore_missing_kspace_parameter_warnings() -> Iterator[None]:
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message=_MISSING_WORK_FUNCTION_WARNING_RE,
            category=UserWarning,
        )
        warnings.filterwarnings(
            "ignore",
            message=_MISSING_INNER_POTENTIAL_WARNING_RE,
            category=UserWarning,
        )
        yield


def configuration_text(configuration: AxesConfiguration | int) -> str:
    configuration = AxesConfiguration(int(configuration))
    return f"Configuration {int(configuration)} ({configuration.name})"


def kspace_configuration(data: xr.DataArray) -> AxesConfiguration | None:
    """Return the configured axes, or ``None`` when the attribute is absent."""
    try:
        return data.kspace.configuration
    except IncompleteDataError:
        return None


def assign_kspace_configuration(
    data: xr.DataArray,
    configuration: AxesConfiguration | int,
) -> xr.DataArray:
    """Assign a missing momentum-conversion configuration to a shallow copy."""
    return data.assign_attrs(configuration=int(AxesConfiguration(int(configuration))))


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


def kspace_work_function(data: xr.DataArray) -> float:
    with ignore_missing_kspace_parameter_warnings():
        return float(data.kspace.analyzer_work_function)


def kspace_inner_potential(data: xr.DataArray) -> float:
    with ignore_missing_kspace_parameter_warnings():
        return float(data.kspace.inner_potential)


def rounded_spin_value(spin: QtWidgets.QDoubleSpinBox) -> float:
    return float(np.round(spin.value(), spin.decimals()))


def kspace_input_coordinate_names(
    data: xr.DataArray,
    *,
    configuration: AxesConfiguration | int | None = None,
) -> tuple[str, ...]:
    """Return scalar coordinates that can be set for conversion."""
    if configuration is None:
        configuration = kspace_configuration(data)
    elif not isinstance(configuration, AxesConfiguration):
        configuration = AxesConfiguration(int(configuration))
    names = [
        name
        for name in ("hv", "eV")
        if name not in data.dims and (name not in data.coords or data[name].ndim == 0)
    ]
    if "beta" not in data.dims and (
        "beta" not in data.coords or data["beta"].ndim == 0
    ):
        names.append("beta")
    names.append("xi")
    if configuration in (
        AxesConfiguration.Type1DA,
        AxesConfiguration.Type2DA,
    ):
        names.append("chi")
    return tuple(names)


def kspace_input_coordinate_values(
    data: xr.DataArray,
    *,
    configuration: AxesConfiguration | int | None = None,
) -> dict[str, float | None]:
    """Return editable scalar coordinates with missing values left unresolved."""
    values: dict[str, float | None] = {}
    for name in kspace_input_coordinate_names(data, configuration=configuration):
        if name not in data.coords:
            values[name] = None
            continue
        coord = data[name]
        if coord.ndim != 0:
            raise ValueError(
                f"Coordinate {name!r} must be scalar for momentum conversion."
            )
        value = float(coord.values)
        if not np.isfinite(value):
            values[name] = None
            continue
        values[name] = value
    return values


def assign_kspace_input_coordinates(
    data: xr.DataArray,
    values: Mapping[str, float] | None = None,
) -> xr.DataArray:
    """Assign editable scalar coordinates to a shallow data copy."""
    coordinate_values = kspace_input_coordinate_values(data)
    if values is not None:
        unknown = set(values) - set(coordinate_values)
        if unknown:
            raise ValueError(
                "Coordinates are not editable for this momentum conversion: "
                + ", ".join(sorted(unknown))
            )
        coordinate_values.update({name: float(value) for name, value in values.items()})
    unresolved = [
        name
        for name, value in coordinate_values.items()
        if value is None or not np.isfinite(value)
    ]
    if unresolved:
        raise ValueError(
            "Momentum-conversion input coordinates must be assigned: "
            + ", ".join(unresolved)
        )
    return data.assign_coords(typing.cast("dict[str, float]", coordinate_values))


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


def normal_emission_angles(
    data: xr.DataArray,
    offsets: Mapping[str, float],
) -> tuple[float, float]:
    if "xi" not in data.coords:
        raise IncompleteDataError("coord", "xi")

    angle_params = {
        "delta": offsets["delta"],
        "xi": float(data["xi"].values),
        "xi0": offsets["xi"],
    }

    match data.kspace.configuration:
        case AxesConfiguration.Type1 | AxesConfiguration.Type2:
            angle_params["beta0"] = offsets["beta"]
        case _:
            if "chi" not in data.coords:
                raise IncompleteDataError("coord", "chi")
            angle_params["chi"] = float(data["chi"].values)
            angle_params["chi0"] = offsets["chi"]

    alpha, beta = erlab.analysis.kspace._normal_emission_from_angle_params(
        data.kspace.configuration, angle_params
    )
    return (
        float(np.round(alpha / data.kspace.alpha_scale, 5)),
        float(np.round(beta / data.kspace.beta_scale, 5)),
    )


def apply_kspace_parameters(
    data: xr.DataArray,
    *,
    source_data: xr.DataArray,
    work_function: float,
    inner_potential: float | None,
    force_work_function: bool = False,
    force_inner_potential: bool = False,
    offsets: Mapping[str, float] | None = None,
    normal_emission: tuple[float, float] | None = None,
    delta: float | None = None,
    alpha_scale: float | None = None,
    beta_scale: float | None = None,
) -> xr.DataArray:
    if offsets is not None:
        data.kspace.offsets = offsets
    elif normal_emission is not None:
        data.kspace.set_normal(
            normal_emission[0],
            normal_emission[1],
            delta=delta,
            alpha_scale=alpha_scale,
            beta_scale=beta_scale,
        )

    if data.kspace._has_hv and inner_potential is not None:
        with ignore_missing_kspace_parameter_warnings():
            current_v0 = source_data.kspace.inner_potential
        if (
            force_inner_potential
            or "inner_potential" not in source_data.attrs
            or not np.isclose(inner_potential, current_v0)
        ):
            data.kspace.inner_potential = inner_potential

    with ignore_missing_kspace_parameter_warnings():
        current_wf = source_data.kspace.analyzer_work_function
    if (
        force_work_function
        or "analyzer_work_function" not in source_data.attrs
        or not np.isclose(work_function, current_wf)
    ):
        data.kspace.analyzer_work_function = work_function
    return data


def kspace_conversion_operations(
    source_data: xr.DataArray,
    *,
    target_configuration: AxesConfiguration | int,
    source_configuration: AxesConfiguration | int | None = None,
    work_function: float,
    inner_potential: float | None,
    normal_emission: tuple[float, float],
    delta: float | None,
    bounds: dict[str, tuple[float, float]] | None,
    resolution: dict[str, float] | None,
    force_scalars: bool,
    alpha_scale: float | None = None,
    beta_scale: float | None = None,
    input_coordinates: Mapping[str, float] | None = None,
    edited_coordinates: Collection[str] = (),
    jacobian: bool = False,
) -> tuple[ToolProvenanceOperation, ...]:
    operations: list[ToolProvenanceOperation] = []
    focuses: list[str] = []
    target_configuration = AxesConfiguration(int(target_configuration))
    data_configuration = kspace_configuration(source_data)
    if source_configuration is None:
        if data_configuration is None:
            raise ValueError(
                "A source configuration is required for momentum conversion."
            )
        source_configuration = data_configuration
    source_configuration = AxesConfiguration(int(source_configuration))
    if data_configuration is None:
        operations.append(
            AssignAttrsOperation(attrs={"configuration": int(source_configuration)})
        )
        focuses.append(_FOCUS_CONFIGURATION)
        configured_data = assign_kspace_configuration(
            source_data,
            source_configuration,
        )
    else:
        configured_data = source_data
    if int(target_configuration) != int(source_configuration):
        operations.append(
            KspaceConfigurationOperation(configuration=int(target_configuration))
        )
        focuses.append(_FOCUS_CONFIGURATION)
        configured_data = configured_data.kspace.as_configuration(target_configuration)

    if input_coordinates is not None:
        editable_coordinates = set(kspace_input_coordinate_names(configured_data))
        unknown_coordinates = set(input_coordinates) - editable_coordinates
        if unknown_coordinates:
            raise ValueError(
                "Coordinates are not editable for this momentum conversion: "
                + ", ".join(sorted(unknown_coordinates))
            )
        for name in _KSPACE_INPUT_COORDINATE_NAMES:
            if name not in input_coordinates:
                continue
            value = float(input_coordinates[name])
            if not np.isfinite(value):
                raise ValueError(
                    f"Coordinate {name!r} must be finite for momentum conversion."
                )
            current = configured_data.coords.get(name)
            if (
                current is not None
                and current.ndim == 0
                and name not in edited_coordinates
                and float(current.values) == value
            ):
                continue
            operation = AssignScalarCoordOperation(coord_name=name, value=value)
            operations.append(operation)
            focuses.append(_FOCUS_INPUT_COORDINATES)
            configured_data = operation.apply(configured_data)

    if configured_data.kspace._has_hv and inner_potential is not None:
        with ignore_missing_kspace_parameter_warnings():
            current_v0 = configured_data.kspace.inner_potential
        if (
            force_scalars
            or "inner_potential" not in configured_data.attrs
            or not np.isclose(inner_potential, current_v0)
        ):
            operations.append(
                KspaceInnerPotentialOperation(inner_potential=float(inner_potential))
            )
            focuses.append(_FOCUS_INNER_POTENTIAL)

    with ignore_missing_kspace_parameter_warnings():
        current_wf = configured_data.kspace.analyzer_work_function
    if (
        force_scalars
        or "analyzer_work_function" not in configured_data.attrs
        or not np.isclose(work_function, current_wf)
    ):
        operations.append(
            KspaceWorkFunctionOperation(work_function=float(work_function))
        )
        focuses.append(_FOCUS_WORK_FUNCTION)

    def angle_scale(setting: float | None, current: float) -> float | None:
        # Keep a deliberate reset to 1, even on a scan with a different scale.
        if setting is None:
            return None if current == 1.0 else float(current)
        if not force_scalars and setting == current == 1.0:
            return None
        return float(setting)

    operations.append(
        KspaceSetNormalOperation(
            alpha=float(normal_emission[0]),
            beta=float(normal_emission[1]),
            delta=None if delta is None else float(delta),
            alpha_scale=angle_scale(alpha_scale, configured_data.kspace.alpha_scale),
            beta_scale=angle_scale(beta_scale, configured_data.kspace.beta_scale),
        )
    )
    focuses.append(_FOCUS_NORMAL)
    operations.append(
        KspaceConvertOperation(bounds=bounds, resolution=resolution, jacobian=jacobian)
    )
    focuses.append(_FOCUS_CONVERT)
    return stamp_operation_group(
        operations,
        kind=KSPACE_CONVERSION_GROUP_KIND,
        focuses=focuses,
    )


def _focus_for_operation(
    operation: ToolProvenanceOperation,
) -> str | None:
    if isinstance(operation, AssignAttrsOperation):
        if _is_kspace_configuration_assignment(operation):
            return _FOCUS_CONFIGURATION
        return None
    if isinstance(operation, AssignScalarCoordOperation):
        return _FOCUS_INPUT_COORDINATES
    if isinstance(
        operation,
        KspaceConfigurationOperation,
    ):
        return _FOCUS_CONFIGURATION
    if isinstance(
        operation,
        KspaceWorkFunctionOperation,
    ):
        return _FOCUS_WORK_FUNCTION
    if isinstance(
        operation,
        KspaceInnerPotentialOperation,
    ):
        return _FOCUS_INNER_POTENTIAL
    if isinstance(
        operation,
        KspaceSetNormalOperation,
    ):
        return _FOCUS_NORMAL
    if isinstance(
        operation,
        KspaceConvertOperation,
    ):
        return _FOCUS_CONVERT
    return None


def _complete_kspace_conversion_group(
    operations: Sequence[ToolProvenanceOperation],
) -> bool:
    if not operations or not isinstance(
        operations[-1],
        KspaceConvertOperation,
    ):
        return False
    setup_operations = operations[:-1]
    if not all(
        isinstance(operation, _KSPACE_SETUP_TYPES) for operation in setup_operations
    ):
        return False
    if (
        sum(
            isinstance(
                operation,
                KspaceSetNormalOperation,
            )
            for operation in setup_operations
        )
        != 1
    ):
        return False
    for operation_type in (
        AssignAttrsOperation,
        KspaceConfigurationOperation,
        KspaceWorkFunctionOperation,
        KspaceInnerPotentialOperation,
        KspaceSetNormalOperation,
    ):
        if (
            sum(isinstance(operation, operation_type) for operation in setup_operations)
            > 1
        ):
            return False
    input_coordinates = [
        operation.coord_name
        for operation in setup_operations
        if isinstance(operation, AssignScalarCoordOperation)
    ]
    if any(
        name not in _KSPACE_INPUT_COORDINATE_NAMES for name in input_coordinates
    ) or len(input_coordinates) != len(set(input_coordinates)):
        return False
    configuration_assignments = [
        operation
        for operation in setup_operations
        if isinstance(operation, AssignAttrsOperation)
    ]
    if configuration_assignments and (
        setup_operations[0] is not configuration_assignments[0]
        or not _is_kspace_configuration_assignment(configuration_assignments[0])
    ):
        return False
    return all(
        isinstance(operation, _KSPACE_CONVERSION_TYPES) for operation in operations
    )


def is_kspace_conversion_group(
    operations: Sequence[ToolProvenanceOperation],
    operation_index: int,
) -> tuple[int, int] | None:
    """Return the contiguous momentum-conversion operation range for an operation."""
    group = operation_group_range(
        operations,
        operation_index,
        kind=KSPACE_CONVERSION_GROUP_KIND,
    )
    if group is None:
        return None
    if not _complete_kspace_conversion_group(operations[group[0] : group[1]]):
        return None
    return group


def stamp_kspace_conversion_groups(
    operations: Sequence[ToolProvenanceOperation],
) -> tuple[ToolProvenanceOperation, ...]:
    """Stamp complete ungrouped kspace conversion runs in a console operation chain."""
    output = list(operations)
    index = 0
    while index < len(output):
        operation = output[index]
        if operation.group is not None or not _is_kspace_conversion_operation(
            operation
        ):
            index += 1
            continue
        start = index
        while (
            index < len(output)
            and output[index].group is None
            and _is_kspace_conversion_operation(output[index])
        ):
            if isinstance(
                output[index],
                KspaceConvertOperation,
            ):
                index += 1
                break
            index += 1
        stop = index
        if _complete_kspace_conversion_group(output[start:stop]):
            stamped = stamp_operation_group(
                output[start:stop],
                kind=KSPACE_CONVERSION_GROUP_KIND,
                focuses=tuple(
                    _focus_for_operation(group_operation)
                    for group_operation in output[start:stop]
                ),
            )
            output[start:stop] = stamped
        else:
            index = max(stop, start + 1)
    return tuple(output)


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
