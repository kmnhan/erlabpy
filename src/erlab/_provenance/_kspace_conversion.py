"""Build and edit momentum conversion operations without a window."""

from __future__ import annotations

import contextlib
import typing
import warnings
from dataclasses import dataclass

import numpy as np

import erlab
from erlab._provenance._model import (
    ToolProvenanceOperation,
    operation_group_range,
    stamp_operation_group,
    strip_operation_groups,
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
    from collections.abc import Collection, Hashable, Iterator, Mapping, Sequence

    import xarray as xr

_MISSING_WORK_FUNCTION_WARNING_RE = (
    r"^Analyzer work function not found in data attributes, assuming 4\.5 eV$"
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
    return isinstance(operation, _KSPACE_CONVERSION_TYPES)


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


def kspace_work_function(data: xr.DataArray) -> float:
    with ignore_missing_kspace_parameter_warnings():
        return float(data.kspace.analyzer_work_function)


def kspace_inner_potential(data: xr.DataArray) -> float:
    with ignore_missing_kspace_parameter_warnings():
        return float(data.kspace.inner_potential)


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
    # Round the calibrated angles once. Rounding after division shifts the
    # offsets when set_normal multiplies the raw angles by their scales.
    return (
        float(np.round(alpha, 5)) / data.kspace.alpha_scale,
        float(np.round(beta, 5)) / data.kspace.beta_scale,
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


def _conversion_step_key(step: ToolProvenanceOperation) -> str:
    if isinstance(step, AssignScalarCoordOperation):
        return f"coord:{step.coord_name}"
    if isinstance(step, _KSPACE_CONVERSION_TYPES):
        return step.op
    raise TypeError("Unexpected momentum conversion step")


def _conversion_settings(
    steps: tuple[ToolProvenanceOperation, ...],
) -> dict[str, typing.Any]:
    """Index optional setup steps and independently editable conversion fields."""
    settings: dict[str, typing.Any] = {}
    for step in strip_operation_groups(steps):
        if isinstance(step, KspaceSetNormalOperation | KspaceConvertOperation):
            settings.update(
                (name, getattr(step, name))
                for name in type(step).model_fields
                if name not in {"op", "group"}
            )
        else:
            settings[_conversion_step_key(step)] = step
    return settings


_GridEdit: typing.TypeAlias = tuple[str, str, int | None]


def _grid_changes(
    key: str, before: typing.Any, after: typing.Any, *, replace_axes: bool = False
) -> Iterator[_GridEdit]:
    if key not in {"bounds", "resolution"}:
        return
    before, after = before or {}, after or {}
    # A configuration change can replace the whole grid. Undo still needs
    # to remember which axes had automatic bounds or sampling.
    if replace_axes and before.keys() != after.keys():
        return
    for axis in sorted(before.keys() | after.keys()):
        if axis not in before or axis not in after:
            yield key, axis, None
        elif key == "bounds":
            for index in (0, 1):
                if before[axis][index] != after[axis][index]:
                    yield key, axis, index
        elif before[axis] != after[axis]:
            yield key, axis, None


def _angle_at_scale(angle: float, scale: float, target: float) -> float:
    # Changing scale preserves the calibrated angle. Remove roundoff in
    # the product before dividing again, including when Undo restores 1.
    return angle if scale == target else round(angle * scale, 12) / target


@dataclass(frozen=True)
class KspaceConversionEdit:
    """Values of the controls that changed during one explicit edit."""

    changes: Mapping[str, typing.Any]
    # Each change affects a whole axis or one of its two limits.
    grid_edits: tuple[_GridEdit, ...] = ()
    # Undo keeps the raw angle at its recorded scale and the position of
    # a removed setup step relative to the steps that follow it.
    angle: tuple[float, float] | None = None
    following: tuple[str, ...] = ()

    @classmethod
    def capture(
        cls,
        steps: tuple[ToolProvenanceOperation, ...],
        *,
        fields: Collection[str] = (),
        previous: tuple[ToolProvenanceOperation, ...] = (),
        axis: str | None = None,
        limit: int | None = None,
    ) -> KspaceConversionEdit:
        current = _conversion_settings(steps)
        grid = [] if axis is None else [(key, axis, limit) for key in fields]
        if previous:
            old = _conversion_settings(previous)
            fields = {
                k for k in old.keys() | current.keys() if old.get(k) != current.get(k)
            }
            for key in fields:
                grid.extend(
                    _grid_changes(
                        key, old.get(key), current.get(key), replace_axes=True
                    )
                )
        return cls({key: current.get(key) for key in fields}, tuple(grid))

    @classmethod
    def _recorded_setting(
        cls,
        key: str,
        values: Mapping[str, typing.Any],
        steps: tuple[ToolProvenanceOperation, ...],
    ) -> KspaceConversionEdit:
        changes = {key: values.get(key)}
        axis = key.removesuffix("_scale")
        if axis in {"alpha", "beta"}:
            return cls(changes, angle=(values[axis], values[axis + "_scale"] or 1.0))
        order = tuple(_conversion_step_key(step) for step in steps)
        if key in order and key != "assign_attrs":
            return cls(changes, following=order[order.index(key) + 1 :])
        return cls(changes)

    def history(
        self,
        before: tuple[ToolProvenanceOperation, ...],
        after: tuple[ToolProvenanceOperation, ...],
    ) -> Iterator[tuple[Hashable, KspaceConversionEdit, KspaceConversionEdit]]:
        old, new = _conversion_settings(before), _conversion_settings(after)
        for key in self.changes:
            if key in {"alpha", "beta"}:
                # Equal raw angles can give different normal emission offsets.
                first = old[key] * (old[key + "_scale"] or 1.0)
                last = new[key] * (new[key + "_scale"] or 1.0)
            else:
                first, last = old.get(key), new.get(key)
            if first == last:
                continue
            grid = tuple(_grid_changes(key, first, last))
            if not grid:
                yield (
                    key,
                    self._recorded_setting(key, old, before),
                    self._recorded_setting(key, new, after),
                )
            for cell in grid:
                yield (
                    cell,
                    KspaceConversionEdit({key: first}, (cell,)),
                    KspaceConversionEdit({key: last}, (cell,)),
                )

    def _update_angles(
        self, step: KspaceSetNormalOperation, updates: dict[str, typing.Any]
    ) -> None:
        for name in ("alpha", "beta"):
            scale = f"{name}_scale"
            current = getattr(step, scale) or 1.0
            if name in updates:
                if self.angle is not None:
                    updates[name] = _angle_at_scale(*self.angle, current)
            elif scale in updates:
                raw = getattr(step, name)
                # Restore the exact raw angle unless the user has independently
                # adjusted the normal since this edit.
                if self.angle is not None and raw == _angle_at_scale(
                    *self.angle, current
                ):
                    updates[name] = self.angle[0]
                else:
                    updates[name] = _angle_at_scale(raw, current, updates[scale] or 1.0)

    def apply(
        self, group: tuple[ToolProvenanceOperation, ...]
    ) -> tuple[ToolProvenanceOperation, ...]:
        if not _complete_kspace_conversion_group(group):
            raise ValueError("The output has no editable momentum conversion")
        values = _conversion_settings(group)
        grid: dict[str, dict[str, typing.Any]] = {}
        for key, axis, limit in self.grid_edits:
            edited = grid.setdefault(key, dict(values[key] or {}))
            if axis not in (self.changes[key] or {}):
                edited.pop(axis, None)
                continue
            value = self.changes[key][axis]
            if limit is not None and axis in edited:
                pair = list(edited[axis])
                pair[limit] = value[limit]
                value = tuple(pair)
            edited[axis] = value
        values.update(self.changes)
        for key, edited in grid.items():
            values[key] = edited or None
        # Moving a coordinate assignment past set_normal changes the offsets.
        # Only a newly explicit setting needs a position in the recorded order.
        order = [_conversion_step_key(step) for step in group]
        setup = (
            "assign_attrs",
            "kspace_configuration",
            *(f"coord:{name}" for name in _KSPACE_INPUT_COORDINATE_NAMES),
            "kspace_inner_potential",
            "kspace_work_function",
        )
        for i, key in enumerate(setup):
            if key not in self.changes or (value := values[key]) is None:
                continue
            if (
                not isinstance(value, _KSPACE_SETUP_TYPES)
                or _conversion_step_key(value) != key
            ):
                raise ValueError("Invalid momentum conversion edit")
            if key not in order:
                if self.following:
                    index = next(
                        j for j, name in enumerate(order) if name in self.following
                    )
                else:
                    index = next(
                        j for j, name in enumerate(order) if name not in setup[:i]
                    )
                order.insert(index, key)

        for step in group:
            if isinstance(step, KspaceSetNormalOperation | KspaceConvertOperation):
                updates = {
                    key: values[key]
                    for key in self.changes
                    if key in type(step).model_fields and key not in {"group", "op"}
                }
                if isinstance(step, KspaceSetNormalOperation):
                    self._update_angles(step, updates)
                values[step.op] = type(step).model_validate(step.model_dump() | updates)
        operations = [values[key] for key in order if values[key] is not None]
        if not _complete_kspace_conversion_group(operations):
            raise ValueError("Invalid momentum conversion edit")
        return stamp_operation_group(
            operations,
            kind=KSPACE_CONVERSION_GROUP_KIND,
            focuses=tuple(_focus_for_operation(op) for op in operations),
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
    if not operations or not isinstance(operations[-1], KspaceConvertOperation):
        return False
    if not all(_is_kspace_conversion_operation(step) for step in operations):
        return False
    keys = [_conversion_step_key(step) for step in operations]
    return (
        "kspace_set_normal" in keys
        and len(keys) == len(set(keys))
        and ("assign_attrs" not in keys or keys[0] == "assign_attrs")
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
