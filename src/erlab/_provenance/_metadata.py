"""Resolve editor coordinates and metadata assignments in the accepted graph."""

from __future__ import annotations

import collections.abc
import dataclasses
import json
import typing

import numpy as np
import pydantic

import erlab
from erlab._provenance import Application, HistoryChange
from erlab._provenance._model import (
    ToolProvenanceOperation,
    ToolProvenanceSpec,
    _ProvenanceStepRef,
    compose_full_provenance,
    decode_provenance_value,
    encode_provenance_value,
    full_data,
    iter_operation_refs,
)
from erlab._provenance._operations import (
    AffineCoordOperation,
    AssignAttrsOperation,
    AssignScalarCoordOperation,
    BoxcarFilterOperation,
    DivideByCoordOperation,
    GaussianFilterOperation,
    NormalizeOperation,
    SortByOperation,
)

if typing.TYPE_CHECKING:
    from collections.abc import Callable, Hashable, Iterable, Sequence

    import xarray as xr

    from erlab._provenance import ProvenanceGraph

_AssignmentRef: typing.TypeAlias = _ProvenanceStepRef | str
MetadataFieldKind = typing.Literal["coordinate", "attribute"]
_MISSING = object()


def editor_coordinates(
    operations: Sequence[ToolProvenanceOperation], read: Callable[[], xr.DataArray]
) -> xr.DataArray | None:
    """Recover only the coordinates needed to open a terminal editor.

    These operations have editors that need no input intensities. A missing
    or ambiguous coordinate requires replay of the recorded prefix instead.
    """
    if len(operations) != 1:
        return None
    operation = operations[0]
    if not isinstance(
        operation,
        NormalizeOperation
        | BoxcarFilterOperation
        | GaussianFilterOperation
        | DivideByCoordOperation
        | SortByOperation
        | AffineCoordOperation,
    ):
        return None
    try:
        data = read().copy(deep=False)
        if isinstance(operation, NormalizeOperation):
            if not set(operation.dims).issubset(data.dims):
                return None
        elif isinstance(operation, BoxcarFilterOperation):
            if not set(operation.size).issubset(data.dims):
                return None
        elif isinstance(operation, GaussianFilterOperation):
            for dim in operation.sigma:
                if dim not in data.dims:
                    return None
                values = np.asarray(data[dim].values, dtype=np.float64)
                if (
                    values.size < 2
                    or np.allclose(np.diff(values), 0.0)
                    or not erlab.utils.array.is_uniform_spaced(values)
                ):
                    return None
        elif isinstance(operation, SortByOperation):
            for key in operation.variables:
                if key not in data.dims and data.coords[key].ndim != 1:
                    return None
        else:
            coord = data.coords[operation.coord_name]
            if not np.issubdtype(coord.dtype, np.number) or np.issubdtype(
                coord.dtype, np.complexfloating
            ):
                return None
            if isinstance(operation, AffineCoordOperation):
                if (
                    operation.scale == 0
                    or operation.offset_coord == operation.coord_name
                ):
                    return None
                offset = erlab.analysis.transform._coordinate_offset(
                    data,
                    operation.offset,
                    operation.offset_coord,
                    operation.offset_coord_sign,
                )
                original = (np.asarray(coord.values) - offset) / operation.scale
                if not np.all(np.isfinite(original)):
                    return None
                return data.assign_coords(
                    {operation.coord_name: coord.copy(data=original)}
                )
    except (KeyError, TypeError, ValueError, RuntimeError, OSError):
        return None
    return data


def _values_equal(left: typing.Any, right: typing.Any) -> bool:
    left = erlab.utils.misc._convert_to_native(left)
    right = erlab.utils.misc._convert_to_native(right)
    if type(left) is not type(right):
        return False
    if isinstance(left, list | tuple):
        return len(left) == len(right) and all(
            _values_equal(left_item, right_item)
            for left_item, right_item in zip(left, right, strict=True)
        )
    if isinstance(left, collections.abc.Mapping):
        if left.keys() != right.keys():
            return False
        return all(_values_equal(left[key], right[key]) for key in left)
    try:
        left_array = np.asarray(left)
        right_array = np.asarray(right)
    except Exception:
        return False
    if left_array.shape != right_array.shape:
        return False
    if left_array.dtype.kind != right_array.dtype.kind:
        return False
    try:
        return bool(np.array_equal(left_array, right_array, equal_nan=True))
    except TypeError:
        return bool(np.array_equal(left_array, right_array))


class MetadataField(pydantic.BaseModel):
    """Stable identity for one scalar coordinate or attribute column."""

    kind: MetadataFieldKind
    name: str

    model_config = pydantic.ConfigDict(frozen=True, extra="forbid")

    @pydantic.field_validator("name")
    @classmethod
    def _validate_name(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("Metadata field names cannot be empty.")
        return value

    def operation(self, value: typing.Any) -> ToolProvenanceOperation:
        if self.kind == "attribute":
            return AssignAttrsOperation(attrs={self.name: value}, per_frame=True)
        return AssignScalarCoordOperation(
            coord_name=self.name, value=value, per_frame=True
        )


@dataclasses.dataclass(frozen=True)
class MetadataCellEdit:
    field: MetadataField
    value: typing.Any = None
    revert: bool = False


def _field_value(data: xr.DataArray, field: MetadataField) -> typing.Any:
    if field.kind == "coordinate":
        if field.name not in data.coords or data.coords[field.name].ndim != 0:
            return _MISSING
        return data.coords[field.name].values[()]
    return data.attrs.get(field.name, _MISSING)


def _operation_value(
    operation: ToolProvenanceOperation, field: MetadataField
) -> typing.Any:
    if (
        field.kind == "coordinate"
        and isinstance(operation, AssignScalarCoordOperation)
        and operation.coord_name == field.name
    ):
        return operation.decoded_value
    if (
        field.kind == "attribute"
        and isinstance(operation, AssignAttrsOperation)
        and field.name in operation.attrs
    ):
        return operation.attrs[field.name]
    return _MISSING


def assignment_history(
    graph: ProvenanceGraph, uid: str
) -> tuple[
    str | ToolProvenanceSpec | None,
    typing.Literal["display", "source"],
    tuple[tuple[_AssignmentRef, ToolProvenanceOperation], ...],
]:
    """Return only assignments that can be edited independently on this image."""
    if uid in graph and graph.has_producer(source := graph.source_revision(uid)):
        steps = []
        for key in graph.reorderable_steps(uid):
            producer = graph.revision(key).producer
            if isinstance(producer, Application):
                steps.append((key, producer.operation))
        return source, "source", tuple(steps)
    if (selection := graph.declared_selection(uid)) is not None:
        selected = selection.selection_spec()
        if selected is not None:
            return selected, "source", tuple(iter_operation_refs(selected))
    spec = graph.initial_program(uid)
    return spec, "display", tuple(iter_operation_refs(spec))


def matching_assignments(
    operations: Sequence[tuple[_AssignmentRef, ToolProvenanceOperation]],
    data: xr.DataArray,
    fields: Sequence[MetadataField],
) -> dict[MetadataField, tuple[_AssignmentRef, ToolProvenanceOperation]]:
    unmatched = set(fields)
    matches: dict[MetadataField, tuple[_AssignmentRef, ToolProvenanceOperation]] = {}
    for ref, operation in reversed(operations):
        for field in tuple(unmatched):
            operation_value = _operation_value(operation, field)
            if operation_value is _MISSING:
                continue
            current_value = _field_value(data, field)
            if current_value is _MISSING or not _values_equal(
                operation_value, current_value
            ):
                continue
            matches[field] = (ref, operation)
            unmatched.remove(field)
    return matches


def _append_operations(
    spec: ToolProvenanceSpec | None,
    operations: Sequence[ToolProvenanceOperation],
) -> ToolProvenanceSpec:
    appended = full_data(*operations)
    if spec is None:
        return appended
    if spec.is_live_source:
        return spec.append_replacement_operations(*operations)
    composed = compose_full_provenance(spec, appended)
    if composed is None:
        raise RuntimeError("Could not compose metadata provenance.")
    return composed


def plan_assignments(
    graph: ProvenanceGraph,
    uid: str,
    current: xr.DataArray,
    edits: Sequence[MetadataCellEdit],
) -> (
    HistoryChange
    | tuple[
        typing.Literal["display", "source"],
        ToolProvenanceSpec,
        tuple[ToolProvenanceOperation, ...],
    ]
    | None
):
    """Edit the matching assignments and group new attributes into one step."""
    spec, scope, operation_refs = assignment_history(graph, uid)
    matches = matching_assignments(
        operation_refs, current, tuple(edit.field for edit in edits)
    )
    replacements: dict[_AssignmentRef, ToolProvenanceOperation | None] = {}
    patch_operations: list[ToolProvenanceOperation] = []
    added_coords: list[ToolProvenanceOperation] = []
    added_attrs: dict[Hashable, typing.Any] = {}
    removed_assignment = False

    for edit in edits:
        match = matches.get(edit.field)
        if edit.revert:
            if match is None:
                continue
            ref, original = match
            replacement = replacements.get(ref, original)
            if replacement is None:
                raise RuntimeError("Overlapping metadata assignments are invalid.")
            if isinstance(replacement, AssignAttrsOperation):
                attrs = dict(replacement.attrs)
                attrs.pop(edit.field.name, None)
                replacement = (
                    replacement.model_copy(update={"attrs": attrs}) if attrs else None
                )
            else:
                replacement = None
            replacements[ref] = replacement
            removed_assignment = True
            continue

        if match is not None and _values_equal(
            _field_value(current, edit.field), edit.value
        ):
            continue
        operation = edit.field.operation(edit.value)
        if match is not None:
            ref, original = match
            replacement = replacements.get(ref, original)
            if replacement is None:
                raise RuntimeError("Overlapping metadata assignments are invalid.")
            if isinstance(replacement, AssignAttrsOperation):
                attrs = dict(replacement.attrs)
                attrs[edit.field.name] = edit.value
                replacement = replacement.model_copy(
                    update={"attrs": attrs, "per_frame": True}
                )
            else:
                replacement = operation.model_copy(update={"group": replacement.group})
            replacements[ref] = replacement
            patch_operations.append(operation)
        elif edit.field.kind == "attribute":
            added_attrs[edit.field.name] = edit.value
        else:
            added_coords.append(operation)

    added_operations = [*added_coords]
    if added_attrs:
        added_operations.append(AssignAttrsOperation(attrs=added_attrs, per_frame=True))
    if not replacements and not added_operations:
        return None
    if (
        not isinstance(spec, str)
        and not replacements
        and (
            scope == "source"
            or not operation_refs
            or (spec is not None and spec.kind == "script")
        )
    ):
        # New assignments always edit the accepted image. The graph keeps
        # the raw frame for editing and applies the correction on replacement.
        spec = graph.source_revision(uid)
    if isinstance(spec, str):
        return HistoryChange(
            uid,
            spec,
            "amend",
            replacements=typing.cast(
                "dict[str, ToolProvenanceOperation | None]", replacements
            ),
            append=tuple(added_operations),
        )

    candidate = spec
    if replacements:
        if candidate is None:
            raise RuntimeError("Matching metadata assignments are unavailable.")
        for ref in sorted(
            typing.cast("Iterable[_ProvenanceStepRef]", replacements),
            key=lambda item: typing.cast("int", item.operation_index),
            reverse=True,
        ):
            replacement = replacements[ref]
            candidate = candidate._replace_operation_ref(
                ref, () if replacement is None else (replacement,)
            )

    if added_operations:
        candidate = _append_operations(candidate, added_operations)

    if candidate == spec:
        return None
    if candidate is None:
        raise RuntimeError("The edited metadata has no provenance.")

    terminal_edit = scope == "display" and not removed_assignment
    if replacements:
        first_changed = next(
            i for i, (key, _) in enumerate(operation_refs) if key in replacements
        )
        terminal_edit = terminal_edit and all(
            isinstance(operation, AssignScalarCoordOperation | AssignAttrsOperation)
            for _ref, operation in operation_refs[first_changed:]
        )
    patch = (*patch_operations, *added_operations) if terminal_edit else ()
    return scope, candidate, patch


class AcquisitionContextField(MetadataField):
    """A scalar assignment with a collision rule for newly loaded files."""

    value: typing.Any
    replace_existing: bool = False

    @pydantic.model_validator(mode="after")
    def _validate_value(self) -> typing.Self:
        decoded = self.decoded_value
        if (
            self.kind == "coordinate"
            and getattr(decoded, "ndim", None) != 0
            and not isinstance(decoded, str | bytes)
        ):
            try:
                iter(decoded)
            except TypeError:
                pass
            else:
                raise ValueError("Coordinates require a scalar value.")
        try:
            json.dumps(self.value)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                "Field values must have a stable serializable representation."
            ) from exc
        return self

    @classmethod
    def from_value(
        cls,
        *,
        kind: MetadataFieldKind,
        name: str,
        value: typing.Any,
        replace_existing: bool = False,
    ) -> typing.Self:
        return cls(
            kind=kind,
            name=name,
            value=encode_provenance_value(value),
            replace_existing=replace_existing,
        )

    @property
    def decoded_value(self) -> typing.Any:
        return decode_provenance_value(self.value)

    @property
    def key(self) -> tuple[MetadataFieldKind, str]:
        return self.kind, self.name


_ContextStatus = typing.Literal["add", "replace", "identical", "keep"]


@dataclasses.dataclass(frozen=True)
class ContextResolution:
    data: xr.DataArray
    operations: tuple[ToolProvenanceOperation, ...]
    statuses: tuple[_ContextStatus, ...]
    errors: tuple[str, ...] = ()

    @property
    def added(self) -> int:
        return self.statuses.count("add")

    @property
    def replaced(self) -> int:
        return self.statuses.count("replace")

    @property
    def identical(self) -> int:
        return self.statuses.count("identical")

    @property
    def kept(self) -> int:
        return self.statuses.count("keep")


def prepare_acquisition(
    data: xr.DataArray,
    fields: Sequence[AcquisitionContextField],
    validate: Callable[[xr.DataArray], None] | None,
) -> ContextResolution:
    """Apply the requested file metadata once and discard the whole batch on failure."""
    operations: list[ToolProvenanceOperation] = []
    attrs: dict[Hashable, typing.Any] = {}
    statuses: list[_ContextStatus] = []
    try:
        for field in fields:
            desired = field.decoded_value
            if (
                field.kind == "coordinate"
                and field.name in data.coords
                and data.coords[field.name].ndim
            ):
                # An array coordinate cannot be identical to a scalar. Avoid reading it.
                present = True
            else:
                value = _field_value(data, field)
                present = value is not _MISSING
                if present and _values_equal(value, desired):
                    statuses.append("identical")
                    continue
            if present and not field.replace_existing:
                statuses.append("keep")
                continue
            if field.kind == "attribute":
                attrs[field.name] = desired
            else:
                if attrs:
                    operations.append(AssignAttrsOperation(attrs=attrs, per_frame=True))
                    attrs = {}
                operations.append(field.operation(desired))
            statuses.append("replace" if present else "add")
        if attrs:
            operations.append(AssignAttrsOperation(attrs=attrs, per_frame=True))
        if not operations:
            return ContextResolution(data, (), tuple(statuses))
        processed = full_data(*operations).apply(data).rename(data.name)
        if validate is not None:
            validate(processed)
    except Exception as exc:
        return ContextResolution(data, (), tuple(statuses), (str(exc),))
    return ContextResolution(processed, tuple(operations), tuple(statuses))
