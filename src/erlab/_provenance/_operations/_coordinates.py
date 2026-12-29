"""Coordinate and metadata provenance operations."""

from __future__ import annotations

import contextlib
import typing
from collections.abc import Hashable, Mapping, Sequence

import numpy as np
import pydantic

import erlab
from erlab._provenance._calls import Call, CallOperation, InputRef
from erlab._provenance._code import _TUPLE_MARKER
from erlab._provenance._model import (
    ConsoleCall,
    ConsoleOperationPattern,
    ProvenanceHashable,
    ProvenanceHashableMapping,
    ProvenanceHashableTuple,
    ProvenanceMapping,
    ToolProvenanceOperation,
    _console_mapping_values,
    _format_derivation_value,
    _scalar_coord_value,
    _single_assign_coord,
    decode_provenance_value,
    encode_provenance_value,
)

if typing.TYPE_CHECKING:
    import xarray as xr


class SwapDimsOperation(CallOperation):
    op: typing.Literal["swap_dims"] = "swap_dims"
    history_output_name: typing.ClassVar[str] = "swapped"
    batch_available: typing.ClassVar[bool] = True
    console_patterns: typing.ClassVar[tuple[ConsoleOperationPattern, ...]] = (
        ConsoleOperationPattern(
            dataarray_method="swap_dims",
            kwargs_field="mapping",
            mapping_kwarg="dims_dict",
        ),
        ConsoleOperationPattern(
            target="erlab.analysis.transform.swap_to_coords",
            fields=("mapping",),
            defaults={"require_coords": True},
        ),
    )
    mapping: ProvenanceHashableMapping = pydantic.Field(default_factory=dict)
    # Older records and explicit xarray calls can create an unlabelled dimension.
    require_coords: bool = pydantic.Field(
        default=False, exclude_if=lambda value: not value
    )

    def invocation(self) -> Call:
        if self.require_coords:
            return Call.function(
                erlab.analysis.transform.swap_to_coords,
                args=(InputRef("data"), self.mapping),
            )
        return Call.method("swap_dims", args=(self.mapping,))

    def derivation_label(self) -> str:
        return f"Swap Dimensions({_format_derivation_value(self.mapping)})"


class RenameDimsCoordsOperation(CallOperation):
    op: typing.Literal["rename_dims_coords"] = "rename_dims_coords"
    history_output_name: typing.ClassVar[str] = "renamed"
    batch_available: typing.ClassVar[bool] = True
    mapping: ProvenanceHashableMapping = pydantic.Field(default_factory=dict)

    @classmethod
    def from_console_call(cls, call: ConsoleCall) -> ToolProvenanceOperation | None:
        if (
            call.has_extra_tracked_inputs
            or call.dataarray_method != "rename"
            or call.accessor_path
            or len(call.args) > 1
        ):
            return None
        mapping = _console_mapping_values(
            call.args, call.kwargs, mapping_kwargs=("new_name_or_name_dict",)
        )
        if mapping is None:
            return None
        if not mapping:
            return None
        with contextlib.suppress(TypeError, ValueError, pydantic.ValidationError):
            return cls(mapping=mapping)
        return None

    def invocation(self) -> Call:
        return Call.method("rename", args=(self.mapping,))

    def derivation_label(self) -> str:
        return f"Rename({_format_derivation_value(self.mapping)})"


class AffineCoordOperation(CallOperation):
    op: typing.Literal["affine_coord"] = "affine_coord"
    history_output_name: typing.ClassVar[str] = "edited"
    console_patterns: typing.ClassVar[tuple[ConsoleOperationPattern, ...]] = (
        ConsoleOperationPattern(
            target="erlab.analysis.transform.affine_coord",
            fields=("coord_name",),
            defaults={
                "scale": 1.0,
                "offset": 0.0,
                "offset_coord": None,
                "offset_coord_sign": 1,
            },
        ),
    )
    batch_available: typing.ClassVar[bool] = True
    coord_name: str
    scale: float
    offset: float
    offset_coord: str | None = pydantic.Field(
        default=None,
        exclude_if=lambda value: value is None,
    )
    offset_coord_sign: typing.Literal[-1, 1] = pydantic.Field(
        default=1,
        exclude_if=lambda value: value == 1,
    )

    @pydantic.field_validator("scale", "offset")
    @classmethod
    def _validate_finite_affine_value(cls, value: float) -> float:
        if not np.isfinite(value):
            raise ValueError("affine coordinate scale and offset must be finite")
        return value

    @pydantic.model_validator(mode="after")
    def _validate_offset_coord(self) -> typing.Self:
        if self.offset_coord == "":
            raise ValueError("affine offset coordinate name must not be empty")
        if self.offset_coord is None and self.offset_coord_sign != 1:
            raise ValueError(
                "affine offset coordinate sign requires an offset coordinate"
            )
        return self

    def validate_batch_input(self, data: xr.DataArray) -> None:
        erlab.analysis.transform._affine_coord_inputs(
            data,
            self.coord_name,
            self.offset,
            self.offset_coord,
            self.offset_coord_sign,
        )

    def invocation(self) -> Call:
        kwargs: dict[str, typing.Any] = {"scale": self.scale, "offset": self.offset}
        if self.offset_coord is not None:
            kwargs.update(
                offset_coord=self.offset_coord, offset_coord_sign=self.offset_coord_sign
            )
        return Call.function(
            erlab.analysis.transform.affine_coord,
            args=(InputRef("data"), self.coord_name),
            kwargs=kwargs,
        )

    def derivation_label(self) -> str:
        label_kwargs = {
            "coord_name": self.coord_name,
            "scale": self.scale,
            "offset": self.offset,
        }
        if self.offset_coord is not None:
            label_kwargs["offset_coord"] = self.offset_coord
            label_kwargs["offset_coord_sign"] = self.offset_coord_sign
        return f"Scale/Offset Coordinate({_format_derivation_value(label_kwargs)})"


class _CoordinateDataOperation(CallOperation):
    """Keep list-based records readable and retain the dtype of typed arrays."""

    history_output_name: typing.ClassVar[str] = "edited"

    batch_available: typing.ClassVar[bool] = True
    dtype: str | None = pydantic.Field(
        default=None, exclude_if=lambda value: value is None
    )

    @pydantic.model_validator(mode="before")
    @classmethod
    def _store_array(cls, fields: typing.Any) -> typing.Any:
        if not isinstance(fields, Mapping):
            return fields
        key = "values" if "values" in fields else "value"
        if isinstance(values := fields.get(key), np.ndarray | np.generic):
            items = values.tolist()
            fields = {**fields, key: items}
            if np.asarray(items).dtype != values.dtype:
                fields["dtype"] = values.dtype.str
        return fields


class _CoordinateValuesOperation(_CoordinateDataOperation):
    values: typing.Any

    @pydantic.field_validator("values", mode="before")
    @classmethod
    def _validate_values(cls, value: typing.Any) -> typing.Any:
        if isinstance(value, Mapping) and _TUPLE_MARKER in value:
            return value
        if not isinstance(value, (list, tuple)) and not np.isscalar(value):
            raise TypeError("Coordinate values must be array-like")
        return encode_provenance_value(value)

    @property
    def decoded_values(self) -> np.ndarray:
        return np.asarray(self._decode_stored_field(self.values), dtype=self.dtype)


class AssignCoordFromInputOperation(CallOperation):
    """Attach a coordinate supplied by another recorded calculation."""

    op: typing.Literal["assign_coord_from_input"] = "assign_coord_from_input"
    history_output_name: typing.ClassVar[str] = "edited"
    coord_name: ProvenanceHashable
    live_applicable: typing.ClassVar[bool] = False

    def input_slots(self) -> tuple[str, ...]:
        return ("coord",)

    def invocation(self) -> Call:
        return Call.method(
            "assign_coords", args=({self.coord_name: InputRef("coord")},)
        )

    def derivation_label(self) -> str:
        return f"Assign coordinate {self.coord_name!r} from input"


class AssignCoordsOperation(_CoordinateValuesOperation):
    op: typing.Literal["assign_coords"] = "assign_coords"
    coord_name: str
    console_patterns: typing.ClassVar[tuple[ConsoleOperationPattern, ...]] = (
        ConsoleOperationPattern(
            target="erlab.analysis.transform.replace_coord",
            fields=("coord_name", "values"),
        ),
    )

    def validate_batch_input(self, data: xr.DataArray) -> None:
        erlab.analysis.transform._replacement_coord(
            data, self.coord_name, self.decoded_values
        )

    def invocation(self) -> Call:
        return Call.function(
            erlab.analysis.transform.replace_coord,
            args=(InputRef("data"), self.coord_name, self.decoded_values),
        )

    def derivation_label(self) -> str:
        label_kwargs = {"coord_name": self.coord_name, "values": self.values}
        return f"Assign Coordinates({_format_derivation_value(label_kwargs)})"


class AssignScalarCoordOperation(_CoordinateDataOperation):
    op: typing.Literal["assign_scalar_coord"] = "assign_scalar_coord"
    per_frame: bool = pydantic.Field(default=False, exclude_if=lambda value: not value)
    coord_name: ProvenanceHashable
    value: typing.Any
    add_only: bool = pydantic.Field(default=False, exclude_if=lambda value: not value)
    console_patterns: typing.ClassVar[tuple[ConsoleOperationPattern, ...]] = (
        ConsoleOperationPattern(
            target="erlab.analysis.transform.assign_coord",
            fields=("coord_name", "value"),
            defaults={"add_only": False},
            ignored_defaults={"dim": None},
        ),
    )

    def frame_action(self) -> typing.Literal["correction"] | None:
        return "correction" if self.per_frame else None

    @classmethod
    def from_console_call(cls, call: ConsoleCall) -> ToolProvenanceOperation | None:
        coord = _single_assign_coord(call)
        if coord is None:
            return super().from_console_call(call)
        coord_name, value = coord
        if not _scalar_coord_value(value):
            return None
        with contextlib.suppress(TypeError, ValueError, pydantic.ValidationError):
            return cls(coord_name=coord_name, value=value)
        return None

    @pydantic.field_validator("value", mode="before")
    @classmethod
    def _validate_value(cls, value: typing.Any) -> typing.Any:
        encoded = encode_provenance_value(value)
        decoded = decode_provenance_value(encoded)
        if isinstance(decoded, (Mapping, Sequence)) and not isinstance(decoded, str):
            raise TypeError("scalar coordinate value must be scalar")
        return encoded

    @property
    def decoded_value(self) -> typing.Any:
        value = self._decode_stored_field(self.value)
        return value if self.dtype is None else np.asarray(value, dtype=self.dtype)[()]

    def validate_batch_input(self, data: xr.DataArray) -> None:
        erlab.analysis.transform._validate_coord_assignment(
            data, self.coord_name, self.decoded_value, dim=None, add_only=self.add_only
        )

    def invocation(self) -> Call:
        return Call.function(
            erlab.analysis.transform.assign_coord,
            args=(InputRef("data"), self.coord_name, self.decoded_value),
            kwargs={"add_only": True} if self.add_only else {},
        )

    def derivation_label(self) -> str:
        label_kwargs = {"coord_name": self.coord_name, "value": self.value}
        return f"Assign Scalar Coordinate({_format_derivation_value(label_kwargs)})"


class DropScalarCoordsOperation(CallOperation):
    op: typing.Literal["drop_scalar_coords"] = "drop_scalar_coords"
    history_output_name: typing.ClassVar[str] = "edited"
    batch_available: typing.ClassVar[bool] = True
    names: ProvenanceHashableTuple = pydantic.Field(min_length=1)
    console_patterns: typing.ClassVar[tuple[ConsoleOperationPattern, ...]] = (
        ConsoleOperationPattern(
            target="erlab.analysis.transform.drop_scalar_coords", fields=("names",)
        ),
    )

    @pydantic.field_validator("names", mode="before")
    @classmethod
    def _normalize_names(cls, value: typing.Any) -> typing.Any:
        return (value,) if isinstance(value, str) else value

    def validate_batch_input(self, data: xr.DataArray) -> None:
        erlab.analysis.transform._validate_scalar_coords(data, self.names)

    def invocation(self) -> Call:
        return Call.function(
            erlab.analysis.transform.drop_scalar_coords,
            args=(InputRef("data"), self.names),
        )

    def derivation_label(self) -> str:
        return f"Remove Scalar Coordinates({_format_derivation_value(self.names)})"


class AssignCoord1DOperation(_CoordinateValuesOperation):
    op: typing.Literal["assign_coord_1d"] = "assign_coord_1d"
    coord_name: ProvenanceHashable
    dim: ProvenanceHashable
    add_only: bool = pydantic.Field(default=False, exclude_if=lambda value: not value)
    preserve_order: bool = pydantic.Field(default=True, exclude_if=lambda value: value)
    console_patterns: typing.ClassVar[tuple[ConsoleOperationPattern, ...]] = (
        ConsoleOperationPattern(
            target="erlab.analysis.transform.assign_coord",
            fields=("coord_name", "values", "dim"),
            field_aliases={"value": "values"},
            defaults={"add_only": False},
        ),
    )

    @classmethod
    def from_console_call(cls, call: ConsoleCall) -> ToolProvenanceOperation | None:
        coord = _single_assign_coord(call)
        if coord is None:
            return super().from_console_call(call)
        coord_name, value = coord
        if isinstance(value, tuple) and len(value) == 2:
            dim, values = value
            if not isinstance(dim, Hashable) or (
                isinstance(dim, Sequence) and not isinstance(dim, str)
            ):
                return None
        elif call.receiver_data is not None and coord_name in call.receiver_data.dims:
            dim, values = coord_name, value
        else:
            return None
        # A raw xarray dimension assignment drops the old coordinate metadata
        # and can move the dimension coordinate to the end.
        with contextlib.suppress(TypeError, ValueError, pydantic.ValidationError):
            if isinstance(values, (np.ndarray, list, tuple)) and np.ndim(values) == 1:
                return cls(
                    coord_name=coord_name,
                    dim=dim,
                    values=values,
                    preserve_order=dim != coord_name,
                )
        return None

    def validate_batch_input(self, data: xr.DataArray) -> None:
        erlab.analysis.transform._validate_coord_assignment(
            data,
            self.coord_name,
            self.decoded_values,
            dim=self.dim,
            add_only=self.add_only,
        )

    def invocation(self) -> Call:
        if not self.preserve_order and not self.add_only:
            return Call.method(
                "assign_coords",
                args=({self.coord_name: (self.dim, self.decoded_values)},),
            )
        kwargs: dict[str, typing.Any] = {"dim": self.dim}
        if self.add_only:
            kwargs["add_only"] = True
        return Call.function(
            erlab.analysis.transform.assign_coord,
            args=(InputRef("data"), self.coord_name, self.decoded_values),
            kwargs=kwargs,
        )

    def derivation_label(self) -> str:
        label_kwargs = {
            "coord_name": self.coord_name,
            "dim": self.dim,
            "values": self.values,
        }
        return f"Assign 1D Coordinate({_format_derivation_value(label_kwargs)})"


class AssignAttrsOperation(CallOperation):
    op: typing.Literal["assign_attrs"] = "assign_attrs"
    per_frame: bool = pydantic.Field(default=False, exclude_if=lambda value: not value)
    history_output_name: typing.ClassVar[str] = "updated"
    batch_available: typing.ClassVar[bool] = True
    console_patterns: typing.ClassVar[tuple[ConsoleOperationPattern, ...]] = (
        ConsoleOperationPattern(dataarray_method="assign_attrs", kwargs_field="attrs"),
    )
    attrs: ProvenanceMapping = pydantic.Field(default_factory=dict)

    def frame_action(self) -> typing.Literal["correction"] | None:
        return "correction" if self.per_frame else None

    def invocation(self) -> Call:
        return Call.method("assign_attrs", args=(self.attrs,))

    def derivation_label(self) -> str:
        return f"Assign Attributes({_format_derivation_value(self.attrs)})"
