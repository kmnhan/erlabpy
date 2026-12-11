"""Selection and dimension-transform provenance operations."""

from __future__ import annotations

import contextlib
import typing
from collections.abc import Collection, Hashable, Mapping, Sequence

import pydantic
import xarray as xr

import erlab
from erlab._provenance._calls import ArrayMethodOperation, AssignmentOperation, SetItem
from erlab._provenance._code import _format_selection_expr, _provenance_value_code
from erlab._provenance._model import (
    _SORT_COORD_ORDER_DERIVATION_LABEL,
    ConsoleCall,
    ConsoleOperationPattern,
    NullableProvenanceHashableTuple,
    ProvenanceHashable,
    ProvenanceHashableTuple,
    ProvenanceMapping,
    ToolProvenanceOperation,
    ToolProvenanceSpec,
    _console_values_equal,
    _format_derivation_value,
    decode_provenance_value,
    encode_provenance_value,
)


class ImageToolSelectionSourceBinding(pydantic.BaseModel):
    """Legacy ImageTool selection state used to build a source spec.

    Stores the parent dimension indices selected in an ImageTool plot. Current refresh
    paths materialize this once into explicit ``qsel`` or ``isel`` operations, then keep
    those operation arguments stable for later refreshes.
    """

    schema_version: typing.Literal[1] = 1
    kind: typing.Literal["imagetool_selection"] = "imagetool_selection"
    selection_mode: typing.Literal["qsel", "isel"] = "qsel"
    selection_indexers: ProvenanceMapping = pydantic.Field(default_factory=dict)
    selection_binned_dims: ProvenanceHashableTuple = ()
    crop_sel_indexers: ProvenanceMapping = pydantic.Field(default_factory=dict)
    crop_isel_indexers: ProvenanceMapping = pydantic.Field(default_factory=dict)
    transpose_dims: NullableProvenanceHashableTuple = None
    squeeze: bool = False

    model_config = pydantic.ConfigDict(
        frozen=True,
        arbitrary_types_allowed=True,
        extra="forbid",
    )

    def materialize(self, parent_data: xr.DataArray):
        """Build a source spec for the current parent data."""
        operations: list[ToolProvenanceOperation] = []
        selection_data = parent_data.copy(deep=False)
        selection_indexers = dict(self.selection_indexers)
        if selection_indexers:
            if self.selection_mode == "qsel":
                operation = QSelOperation(
                    kwargs=erlab.interactive.imagetool.slicer.qsel_args_from_indexers(
                        selection_data,
                        selection_indexers,
                        self.selection_binned_dims,
                    )
                )
            else:
                operation = IselOperation(kwargs=selection_indexers)
            operations.append(operation)

        crop_sel_indexers = dict(self.crop_sel_indexers)
        if crop_sel_indexers:
            crop_sel_kwargs: dict[Hashable, typing.Any] = {}
            for dim, selector in crop_sel_indexers.items():
                if dim not in selection_data.dims:
                    raise ValueError(f"Dimension `{dim}` not found in data")
                coord = selection_data[dim][selector].values
                if isinstance(selector, slice):
                    if coord.size == 0:
                        raise ValueError(f"Selection for dimension `{dim}` is empty")
                    crop_sel_kwargs[dim] = slice(
                        erlab.utils.misc._convert_to_native(coord[0]),
                        erlab.utils.misc._convert_to_native(coord[-1]),
                    )
                else:
                    crop_sel_kwargs[dim] = erlab.utils.misc._convert_to_native(coord)
            operations.append(SelOperation(kwargs=crop_sel_kwargs))

        crop_isel_indexers = dict(self.crop_isel_indexers)
        if crop_isel_indexers:
            operations.append(IselOperation(kwargs=crop_isel_indexers))

        if self.transpose_dims is not None:
            operations.append(TransposeOperation(dims=self.transpose_dims))
        if self.squeeze:
            operations.append(SqueezeOperation())
        return ToolProvenanceSpec(kind="selection").append_operations(*operations)


def _item_literal(value) -> bool:
    if value is None or type(value) in (bool, int, float, str):
        return True
    if isinstance(value, slice):
        return all(
            part is None or type(part) is int
            for part in (value.start, value.stop, value.step)
        )
    if type(value) in (tuple, list):
        return all(_item_literal(item) for item in value)
    if type(value) is dict:
        return all(
            _item_literal(key) and _item_literal(item) for key, item in value.items()
        )
    return False


def _item_key(key) -> bool:
    def indexer(value):
        return (
            type(value) in (int, bool)
            or isinstance(value, slice)
            or (type(value) is list and all(type(i) in (int, bool) for i in value))
        )

    if type(key) is tuple:
        return all(indexer(index) for index in key)
    if type(key) is dict:
        return all(indexer(index) for index in key.values())
    return type(key) is str or indexer(key)


class SetItemOperation(AssignmentOperation):
    """A recorded DataArray assignment with portable literal operands."""

    op: typing.Literal["set_item"] = "set_item"
    key: pydantic.JsonValue
    value: pydantic.JsonValue

    @classmethod
    def from_literals(cls, key, value) -> typing.Self | None:
        # Numeric array scalars, live handles and custom Python types can change
        # meaning when converted to JSON. Keep those on the existing edit path.
        try:
            if _item_literal(key) and _item_key(key) and _item_literal(value):
                return cls(
                    key=encode_provenance_value(key),
                    value=encode_provenance_value(value),
                )
        except (TypeError, RecursionError):
            # A recursive container or an unsupported dimension key cannot be stored.
            pass
        return None

    @pydantic.field_validator("key", "value")
    @classmethod
    def _validate_literal(cls, value, info: pydantic.ValidationInfo):
        decoded = decode_provenance_value(value)
        if not _item_literal(decoded) or (
            info.field_name == "key" and not _item_key(decoded)
        ):
            raise ValueError(f"Invalid literal assignment {info.field_name}")
        return value

    def assignment(self) -> SetItem:
        return SetItem(
            decode_provenance_value(self.key), decode_provenance_value(self.value)
        )

    def derivation_label(self) -> str:
        key = _format_derivation_value(decode_provenance_value(self.key))
        return f"Set item {key}"


class QSelOperation(ToolProvenanceOperation):
    op: typing.Literal["qsel"] = "qsel"
    batch_available: typing.ClassVar[bool] = True
    console_patterns: typing.ClassVar[tuple[ConsoleOperationPattern, ...]] = (
        ConsoleOperationPattern(
            accessor_path=("qsel",),
            kwargs_field="kwargs",
            mapping_kwarg="indexers",
        ),
    )
    kwargs: ProvenanceMapping = pydantic.Field(default_factory=dict)

    @property
    def decoded_kwargs(self) -> dict[Hashable, typing.Any]:
        return dict(self.kwargs)

    def apply(self, data: xr.DataArray) -> xr.DataArray:
        return data.qsel(self.decoded_kwargs)

    def derivation_label(self) -> str:
        return f"qsel({_format_derivation_value(self.kwargs)})"

    def expression_code(
        self, input_name: str, *, source_name: str | None = None
    ) -> str:
        return _format_selection_expr(input_name, "qsel", self.decoded_kwargs)


class IselOperation(ToolProvenanceOperation):
    op: typing.Literal["isel"] = "isel"
    batch_available: typing.ClassVar[bool] = True
    console_patterns: typing.ClassVar[tuple[ConsoleOperationPattern, ...]] = (
        ConsoleOperationPattern(
            dataarray_method="isel",
            kwargs_field="kwargs",
            mapping_kwarg="indexers",
            ignored_defaults={"drop": False, "missing_dims": "raise"},
        ),
    )
    kwargs: ProvenanceMapping = pydantic.Field(default_factory=dict)

    @property
    def decoded_kwargs(self) -> dict[Hashable, typing.Any]:
        return dict(self.kwargs)

    def apply(self, data: xr.DataArray) -> xr.DataArray:
        return data.isel(self.decoded_kwargs)

    def derivation_label(self) -> str:
        return f"isel({_format_derivation_value(self.kwargs)})"

    def expression_code(
        self, input_name: str, *, source_name: str | None = None
    ) -> str:
        return _format_selection_expr(input_name, "isel", self.decoded_kwargs)


class SelOperation(ToolProvenanceOperation):
    op: typing.Literal["sel"] = "sel"
    batch_available: typing.ClassVar[bool] = True
    console_patterns: typing.ClassVar[tuple[ConsoleOperationPattern, ...]] = (
        ConsoleOperationPattern(
            dataarray_method="sel",
            kwargs_field="kwargs",
            mapping_kwarg="indexers",
            ignored_defaults={"method": None, "tolerance": None, "drop": False},
        ),
    )
    kwargs: ProvenanceMapping = pydantic.Field(default_factory=dict)

    @property
    def decoded_kwargs(self) -> dict[Hashable, typing.Any]:
        return dict(self.kwargs)

    def apply(self, data: xr.DataArray) -> xr.DataArray:
        return data.sel(self.decoded_kwargs)

    def derivation_label(self) -> str:
        return f"sel({_format_derivation_value(self.kwargs)})"

    def expression_code(
        self, input_name: str, *, source_name: str | None = None
    ) -> str:
        return _format_selection_expr(input_name, "sel", self.decoded_kwargs)


class SortCoordOrderOperation(ToolProvenanceOperation):
    """Legacy serialized coordinate-order cleanup.

    Coordinate order only affects the DataArray representation, so canonical
    provenance specs discard this operation during validation.  Keep the model
    registered while schema-v2 workspaces remain supported; remove it together with
    the schema-v2 provenance migration.
    """

    op: typing.Literal["sort_coord_order"] = "sort_coord_order"
    coord_order: NullableProvenanceHashableTuple = None

    def apply(self, data: xr.DataArray) -> xr.DataArray:
        if self.coord_order is None:
            raise ValueError(
                "Legacy sort_coord_order provenance requires its saved parent context"
            )
        return erlab.utils.array.sort_coord_order(data, self.coord_order)

    def _apply_schema_v2(
        self,
        data: xr.DataArray,
        *,
        parent_data: xr.DataArray,
        authorization: object | None = None,
    ) -> xr.DataArray:
        """Replay the schema-v2 form that omitted ``coord_order``."""
        if self.coord_order is None:
            return erlab.utils.array.sort_coord_order(data, parent_data.coords.keys())
        return self.apply(data)

    def derivation_label(self) -> str:
        return _SORT_COORD_ORDER_DERIVATION_LABEL

    def expression_code(
        self, input_name: str, *, source_name: str | None = None
    ) -> str:
        if self.coord_order is not None:
            return (
                "erlab.utils.array.sort_coord_order("
                f"{input_name}, {_format_derivation_value(self.coord_order)})"
            )
        # See the schema-v2 compatibility note in apply().
        source_name = input_name if source_name is None else source_name
        return (
            "erlab.utils.array.sort_coord_order("
            f"{input_name}, {source_name}.coords.keys())"
        )


class SortByOperation(ToolProvenanceOperation):
    op: typing.Literal["sortby"] = "sortby"
    batch_available: typing.ClassVar[bool] = True
    variables: ProvenanceHashableTuple
    ascending: bool = True

    @classmethod
    def from_console_call(cls, call: ConsoleCall) -> ToolProvenanceOperation | None:
        if (
            call.has_extra_tracked_inputs
            or call.dataarray_method != "sortby"
            or call.accessor_path
            or len(call.args) > 1
        ):
            return None
        kwargs = dict(call.kwargs)
        ascending = kwargs.pop("ascending", True)
        if not isinstance(ascending, bool):
            return None
        if call.args:
            if "variables" in kwargs:
                return None
            variables = call.args[0]
        else:
            variables = kwargs.pop("variables", None)
        if kwargs or variables is None:
            return None
        variables = tuple(variables) if isinstance(variables, list) else (variables,)
        with contextlib.suppress(TypeError, ValueError, pydantic.ValidationError):
            return cls(variables=variables, ascending=ascending)
        return None

    @pydantic.field_validator("variables", mode="before")
    @classmethod
    def _validate_variables(cls, value: typing.Any) -> tuple[Hashable, ...]:
        value = decode_provenance_value(value)
        if callable(value) or isinstance(value, xr.DataArray):
            raise TypeError("sortby variables must be coordinate names")
        if isinstance(value, str) or not isinstance(value, Sequence):
            values = (value,)
        else:
            values = tuple(value)
        if not values:
            raise ValueError("sortby requires at least one variable")
        if any(callable(item) or isinstance(item, xr.DataArray) for item in values):
            raise TypeError("sortby variables must be coordinate names")
        return typing.cast("tuple[Hashable, ...]", values)

    def apply(self, data: xr.DataArray) -> xr.DataArray:
        variables: Hashable | list[Hashable] = (
            self.variables[0] if len(self.variables) == 1 else list(self.variables)
        )
        return data.sortby(variables, ascending=self.ascending)

    def derivation_label(self) -> str:
        label_kwargs = {"variables": self.variables, "ascending": self.ascending}
        return f"Sort By({_format_derivation_value(label_kwargs)})"

    def expression_code(
        self, input_name: str, *, source_name: str | None = None
    ) -> str:
        variables: Hashable | list[Hashable] = (
            self.variables[0] if len(self.variables) == 1 else list(self.variables)
        )
        args = erlab.utils._code._parse_single_arg(variables)
        if self.ascending:
            return f"{input_name}.sortby({args})"
        return f"{input_name}.sortby({args}, ascending=False)"


class SelectCoordOperation(ToolProvenanceOperation):
    op: typing.Literal["select_coord"] = "select_coord"
    coord_name: ProvenanceHashable

    def apply(self, data: xr.DataArray) -> xr.DataArray:
        return data.coords[self.coord_name].copy(deep=False)

    def derivation_label(self) -> str:
        label_kwargs = {"coord_name": self.coord_name}
        return f"Select Coordinate({_format_derivation_value(label_kwargs)})"

    def expression_code(
        self, input_name: str, *, source_name: str | None = None
    ) -> str:
        coord_name_code = erlab.utils._code._parse_single_arg(self.coord_name)
        return f"{input_name}.coords[{coord_name_code}]"


class ComputeOperation(ArrayMethodOperation):
    op: typing.Literal["compute"] = "compute"
    method: typing.ClassVar[str] = "compute"

    def arguments(self) -> tuple[()]:
        return ()

    def derivation_label(self) -> str:
        return "Load into memory"


class ChunkOperation(ToolProvenanceOperation):
    op: typing.Literal["chunk"] = "chunk"
    chunks: typing.Literal["auto"] | ProvenanceMapping
    auto_options: dict[str, str | float] = pydantic.Field(default_factory=dict)

    @classmethod
    def capture(cls, chunks: typing.Literal["auto"] | ProvenanceMapping) -> typing.Self:
        if chunks != "auto" and "auto" not in chunks.values():
            return cls(chunks=chunks)
        import dask

        return cls(
            chunks=chunks,
            auto_options={
                name: dask.config.get(name)
                for name in ("array.chunk-size", "array.chunk-size-tolerance")
            },
        )

    def apply(self, data: xr.DataArray) -> xr.DataArray:
        if not self.auto_options:
            return data.chunk(self.chunks)
        import dask

        with dask.config.set(self.auto_options):
            return data.chunk(self.chunks)

    def derivation_label(self) -> str:
        return f"Set chunks ({_provenance_value_code(self.chunks)})"

    def expression_code(
        self, input_name: str, *, source_name: str | None = None
    ) -> str:
        if self.auto_options:
            raise NotImplementedError
        return f"{input_name}.chunk({_provenance_value_code(self.chunks)})"

    def _statement_replay_code(
        self,
        input_name: str,
        *,
        output_name: str,
        source_name: str | None = None,
        reserved_names: Collection[str] = (),
    ) -> str:
        alias = "dask"
        while alias in {*reserved_names, input_name, output_name}:
            alias += "_"
        imported = "import dask" if alias == "dask" else f"import dask as {alias}"
        chunks = _provenance_value_code(self.chunks)
        return (
            f"{imported}\n"
            f"with {alias}.config.set({self.auto_options!r}):\n"
            f"    {output_name} = {input_name}.chunk({chunks})"
        )


class TransposeOperation(ArrayMethodOperation):
    method: typing.ClassVar[str] = "transpose"

    op: typing.Literal["transpose"] = "transpose"
    dims: NullableProvenanceHashableTuple = None

    @classmethod
    def from_console_call(cls, call: ConsoleCall) -> ToolProvenanceOperation | None:
        if (
            call.has_extra_tracked_inputs
            or call.dataarray_method != "transpose"
            or call.accessor_path
        ):
            return None
        kwargs = dict(call.kwargs)
        for key, default in {"transpose_coords": True, "missing_dims": "raise"}.items():
            if key not in kwargs:
                continue
            if not _console_values_equal(kwargs[key], default):
                return None
            kwargs.pop(key)
        if kwargs:
            return None
        with contextlib.suppress(TypeError, ValueError, pydantic.ValidationError):
            return cls(dims=tuple(call.args) or None)
        return None

    def arguments(self) -> tuple[typing.Any, ...]:
        return self.dims or ()

    def derivation_label(self) -> str:
        if self.dims:
            dims_tuple = tuple(self.dims)
            return f"transpose({_format_derivation_value(dims_tuple)})"
        return "transpose()"


class SqueezeOperation(ToolProvenanceOperation):
    op: typing.Literal["squeeze"] = "squeeze"
    batch_available: typing.ClassVar[bool] = True
    dims: NullableProvenanceHashableTuple = None
    drop: bool = False

    @classmethod
    def from_console_call(cls, call: ConsoleCall) -> ToolProvenanceOperation | None:
        if (
            call.has_extra_tracked_inputs
            or call.dataarray_method != "squeeze"
            or call.accessor_path
            or len(call.args) > 1
        ):
            return None
        kwargs = dict(call.kwargs)
        axis = kwargs.pop("axis", None)
        if not _console_values_equal(axis, None):
            return None
        drop = kwargs.pop("drop", False)
        if not isinstance(drop, bool):
            return None
        if call.args:
            if "dim" in kwargs:
                return None
            dim = call.args[0]
        else:
            dim = kwargs.pop("dim", None)
        if kwargs:
            return None
        if dim is None:
            return cls(drop=drop)
        dims = (dim,) if isinstance(dim, str) or not isinstance(dim, Sequence) else dim
        with contextlib.suppress(TypeError, ValueError, pydantic.ValidationError):
            return cls(
                dims=typing.cast("tuple[Hashable, ...]", tuple(dims)),
                drop=drop,
            )
        return None

    def apply(self, data: xr.DataArray) -> xr.DataArray:
        if self.dims is None:
            return data.squeeze(drop=self.drop)
        return data.squeeze(dim=tuple(self.dims), drop=self.drop)

    def derivation_label(self) -> str:
        label_kwargs: dict[str, typing.Any] = {}
        if self.dims is not None:
            label_kwargs["dim"] = tuple(self.dims)
        if self.drop:
            label_kwargs["drop"] = self.drop
        if label_kwargs:
            return f"squeeze({_format_derivation_value(label_kwargs)})"
        return "squeeze()"

    def expression_code(
        self, input_name: str, *, source_name: str | None = None
    ) -> str:
        kwargs: dict[str, typing.Any] = {}
        if self.dims is not None:
            kwargs["dim"] = tuple(self.dims)
        if self.drop:
            kwargs["drop"] = self.drop
        if not kwargs:
            return f"{input_name}.squeeze()"
        return f"{input_name}.squeeze({erlab.utils._code.format_kwargs(kwargs)})"


class RenameOperation(ArrayMethodOperation):
    method: typing.ClassVar[str] = "rename"

    op: typing.Literal["rename"] = "rename"
    name: str | None

    @classmethod
    def from_console_call(cls, call: ConsoleCall) -> ToolProvenanceOperation | None:
        if (
            call.has_extra_tracked_inputs
            or call.dataarray_method != "rename"
            or call.accessor_path
            or call.kwargs
            or len(call.args) != 1
            or isinstance(call.args[0], Mapping)
        ):
            return None
        with contextlib.suppress(TypeError, ValueError, pydantic.ValidationError):
            return cls(name=call.args[0])
        return None

    def arguments(self) -> tuple[typing.Any, ...]:
        return (self.name,)

    def derivation_label(self) -> str:
        return f"rename({_format_derivation_value(self.name)})"
