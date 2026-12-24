"""Selection and dimension-transform provenance operations."""

from __future__ import annotations

import contextlib
import functools
import typing
from collections.abc import Callable, Collection, Hashable, Mapping, Sequence

import numpy as np
import pydantic
import xarray as xr

import erlab
from erlab._provenance._calls import (
    ArrayMethodOperation,
    AssignmentOperation,
    Call,
    CallOperation,
    InputRef,
    SetItem,
)
from erlab._provenance._code import _code_uses_name_any_scope, _provenance_value_code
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


def _get_inc(coord):
    try:
        return coord[1] - coord[0]
    except IndexError:
        # Coord size is 1, assume increment of 1
        return 1


def qsel_args_from_indexers(
    data: xr.DataArray,
    indexers: Mapping[Hashable, slice | int],
    binned_dims: Sequence[Hashable],
) -> dict[Hashable, float]:
    """Build ``qsel`` keyword arguments from index selections.

    Parameters
    ----------
    data
        Data whose current coordinates should be used for the returned ``qsel`` values.
    indexers
        Dimension names mapped to integer indices or index slices.
    binned_dims
        Dimensions whose index slices should become ``qsel`` center and width
        arguments.

    Notes
    -----
    Dimensions without indexes use temporary coordinates from zero to ``n - 1``.
    This matches the positional selection behavior of :meth:`xarray.DataArray.qsel`.

    Returns
    -------
    dict
        Keyword arguments suitable for :meth:`xarray.DataArray.qsel`.

    Raises
    ------
    ValueError
        If a requested dimension is missing or a binned selection cannot be expressed
        by the current coordinate values.
    """
    for dim in indexers:
        if dim not in data.dims:
            raise ValueError(f"Dimension `{dim}` not found in data")

    temporary_coords = {
        dim: np.arange(data.sizes[dim]) for dim in indexers if dim not in data.indexes
    }
    selection_data = data.assign_coords(temporary_coords) if temporary_coords else data

    out: dict[Hashable, float] = {}
    binned_dim_set = set(binned_dims)

    for dim, selector in indexers.items():
        coord_values = selection_data[dim].values
        inc = _get_inc(coord_values)
        order = 3 if inc == 0 else erlab.utils.array.effective_decimals(inc)

        if dim in binned_dim_set:
            if not isinstance(selector, slice):
                raise ValueError(
                    f"Bin selection for dimension `{dim}` must be an index slice"
                )
            coord = selection_data[dim][selector].values
            if coord.size == 0:
                raise ValueError(f"Bin selection for dimension `{dim}` is empty")
            center = float(np.round(coord.mean(), order))
            width = float(np.abs(np.round(coord[-1] - coord[0] + inc, order)))

            out[dim] = center
            slice_obj = slice(center - width / 2, center + width / 2)
            if coord[0] > coord[-1]:
                slice_obj = slice(
                    slice_obj.stop,
                    slice_obj.start,
                    -slice_obj.step if slice_obj.step is not None else None,
                )

            if not np.allclose(selection_data[dim].sel({dim: slice_obj}).values, coord):
                raise ValueError(
                    "Bin does not contain the same values as the original data."
                )

            out[str(dim) + "_width"] = width
        else:
            out[dim] = float(np.round(coord_values[selector], order))

    return out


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
                    kwargs=qsel_args_from_indexers(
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
    """Assign a literal value or the array from another recorded calculation."""

    history_output_name: typing.ClassVar[str] = "derived"

    op: typing.Literal["set_item"] = "set_item"
    key: pydantic.JsonValue
    value: pydantic.JsonValue
    value_from_input: pydantic.StrictBool = pydantic.Field(
        default=False, exclude_if=lambda bound: not bound
    )

    @classmethod
    def from_literals(cls, key, value) -> typing.Self | None:
        return cls._capture(key, value, value_from_input=False)

    @classmethod
    def from_input(cls, key) -> typing.Self | None:
        return cls._capture(key, None, value_from_input=True)

    @classmethod
    def _capture(cls, key, value, *, value_from_input: bool) -> typing.Self | None:
        try:
            if _item_literal(key) and _item_key(key) and _item_literal(value):
                return cls(
                    key=encode_provenance_value(key),
                    value=encode_provenance_value(value),
                    value_from_input=value_from_input,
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

    @pydantic.model_validator(mode="after")
    def _validate_value(self) -> typing.Self:
        if self.value_from_input and self.value is not None:
            raise ValueError("A bound assignment cannot also store a literal value")
        return self

    def input_slots(self) -> tuple[str, ...]:
        return ("value",) if self.value_from_input else ()

    def assignment(self) -> SetItem:
        value = (
            InputRef("value")
            if self.value_from_input
            else decode_provenance_value(self.value)
        )
        return SetItem(decode_provenance_value(self.key), value)

    def apply_with_inputs(
        self,
        data: xr.DataArray,
        inputs: Mapping[str, xr.DataArray],
        *,
        authorization: object | None = None,
    ) -> xr.DataArray:
        return self.assignment().evaluate(data, inputs)

    def _statement_replay_code_with_inputs(
        self,
        input_name: str,
        inputs: Mapping[str, str],
        *,
        output_name: str,
        source_name: str | None = None,
        reserved_names: Collection[str] = (),
    ) -> str:
        return self.assignment().statement(
            input_name, output_name, inputs, reserved_names
        )

    def derivation_label(self) -> str:
        key = _format_derivation_value(decode_provenance_value(self.key))
        return f"Set item {key}"


class _SelectionOperation(CallOperation):
    history_output_name: typing.ClassVar[str] = "selected"
    batch_available: typing.ClassVar[bool] = True
    method: typing.ClassVar[str]
    kwargs: ProvenanceMapping = pydantic.Field(default_factory=dict)

    @property
    def decoded_kwargs(self) -> dict[Hashable, typing.Any]:
        return dict(self.kwargs)

    def invocation(self) -> Call:
        return Call.indexed_method(self.method, self.kwargs)

    def derivation_label(self) -> str:
        return f"{self.method}({_format_derivation_value(self.kwargs)})"


class QSelOperation(_SelectionOperation):
    option_independent = True
    op: typing.Literal["qsel"] = "qsel"
    method: typing.ClassVar[str] = "qsel"
    console_patterns: typing.ClassVar[tuple[ConsoleOperationPattern, ...]] = (
        ConsoleOperationPattern(
            accessor_path=(method,),
            kwargs_field="kwargs",
            mapping_kwarg="indexers",
            ignored_defaults={"func": "mean"},
        ),
    )


class IselOperation(_SelectionOperation):
    option_independent = True
    op: typing.Literal["isel"] = "isel"
    method: typing.ClassVar[str] = "isel"
    console_patterns: typing.ClassVar[tuple[ConsoleOperationPattern, ...]] = (
        ConsoleOperationPattern(
            dataarray_method=method,
            kwargs_field="kwargs",
            mapping_kwarg="indexers",
            ignored_defaults={"drop": False, "missing_dims": "raise"},
        ),
    )


class SelOperation(_SelectionOperation):
    option_independent = True
    op: typing.Literal["sel"] = "sel"
    method: typing.ClassVar[str] = "sel"
    console_patterns: typing.ClassVar[tuple[ConsoleOperationPattern, ...]] = (
        ConsoleOperationPattern(
            dataarray_method=method,
            kwargs_field="kwargs",
            mapping_kwarg="indexers",
            ignored_defaults={"method": None, "tolerance": None, "drop": False},
        ),
    )


class SortCoordOrderOperation(ToolProvenanceOperation):
    """Legacy serialized coordinate-order cleanup.

    Coordinate order only affects the DataArray representation, so canonical
    provenance specs discard this operation during validation.  Keep the model
    registered while schema-v2 workspaces remain supported; remove it together with
    the schema-v2 provenance migration.
    """

    option_independent = True
    op: typing.Literal["sort_coord_order"] = "sort_coord_order"
    coord_order: NullableProvenanceHashableTuple = None

    def apply(self, data: xr.DataArray) -> xr.DataArray:
        if self.coord_order is None:
            raise ValueError(
                "Legacy sort_coord_order provenance requires its saved parent context"
            )
        return erlab.utils.array.sort_coord_order(data, self.coord_order)

    def _schema_v2_call(
        self,
        *,
        parent_data: xr.DataArray,
        authorization: object | None = None,
    ) -> Callable[[xr.DataArray], xr.DataArray]:
        """Recover the coordinate order omitted by schema v2."""
        if self.coord_order is None:
            return functools.partial(
                erlab.utils.array.sort_coord_order, keys=tuple(parent_data.coords)
            )
        return self.apply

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


class SortByOperation(CallOperation):
    option_independent = True
    op: typing.Literal["sortby"] = "sortby"
    history_output_name: typing.ClassVar[str] = "sorted_data"
    batch_available: typing.ClassVar[bool] = True
    variables: ProvenanceHashableTuple
    ascending: bool = True

    @classmethod
    def from_console_call(cls, call: ConsoleCall) -> ToolProvenanceOperation | None:
        if (
            call.has_extra_tracked_inputs
            or call.dataarray_method != "sortby"
            or call.accessor_path
            or len(call.args) > 2
        ):
            return None
        kwargs = dict(call.kwargs)
        ascending = (
            call.args[1] if len(call.args) == 2 else kwargs.pop("ascending", True)
        )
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

    def invocation(self) -> Call:
        # A tuple can name one coordinate. Only a list specifies multiple keys.
        variables: Hashable | list[Hashable] = (
            self.variables[0] if len(self.variables) == 1 else list(self.variables)
        )
        return Call.method(
            "sortby",
            args=(variables,),
            kwargs={} if self.ascending else {"ascending": False},
        )

    def derivation_label(self) -> str:
        label_kwargs = {"variables": self.variables, "ascending": self.ascending}
        return f"Sort By({_format_derivation_value(label_kwargs)})"


class SelectCoordOperation(CallOperation):
    option_independent = True
    op: typing.Literal["select_coord"] = "select_coord"
    history_output_name: typing.ClassVar[str] = "coordinate"
    coord_name: ProvenanceHashable
    # Older records only specified a name, with xarray's usual lookup rules.
    associated_dims: NullableProvenanceHashableTuple = pydantic.Field(
        default=None, exclude_if=lambda value: value is None
    )

    def invocation(self) -> Call:
        return Call.function(
            erlab.analysis.transform.select_coord,
            args=(InputRef("data"), self.coord_name),
            kwargs=(
                {}
                if self.associated_dims is None
                else {"plot_dims": self.associated_dims}
            ),
        )

    def derivation_label(self) -> str:
        label_kwargs = {"coord_name": self.coord_name}
        return f"Select Coordinate({_format_derivation_value(label_kwargs)})"


class ComputeOperation(ArrayMethodOperation):
    option_independent = True
    op: typing.Literal["compute"] = "compute"
    history_output_name: typing.ClassVar[str] = "derived"
    method: typing.ClassVar[str] = "compute"

    def arguments(self) -> tuple[()]:
        return ()

    def derivation_label(self) -> str:
        return "Load into memory"


class Float64Operation(ArrayMethodOperation):
    """Convert a calculated result to the numeric type used by ImageTool."""

    option_independent = True
    history_output_name: typing.ClassVar[str] = "derived"
    op: typing.Literal["float64"] = "float64"
    method: typing.ClassVar[str] = "astype"

    def arguments(self) -> tuple[str]:
        return ("float64",)

    def derivation_label(self) -> str:
        return "Convert to float64 for display"


def _resolve_chunk_shapes(layouts, limit, *, tolerance=None):
    """Resolve block sizes for each variable without transferring array values."""
    import dask
    from dask.array.core import normalize_chunks

    # Only rechunking uses the tolerance. It has no per-call argument in
    # Dask, so that case always runs in a private interpreter.
    with (
        contextlib.nullcontext()
        if tolerance is None
        else dask.config.set({"array.chunk-size-tolerance": tolerance})
    ):
        return tuple(
            normalize_chunks(
                chunks, shape=shape, limit=limit, dtype=dtype, previous_chunks=previous
            )
            for chunks, shape, dtype, previous in layouts
        )


class ChunkOperation(CallOperation):
    op: typing.Literal["chunk"] = "chunk"
    history_output_name: typing.ClassVar[str] = "derived"
    chunks: typing.Literal["auto"] | ProvenanceMapping
    auto_options: dict[str, str | float] = pydantic.Field(default_factory=dict)

    @staticmethod
    def _option_names(
        chunks: typing.Literal["auto"] | ProvenanceMapping,
    ) -> tuple[str, ...]:
        if chunks == "auto" or "auto" in chunks.values():
            return ("array.chunk-size", "array.chunk-size-tolerance")
        return ()

    @pydantic.model_validator(mode="after")
    def _validate_options(self) -> typing.Self:
        names = self._option_names(self.chunks)
        if self.auto_options.keys() != set(names):
            if names:
                raise ValueError(
                    f"Auto Chunk requires the Dask settings {', '.join(names)}"
                )
            raise ValueError("Explicit chunks do not use automatic Dask settings")
        return self

    @classmethod
    def is_final_step(cls, spec: ToolProvenanceSpec | None) -> bool:
        """Keep explicit chunks when a legacy or standalone window reloads data."""
        steps = spec.operations if spec is not None else ()
        return bool(steps) and isinstance(steps[-1], cls)

    @classmethod
    def capture(cls, chunks: typing.Literal["auto"] | ProvenanceMapping) -> typing.Self:
        names = cls._option_names(chunks)
        if not names:
            return cls(chunks=chunks)
        import dask

        return cls(
            chunks=chunks,
            auto_options={name: dask.config.get(name) for name in names},
        )

    def invocation(self) -> Call:
        return Call.method("chunk", args=(self.chunks,))

    def evaluate(self, operands: Mapping[str, xr.DataArray]) -> xr.DataArray:
        if not self.auto_options:
            return super().evaluate(operands)
        from erlab._provenance._settings import ExecutionSettings

        data = operands["data"]
        requested = (
            dict.fromkeys(data.dims, "auto") if self.chunks == "auto" else self.chunks
        )
        if unknown := requested.keys() - set(data.dims):
            raise ValueError(f"Missing dimensions for chunking: {unknown}")

        # DataArray.chunk chooses a different grid for each auxiliary
        # coordinate, even when it has the same dimensions as the scan.
        coords = {
            name: var
            for name, var in data.coords.variables.items()
            if var.ndim and name not in data.xindexes
        }
        layouts = []
        for var in (data.variable, *coords.values()):
            chunks = tuple(
                requested.get(dim, var.chunksizes.get(dim, size))
                for dim, size in var.sizes.items()
            )
            layouts.append((chunks, var.shape, var.dtype, var.chunks))
        limit = self.auto_options["array.chunk-size"]
        if any(previous for _, _, _, previous in layouts):
            grids = ExecutionSettings().run_isolated(
                _resolve_chunk_shapes,
                layouts,
                limit,
                tolerance=self.auto_options["array.chunk-size-tolerance"],
            )
        else:
            grids = _resolve_chunk_shapes(layouts, limit)
        result = data.chunk(dict(zip(data.dims, grids[0], strict=True)))
        updates = {
            name: var.chunk(dict(zip(var.dims, grid, strict=True)))
            for (name, var), grid in zip(coords.items(), grids[1:], strict=True)
            if result.coords[name].chunks != grid
        }
        return result.assign_coords(updates) if updates else result

    def derivation_label(self) -> str:
        return f"Set chunks ({_provenance_value_code(self.chunks)})"

    def expression_code(
        self, input_name: str, *, source_name: str | None = None
    ) -> str:
        if self.auto_options:
            raise NotImplementedError
        return super().expression_code(input_name, source_name=source_name)

    def _statement_replay_code(
        self,
        input_name: str,
        *,
        output_name: str,
        source_name: str | None = None,
        reserved_names: Collection[str] = (),
    ) -> str:
        alias = "dask"
        while alias in {*reserved_names, output_name} or _code_uses_name_any_scope(
            input_name, alias
        ):
            alias += "_"
        imported = "import dask" if alias == "dask" else f"import dask as {alias}"
        expression = super().expression_code(input_name, source_name=source_name)
        return (
            f"{imported}\n"
            f"with {alias}.config.set({self.auto_options!r}):\n"
            f"    {output_name} = {expression}"
        )


class TransposeOperation(ArrayMethodOperation):
    option_independent = True
    history_output_name: typing.ClassVar[str] = "derived"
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


class SqueezeOperation(CallOperation):
    option_independent = True
    op: typing.Literal["squeeze"] = "squeeze"
    history_output_name: typing.ClassVar[str] = "squeezed"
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

    def invocation(self) -> Call:
        kwargs: dict[str, typing.Any] = {}
        if self.dims is not None:
            kwargs["dim"] = self.dims
        if self.drop:
            kwargs["drop"] = True
        return Call.method("squeeze", kwargs=kwargs)

    def derivation_label(self) -> str:
        kwargs = self.invocation().kwargs
        if kwargs:
            return f"squeeze({_format_derivation_value(kwargs)})"
        return "squeeze()"


class RenameOperation(ArrayMethodOperation):
    option_independent = True
    history_output_name: typing.ClassVar[str] = "derived"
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
