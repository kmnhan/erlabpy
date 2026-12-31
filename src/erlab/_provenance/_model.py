"""Helpers for recording, displaying, and replaying ImageTool provenance.

In the Manager, :class:`~erlab._provenance.ProvenanceGraph` records the inputs
and settings that produced each result. Its recipes identify the inputs for the
next update. A standalone ImageTool can keep the recorded calculation without
any links to open windows.

Use :class:`ToolProvenanceSpec` to describe a tool input or expose a result
through the tool interface. The source forms are as follows.

1. Live single-parent source specs.

   - Use :func:`full_data` when the derived tool should begin from the parent
     ImageTool's current array exactly as shown to the caller.

   - Use :func:`public_data` when the derived tool should begin from the parent
     ImageTool's physical data model.

   - Use :func:`selection` when the derived tool should begin from the public
     ImageTool selection model with physical coordinates.

2. Durable replay specs.

   - Use :func:`file_load` for data that can be reloaded from a recorded file source
     and replayed through an ordered sequence of :class:`ReplayStep` objects.

   - Use :func:`script` for saved programs and legacy console results. Script
     specs may reference any number of :class:`ScriptInput` records. Each input stores
     an immutable replay name, a historical display label, optional live manager node
     identity and role-specific ``node_snapshot_token``, whether it represents source
     or displayed data, an optional live-source transform, and an optional complete
     resolved-input provenance fallback. Concrete operations can bind semantic input
     slots to these records without storing Python code.

Each transformation is represented by a frozen
:class:`ToolProvenanceOperation` model whose serialized fields are safe to persist in
JSON. Nested fields keep their normal decoded Python types. Create a new operation
or spec to change a parameter.

If a user action needs several public API calls, record each call as an
operation. Use :class:`OperationGroupMarker` to let the user edit or copy
them together. Removing a group marker leaves the calculation unchanged.

Manager children opened from an ImageTool cursor or bin selection keep the explicit
``qsel`` or ``isel`` arguments generated when the child is opened. Legacy selection
source bindings are materialized once into a normal source spec before refresh.

Define a built-in calculation with :class:`~erlab._provenance._calls.CallOperation`.
Its ``invocation`` method describes a public function, method, or operator.
Use an :class:`~erlab._provenance._calls.InputRef` for each array argument and
ordinary Python values for parameters. Declare extra operands with
:meth:`ToolProvenanceOperation.input_slots`. A new operation also defines a
unique ``op`` discriminator and a derivation label. Its saved parameters drive
both evaluation and notebook code.
:class:`~erlab._provenance._calls.TupleOutputOperation` preserves notebook unpacking
when a function returns several outputs.
:class:`~erlab._provenance._calls.MetadataSetterOperation` describes a public setter.

Use the annotated provenance field aliases for hashable dimension identifiers
and mappings. For a user-editable group of steps, see :func:`stamp_operation_group`.
Use :attr:`ToolProvenanceOperation.console_patterns` when a console call maps
exactly to the operation. Export the class from the operation catalog and test
that executing its saved record and notebook code gives the expected array.

Parsing of serialized payloads happens only through :func:`parse_tool_provenance_spec`,
:func:`parse_tool_provenance_operation`, and :func:`parse_script_inputs`. Runtime
authoring code should create specs with :func:`full_data`, :func:`public_data`,
:func:`selection`, :func:`file_load`, or :func:`script`, then instantiate operation
models from
:mod:`erlab._provenance._operations` directly.
"""

from __future__ import annotations

import ast
import base64
import contextlib
import functools
import importlib
import inspect
import json
import keyword
import pathlib
import typing
import uuid
from collections.abc import Callable, Collection, Hashable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from numbers import Integral

import numpy as np
import pydantic
import xarray as xr

import erlab
from erlab._provenance._code import (
    _DATAARRAY_MARKER,
    _DATASET_MARKER,
    _FIT_DATASET_MARKER,
    _MAPPING_MARKER,
    _NDARRAY_MARKER,
    _RANGE_MARKER,
    _SLICE_MARKER,
    _TUPLE_MARKER,
    _CodeAnalyzer,
    _expression_receiver_code,
    _migrate_legacy_nonuniform_restore_code,
    _receiver_path,
    _script_codes_output_name,
    _validate_active_name,
)
from erlab._provenance._settings import ExecutionSettings
from erlab.extensions._models import _script_name_key, _validate_source_hash
from erlab.utils._code import format_kwargs

if typing.TYPE_CHECKING:
    from collections.abc import Iterator

    from erlab._provenance._document import RecordedHistory
    from erlab._provenance._records import RoutineSource
    from erlab._provenance._replay import ReplayGraph, ReplayStore
else:
    # The document uses the operation classes defined here. Resolve its model
    # lazily at the input boundary to keep the two modules importable.
    RecordedHistory = typing.Any

_SourceKind: typing.TypeAlias = typing.Literal["full_data", "public_data", "selection"]
_ReplayInputPolicy: typing.TypeAlias = typing.Literal["current", "restored"]
ScriptInputDataRole: typing.TypeAlias = typing.Literal["source", "displayed"]
FileLoadSourceStatus: typing.TypeAlias = typing.Literal[
    "loadable",
    "no-file-load-source",
    "missing-file",
    "no-replay-call",
    "missing-loader",
    "extension-disabled",
    "extension-approval-required",
    "extension-missing-source",
    "extension-missing-capability",
    "extension-hash-mismatch",
    "extension-unsupported-api",
    "extension-validation-failed",
]

_DEFAULT_REPLAY_SEED_CODE = "derived = data"
_PROMOTED_1D_SOURCE_ATTR = "_erlab_promoted_from_1d_source"
_SORT_COORD_ORDER_DERIVATION_LABEL = "Sort coordinates to parent order"
_SORT_COORD_ORDER_DERIVATION_CODE = (
    "derived = erlab.utils.array.sort_coord_order(derived, data.coords.keys())"
)


@dataclass(frozen=True)
class DerivationEntry:
    """One user-visible step in a provenance derivation listing."""

    label: str
    code: str | None
    copyable: bool = False


@dataclass(frozen=True)
class _ProvenanceStepRef:
    """Location of one replayable provenance row inside a spec."""

    kind: typing.Literal["start", "file_load", "operation", "script_input"]
    operation_index: int | None = None
    script_input_index: int | None = None


@dataclass(frozen=True)
class _ProvenanceDisplayRow:
    """One displayed provenance row with optional edit/replay references."""

    entry: DerivationEntry
    edit_ref: _ProvenanceStepRef | None = None
    replay_ref: _ProvenanceStepRef | None = None
    scope: typing.Literal["display", "source"] = "display"
    children: tuple[_ProvenanceDisplayRow, ...] = ()
    script_input_path: tuple[int, ...] = ()
    on_primary_chain: bool = True
    revision_id: str | None = None
    application_id: str | None = None
    block_revision: str | None = None
    edit_owner_uid: str | None = None
    is_display_filter: bool = False
    operation: ToolProvenanceOperation | None = field(
        default=None, compare=False, repr=False
    )
    recorded_input: ScriptInput | None = field(default=None, compare=False, repr=False)
    _children_factory: Callable[[], tuple[_ProvenanceDisplayRow, ...]] | None = field(
        default=None, compare=False, repr=False
    )
    _materialized_children_cache: tuple[_ProvenanceDisplayRow, ...] | None = field(
        default=None,
        init=False,
        compare=False,
        repr=False,
    )

    @property
    def is_layout(self) -> bool:
        return self.operation is not None and self.operation.frame_action() in (
            "layout",
            "storage",
        )

    @property
    def has_children(self) -> bool:
        return bool(self.children) or self._children_factory is not None

    def materialized_children(self) -> tuple[_ProvenanceDisplayRow, ...]:
        if self.children:
            return self.children
        if self._children_factory is None:
            return ()
        cached = self._materialized_children_cache
        if cached is None:
            cached = self._children_factory()
            object.__setattr__(self, "_materialized_children_cache", cached)
        return cached


@dataclass(frozen=True)
class _ProvenanceOperationBlockRef:
    """Complete operation range that must be handled as one structural block."""

    start: int
    stop: int


@dataclass(frozen=True)
class _ProvenanceReorderBlock:
    """One atomic provenance block exposed by the reorder dialog."""

    ref: _ProvenanceOperationBlockRef
    entries: tuple[DerivationEntry, ...]
    label: str | None = None
    tooltip: str | None = None


@dataclass(frozen=True)
class _ProvenanceReorderSectionRef:
    """Contiguous operation range that may be permuted."""

    start: int
    stop: int


@dataclass(frozen=True)
class _ProvenanceReorderSection:
    """Movable operation blocks bounded by fixed provenance semantics."""

    ref: _ProvenanceReorderSectionRef
    label: str
    blocks: tuple[_ProvenanceReorderBlock, ...]


@dataclass(frozen=True)
class _ProvenanceDisplayContext:
    """Cheap metadata known while streamlining provenance display rows."""

    dims: tuple[Hashable, ...] | None = None
    sizes: dict[Hashable, int] | None = None

    @classmethod
    def from_source(
        cls,
        parent_data: xr.DataArray | None,
    ) -> _ProvenanceDisplayContext:
        if parent_data is None:
            return cls()
        return cls(tuple(parent_data.dims), dict(parent_data.sizes))

    @staticmethod
    def _isel_indexer_size(indexer: typing.Any, size: int) -> tuple[bool, int | None]:
        if isinstance(indexer, slice):
            return True, len(range(*indexer.indices(size)))
        if isinstance(indexer, (bool, np.bool_)):
            return False, None
        if isinstance(indexer, (int, np.integer)):
            return True, None
        if isinstance(indexer, xr.DataArray):
            return False, None
        if isinstance(indexer, np.ndarray):
            if indexer.ndim == 0:
                return True, None
            if indexer.ndim != 1 or indexer.dtype == np.dtype(bool):
                return False, None
            return True, int(indexer.shape[0])
        if isinstance(indexer, range):
            return True, len(indexer)
        if isinstance(indexer, Sequence) and not isinstance(indexer, (bytes, str)):
            if len(indexer) and all(
                isinstance(item, (bool, np.bool_)) for item in indexer
            ):
                return False, None
            return True, len(indexer)
        return False, None

    def _with_dims(self, dims: Iterable[Hashable]) -> _ProvenanceDisplayContext:
        dims = tuple(dims)
        return type(self)(
            dims,
            None
            if self.sizes is None
            else {dim: self.sizes[dim] for dim in dims if dim in self.sizes},
        )

    def advance(self, operation: ToolProvenanceOperation) -> _ProvenanceDisplayContext:
        operation_name = getattr(operation, "op", None)
        if operation_name == "rename":
            return self
        if operation_name == "source_view":
            return self
        if operation_name in {"qsel", "sel"}:
            return (
                self if not getattr(operation, "decoded_kwargs", {}) else type(self)()
            )
        if operation_name == "isel":
            kwargs = getattr(operation, "decoded_kwargs", {})
            if not kwargs:
                return self
            if self.dims is None or self.sizes is None:
                return type(self)()
            dims = list(self.dims)
            sizes = dict(self.sizes)
            for dim, indexer in kwargs.items():
                if dim not in dims or dim not in sizes:
                    return type(self)()
                known, indexer_size = self._isel_indexer_size(indexer, sizes[dim])
                if not known:
                    return type(self)()
                if indexer_size is None:
                    dims.remove(dim)
                    sizes.pop(dim, None)
                else:
                    sizes[dim] = indexer_size
            return type(self)(
                tuple(dims),
                {dim: sizes[dim] for dim in dims if dim in sizes},
            )
        if operation_name == "transpose":
            if self.dims is None:
                return type(self)()
            operation_dims = getattr(operation, "dims", None)
            target_dims = (
                tuple(operation_dims)
                if operation_dims is not None
                else tuple(reversed(self.dims))
            )
            if set(target_dims) != set(self.dims) or len(target_dims) != len(self.dims):
                return type(self)()
            return self._with_dims(target_dims)
        if operation_name == "squeeze":
            if self.dims is None or self.sizes is None:
                return type(self)()
            operation_dims = getattr(operation, "dims", None)
            if operation_dims is None:
                return self._with_dims(
                    [dim for dim in self.dims if self.sizes.get(dim) != 1]
                )
            target_dims = tuple(operation_dims)
            if any(
                dim not in self.dims or dim not in self.sizes for dim in target_dims
            ):
                return type(self)()
            singleton_dims = [dim for dim in target_dims if self.sizes.get(dim) == 1]
            if not singleton_dims:
                return self
            if len(singleton_dims) != len(target_dims):
                return type(self)()
            return self._with_dims(
                dim for dim in self.dims if dim not in singleton_dims
            )
        return type(self)()


class OperationGroupMarker(pydantic.BaseModel):
    """Optional edit/copy metadata shared by a contiguous operation group."""

    kind: str
    id: str
    index: int
    size: int
    focus: str | None = pydantic.Field(
        default=None,
        exclude_if=lambda value: value is None,
    )

    model_config = pydantic.ConfigDict(frozen=True, extra="forbid")

    @pydantic.model_validator(mode="after")
    def _validate_marker(self) -> typing.Self:
        if not self.kind:
            raise ValueError("operation group kind must not be empty")
        if not self.id:
            raise ValueError("operation group id must not be empty")
        if self.index < 0:
            raise ValueError("operation group index must be non-negative")
        if self.size <= 0:
            raise ValueError("operation group size must be positive")
        if self.index >= self.size:
            raise ValueError("operation group index must be smaller than size")
        return self


def _encode_fit_dataset(value: xr.Dataset) -> str:
    from erlab.analysis.fit import _serialization as fit_serialization

    return base64.b64encode(
        fit_serialization.serialize_dataset(value).tobytes()
    ).decode("ascii")


def _decode_fit_dataset(value: typing.Any) -> xr.Dataset:
    from erlab.analysis.fit import _serialization as fit_serialization

    payload = (
        np.frombuffer(base64.b64decode(value.encode("ascii")), dtype=np.uint8)
        if isinstance(value, str)
        else value
    )
    return fit_serialization.deserialize_dataset(payload)


def _is_whole_array_rename_entry(entry: DerivationEntry) -> bool:
    code = entry.code
    if code is None:
        return False
    try:
        module = ast.parse(code, mode="exec")
    except SyntaxError:
        return False
    match module.body:
        case [
            ast.Assign(
                targets=[ast.Name(id=target_name, ctx=ast.Store())],
                value=ast.Call(
                    func=ast.Attribute(
                        value=ast.Name(id=receiver_name, ctx=ast.Load()),
                        attr="rename",
                    ),
                    args=args,
                    keywords=keywords,
                ),
            )
        ] if target_name == receiver_name:
            pass
        case _:
            return False

    if len(args) == 1 and not keywords:
        return isinstance(args[0], ast.Constant) and isinstance(
            args[0].value, (str, type(None))
        )
    if args or len(keywords) != 1:
        return False
    keyword = keywords[0]
    return (
        keyword.arg == "new_name_or_name_dict"
        and isinstance(keyword.value, ast.Constant)
        and isinstance(keyword.value.value, (str, type(None)))
    )


def _xarray_payload(value: xr.DataArray | xr.Dataset) -> dict[str, typing.Any]:
    """Collect the original variables for both saved arguments and Python.

    Even in array mode, xarray's to_dict converts timestamps to microseconds.
    """

    def variable(array: xr.DataArray) -> dict[str, typing.Any]:
        return {"dims": array.dims, "attrs": array.attrs, "data": array.values}

    coords = {k: variable(v) for k, v in value.coords.items()}
    if isinstance(value, xr.DataArray):
        return {**variable(value), "name": value.name, "coords": coords}
    return {
        "attrs": value.attrs,
        "coords": coords,
        "data_vars": {k: variable(v) for k, v in value.data_vars.items()},
    }


def _encode_array(
    value: np.ndarray | np.datetime64 | np.timedelta64,
) -> dict[str, typing.Any]:
    array = np.asarray(value)
    dtype = array.dtype
    if dtype.hasobject:
        if dtype.fields:
            raise TypeError("Cannot record structured arrays with object fields")
        items = encode_provenance_value(array.ravel().tolist())
    else:
        # Preserve units, nonfinite values and the exact bits of large integers.
        items = base64.b64encode(array.tobytes()).decode("ascii")
    return {
        "dtype": encode_provenance_value(dtype.descr) if dtype.fields else dtype.str,
        "shape": list(array.shape) if isinstance(value, np.ndarray) else None,
        "data": items,
    }


def _decode_array(payload: dict[str, typing.Any]) -> typing.Any:
    dtype = np.dtype(decode_provenance_value(payload["dtype"]))
    items = payload["data"]
    if dtype.hasobject:
        if dtype.fields or not isinstance(items, list):
            raise ValueError("Invalid provenance object array")
        array = np.empty(len(items), dtype=object)
        array[:] = decode_provenance_value(items)
    else:
        raw = base64.b64decode(items, validate=True)
        array = np.frombuffer(raw, dtype=dtype).copy()
    shape = payload["shape"]
    return array.reshape(())[()] if shape is None else array.reshape(tuple(shape))


def encode_provenance_value(value: typing.Any) -> typing.Any:
    """Encode non-JSON provenance values into a JSON-safe representation."""
    if isinstance(value, xr.Dataset):
        if any(str(var).endswith("modelfit_results") for var in value.data_vars):
            return {_FIT_DATASET_MARKER: _encode_fit_dataset(value)}
        return {_DATASET_MARKER: encode_provenance_value(_xarray_payload(value))}
    if isinstance(value, xr.DataArray):
        return {_DATAARRAY_MARKER: encode_provenance_value(_xarray_payload(value))}
    if isinstance(value, np.ndarray | np.datetime64 | np.timedelta64):
        return {_NDARRAY_MARKER: _encode_array(value)}
    if isinstance(value, slice):
        return {
            _SLICE_MARKER: [
                encode_provenance_value(value.start),
                encode_provenance_value(value.stop),
                encode_provenance_value(value.step),
            ]
        }
    if isinstance(value, range):
        return {_RANGE_MARKER: [value.start, value.stop, value.step]}
    if isinstance(value, tuple):
        return {_TUPLE_MARKER: [encode_provenance_value(item) for item in value]}
    if isinstance(value, list):
        return [encode_provenance_value(item) for item in value]
    if isinstance(value, Mapping):
        return {
            _MAPPING_MARKER: [
                [_encode_provenance_hashable(key), encode_provenance_value(item)]
                for key, item in value.items()
            ]
        }
    return erlab.utils.misc._convert_to_native(value)


def decode_provenance_value(
    value: typing.Any,
    *,
    allow_code_payload: bool = False,
) -> typing.Any:
    """Decode values produced by :func:`encode_provenance_value`.

    Opaque lmfit results can restore Python callables. They remain encoded unless the
    caller is an authorized execution boundary.
    """
    if isinstance(value, Mapping):
        if _FIT_DATASET_MARKER in value:
            if not allow_code_payload:
                raise ValueError(
                    "Opaque lmfit result payload requires code authorization"
                )
            return _decode_fit_dataset(value[_FIT_DATASET_MARKER])
        if _NDARRAY_MARKER in value:
            return _decode_array(value[_NDARRAY_MARKER])
        if _DATASET_MARKER in value or _DATAARRAY_MARKER in value:
            dataset = _DATASET_MARKER in value
            payload = value[_DATASET_MARKER if dataset else _DATAARRAY_MARKER]
            # Released files used plain xarray dictionaries with list data.
            if _MAPPING_MARKER in payload:
                payload = decode_provenance_value(payload)
            return (
                xr.Dataset.from_dict(payload)
                if dataset
                else xr.DataArray.from_dict(payload)
            )
        if _RANGE_MARKER in value:
            start, stop, step = value[_RANGE_MARKER]
            return range(start, stop, step)
        if _SLICE_MARKER in value:
            start, stop, step = typing.cast("list[typing.Any]", value[_SLICE_MARKER])
            return slice(
                decode_provenance_value(start, allow_code_payload=allow_code_payload),
                decode_provenance_value(stop, allow_code_payload=allow_code_payload),
                decode_provenance_value(step, allow_code_payload=allow_code_payload),
            )
        if _TUPLE_MARKER in value:
            return tuple(
                decode_provenance_value(item, allow_code_payload=allow_code_payload)
                for item in typing.cast("list[typing.Any]", value[_TUPLE_MARKER])
            )
        if _MAPPING_MARKER in value:
            return {
                decode_provenance_value(
                    key, allow_code_payload=allow_code_payload
                ): decode_provenance_value(item, allow_code_payload=allow_code_payload)
                for key, item in typing.cast(
                    "list[list[typing.Any]]", value[_MAPPING_MARKER]
                )
            }
        return {
            decode_provenance_value(
                key, allow_code_payload=allow_code_payload
            ): decode_provenance_value(item, allow_code_payload=allow_code_payload)
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [
            decode_provenance_value(item, allow_code_payload=allow_code_payload)
            for item in value
        ]
    if isinstance(value, np.datetime64 | np.timedelta64):
        return value
    return erlab.utils.misc._convert_to_native(value)


def _normalize_provenance_hashable(value: typing.Any) -> Hashable:
    value = erlab.utils.misc._convert_to_native(value)
    if isinstance(value, tuple):
        return tuple(_normalize_provenance_hashable(item) for item in value)
    if value is None or isinstance(value, (str, int, float, bool)):
        return typing.cast("Hashable", value)
    raise TypeError(
        "provenance hashable fields only support str, int, float, bool, None, "
        "and tuples composed of those values"
    )


def _encode_provenance_hashable(value: typing.Any) -> typing.Any:
    normalized = _normalize_provenance_hashable(value)
    if isinstance(normalized, tuple):
        return {
            _TUPLE_MARKER: [_encode_provenance_hashable(item) for item in normalized]
        }
    return normalized


def _redact_opaque_fit_results(value: typing.Any) -> typing.Any:
    """Return a display-safe copy that never decodes an opaque fit result."""
    if isinstance(value, Mapping):
        if _FIT_DATASET_MARKER in value:
            return "<saved lmfit result>"
        return {
            _redact_opaque_fit_results(key): _redact_opaque_fit_results(item)
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [_redact_opaque_fit_results(item) for item in value]
    return value


def _format_derivation_value(value: typing.Any) -> str:
    decoded = decode_provenance_value(_redact_opaque_fit_results(value))
    if isinstance(decoded, Mapping):
        return format_kwargs(dict(decoded))
    if isinstance(decoded, (tuple, list)):
        return repr(tuple(decoded))
    return repr(decoded)


def _ensure_float_tuple(
    value: Sequence[typing.Any], *, expected_len: int | None = None
) -> tuple[float, ...]:
    items = tuple(float(item) for item in value)
    if expected_len is not None and len(items) != expected_len:
        raise ValueError(f"Expected {expected_len} items, got {len(items)}")
    return items


def _coerce_float_sequence(value: typing.Any) -> list[float]:
    if not isinstance(value, Sequence) or isinstance(value, str):
        raise TypeError("expected an array-like sequence")
    return [float(item) for item in value]


_OPERATION_TYPES: dict[str, type[ToolProvenanceOperation]] = {}


def _ensure_operation_catalog_loaded() -> None:
    """Load concrete operations before resolving a serialized discriminator."""
    importlib.import_module("erlab._provenance._operations")


def _operation_is(operation: ToolProvenanceOperation, *operation_names: str) -> bool:
    return getattr(operation, "op", None) in operation_names


class _UnknownOperation(ValueError):
    """Distinguish a missing operation from invalid arguments to a known one."""

    def __init__(self, op: str) -> None:
        self.operation = op
        super().__init__(
            f"Unknown provenance operation {op!r}; "
            f"expected one of {sorted(_OPERATION_TYPES)}"
        )


def _operation_type(op: str) -> type[ToolProvenanceOperation]:
    _ensure_operation_catalog_loaded()
    operation_type = _OPERATION_TYPES.get(op)
    if operation_type is None:
        raise _UnknownOperation(op)
    return operation_type


def _operation_instance(op: str, **kwargs: typing.Any) -> ToolProvenanceOperation:
    return _operation_type(op)(**kwargs)


_UNPARSED_LITERAL = object()


def _literal_node_value(node: ast.AST) -> typing.Any:
    try:
        return ast.literal_eval(node)
    except (SyntaxError, TypeError, ValueError):
        pass

    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "slice"
        and len(node.args) <= 3
        and not node.keywords
    ):
        values = [_literal_node_value(arg) for arg in node.args]
        if any(value is _UNPARSED_LITERAL for value in values):
            return _UNPARSED_LITERAL
        return slice(*values)

    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "array"
        and isinstance(node.func.value, ast.Name)
        and node.func.value.id in {"np", "numpy"}
        and len(node.args) == 1
        and not node.keywords
    ):
        value = _literal_node_value(node.args[0])
        if value is _UNPARSED_LITERAL:
            return _UNPARSED_LITERAL
        return np.asarray(value)

    return _UNPARSED_LITERAL


def _literal_call_args_kwargs(
    call: ast.Call,
) -> tuple[tuple[typing.Any, ...], dict[str, typing.Any]] | None:
    args = tuple(_literal_node_value(arg) for arg in call.args)
    if any(value is _UNPARSED_LITERAL for value in args):
        return None
    kwargs: dict[str, typing.Any] = {}
    for call_keyword in call.keywords:
        if call_keyword.arg is None:
            return None
        value = _literal_node_value(call_keyword.value)
        if value is _UNPARSED_LITERAL:
            return None
        kwargs[call_keyword.arg] = value
    return args, kwargs


def _operation_from_self_assignment_call(
    target_name: str,
    call: ast.Call,
) -> ToolProvenanceOperation | None:
    parsed_args = _literal_call_args_kwargs(call)
    if parsed_args is None:
        return None
    args, kwargs = parsed_args

    if (
        isinstance(call.func, ast.Attribute)
        and call.func.attr in {"mean", "min", "max", "sum"}
        and not args
        and not kwargs
        and isinstance(call.func.value, ast.Call)
        and isinstance(call.func.value.func, ast.Attribute)
        and call.func.value.func.attr == "coarsen"
        and isinstance(call.func.value.func.value, ast.Name)
        and call.func.value.func.value.id == target_name
    ):
        parsed_coarsen_args = _literal_call_args_kwargs(call.func.value)
        if parsed_coarsen_args is None:
            return None
        coarsen_args, coarsen_kwargs = parsed_coarsen_args
        return operation_from_console_call(
            ConsoleCall(
                dataarray_method="coarsen",
                args=coarsen_args,
                kwargs={**coarsen_kwargs, "_reducer": call.func.attr},
                display_code=ast.unparse(call),
                has_extra_tracked_inputs=False,
            )
        )

    if not isinstance(call.func, ast.Attribute):
        return None
    receiver = _receiver_path(call.func.value)
    if receiver is None:
        return None
    receiver_name, accessor_path = receiver
    if receiver_name != target_name:
        return None

    operation = operation_from_console_call(
        ConsoleCall(
            dataarray_method=call.func.attr if not accessor_path else None,
            accessor_path=(*accessor_path, call.func.attr) if accessor_path else (),
            args=args,
            kwargs=kwargs,
            display_code=ast.unparse(call),
            has_extra_tracked_inputs=False,
        )
    )
    if operation is not None:
        return operation
    if accessor_path:
        return None
    return operation_from_console_call(
        ConsoleCall(
            accessor_path=(call.func.attr,),
            args=args,
            kwargs=kwargs,
            display_code=ast.unparse(call),
            has_extra_tracked_inputs=False,
        )
    )


def operation_from_expression(
    expression: ast.expr,
    *,
    primary: str = "data",
    slots: tuple[str, ...] = (),
) -> ToolProvenanceOperation | None:
    """Match a single public call or operator without evaluating Python."""
    from erlab._provenance._operations import ArithmeticOperation

    def operand(node: ast.expr, name: str) -> bool:
        return isinstance(node, ast.Name) and node.id == name

    if isinstance(expression, ast.Call) and not slots:
        if (
            operand(expression.func, "abs")
            and not expression.keywords
            and len(expression.args) == 1
            and operand(expression.args[0], primary)
        ):
            return ArithmeticOperation(symbol="abs", unary=True)
        return _operation_from_self_assignment_call(primary, expression)
    if (
        isinstance(expression, ast.UnaryOp)
        and not slots
        and operand(expression.operand, primary)
    ):
        unary = {ast.UAdd: "+", ast.USub: "-", ast.Invert: "~"}.get(type(expression.op))
        return ArithmeticOperation(symbol=unary, unary=True) if unary else None
    if isinstance(expression, ast.BinOp):
        left, right = expression.left, expression.right
        symbol = {
            ast.Add: "+",
            ast.Sub: "-",
            ast.Mult: "*",
            ast.Div: "/",
            ast.FloorDiv: "//",
            ast.Mod: "%",
            ast.Pow: "**",
            ast.MatMult: "@",
            ast.BitAnd: "&",
            ast.BitOr: "|",
            ast.BitXor: "^",
        }.get(type(expression.op))
    elif isinstance(expression, ast.Compare) and len(expression.ops) == 1:
        left, right = expression.left, expression.comparators[0]
        symbol = {
            ast.Lt: "<",
            ast.LtE: "<=",
            ast.Gt: ">",
            ast.GtE: ">=",
            ast.Eq: "==",
            ast.NotEq: "!=",
        }.get(type(expression.ops[0]))
    else:
        return None
    if symbol is None:
        return None
    if slots == ("other",) and operand(left, primary) and operand(right, "other"):
        return ArithmeticOperation(symbol=symbol)
    if slots:
        return None
    if operand(left, primary):
        return ArithmeticOperation.from_scalar(symbol, _literal_node_value(right))
    if operand(right, primary):
        return ArithmeticOperation.from_scalar(
            symbol, _literal_node_value(left), reflected=True
        )
    return None


def _structured_operation_from_script_code(
    operation: ToolProvenanceOperation,
    *,
    current_name: str | None,
) -> ToolProvenanceOperation:
    if current_name is None:
        return operation
    code = getattr(operation, "code", None)
    if not getattr(operation, "copyable", False) or code is None:
        return operation
    try:
        module = ast.parse(code, mode="exec")
    except SyntaxError:
        return operation
    if (
        len(module.body) != 1
        or not isinstance(module.body[0], ast.Assign)
        or len(module.body[0].targets) != 1
        or not isinstance(module.body[0].targets[0], ast.Name)
        or not isinstance(module.body[0].value, ast.Call)
    ):
        return operation
    target_name = module.body[0].targets[0].id
    if target_name != current_name:
        return operation
    structured = _operation_from_self_assignment_call(
        current_name, module.body[0].value
    )
    return operation if structured is None else structured


def _callable_paths(func: Callable[..., typing.Any]) -> set[str]:
    paths: set[str] = set()
    for value in (func, inspect.unwrap(func)):
        module = getattr(value, "__module__", None)
        if not isinstance(module, str):
            continue
        for attr in ("__qualname__", "__name__"):
            name = getattr(value, attr, None)
            if isinstance(name, str):
                paths.add(f"{module}.{name}")
    return paths


class ConsoleCall:
    """Normalized runtime call observed by the ImageTool manager console.

    Console proxies create this descriptor after unwrapping provenance-aware tool
    handles to raw :class:`xarray.DataArray` arguments. Operation classes inspect the
    invoked callable, DataArray method/accessor context, and raw arguments to decide
    whether the call can be represented as structured provenance.
    """

    __slots__ = (
        "accessor_path",
        "args",
        "dataarray_method",
        "display_code",
        "func",
        "has_extra_tracked_inputs",
        "kwargs",
        "receiver_data",
    )

    def __init__(
        self,
        *,
        func: Callable[..., typing.Any] | None = None,
        dataarray_method: str | None = None,
        accessor_path: Sequence[str] = (),
        args: Sequence[typing.Any] = (),
        kwargs: Mapping[str, typing.Any] | None = None,
        display_code: str,
        has_extra_tracked_inputs: bool,
        receiver_data: xr.DataArray | None = None,
    ) -> None:
        self.func = func
        self.dataarray_method = dataarray_method
        self.accessor_path = tuple(accessor_path)
        self.args = tuple(args)
        self.kwargs = dict(kwargs or {})
        self.display_code = display_code
        self.has_extra_tracked_inputs = has_extra_tracked_inputs
        self.receiver_data = receiver_data


class ConsoleOperationPattern:
    """Declarative matcher for direct console-to-operation mappings.

    Use this for calls where public arguments map directly onto operation model
    fields. Store module-function targets as strings so importing this module does not
    resolve lazy ERLab analysis modules; the matcher compares those strings with the
    callable that the console actually invoked. More complex calls should implement
    :meth:`ToolProvenanceOperation.from_console_call`.
    """

    __slots__ = (
        "accessor_path",
        "dataarray_method",
        "defaults",
        "field_aliases",
        "fields",
        "ignored_defaults",
        "kwargs_field",
        "mapping_kwargs",
        "targets",
    )

    def __init__(
        self,
        *,
        target: Callable[..., typing.Any] | str | None = None,
        dataarray_method: str | None = None,
        accessor_path: Sequence[str] = (),
        fields: Sequence[str] = (),
        field_aliases: Mapping[str, str] | None = None,
        kwargs_field: str | None = None,
        mapping_kwarg: str | Sequence[str] | None = None,
        defaults: Mapping[str, typing.Any] | None = None,
        ignored_defaults: Mapping[str, typing.Any] | None = None,
    ) -> None:
        self.targets = () if target is None else (target,)
        self.dataarray_method = dataarray_method
        self.accessor_path = tuple(accessor_path)
        self.fields = tuple(fields)
        self.field_aliases = dict(field_aliases or {})
        self.kwargs_field = kwargs_field
        mapping_kwargs: tuple[str, ...]
        if isinstance(mapping_kwarg, str):
            mapping_kwargs = (mapping_kwarg,)
        else:
            mapping_kwargs = tuple(mapping_kwarg or ())
        self.mapping_kwargs = mapping_kwargs
        self.defaults = dict(defaults or {})
        self.ignored_defaults = dict(ignored_defaults or {})

    def match(self, call: ConsoleCall) -> dict[str, typing.Any] | None:
        if call.has_extra_tracked_inputs:
            return None
        if self.targets:
            if call.func is None:
                return None
            call_paths = _callable_paths(call.func)
            if not any(
                target in call_paths
                if isinstance(target, str)
                else inspect.unwrap(call.func) is inspect.unwrap(target)
                for target in self.targets
            ):
                return None
        if self.dataarray_method is not None:
            if call.dataarray_method != self.dataarray_method:
                return None
        elif call.dataarray_method is not None:
            return None
        if self.accessor_path != call.accessor_path:
            return None

        kwargs = dict(call.kwargs)
        for public_name, field_name in self.field_aliases.items():
            if public_name not in kwargs:
                continue
            if field_name in kwargs:
                return None
            kwargs[field_name] = kwargs.pop(public_name)
        for key, default in self.ignored_defaults.items():
            if key not in kwargs:
                continue
            if not _console_values_equal(kwargs[key], default):
                return None
            kwargs.pop(key)

        if self.kwargs_field is not None:
            mapped = _console_mapping_values(
                call.args, kwargs, mapping_kwargs=self.mapping_kwargs
            )
            if mapped is None:
                return None
            return {self.kwargs_field: mapped}

        if len(call.args) > len(self.fields):
            return None
        values: dict[str, typing.Any] = dict(zip(self.fields, call.args, strict=False))
        if values.keys() & kwargs.keys():
            return None
        for field_name in self.fields[len(call.args) :]:
            if field_name in kwargs:
                values[field_name] = kwargs.pop(field_name)
            elif field_name in self.defaults:
                values[field_name] = self.defaults[field_name]
            else:
                return None
        for key, value in kwargs.items():
            if key not in self.defaults:
                return None
            values[key] = value
        for key, value in self.defaults.items():
            values.setdefault(key, value)
        return values


def _console_values_equal(value: typing.Any, default: typing.Any) -> bool:
    if (
        isinstance(value, float)
        and isinstance(default, float)
        and np.isnan(value)
        and np.isnan(default)
    ):
        return True
    # Array comparisons cannot establish that a scalar default was supplied.
    equal = value == default
    return isinstance(equal, (bool, np.bool_)) and bool(equal)


def _console_mapping_values(
    args: Sequence[typing.Any],
    kwargs: Mapping[str, typing.Any],
    *,
    mapping_kwargs: Sequence[str] = (),
) -> dict[typing.Any, typing.Any] | None:
    if len(args) > 1:
        return None
    mapped: dict[typing.Any, typing.Any] = {}
    remaining = dict(kwargs)
    if args:
        if args[0] is None:
            pass
        elif not isinstance(args[0], Mapping):
            return None
        else:
            mapped.update(args[0])
    for mapping_kwarg in mapping_kwargs:
        if mapping_kwarg not in remaining:
            continue
        value = remaining.pop(mapping_kwarg)
        if value is None:
            continue
        if not isinstance(value, Mapping):
            return None
        mapped.update(value)
    mapped.update(remaining)
    return mapped


def _assignment_code(
    output_name: str,
    expression: str,
    *,
    line_length: int = 88,
) -> str:
    """Assign an expression while preserving readable call formatting."""
    code = f"{output_name} = {expression}"
    if "\n" in expression or len(code) <= line_length:
        return code
    try:
        parsed = ast.parse(expression, mode="eval")
    except SyntaxError:
        return code
    if not isinstance(parsed.body, ast.Call):
        return code

    function_code = ast.get_source_segment(expression, parsed.body.func)
    if function_code is None:
        return code
    function_code = _expression_receiver_code(function_code)
    arguments: list[str] = []
    for argument in parsed.body.args:
        argument_code = ast.get_source_segment(expression, argument)
        if argument_code is None:
            return code
        if isinstance(argument, ast.GeneratorExp | ast.NamedExpr):
            argument_code = f"({argument_code})"
        arguments.append(argument_code)
    for keyword_arg in parsed.body.keywords:
        value_code = ast.get_source_segment(expression, keyword_arg.value)
        if value_code is None:
            return code
        if isinstance(keyword_arg.value, ast.NamedExpr):
            value_code = f"({value_code})"
        prefix = "**" if keyword_arg.arg is None else f"{keyword_arg.arg}="
        arguments.append(f"{prefix}{value_code}")
    if not arguments:
        return code
    return "\n".join(
        (
            f"{output_name} = {function_code}(",
            *(f"    {argument}," for argument in arguments),
            ")",
        )
    )


class ToolOutputEdit(typing.Protocol):
    """Change only the specified settings of a recorded operation or group."""

    def history(
        self,
        before: tuple[ToolProvenanceOperation, ...],
        after: tuple[ToolProvenanceOperation, ...],
    ) -> Iterator[tuple[Hashable, ToolOutputEdit, ToolOutputEdit]]:
        """Yield the key, previous value and new value of each edited setting."""
        ...

    def apply(
        self, group: tuple[ToolProvenanceOperation, ...]
    ) -> tuple[ToolProvenanceOperation, ...]: ...


class ToolProvenanceOperation(pydantic.BaseModel):
    """Base class for typed operations stored in :class:`ToolProvenanceSpec`.

    Built-in transforms define the calculation with
    :class:`~erlab._provenance._calls.CallOperation`.
    This base also supports existing operations with separate
    execution and code generation methods, and stored programs with additional
    trust requirements.

    Treat an operation as a value snapshot. Use :meth:`model_copy` to replace nested
    arguments. Nested lists, dictionaries, arrays, and other decoded values keep their
    public Python types.

    Operation instances store the exact arguments used by live refresh, replay graph
    execution, copied code, and derivation display. If a public console call maps
    exactly to an operation, expose it with ``console_patterns`` or
    :meth:`from_console_call`. Return ``None`` for ambiguous calls. If no operation
    matches, the console directs the user to work on a snapshot.
    """

    # Recorded operations retain the role of each operand.
    dialog_input_role: typing.ClassVar[ScriptInputDataRole] = "displayed"
    live_applicable: typing.ClassVar[bool] = True
    batch_available: typing.ClassVar[bool] = False
    statement_mutates_input: typing.ClassVar[bool] = False
    replay_intermediate_name: typing.ClassVar[str | None] = None
    # Applications with a result name can describe their own Manager history row.
    history_output_name: typing.ClassVar[str | None] = None
    console_patterns: typing.ClassVar[tuple[ConsoleOperationPattern, ...]] = ()
    group: OperationGroupMarker | None = pydantic.Field(
        default=None,
        exclude_if=lambda value: value is None,
    )

    model_config = pydantic.ConfigDict(
        frozen=True,
        arbitrary_types_allowed=True,
        extra="forbid",
        ser_json_inf_nan="constants",
    )

    def frame_action(self) -> typing.Literal["layout", "storage", "correction"] | None:
        """Identify a window choice to retain when the next scan arrives."""
        return None

    def preview_setup(
        self, data: xr.DataArray, steps: tuple[ToolProvenanceOperation, ...]
    ) -> tuple[ToolProvenanceOperation, ...]:
        """Keep the recorded input operations unless the new data require a change."""
        return steps

    @classmethod
    def tool_edit_type(cls) -> type[ToolOutputEdit] | None:
        """Allow only the native edit declared by the last step of a tool output."""
        return None

    @classmethod
    def __pydantic_on_complete__(cls) -> None:
        super().__pydantic_on_complete__()

        if "op" not in inspect.get_annotations(cls):
            return

        op_field = cls.model_fields.get("op")
        op = None if op_field is None else op_field.default
        if not isinstance(op, str):
            raise TypeError(f"{cls.__name__} must define `op` with a string default")

        existing = _OPERATION_TYPES.get(op)
        if existing is not None and existing is not cls:
            raise ValueError(f"Duplicate provenance operation discriminator {op!r}")

        _OPERATION_TYPES[op] = cls

    @staticmethod
    def _json_encode_field(value: typing.Any) -> typing.Any:
        return encode_provenance_value(value)

    @classmethod
    def _validate_encoded_field(
        cls,
        value: typing.Any,
        *,
        error: str,
        predicate: Callable[[typing.Any], bool],
    ) -> typing.Any:
        encoded = encode_provenance_value(value)
        if not predicate(encoded):
            raise TypeError(error)
        return encoded

    @staticmethod
    def _decode_stored_field(value: typing.Any) -> typing.Any:
        return decode_provenance_value(value)

    @staticmethod
    def _coerce_hashable_field(value: typing.Any) -> Hashable:
        return _normalize_provenance_hashable(decode_provenance_value(value))

    @staticmethod
    def _coerce_hashable_tuple_field(
        value: typing.Any, *, expected_len: int | None = None
    ) -> tuple[Hashable, ...]:
        decoded = decode_provenance_value(value)
        if not isinstance(decoded, Sequence) or isinstance(decoded, str):
            raise TypeError("expected a sequence of provenance-compatible hashables")
        items = tuple(_normalize_provenance_hashable(item) for item in decoded)
        if expected_len is not None and len(items) != expected_len:
            raise ValueError(f"Expected {expected_len} items, got {len(items)}")
        return items

    @staticmethod
    def _coerce_hashable_mapping_field(
        value: typing.Any,
        *,
        value_coerce: Callable[[typing.Any], typing.Any] | None = None,
    ) -> dict[Hashable, typing.Any]:
        if value is None:
            return {}
        decoded = decode_provenance_value(value)
        if not isinstance(decoded, Mapping):
            raise TypeError("expected a mapping with provenance-compatible keys")
        transform = (lambda item: item) if value_coerce is None else value_coerce
        return {
            _normalize_provenance_hashable(key): transform(item)
            for key, item in decoded.items()
        }

    def validate_batch_input(self, data: xr.DataArray) -> None:
        """Check one input against the recorded settings before a batch starts."""

    def apply(self, data: xr.DataArray) -> xr.DataArray:
        """Apply this operation to the current derived array.

        Subclasses that participate in live refresh or executable provenance replay
        should reimplement this method. The implementation must be deterministic for
        the operation's stored model fields and must not mutate ``data`` in place.

        Parameters
        ----------
        data
            Array produced by the preceding replay step.

        Returns
        -------
        xarray.DataArray
            Array after this operation has been applied.

        Notes
        -----
        Operations that only emit generated code should set ``live_applicable = False``
        and raise from this method.
        """
        raise NotImplementedError

    def input_slots(self) -> tuple[str, ...]:
        """Return semantic named-input slots required by this operation.

        The current derived array is implicit and is not included. Each returned name
        is bound to a durable :class:`ScriptInput` by :class:`ReplayStep`.
        """
        return ()

    def apply_with_inputs(
        self,
        data: xr.DataArray,
        inputs: Mapping[str, xr.DataArray],
        *,
        authorization: object | None = None,
    ) -> xr.DataArray:
        """Apply this operation with its bound named inputs.

        Subclasses with non-empty :meth:`input_slots` must reimplement this method.
        """
        del data, inputs, authorization
        raise NotImplementedError

    def _schema_v2_call(
        self,
        *,
        parent_data: xr.DataArray,
        authorization: object | None = None,
    ) -> Callable[[xr.DataArray], xr.DataArray]:
        """Bind only the arguments requested by a schema-v2 operation.

        Older third-party operations can require the entire parent. Resolve
        that signature before making a private copy of the parent.
        """
        parameters = inspect.signature(self.apply).parameters
        kwargs: dict[str, typing.Any] = {}
        if "authorization" in parameters:
            kwargs["authorization"] = authorization
        if "parent_data" in parameters:
            from erlab._provenance._checkpoint import readonly_data

            kwargs["parent_data"] = readonly_data(parent_data)
        return functools.partial(self.apply, **kwargs) if kwargs else self.apply

    def derivation_entry(self) -> DerivationEntry:
        """Return the user-visible derivation entry for this operation.

        Structured transform subclasses should normally reimplement
        :meth:`derivation_label` and :meth:`expression_code` instead of overriding this
        method. Override this method only for operations whose display entry cannot be
        represented as a label plus parameterized operation code, such as stored
        free-form script code.

        Returns
        -------
        DerivationEntry
            Label, replay code, and copyability flag shown in derivation UI and used by
            legacy derivation-code paths.

        Notes
        -----
        The base implementation keeps the legacy ``derived`` replay contract while
        letting concrete operations emit expression code for any input variable.

        Use ``DerivationEntry(..., code=None)`` instead when the step should remain
        visible in the derivation list but code generation should stop and return
        ``None``.
        """
        return DerivationEntry(
            self.derivation_label(),
            self.replay_code(
                "derived",
                output_name="derived",
                source_name="data",
                bound_inputs={slot: slot for slot in self.input_slots()},
            ),
            True,
        )

    def derivation_label(self) -> str:
        """Return the derivation-list label for this operation.

        Subclasses should reimplement this for every structured operation that uses
        the base :meth:`derivation_entry` implementation.

        Returns
        -------
        str
            Human-readable operation label for derivation/history UI. Include the
            operation's meaningful parameters when they help explain the produced
            data.
        """
        raise NotImplementedError

    def expression_code(
        self, input_name: str, *, source_name: str | None = None
    ) -> str:
        """Return a Python expression applying this operation to an input name.

        Subclasses should reimplement this for every structured operation that can be
        represented as ordinary user-facing Python code. The emitted expression should
        be complete, public-API-based, and free of assignment to hardcoded temporary
        names.

        Parameters
        ----------
        input_name
            Python expression or identifier for the array produced by the previous
            replay step. Use this exact value as the operation receiver/input instead
            of assuming a variable name such as ``derived``.
        source_name
            Python expression or identifier for the original public input array for
            the enclosing replay sequence. Operations that need parent/source context,
            such as coordinate-order restoration, should use this name for that
            context. Operations that only transform ``input_name`` may ignore it.

        Returns
        -------
        str
            Python expression that evaluates to the transformed DataArray.
        """
        raise NotImplementedError

    def expression_code_with_inputs(
        self,
        input_name: str,
        inputs: Mapping[str, str],
        *,
        source_name: str | None = None,
    ) -> str:
        """Return an expression that uses the current and bound input names."""
        if inputs:
            raise NotImplementedError
        return self.expression_code(input_name, source_name=source_name)

    def statement_code(
        self,
        input_name: str,
        *,
        output_name: str,
        source_name: str | None = None,
    ) -> str:
        """Return Python statements applying this operation to an input name.

        Most structured operations are expression-like and should implement
        :meth:`expression_code`. Operations whose public API is mutating, such as
        accessor setters, should implement this method instead and assign their result
        to ``output_name``.
        """
        raise NotImplementedError

    def statement_code_with_inputs(
        self,
        input_name: str,
        inputs: Mapping[str, str],
        *,
        output_name: str,
        source_name: str | None = None,
    ) -> str:
        """Return statements that use the current and bound input names."""
        if inputs:
            raise NotImplementedError
        return self.statement_code(
            input_name,
            output_name=output_name,
            source_name=source_name,
        )

    def _statement_replay_code(
        self,
        input_name: str,
        *,
        output_name: str,
        source_name: str | None = None,
        reserved_names: Collection[str] = (),
    ) -> str:
        """Call statement replay with internal graph-emission context."""
        return self.statement_code(
            input_name,
            output_name=output_name,
            source_name=source_name,
        )

    def _statement_replay_code_with_inputs(
        self,
        input_name: str,
        inputs: Mapping[str, str],
        *,
        output_name: str,
        source_name: str | None = None,
        reserved_names: Collection[str] = (),
    ) -> str:
        """Dispatch statement replay without bypassing unary operation hooks."""
        if not inputs:
            return self._statement_replay_code(
                input_name,
                output_name=output_name,
                source_name=source_name,
                reserved_names=reserved_names,
            )
        del reserved_names
        return self.statement_code_with_inputs(
            input_name,
            inputs,
            output_name=output_name,
            source_name=source_name,
        )

    def replay_code(
        self,
        input_name: str,
        *,
        output_name: str | None = None,
        source_name: str | None = None,
        bound_inputs: Mapping[str, str] | None = None,
        reserved_names: Collection[str] = (),
    ) -> str:
        """Return replay code for this operation with caller-selected names.

        This method usually should not be reimplemented by subclasses. Implement
        :meth:`expression_code` instead so replay graph emission, dialog copy code, and
        derivation entries all share the same operation expression.

        Parameters
        ----------
        input_name
            Python expression or identifier for the array produced by the previous
            replay step.
        output_name
            Variable name to assign the transformed value to. If ``None``, return only
            the expression from :meth:`expression_code`.
        source_name
            Python expression or identifier for the original public input array for
            the enclosing replay sequence. Passed through to :meth:`expression_code`.
        bound_inputs
            Generated Python names for the operation's semantic named-input slots.
        reserved_names
            Names already used by the enclosing replay sequence. Statement-based
            operations use these to choose collision-free auxiliary targets.

        Returns
        -------
        str
            Either an assignment statement when ``output_name`` is provided, or a bare
            expression when it is ``None``.
        """
        input_name = _expression_receiver_code(input_name)
        if source_name is not None:
            source_name = _expression_receiver_code(source_name)
        inputs = (
            {}
            if bound_inputs is None
            else {
                slot: _expression_receiver_code(expression)
                for slot, expression in bound_inputs.items()
            }
        )
        try:
            expression = self.expression_code_with_inputs(
                input_name,
                inputs,
                source_name=source_name,
            )
        except NotImplementedError:
            if output_name is None:
                raise
            return self._statement_replay_code_with_inputs(
                input_name,
                inputs,
                output_name=output_name,
                source_name=source_name,
                reserved_names=reserved_names,
            )
        if output_name is None:
            return expression
        return _assignment_code(output_name, expression)

    def _recorded_output_name(self) -> str | None:
        """Name a single recorded transform that can supply its own history."""
        return self.history_output_name

    def preferred_replay_output_name(self) -> str | None:
        """Return a semantic output name when this operation changes value kind.

        Most transformations preserve the meaning of their input name and return
        ``None``. Operations that produce a categorically different result may provide
        a name which the replay graph uses when it matches the enclosing script's
        active output.
        """
        return None

    def replay_step_output_name(self, *, final: bool) -> str | None:
        """Keep required result names distinct from names used only between steps."""
        return self.preferred_replay_output_name() or (
            None if final else self.replay_intermediate_name
        )

    def preferred_replay_input_name(self) -> str | None:
        """Return a semantic name for an input reused by generated code.

        Most operations use their input once and should return ``None``. Operations
        that refer to the same intermediate several times may provide a descriptive
        name so replay code does not expose an internal graph temporary.
        """
        return None

    @classmethod
    def from_console_call(cls, call: ConsoleCall) -> ToolProvenanceOperation | None:
        """Build an operation from a normalized manager-console call.

        Subclasses should reimplement this when a console call maps cleanly to the
        operation but cannot be expressed with declarative ``console_patterns`` alone.
        Return ``None`` if this operation cannot represent the exact call. The
        console tries the other registered operations before it asks the user
        to call the function on a snapshot.

        Parameters
        ----------
        call
            Normalized descriptor for the function, method, or accessor call observed
            by the ImageTool manager console, including unwrapped arguments, keyword
            arguments, display code, and receiver data when available.

        Returns
        -------
        ToolProvenanceOperation or None
            Operation instance when the call is exactly representable by this
            operation class; otherwise ``None``.
        """
        for pattern in cls.console_patterns:
            values = pattern.match(call)
            if values is None:
                continue
            with contextlib.suppress(TypeError, ValueError, pydantic.ValidationError):
                return cls(**values)
        return None


def _operation_without_group(
    operation: ToolProvenanceOperation,
) -> ToolProvenanceOperation:
    if operation.group is None:
        return operation
    return operation.model_copy(update={"group": None})


def strip_operation_groups(
    operations: Sequence[ToolProvenanceOperation],
) -> tuple[ToolProvenanceOperation, ...]:
    """Return operations with all edit-group metadata removed."""
    return tuple(_operation_without_group(operation) for operation in operations)


def stamp_operation_group(
    operations: Sequence[ToolProvenanceOperation],
    *,
    kind: str,
    focuses: Sequence[str | None] = (),
    group_id: str | None = None,
) -> tuple[ToolProvenanceOperation, ...]:
    """Return operations stamped as one complete contiguous edit group."""
    operation_tuple = tuple(_require_operation_instance(op) for op in operations)
    if not operation_tuple:
        return ()
    focus_tuple = tuple(focuses)
    if focus_tuple and len(focus_tuple) != len(operation_tuple):
        raise ValueError("Operation group focuses must match operation count")
    if not focus_tuple:
        focus_tuple = (None,) * len(operation_tuple)
    group_id = group_id or uuid.uuid4().hex
    size = len(operation_tuple)
    return tuple(
        operation.model_copy(
            update={
                "group": OperationGroupMarker(
                    kind=kind,
                    id=group_id,
                    index=index,
                    size=size,
                    focus=focus,
                )
            }
        )
        for index, (operation, focus) in enumerate(
            zip(operation_tuple, focus_tuple, strict=True)
        )
    )


def _operation_group_markers_match(
    operations: Sequence[ToolProvenanceOperation],
    start: int,
    stop: int,
    marker: OperationGroupMarker,
) -> bool:
    if start < 0 or stop > len(operations) or start >= stop:
        return False

    for offset, operation in enumerate(operations[start:stop]):
        operation_marker = operation.group
        if (
            operation_marker is None
            or operation_marker.kind != marker.kind
            or operation_marker.id != marker.id
            or operation_marker.size != marker.size
            or operation_marker.index != offset
        ):
            return False
    return True


def operation_group_range(
    operations: Sequence[ToolProvenanceOperation],
    operation_index: int,
    *,
    kind: str | None = None,
) -> tuple[int, int] | None:
    """Return the complete contiguous group range containing an operation."""
    if not 0 <= operation_index < len(operations):
        return None
    marker = operations[operation_index].group
    if marker is None or (kind is not None and marker.kind != kind):
        return None

    start = operation_index - marker.index
    stop = start + marker.size
    if not _operation_group_markers_match(operations, start, stop, marker):
        return None

    for neighbor_index in (start - 1, stop):
        if 0 <= neighbor_index < len(operations):
            neighbor_marker = operations[neighbor_index].group
            if (
                neighbor_marker is not None
                and neighbor_marker.kind == marker.kind
                and neighbor_marker.id == marker.id
            ):
                return None
    return start, stop


def restamp_operation_groups(
    operations: Sequence[ToolProvenanceOperation],
) -> tuple[ToolProvenanceOperation, ...]:
    """Return operations with complete groups copied to fresh group identities.

    Broken or partial group markers are stripped. This is useful when operations are
    pasted into another provenance chain, where preserving the copied group's id could
    make adjacent pasted copies look like one malformed group.
    """
    operation_tuple = tuple(_require_operation_instance(op) for op in operations)
    output = list(operation_tuple)
    index = 0
    while index < len(operation_tuple):
        marker = operation_tuple[index].group
        if marker is None:
            index += 1
            continue
        start = index - marker.index
        stop = start + marker.size
        if start == index and _operation_group_markers_match(
            operation_tuple,
            start,
            stop,
            marker,
        ):
            group_operations = operation_tuple[start:stop]
            output[start:stop] = stamp_operation_group(
                tuple(
                    _operation_without_group(operation)
                    for operation in group_operations
                ),
                kind=marker.kind,
                focuses=tuple(
                    None if operation.group is None else operation.group.focus
                    for operation in group_operations
                ),
            )
            index = stop
            continue
        output[index] = _operation_without_group(operation_tuple[index])
        index += 1
    return tuple(output)


def strip_partial_operation_groups(
    operations: Sequence[ToolProvenanceOperation],
) -> tuple[ToolProvenanceOperation, ...]:
    """Strip markers from broken or partial groups while preserving complete ones."""
    operation_tuple = tuple(_require_operation_instance(op) for op in operations)
    output = list(operation_tuple)
    for index, operation in enumerate(operation_tuple):
        if operation.group is None:
            continue
        group = operation_group_range(operation_tuple, index)
        if group is None:
            output[index] = _operation_without_group(operation)
    return tuple(output)


def operations_expression_code(
    operations: Sequence[ToolProvenanceOperation],
    input_name: str,
    *,
    source_name: str | None = None,
) -> str:
    """Return chained expression code for structured operations.

    ``source_name`` is the public/source array name passed to operations that need
    context beyond the transformed input, such as coordinate-order restoration.
    Operations that require control flow or multiple statements raise
    :class:`NotImplementedError`; use their :meth:`ToolProvenanceOperation.replay_code`
    instead.
    """
    if not operations:
        return ""
    source_name = _expression_receiver_code(
        input_name if source_name is None else source_name
    )
    expression = input_name
    for operation in operations:
        expression = operation.expression_code(
            _expression_receiver_code(expression),
            source_name=source_name,
        )
    return expression


def operation_from_console_call(call: ConsoleCall) -> ToolProvenanceOperation | None:
    """Return the structured operation represented by a console call, if known."""
    _ensure_operation_catalog_loaded()
    for operation_type in _OPERATION_TYPES.values():
        operation = operation_type.from_console_call(call)
        if operation is not None:
            return operation
    return None


def _single_assign_coord(call: ConsoleCall) -> tuple[typing.Any, typing.Any] | None:
    if (
        call.has_extra_tracked_inputs
        or call.dataarray_method != "assign_coords"
        or call.accessor_path
        or len(call.args) > 1
    ):
        return None
    coords = _console_mapping_values(call.args, call.kwargs, mapping_kwargs=("coords",))
    if coords is None:
        return None
    if len(coords) != 1:
        return None
    return next(iter(coords.items()))


def _scalar_coord_value(value: typing.Any) -> bool:
    if isinstance(value, np.ndarray):
        return value.ndim == 0
    encoded = encode_provenance_value(value)
    decoded = decode_provenance_value(encoded)
    return not isinstance(decoded, (Mapping, Sequence)) or isinstance(decoded, str)


def _coerce_nullable_hashable_tuple_field(
    value: typing.Any,
) -> tuple[Hashable, ...] | None:
    if value is None:
        return None
    return ToolProvenanceOperation._coerce_hashable_tuple_field(value)


def _coerce_nullable_hashable_field(value: typing.Any) -> Hashable | None:
    if value is None:
        return None
    return ToolProvenanceOperation._coerce_hashable_field(value)


def _coerce_hashable_pair_field(value: typing.Any) -> tuple[Hashable, Hashable]:
    return typing.cast(
        "tuple[Hashable, Hashable]",
        ToolProvenanceOperation._coerce_hashable_tuple_field(value, expected_len=2),
    )


def _coerce_integer(value: typing.Any) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise TypeError("expected an integer")
    return int(value)


def _coerce_float_mapping_field(value: typing.Any) -> dict[Hashable, float]:
    return typing.cast(
        "dict[Hashable, float]",
        ToolProvenanceOperation._coerce_hashable_mapping_field(
            value, value_coerce=float
        ),
    )


def _coerce_hashable_mapping_field(value: typing.Any) -> dict[Hashable, Hashable]:
    return typing.cast(
        "dict[Hashable, Hashable]",
        ToolProvenanceOperation._coerce_hashable_mapping_field(
            value, value_coerce=_normalize_provenance_hashable
        ),
    )


def _coerce_float_sequence_mapping_field(
    value: typing.Any,
) -> dict[Hashable, list[float]]:
    return typing.cast(
        "dict[Hashable, list[float]]",
        ToolProvenanceOperation._coerce_hashable_mapping_field(
            value, value_coerce=_coerce_float_sequence
        ),
    )


ProvenanceHashable: typing.TypeAlias = typing.Annotated[
    Hashable,
    pydantic.BeforeValidator(ToolProvenanceOperation._coerce_hashable_field),
    pydantic.PlainSerializer(
        ToolProvenanceOperation._json_encode_field, when_used="json"
    ),
]

NullableProvenanceHashable: typing.TypeAlias = typing.Annotated[
    Hashable | None,
    pydantic.BeforeValidator(_coerce_nullable_hashable_field),
    pydantic.PlainSerializer(
        ToolProvenanceOperation._json_encode_field, when_used="json"
    ),
]

NullableProvenanceHashableTuple: typing.TypeAlias = typing.Annotated[
    tuple[Hashable, ...] | None,
    pydantic.BeforeValidator(_coerce_nullable_hashable_tuple_field),
    pydantic.PlainSerializer(
        ToolProvenanceOperation._json_encode_field, when_used="json"
    ),
]

ProvenanceHashableTuple: typing.TypeAlias = typing.Annotated[
    tuple[Hashable, ...],
    pydantic.BeforeValidator(ToolProvenanceOperation._coerce_hashable_tuple_field),
    pydantic.PlainSerializer(
        ToolProvenanceOperation._json_encode_field, when_used="json"
    ),
]

ProvenanceHashablePair: typing.TypeAlias = typing.Annotated[
    tuple[Hashable, Hashable],
    pydantic.BeforeValidator(_coerce_hashable_pair_field),
    pydantic.PlainSerializer(
        ToolProvenanceOperation._json_encode_field, when_used="json"
    ),
]

ProvenanceMapping: typing.TypeAlias = typing.Annotated[
    dict[Hashable, typing.Any],
    pydantic.BeforeValidator(ToolProvenanceOperation._coerce_hashable_mapping_field),
    pydantic.PlainSerializer(
        ToolProvenanceOperation._json_encode_field, when_used="json"
    ),
]

ProvenanceInt: typing.TypeAlias = typing.Annotated[
    int, pydantic.BeforeValidator(_coerce_integer)
]

ProvenanceIntMapping: typing.TypeAlias = typing.Annotated[
    dict[Hashable, ProvenanceInt],
    pydantic.BeforeValidator(ToolProvenanceOperation._coerce_hashable_mapping_field),
    pydantic.PlainSerializer(
        ToolProvenanceOperation._json_encode_field, when_used="json"
    ),
]

ProvenanceFloatMapping: typing.TypeAlias = typing.Annotated[
    dict[Hashable, float],
    pydantic.BeforeValidator(_coerce_float_mapping_field),
    pydantic.PlainSerializer(
        ToolProvenanceOperation._json_encode_field, when_used="json"
    ),
]

ProvenanceHashableMapping: typing.TypeAlias = typing.Annotated[
    dict[Hashable, Hashable],
    pydantic.BeforeValidator(_coerce_hashable_mapping_field),
    pydantic.PlainSerializer(
        ToolProvenanceOperation._json_encode_field, when_used="json"
    ),
]

ProvenanceFloatSequenceMapping: typing.TypeAlias = typing.Annotated[
    dict[Hashable, list[float]],
    pydantic.BeforeValidator(_coerce_float_sequence_mapping_field),
    pydantic.PlainSerializer(
        ToolProvenanceOperation._json_encode_field, when_used="json"
    ),
]


def _require_operation_instance(
    operation: ToolProvenanceOperation,
) -> ToolProvenanceOperation:
    """Require a fully constructed operation instance for runtime use."""
    if not isinstance(operation, ToolProvenanceOperation):
        raise TypeError(
            "Runtime provenance APIs accept ToolProvenanceOperation instances "
            "only. Use parse_tool_provenance_operation() when deserializing mappings."
        )
    return operation


def parse_tool_provenance_operation(
    value: ToolProvenanceOperation | Mapping[str, typing.Any],
) -> ToolProvenanceOperation:
    """Parse one serialized operation payload.

    This is the deserialize boundary for saved JSON. Runtime call sites should build
    concrete operation instances directly instead of passing raw mappings around.
    """
    if isinstance(value, ToolProvenanceOperation):
        return value
    if not isinstance(value, Mapping):
        raise TypeError("Serialized provenance operations must be mappings")

    op = value.get("op")
    if not isinstance(op, str):
        raise TypeError("Serialized provenance operations must include a string `op`")

    payload = dict(value)
    if op == "average":
        if "func" in payload:
            raise ValueError("A saved average operation cannot specify a reducer")
        op = payload["op"] = "qsel_aggregate"
        payload["func"] = "mean"
    elif op == "script_code" and isinstance(payload.get("code"), str):
        original_code = payload["code"]
        payload["code"] = _migrate_legacy_nonuniform_restore_code(original_code)
        if payload["code"] != original_code:
            payload["uses_implicit_framework_imports"] = True
    return _operation_type(op).model_validate(payload)


def _normalize_legacy_display_operation(
    value: ToolProvenanceOperation | Mapping[str, typing.Any],
    dimension_mapping: Mapping[Hashable, Hashable],
) -> ToolProvenanceOperation:
    """Use physical dimension names for supported released operations."""
    operation = parse_tool_provenance_operation(value)
    # Averaging and coordinate edits retain their meaning after dimension renaming.
    fields = {
        "qsel_aggregate": "dims",
        "assign_coords": "coord_name",
    }
    field = fields.get(getattr(operation, "op", ""))
    if not dimension_mapping or field is None:
        return operation
    original = getattr(operation, field)
    if field == "dims":
        replacement = tuple(dimension_mapping.get(dim, dim) for dim in original)
    else:
        replacement = dimension_mapping.get(original, original)
    return operation.model_copy(update={field: replacement})


def _normalize_legacy_display_operation_refs(
    values: Sequence[ToolProvenanceOperation | Mapping[str, typing.Any]],
) -> tuple[tuple[int, ToolProvenanceOperation], ...]:
    """Normalize each released transform interval ending at its renderer repair."""
    normalized: list[tuple[int, ToolProvenanceOperation]] = []
    start = 0
    for stop, value in enumerate(values):
        if (
            not isinstance(value, Mapping)
            or value.get("op") != "restore_nonuniform_dims"
        ):
            continue
        recorded = value.get("dimension_mapping")
        mapping = {} if recorded is None else _coerce_hashable_mapping_field(recorded)
        normalized.extend(
            (index, _normalize_legacy_display_operation(values[index], mapping))
            for index in range(start, stop)
        )
        start = stop + 1
    normalized.extend(
        (index, parse_tool_provenance_operation(values[index]))
        for index in range(start, len(values))
    )
    return tuple(normalized)


def _normalize_legacy_display_operations(
    values: Sequence[ToolProvenanceOperation | Mapping[str, typing.Any]],
) -> tuple[ToolProvenanceOperation, ...]:
    return tuple(
        operation
        for _index, operation in _normalize_legacy_display_operation_refs(values)
    )


def _is_legacy_coord_order_cleanup(
    operation: ToolProvenanceOperation,
) -> bool:
    """Identify cosmetic coordinate sorting retained only for saved-data parsing."""
    if _operation_is(operation, "sort_coord_order"):
        return True
    if not _operation_is(operation, "script_code"):
        return False
    entry = operation.derivation_entry()
    return (
        entry.label == _SORT_COORD_ORDER_DERIVATION_LABEL
        and entry.code == _SORT_COORD_ORDER_DERIVATION_CODE
    )


def _normalize_legacy_display_script(spec: ToolProvenanceSpec) -> ToolProvenanceSpec:
    """Fold released generated renderer assignments into the script source."""
    if spec.kind != "script":
        return spec
    seed_code = spec.seed_code
    steps: list[ReplayStep] = []
    for step in spec.steps:
        operation = step.operation
        if (
            _operation_is(operation, "script_code")
            and getattr(operation, "label", None) == "Restore nonuniform dimensions"
        ):
            code = getattr(operation, "code", None)
            if code is not None:
                statements = ast.parse(code).body
                if len(statements) == 1 and isinstance(statements[0], ast.Assign):
                    assignment = statements[0]
                    if (
                        len(assignment.targets) == 1
                        and isinstance(assignment.targets[0], ast.Name)
                        and isinstance(assignment.value, ast.Name)
                    ):
                        if assignment.targets[0].id == assignment.value.id:
                            continue
                        if (
                            not steps
                            and seed_code is None
                            and spec.replay_primary_input is None
                        ):
                            seed_code = code
                            continue
        steps.append(step)
    return spec.model_copy(update={"seed_code": seed_code, "steps": tuple(steps)})


def _normalize_script_code_operations(
    spec: ToolProvenanceSpec,
) -> ToolProvenanceSpec:
    active_name = spec.active_name
    if spec.kind != "script" or active_name is None:
        return spec
    current_name: str | None = (
        active_name
        if any(script_input.name == active_name for script_input in spec.script_inputs)
        else None
    )
    if spec.seed_code is not None:
        current_name = _script_codes_output_name(
            (spec.seed_code,),
            active_name=active_name,
            current_name=current_name,
        )

    normalized_operations: list[ToolProvenanceOperation] = []
    for operation in spec.operations:
        if _operation_is(operation, "script_code"):
            operation_code = getattr(operation, "code", None)
            structured = _structured_operation_from_script_code(
                operation,
                current_name=current_name,
            )
            normalized_operations.append(structured)
            if (
                _operation_is(structured, "script_code")
                and getattr(operation, "copyable", False)
                and operation_code is not None
            ):
                current_name = _script_codes_output_name(
                    (operation_code,),
                    active_name=active_name,
                    current_name=current_name,
                )
            continue
        normalized_operations.append(operation)

    operations = tuple(normalized_operations)
    if operations == spec.operations:
        return spec
    return spec.model_copy(
        update={
            "steps": tuple(
                step.model_copy(update={"operation": operation})
                for step, operation in zip(spec.steps, operations, strict=True)
            )
        }
    )


def _normalize_legacy_concat_script(spec: ToolProvenanceSpec) -> ToolProvenanceSpec:
    """Lower the standalone Manager concat template to bound inputs."""
    # A bound recipe can reuse the primary input name for intermediate results.
    # Leave code or context that can still read the original binding unchanged.
    if (
        spec.kind != "script"
        or spec.active_name is None
        or spec.seed_code is not None
        or spec.file_load_source is not None
        or spec.replay_primary_input is not None
        or not spec.steps
        or any(
            step.context_names
            or step.input_bindings
            or step.input_policy is not None
            or step.legacy_context is not None
            for step in spec.steps
        )
        or any(_operation_is(step.operation, "script_code") for step in spec.steps[1:])
    ):
        return spec
    first = spec.steps[0]
    operation = first.operation
    if (
        not _operation_is(operation, "script_code")
        or not getattr(operation, "copyable", False)
        or not getattr(operation, "visible", False)
        or not isinstance(code := getattr(operation, "code", None), str)
    ):
        return spec
    input_names = tuple(item.name for item in spec.script_inputs)
    if (
        len(input_names) < 2
        or len(set(input_names)) != len(input_names)
        or "xr" in input_names
    ):
        return spec
    try:
        module = ast.parse(code, mode="exec")
    except SyntaxError:
        return spec
    if (
        len(module.body) != 1
        or not isinstance(statement := module.body[0], ast.Assign)
        or len(statement.targets) != 1
        or not isinstance(statement.targets[0], ast.Name)
        or statement.targets[0].id != spec.active_name
        or not isinstance(call := statement.value, ast.Call)
        or not isinstance(call.func, ast.Attribute)
        or not isinstance(call.func.value, ast.Name)
        or call.func.value.id != "xr"
        or call.func.attr != "concat"
        or len(call.args) != 1
        or not isinstance(call.args[0], ast.List)
        or not all(isinstance(item, ast.Name) for item in call.args[0].elts)
    ):
        return spec
    names = tuple(typing.cast("ast.Name", item).id for item in call.args[0].elts)
    if len(names) != len(input_names) or set(names) != set(input_names):
        return spec
    options: dict[str, str] = {}
    for item in call.keywords:
        if (
            item.arg is None
            or item.arg not in {"dim", "coords", "compat", "join", "combine_attrs"}
            or item.arg in options
            or not isinstance(item.value, ast.Constant)
            or not isinstance(item.value.value, str)
        ):
            return spec
        options[item.arg] = item.value.value
    if set(options) != {"dim", "coords", "compat", "join", "combine_attrs"}:
        return spec
    try:
        concat = _operation_instance(
            "concat", input_count=len(names), **options, group=operation.group
        )
    except (TypeError, ValueError):
        return spec
    return spec.model_copy(
        update={
            "primary_input": names[0],
            "steps": (
                first.model_copy(
                    update={
                        "operation": concat,
                        "input_bindings": dict(
                            zip(concat.input_slots(), names[1:], strict=True)
                        ),
                    }
                ),
                *spec.steps[1:],
            ),
        }
    )


class FileDataSelection(pydantic.BaseModel):
    """Serializable selection of one displayable array from a loaded file object.

    New provenance stores stable Dataset variable names and DataTree node/variable
    pairs instead of the positional parsed-array index used by older workspaces.
    """

    kind: typing.Literal[
        "dataarray",
        "dataset_variable",
        "datatree_variable",
        "sequence_index",
        "parsed_index",
    ]
    value: typing.Any = None

    model_config = pydantic.ConfigDict(
        frozen=True,
        arbitrary_types_allowed=True,
        extra="forbid",
    )

    @pydantic.model_validator(mode="before")
    @classmethod
    def _migrate_legacy_datatree_path(cls, value: typing.Any) -> typing.Any:
        if not isinstance(value, Mapping) or value.get("kind") != "datatree_path":
            return value
        path = value.get("value")
        if not isinstance(path, str) or not path.startswith("/"):
            return value
        node_path, separator, variable = path.rpartition("/")
        if not separator:
            return value
        payload = dict(value)
        payload["kind"] = "datatree_variable"
        payload["value"] = (node_path or "/", variable)
        return payload

    @pydantic.model_validator(mode="after")
    def _validate_value(self) -> typing.Self:
        if self.kind == "dataarray":
            if self.value is not None:
                raise ValueError("dataarray file selections must not define a value")
            return self
        if self.kind == "dataset_variable":
            value = _normalize_provenance_hashable(decode_provenance_value(self.value))
            if value != self.value:
                return self.model_copy(update={"value": value})
            return self
        if self.kind == "datatree_variable":
            if (
                isinstance(self.value, str | bytes)
                or not isinstance(self.value, Sequence)
                or len(self.value) != 2
            ):
                raise ValueError(
                    "datatree file selections must define a node path and variable"
                )
            node_path, variable = self.value
            if not isinstance(node_path, str) or not node_path.startswith("/"):
                raise ValueError("datatree node selections must use an absolute path")
            variable = _normalize_provenance_hashable(decode_provenance_value(variable))
            normalized = (node_path, variable)
            if normalized != self.value:
                return self.model_copy(update={"value": normalized})
            return self

        value = int(self.value) if isinstance(self.value, np.integer) else self.value
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError("file selection index must be non-negative")
        if value != self.value:
            return self.model_copy(update={"value": value})
        return self

    @pydantic.field_serializer("value", when_used="json")
    def _serialize_value(self, value: typing.Any) -> typing.Any:
        if self.kind == "dataset_variable":
            return _encode_provenance_hashable(value)
        if self.kind == "datatree_variable":
            node_path, variable = value
            return [node_path, _encode_provenance_hashable(variable)]
        return value


_EXECUTION_OPTIONS = pydantic.TypeAdapter(dict[str, bool | str])


def _parse_execution(value: typing.Any) -> ExecutionSettings:
    if isinstance(value, ExecutionSettings):
        return value
    return ExecutionSettings.from_options(_EXECUTION_OPTIONS.validate_python(value))


_RecordedSettings = typing.Annotated[
    ExecutionSettings,
    pydantic.BeforeValidator(_parse_execution),
    pydantic.PlainSerializer(ExecutionSettings.as_dict),
]


class FileReplayCall(pydantic.BaseModel):
    """Serializable call information used to reload file-backed provenance."""

    kind: typing.Literal["erlab_loader", "callable", "extension_loader"]
    target: str
    source_hash: str | None = None
    capability_id: str | None = None
    execution: _RecordedSettings | None = pydantic.Field(
        default=None, exclude_if=lambda value: value is None
    )
    kwargs: dict[str, typing.Any] = pydantic.Field(default_factory=dict)
    selection: FileDataSelection
    # These are facts about the accepted scan, not requests for the next one.
    cast_float64: bool = False
    # In standalone histories, preparation (e.g. selecting a plane) precedes
    # display. Later user operations such as Chunk follow it.
    computed_after: int | None = pydantic.Field(
        default=None, ge=0, exclude_if=lambda value: value is None
    )
    radian_coords: tuple[str, ...] = pydantic.Field(
        default=(), exclude_if=lambda value: not value
    )

    model_config = pydantic.ConfigDict(
        frozen=True,
        arbitrary_types_allowed=True,
        extra="forbid",
    )

    @property
    def computed(self) -> bool:
        return self.computed_after is not None

    def loader_call(self) -> typing.Self:
        """Return only the settings needed to read a fresh scan."""
        return (
            self.model_copy(update={"cast_float64": False, "computed_after": None})
            if self.cast_float64 or self.computed
            else self
        )

    @pydantic.model_validator(mode="before")
    @classmethod
    def _validate_serialized_shape(cls, value: typing.Any) -> typing.Any:
        if not isinstance(value, Mapping):
            return value
        payload = dict(value)
        selected_index = payload.pop("selected_index", None)
        if "selection" not in payload and selected_index is not None:
            payload["selection"] = {
                "kind": "parsed_index",
                "value": selected_index,
            }
        return payload

    @pydantic.model_validator(mode="after")
    def _validate_replay_call(self) -> typing.Self:
        if not self.target:
            raise ValueError("target must not be empty")
        if self.execution is not None and self.kind != "extension_loader":
            raise ValueError("Only a registered loader has recorded options")
        if self.kind == "extension_loader" and (
            not self.source_hash or not self.capability_id
        ):
            raise ValueError(
                "extension loader replay requires source_hash and capability_id"
            )
        if self.kind == "extension_loader":
            _script_name_key(self.target)
            _validate_source_hash(typing.cast("str", self.source_hash))
        if any(not isinstance(key, str) for key in self.kwargs):
            raise TypeError("file replay kwargs must use string keys")
        if self.kind == "extension_loader":
            from erlab.extensions._models import _require_finite_parameter_values

            _require_finite_parameter_values(self.kwargs)
        return self


class ReplayStage(pydantic.BaseModel):
    """Legacy schema-v2 transformation stage.

    New provenance must use :class:`ReplayStep`.  This model remains public only so
    saved schema-v2 workspaces and callers constructing their old payloads continue to
    deserialize.  The compatibility conversion is centralized in
    :meth:`ToolProvenanceSpec._migrate_legacy_replay_shape`; remove this class together
    with that converter when schema-v2 workspace support is retired.
    """

    source_kind: _SourceKind
    operations: tuple[pydantic.SerializeAsAny[ToolProvenanceOperation], ...] = ()

    model_config = pydantic.ConfigDict(
        frozen=True,
        arbitrary_types_allowed=True,
        extra="forbid",
    )

    @pydantic.field_validator("operations", mode="before")
    @classmethod
    def _validate_operations(
        cls, value: typing.Any
    ) -> tuple[ToolProvenanceOperation, ...]:
        if value is None:
            return ()
        if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
            raise TypeError("Serialized replay stage operations must be a sequence")
        operations = _normalize_legacy_display_operations(value)
        return tuple(
            operation
            for operation in operations
            if not _is_legacy_coord_order_cleanup(operation)
        )

    @pydantic.model_validator(mode="after")
    def _validate_live_operations(self) -> typing.Self:
        if any(not operation.live_applicable for operation in self.operations):
            raise TypeError(
                "legacy replay stages cannot contain script-only operations"
            )
        return self

    @classmethod
    def from_source_spec(cls, source: ToolProvenanceSpec) -> ReplayStage:
        live_source = require_live_source_spec(source)
        if live_source is None:
            raise TypeError("source must not be None")
        return cls(
            source_kind=typing.cast("_SourceKind", live_source.kind),
            operations=live_source.operations,
        )


class _SourceViewOperation(ToolProvenanceOperation):
    history_output_name: typing.ClassVar[str] = "derived"
    op: typing.Literal["source_view"] = "source_view"
    source_kind: _SourceKind

    def apply(self, data: xr.DataArray) -> xr.DataArray:
        return data.copy(deep=False)

    def derivation_label(self) -> str:
        if self.source_kind == "selection":
            return "Start from selected parent ImageTool data"
        if self.source_kind == "public_data":
            return "Start from current parent ImageTool public data"
        return "Start from current parent ImageTool data"

    def expression_code(
        self, input_name: str, *, source_name: str | None = None
    ) -> str:
        return f"{input_name}.copy(deep=False)"


class _LegacyReplayContext(pydantic.BaseModel):
    """Schema-v2 parent context retained only for exact legacy operation replay.

    Schema-v2 stage operations shared one ``parent_data`` value, while top-level
    operations received their own input as ``parent_data``. New operations are
    self-contained and new replay steps do not populate this model. Keeping the
    compatibility state on migrated steps makes the removal boundary explicit.
    """

    index: int
    input_policy: _ReplayInputPolicy

    model_config = pydantic.ConfigDict(frozen=True, extra="forbid")


class ReplayStep(pydantic.BaseModel):
    """One operation and its input bindings in a file or script."""

    operation: pydantic.SerializeAsAny[ToolProvenanceOperation]
    input_bindings: dict[str, str] = pydantic.Field(
        default_factory=dict,
        exclude_if=lambda value: not value,
    )
    input_policy: _ReplayInputPolicy | None = None
    context_names: tuple[str, ...] = pydantic.Field(
        default=(),
        exclude_if=lambda value: not value,
    )
    legacy_context: _LegacyReplayContext | None = pydantic.Field(
        default=None,
        exclude_if=lambda value: value is None,
    )

    model_config = pydantic.ConfigDict(
        frozen=True,
        arbitrary_types_allowed=True,
        extra="forbid",
    )

    @pydantic.field_validator("operation", mode="before")
    @classmethod
    def _validate_operation(cls, value: typing.Any) -> ToolProvenanceOperation:
        return parse_tool_provenance_operation(value)

    @pydantic.field_validator("input_bindings", mode="before")
    @classmethod
    def _validate_input_bindings(cls, value: typing.Any) -> dict[str, str]:
        if value is None:
            return {}
        if not isinstance(value, Mapping):
            raise TypeError("Replay step input bindings must be a mapping")
        bindings: dict[str, str] = {}
        for raw_slot, raw_name in value.items():
            slot = _validate_active_name(raw_slot)
            name = _validate_active_name(raw_name)
            if slot is None or name is None:
                raise ValueError("Replay step input bindings must not use None")
            bindings[slot] = name
        return bindings

    @pydantic.field_validator("context_names", mode="before")
    @classmethod
    def _validate_context_names(cls, value: typing.Any) -> tuple[str, ...]:
        if value is None:
            return ()
        if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
            raise TypeError("Replay step context names must be a sequence")
        names: list[str] = []
        for item in value:
            name = _validate_active_name(item)
            if name is None:
                raise ValueError("Replay step context names must not be None")
            if name not in names:
                names.append(name)
        return tuple(names)

    def _check_step_fields(self) -> None:
        """Check invariants that depend on several replay-step fields."""
        input_slots = self.operation.input_slots()
        if len(set(input_slots)) != len(input_slots) or any(
            _validate_active_name(slot) is None for slot in input_slots
        ):
            raise ValueError(
                "Operation input slots must be distinct Python identifiers"
            )
        expected_slots = set(input_slots)
        actual_slots = set(self.input_bindings)
        if actual_slots != expected_slots:
            raise ValueError(
                "Replay step input bindings must match the operation input slots"
            )
        if self.input_bindings and (
            self.input_policy is not None or self.legacy_context is not None
        ):
            raise ValueError(
                "Bound-input replay steps cannot define source input policies"
            )
        if self.input_policy is not None and self.legacy_context is not None:
            raise ValueError(
                "Replay steps cannot define both current and legacy input policies"
            )
        if self.input_policy is not None and not self.operation.live_applicable:
            raise TypeError("Source-backed replay steps require live operations")

    @pydantic.model_validator(mode="after")
    def _validate_step(self) -> typing.Self:
        self._check_step_fields()
        return self

    def model_copy(
        self,
        *,
        update: Mapping[str, typing.Any] | None = None,
        deep: bool = False,
    ) -> typing.Self:
        """Copy a step and recheck operation-to-binding invariants."""
        normalized = dict(update or {})
        if "operation" in normalized:
            normalized["operation"] = self._validate_operation(normalized["operation"])
        if "input_bindings" in normalized:
            normalized["input_bindings"] = self._validate_input_bindings(
                normalized["input_bindings"]
            )
        copied = super().model_copy(update=normalized, deep=deep)
        copied._check_step_fields()
        return copied

    @classmethod
    def from_source_spec(cls, source: ToolProvenanceSpec) -> tuple[ReplayStep, ...]:
        """Lower one live source into independently movable durable steps."""
        live_source = require_live_source_spec(source)
        if live_source is None:
            raise TypeError("source must not be None")
        input_policy: _ReplayInputPolicy = (
            "current" if live_source.kind == "full_data" else "restored"
        )
        if not live_source.operations:
            if live_source.kind == "full_data":
                return ()
            return (
                cls(
                    operation=_SourceViewOperation(
                        source_kind=typing.cast("_SourceKind", live_source.kind)
                    ),
                    input_policy="current",
                ),
            )
        return tuple(
            cls(operation=operation, input_policy=input_policy)
            for operation in live_source.operations
        )


def _steps_for_legacy_operations_update(
    current_steps: Sequence[ReplayStep],
    operations: Sequence[ToolProvenanceOperation],
) -> tuple[ReplayStep, ...]:
    """Translate the schema-v2 operations alias without dropping step metadata.

    Old extensions may insert, remove, replace, or reorder operation objects through
    ``model_copy(update={"operations": ...})``. Match retained operations by identity
    and then value, and transfer the remaining step metadata positionally to genuine
    replacements. New insertions receive a new unannotated step.

    Remove this function with the ``operations`` model-copy alias.
    """
    old_steps = tuple(current_steps)
    new_operations = tuple(operations)
    old_operation_payloads = tuple(
        step.operation.model_dump(mode="json") for step in old_steps
    )
    new_operation_payloads = tuple(
        operation.model_dump(mode="json") for operation in new_operations
    )
    unmatched_old = list(range(len(old_steps)))
    matched_old_by_new: dict[int, int] = {}

    for new_index, operation in enumerate(new_operations):
        for old_index in unmatched_old:
            if old_steps[old_index].operation is operation:
                matched_old_by_new[new_index] = old_index
                unmatched_old.remove(old_index)
                break

    for new_index, operation_payload in enumerate(new_operation_payloads):
        if new_index in matched_old_by_new:
            continue
        candidates = [
            old_index
            for old_index in unmatched_old
            if old_operation_payloads[old_index] == operation_payload
        ]
        if not candidates:
            continue
        first = old_steps[candidates[0]]
        if any(
            (
                candidate.input_policy,
                candidate.context_names,
                candidate.legacy_context,
            )
            != (
                first.input_policy,
                first.context_names,
                first.legacy_context,
            )
            for candidate in (old_steps[index] for index in candidates[1:])
        ):
            raise ValueError(
                "Cannot match duplicate operations with different replay metadata; "
                "update `steps` explicitly"
            )
        old_index = candidates[0]
        matched_old_by_new[new_index] = old_index
        unmatched_old.remove(old_index)

    unmatched_new = [
        index for index in range(len(new_operations)) if index not in matched_old_by_new
    ]
    matched_old_by_new.update(dict(zip(unmatched_new, unmatched_old, strict=False)))

    return tuple(
        ReplayStep(operation=operation)
        if (old_index := matched_old_by_new.get(new_index)) is None
        else old_steps[old_index].model_copy(update={"operation": operation})
        for new_index, operation in enumerate(new_operations)
    )


class FileLoadSource(pydantic.BaseModel):
    """Serializable file origin used by saved file-backed provenance."""

    path: str
    loader_label: str
    loader_text: str
    kwargs_text: str
    replay_call: FileReplayCall | None = None
    load_code: str | None = None

    model_config = pydantic.ConfigDict(
        frozen=True,
        arbitrary_types_allowed=True,
        extra="forbid",
    )

    @pydantic.field_validator("path", mode="before")
    @classmethod
    def _validate_path(cls, value: typing.Any) -> str:
        return str(value)

    @pydantic.field_validator("load_code", mode="before")
    @classmethod
    def _migrate_load_code(cls, value: typing.Any) -> typing.Any:
        if value is None or isinstance(value, str):
            return _migrate_legacy_nonuniform_restore_code(value)
        return value


class ScriptInput(pydantic.BaseModel):
    """Named input captured by script or multi-tool provenance.

    ``name`` is the immutable replay variable, ``label`` describes the recorded input,
    and ``node_uid`` and ``node_snapshot_token`` identify its optional live binding.
    ``follow_source`` selects current source data during reload; false retains the
    recorded revision. ``data_role`` selects its durable source or displayed view, and
    ``source_spec`` stores an optional immutable transform applied to raw live manager
    data or to a display-only external placeholder. ``provenance_spec`` stores the
    raw producer fallback. The Manager looks up the raw revision if there is
    no inline producer. ``fallback_role`` identifies older
    complete resolved fallbacks explicitly. ``revision_id`` selects the raw
    checkpoint. ``resolved_revision_id`` selects the value after the source transform.
    When omitted, ``label`` defaults to ``name``.
    """

    input_version: typing.Literal[1, 2] = 2
    fallback_role: typing.Literal["raw", "resolved"] = pydantic.Field(
        default="raw", exclude_if=lambda value: value == "raw"
    )
    name: str
    label: str = ""
    node_uid: str | None = None
    node_snapshot_token: str | None = None
    revision_id: str | None = pydantic.Field(
        default=None,
        exclude_if=lambda value: value is None,
    )
    resolved_revision_id: str | None = pydantic.Field(
        default=None,
        exclude_if=lambda value: value is None,
    )
    follow_source: bool = pydantic.Field(
        default=True,
        exclude_if=lambda value: value,
    )
    data_role: ScriptInputDataRole = pydantic.Field(
        default="displayed",
        exclude_if=lambda value: value == "displayed",
    )
    source_spec: dict[str, typing.Any] | None = pydantic.Field(
        default=None,
        exclude_if=lambda value: value is None,
    )
    provenance_spec: dict[str, typing.Any] | None = None

    model_config = pydantic.ConfigDict(
        frozen=True,
        arbitrary_types_allowed=True,
        extra="forbid",
    )

    @pydantic.model_validator(mode="before")
    @classmethod
    def _default_label_from_name(cls, value: typing.Any) -> typing.Any:
        if isinstance(value, Mapping) and (
            "label" not in value or value.get("label") is None
        ):
            value = dict(value)
            value["label"] = value.get("name")
        return value

    @pydantic.field_validator("name", mode="before")
    @classmethod
    def _validate_name(cls, value: typing.Any) -> str:
        name = _validate_active_name(value)
        if name is None:
            raise ValueError("script input name must not be None")
        return name

    @pydantic.field_validator("label", mode="before")
    @classmethod
    def _validate_label(cls, value: typing.Any) -> str:
        if not isinstance(value, str):
            raise TypeError("script input label must be a string")
        label = " ".join(value.split())
        if not label:
            raise ValueError("script input label must not be empty")
        return label

    @pydantic.field_validator("node_uid", mode="before")
    @classmethod
    def _validate_node_uid(cls, value: typing.Any) -> str | None:
        if value is None:
            return None
        return str(value)

    @pydantic.field_validator("node_snapshot_token", mode="before")
    @classmethod
    def _validate_node_snapshot_token(cls, value: typing.Any) -> str | None:
        if value is None:
            return None
        token = str(value)
        if not token:
            raise ValueError("script input snapshot token must not be empty")
        return token

    @pydantic.field_validator("revision_id", "resolved_revision_id", mode="before")
    @classmethod
    def _validate_revision_id(cls, value: typing.Any) -> str | None:
        if value is None:
            return None
        if not isinstance(value, str) or not value.strip():
            raise ValueError("script input revision ID must be a nonempty string")
        return value

    @pydantic.field_validator("provenance_spec", mode="before")
    @classmethod
    def _validate_provenance_spec(
        cls, value: typing.Any
    ) -> dict[str, typing.Any] | None:
        if value is None:
            return None
        if isinstance(value, ToolProvenanceSpec):
            return value.model_dump(mode="json")
        if isinstance(value, Mapping):
            return dict(value)
        raise TypeError(
            "script input provenance must be a ToolProvenanceSpec or mapping"
        )

    @pydantic.field_validator("source_spec", mode="before")
    @classmethod
    def _validate_source_spec(cls, value: typing.Any) -> dict[str, typing.Any] | None:
        if value is None:
            return None
        if isinstance(value, ToolProvenanceSpec):
            source_spec = value
        elif isinstance(value, Mapping):
            source_spec = parse_tool_provenance_spec(value)
        else:
            raise TypeError(
                "script input source spec must be a ToolProvenanceSpec or mapping"
            )
        source_spec = typing.cast("ToolProvenanceSpec", source_spec)
        require_live_source_spec(source_spec)
        return source_spec.model_dump(mode="json")

    def parsed_source_spec(self) -> ToolProvenanceSpec | None:
        """Parse the relative transform applied to the live input value."""
        return require_live_source_spec(parse_tool_provenance_spec(self.source_spec))

    @property
    def producer_revision_id(self) -> str | None:
        """Return the producer to look up when this input has no inline history."""
        return self.revision_id if self.provenance_spec is None else None

    def parsed_provenance_spec(self) -> ToolProvenanceSpec | None:
        """Parse the current serialized snapshot.

        Manager-level caches retain the parsed result at their explicit ownership
        boundaries. Parsing here keeps direct updates to the ordinary Python mapping
        observable and avoids a second cache with separate invalidation rules.
        """
        return parse_tool_provenance_spec(self.provenance_spec)

    def resolved_provenance_spec(
        self,
        input_provenance_resolver: Callable[[ScriptInput], ToolProvenanceSpec | None]
        | None = None,
    ) -> ToolProvenanceSpec | None:
        item = _normalize_legacy_script_input(self)
        producer = (
            input_provenance_resolver(item)
            if input_provenance_resolver is not None
            else item.parsed_provenance_spec()
        )
        source = item.parsed_source_spec()
        if item.fallback_role == "resolved" or source is None:
            return producer
        return compose_full_provenance(producer, source)


def _normalize_legacy_script_input(item: ScriptInput) -> ScriptInput:
    """Convert a saved complete fallback to an explicit provider result role."""
    if item.input_version == 2:
        return item
    return item.model_copy(
        update={
            "input_version": 2,
            "fallback_role": (
                "resolved"
                if item.source_spec is not None and item.provenance_spec is not None
                else "raw"
            ),
        }
    )


def parse_script_inputs(value: typing.Any) -> tuple[ScriptInput, ...]:
    """Parse saved named provenance inputs through one validation boundary."""
    if value is None:
        return ()
    if isinstance(value, (str, bytes)):
        try:
            value = json.loads(value)
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            raise TypeError("Serialized script inputs must be valid JSON") from exc
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise TypeError("Serialized script inputs must be a sequence")
    return tuple(
        item
        if isinstance(item, ScriptInput)
        else ScriptInput.model_validate({"input_version": 1, **item})
        for item in value
    )


def _script_input_reference_text(script_input: ScriptInput) -> str:
    if script_input.label == script_input.name:
        return script_input.name
    return f"{script_input.name} from {script_input.label}"


class _ScriptContextBinding(pydantic.BaseModel):
    """Hidden binding from the current script output to names used by later code."""

    operation_index: int
    names: tuple[str, ...]

    model_config = pydantic.ConfigDict(
        frozen=True,
        arbitrary_types_allowed=True,
        extra="forbid",
    )

    @pydantic.field_validator("operation_index", mode="before")
    @classmethod
    def _validate_operation_index(cls, value: typing.Any) -> int:
        if isinstance(value, bool) or not isinstance(value, int):
            raise TypeError("script context operation index must be an integer")
        if value < 0:
            raise ValueError("script context operation index must be non-negative")
        return value

    @pydantic.field_validator("names", mode="before")
    @classmethod
    def _validate_names(cls, value: typing.Any) -> tuple[str, ...]:
        if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
            raise TypeError("script context names must be a sequence")
        names: list[str] = []
        for item in value:
            name = _validate_active_name(item)
            if name is None:
                raise ValueError("script context names must not be None")
            if name not in names:
                names.append(name)
        if not names:
            raise ValueError("script context names must not be empty")
        return tuple(names)


def _operation_is_reorderable(operation: ToolProvenanceOperation) -> bool:
    if not _operation_is(operation, "script_code"):
        return operation.live_applicable
    return bool(
        getattr(operation, "copyable", False) and getattr(operation, "code", None)
    )


def operation_reorder_entry(
    operation: ToolProvenanceOperation,
) -> DerivationEntry | None:
    """Return the stable reorder-dialog entry for one stored operation.

    This intentionally excludes only operations that are structurally internal or
    explicitly hidden. Context-dependent display cleanup, such as eliding a no-op
    transpose or squeeze, must not change reorder boundaries.
    """
    entry = operation.derivation_entry()
    if _operation_is(operation, "script_code"):
        if not getattr(operation, "visible", True):
            return None
        if entry.code in {
            "derived = derived.isel()",
            "derived = derived.qsel()",
            "derived = derived.sel()",
        }:
            return None
    elif _operation_is(operation, "qsel", "isel", "sel"):
        if not getattr(operation, "decoded_kwargs", {}):
            return None
    elif _operation_is(operation, "rename", "source_view"):
        return None
    return entry


def operation_block_ref(
    operations: Sequence[ToolProvenanceOperation],
    ref: _ProvenanceStepRef,
) -> _ProvenanceOperationBlockRef | None:
    """Return the complete structural block containing an operation row."""
    if ref.kind != "operation" or ref.operation_index is None:
        return None
    operation_index = ref.operation_index
    if not 0 <= operation_index < len(operations):
        return None
    operation = operations[operation_index]
    if operation.group is None:
        return _ProvenanceOperationBlockRef(
            operation_index,
            operation_index + 1,
        )
    group_range = operation_group_range(operations, operation_index)
    if group_range is None:
        return None
    return _ProvenanceOperationBlockRef(*group_range)


def operation_block_refs(
    operations: Sequence[ToolProvenanceOperation],
) -> tuple[_ProvenanceOperationBlockRef, ...]:
    """Return every complete group and ungrouped operation in recipe order."""
    blocks: list[_ProvenanceOperationBlockRef] = []
    operation_index = 0
    while operation_index < len(operations):
        ref = operation_block_ref(
            operations, _ProvenanceStepRef("operation", operation_index=operation_index)
        )
        if ref is None:
            operation_index += 1
            continue
        blocks.append(ref)
        operation_index = ref.stop
    return tuple(blocks)


def _reorderable_operation_blocks(
    operations: Sequence[ToolProvenanceOperation],
    *,
    fixed_ref: _ProvenanceStepRef | None = None,
) -> tuple[_ProvenanceReorderBlock, ...]:
    """Return the structural atomic operation blocks in the flat recipe.

    Operation identity, grouping, and reorder visibility come directly from the
    stored provenance. Display streamlining and the hierarchical ``display_rows()``
    representation are deliberately not part of reorder planning.
    """
    reorder_entries = tuple(
        operation_reorder_entry(operation) for operation in operations
    )
    blocks: list[_ProvenanceReorderBlock] = []
    for block_ref in operation_block_refs(operations):
        start, stop = block_ref.start, block_ref.stop
        entries = tuple(
            entry
            for index in range(start, stop)
            if (entry := reorder_entries[index]) is not None
        )
        if not entries:
            continue
        if (
            fixed_ref is not None
            and fixed_ref.operation_index is not None
            and start <= fixed_ref.operation_index < stop
        ) or any(
            not _operation_is_reorderable(item) for item in operations[start:stop]
        ):
            continue
        blocks.append(
            _ProvenanceReorderBlock(
                block_ref,
                entries,
            )
        )
    return tuple(blocks)


def reorder_sections(
    operations: Sequence[ToolProvenanceOperation],
    *,
    fixed_ref: _ProvenanceStepRef | None = None,
) -> tuple[_ProvenanceReorderSection, ...]:
    """Return contiguous flat operation sections safe to permute."""
    segments: list[list[_ProvenanceReorderBlock]] = []
    for block in _reorderable_operation_blocks(operations, fixed_ref=fixed_ref):
        if not segments or segments[-1][-1].ref.stop != block.ref.start:
            segments.append([block])
        else:
            segments[-1].append(block)
    movable_segments = [segment for segment in segments if len(segment) >= 2]
    return tuple(
        _ProvenanceReorderSection(
            ref=_ProvenanceReorderSectionRef(
                segment[0].ref.start,
                segment[-1].ref.stop,
            ),
            label=(
                "Steps"
                if len(movable_segments) == 1
                else f"Steps — section {segment_index}"
            ),
            blocks=tuple(segment),
        )
        for segment_index, segment in enumerate(movable_segments, start=1)
    )


ReorderPlan: typing.TypeAlias = Mapping[
    _ProvenanceReorderSectionRef, Sequence[_ProvenanceOperationBlockRef]
]


def reorder_indices(
    operations: Sequence[ToolProvenanceOperation],
    orders: ReorderPlan,
    *,
    fixed_ref: _ProvenanceStepRef | None = None,
) -> list[int]:
    """Resolve requested moves against the actual groups and fixed operations."""
    sections = reorder_sections(operations, fixed_ref=fixed_ref)
    if not sections or set(orders) != {section.ref for section in sections}:
        raise ValueError("Provenance reorder plan does not match its sections")
    indices = list(range(len(operations)))
    for section in sections:
        expected = {block.ref for block in section.blocks}
        requested = tuple(orders[section.ref])
        if len(requested) != len(expected) or set(requested) != expected:
            raise ValueError(
                "Provenance reorder plan must contain every block exactly once"
            )
        indices[section.ref.start : section.ref.stop] = [
            index for block in requested for index in range(block.start, block.stop)
        ]
    return indices


class ToolProvenanceSpec(pydantic.BaseModel):
    """Describe the input to a tool or the recorded result of a calculation.

    Use :func:`full_data`, :func:`public_data` or :func:`selection` to specify
    what a child tool reads from its parent. The selection includes the cursor
    and bin arguments needed to repeat it. A file or script can supply a
    sequence of replay steps and named inputs.

    In the Manager, the graph records which input revisions produced a result
    and which inputs a future update will use. A spec exposes the accepted
    calculation to a tool. Its steps can describe only the last operation
    or group. Follow the inputs to inspect earlier calculations.

    Use :func:`parse_tool_provenance_spec` to restore a standalone result
    with its shared inputs and the settings of each operation.
    """

    schema_version: typing.Literal[3] = 3
    kind: typing.Literal["full_data", "public_data", "selection", "script", "file"]
    start_label: str | None = None
    seed_code: str | None = None
    active_name: str | None = None
    source_operations: tuple[pydantic.SerializeAsAny[ToolProvenanceOperation], ...] = (
        pydantic.Field(
            default=(),
            validation_alias=pydantic.AliasChoices("operations", "source_operations"),
            serialization_alias="operations",
        )
    )
    steps: tuple[ReplayStep, ...] = ()
    # A released or selected program can end at an image boundary without
    # a known result dtype. Normalize that result before any further use.
    image_output: bool = pydantic.Field(
        default=False, exclude_if=lambda value: not value
    )
    recorded_inputs: RecordedHistory | None = pydantic.Field(
        default=None, exclude_if=lambda value: value is None
    )
    file_load_source: FileLoadSource | None = None
    script_inputs: tuple[ScriptInput, ...] = ()
    root_input: ScriptInput | None = pydantic.Field(
        default=None,
        exclude_if=lambda value: value is None,
    )
    primary_input: str | None = pydantic.Field(
        default=None,
        exclude_if=lambda value: value is None,
    )

    model_config = pydantic.ConfigDict(
        frozen=True,
        arbitrary_types_allowed=True,
        extra="forbid",
        serialize_by_alias=True,
        ser_json_inf_nan="constants",
    )

    @pydantic.model_validator(mode="before")
    @classmethod
    def _validate_serialized_shape(cls, value: typing.Any) -> typing.Any:
        if not isinstance(value, Mapping):
            return value
        payload = cls._migrate_legacy_replay_shape(value)
        if payload.get("kind") == "script" and "active_name" not in payload:
            raise ValueError("script provenance specs must define `active_name`")
        return payload

    @pydantic.field_validator("recorded_inputs", mode="before")
    @classmethod
    def _validate_recorded_inputs(cls, value: typing.Any) -> RecordedHistory | None:
        if value is None:
            return None
        from erlab._provenance._document import RecordedHistory

        history = RecordedHistory.model_validate(value)
        history.lineage()
        return history

    @staticmethod
    def _migrate_legacy_replay_shape(
        value: Mapping[str, typing.Any],
    ) -> dict[str, typing.Any]:
        """Convert schema-v1/v2 containers to the flat schema-v3 step sequence.

        This is the sole compatibility boundary for saved replay stages, indexed
        script context bindings, and operations whose schema-v2 implementation read
        ``parent_data``. New runtime authoring never creates ``legacy_context`` values.
        """
        payload = dict(value)
        legacy_keys = (
            "replay_stages" in payload
            or "script_context_bindings" in payload
            or (
                payload.get("kind") in {"script", "file"}
                and "steps" not in payload
                and "operations" in payload
            )
        )
        schema_version = payload.get("schema_version", 2 if legacy_keys else 3)
        if schema_version == 3 and not legacy_keys:
            return payload
        if schema_version not in {1, 2, 3}:
            return payload

        kind = payload.get("kind")
        raw_operations = payload.get("operations") or ()
        if kind == "file" and raw_operations:
            raise ValueError("file provenance specs cannot define operations")
        raw_bindings = payload.pop("script_context_bindings", ()) or ()
        bindings_by_index: dict[int, tuple[str, ...]] = {}
        for raw_binding in raw_bindings:
            binding = (
                raw_binding
                if isinstance(raw_binding, _ScriptContextBinding)
                else _ScriptContextBinding.model_validate(raw_binding)
            )
            existing_names = bindings_by_index.get(binding.operation_index, ())
            bindings_by_index[binding.operation_index] = tuple(
                dict.fromkeys((*existing_names, *binding.names))
            )

        # Schema-v2 ScriptCodeOperation payloads can load names such as
        # ``parent_data`` from these indexed bindings. Attach the names to the
        # operation itself so saved scripts retain that behavior without keeping the
        # old parallel collection in the active model.

        steps: list[dict[str, typing.Any] | ReplayStep] = []
        raw_stages = payload.pop("replay_stages", ()) or ()
        if isinstance(raw_stages, (str, bytes)) or not isinstance(raw_stages, Sequence):
            raise TypeError("Serialized replay stages must be a sequence")
        for stage_index, raw_stage in enumerate(raw_stages):
            stage = (
                raw_stage
                if isinstance(raw_stage, ReplayStage)
                else ReplayStage.model_validate(raw_stage)
            )
            input_policy: _ReplayInputPolicy = (
                "current" if stage.source_kind == "full_data" else "restored"
            )
            if not stage.operations:
                if stage.source_kind == "full_data":
                    continue
                steps.append(
                    {
                        "operation": _SourceViewOperation(
                            source_kind=stage.source_kind
                        ),
                    }
                )
                continue
            steps.extend(
                {
                    "operation": operation,
                    "legacy_context": {
                        "index": stage_index,
                        "input_policy": input_policy,
                    },
                }
                for operation in stage.operations
            )

        if kind in {"script", "file"}:
            if isinstance(raw_operations, (str, bytes)) or not isinstance(
                raw_operations, Sequence
            ):
                raise TypeError("Serialized provenance operations must be a sequence")
            for index, operation in _normalize_legacy_display_operation_refs(
                raw_operations
            ):
                step: dict[str, typing.Any] = {
                    "operation": operation,
                    "context_names": bindings_by_index.get(index, ()),
                }
                if not _operation_is(operation, "script_code"):
                    # Schema-v2 applied each top-level structured operation with the
                    # operation input as both ``data`` and ``parent_data``. Retain that
                    # exact call contract for third-party operation subclasses until
                    # schema-v2 workspace compatibility is removed.
                    step["legacy_context"] = {
                        "index": len(raw_stages) + index,
                        "input_policy": "current",
                    }
                steps.append(step)
            payload["operations"] = ()
        payload["steps"] = steps
        payload["schema_version"] = 3
        return payload

    @pydantic.field_validator("active_name", mode="before")
    @classmethod
    def _validate_active_name_field(cls, value: typing.Any) -> str | None:
        return _validate_active_name(value)

    @pydantic.field_validator("primary_input", mode="before")
    @classmethod
    def _validate_primary_input(cls, value: typing.Any) -> str | None:
        return _validate_active_name(value)

    @pydantic.field_validator("seed_code", mode="before")
    @classmethod
    def _migrate_seed_code(cls, value: typing.Any) -> typing.Any:
        if value is None or isinstance(value, str):
            return _migrate_legacy_nonuniform_restore_code(value)
        return value

    @pydantic.field_validator("source_operations", mode="before")
    @classmethod
    def _validate_operations(
        cls, value: typing.Any
    ) -> tuple[ToolProvenanceOperation, ...]:
        if value is None:
            return ()
        if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
            raise TypeError("Serialized provenance operations must be a sequence")
        operations = _normalize_legacy_display_operations(value)
        return tuple(
            operation
            for operation in operations
            if not _is_legacy_coord_order_cleanup(operation)
        )

    @pydantic.field_validator("steps", mode="before")
    @classmethod
    def _validate_steps(cls, value: typing.Any) -> tuple[ReplayStep, ...]:
        if value is None:
            return ()
        if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
            raise TypeError("Serialized replay steps must be a sequence")
        if not all(isinstance(item, ReplayStep | Mapping) for item in value):
            raise TypeError("Serialized replay steps must be mappings")
        raw_operations = tuple(
            item.operation if isinstance(item, ReplayStep) else item.get("operation")
            for item in value
        )
        steps: list[ReplayStep] = []
        for index, operation in _normalize_legacy_display_operation_refs(
            raw_operations
        ):
            item = value[index]
            if isinstance(item, ReplayStep):
                steps.append(item.model_copy(update={"operation": operation}))
            else:
                steps.append(
                    ReplayStep.model_validate({**item, "operation": operation})
                )
        return tuple(
            step for step in steps if not _is_legacy_coord_order_cleanup(step.operation)
        )

    @pydantic.field_validator("script_inputs", mode="before")
    @classmethod
    def _validate_script_inputs(cls, value: typing.Any) -> tuple[ScriptInput, ...]:
        return parse_script_inputs(value)

    def _check_kind_fields(self) -> None:
        """Check invariants that depend on the provenance kind."""
        for step in self.steps:
            step._check_step_fields()
        if self.kind == "script":
            if self.start_label is None:
                raise ValueError("script provenance specs must define `start_label`")
            if self.source_operations:
                raise ValueError("script provenance specs must define replay steps")
            input_names = tuple(item.name for item in self.replay_inputs)
            if self.root_input is not None:
                if self.primary_input is not None or self.seed_code is not None:
                    raise ValueError(
                        "A root input cannot also define a primary input or seed"
                    )
                if len(set(input_names)) != len(input_names):
                    raise ValueError("Root and named inputs must have distinct names")
            if self.primary_input is not None:
                if len(set(input_names)) != len(input_names):
                    raise ValueError(
                        "Bound-input provenance requires distinct script input names"
                    )
                if self.primary_input not in input_names:
                    raise ValueError("primary_input must name a script input")
                if self.seed_code is not None:
                    raise ValueError(
                        "Bound-input provenance cannot also define seed code"
                    )
            bound_input_names = {
                name for step in self.steps for name in step.input_bindings.values()
            }
            if unknown_names := bound_input_names - set(input_names):
                raise ValueError(
                    "Replay step input bindings reference unknown script input "
                    f"{min(unknown_names)!r}"
                )
            if bound_input_names and self.replay_primary_input is None:
                raise ValueError("Bound-input provenance must define its primary input")
            return
        if self.kind == "file":
            if self.root_input is not None:
                raise ValueError("File provenance cannot define a root input")
            if self.start_label is None:
                raise ValueError("file provenance specs must define `start_label`")
            if self.active_name is None:
                raise ValueError("file provenance specs must define `active_name`")
            if self.file_load_source is None:
                raise ValueError("file provenance specs must define `file_load_source`")
            if self.file_load_source.replay_call is None:
                raise ValueError("file provenance specs must define `replay_call`")
            if (
                self.seed_code is None
                and self.file_load_source.replay_call.kind != "extension_loader"
            ):
                raise ValueError("file provenance specs must define `seed_code`")
            if self.source_operations:
                raise ValueError("file provenance specs must define replay steps")
            if self.primary_input is not None:
                raise ValueError("file provenance specs cannot define primary_input")
            if any(step.context_names for step in self.steps):
                raise ValueError("file provenance steps cannot define script context")
            if any(not step.operation.live_applicable for step in self.steps):
                raise ValueError(
                    "file provenance steps must contain live-applicable operations"
                )
            return
        if (
            self.start_label is not None
            or self.seed_code is not None
            or self.active_name is not None
            or self.file_load_source is not None
            or self.steps
            or self.script_inputs
            or self.primary_input is not None
            or self.root_input is not None
        ):
            raise ValueError(
                "Only script or file provenance specs may define `start_label`, "
                "`seed_code`, `active_name`, `file_load_source`, `steps`, or "
                "`script_inputs` or `primary_input`"
            )

    @pydantic.model_validator(mode="after")
    def _validate_kind_fields(self) -> typing.Self:
        self._check_kind_fields()
        return self

    @property
    def replay_inputs(self) -> tuple[ScriptInput, ...]:
        return (
            self.script_inputs
            if self.root_input is None
            else (self.root_input, *self.script_inputs)
        )

    @property
    def replay_primary_input(self) -> str | None:
        return self.primary_input if self.root_input is None else self.root_input.name

    def _for_new_file(
        self, *, computed: bool = False, cast_float64: bool = False
    ) -> ToolProvenanceSpec:
        """Drop the old image choices or record those of the newly loaded image."""
        from erlab._provenance._files import _resolve_load_func, restored_loader

        source = self.file_load_source
        if self.kind != "file" or source is None or source.replay_call is None:
            return self
        call = source.replay_call
        if call.computed == computed and call.cast_float64 == cast_float64:
            return self
        fresh = call.loader_call()
        if computed or cast_float64:
            fresh = fresh.model_copy(
                update={
                    "computed_after": len(self.steps) if computed else None,
                    "cast_float64": cast_float64,
                }
            )
        seed = self.seed_code
        code = source.load_code
        if call.cast_float64 != cast_float64 and call.kind != "extension_loader":
            loader = restored_loader((call.target, call.kwargs, call.selection))
            resolved = _resolve_load_func(loader, previous=fresh)
            if resolved is not None and call.selection.kind != "parsed_index":
                path = pathlib.Path(source.path)
                seed = resolved.load_code(path, assign=self.active_name or "derived")
                code = resolved.load_code(path, assign="data")
        return self.model_copy(
            update={
                "seed_code": seed,
                "file_load_source": source.model_copy(
                    update={"replay_call": fresh, "load_code": code}
                ),
            }
        )

    def with_replay_inputs(
        self,
        inputs: Sequence[ScriptInput],
        *,
        steps: Sequence[ReplayStep] | None = None,
    ) -> ToolProvenanceSpec:
        changes: dict[str, typing.Any] = {}
        if self.root_input is not None:
            changes["root_input"], *inputs = inputs
        changes["script_inputs"] = tuple(inputs)
        if steps is not None:
            changes["steps"] = tuple(steps)
        return self.model_copy(update=changes)

    def as_bound_script(self) -> ToolProvenanceSpec:
        """Project an explicit root through the shared named-input compiler."""
        if self.root_input is None:
            return self
        return self.model_copy(
            update={
                "root_input": None,
                "script_inputs": self.replay_inputs,
                "primary_input": self.root_input.name,
                # With only a root, the requested output name labels the
                # result. The input is the sole value available to replay.
                "active_name": (
                    self.active_name
                    if self.steps or self.script_inputs or self.active_name is None
                    else self.root_input.name
                ),
            }
        )

    @property
    def operations(self) -> tuple[ToolProvenanceOperation, ...]:
        """Return the ordered operations for this live source or durable recipe."""
        if self.kind in {"script", "file"}:
            return tuple(step.operation for step in self.steps)
        return self.source_operations

    @property
    def is_live_source(self) -> bool:
        return self.kind in {"full_data", "public_data", "selection"} and all(
            operation.live_applicable and not operation.input_slots()
            for operation in self.operations
        )

    def model_copy(
        self,
        *,
        update: Mapping[str, typing.Any] | None = None,
        deep: bool = False,
    ) -> typing.Self:
        """Copy while translating the schema-v2 ``operations`` update alias.

        ``BaseModel.model_copy`` does not validate aliases.  Older manager extensions
        may still update the serialized ``operations`` name directly, so keep this
        small compatibility translation until schema-v2 extension support is removed.
        New runtime code updates ``source_operations`` or ``steps`` explicitly.
        """
        normalized = dict(update or {})
        if "replay_stages" in normalized:
            raw_stages = normalized.pop("replay_stages")
            top_steps = tuple(
                step
                for step in self.steps
                if step.input_policy is None and step.legacy_context is None
            )
            legacy_payload = self._migrate_legacy_replay_shape(
                {
                    "schema_version": 2,
                    "kind": self.kind,
                    "operations": tuple(step.operation for step in top_steps),
                    "replay_stages": raw_stages,
                    "script_context_bindings": tuple(
                        _ScriptContextBinding(
                            operation_index=index,
                            names=step.context_names,
                        )
                        for index, step in enumerate(top_steps)
                        if step.context_names
                    ),
                }
            )
            normalized["steps"] = tuple(
                ReplayStep.model_validate(step)
                for step in legacy_payload.get("steps", ())
            )
        if "operations" in normalized:
            operations = tuple(
                _require_operation_instance(operation)
                for operation in normalized.pop("operations")
            )
            if self.kind in {"script", "file"}:
                current_steps = self._validate_steps(
                    normalized.get("steps", self.steps)
                )
                normalized["steps"] = _steps_for_legacy_operations_update(
                    current_steps,
                    operations,
                )
            else:
                normalized["source_operations"] = operations
        if "steps" in normalized:
            normalized["steps"] = self._validate_steps(normalized["steps"])
        if "source_operations" in normalized:
            normalized["source_operations"] = self._validate_operations(
                normalized["source_operations"]
            )
        if "script_inputs" in normalized:
            normalized["script_inputs"] = self._validate_script_inputs(
                normalized["script_inputs"]
            )
        if "root_input" in normalized and normalized["root_input"] is not None:
            value = normalized["root_input"]
            normalized["root_input"] = (
                value
                if isinstance(value, ScriptInput)
                else ScriptInput.model_validate(value)
            )
        if "primary_input" in normalized:
            normalized["primary_input"] = self._validate_primary_input(
                normalized["primary_input"]
            )
        validate_fields = bool(
            {
                "source_operations",
                "steps",
                "seed_code",
                "script_inputs",
                "primary_input",
                "root_input",
            }
            & normalized.keys()
        )
        copied = super().model_copy(update=normalized, deep=deep)
        if validate_fields:
            copied._check_kind_fields()
        return copied

    @property
    def _recording(self) -> RecordedHistory | None:
        """A portable graph owns its inputs independently of the Manager."""
        return None

    def _script_with_recorded_input(self) -> ToolProvenanceSpec:
        """Use the complete accepted result as the input to author-supplied code."""
        history = self._recording
        if history is None:
            raise ValueError("A recorded input needs a history")
        ((key, name),) = history.roots.items()
        return ToolProvenanceSpec(
            kind="script",
            start_label=self.start_label or "Input data",
            active_name=name,
            recorded_inputs=history,
            root_input=ScriptInput(
                name=name,
                follow_source=False,
                revision_id=key,
                resolved_revision_id=key,
            ),
        )

    def append_operations(
        self, *operations: ToolProvenanceOperation
    ) -> ToolProvenanceSpec:
        """Append operation instances to the spec.

        Runtime code should pass operation instances from this module. Saved mappings
        should be normalized with :func:`parse_tool_provenance_spec` before calling
        this method.
        """
        appended = tuple(_require_operation_instance(op) for op in operations)
        if self.kind in {"script", "file"}:
            if history := self._recording:
                if any(_operation_is(op, "script_code") for op in appended):
                    return self._script_with_recorded_input().append_operations(
                        *appended
                    )
                return history.append(appended, self.active_name or "derived")
            return self.model_copy(
                update={
                    "steps": (
                        *self.steps,
                        *(ReplayStep(operation=operation) for operation in appended),
                    )
                }
            )
        return self.model_copy(
            update={"source_operations": (*self.source_operations, *appended)}
        )

    def drop_trailing_rename(self) -> ToolProvenanceSpec:
        if not self.operations or not _operation_is(self.operations[-1], "rename"):
            return self
        if history := self._recording:
            return history.without_final_rename()
        if self.kind in {"script", "file"}:
            return self.model_copy(update={"steps": self.steps[:-1]})
        return self.model_copy(
            update={"source_operations": self.source_operations[:-1]}
        )

    def append_replacement_operations(
        self, *operations: ToolProvenanceOperation
    ) -> ToolProvenanceSpec:
        """Replace a final rename, if present, then append new operation instances."""
        return self.drop_trailing_rename().append_operations(*operations)

    def append_display_operation(
        self, operation: ToolProvenanceOperation
    ) -> ToolProvenanceSpec:
        """Append a live display operation without making a final name stale."""
        operation = _require_operation_instance(operation)
        if not self.is_live_source:
            raise TypeError("Display operations can only be appended to live sources")
        operations = self.operations
        if operations and _operation_is(operations[-1], "rename"):
            return self.drop_trailing_rename().append_operations(
                operation,
                operations[-1],
            )
        return self.append_operations(operation)

    def append_final_rename(self, name: str | None) -> ToolProvenanceSpec:
        return self.drop_trailing_rename().append_operations(
            _operation_instance("rename", name=name)
        )

    def append_replay_stage(self, source: ToolProvenanceSpec) -> ToolProvenanceSpec:
        """Compatibility alias for appending a live source as flat replay steps."""
        if self.kind not in {"file", "script"}:
            raise TypeError("Replay steps can only be appended to replay provenance")
        steps = ReplayStep.from_source_spec(source)
        if self._recording is not None:
            return self.append_operations(*(step.operation for step in steps))
        return self.model_copy(update={"steps": (*self.steps, *steps)})

    def _operation_for_ref(
        self, ref: _ProvenanceStepRef
    ) -> ToolProvenanceOperation | None:
        if ref.kind != "operation" or ref.operation_index is None:
            return None
        if 0 <= ref.operation_index < len(self.operations):
            return self.operations[ref.operation_index]
        return None

    def _replace_operation_ref(
        self,
        ref: _ProvenanceStepRef,
        replacements: Sequence[ToolProvenanceOperation],
    ) -> ToolProvenanceSpec:
        if ref.kind != "operation" or ref.operation_index is None:
            raise ValueError("Expected an operation provenance row reference")
        return self._replace_operation_range_ref(
            ref,
            ref.operation_index,
            ref.operation_index + 1,
            replacements,
        )

    def _replace_operation_range_ref(
        self,
        ref: _ProvenanceStepRef,
        start: int,
        stop: int,
        replacements: Sequence[ToolProvenanceOperation],
    ) -> ToolProvenanceSpec:
        if ref.kind != "operation" or ref.operation_index is None:
            raise ValueError("Expected an operation provenance row reference")
        if start < 0 or stop <= start:
            raise ValueError("Expected a non-empty operation range")
        replacement_ops = tuple(_require_operation_instance(op) for op in replacements)
        if self.kind not in {"script", "file"}:
            operations = list(self.source_operations)
            operations[start:stop] = replacement_ops
            return self.model_copy(update={"source_operations": tuple(operations)})

        replaced_steps = self.steps[start:stop]
        first_step = replaced_steps[0]
        common_input_policy = (
            first_step.input_policy
            if all(
                step.input_policy == first_step.input_policy for step in replaced_steps
            )
            else None
        )
        common_legacy_context = (
            first_step.legacy_context
            if all(
                step.legacy_context == first_step.legacy_context
                for step in replaced_steps
            )
            else None
        )
        replacement_steps = tuple(
            ReplayStep(
                operation=operation,
                input_bindings=(
                    first_step.input_bindings
                    if index == 0
                    and set(first_step.input_bindings) == set(operation.input_slots())
                    else {}
                ),
                input_policy=common_input_policy,
                context_names=first_step.context_names if index == 0 else (),
                legacy_context=common_legacy_context,
            )
            for index, operation in enumerate(replacement_ops)
        )
        steps = list(self.steps)
        steps[start:stop] = replacement_steps
        updates: dict[str, typing.Any] = {"steps": tuple(steps)}
        if self.kind == "script" and self.primary_input is not None:
            updates["script_inputs"] = self._script_inputs_for_steps(steps)
            if not steps:
                updates["active_name"] = self.primary_input
        return self.model_copy(update=updates)

    @staticmethod
    def available_input_name(name: str, used: set[str]) -> str:
        if name not in used:
            return name
        suffix = 1
        while f"{name}_{suffix}" in used:
            suffix += 1
        return f"{name}_{suffix}"

    def step_input(self, ref: _ProvenanceStepRef, slot: str) -> ScriptInput:
        index = ref.operation_index
        if ref.kind != "operation" or index is None or not 0 <= index < len(self.steps):
            raise ValueError(f"The step has no recorded {slot} input")
        name = self.steps[index].input_bindings.get(slot)
        if name is None:
            raise RuntimeError(f"The step has no {slot} input")
        for item in self.replay_inputs:
            if item.name == name:
                return item
        raise RuntimeError(f"The {slot} input is not available")

    def replace_operands(
        self,
        ref: _ProvenanceStepRef,
        operation: ToolProvenanceOperation,
        selected: Mapping[str, ScriptInput],
    ) -> ToolProvenanceSpec:
        """Rebind one use without changing other steps or Python variables."""
        if self.kind not in {"script", "file"}:
            return self._replace_operation_ref(ref, (operation,))
        index = ref.operation_index
        if index is None:
            raise ValueError("Expected an operation")
        previous = self.steps[index]
        keep = {self.replay_primary_input}
        for i, step in enumerate(self.steps):
            if i != index:
                keep.update(self._step_input_names(step))
            keep.update(step.context_names)
        slots = operation.input_slots()
        old = previous.input_bindings
        bindings = {slot: old[slot] for slot in slots if slot not in selected}
        keep.update(bindings.values())
        inputs = {
            item.name: item
            for item in self.replay_inputs
            if item.name in keep or item.name not in old.values()
        }
        for slot in slots:
            if slot in selected:
                name = old.get(slot)
                if name is None or name in inputs or name in keep:
                    name = self.available_input_name(slot, set(inputs))
                inputs[name] = selected[slot].model_copy(update={"name": name})
                bindings[slot] = name
        steps = list(self.steps)
        steps[index] = ReplayStep(
            operation=operation,
            input_bindings=bindings,
            context_names=previous.context_names,
        )
        return self.with_replay_inputs(tuple(inputs.values()), steps=steps)

    def _step_input_names(
        self, step: ReplayStep, *, code_analyzer: _CodeAnalyzer | None = None
    ) -> tuple[str, ...]:
        if not _operation_is(step.operation, "script_code"):
            return tuple(dict.fromkeys(step.input_bindings.values()))
        declared = tuple(item.name for item in self.replay_inputs)
        code = getattr(step.operation, "code", None)
        if code is None:
            return declared
        try:
            analysis = (code_analyzer or _CodeAnalyzer())(code)
        except SyntaxError:
            return declared
        return (
            declared
            if analysis.opaque
            else tuple(name for name in declared if name in analysis.referenced_names)
        )

    def _script_inputs_for_steps(
        self, steps: Sequence[ReplayStep]
    ) -> tuple[ScriptInput, ...]:
        if self.primary_input is None or any(
            _operation_is(step.operation, "script_code") for step in steps
        ):
            return self.script_inputs
        input_names = {
            self.primary_input,
            *(name for step in steps for name in self._step_input_names(step)),
        }
        return tuple(item for item in self.script_inputs if item.name in input_names)

    def _reorder_operation_blocks(
        self, orders: ReorderPlan, *, fixed_ref: _ProvenanceStepRef | None = None
    ) -> ToolProvenanceSpec:
        """Move complete operations together with their program bindings."""
        index_order = reorder_indices(self.operations, orders, fixed_ref=fixed_ref)
        if self.kind in {"script", "file"}:
            candidate = self.model_copy(
                update={"steps": tuple(self.steps[index] for index in index_order)}
            )
        else:
            candidate = self.model_copy(
                update={
                    "source_operations": tuple(
                        self.source_operations[index] for index in index_order
                    )
                }
            )
        return type(self).model_validate(candidate.model_dump(mode="python"))

    def _prefix_through_ref(self, ref: _ProvenanceStepRef) -> ToolProvenanceSpec:
        """Return a spec replaying through the referenced displayed row."""
        if ref.kind in {"start", "file_load"}:
            if self.kind in {"file", "script"}:
                if self.kind == "script" and self.primary_input is not None:
                    return self._prefix_with_steps(())
                updates: dict[str, typing.Any] = {"steps": ()}
                if output_name := self._script_seed_output_name():
                    updates["active_name"] = output_name
                return self.model_copy(update=updates)
            if self.kind in {"full_data", "public_data", "selection"}:
                return self.model_copy(update={"source_operations": ()})

        if ref.kind != "operation" or ref.operation_index is None:
            raise ValueError("This provenance row cannot be replayed as a prefix")
        end = ref.operation_index + 1
        if self.kind in {"script", "file"}:
            return self._prefix_with_steps(self.steps[:end])
        return self.model_copy(
            update={"source_operations": self.source_operations[:end]}
        )

    def _prefix_before_ref(self, ref: _ProvenanceStepRef) -> ToolProvenanceSpec:
        """Return a spec replaying to the input of the referenced operation row."""
        if ref.kind != "operation" or ref.operation_index is None:
            return self._prefix_through_ref(ref)
        if self.kind in {"script", "file"}:
            return self._prefix_with_steps(self.steps[: ref.operation_index])
        return self.model_copy(
            update={"source_operations": self.source_operations[: ref.operation_index]}
        )

    def _prefix_with_steps(self, steps: Sequence[ReplayStep]) -> ToolProvenanceSpec:
        """Return a replay prefix with the name produced by its final step."""
        updates: dict[str, typing.Any] = {"steps": tuple(steps)}
        if self.kind == "script" and self.primary_input is not None:
            updates["script_inputs"] = self._script_inputs_for_steps(steps)
        if len(steps) == len(self.steps):
            return self.model_copy(update=updates)
        if self.kind == "script":
            current_name = (
                self.replay_primary_input or self.active_name
                if self.seed_code is None
                else self._script_seed_output_name()
            )
            for step in steps:
                operation = step.operation
                if _operation_is(operation, "script_code"):
                    code = typing.cast("str | None", getattr(operation, "code", None))
                    if code is not None and self.active_name is not None:
                        current_name = _script_codes_output_name(
                            (code,),
                            active_name=self.active_name,
                            current_name=current_name,
                        )
                    continue
                if preferred_name := operation.replay_step_output_name(final=False):
                    current_name = preferred_name
            if current_name is not None:
                updates["active_name"] = current_name
        return self.model_copy(update=updates)

    @property
    def _file_load_name(self) -> str:
        return self._script_seed_output_name() or self.active_name or "derived"

    @property
    def _file_load_steps(self) -> tuple[ReplayStep, ...]:
        return () if self.kind == "script" else self.steps

    def _with_file_load(self, replacement: ToolProvenanceSpec) -> ToolProvenanceSpec:
        """Keep the program after the file load and its other inputs."""
        if self.kind != "script" or replacement.kind == "script":
            return replacement
        return self.model_copy(
            update={
                "start_label": replacement.start_label,
                "seed_code": replacement.seed_code,
                "file_load_source": replacement.file_load_source,
            }
        )

    def _relink_file(self, path: pathlib.Path) -> ToolProvenanceSpec:
        """Relink a recorded file while keeping its loader and selection."""
        source = self.file_load_source
        if source is None or source.replay_call is None:
            raise RuntimeError("Matching file load is no longer replayable")
        old = str(pathlib.Path(source.path).expanduser())
        new = str(path.expanduser())

        def relink(code: str | None) -> str | None:
            if code is None:
                return None
            if repr(old) in code:
                return code.replace(repr(old), repr(new))
            return code.replace(old, new)

        return self.model_copy(
            update={
                "seed_code": relink(self.seed_code),
                "file_load_source": source.model_copy(
                    update={"path": new, "load_code": relink(source.load_code)}
                ),
            }
        )

    def _script_seed_output_name(self) -> str | None:
        """Return the variable produced by this script spec's seed code."""
        if self.kind != "script" or self.seed_code is None or self.active_name is None:
            return None
        return _script_codes_output_name(
            (self.seed_code,),
            active_name=self.active_name,
            current_name=None,
        )

    def _start_entry(self) -> DerivationEntry:
        if self.kind in {"full_data", "public_data"}:
            return DerivationEntry(
                "Start from current parent ImageTool data",
                None,
                False,
            )
        if self.kind == "selection":
            return DerivationEntry(
                "Start from selected parent ImageTool data",
                None,
                False,
            )
        if self.kind == "file":
            return DerivationEntry(
                typing.cast("str", self.start_label),
                None,
                False,
            )
        return DerivationEntry(
            typing.cast("str", self.start_label),
            None,
            False,
        )

    @staticmethod
    def _streamlined_operations(
        operations: Sequence[ToolProvenanceOperation],
        *,
        parent_data: xr.DataArray | None = None,
    ) -> tuple[ToolProvenanceOperation, ...]:
        return tuple(
            operation
            for _, operation in ToolProvenanceSpec._streamlined_operation_refs(
                operations,
                parent_data=parent_data,
            )
        )

    @staticmethod
    def _streamlined_operation_refs(
        operations: Sequence[ToolProvenanceOperation],
        *,
        parent_data: xr.DataArray | None = None,
    ) -> tuple[tuple[int, ToolProvenanceOperation], ...]:
        context = _ProvenanceDisplayContext.from_source(parent_data)

        streamlined: list[tuple[int, ToolProvenanceOperation]] = []
        for index, operation in enumerate(operations):
            hide_operation = False

            if _operation_is(operation, "script_code"):
                entry = operation.derivation_entry()
                hide_operation = (
                    not getattr(operation, "visible", True)
                ) or entry.code in {
                    "derived = derived.isel()",
                    "derived = derived.qsel()",
                    "derived = derived.sel()",
                }
            # Rule 1: drop empty selection operations.
            elif _operation_is(operation, "qsel", "isel", "sel"):
                hide_operation = not getattr(operation, "decoded_kwargs", {})
            # Rule 2: hide source-view compatibility operations.
            elif _operation_is(operation, "source_view"):
                hide_operation = True
            # Rule 2c: hide final whole-array name changes unless arbitrary script code
            # follows and may observe the DataArray name.
            elif _operation_is(operation, "rename"):
                hide_operation = (
                    _is_whole_array_rename_entry(operation.derivation_entry())
                    and bool(streamlined)
                    and not any(
                        _operation_is(later_operation, "script_code")
                        for later_operation in operations[index + 1 :]
                    )
                )
            # Rule 3: drop transpose calls that do not change dimension order.
            elif _operation_is(operation, "transpose") and context.dims is not None:
                operation_dims = getattr(operation, "dims", None)
                target_dims = (
                    tuple(operation_dims)
                    if operation_dims is not None
                    else tuple(reversed(context.dims))
                )
                hide_operation = target_dims == context.dims
            # Rule 4: drop squeeze calls that would not remove singleton dimensions.
            elif _operation_is(operation, "squeeze") and context.sizes is not None:
                operation_dims = getattr(operation, "dims", None)
                if operation_dims is None:
                    hide_operation = not any(
                        size == 1 for size in context.sizes.values()
                    )
                else:
                    hide_operation = not any(
                        context.sizes.get(dim) == 1 for dim in operation_dims
                    )
            if not hide_operation:
                streamlined.append((index, operation))

            # Rule 6: keep anything ambiguous. Metadata-only display never executes
            # operations; if a step has unknown effects, later no-op checks become
            # conservative and preserve rows/code.
            context = context.advance(operation)

        return tuple(streamlined)

    def _display_operations(
        self, *, parent_data: xr.DataArray | None = None
    ) -> tuple[ToolProvenanceOperation, ...]:
        if self.kind in {"script", "file"}:
            raise TypeError("Script and file provenance use custom display filtering")
        return self._streamlined_operations(
            self.operations,
            parent_data=parent_data,
        )

    def to_replay_spec(self) -> ToolProvenanceSpec:
        """Return the durable replay form for this spec.

        File and script specs already describe replay. For a live source, this
        method converts its operations to steps that a tool can compose with
        an earlier calculation. The Manager reads the recorded revisions for
        history and Python export. It uses the graph recipe for Refresh.
        Live ImageTool refresh uses the original single-parent spec via
        :func:`require_live_source_spec`.
        """
        if self.kind in {"script", "file"}:
            return self

        return ToolProvenanceSpec(
            kind="script",
            start_label=self._start_entry().label,
            seed_code=_DEFAULT_REPLAY_SEED_CODE,
            active_name="derived",
            file_load_source=self.file_load_source,
            steps=ReplayStep.from_source_spec(self),
        )

    def apply(
        self,
        parent_data: xr.DataArray,
        *,
        routine_source: RoutineSource | None = None,
        authorization: object | None = None,
    ) -> xr.DataArray:
        """Apply live operations with extension and stored-code authorization."""
        self._check_kind_fields()
        require_live_source_spec(self)
        return apply_live_operations(
            parent_data,
            self.operations,
            sort_coords=self.kind == "selection",
            routine_source=routine_source,
            authorization=authorization,
        )

    def selected_view(
        self, data: xr.DataArray, *, transpose: bool, squeeze: bool
    ) -> tuple[ToolProvenanceSpec, xr.DataArray]:
        """Record the requested layout on an already evaluated plot selection."""
        from erlab._provenance._operations import SqueezeOperation, TransposeOperation

        steps: list[ToolProvenanceOperation] = []
        if transpose:
            steps.append(TransposeOperation(dims=data.dims[::-1]))
        if squeeze and 1 in data.shape:
            steps.append(SqueezeOperation())
        if not steps:
            return self, data
        return self.append_operations(*steps), selection(*steps).apply(data)

    def _generated_replay_graph(
        self,
        *,
        parent_data: xr.DataArray | None = None,
        input_store: ReplayStore | None = None,
    ) -> tuple[ReplayGraph, str] | None:
        """Compile the graph used for concise public replay code.

        Copied code omits the adjustments ImageTool makes for rendering.
        """
        from erlab._provenance._replay import ReplayGraphError, compile_replay_graph

        try:
            source = self
            if self.kind not in {"script", "file"}:
                if not self.is_live_source:
                    return None
                display_operations = self._display_operations(parent_data=parent_data)
                if not display_operations:
                    return None
                source = self.model_copy(
                    update={"source_operations": display_operations}
                )
                source = source.to_replay_spec()
            graph = compile_replay_graph(
                source,
                display=True,
                input_store=input_store,
            )
            output_name = typing.cast("str", source.active_name)
        except ReplayGraphError:
            return None
        else:
            return graph, output_name

    def _for_operation_edit(self, ref: _ProvenanceStepRef) -> ToolProvenanceSpec:
        """Bind a recognized one-input assignment only for a proposed edit."""
        if (
            ref.operation_index != 0
            or (operation := self._named_input_expression(0)) is None
        ):
            return self
        bound = self.model_copy(update={"primary_input": self.script_inputs[0].name})
        return bound._replace_operation_ref(ref, (operation,))

    def _named_input_expression(self, index: int) -> ToolProvenanceOperation | None:
        """Recognize an assignment from a single named input without executing it."""
        if index or self.primary_input or len(self.script_inputs) != 1:
            return None
        expr = self._assigned_expression()
        return (
            None
            if expr is None
            else operation_from_expression(expr, primary=self.script_inputs[0].name)
        )

    def _released_primary_input(self) -> str | None:
        """Recover the operand of a released console or clipboard assignment."""
        primary = self.replay_primary_input
        if len(self.steps) != 1 or (expr := self._assigned_expression()) is None:
            return primary
        used = self._step_input_names(self.steps[0])
        if primary in used or not used:
            return primary
        if len(used) == 1:
            return used[0]
        match expr:
            case ast.BinOp(left=ast.Name(id=left), right=ast.Name(id=right)) if set(
                used
            ) == {left, right}:
                return left
        return None

    def _assigned_expression(self) -> ast.expr | None:
        from erlab._provenance._operations import ScriptCodeOperation

        if self.seed_code or not self.steps:
            return None
        operation = self.steps[0].operation
        if not isinstance(operation, ScriptCodeOperation) or not operation.code:
            return None
        try:
            body = ast.parse(operation.code).body
        except SyntaxError:
            return None
        match body:
            case [ast.Assign(targets=[ast.Name(id=name)], value=expr)] if (
                name == self.active_name
            ):
                return expr
        return None

    def display_rows(
        self,
        *,
        parent_data: xr.DataArray | None = None,
        scope: typing.Literal["display", "source"] = "display",
        source_label_resolver: Callable[[ScriptInput], str] | None = None,
        _input_history: Callable[
            [ScriptInput], ToolProvenanceSpec | None
        ] = ScriptInput.resolved_provenance_spec,
        _lazy_script_inputs: bool = False,
        _script_input_path: tuple[int, ...] = (),
        _on_primary_chain: bool = True,
        _code_analyzer: _CodeAnalyzer | None = None,
        _edit_owner_uid: str | None = None,
    ) -> list[_ProvenanceDisplayRow]:
        """Return streamlined derivation rows for UI, editing, and copy-code output.

        The display hides internal ImageTool normalization steps. The recorded
        operations remain available through :attr:`operations`.
        """
        if self.root_input is not None:
            return self.as_bound_script().display_rows(
                parent_data=parent_data,
                scope=scope,
                source_label_resolver=source_label_resolver,
                _input_history=_input_history,
                _lazy_script_inputs=_lazy_script_inputs,
                _script_input_path=_script_input_path,
                _on_primary_chain=_on_primary_chain,
                _code_analyzer=_code_analyzer,
                _edit_owner_uid=_edit_owner_uid,
            )
        operations = self.operations
        code_analyzer = _code_analyzer or _CodeAnalyzer()
        start_ref = _ProvenanceStepRef(
            "file_load"
            if self.kind == "file"
            or (self.kind == "script" and self.file_load_source is not None)
            else "start"
        )
        rows = [
            _ProvenanceDisplayRow(
                self._start_entry(),
                edit_ref=start_ref if start_ref.kind == "file_load" else None,
                replay_ref=start_ref,
                scope=scope,
                script_input_path=_script_input_path,
                on_primary_chain=_on_primary_chain,
            )
        ]

        if self.kind == "script":

            def input_row(index: int, *, primary: bool) -> _ProvenanceDisplayRow:
                script_input = self.script_inputs[index]
                child_path = (*_script_input_path, index)
                on_primary_chain = primary and _on_primary_chain
                source_spec = script_input.parsed_source_spec()
                revision_id = (
                    script_input.revision_id
                    if source_spec is None
                    or (source_spec.kind == "full_data" and not source_spec.operations)
                    else script_input.resolved_revision_id
                )

                def load_children() -> tuple[_ProvenanceDisplayRow, ...]:
                    nested = _input_history(script_input)
                    if nested is None:
                        return ()
                    nested_rows = nested.display_rows(
                        scope=scope,
                        source_label_resolver=source_label_resolver,
                        _input_history=_input_history,
                        _lazy_script_inputs=_lazy_script_inputs,
                        _script_input_path=child_path,
                        _on_primary_chain=on_primary_chain,
                        _code_analyzer=code_analyzer,
                        _edit_owner_uid=_edit_owner_uid,
                    )
                    if nested_rows and revision_id is not None:
                        final_index = next(
                            index
                            for index in range(len(nested_rows) - 1, -1, -1)
                            if nested_rows[index].on_primary_chain
                            or not on_primary_chain
                        )
                        nested_rows[final_index] = replace(
                            nested_rows[final_index],
                            revision_id=revision_id,
                        )
                    return tuple(nested_rows)

                children: tuple[_ProvenanceDisplayRow, ...] = ()
                children_factory = None
                if _lazy_script_inputs and not primary:
                    if (
                        script_input.provenance_spec is not None
                        or revision_id is not None
                    ):
                        children_factory = load_children
                else:
                    children = load_children()
                if source_label_resolver is None:
                    label = f"Use {_script_input_reference_text(script_input)}"
                else:
                    source_label = source_label_resolver(script_input)
                    label = (
                        "Missing"
                        if source_label == "Missing"
                        else f"Use {script_input.name} from {source_label}"
                    )
                return _ProvenanceDisplayRow(
                    DerivationEntry(label, None, False),
                    replay_ref=_ProvenanceStepRef(
                        "script_input", script_input_index=index
                    ),
                    scope=scope,
                    children=children,
                    script_input_path=_script_input_path,
                    on_primary_chain=on_primary_chain,
                    revision_id=revision_id,
                    recorded_input=script_input,
                    _children_factory=children_factory,
                )

            displayed_operations = self._streamlined_operation_refs(operations)
            if self.primary_input is not None:
                primary_index = next(
                    index
                    for index, item in enumerate(self.script_inputs)
                    if item.name == self.primary_input
                )
                primary_row = input_row(primary_index, primary=True)
                rows = list(primary_row.children) or [primary_row]
                attached_inputs = {
                    name
                    for operation_index, _operation in displayed_operations
                    for name in self._step_input_names(
                        self.steps[operation_index], code_analyzer=code_analyzer
                    )
                }
                rows.extend(
                    input_row(index, primary=False)
                    for index, item in enumerate(self.script_inputs)
                    if item.name != self.primary_input
                    and item.name not in attached_inputs
                )
            else:
                rows.extend(
                    input_row(index, primary=False)
                    for index in range(len(self.script_inputs))
                )

            input_indices = {
                item.name: index for index, item in enumerate(self.script_inputs)
            }
            for operation_index, operation in displayed_operations:
                auxiliary_indices = (
                    dict.fromkeys(
                        input_indices[name]
                        for name in self._step_input_names(
                            self.steps[operation_index], code_analyzer=code_analyzer
                        )
                        if name != self.primary_input
                    )
                    if self.primary_input is not None
                    else {}
                )
                rows.append(
                    _ProvenanceDisplayRow(
                        operation.derivation_entry(),
                        operation=self._named_input_expression(operation_index)
                        or operation,
                        edit_owner_uid=_edit_owner_uid,
                        edit_ref=(
                            None
                            if (
                                _operation_is(operation, "script_code")
                                and (
                                    getattr(operation, "code", None) is None
                                    or not getattr(operation, "copyable", False)
                                )
                            )
                            else _ProvenanceStepRef(
                                "operation", operation_index=operation_index
                            )
                        ),
                        replay_ref=_ProvenanceStepRef(
                            "operation", operation_index=operation_index
                        ),
                        scope=scope,
                        children=tuple(
                            input_row(index, primary=False)
                            for index in auxiliary_indices
                        ),
                        script_input_path=_script_input_path,
                        on_primary_chain=_on_primary_chain,
                    )
                )
            return rows

        rows.extend(
            _ProvenanceDisplayRow(
                operation.derivation_entry(),
                operation=operation,
                edit_owner_uid=_edit_owner_uid,
                edit_ref=_ProvenanceStepRef(
                    "operation", operation_index=operation_index
                ),
                replay_ref=_ProvenanceStepRef(
                    "operation", operation_index=operation_index
                ),
                scope=scope,
                script_input_path=_script_input_path,
                on_primary_chain=_on_primary_chain,
            )
            for operation_index, operation in self._streamlined_operation_refs(
                operations,
                parent_data=parent_data,
            )
        )
        return rows

    def display_code(
        self,
        *,
        parent_data: xr.DataArray | None = None,
        input_store: ReplayStore | None = None,
    ) -> str | None:
        """Return representative public code for UI and clipboard actions.

        The code describes the calculation. It can omit internal display
        adjustments and copies that protect the original array.
        """
        from erlab._provenance._replay import ReplayGraphError, emit_replay_code

        compiled = self._generated_replay_graph(
            parent_data=parent_data, input_store=input_store
        )
        if compiled is None:
            return None
        graph, output_name = compiled
        try:
            return emit_replay_code(graph, output_name=output_name) or None
        except ReplayGraphError:
            return None


def parse_tool_provenance_spec(
    value: ToolProvenanceSpec | Mapping[str, typing.Any] | None,
) -> ToolProvenanceSpec | None:
    """Parse a serialized provenance payload into a validated spec instance.

    This is the deserialize boundary for saved tool and workspace metadata. Runtime
    authoring code should pass :class:`ToolProvenanceSpec` instances directly.
    """
    if value is None:
        return None
    if isinstance(value, ToolProvenanceSpec):
        return value
    if isinstance(value, dict) and value.get("kind") == "recorded":
        from erlab._provenance._document import RecordedHistory

        return RecordedHistory.model_validate(value).as_spec()
    return _normalize_legacy_concat_script(
        _normalize_script_code_operations(
            _normalize_legacy_display_script(ToolProvenanceSpec.model_validate(value))
        )
    )


def has_file_load_source(
    value: ToolProvenanceSpec | Mapping[str, typing.Any] | None,
) -> bool:
    """Return whether a spec records a file origin, independent of replay kind."""
    spec = parse_tool_provenance_spec(value)
    return spec is not None and spec.file_load_source is not None


def iter_operation_refs(
    value: ToolProvenanceSpec | Mapping[str, typing.Any] | None,
) -> Iterator[tuple[_ProvenanceStepRef, ToolProvenanceOperation]]:
    """Yield operation references in replay order across all operation stores."""
    spec = parse_tool_provenance_spec(value)
    if spec is None:
        return
    for operation_index, operation in enumerate(spec.operations):
        yield (
            _ProvenanceStepRef("operation", operation_index=operation_index),
            operation,
        )


def rebase_script_inputs_node_uids(
    script_inputs: Sequence[ScriptInput],
    uid_map: Mapping[str, str],
) -> tuple[ScriptInput, ...]:
    """Return named inputs with manager node UIDs remapped recursively."""
    if not uid_map:
        return tuple(script_inputs)

    rebased_inputs: list[ScriptInput] = []
    for script_input in script_inputs:
        updates: dict[str, typing.Any] = {}
        if script_input.node_uid is not None and script_input.node_uid in uid_map:
            updates["node_uid"] = uid_map[script_input.node_uid]

        nested = script_input.parsed_provenance_spec()
        if nested is not None:
            rebased_nested = rebase_script_input_node_uids(nested, uid_map)
            if rebased_nested != nested:
                updates["provenance_spec"] = rebased_nested.model_dump(mode="json")

        rebased_inputs.append(
            script_input.model_copy(update=updates) if updates else script_input
        )
    return tuple(rebased_inputs)


def rebase_script_input_node_uids(
    value: ToolProvenanceSpec | Mapping[str, typing.Any],
    uid_map: Mapping[str, str],
) -> ToolProvenanceSpec:
    """Return ``value`` with script input node UIDs remapped recursively."""
    spec = parse_tool_provenance_spec(value)
    if spec is None:
        raise TypeError("Expected provenance spec")
    if not uid_map or not spec.replay_inputs:
        return spec

    script_inputs = rebase_script_inputs_node_uids(spec.replay_inputs, uid_map)
    if script_inputs == spec.replay_inputs:
        return spec
    return spec.with_replay_inputs(script_inputs)


def to_replay_provenance_spec(
    value: ToolProvenanceSpec | Mapping[str, typing.Any] | None,
) -> ToolProvenanceSpec | None:
    """Parse a tool spec and return its replay form."""
    spec = parse_tool_provenance_spec(value)
    if spec is None:
        return None
    return spec.to_replay_spec()


def mark_promoted_1d_source(data: xr.DataArray) -> xr.DataArray:
    """Identify a synthetic dimension on a previously promoted 1D source."""
    # The renderer can add an axis without changing the public input. Only
    # a stored array that still has that extra axis needs cleanup on replay.
    if data.ndim == 1:
        return data
    data.attrs = dict(data.attrs)
    data.attrs[_PROMOTED_1D_SOURCE_ATTR] = True
    return data


def compose_display_provenance(
    parent: ToolProvenanceSpec | Mapping[str, typing.Any] | None,
    source_spec: ToolProvenanceSpec | Mapping[str, typing.Any] | None,
    *,
    parent_data: xr.DataArray | None = None,
) -> ToolProvenanceSpec | None:
    """Compose streamlined display provenance from a live source spec."""
    parent_spec = to_replay_provenance_spec(parent)
    source = require_live_source_spec(source_spec)
    if source is None:
        return parent_spec
    if (
        parent_spec is not None
        and source.kind in {"full_data", "public_data"}
        and not source.operations
    ):
        return parent_spec
    if (
        direct_replay_input_name(parent_spec) is not None
        and parent_data is not None
        and parent_data.attrs.get(_PROMOTED_1D_SOURCE_ATTR, False)
        and source.kind == "selection"
    ):
        saw_synthetic_cleanup = False
        for operation in source.operations:
            if _operation_is(operation, "qsel", "isel", "sel"):
                selection_kwargs = getattr(operation, "decoded_kwargs", {})
                if selection_kwargs:
                    selection_dims = {
                        key.removesuffix("_width") if isinstance(key, str) else key
                        for key in selection_kwargs
                    }
                    if not (
                        parent_data.sizes.get("stack_dim") == 1
                        and selection_dims == {"stack_dim"}
                    ):
                        break
                    saw_synthetic_cleanup = True
                continue
            if (
                _operation_is(operation, "squeeze")
                and getattr(operation, "dims", None) is None
                and not getattr(operation, "drop", False)
            ):
                saw_synthetic_cleanup = True
                continue
            break
        else:
            if saw_synthetic_cleanup:
                return parent_spec

    display_operations = tuple(
        operation
        for _, operation in ToolProvenanceSpec._streamlined_operation_refs(
            source.operations,
            parent_data=parent_data,
        )
    )
    if parent_spec is not None and (history := parent_spec._recording):
        return history.append(display_operations, "derived")
    local_spec = ToolProvenanceSpec(
        kind="script",
        start_label=source._start_entry().label,
        seed_code=_DEFAULT_REPLAY_SEED_CODE,
        active_name="derived",
        # Display provenance is already rooted at the displayed parent expression.
        steps=tuple(
            ReplayStep(operation=operation) for operation in display_operations
        ),
    )
    if parent_spec is None:
        return local_spec
    return compose_full_provenance(
        parent_spec,
        local_spec.model_copy(update={"seed_code": None}),
    )


def direct_replay_input_name(
    value: ToolProvenanceSpec | Mapping[str, typing.Any] | None,
) -> str | None:
    """Return a direct input expression for simple replay seeds.

    This only applies to non-default single-line seeds such as watched variables.
    Generic replay aliases like ``derived = data`` continue to use ``derived`` so
    existing non-watched code generation remains stable.
    """
    spec = to_replay_provenance_spec(value)
    if (
        spec is None
        or spec.operations
        or spec.script_inputs
        or spec.seed_code is None
        or spec.seed_code == _DEFAULT_REPLAY_SEED_CODE
    ):
        return None

    prefix = "derived = "
    if not spec.seed_code.startswith(prefix):
        return None

    name = spec.seed_code.removeprefix(prefix).strip()
    if not name.isidentifier() or keyword.iskeyword(name):
        try:
            parsed = ast.parse(name, mode="eval")
        except SyntaxError:
            return None
        match parsed.body:
            case ast.Call(
                func=ast.Attribute(
                    value=ast.Name(id=base_name),
                    attr="astype",
                ),
                args=[
                    ast.Attribute(
                        value=ast.Name(id="np"),
                        attr="float64",
                    )
                ],
                keywords=[],
            ) if base_name.isidentifier() and not keyword.iskeyword(base_name):
                return name
            case _:
                return None
    return name


def _direct_replay_source_name(spec: ToolProvenanceSpec) -> str | None:
    """Return the source array name used by a direct script replay seed."""
    if spec.kind != "script" or spec.seed_code is None:
        return None
    try:
        module = ast.parse(spec.seed_code, mode="exec")
    except SyntaxError:
        return None
    if len(module.body) != 1:
        return None
    statement = module.body[0]
    if not (
        isinstance(statement, ast.Assign)
        and len(statement.targets) == 1
        and isinstance(statement.targets[0], ast.Name)
        and statement.targets[0].id == spec.active_name
    ):
        return None
    value = statement.value
    if isinstance(value, ast.Name):
        return value.id
    if (
        isinstance(value, ast.Call)
        and isinstance(value.func, ast.Attribute)
        and value.func.attr == "astype"
        and isinstance(value.func.value, ast.Name)
    ):
        return value.func.value.id
    return None


def replay_input_name(
    value: ToolProvenanceSpec | Mapping[str, typing.Any] | None,
) -> str | None:
    spec = to_replay_provenance_spec(value)
    if spec is None:
        return None
    direct_name = direct_replay_input_name(spec)
    if direct_name is not None:
        return direct_name
    return spec.active_name or "derived"


def _as_script_replay_spec(spec: ToolProvenanceSpec) -> ToolProvenanceSpec:
    """Return a generated-code replay spec for composition fallbacks."""
    if spec._recording is not None:
        return spec._script_with_recorded_input()
    if spec.kind == "script":
        return spec
    if spec.kind == "file":
        return ToolProvenanceSpec(
            kind="script",
            start_label=typing.cast("str", spec.start_label),
            seed_code=spec.seed_code,
            active_name=spec.active_name,
            file_load_source=spec.file_load_source,
            steps=spec.steps,
        )
    return spec.to_replay_spec()


def compose_full_provenance(
    parent: ToolProvenanceSpec | Mapping[str, typing.Any] | None,
    local: ToolProvenanceSpec | Mapping[str, typing.Any] | None,
    *,
    script_context_names: Sequence[str] = (),
) -> ToolProvenanceSpec | None:
    """Compose the calculation for a tool with the history of its input.

    ``parent`` represents the replay provenance for the current input data. ``local``
    represents the additional steps performed by the current node. File-backed parents
    remain structured when composed with live-source specs so runtime reloads can avoid
    executing generated Python.
    """
    parent_value = parse_tool_provenance_spec(parent)
    local_value = parse_tool_provenance_spec(local)

    if parent_value is None:
        return None if local_value is None else local_value.to_replay_spec()
    if local_value is None:
        return parent_value.to_replay_spec()

    parent_replay = parent_value.to_replay_spec()
    local_replay = local_value.to_replay_spec()
    if local_replay._recording is not None or local_replay.root_input is not None:
        return local_replay
    if local_replay.kind == "script" and local_replay.primary_input is not None:
        primary_index = next(
            index
            for index, script_input in enumerate(local_replay.script_inputs)
            if script_input.name == local_replay.primary_input
        )
        primary = local_replay.script_inputs[primary_index]
        inputs = list(local_replay.script_inputs)
        if history := parent_replay._recording:
            (key,) = history.roots
            inputs[primary_index] = primary.model_copy(
                update={
                    "provenance_spec": None,
                    "revision_id": key,
                    "resolved_revision_id": key
                    if primary.source_spec is None
                    else None,
                    "input_version": 2,
                    "fallback_role": "raw",
                }
            )
            return history.bind_inputs(local_replay.with_replay_inputs(inputs))

        history = parent_replay.recorded_inputs
        program = (
            parent_replay
            if history is None
            else parent_replay.model_copy(update={"recorded_inputs": None})
        )
        inputs[primary_index] = primary.model_copy(
            update={
                "provenance_spec": program.model_dump(mode="json"),
                "input_version": 2,
                "fallback_role": "raw",
            }
        )
        composed = local_replay.with_replay_inputs(inputs)
        return composed if history is None else history.bind_inputs(composed)

    with contextlib.suppress(TypeError):
        local_live = require_live_source_spec(local_value)
        if local_live is not None:
            if local_live.kind == "full_data" and not local_live.operations:
                return parent_replay
            if history := parent_replay._recording:
                return history.append(local_live.operations, "derived")
            prefix_steps: tuple[ReplayStep, ...] = ()
            if (
                parent_replay.kind == "script"
                and parent_replay.replay_primary_input is None
                and parent_replay.active_name not in {None, "derived"}
            ):
                prefix_steps = (
                    ReplayStep(
                        operation=_operation_instance(
                            "script_code",
                            label="Use current parent output as the active data",
                            code=f"derived = {parent_replay.active_name}",
                            visible=False,
                        )
                    ),
                )
            return parent_replay.model_copy(
                update={
                    "active_name": "derived",
                    "steps": (
                        *parent_replay.steps,
                        *prefix_steps,
                        *ReplayStep.from_source_spec(local_live),
                    ),
                }
            )

    parent_spec = _as_script_replay_spec(parent_replay)
    local_spec = _as_script_replay_spec(local_replay)

    normalized_context_names: list[str] = []
    for item in script_context_names:
        name = _validate_active_name(item)
        if name is None:
            raise ValueError("script context names must not be None")
        if name not in normalized_context_names:
            normalized_context_names.append(name)

    parent_legacy_indices = [
        step.legacy_context.index
        for step in parent_spec.steps
        if step.legacy_context is not None
    ]
    legacy_index_offset = max(parent_legacy_indices, default=-1) + 1
    local_steps = [
        (
            step
            if step.legacy_context is None
            else step.model_copy(
                update={
                    "legacy_context": step.legacy_context.model_copy(
                        update={
                            "index": step.legacy_context.index + legacy_index_offset
                        }
                    )
                }
            )
        )
        for step in local_spec.steps
    ]
    if local_spec.seed_code:
        seed_code: str | None = local_spec.seed_code
        if seed_code == _DEFAULT_REPLAY_SEED_CODE:
            parent_input = replay_input_name(parent_spec)
            if parent_input == "derived" or parent_spec.active_name == "derived":
                seed_code = None
            elif parent_input is not None:
                seed_code = f"derived = {parent_input}"
        if seed_code is not None:
            local_steps.insert(
                0,
                ReplayStep(
                    operation=_operation_instance(
                        "script_code",
                        label=typing.cast("str", local_spec.start_label),
                        code=seed_code,
                        visible=False,
                    )
                ),
            )
    elif (
        local_spec.active_name == "derived" and parent_spec.replay_primary_input is None
    ):
        # A recipe already supplies its active value through the primary input.
        # A source view may have no Python assignment to its display name.
        parent_input = replay_input_name(parent_spec)
        if (
            parent_input is not None
            and parent_input != "derived"
            and parent_spec.active_name not in {None, "derived"}
            and local_steps
        ):
            local_steps.insert(
                0,
                ReplayStep(
                    operation=_operation_instance(
                        "script_code",
                        label="Use current parent output as the active data",
                        code=f"derived = {parent_input}",
                        visible=False,
                    )
                ),
            )

    if normalized_context_names and local_value.kind == "script" and local_steps:
        first_step = local_steps[0]
        local_steps[0] = first_step.model_copy(
            update={
                "context_names": tuple(
                    dict.fromkeys(
                        (*normalized_context_names, *first_step.context_names)
                    )
                )
            }
        )

    composed = ToolProvenanceSpec(
        kind="script",
        start_label=typing.cast("str", parent_spec.start_label),
        seed_code=parent_spec.seed_code,
        active_name=local_spec.active_name or parent_spec.active_name,
        file_load_source=parent_spec.file_load_source or local_spec.file_load_source,
        script_inputs=(*parent_spec.script_inputs, *local_spec.script_inputs),
        primary_input=parent_spec.primary_input or local_spec.primary_input,
        root_input=parent_spec.root_input,
        recorded_inputs=local_spec.recorded_inputs,
        steps=(*parent_spec.steps, *local_steps),
    )
    if parent_spec.recorded_inputs is not None:
        return parent_spec.recorded_inputs.bind_inputs(composed)
    return composed


class _FailedStep(str):
    """A traceback note that can also appear in a short failure message."""


@contextlib.contextmanager
def operation_context(operation: ToolProvenanceOperation | str) -> Iterator[None]:
    """Keep the exception type and traceback for recovery and identify the step."""
    try:
        yield
    except Exception as exc:
        try:
            label = (
                operation
                if isinstance(operation, str)
                else operation.derivation_label()
            )
            # Keep long argument lists out of dialogs and Auto status messages.
            if len(label) > 60 and label.endswith(")"):
                label = label.partition("(")[0] or label
        except Exception:
            # Formatting a malformed step must not hide the calculation error.
            label = getattr(operation, "op", None)
        if label:
            exc.add_note(_FailedStep(f"{label} failed."))
        raise


def failure_message(exc: Exception, *, where: str | None = None) -> str:
    """Show the innermost failing step. Leave warnings and tracebacks in Details."""
    reason = str(exc) or type(exc).__name__
    for note in getattr(exc, "__notes__", ()):
        if isinstance(note, _FailedStep):
            return f"{note}\n{reason}"
    if where:
        return f"Failed while {where}.\n{reason}"
    return reason


def apply_live_operations(
    parent_data: xr.DataArray,
    operations: tuple[ToolProvenanceOperation, ...],
    *,
    sort_coords: bool,
    routine_source: RoutineSource | None,
    authorization: object | None,
) -> xr.DataArray:
    """Evaluate live unary operations on a resolved input."""
    from erlab._provenance._records import apply_operation

    data = parent_data.copy(deep=False)
    for step in operations:
        with operation_context(step):
            data = apply_operation(
                step,
                data,
                parent_data=parent_data,
                authorization=authorization,
                routine_source=routine_source,
            )
    if sort_coords:
        # Coordinate dictionary order is presentation state, not a replay step.
        # Normalize it once at the live selection boundary so it cannot split or
        # constrain the operation sequence shown in the reorder dialog.
        data = erlab.utils.array.sort_coord_order(data, parent_data.coords.keys())
    return data


def require_live_source_spec(
    value: ToolProvenanceSpec | Mapping[str, typing.Any] | None,
) -> ToolProvenanceSpec | None:
    spec = parse_tool_provenance_spec(value)
    if spec is None:
        return None
    if not spec.is_live_source:
        raise TypeError(
            "source_spec must be a live ToolProvenanceSpec. Use a non-script spec "
            "whose operations support `apply()`."
        )
    return spec


def full_data(
    *operations: ToolProvenanceOperation,
) -> ToolProvenanceSpec:
    """Build a spec that starts from the parent's full current data."""
    return ToolProvenanceSpec(kind="full_data").append_operations(*operations)


def public_data(
    *operations: ToolProvenanceOperation,
) -> ToolProvenanceSpec:
    """Build a spec that starts from the parent's restored public data."""
    return ToolProvenanceSpec(kind="public_data").append_operations(*operations)


def selection(
    *operations: ToolProvenanceOperation,
) -> ToolProvenanceSpec:
    """Build a spec that starts from the parent's public selection model."""
    return ToolProvenanceSpec(kind="selection").append_operations(*operations)


def script(
    *operations: ToolProvenanceOperation,
    start_label: str,
    seed_code: str | None = None,
    active_name: str | None = None,
    file_load_source: FileLoadSource | None = None,
    steps: Sequence[ReplayStep] = (),
    replay_stages: Sequence[ReplayStage] = (),
    script_inputs: Sequence[ScriptInput] = (),
    primary_input: str | None = None,
    root_input: ScriptInput | None = None,
) -> ToolProvenanceSpec:
    """Build durable provenance from code, structured steps, and named inputs."""
    if steps and replay_stages:
        raise ValueError("Use replay steps or legacy replay stages, not both")
    payload: dict[str, typing.Any] = {
        "kind": "script",
        "start_label": start_label,
        "seed_code": seed_code,
        "active_name": active_name,
        "file_load_source": file_load_source,
        "steps": tuple(steps),
        "script_inputs": tuple(script_inputs),
        "primary_input": primary_input,
        "root_input": root_input,
    }
    if replay_stages:
        # Constructor-level schema-v2 compatibility. Runtime authoring should pass
        # ReplayStep objects; remove this branch with ReplayStage support.
        payload["schema_version"] = 2
        payload["replay_stages"] = tuple(replay_stages)
        payload.pop("steps")
    return ToolProvenanceSpec.model_validate(payload).append_operations(*operations)


def recipe(
    *steps: ReplayStep,
    start_label: str,
    active_name: str,
    script_inputs: Sequence[ScriptInput],
    primary_input: str,
) -> ToolProvenanceSpec:
    """Build a code-free durable recipe with explicit named inputs.

    The serialized container remains the schema-v3 ``script`` kind for workspace
    compatibility. This constructor is the authoring boundary for concrete operations:
    it accepts only explicit replay steps and cannot store seed or operation code.
    """
    if not steps:
        raise ValueError("Concrete provenance recipes must define replay steps")
    if any(_operation_is(step.operation, "script_code") for step in steps):
        raise TypeError("Concrete provenance recipes cannot contain script operations")
    if any(
        step.context_names
        or step.input_policy is not None
        or step.legacy_context is not None
        for step in steps
    ):
        raise ValueError("Concrete provenance recipes require direct replay steps")
    return ToolProvenanceSpec(
        kind="script",
        start_label=start_label,
        active_name=active_name,
        steps=steps,
        script_inputs=tuple(script_inputs),
        primary_input=primary_input,
    )


def file_load(
    *,
    start_label: str,
    seed_code: str | None,
    file_load_source: FileLoadSource,
    active_name: str = "derived",
    steps: Sequence[ReplayStep] = (),
    replay_stages: Sequence[ReplayStage] = (),
) -> ToolProvenanceSpec:
    """Build structured file-backed provenance for runtime reload."""
    if steps and replay_stages:
        raise ValueError("Use replay steps or legacy replay stages, not both")
    payload: dict[str, typing.Any] = {
        "kind": "file",
        "start_label": start_label,
        "seed_code": seed_code,
        "active_name": active_name,
        "file_load_source": file_load_source,
        "steps": tuple(steps),
    }
    if replay_stages:
        # Constructor-level schema-v2 compatibility; see script() above.
        payload["schema_version"] = 2
        payload["replay_stages"] = tuple(replay_stages)
        payload.pop("steps")
    return ToolProvenanceSpec.model_validate(payload)
