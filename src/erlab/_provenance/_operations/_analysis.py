"""Filtering, reduction, and image-analysis provenance operations."""

from __future__ import annotations

import base64
import contextlib
import os
import typing
from collections.abc import Callable, Hashable, Iterator, Mapping, Sequence
from concurrent.futures import CancelledError
from dataclasses import dataclass
from numbers import Integral

import numpy as np
import pydantic
import xarray as xr

import erlab
from erlab._provenance._calls import (
    Arithmetic,
    ArrayMethodOperation,
    Call,
    CallOperation,
    InputRef,
    NegatedInput,
    Reduction,
    TupleOutputOperation,
)
from erlab._provenance._code import (
    _DATASET_MARKER,
    _FIT_DATASET_MARKER,
    _MAPPING_MARKER,
)
from erlab._provenance._model import (
    ConsoleCall,
    ConsoleOperationPattern,
    DerivationEntry,
    NullableProvenanceHashableTuple,
    ProvenanceFloatMapping,
    ProvenanceHashable,
    ProvenanceHashablePair,
    ProvenanceHashableTuple,
    ProvenanceInt,
    ProvenanceIntMapping,
    ProvenanceMapping,
    ScriptInputDataRole,
    ToolProvenanceOperation,
    _coerce_float_mapping_field,
    _console_mapping_values,
    _console_values_equal,
    _ensure_float_tuple,
    _format_derivation_value,
    decode_provenance_value,
    encode_provenance_value,
)
from erlab._provenance._operations._core import _FitOperation


class _ArrayOperator(CallOperation):
    """Order operands for Python operators and NumPy universal functions."""

    history_output_name: typing.ClassVar[str] = "derived"

    scalar: (
        pydantic.StrictBool | pydantic.StrictInt | pydantic.StrictFloat | complex | None
    ) = None
    scalar_dtype: str | None = None
    reflected: pydantic.StrictBool = False

    @classmethod
    def _with_scalar(
        cls, value: typing.Any, *, reflected: bool, **fields: typing.Any
    ) -> typing.Self | None:
        """Capture only scalars that round trip without a change in precision."""
        dtype = None
        if isinstance(value, np.generic):
            if value.dtype.kind not in "biufc":
                return None
            dtype = value.dtype.name
            value = value.item()
        if type(value) not in (bool, int, float, complex):
            return None
        return cls(scalar=value, scalar_dtype=dtype, reflected=reflected, **fields)

    def _is_unary(self) -> bool:
        raise NotImplementedError

    @pydantic.field_validator("scalar_dtype")
    @classmethod
    def _validate_dtype(cls, value: str | None) -> str | None:
        if value is None:
            return None
        try:
            dtype = np.dtype(value)
        except TypeError as exc:
            raise ValueError("Unknown scalar dtype") from exc
        if dtype.kind not in "biufc" or dtype.name != value:
            raise ValueError("Expected a numeric scalar dtype name")
        return value

    @pydantic.model_validator(mode="after")
    def _validate_operands(self) -> typing.Self:
        if self.scalar is None:
            if self.reflected or self.scalar_dtype is not None:
                raise ValueError(
                    "Only a scalar operand can have a dtype or be reflected"
                )
        elif self._is_unary():
            raise ValueError("This operator does not accept a scalar operand")
        self.invocation()  # Validate the operator and its arity on load.
        return self

    def input_slots(self) -> tuple[str, ...]:
        return () if self._is_unary() or self.scalar is not None else ("other",)

    def _operands(self) -> tuple[typing.Any, ...]:
        primary = InputRef("data")
        if self._is_unary():
            return (primary,)
        other = InputRef("other") if self.scalar is None else self.scalar
        if self.scalar_dtype is not None:
            other = np.dtype(self.scalar_dtype).type(other)
        return (other, primary) if self.reflected else (primary, other)

    def derivation_label(self) -> str:
        return self.invocation().expression({"data": "data", "other": "other"})


class ArithmeticOperation(_ArrayOperator):
    """Record a unary operator or a binary operator on arrays and numeric scalars."""

    op: typing.Literal["arithmetic"] = "arithmetic"
    symbol: str
    unary: pydantic.StrictBool = False

    @classmethod
    def from_scalar(
        cls, symbol: str, value: typing.Any, *, reflected: bool = False
    ) -> typing.Self | None:
        if symbol == "@":
            return None
        return cls._with_scalar(value, symbol=symbol, reflected=reflected)

    def _is_unary(self) -> bool:
        return self.unary

    def invocation(self) -> Arithmetic:
        if self.symbol == "@" and self.scalar is not None:
            raise ValueError("Matrix multiplication requires two arrays")
        return Arithmetic(self.symbol, *self._operands())


class ClipOperation(CallOperation):
    """Clip an array to scalar bounds."""

    history_output_name: typing.ClassVar[str] = "derived"

    op: typing.Literal["clip"] = "clip"
    console_patterns: typing.ClassVar[tuple[ConsoleOperationPattern, ...]] = (
        ConsoleOperationPattern(
            dataarray_method="clip",
            fields=("min", "max"),
            defaults={"min": None, "max": None, "keep_attrs": None},
        ),
    )
    min: pydantic.StrictInt | pydantic.StrictFloat | None = None
    max: pydantic.StrictInt | pydantic.StrictFloat | None = None
    keep_attrs: pydantic.StrictBool | None = None

    @pydantic.field_validator("min", "max", mode="before")
    @classmethod
    def _validate_bound(cls, value: typing.Any) -> typing.Any:
        if value is not None and type(value) not in (int, float):
            raise ValueError("Expected a Python numeric bound")
        return value

    def invocation(self) -> Call:
        kwargs = self.model_dump(
            include={"min", "max", "keep_attrs"}, exclude_none=True
        )
        return Call.method("clip", kwargs=kwargs)

    def derivation_label(self) -> str:
        return f"Clip({_format_derivation_value(self.invocation().kwargs)})"


_UFUNCS: dict[str, np.ufunc] = {
    func.__name__: func
    for func in (
        np.absolute,
        np.negative,
        np.positive,
        np.sign,
        np.square,
        np.sqrt,
        np.cbrt,
        np.reciprocal,
        np.exp,
        np.exp2,
        np.expm1,
        np.log,
        np.log2,
        np.log10,
        np.log1p,
        np.sin,
        np.cos,
        np.tan,
        np.arcsin,
        np.arccos,
        np.arctan,
        np.sinh,
        np.cosh,
        np.tanh,
        np.arcsinh,
        np.arccosh,
        np.arctanh,
        np.deg2rad,
        np.rad2deg,
        np.floor,
        np.ceil,
        np.rint,
        np.trunc,
        np.conjugate,
        np.isfinite,
        np.isinf,
        np.isnan,
        np.logical_not,
        np.invert,
        np.add,
        np.subtract,
        np.multiply,
        np.true_divide,
        np.floor_divide,
        np.power,
        np.remainder,
        np.equal,
        np.not_equal,
        np.less,
        np.greater,
        np.less_equal,
        np.greater_equal,
        np.bitwise_and,
        np.bitwise_or,
        np.bitwise_xor,
        np.logical_and,
        np.logical_or,
        np.logical_xor,
        np.maximum,
        np.minimum,
        np.fmax,
        np.fmin,
        np.hypot,
        np.arctan2,
    )
}


class UfuncOperation(_ArrayOperator):
    """Preserve NumPy's ufunc dispatch, including xarray attribute handling."""

    op: typing.Literal["ufunc"] = "ufunc"
    name: str

    @classmethod
    def from_ufunc(cls, ufunc: np.ufunc) -> typing.Self | None:
        if _UFUNCS.get(ufunc.__name__) is not ufunc:
            return None
        return cls(name=ufunc.__name__)

    @classmethod
    def from_scalar(
        cls, ufunc: np.ufunc, value: typing.Any, *, reflected: bool = False
    ) -> typing.Self | None:
        if _UFUNCS.get(ufunc.__name__) is not ufunc or ufunc.nin != 2:
            return None
        return cls._with_scalar(value, name=ufunc.__name__, reflected=reflected)

    @pydantic.field_validator("name")
    @classmethod
    def _validate_ufunc(cls, name: str) -> str:
        if name not in _UFUNCS:
            raise ValueError(f"Unsupported ufunc {name!r}")
        return name

    def _is_unary(self) -> bool:
        return _UFUNCS[self.name].nin == 1

    def invocation(self) -> Call:
        return Call.function(_UFUNCS[self.name], args=self._operands())


class ConcatOperation(CallOperation):
    """Concatenate the current array and ordered, separately bound input arrays."""

    op: typing.Literal["concat"] = "concat"
    dialog_input_role: typing.ClassVar[ScriptInputDataRole] = "source"
    history_output_name: typing.ClassVar[str] = "derived"
    live_applicable: typing.ClassVar[bool] = False
    input_count: int = pydantic.Field(strict=True, ge=2)
    dim: str = pydantic.Field(strict=True, min_length=1)
    coords: typing.Literal["minimal", "different", "all"] | None = None
    compat: (
        typing.Literal[
            "identical", "equals", "broadcast_equals", "no_conflicts", "override"
        ]
        | None
    ) = None
    join: (
        typing.Literal["outer", "inner", "left", "right", "exact", "override"] | None
    ) = None
    combine_attrs: (
        typing.Literal[
            "drop", "identical", "no_conflicts", "drop_conflicts", "override"
        ]
        | None
    ) = None

    @pydantic.model_validator(mode="after")
    def _validate_concat_options(self) -> typing.Self:
        if self.coords == "different" and self.compat == "override":
            raise ValueError("coords='different' cannot be used with compat='override'")
        return self

    @property
    def kwargs(self) -> dict[str, typing.Any]:
        return self.model_dump(
            include={"dim", "coords", "compat", "join", "combine_attrs"},
            exclude_none=True,
        )

    def input_slots(self) -> tuple[str, ...]:
        return tuple(f"other_{index}" for index in range(self.input_count - 1))

    def invocation(self) -> Call:
        slots = ("data", *self.input_slots())
        return Call.function(
            xr.concat, args=([InputRef(slot) for slot in slots],), kwargs=self.kwargs
        )

    def derivation_label(self) -> str:
        return f"Concatenate({_format_derivation_value(self.kwargs)})"


class DenoiseOperation(CallOperation):
    """Record the inputs for machine learning denoising."""

    history_output_name: typing.ClassVar[str] = "denoised"

    op: typing.Literal["denoise"] = "denoise"
    batch_available: typing.ClassVar[bool] = True
    console_patterns: typing.ClassVar[tuple[ConsoleOperationPattern, ...]] = (
        ConsoleOperationPattern(
            target="erlab.analysis.image.ml._denoise.denoise",
            fields=("resize",),
            defaults={
                "resize": (300, 300),
                "along": "alpha",
                "model_path": None,
                "tta": True,
                "restore_scale": True,
                "restore_size": True,
                "num_threads": 0,
                "provider": "auto",
            },
        ),
    )
    resize: int | tuple[int, int] = (300, 300)
    along: str = "alpha"
    model_path: str | None = None
    tta: pydantic.StrictBool = True
    restore_scale: pydantic.StrictBool = True
    restore_size: pydantic.StrictBool = True
    num_threads: typing.Annotated[pydantic.StrictInt, pydantic.Field(ge=0)] = 0
    provider: typing.Literal["auto", "cpu", "cuda", "coreml"] = "auto"

    @pydantic.field_validator("resize", mode="before")
    @classmethod
    def _validate_resize(cls, value: typing.Any) -> int | tuple[int, int]:
        from erlab.analysis.image.ml._denoise import _parse_shape

        shape = _parse_shape(value)
        return int(value) if isinstance(value, Integral) else shape

    @pydantic.field_validator("model_path", mode="before")
    @classmethod
    def _validate_model_path(cls, value: typing.Any) -> str | None:
        return None if value is None else os.fsdecode(value)

    @property
    def kwargs(self) -> dict[str, typing.Any]:
        kwargs: dict[str, typing.Any] = {
            "resize": self.resize,
            "along": self.along,
            "model_path": self.model_path,
            "tta": self.tta,
            "restore_scale": self.restore_scale,
            "restore_size": self.restore_size,
            "num_threads": self.num_threads,
        }
        if self.provider != "auto":
            kwargs["provider"] = self.provider
        return kwargs

    def validate_batch_input(self, data: xr.DataArray) -> None:
        from erlab.analysis.image.ml._denoise import _processing_grid

        _processing_grid(data, self.along, self.resize)

    def invocation(self) -> Call:
        return Call.function(
            erlab.analysis.image.ml.denoise,
            args=(InputRef("data"),),
            kwargs=self.kwargs,
        )

    def derivation_label(self) -> str:
        return f"Denoise({_format_derivation_value(self.kwargs)})"


class RotateOperation(CallOperation):
    op: typing.Literal["rotate"] = "rotate"
    history_output_name: typing.ClassVar[str] = "rotated"
    batch_available: typing.ClassVar[bool] = True
    console_patterns: typing.ClassVar[tuple[ConsoleOperationPattern, ...]] = (
        ConsoleOperationPattern(
            target="erlab.analysis.transform.rotate",
            fields=("angle", "axes", "center"),
            defaults={
                "axes": (0, 1),
                "center": (0.0, 0.0),
                "reshape": True,
                "order": 1,
            },
            ignored_defaults={"mode": "constant", "cval": np.nan, "prefilter": True},
        ),
    )
    angle: float
    axes: ProvenanceHashablePair
    center: tuple[float, float]
    reshape: bool = True
    order: int = 1

    @pydantic.field_validator("center", mode="before")
    @classmethod
    def _validate_center(cls, value: typing.Any) -> tuple[float, float]:
        return typing.cast(
            "tuple[float, float]",
            _ensure_float_tuple(
                typing.cast("Sequence[typing.Any]", value), expected_len=2
            ),
        )

    @property
    def kwargs(self) -> dict[str, typing.Any]:
        return {
            "angle": self.angle,
            "axes": self.axes,
            "center": self.center,
            "reshape": self.reshape,
            "order": self.order,
        }

    def invocation(self) -> Call:
        return Call.function(
            erlab.analysis.transform.rotate,
            args=(InputRef("data"),),
            kwargs=self.kwargs,
        )

    def derivation_label(self) -> str:
        return f"Rotate({_format_derivation_value(self.kwargs)})"


ShiftMode = typing.Literal[
    "reflect",
    "grid-mirror",
    "constant",
    "grid-constant",
    "nearest",
    "mirror",
    "grid-wrap",
    "wrap",
]
SHIFT_MODES: tuple[ShiftMode, ...] = (
    "reflect",
    "grid-mirror",
    "constant",
    "grid-constant",
    "nearest",
    "mirror",
    "grid-wrap",
    "wrap",
)


class _BaseShiftOperation(CallOperation):
    """Common interpolation options for scalar and bound-input shifts."""

    batch_available: typing.ClassVar[bool] = False
    negate: bool = False
    along: ProvenanceHashable
    shift_coords: bool = False
    keep_dim_order: bool = True
    assume_sorted: bool = False
    order: int = pydantic.Field(default=1, ge=0, le=5)
    mode: ShiftMode = "constant"
    cval: float = np.nan
    prefilter: bool = False

    @pydantic.field_validator("cval", mode="before")
    @classmethod
    def _restore_nan_fill_value(cls, value: typing.Any) -> typing.Any:
        # Older tool-state JSON encoded the default NaN fill value as null.
        return np.nan if value is None else value

    @property
    def kwargs(self) -> dict[str, typing.Any]:
        return {
            "along": self.along,
            "shift_coords": self.shift_coords,
            "keep_dim_order": self.keep_dim_order,
            "assume_sorted": self.assume_sorted,
            "order": self.order,
            "mode": self.mode,
            "cval": self.cval,
            "prefilter": self.prefilter,
        }

    def _shift_call(self, shift: float | InputRef | NegatedInput) -> Call:
        kwargs: dict[str, typing.Any] = {"along": self.along}
        defaults = {
            "shift_coords": False,
            "keep_dim_order": True,
            "assume_sorted": False,
            "order": 1,
            "mode": "constant",
            "prefilter": False,
        }
        for name, default in defaults.items():
            value = getattr(self, name)
            if value != default:
                kwargs[name] = value
        # The public shift uses NaN for constant mode. SciPy uses zero
        # for grid-constant mode when no fill value is supplied.
        if (self.mode == "constant" and not np.isnan(self.cval)) or (
            self.mode == "grid-constant" and self.cval != 0.0
        ):
            kwargs["cval"] = self.cval
        return Call.function(
            erlab.analysis.transform.shift,
            args=(InputRef("data"), shift),
            kwargs=kwargs,
        )


class ShiftOperation(_BaseShiftOperation):
    """Shift data by one recorded scalar value along one dimension."""

    history_output_name: typing.ClassVar[str] = "shifted"

    op: typing.Literal["shift"] = "shift"
    shift: float

    @property
    def effective_shift(self) -> float:
        return -self.shift if self.negate else self.shift

    def invocation(self) -> Call:
        return self._shift_call(self.effective_shift)

    def derivation_label(self) -> str:
        label_kwargs = {
            "shift": self.shift,
            "negate": self.negate,
            **self.kwargs,
        }
        return f"Shift({_format_derivation_value(label_kwargs)})"


class ShiftFromInputOperation(_BaseShiftOperation):
    """Shift data by a separately recorded provenance input."""

    op: typing.Literal["shift_from_input"] = "shift_from_input"
    dialog_input_role: typing.ClassVar[ScriptInputDataRole] = "source"
    history_output_name: typing.ClassVar[str] = "shifted"
    live_applicable: typing.ClassVar[bool] = False

    def input_slots(self) -> tuple[str, ...]:
        return ("shift",)

    def invocation(self) -> Call:
        shift = NegatedInput("shift") if self.negate else InputRef("shift")
        return self._shift_call(shift)

    def derivation_label(self) -> str:
        label_kwargs = {"shift": "input", "negate": self.negate, **self.kwargs}
        return f"Shift({_format_derivation_value(label_kwargs)})"


class QSelAggregationOperation(CallOperation):
    op: typing.Literal["qsel_aggregate"] = "qsel_aggregate"
    history_output_name: typing.ClassVar[str] = "aggregated"
    batch_available: typing.ClassVar[bool] = True
    dims: ProvenanceHashableTuple
    func: typing.Literal["mean", "min", "max", "sum"] = "mean"

    @classmethod
    def from_console_call(cls, call: ConsoleCall) -> ToolProvenanceOperation | None:
        if (
            call.has_extra_tracked_inputs
            or call.dataarray_method is not None
            or len(call.accessor_path) != 2
            or call.accessor_path[0] != "qsel"
            or len(call.args) > 1
        ):
            return None
        func = call.accessor_path[1]
        if func == "average":
            func = "mean"
        if func not in {"mean", "min", "max", "sum"}:
            return None
        kwargs = dict(call.kwargs)
        if call.args:
            if "dim" in kwargs:
                return None
            dim = call.args[0]
        else:
            dim = kwargs.pop("dim", None)
        if kwargs or dim is None:
            return None
        dims = (dim,) if isinstance(dim, str) or not isinstance(dim, Sequence) else dim
        func = typing.cast("typing.Literal['mean', 'min', 'max', 'sum']", func)
        with contextlib.suppress(TypeError, ValueError, pydantic.ValidationError):
            return cls(
                dims=typing.cast("tuple[Hashable, ...]", dims),
                func=func,
            )
        return None

    def invocation(self) -> Call:
        # A tuple-valued dimension must stay inside the sequence of dimensions.
        dim = (
            self.dims[0]
            if len(self.dims) == 1 and isinstance(self.dims[0], str)
            else self.dims
        )
        return Call.method(f"qsel.{self.func}", args=(dim,))

    def derivation_label(self) -> str:
        label_kwargs = {"dims": self.dims, "func": self.func}
        return f"Aggregate({_format_derivation_value(label_kwargs)})"


class InterpolationOperation(CallOperation):
    op: typing.Literal["interpolate"] = "interpolate"
    history_output_name: typing.ClassVar[str] = "interpolated"
    batch_available: typing.ClassVar[bool] = True
    console_patterns: typing.ClassVar[tuple[ConsoleOperationPattern, ...]] = (
        ConsoleOperationPattern(
            target="erlab.analysis.interpolate.interp",
            fields=("coords",),
            defaults={"method": "linear"},
        ),
    )
    coords: ProvenanceMapping
    method: typing.Literal["linear", "nearest"] = "linear"

    @pydantic.model_validator(mode="before")
    @classmethod
    def _migrate_single_coordinate(cls, value: typing.Any) -> typing.Any:
        if not isinstance(value, Mapping) or not {"dim", "values"}.intersection(value):
            return value
        if "coords" in value:
            raise ValueError("Specify coords or dim and values, not both.")
        if "dim" not in value or "values" not in value:
            raise ValueError("Both dim and values are required.")
        migrated = dict(value)
        dim = cls._coerce_hashable_field(migrated.pop("dim"))
        migrated["coords"] = {dim: migrated.pop("values")}
        return migrated

    @classmethod
    def from_console_call(cls, call: ConsoleCall) -> ToolProvenanceOperation | None:
        if call.dataarray_method != "interp":
            return super().from_console_call(call)
        if call.has_extra_tracked_inputs or call.accessor_path:
            return None
        kwargs = dict(call.kwargs)
        method = kwargs.pop("method", "linear")
        if method not in {"linear", "nearest"}:
            return None
        for key, default in {"assume_sorted": False, "kwargs": None}.items():
            if key not in kwargs:
                continue
            if not _console_values_equal(kwargs[key], default):
                return None
            kwargs.pop(key)
        coords = _console_mapping_values(call.args, kwargs, mapping_kwargs=("coords",))
        if coords is None:
            return None
        with contextlib.suppress(TypeError, ValueError, pydantic.ValidationError):
            return cls(coords=coords, method=method)
        return None

    @pydantic.field_validator("coords", mode="before")
    @classmethod
    def _preserve_sequence_precision(cls, value: typing.Any) -> typing.Any:
        # Preserve NumPy scalar types before ProvenanceMapping unwraps them.
        if not isinstance(value, Mapping) or _MAPPING_MARKER in value:
            return value
        return {
            dim: np.asarray(coord) if isinstance(coord, (list, tuple)) else coord
            for dim, coord in value.items()
        }

    @staticmethod
    def _decode_indexer(value: typing.Any) -> np.ndarray | xr.DataArray:
        indexer = decode_provenance_value(value)
        return indexer if isinstance(indexer, xr.DataArray) else np.asarray(indexer)

    @pydantic.field_validator("coords")
    @classmethod
    def _validate_coords(
        cls, value: dict[Hashable, typing.Any]
    ) -> dict[Hashable, typing.Any]:
        if not value:
            raise ValueError("Interpolation requires at least one coordinate.")
        result: dict[Hashable, typing.Any] = {}
        for dim, coord in value.items():
            indexer = cls._decode_indexer(coord)
            values = np.asarray(indexer)
            erlab.analysis.interpolate._validate_interpolation_coordinate(
                values, dim, "target"
            )
            result[dim] = (
                values.tolist()
                if not isinstance(indexer, xr.DataArray)
                and values.dtype in (np.float64, np.int64)
                else encode_provenance_value(indexer)
            )
        return result

    @property
    def decoded_coords(self) -> dict[Hashable, np.ndarray | xr.DataArray]:
        return {dim: self._decode_indexer(value) for dim, value in self.coords.items()}

    @property
    def dim(self) -> Hashable:
        if len(self.coords) != 1:
            raise ValueError("This interpolation has more than one coordinate.")
        return next(iter(self.coords))

    @property
    def values(self) -> typing.Any:
        return self.coords[self.dim]

    @property
    def decoded_values(self) -> np.ndarray:
        return np.asarray(self._decode_indexer(self.values))

    def validate_batch_input(self, data: xr.DataArray) -> None:
        erlab.analysis.interpolate._validate_interpolation_source(data, self.coords)

    def invocation(self) -> Call:
        return Call.function(
            erlab.analysis.interpolate.interp,
            args=(InputRef("data"), self.decoded_coords),
            kwargs={"method": self.method},
        )

    def derivation_label(self) -> str:
        label_kwargs = {
            "coords": self.decoded_coords,
            "method": self.method,
        }
        return f"Interpolate({_format_derivation_value(label_kwargs)})"


class InterpolationFromInputOperation(CallOperation):
    op: typing.Literal["interpolate_from_input"] = "interpolate_from_input"
    history_output_name: typing.ClassVar[str] = "interpolated"
    live_applicable: typing.ClassVar[bool] = False
    dimensions: NullableProvenanceHashableTuple = None
    method: typing.Literal["linear", "nearest"] = "linear"

    @pydantic.field_validator("dimensions")
    @classmethod
    def _validate_dimensions(
        cls, value: tuple[Hashable, ...] | None
    ) -> tuple[Hashable, ...] | None:
        if value is not None and (not value or len(set(value)) != len(value)):
            raise ValueError("Select one or more distinct dimensions.")
        return value

    def input_slots(self) -> tuple[str, ...]:
        return ("target",)

    def target_dimensions(
        self, data: xr.DataArray, target: xr.DataArray
    ) -> tuple[Hashable, ...]:
        return erlab.analysis.interpolate._target_dimensions(
            data, target, self.dimensions
        )

    def validate_inputs(self, data: xr.DataArray, target: xr.DataArray) -> None:
        erlab.analysis.interpolate._validate_interp_like(
            data, target, self.target_dimensions(data, target)
        )

    def invocation(self) -> Call:
        return Call.function(
            erlab.analysis.interpolate.interp_like,
            args=(InputRef("data"), InputRef("target")),
            kwargs={"dimensions": self.dimensions, "method": self.method},
        )

    def derivation_label(self) -> str:
        label_kwargs = {"dimensions": self.dimensions, "method": self.method}
        return f"Interpolate Like({_format_derivation_value(label_kwargs)})"


class UniformInterpolationOperation(CallOperation):
    """Interpolate dimensions over their current coordinate bounds."""

    history_output_name: typing.ClassVar[str] = "interpolated"

    op: typing.Literal["uniform_interpolation"] = "uniform_interpolation"
    replay_intermediate_name: typing.ClassVar[str] = "processed_data"
    batch_available: typing.ClassVar[bool] = True
    console_patterns: typing.ClassVar[tuple[ConsoleOperationPattern, ...]] = (
        ConsoleOperationPattern(
            target="erlab.analysis.interpolate.interp_uniform",
            fields=("sizes",),
            defaults={"method": "linear"},
        ),
    )
    sizes: ProvenanceIntMapping = pydantic.Field(default_factory=dict)
    method: typing.Literal["linear", "nearest"] = "linear"

    @pydantic.model_validator(mode="after")
    def _validate_sizes(self) -> typing.Self:
        if not self.sizes:
            raise ValueError("uniform interpolation requires at least one dimension")
        if any(size < 1 for size in self.sizes.values()):
            raise ValueError("uniform interpolation sizes must be positive integers")
        return self

    def validate_batch_input(self, data: xr.DataArray) -> None:
        erlab.analysis.interpolate._validate_interpolation_source(data, self.sizes)

    def invocation(self) -> Call:
        return Call.function(
            erlab.analysis.interpolate.interp_uniform,
            args=(InputRef("data"), self.sizes),
            kwargs={"method": self.method},
        )

    def derivation_label(self) -> str:
        label_kwargs = {
            "sizes": self.sizes,
            "method": self.method,
        }
        return f"Interpolate Uniform Grid({_format_derivation_value(label_kwargs)})"


class LeadingEdgeOperation(CallOperation):
    op: typing.Literal["leading_edge"] = "leading_edge"
    history_output_name: typing.ClassVar[str] = "leading_edge"
    batch_available: typing.ClassVar[bool] = True
    console_patterns: typing.ClassVar[tuple[ConsoleOperationPattern, ...]] = (
        ConsoleOperationPattern(
            target="erlab.analysis.interpolate.leading_edge",
            fields=("fraction", "dim", "direction"),
            defaults={
                "fraction": 0.5,
                "dim": "eV",
                "direction": "positive",
            },
        ),
    )
    fraction: float = pydantic.Field(default=0.5, gt=0.0, le=1.0)
    dim: ProvenanceHashable = "eV"
    direction: typing.Literal["positive", "negative"] = "positive"

    @property
    def kwargs(self) -> dict[str, typing.Any]:
        return {
            "fraction": self.fraction,
            "dim": self.dim,
            "direction": self.direction,
        }

    def invocation(self) -> Call:
        return Call.function(
            erlab.analysis.interpolate.leading_edge,
            args=(InputRef("data"),),
            kwargs=self.kwargs,
        )

    def derivation_label(self) -> str:
        return f"Leading Edge({_format_derivation_value(self.kwargs)})"


class DivideByCoordOperation(CallOperation):
    op: typing.Literal["divide_by_coord"] = "divide_by_coord"
    history_output_name: typing.ClassVar[str] = "divided"
    batch_available: typing.ClassVar[bool] = True
    console_patterns: typing.ClassVar[tuple[ConsoleOperationPattern, ...]] = (
        ConsoleOperationPattern(
            target="erlab.analysis.transform.divide_by_coord",
            fields=("coord_name",),
        ),
    )
    coord_name: ProvenanceHashable

    def invocation(self) -> Call:
        return Call.function(
            erlab.analysis.transform.divide_by_coord,
            args=(InputRef("data"), self.coord_name),
        )

    def derivation_label(self) -> str:
        label_kwargs = {"coord_name": self.coord_name}
        return f"Divide by Coordinate({_format_derivation_value(label_kwargs)})"


class GaussianFilterOperation(CallOperation):
    op: typing.Literal["gaussian_filter"] = "gaussian_filter"
    history_output_name: typing.ClassVar[str] = "derived"
    batch_available: typing.ClassVar[bool] = True
    console_patterns: typing.ClassVar[tuple[ConsoleOperationPattern, ...]] = (
        ConsoleOperationPattern(
            target="erlab.analysis.image.gaussian_filter",
            fields=("sigma",),
            ignored_defaults={
                "order": 0,
                "mode": "nearest",
                "cval": 0.0,
                "truncate": 4.0,
                "radius": None,
            },
        ),
    )
    sigma: ProvenanceFloatMapping = pydantic.Field(default_factory=dict)

    def invocation(self) -> Call:
        return Call.function(
            erlab.analysis.image.gaussian_filter,
            args=(InputRef("data"),),
            kwargs={"sigma": self.sigma},
        )

    def derivation_label(self) -> str:
        label_kwargs = {"sigma": self.sigma}
        return f"Gaussian Filter({_format_derivation_value(label_kwargs)})"


class BoxcarFilterOperation(CallOperation):
    """Apply a coordinate-preserving boxcar filter along selected dimensions."""

    op: typing.Literal["boxcar_filter"] = "boxcar_filter"
    history_output_name: typing.ClassVar[str] = "derived"
    batch_available: typing.ClassVar[bool] = True
    console_patterns: typing.ClassVar[tuple[ConsoleOperationPattern, ...]] = (
        ConsoleOperationPattern(
            target="erlab.analysis.image.boxcar_filter",
            fields=("size", "mode", "cval"),
            defaults={"mode": "nearest", "cval": 0.0},
        ),
    )
    size: ProvenanceIntMapping = pydantic.Field(default_factory=dict)
    mode: typing.Literal["reflect", "constant", "nearest", "mirror", "wrap"] = "nearest"
    cval: float = 0.0

    @pydantic.model_validator(mode="after")
    def _validate_boxcar_filter(self) -> typing.Self:
        if not self.size:
            raise ValueError("boxcar filter requires at least one dimension")
        if any(value <= 0 for value in self.size.values()):
            raise ValueError("boxcar filter sizes must be positive integers")
        if not np.isfinite(self.cval):
            raise ValueError("boxcar filter cval must be finite")
        return self

    @property
    def kwargs(self) -> dict[str, typing.Any]:
        return {"size": self.size, "mode": self.mode, "cval": self.cval}

    def invocation(self) -> Call:
        return Call.function(
            erlab.analysis.image.boxcar_filter,
            args=(InputRef("data"),),
            kwargs=self.kwargs,
        )

    def derivation_label(self) -> str:
        return f"Boxcar Filter({_format_derivation_value(self.kwargs)})"


class FillNaOperation(ArrayMethodOperation):
    """Replace missing values with a scalar through the public xarray API."""

    history_output_name: typing.ClassVar[str] = "derived"

    op: typing.Literal["fillna"] = "fillna"
    method: typing.ClassVar[str] = "fillna"
    console_patterns: typing.ClassVar[tuple[ConsoleOperationPattern, ...]] = (
        ConsoleOperationPattern(dataarray_method="fillna", fields=("value",)),
    )
    value: pydantic.StrictInt | pydantic.StrictFloat = 0.0

    @pydantic.field_validator("value")
    @classmethod
    def _validate_fill_value(cls, value: float) -> int | float:
        if not np.isfinite(value):
            raise ValueError("fill value must be finite")
        return value

    def arguments(self) -> tuple[float]:
        return (self.value,)

    def derivation_label(self) -> str:
        return f"Fill missing values with {_format_derivation_value(self.value)}"


_IMAGE_DERIVATIVE_KWARGS: dict[str, frozenset[str]] = {
    "diffn": frozenset(("coord", "order")),
    "scaled_laplace": frozenset(("factor",)),
    "curvature1d": frozenset(("along", "a0")),
    "curvature": frozenset(("a0", "factor")),
    "minimum_gradient": frozenset(),
}


class ImageDerivativeOperation(CallOperation):
    """Apply one of the public image-derivative functions."""

    history_output_name: typing.ClassVar[str] = "result"

    op: typing.Literal["image_derivative"] = "image_derivative"
    batch_available: typing.ClassVar[bool] = True
    method: typing.Literal[
        "diffn",
        "scaled_laplace",
        "curvature1d",
        "curvature",
        "minimum_gradient",
    ]
    kwargs: ProvenanceMapping = pydantic.Field(default_factory=dict)

    def preview_setup(
        self, data: xr.DataArray, steps: tuple[ToolProvenanceOperation, ...]
    ) -> tuple[ToolProvenanceOperation, ...]:
        # The derivative tool fills missing values only when present.
        if steps and isinstance(steps[0], FillNaOperation):
            steps = steps[1:]
        if bool(data.isnull().any()):
            return (FillNaOperation(value=0.0), *steps)
        return steps

    @pydantic.model_validator(mode="after")
    def _validate_derivative(self) -> typing.Self:
        if any(not isinstance(key, str) for key in self.kwargs):
            raise ValueError("image derivative keyword names must be strings")
        expected = _IMAGE_DERIVATIVE_KWARGS[self.method]
        actual = frozenset(typing.cast("dict[str, typing.Any]", self.kwargs))
        if actual != expected:
            raise ValueError(
                f"{self.method} requires keyword arguments {sorted(expected)!r}"
            )

        kwargs = typing.cast("dict[str, typing.Any]", dict(self.kwargs))
        dimension_key = "coord" if self.method == "diffn" else "along"
        if dimension_key in kwargs and not isinstance(kwargs[dimension_key], Hashable):
            raise ValueError(f"{dimension_key} must be hashable")
        if self.method == "diffn":
            order = kwargs["order"]
            if isinstance(order, bool) or not isinstance(order, int) or order <= 0:
                raise ValueError("diffn order must be a positive integer")
        for name in expected & {"a0", "factor"}:
            value = kwargs[name]
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise TypeError(f"{name} must be a real number")
            if not np.isfinite(value):
                raise ValueError(f"{name} must be finite")
        if "a0" in kwargs and kwargs["a0"] <= 0:
            raise ValueError("a0 must be positive")
        return self

    def validate_batch_input(self, data: xr.DataArray) -> None:
        dims: tuple[Hashable, ...]
        if self.method in {"diffn", "curvature1d"}:
            axis = self.kwargs["coord" if self.method == "diffn" else "along"]
            if axis not in data.dims:
                raise ValueError(f"Derivative dimension {axis!r} is not available.")
            dims = (axis,)
            order = self.kwargs.get("order", 2)
            # findiff uses order + 2 points for a one-sided difference at each
            # of the first (order + 1) // 2 samples.
            minimum = order + 1 + (order + 1) // 2
        else:
            if data.ndim < 2 or (self.method != "curvature" and data.ndim != 2):
                raise ValueError(f"{self.method} requires a two-dimensional image.")
            dims = data.dims[:2]
            minimum = 2 if self.method == "minimum_gradient" else 4
            if not erlab.utils.array.is_dims_uniform(data):
                raise ValueError(
                    f"{self.method} requires uniformly spaced coordinates."
                )
        for dim in dims:
            if data.sizes[dim] < minimum:
                raise ValueError(
                    f"{self.method} needs at least {minimum} points along {dim!r}."
                )
            values = np.asarray(data[dim].values)
            if (
                values.dtype.kind not in "iuf"
                or not np.isfinite(values).all()
                or np.unique(values).size != values.size
            ):
                raise ValueError(
                    f"Coordinate {dim!r} must have distinct, finite real values."
                )

    def invocation(self) -> Call:
        return Call.function(
            getattr(erlab.analysis.image, self.method),
            args=(InputRef("data"),),
            kwargs=typing.cast("dict[str, typing.Any]", self.kwargs),
        )

    def derivation_label(self) -> str:
        return (
            f"Image Derivative({self.method}, {_format_derivation_value(self.kwargs)})"
        )

    def preferred_replay_output_name(self) -> str:
        return self.history_output_name

    def preferred_replay_input_name(self) -> str:
        return "processed_data"


class RemoveMeshOperation(TupleOutputOperation):
    """Remove a mesh pattern and select one of the two DataArray outputs."""

    op: typing.Literal["remove_mesh"] = "remove_mesh"
    secondary_id: typing.ClassVar[str] = "meshtool.mesh_output"
    batch_available: typing.ClassVar[bool] = True
    first_order_peaks: tuple[tuple[int, int], tuple[int, int], tuple[int, int]]
    order: int = pydantic.Field(default=3, ge=0)
    n_pad: int = pydantic.Field(default=90, ge=0)
    roi_hw: int = pydantic.Field(default=25, ge=0)
    k: float = 0.5
    feather: float = pydantic.Field(default=3.0, ge=0.0)
    undo_edge_correction: bool = False
    method: typing.Literal["constant", "gaussian", "circular"] = "constant"
    output: typing.Literal["corrected", "mesh"] = "corrected"

    @pydantic.field_validator("order", "n_pad", "roi_hw", mode="before")
    @classmethod
    def _validate_integer_parameter(cls, value: typing.Any) -> int:
        if isinstance(value, bool) or not isinstance(value, Integral):
            raise TypeError("mesh integer parameters must be integers")
        return int(value)

    @pydantic.field_validator("first_order_peaks", mode="before")
    @classmethod
    def _validate_peak_shape(
        cls, value: typing.Any
    ) -> tuple[tuple[int, int], tuple[int, int], tuple[int, int]]:
        if isinstance(value, str | bytes):
            raise TypeError("first_order_peaks must contain three coordinate pairs")
        try:
            points = tuple(value)
        except TypeError as exc:
            raise TypeError(
                "first_order_peaks must contain three coordinate pairs"
            ) from exc
        if len(points) != 3:
            raise ValueError("first_order_peaks must contain exactly three points")
        normalized: list[tuple[int, int]] = []
        for point in points:
            if isinstance(point, str | bytes):
                raise TypeError("each first-order peak must be a coordinate pair")
            try:
                coordinates = tuple(point)
            except TypeError as exc:
                raise TypeError(
                    "each first-order peak must be a coordinate pair"
                ) from exc
            if len(coordinates) != 2:
                raise ValueError("each first-order peak must contain two coordinates")
            if any(
                isinstance(coordinate, bool) or not isinstance(coordinate, Integral)
                for coordinate in coordinates
            ):
                raise TypeError("first-order peak coordinates must be integers")
            normalized.append(
                typing.cast("tuple[int, int]", tuple(map(int, coordinates)))
            )
        return typing.cast(
            "tuple[tuple[int, int], tuple[int, int], tuple[int, int]]",
            tuple(normalized),
        )

    @pydantic.model_validator(mode="after")
    def _validate_remove_mesh(self) -> typing.Self:
        if any(
            coordinate < 0 for point in self.first_order_peaks for coordinate in point
        ):
            raise ValueError("first-order peak coordinates must be nonnegative")
        if not np.isfinite(self.k):
            raise ValueError("mesh threshold k must be finite")
        if not np.isfinite(self.feather):
            raise ValueError("mesh feather must be finite")
        return self

    @property
    def kwargs(self) -> dict[str, typing.Any]:
        return {
            "first_order_peaks": self.first_order_peaks,
            "order": self.order,
            "n_pad": self.n_pad,
            "roi_hw": self.roi_hw,
            "k": self.k,
            "feather": self.feather,
            "undo_edge_correction": self.undo_edge_correction,
            "method": self.method,
        }

    outputs: typing.ClassVar[tuple[str, ...]] = ("corrected", "mesh")

    @property
    def selected_output(self) -> str:
        return self.output

    def validate_batch_input(self, data: xr.DataArray) -> None:
        if "alpha" not in data.dims or "eV" not in data.dims:
            raise ValueError("Mesh removal requires 'alpha' and 'eV' dimensions.")
        erlab.analysis.mesh._validate_first_order_peaks(
            self.first_order_peaks, (data.sizes["alpha"], data.sizes["eV"])
        )

    def invocation(self, *, full_output: bool = False) -> Call:
        kwargs = self.kwargs
        if full_output:
            kwargs["full_output"] = True
        return Call.function(
            erlab.analysis.mesh.remove_mesh,
            args=(InputRef("data"),),
            kwargs=kwargs,
        )

    def derivation_label(self) -> str:
        action = "Remove Mesh" if self.output == "corrected" else "Extract Mesh"
        return f"{action}({_format_derivation_value(self.kwargs)})"

    def preferred_replay_output_name(self) -> str:
        return self.output

    def _recorded_output_name(self) -> str:
        return self.preferred_replay_output_name()

    def preferred_replay_input_name(self) -> str:
        return "mesh_data"


class NormalizeOperation(CallOperation):
    op: typing.Literal["normalize"] = "normalize"
    history_output_name: typing.ClassVar[str] = "derived"
    batch_available: typing.ClassVar[bool] = True
    console_patterns: typing.ClassVar[tuple[ConsoleOperationPattern, ...]] = (
        ConsoleOperationPattern(
            target="erlab.analysis.transform.normalize",
            fields=("dims",),
            defaults={"mode": "area", "denominator_rtol": 1e-12},
        ),
    )
    dims: ProvenanceHashableTuple = ()
    mode: typing.Literal["area", "minmax", "min", "min_area"] = "area"
    denominator_rtol: float = 1e-12

    def invocation(self) -> Call:
        return Call.function(
            erlab.analysis.transform.normalize,
            args=(InputRef("data"), self.dims),
            kwargs={"mode": self.mode, "denominator_rtol": self.denominator_rtol},
        )

    def derivation_label(self) -> str:
        label_kwargs = {
            "dims": self.dims,
            "mode": self.mode,
            "denominator_rtol": self.denominator_rtol,
        }
        return f"Normalize({_format_derivation_value(label_kwargs)})"


class CoarsenOperation(CallOperation):
    op: typing.Literal["coarsen"] = "coarsen"
    history_output_name: typing.ClassVar[str] = "coarsened"
    batch_available: typing.ClassVar[bool] = True
    dim: ProvenanceIntMapping = pydantic.Field(default_factory=dict)
    boundary: str
    side: str
    coord_func: str
    reducer: str

    reducers: typing.ClassVar[tuple[str, ...]] = (
        "all",
        "any",
        "count",
        "max",
        "mean",
        "median",
        "min",
        "prod",
        "std",
        "sum",
        "var",
    )

    @pydantic.field_validator("reducer")
    @classmethod
    def _validate_reducer(cls, value: str) -> str:
        if value not in cls.reducers:
            raise ValueError(f"Unsupported coarsen reducer {value!r}")
        return value

    @classmethod
    def from_console_call(cls, call: ConsoleCall) -> ToolProvenanceOperation | None:
        if (
            call.has_extra_tracked_inputs
            or call.dataarray_method != "coarsen"
            or call.accessor_path
            or len(call.args) > 1
        ):
            return None
        kwargs = dict(call.kwargs)
        reducer = kwargs.pop("_reducer", None)
        if not isinstance(reducer, str):
            return None
        dim: dict[typing.Any, typing.Any] = {}
        if call.args:
            if not isinstance(call.args[0], Mapping):
                return None
            dim.update(call.args[0])
        dim.update(kwargs.pop("dim", {}) or {})
        dim.update(
            {
                key: kwargs.pop(key)
                for key in list(kwargs)
                if key not in {"boundary", "side", "coord_func"}
            }
        )
        values = {
            "dim": dim,
            "boundary": kwargs.pop("boundary", "exact"),
            "side": kwargs.pop("side", "left"),
            "coord_func": kwargs.pop("coord_func", "mean"),
            "reducer": reducer,
        }
        if kwargs:
            return None
        with contextlib.suppress(TypeError, ValueError, pydantic.ValidationError):
            return cls(**values)
        return None

    @property
    def coarsen_kwargs(self) -> dict[str, typing.Any]:
        return {
            "dim": self.dim,
            "boundary": self.boundary,
            "side": self.side,
            "coord_func": self.coord_func,
        }

    def invocation(self) -> Reduction:
        # A dimension can itself be named "boundary", "side" or "coord_func".
        return Reduction(
            Call.method("coarsen", kwargs=self.coarsen_kwargs), self.reducer
        )

    def derivation_label(self) -> str:
        label_kwargs = {"coarsen_kwargs": self.coarsen_kwargs, "reducer": self.reducer}
        return f"Coarsen({_format_derivation_value(label_kwargs)})"


class ReductionOperation(CallOperation):
    """Reduce a DataArray along named dimensions using xarray's defaults or options."""

    history_output_name: typing.ClassVar[str] = "derived"

    op: typing.Literal["reduction"] = "reduction"
    method: str
    dim: pydantic.StrictStr | tuple[pydantic.StrictStr, ...] | None = None
    skipna: pydantic.StrictBool | None = None
    keep_attrs: pydantic.StrictBool | None = None
    keepdims: pydantic.StrictBool | None = None
    ddof: pydantic.StrictInt | None = None
    min_count: pydantic.StrictInt | None = None

    @staticmethod
    def _options(method: str) -> set[str]:
        options = {"dim", "keep_attrs", "keepdims"}
        if method not in {"all", "any", "count"}:
            options.add("skipna")
        if method in {"std", "var"}:
            options.add("ddof")
        if method in {"sum", "prod"}:
            options.add("min_count")
        return options

    @pydantic.model_validator(mode="after")
    def _validate_method(self) -> typing.Self:
        if self.method not in CoarsenOperation.reducers:
            raise ValueError(f"Unsupported reduction {self.method!r}")
        options = self._options(self.method)
        for name in ("skipna", "ddof", "min_count"):
            if name not in options and getattr(self, name) is not None:
                raise ValueError(f"{self.method} does not take {name}")
        return self

    @classmethod
    def from_console_call(cls, call: ConsoleCall) -> ToolProvenanceOperation | None:
        if (
            call.has_extra_tracked_inputs
            or call.dataarray_method not in CoarsenOperation.reducers
            or call.accessor_path
            or len(call.args) > 1
            or (call.args and "dim" in call.kwargs)
            or not cls._options(call.dataarray_method).issuperset(call.kwargs)
            or call.kwargs.get("ddof", 0) is None
        ):
            return None
        kwargs = dict(call.kwargs)
        dim = call.args[0] if call.args else kwargs.pop("dim", None)
        if isinstance(dim, list):
            dim = tuple(dim)
        if dim is not None and not isinstance(dim, str | tuple):
            return None
        try:
            return cls(method=call.dataarray_method, dim=dim, **kwargs)
        except pydantic.ValidationError:
            return None

    def invocation(self) -> Call:
        kwargs = self.model_dump(include=self._options(self.method), exclude_none=True)
        return Call.method(self.method, kwargs=kwargs)

    def derivation_label(self) -> str:
        return self.invocation().expression({"data": "data"})


class ThinOperation(CallOperation):
    op: typing.Literal["thin"] = "thin"
    history_output_name: typing.ClassVar[str] = "thinned"
    batch_available: typing.ClassVar[bool] = True
    mode: typing.Literal["global", "per_dim"]
    factor: ProvenanceInt | None = None
    factors: ProvenanceIntMapping = pydantic.Field(default_factory=dict)

    @classmethod
    def from_console_call(cls, call: ConsoleCall) -> ToolProvenanceOperation | None:
        if (
            call.has_extra_tracked_inputs
            or call.dataarray_method != "thin"
            or call.accessor_path
            or len(call.args) > 1
            or (call.args and "indexers" in call.kwargs)
        ):
            return None
        factors: dict[Hashable, typing.Any] = dict(call.kwargs.items())
        indexers = call.args[0] if call.args else factors.pop("indexers", None)
        with contextlib.suppress(TypeError, ValueError, pydantic.ValidationError):
            if isinstance(indexers, Mapping):
                factors = {**indexers, **factors}
            elif indexers is not None:
                if factors:
                    return None
                return cls(mode="global", factor=indexers)
            return cls(mode="per_dim", factors=factors)
        return None

    @pydantic.model_validator(mode="after")
    def _check_mode(self) -> typing.Self:
        if self.mode == "global" and self.factor is None:
            raise ValueError("thin global mode requires factor")
        if self.mode == "per_dim" and not self.factors:
            raise ValueError("thin per_dim mode requires factors")
        return self

    @property
    def kwargs(self) -> dict[str, typing.Any]:
        if self.mode == "global":
            return {"mode": self.mode, "factor": int(typing.cast("int", self.factor))}
        return {"mode": self.mode, "factors": self.factors}

    def invocation(self) -> Call:
        if self.mode == "global":
            return Call.method("thin", args=(self.factor,))
        return Call.indexed_method("thin", self.factors)

    def derivation_label(self) -> str:
        return f"Thin({_format_derivation_value(self.kwargs)})"


class SymmetrizeOperation(CallOperation):
    op: typing.Literal["symmetrize"] = "symmetrize"
    history_output_name: typing.ClassVar[str] = "symmetrized"
    batch_available: typing.ClassVar[bool] = True
    console_patterns: typing.ClassVar[tuple[ConsoleOperationPattern, ...]] = (
        ConsoleOperationPattern(
            target="erlab.analysis.transform.symmetrize",
            fields=("dim",),
            defaults={
                "center": 0.0,
                "subtract": False,
                "average": False,
                "mode": "full",
                "part": "both",
            },
            ignored_defaults={"interp_kw": None},
        ),
    )
    dim: ProvenanceHashable
    center: float
    subtract: bool = False
    average: bool = False
    mode: typing.Literal["full", "valid"] = "full"
    part: typing.Literal["both", "below", "above"] = "both"

    @property
    def kwargs(self) -> dict[str, typing.Any]:
        return {
            "dim": self.dim,
            "center": self.center,
            "subtract": self.subtract,
            "average": self.average,
            "mode": self.mode,
            "part": self.part,
        }

    def invocation(self) -> Call:
        return Call.function(
            erlab.analysis.transform.symmetrize,
            args=(InputRef("data"),),
            kwargs=self.kwargs,
        )

    def derivation_label(self) -> str:
        return f"Symmetrize({_format_derivation_value(self.kwargs)})"


class SymmetrizeNfoldOperation(CallOperation):
    op: typing.Literal["symmetrize_nfold"] = "symmetrize_nfold"
    history_output_name: typing.ClassVar[str] = "symmetrized"
    batch_available: typing.ClassVar[bool] = True
    console_patterns: typing.ClassVar[tuple[ConsoleOperationPattern, ...]] = (
        ConsoleOperationPattern(
            target="erlab.analysis.transform.symmetrize_nfold",
            fields=("fold", "axes", "center"),
            defaults={
                "axes": (0, 1),
                "center": (0.0, 0.0),
                "reshape": True,
                "order": 1,
            },
            ignored_defaults={"mode": "constant", "cval": np.nan, "prefilter": True},
        ),
    )
    fold: int
    axes: ProvenanceHashablePair
    center: typing.Any = (0.0, 0.0)
    reshape: bool = True
    order: int = 1

    @pydantic.field_validator("center", mode="before")
    @classmethod
    def _validate_center(cls, value: typing.Any) -> typing.Any:
        decoded = decode_provenance_value(value)
        if isinstance(decoded, Mapping):
            return _coerce_float_mapping_field(decoded)
        return _ensure_float_tuple(
            typing.cast("Sequence[typing.Any]", decoded), expected_len=2
        )

    @pydantic.field_serializer("center", when_used="json")
    def _serialize_center(self, value: typing.Any) -> typing.Any:
        return encode_provenance_value(value)

    @property
    def kwargs(self) -> dict[str, typing.Any]:
        return {
            "fold": self.fold,
            "axes": self.axes,
            "center": self.center,
            "reshape": self.reshape,
            "order": self.order,
        }

    def invocation(self) -> Call:
        return Call.function(
            erlab.analysis.transform.symmetrize_nfold,
            args=(InputRef("data"),),
            kwargs=self.kwargs,
        )

    def derivation_label(self) -> str:
        return f"Rotational Symmetrize({_format_derivation_value(self.kwargs)})"


class GoldFitOperation(CallOperation):
    """Fit an edge once and retain its numerical model for other target grids."""

    op: typing.Literal["gold_fit"] = "gold_fit"
    mode: typing.Literal["poly", "spl"]
    along: str = pydantic.Field(default="alpha", min_length=1)
    angle_range: tuple[pydantic.FiniteFloat, pydantic.FiniteFloat]
    eV_range: tuple[pydantic.FiniteFloat, pydantic.FiniteFloat]
    adaptive: bool = False
    bin_size: tuple[pydantic.PositiveInt, pydantic.PositiveInt] = (1, 1)
    temp: pydantic.FiniteFloat | None = None
    vary_temp: bool = False
    bkg_slope: bool = True
    resolution: pydantic.FiniteFloat = 0.02
    use_step_edge: bool = False
    method: str = pydantic.Field(default="least_squares", min_length=1)
    scale_covar_edge: bool = True
    degree: int = pydantic.Field(default=4, ge=0)
    scale_covar: bool = True
    lam: pydantic.FiniteFloat | None = pydantic.Field(default=None, ge=0)

    def _common_kwargs(self) -> dict[str, typing.Any]:
        return {
            "along": self.along,
            "angle_range": self.angle_range,
            "eV_range": self.eV_range,
            "bin_size": self.bin_size,
            "temp": self.temp,
            "vary_temp": self.vary_temp,
            "bkg_slope": self.bkg_slope,
            "resolution": self.resolution,
            "use_step_edge": self.use_step_edge,
            "adaptive": self.adaptive,
            "method": self.method,
        }

    def fit_edge(
        self,
        data: xr.DataArray,
        *,
        parallel_obj=None,
        n_jobs: int | None = None,
        cancelled: Callable[[], bool] | None = None,
    ) -> tuple[xr.DataArray, xr.DataArray]:
        """Return fitted centers and standard errors for the recorded region."""
        result = typing.cast(
            "tuple[xr.DataArray, xr.DataArray]",
            erlab.analysis.gold.edge(
                gold=data,
                parallel_obj=parallel_obj,
                parallel_kw=None if n_jobs is None else {"n_jobs": n_jobs},
                progress=False,
                **self.edge_kwargs(),
            ),
        )
        if cancelled is not None and cancelled():
            raise CancelledError
        return result

    def fit_model(self, center: xr.DataArray, stderr: xr.DataArray):
        """Fit the edge model to the measured centers."""
        if self.mode == "poly":
            return erlab.analysis.gold.poly_from_edge(
                center=center,
                weights=1 / stderr,
                degree=self.degree,
                method=self.method,
                scale_covar=self.scale_covar,
                along=self.along,
            )
        return erlab.analysis.gold.spline_from_edge(
            center=center,
            weights=np.asarray(1 / stderr),
            lam=self.lam,
            along=self.along,
        )

    def edge_kwargs(self) -> dict[str, typing.Any]:
        """Return the EDC fit options for the background worker."""
        return {
            **self._common_kwargs(),
            "scale_covar": self.scale_covar_edge,
            "drop_nans": True,
        }

    def fit_kwargs(self) -> dict[str, typing.Any]:
        """Return the public fit options for the selected edge model."""
        kwargs = {**self._common_kwargs(), "scale_covar_edge": self.scale_covar_edge}
        if self.mode == "poly":
            kwargs.update(degree=self.degree, scale_covar=self.scale_covar)
        else:
            kwargs["lam"] = self.lam
        return kwargs

    def invocation(self) -> Call:
        fit = Call.function(
            erlab.analysis.gold.poly
            if self.mode == "poly"
            else erlab.analysis.gold.spline,
            args=(InputRef("data"),),
            kwargs={**self.fit_kwargs(), "plot": False},
        )
        return Call.function(erlab.analysis.gold.edge_model_data, args=(fit,))

    def preferred_replay_output_name(self) -> str:
        return "edge_model"

    def derivation_label(self) -> str:
        model = "polynomial" if self.mode == "poly" else "spline"
        return f"Fit {model} edge({_format_derivation_value(self.fit_kwargs())})"


class GoldEdgeOperation(CallOperation):
    """Evaluate the accepted edge model on a bound spectrum."""

    op: typing.Literal["gold_edge"] = "gold_edge"
    live_applicable: typing.ClassVar[bool] = False
    along: str = pydantic.Field(default="alpha", min_length=1)

    def input_slots(self) -> tuple[str, ...]:
        return ("target",)

    def invocation(self) -> Call:
        return Call.function(
            erlab.analysis.gold.evaluate_edge,
            args=(InputRef("target"), InputRef("data")),
            kwargs={"along": self.along},
        )

    def preferred_replay_output_name(self) -> str:
        return "edge"

    def derivation_label(self) -> str:
        return f"Evaluate edge along {self.along!r}"


class GoldCorrectionOperation(CallOperation):
    """Apply the accepted edge model to a separately bound target spectrum."""

    op: typing.Literal["gold_correction"] = "gold_correction"
    live_applicable: typing.ClassVar[bool] = False
    along: str = pydantic.Field(default="alpha", min_length=1)
    shift_coords: bool = True

    @classmethod
    def tool_edit_type(cls) -> type[GoldShiftEdit]:
        return GoldShiftEdit

    def input_slots(self) -> tuple[str, ...]:
        return ("target",)

    def invocation(self) -> Call:
        return Call.function(
            erlab.analysis.gold.correct_with_edge,
            args=(InputRef("target"), InputRef("data")),
            kwargs={"along": self.along, "shift_coords": self.shift_coords},
        )

    def preferred_replay_output_name(self) -> str:
        return "corrected"

    def derivation_label(self) -> str:
        return (
            f"Correct with fitted edge(along={self.along!r}, "
            f"shift_coords={self.shift_coords})"
        )


@dataclass(frozen=True)
class GoldShiftEdit:
    """Change the output grid without changing the accepted edge model."""

    shift_coords: bool

    def history(
        self,
        before: tuple[ToolProvenanceOperation, ...],
        after: tuple[ToolProvenanceOperation, ...],
    ) -> Iterator[tuple[str, GoldShiftEdit, GoldShiftEdit]]:
        previous = typing.cast("GoldCorrectionOperation", before[0]).shift_coords
        if previous != self.shift_coords:
            yield "shift_coords", GoldShiftEdit(previous), self

    def apply(
        self, group: tuple[ToolProvenanceOperation, ...]
    ) -> tuple[GoldCorrectionOperation]:
        if len(group) != 1 or not isinstance(group[0], GoldCorrectionOperation):
            raise ValueError("The output is not a gold correction")
        return (group[0].model_copy(update={"shift_coords": self.shift_coords}),)


class CorrectWithEdgeOperation(_FitOperation):
    op: typing.Literal["correct_with_edge"] = "correct_with_edge"
    history_output_name: typing.ClassVar[str] = "corrected"
    console_patterns: typing.ClassVar[tuple[ConsoleOperationPattern, ...]] = (
        ConsoleOperationPattern(
            target="erlab.analysis.gold.correct_with_edge",
            fields=("edge_fit",),
            field_aliases={"modelresult": "edge_fit"},
            defaults={"shift_coords": True},
        ),
    )
    edge_fit: typing.Any
    shift_coords: bool = True

    @classmethod
    def from_fit(
        cls,
        fit: xr.Dataset,
        *,
        shift_coords: bool,
        reviewed_payload: bytes | None = None,
    ) -> typing.Self:
        """Record polynomial coefficients or retain the reviewed custom fit."""
        if "modelfit_results" in fit and fit.modelfit_results.ndim == 0:
            from erlab.analysis.fit._serialization import _builtin_name

            result = fit.modelfit_results.item()
            model = result.model
            # xarray-lmfit can restore an installed polynomial as a generic Model.
            if _builtin_name(model) == "PolynomialModel" and not model.prefix:
                coefficients = tuple(
                    result.params[f"c{i}"].value for i in range(model.func.degree + 1)
                )
                return cls(edge_fit=coefficients, shift_coords=shift_coords)
            if type(model) is erlab.analysis.fit.models.FermiEdge2dModel:
                coefficients = tuple(
                    result.best_values[f"c{i}"]
                    for i in range(model.func.poly.degree + 1)
                )
                return cls(edge_fit=coefficients, shift_coords=shift_coords)
        if reviewed_payload is not None:
            return cls(
                edge_fit={
                    _FIT_DATASET_MARKER: base64.b64encode(reviewed_payload).decode(
                        "ascii"
                    )
                },
                shift_coords=shift_coords,
            )
        return cls(edge_fit=fit, shift_coords=shift_coords)

    @pydantic.field_validator("edge_fit", mode="before")
    @classmethod
    def _validate_edge_fit(cls, value: typing.Any) -> typing.Any:
        if isinstance(value, (tuple, list)) and value:
            return _ensure_float_tuple(value)
        if isinstance(value, Mapping) and (
            _DATASET_MARKER in value or _FIT_DATASET_MARKER in value
        ):
            return value
        return cls._validate_encoded_field(
            value,
            error="edge_fit must be an xarray.Dataset or polynomial coefficients",
            predicate=lambda encoded: (
                isinstance(encoded, Mapping)
                and (_DATASET_MARKER in encoded or _FIT_DATASET_MARKER in encoded)
            ),
        )

    @property
    def serialized_result(self) -> bool:
        return (
            isinstance(self.edge_fit, Mapping) and _FIT_DATASET_MARKER in self.edge_fit
        )

    def _decode_edge_fit(
        self,
        authorization: object | None = None,
    ) -> xr.Dataset | tuple[float, ...]:
        if isinstance(self.edge_fit, tuple):
            return self.edge_fit
        if self.serialized_result:
            self._require_approval(
                authorization, "The serialized lmfit result is not authorized"
            )
        return typing.cast(
            "xr.Dataset",
            decode_provenance_value(
                self.edge_fit, allow_code_payload=self.serialized_result
            ),
        )

    def invocation(self, *, authorization: object | None = None) -> Call:
        return self.correction_call(self._decode_edge_fit(authorization))

    def correction_call(self, fit: xr.Dataset | tuple[float, ...]) -> Call:
        """Apply the same correction to a reviewed file or a recorded result."""
        return Call.function(
            erlab.analysis.gold.correct_with_edge,
            args=(InputRef("data"), fit),
            kwargs={"shift_coords": self.shift_coords},
        )

    def derivation_label(self) -> str:
        label_kwargs = {
            "edge_fit": self.edge_fit,
            "shift_coords": self.shift_coords,
        }
        return f"Edge Correction({_format_derivation_value(label_kwargs)})"

    def derivation_entry(self) -> DerivationEntry:
        if self.serialized_result:
            return DerivationEntry(self.derivation_label(), None, False)
        return super().derivation_entry()

    def expression_code(
        self, input_name: str, *, source_name: str | None = None
    ) -> str:
        if self.serialized_result:
            raise NotImplementedError(
                "Copied code cannot represent a serialized lmfit result cleanly"
            )
        return super().expression_code(input_name, source_name=source_name)
