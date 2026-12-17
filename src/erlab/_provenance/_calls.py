"""Public Python calls used by both recorded execution and notebook export."""

from __future__ import annotations

import keyword
import operator
import sys
import textwrap
import typing
import unicodedata
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field

import numpy as np
import pydantic
import xarray as xr

from erlab._provenance._code import (
    _code_uses_name_any_scope,
    _expression_receiver_code,
    _provenance_value_code,
)
from erlab._provenance._model import ToolProvenanceOperation, _assignment_code
from erlab._provenance._settings import ExecutionSettings

if typing.TYPE_CHECKING:
    from collections.abc import Collection, Hashable, Sequence


@dataclass(frozen=True, slots=True)
class InputRef:
    """An operand supplied by a named slot, with any recorded selections."""

    slot: str
    selections: tuple[Call, ...] = ()


@dataclass(frozen=True, slots=True)
class NegatedInput:
    """The arithmetic negative of a named input, keeping the original binding."""

    slot: str


def _argument(value: typing.Any, inputs: Mapping[str, xr.DataArray]) -> typing.Any:
    if isinstance(value, InputRef):
        data = inputs[value.slot]
        for selection in value.selections:
            data = selection.evaluate({"data": data})
        return data
    if isinstance(value, Call):
        return value.evaluate(inputs)
    if isinstance(value, xr.Dataset):
        return value
    if isinstance(value, NegatedInput):
        return -inputs[value.slot]
    if isinstance(value, list):
        return [_argument(item, inputs) for item in value]
    if isinstance(value, tuple):
        return tuple(_argument(item, inputs) for item in value)
    if isinstance(value, Mapping):
        return {
            _argument(key, inputs): _argument(item, inputs)
            for key, item in value.items()
        }
    return value


def _grid_code(values: np.ndarray) -> str | None:
    """Shorten a uniform grid only if the expression recreates every bit."""
    if values.ndim != 1 or not values.size:
        return None
    if values.dtype == np.float64 and np.isfinite(values).all():
        start, stop = float(values[0]), float(values[-1])
        with np.errstate(over="ignore", invalid="ignore"):
            grid = np.linspace(start, stop, values.size)
        if np.array_equal(grid.view(np.uint64), values.view(np.uint64)):
            return f"np.linspace({start!r}, {stop!r}, {values.size})"
    if values.dtype == np.int64 and values.size > 1:
        first, last = int(values[0]), int(values[-1])
        step, remainder = divmod(last - first, values.size - 1)
        if step and not remainder and abs(step) <= np.iinfo(np.int64).max:
            grid = np.arange(first, last + step, step, dtype=np.int64)
            if np.array_equal(grid, values):
                return f"np.arange({first}, {last + step}, {step}, dtype=np.int64)"
    return None


def _dataarray_payload(value: xr.DataArray) -> dict[str, typing.Any]:
    # xarray.to_dict converts time coordinates to microseconds, even in array
    # mode. Keep the original precision in saved calls and copied Python.
    payload = value.to_dict(data="array")
    for name, coord in value.coords.items():
        payload["coords"][name]["data"] = coord.values
    return payload


def _argument_code(value: typing.Any, names: Mapping[str, str]) -> str:
    if isinstance(value, InputRef):
        expression = names[value.slot]
        for selection in value.selections:
            expression = selection.expression({"data": expression})
        return expression
    if isinstance(value, Call):
        return value.expression(names)
    if isinstance(value, xr.Dataset):
        payload = _provenance_value_code(value.to_dict(data="list"))
        return f"xr.Dataset.from_dict({payload})"
    if isinstance(value, NegatedInput):
        return f"-{_expression_receiver_code(names[value.slot])}"
    if isinstance(value, list):
        return "[" + ", ".join(_argument_code(item, names) for item in value) + "]"
    if isinstance(value, tuple):
        items = ", ".join(_argument_code(item, names) for item in value)
        return f"({items},)" if len(value) == 1 else f"({items})"
    if isinstance(value, Mapping):
        items = (
            f"{_argument_code(key, names)}: {_argument_code(item, names)}"
            for key, item in value.items()
        )
        return "{" + ", ".join(items) + "}"
    if isinstance(value, slice):
        items = (value.start, value.stop, value.step)
        if value.step is None:
            items = items[:2]
        return "slice(" + ", ".join(_argument_code(item, names) for item in items) + ")"
    if isinstance(value, xr.DataArray):
        # Labeled interpolation indexers can share a path and auxiliary coordinates.
        payload = _argument_code(_dataarray_payload(value), names)
        return f"xr.DataArray.from_dict({payload})"
    if isinstance(value, np.ndarray | np.generic):
        if isinstance(value, np.ndarray) and (grid := _grid_code(value)) is not None:
            return grid
        dtype = value.dtype
        dtype_spec = dtype.descr if dtype.fields else dtype.str
        # Preserve the storage unit of timestamps and durations.
        if dtype.kind in "mM":
            items = value.astype(np.int64).tolist()
        elif dtype.char in {"g", "G"}:
            # tolist() can return another longdouble, even on platforms where it
            # uses eight bytes. Decimal text preserves the native precision.
            items = value.astype(str).tolist()
            dtype_spec = dtype.byteorder + dtype.char
        else:
            items = value.tolist()
        literal = f"np.array({_argument_code(items, names)}, dtype={dtype_spec!r})"
        if isinstance(value, np.generic):
            return literal + "[()]"
        if value.size == 0 and value.ndim > 1:
            return f"{literal}.reshape({value.shape!r})"
        return literal
    if isinstance(value, float) and not np.isfinite(value):
        return f"float({str(value)!r})"
    if isinstance(value, complex):
        real = _argument_code(value.real, names)
        imag = _argument_code(value.imag, names)
        return f"complex({real}, {imag})"
    if value is None or isinstance(value, (bool, int, float, str, bytes, range)):
        return repr(value)
    raise TypeError(f"Cannot emit a Python literal for {type(value).__name__}")


def _public_name(function: Callable[..., typing.Any]) -> str:
    name = function.__name__
    if getattr(np, name, None) is function:
        return f"np.{name}"
    if getattr(xr, name, None) is function:
        return f"xr.{name}"
    # Installed code supplies the callable. Check the public package before
    # emitting a name for a function re-exported from an implementation module.
    module = function.__module__.split("._", 1)[0]
    if getattr(sys.modules.get(module), name, None) is not function:
        raise ValueError(f"{function!r} has no public export at {module}.{name}")
    if module.startswith("erlab.analysis."):
        module = module.replace("erlab.analysis.", "era.", 1)
    return f"{module}.{name}"


@dataclass(frozen=True, slots=True)
class Call:
    """One public function call, or a method on the primary array."""

    target: Callable[..., typing.Any] | str
    args: Sequence[typing.Any] = ()
    kwargs: Mapping[str, typing.Any] = field(default_factory=dict)

    @classmethod
    def function(
        cls,
        function: Callable[..., typing.Any],
        *,
        args: Sequence[typing.Any] = (),
        kwargs: Mapping[str, typing.Any] | None = None,
    ) -> Call:
        return cls(function, args, {} if kwargs is None else kwargs)

    @classmethod
    def method(
        cls,
        name: str,
        *,
        args: Sequence[typing.Any] = (),
        kwargs: Mapping[str, typing.Any] | None = None,
    ) -> Call:
        return cls(name, args, {} if kwargs is None else kwargs)

    @classmethod
    def indexed_method(cls, name: str, indexers: Mapping[Hashable, typing.Any]) -> Call:
        """Use keywords only when they retain the exact dimension names."""
        # These names can bind method options in isel, sel, qsel or thin.
        reserved = {
            "self",
            "indexers",
            "drop",
            "method",
            "tolerance",
            "missing_dims",
            "func",
        }
        kwargs = {}
        for dim, indexer in indexers.items():
            if (
                not isinstance(dim, str)
                or dim in reserved
                or dim == "__debug__"
                or not dim.isidentifier()
                or keyword.iskeyword(dim)
                or not unicodedata.is_normalized("NFKC", dim)
            ):
                return cls.method(name, args=(indexers,))
            kwargs[dim] = indexer
        return cls.method(name, kwargs=kwargs)

    def evaluate(self, inputs: Mapping[str, xr.DataArray]) -> typing.Any:
        target = self.target
        if isinstance(target, str):
            target = operator.attrgetter(target)(inputs["data"])
        return target(
            *(_argument(arg, inputs) for arg in self.args),
            **{key: _argument(value, inputs) for key, value in self.kwargs.items()},
        )

    def expression(self, names: Mapping[str, str], *, multiline: bool = False) -> str:
        target = (
            f"{_expression_receiver_code(names['data'])}.{self.target}"
            if isinstance(self.target, str)
            else _public_name(self.target)
        )
        args = [_argument_code(arg, names) for arg in self.args]
        for key, value in self.kwargs.items():
            if key.isidentifier() and not keyword.iskeyword(key):
                code = _argument_code(value, names)
                if multiline and len(code) + len(key) > 76:
                    if isinstance(value, Call):
                        code = value.expression(names, multiline=True)
                    elif isinstance(value, dict):
                        entries = [
                            f"    {_argument_code(k, names)}: "
                            f"{_argument_code(v, names)},"
                            for k, v in value.items()
                        ]
                        code = "\n".join(("{", *entries, "}"))
                args.append(f"{key}={code}")
            else:
                args.append(f"**{_argument_code({key: value}, names)}")
        if multiline:
            lines = [textwrap.indent(f"{arg},", "    ") for arg in args]
            return "\n".join((f"{target}(", *lines, ")"))
        return f"{target}({', '.join(args)})"


_UNARY_OPERATORS: dict[str, Callable[[typing.Any], typing.Any]] = {
    "+": operator.pos,
    "-": operator.neg,
    "~": operator.invert,
    "abs": operator.abs,
}
_BINARY_OPERATORS: dict[str, Callable[[typing.Any, typing.Any], typing.Any]] = {
    "+": operator.add,
    "-": operator.sub,
    "*": operator.mul,
    "@": operator.matmul,
    "/": operator.truediv,
    "//": operator.floordiv,
    "%": operator.mod,
    "**": operator.pow,
    "&": operator.and_,
    "|": operator.or_,
    "^": operator.xor,
    "<": operator.lt,
    "<=": operator.le,
    ">": operator.gt,
    ">=": operator.ge,
    "==": operator.eq,
    "!=": operator.ne,
}


@dataclass(frozen=True, slots=True)
class Arithmetic:
    """Apply and emit a Python operator with the same operand order."""

    symbol: str
    left: typing.Any
    right: typing.Any = None

    def __post_init__(self) -> None:
        operators = _UNARY_OPERATORS if self.right is None else _BINARY_OPERATORS
        if self.symbol not in operators:
            raise ValueError(f"Unsupported arithmetic operator {self.symbol!r}")

    def evaluate(self, inputs: Mapping[str, xr.DataArray]) -> xr.DataArray:
        left = _argument(self.left, inputs)
        if self.right is None:
            return _UNARY_OPERATORS[self.symbol](left)
        return _BINARY_OPERATORS[self.symbol](left, _argument(self.right, inputs))

    def expression(self, names: Mapping[str, str]) -> str:
        def operand(value: typing.Any) -> str:
            code = _argument_code(value, names)
            if isinstance(value, InputRef):
                return _expression_receiver_code(code)
            return code

        left = operand(self.left)
        if self.right is None:
            return f"abs({left})" if self.symbol == "abs" else f"{self.symbol}{left}"
        # Python binds exponentiation more tightly than a leading minus.
        if self.symbol == "**" and left.startswith("-"):
            left = f"({left})"
        return f"{left} {self.symbol} {operand(self.right)}"


@dataclass(frozen=True, slots=True)
class Reduction:
    """Apply a named reduction to the windows produced by a public call."""

    windows: Call
    reducer: str

    def evaluate(self, inputs: Mapping[str, xr.DataArray]) -> xr.DataArray:
        return getattr(self.windows.evaluate(inputs), self.reducer)()

    def expression(self, names: Mapping[str, str]) -> str:
        return f"{self.windows.expression(names)}.{self.reducer}()"


def _metadata_statement(input_name: str, output_name: str, update: str) -> str:
    if input_name == output_name:
        return update
    receiver = _expression_receiver_code(input_name)
    return f"{output_name} = {receiver}.copy(deep=False)\n{update}"


@dataclass(frozen=True, slots=True)
class SetAttribute:
    """Assign a public metadata property on an isolated array wrapper."""

    accessor: str
    attribute: str
    value: typing.Any

    def evaluate(self, data: xr.DataArray) -> xr.DataArray:
        result = data.copy(deep=False)
        setattr(getattr(result, self.accessor), self.attribute, self.value)
        return result

    def statement(self, input_name: str, output_name: str) -> str:
        value = _argument_code(self.value, {})
        assignment = f"{output_name}.{self.accessor}.{self.attribute} = {value}"
        return _metadata_statement(input_name, output_name, assignment)


@dataclass(frozen=True, slots=True)
class MetadataMethod:
    """Call a method that changes metadata on an isolated array wrapper."""

    call: Call

    def evaluate(self, data: xr.DataArray) -> xr.DataArray:
        result = data.copy(deep=False)
        self.call.evaluate({"data": result})
        return result

    def statement(self, input_name: str, output_name: str) -> str:
        update = self.call.expression({"data": output_name})
        return _metadata_statement(input_name, output_name, update)


def _subscript_code(key) -> str:
    if isinstance(key, slice):
        parts = ["" if item is None else str(item) for item in (key.start, key.stop)]
        if key.step is not None:
            parts.append(str(key.step))
        return ":".join(parts)
    if isinstance(key, tuple) and key:
        return ", ".join(_subscript_code(item) for item in key) + (
            "," if len(key) == 1 else ""
        )
    return _argument_code(key, {})


@dataclass(frozen=True, slots=True)
class SetItem:
    """Assign values or a coordinate on an independent DataArray."""

    key: typing.Any
    value: typing.Any

    def evaluate(
        self, data: xr.DataArray, inputs: Mapping[str, xr.DataArray] | None = None
    ) -> xr.DataArray:
        result = data.copy(deep=True)
        result[self.key] = _argument(self.value, inputs or {})
        return result

    def statement(
        self,
        input_name: str,
        output_name: str,
        inputs: Mapping[str, str] | None = None,
        reserved_names: Collection[str] = (),
    ) -> str:
        key = _subscript_code(self.key)
        value = _argument_code(self.value, inputs or {})
        prefix = ""
        # Preserve the right side before rebinding a name that it reads.
        if isinstance(self.value, InputRef) and _code_uses_name_any_scope(
            value, output_name
        ):
            alias = "replacement"
            while alias in {*reserved_names, output_name} or _code_uses_name_any_scope(
                input_name, alias
            ):
                alias += "_"
            prefix = f"{alias} = {value}\n"
            value = alias
        assignment = f"{output_name}[{key}] = {value}"
        return f"{prefix}{output_name} = {input_name}.copy(deep=True)\n{assignment}"


class CallOperation(ToolProvenanceOperation):
    """A built-in transform defined by a public call or operator."""

    def invocation(self) -> Arithmetic | Call | Reduction:
        raise NotImplementedError

    def evaluate(self, operands: Mapping[str, xr.DataArray]) -> xr.DataArray:
        result = self.invocation().evaluate(operands)
        if not isinstance(result, xr.DataArray):
            raise TypeError("An operation must produce a DataArray")
        return result

    def apply(self, data: xr.DataArray) -> xr.DataArray:
        return self.evaluate({"data": data})

    def apply_with_inputs(
        self,
        data: xr.DataArray,
        inputs: Mapping[str, xr.DataArray],
        *,
        authorization: object | None = None,
    ) -> xr.DataArray:
        return self.evaluate({**inputs, "data": data})

    def expression_code(
        self, input_name: str, *, source_name: str | None = None
    ) -> str:
        return self.invocation().expression({"data": input_name})

    def expression_code_with_inputs(
        self,
        input_name: str,
        inputs: Mapping[str, str],
        *,
        source_name: str | None = None,
    ) -> str:
        if not inputs:
            return self.expression_code(input_name, source_name=source_name)
        return self.invocation().expression({**inputs, "data": input_name})


class ArrayMethodOperation(CallOperation):
    """A method with positional literals on the primary DataArray."""

    method: typing.ClassVar[str]

    def arguments(self) -> tuple[typing.Any, ...]:
        raise NotImplementedError

    def apply(self, data: xr.DataArray) -> xr.DataArray:
        return getattr(data, self.method)(*self.arguments())

    def evaluate(self, operands: Mapping[str, xr.DataArray]) -> xr.DataArray:
        return self.apply(operands["data"])

    def invocation(self) -> Call:
        return Call.method(self.method, args=self.arguments())


class WorkerCallOperation(CallOperation):
    """A public call that installs its recorded options in the worker."""

    # Older records used the options in effect at replay time.
    execution_options: dict[str, bool | str] | None = pydantic.Field(
        default=None, exclude_if=lambda value: value is None
    )

    @pydantic.field_validator("execution_options")
    @classmethod
    def _valid_execution_options(
        cls, options: dict[str, bool | str] | None
    ) -> dict[str, bool | str] | None:
        if options is None:
            return None
        return ExecutionSettings.from_options(options).as_dict()

    def effective_settings(self, defaults: ExecutionSettings) -> ExecutionSettings:
        if self.execution_options is None:
            return defaults
        return ExecutionSettings.from_options(
            defaults.as_dict() | self.execution_options
        )


class TupleOutputOperation(CallOperation):
    """Select one returned array and retain the public tuple unpacking in notebooks."""

    outputs: typing.ClassVar[tuple[str, ...]]

    @property
    def selected_output(self) -> str:
        raise NotImplementedError

    def evaluate(self, operands: Mapping[str, xr.DataArray]) -> xr.DataArray:
        results = self.invocation().evaluate(operands)
        if not isinstance(results, tuple) or len(results) != len(self.outputs):
            raise TypeError("The call did not return the declared tuple of outputs")
        selected = results[self.outputs.index(self.selected_output)]
        if not isinstance(selected, xr.DataArray):
            raise TypeError("An operation must produce a DataArray")
        return selected

    def expression_code(
        self, input_name: str, *, source_name: str | None = None
    ) -> str:
        raise NotImplementedError

    def expression_code_with_inputs(
        self,
        input_name: str,
        inputs: Mapping[str, str],
        *,
        source_name: str | None = None,
    ) -> str:
        raise NotImplementedError

    def _output_statement(
        self,
        names: Mapping[str, str],
        output_name: str,
        reserved_names: Collection[str],
    ) -> str:
        targets = []
        used = {output_name, *names.values(), *reserved_names}
        for base in self.outputs:
            if base == self.selected_output:
                targets.append(output_name)
                continue
            target = base
            suffix = 2
            while target in used:
                target = f"{base}_{suffix}"
                suffix += 1
            targets.append(target)
            used.add(target)
        return _assignment_code(", ".join(targets), self.invocation().expression(names))

    def statement_code(
        self, input_name: str, *, output_name: str, source_name: str | None = None
    ) -> str:
        return self._output_statement({"data": input_name}, output_name, ())

    def _statement_replay_code_with_inputs(
        self,
        input_name: str,
        inputs: Mapping[str, str],
        *,
        output_name: str,
        source_name: str | None = None,
        reserved_names: Collection[str] = (),
    ) -> str:
        return self._output_statement(
            {**inputs, "data": input_name}, output_name, reserved_names
        )


class AssignmentOperation(ToolProvenanceOperation):
    """A Python assignment with its own copy semantics."""

    def assignment(self) -> SetAttribute | MetadataMethod | SetItem:
        raise NotImplementedError

    def apply(self, data: xr.DataArray) -> xr.DataArray:
        return self.assignment().evaluate(data)

    def statement_code(
        self,
        input_name: str,
        *,
        output_name: str,
        source_name: str | None = None,
    ) -> str:
        return self.assignment().statement(input_name, output_name)


class MetadataSetterOperation(AssignmentOperation):
    """An accessor setter that changes metadata on its own array wrapper."""

    statement_mutates_input: typing.ClassVar[bool] = True
