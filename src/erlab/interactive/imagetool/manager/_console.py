"""Jupyter console widget for ImageToolManager."""

from __future__ import annotations

from erlab._provenance import Application, CapturedCalculation, CapturedInput
from erlab._provenance._checkpoint import checkpoint_data, editable_data, protected_data
from erlab._provenance._model import (
    ConsoleCall,
    ToolProvenanceOperation,
    _console_mapping_values,
    _SourceViewOperation,
    operation_from_console_call,
)
from erlab._provenance._operations import (
    ArithmeticOperation,
    AssignCoordFromInputOperation,
    CoarsenOperation,
    ComputeOperation,
    ConcatOperation,
    Float64Operation,
    IselOperation,
    KspaceConvertOperation,
    SelectCoordOperation,
    SetItemOperation,
    ShiftFromInputOperation,
    ShiftOperation,
    TransposeOperation,
    UfuncOperation,
)

__all__ = ["ToolNamespace", "ToolsNamespace", "_ImageToolManagerJupyterConsole"]

import atexit
import contextlib
import copy
import functools
import importlib
import inspect
import operator
import types
import typing
import weakref
from dataclasses import dataclass

import numpy as np
import qtconsole.inprocess
import xarray as xr
from qtpy import QtCore, QtWidgets

import erlab
import erlab.interactive.utils
from erlab.interactive.imagetool import _kspace_conversion

if typing.TYPE_CHECKING:
    from collections.abc import Callable

    from IPython.core.interactiveshell import ExecutionResult, InteractiveShell

    from erlab.interactive.imagetool import ImageTool
    from erlab.interactive.imagetool.manager._mainwindow import ImageToolManager
    from erlab.interactive.imagetool.manager._wrapper import (
        _ImageToolWrapper,
        _ManagedWindowNode,
    )


def _patch_macos_matplotlib_qt_cursor() -> None:
    """Disable Matplotlib Qt cursor updates on macOS."""
    erlab.interactive.utils.patch_macos_matplotlib_qt_cursor()


def _resolve_console_namespace(
    namespace: dict[str, typing.Any],
) -> dict[str, typing.Any]:
    _patch_macos_matplotlib_qt_cursor()
    resolved = {}
    for name, module in namespace.items():
        value = importlib.import_module(module) if isinstance(module, str) else module
        if name in {"erlab", "era", "eri", "xr"} and isinstance(
            value, types.ModuleType
        ):
            value = _ConsoleModuleProxy(value, name)
        resolved[name] = value
    return resolved


_ACCESSORS = {"qsel", "qplot", "qinfo", "kspace", "xlm", "modelfit"}


def _unwrap_console_value(value: typing.Any) -> typing.Any:
    if isinstance(value, _ConsoleDataHandleBase):
        return value.data
    if isinstance(value, tuple):
        return tuple(_unwrap_console_value(item) for item in value)
    if isinstance(value, list):
        return [_unwrap_console_value(item) for item in value]
    if isinstance(value, dict):
        return {
            _unwrap_console_value(key): _unwrap_console_value(item)
            for key, item in value.items()
        }
    return value


def _first_console_handle(value: typing.Any) -> _ConsoleDataHandleBase | None:
    if isinstance(value, _ConsoleDataHandleBase):
        return value
    if isinstance(value, (tuple, list)):
        for item in value:
            if (handle := _first_console_handle(item)) is not None:
                return handle
    if isinstance(value, dict):
        for item in (*value.keys(), *value.values()):
            if (handle := _first_console_handle(item)) is not None:
                return handle
    return None


@dataclass(frozen=True)
class _ConsoleOperand:
    """The value and the exact input that supplied it, captured in one read."""

    value: xr.DataArray
    capture: CapturedInput | CapturedCalculation


def _unsupported(name: str) -> typing.NoReturn:
    raise TypeError(
        f"The Manager cannot record {name}. Use .snapshot() on each input "
        "and pass the resulting DataArray to the function."
    )


def _operation(call: ConsoleCall) -> ToolProvenanceOperation:
    if not call.has_extra_tracked_inputs:
        operation = operation_from_console_call(call)
        if operation is not None:
            return operation
    _unsupported(call.display_code)


def _conversion_group(
    operation: ToolProvenanceOperation, source: CapturedInput | CapturedCalculation
) -> CapturedCalculation:
    """Group a complete conversion without modifying a shared intermediate."""
    previous = []
    while isinstance(source, CapturedCalculation) and len(source.inputs) == 1:
        if not _kspace_conversion._is_kspace_conversion_operation(source.operation):
            break
        previous.append(source)
        source = source.inputs[0]
    operations = _kspace_conversion.stamp_kspace_conversion_groups(
        [*(step.operation for step in reversed(previous)), operation]
    )
    for step, stamped in zip(reversed(previous), operations[:-1], strict=True):
        source = CapturedCalculation(stamped, (source,), step.execution)
    return CapturedCalculation(operations[-1], (source,))


def _calculate(
    tools: ToolsNamespace,
    operation: ToolProvenanceOperation,
    *operands: _ConsoleOperand,
) -> _DerivedDataNamespace:
    """Evaluate once. The graph assigns revision IDs only on publication."""
    inputs = tuple(operand.capture for operand in operands)
    if isinstance(operation, KspaceConvertOperation):
        calculation = _conversion_group(operation, inputs[0])
    else:
        calculation = CapturedCalculation(operation, inputs)
    slots = ("data", *operation.input_slots())
    application = Application(
        operation, tuple((slot, slot) for slot in slots), calculation.execution
    )
    result = application.apply(
        {slot: arg.value for slot, arg in zip(slots, operands, strict=True)}
    )
    return _DerivedDataNamespace(tools, result, calculation)


class _ConsoleAccessorProxy:
    """Keep accessor help while looking up its receiver at call time."""

    def __init__(
        self, owner: _ConsoleDataHandleBase, accessor: typing.Any, name: str
    ) -> None:
        self._owner = owner
        self._name = name
        self.__wrapped__ = accessor
        self.__doc__ = accessor.__doc__
        with contextlib.suppress(TypeError, ValueError):
            self.__signature__ = inspect.signature(accessor)

    def __call__(
        self, *args: typing.Any, **kwargs: typing.Any
    ) -> _DerivedDataNamespace:
        return self._owner._method((self._name,), args, kwargs)

    def __getattr__(self, attr: str) -> typing.Any:
        value = getattr(getattr(self._owner.data, self._name), attr)
        if not callable(value):
            return value

        @functools.wraps(value)
        def _method(*args: typing.Any, **kwargs: typing.Any) -> _DerivedDataNamespace:
            return self._owner._method((self._name, attr), args, kwargs)

        return _method

    def __dir__(self) -> list[str]:
        return dir(self.__wrapped__)


class _ConsoleCoarsenProxy:
    """Coarsening starts when the user supplies the windows, before reduction."""

    def __init__(
        self,
        tools: ToolsNamespace,
        source: _ConsoleOperand,
        args: tuple[typing.Any, ...],
        kwargs: dict[str, typing.Any],
    ) -> None:
        self._tools = tools
        self._source = source
        self._args = copy.deepcopy(args)
        self._kwargs = copy.deepcopy(kwargs)

    def __getattr__(self, attr: str) -> typing.Any:
        if attr not in CoarsenOperation.reducers:
            raise AttributeError(attr)

        def _reduce(*args: typing.Any, **kwargs: typing.Any) -> _DerivedDataNamespace:
            if args or kwargs:
                _unsupported(f"coarsen().{attr} with additional arguments")
            operation = _operation(
                ConsoleCall(
                    dataarray_method="coarsen",
                    args=self._args,
                    kwargs={**self._kwargs, "_reducer": attr},
                    display_code=f"coarsen().{attr}",
                    has_extra_tracked_inputs=False,
                    receiver_data=self._source.value,
                )
            )
            return _calculate(self._tools, operation, self._source)

        return _reduce

    def __dir__(self) -> list[str]:
        return list(CoarsenOperation.reducers)


def _concat(
    tools: ToolsNamespace, arguments: dict[str, typing.Any]
) -> _DerivedDataNamespace:
    arrays = arguments.pop("objs")
    if not (
        isinstance(arrays, (list, tuple))
        and len(arrays) >= 2
        and all(isinstance(item, _ConsoleDataHandleBase) for item in arrays)
        and not arguments.keys() - {"dim", "coords", "compat", "join", "combine_attrs"}
        and all(isinstance(value, str) for value in arguments.values())
    ):
        _unsupported("these xr.concat arguments")
    # xarray uses option-dependent sentinels. Store the effective strings.
    new = xr.get_options().get("use_new_combine_kwarg_defaults", False)
    arguments.setdefault("coords", "minimal" if new else "different")
    arguments.setdefault("compat", "override" if new else "equals")
    arguments.setdefault("join", "exact" if new else "outer")
    operation = ConcatOperation(input_count=len(arrays), **arguments)
    return _calculate(tools, operation, *(item._console_operand() for item in arrays))


def _apply_function(
    func: Callable[..., typing.Any],
    args: tuple[typing.Any, ...],
    kwargs: dict[str, typing.Any],
) -> typing.Any:
    """Dispatch only calls that receive handles. Leave ordinary calls alone."""
    owner = _first_console_handle((args, kwargs))
    if owner is None:
        return func(*args, **kwargs)
    if isinstance(func, np.ufunc):
        return func(*args, **kwargs)
    if func is erlab.interactive.itool:
        return owner._console_tools.itool(*args, **kwargs)
    signature = inspect.signature(func)
    arguments = signature.bind(*args, **kwargs).arguments
    if func is xr.concat:
        return _concat(owner._console_tools, arguments)
    first = next(iter(signature.parameters))
    if arguments.pop(first, None) is not owner:
        _unsupported(func.__name__)
    if func is erlab.analysis.transform.shift:
        shift = arguments.pop("shift")
        options = arguments.pop("shift_kwargs", {})
        if options.keys() - {"order", "mode", "cval", "prefilter"}:
            _unsupported("these shift arguments")
        if options.get("mode") == "grid-constant":
            options.setdefault("cval", 0.0)
        arguments.update(options)
        if isinstance(shift, _ConsoleDataHandleBase):
            return owner._calculate(ShiftFromInputOperation(**arguments), shift)
        return owner._calculate(ShiftOperation(shift=shift, **arguments))
    source = owner._console_operand()
    operation = _operation(
        ConsoleCall(
            func=func,
            kwargs=arguments,
            display_code=func.__name__,
            has_extra_tracked_inputs=_first_console_handle(arguments) is not None,
            receiver_data=source.value,
        )
    )
    return _calculate(owner._console_tools, operation, source)


class _ConsoleModuleProxy(types.ModuleType):
    def __init__(self, module: types.ModuleType, alias: str) -> None:
        super().__init__(module.__name__, module.__doc__)
        self._module = module
        self._alias = alias
        for attr in ("__file__", "__package__", "__spec__", "__all__"):
            if hasattr(module, attr):
                setattr(self, attr, getattr(module, attr))

    def __getattr__(self, attr: str) -> typing.Any:
        value = getattr(self._module, attr)
        expression = f"{self._alias}.{attr}"
        if isinstance(value, types.ModuleType):
            return _ConsoleModuleProxy(value, expression)
        if isinstance(value, type):
            return value
        if not callable(value):
            return value

        @functools.wraps(value)
        def _function(*args: typing.Any, **kwargs: typing.Any) -> typing.Any:
            return _apply_function(value, args, kwargs)

        return _function

    def __dir__(self) -> list[str]:
        return sorted(set(dir(self._module)))

    def __eq__(self, other: object) -> bool:
        if isinstance(other, _ConsoleModuleProxy):
            other = other._module
        return self._module == other

    def __hash__(self) -> int:
        return hash(self._module)


class _ConsoleDataHandleBase:
    __array_priority__ = 1000

    @property
    def data(self) -> xr.DataArray:
        raise NotImplementedError

    def snapshot(self) -> xr.DataArray:
        """Return an editable copy of the displayed data or calculated result.

        .. versionadded:: 3.31.0

        Changes to the values, coordinates and attributes stay in the copy.
        Use :meth:`ToolNamespace.replace` to send the edited array to a window.
        """
        return editable_data(self.data)

    @property
    def _console_tools(self) -> ToolsNamespace:
        raise NotImplementedError

    def _console_operand(self) -> _ConsoleOperand:
        raise NotImplementedError

    def _calculate(
        self, operation: ToolProvenanceOperation, *others: _ConsoleDataHandleBase
    ) -> _DerivedDataNamespace:
        return _calculate(
            self._console_tools,
            operation,
            self._console_operand(),
            *(item._console_operand() for item in others),
        )

    def _publication(self) -> _DerivedDataNamespace | None:
        from erlab.interactive.imagetool.viewer_state import _prepare_input_data

        if not isinstance(self, _DerivedDataNamespace):
            return self._calculate(_SourceViewOperation(source_kind="public_data"))
        result = self
        if self._data.ndim > 4:
            # Let ImageTool collect high-dimensional selections before committing.
            prepared = _prepare_input_data(self._data)
            if prepared is None:
                return None
            (selection,) = prepared
            calculation = self._calculation
            for operation in selection.operations:
                calculation = CapturedCalculation(operation, (calculation,))
            result = _DerivedDataNamespace(
                self._console_tools, selection.data, calculation
            )
        # ImageTool displays masks and integer values as float64. Keep the
        # original dtype inside the calculation and convert only for display.
        if result._data.dtype not in (np.float32, np.float64):
            return result._calculate(Float64Operation())
        return result

    def _binary_operation(
        self, other: typing.Any, symbol: str, *, reflected: bool = False
    ) -> _DerivedDataNamespace:
        if isinstance(other, _ConsoleDataHandleBase):
            left, right = (other, self) if reflected else (self, other)
            return left._calculate(ArithmeticOperation(symbol=symbol), right)
        operation = ArithmeticOperation.from_scalar(symbol, other, reflected=reflected)
        if operation is None:
            _unsupported(f"{symbol} with {type(other).__name__}")
        return self._calculate(operation)

    def _unary_operation(self, symbol: str) -> _DerivedDataNamespace:
        return self._calculate(ArithmeticOperation(symbol=symbol, unary=True))

    def __add__(self, other: typing.Any) -> typing.Any:
        return self._binary_operation(other, "+")

    def __radd__(self, other: typing.Any) -> typing.Any:
        return self._binary_operation(other, "+", reflected=True)

    def __sub__(self, other: typing.Any) -> typing.Any:
        return self._binary_operation(other, "-")

    def __rsub__(self, other: typing.Any) -> typing.Any:
        return self._binary_operation(other, "-", reflected=True)

    def __mul__(self, other: typing.Any) -> typing.Any:
        return self._binary_operation(other, "*")

    def __rmul__(self, other: typing.Any) -> typing.Any:
        return self._binary_operation(other, "*", reflected=True)

    def __matmul__(self, other: typing.Any) -> typing.Any:
        return self._binary_operation(other, "@")

    def __rmatmul__(self, other: typing.Any) -> typing.Any:
        return self._binary_operation(other, "@", reflected=True)

    def __truediv__(self, other: typing.Any) -> typing.Any:
        return self._binary_operation(other, "/")

    def __rtruediv__(self, other: typing.Any) -> typing.Any:
        return self._binary_operation(other, "/", reflected=True)

    def __floordiv__(self, other: typing.Any) -> typing.Any:
        return self._binary_operation(other, "//")

    def __rfloordiv__(self, other: typing.Any) -> typing.Any:
        return self._binary_operation(other, "//", reflected=True)

    def __mod__(self, other: typing.Any) -> typing.Any:
        return self._binary_operation(other, "%")

    def __rmod__(self, other: typing.Any) -> typing.Any:
        return self._binary_operation(other, "%", reflected=True)

    def __pow__(self, other: typing.Any) -> typing.Any:
        return self._binary_operation(other, "**")

    def __rpow__(self, other: typing.Any) -> typing.Any:
        return self._binary_operation(other, "**", reflected=True)

    def __and__(self, other: typing.Any) -> typing.Any:
        return self._binary_operation(other, "&")

    def __rand__(self, other: typing.Any) -> typing.Any:
        return self._binary_operation(other, "&", reflected=True)

    def __or__(self, other: typing.Any) -> typing.Any:
        return self._binary_operation(other, "|")

    def __ror__(self, other: typing.Any) -> typing.Any:
        return self._binary_operation(other, "|", reflected=True)

    def __xor__(self, other: typing.Any) -> typing.Any:
        return self._binary_operation(other, "^")

    def __rxor__(self, other: typing.Any) -> typing.Any:
        return self._binary_operation(other, "^", reflected=True)

    def __lt__(self, other: typing.Any) -> typing.Any:
        return self._binary_operation(other, "<")

    def __le__(self, other: typing.Any) -> typing.Any:
        return self._binary_operation(other, "<=")

    def __gt__(self, other: typing.Any) -> typing.Any:
        return self._binary_operation(other, ">")

    def __ge__(self, other: typing.Any) -> typing.Any:
        return self._binary_operation(other, ">=")

    def __eq__(self, other: object) -> typing.Any:
        return self._binary_operation(other, "==")

    def __ne__(self, other: object) -> typing.Any:
        return self._binary_operation(other, "!=")

    def __neg__(self) -> typing.Any:
        return self._unary_operation("-")

    def __pos__(self) -> typing.Any:
        return self._unary_operation("+")

    def __abs__(self) -> _DerivedDataNamespace:
        return self._unary_operation("abs")

    def __invert__(self) -> _DerivedDataNamespace:
        return self._unary_operation("~")

    def __bool__(self) -> bool:
        return bool(self.data)

    def __len__(self) -> int:
        return len(self.data)

    def __array__(
        self,
        dtype: np.dtype[typing.Any] | None = None,
        copy: bool | None = None,
    ) -> np.ndarray:
        _unsupported("conversion to a NumPy array")

    def __array_ufunc__(
        self,
        ufunc: np.ufunc,
        method: str,
        *inputs: typing.Any,
        **kwargs: typing.Any,
    ) -> typing.Any:
        if method == "__call__" and not kwargs:
            if all(isinstance(item, _ConsoleDataHandleBase) for item in inputs):
                operation = UfuncOperation.from_ufunc(ufunc)
                if operation is not None:
                    return inputs[0]._calculate(operation, *inputs[1:])
            elif len(inputs) == 2:
                reflected = inputs[0] is not self
                operation = UfuncOperation.from_scalar(
                    ufunc, inputs[0] if reflected else inputs[1], reflected=reflected
                )
                if operation is not None:
                    return self._calculate(operation)
        _unsupported(f"np.{ufunc.__name__} with these arguments")

    def __getitem__(self, key: typing.Any) -> _DerivedDataNamespace:
        if isinstance(key, str):
            return self._calculate(SelectCoordOperation(coord_name=key))
        source = self._console_operand()
        if isinstance(key, dict):
            indexers = key
        else:
            keys = key if isinstance(key, tuple) else (key,)
            dims = source.value.dims
            # Match positional DataArray indexing, including an ellipsis.
            if sum(item is Ellipsis for item in keys) > 1:
                raise IndexError("an index can only have a single ellipsis")
            expanded = []
            for item in keys:
                if item is Ellipsis:
                    expanded.extend([slice(None)] * (len(dims) + 1 - len(keys)))
                else:
                    expanded.append(item)
            if len(expanded) > len(dims):
                raise IndexError("too many indices")
            indexers = dict(zip(dims, expanded, strict=False))
        if _first_console_handle(indexers) is not None:
            _unsupported("indexing with another result")
        return _calculate(self._console_tools, IselOperation(kwargs=indexers), source)

    def qshow(self, *args: typing.Any, **kwargs: typing.Any) -> typing.Any:
        tools = self._console_tools
        if not tools._manager_argument_targets_this_manager(kwargs.get("manager")):
            return self.data.qshow(*args, **kwargs)
        return tools.itool(self, *args, **kwargs)

    def _method(
        self,
        path: tuple[str, ...],
        args: tuple[typing.Any, ...],
        kwargs: dict[str, typing.Any],
    ) -> typing.Any:
        name = path[0]
        source = self._console_operand()
        if _first_console_handle((args, kwargs)) is not None:
            if name == "assign_coords":
                coords = _console_mapping_values(
                    args, kwargs, mapping_kwargs=("coords",)
                )
                if (
                    coords is not None
                    and len(coords) == 1
                    and len(args) + len(kwargs) == 1
                ):
                    coord_name, value = next(iter(coords.items()))
                    if isinstance(value, _ConsoleDataHandleBase):
                        return _calculate(
                            self._console_tools,
                            AssignCoordFromInputOperation(coord_name=coord_name),
                            source,
                            value._console_operand(),
                        )
            _unsupported(".".join(path))
        if name == "coarsen":
            return _ConsoleCoarsenProxy(self._console_tools, source, args, kwargs)
        if name == "compute" and not args and not kwargs:
            return _calculate(self._console_tools, ComputeOperation(), source)
        accessor = name in _ACCESSORS
        operation = _operation(
            ConsoleCall(
                dataarray_method=None if accessor else name,
                accessor_path=path if accessor else (),
                args=args,
                kwargs=kwargs,
                display_code=".".join(path),
                has_extra_tracked_inputs=False,
                receiver_data=source.value,
            )
        )
        return _calculate(self._console_tools, operation, source)

    def __getattr__(self, attr: str) -> typing.Any:
        data = self.data
        data_attr = getattr(data, attr)
        if attr in _ACCESSORS:
            return _ConsoleAccessorProxy(self, data_attr, attr)
        if attr == "T":
            return self._calculate(TransposeOperation())
        if isinstance(data_attr, xr.DataArray):
            if attr in data.coords or attr in data.dims:
                return self[attr]
            _unsupported(attr)
        if not callable(data_attr):
            return data_attr
        if attr in {
            "item",
            "get_axis_num",
            "get_index",
            "identical",
            "equals",
            "broadcast_equals",
        }:
            return data_attr

        @functools.wraps(data_attr)
        def _method(*args: typing.Any, **kwargs: typing.Any) -> typing.Any:
            return self._method((attr,), args, kwargs)

        return _method

    def __dir__(self) -> list[str]:
        names = set(super().__dir__())
        with contextlib.suppress(Exception):
            names.update(dir(self.data))
        return sorted(names)


class ToolNamespace(_ConsoleDataHandleBase):
    """Provenance-aware console handle for one managed ImageTool.

    In the manager console, ``tools[idx]`` accesses a top-level ImageTool, and
    ``tools[idx].children[j]`` accesses a child manager row in tree order. Child rows
    that are ImageTools are also ``ToolNamespace`` handles; child rows that are
    analysis tools are navigable manager-row handles. The handle delegates DataArray
    attributes, methods, operators, and supported ERLab calls to the underlying array
    while preserving provenance for derived results. Use :meth:`snapshot` for an
    editable :class:`xarray.DataArray` and :meth:`replace` to update the window.

    Examples
    --------
    - Build a provenance-backed result:

      >>> tools[0] - tools[1]

    - Update a window and record the calculation:

      >>> tools[0].replace(tools[0] + 1)

    - Edit a copy and send the new values to the same window:

      >>> edited = tools[0].snapshot()
      >>> edited[-1] = 0
      >>> tools[0].replace(edited)

    """

    def __init__(
        self,
        wrapper: _ImageToolWrapper | _ManagedWindowNode,
        tools: ToolsNamespace | None = None,
    ) -> None:
        self._wrapper_ref = weakref.ref(wrapper)
        self._tools = tools if tools is not None else ToolsNamespace(wrapper.manager)

    @property
    def _wrapper(self) -> _ImageToolWrapper | _ManagedWindowNode:
        wrapper = self._wrapper_ref()
        if wrapper:
            return wrapper
        raise LookupError("Parent was destroyed")

    @property
    def tool(self) -> ImageTool:
        """The underlying ImageTool object."""
        return self._wrapper.manager.get_imagetool(self.uid)

    @property
    def window(self) -> ImageTool:
        """The underlying ImageTool window."""
        return self.tool

    @property
    def uid(self) -> str:
        """Manager node UID for this ImageTool row."""
        return self._wrapper.uid

    @property
    def name(self) -> str:
        """Current manager row display name."""
        return self._wrapper.name

    @property
    def kind(self) -> str:
        """Manager row kind."""
        return "ImageTool"

    @property
    def is_imagetool(self) -> bool:
        """Whether this console row handle wraps an ImageTool."""
        return True

    @property
    def data(self) -> xr.DataArray:
        """Current :class:`xarray.DataArray` displayed by the ImageTool."""
        return self.tool.slicer_area.displayed_data

    @data.setter
    def data(self, value: xr.DataArray | _ConsoleDataHandleBase) -> None:
        self.replace(value)

    def replace(self, value: xr.DataArray | _ConsoleDataHandleBase) -> None:
        """Replace the data in this ImageTool and keep the same window.

        .. versionadded:: 3.31.0

        A console result keeps its calculation history and its original inputs.
        A plain :class:`xarray.DataArray` starts a new history with the supplied
        values. The Manager captures lazy values from a plain array and keeps
        their chunk sizes.
        Assigning ``tools[0].data = value`` also calls ``tools[0].replace(value)``.
        """
        area = self.tool.slicer_area
        manager = self._wrapper.manager
        if isinstance(value, _ConsoleDataHandleBase):
            result = value._publication()
            if result is None:
                return
            manager._operations.publish_calculation(
                result._calculation, result.data, destination=self.uid
            )
        else:
            if not isinstance(value, xr.DataArray):
                raise TypeError("Supply a console result or an xarray.DataArray.")
            self._wrapper.replace_with_detached_data(
                checkpoint_data(value), None, replay_source_data=None, materialize=False
            )
            manager._operations.observe(self._wrapper)
        area.sigDataEdited.emit()

    @property
    def children(self) -> _ToolChildren:
        """Child manager rows displayed under this ImageTool in manager tree order."""
        return _ToolChildren(self)

    @property
    def _console_tools(self) -> ToolsNamespace:
        return self._tools

    @property
    def _console_label(self) -> str:
        return self._tools._node_label(self._wrapper, include_name=False)

    def _console_operand(self) -> _ConsoleOperand:
        data = self.data
        operations = self._wrapper.manager._operations
        operations.observe(self._wrapper, displayed_data=data)
        capture = operations.graph.capture(
            self.uid,
            presentation=(
                self._wrapper.display_text.strip(),
                self._wrapper.snapshot_token,
            ),
        )
        return _ConsoleOperand(data, capture)

    def __setitem__(self, key: typing.Any, value: typing.Any) -> None:
        if isinstance(value, _ConsoleDataHandleBase):
            operation = SetItemOperation.from_input(key)
            if operation is None:
                _unsupported("this item assignment")
            self.replace(self._calculate(operation, value))
            return
        operation = SetItemOperation.from_literals(key, value)
        if operation is None:
            _unsupported("this item assignment")
        self.replace(self._calculate(operation))

    def __getattr__(self, attr):  # implicitly wrap methods from ImageToolWrapper
        if hasattr(self._wrapper, attr):
            m = getattr(self._wrapper, attr)
            if callable(m):
                return m
        return super().__getattr__(attr)

    def __repr__(self) -> str:
        label = self._console_label
        if self._wrapper.name:
            label += f": {self._wrapper.name}"
        out = f"{label}\n"
        out += f"  Added: {self._wrapper.added_time_display}\n"
        out += f"  Linked: {self.tool.slicer_area.is_linked}\n"
        return out


class _ManagedToolNamespace:
    """Console handle for a non-ImageTool manager row."""

    def __init__(
        self,
        wrapper: _ManagedWindowNode,
        tools: ToolsNamespace | None = None,
    ) -> None:
        self._wrapper_ref = weakref.ref(wrapper)
        self._tools_ref = weakref.ref(tools) if tools is not None else None

    @property
    def _wrapper(self) -> _ManagedWindowNode:
        wrapper = self._wrapper_ref()
        if wrapper:
            return wrapper
        raise LookupError("Parent was destroyed")

    @property
    def _console_tools(self) -> ToolsNamespace | None:
        if self._tools_ref is None:
            return None
        return self._tools_ref()

    @property
    def window(self) -> QtWidgets.QWidget | None:
        """The underlying managed tool window."""
        return self._wrapper.window

    @property
    def uid(self) -> str:
        """Manager node UID for this tool row."""
        return self._wrapper.uid

    @property
    def name(self) -> str:
        """Current manager row display name."""
        return self._wrapper.name

    @property
    def kind(self) -> str:
        """Manager row kind."""
        return self._wrapper.type_badge_text or "tool"

    @property
    def is_imagetool(self) -> bool:
        """Whether this console row handle wraps an ImageTool."""
        return False

    @property
    def children(self) -> _ToolChildren:
        """Child manager rows displayed under this tool row in manager tree order."""
        return _ToolChildren(self)

    @property
    def data(self) -> xr.DataArray:
        self._raise_not_imagetool()

    def _raise_not_imagetool(self) -> typing.NoReturn:
        tools = self._console_tools
        label = (
            tools._node_label(self._wrapper, include_name=True)
            if tools is not None
            else self.name
        )
        raise TypeError(
            f"{label} is a managed {self.kind} row, not an ImageTool. "
            "Use one of this row's ImageTool children instead."
        )

    def show(self) -> None:
        """Show the managed tool window."""
        self._wrapper.show()

    def hide(self) -> None:
        """Hide the managed tool window."""
        self._wrapper.hide()

    def dispose(self) -> None:
        """Dispose of the managed tool window."""
        self._wrapper.dispose()

    def __getattr__(self, attr: str) -> typing.Any:
        if hasattr(self._wrapper, attr):
            value = getattr(self._wrapper, attr)
            if callable(value):
                return value
        raise AttributeError(attr)

    def __getitem__(self, _key: typing.Any) -> typing.NoReturn:
        self._raise_not_imagetool()

    def __add__(self, _other: typing.Any) -> typing.NoReturn:
        self._raise_not_imagetool()

    def __radd__(self, _other: typing.Any) -> typing.NoReturn:
        self._raise_not_imagetool()

    def __sub__(self, _other: typing.Any) -> typing.NoReturn:
        self._raise_not_imagetool()

    def __rsub__(self, _other: typing.Any) -> typing.NoReturn:
        self._raise_not_imagetool()

    def __mul__(self, _other: typing.Any) -> typing.NoReturn:
        self._raise_not_imagetool()

    def __rmul__(self, _other: typing.Any) -> typing.NoReturn:
        self._raise_not_imagetool()

    def __matmul__(self, _other: typing.Any) -> typing.NoReturn:
        self._raise_not_imagetool()

    def __rmatmul__(self, _other: typing.Any) -> typing.NoReturn:
        self._raise_not_imagetool()

    def __truediv__(self, _other: typing.Any) -> typing.NoReturn:
        self._raise_not_imagetool()

    def __rtruediv__(self, _other: typing.Any) -> typing.NoReturn:
        self._raise_not_imagetool()

    def __floordiv__(self, _other: typing.Any) -> typing.NoReturn:
        self._raise_not_imagetool()

    def __rfloordiv__(self, _other: typing.Any) -> typing.NoReturn:
        self._raise_not_imagetool()

    def __mod__(self, _other: typing.Any) -> typing.NoReturn:
        self._raise_not_imagetool()

    def __rmod__(self, _other: typing.Any) -> typing.NoReturn:
        self._raise_not_imagetool()

    def __pow__(self, _other: typing.Any) -> typing.NoReturn:
        self._raise_not_imagetool()

    def __rpow__(self, _other: typing.Any) -> typing.NoReturn:
        self._raise_not_imagetool()

    def __neg__(self) -> typing.NoReturn:
        self._raise_not_imagetool()

    def __pos__(self) -> typing.NoReturn:
        self._raise_not_imagetool()

    def __abs__(self) -> typing.NoReturn:
        self._raise_not_imagetool()

    def __repr__(self) -> str:
        tools = self._console_tools
        label = (
            tools._node_label(self._wrapper, include_name=True)
            if tools is not None
            else f"{self.kind}: {self.name}"
        )
        out = f"{label}\n"
        out += f"  UID: {self.uid}\n"
        out += f"  Added: {self._wrapper.added_time_display}\n"
        out += f"  Children: {len(self.children)}\n"
        return out


class _ToolChildren:
    def __init__(self, parent: ToolNamespace | _ManagedToolNamespace) -> None:
        self._parent = parent

    def _nodes(self) -> list[_ManagedWindowNode]:
        tools = self._parent._console_tools
        if tools is None:
            return []
        return tools._child_nodes(self._parent._wrapper)

    def _wrap_node(
        self, node: _ImageToolWrapper | _ManagedWindowNode
    ) -> ToolNamespace | _ManagedToolNamespace:
        tools = self._parent._console_tools
        if tools is None:
            raise LookupError("Parent was destroyed")
        return tools._node_handle(node)

    def __getitem__(
        self, index: int | slice
    ) -> (
        ToolNamespace
        | _ManagedToolNamespace
        | list[ToolNamespace | _ManagedToolNamespace]
    ):
        tools = self._parent._console_tools
        if tools is None:
            raise LookupError("Parent was destroyed")
        nodes = self._nodes()
        if isinstance(index, slice):
            return [self._wrap_node(node) for node in nodes[index]]
        return self._wrap_node(nodes[index])

    def __iter__(self):
        tools = self._parent._console_tools
        if tools is None:
            return iter(())
        return (self._wrap_node(node) for node in self._nodes())

    def __len__(self) -> int:
        return len(self._nodes())

    def __repr__(self) -> str:
        tools = self._parent._console_tools
        if tools is None:
            return "No children"
        nodes = self._nodes()
        parent_label = tools._node_label(self._parent._wrapper, include_name=False)
        if not nodes:
            return f"No children for {parent_label}"
        lines = [f"Children for {parent_label}:"]
        self._append_tree_lines(lines, self._parent._wrapper, "")
        return "\n".join(lines)

    def _append_tree_lines(
        self,
        lines: list[str],
        parent: _ImageToolWrapper | _ManagedWindowNode,
        prefix: str,
    ) -> None:
        tools = self._parent._console_tools
        if tools is None:
            return
        nodes = tools._child_nodes(parent)
        for index, node in enumerate(nodes):
            is_last = index == len(nodes) - 1
            connector = "└─ " if is_last else "├─ "
            lines.append(f"{prefix}{connector}[{index}] {tools._tree_node_label(node)}")
            child_prefix = prefix + ("   " if is_last else "│  ")
            self._append_tree_lines(lines, node, child_prefix)


class _DerivedDataNamespace(_ConsoleDataHandleBase):
    """An immutable result and the expression that produced it."""

    def __init__(
        self,
        tools: ToolsNamespace,
        data: xr.DataArray,
        calculation: CapturedCalculation,
    ) -> None:
        self._tools = tools
        self._data = protected_data(data)
        self._calculation = calculation

    @property
    def data(self) -> xr.DataArray:
        return protected_data(self._data)

    @property
    def _console_tools(self) -> ToolsNamespace:
        return self._tools

    def _console_operand(self) -> _ConsoleOperand:
        return _ConsoleOperand(self.data, self._calculation)

    def __repr__(self) -> str:
        return repr(self._data)


class ToolsNamespace:
    """A console interface that represents the ImageToolManager and its tools.

    In the manager console, this namespace can be accessed with the variable ``tools``.
    Integer indexing returns provenance-aware top-level ImageTool handles; selected
    child ImageTools are available through :attr:`selected`, and raw arrays through
    :attr:`selected_data`.

    Examples
    --------
    - Print the list of tools:

      >>> tools

    - Access :class:`ToolNamespace` by index:

      >>> tools[1]

    """

    def __init__(self, manager: ImageToolManager) -> None:
        self._manager_ref = weakref.ref(manager)
        self._shell_ref: weakref.ReferenceType[InteractiveShell] | None = None

    @property
    def _manager(self) -> ImageToolManager:
        """Access the ImageToolManager instance."""
        manager = self._manager_ref()
        if manager:
            return manager
        raise LookupError("Parent was destroyed")

    def checkpoint(self, revision_id: str) -> xr.DataArray:
        """Return an independent copy of a recorded graph input for notebook replay."""
        return self._manager._operations.graph.data(revision_id)

    @property
    def selected_data(self) -> list[xr.DataArray]:
        """Current DataArrays from selected root or child ImageTools."""
        return [
            self._manager.get_imagetool(target).slicer_area.displayed_data
            for target in self._manager._selected_imagetool_targets()
        ]

    @property
    def selected(self) -> list[ToolNamespace]:
        """Provenance-aware handles for selected root or child ImageTools."""
        return [
            ToolNamespace(self._manager._node_for_target(target), self)
            for target in self._manager._selected_imagetool_targets()
        ]

    def __getitem__(self, index: int) -> ToolNamespace | None:
        """Access a top-level ImageTool by manager index."""
        if index not in self._manager._tool_graph.root_wrappers:
            print(f"Tool {index} not found")
            return None

        return ToolNamespace(self._manager._tool_graph.root_wrappers[index], self)

    def _node_handle(
        self, node: _ImageToolWrapper | _ManagedWindowNode
    ) -> ToolNamespace | _ManagedToolNamespace:
        if node.is_imagetool:
            return ToolNamespace(node, self)
        return _ManagedToolNamespace(node, self)

    def _node_path(
        self, node: _ImageToolWrapper | _ManagedWindowNode
    ) -> list[int] | None:
        path = self._manager._tool_graph.node_path(node)
        return None if path is None else list(path)

    def _child_nodes(
        self, node: _ImageToolWrapper | _ManagedWindowNode
    ) -> list[_ManagedWindowNode]:
        nodes: list[_ManagedWindowNode] = []
        for child_uid in node._childtool_indices:
            child = self._manager._tool_graph.nodes.get(child_uid)
            if child is None or child.parent_uid != node.uid:
                continue
            nodes.append(child)
        return nodes

    def _image_parent_node(
        self, node: _ManagedWindowNode
    ) -> _ImageToolWrapper | _ManagedWindowNode | None:
        parent_uid = node.parent_uid
        while parent_uid is not None:
            parent = self._manager._tool_graph.nodes.get(parent_uid)
            if parent is None:
                return None
            if parent.is_imagetool:
                return parent
            parent_uid = parent.parent_uid
        return None

    def _node_label(
        self, node: _ImageToolWrapper | _ManagedWindowNode, *, include_name: bool
    ) -> str:
        path = self._node_path(node)
        display_index = ".".join(str(index) for index in path) if path else node.uid[:8]
        if node.is_imagetool:
            label = f"ImageTool {display_index}"
        else:
            label = f"{self._node_kind(node)} {display_index}"
        if include_name and node.name:
            label += f": {node.name}"
        return label

    def _node_kind(self, node: _ImageToolWrapper | _ManagedWindowNode) -> str:
        if node.is_imagetool:
            return "ImageTool"
        return node.type_badge_text or "tool"

    def _tree_node_label(self, node: _ImageToolWrapper | _ManagedWindowNode) -> str:
        if node.is_imagetool:
            return self._node_label(node, include_name=True)
        label = self._node_kind(node)
        if node.name:
            label += f": {node.name}"
        return label

    def bind_shell(self, shell: InteractiveShell) -> None:
        self._shell_ref = weakref.ref(shell)
        shell.events.register("post_run_cell", self._post_run_cell)

    def unbind_shell(self) -> None:
        if self._shell_ref is None:
            return
        shell = self._shell_ref()
        if shell is not None:
            with contextlib.suppress(KeyError, ValueError):
                shell.events.unregister("post_run_cell", self._post_run_cell)
        self._shell_ref = None

    def _post_run_cell(self, result: ExecutionResult | None = None) -> None:
        if (
            result is not None
            and result.error_before_exec is None
            and result.error_in_exec is None
            and isinstance(result.result, _DerivedDataNamespace)
            and result.result._data.ndim > 0
        ):
            self.itool(result.result)

    def _manager_argument_targets_this_manager(self, value: typing.Any) -> bool:
        if value is False:
            return False
        if value is None or value is True:
            return True
        try:
            target = operator.index(value)
        except TypeError:
            return False
        return target == getattr(self._manager, "manager_index", None)

    def apply(
        self,
        func: Callable[..., typing.Any],
        /,
        *args: typing.Any,
        **kwargs: typing.Any,
    ) -> typing.Any:
        """Record a supported call through a separately imported function.

        .. versionadded:: 3.31.0

        For example, use ``tools.apply(concat, [tools[0], tools[1]], dim="scan")``
        after ``from xarray import concat``. The console alias :func:`xarray.concat`
        also records calls with handles directly.
        """
        return _apply_function(func, args, kwargs)

    def itool(
        self, data: typing.Any, *args: typing.Any, **kwargs: typing.Any
    ) -> typing.Any:
        if not self._manager_argument_targets_this_manager(kwargs.get("manager")):
            return erlab.interactive.itool(_unwrap_console_value(data), *args, **kwargs)
        if not isinstance(data, _ConsoleDataHandleBase):
            if _first_console_handle(data) is not None:
                _unsupported("opening a collection of handles")
            return erlab.interactive.itool(data, *args, **kwargs)
        if args:
            raise TypeError("Specify ImageTool options by keyword.")
        kwargs.pop("manager", None)
        kwargs.pop("execute", None)
        target = kwargs.pop("replace", None)
        if isinstance(target, (tuple, list)):
            (target,) = target
        if isinstance(target, int) and target < 0:
            target = sorted(self._manager._tool_graph.root_wrappers)[target]
        if target is not None and target != self._manager.next_idx:
            node = self._manager._node_for_target(target)
            if not node.is_imagetool:
                raise ValueError("Select an ImageTool to replace.")
            ToolNamespace(node, self).replace(data)
            return None
        if kwargs.get("rad2deg"):
            _unsupported("rad2deg at display time")
        result = data._publication()
        if result is None:
            return None

        def make_window(array: xr.DataArray) -> ImageTool:
            tool = erlab.interactive.itool(
                array, manager=False, execute=False, **kwargs
            )
            if not isinstance(tool, erlab.interactive.imagetool.ImageTool):
                raise TypeError("The result must open in a single ImageTool.")
            return tool

        self._manager._operations.publish_calculation(
            result._calculation, result.data, make_window=make_window
        )
        return None

    def __repr__(self) -> str:
        output = []
        for index, wrapper in self._manager._tool_graph.root_wrappers.items():
            output.append(f"{index}: {wrapper.name}")
        if not output:
            return "No tools"
        return "\n".join(output)


class _JupyterConsoleWidget(qtconsole.inprocess.QtInProcessRichJupyterWidget):
    """A Jupyter console widget for ImageToolManager.

    This widget is derived from qtconsole with some modifications such as:

    - Support for dark mode

    - Custom banner text

    - Lazy kernel initialization, including lazily evaluated namespace injection

    - Automated storing of data from ImageTools with the ``%store`` magic command


    Parameters
    ----------
    parent
        The parent widget for the console.
    namespace
        A dictionary of objects to inject into the console namespace. The keys are the
        names of the objects in the console, and the values are the objects themselves.
        If the value is a string, it is imported as a module upon kernel initialization,
        improving startup time for the ImageToolManager application.

    """

    def __init__(
        self, parent=None, namespace: dict[str, typing.Any] | None = None
    ) -> None:
        super().__init__(parent)
        self.kernel_manager = qtconsole.inprocess.QtInProcessKernelManager()
        self._namespace = namespace
        self._kernel_banner_default: str = ""
        self._kernel_initializing = False
        self._kernel_shutdown_requested = False
        self._erlab_loader_name: str | None = None
        self._erlab_data_dir: str | None = None
        self._erlab_io_hooks_registered = False
        self._tools_namespace: ToolsNamespace | None = None

    def _restore_erlab_io_state(self, *args, **kwargs) -> None:
        erlab.io.set_loader(self._erlab_loader_name)
        erlab.io.set_data_dir(self._erlab_data_dir)

    def _persist_erlab_io_state(self, *args, **kwargs) -> None:
        loader = erlab.io.loaders.current_loader
        self._erlab_loader_name = None if loader is None else loader.name

        data_dir = erlab.io.loaders.current_data_dir
        self._erlab_data_dir = None if data_dir is None else str(data_dir)

    def _register_erlab_io_hooks(self) -> None:
        if self._erlab_io_hooks_registered or not self.kernel_manager.kernel:
            return

        shell = self.kernel_manager.kernel.shell
        shell.events.register("pre_run_cell", self._restore_erlab_io_state)
        shell.events.register("post_run_cell", self._persist_erlab_io_state)
        self._erlab_io_hooks_registered = True
        self._persist_erlab_io_state()

    def initialize_kernel(self) -> None:
        if self._kernel_shutdown_requested:
            return
        if self.kernel_manager.kernel or self._kernel_initializing:
            return
        self._kernel_initializing = True
        try:
            self.kernel_manager.start_kernel()
            self.kernel_client = self.kernel_manager.client()
            self.kernel_client.start_channels()

            super().execute(r"%load_ext storemagic", hidden=True, interactive=False)
            super().execute(
                r"%load_ext erlab.interactive", hidden=True, interactive=False
            )

            if self._namespace is not None:
                resolved_namespace = _resolve_console_namespace(self._namespace)
                self.kernel_manager.kernel.shell.push(resolved_namespace)
                tools_namespace = resolved_namespace.get("tools")
                if isinstance(tools_namespace, ToolsNamespace):
                    self._tools_namespace = tools_namespace
                    tools_namespace.bind_shell(self.kernel_manager.kernel.shell)
                super().execute(
                    r"xr.set_options(keep_attrs=True)",
                    hidden=True,
                    interactive=False,
                )
            self._register_erlab_io_hooks()
        finally:
            self._kernel_initializing = False

    def execute(
        self, source: str | None = None, hidden: bool = False, interactive: bool = False
    ) -> None:
        if self._kernel_shutdown_requested:
            return
        if not self.kernel_manager.kernel and not self._kernel_initializing:
            self.initialize_kernel()
        super().execute(source, hidden=hidden, interactive=interactive)

    def store_data_as(self, node_uid: str, name: str) -> None:
        """Store the data in an ImageTool with IPython to reuse in other scripts."""
        self.initialize_kernel()
        tools = self._tools_namespace
        if tools is None:  # pragma: no cover - manager consoles always inject tools
            return
        node = tools._manager._tool_graph.nodes.get(node_uid)
        if node is None or not node.is_imagetool:
            return
        path = tools._node_path(node)
        if not path:  # pragma: no cover - registered nodes always have tree paths
            return
        tool_expression = f"tools[{path[0]}]"
        tool_expression += "".join(f".children[{child_row}]" for child_row in path[1:])
        store_commands = (
            f"{name} = {tool_expression}.data",
            f"get_ipython().run_line_magic('store', '{name}')",
            f"del {name}",
        )
        self.execute("\n".join(store_commands), hidden=True)

    @QtCore.Slot()
    def shutdown_kernel(self) -> None:
        self._kernel_shutdown_requested = True
        if self.kernel_manager.kernel:
            shell = self.kernel_manager.kernel.shell
            history_thread = getattr(shell.history_manager, "save_thread", None)
            if self._tools_namespace is not None:
                self._tools_namespace.unbind_shell()
                self._tools_namespace = None
            if self._erlab_io_hooks_registered:
                with contextlib.suppress(KeyError, ValueError):
                    shell.events.unregister(
                        "pre_run_cell", self._restore_erlab_io_state
                    )
                with contextlib.suppress(KeyError, ValueError):
                    shell.events.unregister(
                        "post_run_cell", self._persist_erlab_io_state
                    )
                self._erlab_io_hooks_registered = False
            self.kernel_client.stop_channels()
            self.kernel_manager.shutdown_kernel()
            atexit.unregister(shell.atexit_operations)
            if history_thread is not None:
                history_thread.stop()
            try:
                shell.atexit_operations()
            finally:
                shell.__class__.clear_instance()

    def _banner_default(self) -> str:
        banner = super()._banner_default()
        return banner.strip() + f" | ERLabPy {erlab.__version__}\n"

    @property
    def kernel_banner(self) -> str:
        return (
            f"{self._kernel_banner_default}"
            "Drag a row here to insert its tools[...] expression.\n\n"
            "\033[1m* Inspect ImageTools\033[0m\n"
            "  tools                           # List windows and indices\n"
            "  tools[0].data                   # Data displayed in window 0\n"
            "  tools[0].children               # List child rows\n"
            "  tools.selected                  # Selected windows\n"
            "  tools.selected_data             # Selected DataArrays\n"
            "  tools[0].show()                 # Hide with tools[0].hide()\n"
            "\033[1m* Keep calculation history\033[0m\n"
            "  tools[0] - tools[1]             # Open in a new window\n"
            "  result = tools[0] + 1           # Keep a result for later\n"
            "  result.qshow(replace=1)         # Replace window 1\n"
            "  tools[0].replace(tools[0] + 1)  # Add 1 in window 0\n"
            "  tools[0][0, 0] = 0              # Edit one value in a 2D array\n"
            "\033[1m* Edit an independent copy\033[0m\n"
            "  edited = tools[0].snapshot()\n"
            "  edited[-1] = 0                  # Only the copy changes\n"
            "  tools[0].replace(edited)        # Start a new history in window 0\n"
        )

    @kernel_banner.setter
    def kernel_banner(self, value: str) -> None:
        self._kernel_banner_default = value

    def _update_colors(self) -> None:
        """Detect dark mode and update the console colors accordingly."""
        if self.kernel_manager.kernel:
            colors = "linux" if erlab.interactive.colors.is_dark_mode() else "lightbg"
            self.set_default_style(colors)
            self._syntax_style_changed()
            self._style_sheet_changed()
            self._execute(
                f"""
from IPython.core.ultratb import VerboseTB
if getattr(VerboseTB, 'tb_highlight_style', None) is not None:
    VerboseTB.tb_highlight_style = '{self.syntax_style}'
elif getattr(VerboseTB, '_tb_highlight_style', None) is not None:
    VerboseTB._tb_highlight_style = '{self.syntax_style}'
else:
    get_ipython().run_line_magic('colors', '{colors}')
del VerboseTB
""",
                True,
            )  # Adapted from qtconsole.mainwindow.MainWindow.set_syntax_style

    def sizeHint(self) -> QtCore.QSize:
        return QtCore.QSize(300, 186)


class _ImageToolManagerJupyterConsole(QtWidgets.QDockWidget):
    """A dock widget containing the Jupyter console."""

    def __init__(self, manager: ImageToolManager) -> None:
        super().__init__("Console", manager, flags=QtCore.Qt.WindowType.Window)
        tools_namespace = ToolsNamespace(manager)

        self._console_widget = _JupyterConsoleWidget(
            parent=self,
            namespace={
                "np": np,
                "xr": xr,
                "erlab": erlab,
                "eri": erlab.interactive,
                "itool": tools_namespace.itool,
                "tools": tools_namespace,
                "era": "erlab.analysis",
                "eplt": "erlab.plotting",
                "plt": "matplotlib.pyplot",
            },
        )
        qapp = QtWidgets.QApplication.instance()

        if qapp:
            # Shutdown kernel when application quits
            qapp.aboutToQuit.connect(self._console_widget.shutdown_kernel)

        self.setWidget(self._console_widget)
        manager.addDockWidget(QtCore.Qt.DockWidgetArea.BottomDockWidgetArea, self)
        self.setFloating(False)
        self.hide()

        # Start kernel when console is shown
        self._console_widget.installEventFilter(self)

    def _initialize_visible_console(self) -> None:
        if not erlab.interactive.utils.qt_is_valid(self, self._console_widget):
            return
        if self._console_widget._kernel_shutdown_requested:
            return
        self._console_widget.initialize_kernel()
        self._console_widget._update_colors()

    def eventFilter(
        self, obj: QtCore.QObject | None = None, event: QtCore.QEvent | None = None
    ) -> bool:
        if not hasattr(self, "_console_widget") or event is None:
            return False
        if obj is not self._console_widget:
            return super().eventFilter(obj, event)
        if not erlab.interactive.utils.qt_is_valid(self, self._console_widget, event):
            return False
        try:
            event_type = event.type()
        except RuntimeError:
            return False
        if event_type == QtCore.QEvent.Type.Show:
            erlab.interactive.utils.single_shot(
                self._console_widget,
                0,
                self._initialize_visible_console,
                self,
            )
        return super().eventFilter(obj, event)

    def changeEvent(self, evt: QtCore.QEvent | None) -> None:
        if evt is not None and evt.type() == QtCore.QEvent.Type.PaletteChange:
            self._console_widget._update_colors()

        super().changeEvent(evt)
