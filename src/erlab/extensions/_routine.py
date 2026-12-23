"""Isolate recorded Python and its deferred work in a private interpreter."""

from __future__ import annotations

import contextlib
import contextvars
import copy
import functools
import os
import sys
import threading
import typing

import dask
import numpy as np
import xarray as xr

from erlab.extensions._api import _invoke_loader, _invoke_routine, _load_script_bytes
from erlab.extensions._models import (
    ExtensionExecutionError,
    ExtensionImportError,
    ExtensionNotFoundError,
)
from erlab.extensions._subprocess import SubprocessWorker, WorkerContext, WorkerStopped

if typing.TYPE_CHECKING:
    from collections.abc import Callable, Iterator, Mapping
    from pathlib import Path

    from erlab._provenance._settings import ExecutionSettings
    from erlab.extensions._models import (
        LoadedScript,
        LoaderDescriptor,
        RoutineDescriptor,
    )

_T = typing.TypeVar("_T")
_worker_context: contextvars.ContextVar[WorkerContext] = contextvars.ContextVar(
    "erlab_extension_worker_context"
)


def _run_with_context(
    context: WorkerContext, function: Callable[..., _T], *args: typing.Any
) -> _T:
    # Unpickling a request can import the modules that supply its operands.
    os.chdir(context.directory)
    sys.path[:] = context.search_path
    token = _worker_context.set(context)
    try:
        with (
            xr.set_options(**context.settings.as_dict()),  # noqa: TID251 - private process
            dask.config.set(scheduler="synchronous"),
        ):
            return function(*args)
    finally:
        _worker_context.reset(token)


class RoutineProcesses:
    """Share one settings-isolated interpreter across active Manager sessions."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._admission = threading.Lock()
        self._worker: SubprocessWorker | None = None
        self._owners = 0
        self._context: WorkerContext | None = None

    def acquire(self) -> None:
        with self._lock:
            self._owners += 1

    def release(self) -> None:
        with self._lock:
            self._owners -= 1
            if self._owners or self._worker is None:
                return
        # A worker can still be publishing its last result. Release it after that
        # job drains, without waiting for python shutdown on the GUI thread.
        threading.Thread(target=self._close_unowned, daemon=True).start()

    def _close_unowned(self) -> None:
        with self._admission:
            with self._lock:
                if self._owners:
                    return
            self._retire()

    def _retire(self) -> None:
        with self._lock:
            worker, self._worker = self._worker, None
        if worker is not None:
            worker.close()

    def _after_fork(self) -> None:
        if self._worker is not None:
            self._worker.disown_after_fork()
        self._worker = None
        self._lock = threading.Lock()
        self._admission = threading.Lock()

    def run(
        self,
        context: WorkerContext,
        function: Callable[..., _T],
        *args: typing.Any,
        cancelled: Callable[[], bool] | None = None,
    ) -> _T:
        # Bound queued IPC payloads. The private interpreter also works in
        # daemonic distributed workers and does not need a resource tracker.
        with self._admission:
            if self._context != context:
                self._retire()
                self._context = context
            with self._lock:
                if self._worker is None:
                    self._worker = SubprocessWorker(context)
                worker = self._worker
            try:
                return worker.run(function, *args, cancelled=cancelled)
            except WorkerStopped:
                self._retire()
                raise


routine_processes = RoutineProcesses()


if hasattr(os, "register_at_fork"):
    # Resolve the current owner when the child starts. Its locks and file
    # descriptors belong to the parent process.
    os.register_at_fork(after_in_child=lambda: routine_processes._after_fork())


def _run_isolated(
    context: WorkerContext,
    function: Callable[..., _T],
    *args: typing.Any,
    cancelled: Callable[[], bool] | None = None,
) -> _T:
    # A nested call can reuse this interpreter while its imports still belong to
    # the same context. User code can change the directory or module search path.
    if (
        _worker_context.get(None) == context
        and WorkerContext.capture(context.settings) == context
    ):
        return _run_with_context(context, function, *args)
    return routine_processes.run(context, function, *args, cancelled=cancelled)


def _evaluate_python(function: Callable[..., _T], *args: typing.Any) -> _T:
    result = function(*args)
    if isinstance(result, xr.DataArray | xr.Dataset | xr.DataTree):
        from erlab.extensions._chunks import bind_result

        return typing.cast("_T", bind_result(result, _worker_context.get()))
    return result


def run_stored_python(
    settings: ExecutionSettings, function: Callable[..., _T], /, *args: typing.Any
) -> _T:
    """Keep imports, the call and any deferred Python in the same context."""
    return _run_isolated(
        WorkerContext.capture(settings), _evaluate_python, function, *args
    )


def run_native(
    settings: ExecutionSettings,
    function: Callable[..., _T],
    /,
    *args: typing.Any,
    cancelled: Callable[[], bool] | None = None,
    **kwargs: typing.Any,
) -> _T:
    """Build native arrays with the recorded options and keep their Dask keys."""
    if cancelled is not None:
        # A fit still checks its own timeout. Cancellation stops the process.
        kwargs["cancelled"] = lambda: False
    return _run_isolated(
        WorkerContext.capture(settings),
        functools.partial(function, **kwargs),
        *args,
        cancelled=cancelled,
    )


def _copied_xindexes(data: xr.DataArray) -> dict[typing.Hashable, xr.Index]:
    """Copy each unique xarray index without splitting shared index groups."""
    copies: dict[int, xr.Index] = {}
    indexes: dict[typing.Hashable, xr.Index] = {}
    for name, index in data.xindexes.items():
        index_key = id(index)
        copied = copies.get(index_key)
        if copied is None:
            copied = index.copy(deep=True)
            copies[index_key] = copied
        indexes[name] = copied
    return indexes


def _resident_array(variable: xr.Variable) -> np.ndarray | None:
    # IndexVariable always wraps an in-memory pandas index. Xarray does not
    # report a MultiIndex adapter as in memory on some versions.
    if variable._in_memory or isinstance(variable, xr.IndexVariable):
        values = variable.data
        if isinstance(values, np.ndarray):
            return values
    return None


def _readonly_variable(variable: xr.Variable) -> xr.Variable:
    result = variable.to_base_variable().copy(deep=False)
    if (values := _resident_array(variable)) is not None:
        view = values.view()
        view.flags.writeable = False
        result.data = view
    result.attrs = copy.deepcopy(variable.attrs)
    result.encoding = copy.deepcopy(variable.encoding)
    return result


def _readonly_array(data: xr.DataArray) -> xr.DataArray:
    """Protect NumPy inputs and metadata without reading lazy backends."""
    coordinates = {
        name: _readonly_variable(variable)
        for name, variable in data.coords.variables.items()
    }
    result = xr.DataArray(
        _readonly_variable(data.variable),
        coords=xr.Coordinates(coordinates, indexes=_copied_xindexes(data)),
        name=data.name,
    )
    result.encoding = copy.deepcopy(data.encoding)
    for variable in result.coords.variables.values():
        if (values := _resident_array(variable)) is not None:
            values.flags.writeable = False
    return result


def _detached_routine_output(
    output: xr.DataArray, input_data: xr.DataArray
) -> xr.DataArray:
    """Detach writable result buffers from input and read-only arrays."""
    input_buffers = tuple(
        values
        for variable in (input_data.variable, *input_data.coords.variables.values())
        if (values := _resident_array(variable)) is not None
    )

    def detached(variable: xr.Variable) -> xr.Variable:
        if (values := _resident_array(variable)) is None:
            return variable
        if not values.flags.writeable or any(
            np.may_share_memory(values, source) for source in input_buffers
        ):
            return variable.to_base_variable().copy(data=values.copy(), deep=False)
        return variable

    data = detached(output.variable)
    coords = {
        name: detached(variable) for name, variable in output.coords.variables.items()
    }
    if data is output.variable and all(
        variable is output.coords.variables[name] for name, variable in coords.items()
    ):
        return output
    result = xr.DataArray(
        data,
        coords=xr.Coordinates(coords, indexes=_copied_xindexes(output)),
        name=output.name,
    )
    result.encoding = dict(output.encoding)
    return result


@contextlib.contextmanager
def _loaded_script(
    source: bytes, path: Path, source_hash: str | None
) -> Iterator[LoadedScript]:
    try:
        loaded = _load_script_bytes(source, path, expected_source_hash=source_hash)
    except (KeyboardInterrupt, SystemExit) as error:
        raise ExtensionImportError(
            f"Importing extension {path} stopped with {type(error).__name__}: {error}"
        ) from error
    try:
        yield loaded
    finally:
        # Import each approved snapshot with the settings of this call. Remove
        # the module so cloudpickle sends deferred functions by value.
        sys.modules.pop(loaded.erlab.module.__name__, None)


def _descriptors(
    source: bytes, path: Path, source_hash: str
) -> tuple[tuple[RoutineDescriptor, ...], tuple[LoaderDescriptor, ...]]:
    with _loaded_script(source, path, source_hash) as loaded:
        return (
            tuple(item[0] for item in loaded.erlab.routines.values()),
            tuple(item[0] for item in loaded.erlab.loaders.values()),
        )


def _load(
    source: bytes,
    path: Path,
    source_hash: str,
    loader_id: str,
    file_path: Path,
    parameters: Mapping[str, typing.Any],
) -> xr.DataArray | xr.Dataset | xr.DataTree:
    with _loaded_script(source, path, source_hash) as loaded:
        entry = loaded.erlab.loaders.get(loader_id)
        if entry is None:
            raise ExtensionNotFoundError(f"Loader {loader_id!r} was not found")
        return _invoke_loader(entry[1], loader_id, file_path, parameters)


def _invoke(
    source: bytes,
    path: Path,
    source_hash: str | None,
    routine_id: str,
    parameters: Mapping[str, typing.Any],
    data: xr.DataArray,
) -> xr.DataArray:
    with _loaded_script(source, path, source_hash) as loaded:
        try:
            result = _invoke_routine(
                loaded, _readonly_array(data), routine_id, parameters
            )
            return _detached_routine_output(result, data)
        except (KeyboardInterrupt, SystemExit) as error:
            raise ExtensionExecutionError(f"Routine {routine_id!r} stopped") from error


def run_recorded_routine(
    data: xr.DataArray,
    *,
    source: bytes,
    path: Path,
    source_hash: str | None,
    routine_id: str,
    parameters: Mapping[str, typing.Any],
    settings: ExecutionSettings,
) -> xr.DataArray:
    return run_stored_python(
        settings,
        _invoke,
        source,
        path,
        source_hash,
        routine_id,
        parameters,
        data,
    )
