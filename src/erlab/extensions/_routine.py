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
from concurrent.futures import CancelledError

import dask
import numpy as np
import xarray as xr

from erlab.extensions._api import _invoke_loader, _invoke_routine, _load_script_bytes
from erlab.extensions._models import (
    ExtensionExecutionError,
    ExtensionImportError,
    ExtensionNotFoundError,
)
from erlab.extensions._subprocess import SubprocessWorker, WorkerContext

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
    """Reserve at most two interpreters for concurrent jobs and lazy results."""

    _capacity = 2

    def __init__(self) -> None:
        self._available = threading.Condition()
        self._workers: dict[tuple[WorkerContext, int], SubprocessWorker] = {}
        self._busy: set[tuple[WorkerContext, int]] = set()
        self._owners = 0

    def acquire(self) -> None:
        with self._available:
            self._owners += 1

    def release(self) -> None:
        with self._available:
            self._owners -= 1
            if self._owners or not self._workers:
                return
        # Drain the final jobs without waiting for Python shutdown on the GUI thread.
        threading.Thread(target=self._close_unowned, daemon=True).start()

    def _close_unowned(self) -> None:
        with self._available:
            self._available.wait_for(lambda: not self._busy or self._owners)
            if self._owners:
                return
            workers, self._workers = self._workers, {}
        for worker in workers.values():
            worker.close()

    def _after_fork(self) -> None:
        for worker in self._workers.values():
            worker.disown_after_fork()
        self._available = threading.Condition()
        self._workers.clear()
        self._busy.clear()
        self._owners = 0

    def run(
        self,
        context: WorkerContext,
        function: Callable[..., _T],
        *args: typing.Any,
        cancelled: Callable[[], bool] | None = None,
        independent: bool = False,
    ) -> _T:
        # Blocks of a deferred routine share one interpreter. Independent
        # jobs can use a second one even if their xarray settings match.
        keys = tuple((context, n) for n in range(self._capacity if independent else 1))
        retired = None
        with self._available:
            while len(self._busy) == self._capacity or all(
                k in self._busy for k in keys
            ):
                if cancelled is not None and cancelled():
                    raise CancelledError
                self._available.wait(None if cancelled is None else 0.05)
            # Prefer an idle interpreter with the requested options.
            free = [k for k in keys if k not in self._busy]
            key = next((k for k in free if k in self._workers), free[0])
            worker = self._workers.pop(key, None)
            if worker is None:
                if len(self._workers) == self._capacity:
                    oldest = next(k for k in self._workers if k not in self._busy)
                    retired = self._workers.pop(oldest)
                worker = SubprocessWorker(context)
            self._workers[key] = worker
            self._busy.add(key)
        try:
            if retired is not None:
                retired.close()
            return worker.run(function, *args, cancelled=cancelled)
        finally:
            with self._available:
                self._busy.remove(key)
                self._available.notify_all()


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
    independent: bool = False,
) -> _T:
    # A nested call can reuse this interpreter while its imports still belong to
    # the same context. User code can change the directory or module search path.
    if (
        _worker_context.get(None) == context
        and WorkerContext.capture(context.settings) == context
    ):
        return _run_with_context(context, function, *args)
    return routine_processes.run(
        context, function, *args, cancelled=cancelled, independent=independent
    )


def _evaluate_python(function: Callable[..., _T], defer: bool, *args: typing.Any) -> _T:
    result = function(*args)
    if not isinstance(result, xr.DataArray | xr.Dataset | xr.DataTree):
        return result
    if defer:
        from erlab.extensions._chunks import bind_result

        return typing.cast("_T", bind_result(result, _worker_context.get()))

    # A Dask task can depend on state set by the script in this interpreter.
    # Complete it here, while failure can still reject the whole command.
    if isinstance(result, xr.DataArray):
        from erlab._provenance._checkpoint import (
            checkpoint_data,
            has_deferred_variables,
        )

        if has_deferred_variables(result):
            return typing.cast("_T", checkpoint_data(result))
        return result

    # Multi-variable loaders may share tasks between variables. Persist
    # them together, keeping each variable's own chunks.
    from erlab.extensions._chunks import _variables

    for variable in _variables(result):
        if variable.chunks is None and not variable._in_memory:
            variable.load()
    return typing.cast("_T", result.persist(scheduler="synchronous"))


def run_stored_python(
    settings: ExecutionSettings,
    function: Callable[..., _T],
    /,
    *args: typing.Any,
    defer: bool = False,
) -> _T:
    """Finish managed results in the worker. Standalone calls may stay lazy."""
    return _run_isolated(
        WorkerContext.capture(settings),
        _evaluate_python,
        function,
        defer,
        *args,
        independent=not defer,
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
        independent=True,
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
    source_hash: str | None,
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
    defer: bool = False,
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
        defer=defer,
    )
