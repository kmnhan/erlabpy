"""Array encoding and HDF5 payload storage for manager workspaces."""

from __future__ import annotations

import contextlib
import functools
import math
import os
import pathlib
import threading
import typing
import zlib

import h5netcdf
import hdf5plugin
import numpy as np
import xarray as xr
from xarray.backends import BackendArray, CachingFileManager, H5NetCDFStore
from xarray.backends.common import ArrayWriter
from xarray.core import indexing
from xarray.namedarray.utils import is_duck_dask_array

import erlab
from erlab._provenance._checkpoint import FileVersion, _same_variable
from erlab.interactive import _persistence_constants
from erlab.interactive.imagetool.manager._workspace import _store as workspace_store
from erlab.utils import _netcdf

if typing.TYPE_CHECKING:
    from collections.abc import Hashable, Iterable, Iterator, Mapping

    import h5py

    from erlab.interactive._options.schema import WorkspaceCompressionMode
else:
    import lazy_loader as _lazy

    h5py = _lazy.load("h5py")

from erlab.interactive.imagetool.manager._workspace._format import (
    _NETCDF_ENCODING_ATTRS,
    _has_workspace_marker,
    _independent_item_dimension,
    _restore_unlabeled_dims,
    _restore_workspace_dataset_attrs,
    _restore_workspace_serialized_attrs,
    _sanitize_workspace_attr_names,
    _workspace_file_metadata_from_attrs,
    _workspace_schema_uses_immutable_generations,
    _workspace_schema_version_from_attrs,
    _workspace_serializable_attrs,
)

_WORKSPACE_FILE_LOCKS: dict[str, threading.RLock] = {}
_WORKSPACE_FILE_LOCKS_LOCK = threading.Lock()
_WORKSPACE_COMPRESSION_MIN_BYTES = 1 << 20  # 1 MiB
_WORKSPACE_H5PY_WRITE_BLOCK_BYTES = 16 << 20  # 16 MiB


_WORKSPACE_H5PY_DIMENSION_SCALE_ATTRS = frozenset(
    {"CLASS", "NAME", "DIMENSION_LIST", "REFERENCE_LIST"}
)


class WorkspaceWorkerAccessError(RuntimeError):
    """A Dask worker cannot read the workspace document at its shared path."""


def _replace_h5_attrs(target_attrs, attrs: Mapping[typing.Any, typing.Any]) -> None:
    for key in list(target_attrs):
        del target_attrs[key]
    for key, value in _workspace_serializable_attrs(attrs).items():
        target_attrs[key] = value


def _normalized_file_path(path: object) -> str | None:
    """Return an absolute normalized path string for path-like values."""
    if not isinstance(path, (str, bytes, os.PathLike)):
        return None
    try:
        path_str = os.fsdecode(path)
    except TypeError:
        return None
    if not path_str:
        return None
    try:
        return str(pathlib.Path(path_str).resolve())
    except OSError:
        return str(pathlib.Path(path_str).absolute())


def _workspace_file_lock(path: str | os.PathLike[str]) -> threading.RLock:
    target = _normalized_file_path(path)
    if target is None:
        target = os.fsdecode(path)
    with _WORKSPACE_FILE_LOCKS_LOCK:
        lock = _WORKSPACE_FILE_LOCKS.get(target)
        if lock is None:
            lock = threading.RLock()
            _WORKSPACE_FILE_LOCKS[target] = lock
        return lock


@contextlib.contextmanager
def _open_workspace_h5_file_for_read(
    path: str | os.PathLike[str],
) -> Iterator[typing.Any]:
    """Open a workspace for a bounded raw HDF5 read.

    An associated workspace has one manager-owned handle. Reuse that handle so
    metadata and preview reads obey the same lock as lazy reads and saves.
    """
    active_store = workspace_store.WorkspaceStore.active(path)
    if active_store is not None:
        with active_store.read_session() as h5_file:
            with contextlib.suppress(workspace_store.WorkspaceStoreConflictError):
                active_store.require_current_path()
            yield h5_file
        return

    ensure_workspace_hdf5_filters_registered()
    with _workspace_file_lock(path), h5py.File(path, "r") as h5_file:
        yield h5_file


def _workspace_file_identity(
    path: str | os.PathLike[str],
) -> tuple[str, int, int, int, int]:
    target = _normalized_file_path(path)
    if target is None:
        target = os.fsdecode(path)
    try:
        stat_result = os.stat(target)
    except (FileNotFoundError, NotADirectoryError):
        return target, 0, 0, 0, 0
    return (
        target,
        stat_result.st_dev,
        stat_result.st_ino,
        stat_result.st_size,
        stat_result.st_mtime_ns,
    )


def _xarray_source_path(value: object) -> str | None:
    if not isinstance(value, (str, bytes, os.PathLike)):
        return None
    return _normalized_file_path(value)


def dataarray_source_paths(data_array: xr.DataArray) -> tuple[str, ...]:
    """Return normalized file sources referenced by a DataArray and its coords."""
    paths: list[str] = []

    def _append_source(value: object) -> None:
        source = _xarray_source_path(value)
        if source is not None and source not in paths:
            paths.append(source)

    _append_source(data_array.encoding.get("source"))
    for coord in data_array.coords.values():
        _append_source(coord.encoding.get("source"))
    return tuple(paths)


def workspace_write_in_progress(value: xr.DataArray | xr.Dataset) -> bool:
    """Return whether a source workspace is waiting to write or is writing."""
    for variable in _workspace_xarray_variables(value):
        source = _normalized_file_path(variable.encoding.get("source"))
        if source is None:
            continue
        store = workspace_store.WorkspaceStore.active(source)
        if store is not None and store.write_in_progress:
            return True
    return False


def _workspace_xarray_variables(
    value: xr.DataArray | xr.Dataset,
) -> tuple[xr.Variable, ...]:
    if isinstance(value, xr.Dataset):
        return tuple(value.variables.values())
    return (value.variable, *(coord.variable for coord in value.coords.values()))


def _workspace_xarray_source_snapshot(
    value: xr.DataArray | xr.Dataset,
) -> tuple[tuple[xr.Variable, bool, typing.Any], ...]:
    """Return source encodings that can be restored after a failed retarget."""
    return tuple(
        (variable, "source" in variable.encoding, variable.encoding.get("source"))
        for variable in _workspace_xarray_variables(value)
    )


def _restore_workspace_xarray_source_snapshot(
    snapshot: Iterable[tuple[xr.Variable, bool, typing.Any]],
) -> None:
    for variable, had_source, source in reversed(tuple(snapshot)):
        if had_source:
            variable.encoding["source"] = source
        else:
            variable.encoding.pop("source", None)


def retarget_workspace_xarray_sources(
    value: xr.DataArray | xr.Dataset,
    old_workspace_path: str | os.PathLike[str],
    new_workspace_path: str | os.PathLike[str],
) -> None:
    """Update logical workspace provenance without changing data backing."""
    old_path = _normalized_file_path(old_workspace_path)
    new_path = _normalized_file_path(new_workspace_path)
    if old_path is None or new_path is None or old_path == new_path:
        return
    for variable in _workspace_xarray_variables(value):
        if _normalized_file_path(variable.encoding.get("source")) == old_path:
            variable.encoding["source"] = new_path


def set_workspace_xarray_sources(
    value: xr.DataArray | xr.Dataset,
    workspace_path: str | os.PathLike[str],
) -> None:
    """Mark all variables as logically stored in a saved workspace."""
    target = _normalized_file_path(workspace_path)
    if target is None:
        return
    for variable in _workspace_xarray_variables(value):
        variable.encoding["source"] = target


@functools.cache
def ensure_workspace_hdf5_filters_registered() -> None:
    """Register HDF5 filters needed by compressed workspace files."""
    hdf5plugin.register(force=False)


def workspace_compression_mode() -> WorkspaceCompressionMode:

    return erlab.interactive.options.model.io.workspace.compression


def _workspace_blosc2_encoding(
    compression_mode: WorkspaceCompressionMode,
) -> dict[str, typing.Any]:
    if compression_mode == "none":
        return {}

    ensure_workspace_hdf5_filters_registered()
    cname: typing.Literal["blosclz", "zstd"]
    match compression_mode:
        case "blosclz3":
            cname = "blosclz"
            clevel = 3
        case "zstd1":
            cname = "zstd"
            clevel = 1
        case _:
            raise ValueError(f"Unknown workspace compression mode: {compression_mode}")

    return dict(
        hdf5plugin.Blosc2(
            cname=cname,
            clevel=clevel,
            filters=hdf5plugin.Blosc2.SHUFFLE,
        )
    )


def _resolve_workspace_compression_mode(
    *,
    compression_mode: WorkspaceCompressionMode | None,
    compress: bool | None,
) -> WorkspaceCompressionMode:
    if compression_mode is not None:
        return compression_mode
    if compress is False:
        return "none"
    if compress is True:
        return "zstd1"
    return workspace_compression_mode()


def _should_compress_workspace_variable(
    variable: xr.Variable, *, min_bytes: int
) -> bool:
    if variable.dtype.kind not in "iufc":
        return False
    return int(variable.nbytes) >= min_bytes


def _workspace_chunksizes_for_dataarray(
    data_array: xr.DataArray,
) -> tuple[int, ...] | None:
    """Return a valid fixed HDF5 chunk shape for dask-backed workspace data."""
    chunks = data_array.chunks
    # NetCDF adds a character axis for byte strings. Let the writer choose
    # their storage layout. The checkpoint records the Dask chunks separately.
    if chunks is None or data_array.ndim == 0 or data_array.dtype.kind == "S":
        return None

    chunksizes: list[int] = []
    for size, dim_chunks in zip(data_array.shape, chunks, strict=True):
        if size <= 0 or len(dim_chunks) == 0:
            return None
        first = int(dim_chunks[0])
        if first <= 0:
            return None
        chunksizes.append(min(first, int(size)))
    return tuple(chunksizes)


def workspace_dataset_encoding(
    ds: xr.Dataset,
    *,
    min_bytes: int = _WORKSPACE_COMPRESSION_MIN_BYTES,
    compress: bool | None = None,
    compression_mode: WorkspaceCompressionMode | None = None,
) -> dict[Hashable, dict[str, typing.Any]]:
    """Return h5netcdf encodings for workspace data variables."""
    compression_mode = _resolve_workspace_compression_mode(
        compression_mode=compression_mode, compress=compress
    )
    compression_encoding = _workspace_blosc2_encoding(compression_mode)

    encoding: dict[Hashable, dict[str, typing.Any]] = {}
    for name, data_array in ds.data_vars.items():
        var_encoding: dict[str, typing.Any] = {}
        chunksizes = _workspace_chunksizes_for_dataarray(data_array)
        if chunksizes is not None:
            var_encoding["chunksizes"] = chunksizes
        if compression_encoding and _should_compress_workspace_variable(
            data_array.variable, min_bytes=min_bytes
        ):
            var_encoding.update(compression_encoding)
        if var_encoding:
            encoding[name] = var_encoding
    return encoding


class WorkspaceFileManager(CachingFileManager):
    """xarray file manager for one workspace payload.

    Associated workspaces acquire the manager-owned HDF5 handle. Other local
    readers keep xarray's cache until a store adopts and closes it. Serialized
    workers use bounded handles.
    """

    _base_del = CachingFileManager.__del__

    def __init__(
        self,
        path: str | os.PathLike[str],
        *,
        object_id: str | None = None,
        group_path: str | None = None,
    ) -> None:
        self._store: workspace_store.WorkspaceStore | None = None
        self._object_id: str | None = None
        self._group_path = None if group_path is None else f"/{group_path.strip('/')}"
        self._store_lease_released = True
        self._netcdf_file: h5netcdf.File | None = None
        self._direct_read_datasets: dict[str, h5py.Dataset | None] = {}
        self._store_handle_generation = -1
        self._serialized_worker = False
        self._workspace_id: str | None = None
        target = _normalized_file_path(path)
        if target is None:
            target = os.fsdecode(path)
        self._process_id = os.getpid()
        self.workspace_path = target
        self.reader_path = target
        self._object_id = object_id
        ensure_workspace_hdf5_filters_registered()
        cache_key = (
            "erlab-workspace-reader",
            *_workspace_file_identity(target),
            "r",
        )
        super().__init__(
            h5netcdf.File,
            target,
            mode="r",
            kwargs={
                "invalid_netcdf": None,
                "phony_dims": "access",
                "decode_vlen_strings": True,
                "locking": "best-effort",
            },
            # Cache cleanup must use the same lock as complete standalone reads.
            # xarray finalizers take this lock before calling close().
            lock=_workspace_file_lock(target),
            manager_id=cache_key,
        )
        store = workspace_store.WorkspaceStore.register_path_reader(target, self)
        if store is not None:
            self._attach_store(store)

    def _attach_store(self, store: workspace_store.WorkspaceStore) -> None:
        """Attach this reader to the store that now owns its path."""
        # Standalone reads release the path lock before using the store lock.
        # Publish attachment and reader ownership under both locks.
        with store.lock, _workspace_file_lock(self.reader_path):
            if self._store is store:
                return
            if self._store is not None:
                raise RuntimeError("Workspace reader is already attached to a store")
            if store.closed:
                raise RuntimeError("Workspace store closed before reader attachment")
            super().close(needs_lock=False)
            self._store = store
            self._workspace_id = store.workspace_id
            store.register_reader(self)
            if self._object_id is not None:
                store.acquire_object(self._object_id)
                self._store_lease_released = False

    def _check_process(self) -> None:
        if self._process_id != os.getpid():
            raise RuntimeError(
                "Workspace readers cannot be inherited across fork; "
                "use a same-process Dask scheduler"
            )

    @property
    def legacy_group_path(self) -> str | None:
        """Return the group needed by a pre-generation lazy reader."""
        if self._object_id is not None:
            return None
        first_component = (self._group_path or "/").strip("/").partition("/")[0]
        if first_component.startswith("__itws_"):
            return None
        return self._group_path

    def _rebind_legacy_group_to_object(self, object_id: str) -> None:
        """Retarget an unchanged legacy reader to its immutable payload object."""
        store = self._store
        if store is None:
            raise RuntimeError("Workspace reader is not attached to a store")
        with store.lock:
            if self._object_id is not None:
                if self._object_id == object_id:
                    return
                raise RuntimeError("Workspace reader already uses another object")
            self._close_store_wrapper()
            store.acquire_object(object_id)
            self._object_id = object_id
            self._group_path = store.object_path(object_id)
            self._store_lease_released = False

    def _active_netcdf_file(self) -> h5netcdf.File:
        store = self._store
        if store is None:
            raise RuntimeError("Workspace has no active store")
        if (
            self._netcdf_file is None
            or self._store_handle_generation != store.handle_generation
        ):
            with contextlib.suppress(Exception):
                self._close_store_wrapper()
            self._netcdf_file = h5netcdf.File(
                store.read_h5_file,
                mode="r",
                invalid_netcdf=True,
                phony_dims="access",
                decode_vlen_strings=True,
                locking="best-effort",
            )
            self._store_handle_generation = store.handle_generation
        return self._netcdf_file

    def _direct_read_dataset(
        self, variable_name: str, variable: h5netcdf.Variable
    ) -> h5py.Dataset | None:
        """Cache numeric read eligibility while the store read session is held.

        Immutable payloads with fixed, matching physical and netCDF dimensions
        need neither netCDF padding nor type conversion. Other variables retain
        h5netcdf's selection semantics. Closing the wrapper clears both positive
        and negative decisions before the handle or payload binding changes.
        """
        store = self._store
        if store is None or self._object_id is None:
            return None
        if variable_name not in self._direct_read_datasets:
            # h5netcdf can expose a name different from the physical HDF5 name.
            dataset = variable._h5ds
            dtype = dataset.dtype
            self._direct_read_datasets[variable_name] = (
                dataset
                if (
                    dtype.kind in "iuf"
                    and dtype.metadata is None
                    and dataset.shape == dataset.maxshape == variable.shape
                    and all(
                        not variable._parent._all_dimensions[dim].isunlimited()
                        for dim in variable.dimensions
                    )
                )
                else None
            )
        return self._direct_read_datasets[variable_name]

    def _read_bounded_variable(self, variable_name: str, key: typing.Any) -> typing.Any:
        """Read one array selection through a worker-owned file handle."""

        def _read() -> typing.Any:
            ensure_workspace_hdf5_filters_registered()
            with h5netcdf.File(
                self.reader_path,
                mode="r",
                invalid_netcdf=True,
                phony_dims="access",
                decode_vlen_strings=True,
                locking="best-effort",
            ) as netcdf_file:
                workspace_id = netcdf_file.attrs.get(
                    _persistence_constants.WORKSPACE_ID_ATTR
                )
                if isinstance(workspace_id, bytes):
                    workspace_id = workspace_id.decode()
                if (
                    self._workspace_id is not None
                    and workspace_id != self._workspace_id
                ):
                    raise workspace_store.WorkspaceStoreConflictError(
                        "Workspace file identity changed before a Dask chunk read: "
                        f"{self.reader_path}"
                    )
                group: typing.Any = netcdf_file
                for part in (self._group_path or "/").strip("/").split("/"):
                    if part:
                        group = group.groups[part]
                variable = group.variables[variable_name]
                _restore_workspace_dimension_scale(variable_name, variable)
                return variable[key]

        try:
            return workspace_store._wait_for_hdf5_access(_read)
        except (FileNotFoundError, PermissionError) as exc:
            raise WorkspaceWorkerAccessError(
                "A Dask worker cannot read the workspace file. The workspace "
                "path must identify the same readable file on every worker: "
                f"{self.reader_path}"
            ) from exc

    def _close_store_wrapper(self) -> None:
        self._direct_read_datasets.clear()
        netcdf_file = self._netcdf_file
        self._netcdf_file = None
        self._store_handle_generation = -1
        if netcdf_file is not None:
            netcdf_file.close()

    def _remember_workspace_id(self, netcdf_file: h5netcdf.File) -> None:
        if self._workspace_id is not None:
            return
        workspace_id = netcdf_file.attrs.get(_persistence_constants.WORKSPACE_ID_ATTR)
        if isinstance(workspace_id, bytes):
            workspace_id = workspace_id.decode()
        if isinstance(workspace_id, str) and workspace_id:
            self._workspace_id = workspace_id

    def acquire(self, needs_lock: bool = True) -> typing.Any:
        self._check_process()
        if self._serialized_worker:
            raise RuntimeError(
                "Serialized workspace readers support array selections only"
            )
        if self._store is not None:
            if needs_lock:
                with self._store.read_session(allow_during_write=True):
                    return self._active_netcdf_file()
            return self._active_netcdf_file()
        netcdf_file = super().acquire(needs_lock)
        self._remember_workspace_id(netcdf_file)
        return netcdf_file

    @contextlib.contextmanager
    def acquire_context(self, needs_lock: bool = True) -> Iterator[typing.Any]:
        self._check_process()
        if self._serialized_worker:
            raise RuntimeError(
                "Serialized workspace readers support array selections only"
            )
        if self._store is not None:
            if needs_lock:
                with self._store.read_session(allow_during_write=True):
                    yield self._active_netcdf_file()
            else:
                yield self._active_netcdf_file()
            return
        with super().acquire_context(needs_lock) as file:
            self._remember_workspace_id(file)
            yield file

    @contextlib.contextmanager
    def read_session(self, *, allow_during_write: bool = False) -> Iterator[typing.Any]:
        """Keep HDF5 wrappers stable until a complete read finishes."""
        self._check_process()
        store = self._store
        if store is None:
            with _workspace_file_lock(self.reader_path):
                store = self._store
                if store is None:
                    with self.acquire_context() as file:
                        yield file
                    return
        with store.read_session(allow_during_write=allow_during_write):
            yield self._active_netcdf_file()

    def close(self, needs_lock: bool = True) -> None:
        if self._serialized_worker or self._process_id != os.getpid():
            return
        store = self._store
        if store is None:
            with _workspace_file_lock(self.reader_path):
                store = self._store
                if store is None:
                    super().close(needs_lock)
                    return
        if needs_lock:
            with store.lock:
                self._close_store_wrapper()
        else:
            self._close_store_wrapper()

    def __getstate__(self) -> typing.Any:
        self._check_process()
        store = self._store
        reader_path = self.reader_path if store is None else str(store.path)
        workspace_path = self.workspace_path if store is None else reader_path
        workspace_id = self._workspace_id if store is None else store.workspace_id
        pin_store = store
        if pin_store is None:
            active_store = workspace_store.WorkspaceStore.active(reader_path)
            if active_store is not None and (
                workspace_id is None or active_store.workspace_id == workspace_id
            ):
                pin_store = active_store
        if pin_store is None:
            workspace_store.WorkspaceStore.pin_serialized_reader(
                workspace_id=workspace_id,
                path=reader_path,
                object_id=self._object_id,
                legacy_group_path=self.legacy_group_path,
            )
        else:
            pin_store.pin_serialized_reader_reference(
                object_id=self._object_id,
                legacy_group_path=self.legacy_group_path,
            )
        return (
            "erlab-workspace-bounded-reader-v1",
            workspace_path,
            reader_path,
            workspace_id,
            self._object_id,
            self._group_path,
        )

    def __setstate__(self, state: typing.Any) -> None:
        (
            marker,
            self.workspace_path,
            self.reader_path,
            self._workspace_id,
            self._object_id,
            self._group_path,
        ) = state
        if marker != "erlab-workspace-bounded-reader-v1":
            raise ValueError("Unsupported serialized workspace reader")
        self._process_id = os.getpid()
        self._store = None
        self._store_lease_released = True
        self._netcdf_file = None
        self._store_handle_generation = -1
        self._serialized_worker = True
        self._direct_read_datasets = {}

    def __dask_tokenize__(self) -> tuple[str, str, str | None, str | None]:
        store = self._store
        store_identity = None if store is None else store.workspace_id
        return (
            type(self).__name__,
            (self._workspace_id if store is None else store.workspace_id)
            or self.workspace_path,
            self._object_id or store_identity,
            self._group_path,
        )

    def _release_store_lease(self) -> None:
        store = getattr(self, "_store", None)
        object_id = getattr(self, "_object_id", None)
        if (
            store is not None
            and object_id is not None
            and not getattr(self, "_store_lease_released", True)
        ):
            self._store_lease_released = True
            store.release_object(object_id)

    def __del__(self) -> None:
        with contextlib.suppress(Exception):
            store = getattr(self, "_store", None)
            if store is not None:
                with store.lock:
                    self._close_store_wrapper()
                    store.unregister_reader(self)
                    self._release_store_lease()
            else:
                workspace_path = getattr(self, "workspace_path", None)
                if workspace_path is not None:
                    workspace_store.WorkspaceStore.unregister_path_reader(
                        workspace_path,
                        self,
                    )
        if not getattr(self, "_serialized_worker", False) and hasattr(
            self, "_ref_counter"
        ):
            self._base_del()


class _WorkspaceBackendArray(BackendArray):
    """Use bounded file handles after a workspace array is serialized."""

    def __init__(
        self,
        variable_name: str,
        datastore: _WorkspaceH5NetCDFStore,
        *,
        shape: tuple[int, ...],
        dtype: np.dtype,
    ) -> None:
        self.variable_name = variable_name
        self.datastore = datastore
        self.shape = shape
        self.dtype = dtype

    def __getitem__(self, key: typing.Any) -> typing.Any:
        return indexing.explicit_indexing_adapter(
            key,
            self.shape,
            indexing.IndexingSupport.OUTER_1VECTOR,
            self._getitem,
        )

    def _getitem(self, key: typing.Any) -> typing.Any:
        manager = self.datastore._manager
        if manager._serialized_worker:
            return manager._read_bounded_variable(self.variable_name, key)
        with manager.read_session(allow_during_write=True):
            array = self.datastore._acquire(needs_lock=False).variables[
                self.variable_name
            ]
            _restore_workspace_dimension_scale(self.variable_name, array)
            dataset = manager._direct_read_dataset(self.variable_name, array)
            if dataset is not None and all(
                type(part) is int
                or isinstance(part, np.integer)
                or (isinstance(part, slice) and (part.step is None or part.step > 0))
                for part in (key if isinstance(key, tuple) else (key,))
            ):
                return dataset[key]
            return array[key]


class _WorkspaceH5NetCDFStore(H5NetCDFStore):
    """Build workspace arrays with a process-safe read boundary."""

    _manager: WorkspaceFileManager

    def __init__(
        self,
        manager: WorkspaceFileManager,
        group: str | None = None,
        mode: str | None = None,
        lock: typing.Any = False,
        autoclose: bool = False,
    ) -> None:
        with manager.read_session():
            super().__init__(
                manager,
                group=group,
                mode=mode,
                lock=lock,
                autoclose=autoclose,
            )

    def _acquire(self, needs_lock: bool = True) -> typing.Any:
        self._group = self._manager._group_path
        return super()._acquire(needs_lock)

    def __dask_tokenize__(
        self,
    ) -> tuple[str, tuple[str, str, str | None, str | None]]:
        """Return a stable token without serializing the workspace reader."""
        return type(self).__name__, self._manager.__dask_tokenize__()

    def get_variables(self) -> typing.Any:
        with self._manager.read_session():
            return super().get_variables()

    def get_attrs(self) -> typing.Any:
        with self._manager.read_session():
            return super().get_attrs()

    def get_dimensions(self) -> typing.Any:
        with self._manager.read_session():
            return super().get_dimensions()

    def get_parent_dimensions(self) -> typing.Any:
        with self._manager.read_session():
            return super().get_parent_dimensions()

    def get_encoding(self) -> typing.Any:
        with self._manager.read_session():
            return super().get_encoding()

    def open_store_variable(self, name: str, var: typing.Any) -> xr.Variable:
        _restore_workspace_dimension_scale(name, var)
        variable = super().open_store_variable(name, var)
        # h5netcdf unwraps one-element attributes even on variables written
        # directly with h5py. Recover the stored shape before CF decoding.
        if variable.attrs and _native_variable_attrs(var._h5ds):
            attrs = var._h5ds.attrs
            for key, value in variable.attrs.items():
                if np.isscalar(value) and attrs.get_id(key).shape == (1,):
                    variable.attrs[key] = attrs[key]
        data = indexing.LazilyIndexedArray(
            _WorkspaceBackendArray(
                name,
                self,
                shape=variable.shape,
                dtype=variable.dtype,
            )
        )
        return xr.Variable(
            variable.dims,
            data,
            attrs=variable.attrs,
            encoding=variable.encoding,
        )


def _iter_h5netcdf_group_paths(group: object, path: str = "/") -> Iterator[str]:
    yield path
    groups = getattr(group, "groups", {})
    for name, child in groups.items():
        child_path = f"/{name}" if path == "/" else f"{path}/{name}"
        yield from _iter_h5netcdf_group_paths(child, child_path)


def _open_workspace_dataset_from_manager(
    file_manager: WorkspaceFileManager,
    group: str,
    *,
    chunks: typing.Any,
    cache: bool | None = None,
) -> xr.Dataset:
    try:
        store = _WorkspaceH5NetCDFStore(
            file_manager,
            group=group,
            mode="r",
            autoclose=False,
        )
        if chunks is None:
            ds = xr.open_dataset(store, cache=cache)
        else:
            ds = xr.open_dataset(store, chunks=chunks, cache=cache)
    finally:
        file_manager.close()
    for variable in ds.variables.values():
        variable.encoding["source"] = file_manager.workspace_path
    return ds


def open_workspace_dataset(
    path: str | os.PathLike[str],
    group: str,
    *,
    chunks: typing.Any,
    cache: bool | None = None,
) -> xr.Dataset:
    """Open a workspace group through the manager-owned file manager."""
    target = _normalized_file_path(path)
    if target is None:
        target = os.fsdecode(path)
    group_parts = group.strip("/").split("/")
    object_id = (
        group_parts[1]
        if len(group_parts) >= 2
        and group_parts[0] == _persistence_constants.WORKSPACE_OBJECTS_GROUP
        else None
    )
    return _open_workspace_dataset_from_manager(
        WorkspaceFileManager(target, object_id=object_id, group_path=group),
        group,
        chunks=chunks,
        cache=cache,
    )


def open_workspace_datatree(
    path: str | os.PathLike[str], *, chunks: typing.Any
) -> xr.DataTree:
    """Open a workspace tree through the manager-owned file manager."""
    target = _normalized_file_path(path)
    if target is None:
        target = os.fsdecode(path)
    file_manager = WorkspaceFileManager(target)
    try:
        with file_manager.read_session() as h5_file:
            group_paths = tuple(_iter_h5netcdf_group_paths(h5_file))
    finally:
        file_manager.close()

    groups: dict[str, xr.Dataset] = {}
    try:
        for group_path in group_paths:
            groups[group_path] = open_workspace_dataset(
                target, group_path, chunks=chunks
            )
        tree = xr.DataTree.from_dict(groups)
    except Exception:
        for ds in groups.values():
            ds.close()
        raise

    for group_path, ds in groups.items():
        tree[group_path].set_close(ds.close)
    return tree


def _h5_path_exists(h5_file, path: str) -> bool:
    stripped = path.strip("/")
    return stripped == "" or stripped in h5_file


def _delete_h5_path(h5_file, path: str) -> None:
    stripped = path.strip("/")
    if stripped and stripped in h5_file:
        del h5_file[stripped]


def _ensure_h5_parent_group(h5_file, path: str):
    parent = h5_file
    parts = [part for part in path.strip("/").split("/") if part]
    for part in parts[:-1]:
        parent = parent.require_group(part)
    return parent


def _native_variable_attrs(dataset: h5py.Dataset) -> bool:
    """Identify direct h5py writes from the physical scan, including hard links."""
    # The native writer puts dimension IDs only on scales. h5netcdf also
    # puts the first dimension ID on the data variable. Its scalars use a
    # one-element dataspace, indistinguishable from a vector in old netCDF.
    group = dataset.parent
    for name in (
        _persistence_constants.ITOOL_DATA_NAME,
        _persistence_constants.SAVED_TOOL_DATA_NAME,
    ):
        if name in group:
            data = group[name]
            # A netCDF placeholder has no first dimension ID. Its report
            # variables still use the netCDF scalar attribute convention.
            if (
                name == _persistence_constants.SAVED_TOOL_DATA_NAME
                and data.shape == (0,)
                and _persistence_constants.SAVED_TOOL_DATA_REFERENCE_DIM in group
            ):
                return False
            return (
                "_Netcdf4Coordinates" in data.attrs
                and "_Netcdf4Dimid" not in data.attrs
            )
    return False


def _h5py_attrs_to_dict(
    attrs: typing.Any,
    *,
    exclude: Iterable[typing.Hashable] = (),
    restore: bool = True,
    variable: h5py.Dataset | None = None,
) -> dict[typing.Hashable, typing.Any]:
    excluded = set(exclude)
    out: dict[typing.Hashable, typing.Any] = {}
    for key in attrs:
        if key in excluded:
            continue
        value = attrs[key]
        if (
            isinstance(value, np.ndarray)
            and value.shape == (1,)
            and (variable is None or not _native_variable_attrs(variable))
        ):
            value = value[0]
        if isinstance(value, bytes):
            value = value.decode()
        out[key] = value
    return _restore_workspace_serialized_attrs(out) if restore else out


def _read_workspace_header(
    fname: str | os.PathLike[str],
) -> tuple[
    dict[typing.Hashable, typing.Any], workspace_store._WorkspaceGeneration | None
]:
    """Read the document header and its exact validated generation together."""
    ensure_workspace_hdf5_filters_registered()
    with _open_workspace_h5_file_for_read(fname) as h5_file:
        if not _has_workspace_marker(h5_file.attrs):
            raise ValueError("Not a valid workspace file")
        attrs = _h5py_attrs_to_dict(h5_file.attrs)
        generation = None
        if _workspace_schema_uses_immutable_generations(
            _workspace_schema_version_from_attrs(attrs)
        ):
            generation = workspace_store.WorkspaceStore.read_generation(h5_file)
        return attrs, generation


def _read_workspace_metadata(
    fname: str | os.PathLike[str],
) -> tuple[int, dict[str, typing.Any] | None]:
    attrs, generation = _read_workspace_header(fname)
    if generation is None:
        return _workspace_file_metadata_from_attrs(attrs)
    # Recovery can select the released generation that preceded migration.
    return generation.manifest["schema_version"], generation.manifest


def _workspace_h5py_dataset_storage_supported(dataset: typing.Any) -> bool:
    return dataset.dtype.kind in "biufcS" or (
        dataset.dtype.kind == "O" and h5py.check_string_dtype(dataset.dtype) is not None
    )


def _workspace_h5py_coord_dims_fit(
    coord: xr.DataArray, data_array: xr.DataArray
) -> bool:
    return all(
        dim in data_array.sizes and coord.sizes[dim] == data_array.sizes[dim]
        for dim in coord.dims
    )


def _workspace_h5py_variable_payload(
    variable: xr.Variable, name: typing.Hashable
) -> tuple[typing.Any, dict[typing.Hashable, typing.Any], typing.Any] | None:
    if variable.dtype.kind in "biufcS":
        return variable, dict(variable.attrs), None
    if not variable._in_memory:
        return None
    try:
        if variable.dtype.kind == "M":
            variable = xr.coders.CFDatetimeCoder().encode(variable, name=str(name))
        elif variable.dtype.kind == "m":
            variable = xr.coders.CFTimedeltaCoder().encode(variable, name=str(name))
    except Exception:
        return None

    data = np.asarray(variable.data)
    dtype = None
    if data.dtype.kind == "U":
        data = data.astype(object)
        dtype = h5py.string_dtype(encoding="utf-8")
    elif data.dtype.kind not in "biufcS":
        return None
    return data, dict(variable.attrs), dtype


def _workspace_h5py_dataarray_can_write(data_array: xr.DataArray) -> bool:
    if data_array.chunks is not None:
        return False
    return (
        _workspace_h5py_variable_payload(data_array.variable, data_array.name)
        is not None
    )


def _workspace_h5py_read_values(dataset: typing.Any) -> typing.Any:
    string_info = h5py.check_string_dtype(dataset.dtype)
    if dataset.dtype.kind == "O" and string_info is not None:
        values = np.asarray(dataset.asstr()[()])
        if values.dtype.kind == "O":
            values = values.astype(str)
        return values
    return np.asarray(dataset[()])


def _workspace_h5py_decode_coord_variable(
    variable: xr.Variable, name: str
) -> xr.Variable | None:
    attrs = variable.attrs
    dtype_attr = attrs.get("dtype")
    units_attr = attrs.get("units")
    calendar_attr = attrs.get("calendar")
    try:
        if isinstance(dtype_attr, str) and dtype_attr.startswith("timedelta64["):
            return xr.coders.CFTimedeltaCoder().decode(variable, name=name)
        if (
            isinstance(units_attr, str)
            and isinstance(calendar_attr, str)
            and " since " in units_attr
        ):
            return xr.coders.CFDatetimeCoder().decode(variable, name=name)
    except Exception:
        return None
    return variable


def _workspace_h5py_dataset_variable(
    dataset: typing.Any,
    dims: tuple[str, ...],
    *,
    name: str,
    exclude_attrs: Iterable[typing.Hashable],
) -> xr.Variable | None:
    if not _workspace_h5py_dataset_storage_supported(dataset):
        return None
    variable = xr.Variable(
        dims,
        _workspace_h5py_read_values(dataset),
        _h5py_attrs_to_dict(
            dataset.attrs, exclude=exclude_attrs, restore=False, variable=dataset
        ),
    )
    # Decode dates written by the storage backend before restoring user units.
    decoded = _workspace_h5py_decode_coord_variable(variable, name)
    if decoded is not None:
        decoded.attrs = _restore_workspace_serialized_attrs(decoded.attrs)
    return decoded


def _workspace_h5py_create_kwargs(
    encoding: Mapping[str, typing.Any] | None,
) -> dict[str, typing.Any]:
    if encoding is None:
        return {}
    kwargs: dict[str, typing.Any] = {}
    if "chunksizes" in encoding:
        kwargs["chunks"] = encoding["chunksizes"]
    for key in ("compression", "compression_opts", "shuffle", "fletcher32"):
        if key in encoding:
            kwargs[key] = encoding[key]
    return kwargs


def _workspace_h5py_attr_text(value: typing.Any) -> str | None:
    if isinstance(value, bytes):
        return value.decode()
    if hasattr(value, "decode"):
        decoded = value.decode()
        return str(decoded)
    if isinstance(value, str):
        return value
    return None


def _workspace_h5py_dataset_is_dimension_scale(dataset: typing.Any) -> bool:
    return _workspace_h5py_attr_text(dataset.attrs.get("CLASS")) == "DIMENSION_SCALE"


def _restore_workspace_dimension_scale(name: str, variable: h5netcdf.Variable) -> None:
    """Restore saved scale axes without synthetic dimension IDs."""
    dimensions = variable._parent._all_dimensions
    if name not in dimensions or not any(
        dimensions[dim]._phony for dim in variable.dimensions
    ):
        return
    dataset = variable._h5ds
    if not _workspace_h5py_dataset_is_dimension_scale(dataset):
        return
    coordinate_ids = dataset.attrs.get("_Netcdf4Coordinates")
    if coordinate_ids is None:
        return
    # Synthetic dimensions have ID False, which collides with saved ID 0.
    # Correct this handle's cache before decoding or reading a scale. Reopened
    # handles need the same correction, including for character-array coordinates.
    dimension_names = {
        dimension._dimid: dim_name
        for dim_name, dimension in dimensions.items()
        if not dimension._phony
    }
    variable._dimensions = tuple(dimension_names[dim_id] for dim_id in coordinate_ids)


def _workspace_h5py_type_contains_reference(type_id: typing.Any) -> bool:
    type_class = type_id.get_class()
    if type_class == h5py.h5t.REFERENCE:
        return True
    if type_class in {h5py.h5t.ARRAY, h5py.h5t.VLEN}:
        super_type = type_id.get_super()
        try:
            return _workspace_h5py_type_contains_reference(super_type)
        finally:
            super_type.close()
    if type_class == h5py.h5t.COMPOUND:
        for index in range(type_id.get_nmembers()):
            member_type = type_id.get_member_type(index)
            try:
                if _workspace_h5py_type_contains_reference(member_type):
                    return True
            finally:
                member_type.close()
    return False


def _workspace_h5py_attr_contains_reference(
    source_attrs: typing.Any, key: typing.Hashable
) -> bool:
    attr_id = source_attrs.get_id(key)
    type_id = attr_id.get_type()
    try:
        return _workspace_h5py_type_contains_reference(type_id)
    finally:
        type_id.close()
        attr_id.close()


def _workspace_h5py_copy_regular_attrs(
    source_attrs: typing.Any,
    target_attrs: typing.Any,
    *,
    skip_dimension_scale_attrs: bool,
) -> None:
    for key, value in source_attrs.items():
        if skip_dimension_scale_attrs and key in _WORKSPACE_H5PY_DIMENSION_SCALE_ATTRS:
            continue
        if _workspace_h5py_attr_contains_reference(source_attrs, key):
            continue
        target_attrs[key] = value


def _workspace_h5py_rebuild_dimension_scales(
    source_group: typing.Any,
    target_group: typing.Any,
) -> None:
    _workspace_h5py_copy_regular_attrs(
        source_group.attrs,
        target_group.attrs,
        skip_dimension_scale_attrs=False,
    )
    scales_by_id: dict[int, typing.Any] = {}
    for name, source_obj in source_group.items():
        target_obj = target_group[name]
        if isinstance(source_obj, h5py.Group):
            _workspace_h5py_rebuild_dimension_scales(source_obj, target_obj)
            continue
        if not isinstance(source_obj, h5py.Dataset):
            continue
        _workspace_h5py_copy_regular_attrs(
            source_obj.attrs,
            target_obj.attrs,
            skip_dimension_scale_attrs=True,
        )
        if not _workspace_h5py_dataset_is_dimension_scale(source_obj):
            continue
        dim_id = source_obj.attrs.get("_Netcdf4Dimid")
        if dim_id is None:
            continue
        scale_name = _workspace_h5py_attr_text(source_obj.attrs.get("NAME")) or name
        target_obj.make_scale(scale_name)
        target_obj.attrs["_Netcdf4Dimid"] = np.int32(dim_id)
        if "_Netcdf4Coordinates" in source_obj.attrs:
            target_obj.attrs["_Netcdf4Coordinates"] = source_obj.attrs[
                "_Netcdf4Coordinates"
            ]
        scales_by_id[int(dim_id)] = target_obj

    for name, source_obj in source_group.items():
        if not isinstance(source_obj, h5py.Dataset):
            continue
        if _workspace_h5py_dataset_is_dimension_scale(source_obj):
            continue
        if "_Netcdf4Coordinates" not in source_obj.attrs:
            continue
        target_obj = target_group[name]
        coordinate_ids = np.asarray(source_obj.attrs["_Netcdf4Coordinates"]).reshape(-1)
        if len(coordinate_ids) != target_obj.ndim:
            continue
        for axis, dim_id in enumerate(coordinate_ids):
            scale = scales_by_id.get(int(dim_id))
            if scale is not None:
                target_obj.dims[axis].attach_scale(scale)


def _workspace_h5_variables_are_local(group: typing.Any, file: typing.Any) -> bool:
    for name in group:
        if not isinstance(group.get(name, getlink=True), h5py.HardLink):
            return False
        obj = group[name]
        if not isinstance(obj, h5py.Dataset) or obj.file.id != file.id:
            return False
    return True


def _workspace_h5_variable_ids(
    file: typing.Any, group: typing.Any
) -> tuple[os.stat_result, tuple[tuple[str, int], ...]] | None:
    """Identify the open file and its complete set of verified local variables."""
    with contextlib.suppress(OSError, RuntimeError, TypeError, ValueError):
        handle = file.id.get_vfd_handle()
        if isinstance(handle, tuple):
            handle = handle[0]
        return os.fstat(handle), tuple(
            (name, int(h5py.h5o.get_info(obj.id).addr)) for name, obj in group.items()
        )
    return None


def _copy_workspace_h5_group_to_open_file(
    source_file: typing.Any,
    target_file: typing.Any,
    source_path: str,
    target_path: str,
    attrs: Mapping[str, typing.Any] | None,
    *,
    shared_groups: dict[tuple[typing.Any, ...], str] | None = None,
) -> bool:
    source_path = source_path.strip("/")
    target_path = target_path.strip("/")
    if source_path not in source_file:
        return False
    source_group = source_file[source_path]
    if not isinstance(source_group, h5py.Group):
        return False
    parent = _ensure_h5_parent_group(target_file, target_path)
    target_name = target_path.rsplit("/", maxsplit=1)[-1]
    if target_name in parent:
        del parent[target_name]
    shared_key = None
    if shared_groups is not None and _workspace_h5_variables_are_local(
        source_group, source_file
    ):
        variable_ids = _workspace_h5_variable_ids(source_file, source_group)
        if variable_ids is not None:
            info, ids = variable_ids
            shared_key = info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, ids
        shared_path = None if shared_key is None else shared_groups.get(shared_key)
        if shared_path is not None:
            shared_group = target_file[shared_path]
        elif source_file.id == target_file.id:
            shared_group = source_group
        else:
            shared_group = None
        if shared_group is not None:
            target_group = parent.create_group(target_name)
            for name, obj in shared_group.items():
                target_group[name] = obj
            _workspace_h5py_copy_regular_attrs(
                source_group.attrs, target_group.attrs, skip_dimension_scale_attrs=False
            )
            if attrs is not None:
                _replace_h5_attrs(target_group.attrs, attrs)
            if shared_key is not None:
                shared_groups[shared_key] = target_path
            return True
    source_file.copy(source_path, parent, name=target_name, without_attrs=True)
    target_group = parent[target_name]
    _workspace_h5py_rebuild_dimension_scales(source_group, target_group)
    if attrs is not None:
        _replace_h5_attrs(target_group.attrs, attrs)
    if shared_groups is not None and shared_key is not None:
        shared_groups[shared_key] = target_path
    return True


class _WorkspaceDatasetSharing:
    """Share complete immutable variable sets written by one save.

    Only new, in-memory payloads are inspected. Existing and lazy arrays are never
    read to build the index. Group attributes remain private to each owner; data,
    coordinate attributes, and dimension scales must all agree before linking.
    """

    def __init__(self) -> None:
        self._datasets: dict[int, list[tuple[str, xr.Dataset]]] = {}

    @staticmethod
    def _key(ds: xr.Dataset) -> int | None:
        if any(
            not variable._in_memory or variable.dtype.kind not in "biufcSU"
            for variable in ds.variables.values()
        ) or not _workspace_dataset_can_write_h5py(ds):
            return None
        # This checksum only selects candidates within one save. A match
        # still requires the full metadata and byte comparison in _equal.
        checksum = 0
        for name in sorted(ds.variables, key=str):
            variable = ds.variables[name]
            layout = (name, variable.dims, variable.shape, variable.dtype.str)
            checksum = zlib.crc32(repr(layout).encode(), checksum)
            for block in np.nditer(
                np.asarray(variable.data),
                flags=["external_loop", "buffered", "zerosize_ok"],
                op_flags=[["readonly"]],
                order="C",
                buffersize=max(1, (1 << 20) // max(1, variable.dtype.itemsize)),
            ):
                checksum = zlib.crc32(np.ascontiguousarray(block), checksum)
        return checksum

    @staticmethod
    def _equal(left: xr.Dataset, right: xr.Dataset) -> bool:
        return (
            set(left.coords) == set(right.coords)
            and left.variables.keys() == right.variables.keys()
            and all(
                _same_variable(variable, right.variables[name])
                for name, variable in left.variables.items()
            )
        )

    @staticmethod
    def _link_variables(
        target: typing.Any, path: str, ds: xr.Dataset, previous_path: str
    ) -> None:
        parent = _ensure_h5_parent_group(target, path)
        group = parent.create_group(path.rstrip("/").rsplit("/", maxsplit=1)[-1])
        for name, obj in target[previous_path].items():
            group[name] = obj
        _replace_h5_attrs(group.attrs, ds.attrs)

    def link_existing(
        self,
        target: typing.Any,
        path: str,
        ds: xr.Dataset,
        previous_path: str,
        *,
        index: bool,
    ) -> bool:
        """Link a verified source even when its values are lazy."""
        if (
            previous_path not in target
            or not _workspace_h5_variables_are_local(target[previous_path], target)
            or set(target[previous_path]) != set(ds.variables)
        ):
            return False
        self._link_variables(target, path, ds, previous_path)
        # Skip the checksum when all new groups link to known variables.
        if index and (key := self._key(ds)) is not None:
            self.remember(key, previous_path, ds)
        return True

    def link(
        self,
        target: typing.Any,
        path: str,
        ds: xr.Dataset,
        key: int,
    ) -> bool:
        for previous_path, previous in self._datasets.get(key, ()):
            if ds is not previous and not self._equal(ds, previous):
                continue
            self._link_variables(target, path, ds, previous_path)
            return True
        return False

    def remember(self, key: int, path: str, ds: xr.Dataset) -> None:
        self._datasets.setdefault(key, []).append((path, ds))


def _workspace_h5py_bounded_shape(
    shape: tuple[int, ...], max_elements: int
) -> tuple[int, ...]:
    block = [1] * len(shape)
    for axis in reversed(range(len(shape))):
        block[axis] = min(shape[axis], max_elements)
        max_elements //= block[axis]
    return tuple(block)


def _workspace_h5py_create_array(
    group: typing.Any,
    name: str,
    data: np.ndarray | xr.Variable,
    **kwargs: typing.Any,
) -> typing.Any:
    """Write large numeric arrays without a complete contiguous temporary."""
    if (
        data.dtype.kind not in "biufc"
        or data.nbytes <= _WORKSPACE_H5PY_WRITE_BLOCK_BYTES
    ):
        values = np.asarray(data.data) if isinstance(data, xr.Variable) else data
        return group.create_dataset(name, data=values, **kwargs)

    max_elements = max(1, _WORKSPACE_H5PY_WRITE_BLOCK_BYTES // data.dtype.itemsize)
    requested_chunks = kwargs.get("chunks")
    if (
        isinstance(requested_chunks, (tuple, list))
        and math.prod(requested_chunks) > max_elements
    ):
        kwargs["chunks"] = _workspace_h5py_bounded_shape(
            tuple(requested_chunks), max_elements
        )
    dataset = group.create_dataset(name, shape=data.shape, dtype=data.dtype, **kwargs)
    chunks = dataset.chunks
    if chunks is not None and math.prod(chunks) > max_elements:
        # HDF5 also needs a complete chunk buffer. Cap automatic and explicit
        # chunks before writing any values, including with a small byte budget.
        chunks = _workspace_h5py_bounded_shape(chunks, max_elements)
        del group[name]
        kwargs["chunks"] = chunks
        dataset = group.create_dataset(
            name, shape=data.shape, dtype=data.dtype, **kwargs
        )

    for key in _workspace_h5py_write_slices(data.shape, data.dtype.itemsize, chunks):
        selected = data[key]
        values = selected.data if isinstance(selected, xr.Variable) else selected
        dataset[key] = np.ascontiguousarray(values)
    return dataset


def _workspace_h5py_write_slices(
    shape: tuple[int, ...], itemsize: int, chunks: tuple[int, ...] | None = None
) -> Iterator[tuple[slice, ...]]:
    """Yield bounded tiles, aligned with storage chunks where possible."""
    if any(size == 0 for size in shape):
        return
    max_elements = max(1, _WORKSPACE_H5PY_WRITE_BLOCK_BYTES // itemsize)
    if chunks is None:
        block_shape = _workspace_h5py_bounded_shape(shape, max_elements)
    else:
        if math.prod(chunks) > max_elements:
            chunks = _workspace_h5py_bounded_shape(chunks, max_elements)
        block = list(chunks)
        remaining = max_elements // math.prod(block)
        for axis in reversed(range(len(shape))):
            multiplier = min(
                (shape[axis] + chunks[axis] - 1) // chunks[axis], remaining
            )
            block[axis] *= multiplier
            remaining //= multiplier
        block_shape = tuple(block)

    block_counts = tuple(
        (size + step - 1) // step for size, step in zip(shape, block_shape, strict=True)
    )
    for indices in np.ndindex(block_counts):
        yield tuple(
            slice(index * step, min((index + 1) * step, size))
            for index, step, size in zip(indices, block_shape, shape, strict=True)
        )


def _workspace_h5py_create_dataset(
    group: typing.Any,
    name: str,
    variable: xr.Variable,
    *,
    encoding: Mapping[str, typing.Any] | None = None,
) -> typing.Any | None:
    payload = _workspace_h5py_variable_payload(variable, name)
    if payload is None:
        return None
    data, attrs, dtype = payload
    kwargs = _workspace_h5py_create_kwargs(encoding)
    if dtype is not None:
        kwargs["dtype"] = dtype
    dataset = _workspace_h5py_create_array(group, name, data, **kwargs)
    for key, value in attrs.items():
        dataset.attrs[key] = value
    return dataset


def _workspace_h5py_dataarray_is_tool_reference(data_array: xr.DataArray) -> bool:
    return (
        data_array.ndim == 1
        and data_array.dims == (_persistence_constants.SAVED_TOOL_DATA_REFERENCE_DIM,)
        and data_array.size == 0
    )


def _workspace_h5py_dataarray_is_tool_blob(data_array: xr.DataArray) -> bool:
    return _persistence_constants.TOOL_DATA_BLOB_NAME_ATTR in data_array.attrs


def _workspace_h5py_dataarray_is_independent_tool_item(
    data_array: xr.DataArray,
) -> bool:
    return _workspace_h5py_dataarray_can_write(data_array) and (
        _workspace_h5py_dataarray_is_tool_reference(data_array)
        or _workspace_h5py_dataarray_is_tool_blob(data_array)
    )


def _workspace_h5py_dataset_independent_tool_variable(
    dataset: typing.Any,
    variable_name: str,
    *,
    exclude_attrs: Iterable[typing.Hashable],
    data_variable: xr.Variable | None = None,
) -> xr.Variable | None:
    if not _workspace_h5py_dataset_storage_supported(dataset):
        return None
    dim = _independent_item_dimension(variable_name, dataset)
    if dim is None:
        return None
    dims = (dim,)
    attrs = _h5py_attrs_to_dict(dataset.attrs, exclude=exclude_attrs, variable=dataset)
    if data_variable is not None and (
        data_variable.shape != dataset.shape or data_variable.dtype != dataset.dtype
    ):
        raise ValueError(
            f"Data variable {variable_name!r} does not match the saved workspace array"
        )
    # The private backend preserves lazy reads; public ``data`` would load values.
    values = (
        _workspace_h5py_read_values(dataset)
        if data_variable is None
        else data_variable._data
    )
    return xr.Variable(dims, values, attrs)


def _workspace_h5py_extra_tool_data_names(
    ds: xr.Dataset, data_name: typing.Hashable
) -> frozenset[typing.Hashable]:
    if data_name not in {
        _persistence_constants.ITOOL_DATA_NAME,
        _persistence_constants.SAVED_TOOL_DATA_NAME,
    }:
        return frozenset()
    return frozenset(
        name
        for name, data_array in ds.data_vars.items()
        if name != data_name
        and _workspace_h5py_dataarray_is_independent_tool_item(data_array)
    )


def _workspace_h5py_dataset_has_only_independent_tool_items(
    ds: xr.Dataset, data_name: typing.Hashable
) -> bool:
    return (
        data_name == _persistence_constants.SAVED_TOOL_DATA_NAME
        and not ds.coords
        and all(
            _workspace_h5py_dataarray_is_independent_tool_item(data_array)
            for data_array in ds.data_vars.values()
        )
    )


class _WorkspaceImageBackupCache:
    """In-memory variables and exact source versions for one Replace transaction."""

    def __init__(self) -> None:
        self.datasets: dict[tuple[typing.Any, ...], xr.Dataset] = {}
        self.backing_versions: dict[tuple[pathlib.Path, str], FileVersion] = {}


def load_workspace_dataset(
    path: str | os.PathLike[str],
    group: str,
    *,
    data_name: str,
    image_backup: _WorkspaceImageBackupCache | None = None,
) -> xr.Dataset:
    """Read all values now. Use the xarray backend for other encodings."""
    dataset = _read_workspace_dataset_group_h5py(
        path, group, preferred_data_name=data_name, image_backup=image_backup
    )
    if dataset is not None:
        return dataset

    with open_workspace_dataset(path, group, chunks=None) as opened:
        return _restore_workspace_dataset_attrs(opened.load())


def _read_workspace_dataset_group_h5py(
    fname: str | os.PathLike[str],
    group_path: str,
    *,
    preferred_data_name: str | None = None,
    data_variables: Mapping[Hashable, xr.Variable] | None = None,
    image_backup: _WorkspaceImageBackupCache | None = None,
) -> xr.Dataset | None:
    """Read native dimensions and metadata, optionally borrowing lazy values.

    ``data_variables`` must come from the same file and group. Only their values
    are used; saved dimensions replace their dimensions. The caller must retain
    and close the dataset that owns these borrowed values.
    """
    ensure_workspace_hdf5_filters_registered()
    group_path = group_path.strip("/")
    internal_attrs = (
        "CLASS",
        "DIMENSION_LIST",
        "NAME",
        "REFERENCE_LIST",
        "_Netcdf4Coordinates",
        "_Netcdf4Dimid",
        "coordinates",
    )
    with _open_workspace_h5_file_for_read(fname) as h5_file:
        if group_path not in h5_file or not isinstance(h5_file[group_path], h5py.Group):
            return None
        group = h5_file[group_path]
        shared_key = None
        if (
            image_backup is not None
            and _workspace_h5_variables_are_local(group, h5_file)
            and all(not obj.is_virtual and not obj.external for obj in group.values())
        ):
            variable_ids = _workspace_h5_variable_ids(h5_file, group)
            if variable_ids is not None:
                info, ids = variable_ids
                version = FileVersion.from_stat(os.path.abspath(fname), info)
                shared_key = (version, ids)
                cached = image_backup.datasets.get(shared_key)
                if cached is not None:
                    image_backup.backing_versions[(pathlib.Path(fname), group_path)] = (
                        version
                    )
                    ds = cached.copy(deep=False)
                    ds.attrs = _h5py_attrs_to_dict(group.attrs)
                    return _restore_unlabeled_dims(ds)
        datasets: dict[str, h5py.Dataset] = {}
        checkpoint = (
            _persistence_constants.WORKSPACE_REVISION_COORDINATES_ATTR in group.attrs
        )
        for name, obj in group.items():
            if not isinstance(
                obj, h5py.Dataset
            ) or not _workspace_h5py_dataset_storage_supported(obj):
                if checkpoint:
                    return None
                continue
            scale = _workspace_h5py_dataset_is_dimension_scale(obj)
            # The comparison must see the same values and dimensions as a
            # lazy checkpoint read. Let xarray decode NetCDF encodings and
            # dimension placeholders that do not represent coordinates.
            if checkpoint and (
                not _NETCDF_ENCODING_ATTRS.isdisjoint(obj.attrs)
                or (scale and _workspace_h5py_attr_text(obj.attrs.get("NAME")) != name)
            ):
                return None
            if not scale:
                datasets[name] = obj
        if preferred_data_name is not None and preferred_data_name in datasets:
            data_name = preferred_data_name
        elif len(datasets) == 1:
            data_name = next(iter(datasets))
        else:
            return None

        data_dataset = datasets[data_name]
        primary_data = None if data_variables is None else data_variables.get(data_name)
        if primary_data is not None and (
            primary_data.shape != data_dataset.shape
            or primary_data.dtype != data_dataset.dtype
        ):
            raise ValueError("Primary data does not match the saved workspace array")

        if (
            preferred_data_name
            == data_name
            == _persistence_constants.SAVED_TOOL_DATA_NAME
        ):
            independent_data_vars: dict[typing.Hashable, xr.Variable] = {}
            for variable_name, dataset in datasets.items():
                variable = _workspace_h5py_dataset_independent_tool_variable(
                    dataset,
                    variable_name,
                    exclude_attrs=internal_attrs,
                    data_variable=(
                        None
                        if data_variables is None
                        else data_variables.get(variable_name)
                    ),
                )
                if variable is None:
                    break
                independent_data_vars[variable_name] = variable
            else:
                if _persistence_constants.SAVED_TOOL_DATA_NAME in independent_data_vars:
                    return xr.Dataset(
                        independent_data_vars,
                        attrs=_h5py_attrs_to_dict(group.attrs),
                    )

        def _dataset_dims(dataset: h5py.Dataset) -> tuple[str, ...] | None:
            dims: list[str] = []
            for axis, dim in enumerate(dataset.dims):
                dim_keys = list(dim.keys())
                if len(dim_keys) != 1:
                    return None
                dim_name = str(dim_keys[0])
                scale = dim[dim_name]
                if (
                    not isinstance(scale, h5py.Dataset)
                    or scale.ndim != 1
                    or scale.shape[0] != dataset.shape[axis]
                    or not _workspace_h5py_dataset_storage_supported(scale)
                ):
                    return None
                dims.append(dim_name)
            return tuple(dims)

        if data_dataset.dtype.kind not in "biufc":
            return None
        dims: list[str] = []
        coords: dict[str, typing.Any] = {}
        for axis, dim in enumerate(data_dataset.dims):
            dim_keys = list(dim.keys())
            if len(dim_keys) != 1:
                return None
            dim_name = str(dim_keys[0])
            scale = dim[dim_name]
            if (
                not isinstance(scale, h5py.Dataset)
                or scale.ndim != 1
                or scale.shape[0] != data_dataset.shape[axis]
                or not _workspace_h5py_dataset_storage_supported(scale)
            ):
                return None
            dims.append(dim_name)
            coord_variable = _workspace_h5py_dataset_variable(
                scale,
                (dim_name,),
                name=dim_name,
                exclude_attrs=internal_attrs,
            )
            if coord_variable is None:
                return None
            coords[dim_name] = coord_variable

        scalar_coord_names = data_dataset.attrs.get("coordinates", "")
        if isinstance(scalar_coord_names, bytes):
            scalar_coord_names = scalar_coord_names.decode()
        legacy_spaced_coord_names = tuple(
            name
            for name, dataset in datasets.items()
            if name != data_name
            and _netcdf.coord_name_needs_private_storage(name)
            and _workspace_h5py_dataset_storage_supported(dataset)
        )
        if isinstance(scalar_coord_names, str):
            for coord_name in scalar_coord_names.split():
                if coord_name not in group or not isinstance(
                    group[coord_name], h5py.Dataset
                ):
                    if legacy_spaced_coord_names:
                        continue
                    return None
                coord_dataset = group[coord_name]
                if coord_dataset.ndim == 0:
                    coord_dims = ()
                else:
                    coord_dims = _dataset_dims(coord_dataset)
                    if coord_dims is None or not all(dim in dims for dim in coord_dims):
                        return None
                coord_variable = _workspace_h5py_dataset_variable(
                    coord_dataset,
                    coord_dims,
                    name=coord_name,
                    exclude_attrs=internal_attrs,
                )
                if coord_variable is None:
                    return None
                coords[coord_name] = coord_variable

        data_attrs = _h5py_attrs_to_dict(
            data_dataset.attrs, exclude=internal_attrs, variable=data_dataset
        )
        data_values = (
            np.asarray(data_dataset[()]) if primary_data is None else primary_data._data
        )
        data_vars: dict[typing.Hashable, typing.Any] = {
            data_name: (
                tuple(dims),
                data_values,
                data_attrs,
            )
        }

        private_records = _netcdf.private_coord_records_from_attrs(data_attrs)
        for record in private_records or ():
            variable_name = record["variable_name"]
            if variable_name not in group or not isinstance(
                group[variable_name], h5py.Dataset
            ):
                return None
            coord_dataset = group[variable_name]
            coord_dims = tuple(record["dims"])
            if (
                coord_dataset.ndim != len(coord_dims)
                or not _workspace_h5py_dataset_storage_supported(coord_dataset)
                or not all(dim in dims for dim in coord_dims)
            ):
                return None
            coord_variable = _workspace_h5py_dataset_variable(
                coord_dataset,
                coord_dims,
                name=variable_name,
                exclude_attrs=internal_attrs,
            )
            if coord_variable is None:
                return None
            data_vars[variable_name] = coord_variable

        for variable_name in legacy_spaced_coord_names:
            if variable_name in data_vars:
                continue
            coord_dataset = datasets[variable_name]
            coord_dims = _dataset_dims(coord_dataset)
            if coord_dims is None or not all(dim in dims for dim in coord_dims):
                continue
            coord_variable = _workspace_h5py_dataset_variable(
                coord_dataset,
                coord_dims,
                name=variable_name,
                exclude_attrs=internal_attrs,
            )
            if coord_variable is None:
                continue
            data_vars[variable_name] = coord_variable

        if data_name in {
            _persistence_constants.ITOOL_DATA_NAME,
            _persistence_constants.SAVED_TOOL_DATA_NAME,
        }:
            for variable_name, dataset in datasets.items():
                if (
                    variable_name == data_name
                    or variable_name in data_vars
                    or variable_name in coords
                ):
                    continue
                variable = _workspace_h5py_dataset_independent_tool_variable(
                    dataset,
                    variable_name,
                    exclude_attrs=internal_attrs,
                    data_variable=(
                        None
                        if data_variables is None
                        else data_variables.get(variable_name)
                    ),
                )
                if variable is None:
                    if data_name == _persistence_constants.SAVED_TOOL_DATA_NAME:
                        return None
                    continue
                data_vars[variable_name] = variable

        ds = _netcdf.restore_private_coords(
            xr.Dataset(
                data_vars,
                coords=coords,
                attrs=_h5py_attrs_to_dict(group.attrs),
            ),
            data_name,
        )
        if image_backup is not None and shared_key is not None:
            image_backup.datasets[shared_key] = ds
            image_backup.backing_versions[(pathlib.Path(fname), group_path)] = (
                shared_key[0]
            )
        return _restore_unlabeled_dims(ds)


def _workspace_h5py_data_name(ds: xr.Dataset) -> typing.Hashable | None:
    if _persistence_constants.ITOOL_DATA_NAME in ds.data_vars:
        return _persistence_constants.ITOOL_DATA_NAME
    if _persistence_constants.SAVED_TOOL_DATA_NAME in ds.data_vars:
        return _persistence_constants.SAVED_TOOL_DATA_NAME
    if len(ds.data_vars) == 1:
        return next(iter(ds.data_vars))
    return None


def _workspace_dataset_can_write_h5py(ds: xr.Dataset) -> bool:
    data_name = _workspace_h5py_data_name(ds)
    if data_name is None:
        return False
    if _workspace_h5py_dataset_has_only_independent_tool_items(ds, data_name):
        return True
    private_data_names = set(_netcdf.private_coord_variable_names(ds, data_name))
    extra_data_names = _workspace_h5py_extra_tool_data_names(ds, data_name)
    if any(
        name != data_name
        and name not in private_data_names
        and name not in extra_data_names
        for name in ds.data_vars
    ):
        return False
    data_array = ds[data_name]
    if data_array.chunks is not None or data_array.dtype.kind not in "biufc":
        return False
    for private_name in private_data_names:
        if private_name not in ds.data_vars:
            return False
        private_data = ds[private_name]
        if (
            private_data.chunks is not None
            or not _workspace_h5py_coord_dims_fit(private_data, data_array)
            or not _workspace_h5py_dataarray_can_write(private_data)
        ):
            return False
    for dim in data_array.dims:
        coord = ds.coords.get(dim)
        if (
            coord is None
            or coord.dims != (dim,)
            or not _workspace_h5py_dataarray_can_write(coord)
        ):
            return False
    for name, coord in ds.coords.items():
        if name in data_array.dims:
            continue
        if (
            _netcdf.coord_name_needs_private_storage(name)
            or not _workspace_h5py_coord_dims_fit(coord, data_array)
            or not _workspace_h5py_dataarray_can_write(coord)
        ):
            return False
    return True


def _write_workspace_independent_tool_items_h5py(
    group: typing.Any,
    ds: xr.Dataset,
    *,
    encoding: Mapping[typing.Hashable, Mapping[str, typing.Any]] | None = None,
) -> bool:
    for variable_name, data_array in ds.data_vars.items():
        dataset = _workspace_h5py_create_dataset(
            group,
            str(variable_name),
            data_array.variable,
            encoding=None if encoding is None else encoding.get(variable_name),
        )
        if dataset is None:
            return False
    return True


def _write_workspace_dataset_group_h5py(
    target: str | os.PathLike[str] | typing.Any,
    group_path: str,
    ds: xr.Dataset,
    *,
    encoding: Mapping[typing.Hashable, Mapping[str, typing.Any]] | None = None,
) -> bool:
    if not _workspace_dataset_can_write_h5py(ds):
        return False
    ds = _sanitize_workspace_attr_names(ds)
    data_name = _workspace_h5py_data_name(ds)
    if data_name is None:
        return False
    private_data_names = _netcdf.private_coord_variable_names(ds, data_name)

    ensure_workspace_hdf5_filters_registered()
    group_path = group_path.strip("/")
    file_context = (
        contextlib.nullcontext(target)
        if isinstance(target, h5py.File)
        else h5py.File(target, "a")
    )
    with file_context as h5_file:
        if group_path in h5_file:
            del h5_file[group_path]
        parent = _ensure_h5_parent_group(h5_file, group_path)
        group_name = group_path.rsplit("/", maxsplit=1)[-1]
        group = parent.create_group(group_name)
        try:
            for key, value in ds.attrs.items():
                group.attrs[key] = value
            if encoding is None:
                encoding = workspace_dataset_encoding(ds)
            if _workspace_h5py_dataset_has_only_independent_tool_items(ds, data_name):
                if not _write_workspace_independent_tool_items_h5py(
                    group, ds, encoding=encoding
                ):
                    del parent[group_name]
                    return False
                return True
            data_array = ds[data_name]
            dim_scales = []
            dim_scales_by_name = {}
            for dim_id, dim in enumerate(data_array.dims):
                coord = ds.coords[dim]
                coord_dataset = _workspace_h5py_create_dataset(
                    group, str(dim), coord.variable
                )
                if coord_dataset is None:
                    del parent[group_name]
                    return False
                coord_dataset.make_scale(str(dim))
                coord_dataset.attrs["_Netcdf4Dimid"] = np.int32(dim_id)
                coord_dataset.attrs["_Netcdf4Coordinates"] = np.asarray(
                    [dim_id], dtype=np.int32
                )
                dim_scales.append(coord_dataset)
                dim_scales_by_name[dim] = coord_dataset

            data_encoding = encoding.get(data_name, {})
            data_dataset = _workspace_h5py_create_array(
                group,
                str(data_name),
                data_array.variable,
                **_workspace_h5py_create_kwargs(data_encoding),
            )
            for dim_index, scale in enumerate(dim_scales):
                data_dataset.dims[dim_index].attach_scale(scale)
            data_dataset.attrs["_Netcdf4Coordinates"] = np.arange(
                len(dim_scales), dtype=np.int32
            )
            for key, value in data_array.attrs.items():
                data_dataset.attrs[key] = value

            scalar_coord_names: list[str] = []
            for name, coord in ds.coords.items():
                if name in data_array.dims:
                    continue
                coord_dataset = _workspace_h5py_create_dataset(
                    group, str(name), coord.variable
                )
                if coord_dataset is None:
                    del parent[group_name]
                    return False
                coordinate_ids = []
                for coord_dim_index, coord_dim in enumerate(coord.dims):
                    scale = dim_scales_by_name[coord_dim]
                    coord_dataset.dims[coord_dim_index].attach_scale(scale)
                    coordinate_ids.append(data_array.dims.index(coord_dim))
                if coordinate_ids:
                    coord_dataset.attrs["_Netcdf4Coordinates"] = np.asarray(
                        coordinate_ids, dtype=np.int32
                    )
                    coord_dataset.attrs["_Netcdf4Dimid"] = np.int32(coordinate_ids[0])
                scalar_coord_names.append(str(name))
            if scalar_coord_names:
                existing_coordinates = data_dataset.attrs.get("coordinates")
                if isinstance(existing_coordinates, bytes):
                    existing_coordinates = existing_coordinates.decode()
                coordinates = " ".join(scalar_coord_names)
                if isinstance(existing_coordinates, str) and existing_coordinates:
                    coordinates = f"{existing_coordinates} {coordinates}"
                data_dataset.attrs["coordinates"] = coordinates

            for private_name in private_data_names:
                private_data = ds[private_name]
                private_dataset = _workspace_h5py_create_dataset(
                    group, str(private_name), private_data.variable
                )
                if private_dataset is None:
                    del parent[group_name]
                    return False
                private_coordinate_ids: list[int] = []
                for private_dim_index, private_dim in enumerate(private_data.dims):
                    scale = dim_scales_by_name[private_dim]
                    private_dataset.dims[private_dim_index].attach_scale(scale)
                    private_coordinate_ids.append(data_array.dims.index(private_dim))
                if private_coordinate_ids:
                    private_dataset.attrs["_Netcdf4Coordinates"] = np.asarray(
                        private_coordinate_ids, dtype=np.int32
                    )
                    private_dataset.attrs["_Netcdf4Dimid"] = np.int32(
                        private_coordinate_ids[0]
                    )
            for extra_name in _workspace_h5py_extra_tool_data_names(ds, data_name):
                extra_data = ds[extra_name]
                extra_dataset = _workspace_h5py_create_dataset(
                    group,
                    str(extra_name),
                    extra_data.variable,
                    encoding=encoding.get(extra_name),
                )
                if extra_dataset is None:
                    del parent[group_name]
                    return False
        except Exception:
            del parent[group_name]
            raise
    return True


class _WorkspaceArrayWriter(ArrayWriter):
    """Bound complete NumPy transfers while retaining xarray's chunked writer."""

    def add(
        self, source: typing.Any, target: typing.Any, region: typing.Any = None
    ) -> None:
        if (
            region is not None
            or not isinstance(source, np.ndarray)
            or source.dtype.kind not in "biufc"
            or source.nbytes <= _WORKSPACE_H5PY_WRITE_BLOCK_BYTES
        ):
            super().add(source, target, region)
            return
        for key in _workspace_h5py_write_slices(source.shape, source.dtype.itemsize):
            target[key] = np.ascontiguousarray(source[key])


def _workspace_bounded_netcdf_dataset(ds: xr.Dataset) -> xr.Dataset:
    """Bound numeric transfers and keep backends lazy through NetCDF preparation."""
    variables = {}
    for name, variable in ds.variables.items():
        if (
            variable.dtype.kind not in "biufc"
            or variable.nbytes <= _WORKSPACE_H5PY_WRITE_BLOCK_BYTES
        ):
            continue
        max_elements = max(
            1, _WORKSPACE_H5PY_WRITE_BLOCK_BYTES // variable.dtype.itemsize
        )
        chunks = variable.chunks
        if chunks is not None:
            if not is_duck_dask_array(variable.data):
                continue
            largest = tuple(max(axis_chunks) for axis_chunks in chunks)
            if math.prod(largest) <= max_elements:
                continue
            limits = _workspace_h5py_bounded_shape(largest, max_elements)
            # Split each existing chunk separately. This preserves source
            # boundaries and adds only downstream slices to the source graph.
            split_chunks = tuple(
                tuple(
                    min(limit, size - start)
                    for size in axis_chunks
                    for start in range(0, size, limit)
                )
                for axis_chunks, limit in zip(chunks, limits, strict=True)
            )
            variables[name] = variable.copy(
                deep=False,
                data=variable.data.rechunk(split_chunks, method="tasks"),
            )
            continue
        if variable._in_memory:
            continue
        # xarray wraps backend indexing before creating the Dask graph. A random
        # name avoids hashing backend contents during snapshot preparation.
        variables[name] = variable.chunk(
            _workspace_h5py_bounded_shape(variable.shape, max_elements),
            from_array_kwargs={"name": False},
        )
    return ds.assign(variables) if variables else ds


def _write_workspace_dataset_group_to_file(
    fname: str | os.PathLike[str] | typing.Any,
    group_path: str,
    ds: xr.Dataset,
    *,
    lock_path: str | os.PathLike[str] | None = None,
    compression_mode: WorkspaceCompressionMode | None = None,
    sharing: _WorkspaceDatasetSharing | None = None,
) -> None:
    encoding = workspace_dataset_encoding(ds, compression_mode=compression_mode)
    if lock_path is not None:
        normalized_lock_path = _normalized_file_path(lock_path)
        if normalized_lock_path is not None and any(
            normalized_lock_path in dataarray_source_paths(data_array)
            for data_array in (*ds.data_vars.values(), *ds.coords.values())
        ):
            ds = ds.load()

    data_name = _workspace_h5py_data_name(ds)
    if data_name is not None:
        ds = _netcdf.encode_private_coords(ds, data_name)
    ds = _sanitize_workspace_attr_names(ds)
    stale_encoding_keys = {
        "_FillValue",
        "chunksizes",
        "compression",
        "compression_opts",
        "contiguous",
        # Rebuild the links after an edit adds or removes a coordinate.
        "coordinates",
        "fletcher32",
        "original_shape",
        "preferred_chunks",
        "shuffle",
        "source",
    }
    for variable in ds.variables.values():
        for key in stale_encoding_keys:
            variable.encoding.pop(key, None)

    maybe_lock = (
        _workspace_file_lock(lock_path)
        if lock_path is not None
        else contextlib.nullcontext()
    )
    with maybe_lock:
        shared_key = (
            sharing._key(ds)
            if sharing is not None and isinstance(fname, h5py.File)
            else None
        )
        if (
            shared_key is not None
            and sharing is not None
            and sharing.link(fname, group_path, ds, shared_key)
        ):
            return
        if _write_workspace_dataset_group_h5py(
            fname, group_path, ds, encoding=encoding
        ):
            if shared_key is not None and sharing is not None:
                sharing.remember(shared_key, group_path, ds)
            return
        netcdf_encoding = {
            name: {**encoding.get(name, {}), "_FillValue": None}
            for name in ds.variables
        }
        for name, variable in ds.variables.items():
            if variable.dtype.kind not in "biufc" or variable.nbytes == 0:
                continue
            variable_encoding = netcdf_encoding[name]
            chunksizes = variable_encoding.get("chunksizes")
            if chunksizes is None and "compression" in variable_encoding:
                chunksizes = variable.shape
            if (
                chunksizes is not None
                and math.prod(chunksizes) * variable.dtype.itemsize
                > _WORKSPACE_H5PY_WRITE_BLOCK_BYTES
            ):
                variable_encoding["chunksizes"] = _workspace_h5py_bounded_shape(
                    chunksizes,
                    max(
                        1, _WORKSPACE_H5PY_WRITE_BLOCK_BYTES // variable.dtype.itemsize
                    ),
                )
        ds = _workspace_bounded_netcdf_dataset(ds)
        source_path = fname.filename if isinstance(fname, h5py.File) else fname
        netcdf_file = h5netcdf.File(fname, mode="a", invalid_netcdf=True)
        active_store = workspace_store.WorkspaceStore.active(source_path)
        store = H5NetCDFStore(
            netcdf_file,
            group=f"/{group_path.strip('/')}",
            mode="a",
            lock=(
                active_store.lock
                if active_store is not None
                else _workspace_file_lock(source_path)
            ),
            autoclose=False,
        )
        writer = _WorkspaceArrayWriter()
        try:
            ds.dump_to_store(
                store,
                writer=writer,
                encoding=netcdf_encoding,
                unlimited_dims=None,
            )
            # The active workspace handle belongs to this process. Use Dask
            # threads so a default process-based client does not receive it.
            writer.sync(
                compute=True,
                chunkmanager_store_kwargs={"scheduler": "threads"},
            )
            store.sync()
        finally:
            store.close()
