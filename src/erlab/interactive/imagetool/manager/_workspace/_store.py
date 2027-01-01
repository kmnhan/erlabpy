"""Document lifetime and HDF5 access for ImageTool Manager workspaces."""

from __future__ import annotations

import contextlib
import errno
import hashlib
import json
import os
import pathlib
import shutil
import threading
import time
import typing
import uuid
import weakref
from dataclasses import dataclass, field
from typing import Self

import numpy as np

import erlab
from erlab.interactive import _persistence_constants
from erlab.interactive.imagetool import _serialization
from erlab.interactive.imagetool.manager._workspace._format import (
    _apply_workspace_display,
    _current_workspace_schema_version,
    _generation_nodes,
    _independent_item_dimension,
    _restore_workspace_manifest_attrs,
    _revision_metadata,
    _split_workspace_display,
    _unique_fields,
    _workspace_schema_uses_immutable_generations,
    _workspace_schema_version_from_attrs,
    _WorkspaceEmbeddedScriptEntry,
)
from erlab.utils import _netcdf

if typing.TYPE_CHECKING:
    from collections.abc import Callable, Mapping

    import h5py
else:
    import lazy_loader as _lazy

    h5py = _lazy.load("h5py")


_IMAGE_FIELDS = ("itool_state", "itool_title", "itool_name")
_TOOL_FIELDS = ("tool_state", "tool_title", "tool_cls_qualname")
_WINDOW_FIELDS = frozenset(
    (*_IMAGE_FIELDS, *_TOOL_FIELDS, _persistence_constants.TOOL_DATA_REFERENCES_ATTR)
)

_FILE_ACCESS_RETRY_DELAYS = (0.02, 0.05, 0.1, 0.2, 0.4, 0.8, 1.0)
_HDF5_CONTENTION_RETRY_DELAYS = (0.02, 0.05, 0.1, 0.2, 0.4, 0.8, 1.0)
_RETRYABLE_FILE_ACCESS_ERRNOS = frozenset(
    {
        errno.EACCES,
        errno.EAGAIN,
        errno.EBUSY,
        errno.EPERM,
        getattr(errno, "ETXTBSY", errno.EBUSY),
    }
)
_HDF5_CONTENTION_ERRNOS = frozenset(
    {
        errno.EAGAIN,
        errno.EBUSY,
        getattr(errno, "EWOULDBLOCK", errno.EAGAIN),
        getattr(errno, "ETXTBSY", errno.EBUSY),
    }
)
_HDF5_LOCK_UNAVAILABLE_ERRNOS = frozenset(
    {
        errno.ENOSYS,
        getattr(errno, "ENOTSUP", errno.ENOSYS),
        getattr(errno, "EOPNOTSUPP", errno.ENOSYS),
    }
)


def _is_retryable_file_access_error(exc: OSError) -> bool:
    """Return whether a file access failure can be temporary."""
    return exc.errno in _RETRYABLE_FILE_ACCESS_ERRNOS


def _retry_file_access(
    operation: Callable[[], typing.Any],
    *,
    on_wait: Callable[[], None] | None = None,
) -> typing.Any:
    """Run one file operation with bounded retries for temporary access errors."""
    retry_delays = iter(_FILE_ACCESS_RETRY_DELAYS)
    waiting = False
    while True:
        try:
            return operation()
        except OSError as exc:
            if not _is_retryable_file_access_error(exc):
                raise
            if not waiting:
                waiting = True
                if on_wait is not None:
                    on_wait()
            try:
                delay = next(retry_delays)
            except StopIteration:
                raise exc from None
            time.sleep(delay)


def _is_hdf5_file_contention_error(exc: OSError) -> bool:
    """Return whether another HDF5 reader or writer blocked an open."""
    if exc.errno in _HDF5_CONTENTION_ERRNOS:
        return True
    if getattr(exc, "winerror", None) in {32, 33}:
        return True
    message = str(exc).lower()
    return any(
        marker in message
        for marker in (
            "file is already open for read-only",
            "file is already open for write",
            "unable to lock file",
            "resource temporarily unavailable",
            "sharing violation",
            "lock violation",
        )
    )


def _is_hdf5_file_lock_unavailable_error(exc: OSError) -> bool:
    """Return whether the filesystem rejected required HDF5 locking."""
    if exc.errno in _HDF5_LOCK_UNAVAILABLE_ERRNOS:
        return True
    message = str(exc).lower()
    return "lock" in message and any(
        marker in message
        for marker in (
            "function not implemented",
            "not supported",
            "locking is disabled",
        )
    )


def _wait_for_hdf5_access(
    operation: Callable[[], typing.Any],
    *,
    on_wait: Callable[[], None] | None = None,
    before_attempt: Callable[[], None] | None = None,
    after_failed_attempt: Callable[[], None] | None = None,
) -> typing.Any:
    """Wait until a conflicting HDF5 reader or writer releases the file."""
    delay_index = 0
    while True:
        if before_attempt is not None:
            before_attempt()
        try:
            return operation()
        except OSError as exc:
            if after_failed_attempt is not None:
                after_failed_attempt()
            if _is_hdf5_file_lock_unavailable_error(exc):
                raise
            if not _is_hdf5_file_contention_error(exc):
                raise
            if on_wait is not None:
                on_wait()
            delay = _HDF5_CONTENTION_RETRY_DELAYS[
                min(delay_index, len(_HDF5_CONTENTION_RETRY_DELAYS) - 1)
            ]
            delay_index += 1
            time.sleep(delay)


@dataclass(frozen=True)
class _EncodedManifest:
    """Exact metadata bytes for both comparison and publication."""

    root: bytes
    body: bytes | None = None


@dataclass(frozen=True)
class _WorkspaceGeneration:
    """One validated committed workspace generation."""

    sequence: int
    manifest: dict[str, typing.Any]
    root_checksum: str | None = field(default=None, compare=False)
    needs_gc: bool = field(default=True, compare=False)
    recovered: bool = field(default=False, compare=False)


@dataclass(frozen=True)
class _SerializedReaderPinSnapshot:
    """Versioned reader pins captured at one instant."""

    object_versions: dict[str, int]
    legacy_group_versions: dict[str, int]

    @property
    def object_ids(self) -> frozenset[str]:
        return frozenset(self.object_versions)

    @property
    def legacy_group_paths(self) -> frozenset[str]:
        return frozenset(self.legacy_group_versions)

    @property
    def empty(self) -> bool:
        return not self.object_versions and not self.legacy_group_versions


class _PayloadCheck(typing.NamedTuple):
    """The physical requirements of one immutable object in a generation."""

    kind: str
    references: frozenset[str] | None = None
    variables: frozenset[str] = frozenset()
    legacy_layout: bool = False


class _InvalidGeneration(ValueError):
    """Only confirmed damage makes a generation eligible for removal."""


class NoValidGenerationError(ValueError):
    """No committed generation can be opened as a complete document."""


class WorkspaceStoreConflictError(RuntimeError):
    """The path no longer identifies the file opened by the store."""


class WorkspaceStoreReopenError(RuntimeError):
    """A replaced workspace could not be reopened."""


class WorkspaceReaderUnavailableError(RuntimeError):
    """A workspace reader no longer has a payload that it can export."""


class WorkspaceStore:
    """Own the lifetime and access policy for one workspace document.

    Payload objects are immutable. A generation becomes visible only after its
    completed staging group moves into the generations group. The store keeps a
    read-only handle while the document is idle. A bounded write session closes
    that handle, opens the document for writing, and closes the writable handle
    before it returns.
    """

    _active: typing.ClassVar[weakref.WeakValueDictionary[str, WorkspaceStore]] = (
        weakref.WeakValueDictionary()
    )
    _pending_readers: typing.ClassVar[dict[str, weakref.WeakSet[typing.Any]]] = {}
    _serialized_object_pins: typing.ClassVar[dict[str, dict[str, int]]] = {}
    _serialized_legacy_group_pins: typing.ClassVar[dict[str, dict[str, int]]] = {}
    _serialized_pin_version = 0
    _active_lock = threading.RLock()
    _fork_stores: tuple[WorkspaceStore, ...] = ()

    def __init__(
        self,
        path: str | os.PathLike[str],
        *,
        create: bool = False,
        workspace_id: str | None = None,
    ) -> None:
        if not create and workspace_id is not None:
            raise ValueError("workspace_id is valid only when create is true")
        self._path = pathlib.Path(path).resolve()
        self._lock = threading.RLock()
        self._access_condition = threading.Condition(self._lock)
        self._write_lock = threading.RLock()
        self._object_leases: dict[str, int] = {}
        self._readers: weakref.WeakSet[typing.Any] = weakref.WeakSet()
        self._state: typing.Literal["open", "conflicted", "closed"] = "closed"
        self._handle_generation = 0
        self._h5_file: typing.Any = None
        self._write_depth = 0
        self._write_owner_thread: int | None = None
        self._write_pending = False
        self._write_opening = False
        self._write_target_path: pathlib.Path | None = None
        self._locking_supported = True
        self._workspace_id: str | None = None
        self._path_identity: tuple[int, int] | None = None
        self._verified_pair: int | None = None
        # None disables reuse for the full lifetime of an arbitrary writer,
        # including nested reads, publication and cleanup.
        self._verified_objects: dict[str, _PayloadCheck] | None = None
        self._gc_pending: tuple[set[str], list[str]] | None = None
        self._pending_sync = False
        self._recovery_path: pathlib.Path | None = None
        try:
            self._close_pending_reader_caches()
            self._open(create=create, workspace_id=workspace_id)
            self._register()
        except Exception:
            self._close_handle()
            raise

    @staticmethod
    def _key(path: str | os.PathLike[str]) -> str:
        return os.path.normcase(str(pathlib.Path(path).resolve()))

    @classmethod
    def _serialization_key(
        cls,
        workspace_id: str | None,
        path: str | os.PathLike[str],
    ) -> str:
        return f"{cls._key(path)}\0{workspace_id or ''}"

    @classmethod
    def pin_serialized_reader(
        cls,
        *,
        workspace_id: str | None,
        path: str | os.PathLike[str],
        object_id: str | None,
        legacy_group_path: str | None,
    ) -> None:
        """Keep data reachable after a reader is sent to another process.

        Dask does not provide a reliable release callback for every client and
        scheduler. These small pins therefore remain until the user confirms
        workspace compaction. They do not block saves. They only defer reclamation
        of the referenced data.
        """
        key = cls._serialization_key(workspace_id, path)
        with cls._active_lock:
            cls._serialized_pin_version += 1
            version = cls._serialized_pin_version
            if object_id is not None:
                cls._serialized_object_pins.setdefault(key, {})[object_id] = version
            if legacy_group_path is not None:
                cls._serialized_legacy_group_pins.setdefault(key, {})[
                    legacy_group_path
                ] = version

    @classmethod
    def active(cls, path: str | os.PathLike[str]) -> WorkspaceStore | None:
        """Return the store that owns *path*, if this process has one."""
        with cls._active_lock:
            store = cls._active.get(cls._key(path))
        if store is None:
            return None
        with store.lock:
            return None if store.closed else store

    def _close_pending_reader_caches(self) -> None:
        """Release local caches before this store opens their shared path."""
        with self._active_lock:
            readers = tuple(self._pending_readers.get(self._key(self._path), ()))
        for reader in readers:
            reader.close()

    @classmethod
    def register_path_reader(
        cls,
        path: str | os.PathLike[str],
        reader: typing.Any,
    ) -> WorkspaceStore | None:
        """Register a reader and return the active store for its path."""
        key = cls._key(path)
        with cls._active_lock:
            store = cls._active.get(key)
            if store is None or store.closed:
                cls._pending_readers.setdefault(key, weakref.WeakSet()).add(reader)
                return None
        return store

    @classmethod
    def unregister_path_reader(
        cls,
        path: str | os.PathLike[str],
        reader: typing.Any,
    ) -> None:
        """Remove a reader that is not attached to an active store."""
        key = cls._key(path)
        with cls._active_lock:
            readers = cls._pending_readers.get(key)
            if readers is None:
                return
            readers.discard(reader)
            if not readers:
                cls._pending_readers.pop(key, None)

    @classmethod
    def _before_fork(cls) -> None:
        """Close inherited HDF5 handles before a process forks."""
        with cls._active_lock:
            stores = tuple(
                sorted(
                    (store for store in cls._active.values() if not store.closed),
                    key=lambda store: str(store.path),
                )
            )
        acquired: list[WorkspaceStore] = []
        try:
            for store in stores:
                store._write_lock.acquire()
                store._lock.acquire()
                acquired.append(store)
            for store in stores:
                store._release_handle()
        except Exception:
            for store in reversed(acquired):
                store._lock.release()
                store._write_lock.release()
            raise
        cls._fork_stores = stores

    @classmethod
    def _after_fork_parent(cls) -> None:
        for store in reversed(cls._fork_stores):
            store._lock.release()
            store._write_lock.release()
        cls._fork_stores = ()

    @classmethod
    def _after_fork_child(cls) -> None:
        for store in cls._fork_stores:
            store._h5_file = None
            store._state = "closed"
            store._lock = threading.RLock()
            store._access_condition = threading.Condition(store._lock)
            store._write_lock = threading.RLock()
            store._write_owner_thread = None
            store._write_pending = False
            store._write_opening = False
        cls._active = weakref.WeakValueDictionary()
        cls._pending_readers = {}
        cls._active_lock = threading.RLock()
        cls._fork_stores = ()

    @property
    def path(self) -> pathlib.Path:
        return self._path

    @property
    def lock(self) -> threading.RLock:
        return self._lock

    @property
    def write_lock(self) -> threading.RLock:
        """Serialize complete saves and maintenance operations."""
        return self._write_lock

    @property
    def locking_supported(self) -> bool:
        """Return whether required HDF5 locks work for this workspace path."""
        return self._locking_supported

    @property
    def write_in_progress(self) -> bool:
        """Return whether this store is waiting to write or is writing."""
        return self._write_pending or self._write_depth > 0

    @property
    def closed(self) -> bool:
        """Return whether this store released ownership of its path."""
        return self._state == "closed"

    @property
    def conflicted(self) -> bool:
        """Return whether the workspace path changed outside this store."""
        return self._state == "conflicted"

    @property
    def h5_file(self) -> typing.Any:
        """Return the current document handle.

        The handle is read-only outside :meth:`write_session`.
        """
        if self.conflicted:
            raise WorkspaceStoreConflictError(
                f"Workspace store no longer owns its path: {self._path}"
            )
        if self.closed:
            raise RuntimeError("Workspace store is closed")
        return self._ensure_read_handle()

    @property
    def read_h5_file(self) -> typing.Any:
        """Return the readable session handle, including during recovery."""
        if self.closed:
            raise RuntimeError("Workspace store has no readable handle")
        return self._ensure_read_handle()

    @property
    def workspace_id(self) -> str | None:
        """Return the stored identity, or ``None`` before first publication."""
        return self._workspace_id

    @property
    def handle_generation(self) -> int:
        """Return a value that changes each time the HDF5 handle reopens."""
        return self._handle_generation

    @property
    def recovery_path(self) -> pathlib.Path | None:
        """Return the temporary document retained for read-only recovery."""
        with self._lock:
            return self._recovery_path

    def _register(self) -> None:
        key = self._key(self._path)
        with self._lock:
            with self._active_lock:
                existing = self._active.get(key)
                if existing is not None and existing is not self:
                    self._close_handle()
                    raise RuntimeError(
                        f"Workspace already has an active store: {self._path}"
                    )
                self._active[key] = self
                pending_readers = tuple(self._pending_readers.pop(key, ()))
            for reader in pending_readers:
                reader._attach_store(self)

    def _unregister(self, path: pathlib.Path | None = None) -> None:
        key = self._key(self._path if path is None else path)
        with self._active_lock:
            if self._active.get(key) is self:
                self._active.pop(key, None)

    @staticmethod
    def _ensure_workspace_id(h5_file: typing.Any, preferred: str | None = None) -> str:
        workspace_id = preferred or h5_file.attrs.get(
            _persistence_constants.WORKSPACE_ID_ATTR
        )
        if isinstance(workspace_id, bytes):
            workspace_id = workspace_id.decode()
        if not isinstance(workspace_id, str) or not workspace_id:
            workspace_id = uuid.uuid4().hex
        if h5_file.attrs.get(_persistence_constants.WORKSPACE_ID_ATTR) != workspace_id:
            h5_file.attrs[_persistence_constants.WORKSPACE_ID_ATTR] = workspace_id
            h5_file.flush()
        return workspace_id

    @staticmethod
    def _workspace_id_from_file(h5_file: typing.Any) -> str | None:
        workspace_id = h5_file.attrs.get(_persistence_constants.WORKSPACE_ID_ATTR)
        if isinstance(workspace_id, bytes):
            workspace_id = workspace_id.decode()
        if isinstance(workspace_id, str) and workspace_id:
            return workspace_id
        return None

    @staticmethod
    def format_attrs_match(h5_file: typing.Any, schema_version: int) -> bool:
        version = h5_file.attrs.get("erlab_version")
        expected = str(erlab.__version__)
        return (
            isinstance(version, str | bytes)
            and version in (expected, expected.encode())
            and _workspace_schema_version_from_attrs(h5_file.attrs) == schema_version
        )

    @staticmethod
    def _update_format_attrs(h5_file: typing.Any, schema_version: int) -> None:
        values = {
            "imagetool_workspace_schema_version": schema_version,
            "erlab_version": str(erlab.__version__),
        }
        for name, value in values.items():
            if name not in h5_file.attrs:
                h5_file.attrs[name] = value
                continue
            current = h5_file.attrs[name]
            if isinstance(value, str) and isinstance(current, bytes):
                current = current.decode("utf-8")
            if current == value:
                continue
            if isinstance(value, str):
                string_info = h5py.check_string_dtype(h5_file.attrs.get_id(name).dtype)
                if string_info is None or (
                    string_info.length is not None
                    and len(value.encode("utf-8")) > string_info.length
                ):
                    h5_file.attrs[name] = value
                    continue
            h5_file.attrs.modify(name, value)

    def _open_with_lock_detection(
        self,
        mode: str,
        **kwargs: typing.Any,
    ) -> typing.Any:
        try:
            return _wait_for_hdf5_access(
                lambda: h5py.File(self._path, mode, locking=True, **kwargs)
            )
        except OSError as exc:
            if not _is_hdf5_file_lock_unavailable_error(exc):
                raise
        self._locking_supported = False
        return h5py.File(self._path, mode, locking=False, **kwargs)

    def _open(self, *, create: bool, workspace_id: str | None = None) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._locking_supported = True
        if create:
            h5_file = self._open_with_lock_detection(
                "w",
                libver="latest",
                fs_strategy="fsm",
                fs_persist=True,
            )
            self._workspace_id = self._ensure_workspace_id(h5_file, workspace_id)
            self._update_format_attrs(h5_file, _current_workspace_schema_version())
            h5_file.require_group(_persistence_constants.WORKSPACE_OBJECTS_GROUP)
            h5_file.require_group(_persistence_constants.WORKSPACE_STAGING_GROUP)
            h5_file.require_group(_persistence_constants.WORKSPACE_GENERATIONS_GROUP)
            h5_file.flush()
            h5_file.close()
        else:
            with self._open_with_lock_detection("r") as h5_file:
                self._workspace_id = self._workspace_id_from_file(h5_file)
        self._h5_file = None
        path_stat = self._path.stat()
        self._path_identity = (path_stat.st_dev, path_stat.st_ino)
        self._file_state = self._path_state(path_stat)
        self._verified_pair = None
        self._verified_objects = None
        self._gc_pending = None
        self._pending_sync = False
        self._recovery_path = None
        self._state = "open"

    def _ensure_read_handle(self) -> typing.Any:
        if self._h5_file is None:
            source = self._recovery_path or self._path
            self._h5_file = _wait_for_hdf5_access(
                lambda: h5py.File(
                    source,
                    "r",
                    locking="best-effort",
                )
            )
            self._handle_generation += 1
        return self._h5_file

    def _release_handle(self) -> None:
        """Release the current HDF5 handle without closing the store."""
        for reader in tuple(self._readers):
            with contextlib.suppress(Exception):
                reader._close_store_wrapper()
        h5_file = self._h5_file
        self._h5_file = None
        if h5_file is not None:
            with contextlib.suppress(Exception):
                h5_file.close()
        self._handle_generation += 1

    def _prepare_copy_on_write(self) -> pathlib.Path:
        target = self._path.with_name(f".{self._path.name}.write-{uuid.uuid4().hex}")
        shutil.copy2(self._path, target)
        return target

    def _publish_copy_on_write(
        self,
        source: pathlib.Path,
        expected_state: tuple[int, int, int, int],
        *,
        on_contention: Callable[[], None] | None,
    ) -> None:
        def _replace() -> None:
            self._require_path_state(expected_state)
            os.replace(source, self._path)

        _retry_file_access(_replace, on_wait=on_contention)
        path_stat = self._path.stat()
        self._path_identity = (path_stat.st_dev, path_stat.st_ino)
        if os.name == "posix":
            with contextlib.suppress(OSError):
                file_descriptor = os.open(self._path.parent, os.O_RDONLY)
                try:
                    os.fsync(file_descriptor)
                finally:
                    os.close(file_descriptor)

    @contextlib.contextmanager
    def read_session(
        self, *, allow_during_write: bool = False
    ) -> typing.Iterator[typing.Any]:
        """Yield a shared handle while it is stable for the requested read.

        Array workers can read immutable payloads during an established write.
        Metadata readers wait until the complete write is visible.
        The store lock stays held until the read finishes, which serializes the
        shared HDF5 wrappers and makes handle changes wait for the reader.
        """
        with self._access_condition:
            writer_owned = self._write_owner_thread == threading.get_ident()
            while not writer_owned and (
                self._write_opening
                or (self._write_depth > 0 and not allow_during_write)
            ):
                self._access_condition.wait()
            if self.closed:
                raise RuntimeError("Workspace store is closed")
            yield self.read_h5_file

    @contextlib.contextmanager
    def write_session(
        self,
        *,
        on_contention: Callable[[], None] | None = None,
        preserve_checkpoints: bool = False,
    ) -> typing.Iterator[typing.Any]:
        """Yield the only writable handle for one bounded document operation.

        Publication and cleanup leave all surviving checkpoints immutable.
        An arbitrary write can change data under an existing object ID.
        """
        with self._write_lock:
            copy_on_write_path: pathlib.Path | None = None
            expected_path_state: tuple[int, int, int, int] | None = None
            succeeded = False
            with self._access_condition:
                self.require_current_path()
                outermost = self._write_depth == 0
                if not preserve_checkpoints:
                    self._verified_objects = None
                elif outermost and (
                    self._verified_objects is None
                    or self._path_state(self._path.stat()) != self._file_state
                ):
                    self._verified_objects = {}
                if outermost:
                    self._verified_pair = None
                    self._gc_pending = None
                    self._write_pending = True
                    path_identity = self._path_identity
                    if not self._locking_supported and path_identity is None:
                        self._write_pending = False
                        self._access_condition.notify_all()
                        raise RuntimeError("Workspace store has no path identity")
                else:
                    self._write_depth += 1

            if outermost:

                def _begin_open_attempt() -> None:
                    with self._access_condition:
                        self._write_opening = True
                        self._release_handle()

                def _end_failed_open_attempt() -> None:
                    with self._access_condition:
                        self._write_opening = False
                        self._access_condition.notify_all()

                try:
                    if self._locking_supported:
                        h5_file = _wait_for_hdf5_access(
                            lambda: h5py.File(
                                self._path,
                                "r+",
                                locking="best-effort",
                            ),
                            on_wait=on_contention,
                            before_attempt=_begin_open_attempt,
                            after_failed_attempt=_end_failed_open_attempt,
                        )
                    else:
                        with self._access_condition:
                            self._release_handle()
                            self._write_opening = True
                        path_stat = self._path.stat()
                        expected_path_state = self._path_state(path_stat)
                        copy_on_write_path = self._prepare_copy_on_write()
                        h5_file = h5py.File(
                            copy_on_write_path,
                            "r+",
                            locking=False,
                        )
                except BaseException:
                    with self._access_condition:
                        self._write_target_path = None
                        self._write_owner_thread = None
                        self._write_pending = False
                        self._write_opening = False
                        self._access_condition.notify_all()
                    if copy_on_write_path is not None:
                        with contextlib.suppress(OSError):
                            copy_on_write_path.unlink()
                    raise
                with self._access_condition:
                    self._h5_file = h5_file
                    self._write_target_path = copy_on_write_path
                    self._handle_generation += 1
                    self._write_depth = 1
                    self._write_owner_thread = threading.get_ident()
                    self._write_opening = False
                    self._access_condition.notify_all()
            try:
                yield self._h5_file
                succeeded = True
            finally:
                if not succeeded:
                    self._verified_objects = None
                if not outermost:
                    with self._lock:
                        self._write_depth -= 1
                else:
                    try:
                        with self._access_condition:
                            self._write_depth = 0
                            self._write_opening = True
                            try:
                                if succeeded and copy_on_write_path is not None:
                                    self.flush(durable=True)
                            finally:
                                self._release_handle()
                                self._write_target_path = None
                                self._write_owner_thread = None
                        if (
                            succeeded
                            and copy_on_write_path is not None
                            and expected_path_state is not None
                        ):
                            try:
                                self._publish_copy_on_write(
                                    copy_on_write_path,
                                    expected_path_state,
                                    on_contention=on_contention,
                                )
                            except WorkspaceStoreConflictError:
                                try:
                                    self._use_recovery_source(copy_on_write_path)
                                except Exception:
                                    self._mark_conflicted()
                                else:
                                    copy_on_write_path = None
                                raise
                        if succeeded:
                            self._file_state = self._path_state(self._path.stat())
                    except BaseException:
                        self._verified_objects = None
                        raise
                    finally:
                        with self._access_condition:
                            self._write_owner_thread = None
                            self._write_pending = False
                            self._write_opening = False
                            self._access_condition.notify_all()
                        if copy_on_write_path is not None:
                            with contextlib.suppress(OSError):
                                copy_on_write_path.unlink()

    def _close_handle(self) -> None:
        self._release_handle()
        recovery_path = self._recovery_path
        self._recovery_path = None
        if recovery_path is not None:
            with contextlib.suppress(OSError):
                recovery_path.unlink()
        self._state = "closed"

    def _mark_conflicted(self) -> None:
        """Quarantine writes while retaining readable session data."""
        self._state = "conflicted"

    def _use_recovery_source(self, path: pathlib.Path) -> None:
        """Use a prepared document as the read-only source after a conflict."""
        self._close_handle()
        try:
            self._h5_file = h5py.File(
                path,
                "r",
                locking="best-effort",
            )
        except Exception:
            self._h5_file = None
            self._state = "conflicted"
            raise
        self._handle_generation += 1
        self._path_identity = None
        self._recovery_path = path
        self._state = "conflicted"

    def _require_path_identity(self, expected: tuple[int, int]) -> None:
        try:
            path_stat = self._path.stat()
        except OSError as exc:
            raise WorkspaceStoreConflictError(
                f"Open workspace path is no longer available: {self._path}"
            ) from exc
        if (path_stat.st_dev, path_stat.st_ino) != expected:
            raise WorkspaceStoreConflictError(
                f"Open workspace path now identifies another file: {self._path}"
            )

    @staticmethod
    def _path_state(stat: os.stat_result) -> tuple[int, int, int, int]:
        return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns

    def _require_path_state(self, expected: tuple[int, int, int, int]) -> None:
        """Fail if the file changed since the last verified operation."""
        try:
            path_stat = self._path.stat()
        except OSError as exc:
            raise WorkspaceStoreConflictError(
                f"Open workspace path is no longer available: {self._path}"
            ) from exc
        if self._path_state(path_stat) != expected:
            raise WorkspaceStoreConflictError(
                f"Open workspace changed during save: {self._path}"
            )

    def require_current_path(self) -> None:
        """Fail if the open handle is no longer the file at ``path``."""
        if self.conflicted:
            raise WorkspaceStoreConflictError(
                f"Workspace store no longer owns its path: {self._path}"
            )
        if self.closed:
            raise RuntimeError("Workspace store is closed")
        path_identity = self._path_identity
        if path_identity is None:
            raise RuntimeError("Workspace store has no path identity")
        try:
            self._require_path_identity(path_identity)
        except WorkspaceStoreConflictError:
            self._mark_conflicted()
            raise

    def close(self) -> None:
        """Close the document handle and remove this store from the registry."""
        with self._write_lock, self._lock:
            self._unregister()
            self._close_handle()

    def switch_path(self, path: str | os.PathLike[str]) -> None:
        """Open *path* through this store without invalidating store references."""
        new_path = pathlib.Path(path).resolve()
        locking_supported = True
        try:
            new_h5_file = _wait_for_hdf5_access(
                lambda: h5py.File(new_path, "r", locking=True)
            )
        except OSError as exc:
            if not _is_hdf5_file_lock_unavailable_error(exc):
                raise
            locking_supported = False
            new_h5_file = h5py.File(new_path, "r", locking=False)
        with self._write_lock, self._lock, new_h5_file:
            new_stat = new_path.stat()
            new_identity = (new_stat.st_dev, new_stat.st_ino)
            workspace_id = self._workspace_id_from_file(new_h5_file)
            if workspace_id is None:
                raise ValueError("Workspace file has no stable identity")
            with self._active_lock:
                existing = self._active.get(self._key(new_path))
                if existing is not None and existing is not self:
                    raise RuntimeError(
                        f"Workspace already has an active store: {new_path}"
                    )
                old_path = self._path
                self._unregister(old_path)
                self._close_handle()
                self._path = new_path
                self._workspace_id = workspace_id
                self._locking_supported = locking_supported
                self._path_identity = new_identity
                self._file_state = self._path_state(new_stat)
                self._verified_pair = None
                self._verified_objects = None
                self._gc_pending = None
                self._pending_sync = False
                self._recovery_path = None
                self._state = "open"
                self._active[self._key(new_path)] = self

    def _reopen_after_file_operation(self) -> None:
        """Reopen the document after a file operation released its handle."""

        def _reopen() -> None:
            try:
                self._open(create=False)
            except Exception:
                self._close_handle()
                raise

        _retry_file_access(_reopen)

    def replace_from(
        self,
        prepared_path: str | os.PathLike[str],
        replace: Callable[[pathlib.Path, pathlib.Path], None],
        *,
        before_close: Callable[[], None] | None = None,
    ) -> None:
        """Replace this document while its HDF5 handle is closed.

        The store object stays stable, so existing lazy arrays use the reopened
        file after the replacement.
        """
        source = pathlib.Path(prepared_path).resolve()
        with self._write_lock, self._lock:
            if self.conflicted:
                raise WorkspaceStoreConflictError(
                    f"Workspace store no longer owns its path: {self._path}"
                )
            if self.closed:
                raise RuntimeError("Workspace store is closed")
            if before_close is not None:
                try:
                    before_close()
                except WorkspaceStoreConflictError:
                    self._mark_conflicted()
                    raise
            path_identity = self._path_identity
            if path_identity is None:
                raise RuntimeError("Workspace store has no path identity")
            self._release_handle()
            try:
                self._require_path_identity(path_identity)
                replace(source, self._path)
            except WorkspaceStoreConflictError:
                try:
                    self._use_recovery_source(source)
                except Exception:
                    self._mark_conflicted()
                raise
            except Exception as exc:
                try:
                    self._require_path_identity(path_identity)
                except WorkspaceStoreConflictError as conflict:
                    self._mark_conflicted()
                    raise conflict from exc
                try:
                    self._reopen_after_file_operation()
                except Exception:
                    try:
                        self._use_recovery_source(source)
                    except Exception:
                        self._mark_conflicted()
                raise
            else:
                try:
                    self._reopen_after_file_operation()
                except Exception as exc:
                    raise WorkspaceStoreReopenError(
                        "Workspace was replaced but could not be reopened: "
                        f"{self._path}"
                    ) from exc

    def acquire_object(self, object_id: str) -> None:
        """Keep a payload object reachable while a lazy array uses it."""
        with self._lock:
            self._object_leases[object_id] = self._object_leases.get(object_id, 0) + 1

    def register_reader(self, reader: object) -> None:
        """Register a lazy reader that must refresh when this store reopens."""
        with self._lock:
            self._readers.add(reader)

    def rebind_legacy_readers(
        self,
        legacy_reader_rebindings: Mapping[str, str],
        *,
        validate: bool = True,
    ) -> None:
        """Retarget unchanged legacy readers to immutable payload objects.

        The caller must supply only mappings whose object contains the same array
        values as the legacy group. Retargeting keeps existing xarray and Dask
        graphs usable without retaining a second physical payload copy.
        """
        if not legacy_reader_rebindings:
            return
        with self._write_lock, self._lock:
            readers = tuple(self._readers)
            rebindings = tuple(
                (reader, legacy_reader_rebindings.get(reader.legacy_group_path))
                for reader in readers
            )
            if validate:
                with self.read_session() as h5_file:
                    missing = [
                        object_id
                        for object_id in set(legacy_reader_rebindings.values())
                        if self.object_path(object_id).strip("/") not in h5_file
                    ]
                if missing:
                    raise KeyError(f"Workspace object {missing[0]!r} is missing")
            for reader, object_id in rebindings:
                if object_id is not None:
                    reader._rebind_legacy_group_to_object(object_id)

    def pin_serialized_reader_reference(
        self,
        *,
        object_id: str | None,
        legacy_group_path: str | None,
    ) -> None:
        """Pin one exported reader without racing workspace compaction."""
        with self._lock:
            if self.closed or self.conflicted:
                raise WorkspaceReaderUnavailableError(
                    "The workspace changed before its Dask reader was exported"
                )
            with self.read_session() as h5_file:
                if (
                    object_id is not None
                    and self.object_path(object_id).strip("/") not in h5_file
                ):
                    raise WorkspaceReaderUnavailableError(
                        "The workspace payload was compacted before its Dask reader "
                        "was exported"
                    )
                if (
                    legacy_group_path is not None
                    and legacy_group_path.strip("/") not in h5_file
                ):
                    raise WorkspaceReaderUnavailableError(
                        "The workspace payload was compacted before its Dask reader "
                        "was exported"
                    )
            self.pin_serialized_reader(
                workspace_id=self.workspace_id,
                path=self.path,
                object_id=object_id,
                legacy_group_path=legacy_group_path,
            )

    def unregister_reader(self, reader: object) -> None:
        """Remove a reader that no longer uses this store."""
        with self._lock:
            self._readers.discard(reader)

    def release_object(self, object_id: str) -> None:
        """Release one lazy-array reference to a payload object."""
        with self._lock:
            count = self._object_leases.get(object_id, 0)
            if count <= 1:
                self._object_leases.pop(object_id, None)
            else:
                self._object_leases[object_id] = count - 1

    @property
    def leased_object_ids(self) -> frozenset[str]:
        with self._lock:
            return frozenset(self._object_leases)

    def _serialization_keys(self) -> tuple[str, ...]:
        path_key = self._serialization_key(None, self._path)
        if self._workspace_id is None:
            return (path_key,)
        return (self._serialization_key(self._workspace_id, self._path), path_key)

    def serialized_reader_pin_snapshot(self) -> _SerializedReaderPinSnapshot:
        """Return the newest pin version for each exported reader target."""
        with self._active_lock:
            object_versions: dict[str, int] = {}
            legacy_group_versions: dict[str, int] = {}
            for key in self._serialization_keys():
                for object_id, version in self._serialized_object_pins.get(
                    key, {}
                ).items():
                    object_versions[object_id] = max(
                        version, object_versions.get(object_id, -1)
                    )
                for group_path, version in self._serialized_legacy_group_pins.get(
                    key, {}
                ).items():
                    legacy_group_versions[group_path] = max(
                        version, legacy_group_versions.get(group_path, -1)
                    )
            return _SerializedReaderPinSnapshot(
                object_versions=object_versions,
                legacy_group_versions=legacy_group_versions,
            )

    def release_serialized_reader_pins(
        self,
        snapshot: _SerializedReaderPinSnapshot,
    ) -> None:
        """Release a confirmed snapshot of serialized reader pins."""
        with self._active_lock:
            for key in self._serialization_keys():
                pinned_objects = self._serialized_object_pins.get(key)
                if pinned_objects is not None:
                    for (
                        object_id,
                        confirmed_version,
                    ) in snapshot.object_versions.items():
                        current_version = pinned_objects.get(object_id)
                        if (
                            current_version is not None
                            and current_version <= confirmed_version
                        ):
                            pinned_objects.pop(object_id, None)
                    if not pinned_objects:
                        self._serialized_object_pins.pop(key, None)
                pinned_groups = self._serialized_legacy_group_pins.get(key)
                if pinned_groups is not None:
                    for (
                        group_path,
                        confirmed_version,
                    ) in snapshot.legacy_group_versions.items():
                        current_version = pinned_groups.get(group_path)
                        if (
                            current_version is not None
                            and current_version <= confirmed_version
                        ):
                            pinned_groups.pop(group_path, None)
                    if not pinned_groups:
                        self._serialized_legacy_group_pins.pop(key, None)

    @property
    def leased_legacy_group_candidates(self) -> frozenset[str]:
        """Return legacy reader paths without inspecting the workspace file."""
        with self._lock:
            return frozenset(
                path
                for reader in self._readers
                if (path := reader.legacy_group_path) not in {None, "/"}
            )

    @property
    def leased_legacy_group_paths(self) -> frozenset[str]:
        """Return old-format payload groups that still have lazy readers."""
        paths = self.leased_legacy_group_candidates
        if not paths:
            return frozenset()
        with self.read_session() as h5_file:
            return frozenset(
                path
                for path in paths
                if path.strip("/") in h5_file
                and isinstance(h5_file[path], h5py.Group)
                and any(
                    isinstance(item, h5py.Dataset) for item in h5_file[path].values()
                )
            )

    @staticmethod
    def object_path(object_id: str) -> str:
        if (
            not object_id
            or "/" in object_id
            or "\x00" in object_id
            or object_id in {".", ".."}
        ):
            raise ValueError("Workspace object ID must be one path component")
        return f"/{_persistence_constants.WORKSPACE_OBJECTS_GROUP}/{object_id}"

    @staticmethod
    def _manifest_text(manifest: Mapping[str, typing.Any]) -> str:
        return json.dumps(manifest, sort_keys=True, separators=(",", ":"))

    @classmethod
    def encode_manifest(cls, manifest: Mapping[str, typing.Any]) -> _EncodedManifest:
        """Encode once for both comparison and publication."""
        data = dict(manifest)
        # Compaction preserves the original schema until the next ordinary save.
        version = data.setdefault("schema_version", _current_workspace_schema_version())
        data.pop("generation", None)
        if version < 8:
            return _EncodedManifest(cls._manifest_text(data).encode())
        del data["schema_version"]
        windows, layout = _split_workspace_display(data)
        body = cls._manifest_text(data).encode()
        root = {
            "schema_version": version,
            "body_sha256": hashlib.sha256(body).hexdigest(),
            "windows": windows,
            "layout": layout,
        }
        return _EncodedManifest(cls._manifest_text(root).encode(), body)

    @staticmethod
    def _write_metadata(group: typing.Any, name: str, encoded: bytes) -> None:
        dataset = group.create_dataset(
            name,
            data=encoded,
            dtype=h5py.string_dtype(encoding="utf-8", length=len(encoded)),
        )
        if name == "manifest":
            dataset.attrs.create(
                "sha256",
                hashlib.sha256(encoded).hexdigest().encode("ascii"),
                dtype="S64",
            )

    @staticmethod
    def _generation_item(group: typing.Any, name: str) -> typing.Any:
        """Distinguish a missing link from a failure to open an existing object."""
        if (
            not isinstance(group, h5py.Group)
            or group.get(name, getclass=True, getlink=True) is not h5py.HardLink
        ):
            raise _InvalidGeneration(f"Workspace generation has no {name}")
        return group[name]

    @classmethod
    def _read_root(
        cls, group: typing.Any, *, expected_checksum: str | None = None
    ) -> dict[str, typing.Any]:
        dataset = cls._generation_item(group, "manifest")
        if not isinstance(dataset, h5py.Dataset):
            raise _InvalidGeneration("Workspace generation manifest is not a dataset")
        raw = dataset[()]
        if not isinstance(raw, bytes):
            raise _InvalidGeneration("Workspace generation manifest is not text")
        attrs = dataset.attrs
        if "sha256" not in attrs:
            raise _InvalidGeneration("Workspace generation has no manifest checksum")
        expected = attrs["sha256"]
        checksum = hashlib.sha256(raw).hexdigest()
        if not isinstance(expected, str | bytes) or expected not in (
            checksum,
            checksum.encode(),
        ):
            raise _InvalidGeneration(
                "Workspace generation manifest checksum does not match"
            )
        if expected_checksum is not None and checksum != expected_checksum:
            raise WorkspaceStoreConflictError("The workspace manifest changed")
        check_fields = _unique_fields if "body" in group else None
        try:
            manifest = json.loads(raw, object_pairs_hook=check_fields)
        except ValueError as exc:
            raise _InvalidGeneration(str(exc)) from exc
        if not isinstance(manifest, dict):
            raise _InvalidGeneration("Workspace generation manifest is not an object")
        version = manifest.get("schema_version")
        if not isinstance(
            version, int
        ) or not _workspace_schema_uses_immutable_generations(version):
            raise _InvalidGeneration("Workspace generation has an unsupported schema")
        return manifest

    @classmethod
    def _body_bytes(cls, group: typing.Any, checksum: str) -> bytes:
        body = cls._generation_item(group, "body")
        if not isinstance(body, h5py.Dataset):
            raise _InvalidGeneration("Workspace generation has no body")
        raw = body[()]
        if not isinstance(raw, bytes) or hashlib.sha256(raw).hexdigest() != checksum:
            raise _InvalidGeneration(
                "Workspace generation body checksum does not match"
            )
        return raw

    @staticmethod
    def _restore_manifest(
        root: dict[str, typing.Any], body: bytes
    ) -> dict[str, typing.Any]:
        manifest = json.loads(body)
        if not isinstance(manifest, dict):
            raise TypeError("Workspace generation body is not an object")
        manifest["schema_version"] = root["schema_version"]
        return _apply_workspace_display(
            manifest, root["windows"], root["layout"], restoring=True
        )

    @staticmethod
    def _checkpoint_attribute(attrs: h5py.AttributeManager, key: str) -> typing.Any:
        """Distinguish absent metadata from a read error on an existing key."""
        if key not in attrs:
            raise _InvalidGeneration(f"Workspace revision has no {key}")
        return attrs[key]

    @classmethod
    def _payload_arrays(
        cls, group: h5py.Group, *, window: bool = False
    ) -> dict[str, h5py.Dataset]:
        """Check local variables and the netCDF dimensions they actually use."""
        arrays = {}
        scales = {}
        for name in group:
            array = cls._generation_item(group, name)
            # NetCDF can give complex arrays a shared named datatype.
            if isinstance(array, h5py.Datatype):
                continue
            if not isinstance(array, h5py.Dataset) or array.shape is None:
                raise _InvalidGeneration("Workspace variable is missing")
            if array.is_virtual or array.external:
                raise _InvalidGeneration("A workspace array needs local data")
            arrays[name] = array
            if array.is_scale:
                dim = cls._checkpoint_attribute(array.attrs, "_Netcdf4Dimid")
                if not isinstance(dim, (int, np.integer)) or dim in scales:
                    raise _InvalidGeneration("Invalid workspace dimension ID")
                scales[dim] = array

        for name, array in arrays.items():
            if (
                not array.ndim
                or array.is_scale
                or (window and _independent_item_dimension(name, array) is not None)
            ):
                continue
            # A missing dimension can leave a reference behind. Match the
            # declared dimension to its attached scale, even on a square image.
            ids = np.asarray(
                cls._checkpoint_attribute(array.attrs, "_Netcdf4Coordinates")
            ).reshape(-1)
            if ids.dtype.kind not in "iu" or ids.size != array.ndim:
                raise _InvalidGeneration("Invalid workspace coordinate IDs")
            for axis, dim in enumerate(ids):
                scale = scales.get(dim)
                if (
                    scale is None
                    or scale.shape[:1] != (array.shape[axis],)
                    or len(array.dims[axis]) != 1
                    or array.dims[axis][0] != scale
                ):
                    raise _InvalidGeneration("Invalid workspace dimension")
        return arrays

    @staticmethod
    def _variable_shape(array: h5py.Dataset, rank: int) -> tuple[int, ...]:
        # A netCDF character array stores string width on its last axis.
        if array.dtype == np.dtype("S1") and array.ndim == rank + 1:
            return array.shape[:-1]
        return array.shape

    @classmethod
    def _private_coordinates(
        cls, arrays: Mapping[str, h5py.Dataset], key: str
    ) -> dict[str, str]:
        """Check the dimensions used to restore each encoded coordinate name."""
        records = _netcdf.private_coord_records_from_attrs(arrays[key].attrs)
        if records is None:
            return {}
        if not records:
            raise _InvalidGeneration("Invalid workspace coordinate mapping")
        aliases = {}
        for record in records:
            public = record["coord_name"]
            stored = record["variable_name"]
            dims = record["dims"]
            array = arrays.get(stored)
            # Equally long axes can hide a move to the wrong dimension.
            if (
                public in aliases
                or stored == key
                or array is None
                or array.is_scale
                or len(cls._variable_shape(array, len(dims))) != len(dims)
                or any(
                    len(array.dims[axis]) != 1 or arrays.get(dim) != array.dims[axis][0]
                    for axis, dim in enumerate(dims)
                )
            ):
                raise _InvalidGeneration("Invalid workspace coordinate dimensions")
            aliases[public] = stored
        return aliases

    @staticmethod
    def _check_coordinate_links(array: h5py.Dataset, auxiliary: set[str]) -> None:
        # A dataset alone cannot restore an auxiliary coordinate. The data
        # variable must name it, or the reader treats it as a separate array.
        attrs = array.attrs
        # AttributeManager.get hides KeyError on an existing attribute.
        links = ""
        if "coordinates" in attrs:
            links = attrs["coordinates"]
        if isinstance(links, bytes):
            links = links.decode(errors="replace")
        if isinstance(links, str):
            names = set(links.split())
            if names == auxiliary:
                return
            # Released files can name the attached dimension scales as well.
            if auxiliary <= names and names - auxiliary <= {
                dim[0].name.rsplit("/", 1)[-1] for dim in array.dims if len(dim) == 1
            }:
                return
        raise _InvalidGeneration("Invalid workspace coordinate associations")

    @classmethod
    def _check_window(
        cls, group: h5py.Group, *, tool: bool, variables: frozenset[str] = frozenset()
    ) -> set[str]:
        key = (
            _persistence_constants.SAVED_TOOL_DATA_NAME
            if tool
            else _persistence_constants.ITOOL_DATA_NAME
        )
        arrays = cls._payload_arrays(group, window=True)
        if key not in arrays or arrays[key].is_scale:
            raise _InvalidGeneration("Workspace window has no data array")
        if any(name not in arrays or arrays[name].is_scale for name in variables):
            raise _InvalidGeneration("Workspace tool variable is missing")
        # An embedded scan needs the same associations in an editor and in
        # an ImageTool. Other tool items have independent dimensions.
        coords = set()
        placeholders = set()
        for name, item in arrays.items():
            if item.is_scale:
                continue
            dim = _independent_item_dimension(name, item)
            if dim == _persistence_constants.SAVED_TOOL_DATA_REFERENCE_DIM:
                placeholders.add(name)
            elif name != key and dim is None:
                coords.add(name)
        for name in cls._private_coordinates(arrays, key).values():
            if name not in coords:
                raise _InvalidGeneration("Missing private workspace coordinate")
            coords.remove(name)
        if key in placeholders:
            # The referenced array supplies its own coordinates. This group
            # can still contain a separate fit report.
            coords.clear()
        elif tool and coords:
            # Separate reports (e.g. a serialized fit) use dimensions that
            # are absent from the primary data and cannot be its coordinates.
            def axes(item: h5py.Dataset) -> set[int]:
                if not item.ndim:
                    return set()
                return set(np.asarray(item.attrs["_Netcdf4Coordinates"]).flat)

            dims = axes(arrays[key])
            coords = {name for name in coords if axes(arrays[name]) <= dims}
        cls._check_coordinate_links(arrays[key], coords)
        return placeholders

    @staticmethod
    def _window_references(
        attrs: Mapping[typing.Any, typing.Any], *, tool: bool
    ) -> frozenset[str]:
        """Check the metadata used by from_dataset without importing a tool."""
        keys = _TOOL_FIELDS if tool else _IMAGE_FIELDS
        for key in keys:
            if key not in attrs:
                raise _InvalidGeneration(f"Missing workspace {key}")
        state = attrs[keys[0]]
        try:
            json.loads(state)
        except (TypeError, ValueError) as exc:
            raise _InvalidGeneration("Invalid workspace window state") from exc
        key = _persistence_constants.TOOL_DATA_REFERENCES_ATTR
        if not tool or key not in attrs:
            return frozenset()
        raw = attrs[key]
        try:
            return frozenset(_serialization.decode_tool_data_references(raw))
        except (TypeError, ValueError) as exc:
            raise _InvalidGeneration("Invalid tool references") from exc

    @classmethod
    def _check_revision(cls, group: h5py.Group, *, legacy_layout: bool) -> None:
        """Check the checkpoint reader's inputs without reading scientific values."""
        key = _persistence_constants.ITOOL_DATA_NAME
        arrays = cls._payload_arrays(group)
        if key not in arrays:
            raise _InvalidGeneration("Workspace revision has no data array")
        attrs = group.attrs
        coordinates = _persistence_constants.WORKSPACE_REVISION_COORDINATES_ATTR
        name = cls._checkpoint_attribute(attrs, "revision_data_name")
        coords = cls._checkpoint_attribute(attrs, coordinates)
        chunks = (
            None
            if legacy_layout and "revision_chunks" not in attrs
            else cls._checkpoint_attribute(attrs, "revision_chunks")
        )
        try:
            _, names = _revision_metadata(name, coords)
            layouts = (
                _serialization.calculation_chunk_layouts(chunks)
                if chunks is not None
                else {}
            )
        except (KeyError, ValueError, TypeError, OverflowError) as exc:
            raise _InvalidGeneration("Invalid workspace revision metadata") from exc

        variables = {*names, key}
        if chunks is not None and layouts.keys() != variables:
            raise _InvalidGeneration(
                "Workspace revision variables do not match the calculation"
            )
        aliases = cls._private_coordinates(arrays, key)
        if not aliases.keys() <= names:
            raise _InvalidGeneration("Unexpected private workspace coordinate")
        auxiliary = {
            name
            for name in names
            if name not in aliases and name in arrays and not arrays[name].is_scale
        }
        cls._check_coordinate_links(arrays[key], auxiliary)
        for variable in variables:
            stored = (
                aliases.get(variable, variable)
                if isinstance(variable, str)
                else variable
            )
            if stored not in arrays:
                raise _InvalidGeneration("Workspace variable is missing")
            layout = layouts.get(variable)
            if layout is not None and tuple(map(sum, layout)) != cls._variable_shape(
                arrays[stored], len(layout)
            ):
                raise _InvalidGeneration(
                    "Workspace revision chunks do not match the array"
                )

    @classmethod
    def _read_manifest(
        cls,
        group: typing.Any,
        *,
        expected_checksum: str | None = None,
        checked_objects: dict[str, _PayloadCheck] | None = None,
    ) -> dict[str, typing.Any]:
        manifest = cls._read_metadata(group, expected_checksum=expected_checksum)
        cls._check_objects(group.file, manifest, checked_objects)
        return manifest

    @classmethod
    def _read_metadata(
        cls, group: typing.Any, *, expected_checksum: str | None = None
    ) -> dict[str, typing.Any]:
        root = cls._read_root(group, expected_checksum=expected_checksum)
        body = None
        if root["schema_version"] >= 8:
            if root.keys() != {"schema_version", "body_sha256", "windows", "layout"}:
                raise _InvalidGeneration("Invalid workspace display manifest")
            body = cls._body_bytes(group, root["body_sha256"])

        # Keep HDF5 reads outside format validation. Even a KeyError while
        # reading a dataset must stop cleanup and preserve both generations.
        try:
            manifest = root if body is None else cls._restore_manifest(root, body)
        except (KeyError, TypeError, ValueError) as exc:
            raise _InvalidGeneration(str(exc)) from exc
        return manifest

    @classmethod
    def _check_objects(
        cls,
        file: typing.Any,
        manifest: dict[str, typing.Any],
        checked_objects: dict[str, _PayloadCheck] | None = None,
    ) -> None:
        """Verify the physical data needed to reopen a committed manifest."""
        try:
            required = cls._required_objects(manifest)
        except (KeyError, TypeError, ValueError) as exc:
            raise _InvalidGeneration(str(exc)) from exc
        if checked_objects is not None:
            required = {
                key: kind
                for key, kind in required.items()
                if checked_objects.get(key) != kind
            }
        if not required:
            return
        objects = cls._generation_item(
            file, _persistence_constants.WORKSPACE_OBJECTS_GROUP
        )
        for key, check in required.items():
            group = cls._payload_group(objects, key)
            if check.kind == "revision":
                cls._check_revision(group, legacy_layout=check.legacy_layout)
                continue
            tool = check.kind == "tool"
            references = check.references
            if references is None:
                references = cls._window_references(group.attrs, tool=tool)
            if references != cls._check_window(
                group, tool=tool, variables=check.variables
            ):
                raise _InvalidGeneration("Missing tool data or reference")
        if checked_objects is not None:
            checked_objects.update(required)

    @classmethod
    def _payload_group(cls, objects: h5py.Group, key: str) -> h5py.Group:
        if key in objects and isinstance(
            group := cls._generation_item(objects, key), h5py.Group
        ):
            return group
        raise _InvalidGeneration("Workspace generation payload object is missing")

    @staticmethod
    def _generation_names(h5_file: typing.Any) -> list[str]:
        return sorted(
            name
            for name in h5_file.get(
                _persistence_constants.WORKSPACE_GENERATIONS_GROUP, ()
            )
            if len(name) == _persistence_constants.WORKSPACE_GENERATION_WIDTH
            and name.isdigit()
        )

    def remember_objects(
        self, generation: _WorkspaceGeneration, before_read: os.stat_result
    ) -> None:
        """Carry the header reader's checks into the newly associated store."""
        if not self._write_depth and self._path_state(before_read) == self._file_state:
            self._verified_objects = self._required_objects(generation.manifest)

    def matching_generation(
        self, h5_file: typing.Any, encoded: _EncodedManifest
    ) -> _WorkspaceGeneration | None:
        """Only a valid newest commit can make a save redundant."""
        names = self._generation_names(h5_file)
        if not names:
            return None
        checksum = hashlib.sha256(encoded.root).hexdigest()
        try:
            groups = h5_file[_persistence_constants.WORKSPACE_GENERATIONS_GROUP]
            group = self._generation_item(groups, names[-1])
            if self._path_state(self._path.stat()) != self._file_state:
                self._verified_objects = None
            manifest = self._read_manifest(
                group,
                expected_checksum=checksum,
                checked_objects=self._verified_objects,
            )
        except (_InvalidGeneration, WorkspaceStoreConflictError):
            # Do not silently reuse an older commit if the latest one is damaged.
            return None
        # A failed in-place save can leave a readable commit after the move.
        # Only adopt it after the operating system accepts the retry.
        if self._pending_sync:
            self.flush(durable=True)
        self._file_state = self._path_state(self._path.stat())
        self._gc_pending = None
        return _WorkspaceGeneration(
            int(names[-1]),
            manifest,
            checksum,
            needs_gc=len(names) > 2,
        )

    def generations(self) -> tuple[_WorkspaceGeneration, ...]:
        """Return all valid committed generations in ascending order."""
        with self.read_session() as h5_file:
            # Immutable objects can be shared by every generation in this read.
            checked = (
                self._verified_objects
                if self._write_depth and self._verified_objects is not None
                else {}
            )
            generations = list(self._valid_generations(h5_file, checked))
            generations.reverse()
            return tuple(generations)

    @classmethod
    def _valid_generations(
        cls, h5_file: typing.Any, checked: dict[str, _PayloadCheck] | None = None
    ) -> typing.Iterator[_WorkspaceGeneration]:
        """Check the most recent commit first. Keep the recovery decision with it."""
        names = cls._generation_names(h5_file)
        for name in reversed(names):
            with contextlib.suppress(_InvalidGeneration):
                root = h5_file[_persistence_constants.WORKSPACE_GENERATIONS_GROUP]
                group = cls._generation_item(root, name)
                manifest = cls._read_manifest(group, checked_objects=checked)
                checksum = None
                recovered = name != names[-1]
                if (
                    not recovered
                    and manifest["schema_version"] >= 8
                    and cls.format_attrs_match(h5_file, manifest["schema_version"])
                ):
                    checksum = group["manifest"].attrs["sha256"]
                    if isinstance(checksum, bytes):
                        checksum = checksum.decode()
                yield _WorkspaceGeneration(
                    int(name), manifest, checksum, recovered=recovered
                )

    @classmethod
    def read_generation(cls, h5_file: typing.Any) -> _WorkspaceGeneration:
        """Read the newest valid generation, including whether recovery was needed."""
        if _persistence_constants.WORKSPACE_GENERATIONS_GROUP not in h5_file:
            raise ValueError("Workspace has no committed generation")
        if (saved := next(cls._valid_generations(h5_file), None)) is not None:
            return saved
        raise NoValidGenerationError("Workspace has no valid committed generation")

    @classmethod
    def recoverable_images(cls, file: h5py.File) -> list[dict[str, typing.Any]]:
        """Find local image arrays from a single verified window list for salvage."""
        root = cls._generation_item(
            file, _persistence_constants.WORKSPACE_GENERATIONS_GROUP
        )
        for name in reversed(cls._generation_names(file)):
            try:
                manifest = cls._read_metadata(cls._generation_item(root, name))
            except _InvalidGeneration:
                continue
            nodes = manifest.get("nodes")
            if not isinstance(nodes, list):
                continue
            images = []
            for entry in nodes:
                if (
                    not isinstance(entry, dict)
                    or entry.get("kind") != "imagetool"
                    or not isinstance(entry.get("path"), str)
                ):
                    continue
                try:
                    key = cls._node_object_id(entry)
                except ValueError:
                    continue
                try:
                    objects = cls._generation_item(
                        file, _persistence_constants.WORKSPACE_OBJECTS_GROUP
                    )
                    cls._check_window(cls._payload_group(objects, key), tool=False)
                except _InvalidGeneration:
                    continue
                images.append(entry)
            if images:
                return images
        return []

    def current_generation(self) -> _WorkspaceGeneration:
        """Return the newest valid committed generation."""
        with self.read_session() as h5_file:
            return self.read_generation(h5_file)

    @contextlib.contextmanager
    def _stage_generation(self, sequence: int) -> typing.Iterator[typing.Any]:
        """Publish only after the caller has verified the staged metadata."""
        staging_root = self.h5_file.require_group(
            _persistence_constants.WORKSPACE_STAGING_GROUP
        )
        staging_name = uuid.uuid4().hex
        staging = staging_root.create_group(staging_name)
        try:
            yield staging
            self.flush()
            name = f"{sequence:0{_persistence_constants.WORKSPACE_GENERATION_WIDTH}d}"
            self.h5_file.move(
                staging.name,
                f"/{_persistence_constants.WORKSPACE_GENERATIONS_GROUP}/{name}",
            )
            # With copy-on-write the destination is untouched until sync succeeds.
            self._pending_sync = self._write_target_path is None
        except Exception:
            with contextlib.suppress(Exception):
                del staging_root[staging_name]
                self.flush()
            raise

    def publish(
        self, manifest: Mapping[str, typing.Any] | _EncodedManifest
    ) -> _WorkspaceGeneration:
        """Publish one completed manifest as the newest generation."""
        encoded = (
            manifest
            if isinstance(manifest, _EncodedManifest)
            else self.encode_manifest(manifest)
        )
        with self.write_session(preserve_checkpoints=True):
            if self._workspace_id is None:
                self._workspace_id = self._ensure_workspace_id(self.h5_file)
            self.h5_file.require_group(
                _persistence_constants.WORKSPACE_GENERATIONS_GROUP
            )
            names = self._generation_names(self.h5_file)
            sequence = int(names[-1]) + 1 if names else 1
            with self._stage_generation(sequence) as staging:
                if encoded.body is not None:
                    self._write_metadata(staging, "body", encoded.body)
                self._write_metadata(staging, "manifest", encoded.root)
                generation_manifest = self._read_manifest(
                    staging, checked_objects=self._verified_objects
                )
            self._update_format_attrs(
                self.h5_file, generation_manifest["schema_version"]
            )
            self.flush(durable=True)
            return _WorkspaceGeneration(
                sequence, generation_manifest, hashlib.sha256(encoded.root).hexdigest()
            )

    def _display_root(
        self, h5_file: typing.Any, base: _WorkspaceGeneration
    ) -> tuple[list[str], dict[str, typing.Any]]:
        names = self._generation_names(h5_file)
        if (
            self.workspace_id is None
            or self._workspace_id_from_file(h5_file) != self.workspace_id
            or not names
            or int(names[-1]) != base.sequence
            or base.root_checksum is None
        ):
            raise WorkspaceStoreConflictError("The saved workspace changed")
        latest = h5_file[_persistence_constants.WORKSPACE_GENERATIONS_GROUP][names[-1]]
        return names, self._read_root(latest, expected_checksum=base.root_checksum)

    def _stage_display_body(
        self,
        staging: typing.Any,
        groups: typing.Any,
        names: list[str],
        checksum: str,
        body: bytes | None,
    ) -> bool:
        """Use the older independent copy when both checksums match."""
        latest = groups[names[-1]]
        if len(names) >= 2:
            with contextlib.suppress(_InvalidGeneration):
                previous = self._generation_item(groups, names[-2])
                candidate = self._generation_item(previous, "body")
                if (
                    candidate.id != latest["body"].id
                    and self._read_root(previous).get("body_sha256") == checksum
                ):
                    if body is not None:
                        self._body_bytes(previous, checksum)
                    staging["body"] = candidate
                    return True
        if body is None:
            body = self._body_bytes(latest, checksum)
        self._write_metadata(staging, "body", body)
        self._body_bytes(staging, checksum)
        return False

    def publish_display(
        self,
        base: _WorkspaceGeneration,
        *,
        windows: dict[str, str],
        layout: dict[str, typing.Any],
        on_contention: Callable[[], None] | None = None,
    ) -> _WorkspaceGeneration:
        """Publish a display edit against its exact, verified base generation."""
        with self.write_lock:
            self.require_current_path()
            self._require_path_state(self._file_state)
            with self.read_session() as reader:
                names, root = self._display_root(reader, base)
                body = None
                if (
                    self._verified_pair != base.sequence
                    or self._verified_objects is None
                ):
                    groups = reader[_persistence_constants.WORKSPACE_GENERATIONS_GROUP]
                    latest = groups[names[-1]]
                    body = self._body_bytes(latest, root["body_sha256"])
                    if self._verified_objects is None:
                        self._check_objects(reader, base.manifest)
            if (
                not windows.keys() <= root["windows"].keys()
                or layout.keys() != root["layout"].keys()
            ):
                raise ValueError("Display edits must preserve window ownership")
            manifest = _apply_workspace_display(base.manifest, windows, layout)
            root["windows"].update(windows)
            root["layout"] = layout
            encoded = self._manifest_text(root).encode()
            checksum = hashlib.sha256(encoded).hexdigest()
            if checksum == base.root_checksum:
                return _WorkspaceGeneration(
                    base.sequence, base.manifest, checksum, needs_gc=False
                )

            sequence = base.sequence + 1
            with self.write_session(
                on_contention=on_contention, preserve_checkpoints=True
            ) as writer:
                self.require_current_path()
                names, _ = self._display_root(writer, base)
                groups = writer[_persistence_constants.WORKSPACE_GENERATIONS_GROUP]
                with self._stage_generation(sequence) as staging:
                    reused = self._stage_display_body(
                        staging, groups, names, root["body_sha256"], body
                    )
                    self._write_metadata(staging, "manifest", encoded)
                    self._read_root(staging, expected_checksum=checksum)
                if reused:
                    # Both bodies reference precisely the same objects and arrays.
                    del groups[names[-2]]
                self.flush(durable=True)
            self._verified_pair = sequence
            return _WorkspaceGeneration(
                sequence, manifest, checksum, needs_gc=len(names) > (2 if reused else 1)
            )

    def flush(self, *, durable: bool = False) -> None:
        """Flush HDF5 buffers and optionally ask the operating system to sync."""
        file = self.h5_file
        file.flush()
        if not durable:
            return
        if os.name == "posix" and file.mode != "r":
            os.fsync(file.id.get_vfd_handle())
        else:
            # Windows needs a Python file descriptor. A retry also needs write
            # access when the HDF5 writer has already closed.
            with open(file.filename, "r+b") as stream:
                os.fsync(stream.fileno())
        self._pending_sync = False

    @classmethod
    def _node_object_id(cls, entry: Mapping[str, typing.Any]) -> str:
        if not isinstance(entry, dict):
            raise TypeError("Workspace generation node is not an object")
        object_id = entry.get("payload_object_id")
        if not isinstance(object_id, str):
            raise _InvalidGeneration("Workspace generation node has no payload object")
        if entry.get("payload_path") != cls.object_path(object_id):
            raise _InvalidGeneration(
                "Workspace generation payload path is not canonical"
            )
        return object_id

    @classmethod
    def _required_objects(
        cls, manifest: Mapping[str, typing.Any]
    ) -> dict[str, _PayloadCheck]:
        """Check each generation's metadata even when it reuses the same arrays."""
        objects: dict[str, _PayloadCheck] = {}
        legacy = manifest["schema_version"] < 8
        for entry in _generation_nodes(manifest):
            object_id = cls._node_object_id(entry)
            kind = entry["kind"]
            if kind not in ("imagetool", "tool"):
                raise ValueError("Invalid workspace window payload kind")
            refs = None
            if entry.get("payload_attrs") is not None:
                attrs = _restore_workspace_manifest_attrs(
                    entry["payload_attrs"], keys=_WINDOW_FIELDS
                )
                refs = cls._window_references(attrs, tool=kind == "tool")
            variables: frozenset[str] = frozenset()
            if kind == "tool" and not legacy:
                names = entry["payload_variables"]
                if not isinstance(names, list) or not all(
                    isinstance(k, str) and k for k in names
                ):
                    raise ValueError("Invalid workspace tool variables")
                variables = frozenset(names)
                if (
                    len(names) != len(variables)
                    or _persistence_constants.SAVED_TOOL_DATA_NAME not in variables
                ):
                    raise ValueError("Invalid workspace tool variables")
            check = _PayloadCheck(kind, refs, variables)
            if objects.setdefault(object_id, check) != check:
                raise ValueError("Conflicting workspace window requirements")
        for key, entry in cls._revision_objects(manifest):
            if key in objects:
                raise ValueError("Duplicate workspace checkpoint object")
            old_layout = legacy or entry.get("legacy_layout", False)
            if not isinstance(old_layout, bool):
                raise TypeError("Invalid workspace checkpoint layout")
            objects[key] = _PayloadCheck("revision", legacy_layout=old_layout)
        return objects

    @classmethod
    def manifest_extension_object_ids(
        cls,
        manifest: Mapping[str, typing.Any],
    ) -> frozenset[str]:
        """Return object IDs from validated embedded source entries."""
        raw_entries = manifest.get("embedded_extension_sources", ())
        if not isinstance(raw_entries, list):
            return frozenset()
        object_ids: set[str] = set()
        for raw in raw_entries:
            try:
                entry = _WorkspaceEmbeddedScriptEntry.model_validate(raw)
            except ValueError:
                continue
            object_ids.add(entry.object_id)
        return frozenset(object_ids)

    @classmethod
    def manifest_data_object_ids(
        cls, manifest: Mapping[str, typing.Any]
    ) -> frozenset[str]:
        """Collect window and revision IDs after validation without decoding state."""
        return frozenset(
            cls._node_object_id(entry) for entry in _generation_nodes(manifest)
        ) | cls.manifest_revision_object_ids(manifest)

    @classmethod
    def manifest_object_ids(cls, manifest: Mapping[str, typing.Any]) -> frozenset[str]:
        """Return all immutable object IDs referenced by a manifest."""
        return cls.manifest_data_object_ids(
            manifest
        ) | cls.manifest_extension_object_ids(manifest)

    @classmethod
    def manifest_revision_object_ids(
        cls, manifest: Mapping[str, typing.Any]
    ) -> frozenset[str]:
        return frozenset(key for key, _ in cls._revision_objects(manifest))

    @classmethod
    def _revision_objects(
        cls, manifest: Mapping[str, typing.Any]
    ) -> typing.Iterator[tuple[str, dict[str, typing.Any]]]:
        entries = manifest.get("provenance_revisions", [])
        if not isinstance(entries, list):
            raise TypeError("Workspace provenance revisions must be a list")
        for entry in entries:
            if not isinstance(entry, dict):
                raise TypeError("Workspace provenance revision must be an object")
            object_id = entry.get("checkpoint_object_id")
            if object_id is None:
                continue
            revision_id = entry.get("revision_id")
            if (
                not isinstance(revision_id, str)
                or object_id != f"revision-{revision_id}"
            ):
                raise ValueError("Workspace revision checkpoint ID is not canonical")
            cls.object_path(object_id)
            yield object_id, entry

    def collect_garbage(
        self,
        *,
        max_objects: int = 1,
        on_contention: Callable[[], None] | None = None,
    ) -> bool:
        """Retire old generations and unlink a bounded number of dead objects.

        Returns ``True`` when more obsolete objects remain.
        """
        if max_objects < 1:
            raise ValueError("max_objects must be positive")
        with self._write_lock:
            # Each outer write cancels prior work. Only a successful batch
            # may leave candidates for the next worker on this same file.
            pending = self._gc_pending
            if (
                pending is not None
                and self._path_state(self._path.stat()) != self._file_state
            ):
                pending = None
            with self.write_session(
                on_contention=on_contention, preserve_checkpoints=True
            ) as file:
                generations = file.require_group(
                    _persistence_constants.WORKSPACE_GENERATIONS_GROUP
                )
                objects = file.require_group(
                    _persistence_constants.WORKSPACE_OBJECTS_GROUP
                )
                names = set(generations)
                if pending is not None and pending[0] == names:
                    _, obsolete = pending
                else:
                    retained = self.generations()[-2:]
                    if not retained or retained[-1].recovered:
                        return False
                    reachable: set[str] = set()
                    keep = set()
                    for generation in retained:
                        reachable.update(self.manifest_object_ids(generation.manifest))
                        keep.add(
                            f"{generation.sequence:0{_persistence_constants.WORKSPACE_GENERATION_WIDTH}d}"
                        )
                    obsolete = [name for name in objects if name not in reachable]
                    for name in names - keep:
                        del generations[name]
                    names = keep
                # Leases and exported Dask readers can appear between batches.
                # Keep the same lock order as pin_serialized_reader_reference.
                with self._lock, self._active_lock:
                    pins = self.serialized_reader_pin_snapshot().object_ids
                    remaining = (
                        max_objects if self._locking_supported else len(obsolete)
                    )
                    while obsolete:
                        name = obsolete[-1]
                        if name not in self._object_leases and name not in pins:
                            if not remaining:
                                break
                            del objects[name]
                            if self._verified_objects is not None:
                                self._verified_objects.pop(name, None)
                            remaining -= 1
                        obsolete.pop()
                file.flush()
            if not self._write_depth:
                if len(names) == 2:
                    self._verified_pair = int(max(names))
                if obsolete:
                    self._gc_pending = names, obsolete
            return bool(obsolete)

    def clear_staging(self) -> None:
        """Remove unpublished staging groups left by interrupted saves."""
        with self.read_session() as h5_file:
            staging_root = h5_file.get(_persistence_constants.WORKSPACE_STAGING_GROUP)
            # A valid h5py group is truthy even when it has no members.
            if staging_root is None or len(staging_root) == 0:
                return
        with self.write_session():
            staging_root = self.h5_file.require_group(
                _persistence_constants.WORKSPACE_STAGING_GROUP
            )
            for name in list(staging_root):
                del staging_root[name]
            self.h5_file.flush()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_args: object) -> None:
        self.close()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(
        before=WorkspaceStore._before_fork,
        after_in_parent=WorkspaceStore._after_fork_parent,
        after_in_child=WorkspaceStore._after_fork_child,
    )
