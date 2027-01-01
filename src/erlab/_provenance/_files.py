"""Private helpers for ImageTool file-load metadata and provenance."""

from __future__ import annotations

import copy
import importlib
import pathlib
import types
import typing
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace

import numpy as np
import xarray as xr

import erlab
from erlab._provenance._checkpoint import (
    FileVersion,
    _guard_file_variables,
    _read_versioned_file,
    image_data,
)
from erlab._provenance._code import _provenance_value_code
from erlab._provenance._model import (
    FileDataSelection,
    FileLoadSource,
    FileReplayCall,
    ReplayStep,
    ToolProvenanceOperation,
    ToolProvenanceSpec,
    file_load,
)

if typing.TYPE_CHECKING:
    import os
    from collections.abc import Iterator
    from pathlib import Path

    from erlab._provenance._records import DataRevision, FileLoad, FileSource
    from erlab._provenance._settings import ExecutionSettings


_LOAD_KWARGS_NOT_FOR_IDENTIFY = frozenset(
    {
        "chunks",
        "single",
        "combine",
        "parallel",
        "progress",
        "load_kwargs",
        "loader_extensions",
        "metadata",
        "file_number",
    }
)

_SPREADSHEET_METADATA_MARKER = "__erlab_spreadsheet_metadata_source__"

_RESERVED_REPLAY_SOURCE_NAMES = {
    "data",
    "derived",
    "result",
    "target",
    "model",
    "_fit_data",
    "_processed",
}

_LoadFunc: typing.TypeAlias = tuple[
    Callable[..., typing.Any] | str,
    dict[str, typing.Any],
    FileDataSelection,
]
_LoadKind: typing.TypeAlias = typing.Literal[
    "erlab_loader", "callable", "extension_loader"
]

# These are the public loaders that ImageTool provides without an extension. Keep
# this registry explicit so a saved workspace cannot cause an import of its target.
_SUPPORTED_CALLABLE_LOADERS: Mapping[str, Callable[..., typing.Any]] = (
    types.MappingProxyType(
        {
            "xarray.load_dataarray": xr.load_dataarray,
            "xarray.open_dataarray": xr.open_dataarray,
            "xarray.load_dataset": xr.load_dataset,
            "xarray.open_dataset": xr.open_dataset,
            "xarray.open_datatree": xr.open_datatree,
            # xarray 2024.10 provides open_datatree but not its eager counterpart.
            **(
                {"xarray.load_datatree": xr.load_datatree}
                if hasattr(xr, "load_datatree")
                else {}
            ),
        }
    )
)

_LOCAL_CALLABLE_LOADERS: dict[str, Callable[..., typing.Any]] = {}
_MAX_STORAGE_LINKS = 256


def _single_netcdf_file(path: str) -> bool:
    """Check the storage layout without reading any dataset values."""
    with open(path, "rb") as stream:
        if stream.read(4) in {b"CDF\x01", b"CDF\x02", b"CDF\x05"}:
            return True

    import h5py

    if not h5py.is_hdf5(path):
        return False

    with h5py.File(path, "r") as handle:
        inspected = 0

        def unverified(name: bytes, info: typing.Any) -> bool | None:
            nonlocal inspected
            inspected += 1
            if inspected > _MAX_STORAGE_LINKS:
                return True
            if info.type == h5py.h5l.TYPE_SOFT:
                return None
            if info.type != h5py.h5l.TYPE_HARD:
                return True
            item = handle[name]
            if isinstance(item, h5py.Dataset):
                layout = item.id.get_create_plist()
                if (
                    layout.get_layout() == h5py.h5d.VIRTUAL
                    or layout.get_external_count()
                ):
                    return True
            return None

        # H5Lvisit sees external links without resolving or opening them.
        return handle.id.links.visit(unverified, info=True) is None


def _capture_loader_file(
    path: str | os.PathLike[str], loader: object, kwargs: Mapping[str, typing.Any]
) -> FileVersion | None:
    """Identify a local xarray file before opening it with a known backend."""
    if not any(loader is known for known in _SUPPORTED_CALLABLE_LOADERS.values()):
        return None
    if kwargs.get("engine") not in {None, "h5netcdf", "netcdf4", "scipy"}:
        return None
    if kwargs.get("driver") or (kwargs.get("backend_kwargs") or {}).get("driver"):
        return None
    try:
        version = FileVersion.capture(path)
        if _single_netcdf_file(version.path):
            return version
    except (ImportError, KeyError, OSError, RuntimeError, ValueError):
        pass
    # Unrecognized layouts and multi-file stores use an owned checkpoint.
    return None


def _file_path_stem(path: str | os.PathLike[str]) -> str:
    """Return the stem of a recorded Windows or POSIX file path."""
    return pathlib.PureWindowsPath(path).stem


def _spreadsheet_metadata_source_config(
    source: erlab.io.metadata.SpreadsheetMetadataSource,
) -> dict[str, typing.Any] | None:
    common: dict[str, typing.Any] = {
        "sheet_name": source.sheet_name,
        "file_name_column": source.file_name_column,
        "coordinate_mapping": dict(source.coordinate_mapping),
        "attribute_mapping": dict(source.attribute_mapping),
        "overwrite": source.overwrite,
        "row_range": None if source.row_range is None else list(source.row_range),
    }
    if isinstance(source, erlab.io.metadata.ExcelMetadataSource):
        return {"type": "excel", "path": str(source.path), **common}
    if isinstance(source, erlab.io.metadata.GoogleSheetsMetadataSource):
        return {
            "type": "google_sheets",
            "share_url": source.share_url,
            "timeout": source.timeout,
            **common,
        }
    return None


def _spreadsheet_metadata_source_from_config(
    config: Mapping[str, typing.Any],
) -> erlab.io.metadata.SpreadsheetMetadataSource:
    source_type = config.get("type")
    row_range = config.get("row_range")
    if row_range is not None:
        if (
            not isinstance(row_range, Sequence)
            or isinstance(row_range, str | bytes)
            or len(row_range) != 2
        ):
            raise ValueError("Saved spreadsheet metadata row range is invalid")
        row_range = (row_range[0], row_range[1])
    common = {
        "sheet_name": config.get("sheet_name"),
        "file_name_column": config.get("file_name_column"),
        "coordinate_mapping": config.get("coordinate_mapping"),
        "attribute_mapping": config.get("attribute_mapping"),
        "overwrite": config.get("overwrite", False),
        "row_range": row_range,
    }
    if source_type == "excel":
        path = config.get("path")
        if not isinstance(path, str):
            raise TypeError("Saved Excel metadata path must be a string")
        return erlab.io.metadata.ExcelMetadataSource(path, **common)
    if source_type == "google_sheets":
        share_url = config.get("share_url")
        if not isinstance(share_url, str):
            raise TypeError("Saved Google Sheets metadata link must be a string")
        return erlab.io.metadata.GoogleSheetsMetadataSource(
            share_url,
            timeout=config.get("timeout", 10.0),
            **common,
        )
    raise ValueError(f"Unknown spreadsheet metadata source type {source_type!r}")


def _serialize_loader_kwargs(
    kwargs: Mapping[str, typing.Any],
) -> dict[str, typing.Any]:
    """Return loader kwargs with built-in spreadsheet sources made JSON-safe."""
    serialized = dict(kwargs)
    source = serialized.get("metadata")
    if isinstance(source, erlab.io.metadata.SpreadsheetMetadataSource):
        config = _spreadsheet_metadata_source_config(source)
        if config is not None:
            serialized["metadata"] = {_SPREADSHEET_METADATA_MARKER: config}
    return serialized


def _deserialize_loader_kwargs(
    kwargs: Mapping[str, typing.Any],
) -> dict[str, typing.Any]:
    """Restore a spreadsheet metadata source from serialized loader kwargs."""
    restored = dict(kwargs)
    metadata = restored.get("metadata")
    if (
        isinstance(metadata, Mapping)
        and set(metadata) == {_SPREADSHEET_METADATA_MARKER}
        and isinstance(metadata[_SPREADSHEET_METADATA_MARKER], Mapping)
    ):
        restored["metadata"] = _spreadsheet_metadata_source_from_config(
            metadata[_SPREADSHEET_METADATA_MARKER]
        )
    return restored


def _spreadsheet_metadata_source_code(
    source: erlab.io.metadata.SpreadsheetMetadataSource,
) -> str:
    config = _spreadsheet_metadata_source_config(source)
    if config is None:
        raise TypeError(
            f"Cannot generate code for spreadsheet metadata source "
            f"{type(source).__name__!r}"
        )
    source_type = config["type"]
    if source_type == "excel":
        constructor = "erlab.io.metadata.ExcelMetadataSource"
        args = [repr(config["path"])]
    else:
        constructor = "erlab.io.metadata.GoogleSheetsMetadataSource"
        args = [repr(config["share_url"])]
    for key in (
        "sheet_name",
        "file_name_column",
        "coordinate_mapping",
        "attribute_mapping",
        "overwrite",
        "row_range",
    ):
        value = config[key]
        if value not in (None, {}, False):
            if key == "row_range":
                value = tuple(value)
            args.append(f"{key}={value!r}")
    if source_type == "google_sheets" and config["timeout"] != 10.0:
        args.append(f"timeout={config['timeout']!r}")
    return f"{constructor}({', '.join(args)})"


def _loader_kwargs_for_code(
    kwargs: Mapping[str, typing.Any],
) -> dict[str, typing.Any]:
    formatted = dict(kwargs)
    source = formatted.get("metadata")
    if isinstance(source, erlab.io.metadata.SpreadsheetMetadataSource):
        formatted["metadata"] = f"|{_spreadsheet_metadata_source_code(source)}|"
    return formatted


def _parse_serialized_file_data_selection(value: typing.Any) -> FileDataSelection:
    """Parse current and legacy selections at persisted-state boundaries."""
    if isinstance(value, np.integer):
        value = int(value)
    if isinstance(value, int) and not isinstance(value, bool):
        value = {"kind": "parsed_index", "value": value}
    return FileDataSelection.model_validate(value)


def _legacy_dataarray_selection(
    loader: object, selection: FileDataSelection
) -> FileDataSelection | None:
    """Resolve only an unambiguous position without opening a saved file."""
    if (
        selection.kind == "parsed_index"
        and selection.value == 0
        and (loader is xr.load_dataarray or loader is xr.open_dataarray)
    ):
        return FileDataSelection(kind="dataarray")
    return None


# A File Load edit keeps the recorded array or named variable selection.
_FILE_LOADERS_BY_SELECTION = {
    kind: {
        target: loader
        for target, loader in _SUPPORTED_CALLABLE_LOADERS.items()
        if target.endswith(suffix)
    }
    for kind, suffix in (
        ("dataarray", "_dataarray"),
        ("dataset_variable", "_dataset"),
        ("datatree_variable", "_datatree"),
    )
}


def _file_loaders_for_selection(
    selection: FileDataSelection,
) -> Mapping[str, Callable[..., typing.Any]]:
    """Return the graph readers that can keep this selection unchanged."""
    return _FILE_LOADERS_BY_SELECTION.get(selection.kind, {})


def native_file_call(call: FileReplayCall) -> FileReplayCall | None:
    """Keep only a built-in reader with an unambiguous array selection."""
    if call.kind != "callable":
        return None
    target = call.target.replace(":", ".")
    if call.selection.kind == "parsed_index":
        selection = _legacy_dataarray_selection(
            _SUPPORTED_CALLABLE_LOADERS.get(target), call.selection
        )
        if selection is None:
            return None
        call = call.model_copy(update={"selection": selection})
    return call if target in _file_loaders_for_selection(call.selection) else None


def _with_migrated_file_source(
    saved: ToolProvenanceSpec,
    migrated: ToolProvenanceSpec,
    previous: FileDataSelection,
) -> ToolProvenanceSpec:
    """Update the saved recipe only if it used the same file and array."""
    source = saved.file_load_source
    replacement = migrated.file_load_source
    if source is None or replacement is None or source.path != replacement.path:
        return saved
    call = source.replay_call
    current = replacement.replay_call
    if (
        call is None
        or current is None
        or call.selection != previous
        or call.kind != current.kind
        or call.target.replace(":", ".") != current.target
        or call.kwargs != current.kwargs
    ):
        return saved
    return saved.model_copy(
        update={"seed_code": migrated.seed_code, "file_load_source": replacement}
    )


@dataclass(frozen=True)
class _LoadSourceDetails:
    """Display and copy-code details for data loaded from a file.

    The manager uses this model for metadata dialogs, while ImageTool uses the same
    load information to build replay provenance for file-backed data.
    """

    path: Path
    loader_label: str
    loader_text: str
    kwargs_text: str
    load_code: str | None


@dataclass(frozen=True)
class _ResolvedLoadFunc:
    """Normalized file loader metadata shared by UI, code, and replay paths.

    This is intentionally an internal value object. It records the result of resolving
    ``load_func`` once so callers do not independently rediscover the loader kind,
    display text, import/setup code, selected parsed array, and dtype cast behavior.
    """

    kind: _LoadKind
    target: str
    loader_label: str
    loader_text: str
    loader_expr: str
    imports: tuple[str, ...]
    setup_lines: tuple[str, ...]
    loader_name: str | None
    kwargs: dict[str, typing.Any]
    selection: FileDataSelection
    cast_float64: bool
    radian_coords: tuple[str, ...] = ()
    extension_source_hash: str | None = None
    extension_capability_id: str | None = None
    extension_script: Path | None = None
    execution: ExecutionSettings | None = None

    @property
    def kwargs_text(self) -> str:
        """Return human-readable kwargs text for the file-source details dialog."""
        if not self.kwargs:
            return "(none)"
        return erlab.utils._code.format_kwargs(
            typing.cast(
                "dict[typing.Hashable, typing.Any]",
                _loader_kwargs_for_code(self.kwargs),
            )
        )

    def replay_call(self, *, computed_after: int | None = None) -> FileReplayCall:
        """Return the serialized loader call used by structured file replay."""
        return FileReplayCall(
            kind=self.kind,
            target=self.target,
            source_hash=self.extension_source_hash,
            capability_id=self.extension_capability_id,
            execution=self.execution,
            kwargs=_serialize_loader_kwargs(self.kwargs),
            selection=self.selection,
            cast_float64=self.cast_float64,
            computed_after=computed_after,
            radian_coords=self.radian_coords,
        )

    def load_code(
        self, file_path: Path, *, assign: str, backing: FileVersion | None = None
    ) -> str | None:
        """Return user-facing Python that reloads the same selected file data."""
        if not erlab.utils.misc._is_valid_identifier(assign):
            raise ValueError("assign must be a valid Python identifier")
        loader_expr = self.loader_expr
        imports = list(self.imports)
        if self.extension_script is not None and self.execution is not None:
            loader_expr = "erlab.extensions.run_loader"
            imports = ["import erlab"]
        if self.selection.kind == "parsed_index" or not loader_expr:
            return None
        call_args = self._call_args(file_path, recorded=backing is not None)
        if backing is not None:
            imports.append("import erlab")
        if self.radian_coords or (
            self.kind == "extension_loader"
            and any("np." in argument for argument in call_args)
        ):
            imports.append("import numpy as np")
        call_expr = f"{loader_expr}({', '.join(call_args)})"

        if self.selection.kind == "sequence_index":
            imports.append("import xarray as xr")
        lines = list(dict.fromkeys(imports))
        if lines:
            lines.append("")
        lines.extend(self.setup_lines)

        if backing is None:
            call_expr = _file_data_selection_code(call_expr, self.selection)
            if self.cast_float64:
                call_expr = f'{call_expr}.astype("float64")'
        else:
            file_args = [repr(backing.path)]
            native = (
                self.kind == "callable"
                and self.target in _SUPPORTED_CALLABLE_LOADERS
                and self.selection.kind
                in {"dataarray", "dataset_variable", "datatree_variable"}
            )
            if native:
                file_args.append(self.loader_expr)
                if self.kwargs:
                    options = _provenance_value_code(
                        _loader_kwargs_for_code(self.kwargs)
                    )
                    file_args.append(f"read_kwargs={options}")
                if self.selection.kind == "dataset_variable":
                    file_args.append(
                        f"variable={_provenance_value_code(self.selection.value)}"
                    )
                elif self.selection.kind == "datatree_variable":
                    node, key = typing.cast(
                        "tuple[str, typing.Hashable]", self.selection.value
                    )
                    file_args.extend(
                        (
                            f"node_path={node!r}",
                            f"variable={_provenance_value_code(key)}",
                        )
                    )
            else:
                file_args.append(f"lambda path: {call_expr}")
                if self.selection.kind != "dataarray":
                    container = {
                        "dataset_variable": "dataset",
                        "datatree_variable": "tree",
                        "sequence_index": "arrays",
                    }[self.selection.kind]
                    selected = _file_data_selection_code(container, self.selection)
                    file_args.append(f"select=lambda {container}: {selected}")
            if self.cast_float64:
                file_args.append('dtype="float64"')
            file_args.extend(
                (
                    f"device={backing.device}",
                    f"inode={backing.inode}",
                    f"size={backing.size}",
                    f"modified_ns={backing.modified_ns}",
                    f"changed_ns={backing.changed_ns}",
                )
            )
            call_expr = f"erlab.io.read_file_version({', '.join(file_args)})"
        lines.append(f"{assign} = {call_expr}")
        if self.radian_coords:
            coords = ", ".join(
                f"{name!r}: np.rad2deg({assign}[{name!r}])"
                for name in self.radian_coords
            )
            lines.append(f"{assign} = {assign}.assign_coords({{{coords}}})")
        return "\n".join(lines)

    def _call_args(self, file_path: Path, *, recorded: bool = False) -> list[str]:
        """Return loader call arguments, using compact scan-number syntax when safe."""
        path_expr = "path" if recorded else repr(str(file_path))
        if self.extension_script is not None and self.execution is not None:
            call_args = [
                path_expr,
                f"script={str(self.extension_script)!r}",
                f"loader_id={self.extension_capability_id!r}",
                f"source_hash={self.extension_source_hash!r}",
            ]
            if self.kwargs:
                options = _provenance_value_code(_loader_kwargs_for_code(self.kwargs))
                call_args.append(f"parameters={options}")
            call_args.append(f"execution_options={self.execution.as_dict()!r}")
            return call_args
        if self.kind == "extension_loader":
            call_args = [f"pathlib.Path({path_expr})"]
            call_args.extend(
                f"{name}={_provenance_value_code(value)}"
                for name, value in _loader_kwargs_for_code(self.kwargs).items()
            )
            return call_args
        kwargs_str = _format_call_kwargs(self.kwargs)
        scan_call_args = (
            _scan_number_load_call_args(file_path, self.loader_name, self.kwargs)
            if self.loader_name is not None and not recorded
            else None
        )
        if scan_call_args is not None:
            return scan_call_args
        call_args = [path_expr]
        if kwargs_str:
            call_args.append(kwargs_str)
        return call_args


def _format_call_kwargs(kwargs: dict[str, typing.Any]) -> str:
    return (
        erlab.utils._code.format_call_kwargs(
            typing.cast(
                "dict[typing.Hashable, typing.Any]",
                _loader_kwargs_for_code(kwargs),
            )
        )
        if kwargs
        else ""
    )


def _file_data_selection_code(
    load_expr: str,
    selection: FileDataSelection,
) -> str:
    if selection.kind == "dataarray":
        return load_expr
    if selection.kind == "dataset_variable":
        variable_code = _provenance_value_code(selection.value)
        return f"{load_expr}[{variable_code}]"
    if selection.kind == "datatree_variable":
        node_path, variable = typing.cast(
            "tuple[str, typing.Hashable]", selection.value
        )
        variable_code = _provenance_value_code(variable)
        return f"{load_expr}[{node_path!r}].dataset[{variable_code}]"
    if selection.kind == "sequence_index":
        return f"xr.DataArray({load_expr}[{int(selection.value)}])"

    if selection.kind == "parsed_index":
        raise ValueError("Legacy parsed-index selections cannot emit direct load code")

    raise ValueError(f"Unsupported file data selection kind {selection.kind!r}")


def _resolve_identified_path(
    path: str | os.PathLike[str], data_dir: pathlib.Path
) -> pathlib.Path:
    """Resolve a loader-identified path relative to its data directory."""
    resolved = pathlib.Path(path)
    if not resolved.is_absolute():
        resolved = data_dir / resolved
    return resolved.resolve()


def _scan_number_load_call_args(
    file_path: Path,
    loader_name: str,
    kwargs: dict[str, typing.Any],
) -> list[str] | None:
    """Return compact ``erlab.io.load(scan, data_dir=...)`` args when unambiguous.

    ERLab loaders can often recover the original scan number from a file name. This
    keeps generated provenance code closer to the code users would normally write,
    but only when identifying the inferred scan resolves back to ``file_path``.
    """
    if (
        kwargs.get("single", False)
        or "data_dir" in kwargs
        or kwargs.get("metadata") is not None
        or kwargs.get("file_number") is not None
    ):
        return None
    if any(not isinstance(key, str) for key in kwargs):
        return None
    if loader_name not in erlab.io.loaders:
        return None

    loader = erlab.io.loaders[loader_name]
    try:
        scan_num, infer_kwargs = loader.infer_index(file_path.stem)
    except Exception:
        return None

    if isinstance(scan_num, bool) or not isinstance(scan_num, int | np.integer):
        return None
    if infer_kwargs is None:
        infer_kwargs = {}
    if not isinstance(infer_kwargs, Mapping):
        return None

    scan_num = int(scan_num)
    infer_kwargs = dict(infer_kwargs)
    if "data_dir" in infer_kwargs or any(
        not isinstance(key, str) for key in infer_kwargs
    ):
        return None

    data_dir = pathlib.Path(file_path.parent)
    identify_kwargs = {
        key: value
        for key, value in kwargs.items()
        if key not in _LOAD_KWARGS_NOT_FOR_IDENTIFY
    } | infer_kwargs
    try:
        identified = loader.identify(scan_num, data_dir, **identify_kwargs)
    except Exception:
        return None
    if identified is None:
        return None

    identified_paths = identified[0]
    target_path = pathlib.Path(file_path).resolve()
    if not any(
        _resolve_identified_path(path, data_dir) == target_path
        for path in identified_paths
    ):
        return None

    load_kwargs = kwargs | infer_kwargs
    call_args = [repr(scan_num), f"data_dir={str(data_dir)!r}"]
    if load_kwargs:
        call_args.append(
            erlab.utils._code.format_call_kwargs(
                typing.cast(
                    "dict[typing.Hashable, typing.Any]",
                    _loader_kwargs_for_code(load_kwargs),
                )
            )
        )
    return call_args


def _loader_callable_text(loader: Callable[..., typing.Any]) -> str | None:
    """Return importable text for a loader callable when it has a stable path."""
    module = getattr(loader, "__module__", None)
    qualname = getattr(loader, "__qualname__", getattr(loader, "__name__", None))
    if module is None or qualname is None or "<locals>" in qualname:
        return None

    # Prefer a public top-level alias when the callable is re-exported there so the
    # manager shows stable, user-facing load code instead of private module paths.
    top_level = module.split(".", maxsplit=1)[0]
    try:
        package = importlib.import_module(top_level)
    except Exception:
        return f"{module}.{qualname}"

    target: typing.Any = package
    for attr in qualname.split("."):
        target = getattr(target, attr, None)
        if target is None:
            break
    if target is loader:
        return f"{top_level}.{qualname}"
    return f"{module}.{qualname}"


def _register_local_callable_loader(
    loader: Callable[..., typing.Any],
) -> str | None:
    """Register a locally supplied callable loader by its stable identifier."""
    identifier = _loader_callable_text(loader)
    if identifier is not None:
        _LOCAL_CALLABLE_LOADERS[identifier] = loader
    return identifier


def _registered_local_callable_loader(
    identifier: str,
) -> Callable[..., typing.Any] | None:
    """Return a supported loader without importing a workspace target."""
    module, separator, qualname = identifier.partition(":")
    if separator:
        if not module or not qualname or ":" in qualname:
            return None
        identifier = f"{module}.{qualname}"
    return _SUPPORTED_CALLABLE_LOADERS.get(identifier) or _LOCAL_CALLABLE_LOADERS.get(
        identifier
    )


def _import_for_callable(loader: Callable[..., typing.Any], target: str) -> str:
    module = getattr(loader, "__module__", None)
    if isinstance(module, str) and target.startswith(f"{module}."):
        return f"import {module}"
    return f"import {target.split('.', maxsplit=1)[0]}"


def _extension_loader_identity(
    loader: object,
) -> tuple[str | None, str | None, str | None]:
    """Return extension identity from a call object or its bound adapter."""
    owner = getattr(loader, "__self__", None)
    source = owner if owner is not None else loader
    script_name, source_hash, loader_id = (
        getattr(source, name, None)
        for name in (
            "script_name",
            "source_hash",
            "loader_id",
        )
    )
    return (
        script_name if isinstance(script_name, str) else None,
        source_hash if isinstance(source_hash, str) else None,
        loader_id if isinstance(loader_id, str) else None,
    )


def _registered_extension_loader(
    script_name: str,
    loader_id: str,
) -> tuple[pathlib.Path, str, erlab.extensions.LoaderDescriptor] | None:
    """Resolve one current local script loader for public code and details."""
    from erlab.extensions import ExtensionNotFoundError
    from erlab.extensions._api import _resolve_registered_script_capability

    try:
        reference = _resolve_registered_script_capability(
            script_name,
            "loader",
            loader_id,
        )
    except ExtensionNotFoundError:
        return None
    path = pathlib.Path(reference.registered_path).expanduser().resolve()
    return (
        path,
        reference.script_name,
        typing.cast("erlab.extensions.LoaderDescriptor", reference.descriptor),
    )


def _extension_loader_load_code(
    load_source: FileLoadSource,
    *,
    assign: str,
    script_path: Path,
    function_name: str | None,
    module_name: str | None = None,
    backing: FileVersion | None = None,
) -> str | None:
    """Use one loader call for the metadata view and copied workflows."""
    replay_call = typing.cast("FileReplayCall", load_source.replay_call)
    imports = ["import pathlib"]
    if module_name is None:
        imports.append("from erlab.extensions import load_script")
        module_name = f"load_script({str(script_path)!r})"
    resolved = _ResolvedLoadFunc(
        kind="extension_loader",
        target=replay_call.target,
        loader_label=load_source.loader_label,
        loader_text=load_source.loader_text,
        loader_expr=f"{module_name}.{function_name}" if function_name else "",
        imports=tuple(imports),
        setup_lines=(),
        loader_name=None,
        kwargs=_deserialize_loader_kwargs(replay_call.kwargs),
        selection=replay_call.selection,
        cast_float64=replay_call.cast_float64,
        radian_coords=replay_call.radian_coords,
        extension_source_hash=typing.cast("str", replay_call.source_hash),
        extension_capability_id=typing.cast("str", replay_call.capability_id),
        extension_script=script_path,
        execution=replay_call.execution,
    )
    return resolved.load_code(
        pathlib.Path(load_source.path), assign=assign, backing=backing
    )


def _resolve_load_func(
    load_func: _LoadFunc | None,
    *,
    cast_float64: bool = False,
    radian_coords: tuple[str, ...] = (),
    previous: FileReplayCall | None = None,
) -> _ResolvedLoadFunc | None:
    if load_func is None:
        return None

    loader, kwargs, selection = load_func
    if not isinstance(selection, FileDataSelection):
        raise TypeError(
            "load_func must use a FileDataSelection; integer and mapping "
            "selections are only supported while migrating persisted state"
        )
    if previous is not None:
        cast_float64 = previous.cast_float64
        radian_coords = previous.radian_coords
    if isinstance(loader, str):
        return _ResolvedLoadFunc(
            kind="erlab_loader",
            target=loader,
            loader_label="Loader",
            loader_text=loader,
            loader_expr="erlab.io.load",
            imports=(),
            setup_lines=(f"erlab.io.set_loader({loader!r})",),
            loader_name=loader,
            kwargs=kwargs,
            selection=selection,
            cast_float64=cast_float64,
            radian_coords=radian_coords,
        )

    (
        script_name,
        extension_source_hash,
        extension_capability_id,
    ) = _extension_loader_identity(loader)
    if all(
        isinstance(value, str) and value
        for value in (script_name, extension_source_hash, extension_capability_id)
    ):
        source = getattr(loader, "__self__", None)
        if source is None:
            source = loader
        descriptor = getattr(source, "descriptor", None)
        if not isinstance(descriptor, erlab.extensions.LoaderDescriptor):
            raise ValueError("Extension loader descriptor is unavailable")
        registered = _registered_extension_loader(
            typing.cast("str", script_name),
            typing.cast("str", extension_capability_id),
        )
        if registered is None:
            loader_expr = ""
            imports = ()
            current_script_name = typing.cast("str", script_name)
            current_descriptor = descriptor
        else:
            registered_path, current_script_name, current_descriptor = registered
            loader_expr = (
                f"load_script({str(registered_path)!r})."
                f"{current_descriptor.function_name}"
            )
            imports = (
                "import pathlib",
                "from erlab.extensions import load_script",
            )
        return _ResolvedLoadFunc(
            kind="extension_loader",
            target=typing.cast("str", script_name),
            loader_label="Extension Loader",
            loader_text=(f"{current_script_name}: {current_descriptor.name}"),
            loader_expr=loader_expr,
            imports=imports,
            setup_lines=(),
            loader_name=None,
            kwargs=kwargs,
            selection=selection,
            cast_float64=cast_float64,
            radian_coords=radian_coords,
            extension_source_hash=extension_source_hash,
            extension_capability_id=extension_capability_id,
            extension_script=None if registered is None else registered[0],
            execution=getattr(source, "execution", None),
        )

    func_instance = getattr(loader, "__self__", None)
    if isinstance(func_instance, erlab.io.dataloader.LoaderBase):
        loader_name = func_instance.name
        return _ResolvedLoadFunc(
            kind="erlab_loader",
            target=loader_name,
            loader_label="Loader",
            loader_text=loader_name,
            loader_expr="erlab.io.load",
            imports=(),
            setup_lines=(f"erlab.io.set_loader({loader_name!r})",),
            loader_name=loader_name,
            kwargs=kwargs,
            selection=selection,
            cast_float64=cast_float64,
            radian_coords=radian_coords,
        )

    target = _register_local_callable_loader(loader)
    if target is None:
        return None
    return _ResolvedLoadFunc(
        kind="callable",
        target=target,
        loader_label="Load Function",
        loader_text=target,
        loader_expr=target,
        imports=(_import_for_callable(loader, target),),
        setup_lines=(),
        loader_name=None,
        kwargs=kwargs,
        selection=selection,
        cast_float64=cast_float64,
        radian_coords=radian_coords,
    )


def _fallback_load_source_label_and_text(
    load_func: _LoadFunc | None,
) -> tuple[str, str]:
    if load_func is None:
        return "Loader", "(unavailable)"
    loader = load_func[0]
    if isinstance(loader, str):
        return "Loader", loader
    return "Load Function", repr(loader)


def _load_source_details(
    file_path: Path,
    load_func: _LoadFunc | None,
    resolved: _ResolvedLoadFunc | None,
) -> _LoadSourceDetails:
    if resolved is not None:
        return _LoadSourceDetails(
            path=file_path,
            loader_label=resolved.loader_label,
            loader_text=resolved.loader_text,
            kwargs_text=resolved.kwargs_text,
            load_code=resolved.load_code(file_path, assign="data"),
        )

    loader_label, loader_text = _fallback_load_source_label_and_text(load_func)
    kwargs_text = "(unavailable)"
    if load_func is not None:
        kwargs_text = (
            erlab.utils._code.format_kwargs(
                typing.cast("dict[typing.Hashable, typing.Any]", load_func[1])
            )
            if load_func[1]
            else "(none)"
        )
    return _LoadSourceDetails(
        path=file_path,
        loader_label=loader_label,
        loader_text=loader_text,
        kwargs_text=kwargs_text,
        load_code=None,
    )


def _load_source_details_from_file(
    file_path: Path,
    load_func: _LoadFunc | None,
    *,
    cast_float64: bool = False,
    previous: FileReplayCall | None = None,
) -> _LoadSourceDetails:
    """Build manager metadata details from ImageTool file-load state."""
    resolved = _resolve_load_func(
        load_func,
        cast_float64=cast_float64,
        previous=previous,
    )
    return _load_source_details(file_path, load_func, resolved)


def _load_source_details_from_provenance(
    load_source: FileLoadSource,
) -> _LoadSourceDetails:
    """Build manager metadata details from serialized provenance file metadata."""
    load_code = load_source.load_code
    loader_text = load_source.loader_text
    replay_call = load_source.replay_call
    if replay_call is not None and replay_call.kind == "extension_loader":
        registered = _registered_extension_loader(
            replay_call.target,
            typing.cast("str", replay_call.capability_id),
        )
        if registered is None:
            # An embedded-only source must not expose a path from the sender's system.
            load_code = None
        else:
            registered_path, current_script_name, descriptor = registered
            loader_text = f"{current_script_name}: {descriptor.name}"
            load_code = _extension_loader_load_code(
                load_source,
                assign="data",
                script_path=registered_path,
                function_name=descriptor.function_name,
            )
    return _LoadSourceDetails(
        path=pathlib.Path(load_source.path),
        loader_label=load_source.loader_label,
        loader_text=loader_text,
        kwargs_text=load_source.kwargs_text,
        load_code=load_code,
    )


def _default_load_source_name(file_path: Path) -> str:
    """Choose a non-conflicting variable name for copied file-load code."""
    name = erlab.utils.misc._normalize_identifier(file_path.stem)
    return "source_data" if name in _RESERVED_REPLAY_SOURCE_NAMES else name


def _load_provenance_from_file_details(
    file_path: Path,
    load_func: _LoadFunc | None,
    *,
    cast_float64: bool = False,
    computed: bool = False,
    radian_coords: tuple[str, ...] = (),
    previous: FileReplayCall | None = None,
    replay_steps: Sequence[ReplayStep] = (),
) -> ToolProvenanceSpec | None:
    """Build replay provenance whose seed reloads the current data from disk."""
    resolved = _resolve_load_func(
        load_func,
        cast_float64=cast_float64,
        radian_coords=radian_coords,
        previous=previous,
    )
    if resolved is None:
        return None
    details = _load_source_details(file_path, load_func, resolved)
    seed_code = resolved.load_code(file_path, assign="derived")
    if seed_code is None and resolved.kind != "extension_loader":
        return None
    return file_load(
        start_label=f"Load data from file {file_path.name!r}",
        seed_code=seed_code,
        file_load_source=FileLoadSource(
            path=str(details.path),
            loader_label=details.loader_label,
            loader_text=details.loader_text,
            kwargs_text=details.kwargs_text,
            replay_call=resolved.replay_call(
                computed_after=len(replay_steps) if computed else None
            ),
            load_code=(
                None if resolved.kind == "extension_loader" else details.load_code
            ),
        ),
        steps=replay_steps,
    )


@dataclass(frozen=True)
class _FileInput:
    """Identity of the source data received from a versioned loader."""

    backing: FileVersion
    call: FileReplayCall | None


def _should_auto_compute(data: xr.DataArray, threshold_mb: int) -> bool:
    return data.chunks is not None and data.nbytes < threshold_mb * 1_000_000


@dataclass(frozen=True)
class _PreparedInputData:
    """One incoming frame and the loader choices supplied with it."""

    data: xr.DataArray
    selection: FileDataSelection
    source_ndim: int
    source_dtype: np.dtype[typing.Any]
    operations: tuple[ToolProvenanceOperation, ...] = ()
    file_path: Path | None = None
    load_func: _LoadFunc | None = None
    file_backing: FileVersion | None = None
    radian_coords: tuple[str, ...] = ()
    computed: bool = False

    def for_image(self, threshold_mb: int, *, capture: bool) -> _PreparedInputData:
        """Apply the display policy before a reader decides to retain the frame."""
        data = _convert_angles(
            image_data(self.data, capture=capture), self.radian_coords
        )
        if _should_auto_compute(data, threshold_mb):
            return replace(self, data=data.compute(), computed=True)
        return self if data is self.data else replace(self, data=data)


@dataclass(frozen=True)
class SessionFile:
    """An explicitly supplied file reader with no importable name."""

    path: pathlib.Path
    loader: _LoadFunc

    @classmethod
    def capture(
        cls, path: pathlib.Path | None, loader: _LoadFunc | None
    ) -> SessionFile | None:
        if path is None or loader is None:
            return None
        func, kwargs, selection = loader
        if (
            not callable(func)
            or _loader_callable_text(func) is not None
            or any(_extension_loader_identity(func))
        ):
            return None
        return cls(path, (func, copy.deepcopy(kwargs), selection))

    def read(self) -> xr.DataArray:
        func, kwargs, selection = self.loader
        loaded = _read_versioned_file(
            typing.cast("Callable[..., typing.Any]", func),
            self.path,
            copy.deepcopy(kwargs),
            None,
        )
        return _select_loaded_file_data(loaded, selection)[0]


def restored_loader(
    load_func: typing.Any,
) -> _LoadFunc | None:
    if not isinstance(load_func, list | tuple) or len(load_func) != 3:
        return None
    fn, kwargs, selection = load_func
    if not isinstance(fn, str) or not isinstance(kwargs, dict):
        return None
    try:
        selection = _parse_serialized_file_data_selection(selection)
        restored_kwargs = _deserialize_loader_kwargs(kwargs)
    except Exception:
        return None
    if fn in erlab.io.loaders:
        return fn, restored_kwargs, selection
    if func_obj := _registered_local_callable_loader(fn):
        return func_obj, restored_kwargs, selection
    return None


def image_file_options(
    revision: DataRevision,
    spec: ToolProvenanceSpec | None,
    session: SessionFile | None,
    *,
    restoring: bool,
) -> dict[str, typing.Any]:
    """Keep the file label and loader of a direct load with its displayed state."""
    from erlab._provenance._records import FileLoad

    if session is not None:
        func, kwargs, selection = session.loader
        return {
            "file_path": session.path,
            "load_func": (func, copy.deepcopy(kwargs), selection),
        }
    if isinstance(load := revision.producer, FileLoad):
        return {
            "file_path": pathlib.Path(load.source.path),
            "load_func": _file_loader(load.call),
            "_file_call": revision.file_call(),
            "_file_backing": revision.backing,
            **({"_restore_file_checkpoint": True} if restoring else {}),
        }
    if (
        spec is not None
        and spec.kind == "file"
        and (source := spec.file_load_source) is not None
    ):
        call = source.replay_call
        if call is not None and call.kind != "extension_loader":
            loader = restored_loader((call.target, call.kwargs, call.selection))
            if loader is not None:
                return {
                    "file_path": pathlib.Path(source.path),
                    "load_func": loader,
                    "_file_call": call,
                }
    return {}


def _file_loader(call: FileReplayCall) -> _LoadFunc:
    """Only a built-in single-file loader can supply a verified native origin."""
    loader = _SUPPORTED_CALLABLE_LOADERS.get(call.target.replace(":", "."))
    if call.kind != "callable" or loader is None:
        raise ValueError(f"Cannot reload file with loader {call.target!r}")
    return loader, _deserialize_loader_kwargs(call.kwargs), call.selection


def _read_file(
    source: FileSource, call: FileReplayCall, *, require_version: bool = False
) -> xr.DataArray | tuple[xr.DataArray, FileVersion]:
    loader, kwargs, _selection = _file_loader(call)
    backing = _capture_loader_file(source.path, loader, kwargs)
    if require_version and backing is None:
        raise ValueError(f"Cannot verify the new input file {source.path!r}.")
    record = FileLoadSource(
        path=source.path,
        replay_call=call,
        loader_text=call.target,
        loader_label="Loader",
        kwargs_text="",
    )
    data = _load_file_source_data(record, backing=backing)
    return data if backing is None else (data, backing)


def _describe_file_load(load: FileLoad) -> ToolProvenanceSpec:
    call = load.call
    spec = _load_provenance_from_file_details(
        pathlib.Path(load.source.path),
        _file_loader(call),
        previous=call,
    )
    if spec is None:
        raise ValueError(f"Cannot describe the recorded load from {load.source.path}")
    return spec


def _migrate_legacy_file_data_selection(
    file_path: Path,
    load_func: _LoadFunc,
) -> FileDataSelection:
    """Resolve a persisted parsed index against the selected loader output."""
    loader, kwargs, selection = load_func
    if selection.kind != "parsed_index":
        return selection
    resolved = _resolve_load_func(load_func)
    if resolved is None:
        raise ValueError("Selected loader cannot be replayed")

    if resolved.kind == "extension_loader":
        if isinstance(loader, str):
            raise TypeError("Extension loader replay requires a callable")
        loaded = loader(file_path, **kwargs)
    else:
        load_source = FileLoadSource(
            path=str(file_path),
            loader_label=resolved.loader_label,
            loader_text=resolved.loader_text,
            kwargs_text=resolved.kwargs_text,
            replay_call=resolved.replay_call(),
        )
        loaded = _load_file_source_object(load_source)
    data, selection = _select_loaded_file_data(loaded, selection)
    data.close()
    return selection


def _processed_ndim_from_shape(shape: tuple[int, ...]) -> int:
    """Count axes after ImageTool promotes a line or removes singleton axes."""
    if len(shape) == 1:
        return 2
    if len(shape) > 4:
        return sum(size != 1 for size in shape)
    return len(shape)


def _processed_ndim(darr: xr.DataArray) -> int:
    return _processed_ndim_from_shape(darr.shape)


def _reducible_shape(darr: xr.DataArray) -> bool:
    return _processed_ndim(darr) >= 2


def _selectable_file_variables(
    data: xr.Dataset | xr.DataTree,
) -> Iterator[tuple[xr.DataArray, FileDataSelection]]:
    """Yield variables in the order used by the picker and saved positions."""
    if isinstance(data, xr.Dataset):
        for name, darr in data.data_vars.items():
            if _reducible_shape(darr):
                yield darr, FileDataSelection(kind="dataset_variable", value=name)
        return

    for leaf in data.leaves:
        path = str(leaf.path).rstrip("/") or "/"
        for name, darr in leaf.dataset.data_vars.items():
            if _reducible_shape(darr):
                yield (
                    darr,
                    FileDataSelection(kind="datatree_variable", value=(path, name)),
                )


def _require_replay_dataarray(data: typing.Any) -> xr.DataArray:
    if isinstance(data, np.ndarray):
        data = xr.DataArray(data)
    if not isinstance(data, xr.DataArray):
        raise TypeError(
            f"Selected file data must be a DataArray, got {type(data).__name__!r}"
        )
    if not _reducible_shape(data):
        raise ValueError("Selected file data is not valid for ImageTool")
    return data


def _select_replay_input(
    data: typing.Any,
    selection: FileDataSelection,
) -> xr.DataArray:
    """Select an array after any positional index has been resolved."""
    if selection.kind == "dataarray":
        return _require_replay_dataarray(data)
    if selection.kind == "dataset_variable":
        if not isinstance(data, xr.Dataset):
            raise TypeError(
                "Dataset variable file selections require the loader to return "
                "a Dataset"
            )
        try:
            selected = data[selection.value]
        except KeyError as err:
            raise KeyError(
                f"Selected file variable {selection.value!r} was not found"
            ) from err
        return _require_replay_dataarray(selected)
    if selection.kind == "datatree_variable":
        if not isinstance(data, xr.DataTree):
            raise TypeError(
                "DataTree variable selections require the loader to return a DataTree"
            )
        node_path, variable = typing.cast(
            "tuple[str, typing.Hashable]", selection.value
        )
        try:
            selected = data[node_path].dataset[variable]
        except KeyError as err:
            raise KeyError(
                f"Selected file DataTree variable {variable!r} at "
                f"{node_path!r} was not found"
            ) from err
        return _require_replay_dataarray(selected)
    if selection.kind == "sequence_index":
        if isinstance(data, str | bytes) or not isinstance(data, Sequence):
            raise TypeError(
                "Sequence-index file selections require the loader to return a sequence"
            )
        index = typing.cast("int", selection.value)
        try:
            selected = data[index]
        except IndexError as err:
            raise IndexError(
                f"Selected file sequence index {index} is out of range"
            ) from err
        return _require_replay_dataarray(selected)

    raise ValueError(f"Unsupported file data selection kind {selection.kind!r}")


def _select_file_position(
    data: typing.Any, index: int
) -> tuple[xr.DataArray, FileDataSelection]:
    """Keep the chosen array and the selection that identifies it on replay."""
    if isinstance(data, np.ndarray | xr.DataArray):
        if index != 0:
            raise IndexError("Selected file replay index is out of range for 1 array")
        return _require_replay_dataarray(data), FileDataSelection(kind="dataarray")
    if isinstance(data, xr.Dataset | xr.DataTree):
        count = 0
        for count, item in enumerate(_selectable_file_variables(data), 1):
            if count == index + 1:
                return item
        raise IndexError(
            f"Selected file replay index {index} is out of range for "
            f"{count} parsed arrays"
        )
    if isinstance(data, str | bytes) or not isinstance(data, Sequence):
        raise TypeError(f"Unsupported file loader output {type(data).__name__}")
    if index >= len(data):
        raise IndexError(
            f"Selected file replay index {index} is out of range for "
            f"{len(data)} parsed arrays"
        )
    return _require_replay_dataarray(data[index]), FileDataSelection(
        kind="sequence_index", value=index
    )


def _load_file_source_object(
    load_source: FileLoadSource,
    *,
    backing: FileVersion | None = None,
    extension_loader_executor: Callable[[FileLoadSource], typing.Any] | None = None,
) -> typing.Any:
    call = load_source.replay_call
    if call is None:
        raise ValueError("File load source does not define replay metadata")
    file_path = pathlib.Path(load_source.path)
    if call.kind == "erlab_loader":
        func = erlab.io.loaders[call.target].load
    elif call.kind == "extension_loader":
        if extension_loader_executor is not None:
            return extension_loader_executor(load_source)
        return erlab.extensions.run_loader(
            file_path,
            registered_script=call.target,
            source_hash=typing.cast("str", call.source_hash),
            loader_id=typing.cast("str", call.capability_id),
            parameters=_deserialize_loader_kwargs(call.kwargs),
            execution_options=call.execution.as_dict() if call.execution else None,
        )
    else:
        func = _registered_local_callable_loader(call.target)
        if func is None:
            raise ValueError(
                f"Callable file loader {call.target!r} is not registered locally"
            )

    return _read_versioned_file(
        func, file_path, _deserialize_loader_kwargs(call.kwargs), backing
    )


def _load_file_source_data(
    load_source: FileLoadSource,
    *,
    backing: FileVersion | None = None,
    extension_loader_executor: Callable[[FileLoadSource], typing.Any] | None = None,
) -> xr.DataArray:
    call = load_source.replay_call
    if call is None:
        raise ValueError("File load source does not define replay metadata")
    if backing is not None:
        backing.verify()
    loaded = _load_file_source_object(
        load_source,
        backing=backing,
        extension_loader_executor=extension_loader_executor,
    )
    data, _ = _select_loaded_file_data(loaded, call, backing=backing)
    return data


def _convert_angles(data: xr.DataArray, radian_coords: tuple[str, ...]) -> xr.DataArray:
    if not radian_coords:
        return data
    return data.assign_coords({name: np.rad2deg(data[name]) for name in radian_coords})


def _select_loaded_file_data(
    loaded: typing.Any,
    source: FileReplayCall | FileDataSelection,
    *,
    backing: FileVersion | None = None,
) -> tuple[xr.DataArray, FileDataSelection]:
    """Transfer the file handle to the selected array or close it on failure."""
    selection = source.selection if isinstance(source, FileReplayCall) else source
    close = erlab.io.utils._take_file_closer(loaded)
    try:
        if selection.kind == "parsed_index":
            data, selection = _select_file_position(loaded, selection.value)
        else:
            data = _select_replay_input(loaded, selection)
        if backing is not None:
            data = _guard_file_variables(data, backing)
        if isinstance(source, FileReplayCall):
            if source.cast_float64:
                data = data.astype(np.float64)
            data = _convert_angles(data, source.radian_coords)
        if backing is not None:
            backing.verify()
        data.set_close(close)
        close = None
        return data, selection
    finally:
        if close is not None:
            close()
