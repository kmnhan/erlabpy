"""Workspace schema, manifest, and metadata serialization.

The root manifest is authoritative for ordering and manager-level state. HDF5 group
names identify payload locations; they do not define the complete workspace schema.
"""

from __future__ import annotations

import collections.abc
import contextlib
import copy
import json
import logging
import pathlib
import typing

import numpy as np
import pydantic
from xarray.coding.times import TIME_UNITS

from erlab._provenance._document import GraphDocument
from erlab.extensions._models import _script_name_key, _validate_source_hash
from erlab.interactive import _persistence_constants, _qt_state
from erlab.interactive.imagetool import _serialization
from erlab.utils import _netcdf

if typing.TYPE_CHECKING:
    import os
    from collections.abc import Iterable, Iterator, Mapping, MutableMapping

    import h5py
    import xarray as xr

    from erlab._provenance._model import ToolProvenanceSpec

logger = logging.getLogger(__name__)


class _WorkspaceEmbeddedScriptEntry(pydantic.BaseModel):
    """One verified script source object owned by a workspace document."""

    script_name: str
    source_hash: str
    object_id: str

    model_config = pydantic.ConfigDict(frozen=True, extra="forbid")

    @pydantic.field_validator("script_name")
    @classmethod
    def _valid_script_name(cls, value: str) -> str:
        _script_name_key(value)
        return value

    @pydantic.field_validator("source_hash")
    @classmethod
    def _valid_source_hash(cls, value: str) -> str:
        return _validate_source_hash(value)

    @pydantic.model_validator(mode="after")
    def _valid_object_id(self) -> typing.Self:
        if self.object_id != f"extension-source-{self.source_hash}":
            raise ValueError("embedded script object ID does not match its source")
        return self


class WorkspaceLoaderState(pydantic.BaseModel):
    recent_directory: str | None = None
    # QFileDialog name filter selected in manager file-open flows.
    recent_name_filter: str | None = None
    # Manager file-open options are keyed by name filter, not loader name.
    manager_loader_kwargs_by_filter: dict[str, dict[str, typing.Any]] = pydantic.Field(
        default_factory=dict
    )
    # Loader extensions are saved separately because extend_loader applies them later.
    manager_loader_extensions_by_filter: dict[str, dict[str, typing.Any]] = (
        pydantic.Field(default_factory=dict)
    )
    # Shared manager/Data Explorer options use loader names. The field name is retained
    # for compatibility with existing workspace manifests.
    explorer_loader_kwargs_by_name: dict[str, dict[str, typing.Any]] = pydantic.Field(
        default_factory=dict
    )
    explorer_loader_extensions_by_name: dict[str, dict[str, typing.Any]] = (
        pydantic.Field(default_factory=dict)
    )

    model_config = pydantic.ConfigDict(extra="ignore")


class StandaloneAppsState(pydantic.BaseModel):
    schema_version: int = 1
    # Keys are manager standalone app ids such as "explorer" and "ptable".
    apps: dict[str, dict[str, typing.Any]] = pydantic.Field(default_factory=dict)

    model_config = pydantic.ConfigDict(extra="ignore")


class WorkspaceOptionOverridesState(pydantic.BaseModel):
    schema_version: int = 1
    overrides: dict[str, typing.Any] = pydantic.Field(default_factory=dict)

    model_config = pydantic.ConfigDict(extra="ignore")


def _workspace_manifest_from_attrs(
    attrs: Mapping[typing.Any, typing.Any],
) -> dict[str, typing.Any]:
    raw_manifest = attrs.get(_persistence_constants.WORKSPACE_MANIFEST_ATTR)
    if isinstance(raw_manifest, bytes):
        raw_manifest = raw_manifest.decode()
    if isinstance(raw_manifest, str):
        with contextlib.suppress(json.JSONDecodeError):
            manifest = json.loads(raw_manifest)
            if isinstance(manifest, dict):
                return manifest
    return {}


def _iter_workspace_manifest_node_entries(
    manifest: Mapping[str, typing.Any] | None,
) -> Iterator[Mapping[str, typing.Any]]:
    if manifest is None:
        return
    nodes = manifest.get("nodes", ())
    if not isinstance(nodes, list):
        return
    for entry in nodes:
        if isinstance(entry, collections.abc.Mapping):
            yield entry


def _workspace_manifest_payload_entries(
    manifest: Mapping[str, typing.Any] | None,
) -> Iterator[tuple[Mapping[str, typing.Any], str]]:
    """Pair each node's saved attributes with its data location."""
    for entry in _iter_workspace_manifest_node_entries(manifest):
        uid = entry.get("uid")
        kind = entry.get("kind")
        path = entry.get("payload_path")
        if not isinstance(path, str):
            node_path = entry.get("path")
            path = (
                f"{node_path}/{kind}"
                if isinstance(node_path, str) and isinstance(kind, str)
                else None
            )
        if (
            isinstance(uid, str)
            and isinstance(kind, str)
            and kind in {"imagetool", "tool"}
            and isinstance(path, str)
        ):
            yield entry, path


def _workspace_manifest_payload_paths(
    manifest: Mapping[str, typing.Any] | None,
) -> dict[str, str]:
    return {
        entry["uid"]: path
        for entry, path in _workspace_manifest_payload_entries(manifest)
    }


def _find_workspace_payload(
    manifest: Mapping[str, typing.Any] | None,
    uid: str,
) -> tuple[Mapping[str, typing.Any], str] | None:
    for entry, path in _workspace_manifest_payload_entries(manifest):
        if entry["uid"] == uid:
            return entry, path
    return None


def _workspace_manifest_legacy_reader_rebindings(
    manifest: Mapping[str, typing.Any] | None,
) -> dict[str, str]:
    """Map old node payload paths to their current immutable objects."""
    mappings: dict[str, str] = {}
    for entry in _iter_workspace_manifest_node_entries(manifest):
        node_path = entry.get("path")
        kind = entry.get("kind")
        object_id = entry.get("payload_object_id")
        if (
            isinstance(node_path, str)
            and kind in {"imagetool", "tool"}
            and isinstance(object_id, str)
            and object_id
        ):
            mappings[f"/{node_path.strip('/')}/{kind}"] = object_id
    return mappings


def _decode_workspace_attr_text(value: object) -> str | None:
    if isinstance(value, bytes):
        with contextlib.suppress(UnicodeDecodeError):
            value = value.decode()
    if isinstance(value, str) and value:
        return value
    return None


def _workspace_schema_version_from_attrs(attrs: Mapping[typing.Any, typing.Any]) -> int:
    version = attrs.get("imagetool_workspace_schema_version", 1)
    # h5py can return a one-element array for a scalar NetCDF attribute.
    if isinstance(version, np.ndarray):
        if version.size != 1:
            raise ValueError("Workspace schema version must contain one value")
        version = version.item()
    return int(version)


def _workspace_file_metadata_from_attrs(
    attrs: Mapping[typing.Any, typing.Any],
) -> tuple[int, dict[str, typing.Any] | None]:
    schema_version = _workspace_schema_version_from_attrs(attrs)
    manifest = None
    # Schema 4 introduced the root manifest.
    if schema_version >= 4:
        manifest = _workspace_manifest_from_attrs(attrs) or None
    return schema_version, manifest


def _current_workspace_schema_version() -> int:
    return _persistence_constants.WORKSPACE_SCHEMA_VERSION


def _workspace_schema_uses_immutable_generations(schema_version: int) -> bool:
    """Return whether a readable schema uses immutable generation storage."""
    return 5 <= schema_version <= _persistence_constants.WORKSPACE_SCHEMA_VERSION


def _workspace_path_is_itws(
    fname: str | os.PathLike[str],
) -> bool:
    return pathlib.Path(fname).suffix.lower() == ".itws"


def _require_itws_workspace_path(fname: str | os.PathLike[str], message: str) -> None:
    if not _workspace_path_is_itws(fname):
        raise ValueError(message)


def _set_legacy_workspace_schema(
    attrs: MutableMapping[typing.Hashable, typing.Any],
) -> None:
    attrs["imagetool_workspace_schema_version"] = (
        _persistence_constants.WORKSPACE_LEGACY_SCHEMA_VERSION
    )


def _workspace_schema_requires_conversion(schema_version: int) -> bool:
    return schema_version < _persistence_constants.WORKSPACE_LEGACY_SCHEMA_VERSION


def _workspace_operation_graph(
    manifest: Mapping[str, typing.Any],
) -> GraphDocument | None:
    """Use the schema version to distinguish a released file from a damaged save."""
    if int(manifest.get("schema_version", 1)) < 8:
        if "operation_graph" in manifest:
            raise ValueError(
                "Unsupported development workspace with an operation graph"
            )
        return None
    if "operation_graph" not in manifest:
        raise ValueError("Missing workspace operation graph")
    return GraphDocument.model_validate(manifest["operation_graph"])


def _workspace_manifest_payload(
    *,
    root_order: Iterable[typing.Any],
    nodes: Iterable[Mapping[str, typing.Any]],
    document: GraphDocument,
    erlab_version: str,
    workspace_link_id: str | None = None,
    manager_layout: Mapping[str, typing.Any] | None = None,
    loader_state: Mapping[str, typing.Any] | None = None,
    standalone_apps: Mapping[str, typing.Any] | None = None,
    option_overrides: Mapping[str, typing.Any] | None = None,
    acquisition_context: Mapping[str, typing.Any] | None = None,
    extension_requirements: Iterable[typing.Any] | None = None,
    embedded_extension_sources: Iterable[typing.Any] | None = None,
) -> dict[str, typing.Any]:
    manifest: dict[str, typing.Any] = {
        "schema_version": _persistence_constants.WORKSPACE_SCHEMA_VERSION,
        "erlab_version": erlab_version,
        "operation_graph": document.model_dump(mode="json"),
        # HDF5 group order is not the manager's authoritative top-level order.
        "root_order": list(root_order),
        # Stable manager UIDs map to payload groups and link/data metadata here.
        "nodes": list(nodes),
    }
    if workspace_link_id is not None:
        # Scopes watched-variable/source links to this workspace document.
        manifest["workspace_link_id"] = workspace_link_id
    if manager_layout is not None:
        # Stored at root so layout-only saves can avoid rewriting tool payloads.
        manifest["manager_layout"] = dict(manager_layout)
    if loader_state is not None:
        # Manager loader choices are independent of standalone Data Explorer state.
        manifest["loader_state"] = dict(loader_state)
    if standalone_apps is not None:
        # Restored on full workspace open; imports intentionally ignore app windows.
        manifest["standalone_apps"] = dict(standalone_apps)
    if option_overrides is not None:
        # Sparse interactive settings overrides portable with this workspace.
        manifest["interactive_option_overrides"] = dict(option_overrides)
    if acquisition_context is not None:
        # Context defaults are workspace-scoped and independent of loader choices.
        manifest["acquisition_context"] = dict(acquisition_context)
    if extension_requirements is not None:
        # Requirements describe exact code without importing it during inspection.
        manifest["extension_requirements"] = copy.deepcopy(list(extension_requirements))
    if embedded_extension_sources is not None:
        # Embedded code is document-owned recovery material, not an execution source.
        manifest["embedded_extension_sources"] = copy.deepcopy(
            list(embedded_extension_sources)
        )
    return manifest


_MANAGER_DISPLAY_FIELDS = frozenset({"window_state", "main_splitter", "right_splitter"})
_WINDOW_STATE_KEY = _serialization.encode_attr_key("itool_window_state")


def _window_slot(entry: Mapping[str, typing.Any]) -> int | None:
    """Locate the display field without decoding any other payload attributes."""
    if entry.get("kind") != "imagetool":
        return None
    slot = None
    for i, (name, _) in enumerate(entry.get("payload_attrs", ())):
        if name == _WINDOW_STATE_KEY:
            if slot is not None:
                raise ValueError("Duplicate ImageTool window state")
            slot = i
    return slot


def _generation_nodes(manifest: Mapping[str, typing.Any]) -> list[typing.Any]:
    """Reject malformed tables before copying them for a display edit."""
    nodes = manifest.get("nodes")
    if not isinstance(nodes, list):
        raise TypeError("Workspace generation nodes are not a list")
    return nodes


def _split_workspace_display(
    manifest: dict[str, typing.Any],
) -> tuple[dict[str, str], dict[str, typing.Any]]:
    """Take display values out of a shallow copy, preserving attribute order."""
    windows: dict[str, str] = {}
    nodes = _generation_nodes(manifest).copy()
    manifest["nodes"] = nodes
    for i, entry in enumerate(nodes):
        slot = _window_slot(entry)
        if slot is None:
            continue
        uid = entry["uid"]
        if not isinstance(uid, str) or not uid or uid in windows:
            raise ValueError("Invalid ImageTool window UID")
        attrs = list(entry["payload_attrs"])
        name, value = attrs[slot]
        windows[uid] = _serialization.decode_attr_value(value)
        attrs[slot] = [name, None]
        nodes[i] = dict(entry, payload_attrs=attrs)
    layout = dict(manifest.get("manager_layout", {}))
    if layout:
        manifest["manager_layout"] = layout
    return windows, {
        key: layout.pop(key) for key in _MANAGER_DISPLAY_FIELDS if key in layout
    }


def _unique_fields(items: list[tuple[str, typing.Any]]) -> dict[str, typing.Any]:
    """Reject ambiguous window owners and duplicate display fields in JSON."""
    fields = dict(items)
    if len(fields) != len(items):
        raise ValueError("Duplicate workspace display field")
    return fields


def _validate_window_state(state: object) -> None:
    if (
        not isinstance(state, dict)
        or state.keys() - _qt_state.QtWindowState.model_fields.keys()
    ):
        raise ValueError("Invalid workspace window state")
    _qt_state.QtWindowState.model_validate(state)


def _apply_workspace_display(
    manifest: dict[str, typing.Any],
    windows: object,
    layout: object,
    *,
    restoring: bool = False,
) -> dict[str, typing.Any]:
    """Fill all the slots in a new body, or replace just the changed rows."""
    if (
        not isinstance(windows, dict)
        or not isinstance(layout, dict)
        or layout.keys() - _MANAGER_DISPLAY_FIELDS
    ):
        raise ValueError("Invalid workspace display table")
    for key, value in layout.items():
        if key == "window_state":
            _validate_window_state(value)
        elif not isinstance(value, str):
            raise ValueError("Invalid workspace splitter state")
    result = dict(manifest)
    saved_layout = manifest.get("manager_layout", {})
    if not isinstance(saved_layout, dict):
        raise TypeError("Invalid workspace layout")
    if restoring and saved_layout.keys() & _MANAGER_DISPLAY_FIELDS:
        raise ValueError("Duplicate Manager display state")
    if layout:
        result["manager_layout"] = {**saved_layout, **layout}
    nodes = _generation_nodes(manifest).copy()
    remaining = dict(windows)
    for i, entry in enumerate(nodes):
        if not isinstance(entry, dict):
            raise TypeError("Workspace generation node is not an object")
        uid = entry.get("uid")
        if not restoring and uid not in remaining:
            continue
        slot = _window_slot(entry)
        if slot is None:
            continue
        attrs = list(entry["payload_attrs"])
        key, value = attrs[slot]
        raw = remaining.pop(uid, None)
        if (restoring and value is not None) or not isinstance(raw, str):
            raise ValueError("Invalid ImageTool window state")
        _validate_window_state(json.loads(raw, object_pairs_hook=_unique_fields))
        attrs[slot] = [key, _serialization.encode_attr_value(raw)]
        nodes[i] = dict(entry, payload_attrs=attrs)
    if remaining:
        raise ValueError("Unknown ImageTool window UID")
    result["nodes"] = nodes
    return result


def _is_workspace_internal_group_name(name: typing.Any) -> bool:
    return str(name).startswith(
        (
            _persistence_constants.WORKSPACE_OBJECTS_GROUP,
            _persistence_constants.WORKSPACE_STAGING_GROUP,
            _persistence_constants.WORKSPACE_GENERATIONS_GROUP,
            *_persistence_constants.WORKSPACE_LEGACY_TEMP_GROUP_PREFIXES,
            _persistence_constants.WORKSPACE_TRANSACTION_GROUP_PREFIX,
        )
    )


def _imagetool_history_json(spec: ToolProvenanceSpec | None) -> str | None:
    """Use the same history encoding for new and reused payloads."""
    return None if spec is None else json.dumps(spec.model_dump(mode="json"))


def _set_imagetool_provenance_attrs(
    attrs: MutableMapping[typing.Any, typing.Any], spec: ToolProvenanceSpec | None
) -> None:
    """Keep one history for the Manager and ImageTool, including hidden windows."""
    attrs.pop(_persistence_constants.MANAGER_PROVENANCE_SPEC_ATTR, None)
    key = _persistence_constants.ITOOL_PROVENANCE_SPEC_ATTR
    history = _imagetool_history_json(spec)
    if history is None:
        attrs.pop(key, None)
    else:
        attrs[key] = history


_TOOL_BINDING_ATTRS = frozenset(
    (
        _persistence_constants.TOOL_SCRIPT_INPUTS_ATTR,
        _persistence_constants.TOOL_PRIMARY_INPUT_ATTR,
        _persistence_constants.TOOL_SOURCE_SPEC_ATTR,
        _persistence_constants.TOOL_SOURCE_BINDING_ATTR,
        _persistence_constants.TOOL_INPUT_PROVENANCE_SPEC_ATTR,
        _persistence_constants.TOOL_SOURCE_STATE_ATTR,
        _persistence_constants.TOOL_SOURCE_AUTO_UPDATE_ATTR,
    )
)


_IMAGETOOL_UPDATE_ATTRS = (
    _persistence_constants.MANAGER_LIVE_SOURCE_SPEC_ATTR,
    "manager_node_live_source_binding",
    "manager_node_output_id",
    "manager_node_source_state",
    "manager_node_source_auto_update",
)


_FILTER_FIELDS = frozenset(
    {"filter_operation", "filter_input_dims", "filter_execution"}
)


def _workspace_node_manifest_attrs(
    attrs: MutableMapping[typing.Any, typing.Any],
    *,
    graph_updates: bool,
) -> list[list[dict[str, typing.Any]]]:
    """Keep new node payloads and the active manifest in agreement."""
    if graph_updates:
        for name in _IMAGETOOL_UPDATE_ATTRS:
            attrs.pop(name, None)
    return _workspace_manifest_attrs(attrs)


def _reused_imagetool_manifest_attrs(
    payload: list[list[dict[str, typing.Any]]],
    spec: ToolProvenanceSpec | None,
    *,
    graph_updates: bool,
) -> list[list[dict[str, typing.Any]]]:
    """Update history and settings without decoding other attributes."""
    obsolete = [
        _serialization.encode_attr_key(
            _persistence_constants.MANAGER_PROVENANCE_SPEC_ATTR
        )
    ]
    if graph_updates:
        obsolete.extend(map(_serialization.encode_attr_key, _IMAGETOOL_UPDATE_ATTRS))
    key = _serialization.encode_attr_key(
        _persistence_constants.ITOOL_PROVENANCE_SPEC_ATTR
    )
    history = _imagetool_history_json(spec)
    expected = None if history is None else _serialization.encode_attr_value(history)
    current = None
    has_obsolete = False
    for name, value in payload:
        if name in obsolete:
            has_obsolete = True
        elif name == key:
            current = value
    if not has_obsolete and current == expected:
        return payload

    updated = [item for item in payload if item[0] not in obsolete and item[0] != key]
    if expected is not None:
        updated.append([key, expected])
    return updated


def _workspace_manifest_attrs(
    attrs: Mapping[typing.Any, typing.Any],
) -> list[list[dict[str, typing.Any]]]:
    """Encode dataset attributes for storage inside a JSON manifest."""
    encoded: list[list[dict[str, typing.Any]]] = []
    for key, value in attrs.items():
        try:
            encoded.append(
                [
                    _serialization.encode_attr_key(key),
                    _serialization.encode_attr_value(value),
                ]
            )
        except TypeError:
            logger.warning(
                "Dropping workspace attribute %r with unsupported value type %s",
                key,
                type(value).__name__,
            )
    return encoded


def _restore_workspace_manifest_attrs(
    payload: object,
    *,
    keys: frozenset[str] | None = None,
) -> dict[typing.Hashable, typing.Any]:
    """Decode dataset attributes stored in a generation manifest."""
    if not isinstance(payload, list):
        raise TypeError("Workspace manifest attributes must be a list")
    attrs: dict[typing.Hashable, typing.Any] = {}
    for item in payload:
        if not isinstance(item, list) or len(item) != 2:
            raise TypeError("Workspace manifest attribute entry is invalid")
        key = _serialization.decode_attr_key(item[0])
        if keys is None or key in keys:
            attrs[key] = _serialization.decode_attr_value(item[1])
    return attrs


def _workspace_root_keys(
    tree: typing.Any, manifest: Mapping[str, typing.Any] | None
) -> list[str]:
    root_keys: list[str] = []
    root_key_set: set[str] = set()
    if manifest is not None:
        raw_root_order = manifest.get("root_order", ())
        if isinstance(raw_root_order, list):
            for item in raw_root_order:
                key = str(item)
                if (
                    key not in root_key_set
                    and key != "figures"
                    and not _is_workspace_internal_group_name(item)
                ):
                    root_keys.append(key)
                    root_key_set.add(key)
    for item in tree:
        key = str(item)
        if (
            key not in root_key_set
            and key != "figures"
            and not _is_workspace_internal_group_name(item)
        ):
            root_keys.append(key)
            root_key_set.add(key)
    return root_keys


def _has_workspace_marker(attrs: Mapping[typing.Any, typing.Any]) -> bool:
    """Recognize current and legacy workspaces from the root attributes alone."""
    return "imagetool_workspace_schema_version" in attrs or bool(
        attrs.get("is_itool_workspace", 0) == 1
    )


# These keys describe the scan. If written as native NetCDF attributes,
# xarray can interpret them as instructions to transform the saved values.
_NETCDF_ENCODING_ATTRS = frozenset(
    {
        "_Encoding",
        "_FillValue",
        "_Unsigned",
        "add_offset",
        "calendar",
        "dtype",
        "missing_value",
        "scale_factor",
    }
)


def _workspace_serializable_attrs(
    attrs: Mapping[typing.Any, typing.Any],
) -> dict[str, typing.Any]:
    serializable: dict[str, typing.Any] = {}
    encoded_entries: list[list[typing.Any]] = []
    for key, value in attrs.items():
        if not isinstance(key, str) or not key:
            continue
        if key == _persistence_constants.WORKSPACE_ENCODED_ATTRS_ATTR:
            existing_entries = _workspace_encoded_attr_entries(value)
            if existing_entries is not None:
                encoded_entries.extend(existing_entries)
                continue
        time_units = (
            key == "units"
            and isinstance(value, str)
            and ("since" in value or value in TIME_UNITS)
        )
        # netCDF cannot distinguish a scalar from a one-element attribute.
        # Keep the shape and container of real arrays and sequences explicitly.
        singleton = (
            isinstance(value, np.ndarray) and (value.ndim == 0 or len(value) == 1)
        ) or (isinstance(value, list | tuple) and len(value) == 1)
        if (
            key != _persistence_constants.WORKSPACE_ENCODED_ATTRS_ATTR
            and key not in _NETCDF_ENCODING_ATTRS
            and not time_units
            and not singleton
            and _serialization.attr_value_writes_natively(value)
        ):
            serializable[key] = value
            continue
        try:
            encoded_entries.append(
                [
                    _serialization.encode_attr_key(key),
                    _serialization.encode_attr_value(value),
                ]
            )
        except TypeError:
            logger.warning(
                "Dropping workspace attribute %r with unsupported value type %s",
                key,
                type(value).__name__,
            )
    if encoded_entries:
        serializable[_persistence_constants.WORKSPACE_ENCODED_ATTRS_ATTR] = json.dumps(
            {
                "version": _persistence_constants.WORKSPACE_ENCODED_ATTRS_VERSION,
                "attrs": encoded_entries,
            },
            separators=(",", ":"),
        )
    return serializable


def _workspace_encoded_attr_entries(value: typing.Any) -> list[list[typing.Any]] | None:
    if isinstance(value, bytes):
        try:
            value = value.decode("utf-8")
        except UnicodeDecodeError:
            return None
    if not isinstance(value, str):
        return None
    try:
        payload = json.loads(value)
    except json.JSONDecodeError:
        return None
    if (
        not isinstance(payload, dict)
        or payload.get("version")
        != _persistence_constants.WORKSPACE_ENCODED_ATTRS_VERSION
        or not isinstance(payload.get("attrs"), list)
    ):
        return None
    entries = payload["attrs"]
    if not all(
        isinstance(entry, list) and len(entry) == 2
        for entry in typing.cast("list[typing.Any]", entries)
    ):
        return None
    return typing.cast("list[list[typing.Any]]", entries)


def _restore_workspace_serialized_attrs(
    attrs: Mapping[typing.Any, typing.Any],
) -> dict[typing.Any, typing.Any]:
    encoded_entries = _workspace_encoded_attr_entries(
        attrs.get(_persistence_constants.WORKSPACE_ENCODED_ATTRS_ATTR)
    )
    if encoded_entries is None:
        return dict(attrs)
    restored = {
        key: value
        for key, value in attrs.items()
        if key != _persistence_constants.WORKSPACE_ENCODED_ATTRS_ATTR
    }
    for key_payload, value_payload in encoded_entries:
        try:
            key = _serialization.decode_attr_key(key_payload)
            value = _serialization.decode_attr_value(value_payload)
        except (KeyError, TypeError, ValueError):
            logger.warning(
                "Ignoring invalid encoded workspace attribute", exc_info=True
            )
            continue
        if isinstance(key, str) and key:
            restored[key] = value
    return restored


def _independent_item_dimension(name: str, dataset: h5py.Dataset) -> str | None:
    """Identify a stored reference or an encoded array alongside a window's data."""
    if dataset.ndim != 1 or name == _persistence_constants.ITOOL_DATA_NAME:
        return None
    if _persistence_constants.TOOL_DATA_BLOB_NAME_ATTR in dataset.attrs:
        return _serialization.tool_data_blob_dim(name)
    if not dataset.size:
        # Fast writes omit the scale. A netCDF write preserves the dimension
        # and distinguishes a reference from an empty Figure Composer array.
        dim = _persistence_constants.SAVED_TOOL_DATA_REFERENCE_DIM
        axis = dataset.dims[0]
        if not len(axis) or (
            len(axis) == 1 and dim in dataset.parent and axis[0] == dataset.parent[dim]
        ):
            return dim
    return None


def _revision_metadata(
    name: str, coordinates: str
) -> tuple[collections.abc.Hashable, set[collections.abc.Hashable]]:
    """Decode the names needed to restore a revision checkpoint."""
    encoded = json.loads(coordinates)
    if not isinstance(encoded, list):
        raise TypeError("Invalid revision coordinates")
    names = {_serialization.decode_attr_key(item) for item in encoded}
    if len(names) != len(encoded):
        raise ValueError("Duplicate revision coordinates")
    return _serialization.decode_attr_key(json.loads(name)), names


def _sanitize_workspace_attr_names(ds: xr.Dataset, *, copy: bool = True) -> xr.Dataset:
    sanitized = ds.copy(deep=False) if copy else ds
    sanitized.attrs = _workspace_serializable_attrs(sanitized.attrs)
    for variable in sanitized.variables.values():
        variable.attrs = _workspace_serializable_attrs(variable.attrs)
    return sanitized


def _restore_unlabeled_dims(ds: xr.Dataset) -> xr.Dataset:
    """Remove HDF5 dimension scales that were absent from the original array."""
    raw = ds.attrs.get("manager_node_unlabeled_dims")
    if raw is None:
        return ds
    dims = [dim for dim in json.loads(raw) if dim in ds.dims and dim in ds.coords]
    return ds.drop_vars(dims) if dims else ds


def _restore_workspace_dataset_attrs(ds: xr.Dataset) -> xr.Dataset:
    restored = ds.copy(deep=False)
    restored.attrs = _restore_workspace_serialized_attrs(restored.attrs)
    for variable in restored.variables.values():
        variable.attrs = _restore_workspace_serialized_attrs(variable.attrs)
    return _restore_unlabeled_dims(
        _netcdf.restore_private_coords(restored, _persistence_constants.ITOOL_DATA_NAME)
    )
